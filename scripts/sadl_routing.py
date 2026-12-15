"""Matched Tiny F0 mechanism study. Run via python -m scripts.sadl_routing.

G0 = S0, G5 = d75. Replay first, measure G1/G2, then start G3/G4 only
when requested. No changes to the pretraining recipe or v2 screening rules.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import islice
from pathlib import Path

import torch
import yaml

from neobert.eeg.model import LUNAEGNeoBERT
from neobert.eeg.pipeline import build_pretrain_dataloaders
from scripts import sadl_pilot as pilot
from scripts.sadl_gradients import path_diagnostics
from scripts.sadl_teacher import teacher_sample, teacher_comparison
from scripts.sadl_transmission import transmission_report, luna_report
from scripts.sadl_updates import adamw_diagnostics, route_hook


SEED = 42
TR_BETA = 0.7434605053314103  # S0 v2, matched to beta=.75 in Global space
REPLAY = ('S0', 'S3-d75', 'S3-TR', 'S3-W')
ROUTED = {'G3': 'stem', 'G4': 'encoder'}


def configuration(base, corpus, root, name, steps, delay, *, diagnostic=False):
    # Offline for S0/pre-W: explicitly turn on a hypothetical intervention
    # WITHOUT changing the corresponding training trajectory or optimizer state.
    baseline = name == 'S0' and not diagnostic
    tr = name in ('S3-TR', 'S3-W')
    spec = pilot.ArmSpec(name, 'S0' if baseline else 'S3', 0 if baseline else .003,
                         None if baseline else 'excitation_only', TR_BETA if tr else .75,
                         delay if name == 'S3-W' and not diagnostic else 0)
    cfg = pilot.build_arm_config(base, spec, steps=steps, seed=SEED, corpus_dir=corpus,
                                 output_dir=root / 'runs' / name,
                                 space='temporal_relative' if tr else 'global')
    if cfg['trainer']['mixed_precision'] != 'no':
        raise ValueError('v2 replay and counterfactuals require the original FP32 recipe')
    return cfg


def _snapshot(trainer, path, mask_state):
    torch.save(dict(objective=trainer.accelerator.unwrap_model(trainer.objective).state_dict(),
                    optimizer=trainer.optimizer.state_dict(), scheduler=trainer.scheduler.state_dict(),
                    step=trainer.global_step, micro=trainer.micro_step, epoch=trainer.epoch,
                    offset=trainer.epoch_step, mask_rng=mask_state, cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if trainer.accelerator.device.type == 'cuda' else None), path)


def _load(trainer, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    trainer.accelerator.unwrap_model(trainer.objective).load_state_dict(state.pop('objective'))
    trainer.optimizer.load_state_dict(state.pop('optimizer'))
    trainer.scheduler.load_state_dict(state.pop('scheduler'))
    return state


class _ForkLoader:
    """Resume static, deterministic per-window augmentation after the S0 prefix."""
    def __init__(self, loader, state):
        self.loader = loader
        self.dataset = loader.dataset
        self.batch_sampler = loader.batch_sampler
        self.state = state

    def __iter__(self):
        # fit() resets the sampler at the start of each epoch. Restore the
        # offset only on the first iteration, after that reset.
        if self.state is None:
            return iter(self.loader)
        state, self.state = self.state, None
        self.batch_sampler.set_step_offset(state['offset'])
        it = iter(self.loader)
        torch.set_rng_state(state['cpu_rng'])
        if state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'])
        return it


def replay_arm(cfg, name, root, points, device, reference=None):
    trainer, loader = pilot._prepare_arm(cfg, SEED, device)
    obj = trainer.accelerator.unwrap_model(trainer.objective)
    steps = trainer.max_steps
    accum = trainer.accelerator.gradient_accumulation_steps
    start = cfg['objective'].get('sadl', {}).get('start_step', 0)
    fps, trace, files = [], [], {}
    if start:
        state = _load(trainer, root / reference['files'][str(start)])
        trainer.global_step, trainer.micro_step = state['step'], state['micro']
        trainer.epoch, trainer.epoch_step = state['epoch'], state['offset']
        trainer.generator.set_state(state['mask_rng'])
        loader = _ForkLoader(loader, state)
        fps = [x for x in reference['fingerprints'] if x['step'] < start]
        trace = reference['trace'][:start]
        files = {k: v for k, v in reference['files'].items() if int(k) <= start}
    rows = []
    mask_state = trainer.generator.get_state()

    def save():
        step = trainer.global_step
        filename = f'{name}_{step:04d}.pt'
        _snapshot(trainer, root / filename, mask_state)
        files[str(step)] = filename
        print(name, 'snapshot', step, flush=True)

    def capture(_, args):
        nonlocal mask_state
        step = trainer.global_step
        if trainer.micro_step % accum == 0:
            if step in points and str(step) not in files:
                if step == 0 and reference is not None:
                    files['0'] = reference['files']['0']
                else:
                    save()
            if step % 25 == 0 or step in points:
                fp = dict(step=step, **pilot._fingerprint_batch(args[0]))
                if reference is not None:
                    pilot._check_fingerprints(('S0', [reference['fingerprints'][len(fps)]]), name, [fp])
                fps.append(fp)
        # Forward pre-hook runs AFTER masking; keep the previous boundary RNG.
        if (trainer.micro_step + 1) % accum == 0 and step + 1 in points:
            mask_state = trainer.generator.get_state()

    def record(_, args, out):
        keys = ('jepa_loss', 'sigreg_loss', 'sadl_supply', 'sadl_calibrated_demand', 'sadl_active_fraction')
        if trainer.micro_step != trainer.global_step * accum + len(rows):
            raise FloatingPointError('skipped or misaligned training step')
        rows.append(torch.stack([out[k].detach() for k in keys]))
        if len(rows) == accum:
            values = torch.stack(rows).mean(0)
            if not torch.isfinite(values).all():
                raise FloatingPointError(f'{name} nonfinite loss at {trainer.global_step}')
            trace.append(dict(zip(keys, values.tolist())))
            rows.clear()

    # Monitor actual optimizer steps separately from fixed-batch counterfactuals.
    params = [p for p in obj.parameters() if p.requires_grad]
    previous = [torch.empty_like(p) for p in params]
    clip = trainer._clip_gradients

    def monitor_clip():
        norm = clip()
        if norm is None or not torch.isfinite(norm) or norm > 100 * trainer.grad_clip:
            raise FloatingPointError(f'{name} unsafe pre-clip gradient norm {norm}')
        trace[-1]['preclip_norm'] = float(norm)
        return norm

    @torch.no_grad()
    def before_step(*_):
        for dst, src in zip(previous, params):
            dst.copy_(src)
        grads = [p.grad for p in params if p.grad is not None]
        trace[-1]['postclip_norm'] = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))))

    @torch.no_grad()
    def after_step(*_):
        denom = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(previous)))
        torch._foreach_sub_(previous, params)
        ratio = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(previous))) / denom
        if not torch.isfinite(ratio) or ratio >= 1:
            raise FloatingPointError(f'{name} unstable relative update {ratio}')
        trace[-1]['update_ratio'] = float(ratio)

    opt = trainer.optimizer.optimizer
    hooks = [obj.register_forward_pre_hook(capture), obj.register_forward_hook(record),
             opt.register_step_pre_hook(before_step), opt.register_step_post_hook(after_step)]
    if name in ROUTED:
        hooks.append(route_hook(obj, ROUTED[name]))
    trainer._clip_gradients = monitor_clip
    try:
        done = trainer.fit(loader)
    finally:
        trainer._clip_gradients = clip
        for hook in hooks:
            hook.remove()
    if done != steps or len(trace) != steps or trainer.micro_step != accum * steps:
        raise RuntimeError(f'{name} incomplete or skipped steps')
    save()
    return dict(trace=trace, files=files, fingerprints=fps, config=cfg,
                route=ROUTED.get(name, 'off' if name == 'S0' else 'full'), fork_step=start)


def diagnostic_data(trainer, cfg):
    """Fixed, nonaugmented windows; never use the 21 development-probe subjects."""
    train, val = build_pretrain_dataloaders(dict(cfg['data'], augment={}, val_batch_size=4), seed=SEED+1)
    generator = torch.Generator(device=trainer.accelerator.device).manual_seed(SEED+1)

    def take(loader):
        result = []
        for raw in islice(loader, trainer.accelerator.gradient_accumulation_steps):
            batch = trainer._prepare_batch(raw)
            batch.mask = trainer.masker(batch.valid, *trainer.schedule.at(0, trainer.max_steps),
                                        generator=generator, coords=batch.coords)
            batch.reconstruct_mask = batch.mask
            result.append(batch)
        return result

    return take(train), take(val)


def _write(root, report, *, offline=False):
    tmp = root / 'routing.tmp'
    tmp.write_text(json.dumps(report, allow_nan=False, separators=(',', ':')))
    tmp.replace(root / ('offline.json' if offline else 'routing.json'))


def diagnose(report, root, configs, device, names, points, *, offline=False):
    # Only two distinct intervention settings; reload each snapshot into the
    # appropriate model without building a dataloader or optimizer per arm.
    trainers = {}
    for name in names:
        space = configs[name]['objective']['sadl']['space']
        if space not in trainers:
            trainers[space] = pilot._prepare_arm(configs[name], SEED, device, load_train=False)[0]
    train, val = diagnostic_data(trainers['global'], configs['S0'])
    report['diagnostic_batches'] = {key: [pilot._fingerprint_batch(b) for b in batches]
                                    for key, batches in [('calibration', train), ('evaluation', val)]}
    for step in points:
        fit, test = {}, {}
        if step == points[-1]:
            # Distinct from G1/G2: enough calibration windows to fit a 4*D
            # lateralized readout without using validation labels.
            t0 = trainers['global']
            data = dict(configs['S0']['data'], augment={}, val_batch_size=8,
                        bucket_batch_sizes=8)
            cal, ev = build_pretrain_dataloaders(data, seed=SEED+2)
            signal_fit = [t0._prepare_batch(b) for b in islice(cal, 128)]
            signal_test = [t0._prepare_batch(b) for b in islice(ev, 32)]
        current = report['diagnostics'].setdefault(str(step), {})
        for name in names:
            settings = configs[name]['objective']['sadl']
            t = trainers[settings['space']]
            state = _load(t, root / report['arms'][name]['files'][str(step)])
            if state['step'] != step:
                raise ValueError('checkpoint step mismatch')
            obj = t.accelerator.unwrap_model(t.objective).eval()
            fit[name] = teacher_sample(obj, train[0])
            test[name] = teacher_sample(obj, val[0])
            if name in current:
                continue
            current[name] = dict(
                intervention=settings,
                path=path_diagnostics(obj, train[0], space=settings['space'],
                                      beta=settings['demand_discount'], weight=settings['weight'], seed=SEED),
                adamw=adamw_diagnostics(t, train, step=step, seed=SEED),
            )
            if step == t.max_steps:
                current[name]['transmission'] = transmission_report(
                    obj.trunk, signal_fit, signal_test, sfreq=256.)
            if step == 0 and name == 'S0' and 'luna_init' not in report:
                report['luna_init'] = {}
                for q in (8, 16, 32):
                    torch.manual_seed(SEED)
                    model = LUNAEGNeoBERT(replace(obj.trunk.config, num_queries=q)).to(t.accelerator.device)
                    report['luna_init'][str(q)] = luna_report(model.eval(), val[0])
        report['teachers'][str(step)] = teacher_comparison(fit, test)
        _write(root, report, offline=offline)
        print('diagnosed', step, names, flush=True)


def run(corpus, root, *, routes=False, device='auto', steps=500, delay=200,
        config=pilot.ROOT / 'conf/eeg_tiny_ablation.yaml', offline=False, resume=False):
    if not 0 < delay < steps:
        raise ValueError('delay must be inside training')
    root.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(config.read_text())
    points = sorted({0, steps//5, delay, 3*steps//5, steps})
    provenance = json.loads((corpus / 'build_meta.json').read_text())
    splits = provenance['split_subjects']
    if set(splits['train']) & set(splits['val']):
        raise ValueError('calibration/evaluation subject overlap')
    fingerprint = provenance['corpus_fingerprint']
    report = dict(corpus_fingerprint=fingerprint, points=points, arms={}, diagnostics={}, teachers={})
    if offline or resume:
        report = json.loads((root / 'routing.json').read_text())
        if report['corpus_fingerprint'] != fingerprint or report['points'] != points:
            raise ValueError('checkpoint corpus or steps mismatch')
        if offline:
            report.update(diagnostics={}, teachers={})
        for name, arm in report['arms'].items():
            expected = configuration(base, corpus, root, name, steps, delay)
            # The recovered task may mount data and snapshots elsewhere.
            expected['data']['corpus_dir'] = arm['config']['data']['corpus_dir']
            expected['trainer']['output_dir'] = arm['config']['trainer']['output_dir']
            if json.loads(json.dumps(expected)) != arm['config']:
                raise ValueError(f'configuration mismatch for {name}')
            for filename in arm['files'].values():
                if not (root / filename).is_file():
                    raise FileNotFoundError(filename)
    elif (root / 'routing.json').exists():
        raise FileExistsError('choose a fresh output directory or use --offline')
    names = REPLAY + (tuple(ROUTED) if routes else ())
    configs = {name: configuration(base, corpus, root, name, steps, delay, diagnostic=True)
               for name in names}
    for stage in ([names] if offline else [REPLAY, names[len(REPLAY):]]):
        if not stage:
            continue
        if not offline:
            for name in stage:
                if name in report['arms']:
                    continue
                cfg = configuration(base, corpus, root, name, steps, delay)
                report['arms'][name] = replay_arm(cfg, name, root, points, device, report['arms'].get('S0'))
                _write(root, report)
        diagnose(report, root, configs, device, tuple(report['arms']) if not offline else names,
                 points, offline=offline)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus-dir', dest='corpus', type=Path, required=True)
    parser.add_argument('--out', dest='root', type=Path, required=True)
    parser.add_argument('--routes', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--offline', action='store_true', help='only analyze existing replay snapshots')
    mode.add_argument('--resume', action='store_true', help='reuse completed arms and diagnostic steps')
    run(**vars(parser.parse_args()))
