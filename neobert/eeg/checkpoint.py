"""A checkpoint is one immutable directory. Only latest_checkpoint publishes it."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile

import torch
import torch.distributed as dist

from .exposure import save_sidecar
from .shards import _sha256_file, verify_shard_corpus


def contract(trainer, *, verify=False):
    accelerator = trainer.accelerator
    dataset = (trainer.stream_consumer.dataset if trainer.stream_consumer is not None
               else getattr(trainer, '_train_dataset', None))
    result = dict(world_size=accelerator.num_processes,
                  accumulation=accelerator.gradient_accumulation_steps)
    if hasattr(dataset, 'meta'):
        if verify:
            verify_shard_corpus(dataset.root_dir, deep=True)
        result['membership'] = hashlib.sha256(json.dumps(dataset.meta, sort_keys=True).encode()).hexdigest()
        result['generation'] = dataset.meta.get('generation')
        result['campaign'] = dataset.meta.get('campaign_id')
    return result


def _manifest(root):
    return {str(p.relative_to(root)): _sha256_file(p) for p in root.rglob('*')
            if p.is_file() and p not in (root / 'manifest.json', root / 'COMMITTED')}


def validate(root):
    manifest = root / 'manifest.json'
    if not (root / 'COMMITTED').is_file() or (root / 'COMMITTED').read_text() != _sha256_file(manifest):
        raise ValueError('uncommitted checkpoint or damaged manifest')
    if _manifest(root) != json.loads(manifest.read_text()):
        raise ValueError('checkpoint file set or SHA-256 mismatch')


def _link(target, path):
    tmp = path.with_name('.' + path.name + '.new')
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, path)


def _main(accelerator, operation):
    # Every rank receives failures too, rather than blocking in the next collective.
    result = [None, None]
    if accelerator.is_main_process:
        try:
            result[0] = operation()
        except Exception as exc:
            if accelerator.num_processes == 1:
                raise
            result[1] = f'{type(exc).__name__}: {exc}'
    if accelerator.num_processes > 1:
        dist.broadcast_object_list(result, src=0)
    if result[1]:
        raise RuntimeError(result[1])
    return result[0]


def publish(trainer, state):
    acc = trainer.accelerator
    out = Path(trainer.output_dir)
    base = out / 'checkpoints'
    base.mkdir(exist_ok=True)
    stage = Path(_main(acc, lambda: tempfile.mkdtemp(dir=base, prefix='.saving-')))
    project = acc.project_configuration
    auto = project.automatic_checkpoint_naming
    project.automatic_checkpoint_naming = False
    failure = None
    try:
        acc.save_state(output_dir=str(stage))
        torch.save(trainer.generator.get_state().cpu(), stage / f'mask_rng_rank{acc.process_index}.pt')
    except Exception as exc:
        if acc.num_processes == 1:
            raise
        failure = f'rank {acc.process_index}: {type(exc).__name__}: {exc}'
    finally:
        project.automatic_checkpoint_naming = auto
    if acc.num_processes > 1:
        failures = [None] * acc.num_processes
        dist.all_gather_object(failures, failure)
        if any(failures):
            raise RuntimeError(f'checkpoint write failed: {failures}')

    def commit():
        files = [f'mask_rng_rank{i}.pt' for i in range(acc.num_processes)]
        if not all((stage / f).is_file() for f in files):
            raise ValueError('missing rank RNG state')
        state['contract'] = contract(trainer)
        final = base / f'checkpoint_{trainer.global_step:08d}_{stage.name[8:]}'
        consumer = trainer.stream_consumer
        pin = consumer is not None and consumer.pin_checkpoint_generation
        if pin:
            state['stream_state'].update(
                snapshot_pin_id=final.name,
                snapshot_generation=state['contract']['generation'],
                snapshot_sha256=state['contract']['membership'],
                checkpoint_step=trainer.global_step,
            )
        (stage / 'trainer_state.json').write_text(json.dumps(state, sort_keys=True))
        save_sidecar(trainer._exposure, str(stage / 'exposure_state.npz'))
        manifest = stage / 'manifest.json'
        manifest.write_text(json.dumps(_manifest(stage), sort_keys=True))
        (stage / 'COMMITTED').write_text(_sha256_file(manifest))
        validate(stage)
        owner = f'checkpoint:{base.resolve()}'
        if pin:
            consumer.pin_checkpoint_snapshot(trainer.global_step, pin_id=final.name, owner=owner)
            if consumer.resume_view(state['stream_state'], trainer.global_step) is None:
                raise ValueError('checkpoint snapshot verification failed')
        stage.rename(final)
        # Compatibility paths are read-only projections of the same pointer.
        for name in ['trainer_state.json', 'exposure_state.npz', *files]:
            _link(Path('latest_checkpoint') / name, out / name)
        _link(final.relative_to(out), out / 'latest_checkpoint')
        if project.total_limit:
            obsolete = sorted((p for p in base.glob('checkpoint_*') if p != final and (p / 'COMMITTED').is_file()),
                              key=lambda p: p.stat().st_mtime_ns, reverse=True)
            for old in obsolete[max(0, project.total_limit - 1):]:
                shutil.rmtree(old)
        if consumer is not None:
            # Collect only pins owned by this output directory, and only
            # after its checkpoint has gone. Also reaps an interrupted save
            # between pinning and rename, or GC between rmtree and unpin.
            for row in consumer.cache.list_snapshot_pins():
                if row['reason'] == owner and not (base / row['pin_id']).exists():
                    consumer.cache.release_snapshot_pin(row['pin_id'])
            try:
                consumer.checkpoint_row(trainer.global_step)
            except OSError:
                logging.getLogger(__name__).exception('checkpoint published; stream ledger write failed')

    _main(acc, commit)


def resolve(output_dir, accelerator):
    out = Path(output_dir)
    pointer = out / 'latest_checkpoint'
    if not pointer.is_symlink():
        if (out / 'trainer_state.json').exists():
            raise ValueError('legacy checkpoint has no committed sidecar transaction')
        return None
    def load():
        selected = pointer.resolve(strict=True)
        validate(selected)
        return str(selected)
    root = Path(_main(accelerator, load))
    return root
