#!/usr/bin/env python3
"""v0.3 scout gate: bf16 operator timings, plus one real ZeRO-2 update check.

    MUSA_VISIBLE_DEVICES=0 python -B scripts/v0_3_29m/bench_musa.py --device musa
    python -B scripts/v0_3_29m/bench_musa.py --device cpu      # same bf16 cases, tiny
    MUSA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
        --config_file conf/accelerate_eeg_musa_4gpu_auto.yaml \
        scripts/v0_3_29m/bench_musa.py --config \
        checkpoints/NeoBrainBERT-29M-v0.3/A1/matched_random/training_config.yaml

Synthetic inputs only.  The preflight runs one priming window (LinearLR 1e-4 ->
LR 5e-8 fills the fp32 masters) plus one measured window, never calls fit() and
writes no checkpoint; rank 0 prints one sanitized JSON object.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn


def _r(value: Optional[float], digits: int = 4) -> Optional[float]:
    return None if value is None else round(float(value), digits)

def _bootstrap_musa() -> None:
    """Same order as scripts/train_musa.py: register, then patch DeepSpeed."""
    import torch_musa  # noqa: F401

    from neobert.eeg.musa_deepspeed import setup_musa_deepspeed

    setup_musa_deepspeed()

def _sync(device: torch.device) -> None:
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()

class _DepthwiseTemporal(nn.Module):
    """Depthwise mixer in EEGConvNeXtBlock's layout: one dense copy in, view out."""

    def __init__(self, dim: int, kernel: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim,
                                bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, d = x.shape
        z = self.dwconv(x.permute(0, 2, 3, 1).reshape(b * c, d, t))
        return z.reshape(b, c, d, t).permute(0, 3, 1, 2)

class _Copy(nn.Module):
    """The block's layout round trip: (B,T,C,D) -> (B,C,D,T) dense -> back."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2).contiguous()

def _timed(fwd, tensors: Sequence[torch.Tensor], device: torch.device,
           warmup: int, iters: int) -> Dict[str, Any]:
    """Warmed, synchronized per-iteration forward/backward wall clock."""
    for _ in range(warmup):
        fwd().backward()
    _sync(device)
    t_fwd, t_bwd, loss = [], [], None
    for _ in range(iters):
        for tensor in tensors:
            tensor.grad = None
        _sync(device)
        start = time.perf_counter()
        loss = fwd()
        _sync(device)
        middle = time.perf_counter()
        loss.backward()
        _sync(device)
        t_fwd.append((middle - start) * 1000.0)
        t_bwd.append((time.perf_counter() - middle) * 1000.0)
    grads = [t.grad for t in tensors]
    return {"fwd_ms": round(statistics.median(t_fwd), 4),
            "bwd_ms": round(statistics.median(t_bwd), 4),
            "grad_tensors": len(grads),
            "grads_finite": all(g is not None and bool(torch.isfinite(g).all())
                                for g in grads),
            "loss_finite": bool(loss is not None and torch.isfinite(loss))}

def _coords(batch: int, times: int, channels: int, device: torch.device) -> torch.Tensor:
    """Synthetic montage: electrodes on a ring, 0.5 s token spacing."""
    angles = torch.linspace(0.0, 2.0 * torch.pi, channels + 1)[:-1]
    coords = torch.zeros(batch, times, channels, 4, device=device)
    coords[..., 0] = 0.08 * torch.cos(angles)
    coords[..., 1] = 0.08 * torch.sin(angles)
    coords[..., 3] = ((torch.arange(times, dtype=torch.float32) - (times - 1) / 2.0)
                      * 0.5).view(1, times, 1)
    return coords

def operators(args: argparse.Namespace) -> Dict[str, Any]:
    from neobert.eeg.scout_model import EEGConvNeXtBlock

    warmup = 1 if args.device == "cpu" else 5

    device = torch.device("cpu") if args.device == "cpu" else torch.device("musa", 0)
    batch, times, channels = (2, 3, 4) if args.device == "cpu" else (8, 30, 128)
    models: List[Tuple[str, nn.Module, str]] = [
        ("dwconv_d448_k7", _DepthwiseTemporal(448, 7), "depthwise"),
        ("dwconv_d896_k7", _DepthwiseTemporal(896, 7), "depthwise"),
        ("dwconv_d448_k3", _DepthwiseTemporal(448, 3), "depthwise"),
        ("ln_gelu_d448", nn.Sequential(nn.LayerNorm(448, 1e-5), nn.GELU()), "param"),
        ("ln_gelu_d896", nn.Sequential(nn.LayerNorm(896, 1e-5), nn.GELU()), "param"),
        ("block_x_d448_k7", EEGConvNeXtBlock(448, 6 * 448, 7), "block"),
        ("layout_copy_d448", _Copy(), "copy"),
    ]
    coords = _coords(batch, times, channels, device)
    valid = torch.ones(batch, times, channels, dtype=torch.bool, device=device)
    cases: List[Dict[str, Any]] = []
    for name, module, kind in models:
        module.to(device=device, dtype=torch.bfloat16)
        shape = (batch, times, channels, 896 if "896" in name else 448)
        x = torch.randn(*shape, device=device, dtype=torch.bfloat16, requires_grad=True)

        def fwd(module=module, x=x, kind=kind) -> torch.Tensor:
            out = module(x, coords, valid, valid) if kind == "block" else module(x)
            return out.float().mean()

        cases.append({"case": name, "shape": list(shape), "kind": kind,
                      **_timed(fwd, [x, *module.parameters()], device,
                               warmup, args.iters)})
    return {"mode": "operators", "device": str(device), "dtype": "bf16",
            "scaled": args.device == "cpu", "cases": cases,
            "pass": all(c["grads_finite"] and c["loss_finite"] for c in cases)}

def preflight(args: argparse.Namespace) -> Tuple[Dict[str, Any], bool]:
    """Priming window + measured window through build_trainer, then compare."""
    import yaml
    from accelerate import Accelerator
    from accelerate.utils import DistributedType

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    # Same accumulation/precision the config asks for: never retune ZeRO here.
    accelerator = Accelerator(
        gradient_accumulation_steps=int(cfg["trainer"].get("gradient_accumulation_steps", 1)),
        mixed_precision=cfg["trainer"].get("mixed_precision", "no"),
        step_scheduler_with_optimizer=False)
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    stage = int(((getattr(plugin, "deepspeed_config", None) or {})
                 .get("zero_optimization") or {}).get("stage", 0))
    if not (accelerator.distributed_type == DistributedType.DEEPSPEED
            and accelerator.num_processes == 4 and stage == 2):
        raise SystemExit(
            "preflight needs 4 processes under DeepSpeed ZeRO-2; launch with "
            "`MUSA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --config_file "
            "conf/accelerate_eeg_musa_4gpu_auto.yaml scripts/v0_3_29m/bench_musa.py "
            "--config <scout_training_config.yaml>`")

    from deepspeed.utils import safe_get_full_fp32_param

    from neobert.eeg.ema import gather_fp32_master_params
    from neobert.eeg.objectives import EEGBatch
    from neobert.eeg.preprocess import CHANNEL_BUCKET_PAD_TARGETS
    from neobert.eeg.trainer import EEGTrainer, build_trainer

    sizes = {int(k): int(v) for k, v in cfg["data"]["bucket_batch_sizes"].items()}
    bucket = max(sizes, key=lambda b: (sizes[b] * CHANNEL_BUCKET_PAD_TARGETS[b], b))
    batch, channels = sizes[bucket], CHANNEL_BUCKET_PAD_TARGETS[bucket]
    # DeepSpeed cannot resolve "auto" batch fields without a dataloader; supply
    # only the config's own bucket batch size and let it derive the rest.
    plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = batch
    trainer = build_trainer(cfg, accelerator)
    # Group membership is read BEFORE ZeRO replaces the optimizer's groups.
    groups = list(trainer.optimizer.param_groups)
    group_names = [trainer.group_names.get(i, str(i)) for i in range(len(groups))]
    group_sizes = [len(g["params"]) for g in groups]
    trainer.objective, trainer.optimizer, trainer.scheduler = accelerator.prepare(
        trainer.objective, trainer.optimizer, trainer.scheduler)
    objective = accelerator.unwrap_model(trainer.objective)
    teacher = objective.target.module
    patch_len = int(cfg["model"]["patch_len"])
    accum = int(accelerator.gradient_accumulation_steps)
    named = [(n, p) for n, p in objective.named_parameters() if p.requires_grad]
    coords = _coords(batch, args.times, channels, accelerator.device)
    ones = torch.ones(batch, args.times, channels, dtype=torch.bool, device=accelerator.device)
    zeros = torch.zeros_like(ones)
    generator = torch.Generator().manual_seed(args.seed + accelerator.process_index)

    def snapshot():
        masters = gather_fp32_master_params(
            [p for _, p in named], batched=True,
            safe_get_full_fp32_param=safe_get_full_fp32_param)
        return (
            {n: t.detach().float().clone() for (n, _), t in zip(named, masters)},
            [[p.detach().float().clone() for p in g["params"]]
             for g in trainer.optimizer.param_groups],
            {n: p.detach().clone() for n, p in teacher.named_parameters()})

    seen: Dict[str, List[Any]] = {}

    def record(name: str):
        def hook(grad: torch.Tensor) -> None:
            entry = seen.setdefault(name, [0, True, 0.0])
            entry[0] += 1
            entry[1] = entry[1] and bool(torch.isfinite(grad).all())
            entry[2] = max(entry[2], float(grad.abs().max()))
        return hook

    def window() -> Tuple[float, float]:
        """One real accumulation window: per-micro-step accumulate + backward."""
        loss = float("nan")
        for _ in range(accum):
            with accelerator.accumulate(trainer.objective):
                patches = torch.randn(batch, args.times, channels, patch_len,
                                      generator=generator)
                prepared = trainer._prepare_batch(
                    EEGBatch(patches.to(accelerator.device), coords, zeros, ones))
                ratio, channel_ratio = trainer.schedule.at(trainer.global_step,
                                                           trainer.max_steps)
                prepared.mask = trainer.masker(prepared.valid, ratio, channel_ratio,
                                               generator=trainer.generator,
                                               coords=prepared.coords)
                prepared.jepa_mask = getattr(trainer.masker, "last_jepa_mask", None)
                reconstruction = getattr(trainer.masker, "last_reconstruct_mask", None)
                prepared.reconstruct_mask = (prepared.mask if reconstruction is None
                                             else reconstruction)
                out = trainer.objective(prepared, step=trainer.global_step,
                                        total_steps=trainer.max_steps)
                loss = float(out["loss"].detach())
                accelerator.backward(out["loss"])
        if not accelerator.sync_gradients:
            raise RuntimeError("accumulation did not reach an optimizer step")
        trainer.optimizer.step()  # no-op under DeepSpeed: the step ran in backward
        trainer.scheduler.step()  # DeepSpeedSchedulerWrapper: the engine stepped it
        trainer._apply_head_lr()
        trainer.global_step += 1
        momentum = trainer._update_ema()
        trainer.optimizer.zero_grad(set_to_none=True)
        return loss, float(momentum)

    handles = [p.register_hook(record(n)) for n, p in named]
    trainer.scheduler.step_with_optimizer = False   # as trainer.fit does
    trainer._apply_head_lr()
    window()          # priming: LinearLR start_factor 1e-4, only fills masters
    pre_master, pre_groups, pre_teacher = snapshot()
    seen.clear()
    started = time.perf_counter()
    loss, momentum = window()
    step_ms = (time.perf_counter() - started) * 1000.0
    post_master, post_groups, post_teacher = snapshot()
    for handle in handles:
        handle.remove()

    moved = {n for n in pre_master if not torch.equal(pre_master[n], post_master[n])}
    rel = EEGTrainer._compute_update_rel_norms(
        dict(zip(group_names, pre_groups)), dict(zip(group_names, post_groups)))
    grads_ok = {n for n, e in seen.items() if e[0] >= accum and e[1]}
    zero_grad = sorted(n for n, e in seen.items() if e[2] == 0.0)
    ema_pairs = [(n, p) for n, p in pre_teacher.items() if f"trunk.{n}" in post_master]
    ema_bad = [n for n, before in ema_pairs if not torch.allclose(
        post_teacher[n],
        before.mul(momentum).add(post_master[f"trunk.{n}"], alpha=1.0 - momentum),
        rtol=1e-6, atol=1e-9)]
    kinds = [getattr(layer, "kind", "?") for layer in objective.trunk.encoder.layers]
    checks = {
        "all_params_gradded": len(grads_ok) == len(named) == len(seen),
        "grads_nonzero": not zero_grad,
        "all_params_updated": not (set(pre_master) - moved),
        "groups_updated": len(rel) == len(group_names) and all(v > 0 for v in rel.values()),
        "ema_matches_formula": len(ema_pairs) == len(pre_teacher) and not ema_bad,
        "layer_kinds": kinds == list(cfg["model"].get("layer_types") or []),
    }
    # Success is aggregate: every rank must pass every check.
    flags = torch.tensor([float(ok) for ok in checks.values()],
                         device=accelerator.device)
    if accelerator.num_processes > 1:
        flags = accelerator.reduce(flags, reduction="sum")
    checks = {name: int(ok) == accelerator.num_processes
              for name, ok in zip(checks, flags.tolist())}
    payload = {
        "mode": "preflight", "scaled": False, "stage": stage,
        "step_ms": round(step_ms, 2), "losses": [_r(loss)],
        "config_fingerprint": trainer.config_fingerprint,
        "synthetic": {"bucket": bucket, "batch": batch, "times": args.times,
                      "channels": channels, "patch_len": patch_len, "acc": accum},
        "params": {"trainable": len(named), "moved": len(moved), "gradded": len(grads_ok),
                   "numel": sum(p.numel() for _, p in named)},
        "groups": {group_names[i]: {"params": group_sizes[i],
                                    "rel_update_norm": _r(rel.get(group_names[i]), 8)}
                   for i in range(len(group_names))},
        "checks": checks,
        "detail": {"unchanged": sorted(set(pre_master) - moved)[:10],
                   "zero_grad": zero_grad[:10], "ema_mismatch": ema_bad[:10],
                   "momentum": _r(momentum, 6), "kinds": kinds},
        "pass": all(checks.values()),
    }
    return payload, accelerator.is_main_process

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("musa", "cpu"), default="musa")
    parser.add_argument("--config", default=None, help="scout YAML: one ZeRO-2 update check")
    parser.add_argument("--times", type=int, default=30)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20270102)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        if args.config:
            raise SystemExit("--device cpu cannot run the DeepSpeed preflight")
        args.iters = 3
    else:
        try:
            _bootstrap_musa()
        except ImportError as exc:
            raise SystemExit(f"torch_musa unavailable ({exc}); use --device cpu")
    if args.iters < 1:
        raise SystemExit("--iters must be >= 1")
    torch.manual_seed(args.seed)
    if args.config:
        payload, is_main = preflight(args)
    else:
        payload, is_main = operators(args), True
    if not is_main:
        return 0
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
