"""Pair the scout controls once on CPU; training ranks strictly load those bytes."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .milestones import _sha256_file
from .scout_model import build_scout_trunk


def protocol_digest(cfg):
    """Include LR, decay and warmup (not covered by the normal resume fingerprint)."""
    fields = ("model", "objective", "masking", "schedule", "optimizer", "scheduler", "data", "stream")
    locked = {k: copy.deepcopy(cfg[k]) for k in fields}
    # Mount paths differ across hosts/replicas; dataset_manifest_sha256 binds the snapshot.
    if isinstance(locked.get("data"), dict):
        locked["data"].pop("corpus_dir", None)
    if isinstance(locked.get("stream"), dict):
        locked["stream"].pop("cache_dir", None)
        locked["stream"].pop("staging_dir", None)
    trainer = cfg["trainer"]
    locked["trainer"] = {k: trainer.get(k) for k in (
        "max_steps", "seed", "mixed_precision", "gradient_accumulation_steps", "grad_clip",
        "optimization", "exposure", "strict_resume", "resume_ignore_fingerprint",
    )}
    return hashlib.sha256(json.dumps(locked, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_matched_scout(cfg, stream_consumer=None):
    """Called before EMATarget, AdamW and ZeRO construction, including on resume."""
    control = cfg["governance"]
    if protocol_digest(cfg) != control["protocol_sha256"]:
        raise ValueError("v0.3 scout training protocol differs from its matched step 0")
    if stream_consumer is not None:
        # The cloned g2499 snapshot is numbered 0 locally; compare the exact
        # dataset manifest in the same canonical format as the Safe L1.
        metadata = json.dumps(dict(stream_consumer.dataset.meta), indent=2, sort_keys=True, default=str)
        if hashlib.sha256(metadata.encode()).hexdigest() != control["dataset_manifest_sha256"]:
            raise ValueError("scout stream is not the pinned Safe g2499 snapshot")
        if stream_consumer.world_size != control["world_size"]:
            raise ValueError("scout world size differs from Safe")
    root = Path(cfg["trainer"]["scout_init_dir"])
    for component in ("student", "predictor"):
        if _sha256_file(root / f"{component}.safetensors") != control["matched_sha256"][component]:
            raise ValueError(f"scout step-0 SHA-256 mismatch: {component}")
    trunk = build_scout_trunk(cfg["model"])
    trunk.load_state_dict(load_file(str(root / "student.safetensors")), strict=True)
    return trunk, load_file(str(root / "predictor.safetensors"))


@torch.no_grad()
def match_student(trunk, safe_state, seed: int):
    """Match by semantic role, *not* shape. Return a complete source/destination ledger."""
    novel = {}
    cfg = trunk.config
    for i, (kind, layer) in enumerate(zip(cfg.layer_types, trunk.encoder.layers, strict=True)):
        if kind not in ("c", "x"):
            continue
        # Separate random streams by absolute slot, not consumption order. A3
        # and its pure parent start identical in every retained local slot.
        slot_seed = seed * 1000 + i + 1
        rng = torch.Generator(device="cpu").manual_seed(slot_seed)
        if kind == "c":
            novel[f"encoder.layers.{i}.attn."] = slot_seed
            conv, first, out = layer.attn.dw_conv, layer.attn.in_proj, layer.attn.wo
        else:
            novel[f"encoder.layers.{i}."] = slot_seed
            conv, first, out = layer.dwconv, layer.pw1, layer.pw2
        nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5), generator=rng)
        for proj in (first, out):
            nn.init.normal_(proj.weight, std=0.02, generator=rng)
        if kind == "c" and cfg.fix_init_weight:
            out.weight.div_(math.sqrt(2 * (i + 1)))

    state = trunk.state_dict()
    shared = {k for k in state if not k.startswith(tuple(novel))}
    if shared != {k for k in safe_state if not k.startswith(tuple(novel))}:
        raise ValueError("unexpected unmatched tensors outside the replaced temporal modules")
    for name in shared:
        src, dst = safe_state[name], state[name]
        if (src.shape, src.dtype) != (dst.shape, dst.dtype):
            raise ValueError(f"incompatible shared tensor: {name}")
        dst.copy_(src)
    return {
        "new_module_seeds": novel,
        "safe_only": {k: list(v.shape) for k, v in safe_state.items() if k not in shared},
        "student": {k: {"shape": list(v.shape), "source": "safe" if k in shared else "new"}
                    for k, v in state.items()},
    }
