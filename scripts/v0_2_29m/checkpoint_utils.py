"""Strict, fail-loud L1 and L2 checkpoint readers for NeoBrainBERT-29M v0.2.

Two distinct schemas exist in this repo and MUST never be conflated:
  - L1 ``metrics.json``: ``valid_tokens`` and ``fresh_valid_tokens`` are top-level.
  - L2 ``trainer_state.json``: ``valid_tokens`` lives under ``exposure["valid_tokens"]``.

Silent fallback to ``0`` is forbidden everywhere in this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from neobert.eeg.checkpoint import validate as validate_l2_checkpoint
from neobert.eeg.milestones import verify_sha256sums as verify_l1_bundle

__all__ = [
    "require_int",
    "read_l2_trainer_state",
    "read_l1_metrics",
    "find_l1_final_bundle",
    "dir_size_bytes",
]


def require_int(mapping: Dict[str, Any], key: str, *, context: str) -> int:
    if key not in mapping:
        raise KeyError(f"missing required integer field {key!r} in {context}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"field {key!r} in {context} must be int-like, got {type(val).__name__}: {val!r}")
    if isinstance(val, float) and not val.is_integer():
        raise ValueError(f"field {key!r} in {context} is non-integer float: {val!r}")
    return int(val)


def read_l2_trainer_state(ckpt_dir: Path, *, verify: bool = False) -> Dict[str, Any]:
    """Read and strictly validate an L2 ``checkpoint_*`` directory."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"L2 checkpoint directory does not exist: {ckpt_dir}")
    ts_path = ckpt_dir / "trainer_state.json"
    committed_path = ckpt_dir / "COMMITTED"
    manifest_path = ckpt_dir / "manifest.json"
    for req in (ts_path, committed_path, manifest_path):
        if not req.is_file():
            raise FileNotFoundError(f"L2 checkpoint missing required file {req.name}: {ckpt_dir}")
    if verify:
        validate_l2_checkpoint(ckpt_dir)

    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    if not isinstance(ts, dict):
        raise ValueError(f"L2 trainer_state.json is not a JSON object: {ts_path}")
    ctx = str(ts_path)
    step = require_int(ts, "step", context=ctx)
    exposure = ts.get("exposure")
    if not isinstance(exposure, dict):
        raise KeyError(f"missing required mapping 'exposure' in {ctx}")
    valid_tokens = require_int(exposure, "valid_tokens", context=f"{ctx}['exposure']")
    fresh_tokens_total = require_int(ts, "fresh_tokens_total", context=ctx)
    total_skipped_steps = require_int(ts, "total_skipped_steps", context=ctx)
    stream_state = ts.get("stream_state")
    if stream_state is not None and not isinstance(stream_state, dict):
        raise TypeError(f"stream_state in {ctx} must be dict or None")
    eff_tgt = ts.get("effective_target_tokens_total")
    wall_s = ts.get("wall_seconds_total")
    return {
        "ckpt_dir": str(ckpt_dir),
        "step": step,
        "valid_tokens": valid_tokens,
        "fresh_tokens_total": fresh_tokens_total,
        "total_skipped_steps": total_skipped_steps,
        "effective_target_tokens_total": None if eff_tgt is None else int(eff_tgt),
        "wall_seconds_total": None if wall_s is None else float(wall_s),
        "committed_sha256": committed_path.read_text(encoding="utf-8").strip(),
        "config_fingerprint": ts.get("config_fingerprint"),
        "stream_state": stream_state,
        "snapshot_pin_id": (stream_state or {}).get("snapshot_pin_id"),
        "raw": ts,
    }


def read_l1_metrics(l1_bundle_dir: Path, *, verify: bool = False) -> Dict[str, Any]:
    """Read and strictly validate an L1 milestone bundle directory."""
    l1_bundle_dir = Path(l1_bundle_dir)
    if not l1_bundle_dir.is_dir():
        raise FileNotFoundError(f"L1 bundle directory does not exist: {l1_bundle_dir}")
    metrics_path = l1_bundle_dir / "metrics.json"
    sums_path = l1_bundle_dir / "SHA256SUMS"
    for req in (metrics_path, sums_path):
        if not req.is_file():
            raise FileNotFoundError(f"L1 bundle missing required file {req.name}: {l1_bundle_dir}")
    if verify:
        verify_l1_bundle(l1_bundle_dir)

    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(m, dict):
        raise ValueError(f"L1 metrics.json is not a JSON object: {metrics_path}")
    ctx = str(metrics_path)
    step = require_int(m, "step", context=ctx)
    valid_tokens = require_int(m, "valid_tokens", context=ctx)
    fresh_valid_tokens = require_int(m, "fresh_valid_tokens", context=ctx)
    last_diag = m.get("last_diagnostics")
    if not isinstance(last_diag, dict):
        raise KeyError(f"missing required mapping 'last_diagnostics' in {ctx}")
    return {
        "bundle_dir": str(l1_bundle_dir),
        "milestone_label": m.get("milestone_label"),
        "trigger_kind": m.get("trigger_kind"),
        "step": step,
        "valid_tokens": valid_tokens,
        "fresh_valid_tokens": fresh_valid_tokens,
        "last_diagnostics": last_diag,
        "config_fingerprint": m.get("config_fingerprint"),
        "raw": m,
    }


def find_l1_final_bundle(l1_dir: Path) -> Optional[Path]:
    """Return the unique ``*_FINAL`` L1 bundle in ``l1_dir``, or ``None``."""
    l1_dir = Path(l1_dir)
    if not l1_dir.is_dir():
        return None
    finals = sorted(p for p in l1_dir.glob("*_FINAL") if p.is_dir())
    if len(finals) > 1:
        raise ValueError(f"expected at most one *_FINAL bundle in {l1_dir}, found: {finals}")
    return finals[0] if finals else None


def dir_size_bytes(path: Path) -> int:
    """Sum physical file sizes under ``path`` (regular files only, no double-count of symlinks)."""
    path = Path(path)
    if not path.exists():
        return 0
    seen_inodes = set()
    total = 0
    for item in path.rglob("*"):
        if item.is_symlink() or not item.is_file():
            continue
        st = item.stat()
        key = (st.st_dev, st.st_ino)
        if key in seen_inodes:
            continue
        seen_inodes.add(key)
        total += int(st.st_size)
    return total
