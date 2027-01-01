#!/usr/bin/env python3
"""NeoBrainBERT-29M v0.2 main pretraining launcher with pinned L2 milestone sidecar.

Pins immutable hardlink copies of rolling L2 recovery checkpoints crossing
1.0B, 1.5B, 2.0B, and FINAL into ``<output_dir>/../pinned_l2/`` so
``max_checkpoints=3`` never deletes them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[2]
VARIANT_CONFIGS = {
    "safe": "conf/v0_2_29m/pretrain_29m_v0_2_safe.yaml",
    "guard": "conf/v0_2_29m/pretrain_29m_v0_2_guard.yaml",
}
DEFAULT_STREAM_CFG = "conf/ablation_5m/stream_frozen_g2499.yaml"
DEFAULT_ACCEL_CFG = "conf/accelerate_eeg_musa_4gpu_auto.yaml"
PIN_THRESHOLDS = (
    ("1000M", 1_000_000_000),
    ("1500M", 1_500_000_000),
    ("2000M", 2_000_000_000),
)


def _hardlink_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    tmp = dst.with_name(f".tmp-{dst.name}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = tmp / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)
    os.rename(tmp, dst)


def _pin_due_checkpoints(run_dir: Path, pinned_root: Path, pinned: Set[str]) -> None:
    latest = run_dir / "latest_checkpoint"
    if not latest.exists():
        return
    ckpt_dir = Path(os.path.realpath(latest))
    ts_path = ckpt_dir / "trainer_state.json"
    if not ts_path.is_file():
        return
    try:
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        vt = int((ts.get("exposure_summary") or {}).get("valid_tokens") or ts.get("valid_tokens") or 0)
        step = int(ts.get("step") or 0)
    except Exception:
        return
    for label, thr in PIN_THRESHOLDS:
        if label not in pinned and vt >= thr:
            dst = pinned_root / f"l2_{label}_step_{step:06d}"
            _hardlink_tree(ckpt_dir, dst)
            pinned.add(label)
            print(f"[pin_l2] pinned {label} (step={step}, valid_tokens={vt}) -> {dst}", flush=True)


def _watch_loop(run_dir: Path, pinned_root: Path, stop_evt: threading.Event, pinned: Set[str]) -> None:
    pinned_root.mkdir(parents=True, exist_ok=True)
    while not stop_evt.is_set():
        _pin_due_checkpoints(run_dir, pinned_root, pinned)
        stop_evt.wait(30.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANT_CONFIGS), required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--logs-root", type=Path, default=None)
    parser.add_argument("--arch-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    logs_root = args.logs_root or Path(f"/root/autodl-tmp/NeoBERT_logs/pretrain_29m_v0_2/{args.variant}")
    arch_dir = args.arch_dir or Path(f"/root/autodl-tmp/NeoBERT_archive/l1_29m_v0_2_{args.variant}")
    run_dir = logs_root / "run"
    pinned_root = logs_root / "pinned_l2"
    run_dir.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)

    sets: List[str] = [
        f"optimizer.lr={args.lr}",
        f"trainer.max_steps={args.max_steps}",
        f"scheduler.decay_steps={args.max_steps}",
        f"scheduler.warmup_steps={args.warmup_steps}",
        f"trainer.seed={args.seed}",
        f"trainer.output_dir={run_dir}",
        f"trainer.milestones.dir={arch_dir}",
        f"trainer.stop_request_path={run_dir / 'stop_requested.json'}",
    ]
    if args.resume:
        sets.append("trainer.resume=true")

    cmd = [
        "accelerate", "launch",
        "--config_file", DEFAULT_ACCEL_CFG,
        "scripts/train_musa.py",
        "--config", VARIANT_CONFIGS[args.variant],
        "--stream-config", DEFAULT_STREAM_CFG,
    ]
    for s in sets:
        cmd += ["--set", s]

    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    pinned: Set[str] = set()
    stop_evt = threading.Event()
    watcher = threading.Thread(target=_watch_loop, args=(run_dir, pinned_root, stop_evt, pinned), daemon=True)
    watcher.start()
    print(f"[main_29m_v0_2] launching variant={args.variant} lr={args.lr} steps={args.max_steps} warmup={args.warmup_steps}", flush=True)
    try:
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)
    finally:
        stop_evt.set()
        watcher.join(timeout=10.0)
        _pin_due_checkpoints(run_dir, pinned_root, pinned)
        latest = run_dir / "latest_checkpoint"
        if latest.exists():
            ckpt_dir = Path(os.path.realpath(latest))
            _hardlink_tree(ckpt_dir, pinned_root / "l2_FINAL")
            print(f"[pin_l2] pinned FINAL -> {pinned_root / 'l2_FINAL'}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
