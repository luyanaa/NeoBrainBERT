#!/usr/bin/env python3
"""NeoBrainBERT-29M v0.2 main pretraining launcher (hardened P0-1/P0-2/P0-3/P0-5).

Key guarantees:
  - P0-1: Uses strict ``read_l2_trainer_state`` (``exposure["valid_tokens"]``) and
    ``read_l1_metrics`` (top-level ``valid_tokens``); zero silent fallback to 0.
  - P0-2: Enforces ``max_checkpoints >= ceil(max_steps / save_steps) + 4`` so
    ``checkpoint.py`` rolling GC never deletes original L2 dirs or releases
    their ``exact_resume`` snapshot pins. Also maintains immutable hardlink
    sidecars + ``pinned_l2_manifest.json`` for 1.0B / 1.5B / 2.0B / FINAL.
  - P0-3: Explicit 5-state terminal classification (``COMPLETED``, ``PREEMPTED``,
    ``PAUSED``, ``DATA_EXHAUSTED``, ``FAILED``). ``l2_FINAL`` is published ONLY
    when ``COMPLETED`` passes exit-code, step, L2 COMMITTED, and L1 SHA256SUMS
    checks. Pre-existing mismatched ``l2_FINAL`` raises ``RuntimeError``.
  - P0-5: Preflight refuses ``--resume`` without a valid committed checkpoint,
    and refuses fresh launch into a non-empty run or L1 archive directory.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v0_2_29m.checkpoint_utils import (
    find_l1_final_bundle,
    read_l1_metrics,
    read_l2_trainer_state,
)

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


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _hardlink_tree(src: Path, dst: Path) -> None:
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


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"schema": "neobrainbert-29m-v0-2-pinned-l2/1", "pins": {}}


def _record_pin(
    manifest_path: Path,
    label: str,
    src_ckpt: Path,
    dst: Path,
    l2_info: Dict[str, Any],
) -> None:
    manifest = _load_manifest(manifest_path)
    manifest["pins"][label] = {
        "source_ckpt_dir": str(src_ckpt),
        "source_exists": src_ckpt.is_dir(),
        "hardlink_dir": str(dst),
        "snapshot_pin_id": l2_info.get("snapshot_pin_id"),
        "step": l2_info["step"],
        "valid_tokens": l2_info["valid_tokens"],
        "fresh_tokens_total": l2_info["fresh_tokens_total"],
        "committed_sha256": l2_info["committed_sha256"],
        "pinned_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    _write_json_atomic(manifest_path, manifest)


def _verify_or_publish_final_l2(ckpt_dir: Path, dst: Path, l2_info: Dict[str, Any]) -> None:
    """Publish ``l2_FINAL`` strictly; fail loudly if an existing FINAL disagrees."""
    if dst.exists():
        existing = read_l2_trainer_state(dst, verify=True)
        if (
            existing["step"] != l2_info["step"]
            or existing["committed_sha256"] != l2_info["committed_sha256"]
        ):
            raise RuntimeError(
                f"existing l2_FINAL ({dst}) mismatches current completed checkpoint ({ckpt_dir}): "
                f"existing step={existing['step']} sha={existing['committed_sha256'][:12]} vs "
                f"current step={l2_info['step']} sha={l2_info['committed_sha256'][:12]}"
            )
        return
    _hardlink_tree(ckpt_dir, dst)
    # Re-read copied tree to confirm integrity immediately.
    copied = read_l2_trainer_state(dst, verify=True)
    if copied["committed_sha256"] != l2_info["committed_sha256"]:
        raise RuntimeError(f"copied l2_FINAL SHA mismatch for {dst}")


def pin_due_checkpoints(
    run_dir: Path,
    pinned_root: Path,
    pinned: Set[str],
    *,
    verify: bool = True,
) -> List[str]:
    latest = run_dir / "latest_checkpoint"
    if not latest.exists():
        return []
    ckpt_dir = Path(os.path.realpath(latest))
    if not (ckpt_dir / "COMMITTED").is_file() or not (ckpt_dir / "trainer_state.json").is_file():
        return []
    l2_info = read_l2_trainer_state(ckpt_dir, verify=verify)
    vt = l2_info["valid_tokens"]
    step = l2_info["step"]
    newly_pinned: List[str] = []
    manifest_path = pinned_root / "pinned_l2_manifest.json"
    pinned_root.mkdir(parents=True, exist_ok=True)
    for label, thr in PIN_THRESHOLDS:
        if label in pinned or vt < thr:
            continue
        dst = pinned_root / f"l2_{label}_step_{step:06d}"
        if dst.exists():
            existing = read_l2_trainer_state(dst, verify=True)
            if existing["committed_sha256"] != l2_info["committed_sha256"] or existing["step"] != step:
                # Keep the earlier crossing pin if already pinned cleanly under another run.
                pinned.add(label)
                continue
        else:
            _hardlink_tree(ckpt_dir, dst)
        _record_pin(manifest_path, label, ckpt_dir, dst, l2_info)
        pinned.add(label)
        newly_pinned.append(label)
        print(f"[pin_l2] pinned {label} (step={step}, valid_tokens={vt}) -> {dst}", flush=True)
    return newly_pinned


def _watch_loop(run_dir: Path, pinned_root: Path, stop_evt: threading.Event, pinned: Set[str]) -> None:
    pinned_root.mkdir(parents=True, exist_ok=True)
    while not stop_evt.is_set():
        try:
            pin_due_checkpoints(run_dir, pinned_root, pinned, verify=True)
        except Exception as exc:
            print(f"[pin_l2][warn] watcher check failed: {type(exc).__name__}: {exc}", flush=True)
        stop_evt.wait(30.0)


def check_preflight(run_dir: Path, arch_dir: Path, *, resume: bool) -> Optional[Dict[str, Any]]:
    """Enforce P0-5 preflight guards before launching training."""
    if resume:
        latest = run_dir / "latest_checkpoint"
        if not latest.exists():
            raise FileNotFoundError(f"--resume requested but no latest_checkpoint in {run_dir}")
        ckpt_dir = Path(os.path.realpath(latest))
        l2_info = read_l2_trainer_state(ckpt_dir, verify=True)
        print(
            f"[preflight] resume verified: step={l2_info['step']} "
            f"valid_tokens={l2_info['valid_tokens']} pin_id={l2_info['snapshot_pin_id']}",
            flush=True,
        )
        return l2_info

    dirty_run = [
        name for name in ("latest_checkpoint", "checkpoints", "trainer_state.json", "stream_ledger.jsonl")
        if (run_dir / name).exists()
    ]
    if dirty_run:
        raise FileExistsError(
            f"refusing fresh run in non-empty run_dir {run_dir}: found {dirty_run}; "
            "use --resume or choose a clean directory"
        )
    if arch_dir.is_dir():
        existing_bundles = sorted(p.name for p in arch_dir.glob("T29V2_*") if p.is_dir())
        if existing_bundles:
            raise FileExistsError(
                f"refusing fresh run with existing L1 bundles in {arch_dir}: {existing_bundles[:5]}"
            )
    return None


def required_max_checkpoints(max_steps: int, save_steps: int, head_room: int = 4) -> int:
    if save_steps <= 0:
        return max(3, head_room)
    return max(3, int(math.ceil(max_steps / float(save_steps))) + int(head_room))


def finalize_run_outcome(
    *,
    rc: int,
    max_steps: int,
    run_dir: Path,
    arch_dir: Path,
    pinned_root: Path,
    status_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Classify terminal run state into COMPLETED/PREEMPTED/PAUSED/DATA_EXHAUSTED/FAILED.

    Publishes ``pinned_root/l2_FINAL`` ONLY in ``COMPLETED`` state.
    Raises ``RuntimeError`` if ``COMPLETED`` finds a conflicting pre-existing ``l2_FINAL``.
    """
    pinned_root.mkdir(parents=True, exist_ok=True)
    manifest_path = pinned_root / "pinned_l2_manifest.json"
    latest = run_dir / "latest_checkpoint"
    l2_info: Optional[Dict[str, Any]] = None
    l2_err: Optional[str] = None
    ckpt_dir: Optional[Path] = None
    if latest.exists():
        ckpt_dir = Path(os.path.realpath(latest))
        try:
            l2_info = read_l2_trainer_state(ckpt_dir, verify=True)
        except Exception as exc:
            l2_err = f"{type(exc).__name__}: {exc}"

    preempted_path = run_dir / "preempted.json"
    paused_path = run_dir / "paused_for_data.json"
    preempted_data = json.loads(preempted_path.read_text(encoding="utf-8")) if preempted_path.is_file() else None
    paused_data = json.loads(paused_path.read_text(encoding="utf-8")) if paused_path.is_file() else None

    l1_final_info: Optional[Dict[str, Any]] = None
    l1_err: Optional[str] = None
    try:
        l1_final_dir = find_l1_final_bundle(arch_dir)
        if l1_final_dir is not None:
            l1_final_info = read_l1_metrics(l1_final_dir, verify=True)
    except Exception as exc:
        l1_err = f"{type(exc).__name__}: {exc}"

    reasons: List[str] = []
    terminal_state = "FAILED"
    published_final = False
    published_exhausted: Optional[str] = None

    if rc != 0:
        terminal_state = "FAILED"
        reasons.append(f"subprocess exited with rc={rc}")
        if l2_err:
            reasons.append(f"l2_error={l2_err}")
    elif l2_info is None:
        terminal_state = "FAILED"
        reasons.append(l2_err or "no valid committed latest_checkpoint")
    elif preempted_data is not None and int(preempted_data.get("step", -1)) == l2_info["step"] and l2_info["step"] < max_steps:
        terminal_state = "PREEMPTED"
        reasons.append(f"preempted cleanly at step={l2_info['step']}/{max_steps}")
    elif paused_data is not None and l2_info["step"] < max_steps:
        terminal_state = "PAUSED"
        reasons.append(f"paused_for_data at step={l2_info['step']}/{max_steps}")
    elif l2_info["step"] == max_steps:
        if l1_err:
            terminal_state = "FAILED"
            reasons.append(f"L1 FINAL validation failed: {l1_err}")
        elif l1_final_info is None:
            terminal_state = "FAILED"
            reasons.append(f"L2 reached max_steps={max_steps} but L1 *_FINAL bundle is missing in {arch_dir}")
        elif l1_final_info["step"] != l2_info["step"]:
            terminal_state = "FAILED"
            reasons.append(
                f"L1 FINAL step ({l1_final_info['step']}) != L2 step ({l2_info['step']})"
            )
        else:
            final_dst = pinned_root / "l2_FINAL"
            assert ckpt_dir is not None
            # Raises RuntimeError loudly if existing l2_FINAL disagrees!
            _verify_or_publish_final_l2(ckpt_dir, final_dst, l2_info)
            _record_pin(manifest_path, "FINAL", ckpt_dir, final_dst, l2_info)
            terminal_state = "COMPLETED"
            published_final = True
            print(f"[pin_l2] verified and published COMPLETED l2_FINAL (step={l2_info['step']}) -> {final_dst}", flush=True)
    else:
        stream_state = str((l2_info.get("stream_state") or {}).get("stream_state", ""))
        if stream_state == "eof":
            terminal_state = "DATA_EXHAUSTED"
            ex_dst = pinned_root / f"l2_DATA_EXHAUSTED_step_{l2_info['step']:06d}"
            assert ckpt_dir is not None
            if not ex_dst.exists():
                _hardlink_tree(ckpt_dir, ex_dst)
            _record_pin(manifest_path, f"DATA_EXHAUSTED_{l2_info['step']:06d}", ckpt_dir, ex_dst, l2_info)
            published_exhausted = str(ex_dst)
            reasons.append(f"stream EOF at step={l2_info['step']}/{max_steps}; pinned independent termination point")
        else:
            terminal_state = "FAILED"
            reasons.append(
                f"stopped early at step={l2_info['step']}/{max_steps} with stream_state={stream_state!r}"
            )

    status = {
        "schema": "neobrainbert-29m-v0-2-run-status/1",
        "terminal_state": terminal_state,
        "exit_code": int(rc),
        "max_steps": int(max_steps),
        "l2_step": None if l2_info is None else l2_info["step"],
        "l2_valid_tokens": None if l2_info is None else l2_info["valid_tokens"],
        "l2_committed_sha256": None if l2_info is None else l2_info["committed_sha256"],
        "l1_final_step": None if l1_final_info is None else l1_final_info["step"],
        "l1_final_valid_tokens": None if l1_final_info is None else l1_final_info["valid_tokens"],
        "published_l2_final": published_final,
        "published_data_exhausted": published_exhausted,
        "reasons": reasons,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    out_status = status_path or (run_dir.parent / "run_status.json")
    _write_json_atomic(out_status, status)
    print(f"[main_29m_v0_2] terminal_state={terminal_state} status={out_status} reasons={reasons}", flush=True)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANT_CONFIGS), required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True)
    parser.add_argument("--save-steps", type=int, default=500)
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

    check_preflight(run_dir, arch_dir, resume=args.resume)

    cfg_yaml = yaml.safe_load((REPO_ROOT / VARIANT_CONFIGS[args.variant]).read_text(encoding="utf-8"))
    cfg_max_ckpts = int(cfg_yaml.get("trainer", {}).get("max_checkpoints", 3))
    min_ckpts = required_max_checkpoints(args.max_steps, args.save_steps, head_room=4)
    effective_max_ckpts = max(cfg_max_ckpts, min_ckpts)

    sets: List[str] = [
        f"optimizer.lr={args.lr}",
        f"trainer.max_steps={args.max_steps}",
        f"scheduler.decay_steps={args.max_steps}",
        f"scheduler.warmup_steps={args.warmup_steps}",
        f"trainer.save_steps={args.save_steps}",
        f"trainer.max_checkpoints={effective_max_ckpts}",
        "trainer.strict_resume=true",
        "trainer.step_telemetry=true",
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
    print(
        f"[main_29m_v0_2] launching variant={args.variant} lr={args.lr} "
        f"steps={args.max_steps} warmup={args.warmup_steps} "
        f"save_steps={args.save_steps} max_checkpoints={effective_max_ckpts}",
        flush=True,
    )
    rc = 1
    try:
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)
    finally:
        stop_evt.set()
        watcher.join(timeout=10.0)
        try:
            pin_due_checkpoints(run_dir, pinned_root, pinned, verify=True)
        except Exception as exc:
            print(f"[pin_l2][warn] final threshold pin check failed: {type(exc).__name__}: {exc}", flush=True)
    status = finalize_run_outcome(
        rc=rc,
        max_steps=args.max_steps,
        run_dir=run_dir,
        arch_dir=arch_dir,
        pinned_root=pinned_root,
        status_path=logs_root / "run_status.json",
    )
    if rc != 0:
        return rc
    return 0 if status["terminal_state"] in ("COMPLETED", "PREEMPTED", "PAUSED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
