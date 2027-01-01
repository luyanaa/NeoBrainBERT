#!/usr/bin/env python3
"""NeoBrainBERT-29M v0.2 main pretraining launcher (hardened P0-1/P0-2/P0-3/P0-5 + monitoring).

Key guarantees:
  - P0-1: Strict ``read_l2_trainer_state`` (``exposure["valid_tokens"]``) and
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
  - Monitoring: 60s ``gpu_monitor.jsonl`` (VRAM/util/temp via ``mthreads-gmi``)
    and engineering-only ``alerts.jsonl`` (disk <40GB, temp >=85C, sustained
    <5% GPU util after 30m startup/resume grace window, skips/non-finite).
    NEVER auto-stops on scientific trends (PR drop, DC rise, Guard loss > Safe).
  - 3 Official Budgets in ``run_status.json``:
    ``global_valid_token_draws``, ``global_effective_target_token_draws``, ``gpu_hours``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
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
    "unscaled": "conf/v0_2_29m/pretrain_29m_v0_2_unscaled.yaml",
}
DEFAULT_STREAM_CFG = "conf/ablation_5m/stream_frozen_g2499.yaml"
DEFAULT_ACCEL_CFG = "conf/accelerate_eeg_musa_4gpu_auto.yaml"
PIN_THRESHOLDS = (
    ("1000M", 1_000_000_000),
    ("1500M", 1_500_000_000),
    ("2000M", 2_000_000_000),
)
NUM_GPUS = 4
STARTUP_GRACE_SECONDS = 1800.0  # 30m grace for deep SHA verify on resume
LOW_UTIL_ALERT_SECONDS = 600.0  # >10m sustained <5% util after grace
TEMP_ALERT_C = 85.0
DISK_FREE_ALERT_GB = 40.0
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")


def _query_gpus() -> List[Dict[str, Any]]:
    """Query per-GPU memory (MiB), utilization (%), and temperature (C) via mthreads-gmi."""
    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=index,memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except Exception:
        return []
    rows: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        nums = []
        for p in parts[:4]:
            m = _NUM_RE.search(p)
            nums.append(float(m.group(0)) if m else None)
        if nums[0] is None:
            continue
        rows.append(
            {
                "index": int(nums[0]),
                "memory_mib": None if nums[1] is None else int(nums[1]),
                "util_pct": nums[2],
                "temp_c": nums[3],
            }
        )
    return rows


def _query_free_gb(path: Path) -> Optional[float]:
    try:
        target = path if path.exists() else path.parent
        return round(shutil.disk_usage(target).free / float(1024**3), 2)
    except Exception:
        return None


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
        "effective_target_tokens_total": l2_info.get("effective_target_tokens_total"),
        "wall_seconds_total": l2_info.get("wall_seconds_total"),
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
                pinned.add(label)
                continue
        else:
            _hardlink_tree(ckpt_dir, dst)
        _record_pin(manifest_path, label, ckpt_dir, dst, l2_info)
        pinned.add(label)
        newly_pinned.append(label)
        print(f"[pin_l2] pinned {label} (step={step}, valid_tokens={vt}) -> {dst}", flush=True)
    return newly_pinned


class _MonitorState:
    def __init__(self) -> None:
        self.peak_vram_mib: Optional[int] = None
        self.peak_temp_c: Optional[float] = None
        self.lock = threading.Lock()


def _gpu_and_health_loop(
    logs_root: Path,
    run_dir: Path,
    stop_evt: threading.Event,
    mon_state: _MonitorState,
) -> None:
    """60s GPU + engineering health monitor (alerts only; NEVER auto-stops)."""
    t_start = time.monotonic()
    low_util_since: Optional[float] = None
    last_alert_ts: Dict[str, float] = {}
    last_skips_seen = 0
    gpu_log = logs_root / "gpu_monitor.jsonl"
    alerts_log = logs_root / "alerts.jsonl"

    def _emit_alert(kind: str, detail: Dict[str, Any], cooldown_s: float = 300.0) -> None:
        now = time.monotonic()
        if now - last_alert_ts.get(kind, -1e9) < cooldown_s:
            return
        last_alert_ts[kind] = now
        rec = {
            "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "kind": kind,
            "detail": detail,
        }
        _append_jsonl(alerts_log, rec)
        print(f"[ALERT:{kind}] {detail}", flush=True)

    while not stop_evt.is_set():
        elapsed = time.monotonic() - t_start
        gpus = _query_gpus()
        free_gb = _query_free_gb(logs_root)
        if gpus:
            mems = [g["memory_mib"] for g in gpus if g["memory_mib"] is not None]
            temps = [g["temp_c"] for g in gpus if g["temp_c"] is not None]
            utils = [g["util_pct"] for g in gpus if g["util_pct"] is not None]
            with mon_state.lock:
                if mems:
                    mx = max(mems)
                    mon_state.peak_vram_mib = mx if mon_state.peak_vram_mib is None else max(mon_state.peak_vram_mib, mx)
                if temps:
                    mt = max(temps)
                    mon_state.peak_temp_c = mt if mon_state.peak_temp_c is None else max(mon_state.peak_temp_c, mt)
            _append_jsonl(
                gpu_log,
                {
                    "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "elapsed_s": round(elapsed, 1),
                    "free_gb": free_gb,
                    "gpus": gpus,
                },
            )
            if temps and max(temps) >= TEMP_ALERT_C:
                _emit_alert("gpu_thermal_high", {"max_temp_c": max(temps), "threshold_c": TEMP_ALERT_C})
            if elapsed >= STARTUP_GRACE_SECONDS and utils:
                if max(utils) < 5.0:
                    if low_util_since is None:
                        low_util_since = time.monotonic()
                    elif time.monotonic() - low_util_since >= LOW_UTIL_ALERT_SECONDS:
                        _emit_alert(
                            "gpu_low_util_sustained",
                            {"max_util_pct": max(utils), "low_seconds": round(time.monotonic() - low_util_since, 1)},
                            cooldown_s=600.0,
                        )
                else:
                    low_util_since = None
        if free_gb is not None and free_gb < DISK_FREE_ALERT_GB:
            _emit_alert("disk_free_low", {"free_gb": free_gb, "threshold_gb": DISK_FREE_ALERT_GB})

        # Check latest telemetry line for non-finite loss (alert only).
        tel_path = run_dir / "step_telemetry.jsonl"
        if tel_path.is_file():
            try:
                lines = tel_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines:
                    last = json.loads(lines[-1])
                    loss = last.get("loss")
                    if loss is None or not math.isfinite(float(loss)):
                        _emit_alert("telemetry_nonfinite_loss", {"step": last.get("step"), "loss": loss})
            except Exception:
                pass
        # Check latest L2 skipped steps counter (alert only).
        latest = run_dir / "latest_checkpoint"
        if latest.exists():
            try:
                info = read_l2_trainer_state(Path(os.path.realpath(latest)), verify=False)
                if info["total_skipped_steps"] > last_skips_seen:
                    last_skips_seen = info["total_skipped_steps"]
                    _emit_alert("l2_skipped_steps", {"step": info["step"], "total_skipped_steps": last_skips_seen})
            except Exception:
                pass

        stop_evt.wait(60.0)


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
    wall_seconds: Optional[float] = None,
    peak_vram_max_mib: Optional[int] = None,
    peak_temp_c: Optional[float] = None,
    world_size: int = NUM_GPUS,
) -> Dict[str, Any]:
    """Classify terminal run state into COMPLETED/PREEMPTED/PAUSED/DATA_EXHAUSTED/FAILED."""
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
            reasons.append(f"L1 FINAL step ({l1_final_info['step']}) != L2 step ({l2_info['step']})")
        else:
            final_dst = pinned_root / "l2_FINAL"
            assert ckpt_dir is not None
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
            reasons.append(f"stopped early at step={l2_info['step']}/{max_steps} with stream_state={stream_state!r}")

    eff_wall = (
        l2_info["wall_seconds_total"]
        if (l2_info is not None and l2_info.get("wall_seconds_total") is not None)
        else wall_seconds
    )
    gpu_hours = None if eff_wall is None else round((float(eff_wall) * float(world_size)) / 3600.0, 4)
    status = {
        "schema": "neobrainbert-29m-v0-2-run-status/2",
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
        "budgets": {
            "global_valid_token_draws": None if l2_info is None else l2_info["valid_tokens"],
            "global_effective_target_token_draws": None if l2_info is None else l2_info.get("effective_target_tokens_total"),
            "gpu_hours": gpu_hours,
            "wall_seconds": None if eff_wall is None else round(float(eff_wall), 2),
            "peak_vram_max_mib": peak_vram_max_mib,
            "peak_temp_c": peak_temp_c,
        },
        "reasons": reasons,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    out_status = status_path or (run_dir.parent / "run_status.json")
    _write_json_atomic(out_status, status)
    print(f"[main_29m_v0_2] terminal_state={terminal_state} status={out_status} budgets={status['budgets']} reasons={reasons}", flush=True)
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
    mon_state = _MonitorState()
    stop_evt = threading.Event()
    watcher = threading.Thread(target=_watch_loop, args=(run_dir, pinned_root, stop_evt, pinned), daemon=True)
    gpu_mon = threading.Thread(target=_gpu_and_health_loop, args=(logs_root, run_dir, stop_evt, mon_state), daemon=True)
    watcher.start()
    gpu_mon.start()
    train_log = logs_root / "train.log"
    print(
        f"[main_29m_v0_2] launching variant={args.variant} lr={args.lr} "
        f"steps={args.max_steps} warmup={args.warmup_steps} "
        f"save_steps={args.save_steps} max_checkpoints={effective_max_ckpts} log={train_log}",
        flush=True,
    )
    t0 = time.monotonic()
    rc = 1
    try:
        with train_log.open("a" if args.resume else "w", encoding="utf-8") as lf:
            lf.write(f"\n# CMD: {' '.join(cmd)}\n")
            lf.flush()
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    finally:
        wall_s = time.monotonic() - t0
        stop_evt.set()
        watcher.join(timeout=10.0)
        gpu_mon.join(timeout=10.0)
        try:
            pin_due_checkpoints(run_dir, pinned_root, pinned, verify=True)
        except Exception as exc:
            print(f"[pin_l2][warn] final threshold pin check failed: {type(exc).__name__}: {exc}", flush=True)
    with mon_state.lock:
        peak_vram = mon_state.peak_vram_mib
        peak_temp = mon_state.peak_temp_c
    status = finalize_run_outcome(
        rc=rc,
        max_steps=args.max_steps,
        run_dir=run_dir,
        arch_dir=arch_dir,
        pinned_root=pinned_root,
        status_path=logs_root / "run_status.json",
        wall_seconds=wall_s,
        peak_vram_max_mib=peak_vram,
        peak_temp_c=peak_temp,
        world_size=NUM_GPUS,
    )
    if rc != 0:
        return rc
    return 0 if status["terminal_state"] in ("COMPLETED", "PREEMPTED", "PAUSED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
