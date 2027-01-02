#!/usr/bin/env python3
"""ConvNeXt-5M architecture scout launcher (hardened P0-1/2/3/5 + protocol_digest + auto eval).

Reuses the hardened v0.3 operational helpers from ``scripts/v0_3_29m/run_29m_v0_3_scout.py``
and ``scripts/v0_2_29m/run_29m_v0_2_main.py``. Strictly HOLD until user approves GPU execution.

Stages:
  lr_scout  Isolated 505-step (100M valid token, 25 warmup, decay_steps=505) LR check in
            ``<logs-root>_lr_scout_100M`` with recomputed ``pilot_only=true`` config (never
            mutates ``matched_random/``). Exports final L1 into isolated dir and runs
            ``scripts/ablation_5m/eval_fixed_jepa.py``.
  main_1b   Strict 5,045-step (1.0004B valid token, 252 warmup) run matching Stage 2 / 2.5
            ``A0_TS`` & ``A1_CONV``, asserting ``protocol_digest`` invariance before launch
            and running ``eval_fixed_jepa.py`` upon completion.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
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

from neobert.eeg.scout_init import protocol_digest
from neobert.eeg.train import _apply_override
from scripts.v0_2_29m.checkpoint_utils import read_l1_metrics
from scripts.v0_2_29m.run_29m_v0_2_main import (
    NUM_GPUS,
    _MonitorState,
    _gpu_and_health_loop,
    _watch_loop,
    _write_json_atomic,
    pin_due_checkpoints,
    required_max_checkpoints,
)
from scripts.v0_3_29m.run_29m_v0_3_scout import (
    DEFAULT_ACCEL_CFG,
    _build_accelerate_cmd,
    _build_dry_run_cmd,
    check_preflight,
    finalize_run_outcome,
)

PROFILE_CHOICES = (
    "A2_CNX_lr1e-3",
    "A2_CNX_lr5e-4",
    "A2_CNX_lr1p5e-4",
    "A3_CNXH_lr1e-3",
)
DEFAULT_DATA_ROOT = Path("/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499")
LR_SCOUT_STEPS = 505
LR_SCOUT_WARMUP = 25
LR_SCOUT_MILESTONES = [0, 100_000_000]


def _default_bundle_dir(profile: str) -> Path:
    return REPO_ROOT / "checkpoints" / "NeoBrainBERT-5M-v0.3" / profile / "matched_random"


def _default_logs_root(profile: str) -> Path:
    return Path(f"/root/autodl-tmp/NeoBERT_logs/v0_3_convnext_5m/{profile}")


def _default_arch_dir(profile: str) -> Path:
    return Path(f"/root/autodl-tmp/NeoBERT_archive/l1_5m_v0_3_{profile}")


def build_5m_launch_plan(
    *,
    profile: str,
    stage: str,
    bundle_dir: Path,
    data_root: Path,
    logs_root: Path,
    arch_dir: Path,
    save_steps: int = 1000,
    resume: bool = False,
    verify_bundle: bool = True,
) -> Dict[str, Any]:
    """Validate bundle, build isolated lr_scout or strict main_1b plan, and check protocol_digest."""
    if stage not in ("lr_scout", "main_1b"):
        raise ValueError(f"unknown stage {stage!r}; expected 'lr_scout' or 'main_1b'")
    bundle_dir = bundle_dir.resolve()
    data_root = data_root.resolve() if str(data_root).startswith("/") and data_root.exists() else data_root
    if verify_bundle:
        read_l1_metrics(bundle_dir, verify=True)

    cfg_path = bundle_dir / "training_config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing training_config.yaml in {bundle_dir}")
    orig_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    gov = orig_cfg.get("governance") or {}
    if gov.get("scout_arm") != profile:
        raise ValueError(f"bundle scout_arm={gov.get('scout_arm')!r} != requested profile={profile!r}")
    expected_orig_digest = str(gov.get("protocol_sha256", ""))
    if not expected_orig_digest or protocol_digest(orig_cfg) != expected_orig_digest:
        raise ValueError(f"bundle training_config.yaml failed internal protocol_digest check: {cfg_path}")

    bundle_prefix = f"{orig_cfg['trainer']['milestones']['prefix']}_"
    eff_logs_root = logs_root
    eff_run_dir = eff_logs_root / "run"
    eff_arch_dir = arch_dir

    if stage == "lr_scout":
        pilot_only = True
        eff_max_steps = LR_SCOUT_STEPS
        eff_save_steps = min(int(save_steps), LR_SCOUT_STEPS)
        launch_cfg = copy.deepcopy(orig_cfg)
        launch_cfg["trainer"]["max_steps"] = eff_max_steps
        launch_cfg["scheduler"]["warmup_steps"] = LR_SCOUT_WARMUP
        launch_cfg["scheduler"]["decay_steps"] = eff_max_steps
        launch_cfg["trainer"]["milestones"]["enabled"] = True
        launch_cfg["trainer"]["milestones"]["dir"] = str(eff_arch_dir)
        launch_cfg["trainer"]["milestones"]["thresholds"] = list(LR_SCOUT_MILESTONES)
        launch_cfg["trainer"]["milestones"]["export_final"] = True
        launch_cfg["data"]["corpus_dir"] = str(data_root / "corpus")
        launch_cfg["stream"]["cache_dir"] = str(data_root / "cache")
        launch_cfg["stream"]["staging_dir"] = str(data_root / "staging")
        launch_cfg["trainer"]["output_dir"] = str(eff_run_dir)
        launch_cfg["trainer"]["stop_request_path"] = str(eff_run_dir / "stop_requested.json")
        launch_cfg["trainer"]["scout_init_dir"] = str(bundle_dir)
        launch_cfg["governance"]["pilot_only"] = True
        launch_cfg["governance"]["parent_protocol_sha256"] = expected_orig_digest
        launch_cfg["governance"]["protocol_sha256"] = protocol_digest(launch_cfg)
        expected_digest = launch_cfg["governance"]["protocol_sha256"]
        launch_cfg_path = eff_logs_root / "lr_scout_training_config.yaml"
    else:
        pilot_only = False
        eff_max_steps = int(orig_cfg["trainer"]["max_steps"])
        eff_save_steps = int(save_steps)
        launch_cfg = copy.deepcopy(orig_cfg)
        expected_digest = expected_orig_digest
        launch_cfg_path = cfg_path

    cfg_max_ckpts = int(launch_cfg.get("trainer", {}).get("max_checkpoints", 3))
    effective_max_ckpts = max(cfg_max_ckpts, required_max_checkpoints(eff_max_steps, eff_save_steps, head_room=4))

    sets: List[str] = [
        f"data.corpus_dir={data_root / 'corpus'}",
        f"stream.cache_dir={data_root / 'cache'}",
        f"stream.staging_dir={data_root / 'staging'}",
        f"trainer.output_dir={eff_run_dir}",
        f"trainer.milestones.dir={eff_arch_dir}",
        f"trainer.stop_request_path={eff_run_dir / 'stop_requested.json'}",
        f"trainer.scout_init_dir={bundle_dir}",
        f"trainer.save_steps={eff_save_steps}",
        f"trainer.max_checkpoints={effective_max_ckpts}",
        "trainer.step_telemetry=true",
    ]
    if resume:
        sets.append("trainer.resume=true")

    simulated = copy.deepcopy(launch_cfg)
    for item in sets:
        _apply_override(simulated, item)
    actual_digest = protocol_digest(simulated)
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"protocol_digest mismatch for profile={profile} stage={stage}: "
            f"expected={expected_digest} actual={actual_digest}"
        )

    final_l1_dir = eff_arch_dir / f"{orig_cfg['trainer']['milestones']['prefix']}_FINAL"
    return {
        "profile": profile,
        "stage": stage,
        "pilot_only": pilot_only,
        "bundle_prefix": bundle_prefix,
        "max_steps": eff_max_steps,
        "save_steps": eff_save_steps,
        "effective_max_ckpts": effective_max_ckpts,
        "lr": float(orig_cfg["optimizer"]["lr"]),
        "bundle_dir": str(bundle_dir),
        "data_root": str(data_root),
        "logs_root": str(eff_logs_root),
        "run_dir": str(eff_run_dir),
        "arch_dir": str(eff_arch_dir),
        "pinned_root": str(eff_logs_root / "pinned_l2"),
        "final_l1_dir": str(final_l1_dir),
        "config_path": str(launch_cfg_path),
        "config_payload": launch_cfg,
        "protocol_sha256": actual_digest,
        "sets": sets,
    }


def _build_fixed_jepa_cmd(final_l1_dir: str, corpus_dir: str, out_json: str, device: str = "musa") -> List[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "scripts" / "ablation_5m" / "eval_fixed_jepa.py"),
        "--l1-dir", final_l1_dir,
        "--corpus-dir", corpus_dir,
        "--output", out_json,
        "--device", device,
        "--num-workers", "2",
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILE_CHOICES, required=True)
    parser.add_argument("--stage", choices=("lr_scout", "main_1b"), required=True)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--logs-root", type=Path, default=None)
    parser.add_argument("--arch-dir", type=Path, default=None)
    parser.add_argument("--accel-cfg", type=str, default=DEFAULT_ACCEL_CFG)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    bundle_dir = args.bundle_dir or _default_bundle_dir(args.profile)
    base_logs_root = args.logs_root or _default_logs_root(args.profile)
    base_arch_dir = args.arch_dir or _default_arch_dir(args.profile)
    if args.stage == "lr_scout":
        logs_root = args.logs_root or base_logs_root.with_name(f"{base_logs_root.name}_lr_scout_100M")
        arch_dir = args.arch_dir or (logs_root / "l1")
    else:
        logs_root = base_logs_root
        arch_dir = base_arch_dir

    plan = build_5m_launch_plan(
        profile=args.profile,
        stage=args.stage,
        bundle_dir=bundle_dir,
        data_root=args.data_root,
        logs_root=logs_root,
        arch_dir=arch_dir,
        save_steps=args.save_steps,
        resume=args.resume,
        verify_bundle=True,
    )
    run_dir = Path(plan["run_dir"])
    eff_arch_dir = Path(plan["arch_dir"])
    eff_logs_root = Path(plan["logs_root"])
    pinned_root = Path(plan["pinned_root"])
    config_path = Path(plan["config_path"])
    eval_out = eff_logs_root / "fixed_jepa_val.json"
    eval_cmd = _build_fixed_jepa_cmd(plan["final_l1_dir"], str(Path(plan["data_root"]) / "corpus"), str(eval_out))

    if args.dry_run:
        if run_dir.exists() or eff_arch_dir.exists():
            check_preflight(run_dir, eff_arch_dir, arm=args.profile, resume=args.resume, bundle_prefix=plan["bundle_prefix"])
        dry_cfg_path = config_path
        if plan["pilot_only"]:
            eff_logs_root.mkdir(parents=True, exist_ok=True)
            dry_cfg_path = eff_logs_root / "lr_scout_training_config.yaml"
            dry_cfg_path.write_text(yaml.safe_dump(plan["config_payload"], sort_keys=False), encoding="utf-8")
        accel_cmd = _build_accelerate_cmd(args.accel_cfg, str(dry_cfg_path), plan["sets"])
        dry_cmd = _build_dry_run_cmd(str(dry_cfg_path), plan["sets"])
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        out = subprocess.check_output(dry_cmd, cwd=str(REPO_ROOT), env=env, text=True, stderr=subprocess.STDOUT)
        summary = {
            "profile": plan["profile"],
            "stage": plan["stage"],
            "lr": plan["lr"],
            "max_steps": plan["max_steps"],
            "save_steps": plan["save_steps"],
            "effective_max_ckpts": plan["effective_max_ckpts"],
            "protocol_sha256": plan["protocol_sha256"],
            "bundle_dir": plan["bundle_dir"],
            "config_path": str(dry_cfg_path),
            "accelerate_cmd": accel_cmd,
            "fixed_jepa_eval_cmd": eval_cmd,
            "trainer_dry_run_stdout": out.strip().splitlines(),
            "pass": True,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    eff_arch_dir.mkdir(parents=True, exist_ok=True)
    if plan["pilot_only"]:
        config_path.write_text(yaml.safe_dump(plan["config_payload"], sort_keys=False), encoding="utf-8")

    check_preflight(run_dir, eff_arch_dir, arm=args.profile, resume=args.resume, bundle_prefix=plan["bundle_prefix"])
    cmd = _build_accelerate_cmd(args.accel_cfg, str(config_path), plan["sets"])
    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    pinned: Set[str] = set()
    mon_state = _MonitorState()
    stop_evt = threading.Event()
    watcher = threading.Thread(target=_watch_loop, args=(run_dir, pinned_root, stop_evt, pinned), daemon=True)
    gpu_mon = threading.Thread(target=_gpu_and_health_loop, args=(eff_logs_root, run_dir, stop_evt, mon_state), daemon=True)
    watcher.start()
    gpu_mon.start()

    train_log = eff_logs_root / "train.log"
    print(
        f"[convnext_5m] launching profile={args.profile} stage={args.stage} lr={plan['lr']} "
        f"steps={plan['max_steps']} save_steps={plan['save_steps']} protocol={plan['protocol_sha256'][:12]} "
        f"log={train_log}",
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
    status_path = eff_logs_root / "run_status.json"
    status = finalize_run_outcome(
        rc=rc,
        arm=args.profile,
        max_steps=plan["max_steps"],
        run_dir=run_dir,
        arch_dir=eff_arch_dir,
        pinned_root=pinned_root,
        pilot_only=False,  # Both lr_scout and main_1b export *_FINAL into their own isolated L1 dir.
        status_path=status_path,
        wall_seconds=wall_s,
        peak_vram_max_mib=peak_vram,
        peak_temp_c=peak_temp,
        world_size=NUM_GPUS,
    )
    if status["terminal_state"] == "COMPLETED" and Path(plan["final_l1_dir"]).is_dir():
        ev = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        status["eval_exit_code"] = ev.returncode
        if ev.returncode == 0 and eval_out.is_file():
            ev_data = json.loads(eval_out.read_text(encoding="utf-8"))
            status["fixed_jepa_val"] = {
                "mean_j1_j4_smooth_l1": ev_data.get("mean_j1_j4_smooth_l1"),
                "panel_b_health": ev_data.get("panel_b_health"),
                "health_gate_passed": ev_data.get("health_gate_passed"),
                "strict_load_ok": ev_data.get("strict_load_ok"),
            }
        else:
            status["eval_stderr_tail"] = (ev.stderr or ev.stdout or "").splitlines()[-25:]
        status["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        _write_json_atomic(status_path, status)
    if rc != 0:
        return rc
    return 0 if status["terminal_state"] in ("COMPLETED", "PREEMPTED", "PAUSED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
