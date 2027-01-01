#!/usr/bin/env python3
"""Stage 2 main 5-arm x 3-seed runner for NeoBrainBERT-5M-Ablation-v1.

Reads locked per-arm learning rates from Stage 1B locked_lrs.json, executes in
seed-rotation order (seed 42 across all arms -> seed 43 -> seed 44) with locked
data_seed=42 and augment_seed=42, and saves Init -> 100M -> 250M -> 500M ->
750M -> 1B L1 milestones (student, teacher_ema, predictor, configs, metrics,
dataset_manifest.json) for full trajectory and mechanism analysis.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS: List[Tuple[str, str, str]] = [
    ("A0_TS", "conf/ablation_5m/arm_a0_ts_baseline.yaml", "CN5_A0_TS"),
    ("A1_CONV", "conf/ablation_5m/arm_a1_conv_t.yaml", "CN5_A1_CONV"),
    ("B1_FULL", "conf/ablation_5m/arm_b1_full_joint.yaml", "CN5_B1_FULL"),
    ("B2_PAR", "conf/ablation_5m/arm_b2_parallel_cc.yaml", "CN5_B2_PAR"),
    ("C1_LUNA", "conf/ablation_5m/arm_c1_luna_q16.yaml", "CN5_C1_LUNA"),
]
DEFAULT_SEEDS = [42, 43, 44]
DEFAULT_MILESTONES = [0, 100_000_000, 250_000_000, 500_000_000, 750_000_000, 1_000_000_000]

_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\].*?loss=([0-9.eE+-]+).*?eff_rank=([0-9.eE+-]+).*?"
    r"skip=(\d+).*?tok/s=([0-9.eE+-]+)"
)
_SDPA_WARN_RE = re.compile(r"SDPA.*?(?:fp32|float32|fallback|math)", re.IGNORECASE)


def _query_gpu_mib() -> List[int]:
    try:
        out = subprocess.check_output(
            [
                "mthreads-gmi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        vals = [int(float(line.strip().split()[0])) for line in out.splitlines() if line.strip()]
        if vals:
            return vals
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["mthreads-gmi"], stderr=subprocess.DEVNULL, text=True, timeout=10
        )
        return [int(m) for m in re.findall(r"(\d+)\s*MiB\s*[/\(]\s*\d+\s*MiB\)?", out)]
    except Exception:
        return []


def _kill_orphan_workers() -> None:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True, timeout=10)
    except Exception:
        return
    pids = []
    for line in out.splitlines():
        if "scripts/train_musa.py" in line or "accelerate launch" in line:
            parts = line.strip().split(None, 1)
            if parts and parts[0].isdigit() and int(parts[0]) != os.getpid():
                pids.append(int(parts[0]))
    if not pids:
        return
    for sig in ("TERM", "KILL"):
        for pid in pids:
            try:
                os.kill(pid, 15 if sig == "TERM" else 9)
            except ProcessLookupError:
                pass
        time.sleep(3.0)


class _VramMonitor:
    def __init__(self, interval_s: float = 10.0) -> None:
        self.interval_s = interval_s
        self.peak_per_gpu: List[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            vals = _query_gpu_mib()
            if vals:
                if len(vals) > len(self.peak_per_gpu):
                    self.peak_per_gpu.extend([0] * (len(vals) - len(self.peak_per_gpu)))
                for i, v in enumerate(vals):
                    if v > self.peak_per_gpu[i]:
                        self.peak_per_gpu[i] = v
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> List[int]:
        self._stop.set()
        self._thread.join(timeout=10.0)
        return list(self.peak_per_gpu)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _parse_train_log(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    step_rows = []
    sdpa_warnings = 0
    for line in txt.splitlines():
        if _SDPA_WARN_RE.search(line):
            sdpa_warnings += 1
        m = _STEP_RE.search(line)
        if m:
            step_rows.append(
                {
                    "step": int(m.group(1)),
                    "max_steps": int(m.group(2)),
                    "loss": float(m.group(3)),
                    "eff_rank": float(m.group(4)),
                    "skip": int(m.group(5)),
                    "tok_s": float(m.group(6)),
                }
            )
    steady = [r["tok_s"] for r in step_rows if r["step"] > 20] or [r["tok_s"] for r in step_rows]
    steady_tok_s = sum(steady) / len(steady) if steady else None
    return {
        "logged_points": len(step_rows),
        "last_log": step_rows[-1] if step_rows else None,
        "steady_state_tok_s": round(steady_tok_s, 2) if steady_tok_s is not None else None,
        "sdpa_fp32_warnings": sdpa_warnings,
        "tail_40": txt.splitlines()[-40:],
    }


def _load_locked_lrs(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("locked_lrs", data)
    out: Dict[str, float] = {}
    for arm_id, rec in raw.items():
        if isinstance(rec, dict) and rec.get("status") == "locked" and rec.get("locked_lr") is not None:
            out[arm_id] = float(rec["locked_lr"])
        elif isinstance(rec, (int, float)):
            out[arm_id] = float(rec)
    return out


def _run_one(
    arm_id: str,
    arm_yaml: str,
    base_prefix: str,
    seed: int,
    lr: float,
    *,
    max_steps: int,
    warmup_steps: int,
    milestones: List[int],
    stream_config: str,
    corpus_dir: str,
    out_root: Path,
    archive_root: Path,
    resume: bool,
) -> dict:
    run_root = out_root / f"seed_{seed}" / arm_id.lower()
    l1_dir = archive_root / f"seed_{seed}" / arm_id.lower()
    result_path = run_root / "run_result.json"
    if resume and result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            print(f"===== [seed={seed} {arm_id}] RESUME skip (already ok) =====", flush=True)
            return existing

    mems = _query_gpu_mib()
    if mems and any(v > 128 for v in mems):
        raise RuntimeError(f"GPUs not idle before seed={seed} {arm_id}: {mems} MiB")

    run_dir = run_root / "run"
    run_root.mkdir(parents=True, exist_ok=True)
    l1_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "train.log"
    eval_out = run_root / "fixed_jepa_val.json"
    prefix = f"{base_prefix}_S{seed}"
    ms_str = "[" + ",".join(str(int(m)) for m in milestones) + "]"

    cmd = [
        "accelerate",
        "launch",
        "--config_file",
        "conf/accelerate_eeg_musa_4gpu_auto.yaml",
        "scripts/train_musa.py",
        "--config",
        arm_yaml,
        "--stream-config",
        stream_config,
        "--set",
        f"optimizer.lr={lr}",
        "--set",
        f"trainer.max_steps={max_steps}",
        "--set",
        f"scheduler.decay_steps={max_steps}",
        "--set",
        f"scheduler.warmup_steps={warmup_steps}",
        "--set",
        f"trainer.seed={seed}",
        "--set",
        "data.data_seed=42",
        "--set",
        "data.augment_seed=42",
        "--set",
        "trainer.eval_interval=500",
        "--set",
        "trainer.save_steps=1000",
        "--set",
        "trainer.max_checkpoints=2",
        "--set",
        "trainer.log_interval=20",
        "--set",
        "trainer.milestones.enabled=true",
        "--set",
        f"trainer.milestones.prefix={prefix}",
        "--set",
        "trainer.milestones.trigger_on=[total]",
        "--set",
        "trainer.milestones.export_step0=true",
        "--set",
        "trainer.milestones.export_final=true",
        "--set",
        f"trainer.milestones.thresholds={ms_str}",
        "--set",
        f"trainer.output_dir={run_dir}",
        "--set",
        f"trainer.milestones.dir={l1_dir}",
    ]
    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    print(
        f"\n===== [seed={seed} {arm_id} lr={lr}] start {max_steps} steps (warmup={warmup_steps}) -> {run_root} =====",
        flush=True,
    )
    mon = _VramMonitor(interval_s=10.0)
    mon.start()
    t0 = time.monotonic()
    rc = -1
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            lf.write(f"# CMD: {' '.join(cmd)}\n")
            lf.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            rc = proc.wait()
    finally:
        wall_s = time.monotonic() - t0
        peak_per_gpu = mon.stop()

    parsed = _parse_train_log(log_path)
    result: dict = {
        "arm_id": arm_id,
        "seed": int(seed),
        "lr": float(lr),
        "prefix": prefix,
        "max_steps": int(max_steps),
        "warmup_steps": int(warmup_steps),
        "milestones": list(milestones),
        "exit_code": rc,
        "wall_seconds": round(wall_s, 2),
        "peak_vram_per_gpu_mib": peak_per_gpu,
        "peak_vram_max_mib": max(peak_per_gpu) if peak_per_gpu else None,
        "sdpa_fp32_warnings": parsed["sdpa_fp32_warnings"],
        "steady_state_tok_s": parsed["steady_state_tok_s"],
        "last_log": parsed["last_log"],
        "status": "ok" if rc == 0 else "failed",
        "l1_archive_dir": str(l1_dir),
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if rc != 0:
        result["log_tail_40"] = parsed["tail_40"]
        _kill_orphan_workers()
        time.sleep(3.0)
        _write_json_atomic(result_path, result)
        print(f"===== [seed={seed} {arm_id}] FAILED rc={rc} wall={wall_s:.1f}s =====", flush=True)
        return result

    exported = sorted(p.name for p in l1_dir.iterdir() if p.is_dir()) if l1_dir.is_dir() else []
    final_l1 = l1_dir / f"{prefix}_FINAL"
    result["exported_milestones"] = exported
    if not (final_l1 / "metrics.json").is_file():
        result["status"] = "missing_final_l1"
        _write_json_atomic(result_path, result)
        return result

    metrics = json.loads((final_l1 / "metrics.json").read_text(encoding="utf-8"))
    result.update(
        {
            "actual_steps": int(metrics.get("global_steps") or metrics.get("step") or max_steps),
            "valid_tokens": int(metrics["valid_tokens"]),
            "fresh_valid_tokens": int(metrics.get("fresh_valid_tokens", 0)),
            "skipped_steps": int(metrics.get("skipped_steps", 0)),
            "final_l1_dir": str(final_l1),
        }
    )

    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "ablation_5m" / "eval_fixed_jepa.py"),
        "--l1-dir",
        str(final_l1),
        "--corpus-dir",
        corpus_dir,
        "--output",
        str(eval_out),
        "--device",
        "musa",
        "--num-workers",
        "2",
    ]
    t_eval = time.monotonic()
    ev = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    result["eval_exit_code"] = ev.returncode
    result["eval_wall_seconds"] = round(time.monotonic() - t_eval, 2)
    if ev.returncode == 0 and eval_out.is_file():
        ev_data = json.loads(eval_out.read_text(encoding="utf-8"))
        result["fixed_jepa_val"] = {
            "mean_j1_j4_smooth_l1": ev_data.get("mean_j1_j4_smooth_l1"),
            "panel_b_health": ev_data.get("panel_b_health"),
            "health_gate_passed": ev_data.get("health_gate_passed"),
            "strict_load_ok": ev_data.get("strict_load_ok"),
        }
    else:
        result["eval_stderr_tail"] = (ev.stderr or ev.stdout or "").splitlines()[-25:]
        result["status"] = "eval_failed"

    _write_json_atomic(result_path, result)
    fj = result.get("fixed_jepa_val") or {}
    print(
        f"===== [seed={seed} {arm_id}] status={result['status']} wall={wall_s:.1f}s "
        f"tok/s={result['steady_state_tok_s']} peak_vram={result['peak_vram_max_mib']}MiB "
        f"val_L1={fj.get('mean_j1_j4_smooth_l1')} health={fj.get('health_gate_passed')} "
        f"milestones={len(exported)} =====",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--locked-lrs",
        type=Path,
        default=Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage1b_lr_scout/locked_lrs.json"),
    )
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--b-target", type=int, default=1_000_000_000)
    parser.add_argument("--tokens-per-step", type=float, default=198229.42)
    parser.add_argument("--milestones", nargs="*", type=int, default=DEFAULT_MILESTONES)
    parser.add_argument("--stream-config", default="conf/ablation_5m/stream_frozen_g2499.yaml")
    parser.add_argument(
        "--corpus-dir",
        default="/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/corpus",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage2_main"),
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=Path("/root/autodl-tmp/NeoBERT_archive/ablation_5m_v1/stage2_main"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    locked = _load_locked_lrs(args.locked_lrs)
    selected = ARMS if not args.arms else [a for a in ARMS if a[0] in set(args.arms)]
    if not selected:
        raise SystemExit(f"no arms matched {args.arms}")
    missing = [a[0] for a in selected if a[0] not in locked]
    if missing:
        raise SystemExit(f"missing locked LR for arm(s): {missing}")

    max_steps = int(round(float(args.b_target) / float(args.tokens_per_step)))
    warmup_steps = max(1, int(round(0.05 * max_steps)))
    milestones = sorted(set(int(m) for m in args.milestones if int(m) <= int(args.b_target)))
    if int(args.b_target) not in milestones:
        milestones.append(int(args.b_target))

    summary_path = args.out_root / "summary.json"
    summary: dict = {
        "schema": "neobrainbert-5m-stage2-main/1",
        "source_commit": "457d28c",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "b_target": int(args.b_target),
        "tokens_per_step_assumed": float(args.tokens_per_step),
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "milestones": milestones,
        "seeds": [int(s) for s in args.seeds],
        "locked_lrs": {a[0]: locked[a[0]] for a in selected},
        "runs": {},
    }
    _write_json_atomic(summary_path, summary)

    # Seed rotation: finish seed 42 across all arms -> seed 43 -> seed 44.
    all_ok = True
    for seed in args.seeds:
        for arm_id, arm_yaml, prefix in selected:
            key = f"seed_{seed}__{arm_id}"
            rec = _run_one(
                arm_id,
                arm_yaml,
                prefix,
                int(seed),
                locked[arm_id],
                max_steps=max_steps,
                warmup_steps=warmup_steps,
                milestones=milestones,
                stream_config=args.stream_config,
                corpus_dir=args.corpus_dir,
                out_root=args.out_root,
                archive_root=args.archive_root,
                resume=args.resume,
            )
            summary["runs"][key] = rec
            if rec.get("status") != "ok":
                all_ok = False
            summary["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            _write_json_atomic(summary_path, summary)

    summary["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    summary["all_runs_ok"] = all_ok
    _write_json_atomic(summary_path, summary)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
