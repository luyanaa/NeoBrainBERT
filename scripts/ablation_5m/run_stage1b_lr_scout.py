#!/usr/bin/env python3
"""Stage 1B symmetric LR scout runner for NeoBrainBERT-5M-Ablation-v1.

Runs each (arm_id, lr) pair on 4x MTT S4000 for 100M valid tokens (~504 steps),
evaluates the exported FINAL L1 bundle with deterministic offline J1-J4 masks +
Panel B anti-collapse diagnostics, persists per-run results for --resume, and
atomically updates summary.json and locked_lrs.json after every run.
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
DEFAULT_LRS: List[float] = [1.5e-4, 3e-4, 5e-4, 1e-3]

_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\].*?loss=([0-9.eE+-]+).*?eff_rank=([0-9.eE+-]+).*?"
    r"skip=(\d+).*?tok/s=([0-9.eE+-]+)"
)
_SDPA_WARN_RE = re.compile(r"SDPA.*?(?:fp32|float32|fallback|math)", re.IGNORECASE)


def _format_lr_tag(lr: float) -> str:
    txt = f"{lr:.6g}"
    if "e" in txt:
        mant, exp = txt.split("e", 1)
        exp_i = int(exp)
        mant = mant.rstrip("0").rstrip(".").replace(".", "p")
        return f"{mant}e{exp_i}"
    return f"{lr:.6g}".replace(".", "p")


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
    def __init__(self, interval_s: float = 5.0) -> None:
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


def _passes_strict_health_gate(rec: dict) -> bool:
    if rec.get("status") != "ok":
        return False
    if int(rec.get("skipped_steps", 1)) != 0:
        return False
    if int(rec.get("sdpa_fp32_warnings", 1)) != 0:
        return False
    ev = rec.get("fixed_jepa_val") or {}
    if ev.get("strict_load_ok") is not True:
        return False
    if ev.get("health_gate_passed") is not True:
        return False
    health = ev.get("panel_b_health") or {}
    ch_var = float(health.get("channel_wise_variance", 0.0) or 0.0)
    ot_cos = float(health.get("online_target_cos", -1.0) or -1.0)
    return bool(ch_var > 0.01 and ot_cos > 0.30)


def _select_locked_lrs(summary_arms: Dict[str, Dict[str, dict]]) -> dict:
    locked: dict = {}
    for arm_id, lr_map in summary_arms.items():
        passing = []
        for lr_tag, rec in lr_map.items():
            if _passes_strict_health_gate(rec):
                val_l1 = (rec.get("fixed_jepa_val") or {}).get("mean_j1_j4_smooth_l1")
                if val_l1 is not None:
                    passing.append((float(val_l1), float(rec["lr"]), lr_tag, rec))
        if passing:
            passing.sort(key=lambda item: (item[0], item[1]))
            best_l1, best_lr, best_tag, best_rec = passing[0]
            locked[arm_id] = {
                "status": "locked",
                "locked_lr": best_lr,
                "lr_tag": best_tag,
                "mean_j1_j4_smooth_l1": best_l1,
                "n_passing_lrs": len(passing),
                "n_total_lrs": len(lr_map),
                "global_repr_eff_rank": ((best_rec.get("fixed_jepa_val") or {}).get("panel_b_health") or {}).get(
                    "global_repr_eff_rank"
                ),
                "channel_wise_variance": ((best_rec.get("fixed_jepa_val") or {}).get("panel_b_health") or {}).get(
                    "channel_wise_variance"
                ),
                "online_target_cos": ((best_rec.get("fixed_jepa_val") or {}).get("panel_b_health") or {}).get(
                    "online_target_cos"
                ),
            }
        else:
            locked[arm_id] = {
                "status": "no_passing_lr",
                "locked_lr": None,
                "n_passing_lrs": 0,
                "n_total_lrs": len(lr_map),
            }
    return locked


def _run_one_scout(
    arm_id: str,
    arm_yaml: str,
    prefix: str,
    lr: float,
    *,
    steps: int,
    warmup_steps: int,
    stream_config: str,
    corpus_dir: str,
    out_root: Path,
    resume: bool,
) -> dict:
    lr_tag = _format_lr_tag(lr)
    run_root = out_root / arm_id.lower() / f"lr_{lr_tag}"
    result_path = run_root / "run_result.json"
    if resume and result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            print(f"===== [{arm_id} lr={lr_tag}] RESUME skip (already ok) =====", flush=True)
            return existing

    mems = _query_gpu_mib()
    if mems and any(v > 128 for v in mems):
        raise RuntimeError(f"GPUs not idle before {arm_id} lr={lr_tag}: {mems} MiB")

    run_dir = run_root / "run"
    l1_dir = run_root / "l1"
    run_root.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "train.log"
    eval_out = run_root / "fixed_jepa_val.json"
    eval_interval = max(1, steps // 2)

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
        f"trainer.max_steps={steps}",
        "--set",
        f"scheduler.decay_steps={steps}",
        "--set",
        f"scheduler.warmup_steps={warmup_steps}",
        "--set",
        "trainer.seed=42",
        "--set",
        "data.data_seed=42",
        "--set",
        "data.augment_seed=42",
        "--set",
        f"trainer.eval_interval={eval_interval}",
        "--set",
        "trainer.save_steps=999999",
        "--set",
        "trainer.max_checkpoints=1",
        "--set",
        "trainer.log_interval=20",
        "--set",
        "trainer.milestones.export_step0=false",
        "--set",
        "trainer.milestones.export_final=true",
        "--set",
        "trainer.milestones.thresholds=[]",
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
        f"\n===== [{arm_id} lr={lr_tag}] start {steps} steps (warmup={warmup_steps}) -> {run_root} =====",
        flush=True,
    )
    mon = _VramMonitor(interval_s=5.0)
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
        "arm_yaml": arm_yaml,
        "prefix": prefix,
        "lr": float(lr),
        "lr_tag": lr_tag,
        "steps_requested": steps,
        "warmup_steps": warmup_steps,
        "exit_code": rc,
        "wall_seconds": round(wall_s, 2),
        "sec_per_step_wall": round(wall_s / max(1, steps), 4),
        "peak_vram_per_gpu_mib": peak_per_gpu,
        "peak_vram_max_mib": max(peak_per_gpu) if peak_per_gpu else None,
        "sdpa_fp32_warnings": parsed["sdpa_fp32_warnings"],
        "steady_state_tok_s": parsed["steady_state_tok_s"],
        "last_log": parsed["last_log"],
        "status": "ok" if rc == 0 else "failed",
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if rc != 0:
        result["log_tail_40"] = parsed["tail_40"]
        _kill_orphan_workers()
        time.sleep(3.0)
        result["strict_health_gate_passed"] = False
        _write_json_atomic(result_path, result)
        print(f"===== [{arm_id} lr={lr_tag}] FAILED rc={rc} wall={wall_s:.1f}s =====", flush=True)
        return result

    final_l1 = l1_dir / f"{prefix}_FINAL"
    metrics_path = final_l1 / "metrics.json"
    if not metrics_path.is_file():
        result["status"] = "missing_final_l1"
        result["log_tail_40"] = parsed["tail_40"]
        result["strict_health_gate_passed"] = False
        _write_json_atomic(result_path, result)
        return result

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    actual_steps = int(metrics.get("global_steps") or metrics.get("step") or steps)
    valid_tokens = int(metrics["valid_tokens"])
    fresh_tokens = int(metrics.get("fresh_valid_tokens", 0))
    skipped = int(metrics.get("skipped_steps", 0))
    result.update(
        {
            "actual_steps": actual_steps,
            "valid_tokens": valid_tokens,
            "fresh_valid_tokens": fresh_tokens,
            "skipped_steps": skipped,
            "valid_tokens_per_step": round(valid_tokens / max(1, actual_steps), 2),
            "eff_tok_s_wall": round(valid_tokens / max(1e-6, wall_s), 2),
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
    ev = subprocess.run(
        eval_cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    result["eval_exit_code"] = ev.returncode
    result["eval_wall_seconds"] = round(time.monotonic() - t_eval, 2)
    if ev.returncode == 0 and eval_out.is_file():
        ev_data = json.loads(eval_out.read_text(encoding="utf-8"))
        result["fixed_jepa_val"] = {
            "mean_j1_j4_smooth_l1": ev_data.get("mean_j1_j4_smooth_l1"),
            "panels": {
                k: {
                    "smooth_l1": v.get("smooth_l1"),
                    "cosine_similarity": v.get("cosine_similarity"),
                }
                for k, v in (ev_data.get("panels") or {}).items()
            },
            "panel_b_health": ev_data.get("panel_b_health"),
            "health_gate_passed": ev_data.get("health_gate_passed"),
            "strict_load_ok": ev_data.get("strict_load_ok"),
        }
    else:
        result["eval_stderr_tail"] = (ev.stderr or ev.stdout or "").splitlines()[-25:]
        result["status"] = "eval_failed"

    result["strict_health_gate_passed"] = _passes_strict_health_gate(result)
    _write_json_atomic(result_path, result)
    fj = result.get("fixed_jepa_val") or {}
    pb = fj.get("panel_b_health") or {}
    print(
        f"===== [{arm_id} lr={lr_tag}] status={result['status']} wall={wall_s:.1f}s "
        f"eval={result['eval_wall_seconds']:.1f}s tok/s={result['steady_state_tok_s']} "
        f"peak_vram={result['peak_vram_max_mib']}MiB skip={skipped} "
        f"val_L1={fj.get('mean_j1_j4_smooth_l1')} rank={pb.get('global_repr_eff_rank')} "
        f"ch_var={pb.get('channel_wise_variance')} ot_cos={pb.get('online_target_cos')} "
        f"gate={result['strict_health_gate_passed']} =====",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--lrs", nargs="*", type=float, default=DEFAULT_LRS)
    parser.add_argument("--steps", type=int, default=504)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--stream-config", default="conf/ablation_5m/stream_frozen_g2499.yaml")
    parser.add_argument(
        "--corpus-dir",
        default="/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/corpus",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage1b_lr_scout"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    selected = ARMS if not args.arms else [a for a in ARMS if a[0] in set(args.arms)]
    if not selected:
        raise SystemExit(f"no arms matched {args.arms}")
    lrs = [float(x) for x in args.lrs]
    if not lrs:
        raise SystemExit("lrs must not be empty")

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / "summary.json"
    locked_path = args.out_root / "locked_lrs.json"
    summary: dict = {
        "schema": "neobrainbert-5m-stage1b-lr-scout/1",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "steps_requested": args.steps,
        "warmup_steps": args.warmup_steps,
        "arms_requested": [a[0] for a in selected],
        "lrs_requested": lrs,
        "stream_config": args.stream_config,
        "corpus_dir": args.corpus_dir,
        "resume": bool(args.resume),
        "arms": {},
    }
    _write_json_atomic(summary_path, summary)

    for arm_id, arm_yaml, prefix in selected:
        summary["arms"].setdefault(arm_id, {})
        for lr in lrs:
            lr_tag = _format_lr_tag(lr)
            rec = _run_one_scout(
                arm_id,
                arm_yaml,
                prefix,
                lr,
                steps=args.steps,
                warmup_steps=args.warmup_steps,
                stream_config=args.stream_config,
                corpus_dir=args.corpus_dir,
                out_root=args.out_root,
                resume=args.resume,
            )
            summary["arms"][arm_id][lr_tag] = rec
            summary["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            locked = _select_locked_lrs(summary["arms"])
            summary["locked_lrs"] = locked
            _write_json_atomic(summary_path, summary)
            _write_json_atomic(
                locked_path,
                {
                    "schema": "neobrainbert-5m-stage1b-locked-lrs/1",
                    "updated_utc": summary["updated_utc"],
                    "steps_requested": args.steps,
                    "locked_lrs": locked,
                },
            )

    summary["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    summary["all_arms_have_locked_lr"] = all(
        summary["locked_lrs"].get(a[0], {}).get("status") == "locked" for a in selected
    )
    _write_json_atomic(summary_path, summary)
    _write_json_atomic(
        locked_path,
        {
            "schema": "neobrainbert-5m-stage1b-locked-lrs/1",
            "finished_utc": summary["finished_utc"],
            "steps_requested": args.steps,
            "all_arms_have_locked_lr": summary["all_arms_have_locked_lr"],
            "locked_lrs": summary["locked_lrs"],
        },
    )

    print("\n=== STAGE 1B LR SCOUT SUMMARY ===")
    for arm_id, _, _ in selected:
        lk = summary["locked_lrs"].get(arm_id, {})
        print(
            f"  {arm_id:8s} status={lk.get('status'):13s} locked_lr={lk.get('locked_lr')} "
            f"val_L1={lk.get('mean_j1_j4_smooth_l1')} rank={lk.get('global_repr_eff_rank')} "
            f"ch_var={lk.get('channel_wise_variance')} ot_cos={lk.get('online_target_cos')} "
            f"({lk.get('n_passing_lrs')}/{lk.get('n_total_lrs')} pass)"
        )
    return 0 if summary["all_arms_have_locked_lr"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
