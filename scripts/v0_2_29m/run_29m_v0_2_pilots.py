#!/usr/bin/env python3
"""NeoBrainBERT-29M v0.2 4-part engineering & stability pilot (<=5h on 4x MTT S4000).

Isolated output dirs:
  /root/autodl-tmp/NeoBERT_logs/pilot_29m_v0_2/
  /root/autodl-tmp/NeoBERT_archive/pilot_29m_v0_2/

Pilots (do NOT select main model purely by shortest-run loss; these verify
throughput, peak-LR stability, mixed guard mask sanity, and exact resume):
  P1 (100 steps, warmup=20, lr=3e-4, scales=1.0, orig mask)
     v0.1 regression + live 4xS4000 throughput -> exact max_steps for 2.0/2.2/2.4/2.6B.
  P2 (200 steps, warmup=40, lr=5e-4, linear=0.25, spec=0.5, orig mask)
     Peak-LR stress test (touches 5e-4 at step 40); logs gn/skip/eff_rank/PR/edge%.
  P3 (200 steps, warmup=40, lr=5e-4, linear=0.25, spec=0.5, 70/20/10 guard mask)
     Mixed guard mask stress test; verifies finite per-mode loss & fallback==0.
  P4 (50 steps: 25 -> save L2 -> resume to 50)
     Interrupt/resume continuity check (step, exposure, LR, param-group scales).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOGS_ROOT = Path("/root/autodl-tmp/NeoBERT_logs/pilot_29m_v0_2")
DEFAULT_ARCH_ROOT = Path("/root/autodl-tmp/NeoBERT_archive/pilot_29m_v0_2")
DEFAULT_STREAM_CFG = "conf/ablation_5m/stream_frozen_g2499.yaml"
DEFAULT_ACCEL_CFG = "conf/accelerate_eeg_musa_4gpu_auto.yaml"
SAFE_CFG = "conf/v0_2_29m/pretrain_29m_v0_2_safe.yaml"
GUARD_CFG = "conf/v0_2_29m/pretrain_29m_v0_2_guard.yaml"

_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\].*?loss=([0-9.eE+-]+).*?eff_rank=([0-9.eE+-]+).*?"
    r"gn=([0-9.eE+-]+).*?skip=(\d+).*?tok/s=([0-9.eE+-]+)"
)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _query_gpu_mib() -> List[int]:
    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return [int(float(x.strip().split()[0])) for x in out.splitlines() if x.strip()]
    except Exception:
        return []


class _VramMonitor:
    def __init__(self, interval_s: float = 10.0) -> None:
        self.interval_s = interval_s
        self.peak: List[int] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            vals = _query_gpu_mib()
            if vals:
                if len(vals) > len(self.peak):
                    self.peak.extend([0] * (len(vals) - len(self.peak)))
                for i, v in enumerate(vals):
                    if v > self.peak[i]:
                        self.peak[i] = v
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._t.start()

    def stop(self) -> List[int]:
        self._stop.set()
        self._t.join(timeout=10.0)
        return list(self.peak)


def _parse_log(log_path: Path) -> Dict[str, Any]:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    rows = []
    for line in txt.splitlines():
        m = _STEP_RE.search(line)
        if m:
            rows.append(
                {
                    "step": int(m.group(1)),
                    "max_steps": int(m.group(2)),
                    "loss": float(m.group(3)),
                    "eff_rank": float(m.group(4)),
                    "gn": float(m.group(5)),
                    "skip": int(m.group(6)),
                    "tok_s": float(m.group(7)),
                }
            )
    steady = [r["tok_s"] for r in rows if r["step"] > 20] or [r["tok_s"] for r in rows]
    max_gn = max((r["gn"] for r in rows), default=None)
    total_skips = sum(r["skip"] for r in rows)
    return {
        "rows": rows,
        "last": rows[-1] if rows else None,
        "steady_local_tok_s": (sum(steady) / len(steady)) if steady else None,
        "max_gn": max_gn,
        "total_skips": total_skips,
        "tail_30": txt.splitlines()[-30:],
    }


def _launch_train(cfg_path: str, sets: List[str], log_path: Path, *, append: bool = False) -> tuple[int, float, List[int]]:
    cmd = [
        "accelerate", "launch",
        "--config_file", DEFAULT_ACCEL_CFG,
        "scripts/train_musa.py",
        "--config", cfg_path,
        "--stream-config", DEFAULT_STREAM_CFG,
    ]
    for s in sets:
        cmd += ["--set", s]
    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mon = _VramMonitor()
    mon.start()
    t0 = time.monotonic()
    with log_path.open("a" if append else "w", encoding="utf-8") as lf:
        lf.write(f"\n# CMD: {' '.join(cmd)}\n")
        lf.flush()
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    return rc, time.monotonic() - t0, mon.stop()


def _final_metrics(l1_dir: Path) -> Dict[str, Any]:
    finals = sorted(p for p in l1_dir.glob("*_FINAL") if p.is_dir())
    if not finals:
        return {}
    mp = finals[-1] / "metrics.json"
    return json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}


def _common_sets(run_dir: Path, l1_dir: Path, prefix: str, max_steps: int, warmup_steps: int, save_steps: int) -> List[str]:
    return [
        f"trainer.max_steps={max_steps}",
        f"scheduler.decay_steps={max_steps}",
        f"scheduler.warmup_steps={warmup_steps}",
        "trainer.seed=42",
        "data.data_seed=42",
        "data.augment_seed=42",
        "trainer.log_interval=20",
        "trainer.eval_interval=0",
        f"trainer.save_steps={save_steps}",
        "trainer.max_checkpoints=2",
        "trainer.milestones.enabled=true",
        f"trainer.milestones.prefix={prefix}",
        "trainer.milestones.trigger_on=[total]",
        "trainer.milestones.export_step0=true",
        "trainer.milestones.export_final=true",
        "trainer.milestones.thresholds=[0]",
        f"trainer.output_dir={run_dir}",
        f"trainer.milestones.dir={l1_dir}",
        f"trainer.stop_request_path={run_dir / 'stop_requested.json'}",
    ]


def _render_md(report: Dict[str, Any]) -> str:
    lines = [
        "# NeoBrainBERT-29M v0.2 Pilot Report (4× MTT S4000)",
        "",
        "| Pilot | Config | Steps | Warmup | LR | Wall (s) | `s/step` | Global `tok/step` | Peak VRAM (MiB) | Max `gn` | Skips | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pid, r in report["pilots"].items():
        sps = "—" if r.get("sec_per_step") is None else f"{r['sec_per_step']:.2f}"
        tps = "—" if r.get("global_valid_tok_per_step") is None else f"{r['global_valid_tok_per_step']:,.0f}"
        gn = "—" if r.get("max_gn") is None else f"{r['max_gn']:.3f}"
        lines.append(
            f"| `{pid}` | `{r['desc']}` | {r['steps']} | {r['warmup']} | {r['lr']} | {r['wall_seconds']:.1f} | "
            f"{sps} | {tps} | {r.get('peak_vram_max_mib', '—')} | {gn} | {r.get('total_skips', '—')} | `{r['status']}` |"
        )
    cal = report.get("calibration") or {}
    if cal:
        lines += [
            "",
            "## Throughput-Calibrated Main Run Budgets (includes 8% overhead)",
            "",
            "| Target Tokens | `max_steps` | Recommended `warmup_steps` (9%) | Pure Time (h) | +8% Overhead (h) |",
            "|---:|---:|---:|---:|---:|",
        ]
        for label, c in cal.items():
            lines.append(
                f"| `{label}` | {c['max_steps']:,} | {c['warmup_steps']:,} | {c['pure_hours']:.1f} | {c['overhead_hours']:.1f} |"
            )
    p4 = report["pilots"].get("P4_resume") or {}
    if p4.get("resume_checks"):
        lines += ["", "## P4 Interrupt/Resume Verification", "", f"```json\n{json.dumps(p4['resume_checks'], indent=2)}\n```"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", type=Path, default=DEFAULT_LOGS_ROOT)
    parser.add_argument("--arch-root", type=Path, default=DEFAULT_ARCH_ROOT)
    parser.add_argument("--only", nargs="*", default=["P1", "P2", "P3", "P4"])
    parser.add_argument("--p2-lr", type=float, default=0.0005)
    args = parser.parse_args()

    only = {x.upper() for x in args.only}
    mems = _query_gpu_mib()
    if mems and any(v > 128 for v in mems):
        raise RuntimeError(f"GPUs not idle before 29M v0.2 pilot: {mems} MiB")

    report: Dict[str, Any] = {
        "schema": "neobrainbert-29m-v0-2-pilot/1",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pilots": {},
        "calibration": {},
    }

    def _record_simple(pid: str, desc: str, cfg_path: str, steps: int, warmup: int, lr: float, extra_sets: List[str]) -> Dict[str, Any]:
        rdir = args.logs_root / pid / "run"
        ldir = args.arch_root / pid
        lp = args.logs_root / pid / "train.log"
        sets = _common_sets(rdir, ldir, f"T29V2_{pid}", steps, warmup, 0) + [f"optimizer.lr={lr}"] + extra_sets
        rc, wall, peak = _launch_train(cfg_path, sets, lp)
        parsed = _parse_log(lp)
        fm = _final_metrics(ldir)
        vt = int(fm.get("valid_tokens") or 0)
        act_steps = int(fm.get("step") or steps)
        tok_per_step = (vt / max(act_steps, 1)) if vt > 0 else None
        rec = {
            "desc": desc,
            "steps": steps,
            "warmup": warmup,
            "lr": lr,
            "exit_code": rc,
            "wall_seconds": round(wall, 2),
            "sec_per_step": round(wall / max(act_steps, 1), 3),
            "valid_tokens": vt,
            "global_valid_tok_per_step": tok_per_step,
            "peak_vram_max_mib": max(peak) if peak else None,
            "max_gn": parsed["max_gn"],
            "total_skips": parsed["total_skips"],
            "last_diagnostics": fm.get("last_diagnostics"),
            "status": "ok" if rc == 0 and parsed["total_skips"] == 0 else ("ok_with_skips" if rc == 0 else "failed"),
        }
        if rc != 0:
            rec["tail_30"] = parsed["tail_30"]
        report["pilots"][pid] = rec
        _write_json_atomic(args.logs_root / "pilot_29m_v0_2_report.json", report)
        return rec

    if "P1" in only:
        r1 = _record_simple(
            "P1_v01_reg",
            "v0.1 regression (scales=1.0, orig mask)",
            SAFE_CFG, 100, 20, 0.0003,
            [
                "optimizer.stem_linear_lr_scale=1.0",
                "optimizer.stem_conv_lr_scale=1.0",
                "optimizer.stem_spectral_lr_scale=1.0",
            ],
        )
        if r1.get("global_valid_tok_per_step") and r1.get("sec_per_step"):
            tps = float(r1["global_valid_tok_per_step"])
            sps = float(r1["sec_per_step"])
            for label, tgt in (("2.0B", 2_000_000_000), ("2.2B", 2_200_000_000), ("2.4B", 2_400_000_000), ("2.6B", 2_600_000_000)):
                ms = int(math.ceil(tgt / tps))
                pure_h = (ms * sps) / 3600.0
                report["calibration"][label] = {
                    "target_tokens": tgt,
                    "max_steps": ms,
                    "warmup_steps": int(round(0.09 * ms)),
                    "pure_hours": round(pure_h, 2),
                    "overhead_hours": round(pure_h * 1.08, 2),
                }

    if "P2" in only:
        _record_simple(
            "P2_peak_lr",
            "branch LR (0.25/1.0/0.5, orig mask)",
            SAFE_CFG, 200, 40, args.p2_lr, [],
        )

    if "P3" in only:
        _record_simple(
            "P3_guard_mix",
            "branch LR + 70/20/10 guard mask",
            GUARD_CFG, 200, 40, args.p2_lr, [],
        )

    if "P4" in only:
        rdir = args.logs_root / "P4_resume" / "run"
        ldir = args.arch_root / "P4_resume"
        lp = args.logs_root / "P4_resume" / "train.log"
        sets_a = (
            _common_sets(rdir, ldir, "T29V2_P4", 25, 10, 25)
            + [f"optimizer.lr={args.p2_lr}", "trainer.milestones.export_final=false"]
        )
        rc_a, wall_a, peak_a = _launch_train(GUARD_CFG, sets_a, lp, append=False)
        st_a_path = rdir / "latest_checkpoint" / "trainer_state.json"
        st_a = json.loads(st_a_path.read_text(encoding="utf-8")) if st_a_path.is_file() else {}
        vt_a = int((st_a.get("exposure_summary") or {}).get("valid_tokens") or st_a.get("valid_tokens") or 0)
        sets_b = _common_sets(rdir, ldir, "T29V2_P4", 50, 10, 25) + [
            f"optimizer.lr={args.p2_lr}",
            "trainer.resume=true",
            "trainer.resume_ignore_fingerprint=true",
        ]
        rc_b, wall_b, peak_b = _launch_train(GUARD_CFG, sets_b, lp, append=True)
        parsed_b = _parse_log(lp)
        fm_b = _final_metrics(ldir)
        st_b_path = rdir / "latest_checkpoint" / "trainer_state.json"
        st_b = json.loads(st_b_path.read_text(encoding="utf-8")) if st_b_path.is_file() else {}
        step_after = int(fm_b.get("step") or 0)
        st_b_step = int(st_b.get("step") or 0)
        vt_b = int(fm_b.get("valid_tokens") or 0)
        ok_resume = (
            rc_a == 0
            and rc_b == 0
            and int(st_a.get("step", -1)) == 25
            and step_after == 50
            and st_b_step == 50
            and vt_b > vt_a
            and parsed_b["total_skips"] == 0
        )
        report["pilots"]["P4_resume"] = {
            "desc": "25->save->resume->50 (guard+branch LR)",
            "steps": 50,
            "warmup": 10,
            "lr": args.p2_lr,
            "exit_code": rc_b if rc_a == 0 else rc_a,
            "wall_seconds": round(wall_a + wall_b, 2),
            "sec_per_step": round((wall_a + wall_b) / 50.0, 3),
            "global_valid_tok_per_step": (vt_b / 50.0) if fm_b else None,
            "peak_vram_max_mib": max(peak_a + peak_b) if (peak_a or peak_b) else None,
            "max_gn": parsed_b["max_gn"],
            "total_skips": parsed_b["total_skips"],
            "resume_checks": {
                "rc_phase_a": rc_a,
                "rc_phase_b": rc_b,
                "saved_step": st_a.get("step"),
                "saved_valid_tokens": vt_a,
                "resumed_final_step": step_after,
                "resumed_ckpt_step": st_b_step,
                "resumed_valid_tokens": vt_b,
                "valid_tokens_advanced": vt_b > vt_a,
                "resumed_diagnostics_finite": all(
                    isinstance(v, (int, float)) and math.isfinite(float(v))
                    for v in (fm_b.get("last_diagnostics") or {}).values()
                ),
            },
            "status": "ok" if ok_resume else "failed",
        }

    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report["all_ok"] = all(r.get("status") == "ok" for r in report["pilots"].values())
    _write_json_atomic(args.logs_root / "pilot_29m_v0_2_report.json", report)
    md = _render_md(report)
    (args.logs_root / "PILOT_29M_V0_2_REPORT.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
