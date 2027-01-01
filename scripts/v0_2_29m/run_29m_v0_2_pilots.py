#!/usr/bin/env python3
"""NeoBrainBERT-29M v0.2 hardened 5-part engineering & stability pilot (<=6.5h on 4x MTT S4000).

De-confounded pilot matrix (do NOT pick main model purely by shortest-run loss):
  P1_v01_reg        (100 steps, warmup=20, lr=3e-4, scales=1.0/1.0/1.0, orig mask)
      v0.1 regression + live 4xS4000 throughput + exact 29M L2 disk footprint.
  P1b_lr5e4_unscaled (200 steps, warmup=40, lr=5e-4, scales=1.0/1.0/1.0, orig mask)
      Matched seed/data/warmup/schedule control for P2 (isolates branch LR scaling!).
  P2_peak_lr        (200 steps, warmup=40, lr=5e-4, scales=0.25/1.0/0.5, orig mask)
      Branch-LR stress test at peak 5e-4; logs all-group LR & FP32 U_g(t).
  P3_guard_mix      (200 steps, warmup=40, lr=5e-4, scales=0.25/1.0/0.5, 70/20/10 guard)
      Mixed guard mask stress test; logs sample/target fractions, fallback, min dist.
  P4_resume_equiv   (50 steps continuous vs 25->stop_after_step->strict resume->50)
      Exact trajectory continuity check WITHOUT resume_ignore_fingerprint.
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
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v0_2_29m.checkpoint_utils import (
    dir_size_bytes,
    find_l1_final_bundle,
    read_l1_metrics,
    read_l2_trainer_state,
)

DEFAULT_LOGS_ROOT = Path("/root/autodl-tmp/NeoBERT_logs/pilot_29m_v0_2")
DEFAULT_ARCH_ROOT = Path("/root/autodl-tmp/NeoBERT_archive/pilot_29m_v0_2")
DEFAULT_STREAM_CFG = "conf/ablation_5m/stream_frozen_g2499.yaml"
DEFAULT_ACCEL_CFG = "conf/accelerate_eeg_musa_4gpu_auto.yaml"
SAFE_CFG = "conf/v0_2_29m/pretrain_29m_v0_2_safe.yaml"
GUARD_CFG = "conf/v0_2_29m/pretrain_29m_v0_2_guard.yaml"

_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\].*?loss=([^\s]+).*?eff_rank=([^\s]+).*?"
    r"gn=([^\s]+).*?skip=(\d+).*?tok/s=([^\s]+)"
)
_BAD_LOG_RE = re.compile(r"(non-finite|Traceback|RuntimeError:|out of memory|\bnan\b|\binf\b)", re.IGNORECASE)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _query_gpu_mib() -> List[int]:
    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=memory.used", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        return [int(float(x.strip().split()[0])) for x in out.splitlines() if x.strip()]
    except Exception:
        return []


def _query_free_gb(path: Path) -> Optional[float]:
    try:
        target = path if path.exists() else path.parent
        usage = shutil.disk_usage(target)
        return round(usage.free / float(1024**3), 2)
    except Exception:
        return None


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


def _safe_float(raw: str) -> Optional[float]:
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_train_log(log_path: Path) -> Dict[str, Any]:
    """Parse step lines and explicitly flag NaN/Inf/exception lines (P0-4)."""
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    rows: List[Dict[str, Any]] = []
    nonfinite_lines: List[str] = []
    anomaly_lines: List[str] = []
    for line in txt.splitlines():
        if _BAD_LOG_RE.search(line):
            anomaly_lines.append(line[:240])
        m = _STEP_RE.search(line)
        if m:
            loss_v = _safe_float(m.group(3))
            er_v = _safe_float(m.group(4))
            gn_v = _safe_float(m.group(5))
            tps_v = _safe_float(m.group(7))
            if None in (loss_v, er_v, gn_v, tps_v):
                nonfinite_lines.append(line[:240])
                continue
            rows.append(
                {
                    "step": int(m.group(1)),
                    "max_steps": int(m.group(2)),
                    "loss": loss_v,
                    "eff_rank": er_v,
                    "gn": gn_v,
                    "skip": int(m.group(6)),
                    "tok_s": tps_v,
                }
            )
    steady = [r["tok_s"] for r in rows if r["step"] > 20] or [r["tok_s"] for r in rows]
    return {
        "rows": rows,
        "last": rows[-1] if rows else None,
        "steady_local_tok_s": (sum(steady) / len(steady)) if steady else None,
        "max_gn": max((r["gn"] for r in rows), default=None),
        "total_skips": sum(r["skip"] for r in rows),
        "nonfinite_log_lines": nonfinite_lines,
        "anomaly_lines": anomaly_lines[:20],
        "tail_30": txt.splitlines()[-30:],
    }


def _read_telemetry(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _check_branch_lr_schedule(
    telemetry: List[Dict[str, Any]],
    expected_scales: Dict[str, float],
    *,
    rel_tol: float = 1e-5,
) -> Dict[str, Any]:
    if not telemetry:
        return {"ok": False, "reason": "no step_telemetry.jsonl entries", "mismatches": []}
    mismatches: List[str] = []
    checked_steps: List[int] = []
    for row in telemetry:
        lrs = row.get("lr_by_group") or {}
        if "encoder_decay" not in lrs:
            mismatches.append(f"step={row.get('step')}: missing encoder_decay LR")
            continue
        base = float(lrs["encoder_decay"])
        checked_steps.append(int(row["step"]))
        for gname, scale in expected_scales.items():
            if gname not in lrs:
                mismatches.append(f"step={row['step']}: missing group {gname}")
                continue
            exp = base * float(scale)
            act = float(lrs[gname])
            if not math.isclose(act, exp, rel_tol=rel_tol, abs_tol=1e-12):
                mismatches.append(f"step={row['step']} {gname}: got={act:.8g} exp={exp:.8g}")
    return {
        "ok": not mismatches,
        "checked_steps": checked_steps,
        "mismatches": mismatches[:10],
    }


def _diagnostics_are_finite(diag: Dict[str, Any]) -> bool:
    if not diag:
        return False
    for k, v in diag.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if not math.isfinite(float(v)):
            return False
    return True


def evaluate_simple_pilot_acceptance(
    *,
    rc: int,
    expected_steps: int,
    parsed: Dict[str, Any],
    l1_dir: Path,
    run_dir: Path,
    expected_scales: Dict[str, float],
    verify_artifacts: bool = True,
) -> Dict[str, Any]:
    """Strict P0-4 acceptance gate: rejects empty logs, missing FINAL/L2, NaN/Inf, skips."""
    checks: Dict[str, Any] = {
        "rc_zero": rc == 0,
        "has_log_rows": bool(parsed.get("rows")),
        "no_nonfinite_log_lines": not bool(parsed.get("nonfinite_log_lines")),
        "no_anomaly_lines": not bool(parsed.get("anomaly_lines")),
        "parsed_skips_zero": int(parsed.get("total_skips", 1)) == 0,
    }
    l1_info: Optional[Dict[str, Any]] = None
    l1_err: Optional[str] = None
    try:
        final_dir = find_l1_final_bundle(l1_dir)
        if final_dir is None:
            l1_err = f"no *_FINAL bundle in {l1_dir}"
        else:
            l1_info = read_l1_metrics(final_dir, verify=verify_artifacts)
    except Exception as exc:
        l1_err = f"{type(exc).__name__}: {exc}"
    checks["l1_final_valid"] = l1_info is not None
    checks["l1_step_exact"] = (l1_info is not None and l1_info["step"] == expected_steps)
    checks["l1_valid_tokens_positive"] = (l1_info is not None and l1_info["valid_tokens"] > 0)
    checks["diagnostics_finite"] = (l1_info is not None and _diagnostics_are_finite(l1_info["last_diagnostics"]))

    l2_info: Optional[Dict[str, Any]] = None
    l2_err: Optional[str] = None
    l2_bytes = 0
    latest = run_dir / "latest_checkpoint"
    try:
        if not latest.exists():
            l2_err = f"missing latest_checkpoint in {run_dir}"
        else:
            ckpt_dir = Path(os.path.realpath(latest))
            l2_info = read_l2_trainer_state(ckpt_dir, verify=verify_artifacts)
            l2_bytes = dir_size_bytes(ckpt_dir)
    except Exception as exc:
        l2_err = f"{type(exc).__name__}: {exc}"
    checks["l2_valid"] = l2_info is not None
    checks["l2_step_exact"] = (l2_info is not None and l2_info["step"] == expected_steps)
    checks["l2_skips_zero"] = (l2_info is not None and l2_info["total_skipped_steps"] == 0)

    telemetry = _read_telemetry(run_dir / "step_telemetry.jsonl")
    lr_check = _check_branch_lr_schedule(telemetry, expected_scales)
    checks["branch_lr_schedule_ok"] = bool(lr_check["ok"])

    all_ok = all(bool(v) for v in checks.values())
    return {
        "ok": all_ok,
        "checks": checks,
        "l1_error": l1_err,
        "l2_error": l2_err,
        "l1_info": l1_info,
        "l2_info": l2_info,
        "l2_bytes": l2_bytes,
        "lr_check": lr_check,
        "telemetry": telemetry,
    }


def _compare_safetensors_bundles(dir_a: Path, dir_b: Path) -> Dict[str, Any]:
    from safetensors.torch import load_file
    import torch

    out: Dict[str, Any] = {}
    for fname in ("student.safetensors", "teacher_ema.safetensors", "predictor.safetensors"):
        sa = load_file(str(dir_a / fname), device="cpu")
        sb = load_file(str(dir_b / fname), device="cpu")
        if set(sa.keys()) != set(sb.keys()):
            out[fname] = {"ok": False, "error": "key_mismatch"}
            continue
        max_abs = 0.0
        sq_diff = 0.0
        sq_ref = 0.0
        for k in sa:
            a = sa[k].float()
            b = sb[k].float()
            diff = b - a
            dmax = float(diff.abs().max().item()) if diff.numel() else 0.0
            if dmax > max_abs:
                max_abs = dmax
            sq_diff += float(diff.pow(2).sum().item())
            sq_ref += float(a.pow(2).sum().item())
        rel_l2 = (sq_diff ** 0.5) / ((sq_ref ** 0.5) + 1e-12)
        out[fname] = {"max_abs": max_abs, "rel_l2": rel_l2, "ok": math.isfinite(rel_l2) and rel_l2 <= 1e-2}
    return out


def evaluate_p4_equivalence(
    *,
    cont_run_dir: Path,
    cont_l1_dir: Path,
    res_run_dir: Path,
    res_l1_dir: Path,
    st_a: Dict[str, Any],
    rc_cont: int,
    rc_a: int,
    rc_b: int,
    expected_steps: int = 50,
    pause_step: int = 25,
) -> Dict[str, Any]:
    """Verify P4 continuous-vs-resumed exact trajectory equivalence (P0-5)."""
    cont_l2 = read_l2_trainer_state(Path(os.path.realpath(cont_run_dir / "latest_checkpoint")), verify=True)
    res_l2 = read_l2_trainer_state(Path(os.path.realpath(res_run_dir / "latest_checkpoint")), verify=True)
    cont_l1_dir_f = find_l1_final_bundle(cont_l1_dir)
    res_l1_dir_f = find_l1_final_bundle(res_l1_dir)
    if cont_l1_dir_f is None or res_l1_dir_f is None:
        raise FileNotFoundError(f"missing P4 *_FINAL bundle: cont={cont_l1_dir_f} res={res_l1_dir_f}")
    cont_l1 = read_l1_metrics(cont_l1_dir_f, verify=True)
    res_l1 = read_l1_metrics(res_l1_dir_f, verify=True)

    t_cont = {int(r["step"]): r for r in _read_telemetry(cont_run_dir / "step_telemetry.jsonl")}
    t_res = {int(r["step"]): r for r in _read_telemetry(res_run_dir / "step_telemetry.jsonl")}

    s_next = pause_step + 1
    step_next_match = False
    step_next_detail: Dict[str, Any] = {}
    if s_next in t_cont and s_next in t_res:
        rc_n, rr_n = t_cont[s_next], t_res[s_next]
        step_next_detail = {
            "epoch_match": rc_n["epoch"] == rr_n["epoch"],
            "epoch_step_match": rc_n["epoch_step"] == rr_n["epoch_step"],
            "window_uids_sha_match": rc_n["step_window_uids_sha256"] == rr_n["step_window_uids_sha256"],
            "mask_rng_sha_match": rc_n["mask_rng_sha256"] == rr_n["mask_rng_sha256"],
            "cont_first_uids": rc_n["first_window_uids"],
            "res_first_uids": rr_n["first_window_uids"],
        }
        step_next_match = all(
            step_next_detail[k] for k in ("epoch_match", "epoch_step_match", "window_uids_sha_match", "mask_rng_sha_match")
        )

    lr_checks: Dict[str, Any] = {}
    ema_checks: Dict[str, Any] = {}
    for s in (pause_step, s_next, expected_steps):
        if s in t_cont and s in t_res:
            lc = t_cont[s]["lr_by_group"]
            lr = t_res[s]["lr_by_group"]
            ok_lr = set(lc.keys()) == set(lr.keys()) and all(
                math.isclose(float(lc[k]), float(lr[k]), rel_tol=1e-6, abs_tol=1e-12) for k in lc
            )
            lr_checks[str(s)] = {"ok": ok_lr, "cont": lc, "res": lr}
            em_c = float(t_cont[s]["ema_momentum"])
            em_r = float(t_res[s]["ema_momentum"])
            ema_checks[str(s)] = {"ok": math.isclose(em_c, em_r, rel_tol=0.0, abs_tol=1e-12), "cont": em_c, "res": em_r}
        else:
            lr_checks[str(s)] = {"ok": False, "error": "missing_step"}
            ema_checks[str(s)] = {"ok": False, "error": "missing_step"}

    param_diffs = _compare_safetensors_bundles(cont_l1_dir_f, res_l1_dir_f)
    checks = {
        "rc_all_zero": rc_cont == 0 and rc_a == 0 and rc_b == 0,
        "phase_a_step_exact": st_a["step"] == pause_step and st_a["valid_tokens"] > 0,
        "final_step_exact": (
            cont_l2["step"] == expected_steps
            and res_l2["step"] == expected_steps
            and cont_l1["step"] == expected_steps
            and res_l1["step"] == expected_steps
        ),
        "valid_tokens_exact_match": (
            cont_l2["valid_tokens"] == res_l2["valid_tokens"]
            and cont_l1["valid_tokens"] == res_l1["valid_tokens"]
        ),
        "fresh_tokens_exact_match": cont_l1["fresh_valid_tokens"] == res_l1["fresh_valid_tokens"],
        "skips_zero": cont_l2["total_skipped_steps"] == 0 and res_l2["total_skipped_steps"] == 0,
        "step_26_data_and_rng_exact": step_next_match,
        "all_group_lrs_match": all(v["ok"] for v in lr_checks.values()),
        "ema_momentum_match": all(v["ok"] for v in ema_checks.values()),
        "params_within_tol": all(v.get("ok") for v in param_diffs.values()),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "phase_a_saved": {"step": st_a["step"], "valid_tokens": st_a["valid_tokens"]},
        "step_50_tokens": {
            "cont_l2_valid": cont_l2["valid_tokens"],
            "res_l2_valid": res_l2["valid_tokens"],
            "cont_l1_valid": cont_l1["valid_tokens"],
            "res_l1_valid": res_l1["valid_tokens"],
            "cont_l1_fresh": cont_l1["fresh_valid_tokens"],
            "res_l1_fresh": res_l1["fresh_valid_tokens"],
        },
        "step_26_detail": step_next_detail,
        "lr_checks": lr_checks,
        "ema_checks": ema_checks,
        "param_diffs": param_diffs,
    }


def _launch_train(cfg_path: str, sets: List[str], log_path: Path, *, append: bool = False) -> Tuple[int, float, List[int]]:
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


def _common_sets(
    run_dir: Path,
    l1_dir: Path,
    prefix: str,
    max_steps: int,
    warmup_steps: int,
    save_steps: int,
    *,
    max_checkpoints: int = 4,
    telemetry_every_step: bool = False,
) -> List[str]:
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
        f"trainer.max_checkpoints={max_checkpoints}",
        "trainer.strict_resume=true",
        "trainer.step_telemetry=true",
        f"trainer.step_telemetry_every_step={'true' if telemetry_every_step else 'false'}",
        "trainer.update_norm_interval=100",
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


def _extract_group_summary(telemetry: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "step": int(r["step"]),
            "lr_by_group": r.get("lr_by_group") or {},
            "update_rel_norm_by_group": r.get("update_rel_norm_by_group") or {},
            "branch_rms": r.get("branch_rms") or {},
            "mask_metrics": r.get("mask_metrics") or {},
            "jepa_loss_orig": r.get("jepa_loss_orig"),
            "jepa_loss_guard": r.get("jepa_loss_guard"),
            "jepa_loss_long": r.get("jepa_loss_long"),
        }
        for r in telemetry
        if r.get("update_rel_norm_by_group") or r["step"] in (1, 20, 40, 100, 200)
    ]


def _render_md(report: Dict[str, Any]) -> str:
    lines = [
        "# NeoBrainBERT-29M v0.2 Hardened Pilot Report (4× MTT S4000)",
        "",
        "| Pilot | Config | Steps | Warmup | LR | Wall (s) | `s/step` | Global `tok/step` | L2 (MiB) | Peak VRAM (MiB) | Max `gn` | Skips | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pid, r in report["pilots"].items():
        sps = "—" if r.get("sec_per_step") is None else f"{r['sec_per_step']:.2f}"
        tps = "—" if r.get("global_valid_tok_per_step") is None else f"{r['global_valid_tok_per_step']:,.0f}"
        l2m = "—" if not r.get("l2_bytes") else f"{r['l2_bytes'] / (1024**2):,.1f}"
        gn = "—" if r.get("max_gn") is None else f"{r['max_gn']:.3f}"
        lines.append(
            f"| `{pid}` | `{r['desc']}` | {r['steps']} | {r['warmup']} | {r['lr']} | {r['wall_seconds']:.1f} | "
            f"{sps} | {tps} | {l2m} | {r.get('peak_vram_max_mib', '—')} | {gn} | {r.get('total_skips', '—')} | `{r['status']}` |"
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
    disk = report.get("l2_disk_budget") or {}
    if disk:
        lines += [
            "",
            "## L2 Checkpoint Disk Budget (keep-all `max_checkpoints=32`)",
            "",
            f"- Single L2 size: **{disk['single_l2_gb']:.2f} GB** ({disk['single_l2_mib']:.1f} MiB)",
            f"- 32× L2 projected: **{disk['projected_32x_gb']:.2f} GB**",
            f"- Free disk at audit: **{disk.get('free_gb', '—')} GB**",
        ]
    # Branch LR & FP32 relative update norms
    for pid in ("P1b_lr5e4_unscaled", "P2_peak_lr"):
        r = report["pilots"].get(pid)
        if not r or not r.get("telemetry_snapshots"):
            continue
        lines += ["", f"## Branch LR & FP32 Relative Update Norm `U_g(t)` — `{pid}`", ""]
        lines.append("| Step | `lr/enc` | `lr/lin` | `lr/spec` | `U/enc` | `U/lin` | `U/conv` | `U/spec` | `U/nd` | RMS `(lin/conv/spec)` |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for s in r["telemetry_snapshots"]:
            lrs = s["lr_by_group"]
            u = s["update_rel_norm_by_group"]
            rms = s["branch_rms"]
            def _f(d: Dict[str, Any], k: str, fmt: str = ".2e") -> str:
                return "—" if k not in d else format(float(d[k]), fmt)
            rms_s = f"{_f(rms, 'stem_linear_rms', '.3f')}/{_f(rms, 'stem_conv_rms', '.3f')}/{_f(rms, 'stem_spectral_rms', '.3f')}"
            lines.append(
                f"| {s['step']} | {_f(lrs, 'encoder_decay')} | {_f(lrs, 'stem_linear_decay')} | {_f(lrs, 'stem_spectral_decay')} | "
                f"{_f(u, 'encoder_decay')} | {_f(u, 'stem_linear_decay')} | {_f(u, 'stem_conv_decay')} | {_f(u, 'stem_spectral_decay')} | {_f(u, 'no_decay')} | `{rms_s}` |"
            )
    # Guard effective supervision comparison
    if "P2_peak_lr" in report["pilots"] or "P3_guard_mix" in report["pilots"]:
        lines += ["", "## Mask Effective Supervision (`P2` vs `P3` last snapshot)", ""]
        lines.append("| Pilot | Sample `(o/g/l)` | Target `(o/g/l)` | Eff tgt tok/step | Guard fallback | Min ctx dist | `jepa (o/g/l)` |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for pid in ("P2_peak_lr", "P3_guard_mix"):
            r = report["pilots"].get(pid)
            if not r or not r.get("telemetry_snapshots"):
                continue
            last_s = r["telemetry_snapshots"][-1]
            mm = last_s.get("mask_metrics") or {}
            sf = "/".join(f"{x:.2f}" for x in mm.get("mode_sample_frac", [0, 0, 0]))
            tf = "/".join(f"{x:.2f}" for x in mm.get("mode_target_frac", [0, 0, 0]))
            d_s = f"{mm.get('guard_min_context_dist_min', 0):.1f}/{mm.get('guard_min_context_dist_mean', 0):.2f}" if mm.get("guard_has_rows") else "—"
            jl = f"{(last_s.get('jepa_loss_orig') or 0):.3f}/{(last_s.get('jepa_loss_guard') or 0):.3f}/{(last_s.get('jepa_loss_long') or 0):.3f}"
            lines.append(
                f"| `{pid}` | `{sf}` | `{tf}` | {mm.get('effective_target_tokens', 0):,} | {mm.get('guard_fallback_rate', 0):.3f} | `{d_s}` | `{jl}` |"
            )
    p4 = report["pilots"].get("P4_resume_equiv") or {}
    if p4.get("resume_checks"):
        lines += ["", "## P4 Interrupt/Resume Exact Equivalence Check", "", f"```json\n{json.dumps(p4['resume_checks'], indent=2)}\n```"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-root", type=Path, default=DEFAULT_LOGS_ROOT)
    parser.add_argument("--arch-root", type=Path, default=DEFAULT_ARCH_ROOT)
    parser.add_argument("--only", nargs="*", default=["P1", "P1b", "P2", "P3", "P4"])
    parser.add_argument("--p2-lr", type=float, default=0.0005)
    parser.add_argument("--p4-variant", choices=("safe", "guard"), default="safe")
    args = parser.parse_args()

    only = {x.upper() for x in args.only}
    mems = _query_gpu_mib()
    if mems and any(v > 128 for v in mems):
        raise RuntimeError(f"GPUs not idle before 29M v0.2 pilot: {mems} MiB")

    report: Dict[str, Any] = {
        "schema": "neobrainbert-29m-v0-2-pilot/2",
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "p4_variant": args.p4_variant,
        "pilots": {},
        "calibration": {},
        "l2_disk_budget": {},
    }

    unscaled_scales = {"encoder_decay": 1.0, "no_decay": 1.0}
    branch_scales = {
        "encoder_decay": 1.0,
        "stem_linear_decay": 0.25,
        "stem_conv_decay": 1.0,
        "stem_spectral_decay": 0.5,
        "head_decay": 1.0,
        "no_decay": 1.0,
    }

    def _record_simple(
        pid: str,
        desc: str,
        cfg_path: str,
        steps: int,
        warmup: int,
        lr: float,
        extra_sets: List[str],
        expected_scales: Dict[str, float],
    ) -> Dict[str, Any]:
        rdir = args.logs_root / pid / "run"
        ldir = args.arch_root / pid
        lp = args.logs_root / pid / "train.log"
        sets = _common_sets(rdir, ldir, f"T29V2_{pid}", steps, warmup, save_steps=steps) + [f"optimizer.lr={lr}"] + extra_sets
        rc, wall, peak = _launch_train(cfg_path, sets, lp)
        parsed = parse_train_log(lp)
        acc = evaluate_simple_pilot_acceptance(
            rc=rc,
            expected_steps=steps,
            parsed=parsed,
            l1_dir=ldir,
            run_dir=rdir,
            expected_scales=expected_scales,
            verify_artifacts=True,
        )
        l1_info = acc["l1_info"]
        vt = l1_info["valid_tokens"] if l1_info else 0
        act_steps = l1_info["step"] if l1_info else 0
        tok_per_step = (vt / float(act_steps)) if (act_steps > 0 and vt > 0) else None
        rec = {
            "desc": desc,
            "steps": steps,
            "warmup": warmup,
            "lr": lr,
            "exit_code": rc,
            "wall_seconds": round(wall, 2),
            "sec_per_step": round(wall / float(act_steps), 3) if act_steps > 0 else None,
            "valid_tokens": vt,
            "global_valid_tok_per_step": tok_per_step,
            "l2_bytes": acc["l2_bytes"],
            "peak_vram_max_mib": max(peak) if peak else None,
            "max_gn": parsed["max_gn"],
            "total_skips": parsed["total_skips"],
            "acceptance_checks": acc["checks"],
            "l1_error": acc["l1_error"],
            "l2_error": acc["l2_error"],
            "lr_check": acc["lr_check"],
            "nonfinite_log_lines": parsed["nonfinite_log_lines"],
            "anomaly_lines": parsed["anomaly_lines"],
            "last_diagnostics": l1_info["last_diagnostics"] if l1_info else None,
            "telemetry_snapshots": _extract_group_summary(acc["telemetry"]),
            "status": "ok" if acc["ok"] else "failed",
        }
        if not acc["ok"]:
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
            unscaled_scales,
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
        if r1.get("l2_bytes"):
            single_gb = r1["l2_bytes"] / float(1024**3)
            report["l2_disk_budget"] = {
                "single_l2_bytes": int(r1["l2_bytes"]),
                "single_l2_mib": round(r1["l2_bytes"] / float(1024**2), 2),
                "single_l2_gb": round(single_gb, 3),
                "projected_32x_gb": round(single_gb * 32.0, 2),
                "free_gb": _query_free_gb(args.logs_root),
            }
        _write_json_atomic(args.logs_root / "pilot_29m_v0_2_report.json", report)

    if "P1B" in only:
        _record_simple(
            "P1b_lr5e4_unscaled",
            "LR-matched control (5e-4, scales=1.0, orig mask)",
            SAFE_CFG, 200, 40, args.p2_lr,
            [
                "optimizer.stem_linear_lr_scale=1.0",
                "optimizer.stem_conv_lr_scale=1.0",
                "optimizer.stem_spectral_lr_scale=1.0",
            ],
            unscaled_scales,
        )

    if "P2" in only:
        _record_simple(
            "P2_peak_lr",
            "branch LR (5e-4, 0.25/1.0/0.5, orig mask)",
            SAFE_CFG, 200, 40, args.p2_lr, [],
            branch_scales,
        )

    if "P3" in only:
        _record_simple(
            "P3_guard_mix",
            "branch LR + 70/20/10 guard mask",
            GUARD_CFG, 200, 40, args.p2_lr, [],
            branch_scales,
        )

    if "P4" in only:
        p4_cfg = SAFE_CFG if args.p4_variant == "safe" else GUARD_CFG
        cont_rdir = args.logs_root / "P4_cont" / "run"
        cont_ldir = args.arch_root / "P4_cont"
        cont_lp = args.logs_root / "P4_cont" / "train.log"
        sets_cont = _common_sets(
            cont_rdir, cont_ldir, "T29V2_P4C", 50, 10, save_steps=25, max_checkpoints=4, telemetry_every_step=True
        ) + [f"optimizer.lr={args.p2_lr}"]
        rc_cont, wall_cont, peak_cont = _launch_train(p4_cfg, sets_cont, cont_lp, append=False)

        res_rdir = args.logs_root / "P4_res" / "run"
        res_ldir = args.arch_root / "P4_res"
        res_lp = args.logs_root / "P4_res" / "train.log"
        sets_a = _common_sets(
            res_rdir, res_ldir, "T29V2_P4R", 50, 10, save_steps=25, max_checkpoints=4, telemetry_every_step=True
        ) + [f"optimizer.lr={args.p2_lr}", "trainer.stop_after_step=25"]
        rc_a, wall_a, peak_a = _launch_train(p4_cfg, sets_a, res_lp, append=False)

        st_a = read_l2_trainer_state(Path(os.path.realpath(res_rdir / "latest_checkpoint")), verify=True) if rc_a == 0 else {"step": -1, "valid_tokens": -1}

        sets_b = _common_sets(
            res_rdir, res_ldir, "T29V2_P4R", 50, 10, save_steps=25, max_checkpoints=4, telemetry_every_step=True
        ) + [f"optimizer.lr={args.p2_lr}", "trainer.resume=true"]
        rc_b, wall_b, peak_b = _launch_train(p4_cfg, sets_b, res_lp, append=True)

        parsed_res = parse_train_log(res_lp)
        equiv: Dict[str, Any]
        try:
            equiv = evaluate_p4_equivalence(
                cont_run_dir=cont_rdir,
                cont_l1_dir=cont_ldir,
                res_run_dir=res_rdir,
                res_l1_dir=res_ldir,
                st_a=st_a,
                rc_cont=rc_cont,
                rc_a=rc_a,
                rc_b=rc_b,
                expected_steps=50,
                pause_step=25,
            )
        except Exception as exc:
            equiv = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        report["pilots"]["P4_resume_equiv"] = {
            "desc": f"50 cont vs 25->stop->strict resume->50 ({args.p4_variant})",
            "steps": 50,
            "warmup": 10,
            "lr": args.p2_lr,
            "exit_code": rc_b if (rc_cont == 0 and rc_a == 0) else (rc_cont or rc_a),
            "wall_seconds": round(wall_cont + wall_a + wall_b, 2),
            "sec_per_step": round((wall_a + wall_b) / 50.0, 3),
            "global_valid_tok_per_step": (equiv.get("step_50_tokens", {}).get("res_l1_valid", 0) / 50.0) if equiv.get("step_50_tokens") else None,
            "peak_vram_max_mib": max(peak_cont + peak_a + peak_b) if (peak_cont or peak_a or peak_b) else None,
            "max_gn": parsed_res["max_gn"],
            "total_skips": parsed_res["total_skips"],
            "resume_checks": equiv,
            "status": "ok" if (equiv.get("ok") and not parsed_res["nonfinite_log_lines"]) else "failed",
        }

    report["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report["all_ok"] = bool(report["pilots"]) and all(r.get("status") == "ok" for r in report["pilots"].values())
    _write_json_atomic(args.logs_root / "pilot_29m_v0_2_report.json", report)
    md = _render_md(report)
    (args.logs_root / "PILOT_29M_V0_2_REPORT.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
