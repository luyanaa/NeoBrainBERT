#!/usr/bin/env python3
"""Next-Gen Stem/Masking Pilot v2 runner (S0-S5, staged 100M -> 500M -> 1B).

Strictly isolated from Stage 2 and Stage 2.5:
  logs    : /root/autodl-tmp/NeoBERT_logs/pilot_stem_v2/<stage>/
  archive : /root/autodl-tmp/NeoBERT_archive/pilot_stem_v2/<stage>/

Stages:
  health100m : 100M valid tokens  [0, 100M]                  (health check only)
  screen500m : 500M valid tokens  [0, 100M, 250M, 500M]      (primary screening)
  confirm1b  :   1B valid tokens  [0, 100M, 250M, 500M, 750M, 1B]

Per completed run, executes:
  1. eval_fixed_jepa.py (J1-J4 + Panel B health)
  2. eval_stage2_mask_geometries.py (G1-G4 + G5_guarded_time_block S_JEPA)
  3. Parseval-exact W1/W2 PatchStem linear projection spectrum (uses effective_weight() for S3)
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS: List[Tuple[str, str, str]] = [
    ("S0", "conf/pilot_stem_v2/s0_hybrid.yaml", "PSV2_S0"),
    ("S1", "conf/pilot_stem_v2/s1_no_spec.yaml", "PSV2_S1"),
    ("S2", "conf/pilot_stem_v2/s2_lin_iso.yaml", "PSV2_S2"),
    ("S3", "conf/pilot_stem_v2/s3_lin_dc_gate.yaml", "PSV2_S3"),
    ("S4", "conf/pilot_stem_v2/s4_guard_gap.yaml", "PSV2_S4"),
    ("S5", "conf/pilot_stem_v2/s5_iso_guard.yaml", "PSV2_S5"),
]
ARM_SLUG: Dict[str, str] = {
    "S0": "s0_hybrid",
    "S1": "s1_no_spec",
    "S2": "s2_lin_iso",
    "S3": "s3_lin_dc_gate",
    "S4": "s4_guard_gap",
    "S5": "s5_iso_guard",
}
STAGE_PRESETS: Dict[str, Tuple[int, List[int]]] = {
    "health100m": (100_000_000, [0, 100_000_000]),
    "screen500m": (500_000_000, [0, 100_000_000, 250_000_000, 500_000_000]),
    "confirm1b": (
        1_000_000_000,
        [0, 100_000_000, 250_000_000, 500_000_000, 750_000_000, 1_000_000_000],
    ),
}
FREQ_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("dc_0Hz", 0.0, 0.5),
    ("slow_2Hz", 0.5, 4.0),
    ("theta_4_6Hz", 4.0, 8.0),
    ("mu_8_12Hz", 8.0, 13.0),
    ("beta_14_28Hz", 13.0, 30.0),
    ("lgam_30_44Hz", 30.0, 45.0),
    ("high_46_128Hz", 45.0, 128.01),
)
DEFAULT_LOGS_BASE = Path("/root/autodl-tmp/NeoBERT_logs/pilot_stem_v2")
DEFAULT_ARCH_BASE = Path("/root/autodl-tmp/NeoBERT_archive/pilot_stem_v2")
DEFAULT_CORPUS_DIR = "/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/corpus"
DEFAULT_STREAM_CONFIG = "conf/ablation_5m/stream_frozen_g2499.yaml"

_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\].*?loss=([0-9.eE+-]+).*?eff_rank=([0-9.eE+-]+).*?"
    r"skip=(\d+).*?tok/s=([0-9.eE+-]+)"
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
        vals = [int(float(line.strip().split()[0])) for line in out.splitlines() if line.strip()]
        if vals:
            return vals
    except Exception:
        pass
    try:
        out = subprocess.check_output(["mthreads-gmi"], stderr=subprocess.DEVNULL, text=True, timeout=10)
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
    for sig in (15, 9):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if pids:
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


def _extract_effective_proj_weight(safetensors_path: Path) -> Tuple[np.ndarray, Optional[float]]:
    """Load stem.proj effective weight (applying SoftDCGatedLinear formula if gate present)."""
    from safetensors.torch import load_file

    sd = load_file(str(safetensors_path), device="cpu")
    k_w = [k for k in sd if k.endswith("stem.proj.weight")][0]
    w = sd[k_w].float().numpy().astype(np.float64)
    k_g = [k for k in sd if k.endswith("stem.proj.dc_gate_logit")]
    if not k_g:
        return w, None
    logit = float(sd[k_g[0]].float().reshape(-1)[0].item())
    gate = 1.0 / (1.0 + math.exp(-max(min(logit, 60.0), -60.0)))
    p_dim = w.shape[1]
    v_dc = np.full((p_dim,), 1.0 / math.sqrt(float(p_dim)), dtype=np.float64)
    w_dc = w @ v_dc
    w_ac = w - np.outer(w_dc, v_dc)
    if p_dim <= 1:
        return gate * w, gate
    ac_rms = float(np.linalg.norm(w_ac, "fro") / math.sqrt(float(p_dim - 1)))
    dc_norm = float(np.linalg.norm(w_dc, 2))
    w_dc_hat = w_dc * (ac_rms / (dc_norm + 1e-8))
    return w_ac + np.outer(gate * w_dc_hat, v_dc), gate


def _parseval_weight_audit(w_arr: np.ndarray, fs: float = 256.0, edge_n: int = 16) -> Dict[str, Any]:
    w = np.asarray(w_arr, dtype=np.float64)
    _d, p_dim = w.shape
    g = w.T @ w
    alpha = float(np.trace(g) / max(p_dim, 1))
    ae = alpha * np.eye(p_dim, dtype=np.float64)
    e_iso = float(np.linalg.norm(g - ae, "fro") / max(np.linalg.norm(ae, "fro"), 1e-12))
    pr = float(p_dim / (1.0 + e_iso ** 2))
    _u, s, vt = np.linalg.svd(w, full_matrices=False)
    ev = np.maximum(s ** 2, 0.0)
    ev_sum = max(float(ev.sum()), 1e-12)
    prob = ev / ev_sum
    erank = float(np.exp(-np.sum(np.where(prob > 1e-12, prob * np.log(np.maximum(prob, 1e-12)), 0.0))))
    vf = np.fft.rfft(vt, axis=-1, norm="ortho")
    pwr = np.abs(vf) ** 2
    if p_dim % 2 == 0:
        pwr[:, 1:-1] *= 2.0
    else:
        pwr[:, 1:] *= 2.0
    wt = (s[:, None] ** 2 * pwr).sum(axis=0)
    np.testing.assert_allclose(wt.sum(), float(np.sum(s ** 2)), rtol=1e-8, atol=1e-10)
    freqs = np.fft.rfftfreq(p_dim, d=1.0 / fs)
    bands = {b: float(wt[(freqs >= f0) & (freqs < f1)].sum() / max(float(wt.sum()), 1e-12)) for b, f0, f1 in FREQ_BANDS}

    w_sq_tot = max(float(np.sum(w ** 2)), 1e-12)
    en = min(edge_n, p_dim // 4)
    edge_share = float(np.sum(w[:, :en] ** 2) + np.sum(w[:, -en:] ** 2)) / w_sq_tot if en > 0 else 0.0
    k5 = min(5, vt.shape[0])
    v5 = vt[:k5]
    w5 = ev[:k5]
    top5_edge = float(
        np.sum(w5 * (np.sum(v5[:, :en] ** 2, axis=1) + np.sum(v5[:, -en:] ** 2, axis=1)))
        / max(float(np.sum(w5)), 1e-12)
    ) if en > 0 else 0.0
    return {
        "e_iso": e_iso,
        "pr": pr,
        "erank": erank,
        "cond": float(s[0] / max(s[-1], 1e-12)),
        "top1_energy_share": float(ev[0] / ev_sum),
        "energy": float(np.sum(s ** 2)),
        "edge_energy_share": edge_share,
        "top5_sv_edge_share": top5_edge,
        "bands": bands,
    }


def _parse_train_log(log_path: Path) -> dict:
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
                    "skip": int(m.group(5)),
                    "tok_s": float(m.group(6)),
                }
            )
    steady = [r["tok_s"] for r in rows if r["step"] > 20] or [r["tok_s"] for r in rows]
    return {
        "last_log": rows[-1] if rows else None,
        "steady_state_tok_s": round(sum(steady) / len(steady), 2) if steady else None,
        "tail_40": txt.splitlines()[-40:],
    }


def _run_one(
    arm_id: str,
    arm_yaml: str,
    base_prefix: str,
    seed: int,
    lr: float,
    base_arm: str,
    *,
    stage: str,
    max_steps: int,
    warmup_steps: int,
    milestones: List[int],
    stream_config: str,
    corpus_dir: str,
    out_root: Path,
    arch_root: Path,
    resume: bool,
) -> dict:
    slug = ARM_SLUG[arm_id]
    run_root = out_root / f"seed_{seed}" / slug
    l1_dir = arch_root / f"seed_{seed}" / slug
    result_path = run_root / "run_result.json"
    if resume and result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            print(f"===== [{stage} seed={seed} {arm_id}] RESUME skip (ok) =====", flush=True)
            return existing

    mems = _query_gpu_mib()
    if mems and any(v > 128 for v in mems):
        raise RuntimeError(f"GPUs not idle before {stage} seed={seed} {arm_id}: {mems} MiB")

    run_dir = run_root / "run"
    run_root.mkdir(parents=True, exist_ok=True)
    l1_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "train.log"
    eval_out = run_root / "fixed_jepa_val.json"
    geom_out = run_root / "mask_geometries_g1_g5.json"
    prefix = f"{base_prefix}_{base_arm}_S{seed}"
    ms_str = "[" + ",".join(str(int(m)) for m in milestones) + "]"

    sets = [
        f"optimizer.lr={lr}",
        f"trainer.max_steps={max_steps}",
        f"scheduler.decay_steps={max_steps}",
        f"scheduler.warmup_steps={warmup_steps}",
        f"trainer.seed={seed}",
        "data.data_seed=42",
        "data.augment_seed=42",
        "trainer.eval_interval=500",
        "trainer.save_steps=1000",
        "trainer.max_checkpoints=2",
        "trainer.log_interval=20",
        "trainer.milestones.enabled=true",
        f"trainer.milestones.prefix={prefix}",
        "trainer.milestones.trigger_on=[total]",
        "trainer.milestones.export_step0=true",
        "trainer.milestones.export_final=true",
        f"trainer.milestones.thresholds={ms_str}",
        f"trainer.output_dir={run_dir}",
        f"trainer.milestones.dir={l1_dir}",
    ]
    if base_arm == "A1_CONV":
        sets += [
            "model.layer_types=[c,s,c,s,c,s,c,s,c,s,c,s]",
            "model.temporal_conv_kernel=7",
            "model.temporal_conv_width=384",
        ]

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
    ]
    for s in sets:
        cmd += ["--set", s]

    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    print(
        f"\n===== [{stage} seed={seed} {arm_id} base={base_arm} lr={lr}] start {max_steps} steps -> {run_root} =====",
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
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
    finally:
        wall_s = time.monotonic() - t0
        peak_per_gpu = mon.stop()

    parsed = _parse_train_log(log_path)
    result: dict = {
        "stage": stage,
        "arm_id": arm_id,
        "base_arm": base_arm,
        "seed": int(seed),
        "lr": float(lr),
        "prefix": prefix,
        "max_steps": int(max_steps),
        "exit_code": rc,
        "wall_seconds": round(wall_s, 2),
        "peak_vram_max_mib": max(peak_per_gpu) if peak_per_gpu else None,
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
        return result

    final_l1 = l1_dir / f"{prefix}_FINAL"
    step0_l1 = l1_dir / f"{prefix}_000000M"
    result["final_l1_dir"] = str(final_l1)
    if not (final_l1 / "metrics.json").is_file():
        result["status"] = "missing_final_l1"
        _write_json_atomic(result_path, result)
        return result

    metrics = json.loads((final_l1 / "metrics.json").read_text(encoding="utf-8"))
    result["valid_tokens"] = int(metrics["valid_tokens"])
    result["fresh_valid_tokens"] = int(metrics.get("fresh_valid_tokens", 0))

    # 1. Fixed J1-J4 + Panel B health
    ev = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ablation_5m" / "eval_fixed_jepa.py"),
            "--l1-dir", str(final_l1),
            "--corpus-dir", corpus_dir,
            "--output", str(eval_out),
            "--device", "musa",
            "--num-workers", "2",
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    result["eval_exit_code"] = ev.returncode
    if ev.returncode == 0 and eval_out.is_file():
        ev_d = json.loads(eval_out.read_text(encoding="utf-8"))
        result["fixed_jepa_val"] = {
            "mean_j1_j4_smooth_l1": ev_d.get("mean_j1_j4_smooth_l1"),
            "health_gate_passed": ev_d.get("health_gate_passed"),
            "panel_b_health": ev_d.get("panel_b_health"),
            "strict_load_ok": ev_d.get("strict_load_ok"),
        }
    else:
        result["status"] = "eval_failed"
        result["eval_stderr_tail"] = (ev.stderr or ev.stdout or "").splitlines()[-25:]

    # 2. Mask geometries G1-G5 (including guarded G5_guarded_time_block S_JEPA)
    gm = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ablation_5m" / "eval_stage2_mask_geometries.py"),
            "--l1-dir", str(final_l1),
            "--corpus-dir", corpus_dir,
            "--output", str(geom_out),
            "--device", "musa",
            "--num-workers", "2",
        ],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    result["geom_exit_code"] = gm.returncode
    if gm.returncode == 0 and geom_out.is_file():
        gm_d = json.loads(geom_out.read_text(encoding="utf-8"))
        result["mask_geometries"] = gm_d.get("geometries")
    else:
        result["status"] = "geom_eval_failed"
        result["geom_stderr_tail"] = (gm.stderr or gm.stdout or "").splitlines()[-25:]

    # 3. Parseval W1 / W2 (uses effective_weight() for S3 SoftDCGatedLinear)
    sf_f = final_l1 / "student.safetensors"
    sf_0 = step0_l1 / "student.safetensors"
    if sf_f.is_file():
        wf, gate_f = _extract_effective_proj_weight(sf_f)
        result["w1"] = _parseval_weight_audit(wf)
        result["dc_gate_final"] = gate_f
        if sf_0.is_file():
            w0, gate_0 = _extract_effective_proj_weight(sf_0)
            result["w2_dw"] = _parseval_weight_audit(wf - w0)
            result["dc_gate_step0"] = gate_0

    _write_json_atomic(result_path, result)
    print(
        f"===== [{stage} seed={seed} {arm_id}] status={result['status']} wall={wall_s:.1f}s "
        f"val_L1={(result.get('fixed_jepa_val') or {}).get('mean_j1_j4_smooth_l1')} "
        f"PR={(result.get('w1') or {}).get('pr')} dc_gate={result.get('dc_gate_final')} =====",
        flush=True,
    )
    return result


def _summarize(out_root: Path, stage: str, base_arm: str, lr: float, arms: List[str], seeds: List[int]) -> Tuple[dict, str]:
    rows: List[Dict[str, Any]] = []
    for arm in arms:
        slug = ARM_SLUG[arm]
        per_seed = []
        for seed in seeds:
            p = out_root / f"seed_{seed}" / slug / "run_result.json"
            if p.is_file():
                per_seed.append(json.loads(p.read_text(encoding="utf-8")))
        if not per_seed:
            continue

        def _mean(vals: List[Optional[float]]) -> Optional[float]:
            clean = [float(v) for v in vals if v is not None]
            return float(np.mean(clean)) if clean else None

        rows.append(
            {
                "arm": arm,
                "n": len(per_seed),
                "ok": sum(1 for r in per_seed if r.get("status") == "ok"),
                "val_l1": _mean([(r.get("fixed_jepa_val") or {}).get("mean_j1_j4_smooth_l1") for r in per_seed]),
                "eff_rank": _mean([((r.get("fixed_jepa_val") or {}).get("panel_b_health") or {}).get("repr_eff_rank") for r in per_seed]),
                "g1_s_jepa": _mean([((r.get("mask_geometries") or {}).get("G1_orig_train") or {}).get("s_jepa_mean") for r in per_seed]),
                "g5_s_jepa": _mean([((r.get("mask_geometries") or {}).get("G5_guarded_time_block") or {}).get("s_jepa_mean") for r in per_seed]),
                "stem_e_iso": _mean([(r.get("w1") or {}).get("e_iso") for r in per_seed]),
                "stem_pr": _mean([(r.get("w1") or {}).get("pr") for r in per_seed]),
                "dc_0hz": _mean([((r.get("w1") or {}).get("bands") or {}).get("dc_0Hz") for r in per_seed]),
                "edge_pct": _mean([(r.get("w1") or {}).get("edge_energy_share") for r in per_seed]),
                "top5_edge_pct": _mean([(r.get("w1") or {}).get("top5_sv_edge_share") for r in per_seed]),
                "dc_gate": _mean([r.get("dc_gate_final") for r in per_seed]),
            }
        )

    def _fmt(v: Optional[float], f: str) -> str:
        return "—" if v is None else format(v, f)

    lines = [
        f"# Next-Gen Stem/Masking Pilot v2 — `{stage}` (`base={base_arm}`, `lr={lr}`)",
        "",
        "| Arm | `ok/n` | `val_L1` ↓ | `eff_rank` | `G1 S_JEPA` | `G5(guard) S_JEPA` | `E_iso` | `PR` | `dc_0Hz%` | `edge%` (`top5%`) | `dc_gate` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dc = "—" if r["dc_0hz"] is None else f"{r['dc_0hz']*100:.2f}%"
        ed = "—" if r["edge_pct"] is None else f"{r['edge_pct']*100:.1f}% ({(r['top5_edge_pct'] or 0.0)*100:.1f}%)"
        lines.append(
            f"| `{r['arm']}` | {r['ok']}/{r['n']} | {_fmt(r['val_l1'], '.5f')} | {_fmt(r['eff_rank'], '.2f')} | "
            f"{_fmt(r['g1_s_jepa'], '.4f')} | {_fmt(r['g5_s_jepa'], '.4f')} | {_fmt(r['stem_e_iso'], '.3f')} | "
            f"{_fmt(r['stem_pr'], '.2f')} | {dc} | {ed} | {_fmt(r['dc_gate'], '.3f')} |"
        )
    payload = {
        "schema": "neobrainbert-pilot-stem-v2-summary/1",
        "stage": stage,
        "base_arm": base_arm,
        "lr": float(lr),
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rows": rows,
    }
    return payload, "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGE_PRESETS), required=True)
    parser.add_argument("--base-arm", choices=("A0_TS", "A1_CONV"), default="A0_TS")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--arms", nargs="*", default=[a[0] for a in ARMS])
    parser.add_argument("--seeds", nargs="*", type=int, default=[42])
    parser.add_argument("--tokens-per-step", type=float, default=198229.42)
    parser.add_argument("--stream-config", default=DEFAULT_STREAM_CONFIG)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--logs-base", type=Path, default=DEFAULT_LOGS_BASE)
    parser.add_argument("--archive-base", type=Path, default=DEFAULT_ARCH_BASE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    b_target, milestones = STAGE_PRESETS[args.stage]
    out_root = args.logs_base / args.stage
    arch_root = args.archive_base / args.stage
    selected = [a for a in ARMS if a[0] in set(args.arms)]
    if not selected:
        raise SystemExit(f"no arms matched {args.arms}")

    if args.summarize_only:
        payload, md = _summarize(out_root, args.stage, args.base_arm, args.lr, [a[0] for a in selected], args.seeds)
        _write_json_atomic(out_root / "pilot_stem_v2_summary.json", payload)
        (out_root / "PILOT_STEM_V2_SUMMARY.md").write_text(md, encoding="utf-8")
        print(md)
        return 0

    max_steps = int(round(float(b_target) / float(args.tokens_per_step)))
    warmup_steps = max(1, int(round(0.05 * max_steps)))
    all_ok = True
    for seed in args.seeds:
        for arm_id, arm_yaml, base_prefix in selected:
            rec = _run_one(
                arm_id, arm_yaml, base_prefix, int(seed), float(args.lr), args.base_arm,
                stage=args.stage, max_steps=max_steps, warmup_steps=warmup_steps,
                milestones=milestones, stream_config=args.stream_config,
                corpus_dir=args.corpus_dir, out_root=out_root, arch_root=arch_root,
                resume=args.resume,
            )
            if rec.get("status") != "ok":
                all_ok = False

    payload, md = _summarize(out_root, args.stage, args.base_arm, args.lr, [a[0] for a in selected], args.seeds)
    _write_json_atomic(out_root / "pilot_stem_v2_summary.json", payload)
    (out_root / "PILOT_STEM_V2_SUMMARY.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
