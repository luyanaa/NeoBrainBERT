#!/usr/bin/env python3
"""Adjacent-milestone W2 update audit (0->500M, 500M->1B, 0->1B) & W4 real-data SV activation audit.

Pure NumPy/CPU (zero MPS/GPU load). Safe to run alongside an active MPS evaluation job.

Key formulas:
  - W2 interval update: ``dW = W_curr - W_prev`` and ``W_curr - alpha * W_prev``
    with Parseval-exact one-sided power spectrum, PR, DC, mu+beta, >45 Hz, and edge share.
  - W4 singular-direction real-EEG contribution (for ``W = U diag(sigma) V^T``):
        ``A_k = sigma_k^2 * E[(v_k^T x)^2]``
        ``e_k = ||P_edge v_k||_2^2`` (first/last ``edge_n=16`` samples = 25% of 128-sample patch)
        ``E_edge,act = sum_k A_k e_k / sum_k A_k``
        ``E_edge,weight = sum_k sigma_k^2 e_k / sum_k sigma_k^2``
    with exact completeness verification ``sum_k A_k == E[||W x||_2^2]``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from safetensors.torch import load_file

from scripts.ablation_5m.eval_bnci2014_001_matrix import _build_bnci_track_inputs, _load_bnci_sessions
from scripts.ablation_5m.eval_spectral_intervention import _parseval_weight_audit
from scripts.v0_2_29m.eval_v0_2_milestone_suite import _select_stratified_indices

DEFAULT_OUT_PREFIX = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "w2_adjacent_and_w4"


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_proj_weight(bundle_dir: Path, component: str = "student") -> np.ndarray:
    fname = "student.safetensors" if component == "student" else "teacher_ema.safetensors"
    sd = load_file(str(bundle_dir / fname), device="cpu")
    keys = [k for k in sd if k.endswith("stem.proj.weight")]
    if len(keys) != 1:
        raise RuntimeError(f"Expected 1 stem.proj.weight in {bundle_dir / fname}, got {keys}")
    return sd[keys[0]].float().numpy().astype(np.float64)


def _summarize_parseval(audit: Dict[str, Any]) -> Dict[str, float]:
    bs = audit["freq_band_shares"]
    return {
        "energy": float(audit["energy"]),
        "pr": float(audit["participation_ratio"]),
        "erank": float(audit["erank"]),
        "e_iso": float(audit["e_iso"]),
        "top1_energy_share": float(audit["top1_energy_share"]),
        "dc_0Hz": float(bs["dc_0Hz"]),
        "slow_2Hz": float(bs["slow_2Hz"]),
        "mu_plus_beta": float(bs["mu_8_12Hz"] + bs["beta_14_28Hz"]),
        "high_gt45": float(bs["high_46_128Hz"]),
        "edge_share": float(audit["edge_energy_share"]),
        "top5_sv_edge_share": float(audit["top5_sv_edge_share"]),
    }


def compute_w2_interval_audit(w_curr: np.ndarray, w_prev: np.ndarray) -> Dict[str, Any]:
    """Compute Parseval-exact W2 metrics for ``dW = W_curr - W_prev`` and ``W_curr - alpha * W_prev``."""
    wc = np.asarray(w_curr, dtype=np.float64)
    wp = np.asarray(w_prev, dtype=np.float64)
    dw = wc - wp
    alpha = float(np.sum(wc * wp) / max(float(np.sum(wp * wp)), 1e-12))
    w_res = wc - alpha * wp

    if float(np.sum(dw ** 2)) <= 1e-24:
        return {
            "zero_diff": True,
            "alpha": alpha,
            "energy": 0.0,
            "dc_0Hz": 0.0,
            "slow_2Hz": 0.0,
            "mu_plus_beta": 0.0,
            "high_gt45": 0.0,
            "edge_share": 0.0,
            "top5_sv_edge_share": 0.0,
            "pr": 0.0,
            "erank": 0.0,
            "top1_energy_share": 0.0,
            "dw_full": None,
            "w_minus_alpha_prev_full": None,
        }

    dw_full = _parseval_weight_audit(dw)
    res_full = None if float(np.sum(w_res ** 2)) <= 1e-24 else _parseval_weight_audit(w_res)
    summary = _summarize_parseval(dw_full)
    return {
        "zero_diff": False,
        "alpha": alpha,
        **summary,
        "dw_full": dw_full,
        "w_minus_alpha_prev_summary": None if res_full is None else _summarize_parseval(res_full),
        "w_minus_alpha_prev_full": res_full,
    }


def compute_w4_singular_activation(
    w_proj: np.ndarray,
    patches: np.ndarray,
    valid: np.ndarray,
    *,
    edge_n: int = 16,
    top_ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """Compute W4 real-data activation energy ``A_k = sigma_k^2 * E[(v_k^T x)^2]`` & ``E_edge,act``."""
    w = np.asarray(w_proj, dtype=np.float64)
    _u, s, vt = np.linalg.svd(w, full_matrices=False)
    rank = int(s.size)
    x = np.asarray(patches, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if x.shape[0] == 0:
        raise ValueError("No valid tokens supplied to compute_w4_singular_activation")

    proj_v = x @ vt.T  # (M, R)
    act_k = (s ** 2) * np.mean(proj_v ** 2, axis=0)
    direct_e = float(np.mean(np.sum((x @ w.T) ** 2, axis=1)))
    np.testing.assert_allclose(float(act_k.sum()), direct_e, rtol=1e-6, atol=1e-8)

    w_k = s ** 2
    e_k = np.sum(vt[:, :edge_n] ** 2, axis=1) + np.sum(vt[:, -edge_n:] ** 2, axis=1)
    tot_w = max(float(w_k.sum()), 1e-12)
    tot_a = max(float(act_k.sum()), 1e-12)

    e_edge_weight = float(np.sum(w_k * e_k) / tot_w)
    e_edge_act = float(np.sum(act_k * e_k) / tot_a)

    per_k: Dict[str, Dict[str, float]] = {}
    for k in top_ks:
        kk = min(int(k), rank)
        wk_sum = max(float(np.sum(w_k[:kk])), 1e-12)
        ak_sum = max(float(np.sum(act_k[:kk])), 1e-12)
        per_k[f"top_{int(k)}"] = {
            "weight_energy_share": float(np.sum(w_k[:kk]) / tot_w),
            "activation_energy_share": float(np.sum(act_k[:kk]) / tot_a),
            "weight_edge_share": float(np.sum(w_k[:kk] * e_k[:kk]) / wk_sum),
            "activation_edge_share": float(np.sum(act_k[:kk] * e_k[:kk]) / ak_sum),
        }

    k_top = min(10, rank)
    breakdown: List[Dict[str, float]] = []
    for i in range(k_top):
        ws = float(w_k[i] / tot_w)
        ac = float(act_k[i] / tot_a)
        breakdown.append(
            {
                "k": int(i + 1),
                "sigma": float(s[i]),
                "weight_share": ws,
                "act_share": ac,
                "act_to_weight_ratio": float(ac / max(ws, 1e-12)),
                "edge_share": float(e_k[i]),
            }
        )

    k5 = min(5, rank)
    return {
        "rank": rank,
        "n_valid_tokens": int(x.shape[0]),
        "edge_n": int(edge_n),
        "total_weight_energy": float(tot_w),
        "total_activation_energy_per_token": float(tot_a),
        "completeness_abs_err": float(abs(float(act_k.sum()) - direct_e)),
        "top5_weight_energy_share": float(np.sum(w_k[:k5]) / tot_w),
        "top5_activation_energy_share": float(np.sum(act_k[:k5]) / tot_a),
        "top5_weight_edge_share": float(np.sum(w_k[:k5] * e_k[:k5]) / max(float(np.sum(w_k[:k5])), 1e-12)),
        "top5_activation_edge_share": float(np.sum(act_k[:k5] * e_k[:k5]) / max(float(np.sum(act_k[:k5])), 1e-12)),
        "E_edge_weight": e_edge_weight,
        "E_edge_act": e_edge_act,
        "per_k": per_k,
        "top10_sv_breakdown": breakdown,
    }


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# `W1 / W2` Adjacent-Milestone Updates & `W4` Singular-Direction Activation Audit",
        "",
        "> Pure Parseval-exact SVD analysis comparing matched-token **`v0.1`** vs **`v0.2-Safe`** (`0M → 500M → 1B`).",
        "> `E_edge,act = sum_k A_k ||P_edge v_k||^2 / sum_k A_k` where `A_k = sigma_k^2 * E[(v_k^T x)^2]` over stratified BNCI trials.",
        (
            "> **Input caliber (unified with downstream BNCI/W5)**: "
            f"`B0_native` bandpass {payload.get('input_caliber', {}).get('tracks', {}).get('B0_native', {}).get('bandpass_hz')} "
            "with line notches 50/60 Hz; "
            f"`B3_mi_8_30` bandpass {payload.get('input_caliber', {}).get('tracks', {}).get('B3_mi_8_30', {}).get('bandpass_hz')}, no notch; "
            f"`drop_sec=0.0`, `eog_regress=False`, `max_trials={payload.get('max_trials')}`, "
            f"`seed={payload.get('input_caliber', {}).get('seed')}` (same stratified subset and valid-token mask as W5 and milestone-suite BNCI)."
        ),
        "",
        "## 1. `W1` Snapshot Comparison (`0M / 500M / 1B`)",
        "",
        "| Model | `PR` | `erank` | `top1%` | `DC%` | `Slow 2Hz%` | `μ+β%` | `>45Hz%` | `Edge%` | `Top5 SV Edge%` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, w in payload["w1"].items():
        lines.append(
            f"| `{name}` | {w['pr']:.2f} | {w['erank']:.1f} | {w['top1_energy_share']*100:.2f}% | "
            f"{w['dc_0Hz']*100:.2f}% | {w['slow_2Hz']*100:.2f}% | {w['mu_plus_beta']*100:.2f}% | "
            f"{w['high_gt45']*100:.2f}% | {w['edge_share']*100:.2f}% | {w['top5_sv_edge_share']*100:.2f}% |"
        )

    lines += [
        "",
        "## 2. `W2` Interval Update Decomposition (`0→500M`, `500M→1B`, `0→1B`)",
        "",
        "| Arm / Interval | `α` | `E_dW` | `PR(dW)` | `DC%` | `Edge%` | `Top5 Edge%` | `μ+β%` | `>45Hz%` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, u in payload["w2_intervals"].items():
        lines.append(
            f"| `{key}` | {u['alpha']:.3f} | {u['energy']:.2f} | {u['pr']:.2f} | "
            f"{u['dc_0Hz']*100:.2f}% | {u['edge_share']*100:.2f}% | {u['top5_sv_edge_share']*100:.2f}% | "
            f"{u['mu_plus_beta']*100:.2f}% | {u['high_gt45']*100:.2f}% |"
        )

    lines += [
        "",
        "## 3. `W4` Real-EEG Singular-Direction Activation Contributions",
        "",
        "| Model | Track | `Top5 W%` | `Top5 Act%` | `Top5 W-Edge%` | `Top5 Act-Edge%` | `E_edge,weight` | **`E_edge,act`** |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, by_trk in payload["w4"].items():
        for trk, w4 in by_trk.items():
            lines.append(
                f"| `{mname}` | `{trk}` | {w4['top5_weight_energy_share']*100:.2f}% | "
                f"{w4['top5_activation_energy_share']*100:.2f}% | "
                f"{w4['top5_weight_edge_share']*100:.2f}% | "
                f"{w4['top5_activation_edge_share']*100:.2f}% | "
                f"{w4['E_edge_weight']*100:.2f}% | **{w4['E_edge_act']*100:.2f}%** |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--max-trials", type=int, default=288)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    safe_root = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.2" / "safe"
    v01_root = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "L1"
    weights: Dict[str, np.ndarray] = {
        "v01_0M": _load_proj_weight(v01_root / "T29_000000M", "student"),
        "v01_500M": _load_proj_weight(v01_root / "T29_000500M", "student"),
        "v01_1B": _load_proj_weight(v01_root / "T29_001000M", "student"),
        "safe_0M": _load_proj_weight(safe_root / "T29V2_000000M", "student"),
        "safe_500M_stu": _load_proj_weight(safe_root / "T29V2_000500M", "student"),
        "safe_500M_ema": _load_proj_weight(safe_root / "T29V2_000500M", "teacher_ema"),
        "safe_1B_stu": _load_proj_weight(safe_root / "T29V2_001000M", "student"),
        "safe_1B_ema": _load_proj_weight(safe_root / "T29V2_001000M", "teacher_ema"),
    }

    w1_out = {k: _summarize_parseval(_parseval_weight_audit(w)) for k, w in weights.items()}
    intervals = [
        ("v01 / 0->500M", "v01_500M", "v01_0M"),
        ("v01 / 500M->1B", "v01_1B", "v01_500M"),
        ("v01 / 0->1B", "v01_1B", "v01_0M"),
        ("safe_stu / 0->500M", "safe_500M_stu", "safe_0M"),
        ("safe_stu / 500M->1B", "safe_1B_stu", "safe_500M_stu"),
        ("safe_stu / 0->1B", "safe_1B_stu", "safe_0M"),
        ("safe_ema / 0->500M", "safe_500M_ema", "safe_0M"),
        ("safe_ema / 500M->1B", "safe_1B_ema", "safe_500M_ema"),
        ("safe_ema / 0->1B", "safe_1B_ema", "safe_0M"),
    ]
    w2_out = {lbl: compute_w2_interval_audit(weights[cur], weights[prv]) for lbl, cur, prv in intervals}

    print("[cache] loading BNCI2014_001 for W4 real-EEG activation audit...", flush=True)
    sess_records, _ = _load_bnci_sessions()
    track_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for trk, bp, notches in (
        ("B0_native", (0.5, 45.0), (50.0, 60.0)),
        ("B3_mi_8_30", (8.0, 30.0), ()),
    ):
        p, _c, v, y, s, _ss, _ch, _ = _build_bnci_track_inputs(
            sess_records, bandpass=bp, notches=notches, drop_sec=0.0, eog_regress=False
        )
        idx = _select_stratified_indices(s, y, max_n=args.max_trials, seed=args.seed)
        track_data[trk] = (p[idx], v[idx])

    w4_out: Dict[str, Dict[str, Any]] = {}
    for mname, w in weights.items():
        w4_out[mname] = {
            trk: compute_w4_singular_activation(w, pp, vv, edge_n=16)
            for trk, (pp, vv) in track_data.items()
        }

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-29m-v0-2-w2-adjacent-and-w4/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "overlap_status": "unresolved",
        "benchmark_role": "development",
        "max_trials": int(args.max_trials),
        "input_caliber": {
            "seed": int(args.seed),
            "drop_sec": 0.0,
            "eog_regress": False,
            "valid_token_mask": True,
            "tracks": {
                "B0_native": {
                    "bandpass_hz": [0.5, 45.0],
                    "notches_hz": [50.0, 60.0],
                },
                "B3_mi_8_30": {
                    "bandpass_hz": [8.0, 30.0],
                    "notches_hz": [],
                },
            },
        },
        "w1": w1_out,
        "w2_intervals": w2_out,
        "w4": w4_out,
    }
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    _write_json_atomic(out_json, payload)
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"), flush=True)
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
