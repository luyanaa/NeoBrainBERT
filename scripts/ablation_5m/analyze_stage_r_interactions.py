#!/usr/bin/env python3
"""Zero-forward-pass Backbone x Readout Interaction (I_R) analysis for Stage R.

Reads stage_r_readouts_and_fusion.json (supports partial in-progress JSONs
gracefully) and computes subject-paired statistics across all 9 BNCI subjects:

    delta_R[s] = (BA[PT, R][s] - BA[Rnd3, R][s]) * 100.0
    I_R[s]     = delta_R[s] - delta_R0[s]

where R0 is R0_valid_mean at the same depth tap (cross-tap I_R_vs_mid_R0
against mid_pre_norm / R0_valid_mean is also saved in JSON).

Pure NumPy/stdlib implementation (zero torch/MNE import overhead).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "stage_r_readouts_and_fusion.json"
DEFAULT_OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "stage_r_interactions.json"
DEFAULT_OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "STAGE_R_INTERACTIONS.md"

RANDOM_KEYS: Tuple[str, ...] = ("random_42", "random_43", "random_44")
TRAINED_KEYS: Tuple[str, ...] = ("c5", "final_student", "final_ema")
READOUT_KEYS_FULL: Tuple[str, ...] = (
    "R0_valid_mean",
    "R1_lateralized",
    "R2_mean_std",
    "R3_ch_temp_var",
    "R3b_mean_plus_chvar",
    "R4a_gram_raw",
    "R4b_gram_tcent",
    "R5a_log_gram_raw",
    "R5b_log_gram_tcent",
    "R5c_log_gram_tcent_trnorm",
    "R5d_log_gram_tcent_trnorm_logtr",
    "R5e_log_gram_tcent_postLN",
    "R6_latent_csp_lda",
)
READOUT_KEYS_COMPACT: Tuple[str, ...] = (
    "R0_valid_mean",
    "R2_mean_std",
    "R3_ch_temp_var",
    "R4b_gram_tcent",
    "R5b_log_gram_tcent",
    "R5c_log_gram_tcent_trnorm",
    "R5d_log_gram_tcent_trnorm_logtr",
    "R6_latent_csp_lda",
)
TAP_SPECS: Tuple[Tuple[str, str], ...] = (
    ("stem_pre_norm", "compact"),
    ("stem_post_norm", "compact"),
    ("mid_pre_norm", "full"),
    ("last_pre_norm", "compact"),
    ("last_post_norm", "full"),
)
KEY_SUMMARY_READOUTS: Tuple[str, ...] = (
    "R2_mean_std",
    "R5b_log_gram_tcent",
    "R5d_log_gram_tcent_trnorm_logtr",
    "R6_latent_csp_lda",
)
MODEL_LABELS: Dict[str, str] = {
    "c5": "C5",
    "final_student": "Final",
    "final_ema": "EMA",
}
FUSION_KEYS: Tuple[str, ...] = (
    "F2_concat_r0",
    "F2b_concat_r5",
    "F3_stack_csp_r0",
    "F3b_stack_csp_r5",
    "F4_stack_3way_r0",
    "F4b_stack_3way_r5",
)
FUSION_REF_KEYS: Tuple[str, ...] = ("F0_raw_csp", "F0b_raw_riem", "F4_ref_2way")
REGIME_LABELS: Dict[str, str] = {
    "loso": "LOSO (9-fold)",
    "te": "T->E (within-subject)",
    "fs_other8_full": "Few-Shot other8_full (Self E)",
    "fs_auc_4_32": "Few-Shot AUC[4..32] (Self E)",
    "fs_selfT_max": "Few-Shot selfT_max (Self E)",
}


def _paired_stats(diff_pp: np.ndarray, *, n_boot: int = 10_000, seed: int = 42) -> Dict[str, Any]:
    """Compute mean, percentile bootstrap CI95, p_boot, exact 2^n sign-flip p, and W/T/L."""
    d = np.asarray(diff_pp, dtype=np.float64)
    n = int(d.size)
    if n == 0:
        return {
            "n": 0,
            "mean_pp": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "p_boot": None,
            "p_exact_flip": None,
            "wtl": "0/0/0",
        }
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(bm, [0.025, 0.975])
    p_boot = float(min(1.0, 2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0))))

    if n <= 12:
        signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        pm = (signs * d[None, :]).mean(axis=1)
        p_flip = float(np.mean(np.abs(pm) >= abs(obs) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(50_000, n))
        pm = (signs * d[None, :]).mean(axis=1)
        p_flip = float((np.sum(np.abs(pm) >= abs(obs) - 1e-12) + 1) / (50_000 + 1))

    wins = int(np.sum(d > 1e-9))
    losses = int(np.sum(d < -1e-9))
    ties = int(n - wins - losses)
    return {
        "n": n,
        "mean_pp": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_boot": p_boot,
        "p_exact_flip": p_flip,
        "wtl": f"{wins}/{ties}/{losses}",
    }


def _extract_subject_map(entry: Dict[str, Any], regime: str, task: str) -> Optional[Dict[str, float]]:
    """Return {subject: ba_fraction} (0..1) for a regime, or None if unavailable."""
    if regime == "loso":
        m = entry.get("per_subject_loso")
        return {k: float(v) for k, v in m.items()} if m else None
    if regime == "te":
        m = entry.get("per_subject_te")
        return {k: float(v) for k, v in m.items()} if m else None

    fs = entry.get("fewshot_per_subject") or {}
    if not fs:
        return None
    if regime == "fs_other8_full":
        m = fs.get("other8_full")
        return {k: float(v) for k, v in m.items()} if m else None
    if regime == "fs_selfT_max":
        key = "selfT_256" if task == "4cls" else "selfT_128"
        m = fs.get(key)
        return {k: float(v) for k, v in m.items()} if m else None
    if regime == "fs_auc_4_32":
        c4 = fs.get("fewshot_bal_4")
        c16 = fs.get("fewshot_bal_16")
        c32 = fs.get("fewshot_bal_32")
        if not (c4 and c16 and c32):
            return None
        subjs = sorted(set(c4.keys()) & set(c16.keys()) & set(c32.keys()))
        if not subjs:
            return None
        u = np.asarray([math.log2(4.0), math.log2(16.0), math.log2(32.0)], dtype=np.float64)
        trap_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        span = float(u[-1] - u[0])
        out: Dict[str, float] = {}
        for s in subjs:
            vals = np.asarray([float(c4[s]), float(c16[s]), float(c32[s])], dtype=np.float64)
            out[s] = float(trap_fn(vals, u) / span)
        return out
    return None


def _classify_interaction(val_pp: Optional[float]) -> str:
    if val_pp is None:
        return "N/A"
    if val_pp < -1.0:
        return "Overlap/Substitution"
    if val_pp > 1.0:
        return "Synergy/Unlock"
    return "Neutral/Additive"


def analyze_payload(
    payload: Dict[str, Any],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    tracks_in = payload.get("tracks") or {}
    out: Dict[str, Any] = {
        "schema": "neobrainbert-stage-r-interactions/1",
        "source_schema": payload.get("schema"),
        "random_keys": list(RANDOM_KEYS),
        "trained_keys": list(TRAINED_KEYS),
        "n_boot": n_boot,
        "seed": seed,
        "tracks": {},
    }

    regimes = ("loso", "te", "fs_other8_full", "fs_auc_4_32", "fs_selfT_max")

    for track_name, track_data in tracks_in.items():
        sr_raw = track_data.get("stage_r_raw") or {}
        avail_models = [m for m in (*RANDOM_KEYS, *TRAINED_KEYS) if m in sr_raw]
        avail_rnd = [m for m in RANDOM_KEYS if m in sr_raw]
        avail_tr = [m for m in TRAINED_KEYS if m in sr_raw]
        is_complete = (len(avail_rnd) == len(RANDOM_KEYS)) and (len(avail_tr) == len(TRAINED_KEYS))

        t_out: Dict[str, Any] = {
            "available_models": avail_models,
            "available_random": avail_rnd,
            "available_trained": avail_tr,
            "is_complete": is_complete,
            "tasks": {},
        }

        if len(avail_rnd) == 0:
            out["tracks"][track_name] = t_out
            continue

        for task in ("4cls", "2cls"):
            if not all(task in sr_raw[m] for m in avail_rnd):
                continue
            task_out: Dict[str, Any] = {}
            for regime in regimes:
                reg_out: Dict[str, Any] = {}
                # Reference mid_pre_norm / R0_valid_mean maps for cross-tap comparison
                mid_r0_rnd_maps = [
                    _extract_subject_map(sr_raw[m][task].get("mid_pre_norm", {}).get("R0_valid_mean", {}), regime, task)
                    for m in avail_rnd
                ]
                mid_r0_rnd_avg: Optional[Dict[str, float]] = None
                if all(x is not None for x in mid_r0_rnd_maps):
                    common_mid = sorted(set.intersection(*(set(x.keys()) for x in mid_r0_rnd_maps)))  # type: ignore[arg-type]
                    if common_mid:
                        mid_r0_rnd_avg = {
                            s: float(np.mean([x[s] for x in mid_r0_rnd_maps]))  # type: ignore[index]
                            for s in common_mid
                        }

                for tap_name, mode in TAP_SPECS:
                    rkeys = READOUT_KEYS_FULL if mode == "full" else READOUT_KEYS_COMPACT
                    if not all(tap_name in sr_raw[m][task] for m in avail_rnd):
                        continue

                    r0_rnd_maps = [
                        _extract_subject_map(sr_raw[m][task][tap_name].get("R0_valid_mean", {}), regime, task)
                        for m in avail_rnd
                    ]
                    if not all(x is not None for x in r0_rnd_maps):
                        continue
                    r0_subjs = sorted(set.intersection(*(set(x.keys()) for x in r0_rnd_maps)))  # type: ignore[arg-type]
                    if not r0_subjs:
                        continue
                    r0_rnd_avg = {
                        s: float(np.mean([x[s] for x in r0_rnd_maps]))  # type: ignore[index]
                        for s in r0_subjs
                    }

                    tap_out: Dict[str, Any] = {}
                    for rk in rkeys:
                        rnd_maps = [
                            _extract_subject_map(sr_raw[m][task][tap_name].get(rk, {}), regime, task)
                            for m in avail_rnd
                        ]
                        if not all(x is not None for x in rnd_maps):
                            continue
                        common_s = sorted(set(r0_subjs) & set.intersection(*(set(x.keys()) for x in rnd_maps)))  # type: ignore[arg-type]
                        if not common_s:
                            continue
                        rnd_avg = {
                            s: float(np.mean([x[s] for x in rnd_maps]))  # type: ignore[index]
                            for s in common_s
                        }

                        row: Dict[str, Any] = {
                            "n_subjects": len(common_s),
                            "random_ba_pct": float(np.mean([rnd_avg[s] for s in common_s])) * 100.0,
                            "models": {},
                        }
                        for m_idx, mk in enumerate(avail_tr):
                            m_task = sr_raw[mk].get(task, {})
                            m_map = _extract_subject_map(m_task.get(tap_name, {}).get(rk, {}), regime, task)
                            m_r0_map = _extract_subject_map(m_task.get(tap_name, {}).get("R0_valid_mean", {}), regime, task)
                            if m_map is None or m_r0_map is None:
                                continue
                            ms = sorted(set(common_s) & set(m_map.keys()) & set(m_r0_map.keys()))
                            if not ms:
                                continue
                            ba_m = np.asarray([m_map[s] * 100.0 for s in ms], dtype=np.float64)
                            ba_rnd = np.asarray([rnd_avg[s] * 100.0 for s in ms], dtype=np.float64)
                            ba_m_r0 = np.asarray([m_r0_map[s] * 100.0 for s in ms], dtype=np.float64)
                            ba_rnd_r0 = np.asarray([r0_rnd_avg[s] * 100.0 for s in ms], dtype=np.float64)

                            delta_r = ba_m - ba_rnd
                            delta_r0 = ba_m_r0 - ba_rnd_r0
                            i_r = delta_r - delta_r0

                            st_delta = _paired_stats(delta_r, n_boot=n_boot, seed=seed + m_idx)
                            st_ir = _paired_stats(i_r, n_boot=n_boot, seed=seed + 100 + m_idx)

                            m_entry: Dict[str, Any] = {
                                "ba_pct": float(np.mean(ba_m)),
                                "delta_pp": st_delta,
                                "interaction_pp": st_ir,
                                "classification": _classify_interaction(st_ir["mean_pp"]) if rk != "R0_valid_mean" else "Reference",
                                "per_subject_delta_pp": {s: float(v) for s, v in zip(ms, delta_r)},
                                "per_subject_interaction_pp": {s: float(v) for s, v in zip(ms, i_r)},
                            }

                            # Cross-tap interaction vs mid_pre_norm / R0_valid_mean
                            m_mid_r0_map = _extract_subject_map(
                                m_task.get("mid_pre_norm", {}).get("R0_valid_mean", {}), regime, task
                            )
                            if m_mid_r0_map is not None and mid_r0_rnd_avg is not None:
                                cms = sorted(set(ms) & set(m_mid_r0_map.keys()) & set(mid_r0_rnd_avg.keys()))
                                if cms:
                                    d_r_c = np.asarray([(m_map[s] - rnd_avg[s]) * 100.0 for s in cms], dtype=np.float64)
                                    d_mid_r0 = np.asarray([(m_mid_r0_map[s] - mid_r0_rnd_avg[s]) * 100.0 for s in cms], dtype=np.float64)
                                    m_entry["interaction_vs_mid_R0_pp"] = _paired_stats(
                                        d_r_c - d_mid_r0, n_boot=n_boot, seed=seed + 200 + m_idx
                                    )
                            row["models"][mk] = m_entry
                        tap_out[rk] = row
                    if tap_out:
                        reg_out[tap_name] = tap_out
                if reg_out:
                    task_out[regime] = reg_out
            if task_out:
                t_out["tasks"][task] = task_out

        # Formal paired Fusion pretraining gain: F_gain = BA(Fusion+PT) - BA(Fusion+Random_3seed)
        fus_raw = track_data.get("fusion") or {}
        f_avail_rnd = [m for m in RANDOM_KEYS if m in fus_raw]
        f_avail_tr = [m for m in TRAINED_KEYS if m in fus_raw]
        fusion_gain: Dict[str, Any] = {}
        if f_avail_rnd and f_avail_tr:
            for task in ("4cls", "2cls"):
                if not all(task in fus_raw[m] for m in f_avail_rnd):
                    continue
                task_fg: Dict[str, Any] = {}
                splits = sorted(fus_raw[f_avail_rnd[0]][task].keys())
                for sp in splits:
                    sp_fg: Dict[str, Any] = {"refs": {}, "methods": {}}
                    # Record model-independent traditional references from first available model
                    ref_src = fus_raw[f_avail_rnd[0]][task][sp]
                    for rk in FUSION_REF_KEYS:
                        if rk in ref_src:
                            sp_fg["refs"][rk] = {
                                "ba_pct": float(ref_src[rk]["ba"]) * 100.0,
                                "ce": float(ref_src[rk]["ce"]),
                            }
                    for fk in FUSION_KEYS:
                        if not all(fk in fus_raw[m][task][sp] for m in f_avail_rnd):
                            continue
                        rnd_ba_maps = [fus_raw[m][task][sp][fk]["per_subject_ba"] for m in f_avail_rnd]
                        rnd_ce_maps = [fus_raw[m][task][sp][fk]["per_subject_ce"] for m in f_avail_rnd]
                        common_s = sorted(set.intersection(*(set(x.keys()) for x in rnd_ba_maps)))
                        if not common_s:
                            continue
                        rnd_ba_avg = {s: float(np.mean([x[s] for x in rnd_ba_maps])) for s in common_s}
                        rnd_ce_avg = {s: float(np.mean([x[s] for x in rnd_ce_maps])) for s in common_s}
                        fk_out: Dict[str, Any] = {
                            "n_subjects": len(common_s),
                            "random_ba_pct": float(np.mean([rnd_ba_avg[s] for s in common_s])) * 100.0,
                            "random_ce": float(np.mean([rnd_ce_avg[s] for s in common_s])),
                            "models": {},
                        }
                        for m_idx, mk in enumerate(f_avail_tr):
                            m_sp = fus_raw[mk].get(task, {}).get(sp, {})
                            if fk not in m_sp:
                                continue
                            m_ba_map = m_sp[fk]["per_subject_ba"]
                            m_ce_map = m_sp[fk]["per_subject_ce"]
                            ms = sorted(set(common_s) & set(m_ba_map.keys()) & set(m_ce_map.keys()))
                            if not ms:
                                continue
                            f_gain_arr = np.asarray([(float(m_ba_map[s]) - rnd_ba_avg[s]) * 100.0 for s in ms], dtype=np.float64)
                            # Positive delta_ce_vs_rnd means lower cross-entropy (better calibration) than Random
                            dce_arr = np.asarray([rnd_ce_avg[s] - float(m_ce_map[s]) for s in ms], dtype=np.float64)
                            fk_out["models"][mk] = {
                                "ba_pct": float(np.mean([float(m_ba_map[s]) for s in ms])) * 100.0,
                                "ce": float(np.mean([float(m_ce_map[s]) for s in ms])),
                                "f_gain_pp": _paired_stats(f_gain_arr, n_boot=n_boot, seed=seed + 300 + m_idx),
                                "delta_ce_vs_rnd": float(np.mean(dce_arr)),
                                "per_subject_f_gain_pp": {s: float(v) for s, v in zip(ms, f_gain_arr)},
                            }
                        sp_fg["methods"][fk] = fk_out
                    if sp_fg["methods"]:
                        task_fg[sp] = sp_fg
                if task_fg:
                    fusion_gain[task] = task_fg
        t_out["fusion_gain"] = fusion_gain
        out["tracks"][track_name] = t_out
    return out


def _fmt_pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.2f}%"


def _fmt_delta(m_entry: Optional[Dict[str, Any]]) -> str:
    if not m_entry:
        return "—"
    v = m_entry["delta_pp"]["mean_pp"]
    return "—" if v is None else f"{v:+.2f}"


def _fmt_ir(m_entry: Optional[Dict[str, Any]], *, detailed: bool = False) -> str:
    if not m_entry:
        return "—"
    st = m_entry["interaction_pp"]
    v = st["mean_pp"]
    if v is None:
        return "—"
    if detailed:
        return (
            f"{v:+.2f} [{st['ci95_lo']:+.2f}, {st['ci95_hi']:+.2f}], "
            f"p={st['p_exact_flip']:.4f}, {st['wtl']}"
        )
    return f"{v:+.2f} (p={st['p_exact_flip']:.4f})"


def render_markdown(res: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Stage R Backbone × Readout Interaction Analysis (`I_R`)",
        "",
        "> **Definitions** (subject-paired across 9 BNCI2014_001 subjects, in percentage points):",
        "> - `Δ_R = BA(PT, R) − BA(Random_3seed, R)`",
        "> - `I_R = Δ_R − Δ_R0` (same-tap `R0_valid_mean` reference; cross-tap `I_R_vs_mid_R0` saved in JSON)",
        "> - Classification heuristic: **Overlap/Substitution** (`I_R < −1.0 pp`), **Neutral/Additive** (`|I_R| ≤ 1.0 pp`), **Synergy/Unlock** (`I_R > +1.0 pp`).",
        "> - Exact two-sided sign-flip `p` over all `2^9 = 512` permutations; 95% paired subject bootstrap CI (`10,000` resamples).",
        "",
    ]

    if not res.get("tracks"):
        lines.append("_No tracks found in input JSON._")
        return "\n".join(lines) + "\n"

    for track_name, td in res["tracks"].items():
        status = "COMPLETE" if td["is_complete"] else "PARTIAL"
        lines.append(
            f"## Track: `{track_name}` (`{status}`; available: `{', '.join(td['available_models'])}`)"
        )
        lines.append("")
        if not td["available_trained"]:
            lines.append("_No trained models saved yet for this track; Random baseline ready._")
            lines.append("")
            continue

        tasks = td.get("tasks") or {}
        for task in ("4cls", "2cls"):
            if task not in tasks:
                continue
            for regime in ("loso", "te", "fs_other8_full", "fs_auc_4_32", "fs_selfT_max"):
                reg_data = tasks[task].get(regime)
                if not reg_data:
                    continue
                lines.append(f"### `{task}` — {REGIME_LABELS.get(regime, regime)}")
                lines.append("")
                for tap_name, _mode in TAP_SPECS:
                    tap_data = reg_data.get(tap_name)
                    if not tap_data:
                        continue
                    lines.append(f"#### Tap: `{tap_name}`")
                    lines.append("")
                    lines.append(
                        "| Readout | Random | C5 | Final | EMA | ΔC5 | ΔFinal | ΔEMA | I_R(C5) | I_R(Final) [CI95, p, W/T/L] | I_R(EMA) |"
                    )
                    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
                    for rk, row in tap_data.items():
                        ms = row["models"]
                        mc5 = ms.get("c5")
                        mfin = ms.get("final_student")
                        mema = ms.get("final_ema")
                        lines.append(
                            f"| `{rk}` | {_fmt_pct(row['random_ba_pct'])} | "
                            f"{_fmt_pct(mc5['ba_pct'] if mc5 else None)} | "
                            f"{_fmt_pct(mfin['ba_pct'] if mfin else None)} | "
                            f"{_fmt_pct(mema['ba_pct'] if mema else None)} | "
                            f"{_fmt_delta(mc5)} | {_fmt_delta(mfin)} | {_fmt_delta(mema)} | "
                            f"{_fmt_ir(mc5)} | {_fmt_ir(mfin, detailed=True)} | {_fmt_ir(mema)} |"
                        )
                    lines.append("")

        # Interaction Classification Summary for key readouts at mid_pre_norm / last_post_norm
        lines.append(f"### Interaction Classification Summary (`{track_name}`, Key Readouts, `LOSO` & `T→E`)")
        lines.append("")
        lines.append("| Task | Regime | Tap | Readout | Model | `I_R` (pp) | `p_flip` | `W/T/L` | Category |")
        lines.append("|---|---|---|---|---|---:|---:|---|---|")
        found_summary = False
        for task in ("4cls", "2cls"):
            for regime in ("loso", "te"):
                for tap_name in ("mid_pre_norm", "last_post_norm"):
                    tap_data = tasks.get(task, {}).get(regime, {}).get(tap_name, {})
                    for rk in KEY_SUMMARY_READOUTS:
                        row = tap_data.get(rk)
                        if not row:
                            continue
                        for mk in TRAINED_KEYS:
                            m_entry = row["models"].get(mk)
                            if not m_entry:
                                continue
                            found_summary = True
                            st = m_entry["interaction_pp"]
                            lines.append(
                                f"| `{task}` | `{regime}` | `{tap_name}` | `{rk}` | `{MODEL_LABELS[mk]}` | "
                                f"{st['mean_pp']:+.2f} | {st['p_exact_flip']:.4f} | `{st['wtl']}` | {m_entry['classification']} |"
                            )
        if not found_summary:
            lines.append("| — | — | — | — | — | — | — | — | _Pending trained models_ |")
        lines.append("")

        fg = td.get("fusion_gain") or {}
        if fg:
            lines.append(f"### Fusion Pretraining Gain (`{track_name}`, `F_gain = BA(Fusion+PT) − BA(Fusion+Random_3seed)`)")
            lines.append("")
            lines.append("> `ΔCE_vs_rnd = CE(Fusion+Random_3seed) − CE(Fusion+PT)` (positive = lower cross-entropy / better calibration). Paired over 9 BNCI subjects (`2^9=512` exact sign-flip `p`).")
            lines.append("")
            for task in ("4cls", "2cls"):
                if task not in fg:
                    continue
                lines.append(f"#### `{task}` Fusion `F_gain`")
                lines.append("")
                lines.append("| Split | Method | `F0/F0b/2w` | Rnd(3) | C5 (`F_gain`, `p`, `W/T/L`) | Final (`F_gain` [CI95], `p`, `W/T/L`, `ΔCE`) | EMA (`F_gain`, `p`, `W/T/L`) |")
                lines.append("|---|---|---:|---:|---|---|---|")
                sp_order = ("loso", "te", "other8_full", "fewshot_bal_4", "fewshot_bal_16", "fewshot_bal_32", "selfT_256" if task == "4cls" else "selfT_128")
                for sp in sp_order:
                    sp_d = fg[task].get(sp)
                    if not sp_d:
                        continue
                    refs = sp_d.get("refs") or {}
                    ref_s = "/".join(f"{refs[k]['ba_pct']:.1f}" if k in refs else "—" for k in FUSION_REF_KEYS)
                    for fk, row in sp_d["methods"].items():
                        ms = row["models"]
                        def _ffg(mk: str, det: bool = False) -> str:
                            e = ms.get(mk)
                            if not e:
                                return "—"
                            st = e["f_gain_pp"]
                            if det:
                                return f"{e['ba_pct']:.2f}% ({st['mean_pp']:+.2f} [{st['ci95_lo']:+.2f}, {st['ci95_hi']:+.2f}], p={st['p_exact_flip']:.4f}, {st['wtl']}, ΔCE={e['delta_ce_vs_rnd']:+.3f})"
                            return f"{e['ba_pct']:.2f}% ({st['mean_pp']:+.2f}, p={st['p_exact_flip']:.4f}, {st['wtl']})"
                        lines.append(
                            f"| `{sp}` | `{fk}` | {ref_s} | {row['random_ba_pct']:.2f}% | "
                            f"{_ffg('c5')} | {_ffg('final_student', det=True)} | {_ffg('final_ema')} |"
                        )
                lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    res = analyze_payload(payload, n_boot=args.n_boot, seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(res), encoding="utf-8")
    print(f"[done] wrote {args.out_json} and {args.out_md}")
    for tn, td in res["tracks"].items():
        print(f"  track={tn} complete={td['is_complete']} models={td['available_models']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
