#!/usr/bin/env python3
"""W5 Functional Identification & Cross-Model Matching of PatchStem Singular Directions.

Pure NumPy/SciPy/CPU analysis (zero MPS/GPU contention). Safe to run alongside an
active MPS evaluation job.

Modules:
  - W5a: Top-16 right singular vector morphology (length-128 waveform, Parseval-exact
    one-sided spectrum, left/right edge energy & asymmetry, even/odd symmetry,
    orthonormal constant/linear/quadratic Legendre basis, low-freq 0.5/1 Hz span,
    fixed temporal-difference/boundary template cosines, lag-1 autocorrelation, and
    real BNCI B0_native / B3_mi_8_30 activation energy A_k). Includes SV1/SV2 mirror
    and complementarity check.
  - W5b: Cross-checkpoint matching via |v_i^(a)^T v_j^(b)| + Hungarian assignment,
    explicit |v_{5,a}^T v_{3,b}| readout, top-3 matches, and subspace principal angles
    + projection matrix overlap for fixed and auto-detected near-degenerate clusters.
  - W5c: Continuous-recording additive 5-band (+ residual) decomposition plus
    calibration-only Schlogl EOG-regressed native (shared-scale and self-scale),
    preserving the exact 6x6 band cross-term matrix so
    sum_b A_{k,b} + sum_{b!=b'} C_{k,b,b'} == A_{k,native}.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment

from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.preprocess import resample_poly_signal
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    _bp_sos,
    _build_bnci_track_inputs,
    _load_bnci_sessions,
)
from scripts.ablation_5m.eval_patchstem_decomp import FREQ_BANDS_HZ
from scripts.v0_2_29m.eval_v0_2_milestone_suite import _select_stratified_indices
from scripts.v0_2_29m.eval_w2_adjacent_and_w4 import _load_proj_weight, _write_json_atomic

DEFAULT_OUT_PREFIX = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "w5_sv_functional_matching"

W5C_BAND_SPECS: Tuple[Tuple[str, float, float], ...] = (
    ("slow_0.5_4", 0.5, 4.0),
    ("theta_4_8", 4.0, 8.0),
    ("mu_8_13", 8.0, 13.0),
    ("beta_13_30", 13.0, 30.0),
    ("lgam_30_45", 30.0, 45.0),
)
W5C_DECOMP_KEYS: Tuple[str, ...] = tuple(b[0] for b in W5C_BAND_SPECS) + ("residual",)

DEFAULT_CLUSTERS: Tuple[Tuple[int, int], ...] = (
    (0, 2),
    (0, 3),
    (2, 5),
    (0, 5),
    (0, 8),
    (0, 16),
)

DEFAULT_MODEL_SPECS: Tuple[Tuple[str, Path, str], ...] = (
    ("v01_500M", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_000500M", "student"),
    ("v01_1B", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_001000M", "student"),
    ("safe_500M_stu", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M", "student"),
    ("safe_500M_ema", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M", "teacher_ema"),
    ("safe_1B_stu", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_001000M", "student"),
    ("safe_1B_ema", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_001000M", "teacher_ema"),
)

DEFAULT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("safe_500M_stu", "safe_1B_stu"),
    ("safe_1B_stu", "safe_1B_ema"),
    ("v01_1B", "safe_1B_stu"),
    ("v01_1B", "safe_1B_ema"),
    ("v01_500M", "safe_500M_stu"),
    ("v01_500M", "v01_1B"),
    ("safe_500M_stu", "safe_500M_ema"),
)


def _canonicalize_rows_sign(vt: np.ndarray) -> np.ndarray:
    out = np.array(vt, dtype=np.float64, copy=True)
    for i in range(out.shape[0]):
        idx = int(np.argmax(np.abs(out[i])))
        if out[i, idx] < 0.0:
            out[i] = -out[i]
    return out


def _orthonormal_basis_rows(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Gram-Schmidt orthonormalization returning shape (M, P) rows."""
    basis: List[np.ndarray] = []
    for raw in vectors:
        u = np.asarray(raw, dtype=np.float64).copy()
        for b in basis:
            u = u - float(np.dot(u, b)) * b
        nrm = float(np.linalg.norm(u))
        if nrm > 1e-12:
            basis.append(u / nrm)
    return np.stack(basis, axis=0)


def _build_polynomial_and_lowfreq_bases(patch_len: int, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    t_norm = np.linspace(-1.0, 1.0, patch_len, dtype=np.float64)
    poly_basis = _orthonormal_basis_rows([np.ones(patch_len), t_norm, t_norm ** 2])
    # Verify discrete Legendre orthonormality
    np.testing.assert_allclose(poly_basis @ poly_basis.T, np.eye(3), atol=1e-10)

    t_sec = np.arange(patch_len, dtype=np.float64) / float(fs)
    lf_vecs = [
        np.sin(2.0 * np.pi * 0.5 * t_sec),
        np.cos(2.0 * np.pi * 0.5 * t_sec),
        np.sin(2.0 * np.pi * 1.0 * t_sec),
        np.cos(2.0 * np.pi * 1.0 * t_sec),
    ]
    lf_basis = _orthonormal_basis_rows(lf_vecs)
    np.testing.assert_allclose(lf_basis @ lf_basis.T, np.eye(lf_basis.shape[0]), atol=1e-10)
    return poly_basis, lf_basis


def _build_diff_templates(patch_len: int) -> Dict[str, np.ndarray]:
    def _unit(arr: np.ndarray) -> np.ndarray:
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    n = np.arange(patch_len, dtype=np.float64)
    templates: Dict[str, np.ndarray] = {}

    ld1 = np.zeros(patch_len, dtype=np.float64)
    ld1[0], ld1[1] = 1.0, -1.0
    templates["left_diff1"] = _unit(ld1)

    rd1 = np.zeros(patch_len, dtype=np.float64)
    rd1[-2], rd1[-1] = -1.0, 1.0
    templates["right_diff1"] = _unit(rd1)

    ld2 = np.zeros(patch_len, dtype=np.float64)
    ld2[0], ld2[1], ld2[2] = 1.0, -2.0, 1.0
    templates["left_diff2"] = _unit(ld2)

    rd2 = np.zeros(patch_len, dtype=np.float64)
    rd2[-3], rd2[-2], rd2[-1] = 1.0, -2.0, 1.0
    templates["right_diff2"] = _unit(rd2)

    ep_diff = np.zeros(patch_len, dtype=np.float64)
    ep_diff[0], ep_diff[-1] = 1.0, -1.0
    templates["endpoint_diff"] = _unit(ep_diff)

    ep_sum = np.zeros(patch_len, dtype=np.float64)
    ep_sum[0], ep_sum[-1] = 1.0, 1.0
    templates["endpoint_sum"] = _unit(ep_sum)

    templates["left_exp_tau4"] = _unit(np.exp(-n / 4.0))
    templates["right_exp_tau4"] = _unit(np.exp(-(patch_len - 1.0 - n) / 4.0))

    haar = np.ones(patch_len, dtype=np.float64)
    haar[: patch_len // 2] = -1.0
    templates["haar_step"] = _unit(haar)

    nyq = np.where((n.astype(np.int64) % 2) == 0, 1.0, -1.0)
    templates["nyquist_alt"] = _unit(nyq)
    return templates


def _compute_real_activation_all_sv(
    w: np.ndarray, s: np.ndarray, vt: np.ndarray, patches: np.ndarray, valid: np.ndarray
) -> Tuple[np.ndarray, float, float]:
    x = np.asarray(patches, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if x.shape[0] == 0:
        raise ValueError("No valid tokens supplied for activation computation")
    proj_v = x @ vt.T
    act_k = (s ** 2) * np.mean(proj_v ** 2, axis=0)
    direct_e = float(np.mean(np.sum((x @ w.T) ** 2, axis=1)))
    np.testing.assert_allclose(float(act_k.sum()), direct_e, rtol=1e-6, atol=1e-8)
    tot_a = float(act_k.sum())
    return act_k, tot_a, float(abs(tot_a - direct_e))


def analyze_w5a_morphology(
    w_proj: np.ndarray,
    patches_b0: np.ndarray,
    valid_b0: np.ndarray,
    patches_b3: np.ndarray,
    valid_b3: np.ndarray,
    *,
    top_k: int = 16,
    fs: float = 256.0,
    edge_n: int = 16,
) -> Dict[str, Any]:
    """Compute W5a morphology, Parseval spectrum, symmetries, basis fit, and real activations."""
    w = np.asarray(w_proj, dtype=np.float64)
    _u, s, vt_raw = np.linalg.svd(w, full_matrices=False)
    vt = _canonicalize_rows_sign(vt_raw)
    rank, patch_len = vt.shape
    kk = min(int(top_k), rank)

    act_b0, tot_a_b0, err_b0 = _compute_real_activation_all_sv(w, s, vt, patches_b0, valid_b0)
    act_b3, tot_a_b3, err_b3 = _compute_real_activation_all_sv(w, s, vt, patches_b3, valid_b3)
    w_sq = s ** 2
    tot_w = max(float(w_sq.sum()), 1e-12)
    denom_b0 = max(tot_a_b0, 1e-12)
    denom_b3 = max(tot_a_b3, 1e-12)

    poly_basis, lf_basis = _build_polynomial_and_lowfreq_bases(patch_len, fs)
    templates = _build_diff_templates(patch_len)
    freqs = np.fft.rfftfreq(patch_len, d=1.0 / float(fs))

    vectors: List[Dict[str, Any]] = []
    for i in range(kk):
        v = vt[i]
        v_norm_sq = float(np.sum(v ** 2))
        np.testing.assert_allclose(v_norm_sq, 1.0, atol=1e-10)

        vf = np.fft.rfft(v, norm="ortho")
        pwr = np.abs(vf) ** 2
        if patch_len % 2 == 0:
            pwr[1:-1] *= 2.0
        else:
            pwr[1:] *= 2.0
        np.testing.assert_allclose(float(pwr.sum()), 1.0, rtol=1e-8, atol=1e-10)

        band_shares = {
            bname: float(pwr[(freqs >= f0) & (freqs < f1)].sum())
            for bname, f0, f1 in FREQ_BANDS_HZ
        }
        peak_freq = float(freqs[int(np.argmax(pwr))])
        centroid_hz = float(np.sum(freqs * pwr))

        e_left = float(np.sum(v[:edge_n] ** 2))
        e_right = float(np.sum(v[-edge_n:] ** 2))
        e_tot = e_left + e_right
        e_int = float(np.sum(v[edge_n:-edge_n] ** 2))
        lr_asym = float((e_left - e_right) / (e_tot + 1e-12))
        e_left4 = float(np.sum(v[:4] ** 2))
        e_right4 = float(np.sum(v[-4:] ** 2))

        v_even = 0.5 * (v + v[::-1])
        v_odd = 0.5 * (v - v[::-1])
        even_e = float(np.sum(v_even ** 2))
        odd_e = float(np.sum(v_odd ** 2))
        np.testing.assert_allclose(even_e + odd_e, 1.0, atol=1e-10)

        poly_cos = poly_basis @ v
        poly_r2 = poly_cos ** 2
        lf_r2 = float(np.sum((lf_basis @ v) ** 2))

        tmpl_cos = {tname: float(abs(np.dot(v, tv))) for tname, tv in templates.items()}
        top_tmpl = max(tmpl_cos.items(), key=lambda kv: kv[1])

        diff1_e = float(np.sum(np.diff(v, n=1) ** 2) / 4.0)
        diff2_e = float(np.sum(np.diff(v, n=2) ** 2) / 16.0)
        lag1 = float(np.dot(v[:-1], v[1:]))

        ws = float(w_sq[i] / tot_w)
        b0_s = float(act_b0[i] / denom_b0)
        b3_s = float(act_b3[i] / denom_b3)

        vectors.append(
            {
                "k": int(i + 1),
                "sigma": float(s[i]),
                "weight_share": ws,
                "waveform": [float(x) for x in v.tolist()],
                "power_spectrum_onesided": [float(x) for x in pwr.tolist()],
                "freq_band_shares": band_shares,
                "peak_freq_hz": peak_freq,
                "spectral_centroid_hz": centroid_hz,
                "left_edge_energy": e_left,
                "right_edge_energy": e_right,
                "total_edge_energy": e_tot,
                "interior_energy": e_int,
                "lr_edge_asymmetry": lr_asym,
                "left_4_energy": e_left4,
                "right_4_energy": e_right4,
                "even_energy": even_e,
                "odd_energy": odd_e,
                "poly_const_cos": float(poly_cos[0]),
                "poly_const_r2": float(poly_r2[0]),
                "poly_linear_cos": float(poly_cos[1]),
                "poly_linear_r2": float(poly_r2[1]),
                "poly_quad_cos": float(poly_cos[2]),
                "poly_quad_r2": float(poly_r2[2]),
                "poly_012_total_r2": float(np.sum(poly_r2)),
                "lowfreq_05_1Hz_span_r2": lf_r2,
                "diff_template_abs_cos": tmpl_cos,
                "top_template_name": str(top_tmpl[0]),
                "top_template_abs_cos": float(top_tmpl[1]),
                "diff1_operator_energy": diff1_e,
                "diff2_operator_energy": diff2_e,
                "lag1_autocorr": lag1,
                "b0_act_energy": float(act_b0[i]),
                "b0_act_share": b0_s,
                "b0_act_to_weight_ratio": float(b0_s / max(ws, 1e-12)),
                "b3_act_energy": float(act_b3[i]),
                "b3_act_share": b3_s,
                "b3_act_to_weight_ratio": float(b3_s / max(ws, 1e-12)),
            }
        )

    sv1_sv2_check: Optional[Dict[str, Any]] = None
    if kk >= 2:
        v1, v2 = vt[0], vt[1]
        sv1_sv2_check = {
            "sigma_1_over_sigma_2": float(s[0] / max(float(s[1]), 1e-12)),
            "mirror_abs_cos": float(abs(np.dot(v1[::-1], v2))),
            "sv1_left_edge": vectors[0]["left_edge_energy"],
            "sv1_right_edge": vectors[0]["right_edge_energy"],
            "sv1_lr_asym": vectors[0]["lr_edge_asymmetry"],
            "sv1_even": vectors[0]["even_energy"],
            "sv1_odd": vectors[0]["odd_energy"],
            "sv2_left_edge": vectors[1]["left_edge_energy"],
            "sv2_right_edge": vectors[1]["right_edge_energy"],
            "sv2_lr_asym": vectors[1]["lr_edge_asymmetry"],
            "sv2_even": vectors[1]["even_energy"],
            "sv2_odd": vectors[1]["odd_energy"],
            "sv1_plus_sv2_edge_mean": float(0.5 * (vectors[0]["total_edge_energy"] + vectors[1]["total_edge_energy"])),
            "opposing_edge_sides": bool(vectors[0]["lr_edge_asymmetry"] * vectors[1]["lr_edge_asymmetry"] < -0.25),
            "even_odd_pair": bool(
                (vectors[0]["even_energy"] > 0.7 and vectors[1]["odd_energy"] > 0.7)
                or (vectors[0]["odd_energy"] > 0.7 and vectors[1]["even_energy"] > 0.7)
            ),
        }

    return {
        "patch_len": int(patch_len),
        "fs": float(fs),
        "edge_n": int(edge_n),
        "rank": int(rank),
        "top_k": int(kk),
        "total_weight_energy": float(tot_w),
        "b0_total_act_energy": tot_a_b0,
        "b0_completeness_abs_err": err_b0,
        "b3_total_act_energy": tot_a_b3,
        "b3_completeness_abs_err": err_b3,
        "freqs_hz": [float(x) for x in freqs.tolist()],
        "sv1_sv2_pair_check": sv1_sv2_check,
        "vectors": vectors,
    }


def _detect_degenerate_clusters(sigmas: np.ndarray, degen_ratio: float) -> List[Tuple[int, int]]:
    n = int(sigmas.size)
    out: List[Tuple[int, int]] = []
    i = 0
    while i < n - 1:
        if float(sigmas[i] / max(float(sigmas[i + 1]), 1e-12)) < degen_ratio:
            j = i + 1
            while j < n - 1 and float(sigmas[j] / max(float(sigmas[j + 1]), 1e-12)) < degen_ratio:
                j += 1
            out.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return out


def _subspace_metrics(
    va_sub: np.ndarray, vb_sub: np.ndarray, vb_full: np.ndarray
) -> Dict[str, Any]:
    dim = int(va_sub.shape[0])
    # scipy.linalg.subspace_angles expects (P, k) column-orthonormal inputs
    angles_rad = np.sort(subspace_angles(va_sub.T, vb_sub.T))
    angles_deg = np.degrees(angles_rad)
    proj_overlap = float(np.sum((va_sub @ vb_sub.T) ** 2) / max(dim, 1))
    np.testing.assert_allclose(proj_overlap, float(np.mean(np.cos(angles_rad) ** 2)), atol=1e-7)
    cross_cov = float(np.sum((va_sub @ vb_full.T) ** 2) / max(dim, 1))
    return {
        "dim": dim,
        "principal_angles_deg": [float(x) for x in angles_deg.tolist()],
        "min_angle_deg": float(angles_deg[0]),
        "max_angle_deg": float(angles_deg[-1]),
        "mean_angle_deg": float(np.mean(angles_deg)),
        "mean_cos_principal": float(np.mean(np.cos(angles_rad))),
        "proj_overlap": proj_overlap,
        "cross_top_k_coverage_a_in_b": cross_cov,
    }


def compute_w5b_cross_matching(
    w_a: np.ndarray,
    w_b: np.ndarray,
    *,
    top_k: int = 16,
    clusters: Sequence[Tuple[int, int]] = DEFAULT_CLUSTERS,
    degen_ratio: float = 1.15,
) -> Dict[str, Any]:
    """Compute W5b overlap matrix, Hungarian matching, and subspace principal angles."""
    _ua, sa_all, vta_all = np.linalg.svd(np.asarray(w_a, dtype=np.float64), full_matrices=False)
    _ub, sb_all, vtb_all = np.linalg.svd(np.asarray(w_b, dtype=np.float64), full_matrices=False)
    kk = min(int(top_k), int(sa_all.size), int(sb_all.size))
    sa, sb = sa_all[:kk], sb_all[:kk]
    va, vb = _canonicalize_rows_sign(vta_all[:kk]), _canonicalize_rows_sign(vtb_all[:kk])

    overlap = np.abs(va @ vb.T)
    row_ind, col_ind = linear_sum_assignment(-overlap)
    order = np.argsort(row_ind)
    matches = [
        {
            "a_k": int(row_ind[idx] + 1),
            "b_k": int(col_ind[idx] + 1),
            "abs_cos": float(overlap[row_ind[idx], col_ind[idx]]),
            "sigma_a": float(sa[row_ind[idx]]),
            "sigma_b": float(sb[col_ind[idx]]),
        }
        for idx in order
    ]
    top5_cos = [m["abs_cos"] for m in matches[: min(5, kk)]]

    n_top = min(8, kk)
    top3_a_to_b: Dict[str, List[Dict[str, Any]]] = {}
    top3_b_to_a: Dict[str, List[Dict[str, Any]]] = {}
    for i in range(n_top):
        j_ord = np.argsort(-overlap[i])[: min(3, kk)]
        top3_a_to_b[f"SV{i+1}"] = [{"b_k": int(j + 1), "abs_cos": float(overlap[i, j])} for j in j_ord]
        i_ord = np.argsort(-overlap[:, i])[: min(3, kk)]
        top3_b_to_a[f"SV{i+1}"] = [{"a_k": int(r + 1), "abs_cos": float(overlap[r, i])} for r in i_ord]

    subspace_fixed: Dict[str, Dict[str, Any]] = {}
    for lo, hi in clusters:
        if 0 <= lo < hi <= kk:
            lbl = f"SV{lo+1}_{hi}"
            subspace_fixed[lbl] = _subspace_metrics(va[lo:hi], vb[lo:hi], vb)

    degen_a = _detect_degenerate_clusters(sa, degen_ratio)
    degen_b = _detect_degenerate_clusters(sb, degen_ratio)
    subspace_degen_a: Dict[str, Dict[str, Any]] = {}
    for lo, hi in degen_a:
        lbl = f"SV{lo+1}_{hi}"
        subspace_degen_a[lbl] = _subspace_metrics(va[lo:hi], vb[lo:hi], vb)

    return {
        "top_k": int(kk),
        "degen_ratio": float(degen_ratio),
        "singular_values_a": [float(x) for x in sa.tolist()],
        "singular_values_b": [float(x) for x in sb.tolist()],
        "overlap_matrix": [[float(v) for v in row] for row in overlap.tolist()],
        "hungarian_matches": matches,
        "mean_hungarian_cos_top5": float(np.mean(top5_cos)),
        "min_hungarian_cos_top5": float(np.min(top5_cos)),
        "mean_hungarian_cos_top_k": float(np.mean([m["abs_cos"] for m in matches])),
        "sv5_a_vs_sv3_b": float(overlap[4, 2]) if kk >= 5 else None,
        "sv3_a_vs_sv5_b": float(overlap[2, 4]) if kk >= 5 else None,
        "top3_matches_a_to_b": top3_a_to_b,
        "top3_matches_b_to_a": top3_b_to_a,
        "subspace_fixed": subspace_fixed,
        "auto_degenerate_clusters_a": [[int(lo + 1), int(hi)] for lo, hi in degen_a],
        "auto_degenerate_clusters_b": [[int(lo + 1), int(hi)] for lo, hi in degen_b],
        "subspace_auto_degenerate_a": subspace_degen_a,
    }


def build_w5c_band_and_eog_patches(
    sess_records: Sequence[Any],
    *,
    max_trials: int = 288,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build exact additive continuous-recording 5-band (+ residual) & EOG-regressed patches.

    Uses the exact same stratified 288 BNCI trial selection as ``W4`` / ``W5a``.
    NO nonlinear clipping is applied so ``sum_b x_b + x_res == x_native`` strictly.
    """
    run_meta: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]] = []
    all_subjs: List[str] = []
    all_labels: List[int] = []
    raw_idx_map: List[Tuple[int, int]] = []
    for sid, _sess, b_eog, mi_runs in sess_records:
        for fs, eeg, eog, trials, ys in mi_runs:
            off = int(round(2.0 * fs))
            ep_n = int(round(4.0 * fs))
            valid_evs: List[Tuple[int, int]] = []
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + off
                if onset < 0 or onset + ep_n > eeg.shape[1]:
                    continue
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                raw_idx_map.append((len(run_meta), len(valid_evs)))
                valid_evs.append((onset, yc))
                all_subjs.append(sid)
                all_labels.append(yc)
            run_meta.append((fs, eeg, eog, b_eog, valid_evs))

    sel = _select_stratified_indices(np.asarray(all_subjs), np.asarray(all_labels), max_n=max_trials, seed=seed)
    sel_by_run: Dict[int, List[int]] = {}
    for g_idx in sel.tolist():
        rm_idx, ev_idx = raw_idx_map[g_idx]
        sel_by_run.setdefault(rm_idx, []).append(ev_idx)

    n_ch = len(BNCI2014_001_CHANNELS)
    all_keys = ("native",) + W5C_DECOMP_KEYS + ("eog_regressed_shared_scale", "eog_regressed_self_scale")
    lists: Dict[str, List[np.ndarray]] = {k: [] for k in all_keys}
    max_add_err = 0.0

    for rm_idx, ev_indices in sorted(sel_by_run.items()):
        fs, eeg, eog, b_eog, valid_evs = run_meta[rm_idx]

        # Native continuous recording: 0.5-45 Hz SOS -> CAR -> resample 256 Hz -> zero-mean
        cont_nat = _bp_sos(eeg, fs, 0.5, 45.0)
        cont_nat = cont_nat - cont_nat.mean(axis=0, keepdims=True)
        cont_nat = resample_poly_signal(cont_nat, fs, 256.0)
        cont_nat = cont_nat - cont_nat.mean(axis=1, keepdims=True)
        scale = np.maximum(np.std(cont_nat, axis=1, keepdims=True), 1e-6).astype(np.float32)
        cont_nat_n = (cont_nat / scale).astype(np.float32)

        cont_bands: Dict[str, np.ndarray] = {}
        b_sum = np.zeros_like(cont_nat_n, dtype=np.float32)
        for bname, lo, hi in W5C_BAND_SPECS:
            xb = (_bp_sos(cont_nat, 256.0, lo, hi) / scale).astype(np.float32)
            cont_bands[bname] = xb
            b_sum = b_sum + xb
        cont_res = (cont_nat_n - b_sum).astype(np.float32)
        max_add_err = max(max_add_err, float(np.max(np.abs(cont_nat_n - (b_sum + cont_res)))))

        # Calibration-only Schlogl EOG regression identical to B6
        eog_f = _bp_sos(eog, fs, 0.5, 45.0)
        eog_fc = eog_f - eog_f.mean(axis=1, keepdims=True)
        eeg_clean = eeg - (eog_fc.T @ b_eog).T.astype(np.float32)
        cont_cln = _bp_sos(eeg_clean, fs, 0.5, 45.0)
        cont_cln = cont_cln - cont_cln.mean(axis=0, keepdims=True)
        cont_cln = resample_poly_signal(cont_cln, fs, 256.0)
        cont_cln = cont_cln - cont_cln.mean(axis=1, keepdims=True)
        cln_scale = np.maximum(np.std(cont_cln, axis=1, keepdims=True), 1e-6).astype(np.float32)
        cont_eog_shared = (cont_cln / scale).astype(np.float32)
        cont_eog_self = (cont_cln / cln_scale).astype(np.float32)

        def _slice(arr: np.ndarray, s0: int) -> np.ndarray:
            return arr[:, s0 : s0 + 1024].reshape(n_ch, 8, 128).transpose(1, 0, 2).copy()

        ratio = 256.0 / fs
        for ev_idx in ev_indices:
            onset, _yc = valid_evs[ev_idx]
            s0 = int(round(onset * ratio))
            if s0 < 0 or s0 + 1024 > cont_nat_n.shape[1]:
                continue
            lists["native"].append(_slice(cont_nat_n, s0))
            for bname, _, _ in W5C_BAND_SPECS:
                lists[bname].append(_slice(cont_bands[bname], s0))
            lists["residual"].append(_slice(cont_res, s0))
            lists["eog_regressed_shared_scale"].append(_slice(cont_eog_shared, s0))
            lists["eog_regressed_self_scale"].append(_slice(cont_eog_self, s0))

    if max_add_err >= 1e-5:
        raise RuntimeError(f"W5c additive identity violated: max_add_err={max_add_err:.3e}")

    out: Dict[str, Any] = {k: np.stack(v, axis=0).astype(np.float32) for k, v in lists.items()}
    out["valid"] = np.ones(out["native"].shape[:3], dtype=bool)
    out["max_signal_additivity_err"] = float(max_add_err)
    out["n_trials"] = int(out["native"].shape[0])
    out["decomp_keys"] = list(W5C_DECOMP_KEYS)
    return out


def compute_w5c_per_band_activation(
    w_proj: np.ndarray,
    band_data: Mapping[str, Any],
    *,
    decomp_keys: Sequence[str] = W5C_DECOMP_KEYS,
    top_k: int = 16,
) -> Dict[str, Any]:
    """Compute W5c per-band activations A_{k,b}, cross-term matrix C_{k,b,b'}, and EOG retention."""
    _u, s, vt_raw = np.linalg.svd(np.asarray(w_proj, dtype=np.float64), full_matrices=False)
    vt = _canonicalize_rows_sign(vt_raw)
    kk = min(int(top_k), int(s.size))
    vk = vt[:kk]
    s2 = s[:kk] ** 2

    valid = np.asarray(band_data["valid"], dtype=bool)
    x_nat = np.asarray(band_data["native"], dtype=np.float64)[valid]
    if x_nat.shape[0] == 0:
        raise ValueError("No valid tokens in band_data")

    p_nat = x_nat @ vk.T  # (M, kk)
    a_nat = s2 * np.mean(p_nat ** 2, axis=0)

    d_keys = list(decomp_keys)
    n_b = len(d_keys)
    # p_bands: (n_b, M, kk)
    p_bands = np.stack([np.asarray(band_data[k], dtype=np.float64)[valid] @ vk.T for k in d_keys], axis=0)
    a_bands = s2[None, :] * np.mean(p_bands ** 2, axis=1)  # (n_b, kk)

    has_eog_shared = "eog_regressed_shared_scale" in band_data
    has_eog_self = "eog_regressed_self_scale" in band_data
    a_eog_shared = (
        s2 * np.mean((np.asarray(band_data["eog_regressed_shared_scale"], dtype=np.float64)[valid] @ vk.T) ** 2, axis=0)
        if has_eog_shared
        else None
    )
    a_eog_self = (
        s2 * np.mean((np.asarray(band_data["eog_regressed_self_scale"], dtype=np.float64)[valid] @ vk.T) ** 2, axis=0)
        if has_eog_self
        else None
    )

    m_tok = float(x_nat.shape[0])
    max_rel_err = 0.0
    rows: List[Dict[str, Any]] = []
    for k_i in range(kk):
        pk = p_bands[:, :, k_i]  # (n_b, M)
        cross_mat = float(s2[k_i]) * ((pk @ pk.T) / m_tok)  # (n_b, n_b)
        total_from_cross = float(cross_mat.sum())
        nat_val = float(a_nat[k_i])
        np.testing.assert_allclose(total_from_cross, nat_val, rtol=1e-5, atol=1e-7)
        rel_err = abs(total_from_cross - nat_val) / max(abs(nat_val), 1e-12)
        max_rel_err = max(max_rel_err, float(rel_err))

        denom = max(nat_val, 1e-12)
        band_act = {d_keys[b]: float(a_bands[b, k_i]) for b in range(n_b)}
        band_share = {d_keys[b]: float(a_bands[b, k_i] / denom) for b in range(n_b)}
        diag_sum = float(np.sum(np.diag(cross_mat)) / denom)
        cross_share = float(1.0 - diag_sum)

        best_pair: Optional[Dict[str, Any]] = None
        best_abs = -1.0
        for bi in range(n_b):
            for bj in range(bi + 1, n_b):
                val = float((2.0 * cross_mat[bi, bj]) / denom)
                if abs(val) > best_abs:
                    best_abs = abs(val)
                    best_pair = {"pair": f"{d_keys[bi]} x {d_keys[bj]}", "share": val}

        rows.append(
            {
                "k": int(k_i + 1),
                "sigma": float(s[k_i]),
                "native_act_energy": nat_val,
                "band_act_energy": band_act,
                "band_share": band_share,
                "diag_sum_share": diag_sum,
                "cross_term_share": cross_share,
                "cross_matrix_normalized": [[float(x / denom) for x in row] for row in cross_mat.tolist()],
                "top_cross_pair": best_pair,
                "eog_shared_act_energy": None if a_eog_shared is None else float(a_eog_shared[k_i]),
                "eog_shared_retention": None if a_eog_shared is None else float(a_eog_shared[k_i] / denom),
                "eog_self_act_energy": None if a_eog_self is None else float(a_eog_self[k_i]),
                "eog_self_ratio": None if a_eog_self is None else float(a_eog_self[k_i] / denom),
                "identity_rel_err": float(rel_err),
            }
        )

    return {
        "top_k": int(kk),
        "n_valid_tokens": int(x_nat.shape[0]),
        "decomp_keys": d_keys,
        "max_identity_rel_err": float(max_rel_err),
        "vectors": rows,
    }


def _parse_extra_models(raw: str) -> List[Tuple[str, Path, str]]:
    out: List[Tuple[str, Path, str]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, rhs = item.split("=", 1)
        bdir_s, comp = rhs.rsplit(":", 1)
        out.append((name.strip(), Path(bdir_s.strip()), comp.strip()))
    return out


def _parse_extra_pairs(raw: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        a, b = item.split("->", 1)
        out.append((a.strip(), b.strip()))
    return out


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# `W5` Singular-Direction Functional Identification & Cross-Model Matching",
        "",
        "> Pure NumPy/SciPy/CPU analysis on `stem.proj.weight` (`448 x 128`) and 288 stratified `BNCI2014_001` trials.",
        "> `overlap_status = unresolved`, `benchmark_role = development`.",
        "",
        "## 1. `W5a` Top-8 Right Singular Vectors Morphology",
        "",
    ]

    for mname in ("safe_1B_stu", "safe_1B_ema", "safe_500M_stu", "v01_1B", "v01_500M"):
        if mname not in payload["w5a"]:
            continue
        rec = payload["w5a"][mname]
        lines += [
            f"### `{mname}`",
            "",
            "| SV | `σ` | `W%` | `B0 Act%` | `B3 Act%` | `L-edge%` | `R-edge%` | `LR asym` | `Even%` | `Odd%` | `Const R²` | `Lin R²` | `Quad R²` | `Peak Hz` | `Diff1-E` | `Lag1` | Top Template (`|cos|`) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for v in rec["vectors"][:8]:
            lines.append(
                f"| SV{v['k']} | {v['sigma']:.3f} | {v['weight_share']*100:.2f}% | "
                f"{v['b0_act_share']*100:.2f}% | {v['b3_act_share']*100:.2f}% | "
                f"{v['left_edge_energy']*100:.1f}% | {v['right_edge_energy']*100:.1f}% | "
                f"{v['lr_edge_asymmetry']:+.2f} | {v['even_energy']*100:.1f}% | {v['odd_energy']*100:.1f}% | "
                f"{v['poly_const_r2']:.2f} | {v['poly_linear_r2']:.2f} | {v['poly_quad_r2']:.2f} | "
                f"{v['peak_freq_hz']:.0f} | {v['diff1_operator_energy']:.2f} | {v['lag1_autocorr']:+.2f} | "
                f"`{v['top_template_name']}` ({v['top_template_abs_cos']:.2f}) |"
            )
        pchk = rec["sv1_sv2_pair_check"]
        if pchk:
            lines += [
                "",
                f"- **SV1/SV2 Pair Check**: `σ1/σ2={pchk['sigma_1_over_sigma_2']:.3f}`, "
                f"`|v1_rev·v2|={pchk['mirror_abs_cos']:.3f}`, "
                f"`SV1 L/R={pchk['sv1_left_edge']*100:.1f}%/{pchk['sv1_right_edge']*100:.1f}% (asym {pchk['sv1_lr_asym']:+.2f})`, "
                f"`SV2 L/R={pchk['sv2_left_edge']*100:.1f}%/{pchk['sv2_right_edge']*100:.1f}% (asym {pchk['sv2_lr_asym']:+.2f})`, "
                f"`opposing_edge_sides={pchk['opposing_edge_sides']}`, `even_odd_pair={pchk['even_odd_pair']}`.",
                "",
            ]

    lines += [
        "## 2. `W5b` Cross-Checkpoint Matching & Subspace Angles",
        "",
    ]
    if "v01_1B->safe_1B_stu" in payload["w5b"]:
        v01s = payload["w5b"]["v01_1B->safe_1B_stu"]
        lines += [
            f"> **Explicit Key Query (`v01_1B -> safe_1B_stu`)**: "
            f"`|v_{{5,v0.1}}^T v_{{3,Safe}}| = {v01s['sv5_a_vs_sv3_b']:.4f}`, "
            f"`|v_{{3,v0.1}}^T v_{{5,Safe}}| = {v01s['sv3_a_vs_sv5_b']:.4f}`.",
            "",
        ]

    lines += [
        "### Subspace Principal Angles & Projection Overlap",
        "",
        "| Pair | `mean Hun5` | `mean Hun16` | `|v5_a·v3_b|` | `SV1-2` ovlp (max°) | `SV3-5` ovlp (max°) | `SV1-5` ovlp (max°) | `SV1-16` ovlp (max°) | Auto-Degen (A) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pname, m in payload["w5b"].items():
        sf = m["subspace_fixed"]
        def _fmt_sub(key: str) -> str:
            if key not in sf:
                return "—"
            return f"{sf[key]['proj_overlap']:.3f} ({sf[key]['max_angle_deg']:.1f}°)"
        dg = ", ".join(f"SV{a}-{b}" for a, b in m["auto_degenerate_clusters_a"]) or "none"
        sv53 = "—" if m["sv5_a_vs_sv3_b"] is None else f"{m['sv5_a_vs_sv3_b']:.3f}"
        lines.append(
            f"| `{pname}` | {m['mean_hungarian_cos_top5']:.3f} | {m['mean_hungarian_cos_top_k']:.3f} | "
            f"{sv53} | {_fmt_sub('SV1_2')} | {_fmt_sub('SV3_5')} | {_fmt_sub('SV1_5')} | {_fmt_sub('SV1_16')} | `{dg}` |"
        )

    for pname in ("safe_500M_stu->safe_1B_stu", "safe_1B_stu->safe_1B_ema", "v01_1B->safe_1B_stu"):
        if pname not in payload["w5b"]:
            continue
        m = payload["w5b"][pname]
        lines += [
            "",
            f"### Hungarian Top-8 (`{pname}`)",
            "",
            "| `a_k` | `b_k` | `|cos|` | `σ_a` | `σ_b` | Top-3 in B |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for row in m["hungarian_matches"][:8]:
            t3 = ", ".join(f"SV{x['b_k']} ({x['abs_cos']:.3f})" for x in m["top3_matches_a_to_b"][f"SV{row['a_k']}"])
            lines.append(
                f"| SV{row['a_k']} | SV{row['b_k']} | {row['abs_cos']:.3f} | {row['sigma_a']:.3f} | {row['sigma_b']:.3f} | {t3} |"
            )

    lines += [
        "",
        "## 3. `W5c` Per-Band Real Activation Shares & EOG Retention (Top-8 SVs)",
        "",
        "> Shares are `A_{k,b} / A_{k,native}` using shared per-recording scale (no clipping); `Cross% = 1 - sum_b(diag share)`.",
        "",
    ]
    for mname in ("safe_1B_stu", "safe_1B_ema", "safe_500M_stu", "v01_1B"):
        if mname not in payload["w5c"]:
            continue
        rec = payload["w5c"][mname]
        lines += [
            f"### `{mname}` (max identity rel err `{rec['max_identity_rel_err']:.2e}`)",
            "",
            "| SV | `0.5-4%` | `4-8%` | `8-13%` | `13-30%` | `30-45%` | `Res%` | `Cross%` | Top Cross Pair | `EOG-sh ret%` | `EOG-self` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for v in rec["vectors"][:8]:
            bs = v["band_share"]
            tcp = v["top_cross_pair"]
            tcp_s = "—" if tcp is None else f"`{tcp['pair']}` ({tcp['share']*100:+.1f}%)"
            es_r = "—" if v["eog_shared_retention"] is None else f"{v['eog_shared_retention']*100:.1f}%"
            es_s = "—" if v["eog_self_ratio"] is None else f"{v['eog_self_ratio']:.3f}x"
            lines.append(
                f"| SV{v['k']} | {bs['slow_0.5_4']*100:.1f}% | {bs['theta_4_8']*100:.1f}% | "
                f"{bs['mu_8_13']*100:.1f}% | {bs['beta_13_30']*100:.1f}% | {bs['lgam_30_45']*100:.1f}% | "
                f"{bs['residual']*100:.1f}% | {v['cross_term_share']*100:+.1f}% | {tcp_s} | {es_r} | {es_s} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-trials", type=int, default=288)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra-models", type=str, default="", help="Comma-separated name=bundle_dir:component")
    parser.add_argument("--extra-pairs", type=str, default="", help="Comma-separated model_a->model_b")
    args = parser.parse_args()

    model_specs = list(DEFAULT_MODEL_SPECS) + _parse_extra_models(args.extra_models)
    pairs = list(DEFAULT_PAIRS) + _parse_extra_pairs(args.extra_pairs)

    weights: Dict[str, np.ndarray] = {}
    for mname, bdir, comp in model_specs:
        w = _load_proj_weight(bdir, comp)
        if w.shape != (448, 128):
            raise RuntimeError(f"Unexpected stem.proj.weight shape for {mname}: {w.shape}")
        weights[mname] = w
        print(f"[load] {mname:15s}: shape={w.shape} norm={np.linalg.norm(w):.4f}", flush=True)

    print("[cache] loading BNCI2014_001 sessions for W5a/W5c...", flush=True)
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

    print("[cache] building W5c additive 5-band + EOG-regressed patches...", flush=True)
    band_data = build_w5c_band_and_eog_patches(sess_records, max_trials=args.max_trials, seed=args.seed)
    print(
        f"[cache] W5c ready: n_trials={band_data['n_trials']} max_add_err={band_data['max_signal_additivity_err']:.2e}",
        flush=True,
    )

    w5a_out: Dict[str, Any] = {}
    w5c_out: Dict[str, Any] = {}
    for mname, w in weights.items():
        w5a_out[mname] = analyze_w5a_morphology(
            w,
            track_data["B0_native"][0],
            track_data["B0_native"][1],
            track_data["B3_mi_8_30"][0],
            track_data["B3_mi_8_30"][1],
            top_k=args.top_k,
            fs=256.0,
            edge_n=16,
        )
        w5c_out[mname] = compute_w5c_per_band_activation(w, band_data, top_k=args.top_k)
        print(
            f"[done] {mname:15s}: W5a/W5c complete (max_id_err={w5c_out[mname]['max_identity_rel_err']:.2e})",
            flush=True,
        )

    w5b_out: Dict[str, Any] = {}
    for a_name, b_name in pairs:
        if a_name not in weights or b_name not in weights:
            raise KeyError(f"Pair {a_name}->{b_name} references unknown model")
        w5b_out[f"{a_name}->{b_name}"] = compute_w5b_cross_matching(
            weights[a_name], weights[b_name], top_k=args.top_k
        )

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-29m-v0-2-w5-sv-functional-matching/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "overlap_status": "unresolved",
        "benchmark_role": "development",
        "top_k": int(args.top_k),
        "max_trials": int(args.max_trials),
        "seed": int(args.seed),
        "models": [
            {"name": n, "bundle_dir": str(d), "component": c}
            for n, d, c in model_specs
        ],
        "w5c_max_signal_additivity_err": float(band_data["max_signal_additivity_err"]),
        "w5a": w5a_out,
        "w5b": w5b_out,
        "w5c": w5c_out,
    }
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    _write_json_atomic(out_json, payload)
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
