#!/usr/bin/env python3
"""S0-S8 SVD Functional Subspace Causal Intervention Suite (ready for sequential MPS queue).

Applies targeted post-hoc interventions directly to ``stem.proj.weight`` (all other parameters
frozen, bit-exact restoration in ``finally``):
    W' = W - sum_{k in S} (1 - gamma_k) sigma_k u_k v_k^T

Conditions (priority order S0 -> S7 -> S1 -> S2 -> S3 -> S4 -> S5 -> S6 -> S8;
ALL S1-S8 tagged ``posthoc_counterfactual_intervention=True``):
  S0_orig                     Unmodified weight (reference)
  S7_rm_ideal_endpoints       Zero exact boundary columns t=0 and t=127
  S1_rm_sv12                  Remove SV1/SV2 (gamma=0)
  S2_atten50_sv12             Attenuate SV1/SV2 singular values by 50% (gamma=0.5)
  S3_rm_slow                  Remove matched slow/DC SV (argmax const R^2 in SV1..SV10)
  S4_rm_edge2                 Remove top-2 edge-energy SVs in SV3..SV10 (with explicit
                              strong-edge test, v0.1 second-pair overlap, and removed
                              weight/activation energy diagnostics; label becomes
                              "residual_most_edge_like_two_svs" when no strong pair exists)
  S5_cap_top5                 Cap singular values s[0..4] down to min(s[k], s[5])
  S6_rand_energy_matched      Haar-random orthogonal prefix removing exact energy s[0]^2 + s[1]^2
  S6_rand_energy_matched_s3   Haar-random prefix matching S3 removed weight energy
  S6_rand_energy_matched_s4   Haar-random prefix matching S4 removed weight energy
                              (S6 supports multiple seeds via ``--s6-seeds`` and reports
                              random prefix effective removed dimensions explicitly)
  S8_eq_gamma0                Polar equalized spectrum (U @ Vt rescaled to ||W||_F)

Every intervention supports BOTH:
  - ``raw``          Keep exact modified weight scale
  - ``rms_matched``  Rescale W' using independent UNLABELED BNCI calibration runs (trials.size==0)
                     so Linear-branch output RMS matches S0 without touching labeled MI trials.

NOTE: Do NOT run on MPS concurrently with another MPS evaluation job on an 8 GB Mac.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.io import loadmat

from neobert.eeg.eval_suite.datasets import load_chb_mit, load_sleep_edf
from neobert.eeg.eval_suite.schema import BlockedDatasetResult, subject_grouped_kfold_splits, subject_loso_splits
from neobert.eeg.preprocess import preprocess_native_recording, slice_native_epoch
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse
from scripts.ablation_5m.eval_bnci2014_001_matrix import BNCI_DIR
from scripts.ablation_5m.eval_fixed_jepa import _build_components
from scripts.v0_2_29m.eval_edge_mechanism_e0_e5 import _eval_jepa_smooth_l1
from scripts.v0_2_29m.eval_v0_2_milestone_suite import (
    _build_shared_caches,
    _extract_sleep_or_seizure,
    _free_model,
    _probe_linear_oof_ncg,
    _resolve_device,
    _select_stratified_indices,
    run_bnci_eval,
    run_eegmmidb_eval,
)
from scripts.run_alignment_v2_29m import _precompute_windows

DEFAULT_OUT_PREFIX = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "s0_s8_svd_intervention"

ALL_INTERVENTIONS: Tuple[str, ...] = (
    "S0_orig",
    "S7_rm_ideal_endpoints",
    "S1_rm_sv12",
    "S2_atten50_sv12",
    "S3_rm_slow",
    "S4_rm_edge2",
    "S5_cap_top5",
    "S6_rand_energy_matched",
    "S6_rand_energy_matched_s3",
    "S6_rand_energy_matched_s4",
    "S8_eq_gamma0",
)
S6_SPECS: Tuple[str, ...] = (
    "S6_rand_energy_matched",
    "S6_rand_energy_matched_s3",
    "S6_rand_energy_matched_s4",
)
# Pre-registered criterion for a "strong" secondary edge pair.
STRONG_EDGE_SHARE_THRESHOLD: float = 0.75

DEFAULT_MODELS = (
    "v01_1B=checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_001000M,"
    "safe_1B_stu=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_001000M"
)

DEFAULT_TASKS = "jepa,bnci_b3,bnci_b0,bnci_b6,eegmmidb_p2,eegmmidb_p3"


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _canonicalize_vt(vt: np.ndarray) -> np.ndarray:
    out = np.array(vt, dtype=np.float64, copy=True)
    for i in range(out.shape[0]):
        idx = int(np.argmax(np.abs(out[i])))
        if out[i, idx] < 0.0:
            out[i] = -out[i]
    return out


# ---------------------------------------------------------------------------
# Exported pure testable intervention primitives
# ---------------------------------------------------------------------------
def identify_slow_sv_index(w_proj: np.ndarray, *, search_top_k: int = 10) -> Dict[str, Any]:
    """Deterministically pick the slow/DC singular direction via argmax const R^2."""
    w = np.asarray(w_proj, dtype=np.float64)
    _u, s, vt_raw = np.linalg.svd(w, full_matrices=False)
    vt = _canonicalize_vt(vt_raw)
    p = int(vt.shape[1])
    k_lim = min(int(search_top_k), int(s.size))
    c_vec = np.ones(p, dtype=np.float64) / np.sqrt(float(p))

    best_k = 0
    best_r2 = -1.0
    best_dc = 0.0
    for k in range(k_lim):
        v = vt[k]
        r2 = float(np.dot(v, c_vec) ** 2)
        vf = np.fft.rfft(v, norm="ortho")
        dc = float(np.abs(vf[0]) ** 2)
        if r2 > best_r2:
            best_r2 = r2
            best_k = k
            best_dc = dc
    return {
        "k_0idx": int(best_k),
        "k_1idx": int(best_k + 1),
        "sigma": float(s[best_k]),
        "poly_const_r2": float(best_r2),
        "dc_0Hz": float(best_dc),
    }


def identify_secondary_edge_sv_indices(
    w_proj: np.ndarray, *, start_k: int = 2, end_k: int = 10, edge_n: int = 16, count: int = 2
) -> Dict[str, Any]:
    """Deterministically pick top-`count` secondary edge SVs in SV3..SV10 by edge energy.

    Also reports the full candidate ranking, per-direction edge shares, and whether the
    selected pair meets the pre-registered strong-edge criterion.  When it does not, the
    selection is explicitly labelled as the most edge-like *residual* directions, not a
    function-matched second edge pair.
    """
    w = np.asarray(w_proj, dtype=np.float64)
    _u, s, vt_raw = np.linalg.svd(w, full_matrices=False)
    vt = _canonicalize_vt(vt_raw)
    hi = min(int(end_k), int(s.size))
    lo = min(int(start_k), hi)
    scored: List[Tuple[float, int]] = []
    for k in range(lo, hi):
        v = vt[k]
        e_edge = float(np.sum(v[:edge_n] ** 2) + np.sum(v[-edge_n:] ** 2))
        scored.append((e_edge, k))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = sorted(scored[: min(int(count), len(scored))], key=lambda x: x[1])
    selected_edge_shares = [float(e) for e, _ in chosen]
    candidate_scores = [
        {
            "k_0idx": int(k),
            "k_1idx": int(k + 1),
            "edge_energy_share": float(e),
            "sigma": float(s[k]),
            "weight_energy_share": float(s[k] ** 2 / max(float(np.sum(s ** 2)), 1e-24)),
        }
        for e, k in scored
    ]
    strong_dirs = [bool(e >= STRONG_EDGE_SHARE_THRESHOLD) for e in selected_edge_shares]
    is_strong_pair = bool(len(chosen) == int(count) and all(strong_dirs))
    return {
        "indices_0idx": [int(k) for _, k in chosen],
        "indices_1idx": [int(k + 1) for _, k in chosen],
        "edge_energies": [float(e) for e, _ in chosen],
        "edge_energy_shares": selected_edge_shares,
        "sigmas": [float(s[k]) for _, k in chosen],
        "candidate_edge_scores": candidate_scores,
        "strong_edge_threshold": float(STRONG_EDGE_SHARE_THRESHOLD),
        "per_direction_strong_edge": strong_dirs,
        "is_strong_secondary_edge_pair": is_strong_pair,
        "selector_label": (
            "strong_secondary_edge_pair" if is_strong_pair else "residual_most_edge_like_two_svs"
        ),
    }


def _subspace_overlap(
    vt_current: np.ndarray,
    indices_current: Sequence[int],
    vt_ref: np.ndarray,
    indices_ref: Sequence[int],
) -> Dict[str, Any]:
    """Principal-angle overlap between two selected right-singular-vector subspaces."""
    a = np.asarray(vt_current, dtype=np.float64)[list(indices_current)]
    b = np.asarray(vt_ref, dtype=np.float64)[list(indices_ref)]
    k = min(a.shape[0], b.shape[0])
    if k == 0:
        return {"n_overlap_dims": 0}
    a = a[:k]
    b = b[:k]
    m = a @ b.T
    sv = np.linalg.svd(m, compute_uv=False)
    cos2 = np.clip(sv ** 2, 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(np.clip(sv, -1.0, 1.0)))
    return {
        "n_overlap_dims": int(k),
        "cos2_per_principal_axis": [float(x) for x in cos2.tolist()],
        "principal_angles_deg": [float(x) for x in angles_deg.tolist()],
        "mean_cos2": float(np.mean(cos2)),
        "max_principal_angle_deg": float(np.max(angles_deg)),
    }


def _linear_output_rms(w: np.ndarray, x_cal: np.ndarray) -> float:
    y = x_cal @ w.T
    return float(np.sqrt(np.mean(np.sum(y * y, axis=1))))


def build_intervened_weight(
    w_proj: np.ndarray,
    spec: str,
    *,
    cal_patches: Optional[np.ndarray] = None,
    cal_valid: Optional[np.ndarray] = None,
    scale_mode: str = "raw",
    rand_seed: int = 42,
    slow_override: Optional[Sequence[int]] = None,
    edge2_override: Optional[Sequence[int]] = None,
    edge2_reference_vt: Optional[np.ndarray] = None,
    edge2_reference_indices_0idx: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Construct intervened ``stem.proj.weight`` and provenance metadata."""
    if spec not in ALL_INTERVENTIONS:
        raise ValueError(f"Unknown intervention spec {spec!r}; expected one of {ALL_INTERVENTIONS}")
    if scale_mode not in ("raw", "rms_matched"):
        raise ValueError(f"Unknown scale_mode {scale_mode!r}; expected 'raw' or 'rms_matched'")

    w = np.asarray(w_proj, dtype=np.float64)
    p = int(w.shape[1])
    frob_sq_orig = float(np.sum(w * w))
    frob_orig = float(np.sqrt(max(frob_sq_orig, 1e-24)))
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    rank = int(s.size)

    meta: Dict[str, Any] = {
        "spec": spec,
        "scale_mode": scale_mode,
        "posthoc_counterfactual_intervention": spec != "S0_orig",
        "frob_orig": frob_orig,
    }

    if spec == "S0_orig":
        w_new = w.copy()
    elif spec == "S1_rm_sv12":
        s_new = s.copy()
        s_new[: min(2, rank)] = 0.0
        w_new = (u * s_new[None, :]) @ vt
        meta["removed_indices_1idx"] = [1, 2][: min(2, rank)]
        meta["gamma"] = 0.0
    elif spec == "S2_atten50_sv12":
        s_new = s.copy()
        s_new[: min(2, rank)] *= 0.5
        w_new = (u * s_new[None, :]) @ vt
        meta["attenuated_indices_1idx"] = [1, 2][: min(2, rank)]
        meta["gamma"] = 0.5
    elif spec == "S3_rm_slow":
        if slow_override is not None:
            idxs = [int(i) for i in slow_override]
            meta["slow_selector"] = "override"
        else:
            sel = identify_slow_sv_index(w)
            idxs = [sel["k_0idx"]]
            meta["slow_selector"] = sel
        s_new = s.copy()
        for idx in idxs:
            s_new[idx] = 0.0
        w_new = (u * s_new[None, :]) @ vt
        meta["removed_indices_1idx"] = [i + 1 for i in idxs]
    elif spec == "S4_rm_edge2":
        sel = identify_secondary_edge_sv_indices(w)
        if edge2_override is not None:
            idxs = [int(i) for i in edge2_override]
            edge_shares = [
                float(np.sum(vt[i][:16] ** 2) + np.sum(vt[i][-16:] ** 2)) for i in idxs
            ]
            strong_dirs = [bool(e >= STRONG_EDGE_SHARE_THRESHOLD) for e in edge_shares]
            meta["edge2_selector"] = {
                **sel,
                "indices_0idx": idxs,
                "indices_1idx": [i + 1 for i in idxs],
                "edge_energies": edge_shares,
                "edge_energy_shares": edge_shares,
                "sigmas": [float(s[i]) for i in idxs],
                "per_direction_strong_edge": strong_dirs,
                "is_strong_secondary_edge_pair": bool(
                    len(idxs) == 2 and all(strong_dirs)
                ),
                "selector_label": (
                    "strong_secondary_edge_pair"
                    if (len(idxs) == 2 and all(strong_dirs))
                    else "residual_most_edge_like_two_svs"
                ),
                "override": True,
            }
        else:
            idxs = list(sel["indices_0idx"])
            edge_shares = list(sel["edge_energy_shares"])
            strong_dirs = list(sel["per_direction_strong_edge"])
            meta["edge2_selector"] = sel
        s_new = s.copy()
        for idx in idxs:
            s_new[idx] = 0.0
        w_new = (u * s_new[None, :]) @ vt
        meta["removed_indices_1idx"] = [i + 1 for i in idxs]
        meta["selected_indices_0idx"] = [int(i) for i in idxs]
        meta["selected_indices_1idx"] = [int(i + 1) for i in idxs]
        meta["selected_edge_energy_shares"] = [float(x) for x in edge_shares]
        meta["strong_edge_threshold"] = float(STRONG_EDGE_SHARE_THRESHOLD)
        meta["per_direction_strong_edge"] = [bool(x) for x in strong_dirs]
        is_strong_pair = bool(len(idxs) == 2 and all(strong_dirs))
        meta["is_strong_secondary_edge_pair"] = is_strong_pair
        meta["selector_label"] = (
            "strong_secondary_edge_pair" if is_strong_pair else "residual_most_edge_like_two_svs"
        )
        if edge2_reference_vt is not None and edge2_reference_indices_0idx is not None:
            meta["overlap_with_v01_second_pair"] = _subspace_overlap(
                vt, idxs, edge2_reference_vt, edge2_reference_indices_0idx
            )
            meta["overlap_reference_indices_1idx"] = [
                int(i + 1) for i in edge2_reference_indices_0idx
            ]
    elif spec == "S5_cap_top5":
        if rank < 6:
            raise ValueError(f"S5_cap_top5 requires rank >= 6, got {rank}")
        cap = float(s[5])
        s_new = s.copy()
        gammas = []
        for k in range(5):
            g_k = min(1.0, cap / max(float(s[k]), 1e-12))
            s_new[k] = float(s[k]) * g_k
            gammas.append(g_k)
        w_new = (u * s_new[None, :]) @ vt
        meta["cap_sigma_6"] = cap
        meta["gammas_top5"] = gammas
    elif spec in S6_SPECS:
        if spec == "S6_rand_energy_matched":
            target_delta = float(np.sum(s[: min(2, rank)] ** 2))
            energy_target_ref = "S1_SV1_SV2"
        elif spec == "S6_rand_energy_matched_s3":
            if slow_override is not None:
                slow_idxs = [int(i) for i in slow_override]
                sel_slow: Any = "override"
            else:
                sel_slow = identify_slow_sv_index(w)
                slow_idxs = [int(sel_slow["k_0idx"])]
            target_delta = float(np.sum(s[slow_idxs] ** 2))
            energy_target_ref = "S3_rm_slow"
            meta["energy_target_selector"] = sel_slow
            meta["energy_target_indices_1idx"] = [i + 1 for i in slow_idxs]
        else:  # S6_rand_energy_matched_s4
            if edge2_override is not None:
                e2_idxs = [int(i) for i in edge2_override]
                sel_e2: Any = "override"
            else:
                sel_e2 = identify_secondary_edge_sv_indices(w)
                e2_idxs = list(sel_e2["indices_0idx"])
            target_delta = float(np.sum(s[e2_idxs] ** 2))
            energy_target_ref = "S4_rm_edge2"
            meta["energy_target_selector"] = sel_e2
            meta["energy_target_indices_1idx"] = [i + 1 for i in e2_idxs]
        rng = np.random.default_rng(int(rand_seed))
        q_mat, _r = np.linalg.qr(rng.normal(size=(p, p)))  # columns orthonormal (P, P)
        w_new = w.copy()
        removed = 0.0
        prefix_dim = 0
        full_prefix_cols = 0
        partial_last_col = False
        last_beta = 0.0
        for j in range(p):
            qj = q_mat[:, j]
            wqj = w @ qj
            ej = float(np.dot(wqj, wqj))
            if ej <= 1e-24:
                continue
            rem = target_delta - removed
            if rem <= 0.0:
                break
            prefix_dim += 1
            if ej < rem:
                w_new = w_new - np.outer(wqj, qj)
                removed += ej
                full_prefix_cols += 1
                last_beta = 1.0
            else:
                # Solve (2*beta - beta^2) * ej = rem  <=>  (1 - beta)^2 = 1 - rem/ej
                ratio = min(1.0, max(0.0, rem / ej))
                beta = 1.0 - float(np.sqrt(max(0.0, 1.0 - ratio)))
                w_new = w_new - beta * np.outer(wqj, qj)
                removed += (2.0 * beta - beta * beta) * ej
                partial_last_col = True
                last_beta = beta
                break
        actual_delta = frob_sq_orig - float(np.sum(w_new * w_new))
        np.testing.assert_allclose(actual_delta, target_delta, rtol=1e-6, atol=1e-8)
        meta["rand_seed"] = int(rand_seed)
        meta["energy_target_ref"] = energy_target_ref
        meta["target_delta_energy"] = target_delta
        meta["actual_delta_energy"] = actual_delta
        meta["random_prefix_dim"] = int(prefix_dim)
        meta["full_prefix_columns_removed"] = int(full_prefix_cols)
        meta["partial_last_column"] = bool(partial_last_col)
        meta["last_col_beta"] = float(last_beta)
        meta["effective_removed_dimensions"] = int(
            full_prefix_cols + (1 if partial_last_col else 0)
        )
    elif spec == "S7_rm_ideal_endpoints":
        w_new = w.copy()
        w_new[:, 0] = 0.0
        w_new[:, -1] = 0.0
        meta["zeroed_columns"] = [0, p - 1]
    elif spec == "S8_eq_gamma0":
        w_pol = u @ vt
        pol_f = max(float(np.linalg.norm(w_pol, "fro")), 1e-12)
        w_new = w_pol * (frob_orig / pol_f)
        meta["polar_equalized"] = True
    else:
        raise AssertionError(f"Unhandled spec {spec}")

    frob_sq_raw = float(np.sum(w_new * w_new))
    meta["removed_frob_sq_raw"] = float(frob_sq_orig - frob_sq_raw)
    meta["removed_frob_share_raw"] = float((frob_sq_orig - frob_sq_raw) / max(frob_sq_orig, 1e-24))
    meta["removed_weight_energy_raw"] = float(frob_sq_orig - frob_sq_raw)

    x_cal: Optional[np.ndarray] = None
    if cal_patches is not None:
        cp = np.asarray(cal_patches, dtype=np.float64)
        x_cal = cp[np.asarray(cal_valid, dtype=bool)] if cal_valid is not None else cp.reshape(-1, p)
        if x_cal.shape[0] == 0:
            raise ValueError("No valid calibration patches supplied")
        e_orig = float(np.mean(np.sum((x_cal @ w.T) ** 2, axis=1)))
        e_raw = float(np.mean(np.sum((x_cal @ w_new.T) ** 2, axis=1)))
        meta["activation_energy_orig_cal"] = e_orig
        meta["activation_energy_after_raw_cal"] = e_raw
        meta["removed_activation_energy_raw_cal"] = float(e_orig - e_raw)
        meta["removed_activation_energy_share_raw_cal"] = float(
            (e_orig - e_raw) / max(e_orig, 1e-24)
        )

    if scale_mode == "rms_matched":
        if cal_patches is None or x_cal is None:
            raise ValueError("cal_patches is required when scale_mode='rms_matched'")
        rms_orig = _linear_output_rms(w, x_cal)
        rms_cur = _linear_output_rms(w_new, x_cal)
        if rms_cur <= 1e-12:
            raise ValueError(f"Intervened weight produces near-zero calibration RMS for spec={spec}")
        sf = float(rms_orig / rms_cur)
        w_new = w_new * sf
        rms_after = _linear_output_rms(w_new, x_cal)
        np.testing.assert_allclose(rms_after, rms_orig, rtol=1e-6, atol=1e-8)
        meta["rms_orig_cal"] = rms_orig
        meta["rms_before_match_cal"] = rms_cur
        meta["rms_after_match_cal"] = rms_after
        meta["rms_scale_factor"] = sf
        e_after = float(np.mean(np.sum((x_cal @ w_new.T) ** 2, axis=1)))
        meta["activation_energy_after_cal"] = e_after
        meta["removed_activation_energy_share_cal"] = float(
            (meta.get("activation_energy_orig_cal", e_after) - e_after)
            / max(float(meta.get("activation_energy_orig_cal", e_after)), 1e-24)
        )
    else:
        meta["rms_scale_factor"] = 1.0
        if x_cal is not None:
            meta["activation_energy_after_cal"] = meta["activation_energy_after_raw_cal"]
            meta["removed_activation_energy_share_cal"] = meta[
                "removed_activation_energy_share_raw_cal"
            ]

    meta["frob_after"] = float(np.linalg.norm(w_new, "fro"))
    meta["frob_ratio"] = float(meta["frob_after"] / max(frob_orig, 1e-12))
    return w_new, meta


@contextmanager
def apply_svd_subspace_intervention(
    model: torch.nn.Module,
    spec: str,
    *,
    cal_patches: Optional[np.ndarray] = None,
    cal_valid: Optional[np.ndarray] = None,
    scale_mode: str = "raw",
    rand_seed: int = 42,
    slow_override: Optional[Sequence[int]] = None,
    edge2_override: Optional[Sequence[int]] = None,
    edge2_reference_vt: Optional[np.ndarray] = None,
    edge2_reference_indices_0idx: Optional[Sequence[int]] = None,
) -> Iterator[Dict[str, Any]]:
    """Non-destructively intervene on ``model.stem.proj.weight`` with bit-exact restore."""
    w_param = model.stem.proj.weight
    w_saved = w_param.data.clone()
    w_np = w_saved.detach().float().cpu().numpy().astype(np.float64)
    w_new, meta = build_intervened_weight(
        w_np,
        spec,
        cal_patches=cal_patches,
        cal_valid=cal_valid,
        scale_mode=scale_mode,
        rand_seed=rand_seed,
        slow_override=slow_override,
        edge2_override=edge2_override,
        edge2_reference_vt=edge2_reference_vt,
        edge2_reference_indices_0idx=edge2_reference_indices_0idx,
    )
    if spec != "S0_orig" or scale_mode == "rms_matched":
        w_param.data.copy_(torch.from_numpy(w_new).to(device=w_saved.device, dtype=w_saved.dtype).contiguous())
    try:
        yield meta
    finally:
        w_param.data.copy_(w_saved)
        if not torch.equal(w_param.data, w_saved):
            raise RuntimeError("CRITICAL: apply_svd_subspace_intervention failed bit-exact restoration!")


# ---------------------------------------------------------------------------
# Independent unlabeled BNCI calibration patches (trials.size == 0 only!)
# ---------------------------------------------------------------------------
def build_unlabeled_bnci_calibration_patches(
    subjects: Sequence[int] = tuple(range(1, 10)),
    sessions: Sequence[str] = ("T", "E"),
    *,
    max_patches: int = 2048,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load strictly unlabeled BNCI calibration runs (trials.size==0) for RMS matching."""
    chunks: List[np.ndarray] = []
    for s in subjects:
        for sess in sessions:
            fpath = BNCI_DIR / f"A{s:02d}{sess}.mat"
            if not fpath.is_file():
                continue
            raw = loadmat(str(fpath), struct_as_record=False, squeeze_me=True)["data"]
            runs = list(raw) if isinstance(raw, np.ndarray) else [raw]
            for run in runs:
                x_full = np.asarray(run.X, dtype=np.float32)
                if x_full.ndim != 2 or x_full.shape[1] < 25:
                    continue
                trials = np.atleast_1d(np.asarray(run.trial, dtype=np.int64))
                if trials.size != 0:
                    continue
                fs = float(np.asarray(run.fs).item())
                eeg = x_full[:, :22].T
                ok = np.all(np.isfinite(eeg), axis=0)
                if not np.all(ok):
                    eeg = eeg[:, ok]
                if eeg.shape[1] < int(round(4.0 * fs)):
                    continue
                med_std = float(np.median(np.std(eeg, axis=-1)))
                if 0.0 < med_std < 1e-2:
                    eeg = eeg * 1e6
                qc = preprocess_native_recording(
                    eeg,
                    sfreq=fs,
                    reference_type="average",
                    target_sfreq=256.0,
                    bandpass=(0.5, 45.0),
                    notch_freqs=(50.0, 60.0),
                    window_seconds=15.0,
                    allow_sparse=False,
                )
                sig_total = int(qc.signal_uv.shape[1])
                dur_256 = int(round(4.0 * float(qc.sfreq)))
                n_win = sig_total // dur_256
                len_nat = int(round(4.0 * fs))
                for w_i in range(n_win):
                    st_nat = int(round(w_i * 4.0 * fs))
                    if st_nat + len_nat > eeg.shape[1]:
                        break
                    ep, cv, _ = slice_native_epoch(qc, fs, st_nat, len_nat)
                    ep_v = ep[cv]
                    if ep_v.shape[0] == 0:
                        continue
                    n_blk = ep_v.shape[1] // 128
                    if n_blk <= 0:
                        continue
                    blk = ep_v[:, : n_blk * 128].reshape(ep_v.shape[0], n_blk, 128).transpose(1, 0, 2).reshape(-1, 128)
                    chunks.append(blk.astype(np.float32))
    if not chunks:
        raise RuntimeError("No unlabeled BNCI calibration runs found for RMS matching")
    all_p = np.concatenate(chunks, axis=0)
    rng = np.random.default_rng(int(seed))
    if all_p.shape[0] > max_patches:
        idx = np.sort(rng.choice(all_p.shape[0], size=int(max_patches), replace=False))
        all_p = all_p[idx]
    valid = np.ones(all_p.shape[0], dtype=bool)
    return all_p, valid


def _parse_models(raw: str) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, bdir = item.split("=", 1)
        out.append((name.strip(), Path(bdir.strip())))
    return out


def _load_reference_edge_pair(
    bundle_dir: Path,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """Load v0.1 reference right-singular vectors and its secondary edge pair."""
    fpath = bundle_dir / "student.safetensors"
    if not fpath.is_file():
        return None, None
    from safetensors.torch import load_file

    sd = load_file(str(fpath), device="cpu")
    keys = [k for k in sd if k.endswith("stem.proj.weight")]
    if len(keys) != 1:
        return None, None
    w = sd[keys[0]].float().numpy().astype(np.float64)
    _u, s, vt_raw = np.linalg.svd(w, full_matrices=False)
    vt = _canonicalize_vt(vt_raw)
    sel = identify_secondary_edge_sv_indices(w)
    meta = {
        "bundle_dir": str(bundle_dir),
        "indices_0idx": list(sel["indices_0idx"]),
        "indices_1idx": list(sel["indices_1idx"]),
        "edge_energy_shares": list(sel["edge_energy_shares"]),
        "sigmas": list(sel["sigmas"]),
        "selector_label": sel["selector_label"],
        "is_strong_secondary_edge_pair": sel["is_strong_secondary_edge_pair"],
        "n_singular_values": int(s.size),
    }
    return vt, meta


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# `S0–S8` SVD Functional Subspace Causal Intervention",
        "",
        "> **Governance Banner**: All `S1–S8` conditions are **post-hoc counterfactual interventions** (`posthoc_counterfactual_intervention=True`). `rms_matched` uses ONLY unlabeled BNCI calibration runs (`trials.size==0`). `overlap_status = unresolved`.",
        f"> **Strong-edge criterion**: a secondary edge direction is labelled strong when its edge energy share >= {STRONG_EDGE_SHARE_THRESHOLD:.2f}; otherwise S4 is explicitly the residual most edge-like two SVs, not a function-matched second pair.",
        "",
    ]
    ref = payload.get("edge2_reference") or {}
    if ref:
        lines += [
            f"> **v0.1 reference secondary edge pair**: SV{ref.get('indices_1idx')} (edge shares {ref.get('edge_energy_shares')}).",
            "",
        ]
    for mname, mres in payload.get("models", {}).items():
        lines += [f"## Model: `{mname}`", ""]
        lines += [
            "| Spec | Scale | Seed | `frob_ratio` | `rms_sf` | `Removed W%` | `Removed act%` | `JEPA` | `B3 R0/R2/R6` (mid 2c) | `B0 R0/R2` (mid 2c) | `B6 R0/R2` (mid 2c) | `P2 vm_l / lat_m` | `P3 vm_m / vm_l` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
        ]
        for key, crec in mres.get("conditions", {}).items():
            meta = crec.get("meta", {})
            t = crec.get("tasks", {})
            j_s = "—" if "jepa" not in t else f"{t['jepa']:.5f}"
            spec_label = meta.get("spec", key)
            seed_s = "—" if "rand_seed" not in meta else str(meta.get("rand_seed"))

            def _bnci(tkey: str, rlist: Sequence[str]) -> str:
                if tkey not in t:
                    return "—"
                tr = next(iter(t[tkey]["tracks"].values()))
                m_tap = tr["taps"]["mid_pre_norm"]["2cls"]
                return "/".join(f"{m_tap[r]['loso_ba']*100:.2f}" for r in rlist)

            def _eegm(tkey: str, r1: str, r2: str) -> str:
                if tkey not in t:
                    return "—"
                ro = next(iter(t[tkey]["tracks"].values()))["readouts"]
                return f"{ro[r1]['inner_cv']['subject_macro_ba']*100:.2f} / {ro[r2]['inner_cv']['subject_macro_ba']*100:.2f}"

            rem_w = meta.get("removed_frob_share_raw")
            rem_a = meta.get("removed_activation_energy_share_raw_cal")
            lines.append(
                f"| `{spec_label}` | `{meta.get('scale_mode', '')}` | {seed_s} | "
                f"{meta.get('frob_ratio', 1.0):.3f} | {meta.get('rms_scale_factor', 1.0):.3f} | "
                f"{'—' if rem_w is None else f'{rem_w*100:.2f}'} | "
                f"{'—' if rem_a is None else f'{rem_a*100:.2f}'} | "
                f"{j_s} | {_bnci('bnci_b3', ('R0_valid_mean', 'R2_mean_std', 'R6_latent_csp_lda'))} | "
                f"{_bnci('bnci_b0', ('R0_valid_mean', 'R2_mean_std'))} | "
                f"{_bnci('bnci_b6', ('R0_valid_mean', 'R2_mean_std'))} | "
                f"{_eegm('eegmmidb_p2', 'valid_mean_last', 'lateralized_mid')} | "
                f"{_eegm('eegmmidb_p3', 'valid_mean_mid', 'valid_mean_last')} |"
            )
        lines.append("")

        s4_rows = []
        s6_rows = []
        for key, crec in mres.get("conditions", {}).items():
            meta = crec.get("meta", {})
            spec = meta.get("spec", "")
            if spec == "S4_rm_edge2":
                sel = meta.get("edge2_selector", {})
                ov = meta.get("overlap_with_v01_second_pair") or {}
                if ov:
                    ov_s = (
                        f"{ov.get('mean_cos2', float('nan')):.3f} / "
                        f"{ov.get('max_principal_angle_deg', float('nan')):.1f}°"
                    )
                else:
                    ov_s = "—"
                rem_w = meta.get("removed_frob_share_raw", float("nan"))
                rem_a = meta.get(
                    "removed_activation_energy_share_raw",
                    meta.get("removed_activation_energy_share_raw_cal", float("nan")),
                )
                s4_rows.append(
                    f"| `{key}` | `{meta.get('selector_label', sel.get('selector_label', '—'))}` | "
                    f"{meta.get('selected_indices_1idx', sel.get('indices_1idx'))} | "
                    f"{[round(x, 3) for x in meta.get('selected_edge_energy_shares', [])]} | "
                    f"{meta.get('is_strong_secondary_edge_pair')} | {ov_s} | "
                    f"{rem_w * 100:.2f}% | {rem_a * 100:.2f}% |"
                )
            elif spec in S6_SPECS:
                sel = meta.get("energy_target_selector")
                idx_s = meta.get("energy_target_indices_1idx")
                if idx_s is None and isinstance(sel, dict):
                    idx_s = sel.get("indices_1idx") or ([sel.get("k_1idx")] if "k_1idx" in sel else None)
                s6_rows.append(
                    f"| `{key}` | `{spec}` | {meta.get('rand_seed')} | {meta.get('energy_target_ref')} | "
                    f"{idx_s} | {meta.get('target_delta_energy', float('nan')):.4f} | "
                    f"{meta.get('actual_delta_energy', float('nan')):.4f} | "
                    f"{meta.get('random_prefix_dim')} | {meta.get('effective_removed_dimensions')} | "
                    f"{meta.get('last_col_beta', float('nan')):.4f} | "
                    f"{(meta.get('removed_activation_energy_share_raw_cal', float('nan')) * 100):.2f}% |"
                )
        if s4_rows:
            lines += [
                "### S4 secondary-edge pair diagnostics",
                "",
                "| Condition | Selector label | Selected SVs (1-idx) | Edge shares | Strong pair | Overlap w/ v0.1 (mean cos² / max angle) | Removed W% | Removed act% (raw) |",
                "|---|---|---|---|---|---:|---:|---:|",
                *s4_rows,
                "",
            ]
        if s6_rows:
            lines += [
                "### S6 random energy-matched controls",
                "",
                "| Condition | Spec | Seed | Matched target | Target SVs (1-idx) | Target energy | Actual energy | Prefix col dim | Effective removed dim | Last beta | Removed act% (raw) |",
                "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
                *s6_rows,
                "",
            ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=str, default=DEFAULT_MODELS)
    parser.add_argument("--interventions", type=str, default=",".join(ALL_INTERVENTIONS))
    parser.add_argument("--scale-modes", type=str, default="raw,rms_matched")
    parser.add_argument("--tasks", type=str, default=DEFAULT_TASKS)
    parser.add_argument(
        "--s6-tasks",
        type=str,
        default="",
        help="Optional narrower task panel for S6 random-control conditions only (default: same as --tasks).",
    )
    parser.add_argument(
        "--s6-seeds",
        type=str,
        default="42,43,44,45,46",
        help="Comma-separated Haar random seeds for S6 conditions (default: 5 seeds).",
    )
    parser.add_argument(
        "--edge2-reference-bundle",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "L1" / "T29_001000M",
        help="v0.1 reference bundle for the second-edge-pair subspace overlap diagnostic.",
    )
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "evaluation" / "alignment_v2" / "data")
    parser.add_argument("--max-jepa-trials", type=int, default=288)
    parser.add_argument("--cal-max-patches", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dev = _resolve_device(args.device)
    models = _parse_models(args.models)
    interventions = [x.strip() for x in args.interventions.split(",") if x.strip()]
    scale_modes = [x.strip() for x in args.scale_modes.split(",") if x.strip()]
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    s6_tasks = [x.strip() for x in args.s6_tasks.split(",") if x.strip()] if args.s6_tasks else None
    s6_seeds = [int(x.strip()) for x in args.s6_seeds.split(",") if x.strip()]
    if not s6_seeds:
        s6_seeds = [42]

    def _tasks_for(sp: str) -> List[str]:
        if sp in S6_SPECS and s6_tasks is not None:
            return list(s6_tasks)
        return list(tasks)

    union_tasks = set(tasks)
    if s6_tasks is not None and any(sp in S6_SPECS for sp in interventions):
        union_tasks.update(s6_tasks)
    union_tasks = list(union_tasks)

    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    payload: Dict[str, Any] = (
        json.loads(out_json.read_text(encoding="utf-8"))
        if (args.resume and out_json.is_file())
        else {
            "schema": "neobrainbert-29m-v0-2-s0-s8-svd-intervention/1",
            "overlap_status": "unresolved",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tasks": tasks,
            "s6_tasks": s6_tasks,
            "s6_seeds": s6_seeds,
            "interventions": interventions,
            "scale_modes": scale_modes,
            "models": {},
        }
    )
    payload["s6_seeds"] = s6_seeds
    payload["s6_tasks"] = s6_tasks

    edge2_ref_vt, edge2_ref_meta = _load_reference_edge_pair(args.edge2_reference_bundle)
    if edge2_ref_meta is not None:
        payload["edge2_reference"] = edge2_ref_meta
        payload["edge2_reference"]["indices_0idx"] = edge2_ref_meta["indices_0idx"]
    elif "edge2_reference" not in payload:
        payload["edge2_reference"] = {"available": False, "bundle_dir": str(args.edge2_reference_bundle)}

    cal_patches, cal_valid = None, None
    need_cal = ("rms_matched" in scale_modes) or any(
        sp in ("S4_rm_edge2", *S6_SPECS) for sp in interventions
    )
    if need_cal:
        print("[cache] building unlabeled BNCI calibration patches (trials.size==0)...", flush=True)
        cal_patches, cal_valid = build_unlabeled_bnci_calibration_patches(max_patches=args.cal_max_patches)
        print(f"[cache] calibration patches ready: {cal_patches.shape}", flush=True)

    bnci_tracks = [t.split("_", 1)[1] for t in union_tasks if t.startswith("bnci_")]
    eegm_tracks = [t.split("_", 1)[1] for t in union_tasks if t.startswith("eegmmidb_")]
    need_mods: List[str] = []
    if bnci_tracks or ("jepa" in union_tasks):
        need_mods.append("bnci")
    if eegm_tracks:
        need_mods.append("eegmmidb")
    bnci_cache_keys = list(dict.fromkeys(bnci_tracks + (["b0"] if "jepa" in union_tasks else [])))

    dummy_ref = None
    if ("seizure_pilot" in tasks) or ("sleep_pilot" in tasks):
        from neobert.eeg.neuroatlas_adapter import load_l1_trunk
        dummy_ref, _, _ = load_l1_trunk(models[0][1], component="student", device=torch.device("cpu"))

    try:
        caches = _build_shared_caches(
            modules=need_mods,
            bnci_tracks=bnci_cache_keys,
            eegmmidb_tracks=eegm_tracks,
            data_root=args.data_root,
            ref_model_for_precomp=dummy_ref,
            dev=torch.device("cpu"),
        )
        pilot_cache: Dict[str, Any] = {}
        if "seizure_pilot" in union_tasks and dummy_ref is not None:
            ds_chb = load_chb_mit(
                data_dir=args.data_root / "chb_mit",
                patients=("chb01", "chb02", "chb03"),
                max_sz_files_per_patient=2,
                max_bg_files_per_patient=1,
                max_bg_windows_per_file=180,
                preprocess_mode="native_p2",
                confound_filter="none",
                download=False,
            )
            if not isinstance(ds_chb, BlockedDatasetResult):
                pilot_cache["chb_mit"] = {
                    "ds": ds_chb,
                    "splits": subject_loso_splits(ds_chb.subject_ids, val_frac=0.0, seed=42),
                    "precomp": _precompute_windows(dummy_ref, ds_chb, confound_filter="none", dev=torch.device("cpu")),
                }
        if "sleep_pilot" in union_tasks and dummy_ref is not None:
            ds_sl = load_sleep_edf(
                data_dir=args.data_root / "sleep_edf",
                subjects=tuple(range(20)),
                recordings=(1,),
                preprocess_mode="native_p2",
                confound_filter="none",
                download=False,
            )
            if not isinstance(ds_sl, BlockedDatasetResult):
                pilot_cache["sleep_edf"] = {
                    "ds": ds_sl,
                    "splits": subject_grouped_kfold_splits(ds_sl.subject_ids, n_folds=5, seed=42, val_frac=0.15),
                    "precomp": _precompute_windows(dummy_ref, ds_sl, confound_filter="none", dev=torch.device("cpu")),
                }
    finally:
        if dummy_ref is not None:
            _free_model(dummy_ref, torch.device("cpu"))

    jepa_sub = None
    if "jepa" in union_tasks:
        b0 = caches["bnci"]["b0"]
        idx = _select_stratified_indices(b0["subjs"], b0["labels"], max_n=args.max_jepa_trials, seed=42)
        jepa_sub = (b0["patches"][idx], b0["coords"][idx], b0["valid"][idx])

    def _ckey(sp: str, sm: str, seed: Optional[int]) -> str:
        base = f"{sp}__{sm}"
        return base if seed is None else f"{base}__s{seed}"

    def _tasks_for_plan(sp: str) -> List[str]:
        return _tasks_for(sp)

    cond_grid: List[Tuple[str, str, Optional[int]]] = []
    for sp in interventions:
        if sp == "S0_orig":
            cond_grid.append((sp, "raw", None))
        elif sp in S6_SPECS:
            for sm in scale_modes:
                for seed in s6_seeds:
                    cond_grid.append((sp, sm, seed))
        else:
            for sm in scale_modes:
                cond_grid.append((sp, sm, None))

    for mname, bdir in models:
        m_entry = payload["models"].setdefault(mname, {"bundle_dir": str(bdir), "conditions": {}})
        pending = [
            (sp, sm, seed)
            for sp, sm, seed in cond_grid
            if not (args.resume and _ckey(sp, sm, seed) in m_entry["conditions"])
        ]
        if not pending:
            print(f"[skip] {mname}: all conditions complete", flush=True)
            continue

        print(f"[load] {mname}: {bdir} on {dev} ({len(pending)} conditions)", flush=True)
        student, teacher, predictors, _mcfg_raw, tcfg = _build_components(bdir)
        depths = tuple(int(d) for d in tcfg["objective"]["depths"])
        if dev.type == "mps":
            _disable_sparse(student)
            _disable_sparse(teacher)
        student.to(dev).eval()
        teacher.to(dev).eval()
        predictors.to(dev).eval()

        jepa_map: Dict[str, float] = {}
        try:
            if jepa_sub is not None:
                jp, jc, jv = jepa_sub
                for sp, sm, seed in pending:
                    if "jepa" not in _tasks_for_plan(sp):
                        continue
                    ckey = _ckey(sp, sm, seed)
                    with apply_svd_subspace_intervention(
                        student,
                        sp,
                        cal_patches=cal_patches,
                        cal_valid=cal_valid,
                        scale_mode=sm,
                        rand_seed=42 if seed is None else int(seed),
                        edge2_reference_vt=edge2_ref_vt,
                        edge2_reference_indices_0idx=(
                            edge2_ref_meta["indices_0idx"] if edge2_ref_meta is not None else None
                        ),
                    ):
                        jepa_map[ckey] = _eval_jepa_smooth_l1(
                            student, teacher, predictors, depths, jp, jc, jv, dev
                        )
        finally:
            _free_model(teacher, dev)
            _free_model(predictors, dev)

        try:
            for sp, sm, seed in pending:
                ckey = _ckey(sp, sm, seed)
                tf = _tasks_for_plan(sp)
                cond_bnci_tracks = [t.split("_", 1)[1] for t in tf if t.startswith("bnci_")]
                cond_eegm_tracks = [t.split("_", 1)[1] for t in tf if t.startswith("eegmmidb_")]
                t0 = time.perf_counter()
                t_out: Dict[str, Any] = {}
                with apply_svd_subspace_intervention(
                    student,
                    sp,
                    cal_patches=cal_patches,
                    cal_valid=cal_valid,
                    scale_mode=sm,
                    rand_seed=42 if seed is None else int(seed),
                    edge2_reference_vt=edge2_ref_vt,
                    edge2_reference_indices_0idx=(
                        edge2_ref_meta["indices_0idx"] if edge2_ref_meta is not None else None
                    ),
                ) as meta:
                    if ckey in jepa_map:
                        t_out["jepa"] = jepa_map[ckey]
                    for tkey in cond_bnci_tracks:
                        t_out[f"bnci_{tkey}"] = run_bnci_eval(student, caches["bnci"], [tkey], dev)
                    for tkey in cond_eegm_tracks:
                        t_out[f"eegmmidb_{tkey}"] = run_eegmmidb_eval(
                            student, caches["eegmmidb"], [tkey], dev
                        )
                    if "seizure_pilot" in tf and "chb_mit" in pilot_cache:
                        pc = pilot_cache["chb_mit"]
                        ext = _extract_sleep_or_seizure(
                            student, pc["ds"], pc["precomp"], window_mode="native", batch_size=8, dev=dev
                        )
                        t_out["seizure_pilot"] = {
                            "benchmark_role": "confirmation_pilot",
                            "exploratory_diagnostic_subset_only": True,
                            "result": _probe_linear_oof_ncg(
                                ext["readouts"]["valid_mean_mid_last"], pc["ds"], pc["splits"], dev
                            ),
                        }
                    if "sleep_pilot" in tf and "sleep_edf" in pilot_cache:
                        ps = pilot_cache["sleep_edf"]
                        ext = _extract_sleep_or_seizure(
                            student, ps["ds"], ps["precomp"], window_mode="chunk_15s", batch_size=8, dev=dev
                        )
                        t_out["sleep_pilot"] = {
                            "benchmark_role": "confirmation_pilot",
                            "exploratory_diagnostic_subset_only": True,
                            "result": _probe_linear_oof_ncg(
                                ext["readouts"]["valid_mean_mid_last"], ps["ds"], ps["splits"], dev
                            ),
                        }
                m_entry["conditions"][ckey] = {"meta": meta, "tasks": t_out}
                payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                _write_json_atomic(out_json, payload)
                print(f"  [done] {mname}/{ckey} ({time.perf_counter()-t0:.1f}s)", flush=True)
        finally:
            _free_model(student, dev)

    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
