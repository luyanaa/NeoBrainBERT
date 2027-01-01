#!/usr/bin/env python3
"""Zero-retraining Spectral & Branch Mechanism Suite (W1/W2/W3, P0-P7, All-12-Layer, 5M Audit).

Modules (--parts w123,p07,all12):
  w123 :
    W1 — Parseval-exact one-sided power spectrum, E_iso, PR, erank, cond,
         top1_energy_share & patch-edge (first/last 16 samples = 25%) vs
         interior (middle 96 samples = 75%) Frobenius energy share of W.
    W2 — Same metrics for dW = W_t - W_0 and W_t - alpha*W_0 (alpha least-squares
         scalar) against TRUE paired Step 0 (T29_000000M).
    W3 — Continuous-recording additive band decomposition X_full = sum_b X_b + res
         (zero-phase SOS bandpass BEFORE slicing identical 4s patch boundaries)
         under BOTH B0_native (0.5-45 Hz) AND raw-unfiltered (0.1-120 Hz) EEG.
         Measures Linear output energy share A_b = E||W X_b||^2 / E||W X||^2,
         cross-band interaction residual, plus Conv & Spectral branch RMS/shares.

  p07  :
    All zero-retraining spectral & branch counterfactual interventions
    (STRICTLY tagged posthoc_counterfactual_intervention=True; NEVER ranked
    fairly as architectural comparisons):
      P0_orig, P1_eq_gamma0, P2_sqrt_gamma05, P3_cap_cond10,
      P4a_step0_lin_raw, P4b_step0_lin_normmatch,
      P5a_lin_gain5, P5b_lin_gain10,
      P6a_no_conv, P6b_no_spec, P6c_lin_only_raw, P6d_lin_only_rms,
      P7_lin_dc_orth
    Evaluates Gram frob/offdiag/logm + R0/R2/R5b/R6 (4cls & 2cls, LOSO & T->E)
    at stem_pre_norm, stem_post_norm, mid_pre_norm, last_post_norm, plus an
    automated mapping onto the 6-row design decision matrix.

  all12:
    Single-pass ALL-layer localization (stem_pre_norm, stem_post_norm,
    block_0..block_11 with layer type t/s, final_norm) measuring Gram
    similarity, eff_rank, and R0/R2/R5b/R6 across every layer.

  --arch-l1-dirs name=/path/to/arm_root ... :
    Optional Stage 2 5M multi-architecture PatchStem spectral audit reporting
    (r_proj, PR, E_iso, RMS_conv/RMS_linear, GramSim_stem, GramSim_mid) +
    W1/W2 + R0/R2/R5b/R6.
"""

from __future__ import annotations

import argparse
import gc
import json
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
from safetensors.torch import load_file
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score
from torch.nn import functional as F

from neobert.eeg.data import coords_from_names
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from neobert.eeg.preprocess import preprocess_native_recording, resample_poly_signal, slice_native_epoch
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse, _load_configs, _to_patches
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    MODEL_ORDER,
    RANDOM_KEYS,
    _build_bnci_track_inputs,
    _load_bnci_sessions,
)
from scripts.ablation_5m.eval_bnci_baselines_and_efficiency import _build_bnci_covariances
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import _free_model
from scripts.ablation_5m.eval_covariance_depth_decomp import (
    TRACK_SPECS,
    _clear_mps_cache,
    _extract_d0b_raw_patch_grams,
    _gram_effective_rank,
    _matrix_similarity,
)
from scripts.ablation_5m.eval_patchstem_decomp import (
    FREQ_BANDS_HZ,
    PAYLOAD_DIR,
    PROBE_READOUTS,
    _discover_unique_milestones,
    _eval_4_readouts,
    _load_core_model,
    _load_weight_file_model,
)
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import (
    GRAM_EPS,
    GRAM_SHRINK,
    _batch_gram_np,
    _spd_log_vec,
)

OUT_JSON_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "spectral_intervention.json"
OUT_MD_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "SPECTRAL_INTERVENTION.md"

W3_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("slow_0.5_4", 0.5, 4.0),
    ("theta_4_8", 4.0, 8.0),
    ("mu_8_13", 8.0, 13.0),
    ("beta_13_30", 13.0, 30.0),
    ("lgam_30_45", 30.0, 45.0),
    ("high_45_120", 45.0, 120.0),
)
W3B_NL_FREQS_HZ: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 11.0, 15.0,
    20.0, 25.0, 30.0, 40.0, 45.0, 50.0, 60.0, 80.0, 100.0, 120.0,
)
W3B_KEY_FREQS: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 11.0, 15.0, 20.0, 30.0, 45.0, 60.0, 100.0,
)
W3_MODELS: Tuple[str, ...] = ("T29_000000M", "c5", "final_student", "final_ema")
P07_MODELS: Tuple[str, ...] = ("T29_000000M", "c5", "final_student", "final_ema")
P07_SPECS: Tuple[str, ...] = (
    "P0_orig",
    "P1_eq_gamma0",
    "P2_sqrt_gamma05",
    "P3_cap_cond10",
    "P4a_step0_lin_raw",
    "P4b_step0_lin_normmatch",
    "P5a_lin_gain5",
    "P5b_lin_gain10",
    "P6a_no_conv",
    "P6b_no_spec",
    "P6c_lin_only_raw",
    "P6d_lin_only_rms",
    "P7_lin_dc_orth",
)


# ---------------------------------------------------------------------------
# W1 / W2: Parseval-exact one-sided spectrum + edge vs interior localization
# ---------------------------------------------------------------------------
def _parseval_weight_audit(w_arr: np.ndarray, fs: float = 256.0, edge_n: int = 16) -> Dict[str, Any]:
    w = np.asarray(w_arr, dtype=np.float64)
    d_dim, p_dim = w.shape
    g = w.T @ w
    alpha = float(np.trace(g) / max(p_dim, 1))
    alpha_eye = alpha * np.eye(p_dim, dtype=np.float64)
    e_iso = float(np.linalg.norm(g - alpha_eye, "fro") / max(np.linalg.norm(alpha_eye, "fro"), 1e-12))
    pr = float(p_dim / (1.0 + e_iso ** 2))

    _u, sv, vt = np.linalg.svd(w, full_matrices=False)
    ev = np.maximum(sv ** 2, 0.0)
    ev_sum = max(float(ev.sum()), 1e-12)
    prob = ev / ev_sum
    erank = float(np.exp(-np.sum(np.where(prob > 1e-12, prob * np.log(np.maximum(prob, 1e-12)), 0.0))))

    # Exact Parseval one-sided power spectrum (verified against sum(sv^2))
    vf = np.fft.rfft(vt, axis=-1, norm="ortho")
    pwr = np.abs(vf) ** 2
    if p_dim % 2 == 0:
        pwr[:, 1:-1] *= 2.0
    else:
        pwr[:, 1:] *= 2.0
    weighted = (sv[:, None] ** 2 * pwr).sum(axis=0)
    np.testing.assert_allclose(weighted.sum(), float(np.sum(sv ** 2)), rtol=1e-8, atol=1e-10)
    tot_w = max(float(weighted.sum()), 1e-12)
    freqs = np.fft.rfftfreq(p_dim, d=1.0 / fs)
    band_shares = {
        bname: float(weighted[(freqs >= f0) & (freqs < f1)].sum() / tot_w)
        for bname, f0, f1 in FREQ_BANDS_HZ
    }

    # Patch-edge vs interior energy share (first/last edge_n samples = 32/128 = 25%)
    w_sq_tot = max(float(np.sum(w ** 2)), 1e-12)
    edge_e = float(np.sum(w[:, :edge_n] ** 2) + np.sum(w[:, -edge_n:] ** 2))
    int_e = float(np.sum(w[:, edge_n:-edge_n] ** 2))
    # Top-5 right singular vectors weighted by sigma_k^2
    k5 = min(5, vt.shape[0])
    w5 = ev[:k5]
    v5 = vt[:k5]
    v5_edge = float(np.sum(w5 * (np.sum(v5[:, :edge_n] ** 2, axis=1) + np.sum(v5[:, -edge_n:] ** 2, axis=1))) / max(float(np.sum(w5)), 1e-12))

    return {
        "shape": [int(d_dim), int(p_dim)],
        "energy": float(np.sum(sv ** 2)),
        "e_iso": e_iso,
        "participation_ratio": pr,
        "top1_energy_share": float(ev[0] / ev_sum),
        "sv_min": float(sv[-1]),
        "sv_max": float(sv[0]),
        "cond": float(sv[0] / max(sv[-1], 1e-12)),
        "erank": erank,
        "freq_band_shares": band_shares,
        "edge_energy_share": edge_e / w_sq_tot,
        "interior_energy_share": int_e / w_sq_tot,
        "top5_sv_edge_share": v5_edge,
        "parseval_one_sided": True,
    }


def _run_w12_milestones() -> Dict[str, Any]:
    milestones = _discover_unique_milestones()
    w0_path = PAYLOAD_DIR / "L1" / "T29_000000M" / "student.safetensors"
    sd0 = load_file(str(w0_path))
    k_proj = [k for k in sd0 if k.endswith("stem.proj.weight")][0]
    w0 = sd0[k_proj].float().numpy().astype(np.float64)
    w0_norm_sq = max(float(np.sum(w0 * w0)), 1e-12)
    del sd0

    rows: List[Dict[str, Any]] = []
    for rec in milestones:
        sd = load_file(rec["path"])
        wt = sd[k_proj].float().numpy().astype(np.float64)
        del sd
        alpha = float(np.sum(wt * w0) / w0_norm_sq)
        entry: Dict[str, Any] = {
            "meta": rec,
            "alpha_vs_step0": alpha,
            "w1": _parseval_weight_audit(wt),
        }
        if rec["label"] != "T29_000000M":
            entry["w2_dw"] = _parseval_weight_audit(wt - w0)
            entry["w2_w_minus_alpha_w0"] = _parseval_weight_audit(wt - alpha * w0)
        rows.append(entry)

    # Also append Final EMA
    ema_sd = load_file(str(PAYLOAD_DIR / "final_L1" / "teacher_ema.safetensors"))
    we = ema_sd[k_proj].float().numpy().astype(np.float64)
    del ema_sd
    alpha_e = float(np.sum(we * w0) / w0_norm_sq)
    rows.append(
        {
            "meta": {"label": "final_ema", "step": 38837, "valid_tokens": 7750486350, "val_loss": None},
            "alpha_vs_step0": alpha_e,
            "w1": _parseval_weight_audit(we),
            "w2_dw": _parseval_weight_audit(we - w0),
            "w2_w_minus_alpha_w0": _parseval_weight_audit(we - alpha_e * w0),
        }
    )
    return {"w0_label": "T29_000000M", "rows": rows}


# ---------------------------------------------------------------------------
# W3: Continuous-recording additive band decomposition -> real branch energy
# ---------------------------------------------------------------------------
def _sos_band(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    nyq = 0.5 * fs
    hi_c = min(hi, nyq - 0.5)
    if lo >= hi_c:
        return np.zeros_like(x, dtype=np.float32)
    sos = butter(4, [lo, hi_c], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def _build_w3_band_patches(
    sess_records,
    *,
    regime: str,
    max_trials: int = 288,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, float]:
    """Construct exact additive X_full = sum_b X_b + residual on continuous EEG BEFORE patching.

    Uses the SAME per-recording normalization scale (from X_full) for every X_b so
    linearity of W * X_full = sum_b W * X_b + W * X_res holds strictly!
    """
    full_list: List[np.ndarray] = []
    band_lists: Dict[str, List[np.ndarray]] = {b[0]: [] for b in W3_BANDS}
    res_list: List[np.ndarray] = []
    max_id_err = 0.0

    for _sid, _sess, _b, mi_runs in sess_records:
        for fs, eeg, _eog, trials, ys in mi_runs:
            if regime == "B0_native_0.5_45":
                cont_sig = sosfiltfilt(butter(4, [0.5, 45.0], btype="bandpass", fs=fs, output="sos"), eeg.astype(np.float64), axis=-1).astype(np.float32)
                cont_sig = cont_sig - cont_sig.mean(axis=0, keepdims=True)
                cont_sig = resample_poly_signal(cont_sig, fs, 256.0)
            elif regime == "raw_0.1_120":
                cont_sig = sosfiltfilt(butter(4, [0.1, min(120.0, 0.5 * fs - 0.5)], btype="bandpass", fs=fs, output="sos"), eeg.astype(np.float64), axis=-1).astype(np.float32)
                cont_sig = cont_sig - cont_sig.mean(axis=0, keepdims=True)
                cont_sig = resample_poly_signal(cont_sig, fs, 256.0)
            else:
                raise ValueError(f"Unknown W3 regime {regime!r}")

            # Shared robust scale from full continuous recording (preserves exact additivity!)
            scale = np.maximum(np.std(cont_sig, axis=1, keepdims=True), 1e-6).astype(np.float32)
            cont_full_n = cont_sig / scale
            cont_bands: Dict[str, np.ndarray] = {}
            b_sum = np.zeros_like(cont_full_n, dtype=np.float32)
            for bname, f0, f1 in W3_BANDS:
                xb = _sos_band(cont_sig, 256.0, f0, f1) / scale
                cont_bands[bname] = xb
                b_sum = b_sum + xb
            cont_res = cont_full_n - b_sum
            max_id_err = max(max_id_err, float(np.max(np.abs(cont_full_n - (b_sum + cont_res)))))

            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                if (int(y_r) - 1) not in (0, 1, 2, 3):
                    continue
                onset = int(round(((int(tr_s) - 1) + int(round(2.0 * fs))) * (256.0 / fs)))
                if onset < 0 or onset + 1024 > cont_full_n.shape[1]:
                    continue
                full_list.append(cont_full_n[:, onset : onset + 1024].reshape(len(BNCI2014_001_CHANNELS), 8, 128).transpose(1, 0, 2))
                for bname, _, _ in W3_BANDS:
                    band_lists[bname].append(cont_bands[bname][:, onset : onset + 1024].reshape(len(BNCI2014_001_CHANNELS), 8, 128).transpose(1, 0, 2))
                res_list.append(cont_res[:, onset : onset + 1024].reshape(len(BNCI2014_001_CHANNELS), 8, 128).transpose(1, 0, 2))

    n_all = len(full_list)
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(n_all, size=min(max_trials, n_all), replace=False)) if n_all > max_trials else np.arange(n_all)
    out: Dict[str, np.ndarray] = {
        "full": np.stack([full_list[i] for i in sel], axis=0).astype(np.float32),
        "residual": np.stack([res_list[i] for i in sel], axis=0).astype(np.float32),
    }
    for bname, _, _ in W3_BANDS:
        out[bname] = np.stack([band_lists[bname][i] for i in sel], axis=0).astype(np.float32)
    valid = np.ones(out["full"].shape[:3], dtype=bool)
    return out, valid, max_id_err


def _eval_w3_model(
    model: torch.nn.Module,
    band_patches: Dict[str, np.ndarray],
    dev: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Compute Linear energy share A_b = E||W X_b||^2 / E||W X||^2 plus Conv/Spec RMS & shares."""
    stem = model.stem
    def _branch_energies(x_np: np.ndarray) -> Dict[str, float]:
        n, tn, cn, pl = x_np.shape
        sum_e = {"L": 0.0, "C": 0.0, "S": 0.0}
        sum_sq = {"L": 0.0, "C": 0.0, "S": 0.0}
        cnt = 0
        with torch.inference_mode():
            for st in range(0, n, batch_size):
                en = min(n, st + batch_size)
                tok = torch.from_numpy(x_np[st:en]).to(dev).reshape(en - st, tn * cn, pl)
                hl = F.linear(tok, stem.proj.weight, bias=None).float()
                sum_sq["L"] += float(hl.pow(2).sum().item())
                sum_e["L"] += float(hl.pow(2).mean(dim=-1).sqrt().sum().item())
                if stem.conv_branches is not None and stem.conv_proj is not None:
                    xc = tok.reshape((en - st) * tn * cn, 1, pl)
                    pooled = []
                    for br in stem.conv_branches:
                        ft = F.gelu(br(xc))
                        pooled.append(ft.mean(dim=-1))
                        pooled.append(ft.amax(dim=-1))
                    cf = torch.cat(pooled, dim=-1).reshape(en - st, tn * cn, -1)
                    hc = stem.conv_proj(cf).float()
                    sum_sq["C"] += float(hc.pow(2).sum().item())
                    sum_e["C"] += float(hc.pow(2).mean(dim=-1).sqrt().sum().item())
                if stem.spec_proj is not None and stem.spec_norm is not None:
                    sp = torch.log1p(torch.fft.rfft(tok.float(), dim=-1).abs()).to(tok.dtype)
                    hs = stem.spec_proj(stem.spec_norm(sp)).float()
                    sum_sq["S"] += float(hs.pow(2).sum().item())
                    sum_e["S"] += float(hs.pow(2).mean(dim=-1).sqrt().sum().item())
                cnt += (en - st) * tn * cn
        h_dim = float(stem.proj.weight.shape[0])
        return {
            "L_e": sum_sq["L"] / max(cnt, 1),
            "C_e": sum_sq["C"] / max(cnt, 1),
            "S_e": sum_sq["S"] / max(cnt, 1),
            "L_rms": sum_e["L"] / max(cnt, 1),
            "C_rms": sum_e["C"] / max(cnt, 1),
            "S_rms": sum_e["S"] / max(cnt, 1),
            "in_var": float(np.mean(x_np.astype(np.float64) ** 2)),
            "h_dim": h_dim,
        }

    full_m = _branch_energies(band_patches["full"])
    bands_out: Dict[str, Any] = {}
    sum_lin_a = 0.0
    for key in [b[0] for b in W3_BANDS] + ["residual"]:
        bm = _branch_energies(band_patches[key])
        a_l = bm["L_e"] / max(full_m["L_e"], 1e-12)
        a_c = bm["C_e"] / max(full_m["C_e"], 1e-12)
        a_s = bm["S_e"] / max(full_m["S_e"], 1e-12)
        sum_lin_a += a_l
        bands_out[key] = {
            "input_var_share": bm["in_var"] / max(full_m["in_var"], 1e-12),
            "lin_energy_share_Ab": a_l,
            "conv_energy_share": a_c,
            "spec_energy_share": a_s,
            "lin_rms": bm["L_rms"],
            "conv_rms": bm["C_rms"],
            "spec_rms": bm["S_rms"],
        }
    return {
        "full_metrics": full_m,
        "lin_cross_band_residual": 1.0 - sum_lin_a,
        "bands": bands_out,
    }


# ---------------------------------------------------------------------------
# W3a patch-DFT coordinate decomposition & W3b continuous sine sweep
# ---------------------------------------------------------------------------
def _build_w3a_patch_dft(x_full: np.ndarray, fs: float = 256.0) -> Tuple[Dict[str, np.ndarray], float]:
    """Decompose patches (N, T, C, P) into exact disjoint native DFT bin bands."""
    p_len = int(x_full.shape[-1])
    freqs = np.fft.rfftfreq(p_len, d=1.0 / fs)
    xf = np.fft.rfft(x_full.astype(np.float64), axis=-1)
    out: Dict[str, np.ndarray] = {"full": x_full}
    rec_sum = np.zeros_like(x_full, dtype=np.float64)
    for bname, f0, f1 in FREQ_BANDS_HZ:
        mk = (freqs >= f0) & (freqs < f1)
        xb = np.fft.irfft(xf * mk, n=p_len, axis=-1)
        rec_sum += xb
        out[bname] = xb.astype(np.float32)
    out["residual"] = (x_full.astype(np.float64) - rec_sum).astype(np.float32)
    err = float(np.max(np.abs(x_full.astype(np.float64) - rec_sum)))
    return out, err


def _eval_w3_generic(
    model: torch.nn.Module,
    patches_dict: Dict[str, np.ndarray],
    band_keys: Sequence[str],
    dev: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    stem = model.stem

    def _branch_e(x_np: np.ndarray) -> Dict[str, float]:
        n, tn, cn, pl = x_np.shape
        sum_e = {"L": 0.0, "C": 0.0, "S": 0.0}
        sum_sq = {"L": 0.0, "C": 0.0, "S": 0.0}
        cnt = 0
        with torch.inference_mode():
            for st in range(0, n, batch_size):
                en = min(n, st + batch_size)
                tok = torch.from_numpy(x_np[st:en]).to(dev).reshape(en - st, tn * cn, pl)
                hl = F.linear(tok, stem.proj.weight, bias=None).float()
                sum_sq["L"] += float(hl.pow(2).sum().item())
                sum_e["L"] += float(hl.pow(2).mean(dim=-1).sqrt().sum().item())
                if stem.conv_branches is not None and stem.conv_proj is not None:
                    xc = tok.reshape((en - st) * tn * cn, 1, pl)
                    pooled = []
                    for br in stem.conv_branches:
                        ft = F.gelu(br(xc))
                        pooled.append(ft.mean(dim=-1))
                        pooled.append(ft.amax(dim=-1))
                    hc = stem.conv_proj(torch.cat(pooled, dim=-1).reshape(en - st, tn * cn, -1)).float()
                    sum_sq["C"] += float(hc.pow(2).sum().item())
                    sum_e["C"] += float(hc.pow(2).mean(dim=-1).sqrt().sum().item())
                if stem.spec_proj is not None and stem.spec_norm is not None:
                    sp = torch.log1p(torch.fft.rfft(tok.float(), dim=-1).abs()).to(tok.dtype)
                    hs = stem.spec_proj(stem.spec_norm(sp)).float()
                    sum_sq["S"] += float(hs.pow(2).sum().item())
                    sum_e["S"] += float(hs.pow(2).mean(dim=-1).sqrt().sum().item())
                cnt += (en - st) * tn * cn
        return {
            "L_e": sum_sq["L"] / max(cnt, 1),
            "C_e": sum_sq["C"] / max(cnt, 1),
            "S_e": sum_sq["S"] / max(cnt, 1),
            "L_rms": sum_e["L"] / max(cnt, 1),
            "C_rms": sum_e["C"] / max(cnt, 1),
            "S_rms": sum_e["S"] / max(cnt, 1),
            "in_var": float(np.mean(x_np.astype(np.float64) ** 2)),
        }

    full_m = _branch_e(patches_dict["full"])
    bands_out: Dict[str, Any] = {}
    sum_lin_a = 0.0
    for key in list(band_keys) + ["residual"]:
        bm = _branch_e(patches_dict[key])
        a_l = bm["L_e"] / max(full_m["L_e"], 1e-12)
        sum_lin_a += a_l
        bands_out[key] = {
            "input_var_share": bm["in_var"] / max(full_m["in_var"], 1e-12),
            "lin_energy_share_Ab": a_l,
            "conv_energy_share": bm["C_e"] / max(full_m["C_e"], 1e-12),
            "spec_energy_share": bm["S_e"] / max(full_m["S_e"], 1e-12),
            "lin_rms": bm["L_rms"],
            "conv_rms": bm["C_rms"],
            "spec_rms": bm["S_rms"],
        }
    return {"full_metrics": full_m, "lin_cross_band_residual": 1.0 - sum_lin_a, "bands": bands_out}


def _w3b_freq_grid() -> np.ndarray:
    g0 = np.array([0.0], dtype=np.float64)
    g1 = np.round(np.arange(0.05, 5.001, 0.05), 4)
    g2 = np.round(np.arange(5.25, 45.001, 0.25), 4)
    g3 = np.round(np.arange(45.50, 128.001, 0.50), 4)
    return np.concatenate([g0, g1, g2, g3])


def _w3b_analytical_gain(w_arr: np.ndarray, freqs_hz: np.ndarray, fs: float = 256.0) -> Dict[str, Any]:
    w = np.asarray(w_arr, dtype=np.float64)
    p_len = w.shape[1]
    n = np.arange(p_len, dtype=np.float64)
    mean_g = float(np.sum(w ** 2) / max(p_len, 1))
    gains = np.empty(len(freqs_hz), dtype=np.float64)
    for i, f in enumerate(freqs_hz):
        if f == 0.0:
            x = np.ones(p_len, dtype=np.float64)
            gains[i] = float(np.sum((w @ x) ** 2) / np.sum(x ** 2))
        else:
            c = np.cos(2.0 * np.pi * f * n / fs)
            s = np.sin(2.0 * np.pi * f * n / fs)
            gains[i] = float((np.sum((w @ c) ** 2) + np.sum((w @ s) ** 2)) / (np.sum(c ** 2) + np.sum(s ** 2)))
    norm_g = gains / max(mean_g, 1e-12)
    f_to_norm = {float(f): float(g) for f, g in zip(freqs_hz.tolist(), norm_g.tolist())}
    return {
        "mean_gain": mean_g,
        "freqs_hz": freqs_hz.tolist(),
        "gains": gains.tolist(),
        "norm_gains": norm_g.tolist(),
        "key_norm_gains": {f"{f:.1f}": f_to_norm[float(f)] for f in W3B_KEY_FREQS if float(f) in f_to_norm},
        "nonbin_ratios": {
            "0.5_to_2.0": f_to_norm.get(0.5, 0.0) / max(f_to_norm.get(2.0, 1e-12), 1e-12),
            "1.0_to_2.0": f_to_norm.get(1.0, 0.0) / max(f_to_norm.get(2.0, 1e-12), 1e-12),
            "11.0_to_10.0": f_to_norm.get(11.0, 0.0) / max(f_to_norm.get(10.0, 1e-12), 1e-12),
            "15.0_to_20.0": f_to_norm.get(15.0, 0.0) / max(f_to_norm.get(20.0, 1e-12), 1e-12),
            "60.0_to_100.0": f_to_norm.get(60.0, 0.0) / max(f_to_norm.get(100.0, 1e-12), 1e-12),
        },
    }


def _run_w3b_analytical_suite() -> Dict[str, Any]:
    freqs = _w3b_freq_grid()
    w_ckpts = [
        ("T29_000000M", PAYLOAD_DIR / "L1" / "T29_000000M" / "student.safetensors"),
        ("T29_000100M", PAYLOAD_DIR / "L1" / "T29_000100M" / "student.safetensors"),
        ("T29_000500M", PAYLOAD_DIR / "L1" / "T29_000500M" / "student.safetensors"),
        ("T29_001000M", PAYLOAD_DIR / "L1" / "T29_001000M" / "student.safetensors"),
        ("C5", PAYLOAD_DIR / "C5" / "student.safetensors"),
        ("final_student", PAYLOAD_DIR / "final_L1" / "student.safetensors"),
        ("final_ema", PAYLOAD_DIR / "final_L1" / "teacher_ema.safetensors"),
    ]
    out: Dict[str, Any] = {"n_freqs": int(len(freqs)), "models": {}}
    for lbl, path in w_ckpts:
        sd = load_file(str(path))
        k = [x for x in sd if x.endswith("stem.proj.weight")][0]
        w = sd[k].float().numpy().astype(np.float64)
        del sd
        out["models"][lbl] = _w3b_analytical_gain(w, freqs)
    return out


def _eval_w3b_nonlinear(
    model: torch.nn.Module,
    x_bg: np.ndarray,
    dev: torch.device,
    *,
    eps: float = 0.1,
    fs: float = 256.0,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Phase-averaged small-perturbation frequency gain on real EEG background."""
    stem = model.stem
    n, tn, cn, pl = x_bg.shape
    t_idx = np.arange(pl, dtype=np.float32)
    bnames = ("proj", "conv_proj", "spec_proj", "hybrid_pre_ln", "hybrid_post_ln")

    def _stem_outs(x_np: np.ndarray) -> Dict[str, np.ndarray]:
        h_dim = int(stem.proj.weight.shape[0])
        res = {b: np.empty((n, tn * cn, h_dim), dtype=np.float32) for b in bnames}
        with torch.inference_mode():
            for st in range(0, n, batch_size):
                en = min(n, st + batch_size)
                tok = torch.from_numpy(x_np[st:en]).to(dev).reshape(en - st, tn * cn, pl)
                hl = stem.proj(tok)
                if stem.conv_branches is not None and stem.conv_proj is not None:
                    xc = tok.reshape((en - st) * tn * cn, 1, pl)
                    pooled = []
                    for br in stem.conv_branches:
                        ft = F.gelu(br(xc))
                        pooled.append(ft.mean(dim=-1))
                        pooled.append(ft.amax(dim=-1))
                    hc = stem.conv_proj(torch.cat(pooled, dim=-1).reshape(en - st, tn * cn, -1))
                else:
                    hc = torch.zeros_like(hl)
                if stem.spec_proj is not None and stem.spec_norm is not None:
                    sp = torch.log1p(torch.fft.rfft(tok.float(), dim=-1).abs()).to(tok.dtype)
                    hs = stem.spec_proj(stem.spec_norm(sp))
                else:
                    hs = torch.zeros_like(hl)
                hp = hl + hc + hs
                hq = stem.norm(hp)
                res["proj"][st:en] = hl.float().cpu().numpy()
                res["conv_proj"][st:en] = hc.float().cpu().numpy()
                res["spec_proj"][st:en] = hs.float().cpu().numpy()
                res["hybrid_pre_ln"][st:en] = hp.float().cpu().numpy()
                res["hybrid_post_ln"][st:en] = hq.float().cpu().numpy()
        return res

    base_out = _stem_outs(x_bg)
    per_freq: Dict[str, Dict[str, float]] = {}
    for f in W3B_NL_FREQS_HZ:
        phases = (0.0, np.pi) if f == 0.0 else (0.0, 0.25 * np.pi, 0.5 * np.pi, 0.75 * np.pi)
        acc = {b: 0.0 for b in bnames}
        for ph in phases:
            wave = (np.ones(pl, dtype=np.float32) * np.cos(ph) if f == 0.0 else np.sin(2.0 * np.pi * f * t_idx / fs + ph))
            delta = (eps * wave).reshape(1, 1, 1, pl).astype(np.float32)
            dx_sq = max(float(np.sum(np.broadcast_to(delta, x_bg.shape) ** 2)), 1e-12)
            pert_out = _stem_outs(x_bg + delta)
            for b in bnames:
                diff_sq = float(np.sum((pert_out[b] - base_out[b]) ** 2))
                acc[b] += diff_sq / dx_sq
        per_freq[f"{f:.1f}"] = {b: acc[b] / float(len(phases)) for b in bnames}
    return {"eps": eps, "n_bg_trials": int(n), "freqs": list(W3B_NL_FREQS_HZ), "gains": per_freq}


# ---------------------------------------------------------------------------
# P0-P7: Non-destructive spectral & branch counterfactual interventions
# ---------------------------------------------------------------------------
def _make_spectral_weight(w_orig: torch.Tensor, spec: str, w_step0: Optional[torch.Tensor]) -> torch.Tensor:
    w = w_orig.detach().float().cpu().numpy().astype(np.float64)
    frob_orig = float(np.linalg.norm(w, "fro"))
    if spec in ("P0_orig", "P5a_lin_gain5", "P5b_lin_gain10", "P6a_no_conv", "P6b_no_spec", "P6c_lin_only_raw", "P6d_lin_only_rms"):
        return w_orig.clone()
    if spec == "P1_eq_gamma0":
        u, _s, vt = np.linalg.svd(w, full_matrices=False)
        c0 = frob_orig / np.sqrt(float(len(_s)))
        return torch.from_numpy((u * c0) @ vt).to(device=w_orig.device, dtype=w_orig.dtype)
    if spec == "P2_sqrt_gamma05":
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        s_new = np.sqrt(np.maximum(s, 0.0))
        s_new = s_new * (frob_orig / max(float(np.linalg.norm(s_new)), 1e-12))
        return torch.from_numpy((u * s_new[None, :]) @ vt).to(device=w_orig.device, dtype=w_orig.dtype)
    if spec == "P3_cap_cond10":
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        s_new = np.maximum(s, s[0] / 10.0)
        s_new = s_new * (frob_orig / max(float(np.linalg.norm(s_new)), 1e-12))
        return torch.from_numpy((u * s_new[None, :]) @ vt).to(device=w_orig.device, dtype=w_orig.dtype)
    if spec == "P4a_step0_lin_raw":
        assert w_step0 is not None
        return w_step0.to(device=w_orig.device, dtype=w_orig.dtype).clone()
    if spec == "P4b_step0_lin_normmatch":
        assert w_step0 is not None
        ws = w_step0.detach().float().cpu().numpy().astype(np.float64)
        ws = ws * (frob_orig / max(float(np.linalg.norm(ws, "fro")), 1e-12))
        return torch.from_numpy(ws).to(device=w_orig.device, dtype=w_orig.dtype)
    if spec == "P7_lin_dc_orth":
        p_dim = w.shape[1]
        v_dc = np.ones((p_dim, 1), dtype=np.float64) / np.sqrt(float(p_dim))
        w_new = w - (w @ v_dc) @ v_dc.T
        w_new = w_new * (frob_orig / max(float(np.linalg.norm(w_new, "fro")), 1e-12))
        return torch.from_numpy(w_new).to(device=w_orig.device, dtype=w_orig.dtype)
    raise ValueError(f"Unknown P0-P7 spec {spec!r}")


@contextmanager
def _apply_p07_intervention(
    model: torch.nn.Module,
    spec: str,
    *,
    w_step0: Optional[torch.Tensor] = None,
    valid_ref: Optional[Dict[str, Optional[torch.Tensor]]] = None,
) -> Iterator[None]:
    """Non-destructively apply P0-P7 to model.stem and restore identically in finally."""
    stem = model.stem
    w_saved = stem.proj.weight.data.clone()
    had_fwd = "forward" in stem.__dict__
    prev_fwd = stem.__dict__.get("forward")

    lin_gain = 5.0 if spec == "P5a_lin_gain5" else (10.0 if spec == "P5b_lin_gain10" else 1.0)
    use_conv = spec not in ("P6a_no_conv", "P6c_lin_only_raw", "P6d_lin_only_rms")
    use_spec = spec not in ("P6b_no_spec", "P6c_lin_only_raw", "P6d_lin_only_rms")
    match_rms = spec == "P6d_lin_only_rms"

    stem.proj.weight.data.copy_(_make_spectral_weight(w_saved, spec, w_step0))

    def _custom_fwd(tokens: torch.Tensor, grid: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        batch, num_tokens, patch = tokens.shape
        if stem.spd is not None:
            if grid is None:
                raise ValueError("grid required for SPD")
            t_n, c_n = grid
            tokens = stem.spd(tokens.reshape(batch, t_n, c_n, patch), grid).reshape(batch, num_tokens, patch)
        if stem.patch_norm:
            tokens = F.layer_norm(tokens, (patch,))
        h_l = stem.proj(tokens)
        h_c = None
        if stem.conv_branches is not None:
            xc = tokens.reshape(batch * num_tokens, 1, patch)
            pooled = []
            for br in stem.conv_branches:
                ft = F.gelu(br(xc))
                pooled.append(ft.mean(dim=-1))
                pooled.append(ft.amax(dim=-1))
            h_c = stem.conv_proj(torch.cat(pooled, dim=-1).reshape(batch, num_tokens, -1))
        h_s = None
        if stem.spec_proj is not None:
            sp = torch.log1p(torch.fft.rfft(tokens.float(), dim=-1).abs()).to(tokens.dtype)
            h_s = stem.spec_proj(stem.spec_norm(sp))

        h_full = h_l
        if h_c is not None:
            h_full = h_full + h_c
        if h_s is not None:
            h_full = h_full + h_s

        h_kept = h_l * lin_gain
        if use_conv and h_c is not None:
            h_kept = h_kept + h_c
        if use_spec and h_s is not None:
            h_kept = h_kept + h_s

        if match_rms:
            vm = None if valid_ref is None else valid_ref.get("mask")
            vf = (tokens.abs().sum(dim=-1, keepdim=True) > 0).float() if vm is None else vm.reshape(batch, num_tokens, 1).float()
            den = (vf.sum(dim=(1, 2), keepdim=True) * float(h_full.shape[-1])).clamp_min(1.0)
            rf = torch.sqrt((h_full.float().pow(2) * vf).sum(dim=(1, 2), keepdim=True) / den)
            rk = torch.sqrt((h_kept.float().pow(2) * vf).sum(dim=(1, 2), keepdim=True) / den).clamp_min(1e-12)
            h_kept = (h_kept.float() * (rf / rk)).to(h_full.dtype)

        return stem.dropout(stem.norm(h_kept))

    if spec != "P0_orig":
        stem.forward = _custom_fwd
    try:
        yield
    finally:
        stem.proj.weight.data.copy_(w_saved)
        if had_fwd:
            stem.__dict__["forward"] = prev_fwd
        else:
            stem.__dict__.pop("forward", None)


def _extract_taps_general(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    *,
    tap_map_fn: Callable[[Sequence[torch.Tensor], Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    tap_names: Sequence[str],
    valid_ref: Optional[Dict[str, Optional[torch.Tensor]]] = None,
    batch_size: int = 16,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    n, _, c_n, _ = patches.shape
    h_dim = int(model.config.hidden_size)
    vm_d = {t: np.empty((n, h_dim), dtype=np.float32) for t in tap_names}
    sd_d = {t: np.empty((n, h_dim), dtype=np.float32) for t in tap_names}
    g_tc_d = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in tap_names}

    cap: Dict[str, torch.Tensor] = {}
    h_pre = model.stem.norm.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("stem_pre_norm", inp[0].detach()))
    h_post = model.stem.register_forward_hook(lambda _m, _i, out: cap.__setitem__("stem_post_norm", out.detach()))
    try:
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                bp = torch.from_numpy(patches[start:end]).to(dev)
                bc = torch.from_numpy(coords[start:end]).to(dev)
                bv = torch.from_numpy(valid[start:end]).to(dev)
                bs, tn, cn, pl = bp.shape
                if valid_ref is not None:
                    valid_ref["mask"] = bv
                st = model(
                    bp.reshape(bs, tn * cn, pl),
                    coords=bc.reshape(bs, tn * cn, 4),
                    mask=None,
                    valid=bv.reshape(bs, tn * cn),
                    grid=(tn, cn),
                )
                t_dict = tap_map_fn(st, cap)
                bv_np = valid[start:end]
                vf = bv_np.astype(np.float64)[..., None]
                cnt_all = np.maximum(vf.sum(axis=(1, 2), keepdims=True), 1.0)
                for tname in tap_names:
                    ht = t_dict[tname].float()
                    vm_d[tname][start:end] = _pool_state(ht, bv, tn, cn, "valid_mean", ch_names).cpu().numpy()
                    h4_np = ht.reshape(bs, tn, cn, h_dim).cpu().numpy()
                    mu_all = (h4_np * vf).sum(axis=(1, 2), keepdims=True) / cnt_all
                    var_all = ((h4_np - mu_all) ** 2 * vf).sum(axis=(1, 2)) / cnt_all[:, 0, 0, :]
                    sd_d[tname][start:end] = np.sqrt(np.maximum(var_all, 0.0)).astype(np.float32)
                    gt, _ = _batch_gram_np(h4_np, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    g_tc_d[tname][start:end] = gt.astype(np.float32)
                del st
                cap.clear()
    finally:
        h_pre.remove()
        h_post.remove()
    return vm_d, sd_d, g_tc_d


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Spectral & Branch Mechanism Suite (`W1/W2/W3`, `P0–P7`, All-12-Layer Localization)",
        "",
        "> **Counterfactual Caveat**: ALL `P1–P7` spectral/branch interventions are strictly **post-hoc counterfactual interventions** (`posthoc_counterfactual_intervention=True`). Do NOT rank them fairly as architectural comparisons.",
        "> **Parseval Verification**: All `W1`/`W2` spectra use exact one-sided `rfft(..., norm='ortho')` with interior bins `×2` (`assert_allclose` vs `sum(sigma^2)`).",
        "> **Bin Mapping (`fs=256 Hz, P=128`, 2 Hz spacing)**: `dc_0Hz` = `0 Hz` (patch constant direction, NOT strictly 0–0.5 Hz physiological slow waves), `slow_2Hz` = `2 Hz`, `theta_4_6Hz` = `4,6 Hz`, `mu_8_12Hz` = `8,10,12 Hz`, `beta_14_28Hz` = `14..28 Hz`, `lgam_30_44Hz` = `30..44 Hz`, `high_46_128Hz` = `46..128 Hz`.",
        "",
    ]

    w12 = payload.get("w12_milestones")
    if w12:
        lines += ["## `W1 / W2` — Parseval-Exact Weight & Paired-Update Spectra (`29M`)", "", "| Label | Step | `E_iso` | `PR` | `erank` | `top1%` | `dc_0Hz` | `slow_2` | `th_4_6` | `mu_8_12` | `be_14_28` | `lg_30_44` | `hi_46_128` | `edge%` (`top5%`) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        bkeys = [b[0] for b in FREQ_BANDS_HZ]
        for row in w12["rows"]:
            m = row["meta"]
            w = row["w1"]
            bs = w["freq_band_shares"]
            lines.append(
                f"| `{m['label']}` | {m.get('step','—')} | {w['e_iso']:.3f} | {w['participation_ratio']:.2f} | {w['erank']:.1f} | {w['top1_energy_share']*100:.1f}% | "
                + " | ".join(f"{bs[k]*100:.2f}%" for k in bkeys)
                + f" | {w['edge_energy_share']*100:.1f}% ({w['top5_sv_edge_share']*100:.1f}%) |"
            )
        lines += ["", "### `W2` — True Paired Update `ΔW = W_t − W_0` (`W_t − αW_0` in JSON)", "", "| Label | `α` | `E_dW` | `dc_0Hz` | `slow_2` | `th_4_6` | `mu_8_12` | `be_14_28` | `lg_30_44` | `hi_46_128` | `edge%` |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in w12["rows"]:
            if "w2_dw" not in row:
                continue
            w = row["w2_dw"]
            bs = w["freq_band_shares"]
            lines.append(
                f"| `{row['meta']['label']}` | {row['alpha_vs_step0']:.3f} | {w['energy']:.2f} | "
                + " | ".join(f"{bs[k]*100:.2f}%" for k in bkeys)
                + f" | {w['edge_energy_share']*100:.1f}% |"
            )
        lines.append("")

    w3 = payload.get("w3_activation") or {}
    if w3:
        lines += ["## `W3a` — Dual-Path Real Activation: Continuous Band vs Patch-DFT Coordinate", ""]
        for reg, rd in w3.items():
            lines += [f"### W3a Regime: `{reg}` (`cont_err={rd['max_additive_err']:.2e}`, `dft_err={rd.get('max_dft_err', 0.0):.2e}`)", "", "| Model | Band | `X_var%` | `Lin A_b%` | `Conv E%` | `Spec E%` | `L/C/S RMS` |", "|---|---|---:|---:|---:|---:|---|"]
            for mk, md in rd["models"].items():
                for bname, bd in md["bands"].items():
                    lines.append(
                        f"| `{mk}` | `{bname}` | {bd['input_var_share']*100:.1f}% | {bd['lin_energy_share_Ab']*100:.1f}% | "
                        f"{bd['conv_energy_share']*100:.1f}% | {bd['spec_energy_share']*100:.1f}% | "
                        f"{bd['lin_rms']:.3f}/{bd['conv_rms']:.3f}/{bd['spec_rms']:.3f} |"
                    )
                lines.append(f"| `{mk}` | _cross-band residual (`1−ΣA_b`)_ | — | `{md['lin_cross_band_residual']*100:+.1f}%` | — | — | — |")
            pd_models = rd.get("patch_dft") or {}
            if pd_models:
                lines += ["", f"#### Patch-DFT Coordinate Decomposition (`{reg}`, `Lin A_b%` vs Continuous Leakage)", "", "| Model | `dc_0` | `slow_2` | `th_4_6` | `mu_8_12` | `be_14_28` | `lg_30_44` | `hi_46_128` | `res` |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
                dk = [b[0] for b in FREQ_BANDS_HZ]
                for mk, pmd in pd_models.items():
                    lines.append(f"| `{mk}` | " + " | ".join(f"{pmd['bands'][k]['lin_energy_share_Ab']*100:.1f}%" for k in dk) + f" | {pmd['lin_cross_band_residual']*100:+.1f}% |")
            lines.append("")

    w3b = payload.get("w3b_sweep") or {}
    if w3b:
        ana = w3b.get("analytical_linear") or {}
        if ana.get("models"):
            lines += [f"## `W3b` — Analytical Linear Sweep `G(f)/mean_G` (`{ana['n_freqs']}` freqs) & Nonlinear Branch Perturbation", "", "| Model | `mean_G` | " + " | ".join(f"`{f:.1f}`" for f in W3B_KEY_FREQS) + " | `11/10` | `15/20` |", "|---|---:|" + "---:|" * (len(W3B_KEY_FREQS) + 2)]
            for mk, md in ana["models"].items():
                kg = md["key_norm_gains"]
                nr = md["nonbin_ratios"]
                lines.append(f"| `{mk}` | {md['mean_gain']:.3f} | " + " | ".join(f"{kg[f'{f:.1f}']:.2f}" for f in W3B_KEY_FREQS) + f" | {nr['11.0_to_10.0']:.2f} | {nr['15.0_to_20.0']:.2f} |")
            lines.append("")
        nl = w3b.get("nonlinear_branches") or {}
        if "final_student" in nl:
            fin_nl = nl["final_student"]
            lines += [f"### `W3b` Nonlinear Branch Perturbation Gain (`final_student`, `eps={fin_nl['eps']}`, `n={fin_nl['n_bg_trials']}`)", "", "| Freq (Hz) | `proj` | `conv_proj` | `spec_proj` | `hybrid_pre_ln` | `hybrid_post_ln` |", "|---:|---:|---:|---:|---:|---:|"]
            for fk, fv in fin_nl["gains"].items():
                lines.append(f"| {fk} | {fv['proj']:.3f} | {fv['conv_proj']:.3f} | {fv['spec_proj']:.3f} | {fv['hybrid_pre_ln']:.3f} | {fv['hybrid_post_ln']:.3f} |")
            lines.append("")

    for tn, td in payload.get("tracks", {}).items():
        p07 = td.get("p07") or {}
        if p07:
            lines += [f"## `P0–P7` Interventions — Track `{tn}` (`final_student`, `2cls LOSO`)", ""]
            fin = p07.get("final_student") or {}
            if fin:
                lines += ["| Spec | `stem_pre` frob | `stem_post` frob | `mid` frob | `stem_post` `R0/R2/R5b/R6` | `mid` `R0/R2/R5b/R6` | `last_post` `R0/R2/R5b/R6` |", "|---|---:|---:|---:|---:|---:|---:|"]
                for sp, sd in fin.items():
                    def _f4(tp: str) -> str:
                        d = sd["probes"][tp]["2cls"]
                        return "/".join(f"{d[rk]['loso_ba']*100:.1f}" for rk in PROBE_READOUTS)
                    lines.append(
                        f"| `{sp}` | {sd['similarity']['stem_pre_norm']['frob_cos']['mean']:.3f} | "
                        f"{sd['similarity']['stem_post_norm']['frob_cos']['mean']:.3f} | "
                        f"{sd['similarity']['mid_pre_norm']['frob_cos']['mean']:.3f} | "
                        f"{_f4('stem_post_norm')} | {_f4('mid_pre_norm')} | {_f4('last_post_norm')} |"
                    )
                lines.append("")

        all12 = td.get("all12") or {}
        if all12:
            lines += [f"## All-12-Layer Localization — Track `{tn}` (`final_student` vs `Random(3)`)", "", "| Tap | Type | Rnd `frob/off/erank` | Final `frob/off/erank` | Final `2cls LOSO` `R0/R2/R5b/R6` |", "|---|---|---|---|---:|"]
            fin = all12.get("final_student") or {}
            rnd_ks = [k for k in RANDOM_KEYS if k in all12]
            for tname, ttype in (fin.get("tap_meta") or []):
                fs = fin["taps"][tname]
                sm = fs["similarity"]
                ev = fs["probes"]["2cls"]
                if rnd_ks:
                    rf = float(np.mean([all12[k]["taps"][tname]["similarity"]["frob_cos"]["mean"] for k in rnd_ks]))
                    ro = float(np.mean([all12[k]["taps"][tname]["similarity"]["offdiag_cos"]["mean"] for k in rnd_ks]))
                    re = float(np.mean([all12[k]["taps"][tname]["eff_rank"]["mean"] for k in rnd_ks]))
                    rs = f"{rf:.3f}/{ro:.3f}/{re:.2f}"
                else:
                    rs = "—"
                lines.append(
                    f"| `{tname}` | `{ttype}` | {rs} | {sm['frob_cos']['mean']:.3f}/{sm['offdiag_cos']['mean']:.3f}/{fs['eff_rank']['mean']:.2f} | "
                    + "/".join(f"{ev[rk]['loso_ba']*100:.1f}" for rk in PROBE_READOUTS) + " |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Dry-run assertions
# ---------------------------------------------------------------------------
def _dry_run() -> int:
    print("[dry-run] verifying Parseval W1/W2, P0-P7 weight/restore invariants, W3 additivity, and all-12 tap capture...", flush=True)
    torch.manual_seed(0)
    sess_records, _ = _load_bnci_sessions(subjects=(1, 2))
    p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=(8.0, 30.0), notches=())
    covs, _, y_c, s_c, _ = _build_bnci_covariances(sess_records, (8.0, 30.0), ())
    assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)

    # 1. W3 exact additive decomposition
    bp, _bv, id_err = _build_w3_band_patches(sess_records, regime="B0_native_0.5_45", max_trials=32)
    assert id_err < 1e-5, f"W3 additive err too large: {id_err}"
    print(f"  [W3-add] max_additive_err={id_err:.2e} PASS")

    # 2. Build hybrid test model & check Parseval W1/W2 + P0-P7 invariants + restoration
    cfg = EEGModelConfig(
        hidden_size=64, num_hidden_layers=6, num_attention_heads=4, intermediate_size=128,
        patch_len=128, stem_type="hybrid", layer_types=tuple(["t", "s"] * 3),
        use_spd=False, use_legendre=False, use_query_unification=False,
    )
    model = _disable_sparse(EEGNeoBERT(cfg).eval())
    w_step0 = model.stem.proj.weight.data.clone()
    w1_a = _parseval_weight_audit(w_step0.numpy())
    assert w1_a["parseval_one_sided"] and abs(sum(w1_a["freq_band_shares"].values()) - 1.0) < 1e-8
    print(f"  [W1-Parseval] E_iso={w1_a['e_iso']:.3f} PR={w1_a['participation_ratio']:.2f} edge={w1_a['edge_energy_share']*100:.1f}% PASS")

    # Spectral weight invariants
    w_p1 = _make_spectral_weight(w_step0, "P1_eq_gamma0", w_step0).numpy().astype(np.float64)
    sv1 = np.linalg.svd(w_p1, compute_uv=False)
    assert abs(sv1[0] / sv1[-1] - 1.0) < 1e-4 and abs(np.linalg.norm(w_p1) - np.linalg.norm(w_step0.numpy())) < 1e-4
    w_p3 = _make_spectral_weight(w_step0, "P3_cap_cond10", w_step0).numpy().astype(np.float64)
    sv3 = np.linalg.svd(w_p3, compute_uv=False)
    assert sv3[0] / sv3[-1] <= 10.0 + 1e-3
    w_p7 = _make_spectral_weight(w_step0, "P7_lin_dc_orth", w_step0).numpy().astype(np.float64)
    dc_err = float(np.max(np.abs(w_p7.sum(axis=1))))
    assert dc_err < 1e-4, f"P7 DC residual={dc_err}"
    print(f"  [P1/P3/P7] P1_cond={sv1[0]/sv1[-1]:.6f} P3_cond={sv3[0]/sv3[-1]:.3f} P7_dc_err={dc_err:.2e} PASS")

    # Restoration parity
    bt = torch.from_numpy(p[:4])
    bc = torch.from_numpy(c[:4])
    bv = torch.from_numpy(v[:4])
    with torch.inference_mode():
        ref_out = model(bt.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
        for sp in ("P1_eq_gamma0", "P5a_lin_gain5", "P6d_lin_only_rms", "P7_lin_dc_orth"):
            with _apply_p07_intervention(model, sp, w_step0=w_step0, valid_ref={"mask": bv}):
                _ = model(bt.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
        post_out = model(bt.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
    rest_w = float(torch.max(torch.abs(model.stem.proj.weight.data - w_step0)).item())
    rest_o = float(max(torch.max(torch.abs(a - b)).item() for a, b in zip(ref_out, post_out)))
    assert rest_w == 0.0 and rest_o == 0.0
    print(f"  [restore] weight_err={rest_w} fwd_err={rest_o} PASS")

    # W3 model + W3a patch-DFT + W3b analytical vs 64-phase MC + nonlinear perturbation checks
    w3m = _eval_w3_model(model, bp, torch.device("cpu"))
    assert np.isfinite(w3m["lin_cross_band_residual"])
    pd_dict, dft_err = _build_w3a_patch_dft(bp["full"])
    assert dft_err < 1e-5, f"W3a patch-DFT identity failed: {dft_err}"
    w3pd = _eval_w3_generic(model, pd_dict, [b[0] for b in FREQ_BANDS_HZ], torch.device("cpu"))
    assert np.isfinite(w3pd["lin_cross_band_residual"])
    print(f"  [W3a-DFT] dft_err={dft_err:.2e} cont_res={w3m['lin_cross_band_residual']*100:+.2f}% dft_res={w3pd['lin_cross_band_residual']*100:+.2f}% PASS")

    w_np = w_step0.numpy().astype(np.float64)
    ana = _w3b_analytical_gain(w_np, np.array([11.0], dtype=np.float64))
    t_idx = np.arange(128, dtype=np.float64)
    phs = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    mc_g = float(np.mean([np.sum((w_np @ np.sin(2.0 * np.pi * 11.0 * t_idx / 256.0 + ph)) ** 2) / np.sum(np.sin(2.0 * np.pi * 11.0 * t_idx / 256.0 + ph) ** 2) for ph in phs]))
    rel_err = abs(ana["gains"][0] - mc_g) / max(mc_g, 1e-12)
    assert rel_err < 1e-3, f"W3b analytical vs MC mismatch at 11Hz: {rel_err}"
    nl_res = _eval_w3b_nonlinear(model, bp["full"][:8], torch.device("cpu"), batch_size=8)
    for bname in ("proj", "conv_proj", "spec_proj", "hybrid_pre_ln", "hybrid_post_ln"):
        gv = nl_res["gains"]["11.0"][bname]
        assert np.isfinite(gv) and gv > 0.0, f"W3b nonlinear invalid {bname}: {gv}"
    print(f"  [W3b] 11Hz ana_vs_MC_rel={rel_err:.2e} n_grid={len(_w3b_freq_grid())} NL_11Hz_proj={nl_res['gains']['11.0']['proj']:.3f} PASS")

    # All-layer tap capture check
    t_names = ["stem_pre_norm", "stem_post_norm"] + [f"block_{i}_{lt}" for i, lt in enumerate(cfg.layer_types)] + ["final_norm"]
    def _tmap(st, cap):
        d = {"stem_pre_norm": cap["stem_pre_norm"], "stem_post_norm": cap["stem_post_norm"], "final_norm": st[len(cfg.layer_types)]}
        for i, lt in enumerate(cfg.layer_types):
            d[f"block_{i}_{lt}"] = st[i]
        return d
    vm, sd, gtc = _extract_taps_general(model, p[:16], c[:16], v[:16], ch_names, torch.device("cpu"), tap_map_fn=_tmap, tap_names=t_names, batch_size=16)
    assert len(gtc) == len(cfg.layer_types) + 3 and all(float(np.min(np.linalg.eigvalsh(gtc[k]))) > 0.0 for k in t_names)
    print(f"  [all-layer] captured {len(t_names)} taps (SPD verified) PASS")
    print("[dry-run] PASS", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--parts", type=str, default="w123,p07,all12")
    parser.add_argument("--tracks", type=str, default="B3_mi_8_30")
    parser.add_argument("--p07-specs", type=str, default="", help="Optional comma-separated subset of P07_SPECS.")
    parser.add_argument("--p07-models", type=str, default="", help="Optional comma-separated subset of P07_MODELS.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_DEFAULT)
    args = parser.parse_args()

    if args.dry_run:
        return _dry_run()

    parts = {x.strip().lower() for x in args.parts.split(",") if x.strip()}
    track_names = [t.strip() for t in args.tracks.split(",") if t.strip()]
    if args.p07_specs.strip():
        p07_specs = [x.strip() for x in args.p07_specs.split(",") if x.strip()]
        bad_specs = [x for x in p07_specs if x not in P07_SPECS]
        if bad_specs:
            raise ValueError(f"Unknown --p07-specs: {bad_specs}; allowed={list(P07_SPECS)}")
    else:
        p07_specs = list(P07_SPECS)
    if args.p07_models.strip():
        p07_models = [x.strip() for x in args.p07_models.split(",") if x.strip()]
        bad_models = [x for x in p07_models if x not in P07_MODELS]
        if bad_models:
            raise ValueError(f"Unknown --p07-models: {bad_models}; allowed={list(P07_MODELS)}")
    else:
        p07_models = list(P07_MODELS)
    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    sess_records, _ = _load_bnci_sessions()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.out_json.is_file():
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
    else:
        payload = {"schema": "neobrainbert-spectral-intervention/1", "tracks": {}}

    if "w123" in parts:
        if not (args.resume and "w12_milestones" in payload):
            payload["w12_milestones"] = _run_w12_milestones()
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[w12] computed Parseval W1/W2 across {len(payload['w12_milestones']['rows'])} checkpoints", flush=True)

        w3_out = payload.setdefault("w3_activation", {})
        for reg in ("B0_native_0.5_45", "raw_0.1_120"):
            reg_d = w3_out.setdefault(reg, {"max_additive_err": 0.0, "max_dft_err": 0.0, "models": {}, "patch_dft": {}})
            pending_m = [m for m in W3_MODELS if not (args.resume and m in reg_d["models"] and m in reg_d.setdefault("patch_dft", {}))]
            if not pending_m:
                continue
            bp, _bv, id_err = _build_w3_band_patches(sess_records, regime=reg, max_trials=576)
            pd_dict, dft_err = _build_w3a_patch_dft(bp["full"])
            reg_d["max_additive_err"] = id_err
            reg_d["max_dft_err"] = dft_err
            dft_keys = [b[0] for b in FREQ_BANDS_HZ]
            for mk in pending_m:
                mod = _load_core_model(mk, cfg, dev)
                reg_d["models"][mk] = _eval_w3_model(mod, bp, dev, batch_size=32)
                reg_d["patch_dft"][mk] = _eval_w3_generic(mod, pd_dict, dft_keys, dev, batch_size=32)
                _free_model(mod, dev)
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [W3a:{reg}] {mk:14s} cont_res={reg_d['models'][mk]['lin_cross_band_residual']*100:+.2f}% "
                    f"dft_res={reg_d['patch_dft'][mk]['lin_cross_band_residual']*100:+.2f}%",
                    flush=True,
                )
            del bp, pd_dict
            _clear_mps_cache(dev)

        w3b_out = payload.setdefault("w3b_sweep", {})
        if not (args.resume and "analytical_linear" in w3b_out):
            w3b_out["analytical_linear"] = _run_w3b_analytical_suite()
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[w3b] analytical sweep complete ({w3b_out['analytical_linear']['n_freqs']} freqs)", flush=True)
        nl_d = w3b_out.setdefault("nonlinear_branches", {})
        pending_nl = [m for m in W3_MODELS if not (args.resume and m in nl_d)]
        if pending_nl:
            bp_bg, _bv_bg, _ = _build_w3_band_patches(sess_records, regime="B0_native_0.5_45", max_trials=64)
            x_bg = bp_bg["full"]
            del bp_bg
            for mk in pending_nl:
                mod = _load_core_model(mk, cfg, dev)
                nl_d[mk] = _eval_w3b_nonlinear(mod, x_bg, dev, batch_size=16)
                _free_model(mod, dev)
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(f"  [W3b-NL] {mk:14s} done (11Hz proj={nl_d[mk]['gains']['11.0']['proj']:.3f})", flush=True)
            del x_bg
            _clear_mps_cache(dev)

    # Load paired Step 0 stem.proj.weight for P4a/P4b
    w_step0_cpu: Optional[torch.Tensor] = None
    if "p07" in parts:
        sd0 = load_file(str(PAYLOAD_DIR / "L1" / "T29_000000M" / "student.safetensors"))
        k0 = [k for k in sd0 if k.endswith("stem.proj.weight")][0]
        w_step0_cpu = sd0[k0].clone()
        del sd0

    for tn in track_names:
        if "p07" not in parts and "all12" not in parts:
            continue
        bp, nt = TRACK_SPECS[tn]
        p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=bp, notches=nt)
        covs, _, y_c, s_c, _ = _build_bnci_covariances(sess_records, bp, nt)
        assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)
        _d0b_raw, d0b_tc = _extract_d0b_raw_patch_grams(p, v)
        logv_d0b_tc = _spd_log_vec(d0b_tc.astype(np.float64)).astype(np.float64)
        del covs
        _clear_mps_cache(dev)

        td = payload.setdefault("tracks", {}).setdefault(tn, {"p07": {}, "all12": {}})

        if "p07" in parts:
            p07_d = td.setdefault("p07", {})
            mid_idx = max(0, (int(cfg.num_hidden_layers) // 2) - 1)
            post_idx = int(cfg.num_hidden_layers)
            t4 = ("stem_pre_norm", "stem_post_norm", "mid_pre_norm", "last_post_norm")
            def _tmap4(st, cap):
                return {"stem_pre_norm": cap["stem_pre_norm"], "stem_post_norm": cap["stem_post_norm"], "mid_pre_norm": st[mid_idx], "last_post_norm": st[post_idx]}

            for mk in p07_models:
                mk_d = p07_d.setdefault(mk, {})
                pending = [sp for sp in p07_specs if not (args.resume and sp in mk_d)]
                if not pending:
                    continue
                mod = _load_core_model(mk, cfg, dev)
                for sp in pending:
                    tm = time.perf_counter()
                    vref: Dict[str, Optional[torch.Tensor]] = {"mask": None}
                    with _apply_p07_intervention(mod, sp, w_step0=w_step0_cpu, valid_ref=vref):
                        vm_d, sd_d, gtc_d = _extract_taps_general(mod, p, c, v, ch_names, dev, tap_map_fn=_tmap4, tap_names=t4, valid_ref=vref, batch_size=args.batch_size)
                    sim_d = {t: _matrix_similarity(gtc_d[t], d0b_tc, logv_b=logv_d0b_tc) for t in t4}
                    prb_d = {t: _eval_4_readouts(vm_d[t], sd_d[t], gtc_d[t], y, subjs, sess_arr, dev) for t in t4}
                    mk_d[sp] = {"posthoc_counterfactual_intervention": sp != "P0_orig", "similarity": sim_d, "probes": prb_d}
                    del vm_d, sd_d, gtc_d
                    _clear_mps_cache(dev)
                    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    em = prb_d["mid_pre_norm"]["2cls"]
                    print(
                        f"  [P07:{tn}] {mk:13s} {sp:22s} ({time.perf_counter()-tm:5.1f}s) | "
                        f"post={sim_d['stem_post_norm']['frob_cos']['mean']:.3f} mid={sim_d['mid_pre_norm']['frob_cos']['mean']:.3f} | "
                        f"2cls R0={em['R0_valid_mean']['loso_ba']*100:.1f} R2={em['R2_mean_std']['loso_ba']*100:.1f} R6={em['R6_latent_csp_lda']['loso_ba']*100:.1f}",
                        flush=True,
                    )
                _free_model(mod, dev)

        if "all12" in parts:
            a12_d = td.setdefault("all12", {})
            tap_meta = [("stem_pre_norm", "stem"), ("stem_post_norm", "stem")] + [(f"block_{i}_{lt}", lt) for i, lt in enumerate(cfg.layer_types)] + [("final_norm", "norm")]
            tap_names = [t for t, _ in tap_meta]
            def _tmap_all(st, cap):
                d = {"stem_pre_norm": cap["stem_pre_norm"], "stem_post_norm": cap["stem_post_norm"], "final_norm": st[len(cfg.layer_types)]}
                for i, lt in enumerate(cfg.layer_types):
                    d[f"block_{i}_{lt}"] = st[i]
                return d

            for mk in ("T29_000000M", *MODEL_ORDER):
                if args.resume and mk in a12_d:
                    continue
                tm = time.perf_counter()
                mod = _load_core_model(mk, cfg, dev)
                vm_d, sd_d, gtc_d = _extract_taps_general(mod, p, c, v, ch_names, dev, tap_map_fn=_tmap_all, tap_names=tap_names, batch_size=args.batch_size)
                _free_model(mod, dev)
                t_out: Dict[str, Any] = {}
                for tname in tap_names:
                    t_out[tname] = {
                        "similarity": _matrix_similarity(gtc_d[tname], d0b_tc, logv_b=logv_d0b_tc),
                        "eff_rank": _gram_effective_rank(gtc_d[tname]),
                        "probes": _eval_4_readouts(vm_d[tname], sd_d[tname], gtc_d[tname], y, subjs, sess_arr, dev),
                    }
                a12_d[mk] = {"tap_meta": tap_meta, "taps": t_out}
                del vm_d, sd_d, gtc_d
                _clear_mps_cache(dev)
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(f"  [ALL12:{tn}] {mk:14s} ({time.perf_counter()-tm:5.1f}s) done", flush=True)

        del p, c, v, d0b_tc, logv_d0b_tc
        _clear_mps_cache(dev)

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] wrote {args.out_json} and {args.out_md} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
