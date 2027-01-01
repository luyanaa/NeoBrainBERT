#!/usr/bin/env python3
"""Zero-retraining PatchStem Mechanism Decomposition (Parts 1, 2, 3).

Part 1: Exact branch Gram + algebraic cross-term decomposition + W^T W audit
  For H_pre = H_L + H_C + H_S, computes unregularized valid-channel-isolated
  G_ij = (1/(T*D)) sum_{t,d} H_{i,t,c,d} H_{j,t,c',d} so:
      G_H = sum_i G_ii + sum_{i!=j} G_ij
  plus regularized branch/sum pre-LN/post-LN Gram similarities, branch RMS
  shares, and PatchStem.proj W^T W (singular values, cond, erank, E_iso, and
  right-singular-vector frequency-band energy share at fs=256 Hz).

Part 2: All 8 post-hoc counterfactual branch combinations (2^3 = 8)
  LCS_hybrid, LC_no_spec, LS_no_conv, L_only, CS_no_lin, C_only, S_only,
  Zero_diag under BOTH raw_scale and per-trial RMS-matched pre-LN scale across
  stem_pre_norm, stem_post_norm, mid_pre_norm, last_post_norm (R0/R2/R5b/R6
  + Gram frob/offdiag cosine). Strictly tagged as post-hoc counterfactual
  interventions — NEVER ranked fairly as architectural comparisons.

Part 3: All unique 29M L1 milestones trajectory (T29_000000M -> final_L1)
  SHA256-deduplicated trajectory tracking W^T W isotropy, branch RMS ratios,
  cross-term energy ratio, Linear/Sum/Mid Gram similarities, and R0/R2/R5b/R6
  (BA + delta vs T29_000000M and vs Random_3seed) alongside val/loss metrics.

Supports --parts 1,2,3 and --resume for safe single-model-at-a-time execution
within 8 GB Mac unified memory.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.metrics import balanced_accuracy_score
from torch.nn import functional as F

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import _pool_state, _strip_trunk_prefix
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse, _load_configs
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    BUNDLE_DIR,
    RANDOM_KEYS,
    _build_bnci_track_inputs,
    _load_bnci_sessions,
)
from scripts.ablation_5m.eval_bnci_baselines_and_efficiency import _build_bnci_covariances
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import _free_model, _load_one_29m_model
from scripts.ablation_5m.eval_covariance_depth_decomp import (
    TRACK_SPECS,
    _clear_mps_cache,
    _extract_d0b_raw_patch_grams,
    _gram_effective_rank,
    _matrix_similarity,
    _token_rms_stats,
)
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import (
    GRAM_EPS,
    GRAM_SHRINK,
    _batch_gram_np,
    _fit_predict_csp_scores,
    _nested_ncg_with_oof,
    _spd_log_vec,
)

PAYLOAD_DIR = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload"
OUT_JSON_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "patchstem_decomp.json"
OUT_MD_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "PATCHSTEM_DECOMP.md"

BRANCH_KEYS: Tuple[str, ...] = ("L", "C", "S")
CORE_MODELS: Tuple[str, ...] = ("T29_000000M", "random_42", "random_43", "random_44", "c5", "final_student", "final_ema")
COMBOS_8: Tuple[Tuple[str, bool, bool, bool], ...] = (
    ("LCS_hybrid", True, True, True),
    ("LC_no_spec", True, True, False),
    ("LS_no_conv", True, False, True),
    ("L_only", True, False, False),
    ("CS_no_lin", False, True, True),
    ("C_only", False, True, False),
    ("S_only", False, False, True),
    ("Zero_diag", False, False, False),
)
PROBE_READOUTS: Tuple[str, ...] = ("R0_valid_mean", "R2_mean_std", "R5b_log_gram_tcent", "R6_latent_csp_lda")
FREQ_BANDS_HZ: Tuple[Tuple[str, float, float], ...] = (
    ("dc_0Hz", 0.0, 0.5),
    ("slow_2Hz", 0.5, 4.0),
    ("theta_4_6Hz", 4.0, 8.0),
    ("mu_8_12Hz", 8.0, 13.0),
    ("beta_14_28Hz", 13.0, 30.0),
    ("lgam_30_44Hz", 30.0, 45.0),
    ("high_46_128Hz", 45.0, 128.01),
)


# ---------------------------------------------------------------------------
# Weight loader & milestone discovery (SHA256-deduplicated)
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_weight_file_model(weight_path: Path, cfg: EEGModelConfig, dev: torch.device) -> torch.nn.Module:
    model = EEGNeoBERT(cfg)
    state = _strip_trunk_prefix(load_file(str(weight_path)))
    model.load_state_dict(state, strict=True)
    model = model.to(dev)
    model.eval()
    return _disable_sparse(model)


def _load_core_model(mname: str, cfg: EEGModelConfig, dev: torch.device) -> torch.nn.Module:
    if mname == "T29_000000M":
        return _load_weight_file_model(PAYLOAD_DIR / "L1" / "T29_000000M" / "student.safetensors", cfg, dev)
    return _load_one_29m_model(mname, cfg, dev)


def _discover_unique_milestones() -> List[Dict[str, Any]]:
    candidates: List[Tuple[str, Path]] = []
    l1_root = PAYLOAD_DIR / "L1"
    if l1_root.is_dir():
        for d in sorted(l1_root.iterdir()):
            sf = d / "student.safetensors"
            if d.is_dir() and sf.is_file():
                candidates.append((d.name, sf))
    c5_sf = PAYLOAD_DIR / "C5" / "student.safetensors"
    if c5_sf.is_file():
        candidates.append(("C5", c5_sf))
    fin_sf = PAYLOAD_DIR / "final_L1" / "student.safetensors"
    if fin_sf.is_file():
        candidates.append(("final_L1", fin_sf))

    seen_sha: Dict[str, str] = {}
    records: List[Dict[str, Any]] = []
    for label, sf in candidates:
        sha = _sha256_file(sf)
        if sha in seen_sha:
            continue
        seen_sha[sha] = label
        mp = sf.parent / "metrics.json"
        lp = sf.parent / "lineage.json"
        m = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        lin = json.loads(lp.read_text(encoding="utf-8")) if lp.is_file() else {}
        ev = m.get("last_eval_metrics") or {}
        step = m.get("step", lin.get("step"))
        valid_tok = m.get("valid_tokens")
        fresh_tok = m.get("fresh_valid_tokens")
        records.append(
            {
                "label": label,
                "path": str(sf),
                "sha256_12": sha[:12],
                "step": int(step) if step is not None else None,
                "valid_tokens": int(valid_tok) if valid_tok is not None else None,
                "fresh_valid_tokens": int(fresh_tok) if fresh_tok is not None else None,
                "generation": m.get("generation", lin.get("generation")),
                "val_loss": ev.get("val/loss"),
                "val_jepa_loss": ev.get("val/jepa_loss"),
                "val_repr_eff_rank": ev.get("val/repr_eff_rank"),
                "val_sigreg_loss": ev.get("val/sigreg_loss"),
            }
        )
    records.sort(key=lambda r: (r["step"] if r["step"] is not None else 10**9, r["valid_tokens"] if r["valid_tokens"] is not None else 10**9, r["label"]))
    return records


# ---------------------------------------------------------------------------
# W^T W isotropy & right-singular-vector frequency-band energy share
# ---------------------------------------------------------------------------
def _audit_proj_wtw(weight_t: torch.Tensor, fs: float = 256.0) -> Dict[str, Any]:
    """Audit PyTorch nn.Linear weight W in R^{D x P} via W^T W and SVD."""
    w = weight_t.detach().float().cpu().numpy().astype(np.float64)
    d_dim, p_dim = w.shape
    g = w.T @ w
    alpha = float(np.trace(g) / max(p_dim, 1))
    alpha_eye = alpha * np.eye(p_dim, dtype=np.float64)
    denom = max(float(np.linalg.norm(alpha_eye, "fro")), 1e-12)
    e_iso = float(np.linalg.norm(g - alpha_eye, "fro") / denom)

    _u, sv, vt = np.linalg.svd(w, full_matrices=False)
    ev = np.maximum(sv ** 2, 0.0)
    ev_sum = max(float(ev.sum()), 1e-12)
    prob = ev / ev_sum
    erank = float(np.exp(-np.sum(np.where(prob > 1e-12, prob * np.log(np.maximum(prob, 1e-12)), 0.0))))

    # Exact Parseval one-sided power spectrum of right singular vectors V^T weighted by sigma_k^2
    freqs = np.fft.rfftfreq(p_dim, d=1.0 / fs)
    vf = np.fft.rfft(vt, axis=-1, norm="ortho")
    pwr = np.abs(vf) ** 2
    if p_dim % 2 == 0:
        pwr[:, 1:-1] *= 2.0
    else:
        pwr[:, 1:] *= 2.0
    weighted = (sv[:, None] ** 2 * pwr).sum(axis=0)
    np.testing.assert_allclose(weighted.sum(), float(np.sum(sv ** 2)), rtol=1e-8, atol=1e-10)
    tot_w = max(float(weighted.sum()), 1e-12)
    band_shares: Dict[str, float] = {}
    for bname, f0, f1 in FREQ_BANDS_HZ:
        mk = (freqs >= f0) & (freqs < f1)
        band_shares[bname] = float(weighted[mk].sum() / tot_w) if bool(mk.any()) else 0.0

    pr = float(p_dim / (1.0 + e_iso ** 2))
    top1_share = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-12))

    return {
        "shape": [int(d_dim), int(p_dim)],
        "frob_norm": float(np.linalg.norm(w, "fro")),
        "alpha": alpha,
        "e_iso": e_iso,
        "participation_ratio": pr,
        "top1_energy_share": top1_share,
        "sv_min": float(sv[-1]),
        "sv_p10": float(np.quantile(sv, 0.10)),
        "sv_median": float(np.quantile(sv, 0.50)),
        "sv_p90": float(np.quantile(sv, 0.90)),
        "sv_max": float(sv[0]),
        "cond": float(sv[0] / max(sv[-1], 1e-12)),
        "erank": erank,
        "freq_band_shares": band_shares,
        "parseval_one_sided": True,
    }


# ---------------------------------------------------------------------------
# Exact algebraic branch Gram & cross-term decomposition
# ---------------------------------------------------------------------------
def _batch_exact_branch_decomp_np(
    hb_np: Dict[str, np.ndarray],
    v_np: np.ndarray,
    center_time: bool,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute exact unregularized G_sum and algebraic self/cross Frobenius norms.

    hb_np maps 'L', 'C', 'S' -> (B, T, C, D). Guarantees:
        G_sum == (G_LL + G_CC + G_SS) + sum_{i!=j} G_ij
    exactly on valid channels (invalid channels strictly 0.0).
    """
    present = [k for k in BRANCH_KEYS if k in hb_np]
    sample = hb_np[present[0]]
    bs, t_n, c_n, d_n = sample.shape
    scale = 1.0 / float(t_n * d_n)
    g_sum_out = np.zeros((bs, c_n, c_n), dtype=np.float64)

    alg_err = 0.0
    self_frob_l, cross_frob_l, sum_frob_l = [], [], []
    c2s_l, c2self_l = [], []
    pair_energy: Dict[str, List[float]] = {"LC": [], "LS": [], "CS": []}
    pair_ratio: Dict[str, List[float]] = {"LC": [], "LS": [], "CS": []}

    for b in range(bs):
        vb = v_np[b]
        ok_idx = np.where(vb.any(axis=0))[0]
        n_ok = int(ok_idx.size)
        if n_ok == 0:
            continue
        sub_v = vb[:, ok_idx].astype(np.float64)
        cnt_t = np.maximum(sub_v.sum(axis=0, keepdims=True), 1.0)[:, :, None]
        hm: Dict[str, np.ndarray] = {}
        for k in present:
            sh = hb_np[k][b][:, ok_idx, :].astype(np.float64) * sub_v[:, :, None]
            if center_time:
                mean_t = sh.sum(axis=0, keepdims=True) / cnt_t
                sh = (sh - mean_t) * sub_v[:, :, None]
            hm[k] = np.transpose(sh, (1, 0, 2)).reshape(n_ok, t_n * d_n)

        h_tot = sum(hm[k] for k in present)
        g_tot = (h_tot @ h_tot.T) * scale
        g_self = np.zeros((n_ok, n_ok), dtype=np.float64)
        g_cross = np.zeros((n_ok, n_ok), dtype=np.float64)
        for i, ki in enumerate(present):
            g_self += (hm[ki] @ hm[ki].T) * scale
            for j in range(i + 1, len(present)):
                kj = present[j]
                gij = (hm[ki] @ hm[kj].T) * scale
                gsym = gij + gij.T
                g_cross += gsym
                pk = f"{ki}{kj}"
                if pk in pair_energy:
                    ef = float(np.linalg.norm(gsym, "fro"))
                    pair_energy[pk].append(ef)
                    pair_ratio[pk].append(ef / max(float(np.linalg.norm(g_tot, "fro")), 1e-12))

        err = float(np.max(np.abs(g_tot - (g_self + g_cross))))
        alg_err = max(alg_err, err)

        f_tot = float(np.linalg.norm(g_tot, "fro"))
        f_self = float(np.linalg.norm(g_self, "fro"))
        f_cross = float(np.linalg.norm(g_cross, "fro"))
        sum_frob_l.append(f_tot)
        self_frob_l.append(f_self)
        cross_frob_l.append(f_cross)
        c2s_l.append(f_cross / max(f_tot, 1e-12))
        c2self_l.append(f_cross / max(f_self, 1e-12))

        g_full = np.zeros((c_n, c_n), dtype=np.float64)
        g_full[np.ix_(ok_idx, ok_idx)] = g_tot
        g_sum_out[b] = g_full

    stats: Dict[str, float] = {
        "max_algebraic_err": alg_err,
        "sum_frob_mean": float(np.mean(sum_frob_l)) if sum_frob_l else 0.0,
        "self_frob_mean": float(np.mean(self_frob_l)) if self_frob_l else 0.0,
        "cross_frob_mean": float(np.mean(cross_frob_l)) if cross_frob_l else 0.0,
        "cross_to_sum_ratio": float(np.mean(c2s_l)) if c2s_l else 0.0,
        "cross_to_self_ratio": float(np.mean(c2self_l)) if c2self_l else 0.0,
    }
    for pk in ("LC", "LS", "CS"):
        stats[f"cross_{pk}_frob"] = float(np.mean(pair_energy[pk])) if pair_energy[pk] else 0.0
        stats[f"cross_{pk}_to_sum"] = float(np.mean(pair_ratio[pk])) if pair_ratio[pk] else 0.0
    return g_sum_out, stats


def _extract_part1_and_probes(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    *,
    want_probes_taps: Sequence[str] = ("stem_post_norm", "mid_pre_norm"),
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Single-pass extraction of branch Grams, cross-terms, pre/post-LN, and mid taps."""
    n, _, c_n, _ = patches.shape
    h_dim = int(model.config.hidden_size)
    mid_idx = max(0, (int(model.config.num_hidden_layers) // 2) - 1)
    has_conv = getattr(model.stem, "conv_proj", None) is not None
    has_spec = getattr(model.stem, "spec_proj", None) is not None
    present = ["L"] + (["C"] if has_conv else []) + (["S"] if has_spec else [])

    # Store regularized Grams for similarity + exact cross-term running means
    br_g_raw = {b: np.empty((n, c_n, c_n), dtype=np.float32) for b in present}
    br_g_tc = {b: np.empty((n, c_n, c_n), dtype=np.float32) for b in present}
    br_rms_sum = {b: 0.0 for b in present}
    br_rms_min = {b: float("inf") for b in present}

    tap_names = ("stem_pre_norm", "stem_post_norm", "mid_pre_norm")
    t_g_raw = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in tap_names}
    t_g_tc = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in tap_names}
    probe_vm = {t: np.empty((n, h_dim), dtype=np.float32) for t in want_probes_taps}
    probe_sd = {t: np.empty((n, h_dim), dtype=np.float32) for t in want_probes_taps}
    rms_cnt = 0

    ct_raw_acc: Dict[str, float] = {}
    ct_tc_acc: Dict[str, float] = {}
    ct_raw_err = 0.0
    ct_tc_err = 0.0
    n_batches_w = 0

    cap: Dict[str, torch.Tensor] = {}
    hooks = [
        model.stem.norm.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("stem_pre_norm", inp[0].detach())),
        model.stem.register_forward_hook(lambda _m, _i, out: cap.__setitem__("stem_post_norm", out.detach())),
        model.stem.proj.register_forward_hook(lambda _m, _i, out: cap.__setitem__("L", out.detach())),
    ]
    if has_conv:
        hooks.append(model.stem.conv_proj.register_forward_hook(lambda _m, _i, out: cap.__setitem__("C", out.detach())))
    if has_spec:
        hooks.append(model.stem.spec_proj.register_forward_hook(lambda _m, _i, out: cap.__setitem__("S", out.detach())))

    try:
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                bp = torch.from_numpy(patches[start:end]).to(dev)
                bc = torch.from_numpy(coords[start:end]).to(dev)
                bv = torch.from_numpy(valid[start:end]).to(dev)
                bs, tn, cn, pl = bp.shape
                st = model(
                    bp.reshape(bs, tn * cn, pl),
                    coords=bc.reshape(bs, tn * cn, 4),
                    mask=None,
                    valid=bv.reshape(bs, tn * cn),
                    grid=(tn, cn),
                )
                bv_np = valid[start:end]
                vf = bv_np.astype(np.float64)[..., None]
                cnt_all = np.maximum(vf.sum(axis=(1, 2), keepdims=True), 1.0)
                rms_cnt += int(np.sum(bv_np))

                hb_np: Dict[str, np.ndarray] = {}
                for b in present:
                    arr = cap[b].float().reshape(bs, tn, cn, h_dim).cpu().numpy()
                    hb_np[b] = arr
                    gr, _ = _batch_gram_np(arr, bv_np, center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    gt, _ = _batch_gram_np(arr, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    br_g_raw[b][start:end] = gr.astype(np.float32)
                    br_g_tc[b][start:end] = gt.astype(np.float32)
                    rs, rmin = _token_rms_stats(arr, bv_np)
                    br_rms_sum[b] += rs
                    br_rms_min[b] = min(br_rms_min[b], rmin)

                _, ct_r = _batch_exact_branch_decomp_np(hb_np, bv_np, center_time=False)
                _, ct_t = _batch_exact_branch_decomp_np(hb_np, bv_np, center_time=True)
                ct_raw_err = max(ct_raw_err, ct_r["max_algebraic_err"])
                ct_tc_err = max(ct_tc_err, ct_t["max_algebraic_err"])
                n_batches_w += bs
                for k, val in ct_r.items():
                    if k != "max_algebraic_err":
                        ct_raw_acc[k] = ct_raw_acc.get(k, 0.0) + val * bs
                for k, val in ct_t.items():
                    if k != "max_algebraic_err":
                        ct_tc_acc[k] = ct_tc_acc.get(k, 0.0) + val * bs

                tap_tensors = {
                    "stem_pre_norm": cap["stem_pre_norm"].float(),
                    "stem_post_norm": cap["stem_post_norm"].float(),
                    "mid_pre_norm": st[mid_idx].float(),
                }
                for tname in tap_names:
                    ht = tap_tensors[tname]
                    h4_np = ht.reshape(bs, tn, cn, h_dim).cpu().numpy()
                    gr, _ = _batch_gram_np(h4_np, bv_np, center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    gt, _ = _batch_gram_np(h4_np, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    t_g_raw[tname][start:end] = gr.astype(np.float32)
                    t_g_tc[tname][start:end] = gt.astype(np.float32)
                    if tname in want_probes_taps:
                        vm = _pool_state(ht, bv, tn, cn, "valid_mean", ch_names).cpu().numpy()
                        mu_all = (h4_np * vf).sum(axis=(1, 2), keepdims=True) / cnt_all
                        var_all = ((h4_np - mu_all) ** 2 * vf).sum(axis=(1, 2)) / cnt_all[:, 0, 0, :]
                        probe_vm[tname][start:end] = vm
                        probe_sd[tname][start:end] = np.sqrt(np.maximum(var_all, 0.0)).astype(np.float32)
                del st
                cap.clear()
    finally:
        for h in hooks:
            h.remove()

    denom_w = max(n_batches_w, 1)
    ct_raw_mean = {k: v / denom_w for k, v in ct_raw_acc.items()}
    ct_raw_mean["max_algebraic_err"] = ct_raw_err
    ct_tc_mean = {k: v / denom_w for k, v in ct_tc_acc.items()}
    ct_tc_mean["max_algebraic_err"] = ct_tc_err

    branch_rms = {
        b: {
            "mean_rms": br_rms_sum[b] / max(rms_cnt, 1),
            "min_rms": 0.0 if not np.isfinite(br_rms_min[b]) else br_rms_min[b],
        }
        for b in present
    }
    return {
        "present_branches": present,
        "branch_rms": branch_rms,
        "br_g_raw": br_g_raw,
        "br_g_tc": br_g_tc,
        "t_g_raw": t_g_raw,
        "t_g_tc": t_g_tc,
        "probe_vm": probe_vm,
        "probe_sd": probe_sd,
        "cross_terms_raw": ct_raw_mean,
        "cross_terms_tcent": ct_tc_mean,
    }


def _summarize_part1_metrics(ext: Dict[str, Any], wtw: Dict[str, Any], refs: Dict[str, Any]) -> Dict[str, Any]:
    present = ext["present_branches"]
    tot_rms = max(sum(ext["branch_rms"][b]["mean_rms"] for b in present), 1e-12)
    l_rms = max(ext["branch_rms"]["L"]["mean_rms"], 1e-12)
    branches_out: Dict[str, Any] = {}
    for b in present:
        mrms = ext["branch_rms"][b]["mean_rms"]
        branches_out[b] = {
            "token_rms": ext["branch_rms"][b],
            "rms_share": mrms / tot_rms,
            "rms_ratio_to_linear": mrms / l_rms,
            "sim_raw_vs_D0b_raw": _matrix_similarity(ext["br_g_raw"][b], refs["d0b_raw"], logv_b=refs["logv_d0b_raw"]),
            "sim_tcent_vs_D0b_tcent": _matrix_similarity(ext["br_g_tc"][b], refs["d0b_tcent"], logv_b=refs["logv_d0b_tcent"]),
            "sim_raw_vs_D0a_oas": _matrix_similarity(ext["br_g_raw"][b], refs["d0a_oas"], logv_b=refs["logv_d0a"]),
            "eff_rank_raw": _gram_effective_rank(ext["br_g_raw"][b]),
        }
    taps_out: Dict[str, Any] = {}
    for tname in ("stem_pre_norm", "stem_post_norm", "mid_pre_norm"):
        taps_out[tname] = {
            "sim_raw_vs_D0b_raw": _matrix_similarity(ext["t_g_raw"][tname], refs["d0b_raw"], logv_b=refs["logv_d0b_raw"]),
            "sim_tcent_vs_D0b_tcent": _matrix_similarity(ext["t_g_tc"][tname], refs["d0b_tcent"], logv_b=refs["logv_d0b_tcent"]),
            "eff_rank_tcent": _gram_effective_rank(ext["t_g_tc"][tname]),
        }
    return {
        "wtw": wtw,
        "branches": branches_out,
        "taps": taps_out,
        "cross_terms_raw": ext["cross_terms_raw"],
        "cross_terms_tcent": ext["cross_terms_tcent"],
    }


# ---------------------------------------------------------------------------
# Probe evaluation helper (R0, R2, R5b, R6 — 4cls & 2cls, LOSO & T->E)
# ---------------------------------------------------------------------------
def _eval_4_readouts(
    vm: np.ndarray,
    sd: np.ndarray,
    g_tc: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    dev: torch.device,
) -> Dict[str, Any]:
    r2_all = np.concatenate([vm, sd], axis=1)
    r5_all = _spd_log_vec(g_tc.astype(np.float64)).astype(np.float32)
    uniq_s = sorted(np.unique(subjs).tolist())
    out: Dict[str, Any] = {}
    for task_tag, mask, n_cls in (("4cls", None, 4), ("2cls", y <= 1, 2)):
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions
        gm = g_tc[mask].astype(np.float64) if mask is not None else g_tc.astype(np.float64)
        trs = np.maximum(np.trace(gm, axis1=1, axis2=2), 1e-12)
        g_tn = gm / trs[:, None, None]
        feat_map = {
            "R0_valid_mean": vm[mask] if mask is not None else vm,
            "R2_mean_std": r2_all[mask] if mask is not None else r2_all,
            "R5b_log_gram_tcent": r5_all[mask] if mask is not None else r5_all,
        }
        t_out: Dict[str, Any] = {}
        for rk in PROBE_READOUTS:
            loso_s, te_s = {}, {}
            if rk == "R6_latent_csp_lda":
                for s in uniq_s:
                    te = sm == s
                    tr = ~te
                    p6, _, _ = _fit_predict_csp_scores(gm[tr], g_tn[tr], ym[tr], gm[te], n_cls)
                    loso_s[s] = float(balanced_accuracy_score(ym[te], p6))
                    tr_t = (sm == s) & (ssm == "T")
                    te_e = (sm == s) & (ssm == "E")
                    p6t, _, _ = _fit_predict_csp_scores(gm[tr_t], g_tn[tr_t], ym[tr_t], gm[te_e], n_cls)
                    te_s[s] = float(balanced_accuracy_score(ym[te_e], p6t))
            else:
                xm = feat_map[rk]
                for s in uniq_s:
                    te = sm == s
                    tr = ~te
                    pr, _, _, _ = _nested_ncg_with_oof(xm[tr], ym[tr], sm[tr], xm[te], n_cls, dev)
                    loso_s[s] = float(balanced_accuracy_score(ym[te], pr))
                    tr_t = (sm == s) & (ssm == "T")
                    te_e = (sm == s) & (ssm == "E")
                    prt, _, _, _ = _nested_ncg_with_oof(xm[tr_t], ym[tr_t], None, xm[te_e], n_cls, dev)
                    te_s[s] = float(balanced_accuracy_score(ym[te_e], prt))
            t_out[rk] = {
                "loso_ba": float(np.mean(list(loso_s.values()))),
                "te_ba": float(np.mean(list(te_s.values()))),
                "per_subject_loso": loso_s,
                "per_subject_te": te_s,
            }
        out[task_tag] = t_out
    return out


# ---------------------------------------------------------------------------
# Part 2: Non-destructive 8-combo PatchStem counterfactual context manager
# ---------------------------------------------------------------------------
@contextmanager
def _patch_stem_branches(
    model: torch.nn.Module,
    use_lin: bool,
    use_conv: bool,
    use_spec: bool,
    *,
    match_rms: bool = False,
    valid_ref: Optional[Dict[str, Optional[torch.Tensor]]] = None,
) -> Iterator[None]:
    """Temporarily replace model.stem.forward to ablate (L, C, S) branches; restore cleanly."""
    stem = model.stem
    had_attr = "forward" in stem.__dict__
    prev = stem.__dict__.get("forward")

    def _custom_stem_forward(tokens: torch.Tensor, grid: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        batch, num_tokens, patch = tokens.shape
        if stem.spd is not None:
            if grid is None:
                raise ValueError("grid=(time_windows, channels) is required for SPD")
            times, channels = grid
            tokens = stem.spd(tokens.reshape(batch, times, channels, patch), grid).reshape(batch, num_tokens, patch)
        if stem.patch_norm:
            tokens = F.layer_norm(tokens, (patch,))

        h_l = stem.proj(tokens)
        h_c: Optional[torch.Tensor] = None
        if stem.conv_branches is not None:
            x = tokens.reshape(batch * num_tokens, 1, patch)
            pooled = []
            for branch in stem.conv_branches:
                feat = F.gelu(branch(x))
                pooled.append(feat.mean(dim=-1))
                pooled.append(feat.amax(dim=-1))
            conv_feat = torch.cat(pooled, dim=-1).reshape(batch, num_tokens, -1)
            h_c = stem.conv_proj(conv_feat)
        h_s: Optional[torch.Tensor] = None
        if stem.spec_proj is not None:
            spec = torch.log1p(torch.fft.rfft(tokens.float(), dim=-1).abs()).to(tokens.dtype)
            h_s = stem.spec_proj(stem.spec_norm(spec))

        h_full = h_l
        if h_c is not None:
            h_full = h_full + h_c
        if h_s is not None:
            h_full = h_full + h_s

        h_kept = torch.zeros_like(h_full)
        if use_lin:
            h_kept = h_kept + h_l
        if use_conv and h_c is not None:
            h_kept = h_kept + h_c
        if use_spec and h_s is not None:
            h_kept = h_kept + h_s

        if match_rms and (use_lin or (use_conv and h_c is not None) or (use_spec and h_s is not None)):
            vmask = None if valid_ref is None else valid_ref.get("mask")
            if vmask is None:
                vf = (tokens.abs().sum(dim=-1, keepdim=True) > 0).to(torch.float32)
            else:
                vf = vmask.reshape(batch, num_tokens, 1).to(torch.float32)
            denom = (vf.sum(dim=(1, 2), keepdim=True) * float(h_full.shape[-1])).clamp_min(1.0)
            rms_full = torch.sqrt((h_full.float().pow(2) * vf).sum(dim=(1, 2), keepdim=True) / denom)
            rms_kept = torch.sqrt((h_kept.float().pow(2) * vf).sum(dim=(1, 2), keepdim=True) / denom).clamp_min(1e-12)
            h_kept = (h_kept.float() * (rms_full / rms_kept)).to(h_full.dtype)

        return stem.dropout(stem.norm(h_kept))

    stem.forward = _custom_stem_forward
    try:
        yield
    finally:
        if had_attr:
            stem.__dict__["forward"] = prev
        else:
            stem.__dict__.pop("forward", None)


def _extract_combo_taps(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    *,
    use_lin: bool,
    use_conv: bool,
    use_spec: bool,
    match_rms: bool,
    batch_size: int = 16,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    n, _, c_n, _ = patches.shape
    h_dim = int(model.config.hidden_size)
    num_layers = int(model.config.num_hidden_layers)
    mid_idx = max(0, (num_layers // 2) - 1)
    post_idx = num_layers
    taps = ("stem_pre_norm", "stem_post_norm", "mid_pre_norm", "last_post_norm")

    vm_d = {t: np.empty((n, h_dim), dtype=np.float32) for t in taps}
    sd_d = {t: np.empty((n, h_dim), dtype=np.float32) for t in taps}
    g_raw_d = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in taps}
    g_tc_d = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in taps}
    rms_sum = {t: 0.0 for t in taps}
    rms_min = {t: float("inf") for t in taps}
    rms_cnt = 0

    cap: Dict[str, torch.Tensor] = {}
    valid_ref: Dict[str, Optional[torch.Tensor]] = {"mask": None}
    h_pre = model.stem.norm.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("stem_pre_norm", inp[0].detach()))
    h_post = model.stem.register_forward_hook(lambda _m, _i, out: cap.__setitem__("stem_post_norm", out.detach()))
    try:
        with _patch_stem_branches(model, use_lin, use_conv, use_spec, match_rms=match_rms, valid_ref=valid_ref), torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                bp = torch.from_numpy(patches[start:end]).to(dev)
                bc = torch.from_numpy(coords[start:end]).to(dev)
                bv = torch.from_numpy(valid[start:end]).to(dev)
                bs, tn, cn, pl = bp.shape
                valid_ref["mask"] = bv
                st = model(
                    bp.reshape(bs, tn * cn, pl),
                    coords=bc.reshape(bs, tn * cn, 4),
                    mask=None,
                    valid=bv.reshape(bs, tn * cn),
                    grid=(tn, cn),
                )
                bv_np = valid[start:end]
                vf = bv_np.astype(np.float64)[..., None]
                cnt_all = np.maximum(vf.sum(axis=(1, 2), keepdims=True), 1.0)
                rms_cnt += int(np.sum(bv_np))

                tap_tensors = {
                    "stem_pre_norm": cap["stem_pre_norm"].float(),
                    "stem_post_norm": cap["stem_post_norm"].float(),
                    "mid_pre_norm": st[mid_idx].float(),
                    "last_post_norm": st[post_idx].float(),
                }
                for tname in taps:
                    ht = tap_tensors[tname]
                    vm_d[tname][start:end] = _pool_state(ht, bv, tn, cn, "valid_mean", ch_names).cpu().numpy()
                    h4_np = ht.reshape(bs, tn, cn, h_dim).cpu().numpy()
                    mu_all = (h4_np * vf).sum(axis=(1, 2), keepdims=True) / cnt_all
                    var_all = ((h4_np - mu_all) ** 2 * vf).sum(axis=(1, 2)) / cnt_all[:, 0, 0, :]
                    sd_d[tname][start:end] = np.sqrt(np.maximum(var_all, 0.0)).astype(np.float32)
                    gr, _ = _batch_gram_np(h4_np, bv_np, center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    gt, _ = _batch_gram_np(h4_np, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    g_raw_d[tname][start:end] = gr.astype(np.float32)
                    g_tc_d[tname][start:end] = gt.astype(np.float32)
                    rs, rmin = _token_rms_stats(h4_np, bv_np)
                    rms_sum[tname] += rs
                    rms_min[tname] = min(rms_min[tname], rmin)
                del st
                cap.clear()
    finally:
        h_pre.remove()
        h_post.remove()

    rms_stats = {
        t: {
            "mean_rms": rms_sum[t] / max(rms_cnt, 1),
            "min_rms": 0.0 if not np.isfinite(rms_min[t]) else rms_min[t],
        }
        for t in taps
    }
    return vm_d, sd_d, g_raw_d, g_tc_d, rms_stats


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# PatchStem Mechanism Decomposition (Parts 1, 2, 3)",
        "",
        "> **Counterfactual Caveat**: All Part 2 branch-removal experiments (`LC`, `LS`, `L_only`, `CS`, `C_only`, `S_only`, `Zero_diag`) are strictly **post-hoc counterfactual interventions** (out-of-distribution for trained weights). Do NOT rank them fairly as architectural comparisons.",
        "> **Algebraic Identity**: Part 1 decomposes unregularized valid-channel-isolated `G_sum = sum_i G_ii + sum_{i!=j} G_ij` (`max_algebraic_err` logged in JSON).",
        "",
    ]

    for tn, td in payload.get("tracks", {}).items():
        lines.append(f"## Track: `{tn}`")
        lines.append("")

        p1 = td.get("part1") or {}
        if p1:
            lines.append("### Part 1 — Branch RMS, Gram Similarity, Exact Cross-Term Energy & `W^T W` Isotropy")
            lines.append("")
            lines.append("| Model | `L` RMS (sh) | `C` RMS (sh) | `S` RMS (sh) | `L` frob/off | `C` frob/off | `S` frob/off | `pre-LN` frob/off | `post-LN` frob/off | `cross/sum` (`cross/self`) | `W^T W` `E_iso` / `cond` / `erank` |")
            lines.append("|---|---|---|---|---|---|---|---|---|---:|---|")
            for mk in CORE_MODELS:
                if mk not in p1:
                    continue
                d = p1[mk]
                br = d["branches"]
                tp = d["taps"]
                ct = d["cross_terms_tcent"]
                w = d["wtw"]
                def _bs(k: str) -> str:
                    if k not in br:
                        return "—"
                    return f"{br[k]['token_rms']['mean_rms']:.3f} ({br[k]['rms_share']*100:.1f}%)"
                def _bg(k: str) -> str:
                    if k not in br:
                        return "—"
                    s = br[k]["sim_raw_vs_D0b_raw"]
                    return f"{s['frob_cos']['mean']:.3f}/{s['offdiag_cos']['mean']:.3f}"
                def _tg(k: str) -> str:
                    s = tp[k]["sim_tcent_vs_D0b_tcent"]
                    return f"{s['frob_cos']['mean']:.3f}/{s['offdiag_cos']['mean']:.3f}"
                lines.append(
                    f"| `{mk}` | {_bs('L')} | {_bs('C')} | {_bs('S')} | "
                    f"{_bg('L')} | {_bg('C')} | {_bg('S')} | {_tg('stem_pre_norm')} | {_tg('stem_post_norm')} | "
                    f"{ct['cross_to_sum_ratio']:.3f} ({ct['cross_to_self_ratio']:.3f}) | "
                    f"{w['e_iso']:.3f} / {w['cond']:.1f} / {w['erank']:.1f} |"
                )
            lines.append("")
            lines.append("#### `PatchStem.proj` Right-Singular-Vector Frequency Band Shares (`fs=256 Hz`, weighted by `σ_k²`)")
            lines.append("")
            bcols = [b[0] for b in FREQ_BANDS_HZ]
            lines.append("| Model | " + " | ".join(f"`{b}`" for b in bcols) + " |")
            lines.append("|---|" + "---:|" * len(bcols))
            for mk in CORE_MODELS:
                if mk not in p1:
                    continue
                bs = p1[mk]["wtw"]["freq_band_shares"]
                lines.append(f"| `{mk}` | " + " | ".join(f"{bs[b]*100:.1f}%" for b in bcols) + " |")
            lines.append("")

        p3 = td.get("part3_milestones") or {}
        if p3:
            lines.append("### Part 3 — Unique 29M L1 Milestones Trajectory (`T29_000000M → final_L1`)")
            lines.append("")
            lines.append("| Label | Step | Valid Tok | `val/loss` | `E_iso` | `C/L` | `S/L` | `cross/sum` | `L` frob | `post-LN` frob | `mid` frob | `mid` `2cls` `R0/R2/R5b/R6` | `stem` `2cls` `R5b/R6` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for rec in p3.values():
                m = rec["meta"]
                p1r = rec["part1"]
                br = p1r["branches"]
                cl = br["C"]["rms_ratio_to_linear"] if "C" in br else 0.0
                sl = br["S"]["rms_ratio_to_linear"] if "S" in br else 0.0
                lf = br["L"]["sim_raw_vs_D0b_raw"]["frob_cos"]["mean"]
                pf = p1r["taps"]["stem_post_norm"]["sim_tcent_vs_D0b_tcent"]["frob_cos"]["mean"]
                mf = p1r["taps"]["mid_pre_norm"]["sim_tcent_vs_D0b_tcent"]["frob_cos"]["mean"]
                ev_m = rec["probes"]["mid_pre_norm"]["2cls"]
                ev_s = rec["probes"]["stem_post_norm"]["2cls"]
                vt = "—" if m["valid_tokens"] is None else f"{m['valid_tokens']/1e6:.0f}M"
                vl = "—" if m["val_loss"] is None else f"{m['val_loss']:.4f}"
                st = "—" if m["step"] is None else str(m["step"])
                lines.append(
                    f"| `{m['label']}` | {st} | {vt} | {vl} | {p1r['wtw']['e_iso']:.3f} | "
                    f"{cl:.2f} | {sl:.2f} | {p1r['cross_terms_tcent']['cross_to_sum_ratio']:.3f} | "
                    f"{lf:.3f} | {pf:.3f} | {mf:.3f} | "
                    f"{ev_m['R0_valid_mean']['loso_ba']*100:.1f}/{ev_m['R2_mean_std']['loso_ba']*100:.1f}/{ev_m['R5b_log_gram_tcent']['loso_ba']*100:.1f}/{ev_m['R6_latent_csp_lda']['loso_ba']*100:.1f} | "
                    f"{ev_s['R5b_log_gram_tcent']['loso_ba']*100:.1f}/{ev_s['R6_latent_csp_lda']['loso_ba']*100:.1f} |"
                )
            lines.append("")

        p2 = td.get("part2_counterfactual") or {}
        if p2:
            lines.append("### Part 2 — 8 Post-Hoc Counterfactual Branch Combinations (`final_student`, `2cls LOSO`)")
            lines.append("")
            lines.append("> Tagged `posthoc_counterfactual_intervention=True` for ALL ablated combinations.")
            lines.append("")
            fin_p2 = p2.get("final_student") or {}
            if fin_p2:
                lines.append("| Combo | Scale | `pre-LN` frob | `post-LN` frob | `mid` frob | `stem_post` `R0/R2/R5b/R6` | `mid` `R0/R2/R5b/R6` | `last_post` `R0/R2/R5b/R6` |")
                lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
                for ckey, cd in fin_p2.items():
                    sm = cd["similarity"]
                    ev = cd["probes"]
                    def _ev4(t: str) -> str:
                        d = ev[t]["2cls"]
                        return "/".join(f"{d[rk]['loso_ba']*100:.1f}" for rk in PROBE_READOUTS)
                    lines.append(
                        f"| `{cd['combo']}` | `{cd['scale_mode']}` | "
                        f"{sm['stem_pre_norm']['sim_tcent_vs_D0b_tcent']['frob_cos']['mean']:.3f} | "
                        f"{sm['stem_post_norm']['sim_tcent_vs_D0b_tcent']['frob_cos']['mean']:.3f} | "
                        f"{sm['mid_pre_norm']['sim_tcent_vs_D0b_tcent']['frob_cos']['mean']:.3f} | "
                        f"{_ev4('stem_post_norm')} | {_ev4('mid_pre_norm')} | {_ev4('last_post_norm')} |"
                    )
                lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Dry-run assertions
# ---------------------------------------------------------------------------
def _dry_run() -> int:
    print("[dry-run] verifying Part 1 algebraic Gram identity, W^T W, Part 2 8-combo restoration & RMS matching, Part 3 discovery...", flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    sess_records, _ = _load_bnci_sessions(subjects=(1, 2, 3))
    p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=(8.0, 30.0), notches=())
    covs, _, y_c, s_c, _ = _build_bnci_covariances(sess_records, (8.0, 30.0), ())
    assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)

    idx = np.concatenate([
        np.concatenate([
            np.where((subjs == s) & (sess_arr == "T") & (y == cid))[0][:12],
            np.where((subjs == s) & (sess_arr == "E") & (y == cid))[0][:4],
        ])
        for s in ("A01", "A02", "A03") for cid in (0, 1, 2, 3)
    ])
    p, c, v, y, subjs, sess_arr, covs = p[idx], c[idx], v[idx], y[idx], subjs[idx], sess_arr[idx], covs[idx]

    # 1. Exact algebraic Gram identity on synthetic data with invalid channel
    hb_syn = {k: rng.standard_normal((3, 8, 22, 64)) for k in BRANCH_KEYS}
    v_syn = np.ones((3, 8, 22), dtype=bool)
    v_syn[:, :, 21] = False
    _, ct_r = _batch_exact_branch_decomp_np(hb_syn, v_syn, center_time=False)
    _, ct_t = _batch_exact_branch_decomp_np(hb_syn, v_syn, center_time=True)
    assert ct_r["max_algebraic_err"] < 1e-10 and ct_t["max_algebraic_err"] < 1e-10
    print(f"  [gram-identity] err_raw={ct_r['max_algebraic_err']:.2e} err_tcent={ct_t['max_algebraic_err']:.2e} PASS")

    # 2. Build hybrid test model & check W^T W + Part 2 restoration + RMS matching + Zero_diag
    cfg = EEGModelConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
        patch_len=128, stem_type="hybrid", layer_types=tuple(["t", "s"] * 2),
        use_spd=False, use_legendre=False, use_query_unification=False,
    )
    model = _disable_sparse(EEGNeoBERT(cfg).eval())
    wtw = _audit_proj_wtw(model.stem.proj.weight)
    assert np.isfinite(wtw["e_iso"]) and wtw["e_iso"] > 0.0 and abs(sum(wtw["freq_band_shares"].values()) - 1.0) < 1e-6
    print(f"  [W^TW] E_iso={wtw['e_iso']:.4f} cond={wtw['cond']:.2f} erank={wtw['erank']:.1f} band_sum={sum(wtw['freq_band_shares'].values()):.6f} PASS")

    bp = torch.from_numpy(p[:4])
    bc = torch.from_numpy(c[:4])
    bv = torch.from_numpy(v[:4])
    pre_cap: Dict[str, torch.Tensor] = {}
    hh = model.stem.norm.register_forward_pre_hook(lambda _m, inp: pre_cap.__setitem__("pre", inp[0].detach()))
    try:
        with torch.inference_mode():
            st_ref = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
            pre_ref = pre_cap["pre"].clone()
            with _patch_stem_branches(model, True, True, True, match_rms=False):
                st_lcs = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
            vref = {"mask": bv}
            with _patch_stem_branches(model, True, False, False, match_rms=True, valid_ref=vref):
                _ = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
                pre_lm = pre_cap["pre"].clone()
            with _patch_stem_branches(model, False, False, False, match_rms=False):
                _ = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
                pre_zero = pre_cap["pre"].clone()
            st_post = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
    finally:
        hh.remove()
    err_lcs = float(max(torch.max(torch.abs(a - b)).item() for a, b in zip(st_ref, st_lcs)))
    err_rest = float(max(torch.max(torch.abs(a - b)).item() for a, b in zip(st_ref, st_post)))
    rms_ref = torch.sqrt(pre_ref.float().pow(2).mean(dim=(1, 2)))
    rms_lm = torch.sqrt(pre_lm.float().pow(2).mean(dim=(1, 2)))
    err_rms = float(torch.max(torch.abs(rms_ref - rms_lm)).item())
    err_zero = float(torch.max(torch.abs(pre_zero)).item())
    assert err_lcs == 0.0 and err_rest == 0.0 and err_rms < 1e-4 and err_zero == 0.0, (
        f"LCS={err_lcs} rest={err_rest} rms={err_rms} zero={err_zero}"
    )
    print(f"  [stem-patch] LCS_err={err_lcs} restore_err={err_rest} rms_match_err={err_rms:.2e} zero_err={err_zero} PASS")

    # 3. End-to-end Part 1 + probe subset check
    d0b_raw, d0b_tc = _extract_d0b_raw_patch_grams(p, v)
    d0a = covs.astype(np.float64)
    refs = {
        "d0a_oas": d0a, "d0b_raw": d0b_raw, "d0b_tcent": d0b_tc,
        "logv_d0a": _spd_log_vec(d0a).astype(np.float64),
        "logv_d0b_raw": _spd_log_vec(d0b_raw.astype(np.float64)).astype(np.float64),
        "logv_d0b_tcent": _spd_log_vec(d0b_tc.astype(np.float64)).astype(np.float64),
    }
    ext = _extract_part1_and_probes(model, p, c, v, ch_names, torch.device("cpu"), batch_size=32)
    s1 = _summarize_part1_metrics(ext, wtw, refs)
    assert s1["cross_terms_tcent"]["max_algebraic_err"] < 1e-5
    ev = _eval_4_readouts(ext["probe_vm"]["mid_pre_norm"], ext["probe_sd"]["mid_pre_norm"], ext["t_g_tc"]["mid_pre_norm"], y, subjs, sess_arr, torch.device("cpu"))
    assert np.isfinite(ev["2cls"]["R2_mean_std"]["loso_ba"]) and np.isfinite(ev["4cls"]["R6_latent_csp_lda"]["te_ba"])
    print(f"  [e2e] alg_err={s1['cross_terms_tcent']['max_algebraic_err']:.2e} cross/sum={s1['cross_terms_tcent']['cross_to_sum_ratio']:.3f} 2cls R6={ev['2cls']['R6_latent_csp_lda']['loso_ba']*100:.1f}% PASS")

    # 4. Part 3 milestone discovery check
    ms = _discover_unique_milestones()
    assert len(ms) >= 10
    print(f"  [milestones] discovered {len(ms)} unique SHA256 checkpoints: {ms[0]['label']} -> {ms[-1]['label']} PASS")
    print("[dry-run] PASS", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recompute-wtw-only", action="store_true", help="Refresh W^T W Parseval spectra in existing out-json/out-md without forward passes")
    parser.add_argument("--tracks", type=str, default="B3_mi_8_30")
    parser.add_argument("--parts", type=str, default="1,2,3")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_DEFAULT)
    args = parser.parse_args()

    if args.dry_run:
        return _dry_run()

    if args.recompute_wtw_only:
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        cfg, _ = _load_configs()
        wtw_cache: Dict[str, Dict[str, Any]] = {}
        def _wtw_for_core(mk: str) -> Dict[str, Any]:
            if mk not in wtw_cache:
                mod = _load_core_model(mk, cfg, torch.device("cpu"))
                wtw_cache[mk] = _audit_proj_wtw(mod.stem.proj.weight)
                del mod
                gc.collect()
            return wtw_cache[mk]
        for _tn, td in payload.get("tracks", {}).items():
            for mk, entry in (td.get("part1") or {}).items():
                entry["wtw"] = _wtw_for_core(mk)
            for lbl, rec in (td.get("part3_milestones") or {}).items():
                sf = Path(rec["meta"]["path"])
                sd = load_file(str(sf))
                k = [x for x in sd if x.endswith("stem.proj.weight")][0]
                rec["part1"]["wtw"] = _audit_proj_wtw(sd[k])
                del sd
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        args.out_md.write_text(_render_md(payload), encoding="utf-8")
        print(f"[done] refreshed Parseval W^T W spectra in {args.out_json} and {args.out_md}")
        return 0

    parts = {int(x.strip()) for x in args.parts.split(",") if x.strip()}
    track_names = [t.strip() for t in args.tracks.split(",") if t.strip()]
    for tn in track_names:
        if tn not in TRACK_SPECS:
            raise ValueError(f"Unknown track {tn!r}")

    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    sess_records, _ = _load_bnci_sessions()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.out_json.is_file():
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        payload.setdefault("tracks", {})
        print(f"[resume] loaded {args.out_json}", flush=True)
    else:
        payload = {
            "schema": "neobrainbert-patchstem-decomp/1",
            "gram_shrink": GRAM_SHRINK,
            "gram_eps": GRAM_EPS,
            "tracks": {},
        }

    milestones = _discover_unique_milestones() if 3 in parts else []

    for tn in track_names:
        bp, nt = TRACK_SPECS[tn]
        p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=bp, notches=nt)
        covs, _, y_c, s_c, _ = _build_bnci_covariances(sess_records, bp, nt)
        assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)
        d0a = covs.astype(np.float64)
        d0b_raw, d0b_tc = _extract_d0b_raw_patch_grams(p, v)
        refs = {
            "d0a_oas": d0a, "d0b_raw": d0b_raw, "d0b_tcent": d0b_tc,
            "logv_d0a": _spd_log_vec(d0a).astype(np.float64),
            "logv_d0b_raw": _spd_log_vec(d0b_raw.astype(np.float64)).astype(np.float64),
            "logv_d0b_tcent": _spd_log_vec(d0b_tc.astype(np.float64)).astype(np.float64),
        }
        del covs
        _clear_mps_cache(dev)

        td = payload["tracks"].setdefault(tn, {"part1": {}, "part2_counterfactual": {}, "part3_milestones": {}})

        # Part 1: branch Gram + exact cross-term + W^T W audit
        if 1 in parts:
            p1_d = td.setdefault("part1", {})
            for mk in CORE_MODELS:
                if args.resume and mk in p1_d:
                    print(f"  [P1:{tn}] {mk:14s} (skipped)", flush=True)
                    continue
                tm = time.perf_counter()
                mod = _load_core_model(mk, cfg, dev)
                wtw = _audit_proj_wtw(mod.stem.proj.weight)
                ext = _extract_part1_and_probes(mod, p, c, v, ch_names, dev, want_probes_taps=(), batch_size=args.batch_size)
                _free_model(mod, dev)
                p1_d[mk] = _summarize_part1_metrics(ext, wtw, refs)
                del ext
                _clear_mps_cache(dev)
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                ct = p1_d[mk]["cross_terms_tcent"]["cross_to_sum_ratio"]
                print(
                    f"  [P1:{tn}] {mk:14s} ({time.perf_counter()-tm:5.1f}s) | "
                    f"E_iso={wtw['e_iso']:.3f} cross/sum={ct:.3f} "
                    f"L_frob={p1_d[mk]['branches']['L']['sim_raw_vs_D0b_raw']['frob_cos']['mean']:.3f}",
                    flush=True,
                )

        # Part 3: all unique 29M L1 milestones trajectory
        if 3 in parts:
            p3_d = td.setdefault("part3_milestones", {})
            for rec in milestones:
                lbl = rec["label"]
                if args.resume and lbl in p3_d:
                    print(f"  [P3:{tn}] {lbl:14s} (skipped)", flush=True)
                    continue
                tm = time.perf_counter()
                mod = _load_weight_file_model(Path(rec["path"]), cfg, dev)
                wtw = _audit_proj_wtw(mod.stem.proj.weight)
                ext = _extract_part1_and_probes(
                    mod, p, c, v, ch_names, dev,
                    want_probes_taps=("stem_post_norm", "mid_pre_norm"),
                    batch_size=args.batch_size,
                )
                _free_model(mod, dev)
                p1_sum = _summarize_part1_metrics(ext, wtw, refs)
                probes_out = {
                    tname: _eval_4_readouts(ext["probe_vm"][tname], ext["probe_sd"][tname], ext["t_g_tc"][tname], y, subjs, sess_arr, dev)
                    for tname in ("stem_post_norm", "mid_pre_norm")
                }
                p3_d[lbl] = {"meta": rec, "part1": p1_sum, "probes": probes_out}
                del ext
                _clear_mps_cache(dev)
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                em = probes_out["mid_pre_norm"]["2cls"]
                print(
                    f"  [P3:{tn}] {lbl:14s} ({time.perf_counter()-tm:5.1f}s) | "
                    f"E_iso={wtw['e_iso']:.3f} mid_frob={p1_sum['taps']['mid_pre_norm']['sim_tcent_vs_D0b_tcent']['frob_cos']['mean']:.3f} | "
                    f"2cls R0={em['R0_valid_mean']['loso_ba']*100:.1f} R2={em['R2_mean_std']['loso_ba']*100:.1f} "
                    f"R5b={em['R5b_log_gram_tcent']['loso_ba']*100:.1f} R6={em['R6_latent_csp_lda']['loso_ba']*100:.1f}",
                    flush=True,
                )

        # Part 2: all 8 post-hoc counterfactual branch combinations (raw_scale + rms_matched)
        if 2 in parts:
            p2_d = td.setdefault("part2_counterfactual", {})
            for mk in CORE_MODELS:
                mk_d = p2_d.setdefault(mk, {})
                combo_jobs = [
                    (cname, ul, uc, us, smode)
                    for cname, ul, uc, us in COMBOS_8
                    for smode in (("raw_scale",) if cname == "Zero_diag" else ("raw_scale", "rms_matched"))
                ]
                pending = [j for j in combo_jobs if not (args.resume and f"{j[0]}__{j[4]}" in mk_d)]
                if not pending:
                    print(f"  [P2:{tn}] {mk:14s} (all 15 combos skipped)", flush=True)
                    continue
                mod = _load_core_model(mk, cfg, dev)
                for cname, ul, uc, us, smode in pending:
                    tm = time.perf_counter()
                    ckey = f"{cname}__{smode}"
                    vm_d, sd_d, gr_d, gt_d, rms_d = _extract_combo_taps(
                        mod, p, c, v, ch_names, dev,
                        use_lin=ul, use_conv=uc, use_spec=us,
                        match_rms=(smode == "rms_matched"),
                        batch_size=args.batch_size,
                    )
                    sim_out = {
                        tname: {
                            "sim_raw_vs_D0b_raw": _matrix_similarity(gr_d[tname], refs["d0b_raw"], logv_b=refs["logv_d0b_raw"]),
                            "sim_tcent_vs_D0b_tcent": _matrix_similarity(gt_d[tname], refs["d0b_tcent"], logv_b=refs["logv_d0b_tcent"]),
                            "token_rms": rms_d[tname],
                        }
                        for tname in ("stem_pre_norm", "stem_post_norm", "mid_pre_norm", "last_post_norm")
                    }
                    probes_out = {
                        tname: _eval_4_readouts(vm_d[tname], sd_d[tname], gt_d[tname], y, subjs, sess_arr, dev)
                        for tname in ("stem_pre_norm", "stem_post_norm", "mid_pre_norm", "last_post_norm")
                    }
                    mk_d[ckey] = {
                        "combo": cname,
                        "use_lin": ul,
                        "use_conv": uc,
                        "use_spec": us,
                        "scale_mode": smode,
                        "posthoc_counterfactual_intervention": True,
                        "similarity": sim_out,
                        "probes": probes_out,
                    }
                    del vm_d, sd_d, gr_d, gt_d
                    _clear_mps_cache(dev)
                    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    em = probes_out["mid_pre_norm"]["2cls"]
                    print(
                        f"  [P2:{tn}] {mk:13s} {ckey:24s} ({time.perf_counter()-tm:5.1f}s) | "
                        f"mid_frob={sim_out['mid_pre_norm']['sim_tcent_vs_D0b_tcent']['frob_cos']['mean']:.3f} "
                        f"2cls R0={em['R0_valid_mean']['loso_ba']*100:.1f} R2={em['R2_mean_std']['loso_ba']*100:.1f} R6={em['R6_latent_csp_lda']['loso_ba']*100:.1f}",
                        flush=True,
                    )
                _free_model(mod, dev)

        del p, c, v, refs
        _clear_mps_cache(dev)

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] wrote {args.out_json} and {args.out_md} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
