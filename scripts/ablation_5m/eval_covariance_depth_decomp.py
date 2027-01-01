#!/usr/bin/env python3
"""D0-D7 Depth-Wise Covariance Preservation & Random-Feature Decomposition.

Tests the Johnson-Lindenstrauss covariance-preservation hypothesis:
    H = X W  =>  E[H H^T] proportional to X X^T
across raw signal, pure random linear projection, PatchStem pre/post-LN,
transformer depths, no-residual mechanism intervention (D6), and pretrained
checkpoints (D7), plus optional Stage 2 5M multi-architecture mode.

Depths:
  D0a_raw_oas        : Continuous-epoch OAS EEG covariance (R5b, R6)
  D0b_raw_patch_gram : Raw patch Gram with identical shrinkage as D1-D7 (R5b, R6)
  D1_rand_linear_proj: Pure isotropic H = X W, W ~ N(0, 1/P) (3 seeds; R0/R5b/R6)
  D2a_stem_pre_norm  : PatchStem before PatchStem.norm LayerNorm
  D2b_stem_post_norm : PatchStem after PatchStem.norm LayerNorm
  D3_block_1         : st[0]
  D4_block_mid       : st[num_layers // 2 - 1]
  D5a_block_last_pre : st[num_layers - 1] (pre final_norm)
  D5b_block_last_post: st[num_layers]     (post final_norm)
  D6_b1/bmid/blast   : Random-only NO-RESIDUAL MECHANISM INTERVENTION
                       (strictly tagged mechanism_intervention_only=True;
                       NEVER ranked fairly against intact architectures)
  D7_pretrained      : Exact D2a..D5b taps on C5, Final Student, Final EMA

Note on D6: LayerScale (0.1) + _fix_init_weight (1/sqrt(2*l)) and SwiGLU
(0.02^2 init) would shrink non-residual activations below sqrt(norm_eps)=0.00316
and GRAM_EPS=1e-5; D6 omits scalar LayerScale and applies per-trial scalar RMS
normalization over valid tokens after each subblock (preserving inter-channel
variance ratios and invalid-channel isolation) while logging token_rms.

Note on D=448: Latent feature dims are NOT 448 independent statistical
observations; T*D is a normalization constant, not effective sample size.
"""

from __future__ import annotations

import argparse
import gc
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
from sklearn.metrics import balanced_accuracy_score

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse, _load_configs
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    MODEL_ORDER,
    RANDOM_KEYS,
    TRAINED_KEYS,
    _build_bnci_track_inputs,
    _exact_sign_flip_and_boot,
    _load_bnci_sessions,
)
from scripts.ablation_5m.eval_bnci_baselines_and_efficiency import (
    TRIU_I,
    TRIU_J,
    TRIU_SCALE,
    _build_bnci_covariances,
    _precompute_log_euclid,
)
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import (
    _free_model,
    _load_one_29m_model,
    _wtl,
)
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import (
    GRAM_EPS,
    GRAM_SHRINK,
    _batch_gram_np,
    _fit_predict_csp_scores,
    _nested_ncg_with_oof,
    _spd_log_vec,
)

OUT_JSON_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "covariance_depth_decomp.json"
OUT_MD_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "COVARIANCE_DEPTH_DECOMP.md"

DEPTH_TAPS: Tuple[str, ...] = (
    "D2a_stem_pre_norm",
    "D2b_stem_post_norm",
    "D3_block_1",
    "D4_block_mid",
    "D5a_block_last_pre",
    "D5b_block_last_post",
)
D6_TAPS: Tuple[str, ...] = ("D6_b1", "D6_bmid", "D6_blast")
D1_SEEDS: Tuple[int, ...] = (42, 43, 44)
MODEL_READOUTS: Tuple[str, ...] = ("R0_valid_mean", "R5b_log_gram_tcent", "R6_latent_csp_lda")
TRACK_SPECS: Dict[str, Tuple[Tuple[float, float], Tuple[float, ...]]] = {
    "B3_mi_8_30": ((8.0, 30.0), ()),
    "B0_native": ((0.5, 45.0), (50.0, 60.0)),
}


# ---------------------------------------------------------------------------
# Non-destructive D6 no-residual context manager (zero edits to block.py)
# ---------------------------------------------------------------------------
def _scale_trial_rms(y: torch.Tensor, key_valid: torch.Tensor, target_rms: float = 1.0) -> torch.Tensor:
    vf = key_valid.unsqueeze(-1).to(torch.float32)
    sq_sum = (y.float().pow(2) * vf).sum(dim=(1, 2, 3), keepdim=True)
    denom = (vf.sum(dim=(1, 2, 3), keepdim=True) * float(y.shape[-1])).clamp_min(1.0)
    rms = torch.sqrt(sq_sum / denom).clamp_min(1e-12)
    return (y.float() * (float(target_rms) / rms)).to(y.dtype)


def _make_no_res_forward(block: torch.nn.Module) -> Callable[..., torch.Tensor]:
    def _no_res_fwd(
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        # Scalar LayerScale is omitted and per-trial scalar RMS is restored over
        # valid tokens to prevent 0.02^L underflow into norm_eps / GRAM_EPS while
        # preserving inter-channel variance ratios and invalid-channel isolation.
        x = _scale_trial_rms(block.attn(block.norm_attn(x), coords, key_valid), key_valid)
        if block.conv is not None:
            batch, times, channels, hidden = x.shape
            y = block.norm_conv(x)
            y = y.masked_fill(~key_valid.unsqueeze(-1), 0.0)
            y = y.permute(0, 2, 3, 1).reshape(batch * channels, hidden, times)
            y = block.conv(y)
            x = _scale_trial_rms(y.reshape(batch, channels, hidden, times).permute(0, 3, 1, 2), key_valid)
        x = _scale_trial_rms(block.ffn(block.norm_ffn(x)), key_valid)
        return x

    return _no_res_fwd


@contextmanager
def _no_residual_encoder(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily ablate skip connections in model.encoder.layers; restore cleanly."""
    saved: List[Tuple[torch.nn.Module, bool, Any]] = []
    for block in model.encoder.layers:
        had_attr = "forward" in block.__dict__
        prev = block.__dict__.get("forward")
        saved.append((block, had_attr, prev))
        block.forward = _make_no_res_forward(block)
    try:
        yield
    finally:
        for block, had_attr, prev in saved:
            if had_attr:
                block.__dict__["forward"] = prev
            else:
                block.__dict__.pop("forward", None)


# ---------------------------------------------------------------------------
# Gram geometry & normalized matrix similarity metrics
# ---------------------------------------------------------------------------
def _gram_effective_rank(mats: np.ndarray) -> Dict[str, float]:
    mats_s = 0.5 * (mats.astype(np.float64) + np.swapaxes(mats.astype(np.float64), -1, -2))
    ew = np.linalg.eigvalsh(mats_s)
    ew = np.maximum(ew, 0.0)
    sums = np.maximum(ew.sum(axis=1, keepdims=True), 1e-12)
    p = ew / sums
    ent = -np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1)
    er = np.exp(ent)
    return {"mean": float(np.mean(er)), "std": float(np.std(er))}


def _batch_cosine(a_flat: np.ndarray, b_flat: np.ndarray) -> Dict[str, float]:
    num = np.sum(a_flat * b_flat, axis=1)
    den = np.maximum(np.linalg.norm(a_flat, axis=1) * np.linalg.norm(b_flat, axis=1), 1e-12)
    cs = np.clip(num / den, -1.0, 1.0)
    return {"mean": float(np.mean(cs)), "std": float(np.std(cs))}


def _matrix_similarity(mats_a: np.ndarray, mats_b: np.ndarray, logv_b: Optional[np.ndarray] = None) -> Dict[str, Dict[str, float]]:
    """Per-trial normalized similarity between (N, C, C) SPD matrices A and B.

    Note: trnorm_frob_cos equals frob_cos mathematically up to FP precision
    because per-trial positive scalar normalization cancels inside cosine.
    """
    a = mats_a.astype(np.float64)
    b = mats_b.astype(np.float64)
    n, c, _ = a.shape
    a_flat = a.reshape(n, c * c)
    b_flat = b.reshape(n, c * c)
    off_mask = ~np.eye(c, dtype=bool)
    a_off = a[:, off_mask]
    b_off = b[:, off_mask]
    tr_a = np.maximum(np.trace(a, axis1=1, axis2=2), 1e-12)
    tr_b = np.maximum(np.trace(b, axis1=1, axis2=2), 1e-12)
    a_tn = (a / tr_a[:, None, None]).reshape(n, c * c)
    b_tn = (b / tr_b[:, None, None]).reshape(n, c * c)

    # _spd_log_vec scales off-diagonals by sqrt(2), so dot product == Frobenius inner product
    la = _spd_log_vec(a).astype(np.float64)
    lb = _spd_log_vec(b).astype(np.float64) if logv_b is None else logv_b.astype(np.float64)
    return {
        "frob_cos": _batch_cosine(a_flat, b_flat),
        "offdiag_cos": _batch_cosine(a_off, b_off),
        "trnorm_frob_cos": _batch_cosine(a_tn, b_tn),
        "logm_cos": _batch_cosine(la, lb),
    }


def _compare_to_raw(
    g_raw: np.ndarray,
    g_tcent: np.ndarray,
    d0a_oas: np.ndarray,
    d0b_raw: np.ndarray,
    d0b_tcent: np.ndarray,
    logv_d0a: np.ndarray,
    logv_d0b_raw: np.ndarray,
    logv_d0b_tcent: np.ndarray,
) -> Dict[str, Any]:
    return {
        "gram_raw_vs_D0a_oas": _matrix_similarity(g_raw, d0a_oas, logv_b=logv_d0a),
        "gram_raw_vs_D0b_patch_raw": _matrix_similarity(g_raw, d0b_raw, logv_b=logv_d0b_raw),
        "gram_tcent_vs_D0a_oas": _matrix_similarity(g_tcent, d0a_oas, logv_b=logv_d0a),
        "gram_tcent_vs_D0b_patch_tcent": _matrix_similarity(g_tcent, d0b_tcent, logv_b=logv_d0b_tcent),
        "eff_rank_raw": _gram_effective_rank(g_raw),
        "eff_rank_tcent": _gram_effective_rank(g_tcent),
    }


def _token_rms_stats(h4_np: np.ndarray, v_np: np.ndarray) -> Tuple[float, float]:
    """Return (sum_rms, count_valid) and min_rms for valid tokens in batch."""
    rms = np.sqrt(np.mean(h4_np.astype(np.float64) ** 2, axis=-1))
    vals = rms[v_np]
    if vals.size == 0:
        return 0.0, float("inf")
    return float(np.sum(vals)), float(np.min(vals))


# ---------------------------------------------------------------------------
# Feature extraction for D0b, D1, D2a..D5b, and D6
# ---------------------------------------------------------------------------
def _extract_d0b_raw_patch_grams(
    patches: np.ndarray,
    valid: np.ndarray,
    *,
    chunk: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    n, _, c, _ = patches.shape
    g_raw = np.empty((n, c, c), dtype=np.float32)
    g_tc = np.empty((n, c, c), dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        gr, _ = _batch_gram_np(patches[start:end], valid[start:end], center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
        gt, _ = _batch_gram_np(patches[start:end], valid[start:end], center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
        g_raw[start:end] = gr.astype(np.float32)
        g_tc[start:end] = gt.astype(np.float32)
    return g_raw, g_tc


def _extract_d1_random_linear(
    patches: np.ndarray,
    valid: np.ndarray,
    hidden_size: int,
    seed: int,
    *,
    chunk: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Pure isotropic H = X W, W ~ N(0, 1/P); zero conv/FFT/LN/attention."""
    n, t_n, c_n, p_len = patches.shape
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1.0 / np.sqrt(float(p_len)), size=(p_len, hidden_size)).astype(np.float32)
    vm = np.empty((n, hidden_size), dtype=np.float32)
    g_raw = np.empty((n, c_n, c_n), dtype=np.float32)
    g_tc = np.empty((n, c_n, c_n), dtype=np.float32)
    rms_sum = 0.0
    rms_cnt = 0
    rms_min = float("inf")

    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        bv = valid[start:end]
        bp = patches[start:end]
        h4 = np.einsum("btcp,pd->btcd", bp, w, optimize=True)
        vf = bv.astype(np.float32)[..., None]
        denom = np.maximum(vf.sum(axis=(1, 2)), 1.0)
        vm[start:end] = (h4 * vf).sum(axis=(1, 2)) / denom
        gr, _ = _batch_gram_np(h4, bv, center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
        gt, _ = _batch_gram_np(h4, bv, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
        g_raw[start:end] = gr.astype(np.float32)
        g_tc[start:end] = gt.astype(np.float32)
        rs, rmin = _token_rms_stats(h4, bv)
        rms_sum += rs
        rms_cnt += int(np.sum(bv))
        rms_min = min(rms_min, rmin)

    rms_stats = {
        "mean_rms": rms_sum / max(rms_cnt, 1),
        "min_rms": 0.0 if not np.isfinite(rms_min) else rms_min,
    }
    return vm, g_raw, g_tc, rms_stats


def _clear_mps_cache(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.empty_cache()
    gc.collect()


def _extract_model_taps(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    *,
    tap_names: Sequence[str],
    no_residual: bool = False,
    batch_size: int = 16,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, Any]],
]:
    n, _, c_n, _ = patches.shape
    h_dim = int(model.config.hidden_size)
    num_layers = int(model.config.num_hidden_layers)
    mid_idx = max(0, (num_layers // 2) - 1)
    last_idx = num_layers - 1
    post_idx = num_layers

    vm_d = {t: np.empty((n, h_dim), dtype=np.float32) for t in tap_names}
    g_raw_d = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in tap_names}
    g_tc_d = {t: np.empty((n, c_n, c_n), dtype=np.float32) for t in tap_names}
    rms_sum = {t: 0.0 for t in tap_names}
    rms_min = {t: float("inf") for t in tap_names}
    rms_cnt = 0

    branch_names: List[str] = []
    if not no_residual:
        branch_names.append("proj")
        if getattr(model.stem, "conv_proj", None) is not None:
            branch_names.append("conv_proj")
        if getattr(model.stem, "spec_proj", None) is not None:
            branch_names.append("spec_proj")
    br_g_raw = {b: np.empty((n, c_n, c_n), dtype=np.float32) for b in branch_names}
    br_g_tc = {b: np.empty((n, c_n, c_n), dtype=np.float32) for b in branch_names}
    br_rms_sum = {b: 0.0 for b in branch_names}
    br_rms_min = {b: float("inf") for b in branch_names}

    cap: Dict[str, torch.Tensor] = {}
    hooks = []
    if not no_residual:
        hooks.append(model.stem.norm.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("stem_pre_norm", inp[0].detach())))
        hooks.append(model.stem.register_forward_hook(lambda _m, _i, out: cap.__setitem__("stem_post_norm", out.detach())))
        for bname in branch_names:
            mod_b = getattr(model.stem, bname)
            hooks.append(mod_b.register_forward_hook(lambda _m, _i, out, _bn=bname: cap.__setitem__(f"br_{_bn}", out.detach())))

    ctx = _no_residual_encoder(model) if no_residual else _null_ctx()
    try:
        with ctx, torch.inference_mode():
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
                if no_residual:
                    tap_tensors = {
                        "D6_b1": st[0].float(),
                        "D6_bmid": st[mid_idx].float(),
                        "D6_blast": st[last_idx].float(),
                    }
                else:
                    tap_tensors = {
                        "D2a_stem_pre_norm": cap["stem_pre_norm"].float(),
                        "D2b_stem_post_norm": cap["stem_post_norm"].float(),
                        "D3_block_1": st[0].float(),
                        "D4_block_mid": st[mid_idx].float(),
                        "D5a_block_last_pre": st[last_idx].float(),
                        "D5b_block_last_post": st[post_idx].float(),
                    }
                bv_np = valid[start:end]
                rms_cnt += int(np.sum(bv_np))
                for tname in tap_names:
                    ht = tap_tensors[tname]
                    vm_d[tname][start:end] = _pool_state(ht, bv, tn, cn, "valid_mean", ch_names).cpu().numpy()
                    h4_np = ht.reshape(bs, tn, cn, h_dim).cpu().numpy()
                    gr, _ = _batch_gram_np(h4_np, bv_np, center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    gt, _ = _batch_gram_np(h4_np, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    g_raw_d[tname][start:end] = gr.astype(np.float32)
                    g_tc_d[tname][start:end] = gt.astype(np.float32)
                    rs, rmin = _token_rms_stats(h4_np, bv_np)
                    rms_sum[tname] += rs
                    rms_min[tname] = min(rms_min[tname], rmin)
                for bname in branch_names:
                    bh4_np = cap[f"br_{bname}"].float().reshape(bs, tn, cn, h_dim).cpu().numpy()
                    bgr, _ = _batch_gram_np(bh4_np, bv_np, center_time=False, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    bgt, _ = _batch_gram_np(bh4_np, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    br_g_raw[bname][start:end] = bgr.astype(np.float32)
                    br_g_tc[bname][start:end] = bgt.astype(np.float32)
                    brs, brmin = _token_rms_stats(bh4_np, bv_np)
                    br_rms_sum[bname] += brs
                    br_rms_min[bname] = min(br_rms_min[bname], brmin)
                del st
                cap.clear()
    finally:
        for h in hooks:
            h.remove()

    rms_stats = {
        t: {
            "mean_rms": rms_sum[t] / max(rms_cnt, 1),
            "min_rms": 0.0 if not np.isfinite(rms_min[t]) else rms_min[t],
        }
        for t in tap_names
    }
    stem_branch_raw: Dict[str, Dict[str, Any]] = {
        b: {
            "g_raw": br_g_raw[b],
            "g_tc": br_g_tc[b],
            "token_rms": {
                "mean_rms": br_rms_sum[b] / max(rms_cnt, 1),
                "min_rms": 0.0 if not np.isfinite(br_rms_min[b]) else br_rms_min[b],
            },
        }
        for b in branch_names
    }
    return vm_d, g_raw_d, g_tc_d, rms_stats, stem_branch_raw


@contextmanager
def _null_ctx() -> Iterator[None]:
    yield


# ---------------------------------------------------------------------------
# Downstream R0 / R5b / R6 evaluation (9-fold LOSO + T->E)
# ---------------------------------------------------------------------------
def _eval_gram_r5b_r6(
    g_tc: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    dev: torch.device,
) -> Dict[str, Any]:
    log_vec = _spd_log_vec(g_tc.astype(np.float64)).astype(np.float32)
    uniq_s = sorted(np.unique(subjs).tolist())
    out: Dict[str, Any] = {}
    for task_tag, mask, n_cls in (("4cls", None, 4), ("2cls", y <= 1, 2)):
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions
        lv = log_vec[mask] if mask is not None else log_vec
        gm = g_tc[mask].astype(np.float64) if mask is not None else g_tc.astype(np.float64)
        trs = np.maximum(np.trace(gm, axis1=1, axis2=2), 1e-12)
        g_tn = gm / trs[:, None, None]

        r5_l, r5_t, r6_l, r6_t = {}, {}, {}, {}
        for s in uniq_s:
            te = sm == s
            tr = ~te
            p5, _, _, _ = _nested_ncg_with_oof(lv[tr], ym[tr], sm[tr], lv[te], n_cls, dev)
            r5_l[s] = float(balanced_accuracy_score(ym[te], p5))
            p6, _, _ = _fit_predict_csp_scores(gm[tr], g_tn[tr], ym[tr], gm[te], n_cls)
            r6_l[s] = float(balanced_accuracy_score(ym[te], p6))

            tr_t = (sm == s) & (ssm == "T")
            te_e = (sm == s) & (ssm == "E")
            p5t, _, _, _ = _nested_ncg_with_oof(lv[tr_t], ym[tr_t], None, lv[te_e], n_cls, dev)
            r5_t[s] = float(balanced_accuracy_score(ym[te_e], p5t))
            p6t, _, _ = _fit_predict_csp_scores(gm[tr_t], g_tn[tr_t], ym[tr_t], gm[te_e], n_cls)
            r6_t[s] = float(balanced_accuracy_score(ym[te_e], p6t))

        out[task_tag] = {
            "R5b_log_gram_tcent": {
                "loso_ba": float(np.mean(list(r5_l.values()))),
                "te_ba": float(np.mean(list(r5_t.values()))),
                "per_subject_loso": r5_l,
                "per_subject_te": r5_t,
            },
            "R6_latent_csp_lda": {
                "loso_ba": float(np.mean(list(r6_l.values()))),
                "te_ba": float(np.mean(list(r6_t.values()))),
                "per_subject_loso": r6_l,
                "per_subject_te": r6_t,
            },
        }
    return out


def _eval_r0_r5b_r6(
    vm: np.ndarray,
    g_tc: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    dev: torch.device,
) -> Dict[str, Any]:
    out = _eval_gram_r5b_r6(g_tc, y, subjs, sessions, dev)
    uniq_s = sorted(np.unique(subjs).tolist())
    for task_tag, mask, n_cls in (("4cls", None, 4), ("2cls", y <= 1, 2)):
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions
        xm = vm[mask] if mask is not None else vm
        r0_l, r0_t = {}, {}
        for s in uniq_s:
            te = sm == s
            tr = ~te
            p0, _, _, _ = _nested_ncg_with_oof(xm[tr], ym[tr], sm[tr], xm[te], n_cls, dev)
            r0_l[s] = float(balanced_accuracy_score(ym[te], p0))
            tr_t = (sm == s) & (ssm == "T")
            te_e = (sm == s) & (ssm == "E")
            p0t, _, _, _ = _nested_ncg_with_oof(xm[tr_t], ym[tr_t], None, xm[te_e], n_cls, dev)
            r0_t[s] = float(balanced_accuracy_score(ym[te_e], p0t))
        out[task_tag]["R0_valid_mean"] = {
            "loso_ba": float(np.mean(list(r0_l.values()))),
            "te_ba": float(np.mean(list(r0_t.values()))),
            "per_subject_loso": r0_l,
            "per_subject_te": r0_t,
        }
    return out


# ---------------------------------------------------------------------------
# Summary & paired interaction helpers
# ---------------------------------------------------------------------------
def _avg_sim_across_seeds(sim_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for pair_key in sim_list[0].keys():
        if pair_key.startswith("eff_rank"):
            out[pair_key] = {
                "mean": float(np.mean([d[pair_key]["mean"] for d in sim_list])),
                "std": float(np.mean([d[pair_key]["std"] for d in sim_list])),
            }
        else:
            out[pair_key] = {
                mk: {
                    "mean": float(np.mean([d[pair_key][mk]["mean"] for d in sim_list])),
                    "std": float(np.mean([d[pair_key][mk]["std"] for d in sim_list])),
                }
                for mk in ("frob_cos", "offdiag_cos", "trnorm_frob_cos", "logm_cos")
            }
    return out


def _summarize_depth_interactions(
    models_res: Dict[str, Any],
    rnd_keys: Sequence[str],
    tr_keys: Sequence[str],
    taps: Sequence[str],
) -> Dict[str, Any]:
    """Compute Random(3) avg, PT delta vs Random(3), and I_R = delta_R - delta_R0 at every depth."""
    out: Dict[str, Any] = {}
    for task in ("4cls", "2cls"):
        out[task] = {}
        for split, ps_key in (("loso", "per_subject_loso"), ("te", "per_subject_te")):
            out[task][split] = {}
            for tap in taps:
                tap_out: Dict[str, Any] = {}
                uniq_s = sorted(models_res[rnd_keys[0]][tap]["eval"][task]["R0_valid_mean"][ps_key].keys())
                rnd_maps: Dict[str, Dict[str, float]] = {}
                for rk in MODEL_READOUTS:
                    rnd_maps[rk] = {
                        s: float(np.mean([models_res[k][tap]["eval"][task][rk][ps_key][s] for k in rnd_keys]))
                        for s in uniq_s
                    }
                for rk in MODEL_READOUTS:
                    row: Dict[str, Any] = {
                        "random_ba": float(np.mean(list(rnd_maps[rk].values()))),
                        "models": {},
                    }
                    for mk in tr_keys:
                        pm = models_res[mk][tap]["eval"][task][rk][ps_key]
                        pm_r0 = models_res[mk][tap]["eval"][task]["R0_valid_mean"][ps_key]
                        st_d = _exact_sign_flip_and_boot(pm, rnd_maps[rk])
                        d_r_s = {s: pm[s] - rnd_maps[rk][s] for s in uniq_s}
                        d_r0_s = {s: pm_r0[s] - rnd_maps["R0_valid_mean"][s] for s in uniq_s}
                        st_ir = _exact_sign_flip_and_boot(d_r_s, d_r0_s)
                        row["models"][mk] = {
                            "ba": float(np.mean(list(pm.values()))),
                            "delta_pp": st_d["delta_pp"],
                            "delta_ci95": [st_d["ci_low_pp"], st_d["ci_high_pp"]],
                            "delta_p_flip": st_d["p_exact_flip"],
                            "delta_wtl": _wtl(pm, rnd_maps[rk]),
                            "interaction_pp": st_ir["delta_pp"],
                            "interaction_ci95": [st_ir["ci_low_pp"], st_ir["ci_high_pp"]],
                            "interaction_p_flip": st_ir["p_exact_flip"],
                            "interaction_wtl": _wtl(d_r_s, d_r0_s),
                        }
                    tap_out[rk] = row
                out[task][split][tap] = tap_out
    return out


# ---------------------------------------------------------------------------
# Track runner (29M default OR Stage 2 5M --arch-l1-dirs mode)
# ---------------------------------------------------------------------------
def _parse_arch_l1_dirs(items: Sequence[str]) -> List[Tuple[str, Path]]:
    pairs: List[Tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"--arch-l1-dirs entry must be name=/path/to/l1_bundle, got {item!r}")
        name, path_s = item.split("=", 1)
        p = Path(path_s).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"L1 bundle directory not found: {p}")
        pairs.append((name.strip(), p))
    return pairs


def _prepare_raw_references(
    sess_records,
    track_name: str,
    bp: Tuple[float, float],
    nt: Tuple[float, ...],
    dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequence[str], Dict[str, Any]]:
    p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=bp, notches=nt)
    covs, _covs_tn, y_c, s_c, _ = _build_bnci_covariances(sess_records, bp, nt)
    assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)
    d0a_oas = covs.astype(np.float64)
    d0b_raw, d0b_tcent = _extract_d0b_raw_patch_grams(p, v)
    logv_d0a = _spd_log_vec(d0a_oas).astype(np.float64)
    logv_d0b_raw = _spd_log_vec(d0b_raw.astype(np.float64)).astype(np.float64)
    logv_d0b_tcent = _spd_log_vec(d0b_tcent.astype(np.float64)).astype(np.float64)
    refs = {
        "d0a_oas": d0a_oas,
        "d0b_raw": d0b_raw,
        "d0b_tcent": d0b_tcent,
        "logv_d0a": logv_d0a,
        "logv_d0b_raw": logv_d0b_raw,
        "logv_d0b_tcent": logv_d0b_tcent,
        "eval_D0a": _eval_gram_r5b_r6(d0a_oas, y, subjs, sess_arr, dev),
        "eval_D0b_raw": _eval_gram_r5b_r6(d0b_raw, y, subjs, sess_arr, dev),
        "eval_D0b_tcent": _eval_gram_r5b_r6(d0b_tcent, y, subjs, sess_arr, dev),
        "sim_D0b_raw_vs_D0a_oas": _matrix_similarity(d0b_raw, d0a_oas, logv_b=logv_d0a),
        "sim_D0b_tcent_vs_D0a_oas": _matrix_similarity(d0b_tcent, d0a_oas, logv_b=logv_d0a),
        "eff_rank_D0a_oas": _gram_effective_rank(d0a_oas),
        "eff_rank_D0b_raw": _gram_effective_rank(d0b_raw),
        "eff_rank_D0b_tcent": _gram_effective_rank(d0b_tcent),
    }
    return p, c, v, y, subjs, sess_arr, ch_names, refs


def _eval_d1_suite(
    p: np.ndarray,
    v: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sess_arr: np.ndarray,
    refs: Dict[str, Any],
    hidden_size: int,
    dev: torch.device,
) -> Dict[str, Any]:
    seeds_out: Dict[str, Any] = {}
    for sd in D1_SEEDS:
        vm, gr, gt, rms = _extract_d1_random_linear(p, v, hidden_size=hidden_size, seed=sd)
        seeds_out[f"seed_{sd}"] = {
            "similarity": _compare_to_raw(
                gr, gt,
                refs["d0a_oas"], refs["d0b_raw"], refs["d0b_tcent"],
                refs["logv_d0a"], refs["logv_d0b_raw"], refs["logv_d0b_tcent"],
            ),
            "token_rms": rms,
            "eval": _eval_r0_r5b_r6(vm, gt, y, subjs, sess_arr, dev),
        }
    return {
        "hidden_size": hidden_size,
        "seeds": seeds_out,
        "mean_similarity": _avg_sim_across_seeds([seeds_out[f"seed_{sd}"]["similarity"] for sd in D1_SEEDS]),
        "mean_ba": {
            task: {
                split: {
                    rk: float(np.mean([seeds_out[f"seed_{sd}"]["eval"][task][rk][f"{split}_ba"] for sd in D1_SEEDS]))
                    for rk in MODEL_READOUTS
                }
                for split in ("loso", "te")
            }
            for task in ("4cls", "2cls")
        },
    }


def _summarize_stem_branches(
    stem_branch_raw: Dict[str, Dict[str, Any]],
    refs: Dict[str, Any],
) -> Dict[str, Any]:
    total_rms = sum(float(v["token_rms"]["mean_rms"]) for v in stem_branch_raw.values())
    denom = max(total_rms, 1e-12)
    out: Dict[str, Any] = {}
    for bname, bd in stem_branch_raw.items():
        mrms = float(bd["token_rms"]["mean_rms"])
        out[bname] = {
            "token_rms": bd["token_rms"],
            "rms_share": mrms / denom,
            "similarity": _compare_to_raw(
                bd["g_raw"], bd["g_tc"],
                refs["d0a_oas"], refs["d0b_raw"], refs["d0b_tcent"],
                refs["logv_d0a"], refs["logv_d0b_raw"], refs["logv_d0b_tcent"],
            ),
        }
    return out


def _eval_single_model_bundle(
    model: torch.nn.Module,
    p: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sess_arr: np.ndarray,
    ch_names: Sequence[str],
    refs: Dict[str, Any],
    dev: torch.device,
    *,
    want_d6: bool,
    batch_size: int,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    vm_d, gr_d, gt_d, rms_d, stem_br_raw = _extract_model_taps(
        model, p, c, v, ch_names, dev, tap_names=DEPTH_TAPS, no_residual=False, batch_size=batch_size
    )
    taps_out: Dict[str, Any] = {}
    for tname in DEPTH_TAPS:
        taps_out[tname] = {
            "similarity": _compare_to_raw(
                gr_d[tname], gt_d[tname],
                refs["d0a_oas"], refs["d0b_raw"], refs["d0b_tcent"],
                refs["logv_d0a"], refs["logv_d0b_raw"], refs["logv_d0b_tcent"],
            ),
            "token_rms": rms_d[tname],
            "eval": _eval_r0_r5b_r6(vm_d[tname], gt_d[tname], y, subjs, sess_arr, dev),
        }
    if stem_br_raw:
        taps_out["stem_branches"] = _summarize_stem_branches(stem_br_raw, refs)
    del vm_d, gr_d, gt_d, stem_br_raw

    d6_out: Optional[Dict[str, Any]] = None
    if want_d6:
        vm6, gr6, gt6, rms6, _ = _extract_model_taps(
            model, p, c, v, ch_names, dev, tap_names=D6_TAPS, no_residual=True, batch_size=batch_size
        )
        d6_out = {}
        for tname in D6_TAPS:
            d6_out[tname] = {
                "mechanism_intervention_only": True,
                "note": "No-residual skip ablation (LayerScale omitted; per-trial scalar RMS normalization over valid tokens after each subblock to prevent 0.02^L underflow into norm_eps/GRAM_EPS); NOT a fair architectural ranking.",
                "similarity": _compare_to_raw(
                    gr6[tname], gt6[tname],
                    refs["d0a_oas"], refs["d0b_raw"], refs["d0b_tcent"],
                    refs["logv_d0a"], refs["logv_d0b_raw"], refs["logv_d0b_tcent"],
                ),
                "token_rms": rms6[tname],
                "eval": _eval_r0_r5b_r6(vm6[tname], gt6[tname], y, subjs, sess_arr, dev),
            }
        del vm6, gr6, gt6
    return taps_out, d6_out


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def _fmt_sim(sim_dict: Dict[str, Any], pair_key: str) -> str:
    d = sim_dict[pair_key]
    return f"{d['frob_cos']['mean']:.3f} / {d['offdiag_cos']['mean']:.3f} / {d['logm_cos']['mean']:.3f}"


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# D0–D7 Depth-Wise Covariance Preservation & Random-Feature Decomposition",
        "",
        "> **Mechanism Test**: Tests whether random high-dimensional projections preserve raw EEG channel covariance via Johnson–Lindenstrauss (`H = XW => E[HH^T] ∝ XX^T`) and tracks how covariance similarity and `R0/R5b/R6` evolve across depth before vs after pretraining.",
        "> **D6 Caveat**: `D6_no_residual` is STRICTLY a **mechanism intervention** (skip connections ablated, scalar `LayerScale` omitted, per-trial scalar RMS normalization over valid tokens after each subblock to prevent `0.02^L` underflow into `RMSNorm` `norm_eps` / `GRAM_EPS` without altering inter-channel variance ratios; `token_rms` logged). Never rank `D6` fairly against intact architectures.",
        "> **Similarity triple**: `frob_cos / offdiag_cos / logm_cos` (per-trial mean over all BNCI trials; `trnorm_frob_cos` equals `frob_cos` up to FP precision because positive scalar trace normalization cancels inside cosine).",
        "> **Statistical note**: `D` latent dims are NOT `D` independent statistical observations; `T·D` is a normalization constant.",
        "",
    ]

    for track_name, td in payload.get("tracks", {}).items():
        lines.append(f"## Track: `{track_name}` (`mode={payload['mode']}`)")
        lines.append("")
        d0 = td["d0_raw"]
        lines.append("### `D0` Raw Baselines")
        lines.append("")
        lines.append("| Depth | `4cls` LOSO `R5b` / `R6` | `4cls` `T→E` `R5b` / `R6` | `2cls` LOSO `R5b` / `R6` | `2cls` `T→E` `R5b` / `R6` | `eff_rank` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for key, label, er_key in (
            ("eval_D0a", "D0a_raw_oas", "eff_rank_D0a_oas"),
            ("eval_D0b_raw", "D0b_raw_patch_raw", "eff_rank_D0b_raw"),
            ("eval_D0b_tcent", "D0b_raw_patch_tcent", "eff_rank_D0b_tcent"),
        ):
            ev = d0[key]
            lines.append(
                f"| `{label}` | {ev['4cls']['R5b_log_gram_tcent']['loso_ba']*100:.2f}% / {ev['4cls']['R6_latent_csp_lda']['loso_ba']*100:.2f}% | "
                f"{ev['4cls']['R5b_log_gram_tcent']['te_ba']*100:.2f}% / {ev['4cls']['R6_latent_csp_lda']['te_ba']*100:.2f}% | "
                f"{ev['2cls']['R5b_log_gram_tcent']['loso_ba']*100:.2f}% / {ev['2cls']['R6_latent_csp_lda']['loso_ba']*100:.2f}% | "
                f"{ev['2cls']['R5b_log_gram_tcent']['te_ba']*100:.2f}% / {ev['2cls']['R6_latent_csp_lda']['te_ba']*100:.2f}% | "
                f"{d0[er_key]['mean']:.2f} |"
            )
        lines.append(
            f"- `sim(D0b_raw, D0a_oas)` = `{_fmt_sim({'p': d0['sim_D0b_raw_vs_D0a_oas']}, 'p')}`; "
            f"`sim(D0b_tcent, D0a_oas)` = `{_fmt_sim({'p': d0['sim_D0b_tcent_vs_D0a_oas']}, 'p')}`"
        )
        lines.append("")

        if payload["mode"] == "29m":
            d1 = td["d1_rand_linear"]
            lines.append(f"### `D1` Pure Isotropic Random Linear Projection (`H=XW`, `D={d1['hidden_size']}`, 3 seeds)")
            lines.append("")
            lines.append(
                f"- `G_raw vs D0b_patch_raw`: `{_fmt_sim(d1['mean_similarity'], 'gram_raw_vs_D0b_patch_raw')}` | "
                f"`G_tcent vs D0b_patch_tcent`: `{_fmt_sim(d1['mean_similarity'], 'gram_tcent_vs_D0b_patch_tcent')}` | "
                f"`G_tcent vs D0a_oas`: `{_fmt_sim(d1['mean_similarity'], 'gram_tcent_vs_D0a_oas')}`"
            )
            mb = d1["mean_ba"]
            lines.append(
                f"- `4cls` LOSO: `R0={mb['4cls']['loso']['R0_valid_mean']*100:.2f}%`, `R5b={mb['4cls']['loso']['R5b_log_gram_tcent']*100:.2f}%`, `R6={mb['4cls']['loso']['R6_latent_csp_lda']*100:.2f}%` | "
                f"`2cls` LOSO: `R0={mb['2cls']['loso']['R0_valid_mean']*100:.2f}%`, `R5b={mb['2cls']['loso']['R5b_log_gram_tcent']*100:.2f}%`, `R6={mb['2cls']['loso']['R6_latent_csp_lda']*100:.2f}%`"
            )
            lines.append("")

            lines.append("### `D2–D5` & `D7` Covariance Similarity to Raw (`G_tcent vs D0b_tcent` & `G_raw vs D0a_oas`)")
            lines.append("")
            lines.append("| Depth | Random(3) `tcent vs D0b_tc` | C5 `tcent vs D0b_tc` | Final `tcent vs D0b_tc` | EMA `tcent vs D0b_tc` | Random(3) `eff_rank` | Final `eff_rank` |")
            lines.append("|---|---|---|---|---|---:|---:|")
            mres = td["models"]
            for tname in DEPTH_TAPS:
                rs = _avg_sim_across_seeds([mres[k][tname]["similarity"] for k in RANDOM_KEYS])
                lines.append(
                    f"| `{tname}` | {_fmt_sim(rs, 'gram_tcent_vs_D0b_patch_tcent')} | "
                    f"{_fmt_sim(mres['c5'][tname]['similarity'], 'gram_tcent_vs_D0b_patch_tcent')} | "
                    f"{_fmt_sim(mres['final_student'][tname]['similarity'], 'gram_tcent_vs_D0b_patch_tcent')} | "
                    f"{_fmt_sim(mres['final_ema'][tname]['similarity'], 'gram_tcent_vs_D0b_patch_tcent')} | "
                    f"{rs['eff_rank_tcent']['mean']:.2f} | {mres['final_student'][tname]['similarity']['eff_rank_tcent']['mean']:.2f} |"
                )
            lines.append("")

            # PatchStem branch decomposition (proj / conv_proj / spec_proj)
            br_sample = mres.get("final_student", {}).get("stem_branches") or {}
            if br_sample:
                lines.append("### `PatchStem` Branch Decomposition (`proj` / `conv_proj` / `spec_proj`)")
                lines.append("")
                lines.append("| Branch | Model | `mean_rms` | RMS share | `G_raw vs D0b_patch_raw` (`frob / off / logm`) | `eff_rank_raw` |")
                lines.append("|---|---|---:|---:|---|---:|")
                for bname in br_sample.keys():
                    r_rms = float(np.mean([mres[k]["stem_branches"][bname]["token_rms"]["mean_rms"] for k in RANDOM_KEYS]))
                    r_sh = float(np.mean([mres[k]["stem_branches"][bname]["rms_share"] for k in RANDOM_KEYS]))
                    r_sim = _avg_sim_across_seeds([mres[k]["stem_branches"][bname]["similarity"] for k in RANDOM_KEYS])
                    lines.append(
                        f"| `{bname}` | `Random(3)` | {r_rms:.4f} | {r_sh*100:.1f}% | "
                        f"{_fmt_sim(r_sim, 'gram_raw_vs_D0b_patch_raw')} | {r_sim['eff_rank_raw']['mean']:.2f} |"
                    )
                    for mk, mlbl in (("c5", "C5"), ("final_student", "Final"), ("final_ema", "EMA")):
                        mb = mres[mk]["stem_branches"][bname]
                        lines.append(
                            f"| `{bname}` | `{mlbl}` | {mb['token_rms']['mean_rms']:.4f} | {mb['rms_share']*100:.1f}% | "
                            f"{_fmt_sim(mb['similarity'], 'gram_raw_vs_D0b_patch_raw')} | {mb['similarity']['eff_rank_raw']['mean']:.2f} |"
                        )
                lines.append("")

            lines.append("### `D6` Random No-Residual **Mechanism Intervention** (NOT Fair Architectural Ranking)")
            lines.append("")
            lines.append("| Intervention Tap | `tcent vs D0b_tc` (`frob / off / logm`) | `eff_rank_tc` | `mean_rms` (`min_rms`) | `4cls` LOSO `R5b` / `R6` | `2cls` LOSO `R5b` / `R6` |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for tname in D6_TAPS:
                rs6 = _avg_sim_across_seeds([td["d6_no_residual"][k][tname]["similarity"] for k in RANDOM_KEYS])
                mrms = float(np.mean([td["d6_no_residual"][k][tname]["token_rms"]["mean_rms"] for k in RANDOM_KEYS]))
                mnrms = float(np.min([td["d6_no_residual"][k][tname]["token_rms"]["min_rms"] for k in RANDOM_KEYS]))
                b4_5 = float(np.mean([td["d6_no_residual"][k][tname]["eval"]["4cls"]["R5b_log_gram_tcent"]["loso_ba"] for k in RANDOM_KEYS])) * 100.0
                b4_6 = float(np.mean([td["d6_no_residual"][k][tname]["eval"]["4cls"]["R6_latent_csp_lda"]["loso_ba"] for k in RANDOM_KEYS])) * 100.0
                b2_5 = float(np.mean([td["d6_no_residual"][k][tname]["eval"]["2cls"]["R5b_log_gram_tcent"]["loso_ba"] for k in RANDOM_KEYS])) * 100.0
                b2_6 = float(np.mean([td["d6_no_residual"][k][tname]["eval"]["2cls"]["R6_latent_csp_lda"]["loso_ba"] for k in RANDOM_KEYS])) * 100.0
                lines.append(
                    f"| `{tname}` *(intervention)* | {_fmt_sim(rs6, 'gram_tcent_vs_D0b_patch_tcent')} | "
                    f"{rs6['eff_rank_tcent']['mean']:.2f} | {mrms:.4f} ({mnrms:.4f}) | "
                    f"{b4_5:.2f}% / {b4_6:.2f}% | {b2_5:.2f}% / {b2_6:.2f}% |"
                )
            lines.append("")

            lines.append("### Depth-Wise Decoding & Backbone × Readout Interaction (`I_R = Δ_R − Δ_R0`, 9-Fold LOSO)")
            lines.append("")
            inter = td["interactions"]
            for task in ("4cls", "2cls"):
                lines.append(f"#### `{task}` LOSO")
                lines.append("")
                lines.append("| Depth | Readout | Random(3) | C5 (`Δ`) | Final (`Δ`) | EMA (`Δ`) | `I_R(Final)` [CI95, p, W/T/L] |")
                lines.append("|---|---|---:|---:|---:|---:|---|")
                for tname in DEPTH_TAPS:
                    for rk in MODEL_READOUTS:
                        row = inter[task]["loso"][tname][rk]
                        c5 = row["models"]["c5"]
                        fin = row["models"]["final_student"]
                        ema = row["models"]["final_ema"]
                        ir_s = (
                            "— (ref)" if rk == "R0_valid_mean"
                            else f"{fin['interaction_pp']:+.2f} [{fin['interaction_ci95'][0]:+.2f}, {fin['interaction_ci95'][1]:+.2f}], p={fin['interaction_p_flip']:.4f}, {fin['interaction_wtl']}"
                        )
                        lines.append(
                            f"| `{tname}` | `{rk}` | {row['random_ba']*100:.2f}% | "
                            f"{c5['ba']*100:.2f}% ({c5['delta_pp']:+.2f}) | "
                            f"{fin['ba']*100:.2f}% ({fin['delta_pp']:+.2f}) | "
                            f"{ema['ba']*100:.2f}% ({ema['delta_pp']:+.2f}) | {ir_s} |"
                        )
                lines.append("")
        else:
            lines.append("### Stage 2 Multi-Architecture Comparison (`Random(3)` vs `Pretrained`)")
            lines.append("")
            lines.append("| Arm | Tap | Rnd `tcent vs D0b_tc` | PT `tcent vs D0b_tc` | `2cls` LOSO Rnd `R0 / R5b / R6` | `2cls` LOSO PT `R0 / R5b / R6` | `Δ_R0 / Δ_R5b / Δ_R6` |")
            lines.append("|---|---|---|---|---:|---:|---:|")
            for arm_name, ad in td["arms"].items():
                inter = ad["interactions"]
                for tname in ("D2a_stem_pre_norm", "D4_block_mid", "D5b_block_last_post"):
                    rs = _avg_sim_across_seeds([ad["models"][k][tname]["similarity"] for k in RANDOM_KEYS])
                    ps = ad["models"]["pretrained"][tname]["similarity"]
                    r_vals = [inter["2cls"]["loso"][tname][rk]["random_ba"] * 100.0 for rk in MODEL_READOUTS]
                    p_vals = [inter["2cls"]["loso"][tname][rk]["models"]["pretrained"]["ba"] * 100.0 for rk in MODEL_READOUTS]
                    d_vals = [inter["2cls"]["loso"][tname][rk]["models"]["pretrained"]["delta_pp"] for rk in MODEL_READOUTS]
                    lines.append(
                        f"| `{arm_name}` | `{tname}` | {_fmt_sim(rs, 'gram_tcent_vs_D0b_patch_tcent')} | "
                        f"{_fmt_sim(ps, 'gram_tcent_vs_D0b_patch_tcent')} | "
                        f"{r_vals[0]:.1f} / {r_vals[1]:.1f} / {r_vals[2]:.1f} | "
                        f"{p_vals[0]:.1f} / {p_vals[1]:.1f} / {p_vals[2]:.1f} | "
                        f"{d_vals[0]:+.1f} / {d_vals[1]:+.1f} / {d_vals[2]:+.1f} |"
                    )
            lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Dry-run assertions (run ONLY when no MPS job is sharing 8 GB RAM)
# ---------------------------------------------------------------------------
def _dry_run() -> int:
    print("[dry-run] verifying D0-D7, JL preservation, D6 restoration parity, LUNAEGNeoBERT support...", flush=True)
    torch.manual_seed(0)
    sess_records, _ = _load_bnci_sessions(subjects=(1, 2, 3))
    p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=(8.0, 30.0), notches=())
    covs, _, y_c, s_c, _ = _build_bnci_covariances(sess_records, (8.0, 30.0), ())
    assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)

    idx_parts = []
    for s in ("A01", "A02", "A03"):
        for c_id in (0, 1, 2, 3):
            idx_parts.append(np.where((subjs == s) & (sess_arr == "T") & (y == c_id))[0][:18])
            idx_parts.append(np.where((subjs == s) & (sess_arr == "E") & (y == c_id))[0][:6])
    idx = np.concatenate(idx_parts)
    p, c, v, y, subjs, sess_arr, covs = p[idx], c[idx], v[idx], y[idx], subjs[idx], sess_arr[idx], covs[idx]

    # 1. D0b & D1 JL preservation check (hidden_size=448 matching real 29M)
    d0a = covs.astype(np.float64)
    d0b_raw, d0b_tc = _extract_d0b_raw_patch_grams(p, v)
    lv_d0a = _spd_log_vec(d0a).astype(np.float64)
    lv_d0b_raw = _spd_log_vec(d0b_raw.astype(np.float64)).astype(np.float64)
    lv_d0b_tc = _spd_log_vec(d0b_tc.astype(np.float64)).astype(np.float64)
    vm1, gr1, gt1, rms1 = _extract_d1_random_linear(p, v, hidden_size=448, seed=42)
    sim1 = _matrix_similarity(gr1, d0b_raw, logv_b=lv_d0b_raw)
    assert sim1["frob_cos"]["mean"] > 0.90 and sim1["offdiag_cos"]["mean"] > 0.85, f"JL check failed: {sim1}"
    print(f"  [JL D1 vs D0b_raw] frob={sim1['frob_cos']['mean']:.4f} offdiag={sim1['offdiag_cos']['mean']:.4f} logm={sim1['logm_cos']['mean']:.4f} rms={rms1['mean_rms']:.4f} PASS")

    # 2. EEGNeoBERT D2a..D5b + D6 no-residual + exact restoration parity
    cfg = EEGModelConfig(
        hidden_size=64, num_hidden_layers=6, num_attention_heads=4, intermediate_size=128,
        patch_len=128, stem_type="hybrid", layer_types=tuple(["t", "s"] * 3),
        layer_scale_init=0.1, fix_init_weight=True,
        use_spd=False, use_legendre=False, use_query_unification=False,
    )
    model = _disable_sparse(EEGNeoBERT(cfg).eval())
    bp = torch.from_numpy(p[:4])
    bc = torch.from_numpy(c[:4])
    bv = torch.from_numpy(v[:4])
    with torch.inference_mode():
        st_ref = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
        with _no_residual_encoder(model):
            st_nores = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
        st_post = model(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
    div = float(torch.max(torch.abs(st_ref[5] - st_nores[5])).item())
    restore_err = float(max(torch.max(torch.abs(a - b)).item() for a, b in zip(st_ref, st_post)))
    assert div > 1e-2 and restore_err == 0.0, f"D6 EEGNeoBERT failed: div={div}, restore={restore_err}"
    print(f"  [D6 EEGNeoBERT] div_from_res={div:.4f} restore_err={restore_err} PASS")

    vm_d, gr_d, gt_d, rms_d, stem_br_raw = _extract_model_taps(model, p, c, v, ch_names, torch.device("cpu"), tap_names=DEPTH_TAPS, no_residual=False, batch_size=32)
    stem_diff = float(np.max(np.abs(vm_d["D2a_stem_pre_norm"] - vm_d["D2b_stem_post_norm"])))
    assert stem_diff > 1e-4, f"D2a vs D2b identical: {stem_diff}"
    for tname in DEPTH_TAPS:
        assert float(np.min(np.linalg.eigvalsh(gt_d[tname]))) > 0.0 and np.all(np.isfinite(vm_d[tname]))
    print(f"  [D2a/D2b] max|pre-post|={stem_diff:.4f} PASS")

    refs_dry = {
        "d0a_oas": d0a, "d0b_raw": d0b_raw, "d0b_tcent": d0b_tc,
        "logv_d0a": lv_d0a, "logv_d0b_raw": lv_d0b_raw, "logv_d0b_tcent": lv_d0b_tc,
    }
    expected_br = ("proj", "conv_proj", "spec_proj")
    assert tuple(stem_br_raw.keys()) == expected_br, f"Unexpected stem branches: {list(stem_br_raw.keys())}"
    br_sum = _summarize_stem_branches(stem_br_raw, refs_dry)
    for bname in expected_br:
        brms = br_sum[bname]["token_rms"]["mean_rms"]
        bfrob = br_sum[bname]["similarity"]["gram_raw_vs_D0b_patch_raw"]["frob_cos"]["mean"]
        assert np.isfinite(brms) and brms > 0.0 and np.isfinite(bfrob), f"Bad branch {bname}: rms={brms}, frob={bfrob}"
    print(
        "  [stem-branches] "
        + " ".join(
            f"{b}:rms={br_sum[b]['token_rms']['mean_rms']:.3f}/frob={br_sum[b]['similarity']['gram_raw_vs_D0b_patch_raw']['frob_cos']['mean']:.3f}"
            for b in expected_br
        )
        + " PASS"
    )

    vm6, _gr6, gt6, rms6, _ = _extract_model_taps(model, p, c, v, ch_names, torch.device("cpu"), tap_names=D6_TAPS, no_residual=True, batch_size=32)
    for tname in D6_TAPS:
        assert rms6[tname]["mean_rms"] > 1e-3 and np.all(np.isfinite(vm6[tname])) and float(np.min(np.linalg.eigvalsh(gt6[tname]))) > 0.0
    print(f"  [D6 rms] b1={rms6['D6_b1']['mean_rms']:.4f} bmid={rms6['D6_bmid']['mean_rms']:.4f} blast={rms6['D6_blast']['mean_rms']:.4f} PASS")

    # 3. LUNAEGNeoBERT smoke check (D2a..D5b + D6 restoration parity)
    luna_cfg = EEGModelConfig(
        hidden_size=64, num_hidden_layers=6, num_attention_heads=4, intermediate_size=128,
        patch_len=128, stem_type="linear", layer_types=tuple(["t", "s"] * 3),
        layer_scale_init=0.1, fix_init_weight=True,
        use_spd=False, use_legendre=False, use_query_unification=False, num_queries=8,
    )
    luna = _disable_sparse(LUNAEGNeoBERT(luna_cfg).eval())
    with torch.inference_mode():
        lr_ref = luna(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
        with _no_residual_encoder(luna):
            lr_nores = luna(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
        lr_post = luna(bp.reshape(4, -1, 128), coords=bc.reshape(4, -1, 4), valid=bv.reshape(4, -1), grid=(8, 22))
    l_div = float(torch.max(torch.abs(lr_ref[5] - lr_nores[5])).item())
    l_rest = float(max(torch.max(torch.abs(a - b)).item() for a, b in zip(lr_ref, lr_post)))
    assert l_div > 1e-2 and l_rest == 0.0, f"D6 LUNA failed: div={l_div}, restore={l_rest}"
    print(f"  [D6 LUNAEGNeoBERT] div_from_res={l_div:.4f} restore_err={l_rest} PASS")

    # 4. End-to-end similarity & R0/R5b/R6 evaluation on subset
    refs = {
        "d0a_oas": d0a, "d0b_raw": d0b_raw, "d0b_tcent": d0b_tc,
        "logv_d0a": lv_d0a, "logv_d0b_raw": lv_d0b_raw, "logv_d0b_tcent": lv_d0b_tc,
    }
    sim_b = _compare_to_raw(gr_d["D4_block_mid"], gt_d["D4_block_mid"], d0a, d0b_raw, d0b_tc, lv_d0a, lv_d0b_raw, lv_d0b_tc)
    ev = _eval_r0_r5b_r6(vm_d["D4_block_mid"], gt_d["D4_block_mid"], y, subjs, sess_arr, torch.device("cpu"))
    assert np.isfinite(ev["4cls"]["R5b_log_gram_tcent"]["loso_ba"]) and np.isfinite(ev["2cls"]["R6_latent_csp_lda"]["te_ba"])
    print(f"  [eval D4] sim_tc={sim_b['gram_tcent_vs_D0b_patch_tcent']['frob_cos']['mean']:.3f} 2cls R0={ev['2cls']['R0_valid_mean']['loso_ba']*100:.1f}% R5b={ev['2cls']['R5b_log_gram_tcent']['loso_ba']*100:.1f}% R6={ev['2cls']['R6_latent_csp_lda']['loso_ba']*100:.1f}% PASS")
    print("[dry-run] PASS", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--finalize-only", action="store_true", help="Recompute interactions & Markdown from existing out-json")
    parser.add_argument("--tracks", type=str, default="B3_mi_8_30,B0_native")
    parser.add_argument("--arch-l1-dirs", nargs="*", default=None, help="Optional Stage 2 5M mode: name=/path/to/l1_bundle ...")
    parser.add_argument("--weight-kind", choices=("student", "ema"), default="student")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_DEFAULT)
    args = parser.parse_args()

    if args.dry_run:
        return _dry_run()

    if args.finalize_only:
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        for _tn, _td in payload.get("tracks", {}).items():
            if payload.get("mode") == "29m" and _td.get("models"):
                _td["interactions"] = _summarize_depth_interactions(
                    _td["models"], RANDOM_KEYS, TRAINED_KEYS, DEPTH_TAPS
                )
            elif payload.get("mode") == "arch_5m" and _td.get("arms"):
                for _arm, _ad in _td["arms"].items():
                    if _ad.get("models"):
                        _ad["interactions"] = _summarize_depth_interactions(
                            _ad["models"], RANDOM_KEYS, ("pretrained",), DEPTH_TAPS
                        )
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        args.out_md.write_text(_render_md(payload), encoding="utf-8")
        print(f"[done] finalized {args.out_json} and {args.out_md}")
        return 0

    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    track_names = [t.strip() for t in args.tracks.split(",") if t.strip()]
    for tn in track_names:
        if tn not in TRACK_SPECS:
            raise ValueError(f"Unknown track {tn!r}; supported: {sorted(TRACK_SPECS)}")

    arch_specs = _parse_arch_l1_dirs(args.arch_l1_dirs) if args.arch_l1_dirs else []
    mode = "arch_5m" if arch_specs else "29m"
    cfg_29m = _load_configs()[0] if mode == "29m" else None
    sess_records, _ = _load_bnci_sessions()

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-covariance-depth-decomp/1",
        "mode": mode,
        "weight_kind": args.weight_kind,
        "gram_shrink": GRAM_SHRINK,
        "gram_eps": GRAM_EPS,
        "d6_caveat": "D6_no_residual is strictly a mechanism intervention (LayerScale omitted; per-trial scalar RMS normalization over valid tokens after each subblock to prevent 0.02^L underflow into norm_eps/GRAM_EPS); never rank fairly against intact architectures.",
        "tracks": {},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)

    for tn in track_names:
        bp, nt = TRACK_SPECS[tn]
        tt = time.perf_counter()
        p, c, v, y, subjs, sess_arr, ch_names, refs = _prepare_raw_references(sess_records, tn, bp, nt, dev)
        _clear_mps_cache(dev)
        d0_serial = {k: v for k, v in refs.items() if not isinstance(v, np.ndarray)}
        print(f"[track] {tn} prepared D0a/D0b references in {time.perf_counter()-tt:.1f}s", flush=True)

        if mode == "29m":
            assert cfg_29m is not None
            hidden_dim = int(cfg_29m.hidden_size)
            d1_res = _eval_d1_suite(p, v, y, subjs, sess_arr, refs, hidden_size=hidden_dim, dev=dev)
            _clear_mps_cache(dev)
            print(
                f"  [{tn}] D1_rand_linear (D={hidden_dim}) | G_raw vs D0b_raw frob={d1_res['mean_similarity']['gram_raw_vs_D0b_patch_raw']['frob_cos']['mean']:.3f} "
                f"off={d1_res['mean_similarity']['gram_raw_vs_D0b_patch_raw']['offdiag_cos']['mean']:.3f} | "
                f"2cls LOSO R5b={d1_res['mean_ba']['2cls']['loso']['R5b_log_gram_tcent']*100:.2f}% R6={d1_res['mean_ba']['2cls']['loso']['R6_latent_csp_lda']*100:.2f}%",
                flush=True,
            )

            models_res: Dict[str, Any] = {}
            d6_res: Dict[str, Any] = {}
            payload["tracks"][tn] = {
                "d0_raw": d0_serial,
                "d1_rand_linear": d1_res,
                "models": models_res,
                "d6_no_residual": d6_res,
                "interactions": {},
            }
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            for mname in MODEL_ORDER:
                tm = time.perf_counter()
                mod = _load_one_29m_model(mname, cfg_29m, dev)
                want_d6 = mname in RANDOM_KEYS
                taps_out, d6_out = _eval_single_model_bundle(
                    mod, p, c, v, y, subjs, sess_arr, ch_names, refs, dev,
                    want_d6=want_d6, batch_size=args.batch_size,
                )
                _free_model(mod, dev)
                models_res[mname] = taps_out
                if d6_out is not None:
                    d6_res[mname] = d6_out
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                s4 = taps_out["D4_block_mid"]["similarity"]["gram_tcent_vs_D0b_patch_tcent"]["frob_cos"]["mean"]
                e2 = taps_out["D4_block_mid"]["eval"]["2cls"]
                print(
                    f"  [{tn}] {mname:14s} ({time.perf_counter()-tm:5.1f}s) | D4 frob={s4:.3f} | "
                    f"2cls LOSO R0={e2['R0_valid_mean']['loso_ba']*100:.2f} R5b={e2['R5b_log_gram_tcent']['loso_ba']*100:.2f} R6={e2['R6_latent_csp_lda']['loso_ba']*100:.2f}",
                    flush=True,
                )

            payload["tracks"][tn]["interactions"] = _summarize_depth_interactions(
                models_res, RANDOM_KEYS, TRAINED_KEYS, DEPTH_TAPS
            )
        else:
            arms_out: Dict[str, Any] = {}
            payload["tracks"][tn] = {"d0_raw": d0_serial, "arms": arms_out}
            comp = "teacher_ema" if args.weight_kind == "ema" else "student"
            for arm_name, l1_dir in arch_specs:
                arm_models: Dict[str, Any] = {}
                arm_d6: Dict[str, Any] = {}
                arms_out[arm_name] = {
                    "l1_dir": str(l1_dir),
                    "models": arm_models,
                    "d6_no_residual": arm_d6,
                    "interactions": {},
                }
                # Load pretrained first (1 model at a time on MPS)
                tm = time.perf_counter()
                pt_mod = _disable_sparse(load_l1_trunk(l1_dir, component=comp, device=dev)[0])
                arm_models["pretrained"], _ = _eval_single_model_bundle(
                    pt_mod, p, c, v, y, subjs, sess_arr, ch_names, refs, dev,
                    want_d6=False, batch_size=args.batch_size,
                )
                _free_model(pt_mod, dev)
                args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                print(f"  [{tn}] {arm_name}/pretrained ({time.perf_counter()-tm:5.1f}s)", flush=True)

                for rkey in RANDOM_KEYS:
                    tm = time.perf_counter()
                    seed = int(rkey.split("_")[1])
                    tmpl = load_l1_trunk(l1_dir, component=comp, device=torch.device("cpu"))[0]
                    rm = make_random_init_reference(tmpl, seed=seed)
                    del tmpl
                    gc.collect()
                    rm = _disable_sparse(rm.to(dev))
                    taps_out, d6_out = _eval_single_model_bundle(
                        rm, p, c, v, y, subjs, sess_arr, ch_names, refs, dev,
                        want_d6=True, batch_size=args.batch_size,
                    )
                    _free_model(rm, dev)
                    arm_models[rkey] = taps_out
                    if d6_out is not None:
                        arm_d6[rkey] = d6_out
                    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    print(f"  [{tn}] {arm_name}/{rkey} ({time.perf_counter()-tm:5.1f}s)", flush=True)

                arms_out[arm_name]["interactions"] = _summarize_depth_interactions(
                    arm_models, RANDOM_KEYS, ("pretrained",), DEPTH_TAPS
                )

        del p, c, v, refs
        gc.collect()
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] wrote {args.out_json} and {args.out_md} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
