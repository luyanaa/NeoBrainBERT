#!/usr/bin/env python3
"""Unified offline diagnostic & downstream evaluation suite for NeoBrainBERT-29M v0.2.

Supports three modes:
  baselines  Evaluate shared 3-seed matched Random baselines (plus optional
             29M v0.1 C5 / Final Student / Final EMA anchors) once into
             ``<out-dir>/baselines/reference_baselines.json``.
  milestone  Evaluate one or more immutable L1 milestone bundles (e.g.
             ``T29V2_000000M, T29V2_000500M, ..., FINAL``) into
             ``<out-dir>/milestones/<variant>/<label>.json``.
  dry-run    Fast CPU synthetic self-test verifying Parseval W1/W2, strict
             step-0 guard, non-destructive W_gamma restoration, invalid-channel
             Gram isolation, and output schema integrity.

Scientific & engineering guarantees:
  - Strictly ONE model in memory / on MPS at a time (8 GB Mac unified RAM safe).
  - Immutable ``student.safetensors`` / ``teacher_ema.safetensors``: post-hoc
    ``W_gamma`` interventions run inside a non-destructive context manager that
    asserts bit-exact restoration of ``model.stem.proj.weight``.
  - Strict separation of ``native`` (``gamma=1.0``,
    ``posthoc_counterfactual_intervention=False``) and ``posthoc_interventions``
    (``posthoc_counterfactual_intervention=True``).
  - Explicit ``benchmark_role``: ``bnci2014_001`` & ``eegmmidb`` tagged
    ``"development"``; ``sleep_edf``, ``chb_mit``, ``siena`` tagged
    ``"confirmation"``.
  - Explicit ``overlap_status = "unresolved"`` (never ``"OOD-Unseen"``).
  - Fails loudly if ``w123`` runs on a ``step > 0`` milestone without a valid
    paired ``step == 0`` ``--step0-bundle``.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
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
from safetensors.torch import load_file
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from torch.nn import functional as F

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.eval_suite.datasets import (
    load_chb_mit,
    load_eegmmidb,
    load_siena,
    load_sleep_edf,
)
from neobert.eeg.eval_suite.schema import (
    BlockedDatasetResult,
    EvalEpochDataset,
    split_fingerprint,
    subject_grouped_kfold_splits,
    subject_loso_splits,
)
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import _strip_trunk_prefix, load_l1_trunk
from neobert.eeg.probe import fit_sklearn_linear_probe
from scripts.ablation_5m.audit_stage3_v1_v2 import PROTO_DIR, _align_trials, _disable_sparse
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    _build_bnci_track_inputs,
    _load_bnci_sessions,
)
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import _fit_newton_cg_mps
from scripts.ablation_5m.eval_covariance_depth_decomp import (
    _extract_d0b_raw_patch_grams,
    _gram_effective_rank,
    _matrix_similarity,
)
from scripts.ablation_5m.eval_patchstem_decomp import _eval_4_readouts
from scripts.ablation_5m.eval_preproc_sensitivity_29m import (
    _eval_cv_c1,
    _extract_full,
    _prep_protocol_inputs,
)
from scripts.ablation_5m.eval_spectral_intervention import (
    _build_w3_band_patches,
    _build_w3a_patch_dft,
    _eval_w3_generic,
    _eval_w3_model,
    _eval_w3b_nonlinear,
    _extract_taps_general,
    _parseval_weight_audit,
    _w3b_analytical_gain,
    _w3b_freq_grid,
)
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import (
    GRAM_EPS,
    GRAM_SHRINK,
    _batch_gram_np,
)
from scripts.run_alignment_v2_29m import (
    _extract_multi_readout,
    _precompute_windows,
    _probe_linear_oof,
    _score_oof,
    _strip_subj_map,
)
from scripts.v0_2_29m.checkpoint_utils import read_l1_metrics
from scripts.v0_2_29m.export_spectral_variants import build_spectral_variant_matrix

SCHEMA_VERSION = "neobrainbert-29m-v0-2-milestone-eval/1"
OVERLAP_STATUS = "unresolved"
OVERLAP_DOC = "evaluation/v0_2_29m/OVERLAP_AUDIT_29M_V0_2.md"

BENCHMARK_ROLES: Dict[str, str] = {
    "bnci2014_001": "development",
    "eegmmidb": "development",
    "sleep_edf": "confirmation",
    "chb_mit": "confirmation_pilot",
    "siena": "confirmation_pilot",
}

DEFAULT_DATA_ROOT = REPO_ROOT / "evaluation" / "alignment_v2" / "data"
DEFAULT_OUT_DIR = REPO_ROOT / "evaluation" / "v0_2_29m"
DEFAULT_REF_CONFIG_BUNDLE = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "final_L1"
DEFAULT_V01_C5_BUNDLE = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "C5"

BNCI_TRACK_MAP: Dict[str, Tuple[str, Tuple[float, float], Tuple[float, ...], bool]] = {
    "b3": ("B3_mi_8_30", (8.0, 30.0), (), False),
    "b0": ("B0_native", (0.5, 45.0), (50.0, 60.0), False),
    "b6": ("B6_eog_regressed_native", (0.5, 45.0), (50.0, 60.0), True),
}
EEGMMIDB_TRACK_MAP: Dict[str, str] = {
    "p2": "P2_native",
    "p3": "P3_clean_4_40",
}
DEFAULT_MODULES = ("w123", "gram", "bnci", "eegmmidb", "sleep_edf", "seizure")
ALL_MODULE_CHOICES = set(DEFAULT_MODULES)


# ---------------------------------------------------------------------------
# Utilities: atomic IO, device hygiene, non-destructive W_gamma intervention
# ---------------------------------------------------------------------------
def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dev = torch.device(arg)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    return dev


def _free_model(model: Optional[torch.nn.Module], dev: torch.device) -> None:
    if model is not None:
        del model
    gc.collect()
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _disable_sparse_for_dev(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    if dev.type == "mps":
        _disable_sparse(model)
    return model


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _regime_name(gamma: float) -> str:
    if abs(gamma - 1.0) < 1e-12:
        return "native"
    tag = f"{int(round(gamma * 100)):03d}"
    return f"posthoc_gamma_{tag}"


@contextmanager
def apply_spectral_gamma(model: torch.nn.Module, gamma: float) -> Iterator[Dict[str, Any]]:
    """Non-destructively apply Frobenius-preserving SVD spectral scaling ``W_gamma``.

    Restores ``model.stem.proj.weight`` identically in ``finally`` and asserts
    bit-exact equality. ``gamma == 1.0`` is an exact no-op.
    """
    if abs(float(gamma) - 1.0) < 1e-12:
        yield {"gamma": 1.0, "posthoc_counterfactual_intervention": False}
        return
    if float(gamma) < 0.0 or float(gamma) > 1.0:
        raise ValueError(f"Expected gamma in [0.0, 1.0], got {gamma}")

    w_param = model.stem.proj.weight
    w_saved = w_param.data.clone()
    w_np = w_saved.detach().float().cpu().numpy().astype(np.float64)
    w_new_np, c_gamma, stats = build_spectral_variant_matrix(w_np, float(gamma))
    w_new_t = torch.from_numpy(w_new_np).to(device=w_saved.device, dtype=w_saved.dtype).contiguous()
    w_param.data.copy_(w_new_t)
    try:
        yield {
            **stats,
            "c_gamma": float(c_gamma),
            "posthoc_counterfactual_intervention": True,
        }
    finally:
        w_param.data.copy_(w_saved)
        if not torch.equal(w_param.data, w_saved):
            raise RuntimeError("CRITICAL: apply_spectral_gamma failed bit-exact weight restoration!")


def _load_step0_proj_weight(
    *,
    step0_bundle: Optional[Path],
    current_bundle: Optional[Path],
    current_step: Optional[int],
    component: str,
) -> Tuple[Optional[torch.Tensor], Optional[str]]:
    """Strictly resolve and validate paired Step-0 ``stem.proj.weight``.

    Raises ``ValueError`` if ``current_step > 0`` and ``step0_bundle`` is
    missing or does not have ``step == 0``.
    """
    if current_step is not None and current_step > 0:
        if step0_bundle is None:
            raise ValueError(
                f"w123 on step={current_step} bundle ({current_bundle}) strictly requires --step0-bundle "
                "pointing to the paired step==0 T29V2_000000M bundle."
            )
        s0_info = read_l1_metrics(step0_bundle, verify=False)
        if int(s0_info["step"]) != 0:
            raise ValueError(
                f"--step0-bundle ({step0_bundle}) has step={s0_info['step']} (expected 0)."
            )
        s0_st = step0_bundle / "student.safetensors"
        if not s0_st.is_file():
            raise FileNotFoundError(f"missing student.safetensors in --step0-bundle: {step0_bundle}")
        sd0 = load_file(str(s0_st), device="cpu")
        k_proj = [k for k in sd0 if k.endswith("stem.proj.weight")]
        if len(k_proj) != 1:
            raise RuntimeError(f"expected 1 stem.proj.weight in {s0_st}, got {k_proj}")
        return sd0[k_proj[0]].float().clone(), str(s0_st)

    if current_step == 0 and current_bundle is not None:
        s0_path = step0_bundle / "student.safetensors" if step0_bundle is not None else (current_bundle / "student.safetensors")
        if step0_bundle is not None:
            s0_info = read_l1_metrics(step0_bundle, verify=False)
            if int(s0_info["step"]) != 0:
                raise ValueError(f"--step0-bundle ({step0_bundle}) has step={s0_info['step']} (expected 0).")
        if s0_path.is_file():
            sd0 = load_file(str(s0_path), device="cpu")
            k_proj = [k for k in sd0 if k.endswith("stem.proj.weight")]
            if len(k_proj) == 1:
                return sd0[k_proj[0]].float().clone(), str(s0_path)
    return None, None


def _load_prev_proj_weight(
    prev_bundle: Optional[Path], component: str
) -> Tuple[Optional[torch.Tensor], Optional[str]]:
    if prev_bundle is None:
        return None, None
    cand_ema = prev_bundle / "teacher_ema.safetensors"
    cand_stu = prev_bundle / "student.safetensors"
    p_path = cand_ema if (component == "teacher_ema" and cand_ema.is_file()) else cand_stu
    if not p_path.is_file():
        raise FileNotFoundError(f"missing weight file in --prev-bundle: {prev_bundle}")
    sd = load_file(str(p_path), device="cpu")
    k_proj = [k for k in sd if k.endswith("stem.proj.weight")]
    if len(k_proj) != 1:
        raise RuntimeError(f"expected 1 stem.proj.weight in {p_path}, got {k_proj}")
    return sd[k_proj[0]].float().clone(), str(p_path)


def _missing_tracks_for_module(
    bucket: Dict[str, Any],
    mod_name: str,
    requested_tracks: Sequence[str],
    track_map: Dict[str, Any],
) -> List[str]:
    existing = bucket.get(mod_name)
    if not isinstance(existing, dict) or not isinstance(existing.get("tracks"), dict):
        return list(requested_tracks)
    present = existing["tracks"]
    missing: List[str] = []
    for t in requested_tracks:
        spec = track_map[t]
        tname = spec[0] if isinstance(spec, tuple) else spec
        if tname not in present:
            missing.append(t)
    return missing


def _merge_track_module_result(existing: Dict[str, Any], new_res: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(existing)
    tracks = dict(existing.get("tracks", {}))
    tracks.update(new_res.get("tracks", {}))
    for k, v in new_res.items():
        if k != "tracks":
            merged[k] = v
    merged["tracks"] = tracks
    return merged


def _select_stratified_indices(subjs: np.ndarray, labels: np.ndarray, max_n: int, seed: int = 42) -> np.ndarray:
    n = int(len(labels))
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    keys = sorted({(str(s), int(y)) for s, y in zip(subjs.tolist(), labels.tolist())})
    per_bucket = max(1, max_n // max(len(keys), 1))
    picked: List[int] = []
    for s, y in keys:
        idx = np.nonzero((subjs == s) & (labels == y))[0]
        if idx.size <= per_bucket:
            picked.extend(idx.tolist())
        else:
            picked.extend(rng.choice(idx, size=per_bucket, replace=False).tolist())
    picked_arr = np.sort(np.asarray(sorted(set(picked)), dtype=np.int64))
    if picked_arr.size > max_n:
        picked_arr = np.sort(rng.choice(picked_arr, size=max_n, replace=False))
    elif picked_arr.size < max_n:
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), picked_arr, assume_unique=True)
        extra = rng.choice(rem, size=min(max_n - picked_arr.size, rem.size), replace=False)
        picked_arr = np.sort(np.concatenate([picked_arr, extra]))
    return picked_arr


# ---------------------------------------------------------------------------
# Module 1: W1 / W2 / W3 (Parseval weight, paired dW, real activation, sweep)
# ---------------------------------------------------------------------------
def compute_w123_module(
    model: torch.nn.Module,
    *,
    w0_proj: Optional[torch.Tensor],
    w0_source: Optional[str],
    w3_band_patches: Optional[Dict[str, np.ndarray]],
    w3a_dft_patches: Optional[Dict[str, np.ndarray]],
    w3a_dft_err: Optional[float],
    w3_max_id_err: Optional[float],
    dev: torch.device,
    run_w3b_nonlinear: bool = False,
    w_prev_proj: Optional[torch.Tensor] = None,
    w_prev_source: Optional[str] = None,
) -> Dict[str, Any]:
    wt = model.stem.proj.weight.detach().float().cpu().numpy().astype(np.float64)
    w1 = _parseval_weight_audit(wt)
    out: Dict[str, Any] = {
        "schema": "w123/1",
        "w1": w1,
        "w2_source": w0_source,
        "w2_alpha_vs_step0": None,
        "w2_dw": None,
        "w2_w_minus_alpha_w0": None,
        "w3b_analytical": _w3b_analytical_gain(wt, _w3b_freq_grid()),
    }
    if w0_proj is not None:
        w0 = w0_proj.detach().float().cpu().numpy().astype(np.float64)
        w0_norm_sq = max(float(np.sum(w0 * w0)), 1e-12)
        alpha = float(np.sum(wt * w0) / w0_norm_sq)
        dw = wt - w0
        out["w2_alpha_vs_step0"] = alpha
        out["w2_max_abs_dw"] = float(np.max(np.abs(dw)))
        if float(np.sum(dw ** 2)) <= 1e-24:
            out["w2_dw"] = {"zero_diff": True, "energy": 0.0, "max_abs": float(np.max(np.abs(dw)))}
            out["w2_w_minus_alpha_w0"] = {"zero_diff": True, "energy": 0.0}
        else:
            out["w2_dw"] = _parseval_weight_audit(dw)
            w_res = wt - alpha * w0
            out["w2_w_minus_alpha_w0"] = (
                {"zero_diff": True, "energy": 0.0}
                if float(np.sum(w_res ** 2)) <= 1e-24
                else _parseval_weight_audit(w_res)
            )
    if w_prev_proj is not None:
        # Lazy import avoids circular import with eval_w2_adjacent_and_w4.py
        from scripts.v0_2_29m.eval_w2_adjacent_and_w4 import compute_w2_interval_audit

        wp_np = w_prev_proj.detach().float().cpu().numpy().astype(np.float64)
        out["w2_prev_source"] = w_prev_source
        out["w2_prev_delta"] = compute_w2_interval_audit(wt, wp_np)
    if w3_band_patches is not None:
        from scripts.v0_2_29m.eval_w2_adjacent_and_w4 import compute_w4_singular_activation

        full_p = w3_band_patches["full"]
        out["w4_b0_native"] = compute_w4_singular_activation(
            wt, full_p, np.ones(full_p.shape[:3], dtype=bool), edge_n=16
        )
        out["w3_continuous_b0"] = {
            "max_additivity_err": w3_max_id_err,
            **_eval_w3_model(model, w3_band_patches, dev),
        }
        if run_w3b_nonlinear:
            bg = w3_band_patches["full"][: min(32, w3_band_patches["full"].shape[0])]
            out["w3b_nonlinear"] = _eval_w3b_nonlinear(model, bg, dev)
    if w3a_dft_patches is not None:
        bkeys = [k for k in w3a_dft_patches.keys() if k not in ("full", "residual")]
        out["w3a_patch_dft"] = {
            "max_recon_err": w3a_dft_err,
            **_eval_w3_generic(model, w3a_dft_patches, bkeys, dev),
        }
    return out


def _matrix_similarity_any_c(mats_a: np.ndarray, mats_b: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Use audited ``_matrix_similarity`` for C=22 BNCI; exact generic fallback for other C."""
    if int(mats_a.shape[-1]) == 22:
        return _matrix_similarity(mats_a, mats_b)
    a = mats_a.astype(np.float64)
    b = mats_b.astype(np.float64)
    n, c, _ = a.shape
    iu, ju = np.triu_indices(c)
    sc = np.where(iu == ju, 1.0, np.sqrt(2.0))

    def _log_vec(m: np.ndarray) -> np.ndarray:
        ms = 0.5 * (m + np.swapaxes(m, -1, -2))
        ew, ev = np.linalg.eigh(ms)
        ew = np.maximum(ew, 1e-12)
        lm = (ev * np.log(ew)[:, None, :]) @ np.swapaxes(ev, -1, -2)
        lm = 0.5 * (lm + np.swapaxes(lm, -1, -2))
        return lm[:, iu, ju] * sc[None, :]

    def _bcos(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        num = np.sum(x * y, axis=1)
        den = np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1e-12)
        cs = np.clip(num / den, -1.0, 1.0)
        return {"mean": float(np.mean(cs)), "std": float(np.std(cs))}

    off = ~np.eye(c, dtype=bool)
    return {
        "frob_cos": _bcos(a.reshape(n, c * c), b.reshape(n, c * c)),
        "offdiag_cos": _bcos(a[:, off], b[:, off]),
        "logm_cos": _bcos(_log_vec(a), _log_vec(b)),
    }


# ---------------------------------------------------------------------------
# Module 2: D2a / D2b / D4 / D5b + All-12-Layer Gram & Branch Energy
# ---------------------------------------------------------------------------
def extract_gram_depth_profile(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    d0b_tcent: np.ndarray,
    dev: torch.device,
    *,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Capture D2a/D2b/block_0..L-1/D5b Gram similarity & valid-masked branch energy."""
    n, tn, cn, _pl = patches.shape
    num_layers = int(model.config.num_hidden_layers)
    layer_types = list(model.config.layer_types) if model.config.layer_types is not None else ["?"] * num_layers
    mid_idx = max(0, num_layers // 2 - 1)
    tap_names = (
        ["stem_pre_norm", "stem_post_norm"]
        + [f"block_{i}" for i in range(num_layers)]
        + ["final_norm"]
    )
    grams: Dict[str, np.ndarray] = {t: np.empty((n, cn, cn), dtype=np.float32) for t in tap_names}

    # Branch RMS & exact algebraic cross-term energy over valid tokens
    sum_sq_l = 0.0
    sum_sq_c = 0.0
    sum_sq_s = 0.0
    sum_sq_sum = 0.0
    sum_valid_elems = 0.0

    cap: Dict[str, torch.Tensor] = {}
    h_pre = model.stem.norm.register_forward_pre_hook(
        lambda _m, inp: cap.__setitem__("stem_pre_norm", inp[0].detach())
    )
    h_post = model.stem.register_forward_hook(
        lambda _m, _i, out: cap.__setitem__("stem_post_norm", out.detach())
    )
    stem = model.stem
    try:
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                bp = torch.from_numpy(patches[start:end]).to(dev)
                bc = torch.from_numpy(coords[start:end]).to(dev)
                bv = torch.from_numpy(valid[start:end]).to(dev)
                bs = end - start
                tok = bp.reshape(bs, tn * cn, -1)
                vf = bv.reshape(bs, tn * cn, 1).to(torch.float32)
                n_v = float(vf.sum().item())
                h_dim = float(stem.proj.weight.shape[0])

                # Branch energy decomposition (strictly valid-masked)
                tok_b = tok
                if stem.patch_norm:
                    tok_b = F.layer_norm(tok_b, (tok_b.shape[-1],))
                hl = stem.proj(tok_b).float()
                hc = torch.zeros_like(hl)
                if stem.conv_branches is not None and stem.conv_proj is not None:
                    xc = tok_b.reshape(bs * tn * cn, 1, tok_b.shape[-1])
                    pooled = []
                    for br in stem.conv_branches:
                        ft = F.gelu(br(xc))
                        pooled.append(ft.mean(dim=-1))
                        pooled.append(ft.amax(dim=-1))
                    hc = stem.conv_proj(torch.cat(pooled, dim=-1).reshape(bs, tn * cn, -1)).float()
                hs = torch.zeros_like(hl)
                if stem.spec_proj is not None and stem.spec_norm is not None:
                    sp = torch.log1p(torch.fft.rfft(tok_b.float(), dim=-1).abs()).to(tok_b.dtype)
                    hs = stem.spec_proj(stem.spec_norm(sp)).float()
                hsum = hl + hc + hs
                sum_sq_l += float((hl.pow(2) * vf).sum().item())
                sum_sq_c += float((hc.pow(2) * vf).sum().item())
                sum_sq_s += float((hs.pow(2) * vf).sum().item())
                sum_sq_sum += float((hsum.pow(2) * vf).sum().item())
                sum_valid_elems += n_v * h_dim

                st = model(
                    tok,
                    coords=bc.reshape(bs, tn * cn, 4),
                    mask=None,
                    valid=bv.reshape(bs, tn * cn),
                    grid=(tn, cn),
                )
                t_map: Dict[str, torch.Tensor] = {
                    "stem_pre_norm": cap["stem_pre_norm"],
                    "stem_post_norm": cap["stem_post_norm"],
                    "final_norm": st[num_layers],
                }
                for i in range(num_layers):
                    t_map[f"block_{i}"] = st[i]
                bv_np = valid[start:end]
                for tname in tap_names:
                    h4_np = t_map[tname].float().cpu().numpy().reshape(bs, tn, cn, -1)
                    gt, _ = _batch_gram_np(h4_np, bv_np, center_time=True, lam=GRAM_SHRINK, eps=GRAM_EPS)
                    grams[tname][start:end] = gt.astype(np.float32)
                del st
                cap.clear()
    finally:
        h_pre.remove()
        h_post.remove()

    denom_e = max(sum_valid_elems, 1.0)
    diag_e = sum_sq_l + sum_sq_c + sum_sq_s
    cross_e = sum_sq_sum - diag_e
    branch_energy = {
        "linear_rms": float(np.sqrt(sum_sq_l / denom_e)),
        "conv_rms": float(np.sqrt(sum_sq_c / denom_e)),
        "spectral_rms": float(np.sqrt(sum_sq_s / denom_e)),
        "sum_pre_ln_rms": float(np.sqrt(sum_sq_sum / denom_e)),
        "conv_to_linear_rms_ratio": float(np.sqrt(sum_sq_c / max(sum_sq_l, 1e-12))),
        "spectral_to_linear_rms_ratio": float(np.sqrt(sum_sq_s / max(sum_sq_l, 1e-12))),
        "cross_term_over_sum_energy": float(cross_e / max(sum_sq_sum, 1e-12)),
    }

    layers_out: Dict[str, Any] = {}
    for tname in tap_names:
        sim = _matrix_similarity_any_c(grams[tname], d0b_tcent)
        er = _gram_effective_rank(grams[tname])
        ltype = "stem" if tname.startswith("stem") else ("norm" if tname == "final_norm" else layer_types[int(tname.split("_")[1])])
        layers_out[tname] = {
            "layer_type": ltype,
            "frob_cos": sim["frob_cos"],
            "offdiag_cos": sim["offdiag_cos"],
            "logm_cos": sim["logm_cos"],
            "gram_eff_rank": er,
        }

    key_depths = {
        "D2a_stem_pre_norm": layers_out["stem_pre_norm"],
        "D2b_stem_post_norm": layers_out["stem_post_norm"],
        "D4_mid_block5": layers_out[f"block_{mid_idx}"],
        "D4_mid_index": int(mid_idx),
        "D5b_final_norm": layers_out["final_norm"],
    }
    return {
        "n_trials": int(n),
        "branch_energy": branch_energy,
        "key_depths": key_depths,
        "layers": layers_out,
    }


# ---------------------------------------------------------------------------
# Module 3: BNCI2014_001 (development, B3 / B0 / B6, R0 / R2 / R5b / R6)
# ---------------------------------------------------------------------------
def run_bnci_eval(
    model: torch.nn.Module,
    bnci_cache: Dict[str, Dict[str, Any]],
    track_keys: Sequence[str],
    dev: torch.device,
) -> Dict[str, Any]:
    num_layers = int(model.config.num_hidden_layers)
    mid_idx = max(0, num_layers // 2 - 1)
    out: Dict[str, Any] = {
        "benchmark_role": BENCHMARK_ROLES["bnci2014_001"],
        "overlap_status": OVERLAP_STATUS,
        "tracks": {},
    }
    for tkey in track_keys:
        td = bnci_cache[tkey]
        tname = td["track_name"]
        vm_d, sd_d, g_d = _extract_taps_general(
            model,
            td["patches"],
            td["coords"],
            td["valid"],
            td["ch_names"],
            dev,
            tap_map_fn=lambda st, _cap, mi=mid_idx, nl=num_layers: {
                "mid_pre_norm": st[mi],
                "last_post_norm": st[nl],
            },
            tap_names=("mid_pre_norm", "last_post_norm"),
            batch_size=16,
        )
        taps_out: Dict[str, Any] = {}
        for tap in ("mid_pre_norm", "last_post_norm"):
            taps_out[tap] = _eval_4_readouts(
                vm_d[tap], sd_d[tap], g_d[tap],
                td["labels"], td["subjs"], td["sessions"], dev,
            )
        out["tracks"][tname] = {
            "n_trials": int(len(td["labels"])),
            "n_subjects": int(len(np.unique(td["subjs"]))),
            "eog_stats": td["eog_stats"],
            "taps": taps_out,
        }
    return out


# ---------------------------------------------------------------------------
# Module 4: EEGMMIDB (development, P2_native / P3_clean_4_40, 940 shared trials)
# ---------------------------------------------------------------------------
def run_eegmmidb_eval(
    model: torch.nn.Module,
    eegm_cache: Dict[str, Any],
    track_keys: Sequence[str],
    dev: torch.device,
) -> Dict[str, Any]:
    y_940 = eegm_cache["y_940"]
    subjs_940 = eegm_cache["subjs_940"]
    splits = eegm_cache["splits"]
    ch_names = eegm_cache["ch_names"]
    out: Dict[str, Any] = {
        "benchmark_role": BENCHMARK_ROLES["eegmmidb"],
        "overlap_status": OVERLAP_STATUS,
        "n_trials": int(len(y_940)),
        "n_subjects": int(len(set(subjs_940))),
        "tracks": {},
    }
    for tkey in track_keys:
        td = eegm_cache["tracks"][tkey]
        tname = td["track_name"]
        feats, _, _ = _extract_full(
            model, td["patches"], td["coords"], td["valid"], ch_names, dev
        )
        readouts: Dict[str, Any] = {}
        for rname in ("valid_mean_mid", "valid_mean_last", "valid_mean_mid_last", "lateralized_mid", "lateralized_last"):
            ba_cv, ba_c1 = _eval_cv_c1(feats[rname], y_940, subjs_940, splits, seed=42)
            readouts[rname] = {
                "inner_cv": {
                    "subject_macro_ba": float(np.mean(list(ba_cv.values()))),
                    "per_subject_ba": ba_cv,
                },
                "fixed_c1": {
                    "subject_macro_ba": float(np.mean(list(ba_c1.values()))),
                    "per_subject_ba": ba_c1,
                },
            }
        out["tracks"][tname] = {"readouts": readouts}
    return out


# ---------------------------------------------------------------------------
# Module 5: Sleep-EDF-20 (confirmation, native_p2, chunk_15s & native)
# ---------------------------------------------------------------------------
def _extract_sleep_or_seizure(
    model: torch.nn.Module,
    ds: EvalEpochDataset,
    precomp: Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[np.ndarray]],
    *,
    window_mode: str,
    batch_size: int,
    dev: torch.device,
) -> Dict[str, Any]:
    return _extract_multi_readout(
        model,
        ds,
        confound_filter="none",
        window_mode=window_mode,
        append_log_rms=False,
        batch_size=batch_size,
        dev=dev,
        want_tokens=False,
        want_lateralized=False,
        precomputed=precomp,
    )


def _probe_linear_oof_ncg(
    feats: np.ndarray,
    ds: EvalEpochDataset,
    splits: Sequence[Any],
    dev: torch.device,
    *,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0),
    inner_folds: int = 3,
    max_newton: int = 15,
    max_cg: int = 16,
    newton_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Exact unweighted L2 multinomial logistic probe via batched Newton-CG on torch/MPS."""
    x_all = np.asarray(feats, dtype=np.float32)
    y_all = np.asarray(ds.labels, dtype=np.int64)
    subjs = np.asarray(ds.subject_ids)
    n = int(len(ds))
    n_cls = int(ds.num_classes)
    grid = [float(c) for c in c_grid]
    oof = np.zeros((n, n_cls), dtype=np.float64)
    cov = np.zeros(n, dtype=bool)
    best_cs: List[float] = []

    for sp in splits:
        tr = sp.train_idx
        te = sp.test_idx
        x_tr, y_tr, s_tr = x_all[tr], y_all[tr], subjs[tr]
        best_c = grid[0]
        uniq_s = np.unique(s_tr)
        if len(grid) > 1 and uniq_s.size >= 2:
            n_sp = min(int(inner_folds), int(uniq_s.size))
            scores: Dict[float, List[float]] = {c: [] for c in grid}
            for ti, vi in GroupKFold(n_splits=n_sp).split(x_tr, y_tr, s_tr):
                if np.unique(y_tr[ti]).size < n_cls:
                    continue
                preds_m, _lg, _pr = _fit_newton_cg_mps(
                    x_tr[ti], y_tr[ti], x_tr[vi], grid, dev,
                    sample_weight=None,
                    max_newton=max_newton,
                    max_cg=max_cg,
                    newton_tol=newton_tol,
                    n_cls_force=n_cls,
                )
                svi = s_tr[vi]
                yvi = y_tr[vi]
                u_svi = np.unique(svi)
                for m_idx, c_val in enumerate(grid):
                    pm = preds_m[m_idx]
                    scores[c_val].append(
                        float(np.mean([balanced_accuracy_score(yvi[svi == g], pm[svi == g]) for g in u_svi]))
                    )
            best_sc = -float("inf")
            for c_val in grid:
                ms = float(np.mean(scores[c_val])) if scores[c_val] else -float("inf")
                if ms > best_sc + 1e-12:
                    best_sc = ms
                    best_c = c_val
        _preds_te, _lg_te, probs_te = _fit_newton_cg_mps(
            x_tr, y_tr, x_all[te], (best_c,), dev,
            sample_weight=None,
            max_newton=max_newton,
            max_cg=max_cg,
            newton_tol=newton_tol,
            n_cls_force=n_cls,
        )
        oof[te] = probs_te[0]
        cov[te] = True
        best_cs.append(best_c)

    scored = _score_oof(ds, oof, cov)
    scored["best_cs"] = best_cs
    scored["solver"] = "newton_cg_torch"
    return scored


def run_sleep_edf_eval(
    model: torch.nn.Module,
    sleep_cache: Dict[str, Any],
    window_modes: Sequence[str],
    dev: torch.device,
) -> Dict[str, Any]:
    ds = sleep_cache["ds"]
    splits = sleep_cache["splits"]
    precomp = sleep_cache["precomp"]
    sleep_c_grid = (0.01, 0.1, 1.0)
    out: Dict[str, Any] = {
        "benchmark_role": BENCHMARK_ROLES["sleep_edf"],
        "overlap_status": OVERLAP_STATUS,
        "dataset_id": ds.dataset_id,
        "n_samples": int(len(ds)),
        "n_subjects": int(len(ds.unique_subjects)),
        "n_channels": int(len(ds.channel_names)),
        "split_sha256": sleep_cache["split_sha256"],
        "window_modes": {},
    }
    for wmode in window_modes:
        ext = _extract_sleep_or_seizure(model, ds, precomp, window_mode=wmode, batch_size=64, dev=dev)
        wm_out: Dict[str, Any] = {}
        for rname in ("valid_mean_mid", "valid_mean_last", "valid_mean_mid_last"):
            r_entry: Dict[str, Any] = {}
            for use_rms in (False, True):
                f = ext["readouts"][rname]
                if use_rms:
                    f = np.concatenate([f, ext["rms"]], axis=-1)
                sc = _probe_linear_oof_ncg(
                    f, ds, splits, dev, c_grid=sleep_c_grid, inner_folds=3
                )
                r_entry[f"rms_{int(use_rms)}"] = _strip_subj_map(sc)
            wm_out[rname] = r_entry
        out["window_modes"][wmode] = wm_out
        del ext
        _free_model(None, dev)
    return out


# ---------------------------------------------------------------------------
# Module 6: Seizure (confirmation, CHB-MIT + Siena LOSO & cross-hospital LODO)
# ---------------------------------------------------------------------------
def run_seizure_eval(
    model: torch.nn.Module,
    sz_cache: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "benchmark_role": "confirmation",
        "overlap_status": OVERLAP_STATUS,
        "cohorts": {},
        "lodo": {},
    }
    extracted: Dict[str, Dict[str, Any]] = {}
    for cid in ("chb_mit", "siena"):
        entry = sz_cache.get(cid)
        if entry is None or "blocked" in entry:
            out["cohorts"][cid] = entry or {"blocked": True, "reason": "missing cohort"}
            continue
        ds = entry["ds"]
        sps = entry["splits"]
        ext = _extract_sleep_or_seizure(model, ds, entry["precomp"], window_mode="native", batch_size=8, dev=dev)
        extracted[cid] = ext
        c_res: Dict[str, Any] = {
            "dataset_id": ds.dataset_id,
            "benchmark_role": BENCHMARK_ROLES[cid],
            "overlap_status": OVERLAP_STATUS,
            "n_samples": int(len(ds)),
            "n_positive": int((ds.labels == 1).sum()),
            "n_subjects": int(len(ds.unique_subjects)),
            "n_channels": int(len(ds.channel_names)),
            "split_sha256": entry["split_sha256"],
            "readouts": {},
        }
        for rname in ("valid_mean_mid", "valid_mean_last", "valid_mean_mid_last"):
            r_dict: Dict[str, Any] = {}
            for use_rms in (False, True):
                f = ext["readouts"][rname]
                if use_rms:
                    f = np.concatenate([f, ext["rms"]], axis=-1)
                sc = _probe_linear_oof(f, ds, sps, seed=42)
                r_dict[f"rms_{int(use_rms)}"] = _strip_subj_map(sc)
            c_res["readouts"][rname] = r_dict
        out["cohorts"][cid] = c_res

    if "chb_mit" in extracted and "siena" in extracted:
        for use_rms in (False, True):
            rtag = f"rms_{int(use_rms)}"
            out["lodo"][rtag] = {}
            for label, tr_id, te_id in (("chb_mit->siena", "chb_mit", "siena"), ("siena->chb_mit", "siena", "chb_mit")):
                tr_ds = sz_cache[tr_id]["ds"]
                te_ds = sz_cache[te_id]["ds"]
                ftr = extracted[tr_id]["readouts"]["valid_mean_mid_last"]
                fte = extracted[te_id]["readouts"]["valid_mean_mid_last"]
                if use_rms:
                    ftr = np.concatenate([ftr, extracted[tr_id]["rms"]], axis=-1)
                    fte = np.concatenate([fte, extracted[te_id]["rms"]], axis=-1)
                fit = fit_sklearn_linear_probe(ftr, tr_ds.labels, subjects=np.asarray(tr_ds.subject_ids), task="classification", seed=42)
                probs = fit["pipeline"].predict_proba(fte)
                classes = fit["pipeline"].named_steps["model"].classes_
                full_p = np.zeros((len(te_ds), 2), dtype=np.float64)
                for col, cid_cls in enumerate(classes.tolist()):
                    full_p[:, int(cid_cls)] = probs[:, col]
                out["lodo"][rtag][label] = _strip_subj_map(_score_oof(te_ds, full_p, np.ones(len(te_ds), dtype=bool)))
    return out


# ---------------------------------------------------------------------------
# Lazy data cache builders (shared across all components for a single run)
# ---------------------------------------------------------------------------
def _build_shared_caches(
    *,
    modules: Sequence[str],
    bnci_tracks: Sequence[str],
    eegmmidb_tracks: Sequence[str],
    data_root: Path,
    ref_model_for_precomp: torch.nn.Module,
    dev: torch.device,
) -> Dict[str, Any]:
    caches: Dict[str, Any] = {}
    need_bnci_sess = ("w123" in modules) or ("gram" in modules) or ("bnci" in modules)
    sess_records = None
    if need_bnci_sess:
        print("[cache] loading BNCI2014_001 raw sessions...", flush=True)
        sess_records, _ = _load_bnci_sessions()

    if "w123" in modules and sess_records is not None:
        print("[cache] building W3 continuous band patches (B0_native_0.5_45, max_trials=288)...", flush=True)
        bp, _val, max_id_err = _build_w3_band_patches(sess_records, regime="B0_native_0.5_45", max_trials=288)
        dft_p, dft_err = _build_w3a_patch_dft(bp["full"])
        caches["w3"] = {"band_patches": bp, "max_id_err": max_id_err, "dft_patches": dft_p, "dft_err": dft_err}

    if ("bnci" in modules or "gram" in modules) and sess_records is not None:
        need_keys = list(dict.fromkeys(list(bnci_tracks) + (["b3", "b0"] if "gram" in modules else [])))
        bcache: Dict[str, Dict[str, Any]] = {}
        for tkey in need_keys:
            tname, bp_range, notches, eog_reg = BNCI_TRACK_MAP[tkey]
            print(f"[cache] building BNCI track {tname}...", flush=True)
            p, c, v, y, subjs, sess_arr, ch_names, eog_stats = _build_bnci_track_inputs(
                sess_records, bandpass=bp_range, notches=notches, drop_sec=0.0, eog_regress=eog_reg
            )
            entry: Dict[str, Any] = {
                "track_name": tname,
                "patches": p, "coords": c, "valid": v,
                "labels": y, "subjs": subjs, "sessions": sess_arr,
                "ch_names": ch_names, "eog_stats": eog_stats,
            }
            if "gram" in modules and tkey in ("b3", "b0"):
                idx = _select_stratified_indices(subjs, y, max_n=288, seed=42)
                gp, gc_arr, gv = p[idx], c[idx], v[idx]
                _, d0b_tc = _extract_d0b_raw_patch_grams(gp, gv)
                entry["gram_subset"] = {"patches": gp, "coords": gc_arr, "valid": gv, "d0b_tcent": d0b_tc}
            bcache[tkey] = entry
        caches["bnci"] = bcache

    if "eegmmidb" in modules:
        print("[cache] building EEGMMIDB 940-trial P2/P3 inputs...", flush=True)
        rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
        ds_raw = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
        if isinstance(ds_raw, BlockedDatasetResult):
            raise RuntimeError(f"EEGMMIDB missing: {ds_raw.reason}")
        v1_to_v2, _ = _align_trials(rows_v1, ds_raw)
        y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
        subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
        splits = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
        tr_map: Dict[str, Any] = {}
        for tkey in eegmmidb_tracks:
            tname = EEGMMIDB_TRACK_MAP[tkey]
            p, c, v, _ = _prep_protocol_inputs(tname, rows_v1, ds_raw, v1_to_v2)
            tr_map[tkey] = {"track_name": tname, "patches": p, "coords": c, "valid": v}
        caches["eegmmidb"] = {
            "y_940": y_940, "subjs_940": subjs_940, "splits": splits,
            "ch_names": list(ds_raw.channel_names), "tracks": tr_map,
        }

    if "sleep_edf" in modules:
        print("[cache] loading Sleep-EDF-20 (native_p2)...", flush=True)
        ds_s = load_sleep_edf(
            data_dir=data_root / "sleep_edf",
            subjects=tuple(range(20)),
            recordings=(1,),
            preprocess_mode="native_p2",
            confound_filter="none",
            download=False,
        )
        if isinstance(ds_s, BlockedDatasetResult):
            raise RuntimeError(f"Sleep-EDF missing: {ds_s.reason}")
        sps = subject_grouped_kfold_splits(ds_s.subject_ids, n_folds=5, seed=42, val_frac=0.15)
        precomp = _precompute_windows(ref_model_for_precomp, ds_s, confound_filter="none", dev=dev)
        caches["sleep_edf"] = {"ds": ds_s, "splits": sps, "split_sha256": split_fingerprint(sps), "precomp": precomp}

    if "seizure" in modules:
        print("[cache] loading CHB-MIT + Siena (native_p2)...", flush=True)
        sz_cache: Dict[str, Any] = {}
        ds_chb = load_chb_mit(
            data_dir=data_root / "chb_mit",
            patients=("chb01", "chb02", "chb03"),
            max_sz_files_per_patient=2,
            max_bg_files_per_patient=1,
            max_bg_windows_per_file=180,
            preprocess_mode="native_p2",
            confound_filter="none",
            download=False,
        )
        if isinstance(ds_chb, BlockedDatasetResult):
            sz_cache["chb_mit"] = {"blocked": True, **ds_chb.to_dict()}
        else:
            sps = subject_loso_splits(ds_chb.subject_ids, val_frac=0.0, seed=42)
            pre = _precompute_windows(ref_model_for_precomp, ds_chb, confound_filter="none", dev=dev)
            sz_cache["chb_mit"] = {"ds": ds_chb, "splits": sps, "split_sha256": split_fingerprint(sps), "precomp": pre}

        ds_sie = load_siena(
            data_dir=data_root / "siena",
            patients=("PN00", "PN05", "PN09"),
            max_files_per_patient=2,
            max_bg_windows_per_file=180,
            exclude_files=("PN00-3.edf",),
            max_download_mb=600.0,
            preprocess_mode="native_p2",
            confound_filter="none",
            download=False,
        )
        if isinstance(ds_sie, BlockedDatasetResult):
            sz_cache["siena"] = {"blocked": True, **ds_sie.to_dict()}
        else:
            sps = subject_loso_splits(ds_sie.subject_ids, val_frac=0.0, seed=42)
            pre = _precompute_windows(ref_model_for_precomp, ds_sie, confound_filter="none", dev=dev)
            sz_cache["siena"] = {"ds": ds_sie, "splits": sps, "split_sha256": split_fingerprint(sps), "precomp": pre}
        caches["seizure"] = sz_cache

    return caches


# ---------------------------------------------------------------------------
# Model loader (one model at a time!)
# ---------------------------------------------------------------------------
def _load_component_model(
    *,
    component: str,
    bundle_dir: Optional[Path],
    ref_config_bundle: Path,
    dev: torch.device,
) -> torch.nn.Module:
    if component.startswith("random_"):
        seed = int(component.split("_", 1)[1])
        tmpl, _, _ = load_l1_trunk(ref_config_bundle, component="student", device=torch.device("cpu"))
        rm = make_random_init_reference(tmpl, seed=seed)
        del tmpl
        gc.collect()
        return _disable_sparse_for_dev(rm.to(dev).eval(), dev)
    if component == "v0_1_c5":
        tmpl, cfg, _ = load_l1_trunk(ref_config_bundle, component="student", device=torch.device("cpu"))
        del tmpl
        c5_st = DEFAULT_V01_C5_BUNDLE / "student.safetensors"
        if not c5_st.is_file():
            raise FileNotFoundError(f"missing v0.1 C5 weight: {c5_st}")
        mod = EEGNeoBERT(cfg)
        mod.load_state_dict(_strip_trunk_prefix(load_file(str(c5_st), device="cpu")), strict=True)
        return _disable_sparse_for_dev(mod.to(dev).eval(), dev)
    if component == "v0_1_final_student":
        mod, _, _ = load_l1_trunk(ref_config_bundle, component="student", device=dev)
        return _disable_sparse_for_dev(mod.eval(), dev)
    if component == "v0_1_final_ema":
        mod, _, _ = load_l1_trunk(ref_config_bundle, component="teacher_ema", device=dev)
        return _disable_sparse_for_dev(mod.eval(), dev)
    if bundle_dir is None:
        raise ValueError(f"bundle_dir required to load component {component!r}")
    mod, _, _ = load_l1_trunk(bundle_dir, component=component, device=dev)
    return _disable_sparse_for_dev(mod.eval(), dev)


# ---------------------------------------------------------------------------
# Core evaluation loop (strictly native vs posthoc_interventions separated)
# ---------------------------------------------------------------------------
def _evaluate_model_into_payload(
    *,
    payload: Dict[str, Any],
    out_path: Path,
    component: str,
    bundle_dir: Optional[Path],
    current_step: Optional[int],
    step0_bundle: Optional[Path],
    ref_config_bundle: Path,
    modules: Sequence[str],
    posthoc_gammas: Sequence[float],
    bnci_tracks: Sequence[str],
    eegmmidb_tracks: Sequence[str],
    sleep_window_modes: Sequence[str],
    caches: Dict[str, Any],
    dev: torch.device,
    run_w3b_nonlinear: bool,
    resume: bool,
    prev_bundle: Optional[Path] = None,
) -> None:
    regimes: List[float] = [1.0]
    if component == "student":
        regimes.extend(g for g in posthoc_gammas if abs(g - 1.0) > 1e-12)

    # Check if every requested cell for this component is already done before loading weights.
    comp_entry = payload["results"].setdefault(
        component,
        {
            "native": {"posthoc_counterfactual_intervention": False, "modules": {}},
            "posthoc_interventions": {},
        },
    )
    need_any = False
    for g in regimes:
        rname = _regime_name(g)
        bucket = comp_entry["native"]["modules"] if rname == "native" else comp_entry["posthoc_interventions"].setdefault(
            rname, {"gamma": float(g), "posthoc_counterfactual_intervention": True, "modules": {}}
        )["modules"]
        for mod_name in modules:
            if rname != "native" and mod_name == "w123":
                continue
            if not resume:
                need_any = True
            elif mod_name == "bnci":
                if _missing_tracks_for_module(bucket, "bnci", bnci_tracks, BNCI_TRACK_MAP):
                    need_any = True
            elif mod_name == "eegmmidb":
                if _missing_tracks_for_module(bucket, "eegmmidb", eegmmidb_tracks, EEGMMIDB_TRACK_MAP):
                    need_any = True
            elif mod_name not in bucket:
                need_any = True
    if not need_any:
        print(f"[skip] component={component}: all requested cells already present", flush=True)
        return

    w0_proj: Optional[torch.Tensor] = None
    w0_src: Optional[str] = None
    w_prev_proj: Optional[torch.Tensor] = None
    w_prev_src: Optional[str] = None
    if "w123" in modules and component in ("student", "teacher_ema"):
        w0_proj, w0_src = _load_step0_proj_weight(
            step0_bundle=step0_bundle,
            current_bundle=bundle_dir,
            current_step=current_step,
            component=component,
        )
        w_prev_proj, w_prev_src = _load_prev_proj_weight(prev_bundle, component)

    print(f"[load] component={component} bundle={bundle_dir or ref_config_bundle} device={dev}", flush=True)
    model = _load_component_model(
        component=component,
        bundle_dir=bundle_dir,
        ref_config_bundle=ref_config_bundle,
        dev=dev,
    )
    try:
        for g in regimes:
            rname = _regime_name(g)
            with apply_spectral_gamma(model, g) as g_meta:
                if rname == "native":
                    bucket = comp_entry["native"]["modules"]
                else:
                    ph_entry = comp_entry["posthoc_interventions"].setdefault(
                        rname,
                        {
                            "gamma": float(g),
                            "posthoc_counterfactual_intervention": True,
                            "spectral_stats": g_meta,
                            "modules": {},
                        },
                    )
                    ph_entry["spectral_stats"] = g_meta
                    bucket = ph_entry["modules"]

                for mod_name in modules:
                    if rname != "native" and mod_name == "w123":
                        continue
                    req_tracks: Optional[List[str]] = None
                    if mod_name == "bnci":
                        req_tracks = (
                            _missing_tracks_for_module(bucket, "bnci", bnci_tracks, BNCI_TRACK_MAP)
                            if resume
                            else list(bnci_tracks)
                        )
                        if not req_tracks:
                            print(f"[resume-skip] {component}/{rname}/bnci (all tracks present)", flush=True)
                            continue
                    elif mod_name == "eegmmidb":
                        req_tracks = (
                            _missing_tracks_for_module(bucket, "eegmmidb", eegmmidb_tracks, EEGMMIDB_TRACK_MAP)
                            if resume
                            else list(eegmmidb_tracks)
                        )
                        if not req_tracks:
                            print(f"[resume-skip] {component}/{rname}/eegmmidb (all tracks present)", flush=True)
                            continue
                    elif resume and mod_name in bucket:
                        print(f"[resume-skip] {component}/{rname}/{mod_name}", flush=True)
                        continue
                    t0 = time.perf_counter()
                    print(f"[run] {component}/{rname}/{mod_name}...", flush=True)
                    if mod_name == "w123":
                        w3c = caches.get("w3")
                        bucket[mod_name] = compute_w123_module(
                            model,
                            w0_proj=w0_proj,
                            w0_source=w0_src,
                            w3_band_patches=None if w3c is None else w3c["band_patches"],
                            w3a_dft_patches=None if w3c is None else w3c["dft_patches"],
                            w3a_dft_err=None if w3c is None else w3c["dft_err"],
                            w3_max_id_err=None if w3c is None else w3c["max_id_err"],
                            dev=dev,
                            run_w3b_nonlinear=run_w3b_nonlinear,
                            w_prev_proj=w_prev_proj,
                            w_prev_source=w_prev_src,
                        )
                    elif mod_name == "gram":
                        g_out: Dict[str, Any] = {}
                        for tkey in ("b3", "b0"):
                            if tkey not in caches["bnci"]:
                                continue
                            td = caches["bnci"][tkey]
                            gs = td["gram_subset"]
                            g_out[td["track_name"]] = extract_gram_depth_profile(
                                model, gs["patches"], gs["coords"], gs["valid"], gs["d0b_tcent"], dev
                            )
                        bucket[mod_name] = g_out
                    elif mod_name == "bnci":
                        assert req_tracks is not None
                        new_bnci = run_bnci_eval(model, caches["bnci"], req_tracks, dev)
                        bucket[mod_name] = (
                            _merge_track_module_result(bucket[mod_name], new_bnci)
                            if (resume and mod_name in bucket)
                            else new_bnci
                        )
                    elif mod_name == "eegmmidb":
                        assert req_tracks is not None
                        new_eegm = run_eegmmidb_eval(model, caches["eegmmidb"], req_tracks, dev)
                        bucket[mod_name] = (
                            _merge_track_module_result(bucket[mod_name], new_eegm)
                            if (resume and mod_name in bucket)
                            else new_eegm
                        )
                    elif mod_name == "sleep_edf":
                        bucket[mod_name] = run_sleep_edf_eval(model, caches["sleep_edf"], sleep_window_modes, dev)
                    elif mod_name == "seizure":
                        bucket[mod_name] = run_seizure_eval(model, caches["seizure"], dev)
                    else:
                        raise ValueError(f"Unknown module {mod_name!r}")
                    dt = time.perf_counter() - t0
                    print(f"[done] {component}/{rname}/{mod_name} ({dt:.1f}s)", flush=True)
                    payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    _write_json_atomic(out_path, payload)
    finally:
        _free_model(model, dev)


# ---------------------------------------------------------------------------
# Dry-run synthetic self-test
# ---------------------------------------------------------------------------
def run_dry_run(dev: torch.device) -> int:
    print(f"[dry-run] running synthetic self-tests on device={dev}", flush=True)
    torch.manual_seed(0)
    cfg = EEGModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        patch_len=128,
        stem_type="hybrid",
        layer_types=("t", "s"),
        qk_norm=True,
        layer_scale_init=0.1,
    )
    model = EEGNeoBERT(cfg).to(dev).eval()
    # 1. Verify Parseval W1/W2 + exact W0 - W0 == 0
    w0 = model.stem.proj.weight.detach().float().cpu().clone()
    w123 = compute_w123_module(
        model,
        w0_proj=w0,
        w0_source="synthetic_step0",
        w3_band_patches=None,
        w3a_dft_patches=None,
        w3a_dft_err=None,
        w3_max_id_err=None,
        dev=dev,
    )
    assert w123["w1"]["parseval_one_sided"] is True
    assert w123["w2_dw"]["zero_diff"] is True

    # 2. Verify strict step0 guard fails loudly on step > 0 without step0_bundle
    try:
        _load_step0_proj_weight(step0_bundle=None, current_bundle=Path("/tmp/fake"), current_step=500, component="student")
        raise AssertionError("Expected ValueError for missing step0_bundle on step=500")
    except ValueError:
        pass

    # 3. Verify non-destructive apply_spectral_gamma restoration
    w_before = model.stem.proj.weight.data.clone()
    with apply_spectral_gamma(model, 0.0) as meta:
        assert meta["posthoc_counterfactual_intervention"] is True
        assert abs(meta["pr"] - float(min(cfg.hidden_size, cfg.patch_len))) < 1e-4
    assert torch.equal(model.stem.proj.weight.data, w_before)

    # 4. Verify invalid-channel Gram isolation (1e6 corruption -> 0.0 max abs diff)
    rng = np.random.default_rng(7)
    p1 = rng.standard_normal((2, 4, 6, 128)).astype(np.float32)
    c1 = rng.standard_normal((2, 4, 6, 4)).astype(np.float32)
    v1 = np.ones((2, 4, 6), dtype=bool)
    v1[:, :, 5] = False
    p2 = p1.copy()
    p2[:, :, 5, :] = 1e6
    _, d0b_tc = _extract_d0b_raw_patch_grams(p1, v1)
    g1 = extract_gram_depth_profile(model, p1, c1, v1, d0b_tc, dev)
    g2 = extract_gram_depth_profile(model, p2, c1, v1, d0b_tc, dev)
    for k in g1["layers"]:
        diff = abs(g1["layers"][k]["frob_cos"]["mean"] - g2["layers"][k]["frob_cos"]["mean"])
        assert diff == 0.0, f"Invalid-channel leakage in {k}: diff={diff}"
    for k in g1["branch_energy"]:
        assert abs(g1["branch_energy"][k] - g2["branch_energy"][k]) < 1e-6

    _free_model(model, dev)
    print("[dry-run] PASS: Parseval W1/W2, step0 guard, W_gamma restore, Gram invalid-ch isolation.", flush=True)
    return 0


def _parse_gammas(raw: str) -> List[float]:
    txt = str(raw).strip().lower()
    if txt in ("", "none", "off"):
        return []
    out = [float(x.strip()) for x in txt.split(",") if x.strip()]
    for g in out:
        if g < 0.0 or g >= 1.0:
            raise ValueError(f"--posthoc-gammas expects values in [0.0, 1.0) or 'none', got {g}")
    return out


def _make_base_payload(
    *,
    mode: str,
    variant: str,
    label: str,
    bundle_meta: Optional[Dict[str, Any]],
    bundle_dir: Optional[Path],
    modules: Sequence[str],
    device_str: str,
) -> Dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "mode": mode,
        "variant": variant,
        "label": label,
        "bundle_dir": None if bundle_dir is None else str(bundle_dir),
        "bundle_meta": bundle_meta,
        "overlap_status": OVERLAP_STATUS,
        "overlap_audit_doc": OVERLAP_DOC,
        "benchmark_roles": BENCHMARK_ROLES,
        "requested_modules": list(modules),
        "device": device_str,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "results": {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["baselines", "milestone", "dry-run"], required=True)
    parser.add_argument("--variant", type=str, default="safe")
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--milestones-root", type=Path, default=None)
    parser.add_argument("--labels", type=str, default="")
    parser.add_argument("--step0-bundle", type=Path, default=None)
    parser.add_argument("--prev-bundle", type=Path, default=None)
    parser.add_argument("--components", type=str, default=None)
    parser.add_argument("--include-v01-anchors", action="store_true")
    parser.add_argument("--ref-config-bundle", type=Path, default=DEFAULT_REF_CONFIG_BUNDLE)
    parser.add_argument("--modules", type=str, default=",".join(DEFAULT_MODULES))
    parser.add_argument("--posthoc-gammas", type=str, default="0.0")
    parser.add_argument("--bnci-tracks", type=str, default="b3,b0,b6")
    parser.add_argument("--eegmmidb-tracks", type=str, default="p2,p3")
    parser.add_argument("--sleep-window-modes", type=str, default="chunk_15s,native")
    parser.add_argument("--w3b-nonlinear", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dev = _resolve_device(args.device)
    if args.mode == "dry-run":
        return run_dry_run(dev)

    modules = [m.strip() for m in args.modules.split(",") if m.strip()]
    unknown = set(modules) - ALL_MODULE_CHOICES
    if unknown:
        raise ValueError(f"Unknown module(s): {sorted(unknown)}; valid={sorted(ALL_MODULE_CHOICES)}")
    bnci_tracks = [t.strip().lower() for t in args.bnci_tracks.split(",") if t.strip()]
    eegm_tracks = [t.strip().lower() for t in args.eegmmidb_tracks.split(",") if t.strip()]
    sleep_wmodes = [w.strip() for w in args.sleep_window_modes.split(",") if w.strip()]
    posthoc_gammas = _parse_gammas(args.posthoc_gammas)

    for t in bnci_tracks:
        if t not in BNCI_TRACK_MAP:
            raise ValueError(f"Unknown bnci track {t!r}; valid={sorted(BNCI_TRACK_MAP)}")
    for t in eegm_tracks:
        if t not in EEGMMIDB_TRACK_MAP:
            raise ValueError(f"Unknown eegmmidb track {t!r}; valid={sorted(EEGMMIDB_TRACK_MAP)}")

    # Build a lightweight CPU reference trunk only if sleep_edf or seizure needs _precompute_windows.
    caches: Dict[str, Any]
    ref_mod: Optional[torch.nn.Module] = None
    try:
        if ("sleep_edf" in modules) or ("seizure" in modules):
            ref_mod, _, _ = load_l1_trunk(args.ref_config_bundle, component="student", device=torch.device("cpu"))
        caches = _build_shared_caches(
            modules=modules,
            bnci_tracks=bnci_tracks,
            eegmmidb_tracks=eegm_tracks,
            data_root=args.data_root,
            ref_model_for_precomp=ref_mod,  # type: ignore[arg-type]
            dev=torch.device("cpu"),
        )
    finally:
        _free_model(ref_mod, torch.device("cpu"))

    if args.mode == "baselines":
        comps = (
            [c.strip() for c in args.components.split(",") if c.strip()]
            if args.components
            else ["random_42", "random_43", "random_44"]
        )
        if args.include_v01_anchors:
            for anc in ("v0_1_c5", "v0_1_final_student", "v0_1_final_ema"):
                if anc not in comps:
                    comps.append(anc)
        out_path = args.out_dir / "baselines" / "reference_baselines.json"
        payload = (
            json.loads(out_path.read_text(encoding="utf-8"))
            if (args.resume and out_path.is_file())
            else _make_base_payload(
                mode="baselines", variant="baselines", label="reference_baselines",
                bundle_meta=None, bundle_dir=args.ref_config_bundle, modules=modules, device_str=str(dev),
            )
        )
        for comp in comps:
            _evaluate_model_into_payload(
                payload=payload,
                out_path=out_path,
                component=comp,
                bundle_dir=None,
                current_step=None,
                step0_bundle=None,
                ref_config_bundle=args.ref_config_bundle,
                modules=modules,
                posthoc_gammas=[],
                bnci_tracks=bnci_tracks,
                eegmmidb_tracks=eegm_tracks,
                sleep_window_modes=sleep_wmodes,
                caches=caches,
                dev=dev,
                run_w3b_nonlinear=args.w3b_nonlinear,
                resume=args.resume,
                prev_bundle=args.prev_bundle,
            )
        print(f"[complete] baselines written to {out_path}", flush=True)
        return 0

    # mode == "milestone"
    bundles: List[Tuple[str, Path]] = []
    if args.bundle_dir is not None:
        bundles.append((args.bundle_dir.name, args.bundle_dir))
    elif args.milestones_root is not None and args.labels:
        for lbl in [x.strip() for x in args.labels.split(",") if x.strip()]:
            bundles.append((lbl, args.milestones_root / lbl))
    else:
        raise ValueError("--mode milestone requires either --bundle-dir OR (--milestones-root and --labels)")

    comps = (
        [c.strip() for c in args.components.split(",") if c.strip()]
        if args.components
        else ["student", "teacher_ema"]
    )
    step0_default = args.step0_bundle
    if step0_default is None and args.milestones_root is not None:
        cand = args.milestones_root / "T29V2_000000M"
        if cand.is_dir():
            step0_default = cand

    for label, bdir in bundles:
        l1_info = read_l1_metrics(bdir, verify=False)
        meta = {
            "milestone_label": l1_info["milestone_label"],
            "trigger_kind": l1_info["trigger_kind"],
            "step": int(l1_info["step"]),
            "valid_tokens": int(l1_info["valid_tokens"]),
            "fresh_valid_tokens": int(l1_info["fresh_valid_tokens"]),
            "config_fingerprint": l1_info["config_fingerprint"],
            "last_diagnostics": l1_info["last_diagnostics"],
            "student_sha256_12": _sha256_file(bdir / "student.safetensors")[:12] if (bdir / "student.safetensors").is_file() else None,
            "teacher_ema_sha256_12": _sha256_file(bdir / "teacher_ema.safetensors")[:12] if (bdir / "teacher_ema.safetensors").is_file() else None,
        }
        # Validate step0 guard early before running slow downstream modules.
        if "w123" in modules and int(l1_info["step"]) > 0 and any(c in ("student", "teacher_ema") for c in comps):
            _load_step0_proj_weight(
                step0_bundle=step0_default,
                current_bundle=bdir,
                current_step=int(l1_info["step"]),
                component="student",
            )
        out_path = args.out_dir / "milestones" / args.variant / f"{label}.json"
        payload = (
            json.loads(out_path.read_text(encoding="utf-8"))
            if (args.resume and out_path.is_file())
            else _make_base_payload(
                mode="milestone", variant=args.variant, label=label,
                bundle_meta=meta, bundle_dir=bdir, modules=modules, device_str=str(dev),
            )
        )
        payload["bundle_meta"] = meta
        for comp in comps:
            _evaluate_model_into_payload(
                payload=payload,
                out_path=out_path,
                component=comp,
                bundle_dir=bdir,
                current_step=int(l1_info["step"]),
                step0_bundle=step0_default,
                ref_config_bundle=args.ref_config_bundle,
                modules=modules,
                posthoc_gammas=posthoc_gammas,
                bnci_tracks=bnci_tracks,
                eegmmidb_tracks=eegm_tracks,
                sleep_window_modes=sleep_wmodes,
                caches=caches,
                dev=dev,
                run_w3b_nonlinear=args.w3b_nonlinear,
                resume=args.resume,
                prev_bundle=args.prev_bundle,
            )
        print(f"[complete] milestone {args.variant}/{label} written to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
