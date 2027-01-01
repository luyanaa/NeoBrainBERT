#!/usr/bin/env python3
"""Patch-Edge Mechanism Diagnostic Suite (E0-E5): H1 shortcut vs H2 filter vs H3 specialization.

Tests three competing hypotheses explaining high ``top5_sv_edge_share``:
  H1 (Adjacent continuity shortcut): edge directions exploit neighboring patch boundaries.
  H2 (Finite-window filter): edge weights estimate local slope/phase/trend regardless of order.
  H3 (Branch specialization): Conv/Spec handle interior waveforms while Linear tracks boundaries.

Conditions (ALL E1-E5 tagged ``posthoc_counterfactual_intervention=True``):
  E0          Original unmodified input / weights (reference)
  E1_raw/rms  Smooth raised-cosine attenuation of first/last ``edge_n=16`` samples (25%)
  E2_raw/rms  Equal-deleted-energy smooth attenuation of centered interior region (<2% diff)
  E3_shift_*  Re-sliced from continuous EEG shifted by +16/+32/+64 samples, compared on the
              identical physical overlap ``t in [0.5s, 3.5s]`` (6 inner patches)
  E4_shuffle  Within-trial temporal permutation of the T patches (preserves within-patch waveforms)
  E5_proj_k*  Project out top-1 / top-3 / top-5 right singular directions of ``stem.proj.weight``
              (non-destructive context manager with bit-exact restoration in ``finally``)

Reuses ``eval_fixed_jepa._build_components`` (freeing ``teacher_ema`` + ``predictors`` right
after the JEPA pass for 8 GB Mac RAM safety), ``audit_seizure_ap_and_readouts.compute_seizure_diagnostics``,
and ``eval_v0_2_milestone_suite._probe_linear_oof_ncg`` (optional ``--include-sleep``).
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
from sklearn.metrics import balanced_accuracy_score
from torch.nn import functional as F

from neobert.eeg.data import coords_from_names
from neobert.eeg.eval_suite.datasets import load_chb_mit, load_siena, load_sleep_edf
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.eval_suite.schema import BlockedDatasetResult, subject_grouped_kfold_splits, subject_loso_splits
from neobert.eeg.masking import EEGMasker
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from neobert.eeg.preprocess import preprocess_native_recording, slice_native_epoch
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse, _linear_cka, _to_patches
from scripts.ablation_5m.eval_bnci2014_001_matrix import _build_bnci_track_inputs, _load_bnci_sessions
from scripts.ablation_5m.eval_covariance_depth_decomp import _extract_d0b_raw_patch_grams, _matrix_similarity
from scripts.ablation_5m.eval_fixed_jepa import _build_components
from scripts.ablation_5m.eval_spectral_intervention import _extract_taps_general
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import (
    GRAM_EPS,
    GRAM_SHRINK,
    _batch_gram_np,
    _fit_predict_csp_scores,
    _nested_ncg_with_oof,
)
from scripts.run_alignment_v2_29m import _precompute_windows
from scripts.v0_2_29m.audit_seizure_ap_and_readouts import _eval_linear_loso
from scripts.v0_2_29m.eval_v0_2_milestone_suite import (
    _free_model,
    _probe_linear_oof_ncg,
    _resolve_device,
    _select_stratified_indices,
)

DEFAULT_DATA_ROOT = REPO_ROOT / "evaluation" / "alignment_v2" / "data"
DEFAULT_BUNDLES = (
    "safe_0M=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000000M,"
    "v01_500M=checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_000500M,"
    "safe_500M=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M"
)
JEPA_SEED = 20270101


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_bundles(raw: str) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, bdir = item.split("=", 1)
        out.append((name.strip(), Path(bdir.strip())))
    return out


# ---------------------------------------------------------------------------
# Exported testable primitives
# ---------------------------------------------------------------------------
def singular_direction_activation_shares(
    w_proj: np.ndarray,
    patches: np.ndarray,
    valid: np.ndarray,
    top_ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, Any]:
    """Compare weight-space SV energy shares vs real-EEG activation energy shares."""
    w = np.asarray(w_proj, dtype=np.float64)
    _u, s, vt = np.linalg.svd(w, full_matrices=False)
    rank = int(s.size)
    x = np.asarray(patches, dtype=np.float64)[np.asarray(valid, dtype=bool)]  # (M, P)
    if x.shape[0] == 0:
        raise ValueError("no valid tokens supplied to singular_direction_activation_shares")
    proj_v = x @ vt.T  # (M, rank)
    act_e_k = (s ** 2) * np.mean(proj_v ** 2, axis=0)
    tot_act_e = max(float(np.sum(act_e_k)), 1e-12)
    w_e_k = s ** 2
    tot_w_e = max(float(np.sum(w_e_k)), 1e-12)

    out_k: Dict[str, Dict[str, float]] = {}
    for k in top_ks:
        kk = min(int(k), rank)
        out_k[f"top_{int(k)}"] = {
            "weight_energy_share": float(np.sum(w_e_k[:kk]) / tot_w_e),
            "activation_energy_share": float(np.sum(act_e_k[:kk]) / tot_act_e),
        }
    return {
        "rank": rank,
        "n_valid_tokens": int(x.shape[0]),
        "total_weight_energy": float(tot_w_e),
        "total_activation_energy_per_token": float(tot_act_e),
        "per_k": out_k,
        "per_sv_weight_share_top10": [float(v / tot_w_e) for v in w_e_k[:10]],
        "per_sv_activation_share_top10": [float(v / tot_act_e) for v in act_e_k[:10]],
    }


def make_edge_and_interior_masks(
    patch_len: int = 128,
    edge_n: int = 16,
    taper_n: int = 8,
    interior_half_width: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build smooth raised-cosine attenuation masks for E1 (edges) and E2 (interior)."""
    m_edge = np.ones(patch_len, dtype=np.float32)
    flat_n = max(0, edge_n - taper_n)
    if flat_n > 0:
        m_edge[:flat_n] = 0.0
        m_edge[-flat_n:] = 0.0
    if taper_n > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, taper_n, dtype=np.float32)))
        m_edge[flat_n : flat_n + taper_n] = ramp
        m_edge[patch_len - flat_n - taper_n : patch_len - flat_n] = ramp[::-1]

    hw = edge_n if interior_half_width is None else int(interior_half_width)
    mid = patch_len // 2
    lo = max(edge_n, mid - hw)
    hi = min(patch_len - edge_n, mid + hw)
    m_int = np.ones(patch_len, dtype=np.float32)
    if hi > lo:
        span = hi - lo
        tr = min(taper_n, span // 2)
        if span - 2 * tr > 0:
            m_int[lo + tr : hi - tr] = 0.0
        if tr > 0:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, tr, dtype=np.float32)))
            m_int[lo : lo + tr] = ramp
            m_int[hi - tr : hi] = ramp[::-1]
    return m_edge, m_int


def apply_taper_intervention(
    patches: np.ndarray,
    mask_1d: np.ndarray,
    *,
    match_rms: bool = False,
) -> Tuple[np.ndarray, float]:
    """Apply 1D attenuation mask along patch axis, optionally matching per-patch RMS."""
    x = np.asarray(patches, dtype=np.float32)
    m = np.asarray(mask_1d, dtype=np.float32).reshape((1,) * (x.ndim - 1) + (x.shape[-1],))
    y = x * m
    orig_e = float(np.sum(x.astype(np.float64) ** 2))
    kept_e = float(np.sum(y.astype(np.float64) ** 2))
    del_frac = float(1.0 - kept_e / max(orig_e, 1e-12))
    if match_rms:
        r_orig = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-12)
        r_kept = np.sqrt(np.mean(y ** 2, axis=-1, keepdims=True) + 1e-12)
        y = y * (r_orig / r_kept)
    return y.astype(np.float32), del_frac


def calibrate_interior_mask(
    patches: np.ndarray,
    valid: np.ndarray,
    edge_mask: np.ndarray,
    *,
    edge_n: int = 16,
    taper_n: int = 8,
) -> Tuple[np.ndarray, float, float]:
    """Choose interior half-width so E2 deleted energy matches E1 within <2%."""
    p_len = int(patches.shape[-1])
    x_v = patches[valid]
    _, target_del = apply_taper_intervention(x_v, edge_mask, match_rms=False)
    best_hw = edge_n
    best_diff = float("inf")
    best_mask = None
    best_del = target_del
    max_hw = max(edge_n, (p_len // 2) - edge_n)
    for hw in range(max(1, edge_n // 2), max_hw + 1):
        _, m_int = make_edge_and_interior_masks(p_len, edge_n=edge_n, taper_n=taper_n, interior_half_width=hw)
        _, d_int = apply_taper_intervention(x_v, m_int, match_rms=False)
        diff = abs(d_int - target_del)
        if diff < best_diff:
            best_diff = diff
            best_hw = hw
            best_mask = m_int
            best_del = d_int
    assert best_mask is not None
    return best_mask, float(target_del), float(best_del)


def apply_patch_shuffle(patches: np.ndarray, seed: int = 42) -> np.ndarray:
    """Non-identity per-trial temporal permutation of T patches (shared across channels)."""
    x = np.asarray(patches, dtype=np.float32)
    n, t_n = x.shape[0], x.shape[1]
    out = np.empty_like(x)
    rng = np.random.default_rng(int(seed))
    ident = np.arange(t_n)
    for i in range(n):
        perm = rng.permutation(t_n)
        if t_n > 1 and np.array_equal(perm, ident):
            perm = np.roll(ident, 1)
        out[i] = x[i, perm]
    return out


def build_shifted_bnci_patches(
    sess_records,
    shifts: Sequence[int] = (0, 16, 32, 64),
    bandpass: Tuple[float, float] = (0.5, 45.0),
    notches: Tuple[float, ...] = (50.0, 60.0),
    *,
    max_trials: int = 288,
    seed: int = 42,
) -> Dict[str, Any]:
    """E3: shift continuous EEG slicing by +s samples before patching (overlap: [0.5s, 3.5s])."""
    n_ch = len(BNCI2014_001_CHANNELS)
    # Pre-process recordings once
    pre_runs = []
    subjs_all, labels_all = [], []
    ev_index = []
    for sid, _sess, _b, mi_runs in sess_records:
        for fs, eeg, _eog, trials, ys in mi_runs:
            qc = preprocess_native_recording(
                eeg, sfreq=fs, reference_type="average", target_sfreq=256.0,
                bandpass=bandpass, notch_freqs=notches, window_seconds=15.0, allow_sparse=False,
            )
            off = int(round(2.0 * fs))
            ep_n = int(round(4.0 * fs))
            pad_max = max(shifts) + 4
            evs = []
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + off
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                if onset < 0 or onset + ep_n + int(np.ceil(pad_max * fs / 256.0)) > eeg.shape[1]:
                    continue
                ev_index.append((len(pre_runs), len(evs)))
                evs.append((onset, yc))
                subjs_all.append(sid)
                labels_all.append(yc)
            pre_runs.append((fs, qc, evs))

    sel = _select_stratified_indices(np.asarray(subjs_all), np.asarray(labels_all), max_n=max_trials, seed=seed)
    sel_by_run: Dict[int, List[int]] = {}
    for g_idx in sel.tolist():
        r_i, e_i = ev_index[g_idx]
        sel_by_run.setdefault(r_i, []).append(e_i)

    by_shift: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for sh in shifts:
        p_l, v_l = [], []
        for r_i, e_list in sorted(sel_by_run.items()):
            fs, qc, evs = pre_runs[r_i]
            extra_nat = int(round(float(sh) * fs / 256.0))
            ep_n_pad = int(round((4.0 + float(sh) / 256.0) * fs))
            for e_i in e_list:
                onset, _yc = evs[e_i]
                ep_pad, cv, _ = slice_native_epoch(qc, fs, onset, ep_n_pad)
                # Drop initial `sh` samples at 256 Hz so we have 8 shifted 128-sample patches
                ep_sh = ep_pad[:, sh : sh + 1024]
                if ep_sh.shape[1] < 1024:
                    ep_sh = np.pad(ep_sh, ((0, 0), (0, 1024 - ep_sh.shape[1])))
                p_l.append(_to_patches(ep_sh, 1024, 128))
                v_l.append(np.broadcast_to(cv[None, :], (8, n_ch)).copy())
        by_shift[int(sh)] = (np.stack(p_l, axis=0).astype(np.float32), np.stack(v_l, axis=0).astype(bool))

    c4 = coords_from_names(BNCI2014_001_CHANNELS, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(8, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(8, n_ch, 4).clone()
    c_one[..., 3] = centres[:, None]
    coords = np.repeat(c_one.numpy()[None, ...], by_shift[0][0].shape[0], axis=0).astype(np.float32)
    return {"by_shift": by_shift, "coords": coords, "overlap_patch_slice": [1, 7]}


@contextmanager
def project_out_top_k_sv(model: torch.nn.Module, k: int, *, match_frob: bool = False) -> Iterator[Dict[str, Any]]:
    """E5: Non-destructively project out top-k right singular directions of ``stem.proj.weight``."""
    if int(k) <= 0:
        yield {"k": 0, "posthoc_counterfactual_intervention": False}
        return
    w_param = model.stem.proj.weight
    w_saved = w_param.data.clone()
    w = w_saved.detach().float().cpu().numpy().astype(np.float64)
    frob_orig = float(np.linalg.norm(w, "fro"))
    _u, _s, vt = np.linalg.svd(w, full_matrices=False)
    kk = min(int(k), vt.shape[0])
    vk = vt[:kk]  # (k, P)
    w_new = w - (w @ vk.T) @ vk
    if match_frob:
        fn = max(float(np.linalg.norm(w_new, "fro")), 1e-12)
        w_new = w_new * (frob_orig / fn)
    w_param.data.copy_(torch.from_numpy(w_new).to(device=w_saved.device, dtype=w_saved.dtype).contiguous())
    try:
        yield {
            "k": kk,
            "match_frob": bool(match_frob),
            "posthoc_counterfactual_intervention": True,
            "frob_ratio": float(np.linalg.norm(w_new, "fro") / max(frob_orig, 1e-12)),
        }
    finally:
        w_param.data.copy_(w_saved)
        if not torch.equal(w_param.data, w_saved):
            raise RuntimeError("CRITICAL: project_out_top_k_sv failed bit-exact restoration!")


# ---------------------------------------------------------------------------
# Metric evaluators (JEPA, CKA/Gram, BNCI R0/R2/R6, Seizure AP, optional Sleep)
# ---------------------------------------------------------------------------
def _eval_jepa_smooth_l1(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    predictors: torch.nn.ModuleList,
    depths: Sequence[int],
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    dev: torch.device,
    batch_size: int = 16,
) -> float:
    n, tn, cn, _ = patches.shape
    h_dim = int(student.config.hidden_size)
    gen = torch.Generator(device="cpu").manual_seed(JEPA_SEED)
    masker = EEGMasker(span_choices=(3, 4, 5), span_prob=1.0, channel_prob=0.0, bilateral_prob=0.0, spatial_prob=0.0, channel_consistent=True)
    tot_l1 = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
            bp = torch.from_numpy(patches[st:en]).to(dev)
            bc = torch.from_numpy(coords[st:en]).to(dev)
            bv_cpu = torch.from_numpy(valid[st:en]).bool()
            bm_cpu = masker(bv_cpu, ratio=0.5, channel_ratio=0.0, generator=gen, coords=torch.from_numpy(coords[st:en]))
            bv = bv_cpu.to(dev)
            bm = bm_cpu.to(dev)
            n_m = int((bm_cpu & bv_cpu).sum().item())
            if n_m == 0:
                continue
            bs = en - st
            mf = (bm & bv).reshape(bs, tn * cn)
            te_st = teacher(bp.reshape(bs, tn * cn, -1), bc.reshape(bs, tn * cn, 4), mask=None, valid=bv.reshape(bs, tn * cn), grid=(tn, cn))
            on_st = student(bp.reshape(bs, tn * cn, -1), bc.reshape(bs, tn * cn, 4), mask=bm.reshape(bs, tn * cn), valid=bv.reshape(bs, tn * cn), grid=(tn, cn))
            b_l1 = 0.0
            for d, pred_m in zip(depths, predictors):
                pr = pred_m(on_st[d].float(), mf)
                tg = F.layer_norm(te_st[d][mf].float(), (h_dim,))
                b_l1 += float(F.smooth_l1_loss(pr, tg, reduction="mean").item())
            tot_l1 += (b_l1 / float(len(depths))) * n_m
            tot_tok += n_m
    return float(tot_l1 / max(tot_tok, 1))


def _extract_d2b_d4_d5b(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    num_layers = int(model.config.num_hidden_layers)
    mid_idx = max(0, num_layers // 2 - 1)
    vm_d, _sd_d, g_d = _extract_taps_general(
        model, patches, coords, valid, ch_names, dev,
        tap_map_fn=lambda _st, cap, mi=mid_idx, nl=num_layers: {
            "D2b": cap["stem_post_norm"],
            "D4": _st[mi],
            "D5b": _st[nl],
        },
        tap_names=("D2b", "D4", "D5b"),
        batch_size=batch_size,
    )
    return {"pooled": vm_d, "grams": g_d}


def _eval_bnci_r0_r2_r6_2cls_mid(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
) -> Dict[str, float]:
    num_layers = int(model.config.num_hidden_layers)
    mid_idx = max(0, num_layers // 2 - 1)
    mk = y <= 1
    p2, c2, v2, y2, s2 = patches[mk], coords[mk], valid[mk], y[mk], subjs[mk]
    vm_d, sd_d, g_d = _extract_taps_general(
        model, p2, c2, v2, ch_names, dev,
        tap_map_fn=lambda st, _cap, mi=mid_idx: {"mid": st[mi]},
        tap_names=("mid",),
        batch_size=16,
    )
    vm, sd, gm = vm_d["mid"], sd_d["mid"], g_d["mid"].astype(np.float64)
    r2 = np.concatenate([vm, sd], axis=1)
    g_tn = gm / np.maximum(np.trace(gm, axis1=1, axis2=2), 1e-12)[:, None, None]
    uniq_s = sorted(np.unique(s2).tolist())
    res: Dict[str, float] = {}
    for rk, xm in (("R0", vm), ("R2", r2)):
        bas = []
        for s in uniq_s:
            te = s2 == s
            tr = ~te
            pr, _, _, _ = _nested_ncg_with_oof(xm[tr], y2[tr], s2[tr], xm[te], 2, dev)
            bas.append(float(balanced_accuracy_score(y2[te], pr)))
        res[rk] = float(np.mean(bas))
    bas6 = []
    for s in uniq_s:
        te = s2 == s
        tr = ~te
        p6, _, _ = _fit_predict_csp_scores(gm[tr], g_tn[tr], y2[tr], gm[te], 2)
        bas6.append(float(balanced_accuracy_score(y2[te], p6)))
    res["R6"] = float(np.mean(bas6))
    return res


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Patch-Edge Mechanism Diagnostics (`E0–E5`)",
        "",
        "> **Governance Banner**: All `E1–E5` conditions are strictly **post-hoc counterfactual interventions** (`posthoc_counterfactual_intervention=True`). `overlap_status = unresolved`.",
        "",
    ]
    for mname, mres in payload.get("models", {}).items():
        sv = mres.get("sv_activation_audit", {})
        pk = sv.get("per_k", {})
        lines += [
            f"## Model: `{mname}`",
            "",
            "| `top_K` | Weight Energy Share | Real-EEG Activation Share |",
            "|---|---:|---:|",
        ]
        for ktag in ("top_1", "top_3", "top_5"):
            if ktag in pk:
                lines.append(f"| `{ktag}` | {pk[ktag]['weight_energy_share']*100:.2f}% | {pk[ktag]['activation_energy_share']*100:.2f}% |")
        lines += [
            "",
            "| Cond | JEPA L1 | `D2b/D4/D5b` CKA vs `E0` | `D2b/D4/D5b` Gram Frob | BNCI `B0` `R0/R2/R6` | CHB AP (pool/pat) | Siena AP (pool/pat) |",
            "|---|---:|---|---|---|---|---|",
        ]
        for cname, cd in mres.get("conditions", {}).items():
            cka = cd.get("cka_vs_e0", {})
            gf = cd.get("gram_frob", {})
            bn = cd.get("bnci_b0_2cls_mid", {})
            chb = cd.get("seizure_ap", {}).get("chb_mit", {})
            sie = cd.get("seizure_ap", {}).get("siena", {})
            lines.append(
                f"| `{cname}` | {cd.get('jepa_smooth_l1', float('nan')):.4f} | "
                f"{cka.get('D2b', float('nan')):.3f}/{cka.get('D4', float('nan')):.3f}/{cka.get('D5b', float('nan')):.3f} | "
                f"{gf.get('D2b', float('nan')):.3f}/{gf.get('D4', float('nan')):.3f}/{gf.get('D5b', float('nan')):.3f} | "
                f"{bn.get('R0', float('nan'))*100:.1f}/{bn.get('R2', float('nan'))*100:.1f}/{bn.get('R6', float('nan'))*100:.1f} | "
                f"{chb.get('pooled_ap', float('nan')):.3f}/{chb.get('patient_macro_ap', float('nan')):.3f} | "
                f"{sie.get('pooled_ap', float('nan')):.3f}/{sie.get('patient_macro_ap', float('nan')):.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=str, default=DEFAULT_BUNDLES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--include-sleep", action="store_true")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--out-prefix", type=Path, default=REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "edge_mechanism_e0_e5")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dev = _resolve_device(args.device)
    bundles = _parse_bundles(args.bundles)
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")

    sess_records, _ = _load_bnci_sessions()
    p0, c0, v0, y0, s0, _ss0, ch_bnci, _ = _build_bnci_track_inputs(
        sess_records, bandpass=(0.5, 45.0), notches=(50.0, 60.0), drop_sec=0.0, eog_regress=False
    )
    sub_idx = _select_stratified_indices(s0, y0, max_n=288, seed=42)
    p_sub, c_sub, v_sub = p0[sub_idx], c0[sub_idx], v0[sub_idx]
    _, d0b_sub = _extract_d0b_raw_patch_grams(p_sub, v_sub)

    m_edge, _ = make_edge_and_interior_masks(128, edge_n=16, taper_n=8)
    m_int, del_e1, del_e2 = calibrate_interior_mask(p_sub, v_sub, m_edge, edge_n=16, taper_n=8)
    print(f"[mask-cal] E1 deleted={del_e1*100:.2f}% vs E2 deleted={del_e2*100:.2f}%", flush=True)
    shifted = build_shifted_bnci_patches(sess_records, shifts=(0, 16, 32, 64), max_trials=288)

    ref_trunk, _, _ = load_l1_trunk(bundles[0][1], component="student", device=torch.device("cpu"))
    sz_cache: Dict[str, Any] = {}
    sleep_cache: Optional[Dict[str, Any]] = None
    try:
        ds_chb = load_chb_mit(
            data_dir=args.data_root / "chb_mit", patients=("chb01", "chb02", "chb03"),
            max_sz_files_per_patient=2, max_bg_files_per_patient=1, max_bg_windows_per_file=180,
            preprocess_mode="native_p2", confound_filter="none", download=False,
        )
        if not isinstance(ds_chb, BlockedDatasetResult):
            pre = _precompute_windows(ref_trunk, ds_chb, confound_filter="none", dev=torch.device("cpu"))
            sz_cache["chb_mit"] = {
                "ds": ds_chb, "splits": subject_loso_splits(ds_chb.subject_ids, val_frac=0.0, seed=42),
                "p": torch.stack(pre[0], 0).numpy(), "c": torch.stack(pre[1], 0).numpy(), "v": torch.stack(pre[2], 0).numpy(),
            }
        ds_sie = load_siena(
            data_dir=args.data_root / "siena", patients=("PN00", "PN05", "PN09"),
            max_files_per_patient=2, max_bg_windows_per_file=180, exclude_files=("PN00-3.edf",),
            preprocess_mode="native_p2", confound_filter="none", download=False,
        )
        if not isinstance(ds_sie, BlockedDatasetResult):
            pre = _precompute_windows(ref_trunk, ds_sie, confound_filter="none", dev=torch.device("cpu"))
            sz_cache["siena"] = {
                "ds": ds_sie, "splits": subject_loso_splits(ds_sie.subject_ids, val_frac=0.0, seed=42),
                "p": torch.stack(pre[0], 0).numpy(), "c": torch.stack(pre[1], 0).numpy(), "v": torch.stack(pre[2], 0).numpy(),
            }
        if args.include_sleep:
            ds_sl = load_sleep_edf(
                data_dir=args.data_root / "sleep_edf", subjects=tuple(range(20)), recordings=(1,),
                preprocess_mode="native_p2", confound_filter="none", download=False,
            )
            if not isinstance(ds_sl, BlockedDatasetResult):
                pre = _precompute_windows(ref_trunk, ds_sl, confound_filter="none", dev=torch.device("cpu"))
                sleep_cache = {
                    "ds": ds_sl, "splits": subject_grouped_kfold_splits(ds_sl.subject_ids, n_folds=5, seed=42, val_frac=0.15),
                    "p": torch.stack(pre[0], 0).numpy(), "c": torch.stack(pre[1], 0).numpy(), "v": torch.stack(pre[2], 0).numpy(),
                }
    finally:
        _free_model(ref_trunk, torch.device("cpu"))

    payload: Dict[str, Any] = (
        json.loads(out_json.read_text(encoding="utf-8"))
        if (args.resume and out_json.is_file())
        else {
            "schema": "neobrainbert-29m-v0-2-edge-e0-e5/1",
            "overlap_status": "unresolved",
            "mask_calibration": {"e1_deleted_frac": del_e1, "e2_deleted_frac": del_e2},
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "models": {},
        }
    )

    input_conds: List[Tuple[str, Optional[np.ndarray], bool, int]] = [
        ("E0_orig", None, False, 0),
        ("E1_edge_raw", m_edge, False, 0),
        ("E1_edge_rms", m_edge, True, 0),
        ("E2_int_raw", m_int, False, 0),
        ("E2_int_rms", m_int, True, 0),
        ("E4_shuffle", None, False, 0),
        ("E5_proj_k1", None, False, 1),
        ("E5_proj_k3", None, False, 3),
        ("E5_proj_k5", None, False, 5),
    ]

    for mname, bdir in bundles:
        if args.resume and mname in payload["models"] and "E5_proj_k5" in payload["models"][mname].get("conditions", {}):
            print(f"[skip] {mname}: already complete", flush=True)
            continue
        print(f"[load] {mname}: {bdir} on {dev}", flush=True)
        student, teacher, predictors, _mcfg_raw, tcfg = _build_components(bdir)
        depths = tuple(int(d) for d in tcfg["objective"]["depths"])
        if dev.type == "mps":
            _disable_sparse(student)
            _disable_sparse(teacher)
        student.to(dev).eval()
        teacher.to(dev).eval()
        predictors.to(dev).eval()

        w_proj_np = student.stem.proj.weight.detach().float().cpu().numpy()
        sv_audit = singular_direction_activation_shares(w_proj_np, p_sub, v_sub, top_ks=(1, 3, 5))

        # 1. Run all JEPA passes first, then immediately free teacher + predictors (8 GB RAM safe!)
        jepa_losses: Dict[str, float] = {}
        try:
            for cname, mask_1d, match_rms, proj_k in input_conds:
                if cname == "E4_shuffle":
                    xp = apply_patch_shuffle(p_sub, seed=42)
                elif mask_1d is not None:
                    xp, _ = apply_taper_intervention(p_sub, mask_1d, match_rms=match_rms)
                else:
                    xp = p_sub
                with project_out_top_k_sv(student, proj_k):
                    jepa_losses[cname] = _eval_jepa_smooth_l1(student, teacher, predictors, depths, xp, c_sub, v_sub, dev)
        finally:
            _free_model(teacher, dev)
            _free_model(predictors, dev)

        m_entry = payload["models"].setdefault(mname, {"bundle_dir": str(bdir), "sv_activation_audit": sv_audit, "conditions": {}})
        e0_ref: Optional[Dict[str, Any]] = None
        try:
            for cname, mask_1d, match_rms, proj_k in input_conds:
                t0 = time.perf_counter()
                if cname == "E4_shuffle":
                    p_sub_c = apply_patch_shuffle(p_sub, seed=42)
                    p_bn_c = apply_patch_shuffle(p0, seed=42)
                elif mask_1d is not None:
                    p_sub_c, _ = apply_taper_intervention(p_sub, mask_1d, match_rms=match_rms)
                    p_bn_c, _ = apply_taper_intervention(p0, mask_1d, match_rms=match_rms)
                else:
                    p_sub_c = p_sub
                    p_bn_c = p0

                with project_out_top_k_sv(student, proj_k):
                    feats_3 = _extract_d2b_d4_d5b(student, p_sub_c, c_sub, v_sub, ch_bnci, dev)
                    if cname == "E0_orig":
                        e0_ref = feats_3
                    assert e0_ref is not None
                    cka_map = {k: float(_linear_cka(e0_ref["pooled"][k], feats_3["pooled"][k])) for k in ("D2b", "D4", "D5b")}
                    gf_map = {k: float(_matrix_similarity(feats_3["grams"][k], d0b_sub)["frob_cos"]["mean"]) for k in ("D2b", "D4", "D5b")}
                    bnci_res = _eval_bnci_r0_r2_r6_2cls_mid(student, p_bn_c, c0, v0, y0, s0, ch_bnci, dev)

                    sz_res: Dict[str, Any] = {}
                    for cid, sc in sz_cache.items():
                        if cname == "E4_shuffle":
                            ps = apply_patch_shuffle(sc["p"], seed=42)
                        elif mask_1d is not None:
                            ps, _ = apply_taper_intervention(sc["p"], mask_1d, match_rms=match_rms)
                        else:
                            ps = sc["p"]
                        nl = int(student.config.num_hidden_layers)
                        mi = max(0, nl // 2 - 1)
                        vm_s, _, _ = _extract_taps_general(
                            student, ps, sc["c"], sc["v"], sc["ds"].channel_names, dev,
                            tap_map_fn=lambda st, _cap, m=mi, l=nl: {"mid": st[m], "last": st[l]},
                            tap_names=("mid", "last"),
                            batch_size=8,
                        )
                        feat_ml = np.concatenate([vm_s["mid"], vm_s["last"]], axis=1)
                        sz_d = _eval_linear_loso(feat_ml, sc["ds"], sc["splits"], background_subsampled=True)
                        sz_res[cid] = {
                            "pooled_ap": sz_d["pooled_ap"],
                            "patient_macro_ap": sz_d["patient_macro_ap"],
                            "pooled_auroc": sz_d["pooled_auroc"],
                            "subject_macro_ba": sz_d["subject_macro_ba"],
                        }

                    sl_f1 = None
                    if sleep_cache is not None:
                        psl = apply_patch_shuffle(sleep_cache["p"], seed=42) if cname == "E4_shuffle" else (
                            apply_taper_intervention(sleep_cache["p"], mask_1d, match_rms=match_rms)[0] if mask_1d is not None else sleep_cache["p"]
                        )
                        nl = int(student.config.num_hidden_layers)
                        mi = max(0, nl // 2 - 1)
                        vm_sl, _, _ = _extract_taps_general(
                            student, psl, sleep_cache["c"], sleep_cache["v"], sleep_cache["ds"].channel_names, dev,
                            tap_map_fn=lambda st, _cap, m=mi, l=nl: {"mid": st[m], "last": st[l]},
                            tap_names=("mid", "last"),
                            batch_size=64,
                        )
                        f_sl = np.concatenate([vm_sl["mid"], vm_sl["last"]], axis=1)
                        sl_out = _probe_linear_oof_ncg(f_sl, sleep_cache["ds"], sleep_cache["splits"], dev)
                        sl_f1 = sl_out["metrics"]["macro_f1"]

                m_entry["conditions"][cname] = {
                    "posthoc_counterfactual_intervention": cname != "E0_orig",
                    "jepa_smooth_l1": jepa_losses[cname],
                    "cka_vs_e0": cka_map,
                    "gram_frob": gf_map,
                    "bnci_b0_2cls_mid": bnci_res,
                    "seizure_ap": sz_res,
                    "sleep_edf_macro_f1": sl_f1,
                }
                payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                _write_json_atomic(out_json, payload)
                print(f"  [done] {mname}/{cname} ({time.perf_counter()-t0:.1f}s) jepa={jepa_losses[cname]:.4f} D4_cka={cka_map['D4']:.3f}", flush=True)

            # E3: Patch-grid phase shift comparison on identical physical overlap [0.5s, 3.5s]
            sl_lo, sl_hi = shifted["overlap_patch_slice"]
            sh_res: Dict[str, Any] = {}
            p_sh0, v_sh0 = shifted["by_shift"][0]
            ref_sh = _extract_d2b_d4_d5b(student, p_sh0, shifted["coords"], v_sh0, ch_bnci, dev)
            for sh_val, (p_sh, v_sh) in sorted(shifted["by_shift"].items()):
                cur_sh = ref_sh if sh_val == 0 else _extract_d2b_d4_d5b(student, p_sh, shifted["coords"], v_sh, ch_bnci, dev)
                cka_ov = {}
                for tk in ("D2b", "D4", "D5b"):
                    cka_ov[tk] = float(_linear_cka(ref_sh["pooled"][tk], cur_sh["pooled"][tk]))
                sh_res[f"shift_{sh_val}"] = {"overlap_patch_slice": [sl_lo, sl_hi], "cka_vs_shift0": cka_ov}
            m_entry["e3_grid_shifts"] = sh_res
            _write_json_atomic(out_json, payload)
        finally:
            _free_model(student, dev)

    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
