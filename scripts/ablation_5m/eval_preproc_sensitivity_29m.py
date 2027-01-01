#!/usr/bin/env python3
"""Full 6-model x 7-protocol preprocessing sensitivity study on EEGMMIDB legacy_21_dev.

Covers:
  Part A: Delta_pretrain(P) vs Delta_protocol across Random_42/43/44, C5,
          Final_Student, Final_EMA on 940 shared trials (plus 942 check for P2/P3)
          under both inner-CV C and fixed C=1.0.
  Part B: Unified layer-wise representation drift (pooled CKA on 940 trials &
          token-level CKA/cos on 42 trials across Stem, block_0, block_5,
          block_11, final_norm) for ALL 6 models, plus held-out orthogonal
          Procrustes alignment for C5 swap_coords_only.
  Part C: Controlled 64->19ch montage robustness (CAR64-then-drop19 vs
          drop19-then-CAR19) across ALL 6 models on 42 trials under P2 Native.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.data import coords_from_names, fft_filter
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.schema import subject_grouped_kfold_splits
from neobert.eeg.eval_suite.stats import aggregate_subject_scores, holm_adjust, paired_subject_bootstrap
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone, _pool_state, load_l1_trunk
from neobert.eeg.preprocess import (
    preprocess_native_recording,
    resample_poly_signal,
    slice_native_epoch,
)
from neobert.eeg.probe import fit_sklearn_linear_probe
from scripts.ablation_5m.audit_stage3_v1_v2 import (
    PROTO_DIR,
    STD_19,
    _align_trials,
    _disable_sparse,
    _linear_cka,
    _load_c5_model,
    _load_configs,
    _select_trace_subset,
    _to_patches,
)
from scripts.run_eegmmidb_ablation import _eegbci_run_path, _read_and_standardize_raw

BUNDLE_DIR = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "final_l1"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "preproc_sensitivity_29m.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "PREPROC_SENSITIVITY_29M.md"
READOUTS = ("valid_mean_mid", "valid_mean_last", "valid_mean_mid_last", "lateralized_mid", "lateralized_last")
TRAINED_KEYS = ("c5", "final_student", "final_ema")
RANDOM_KEYS = ("random_42", "random_43", "random_44")


def _per_subj_ba(y_true: np.ndarray, y_pred: np.ndarray, subjs: Sequence[str]) -> Dict[str, float]:
    arr = np.asarray(subjs)
    return {str(s): float(balanced_accuracy_score(y_true[arr == s], y_pred[arr == s])) for s in sorted(set(arr.tolist()))}


def _eval_cv_c1(feats: np.ndarray, y: np.ndarray, subjs: Sequence[str], splits: List[Tuple[np.ndarray, np.ndarray]], seed: int = 42):
    sub_arr = np.asarray(subjs)
    x_all = np.asarray(feats, dtype=np.float64)
    grid = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    oof_cv = np.full(len(y), -1, dtype=np.int64)
    oof_c1 = np.full(len(y), -1, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for f_idx, (tr, te) in enumerate(splits):
            x_tr, y_tr, s_tr = x_all[tr], y[tr], sub_arr[tr]
            n_sp = min(4, len(set(s_tr.tolist())))
            inner = list(GroupKFold(n_splits=n_sp).split(x_tr, y_tr, s_tr))
            # Pre-scale each inner fold once and warm-start across increasing C.
            scaled_inner = []
            for ti, vi in inner:
                if np.unique(y_tr[ti]).size < 2:
                    continue
                sc_i = StandardScaler()
                scaled_inner.append((sc_i.fit_transform(x_tr[ti]), y_tr[ti], sc_i.transform(x_tr[vi]), y_tr[vi], s_tr[vi]))
            scores = {c: [] for c in grid}
            for xti, yti, xvi, yvi, svi in scaled_inner:
                clf_i = LogisticRegression(penalty="l2", C=grid[0], solver="lbfgs", max_iter=500, warm_start=True, random_state=seed + f_idx)
                u_s = np.unique(svi)
                for c_val in grid:
                    clf_i.C = c_val
                    clf_i.fit(xti, yti)
                    pred = clf_i.predict(xvi)
                    scores[c_val].append(float(np.mean([balanced_accuracy_score(yvi[svi == g], pred[svi == g]) for g in u_s])))
            best_c = grid[0]
            best_sc = -float("inf")
            for c_val in grid:
                ms = float(np.mean(scores[c_val])) if scores[c_val] else -float("inf")
                if ms > best_sc + 1e-12:
                    best_sc = ms
                    best_c = c_val
            sc = StandardScaler()
            xs_tr = sc.fit_transform(x_tr)
            xs_te = sc.transform(x_all[te])
            clf_best = LogisticRegression(penalty="l2", C=best_c, solver="lbfgs", max_iter=1000, random_state=seed + f_idx).fit(xs_tr, y_tr)
            oof_cv[te] = clf_best.predict(xs_te)
            if abs(best_c - 1.0) < 1e-12:
                oof_c1[te] = oof_cv[te]
            else:
                clf_1 = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=seed).fit(xs_tr, y_tr)
                oof_c1[te] = clf_1.predict(xs_te)
    return _per_subj_ba(y, oof_cv, subjs), _per_subj_ba(y, oof_c1, subjs)


def _cos_rel(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
    rel = float(np.linalg.norm(af - bf) / (na + 1e-12))
    return cos, rel


def _extract_full(model: torch.nn.Module, patches: np.ndarray, coords: np.ndarray, valid: np.ndarray,
                  ch_names: Sequence[str], dev: torch.device, trace_set: Optional[set] = None,
                  trace_idx: Optional[Sequence[int]] = None, want_stem_pool: bool = False):
    n = patches.shape[0]
    h = int(model.config.hidden_size)
    out = {k: np.empty((n, h if k.startswith("valid_mean") and "mid_last" not in k else (2 * h if "mid_last" in k else 4 * h)), dtype=np.float32) for k in READOUTS}
    stem_pool = np.empty((n, h), dtype=np.float32) if want_stem_pool else None
    tmap = {k: [] for k in ("stem", "block_0", "block_5", "block_11", "final_norm")}
    t_order: List[int] = []
    cap: Dict[str, torch.Tensor] = {}
    need_hook = want_stem_pool or (trace_idx is not None)
    hh = model.stem.register_forward_hook(lambda _m, _i, o: cap.__setitem__("stem", o.detach())) if need_hook else None
    try:
        with torch.inference_mode():
            for start in range(0, n, 8):
                end = min(n, start + 8)
                bp = torch.from_numpy(patches[start:end]).to(dev)
                bc = torch.from_numpy(coords[start:end]).to(dev)
                bv = torch.from_numpy(valid[start:end]).to(dev)
                bs, t_n, c_n, pl = bp.shape
                states = model(
                    bp.reshape(bs, t_n * c_n, pl),
                    coords=bc.reshape(bs, t_n * c_n, 4),
                    mask=None,
                    valid=bv.reshape(bs, t_n * c_n),
                    grid=(t_n, c_n),
                )
                mm = _pool_state(states[5], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                ml = _pool_state(states[12], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                out["valid_mean_mid"][start:end] = mm
                out["valid_mean_last"][start:end] = ml
                out["valid_mean_mid_last"][start:end] = np.concatenate([mm, ml], axis=-1)
                out["lateralized_mid"][start:end] = _pool_state(states[5], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
                out["lateralized_last"][start:end] = _pool_state(states[12], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
                if want_stem_pool and stem_pool is not None:
                    stem_pool[start:end] = _pool_state(cap["stem"], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                if trace_idx is not None and trace_set is not None:
                    loc = [j for j in range(start, end) if j in trace_set]
                    if loc:
                        rel = [j - start for j in loc]
                        t_order.extend(loc)
                        tmap["stem"].append(cap["stem"][rel].float().cpu().numpy())
                        tmap["block_0"].append(states[0][rel].float().cpu().numpy())
                        tmap["block_5"].append(states[5][rel].float().cpu().numpy())
                        tmap["block_11"].append(states[11][rel].float().cpu().numpy())
                        tmap["final_norm"].append(states[12][rel].float().cpu().numpy())
                del states
    finally:
        if hh is not None:
            hh.remove()
    tr_out = None
    if trace_idx is not None:
        pos = {idx: k for k, idx in enumerate(t_order)}
        perm = [pos[idx] for idx in trace_idx]
        tr_out = {k: np.concatenate(v, axis=0)[perm] for k, v in tmap.items()}
    return out, stem_pool, tr_out


def _make_coords(ch_names: Sequence[str], n: int, n_patches: int) -> np.ndarray:
    c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
    c_one[..., 3] = centres[:, None]
    return np.repeat(c_one.numpy()[None, ...], n, axis=0).astype(np.float32)


def _prep_protocol_inputs(proto: str, rows_v1: List[dict], ds_raw, v1_to_v2: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    ch_names = list(ds_raw.channel_names)
    n940 = len(rows_v1)
    if proto == "P0_legacy_fft641":
        p = np.load(PROTO_DIR / "data" / "p0_1" / "patches.npy").astype(np.float32)
        c = np.load(PROTO_DIR / "data" / "p0_1" / "coords.npy").astype(np.float32)
        v = np.ones((n940, 8, 64), dtype=bool)
        return p, c, v, None
    if proto == "P0_fft640_poly":
        p = np.empty((n940, 8, 64, 128), dtype=np.float32)
        for i, i2 in enumerate(v1_to_v2):
            sig = np.asarray(ds_raw.signals_uv[i2], dtype=np.float32)
            ft = fft_filter(torch.from_numpy(sig), float(ds_raw.sfreq), low=0.5, high=45.0, notch=(50.0, 60.0))
            rs = resample_poly_signal((ft - ft.mean(dim=0, keepdim=True)).numpy(), float(ds_raw.sfreq), 256.0)
            rt = torch.from_numpy(rs)
            med = rt.median(dim=-1, keepdim=True).values
            q1, q3 = torch.quantile(rt, 0.25, dim=-1, keepdim=True), torch.quantile(rt, 0.75, dim=-1, keepdim=True)
            p[i] = _to_patches(((rt - med) / (q3 - q1).clamp_min(1e-6)).clamp(-10.0, 10.0).numpy(), 1024, 128)
        c = _make_coords(ch_names, n940, 8)
        v = np.ones((n940, 8, 64), dtype=bool)
        return p, c, v, None
    if proto == "P1_align_v2_epoch_sos":
        p = np.empty((n940, 8, 64, 128), dtype=np.float32)
        v = np.empty((n940, 8, 64), dtype=bool)
        for i, i2 in enumerate(v1_to_v2):
            sig = np.asarray(ds_raw.signals_uv[i2], dtype=np.float32)
            qc = preprocess_native_recording(sig, float(ds_raw.sfreq), "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0), window_seconds=4.0)
            ep, cv, _ = slice_native_epoch(qc, float(ds_raw.sfreq), 0, 640, drop_initial_sec=0.0, qc_window_seconds=4.0)
            p[i] = _to_patches(ep, 1024, 128)
            v[i] = np.broadcast_to(cv[None, :], (8, 64)).copy()
        return p, _make_coords(ch_names, n940, 8), v, None
    mode_map = {
        "P2_native": ("native_p2", "none", 8),
        "P3_clean_4_40": ("native_p2", "bakas2025", 6),
        "P4_mi_8_30": ("native_p4_mi", "none", 8),
        "P5_slow_05_4": ("native_p5_slow", "none", 8),
    }
    pmode, cf, n_pat = mode_map[proto]
    ds_p = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode=pmode, confound_filter=cf, download=False)
    p942 = np.stack([_to_patches(ds_p.signals_uv[i], n_pat * 128, 128) for i in range(len(ds_p))], axis=0).astype(np.float32)
    c942 = _make_coords(ch_names, len(ds_p), n_pat)
    v942 = np.repeat(ds_p.metadata["channel_valid"][:, None, :], n_pat, axis=1).astype(bool)
    extra = (p942, c942, v942) if proto in ("P2_native", "P3_clean_4_40") else None
    return p942[v1_to_v2], c942[v1_to_v2], v942[v1_to_v2], extra


def _run_montage_car_comparison(models: Dict[str, torch.nn.Module], rows_v1: List[dict], trace_idx: List[int],
                                ch_names: Sequence[str], dev: torch.device) -> Dict[str, Any]:
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    clean_names = [n.rstrip(".").upper() for n in ch_names]
    keep = [clean_names.index(ch) for ch in STD_19 if ch in clean_names]
    assert len(keep) == 19
    ch19 = [ch_names[i] for i in keep]

    n42 = len(trace_idx)
    p64 = np.empty((n42, 8, 64, 128), dtype=np.float32)
    v64 = np.empty((n42, 8, 64), dtype=bool)
    p19_recar = np.empty((n42, 8, 19, 128), dtype=np.float32)
    v19_recar = np.empty((n42, 8, 19), dtype=bool)

    cache_rec: Dict[Tuple[int, int], Any] = {}
    for out_i, r_idx in enumerate(trace_idx):
        r = rows_v1[r_idx]
        sr = (int(r["subject"]), int(r["run"]))
        if sr not in cache_rec:
            raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, sr[0], sr[1])))
            sfreq = float(raw.info["sfreq"])
            duv = (raw.get_data() * 1e6).astype(np.float32)
            qc64 = preprocess_native_recording(duv, sfreq, "average", window_seconds=15.0, allow_sparse=False)
            qc19 = preprocess_native_recording(duv[keep], sfreq, "average", window_seconds=15.0, allow_sparse=False)
            cache_rec[sr] = (sfreq, qc64, qc19)
        sfreq, qc64, qc19 = cache_rec[sr]
        onset = int(r["native_start_sample"])
        ep64, cv64, _ = slice_native_epoch(qc64, sfreq, onset, 640)
        ep19, cv19, _ = slice_native_epoch(qc19, sfreq, onset, 640)
        p64[out_i] = _to_patches(ep64); v64[out_i] = np.broadcast_to(cv64[None, :], (8, 64)).copy()
        p19_recar[out_i] = _to_patches(ep19); v19_recar[out_i] = np.broadcast_to(cv19[None, :], (8, 19)).copy()

    c64 = _make_coords(ch_names, n42, 8)
    c19 = c64[:, :, keep, :].copy()
    p19_car64 = p64[:, :, keep, :].copy()
    v19_car64 = v64[:, :, keep].copy()

    def _run3(mod, pp, cc, vv):
        cap = {}
        hh = mod.stem.register_forward_hook(lambda _m, _i, o: cap.__setitem__("stem", o.detach().float()))
        try:
            with torch.inference_mode():
                bs, t_n, c_n, pl = pp.shape
                bt, bc, bv = torch.from_numpy(pp).to(dev), torch.from_numpy(cc).to(dev), torch.from_numpy(vv).to(dev)
                st = mod(bt.reshape(bs, t_n * c_n, pl), bc.reshape(bs, t_n * c_n, 4), mask=None, valid=bv.reshape(bs, t_n * c_n), grid=(t_n, c_n))
                return {"stem": cap["stem"].cpu().numpy().reshape(bs, t_n, c_n, -1),
                        "mid": st[5].float().cpu().numpy().reshape(bs, t_n, c_n, -1),
                        "last": st[12].float().cpu().numpy().reshape(bs, t_n, c_n, -1)}
        finally:
            hh.remove()

    out: Dict[str, Any] = {"n_trials": n42, "models": {}}
    for mname, mod in models.items():
        ref = _run3(mod, p64, c64, v64)
        m_res = {}
        for mode_tag, pp, vv in (("car64_then_drop19", p19_car64, v19_car64), ("drop19_then_car19", p19_recar, v19_recar)):
            alt = _run3(mod, pp, c19, vv)
            m_res[mode_tag] = {}
            for dk in ("stem", "mid", "last"):
                r_c = ref[dk][:, :, keep, :]
                r_vf = v64.astype(np.float32)[..., None]
                r_pool = (ref[dk] * r_vf).sum((1, 2)) / np.maximum(r_vf.sum((1, 2)), 1.0)
                a_vf = vv.astype(np.float32)[..., None]
                a_pool = (alt[dk] * a_vf).sum((1, 2)) / np.maximum(a_vf.sum((1, 2)), 1.0)
                pc, _ = _cos_rel(r_pool, a_pool)
                cc_cos, _ = _cos_rel(r_c[vv & v64[:, :, keep]], alt[dk][vv & v64[:, :, keep]])
                m_res[mode_tag][dk] = {
                    "pooled_cos": pc, "pooled_cka": _linear_cka(r_pool, a_pool),
                    "common_ch_cos": cc_cos,
                }
        out["models"][mname] = m_res
        print(
            f"[montage42] {mname:14s} | last car64_drop19 pool={m_res['car64_then_drop19']['last']['pooled_cos']:.3f} ch={m_res['car64_then_drop19']['last']['common_ch_cos']:.3f} "
            f"| drop19_car19 pool={m_res['drop19_then_car19']['last']['pooled_cos']:.3f} ch={m_res['drop19_then_car19']['last']['common_ch_cos']:.3f}",
            flush=True,
        )
    return out


def _procrustes_coords_check(model, ch_names, y_940, splits, dev) -> Dict[str, Any]:
    p1 = np.load(PROTO_DIR / "data" / "p0_1" / "patches.npy").astype(np.float32)
    c1 = np.load(PROTO_DIR / "data" / "p0_1" / "coords.npy").astype(np.float32)
    c2 = _make_coords(ch_names, len(y_940), 8)
    v1 = np.ones((len(y_940), 8, 64), dtype=bool)
    f1, _, _ = _extract_full(model, p1, c1, v1, ch_names, dev)
    f2, _, _ = _extract_full(model, p1, c2, v1, ch_names, dev)
    res = {}
    for key in ("valid_mean_mid", "valid_mean_last"):
        x1, x2 = f1[key].astype(np.float64), f2[key].astype(np.float64)
        cos_b, rel_b, cos_a, rel_a = [], [], [], []
        for tr, te in splits:
            m1, m2 = x1[tr].mean(0, keepdims=True), x2[tr].mean(0, keepdims=True)
            r_mat, _ = orthogonal_procrustes(x1[tr] - m1, x2[tr] - m2)
            xt1 = x1[te] - m1
            xt2 = x2[te] - m2
            cb, rb = _cos_rel(xt1, xt2)
            ca, ra = _cos_rel(xt1 @ r_mat, xt2)
            cos_b.append(cb); rel_b.append(rb); cos_a.append(ca); rel_a.append(ra)
        res[key] = {
            "cos_before": float(np.mean(cos_b)), "cos_after_procrustes": float(np.mean(cos_a)),
            "rel_l2_before": float(np.mean(rel_b)), "rel_l2_after_procrustes": float(np.mean(rel_a)),
        }
        print(f"[procrustes] {key:16s} | cos {np.mean(cos_b):.4f}->{np.mean(cos_a):.4f} | rel_L2 {np.mean(rel_b):.4f}->{np.mean(rel_a):.4f}", flush=True)
    return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-part-bc",
        action="store_true",
        help="Load completed Part A protocols from OUT_JSON and run only Part B/C + Markdown rendering.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    c5 = _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    final_stu = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0])
    final_ema = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="teacher_ema", device=dev)[0])
    models: Dict[str, torch.nn.Module] = {"c5": c5, "final_student": final_stu, "final_ema": final_ema}
    for s in (42, 43, 44):
        models[f"random_{s}"] = _disable_sparse(make_random_init_reference(final_stu, seed=s).to(dev))

    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    ds_raw = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
    v1_to_v2, _ = _align_trials(rows_v1, ds_raw)
    ch_names = list(ds_raw.channel_names)
    y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
    splits = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
    sp_942 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(ds_raw.subject_ids, n_folds=5, seed=42, val_frac=0.15)]
    trace_idx = _select_trace_subset(rows_v1)
    trace_set = set(trace_idx)

    protocols = [
        "P2_native",
        "P0_fft640_poly",
        "P1_align_v2_epoch_sos",
        "P3_clean_4_40",
        "P4_mi_8_30",
        "P5_slow_05_4",
        "P0_legacy_fft641",
    ]
    keep_trace_protos = {"P0_legacy_fft641", "P1_align_v2_epoch_sos", "P2_native", "P3_clean_4_40"}
    stored_pool: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    stored_tok: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    if args.resume_part_bc:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        missing = [pr for pr in protocols if pr not in payload.get("protocols", {})]
        assert not missing, f"--resume-part-bc missing protocols in {OUT_JSON}: {missing}"
        payload["layerwise_drift"] = {}
        payload["procrustes_c5_coords"] = {}
        payload["montage_64_to_19_car_comparison"] = {}
        print(f"[resume] loaded {len(payload['protocols'])} Part A protocols from {OUT_JSON}", flush=True)
    else:
        payload = {
            "schema": "neobrainbert-preproc-sensitivity-29m/1",
            "protocols": {},
            "protocols_942_check": {},
            "layerwise_drift": {},
            "procrustes_c5_coords": {},
            "montage_64_to_19_car_comparison": {},
        }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    run_protos = [pr for pr in protocols if pr in keep_trace_protos] if args.resume_part_bc else protocols
    for proto in run_protos:
        tp = time.perf_counter()
        p, c, v, extra942 = _prep_protocol_inputs(proto, rows_v1, ds_raw, v1_to_v2)
        want_tr = proto in keep_trace_protos
        if args.resume_part_bc:
            for mname, mod in models.items():
                feats, sp_pool, tr42 = _extract_full(
                    mod, p, c, v, ch_names, dev,
                    trace_set=trace_set,
                    trace_idx=trace_idx,
                    want_stem_pool=True,
                )
                assert sp_pool is not None and tr42 is not None
                stored_pool.setdefault(proto, {})[mname] = {"stem": sp_pool, "mid": feats["valid_mean_mid"], "last": feats["valid_mean_last"]}
                stored_tok.setdefault(proto, {})[mname] = tr42
            print(f"[resume-extract] {proto:22s} ({time.perf_counter()-tp:4.1f}s)", flush=True)
            gc.collect()
            continue
        p_res: Dict[str, Any] = {r: {"models": {}, "vs_random": {}} for r in READOUTS}
        sba_store: Dict[str, Dict[str, Tuple[Dict[str, float], Dict[str, float]]]] = {r: {} for r in READOUTS}
        for mname, mod in models.items():
            feats, sp_pool, tr42 = _extract_full(
                mod, p, c, v, ch_names, dev,
                trace_set=trace_set if want_tr else None,
                trace_idx=trace_idx if want_tr else None,
                want_stem_pool=want_tr,
            )
            if want_tr and sp_pool is not None and tr42 is not None:
                stored_pool.setdefault(proto, {})[mname] = {"stem": sp_pool, "mid": feats["valid_mean_mid"], "last": feats["valid_mean_last"]}
                stored_tok.setdefault(proto, {})[mname] = tr42
            seed = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
            for r in READOUTS:
                scv, sc1 = _eval_cv_c1(feats[r], y_940, subjs_940, splits, seed=seed)
                sba_store[r][mname] = (scv, sc1)
                p_res[r]["models"][mname] = {
                    "ba_cv": float(np.mean(list(scv.values()))),
                    "ba_c1": float(np.mean(list(sc1.values()))),
                    "per_subject_ba_cv": scv,
                }
        holm_keys, holm_ps = [], []
        for r in READOUTS:
            rc = aggregate_subject_scores([sba_store[r][k][0] for k in RANDOM_KEYS])
            r1 = aggregate_subject_scores([sba_store[r][k][1] for k in RANDOM_KEYS])
            p_res[r]["random_mean_cv"] = float(np.mean(list(rc.values())))
            p_res[r]["random_mean_c1"] = float(np.mean(list(r1.values())))
            for tk in TRAINED_KEYS:
                bc = paired_subject_bootstrap(sba_store[r][tk][0], rc)
                b1 = paired_subject_bootstrap(sba_store[r][tk][1], r1)
                p_res[r]["vs_random"][tk] = {
                    "delta_cv_pp": float(bc["delta"] * 100.0), "ci_low_cv_pp": float(bc["ci_low"] * 100.0),
                    "ci_high_cv_pp": float(bc["ci_high"] * 100.0), "p_cv": float(bc["p_value"]),
                    "delta_c1_pp": float(b1["delta"] * 100.0), "p_c1": float(b1["p_value"]),
                }
                if tk == "final_student":
                    holm_keys.append(r); holm_ps.append(float(bc["p_value"]))
        adj = holm_adjust(holm_ps)
        for rk, ap in zip(holm_keys, adj):
            p_res[rk]["vs_random"]["final_student"]["holm_p_cv"] = float(ap)
        payload["protocols"][proto] = p_res
        vm_l, lm = p_res["valid_mean_last"], p_res["lateralized_mid"]
        print(
            f"[proto] {proto:22s} ({time.perf_counter()-tp:4.1f}s) | "
            f"vm_last: C5={vm_l['models']['c5']['ba_cv']*100:.2f} Fin={vm_l['models']['final_student']['ba_cv']*100:.2f} "
            f"EMA={vm_l['models']['final_ema']['ba_cv']*100:.2f} Rnd={vm_l['random_mean_cv']*100:.2f} | "
            f"lat_mid: C5={lm['models']['c5']['ba_cv']*100:.2f} Fin={lm['models']['final_student']['ba_cv']*100:.2f} "
            f"EMA={lm['models']['final_ema']['ba_cv']*100:.2f} Rnd={lm['random_mean_cv']*100:.2f}",
            flush=True,
        )
        if extra942 is not None:
            p942, c942, v942 = extra942
            feats942_by_model = {}
            for mname, mod in models.items():
                f942, _, _ = _extract_full(mod, p942, c942, v942, ch_names, dev)
                feats942_by_model[mname] = {r: f942[r] for r in ("valid_mean_mid", "valid_mean_last", "lateralized_mid")}
                del f942
            chk = {}
            for r in ("valid_mean_mid", "valid_mean_last", "lateralized_mid"):
                sba_942_cv, sba_942_c1 = {}, {}
                for mname in models:
                    seed = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
                    scv, sc1 = _eval_cv_c1(feats942_by_model[mname][r], ds_raw.labels, ds_raw.subject_ids, sp_942, seed=seed)
                    sba_942_cv[mname] = scv; sba_942_c1[mname] = sc1
                rc = aggregate_subject_scores([sba_942_cv[k] for k in RANDOM_KEYS])
                chk[r] = {
                    "c5_cv": float(np.mean(list(sba_942_cv["c5"].values()))),
                    "final_cv": float(np.mean(list(sba_942_cv["final_student"].values()))),
                    "ema_cv": float(np.mean(list(sba_942_cv["final_ema"].values()))),
                    "rnd_cv": float(np.mean(list(rc.values()))),
                    "final_delta_cv_pp": float(paired_subject_bootstrap(sba_942_cv["final_student"], rc)["delta"] * 100.0),
                }
            del feats942_by_model
            payload["protocols_942_check"][proto] = chk
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        gc.collect()

    # Part B: Unified layer-wise representation drift across ALL 6 models
    pairs = [
        ("P0_legacy_fft641", "P1_align_v2_epoch_sos"),
        ("P2_native", "P1_align_v2_epoch_sos"),
        ("P2_native", "P3_clean_4_40"),
    ]
    for pa, pb in pairs:
        pkey = f"{pa}__vs__{pb}"
        pair_d: Dict[str, Any] = {}
        for mname in list(RANDOM_KEYS) + list(TRAINED_KEYS):
            p_cka = {dk: _linear_cka(stored_pool[pa][mname][dk], stored_pool[pb][mname][dk]) for dk in ("stem", "mid", "last")}
            t_stats = {}
            for dk in ("stem", "block_0", "block_5", "block_11", "final_norm"):
                a, b = stored_tok[pa][mname][dk], stored_tok[pb][mname][dk]
                n_common = min(a.shape[1], b.shape[1])
                if a.shape[1] != b.shape[1]:
                    a, b = a[:, -n_common:, :], b[:, -n_common:, :]
                cos_t, rel_t = _cos_rel(a, b)
                t_stats[dk] = {
                    "cos": cos_t,
                    "rel_l2": rel_t,
                    "cka": _linear_cka(a.reshape(42, -1), b.reshape(42, -1)),
                    "n_tokens_compared": int(n_common),
                }
            pair_d[mname] = {"pooled_cka_940": p_cka, "token_42": t_stats}
            print(
                f"[drift] {pkey:46s} {mname:14s} | pool_CKA stem={p_cka['stem']:.3f} mid={p_cka['mid']:.3f} last={p_cka['last']:.3f} "
                f"| tok_CKA stem={t_stats['stem']['cka']:.3f} b5={t_stats['block_5']['cka']:.3f} last={t_stats['final_norm']['cka']:.3f}",
                flush=True,
            )
        payload["layerwise_drift"][pkey] = pair_d
    del stored_pool, stored_tok
    gc.collect()

    # Procrustes check on C5 swap_coords_only
    payload["procrustes_c5_coords"] = _procrustes_coords_check(c5, ch_names, y_940, splits, dev)
    # Part C: Controlled 64->19ch montage robustness (CAR64 vs CAR19) across all 6 models
    payload["montage_64_to_19_car_comparison"] = _run_montage_car_comparison(models, rows_v1, trace_idx, ch_names, dev)
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Render Markdown report
    lines = [
        "# 29M Preprocessing Sensitivity & $\\Delta_{\\mathrm{pretrain}}(P)$ Report (EEGMMIDB `legacy_21_dev`, 940 Shared Trials)",
        "",
        "## 1. $\\Delta_{\\mathrm{pretrain}}(P)$ Across 7 Protocols (`C5`, `Final`, `EMA` vs 3-Seed `Random`, Inner-CV `C`)",
        "",
        "| Protocol | Readout | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_C5` (pp) | `Δ_Final` (pp, p / Holm) | `Δ_EMA` (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for proto in protocols:
        for r in ("valid_mean_mid", "valid_mean_last", "lateralized_mid"):
            d = payload["protocols"][proto][r]
            vr = d["vs_random"]
            lines.append(
                f"| `{proto}` | `{r}` | {d['models']['c5']['ba_cv']*100:.2f}% | "
                f"{d['models']['final_student']['ba_cv']*100:.2f}% | {d['models']['final_ema']['ba_cv']*100:.2f}% | "
                f"{d['random_mean_cv']*100:.2f}% | {vr['c5']['delta_cv_pp']:+.2f} | "
                f"{vr['final_student']['delta_cv_pp']:+.2f} (p={vr['final_student']['p_cv']:.4f} / H={vr['final_student']['holm_p_cv']:.4f}) | "
                f"{vr['final_ema']['delta_cv_pp']:+.2f} |"
            )
    lines.extend([
        "",
        "## 2. Unified Layer-Wise Representation Drift (`P0 vs P1`, `P2 vs P1`, `P2 vs P3`) Across All 6 Models",
        "",
        "_Note: `P2_native__vs__P3_clean_4_40` compares the overlapping trailing `384` tokens (`[1.0s, 4.0s)`) for `Tok CKA`/`Tok Cos` because `P3_clean_4_40` drops the initial `1.0s` (`128` tokens)._",
        "",
        "| Pair | Model | Pool CKA `stem` | Pool CKA `mid` | Pool CKA `last` | Tok CKA `stem` | Tok CKA `b5` | Tok CKA `last` | Tok Cos `last` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pkey, pd in payload["layerwise_drift"].items():
        for mname, md in pd.items():
            pc, ts = md["pooled_cka_940"], md["token_42"]
            lines.append(
                f"| `{pkey}` | `{mname}` | {pc['stem']:.3f} | {pc['mid']:.3f} | {pc['last']:.3f} | "
                f"{ts['stem']['cka']:.3f} | {ts['block_5']['cka']:.3f} | {ts['final_norm']['cka']:.3f} | {ts['final_norm']['cos']:.3f} |"
            )
    lines.extend([
        "",
        "## 3. Held-Out Orthogonal Procrustes Alignment (`C5` `V1_coords` vs `V2_coords`)",
        "",
        f"`{payload['procrustes_c5_coords']}`",
        "",
        "## 4. Controlled 64→19ch Montage Robustness Under `P2 Native` (42 Balanced Trials, Both CAR Orders)",
        "",
        "| Model | `CAR64→drop19` Last Pool Cos / CKA | `CAR64→drop19` Last Ch Cos | `drop19→CAR19` Last Pool Cos / CKA | `drop19→CAR19` Last Ch Cos |",
        "|---|---|---|---|---|",
    ])
    for mname, md in payload["montage_64_to_19_car_comparison"]["models"].items():
        a, b = md["car64_then_drop19"]["last"], md["drop19_then_car19"]["last"]
        lines.append(
            f"| `{mname}` | {a['pooled_cos']:.3f} / {a['pooled_cka']:.3f} | {a['common_ch_cos']:.3f} | "
            f"{b['pooled_cos']:.3f} / {b['pooled_cka']:.3f} | {b['common_ch_cos']:.3f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[sensitivity] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
