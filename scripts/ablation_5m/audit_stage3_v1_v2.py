#!/usr/bin/env python3
"""Stage 3 numerical consistency audit & 2x2 crossover: protocol_v1 vs alignment_v2.

Fast two-phase design (strictly read-only on evaluation/protocol_v1/, checkpoints/,
and neobert/eeg/*; writes only under evaluation/alignment_v2/reports/):

  --phase cpu-align (sandboxed, ~60-90s):
      P0/P1 contract & QC mask audit across all 940 shared trials, CPU FP32
      11-breakpoint trace on the deterministic 42-trial subset (21 subj x 2),
      real-weight 29M C5 Montage Conditions A/B/C/D check on 4 trials (64->19ch),
      and saves 8-trial + 42-trial CPU FP32 reference arrays to /tmp/stage3_cpu_ref.npz.

  --phase mps-crossover (isolated BypassSandbox: true, ~2.5-3.5m):
      Parity-gates MPS FP32 (dense & sparse) vs CPU FP32 (< 2e-3 max_abs),
      runs all 8 full-940-trial crossover & single-factor swap cells + 940->942
      row bridge + conditional preprocessing sub-ablation on MPS FP32, evaluates
      Proto A/B/C, updates trace breakpoints 10 (full 940) & 11 (logits), removes
      /tmp/stage3_cpu_ref.npz, and writes final JSON + Markdown report.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_DATA", str(REPO_ROOT / "evaluation" / "protocol_v1" / "data" / "eegmmidb_raw"))

import numpy as np
import torch
from torch.nn import functional as F
import yaml
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from neobert.eeg.data import EEGRecord, coords_from_names, fft_filter, preprocess_record
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.schema import subject_grouped_kfold_splits
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import (
    NeoBrainBERTNeuroAtlasBackbone,
    _pool_state,
    _resolve_tap_indices,
    _strip_trunk_prefix,
)
from neobert.eeg.preprocess import (
    PreprocessConfig,
    apply_reference,
    preprocess_and_qc,
    resample_poly_signal,
    sos_bandpass_notch,
    sos_highpass,
)
from neobert.eeg.probe import fit_sklearn_linear_probe
from scripts.run_eegmmidb_ablation import (
    _eegbci_run_path,
    _extract_coords_from_raw,
    _pool_representation,
    _read_and_standardize_raw,
)

PROTO_DIR = REPO_ROOT / "evaluation" / "protocol_v1"
C5_V1_PATH = PROTO_DIR / "checkpoints" / "C5" / "student.safetensors"
C5_ARCHIVE_PATH = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "C5" / "student.safetensors"
EXPECTED_C5_SHA = "68201c3eefa50b68fae7d5c38867342dba5d1a9f6426b8a0439fc086d457e832"
CFG_V1_YAML = REPO_ROOT / "conf" / "eeg_pretraining_29m_musa.yaml"
CFG_V2_YAML = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "final_l1" / "model_config.yaml"

OUT_JSON_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2" / "reports" / "stage3_v1_v2_audit.json"
OUT_MD_DEFAULT = REPO_ROOT / "evaluation" / "alignment_v2" / "reports" / "STAGE3_V1_V2_AUDIT.md"
CPU_REF_PATH = Path("/tmp/stage3_cpu_ref.npz")

READOUT_KEYS = ("valid_mean_mid", "valid_mean_last", "lateralized_mid", "lateralized_last")
MOTOR_CHS = ("C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4")
TRACED_CELLS = ("v1in_v1ep", "v1in_v2ep", "v2in_v2ep", "swap_patches_only", "swap_coords_only", "swap_valid_only")
STD_19 = (
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
    "T7", "C3", "CZ", "C4", "T8",
    "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def _disable_sparse(model: torch.nn.Module) -> torch.nn.Module:
    for m in model.modules():
        for attr in ("sparse_frames", "sparse_spatial_frames", "sparse_temporal_frames", "sparse_stem"):
            if hasattr(m, attr):
                setattr(m, attr, False)
    return model


def _load_configs() -> Tuple[EEGModelConfig, Dict[str, Any]]:
    raw_v1 = dict(yaml.safe_load(CFG_V1_YAML.read_text(encoding="utf-8"))["model"])
    raw_v2 = dict(yaml.safe_load(CFG_V2_YAML.read_text(encoding="utf-8")))
    diffs: Dict[str, Dict[str, Any]] = {}
    for k in sorted(set(raw_v1.keys()) | set(raw_v2.keys())):
        if raw_v1.get(k) != raw_v2.get(k):
            diffs[k] = {"v1": raw_v1.get(k), "v2": raw_v2.get(k)}
    cfg_dict = dict(raw_v2)
    cfg_dict.pop("model_type", None)
    for k in ("layer_types", "stem_conv_kernels", "temporal_dilations", "temporal_shifts", "coord_scale"):
        if k in cfg_dict and cfg_dict[k] is not None:
            cfg_dict[k] = tuple(cfg_dict[k])
    return EEGModelConfig(**cfg_dict), diffs


def _load_c5_model(cfg: EEGModelConfig, device: torch.device, disable_sparse: bool = False) -> EEGNeoBERT:
    model = EEGNeoBERT(cfg)
    state = _strip_trunk_prefix(load_file(str(C5_ARCHIVE_PATH)))
    model.load_state_dict(state, strict=True)
    if disable_sparse:
        _disable_sparse(model)
    return model.to(device).eval()


def _subject_macro_ba(y_true: np.ndarray, y_pred: np.ndarray, subjs: Sequence[str]) -> float:
    arr = np.asarray(subjs)
    return float(np.mean([balanced_accuracy_score(y_true[arr == s], y_pred[arr == s]) for s in sorted(set(arr.tolist()))]))


def _eval_proto_fixed_c(
    feats: np.ndarray, y: np.ndarray, subjs: Sequence[str], splits: List[Tuple[np.ndarray, np.ndarray]],
    *, c_val: float = 1.0, seed: int = 42,
) -> Tuple[float, np.ndarray]:
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    for tr, te in splits:
        sc = StandardScaler()
        x_tr = sc.fit_transform(feats[tr].astype(np.float64))
        x_te = sc.transform(feats[te].astype(np.float64))
        clf = LogisticRegression(penalty="l2", C=c_val, solver="lbfgs", max_iter=5000, random_state=seed)
        clf.fit(x_tr, y[tr])
        oof_pred[te] = clf.predict(x_te)
        oof_logits[te] = clf.decision_function(x_te)
    assert np.all(oof_pred >= 0)
    return _subject_macro_ba(y, oof_pred, subjs), oof_logits


def _eval_proto_inner_cv(
    feats: np.ndarray, y: np.ndarray, subjs: Sequence[str], splits: List[Tuple[np.ndarray, np.ndarray]],
    *, seed: int = 42,
) -> Tuple[float, np.ndarray, List[float]]:
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    best_cs: List[float] = []
    sub_arr = np.asarray(subjs)
    for f_idx, (tr, te) in enumerate(splits):
        fit = fit_sklearn_linear_probe(
            feats, y, tr, subjects=sub_arr, task="classification",
            c_grid=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0), inner_folds=4, max_iter=5000, seed=seed + f_idx,
        )
        pipe = fit["pipeline"]
        best_cs.append(float(fit["best_c"]))
        oof_pred[te] = pipe.predict(feats[te])
        oof_logits[te] = pipe.decision_function(feats[te])
    assert np.all(oof_pred >= 0)
    return _subject_macro_ba(y, oof_pred, subjs), oof_logits, best_cs


def _eval_all_protos(
    feats_dict: Dict[str, np.ndarray], y: np.ndarray, subjs: Sequence[str],
    sp_v2_val15: List[Tuple[np.ndarray, np.ndarray]], sp_p0_s42: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    metrics: Dict[str, Any] = {}
    logits: Dict[str, Dict[str, np.ndarray]] = {"proto_a": {}, "proto_b": {}}
    for k in READOUT_KEYS:
        ba_a, lg_a, cs_a = _eval_proto_inner_cv(feats_dict[k], y, subjs, sp_v2_val15, seed=42)
        ba_b, lg_b = _eval_proto_fixed_c(feats_dict[k], y, subjs, sp_v2_val15, c_val=1.0, seed=42)
        ba_c, _ = _eval_proto_fixed_c(feats_dict[k], y, subjs, sp_p0_s42, c_val=1.0, seed=42)
        metrics[k] = {
            "proto_a_align_v2_innercv": ba_a,
            "proto_a_best_cs": cs_a,
            "proto_b_align_v2_c1": ba_b,
            "proto_c_p0_1_c1": ba_c,
        }
        logits["proto_a"][k] = lg_a
        logits["proto_b"][k] = lg_b
    return metrics, logits


def _linear_cka(a2d: np.ndarray, b2d: np.ndarray) -> Optional[float]:
    if a2d.ndim != 2 or b2d.ndim != 2 or a2d.shape[0] != b2d.shape[0] or a2d.shape[0] < 2:
        return None
    x = a2d.astype(np.float64)
    y = b2d.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    kx = x @ x.T
    ky = y @ y.T
    nx = float(np.linalg.norm(kx, ord="fro"))
    ny = float(np.linalg.norm(ky, ord="fro"))
    if nx <= 1e-12 or ny <= 1e-12:
        return None
    return float(np.sum(kx * ky) / (nx * ny))


def _cross_subject_var(arr: np.ndarray, subjs: Optional[Sequence[str]]) -> Optional[float]:
    if subjs is None or len(subjs) != arr.shape[0]:
        return None
    flat = arr.reshape(arr.shape[0], -1).astype(np.float64)
    sub_arr = np.asarray(subjs)
    uniq = sorted(set(sub_arr.tolist()))
    if len(uniq) < 2:
        return None
    gm = flat.mean(axis=0)
    means = np.stack([flat[sub_arr == s].mean(axis=0) - gm for s in uniq], axis=0)
    return float(np.mean(np.sum(means ** 2, axis=1) / max(flat.shape[1], 1)))


def _compare_arrays(
    a_in: np.ndarray, b_in: np.ndarray,
    *, subjs: Optional[Sequence[str]] = None, is_1d_logits: bool = False,
    is_mask: bool = False, cka_on_rows: bool = True,
) -> Dict[str, Any]:
    a = np.asarray(a_in, dtype=np.float64)
    b = np.asarray(b_in, dtype=np.float64)
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    diff = a - b
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    na = float(np.linalg.norm(a.ravel()))
    nb = float(np.linalg.norm(b.ravel()))
    rel_l2 = float(np.linalg.norm(diff.ravel()) / (na + 1e-12))
    cos_global = None if (na <= 1e-12 or nb <= 1e-12) else float(np.dot(a.ravel(), b.ravel()) / (na * nb))
    out: Dict[str, Any] = {
        "shape": list(a.shape),
        "max_abs": max_abs,
        "relative_l2": rel_l2,
        "cosine_global": cos_global,
        "cosine_sample_mean": None,
        "linear_cka": None,
        "cross_subject_var_a": _cross_subject_var(a, subjs) if subjs is not None else None,
        "cross_subject_var_b": _cross_subject_var(b, subjs) if subjs is not None else None,
        "cross_subject_var_ratio": None,
    }
    if out["cross_subject_var_a"] is not None and out["cross_subject_var_b"] is not None and out["cross_subject_var_a"] > 1e-12:
        out["cross_subject_var_ratio"] = float(out["cross_subject_var_b"] / out["cross_subject_var_a"])
    if is_mask:
        out["mismatch_frac"] = float(np.mean(a != b))
        out["valid_frac_a"] = float(np.mean(a))
        out["valid_frac_b"] = float(np.mean(b))
    if is_1d_logits:
        ac = a.ravel() - a.ravel().mean()
        bc = b.ravel() - b.ravel().mean()
        da, db = float(np.linalg.norm(ac)), float(np.linalg.norm(bc))
        r = None if (da <= 1e-12 or db <= 1e-12) else float(np.dot(ac, bc) / (da * db))
        out["pearson_r"] = r
        out["pearson_r2"] = None if r is None else float(r * r)
        out["sign_flip_frac"] = float(np.mean((a.ravel() >= 0) != (b.ravel() >= 0)))
        out["linear_cka"] = out["pearson_r2"]
        return out
    if a.ndim >= 2:
        a2, b2 = a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
        n1, n2 = np.linalg.norm(a2, axis=1), np.linalg.norm(b2, axis=1)
        ok = (n1 > 1e-12) & (n2 > 1e-12)
        if np.any(ok):
            out["cosine_sample_mean"] = float(np.mean(np.sum(a2[ok] * b2[ok], axis=1) / (n1[ok] * n2[ok])))
        if cka_on_rows:
            out["linear_cka"] = _linear_cka(a2, b2)
    return out


def _align_trials(rows_v1: List[dict], ds_v2) -> Tuple[List[int], List[Dict[str, Any]]]:
    v2_map: Dict[Tuple[int, int, int, int], int] = {}
    v2_keys_all: List[Tuple[int, int, int, int]] = []
    for i in range(len(ds_v2)):
        s_int = int(str(ds_v2.subject_ids[i]).lstrip("S"))
        r_int = int(str(ds_v2.recording_ids[i]).split("R")[-1])
        onset = int(round(float(ds_v2.starts_sec[i]) * float(ds_v2.sfreq)))
        lab = int(ds_v2.labels[i])
        key = (s_int, r_int, onset, lab)
        assert key not in v2_map
        v2_map[key] = i
        v2_keys_all.append(key)
    v1_to_v2: List[int] = []
    matched = set()
    for r in rows_v1:
        key = (int(r["subject"]), int(r["run"]), int(r["native_start_sample"]), int(r["label"]))
        assert key in v2_map, f"missing V1 trial in V2: {key}"
        v1_to_v2.append(v2_map[key])
        matched.add(v2_map[key])
    unmatched: List[Dict[str, Any]] = []
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    for i, (s_int, r_int, onset, lab) in enumerate(v2_keys_all):
        if i not in matched:
            edf = _eegbci_run_path(raw_dir, s_int, r_int)
            rec_len = None
            if edf.is_file():
                import mne

                rec_len = int(mne.io.read_raw_edf(str(edf), preload=False, verbose=False).n_times)
            unmatched.append({
                "v2_index": i, "subject": f"S{s_int:03d}", "run": r_int,
                "native_start_sample": onset, "label": lab,
                "v2_end_sample_exclusive": onset + 640,
                "v1_inclusive_tmax_end_exclusive": onset + 641,
                "recording_len_samples": rec_len,
            })
    return v1_to_v2, unmatched


def _select_trace_subset(rows_v1: List[dict]) -> List[int]:
    picked: Dict[Tuple[int, int], int] = {}
    for i, r in enumerate(rows_v1):
        key = (int(r["subject"]), int(r["label"]))
        if key not in picked:
            picked[key] = i
    out = []
    for s in sorted({int(r["subject"]) for r in rows_v1}):
        out.extend([picked[(s, 0)], picked[(s, 1)]])
    assert len(out) == 42
    return out


def _read_v1_raw_epochs(rows_v1: List[dict], subset_indices: Optional[Sequence[int]] = None) -> Dict[int, np.ndarray]:
    import mne

    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    needed = list(range(len(rows_v1))) if subset_indices is None else list(subset_indices)
    by_sr: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i in needed:
        by_sr[(int(rows_v1[i]["subject"]), int(rows_v1[i]["run"]))].append(i)
    epochs_map: Dict[int, np.ndarray] = {}
    for (subj, run), idxs in sorted(by_sr.items()):
        raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
        events, event_id = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1}, verbose=False)
        epochs = mne.Epochs(raw, events, event_id=event_id, tmin=0.0, tmax=4.0, baseline=None, preload=True, verbose=False)
        data_uv = epochs.get_data() * 1e6
        ev_map = {(int(ev[0]), int(ev[-1])): k for k, ev in enumerate(epochs.events)}
        for i in idxs:
            k = ev_map[(int(rows_v1[i]["native_start_sample"]), int(rows_v1[i]["label"]))]
            epochs_map[i] = np.ascontiguousarray(data_uv[k], dtype=np.float32)
    return epochs_map


def _audit_qc_and_masks(ds_v2, v1_to_v2: List[int], ch_names: Sequence[str], allow_sparse: bool = True) -> Dict[str, Any]:
    sfreq = float(ds_v2.sfreq)
    cfg = PreprocessConfig(
        target_sfreq=256.0, bandpass=(0.5, 45.0), highpass_before_resample=0.5, notch_freqs=(50.0, 60.0),
        window_seconds=4.0, max_abs_uv=500.0, min_std_uv=0.1, max_constant_frac=0.20,
        min_valid_channel_frac=0.50 if not allow_sparse else 0.01,
        min_valid_channels=8 if not allow_sparse else 1,
        allow_sparse=allow_sparse, unit_scale=1.0,
    )
    n, c_count = len(v1_to_v2), len(ch_names)
    cause_counts = Counter()
    ch_drops = np.zeros(c_count, dtype=np.int64)
    ch_raw_const = np.zeros(c_count, dtype=np.int64)
    ch_max_500 = np.zeros(c_count, dtype=np.int64)
    subj_drops: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    vt_list: List[int] = []
    win_fail = fallback_cnt = 0
    raw_const_max_t: List[float] = []

    for i_v1, i_v2 in enumerate(v1_to_v2):
        sig = np.asarray(ds_v2.signals_uv[i_v2], dtype=np.float32)
        qc = preprocess_and_qc(sig, sfreq=sfreq, reference_type="average", config=cfg)
        ch_valid = qc.channel_window_valid[0]
        if not bool(qc.window_pass[0]):
            win_fail += 1
        if not bool(ch_valid.any()):
            fallback_cnt += 1

        raw = np.ascontiguousarray(sig, dtype=np.float64)
        nonfin = ~np.isfinite(raw)
        if nonfin.any():
            raw = np.where(nonfin, 0.0, raw)
        pre_ref = sos_bandpass_notch(resample_poly_signal(sos_highpass(raw, sfreq, 0.5, 4), sfreq, 256.0), 256.0, (0.5, 45.0), (50.0, 60.0), 4, 30.0)
        ch_std_g = pre_ref.std(axis=-1)
        proc = apply_reference(pre_ref, reference_type="average", channel_valid=(ch_std_g >= cfg.min_std_uv) & np.isfinite(ch_std_g))
        seg, pre_seg = proc[:, : cfg.window_samples], pre_ref[:, : cfg.window_samples]
        seg_fin = np.isfinite(seg).all(axis=-1) & (~nonfin.any(axis=-1) if nonfin.any() else True)
        c_raw_std = raw.std(axis=-1) < cfg.min_std_uv
        c_filt_std = np.minimum(seg.std(axis=-1), pre_seg.std(axis=-1)) < cfg.min_std_uv
        raw_const = (np.abs(np.diff(raw, axis=-1)) < 1e-6).mean(axis=-1)
        c_raw_const = raw_const > cfg.max_constant_frac
        c_filt_const = np.maximum((np.abs(np.diff(seg, axis=-1)) < 1e-6).mean(axis=-1), (np.abs(np.diff(pre_seg, axis=-1)) < 1e-6).mean(axis=-1)) > cfg.max_constant_frac
        c_pre_max = np.abs(pre_seg).max(axis=-1) > cfg.max_abs_uv
        c_post_max = np.abs(seg).max(axis=-1) > cfg.max_abs_uv
        assert np.array_equal(seg_fin & ~c_raw_std & ~c_filt_std & ~c_raw_const & ~c_filt_const & ~c_pre_max & ~c_post_max, ch_valid)

        raw_const_max_t.append(float(raw_const.max()))
        inv = np.flatnonzero(~ch_valid)
        s_id = str(ds_v2.subject_ids[i_v2])
        subj_drops[s_id][0] += int(inv.size)
        subj_drops[s_id][1] += c_count
        ch_drops[~ch_valid] += 1
        ch_raw_const[c_raw_const] += 1
        ch_max_500[c_pre_max | c_post_max] += 1
        vt_list.append(int(ch_valid.sum()) * 8)

        for c in inv.tolist():
            if not seg_fin[c]: cause_counts["nonfinite"] += 1
            if c_raw_std[c]: cause_counts["raw_std_lt_0.1"] += 1
            if c_filt_std[c]: cause_counts["filt_std_lt_0.1"] += 1
            if c_raw_const[c]: cause_counts["raw_const_gt_0.20"] += 1
            if c_filt_const[c]: cause_counts["filt_const_gt_0.20"] += 1
            if c_pre_max[c]: cause_counts["pre_ref_max_gt_500"] += 1
            if c_post_max[c]: cause_counts["post_car_max_gt_500"] += 1
            if c_raw_const[c] and not (c_pre_max[c] or c_post_max[c] or c_raw_std[c] or c_filt_std[c]): cause_counts["ONLY_raw_const_gt_0.20"] += 1
            if (c_pre_max[c] or c_post_max[c]) and not (c_raw_const[c] or c_raw_std[c] or c_filt_std[c]): cause_counts["ONLY_max_gt_500"] += 1
            if c_post_max[c] and not c_pre_max[c]: cause_counts["post_car_only_max_gt_500"] += 1
            if c_pre_max[c] and not c_post_max[c]: cause_counts["pre_ref_only_max_gt_500"] += 1

    vt = np.asarray(vt_list, dtype=np.int64)
    ch_rank = sorted([
        {"channel": ch_names[c], "drops": int(ch_drops[c]), "drop_rate": float(ch_drops[c] / n),
         "raw_const_drops": int(ch_raw_const[c]), "max_500_drops": int(ch_max_500[c])}
        for c in range(c_count)
    ], key=lambda d: (-d["drops"], d["channel"]))
    ml = {d["channel"].rstrip(".").upper(): d for d in ch_rank}
    return {
        "allow_sparse": allow_sparse, "n_trials": n, "n_total_trial_ch": n * c_count,
        "n_invalid_trial_ch": int(ch_drops.sum()), "invalid_frac": float(ch_drops.sum() / (n * c_count)),
        "n_trials_with_any_drop": int(np.sum(vt < 512)), "window_fail_trials": win_fail,
        "fallback_all_invalid_trials": fallback_cnt, "cause_counts": dict(sorted(cause_counts.items())),
        "top_15_channels": ch_rank[:15], "motor_channels": {ch: ml.get(ch.upper()) for ch in MOTOR_CHS},
        "per_subject_drops": {s: {"drops": d[0], "total": d[1], "drop_rate": float(d[0] / d[1])} for s, d in sorted(subj_drops.items())},
        "valid_tokens_per_trial_out_of_512": {"min": int(vt.min()), "p10": float(np.percentile(vt, 10)), "median": float(np.median(vt)), "mean": float(vt.mean()), "max": int(vt.max())},
        "raw_const_max_per_trial_p50_p95_max": [float(np.percentile(raw_const_max_t, 50)), float(np.percentile(raw_const_max_t, 95)), float(np.max(raw_const_max_t))],
    }


def _extract_features(
    model: EEGNeoBERT, patches: np.ndarray, coords: np.ndarray, valid: np.ndarray,
    ch_names: Sequence[str], *, mode: str, device: torch.device, batch_size: int = 8,
    capture_trace: bool = False,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    n = patches.shape[0]
    h = int(model.config.hidden_size)
    out = {
        "valid_mean_mid": np.empty((n, h), dtype=np.float32),
        "valid_mean_last": np.empty((n, h), dtype=np.float32),
        "lateralized_mid": np.empty((n, 4 * h), dtype=np.float32),
        "lateralized_last": np.empty((n, 4 * h), dtype=np.float32),
    }
    tmap: Dict[str, List[np.ndarray]] = {k: [] for k in ("stem_output", "block_0", "block_5", "block_11", "final_norm")}
    cap: Dict[str, torch.Tensor] = {}
    hh = model.stem.register_forward_hook(lambda _m, _i, o: cap.__setitem__("stem_output", o.detach())) if capture_trace else None
    try:
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                bp = torch.from_numpy(patches[start:end]).to(device)
                bc = torch.from_numpy(coords[start:end]).to(device)
                bv = torch.from_numpy(valid[start:end]).to(device)
                if mode == "v1":
                    states = model(bp, coords=bc, valid=bv, mask=None)
                    vm_m, lat_m = _pool_representation(states[5].float(), bv, bc)
                    vm_l, lat_l = _pool_representation(states[12].float(), bv, bc)
                    out["valid_mean_mid"][start:end], out["lateralized_mid"][start:end] = vm_m, lat_m
                    out["valid_mean_last"][start:end], out["lateralized_last"][start:end] = vm_l, lat_l
                elif mode == "v2":
                    bs, times, chans, pl = bp.shape
                    states = model(
                        bp.reshape(bs, times * chans, pl),
                        coords=bc.reshape(bs, times * chans, 4),
                        mask=None,
                        valid=bv.reshape(bs, times * chans),
                        grid=(times, chans),
                    )
                    out["valid_mean_mid"][start:end] = _pool_state(states[5], bv, times, chans, "valid_mean", ch_names).float().cpu().numpy()
                    out["valid_mean_last"][start:end] = _pool_state(states[12], bv, times, chans, "valid_mean", ch_names).float().cpu().numpy()
                    out["lateralized_mid"][start:end] = _pool_state(states[5], bv, times, chans, "lateralized", ch_names).float().cpu().numpy()
                    out["lateralized_last"][start:end] = _pool_state(states[12], bv, times, chans, "lateralized", ch_names).float().cpu().numpy()
                else:
                    raise ValueError(mode)
                if capture_trace:
                    tmap["stem_output"].append(cap["stem_output"].float().cpu().numpy())
                    tmap["block_0"].append(states[0].float().cpu().numpy())
                    tmap["block_5"].append(states[5].float().cpu().numpy())
                    tmap["block_11"].append(states[11].float().cpu().numpy())
                    tmap["final_norm"].append(states[12].float().cpu().numpy())
                del states
    finally:
        if hh is not None:
            hh.remove()
    trace_out = {k: np.concatenate(v, axis=0) for k, v in tmap.items()} if capture_trace else None
    return out, trace_out


def _c5_montage_abcd_4trials(model: EEGNeoBERT, patches4: np.ndarray, coords4: np.ndarray, valid4: np.ndarray, ch_names: Sequence[str]) -> Dict[str, Any]:
    clean_names = [n.rstrip(".").upper() for n in ch_names]
    keep = [clean_names.index(ch) for ch in STD_19 if ch in clean_names]
    assert len(keep) == 19, f"matched {len(keep)}/19 standard channels"
    drop = sorted(set(range(len(ch_names))) - set(keep))
    p = torch.from_numpy(patches4)
    c = torch.from_numpy(coords4)
    v = torch.from_numpy(valid4)
    bsz, times, chans, pl = p.shape

    with torch.inference_mode():
        z_ref = model(p, c, mask=None, valid=v, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)
        vf_ref = v.float().unsqueeze(-1)
        pool_ref = (z_ref * vf_ref).sum(dim=(1, 2)) / vf_ref.sum(dim=(1, 2)).clamp_min(1.0)

        # Condition A: physically dropped
        p_a, c_a, v_a = p[:, :, keep].contiguous(), c[:, :, keep].contiguous(), v[:, :, keep].contiguous()
        z_a = model(p_a, c_a, mask=None, valid=v_a, grid=(times, len(keep)))[-1].float().reshape(bsz, times, len(keep), -1)
        vf_a = v_a.float().unsqueeze(-1)
        pool_a = (z_a * vf_a).sum(dim=(1, 2)) / vf_a.sum(dim=(1, 2)).clamp_min(1.0)

        # Condition B: zero dropped, valid=True
        p_b = p.clone(); p_b[:, :, drop] = 0.0
        z_b = model(p_b, c, mask=None, valid=v, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)
        pool_b = (z_b * vf_ref).sum(dim=(1, 2)) / vf_ref.sum(dim=(1, 2)).clamp_min(1.0)

        # Condition C: zero dropped, valid=False
        v_pad = v.clone(); v_pad[:, :, drop] = False
        z_c = model(p_b, c, mask=None, valid=v_pad, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)
        vf_p = v_pad.float().unsqueeze(-1)
        pool_c = (z_c * vf_p).sum(dim=(1, 2)) / vf_p.sum(dim=(1, 2)).clamp_min(1.0)

        # Condition D: random noise dropped, valid=False
        gen = torch.Generator(device="cpu").manual_seed(2026)
        p_d = p.clone(); p_d[:, :, drop] = torch.randn((bsz, times, len(drop), pl), generator=gen) * 5.0
        c_d = c.clone(); c_d[:, :, drop, :3] = torch.randn((bsz, times, len(drop), 3), generator=gen) * 0.5
        z_d = model(p_d, c_d, mask=None, valid=v_pad, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)
        pool_d = (z_d * vf_p).sum(dim=(1, 2)) / vf_p.sum(dim=(1, 2)).clamp_min(1.0)

    cv = v[:, :, keep]
    def _stat(zp, pp, compare_a: bool):
        d = {"pooled_emb_cos_vs_full64": float(F.cosine_similarity(pp, pool_ref, dim=-1).mean().item())}
        if compare_a:
            d["max_abs_vs_drop_common"] = float((zp[:, :, keep] - z_a)[cv].abs().max().item())
            d["max_abs_vs_drop_pooled"] = float((pp - pool_a).abs().max().item())
        return d

    return {
        "n_trials": bsz,
        "n_kept_channels": len(keep),
        "A_drop_channels": _stat(z_a, pool_a, False),
        "B_zero_channels": _stat(z_b, pool_b, False),
        "C_pad_zero_invalid": _stat(z_c, pool_c, True),
        "D_pad_noise_invalid": _stat(z_d, pool_d, True),
    }


def _norm_robust_v1(sig_t: torch.Tensor, clamp: float = 10.0) -> torch.Tensor:
    med = sig_t.median(dim=-1, keepdim=True).values
    q1 = torch.quantile(sig_t, 0.25, dim=-1, keepdim=True)
    q3 = torch.quantile(sig_t, 0.75, dim=-1, keepdim=True)
    return ((sig_t - med) / (q3 - q1).clamp_min(1e-6)).clamp(-clamp, clamp)


def _to_patches(arr_ct: np.ndarray, epoch_samples: int = 1024, patch_len: int = 128) -> np.ndarray:
    t = torch.as_tensor(arr_ct, dtype=torch.float32)
    t = F.pad(t, (0, epoch_samples - t.shape[-1])) if t.shape[-1] < epoch_samples else t[:, :epoch_samples]
    return t.unfold(-1, patch_len, patch_len).transpose(0, 1).contiguous().numpy()


def _build_preproc_variants(rows_v1: List[dict], ds_v2, v1_to_v2: List[int], ch_names: Sequence[str]) -> Dict[str, np.ndarray]:
    raw_641 = _read_v1_raw_epochs(rows_v1, subset_indices=None)
    sfreq = float(ds_v2.sfreq)
    n = len(v1_to_v2)
    variants = {k: np.empty((n, 8, 64, 128), dtype=np.float32) for k in (
        "prep_a_len640", "prep_b_sos_poly_allvalid", "prep_c_fft_poly", "prep_d_v2_noclip_allcar", "prep_e_v1_no_car",
    )}
    xyz_dummy = coords_from_names(ch_names, strict=False, normalize=False)[:, :3]
    for i_v1, i_v2 in enumerate(v1_to_v2):
        sig641, sig640 = raw_641[i_v1], np.asarray(ds_v2.signals_uv[i_v2], dtype=np.float32)
        ra = preprocess_record(EEGRecord(signal=torch.from_numpy(sig640), channel_names=list(ch_names), sfreq=sfreq, coords=xyz_dummy),
                               target_sfreq=256.0, bandpass=(0.5, 45.0), notch=(50.0, 60.0), reference="average", normalization="robust", clamp=10.0)
        variants["prep_a_len640"][i_v1] = _to_patches(ra.signal.numpy())

        bp = sos_bandpass_notch(resample_poly_signal(sos_highpass(sig640, sfreq, 0.5, 4), sfreq, 256.0), 256.0, (0.5, 45.0), (50.0, 60.0), 4, 30.0)
        car = bp - bp.mean(axis=0, keepdims=True)
        variants["prep_b_sos_poly_allvalid"][i_v1] = _to_patches(_norm_robust_v1(torch.from_numpy(car), 10.0).numpy())

        ft = fft_filter(torch.from_numpy(sig640), sfreq, low=0.5, high=45.0, notch=(50.0, 60.0))
        rs_c = resample_poly_signal((ft - ft.mean(dim=0, keepdim=True)).numpy(), sfreq, 256.0)
        variants["prep_c_fft_poly"][i_v1] = _to_patches(_norm_robust_v1(torch.from_numpy(rs_c), 10.0).numpy())

        med = np.median(car[:, :1024], axis=-1, keepdims=True)
        q25 = np.percentile(car[:, :1024], 25.0, axis=-1, keepdims=True)
        q75 = np.percentile(car[:, :1024], 75.0, axis=-1, keepdims=True)
        variants["prep_d_v2_noclip_allcar"][i_v1] = _to_patches(np.clip((car[:, :1024] - med) / np.maximum(q75 - q25, 1e-3), -10.0, 10.0).astype(np.float32))

        re = preprocess_record(EEGRecord(signal=torch.from_numpy(sig641), channel_names=list(ch_names), sfreq=sfreq, coords=xyz_dummy),
                               target_sfreq=256.0, bandpass=(0.5, 45.0), notch=(50.0, 60.0), reference="none", normalization="robust", clamp=10.0)
        variants["prep_e_v1_no_car"][i_v1] = _to_patches(re.signal.numpy())
    del raw_641
    gc.collect()
    return variants


def _prepare_v2_arrays(adapter: NeoBrainBERTNeuroAtlasBackbone, ds_v2, indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(indices)
    ps = np.empty((n, 8, 64, 128), dtype=np.float32)
    cs = np.empty((n, 8, 64, 4), dtype=np.float32)
    vs = np.empty((n, 8, 64), dtype=bool)
    for out_i, src_i in enumerate(indices):
        p, c, v, _ = adapter._prepare_single(ds_v2.signals_uv[src_i], ds_v2.channel_names, ds_v2.sfreq, reference_type=ds_v2.reference_type)
        ps[out_i], cs[out_i], vs[out_i] = p.numpy(), c.numpy(), v.numpy()
    return ps, cs, vs


def _run_cpu_align(out_json: Path, out_md: Path) -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(4)

    c5_v1_sha, c5_arch_sha = _sha256(C5_V1_PATH), _sha256(C5_ARCHIVE_PATH)
    assert c5_v1_sha == c5_arch_sha == EXPECTED_C5_SHA
    cfg, cfg_diffs = _load_configs()
    model = _load_c5_model(cfg, torch.device("cpu"), disable_sparse=False)
    v2_taps = _resolve_tap_indices(cfg.num_hidden_layers, ("mid", "last"))

    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    ds_v2 = load_eegmmidb(subset="legacy_21_dev", task="mi", download=False)
    v1_to_v2, unmatched_v2 = _align_trials(rows_v1, ds_v2)
    print(f"[cpu-align] matched {len(v1_to_v2)}/940 trials; unmatched V2={len(unmatched_v2)}", flush=True)

    raw0 = _read_and_standardize_raw(str(_eegbci_run_path(PROTO_DIR / "data" / "eegmmidb_raw", 1, 4)))
    ch_names_v1, ch_names_v2 = list(raw0.ch_names), list(ds_v2.channel_names)
    assert ch_names_v1 == ch_names_v2
    xyz_v1_raw_check = _extract_coords_from_raw(raw0)

    v1_patches = np.load(PROTO_DIR / "data" / "p0_1" / "patches.npy").astype(np.float32)
    v1_coords = np.load(PROTO_DIR / "data" / "p0_1" / "coords.npy").astype(np.float32)
    v1_valid = np.ones((len(rows_v1), 8, 64), dtype=bool)
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        model, device=torch.device("cpu"), layers=("mid", "last"), pooling="valid_mean",
        reference_type=ds_v2.reference_type, confound_filter="none", window_mode="native",
        append_log_rms=False, allow_sparse=True, batch_size=8,
    )
    v2_patches, v2_coords, v2_valid = _prepare_v2_arrays(adapter, ds_v2, v1_to_v2)

    c1, c2 = v1_coords[0, 0, :, :3], v2_coords[0, 0, :, :3]
    diff_c = c2 - c1
    euclid = np.linalg.norm(diff_c, axis=1)
    pair_diff = np.linalg.norm((c1[:, None, :] - c1[None, :, :]) - (c2[:, None, :] - c2[None, :, :]), axis=-1)
    coords_audit = {
        "mean_shift_xyz_m": [float(x) for x in diff_c.mean(axis=0)],
        "max_abs_m": float(np.max(np.abs(diff_c))),
        "mean_euclid_shift_m": float(euclid.mean()),
        "max_euclid_shift_m": float(euclid.max()),
        "mean_radius_v1_m": float(np.linalg.norm(c1, axis=1).mean()),
        "mean_radius_v2_m": float(np.linalg.norm(c2, axis=1).mean()),
        "pairwise_vec_diff_rms_m": float(np.sqrt(np.mean(pair_diff ** 2))),
        "pairwise_vec_diff_max_m": float(pair_diff.max()),
        "time_axis_max_abs": float(np.max(np.abs(v1_coords[..., 3] - v2_coords[..., 3]))),
        "raw0_xyz_vs_frozen_max_abs": float(np.max(np.abs(xyz_v1_raw_check - c1))),
        "sample_c1_ch0": [float(x) for x in c1[0]],
        "sample_c2_ch0": [float(x) for x in c2[0]],
    }
    patch_boundary = {
        "earlier_t0_6": _compare_arrays(v1_patches[:, :7], v2_patches[:, :7], cka_on_rows=False),
        "last_t7": _compare_arrays(v1_patches[:, 7:8], v2_patches[:, 7:8], cka_on_rows=False),
    }

    qc_true = _audit_qc_and_masks(ds_v2, v1_to_v2, ch_names_v2, allow_sparse=True)
    qc_false = _audit_qc_and_masks(ds_v2, v1_to_v2, ch_names_v2, allow_sparse=False)
    print(f"[cpu-align] V2 invalid: {qc_true['n_invalid_trial_ch']}/{qc_true['n_total_trial_ch']} ({qc_true['invalid_frac']*100:.2f}%), causes={qc_true['cause_counts']}", flush=True)

    with torch.inference_mode():
        st1 = model(torch.from_numpy(v1_patches[:1]), coords=torch.from_numpy(v1_coords[:1]), valid=torch.from_numpy(v1_valid[:1]), mask=None)
        final_norm_ok = bool(torch.equal(st1[12], model.norm(st1[11])))
        states_len = len(st1)
        del st1

    trace_idx = _select_trace_subset(rows_v1)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
    subjs_42 = [subjs_940[i] for i in trace_idx]
    raw_v1_42 = _read_v1_raw_epochs(rows_v1, subset_indices=trace_idx)
    raw_a = np.stack([raw_v1_42[i][:, :640] for i in trace_idx], axis=0)
    raw_b = np.stack([np.asarray(ds_v2.signals_uv[v1_to_v2[i]], dtype=np.float32) for i in trace_idx], axis=0)
    raw_info = _compare_arrays(raw_a, raw_b, subjs=subjs_42)
    raw_info["v1_epoch_len_samples"] = int(next(iter(raw_v1_42.values())).shape[-1])
    raw_info["v2_epoch_len_samples"] = int(raw_b.shape[-1])
    del raw_v1_42, raw_a, raw_b

    # Real-weight 29M C5 Montage Conditions A/B/C/D on 4 trials (64->19ch)
    c5_abcd = _c5_montage_abcd_4trials(model, v1_patches[trace_idx[:4]], v1_coords[trace_idx[:4]], v1_valid[trace_idx[:4]], ch_names_v2)
    print(f"[cpu-align] 29M C5 64->19ch A/B/C/D: A_cos={c5_abcd['A_drop_channels']['pooled_emb_cos_vs_full64']:.4f}, "
          f"B_cos={c5_abcd['B_zero_channels']['pooled_emb_cos_vs_full64']:.4f}, "
          f"C_max_vs_A={c5_abcd['C_pad_zero_invalid']['max_abs_vs_drop_common']:.2e}, "
          f"D_max_vs_A={c5_abcd['D_pad_noise_invalid']['max_abs_vs_drop_common']:.2e}", flush=True)

    # CPU FP32 42-trial 11-breakpoint forward traces
    specs42 = [
        ("v1in_v1ep", v1_patches[trace_idx], v1_coords[trace_idx], v1_valid[trace_idx], "v1"),
        ("v1in_v2ep", v1_patches[trace_idx], v1_coords[trace_idx], v1_valid[trace_idx], "v2"),
        ("v2in_v2ep", v2_patches[trace_idx], v2_coords[trace_idx], v2_valid[trace_idx], "v2"),
        ("swap_patches_only", v2_patches[trace_idx], v1_coords[trace_idx], v1_valid[trace_idx], "v2"),
        ("swap_coords_only", v1_patches[trace_idx], v2_coords[trace_idx], v1_valid[trace_idx], "v2"),
        ("swap_valid_only", v1_patches[trace_idx], v1_coords[trace_idx], v2_valid[trace_idx], "v2"),
    ]
    traces42: Dict[str, Dict[str, np.ndarray]] = {}
    feats42: Dict[str, Dict[str, np.ndarray]] = {}
    ref_npz: Dict[str, np.ndarray] = {}
    for cname, pp, cc, vv, mode in specs42:
        tc = time.perf_counter()
        f42, tr42 = _extract_features(model, pp, cc, vv, ch_names_v2, mode=mode, device=torch.device("cpu"), batch_size=7, capture_trace=True)
        assert tr42 is not None
        feats42[cname] = f42
        traces42[cname] = tr42
        ref_npz[f"{cname}__vm_mid_42"] = f42["valid_mean_mid"]
        ref_npz[f"{cname}__vm_last_42"] = f42["valid_mean_last"]
        if cname in ("v1in_v2ep", "v2in_v2ep"):
            for bk in ("stem_output", "block_0", "block_5", "block_11", "final_norm"):
                ref_npz[f"{cname}__{bk}_8"] = tr42[bk][:8]
            ref_npz[f"{cname}__vm_mid_8"] = f42["valid_mean_mid"][:8]
            ref_npz[f"{cname}__vm_last_8"] = f42["valid_mean_last"][:8]
        print(f"[cpu-align] traced42 {cname:20s} ({time.perf_counter()-tc:.1f}s)", flush=True)

    # Assert exact CPU FP32 equivalence between V1 and V2 encoder/pooling paths
    ep_max_abs = max(
        float(np.max(np.abs(traces42["v1in_v1ep"][bk] - traces42["v1in_v2ep"][bk])))
        for bk in ("stem_output", "block_0", "block_5", "block_11", "final_norm")
    )
    ep_pool_max = max(
        float(np.max(np.abs(feats42["v1in_v1ep"][k] - feats42["v1in_v2ep"][k])))
        for k in ("valid_mean_mid", "valid_mean_last")
    )
    print(f"[cpu-align] v1in_v1ep vs v1in_v2ep max_abs: trunk={ep_max_abs:.3e}, vm_pool={ep_pool_max:.3e}", flush=True)
    assert max(ep_max_abs, ep_pool_max) < 1e-4, f"V1 vs V2 enc/pool mismatch on CPU FP32: {ep_max_abs}, {ep_pool_max}"

    def _build_trace_dict(name: str, rinfo: Dict[str, Any], pa, pb, ca, cb, va, vb, a_key: str, b_key: str) -> Dict[str, Any]:
        return {
            "name": name,
            "1_raw_epoch": rinfo,
            "2_normalized_epoch_42": _compare_arrays(pa[trace_idx], pb[trace_idx], subjs=subjs_42),
            "2_normalized_epoch_940": _compare_arrays(pa, pb, subjs=subjs_940),
            "3_channel_xyz_64x3": _compare_arrays(ca[0, 0, :, :3], cb[0, 0, :, :3], cka_on_rows=True),
            "3_coords_full_42": _compare_arrays(ca[trace_idx], cb[trace_idx], cka_on_rows=False),
            "4_patch_valid_mask_42": _compare_arrays(va[trace_idx].astype(np.float32), vb[trace_idx].astype(np.float32), is_mask=True, cka_on_rows=False),
            "4_patch_valid_mask_940": _compare_arrays(va.astype(np.float32), vb.astype(np.float32), is_mask=True, cka_on_rows=False),
            "5_stem_output": _compare_arrays(traces42[a_key]["stem_output"], traces42[b_key]["stem_output"], subjs=subjs_42),
            "6_block_0": _compare_arrays(traces42[a_key]["block_0"], traces42[b_key]["block_0"], subjs=subjs_42),
            "7_block_5": _compare_arrays(traces42[a_key]["block_5"], traces42[b_key]["block_5"], subjs=subjs_42),
            "8_block_11": _compare_arrays(traces42[a_key]["block_11"], traces42[b_key]["block_11"], subjs=subjs_42),
            "9_final_norm": _compare_arrays(traces42[a_key]["final_norm"], traces42[b_key]["final_norm"], subjs=subjs_42),
            "10_valid_mean_mid_42": _compare_arrays(feats42[a_key]["valid_mean_mid"], feats42[b_key]["valid_mean_mid"], subjs=subjs_42),
            "10_valid_mean_last_42": _compare_arrays(feats42[a_key]["valid_mean_last"], feats42[b_key]["valid_mean_last"], subjs=subjs_42),
        }

    raw_zero = {"max_abs": 0.0, "relative_l2": 0.0, "cosine_global": 1.0, "cosine_sample_mean": 1.0, "linear_cka": 1.0}
    traces = {
        "enc_pool_equivalence_v1in_v1ep_vs_v2ep": _build_trace_dict(
            "enc_pool_equivalence", raw_zero, v1_patches, v1_patches, v1_coords, v1_coords, v1_valid, v1_valid, "v1in_v1ep", "v1in_v2ep"
        ),
        "end_to_end_v1_vs_v2": _build_trace_dict(
            "end_to_end_v1_vs_v2", raw_info, v1_patches, v2_patches, v1_coords, v2_coords, v1_valid, v2_valid, "v1in_v1ep", "v2in_v2ep"
        ),
    }
    sfp = {
        fname: {
            bk: _compare_arrays(traces42["v1in_v1ep"][bk], traces42[fname][bk], subjs=subjs_42)
            for bk in ("stem_output", "block_0", "block_5", "block_11", "final_norm")
        }
        for fname in ("swap_patches_only", "swap_coords_only", "swap_valid_only")
    }

    np.savez(CPU_REF_PATH, **ref_npz)
    payload = _sanitize_json({
        "schema": "neobrainbert-stage3-v1-v2-audit/2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_align_elapsed_sec": round(time.perf_counter() - t0, 2),
        "p0_audit": {
            "c5_v1_sha256": c5_v1_sha, "c5_archive_sha256": c5_arch_sha,
            "c5_sha_exact_match": True, "model_config_diffs": cfg_diffs,
            "trial_match_count": len(v1_to_v2), "unmatched_v2_trials": unmatched_v2,
            "channel_order_exact_match": True, "n_channels": len(ch_names_v2),
            "v1_taps": {"mid": 5, "last": 12}, "v2_taps": {"mid": v2_taps[0], "last": v2_taps[1]},
            "states_len": states_len, "final_norm_matches_state12": final_norm_ok,
            "cpu_fp32_enc_pool_max_abs_trunk": ep_max_abs, "cpu_fp32_enc_pool_max_abs_vm_pool": ep_pool_max,
            "cache_key_audit": "No disk feature cache exists in alignment_v2; scripts/run_alignment_v2_29m.py calls in-memory _precompute_windows per (dataset, confound_filter) scope.",
            "coords_audit": coords_audit, "patch_boundary": patch_boundary,
            "qc_audit_allow_sparse_true": qc_true,
            "qc_allow_sparse_diff_summary": {
                "n_invalid_true": qc_true["n_invalid_trial_ch"], "n_invalid_false": qc_false["n_invalid_trial_ch"],
                "window_fail_true": qc_true["window_fail_trials"], "window_fail_false": qc_false["window_fail_trials"],
            },
        },
        "c5_montage_abcd_4trials": c5_abcd,
        "traces": traces,
        "single_factor_propagation": sfp,
        "cells": {},
        "conditional_preproc_subablation": {},
    })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[cpu-align] saved {out_json} and {CPU_REF_PATH} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


def _run_mps_crossover(out_json: Path, out_md: Path) -> int:
    t0 = time.perf_counter()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS not available")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    ref = np.load(CPU_REF_PATH)
    cfg, _ = _load_configs()
    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    folds_raw = json.loads((PROTO_DIR / "splits" / "p0_1_folds.json").read_text(encoding="utf-8"))
    ds_v2 = load_eegmmidb(subset="legacy_21_dev", task="mi", download=False)
    v1_to_v2, _ = _align_trials(rows_v1, ds_v2)
    trace_idx = _select_trace_subset(rows_v1)
    ch_names_v2 = list(ds_v2.channel_names)
    y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]

    v1_patches = np.load(PROTO_DIR / "data" / "p0_1" / "patches.npy").astype(np.float32)
    v1_coords = np.load(PROTO_DIR / "data" / "p0_1" / "coords.npy").astype(np.float32)
    v1_valid = np.ones((len(rows_v1), 8, 64), dtype=bool)

    dev = torch.device("mps")
    model_dense = _load_c5_model(cfg, dev, disable_sparse=True)
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        model_dense, device=dev, layers=("mid", "last"), pooling="valid_mean",
        reference_type=ds_v2.reference_type, confound_filter="none", allow_sparse=True, batch_size=8,
    )
    v2_patches, v2_coords, v2_valid = _prepare_v2_arrays(adapter, ds_v2, v1_to_v2)

    # Parity gate FIRST (8-trial subset, dense & sparse vs CPU FP32)
    mps_parity: Dict[str, Any] = {}
    for label, dis_sp, p8, c8, v8, ref_prefix in (
        ("mps_dense_v2in_vs_cpu_fp32", True, v2_patches[trace_idx[:8]], v2_coords[trace_idx[:8]], v2_valid[trace_idx[:8]], "v2in_v2ep"),
        ("mps_dense_v1in_vs_cpu_fp32", True, v1_patches[trace_idx[:8]], v1_coords[trace_idx[:8]], v1_valid[trace_idx[:8]], "v1in_v2ep"),
        ("mps_sparse_v2in_vs_cpu_fp32", False, v2_patches[trace_idx[:8]], v2_coords[trace_idx[:8]], v2_valid[trace_idx[:8]], "v2in_v2ep"),
    ):
        mod = model_dense if dis_sp else _load_c5_model(cfg, dev, disable_sparse=False)
        f8, tr8 = _extract_features(mod, p8, c8, v8, ch_names_v2, mode="v2", device=dev, batch_size=8, capture_trace=True)
        assert tr8 is not None
        merged = dict(tr8)
        merged["valid_mean_mid"] = f8["valid_mean_mid"]
        merged["valid_mean_last"] = f8["valid_mean_last"]
        d_out = {}
        worst = 0.0
        for bk, arr in merged.items():
            st = _compare_arrays(ref[f"{ref_prefix}__{bk}_8" if bk in tr8 else f"{ref_prefix}__vm_{bk.split('_')[-1]}_8"], arr, cka_on_rows=False)
            d_out[bk] = {"max_abs": st["max_abs"], "relative_l2": st["relative_l2"], "cosine_global": st["cosine_global"]}
            worst = max(worst, st["max_abs"])
        mps_parity[label] = d_out
        print(f"[mps-gate] {label}: worst_max_abs={worst:.3e}", flush=True)
        if not dis_sp:
            del mod
            torch.mps.empty_cache()
        assert worst < 2e-3, f"MPS parity gate failed for {label}: worst_max_abs={worst:.3e} >= 2e-3"

    # Full 940-trial 2x2 crossover + single-factor swaps on parity-verified MPS dense
    sp_v2_val15 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
    sp_p0_s42 = [(np.asarray(f["train_row_indices"], dtype=np.int64), np.asarray(f["test_row_indices"], dtype=np.int64))
                 for f in folds_raw["folds_by_readout_seed"]["42"]["folds"]]

    cell_specs = [
        ("v1in_v1ep", v1_patches, v1_coords, v1_valid, "v1"),
        ("v1in_v2ep", v1_patches, v1_coords, v1_valid, "v2"),
        ("v2in_v1ep", v2_patches, v2_coords, v2_valid, "v1"),
        ("v2in_v2ep", v2_patches, v2_coords, v2_valid, "v2"),
        ("swap_patches_only", v2_patches, v1_coords, v1_valid, "v2"),
        ("swap_coords_only", v1_patches, v2_coords, v1_valid, "v2"),
        ("swap_valid_only", v1_patches, v1_coords, v2_valid, "v2"),
        ("v2_all_valid", v2_patches, v2_coords, v1_valid, "v2"),
    ]
    cells_out: Dict[str, Any] = {}
    saved_feats: Dict[str, Dict[str, np.ndarray]] = {}
    saved_logits: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    frozen_parity: Dict[str, Any] = {}

    for cname, pp, cc, vv, mode in cell_specs:
        tc = time.perf_counter()
        feats, _ = _extract_features(model_dense, pp, cc, vv, ch_names_v2, mode=mode, device=dev, batch_size=8, capture_trace=False)
        if cname in TRACED_CELLS:
            dm = float(np.max(np.abs(feats["valid_mean_mid"][trace_idx] - ref[f"{cname}__vm_mid_42"])))
            dl = float(np.max(np.abs(feats["valid_mean_last"][trace_idx] - ref[f"{cname}__vm_last_42"])))
            assert max(dm, dl) < 1e-3, f"MPS 42-trial mismatch vs CPU FP32 for {cname}: {dm:.3e}, {dl:.3e}"
        if cname == "v1in_v1ep":
            for k in READOUT_KEYS:
                fr = np.load(PROTO_DIR / "features" / f"C5_{k}.npy")
                d = np.abs(feats[k] - fr)
                frozen_parity[k] = {
                    "max_abs": float(d.max()),
                    "relative_l2": float(np.linalg.norm(d.ravel()) / (np.linalg.norm(fr.ravel()) + 1e-12)),
                    "cosine_global": float(np.dot(feats[k].ravel(), fr.ravel()) / (np.linalg.norm(feats[k].ravel()) * np.linalg.norm(fr.ravel()))),
                }
        metrics, logits = _eval_all_protos(feats, y_940, subjs_940, sp_v2_val15, sp_p0_s42)
        cells_out[cname] = {"metrics": metrics}
        if cname in TRACED_CELLS:
            saved_feats[cname] = {k: feats[k] for k in ("valid_mean_mid", "valid_mean_last")}
            saved_logits[cname] = logits
        print(
            f"[cell] {cname:20s} ({time.perf_counter()-tc:4.1f}s) | "
            f"vm_mid A={metrics['valid_mean_mid']['proto_a_align_v2_innercv']*100:5.2f} "
            f"vm_last A={metrics['valid_mean_last']['proto_a_align_v2_innercv']*100:5.2f} "
            f"B={metrics['valid_mean_last']['proto_b_align_v2_c1']*100:5.2f} "
            f"C={metrics['valid_mean_last']['proto_c_p0_1_c1']*100:5.2f} "
            f"lat_mid A={metrics['lateralized_mid']['proto_a_align_v2_innercv']*100:5.2f}",
            flush=True,
        )
        del feats
        gc.collect()

    # Row bridge 940 -> 942
    v2_p942, v2_c942, v2_v942 = _prepare_v2_arrays(adapter, ds_v2, list(range(len(ds_v2))))
    f942, _ = _extract_features(model_dense, v2_p942, v2_c942, v2_v942, ch_names_v2, mode="v2", device=dev, batch_size=8, capture_trace=False)
    sp_942 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(ds_v2.subject_ids, n_folds=5, seed=42, val_frac=0.15)]
    row_bridge_942 = {k: _eval_proto_inner_cv(f942[k], ds_v2.labels, ds_v2.subject_ids, sp_942, seed=42)[0] for k in READOUT_KEYS}
    print(f"[bridge942] { {k: round(v*100, 2) for k, v in row_bridge_942.items()} }", flush=True)
    del v2_p942, v2_c942, v2_v942, f942

    # Conditional preprocessing sub-ablation
    d_pa = abs(cells_out["swap_patches_only"]["metrics"]["valid_mean_last"]["proto_a_align_v2_innercv"] - cells_out["v1in_v2ep"]["metrics"]["valid_mean_last"]["proto_a_align_v2_innercv"]) * 100.0
    d_pb = abs(cells_out["swap_patches_only"]["metrics"]["valid_mean_last"]["proto_b_align_v2_c1"] - cells_out["v1in_v2ep"]["metrics"]["valid_mean_last"]["proto_b_align_v2_c1"]) * 100.0
    d_pc = abs(cells_out["swap_patches_only"]["metrics"]["valid_mean_last"]["proto_c_p0_1_c1"] - cells_out["v1in_v2ep"]["metrics"]["valid_mean_last"]["proto_c_p0_1_c1"]) * 100.0
    cond_preproc: Dict[str, Any] = {}
    if max(d_pa, d_pb, d_pc) >= 1.5:
        print(f"[preproc-sub] triggered (d_A={d_pa:.2f}, d_B={d_pb:.2f}, d_C={d_pc:.2f} pp)", flush=True)
        variants = _build_preproc_variants(rows_v1, ds_v2, v1_to_v2, ch_names_v2)
        for vname, vp in variants.items():
            fv, _ = _extract_features(model_dense, vp, v1_coords, v1_valid, ch_names_v2, mode="v2", device=dev, batch_size=8, capture_trace=False)
            mv, _ = _eval_all_protos(fv, y_940, subjs_940, sp_v2_val15, sp_p0_s42)
            cond_preproc[vname] = {"metrics": mv}
            print(f"[preproc-sub] {vname:26s} | vm_last A={mv['valid_mean_last']['proto_a_align_v2_innercv']*100:5.2f} "
                  f"B={mv['valid_mean_last']['proto_b_align_v2_c1']*100:5.2f} C={mv['valid_mean_last']['proto_c_p0_1_c1']*100:5.2f} "
                  f"vm_mid A={mv['valid_mean_mid']['proto_a_align_v2_innercv']*100:5.2f}", flush=True)
            del fv
        del variants

    # Update breakpoints 10 (full 940) and 11 (OOF logits) in traces and single_factor_propagation
    for tkey, a_k, b_k in (
        ("enc_pool_equivalence_v1in_v1ep_vs_v2ep", "v1in_v1ep", "v1in_v2ep"),
        ("end_to_end_v1_vs_v2", "v1in_v1ep", "v2in_v2ep"),
    ):
        payload["traces"][tkey]["10_valid_mean_mid_940"] = _compare_arrays(saved_feats[a_k]["valid_mean_mid"], saved_feats[b_k]["valid_mean_mid"], subjs=subjs_940)
        payload["traces"][tkey]["10_valid_mean_last_940"] = _compare_arrays(saved_feats[a_k]["valid_mean_last"], saved_feats[b_k]["valid_mean_last"], subjs=subjs_940)
        payload["traces"][tkey]["11_logits_proto_b_mid"] = _compare_arrays(saved_logits[a_k]["proto_b"]["valid_mean_mid"], saved_logits[b_k]["proto_b"]["valid_mean_mid"], is_1d_logits=True)
        payload["traces"][tkey]["11_logits_proto_b_last"] = _compare_arrays(saved_logits[a_k]["proto_b"]["valid_mean_last"], saved_logits[b_k]["proto_b"]["valid_mean_last"], is_1d_logits=True)
        payload["traces"][tkey]["11_logits_proto_a_mid"] = _compare_arrays(saved_logits[a_k]["proto_a"]["valid_mean_mid"], saved_logits[b_k]["proto_a"]["valid_mean_mid"], is_1d_logits=True)
        payload["traces"][tkey]["11_logits_proto_a_last"] = _compare_arrays(saved_logits[a_k]["proto_a"]["valid_mean_last"], saved_logits[b_k]["proto_a"]["valid_mean_last"], is_1d_logits=True)

    for fname in ("swap_patches_only", "swap_coords_only", "swap_valid_only"):
        payload["single_factor_propagation"][fname]["vm_mid_940"] = _compare_arrays(saved_feats["v1in_v1ep"]["valid_mean_mid"], saved_feats[fname]["valid_mean_mid"], subjs=subjs_940)
        payload["single_factor_propagation"][fname]["vm_last_940"] = _compare_arrays(saved_feats["v1in_v1ep"]["valid_mean_last"], saved_feats[fname]["valid_mean_last"], subjs=subjs_940)

    payload["mps_crossover_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    payload["mps_parity"] = mps_parity
    payload["frozen_v1_feature_parity"] = frozen_parity
    payload["row_bridge_942"] = row_bridge_942
    payload["cells"] = cells_out
    payload["conditional_preproc_subablation"] = cond_preproc
    payload = _sanitize_json(payload)

    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_md.write_text(_render_md(payload), encoding="utf-8")
    if CPU_REF_PATH.exists():
        CPU_REF_PATH.unlink()
    torch.mps.empty_cache()
    print(f"[mps-crossover] saved {out_json} and {out_md} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


def _render_md(payload: Dict[str, Any]) -> str:
    p0 = payload["p0_audit"]
    qc = p0["qc_audit_allow_sparse_true"]
    lines = [
        "# Stage 3 Numerical Consistency Audit & 2×2 Crossover (`protocol_v1` vs `alignment_v2`)",
        "",
        f"- **Created**: `{payload['created_at']}` | CPU align `{payload.get('cpu_align_elapsed_sec')}s` | MPS crossover `{payload.get('mps_crossover_elapsed_sec')}s`",
        f"- **C5 Weights SHA-256**: V1=`{p0['c5_v1_sha256']}` | Match=`{p0['c5_sha_exact_match']}` | Config diff=`{p0['model_config_diffs']}`",
        f"- **Trial Alignment**: `{p0['trial_match_count']}/940` exact matches | Unmatched V2=`{p0['unmatched_v2_trials']}`",
        f"- **Channel Order Exact Match**: `{p0['channel_order_exact_match']}` ({p0['n_channels']} ch) | Taps V1=`{p0['v1_taps']}` vs V2=`{p0['v2_taps']}` | `states[12]==norm(states[11])`: `{p0['final_norm_matches_state12']}`",
        f"- **CPU FP32 `v1in_v1ep` vs `v1in_v2ep`**: `trunk_max_abs={p0['cpu_fp32_enc_pool_max_abs_trunk']:.3e}`, `vm_pool_max_abs={p0['cpu_fp32_enc_pool_max_abs_vm_pool']:.3e}`",
        f"- **Feature Cache**: {p0['cache_key_audit']}",
        "",
        "## 1. Coordinates & Patch Boundary Audit",
        "",
        f"- **Mean XYZ shift (V2−V1, m)**: `{[round(x, 6) for x in p0['coords_audit']['mean_shift_xyz_m']]}` | `max_abs={p0['coords_audit']['max_abs_m']:.6f}` m | `mean_euclid={p0['coords_audit']['mean_euclid_shift_m']:.6f}` m",
        f"- **Head radius (m)**: V1=`{p0['coords_audit']['mean_radius_v1_m']:.6f}` vs V2=`{p0['coords_audit']['mean_radius_v2_m']:.6f}` | **Pairwise vec diff**: `rms={p0['coords_audit']['pairwise_vec_diff_rms_m']:.6f}`, `max={p0['coords_audit']['pairwise_vec_diff_max_m']:.6f}` m",
        f"- **Time axis `coords[...,3]` `max_abs`**: `{p0['coords_audit']['time_axis_max_abs']:.3e}`",
        f"- **Patch boundary diff**: earlier `t=0..6` `rel_L2={p0['patch_boundary']['earlier_t0_6']['relative_l2']:.4f}` (`cos={p0['patch_boundary']['earlier_t0_6']['cosine_global']:.4f}`) vs last `t=7` `rel_L2={p0['patch_boundary']['last_t7']['relative_l2']:.4f}` (`cos={p0['patch_boundary']['last_t7']['cosine_global']:.4f}`)",
        "",
        "## 2. QC `channel_window_valid` Mask Audit (940 × 64 = 60,160 trial-channels)",
        "",
        f"- **Invalid `(trial, ch)` (`allow_sparse=True`)**: **{qc['n_invalid_trial_ch']} / {qc['n_total_trial_ch']}** ({qc['invalid_frac']*100:.2f}%), affecting **{qc['n_trials_with_any_drop']} / 940** trials (`window_fail={qc['window_fail_trials']}`, `fallback={qc['fallback_all_invalid_trials']}`).",
        f"- **Valid tokens/trial (/512)**: `min={qc['valid_tokens_per_trial_out_of_512']['min']}`, `p10={qc['valid_tokens_per_trial_out_of_512']['p10']:.1f}`, `median={qc['valid_tokens_per_trial_out_of_512']['median']:.1f}`, `mean={qc['valid_tokens_per_trial_out_of_512']['mean']:.1f}`, `max={qc['valid_tokens_per_trial_out_of_512']['max']}`.",
        f"- **`allow_sparse=False` vs `True`**: `{p0['qc_allow_sparse_diff_summary']}`",
        f"- **Cause counts**: `{qc['cause_counts']}`",
        f"- **Raw `const_frac` max/trial (p50/p95/max)**: `{[round(x, 4) for x in qc['raw_const_max_per_trial_p50_p95_max']]}`",
        "",
        "| Motor Ch | Drops | Drop Rate | `raw_const` | `max>500` |",
        "|---|---:|---:|---:|---:|",
    ]
    for ch in MOTOR_CHS:
        st = qc["motor_channels"].get(ch)
        if st:
            lines.append(f"| `{ch}` | {st['drops']} | {st['drop_rate']*100:.2f}% | {st['raw_const_drops']} | {st['max_500_drops']} |")
    lines.extend([
        "",
        "**Top-10 dropped channels**: " + ", ".join(f"`{d['channel']}`={d['drops']} ({d['drop_rate']*100:.1f}%)" for d in qc["top_15_channels"][:10]),
        "",
        "## 3. Real-Weight 29M C5 Montage Conditions A/B/C/D (4 Trials, 64→19ch, CPU FP32)",
        "",
        f"`{payload['c5_montage_abcd_4trials']}`",
        "",
        "## 4. 2×2 Crossover & Single-Factor Input Swaps (940 Shared Trials, Parity-Verified MPS FP32)",
        "",
        "| Cell | `vm_mid` (A) | `vm_last` (A) | `lat_mid` (A) | `lat_last` (A) | `vm_last` (B, C=1) | `vm_last` (C, p0_1) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cname, cdata in payload["cells"].items():
        m = cdata["metrics"]
        lines.append(
            f"| `{cname}` | {m['valid_mean_mid']['proto_a_align_v2_innercv']*100:.2f}% | "
            f"{m['valid_mean_last']['proto_a_align_v2_innercv']*100:.2f}% | "
            f"{m['lateralized_mid']['proto_a_align_v2_innercv']*100:.2f}% | "
            f"{m['lateralized_last']['proto_a_align_v2_innercv']*100:.2f}% | "
            f"{m['valid_mean_last']['proto_b_align_v2_c1']*100:.2f}% | "
            f"{m['valid_mean_last']['proto_c_p0_1_c1']*100:.2f}% |"
        )
    lines.extend([
        "",
        f"- **Frozen `protocol_v1` features vs `(v1in_v1ep)`**: `{payload.get('frozen_v1_feature_parity')}`",
        f"- **Row bridge `940 → 942` (Proto A)**: `{ {k: round(v*100, 2) for k, v in payload.get('row_bridge_942', {}).items()} }`",
        "",
    ])
    if payload.get("conditional_preproc_subablation"):
        lines.extend([
            "## 5. Conditional Signal-Preprocessing Sub-Ablation",
            "",
            "| Variant | `vm_mid` (A) | `vm_last` (A) | `lat_mid` (A) | `vm_last` (B) | `vm_last` (C) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for vname, vdata in payload["conditional_preproc_subablation"].items():
            m = vdata["metrics"]
            lines.append(
                f"| `{vname}` | {m['valid_mean_mid']['proto_a_align_v2_innercv']*100:.2f}% | "
                f"{m['valid_mean_last']['proto_a_align_v2_innercv']*100:.2f}% | "
                f"{m['lateralized_mid']['proto_a_align_v2_innercv']*100:.2f}% | "
                f"{m['valid_mean_last']['proto_b_align_v2_c1']*100:.2f}% | "
                f"{m['valid_mean_last']['proto_c_p0_1_c1']*100:.2f}% |"
            )
        lines.append("")
    lines.extend(["## 6. 11-Breakpoint Traces (CPU FP32 42-Trial Subset + Full-940 Pooled & Logits)", ""])
    for tname, tdata in payload["traces"].items():
        lines.extend([
            f"### `{tname}`", "",
            "| Breakpoint | `max_abs` | `rel_L2` | `cos_global` | `cos_mean` | `CKA` / `r²` | `subj_var_A` | `subj_var_B` | `ratio` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for bp, s in tdata.items():
            if bp == "name" or not isinstance(s, dict):
                continue
            def _f(val, fmt=".4f"):
                return "—" if val is None else format(val, fmt)
            lines.append(
                f"| `{bp}` | {_f(s.get('max_abs'), '.3e')} | {_f(s.get('relative_l2'))} | "
                f"{_f(s.get('cosine_global'))} | {_f(s.get('cosine_sample_mean'))} | "
                f"{_f(s.get('linear_cka'))} | {_f(s.get('cross_subject_var_a'), '.3e')} | "
                f"{_f(s.get('cross_subject_var_b'), '.3e')} | {_f(s.get('cross_subject_var_ratio'))} |"
            )
        lines.append("")
    lines.extend(["## 7. Single-Factor Propagation (`rel_L2 / cos / CKA` vs `v1in_v1ep`)", "",
                  "| Factor | `stem_output` | `block_0` | `block_5` | `block_11` | `final_norm` | `vm_mid_940` | `vm_last_940` |",
                  "|---|---|---|---|---|---|---|---|"])
    for fname, fdata in payload["single_factor_propagation"].items():
        row = [f"`{fname}`"]
        for bk in ("stem_output", "block_0", "block_5", "block_11", "final_norm", "vm_mid_940", "vm_last_940"):
            st = fdata.get(bk)
            if st is None:
                row.append("—")
            else:
                cs = f"{st['linear_cka']:.3f}" if st["linear_cka"] is not None else "—"
                row.append(f"{st['relative_l2']:.3f} / {st['cosine_global']:.3f} / {cs}")
        lines.append("| " + " | ".join(row) + " |")
    if payload.get("mps_parity"):
        lines.extend(["", "## 8. MPS vs CPU FP32 Parity Gate (8-Trial Subset)", ""])
        for mname, mdata in payload["mps_parity"].items():
            lines.extend([f"### `{mname}`", "", "| Breakpoint | `max_abs` | `rel_L2` | `cos_global` |", "|---|---:|---:|---:|"])
            for bk, st in mdata.items():
                lines.append(f"| `{bk}` | {st['max_abs']:.3e} | {st['relative_l2']:.3e} | {st['cosine_global']:.6f} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["cpu-align", "mps-crossover"], required=True)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_DEFAULT)
    args = parser.parse_args()
    if args.phase == "cpu-align":
        return _run_cpu_align(args.out_json, args.out_md)
    return _run_mps_crossover(args.out_json, args.out_md)


if __name__ == "__main__":
    raise SystemExit(main())
