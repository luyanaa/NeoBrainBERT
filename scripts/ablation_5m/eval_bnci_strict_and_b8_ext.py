#!/usr/bin/env python3
"""Strictest BNCI2014_001 specificity test, A04T audit / leave-A04-out, and B8d-B8g.

Designed to run sequentially on MPS AFTER task-1464 completes (do NOT run concurrently
with another MPS job on 8 GB RAM). Use --dry-run for CPU-only verification.

Parts:
  1A. Strictest neurophysiological specificity test (encoder-truncated post-cue
      windows via drop_initial_sec BEFORE entering the encoder -> zero bidirectional
      attention leakage from the 0-1.25s visual arrow cue):
        - S1_strict_22ch_15_40s : 8-30 Hz, EOG-reg, drop 1.5s (5 patches), 22ch
        - S2_strict_22ch_20_40s : 8-30 Hz, EOG-reg, drop 2.0s (4 patches), 22ch
        - S3_strict_c17_15_40s  : 8-30 Hz, EOG-reg, drop 1.5s (5 patches), Central-17ch
        - S4_strict_c17_20_40s  : 8-30 Hz, EOG-reg, drop 2.0s (4 patches), Central-17ch
      Plus matching EOG-only baselines (0.5-45 Hz & 8-30 Hz) sliced strictly to
      1.5-4.0s (patches 3..7) and 2.0-4.0s (patches 4..7).
  1B. A04T calibration deep audit across all 18 sessions (incl. B_eog(A04T) vs
      B_eog(A04E) cosine & relative Frobenius distance) + true 8-subject LOSO re-fit
      (A04 removed from BOTH train and test folds, exact 2^8=256 sign-flip) on S1-S4
      and B6_eog_regressed_native + n=8 leave-A04-out re-aggregation from existing
      bnci2014_001_matrix.json.
  2.  B8d-B8g controlled cross-dataset transfer (common 22ch, unified coords/CAR/256Hz,
      matched N_src=940 via 5 stratified seeds evenly spread across 9 BNCI subjects):
        - B8d: 8-30 Hz, EEGMMIDB-22ch (940) -> BNCI-22ch (n=9)
        - B8e: 8-30 Hz, BNCI-22ch (full 2592 & matched 940) -> EEGMMIDB-22ch (n=21)
        - B8f: 0.5-4 Hz, EEGMMIDB-22ch (940) -> BNCI-22ch (n=9)
        - B8g: 0.5-4 Hz, BNCI-22ch (full 2592 & matched 940) -> EEGMMIDB-22ch (n=21)
      Plus formal directional asymmetry tests (B8e - B8d, B8g - B8f):
        - Two-sample stratified bootstrap (10,000 resamples)
        - Two-sample permutation test (50,000 permutations)
        - Welch's unequal-variance t-test
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.io import loadmat
from scipy.stats import ttest_ind
from sklearn.metrics import balanced_accuracy_score

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.eval_suite.stats import aggregate_subject_scores
from neobert.eeg.neuroatlas_adapter import load_l1_trunk, overlap_status_for_dataset
from neobert.eeg.preprocess import (
    preprocess_native_recording,
    resample_poly_signal,
    slice_native_epoch,
)
from scripts.ablation_5m.audit_stage3_v1_v2 import (
    PROTO_DIR,
    _disable_sparse,
    _load_c5_model,
    _load_configs,
    _to_patches,
)
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    BNCI_DIR,
    BUNDLE_DIR,
    CENTRAL_17_CHANNELS,
    CENTRAL_17_IDX,
    MODEL_ORDER,
    RANDOM_KEYS,
    READOUTS,
    TRAINED_KEYS,
    _bp_sos,
    _build_bnci_track_inputs,
    _eval_loso_and_te,
    _eval_zeroshot,
    _exact_sign_flip_and_boot,
    _extract_model_readouts,
    _fit_predict_inner_cv,
    _load_bnci_sessions,
    _make_coords,
    _summarize_track_feats,
)
from scripts.run_eegmmidb_ablation import _eegbci_run_path, _read_and_standardize_raw

EXISTING_BNCI_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "bnci2014_001_matrix.json"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "bnci_strict_and_b8_ext.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "BNCI_STRICT_AND_B8_EXT.md"


def _wtl(tr: Dict[str, float], rnd: Dict[str, float]) -> str:
    subjs = sorted(set(tr) & set(rnd))
    w = sum(1 for s in subjs if tr[s] > rnd[s] + 1e-12)
    t = sum(1 for s in subjs if abs(tr[s] - rnd[s]) <= 1e-12)
    l = sum(1 for s in subjs if tr[s] < rnd[s] - 1e-12)
    return f"{w}/{t}/{l}"


def _audit_all_session_calibrations(sess_records) -> Dict[str, Any]:
    """Deep audit of calibration runs, conditioning, and A04T vs A04E B_eog similarity."""
    per_session: Dict[str, Any] = {}
    b_map: Dict[str, np.ndarray] = {}

    for sid, sess, b_eog, mi_runs in sess_records:
        key = f"{sid}{sess}"
        b_map[key] = b_eog.astype(np.float64)
        fpath = BNCI_DIR / f"{key}.mat"
        raw = loadmat(str(fpath), struct_as_record=False, squeeze_me=True)["data"]
        runs = list(raw) if isinstance(raw, np.ndarray) else [raw]

        cal_eegs, cal_eogs = [], []
        run_meta = []
        n_nans_total = 0
        fs_ref = 250.0
        for ri, run in enumerate(runs):
            x_full = np.asarray(run.X, dtype=np.float32)
            trials = np.atleast_1d(np.asarray(run.trial, dtype=np.int64))
            n_nans = int(np.isnan(x_full).sum())
            n_nans_total += n_nans
            if x_full.ndim == 2 and x_full.shape[1] >= 25 and trials.size == 0:
                fs_ref = float(np.asarray(run.fs).item())
                eeg = x_full[:, :22].T
                eog = x_full[:, 22:25].T
                ok = np.all(np.isfinite(eeg), axis=0) & np.all(np.isfinite(eog), axis=0)
                eeg_ok, eog_ok = eeg[:, ok], eog[:, ok]
                run_meta.append({
                    "run_idx": ri,
                    "n_samples": int(x_full.shape[0]),
                    "n_valid": int(ok.sum()),
                    "n_nans": n_nans,
                    "std_eeg_raw": float(np.std(eeg_ok)),
                    "std_eog_raw": float(np.std(eog_ok)),
                })
                if eeg_ok.shape[1] >= 500:
                    cal_eegs.append(_bp_sos(eeg_ok, fs_ref, 0.5, 45.0))
                    cal_eogs.append(_bp_sos(eog_ok, fs_ref, 0.5, 45.0))

        x_mat = np.concatenate(cal_eegs, axis=1).T.astype(np.float64)
        e_mat = np.concatenate(cal_eogs, axis=1).T.astype(np.float64)
        x_c = x_mat - x_mat.mean(axis=0, keepdims=True)
        e_c = e_mat - e_mat.mean(axis=0, keepdims=True)
        gram = e_c.T @ e_c
        cond_ete = float(np.linalg.cond(gram))
        x_clean = x_c - e_c @ b_eog
        cal_r2_broad = float(1.0 - np.var(x_clean) / max(np.var(x_c), 1e-12))
        x_slow = _bp_sos(x_c.T, fs_ref, 0.5, 4.0).T
        xc_slow = _bp_sos(x_clean.T, fs_ref, 0.5, 4.0).T
        cal_r2_slow = float(1.0 - np.var(xc_slow) / max(np.var(x_slow), 1e-12))

        mi_r2_b, mi_r2_s = [], []
        for fs, eeg, eog, _trials, _ys in mi_runs:
            eog_f = _bp_sos(eog, fs, 0.5, 45.0)
            eog_fc = eog_f - eog_f.mean(axis=1, keepdims=True)
            eeg_reg = eeg - (eog_fc.T @ b_eog).T.astype(np.float32)
            eb = _bp_sos(eeg, fs, 0.5, 45.0)
            ecb = _bp_sos(eeg_reg, fs, 0.5, 45.0)
            es = _bp_sos(eeg, fs, 0.5, 4.0)
            ecs = _bp_sos(eeg_reg, fs, 0.5, 4.0)
            mi_r2_b.append(float(1.0 - np.var(ecb) / max(np.var(eb), 1e-12)))
            mi_r2_s.append(float(1.0 - np.var(ecs) / max(np.var(es), 1e-12)))

        per_session[key] = {
            "n_cal_runs": len(cal_eegs),
            "n_cal_samples": int(x_mat.shape[0]),
            "n_nans_total_session": n_nans_total,
            "std_eeg_bp": float(np.std(x_c)),
            "std_eog_bp": float(np.std(e_c)),
            "cond_ete": cond_ete,
            "b_fro_norm": float(np.linalg.norm(b_eog)),
            "cal_r2_broad": cal_r2_broad,
            "cal_r2_slow_05_4": cal_r2_slow,
            "mi_r2_broad_mean": float(np.mean(mi_r2_b)) if mi_r2_b else 0.0,
            "mi_r2_slow_mean": float(np.mean(mi_r2_s)) if mi_r2_s else 0.0,
            "cal_runs": run_meta,
        }

    # Compare B_eog(A04T) vs B_eog(A04E) and distribution of all T-vs-E pairs
    pair_sims: Dict[str, Dict[str, float]] = {}
    for s in range(1, 10):
        sid = f"A{s:02d}"
        bt = b_map[f"{sid}T"]
        be = b_map[f"{sid}E"]
        nt = float(np.linalg.norm(bt))
        ne = float(np.linalg.norm(be))
        cos_te = float(np.sum(bt * be) / max(nt * ne, 1e-12))
        rel_fro = float(np.linalg.norm(bt - be) / max(0.5 * (nt + ne), 1e-12))
        pair_sims[sid] = {"cos_T_E": cos_te, "rel_fro_dist": rel_fro, "norm_T": nt, "norm_E": ne}

    all_cos = [v["cos_T_E"] for s, v in pair_sims.items() if s != "A04"]
    all_dist = [v["rel_fro_dist"] for s, v in pair_sims.items() if s != "A04"]
    return {
        "per_session": per_session,
        "within_subject_b_eog_T_vs_E": pair_sims,
        "a04_vs_others": {
            "a04_cos_T_E": pair_sims["A04"]["cos_T_E"],
            "others_mean_cos_T_E": float(np.mean(all_cos)),
            "others_min_cos_T_E": float(np.min(all_cos)),
            "a04_rel_fro_dist": pair_sims["A04"]["rel_fro_dist"],
            "others_mean_rel_fro_dist": float(np.mean(all_dist)),
            "others_max_rel_fro_dist": float(np.max(all_dist)),
        },
    }


def _reaggregate_leave_a04_out_existing() -> Dict[str, Any]:
    """Leave-A04-out (n=8) re-aggregation from saved bnci2014_001_matrix.json."""
    if not EXISTING_BNCI_JSON.is_file():
        return {}
    data = json.loads(EXISTING_BNCI_JSON.read_text(encoding="utf-8"))
    target_tracks = [
        "B0_native_4cls", "B1_native_2cls",
        "B2_clean4_4_40_4cls", "B2_clean4_4_40_2cls",
        "B3_mi_8_30_4cls", "B3_mi_8_30_2cls",
        "B4_slow_05_4_4cls", "B4_slow_05_4_2cls",
        "B6_eog_regressed_native_4cls", "B6_eog_regressed_native_2cls",
        "B6b_eog_regressed_slow_4cls", "B6b_eog_regressed_slow_2cls",
        "B7_central_17ch_native_4cls", "B7_central_17ch_native_2cls",
    ]
    out: Dict[str, Any] = {}
    for tk in target_tracks:
        if tk not in data.get("tracks", {}):
            continue
        t_out: Dict[str, Any] = {}
        for r in READOUTS:
            models_d = data["tracks"][tk][r]["models"]
            all_s = sorted(models_d["final_student"]["per_subject_loso_cv"].keys())
            s8 = [s for s in all_s if s != "A04"]
            rnd9 = {s: float(np.mean([models_d[k]["per_subject_loso_cv"][s] for k in RANDOM_KEYS])) for s in all_s}
            rnd8 = {s: rnd9[s] for s in s8}
            r_entry: Dict[str, Any] = {
                "rnd_ba_n9": float(np.mean(list(rnd9.values()))),
                "rnd_ba_n8": float(np.mean(list(rnd8.values()))),
                "models": {},
            }
            for mk in TRAINED_KEYS:
                ps9 = models_d[mk]["per_subject_loso_cv"]
                ps8 = {s: ps9[s] for s in s8}
                st9 = _exact_sign_flip_and_boot(ps9, rnd9, seed=42)
                st8 = _exact_sign_flip_and_boot(ps8, rnd8, seed=42)
                r_entry["models"][mk] = {
                    "n9_ba": float(np.mean(list(ps9.values()))),
                    "n9_delta_pp": st9["delta_pp"],
                    "n9_p_flip": st9["p_exact_flip"],
                    "n9_wtl": _wtl(ps9, rnd9),
                    "n8_ba": float(np.mean(list(ps8.values()))),
                    "n8_delta_pp": st8["delta_pp"],
                    "n8_p_flip": st8["p_exact_flip"],
                    "n8_wtl": _wtl(ps8, rnd8),
                    "a04_ba": float(ps9["A04"]),
                    "a04_delta_pp": float((ps9["A04"] - rnd9["A04"]) * 100.0),
                }
            t_out[r] = r_entry
        out[tk] = t_out
    return out


def _build_eog_sliced_features(
    sess_records,
    bandpass: Tuple[float, float],
    patch_start: int,
    patch_end: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """EOG-only features strictly sliced to [patch_start*0.5s, patch_end*0.5s)."""
    bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
    use_bands = [b for b in bands if b[0] >= bandpass[0] - 1e-6 and b[1] <= bandpass[1] + 1e-6]
    t_grid = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
    t_denom = float(np.dot(t_grid, t_grid))
    s_lo = patch_start * 128
    s_hi = patch_end * 128
    n_p = patch_end - patch_start
    n_samp = n_p * 128
    freqs = np.fft.rfftfreq(n_samp, d=1.0 / 256.0)

    feats_l, labels_l, subjs_l, sess_l = [], [], [], []
    for sid, sess, _b_eog, mi_runs in sess_records:
        for fs, _eeg, eog, trials, ys in mi_runs:
            eog_f = _bp_sos(eog, fs, bandpass[0], bandpass[1])
            eog_rs = resample_poly_signal(eog_f, fs, 256.0)
            ratio = 256.0 / fs
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + int(round(2.0 * fs))
                if onset < 0 or onset + int(round(4.0 * fs)) > eog.shape[1]:
                    continue
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                s0 = int(round(onset * ratio))
                ep = eog_rs[:, s0 : s0 + 1024]
                if ep.shape[1] < 1024:
                    ep = np.pad(ep, ((0, 0), (0, 1024 - ep.shape[1])))
                seg = ep[:, s_lo:s_hi]
                seg = seg - seg.mean(axis=1, keepdims=True)
                p = seg.reshape(3, n_p, 128)
                pm = p.mean(axis=-1).ravel()
                ps = p.std(axis=-1).ravel()
                psl = ((p - p.mean(axis=-1, keepdims=True)) @ t_grid / t_denom).ravel()
                spec = np.abs(np.fft.rfft(seg, axis=-1)) ** 2
                bp_feats = []
                for lo, hi in use_bands:
                    msk = (freqs >= lo) & (freqs <= hi)
                    if np.any(msk):
                        bp_feats.append(np.log1p(spec[:, msk].mean(axis=-1)))
                feats_l.append(np.concatenate([pm, ps, psl] + bp_feats, axis=0).astype(np.float32))
                labels_l.append(yc)
                subjs_l.append(sid)
                sess_l.append(sess)
    return (
        np.stack(feats_l, axis=0),
        np.asarray(labels_l, dtype=np.int64),
        np.asarray(subjs_l),
        np.asarray(sess_l),
    )


def _build_eegmmidb_band_22ch(
    rows_v1: List[dict],
    bandpass: Tuple[float, float],
    notches: Tuple[float, ...] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    """Build EEGMMIDB native-pipeline 22ch inputs matching BNCI2014_001_CHANNELS."""
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    sample_raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, int(rows_v1[0]["subject"]), int(rows_v1[0]["run"]))))
    norm_map = {n.rstrip(".").upper(): i for i, n in enumerate(sample_raw.ch_names)}
    keep_idx = [norm_map[ch.rstrip(".").upper()] for ch in BNCI2014_001_CHANNELS]
    out_names = list(BNCI2014_001_CHANNELS)

    n = len(rows_v1)
    n_ch = len(out_names)
    patches = np.empty((n, 8, n_ch, 128), dtype=np.float32)
    valid = np.empty((n, 8, n_ch), dtype=bool)
    by_sr: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(rows_v1):
        by_sr.setdefault((int(r["subject"]), int(r["run"])), []).append(i)
    for (subj, run), idxs in sorted(by_sr.items()):
        raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
        sfreq = float(raw.info["sfreq"])
        duv = (raw.get_data() * 1e6).astype(np.float32)[keep_idx]
        qc = preprocess_native_recording(
            duv, sfreq, "average", target_sfreq=256.0,
            bandpass=bandpass, notch_freqs=notches,
            window_seconds=15.0, allow_sparse=False,
        )
        for i in idxs:
            ep, cv, _ = slice_native_epoch(qc, sfreq, int(rows_v1[i]["native_start_sample"]), 640)
            patches[i] = _to_patches(ep, 1024, 128)
            valid[i] = np.broadcast_to(cv[None, :], (8, n_ch)).copy()
    coords = _make_coords(out_names, n, 8)
    y = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs = np.asarray([f"S{int(r['subject']):03d}" for r in rows_v1])
    return patches, coords, valid, out_names, y, subjs


def _stratified_matched_idx(y: np.ndarray, subjs: np.ndarray, n_total: int, rng: np.random.Generator) -> np.ndarray:
    classes = np.unique(y)
    per_c = n_total // len(classes)
    picked: List[int] = []
    for c in classes:
        pool = np.where(y == c)[0]
        us = np.unique(subjs[pool])
        rng.shuffle(us)
        quota = max(1, per_c // len(us))
        sub_p: List[int] = []
        for s in us:
            sp = pool[subjs[pool] == s]
            k = min(quota, len(sp))
            sub_p.extend(rng.choice(sp, size=k, replace=False).tolist())
        rem_need = per_c - len(sub_p)
        if rem_need > 0:
            rem = np.setdiff1d(pool, np.asarray(sub_p, dtype=np.int64))
            sub_p.extend(rng.choice(rem, size=min(rem_need, len(rem)), replace=False).tolist())
        picked.extend(sub_p[:per_c])
    return np.asarray(sorted(picked), dtype=np.int64)


def _two_sample_asymmetry_test(
    scores_a: Dict[str, float],
    scores_b: Dict[str, float],
    *,
    n_boot: int = 10_000,
    n_perm: int = 50_000,
    seed: int = 42,
) -> Dict[str, float]:
    """Formal test of H0: mean(A) == mean(B) (two-sample independent subject groups)."""
    xa = np.asarray([scores_a[k] for k in sorted(scores_a)], dtype=np.float64) * 100.0
    xb = np.asarray([scores_b[k] for k in sorted(scores_b)], dtype=np.float64) * 100.0
    na, nb = xa.size, xb.size
    obs = float(np.mean(xa) - np.mean(xb))

    rng = np.random.default_rng(seed)
    # Stratified two-sample bootstrap
    ia = rng.integers(0, na, size=(n_boot, na))
    ib = rng.integers(0, nb, size=(n_boot, nb))
    bd = xa[ia].mean(axis=1) - xb[ib].mean(axis=1)
    ci_lo, ci_hi = np.quantile(bd, [0.025, 0.975])
    p_boot = float(min(1.0, 2.0 * min(np.mean(bd <= 0.0), np.mean(bd >= 0.0))))

    # Two-sample permutation test (vectorized in chunks to keep RAM tiny)
    pooled = np.concatenate([xa, xb], axis=0)
    nt = na + nb
    sum_tot = float(pooled.sum())
    chunk = 5_000
    exceed = 0
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        # Random permutation via argsort of uniform noise
        idx = np.argsort(rng.random((b, nt)), axis=1)[:, :na]
        sa = pooled[idx].sum(axis=1)
        sb = sum_tot - sa
        pd = sa / na - sb / nb
        exceed += int(np.sum(np.abs(pd) >= abs(obs) - 1e-12))
        done += b
    p_perm = float((exceed + 1) / (n_perm + 1))

    tw, pw = ttest_ind(xa, xb, equal_var=False)
    return {
        "n_a": int(na),
        "n_b": int(nb),
        "mean_a_pp": float(np.mean(xa)),
        "mean_b_pp": float(np.mean(xb)),
        "delta_asym_pp": obs,
        "ci_low_pp": float(ci_lo),
        "ci_high_pp": float(ci_hi),
        "p_boot": p_boot,
        "p_perm": p_perm,
        "t_welch": float(tw),
        "p_welch": float(pw),
    }


def _summarize_with_wtl(
    feats_by_model: Dict[str, Dict[str, np.ndarray]],
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    res = _summarize_track_feats(feats_by_model, y, subjs, sessions, mask=mask)
    for r in READOUTS:
        md = res[r]["models"]
        subjs_u = sorted(md["final_student"]["per_subject_loso_cv"].keys())
        rnd = {s: float(np.mean([md[k]["per_subject_loso_cv"][s] for k in RANDOM_KEYS])) for s in subjs_u}
        for tk in TRAINED_KEYS:
            res[r]["vs_random_loso"][tk]["cv"]["wtl"] = _wtl(md[tk]["per_subject_loso_cv"], rnd)
    return res


def _dry_run() -> int:
    print("[dry-run] verifying strict truncation, A04T calibration audit, 22ch EEGMMIDB bandpass, and asymmetry test...", flush=True)
    sess_records, _ = _load_bnci_sessions()
    audit = _audit_all_session_calibrations(sess_records)
    print(f"[dry-run] A04T: {audit['per_session']['A04T']['n_cal_runs']} cal runs, {audit['per_session']['A04T']['n_cal_samples']} samples, cond={audit['per_session']['A04T']['cond_ete']:.2f}, b_norm={audit['per_session']['A04T']['b_fro_norm']:.4f}")
    print(f"[dry-run] A04 B_eog T vs E: cos={audit['a04_vs_others']['a04_cos_T_E']:.4f} (others mean={audit['a04_vs_others']['others_mean_cos_T_E']:.4f}, min={audit['a04_vs_others']['others_min_cos_T_E']:.4f}), rel_dist={audit['a04_vs_others']['a04_rel_fro_dist']:.4f}")

    # Verify truncated shapes on 1 subject (2 sessions)
    for tag, drop_sec, ch_idx, exp_t, exp_c in (
        ("S1_22ch_15_40", 1.5, None, 5, 22),
        ("S2_22ch_20_40", 2.0, None, 4, 22),
        ("S3_c17_15_40", 1.5, CENTRAL_17_IDX, 5, 17),
        ("S4_c17_20_40", 2.0, CENTRAL_17_IDX, 4, 17),
    ):
        p, c, v, y, s, ss, chn, _ = _build_bnci_track_inputs(
            sess_records[:2], bandpass=(8.0, 30.0), notches=(),
            drop_sec=drop_sec, eog_regress=True, ch_indices=ch_idx,
        )
        assert p.shape[1:] == (exp_t, exp_c, 128), f"{tag}: got {p.shape}"
        assert c.shape[1:] == (exp_t, exp_c, 4) and v.shape[1:] == (exp_t, exp_c)
        assert np.all(np.isfinite(p))
        print(f"[dry-run] {tag}: p={p.shape} PASS")

    # Verify sliced EOG features
    e15, _, _, _ = _build_eog_sliced_features(sess_records[:2], (8.0, 30.0), 3, 8)
    e20, _, _, _ = _build_eog_sliced_features(sess_records[:2], (8.0, 30.0), 4, 8)
    assert np.all(np.isfinite(e15)) and np.all(np.isfinite(e20))
    print(f"[dry-run] EOG sliced: 1.5-4.0s={e15.shape}, 2.0-4.0s={e20.shape} PASS")

    # Verify 22ch EEGMMIDB bandpass build on 10 rows
    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))[:10]
    pe, ce, ve, ne, ye, se = _build_eegmmidb_band_22ch(rows_v1, (8.0, 30.0), notches=())
    assert pe.shape == (10, 8, 22, 128) and np.all(np.isfinite(pe))
    print(f"[dry-run] EEGMMIDB-22ch (8-30 Hz): p={pe.shape} PASS")

    # Verify leave-A04-out existing re-aggregation
    la4 = _reaggregate_leave_a04_out_existing()
    assert "B3_mi_8_30_2cls" in la4
    print(f"[dry-run] leave-A04-out existing tracks: {len(la4)} PASS")

    # Verify two-sample asymmetry test helper
    rng = np.random.default_rng(0)
    sa = {f"S{i}": 0.05 + 0.01 * rng.standard_normal() for i in range(21)}
    sb = {f"A{i}": 0.00 + 0.01 * rng.standard_normal() for i in range(9)}
    asym = _two_sample_asymmetry_test(sa, sb, n_boot=2000, n_perm=5000, seed=0)
    assert asym["p_perm"] < 0.01 and asym["p_welch"] < 0.01
    print(f"[dry-run] asymmetry test: delta={asym['delta_asym_pp']:+.2f}pp p_perm={asym['p_perm']:.4f} p_welch={asym['p_welch']:.4e} PASS")
    return 0


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# BNCI2014_001 Strict Specificity Test, `A04T` Audit & `B8d–B8g` Controlled Transfer",
        "",
        f"- **Overlap audit**: `overlap_status = \"{payload['overlap_status']}\"`.",
        "- **Solver standardization**: consistent `max_newton=12, max_cg=12, newton_tol=1e-5` across all tracks.",
        "",
        "## 1A. Strictest Neurophysiological Specificity Test (`8–30 Hz × EOG-reg × Post-cue Truncated`)",
        "",
        "Inputs are truncated **before** entering the encoder (`drop_sec=1.5/2.0`), preventing bidirectional attention from seeing the `0–1.25s` arrow cue.",
        "",
        "| Track | Readout | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_Final` (`CI95`, `p_flip`, `W/T/L`) | `n=8 no-A04 Δ_Final` (`p_flip`, `W/T/L`) | `Final T→E` |",
        "|---|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for tn, td in payload["part1a_strict_tracks"].items():
        n8 = payload["part1b_leave_a04_refit"].get(tn, {})
        for r in READOUTS:
            rd = td[r]
            m = rd["models"]
            vf = rd["vs_random_loso"]["final_student"]["cv"]
            n8_s = "—"
            if r in n8:
                vf8 = n8[r]["vs_random_loso"]["final_student"]["cv"]
                n8_s = f"{vf8['delta_pp']:+.2f} ({vf8['p_exact_flip']:.4f}, `{vf8['wtl']}`)"
            lines.append(
                f"| `{tn}` | `{r}` | {m['c5']['loso_ba_cv']*100:.2f}% | {m['final_student']['loso_ba_cv']*100:.2f}% | "
                f"{m['final_ema']['loso_ba_cv']*100:.2f}% | {rd['random_mean_loso_cv']*100:.2f}% | "
                f"{vf['delta_pp']:+.2f} ([{vf['ci_low_pp']:+.2f}, {vf['ci_high_pp']:+.2f}], {vf['p_exact_flip']:.4f}, `{vf['wtl']}`) | "
                f"{n8_s} | {m['final_student']['te_ba_cv']*100:.2f}% |"
            )

    lines += ["", "### Sliced EOG-Only Reference Baselines", "", "| Variant | Window | `4cls` LOSO | `2cls` LOSO |", "|---|---|---:|---:|"]
    for ek, ed in payload["part1a_eog_only_sliced"].items():
        lines.append(f"| `{ek}` | `{ed['window']}` | {ed['4cls_loso_cv']*100:.2f}% | {ed['2cls_loso_cv']*100:.2f}% |")

    a4 = payload["part1b_a04t_audit"]["a04_vs_others"]
    s4t = payload["part1b_a04t_audit"]["per_session"]["A04T"]
    lines += [
        "",
        "## 1B. `A04T` Calibration Deep Audit",
        "",
        f"- `A04T`: `{s4t['n_cal_runs']}` calibration run (`{s4t['n_cal_samples']}` samples, `{s4t['n_nans_total_session']}` NaNs), `cond(E^T E)={s4t['cond_ete']:.2f}`, `||B_eog||_F={s4t['b_fro_norm']:.4f}`, `cal_R²_broad={s4t['cal_r2_broad']:.4f}`, `cal_R²_slow={s4t['cal_r2_slow_05_4']:.4f}`.",
        f"- Within-subject `B_eog(T)` vs `B_eog(E)`: `A04 cos={a4['a04_cos_T_E']:.4f}` (others mean `{a4['others_mean_cos_T_E']:.4f}`, min `{a4['others_min_cos_T_E']:.4f}`); `A04 rel_fro={a4['a04_rel_fro_dist']:.4f}` (others mean `{a4['others_mean_rel_fro_dist']:.4f}`, max `{a4['others_max_rel_fro_dist']:.4f}`).",
        "",
        "## 2. `B8d–B8g` Controlled Cross-Dataset Transfer (`22ch`, unified CAR/256Hz)",
        "",
        "| Track | Readout | `N_src` | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_Final` (`p_flip`, `W/T/L`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for zk, zd in payload["part2_b8_ext"].items():
        nsrc = zd.get("n_src", "—")
        for r in READOUTS:
            rd = zd[r]
            m = rd["models"]
            vf = rd["vs_random"]["final_student"]["cv"]
            lines.append(
                f"| `{zk}` | `{r}` | {nsrc} | {m['c5']['ba_cv']*100:.2f}% | {m['final_student']['ba_cv']*100:.2f}% | "
                f"{m['final_ema']['ba_cv']*100:.2f}% | {rd['random_mean_cv']*100:.2f}% | "
                f"{vf['delta_pp']:+.2f} ({vf['p_exact_flip']:.4f}, `{vf['wtl']}`) |"
            )

    lines += [
        "",
        "### Formal Directional Asymmetry Tests (`B8e − B8d` and `B8g − B8f`, `Δ_pretrain`)",
        "",
        "| Comparison | Readout | Model | `Δ_asym` (pp) | 95% Boot CI | `p_boot` | `p_perm` | `t_welch` (`p_welch`) |",
        "|---|---|---|---:|---|---:|---:|---|",
    ]
    for ck, cd in payload["part2_directional_asymmetry"].items():
        for r in READOUTS:
            for mk in TRAINED_KEYS:
                d = cd[r][mk]["delta_pretrain"]
                lines.append(
                    f"| `{ck}` | `{r}` | `{mk}` | {d['delta_asym_pp']:+.2f} | [{d['ci_low_pp']:+.2f}, {d['ci_high_pp']:+.2f}] | "
                    f"{d['p_boot']:.4f} | {d['p_perm']:.4f} | {d['t_welch']:+.2f} ({d['p_welch']:.4f}) |"
                )
    return "\n".join(lines) + "\n"


def _eval_zeroshot_track(
    ftr: Dict[str, Dict[str, np.ndarray]],
    ytr: np.ndarray,
    gtr: np.ndarray,
    fte: Dict[str, Dict[str, np.ndarray]],
    yte: np.ndarray,
    gte: np.ndarray,
    *,
    matched_n: Optional[int] = None,
    n_seeds: int = 5,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_src": int(matched_n if matched_n is not None else len(ytr))}
    for r in READOUTS:
        r_res: Dict[str, Any] = {"models": {}, "vs_random": {}}
        sba: Dict[str, Tuple[Dict[str, float], Dict[str, float]]] = {}
        for mname in MODEL_ORDER:
            seed0 = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
            if matched_n is None:
                scv, sc1 = _eval_zeroshot(ftr[mname][r], ytr, gtr, fte[mname][r], yte, gte, seed=seed0)
            else:
                cv_list, c1_list = [], []
                for sd in range(n_seeds):
                    rng = np.random.default_rng(7000 + 100 * sd + seed0)
                    sel = _stratified_matched_idx(ytr, gtr, matched_n, rng)
                    scv_i, sc1_i = _eval_zeroshot(ftr[mname][r][sel], ytr[sel], gtr[sel], fte[mname][r], yte, gte, seed=seed0 + sd)
                    cv_list.append(scv_i)
                    c1_list.append(sc1_i)
                scv = aggregate_subject_scores(cv_list)
                sc1 = aggregate_subject_scores(c1_list)
            sba[mname] = (scv, sc1)
            r_res["models"][mname] = {
                "ba_cv": float(np.mean(list(scv.values()))),
                "ba_c1": float(np.mean(list(sc1.values()))),
                "per_subject_cv": scv,
            }
        rcv = aggregate_subject_scores([sba[k][0] for k in RANDOM_KEYS])
        rc1 = aggregate_subject_scores([sba[k][1] for k in RANDOM_KEYS])
        r_res["random_mean_cv"] = float(np.mean(list(rcv.values())))
        r_res["random_mean_c1"] = float(np.mean(list(rc1.values())))
        r_res["per_subject_random_cv"] = rcv
        for tk in TRAINED_KEYS:
            d_cv = _exact_sign_flip_and_boot(sba[tk][0], rcv)
            d_cv["wtl"] = _wtl(sba[tk][0], rcv)
            d_c1 = _exact_sign_flip_and_boot(sba[tk][1], rc1)
            d_c1["wtl"] = _wtl(sba[tk][1], rc1)
            r_res["vs_random"][tk] = {"cv": d_cv, "c1": d_c1}
        out[r] = r_res
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return _dry_run()

    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    c5 = _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    final_stu = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0])
    final_ema = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="teacher_ema", device=dev)[0])
    models = {"c5": c5, "final_student": final_stu, "final_ema": final_ema}
    for s in (42, 43, 44):
        models[f"random_{s}"] = _disable_sparse(make_random_init_reference(final_stu, seed=s).to(dev))

    sess_records, _ = _load_bnci_sessions()
    payload: Dict[str, Any] = {
        "schema": "neobrainbert-bnci-strict-and-b8-ext/1",
        "overlap_status": overlap_status_for_dataset("bnci2014_001"),
        "part1a_eog_only_sliced": {},
        "part1a_strict_tracks": {},
        "part1b_a04t_audit": _audit_all_session_calibrations(sess_records),
        "part1b_leave_a04_refit": {},
        "part1b_leave_a04_existing_reagg": _reaggregate_leave_a04_out_existing(),
        "part2_b8_ext": {},
        "part2_directional_asymmetry": {},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Sliced EOG-only reference baselines
    for tag, bp, p0, p1, wlbl in (
        ("eog_05_45_15_40s", (0.5, 45.0), 3, 8, "1.5-4.0s"),
        ("eog_05_45_20_40s", (0.5, 45.0), 4, 8, "2.0-4.0s"),
        ("eog_8_30_15_40s", (8.0, 30.0), 3, 8, "1.5-4.0s"),
        ("eog_8_30_20_40s", (8.0, 30.0), 4, 8, "2.0-4.0s"),
    ):
        xf, yf, sf, ssf = _build_eog_sliced_features(sess_records, bp, p0, p1)
        ev4 = _eval_loso_and_te(xf, yf, sf, ssf, seed=42)
        m2 = yf <= 1
        ev2 = _eval_loso_and_te(xf[m2], yf[m2], sf[m2], ssf[m2], seed=42)
        payload["part1a_eog_only_sliced"][tag] = {
            "window": wlbl,
            "n_features": int(xf.shape[1]),
            "4cls_loso_cv": float(np.mean(list(ev4["loso_cv"].values()))),
            "2cls_loso_cv": float(np.mean(list(ev2["loso_cv"].values()))),
        }
        print(f"[EOG-sl] {tag:18s} | 4cls={payload['part1a_eog_only_sliced'][tag]['4cls_loso_cv']*100:.2f}% 2cls={payload['part1a_eog_only_sliced'][tag]['2cls_loso_cv']*100:.2f}%", flush=True)

    # Part 1A + 1B true leave-A04-out refit
    strict_specs = [
        ("S1_strict_22ch_15_40s", (8.0, 30.0), (), 1.5, True, None),
        ("S2_strict_22ch_20_40s", (8.0, 30.0), (), 2.0, True, None),
        ("S3_strict_c17_15_40s", (8.0, 30.0), (), 1.5, True, CENTRAL_17_IDX),
        ("S4_strict_c17_20_40s", (8.0, 30.0), (), 2.0, True, CENTRAL_17_IDX),
    ]
    for base_tag, bp, nt, drop_sec, eog_reg, ch_idx in strict_specs:
        tt = time.perf_counter()
        p, c, v, y, subjs, sess_arr, ch_names, tstats = _build_bnci_track_inputs(
            sess_records, bandpass=bp, notches=nt, drop_sec=drop_sec, eog_regress=eog_reg, ch_indices=ch_idx
        )
        feats_by_m = {mn: _extract_model_readouts(models[mn], p, c, v, ch_names, dev, batch_size=24) for mn in MODEL_ORDER}
        del p, c, v
        m2 = y <= 1
        no_a4 = subjs != "A04"
        no_a4_2 = no_a4 & m2
        for suf, mk9, mk8 in (("4cls", None, no_a4), ("2cls", m2, no_a4_2)):
            tg = f"{base_tag}_{suf}"
            r9 = _summarize_with_wtl(feats_by_m, y, subjs, sess_arr, mask=mk9)
            r8 = _summarize_with_wtl(feats_by_m, y, subjs, sess_arr, mask=mk8)
            if tstats:
                r9["eog_mi_stats"] = tstats
            payload["part1a_strict_tracks"][tg] = r9
            payload["part1b_leave_a04_refit"][tg] = r8
            vm = r9["valid_mean_mid"]
            vf9 = vm["vs_random_loso"]["final_student"]["cv"]
            vf8 = r8["valid_mean_mid"]["vs_random_loso"]["final_student"]["cv"]
            print(
                f"[strict] {tg:28s} ({time.perf_counter()-tt:4.1f}s) | "
                f"n=9 vm_mid Fin={vm['models']['final_student']['loso_ba_cv']*100:.2f}% ({vf9['delta_pp']:+.2f}, p={vf9['p_exact_flip']:.4f}, {vf9['wtl']}) | "
                f"n=8(noA04) ({vf8['delta_pp']:+.2f}, p={vf8['p_exact_flip']:.4f}, {vf8['wtl']})",
                flush=True,
            )
        del feats_by_m
        gc.collect()
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Also true leave-A04-out refit on B6_eog_regressed_native
    p6, c6, v6, y6, s6, ss6, chn6, _ = _build_bnci_track_inputs(
        sess_records, bandpass=(0.5, 45.0), notches=(50.0, 60.0), drop_sec=0.0, eog_regress=True
    )
    feats6 = {mn: _extract_model_readouts(models[mn], p6, c6, v6, chn6, dev, batch_size=16) for mn in MODEL_ORDER}
    del p6, c6, v6
    no_a4_6 = s6 != "A04"
    for suf, mk8 in (("4cls", no_a4_6), ("2cls", no_a4_6 & (y6 <= 1))):
        tg = f"B6_eog_regressed_native_{suf}"
        r8 = _summarize_with_wtl(feats6, y6, s6, ss6, mask=mk8)
        payload["part1b_leave_a04_refit"][tg] = r8
        vf8 = r8["valid_mean_mid"]["vs_random_loso"]["final_student"]["cv"]
        print(f"[n8-refit] {tg:30s} | vm_mid Fin d={vf8['delta_pp']:+.2f} p={vf8['p_exact_flip']:.4f} {vf8['wtl']}", flush=True)
    del feats6
    gc.collect()
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Part 2: B8d-B8g controlled cross-dataset transfer + directional asymmetry
    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    b8_specs = [
        ("8_30", (8.0, 30.0), "B8d_8_30_eegmmidb22_to_bnci22", "B8e_8_30_bnci22_to_eegmmidb22"),
        ("05_4", (0.5, 4.0), "B8f_05_4_eegmmidb22_to_bnci22", "B8g_05_4_bnci22_to_eegmmidb22"),
    ]
    for btag, bp, d_fwd, d_rev in b8_specs:
        pb, cb, vb, yb, sb, _ssb, chnb, _ = _build_bnci_track_inputs(
            sess_records, bandpass=bp, notches=(), drop_sec=0.0, eog_regress=False
        )
        m2 = yb <= 1
        pb, cb, vb, yb, sb = pb[m2], cb[m2], vb[m2], yb[m2], sb[m2]
        bf = {mn: _extract_model_readouts(models[mn], pb, cb, vb, chnb, dev, batch_size=16) for mn in MODEL_ORDER}
        del pb, cb, vb

        pe, ce, ve, chne, ye, se = _build_eegmmidb_band_22ch(rows_v1, bp, notches=())
        ef = {mn: _extract_model_readouts(models[mn], pe, ce, ve, chne, dev, batch_size=16) for mn in MODEL_ORDER}
        del pe, ce, ve

        r_fwd = _eval_zeroshot_track(ef, ye, se, bf, yb, sb, matched_n=None)
        r_rev_full = _eval_zeroshot_track(bf, yb, sb, ef, ye, se, matched_n=None)
        r_rev_m940 = _eval_zeroshot_track(bf, yb, sb, ef, ye, se, matched_n=len(ye), n_seeds=5)
        payload["part2_b8_ext"][d_fwd] = r_fwd
        payload["part2_b8_ext"][f"{d_rev}_full"] = r_rev_full
        payload["part2_b8_ext"][f"{d_rev}_matched940"] = r_rev_m940

        for label, r_rev in ((f"{d_rev}_full_minus_{d_fwd}", r_rev_full), (f"{d_rev}_m940_minus_{d_fwd}", r_rev_m940)):
            comp: Dict[str, Any] = {}
            for r in READOUTS:
                rc: Dict[str, Any] = {}
                rnd_rev = r_rev[r]["per_subject_random_cv"]
                rnd_fwd = r_fwd[r]["per_subject_random_cv"]
                for mk in TRAINED_KEYS:
                    ps_rev = r_rev[r]["models"][mk]["per_subject_cv"]
                    ps_fwd = r_fwd[r]["models"][mk]["per_subject_cv"]
                    dp_rev = {s: ps_rev[s] - rnd_rev[s] for s in ps_rev}
                    dp_fwd = {s: ps_fwd[s] - rnd_fwd[s] for s in ps_fwd}
                    rc[mk] = {
                        "delta_pretrain": _two_sample_asymmetry_test(dp_rev, dp_fwd, seed=42),
                        "raw_ba": _two_sample_asymmetry_test(ps_rev, ps_fwd, seed=43),
                    }
                comp[r] = rc
            payload["part2_directional_asymmetry"][label] = comp
            f_vm = comp["valid_mean_mid"]["final_student"]["delta_pretrain"]
            print(f"[asym] {label:50s} vm_mid Fin d={f_vm['delta_asym_pp']:+.2f}pp p_perm={f_vm['p_perm']:.4f} p_welch={f_vm['p_welch']:.4f}", flush=True)

        del bf, ef
        gc.collect()
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
