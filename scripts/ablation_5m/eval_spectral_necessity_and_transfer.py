#!/usr/bin/env python3
"""Phase 3: Spectral Necessity (S0-S7), 4x4 Cross-Preproc Probe Transfer,
and 2x2 Context x Filter Disentanglement on EEGMMIDB legacy_21_dev (940 shared trials).

Part 1: Band Necessity Intervention (S0-S7) on P2 Native continuous pipeline.
  Orthogonal FFT decomposition of each continuous P2_native signal_uv (post-CAR,
  post-0.5-45Hz, 256 Hz) into disjoint bands:
    delta_slow (0.5-4), theta (4-8), mu (8-13), beta (13-30), gamma_low (30-45).
  Interventions (preserving exact P2_native coordinates, QC valid masks, and trials):
    S0: intact 0.5-45 Hz
    S1: remove 0.5-4 Hz
    S2: remove 4-8 Hz
    S3: remove 8-13 Hz
    S4: remove 13-30 Hz
    S5: cross-trial within-subject permutation of 0.5-4 Hz component (epoch-level swap)
    S6: shared-across-channels multivariate phase randomization of 0.5-4 Hz component
        (preserves exact amplitude spectrum & inter-channel covariance / coherence!)
    S7: spatial channel permutation of 0.5-4 Hz component (breaks topography)
  Tested under BOTH normalization modes:
    - norm_fixed_S0 : reuse S0 recording-level per-channel median & IQR
    - norm_renorm   : recompute recording-level median & IQR after intervention
  Computes I_b = Delta_pretrain(S0) - Delta_pretrain(S_{\b}) vs 3-seed Random.

Part 2: 4x4 Cross-Preprocessing Linear Probe Transfer Matrix
  Rows (train subjects) x Cols (held-out test subjects), strictly subject-isolated
  5-fold GroupKFold across {P2_native, P5_slow_05_4, P3_clean_4_40, P4_mi_8_30}
  for C5, Final_Student, Final_EMA, and Random(3) on valid_mean_last & lateralized_mid.

Part 3: 2x2 Context x Filter Disentanglement
  {Native-4 (0.5-45, 4s), Native-3 (0.5-45, last 3s),
   Clean-4  (4-40,   4s), Clean-3  (4-40,   last 3s)}
  Reports both BA / Delta_pretrain AND trailing-384-token (t=2..7, [1.0s, 4.0s))
  CKA/cosine separating bidirectional context leakage from filter shift.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.data import coords_from_names
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.schema import subject_grouped_kfold_splits
from neobert.eeg.eval_suite.stats import aggregate_subject_scores, paired_subject_bootstrap
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from neobert.eeg.preprocess import preprocess_native_recording, slice_native_epoch
from scripts.ablation_5m.audit_stage3_v1_v2 import (
    PROTO_DIR,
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
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "spectral_necessity_and_transfer.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "SPECTRAL_NECESSITY_AND_TRANSFER.md"

MODEL_ORDER = ("random_42", "random_43", "random_44", "c5", "final_student", "final_ema")
TRAINED_KEYS = ("c5", "final_student", "final_ema")
RANDOM_KEYS = ("random_42", "random_43", "random_44")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def _make_coords(ch_names: Sequence[str], n: int, n_patches: int) -> np.ndarray:
    c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
    c_one[..., 3] = centres[:, None]
    return np.repeat(c_one.numpy()[None, ...], n, axis=0).astype(np.float32)


def _robust_stats(sig_uv: np.ndarray, max_abs_uv: float = 500.0) -> Tuple[np.ndarray, np.ndarray]:
    n_ch = sig_uv.shape[0]
    med = np.zeros(n_ch, dtype=np.float32)
    iqr = np.ones(n_ch, dtype=np.float32)
    for c in range(n_ch):
        xc = sig_uv[c]
        fin = np.isfinite(xc)
        good = fin & (np.abs(xc) <= max_abs_uv)
        s = xc[good] if int(good.sum()) >= 128 else xc[fin]
        if s.size == 0:
            continue
        q25, m50, q75 = np.percentile(s, [25.0, 50.0, 75.0])
        med[c] = float(m50)
        iqr[c] = float(max(q75 - q25, 1e-3))
    return med, iqr


def _fft_band_mask(n_samples: int, fs: float, lo: float, hi: float) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    return (freqs >= lo) & (freqs < hi)


def _eval_cv_c1(feats: np.ndarray, y: np.ndarray, subjs: Sequence[str], splits: List[Tuple[np.ndarray, np.ndarray]], seed: int = 42):
    sub_arr = np.asarray(subjs)
    x_all = np.asarray(feats, dtype=np.float64)
    oof_cv = np.full(len(y), -1, dtype=np.int64)
    oof_c1 = np.full(len(y), -1, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for f_idx, (tr, te) in enumerate(splits):
            x_tr, y_tr, s_tr = x_all[tr], y[tr], sub_arr[tr]
            n_sp = min(4, len(set(s_tr.tolist())))
            inner = list(GroupKFold(n_splits=n_sp).split(x_tr, y_tr, s_tr))
            scaled_inner = []
            for ti, vi in inner:
                if np.unique(y_tr[ti]).size < 2:
                    continue
                sc_i = StandardScaler()
                scaled_inner.append((sc_i.fit_transform(x_tr[ti]), y_tr[ti], sc_i.transform(x_tr[vi]), y_tr[vi], s_tr[vi]))
            scores = {c: [] for c in C_GRID}
            for xti, yti, xvi, yvi, svi in scaled_inner:
                clf_i = LogisticRegression(penalty="l2", C=C_GRID[0], solver="lbfgs", max_iter=500, warm_start=True, random_state=seed + f_idx)
                u_s = np.unique(svi)
                for c_val in C_GRID:
                    clf_i.C = c_val
                    clf_i.fit(xti, yti)
                    pred = clf_i.predict(xvi)
                    scores[c_val].append(float(np.mean([balanced_accuracy_score(yvi[svi == g], pred[svi == g]) for g in u_s])))
            best_c = C_GRID[0]
            best_sc = -float("inf")
            for c_val in C_GRID:
                ms = float(np.mean(scores[c_val])) if scores[c_val] else -float("inf")
                if ms > best_sc + 1e-12:
                    best_sc = ms
                    best_c = c_val
            sc = StandardScaler()
            xs_tr = sc.fit_transform(x_tr)
            xs_te = sc.transform(x_all[te])
            oof_cv[te] = LogisticRegression(penalty="l2", C=best_c, solver="lbfgs", max_iter=1000, random_state=seed + f_idx).fit(xs_tr, y_tr).predict(xs_te)
            if abs(best_c - 1.0) < 1e-12:
                oof_c1[te] = oof_cv[te]
            else:
                oof_c1[te] = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=seed).fit(xs_tr, y_tr).predict(xs_te)
    s_cv = {str(s): float(balanced_accuracy_score(y[sub_arr == s], oof_cv[sub_arr == s])) for s in sorted(set(sub_arr.tolist()))}
    s_c1 = {str(s): float(balanced_accuracy_score(y[sub_arr == s], oof_c1[sub_arr == s])) for s in sorted(set(sub_arr.tolist()))}
    return s_cv, s_c1


def _extract_vm_last_and_lat_mid(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    trace_idx: Optional[Sequence[int]] = None,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    n = patches.shape[0]
    h = int(model.config.hidden_size)
    out = {
        "valid_mean_last": np.empty((n, h), dtype=np.float32),
        "lateralized_mid": np.empty((n, 4 * h), dtype=np.float32),
    }
    tset = set(trace_idx) if trace_idx is not None else set()
    tmap: Dict[str, List[np.ndarray]] = {"block_5": [], "final_norm": []}
    torder: List[int] = []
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
            out["valid_mean_last"][start:end] = _pool_state(states[12], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            out["lateralized_mid"][start:end] = _pool_state(states[5], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
            if trace_idx is not None:
                loc = [j for j in range(start, end) if j in tset]
                if loc:
                    rel = [j - start for j in loc]
                    torder.extend(loc)
                    tmap["block_5"].append(states[5][rel].float().cpu().numpy())
                    tmap["final_norm"].append(states[12][rel].float().cpu().numpy())
            del states
    tr_out = None
    if trace_idx is not None:
        pos = {idx: k for k, idx in enumerate(torder)}
        perm = [pos[idx] for idx in trace_idx]
        tr_out = {k: np.concatenate(v, axis=0)[perm] for k, v in tmap.items()}
    return out, tr_out


def _build_s0_s7_inputs(rows_v1: List[dict], ch_names: Sequence[str], seed: int = 20261230):
    """Build S0-S7 continuous-signal interventions under both fixed-S0 and renorm stats."""
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    rng = np.random.default_rng(seed)
    n = len(rows_v1)
    by_sr: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(rows_v1):
        by_sr.setdefault((int(r["subject"]), int(r["run"])), []).append(i)

    # First collect continuous P2_native signal_uv, QC valid masks, and trial slices.
    ep_s0_uv = np.empty((n, 64, 1024), dtype=np.float32)
    ep_slow_uv = np.empty((n, 64, 1024), dtype=np.float32)
    valid = np.empty((n, 8, 64), dtype=bool)
    med_s0 = np.empty((n, 64), dtype=np.float32)
    iqr_s0 = np.empty((n, 64), dtype=np.float32)
    # Also store recording-level renorm stats for S1-S4 (exact continuous FFT removal).
    arms_rec = ("S0_intact", "S1_rm_05_4", "S2_rm_4_8", "S3_rm_8_13", "S4_rm_13_30")
    out_fixed: Dict[str, np.ndarray] = {k: np.empty((n, 8, 64, 128), dtype=np.float32) for k in (
        "S0_intact", "S1_rm_05_4", "S2_rm_4_8", "S3_rm_8_13", "S4_rm_13_30",
        "S5_slow_perm_trial", "S6_slow_phase_rand", "S7_slow_perm_ch",
    )}
    out_renorm: Dict[str, np.ndarray] = {k: np.empty((n, 8, 64, 128), dtype=np.float32) for k in out_fixed}

    band_defs = {
        "S1_rm_05_4": (0.5, 4.0),
        "S2_rm_4_8": (4.0, 8.0),
        "S3_rm_8_13": (8.0, 13.0),
        "S4_rm_13_30": (13.0, 30.0),
    }

    for (subj, run), idxs in sorted(by_sr.items()):
        raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
        sfreq = float(raw.info["sfreq"])
        duv = (raw.get_data() * 1e6).astype(np.float32)
        qc = preprocess_native_recording(duv, sfreq, "average", window_seconds=15.0, allow_sparse=False)
        sig = qc.signal_uv.astype(np.float32)
        n_s = sig.shape[1]
        spec = np.fft.rfft(sig.astype(np.float64), axis=-1)
        m_slow = _fft_band_mask(n_s, 256.0, 0.5, 4.0)
        sig_slow = np.fft.irfft(spec * m_slow[None, :], n=n_s, axis=-1).astype(np.float32)

        sig_by_arm: Dict[str, np.ndarray] = {"S0_intact": sig}
        for arm, (lo, hi) in band_defs.items():
            mb = _fft_band_mask(n_s, 256.0, lo, hi)
            sig_by_arm[arm] = np.fft.irfft(spec * (~mb)[None, :], n=n_s, axis=-1).astype(np.float32)
        rn_stats = {arm: _robust_stats(sig_by_arm[arm]) for arm in arms_rec}
        # S6: shared-across-channels multivariate phase randomization of 0.5-4 Hz
        slow_spec = spec * m_slow[None, :]
        n_freq = slow_spec.shape[1]
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_freq)
        phi[0] = 0.0
        if n_s % 2 == 0:
            phi[-1] = 0.0
        sig_s6_slow = np.fft.irfft(slow_spec * np.exp(1j * phi)[None, :], n=n_s, axis=-1).astype(np.float32)
        sig_s6 = (sig - sig_slow) + sig_s6_slow
        s6_rn = _robust_stats(sig_s6)
        # S7: spatial channel permutation of 0.5-4 Hz (same random perm across run)
        perm_c = rng.permutation(64)
        sig_s7 = (sig - sig_slow) + sig_slow[perm_c]
        s7_rn = _robust_stats(sig_s7)

        for i in idxs:
            onset = int(rows_v1[i]["native_start_sample"])
            st_256 = max(0, int(round((float(onset) / sfreq) * 256.0)))
            en_256 = st_256 + 1024
            # Exact QC mask matching slice_native_epoch
            _, cv, _ = slice_native_epoch(qc, sfreq, onset, 640)
            valid[i] = np.broadcast_to(cv[None, :], (8, 64)).copy()
            med_s0[i] = qc.channel_median
            iqr_s0[i] = qc.channel_iqr

            def _sl(arr: np.ndarray) -> np.ndarray:
                seg = arr[:, st_256 : min(en_256, arr.shape[1])]
                if seg.shape[1] < 1024:
                    seg = np.pad(seg, ((0, 0), (0, 1024 - seg.shape[1])), mode="constant")
                return seg

            def _norm_p(seg: np.ndarray, md: np.ndarray, iq: np.ndarray) -> np.ndarray:
                sn = np.clip((seg - md[:, None]) / iq[:, None], -10.0, 10.0)
                sn = np.where(cv[:, None], sn, 0.0).astype(np.float32)
                return _to_patches(sn, 1024, 128)

            ep_s0_uv[i] = _sl(sig)
            ep_slow_uv[i] = _sl(sig_slow)
            for arm in arms_rec:
                seg_a = _sl(sig_by_arm[arm])
                out_fixed[arm][i] = _norm_p(seg_a, qc.channel_median, qc.channel_iqr)
                out_renorm[arm][i] = _norm_p(seg_a, rn_stats[arm][0], rn_stats[arm][1])
            seg_6 = _sl(sig_s6)
            out_fixed["S6_slow_phase_rand"][i] = _norm_p(seg_6, qc.channel_median, qc.channel_iqr)
            out_renorm["S6_slow_phase_rand"][i] = _norm_p(seg_6, s6_rn[0], s6_rn[1])
            seg_7 = _sl(sig_s7)
            out_fixed["S7_slow_perm_ch"][i] = _norm_p(seg_7, qc.channel_median, qc.channel_iqr)
            out_renorm["S7_slow_perm_ch"][i] = _norm_p(seg_7, s7_rn[0], s7_rn[1])

    # S5: within-subject cross-trial permutation of 0.5-4 Hz component (strictly breaks label link!)
    by_subj: Dict[int, List[int]] = {}
    for i, r in enumerate(rows_v1):
        by_subj.setdefault(int(r["subject"]), []).append(i)
    for subj, idxs in sorted(by_subj.items()):
        arr_i = np.asarray(idxs)
        p_i = rng.permutation(arr_i)
        # Ensure derangement where possible
        if len(arr_i) > 1 and np.any(p_i == arr_i):
            p_i = np.roll(arr_i, 1)
        for dst, src in zip(arr_i.tolist(), p_i.tolist()):
            seg_5 = (ep_s0_uv[dst] - ep_slow_uv[dst]) + ep_slow_uv[src]
            cv = valid[dst, 0]
            sn_f = np.where(cv[:, None], np.clip((seg_5 - med_s0[dst, :, None]) / iqr_s0[dst, :, None], -10.0, 10.0), 0.0).astype(np.float32)
            md_r, iq_r = _robust_stats(seg_5)
            sn_r = np.where(cv[:, None], np.clip((seg_5 - md_r[:, None]) / iq_r[:, None], -10.0, 10.0), 0.0).astype(np.float32)
            out_fixed["S5_slow_perm_trial"][dst] = _to_patches(sn_f, 1024, 128)
            out_renorm["S5_slow_perm_trial"][dst] = _to_patches(sn_r, 1024, 128)

    coords = _make_coords(ch_names, n, 8)
    return out_fixed, out_renorm, coords, valid


def _build_4_context_filter(rows_v1: List[dict], ch_names: Sequence[str]):
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    n = len(rows_v1)
    by_sr: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(rows_v1):
        by_sr.setdefault((int(r["subject"]), int(r["run"])), []).append(i)
    specs = {
        "Native_4s": ((0.5, 45.0), (50.0, 60.0), 0.0, 8),
        "Native_3s": ((0.5, 45.0), (50.0, 60.0), 1.0, 6),
        "Clean_4s": ((4.0, 40.0), (), 0.0, 8),
        "Clean_3s": ((4.0, 40.0), (), 1.0, 6),
    }
    out = {}
    for tag, (bp, nt, drop_s, n_pat) in specs.items():
        p = np.empty((n, n_pat, 64, 128), dtype=np.float32)
        v = np.empty((n, n_pat, 64), dtype=bool)
        for (subj, run), idxs in sorted(by_sr.items()):
            raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
            sfreq = float(raw.info["sfreq"])
            duv = (raw.get_data() * 1e6).astype(np.float32)
            qc = preprocess_native_recording(duv, sfreq, "average", bandpass=bp, notch_freqs=nt, window_seconds=15.0, allow_sparse=False)
            for i in idxs:
                ep, cv, _ = slice_native_epoch(qc, sfreq, int(rows_v1[i]["native_start_sample"]), 640, drop_initial_sec=drop_s)
                p[i] = _to_patches(ep, n_pat * 128, 128)
                v[i] = np.broadcast_to(cv[None, :], (n_pat, 64)).copy()
        out[tag] = (p, _make_coords(ch_names, n, n_pat), v)
    return out


def _eval_feats_dict(feats_by_model: Dict[str, Dict[str, np.ndarray]], y: np.ndarray, subjs: Sequence[str], splits) -> Dict[str, Any]:
    res = {}
    for r in ("valid_mean_last", "lateralized_mid"):
        sba_cv, sba_c1 = {}, {}
        for mname in MODEL_ORDER:
            seed = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
            scv, sc1 = _eval_cv_c1(feats_by_model[mname][r], y, subjs, splits, seed=seed)
            sba_cv[mname] = scv
            sba_c1[mname] = sc1
        rc = aggregate_subject_scores([sba_cv[k] for k in RANDOM_KEYS])
        r1 = aggregate_subject_scores([sba_c1[k] for k in RANDOM_KEYS])
        rd: Dict[str, Any] = {
            "random_mean_cv": float(np.mean(list(rc.values()))),
            "random_mean_c1": float(np.mean(list(r1.values()))),
            "models": {m: {"ba_cv": float(np.mean(list(sba_cv[m].values()))), "ba_c1": float(np.mean(list(sba_c1[m].values())))} for m in MODEL_ORDER},
            "vs_random": {},
        }
        for tk in TRAINED_KEYS:
            bc = paired_subject_bootstrap(sba_cv[tk], rc)
            b1 = paired_subject_bootstrap(sba_c1[tk], r1)
            rd["vs_random"][tk] = {
                "delta_cv_pp": float(bc["delta"] * 100.0), "p_cv": float(bc["p_value"]),
                "delta_c1_pp": float(b1["delta"] * 100.0), "p_c1": float(b1["p_value"]),
            }
        res[r] = rd
    return res


def _cross_transfer_matrix(feats_by_proto: Dict[str, Dict[str, Dict[str, np.ndarray]]], y: np.ndarray, subjs: Sequence[str], splits) -> Dict[str, Any]:
    protos = list(feats_by_proto.keys())
    sub_arr = np.asarray(subjs)
    out: Dict[str, Any] = {}
    for r in ("valid_mean_last", "lateralized_mid"):
        out[r] = {}
        for mname in ("c5", "final_student", "final_ema", "random_42"):
            seed = 42
            mat = {pr: {} for pr in protos}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                for p_tr in protos:
                    x_tr_all = feats_by_proto[p_tr][mname][r].astype(np.float64)
                    preds_by_col = {p_te: np.full(len(y), -1, dtype=np.int64) for p_te in protos}
                    for f_idx, (tr, te) in enumerate(splits):
                        sc = StandardScaler()
                        xs_tr = sc.fit_transform(x_tr_all[tr])
                        clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=seed + f_idx).fit(xs_tr, y[tr])
                        for p_te in protos:
                            xs_te = sc.transform(feats_by_proto[p_te][mname][r][te].astype(np.float64))
                            preds_by_col[p_te][te] = clf.predict(xs_te)
                    for p_te in protos:
                        mat[p_tr][p_te] = float(np.mean([balanced_accuracy_score(y[sub_arr == s], preds_by_col[p_te][sub_arr == s]) for s in sorted(set(sub_arr.tolist()))]) * 100.0)
            out[r][mname] = mat
    return out


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    c5 = _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    final_stu = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0])
    final_ema = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="teacher_ema", device=dev)[0])
    models = {"c5": c5, "final_student": final_stu, "final_ema": final_ema}
    for s in (42, 43, 44):
        models[f"random_{s}"] = _disable_sparse(make_random_init_reference(final_stu, seed=s).to(dev))

    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    ds_raw = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
    v1_to_v2, _ = _align_trials(rows_v1, ds_raw)
    ch_names = list(ds_raw.channel_names)
    y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
    splits = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
    trace_idx = _select_trace_subset(rows_v1)

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-spectral-necessity-transfer/1",
        "s0_s7_fixed_s0_norm": {},
        "s0_s7_renorm": {},
        "I_b_summary": {},
        "cross_preproc_transfer_4x4": {},
        "context_filter_2x2": {},
        "context_filter_overlap_cka_384": {},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # Part 1: S0-S7 Band Necessity under both norm conditions
    print("[phase3] building S0-S7 inputs...", flush=True)
    p_fixed, p_renorm, coords8, valid8 = _build_s0_s7_inputs(rows_v1, ch_names)
    for norm_tag, p_dict in (("s0_s7_fixed_s0_norm", p_fixed), ("s0_s7_renorm", p_renorm)):
        for arm in p_dict:
            ta = time.perf_counter()
            fm = {m: _extract_vm_last_and_lat_mid(models[m], p_dict[arm], coords8, valid8, ch_names, dev)[0] for m in MODEL_ORDER}
            res = _eval_feats_dict(fm, y_940, subjs_940, splits)
            payload[norm_tag][arm] = res
            vl = res["valid_mean_last"]
            print(
                f"[{norm_tag}] {arm:20s} ({time.perf_counter()-ta:4.1f}s) | "
                f"vm_last C5={vl['models']['c5']['ba_cv']*100:.2f} Fin={vl['models']['final_student']['ba_cv']*100:.2f} "
                f"EMA={vl['models']['final_ema']['ba_cv']*100:.2f} Rnd={vl['random_mean_cv']*100:.2f} "
                f"(dFin={vl['vs_random']['final_student']['delta_cv_pp']:+.2f}, dEMA={vl['vs_random']['final_ema']['delta_cv_pp']:+.2f})",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        # Compute I_b = Delta(S0) - Delta(S_b)
        ib: Dict[str, Any] = {}
        s0_d = payload[norm_tag]["S0_intact"]["valid_mean_last"]["vs_random"]
        for arm in p_dict:
            if arm == "S0_intact":
                continue
            ad = payload[norm_tag][arm]["valid_mean_last"]["vs_random"]
            ib[arm] = {tk: float(s0_d[tk]["delta_cv_pp"] - ad[tk]["delta_cv_pp"]) for tk in TRAINED_KEYS}
        payload["I_b_summary"][norm_tag] = ib
    del p_fixed, p_renorm
    gc.collect()

    # Part 2: 4x4 Cross-Preproc Probe Transfer Matrix
    print("[phase3] building 4x4 cross-preproc probe transfer matrix...", flush=True)
    xfer_protos = {
        "Native": ("native_p2", "none", 8),
        "Slow": ("native_p5_slow", "none", 8),
        "Clean": ("native_p2", "bakas2025", 6),
        "MI": ("native_p4_mi", "none", 8),
    }
    feats_4: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for pname, (pmode, cf, n_pat) in xfer_protos.items():
        ds_p = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode=pmode, confound_filter=cf, download=False)
        p942 = np.stack([_to_patches(ds_p.signals_uv[i], n_pat * 128, 128) for i in range(len(ds_p))], axis=0).astype(np.float32)
        c942 = _make_coords(ch_names, len(ds_p), n_pat)
        v942 = np.repeat(ds_p.metadata["channel_valid"][:, None, :], n_pat, axis=1).astype(bool)
        p, c, v = p942[v1_to_v2], c942[v1_to_v2], v942[v1_to_v2]
        feats_4[pname] = {m: _extract_vm_last_and_lat_mid(models[m], p, c, v, ch_names, dev)[0] for m in ("c5", "final_student", "final_ema", "random_42")}
    payload["cross_preproc_transfer_4x4"] = _cross_transfer_matrix(feats_4, y_940, subjs_940, splits)
    del feats_4
    gc.collect()
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Part 3: 2x2 Context x Filter Disentanglement
    print("[phase3] building 2x2 Context x Filter disentanglement...", flush=True)
    cf_inputs = _build_4_context_filter(rows_v1, ch_names)
    tok_cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for tag, (pp, cc, vv) in cf_inputs.items():
        fm = {}
        tok_cache[tag] = {}
        for m in MODEL_ORDER:
            f_m, t_m = _extract_vm_last_and_lat_mid(models[m], pp, cc, vv, ch_names, dev, trace_idx=trace_idx)
            fm[m] = f_m
            assert t_m is not None
            tok_cache[tag][m] = t_m
        payload["context_filter_2x2"][tag] = _eval_feats_dict(fm, y_940, subjs_940, splits)
        vl = payload["context_filter_2x2"][tag]["valid_mean_last"]
        print(f"[ctx_flt] {tag:10s} | vm_last Fin={vl['models']['final_student']['ba_cv']*100:.2f} Rnd={vl['random_mean_cv']*100:.2f} (d={vl['vs_random']['final_student']['delta_cv_pp']:+.2f})", flush=True)
    cf_pairs = [
        ("Native_4s", "Native_3s"),
        ("Native_4s", "Clean_4s"),
        ("Native_3s", "Clean_3s"),
        ("Native_4s", "Clean_3s"),
    ]
    for pa, pb in cf_pairs:
        pkey = f"{pa}__vs__{pb}"
        payload["context_filter_overlap_cka_384"][pkey] = {}
        for m in MODEL_ORDER:
            ms = {}
            for dk in ("block_5", "final_norm"):
                a = tok_cache[pa][m][dk][:, -384:, :]
                b = tok_cache[pb][m][dk][:, -384:, :]
                af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
                cos_v = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
                ms[dk] = {"cka_384": _linear_cka(a.reshape(42, -1), b.reshape(42, -1)), "cos_384": cos_v}
            payload["context_filter_overlap_cka_384"][pkey][m] = ms
    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Render Markdown summary
    lines = [
        "# Spectral Necessity (`S0–S7`), `4×4` Probe Transfer & `2×2` Context × Filter Report (29M)",
        "",
        "## 1. Band Necessity `S0–S7` (`vm_last`, `I_b = Δ(S0) − Δ(S_b)` in pp)",
        "",
        "| Arm | Fixed-`S0` Norm: `C5 / Fin / EMA / Rnd` (`I_Fin` / `I_EMA`) | Renorm: `C5 / Fin / EMA / Rnd` (`I_Fin` / `I_EMA`) |",
        "|---|---|---|",
    ]
    for arm in payload["s0_s7_fixed_s0_norm"]:
        f = payload["s0_s7_fixed_s0_norm"][arm]["valid_mean_last"]
        rn = payload["s0_s7_renorm"][arm]["valid_mean_last"]
        if arm == "S0_intact":
            if_str = "ref"
            ir_str = "ref"
        else:
            if_d = payload["I_b_summary"]["s0_s7_fixed_s0_norm"][arm]
            ir_d = payload["I_b_summary"]["s0_s7_renorm"][arm]
            if_str = f"`{if_d['final_student']:+.2f}` / `{if_d['final_ema']:+.2f}`"
            ir_str = f"`{ir_d['final_student']:+.2f}` / `{ir_d['final_ema']:+.2f}`"
        lines.append(
            f"| `{arm}` | {f['models']['c5']['ba_cv']*100:.2f}/{f['models']['final_student']['ba_cv']*100:.2f}/{f['models']['final_ema']['ba_cv']*100:.2f}/{f['random_mean_cv']*100:.2f} ({if_str}) | "
            f"{rn['models']['c5']['ba_cv']*100:.2f}/{rn['models']['final_student']['ba_cv']*100:.2f}/{rn['models']['final_ema']['ba_cv']*100:.2f}/{rn['random_mean_cv']*100:.2f} ({ir_str}) |"
        )
    lines.extend(["", "## 2. `4×4` Cross-Preprocessing Linear Probe Transfer (`Final Student`, `vm_last`, `C=1.0`)", "", "| Train \\ Test | `Native` | `Slow` | `Clean` | `MI` |", "|---|---:|---:|---:|---:|"])
    m_fin = payload["cross_preproc_transfer_4x4"]["valid_mean_last"]["final_student"]
    for pr in ("Native", "Slow", "Clean", "MI"):
        lines.append(f"| **`{pr}`** | {m_fin[pr]['Native']:.2f}% | {m_fin[pr]['Slow']:.2f}% | {m_fin[pr]['Clean']:.2f}% | {m_fin[pr]['MI']:.2f}% |")
    lines.extend(["", "## 3. `2×2` Context × Filter Disentanglement (`vm_last` & Overlap 384-Token CKA)", "", "| Condition | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_Final` |", "|---|---:|---:|---:|---:|---:|"])
    for tag, d in payload["context_filter_2x2"].items():
        vl = d["valid_mean_last"]
        lines.append(f"| `{tag}` | {vl['models']['c5']['ba_cv']*100:.2f}% | {vl['models']['final_student']['ba_cv']*100:.2f}% | {vl['models']['final_ema']['ba_cv']*100:.2f}% | {vl['random_mean_cv']*100:.2f}% | {vl['vs_random']['final_student']['delta_cv_pp']:+.2f} |")
    lines.extend(["", "| Pair (384 overlap tok) | `Rnd(42)` `b5`/`last` | `C5` `b5`/`last` | `Final` `b5`/`last` | `EMA` `b5`/`last` |", "|---|---|---|---|---|"])
    for pk, pd in payload["context_filter_overlap_cka_384"].items():
        lines.append(
            f"| `{pk}` | {pd['random_42']['block_5']['cka_384']:.3f}/{pd['random_42']['final_norm']['cka_384']:.3f} | "
            f"{pd['c5']['block_5']['cka_384']:.3f}/{pd['c5']['final_norm']['cka_384']:.3f} | "
            f"{pd['final_student']['block_5']['cka_384']:.3f}/{pd['final_student']['final_norm']['cka_384']:.3f} | "
            f"{pd['final_ema']['block_5']['cka_384']:.3f}/{pd['final_ema']['final_norm']['cka_384']:.3f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[phase3] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
