#!/usr/bin/env python3
"""Causal preprocessing breakdowns on EEGMMIDB legacy_21_dev (940 shared trials):
1. 2x2 SOS Factorial: {Recording, Epoch} x {DoubleSOS, SingleSOS}
   (per-patch cosine t=0..7 vs Rec_DoubleSOS + BA & Delta-BA vs 3-seed Random).
2. Fixed-length FFT bin intervention F0/F1/F2/F3:
   F0: N=640 original fft_filter (keeps k=2, 0.500000 Hz)
   F1: N=640 zero k=2 (+-0.500000 Hz)
   F2: N=641 original fft_filter (zeroes k=2, 0.499220 Hz)
   F3: N=641 force-keep k=2 (+-0.499220 Hz)
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mne
import numpy as np
import torch
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.data import coords_from_names, fft_filter, resample_signal
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.schema import subject_grouped_kfold_splits
from neobert.eeg.eval_suite.stats import aggregate_subject_scores, paired_subject_bootstrap
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone, _pool_state, load_l1_trunk
from neobert.eeg.preprocess import (
    preprocess_continuous_recording,
    preprocess_native_recording,
    slice_continuous_epoch,
    slice_native_epoch,
)
from neobert.eeg.probe import fit_sklearn_linear_probe
from scripts.ablation_5m.audit_stage3_v1_v2 import (
    PROTO_DIR,
    _align_trials,
    _disable_sparse,
    _load_c5_model,
    _load_configs,
    _read_v1_raw_epochs,
    _to_patches,
)
from scripts.run_eegmmidb_ablation import _eegbci_run_path, _read_and_standardize_raw

BUNDLE_DIR = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "final_l1"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "causal_preproc_breakdown.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "CAUSAL_PREPROC_BREAKDOWN.md"
READOUTS = ("valid_mean_mid", "valid_mean_last", "lateralized_mid")


def _per_subj_ba(y_true: np.ndarray, y_pred: np.ndarray, subjs: Sequence[str]) -> Dict[str, float]:
    arr = np.asarray(subjs)
    return {str(s): float(balanced_accuracy_score(y_true[arr == s], y_pred[arr == s])) for s in sorted(set(arr.tolist()))}


def _eval_cv_and_c1(feats: np.ndarray, y: np.ndarray, subjs: Sequence[str], splits: List[Tuple[np.ndarray, np.ndarray]], seed: int = 42):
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
                oof_c1[te] = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=1000, random_state=seed).fit(xs_tr, y_tr).predict(xs_te)
    return _per_subj_ba(y, oof_cv, subjs), _per_subj_ba(y, oof_c1, subjs)


def _extract_readouts(model: torch.nn.Module, patches: np.ndarray, coords: np.ndarray, valid: np.ndarray, ch_names: Sequence[str], dev: torch.device) -> Dict[str, np.ndarray]:
    n = patches.shape[0]
    h = int(model.config.hidden_size)
    out = {
        "valid_mean_mid": np.empty((n, h), dtype=np.float32),
        "valid_mean_last": np.empty((n, h), dtype=np.float32),
        "lateralized_mid": np.empty((n, 4 * h), dtype=np.float32),
    }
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
            out["valid_mean_mid"][start:end] = _pool_state(states[5], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            out["valid_mean_last"][start:end] = _pool_state(states[12], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            out["lateralized_mid"][start:end] = _pool_state(states[5], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
            del states
    return out


def _make_coords(ch_names: Sequence[str], n: int, n_patches: int = 8) -> np.ndarray:
    c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
    c_one[..., 3] = centres[:, None]
    return np.repeat(c_one.numpy()[None, ...], n, axis=0).astype(np.float32)


def _fft_bin_custom(sig_uv: np.ndarray, sfreq: float, k2_mode: str) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(sig_uv, dtype=np.float32))
    length = t.shape[-1]
    freqs = torch.fft.rfftfreq(length, d=1.0 / sfreq)
    mask = (freqs >= 0.5) & (freqs <= 45.0)
    mask &= ~((freqs >= 49.0) & (freqs <= 51.0))
    mask &= ~((freqs >= 59.0) & (freqs <= 61.0))
    if k2_mode == "zero_k2":
        mask[2] = False
    elif k2_mode == "keep_k2":
        mask[2] = True
    spec = torch.fft.rfft(t, dim=-1) * mask.to(torch.complex64)
    filt = torch.fft.irfft(spec, n=length, dim=-1)
    filt = filt - filt.mean(dim=0, keepdim=True)
    rs = resample_signal(filt, sfreq, 256.0)
    med = rs.median(dim=-1, keepdim=True).values
    q1 = torch.quantile(rs, 0.25, dim=-1, keepdim=True)
    q3 = torch.quantile(rs, 0.75, dim=-1, keepdim=True)
    norm = ((rs - med) / (q3 - q1).clamp_min(1e-6)).clamp(-10.0, 10.0)
    return _to_patches(norm.numpy(), 1024, 128)


def _eval_models_on_input(models: Dict[str, torch.nn.Module], patches: np.ndarray, coords: np.ndarray, valid: np.ndarray,
                          ch_names: Sequence[str], y: np.ndarray, subjs: Sequence[str],
                          splits: List[Tuple[np.ndarray, np.ndarray]], dev: torch.device) -> Dict[str, Any]:
    res: Dict[str, Any] = {r: {"models": {}, "vs_random": {}} for r in READOUTS}
    sba_store: Dict[str, Dict[str, Tuple[Dict[str, float], Dict[str, float]]]] = {r: {} for r in READOUTS}
    for mname, mod in models.items():
        feats = _extract_readouts(mod, patches, coords, valid, ch_names, dev)
        seed = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
        for r in READOUTS:
            s_cv, s_c1 = _eval_cv_and_c1(feats[r], y, subjs, splits, seed=seed)
            sba_store[r][mname] = (s_cv, s_c1)
            res[r]["models"][mname] = {
                "ba_cv": float(np.mean(list(s_cv.values()))),
                "ba_c1": float(np.mean(list(s_c1.values()))),
            }
    rkeys = [k for k in models if k.startswith("random_")]
    for r in READOUTS:
        rnd_cv = aggregate_subject_scores([sba_store[r][k][0] for k in rkeys])
        rnd_c1 = aggregate_subject_scores([sba_store[r][k][1] for k in rkeys])
        res[r]["random_mean_cv"] = float(np.mean(list(rnd_cv.values())))
        res[r]["random_mean_c1"] = float(np.mean(list(rnd_c1.values())))
        for mname in models:
            if mname.startswith("random_"):
                continue
            bc = paired_subject_bootstrap(sba_store[r][mname][0], rnd_cv)
            b1 = paired_subject_bootstrap(sba_store[r][mname][1], rnd_c1)
            res[r]["vs_random"][mname] = {
                "delta_cv_pp": float(bc["delta"] * 100.0), "p_cv": float(bc["p_value"]),
                "delta_c1_pp": float(b1["delta"] * 100.0), "p_c1": float(b1["p_value"]),
            }
    return res


def _build_sos_2x2(rows_v1: List[dict], ds_v2, v1_to_v2: List[int]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    # Build continuous results per (subject, run)
    n = len(rows_v1)
    out = {k: (np.empty((n, 8, 64, 128), dtype=np.float32), np.empty((n, 8, 64), dtype=bool))
           for k in ("Rec_DoubleSOS", "Epoch_DoubleSOS", "Rec_SingleSOS", "Epoch_SingleSOS")}
    by_sr: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(rows_v1):
        by_sr.setdefault((int(r["subject"]), int(r["run"])), []).append(i)
    for (subj, run), idxs in sorted(by_sr.items()):
        raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
        sfreq = float(raw.info["sfreq"])
        data_uv = (raw.get_data() * 1e6).astype(np.float32)
        qc_rec_dbl = preprocess_native_recording(data_uv, sfreq, "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0), window_seconds=15.0)
        rc_rec_sng = preprocess_continuous_recording(data_uv, sfreq, "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0))
        for i in idxs:
            onset = int(rows_v1[i]["native_start_sample"])
            ep_raw = np.asarray(ds_v2.signals_uv[v1_to_v2[i]], dtype=np.float32)
            # 1. Rec_DoubleSOS (= P2_native)
            ep1, cv1, _ = slice_native_epoch(qc_rec_dbl, sfreq, onset, 640, drop_initial_sec=0.0)
            out["Rec_DoubleSOS"][0][i] = _to_patches(ep1); out["Rec_DoubleSOS"][1][i] = np.broadcast_to(cv1[None, :], (8, 64)).copy()
            # 2. Epoch_DoubleSOS (= P1_align_v2)
            qc_ep_dbl = preprocess_native_recording(ep_raw, sfreq, "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0), window_seconds=4.0)
            ep2, cv2, _ = slice_native_epoch(qc_ep_dbl, sfreq, 0, 640, drop_initial_sec=0.0, qc_window_seconds=4.0)
            out["Epoch_DoubleSOS"][0][i] = _to_patches(ep2); out["Epoch_DoubleSOS"][1][i] = np.broadcast_to(cv2[None, :], (8, 64)).copy()
            # 3. Rec_SingleSOS
            ep3, cv3, _ = slice_continuous_epoch(rc_rec_sng, data_uv, onset, 640, drop_initial_sec=0.0)
            out["Rec_SingleSOS"][0][i] = _to_patches(ep3); out["Rec_SingleSOS"][1][i] = np.broadcast_to(cv3[None, :], (8, 64)).copy()
            # 4. Epoch_SingleSOS
            rc_ep_sng = preprocess_continuous_recording(ep_raw, sfreq, "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0))
            ep4, cv4, _ = slice_continuous_epoch(rc_ep_sng, ep_raw, 0, 640, drop_initial_sec=0.0)
            out["Epoch_SingleSOS"][0][i] = _to_patches(ep4); out["Epoch_SingleSOS"][1][i] = np.broadcast_to(cv4[None, :], (8, 64)).copy()
    return out


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    c5 = _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    final_stu = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0])
    models_sos = {"c5": c5, "final_student": final_stu}
    for s in (42, 43, 44):
        models_sos[f"random_{s}"] = _disable_sparse(make_random_init_reference(final_stu, seed=s).to(dev))
    models_fft = {k: v for k, v in models_sos.items() if k != "final_student"}

    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    ds_v2 = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
    v1_to_v2, _ = _align_trials(rows_v1, ds_v2)
    ch_names = list(ds_v2.channel_names)
    y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
    splits = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
    coords_v2 = _make_coords(ch_names, len(rows_v1), 8)
    coords_v1 = np.load(PROTO_DIR / "data" / "p0_1" / "coords.npy").astype(np.float32)

    payload: Dict[str, Any] = {"schema": "neobrainbert-causal-preproc-breakdown/1", "sos_2x2": {}, "fft_f0_f3": {}}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # Part 1: 2x2 SOS Factorial
    print("[causal] building 2x2 SOS factorial...", flush=True)
    sos_inputs = _build_sos_2x2(rows_v1, ds_v2, v1_to_v2)
    ref_p = sos_inputs["Rec_DoubleSOS"][0]
    for arm, (pp, vv) in sos_inputs.items():
        patch_cos = []
        for t in range(8):
            a, b = ref_p[:, t].ravel(), pp[:, t].ravel()
            patch_cos.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
        res = _eval_models_on_input(models_sos, pp, coords_v2, vv, ch_names, y_940, subjs_940, splits, dev)
        payload["sos_2x2"][arm] = {"per_patch_cos_vs_rec_double": patch_cos, "eval": res}
        vm_l = res["valid_mean_last"]
        print(
            f"[sos] {arm:16s} | t0={patch_cos[0]:.3f} mid={np.mean(patch_cos[2:6]):.3f} t7={patch_cos[7]:.3f} | "
            f"vm_last C5={vm_l['models']['c5']['ba_cv']*100:.2f}% (d={vm_l['vs_random']['c5']['delta_cv_pp']:+.2f}) "
            f"Fin={vm_l['models']['final_student']['ba_cv']*100:.2f}% Rnd={vm_l['random_mean_cv']*100:.2f}%",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    del sos_inputs
    gc.collect()

    # Part 2: Fixed-Length FFT Bin Intervention F0/F1/F2/F3
    print("[causal] building F0/F1/F2/F3 FFT bin intervention...", flush=True)
    raw641 = _read_v1_raw_epochs(rows_v1, subset_indices=None)
    all_v = np.ones((len(rows_v1), 8, 64), dtype=bool)
    f_specs = [
        ("F0_640_orig_keep_k2", 640, "orig"),
        ("F1_640_zero_k2", 640, "zero_k2"),
        ("F2_641_orig_zero_k2", 641, "orig"),
        ("F3_641_force_keep_k2", 641, "keep_k2"),
    ]
    for fname, n_len, kmode in f_specs:
        pp = np.empty((len(rows_v1), 8, 64, 128), dtype=np.float32)
        for i in range(len(rows_v1)):
            sig = np.asarray(ds_v2.signals_uv[v1_to_v2[i]], dtype=np.float32) if n_len == 640 else raw641[i]
            pp[i] = _fft_bin_custom(sig, float(ds_v2.sfreq), kmode)
        res = _eval_models_on_input(models_fft, pp, coords_v1, all_v, ch_names, y_940, subjs_940, splits, dev)
        payload["fft_f0_f3"][fname] = {"n_len": n_len, "k2_mode": kmode, "eval": res}
        lm = res["lateralized_mid"]
        vl = res["valid_mean_last"]
        print(
            f"[fft] {fname:22s} | vm_last C5={vl['models']['c5']['ba_cv']*100:.2f}% Rnd={vl['random_mean_cv']*100:.2f}% (d={vl['vs_random']['c5']['delta_cv_pp']:+.2f}) | "
            f"lat_mid C5={lm['models']['c5']['ba_cv']*100:.2f}% Rnd={lm['random_mean_cv']*100:.2f}% (d={lm['vs_random']['c5']['delta_cv_pp']:+.2f})",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    del raw641

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Causal Preprocessing Breakdown (`2×2 SOS Factorial` & `F0–F3 FFT Bin Intervention`)",
        "",
        "## 1. 2×2 SOS Factorial (940 Shared Trials)",
        "",
        "| Condition | `t=0` cos | `t=2..5` cos | `t=7` cos | `vm_last` C5 (CV / C=1) | `vm_last` Final (CV / C=1) | `vm_last` Rnd (CV / C=1) | `lat_mid` C5 / Rnd (CV) |",
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for arm, d in payload["sos_2x2"].items():
        pc = d["per_patch_cos_vs_rec_double"]
        vl, lm = d["eval"]["valid_mean_last"], d["eval"]["lateralized_mid"]
        lines.append(
            f"| `{arm}` | {pc[0]:.4f} | {np.mean(pc[2:6]):.4f} | {pc[7]:.4f} | "
            f"{vl['models']['c5']['ba_cv']*100:.2f}% / {vl['models']['c5']['ba_c1']*100:.2f}% | "
            f"{vl['models']['final_student']['ba_cv']*100:.2f}% / {vl['models']['final_student']['ba_c1']*100:.2f}% | "
            f"{vl['random_mean_cv']*100:.2f}% / {vl['random_mean_c1']*100:.2f}% | "
            f"{lm['models']['c5']['ba_cv']*100:.2f}% / {lm['random_mean_cv']*100:.2f}% |"
        )
    lines.extend([
        "",
        "## 2. Fixed-Length FFT Bin Intervention (`F0–F3`, 940 Shared Trials)",
        "",
        "| Arm | `N` | `k=2` (`~0.5 Hz`) | `vm_last` C5 / Rnd / Δ (CV) | `vm_last` C5 / Rnd / Δ (`C=1`) | `lat_mid` C5 / Rnd / Δ (CV) | `lat_mid` C5 / Rnd / Δ (`C=1`) |",
        "|---|---:|---|---|---|---|---|",
    ])
    for fname, d in payload["fft_f0_f3"].items():
        vl, lm = d["eval"]["valid_mean_last"], d["eval"]["lateralized_mid"]
        lines.append(
            f"| `{fname}` | {d['n_len']} | `{d['k2_mode']}` | "
            f"{vl['models']['c5']['ba_cv']*100:.2f}% / {vl['random_mean_cv']*100:.2f}% / {vl['vs_random']['c5']['delta_cv_pp']:+.2f} | "
            f"{vl['models']['c5']['ba_c1']*100:.2f}% / {vl['random_mean_c1']*100:.2f}% / {vl['vs_random']['c5']['delta_c1_pp']:+.2f} | "
            f"{lm['models']['c5']['ba_cv']*100:.2f}% / {lm['random_mean_cv']*100:.2f}% / {lm['vs_random']['c5']['delta_cv_pp']:+.2f} | "
            f"{lm['models']['c5']['ba_c1']*100:.2f}% / {lm['random_mean_c1']*100:.2f}% / {lm['vs_random']['c5']['delta_c1_pp']:+.2f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[causal] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
