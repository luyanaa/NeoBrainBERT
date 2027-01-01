#!/usr/bin/env python3
"""Phase 4: 29M Pretraining Trajectory Across 11 Deduplicated Checkpoints.

Checkpoints (11 deduplicated nodes):
  T29_000000M (Init, step 0), T29F_000010M..T29F_002000M (7 fresh milestones),
  C5 (step 19,872), T29_005000M (step 25,500), Final (step 38,837).

X-axes recorded for every checkpoint:
  step, fresh_valid_tokens, cum_valid_tokens, mean_exposure (= cum / fresh).

9 Metrics per checkpoint (EEGMMIDB legacy_21_dev, 940 shared trials):
  1. Native vm_last Delta_BA (vs 3-seed Random)
  2. Native lat_mid Delta_BA (vs 3-seed Random)
  3. Slow (0.5-4 Hz) vm_last Delta_BA
  4. Clean (4-40 Hz, drop 1s) vm_last Delta_BA
  5. Native vs Epoch-SOS pooled CKA (stem / mid / last)
  6. Native vs Slow pooled CKA (stem / mid / last)
  7. Spatial High/Low frequency gain ratio (Laplacian eigenmodes, CPU mechanism_diag)
  8. Spatial mixing effective radius r_eff (mm) & self/other ratio (CPU mechanism_diag)
  9. 64->19ch montage robustness (CAR64->drop19 & drop19->CAR19 pooled cos / CKA on 42 trials)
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
from neobert.eeg.mechanism_diag import spatial_frequency_response, spatial_mixing_matrix
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from neobert.eeg.preprocess import preprocess_native_recording, slice_native_epoch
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

PAYLOAD_DIR = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "milestones_29m_trajectory.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "MILESTONES_29M_TRAJECTORY.md"
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def _milestone_specs() -> List[Dict[str, Any]]:
    l1 = PAYLOAD_DIR / "L1"
    specs = [
        {"name": "T29_000000M", "kind": "l1", "dir": l1 / "T29_000000M"},
        {"name": "T29F_000010M", "kind": "l1", "dir": l1 / "T29F_000010M"},
        {"name": "T29F_000030M", "kind": "l1", "dir": l1 / "T29F_000030M"},
        {"name": "T29F_000100M", "kind": "l1", "dir": l1 / "T29F_000100M"},
        {"name": "T29F_000300M", "kind": "l1", "dir": l1 / "T29F_000300M"},
        {"name": "T29F_000500M", "kind": "l1", "dir": l1 / "T29F_000500M"},
        {"name": "T29F_001000M", "kind": "l1", "dir": l1 / "T29F_001000M"},
        {"name": "C5", "kind": "c5", "dir": PAYLOAD_DIR / "C5"},
        {"name": "T29_005000M", "kind": "l1", "dir": l1 / "T29_005000M"},
        {"name": "T29F_002000M", "kind": "l1", "dir": l1 / "T29F_002000M"},
        {"name": "Final", "kind": "l1", "dir": PAYLOAD_DIR / "final_L1"},
    ]
    for sp in specs:
        if sp["kind"] == "c5":
            ts = json.loads((sp["dir"] / "checkpoint" / "trainer_state.json").read_text(encoding="utf-8"))
            step = int(ts.get("step", 19872))
            fresh = int(ts.get("fresh_tokens_total", 0))
            cum = int((ts.get("exposure") or {}).get("valid_tokens", 0))
        else:
            m = json.loads((sp["dir"] / "metrics.json").read_text(encoding="utf-8"))
            step = int(m.get("step", 0))
            fresh = int(m.get("fresh_valid_tokens", 0))
            cum = int(m.get("valid_tokens") or (m.get("exposure_summary") or {}).get("valid_tokens") or 0)
        sp["step"] = step
        sp["fresh_valid_tokens"] = fresh
        sp["cum_valid_tokens"] = cum
        sp["mean_exposure"] = float(cum / fresh) if fresh > 0 else 0.0
    # Order chronologically by step and ensure deduplication
    specs.sort(key=lambda x: x["step"])
    assert len({s["step"] for s in specs}) == len(specs), "Duplicate step detected in milestone list!"
    return specs


def _make_coords(ch_names: Sequence[str], n: int, n_patches: int) -> np.ndarray:
    c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
    c_one[..., 3] = centres[:, None]
    return np.repeat(c_one.numpy()[None, ...], n, axis=0).astype(np.float32)


def _eval_cv(feats: np.ndarray, y: np.ndarray, subjs: Sequence[str], splits, seed: int = 42) -> Dict[str, float]:
    sub_arr = np.asarray(subjs)
    x_all = np.asarray(feats, dtype=np.float64)
    oof = np.full(len(y), -1, dtype=np.int64)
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
            oof[te] = LogisticRegression(penalty="l2", C=best_c, solver="lbfgs", max_iter=1000, random_state=seed + f_idx).fit(xs_tr, y_tr).predict(sc.transform(x_all[te]))
    return {str(s): float(balanced_accuracy_score(y[sub_arr == s], oof[sub_arr == s])) for s in sorted(set(sub_arr.tolist()))}


LAYER_TAP_NAMES: Tuple[str, ...] = ("stem",) + tuple(f"block_{i}" for i in range(12)) + ("final_norm",)


def _extract_all_layers(
    model: torch.nn.Module,
    p: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    want_lat: bool = False,
) -> Dict[str, Any]:
    """Capture all 14 taps (stem, block_0..11, final_norm) in a single forward pass."""
    n = p.shape[0]
    h = int(model.config.hidden_size)
    vm = {name: np.empty((n, h), dtype=np.float32) for name in LAYER_TAP_NAMES}
    lat = {name: np.empty((n, 4 * h), dtype=np.float32) for name in LAYER_TAP_NAMES} if want_lat else None
    cap: Dict[str, torch.Tensor] = {}
    hh = model.stem.register_forward_hook(lambda _m, _i, o: cap.__setitem__("stem", o.detach()))
    try:
        with torch.inference_mode():
            for start in range(0, n, 8):
                end = min(n, start + 8)
                bp = torch.from_numpy(p[start:end]).to(dev)
                bc = torch.from_numpy(c[start:end]).to(dev)
                bv = torch.from_numpy(v[start:end]).to(dev)
                bs, t_n, c_n, pl = bp.shape
                st = model(
                    bp.reshape(bs, t_n * c_n, pl),
                    bc.reshape(bs, t_n * c_n, 4),
                    mask=None,
                    valid=bv.reshape(bs, t_n * c_n),
                    grid=(t_n, c_n),
                )
                assert len(st) == 13, f"Expected 13 states (12 blocks + final_norm), got {len(st)}"
                taps = (cap["stem"],) + tuple(st)
                for name, ten in zip(LAYER_TAP_NAMES, taps):
                    vm[name][start:end] = _pool_state(ten, bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                    if lat is not None:
                        lat[name][start:end] = _pool_state(ten, bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
                del st
    finally:
        hh.remove()
    return {"valid_mean": vm, "lateralized": lat}


def _extract_pooled(model: torch.nn.Module, p: np.ndarray, c: np.ndarray, v: np.ndarray, ch_names: Sequence[str], dev: torch.device, want_lat: bool = False):
    n = p.shape[0]
    h = int(model.config.hidden_size)
    stem_p = np.empty((n, h), dtype=np.float32)
    mid_p = np.empty((n, h), dtype=np.float32)
    last_p = np.empty((n, h), dtype=np.float32)
    lat_m = np.empty((n, 4 * h), dtype=np.float32) if want_lat else None
    cap: Dict[str, torch.Tensor] = {}
    hh = model.stem.register_forward_hook(lambda _m, _i, o: cap.__setitem__("stem", o.detach()))
    try:
        with torch.inference_mode():
            for start in range(0, n, 8):
                end = min(n, start + 8)
                bp, bc, bv = torch.from_numpy(p[start:end]).to(dev), torch.from_numpy(c[start:end]).to(dev), torch.from_numpy(v[start:end]).to(dev)
                bs, t_n, c_n, pl = bp.shape
                st = model(bp.reshape(bs, t_n * c_n, pl), bc.reshape(bs, t_n * c_n, 4), mask=None, valid=bv.reshape(bs, t_n * c_n), grid=(t_n, c_n))
                stem_p[start:end] = _pool_state(cap["stem"], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                mid_p[start:end] = _pool_state(st[5], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                last_p[start:end] = _pool_state(st[12], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
                if want_lat and lat_m is not None:
                    lat_m[start:end] = _pool_state(st[5], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
                del st
    finally:
        hh.remove()
    return {"stem": stem_p, "mid": mid_p, "last": last_p, "lat_mid": lat_m}


def _cos_pooled(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _montage42(model, p64, c64, v64, p19_recar, v19_recar, keep, dev) -> Dict[str, float]:
    c19 = c64[:, :, keep, :].copy()
    p19_car64 = p64[:, :, keep, :].copy()
    v19_car64 = v64[:, :, keep].copy()

    def _run_last(pp, cc, vv):
        with torch.inference_mode():
            bs, t_n, c_n, pl = pp.shape
            st = model(
                torch.from_numpy(pp).to(dev).reshape(bs, t_n * c_n, pl),
                torch.from_numpy(cc).to(dev).reshape(bs, t_n * c_n, 4),
                mask=None,
                valid=torch.from_numpy(vv).to(dev).reshape(bs, t_n * c_n),
                grid=(t_n, c_n),
            )
            arr = st[12].float().cpu().numpy().reshape(bs, t_n, c_n, -1)
            vf = vv.astype(np.float32)[..., None]
            return (arr * vf).sum((1, 2)) / np.maximum(vf.sum((1, 2)), 1.0)

    r_pool = _run_last(p64, c64, v64)
    a1 = _run_last(p19_car64, c19, v19_car64)
    a2 = _run_last(p19_recar, c19, v19_recar)
    return {
        "car64_drop19_cos": _cos_pooled(r_pool, a1),
        "car64_drop19_cka": _linear_cka(r_pool, a1),
        "drop19_car19_cos": _cos_pooled(r_pool, a2),
        "drop19_car19_cka": _linear_cka(r_pool, a2),
    }


def _load_spec_model(sp: Dict[str, Any], cfg, dev: torch.device) -> torch.nn.Module:
    if sp["kind"] == "c5":
        return _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    return _disable_sparse(load_l1_trunk(sp["dir"], component="student", device=dev)[0])


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    specs = _milestone_specs()
    print(f"[milestones] {len(specs)} deduplicated checkpoints:", [(s["name"], s["step"], s["fresh_valid_tokens"], s["cum_valid_tokens"]) for s in specs], flush=True)

    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    ds_raw = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
    v1_to_v2, _ = _align_trials(rows_v1, ds_raw)
    ch_names = list(ds_raw.channel_names)
    y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
    splits = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
    trace_idx = _select_trace_subset(rows_v1)

    # Prebuild 4 protocol inputs on 940 shared trials
    def _load_p(pmode, cf, n_pat):
        dp = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode=pmode, confound_filter=cf, download=False)
        pp = np.stack([_to_patches(dp.signals_uv[i], n_pat * 128, 128) for i in range(len(dp))], axis=0).astype(np.float32)[v1_to_v2]
        cc = _make_coords(ch_names, len(rows_v1), n_pat)
        vv = np.repeat(dp.metadata["channel_valid"][:, None, :], n_pat, axis=1).astype(bool)[v1_to_v2]
        return pp, cc, vv

    p_nat, c8, v_nat = _load_p("native_p2", "none", 8)
    p_slow, _, v_slow = _load_p("native_p5_slow", "none", 8)
    p_cln, c6, v_cln = _load_p("native_p2", "bakas2025", 6)

    # P1 Epoch-SOS for Native/SOS CKA
    p_sos = np.empty_like(p_nat)
    v_sos = np.empty_like(v_nat)
    for i, i2 in enumerate(v1_to_v2):
        sig = np.asarray(ds_raw.signals_uv[i2], dtype=np.float32)
        qc = preprocess_native_recording(sig, float(ds_raw.sfreq), "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0), window_seconds=4.0)
        ep, cv, _ = slice_native_epoch(qc, float(ds_raw.sfreq), 0, 640, drop_initial_sec=0.0, qc_window_seconds=4.0)
        p_sos[i] = _to_patches(ep, 1024, 128)
        v_sos[i] = np.broadcast_to(cv[None, :], (8, 64)).copy()

    # Montage 42-trial inputs
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    clean_names = [n.rstrip(".").upper() for n in ch_names]
    keep = [clean_names.index(ch) for ch in STD_19 if ch in clean_names]
    p64_42 = p_nat[trace_idx]
    c64_42 = c8[trace_idx]
    v64_42 = v_nat[trace_idx]
    p19_rc = np.empty((len(trace_idx), 8, 19, 128), dtype=np.float32)
    v19_rc = np.empty((len(trace_idx), 8, 19), dtype=bool)
    rc_cache = {}
    for oi, ri in enumerate(trace_idx):
        r = rows_v1[ri]
        sr = (int(r["subject"]), int(r["run"]))
        if sr not in rc_cache:
            raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, sr[0], sr[1])))
            sf = float(raw.info["sfreq"])
            duv = (raw.get_data() * 1e6).astype(np.float32)
            rc_cache[sr] = (sf, preprocess_native_recording(duv[keep], sf, "average", window_seconds=15.0, allow_sparse=False))
        sf, qc19 = rc_cache[sr]
        ep19, cv19, _ = slice_native_epoch(qc19, sf, int(r["native_start_sample"]), 640)
        p19_rc[oi] = _to_patches(ep19)
        v19_rc[oi] = np.broadcast_to(cv19[None, :], (8, 19)).copy()

    # 3-seed Random baseline
    tmpl = _load_spec_model(specs[-1], cfg, dev)
    rnd_sba: Dict[str, Dict[str, float]] = {}
    rnd_store: Dict[str, List[Dict[str, float]]] = {k: [] for k in ("nat_vm_last", "nat_lat_mid", "slow_vm_last", "cln_vm_last")}
    for s in (42, 43, 44):
        rm = _disable_sparse(make_random_init_reference(tmpl, seed=s).to(dev))
        fn = _extract_pooled(rm, p_nat, c8, v_nat, ch_names, dev, want_lat=True)
        fs = _extract_pooled(rm, p_slow, c8, v_slow, ch_names, dev)
        fc = _extract_pooled(rm, p_cln, c6, v_cln, ch_names, dev)
        rnd_store["nat_vm_last"].append(_eval_cv(fn["last"], y_940, subjs_940, splits, seed=s))
        rnd_store["nat_lat_mid"].append(_eval_cv(fn["lat_mid"], y_940, subjs_940, splits, seed=s))
        rnd_store["slow_vm_last"].append(_eval_cv(fs["last"], y_940, subjs_940, splits, seed=s))
        rnd_store["cln_vm_last"].append(_eval_cv(fc["last"], y_940, subjs_940, splits, seed=s))
        del rm
    del tmpl
    for k, lst in rnd_store.items():
        rnd_sba[k] = aggregate_subject_scores(lst)

    # Compact CPU probe tensors for Spatial High/Low & r_eff (2 windows, T=2 patches for speed)
    cpu_p = torch.from_numpy(p_nat[trace_idx[:2], :2]).float()
    cpu_c = torch.from_numpy(c8[trace_idx[:2], :2]).float()
    cpu_v = torch.from_numpy(v_nat[trace_idx[:2], :2]).bool()

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-29m-milestones-trajectory/1",
        "random_baseline_ba": {k: float(np.mean(list(v.values()))) for k, v in rnd_sba.items()},
        "spatial_diag_config": {"device": "cpu", "n_windows": 2, "n_patches": 2, "k_nn": 6, "max_modes": 16},
        "milestones": [],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    for sp in specs:
        tm = time.perf_counter()
        mod = _load_spec_model(sp, cfg, dev)
        fn = _extract_pooled(mod, p_nat, c8, v_nat, ch_names, dev, want_lat=True)
        fs = _extract_pooled(mod, p_slow, c8, v_slow, ch_names, dev)
        fc = _extract_pooled(mod, p_cln, c6, v_cln, ch_names, dev)
        f_sos = _extract_pooled(mod, p_sos, c8, v_sos, ch_names, dev)
        m42 = _montage42(mod, p64_42, c64_42, v64_42, p19_rc, v19_rc, keep, dev)

        # CPU mechanism diagnostics (Spatial High/Low & r_eff)
        mod_cpu = mod.to("cpu")
        sfr = spatial_frequency_response(mod_cpu, cpu_p, cpu_c, cpu_v, k_nn=6, max_modes=16, max_windows=2)
        smm = spatial_mixing_matrix(mod_cpu, cpu_p, cpu_c, cpu_v, channel_names=ch_names, max_windows=2)
        del mod_cpu, mod
        gc.collect()

        snvl = _eval_cv(fn["last"], y_940, subjs_940, splits)
        snlm = _eval_cv(fn["lat_mid"], y_940, subjs_940, splits)
        ssvl = _eval_cv(fs["last"], y_940, subjs_940, splits)
        scvl = _eval_cv(fc["last"], y_940, subjs_940, splits)

        row = {
            "name": sp["name"],
            "step": sp["step"],
            "fresh_valid_tokens": sp["fresh_valid_tokens"],
            "cum_valid_tokens": sp["cum_valid_tokens"],
            "mean_exposure": round(sp["mean_exposure"], 4),
            "ba_pct": {
                "nat_vm_last": float(np.mean(list(snvl.values())) * 100.0),
                "nat_lat_mid": float(np.mean(list(snlm.values())) * 100.0),
                "slow_vm_last": float(np.mean(list(ssvl.values())) * 100.0),
                "cln_vm_last": float(np.mean(list(scvl.values())) * 100.0),
            },
            "delta_vs_random_pp": {
                "nat_vm_last": float(paired_subject_bootstrap(snvl, rnd_sba["nat_vm_last"])["delta"] * 100.0),
                "nat_lat_mid": float(paired_subject_bootstrap(snlm, rnd_sba["nat_lat_mid"])["delta"] * 100.0),
                "slow_vm_last": float(paired_subject_bootstrap(ssvl, rnd_sba["slow_vm_last"])["delta"] * 100.0),
                "cln_vm_last": float(paired_subject_bootstrap(scvl, rnd_sba["cln_vm_last"])["delta"] * 100.0),
            },
            "cka_native_vs_sos": {dk: _linear_cka(fn[dk], f_sos[dk]) for dk in ("stem", "mid", "last")},
            "cka_native_vs_slow": {dk: _linear_cka(fn[dk], fs[dk]) for dk in ("stem", "mid", "last")},
            "spatial_high_to_low": sfr["final_depth_summary"]["high_to_low_ratio"],
            "r_eff_mm": smm["effective_mixing_radius_mm"],
            "self_to_other_ratio": smm["self_to_other_ratio"],
            "montage_64_to_19": m42,
        }
        payload["milestones"].append(row)
        print(
            f"[ms] {sp['name']:12s} step={sp['step']:5d} fresh={sp['fresh_valid_tokens']/1e6:6.1f}M cum={sp['cum_valid_tokens']/1e6:6.1f}M ({time.perf_counter()-tm:4.1f}s) | "
            f"ΔNatVL={row['delta_vs_random_pp']['nat_vm_last']:+5.2f} ΔNatLM={row['delta_vs_random_pp']['nat_lat_mid']:+5.2f} "
            f"ΔSlow={row['delta_vs_random_pp']['slow_vm_last']:+5.2f} ΔCln={row['delta_vs_random_pp']['cln_vm_last']:+5.2f} | "
            f"CKA(N/S)={row['cka_native_vs_sos']['last']:.3f} H/L={row['spatial_high_to_low']:.3f} r_eff={row['r_eff_mm']:.1f}mm",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # 14-tap per-layer frozen probe sweep (Random(3), C5, Final across Native/Slow/Clean)
    print("[layer-sweep] running 14-tap frozen probe sweep on Random(3), C5, Final...", flush=True)
    tl = time.perf_counter()
    proto_defs = (
        ("native", p_nat, c8, v_nat, True),
        ("slow", p_slow, c8, v_slow, False),
        ("clean", p_cln, c6, v_cln, False),
    )
    rnd_layer_store: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        "native_vm": {t: [] for t in LAYER_TAP_NAMES},
        "native_lat": {t: [] for t in LAYER_TAP_NAMES},
        "slow_vm": {t: [] for t in LAYER_TAP_NAMES},
        "clean_vm": {t: [] for t in LAYER_TAP_NAMES},
    }
    tmpl = _load_spec_model(specs[-1], cfg, dev)
    for s in (42, 43, 44):
        rm = _disable_sparse(make_random_init_reference(tmpl, seed=s).to(dev))
        for ptag, pp, cc, vv, wlat in proto_defs:
            al = _extract_all_layers(rm, pp, cc, vv, ch_names, dev, want_lat=wlat)
            for tname in LAYER_TAP_NAMES:
                rnd_layer_store[f"{ptag}_vm"][tname].append(_eval_cv(al["valid_mean"][tname], y_940, subjs_940, splits, seed=s))
                if wlat and al["lateralized"] is not None:
                    rnd_layer_store["native_lat"][tname].append(_eval_cv(al["lateralized"][tname], y_940, subjs_940, splits, seed=s))
        del rm
    del tmpl
    gc.collect()
    rnd_layer_agg = {k: {t: aggregate_subject_scores(v) for t, v in d.items()} for k, d in rnd_layer_store.items()}

    layer_sweep: Dict[str, Any] = {
        "taps": list(LAYER_TAP_NAMES),
        "random_mean_ba_pct": {k: {t: float(np.mean(list(v.values())) * 100.0) for t, v in d.items()} for k, d in rnd_layer_agg.items()},
        "models": {},
    }
    for sp in specs:
        if sp["name"] not in ("C5", "Final"):
            continue
        mod = _load_spec_model(sp, cfg, dev)
        m_out: Dict[str, Any] = {}
        for ptag, pp, cc, vv, wlat in proto_defs:
            al = _extract_all_layers(mod, pp, cc, vv, ch_names, dev, want_lat=wlat)
            vm_ba, vm_d = {}, {}
            lat_ba, lat_d = {}, {}
            for tname in LAYER_TAP_NAMES:
                sba = _eval_cv(al["valid_mean"][tname], y_940, subjs_940, splits)
                vm_ba[tname] = float(np.mean(list(sba.values())) * 100.0)
                vm_d[tname] = float(paired_subject_bootstrap(sba, rnd_layer_agg[f"{ptag}_vm"][tname])["delta"] * 100.0)
                if wlat and al["lateralized"] is not None:
                    lba = _eval_cv(al["lateralized"][tname], y_940, subjs_940, splits)
                    lat_ba[tname] = float(np.mean(list(lba.values())) * 100.0)
                    lat_d[tname] = float(paired_subject_bootstrap(lba, rnd_layer_agg["native_lat"][tname])["delta"] * 100.0)
            m_out[f"{ptag}_vm"] = {"ba_pct": vm_ba, "delta_pp": vm_d}
            if wlat:
                m_out["native_lat"] = {"ba_pct": lat_ba, "delta_pp": lat_d}
        layer_sweep["models"][sp["name"]] = m_out
        del mod
        gc.collect()
    payload["per_layer_probe_sweep"] = layer_sweep
    print(f"[layer-sweep] completed in {time.perf_counter()-tl:.1f}s", flush=True)

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 29M Pretraining Trajectory Across 11 Deduplicated Checkpoints",
        "",
        "| Checkpoint | Step | Fresh (M) | Cum (M) | Exp | `ΔNat vm_last` | `ΔNat lat_mid` | `ΔSlow vm_last` | `ΔClean vm_last` | `CKA N/SOS` (`mid`/`last`) | `CKA N/Slow` (`last`) | `H/L` | `r_eff` (mm) | `64→19` (`CAR64`/`CAR19` cos) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in payload["milestones"]:
        d = r["delta_vs_random_pp"]
        m = r["montage_64_to_19"]
        lines.append(
            f"| `{r['name']}` | {r['step']} | {r['fresh_valid_tokens']/1e6:.1f} | {r['cum_valid_tokens']/1e6:.1f} | {r['mean_exposure']:.2f}× | "
            f"{d['nat_vm_last']:+.2f} | {d['nat_lat_mid']:+.2f} | {d['slow_vm_last']:+.2f} | {d['cln_vm_last']:+.2f} | "
            f"{r['cka_native_vs_sos']['mid']:.3f}/{r['cka_native_vs_sos']['last']:.3f} | {r['cka_native_vs_slow']['last']:.3f} | "
            f"{r['spatial_high_to_low']:.3f} | {r['r_eff_mm']:.1f} | {m['car64_drop19_cos']:.3f}/{m['drop19_car19_cos']:.3f} |"
        )
    lines.extend([
        "",
        "## Per-Layer Frozen Probe Sweep (14 Taps: `stem`, `block_0..11`, `final_norm`)",
        "",
        "| Tap | `C5 Nat vm` (`Δ`) | `Fin Nat vm` (`Δ`) | `C5 Nat lat` (`Δ`) | `Fin Nat lat` (`Δ`) | `C5 Slow vm` (`Δ`) | `Fin Slow vm` (`Δ`) | `C5 Clean vm` (`Δ`) | `Fin Clean vm` (`Δ`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    c5m = layer_sweep["models"]["C5"]
    fnm = layer_sweep["models"]["Final"]
    for tname in LAYER_TAP_NAMES:
        lines.append(
            f"| `{tname}` | "
            f"{c5m['native_vm']['ba_pct'][tname]:.2f}% ({c5m['native_vm']['delta_pp'][tname]:+.2f}) | "
            f"{fnm['native_vm']['ba_pct'][tname]:.2f}% ({fnm['native_vm']['delta_pp'][tname]:+.2f}) | "
            f"{c5m['native_lat']['ba_pct'][tname]:.2f}% ({c5m['native_lat']['delta_pp'][tname]:+.2f}) | "
            f"{fnm['native_lat']['ba_pct'][tname]:.2f}% ({fnm['native_lat']['delta_pp'][tname]:+.2f}) | "
            f"{c5m['slow_vm']['ba_pct'][tname]:.2f}% ({c5m['slow_vm']['delta_pp'][tname]:+.2f}) | "
            f"{fnm['slow_vm']['ba_pct'][tname]:.2f}% ({fnm['slow_vm']['delta_pp'][tname]:+.2f}) | "
            f"{c5m['clean_vm']['ba_pct'][tname]:.2f}% ({c5m['clean_vm']['delta_pp'][tname]:+.2f}) | "
            f"{fnm['clean_vm']['ba_pct'][tname]:.2f}% ({fnm['clean_vm']['delta_pp'][tname]:+.2f}) |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[milestones] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
