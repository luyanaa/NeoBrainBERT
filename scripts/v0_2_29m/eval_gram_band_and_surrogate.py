#!/usr/bin/env python3
"""Equal-bandwidth & phase-randomized surrogate Gram scan (Section 3 diagnostic).

Separates frequency/bandwidth effects from phase-coupling and nonlinear waveform
structure by evaluating ``D2a / D2b / D4 / D5b`` Gram similarity and branch RMS
across:
  - 7 physiological bands: ``slow_0.5_4``, ``theta_4_8``, ``mu_8_13``,
    ``beta_13_30``, ``lgam_30_45``, ``mi_8_30``, ``broad_0.5_45``
  - 4 equal-bandwidth (4 Hz) controls: ``eq4_2_6``, ``eq4_8_12``,
    ``eq4_18_22``, ``eq4_34_38``
  - 3 signal conditions per band:
      ``real``               Filtered continuous EEG recording
      ``surr_indep_phase``   Independent per-channel FFT phase randomization
                             (preserves exact per-channel PSD, destroys
                              cross-channel phase coupling / covariance)
      ``surr_shared_phase``  Prichard-Theiler multivariate shared-phase
                             randomization (preserves BOTH per-channel PSD and
                              linear cross-channel covariance, destroys
                              nonlinear waveforms / transients)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from neobert.eeg.data import coords_from_names
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.neuroatlas_adapter import load_l1_trunk
from neobert.eeg.preprocess import resample_poly_signal
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse
from scripts.ablation_5m.eval_bnci2014_001_matrix import _load_bnci_sessions
from scripts.ablation_5m.eval_covariance_depth_decomp import _extract_d0b_raw_patch_grams
from scripts.v0_2_29m.eval_v0_2_milestone_suite import (
    _free_model,
    _resolve_device,
    _select_stratified_indices,
    extract_gram_depth_profile,
)

BAND_SPECS: Tuple[Tuple[str, float, float], ...] = (
    ("slow_0.5_4", 0.5, 4.0),
    ("theta_4_8", 4.0, 8.0),
    ("mu_8_13", 8.0, 13.0),
    ("beta_13_30", 13.0, 30.0),
    ("lgam_30_45", 30.0, 45.0),
    ("mi_8_30", 8.0, 30.0),
    ("broad_0.5_45", 0.5, 45.0),
    ("eq4_2_6", 2.0, 6.0),
    ("eq4_8_12", 8.0, 12.0),
    ("eq4_18_22", 18.0, 22.0),
    ("eq4_34_38", 34.0, 38.0),
)

DEFAULT_MODELS = (
    "safe_0M=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000000M:student,"
    "v01_500M=checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_000500M:student,"
    "safe_500M_stu=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M:student"
)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def phase_randomize_independent(sig: np.ndarray, seed: int = 42) -> np.ndarray:
    """Independent per-channel FFT phase randomization (preserves PSD, breaks cross-cov)."""
    x = np.asarray(sig, dtype=np.float64)
    c_n, t_n = x.shape
    xf = np.fft.rfft(x, axis=-1)
    rng = np.random.default_rng(int(seed))
    n_f = xf.shape[-1]
    end = n_f - 1 if (t_n % 2 == 0) else n_f
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(c_n, max(0, end - 1)))
    rot = np.ones_like(xf, dtype=np.complex128)
    if end > 1:
        rot[:, 1:end] = np.exp(1j * phases)
    return np.fft.irfft(xf * rot, n=t_n, axis=-1).astype(np.float32)


def phase_randomize_shared(sig: np.ndarray, seed: int = 42) -> np.ndarray:
    """Prichard-Theiler shared-phase randomization (preserves PSD AND cross-channel cov)."""
    x = np.asarray(sig, dtype=np.float64)
    _c_n, t_n = x.shape
    xf = np.fft.rfft(x, axis=-1)
    rng = np.random.default_rng(int(seed))
    n_f = xf.shape[-1]
    end = n_f - 1 if (t_n % 2 == 0) else n_f
    rot = np.ones((1, n_f), dtype=np.complex128)
    if end > 1:
        rot[0, 1:end] = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=end - 1))
    return np.fft.irfft(xf * rot, n=t_n, axis=-1).astype(np.float32)


def _sos_band(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def _make_coords(ch_names: Sequence[str], n: int, n_patches: int = 8) -> np.ndarray:
    c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
    c_one[..., 3] = centres[:, None]
    return np.repeat(c_one.numpy()[None, ...], n, axis=0).astype(np.float32)


def _parse_model_specs(raw: str) -> List[Tuple[str, Path, str]]:
    specs: List[Tuple[str, Path, str]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, rhs = item.split("=", 1)
        bdir_s, comp = rhs.split(":", 1)
        specs.append((name.strip(), Path(bdir_s.strip()), comp.strip()))
    return specs


def _build_band_surrogate_cache(
    sess_records,
    *,
    max_trials: int = 288,
    skip_surrogates: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    # Collect trial metadata and pick a single locked stratified index set across all bands.
    run_meta: List[Tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]] = []
    all_subjs: List[str] = []
    all_labels: List[int] = []
    raw_idx_map: List[Tuple[int, int]] = []
    for sid, _sess, _b, mi_runs in sess_records:
        for r_i, (fs, eeg, _eog, trials, ys) in enumerate(mi_runs):
            valid_evs: List[Tuple[int, int]] = []
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                onset = (int(tr_s) - 1) + int(round(2.0 * fs))
                ep_n = int(round(4.0 * fs))
                if onset < 0 or onset + ep_n > eeg.shape[1]:
                    continue
                raw_idx_map.append((len(run_meta), len(valid_evs)))
                valid_evs.append((onset, yc))
                all_subjs.append(sid)
                all_labels.append(yc)
            run_meta.append((len(run_meta), r_i, fs, eeg, trials, ys, valid_evs))

    sel = _select_stratified_indices(np.asarray(all_subjs), np.asarray(all_labels), max_n=max_trials, seed=seed)
    sel_by_run: Dict[int, List[Tuple[int, int]]] = {}
    for g_idx in sel.tolist():
        rm_idx, ev_idx = raw_idx_map[g_idx]
        onset, yc = run_meta[rm_idx][6][ev_idx]
        sel_by_run.setdefault(rm_idx, []).append((onset, yc))

    conditions = ("real",) if skip_surrogates else ("real", "surr_indep_phase", "surr_shared_phase")
    n_ch = len(BNCI2014_001_CHANNELS)
    cache: Dict[str, Dict[str, Any]] = {}
    for bname, lo, hi in BAND_SPECS:
        b_out: Dict[str, Any] = {}
        for cond in conditions:
            patches_l: List[np.ndarray] = []
            for rm_idx, evs in sorted(sel_by_run.items()):
                _rid, _ri, fs, eeg, _tr, _ys, _ve = run_meta[rm_idx]
                cont = _sos_band(eeg, fs, lo, hi)
                cont = cont - cont.mean(axis=0, keepdims=True)
                cont = resample_poly_signal(cont, fs, 256.0)
                if cond == "surr_indep_phase":
                    cont = phase_randomize_independent(cont, seed=seed + rm_idx * 17)
                elif cond == "surr_shared_phase":
                    cont = phase_randomize_shared(cont, seed=seed + rm_idx * 17)
                med = np.median(cont, axis=1, keepdims=True)
                q1, q3 = np.quantile(cont, 0.25, axis=1, keepdims=True), np.quantile(cont, 0.75, axis=1, keepdims=True)
                cont_n = np.clip((cont - med) / np.maximum(q3 - q1, 1e-6), -10.0, 10.0).astype(np.float32)
                for onset, _yc in evs:
                    s0 = int(round(onset * (256.0 / fs)))
                    if s0 < 0 or s0 + 1024 > cont_n.shape[1]:
                        continue
                    patches_l.append(cont_n[:, s0 : s0 + 1024].reshape(n_ch, 8, 128).transpose(1, 0, 2))
            p_arr = np.stack(patches_l, axis=0).astype(np.float32)
            v_arr = np.ones(p_arr.shape[:3], dtype=bool)
            _, d0b_tc = _extract_d0b_raw_patch_grams(p_arr, v_arr)
            b_out[cond] = {"patches": p_arr, "valid": v_arr, "d0b_tcent": d0b_tc}
        cache[bname] = b_out
        print(f"[cache] {bname:14s}: n={cache[bname]['real']['patches'].shape[0]} conds={list(conditions)}", flush=True)

    coords = _make_coords(BNCI2014_001_CHANNELS, cache[BAND_SPECS[0][0]]["real"]["patches"].shape[0], 8)
    return {"bands": cache, "coords": coords, "conditions": list(conditions)}


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Equal-Bandwidth & Phase-Surrogate Gram Scan (`BNCI2014_001`)",
        "",
        "> - `overlap_status = unresolved`, `benchmark_role = development`.",
        "> - `surr_indep_phase`: preserves exact per-channel PSD & smoothness, destroys cross-channel covariance.",
        "> - `surr_shared_phase`: Prichard-Theiler shared-phase surrogate; preserves exact PSD AND linear covariance, destroys nonlinear waveforms/transients.",
        "",
        "| Model | Band | Cond | `D2a` | `D2b` | `D4` | `D5b` | `D5b` offdiag | `D5b` logm | `D5b` erank |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, mres in payload.get("models", {}).items():
        for bname, _, _ in BAND_SPECS:
            bres = mres.get(bname, {})
            for cond in payload.get("conditions", []):
                gd = bres.get(cond)
                if not gd:
                    continue
                kd = gd["key_depths"]
                d5 = kd["D5b_final_norm"]
                lines.append(
                    f"| `{mname}` | `{bname}` | `{cond}` | "
                    f"{kd['D2a_stem_pre_norm']['frob_cos']['mean']:.3f} | "
                    f"{kd['D2b_stem_post_norm']['frob_cos']['mean']:.3f} | "
                    f"{kd['D4_mid_block5']['frob_cos']['mean']:.3f} | "
                    f"{d5['frob_cos']['mean']:.3f} | "
                    f"{d5['offdiag_cos']['mean']:.3f} | "
                    f"{d5['logm_cos']['mean']:.3f} | "
                    f"{d5['gram_eff_rank']['mean']:.2f} |"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=str, default=DEFAULT_MODELS)
    parser.add_argument("--max-trials", type=int, default=288)
    parser.add_argument("--skip-surrogates", action="store_true")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--out-prefix", type=Path, default=REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "gram_band_surrogate")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dev = _resolve_device(args.device)
    model_specs = _parse_model_specs(args.models)
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")

    sess_records, _ = _load_bnci_sessions()
    cache = _build_band_surrogate_cache(
        sess_records, max_trials=args.max_trials, skip_surrogates=args.skip_surrogates
    )
    payload: Dict[str, Any] = (
        json.loads(out_json.read_text(encoding="utf-8"))
        if (args.resume and out_json.is_file())
        else {
            "schema": "neobrainbert-29m-v0-2-gram-band-surrogate/1",
            "overlap_status": "unresolved",
            "benchmark_role": "development",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "conditions": cache["conditions"],
            "bands": [[b, lo, hi] for b, lo, hi in BAND_SPECS],
            "models": {},
        }
    )

    for mname, bdir, comp in model_specs:
        m_entry = payload["models"].setdefault(mname, {})
        need = any(
            (bname not in m_entry) or any(c not in m_entry[bname] for c in cache["conditions"])
            for bname, _, _ in BAND_SPECS
        )
        if args.resume and not need:
            print(f"[skip] {mname}: already complete", flush=True)
            continue
        print(f"[load] {mname}: {bdir} ({comp}) on {dev}", flush=True)
        model, _, _ = load_l1_trunk(bdir, component=comp, device=dev)
        if dev.type == "mps":
            _disable_sparse(model)
        model.eval()
        try:
            for bname, _, _ in BAND_SPECS:
                b_entry = m_entry.setdefault(bname, {})
                for cond in cache["conditions"]:
                    if args.resume and cond in b_entry:
                        continue
                    t0 = time.perf_counter()
                    item = cache["bands"][bname][cond]
                    b_entry[cond] = extract_gram_depth_profile(
                        model, item["patches"], cache["coords"], item["valid"], item["d0b_tcent"], dev
                    )
                    print(
                        f"  [done] {mname}/{bname}/{cond}: "
                        f"D4={b_entry[cond]['key_depths']['D4_mid_block5']['frob_cos']['mean']:.3f} "
                        f"D5b={b_entry[cond]['key_depths']['D5b_final_norm']['frob_cos']['mean']:.3f} "
                        f"({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                _write_json_atomic(out_json, payload)
        finally:
            _free_model(model, dev)

    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
