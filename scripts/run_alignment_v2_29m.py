#!/usr/bin/env python3
"""Drive Alignment v2 evaluation runs (Runs 1-4) on immutable 29M Final L1.

Subcommands:
  run1  EEGMMIDB legacy_21_dev (Track A/B1 full 5-fold + Track B2/C/D Mac-bounded)
  run2  BNCI2014_001 4-class (Session T->E + LOSO + full 9-subj 4-track) + LODO MI
  run3  Sleep-EDF-20 (2x2 native/chunk_15s x log_rms ablation + Hypnogram + EEGNet)
  run4  CHB-MIT (3 pat) + Siena (3 pat) seizure pilot (LOSO + LODO + SzCORE)

Writes strictly under evaluation/alignment_v2/reports/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from torch.nn import functional as F
import yaml
from safetensors.torch import load_file

from neobert.eeg.benchmark import (
    classification_metrics,
    make_random_init_reference,
    sleep_cohort_hypnogram_metrics,
)
from neobert.eeg.eval_suite.baselines import CSPLDABaseline, EEGNetBaseline
from neobert.eeg.eval_suite.datasets import (
    load_bnci2014_001,
    load_chb_mit,
    load_eegmmidb,
    load_siena,
    load_sleep_edf,
)
from neobert.eeg.eval_suite.runner import (
    _eval_szcore_if_seizure,
    _per_subject_ba,
    _prepare_model_tensors,
    _score_oof,
)
from neobert.eeg.eval_suite.schema import (
    BlockedDatasetResult,
    EvalEpochDataset,
    SplitSpec,
    session_splits,
    split_fingerprint,
    subject_grouped_kfold_splits,
    subject_loso_splits,
)
from neobert.eeg.eval_suite.stats import (
    aggregate_subject_scores,
    holm_adjust,
    paired_subject_bootstrap,
)
from neobert.eeg.finetune import (
    evaluate_eegpt_adapter,
    fit_eegpt_adapter,
    fit_finetune_llrd,
    fit_lpft,
    predict_trunk_head,
)
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.neuroatlas_adapter import (
    NeoBrainBERTNeuroAtlasBackbone,
    _hemisphere_indices,
    _strip_trunk_prefix,
    load_l1_trunk,
)
from neobert.eeg.probe import fit_attentive_probe, fit_sklearn_linear_probe

BUNDLE_DIR = Path("checkpoints/NeoBrainBERT-29M-v0.1/payload/final_l1")
C5_WEIGHT = Path("checkpoints/NeoBrainBERT-29M-v0.1/payload/C5/student.safetensors")
DATA_ROOT = Path("evaluation/alignment_v2/data")
V2_BASELINE_DIR = Path("evaluation/alignment_v2/reports")
REPORT_DIR = Path("evaluation/alignment_v2_1/reports")
PROTOCOL_VERSION = "v2.1"
RANDOM_SEEDS = (42, 43, 44)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cleanup(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _check_free_gb(min_gb: float = 15.0) -> float:
    free_gb = shutil.disk_usage(".").free / float(1024**3)
    print(f"[disk] free={free_gb:.2f} GiB (required >= {min_gb:.1f} GiB)", flush=True)
    if free_gb < min_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GiB < {min_gb:.1f} GiB")
    return free_gb


def _disable_sparse_for_mps(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    """Switch exact-equivalence sparse gather/index_copy paths to dense on MPS."""
    if dev.type != "mps":
        return model
    for m in model.modules():
        for attr in ("sparse_frames", "sparse_spatial_frames", "sparse_temporal_frames", "sparse_stem"):
            if hasattr(m, attr):
                setattr(m, attr, False)
    return model


def _load_arms(dev: torch.device) -> Tuple[Dict[str, torch.nn.Module], Dict[str, torch.nn.Module]]:
    comps = {
        "student": _disable_sparse_for_mps(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0], dev),
        "teacher_ema": _disable_sparse_for_mps(load_l1_trunk(BUNDLE_DIR, component="teacher_ema", device=dev)[0], dev),
    }
    base = comps["student"]
    rands = {
        str(s): _disable_sparse_for_mps(make_random_init_reference(base, seed=s).to(dev), dev)
        for s in RANDOM_SEEDS
    }
    return comps, rands


def _load_c5_student(dev: torch.device) -> torch.nn.Module:
    raw_cfg = dict(yaml.safe_load((BUNDLE_DIR / "model_config.yaml").read_text(encoding="utf-8")))
    model_type = str(raw_cfg.pop("model_type", "neobert")).lower()
    for key in ("layer_types", "stem_conv_kernels", "temporal_dilations", "temporal_shifts", "coord_scale"):
        if key in raw_cfg and raw_cfg[key] is not None:
            raw_cfg[key] = tuple(raw_cfg[key])
    valid_fields = set(EEGModelConfig.__dataclass_fields__.keys())
    unknown = set(raw_cfg.keys()) - valid_fields
    if unknown:
        raise ValueError(f"unknown EEGModelConfig field(s): {sorted(unknown)}")
    model_cfg = EEGModelConfig(**raw_cfg)
    if model_type in ("luna", "lunaegneobert", "luna_neobert"):
        model: torch.nn.Module = LUNAEGNeoBERT(model_cfg)
    else:
        model = EEGNeoBERT(model_cfg)
    state = _strip_trunk_prefix(load_file(str(C5_WEIGHT)))
    model.load_state_dict(state, strict=True)
    return _disable_sparse_for_mps(model.to(dev), dev).eval()


def _precompute_windows(
    trunk: torch.nn.Module,
    ds: EvalEpochDataset,
    *,
    confound_filter: str,
    dev: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[np.ndarray]]:
    """Run scipy bandpass/notch/resample window preparation once per (ds, filter)."""
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        trunk,
        device=dev,
        layers=("mid", "last"),
        pooling="valid_mean",
        reference_type=ds.reference_type,
        confound_filter=confound_filter,
        window_mode="native",
        append_log_rms=False,
        allow_sparse=True,
        batch_size=8,
    )
    patches_l, coords_l, valid_l, rms_l = [], [], [], []
    if ds.metadata.get("preproc_applied") in ("recording_v2_1", "native_p2"):
        ds_cf = str(ds.metadata.get("confound_filter", "none"))
        if ds_cf != confound_filter:
            raise ValueError(
                f"dataset confound_filter={ds_cf!r} != requested confound_filter={confound_filter!r}"
            )
        cv_all = ds.metadata["channel_valid"]
        rf_all = ds.metadata["rms_feat"]
        for i in range(len(ds)):
            p, c, v, r = adapter._prepare_precomputed_v2_1(
                ds.signals_uv[i], cv_all[i], rf_all[i], ds.channel_names
            )
            patches_l.append(p)
            coords_l.append(c)
            valid_l.append(v)
            rms_l.append(r)
    else:
        for i in range(len(ds)):
            p, c, v, r = adapter._prepare_single(
                ds.signals_uv[i], ds.channel_names, ds.sfreq, reference_type=ds.reference_type
            )
            patches_l.append(p)
            coords_l.append(c)
            valid_l.append(v)
            rms_l.append(r)
    return patches_l, coords_l, valid_l, rms_l


def _extract_multi_readout(
    trunk: torch.nn.Module,
    ds: EvalEpochDataset,
    *,
    confound_filter: str,
    window_mode: str = "native",
    append_log_rms: bool = False,
    batch_size: int = 8,
    dev: torch.device,
    want_tokens: bool = True,
    want_lateralized: bool = False,
    precomputed: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Extract mid/last tokens once and derive all requested pooled readouts."""
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        trunk,
        device=dev,
        layers=("mid", "last"),
        pooling="valid_mean",
        reference_type=ds.reference_type,
        confound_filter=confound_filter,
        window_mode=window_mode,
        append_log_rms=append_log_rms,
        allow_sparse=True,
        batch_size=batch_size,
    )
    if precomputed is not None:
        patches_l, coords_l, valid_l, rms_l = precomputed
    else:
        patches_l, coords_l, valid_l, rms_l = _precompute_windows(
            trunk, ds, confound_filter=confound_filter, dev=dev
        )

    hidden = int(trunk.config.hidden_size)
    readouts: Dict[str, List[np.ndarray]] = {
        "valid_mean_mid": [],
        "valid_mean_last": [],
        "valid_mean_mid_last": [],
    }
    if want_lateralized:
        readouts["lateralized_mid"] = []
        readouts["lateralized_last"] = []
        left, right, mid = _hemisphere_indices(ds.channel_names)
    tok_chunks, val_chunks = [], []

    trunk.eval()
    n = len(ds)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            bp = torch.stack(patches_l[start:end], dim=0)
            bc = torch.stack(coords_l[start:end], dim=0)
            bv = torch.stack(valid_l[start:end], dim=0)
            _, tokens, tok_valid = adapter._run_trunk_on_window(bp, bc, bv, ds.channel_names)
            # tokens: (B, T*C, 2*H) -> split mid/last
            t_mid = tokens[..., :hidden]
            t_last = tokens[..., hidden:]
            vf = tok_valid.to(tokens.dtype).unsqueeze(-1)
            denom = vf.sum(dim=1).clamp_min(1.0)
            m_mid = (t_mid * vf).sum(dim=1) / denom
            m_last = (t_last * vf).sum(dim=1) / denom
            m_both = torch.cat([m_mid, m_last], dim=-1)
            if append_log_rms:
                rms_t = torch.from_numpy(np.stack(rms_l[start:end], axis=0)).to(
                    device=tokens.device, dtype=tokens.dtype
                )
                m_mid = torch.cat([m_mid, rms_t], dim=-1)
                m_last = torch.cat([m_last, rms_t], dim=-1)
                m_both = torch.cat([m_both, rms_t], dim=-1)
            readouts["valid_mean_mid"].append(m_mid.float().cpu().numpy())
            readouts["valid_mean_last"].append(m_last.float().cpu().numpy())
            readouts["valid_mean_mid_last"].append(m_both.float().cpu().numpy())

            if want_lateralized:
                bs, times, channels, _ = bp.shape
                if window_mode == "chunk_15s" and times > 30:
                    times_eff = tok_valid.shape[1] // channels
                else:
                    times_eff = times

                def _lat(st: torch.Tensor) -> np.ndarray:
                    g = st.reshape(bs, times_eff, channels, hidden)
                    gv = tok_valid.reshape(bs, times_eff, channels).to(st.dtype)

                    def _gm(idxs: List[int]) -> torch.Tensor:
                        if not idxs:
                            return st.new_zeros((bs, hidden))
                        it = torch.as_tensor(idxs, dtype=torch.long, device=st.device)
                        gs = g.index_select(2, it)
                        gvi = gv.index_select(2, it).unsqueeze(-1)
                        return (gs * gvi).sum(dim=(1, 2)) / gvi.sum(dim=(1, 2)).clamp_min(1.0)

                    lm, rm, mm = _gm(left), _gm(right), _gm(mid)
                    out_l = torch.cat([lm, rm, lm - rm, mm], dim=-1)
                    if append_log_rms:
                        out_l = torch.cat([out_l, rms_t], dim=-1)
                    return out_l.float().cpu().numpy()

                readouts["lateralized_mid"].append(_lat(t_mid))
                readouts["lateralized_last"].append(_lat(t_last))

            if want_tokens:
                # Store last-layer 448d fp16 tokens (4x smaller than mid+last fp32).
                tok_chunks.append(t_last.half().cpu().numpy())
                val_chunks.append(tok_valid.cpu().numpy())

    out: Dict[str, Any] = {
        "readouts": {k: np.concatenate(v, axis=0) for k, v in readouts.items()},
        "rms": np.stack(rms_l, axis=0),
    }
    if want_tokens:
        out["tokens"] = np.concatenate(tok_chunks, axis=0)
        out["tok_valid"] = np.concatenate(val_chunks, axis=0)
    return out


def _probe_linear_oof(
    feats: np.ndarray,
    ds: EvalEpochDataset,
    splits: Sequence[SplitSpec],
    seed: int = 42,
    *,
    c_grid: Optional[Sequence[float]] = None,
    inner_folds: int = 4,
    max_iter: int = 5000,
) -> Dict[str, Any]:
    n = len(ds)
    oof = np.zeros((n, ds.num_classes), dtype=np.float64)
    cov = np.zeros(n, dtype=bool)
    subjs = np.asarray(ds.subject_ids)
    best_cs = []
    grid_arg = tuple(c_grid) if c_grid is not None else (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    for f_idx, sp in enumerate(splits):
        fit = fit_sklearn_linear_probe(
            feats, ds.labels, sp.train_idx, subjects=subjs, task="classification",
            c_grid=grid_arg, inner_folds=inner_folds, max_iter=max_iter, seed=seed + f_idx,
        )
        best_cs.append(fit["best_c"])
        pipe = fit["pipeline"]
        probs = pipe.predict_proba(feats[sp.test_idx])
        classes = pipe.named_steps["model"].classes_
        full_p = np.zeros((sp.test_idx.size, ds.num_classes), dtype=np.float64)
        for col, cid in enumerate(classes.tolist()):
            full_p[:, int(cid)] = probs[:, col]
        oof[sp.test_idx] = full_p
        cov[sp.test_idx] = True
    scored = _score_oof(ds, oof, cov)
    scored["best_cs"] = best_cs
    return scored


def _probe_attentive_oof(
    tokens: np.ndarray,
    tok_valid: np.ndarray,
    ds: EvalEpochDataset,
    splits: Sequence[SplitSpec],
    *,
    dev: torch.device,
    epochs: int = 15,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(ds)
    oof = np.zeros((n, ds.num_classes), dtype=np.float64)
    cov = np.zeros(n, dtype=bool)
    t_all = torch.from_numpy(tokens)
    v_all = torch.from_numpy(tok_valid)
    y_all = torch.from_numpy(ds.labels)
    n_heads = 4 if t_all.shape[-1] % 4 == 0 else 1
    for f_idx, sp in enumerate(splits):
        probe = fit_attentive_probe(
            t_all, y_all, valid=v_all, train_index=torch.from_numpy(sp.train_idx),
            num_classes=ds.num_classes, num_queries=4, num_heads=n_heads,
            hidden=64, epochs=epochs, batch_size=batch_size, lr=1e-3, seed=seed + f_idx, device=dev,
        )
        te_idx = sp.test_idx
        probs_chunks = []
        with torch.no_grad():
            for start in range(0, te_idx.size, batch_size):
                sl = te_idx[start : start + batch_size]
                logits = probe(
                    t_all[sl].to(device=dev, dtype=torch.float32),
                    v_all[sl].to(device=dev),
                )
                probs_chunks.append(F.softmax(logits, dim=-1).cpu().numpy())
        oof[te_idx] = np.concatenate(probs_chunks, axis=0)
        cov[te_idx] = True
    _cleanup(dev)
    return _score_oof(ds, oof, cov)


def _strip_subj_map(entry: Dict[str, Any]) -> Dict[str, Any]:
    # Retain per_subject_ba so downstream scripts can compute exact paired
    # subject-level interaction tests directly from saved JSON reports.
    return dict(entry)


def _compare_vs_random(
    comp_entries: Dict[str, Dict[str, Any]],
    rand_entries: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    rand_sba = aggregate_subject_scores([v["per_subject_ba"] for v in rand_entries.values()])
    return {
        cname: paired_subject_bootstrap(centry["per_subject_ba"], rand_sba)
        for cname, centry in comp_entries.items()
    }


def _run_ft_track_subset(
    *,
    ds: EvalEpochDataset,
    splits: Sequence[SplitSpec],
    track: str,
    trunk: torch.nn.Module,
    confound_filter: str,
    dev: torch.device,
    seed: int,
    lp_epochs: int,
    ft_epochs: int,
    batch_size: int,
    grad_accum: int,
    max_fold_sec_gate: Optional[float] = None,
) -> Dict[str, Any]:
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        trunk, device=dev, layers=("last",), pooling="valid_mean",
        reference_type=ds.reference_type, confound_filter=confound_filter,
        allow_sparse=True, batch_size=batch_size,
    )
    p_all, c_all, v_all, _ = _prepare_model_tensors(adapter, ds)
    y_all = torch.from_numpy(ds.labels)
    n = len(ds)
    oof = np.zeros((n, ds.num_classes), dtype=np.float64)
    cov = np.zeros(n, dtype=bool)
    fold_times: List[float] = []
    t_start = time.time()
    executed_folds = 0
    scope = "full_splits"

    for f_idx, sp in enumerate(splits):
        tf0 = time.time()
        tr, te, va = sp.train_idx, sp.test_idx, sp.val_idx
        va_p = p_all[va] if va is not None else None
        va_c = c_all[va] if va is not None else None
        va_v = v_all[va] if va is not None else None
        va_y = y_all[va] if va is not None else None
        if track == "frozen_eegpt_adapter":
            model = fit_eegpt_adapter(
                trunk, p_all[tr], c_all[tr], v_all[tr], y_all[tr],
                patches_val=va_p, coords_val=va_c, valid_val=va_v, y_val=va_y,
                task_type="classification", num_outputs=ds.num_classes,
                epochs=lp_epochs, batch_size=batch_size, lr=1e-3,
                seed=seed + f_idx, device=dev,
            )
            _, probs = evaluate_eegpt_adapter(
                model, p_all[te], c_all[te], v_all[te], y_all[te],
                task_type="classification", batch_size=batch_size,
            )
            del model
        elif track == "lpft_attentive":
            ft_t, ft_h = fit_lpft(
                trunk, p_all[tr], c_all[tr], v_all[tr], y_all[tr],
                patches_val=va_p, coords_val=va_c, valid_val=va_v, y_val=va_y,
                task_type="classification", num_outputs=ds.num_classes,
                lp_epochs=lp_epochs, ft_epochs=ft_epochs,
                batch_size=batch_size, grad_accum_steps=grad_accum,
                seed=seed + f_idx, device=dev,
            )
            logits = predict_trunk_head(ft_t, ft_h, p_all[te], c_all[te], v_all[te], batch_size=batch_size, device=dev)
            probs = F.softmax(logits, dim=-1).numpy()
            del ft_t, ft_h
        elif track == "finetune_llrd":
            ft_t, ft_h = fit_finetune_llrd(
                trunk, p_all[tr], c_all[tr], v_all[tr], y_all[tr],
                patches_val=va_p, coords_val=va_c, valid_val=va_v, y_val=va_y,
                task_type="classification", num_outputs=ds.num_classes,
                epochs=ft_epochs, batch_size=batch_size, grad_accum_steps=grad_accum,
                seed=seed + f_idx, device=dev,
            )
            logits = predict_trunk_head(ft_t, ft_h, p_all[te], c_all[te], v_all[te], batch_size=batch_size, device=dev)
            probs = F.softmax(logits, dim=-1).numpy()
            del ft_t, ft_h
        else:
            raise ValueError(f"unknown ft track {track}")
        oof[te] = probs
        cov[te] = True
        executed_folds += 1
        dt = time.time() - tf0
        fold_times.append(round(dt, 2))
        _cleanup(dev)
        print(f"    [fold {f_idx}/{len(splits)}] {track} dt={dt:.1f}s", flush=True)
        if f_idx == 0 and max_fold_sec_gate is not None and dt > max_fold_sec_gate:
            scope = "single_fold_mac_bounded_parity"
            print(f"    [gate] fold 0 {dt:.1f}s > {max_fold_sec_gate:.1f}s; stopping at single fold parity", flush=True)
            break

    scored = _score_oof(ds, oof, cov)
    scored.update({
        "scope": scope,
        "folds_run": executed_folds,
        "folds_total": len(splits),
        "fold_times_s": fold_times,
        "wall_time_s": round(time.time() - t_start, 2),
        "lp_epochs": lp_epochs if track != "finetune_llrd" else 0,
        "ft_epochs": ft_epochs if track != "frozen_eegpt_adapter" else 0,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "n_covered": int(cov.sum()),
    })
    return scored


def cmd_run1(args: argparse.Namespace) -> None:
    dev = _device()
    preproc_mode = "recording_v2_1" if PROTOCOL_VERSION == "v2.1" else "raw_epoch"
    print(f"[run1] EEGMMIDB legacy_21_dev protocol={PROTOCOL_VERSION} ({preproc_mode}) on device={dev}", flush=True)
    ds_ref = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
    splits = subject_grouped_kfold_splits(ds_ref.subject_ids, n_folds=5, seed=42, val_frac=0.15)
    ref_fp = split_fingerprint(splits)
    comps, rands = _load_arms(dev)
    if C5_WEIGHT.is_file():
        comps["c5_student"] = _load_c5_student(dev)
        print(f"  [load] added c5_student from {C5_WEIGHT}", flush=True)

    out: Dict[str, Any] = {
        "alignment_version": PROTOCOL_VERSION,
        "preprocessing_mode": preproc_mode,
        "dataset_id": ds_ref.dataset_id,
        "subset": "legacy_21_dev",
        "overlap_status": ds_ref.overlap_status,
        "n_samples": len(ds_ref),
        "n_subjects": len(ds_ref.unique_subjects),
        "n_channels": len(ds_ref.channel_names),
        "sfreq": 256.0 if preproc_mode == "recording_v2_1" else ds_ref.sfreq,
        "device": str(dev),
        "split_sha256": ref_fp,
        "by_filter": {},
    }
    base_json = V2_BASELINE_DIR / "eegmmidb_baselines.json"
    if base_json.is_file():
        out["baselines_merged"] = json.loads(base_json.read_text(encoding="utf-8"))

    holm_pvals: List[Tuple[str, float]] = []
    out_path = REPORT_DIR / "run1_eegmmidb_29m_final.json"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for cfilt in ("none", "bakas2025"):
        print(f"[run1] === filter={cfilt} ===", flush=True)
        if preproc_mode == "recording_v2_1":
            ds = load_eegmmidb(
                subset="legacy_21_dev", task="mi",
                preprocess_mode="recording_v2_1", confound_filter=cfilt, download=False,
            )
            cf_splits = subject_grouped_kfold_splits(ds.subject_ids, n_folds=5, seed=42, val_frac=0.15)
            assert split_fingerprint(cf_splits) == ref_fp, f"split mismatch for filter={cfilt}"
            cv_arr = ds.metadata["channel_valid"]
            qc_stats = {
                "n_invalid_trial_ch": int((~cv_arr).sum()),
                "n_total_trial_ch": int(cv_arr.size),
                "invalid_frac": float((~cv_arr).sum() / max(cv_arr.size, 1)),
                "n_trials_with_any_drop": int((~cv_arr).any(axis=1).sum()),
            }
            print(
                f"  [qc] {cfilt}: invalid={qc_stats['n_invalid_trial_ch']}/{qc_stats['n_total_trial_ch']} "
                f"({qc_stats['invalid_frac']*100:.2f}%), trials_with_drop={qc_stats['n_trials_with_any_drop']}/{len(ds)}",
                flush=True,
            )
        else:
            ds = ds_ref
            qc_stats = None
        tp0 = time.time()
        precomp = _precompute_windows(comps["student"], ds, confound_filter=cfilt, dev=dev)
        print(f"  [precompute] {cfilt}: {time.time()-tp0:.1f}s", flush=True)
        # Keep only pooled readouts across all arms; run AttentiveProbe immediately
        # per arm on 448d fp16 last-layer tokens so RAM stays small.
        pooled_feats: Dict[str, Dict[str, np.ndarray]] = {}
        c_att: Dict[str, Dict[str, Any]] = {}
        r_att: Dict[str, Dict[str, Any]] = {}
        for name, mod in list(comps.items()) + [(f"random_{s}", m) for s, m in rands.items()]:
            t0 = time.time()
            ext = _extract_multi_readout(
                mod, ds, confound_filter=cfilt, batch_size=8, dev=dev,
                want_tokens=True, want_lateralized=True, precomputed=precomp,
            )
            pooled_feats[name] = ext["readouts"]
            print(f"  [extract] {cfilt} {name}: {time.time()-t0:.1f}s", flush=True)
            _cleanup(dev)
            ta0 = time.time()
            att_seed = 42 if name in comps else int(name.split("_")[1])
            att_res = _probe_attentive_oof(
                ext["tokens"], ext["tok_valid"], ds, splits, dev=dev,
                epochs=15, batch_size=64, seed=att_seed,
            )
            print(f"  [att-arm] {cfilt} {name}: subj_BA={att_res['metrics']['subject_macro_ba']*100:5.2f}% ({time.time()-ta0:.1f}s)", flush=True)
            if name in comps:
                c_att[name] = att_res
            else:
                r_att[name.split("_")[1]] = att_res
            del ext
            _cleanup(dev)
        del precomp

        filt_res: Dict[str, Any] = {"frozen_linear": {}, "frozen_attentive": {}, "ft_tracks": {}}
        if qc_stats is not None:
            filt_res["qc_stats"] = qc_stats
        for rname in ("valid_mean_mid", "valid_mean_last", "valid_mean_mid_last", "lateralized_mid", "lateralized_last"):
            c_res = {cn: _probe_linear_oof(pooled_feats[cn][rname], ds, splits, seed=42) for cn in comps}
            r_res = {s: _probe_linear_oof(pooled_feats[f"random_{s}"][rname], ds, splits, seed=int(s)) for s in rands}
            vs = _compare_vs_random(c_res, r_res)
            stu_ema = paired_subject_bootstrap(c_res["student"]["per_subject_ba"], c_res["teacher_ema"]["per_subject_ba"])
            lin_entry: Dict[str, Any] = {
                "components": {k: _strip_subj_map(v) for k, v in c_res.items()},
                "random": {k: _strip_subj_map(v) for k, v in r_res.items()},
                "vs_random": vs,
                "student_vs_ema": stu_ema,
            }
            c5_msg = ""
            if "c5_student" in c_res:
                fvc5 = paired_subject_bootstrap(c_res["student"]["per_subject_ba"], c_res["c5_student"]["per_subject_ba"])
                lin_entry["final_vs_c5"] = fvc5
                c5_msg = f" c5={c_res['c5_student']['metrics']['subject_macro_ba']*100:5.2f}% d_fvc5={fvc5['delta']*100:+5.2f}pp"
            filt_res["frozen_linear"][rname] = lin_entry
            holm_pvals.append((f"{cfilt}/frozen_linear/{rname}/student", vs["student"]["p_value"]))
            print(
                f"  [lin] {cfilt:9s} {rname:20s} | stu={vs['student']['mean_a']*100:5.2f}% "
                f"ema={c_res['teacher_ema']['metrics']['subject_macro_ba']*100:5.2f}%{c5_msg} "
                f"rnd={vs['student']['mean_b']*100:5.2f}% d={vs['student']['delta']*100:+5.2f}pp p={vs['student']['p_value']:.4f}",
                flush=True,
            )

        # Track B1: frozen_attentive summary
        vs_att = _compare_vs_random(c_att, r_att)
        att_entry: Dict[str, Any] = {
            "components": {k: _strip_subj_map(v) for k, v in c_att.items()},
            "random": {k: _strip_subj_map(v) for k, v in r_att.items()},
            "vs_random": vs_att,
            "student_vs_ema": paired_subject_bootstrap(c_att["student"]["per_subject_ba"], c_att["teacher_ema"]["per_subject_ba"]),
        }
        c5_att_msg = ""
        if "c5_student" in c_att:
            fvc5_att = paired_subject_bootstrap(c_att["student"]["per_subject_ba"], c_att["c5_student"]["per_subject_ba"])
            att_entry["final_vs_c5"] = fvc5_att
            c5_att_msg = f" c5={c_att['c5_student']['metrics']['subject_macro_ba']*100:5.2f}% d_fvc5={fvc5_att['delta']*100:+5.2f}pp"
        filt_res["frozen_attentive"] = att_entry
        holm_pvals.append((f"{cfilt}/frozen_attentive/student", vs_att["student"]["p_value"]))
        print(
            f"  [att] {cfilt:9s} | stu={vs_att['student']['mean_a']*100:5.2f}% "
            f"ema={c_att['teacher_ema']['metrics']['subject_macro_ba']*100:5.2f}%{c5_att_msg} "
            f"rnd={vs_att['student']['mean_b']*100:5.2f}% d={vs_att['student']['delta']*100:+5.2f}pp p={vs_att['student']['p_value']:.4f}",
            flush=True,
        )
        del pooled_feats
        _cleanup(dev)

        # Track B2: frozen_eegpt_adapter (none & bakas2025)
        b2_stu = _run_ft_track_subset(
            ds=ds, splits=splits, track="frozen_eegpt_adapter", trunk=comps["student"],
            confound_filter=cfilt, dev=dev, seed=42, lp_epochs=6, ft_epochs=0,
            batch_size=8, grad_accum=1, max_fold_sec_gate=150.0,
        )
        run_splits = splits[: b2_stu["folds_run"]]
        b2_rnd = _run_ft_track_subset(
            ds=ds, splits=run_splits, track="frozen_eegpt_adapter", trunk=rands["42"],
            confound_filter=cfilt, dev=dev, seed=42, lp_epochs=6, ft_epochs=0,
            batch_size=8, grad_accum=1, max_fold_sec_gate=None,
        )
        filt_res["ft_tracks"]["frozen_eegpt_adapter"] = {
            "student": _strip_subj_map(b2_stu),
            "random_42": _strip_subj_map(b2_rnd),
            "student_vs_random42": paired_subject_bootstrap(b2_stu["per_subject_ba"], b2_rnd["per_subject_ba"]),
        }

        if cfilt == "none":
            # Tracks C & D (Mac-bounded MPS parity on standard filter).
            for trk, lp_ep, ft_ep in [("lpft_attentive", 10, 3), ("finetune_llrd", 0, 4)]:
                s_res = _run_ft_track_subset(
                    ds=ds, splits=splits, track=trk, trunk=comps["student"],
                    confound_filter=cfilt, dev=dev, seed=42, lp_epochs=lp_ep, ft_epochs=ft_ep,
                    batch_size=4, grad_accum=4, max_fold_sec_gate=150.0,
                )
                r_splits = splits[: s_res["folds_run"]]
                r_res_42 = _run_ft_track_subset(
                    ds=ds, splits=r_splits, track=trk, trunk=rands["42"],
                    confound_filter=cfilt, dev=dev, seed=42, lp_epochs=lp_ep, ft_epochs=ft_ep,
                    batch_size=4, grad_accum=4, max_fold_sec_gate=None,
                )
                filt_res["ft_tracks"][trk] = {
                    "student": _strip_subj_map(s_res),
                    "random_42": _strip_subj_map(r_res_42),
                    "student_vs_random42": paired_subject_bootstrap(s_res["per_subject_ba"], r_res_42["per_subject_ba"]),
                }
        out["by_filter"][cfilt] = filt_res
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [checkpoint] saved partial {out_path} after filter={cfilt}", flush=True)

    adj = holm_adjust([p for _, p in holm_pvals])
    out["holm_family_student_vs_random"] = {
        k: {"raw_p": p, "holm_p": ap} for (k, p), ap in zip(holm_pvals, adj)
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[run1] saved {out_path}", flush=True)


def cmd_run2(args: argparse.Namespace) -> None:
    dev = _device()
    preproc_mode = "recording_v2_1" if PROTOCOL_VERSION == "v2.1" else "raw_epoch"
    print(f"[run2] BNCI2014_001 + LODO protocol={PROTOCOL_VERSION} ({preproc_mode}) on device={dev}", flush=True)
    ds4_raw = load_bnci2014_001(data_dir=DATA_ROOT / "bnci2014_001", binary_lr=False, preprocess_mode="raw_epoch", download=False)
    if isinstance(ds4_raw, BlockedDatasetResult):
        raise SystemExit(f"BNCI2014_001 missing: {ds4_raw.reason}")
    sp_sess = session_splits(
        ds4_raw.metadata["session_ids"], train_sessions=("T",), test_sessions=("E",),
        subject_ids=ds4_raw.subject_ids, val_frac=0.15, seed=42,
    )
    sp_loso = subject_loso_splits(ds4_raw.subject_ids, val_frac=0.15, seed=42)
    comps, rands = _load_arms(dev)

    out: Dict[str, Any] = {
        "alignment_version": PROTOCOL_VERSION,
        "preprocessing_mode": preproc_mode,
        "dataset_id": ds4_raw.dataset_id,
        "overlap_status": ds4_raw.overlap_status,
        "n_samples": len(ds4_raw),
        "n_subjects": len(ds4_raw.unique_subjects),
        "n_channels": len(ds4_raw.channel_names),
        "sfreq": 256.0 if preproc_mode == "recording_v2_1" else ds4_raw.sfreq,
        "device": str(dev),
        "split_sha256_session": split_fingerprint(sp_sess),
        "split_sha256_loso": split_fingerprint(sp_loso),
        "by_filter": {},
        "lodo_binary_lr": {},
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "run2_bnci2014_001_and_lodo.json"

    for cfilt in ("none", "bakas2025"):
        print(f"[run2] === 4-class filter={cfilt} ===", flush=True)
        # Baselines (Session T->E and LOSO) always operate on raw microvolt epochs.
        b_res: Dict[str, Any] = {"session": {}, "loso": {}}
        for s_tag, sps in [("session", sp_sess), ("loso", sp_loso)]:
            for bname in ("csp_lda", "eegnet"):
                oof = np.zeros((len(ds4_raw), 4), dtype=np.float64)
                cov = np.zeros(len(ds4_raw), dtype=bool)
                for f_idx, sp in enumerate(sps):
                    if bname == "csp_lda":
                        clf = CSPLDABaseline(sfreq=ds4_raw.sfreq, confound_filter=cfilt).fit(ds4_raw.signals_uv[sp.train_idx], ds4_raw.labels[sp.train_idx])
                        pr = clf.predict_proba(ds4_raw.signals_uv[sp.test_idx])
                        fp = np.zeros((sp.test_idx.size, 4), dtype=np.float64)
                        for col, cid in enumerate(clf.classes_.tolist()):
                            fp[:, int(cid)] = pr[:, col]
                        oof[sp.test_idx] = fp
                    else:
                        va_x = ds4_raw.signals_uv[sp.val_idx] if sp.val_idx is not None else None
                        va_y = ds4_raw.labels[sp.val_idx] if sp.val_idx is not None else None
                        clf = EEGNetBaseline(sfreq=ds4_raw.sfreq, num_outputs=4, epochs=20, batch_size=32, seed=42 + f_idx, device=str(dev), confound_filter=cfilt)
                        clf.fit(ds4_raw.signals_uv[sp.train_idx], ds4_raw.labels[sp.train_idx], va_x, va_y)
                        oof[sp.test_idx] = clf.predict_proba(ds4_raw.signals_uv[sp.test_idx])
                    cov[sp.test_idx] = True
                b_res[s_tag][bname] = _strip_subj_map(_score_oof(ds4_raw, oof, cov))
                print(f"  [base] {cfilt:9s} {s_tag:7s} {bname:7s} subj_BA={b_res[s_tag][bname]['metrics']['subject_macro_ba']*100:5.2f}%", flush=True)
        _cleanup(dev)

        ds4 = (
            load_bnci2014_001(
                data_dir=DATA_ROOT / "bnci2014_001", binary_lr=False,
                preprocess_mode="recording_v2_1", confound_filter=cfilt, download=False,
            )
            if preproc_mode == "recording_v2_1"
            else ds4_raw
        )
        assert not isinstance(ds4, BlockedDatasetResult)

        # Stream frozen_attentive per arm strictly on Session T->E (1 fold);
        # 9-fold LOSO attentive probing is omitted under Mac compute budget.
        tp0 = time.time()
        precomp = _precompute_windows(comps["student"], ds4, confound_filter=cfilt, dev=dev)
        print(f"  [precompute] {cfilt}: {time.time()-tp0:.1f}s", flush=True)
        pooled_feats: Dict[str, Dict[str, np.ndarray]] = {}
        sess_att_c, sess_att_r = {}, {}
        for name, mod in list(comps.items()) + [(f"random_{s}", m) for s, m in rands.items()]:
            t0 = time.time()
            ext = _extract_multi_readout(
                mod, ds4, confound_filter=cfilt, batch_size=16, dev=dev,
                want_tokens=True, want_lateralized=True, precomputed=precomp,
            )
            pooled_feats[name] = ext["readouts"]
            print(f"  [extract] {cfilt} {name}: {time.time()-t0:.1f}s", flush=True)
            _cleanup(dev)
            aseed = 42 if name in comps else int(name.split("_")[1])
            ta0 = time.time()
            s_a = _probe_attentive_oof(ext["tokens"], ext["tok_valid"], ds4, sp_sess, dev=dev, epochs=15, batch_size=64, seed=aseed)
            ts = time.time() - ta0
            print(f"  [att-arm] {cfilt} {name}: sess={s_a['metrics']['subject_macro_ba']*100:5.2f}% ({ts:.1f}s)", flush=True)
            if name in comps:
                sess_att_c[name] = s_a
            else:
                sess_att_r[name.split("_")[1]] = s_a
            del ext
            _cleanup(dev)
        del precomp

        filt_entry: Dict[str, Any] = {"baselines": b_res, "session": {}, "loso": {}}
        for s_tag, sps, c_att, r_att in [
            ("session", sp_sess, sess_att_c, sess_att_r),
            ("loso", sp_loso, None, None),
        ]:
            lin_dict = {}
            for rname in ("valid_mean_mid", "valid_mean_last", "valid_mean_mid_last", "lateralized_mid", "lateralized_last"):
                c_res = {cn: _probe_linear_oof(pooled_feats[cn][rname], ds4, sps, seed=42) for cn in comps}
                r_res = {s: _probe_linear_oof(pooled_feats[f"random_{s}"][rname], ds4, sps, seed=int(s)) for s in rands}
                vs = _compare_vs_random(c_res, r_res)
                lin_dict[rname] = {
                    "components": {k: _strip_subj_map(v) for k, v in c_res.items()},
                    "random": {k: _strip_subj_map(v) for k, v in r_res.items()},
                    "vs_random": vs,
                }
                print(
                    f"  [lin] {cfilt:9s} {s_tag:7s} {rname:20s} | stu={vs['student']['mean_a']*100:5.2f}% "
                    f"ema={c_res['teacher_ema']['metrics']['subject_macro_ba']*100:5.2f}% "
                    f"rnd={vs['student']['mean_b']*100:5.2f}% d={vs['student']['delta']*100:+5.2f}pp",
                    flush=True,
                )
            if c_att is not None and r_att is not None:
                vs_att = _compare_vs_random(c_att, r_att)
                filt_entry[s_tag] = {
                    "frozen_linear": lin_dict,
                    "frozen_attentive": {
                        "components": {k: _strip_subj_map(v) for k, v in c_att.items()},
                        "random": {k: _strip_subj_map(v) for k, v in r_att.items()},
                        "vs_random": vs_att,
                    },
                }
                print(
                    f"  [att] {cfilt:9s} {s_tag:7s} | stu={vs_att['student']['mean_a']*100:5.2f}% "
                    f"rnd={vs_att['student']['mean_b']*100:5.2f}% d={vs_att['student']['delta']*100:+5.2f}pp",
                    flush=True,
                )
            else:
                filt_entry[s_tag] = {
                    "frozen_linear": lin_dict,
                    "frozen_attentive": {"scope": "omitted_mac_compute_budget_see_session_track_b1"},
                }
        del pooled_feats
        _cleanup(dev)

        # Full 9-subject Session T->E 4-track parity (standard filter).
        if cfilt == "none":
            ft_dict = {}
            for trk, lp_ep, ft_ep, bs, ga in [
                ("frozen_eegpt_adapter", 6, 0, 16, 1),
                ("lpft_attentive", 10, 3, 8, 2),
                ("finetune_llrd", 0, 4, 8, 2),
            ]:
                print(f"  [ft] {trk} (9-subj Session T->E)...", flush=True)
                s_res = _run_ft_track_subset(
                    ds=ds4, splits=sp_sess, track=trk, trunk=comps["student"],
                    confound_filter="none", dev=dev, seed=42, lp_epochs=lp_ep, ft_epochs=ft_ep,
                    batch_size=bs, grad_accum=ga, max_fold_sec_gate=None,
                )
                r_res = _run_ft_track_subset(
                    ds=ds4, splits=sp_sess, track=trk, trunk=rands["42"],
                    confound_filter="none", dev=dev, seed=42, lp_epochs=lp_ep, ft_epochs=ft_ep,
                    batch_size=bs, grad_accum=ga, max_fold_sec_gate=None,
                )
                ft_dict[trk] = {
                    "student": _strip_subj_map(s_res),
                    "random_42": _strip_subj_map(r_res),
                    "student_vs_random42": paired_subject_bootstrap(s_res["per_subject_ba"], r_res["per_subject_ba"]),
                }
                print(
                    f"    => {trk}: stu={s_res['metrics']['subject_macro_ba']*100:5.2f}% "
                    f"rnd42={r_res['metrics']['subject_macro_ba']*100:5.2f}% ({s_res['wall_time_s']}s)",
                    flush=True,
                )
            filt_entry["session_ft_tracks"] = ft_dict
        out["by_filter"][cfilt] = filt_entry
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [checkpoint] saved partial {out_path} after filter={cfilt}", flush=True)

    # Cross-dataset LODO binary L/R MI transfer (EEGMMIDB <-> BNCI2014_001).
    del ds4_raw
    _cleanup(dev)
    for cfilt in ("none", "bakas2025"):
        ds_mm = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode=preproc_mode, confound_filter=cfilt, download=False)
        ds_b2 = load_bnci2014_001(data_dir=DATA_ROOT / "bnci2014_001", binary_lr=True, preprocess_mode=preproc_mode, confound_filter=cfilt, download=False)
        pre_mm = _precompute_windows(comps["student"], ds_mm, confound_filter=cfilt, dev=dev)
        pre_b2 = _precompute_windows(comps["student"], ds_b2, confound_filter=cfilt, dev=dev)
        f_mm = {}
        f_b2 = {}
        for name, mod in list(comps.items()) + [(f"random_{s}", m) for s, m in rands.items()]:
            f_mm[name] = _extract_multi_readout(mod, ds_mm, confound_filter=cfilt, batch_size=8, dev=dev, want_tokens=False, precomputed=pre_mm)["readouts"]["valid_mean_mid_last"]
            f_b2[name] = _extract_multi_readout(mod, ds_b2, confound_filter=cfilt, batch_size=16, dev=dev, want_tokens=False, precomputed=pre_b2)["readouts"]["valid_mean_mid_last"]
            _cleanup(dev)
        del pre_mm, pre_b2
        out["lodo_binary_lr"][cfilt] = {}
        for label, f_tr, ds_tr, f_te, ds_te in [
            ("eegmmidb->bnci2014_001", f_mm, ds_mm, f_b2, ds_b2),
            ("bnci2014_001->eegmmidb", f_b2, ds_b2, f_mm, ds_mm),
        ]:
            c_sba, r_sba_list, c_met = {}, [], {}
            for cname in comps:
                fit = fit_sklearn_linear_probe(f_tr[cname], ds_tr.labels, subjects=np.asarray(ds_tr.subject_ids), task="classification", seed=42)
                probs = fit["pipeline"].predict_proba(f_te[cname])
                m = classification_metrics(ds_te.labels, probs, num_classes=2)
                sba = _per_subject_ba(ds_te.labels, probs.argmax(axis=1), ds_te.subject_ids, 2)
                m["subject_macro_ba"] = float(np.mean(list(sba.values())))
                c_met[cname] = m
                c_sba[cname] = sba
            r_met = {}
            for s in rands:
                key = f"random_{s}"
                fit = fit_sklearn_linear_probe(f_tr[key], ds_tr.labels, subjects=np.asarray(ds_tr.subject_ids), task="classification", seed=int(s))
                probs = fit["pipeline"].predict_proba(f_te[key])
                m = classification_metrics(ds_te.labels, probs, num_classes=2)
                sba = _per_subject_ba(ds_te.labels, probs.argmax(axis=1), ds_te.subject_ids, 2)
                m["subject_macro_ba"] = float(np.mean(list(sba.values())))
                r_met[s] = m
                r_sba_list.append(sba)
            r_agg = aggregate_subject_scores(r_sba_list)
            vs = {cn: paired_subject_bootstrap(c_sba[cn], r_agg) for cn in comps}
            out["lodo_binary_lr"][cfilt][label] = {
                "components": c_met, "random": r_met, "vs_random": vs,
            }
            print(
                f"  [lodo] {cfilt:9s} {label:24s} | stu={vs['student']['mean_a']*100:5.2f}% "
                f"ema={c_met['teacher_ema']['subject_macro_ba']*100:5.2f}% "
                f"rnd={vs['student']['mean_b']*100:5.2f}% d={vs['student']['delta']*100:+5.2f}pp",
                flush=True,
            )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "run2_bnci2014_001_and_lodo.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[run2] saved {out_path}", flush=True)


def cmd_run3(args: argparse.Namespace) -> None:
    _check_free_gb(15.0)
    dev = _device()
    preproc_mode = "recording_v2_1" if PROTOCOL_VERSION == "v2.1" else "raw_epoch"
    print(f"[run3] Sleep-EDF-20 protocol={PROTOCOL_VERSION} ({preproc_mode}) on device={dev}", flush=True)
    ds_raw = load_sleep_edf(
        data_dir=DATA_ROOT / "sleep_edf",
        subjects=tuple(range(20)),
        recordings=(1,),
        preprocess_mode="raw_epoch",
        download=False,
    )
    if isinstance(ds_raw, BlockedDatasetResult):
        raise SystemExit(f"Sleep-EDF missing: {ds_raw.reason}")
    _check_free_gb(15.0)
    splits = subject_grouped_kfold_splits(ds_raw.subject_ids, n_folds=5, seed=42, val_frac=0.15)
    comps, rands = _load_arms(dev)

    out: Dict[str, Any] = {
        "alignment_version": PROTOCOL_VERSION,
        "preprocessing_mode": preproc_mode,
        "dataset_id": ds_raw.dataset_id,
        "overlap_status": ds_raw.overlap_status,
        "n_samples": len(ds_raw),
        "n_subjects": len(ds_raw.unique_subjects),
        "n_channels": len(ds_raw.channel_names),
        "sfreq": 256.0 if preproc_mode == "recording_v2_1" else ds_raw.sfreq,
        "reference_type": ds_raw.reference_type,
        "device": str(dev),
        "split_sha256": split_fingerprint(splits),
        "class_counts": {str(int(c)): int(n) for c, n in zip(*np.unique(ds_raw.labels, return_counts=True))},
        "ablation_2x2": {},
    }

    # EEGNet supervised baseline on raw microvolt 5-fold split.
    oof_e = np.zeros((len(ds_raw), 5), dtype=np.float64)
    cov_e = np.zeros(len(ds_raw), dtype=bool)
    t0 = time.time()
    for f_idx, sp in enumerate(splits):
        va_x = ds_raw.signals_uv[sp.val_idx] if sp.val_idx is not None else None
        va_y = ds_raw.labels[sp.val_idx] if sp.val_idx is not None else None
        clf = EEGNetBaseline(sfreq=ds_raw.sfreq, num_outputs=5, epochs=12, batch_size=64, seed=42 + f_idx, device=str(dev))
        clf.fit(ds_raw.signals_uv[sp.train_idx], ds_raw.labels[sp.train_idx], va_x, va_y)
        oof_e[sp.test_idx] = clf.predict_proba(ds_raw.signals_uv[sp.test_idx])
        cov_e[sp.test_idx] = True
    sc_e = _score_oof(ds_raw, oof_e, cov_e)
    sc_e["elapsed_s"] = round(time.time() - t0, 2)
    out["baseline_eegnet"] = _strip_subj_map(sc_e)
    print(f"  [base] eegnet | F1={sc_e['metrics']['macro_f1']:.3f} kappa={sc_e['metrics']['kappa']:.3f} tst_mae={sc_e['hypnogram']['tst_min_mae']:.1f}m", flush=True)
    if preproc_mode == "recording_v2_1":
        del ds_raw
        _cleanup(dev)
        ds = load_sleep_edf(
            data_dir=DATA_ROOT / "sleep_edf",
            subjects=tuple(range(20)),
            recordings=(1,),
            preprocess_mode="recording_v2_1",
            confound_filter="none",
            download=False,
        )
        assert not isinstance(ds, BlockedDatasetResult)
        assert split_fingerprint(subject_grouped_kfold_splits(ds.subject_ids, n_folds=5, seed=42, val_frac=0.15)) == out["split_sha256"]
    else:
        ds = ds_raw
    _cleanup(dev)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "run3_sleep_edf20.json"

    # Precompute preprocessed windows once and share across both window modes & all 5 arms.
    tp0 = time.time()
    precomp_sleep = _precompute_windows(comps["student"], ds, confound_filter="none", dev=dev)
    print(f"  [precompute] sleep_edf: {time.time()-tp0:.1f}s", flush=True)

    # 2x2 ablation: window_mode in (native, chunk_15s) x append_log_rms in (False, True)
    sleep_c_grid = (0.01, 0.1, 1.0)
    for wmode in ("native", "chunk_15s"):
        base_feats: Dict[str, Any] = {}
        for name, mod in list(comps.items()) + [(f"random_{s}", m) for s, m in rands.items()]:
            t0 = time.time()
            base_feats[name] = _extract_multi_readout(
                mod, ds, confound_filter="none", window_mode=wmode,
                append_log_rms=False, batch_size=64, dev=dev, want_tokens=False,
                precomputed=precomp_sleep,
            )
            print(f"  [extract] {wmode} {name}: {time.time()-t0:.1f}s", flush=True)
            _cleanup(dev)
        for use_rms in (False, True):
            tag = f"{wmode}__rms_{int(use_rms)}"
            c_res, r_res = {}, {}
            for cn in comps:
                f = base_feats[cn]["readouts"]["valid_mean_mid_last"]
                if use_rms:
                    f = np.concatenate([f, base_feats[cn]["rms"]], axis=-1)
                c_res[cn] = _probe_linear_oof(
                    f, ds, splits, seed=42, c_grid=sleep_c_grid, inner_folds=3, max_iter=500
                )
            for s in rands:
                key = f"random_{s}"
                f = base_feats[key]["readouts"]["valid_mean_mid_last"]
                if use_rms:
                    f = np.concatenate([f, base_feats[key]["rms"]], axis=-1)
                r_res[s] = _probe_linear_oof(
                    f, ds, splits, seed=int(s), c_grid=sleep_c_grid, inner_folds=3, max_iter=500
                )
            vs = _compare_vs_random(c_res, r_res)
            out["ablation_2x2"][tag] = {
                "window_mode": wmode,
                "append_log_rms": use_rms,
                "components": {k: _strip_subj_map(v) for k, v in c_res.items()},
                "random": {k: _strip_subj_map(v) for k, v in r_res.items()},
                "vs_random": vs,
            }
            sm = c_res["student"]["metrics"]
            sh = c_res["student"]["hypnogram"]
            print(
                f"  [sleep] {tag:20s} | stu F1={sm['macro_f1']:.3f} kappa={sm['kappa']:.3f} "
                f"BA={sm['balanced_accuracy']*100:5.2f}% rnd_BA={vs['student']['mean_b']*100:5.2f}% "
                f"tst_mae={sh['tst_min_mae']:.1f}m rem_lat_mae={sh['rem_latency_min_mae']:.1f}m",
                flush=True,
            )
        del base_feats
        _cleanup(dev)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [checkpoint] saved partial {out_path} after wmode={wmode}", flush=True)
    del precomp_sleep

    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[run3] saved {out_path}", flush=True)


def _run_seizure_cohort(
    ds: EvalEpochDataset,
    comps: Dict[str, torch.nn.Module],
    rands: Dict[str, torch.nn.Module],
    dev: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    sps = subject_loso_splits(ds.subject_ids, val_frac=0.0, seed=42)
    tp0 = time.time()
    precomp = _precompute_windows(comps["student"], ds, confound_filter="none", dev=dev)
    print(f"  [precompute] {ds.dataset_id}: {time.time()-tp0:.1f}s", flush=True)
    base_feats: Dict[str, Any] = {}
    for name, mod in list(comps.items()) + [(f"random_{s}", m) for s, m in rands.items()]:
        base_feats[name] = _extract_multi_readout(
            mod, ds, confound_filter="none", window_mode="native",
            append_log_rms=False, batch_size=8, dev=dev, want_tokens=False,
            precomputed=precomp,
        )
        _cleanup(dev)
    del precomp
    res: Dict[str, Any] = {
        "dataset_id": ds.dataset_id,
        "overlap_status": ds.overlap_status,
        "n_samples": len(ds),
        "n_positive": int((ds.labels == 1).sum()),
        "n_subjects": len(ds.unique_subjects),
        "n_channels": len(ds.channel_names),
        "sfreq": ds.sfreq,
        "reference_type": ds.reference_type,
        "split_sha256": split_fingerprint(sps),
        "by_log_rms": {},
    }
    for use_rms in (False, True):
        key = f"rms_{int(use_rms)}"
        c_res, r_res = {}, {}
        for cn in comps:
            f = base_feats[cn]["readouts"]["valid_mean_mid_last"]
            if use_rms:
                f = np.concatenate([f, base_feats[cn]["rms"]], axis=-1)
            c_res[cn] = _probe_linear_oof(f, ds, sps, seed=42)
        for s in rands:
            rk = f"random_{s}"
            f = base_feats[rk]["readouts"]["valid_mean_mid_last"]
            if use_rms:
                f = np.concatenate([f, base_feats[rk]["rms"]], axis=-1)
            r_res[s] = _probe_linear_oof(f, ds, sps, seed=int(s))
        vs = _compare_vs_random(c_res, r_res)
        res["by_log_rms"][key] = {
            "components": {k: _strip_subj_map(v) for k, v in c_res.items()},
            "random": {k: _strip_subj_map(v) for k, v in r_res.items()},
            "vs_random": vs,
        }
        sm = c_res["student"]["metrics"]
        sz = c_res["student"].get("szcore", {})
        print(
            f"  [sz] {ds.dataset_id:8s} {key} | stu AUC={sm['auroc']:.3f} PR={sm['auc_pr']:.3f} "
            f"SzAUC={sz.get('event_sens_at_fa_auc_szcore', float('nan')):.3f} "
            f"FA24={sz.get('fa_per_24h', float('nan')):.1f}",
            flush=True,
        )
    return res, base_feats


def cmd_run4(args: argparse.Namespace) -> None:
    _check_free_gb(15.0)
    dev = _device()
    preproc_mode = "recording_v2_1" if PROTOCOL_VERSION == "v2.1" else "raw_epoch"
    print(f"[run4] Seizure pilot (CHB-MIT + Siena) protocol={PROTOCOL_VERSION} ({preproc_mode}) on device={dev}", flush=True)
    ds_chb = load_chb_mit(
        data_dir=DATA_ROOT / "chb_mit",
        patients=("chb01", "chb02", "chb03"),
        max_sz_files_per_patient=2,
        max_bg_files_per_patient=1,
        max_bg_windows_per_file=180,
        preprocess_mode=preproc_mode,
        confound_filter="none",
        download=False,
    )
    _check_free_gb(15.0)
    ds_sie = load_siena(
        data_dir=DATA_ROOT / "siena",
        patients=("PN00", "PN05", "PN09"),
        max_files_per_patient=2,
        max_bg_windows_per_file=180,
        exclude_files=("PN00-3.edf",),
        max_download_mb=600.0,
        preprocess_mode=preproc_mode,
        confound_filter="none",
        download=False,
    )
    _check_free_gb(15.0)
    comps, rands = _load_arms(dev)
    out: Dict[str, Any] = {
        "alignment_version": PROTOCOL_VERSION,
        "preprocessing_mode": preproc_mode,
        "device": str(dev),
        "cohorts": {},
        "lodo": {},
    }

    feats_chb: Optional[Dict[str, Any]] = None
    if not isinstance(ds_chb, BlockedDatasetResult):
        out["cohorts"]["chb_mit"], feats_chb = _run_seizure_cohort(ds_chb, comps, rands, dev)
    else:
        out["cohorts"]["chb_mit"] = ds_chb.to_dict()

    feats_sie: Optional[Dict[str, Any]] = None
    if not isinstance(ds_sie, BlockedDatasetResult):
        out["cohorts"]["siena"], feats_sie = _run_seizure_cohort(ds_sie, comps, rands, dev)
    else:
        out["cohorts"]["siena"] = ds_sie.to_dict()

    if (
        not isinstance(ds_chb, BlockedDatasetResult)
        and not isinstance(ds_sie, BlockedDatasetResult)
        and feats_chb is not None
        and feats_sie is not None
    ):
        for use_rms in (False, True):
            rtag = f"rms_{int(use_rms)}"
            out["lodo"][rtag] = {}
            for label, tr_ds, tr_feats, te_ds, te_feats in [
                ("chb_mit->siena", ds_chb, feats_chb, ds_sie, feats_sie),
                ("siena->chb_mit", ds_sie, feats_sie, ds_chb, feats_chb),
            ]:
                c_res, r_sbas = {}, []
                for name in list(comps.keys()) + [f"random_{s}" for s in rands]:
                    ftr = tr_feats[name]["readouts"]["valid_mean_mid_last"]
                    fte = te_feats[name]["readouts"]["valid_mean_mid_last"]
                    if use_rms:
                        ftr = np.concatenate([ftr, tr_feats[name]["rms"]], axis=-1)
                        fte = np.concatenate([fte, te_feats[name]["rms"]], axis=-1)
                    fit = fit_sklearn_linear_probe(ftr, tr_ds.labels, subjects=np.asarray(tr_ds.subject_ids), task="classification", seed=42)
                    probs = fit["pipeline"].predict_proba(fte)
                    classes = fit["pipeline"].named_steps["model"].classes_
                    full_p = np.zeros((len(te_ds), 2), dtype=np.float64)
                    for col, cid in enumerate(classes.tolist()):
                        full_p[:, int(cid)] = probs[:, col]
                    sc = _score_oof(te_ds, full_p, np.ones(len(te_ds), dtype=bool))
                    if name in comps:
                        c_res[name] = _strip_subj_map(sc)
                    else:
                        r_sbas.append(sc["per_subject_ba"])
                rand_agg = aggregate_subject_scores(r_sbas)
                out["lodo"][rtag][label] = {
                    "components": c_res,
                    "random_mean_subject_ba": float(np.mean(list(rand_agg.values()))) if rand_agg else float("nan"),
                }
                sm = c_res["student"]["metrics"]
                sz = c_res["student"].get("szcore", {})
                print(
                    f"  [lodo-sz] {rtag} {label:16s} | stu AUC={sm['auroc']:.3f} PR={sm['auc_pr']:.3f} "
                    f"SzAUC={sz.get('event_sens_at_fa_auc_szcore', float('nan')):.3f}",
                    flush=True,
                )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "run4_seizure_pilot.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[run4] saved {out_path}", flush=True)


def main() -> int:
    global REPORT_DIR, PROTOCOL_VERSION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["v2", "v2.1"], default="v2.1")
    parser.add_argument("cmd", choices=["run1", "run2", "run3", "run4"])
    args = parser.parse_args()
    PROTOCOL_VERSION = args.protocol
    REPORT_DIR = Path("evaluation/alignment_v2_1/reports") if PROTOCOL_VERSION == "v2.1" else V2_BASELINE_DIR
    {"run1": cmd_run1, "run2": cmd_run2, "run3": cmd_run3, "run4": cmd_run4}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
