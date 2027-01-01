"""Unified CLI evaluation runner for NeoBrainBERT Alignment v2.

Supports all 4 adaptation tracks side-by-side against 3-seed matched
random-init controls and classical baselines (CSP+LDA, EEGNet), plus Bakas 2025
confound toggling, NeuroAtlas clinical metrics (SzCORE seizure events, Sleep
hypnogram macro-features, Brain-Age/MoBI regression), and cross-dataset LODO.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.nn import functional as F

from ..benchmark import (
    classification_metrics,
    make_random_init_reference,
    regression_metrics,
    sleep_cohort_hypnogram_metrics,
    szcore_event_metrics,
)
from ..finetune import (
    evaluate_eegpt_adapter,
    fit_eegpt_adapter,
    fit_finetune_llrd,
    fit_lpft,
    predict_trunk_head,
)
from ..neuroatlas_adapter import (
    NeoBrainBERTNeuroAtlasBackbone,
    load_l1_trunk,
    overlap_status_for_dataset,
)
from ..probe import fit_attentive_probe, fit_sklearn_linear_probe
from .baselines import CSPLDABaseline, EEGNetBaseline
from .datasets import (
    load_bnci2014_001,
    load_brain_age_csv,
    load_chb_mit,
    load_eegmmidb,
    load_faced,
    load_isruc_sleep,
    load_seed_v,
    load_siena,
    load_sleep_edf,
    load_tuab,
    load_tuev,
)
from .schema import (
    BlockedDatasetResult,
    EvalEpochDataset,
    SplitSpec,
    lodo_dataset_splits,
    official_patient_splits,
    session_splits,
    split_fingerprint,
    subject_grouped_kfold_splits,
    subject_loso_splits,
)
from .stats import aggregate_subject_scores, holm_adjust, paired_subject_bootstrap


def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(arg)


def _release_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _prepare_model_tensors(
    adapter: NeoBrainBERTNeuroAtlasBackbone,
    ds: EvalEpochDataset,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    patches, coords, valid, rms = [], [], [], []
    if ds.metadata.get("preproc_applied") in ("recording_v2_1", "native_p2"):
        ds_cf = str(ds.metadata.get("confound_filter", "none"))
        if ds_cf != adapter.confound_filter:
            raise ValueError(
                f"dataset confound_filter={ds_cf!r} does not match adapter confound_filter={adapter.confound_filter!r}"
            )
        cv_all = ds.metadata["channel_valid"]
        rf_all = ds.metadata["rms_feat"]
        for i in range(len(ds)):
            p, c, v, r = adapter._prepare_precomputed_v2_1(
                ds.signals_uv[i],
                cv_all[i],
                rf_all[i],
                ds.channel_names,
            )
            patches.append(p)
            coords.append(c)
            valid.append(v)
            rms.append(r)
    else:
        for i in range(len(ds)):
            p, c, v, r = adapter._prepare_single(
                ds.signals_uv[i],
                ds.channel_names,
                ds.sfreq,
                reference_type=ds.reference_type,
            )
            patches.append(p)
            coords.append(c)
            valid.append(v)
            rms.append(r)
    return (
        torch.stack(patches, dim=0),
        torch.stack(coords, dim=0),
        torch.stack(valid, dim=0),
        np.stack(rms, axis=0),
    )


def _per_subject_ba(y_true: np.ndarray, y_pred: np.ndarray, subjects: Sequence[str], num_classes: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    subjs = np.asarray(subjects)
    for s in sorted(set(subjs.tolist())):
        m = subjs == s
        yt = y_true[m]
        yp = y_pred[m]
        present = np.unique(yt)
        if present.size == 0:
            continue
        recalls = [float((yp[yt == c] == c).mean()) for c in present]
        out[str(s)] = float(np.mean(recalls))
    return out


def _eval_szcore_if_seizure(ds: EvalEpochDataset, y_prob: np.ndarray) -> Optional[Dict[str, Any]]:
    ev_map = ds.metadata.get("events_by_recording")
    dur_map = ds.metadata.get("duration_hours_by_recording")
    if not ev_map or not dur_map:
        return None
    recs = np.asarray(ds.recording_ids)
    pos_scores = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] >= 2 else y_prob.reshape(-1)
    per_rec = []
    for r in sorted(set(recs.tolist())):
        m = recs == r
        evs = ev_map.get(r, [])
        dur = float(dur_map.get(r, 0.0))
        if dur <= 0.0:
            continue
        row = szcore_event_metrics(
            window_scores=pos_scores[m],
            window_starts_sec=ds.starts_sec[m],
            window_ends_sec=ds.ends_sec[m],
            events_sec=evs,
            duration_hours=dur,
            threshold=0.5,
        )
        row["recording"] = r
        per_rec.append(row)
    if not per_rec:
        return None

    def _nanmean(key: str) -> float:
        vals = [float(r[key]) for r in per_rec if np.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "n_recordings": len(per_rec),
        "event_sens_at_fa_auc_raw": _nanmean("event_sens_at_fa_auc_raw"),
        "event_sens_at_fa_auc_szcore": _nanmean("event_sens_at_fa_auc_szcore"),
        "event_sensitivity": _nanmean("event_sensitivity"),
        "event_precision": _nanmean("event_precision"),
        "event_f1": _nanmean("event_f1"),
        "fa_per_hour": _nanmean("fa_per_hour"),
        "fa_per_24h": _nanmean("fa_per_24h"),
        "window_auroc": _nanmean("window_auroc"),
        "window_auc_pr": _nanmean("window_auc_pr"),
        "per_recording": per_rec,
    }


def _score_oof(
    ds: EvalEpochDataset,
    oof_probs_or_preds: np.ndarray,
    covered_mask: np.ndarray,
) -> Dict[str, Any]:
    y_true = ds.labels[covered_mask]
    subjs = [ds.subject_ids[i] for i in np.nonzero(covered_mask)[0].tolist()]
    preds_raw = oof_probs_or_preds[covered_mask]
    if ds.task_type == "classification":
        metrics = classification_metrics(y_true, preds_raw, num_classes=ds.num_classes)
        y_pred = preds_raw.argmax(axis=1)
        subj_ba = _per_subject_ba(y_true, y_pred, subjs, ds.num_classes)
        metrics["subject_macro_ba"] = float(np.mean(list(subj_ba.values()))) if subj_ba else float("nan")
        out: Dict[str, Any] = {"metrics": metrics, "per_subject_ba": subj_ba}
        if ds.dataset_id in ("sleep_edf", "isruc_sleep"):
            # Sort chronologically within subject for hypnogram macro-features.
            idx_cov = np.nonzero(covered_mask)[0]
            order = np.lexsort((ds.starts_sec[idx_cov], np.asarray(subjs)))
            hyp = sleep_cohort_hypnogram_metrics(
                y_true[order], y_pred[order], np.asarray(subjs)[order],
                epoch_seconds=float(ds.metadata.get("epoch_seconds", 30.0)),
            )
            out["hypnogram"] = {k: v for k, v in hyp.items() if k != "per_subject"}
        if ds.dataset_id in ("chb_mit", "siena") or "events_by_recording" in ds.metadata:
            # Build subset view matching covered rows.
            sub_ds = ds.subset(np.nonzero(covered_mask)[0].tolist())
            sz = _eval_szcore_if_seizure(sub_ds, preds_raw)
            if sz is not None:
                out["szcore"] = {k: v for k, v in sz.items() if k != "per_recording"}
        return out
    metrics = regression_metrics(y_true, preds_raw, subject_ids=subjs)
    return {"metrics": metrics, "per_subject_ba": {}}


def _run_track_on_splits(
    *,
    ds: EvalEpochDataset,
    splits: Sequence[SplitSpec],
    track: str,
    trunk: torch.nn.Module,
    confound_filter: str,
    layers: Sequence[Union[str, int]],
    pooling: str,
    append_log_rms: bool,
    window_mode: str,
    device: torch.device,
    seed: int,
    lp_epochs: int,
    ft_epochs: int,
    ft_batch_size: int,
    eval_cached: Optional[Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]] = None,
) -> Dict[str, Any]:
    n = len(ds)
    t0 = time.time()
    out_arr = (
        np.zeros((n, ds.num_classes), dtype=np.float64)
        if ds.task_type == "classification"
        else np.zeros(n, dtype=np.float64)
    )
    covered = np.zeros(n, dtype=bool)
    num_out = ds.num_classes if ds.task_type == "classification" else 1

    if eval_cached is None:
        adapter = NeoBrainBERTNeuroAtlasBackbone(
            trunk,
            device=device,
            layers=layers,
            pooling=pooling,
            reference_type=ds.reference_type,
            confound_filter=confound_filter,
            window_mode=window_mode,
            append_log_rms=append_log_rms,
            allow_sparse=True,
            batch_size=max(8, ft_batch_size),
        )
        need_toks = track == "frozen_attentive"
        if track in ("frozen_linear", "frozen_attentive"):
            extracted = adapter.extract_dataset_features(
                ds.signals_uv, ds.channel_names, ds.sfreq,
                reference_type=ds.reference_type, return_tokens=need_toks,
            )
            if need_toks:
                feats, toks, tok_valid = extracted
            else:
                feats, toks, tok_valid = extracted, None, None
            raw_tensors = None
        else:
            feats, toks, tok_valid = None, None, None
            raw_tensors = _prepare_model_tensors(adapter, ds)
    else:
        feats, toks, tok_valid, raw_tensors = eval_cached

    subj_arr = np.asarray(ds.subject_ids)
    for f_idx, sp in enumerate(splits):
        tr, te, va = sp.train_idx, sp.test_idx, sp.val_idx
        if track == "frozen_linear":
            res = fit_sklearn_linear_probe(
                feats, ds.labels, tr,
                subjects=subj_arr,
                task=ds.task_type,
                seed=seed + f_idx,
            )
            pipe = res["pipeline"]
            if ds.task_type == "classification":
                probs = pipe.predict_proba(feats[te])
                # Map columns in case a fold misses a class.
                classes = pipe.named_steps["model"].classes_
                full_p = np.zeros((te.size, ds.num_classes), dtype=np.float64)
                for col, cls_id in enumerate(classes.tolist()):
                    full_p[:, int(cls_id)] = probs[:, col]
                out_arr[te] = full_p
            else:
                out_arr[te] = pipe.predict(feats[te])
            covered[te] = True
        elif track == "frozen_attentive":
            t_all = torch.from_numpy(toks)
            v_all = torch.from_numpy(tok_valid)
            y_all = torch.from_numpy(ds.labels)
            n_heads = 4 if t_all.shape[-1] % 4 == 0 else 1
            probe = fit_attentive_probe(
                t_all, y_all, valid=v_all, train_index=torch.from_numpy(tr),
                num_classes=num_out, num_queries=4, num_heads=n_heads,
                hidden=64, epochs=max(20, lp_epochs), batch_size=32, lr=1e-3,
                seed=seed + f_idx, device=device,
            )
            with torch.no_grad():
                logits = probe(t_all[te].to(device).float(), v_all[te].to(device))
                probs = F.softmax(logits, dim=-1).cpu().numpy()
            out_arr[te] = probs
            covered[te] = True
        elif track == "frozen_eegpt_adapter":
            p_all, c_all, v_all, _ = raw_tensors
            y_all = torch.from_numpy(ds.labels)
            va_p = p_all[va] if va is not None else None
            va_c = c_all[va] if va is not None else None
            va_v = v_all[va] if va is not None else None
            va_y = y_all[va] if va is not None else None
            model = fit_eegpt_adapter(
                trunk, p_all[tr], c_all[tr], v_all[tr], y_all[tr],
                patches_val=va_p, coords_val=va_c, valid_val=va_v, y_val=va_y,
                task_type=ds.task_type, num_outputs=num_out,
                epochs=max(10, lp_epochs), batch_size=ft_batch_size,
                lr=1e-3, seed=seed + f_idx, device=device,
            )
            _, preds = evaluate_eegpt_adapter(
                model, p_all[te], c_all[te], v_all[te], y_all[te],
                task_type=ds.task_type, batch_size=ft_batch_size,
            )
            out_arr[te] = preds
            covered[te] = True
        elif track in ("lpft_attentive", "finetune_llrd"):
            p_all, c_all, v_all, _ = raw_tensors
            y_all = torch.from_numpy(ds.labels)
            va_p = p_all[va] if va is not None else None
            va_c = c_all[va] if va is not None else None
            va_v = v_all[va] if va is not None else None
            va_y = y_all[va] if va is not None else None
            if track == "lpft_attentive":
                ft_trunk, head = fit_lpft(
                    trunk, p_all[tr], c_all[tr], v_all[tr], y_all[tr],
                    patches_val=va_p, coords_val=va_c, valid_val=va_v, y_val=va_y,
                    task_type=ds.task_type, num_outputs=num_out,
                    lp_epochs=lp_epochs, ft_epochs=ft_epochs,
                    batch_size=ft_batch_size, grad_accum_steps=2,
                    seed=seed + f_idx, device=device,
                )
            else:
                ft_trunk, head = fit_finetune_llrd(
                    trunk, p_all[tr], c_all[tr], v_all[tr], y_all[tr],
                    patches_val=va_p, coords_val=va_c, valid_val=va_v, y_val=va_y,
                    task_type=ds.task_type, num_outputs=num_out,
                    epochs=ft_epochs, batch_size=ft_batch_size, grad_accum_steps=2,
                    seed=seed + f_idx, device=device,
                )
            logits = predict_trunk_head(
                ft_trunk, head, p_all[te], c_all[te], v_all[te],
                batch_size=max(8, ft_batch_size), device=device,
            )
            if ds.task_type == "classification":
                out_arr[te] = F.softmax(logits, dim=-1).numpy()
            else:
                out_arr[te] = logits.squeeze(-1).numpy()
            covered[te] = True
        else:
            raise ValueError(f"unknown track {track!r}")

    scored = _score_oof(ds, out_arr, covered)
    scored["elapsed_s"] = round(time.time() - t0, 2)
    scored["n_covered"] = int(covered.sum())
    return scored


def _run_baseline_on_splits(
    ds: EvalEpochDataset,
    splits: Sequence[SplitSpec],
    baseline: str,
    confound_filter: str,
    seed: int,
    epochs: int,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    n = len(ds)
    out_arr = (
        np.zeros((n, ds.num_classes), dtype=np.float64)
        if ds.task_type == "classification"
        else np.zeros(n, dtype=np.float64)
    )
    covered = np.zeros(n, dtype=bool)
    for f_idx, sp in enumerate(splits):
        tr, te, va = sp.train_idx, sp.test_idx, sp.val_idx
        if baseline == "csp_lda":
            if ds.task_type != "classification":
                return {"status": "skipped_regression"}
            clf = CSPLDABaseline(sfreq=ds.sfreq, confound_filter=confound_filter)
            clf.fit(ds.signals_uv[tr], ds.labels[tr])
            probs = clf.predict_proba(ds.signals_uv[te])
            full_p = np.zeros((te.size, ds.num_classes), dtype=np.float64)
            for col, cls_id in enumerate(clf.classes_.tolist()):
                full_p[:, int(cls_id)] = probs[:, col]
            out_arr[te] = full_p
            covered[te] = True
        elif baseline == "eegnet":
            num_out = ds.num_classes if ds.task_type == "classification" else 1
            clf = EEGNetBaseline(
                sfreq=ds.sfreq,
                num_outputs=num_out,
                task_type=ds.task_type,
                epochs=epochs,
                seed=seed + f_idx,
                device=str(device),
                confound_filter=confound_filter,
            )
            xv = ds.signals_uv[va] if va is not None else None
            yv = ds.labels[va] if va is not None else None
            clf.fit(ds.signals_uv[tr], ds.labels[tr], xv, yv)
            out_arr[te] = (
                clf.predict_proba(ds.signals_uv[te])
                if ds.task_type == "classification"
                else clf.predict(ds.signals_uv[te])
            )
            covered[te] = True
        else:
            raise ValueError(f"unknown baseline {baseline!r}")
    scored = _score_oof(ds, out_arr, covered)
    scored["elapsed_s"] = round(time.time() - t0, 2)
    return scored


def _load_named_dataset(name: str, data_root: Path, download: bool) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    if name == "eegmmidb_mi":
        return load_eegmmidb(subset="legacy_21_dev", task="mi", download=False)
    if name == "eegmmidb_rest":
        return load_eegmmidb(subset="legacy_21_dev", task="rest", download=False)
    if name == "bnci2014_001":
        return load_bnci2014_001(data_dir=data_root / "bnci2014_001", binary_lr=False, download=download)
    if name == "bnci2014_001_lr":
        return load_bnci2014_001(data_dir=data_root / "bnci2014_001", binary_lr=True, download=download)
    if name == "sleep_edf":
        return load_sleep_edf(data_dir=data_root / "sleep_edf", download=download)
    if name == "chb_mit":
        return load_chb_mit(data_dir=data_root / "chb_mit", download=download)
    if name == "siena":
        return load_siena(data_dir=data_root / "siena", download=download)
    if name == "tuab":
        return load_tuab(data_dir=data_root / "tuab")
    if name == "tuev":
        return load_tuev(data_dir=data_root / "tuev")
    if name == "isruc_sleep":
        return load_isruc_sleep(data_dir=data_root / "isruc_sleep")
    if name == "faced":
        return load_faced(data_dir=data_root / "faced")
    if name == "seed_v":
        return load_seed_v(data_dir=data_root / "seed_v")
    if name == "caueeg":
        return load_brain_age_csv(data_dir=data_root / "caueeg", dataset_id="caueeg")
    raise ValueError(f"unknown dataset {name!r}")


def _make_default_splits(ds: EvalEpochDataset, mode: str = "auto") -> List[SplitSpec]:
    if mode == "session" and "session_ids" in ds.metadata:
        return session_splits(
            ds.metadata["session_ids"], train_sessions=("T",), test_sessions=("E",),
            subject_ids=ds.subject_ids, val_frac=0.15, seed=42,
        )
    if "split_tags" in ds.metadata:
        return [official_patient_splits(ds.metadata["split_tags"], ds.subject_ids, val_frac=0.2, seed=42)]
    n_s = len(ds.unique_subjects)
    if mode == "loso" or (mode == "auto" and n_s <= 10):
        return subject_loso_splits(ds.subject_ids, val_frac=0.15, seed=42)
    return subject_grouped_kfold_splits(ds.subject_ids, n_folds=min(5, n_s), seed=42, val_frac=0.15)


def run_lodo_transfer(
    *,
    src_ds: EvalEpochDataset,
    tgt_ds: EvalEpochDataset,
    trunk: torch.nn.Module,
    random_trunks: Sequence[torch.nn.Module],
    confound_filter: str,
    layers: Sequence[Union[str, int]],
    pooling: str,
    append_log_rms: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Frozen source-train -> target-test LODO transfer (both directions)."""
    results: Dict[str, Any] = {}
    for label, tr_ds, te_ds in [
        (f"{src_ds.dataset_id}->{tgt_ds.dataset_id}", src_ds, tgt_ds),
        (f"{tgt_ds.dataset_id}->{src_ds.dataset_id}", tgt_ds, src_ds),
    ]:
        arm_res = {}
        for arm_name, mod in [("pretrained", trunk)] + [
            (f"random_{i}", rt) for i, rt in enumerate(random_trunks)
        ]:
            adapter = NeoBrainBERTNeuroAtlasBackbone(
                mod, device=device, layers=layers, pooling=pooling,
                reference_type=tr_ds.reference_type, confound_filter=confound_filter,
                append_log_rms=append_log_rms, allow_sparse=True,
            )
            f_tr = adapter.extract_dataset_features(tr_ds.signals_uv, tr_ds.channel_names, tr_ds.sfreq, reference_type=tr_ds.reference_type)
            adapter_te = NeoBrainBERTNeuroAtlasBackbone(
                mod, device=device, layers=layers, pooling=pooling,
                reference_type=te_ds.reference_type, confound_filter=confound_filter,
                append_log_rms=append_log_rms, allow_sparse=True,
            )
            f_te = adapter_te.extract_dataset_features(te_ds.signals_uv, te_ds.channel_names, te_ds.sfreq, reference_type=te_ds.reference_type)
            fit = fit_sklearn_linear_probe(f_tr, tr_ds.labels, subjects=np.asarray(tr_ds.subject_ids), task="classification", seed=42)
            probs = fit["pipeline"].predict_proba(f_te)
            m = classification_metrics(te_ds.labels, probs, num_classes=te_ds.num_classes)
            s_ba = _per_subject_ba(te_ds.labels, probs.argmax(axis=1), te_ds.subject_ids, te_ds.num_classes)
            m["subject_macro_ba"] = float(np.mean(list(s_ba.values()))) if s_ba else float("nan")
            arm_res[arm_name] = {"metrics": m, "per_subject_ba": s_ba}
        rand_sba = aggregate_subject_scores([v["per_subject_ba"] for k, v in arm_res.items() if k.startswith("random_")])
        stats = paired_subject_bootstrap(arm_res["pretrained"]["per_subject_ba"], rand_sba)
        results[label] = {
            "pretrained": arm_res["pretrained"]["metrics"],
            "random_mean_subject_ba": stats["mean_b"],
            "vs_random": stats,
        }
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--components", nargs="+", default=["student"])
    parser.add_argument("--datasets", nargs="+", default=["eegmmidb_mi"])
    parser.add_argument("--tracks", nargs="+", default=["frozen_linear"])
    parser.add_argument("--confound-filters", nargs="+", default=["none"])
    parser.add_argument("--layers", nargs="+", default=["mid", "last"])
    parser.add_argument("--pooling", default="valid_mean")
    parser.add_argument("--append-log-rms", action="store_true")
    parser.add_argument("--window-mode", choices=["native", "chunk_15s"], default="native")
    parser.add_argument("--split-mode", choices=["auto", "loso", "session", "kfold"], default="auto")
    parser.add_argument("--random-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--baselines", nargs="*", default=[])
    parser.add_argument("--lp-epochs", type=int, default=12)
    parser.add_argument("--ft-epochs", type=int, default=5)
    parser.add_argument("--ft-batch-size", type=int, default=8)
    parser.add_argument("--baseline-epochs", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("evaluation/alignment_v2/data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/alignment_v2/reports"))
    parser.add_argument("--run-name", default="alignment_run")
    args = parser.parse_args(argv)

    dev = _resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "run_name": args.run_name,
        "checkpoint_dir": str(args.checkpoint_dir),
        "components": list(args.components),
        "device": str(dev),
        "tracks": list(args.tracks),
        "confound_filters": list(args.confound_filters),
        "layers": list(args.layers),
        "pooling": args.pooling,
        "append_log_rms": bool(args.append_log_rms),
        "window_mode": args.window_mode,
        "random_seeds": list(args.random_seeds),
        "datasets": {},
    }

    trunks: Dict[str, torch.nn.Module] = {}
    for comp in args.components:
        mod, _, _ = load_l1_trunk(args.checkpoint_dir, component=comp, device=dev)
        trunks[comp] = mod
    base_model = next(iter(trunks.values()))
    random_trunks = {
        seed: make_random_init_reference(base_model, seed=seed).to(dev)
        for seed in args.random_seeds
    }

    for ds_name in args.datasets:
        ds = _load_named_dataset(ds_name, args.data_root, args.download)
        if isinstance(ds, BlockedDatasetResult):
            report["datasets"][ds_name] = ds.to_dict()
            print(f"[blocked] {ds_name}: {ds.reason}", flush=True)
            continue

        splits = _make_default_splits(ds, mode=args.split_mode)
        fp = split_fingerprint(splits)
        ds_entry: Dict[str, Any] = {
            "status": "measured",
            "dataset_id": ds.dataset_id,
            "overlap_status": ds.overlap_status,
            "n_samples": len(ds),
            "n_subjects": len(ds.unique_subjects),
            "n_channels": len(ds.channel_names),
            "sfreq": ds.sfreq,
            "reference_type": ds.reference_type,
            "task_type": ds.task_type,
            "num_classes": ds.num_classes,
            "split_mode": args.split_mode,
            "n_splits": len(splits),
            "split_sha256": fp,
            "by_filter": {},
        }
        for cfilt in args.confound_filters:
            if cfilt != "none" and ds.dataset_id not in ("eegmmidb", "bnci2014_001"):
                continue
            filt_res: Dict[str, Any] = {"tracks": {}, "baselines": {}}
            for bname in args.baselines:
                print(f"[run] {ds_name} | {cfilt} | baseline={bname}", flush=True)
                filt_res["baselines"][bname] = _run_baseline_on_splits(
                    ds, splits, bname, cfilt, 42, args.baseline_epochs, dev
                )
            need_toks_any = "frozen_attentive" in args.tracks
            need_raw_any = any(t in ("frozen_eegpt_adapter", "lpft_attentive", "finetune_llrd") for t in args.tracks)
            arm_cache: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]] = {}
            all_arms = [("comp", c, m, 42) for c, m in trunks.items()] + [
                ("rand", str(rs), rm, rs) for rs, rm in random_trunks.items()
            ]
            for _, arm_name, mod, _ in all_arms:
                if not any(t in ("frozen_linear", "frozen_attentive") for t in args.tracks) and not need_raw_any:
                    continue
                adapter = NeoBrainBERTNeuroAtlasBackbone(
                    mod,
                    device=dev,
                    layers=args.layers,
                    pooling=args.pooling,
                    reference_type=ds.reference_type,
                    confound_filter=cfilt,
                    window_mode=args.window_mode,
                    append_log_rms=args.append_log_rms,
                    allow_sparse=True,
                    batch_size=max(8, args.ft_batch_size),
                )
                feats = toks = tok_valid = raw_tensors = None
                if any(t in ("frozen_linear", "frozen_attentive") for t in args.tracks):
                    extracted = adapter.extract_dataset_features(
                        ds.signals_uv, ds.channel_names, ds.sfreq,
                        reference_type=ds.reference_type, return_tokens=need_toks_any,
                    )
                    if need_toks_any:
                        feats, toks, tok_valid = extracted
                    else:
                        feats = extracted
                if need_raw_any:
                    raw_tensors = _prepare_model_tensors(adapter, ds)
                arm_cache[arm_name] = (feats, toks, tok_valid, raw_tensors)
                _release_device_cache(dev)

            for track in args.tracks:
                track_entry: Dict[str, Any] = {"components": {}, "random": {}}
                for comp, mod in trunks.items():
                    print(f"[run] {ds_name} | {cfilt} | track={track} | {comp}", flush=True)
                    track_entry["components"][comp] = _run_track_on_splits(
                        ds=ds, splits=splits, track=track, trunk=mod,
                        confound_filter=cfilt, layers=args.layers, pooling=args.pooling,
                        append_log_rms=args.append_log_rms, window_mode=args.window_mode,
                        device=dev, seed=42, lp_epochs=args.lp_epochs,
                        ft_epochs=args.ft_epochs, ft_batch_size=args.ft_batch_size,
                        eval_cached=arm_cache.get(comp),
                    )
                    _release_device_cache(dev)
                for rseed, rmod in random_trunks.items():
                    print(f"[run] {ds_name} | {cfilt} | track={track} | random_{rseed}", flush=True)
                    track_entry["random"][str(rseed)] = _run_track_on_splits(
                        ds=ds, splits=splits, track=track, trunk=rmod,
                        confound_filter=cfilt, layers=args.layers, pooling=args.pooling,
                        append_log_rms=args.append_log_rms, window_mode=args.window_mode,
                        device=dev, seed=rseed, lp_epochs=args.lp_epochs,
                        ft_epochs=args.ft_epochs, ft_batch_size=args.ft_batch_size,
                        eval_cached=arm_cache.get(str(rseed)),
                    )
                    _release_device_cache(dev)
                # Compute subject-level paired bootstrap vs aggregated random control.
                if ds.task_type == "classification" and track_entry["random"]:
                    rand_sba = aggregate_subject_scores(
                        [v["per_subject_ba"] for v in track_entry["random"].values()]
                    )
                    track_entry["vs_random"] = {
                        comp: paired_subject_bootstrap(
                            cres["per_subject_ba"], rand_sba
                        )
                        for comp, cres in track_entry["components"].items()
                    }
                filt_res["tracks"][track] = track_entry
            arm_cache.clear()
            _release_device_cache(dev)
            ds_entry["by_filter"][cfilt] = filt_res
        report["datasets"][ds_name] = ds_entry

    out_json = args.output_dir / f"{args.run_name}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
