"""Evaluation contract: held-out registry, probe protocols, NeuralBench launcher.

Two jobs, both about keeping a number comparable and honest.

**Held-out registry.**  :data:`neobert.eeg.preprocess.DEFAULT_HELD_OUT_DATASETS`
is the code-owned list of corpora that must never reach pretraining.
:func:`expand_heldout` unions it with whatever a corpus YAML declares, so a
config can add exclusions but never remove one.  A YAML that quietly forgets a
benchmark leaks, and the only symptom is an inflated probe score discovered
months later; refusing the narrowing at ingest time turns that into a startup
error.

**Protocols.**  The names follow NeuralBench (``frozen_no-agg_attentive``,
``lpft_no-agg_attentive``) rather than a private taxonomy, because the point of
running them is to place a result next to published ones.  ``no-agg`` means the
probe sees per-token features and learns its own temporal aggregation; without
the suffix the features are mean-pooled over time first.

**Scope.**  This module never imports ``neuralbench``; it builds the argv and
leaves execution to the caller.  The CLI shape follows the Universal Brain
Model README (``neuralbench <device> <subset> -m <model> -w <protocol>...``),
which is a moving external contract: pin the version and re-check the flags
before trusting a report.
"""

from __future__ import annotations

import copy
import hashlib
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import nn

from .preprocess import DEFAULT_HELD_OUT_DATASETS, sos_bandpass_notch

__all__ = [
    "PROTOCOLS",
    "NEURALBENCH_DEVICES",
    "PROTOCOL_EVAL_DATASETS",
    "expand_heldout",
    "heldout_registry",
    "neuralbench_command",
    "missing_from",
    "count_parameter_budget",
    "make_random_init_reference",
    "lodo_splits",
    "event_sens_at_fa_auc",
    "szcore_event_metrics",
    "normalized_balanced_accuracy",
    "classification_metrics",
    "regression_metrics",
    "brain_age_metrics",
    "sleep_hypnogram_metrics",
    "sleep_cohort_hypnogram_metrics",
    "apply_confound_filter",
]

#: Datasets evaluated in protocol/ablation suites without blocking self-contained
#: shard-writer ablation tests in ``run_eegmmidb_ablation.py``.
PROTOCOL_EVAL_DATASETS = frozenset({"eegmmidb"})

#: Probe protocols, cheapest first.  Names match NeuralBench where they overlap.
PROTOCOLS = {
    # Frozen encoder, features mean-pooled over tokens, linear classifier.
    "frozen_linear": "frozen encoder + time-pooled linear probe",
    # Frozen encoder, probe attends over tokens (no pooling before the probe).
    "frozen_no-agg_attentive": "frozen encoder + attentive probe over tokens",
    # Frozen encoder with trainable input spatial adapter + constrained head (EEGPT).
    "frozen_eegpt_adapter": "frozen encoder + constrained spatial adapter + constrained head",
    # Linear probe warmup, then fine-tune the trunk with an attentive head.
    "lpft_no-agg_attentive": "linear probe warmup then fine-tune",
    # Full fine-tune of the trunk and head together from step 0.
    "finetune_full": "full fine-tune",
}

#: Devices NeuralBench dispatches on.
NEURALBENCH_DEVICES = ("eeg", "meg", "ieeg", "fnirs", "fmri")

#: Default protocol pair for a first comparable number.
DEFAULT_PROTOCOLS = ("frozen_no-agg_attentive", "lpft_no-agg_attentive")


def heldout_registry(extra: Optional[Iterable[str]] = None) -> Set[str]:
    """The held-out dataset ids that must never appear in a training split."""
    registry = set(DEFAULT_HELD_OUT_DATASETS)
    if extra is not None:
        registry.update(_normalise(extra))
    return registry


def _normalise(values: Iterable[str]) -> Set[str]:
    return {str(value).strip().lower() for value in values if str(value).strip()}


def missing_from(configured: Iterable[str]) -> Set[str]:
    """Registry entries a corpus config fails to exclude."""
    return heldout_registry() - _normalise(configured)


def expand_heldout(configured: Optional[Iterable[str]] = None) -> Set[str]:
    """Union a configured held-out list with the code-owned registry.

    Returns the safe set for :class:`neobert.eeg.shards.ShardWriter`.  Never
    narrows: a YAML can add exclusions, not remove them.
    """
    if configured is None:
        return heldout_registry()
    return heldout_registry(configured)


def neuralbench_command(
    model: str,
    device: str = "eeg",
    subset: str = "lite",
    protocols: Sequence[str] = DEFAULT_PROTOCOLS,
    checkpoint: Optional[str] = None,
) -> List[str]:
    """Build the ``neuralbench`` argv for one evaluation run.

    ``model`` is the name our encoder is registered under *inside* NeuralBench;
    it is not inferred here because the registration lives in their package.
    """
    if not str(model).strip():
        raise ValueError("model must be the NeuralBench registry name of our encoder")
    if device not in NEURALBENCH_DEVICES:
        raise ValueError(
            f"device must be one of {NEURALBENCH_DEVICES}, got {device!r}"
        )
    protocols = tuple(str(p) for p in protocols)
    if not protocols:
        raise ValueError("at least one protocol is required")
    unknown = [p for p in protocols if p not in PROTOCOLS]
    if unknown:
        raise ValueError(
            f"unknown protocol(s) {unknown}; known: {sorted(PROTOCOLS)}"
        )
    if not str(subset).strip():
        raise ValueError("subset must be non-empty (e.g. 'lite' or 'full')")

    argv = ["neuralbench", str(device), str(subset), "-m", str(model), "-w"]
    argv.extend(protocols)
    if checkpoint is not None:
        if not str(checkpoint).strip():
            raise ValueError("checkpoint must be non-empty when given")
        argv.extend(["--checkpoint", str(checkpoint)])
    return argv


def count_parameter_budget(
    model: nn.Module,
    input_prefixes: Sequence[str] = ("stem", "spd", "input_proj", "patch_embed"),
) -> Dict[str, int]:
    """Split parameter count into encoder trunk vs. input projection/adapter.

    Follows the Universal Brain Model accounting convention where the reported
    model budget refers strictly to ``encoder_params`` so adding multi-device
    or spectral input adapters does not distort trunk scaling comparisons.
    """
    total = 0
    input_proj = 0
    prefixes = tuple(str(p) for p in input_prefixes)
    for name, param in model.named_parameters():
        n = int(param.numel())
        total += n
        head = name.split(".", 1)[0]
        if head in prefixes or any(name.startswith(p + ".") for p in prefixes):
            input_proj += n
    return {
        "encoder_params": total - input_proj,
        "input_proj_params": input_proj,
        "total_params": total,
    }


def _module_seed(seed: int, name: str) -> int:
    """Stable per-module seed so equally named modules init identically.

    ``reset_parameters`` consumes the global RNG, so a stem with extra
    branches would shift every downstream block's draw and turn an
    architecture comparison into a seed comparison.
    """
    digest = hashlib.blake2b(f"{int(seed)}:{name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def make_random_init_reference(model: nn.Module, seed: int = 0) -> nn.Module:
    """Clone ``model`` with fresh random weights, frozen in eval mode.

    Implements NeuroAtlas's unified random-init control to separate genuine
    pretraining gain from architecture + probe capacity.  Weights are drawn
    per module name (``_module_seed``), so two variants that differ only in
    the stem keep identical encoder initialisations.

    Also resets modules that omit ``reset_parameters()`` (``RMSNorm``,
    ``LayerScale``) and bare ``nn.Parameter`` tensors owned directly by modules
    without ``reset_parameters()`` (such as ``mask_token``, ``register_tokens``,
    ``latent_queries``, ``latent_mask_token``, and ``AttentiveProbe.queries``),
    so ``LUNAEGNeoBERT`` and other query-based models never leak pretrained
    parameters into a random-init baseline.
    """
    ref = copy.deepcopy(model)
    cfg = getattr(ref, "config", None)
    default_ls_init = float(getattr(cfg, "layer_scale_init", 0.1) or 0.1)
    state = torch.random.get_rng_state()
    try:
        for name, module in ref.named_modules():
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                torch.manual_seed(_module_seed(seed, name))
                reset()
                continue
            cls_name = type(module).__name__
            if cls_name == "RMSNorm":
                with torch.no_grad():
                    if getattr(module, "weight", None) is not None:
                        module.weight.fill_(1.0)
                continue
            if cls_name == "LayerScale":
                ls_init = float(getattr(module, "init", default_ls_init))
                with torch.no_grad():
                    if getattr(module, "gamma", None) is not None:
                        module.gamma.fill_(ls_init)
                continue
            for p_name, param in module.named_parameters(recurse=False):
                if p_name == "spatial_log_beta":
                    with torch.no_grad():
                        param.fill_(float(getattr(module, "spatial_beta_init", 4.0)))
                    continue
                full_name = f"{name}.{p_name}" if name else p_name
                torch.manual_seed(_module_seed(seed, full_name))
                with torch.no_grad():
                    nn.init.normal_(param, mean=0.0, std=0.02)
        fix_init = getattr(ref, "_fix_init_weight", None)
        if callable(fix_init) and bool(getattr(cfg, "fix_init_weight", False)):
            fix_init()
    finally:
        torch.random.set_rng_state(state)
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)
    return ref


def lodo_splits(
    dataset_ids: Sequence[str],
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Generate Leave-One-Dataset-Out ``(heldout_ds, train_idx, test_idx)``."""
    arr = np.asarray([str(d) for d in dataset_ids])
    unique = sorted(set(arr.tolist()))
    if len(unique) < 2:
        raise ValueError("lodo_splits requires at least 2 distinct datasets")
    splits: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for ds in unique:
        test_mask = arr == ds
        train_idx = np.nonzero(~test_mask)[0]
        test_idx = np.nonzero(test_mask)[0]
        splits.append((ds, train_idx, test_idx))
    return splits


def normalized_balanced_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: Optional[int] = None,
) -> float:
    """Chance-normalized balanced accuracy ``(BA - 1/K) / (1 - 1/K)`` (NeuroAtlas BCI)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")
    classes = np.unique(yt)
    k = int(num_classes) if num_classes is not None else int(classes.size)
    if k < 2:
        raise ValueError("num_classes must be >= 2")
    recalls = []
    for c in classes:
        mask = yt == c
        recalls.append(float((yp[mask] == c).mean()))
    ba = float(np.mean(recalls))
    chance = 1.0 / float(k)
    return (ba - chance) / (1.0 - chance)


def brain_age_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    subject_ids: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute NeuroAtlas brain-age MAE, R^2, brain-age gap, and subject MAE."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")
    gap = yp - yt
    mae = float(np.abs(gap).mean())
    ss_res = float(np.sum(gap**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    out: Dict[str, float] = {
        "mae": mae,
        "r2": float(r2),
        "brain_age_gap_mean": float(gap.mean()),
        "brain_age_gap_std": float(gap.std()),
    }
    if subject_ids is not None:
        subjs = np.asarray(subject_ids)
        if subjs.shape[0] != yt.shape[0]:
            raise ValueError("subject_ids length must match y_true")
        subj_errs = []
        for s in np.unique(subjs):
            m = subjs == s
            subj_errs.append(abs(float(yp[m].mean()) - float(yt[m].mean())))
        out["subject_mae"] = float(np.mean(subj_errs))
    return out


def event_sens_at_fa_auc(
    window_scores: Sequence[float],
    window_starts_sec: Sequence[float],
    window_ends_sec: Sequence[float],
    events_sec: Sequence[Tuple[float, float]],
    duration_hours: float,
    max_fa_per_hour: float = 10.0,
    num_thresholds: int = 100,
) -> float:
    """Clinical seizure Event-Sens@FA AUC (NeuroAtlas epilepsy metric).

    Computes event-level sensitivity (fraction of ground-truth seizure intervals
    overlapped by at least one predicted positive window) integrated over
    false-alarm rates in ``[0, max_fa_per_hour]`` and normalized by
    ``max_fa_per_hour`` so the score lies in ``[0, 1]``.
    """
    if duration_hours <= 0.0 or max_fa_per_hour <= 0.0:
        raise ValueError("duration_hours and max_fa_per_hour must be positive")
    scores = np.asarray(window_scores, dtype=np.float64).reshape(-1)
    starts = np.asarray(window_starts_sec, dtype=np.float64).reshape(-1)
    ends = np.asarray(window_ends_sec, dtype=np.float64).reshape(-1)
    if not (scores.shape == starts.shape == ends.shape) or scores.size == 0:
        raise ValueError("window arrays must be non-empty and match in length")
    if len(events_sec) == 0:
        return 0.0

    thresholds = np.unique(
        np.concatenate(
            [
                np.quantile(scores, np.linspace(0.0, 1.0, max(2, int(num_thresholds)))),
                np.array([scores.max() + 1.0]),
            ]
        )
    )[::-1]

    fa_rates: List[float] = []
    sens_vals: List[float] = []
    for thr in thresholds:
        pos = scores >= thr
        p_starts = starts[pos]
        p_ends = ends[pos]
        detected = 0
        for ev_s, ev_e in events_sec:
            if np.any((p_starts < ev_e) & (p_ends > ev_s)):
                detected += 1
        sens = detected / float(len(events_sec))

        if p_starts.size == 0:
            fa_count = 0
        else:
            order = np.argsort(p_starts)
            m_starts = [float(p_starts[order[0]])]
            m_ends = [float(p_ends[order[0]])]
            for idx in order[1:]:
                s, e = float(p_starts[idx]), float(p_ends[idx])
                if s <= m_ends[-1]:
                    m_ends[-1] = max(m_ends[-1], e)
                else:
                    m_starts.append(s)
                    m_ends.append(e)
            fa_count = 0
            for ms, me in zip(m_starts, m_ends):
                if not any((ms < ev_e) and (me > ev_s) for ev_s, ev_e in events_sec):
                    fa_count += 1
        fa_rates.append(fa_count / float(duration_hours))
        sens_vals.append(sens)

    fa_arr = np.asarray(fa_rates, dtype=np.float64)
    sens_arr = np.asarray(sens_vals, dtype=np.float64)
    order = np.argsort(fa_arr)
    fa_arr = fa_arr[order]
    sens_arr = np.maximum.accumulate(sens_arr[order])

    grid_x = [0.0]
    grid_y = [float(sens_arr[0]) if fa_arr[0] <= 0.0 else 0.0]
    for x, y in zip(fa_arr, sens_arr):
        if x <= 0.0:
            grid_y[0] = max(grid_y[0], float(y))
        elif x < max_fa_per_hour:
            grid_x.append(float(x))
            grid_y.append(float(y))
        else:
            y_edge = float(np.interp(max_fa_per_hour, fa_arr, sens_arr))
            grid_x.append(float(max_fa_per_hour))
            grid_y.append(y_edge)
            break
    if grid_x[-1] < max_fa_per_hour:
        grid_x.append(float(max_fa_per_hour))
        grid_y.append(grid_y[-1])

    area = float(np.trapz(grid_y, grid_x)) if hasattr(np, "trapz") else float(np.trapezoid(grid_y, grid_x))
    return float(np.clip(area / float(max_fa_per_hour), 0.0, 1.0))


def _probabilities_from_scores(scores: np.ndarray, num_classes: int) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        if num_classes != 2:
            raise ValueError("1D scores are only valid for binary classification")
        if np.all((arr >= 0.0) & (arr <= 1.0)):
            p1 = arr
        else:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
        return np.stack([1.0 - p1, p1], axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"scores must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[1] == 1 and num_classes == 2:
        return _probabilities_from_scores(arr[:, 0], 2)
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.all(arr >= -1e-6) and np.allclose(row_sums, 1.0, atol=1e-3):
        probs = np.clip(arr, 0.0, 1.0)
        return probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp_s = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp_s / np.clip(exp_s.sum(axis=1, keepdims=True), 1e-12, None)


def classification_metrics(
    y_true: Sequence[int],
    y_prob_or_logits: np.ndarray,
    *,
    num_classes: Optional[int] = None,
    class_order: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Unified classification metrics aligned with LaBraM, EEGPT, and NeuroAtlas.

    Returns ``accuracy``, ``balanced_accuracy``, ``normalized_balanced_accuracy``,
    ``kappa``, ``macro_f1``, ``weighted_f1``, ``auroc``, ``auc_pr``, and ``n``.
    ``auroc`` and ``auc_pr`` return ``nan`` when fewer than two classes appear.
    """
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        roc_auc_score,
    )

    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if yt.size == 0:
        raise ValueError("y_true must be non-empty")
    scores = np.asarray(y_prob_or_logits, dtype=np.float64)
    if num_classes is None:
        if class_order is not None:
            num_classes = len(class_order)
        elif scores.ndim == 2 and scores.shape[1] >= 2:
            num_classes = int(scores.shape[1])
        else:
            num_classes = max(2, int(yt.max()) + 1)
    probs = _probabilities_from_scores(scores, int(num_classes))
    if probs.shape[0] != yt.shape[0]:
        raise ValueError("scores and y_true length mismatch")
    if class_order is not None:
        labels_list = [int(c) for c in class_order]
        pred_idx = probs.argmax(axis=1)
        yp = np.asarray([labels_list[i] for i in pred_idx], dtype=np.int64)
    else:
        labels_list = list(range(int(num_classes)))
        yp = probs.argmax(axis=1).astype(np.int64)

    present = np.unique(yt)
    acc = float((yp == yt).mean())
    ba = float(balanced_accuracy_score(yt, yp))
    nba = float((ba - 1.0 / float(num_classes)) / (1.0 - 1.0 / float(num_classes)))
    kappa = float(cohen_kappa_score(yt, yp)) if present.size >= 2 or np.unique(yp).size >= 2 else 1.0
    if not np.isfinite(kappa):
        kappa = 0.0
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))

    auroc = float("nan")
    auc_pr = float("nan")
    if present.size >= 2:
        if int(num_classes) == 2:
            c1 = labels_list[1]
            y_bin = (yt == c1).astype(np.int64)
            try:
                auroc = float(roc_auc_score(y_bin, probs[:, 1]))
            except ValueError:
                auroc = float("nan")
            try:
                auc_pr = float(average_precision_score(y_bin, probs[:, 1]))
            except ValueError:
                auc_pr = float("nan")
        else:
            aucs, aps = [], []
            for idx, cls in enumerate(labels_list):
                y_bin = (yt == cls).astype(np.int64)
                if y_bin.sum() == 0 or y_bin.sum() == y_bin.size:
                    continue
                try:
                    aucs.append(float(roc_auc_score(y_bin, probs[:, idx])))
                except ValueError:
                    pass
                try:
                    aps.append(float(average_precision_score(y_bin, probs[:, idx])))
                except ValueError:
                    pass
            if aucs:
                auroc = float(np.mean(aucs))
            if aps:
                auc_pr = float(np.mean(aps))

    return {
        "accuracy": acc,
        "balanced_accuracy": ba,
        "normalized_balanced_accuracy": nba,
        "kappa": kappa,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "auroc": auroc,
        "auc_pr": auc_pr,
        "n": int(yt.size),
    }


def _safe_pearson_r(yt: np.ndarray, yp: np.ndarray) -> float:
    if yt.size < 2:
        return float("nan")
    s_t = float(np.std(yt))
    s_p = float(np.std(yp))
    if s_t <= 1e-12 or s_p <= 1e-12:
        return float("nan")
    return float(np.corrcoef(yt, yp)[0, 1])


def regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    subject_ids: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Regression metrics aligned with LaBraM MoBI and NeuroAtlas Brain Age."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")
    err = yp - yt
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    out: Dict[str, float] = {
        "mae": mae,
        "rmse": rmse,
        "r2": float(r2),
        "pearson_r": _safe_pearson_r(yt, yp),
        "n": int(yt.size),
    }
    if subject_ids is not None:
        subjs = np.asarray(subject_ids)
        if subjs.shape[0] != yt.shape[0]:
            raise ValueError("subject_ids length must match y_true")
        s_true, s_pred = [], []
        for s in np.unique(subjs):
            m = subjs == s
            s_true.append(float(yt[m].mean()))
            s_pred.append(float(yp[m].mean()))
        st = np.asarray(s_true, dtype=np.float64)
        sp = np.asarray(s_pred, dtype=np.float64)
        sgap = sp - st
        s_ss_tot = float(np.sum((st - st.mean()) ** 2))
        out["subject_mae"] = float(np.abs(sgap).mean())
        out["subject_rmse"] = float(np.sqrt(np.mean(sgap ** 2)))
        out["subject_r2"] = (
            float(1.0 - np.sum(sgap ** 2) / s_ss_tot) if s_ss_tot > 1e-12 else 0.0
        )
        out["subject_pearson_r"] = _safe_pearson_r(st, sp)
        out["brain_age_gap_mean"] = float(sgap.mean())
        out["brain_age_gap_std"] = float(sgap.std())
    return out


def _hypnogram_features(
    stages: np.ndarray,
    *,
    epoch_seconds: float,
    wake_label: int,
    rem_label: int,
    stage_labels: Sequence[int],
) -> Dict[str, float]:
    n = int(stages.size)
    if n == 0:
        out = {
            "tst_min": float("nan"),
            "tib_min": 0.0,
            "sleep_efficiency": float("nan"),
            "waso_min": float("nan"),
            "sol_min": float("nan"),
            "rem_latency_min": float("nan"),
            "transitions_per_hour": float("nan"),
        }
        for s in stage_labels:
            out[f"frac_stage_{int(s)}"] = float("nan")
        return out
    ep_min = float(epoch_seconds) / 60.0
    tib_min = float(n) * ep_min
    is_sleep = stages != int(wake_label)
    sleep_idx = np.nonzero(is_sleep)[0]
    tst_min = float(sleep_idx.size) * ep_min
    se = tst_min / tib_min if tib_min > 0.0 else float("nan")
    if sleep_idx.size > 0:
        first_s = int(sleep_idx[0])
        last_s = int(sleep_idx[-1])
        sol_min = float(first_s) * ep_min
        waso_min = float(np.sum(stages[first_s : last_s + 1] == int(wake_label))) * ep_min
        rem_idx = np.nonzero(stages[first_s:] == int(rem_label))[0]
        rem_latency_min = float(rem_idx[0]) * ep_min if rem_idx.size > 0 else float("nan")
    else:
        sol_min = float("nan")
        waso_min = float("nan")
        rem_latency_min = float("nan")
    transitions = int(np.sum(stages[1:] != stages[:-1])) if n > 1 else 0
    hours = tib_min / 60.0
    tph = float(transitions) / hours if hours > 0.0 else float("nan")
    out = {
        "tst_min": tst_min,
        "tib_min": tib_min,
        "sleep_efficiency": float(se),
        "waso_min": waso_min,
        "sol_min": sol_min,
        "rem_latency_min": rem_latency_min,
        "transitions_per_hour": tph,
    }
    for s in stage_labels:
        out[f"frac_stage_{int(s)}"] = float(np.mean(stages == int(s)))
    return out


def sleep_hypnogram_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    epoch_seconds: float = 30.0,
    wake_label: int = 0,
    rem_label: int = 4,
    stage_labels: Sequence[int] = (0, 1, 2, 3, 4),
) -> Dict[str, float]:
    """Epoch-level and clinical hypnogram macro-feature errors (NeuroAtlas sleep)."""
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")

    f_true = _hypnogram_features(
        yt,
        epoch_seconds=epoch_seconds,
        wake_label=wake_label,
        rem_label=rem_label,
        stage_labels=stage_labels,
    )
    f_pred = _hypnogram_features(
        yp,
        epoch_seconds=epoch_seconds,
        wake_label=wake_label,
        rem_label=rem_label,
        stage_labels=stage_labels,
    )
    out: Dict[str, float] = {
        "accuracy": float((yt == yp).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(yt, yp))
        if (np.unique(yt).size >= 2 or np.unique(yp).size >= 2)
        else 1.0,
        "n": int(yt.size),
    }
    if not np.isfinite(out["kappa"]):
        out["kappa"] = 0.0
    frac_errs = []
    for key in f_true:
        tv = f_true[key]
        pv = f_pred[key]
        err = abs(pv - tv) if (np.isfinite(tv) and np.isfinite(pv)) else float("nan")
        out[f"true_{key}"] = tv
        out[f"pred_{key}"] = pv
        out[f"{key}_abs_err"] = err
        if key.startswith("frac_stage_") and np.isfinite(err):
            frac_errs.append(err)
    out["stage_frac_mae"] = float(np.mean(frac_errs)) if frac_errs else float("nan")
    return out


def sleep_cohort_hypnogram_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    subject_ids: Sequence[str],
    *,
    epoch_seconds: float = 30.0,
    wake_label: int = 0,
    rem_label: int = 4,
    stage_labels: Sequence[int] = (0, 1, 2, 3, 4),
) -> Dict[str, object]:
    """Aggregate epoch metrics and per-subject clinical hypnogram feature MAEs.

    Assumes rows within each ``subject_id`` are already ordered chronologically.
    """
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    subjs = np.asarray(subject_ids).reshape(-1)
    if not (yt.shape == yp.shape == subjs.shape) or yt.size == 0:
        raise ValueError("y_true, y_pred, and subject_ids must be non-empty and match")

    per_subject: List[Dict[str, object]] = []
    for s in sorted(set(subjs.tolist()), key=str):
        mask = subjs == s
        row: Dict[str, object] = {"subject": str(s)}
        row.update(
            sleep_hypnogram_metrics(
                yt[mask],
                yp[mask],
                epoch_seconds=epoch_seconds,
                wake_label=wake_label,
                rem_label=rem_label,
                stage_labels=stage_labels,
            )
        )
        per_subject.append(row)

    def _nanmean(field: str) -> float:
        vals = [float(r[field]) for r in per_subject if np.isfinite(float(r[field]))]
        return float(np.mean(vals)) if vals else float("nan")

    pooled_kappa = (
        float(cohen_kappa_score(yt, yp))
        if (np.unique(yt).size >= 2 or np.unique(yp).size >= 2)
        else 1.0
    )
    if not np.isfinite(pooled_kappa):
        pooled_kappa = 0.0
    return {
        "n_subjects": len(per_subject),
        "n_epochs": int(yt.size),
        "pooled_accuracy": float((yt == yp).mean()),
        "pooled_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "pooled_macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "pooled_weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "pooled_kappa": pooled_kappa,
        "subject_macro_f1": _nanmean("macro_f1"),
        "subject_kappa": _nanmean("kappa"),
        "tst_min_mae": _nanmean("tst_min_abs_err"),
        "sleep_efficiency_mae": _nanmean("sleep_efficiency_abs_err"),
        "waso_min_mae": _nanmean("waso_min_abs_err"),
        "sol_min_mae": _nanmean("sol_min_abs_err"),
        "rem_latency_min_mae": _nanmean("rem_latency_min_abs_err"),
        "stage_frac_mae": _nanmean("stage_frac_mae"),
        "transitions_per_hour_mae": _nanmean("transitions_per_hour_abs_err"),
        "per_subject": per_subject,
    }


def _merge_intervals(
    starts: np.ndarray,
    ends: np.ndarray,
    merge_gap_sec: float = 0.0,
    min_duration_sec: float = 0.0,
) -> List[Tuple[float, float]]:
    if starts.size == 0:
        return []
    order = np.argsort(starts)
    merged: List[List[float]] = [[float(starts[order[0]]), float(ends[order[0]])]]
    for idx in order[1:]:
        s, e = float(starts[idx]), float(ends[idx])
        if s <= merged[-1][1] + float(merge_gap_sec):
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    if min_duration_sec > 0.0:
        merged = [iv for iv in merged if (iv[1] - iv[0]) >= float(min_duration_sec)]
    return [(iv[0], iv[1]) for iv in merged]


def _score_events(
    pred_events: Sequence[Tuple[float, float]],
    events_sec: Sequence[Tuple[float, float]],
    collar_sec: float,
) -> Tuple[int, int, int]:
    """Return ``(tp_true_events, tp_pred_events, fa_pred_events)`` with collar."""
    col = float(collar_sec)
    tp_true = 0
    for ev_s, ev_e in events_sec:
        if any((ps < ev_e + col) and (pe > ev_s - col) for ps, pe in pred_events):
            tp_true += 1
    tp_pred = 0
    fa_pred = 0
    for ps, pe in pred_events:
        if any((ps < ev_e + col) and (pe > ev_s - col) for ev_s, ev_e in events_sec):
            tp_pred += 1
        else:
            fa_pred += 1
    return tp_true, tp_pred, fa_pred


def szcore_event_metrics(
    window_scores: Sequence[float],
    window_starts_sec: Sequence[float],
    window_ends_sec: Sequence[float],
    events_sec: Sequence[Tuple[float, float]],
    duration_hours: float,
    *,
    threshold: Optional[float] = None,
    collar_sec: float = 30.0,
    merge_gap_sec: float = 90.0,
    min_duration_sec: float = 10.0,
    max_fa_per_hour: float = 10.0,
    num_thresholds: int = 100,
) -> Dict[str, float]:
    """SzCORE-style event-level seizure metrics plus window AUROC/AUC-PR.

    Applies event merging (``merge_gap_sec``), minimum event duration filtering
    (``min_duration_sec``), and symmetric pre/post collar tolerance
    (``collar_sec``).  Also reports the raw :func:`event_sens_at_fa_auc`
    alongside the SzCORE post-processed Event-Sens@FA AUC.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    if duration_hours <= 0.0 or max_fa_per_hour <= 0.0:
        raise ValueError("duration_hours and max_fa_per_hour must be positive")
    scores = np.asarray(window_scores, dtype=np.float64).reshape(-1)
    starts = np.asarray(window_starts_sec, dtype=np.float64).reshape(-1)
    ends = np.asarray(window_ends_sec, dtype=np.float64).reshape(-1)
    if not (scores.shape == starts.shape == ends.shape) or scores.size == 0:
        raise ValueError("window arrays must be non-empty and match in length")

    # Window-level binary truth (overlap with any seizure interval).
    y_win = np.zeros(scores.size, dtype=np.int64)
    for ev_s, ev_e in events_sec:
        y_win |= ((starts < ev_e) & (ends > ev_s)).astype(np.int64)
    window_auroc = float("nan")
    window_auc_pr = float("nan")
    if np.unique(y_win).size >= 2:
        try:
            window_auroc = float(roc_auc_score(y_win, scores))
        except ValueError:
            pass
        try:
            window_auc_pr = float(average_precision_score(y_win, scores))
        except ValueError:
            pass

    raw_auc = event_sens_at_fa_auc(
        window_scores=scores,
        window_starts_sec=starts,
        window_ends_sec=ends,
        events_sec=events_sec,
        duration_hours=duration_hours,
        max_fa_per_hour=max_fa_per_hour,
        num_thresholds=num_thresholds,
    )

    if len(events_sec) == 0:
        thr = float(threshold) if threshold is not None else 0.5
        pos = scores >= thr
        pred_ev = _merge_intervals(starts[pos], ends[pos], merge_gap_sec, min_duration_sec)
        fa_h = len(pred_ev) / float(duration_hours)
        return {
            "event_sens_at_fa_auc_raw": raw_auc,
            "event_sens_at_fa_auc_szcore": 0.0,
            "threshold": thr,
            "event_sensitivity": float("nan"),
            "event_precision": 0.0 if pred_ev else float("nan"),
            "event_f1": float("nan"),
            "n_true_events": 0,
            "n_pred_events": len(pred_ev),
            "fa_count": len(pred_ev),
            "fa_per_hour": fa_h,
            "fa_per_24h": fa_h * 24.0,
            "window_auroc": window_auroc,
            "window_auc_pr": window_auc_pr,
        }

    thresholds = np.unique(
        np.concatenate(
            [
                np.quantile(scores, np.linspace(0.0, 1.0, max(2, int(num_thresholds)))),
                np.array([scores.max() + 1.0]),
            ]
        )
    )[::-1]
    fa_rates: List[float] = []
    sens_vals: List[float] = []
    for thr_i in thresholds:
        pos = scores >= thr_i
        pred_ev = _merge_intervals(starts[pos], ends[pos], merge_gap_sec, min_duration_sec)
        tp_t, _, fa_p = _score_events(pred_ev, events_sec, collar_sec)
        fa_rates.append(fa_p / float(duration_hours))
        sens_vals.append(tp_t / float(len(events_sec)))

    fa_arr = np.asarray(fa_rates, dtype=np.float64)
    sens_arr = np.asarray(sens_vals, dtype=np.float64)
    order = np.argsort(fa_arr)
    fa_arr = fa_arr[order]
    sens_arr = np.maximum.accumulate(sens_arr[order])
    grid_x = [0.0]
    grid_y = [float(sens_arr[0]) if fa_arr[0] <= 0.0 else 0.0]
    for x, y in zip(fa_arr, sens_arr):
        if x <= 0.0:
            grid_y[0] = max(grid_y[0], float(y))
        elif x < max_fa_per_hour:
            grid_x.append(float(x))
            grid_y.append(float(y))
        else:
            y_edge = float(np.interp(max_fa_per_hour, fa_arr, sens_arr))
            grid_x.append(float(max_fa_per_hour))
            grid_y.append(y_edge)
            break
    if grid_x[-1] < max_fa_per_hour:
        grid_x.append(float(max_fa_per_hour))
        grid_y.append(grid_y[-1])
    area = float(np.trapz(grid_y, grid_x)) if hasattr(np, "trapz") else float(np.trapezoid(grid_y, grid_x))
    szcore_auc = float(np.clip(area / float(max_fa_per_hour), 0.0, 1.0))

    thr = float(threshold) if threshold is not None else 0.5
    pos = scores >= thr
    pred_ev = _merge_intervals(starts[pos], ends[pos], merge_gap_sec, min_duration_sec)
    tp_t, tp_p, fa_p = _score_events(pred_ev, events_sec, collar_sec)
    sens = tp_t / float(len(events_sec))
    prec = tp_p / float(len(pred_ev)) if pred_ev else 0.0
    f1 = (2.0 * sens * prec / (sens + prec)) if (sens + prec) > 0.0 else 0.0
    fa_h = fa_p / float(duration_hours)
    return {
        "event_sens_at_fa_auc_raw": raw_auc,
        "event_sens_at_fa_auc_szcore": szcore_auc,
        "threshold": thr,
        "event_sensitivity": float(sens),
        "event_precision": float(prec),
        "event_f1": float(f1),
        "n_true_events": len(events_sec),
        "n_pred_events": len(pred_ev),
        "fa_count": fa_p,
        "fa_per_hour": float(fa_h),
        "fa_per_24h": float(fa_h * 24.0),
        "window_auroc": window_auroc,
        "window_auc_pr": window_auc_pr,
    }


def apply_confound_filter(
    signal: np.ndarray,
    sfreq: float,
    *,
    mode: str = "bakas2025",
    bandpass: Tuple[float, float] = (4.0, 40.0),
    drop_initial_sec: float = 1.0,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply NeuroAtlas / Bakas et al. (2025) ocular & drift confound filtering.

    Supports ``signal`` shaped ``(C, T)`` or ``(B, C, T)``.  In ``"bakas2025"``
    mode applies a zero-phase Butterworth SOS bandpass (default ``4–40 Hz``) and
    drops the first ``drop_initial_sec`` seconds post-cue to remove saccadic
    spike potentials and slow ocular drift.  ``mode="none"`` is a no-op copy.
    """
    arr = np.asarray(signal, dtype=np.float32)
    if mode == "none":
        return arr.copy()
    if mode != "bakas2025":
        raise ValueError(f"unknown confound filter mode {mode!r}; expected 'none' or 'bakas2025'")
    if arr.ndim not in (2, 3):
        raise ValueError(f"signal must be 2D (C, T) or 3D (B, C, T), got {arr.shape}")
    drop_n = max(0, int(round(float(drop_initial_sec) * float(sfreq))))
    if arr.shape[-1] <= drop_n + 4:
        raise ValueError(
            f"signal length {arr.shape[-1]} too short to drop {drop_n} samples ({drop_initial_sec}s)"
        )
    if arr.ndim == 2:
        filt = sos_bandpass_notch(
            arr, sfreq=sfreq, bandpass=bandpass, notch_freqs=(), order=filter_order
        )
        return np.ascontiguousarray(filt[:, drop_n:], dtype=np.float32)
    out = [
        sos_bandpass_notch(
            arr[i], sfreq=sfreq, bandpass=bandpass, notch_freqs=(), order=filter_order
        )[:, drop_n:]
        for i in range(arr.shape[0])
    ]
    return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.float32)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the evaluation command and the exclusion registry."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="NeuralBench model name")
    parser.add_argument("--device", default="eeg", choices=NEURALBENCH_DEVICES)
    parser.add_argument("--subset", default="lite")
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=list(DEFAULT_PROTOCOLS),
        choices=sorted(PROTOCOLS),
    )
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args(argv)

    command = neuralbench_command(
        model=args.model,
        device=args.device,
        subset=args.subset,
        protocols=args.protocols,
        checkpoint=args.checkpoint,
    )
    print("held-out registry ({}):".format(len(heldout_registry())))
    for name in sorted(heldout_registry()):
        print(f"  {name}")
    print("\nrun:")
    print("  " + " ".join(command))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI wrapper
    sys.exit(main())
