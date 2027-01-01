"""Unified multi-dataset evaluation suite aligned with LaBraM, EEGPT, and NeuroAtlas."""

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
from .stats import (
    bonferroni_equivalence_ci,
    holm_adjust,
    paired_subject_bootstrap,
)
from .baselines import CSPLDABaseline, EEGNetBaseline

__all__ = [
    "BlockedDatasetResult",
    "EvalEpochDataset",
    "SplitSpec",
    "split_fingerprint",
    "subject_grouped_kfold_splits",
    "subject_loso_splits",
    "session_splits",
    "official_patient_splits",
    "lodo_dataset_splits",
    "paired_subject_bootstrap",
    "holm_adjust",
    "bonferroni_equivalence_ci",
    "CSPLDABaseline",
    "EEGNetBaseline",
]
