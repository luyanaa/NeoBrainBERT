"""Dataset container and deterministic split generators with SHA-256 hashes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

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
]


@dataclass
class BlockedDatasetResult:
    """Structured result emitted when a benchmark dataset is not locally available."""

    dataset_id: str
    expected_dir: str
    reason: str
    instructions: str
    status: str = "blocked_missing_local_data"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "dataset_id": self.dataset_id,
            "expected_dir": self.expected_dir,
            "reason": self.reason,
            "instructions": self.instructions,
        }


@dataclass
class EvalEpochDataset:
    """Standardized epoched EEG evaluation dataset."""

    signals_uv: np.ndarray  # (N, C, T) float32 in microvolts
    channel_names: List[str]
    sfreq: float
    reference_type: str  # 'average' | 'bipolar' | 'linked_ears' | 'unknown'
    labels: np.ndarray  # (N,) int64 for cls, (N,) or (N, D) float32 for reg
    subject_ids: List[str]
    recording_ids: List[str]
    starts_sec: np.ndarray  # (N,) float64
    ends_sec: np.ndarray  # (N,) float64
    task_type: str  # 'classification' | 'regression'
    num_classes: int  # >=2 for classification, 0 for regression
    dataset_id: str
    overlap_status: str
    split_protocol: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sig = np.asarray(self.signals_uv, dtype=np.float32)
        if sig.ndim != 3:
            raise ValueError(f"signals_uv must be (N, C, T), got {sig.shape}")
        n, c, _ = sig.shape
        if c != len(self.channel_names):
            raise ValueError("signals_uv channels must match channel_names")
        if len(self.subject_ids) != n or len(self.recording_ids) != n:
            raise ValueError("subject_ids and recording_ids length must match N")
        lab = np.asarray(self.labels)
        if lab.shape[0] != n:
            raise ValueError("labels length must match N")
        self.signals_uv = sig
        self.channel_names = [str(ch) for ch in self.channel_names]
        self.sfreq = float(self.sfreq)
        self.labels = lab.astype(np.int64) if self.task_type == "classification" else lab.astype(np.float32)
        self.subject_ids = [str(s) for s in self.subject_ids]
        self.recording_ids = [str(r) for r in self.recording_ids]
        self.starts_sec = np.asarray(self.starts_sec, dtype=np.float64).reshape(n)
        self.ends_sec = np.asarray(self.ends_sec, dtype=np.float64).reshape(n)

    def __len__(self) -> int:
        return int(self.signals_uv.shape[0])

    @property
    def unique_subjects(self) -> List[str]:
        return sorted(set(self.subject_ids))

    def subset(self, indices: Sequence[int]) -> "EvalEpochDataset":
        idx = np.asarray(indices, dtype=np.int64)
        return EvalEpochDataset(
            signals_uv=self.signals_uv[idx],
            channel_names=list(self.channel_names),
            sfreq=self.sfreq,
            reference_type=self.reference_type,
            labels=self.labels[idx],
            subject_ids=[self.subject_ids[i] for i in idx.tolist()],
            recording_ids=[self.recording_ids[i] for i in idx.tolist()],
            starts_sec=self.starts_sec[idx],
            ends_sec=self.ends_sec[idx],
            task_type=self.task_type,
            num_classes=self.num_classes,
            dataset_id=self.dataset_id,
            overlap_status=self.overlap_status,
            split_protocol=self.split_protocol,
            metadata=dict(self.metadata),
        )


@dataclass
class SplitSpec:
    """One deterministic train / optional-val / test split."""

    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    val_idx: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def split_fingerprint(splits: Sequence[SplitSpec]) -> str:
    """Stable SHA-256 fingerprint over sorted indices of every split."""
    payload = [
        {
            "name": sp.name,
            "train": sorted(int(i) for i in sp.train_idx.tolist()),
            "val": sorted(int(i) for i in sp.val_idx.tolist()) if sp.val_idx is not None else [],
            "test": sorted(int(i) for i in sp.test_idx.tolist()),
        }
        for sp in splits
    ]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _split_train_val_by_subject(
    train_idx: np.ndarray,
    subject_ids: Sequence[str],
    val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if val_frac <= 0.0:
        return train_idx, None
    subjs = sorted({subject_ids[int(i)] for i in train_idx.tolist()})
    if len(subjs) < 2:
        return train_idx, None
    rng = np.random.default_rng(int(seed))
    perm = list(rng.permutation(subjs))
    n_val = max(1, int(round(len(perm) * float(val_frac))))
    n_val = min(n_val, len(perm) - 1)
    val_set = set(perm[:n_val])
    tr_keep = np.asarray([i for i in train_idx.tolist() if subject_ids[i] not in val_set], dtype=np.int64)
    va_keep = np.asarray([i for i in train_idx.tolist() if subject_ids[i] in val_set], dtype=np.int64)
    if tr_keep.size == 0 or va_keep.size == 0:
        return train_idx, None
    return tr_keep, va_keep


def subject_grouped_kfold_splits(
    subject_ids: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
    val_frac: float = 0.0,
) -> List[SplitSpec]:
    """Deterministic subject-grouped K-fold splits (zero subject leakage)."""
    unique = sorted(set(str(s) for s in subject_ids))
    if len(unique) < 2:
        raise ValueError("subject_grouped_kfold_splits needs >= 2 subjects")
    k = min(int(n_folds), len(unique))
    rng = np.random.default_rng(int(seed))
    shuffled = list(rng.permutation(unique))
    folds: List[set] = [set() for _ in range(k)]
    for idx, subj in enumerate(shuffled):
        folds[idx % k].add(subj)

    str_subjs = [str(s) for s in subject_ids]
    specs: List[SplitSpec] = []
    for f_idx, test_subjs in enumerate(folds):
        test_idx = np.asarray([i for i, s in enumerate(str_subjs) if s in test_subjs], dtype=np.int64)
        raw_train = np.asarray([i for i, s in enumerate(str_subjs) if s not in test_subjs], dtype=np.int64)
        tr_idx, va_idx = _split_train_val_by_subject(raw_train, str_subjs, val_frac, seed + f_idx + 1)
        specs.append(
            SplitSpec(
                name=f"fold_{f_idx}",
                train_idx=tr_idx,
                val_idx=va_idx,
                test_idx=test_idx,
                metadata={"test_subjects": sorted(test_subjs)},
            )
        )
    return specs


def subject_loso_splits(
    subject_ids: Sequence[str],
    *,
    val_frac: float = 0.0,
    seed: int = 42,
) -> List[SplitSpec]:
    """Leave-one-subject-out splits."""
    str_subjs = [str(s) for s in subject_ids]
    unique = sorted(set(str_subjs))
    if len(unique) < 2:
        raise ValueError("subject_loso_splits needs >= 2 subjects")
    specs: List[SplitSpec] = []
    for offset, subj in enumerate(unique):
        test_idx = np.asarray([i for i, s in enumerate(str_subjs) if s == subj], dtype=np.int64)
        raw_train = np.asarray([i for i, s in enumerate(str_subjs) if s != subj], dtype=np.int64)
        tr_idx, va_idx = _split_train_val_by_subject(raw_train, str_subjs, val_frac, seed + offset)
        specs.append(
            SplitSpec(
                name=f"loso_{subj}",
                train_idx=tr_idx,
                val_idx=va_idx,
                test_idx=test_idx,
                metadata={"test_subject": subj},
            )
        )
    return specs


def session_splits(
    session_ids: Sequence[str],
    *,
    train_sessions: Sequence[str],
    test_sessions: Sequence[str],
    subject_ids: Optional[Sequence[str]] = None,
    val_frac: float = 0.0,
    seed: int = 42,
) -> List[SplitSpec]:
    """Session-based split (e.g. BCI IV-2a within-subject Session T -> E)."""
    tr_set = {str(s) for s in train_sessions}
    te_set = {str(s) for s in test_sessions}
    if tr_set & te_set:
        raise ValueError("train_sessions and test_sessions must be disjoint")
    sess = [str(s) for s in session_ids]
    if subject_ids is None:
        raw_train = np.asarray([i for i, s in enumerate(sess) if s in tr_set], dtype=np.int64)
        test_idx = np.asarray([i for i, s in enumerate(sess) if s in te_set], dtype=np.int64)
        if raw_train.size == 0 or test_idx.size == 0:
            raise ValueError("empty train or test session split")
        return [SplitSpec(name="session_pooled", train_idx=raw_train, test_idx=test_idx)]

    subjs = [str(s) for s in subject_ids]
    specs: List[SplitSpec] = []
    for offset, subj in enumerate(sorted(set(subjs))):
        raw_train = np.asarray(
            [i for i, (sb, ss) in enumerate(zip(subjs, sess)) if sb == subj and ss in tr_set],
            dtype=np.int64,
        )
        test_idx = np.asarray(
            [i for i, (sb, ss) in enumerate(zip(subjs, sess)) if sb == subj and ss in te_set],
            dtype=np.int64,
        )
        if raw_train.size == 0 or test_idx.size == 0:
            continue
        va_idx = None
        tr_idx = raw_train
        if val_frac > 0.0 and raw_train.size >= 5:
            rng = np.random.default_rng(int(seed) + offset)
            perm = rng.permutation(raw_train)
            n_val = max(1, int(round(perm.size * float(val_frac))))
            va_idx = np.sort(perm[:n_val])
            tr_idx = np.sort(perm[n_val:])
        specs.append(
            SplitSpec(
                name=f"session_{subj}",
                train_idx=tr_idx,
                val_idx=va_idx,
                test_idx=test_idx,
                metadata={"subject": subj},
            )
        )
    if not specs:
        raise ValueError("no valid per-subject session splits created")
    return specs


def official_patient_splits(
    split_tags: Sequence[str],
    subject_ids: Sequence[str],
    *,
    val_frac: float = 0.2,
    seed: int = 42,
) -> SplitSpec:
    """Official patient-disjoint eval split with 80/20 patient train/val (TUAB/TUEV)."""
    tags = [str(t).strip().lower() for t in split_tags]
    subjs = [str(s) for s in subject_ids]
    eval_idx = np.asarray([i for i, t in enumerate(tags) if t in ("eval", "test")], dtype=np.int64)
    train_pool = np.asarray([i for i, t in enumerate(tags) if t in ("train", "tr")], dtype=np.int64)
    if eval_idx.size == 0 or train_pool.size == 0:
        raise ValueError("official_patient_splits requires both train and eval rows")
    eval_subjs = {subjs[i] for i in eval_idx.tolist()}
    train_subjs = {subjs[i] for i in train_pool.tolist()}
    overlap = eval_subjs & train_subjs
    if overlap:
        raise ValueError(f"patient leakage between train and eval splits: {sorted(overlap)[:5]}")
    tr_idx, va_idx = _split_train_val_by_subject(train_pool, subjs, val_frac, seed)
    return SplitSpec(
        name="official_eval",
        train_idx=tr_idx,
        val_idx=va_idx,
        test_idx=eval_idx,
        metadata={"n_eval_subjects": len(eval_subjs), "n_train_pool_subjects": len(train_subjs)},
    )


def lodo_dataset_splits(dataset_ids: Sequence[str]) -> List[SplitSpec]:
    """Leave-One-Dataset-Out splits reusing ``benchmark.lodo_splits``."""
    from ..benchmark import lodo_splits

    return [
        SplitSpec(
            name=f"lodo_{ds}",
            train_idx=tr,
            test_idx=te,
            metadata={"heldout_dataset": ds},
        )
        for ds, tr, te in lodo_splits(dataset_ids)
    ]
