"""Adapters for ISRUC-Sleep, FACED, SEED-V, and generic Brain-Age/MoBI regression."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ...neuroatlas_adapter import overlap_status_for_dataset
from ..schema import BlockedDatasetResult, EvalEpochDataset

__all__ = ["load_isruc_sleep", "load_faced", "load_seed_v", "load_brain_age_csv"]

_ISRUC_CHANNELS = ["C3-A2", "C4-A1", "F3-A2", "F4-A1", "O1-A2", "O2-A1"]
_SEED_V_CHANNELS = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ",
    "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2",
    "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
    "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ",
    "O2", "CB2",
]


def load_isruc_sleep(
    *,
    data_dir: Union[str, Path],
    epoch_seconds: float = 30.0,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load ISRUC-Sleep (6ch bipolar, 200 Hz, 30 s AASM 5-class) when available locally."""
    import mne

    root = Path(data_dir)
    if not root.is_dir() or not list(root.rglob("*.rec")):
        return BlockedDatasetResult(
            dataset_id="isruc_sleep",
            expected_dir=str(root),
            reason="ISRUC-Sleep directory is absent or has no .rec/.txt label files",
            instructions=(
                f"Download ISRUC-Sleep cohort I/II/III from https://sleeptight.isr.uc.pt/ "
                f"(or NEMAR nm000111) into {root}."
            ),
        )
    sigs, ys, subjs, recs, sts, ens = [], [], [], [], [], []
    for rec_file in sorted(root.rglob("*.rec")):
        label_file = rec_file.with_name(f"{rec_file.stem}_1.txt")
        if not label_file.is_file():
            continue
        labels = [int(x) for x in label_file.read_text().split() if x.isdigit()]
        # Remap ISRUC stage 5 (REM) -> 4.
        labels = [4 if y == 5 else y for y in labels if y in (0, 1, 2, 3, 5)]
        raw = mne.io.read_raw_edf(str(rec_file), preload=True, verbose=False)
        picks = [ch for ch in _ISRUC_CHANNELS if ch in raw.ch_names]
        if len(picks) < 2:
            continue
        raw.pick(picks)
        fs = float(raw.info["sfreq"])
        data_uv = (raw.get_data() * 1e6).astype(np.float32)
        ep_n = int(round(epoch_seconds * fs))
        n_ep = min(len(labels), data_uv.shape[1] // ep_n)
        for k in range(n_ep):
            onset = k * ep_n
            sigs.append(data_uv[:, onset : onset + ep_n])
            ys.append(labels[k])
            subjs.append(rec_file.parent.name)
            recs.append(rec_file.stem)
            sts.append(float(k) * epoch_seconds)
            ens.append(float(k + 1) * epoch_seconds)
    if not sigs:
        return BlockedDatasetResult(
            dataset_id="isruc_sleep",
            expected_dir=str(root),
            reason="no matched ISRUC-Sleep .rec + _1.txt epochs found",
            instructions=f"Verify extracted ISRUC-Sleep structure under {root}.",
        )
    return EvalEpochDataset(
        signals_uv=np.stack(sigs, axis=0),
        channel_names=list(picks),
        sfreq=fs,
        reference_type="bipolar",
        labels=np.asarray(ys, dtype=np.int64),
        subject_ids=subjs,
        recording_ids=recs,
        starts_sec=np.asarray(sts, dtype=np.float64),
        ends_sec=np.asarray(ens, dtype=np.float64),
        task_type="classification",
        num_classes=5,
        dataset_id="isruc_sleep",
        overlap_status=overlap_status_for_dataset("isruc_sleep"),
        split_protocol="subject_grouped_5fold_and_lodo",
        metadata={"epoch_seconds": float(epoch_seconds)},
    )


def load_faced(
    *,
    data_dir: Union[str, Path],
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load FACED (123 subjects, 32ch, 250 Hz, 9-class emotion) from preprocessed NPZ/NPY."""
    root = Path(data_dir)
    manifest = root / "faced_epochs.npz"
    if not manifest.is_file():
        return BlockedDatasetResult(
            dataset_id="faced",
            expected_dir=str(root),
            reason="FACED processed bundle (faced_epochs.npz) not present locally",
            instructions=(
                f"Obtain FACED (Synapse syn50614194, free registration) and place "
                f"faced_epochs.npz (signals_uv, labels, subject_ids, channel_names, sfreq) in {root}."
            ),
        )
    with np.load(str(manifest), allow_pickle=False) as z:
        sig = z["signals_uv"].astype(np.float32)
        y = z["labels"].astype(np.int64)
        subjs = [str(s) for s in z["subject_ids"].tolist()]
        chs = [str(c) for c in z["channel_names"].tolist()]
        sfreq = float(z["sfreq"].item())
    n = sig.shape[0]
    dur = float(sig.shape[-1]) / sfreq
    return EvalEpochDataset(
        signals_uv=sig,
        channel_names=chs,
        sfreq=sfreq,
        reference_type="average",
        labels=y,
        subject_ids=subjs,
        recording_ids=subjs,
        starts_sec=np.zeros(n, dtype=np.float64),
        ends_sec=np.full(n, dur, dtype=np.float64),
        task_type="classification",
        num_classes=9,
        dataset_id="faced",
        overlap_status=overlap_status_for_dataset("faced"),
        split_protocol="subject_grouped_5fold",
    )


def load_seed_v(
    *,
    data_dir: Union[str, Path],
    split_protocol: str = "subject_disjoint",
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load SEED-V (5-class emotion).

    Primary protocol is ``"subject_disjoint"``.  ``"non_subject_disjoint_labram_parity"``
    reproduces LaBraM's trial-level 5:5:5 split across subjects and MUST always
    be labeled explicitly as non-subject-disjoint parity.
    """
    if split_protocol not in ("subject_disjoint", "non_subject_disjoint_labram_parity"):
        raise ValueError(f"unsupported split_protocol {split_protocol!r}")
    root = Path(data_dir)
    bundle = root / "seed_v_epochs.npz"
    if not bundle.is_file():
        return BlockedDatasetResult(
            dataset_id="seed_v",
            expected_dir=str(root),
            reason="SEED-V bundle (seed_v_epochs.npz) not present locally",
            instructions=(
                f"Apply at https://bcmi.sjtu.edu.cn/ApplicationForm/apply_form (signed license), "
                f"then save seed_v_epochs.npz into {root}."
            ),
        )
    with np.load(str(bundle), allow_pickle=False) as z:
        sig = z["signals_uv"].astype(np.float32)
        y = z["labels"].astype(np.int64)
        subjs = [str(s) for s in z["subject_ids"].tolist()]
        chs = [str(c) for c in z["channel_names"].tolist()] if "channel_names" in z.files else list(_SEED_V_CHANNELS)
        sfreq = float(z["sfreq"].item())
        trial_ids = z["trial_ids"].astype(np.int64) if "trial_ids" in z.files else np.arange(sig.shape[0])
    n = sig.shape[0]
    dur = float(sig.shape[-1]) / sfreq
    return EvalEpochDataset(
        signals_uv=sig,
        channel_names=chs,
        sfreq=sfreq,
        reference_type="average",
        labels=y,
        subject_ids=subjs,
        recording_ids=[f"{s}_t{int(t)}" for s, t in zip(subjs, trial_ids)],
        starts_sec=np.zeros(n, dtype=np.float64),
        ends_sec=np.full(n, dur, dtype=np.float64),
        task_type="classification",
        num_classes=5,
        dataset_id="seed_v",
        overlap_status=overlap_status_for_dataset("seed_v"),
        split_protocol=split_protocol,
        metadata={"trial_ids": trial_ids.tolist()},
    )


def load_brain_age_csv(
    *,
    data_dir: Union[str, Path],
    dataset_id: str = "caueeg",
    manifest_name: str = "manifest.csv",
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load generic Brain-Age / continuous regression cohort from CSV + NPY/EDF rows.

    Expected CSV columns: ``path,subject_id,age[,sfreq,channel_names,reference_type]``.
    """
    root = Path(data_dir)
    csv_path = root / manifest_name
    if not csv_path.is_file():
        return BlockedDatasetResult(
            dataset_id=dataset_id,
            expected_dir=str(root),
            reason=f"regression manifest {csv_path} not present locally",
            instructions=(
                f"For CAUEEG submit ethics approval form via https://github.com/ipis-mjkim/caueeg-dataset "
                f"or supply {manifest_name} (columns: path,subject_id,age,sfreq,channel_names) in {root}."
            ),
        )
    sigs, ages, subjs, recs = [], [], [], []
    ch_names: Optional[List[str]] = None
    sfreq_ref = 256.0
    ref_type = "average"
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fpath = Path(row["path"])
            if not fpath.is_absolute():
                fpath = root / fpath
            if not fpath.is_file():
                continue
            if fpath.suffix.lower() == ".npy":
                arr = np.load(str(fpath)).astype(np.float32)
            else:
                import mne

                raw = mne.io.read_raw(str(fpath), preload=True, verbose=False)
                arr = (raw.get_data() * 1e6).astype(np.float32)
                if ch_names is None:
                    ch_names = list(raw.ch_names)
                sfreq_ref = float(raw.info["sfreq"])
            if row.get("channel_names") and ch_names is None:
                ch_names = [c.strip() for c in row["channel_names"].split(";")]
            if row.get("sfreq"):
                sfreq_ref = float(row["sfreq"])
            if row.get("reference_type"):
                ref_type = row["reference_type"].strip()
            sigs.append(arr)
            ages.append(float(row["age"]))
            subjs.append(str(row["subject_id"]))
            recs.append(fpath.stem)
    if not sigs or ch_names is None:
        return BlockedDatasetResult(
            dataset_id=dataset_id,
            expected_dir=str(root),
            reason=f"no loadable regression rows in {csv_path}",
            instructions=f"Check file paths and columns in {csv_path}.",
        )
    n = len(sigs)
    dur = float(sigs[0].shape[-1]) / sfreq_ref
    return EvalEpochDataset(
        signals_uv=np.stack(sigs, axis=0),
        channel_names=ch_names,
        sfreq=sfreq_ref,
        reference_type=ref_type,
        labels=np.asarray(ages, dtype=np.float32),
        subject_ids=subjs,
        recording_ids=recs,
        starts_sec=np.zeros(n, dtype=np.float64),
        ends_sec=np.full(n, dur, dtype=np.float64),
        task_type="regression",
        num_classes=0,
        dataset_id=dataset_id,
        overlap_status=overlap_status_for_dataset(dataset_id),
        split_protocol="subject_grouped_5fold_and_lodo",
    )
