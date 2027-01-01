"""TUH Abnormal (TUAB) and TUH Events (TUEV) adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ...neuroatlas_adapter import overlap_status_for_dataset
from ..schema import BlockedDatasetResult, EvalEpochDataset

__all__ = ["TUEV_LABELS", "load_tuab", "load_tuev"]

# Standard TUH TUEV 6-class labels (1..6 -> 0..5).
TUEV_LABELS: Dict[int, str] = {
    0: "spsw",
    1: "gped",
    2: "pled",
    3: "eyem",
    4: "artf",
    5: "bckg",
}

_TUH_10_20_FALLBACK = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]


def _pick_tuh_channels(ch_names: List[str]) -> List[str]:
    clean = []
    for ch in ch_names:
        up = ch.upper()
        if any(tok in up for tok in ("EKG", "ECG", "EMG", "EOG", "PHOTIC", "IBI", "BURST", "SUPPR", "STATUS")):
            continue
        clean.append(ch)
    return clean


def load_tuab(
    *,
    data_dir: Union[str, Path],
    window_seconds: float = 10.0,
    max_windows_per_file: int = 12,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load official TUAB ``edf/{train,eval}/{normal,abnormal}`` hierarchy."""
    import mne

    root = Path(data_dir)
    if not root.is_dir() or not list(root.rglob("*.edf")):
        return BlockedDatasetResult(
            dataset_id="tuab",
            expected_dir=str(root),
            reason="TUAB directory is absent or contains no .edf files",
            instructions=(
                "Register free at https://isip.piconepress.com/projects/nedc/forms/tuh_eeg.php "
                f"and run: rsync -auxv <user>@www.isip.piconepress.com:data/tuh_eeg/tuh_eeg_abnormal/v3.0.1/ {root}/"
            ),
        )

    sigs, ys, subjs, recs, sts, ens, tags = [], [], [], [], [], [], []
    common_ch: Optional[List[str]] = None
    sfreq_ref = 250.0
    for split_tag in ("train", "eval"):
        for label_name, y_val in (("normal", 0), ("abnormal", 1)):
            folder = root / "edf" / split_tag / label_name
            if not folder.is_dir():
                continue
            for edf in sorted(folder.rglob("*.edf")):
                raw = mne.io.read_raw_edf(str(edf), preload=True, verbose=False)
                chs = _pick_tuh_channels(list(raw.ch_names))
                if common_ch is None:
                    common_ch = chs
                    sfreq_ref = float(raw.info["sfreq"])
                elif not all(c in raw.ch_names for c in common_ch):
                    continue
                raw.pick(common_ch)
                fs = float(raw.info["sfreq"])
                data_uv = (raw.get_data() * 1e6).astype(np.float32)
                win_n = int(round(window_seconds * fs))
                if data_uv.shape[1] < win_n:
                    continue
                n_w = min(max_windows_per_file, data_uv.shape[1] // win_n)
                # Extract patient id from TUH naming: aaaaXXXX_s001_t000.edf
                patient_id = edf.stem.split("_")[0]
                for k in range(n_w):
                    onset = k * win_n
                    sigs.append(data_uv[:, onset : onset + win_n])
                    ys.append(y_val)
                    subjs.append(patient_id)
                    recs.append(edf.stem)
                    sts.append(float(onset) / fs)
                    ens.append(float(onset + win_n) / fs)
                    tags.append(split_tag)

    if not sigs or common_ch is None:
        return BlockedDatasetResult(
            dataset_id="tuab",
            expected_dir=str(root),
            reason="no valid TUAB EDF epochs matched official edf/{train,eval}/{normal,abnormal} layout",
            instructions=f"Verify TUAB v3.0.1 directory structure under {root}/edf/.",
        )

    return EvalEpochDataset(
        signals_uv=np.stack(sigs, axis=0),
        channel_names=common_ch,
        sfreq=sfreq_ref,
        reference_type="average",
        labels=np.asarray(ys, dtype=np.int64),
        subject_ids=subjs,
        recording_ids=recs,
        starts_sec=np.asarray(sts, dtype=np.float64),
        ends_sec=np.asarray(ens, dtype=np.float64),
        task_type="classification",
        num_classes=2,
        dataset_id="tuab",
        overlap_status=overlap_status_for_dataset("tuab"),
        split_protocol="official_eval_plus_80_20_patient",
        metadata={"split_tags": tags, "window_seconds": float(window_seconds)},
    )


def _parse_tuev_rec(rec_path: Path) -> List[Tuple[float, float, int]]:
    out: List[Tuple[float, float, int]] = []
    for line in rec_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            st = float(parts[1])
            en = float(parts[2])
            cls_raw = int(float(parts[3]))
        except ValueError:
            continue
        if 1 <= cls_raw <= 6 and en > st:
            out.append((st, en, cls_raw - 1))
    return out


def load_tuev(
    *,
    data_dir: Union[str, Path],
    window_seconds: float = 5.0,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load official TUEV ``edf/{train,eval}`` EDF + ``.rec`` 6-class annotations."""
    import mne

    root = Path(data_dir)
    if not root.is_dir() or not list(root.rglob("*.edf")):
        return BlockedDatasetResult(
            dataset_id="tuev",
            expected_dir=str(root),
            reason="TUEV directory is absent or contains no .edf files",
            instructions=(
                "Register free at https://isip.piconepress.com/projects/nedc/forms/tuh_eeg.php "
                f"and run: rsync -auxv <user>@www.isip.piconepress.com:data/tuh_eeg/tuh_eeg_events/v2.0.1/ {root}/"
            ),
        )

    sigs, ys, subjs, recs, sts, ens, tags = [], [], [], [], [], [], []
    common_ch: Optional[List[str]] = None
    sfreq_ref = 250.0
    for split_tag in ("train", "eval"):
        folder = root / "edf" / split_tag
        if not folder.is_dir():
            continue
        for edf in sorted(folder.rglob("*.edf")):
            rec_path = edf.with_suffix(".rec")
            if not rec_path.is_file():
                continue
            ann = _parse_tuev_rec(rec_path)
            if not ann:
                continue
            raw = mne.io.read_raw_edf(str(edf), preload=True, verbose=False)
            chs = _pick_tuh_channels(list(raw.ch_names))
            if common_ch is None:
                common_ch = chs
                sfreq_ref = float(raw.info["sfreq"])
            elif not all(c in raw.ch_names for c in common_ch):
                continue
            raw.pick(common_ch)
            fs = float(raw.info["sfreq"])
            data_uv = (raw.get_data() * 1e6).astype(np.float32)
            win_n = int(round(window_seconds * fs))
            patient_id = edf.stem.split("_")[0]
            for st_s, en_s, y_val in ann:
                mid = 0.5 * (st_s + en_s)
                onset = max(0, min(data_uv.shape[1] - win_n, int(round((mid - 0.5 * window_seconds) * fs))))
                if onset < 0 or onset + win_n > data_uv.shape[1]:
                    continue
                sigs.append(data_uv[:, onset : onset + win_n])
                ys.append(y_val)
                subjs.append(patient_id)
                recs.append(edf.stem)
                sts.append(float(onset) / fs)
                ens.append(float(onset + win_n) / fs)
                tags.append(split_tag)

    if not sigs or common_ch is None:
        return BlockedDatasetResult(
            dataset_id="tuev",
            expected_dir=str(root),
            reason="no valid TUEV EDF+.rec epochs found",
            instructions=f"Verify TUEV v2.0.1 directory structure under {root}/edf/.",
        )

    return EvalEpochDataset(
        signals_uv=np.stack(sigs, axis=0),
        channel_names=common_ch,
        sfreq=sfreq_ref,
        reference_type="average",
        labels=np.asarray(ys, dtype=np.int64),
        subject_ids=subjs,
        recording_ids=recs,
        starts_sec=np.asarray(sts, dtype=np.float64),
        ends_sec=np.asarray(ens, dtype=np.float64),
        task_type="classification",
        num_classes=6,
        dataset_id="tuev",
        overlap_status=overlap_status_for_dataset("tuev"),
        split_protocol="official_eval_plus_80_20_patient",
        metadata={"split_tags": tags, "class_names": TUEV_LABELS, "window_seconds": float(window_seconds)},
    )
