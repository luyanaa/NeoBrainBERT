"""PhysioNet EEGMMIDB adapter (MI & EC/EO) supporting legacy_21_dev & clean_84."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from ...neuroatlas_adapter import overlap_status_for_dataset
from ...preprocess import (
    preprocess_continuous_recording,
    preprocess_native_recording,
    slice_continuous_epoch,
    slice_native_epoch,
)
from ..schema import BlockedDatasetResult, EvalEpochDataset

__all__ = ["LEGACY_21_SUBJECTS", "load_eegmmidb"]

LEGACY_21_SUBJECTS = (
    1, 3, 5, 19, 26, 28, 29, 34, 38, 39,
    47, 51, 56, 57, 62, 80, 82, 84, 86, 104, 109,
)


def _find_local_edf(raw_dir: Path, subject: int, run: int) -> Optional[Path]:
    sname = f"S{int(subject):03d}"
    rname = f"{sname}R{int(run):02d}.edf"
    candidates = [
        raw_dir / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / sname / rname,
        raw_dir / "files" / "eegmmidb" / "1.0.0" / sname / rname,
        raw_dir / sname / rname,
    ]
    for p in candidates:
        if p.is_file():
            return p
    hits = list(raw_dir.rglob(rname))
    return hits[0] if hits else None


def _resolve_subjects(subset: str, splits_json: Optional[Path]) -> List[int]:
    if subset == "legacy_21_dev":
        return list(LEGACY_21_SUBJECTS)
    if subset == "clean_84":
        p = splits_json or (
            Path(__file__).resolve().parents[4]
            / "evaluation"
            / "ablation_5m_v1"
            / "eegmmidb_splits_v1.json"
        )
        if not p.is_file():
            raise FileNotFoundError(f"clean_84 split manifest missing: {p}")
        payload = json.loads(p.read_text(encoding="utf-8"))
        subjs = payload.get("clean_84_subjects") or payload.get("subjects")
        if not subjs:
            raise ValueError(f"no subject list found in {p}")
        return [int(s) for s in subjs]
    raise ValueError(f"unknown eegmmidb subset {subset!r}; expected 'legacy_21_dev' or 'clean_84'")


def load_eegmmidb(
    *,
    raw_dir: Optional[Union[str, Path]] = None,
    subset: str = "legacy_21_dev",
    task: str = "mi",
    epoch_seconds: float = 4.0,
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    download: bool = False,
    download_dir: Optional[Union[str, Path]] = None,
    splits_json: Optional[Path] = None,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load EEGMMIDB MI (runs 4,8,12) or EC/EO (runs 1,2).

    ``preprocess_mode="raw_epoch"`` returns raw microvolts (backward compatible).
    ``preprocess_mode="recording_v2_1"`` runs single-pass continuous recording
    filtering/resampling/CAR/median-IQR before slicing epochs at 256 Hz.

    Read-only with respect to ``evaluation/protocol_v1/data/eegmmidb_raw``; any
    optional download writes strictly into ``download_dir``.
    """
    import mne

    if preprocess_mode not in ("raw_epoch", "recording_v2_1", "native_p2", "native_p4_mi", "native_p5_slow"):
        raise ValueError(f"unknown preprocess_mode {preprocess_mode!r}")
    if confound_filter not in ("none", "bakas2025"):
        raise ValueError(f"unknown confound_filter {confound_filter!r}")

    repo_root = Path(__file__).resolve().parents[4]
    read_dir = Path(raw_dir) if raw_dir is not None else repo_root / "evaluation" / "protocol_v1" / "data" / "eegmmidb_raw"
    dl_dir = Path(download_dir) if download_dir is not None else repo_root / "evaluation" / "alignment_v2" / "data" / "eegmmidb_raw"

    if task == "mi":
        runs = (4, 8, 12)
    elif task == "rest":
        runs = (1, 2)
    else:
        raise ValueError(f"task must be 'mi' or 'rest', got {task!r}")

    subjects = _resolve_subjects(subset, splits_json)
    signals: List[np.ndarray] = []
    ch_valids: List[np.ndarray] = []
    rms_feats: List[np.ndarray] = []
    labels: List[int] = []
    subj_ids: List[str] = []
    rec_ids: List[str] = []
    starts: List[float] = []
    ends: List[float] = []
    ch_names: Optional[List[str]] = None
    sfreq_ref: Optional[float] = None
    missing: List[str] = []

    use_v21 = preprocess_mode == "recording_v2_1"
    use_native = preprocess_mode in ("native_p2", "native_p4_mi", "native_p5_slow")
    use_preproc = use_v21 or use_native
    if preprocess_mode == "native_p4_mi":
        bp, notches, drop_sec, proto_tag = (8.0, 30.0), (), 0.0, "P4_mi"
    elif preprocess_mode == "native_p5_slow":
        bp, notches, drop_sec, proto_tag = (0.5, 4.0), (), 0.0, "P5_slow"
    elif confound_filter == "bakas2025":
        bp, notches, drop_sec, proto_tag = (4.0, 40.0), (), 1.0, "P3_clean"
    else:
        bp, notches, drop_sec, proto_tag = (0.5, 45.0), (50.0, 60.0), 0.0, ("P2_native" if use_native else preprocess_mode)

    for subj in subjects:
        for run in runs:
            edf = _find_local_edf(read_dir, subj, run)
            if edf is None and dl_dir.is_dir():
                edf = _find_local_edf(dl_dir, subj, run)
            if edf is None and download:
                dl_dir.mkdir(parents=True, exist_ok=True)
                files = mne.datasets.eegbci.load_data(
                    subj, [run], path=str(dl_dir), update_path=False, verbose=False
                )
                if files:
                    edf = Path(files[0])
            if edf is None:
                missing.append(f"S{subj:03d}R{run:02d}")
                continue

            raw = mne.io.read_raw_edf(str(edf), preload=True, verbose=False)
            mne.datasets.eegbci.standardize(raw)
            raw.pick("eeg")
            sfreq = float(raw.info["sfreq"])
            if sfreq < 159.0:
                continue
            if ch_names is None:
                ch_names = list(raw.ch_names)
                sfreq_ref = sfreq
            elif list(raw.ch_names) != ch_names or abs(sfreq - sfreq_ref) > 1e-3:
                continue

            # MNE returns Volts; convert to microvolts.
            data_uv = (raw.get_data() * 1e6).astype(np.float32)
            rec_preproc = None
            native_qc = None
            if use_v21:
                rec_preproc = preprocess_continuous_recording(
                    data_uv, sfreq=sfreq, reference_type="average",
                    target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
                )
            elif use_native:
                native_qc = preprocess_native_recording(
                    data_uv, sfreq=sfreq, reference_type="average",
                    target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
                    window_seconds=15.0, allow_sparse=False,
                )
            ep_len = int(round(float(epoch_seconds) * sfreq))
            rec_id = f"eegmmidb_S{subj:03d}R{run:02d}"

            if task == "mi":
                events, event_id = mne.events_from_annotations(raw, verbose=False)
                t1_id = event_id.get("T1")
                t2_id = event_id.get("T2")
                if t1_id is None or t2_id is None:
                    continue
                for ev in events:
                    code = int(ev[2])
                    if code == t1_id:
                        y = 0
                    elif code == t2_id:
                        y = 1
                    else:
                        continue
                    onset = int(ev[0])
                    if onset + ep_len > data_uv.shape[-1]:
                        continue
                    if rec_preproc is not None:
                        ep, cv, rf = slice_continuous_epoch(
                            rec_preproc, data_uv, onset, ep_len, drop_initial_sec=drop_sec
                        )
                        signals.append(ep)
                        ch_valids.append(cv)
                        rms_feats.append(rf)
                    elif native_qc is not None:
                        ep, cv, rf = slice_native_epoch(
                            native_qc, sfreq, onset, ep_len, drop_initial_sec=drop_sec
                        )
                        signals.append(ep)
                        ch_valids.append(cv)
                        rms_feats.append(rf)
                    else:
                        signals.append(data_uv[:, onset : onset + ep_len])
                    labels.append(y)
                    subj_ids.append(f"S{subj:03d}")
                    rec_ids.append(rec_id)
                    starts.append(float(onset) / sfreq)
                    ends.append(float(onset + ep_len) / sfreq)
            else:
                y = 0 if run == 1 else 1
                n_ep = data_uv.shape[-1] // ep_len
                for k in range(n_ep):
                    onset = k * ep_len
                    if rec_preproc is not None:
                        ep, cv, rf = slice_continuous_epoch(
                            rec_preproc, data_uv, onset, ep_len, drop_initial_sec=drop_sec
                        )
                        signals.append(ep)
                        ch_valids.append(cv)
                        rms_feats.append(rf)
                    elif native_qc is not None:
                        ep, cv, rf = slice_native_epoch(
                            native_qc, sfreq, onset, ep_len, drop_initial_sec=drop_sec
                        )
                        signals.append(ep)
                        ch_valids.append(cv)
                        rms_feats.append(rf)
                    else:
                        signals.append(data_uv[:, onset : onset + ep_len])
                    labels.append(y)
                    subj_ids.append(f"S{subj:03d}")
                    rec_ids.append(rec_id)
                    starts.append(float(onset) / sfreq)
                    ends.append(float(onset + ep_len) / sfreq)

    if not signals or ch_names is None or sfreq_ref is None:
        return BlockedDatasetResult(
            dataset_id=f"eegmmidb_{task}",
            expected_dir=str(read_dir),
            reason=f"no EEGMMIDB EDF files loaded ({len(missing)} missing)",
            instructions=(
                "Pass download=True with download_dir=evaluation/alignment_v2/data/eegmmidb_raw "
                "or point raw_dir to an existing PhysioNet EEGMMIDB mirror."
            ),
        )

    meta = {
        "task": task,
        "runs": list(runs),
        "missing_files": missing,
        "epoch_seconds": epoch_seconds,
        "preprocess_mode": preprocess_mode,
        "confound_filter": confound_filter,
        "protocol": proto_tag,
    }
    if use_preproc:
        meta["preproc_applied"] = "native_p2" if use_native else "recording_v2_1"
        meta["channel_valid"] = np.stack(ch_valids, axis=0)
        meta["rms_feat"] = np.stack(rms_feats, axis=0)

    return EvalEpochDataset(
        signals_uv=np.stack(signals, axis=0),
        channel_names=ch_names,
        sfreq=256.0 if use_preproc else sfreq_ref,
        reference_type="average",
        labels=np.asarray(labels, dtype=np.int64),
        subject_ids=subj_ids,
        recording_ids=rec_ids,
        starts_sec=np.asarray(starts, dtype=np.float64),
        ends_sec=np.asarray(ends, dtype=np.float64),
        task_type="classification",
        num_classes=2,
        dataset_id="eegmmidb",
        overlap_status=overlap_status_for_dataset("eegmmidb"),
        split_protocol=subset,
        metadata=meta,
    )
