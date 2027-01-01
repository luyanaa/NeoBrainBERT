"""PhysioNet Sleep-EDF Expanded adapter (2ch bipolar, 100 Hz, 30 s AASM 5-class)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ...neuroatlas_adapter import overlap_status_for_dataset
from ...preprocess import (
    preprocess_continuous_recording,
    preprocess_native_recording,
    slice_continuous_epoch,
    slice_native_epoch,
)
from ..schema import BlockedDatasetResult, EvalEpochDataset

__all__ = ["SLEEP_EDF_STAGE_MAP", "SLEEP_EDF_CHANNELS", "load_sleep_edf"]

SLEEP_EDF_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]

# R&K -> AASM 5-class (0=W, 1=N1, 2=N2, 3=N3/S4, 4=REM).
SLEEP_EDF_STAGE_MAP: Dict[str, int] = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def load_sleep_edf(
    *,
    data_dir: Union[str, Path],
    subjects: Sequence[int] = tuple(range(20)),
    recordings: Sequence[int] = (1,),
    epoch_seconds: float = 30.0,
    trim_wake_minutes: float = 30.0,
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    download: bool = False,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load Sleep-EDF Expanded recordings using MNE's ``sleep_physionet.age`` fetcher.

    Preserves chronological epoch order within each subject so
    ``sleep_cohort_hypnogram_metrics`` computes exact TST, SE, WASO, SOL, and
    REM latency.  Always tags ``reference_type="bipolar"``.
    """
    import mne

    if preprocess_mode not in ("raw_epoch", "recording_v2_1", "native_p2", "native_p4_mi", "native_p5_slow"):
        raise ValueError(f"unknown preprocess_mode {preprocess_mode!r}")
    if confound_filter not in ("none", "bakas2025"):
        raise ValueError(f"unknown confound_filter {confound_filter!r}")
    use_v21 = preprocess_mode == "recording_v2_1"
    use_native = preprocess_mode in ("native_p2", "native_p4_mi", "native_p5_slow")
    use_preproc = use_v21 or use_native
    if preprocess_mode == "native_p4_mi":
        bp, notches, drop_sec = (8.0, 30.0), (), 0.0
    elif preprocess_mode == "native_p5_slow":
        bp, notches, drop_sec = (0.5, 4.0), (), 0.0
    elif confound_filter == "bakas2025":
        bp, notches, drop_sec = (4.0, 40.0), (), 1.0
    else:
        bp, notches, drop_sec = (0.5, 45.0), (50.0, 60.0), 0.0

    root = Path(data_dir)
    if not download and not root.exists():
        return BlockedDatasetResult(
            dataset_id="sleep_edf",
            expected_dir=str(root),
            reason="Sleep-EDF data directory does not exist locally",
            instructions=(
                f"Call load_sleep_edf(data_dir={root}, download=True) or fetch "
                "PhysioNet sleep-edfx/1.0.0/ via MNE."
            ),
        )

    if download:
        root.mkdir(parents=True, exist_ok=True)
        pairs = mne.datasets.sleep_physionet.age.fetch_data(
            subjects=list(subjects),
            recording=list(recordings),
            path=str(root),
        )
    else:
        psg_files = sorted(root.rglob("*-PSG.edf"))
        hyp_files = sorted(root.rglob("*-Hypnogram.edf"))
        hyp_by_key = {p.name[:7]: p for p in hyp_files}
        pairs = [[str(p), str(hyp_by_key[p.name[:7]])] for p in psg_files if p.name[:7] in hyp_by_key]

    if not pairs:
        return BlockedDatasetResult(
            dataset_id="sleep_edf",
            expected_dir=str(root),
            reason="no matched PSG/Hypnogram EDF pairs found",
            instructions=f"Ensure *-PSG.edf and *-Hypnogram.edf exist under {root}.",
        )

    all_sig: List[np.ndarray] = []
    all_cv: List[np.ndarray] = []
    all_rf: List[np.ndarray] = []
    all_y: List[int] = []
    subj_ids: List[str] = []
    rec_ids: List[str] = []
    starts: List[float] = []
    ends: List[float] = []
    sfreq_ref = 100.0

    for psg_path, hyp_path in pairs:
        psg = mne.io.read_raw_edf(psg_path, stim_channel=None, preload=True, verbose=False)
        annot = mne.read_annotations(hyp_path)
        psg.set_annotations(annot, emit_warning=False)
        missing_ch = [ch for ch in SLEEP_EDF_CHANNELS if ch not in psg.ch_names]
        if missing_ch:
            continue
        psg.pick(SLEEP_EDF_CHANNELS)
        sfreq = float(psg.info["sfreq"])
        sfreq_ref = sfreq
        events, event_id = mne.events_from_annotations(
            psg,
            event_id={k: v for k, v in SLEEP_EDF_STAGE_MAP.items() if k in annot.description},
            chunk_duration=float(epoch_seconds),
            verbose=False,
        )
        if events.size == 0:
            continue
        # Remap MNE event codes to canonical 0..4 AASM indices.
        inv_map = {v: SLEEP_EDF_STAGE_MAP[k] for k, v in event_id.items() if k in SLEEP_EDF_STAGE_MAP}
        y_seq = np.asarray([inv_map[int(c)] for c in events[:, 2]], dtype=np.int64)
        onsets = events[:, 0]
        ep_len = int(round(float(epoch_seconds) * sfreq))

        # Keep only in-bounds epochs.
        data_uv = (psg.get_data() * 1e6).astype(np.float32)
        del psg
        keep = (onsets >= 0) & (onsets + ep_len <= data_uv.shape[1])
        onsets = onsets[keep]
        y_seq = y_seq[keep]
        if y_seq.size == 0:
            del data_uv
            gc.collect()
            continue

        # Standard 30-min pre/post sleep wake trim (Supratak et al. / DeepSleepNet).
        sleep_idx = np.nonzero(y_seq != 0)[0]
        if sleep_idx.size > 0 and trim_wake_minutes > 0:
            pad_ep = int(round(float(trim_wake_minutes) * 60.0 / float(epoch_seconds)))
            lo = max(0, int(sleep_idx[0]) - pad_ep)
            hi = min(y_seq.size, int(sleep_idx[-1]) + pad_ep + 1)
            onsets = onsets[lo:hi]
            y_seq = y_seq[lo:hi]

        rec_preproc = None
        native_qc = None
        if use_v21:
            rec_preproc = preprocess_continuous_recording(
                data_uv, sfreq=sfreq, reference_type="bipolar",
                target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
            )
        elif use_native:
            native_qc = preprocess_native_recording(
                data_uv, sfreq=sfreq, reference_type="bipolar",
                target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
                window_seconds=15.0, allow_sparse=True,
            )

        rec_stem = Path(psg_path).name.replace("-PSG.edf", "")
        subj = rec_stem[:5]  # e.g. SC400
        for onset, stage in zip(onsets.tolist(), y_seq.tolist()):
            if rec_preproc is not None:
                ep, cv, rf = slice_continuous_epoch(
                    rec_preproc, data_uv, onset, ep_len, drop_initial_sec=drop_sec
                )
                all_sig.append(ep)
                all_cv.append(cv)
                all_rf.append(rf)
            elif native_qc is not None:
                ep, cv, rf = slice_native_epoch(
                    native_qc, sfreq, onset, ep_len, drop_initial_sec=drop_sec
                )
                all_sig.append(ep)
                all_cv.append(cv)
                all_rf.append(rf)
            else:
                all_sig.append(data_uv[:, onset : onset + ep_len])
            all_y.append(int(stage))
            subj_ids.append(subj)
            rec_ids.append(rec_stem)
            starts.append(float(onset) / sfreq)
            ends.append(float(onset + ep_len) / sfreq)
        del data_uv, rec_preproc, native_qc
        gc.collect()

    if not all_sig:
        return BlockedDatasetResult(
            dataset_id="sleep_edf",
            expected_dir=str(root),
            reason="no valid 30 s Sleep-EDF epochs extracted",
            instructions=f"Verify EDF integrity under {root}.",
        )

    meta = {
        "epoch_seconds": float(epoch_seconds),
        "trim_wake_minutes": float(trim_wake_minutes),
        "preprocess_mode": preprocess_mode,
        "confound_filter": confound_filter,
    }
    if use_preproc:
        meta["preproc_applied"] = "native_p2" if use_native else "recording_v2_1"
        meta["channel_valid"] = np.stack(all_cv, axis=0)
        meta["rms_feat"] = np.stack(all_rf, axis=0)

    return EvalEpochDataset(
        signals_uv=np.stack(all_sig, axis=0),
        channel_names=list(SLEEP_EDF_CHANNELS),
        sfreq=256.0 if use_preproc else sfreq_ref,
        reference_type="bipolar",
        labels=np.asarray(all_y, dtype=np.int64),
        subject_ids=subj_ids,
        recording_ids=rec_ids,
        starts_sec=np.asarray(starts, dtype=np.float64),
        ends_sec=np.asarray(ends, dtype=np.float64),
        task_type="classification",
        num_classes=5,
        dataset_id="sleep_edf",
        overlap_status=overlap_status_for_dataset("sleep_edf"),
        split_protocol="subject_grouped_5fold_and_lodo",
        metadata=meta,
    )
