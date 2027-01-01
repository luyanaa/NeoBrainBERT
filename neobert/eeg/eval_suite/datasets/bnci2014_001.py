"""BCI Competition IV-2a (BNCI2014_001) adapter via direct BNCI Horizon 2020 .mat files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import urllib.request

import numpy as np
from scipy.io import loadmat

from ...neuroatlas_adapter import overlap_status_for_dataset
from ...preprocess import (
    preprocess_continuous_recording,
    preprocess_native_recording,
    slice_continuous_epoch,
    slice_native_epoch,
)
from ..schema import BlockedDatasetResult, EvalEpochDataset

__all__ = ["BNCI2014_001_CHANNELS", "parse_bnci2014_001_mat", "load_bnci2014_001"]

BNCI2014_001_CHANNELS: List[str] = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

_BNCI_BASE_URL = "http://bnci-horizon-2020.eu/database/data-sets/001-2014"


def parse_bnci2014_001_mat(
    mat_path: Union[str, Path],
    *,
    subject: int,
    session: str,
    epoch_seconds: float = 4.0,
    cue_offset_sec: float = 2.0,
    binary_lr: bool = False,
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    return_qc: bool = False,
):
    """Parse one ``A0{s}{T,E}.mat`` file from BNCI Horizon 2020.

    Each run struct holds ``X (samples, 25)``, ``trial (n_trials,)``,
    ``y (n_trials,)`` (1=left, 2=right, 3=feet, 4=tongue), and ``fs=250``.
    The first 22 columns are scalp EEG in microvolts (columns 22..24 are EOG).
    Cue onset occurs at ``trial_start + 2.0 s``; extracting ``[cue, cue+4.0s]``
    keeps standard (4 s) and Bakas 2025 (drop initial 1 s -> ``[1s, 4s]``)
    aligned with EEGMMIDB.
    """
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

    raw = loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    data = raw["data"]
    if not isinstance(data, np.ndarray):
        data = np.asarray([data], dtype=object)

    signals: List[np.ndarray] = []
    ch_valids: List[np.ndarray] = []
    rms_feats: List[np.ndarray] = []
    labels: List[int] = []
    starts: List[float] = []
    ends: List[float] = []
    sfreq_ref = 250.0
    cum_sec = 0.0

    for run in data:
        x_full = np.asarray(run.X, dtype=np.float32)
        if x_full.ndim != 2 or x_full.shape[1] < 22:
            continue
        fs = float(np.asarray(run.fs).item())
        sfreq_ref = fs
        trials = np.atleast_1d(np.asarray(run.trial, dtype=np.int64))
        ys = np.atleast_1d(np.asarray(run.y, dtype=np.int64))
        if trials.size == 0 or ys.size == 0:
            cum_sec += x_full.shape[0] / fs
            continue
        # Transpose to (22, samples).
        eeg = x_full[:, :22].T
        # Auto-convert V -> uV only if signal amplitude is clearly in Volts.
        med_std = float(np.median(np.std(eeg, axis=-1)))
        if 0.0 < med_std < 1e-2:
            eeg = eeg * 1e6

        rec_preproc = None
        native_qc = None
        if use_v21:
            rec_preproc = preprocess_continuous_recording(
                eeg, sfreq=fs, reference_type="average",
                target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
            )
        elif use_native:
            native_qc = preprocess_native_recording(
                eeg, sfreq=fs, reference_type="average",
                target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
                window_seconds=15.0, allow_sparse=False,
            )

        offset_n = int(round(float(cue_offset_sec) * fs))
        ep_n = int(round(float(epoch_seconds) * fs))
        for tr_start, y_raw in zip(trials.tolist(), ys.tolist()):
            # MATLAB indices are 1-based.
            onset = (int(tr_start) - 1) + offset_n
            if onset < 0 or onset + ep_n > eeg.shape[1]:
                continue
            y_cls = int(y_raw) - 1
            if y_cls not in (0, 1, 2, 3):
                continue
            if binary_lr and y_cls not in (0, 1):
                continue
            if rec_preproc is not None:
                ep, cv, rf = slice_continuous_epoch(
                    rec_preproc, eeg, onset, ep_n, drop_initial_sec=drop_sec
                )
                signals.append(ep)
                ch_valids.append(cv)
                rms_feats.append(rf)
            elif native_qc is not None:
                ep, cv, rf = slice_native_epoch(
                    native_qc, fs, onset, ep_n, drop_initial_sec=drop_sec
                )
                signals.append(ep)
                ch_valids.append(cv)
                rms_feats.append(rf)
            else:
                signals.append(eeg[:, onset : onset + ep_n].copy())
            labels.append(y_cls)
            starts.append(cum_sec + float(onset) / fs)
            ends.append(cum_sec + float(onset + ep_n) / fs)
        cum_sec += x_full.shape[0] / fs

    if not signals:
        out_len = int(round((epoch_seconds - drop_sec) * (256.0 if use_preproc else sfreq_ref)))
        base = (
            np.zeros((0, 22, out_len), dtype=np.float32),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            256.0 if use_preproc else sfreq_ref,
        )
        if return_qc:
            return (*base, np.zeros((0, 22), dtype=bool), np.zeros((0, 2), dtype=np.float32))
        return base
    base = (
        np.stack(signals, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(starts, dtype=np.float64),
        np.asarray(ends, dtype=np.float64),
        256.0 if use_preproc else sfreq_ref,
    )
    if return_qc:
        cv_arr = np.stack(ch_valids, axis=0) if ch_valids else np.ones((len(signals), 22), dtype=bool)
        rf_arr = np.stack(rms_feats, axis=0) if rms_feats else np.zeros((len(signals), 2), dtype=np.float32)
        return (*base, cv_arr, rf_arr)
    return base


def _download_mat(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".mat.part")
    req = urllib.request.Request(url, headers={"User-Agent": "NeoBrainBERT-Eval/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def load_bnci2014_001(
    *,
    data_dir: Union[str, Path],
    subjects: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8, 9),
    sessions: Sequence[str] = ("T", "E"),
    epoch_seconds: float = 4.0,
    cue_offset_sec: float = 2.0,
    binary_lr: bool = False,
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    download: bool = False,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load BCI Competition IV-2a (BNCI2014_001) across subjects and sessions."""
    use_v21 = preprocess_mode == "recording_v2_1"
    use_native = preprocess_mode in ("native_p2", "native_p4_mi", "native_p5_slow")
    use_preproc = use_v21 or use_native
    root = Path(data_dir)
    all_sig: List[np.ndarray] = []
    all_cv: List[np.ndarray] = []
    all_rf: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_st: List[np.ndarray] = []
    all_en: List[np.ndarray] = []
    subj_ids: List[str] = []
    rec_ids: List[str] = []
    sess_ids: List[str] = []
    sfreq_ref = 250.0
    missing: List[str] = []

    for s in subjects:
        for sess in sessions:
            fname = f"A{int(s):02d}{str(sess).upper()}.mat"
            fpath = root / fname
            if not fpath.is_file() and download:
                _download_mat(f"{_BNCI_BASE_URL}/{fname}", fpath)
            if not fpath.is_file():
                missing.append(fname)
                continue
            parsed = parse_bnci2014_001_mat(
                fpath,
                subject=int(s),
                session=str(sess).upper(),
                epoch_seconds=epoch_seconds,
                cue_offset_sec=cue_offset_sec,
                binary_lr=binary_lr,
                preprocess_mode=preprocess_mode,
                confound_filter=confound_filter,
                return_qc=use_preproc,
            )
            if use_preproc:
                sig, y, st, en, fs, cv, rf = parsed
            else:
                sig, y, st, en, fs = parsed
            if sig.shape[0] == 0:
                continue
            sfreq_ref = fs
            all_sig.append(sig)
            if use_preproc:
                all_cv.append(cv)
                all_rf.append(rf)
            all_y.append(y)
            all_st.append(st)
            all_en.append(en)
            subj_ids.extend([f"A{int(s):02d}"] * sig.shape[0])
            rec_ids.extend([f"bnci2014_001_A{int(s):02d}{str(sess).upper()}"] * sig.shape[0])
            sess_ids.extend([str(sess).upper()] * sig.shape[0])

    if not all_sig:
        return BlockedDatasetResult(
            dataset_id="bnci2014_001",
            expected_dir=str(root),
            reason=f"no BNCI2014_001 .mat files found ({len(missing)} missing)",
            instructions=(
                f"Download A01T..A09E.mat from {_BNCI_BASE_URL}/ into {root} "
                "or call load_bnci2014_001(..., download=True)."
            ),
        )

    meta = {
        "session_ids": sess_ids,
        "binary_lr": bool(binary_lr),
        "epoch_seconds": float(epoch_seconds),
        "cue_offset_sec": float(cue_offset_sec),
        "missing_files": missing,
        "preprocess_mode": preprocess_mode,
        "confound_filter": confound_filter,
    }
    if use_preproc:
        meta["preproc_applied"] = "native_p2" if use_native else "recording_v2_1"
        meta["channel_valid"] = np.concatenate(all_cv, axis=0)
        meta["rms_feat"] = np.concatenate(all_rf, axis=0)

    return EvalEpochDataset(
        signals_uv=np.concatenate(all_sig, axis=0),
        channel_names=list(BNCI2014_001_CHANNELS),
        sfreq=sfreq_ref,
        reference_type="average",
        labels=np.concatenate(all_y, axis=0),
        subject_ids=subj_ids,
        recording_ids=rec_ids,
        starts_sec=np.concatenate(all_st, axis=0),
        ends_sec=np.concatenate(all_en, axis=0),
        task_type="classification",
        num_classes=2 if binary_lr else 4,
        dataset_id="bnci2014_001",
        overlap_status=overlap_status_for_dataset("bnci2014_001"),
        split_protocol="session_T_to_E_and_loso",
        metadata=meta,
    )
