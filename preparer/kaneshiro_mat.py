#!/usr/bin/env python3
"""Kaneshiro 2015 / OCED continuous .mat reader and EGI -> 10-10 preprocessing.

The source .mat files store ``xContinuous`` as 129 x N float64 microvolts:
rows 0..127 are E1..E128 and row 128 is the zero-valued vertex reference.
This module loads only the continuous variables (skipping ``xEpoched``),
mounts GSN-HydroCel-129, interpolates bad channels, applies average
reference, and projects to the 61-channel standard 10-10 target.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np
import scipy.io as sio

import mne
from neobert.eeg.sources import SourceRecord

__all__ = [
    "TARGET_CHS",
    "KANESHIRO_FILE_RE",
    "parse_kaneshiro_name",
    "load_mat_continuous",
    "prepare_mat_61ch",
    "iter_prepared_records",
    "iter_mat_continuous_records",
]

TARGET_CHS = [
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
]

KANESHIRO_FILE_RE = re.compile(r"^(?P<subject>S\d+)(?P<extra>x)?_(?P<session>[ab]\d+)\.mat$")

_GSN = None
_TARGET = None
_TARGET_COORDS = None


def _get_gsn():
    global _GSN
    if _GSN is None:
        _GSN = mne.channels.make_standard_montage("GSN-HydroCel-129")
    return _GSN


def _get_target():
    global _TARGET, _TARGET_COORDS
    if _TARGET is None:
        std = mne.channels.make_standard_montage("standard_1020")
        pos = std.get_positions()
        _TARGET = mne.channels.make_dig_montage(
            ch_pos={c: pos["ch_pos"][c] for c in TARGET_CHS},
            nasion=pos["nasion"], lpa=pos["lpa"], rpa=pos["rpa"],
            coord_frame=pos["coord_frame"],
        )
        _TARGET_COORDS = np.asarray(
            [pos["ch_pos"][c] for c in TARGET_CHS], dtype=np.float32
        )
    return _TARGET, _TARGET_COORDS


def parse_kaneshiro_name(rel: str | Path) -> tuple[str, str]:
    """Return (canonical subject id, per-file session id) from a .mat name.

    Extra-session files (e.g. S6x_a1.mat) describe the same participant as the
    primary files (S6), per the dataset README, so the trailing ``x`` is
    removed from the participant id; the full stem remains the session id.
    """
    path = Path(rel)
    match = KANESHIRO_FILE_RE.match(path.name)
    if match is None:
        raise ValueError(f"unrecognized Kaneshiro .mat filename: {path.name!r}")
    return match.group("subject"), path.stem


def load_mat_continuous(path: str | Path) -> tuple[np.ndarray, float, str]:
    """Read ``xContinuous`` (microvolts), ``fs`` and ``sessionID`` from a .mat."""
    path = Path(path)
    mat = sio.loadmat(
        str(path),
        variable_names=("xContinuous", "fs", "sessionID"),
    )
    if "xContinuous" not in mat:
        raise ValueError(f"missing xContinuous in {path}")
    data = np.asarray(mat["xContinuous"], dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != 129:
        raise ValueError(f"xContinuous must be 129 x N, got {data.shape}")
    if data.shape[1] == 0:
        raise ValueError(f"xContinuous has zero samples in {path}")
    fs = float(np.asarray(mat["fs"]).reshape(-1)[0]) if "fs" in mat else 1000.0
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"invalid fs {fs!r} in {path}")
    sid = path.stem
    if "sessionID" in mat:
        value = np.asarray(mat["sessionID"]).reshape(-1)
        if value.size:
            text = str(value[0]).strip()
            if text:
                sid = text
    return data, fs, sid


def _channel_stds_uv(raw) -> np.ndarray:
    data = raw._data
    n_ch, n_times = data.shape
    stds = np.empty(n_ch, dtype=np.float64)
    tmp = np.empty(n_times, dtype=np.float64)
    for j in range(n_ch):
        row = data[j]
        mean = float(row.mean())
        np.subtract(row, mean, out=tmp)
        np.multiply(tmp, tmp, out=tmp)
        stds[j] = np.sqrt(float(tmp.mean())) * 1e6
    return stds


def _interpolate_bads_inplace(raw, bad_indices: set[int],
                              chunk_samples: int = 200_000) -> None:
    from mne.bem import _check_origin
    from mne.channels.interpolation import _make_interpolation_matrix

    origin = _check_origin("auto", raw.info)
    picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude=())
    pos = raw._get_channel_positions(picks)
    bads_mask = np.asarray([p in bad_indices for p in picks], dtype=bool)
    goods_mask = ~bads_mask
    mapping = _make_interpolation_matrix(
        pos[goods_mask] - origin, pos[bads_mask] - origin
    )
    good_picks = picks[goods_mask]
    bad_picks = picks[bads_mask]
    for start in range(0, raw.n_times, chunk_samples):
        stop = min(raw.n_times, start + chunk_samples)
        chunk = raw._data[good_picks, start:stop]
        raw._data[bad_picks, start:stop] = mapping @ chunk


def _interpolate_to_target_chunked(raw, target_montage,
                                   chunk_samples: int = 200_000):
    from mne.bem import _check_origin
    from mne.channels.interpolation import _make_interpolation_matrix
    from mne.io import RawArray

    ch_pos = target_montage.get_positions().get("ch_pos", {})
    target_names = list(ch_pos)
    info_to = mne.create_info(
        target_names, sfreq=raw.info["sfreq"], ch_types="eeg"
    )
    info_to.set_montage(target_montage, verbose="ERROR")
    picks_good = mne.pick_types(raw.info, eeg=True, exclude="bads")
    origin = _check_origin("auto", raw.info)
    pos_from = raw.info._get_channel_positions(picks_good) - origin
    pos_to = info_to._get_channel_positions() - origin
    mapping = _make_interpolation_matrix(pos_from, pos_to, alpha=0.0)
    out = np.empty((len(target_names), raw.n_times), dtype=np.float64)
    for start in range(0, raw.n_times, chunk_samples):
        stop = min(raw.n_times, start + chunk_samples)
        chunk = raw._data[picks_good, start:stop]
        out[:, start:stop] = mapping @ chunk
    return RawArray(out, info_to, first_samp=raw.first_samp, copy=None,
                    verbose="ERROR")


def prepare_mat_61ch(path: str | Path, *,
                     chunk_samples: int = 200_000):
    """Load a Kaneshiro .mat and return (61ch raw, metadata).

    Unit handling mirrors MNE: raw data are stored in Volts after converting
    the source microvolts, and channel standard deviations are evaluated in
    microvolts for bad-channel detection.
    """
    data, fs, sid = load_mat_continuous(path)
    if data.shape[0] != 129:
        raise ValueError(f"expected 129 rows, got {data.shape[0]}")
    names = [f"E{i}" for i in range(1, 129)] + ["Cz"]
    info = mne.create_info(names, sfreq=fs, ch_types="eeg")
    data *= 1e-6
    raw = mne.io.RawArray(data, info, copy=None, verbose="ERROR")
    raw.set_montage(_get_gsn(), match_case=False, on_missing="warn",
                    verbose="ERROR")
    stds = _channel_stds_uv(raw)
    if not np.isfinite(stds).all():
        raise ValueError("non-finite channel statistics in xContinuous")
    med = float(np.median(stds))
    mad = float(np.median(np.abs(stds - med)))
    thresh = med + 6.0 * mad
    bad_idx = np.where((stds > thresh) | (stds < 5.0))[0]
    if len(bad_idx) == len(stds):
        raise ValueError("all EEG channels flagged bad")
    bads = [names[int(j)] for j in bad_idx]
    if len(bad_idx):
        _interpolate_bads_inplace(
            raw, set(int(j) for j in bad_idx), chunk_samples=chunk_samples
        )
    raw.info["bads"] = []
    mean = raw._data.mean(axis=0)
    raw._data -= mean
    del mean
    target_montage, _ = _get_target()
    raw61 = _interpolate_to_target_chunked(
        raw, target_montage, chunk_samples=chunk_samples
    )
    meta = {
        "sfreq": float(fs),
        "session_id_variable": sid,
        "n_samples": int(raw.n_times),
        "duration_seconds": float(raw.n_times / fs),
        "n_bads": int(len(bad_idx)),
        "bad_channels": bads,
        "bad_threshold_uv": float(thresh),
        "median_channel_std_uv": float(med),
        "channel_std_mad_uv": float(mad),
    }
    try:
        raw.close()
    except Exception:
        pass
    return raw61, meta


def iter_prepared_records(raw, *, path: str | Path, dataset_id: str,
                          subject_id: str, session_id: str,
                          canonical_subject_id: str | None = None,
                          reference_type: str = "average",
                          chunk_seconds: float = 600.0) -> Iterator[SourceRecord]:
    """Yield fixed-length SourceRecord chunks from a prepared 61ch raw."""
    _, coords = _get_target()
    names = tuple(str(name) for name in raw.ch_names)
    if tuple(TARGET_CHS) != names:
        raise ValueError("prepared raw channels do not match the 10-10 target")
    sfreq = float(raw.info["sfreq"])
    width = int(round(float(chunk_seconds) * sfreq))
    if width <= 0:
        raise ValueError("chunk_seconds must span at least one sample")
    total = int(raw.n_times)
    if total == 0:
        raise ValueError("prepared raw has zero samples")
    resolved = str(Path(path).resolve())
    offset = 0
    index = 0
    while offset < total:
        stop = min(total, offset + width)
        signal = raw.get_data(start=offset, stop=stop, units="uV")
        if not np.isfinite(signal).all():
            raise ValueError(f"non-finite prepared samples in {path}")
        chunk_session = f"{session_id}-chunk{index:04d}"
        yield SourceRecord(
            signal=signal,
            channel_names=names,
            sfreq=sfreq,
            dataset_id=dataset_id,
            subject_id=subject_id,
            session_id=chunk_session,
            reference_type=reference_type,
            coords=coords,
            canonical_subject_id=canonical_subject_id,
            source_key=f"{resolved}|{chunk_session}",
        )
        index += 1
        offset = stop


def iter_mat_continuous_records(path: str | Path, *, dataset_id: str,
                                subject_id: str, session_id: str,
                                canonical_subject_id: str | None = None,
                                reference_type: str = "average",
                                chunk_seconds: float = 600.0
                                ) -> Iterator[SourceRecord]:
    """Convenience iterator: prepare one .mat file and yield its chunks."""
    raw61, _ = prepare_mat_61ch(path)
    try:
        yield from iter_prepared_records(
            raw61,
            path=path,
            dataset_id=dataset_id,
            subject_id=subject_id,
            session_id=session_id,
            canonical_subject_id=canonical_subject_id,
            reference_type=reference_type,
            chunk_seconds=chunk_seconds,
        )
    finally:
        try:
            raw61.close()
        except Exception:
            pass
