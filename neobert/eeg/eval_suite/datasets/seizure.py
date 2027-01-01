"""CHB-MIT and Siena Scalp EEG seizure detection adapters (SzCORE-ready)."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import urllib.request

import numpy as np

from ...neuroatlas_adapter import overlap_status_for_dataset
from ...preprocess import (
    preprocess_continuous_recording,
    preprocess_native_recording,
    slice_continuous_epoch,
    slice_native_epoch,
)
from ..schema import BlockedDatasetResult, EvalEpochDataset

__all__ = [
    "parse_chb_mit_summary",
    "parse_siena_seizure_list",
    "load_chb_mit",
    "load_siena",
]

_CHB_BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
_SIENA_BASE_URL = "https://physionet.org/files/siena-scalp-eeg/1.0.0"


def parse_chb_mit_summary(text: str) -> Dict[str, List[Tuple[float, float]]]:
    """Parse ``chbXX-summary.txt`` -> ``{edf_filename: [(start_sec, end_sec), ...]}``."""
    events: Dict[str, List[Tuple[float, float]]] = {}
    cur_file: Optional[str] = None
    cur_start: Optional[float] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_file = re.match(r"^File Name:\s*(\S+)", line, re.IGNORECASE)
        if m_file:
            cur_file = m_file.group(1)
            events.setdefault(cur_file, [])
            cur_start = None
            continue
        if cur_file is None:
            continue
        m_start = re.match(r"^Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+(?:\.\d+)?)\s*sec", line, re.IGNORECASE)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = re.match(r"^Seizure(?:\s+\d+)?\s+End Time:\s*(\d+(?:\.\d+)?)\s*sec", line, re.IGNORECASE)
        if m_end and cur_start is not None:
            events[cur_file].append((cur_start, float(m_end.group(1))))
            cur_start = None
    return events


def _hms_to_sec(hms: str) -> float:
    parts = [float(p) for p in hms.replace(".", ":").split(":")]
    if len(parts) != 3:
        raise ValueError(f"invalid HH:MM:SS timestamp {hms!r}")
    return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]


def parse_siena_seizure_list(
    text: str,
    *,
    max_duration_sec: float = 600.0,
) -> Dict[str, List[Tuple[float, float]]]:
    """Parse Siena ``Seizures-list-PNXX.txt`` -> ``{edf_filename: [(start_sec, end_sec), ...]}``.

    Drops anomalous intervals exceeding ``max_duration_sec`` (guards against the
    known ``PN00-3.edf`` 1-hour header typo ``18.28.29 -> 19.29.29``).
    """
    events: Dict[str, List[Tuple[float, float]]] = {}
    cur_file: Optional[str] = None
    reg_start: Optional[float] = None
    sz_start: Optional[float] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_file = re.match(r"^File name:\s*(\S+)", line, re.IGNORECASE)
        if m_file:
            cur_file = m_file.group(1)
            events.setdefault(cur_file, [])
            reg_start = None
            sz_start = None
            continue
        if cur_file is None:
            continue
        m_reg = re.match(r"^Registration start time:\s*([0-9:.]+)", line, re.IGNORECASE)
        if m_reg:
            reg_start = _hms_to_sec(m_reg.group(1))
            continue
        m_ss = re.match(r"^(?:Seizure(?:\s+\d+)?\s+)?start time:\s*([0-9:.]+)", line, re.IGNORECASE)
        if m_ss and reg_start is not None:
            t_abs = _hms_to_sec(m_ss.group(1))
            if t_abs < reg_start:
                t_abs += 86400.0
            sz_start = t_abs - reg_start
            continue
        m_se = re.match(r"^(?:Seizure(?:\s+\d+)?\s+)?end time:\s*([0-9:.]+)", line, re.IGNORECASE)
        if m_se and reg_start is not None and sz_start is not None:
            t_abs = _hms_to_sec(m_se.group(1))
            if t_abs < reg_start:
                t_abs += 86400.0
            sz_end = t_abs - reg_start
            if 0.0 < (sz_end - sz_start) <= float(max_duration_sec):
                events[cur_file].append((sz_start, sz_end))
            sz_start = None
    return events


def _download_file(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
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


def _slice_seizure_edf(
    edf_path: Path,
    seizures: Sequence[Tuple[float, float]],
    *,
    window_seconds: float,
    stride_seconds: float,
    max_bg_windows_per_file: Optional[int],
    common_channels: Optional[List[str]],
    reference_type: str = "average",
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    seed: int = 42,
):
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

    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose=False)
    # Normalize Siena's known "1" / "EEG 1" channel header typo to "O1" / "EEG O1".
    stripped = {ch: ch.strip() for ch in raw.ch_names if ch != ch.strip()}
    if stripped:
        raw.rename_channels(stripped)
    ch_norm = {
        ch.upper()[4:].strip() if ch.upper().startswith("EEG ") else ch.upper()
        for ch in raw.ch_names
    }
    if "O2" in ch_norm and "O1" not in ch_norm:
        typo_map = {}
        for ch in raw.ch_names:
            cu = ch.upper()
            if ch == "1":
                typo_map[ch] = "O1"
            elif cu == "EEG 1":
                typo_map[ch] = "EEG O1"
        if typo_map:
            raw.rename_channels(typo_map)
    drop_tokens = ("ECG", "EKG", "SPO2", "HR", "PHOTIC", "IBI", "BURST", "SUPPR", "MK", "EVENT", "PLET")
    eeg_picks = [
        ch
        for ch in raw.ch_names
        if (s := ch.strip()) not in ("", "-")
        and not s.isdigit()
        and len(s) > 1
        and not any(tok in s.upper() for tok in drop_tokens)
    ]
    raw.pick(eeg_picks)
    if common_channels is not None:
        upper_to_raw = {ch.upper(): ch for ch in raw.ch_names}
        missing = [ch for ch in common_channels if ch.upper() not in upper_to_raw]
        if missing:
            sfreq = float(raw.info["sfreq"])
            del raw
            gc.collect()
            return [], [], [], [], common_channels, sfreq, 0.0, [], []
        picked_actual = [upper_to_raw[ch.upper()] for ch in common_channels]
        raw.pick(picked_actual)
        rename_case = {upper_to_raw[ch.upper()]: ch for ch in common_channels if upper_to_raw[ch.upper()] != ch}
        if rename_case:
            raw.rename_channels(rename_case)
        raw.reorder_channels(list(common_channels))
    ch_names = list(raw.ch_names)
    sfreq = float(raw.info["sfreq"])
    data_uv = (raw.get_data() * 1e6).astype(np.float32)
    del raw
    gc.collect()
    dur_sec = float(data_uv.shape[1]) / sfreq
    dur_hours = dur_sec / 3600.0
    valid_seizures = [
        (float(s), float(e))
        for s, e in seizures
        if 0.0 <= float(s) < float(e) <= dur_sec + 1.0 and (float(e) - float(s)) <= 600.0
    ]
    win_n = int(round(float(window_seconds) * sfreq))
    str_n = int(round(float(stride_seconds) * sfreq))
    if data_uv.shape[1] < win_n:
        del data_uv
        gc.collect()
        return [], [], [], [], ch_names, sfreq, dur_hours, [], []

    rec_preproc = None
    native_qc = None
    if use_v21:
        rec_preproc = preprocess_continuous_recording(
            data_uv, sfreq=sfreq, reference_type=reference_type,
            target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
        )
    elif use_native:
        native_qc = preprocess_native_recording(
            data_uv, sfreq=sfreq, reference_type=reference_type,
            target_sfreq=256.0, bandpass=bp, notch_freqs=notches,
            window_seconds=15.0, allow_sparse=False,
        )

    pos_idx, neg_idx = [], []
    all_s = []
    for idx, onset in enumerate(range(0, data_uv.shape[1] - win_n + 1, str_n)):
        st = float(onset) / sfreq
        en = float(onset + win_n) / sfreq
        is_sz = any((st < ev_e) and (en > ev_s) for ev_s, ev_e in valid_seizures)
        all_s.append((onset, st, en, int(is_sz)))
        if is_sz:
            pos_idx.append(idx)
        else:
            neg_idx.append(idx)

    if max_bg_windows_per_file is not None and len(neg_idx) > max_bg_windows_per_file:
        # Keep evenly spaced background windows across the whole recording for realistic FA coverage.
        pick = np.linspace(0, len(neg_idx) - 1, num=max_bg_windows_per_file, dtype=np.int64)
        keep_idx = sorted(set(pos_idx) | {neg_idx[int(k)] for k in pick.tolist()})
    else:
        keep_idx = list(range(len(all_s)))

    sigs, ys, sts, ens, cvs, rfs = [], [], [], [], [], []
    for idx in keep_idx:
        onset, st, en, y = all_s[idx]
        if rec_preproc is not None:
            ep, cv, rf = slice_continuous_epoch(
                rec_preproc, data_uv, onset, win_n, drop_initial_sec=drop_sec
            )
            sigs.append(ep)
            cvs.append(cv)
            rfs.append(rf)
        elif native_qc is not None:
            ep, cv, rf = slice_native_epoch(
                native_qc, sfreq, onset, win_n, drop_initial_sec=drop_sec
            )
            sigs.append(ep)
            cvs.append(cv)
            rfs.append(rf)
        else:
            sigs.append(data_uv[:, onset : onset + win_n])
        ys.append(y)
        sts.append(st)
        ens.append(en)
    del data_uv, rec_preproc, native_qc
    gc.collect()
    return sigs, ys, sts, ens, ch_names, (256.0 if use_preproc else sfreq), dur_hours, cvs, rfs


def load_chb_mit(
    *,
    data_dir: Union[str, Path],
    patients: Sequence[str] = ("chb01", "chb02", "chb03"),
    window_seconds: float = 10.0,
    stride_seconds: float = 10.0,
    max_bg_files_per_patient: int = 1,
    max_sz_files_per_patient: int = 3,
    max_bg_windows_per_file: Optional[int] = 180,
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    download: bool = False,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load CHB-MIT seizure recordings (23ch bipolar, 256 Hz) with SzCORE event metadata."""
    root = Path(data_dir)
    if not download and not root.exists():
        return BlockedDatasetResult(
            dataset_id="chb_mit",
            expected_dir=str(root),
            reason="CHB-MIT directory does not exist locally",
            instructions=f"Call load_chb_mit(data_dir={root}, download=True) to fetch PhysioNet chbmit/1.0.0/.",
        )

    use_v21 = preprocess_mode == "recording_v2_1"
    use_native = preprocess_mode in ("native_p2", "native_p4_mi", "native_p5_slow")
    use_preproc = use_v21 or use_native
    sigs, ys, subjs, recs, sts, ens, cvs, rfs = [], [], [], [], [], [], [], []
    events_by_rec: Dict[str, List[Tuple[float, float]]] = {}
    dur_by_rec: Dict[str, float] = {}
    common_ch: Optional[List[str]] = None
    sfreq_ref = 256.0

    for pat in patients:
        pdir = root / pat
        summary_path = pdir / f"{pat}-summary.txt"
        if not summary_path.is_file() and download:
            _download_file(f"{_CHB_BASE_URL}/{pat}/{pat}-summary.txt", summary_path)
        if not summary_path.is_file():
            continue
        parsed = parse_chb_mit_summary(summary_path.read_text(encoding="utf-8", errors="ignore"))
        sz_files = [f for f, evs in parsed.items() if evs][:max_sz_files_per_patient]
        bg_files = [f for f, evs in parsed.items() if not evs][:max_bg_files_per_patient]
        for fname in sz_files + bg_files:
            fpath = pdir / fname
            if not fpath.is_file() and download:
                _download_file(f"{_CHB_BASE_URL}/{pat}/{fname}", fpath)
            if not fpath.is_file():
                continue
            fsigs, fys, fsts, fens, chs, fs, dur_h, fcvs, frfs = _slice_seizure_edf(
                fpath,
                parsed[fname],
                window_seconds=window_seconds,
                stride_seconds=stride_seconds,
                max_bg_windows_per_file=max_bg_windows_per_file,
                common_channels=common_ch,
                reference_type="bipolar",
                preprocess_mode=preprocess_mode,
                confound_filter=confound_filter,
            )
            if not fsigs:
                continue
            if common_ch is None:
                common_ch = chs
                sfreq_ref = fs
            rec_id = f"chb_mit_{Path(fname).stem}"
            sigs.extend(fsigs)
            cvs.extend(fcvs)
            rfs.extend(frfs)
            ys.extend(fys)
            subjs.extend([pat] * len(fsigs))
            recs.extend([rec_id] * len(fsigs))
            sts.extend(fsts)
            ens.extend(fens)
            events_by_rec[rec_id] = list(parsed[fname])
            dur_by_rec[rec_id] = dur_h

    if not sigs or common_ch is None:
        return BlockedDatasetResult(
            dataset_id="chb_mit",
            expected_dir=str(root),
            reason="no CHB-MIT seizure EDF epochs loaded",
            instructions=f"Ensure chbXX EDFs and summary files exist under {root}.",
        )

    meta = {
        "window_seconds": float(window_seconds),
        "stride_seconds": float(stride_seconds),
        "events_by_recording": events_by_rec,
        "duration_hours_by_recording": dur_by_rec,
        "preprocess_mode": preprocess_mode,
        "confound_filter": confound_filter,
    }
    if use_preproc:
        meta["preproc_applied"] = "native_p2" if use_native else "recording_v2_1"
        meta["channel_valid"] = np.stack(cvs, axis=0)
        meta["rms_feat"] = np.stack(rfs, axis=0)

    return EvalEpochDataset(
        signals_uv=np.stack(sigs, axis=0),
        channel_names=common_ch,
        sfreq=sfreq_ref,
        reference_type="bipolar",
        labels=np.asarray(ys, dtype=np.int64),
        subject_ids=subjs,
        recording_ids=recs,
        starts_sec=np.asarray(sts, dtype=np.float64),
        ends_sec=np.asarray(ens, dtype=np.float64),
        task_type="classification",
        num_classes=2,
        dataset_id="chb_mit",
        overlap_status=overlap_status_for_dataset("chb_mit"),
        split_protocol="patient_loso_and_lodo",
        metadata=meta,
    )


def load_siena(
    *,
    data_dir: Union[str, Path],
    patients: Sequence[str] = ("PN00", "PN01", "PN05"),
    window_seconds: float = 10.0,
    stride_seconds: float = 10.0,
    max_files_per_patient: int = 2,
    max_bg_windows_per_file: Optional[int] = 180,
    exclude_files: Sequence[str] = ("PN00-3.edf",),
    max_download_mb: Optional[float] = 600.0,
    preprocess_mode: str = "raw_epoch",
    confound_filter: str = "none",
    download: bool = False,
) -> Union[EvalEpochDataset, BlockedDatasetResult]:
    """Load Siena Scalp EEG seizure recordings (29ch, 512 Hz) with SzCORE event metadata."""
    root = Path(data_dir)
    if not download and not root.exists():
        return BlockedDatasetResult(
            dataset_id="siena",
            expected_dir=str(root),
            reason="Siena directory does not exist locally",
            instructions=f"Call load_siena(data_dir={root}, download=True) to fetch PhysioNet siena-scalp-eeg/1.0.0/.",
        )

    use_v21 = preprocess_mode == "recording_v2_1"
    use_native = preprocess_mode in ("native_p2", "native_p4_mi", "native_p5_slow")
    use_preproc = use_v21 or use_native
    excluded = {str(f).strip() for f in exclude_files}
    sigs, ys, subjs, recs, sts, ens, cvs, rfs = [], [], [], [], [], [], [], []
    events_by_rec: Dict[str, List[Tuple[float, float]]] = {}
    dur_by_rec: Dict[str, float] = {}
    common_ch: Optional[List[str]] = None
    sfreq_ref = 256.0 if use_preproc else 512.0
    downloaded_bytes = 0

    for pat in patients:
        pdir = root / pat
        list_path = pdir / f"Seizures-list-{pat}.txt"
        if not list_path.is_file() and download:
            _download_file(f"{_SIENA_BASE_URL}/{pat}/Seizures-list-{pat}.txt", list_path)
        if not list_path.is_file():
            continue
        parsed = parse_siena_seizure_list(list_path.read_text(encoding="utf-8", errors="ignore"))
        candidates = [f for f in parsed.keys() if f not in excluded and parsed[f]]
        chosen = candidates[:max_files_per_patient]
        for fname in chosen:
            fpath = pdir / fname
            if not fpath.is_file() and download:
                if max_download_mb is not None and (downloaded_bytes / (1024 * 1024)) >= float(max_download_mb):
                    break
                _download_file(f"{_SIENA_BASE_URL}/{pat}/{fname}", fpath)
                if fpath.is_file():
                    downloaded_bytes += int(fpath.stat().st_size)
            if not fpath.is_file():
                continue
            fsigs, fys, fsts, fens, chs, fs, dur_h, fcvs, frfs = _slice_seizure_edf(
                fpath,
                parsed[fname],
                window_seconds=window_seconds,
                stride_seconds=stride_seconds,
                max_bg_windows_per_file=max_bg_windows_per_file,
                common_channels=common_ch,
                reference_type="average",
                preprocess_mode=preprocess_mode,
                confound_filter=confound_filter,
            )
            if not fsigs:
                continue
            if common_ch is None:
                common_ch = chs
                sfreq_ref = fs
            rec_id = f"siena_{Path(fname).stem}"
            dur_sec = dur_h * 3600.0
            valid_evs = [
                (float(s), float(e))
                for s, e in parsed[fname]
                if 0.0 <= float(s) < float(e) <= dur_sec + 1.0 and (float(e) - float(s)) <= 600.0
            ]
            sigs.extend(fsigs)
            cvs.extend(fcvs)
            rfs.extend(frfs)
            ys.extend(fys)
            subjs.extend([pat] * len(fsigs))
            recs.extend([rec_id] * len(fsigs))
            sts.extend(fsts)
            ens.extend(fens)
            events_by_rec[rec_id] = valid_evs
            dur_by_rec[rec_id] = dur_h

    if not sigs or common_ch is None:
        return BlockedDatasetResult(
            dataset_id="siena",
            expected_dir=str(root),
            reason="no Siena seizure EDF epochs loaded",
            instructions=f"Ensure PNXX EDFs and Seizures-list files exist under {root}.",
        )

    meta = {
        "window_seconds": float(window_seconds),
        "stride_seconds": float(stride_seconds),
        "events_by_recording": events_by_rec,
        "duration_hours_by_recording": dur_by_rec,
        "preprocess_mode": preprocess_mode,
        "confound_filter": confound_filter,
    }
    if use_preproc:
        meta["preproc_applied"] = "native_p2" if use_native else "recording_v2_1"
        meta["channel_valid"] = np.stack(cvs, axis=0)
        meta["rms_feat"] = np.stack(rfs, axis=0)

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
        dataset_id="siena",
        overlap_status=overlap_status_for_dataset("siena"),
        split_protocol="patient_loso_and_lodo",
        metadata=meta,
    )
