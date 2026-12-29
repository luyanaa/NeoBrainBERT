#!/usr/bin/env python3
"""Streaming readers for the wave3 datasets.

All readers yield SourceRecord objects on the 61-channel standard 10-10 target
at the source sampling rate, in bounded 600 s chunks.  They never accumulate
whole-dataset arrays and each generator releases its file handles / temporary
files in a ``finally`` block.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import scipy.io as sio
import mne

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

from neobert.eeg.sources import SourceRecord
from egi_to_1010 import egi_to_1010

TARGET_CHS = [
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
]

DATASET_REFERENCE = {
    "zuco2": "average",
    "bnci2020_001": "unknown",
    "nmed_t": "average",
    "brandl2020": "unknown",
    "ds004621": "unknown",
    "ds004718": "unknown",
    "things2": "unknown",
    "ahphy_sleep": "unknown",
}
DATASET_REFERENCE["ds004621"] = "unknown"

WORK = Path("/home/debian/data/eeg_work")
RESERVE_BYTES = 8 * 1024**3
SUB_BLOCK_SAMPLES = 131072


class DiskGuardError(RuntimeError):
    pass


def ensure_disk(extra_bytes: int, context: str, root: Path | None = None) -> None:
    path = Path(root) if root is not None else WORK
    free = shutil.disk_usage(str(path)).free
    need = RESERVE_BYTES + int(max(0, extra_bytes))
    if free < need:
        raise DiskGuardError(
            f"disk guard {context}: free {free/1e9:.2f}GB < "
            f"reserve+extra {need/1e9:.2f}GB"
        )


_STD1020 = None
_STD1020_POS = None
_STD1005_POS = None
_STD1005_CF = None
_TARGET_COORDS = None
_TARGET_INFO = None
_MAP_CACHE: dict[tuple, np.ndarray] = {}
_ASSET_CACHE: dict[tuple, Any] = {}
_EAR_RE = re.compile(r"\s+(?:LEFT|RIGHT)\s+EAR\s*$", re.IGNORECASE)


def _std1020():
    global _STD1020, _STD1020_POS
    if _STD1020 is None:
        _STD1020 = mne.channels.make_standard_montage("standard_1020").get_positions()
        _STD1020_POS = dict(_STD1020["ch_pos"])
    return _STD1020, _STD1020_POS


def _std1005_pos():
    global _STD1005_POS
    if _STD1005_POS is None:
        _STD1005_POS = dict(
            mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
        )
    return _STD1005_POS


def _std1005_cf():
    global _STD1005_CF
    if _STD1005_CF is None:
        _STD1005_CF = {k.casefold(): k for k in _std1005_pos()}
    return _STD1005_CF


def target_coords() -> np.ndarray:
    global _TARGET_COORDS
    if _TARGET_COORDS is None:
        _, pos = _std1020()
        _TARGET_COORDS = np.asarray([pos[c] for c in TARGET_CHS], dtype=np.float32)
    return _TARGET_COORDS


def _target_info():
    global _TARGET_INFO
    if _TARGET_INFO is None:
        sp, pos = _std1020()
        mont = mne.channels.make_dig_montage(
            ch_pos={c: pos[c] for c in TARGET_CHS},
            nasion=sp["nasion"], lpa=sp["lpa"], rpa=sp["rpa"],
            coord_frame=sp.get("coord_frame", "head"),
        )
        info = mne.create_info(TARGET_CHS, 1000.0, "eeg")
        info.set_montage(mont, match_case=False, on_missing="error", verbose="ERROR")
        _TARGET_INFO = info
    return _TARGET_INFO


def _source_info(names, coords):
    sp, _ = _std1020()
    dig = mne.channels.make_dig_montage(
        ch_pos={str(n): tuple(float(v) for v in c) for n, c in zip(names, coords)},
        nasion=sp["nasion"], lpa=sp["lpa"], rpa=sp["rpa"],
        coord_frame=sp.get("coord_frame", "head"),
    )
    info = mne.create_info([str(n) for n in names], 1000.0, "eeg")
    info.set_montage(dig, match_case=False, on_missing="error", verbose="ERROR")
    return info


def build_spline_mapping(names, coords) -> np.ndarray:
    """Return (61, n_source) float32 spline mapping into TARGET_CHS order."""
    from mne.bem import _check_origin
    from mne.channels.interpolation import _make_interpolation_matrix

    names = tuple(str(n) for n in names)
    coords_arr = np.asarray(coords, dtype=np.float32)
    key = (
        names,
        hashlib.sha1(coords_arr.tobytes()).hexdigest(),
    )
    cached = _MAP_CACHE.get(key)
    if cached is not None:
        return cached
    if len(names) != coords_arr.shape[0] or len(set(names)) != len(names):
        raise ValueError("source channel names must be unique and match coords")
    if not np.isfinite(coords_arr).all():
        raise ValueError("non-finite source coordinates")
    info = _source_info(names, coords_arr)
    info_to = _target_info()
    origin = _check_origin("auto", info)
    pos_from = info._get_channel_positions() - origin
    pos_to = info_to._get_channel_positions() - origin
    mapping = _make_interpolation_matrix(pos_from, pos_to, alpha=0.0)
    mapping = np.asarray(mapping, dtype=np.float32)
    if mapping.shape != (len(TARGET_CHS), len(names)) or not np.isfinite(mapping).all():
        raise ValueError(f"bad spline mapping shape/finite: {mapping.shape}")
    _MAP_CACHE[key] = mapping
    return mapping


def map_labels_std1005(labels):
    """Map labels to standard_1005 canonical names, dropping unknown labels."""
    cf = _std1005_cf()
    pos = _std1005_pos()
    names, coords, picks, missing = [], [], [], []
    seen: set[str] = set()
    for i, lab in enumerate(labels):
        text = str(lab).strip()
        canon = cf.get(text.casefold())
        if canon is None:
            missing.append(text)
            continue
        if canon in seen:
            raise ValueError(f"duplicate standard_1005 label {canon!r}")
        seen.add(canon)
        names.append(canon)
        coords.append(pos[canon])
        picks.append(i)
    return names, np.asarray(coords, dtype=np.float32), picks, missing


def fit_similarity(src: np.ndarray, dst: np.ndarray):
    """Similarity fit src -> dst (row-vector points), deterministic Kabsch."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[1] != 3:
        raise ValueError(f"bad similarity shapes: {src.shape} vs {dst.shape}")
    if src.shape[0] < 4:
        raise ValueError("need at least four points for similarity fit")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S = src - mu_s
    D = dst - mu_d
    H = S.T @ D
    U, sv, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    var = float(np.sum(S * S))
    if var <= 0:
        raise ValueError("degenerate similarity source")
    scale = float(np.sum(sv) / var)
    t = mu_d - scale * (R @ mu_s)
    pred = scale * (src @ R.T) + t
    rms_mm = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))) * 1000.0)
    denom = float(np.linalg.norm(pred) * np.linalg.norm(dst))
    cos = float(np.sum(pred * dst) / denom) if denom > 0 else 0.0
    return scale, R, t, rms_mm, cos


def transform_similarity(coords: np.ndarray, scale: float, R: np.ndarray,
                         t: np.ndarray) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    return (scale * (arr @ R.T) + t).astype(np.float32)


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def iter_mapped_records(
    getter: Callable[[int, int], np.ndarray],
    n_times: int,
    mapping: np.ndarray | None,
    sfreq: float,
    dataset_id: str,
    subject_id: str,
    base_session: str,
    canonical_subject_id: str,
    reference_type: str,
    source_key_base: str,
    *,
    chunk_seconds: float = 600.0,
    sub_block_samples: int = SUB_BLOCK_SAMPLES,
) -> Iterator[SourceRecord]:
    """Yield 61ch SourceRecord chunks from a source-channel block getter."""
    sfreq = float(sfreq)
    n_times = int(n_times)
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(f"invalid sfreq {sfreq!r}")
    if n_times <= 0:
        raise ValueError("source has zero samples")
    width = int(round(float(chunk_seconds) * sfreq))
    if width <= 0:
        raise ValueError("chunk_seconds must span at least one sample")
    coords = target_coords()
    idx = 0
    offset = 0
    while offset < n_times:
        stop = min(n_times, offset + width)
        chunk_n = stop - offset
        if mapping is None:
            out = np.empty((len(TARGET_CHS), chunk_n), dtype=np.float32)
        else:
            out = np.empty((len(TARGET_CHS), chunk_n), dtype=np.float32)
        pos = 0
        cur = offset
        while cur < stop:
            sub_stop = min(stop, cur + int(sub_block_samples))
            block = np.asarray(getter(cur, sub_stop), dtype=np.float32)
            expected_channels = len(TARGET_CHS) if mapping is None else int(mapping.shape[1])
            if block.shape != (expected_channels, sub_stop - cur):
                raise ValueError(
                    f"getter returned shape {block.shape}, expected "
                    f"{(expected_channels, sub_stop - cur)}"
                )
            if not np.isfinite(block).all():
                raise ValueError(f"non-finite source samples in {source_key_base} at {cur}")
            if mapping is None:
                mapped = block
            else:
                mapped = mapping @ block
            if not np.isfinite(mapped).all():
                raise ValueError(f"non-finite mapped samples in {source_key_base} at {cur}")
            n_sub = sub_stop - cur
            out[:, pos:pos + n_sub] = mapped
            pos += n_sub
            cur = sub_stop
        chunk_session = f"{base_session}-chunk{idx:04d}"
        yield SourceRecord(
            signal=out,
            channel_names=tuple(TARGET_CHS),
            sfreq=sfreq,
            dataset_id=dataset_id,
            subject_id=str(subject_id),
            session_id=chunk_session,
            reference_type=reference_type,
            coords=coords,
            canonical_subject_id=canonical_subject_id,
            source_key=f"{source_key_base}|{chunk_session}",
        )
        idx += 1
        offset = stop


def _single_file_path(info: dict, paths: dict[str, Path]) -> Path:
    files = info.get("files") or []
    if len(files) == 1:
        rel = str(files[0]["rel"])
        if rel in paths:
            return Path(paths[rel])
        if len(paths) == 1:
            return Path(next(iter(paths.values())))
    if len(paths) == 1:
        return Path(next(iter(paths.values())))
    raise ValueError(f"expected one local file, got {sorted(paths)}")


def _load_positions_pos(path: str | Path):
    path = Path(path)
    st = path.stat()
    key = ("pos", str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _ASSET_CACHE.get(key)
    if cached is not None:
        return cached
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            rows.append((parts[1], [float(x) for x in parts[2:5]]))
    if len(rows) < 8:
        raise ValueError(f"too few positions in {path}")
    names = [r[0] for r in rows]
    pos_cm = np.asarray([r[1] for r in rows], dtype=np.float64)
    _, std_pos = _std1020()
    common = [i for i, n in enumerate(names) if n in std_pos]
    if len(common) < 8:
        raise ValueError(f"no common labels for positions fit in {path}")
    scale, R, t, rms, cos = fit_similarity(
        pos_cm[common] / 100.0,
        np.asarray([std_pos[names[i]] for i in common], dtype=np.float64),
    )
    coords = transform_similarity(pos_cm / 100.0, scale, R, t)
    if not np.isfinite(coords).all():
        raise ValueError("non-finite AHPHY positions after similarity fit")
    result = (names, coords, {"fit_scale": scale, "fit_rms_mm": rms, "fit_cos": cos})
    _ASSET_CACHE[key] = result
    return result


def _load_brandl_mnt(path: str | Path, *, expected_md5: str | None = None,
                     expected_size: int | None = None):
    path = Path(path)
    st = path.stat()
    if expected_size is not None and int(expected_size) != st.st_size:
        raise ValueError(f"brandl mnt size {st.st_size} != expected {expected_size}")
    if expected_md5:
        got = hashlib.md5(path.read_bytes()).hexdigest()
        if got.lower() != str(expected_md5).lower():
            raise ValueError(f"brandl mnt md5 {got} != expected {expected_md5}")
    key = ("brandl_mnt", str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _ASSET_CACHE.get(key)
    if cached is not None:
        return cached
    mat = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    mnt = mat.get("mnt")
    if mnt is None:
        raise ValueError(f"missing mnt struct in {path}")
    labels = [str(x).strip() for x in np.atleast_1d(mnt.clab)]
    pos = np.asarray(mnt.pos_3d, dtype=np.float64)
    if pos.shape == (3, len(labels)):
        pos = pos.T
    elif pos.shape != (len(labels), 3):
        raise ValueError(f"unexpected brandl pos_3d shape {pos.shape}")
    _, std_pos = _std1020()
    common = [i for i, n in enumerate(labels) if n in std_pos]
    if len(common) < 8:
        raise ValueError("not enough common labels for Brandl mnt fit")
    scale, R, t, rms, cos = fit_similarity(
        pos[common],
        np.asarray([std_pos[labels[i]] for i in common], dtype=np.float64),
    )
    coords = transform_similarity(pos, scale, R, t)
    if not np.isfinite(coords).all():
        raise ValueError("non-finite Brandl mnt coordinates after fit")
    result = (labels, coords, {"fit_scale": scale, "fit_rms_mm": rms, "fit_cos": cos})
    _ASSET_CACHE[key] = result
    return result


def _load_nmed_sfp(path: str | Path):
    path = Path(path)
    st = path.stat()
    key = ("nmed_sfp", str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _ASSET_CACHE.get(key)
    if cached is not None:
        return cached
    sfp: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].startswith("E") and parts[0][1:].isdigit():
            sfp[parts[0]] = np.asarray([float(x) for x in parts[1:4]], dtype=np.float64) / 100.0
    names = [f"E{i}" for i in range(1, 129)]
    missing = [n for n in names if n not in sfp]
    if missing:
        raise ValueError(f"NMED sfp missing labels: {missing[:5]}")
    gsn = mne.channels.make_standard_montage("GSN-HydroCel-128").get_positions()["ch_pos"]
    common = [n for n in names if n in gsn]
    if len(common) < 8:
        raise ValueError("not enough common GSN labels for NMED sfp fit")
    scale, R, t, rms, cos = fit_similarity(
        np.asarray([sfp[n] for n in common], dtype=np.float64),
        np.asarray([gsn[n] for n in common], dtype=np.float64),
    )
    coords = transform_similarity(np.asarray([sfp[n] for n in names]), scale, R, t)
    if not np.isfinite(coords).all():
        raise ValueError("non-finite NMED sfp coordinates after fit")
    result = (names, coords, {"fit_scale": scale, "fit_rms_mm": rms, "fit_cos": cos})
    _ASSET_CACHE[key] = result
    return result


def _prepare_zuco2(rel, info, paths, work_dir, assets, chunk_seconds):
    path = _single_file_path(info, paths)
    m = info.get("meta") or {}
    subject = str(m.get("subject") or Path(rel).stem.split("_")[0])
    stem = Path(rel).stem
    canonical = f"zuco2:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "average", "session_id": stem,
    }

    def gen():
        link = work_dir / (hashlib.md5(rel.encode()).hexdigest()[:12] + "_" + stem + ".link.set")
        raw = None
        raw10 = None
        try:
            if link.exists() or link.is_symlink():
                link.unlink()
            os.symlink(str(path.resolve()), str(link))
            raw = mne.io.read_raw_eeglab(str(link), preload=True, verbose="ERROR")
            sfreq = float(raw.info["sfreq"])
            duration = float(raw.n_times / sfreq)
            n_src = len(raw.ch_names)
            raw10 = egi_to_1010(raw, average_ref=True)
            raw.close()
            raw = None
            if tuple(str(x) for x in raw10.ch_names) != tuple(TARGET_CHS):
                raise ValueError(
                    f"ZuCo2 transform produced channels {raw10.ch_names[:5]}... "
                    f"({len(raw10.ch_names)}ch), not target 61ch"
                )
            meta.update(
                sfreq=sfreq, duration_seconds=duration, n_source_channels=n_src,
                n_bads=0, bad_channels=[], bad_threshold_uv=0.0,
                median_channel_std_uv=0.0,
            )

            def getter(s, e):
                return raw10.get_data(start=s, stop=e, units="uV")

            yield from iter_mapped_records(
                getter, int(raw10.n_times), None, sfreq, "zuco2", subject,
                stem, canonical, "average", f"{path.resolve()}|{stem}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            for obj in (raw10, raw):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
            if link.exists() or link.is_symlink():
                try:
                    link.unlink()
                except OSError:
                    pass

    return gen(), meta


def _prepare_bnci2020(rel, info, paths, work_dir, assets, chunk_seconds):
    path = _single_file_path(info, paths)
    m = info.get("meta") or {}
    subject = str(m.get("subject") or Path(rel).stem)
    stem = Path(rel).stem
    canonical = f"bnci2020_001:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "unknown", "session_id": stem,
    }

    def gen():
        mat = sio.loadmat(
            str(path), squeeze_me=True, struct_as_record=False,
            variable_names=("header", "signal"),
        )
        try:
            h = mat["header"]
            signal = np.asarray(mat["signal"])
            if signal.ndim != 2:
                raise ValueError(f"BNCI signal must be 2D, got {signal.shape}")
            sfreq = float(np.asarray(h.sample_rate).reshape(-1)[0])
            eeg_idx = np.atleast_1d(h.channels_eeg).astype(int) - 1
            labels_arr = np.atleast_1d(h.channels_labels)
            if eeg_idx.size == 0 or int(eeg_idx.max()) >= len(labels_arr):
                raise ValueError("BNCI channels_eeg out of range of channels_labels")
            if int(eeg_idx.max()) >= signal.shape[0]:
                raise ValueError("BNCI channels_eeg out of range of signal rows")
            raw_labels = [str(labels_arr[int(i)]).strip() for i in eeg_idx]
            names, coords, picks, missing = map_labels_std1005(raw_labels)
            if len(names) < 8:
                raise ValueError(
                    f"BNCI too few mapped channels: {len(names)}, missing={missing[:5]}"
                )
            mapping = build_spline_mapping(names, coords)
            row_idx = eeg_idx[np.asarray(picks, dtype=int)]
            data = np.ascontiguousarray(signal[row_idx], dtype=np.float32)
            n_times = int(data.shape[1])
            if n_times <= 0:
                raise ValueError("BNCI signal has zero samples")
            del signal
            mat.clear()
            del mat
            meta.update(
                sfreq=sfreq, duration_seconds=float(n_times / sfreq),
                n_source_channels=len(names), n_bads=0, bad_channels=[],
                bad_threshold_uv=0.0, median_channel_std_uv=0.0,
            )

            def getter(s, e):
                return data[:, s:e]

            yield from iter_mapped_records(
                getter, n_times, mapping, sfreq, "bnci2020_001", subject,
                stem, canonical, "unknown", f"{path.resolve()}|{stem}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            try:
                mat.clear()
            except Exception:
                pass

    return gen(), meta


def _h5_scalar(ds) -> float:
    return float(np.asarray(ds[()]).reshape(-1)[0])


def _h5_resolve(f, obj):
    import h5py

    if isinstance(obj, (h5py.Group, h5py.Dataset)):
        return obj
    if isinstance(obj, (bytes, np.bytes_)):
        obj = obj.decode("utf-8", errors="replace")
    if isinstance(obj, str):
        return f[obj]
    return f[obj]


def _h5_clab_labels(f, clab_ds):
    import h5py

    labels = []
    n = int(clab_ds.shape[0])
    for i in range(n):
        ref = clab_ds[i, 0] if clab_ds.ndim == 2 else clab_ds[i]
        obj = _h5_resolve(f, ref)
        if isinstance(obj, h5py.Dataset):
            arr = obj[()]
            if isinstance(arr, np.ndarray):
                vals = arr.reshape(-1)
                if vals.dtype.kind in "uif":
                    text = "".join(chr(int(x)) for x in vals)
                else:
                    text = "".join(str(x) for x in vals)
            else:
                text = str(arr)
        else:
            text = str(obj)
        labels.append(text.strip())
    return labels


def _prepare_brandl2020(rel, info, paths, work_dir, assets, chunk_seconds):
    import h5py

    path = _single_file_path(info, paths)
    m = info.get("meta") or {}
    subject = str(m.get("subject") or Path(rel).stem)
    stem = Path(rel).stem
    canonical = f"brandl2020:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "unknown", "session_id": stem,
    }

    def gen():
        f = None
        try:
            mnt_path = assets.get("mnt_mat")
            if not mnt_path:
                raise ValueError("Brandl manifest missing mnt_mat asset")
            mnt_labels, mnt_coords, fit_meta = _load_brandl_mnt(
                mnt_path,
                expected_md5=assets.get("mnt_md5"),
                expected_size=assets.get("mnt_size"),
            )
            mnt_map = {l.casefold(): mnt_coords[i] for i, l in enumerate(mnt_labels)}
            f = h5py.File(str(path), "r")
            cnt_orig = f["cnt_orig"]
            groups = [
                ("calib", _h5_resolve(f, cnt_orig[0, 0])),
                ("fb", _h5_resolve(f, cnt_orig[1, 0])),
                ("rest", _h5_resolve(f, f["cnt_rest"])),
            ]
            base_labels = None
            segments = []
            total_duration = 0.0
            sfreq_seen = None
            for kind, grp in groups:
                labels = _h5_clab_labels(f, grp["clab"])
                if base_labels is None:
                    base_labels = labels
                elif [x.casefold() for x in labels] != [x.casefold() for x in base_labels]:
                    raise ValueError("Brandl clab differs across groups")
                fs = _h5_scalar(grp["fs"])
                if sfreq_seen is None:
                    sfreq_seen = fs
                elif abs(fs - sfreq_seen) > 1e-9:
                    raise ValueError(f"Brandl fs mismatch: {fs} vs {sfreq_seen}")
                xds = grp["x"]
                if xds.ndim != 2 or xds.shape[0] != len(labels):
                    raise ValueError(f"Brandl x shape {xds.shape} vs {len(labels)} channels")
                T = np.rint(np.asarray(grp["T"]).reshape(-1)).astype(np.int64)
                if T.size == 0 or np.any(T <= 0):
                    raise ValueError("Brandl invalid T")
                if int(T.sum()) != int(xds.shape[1]):
                    raise ValueError(
                        f"Brandl T total {int(T.sum())} != x columns {xds.shape[1]}"
                    )
                if kind == "calib":
                    segments.append(("calib", xds, 0, int(T[0])))
                elif kind == "fb":
                    off = 0
                    for j, n in enumerate(T):
                        segments.append((f"fb{j + 1}", xds, off, int(n)))
                        off += int(n)
                else:
                    segments.append(("rest", xds, 0, int(T[0])))
                total_duration += float(xds.shape[1]) / fs
            if base_labels is None:
                raise ValueError("Brandl has no groups")
            missing = [l for l in base_labels if l.casefold() not in mnt_map]
            if missing:
                raise ValueError(f"Brandl labels missing from mnt: {missing[:5]}")
            src_coords = np.asarray(
                [mnt_map[l.casefold()] for l in base_labels], dtype=np.float32
            )
            mapping = build_spline_mapping(base_labels, src_coords)
            meta.update(
                sfreq=float(sfreq_seen or 0.0),
                duration_seconds=float(total_duration),
                n_source_channels=len(base_labels),
                n_bads=0, bad_channels=[], bad_threshold_uv=0.0,
                median_channel_std_uv=0.0,
                segments=[s[0] for s in segments],
                mnt_fit=fit_meta,
            )
            for seg_name, xds, off, seg_len in segments:
                seg_sid = f"{stem}-{seg_name}"

                def getter(s, e, xds=xds, off=off):
                    return np.asarray(xds[:, off + s:off + e], dtype=np.float32)

                yield from iter_mapped_records(
                    getter, int(seg_len), mapping, float(sfreq_seen),
                    "brandl2020", subject, seg_sid, canonical, "unknown",
                    f"{path.resolve()}|{seg_sid}", chunk_seconds=chunk_seconds,
                )
        finally:
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass

    return gen(), meta


def _prepare_nmed_t(rel, info, paths, work_dir, assets, chunk_seconds):
    import h5py

    path = _single_file_path(info, paths)
    m = info.get("meta") or {}
    subject = str(m.get("subject") or Path(rel).stem.split("_")[0])
    stem = Path(rel).stem
    canonical = f"nmed_t:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "average", "session_id": stem,
    }

    def gen():
        from mne.bem import _check_origin
        from mne.channels.interpolation import _make_interpolation_matrix

        sfp_path = assets.get("sfp")
        if not sfp_path:
            raise ValueError("NMED manifest missing sfp asset")
        pos_names, pos_coords, fit_meta = _load_nmed_sfp(sfp_path)
        mapping = build_spline_mapping(pos_names, pos_coords)
        with h5py.File(str(path), "r") as f:
            X = f["X"]
            fs = _h5_scalar(f["fs"])
            if X.ndim != 2:
                raise ValueError(f"NMED X must be 2D, got {X.shape}")
            if int(X.shape[1]) in (128, 129):
                transposed = False
                n_samples = int(X.shape[0])
                n_cols = int(X.shape[1])
            elif int(X.shape[0]) in (128, 129):
                transposed = True
                n_samples = int(X.shape[1])
                n_cols = int(X.shape[0])
            else:
                raise ValueError(f"unexpected NMED X shape {X.shape}")
            n_eeg = 128
            if n_cols not in (128, 129):
                raise ValueError(f"unexpected NMED channel count {n_cols}")

            def read_raw(start, stop):
                if transposed:
                    arr = np.asarray(X[:, start:stop], dtype=np.float32)
                else:
                    arr = np.asarray(X[start:stop, :], dtype=np.float32).T
                return np.ascontiguousarray(arr[:n_eeg])

            total = n_samples
            sums = np.zeros(n_eeg, dtype=np.float64)
            sumsq = np.zeros(n_eeg, dtype=np.float64)
            for s in range(0, total, SUB_BLOCK_SAMPLES):
                block = read_raw(s, min(total, s + SUB_BLOCK_SAMPLES))
                if not np.isfinite(block).all():
                    raise ValueError(f"non-finite NMED data in {rel}")
                b64 = block.astype(np.float64, copy=False)
                sums += b64.sum(axis=1)
                sumsq += (b64 * b64).sum(axis=1)
            if total <= 0:
                raise ValueError("NMED has zero samples")
            mean = sums / float(total)
            var = np.maximum(0.0, sumsq / float(total) - mean * mean)
            stds = np.sqrt(var)
            med = float(np.median(stds))
            mad = float(np.median(np.abs(stds - med)))
            thresh = float(med + 6.0 * mad)
            bad_idx = np.where((stds > thresh) | (stds < 5.0))[0]
            if len(bad_idx) == n_eeg:
                raise ValueError("all NMED channels flagged bad")
            bad_names = [pos_names[int(j)] for j in bad_idx]
            if len(bad_idx):
                info = _source_info(pos_names, pos_coords)
                origin = _check_origin("auto", info)
                pos = info._get_channel_positions()
                good = np.setdiff1d(np.arange(n_eeg), bad_idx)
                M_bad = _make_interpolation_matrix(
                    pos[good] - origin, pos[bad_idx] - origin, alpha=0.0
                )
                P = np.zeros((n_eeg, n_eeg), dtype=np.float64)
                P[np.ix_(good, good)] = np.eye(len(good), dtype=np.float64)
                P[np.ix_(bad_idx, good)] = np.asarray(M_bad, dtype=np.float64)
            else:
                P = np.eye(n_eeg, dtype=np.float64)
            C = np.eye(n_eeg, dtype=np.float64) - np.ones((n_eeg, n_eeg), dtype=np.float64) / float(n_eeg)
            M_eff = (mapping.astype(np.float64) @ (C @ P)).astype(np.float32)
            if not np.isfinite(M_eff).all():
                raise ValueError("non-finite NMED composed mapping")
            meta.update(
                sfreq=fs, duration_seconds=float(total / fs),
                n_source_channels=n_eeg, n_bads=int(len(bad_idx)),
                bad_channels=bad_names, bad_threshold_uv=thresh,
                median_channel_std_uv=med, channel_std_mad_uv=mad,
                sfp_fit=fit_meta,
            )
            yield from iter_mapped_records(
                read_raw, total, M_eff, fs, "nmed_t", subject,
                stem, canonical, "average", f"{path.resolve()}|{stem}",
                chunk_seconds=chunk_seconds,
            )

    return gen(), meta


def _prepare_ds004621(rel, info, paths, work_dir, assets, chunk_seconds):
    m = info.get("meta") or {}
    subject = str(m.get("subject") or rel.split("/")[0])
    canonical = f"ds004621:{subject}"
    base_session = Path(rel).name
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "unknown", "session_id": base_session,
    }

    def gen():
        vhdr = None
        for r, p in paths.items():
            if str(r).lower().endswith(".vhdr"):
                vhdr = Path(p)
                break
        if vhdr is None:
            raise ValueError(f"missing .vhdr for ds004621 source {rel}")
        raw = None
        try:
            raw = mne.io.read_raw_brainvision(str(vhdr), preload=False, verbose="ERROR")
            clean = [_EAR_RE.sub("", str(n).strip()) for n in raw.ch_names]
            names, coords, picks, missing = map_labels_std1005(clean)
            if len(names) < 8:
                raise ValueError(
                    f"ds004621 too few mapped channels: {len(names)}, missing={missing[:5]}"
                )
            mapping = build_spline_mapping(names, coords)
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            meta.update(
                sfreq=sfreq, duration_seconds=float(n_times / sfreq),
                n_source_channels=len(names), n_bads=0, bad_channels=[],
                bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                dropped_channels=missing,
            )

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=picks, units="uV")

            yield from iter_mapped_records(
                getter, n_times, mapping, sfreq, "ds004621", subject,
                base_session, canonical, "unknown",
                f"{path_key(vhdr)}|{base_session}", chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass

    return gen(), meta


def path_key(p: Path) -> str:
    return str(Path(p).resolve())


def _prepare_ds004718(rel, info, paths, work_dir, assets, chunk_seconds):
    m = info.get("meta") or {}
    subject = str(m.get("subject") or rel.split("/")[0])
    stem = Path(rel).stem
    canonical = f"ds004718:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "unknown", "session_id": stem,
    }

    def gen():
        set_path = None
        fdt_path = None
        for r, p in paths.items():
            if str(r).lower().endswith(".set"):
                set_path = Path(p)
            elif str(r).lower().endswith(".fdt"):
                fdt_path = Path(p)
        if set_path is None or fdt_path is None:
            raise ValueError(f"ds004718 source {rel} missing .set/.fdt pair")
        mat = sio.loadmat(
            str(set_path), squeeze_me=True, struct_as_record=False,
            variable_names=("nbchan", "pnts", "srate", "chanlocs", "data", "datfile", "ref"),
        )
        try:
            datfile = _decode_text(mat.get("datfile", "") or "").strip()
            datafield = _decode_text(mat.get("data", "") or "").strip()
            _ = datafield
            if datfile and Path(datfile).name != fdt_path.name:
                raise ValueError(
                    f"ds004718 .set datfile {datfile!r} != fdt {fdt_path.name!r}"
                )
            nbchan = int(mat["nbchan"])
            pnts = int(mat["pnts"])
            srate = float(mat["srate"])
            chanlocs = np.atleast_1d(mat["chanlocs"])
            if len(chanlocs) != nbchan:
                raise ValueError(
                    f"ds004718 chanlocs {len(chanlocs)} != nbchan {nbchan}"
                )
            cf = _std1005_cf()
            pos = _std1005_pos()
            names, coords, pick_rows, missing = [], [], [], []
            seen = set()
            for i, c in enumerate(chanlocs):
                typ = str(getattr(c, "type", "")).strip().upper()
                if typ != "EEG":
                    continue
                lab = str(getattr(c, "labels", getattr(c, "label", ""))).strip()
                canon = cf.get(lab.casefold())
                if canon is None:
                    missing.append(lab)
                    continue
                if canon in ("M1", "M2"):
                    continue
                if canon in seen:
                    raise ValueError(f"duplicate ds004718 label {canon!r}")
                seen.add(canon)
                names.append(canon)
                coords.append(pos[canon])
                pick_rows.append(i)
            if len(names) < 8:
                raise ValueError(f"ds004718 too few EEG channels: {len(names)}")
            mapping = build_spline_mapping(names, np.asarray(coords, dtype=np.float32))
            expected = pnts * nbchan * 4
            actual = fdt_path.stat().st_size
            if actual != expected:
                raise ValueError(
                    f"ds004718 fdt size {actual} != pnts*nbchan*4 {expected}"
                )
            mm = np.memmap(
                str(fdt_path), dtype="<f4", mode="r", shape=(pnts, nbchan)
            )
            try:
                picks = np.asarray(pick_rows, dtype=int)
                meta.update(
                    sfreq=srate, duration_seconds=float(pnts / srate),
                    n_source_channels=len(names), n_bads=0, bad_channels=[],
                    bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                    dropped_channels=missing,
                )

                def getter(s, e):
                    return np.ascontiguousarray(
                        mm[s:e][:, picks].T, dtype=np.float32
                    )

                yield from iter_mapped_records(
                    getter, pnts, mapping, srate, "ds004718", subject,
                    stem, canonical, "unknown", f"{path_key(set_path)}|{stem}",
                    chunk_seconds=chunk_seconds,
                )
            finally:
                try:
                    if getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()
                except Exception:
                    pass
                del mm
        finally:
            try:
                mat.clear()
            except Exception:
                pass

    return gen(), meta


def _decode_text(v) -> str:
    if isinstance(v, (bytes, bytearray, np.bytes_)):
        return bytes(v).decode("utf-8", errors="replace")
    return str(v)


def _things_unpack(obj):
    if isinstance(obj, np.ndarray) and obj.ndim == 0 and obj.dtype == object:
        obj = obj.item()
    if not isinstance(obj, dict):
        raise ValueError(f"unexpected THINGS npy object type {type(obj).__name__}")
    lower = {}
    for k, v in obj.items():
        lower[_decode_text(k).strip().lower()] = v

    def pick(keys):
        for k in keys:
            if k in lower:
                return lower[k]
        return None

    data = pick(("raw_eeg_data", "eeg_data", "raw_data", "data"))
    if data is None:
        best = None
        for k, v in lower.items():
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.size > (best[1].size if best else 0):
                best = (k, v)
        if best is not None:
            data = best[1]
    if data is None:
        raise ValueError(f"THINGS npy missing data array; keys={sorted(lower)[:25]}")
    ch_names = pick(("ch_names", "chan_names", "channel_names", "channels", "labels", "eeg_channels", "channel_labels"))
    ch_types = pick(("ch_types", "channel_types", "types", "chan_types"))
    sfreq_v = pick(("sfreq", "srate", "fs", "sampling_rate", "sample_rate"))
    units_v = pick(("units", "unit", "data_units"))
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(f"THINGS data array must be 2D, got {arr.shape}")
    names_in = None
    if ch_names is not None:
        if isinstance(ch_names, np.ndarray):
            ch_names = ch_names.reshape(-1).tolist()
        names_in = [_decode_text(x).strip() for x in list(ch_names)]
        n_ch = len(names_in)
        if arr.shape[0] == n_ch:
            pass
        elif arr.shape[1] == n_ch:
            arr = arr.T
        else:
            raise ValueError(
                f"THINGS channel names {n_ch} do not match array shape {arr.shape}"
            )
    elif arr.shape[0] > arr.shape[1]:
        arr = arr.T
    n_ch = int(arr.shape[0])
    type_keep = None
    if ch_types is not None:
        if isinstance(ch_types, np.ndarray):
            ch_types = ch_types.reshape(-1).tolist()
        ch_types = [_decode_text(x).strip().lower() for x in list(ch_types)]
        if len(ch_types) == n_ch and any("eeg" in t for t in ch_types):
            type_keep = {i for i, t in enumerate(ch_types) if "eeg" in t}
    if names_in is None:
        raise ValueError(f"THINGS npy missing channel names; keys={sorted(lower)[:25]}")
    cf = _std1005_cf()
    pos = _std1005_pos()
    keep_names, keep_idx, coords = [], [], []
    missing = []
    seen = set()
    for i, lab in enumerate(names_in):
        if type_keep is not None and i not in type_keep:
            continue
        canon = cf.get(lab.strip().casefold())
        if canon is None:
            missing.append(lab)
            continue
        if canon in seen:
            raise ValueError(f"duplicate THINGS label {canon!r}")
        seen.add(canon)
        keep_names.append(canon)
        keep_idx.append(i)
        coords.append(pos[canon])
    if len(keep_names) < 8:
        raise ValueError(
            f"THINGS too few mapped EEG channels {len(keep_names)}; missing={missing[:5]}"
        )
    sfreq = 1000.0
    if sfreq_v is not None:
        sfreq = float(np.asarray(sfreq_v).reshape(-1)[0])
    scale = 1.0
    if units_v is not None:
        u = _decode_text(units_v).strip().lower().replace("μ", "u").replace("µ", "u")
        if u in ("v", "volt", "volts"):
            scale = 1e6
        elif u in ("mv", "millivolt", "millivolts"):
            scale = 1e3
        elif u in ("uv", "microvolt", "microvolts", "micro"):
            scale = 1.0
    else:
        sample_n = min(int(arr.shape[1]), 20000)
        probe_idx = keep_idx[: min(4, len(keep_idx))]
        sample = np.asarray(arr[np.asarray(probe_idx), :sample_n], dtype=np.float64)
        med_std = float(np.median(np.std(sample, axis=1)))
        if med_std < 1e-2:
            scale = 1e6
    return arr, np.asarray(keep_idx, dtype=int), keep_names, np.asarray(coords, dtype=np.float32), sfreq, scale, missing


def _prepare_things2(rel, info, paths, work_dir, assets, chunk_seconds):
    path = _single_file_path(info, paths)
    m = info.get("meta") or {}
    subject = str(m.get("subject") or Path(rel).stem)
    canonical = f"things2:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "unknown", "session_id": subject,
    }

    def gen():
        zf = None
        tmp = None
        total_dur = 0.0
        sfreq_seen = 0.0
        nsrc = 0
        try:
            zf = zipfile.ZipFile(str(path), "r")
            infos = [
                zi for zi in zf.infolist()
                if (not zi.is_dir()) and zi.filename.lower().endswith(".npy")
                and "raw_eeg" in zi.filename.lower()
            ]
            if not infos:
                infos = [
                    zi for zi in zf.infolist()
                    if (not zi.is_dir()) and zi.filename.lower().endswith(".npy")
                ]
            if not infos:
                raise ValueError(f"no raw_eeg .npy entries in {path}")
            infos = sorted(infos, key=lambda zi: _natural_key(zi.filename))
            entry_names = [zi.filename for zi in infos]
            for zi in infos:
                ensure_disk(int(zi.file_size) + 512 * 1024**2, f"before extract {zi.filename}")
                tmp = work_dir / (
                    "things_" + hashlib.md5(zi.filename.encode()).hexdigest()[:12] + ".npy"
                )
                if tmp.exists():
                    tmp.unlink()
                with zf.open(zi, "r") as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                if tmp.stat().st_size != int(zi.file_size):
                    raise ValueError(
                        f"THINGS extracted size {tmp.stat().st_size} != {zi.file_size}"
                    )
                obj = np.load(str(tmp), allow_pickle=True)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                tmp = None
                arr, keep_idx, names, coords, sfreq, scale, missing = _things_unpack(obj)
                del obj
                mapping = build_spline_mapping(names, coords)
                n_times = int(arr.shape[1])

                def getter(s, e, arr=arr, keep_idx=keep_idx, scale=scale):
                    block = np.asarray(arr[keep_idx, s:e], dtype=np.float32)
                    if scale != 1.0:
                        block = block * np.float32(scale)
                    return block

                p = Path(zi.filename)
                ses = next((x for x in p.parts if x.lower().startswith("ses-")), None)
                base_sid = f"{ses}-{p.stem}" if ses else p.stem
                sfreq_seen = float(sfreq)
                nsrc = len(names)
                yield from iter_mapped_records(
                    getter, n_times, mapping, float(sfreq), "things2", subject,
                    base_sid, canonical, "unknown",
                    f"{path_key(path)}|{zi.filename}|{base_sid}",
                    chunk_seconds=chunk_seconds,
                )
                total_dur += float(n_times) / float(sfreq)
                getter = None
                del arr
            meta.update(
                sfreq=sfreq_seen, duration_seconds=total_dur,
                n_source_channels=nsrc, n_bads=0, bad_channels=[],
                bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                entries=entry_names,
            )
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if zf is not None:
                try:
                    zf.close()
                except Exception:
                    pass

    return gen(), meta


def _norm_ch(name: str) -> str:
    return re.sub(r"[\s.]+", "", str(name).strip()).casefold()


def _prepare_ahphy_sleep(rel, info, paths, work_dir, assets, chunk_seconds):
    path = _single_file_path(info, paths)
    m = info.get("meta") or {}
    subject = str(m.get("subject") or "EPCTL01")
    canonical = f"ahphy_sleep:{subject}"
    meta = {
        "subject_id": subject, "canonical_subject_id": canonical,
        "reference_type": "unknown", "session_id": subject,
    }

    def gen():
        pos_path = assets.get("positions_pos")
        if not pos_path:
            raise ValueError("AHPHY manifest missing positions_pos asset")
        pos_names, pos_coords, fit_meta = _load_positions_pos(pos_path)
        pos_lookup = {_norm_ch(n): i for i, n in enumerate(pos_names)}

        def match_pos_index(ch):
            key = _norm_ch(ch)
            if key in pos_lookup:
                return pos_lookup[key]
            for suffix in ("-ref", "-"):
                if key.endswith(suffix):
                    base = key[: -len(suffix)]
                    if base in pos_lookup:
                        return pos_lookup[base]
            return None

        zf = None
        raw = None
        tmp = None
        try:
            zf = zipfile.ZipFile(str(path), "r")
            infos = [
                zi for zi in zf.infolist()
                if (not zi.is_dir()) and zi.filename.lower().endswith(".edf")
                and not zi.filename.startswith("__MACOSX")
            ]
            if not infos:
                raise ValueError(f"no .edf entries in {path}")
            infos = sorted(
                infos,
                key=lambda zi: (
                    0 if ("eeg" in zi.filename.lower() and "poly" not in zi.filename.lower()) else 1,
                    -int(zi.file_size),
                    zi.filename,
                ),
            )
            chosen = None
            for zi in infos:
                ensure_disk(int(zi.file_size) + 512 * 1024**2, f"before extract {zi.filename}")
                if tmp is not None and tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                tmp = work_dir / (
                    "ahphy_" + hashlib.md5(zi.filename.encode()).hexdigest()[:12] + ".edf"
                )
                if tmp.exists():
                    tmp.unlink()
                with zf.open(zi, "r") as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                if tmp.stat().st_size != int(zi.file_size):
                    raise ValueError(
                        f"AHPHY extracted size {tmp.stat().st_size} != {zi.file_size}"
                    )
                raw = mne.io.read_raw_edf(str(tmp), preload=False, verbose="ERROR")
                picks = []
                pos_idx = []
                seen = set()
                for i, ch in enumerate(raw.ch_names):
                    j = match_pos_index(ch)
                    if j is None:
                        continue
                    if j in seen:
                        raise ValueError(f"duplicate AHPHY EEG label {ch!r}")
                    seen.add(j)
                    picks.append(i)
                    pos_idx.append(j)
                if len(picks) < 8:
                    raw.close()
                    raw = None
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    tmp = None
                    continue
                if len(picks) != len(pos_names):
                    raise ValueError(
                        f"AHPHY expected {len(pos_names)} EEG channels from positions, "
                        f"matched {len(picks)} in {zi.filename}"
                    )
                chosen = (zi, picks, pos_idx)
                break
            if chosen is None:
                raise ValueError(f"no AHPHY EDF with matching EEG channels in {path}")
            zi, picks, pos_idx = chosen
            src_names = [pos_names[j] for j in pos_idx]
            src_coords = np.asarray([pos_coords[j] for j in pos_idx], dtype=np.float32)
            mapping = build_spline_mapping(src_names, src_coords)
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            base_sid = Path(zi.filename).stem
            meta.update(
                sfreq=sfreq, duration_seconds=float(n_times / sfreq),
                n_source_channels=len(picks), n_bads=0, bad_channels=[],
                bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                edf_entry=zi.filename, positions_fit=fit_meta,
            )

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=picks, units="uV")

            yield from iter_mapped_records(
                getter, n_times, mapping, sfreq, "ahphy_sleep", subject,
                base_sid, canonical, "unknown",
                f"{path_key(path)}|{zi.filename}|{base_sid}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if zf is not None:
                try:
                    zf.close()
                except Exception:
                    pass

    return gen(), meta


_READERS = {
    "zuco2": _prepare_zuco2,
    "bnci2020_001": _prepare_bnci2020,
    "nmed_t": _prepare_nmed_t,
    "brandl2020": _prepare_brandl2020,
    "ds004621": _prepare_ds004621,
    "ds004718": _prepare_ds004718,
    "things2": _prepare_things2,
    "ahphy_sleep": _prepare_ahphy_sleep,
}


def prepare_source(ds: str, rel: str, info: dict, paths: dict[str, Path],
                   work_dir: str | Path, assets: dict, *,
                   chunk_seconds: float = 600.0):
    fn = _READERS.get(ds)
    if fn is None:
        raise ValueError(f"unsupported wave3 dataset: {ds!r}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    return fn(rel, info, paths, work_dir, assets or {}, float(chunk_seconds))
