#!/usr/bin/env python3
"""Streaming readers for wave4 A/B datasets (61ch standard 10-10 target)."""
from __future__ import annotations

import gc
import hashlib
import os
import re
import shutil
import struct
import tarfile
import warnings
from pathlib import Path

import numpy as np
import scipy.io as sio
import mne

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

import wave3_readers as W3
from wave3_readers import (
    TARGET_CHS, build_spline_mapping, iter_mapped_records, path_key,
    DiskGuardError,
)
from neobert.eeg.sources import SourceRecord

DATASET_REFERENCE = {
    "ma2020": "unknown", "zhou2020": "unknown", "ds007221": "unknown",
    "ds004952": "unknown", "ds008730": "average",
    "ds005286": "unknown", "ds005289": "unknown", "ds005291": "unknown",
    "ds005292": "unknown", "ds005293": "unknown",
    "openbmi": "unknown", "mipdb": "average", "gao2026": "unknown",
    "yang2025": "unknown", "jeong2020": "unknown", "liu2022": "unknown",
    "guttmann_ssvep": "unknown", "guttmann_p300_4l": "unknown",
    "guttmann_p300_5l": "unknown",
    "ds005505": "average", "ds005506": "average", "ds005507": "average",
    "ds005508": "average", "ds005509": "average", "ds005511": "average",
    "ds005512": "average", "ds005514": "average", "ds005515": "average",
}
for _k in list(DATASET_REFERENCE):
    W3.DATASET_REFERENCE.setdefault(_k, DATASET_REFERENCE[_k])

_MASTOIDS = {"M1", "M2", "A1", "A2"}
_EXTRA_EXCLUDE = {"CB1", "CB2", "LZ"}
_CORRUPT_ABS_UV = 1e7
_MAX_CORRUPT_CHANNELS = 8
_NON_EEG_RE = re.compile(
    r"(?i)(eog|heo|veo|emg|ekg|ecg|trigger|trig|stim|marker|annot|aux|poly|"
    r"gsr|eda|resp|sess|cell|bgin|stm|fix|fbk|iti|trsp|status|^ref$|^gnd$|^io|"
    r"^m[12]$|^a[12]$|^cb[12]$|^lz$)"
)

_DISK_HOOK = None


def set_disk_hook(fn):
    global _DISK_HOOK
    _DISK_HOOK = fn


def ensure_disk(extra_bytes: int, context: str, root: Path | None = None) -> None:
    if _DISK_HOOK is not None:
        _DISK_HOOK(int(extra_bytes), context)
    else:
        W3.ensure_disk(extra_bytes, context, root=root)


def _std1005_map(labels, types=None):
    cf = W3._std1005_cf()
    pos = W3._std1005_pos()
    names, coords, picks, dropped = [], [], [], []
    seen = set()
    for i, lab in enumerate(labels):
        text = str(lab).strip()
        if types is not None and i < len(types):
            if str(types[i]).strip().lower() not in ("eeg",):
                dropped.append(text)
                continue
        if _NON_EEG_RE.search(text):
            dropped.append(text)
            continue
        canon = cf.get(text.casefold())
        if canon is None or canon in _MASTOIDS or canon in _EXTRA_EXCLUDE:
            dropped.append(text)
            continue
        if canon in seen:
            dropped.append(text)
            continue
        seen.add(canon)
        names.append(canon)
        coords.append(pos[canon])
        picks.append(i)
    return names, np.asarray(coords, dtype=np.float32), picks, dropped


def _sample_stds(raw, picks, n_blocks: int = 16, block: int = 2000) -> np.ndarray:
    n = int(raw.n_times)
    picks = list(int(x) for x in picks)
    if n <= 0 or not picks:
        raise ValueError("empty source recording")
    block = min(block, n)
    last = max(0, n - block)
    starts = sorted(set(int(x) for x in np.linspace(0, last, num=min(n_blocks, 16))))
    stds = np.zeros(len(picks), dtype=np.float64)
    for s in starts:
        e = min(n, s + block)
        d = raw.get_data(start=s, stop=e, picks=picks, units="uV")
        if d.shape[0] != len(picks):
            raise ValueError(f"get_data picks mismatch {d.shape[0]} != {len(picks)}")
        sd = np.nanstd(d, axis=1)
        sd = np.nan_to_num(sd, nan=0.0, posinf=0.0, neginf=0.0)
        stds = np.maximum(stds, sd)
    return stds


def _scan_corrupt_channels(raw, picks, *, abs_uv=_CORRUPT_ABS_UV,
                           block_samples: int = 65536) -> np.ndarray:
    n = int(raw.n_times)
    picks = [int(x) for x in picks]
    if n <= 0 or not picks:
        raise ValueError("empty source recording")
    counts = np.zeros(len(picks), dtype=np.int64)
    for start in range(0, n, int(block_samples)):
        stop = min(n, start + int(block_samples))
        d = raw.get_data(start=start, stop=stop, picks=picks, units="uV")
        if d.shape != (len(picks), stop - start):
            raise ValueError(f"get_data picks mismatch {d.shape} for corrupt scan at {start}")
        bad = (~np.isfinite(d)) | (np.abs(d) > float(abs_uv))
        counts += bad.sum(axis=1, dtype=np.int64)
    return counts


def _verify_flat_channels(raw, picks, *, units: str, n_times: int,
                          tol_uv: float = 1e-3,
                          block_samples: int = 32768) -> dict:
    picks = [int(x) for x in picks]
    n_times = int(n_times)
    if not picks or n_times <= 0:
        raise ValueError("empty extra-channel scan")
    lo = None
    hi = None
    blocks = 0
    for start in range(0, n_times, int(block_samples)):
        stop = min(n_times, start + int(block_samples))
        d = raw.get_data(start=start, stop=stop, picks=picks, units=units)
        if d.shape != (len(picks), stop - start):
            raise ValueError(f"get_data picks mismatch {d.shape} for flat check at {start}")
        if not np.isfinite(d).all():
            raise ValueError(f"non-finite values in extra inactive BDF channels at {start}")
        bmin = d.min(axis=1)
        bmax = d.max(axis=1)
        lo = bmin if lo is None else np.minimum(lo, bmin)
        hi = bmax if hi is None else np.maximum(hi, bmax)
        blocks += 1
    ptp = hi - lo
    max_ptp = float(np.max(ptp))
    nbad = int((ptp > float(tol_uv)).sum())
    if nbad:
        raise ValueError(
            f"extra BDF EEG channels are not flat/inactive: {nbad} channel(s) "
            f"max_ptp={float(np.max(ptp)):.6g}uV > {tol_uv}uV"
        )
    return {
        "blocks": blocks,
        "samples_scanned": n_times,
        "max_ptp_uv": max_ptp,
        "tolerance_uv": float(tol_uv),
    }


def _trim_trailing_nonfinite(raw, picks, n_times: int, sfreq: float) -> int:
    """Return effective n_times after dropping a trailing all-nonfinite padded tail."""
    n_times = int(n_times)
    if n_times <= 0:
        return 0
    block = max(int(max(1.0, sfreq)), 1000)
    end = n_times
    while end > 0:
        start = max(0, end - block)
        d = raw.get_data(start=start, stop=end, picks=picks, units="uV")
        ok = np.isfinite(d).all(axis=0)
        if ok.any():
            return start + int(np.where(ok)[0][-1]) + 1
        end = start
    return 0

def _egi_select_and_mapping(raw, *, allow_vertex: bool, scan_corrupt: bool = False):
    labels = [str(x).strip() for x in raw.ch_names]
    gsn128 = mne.channels.make_standard_montage("GSN-HydroCel-128").get_positions()["ch_pos"]
    gsn129 = mne.channels.make_standard_montage("GSN-HydroCel-129").get_positions()["ch_pos"]
    vertex_coord = gsn129.get("Cz", gsn128.get("Cz"))
    cand_labels, cand_coords, cand_idx = [], [], []
    dropped = []
    vertex_added = False
    for i, lab in enumerate(labels):
        m = re.fullmatch(r"E(\d+)", lab)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 128 and f"E{n}" in gsn128:
                cand_labels.append(f"E{n}")
                cand_coords.append(gsn128[f"E{n}"])
                cand_idx.append(i)
            elif n == 129 and allow_vertex and vertex_added is False:
                if vertex_coord is None:
                    dropped.append(lab)
                    continue
                cand_labels.append("E129")
                cand_coords.append(vertex_coord)
                cand_idx.append(i)
                vertex_added = True
            else:
                dropped.append(lab)
            continue
        if allow_vertex and lab.upper() in ("VREF", "E129", "REF"):
            if lab.upper() == "REF" or lab.upper() == "VREF":
                if vertex_added is False and vertex_coord is not None:
                    cand_labels.append(lab)
                    cand_coords.append(vertex_coord)
                    cand_idx.append(i)
                    vertex_added = True
                else:
                    dropped.append(lab)
                continue
            dropped.append(lab)
            continue
        dropped.append(lab)
    if len(cand_idx) < 8:
        raise ValueError(f"too few EGI candidates: {len(cand_idx)}")
    stds = _sample_stds(raw, cand_idx)
    thresh = 1e-3
    active = stds > thresh
    if int(active.sum()) < 8:
        thresh = 1e-9
        active = stds > thresh
    if int(active.sum()) < 8:
        raise ValueError(
            f"too few active EGI channels: {int(active.sum())} of {len(cand_idx)}"
        )
    keep = [i for i, ok in enumerate(active) if ok]
    bad = [cand_labels[i] for i, ok in enumerate(active) if not ok]
    names = [cand_labels[i] for i in keep]
    coords = np.asarray([cand_coords[i] for i in keep], dtype=np.float32)
    picks = [cand_idx[i] for i in keep]
    stds_keep = [float(stds[i]) for i in keep]
    corrupt_names: list[str] = []
    corrupt_counts: dict[str, int] = {}
    corrupt_scan = {"enabled": False}
    if scan_corrupt:
        counts = _scan_corrupt_channels(raw, picks)
        corrupt_pos = [j for j, nbad in enumerate(counts) if int(nbad) > 0]
        if len(corrupt_pos) > _MAX_CORRUPT_CHANNELS:
            detail = {names[j]: int(counts[j]) for j in corrupt_pos}
            raise ValueError(
                f"too many corrupted EGI channels ({len(corrupt_pos)} > "
                f"{_MAX_CORRUPT_CHANNELS}): {detail}"
            )
        corrupt_names = [names[j] for j in corrupt_pos]
        corrupt_counts = {names[j]: int(counts[j]) for j in corrupt_pos}
        if corrupt_pos:
            drop = set(corrupt_pos)
            names = [n for j, n in enumerate(names) if j not in drop]
            coords = np.asarray(
                [c for j, c in enumerate(coords) if j not in drop], dtype=np.float32
            )
            picks = [p for j, p in enumerate(picks) if j not in drop]
            stds_keep = [s for j, s in enumerate(stds_keep) if j not in drop]
            if len(names) < 8:
                raise ValueError(
                    f"too few active EGI channels after corrupt drop: {len(names)}"
                )
        corrupt_scan = {
            "enabled": True,
            "abs_threshold_uv": float(_CORRUPT_ABS_UV),
            "max_corrupt_channels": int(_MAX_CORRUPT_CHANNELS),
            "samples_scanned": int(raw.n_times),
            "corrupt_sample_counts": corrupt_counts,
        }
    mapping = build_spline_mapping(names, coords)
    mapping_car = (mapping - mapping.mean(axis=1, keepdims=True)).astype(np.float32)
    if not np.isfinite(mapping_car).all():
        raise ValueError("non-finite EGI CAR mapping")
    bad_all = bad + corrupt_names
    info = {
        "n_source_channels": len(names), "n_bads": len(bad_all),
        "bad_channels": bad_all, "bad_threshold_uv": float(thresh),
        "median_channel_std_uv": float(np.median(stds_keep)),
        "dropped_channels": dropped,
        "corrupt_channels": corrupt_names,
        "corrupt_sample_counts": corrupt_counts,
        "corrupt_scan": corrupt_scan,
    }
    return picks, mapping_car, info


def _find_suffix(paths: dict, suffix: str) -> Path | None:
    for r, p in paths.items():
        if str(r).lower().endswith(suffix):
            return Path(p)
    return None


def _stage_bv(rel: str, paths: dict, work_dir: Path):
    vhdr = _find_suffix(paths, ".vhdr")
    eeg = _find_suffix(paths, ".eeg")
    vmrk = _find_suffix(paths, ".vmrk")
    if vhdr is None or eeg is None:
        raise ValueError(f"missing BrainVision vhdr/eeg for {rel}: {sorted(paths)}")
    text = vhdr.read_text(encoding="utf-8", errors="replace")
    m_data = re.search(r"(?im)^DataFile=(.*)$", text)
    m_mark = re.search(r"(?im)^MarkerFile=(.*)$", text)
    data_name = m_data.group(1).strip() if m_data else eeg.name
    mark_name = m_mark.group(1).strip() if m_mark else (vmrk.name if vmrk else "")
    need_stage = (
        Path(data_name).name != eeg.name
        or (vmrk is not None and Path(mark_name).name != vmrk.name)
        or "/" in data_name or "\\" in data_name
        or (vmrk is not None and ("/" in mark_name or "\\" in mark_name))
    )
    if not need_stage:
        return vhdr, None
    tmp = work_dir / ("bvstage_" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12])
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    new_lines = []
    for line in text.splitlines():
        if re.match(r"(?i)^DataFile=", line):
            new_lines.append(f"DataFile={eeg.name}")
        elif re.match(r"(?i)^MarkerFile=", line):
            new_lines.append(f"MarkerFile={vmrk.name}" if vmrk else line)
        else:
            new_lines.append(line)
    staged_vhdr = tmp / vhdr.name
    staged_vhdr.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.symlink(str(eeg.resolve()), str(tmp / eeg.name))
    if vmrk is not None:
        os.symlink(str(vmrk.resolve()), str(tmp / vmrk.name))
    return staged_vhdr, tmp


def _base_meta(ds: str, rel: str, info: dict, default_ref: str):
    m = info.get("meta") or {}
    subject = str(m.get("subject") or m.get("participant_id") or Path(rel).parts[0])
    canonical = str(m.get("canonical_subject_id") or f"{ds}:{subject}")
    session = str(m.get("session_id") or Path(rel).stem)
    ref = str(m.get("reference_type") or default_ref)
    return subject, canonical, session, ref


def _prepare_bv(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    subject, canonical, base_session, ref = _base_meta(ds, rel, info, "unknown")
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": ref, "session_id": base_session}

    def gen():
        staged, tmp = _stage_bv(rel, paths, work_dir)
        raw = None
        try:
            raw = mne.io.read_raw_brainvision(str(staged), preload=False, verbose="ERROR")
            types = raw.get_channel_types()
            labels = [W3._EAR_RE.sub("", str(x).strip()) for x in raw.ch_names]
            names, coords, picks, dropped = _std1005_map(labels, types)
            if len(names) < 8:
                raise ValueError(f"too few mapped channels {len(names)}; dropped={dropped[:10]}")
            mapping = build_spline_mapping(names, coords)
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            orig_units = getattr(raw, "_orig_units", {}) or {}
            eeg_units = [
                str(orig_units.get(ch, "")).strip().casefold()
                for ch, t in zip(raw.ch_names, types) if str(t).lower() == "eeg"
            ]
            unknown_units = bool(eeg_units) and all(
                u in ("", "n/a", "?v", "?") for u in eeg_units
            )
            # Some BDF writers emit '?V' physical dimension while storing uV values.
            # MNE treats unknown unit as volts and get_data(units='uV') multiplies
            # by 1e6; use raw numeric values as uV in that case.
            get_units = "V" if unknown_units else "uV"
            meta.update(sfreq=sfreq, duration_seconds=float(n_times / sfreq),
                        n_source_channels=len(names), n_bads=0, bad_channels=[],
                        bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                        dropped_channels=dropped,
                        bdf_unknown_unit_as_uv=bool(unknown_units))

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=picks, units=get_units)

            yield from iter_mapped_records(
                getter, n_times, mapping, sfreq, ds, subject, base_session,
                canonical, ref, f"{path_key(staged)}|{base_session}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
    return gen(), meta


def _prepare_egi_bv(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    subject, canonical, base_session, _ = _base_meta(ds, rel, info, "average")
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": "average", "session_id": base_session}

    def gen():
        staged, tmp = _stage_bv(rel, paths, work_dir)
        raw = None
        try:
            raw = mne.io.read_raw_brainvision(str(staged), preload=False, verbose="ERROR")
            picks, mapping_car, minfo = _egi_select_and_mapping(
                raw, allow_vertex=True, scan_corrupt=True
            )
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            meta.update(sfreq=sfreq, duration_seconds=float(n_times / sfreq), **minfo)
            meta["reference_type"] = "average"

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=picks, units="uV")

            yield from iter_mapped_records(
                getter, n_times, mapping_car, sfreq, ds, subject, base_session,
                canonical, "average", f"{path_key(staged)}|{base_session}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
    return gen(), meta


def _read_label_asset(path: Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return []
    out = []
    start = 1 if lines[0].split("\t")[0].strip().lower() in ("name", "channel", "label") else 0
    for line in lines[start:]:
        if not line.strip():
            continue
        out.append(line.split("\t")[0].strip())
    return out


def _prepare_bdf(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    m = info.get("meta") or {}
    subject, canonical, base_session, ref = _base_meta(ds, rel, info, DATASET_REFERENCE.get(ds, "unknown"))
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": ref, "session_id": base_session}

    def gen():
        bdf = _find_suffix(paths, ".bdf")
        if bdf is None:
            for p in paths.values():
                if str(p).lower().endswith(".bdf"):
                    bdf = Path(p)
                    break
        if bdf is None:
            raise ValueError(f"missing .bdf for {rel}: {sorted(paths)}")
        raw = None
        try:
            ensure_disk(int(m.get("prep_disk_bytes") or 512 * 1024**2), f"bdf open {rel}")
            raw = mne.io.read_raw_bdf(str(bdf), preload=False, verbose="ERROR")
            labels = [str(x).strip() for x in raw.ch_names]
            types = raw.get_channel_types()
            orig_units = getattr(raw, "_orig_units", {}) or {}
            eeg_units = [
                str(orig_units.get(ch, "")).strip().casefold()
                for ch, t in zip(raw.ch_names, types) if str(t).lower() == "eeg"
            ]
            unknown_units = bool(eeg_units) and all(
                u in ("", "n/a", "?v", "?") for u in eeg_units
            )
            # Some BDF writers emit '?V' physical dimension while storing uV values.
            # MNE treats unknown unit as volts and get_data(units='uV') multiplies
            # by 1e6; use raw numeric values as uV in that case.
            get_units = "V" if unknown_units else "uV"
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            map_types = list(types)
            layout_info = None
            asset_key = m.get("labels_asset")
            if asset_key:
                ap = assets.get(asset_key)
                if not ap or not Path(ap).is_file():
                    raise ValueError(f"labels asset missing: {asset_key}={ap!r}")
                alt = _read_label_asset(Path(ap))
                if len(alt) == len(labels):
                    labels = alt
                    layout_info = {
                        "kind": "asset_matches_all_channels",
                        "declared_channels": len(labels),
                        "asset_labels": len(alt),
                    }
                else:
                    eeg_idx = [i for i, t in enumerate(types) if str(t).lower() == "eeg"]
                    if len(alt) == len(eeg_idx):
                        for j, i in enumerate(eeg_idx):
                            labels[i] = alt[j]
                        layout_info = {
                            "kind": "asset_matches_eeg_channels",
                            "declared_channels": len(labels),
                            "eeg_channels": len(eeg_idx),
                            "asset_labels": len(alt),
                        }
                    elif len(alt) < len(eeg_idx):
                        extra_idx = eeg_idx[len(alt):]
                        flat = _verify_flat_channels(
                            raw, extra_idx, units=get_units, n_times=n_times
                        )
                        for j, i in enumerate(eeg_idx[:len(alt)]):
                            labels[i] = alt[j]
                        for i in extra_idx:
                            map_types[i] = "misc"
                        layout_info = {
                            "kind": "asset_prefix_with_inactive_extra_eeg",
                            "declared_channels": len(labels),
                            "eeg_channels": len(eeg_idx),
                            "asset_labels": len(alt),
                            "mapped_eeg_channels": len(alt),
                            "inactive_extra_eeg_channels": len(extra_idx),
                            "inactive_extra_verified": True,
                            "inactive_extra_scan_blocks": flat["blocks"],
                            "inactive_extra_samples_scanned": flat["samples_scanned"],
                            "inactive_extra_max_ptp_uv": flat["max_ptp_uv"],
                            "inactive_extra_tolerance_uv": flat["tolerance_uv"],
                        }
                    else:
                        raise ValueError(
                            f"labels asset {asset_key} len {len(alt)} > BDF EEG channels "
                            f"{len(eeg_idx)} (declared {len(labels)})"
                        )
            names, coords, picks, dropped = _std1005_map(labels, map_types)
            if len(names) < 8:
                raise ValueError(f"too few mapped BDF channels {len(names)}; dropped={dropped[:10]}")
            mapping = build_spline_mapping(names, coords)
            meta.update(sfreq=sfreq, duration_seconds=float(n_times / sfreq),
                        n_source_channels=len(names), n_bads=0, bad_channels=[],
                        bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                        dropped_channels=dropped,
                        bdf_layout=layout_info,
                        bdf_unknown_unit_as_uv=bool(unknown_units))

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=picks, units=get_units)

            yield from iter_mapped_records(
                getter, n_times, mapping, sfreq, ds, subject, base_session,
                canonical, ref, f"{path_key(bdf)}|{base_session}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
    return gen(), meta


def _prepare_mipdb(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    subject, canonical, base_session, _ = _base_meta(ds, rel, info, "average")
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": "average", "session_id": base_session}

    def gen():
        path = _find_suffix(paths, ".raw")
        if path is None:
            if len(paths) == 1:
                path = Path(next(iter(paths.values())))
            else:
                raise ValueError(f"missing .raw for {rel}: {sorted(paths)}")
        raw = None
        try:
            ensure_disk(int((info.get("meta") or {}).get("prep_disk_bytes") or 512 * 1024**2),
                        f"egi open {rel}")
            raw = mne.io.read_raw_egi(str(path), preload=False, verbose="ERROR")
            picks, mapping_car, minfo = _egi_select_and_mapping(raw, allow_vertex=True)
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            meta.update(sfreq=sfreq, duration_seconds=float(n_times / sfreq), **minfo)
            meta["reference_type"] = "average"

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=picks, units="uV")

            yield from iter_mapped_records(
                getter, n_times, mapping_car, sfreq, ds, subject, base_session,
                canonical, "average", f"{path_key(path)}|{base_session}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
    return gen(), meta


def _prepare_openbmi(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    subject, canonical, base_session, ref = _base_meta(ds, rel, info, "unknown")
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": ref, "session_id": base_session}

    def gen():
        path = _find_suffix(paths, ".mat")
        if path is None:
            if len(paths) == 1:
                path = Path(next(iter(paths.values())))
            else:
                raise ValueError(f"missing .mat for {rel}: {sorted(paths)}")
        vars_info = sio.whosmat(str(path))
        struct_vars = [v[0] for v in vars_info if len(v) >= 3 and v[2] == "struct"]
        if not struct_vars:
            raise ValueError(f"no struct variables in {rel}")
        duration_total = 0.0
        for var in struct_vars:
            if not str(var).startswith("EEG_"):
                continue
            m = sio.loadmat(str(path), variable_names=(var,), squeeze_me=True,
                            struct_as_record=False)
            st = m.get(var)
            if st is None or not hasattr(st, "x"):
                del m
                continue
            arr = np.asarray(st.x)
            if arr.ndim != 2:
                raise ValueError(f"OpenBMI {var} x shape {arr.shape}")
            chans = [str(c).strip() for c in np.atleast_1d(getattr(st, "chan", []))]
            if len(chans) != arr.shape[1] and len(chans) == arr.shape[0]:
                arr = arr.T
            if len(chans) != arr.shape[1]:
                raise ValueError(
                    f"OpenBMI {var} channel count {len(chans)} != x shape {arr.shape}"
                )
            names, coords, picks, dropped = _std1005_map(chans, None)
            if len(names) < 8:
                raise ValueError(f"OpenBMI too few mapped channels {len(names)}")
            mapping = build_spline_mapping(names, coords)
            fsv = getattr(st, "fs", None)
            fs = 1000.0
            if fsv is not None:
                try:
                    arr_fs = np.asarray(fsv).reshape(-1)
                    if arr_fs.size and np.isfinite(float(arr_fs[0])) and float(arr_fs[0]) > 0:
                        fs = float(arr_fs[0])
                except Exception:
                    pass
            n_times = int(arr.shape[0])
            duration_total += n_times / fs
            vmeta = {
                "sfreq": fs, "duration_seconds": duration_total,
                "n_source_channels": len(names), "n_bads": 0, "bad_channels": [],
                "bad_threshold_uv": 0.0, "median_channel_std_uv": 0.0,
                "dropped_channels": dropped,
            }
            meta.update(vmeta)

            def getter(s, e, _arr=arr, _picks=picks):
                return np.asarray(_arr[s:e][:, _picks], dtype=np.float32).T

            yield from iter_mapped_records(
                getter, n_times, mapping, fs, ds, subject,
                f"{base_session}:{var}", canonical, ref,
                f"{path_key(path)}|{var}|{base_session}",
                chunk_seconds=chunk_seconds,
            )
            getter = None
            del arr, st, m
            gc.collect()
        meta["duration_seconds"] = duration_total
    return gen(), meta


def _write_sanitized_gdf(src: Path, dst: Path) -> None:
    with Path(src).open("rb") as fh:
        head = fh.read(256)
        if len(head) < 256:
            raise ValueError(f"truncated GDF header: {src}")
        nchan = struct.unpack("<H", head[252:254])[0]
        blocks = struct.unpack("<H", head[184:186])[0]
        expected = 256 + 256 * int(nchan)
        actual = 256 * int(blocks)
        if nchan <= 0 or expected < 256:
            raise ValueError(f"invalid GDF nchan={nchan}")
        hdr = bytearray(fh.read(expected - 256))
        if len(hdr) != expected - 256:
            raise ValueError(f"truncated GDF channel header: {src}")
    if actual > expected:
        head = bytearray(head)
        struct.pack_into("<H", head, 184, expected // 256)
        with Path(src).open("rb") as fi, Path(dst).open("wb") as fo:
            fo.write(head)
            fo.write(hdr)
            fi.seek(actual)
            shutil.copyfileobj(fi, fo, 1 << 20)
    else:
        if actual != expected:
            raise ValueError(f"GDF header blocks mismatch: actual {actual} expected {expected}")
        shutil.copyfile(src, dst)


def _prepare_liu(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    subject, canonical, base_session, ref = _base_meta(ds, rel, info, "unknown")
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": ref, "session_id": base_session}

    def gen():
        tgz = _find_suffix(paths, ".tar.gz")
        if tgz is None:
            if len(paths) == 1:
                tgz = Path(next(iter(paths.values())))
            else:
                raise ValueError(f"missing tar.gz for {rel}: {sorted(paths)}")
        tf = None
        duration_total = 0.0
        dropped_all = []
        n_members = 0
        try:
            tf = tarfile.open(str(tgz), "r:gz")
            members = [m for m in tf.getmembers()
                       if m.isfile() and m.name.lower().endswith((".edf", ".gdf"))]
            if not members:
                raise ValueError(f"no EDF/GDF members in {rel}")
            for idx, member in enumerate(members):
                base = os.path.basename(member.name.replace("\\", "/")) or f"m{idx}"
                base = re.sub(r"[^A-Za-z0-9_.-]+", "_", base)
                src = work_dir / f"liu_{idx:03d}_{base}"
                dst = work_dir / f"liu_{idx:03d}_{base}.sanitized.gdf"
                raw = None
                try:
                    ensure_disk(int(member.size) + 512 * 1024**2, f"tar extract {rel}:{base}")
                    ex = tf.extractfile(member)
                    if ex is None:
                        raise ValueError(f"cannot extract {member.name}")
                    with ex, Path(src).open("wb") as fo:
                        shutil.copyfileobj(ex, fo, 1 << 20)
                    if Path(src).stat().st_size != int(member.size):
                        raise ValueError(
                            f"tar member size {Path(src).stat().st_size} != {member.size}"
                        )
                    with Path(src).open("rb") as fh:
                        magic = fh.read(8)
                    if magic[:3] == b"GDF":
                        _write_sanitized_gdf(src, dst)
                        read_path = dst
                        raw = mne.io.read_raw_gdf(str(read_path), preload=False,
                                                  verbose="ERROR")
                    else:
                        read_path = src
                        raw = mne.io.read_raw_edf(str(read_path), preload=False,
                                                  verbose="ERROR")
                    labels = [str(x).strip() for x in raw.ch_names]
                    types = raw.get_channel_types()
                    names, coords, picks, dropped = _std1005_map(labels, types)
                    if len(names) < 8:
                        raise ValueError(f"Liu too few mapped channels {len(names)}")
                    dropped_all.extend(dropped)
                    mapping = build_spline_mapping(names, coords)
                    sfreq = float(raw.info["sfreq"])
                    n_times_raw = int(raw.n_times)
                    n_times = _trim_trailing_nonfinite(raw, picks, n_times_raw, sfreq)
                    if n_times < n_times_raw:
                        meta["trimmed_trailing_nonfinite_samples"] = int(n_times_raw - n_times)
                    duration_total += n_times / sfreq
                    sess = Path(base).stem
                    meta.update(sfreq=sfreq, duration_seconds=duration_total,
                                n_source_channels=len(names), n_bads=0,
                                bad_channels=[], bad_threshold_uv=0.0,
                                median_channel_std_uv=0.0,
                                dropped_channels=sorted(set(dropped_all)))

                    def getter(s, e, _raw=raw, _picks=picks):
                        return _raw.get_data(start=s, stop=e, picks=_picks, units="uV")

                    yield from iter_mapped_records(
                        getter, n_times, mapping, sfreq, ds, subject, sess,
                        canonical, ref, f"{path_key(tgz)}|{member.name}|{sess}",
                        chunk_seconds=chunk_seconds,
                    )
                    n_members += 1
                finally:
                    if raw is not None:
                        try:
                            raw.close()
                        except Exception:
                            pass
                    for p in (src, dst):
                        try:
                            if p.exists():
                                p.unlink()
                        except OSError:
                            pass
            if n_members == 0:
                raise ValueError(f"no readable sessions in {rel}")
            meta["duration_seconds"] = duration_total
        finally:
            if tf is not None:
                try:
                    tf.close()
                except Exception:
                    pass
    return gen(), meta


def _prepare_hbn(ds, rel, info, paths, work_dir, assets, chunk_seconds):
    import hbn_stream as HBN
    subject, canonical, base_session, _ = _base_meta(ds, rel, info, "average")
    meta = {"subject_id": subject, "canonical_subject_id": canonical,
            "reference_type": "average", "session_id": base_session}

    def gen():
        set_path = _find_suffix(paths, ".set")
        if set_path is None:
            raise ValueError(f"missing .set for {rel}: {sorted(paths)}")
        fif = work_dir / ("hbn_" + hashlib.sha1(rel.encode("utf-8")).hexdigest() + ".fif")
        raw = None
        try:
            raw_total = int(info.get("size") or 0)
            ensure_disk(raw_total + 512 * 1024**2, f"HBN prep {rel}")
            flat_info: dict = {}
            n_bads = int(HBN.prep_to_fif(set_path, fif, flat_info_out=flat_info))
            if flat_info:
                from stream_ingest import CONSTRAINTS
                min_seconds = float(CONSTRAINTS.get("min_record_seconds", 15.0))
                duration = float(flat_info.get("duration_seconds") or 0.0)
                if duration + 1e-9 >= min_seconds:
                    raise ValueError("all EEG channels flagged bad")
                meta.update(
                    sfreq=float(flat_info.get("sfreq") or 0.0),
                    duration_seconds=duration,
                    n_source_channels=int(flat_info.get("n_channels") or 0),
                    n_bads=int(flat_info.get("n_bads") or 0),
                    bad_channels=[],
                    bad_threshold_uv=0.0,
                    median_channel_std_uv=float(flat_info.get("median_channel_std_uv") or 0.0),
                    dropped_channels=[],
                    policy_excluded={
                        "reason": "record_too_short",
                        "detail": "all_eeg_flat",
                        "all_eeg_flat": True,
                        "n_channels": int(flat_info.get("n_channels") or 0),
                        "n_bads": int(flat_info.get("n_bads") or 0),
                        "duration_seconds": duration,
                        "min_seconds": min_seconds,
                        "median_channel_std_uv": float(flat_info.get("median_channel_std_uv") or 0.0),
                        "min_channel_std_uv": float(flat_info.get("min_channel_std_uv") or 0.0),
                        "max_channel_std_uv": float(flat_info.get("max_channel_std_uv") or 0.0),
                    },
                )
                return
            ensure_disk(512 * 1024**2, f"HBN fif {rel}")
            raw = mne.io.read_raw_fif(str(fif), preload=False, verbose="ERROR")
            nchan = len(raw.ch_names)
            if nchan != len(TARGET_CHS):
                raise ValueError(f"HBN FIF channel count {nchan} != {len(TARGET_CHS)}")
            sfreq = float(raw.info["sfreq"])
            n_times = int(raw.n_times)
            meta.update(sfreq=sfreq, duration_seconds=float(n_times / sfreq),
                        n_source_channels=nchan, n_bads=n_bads, bad_channels=[],
                        bad_threshold_uv=0.0, median_channel_std_uv=0.0,
                        dropped_channels=[])

            def getter(s, e):
                return raw.get_data(start=s, stop=e, picks=list(range(nchan)),
                                    units="uV")

            yield from iter_mapped_records(
                getter, n_times, None, sfreq, ds, subject, base_session,
                canonical, "average", f"{path_key(set_path)}|{base_session}",
                chunk_seconds=chunk_seconds,
            )
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
            try:
                if fif.exists():
                    fif.unlink()
            except OSError:
                pass
    return gen(), meta


_READERS = {
    "ma2020": _prepare_bdf,
    "zhou2020": _prepare_bdf,
    "ds007221": _prepare_bv,
    "ds004952": _prepare_egi_bv,
    "ds008730": _prepare_egi_bv,
    "ds005286": _prepare_bv,
    "ds005289": _prepare_bv,
    "ds005291": _prepare_bv,
    "ds005292": _prepare_bdf,
    "ds005293": _prepare_bv,
    "openbmi": _prepare_openbmi,
    "mipdb": _prepare_mipdb,
    "gao2026": _prepare_bdf,
    "yang2025": _prepare_bdf,
    "jeong2020": _prepare_bv,
    "liu2022": _prepare_liu,
    "guttmann_ssvep": _prepare_bdf,
    "guttmann_p300_4l": _prepare_bdf,
    "guttmann_p300_5l": _prepare_bdf,
    "ds005505": _prepare_hbn,
    "ds005506": _prepare_hbn,
    "ds005507": _prepare_hbn,
    "ds005508": _prepare_hbn,
    "ds005509": _prepare_hbn,
    "ds005511": _prepare_hbn,
    "ds005512": _prepare_hbn,
    "ds005514": _prepare_hbn,
    "ds005515": _prepare_hbn,
}
for _k in _READERS:
    DATASET_REFERENCE.setdefault(_k, "unknown")
    W3.DATASET_REFERENCE.setdefault(_k, DATASET_REFERENCE[_k])


def prepare_source(ds: str, rel: str, info: dict, paths: dict[str, Path],
                   work_dir: str | Path, assets: dict, *,
                   chunk_seconds: float = 600.0):
    fn = _READERS.get(ds)
    if fn is None:
        raise ValueError(f"unsupported wave4 dataset: {ds!r}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    return fn(ds, rel, info, paths, work_dir, assets or {}, float(chunk_seconds))
