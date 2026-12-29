#!/usr/bin/env python3
"""HBN (Healthy Brain Network) streaming ingest with per-batch upload/verify/delete.

Per-file path:
  download .set (+ .fdt sidecar if listed) from OpenNeuro S3
  -> GSN-HydroCel montage + bad-channel interpolation + CAR + spline 61ch
  -> FIF -> iter_mne_records(reference_type='average', session=file stem)
  -> ingest_records -> ShardWriter (256MB shards, generation=0, monotonic indices)
  -> delete raw/FIF immediately
Batch barrier:
  finalize in isolated stream_staging/<ds>/batch_NNNN
  -> upload shards+manifests -> remote path/size/SHA-256 verify
  -> copy manifests to corpus/<ds>, delete local .bin, commit state + canonical metadata
Final barrier:
  upload global metadata (shard_index/recordings/splits/build_meta/ingest_report)
  -> exact remote SHA-256 verify -> optional ModelScope upload-state registration.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

import mne
import numpy as np
import warnings
import logging

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from neobert.eeg.sources import iter_mne_records
from neobert.eeg.ingest import ingest_records, _is_infra_error
from neobert.eeg.shards import IdAllocator, ShardWriter
from neobert.eeg.benchmark import expand_heldout
from stream_ingest import PROTOCOL, CONSTRAINTS, SUBJECT_REGEX
import stream_publish as SP

BUCKET = "openneuro.org"
RESERVE_BYTES = 8 * 1024**3
MAX_SHARD_BYTES = 256 * 1024**2
TARGET_CHS = ['Fp1', 'Fpz', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8',
              'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
              'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8',
              'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
              'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8',
              'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
              'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']

_GSN = {}
_TM = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_gsn(n_ch: int):
    name = "GSN-HydroCel-129" if n_ch == 129 else "GSN-HydroCel-128"
    if name not in _GSN:
        _GSN[name] = mne.channels.make_standard_montage(name)
    return _GSN[name]


def get_target_montage():
    global _TM
    if _TM is None:
        std = mne.channels.make_standard_montage("standard_1020")
        p = std.get_positions()
        _TM = mne.channels.make_dig_montage(
            ch_pos={c: p["ch_pos"][c] for c in TARGET_CHS},
            nasion=p["nasion"], lpa=p["lpa"], rpa=p["rpa"],
            coord_frame=p["coord_frame"],
        )
    return _TM


def s3_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED,
                                            retries={"max_attempts": 5}))


def list_bundles(client, ds: str):
    objects: dict[str, dict] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{ds}/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(ds) + 1:]
            parts = rel.lower().split("/")
            if any(t in parts for t in ("derivatives", "sourcedata")):
                continue
            objects[rel] = {
                "size": int(obj.get("Size") or 0),
                "etag": str(obj.get("ETag") or "").strip('"'),
            }
    lower = {rel.lower(): rel for rel in objects}
    bundles: dict[str, dict] = {}
    for rel, info in objects.items():
        low = rel.lower()
        if not low.endswith(".set"):
            continue
        fdt_rel = lower.get(low[:-4] + ".fdt")
        fdt_info = objects.get(fdt_rel) if fdt_rel else None
        bundles[rel] = {
            "size": int(info["size"]),
            "etag": info.get("etag", ""),
            "fdt_rel": fdt_rel,
            "fdt_size": int(fdt_info["size"]) if fdt_info else 0,
            "fdt_etag": fdt_info.get("etag", "") if fdt_info else "",
        }
    order = sorted(
        bundles,
        key=lambda r: (int(bundles[r]["size"]) + int(bundles[r].get("fdt_size") or 0), r),
    )
    return bundles, order


def download_key(client, ds: str, rel: str, dest: Path, expected_size: int,
                 retries: int = 4) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size == expected_size:
            return
        dest.unlink()
    tmp = dest.with_name(dest.name + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            if tmp.exists():
                tmp.unlink()
            resp = client.get_object(Bucket=BUCKET, Key=f"{ds}/{rel}")
            body = resp["Body"]
            try:
                with tmp.open("wb") as fh:
                    shutil.copyfileobj(body, fh, 1024 * 1024)
            finally:
                body.close()
            size = tmp.stat().st_size
            if size != int(expected_size):
                raise IOError(f"size mismatch {rel}: got {size}, expected {expected_size}")
            os.replace(tmp, dest)
            return
        except Exception as exc:
            last_err = exc
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            if attempt < retries:
                time.sleep(min(10, 2 * attempt))
    raise RuntimeError(f"download failed {ds}/{rel} after {retries} tries: "
                       f"{type(last_err).__name__}: {last_err}")


def _channel_stds_uv(raw) -> np.ndarray:
    """Per-channel std in uV without materializing a full float64 data copy."""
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
    import mne

    origin = _check_origin("auto", raw.info)
    picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude=())
    pos = raw._get_channel_positions(picks)
    bads_pos_mask = np.array([p in bad_indices for p in picks], dtype=bool)
    goods_pos_mask = ~bads_pos_mask
    mapping = _make_interpolation_matrix(
        pos[goods_pos_mask] - origin, pos[bads_pos_mask] - origin
    )
    good_picks = picks[goods_pos_mask]
    bad_picks = picks[bads_pos_mask]
    n_times = raw.n_times
    for start in range(0, n_times, chunk_samples):
        stop = min(n_times, start + chunk_samples)
        chunk = raw._data[good_picks, start:stop]
        raw._data[bad_picks, start:stop] = mapping @ chunk


def _interpolate_to_target_chunked(raw, target_montage, chunk_samples: int = 200_000):
    from mne.bem import _check_origin
    from mne.channels.interpolation import _make_interpolation_matrix
    from mne.io import RawArray
    import mne

    ch_pos = target_montage.get_positions().get("ch_pos", {})
    target_ch_names = list(ch_pos)
    info_to = mne.create_info(target_ch_names, sfreq=raw.info["sfreq"], ch_types="eeg")
    info_to.set_montage(target_montage, verbose="ERROR")
    picks_good = mne.pick_types(raw.info, eeg=True, exclude="bads")
    origin = _check_origin("auto", raw.info)
    pos_from = raw.info._get_channel_positions(picks_good) - origin
    pos_to = info_to._get_channel_positions() - origin
    mapping = _make_interpolation_matrix(pos_from, pos_to, alpha=0.0)
    n_times = raw.n_times
    out = np.empty((len(target_ch_names), n_times), dtype=np.float64)
    for start in range(0, n_times, chunk_samples):
        stop = min(n_times, start + chunk_samples)
        chunk = raw._data[picks_good, start:stop]
        out[:, start:stop] = mapping @ chunk
    return RawArray(out, info_to, first_samp=raw.first_samp, copy=None,
                    verbose="ERROR")


def prep_to_fif(set_path: Path, fif_path: Path, *, flat_info_out: dict | None = None) -> int:
    """EGI .set -> 61ch 10-10 FIF via HydroCel montage + CAR + spline interpolation."""
    import mne

    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    raw.set_montage(get_gsn(len(raw.ch_names)), match_case=False,
                    on_missing="warn", verbose="ERROR")
    all_eeg = (
        len(mne.pick_types(raw.info, meg=False, eeg=True, exclude=())) == len(raw.ch_names)
    )
    if all_eeg:
        stds = _channel_stds_uv(raw)
        med = float(np.median(stds))
        mad = float(np.median(np.abs(stds - med)))
        thresh = med + 6 * mad
        bad_idx = np.where((stds > thresh) | (stds < 5.0))[0]
        goods_idx = np.where((stds <= thresh) & (stds >= 5.0))[0]
        bads = [raw.ch_names[j] for j in bad_idx]
        raw.info["bads"] = bads
        if len(bad_idx):
            if not len(goods_idx):
                if flat_info_out is not None:
                    sfreq = float(raw.info["sfreq"])
                    n_times = int(raw.n_times)
                    flat_info_out.update({
                        "all_eeg_flat": True,
                        "n_channels": len(raw.ch_names),
                        "n_times": n_times,
                        "sfreq": sfreq,
                        "duration_seconds": float(n_times / sfreq) if sfreq > 0 else 0.0,
                        "n_bads": int(len(bad_idx)),
                        "median_channel_std_uv": float(med),
                        "min_channel_std_uv": float(stds.min()),
                        "max_channel_std_uv": float(stds.max()),
                    })
                    try:
                        raw.close()
                    except Exception:
                        pass
                    return 0
                raise ValueError("all EEG channels flagged bad")
            _interpolate_bads_inplace(raw, set(int(j) for j in bad_idx))
        raw.info["bads"] = []
        if raw.n_times:
            mean = raw._data.mean(axis=0)
            raw._data -= mean
        raw61 = _interpolate_to_target_chunked(raw, get_target_montage())
        n_bads = len(bads)
        del stds, bad_idx, goods_idx
    else:
        d = raw.get_data(units="uV")
        stds = d.std(axis=1)
        del d
        med = float(np.median(stds))
        mad = float(np.median(np.abs(stds - med)))
        thresh = med + 6 * mad
        bads = [raw.ch_names[j] for j in range(len(stds))
                if stds[j] > thresh or stds[j] < 5.0]
        raw.info["bads"] = bads
        if bads:
            raw.interpolate_bads(reset_bads=True, verbose="ERROR")
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        raw61 = raw.interpolate_to(get_target_montage(), origin="auto", method="spline")
        n_bads = len(bads)
        del stds
    fif_path.parent.mkdir(parents=True, exist_ok=True)
    raw61.save(str(fif_path), overwrite=True, verbose="ERROR")
    try:
        raw61.close()
        raw.close()
    except Exception:
        pass
    del raw61, raw
    return n_bads


def _load_source_list(path: Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "sources" in payload and "order" in payload:
        return payload["sources"], payload["order"]
    if isinstance(payload, dict):
        order = sorted(payload, key=lambda r: (int(payload[r]["size"]) + int(payload[r].get("fdt_size") or 0), r))
        return payload, order
    raise ValueError("source-list JSON must be mapping or {sources, order}")


def _select_batch(state: SP.StreamState, remaining_max: int, target_bytes: int,
                  max_files: int) -> list[str]:
    keys: list[str] = []
    total = 0
    for rel in state.unaccounted_order():
        if remaining_max is not None and len(keys) >= remaining_max:
            break
        if len(keys) >= max_files:
            break
        info = state.data["sources"][rel]
        bsize = int(info.get("size") or 0) + int(info.get("fdt_size") or 0)
        if keys and total + bsize > target_bytes:
            break
        keys.append(rel)
        total += bsize
    return keys


def _state_config() -> dict:
    return {
        "target_sfreq": float(PROTOCOL.target_sfreq),
        "window_seconds": float(PROTOCOL.window_seconds),
        "window_samples": int(PROTOCOL.window_samples),
        "max_abs_uv": float(PROTOCOL.max_abs_uv),
        "max_shard_bytes": int(MAX_SHARD_BYTES),
        "chunk_seconds": 600.0,
        "heldout_datasets": sorted(expand_heldout(B.HELDOUT)),
        "heldout_subject_ids": [],
        "governance_fingerprint": None,
    }


def process_batch(*, ds: str, state: SP.StreamState, file_keys: list[str],
                  batch_id: int, staging_root: Path, corpus_root: Path,
                  client, remote: SP.RemoteStore) -> None:
    batch_dir = staging_root / f"batch_{batch_id:04d}"
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    state.begin_batch(batch_id, file_keys)
    alloc = IdAllocator(int(state.data["next_recording_id"]),
                        int(state.data["next_window_uid"]))
    alloc.identities = copy.deepcopy(state.data["identities"])
    start_indices = {}
    for key, idx in state.data.get("next_shard_indices", {}).items():
        split_s, bucket_s = str(key).split(":")
        start_indices[(int(split_s), int(bucket_s))] = int(idx)
    spec = {
        "name": ds, "dataset_id": ds, "kind": "mne",
        "subject_regex": SUBJECT_REGEX, "split": "by_subject",
        "reference_type": "average", "units": "uV", "coords": "montage",
        "chunk_seconds": 600.0, "exclude_channels": [],
    }
    corpus = {
        "val_fraction": 0.05, "val_subjects": [], "continue_on_error": True,
        "root_dir": str(corpus_root),
    }
    completed: dict[str, dict] = {}
    failed_files: dict[str, dict] = {}
    report_sources: list[dict] = []
    report_errors: list[dict] = []
    stats = {"bytes_fetched": 0, "total_bads": 0, "files_processed": 0}

    finalized_failed = False
    try:
        with ShardWriter(
            root_dir=batch_dir, config=PROTOCOL, max_shard_bytes=MAX_SHARD_BYTES,
            manifest_format="parquet",
            heldout_datasets=expand_heldout(B.HELDOUT),
            heldout_subject_ids=frozenset(), skip_heldout=True,
            generation=0, shard_index_start=start_indices,
            id_allocator=alloc,
        ) as writer:
            for idx, rel in enumerate(file_keys):
                info = state.data["sources"][rel]
                size = int(info.get("size") or 0)
                fdt_rel = info.get("fdt_rel")
                fdt_size = int(info.get("fdt_size") or 0)
                needed = size + fdt_size
                if SP.free_bytes() < RESERVE_BYTES + needed:
                    raise RuntimeError(
                        f"disk guard before {rel}: free {SP.free_bytes()/1e9:.1f}GB "
                        f"needed {needed/1e9:.1f}GB reserve {RESERVE_BYTES/1e9:.1f}GB"
                    )
                work = batch_dir / "work" / f"f{idx:04d}"
                set_p = work / "input" / rel
                fdt_p = work / "input" / str(fdt_rel) if fdt_rel else None
                fif_p = work / "fif" / (hashlib.sha1(rel.encode("utf-8")).hexdigest() + ".fif")
                try:
                    download_key(client, ds, rel, set_p, size)
                    if fdt_rel and fdt_p is not None:
                        download_key(client, ds, str(fdt_rel), fdt_p, fdt_size)
                    stats["bytes_fetched"] += needed
                    if SP.free_bytes() < RESERVE_BYTES:
                        raise RuntimeError(
                            f"disk guard after download {rel}: free {SP.free_bytes()/1e9:.1f}GB"
                        )
                    try:
                        n_bads = prep_to_fif(set_p, fif_p)
                    except Exception as exc:
                        if _is_infra_error(exc):
                            raise
                        msg = f"prep_failed: {type(exc).__name__}: {exc}"[:500]
                        log(f"PREP FAIL {rel}: {msg}")
                        failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                        report_errors.append({"source": rel, "error": msg})
                        continue
                    # raw no longer needed once FIF exists
                    if set_p.exists():
                        set_p.unlink()
                    if fdt_p is not None and fdt_p.exists():
                        fdt_p.unlink()
                    stats["total_bads"] += int(n_bads)
                    match = re.search(SUBJECT_REGEX, rel)
                    if match is None:
                        msg = f"subject_regex did not match {rel}"
                        failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                        report_errors.append({"source": rel, "error": msg})
                        continue
                    subject_id = match.group("subject")
                    file_session = Path(rel).with_suffix("").as_posix().replace("/", "-")
                    rec_before, uid_before = alloc.snapshot()
                    file_report = {"sources": [], "errors": []}
                    records = iter_mne_records(
                        [str(fif_p)], dataset_id=ds, subject_id=subject_id,
                        session_id=file_session,
                        reference_type="average", units="uV", coords=True,
                        chunk_seconds=600.0,
                    )
                    ingest_records(
                        records, writer, source_name=ds, spec=spec, corpus=corpus,
                        constraints=CONSTRAINTS, report=file_report,
                    )
                    rec_after, uid_after = alloc.snapshot()
                    for src in file_report.get("sources", []):
                        src["source_file"] = rel
                        report_sources.append(src)
                    report_errors.extend(file_report.get("errors", []))
                    completed[rel] = {
                        "size": size, "fdt_size": fdt_size,
                        "records": int(rec_after - rec_before),
                        "windows": int(uid_after - uid_before),
                        "n_bads": int(n_bads),
                        "at": SP.now_iso(),
                    }
                    stats["files_processed"] += 1
                finally:
                    shutil.rmtree(work, ignore_errors=True)
            writer.finalize()
            shard_rows = writer.shard_index_rows
            recording_rows = writer.recordings_rows
            next_indices = {f"{s}:{b}": int(i) for (s, b), i in writer.next_shard_indices.items()}
        next_rec, next_win = alloc.snapshot()
        finalized = {
            "shard_rows": shard_rows,
            "recording_rows": recording_rows,
            "completed": completed,
            "failed_files": failed_files,
            "report_sources": report_sources,
            "report_errors": report_errors,
            "stats": stats,
            "next_recording_id": int(next_rec),
            "next_window_uid": int(next_win),
            "next_shard_indices": next_indices,
            "identities": copy.deepcopy(alloc.identities),
        }
        state.set_finalized(finalized)
        finalized_failed = False
    except BaseException:
        finalized_failed = True
        raise
    finally:
        if finalized_failed:
            shutil.rmtree(batch_dir, ignore_errors=True)
            pending = state.data.get("pending_batch")
            if pending and pending.get("phase") == "processing":
                state.data["pending_batch"] = None
                state.save()
    # Only returns here after finalized state is durably persisted. Upload/verify
    # failures below leave the pending batch intact for resume.
    SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)


def _dir_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file()) if Path(root).exists() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--max-files", type=int, default=0,
                    help="process at most N new source files in this invocation (0 = all)")
    ap.add_argument("--batch-files", type=int, default=32)
    ap.add_argument("--batch-target-bytes", type=int, default=1536 * 1024**2)
    ap.add_argument("--corpus-root", default=None)
    ap.add_argument("--staging-root", default=None)
    ap.add_argument("--state-path", default=None)
    ap.add_argument("--upload-backend", choices=("modelscope", "local"), default="modelscope")
    ap.add_argument("--local-remote", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source-list", default=None,
                    help="optional JSON {sources,order} (canary/fixture; default S3 census)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--register-done", dest="register_done", action="store_true", default=None)
    ap.add_argument("--no-register-done", dest="register_done", action="store_false")
    args = ap.parse_args()

    ds = args.ds
    t0 = time.time()
    prod_corpus = (B.CORPUS / ds).resolve()
    prod_staging = (B.WORK / "stream_staging" / ds).resolve()
    prod_state = (SP.STATE_DIR / f"{ds}.json").resolve()
    corpus_root = Path(args.corpus_root).resolve() if args.corpus_root else prod_corpus
    staging_root = Path(args.staging_root).resolve() if args.staging_root else prod_staging
    state_path = Path(args.state_path).resolve() if args.state_path else prod_state
    local_remote = Path(args.local_remote).resolve() if args.local_remote else None
    if not state_path.exists() and corpus_root.exists():
        existing = [p for p in corpus_root.rglob("*") if p.is_file() and not p.name.startswith(".")]
        if existing:
            raise RuntimeError(
                f"refusing to start: corpus root {corpus_root} already exists without state; "
                "never delete/overwrite an existing corpus"
            )
    if args.upload_backend == "modelscope" and args.local_remote:
        raise ValueError("--local-remote only valid with --upload-backend local")

    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    global_lock = None
    with SP.FileLock(lock_path):
        if args.upload_backend == "modelscope":
            SP.check_no_other_uploader(log)
            global_lock = SP.FileLock(SP.LOGS / "stream_upload.lock")
            global_lock.__enter__()
        try:
            client = s3_client()
            if args.source_list:
                sources, order = _load_source_list(Path(args.source_list))
                log(f"{ds}: using source-list {args.source_list}: {len(order)} bundles")
            else:
                sources, order = list_bundles(client, ds)
                log(f"{ds}: S3 census {len(order)} .set bundles, "
                    f"{sum(v['size']+v.get('fdt_size',0) for v in sources.values())/1e9:.2f}GB")
            state = SP.StreamState.load_or_create(
                state_path, ds, sources=sources, source_order=order,
                config=_state_config(),
            )
            if args.retry_failed:
                n = state.retry_failed()
                if n:
                    log(f"{ds}: retrying {n} failed source file(s)")
            remote = SP.RemoteStore(
                backend=args.upload_backend, local_root=local_remote,
                workers=args.workers, log_fn=log,
            )
            SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
            if state.data.get("shard_rows") or state.data.get("recording_rows"):
                state.write_canonical(corpus_root)

            processed_now = 0
            while state.unaccounted_order():
                remaining = None
                if args.max_files and args.max_files > 0:
                    remaining = args.max_files - processed_now
                    if remaining <= 0:
                        break
                keys = _select_batch(state, remaining, args.batch_target_bytes, args.batch_files)
                if not keys:
                    break
                batch_id = int(state.data.get("batch_count", 0)) + 1
                log(f"{ds}: batch {batch_id}: {len(keys)} source files, "
                    f"{sum(int(state.data['sources'][r]['size'])+int(state.data['sources'][r].get('fdt_size') or 0) for r in keys)/1e6:.1f} MB raw")
                process_batch(
                    ds=ds, state=state, file_keys=keys, batch_id=batch_id,
                    staging_root=staging_root, corpus_root=corpus_root,
                    client=client, remote=remote,
                )
                processed_now += len(keys)
                log(f"{ds}: progress accounted={len(state.data['completed'])+len(state.data['failed_files'])}/"
                    f"{len(state.data['source_order'])} completed={len(state.data['completed'])} "
                    f"failed={len(state.data['failed_files'])} free={SP.free_bytes()/1e9:.1f}GB")

            if not state.all_accounted():
                log(f"{ds}: PAUSED with {len(state.unaccounted_order())} source files remaining "
                    f"(processed_now={processed_now})")
                return 0

            is_prod = (state_path == prod_state and corpus_root == prod_corpus
                       and staging_root == prod_staging)
            register = args.register_done
            if register is None:
                register = bool(is_prod and args.upload_backend == "modelscope")
            result = SP.finalize_stream(
                state, remote, corpus_root, staging_root, log,
                register_upload_done=bool(register),
            )
            counts = result.get("counts", {})
            remote_bytes = int((result.get("verified") or {}).get("checked_bytes", 0))
            log(f"{ds}: FINAL {result.get('status')} ok={result.get('ok')} "
                f"rec={counts.get('recordings', 0)} win={counts.get('windows', 0)} "
                f"shards={counts.get('shards', 0)} errors={result.get('n_errors', 0)} "
                f"failed_files={len(result.get('failed_files', {}))} "
                f"remote_corpus={remote_bytes/1e9:.2f}GB "
                f"local_meta={_dir_bytes(corpus_root)/1e6:.2f}MB "
                f"raw_fetched={state.data['stats'].get('bytes_fetched', 0)/1e9:.1f}GB")
            if is_prod:
                entry = {
                    "ds": ds, "status": "ok" if result.get("ok") else "fail_stream",
                    "streaming": True,
                    "recordings": result.get("recordings", 0),
                    "windows": result.get("windows", 0),
                    "shards": result.get("shards", 0),
                    "by_split": result.get("by_split", {}),
                    "by_bucket": result.get("by_bucket", {}),
                    "n_errors": result.get("n_errors", 0),
                    "verified_windows": counts.get("windows", 0),
                    "raw_gb": state.data["stats"].get("bytes_fetched", 0) / 1e9,
                    "corpus_gb": remote_bytes / 1e9,
                    "bundles": len(state.data["completed"]),
                    "minutes": (time.time() - t0) / 60,
                    "preprocess": "EGI 129ch -> GSN-HydroCel-129 montage -> bad-ch interpolate "
                                  "-> CAR -> spherical-spline to 61ch 10-10",
                    "reference_type": "average",
                    "mirror_deleted": True,
                    "sample_errors": [str(e.get("error", ""))[:200]
                                      for e in state.data.get("report_errors", [])[:5]],
                }
                B.record_result(entry)
            return 0 if result.get("ok") else 1
        finally:
            if global_lock is not None:
                global_lock.__exit__(None, None, None)


if __name__ == "__main__":
    sys.exit(main())
