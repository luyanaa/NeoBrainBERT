#!/usr/bin/env python3
"""Kaneshiro 2015 / OCED streaming ingest with per-batch upload/verify/delete.

Per-file path:
  read mirrors/kaneshiro2015/<rel>.mat (xContinuous only, xEpoched skipped)
  -> GSN-HydroCel-129 + bad-channel interpolation + CAR + spline 61ch 10-10
  -> chunked SourceRecord (600s, average reference) -> ingest_records
  -> ShardWriter (256MB shards, generation=0, monotonic indices)
  -> release raw memory before next file
Batch barrier:
  finalize in isolated stream_staging/kaneshiro2015/batch_NNNN
  -> upload shards+manifests -> remote path/size/SHA-256 verify
  -> copy manifests to corpus/kaneshiro2015, delete local .bin, commit state
  -> optionally delete verified local .mat raws (--delete-raw)
Final barrier:
  upload global metadata (shard_index/recordings/splits/build_meta/ingest_report)
  -> exact remote SHA-256 verify -> optional ModelScope upload-state registration.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import re
import shutil
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

from neobert.eeg.ingest import ingest_records, _is_infra_error
from neobert.eeg.shards import IdAllocator, ShardWriter
from neobert.eeg.benchmark import expand_heldout
from stream_ingest import PROTOCOL, CONSTRAINTS
import stream_publish as SP
import kaneshiro_mat as KMAT

RESERVE_BYTES = 8 * 1024**3
MAX_SHARD_BYTES = 256 * 1024**2
CHUNK_SECONDS = 600.0
DEFAULT_MANIFEST = SP.LOGS / "kaneshiro_sdr_manifest.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _natural_key(rel: str):
    name = Path(rel).name
    match = re.match(r"^S(\d+)(x)?_([ab])(\d+)\.mat$", name)
    if match:
        return (
            0, int(match.group(1)), 1 if match.group(2) else 0,
            match.group(3), int(match.group(4)), name,
        )
    return (1, name)


def _load_cocina_sources(manifest_path: Path) -> tuple[dict[str, dict], list[str]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    sources: dict[str, dict] = {}
    for file_set in payload.get("structural", {}).get("contains", []):
        for entry in file_set.get("structural", {}).get("contains", []):
            name = str(entry.get("filename") or "")
            if not name.lower().endswith(".mat"):
                continue
            digests = {
                str(d.get("type")): str(d.get("digest"))
                for d in entry.get("hasMessageDigests", [])
            }
            sources[name] = {
                "size": int(entry["size"]),
                "fdt_rel": "",
                "fdt_size": 0,
                "md5": digests.get("md5", ""),
            }
    order = sorted(sources, key=_natural_key)
    return sources, order


def _load_source_list(path: Path) -> tuple[dict[str, dict], list[str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "sources" in payload and "order" in payload:
        sources = payload["sources"]
        order = payload["order"]
    elif isinstance(payload, dict) and "sources" in payload and "order" not in payload:
        sources = payload["sources"]
        order = sorted(sources, key=_natural_key)
    elif isinstance(payload, dict):
        sources = payload
        order = sorted(sources, key=_natural_key)
    else:
        raise ValueError("source-list JSON must be mapping or {sources, order}")
    normalized: dict[str, dict] = {}
    for rel in order:
        info = sources[rel]
        if not isinstance(info, dict) or "size" not in info:
            raise ValueError(f"source entry missing size: {rel!r}")
        normalized[rel] = dict(info)
    return normalized, list(order)


def list_local_sources(mirror_root: Path, manifest_path: Path | None
                       ) -> tuple[dict[str, dict], list[str]]:
    if manifest_path is not None and Path(manifest_path).is_file():
        return _load_cocina_sources(manifest_path)
    root = Path(mirror_root)
    sources: dict[str, dict] = {}
    for path in sorted(root.glob("*.mat")):
        sources[path.name] = {
            "size": int(path.stat().st_size),
            "fdt_rel": "",
            "fdt_size": 0,
        }
    if not sources:
        raise RuntimeError(f"no .mat files found under {root}")
    order = sorted(sources, key=_natural_key)
    return sources, order


def _safe_raw_path(mirror_root: Path, rel: str) -> Path:
    root = Path(mirror_root).resolve()
    path = (root / rel).resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"raw path escapes mirror root: {rel}")
    return path


def _validate_raw_files(state: SP.StreamState, mirror_root: Path) -> None:
    missing: list[str] = []
    wrong: list[str] = []
    for rel in state.unaccounted_order():
        expected = int(state.data["sources"][rel].get("size") or 0)
        path = _safe_raw_path(mirror_root, rel)
        if not path.is_file():
            missing.append(rel)
        elif path.stat().st_size != expected:
            wrong.append(f"{rel}: {path.stat().st_size} != {expected}")
    if missing or wrong:
        raise RuntimeError(
            f"local source validation failed: missing={missing[:5]} "
            f"size_mismatch={wrong[:5]}"
        )


def _delete_committed_raw(state: SP.StreamState, mirror_root: Path,
                          keys, log_fn) -> None:
    completed = state.data.get("completed", {})
    deleted = 0
    freed = 0
    for rel in keys:
        if rel not in completed:
            continue
        path = _safe_raw_path(mirror_root, rel)
        if not path.exists():
            continue
        expected = int(state.data["sources"][rel].get("size") or 0)
        actual = path.stat().st_size
        if actual != expected:
            log_fn(f"WARN refusing to delete {rel}: size {actual} != {expected}")
            continue
        path.unlink()
        deleted += 1
        freed += expected
    if deleted:
        log_fn(f"deleted {deleted} verified raw .mat file(s), freed {freed/1e9:.2f}GB")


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
        bsize = int(info.get("size") or 0)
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
        "chunk_seconds": float(CHUNK_SECONDS),
        "heldout_datasets": sorted(expand_heldout(B.HELDOUT)),
        "heldout_subject_ids": [],
        "governance_fingerprint": None,
    }


def process_batch(*, ds: str, state: SP.StreamState, file_keys: list[str],
                  batch_id: int, staging_root: Path, corpus_root: Path,
                  mirror_root: Path, remote: SP.RemoteStore,
                  delete_raw: bool) -> None:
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
        "name": ds, "dataset_id": ds, "kind": "mat_continuous",
        "subject_regex": r"(?P<subject>S\d+)", "split": "by_subject",
        "reference_type": "average", "units": "uV", "coords": "montage",
        "chunk_seconds": float(CHUNK_SECONDS), "exclude_channels": [],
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
            for rel in file_keys:
                info = state.data["sources"][rel]
                size = int(info.get("size") or 0)
                mat_path = _safe_raw_path(mirror_root, rel)
                if not mat_path.is_file():
                    raise RuntimeError(f"missing local raw file: {mat_path}")
                actual = mat_path.stat().st_size
                if actual != size:
                    raise RuntimeError(
                        f"raw size mismatch for {rel}: {actual} != {size}"
                    )
                if SP.free_bytes() < RESERVE_BYTES + 256 * 1024**2:
                    raise RuntimeError(
                        f"disk guard before {rel}: free "
                        f"{SP.free_bytes()/1e9:.1f}GB reserve "
                        f"{RESERVE_BYTES/1e9:.1f}GB"
                    )
                try:
                    subject_id, file_session = KMAT.parse_kaneshiro_name(rel)
                except ValueError as exc:
                    msg = f"name_failed: {type(exc).__name__}: {exc}"[:500]
                    log(f"PREP FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "error": msg})
                    continue
                canonical = f"{ds.lower()}:{subject_id}"
                stats["bytes_fetched"] += size
                try:
                    raw61, meta = KMAT.prepare_mat_61ch(mat_path)
                except Exception as exc:
                    if _is_infra_error(exc):
                        raise
                    msg = f"prep_failed: {type(exc).__name__}: {exc}"[:500]
                    log(f"PREP FAIL {rel}: {msg}")
                    failed_files[rel] = {"error": msg, "at": SP.now_iso()}
                    report_errors.append({"source": rel, "error": msg})
                    continue
                stats["total_bads"] += int(meta["n_bads"])
                try:
                    rec_before, uid_before = alloc.snapshot()
                    file_report = {"sources": [], "errors": []}
                    records = KMAT.iter_prepared_records(
                        raw61, path=mat_path, dataset_id=ds,
                        subject_id=subject_id, session_id=file_session,
                        canonical_subject_id=canonical,
                        reference_type="average",
                        chunk_seconds=CHUNK_SECONDS,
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
                        "size": size,
                        "records": int(rec_after - rec_before),
                        "windows": int(uid_after - uid_before),
                        "n_bads": int(meta["n_bads"]),
                        "bad_channels": meta.get("bad_channels", []),
                        "duration_seconds": float(meta.get("duration_seconds", 0.0)),
                        "median_channel_std_uv": float(
                            meta.get("median_channel_std_uv", 0.0)
                        ),
                        "channel_std_mad_uv": float(
                            meta.get("channel_std_mad_uv", 0.0)
                        ),
                        "bad_threshold_uv": float(
                            meta.get("bad_threshold_uv", 0.0)
                        ),
                        "at": SP.now_iso(),
                    }
                    stats["files_processed"] += 1
                    log(
                        f"{rel}: rec={rec_after-rec_before} "
                        f"win={uid_after-uid_before} n_bads={meta['n_bads']} "
                        f"dur={meta.get('duration_seconds', 0.0):.1f}s"
                    )
                finally:
                    try:
                        raw61.close()
                    except Exception:
                        pass
                    del raw61
            writer.finalize()
            shard_rows = writer.shard_index_rows
            recording_rows = writer.recordings_rows
            next_indices = {
                f"{s}:{b}": int(i)
                for (s, b), i in writer.next_shard_indices.items()
            }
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
    SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
    if delete_raw:
        _delete_committed_raw(state, mirror_root, file_keys, log)


def _dir_bytes(root: Path) -> int:
    return (sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file())
            if Path(root).exists() else 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--max-files", type=int, default=0,
                    help="process at most N new source files in this invocation (0 = all)")
    ap.add_argument("--batch-files", type=int, default=32)
    ap.add_argument("--batch-target-bytes", type=int, default=4096 * 1024**2)
    ap.add_argument("--corpus-root", default=None)
    ap.add_argument("--staging-root", default=None)
    ap.add_argument("--state-path", default=None)
    ap.add_argument("--mirror-root", default=str(B.MIRRORS / "kaneshiro2015"))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST),
                    help="PURL Cocina JSON used as stable 72-file source census")
    ap.add_argument("--upload-backend", choices=("modelscope", "local"), default="modelscope")
    ap.add_argument("--local-remote", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source-list", default=None,
                    help="optional JSON {sources,order} (canary/fixture; default mirror census)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--delete-raw", action="store_true",
                    help="delete each local .mat after its batch is remote-verified and committed")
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
    mirror_root = Path(args.mirror_root).resolve()
    local_remote = Path(args.local_remote).resolve() if args.local_remote else None
    if not state_path.exists() and corpus_root.exists():
        existing = [p for p in corpus_root.rglob("*")
                    if p.is_file() and not p.name.startswith(".")]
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
            if args.source_list:
                sources, order = _load_source_list(Path(args.source_list))
                log(f"{ds}: using source-list {args.source_list}: {len(order)} files")
            else:
                manifest = Path(args.manifest).resolve() if args.manifest else None
                sources, order = list_local_sources(mirror_root, manifest)
                log(f"{ds}: local mirror census {len(order)} .mat files, "
                    f"{sum(int(v['size']) for v in sources.values())/1e9:.2f}GB")
            state = SP.StreamState.load_or_create(
                state_path, ds, sources=sources, source_order=order,
                config=_state_config(),
            )
            if args.retry_failed:
                n = state.retry_failed()
                if n:
                    log(f"{ds}: retrying {n} failed source file(s)")
            _validate_raw_files(state, mirror_root)
            remote = SP.RemoteStore(
                backend=args.upload_backend, local_root=local_remote,
                workers=args.workers, log_fn=log,
            )
            SP.resolve_pending_batch(state, remote, corpus_root, staging_root, log)
            if args.delete_raw:
                _delete_committed_raw(
                    state, mirror_root,
                    list(state.data.get("completed", {}).keys()), log,
                )
            if state.data.get("shard_rows") or state.data.get("recording_rows"):
                state.write_canonical(corpus_root)

            processed_now = 0
            while state.unaccounted_order():
                remaining = None
                if args.max_files and args.max_files > 0:
                    remaining = args.max_files - processed_now
                    if remaining <= 0:
                        break
                keys = _select_batch(
                    state, remaining, args.batch_target_bytes, args.batch_files
                )
                if not keys:
                    break
                batch_id = int(state.data.get("batch_count", 0)) + 1
                log(f"{ds}: batch {batch_id}: {len(keys)} source files, "
                    f"{sum(int(state.data['sources'][r]['size']) for r in keys)/1e6:.1f} MB raw")
                process_batch(
                    ds=ds, state=state, file_keys=keys, batch_id=batch_id,
                    staging_root=staging_root, corpus_root=corpus_root,
                    mirror_root=mirror_root, remote=remote,
                    delete_raw=args.delete_raw,
                )
                processed_now += len(keys)
                log(f"{ds}: progress accounted="
                    f"{len(state.data['completed'])+len(state.data['failed_files'])}/"
                    f"{len(state.data['source_order'])} "
                    f"completed={len(state.data['completed'])} "
                    f"failed={len(state.data['failed_files'])} "
                    f"free={SP.free_bytes()/1e9:.1f}GB")

            if not state.all_accounted():
                log(f"{ds}: PAUSED with {len(state.unaccounted_order())} source files "
                    f"remaining (processed_now={processed_now})")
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
                f"raw_read={state.data['stats'].get('bytes_fetched', 0)/1e9:.1f}GB")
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
                    "preprocess": ".mat xContinuous 129ch -> GSN-HydroCel-129 "
                                  "-> bad-ch interpolate -> CAR -> spline 61ch 10-10",
                    "reference_type": "average",
                    "mirror_deleted": bool(args.delete_raw),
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
