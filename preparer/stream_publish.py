#!/usr/bin/env python3
"""Streaming per-file corpus publish layer (download -> ingest -> upload -> verify -> delete).

Batch checkpoint semantics:
- state JSON is the commit ledger; all writers use ``generation=0`` with
  monotonic per-(split,bucket) shard indices so batches compose into one
  regular offline Layer-2 corpus.
- a batch is finalized in an isolated staging root, uploaded, remotely
  verified by path/size/SHA-256, and only then are local ``.bin`` files
  deleted and the batch rows merged into canonical corpus metadata.
- a crash before the remote verification checkpoint discards and redoes the
  unfinished batch; a crash after it resumes commit without re-ingesting.
"""
from __future__ import annotations

import copy
import fcntl
import fnmatch
import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

WORK = Path("/home/debian/data/eeg_work")
CORPUS = WORK / "corpus"
STAGING = WORK / "stream_staging"
LOGS = WORK / "logs"
STATE_DIR = LOGS / "stream_state"
UPLOAD_STATE = LOGS / "ms_upload_state.json"
REPO = "luyanaa/Data"
PREFIX = "corpus"
MANIFEST_FORMAT = "parquet"
META_FILES = (
    "shard_index.parquet",
    "recordings.parquet",
    "splits.json",
    "build_meta.json",
    "ingest_report.json",
)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_bytes() -> int:
    return shutil.disk_usage(WORK).free


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def write_table(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows)) if rows else pa.table({})
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def read_table(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return [] if table.num_rows == 0 else table.to_pylist()


def get_token() -> str:
    tok = os.environ.get("MS_TOKEN", "").strip()
    if tok:
        return tok
    tf = WORK / ".ms_token"
    if tf.exists():
        tok = tf.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError("no ModelScope token: set MS_TOKEN or create .ms_token")


class FileLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a+")
        try:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._fh.close()
            self._fh = None
            raise RuntimeError(f"lock already held: {self.path}") from exc
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(f"{os.getpid()}\n")
        self._fh.flush()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def source_signature(sources: Mapping[str, Mapping[str, Any]], order: Sequence[str]) -> dict[str, Any]:
    lines = []
    total = 0
    for rel in order:
        info = sources[rel]
        size = int(info.get("size") or 0)
        fdt_rel = str(info.get("fdt_rel") or "")
        fdt_size = int(info.get("fdt_size") or 0)
        total += size + fdt_size
        lines.append(f"{rel}\t{size}\t{fdt_rel}\t{fdt_size}")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {"count": len(order), "total_bytes": total, "sha256": digest}


def expected_files_from_rows(shard_rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, str]]:
    expected: dict[str, tuple[int, str]] = {}
    for row in shard_rows:
        rel = str(row["shard_relpath"])
        expected[rel] = (int(row["size_bytes"]), str(row["payload_sha256"]).lower())
        mrel = str(row["manifest_relpath"])
        expected[mrel] = (int(row["manifest_size"]), str(row["manifest_sha256"]).lower())
    return expected


def accepted_partial_ok(data: Mapping[str, Any]) -> bool:
    acc = data.get("accepted_partial")
    if not isinstance(acc, Mapping) or acc.get("accepted") is not True:
        return False
    completed = data.get("completed") or {}
    failed = data.get("failed_files") or {}
    order = data.get("source_order") or []
    errors = data.get("report_errors") or []
    excluded = acc.get("excluded_sources")
    if not isinstance(excluded, list) or not excluded:
        return False
    excluded_set = {str(x) for x in excluded}
    if len(excluded_set) != len(excluded):
        return False
    if not completed or set(failed) != excluded_set:
        return False
    if set(completed) & excluded_set:
        return False
    if len(completed) + len(failed) != len(order):
        return False
    if set(completed) | set(failed) != set(order):
        return False
    err_sources: set[str] = set()
    for err in errors:
        if not isinstance(err, Mapping):
            return False
        src = err.get("source") or err.get("source_file") or err.get("rel")
        if not src:
            return False
        err_sources.add(str(src))
    if err_sources != excluded_set:
        return False
    if int(acc.get("source_total") or -1) != len(order):
        return False
    if int(acc.get("sources_completed") or -1) != len(completed):
        return False
    if int(acc.get("sources_excluded") or -1) != len(failed):
        return False
    return True


def verify_local_batch(batch_dir: Path, shard_rows: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    root = Path(batch_dir).resolve()
    for row in shard_rows:
        for key, size_key, sha_key in (
            ("shard_relpath", "size_bytes", "payload_sha256"),
            ("manifest_relpath", "manifest_size", "manifest_sha256"),
        ):
            rel = str(row[key])
            path = (root / rel).resolve()
            if root not in path.parents:
                errors.append(f"path outside batch: {rel}")
                continue
            if not path.is_file():
                errors.append(f"missing {rel}")
                continue
            size = path.stat().st_size
            if size != int(row[size_key]):
                errors.append(f"size {rel}: {size} != {row[size_key]}")
                continue
            sha = sha256_file(path)
            if sha != str(row[sha_key]).lower():
                errors.append(f"sha {rel}: {sha} != {row[sha_key]}")
    return errors


def list_modelscope_blobs(api, repo: str, root_path: str, page_size: int = 500,
                          max_pages: int = 2000) -> dict[str, dict[str, Any]]:
    blobs: dict[str, dict[str, Any]] = {}
    seen_paths: set[str] = set()
    for page in range(1, max_pages + 1):
        batch = api.get_dataset_files(
            repo, root_path=root_path, recursive=True,
            page_number=page, page_size=page_size,
        )
        if not batch:
            return blobs
        added_paths = 0
        for item in batch:
            p = str(item.get("Path") or "")
            if p and p not in seen_paths:
                seen_paths.add(p)
                added_paths += 1
            if item.get("Type") != "blob":
                continue
            if not p:
                continue
            blobs[p] = {
                "size": int(item.get("Size") or 0),
                "sha256": str(item.get("Sha256") or "").lower(),
                "is_lfs": bool(item.get("IsLFS")),
            }
        if added_paths == 0:
            raise RuntimeError(f"remote pagination did not advance at page {page}")
    raise RuntimeError(f"remote listing exceeded {max_pages} pages for {root_path}")


def _match_patterns(rel: str, allow: Optional[Sequence[str]], ignore: Optional[Sequence[str]]) -> bool:
    if any(part.startswith(".") for part in rel.split("/")):
        return False
    if allow and not any(fnmatch.fnmatch(rel, pat) for pat in allow):
        return False
    if ignore and any(fnmatch.fnmatch(rel, pat) for pat in ignore):
        return False
    return True


class RemoteStore:
    """ModelScope-backed or local-filesystem-backed (test) remote corpus store."""

    def __init__(self, backend: str = "modelscope", *, repo: str = REPO,
                 prefix: str = PREFIX, local_root: Optional[Path] = None,
                 workers: int = 4, log_fn: Optional[Callable[[str], None]] = None) -> None:
        self.backend = backend
        self.repo = repo
        self.prefix = prefix
        self.workers = int(workers)
        self.log_fn = log_fn or (lambda msg: None)
        self.local_root: Optional[Path] = Path(local_root) if local_root else None
        self.api = None
        if backend == "modelscope":
            from modelscope.hub.api import HubApi

            self.api = HubApi()
            self.api.login(get_token())
        elif backend == "local":
            if self.local_root is None:
                raise ValueError("local backend requires local_root")
            self.local_root.mkdir(parents=True, exist_ok=True)
        else:
            raise ValueError(f"unknown backend: {backend!r}")

    def _ds_prefix(self, ds: str) -> str:
        return f"{self.prefix}/{ds}"

    def list_blobs(self, ds: str) -> dict[str, dict[str, Any]]:
        root_path = self._ds_prefix(ds)
        if self.backend == "modelscope":
            return list_modelscope_blobs(self.api, self.repo, root_path)
        base = self.local_root / root_path
        out: dict[str, dict[str, Any]] = {}
        if not base.exists():
            return out
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.local_root).as_posix()
            if not _match_patterns(rel, None, None):
                continue
            out[rel] = {
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
                "is_lfs": False,
            }
        return out

    def upload_batch(self, batch_dir: Path, ds: str, commit_message: str) -> Any:
        batch_dir = Path(batch_dir)
        allow = ["shards/*", "manifests/*"]
        dst = self._ds_prefix(ds)
        if self.backend == "local":
            self._local_copy(batch_dir, dst, allow=allow)
            return {"backend": "local", "files": allow}
        callback = lambda ev: self.log_fn(
            f"upload batch event={ev.get('event')} files={ev.get('committed_files')}/"
            f"{ev.get('total_files')} bytes={ev.get('committed_bytes')}/{ev.get('total_bytes')} "
            f"err={ev.get('error')}"
        )
        return self.api.upload_folder(
            repo_id=self.repo, folder_path=str(batch_dir),
            path_in_repo=dst, repo_type="dataset",
            commit_message=commit_message, allow_patterns=allow,
            max_workers=self.workers, disable_tqdm=True,
            progress_callback=callback,
        )

    def upload_metadata(self, corpus_root: Path, ds: str, commit_message: str) -> Any:
        corpus_root = Path(corpus_root)
        names = list(META_FILES)
        dst = self._ds_prefix(ds)
        if self.backend == "local":
            self._local_copy(corpus_root, dst, allow=names)
            return {"backend": "local", "files": names}
        callback = lambda ev: self.log_fn(
            f"upload metadata event={ev.get('event')} files={ev.get('committed_files')}/"
            f"{ev.get('total_files')} bytes={ev.get('committed_bytes')}/{ev.get('total_bytes')} "
            f"err={ev.get('error')}"
        )
        return self.api.upload_folder(
            repo_id=self.repo, folder_path=str(corpus_root),
            path_in_repo=dst, repo_type="dataset",
            commit_message=commit_message, allow_patterns=names,
            max_workers=self.workers, disable_tqdm=True,
            progress_callback=callback,
        )

    def _local_copy(self, src_root: Path, dst_prefix: str, *,
                    allow: Optional[Sequence[str]] = None,
                    ignore: Optional[Sequence[str]] = None) -> None:
        dst_base = self.local_root / dst_prefix
        for src in sorted(src_root.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(src_root).as_posix()
            if not _match_patterns(rel, allow, ignore):
                continue
            dst = dst_base / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)

    def verify_expected(self, ds: str, expected: Mapping[str, tuple[int, str]],
                        *, exact: bool = False) -> dict[str, Any]:
        blobs = self.list_blobs(ds)
        prefix = self._ds_prefix(ds) + "/"
        missing: list[str] = []
        size_mismatch: list[dict[str, Any]] = []
        sha_mismatch: list[dict[str, Any]] = []
        checked_bytes = 0
        expected_full = set()
        for rel, (size, sha) in expected.items():
            full = prefix + rel
            expected_full.add(full)
            ent = blobs.get(full)
            if ent is None:
                missing.append(rel)
                continue
            checked_bytes += int(size)
            if int(ent["size"]) != int(size):
                size_mismatch.append({"rel": rel, "expected": int(size), "remote": int(ent["size"])})
            remote_sha = str(ent.get("sha256") or "").lower()
            if remote_sha != str(sha).lower():
                sha_mismatch.append({"rel": rel, "expected": str(sha).lower(), "remote": remote_sha})
        extra = sorted(set(blobs) - expected_full) if exact else []
        ok = not missing and not size_mismatch and not sha_mismatch and not extra
        return {
            "ok": ok,
            "exact": bool(exact),
            "checked_files": len(expected) - len(missing),
            "expected_files": len(expected),
            "checked_bytes": checked_bytes,
            "remote_total_blobs": len(blobs),
            "missing": missing,
            "size_mismatch": size_mismatch,
            "sha_mismatch": sha_mismatch,
            "extra": extra,
        }


class StreamState:
    VERSION = 1

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = Path(path)
        self.data = data

    @classmethod
    def load_or_create(cls, path: Path, ds: str, *, sources: Mapping[str, Mapping[str, Any]],
                       source_order: Sequence[str], config: Mapping[str, Any],
                       repo: str = REPO, prefix: str = PREFIX) -> "StreamState":
        path = Path(path)
        sig = source_signature(sources, source_order)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("version") != cls.VERSION or data.get("dataset") != ds:
                raise RuntimeError(f"state version/dataset mismatch: {path}")
            if data.get("config") != dict(config):
                raise RuntimeError("state config changed for existing dataset state")
            if data.get("source_signature") != sig:
                saved = data.get("source_signature")
                raise RuntimeError(
                    f"source listing changed for {ds}: saved={saved} current={sig}"
                )
            if list(data.get("source_order", [])) != list(source_order):
                raise RuntimeError("source ordering changed for existing state")
            return cls(path, data)
        data = {
            "version": cls.VERSION,
            "dataset": ds,
            "repo": repo,
            "prefix": prefix,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "config": dict(config),
            "sources": {k: dict(v) for k, v in sources.items()},
            "source_order": list(source_order),
            "source_signature": sig,
            "completed": {},
            "failed_files": {},
            "pending_batch": None,
            "batch_count": 0,
            "next_recording_id": 0,
            "next_window_uid": 0,
            "next_shard_indices": {},
            "identities": {"dataset": {}, "subject": {}},
            "shard_rows": [],
            "recording_rows": [],
            "report_sources": [],
            "report_errors": [],
            "stats": {"bytes_fetched": 0, "total_bads": 0, "files_processed": 0},
            "status": "in_progress",
        }
        obj = cls(path, data)
        obj.save()
        return obj

    def save(self) -> None:
        self.data["updated_at"] = now_iso()
        atomic_write_json(self.path, self.data)

    @property
    def ds(self) -> str:
        return str(self.data["dataset"])

    def is_accounted(self, rel: str) -> bool:
        return rel in self.data["completed"] or rel in self.data["failed_files"]

    def unaccounted_order(self) -> list[str]:
        return [rel for rel in self.data["source_order"] if not self.is_accounted(rel)]

    def all_accounted(self) -> bool:
        return not self.unaccounted_order()

    def begin_batch(self, batch_id: int, file_keys: Sequence[str]) -> None:
        if self.data.get("pending_batch") is not None:
            raise RuntimeError("a pending batch already exists")
        self.data["pending_batch"] = {
            "batch_id": int(batch_id),
            "batch_dir": f"batch_{int(batch_id):04d}",
            "file_keys": list(file_keys),
            "phase": "processing",
            "started_at": now_iso(),
        }
        self.save()

    def set_finalized(self, finalized: Mapping[str, Any]) -> None:
        pending = self.data.get("pending_batch")
        if pending is None:
            raise RuntimeError("no pending batch to finalize")
        pending["phase"] = "finalized"
        pending["finalized"] = copy.deepcopy(dict(finalized))
        pending["finalized_at"] = now_iso()
        self.save()

    def set_uploaded(self, verification: Optional[Mapping[str, Any]]) -> None:
        pending = self.data.get("pending_batch")
        if pending is None:
            raise RuntimeError("no pending batch to mark uploaded")
        pending["phase"] = "uploaded"
        pending["remote_verification"] = copy.deepcopy(dict(verification)) if verification else None
        pending["uploaded_at"] = now_iso()
        self.save()

    def commit_pending(self) -> dict[str, Any]:
        pending = self.data.get("pending_batch")
        if pending is None:
            raise RuntimeError("no pending batch to commit")
        fin = pending["finalized"]
        self.data["shard_rows"].extend(copy.deepcopy(fin["shard_rows"]))
        self.data["recording_rows"].extend(copy.deepcopy(fin["recording_rows"]))
        self.data["completed"].update(copy.deepcopy(fin.get("completed", {})))
        self.data["failed_files"].update(copy.deepcopy(fin.get("failed_files", {})))
        self.data["report_sources"].extend(copy.deepcopy(fin.get("report_sources", [])))
        self.data["report_errors"].extend(copy.deepcopy(fin.get("report_errors", [])))
        self.data["next_recording_id"] = int(fin["next_recording_id"])
        self.data["next_window_uid"] = int(fin["next_window_uid"])
        self.data["next_shard_indices"] = dict(fin["next_shard_indices"])
        self.data["identities"] = copy.deepcopy(fin["identities"])
        stats = self.data.setdefault("stats", {})
        bstats = fin.get("stats", {})
        for key, value in bstats.items():
            if isinstance(value, (int, float)) and key in stats:
                stats[key] += value
            else:
                stats[key] = value
        self.data["batch_count"] = int(self.data.get("batch_count", 0)) + 1
        self.data["pending_batch"] = None
        self.save()
        return pending

    def retry_failed(self) -> int:
        failed = self.data.get("failed_files", {})
        n = len(failed)
        if not n:
            return 0
        failed_keys = set(failed)
        self.data["failed_files"] = {}
        self.data["report_errors"] = [
            e for e in self.data.get("report_errors", [])
            if e.get("source") not in failed_keys and e.get("source_file") not in failed_keys
        ]
        self.data["status"] = "in_progress"
        self.save()
        return n

    def expected_file_map(self) -> dict[str, tuple[int, str]]:
        return expected_files_from_rows(self.data["shard_rows"])

    def canonical_meta_and_splits(self) -> tuple[dict[str, Any], dict[str, Any]]:
        from neobert.eeg.shards import LAYER2_VERSION

        cfg = self.data["config"]
        shard_rows = self.data["shard_rows"]
        rec_rows = self.data["recording_rows"]
        identities = self.data["identities"]
        by_split = {"train": 0, "val": 0}
        by_bucket = {str(b): 0 for b in range(4)}
        for row in shard_rows:
            n = int(row["n_rows"])
            split_name = ("train", "val", "heldout_excluded")[int(row["split"])]
            if split_name not in by_split:
                raise ValueError(f"unexpected split in shard row: {row['split']}")
            by_split[split_name] += n
            by_bucket[str(row["channel_bucket"])] += n
        train_subjects: set[str] = set()
        val_subjects: set[str] = set()
        for rec in rec_rows:
            ds_id = str(rec["dataset_id"])
            subj = str(rec["canonical_subject_id"])
            ds_idx = int(rec["dataset_index"])
            subj_idx = int(rec["subject_index"])
            if ds_idx != int(identities["dataset"][ds_id]):
                raise ValueError(f"dataset_index mismatch in state for {ds_id}")
            if subj_idx != int(identities["subject"][subj]):
                raise ValueError(f"subject_index mismatch in state for {subj}")
            split_id = int(rec["split"])
            if split_id == 0:
                train_subjects.add(subj)
            elif split_id == 1:
                val_subjects.add(subj)
        overlap = train_subjects & val_subjects
        if overlap:
            raise ValueError(f"train/val subject leakage: {sorted(overlap)[:5]}")
        counts = {
            "recordings": len(rec_rows),
            "windows": int(sum(by_split.values())),
            "shards": len(shard_rows),
            "by_bucket": by_bucket,
            "by_split": by_split,
        }
        heldout_ds = sorted(str(v) for v in cfg.get("heldout_datasets", []))
        heldout_subj = sorted(str(v) for v in cfg.get("heldout_subject_ids", []))
        splits_payload = {
            "train_subjects": sorted(train_subjects),
            "val_subjects": sorted(val_subjects),
            "heldout_datasets": heldout_ds,
            "heldout_subject_ids": heldout_subj,
            "governance_fingerprint": cfg.get("governance_fingerprint"),
        }
        meta = {
            "version": LAYER2_VERSION,
            "manifest_format": MANIFEST_FORMAT,
            "shard_index_file": "shard_index.parquet",
            "recordings_file": "recordings.parquet",
            "splits_file": "splits.json",
            "target_sfreq": float(cfg["target_sfreq"]),
            "window_seconds": float(cfg["window_seconds"]),
            "window_samples": int(cfg["window_samples"]),
            "max_abs_uv": float(cfg["max_abs_uv"]),
            "generation": 0,
            "counts": counts,
            "identity_registry": copy.deepcopy(identities),
            "streaming": {
                "sources_total": len(self.data["source_order"]),
                "sources_completed": len(self.data["completed"]),
                "sources_failed": len(self.data["failed_files"]),
                "batches": int(self.data.get("batch_count", 0)),
                "max_shard_bytes": int(cfg.get("max_shard_bytes", 0)),
            },
        }
        return meta, splits_payload

    def write_canonical(self, corpus_root: Path) -> dict[str, Any]:
        corpus_root = Path(corpus_root)
        corpus_root.mkdir(parents=True, exist_ok=True)
        meta, splits_payload = self.canonical_meta_and_splits()
        shard_index_path = corpus_root / "shard_index.parquet"
        recordings_path = corpus_root / "recordings.parquet"
        splits_path = corpus_root / "splits.json"
        meta_path = corpus_root / "build_meta.json"
        write_table(self.data["shard_rows"], shard_index_path)
        write_table(self.data["recording_rows"], recordings_path)
        atomic_write_text(splits_path, json.dumps(splits_payload, indent=2, sort_keys=True))
        meta["shard_index_sha256"] = sha256_file(shard_index_path)
        meta["recordings_sha256"] = sha256_file(recordings_path)
        meta["splits_sha256"] = sha256_file(splits_path)
        atomic_write_text(meta_path, json.dumps(meta, indent=2, sort_keys=True))
        return meta

    def build_final_report(self, meta: Mapping[str, Any], *, strict_ok: bool,
                           expected_file_count: int, expected_bytes: int,
                           corpus_root: Optional[Path] = None,
                           accepted_ok: bool = False) -> dict[str, Any]:
        counts = copy.deepcopy(meta["counts"])
        errors = self.data.get("report_errors", [])
        failed = self.data.get("failed_files", {})
        status = "ok" if strict_ok else "fail_stream"
        report = {
            "root_dir": str(Path(corpus_root) if corpus_root is not None else CORPUS / self.ds),
            "status": status,
            "sources": self.data.get("report_sources", []),
            "errors": errors,
            "counts": counts,
            "verified": {
                "mode": "remote_sha256_exact",
                "remote": True,
                "counts": copy.deepcopy(counts),
                "files_checked": int(expected_file_count),
                "bytes_checked": int(expected_bytes),
            },
            "meta": dict(meta),
            "heldout_datasets": sorted(
                str(v) for v in self.data["config"].get("heldout_datasets", [])
            ),
            "streaming": {
                "sources_total": len(self.data["source_order"]),
                "sources_completed": len(self.data["completed"]),
                "sources_failed": len(failed),
                "failed_files": failed,
                "stats": copy.deepcopy(self.data.get("stats", {})),
                "batch_count": int(self.data.get("batch_count", 0)),
            },
        }
        if accepted_ok:
            report["accepted_partial"] = copy.deepcopy(self.data.get("accepted_partial"))
        return report


def _safe_unlink_under(root: Path, path: Path) -> None:
    root_res = Path(root).resolve()
    p_res = Path(path).resolve()
    if p_res != root_res and root_res not in p_res.parents:
        raise RuntimeError(f"refusing to unlink outside batch root: {path}")
    if p_res.exists():
        p_res.unlink()


def resolve_pending_batch(state: StreamState, remote: RemoteStore, corpus_root: Path,
                          staging_root: Path, log: Callable[[str], None]) -> bool:
    pending = state.data.get("pending_batch")
    if not pending:
        return False
    bid = int(pending["batch_id"])
    batch_dir = Path(staging_root) / str(pending.get("batch_dir") or f"batch_{bid:04d}")
    phase = pending.get("phase")
    if phase == "processing":
        log(f"resume: discarding unfinished batch {bid} ({batch_dir})")
        shutil.rmtree(batch_dir, ignore_errors=True)
        state.data["pending_batch"] = None
        state.save()
        return True
    fin = pending.get("finalized")
    if not fin:
        raise RuntimeError(f"pending batch {bid} has no finalized payload")
    shard_rows = fin.get("shard_rows", [])
    expected = expected_files_from_rows(shard_rows)
    if phase == "finalized":
        errs = verify_local_batch(batch_dir, shard_rows)
        if errs:
            log(f"resume: batch {bid} local staging invalid ({errs[:3]}); discarding and redoing")
            shutil.rmtree(batch_dir, ignore_errors=True)
            state.data["pending_batch"] = None
            state.save()
            return True
        if expected:
            log(f"upload batch {bid}: {len(shard_rows)} shards / {len(expected)} files "
                f"({sum(v[0] for v in expected.values())/1e6:.1f} MB)")
            remote.upload_batch(batch_dir, state.ds,
                                commit_message=f"corpus {state.ds} batch {bid}")
            ver = remote.verify_expected(state.ds, expected, exact=False)
            if not ver["ok"]:
                raise RuntimeError(f"remote verification failed for batch {bid}: {ver}")
            project = {k: ver[k] for k in ("ok", "checked_files", "expected_files",
                                           "checked_bytes", "remote_total_blobs")}
            log(f"remote verified batch {bid}: {project}")
            state.set_uploaded(project)
        else:
            log(f"batch {bid}: no shard files to upload (empty/failed-only batch)")
            state.set_uploaded(None)
    elif phase == "uploaded":
        if expected:
            ver = remote.verify_expected(state.ds, expected, exact=False)
            if not ver["ok"]:
                raise RuntimeError(f"resume remote re-verification failed for batch {bid}: {ver}")
    else:
        raise RuntimeError(f"unknown pending batch phase: {phase!r}")

    # Remote checkpoint is durable. Copy manifests into canonical local corpus,
    # remove local .bin payloads, then commit rows/state atomically.
    corpus_root = Path(corpus_root)
    for row in shard_rows:
        mrel = str(row["manifest_relpath"])
        src = batch_dir / mrel
        dst = corpus_root / mrel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            if dst.stat().st_size != int(row["manifest_size"]) or sha256_file(dst) != str(row["manifest_sha256"]).lower():
                raise RuntimeError(f"manifest copy verification failed: {mrel}")
        elif not (dst.is_file() and dst.stat().st_size == int(row["manifest_size"])
                  and sha256_file(dst) == str(row["manifest_sha256"]).lower()):
            raise RuntimeError(f"missing canonical/local manifest for committed batch: {mrel}")
    freed = 0
    for row in shard_rows:
        rel = str(row["shard_relpath"])
        p = batch_dir / rel
        if p.exists():
            size = p.stat().st_size
            _safe_unlink_under(batch_dir, p)
            freed += size
    state.commit_pending()
    state.write_canonical(corpus_root)
    shutil.rmtree(batch_dir, ignore_errors=True)
    log(f"committed batch {bid}: rows={len(shard_rows)} shards, freed_local_bin={freed} bytes")
    return True


def finalize_stream(state: StreamState, remote: RemoteStore, corpus_root: Path,
                    staging_root: Path, log: Callable[[str], None], *,
                    register_upload_done: bool = False,
                    upload_state_path: Optional[Path] = None) -> dict[str, Any]:
    if state.data.get("pending_batch") is not None:
        resolve_pending_batch(state, remote, corpus_root, staging_root, log)
    if not state.all_accounted():
        return {"ok": False, "status": "paused",
                "remaining": len(state.unaccounted_order())}
    meta = state.write_canonical(corpus_root)
    expected = dict(state.expected_file_map())
    # Metadata local files are part of the remote exact set.
    for name in META_FILES:
        if name == "ingest_report.json":
            continue
        p = Path(corpus_root) / name
        expected[name] = (p.stat().st_size, sha256_file(p))
    counts = meta["counts"]
    errors = state.data.get("report_errors", [])
    failed = state.data.get("failed_files", {})
    strict_ok = (
        len(state.data["completed"]) == len(state.data["source_order"])
        and not failed and not errors
        and counts["recordings"] > 0 and counts["windows"] > 0
    )
    accepted_ok = (
        not strict_ok
        and counts["recordings"] > 0 and counts["windows"] > 0
        and accepted_partial_ok(state.data)
    )
    strict_ok = strict_ok or accepted_ok
    # expected final count includes the report file itself; size is added after writing.
    provisional_files = len(expected) + 1
    provisional_bytes = sum(v[0] for v in expected.values())
    # Report bytes are unknown until written; write with predicted file count/bytes
    # from metadata+shards (report size excluded from placeholder is replaced below
    # after first write using the exact same fixed point).
    report = state.build_final_report(
        meta, strict_ok=strict_ok, expected_file_count=provisional_files,
        expected_bytes=provisional_bytes, corpus_root=corpus_root,
        accepted_ok=accepted_ok,
    )
    report_path = Path(corpus_root) / "ingest_report.json"
    for _ in range(10):
        atomic_write_text(report_path, json.dumps(report, indent=2, sort_keys=True))
        total_expected = dict(expected)
        total_expected["ingest_report.json"] = (report_path.stat().st_size, sha256_file(report_path))
        new_bytes = sum(v[0] for v in total_expected.values())
        if report["verified"]["bytes_checked"] == new_bytes:
            break
        report["verified"]["bytes_checked"] = new_bytes
    else:
        raise RuntimeError("ingest_report verification byte fixed-point did not converge")
    total_expected = dict(expected)
    total_expected["ingest_report.json"] = (report_path.stat().st_size, sha256_file(report_path))

    log(f"upload final metadata for {state.ds}: {len(total_expected)} expected remote files "
        f"({sum(v[0] for v in total_expected.values())/1e6:.1f} MB)")
    remote.upload_metadata(corpus_root, state.ds,
                           commit_message=f"corpus {state.ds} metadata")
    ver = remote.verify_expected(state.ds, total_expected, exact=True)
    if not ver["ok"]:
        raise RuntimeError(f"final remote verification failed for {state.ds}: {ver}")
    log(f"final remote verification OK for {state.ds}: "
        f"files={ver['checked_files']} bytes={ver['checked_bytes']}")

    state.data["status"] = "complete" if strict_ok else "failed_partial"
    state.data["final_remote_verification"] = ver
    state.save()

    if strict_ok and register_upload_done:
        usp = Path(upload_state_path or UPLOAD_STATE)
        if usp.exists():
            ust = json.loads(usp.read_text(encoding="utf-8"))
        else:
            ust = {"done": [], "failed": {}}
        if state.ds not in ust.setdefault("done", []):
            ust["done"].append(state.ds)
        ust.setdefault("failed", {}).pop(state.ds, None)
        atomic_write_json(usp, ust)
        log(f"registered upload state done: {state.ds}")

    # best-effort cleanup of empty staging root; never remove non-empty unknown dirs
    try:
        staging_root = Path(staging_root)
        if staging_root.exists() and not any(staging_root.iterdir()):
            staging_root.rmdir()
    except OSError:
        pass
    return {
        "ok": bool(strict_ok),
        "status": report["status"],
        "counts": counts,
        "recordings": counts["recordings"],
        "windows": counts["windows"],
        "shards": counts["shards"],
        "by_split": counts["by_split"],
        "by_bucket": counts["by_bucket"],
        "n_errors": len(errors),
        "failed_files": failed,
        "accepted_partial": copy.deepcopy(state.data.get("accepted_partial")) if accepted_ok else None,
        "verified": ver,
        "report": report,
        "meta": meta,
    }


def check_no_other_uploader(log: Callable[[str], None]) -> None:
    """Refuse to start a ModelScope upload if another known uploader is running."""
    import subprocess

    out = subprocess.run(["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True).stdout
    me = os.getpid()
    patterns = (
        "ms_upload_corpus.py", "hbn_stream.py", "stream_publish.py",
        "wave3_stream.py", "zuco_stream.py", "kaneshiro_stream.py",
    )
    hits = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        pid_s, comm, cmd = parts
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid == me:
            continue
        if comm.lower().startswith("python") and any(pat in cmd for pat in patterns):
            hits.append((pid, cmd[:160]))
    if hits:
        raise RuntimeError(f"another uploader-looking process is running: {hits}")
    log("upload exclusivity check: no other uploader process detected")
