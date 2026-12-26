#!/usr/bin/env python3
"""Freeze a committed streaming cache snapshot into an independent corpus/cache.

The source cache is treated as read-only: its SQLite database is opened with
``mode=ro`` and its existing ``mutation.lock`` is held shared only while donor
metadata is validated and immutable payload/manifest inodes are hardlinked into
a staging directory.  Payloads are never copied or re-hashed.  After the links
are anchored the lock is released and a fresh, private :class:`ShardCache` is
built from the staged corpus.

Usage::

    python scripts/rcist/freeze_training_cache.py \
        --primary-cache-dir /path/to/29m/cache \
        --primary-output-dir /path/to/29m/output \
        --target-root /path/to/eeg_pretrain_5m \
        [--disk-reserve-bytes 161061273600]

The target root is created atomically and contains ``corpus/``, ``cache/``,
``staging/`` and a final ``prepared.json`` commit marker.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.parse import quote

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from neobert.eeg.cache import ShardCache, VAL_METADATA_GENERATION, preprocess_fingerprint  # noqa: E402
from neobert.eeg.shards import (  # noqa: E402
    IdAllocator,
    LAYER2_VERSION,
    SPLIT_TO_ID,
    _read_table,
    verify_shard_corpus,
)

__all__ = [
    "FreezeError",
    "freeze_training_cache",
    "DEFAULT_DISK_RESERVE_BYTES",
    "PRIVATE_QUOTA_BYTES",
    "METADATA_SAFETY_OVERHEAD_BYTES",
]

DEFAULT_DISK_RESERVE_BYTES = 161061273600
PRIVATE_QUOTA_BYTES = 751619276800
METADATA_SAFETY_OVERHEAD_BYTES = 1 << 30

_MAX_BUILD_META_BYTES = 16 << 20
_MAX_SPLITS_BYTES = 64 << 20
_MAX_TRAINER_STATE_BYTES = 64 << 20
_MAX_MANIFEST_BYTES = 16 << 20
_MAX_COMMITTED_BYTES = 4096
_MAX_CACHE_META_VALUE_BYTES = 64 << 20
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class FreezeError(RuntimeError):
    """A source, staging, or private-cache invariant failed."""


# ---------------------------------------------------------------------------
# small validation helpers


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relpath(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise FreezeError(f"{what} must be a non-empty relative path")
    if "\x00" in value or "\\" in value or value.startswith("/"):
        raise FreezeError(f"unsafe {what}: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise FreezeError(f"unsafe {what}: {value!r}")
    return value


def _safe_component(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value or value in (".", ".."):
        raise FreezeError(f"invalid {what}: {value!r}")
    if "/" in value or "\\" in value or "\x00" in value:
        raise FreezeError(f"invalid {what}: {value!r}")
    return value


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _require_regular(path: Path, what: str) -> os.stat_result:
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise FreezeError(f"missing {what}: {path}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise FreezeError(f"{what} is not a regular file (symlink or special file): {path}")
    return st


def _require_regular_under(root: Path, rel: str, what: str) -> Tuple[Path, os.stat_result]:
    rel = _safe_relpath(rel, what)
    path = root / rel
    st = _require_regular(path, what)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise FreezeError(f"{what} escapes {root}: {rel!r}")
    return path, st


def _read_regular_bytes(
    path: Path, max_bytes: int, what: str, *, root: Optional[Path] = None
) -> bytes:
    st = _require_regular(path, what)
    if st.st_size > max_bytes:
        raise FreezeError(f"{what} exceeds size limit ({st.st_size} > {max_bytes}): {path}")
    if root is not None:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise FreezeError(f"{what} escapes {root}: {path}")
    return path.read_bytes()


def _parse_json_bytes(data: bytes, what: str) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise FreezeError(f"malformed JSON in {what}: {exc}") from exc


def _copy_file_hashed(
    src: Path,
    dst: Path,
    expected_sha256: str,
    *,
    root: Path,
    what: str,
) -> Tuple[str, int]:
    st = _require_regular(src, what)
    resolved = src.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise FreezeError(f"{what} escapes {root}: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    try:
        with src.open("rb") as fin, dst.open("wb") as fout:
            for chunk in iter(lambda: fin.read(1 << 20), b""):
                digest.update(chunk)
                fout.write(chunk)
                size += len(chunk)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    actual = digest.hexdigest()
    if actual != expected_sha256:
        dst.unlink(missing_ok=True)
        raise FreezeError(
            f"{what} SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return actual, size


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _device(path: Path) -> int:
    return os.stat(path).st_dev


def _positive_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FreezeError(f"{what} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise FreezeError(f"{what} must be positive and finite")
    return number


def _positive_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise FreezeError(f"{what} must be a positive integer")
    return int(value)


def _nonnegative_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise FreezeError(f"{what} must be a non-negative integer")
    return int(value)


def _open_ro(db_path: Path) -> sqlite3.Connection:
    # A read-only WAL connection creates -shm/-wal sidecars when they are
    # absent.  For a cleanly closed source (no non-empty WAL) use immutable=1
    # so the source directory is untouched; for a live source with a WAL,
    # mode=ro reads the committed WAL state (the sidecars already exist).
    wal = db_path.with_name(db_path.name + "-wal")
    has_wal = wal.is_file() and wal.stat().st_size > 0
    query = "mode=ro" if has_wal else "mode=ro&immutable=1"
    uri = f"file:{quote(str(db_path), safe='/')}?{query}"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA query_only=ON")
    return conn


# ---------------------------------------------------------------------------
# source inspection (called while the source mutation lock is held shared)


def _inspect_checkpoint(output_dir: Path) -> Dict[str, Any]:
    latest = output_dir / "latest_checkpoint"
    if not os.path.lexists(latest):
        raise FreezeError(f"missing committed latest_checkpoint: {latest}")
    try:
        ckpt = latest.resolve(strict=True)
    except OSError as exc:
        raise FreezeError(f"cannot resolve latest_checkpoint: {latest}") from exc
    checkpoints = (output_dir / "checkpoints").resolve(strict=True)
    if not ckpt.is_dir():
        raise FreezeError(f"latest_checkpoint is not a directory: {ckpt}")
    if not ckpt.is_relative_to(checkpoints) or ckpt == checkpoints:
        raise FreezeError(f"checkpoint escapes output/checkpoints: {ckpt}")

    manifest_bytes = _read_regular_bytes(
        ckpt / "manifest.json", _MAX_MANIFEST_BYTES, "checkpoint manifest", root=ckpt
    )
    committed_bytes = _read_regular_bytes(
        ckpt / "COMMITTED", _MAX_COMMITTED_BYTES, "checkpoint COMMITTED", root=ckpt
    )
    try:
        committed = committed_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FreezeError("checkpoint COMMITTED is not UTF-8") from exc
    manifest_sha = _sha256_bytes(manifest_bytes)
    if committed != manifest_sha:
        raise FreezeError("checkpoint COMMITTED hash does not match manifest.json")
    manifest = _parse_json_bytes(manifest_bytes, "checkpoint manifest")
    if not isinstance(manifest, dict):
        raise FreezeError("checkpoint manifest must be a JSON object")
    for key, value in manifest.items():
        _safe_relpath(key, "checkpoint manifest path")
        if not isinstance(value, str) or not _is_hex64(value):
            raise FreezeError(f"checkpoint manifest has invalid hash for {key!r}")
    if "trainer_state.json" not in manifest:
        raise FreezeError("checkpoint manifest lacks trainer_state.json hash entry")

    state_bytes = _read_regular_bytes(
        ckpt / "trainer_state.json",
        _MAX_TRAINER_STATE_BYTES,
        "checkpoint trainer_state.json",
        root=ckpt,
    )
    state_sha = _sha256_bytes(state_bytes)
    if manifest["trainer_state.json"] != state_sha:
        raise FreezeError("trainer_state.json SHA-256 differs from checkpoint manifest")
    state = _parse_json_bytes(state_bytes, "checkpoint trainer_state.json")
    if not isinstance(state, dict):
        raise FreezeError("trainer_state.json must be a JSON object")
    step = _nonnegative_int(state.get("step"), "trainer_state.step")
    stream = state.get("stream_state")
    if not isinstance(stream, dict):
        raise FreezeError("trainer_state.json lacks stream_state object")
    config_fp = state.get("config_fingerprint")
    if config_fp is not None and not isinstance(config_fp, str):
        raise FreezeError("trainer_state.config_fingerprint must be a string or null")
    return {
        "path": ckpt,
        "name": ckpt.name,
        "step": step,
        "config_fingerprint": config_fp,
        "manifest_sha256": manifest_sha,
        "trainer_state_sha256": state_sha,
        "stream_state": stream,
    }


def _validate_identity_registry(raw: Any) -> Dict[str, Dict[str, int]]:
    if not isinstance(raw, dict):
        raise FreezeError("snapshot build_meta lacks identity_registry object")
    out: Dict[str, Dict[str, int]] = {}
    for kind in ("dataset", "subject"):
        mapping = raw.get(kind)
        if not isinstance(mapping, dict):
            raise FreezeError(f"identity_registry.{kind} must be an object")
        clean: Dict[str, int] = {}
        seen_idx: Set[int] = set()
        for uid, idx in mapping.items():
            if not isinstance(uid, str) or not uid:
                raise FreezeError(f"identity_registry.{kind} has invalid uid")
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise FreezeError(f"identity_registry.{kind}[{uid!r}] must be a non-negative int")
            if idx in seen_idx:
                raise FreezeError(f"identity_registry.{kind} has duplicate index {idx}")
            seen_idx.add(idx)
            clean[uid] = int(idx)
        out[kind] = clean
    return out


def _validate_splits(splits: Any) -> Dict[str, Any]:
    if not isinstance(splits, dict):
        raise FreezeError("snapshot splits.json must be a JSON object")
    for key in ("train_subjects", "val_subjects"):
        values = splits.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
            raise FreezeError(f"splits.{key} must be a list of non-empty strings")
        if len(set(values)) != len(values):
            raise FreezeError(f"splits.{key} contains duplicate subjects")
    train = set(splits["train_subjects"])
    val = set(splits["val_subjects"])
    if train & val:
        raise FreezeError("splits train_subjects and val_subjects overlap")
    for key in ("heldout_datasets", "heldout_subject_ids"):
        values = splits.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise FreezeError(f"splits.{key} must be a list of strings")
    if splits.get("governance_fingerprint") is not None and not isinstance(
        splits.get("governance_fingerprint"), str
    ):
        raise FreezeError("splits.governance_fingerprint must be a string or null")
    return splits


def _validate_panel(panel: Any) -> Dict[str, Any]:
    if not isinstance(panel, dict):
        raise FreezeError("source validation_panel must be a JSON object")
    if not isinstance(panel.get("campaign"), str) or not panel["campaign"]:
        raise FreezeError("validation_panel.campaign must be a non-empty string")
    dataset_ids = panel.get("dataset_ids")
    if not isinstance(dataset_ids, list) or any(not isinstance(v, str) or not v for v in dataset_ids):
        raise FreezeError("validation_panel.dataset_ids must be a list of strings")
    subjects = panel.get("subjects")
    if not isinstance(subjects, list) or any(not isinstance(v, str) or not v for v in subjects):
        raise FreezeError("validation_panel.subjects must be a list of strings")
    if subjects != sorted(set(subjects)):
        raise FreezeError("validation_panel.subjects must be sorted and unique")
    window_ids = panel.get("window_ids")
    if (
        not isinstance(window_ids, list)
        or any(isinstance(v, bool) or not isinstance(v, int) for v in window_ids)
        or not window_ids
    ):
        raise FreezeError("validation_panel.window_ids must be a non-empty list of ints")
    if window_ids != sorted(set(window_ids)):
        raise FreezeError("validation_panel.window_ids must be sorted and unique")
    shard_hashes = panel.get("shard_hashes")
    if not isinstance(shard_hashes, dict) or not shard_hashes:
        raise FreezeError("validation_panel.shard_hashes must be a non-empty object")
    clean_hashes: Dict[str, List[str]] = {}
    for rel, pair in shard_hashes.items():
        _safe_relpath(rel, "validation_panel shard path")
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(not isinstance(v, str) or not v for v in pair)
        ):
            raise FreezeError(f"validation_panel.shard_hashes[{rel!r}] must be [payload, manifest]")
        clean_hashes[rel] = [str(pair[0]), str(pair[1])]
    digest = panel.get("validation_panel_sha256")
    if not isinstance(digest, str) or not digest:
        raise FreezeError("validation_panel lacks validation_panel_sha256")
    if digest != ShardCache.panel_digest(panel):
        raise FreezeError("source validation panel SHA-256 mismatch")
    return panel


def _inspect_source_locked(
    cache_dir: Path,
    output_dir: Path,
    db_path: Path,
    target_dev: int,
) -> Dict[str, Any]:
    checkpoint = _inspect_checkpoint(output_dir)
    stream = checkpoint["stream_state"]
    pin_id = _safe_component(stream.get("snapshot_pin_id"), "stream_state.snapshot_pin_id")
    snapshot_sha = stream.get("snapshot_sha256")
    if not _is_hex64(snapshot_sha):
        raise FreezeError("stream_state.snapshot_sha256 must be a 64-char hex digest")
    if "checkpoint_step" in stream and stream.get("checkpoint_step") is not None:
        if _nonnegative_int(stream["checkpoint_step"], "stream_state.checkpoint_step") != checkpoint["step"]:
            raise FreezeError("stream_state.checkpoint_step differs from trainer_state.step")

    conn = _open_ro(db_path)
    try:
        cache_meta = {
            str(row["key"]): str(row["value"])
            for row in conn.execute("SELECT key, value FROM cache_meta").fetchall()
        }
        source_campaign = cache_meta.get("campaign_id")
        if not source_campaign:
            raise FreezeError("source cache lacks cache_meta.campaign_id")
        panel_raw = cache_meta.get("validation_panel")
        if not panel_raw:
            raise FreezeError("source cache lacks frozen validation_panel metadata")
        if len(panel_raw.encode("utf-8")) > _MAX_CACHE_META_VALUE_BYTES:
            raise FreezeError("source validation_panel metadata is too large")
        panel = _validate_panel(_parse_json_bytes(panel_raw.encode("utf-8"), "validation_panel"))
        source_panel_digest = str(panel["validation_panel_sha256"])

        governance_raw = cache_meta.get("governance")
        if governance_raw:
            if len(governance_raw.encode("utf-8")) > _MAX_CACHE_META_VALUE_BYTES:
                raise FreezeError("source governance metadata is too large")
            governance = _parse_json_bytes(governance_raw.encode("utf-8"), "governance")
            if not isinstance(governance, dict):
                raise FreezeError("source governance metadata must be a JSON object")
        else:
            governance = {}

        validation_required_raw = cache_meta.get("validation_required")
        require_all = True
        if validation_required_raw:
            try:
                policy = json.loads(validation_required_raw)
            except ValueError:
                policy = None
            if isinstance(policy, list) and len(policy) >= 3 and isinstance(policy[2], bool):
                require_all = bool(policy[2])

        pin_row = conn.execute(
            "SELECT pin_id, generation, shard_relpaths_json, snapshot_dir, created_at, "
            "reason, checkpoint_step FROM snapshot_pins WHERE pin_id = ?",
            (pin_id,),
        ).fetchone()
        if pin_row is None:
            raise FreezeError(f"source snapshot pin missing from cache DB: {pin_id!r}")
        pin_generation = _nonnegative_int(pin_row["generation"], "snapshot pin generation")
        pin_step = pin_row["checkpoint_step"]
        if pin_step is None or _nonnegative_int(pin_step, "snapshot pin checkpoint_step") != checkpoint["step"]:
            raise FreezeError("snapshot pin checkpoint_step differs from checkpoint step")
        pin_rels_raw = _parse_json_bytes(
            str(pin_row["shard_relpaths_json"] or "[]").encode("utf-8"),
            "snapshot pin shard_relpaths_json",
        )
        if not isinstance(pin_rels_raw, list):
            raise FreezeError("snapshot pin shard_relpaths_json must be a list")
        pin_rels = {_safe_relpath(rel, "snapshot pin shard path") for rel in pin_rels_raw}

        snap_raw = str(pin_row["snapshot_dir"] or "")
        if not snap_raw:
            raise FreezeError("snapshot pin lacks snapshot_dir")
        snap_candidate = Path(snap_raw)
        if not snap_candidate.is_absolute():
            snap_candidate = cache_dir / snap_candidate
        try:
            snapshot_dir = snap_candidate.resolve(strict=True)
        except OSError as exc:
            raise FreezeError(f"cannot resolve snapshot_dir: {snap_raw}") from exc
        if not snapshot_dir.is_dir():
            raise FreezeError(f"snapshot_dir is not a directory: {snapshot_dir}")
        if not snapshot_dir.is_relative_to(cache_dir) or snapshot_dir == cache_dir:
            raise FreezeError(f"snapshot_dir escapes primary cache: {snapshot_dir}")
        if _device(snapshot_dir) != target_dev:
            raise FreezeError(
                "cross-device freeze refused: snapshot_dir and target root are on different devices"
            )

        meta_bytes = _read_regular_bytes(
            snapshot_dir / "build_meta.json",
            _MAX_BUILD_META_BYTES,
            "snapshot build_meta.json",
            root=snapshot_dir,
        )
        meta = _parse_json_bytes(meta_bytes, "snapshot build_meta.json")
        if not isinstance(meta, dict):
            raise FreezeError("snapshot build_meta.json must be a JSON object")
        if meta.get("version") != LAYER2_VERSION:
            raise FreezeError(
                f"unsupported snapshot version {meta.get('version')!r}; expected {LAYER2_VERSION!r}"
            )
        meta_generation = _nonnegative_int(meta.get("generation"), "snapshot build_meta.generation")
        if pin_generation != meta_generation:
            raise FreezeError("snapshot pin generation differs from build_meta.generation")
        if stream.get("snapshot_generation") is not None:
            if _nonnegative_int(stream["snapshot_generation"], "stream_state.snapshot_generation") != meta_generation:
                raise FreezeError("stream_state.snapshot_generation differs from build_meta.generation")
        if stream.get("generation") is not None:
            if _nonnegative_int(stream["generation"], "stream_state.generation") != meta_generation:
                raise FreezeError("stream_state.generation differs from build_meta.generation")
        canonical_meta_sha = _sha256_bytes(json.dumps(meta, sort_keys=True).encode("utf-8"))
        if canonical_meta_sha != snapshot_sha:
            raise FreezeError("stream_state.snapshot_sha256 differs from snapshot build_meta bytes")
        if meta.get("campaign_id") != source_campaign:
            raise FreezeError("snapshot build_meta.campaign_id differs from source cache campaign_id")
        if meta.get("validation_panel_sha256") != source_panel_digest:
            raise FreezeError("snapshot build_meta.validation_panel_sha256 differs from frozen panel")
        if stream.get("validation_panel_sha256") is not None:
            if stream["validation_panel_sha256"] != source_panel_digest:
                raise FreezeError("stream_state.validation_panel_sha256 differs from frozen panel")

        fmt = meta.get("manifest_format")
        if fmt not in ("parquet", "jsonl"):
            raise FreezeError(f"unsupported snapshot manifest_format: {fmt!r}")
        global_names = {
            "build_meta.json",
            _safe_relpath(meta.get("shard_index_file"), "build_meta.shard_index_file"),
            _safe_relpath(meta.get("recordings_file"), "build_meta.recordings_file"),
            _safe_relpath(meta.get("splits_file"), "build_meta.splits_file"),
        }
        if len(global_names) != 4:
            raise FreezeError("snapshot global metadata file names collide")
        for key in ("shard_index", "recordings", "splits"):
            if not isinstance(meta.get(key + "_sha256"), str) or not meta[key + "_sha256"]:
                raise FreezeError(f"snapshot build_meta lacks {key}_sha256")
        for rel in global_names - {"build_meta.json"}:
            _require_regular_under(snapshot_dir, rel, f"snapshot global file {rel}")

        splits_bytes = _read_regular_bytes(
            snapshot_dir / meta["splits_file"],
            _MAX_SPLITS_BYTES,
            "snapshot splits.json",
            root=snapshot_dir,
        )
        splits = _validate_splits(_parse_json_bytes(splits_bytes, "snapshot splits.json"))
        for key in ("heldout_datasets", "heldout_subject_ids"):
            if list(splits.get(key, [])) != list(governance.get(key, [])):
                raise FreezeError(f"snapshot splits.{key} differs from source governance metadata")
        if splits.get("governance_fingerprint") != governance.get("governance_fingerprint"):
            raise FreezeError("snapshot splits.governance_fingerprint differs from source governance metadata")

        val_subjects = sorted(splits["val_subjects"])
        train_subjects = sorted(splits["train_subjects"])
        if panel["subjects"] != val_subjects:
            raise FreezeError("validation panel subjects differ from snapshot val_subjects")

        metadata_rows = {
            int(row["generation"]): row
            for row in conn.execute(
                "SELECT generation, subjects_json, shards_json, config_json FROM metadata"
            ).fetchall()
        }
        val_meta_row = metadata_rows.get(VAL_METADATA_GENERATION)
        if val_meta_row is None:
            raise FreezeError("source cache lacks validation metadata generation -1")
        try:
            val_meta_subjects = json.loads(val_meta_row["subjects_json"] or "[]")
            val_meta_shards = json.loads(val_meta_row["shards_json"] or "[]")
            val_meta_config = json.loads(val_meta_row["config_json"] or "{}")
        except ValueError as exc:
            raise FreezeError("malformed source validation metadata JSON") from exc
        if sorted(str(s) for s in val_meta_subjects) != panel["subjects"]:
            raise FreezeError("validation panel subjects differ from source metadata -1")
        if {_safe_relpath(str(r), "validation metadata shard") for r in val_meta_shards} != set(
            panel["shard_hashes"]
        ):
            raise FreezeError("validation panel shards differ from source metadata -1")
        if not isinstance(val_meta_config, dict):
            raise FreezeError("source validation metadata config_json must be an object")

        base = {
            "target_sfreq": _positive_float(meta.get("target_sfreq"), "build_meta.target_sfreq"),
            "window_seconds": _positive_float(meta.get("window_seconds"), "build_meta.window_seconds"),
            "window_samples": _positive_int(meta.get("window_samples"), "build_meta.window_samples"),
            "max_abs_uv": _positive_float(meta.get("max_abs_uv"), "build_meta.max_abs_uv"),
        }
        fp = meta.get("preprocess_fingerprint")
        if fp is None:
            fp = preprocess_fingerprint(base)
        elif not isinstance(fp, str) or not fp:
            raise FreezeError("snapshot build_meta.preprocess_fingerprint must be a non-empty string")
        if val_meta_config.get("preprocess_fingerprint") not in (None, fp):
            raise FreezeError("snapshot preprocess_fingerprint differs from source validation metadata")

        identity_registry = _validate_identity_registry(meta.get("identity_registry"))

        index_path, _ = _require_regular_under(
            snapshot_dir, meta["shard_index_file"], "snapshot shard_index"
        )
        index_rows = _read_table(index_path, fmt)
        if not isinstance(index_rows, list) or not index_rows:
            raise FreezeError("snapshot shard_index is empty")

        shards_by_rel: Dict[str, sqlite3.Row] = {}
        for row in conn.execute(
            "SELECT shard_relpath, split, channel_bucket, n_rows, size_bytes, payload_sha256, "
            "manifest_relpath, manifest_size, manifest_sha256, generation, state FROM shards"
        ).fetchall():
            shards_by_rel[str(row["shard_relpath"])] = row

        train_rows: List[Dict[str, Any]] = []
        val_rows: List[Dict[str, Any]] = []
        seen_paths: Set[str] = set()
        train_windows = 0
        val_windows = 0
        train_generations: Set[int] = set()
        for raw in index_rows:
            if not isinstance(raw, dict):
                raise FreezeError("snapshot shard_index row must be an object")
            rel = _safe_relpath(raw.get("shard_relpath"), "shard_index.shard_relpath")
            mrel = _safe_relpath(raw.get("manifest_relpath"), "shard_index.manifest_relpath")
            if rel == mrel:
                raise FreezeError(f"shard payload and manifest paths collide: {rel}")
            for path in (rel, mrel):
                if path in global_names:
                    raise FreezeError(f"shard path collides with global metadata: {path}")
                if path in seen_paths:
                    raise FreezeError(f"duplicate snapshot shard path: {path}")
                seen_paths.add(path)
            split = raw.get("split")
            if isinstance(split, bool) or not isinstance(split, int) or split not in (0, 1):
                raise FreezeError(f"unsupported snapshot split for {rel}: {split!r}")
            bucket = _nonnegative_int(raw.get("channel_bucket"), f"{rel}.channel_bucket")
            n_rows = _positive_int(raw.get("n_rows"), f"{rel}.n_rows")
            size_bytes = _positive_int(raw.get("size_bytes"), f"{rel}.size_bytes")
            manifest_size = _positive_int(raw.get("manifest_size"), f"{rel}.manifest_size")
            generation = raw.get("generation")
            if isinstance(generation, bool) or not isinstance(generation, int):
                raise FreezeError(f"invalid generation for {rel}: {generation!r}")
            if split == 0 and generation < 0:
                raise FreezeError(f"train shard has negative generation: {rel}")
            payload_sha = raw.get("payload_sha256")
            manifest_sha = raw.get("manifest_sha256")
            if not isinstance(payload_sha, str) or not payload_sha:
                raise FreezeError(f"missing payload_sha256 for {rel}")
            if not isinstance(manifest_sha, str) or not manifest_sha:
                raise FreezeError(f"missing manifest_sha256 for {rel}")

            db_row = shards_by_rel.get(rel)
            if db_row is None:
                raise FreezeError(f"missing source admission row for shard {rel}")
            checks = (
                ("split", int(db_row["split"]), split),
                ("channel_bucket", int(db_row["channel_bucket"]), bucket),
                ("n_rows", int(db_row["n_rows"]), n_rows),
                ("size_bytes", int(db_row["size_bytes"]), size_bytes),
                ("payload_sha256", str(db_row["payload_sha256"]), payload_sha),
                ("manifest_relpath", str(db_row["manifest_relpath"]), mrel),
                ("manifest_size", int(db_row["manifest_size"]), manifest_size),
                ("manifest_sha256", str(db_row["manifest_sha256"]), manifest_sha),
                ("generation", int(db_row["generation"]), generation),
            )
            for field, db_value, index_value in checks:
                if db_value != index_value:
                    raise FreezeError(
                        f"source admission {field} mismatch for {rel}: DB={db_value!r} index={index_value!r}"
                    )

            payload_path, payload_st = _require_regular_under(
                snapshot_dir, rel, f"snapshot payload {rel}"
            )
            manifest_path, manifest_st = _require_regular_under(
                snapshot_dir, mrel, f"snapshot manifest {mrel}"
            )
            if payload_st.st_size != size_bytes:
                raise FreezeError(
                    f"snapshot payload size mismatch for {rel}: index={size_bytes} disk={payload_st.st_size}"
                )
            if manifest_st.st_size != manifest_size:
                raise FreezeError(
                    f"snapshot manifest size mismatch for {mrel}: index={manifest_size} disk={manifest_st.st_size}"
                )
            if payload_st.st_dev != target_dev or manifest_st.st_dev != target_dev:
                raise FreezeError(
                    f"cross-device freeze refused: snapshot files for {rel} are on another device"
                )

            row = dict(raw)
            row["shard_relpath"] = rel
            row["manifest_relpath"] = mrel
            row["split"] = split
            row["channel_bucket"] = bucket
            row["n_rows"] = n_rows
            row["size_bytes"] = size_bytes
            row["manifest_size"] = manifest_size
            row["generation"] = generation
            row["payload_sha256"] = payload_sha
            row["manifest_sha256"] = manifest_sha
            if split == 0:
                train_rows.append(row)
                train_windows += n_rows
                train_generations.add(generation)
            else:
                val_rows.append(row)
                val_windows += n_rows
        if not train_rows:
            raise FreezeError("snapshot contains no training shards")
        if not val_rows:
            raise FreezeError("snapshot contains no validation shards")

        val_hashes = {
            row["shard_relpath"]: [row["payload_sha256"], row["manifest_sha256"]]
            for row in val_rows
        }
        if val_hashes != panel["shard_hashes"]:
            raise FreezeError("validation panel shard hashes differ from snapshot index")
        if len(panel["window_ids"]) != val_windows:
            raise FreezeError(
                f"validation panel window count {len(panel['window_ids'])} != val shard rows {val_windows}"
            )
        if pin_rels != {row["shard_relpath"] for row in index_rows}:
            raise FreezeError("snapshot pin shard membership differs from snapshot index")

        counts = meta.get("counts")
        if not isinstance(counts, dict):
            raise FreezeError("snapshot build_meta lacks counts object")
        if int(counts.get("windows", -1)) != train_windows + val_windows:
            raise FreezeError("snapshot build_meta window count differs from shard index")
        if int(counts.get("shards", -1)) != len(index_rows):
            raise FreezeError("snapshot build_meta shard count differs from shard index")
        by_split = counts.get("by_split")
        if isinstance(by_split, dict):
            if int(by_split.get("train", -1)) != train_windows or int(by_split.get("val", -1)) != val_windows:
                raise FreezeError("snapshot build_meta by_split counts differ from shard index")

        train_valid_tokens = 0
        for gen in sorted(train_generations):
            meta_row = metadata_rows.get(gen)
            if meta_row is None:
                raise FreezeError(f"source cache lacks metadata for train generation {gen}")
            try:
                cfg = json.loads(meta_row["config_json"] or "{}")
            except ValueError as exc:
                raise FreezeError(f"malformed source metadata config for generation {gen}") from exc
            if not isinstance(cfg, dict):
                raise FreezeError(f"source metadata config for generation {gen} must be an object")
            value = cfg.get("valid_tokens", 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FreezeError(f"invalid valid_tokens for source generation {gen}")
            train_valid_tokens += value
        val_valid_tokens = val_meta_config.get("valid_tokens", 0)
        if isinstance(val_valid_tokens, bool) or not isinstance(val_valid_tokens, int) or val_valid_tokens < 0:
            raise FreezeError("invalid valid_tokens in source validation metadata")

        return {
            "cache_dir": cache_dir,
            "output_dir": output_dir,
            "target_dev": target_dev,
            "checkpoint": checkpoint,
            "snapshot_dir": snapshot_dir,
            "pin_id": pin_id,
            "pin_generation": pin_generation,
            "snapshot_sha256": snapshot_sha,
            "meta": meta,
            "meta_bytes": meta_bytes,
            "meta_raw_sha256": _sha256_bytes(meta_bytes),
            "fmt": fmt,
            "index_rows": index_rows,
            "train_rows": train_rows,
            "val_rows": val_rows,
            "splits": splits,
            "splits_bytes": splits_bytes,
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "train_windows": train_windows,
            "val_windows": val_windows,
            "train_shards": len(train_rows),
            "val_shards": len(val_rows),
            "panel": panel,
            "source_panel_digest": source_panel_digest,
            "governance": governance,
            "identity_registry": identity_registry,
            "require_all": require_all,
            "source_campaign": source_campaign,
            "preprocess_fingerprint": fp,
            "base_config": base,
            "train_valid_tokens": train_valid_tokens,
            "val_valid_tokens": val_valid_tokens,
            "global_names": global_names,
        }
    finally:
        conn.close()


def _populate_frozen_corpus(source: Mapping[str, Any], corpus: Path) -> Dict[Tuple[int, int], int]:
    """Copy global metadata and hardlink immutable payloads/manifests."""
    snapshot_dir = source["snapshot_dir"]
    meta = source["meta"]
    corpus.mkdir(parents=True, exist_ok=False)

    # build_meta is copied verbatim (not hardlinked) so source deletion cannot
    # affect the frozen corpus metadata.
    (corpus / "build_meta.json").write_bytes(source["meta_bytes"])

    splits_dst = corpus / meta["splits_file"]
    splits_dst.parent.mkdir(parents=True, exist_ok=True)
    splits_dst.write_bytes(source["splits_bytes"])
    if _sha256_bytes(source["splits_bytes"]) != meta["splits_sha256"]:
        raise FreezeError("snapshot splits.json SHA-256 mismatch")

    for key, rel in (
        ("shard_index", meta["shard_index_file"]),
        ("recordings", meta["recordings_file"]),
    ):
        _copy_file_hashed(
            snapshot_dir / rel,
            corpus / rel,
            str(meta[key + "_sha256"]),
            root=snapshot_dir,
            what=f"snapshot {key}",
        )

    pinned: Dict[Tuple[int, int], int] = {}
    for row in source["index_rows"]:
        for rel, expected_size in (
            (row["shard_relpath"], int(row["size_bytes"])),
            (row["manifest_relpath"], int(row["manifest_size"])),
        ):
            src = snapshot_dir / rel
            dst = corpus / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(dst):
                raise FreezeError(f"duplicate frozen corpus path: {rel}")
            st = _require_regular(src, f"snapshot file {rel}")
            if st.st_size != expected_size:
                raise FreezeError(f"snapshot file size changed for {rel}")
            if st.st_dev != source["target_dev"]:
                raise FreezeError(f"cross-device hardlink refused for {rel}")
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    raise FreezeError(
                        f"cross-device hardlink refused for {rel}; copy fallback is forbidden"
                    ) from exc
                raise FreezeError(f"hardlink failed for {rel}: {exc}") from exc
            dst_st = os.lstat(dst)
            if (dst_st.st_dev, dst_st.st_ino) != (st.st_dev, st.st_ino):
                raise FreezeError(f"hardlink inode mismatch for {rel}")
            pinned[(st.st_dev, st.st_ino)] = st.st_size
    return pinned


def _prepare_private_metadata(source: Mapping[str, Any], corpus: Path) -> Dict[str, Any]:
    meta = source["meta"]
    fmt = source["fmt"]
    recordings = _read_table(corpus / meta["recordings_file"], fmt)
    if not isinstance(recordings, list) or not recordings:
        raise FreezeError("snapshot recordings table is empty")
    expected_count = meta.get("counts", {}).get("recordings")
    if expected_count is not None and int(expected_count) != len(recordings):
        raise FreezeError("snapshot build_meta recording count differs from recordings table")

    identity = source["identity_registry"]
    train_set = set(source["train_subjects"])
    val_set = set(source["val_subjects"])
    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()
    used_datasets: Set[str] = set()
    used_subjects: Set[str] = set()
    max_recording_id = -1
    for rec in recordings:
        if not isinstance(rec, dict):
            raise FreezeError("snapshot recording row must be an object")
        rid = rec.get("recording_id")
        if isinstance(rid, bool) or not isinstance(rid, int) or rid < 0:
            raise FreezeError("snapshot recording has invalid recording_id")
        if rid in seen_ids:
            raise FreezeError(f"duplicate snapshot recording_id {rid}")
        seen_ids.add(rid)
        max_recording_id = max(max_recording_id, rid)
        ds = rec.get("dataset_id")
        subj = rec.get("canonical_subject_id")
        if not isinstance(ds, str) or not ds:
            raise FreezeError(f"recording {rid} lacks dataset_id")
        if not isinstance(subj, str) or not subj:
            raise FreezeError(f"recording {rid} lacks canonical_subject_id")
        used_datasets.add(ds)
        used_subjects.add(subj)
        if ds not in identity["dataset"]:
            raise FreezeError(f"recording {rid} dataset_id {ds!r} missing from identity_registry")
        if subj not in identity["subject"]:
            raise FreezeError(f"recording {rid} subject {subj!r} missing from identity_registry")
        if rec.get("dataset_index") is not None and int(rec["dataset_index"]) != identity["dataset"][ds]:
            raise FreezeError(f"recording {rid} dataset_index differs from identity_registry")
        if rec.get("subject_index") is not None and int(rec["subject_index"]) != identity["subject"][subj]:
            raise FreezeError(f"recording {rid} subject_index differs from identity_registry")
        if subj in train_set and subj in val_set:
            raise FreezeError(f"recording {rid} subject appears in both splits")
        if subj in train_set:
            expected_split = 0
            train_recs.append(rec)
        elif subj in val_set:
            expected_split = 1
            val_recs.append(rec)
        else:
            raise FreezeError(f"recording {rid} subject {subj!r} missing from splits")
        if rec.get("split") is not None and int(rec["split"]) != expected_split:
            raise FreezeError(f"recording {rid} split field disagrees with subject membership")
    if not train_recs:
        raise FreezeError("snapshot contains no train recordings")
    if not val_recs:
        raise FreezeError("snapshot contains no validation recordings")
    if set(identity["dataset"]) != used_datasets or set(identity["subject"]) != used_subjects:
        raise FreezeError("identity_registry differs from snapshot recordings")

    base = dict(source["base_config"])
    fp = source["preprocess_fingerprint"]
    train_config = {
        **base,
        "preprocess_fingerprint": fp,
        "valid_tokens": int(source["train_valid_tokens"]),
    }
    val_config = {
        **base,
        "preprocess_fingerprint": fp,
        "valid_tokens": int(source["val_valid_tokens"]),
    }
    return {
        "train_recordings": train_recs,
        "val_recordings": val_recs,
        "train_config": train_config,
        "val_config": val_config,
        "max_recording_id": max_recording_id,
    }


def _scan_db_for_stage_path(cache: ShardCache, stage: Path) -> None:
    needles = {str(stage), str(stage.resolve())}
    tables = [
        str(row[0])
        for row in cache.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    for table in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        for row in cache.db.execute(f"SELECT * FROM {quoted}").fetchall():
            for value in row:
                if isinstance(value, str) and any(needle in value for needle in needles):
                    raise FreezeError(
                        f"staging absolute path leaked into private cache DB table {table}; "
                        "relocation would be unsafe"
                    )


def _verify_private_cache(
    cache: ShardCache,
    source: Mapping[str, Any],
    new_panel: Mapping[str, Any],
    new_campaign: str,
    stage: Path,
) -> Dict[str, Any]:
    view = cache.root_dir / "view"
    published_meta = verify_shard_corpus(view, deep=False)
    if int(published_meta.get("generation", -1)) != 0:
        raise FreezeError("private cache view generation is not 0")
    if published_meta.get("campaign_id") != new_campaign:
        raise FreezeError("private cache view campaign_id mismatch")
    if published_meta.get("validation_panel_sha256") != new_panel["validation_panel_sha256"]:
        raise FreezeError("private cache view validation panel digest mismatch")
    if published_meta.get("identity_registry") != source["identity_registry"]:
        raise FreezeError("private cache view identity_registry differs from donor")
    if published_meta.get("preprocess_fingerprint") != source["preprocess_fingerprint"]:
        raise FreezeError("private cache view preprocess_fingerprint differs from donor")

    rows = cache.resident_rows()
    published_digest = cache.validation_panel_hash(rows, source["val_subjects"])
    if published_digest != new_panel["validation_panel_sha256"]:
        raise FreezeError("published validation panel membership hash mismatch")

    view_index = _read_table(
        view / published_meta["shard_index_file"], published_meta["manifest_format"]
    )
    source_by_rel = {row["shard_relpath"]: row for row in source["index_rows"]}
    if {row["shard_relpath"] for row in view_index} != set(source_by_rel):
        raise FreezeError("private cache view shard membership differs from donor")
    train_windows = val_windows = 0
    for row in view_index:
        rel = str(row["shard_relpath"])
        src_row = source_by_rel[rel]
        split = int(row["split"])
        expected_gen = 0 if split == 0 else -1
        if int(row["generation"]) != expected_gen:
            raise FreezeError(f"private cache view generation remap failed for {rel}")
        if str(row["payload_sha256"]) != str(src_row["payload_sha256"]):
            raise FreezeError(f"private cache view payload hash changed for {rel}")
        if str(row["manifest_sha256"]) != str(src_row["manifest_sha256"]):
            raise FreezeError(f"private cache view manifest hash changed for {rel}")
        if split == 0:
            train_windows += int(row["n_rows"])
        else:
            val_windows += int(row["n_rows"])
    if train_windows != source["train_windows"] or val_windows != source["val_windows"]:
        raise FreezeError("private cache view window counts differ from donor")

    link = cache.root_dir / "view"
    if not os.path.islink(link):
        raise FreezeError("private cache view is not a symlink")
    target = os.readlink(link)
    if os.path.isabs(target) or target != "view_gen0":
        raise FreezeError(f"private cache view symlink is not relative view_gen0: {target!r}")
    if not (cache.root_dir / target).is_dir():
        raise FreezeError("private cache view symlink target missing")

    if int(cache.db.execute("SELECT COUNT(*) FROM snapshot_pins").fetchone()[0]) != 0:
        raise FreezeError("private cache unexpectedly contains snapshot pins")
    if int(cache.db.execute("SELECT COUNT(*) FROM publication_journal").fetchone()[0]) != 0:
        raise FreezeError("private cache publication journal is not empty")
    if cache.current_generation != 0:
        raise FreezeError("private cache current_generation is not 0")
    if cache.db.execute("SELECT 1 FROM cache_meta WHERE key='validation_required'").fetchone() is None:
        raise FreezeError("private cache validation_required is missing")

    _scan_db_for_stage_path(cache, stage)
    stage_needles = {str(stage), str(stage.resolve())}
    for path in (
        view / "build_meta.json",
        view / published_meta["splits_file"],
        cache.root_dir / "producer_status.json",
        cache.root_dir / "producer_state.json",
    ):
        text = path.read_text(encoding="utf-8")
        if any(needle in text for needle in stage_needles):
            raise FreezeError(f"staging absolute path leaked into {path.name}")

    if cache.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise FreezeError("private cache SQLite integrity_check failed")
    return published_meta


def _build_private_cache(
    source: Mapping[str, Any],
    metadata: Mapping[str, Any],
    stage: Path,
    disk_reserve_bytes: int,
) -> Dict[str, Any]:
    cache_root = stage / "cache"
    cache = ShardCache(
        cache_root,
        quota_bytes=PRIVATE_QUOTA_BYTES,
        verify_hashes=False,
        install_mode="link",
        append_only=True,
        disk_reserve_bytes=disk_reserve_bytes,
    )
    try:
        new_campaign = str(
            cache.db.execute(
                "SELECT value FROM cache_meta WHERE key='campaign_id'"
            ).fetchone()[0]
        )
        if not new_campaign:
            raise FreezeError("private cache failed to generate campaign_id")
        cache.set_governance(source["governance"])

        registry = IdAllocator(
            db=cache.db,
            recording_id=int(metadata["max_recording_id"]) + 1,
            window_uid=int(source["meta"]["counts"]["windows"]),
        )
        identity_rows = []
        for kind in ("dataset", "subject"):
            for uid, idx in source["identity_registry"][kind].items():
                identity_rows.append((kind, str(uid), int(idx)))
        with cache.db:
            cache.db.executemany(
                "INSERT INTO identities(kind, uid, idx) VALUES (?, ?, ?)", identity_rows
            )

        corpus = stage / "corpus"
        for row in source["index_rows"]:
            split = int(row["split"])
            admit_row = dict(row)
            admit_row["generation"] = 0 if split == 0 else VAL_METADATA_GENERATION
            result = cache.admit(
                admit_row,
                corpus / row["shard_relpath"],
                corpus / row["manifest_relpath"],
            )
            if result.hash_performed:
                raise FreezeError("private cache admission unexpectedly hashed a payload")

        val_rels = [row["shard_relpath"] for row in source["val_rows"]]
        train_rels = [row["shard_relpath"] for row in source["train_rows"]]
        cache.register_metadata(
            VAL_METADATA_GENERATION,
            metadata["val_recordings"],
            source["val_subjects"],
            metadata["val_config"],
            shard_relpaths=val_rels,
        )
        cache.register_metadata(
            0,
            metadata["train_recordings"],
            source["train_subjects"],
            metadata["train_config"],
            shard_relpaths=train_rels,
        )

        new_panel = dict(source["panel"])
        new_panel["campaign"] = new_campaign
        new_panel["validation_panel_sha256"] = ShardCache.panel_digest(new_panel)
        policy = json.dumps(
            [new_campaign, sorted(source["panel"]["dataset_ids"]), bool(source["require_all"])]
        )
        with cache.db:
            cache.db.execute(
                "INSERT OR REPLACE INTO cache_meta(key, value) VALUES ('validation_panel', ?)",
                (json.dumps(new_panel, sort_keys=True),),
            )
            cache.db.execute(
                "INSERT OR REPLACE INTO cache_meta(key, value) VALUES ('validation_required', ?)",
                (policy,),
            )

        cache.advance_generation(0)
        now = time.time()
        status = {
            "state": "finished",
            "finished": True,
            "generation": 0,
            "heartbeat_at": now,
            "last_progress_at": now,
            "metrics": {},
        }
        for name in ("producer_status.json", "producer_state.json"):
            _write_json_atomic(cache_root / name, status)

        published_meta = _verify_private_cache(cache, source, new_panel, new_campaign, stage)
        try:
            cache.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        return {
            "new_campaign": new_campaign,
            "new_panel": new_panel,
            "published_meta": published_meta,
        }
    finally:
        cache.close()


def _retained_bytes(stage: Path) -> int:
    seen: Dict[Tuple[int, int], int] = {}
    for root in (stage / "corpus", stage / "cache", stage / "staging"):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            try:
                st = os.lstat(path)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                seen[(st.st_dev, st.st_ino)] = st.st_size
    return int(sum(seen.values()))


# ---------------------------------------------------------------------------
# public API / CLI


def freeze_training_cache(
    primary_cache_dir: Path | str,
    primary_output_dir: Path | str,
    target_root: Path | str,
    *,
    disk_reserve_bytes: int = DEFAULT_DISK_RESERVE_BYTES,
) -> Dict[str, Any]:
    """Prepare an independent frozen corpus and sealed private cache.

    Returns the ``prepared.json`` payload written at ``target_root/prepared.json``.
    """
    if isinstance(disk_reserve_bytes, bool) or not isinstance(disk_reserve_bytes, int) or disk_reserve_bytes < 0:
        raise ValueError("disk_reserve_bytes must be a non-negative integer")

    cache_dir = Path(primary_cache_dir).expanduser().resolve(strict=True)
    output_dir = Path(primary_output_dir).expanduser().resolve(strict=True)
    if not cache_dir.is_dir():
        raise FreezeError(f"primary cache dir is not a directory: {cache_dir}")
    if not output_dir.is_dir():
        raise FreezeError(f"primary output dir is not a directory: {output_dir}")

    target_raw = Path(target_root).expanduser()
    if os.path.lexists(target_raw):
        raise FileExistsError(f"target root already exists: {target_raw}")
    target_parent = target_raw.parent.resolve(strict=True)
    if not target_parent.is_dir():
        raise FreezeError(f"target root parent is not a directory: {target_parent}")
    target_name = target_raw.name
    if not target_name or target_name in (".", ".."):
        raise ValueError(f"invalid target root name: {target_raw}")
    target = target_parent / target_name

    for label, primary in (("primary cache", cache_dir), ("primary output", output_dir)):
        if target == primary or target.is_relative_to(primary) or primary.is_relative_to(target):
            raise ValueError(f"target root overlaps {label}: {target} vs {primary}")

    required_free = int(disk_reserve_bytes) + METADATA_SAFETY_OVERHEAD_BYTES
    free_bytes = shutil.disk_usage(target_parent).free
    if free_bytes < required_free:
        raise FreezeError(
            f"insufficient free space at {target_parent}: {free_bytes} < "
            f"disk_reserve {disk_reserve_bytes} + metadata overhead {METADATA_SAFETY_OVERHEAD_BYTES}"
        )

    target_dev = _device(target_parent)
    if _device(cache_dir) != target_dev:
        raise FreezeError(
            "cross-device freeze refused: primary cache and target root are on different devices"
        )

    lock_path = cache_dir / "mutation.lock"
    db_path = cache_dir / "cache_state.db"
    _require_regular(lock_path, "source mutation.lock")
    _require_regular(db_path, "source cache_state.db")

    stage: Optional[Path] = None
    try:
        with open(lock_path, "rb") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
            try:
                source = _inspect_source_locked(cache_dir, output_dir, db_path, target_dev)
                stage = Path(
                    tempfile.mkdtemp(prefix=f".{target_name}.freeze-", dir=str(target_parent))
                )
                if _device(stage) != target_dev:
                    raise FreezeError("staging directory is on a different device than target root")
                pinned = _populate_frozen_corpus(source, stage / "corpus")
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

        # Source lock is released: payload/manifest inodes are anchored in
        # stage/corpus and all remaining work is private to the staging tree.
        (stage / "staging").mkdir()
        metadata = _prepare_private_metadata(source, stage / "corpus")
        built = _build_private_cache(source, metadata, stage, int(disk_reserve_bytes))
        new_panel = built["new_panel"]
        new_campaign = built["new_campaign"]

        pinned_bytes = int(sum(pinned.values()))
        retained_bytes = _retained_bytes(stage)
        prepared = {
            "format_version": 1,
            "created_at": time.time(),
            "source_checkpoint_step": int(source["checkpoint"]["step"]),
            "source_checkpoint_name": source["checkpoint"]["name"],
            "source_checkpoint_config_fingerprint": source["checkpoint"]["config_fingerprint"],
            "source_checkpoint_manifest_sha256": source["checkpoint"]["manifest_sha256"],
            "source_checkpoint_trainer_state_sha256": source["checkpoint"]["trainer_state_sha256"],
            "source_snapshot_pin_id": source["pin_id"],
            "source_snapshot_generation": int(source["pin_generation"]),
            "source_snapshot_sha256": source["snapshot_sha256"],
            "source_snapshot_build_meta_sha256": source["meta_raw_sha256"],
            "source_validation_panel_sha256": source["source_panel_digest"],
            "source_validation_panel_campaign": source["panel"]["campaign"],
            "validation_panel_sha256": new_panel["validation_panel_sha256"],
            "validation_panel_campaign": new_campaign,
            "campaign_id": new_campaign,
            "unique_windows": int(source["train_windows"] + source["val_windows"]),
            "train_windows": int(source["train_windows"]),
            "val_windows": int(source["val_windows"]),
            "train_shards": int(source["train_shards"]),
            "val_shards": int(source["val_shards"]),
            "train_recordings": len(metadata["train_recordings"]),
            "val_recordings": len(metadata["val_recordings"]),
            "validation_subjects": len(source["val_subjects"]),
            "validation_window_ids": len(source["panel"]["window_ids"]),
            "validation_shards": len(source["panel"]["shard_hashes"]),
            "retained_bytes": int(retained_bytes),
            "physically_pinned_bytes": int(pinned_bytes),
            "metadata_bytes": int(retained_bytes - pinned_bytes),
            "no_copy": True,
            "no_rehash": True,
            "corpus_relpath": "corpus",
            "cache_relpath": "cache",
            "staging_relpath": "staging",
            "view_relpath": "cache/view",
            "corpus_dir": "corpus",
            "cache_dir": "cache",
            "staging_dir": "staging",
        }
        _write_json_atomic(stage / "prepared.json", prepared)
        if os.path.lexists(target):
            raise FileExistsError(f"target root appeared during freeze: {target}")
        os.rename(stage, target)
        stage = None
        return prepared
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-cache-dir", required=True, type=Path)
    parser.add_argument("--primary-output-dir", required=True, type=Path)
    parser.add_argument("--target-root", required=True, type=Path)
    parser.add_argument(
        "--disk-reserve-bytes",
        type=int,
        default=DEFAULT_DISK_RESERVE_BYTES,
    )
    args = parser.parse_args(argv)
    try:
        prepared = freeze_training_cache(
            args.primary_cache_dir,
            args.primary_output_dir,
            args.target_root,
            disk_reserve_bytes=args.disk_reserve_bytes,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"freeze_training_cache: error: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "target_root": str(args.target_root),
                "prepared": str(Path(args.target_root) / "prepared.json"),
                "campaign_id": prepared["campaign_id"],
                "unique_windows": prepared["unique_windows"],
                "retained_bytes": prepared["retained_bytes"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
