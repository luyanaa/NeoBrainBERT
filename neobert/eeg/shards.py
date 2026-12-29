"""Offline sharded EEG corpus writer, verifier, memmap dataset & bucket sampler.

Implements the Layer 2 storage contract defined in ``EEG-Datasets.md`` Section F,
format version ``layer2_v2`` — the two-level, generation-aware layout that the
rolling shard cache (streaming pretraining) builds on:

- **Channel-bucketed flat binary shards, physically separated by split**
  (``shards/{train,val}/B{0..3}_NNNNN.bin``): 64-byte aligned ``int16`` arrays
  of shape ``(C, window_samples)`` with recording-level microvolt scale
  (``max_abs_uv / 32767.0``).  Shards are **immutable once sealed**: a shard is
  sealed (payload hashed, per-shard manifest written, memory released) the
  moment it rotates, so a cache layer can move or evict it without waiting for
  the writer to finish the corpus.
- **Two-level manifest**: per-shard window manifests
  (``manifests/{train,val}/B{0..3}_NNNNN.parquet``) plus a global
  ``shard_index.parquet`` carrying ``n_rows``, ``size_bytes``,
  ``payload_sha256``, ``manifest_sha256`` and a ``generation`` column.  Readers
  can enumerate the corpus — and a cache can reason about residency — without
  loading millions of window rows.  ``recordings.parquet``, ``splits.json``
  and ``build_meta.json`` remain corpus-global.
- **Generations**: every shard belongs to a generation (0 for offline corpora).
  ``ShardedEEGDataset`` can filter by generation, which is the hook the
  streaming sampler uses to scope a sampling cycle; generation-boundary
  retirement means a shard never disappears mid-cycle, so training needs no
  pin/refcount machinery.
- **Cheap structural verification** (:func:`verify_shard_corpus` with
  ``deep=False``): index/manifest sizes and hashes of the small global files
  only — no re-hashing of the payload at every training restart.  ``deep=True``
  re-hashes every shard payload and per-shard manifest for forensic audits.
- **Anti-leakage governance**: rejects frozen held-out datasets and held-out
  patient IDs from the ``train`` split and asserts zero subject overlap between
  ``train`` and ``val`` at finalization and load time.
- **Columnar worker-safe dataset** (:class:`ShardedEEGDataset`): window metadata
  is stored in contiguous NumPy columns (copy-on-write friendly for forked
  DataLoader workers) rather than Python row dicts; outputs the exact
  ``{"patches", "coords", "valid", "subject_id", "dataset_id"}`` dict expected
  by :class:`neobert.eeg.data.EEGCollator` and :class:`neobert.eeg.trainer.EEGTrainer`.
- **DeepSpeed-synchronized bucket sampler with lazy batch emission**
  (:class:`DistributedChannelBucketSampler`): keeps every rank on the same
  channel bucket ``B0..B3`` at each global step, enforces per-subject window
  caps and temperature-scaled dataset balancing (``N_d^alpha``), supports exact
  deterministic mid-epoch resume via ``set_epoch`` / ``set_step_offset``, and
  stores only int32 index pools + ``(bucket, start, end)`` batch metas instead
  of materializing every batch as Python lists (which cost tens of GB of RAM
  per rank at 100M-window scale).
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from . import shardcodec
from .data import EEGAugment, EEGCollator, canonicalize_coords, coords_from_names, resolve_pin_memory
from .preprocess import (
    CHANNEL_BUCKET_PAD_TARGETS,
    DEFAULT_HELD_OUT_DATASETS,
    DEVICE_TO_ID,
    DEVICES,
    ID_TO_DEVICE,
    ID_TO_REFERENCE,
    REFERENCE_TO_ID,
    PreprocessConfig,
    WindowQCResult,
    channel_bucket_id,
    pack_valid_mask,
    preprocess_and_qc,
    unpack_valid_mask,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _HAS_PYARROW = True
except ImportError:  # pragma: no cover - optional fallback
    pa = None
    pq = None
    _HAS_PYARROW = False

logger = logging.getLogger(__name__)

__all__ = [
    "SPLIT_TO_ID",
    "ID_TO_SPLIT",
    "LAYER2_VERSION",
    "ShardWriter",
    "verify_shard_corpus",
    "ShardedEEGDataset",
    "DistributedChannelBucketSampler",
    "build_sharded_dataloader",
]

SPLIT_TO_ID: Dict[str, int] = {"train": 0, "val": 1, "heldout_excluded": 2}
ID_TO_SPLIT: Dict[int, str] = {v: k for k, v in SPLIT_TO_ID.items()}
_ALIGN_BYTES = 64
LAYER2_VERSION = "layer2_v2"
_MASK_BYTES = 64  # packed valid-mask capacity per window (512 channels)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_table(rows: List[Dict[str, Any]], path: Path, fmt: str) -> None:
    if fmt == "parquet":
        if not _HAS_PYARROW:
            raise ImportError("pyarrow is required for parquet manifest format")
        if rows:
            table = pa.Table.from_pylist(rows)
        else:
            table = pa.table({})
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    elif fmt == "jsonl":
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(tmp, path)
    else:
        raise ValueError(f"unsupported manifest format: {fmt!r}")


def _read_table(path: Path, fmt: str) -> List[Dict[str, Any]]:
    if fmt == "parquet":
        if not _HAS_PYARROW:
            raise ImportError("pyarrow is required to read parquet manifests")
        table = pq.read_table(path)
        if table.num_rows == 0:
            return []
        return table.to_pylist()
    if fmt == "jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    raise ValueError(f"unsupported manifest format: {fmt!r}")


class _MemmapLRU:
    """Bounded process-local registry of open shard memmaps.

    One open memmap holds one file descriptor; with thousands of rolling
    shards and several DataLoader workers an unbounded registry exhausts the
    process fd limit.  Evicted entries are dropped, not closed explicitly:
    CPython refcounting closes the underlying mmap as soon as the last view
    is released, and the dataset only ever holds transient views inside
    ``__getitem__`` (the int16 -> float32 conversion copies immediately).
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self._entries: "OrderedDict[str, np.memmap]" = OrderedDict()

    def get(self, key: str, opener) -> np.memmap:
        mm = self._entries.pop(key, None)
        if mm is not None:
            self._entries[key] = mm  # refresh recency
            return mm
        mm = opener()
        self._entries[key] = mm
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
        return mm

    def __len__(self) -> int:
        return len(self._entries)


class IdAllocator:
    """Shared campaign IDs; a recording owns a contiguous range of window UIDs.

    SQLite stores the ordered source-window offsets compactly rather than a
    row per window. A restarted writer can thus recover the exact same range
    before the generation's commit, without relying on the JSON high-water mark.
    """

    def __init__(self, recording_id: int = 0, window_uid: int = 0, *, db=None) -> None:
        import threading

        self._lock = threading.Lock()
        self._recording_id = int(recording_id)
        self._window_uid = int(window_uid)
        self._db = db
        self.identities = {"dataset": {}, "subject": {}}
        if db is not None:
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS identities (
                    kind TEXT, uid TEXT, idx INTEGER NOT NULL,
                    PRIMARY KEY(kind, uid), UNIQUE(kind, idx))""")
                db.execute("""CREATE TABLE IF NOT EXISTS id_cursor (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), rec INTEGER, win INTEGER)""")
                db.execute("""CREATE TABLE IF NOT EXISTS recording_ranges (
                    source_key TEXT PRIMARY KEY, dataset_idx INTEGER, subject_idx INTEGER,
                    recording_id INTEGER UNIQUE, first_uid INTEGER, offsets BLOB NOT NULL)""")
                db.execute("""INSERT INTO id_cursor VALUES(1, ?, ?)
                    ON CONFLICT(singleton) DO UPDATE SET rec=max(rec, excluded.rec),
                    win=max(win, excluded.win)""", (recording_id, window_uid))
                self._recording_id, self._window_uid = db.execute("SELECT rec,win FROM id_cursor").fetchone()
                for kind, uid, idx in db.execute("SELECT kind,uid,idx FROM identities"):
                    self.identities[kind][uid] = idx

    def _index(self, kind, uid):
        mapping = self.identities[kind]
        if uid not in mapping:
            if self._db is None:
                mapping[uid] = len(mapping)
            else:
                self._db.execute("""INSERT OR IGNORE INTO identities
                    SELECT ?,?,coalesce(max(idx)+1,0) FROM identities WHERE kind=?""",
                    (kind, uid, kind))
                mapping[uid] = self._db.execute(
                    "SELECT idx FROM identities WHERE kind=? AND uid=?", (kind, uid)
                ).fetchone()[0]
        return mapping[uid]

    def reserve(self, dataset, subject, windows, *, source_key=None, offsets=None):
        """Allocate a range or recover a previously interrupted reservation."""
        import contextlib
        with self._lock, (self._db if self._db is not None else contextlib.nullcontext()):
            ds, sub = self._index("dataset", dataset), self._index("subject", subject)
            if self._db is not None:
                if source_key:
                    import sqlite3
                    encoded = np.asarray(offsets, dtype="<u4").tobytes()
                    old = self._db.execute(
                        "SELECT dataset_idx,subject_idx,recording_id,first_uid,offsets "
                        "FROM recording_ranges WHERE source_key=?", (source_key,)
                    ).fetchone()
                    if old:
                        if (ds, sub, encoded) != (old[0], old[1], old[4]):
                            raise sqlite3.IntegrityError("recording identity or selected window offsets changed")
                        return old[:4]
                self._recording_id, self._window_uid = self._db.execute(
                    "UPDATE id_cursor SET rec=rec+1, win=win+? RETURNING rec,win", (windows,)
                ).fetchone()
                if source_key:
                    self._db.execute("INSERT INTO recording_ranges VALUES(?,?,?,?,?,?)",
                                     (source_key, ds, sub, self._recording_id - 1,
                                      self._window_uid - windows, encoded))
            else:
                self._recording_id += 1
                self._window_uid += windows
            return ds, sub, self._recording_id - 1, self._window_uid - windows

    def snapshot(self) -> Tuple[int, int]:
        """Next unallocated (recording_id, window_uid)."""
        with self._lock:
            return self._recording_id, self._window_uid


class ShardWriter:
    """Write preprocessed EEG windows into immutable split/bucket shards.

    Shard lifecycle: windows are appended to the open shard of their
    ``(split, channel_bucket)`` until ``max_shard_bytes`` would be exceeded,
    at which point the shard is **sealed** — the file is closed, its SHA-256
    is computed, its per-shard manifest is written atomically, and the rows
    are dropped from memory.  Sealing is irreversible: nothing ever appends
    to a sealed shard, which is what makes generation-boundary eviction safe
    for the streaming cache.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        config: Optional[PreprocessConfig] = None,
        max_shard_bytes: int = 2 * 1024**3,
        shard_target_hours: Optional[float] = None,
        manifest_format: Optional[str] = None,
        heldout_datasets: Optional[AbstractSet[str]] = None,
        heldout_subject_ids: Optional[AbstractSet[str]] = None,
        skip_heldout: bool = False,
        generation: int = 0,
        recording_id_start: int = 0,
        window_uid_start: int = 0,
        shard_index_start: Optional[Mapping[Tuple[int, int], int]] = None,
        on_shard_sealed: Optional[Any] = None,
        id_allocator: Optional[IdAllocator] = None,
        compression: str = "none",
        compression_level: int = 3,
        delta_encode: bool = False,
        shuffle_encode: bool = False,
        block_target_bytes: int = 256 * 1024,
        governance_fingerprint: Optional[str] = None,
    ) -> None:
        if max_shard_bytes < _ALIGN_BYTES:
            raise ValueError("max_shard_bytes must be >= 64")
        compression = str(compression).lower()
        if compression not in ("none", "zstd", "zlib"):
            raise ValueError("compression must be 'none', 'zstd' or 'zlib'")
        self.compression = compression
        self._codec_id = shardcodec.resolve_codec(compression) if compression != "none" else 0
        self._compression_level = int(compression_level)
        self._delta_encode = bool(delta_encode)
        self._shuffle_encode = bool(shuffle_encode)
        if block_target_bytes < 4096:
            raise ValueError("block_target_bytes must be >= 4096")
        self.block_target_bytes = int(block_target_bytes)
        if generation < 0:
            raise ValueError("generation must be >= 0")
        self.root_dir = Path(root_dir)
        self.shards_dir = self.root_dir / "shards"
        self.manifests_dir = self.root_dir / "manifests"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PreprocessConfig()
        self.max_shard_bytes = int(max_shard_bytes)
        self.shard_target_hours = (
            None if shard_target_hours is None else float(shard_target_hours)
        )
        if self.shard_target_hours is not None and self.shard_target_hours <= 0:
            raise ValueError("shard_target_hours must be positive")
        self.generation = int(generation)

        if manifest_format is None:
            manifest_format = "parquet" if _HAS_PYARROW else "jsonl"
        if manifest_format not in ("parquet", "jsonl"):
            raise ValueError("manifest_format must be 'parquet' or 'jsonl'")
        if manifest_format == "parquet" and not _HAS_PYARROW:
            raise ImportError("pyarrow is required when manifest_format='parquet'")
        self.manifest_format = manifest_format
        self._ext = "parquet" if manifest_format == "parquet" else "jsonl"

        ds_set = (
            DEFAULT_HELD_OUT_DATASETS
            if heldout_datasets is None
            else heldout_datasets
        )
        self.heldout_datasets = frozenset(d.strip().lower() for d in ds_set)
        self.heldout_subject_ids = frozenset(
            s.strip() for s in (heldout_subject_ids or ())
        )
        self.skip_heldout = bool(skip_heldout)
        self.governance_fingerprint = (
            None if governance_fingerprint is None else str(governance_fingerprint)
        )

        # Keyed by (split_id, bucket): open shard state.
        self._shard_handles: Dict[Tuple[int, int], Any] = {}
        self._shard_indices: Dict[Tuple[int, int], int] = defaultdict(int)
        if shard_index_start:
            for raw_key, start in shard_index_start.items():
                split_id, bucket = raw_key
                if int(split_id) not in ID_TO_SPLIT or not 0 <= int(bucket) <= 3:
                    raise ValueError(f"invalid shard index key: {raw_key!r}")
                if int(start) < 0:
                    raise ValueError("shard_index_start values must be >= 0")
                self._shard_indices[(int(split_id), int(bucket))] = int(start)
        self._shard_offsets: Dict[Tuple[int, int], int] = defaultdict(int)
        self._shard_relpaths: Dict[Tuple[int, int], str] = {}
        self._pending_rows: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        # Compressed mode: pending windows accumulate in a block buffer until
        # it reaches block_target_bytes raw, then compress+write as one block.
        self._block_buffers: Dict[Tuple[int, int], List[bytes]] = defaultdict(list)
        self._block_raw_bytes: Dict[Tuple[int, int], int] = defaultdict(int)
        self._block_windows: Dict[Tuple[int, int], int] = defaultdict(int)
        self._block_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        self._n_windows_in_shard: Dict[Tuple[int, int], int] = defaultdict(int)
        self._block_index_entries: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = {}

        self._shard_index_rows: List[Dict[str, Any]] = []
        self._recordings: List[Dict[str, Any]] = []
        self._indices = id_allocator or IdAllocator()
        self._train_subjects: set[str] = set()
        self._val_subjects: set[str] = set()
        # Ids must be globally unique across generations for the rolling cache
        # to merge recording tables; the producer allocates disjoint ranges by
        # passing nonzero starts.  Offline corpora use the zero defaults.
        self._next_recording_id = int(recording_id_start)
        self._next_window_uid = int(window_uid_start)
        # When shared, allocation goes through the allocator and the local
        # counters become irrelevant (next_* properties reflect it instead).
        self._id_allocator = id_allocator
        # Streaming hook: invoked with the shard_index row dict the moment a
        # shard is sealed (rotation or finalize).  Exceptions propagate — a
        # consumer that must not die mid-generation (the rolling producer)
        # catches inside its own callback.
        self._on_shard_sealed = on_shard_sealed
        # Optional window-selection hook, set post-construction by the
        # streaming producer (see Producer._make_window_selector): receives
        # the time-ordered passing window indices of one record, returns the
        # subset to write, or None for "write everything".
        self._window_selector = None
        self._window_counts: Dict[str, int] = {"train": 0, "val": 0}
        self._bucket_counts: Dict[str, int] = {str(b): 0 for b in range(4)}
        self._finalized = False

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()
        else:
            self._close_handles()

    def _close_handles(self) -> None:
        for handle in self._shard_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._shard_handles.clear()

    def _shard_cap_bytes(self, key: Tuple[int, int]) -> int:
        """Per-(split, bucket) rotation cap.

        With ``shard_target_hours`` the cap is sized to ~that many wall-clock
        hours of the bucket's padded channel count at the target sampling
        rate: cache eviction granularity then tracks consumption time rather
        than an arbitrary byte count.  Buckets mix channel counts within their
        bounds, so the padded target (B0=24, B1=36, B2=64, B3=128) is an upper
        bound — real shards rotate at or before the hour target [INFERENCE].
        """
        if self.shard_target_hours is None:
            return self.max_shard_bytes
        pad_channels = CHANNEL_BUCKET_PAD_TARGETS[key[1]]
        bytes_per_hour = (
            pad_channels * int(round(self.config.target_sfreq)) * 3600 * 2
        )
        cap = int(self.shard_target_hours * bytes_per_hour)
        # A single window must always fit: floor at one window plus alignment.
        min_cap = pad_channels * self.config.window_samples * 2 + _ALIGN_BYTES
        return max(cap, min_cap)

    def _shard_stem(self, split_id: int, bucket: int, index: int) -> str:
        # The generation is part of the path: shard relpaths must be unique
        # across generations, otherwise the rolling cache's immutable-per-name
        # invariant would collide when two generations produce B0_00000.bin.
        return f"{ID_TO_SPLIT[split_id]}/g{self.generation:04d}/B{bucket}_{index:05d}"

    def open_bytes(self) -> int:
        """Bytes already written into shards that are not yet sealed.

        The generation byte cap counts sealed shards only once they are
        admitted; without this the cap overshoots by up to one full shard
        per open bucket (P0-3).  For compressed writers the raw buffered
        bytes are the upper bound — the compressed result is never larger
        by design intent, and counting raw bytes keeps the cap conservative.
        """
        total = sum(int(v) for v in self._shard_offsets.values())
        if self.compression != "none":
            total += sum(int(v) for v in self._block_raw_bytes.values())
        return total

    def _seal_shard(self, key: Tuple[int, int]) -> None:
        """Close the open shard for ``key``, hash it, and write its manifest."""
        if self.compression != "none":
            self._flush_block(key)
        handle = self._shard_handles.pop(key, None)
        if handle is None:
            return
        if self.compression != "none":
            # Compressed shards are self-describing: block index followed by a
            # fixed footer appended after the last compressed block, before
            # the file is closed and hashed.
            entries = self._block_index_entries.pop(key, [])
            index_offset = self._shard_offsets[key]
            index_bytes = shardcodec.pack_index(entries)
            handle.write(index_bytes)
            handle.write(
                shardcodec.pack_footer(
                    self._codec_id,
                    self._delta_encode,
                    len(entries),
                    self._n_windows_in_shard[key],
                    index_offset,
                    len(index_bytes),
                    shuffle=self._shuffle_encode,
                )
            )
        handle.close()
        split_id, bucket = key
        relpath = self._shard_relpaths.pop(key)
        shard_path = self.root_dir / relpath
        rows = self._pending_rows.pop(key, [])
        if not rows:
            # A shard file only exists once its first window was written, so
            # this is unreachable in practice; guard anyway because an empty
            # shard would corrupt the index invariant n_rows >= 1.
            shard_path.unlink(missing_ok=True)
            return

        manifest_relpath = f"manifests/{self._shard_stem(split_id, bucket, self._shard_indices[key])}.{self._ext}"
        manifest_path = self.root_dir / manifest_relpath
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        _write_table(rows, manifest_path, self.manifest_format)

        self._shard_index_rows.append(
            {
                "shard_relpath": relpath,
                "split": split_id,
                "channel_bucket": bucket,
                "n_rows": len(rows),
                "size_bytes": shard_path.stat().st_size,
                "payload_sha256": _sha256_file(shard_path),
                "manifest_relpath": manifest_relpath,
                "manifest_size": manifest_path.stat().st_size,
                "manifest_sha256": _sha256_file(manifest_path),
                "generation": self.generation,
            }
        )
        self._shard_offsets[key] = 0
        self._shard_indices[key] += 1
        self._block_counts[key] = 0
        self._n_windows_in_shard[key] = 0
        if self._on_shard_sealed is not None:
            self._on_shard_sealed(dict(self._shard_index_rows[-1]))

    def _open_or_rotate_shard(
        self, key: Tuple[int, int], needed_bytes: int
    ) -> Tuple[Any, str, int]:
        handle = self._shard_handles.get(key)
        offset = self._shard_offsets[key]
        if handle is not None and offset > 0 and offset + needed_bytes > self._shard_cap_bytes(key):
            self._seal_shard(key)
            handle = None
            offset = 0

        if handle is None:
            split_id, bucket = key
            relpath = f"shards/{self._shard_stem(split_id, bucket, self._shard_indices[key])}.bin"
            path = self.root_dir / relpath
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("wb")
            self._shard_handles[key] = handle
            self._shard_relpaths[key] = relpath
            self._shard_offsets[key] = 0
            offset = 0

        # Enforce 64-byte alignment for clean memmap reads.
        pad = (-offset) % _ALIGN_BYTES
        if pad:
            handle.write(b"\x00" * pad)
            offset += pad
            self._shard_offsets[key] = offset

        return handle, self._shard_relpaths[key], offset

    def _ensure_shard_open(self, key: Tuple[int, int]) -> None:
        """Open the current compressed-shard file for ``key`` if needed."""
        if key in self._shard_handles:
            return
        split_id, bucket = key
        relpath = f"shards/{self._shard_stem(split_id, bucket, self._shard_indices[key])}.bin"
        path = self.root_dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        self._shard_handles[key] = path.open("wb")
        self._shard_relpaths[key] = relpath
        self._shard_offsets[key] = 0

    def _flush_block(self, key: Tuple[int, int]) -> None:
        """Compress and append the pending block of ``key`` to its shard.

        Never rotates: rotation happens at block boundaries in
        :meth:`_rotate_compressed_shard`, before the first window of a new
        block is buffered, so every pending row's ``block_id`` refers to the
        shard currently open.
        """
        n_windows = self._block_windows[key]
        if n_windows == 0:
            return
        raw = b"".join(self._block_buffers[key])
        blob = shardcodec.compress_block(
            raw, self._codec_id, self._compression_level, shuffle=self._shuffle_encode
        )
        self._ensure_shard_open(key)
        handle = self._shard_handles[key]
        offset = self._shard_offsets[key]
        entries = self._block_index_entries.setdefault(key, [])
        entries.append((offset, len(blob), len(raw), n_windows))
        handle.write(blob)
        self._shard_offsets[key] = offset + len(blob)
        self._block_counts[key] += 1
        self._block_buffers[key] = []
        self._block_raw_bytes[key] = 0
        self._block_windows[key] = 0

    def _rotate_compressed_shard(self, key: Tuple[int, int]) -> None:
        """Seal and reopen when the current compressed shard is full.

        Must only be called with an empty block buffer; the capacity check is
        conservative (assumes incompressible blocks) so a sealed shard can
        overshoot its cap by at most one block, mirroring uncompressed
        rotation semantics.
        """
        if self._block_windows[key] != 0:
            raise RuntimeError("rotation requires an empty block buffer")
        if key not in self._shard_handles:
            return
        cap = self._shard_cap_bytes(key)
        if self._shard_offsets[key] + 2 * self.block_target_bytes <= cap:
            return
        self._seal_shard(key)
        self._block_counts[key] = 0
        self._n_windows_in_shard[key] = 0

    def add_record(
        self,
        signal: Optional[Union[np.ndarray, torch.Tensor]],
        channel_names: Sequence[str],
        sfreq: float,
        dataset_id: str,
        subject_id: str,
        session_id: str = "ses-01",
        split: str = "train",
        reference_type: str = "average",
        coords: Optional[Union[np.ndarray, torch.Tensor]] = None,
        canonical_subject_id: Optional[str] = None,
        qc_result: Optional[WindowQCResult] = None,
        device: str = "eeg",
        source_key: Optional[str] = None,
    ) -> int:
        """Preprocess (if needed) and append all QC-passing windows of one record.

        Returns the number of QC-passing windows written.
        """
        if self._finalized:
            raise RuntimeError("ShardWriter has already been finalized")
        if split not in SPLIT_TO_ID:
            raise ValueError(f"split must be one of {tuple(SPLIT_TO_ID)}, got {split!r}")
        if reference_type not in REFERENCE_TO_ID:
            raise ValueError(
                f"reference_type must be one of {tuple(REFERENCE_TO_ID)}, got {reference_type!r}"
            )
        device_clean = str(device).strip().lower()
        if device_clean not in DEVICE_TO_ID:
            raise ValueError(
                f"device must be one of {DEVICES}, got {device_clean!r}"
            )

        ds_clean = str(dataset_id).strip()
        ds_lower = ds_clean.lower()
        subj_clean = str(subject_id).strip()
        canon_subj = (
            str(canonical_subject_id).strip()
            if canonical_subject_id is not None
            else f"{ds_lower}:{subj_clean}"
        )

        # Anti-leakage guard on train split.
        is_heldout = (
            ds_lower in self.heldout_datasets
            or canon_subj in self.heldout_subject_ids
            or subj_clean in self.heldout_subject_ids
        )
        if is_heldout and split == "train":
            if self.skip_heldout:
                return 0
            raise ValueError(
                f"Held-out dataset/subject ({ds_clean!r}, {canon_subj!r}) cannot be "
                "added to split='train'. Use split='heldout_excluded' or skip_heldout=True."
            )

        if split == "heldout_excluded":
            return 0

        if split == "train" and canon_subj in self._val_subjects:
            raise ValueError(
                f"Subject leakage detected: {canon_subj!r} already exists in 'val' split"
            )
        if split == "val" and canon_subj in self._train_subjects:
            raise ValueError(
                f"Subject leakage detected: {canon_subj!r} already exists in 'train' split"
            )

        if qc_result is None:
            if signal is None:
                raise ValueError("either signal or qc_result must be provided")
            qc_result = preprocess_and_qc(
                signal=signal,
                sfreq=sfreq,
                reference_type=reference_type,
                config=self.config,
            )

        n_channels = len(channel_names)
        if qc_result.signal_uv.shape[0] != n_channels:
            raise ValueError("channel_names length must match signal channels")

        # Resolve coordinates BEFORE the budget hook: strict coords failure is
        # a deterministic record rejection, and must happen before any usage
        # budget is charged (P0-1).  Post-selector failures below are all
        # infrastructure-class (disk/sqlite), which kills the producer and
        # rolls the generation's pending usage back wholesale — so charging
        # at selection time is exactly-once consistent.
        n_passing_raw = int(np.nonzero(qc_result.window_pass)[0].size)
        coords_t: Optional[torch.Tensor] = None
        if n_passing_raw > 0:
            if coords is None:
                coords_t = coords_from_names(channel_names, strict=True, normalize=False)
            else:
                coords_t = canonicalize_coords(
                    torch.as_tensor(coords, dtype=torch.float32), normalize=False
                )
                if coords_t.shape[0] != n_channels:
                    raise ValueError("coords channels must match channel_names")

        passing = np.nonzero(qc_result.window_pass)[0]
        if self._window_selector is not None:
            # Budget hook (streaming producer): a callable receiving the time-
            # ordered passing indices plus the canonical subject id, returning
            # the subset to write (or None for everything).
            selected = self._window_selector(passing, canon_subj, ds_lower)
            if selected is not None:
                passing = np.asarray(sorted(int(p) for p in selected), dtype=passing.dtype)
        if passing.size == 0:
            return 0
        assert coords_t is not None

        bucket = channel_bucket_id(n_channels)
        split_id = SPLIT_TO_ID[split]
        key = (split_id, bucket)
        dataset_idx, subject_idx, rec, uid = self._indices.reserve(
            ds_lower, canon_subj, len(passing), source_key=source_key, offsets=passing)
        if self._id_allocator is not None:
            recording_id = rec
        else:
            recording_id = self._next_recording_id
            self._next_recording_id += 1

        if split == "train":
            self._train_subjects.add(canon_subj)
        elif split == "val":
            self._val_subjects.add(canon_subj)

        scale_uv_per_lsb = float(self.config.max_abs_uv) / 32767.0
        inv_scale = 32767.0 / float(self.config.max_abs_uv)
        win_samples = self.config.window_samples
        ref_id = REFERENCE_TO_ID[reference_type]

        self._recordings.append(
            {
                "recording_id": recording_id,
                "dataset_id": ds_lower,
                "dataset_index": dataset_idx,
                "subject_id": subj_clean,
                "canonical_subject_id": canon_subj,
                "subject_index": subject_idx,
                "session_id": str(session_id),
                "n_channels": n_channels,
                "channel_bucket": bucket,
                "reference_type": ref_id,
                "sfreq": float(qc_result.sfreq),
                "channel_names_json": json.dumps(list(channel_names)),
                "coords_flat_json": json.dumps(
                    coords_t[:, :3].reshape(-1).tolist()
                ),
                "channel_median_json": json.dumps(qc_result.channel_median.tolist()),
                "channel_iqr_json": json.dumps(qc_result.channel_iqr.tolist()),
                "channel_log_rms_json": json.dumps(qc_result.channel_log_rms.tolist()),
                "scale_uv_per_lsb": scale_uv_per_lsb,
                "device": DEVICE_TO_ID[device_clean],
                "split": split_id,
            }
        )

        written = 0
        compressed = self.compression != "none"
        for w_idx in passing:
            start = int(qc_result.window_starts[w_idx])
            seg = qc_result.signal_uv[:, start : start + win_samples]
            quant = np.clip(np.rint(seg * inv_scale), -32767, 32767).astype(
                np.int16, copy=False
            )
            quant = np.ascontiguousarray(quant)
            if compressed:
                if self._block_windows[key] == 0:
                    self._rotate_compressed_shard(key)
                if self._delta_encode:
                    quant = shardcodec.delta_encode(quant)
                window_bytes = quant.tobytes()
                byte_offset = self._block_raw_bytes[key]
                self._block_buffers[key].append(window_bytes)
                self._block_raw_bytes[key] += len(window_bytes)
                self._block_windows[key] += 1
                block_id = self._block_counts[key]
                if self._block_raw_bytes[key] >= self.block_target_bytes:
                    self._flush_block(key)
            else:
                raw_bytes = quant.tobytes()
                handle, relpath, byte_offset = self._open_or_rotate_shard(
                    key, len(raw_bytes)
                )
                handle.write(raw_bytes)
                self._shard_offsets[key] = byte_offset + len(raw_bytes)
                block_id = None

            mask_hex = pack_valid_mask(qc_result.channel_window_valid[w_idx]).hex()
            row_extra = {"block_id": block_id} if compressed else {}
            self._pending_rows[key].append(
                {
                    "window_uid": uid if self._id_allocator is not None else self._next_window_uid,
                    "recording_id": recording_id,
                    "dataset_id": ds_lower,
                    "dataset_index": dataset_idx,
                    "canonical_subject_id": canon_subj,
                    "subject_index": subject_idx,
                    "byte_offset": byte_offset,
                    # Position of this window on the source recording's
                    # timeline (index into qc_result.window_starts).  Required
                    # for time-stratified sampling audit and for ordering
                    # windows within a recording without re-running QC.
                    "window_index": int(w_idx),
                    "n_channels": n_channels,
                    "window_samples": win_samples,
                    "channel_bucket": bucket,
                    "valid_mask_hex": mask_hex,
                    "reference_type": ref_id,
                    **row_extra,
                }
            )
            self._n_windows_in_shard[key] += 1
            uid += 1
            if self._id_allocator is None:
                self._next_window_uid += 1
            self._window_counts[ID_TO_SPLIT[split_id]] += 1
            self._bucket_counts[str(bucket)] += 1
            written += 1

        return written

    @property
    def shard_index_rows(self) -> List[Dict[str, Any]]:
        """Sealed shard index rows so far (copy)."""
        return list(self._shard_index_rows)

    @property
    def next_shard_indices(self) -> Dict[Tuple[int, int], int]:
        """Next per-(split, bucket) shard sequence numbers."""
        return dict(self._shard_indices)

    @property
    def recordings_rows(self) -> List[Dict[str, Any]]:
        """Recording table rows so far (copy)."""
        return list(self._recordings)

    @property
    def train_subjects(self) -> set[str]:
        return set(self._train_subjects)

    @property
    def val_subjects(self) -> set[str]:
        return set(self._val_subjects)

    @property
    def next_recording_id(self) -> int:
        """Next unallocated recording id — pass to the next generation's
        writer as ``recording_id_start`` so ids stay globally unique."""
        if self._id_allocator is not None:
            return self._id_allocator.snapshot()[0]
        return self._next_recording_id

    @property
    def next_window_uid(self) -> int:
        if self._id_allocator is not None:
            return self._id_allocator.snapshot()[1]
        return self._next_window_uid

    def finalize(self, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Seal open shards, assert split invariants, write index + metadata."""
        if self._finalized:
            raise RuntimeError("ShardWriter has already been finalized")
        # Compressed shards may hold rows entirely in the pending block
        # buffer with no file opened yet; seal every key with either state.
        seal_keys = set(self._shard_handles) | set(self._pending_rows)
        for key in sorted(seal_keys):
            self._seal_shard(key)
        self._close_handles()

        overlap = self._train_subjects & self._val_subjects
        if overlap:
            raise ValueError(
                f"Subject leakage between train and val splits: {sorted(overlap)[:5]}"
            )

        ext = self._ext
        index_path = self.root_dir / f"shard_index.{ext}"
        recordings_path = self.root_dir / f"recordings.{ext}"
        splits_path = self.root_dir / "splits.json"
        meta_path = self.root_dir / "build_meta.json"

        _write_table(self._shard_index_rows, index_path, self.manifest_format)
        _write_table(self._recordings, recordings_path, self.manifest_format)

        splits_payload = {
            "train_subjects": sorted(self._train_subjects),
            "val_subjects": sorted(self._val_subjects),
            "heldout_datasets": sorted(self.heldout_datasets),
            "heldout_subject_ids": sorted(self.heldout_subject_ids),
            "governance_fingerprint": self.governance_fingerprint,
        }
        splits_path.write_text(
            json.dumps(splits_payload, indent=2, sort_keys=True), encoding="utf-8"
        )

        meta = {
            "version": LAYER2_VERSION,
            "manifest_format": self.manifest_format,
            "shard_index_file": index_path.name,
            "recordings_file": recordings_path.name,
            "splits_file": splits_path.name,
            "target_sfreq": float(self.config.target_sfreq),
            "window_seconds": float(self.config.window_seconds),
            "window_samples": int(self.config.window_samples),
            "max_abs_uv": float(self.config.max_abs_uv),
            "shard_index_sha256": _sha256_file(index_path),
            "recordings_sha256": _sha256_file(recordings_path),
            "splits_sha256": _sha256_file(splits_path),
            "generation": self.generation,
            "counts": {
                "recordings": len(self._recordings),
                "windows": sum(self._window_counts.values()),
                "shards": len(self._shard_index_rows),
                "by_bucket": dict(self._bucket_counts),
                "by_split": dict(self._window_counts),
            },
        }
        if extra:
            meta.update(dict(extra))
        meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )
        self._finalized = True
        return meta


def verify_shard_corpus(root_dir: Union[str, Path], deep: bool = False) -> Dict[str, Any]:
    """Verify structural integrity, held-out exclusions, and split invariants.

    Default (``deep=False``) verification is cheap: it hashes only the small
    global files (``shard_index``, ``recordings``, ``splits``), then checks
    that every shard and per-shard manifest exists with the recorded size and
    that all windows fit within their shard's byte length.  Payload bytes are
    **not** re-hashed — the intended chain of custody is verify-once at seal
    time plus the streaming cache's shard-level integrity tracking.  Pass
    ``deep=True`` for a forensic audit that re-hashes every shard payload and
    per-shard manifest.
    """
    root = Path(root_dir)
    meta_path = root / "build_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing build_meta.json in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("version") != LAYER2_VERSION:
        raise ValueError(
            f"unsupported corpus version {meta.get('version')!r}: "
            f"expected {LAYER2_VERSION!r} (rebuild the corpus with the v2 writer)"
        )

    fmt = meta["manifest_format"]
    index_path = root / meta["shard_index_file"]
    recordings_path = root / meta["recordings_file"]
    splits_path = root / meta["splits_file"]

    for key, path in (
        ("shard_index_sha256", index_path),
        ("recordings_sha256", recordings_path),
        ("splits_sha256", splits_path),
    ):
        actual = _sha256_file(path)
        if actual != meta[key]:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: expected {meta[key]}, got {actual}"
            )

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_set = set(splits["train_subjects"])
    val_set = set(splits["val_subjects"])
    if train_set & val_set:
        raise ValueError("train_subjects and val_subjects overlap in splits.json")

    heldout_ds = set(splits.get("heldout_datasets", []))
    heldout_subj = set(splits.get("heldout_subject_ids", []))

    index_rows = _read_table(index_path, fmt)
    total_rows = 0
    for shard in index_rows:
        rel = shard["shard_relpath"]
        shard_path = root / rel
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing shard file: {shard_path}")
        size = shard_path.stat().st_size
        if size != int(shard["size_bytes"]):
            raise ValueError(
                f"shard {rel} size mismatch: index says {shard['size_bytes']}, disk has {size}"
            )
        manifest_path = root / shard["manifest_relpath"]
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing shard manifest: {manifest_path}")
        msize = manifest_path.stat().st_size
        if msize != int(shard["manifest_size"]):
            raise ValueError(
                f"manifest {shard['manifest_relpath']} size mismatch: "
                f"index says {shard['manifest_size']}, disk has {msize}"
            )
        if deep:
            if _sha256_file(shard_path) != shard["payload_sha256"]:
                raise ValueError(f"payload SHA-256 mismatch for shard {rel}")
            if _sha256_file(manifest_path) != shard["manifest_sha256"]:
                raise ValueError(
                    f"manifest SHA-256 mismatch for {shard['manifest_relpath']}"
                )

        rows = _read_table(manifest_path, fmt)
        if len(rows) != int(shard["n_rows"]):
            raise ValueError(
                f"shard {rel} row count mismatch: index says {shard['n_rows']}, "
                f"manifest has {len(rows)}"
            )
        compressed_header = None
        if shardcodec.probe_compressed(shard_path):
            compressed_header = shardcodec.read_compressed_header(shard_path)
            if compressed_header["n_windows"] != len(rows):
                raise ValueError(
                    f"compressed shard {rel} footer window count "
                    f"{compressed_header['n_windows']} != manifest rows {len(rows)}"
                )
        total_rows += len(rows)
        is_train = int(shard["split"]) == SPLIT_TO_ID["train"]
        for row in rows:
            if is_train:
                if row["dataset_id"] in heldout_ds:
                    raise ValueError(
                        f"held-out dataset {row['dataset_id']!r} found in train shard {rel}"
                    )
                if row["canonical_subject_id"] in heldout_subj:
                    raise ValueError(
                        f"held-out subject {row['canonical_subject_id']!r} found in train shard {rel}"
                    )
            window_bytes = int(row["n_channels"]) * int(row["window_samples"]) * 2
            if compressed_header is not None:
                block_id = int(row.get("block_id", -1))
                entries = compressed_header["entries"]
                if block_id < 0 or block_id >= len(entries):
                    raise ValueError(
                        f"window_uid={row['window_uid']} has invalid block_id "
                        f"{block_id} in compressed shard {rel}"
                    )
                _, _, raw_len, _ = entries[block_id]
                if int(row["byte_offset"]) + window_bytes > raw_len:
                    raise ValueError(
                        f"window_uid={row['window_uid']} exceeds block {block_id} "
                        f"of compressed shard {rel}"
                    )
                continue
            end_byte = int(row["byte_offset"]) + window_bytes
            if end_byte > size:
                raise ValueError(
                    f"window_uid={row['window_uid']} exceeds shard {rel} size "
                    f"({end_byte} > {size})"
                )

    expected = int(meta["counts"]["windows"])
    if total_rows != expected:
        raise ValueError(
            f"window count mismatch: build_meta says {expected}, manifests hold {total_rows}"
        )
    return meta


class ShardedEEGDataset(Dataset):
    """Zero-copy memmap Dataset over Layer 2 v2 sharded EEG windows.

    Window metadata is loaded per shard from the two-level manifest and stored
    in contiguous NumPy columns (rather than a list of Python dicts) so that
    forked DataLoader workers share the physical pages copy-on-write.  Outputs
    the exact sample dictionary contract of :class:`neobert.eeg.data.EEGWindowDataset`:
    ``{"patches": (T, C, P), "coords": (T, C, 4), "valid": (T, C),
    "subject_id": int, "dataset_id": int}``.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "train",
        patch_samples: int = 32,
        patch_stride: int = 32,
        normalization: str = "robust",
        clamp: Optional[float] = 10.0,
        asinh: bool = False,
        augment: Optional[EEGAugment] = None,
        augment_seed: Optional[int] = None,
        verify: bool = True,
        generation: Optional[int] = None,
        memmap_capacity: int = 1024,
        block_cache_capacity: int = 256,
        block_cache_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        if patch_samples < 1 or patch_stride < 1:
            raise ValueError("patch_samples and patch_stride must be positive")
        if normalization not in ("robust", "window_zscore", "none"):
            raise ValueError(
                "normalization must be 'robust', 'window_zscore', or 'none'"
            )
        if clamp is not None and clamp <= 0:
            raise ValueError("clamp must be positive")

        self.root_dir = Path(root_dir).resolve()
        self.split = split
        self.patch_samples = int(patch_samples)
        self.patch_stride = int(patch_stride)
        self.normalization = normalization
        self.clamp = None if clamp is None else float(clamp)
        self.asinh = bool(asinh)
        self.augment = augment
        # Deterministic augmentation seeding: when configured, every random
        # draw inside the augmenter is a pure function of
        # (augment_seed, augment_epoch, window_uid) — invariant across worker
        # counts, resume points and ordering, while still re-randomising per
        # epoch.  The sampler's set_epoch propagates into augment_epoch.
        self.augment_seed = augment_seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_() if augment_seed is not None else None
        self.generation = generation

        if verify:
            self.meta = verify_shard_corpus(self.root_dir)
        else:
            self.meta = json.loads(
                (self.root_dir / "build_meta.json").read_text(encoding="utf-8")
            )

        fmt = self.meta["manifest_format"]
        self.snapshot_generation = int(self.meta.get("generation", 0))
        identity = self.meta.get("identity_registry", {})
        if not identity and self.snapshot_generation > 0 and self.root_dir.name.startswith("view_gen"):
            raise ValueError("legacy cumulative view has no identity registry; republish before training")
        self.sfreq = float(self.meta["target_sfreq"])
        self.window_samples = int(self.meta["window_samples"])
        if self.window_samples < self.patch_samples:
            raise ValueError("window_samples is shorter than patch_samples")

        split_id = SPLIT_TO_ID[split]
        index_rows = _read_table(self.root_dir / self.meta["shard_index_file"], fmt)
        shard_entries = [
            row
            for row in index_rows
            if int(row["split"]) == split_id
            and (generation is None or int(row["generation"]) == generation)
        ]
        shard_entries.sort(key=lambda row: str(row["shard_relpath"]))

        # Columnar window table.  Forked DataLoader workers inherit these as
        # copy-on-write pages; nothing in the read path mutates them.
        n_total = sum(int(row["n_rows"]) for row in shard_entries)
        self._byte_offset = np.empty(n_total, dtype=np.int64)
        self._n_channels = np.empty(n_total, dtype=np.int32)
        self._window_samples_col = np.empty(n_total, dtype=np.int32)
        self._channel_bucket = np.empty(n_total, dtype=np.int8)
        self._reference_type = np.empty(n_total, dtype=np.int8)
        self._recording_id = np.empty(n_total, dtype=np.int32)
        self._dataset_index = np.empty(n_total, dtype=np.int32)
        self._subject_index = np.empty(n_total, dtype=np.int32)
        self._window_uid = np.empty(n_total, dtype=np.int64)
        self._shard_slot = np.empty(n_total, dtype=np.int32)
        self._shard_generation = np.array([row["generation"] for row in shard_entries], dtype=np.int32)
        self._block_id = np.zeros(n_total, dtype=np.int32)
        self._valid_mask_packed = np.zeros((n_total, _MASK_BYTES), dtype=np.uint8)
        self._window_index = np.empty(n_total, dtype=np.int32)
        self._n_subjects = 0
        self._n_datasets = 0

        self._shard_relpaths: List[str] = []
        # Compressed-shard block metadata, keyed by shard slot.  Probed once
        # per shard at load time (footer magic); the small index is kept in
        # RAM, compressed payloads never enter memmap.
        self._shard_headers: Dict[int, Dict[str, Any]] = {}
        pos = 0
        for slot, shard in enumerate(shard_entries):
            rows = _read_table(self.root_dir / shard["manifest_relpath"], fmt)
            if len(rows) != int(shard["n_rows"]):
                raise ValueError(
                    f"shard {shard['shard_relpath']} row count mismatch: "
                    f"index says {shard['n_rows']}, manifest has {len(rows)}"
                )
            self._shard_relpaths.append(str(shard["shard_relpath"]))
            shard_path = self.root_dir / str(shard["shard_relpath"])
            if shardcodec.probe_compressed(shard_path):
                self._shard_headers[slot] = shardcodec.read_compressed_header(shard_path)
                if self._shard_headers[slot]["n_windows"] != len(rows):
                    raise ValueError("compressed shard window count mismatch")
            for row in rows:
                i = pos
                self._byte_offset[i] = int(row["byte_offset"])
                if slot in self._shard_headers:
                    self._block_id[i] = int(row.get("block_id", -1))
                n_ch = int(row["n_channels"])
                if slot in self._shard_headers:
                    entries = self._shard_headers[slot]["entries"]
                    block = int(self._block_id[i])
                    if not 0 <= block < len(entries) or not 0 <= int(row["byte_offset"]) <= (
                            entries[block][2] - 2 * n_ch * int(row["window_samples"])):
                        raise ValueError("manifest window outside compressed block")
                self._window_index[i] = int(row.get("window_index", -1))
                self._n_channels[i] = n_ch
                self._window_samples_col[i] = int(row["window_samples"])
                self._channel_bucket[i] = int(row["channel_bucket"])
                self._reference_type[i] = int(row["reference_type"])
                self._recording_id[i] = int(row["recording_id"])
                self._dataset_index[i] = identity["dataset"][row["dataset_id"]] if identity else int(row["dataset_index"])
                self._subject_index[i] = identity["subject"][row["canonical_subject_id"]] if identity else int(row["subject_index"])
                self._window_uid[i] = int(row["window_uid"])
                self._shard_slot[i] = slot
                packed = bytes.fromhex(row["valid_mask_hex"])
                if len(packed) > _MASK_BYTES:
                    raise ValueError(
                        f"valid mask of {len(packed) * 8} channels exceeds the "
                        f"{_MASK_BYTES * 8}-channel shard format capacity"
                    )
                self._valid_mask_packed[i, : len(packed)] = np.frombuffer(
                    packed, dtype=np.uint8
                )
                pos += 1
        if pos:
            self._n_subjects = int(self._subject_index[:pos].max()) + 1
            self._n_datasets = int(self._dataset_index[:pos].max()) + 1
        self._length = pos

        rec_rows = _read_table(self.root_dir / self.meta["recordings_file"], fmt)
        self._recordings: Dict[int, Dict[str, Any]] = {}
        self._rec_meta: Dict[int, Dict[str, str]] = {}
        for rec in rec_rows:
            rec_id = int(rec["recording_id"])
            self._rec_meta[rec_id] = {
                "dataset_id": str(rec["dataset_id"]),
                "canonical_subject_id": str(rec["canonical_subject_id"]),
            }
            n_ch = int(rec["n_channels"])
            xyz = np.asarray(
                json.loads(rec["coords_flat_json"]), dtype=np.float32
            ).reshape(n_ch, 3)
            coords4 = np.zeros((n_ch, 4), dtype=np.float32)
            coords4[:, :3] = xyz
            self._recordings[rec_id] = {
                "coords": torch.from_numpy(coords4),
                "median": np.asarray(
                    json.loads(rec["channel_median_json"]), dtype=np.float32
                )[:, None],
                "iqr": np.asarray(
                    json.loads(rec["channel_iqr_json"]), dtype=np.float32
                )[:, None],
                "scale_uv_per_lsb": float(rec["scale_uv_per_lsb"]),
                "reference_type": ID_TO_REFERENCE[int(rec["reference_type"])],
                # Corpora written before device tracking default to scalp EEG.
                "device": ID_TO_DEVICE.get(int(rec.get("device", 0)), "eeg"),
            }

        # Precompute centered patch timestamps for this window geometry.
        num_tokens = (self.window_samples - self.patch_samples) // self.patch_stride + 1
        self._patch_centres = (
            torch.arange(num_tokens, dtype=torch.float32) * self.patch_stride
            + self.patch_samples / 2.0
            - self.window_samples / 2.0
        ) / self.sfreq

        # Lazily populated per worker process for fork/spawn safety; bounded
        # because one memmap costs one file descriptor and a rolling cache can
        # expose thousands of shards per worker.
        self.memmap_capacity = int(memmap_capacity)
        if self.memmap_capacity < 1:
            raise ValueError("memmap_capacity must be >= 1")
        self._memmaps = _MemmapLRU(self.memmap_capacity)
        # Decompressed-block LRU, per worker process.  Decompression, not
        # cache hits, is the primary throughput mechanism: batches draw
        # windows randomly, so blocks (~256 KiB) are small enough that
        # inflating one costs well under a millisecond.
        self.block_cache_capacity = int(block_cache_capacity)
        if self.block_cache_capacity < 1:
            raise ValueError("block_cache_capacity must be >= 1")
        self._blocks: "OrderedDict[Tuple[int, int], bytes]" = OrderedDict()
        # Byte-level bound alongside the count bound: blocks are sized by
        # channel bucket x window length, so a pure count limit under-
        # predicts RSS by orders of magnitude when 128/256-channel corpora
        # mix with 19-channel ones.  Whichever bound trips first evicts.
        self.block_cache_bytes = int(block_cache_bytes)
        if self.block_cache_bytes < 1:
            raise ValueError("block_cache_bytes must be >= 1")
        self._blocks_bytes = 0

    def __len__(self) -> int:
        return self._length

    def row(self, index: int) -> Dict[str, Any]:
        """Materialize one window's metadata as a v1-style dict (debug/tests)."""
        i = int(index)
        if i < 0:
            i += self._length
        packed = self._valid_mask_packed[i]
        n_ch = int(self._n_channels[i])
        mask_len = (n_ch + 7) // 8
        rec_id = int(self._recording_id[i])
        rec_meta = self._rec_meta.get(rec_id, {})
        return {
            "window_uid": int(self._window_uid[i]),
            "recording_id": rec_id,
            "dataset_id": str(rec_meta.get("dataset_id", "")),
            "dataset_index": int(self._dataset_index[i]),
            "canonical_subject_id": str(rec_meta.get("canonical_subject_id", "")),
            "subject_index": int(self._subject_index[i]),
            "shard_relpath": self._shard_relpaths[int(self._shard_slot[i])],
            "window_index": int(self._window_index[i]),
            "byte_offset": int(self._byte_offset[i]),
            "n_channels": n_ch,
            "window_samples": int(self._window_samples_col[i]),
            "channel_bucket": int(self._channel_bucket[i]),
            "valid_mask_hex": bytes(packed[:mask_len]).hex(),
            "reference_type": int(self._reference_type[i]),
            "split": SPLIT_TO_ID[self.split],
        }

    def _get_memmap(self, relpath: str) -> np.memmap:
        return self._memmaps.get(
            relpath, lambda: np.memmap(self.root_dir / relpath, dtype=np.int16, mode="r")
        )

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_memmaps"] = _MemmapLRU(self.memmap_capacity)
        state["_blocks"] = OrderedDict()
        state["_blocks_bytes"] = 0
        return state

    def _read_compressed_window(
        self,
        slot: int,
        header: Dict[str, Any],
        block_id: int,
        byte_offset: int,
        n_ch: int,
        win_len: int,
    ) -> np.ndarray:
        """Inflate the block holding one window and slice the window out.

        Blocks are small (~256 KiB) so the random-access amplification stays
        proportional to the block, never the shard; this is what keeps a
        compressed corpus compatible with the shuffled batch sampler.
        """
        key = (slot, block_id)
        block = self._blocks.pop(key, None)
        if block is None:
            entries = header["entries"]
            if block_id < 0 or block_id >= len(entries):
                raise ValueError(
                    f"invalid block_id {block_id} for compressed shard "
                    f"{self._shard_relpaths[slot]}"
                )
            off, clen, raw_len, _ = entries[block_id]
            with open(self.root_dir / self._shard_relpaths[slot], "rb") as fh:
                fh.seek(off)
                blob = fh.read(clen)
            block = shardcodec.decompress_block(
                blob, header["codec_id"], raw_len, shuffle=header.get("shuffle", False)
            )
            if len(block) != raw_len:
                raise ValueError(
                    f"corrupt block {block_id} in {self._shard_relpaths[slot]}: "
                    f"inflated {len(block)} != index {raw_len}"
                )
            self._blocks_bytes += len(block)
        # Refresh recency (hit or miss), then enforce both bounds.  Only a
        # miss charges the byte budget: a hit pops and reinserts the same
        # bytes, so its accounting is unchanged.
        self._blocks[key] = block
        while (
            len(self._blocks) > self.block_cache_capacity
            or self._blocks_bytes > self.block_cache_bytes
        ) and len(self._blocks) > 1:
            _old_key, old_block = self._blocks.popitem(last=False)
            self._blocks_bytes -= len(old_block)
        arr = np.frombuffer(
            block, dtype=np.int16, count=n_ch * win_len, offset=byte_offset
        ).reshape(n_ch, win_len)
        if header["delta"]:
            arr = shardcodec.delta_decode(arr)
        return arr

    @property
    def augment_epoch(self):
        return 0 if self._epoch is None else int(self._epoch.item())

    @augment_epoch.setter
    def augment_epoch(self, value):
        if self._epoch is not None:
            self._epoch.fill_(value)

    def _augmentation_seed(self, uid, epoch):
        mixed = (
            int(self.augment_seed) * 0x9E3779B1
            + int(epoch) * 0x85EBCA77
            + self.snapshot_generation * 0xD6E8FEB86659FD93
            + int(uid) * 0xC2B2AE3D
        ) & 0xFFFFFFFFFFFFFFFF
        mixed ^= mixed >> 33
        return (mixed * 0xFF51AFD7ED558CCD) % (2**63)

    def _valid_token_counts(self, rows, epoch):
        """Cost the actual valid mask without opening waveform payloads.

        Channel dropout is the first random draw in EEGAugment. Reproduce
        that CPU draw and its keep-one rule; subsequent jitter and masking
        cannot change validity. Bound temporary storage independently of N.
        """
        dropout = self.augment.channel_dropout if self.augment is not None else 0
        if dropout and self.augment_seed is None:
            raise ValueError("valid_tokens sampling with channel dropout requires augment_seed")
        costs = np.empty(len(rows), dtype=np.int64)
        generator = torch.Generator() if dropout else None
        for start in range(0, len(rows), 4096):
            idx = rows[start:start + 4096]
            channels = self._n_channels[idx]
            width = int(channels.max())
            valid = np.unpackbits(self._valid_mask_packed[idx, :(width + 7) // 8],
                                  axis=1, count=width, bitorder="little")
            valid &= np.arange(width) < channels[:, None]
            if dropout:
                draws = torch.empty((len(idx), width))
                for dest, uid in zip(draws, self._window_uid[idx]):
                    dest.uniform_(generator=generator.manual_seed(self._augmentation_seed(uid, epoch)))
                kept = (valid & (draws.numpy() >= dropout)).sum(1, dtype=np.int64)
                np.maximum(kept, valid.any(1), out=kept)
            else:
                kept = valid.sum(1, dtype=np.int64)
            costs[start:start + len(idx)] = kept * len(self._patch_centres)
        return costs

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)

        i = int(index)
        rec = self._recordings[int(self._recording_id[i])]
        n_ch = int(self._n_channels[i])
        win_len = int(self._window_samples_col[i])
        elem_offset = int(self._byte_offset[i]) // 2
        slot = int(self._shard_slot[i])

        header = self._shard_headers.get(slot)
        if header is None:
            mm = self._get_memmap(self._shard_relpaths[slot])
            raw_i16 = mm[elem_offset : elem_offset + n_ch * win_len].reshape(n_ch, win_len)
        else:
            raw_i16 = self._read_compressed_window(
                slot, header, int(self._block_id[i]),
                int(self._byte_offset[i]), n_ch, win_len,
            )
        seg = raw_i16.astype(np.float32) * rec["scale_uv_per_lsb"]

        if self.normalization == "robust":
            seg = (seg - rec["median"]) / rec["iqr"]
        elif self.normalization == "window_zscore":
            mean = seg.mean(axis=-1, keepdims=True)
            std = np.maximum(seg.std(axis=-1, keepdims=True), 1e-6)
            seg = (seg - mean) / std

        if self.clamp is not None:
            seg = np.clip(seg, -self.clamp, self.clamp)
        if self.asinh:
            seg = np.arcsinh(seg)

        mask_len = (n_ch + 7) // 8
        ch_valid = unpack_valid_mask(
            bytes(self._valid_mask_packed[i, :mask_len]), n_ch
        )
        if not ch_valid.all():
            seg = np.where(ch_valid[:, None], seg, 0.0)

        seg_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))
        patches = (
            seg_t.unfold(dimension=-1, size=self.patch_samples, step=self.patch_stride)
            .transpose(0, 1)
            .contiguous()
        )
        num_tokens = patches.shape[0]

        coords = rec["coords"][None, :, :].expand(num_tokens, n_ch, 4).clone()
        coords[..., 3] = self._patch_centres[:, None]
        valid = (
            torch.from_numpy(ch_valid)[None, :]
            .expand(num_tokens, n_ch)
            .clone()
        )

        sample: Dict[str, Any] = {
            "patches": patches,
            "coords": coords,
            "valid": valid,
            "subject_id": int(self._subject_index[i]),
            "dataset_id": int(self._dataset_index[i]),
            # Birth generation of this window's shard: the exposure ledger
            # needs it to report new-vs-historical token fractions without
            # trusting sampler intent.
            "generation": int(self._shard_generation[self._shard_slot[i]]),
            # window_uid rides the sample so exposure accounting (P0
            # exposure round) can count exact per-window re-exposures
            # without re-deriving sampler plans.
            "window_uid": int(self._window_uid[i]),
        }
        if self.augment is not None:
            generator = None
            if self.augment_seed is not None:
                seed = self._augmentation_seed(sample["window_uid"], self.augment_epoch)
                generator = torch.Generator().manual_seed(seed)
            sample = self.augment(sample, generator=generator)
        return sample


def _temperature_targets(
    counts: np.ndarray, alpha: float, total: int, floor_one: bool
) -> np.ndarray:
    """Split ``total`` draws across ``counts`` with weights ``count_i ** alpha``.

    ``floor_one`` guarantees every group keeps at least one window, which is
    what the dataset level wants (a handful of groups, each a real corpus).  The
    subject level must not use it: with tens of thousands of subjects the floor
    would inflate the pool far beyond ``total``.
    """
    weights = np.power(counts, float(alpha))
    probs = weights / weights.sum()
    targets = np.rint(probs * total).astype(np.int64)
    if floor_one:
        targets = np.maximum(1, targets)
    return targets


def _token_temperature_targets(
    mass: np.ndarray, cost: np.ndarray, alpha: float, total: int
) -> np.ndarray:
    """Window targets per dataset so its token mass follows ``mass ** alpha``.

    A dataset delivers ``windows * cost`` tokens, ``cost`` being the mean valid
    tokens per window, so the window weight is ``mass ** alpha / cost``.

    ``alpha == 1`` reduces to one draw per pooled window (``mass / cost`` is the
    pool size), which is why the caller keeps the exact no-resampling fast path
    for that case.  ``alpha == 0`` equalises **tokens** across datasets rather
    than windows, so a small dense corpus and a large sparse one carry the same
    training mass.  Datasets with no deliverable tokens keep the floor of one
    window and are otherwise ignored.
    """
    weights = np.zeros(len(mass), dtype=np.float64)
    usable = (mass > 0.0) & (cost > 0.0)
    weights[usable] = np.power(mass[usable], float(alpha)) / cost[usable]
    if not weights.any():
        weights = np.ones(len(mass), dtype=np.float64)
    targets = np.rint(weights / weights.sum() * total).astype(np.int64)
    return np.maximum(1, targets)


def _draw_from_chunks(
    rng: np.random.Generator, chunks: Sequence[np.ndarray], targets: np.ndarray
) -> np.ndarray:
    """Draw ``targets[i]`` indices from ``chunks[i]``, repeating when short."""
    parts: List[np.ndarray] = []
    for chunk, target in zip(chunks, targets):
        target = int(target)
        if target <= 0:
            continue
        if target <= chunk.shape[0]:
            parts.append(rng.choice(chunk, size=target, replace=False))
            continue
        full_reps, rem = divmod(target, chunk.shape[0])
        parts.extend([chunk] * full_reps)
        if rem > 0:
            parts.append(rng.choice(chunk, size=rem, replace=False))
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(parts, axis=0)


class DistributedChannelBucketSampler(Sampler[List[int]]):
    """Synchronized channel-bucket BatchSampler for single-node 1-8 GPU DeepSpeed.

    Guarantees that at every global step all ranks consume the **same** channel
    bucket ``B0..B3`` with disjoint micro-batches, preventing cross-rank
    AllReduce stragglers and minimizing padding overhead. Also applies:

    - Per-subject window cap per epoch (``max_windows_per_subject``).
    - Temperature-scaled dataset balancing over post-augmentation valid
      tokens (``p_d ∝ T_d^dataset_alpha``). Balance is per channel bucket,
      and a bucket spans a wide montage range (B3 is 65-128 channels), so
      corpora sharing a bucket can differ several-fold in tokens per window;
      counting windows would equalise windows instead of token mass.
    - Temperature-scaled **subject** balancing inside each dataset
      (``p_s ∝ N_s^subject_alpha``).
    - Optional per-bucket token budget (``bucket_token_shares``): each
      channel bucket supplies ``share * tokens / tokens_per_batch`` steps,
      so cross-bucket token mass follows the configured mixture instead of
      pool sizes.  ``bucket_token_repeat`` bounds how far a bucket whose
      share exceeds its one-pass supply may recycle its own batches.
    - Optional global valid-token mixing after caps, before rank slicing.
    - Exact deterministic mid-epoch resume via ``set_epoch`` + ``set_step_offset``.

    Memory: the per-epoch plan stores one int32 index per pooled window plus a
    compact ``(bucket, start, end)`` triple per global batch; batches are
    sliced lazily at iteration time.  The pre-v2 implementation materialized
    every batch as a Python list of ints (~36+ bytes per window index versus
    4 here), costing multiple GB of RAM per rank — tens of GB per node at
    8 ranks — at corpus scale.

    Generation semantics: the sampler plans over whatever rows the dataset
    exposes — under the rolling cache that is the cumulative snapshot view
    (every pool shard born up to the active generation), so cross-generation
    mixing is the default distribution.  Frozen views hardlink their members,
    so even rolling watermark eviction cannot pull a shard from under an
    in-flight cycle: the inode lives in the view until rotation.
    """

    is_distributed_bucket_sampler: bool = True

    def __init__(
        self,
        dataset: ShardedEEGDataset,
        bucket_batch_sizes: Union[int, Mapping[int, int]] = 8,
        world_size: int = 1,
        rank: int = 0,
        seed: int = 0,
        max_windows_per_subject: Optional[int] = 1440,
        dataset_alpha: float = 0.6,
        subject_alpha: float = 1.0,
        bucket_token_shares: Optional[Mapping[int, float]] = None,
        bucket_token_repeat: float = 1.0,
        drop_last: bool = True,
        allowed_buckets: Optional[Sequence[int]] = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"invalid rank={rank} for world_size={world_size}")
        if max_windows_per_subject is not None and max_windows_per_subject < 1:
            raise ValueError("max_windows_per_subject must be >= 1 or None")
        if dataset_alpha < 0.0:
            raise ValueError("dataset_alpha must be >= 0")
        if subject_alpha < 0.0:
            raise ValueError("subject_alpha must be >= 0")
        if bucket_token_repeat < 1.0:
            raise ValueError("bucket_token_repeat must be >= 1.0")
        if bucket_token_shares is not None:
            shares = {int(b): float(v) for b, v in dict(bucket_token_shares).items()}
            if any(b not in (0, 1, 2, 3) for b in shares):
                raise ValueError("bucket_token_shares keys must be bucket ids 0..3")
            if any(not math.isfinite(v) or v < 0.0 for v in shares.values()):
                raise ValueError("bucket_token_shares values must be finite and >= 0")
            if sum(shares.values()) <= 0.0:
                raise ValueError("bucket_token_shares must have a positive total")
            bucket_token_shares = shares

        self.dataset = dataset
        if isinstance(bucket_batch_sizes, int):
            if bucket_batch_sizes < 1:
                raise ValueError("bucket_batch_sizes must be >= 1")
            self.bucket_batch_sizes = {b: int(bucket_batch_sizes) for b in range(4)}
        else:
            normalized_bs = {int(k): int(v) for k, v in bucket_batch_sizes.items()}
            self.bucket_batch_sizes = {
                b: int(normalized_bs.get(b, 8)) for b in range(4)
            }
            if any(v < 1 for v in self.bucket_batch_sizes.values()):
                raise ValueError("all bucket batch sizes must be >= 1")
        self.batch_size = self.bucket_batch_sizes[0]

        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.max_windows_per_subject = (
            None if max_windows_per_subject is None else int(max_windows_per_subject)
        )
        self.dataset_alpha = float(dataset_alpha)
        self.subject_alpha = float(subject_alpha)
        self.bucket_token_shares = (
            None if bucket_token_shares is None else dict(bucket_token_shares)
        )
        self.bucket_token_repeat = float(bucket_token_repeat)
        # Realised per-bucket valid-token shares of the last built plan.
        self.last_bucket_token_shares: Optional[Dict[int, float]] = None
        self.drop_last = bool(drop_last)
        self.allowed_buckets = (
            None if allowed_buckets is None else frozenset(int(b) for b in allowed_buckets)
        )

        self.epoch = 0
        self.step_offset = 0
        self._cached_epoch: Optional[int] = None
        # Per-epoch plan: bucket -> int32 row-index pool; plus per-global-batch
        # (bucket, start, end) metas and their permuted emission order.
        self._pools: Dict[int, np.ndarray] = {}
        self._batch_meta = np.empty((0, 3), dtype=np.int64)
        self._batch_order = np.empty(0, dtype=np.int64)
        self.set_sampling(generation=getattr(dataset, "snapshot_generation", 0))

    def set_sampling(self, *, generation, new_data_fraction=None, window_counts=None,
                     subject_counts=None, max_window_exposure=None, max_subject_exposure=None,
                     exposure_aware=False, mix_unit="windows", token_debt=0.0):
        if mix_unit not in ("windows", "valid_tokens"):
            raise ValueError("mix_unit must be windows or valid_tokens")
        if new_data_fraction is not None and not 0 <= new_data_fraction <= 1:
            raise ValueError("new_data_fraction must be in [0, 1]")
        self._token_mix = mix_unit == "valid_tokens" and new_data_fraction is not None
        self._token_debt = token_debt
        self._cached_epoch = None
        self._generation = generation
        self._fraction = new_data_fraction
        self._aware = exposure_aware
        self._window_counts, self._subject_counts = window_counts, subject_counts
        self._window_cap, self._subject_cap = max_window_exposure, max_subject_exposure

    @staticmethod
    def _counts(hist, ids):
        result = np.zeros(len(ids), dtype=np.int64)
        if hist is not None:
            valid = ids < len(hist)
            result[valid] = hist[ids[valid]]
        return result

    def _mix(self, rng, pool):
        ds = self.dataset
        rng.shuffle(pool)
        if self._aware:
            counts = self._counts(self._window_counts, ds._window_uid[pool])
            pool = pool[np.argsort(rng.exponential(size=len(pool)) * (1 + counts))]
        if self._fraction is not None and not self._token_mix:
            fresh = ds._shard_generation[ds._shard_slot[pool]] == self._generation
            if fresh.any() and not fresh.all():
                new, old = pool[fresh], pool[~fresh]
                # Interleave without replacement. Preserve exposure priority within
                # either stratum; fill from the other once a stratum is depleted.
                n = np.arange(1, len(pool) + 1)
                take = np.clip(np.rint(n * self._fraction).astype(int), n - len(old), len(new))
                choose = np.diff(take, prepend=0).astype(bool)
                pool[choose], pool[~choose] = new, old
        return pool

    def _apply_bucket_token_budget(self, pools, batch_rows, epoch):
        """Select per-bucket batches to honour ``bucket_token_shares``.

        Steps per bucket are ``share * total_tokens / tokens_per_step``,
        clipped to that bucket's one-pass batch count times
        ``bucket_token_repeat``.  A bucket whose target needs more data than
        it holds is reported rather than silently skewing the mixture: raise
        ``bucket_token_repeat`` to top it up by recycling its batches, which
        the exposure tracker counts like any other draw.
        """
        by_bucket: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for row in batch_rows:
            by_bucket[int(row[0])].append(row)
        keys = sorted(by_bucket)
        avail = np.array([len(by_bucket[b]) for b in keys], dtype=np.int64)
        cost = np.empty(len(keys), dtype=np.float64)
        for i, b in enumerate(keys):
            mean_window = float(
                self.dataset._valid_token_counts(pools[b], epoch).mean()
            )
            cost[i] = mean_window * self.bucket_batch_sizes[b] * self.world_size
        shares = np.array(
            [float(self.bucket_token_shares.get(b, 0.0)) for b in keys],
            dtype=np.float64,
        )
        if not np.isfinite(cost).all() or not np.isfinite(shares).all():
            return batch_rows
        if shares.sum() <= 0.0 or cost.min() <= 0.0:
            return batch_rows
        shares = shares / shares.sum()
        caps = np.maximum(
            avail, np.ceil(avail * self.bucket_token_repeat).astype(np.int64)
        )
        tokens = float((cost * avail).sum())
        ideal = shares * tokens / cost
        # +1e-9: shares derived from the plan's own token masses land exactly
        # on a step boundary, and float error must not drop a whole batch.
        quota = np.clip(np.floor(ideal + 1e-9).astype(np.int64), 0, caps)
        if not quota.any():
            logger.warning(
                "bucket token budget would emit no batches (%s); keeping the "
                "one-pass plan",
                {int(b): round(float(s), 4) for b, s in zip(keys, shares)},
            )
            return batch_rows
        realized = quota * cost
        total = float(realized.sum())
        self.last_bucket_token_shares = {
            int(b): (float(t) / total if total > 0 else 0.0)
            for b, t in zip(keys, realized)
        }
        unmet = {
            int(b): float(ideal[i] - quota[i])
            for i, b in enumerate(keys)
            if ideal[i] - quota[i] >= 1.0
        }
        if unmet:
            logger.warning(
                "bucket token shares clipped by supply (repeat=%.2f): %s "
                "batches short; raise bucket_token_repeat to top up",
                self.bucket_token_repeat,
                unmet,
            )
        selected: List[Tuple[int, int, int]] = []
        for b, k in zip(keys, quota):
            rows = by_bucket[b]
            selected.extend(rows[i % len(rows)] for i in range(int(k)))
        return selected

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        # Deterministic-augmentation coupling: the dataset re-seeds its
        # per-sample draws with the epoch so augmentation re-randomises
        # across epochs while staying exactly resumable within one.
        dataset = getattr(self, "dataset", None)
        if dataset is not None and getattr(dataset, "augment_seed", None) is not None:
            dataset.augment_epoch = int(epoch)

    def set_step_offset(self, step_offset: int) -> None:
        if step_offset < 0:
            raise ValueError("step_offset must be >= 0")
        self.step_offset = int(step_offset)

    def _build_epoch_plan(self, epoch: int) -> None:
        if self._cached_epoch == epoch:
            return

        rng = np.random.default_rng(self.seed + epoch * 1_000_003 + self._generation * 1_000_033)
        ds = self.dataset
        n = len(ds)
        bucket_arr = ds._channel_bucket.astype(np.int64)
        subj_arr = ds._subject_index.astype(np.int64)
        ds_arr = ds._dataset_index

        if self.allowed_buckets is not None:
            keep = np.isin(
                ds._channel_bucket, np.fromiter(self.allowed_buckets, dtype=np.int8)
            )
            base_indices = np.nonzero(keep)[0].astype(np.int64)
        else:
            base_indices = np.arange(n, dtype=np.int64)

        if self._window_cap:
            base_indices = base_indices[self._counts(
                self._window_counts, ds._window_uid[base_indices]) < self._window_cap]
        if self._subject_cap:
            base_indices = base_indices[self._counts(
                self._subject_counts, subj_arr[base_indices]) < self._subject_cap]
        # Canonical aliases may cross datasets and buckets. Apply subject caps
        # globally, but retain each row's dataset for temperature balancing.
        n_subj = max(int(ds._n_subjects), 1)
        n_ds = max(int(ds._n_datasets), 1)
        grouped: Dict[Tuple[int, int, int], np.ndarray] = {}
        if base_indices.shape[0]:
            keys = (bucket_arr[base_indices] * n_ds + ds_arr[base_indices]) * n_subj + subj_arr[base_indices]
            order = np.argsort(keys, kind="stable")
            sorted_keys = keys[order]
            sorted_rows = base_indices[order]
            uniq, first, counts = np.unique(
                sorted_keys, return_index=True, return_counts=True
            )
            for u, f, c in zip(uniq, first, counts):
                bucket = int(u // n_subj // n_ds)
                idxs = sorted_rows[f : f + c].astype(np.int64)
                grouped[(bucket, int(ds_arr[idxs[0]]), int(subj_arr[idxs[0]]))] = idxs

        # 1. Per-subject cap, then temperature-scaled subject balancing inside
        #    each (bucket, dataset).
        bucket_ds_indices: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
        capped: Dict[Tuple[int, int], Tuple[List[np.ndarray], List[int]]] = {}
        for (bucket, ds_idx, _subj), idxs in sorted(grouped.items()):
            if (
                self.max_windows_per_subject is not None
                and idxs.shape[0] > self.max_windows_per_subject
            ):
                chosen = rng.choice(
                    idxs, size=self.max_windows_per_subject, replace=False
                )
            else:
                chosen = idxs.copy()
            chunks, counts = capped.setdefault((bucket, ds_idx), ([], []))
            chunks.append(chosen)
            counts.append(int(chosen.shape[0]))

        for (bucket, ds_idx), (chunks, counts) in sorted(capped.items()):
            subject_counts = np.asarray(counts, dtype=np.float64)
            total = int(subject_counts.sum())
            if total == 0:
                continue
            if len(chunks) == 1 or math.isclose(self.subject_alpha, 1.0):
                pool_ds = np.concatenate(chunks, axis=0)
            else:
                targets = _temperature_targets(
                    subject_counts, self.subject_alpha, total, floor_one=False
                )
                pool_ds = _draw_from_chunks(rng, chunks, targets)
            bucket_ds_indices[bucket][ds_idx] = pool_ds

        # 2. Temperature-scaled dataset resampling within each bucket, then
        #    lazy batch metas: contiguous chunks of the shuffled pool.
        pools: Dict[int, np.ndarray] = {}
        batch_rows: List[Tuple[int, int, int]] = []
        used = {}
        for bucket in sorted(bucket_ds_indices):
            ds_map = bucket_ds_indices[bucket]
            ds_keys = sorted(ds_map)
            raw_counts = np.asarray(
                [ds_map[d].shape[0] for d in ds_keys], dtype=np.float64
            )
            total_bucket = int(raw_counts.sum())
            if total_bucket == 0:
                continue

            if len(ds_keys) == 1 or math.isclose(self.dataset_alpha, 1.0):
                pool = np.concatenate([ds_map[d] for d in ds_keys], axis=0)
            else:
                # Cost each dataset in the unit the objective balances:
                # post-augmentation valid tokens. A bucket spans a wide
                # montage range, so window counts would give its sparsest
                # corpus the same GPU mass as its densest one.
                masses = np.empty(len(ds_keys), dtype=np.float64)
                costs = np.empty(len(ds_keys), dtype=np.float64)
                for i, d in enumerate(ds_keys):
                    rows_d = ds_map[d]
                    masses[i] = float(ds._valid_token_counts(rows_d, epoch).sum())
                    costs[i] = masses[i] / max(int(rows_d.shape[0]), 1)
                targets = _token_temperature_targets(
                    masses, costs, self.dataset_alpha, total_bucket
                )
                pool = _draw_from_chunks(
                    rng, [ds_map[d] for d in ds_keys], targets
                )

            pool = self._mix(rng, pool)
            if self._token_mix and self._fraction in (0, 1):
                fresh = ds._shard_generation[ds._shard_slot[pool]] == self._generation
                pool = pool[fresh if self._fraction == 1 else ~fresh]
            for ids, hist, cap in (
                (ds._window_uid, self._window_counts, self._window_cap),
                (subj_arr, self._subject_counts, self._subject_cap),
                (subj_arr, None, self.max_windows_per_subject),
            ):
                if not cap or not len(pool):
                    continue
                # Limit repeats introduced by both temperature resamplers.
                values = ids[pool]
                order = np.argsort(values, kind="stable")
                distinct, first, counts = np.unique(values[order], return_index=True, return_counts=True)
                remaining = cap - self._counts(hist, distinct)
                if ids is subj_arr:
                    remaining -= np.array([used.get(s, 0) for s in distinct], dtype=np.int64)
                keep = np.empty(len(pool), dtype=bool)
                keep[order] = np.arange(len(pool)) < np.repeat(first + remaining, counts)
                pool = pool[keep]
            if self._subject_cap or self.max_windows_per_subject:
                for s, count in zip(*np.unique(subj_arr[pool], return_counts=True)):
                    used[s] = used.get(s, 0) + count
            pool = pool.astype(np.int32, copy=False)
            pools[bucket] = pool
            bs = self.bucket_batch_sizes[bucket]
            global_bs = bs * self.world_size
            n_full = pool.shape[0] // global_bs
            for i in range(n_full):
                batch_rows.append((bucket, i * global_bs, (i + 1) * global_bs))
            if not self.drop_last and pool.shape[0] % global_bs >= self.world_size:
                start = n_full * global_bs
                rem = pool.shape[0] - start
                per_rank = rem // self.world_size
                if per_rank > 0:
                    batch_rows.append(
                        (bucket, start, start + per_rank * self.world_size)
                    )

        if self.bucket_token_shares is not None and batch_rows:
            # Cross-bucket token budget (P1): decide which batches exist
            # before ordering, so the 30% new-data prefix and the exposure
            # priority below still apply to the selected set.
            batch_rows = self._apply_bucket_token_budget(pools, batch_rows, epoch)

        # 3. Synchronized global batch shuffle across buckets (same order on all ranks).
        batch_meta = (
            np.asarray(batch_rows, dtype=np.int64)
            if batch_rows
            else np.empty((0, 3), dtype=np.int64)
        )
        order = rng.permutation(batch_meta.shape[0]) if batch_rows else np.empty(0, dtype=np.int64)
        if self._token_mix and 0 < self._fraction < 1 and batch_rows:
            from .token_mix import plan_token_batches

            batch_meta, order = plan_token_batches(
                ds, pools, batch_meta, order, self._generation, epoch, self._fraction,
                self._token_debt, self.world_size, self.drop_last, rng,
            )
        elif self._aware or self._fraction is not None:
            # Shuffle buckets but consume each priority-ordered pool from its start.
            cursor = {int(b): int(i) for b, i in zip(*np.unique(batch_meta[:, 0], return_index=True))}
            for i, b in enumerate(batch_meta[order, 0]):
                order[i] = cursor[b]
                cursor[b] += 1

        self._pools = pools
        self._batch_meta = batch_meta
        self._batch_order = order.astype(np.int64, copy=False)
        self._cached_epoch = epoch

    def __len__(self) -> int:
        self._build_epoch_plan(self.epoch)
        return max(0, self._batch_meta.shape[0] - self.step_offset)

    def __iter__(self) -> Iterator[List[int]]:
        self._build_epoch_plan(self.epoch)
        start = min(self.step_offset, self._batch_meta.shape[0])
        for pos in self._batch_order[start:]:
            bucket, s, e = (int(v) for v in self._batch_meta[pos])
            chunk = self._pools[bucket][s:e]
            per_rank = chunk.shape[0] // self.world_size
            r0 = self.rank * per_rank
            yield chunk[r0 : r0 + per_rank].tolist()


def build_sharded_dataloader(
    root_dir: Union[str, Path],
    split: str = "train",
    bucket_batch_sizes: Union[int, Mapping[int, int]] = 8,
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
    max_windows_per_subject: Optional[int] = 1440,
    dataset_alpha: float = 0.6,
    subject_alpha: float = 1.0,
    drop_last: bool = True,
    allowed_buckets: Optional[Sequence[int]] = None,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    augment: Optional[EEGAugment] = None,
    **dataset_kwargs,
) -> DataLoader:
    """Build a DataLoader backed by Layer 2 shards and synchronized bucket sampling."""
    dataset = ShardedEEGDataset(
        root_dir=root_dir,
        split=split,
        augment=augment,
        **dataset_kwargs,
    )
    sampler = DistributedChannelBucketSampler(
        dataset=dataset,
        bucket_batch_sizes=bucket_batch_sizes,
        world_size=world_size,
        rank=rank,
        seed=seed,
        max_windows_per_subject=max_windows_per_subject,
        dataset_alpha=dataset_alpha,
        subject_alpha=subject_alpha,
        drop_last=drop_last,
        allowed_buckets=allowed_buckets,
    )
    pin_memory = resolve_pin_memory(pin_memory)
    loader_kwargs: Dict[str, Any] = {
        "batch_sampler": sampler,
        "collate_fn": EEGCollator(),
        "num_workers": int(num_workers),
        "persistent_workers": num_workers > 0,
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **loader_kwargs)


def corpus_codec_stats(root_dir: Union[str, Path]) -> Dict[str, Any]:
    """Compression statistics over every compressed shard in a corpus view.

    ``decompression_amplification`` is the uncompressed/compressed byte ratio
    of the window payload — how many bytes the read path must inflate per
    byte stored.  Uncompressed shards contribute neither side.
    """
    import json as _json
    root = Path(root_dir)
    meta_path = root / "build_meta.json"
    if not meta_path.exists():
        return {"compressed_bytes": 0, "uncompressed_bytes": 0, "decompression_amplification": 1.0}
    meta = _json.loads(meta_path.read_text(encoding="utf-8"))
    index_rows = _read_table(root / meta["shard_index_file"], meta["manifest_format"])
    compressed = 0
    uncompressed = 0
    for shard in index_rows:
        rel = str(shard["shard_relpath"])
        shard_path = root / rel
        if not shard_path.exists():
            continue
        if not shardcodec.probe_compressed(shard_path):
            continue
        header = shardcodec.read_compressed_header(shard_path)
        for off, clen, raw_len, _ in header["entries"]:
            compressed += int(clen)
            uncompressed += int(raw_len)
    return {
        "compressed_bytes": compressed,
        "uncompressed_bytes": uncompressed,
        "decompression_amplification": (
            uncompressed / compressed if compressed else 1.0
        ),
    }
