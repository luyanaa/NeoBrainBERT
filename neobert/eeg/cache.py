"""Rolling shard cache for streaming EEG pretraining.

Companion to the two-level ``layer2_v2`` shard format in
:mod:`neobert.eeg.shards`.  Responsibilities:

- **Verify-once admission** (:meth:`ShardCache.admit`): every shard payload is
  size-checked and SHA-256-verified against the producer's ``shard_index`` row
  exactly once, at admission time.  The verified state is persisted in SQLite,
  so cache restarts never re-hash payloads — the cheap structural verification
  of :func:`neobert.eeg.shards.verify_shard_corpus` stays cheap because the
  chain of custody lives here.
- **Quota enforcement with generation-aware eviction**: validation shards and
  active-generation train shards are *never* evicted.  Under pressure the
  cache drops prefetched future-generation shards, farthest-future first
  (they are the least valuable: farthest from consumption).  If even then the
  quota cannot be met, admission fails with :class:`CachePressureError` — the
  cache never silently corrupts the active sampling cycle.
- **Generation-boundary retirement** (:meth:`ShardCache.advance_generation`):
  the training view is republished atomically (symlink swap) *before* any
  retired payload is deleted, so a running sampling cycle never loses a shard
  mid-epoch.  This is what makes pin/refcount machinery unnecessary in the
  trainer.
- **View materialization**: the view is a complete ``layer2_v2`` corpus layout
  (hardlinked payloads + manifests, regenerated ``shard_index`` /
  ``recordings`` / ``splits.json`` / ``build_meta.json``) that passes
  :func:`verify_shard_corpus` including ``deep=True``, because hardlinks share
  the verified inodes.
- **Consumer leases** (:meth:`ShardCache.lease_view`): a lease is a kernel-held
  flock pin on one published generation view.  While any lease is alive the
  cache never evicts a shard that leased view references and never rotates that
  generation's directory away, so a sampling cycle keeps the snapshot it opened
  *across advances*.  Leases die with their process, so they cannot pin data
  past a crash.  Eviction accounting is inode-deduplicated: hardlinks are
  counted once, and a shard whose unlink would free nothing is never chosen as
  a victim (that is how hardlink pinning stops driving over-eviction).
- **Append-only mode** (``append_only=True``): admission never evicts, so a
  cache grows monotonically instead of rolling.  Only safe when quota is
  provably larger than the whole campaign; the publication/lease machinery is
  unchanged.

Generation metadata contract: the producer registers per-generation metadata
with :meth:`ShardCache.register_metadata` — the recordings rows and canonical
train subjects introduced by that generation plus the immutable preprocessing
config.  ``generation = -1`` is reserved for validation metadata, which
persists across all generations.  Recording ids must be globally unique across
generations (the producer owns this).
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
from functools import wraps
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

log = logging.getLogger(__name__)

from .shards import (
    IdAllocator,
    ID_TO_SPLIT,
    LAYER2_VERSION,
    SPLIT_TO_ID,
    _read_table,
    _sha256_file,
    _write_table,
)

__all__ = [
    "ShardCache",
    "ViewLease",
    "InfraError",
    "CachePressureError",
    "AdmissionResult",
    "GenerationStarvationError",
    "preprocess_fingerprint",
    "VAL_METADATA_GENERATION",
]

VAL_METADATA_GENERATION = -1
# v2: registered generation config carries `preprocess_fingerprint`, published
# build_meta mirrors it, and eviction accounts for live consumer leases (P1)
# instead of trusting hardlink pinning.
_SCHEMA_VERSION = "2"

# Preprocessing facts that change the bytes stored in a shard.  Everything the
# cache itself writes into build_meta is corpus bookkeeping, not
# preprocessing, so a fingerprint over these keys identifies *which signal
# pipeline* produced these windows regardless of which generation or view
# holds them.
_FINGERPRINT_KEYS = (
    "target_sfreq",
    "window_seconds",
    "window_samples",
    "window_stride_seconds",
    "window_stride_samples",
    "max_abs_uv",
    "min_std_uv",
    "max_constant_frac",
    "min_valid_channel_frac",
    "min_valid_channels",
    "allow_sparse",
    "bandpass",
    "highpass_before_resample",
    "notch_freqs",
    "notch_q",
    "filter_order",
    "unit_scale",
)


def _canonical_config_value(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_canonical_config_value(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(float(value), 9)
    if value is None:
        return None
    return str(value)


def preprocess_fingerprint(config: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over the preprocessing-defining keys of a config.

    Accepts a full ``stream.preprocess`` mapping (unknown keys are ignored;
    ``window_samples``/``window_stride_samples`` are derived when missing) or
    the reduced config the producer registers per generation.  Two configs
    that produce byte-identical windows fingerprint identically, so generation
    metadata, a published view's ``build_meta`` and a checkpoint can be
    reconciled without knowing which writer emitted them.
    """
    cfg = dict(config or {})
    norm: Dict[str, Any] = {}
    for key in _FINGERPRINT_KEYS:
        if key in cfg and cfg[key] is not None:
            norm[key] = _canonical_config_value(cfg[key])
    if "window_samples" not in norm and "window_seconds" in norm and "target_sfreq" in norm:
        norm["window_samples"] = int(
            round(float(norm["target_sfreq"]) * float(norm["window_seconds"]))
        )
    if "window_stride_samples" not in norm and "target_sfreq" in norm:
        stride = norm.get("window_stride_seconds", norm.get("window_seconds"))
        if stride is not None:
            norm["window_stride_samples"] = int(
                round(float(norm["target_sfreq"]) * float(stride))
            )
    payload = json.dumps(norm, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class InfraError(RuntimeError):
    """Infrastructure failure: disk pressure, quota overflow, publication
    failure.  Never a data-quality problem — ingest must treat these as
    fatal regardless of ``continue_on_error`` (P0-2)."""


class CachePressureError(InfraError):
    """Raised when quota cannot be met without evicting protected shards."""


class GenerationStarvationError(RuntimeError):
    """Raised by ``try_advance`` under ``strict_determinism`` when no complete
    generation beyond the current one exists at cycle end — the producer fell
    behind.  With the default replay-padding policy the consumer re-samples
    the current generation instead of raising."""


class ViewLease:
    """A kernel-held shared lock; process exit releases it even after SIGKILL."""

    def __init__(self, path):
        self.path = path
        self._file = (path / "build_meta.json").open("rb")
        fcntl.flock(self._file, fcntl.LOCK_SH)

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _serialized(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._mutation_locked():
            return method(self, *args, **kwargs)
    return locked


class AdmissionResult:
    """Outcome of one shard admission."""

    __slots__ = ("shard_relpath", "already_present", "hash_performed", "evicted")

    def __init__(
        self,
        shard_relpath: str,
        already_present: bool,
        hash_performed: bool,
        evicted: Sequence[str],
    ) -> None:
        self.shard_relpath = shard_relpath
        self.already_present = already_present
        self.hash_performed = hash_performed
        self.evicted = list(evicted)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"AdmissionResult({self.shard_relpath!r}, already_present={self.already_present}, "
            f"hash_performed={self.hash_performed}, evicted={len(self.evicted)})"
        )




def _pyarrow_available() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


class ShardCache:
    """Quota-bounded, generation-aware rolling cache for layer2_v2 shards."""

    def __init__(
        self,
        root_dir: Union[str, Path],
        quota_bytes: int,
        verify_hashes: bool = True,
        install_mode: str = "copy",
        disk_reserve_bytes: int = 256 * 1024 * 1024,
        append_only: bool = False,
        physical_high_watermark: Optional[float] = None,
        physical_low_watermark: Optional[float] = None,
    ) -> None:
        if quota_bytes < 1:
            raise ValueError("quota_bytes must be positive")
        if install_mode not in ("copy", "link", "auto"):
            raise ValueError("install_mode must be 'copy', 'link' or 'auto'")
        self.root_dir = Path(root_dir)
        self.quota_bytes = int(quota_bytes)
        self.append_only = append_only
        self.verify_hashes = bool(verify_hashes)
        # 'link' installs payloads by hardlink instead of copying: zero extra
        # space and instant admission on the same volume.  'auto' tries the
        # hardlink first and falls back to a copy (cross-device staging); it
        # is the right default when producer and cache *usually* share a
        # filesystem.  The producer deletes its staging copy after a
        # successful admission either way, so 'auto' is a zero-copy atomic
        # move whenever possible.  Use 'copy' only when the producer's
        # output may be mutated or reclaimed independently.
        self.install_mode = install_mode
        # Hysteresis watermarks over the *filesystem* size: eviction starts
        # before the disk is full and stops at the low mark, so a rollout with
        # a shared 50 GB disk keeps a 15-20% safety margin instead of failing
        # at 99% when every remaining inode is view-pinned.
        high = 0.80 if physical_high_watermark is None else float(physical_high_watermark)
        low = 0.65 if physical_low_watermark is None else float(physical_low_watermark)
        if not 0.0 < low < high < 1.0:
            raise ValueError("physical watermarks must satisfy 0 < low < high < 1")
        enabled = physical_high_watermark is not None or physical_low_watermark is not None
        self.physical_high_watermark = high if enabled else None
        self.physical_low_watermark = low if enabled else None
        self._reclaiming = False
        # Reentrant mutation/transaction guards: admission transactions nest
        # @_serialized methods (which also enter _mutation_locked) without
        # dropping the cross-process flock mid-transaction.
        self._mutation_guard = threading.RLock()
        self._mutation_depth = 0
        self._txn_depth = 0
        # Free-space floor the eviction loop enforces with statvfs: sqlite
        # accounting tracks only cache-owned bytes, but the volume is shared
        # with staging, views, checkpoints and the OS.
        self.disk_reserve_bytes = int(disk_reserve_bytes)

        self.store_dir = self.root_dir / "store"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        # Interrupted-admission/view-build debris is cleaned up in
        # _reconcile_publication() — under the mutation lock, because a
        # concurrent process may be mid-build right now and its .tmp view
        # directory is legitimate work in progress, not crash debris.


        # Concurrent cache opens (producer + consumer processes, or threads in
        # tests) race on the journal_mode switch and DDL: journal_mode=WAL can
        # fail with "database is locked" despite busy_timeout when the other
        # connection holds the write lock during the switch.  Retry the whole
        # initialization bounded — the lock is always released within ms.
        self.db = None
        last_error: Optional[Exception] = None
        for _attempt in range(200):
            try:
                self.db = sqlite3.connect(str(self.root_dir / "cache_state.db"))
                # busy_timeout first: WAL serializes writers, so the timeout
                # turns lock collisions into brief waits, not SQLITE_BUSY.
                self.db.execute("PRAGMA busy_timeout=10000")
                self._init_schema()
                break
            except sqlite3.OperationalError as error:
                last_error = error
                if self.db is not None:
                    try:
                        self.db.close()
                    except Exception:
                        pass
                    self.db = None
                if "locked" not in str(error):
                    raise
                time.sleep(0.05)
        if self.db is None:
            raise sqlite3.OperationalError(
                f"cache database initialization stayed locked: {last_error}"
            )
        # Reconcile state after a crash: rows marked resident whose files are
        # gone (or vice versa) are re-verified structurally, never trusted.
        # Publication reconciliation (P0-6) runs under the mutation lock:
        # replay unfinished journal rows (complete or roll back interrupted
        # advances) and reconcile the symlink/db divergence of a crash in the
        # narrow unjournaled window, then reap stale view directories with
        # the one-generation grace a lagging reader needs.  This must run
        # locked because another process may be mid-advance right now.
        self._mutation_lock = open(self.root_dir / "mutation.lock", "a+b")
        self.db.execute("INSERT OR IGNORE INTO cache_meta VALUES ('campaign_id', lower(hex(randomblob(16))))")
        self._commit()
        with self._mutation_locked():
            self._reconcile()
            self._reconcile_publication()

    # ------------------------------------------------------------------
    # internal helpers

    def _init_schema(self) -> None:
        """Create/upgrade tables and seeds.  Runs inside the open-time retry loop."""
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS shards (
                 shard_relpath TEXT PRIMARY KEY,
                 split INTEGER NOT NULL,
                 channel_bucket INTEGER NOT NULL,
                 n_rows INTEGER NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 payload_sha256 TEXT NOT NULL,
                 manifest_relpath TEXT NOT NULL,
                 manifest_size INTEGER NOT NULL,
                 manifest_sha256 TEXT NOT NULL,
                 generation INTEGER NOT NULL,
                 state TEXT NOT NULL,
                 verified INTEGER NOT NULL DEFAULT 0,
                 admitted_at REAL NOT NULL
               )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS metadata (
                 generation INTEGER PRIMARY KEY,
                 recordings_json TEXT NOT NULL,
                 subjects_json TEXT NOT NULL,
                 config_json TEXT NOT NULL,
                 shards_json TEXT
               )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS committed_recordings (
                 recording_key TEXT PRIMARY KEY,
                 generation INTEGER NOT NULL,
                 committed_at REAL NOT NULL
               )"""
        )
        # Recording statuses and reasons ride along for exactly-once audits
        # (P0-2): QC_REJECTED keys are legitimately committed, which without a
        # status column is indistinguishable from SUCCESS.
        rec_cols = {row[1] for row in self.db.execute("PRAGMA table_info(committed_recordings)")}
        for column, ddl in (
            ("status", "ALTER TABLE committed_recordings ADD COLUMN status TEXT NOT NULL DEFAULT 'SUCCESS'"),
            ("reason", "ALTER TABLE committed_recordings ADD COLUMN reason TEXT"),
        ):
            if column in rec_cols:
                continue
            try:
                self.db.execute(ddl)
            except sqlite3.OperationalError as error:
                # Concurrent cache openings (producer + consumer on the same
                # cache dir) both run this migration; the loser's ALTER hits
                # "duplicate column" because the winner already added it.
                # That is the desired end state — anything else is a real error.
                if "duplicate column" not in str(error):
                    raise
        # Subject-budget accounting (P0-1): pending usage is charged
        # per-record against the writer currently consuming it and merged into
        # committed usage atomically with that writer's generation metadata.
        # Abandoned generations roll their pending rows back, so usage can
        # never leak into a generation that was never committed.
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS pending_subject_usage (
                 writer_tag TEXT NOT NULL,
                 subject TEXT NOT NULL,
                 windows INTEGER NOT NULL,
                 PRIMARY KEY (writer_tag, subject)
               )"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS committed_subject_usage (
                 subject TEXT PRIMARY KEY,
                 windows INTEGER NOT NULL
               )"""
        )
        meta_cols = {row[1] for row in self.db.execute("PRAGMA table_info(metadata)")}
        if "shards_json" not in meta_cols:
            self.db.execute("ALTER TABLE metadata ADD COLUMN shards_json TEXT")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cache_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        # Publication journal (P0-6): advancing the consumer generation is a
        # multi-step filesystem+SQLite mutation — build the view, swap the
        # symlink, flip the pointer, retire older shards — that no single
        # transaction can cover.  The journal makes it recoverable: the row
        # is written before any mutation (PREPARED), flipped when the new
        # view is visible (PUBLISHED), and deleted once retirement commits
        # (COMMITTED = absence of a row).  Startup reconciliation replays
        # unfinished rows idempotently.
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS publication_journal (
                 generation INTEGER PRIMARY KEY,
                 state TEXT NOT NULL,
                 updated_at REAL NOT NULL
               )"""
        )
        # Durable checkpoint/snapshot pins: unlike kernel-flock ViewLeases these
        # survive producer and consumer process exit, protecting both the
        # immutable snapshot directory and its store inodes from rolling
        # eviction until explicitly released (or atomically replaced).
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS snapshot_pins (
                 pin_id TEXT PRIMARY KEY,
                 generation INTEGER NOT NULL,
                 shard_relpaths_json TEXT NOT NULL,
                 snapshot_dir TEXT NOT NULL,
                 created_at REAL NOT NULL,
                 reason TEXT,
                 checkpoint_step INTEGER
               )"""
        )
        self.db.execute(
            "INSERT OR IGNORE INTO cache_meta (key, value) VALUES ('schema_version', ?)",
            (_SCHEMA_VERSION,),
        )
        # -2 = "no view published yet": generation -1 is validation, generation
        # 0 is the first train generation, and try_advance must be able to land
        # on it (a `generation > current` scan with seed 0 would skip gen0
        # entirely — the producer's first generation would be dead data).
        self.db.execute(
            "INSERT OR IGNORE INTO cache_meta (key, value) VALUES ('current_generation', '-2')"
        )
        self._commit()

    def _reconcile(self) -> None:
        rows = self.db.execute(
            "SELECT shard_relpath, manifest_relpath FROM shards WHERE state = 'resident'"
        ).fetchall()
        missing = [
            rel
            for rel, mrel in rows
            if not (self.store_dir / rel).is_file() or not (self.store_dir / mrel).is_file()
        ]
        for rel in missing:
            self.db.execute(
                "UPDATE shards SET state = 'evicted' WHERE shard_relpath = ?", (rel,)
            )
        if missing:
            self._commit()

    @contextlib.contextmanager
    def _mutation_locked(self):
        """Serialize cache mutations across processes (P0-6), reentrantly.

        Nested callers in the same thread share one flock; ``LOCK_UN`` is only
        issued when the outermost holder exits so an inner ``admit`` or
        ``register_metadata`` cannot release an enclosing transaction's lock.
        """
        with self._mutation_guard:
            outermost = self._mutation_depth == 0
            if outermost:
                fcntl.flock(self._mutation_lock.fileno(), fcntl.LOCK_EX)
            self._mutation_depth += 1
            try:
                yield
            finally:
                self._mutation_depth -= 1
                if outermost:
                    fcntl.flock(self._mutation_lock.fileno(), fcntl.LOCK_UN)

    def _commit(self) -> None:
        """Commit only at the outermost transaction boundary."""
        if self._txn_depth == 0:
            self.db.commit()

    @contextlib.contextmanager
    def _db_txn(self):
        if self._txn_depth > 0:
            yield
        else:
            with self.db:
                yield

    @contextlib.contextmanager
    def transaction(self):
        """Group multiple cache DB mutations into one atomic SQLite commit.

        Used by the growing producer so generation metadata and its batch
        ledger row commit or roll back together.  Nested blocks use SAVEPOINTs;
        inner ``_commit()`` calls defer to the outermost block.
        """
        with self._mutation_locked():
            depth = self._txn_depth
            sp_name = f"neobert_txn_{depth}"
            if depth == 0:
                if self.db.in_transaction:
                    self.db.commit()
                self.db.execute("BEGIN IMMEDIATE")
            else:
                self.db.execute(f"SAVEPOINT {sp_name}")
            self._txn_depth = depth + 1
            try:
                yield self
            except BaseException:
                self._txn_depth = depth
                if depth == 0:
                    self.db.rollback()
                else:
                    self.db.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    self.db.execute(f"RELEASE SAVEPOINT {sp_name}")
                raise
            else:
                self._txn_depth = depth
                if depth == 0:
                    try:
                        self.db.commit()
                    except BaseException:
                        self.db.rollback()
                        raise
                else:
                    self.db.execute(f"RELEASE SAVEPOINT {sp_name}")

    @_serialized
    def lease_view(self):
        return ViewLease((self.root_dir / "view").resolve(strict=True))

    @staticmethod
    def _reap(path):
        # No new lease can start while the mutation lock is held.
        try:
            with (path / "build_meta.json").open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(path)
        except BlockingIOError:
            return
        except FileNotFoundError:
            shutil.rmtree(path, ignore_errors=True)

    # ------------------------------------------------------------------
    # durable snapshot pins

    @staticmethod
    def _safe_pin_id(pin_id: str) -> str:
        text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(pin_id)).strip(".")
        if not text:
            raise ValueError(f"invalid snapshot pin_id {pin_id!r}")
        return text

    def _snapshot_dir(self, pin_id: str) -> Path:
        return self.root_dir / "snapshots" / self._safe_pin_id(pin_id)

    def _pinned_relpaths(self) -> Set[str]:
        rows = self.db.execute("SELECT shard_relpaths_json FROM snapshot_pins").fetchall()
        out: Set[str] = set()
        for (blob,) in rows:
            try:
                out.update(str(rel) for rel in json.loads(blob or "[]"))
            except ValueError:
                continue
        return out

    def _pin_row_to_dict(self, row: Any) -> Dict[str, Any]:
        return {
            "pin_id": row[0],
            "generation": int(row[1]),
            "shard_relpaths": list(json.loads(row[2] or "[]")),
            "path": str(row[3]),
            "created_at": float(row[4]),
            "reason": row[5],
            "checkpoint_step": None if row[6] is None else int(row[6]),
        }

    def get_snapshot_pin(self, pin_id: str = "checkpoint") -> Optional[Dict[str, Any]]:
        row = self.db.execute(
            "SELECT pin_id, generation, shard_relpaths_json, snapshot_dir, created_at, "
            "reason, checkpoint_step FROM snapshot_pins WHERE pin_id = ?",
            (str(pin_id),),
        ).fetchone()
        return None if row is None else self._pin_row_to_dict(row)

    def list_snapshot_pins(self) -> List[Dict[str, Any]]:
        rows = self.db.execute(
            "SELECT pin_id, generation, shard_relpaths_json, snapshot_dir, created_at, "
            "reason, checkpoint_step FROM snapshot_pins ORDER BY created_at, pin_id"
        ).fetchall()
        return [self._pin_row_to_dict(row) for row in rows]

    @_serialized
    def pin_snapshot(
        self,
        generation: Optional[int] = None,
        pin_id: str = "checkpoint",
        *,
        source_view: Optional[Union[str, Path]] = None,
        reason: Optional[str] = None,
        checkpoint_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Persistently pin an immutable snapshot across process restarts.

        A pin ID is single-use. Publish the new directory before its DB row
        becomes visible. A crash can strand an unreferenced directory, never
        move a committed snapshot out from under an older checkpoint.
        """
        gen = int(self.current_generation if generation is None else generation)
        if gen < 0:
            raise ValueError(f"snapshot pin generation must be >= 0, got {gen}")
        pin_id = str(pin_id)
        dest = self._snapshot_dir(pin_id)
        if dest.name != pin_id or dest.exists() or self.get_snapshot_pin(pin_id):
            raise InfraError(f"invalid or already allocated snapshot pin {pin_id!r}")
        snaps_root = dest.parent
        snaps_root.mkdir(parents=True, exist_ok=True)
        if source_view is not None:
            src = Path(source_view).resolve()
        else:
            candidate = self.root_dir / f"view_gen{gen}"
            src = (candidate if candidate.is_dir() else (self.root_dir / "view")).resolve()
        if not (src / "build_meta.json").is_file():
            raise InfraError(f"cannot pin missing snapshot view {src}")
        meta = json.loads((src / "build_meta.json").read_text(encoding="utf-8"))
        if meta.get("generation") != gen:
            raise InfraError(f"snapshot view {src} is not generation {gen}")
        index_name = str(meta.get("shard_index_file") or "shard_index.parquet")
        index_path = src / index_name
        if not index_path.is_file():
            raise InfraError(f"snapshot view {src} lacks {index_name}")
        fmt = "parquet" if index_name.endswith(".parquet") else "jsonl"
        shard_relpaths = sorted({str(r["shard_relpath"]) for r in _read_table(index_path, fmt)})

        tmp = snaps_root / f"{dest.name}.tmp{os.getpid()}.{time.time_ns()}"
        tmp.mkdir(parents=True)
        try:
            for path in sorted(src.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(src)
                    # Leases lock the metadata inode. Give each pin its own
                    # inode so an unrelated lease cannot block its collection.
                    if rel == Path("build_meta.json"):
                        shutil.copyfile(path, tmp / rel)
                    else:
                        _link_or_copy(path, tmp / rel)
            created_at = time.time()
            with self.transaction():
                self.db.execute(
                    """INSERT INTO snapshot_pins
                         (pin_id, generation, shard_relpaths_json, snapshot_dir,
                          created_at, reason, checkpoint_step)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        pin_id, gen, json.dumps(shard_relpaths), str(dest),
                        created_at, reason,
                        None if checkpoint_step is None else int(checkpoint_step),
                    ),
                )
                os.rename(tmp, dest)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        return self.get_snapshot_pin(pin_id)

    @_serialized
    def release_snapshot_pin(self, pin_id: str = "checkpoint") -> bool:
        pin_id = str(pin_id)
        with self.transaction():
            cur = self.db.execute("DELETE FROM snapshot_pins WHERE pin_id = ?", (pin_id,))
            removed = cur.rowcount > 0
        if removed:
            self._reap(self._snapshot_dir(pin_id))
        return bool(removed)

    def _oldest_resume_generation(self) -> int:
        # Keep intermediate immutable views for logical catch-up after a
        # crash. Rebuilding them from today's resident pool changes membership.
        row = self.db.execute("SELECT MIN(generation) FROM snapshot_pins").fetchone()
        return self.current_generation if row[0] is None else int(row[0])

    def physical_bytes(self):
        """Bytes allocated to the store and all views, counting hardlinks once."""
        seen = set()
        total = 0
        snapshot_dirs = [p for p in (self.root_dir / "snapshots").glob("*") if p.is_dir()] if (self.root_dir / "snapshots").is_dir() else []
        for root in (self.store_dir, *self.root_dir.glob("view_gen*"), *snapshot_dirs):
            for path in root.rglob("*"):
                try:
                    st = path.stat()
                except FileNotFoundError:
                    continue
                key = st.st_dev, st.st_ino
                if key not in seen:
                    total += st.st_blocks * 512
                    seen.add(key)
        return total

    def _symlink_generation(self) -> Optional[int]:
        """Generation the ``view`` symlink currently points at, or None."""
        link = self.root_dir / "view"
        if not link.is_symlink():
            return None
        name = os.readlink(link)
        if not name.startswith("view_gen"):
            return None
        try:
            return int(name[len("view_gen"):])
        except ValueError:
            return None

    def _reconcile_publication(self) -> None:
        """Replay unfinished publications and reap stale views (P0-6).

        Runs once per process at startup, under the mutation lock.  Three
        cases:

        - journal row PREPARED/PUBLISHED: re-run the publication machinery
          (idempotent — an already-visible view skips straight to the
          commit phase, a never-built one rebuilds or fails cleanly);
        - no journal row but the symlink is newer than the db pointer: the
          crash landed in the narrow window between the (atomic) symlink
          swap and the journal write — or in a pre-journal build — so the
          view *is* what consumers saw; complete its publication rather
          than rolling visible state back;
        - otherwise the view_gen<N> directories are garbage-collected with
          the same one-generation grace the steady-state path uses.
        """
        for (gen,) in self.db.execute(
            "SELECT generation FROM publication_journal ORDER BY generation"
        ).fetchall():
            self._publish_generation(int(gen))

        # Crash debris first: a .tmp view directory can only exist here if its
        # builder died — a live builder holds this very lock while building.
        for leftover in self.root_dir.glob("view_gen*.tmp"):
            if leftover.is_dir():
                shutil.rmtree(leftover, ignore_errors=True)
            else:
                leftover.unlink(missing_ok=True)

        link_gen = self._symlink_generation()
        if link_gen is not None and link_gen > self.current_generation:
            self._publish_generation(link_gen)

        current = self.current_generation
        oldest_resume = self._oldest_resume_generation()
        for stale in sorted(self.root_dir.glob("view_gen*")):
            try:
                stale_gen = int(stale.name[len("view_gen"):])
            except ValueError:
                continue
            if (
                stale.is_dir()
                and not stale.is_symlink()
                and stale_gen != current
                and stale_gen != current - 1
                and stale_gen != link_gen
                and (stale_gen <= oldest_resume or stale_gen > current)
            ):
                self._reap(stale)

        # Snapshot pins: drop unreferenced snapshot debris left by a crash
        # between directory rename and SQLite commit (or released earlier).
        snaps_root = self.root_dir / "snapshots"
        if snaps_root.is_dir():
            live = {self._safe_pin_id(row[0]) for row in self.db.execute("SELECT pin_id FROM snapshot_pins")}
            for entry in snaps_root.iterdir():
                if not entry.is_dir():
                    continue
                if entry.name not in live:
                    self._reap(entry)

    def _publish_generation(self, generation: int) -> Path:
        """The publication state machine; caller must hold the mutation lock.

        Idempotent in every state: a fully published generation is a no-op
        returning the live view; a prepared-but-invisible one rebuilds;
        a visible-but-uncommitted one finishes the commit+retire phase.
        """
        generation = int(generation)
        journal_row = self.db.execute(
            "SELECT state FROM publication_journal WHERE generation = ?",
            (generation,),
        ).fetchone()
        state = journal_row[0] if journal_row else None
        link_gen = self._symlink_generation()
        visible = link_gen == generation

        if visible and state is None and self.current_generation >= generation:
            # COMMITTED: nothing left to do.
            return self.root_dir / "view"

        meta = self._load_metadata(generation)
        if meta is None:
            raise ValueError(
                f"no metadata registered for generation {generation}; "
                "call register_metadata first"
            )
        if not self.generation_is_complete(generation):
            raise ValueError(
                f"generation {generation} is incomplete: not all of its sealed "
                "shards are resident.  Publishing a partial view would silently "
                "shrink the sampling distribution — refuse instead."
            )
        val_meta = self._load_metadata(VAL_METADATA_GENERATION)
        if val_meta is None:
            raise ValueError(
                "no validation metadata registered (generation -1); "
                "the view requires a validation split"
            )

        if not visible:
            # PREPARED: journal first — anything after this line replays.
            self.db.execute(
                "INSERT INTO publication_journal (generation, state, updated_at) "
                "VALUES (?, 'prepared', ?) "
                "ON CONFLICT(generation) DO UPDATE SET state = 'prepared', updated_at = ?",
                (generation, time.time(), time.time()),
            )
            self._commit()

            # Rolling-cache view (cumulative snapshot): generation N's view is
            # every resident train shard born at or before N, plus validation —
            # the persistent pool as visible at this snapshot.  A shard evicted
            # by the rolling watermark stops appearing in FUTURE views, but
            # views that already linked it keep their hardlinks and their
            # cycles complete intact: snapshot membership is frozen at publish.
            # Frozen validation panel: when validation metadata lists explicit
            # shard_relpaths, only those panel shards enter the view — stray
            # resident split=1 payloads can never widen validation.
            val_panel_row = self.db.execute(
                "SELECT shards_json FROM metadata WHERE generation = ?",
                (VAL_METADATA_GENERATION,),
            ).fetchone()
            val_panel_shards = (
                set(json.loads(val_panel_row[0]))
                if val_panel_row is not None and val_panel_row[0] is not None
                else None
            )
            view_rows = [
                row
                for row in self.resident_rows()
                if (
                    row["split"] == SPLIT_TO_ID["val"]
                    and (val_panel_shards is None or row["shard_relpath"] in val_panel_shards)
                )
                or (row["split"] == SPLIT_TO_ID["train"] and row["generation"] <= generation)
            ]
            self._build_view(generation, view_rows)

            # PUBLISHED: the atomic symlink swap happened inside
            # _build_view; record it before touching anything else.
            self.db.execute(
                "UPDATE publication_journal SET state = 'published', updated_at = ? "
                "WHERE generation = ?",
                (time.time(), generation),
            )
            self._commit()

        # COMMITTED phase: flip the pointer and close the journal in one
        # transaction.  Rolling cache (persistent pool): advancing no longer
        # retires older generations — published shards stay resident until the
        # high-watermark eviction in _evict_to_quota, and their store files
        # survive because views pin the inodes they snapshot.
        self._set_current_generation(generation)
        self.db.execute(
            "DELETE FROM publication_journal WHERE generation = ?", (generation,)
        )
        self._commit()

        # Reclaim stale view directories.  view_gen<N> hardlinks the store
        # inodes, so a leftover view defeats every retirement above: the
        # unlinked store payload stays allocated on disk.  We keep the
        # current view and its immediate predecessor — a lagging
        # non-managing rank observed through the symlink may still be
        # mid-cycle on the previous generation — and drop anything older.
        # Live leases extend that grace for arbitrarily slow consumers.
        oldest_resume = self._oldest_resume_generation()
        for stale in sorted(self.root_dir.glob("view_gen*")):
            try:
                stale_gen = int(stale.name[len("view_gen"):])
            except ValueError:
                continue
            if (stale_gen <= oldest_resume and stale_gen < generation - 1
                    and stale.is_dir() and not stale.is_symlink()):
                self._reap(stale)

        # Admission owns eviction. A consumer must not mistake the producer's
        # still-open generation for debris or fail after publishing the view.
        return self.root_dir / "view"

    def close(self) -> None:
        self.db.close()
        if getattr(self, "_mutation_lock", None) is not None:
            self._mutation_lock.close()

    def __enter__(self) -> "ShardCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @property
    def current_generation(self) -> int:
        (value,) = self.db.execute(
            "SELECT value FROM cache_meta WHERE key = 'current_generation'"
        ).fetchone()
        return int(value)

    def _set_current_generation(self, generation: int) -> None:
        self.db.execute(
            "UPDATE cache_meta SET value = ? WHERE key = 'current_generation'",
            (str(int(generation)),),
        )

    def set_governance(self, governance: Mapping[str, Any]) -> None:
        """Persist the campaign governance identity (P0-4).

        The producer registers this once at startup; every published view
        embeds it in ``splits.json`` so a downloaded corpus snapshot carries
        the exact exclusion lists and policy fingerprint it was built with,
        and any drift between offline ingest and streaming is detectable.
        The value never changes within a campaign — rewriting it with a
        different payload raises.
        """
        payload = json.dumps(dict(governance), sort_keys=True)
        row = self.db.execute(
            "SELECT value FROM cache_meta WHERE key = 'governance'"
        ).fetchone()
        if row is not None and row[0] != payload:
            raise ValueError(
                "governance mismatch: cache already registered a different "
                "policy fingerprint — refuse to mix governance regimes in "
                "one cache"
            )
        self.db.execute(
            "INSERT OR IGNORE INTO cache_meta (key, value) VALUES ('governance', ?)",
            (payload,),
        )
        self._commit()

    def governance(self) -> Dict[str, Any]:
        row = self.db.execute(
            "SELECT value FROM cache_meta WHERE key = 'governance'"
        ).fetchone()
        return json.loads(row[0]) if row is not None else {}

    def usage_bytes(self) -> int:
        (total,) = self.db.execute(
            "SELECT COALESCE(SUM(size_bytes), 0) FROM shards WHERE state = 'resident'"
        ).fetchone()
        return int(total)

    def resident_rows(self) -> List[Dict[str, Any]]:
        cur = self.db.execute(
            """SELECT shard_relpath, split, channel_bucket, n_rows, size_bytes,
                      payload_sha256, manifest_relpath, manifest_size,
                      manifest_sha256, generation
                 FROM shards WHERE state = 'resident' ORDER BY shard_relpath"""
        )
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def _protected(self, split: int, generation: int) -> bool:
        """Validation shards and active/future-active train shards never evict."""
        if split == SPLIT_TO_ID["val"]:
            return True
        return generation <= self.current_generation

    def _evict_to_quota(
        self, needed_bytes: int = 0, exclude_generation: Optional[int] = None,
        *, physical_bytes: Optional[int] = None,
    ) -> List[str]:
        """Drop shards until quota holds: debris first, then rolling eviction.

        Rolling cache (persistent pool): two victim phases.
        Phase 1 is unregistered prefetch debris and crash leftovers, farthest-
        future first — never part of the committed corpus, so dropping it
        loses nothing.  Phase 2 is the high-watermark rolling eviction of the
        registered pool: oldest birth generation first, everything except the
        active generation and unpublished prefetch.  Frozen snapshot views
        hardlink their members' inodes, so unlinked-but-linked shards remain
        readable to in-flight cycles until their view rotates away — eviction
        never corrupts a published snapshot, it only shrinks what FUTURE
        snapshots contain. Under physical pressure, skip inodes pinned by
        any view: unlinking the store entry cannot recover their space.
        When even the irreducible working set (validation, active and prefetch)
        exceeds the quota, :class:`CachePressureError` is the correct
        fail-loud outcome.
        Ties break toward larger shards (fewer evictions for the same space).

        ``exclude_generation`` protects the generation currently being
        admitted: without it, incremental prefetch of a generation that does
        not fit the spare quota would evict that same generation's earlier
        shards — bandwidth churn that can never complete.  Failing loudly
        with :class:`CachePressureError` beats silent self-eviction.
        Returns the relpaths evicted.
        """
        evicted: List[str] = []
        pinned = self._pinned_relpaths()
        allocation = needed_bytes if physical_bytes is None else physical_bytes
        projected = self.usage_bytes() + needed_bytes
        target = self.quota_bytes
        if projected > target and self.physical_high_watermark is not None:
            # Shrink the next snapshot while logical space, not actual free
            # space, is the limiting factor. Its predecessors still pin data.
            target = int(target * self.physical_low_watermark / self.physical_high_watermark)
        while True:
            usage = shutil.disk_usage(self.store_dir)
            free = usage.free - allocation
            floor = self.disk_reserve_bytes
            goal = floor
            if self.physical_high_watermark is not None:
                high_free = usage.total - int(usage.total * self.physical_high_watermark)
                low_free = usage.total - int(usage.total * self.physical_low_watermark)
                floor = max(floor, high_free)
                self._reclaiming = free <= high_free or (self._reclaiming and free < low_free)
                goal = max(floor, low_free) if self._reclaiming else floor
            if projected <= target and free >= goal:
                return evicted
            rows = self.db.execute(
                """SELECT shard_relpath, split, generation, size_bytes, manifest_relpath
                     FROM shards WHERE state = 'resident'
                     ORDER BY ABS(generation - ?) DESC, size_bytes DESC""",
                (self.current_generation,),
            ).fetchall()
            victim = None
            # Phase 1 — unregistered debris (prefetch overshoot, crash
            # leftovers).  Not yet part of the corpus: dropping it never
            # shrinks training data.  Farthest-from-current first, larger
            # shards first (the row ordering above).
            if free < floor or (free < goal and projected <= target):
                rows = [r for r in rows if (self.store_dir / r[0]).stat().st_nlink == 1]
            for rel, split, gen, _size, _mrel in rows:
                if (
                    split != SPLIT_TO_ID["val"]
                    and gen != exclude_generation
                    and rel not in pinned
                    and self.db.execute(
                        "SELECT 1 FROM metadata WHERE generation = ?", (int(gen),)
                    ).fetchone() is None
                ):
                    victim = (rel, _mrel)
                    break
            # Phase 2 — rolling eviction of the committed corpus at the high
            # watermark: oldest birth generation first, never within the
            # active+grace window.  Frozen per-generation views hardlink the
            # inode, so already-published snapshots keep the victim intact;
            # only future views lose it — the sliding part of rolling cache.
            # Victim safety analysis: frozen snapshot views hardlink every
            # shard they contain, so ANY already-published shard can be
            # unlinked from the store without corrupting in-flight cycles —
            # the inode survives in the view until that view rotates away.
            # What eviction must NOT touch: shards of generations not yet
            # published (they would silently never join the corpus) and the
            # ACTIVE generation (it must still enter future snapshots — this
            # is what makes a too-small quota fail loud instead of training
            # on an ever-shrinking sliver).
            if victim is None and not self.append_only:
                active = self.current_generation
                rolling = sorted(
                    (
                        (rel, _mrel, gen)
                        for rel, split, gen, _size, _mrel in rows
                        if (
                            split != SPLIT_TO_ID["val"]
                            and gen != exclude_generation
                            and rel not in pinned
                            and 0 <= gen < active
                            and self.db.execute(
                                "SELECT 1 FROM metadata WHERE generation = ?", (int(gen),)
                            ).fetchone() is not None
                        )
                    ),
                    key=lambda entry: entry[2],
                )
                if rolling:
                    victim = (rolling[0][0], rolling[0][1])
            if victim is None:
                # A low watermark is a target, not a reason to deadlock
                # when the working set is pinned and the hard limits hold.
                if free >= floor and projected <= self.quota_bytes:
                    return evicted
                over = max(projected - self.quota_bytes, floor - free)
                pin_note = f" ({len(pinned)} durably pinned shard(s) protected)" if pinned else ""
                raise CachePressureError(
                    f"cannot free {over} bytes: only validation, the active "
                    f"generation (gen {self.current_generation}) and unpublished/"
                    f"in-admission shards remain resident{pin_note} — the irreducible "
                    "working set exceeds quota; increase quota_bytes or shrink "
                    "generation size"
                )
            rel, mrel = victim
            (self.store_dir / rel).unlink(missing_ok=True)
            (self.store_dir / mrel).unlink(missing_ok=True)
            self.db.execute(
                "UPDATE shards SET state = 'evicted' WHERE shard_relpath = ?", (rel,)
            )
            self._commit()
            evicted.append(rel)
            projected -= next(row[3] for row in rows if row[0] == rel)

    # ------------------------------------------------------------------
    # admission

    @_serialized
    def admit(
        self,
        shard_index_row: Mapping[str, Any],
        payload_src: Union[str, Path],
        manifest_src: Union[str, Path],
    ) -> AdmissionResult:
        """Verify-once and install one shard + manifest into the cache.

        ``shard_index_row`` carries the producer's expectations (size, SHA-256,
        split, bucket, generation).  Re-admitting an already resident shard with
        a matching hash is a no-op that performs no hashing — this is the
        verify-once guarantee.  A hash mismatch on re-admission means the
        producer changed the shard content under a stable name, which is a
        contract violation and raises.
        """
        rel = str(shard_index_row["shard_relpath"])
        payload_src = Path(payload_src)
        manifest_src = Path(manifest_src)
        size = int(shard_index_row["size_bytes"])
        expected_hash = str(shard_index_row["payload_sha256"])

        existing = self.db.execute(
            "SELECT payload_sha256, state FROM shards WHERE shard_relpath = ?", (rel,)
        ).fetchone()
        if existing is not None and existing[1] == "resident":
            if existing[0] != expected_hash:
                raise ValueError(
                    f"shard {rel} re-admitted with a different payload hash: "
                    "shard names are immutable per generation"
                )
            return AdmissionResult(rel, already_present=True, hash_performed=False, evicted=[])

        # Size is checked before hashing: a truncated transfer fails fast.
        actual_size = payload_src.stat().st_size
        if actual_size != size:
            raise ValueError(
                f"shard payload size mismatch for {rel}: index says {size}, source has {actual_size}"
            )
        msize = int(shard_index_row["manifest_size"])
        actual_msize = manifest_src.stat().st_size
        if actual_msize != msize:
            raise ValueError(
                f"manifest size mismatch for {rel}: index says {msize}, source has {actual_msize}"
            )

        hash_performed = False
        if self.verify_hashes:
            actual_hash = _sha256_file(payload_src)
            hash_performed = True
            if actual_hash != expected_hash:
                raise ValueError(
                    f"payload SHA-256 mismatch for {rel}: index says {expected_hash}, "
                    f"source hashes to {actual_hash}"
                )
            actual_mhash = _sha256_file(manifest_src)
            if actual_mhash != str(shard_index_row["manifest_sha256"]):
                raise ValueError(
                    f"manifest SHA-256 mismatch for {shard_index_row['manifest_relpath']}"
                )

        generation = int(shard_index_row["generation"])
        store_device = self.store_dir.stat().st_dev

        def needs_copy(src):
            return self.install_mode == "copy" or src.stat().st_dev != store_device

        # Staging already occupies disk. Charge both files for copies, but
        # no second payload allocation for links within this filesystem.
        allocation = (size if needs_copy(payload_src) else 0) + (msize if needs_copy(manifest_src) else 0)
        evicted = self._evict_to_quota(size, generation, physical_bytes=allocation)

        payload_dst = self.store_dir / rel
        payload_dst.parent.mkdir(parents=True, exist_ok=True)
        def install(src: Path, dst: Path) -> None:
            if self.install_mode in ("link", "auto"):
                try:
                    dst.unlink(missing_ok=True)
                    os.link(src, dst)
                    return
                except OSError:
                    if self.install_mode == "link":
                        raise
                    if not needs_copy(src):
                        evicted.extend(self._evict_to_quota(
                            size, generation, physical_bytes=src.stat().st_size
                        ))
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)

        install(payload_src, payload_dst)

        mrel = str(shard_index_row["manifest_relpath"])
        manifest_dst = self.store_dir / mrel
        manifest_dst.parent.mkdir(parents=True, exist_ok=True)
        install(manifest_src, manifest_dst)

        self.db.execute(
            """INSERT OR REPLACE INTO shards
                 (shard_relpath, split, channel_bucket, n_rows, size_bytes,
                  payload_sha256, manifest_relpath, manifest_size, manifest_sha256,
                  generation, state, verified, admitted_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'resident', ?, ?)""",
            (
                rel,
                int(shard_index_row["split"]),
                int(shard_index_row["channel_bucket"]),
                int(shard_index_row["n_rows"]),
                size,
                expected_hash,
                mrel,
                msize,
                str(shard_index_row["manifest_sha256"]),
                int(shard_index_row["generation"]),
                1 if self.verify_hashes else 0,
                time.time(),
            ),
        )
        self._commit()
        return AdmissionResult(
            rel, already_present=False, hash_performed=hash_performed, evicted=evicted
        )

    @_serialized
    def register_metadata(
        self,
        generation: int,
        recordings_rows: Sequence[Mapping[str, Any]],
        subjects: Sequence[str],
        config: Mapping[str, Any],
        shard_relpaths: Optional[Sequence[str]] = None,
        record_keys: Optional[Sequence[str]] = None,
        record_statuses: Optional[Mapping[str, str]] = None,
        record_reasons: Optional[Mapping[str, Optional[str]]] = None,
        usage_writer_tag: Optional[str] = None,
    ) -> None:
        """Register one generation's recordings rows, subjects and preprocessing config.

        Use ``generation = -1`` for validation metadata, which persists across
        all generation boundaries.  ``subjects`` are the canonical subject ids
        of the split this metadata describes (train subjects for generation
        metadata, val subjects for the validation sentinel).

        ``shard_relpaths`` is the full sealed-shard list of the generation.
        When given, it defines *completeness*: the generation is complete only
        once every listed shard is resident in the cache, and
        :meth:`advance_generation` refuses to publish an incomplete view.  The
        producer always passes it; omitting it degrades completeness to
        metadata-registered-only (fine for validation corpora admitted in one
        shot).

        ``usage_writer_tag`` merges the writer's pending subject usage into the
        committed ledger inside this same transaction: a crash before commit
        rolls keys, metadata AND usage back together, so re-ingesting the
        generation re-charges its usage exactly once (P0-1).
        """
        config = dict(config)
        if int(generation) == VAL_METADATA_GENERATION and self.validation_panel_hash():
            raise InfraError("cannot replace frozen validation metadata")
        fp = config.setdefault("preprocess_fingerprint", preprocess_fingerprint(config))
        prior = self.db.execute("SELECT config_json FROM metadata LIMIT 1").fetchone()
        if prior and json.loads(prior[0]).get("preprocess_fingerprint", fp) != fp:
            raise InfraError("preprocess fingerprint mismatch across generations")
        if int(generation) >= 0 and self.db.execute(
            "SELECT 1 FROM metadata WHERE generation = ?", (int(generation),)
        ).fetchone() is not None:
            raise InfraError(
                f"generation {int(generation)} metadata is already registered; "
                "refusing INSERT OR REPLACE on an immutable generation"
            )
        self.db.execute(
            "INSERT OR REPLACE INTO metadata (generation, recordings_json, subjects_json, config_json, shards_json)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                int(generation),
                json.dumps(list(recordings_rows)),
                json.dumps(sorted(str(s) for s in subjects)),
                json.dumps(dict(config), sort_keys=True),
                json.dumps(sorted(str(s) for s in shard_relpaths))
                if shard_relpaths is not None
                else None,
            ),
        )
        if record_keys:
            # Exactly-once recording commit, atomic with the generation's
            # metadata: a producer crash *before* this commit leaves neither
            # the metadata nor the keys behind, so restarting re-ingests the
            # unfinished generation's recordings instead of losing them.
            record_statuses = record_statuses or {}
            record_reasons = record_reasons or {}
            committed_at = time.time()
            self.db.executemany(
                "INSERT OR IGNORE INTO committed_recordings"
                " (recording_key, generation, committed_at, status, reason) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        str(key),
                        int(generation),
                        committed_at,
                        str(record_statuses.get(key, "SUCCESS")),
                        record_reasons.get(key),
                    )
                    for key in record_keys
                ],
            )
        if usage_writer_tag is not None:
            self._commit_pending_usage(usage_writer_tag)
        self._commit()

    def committed_recording_keys(self) -> frozenset:
        """All recording keys ever committed through registered generations."""
        return frozenset(
            row[0] for row in self.db.execute("SELECT recording_key FROM committed_recordings")
        )

    # ------------------------------------------------------------------
    # subject-budget usage accounting (P0-1)

    def charge_subject_usage(self, writer_tag: str, subject: str, delta: int) -> None:
        """Charge ``delta`` windows of budget usage to ``subject`` as pending
        usage owned by ``writer_tag``.  Own transaction per charge: a crash
        leaves pending usage behind, which restart cleanup either rolls back
        (uncommitted generation) or carries forward."""
        self.db.execute(
            """INSERT INTO pending_subject_usage (writer_tag, subject, windows)
                 VALUES (?, ?, ?)
                 ON CONFLICT (writer_tag, subject) DO UPDATE
                   SET windows = windows + excluded.windows""",
            (str(writer_tag), str(subject), int(delta)),
        )
        self._commit()

    def usage_totals(self) -> Dict[str, int]:
        """committed + pending usage per subject — the enforcement total."""
        totals: Dict[str, int] = {}
        for subject, windows in self.db.execute(
            "SELECT subject, windows FROM committed_subject_usage"
        ):
            totals[subject] = int(windows)
        for _tag, subject, windows in self.db.execute(
            "SELECT writer_tag, subject, windows FROM pending_subject_usage"
        ):
            totals[subject] = totals.get(subject, 0) + int(windows)
        return totals

    def rollback_pending_usage(self, writer_tag: str, commit: bool = True) -> int:
        """Drop pending usage of ``writer_tag`` — the generation that charged
        it was abandoned, so re-ingestion must not see it already spent.
        Returns windows rolled back (for logging)."""
        rows = self.db.execute(
            "SELECT COALESCE(SUM(windows), 0) FROM pending_subject_usage WHERE writer_tag = ?",
            (str(writer_tag),),
        ).fetchone()
        self.db.execute(
            "DELETE FROM pending_subject_usage WHERE writer_tag = ?", (str(writer_tag),)
        )
        if commit:
            self._commit()
        return int(rows[0])

    def _commit_pending_usage(self, writer_tag: str) -> None:
        """Merge ``writer_tag``'s pending usage into committed usage.

        NO commit here — must run inside register_metadata's transaction so
        recording keys, generation metadata and subject usage land or roll
        back together (exactly-once, P0-1)."""
        rows = self.db.execute(
            "SELECT subject, windows FROM pending_subject_usage WHERE writer_tag = ?",
            (str(writer_tag),),
        ).fetchall()
        for subject, windows in rows:
            self.db.execute(
                """INSERT INTO committed_subject_usage (subject, windows)
                     VALUES (?, ?)
                     ON CONFLICT (subject) DO UPDATE
                       SET windows = windows + excluded.windows""",
                (subject, int(windows)),
            )
        self.db.execute(
            "DELETE FROM pending_subject_usage WHERE writer_tag = ?", (str(writer_tag),)
        )

    # ------------------------------------------------------------------
    # generation advancement & view publication

    def _load_metadata(self, generation: int) -> Optional[Tuple[list, list, dict]]:
        row = self.db.execute(
            "SELECT recordings_json, subjects_json, config_json FROM metadata WHERE generation = ?",
            (int(generation),),
        ).fetchone()
        if row is None:
            return None
        return json.loads(row[0]), json.loads(row[1]), json.loads(row[2])

    def validation_panel_hash(self, rows=None, subjects=None) -> Optional[str]:
        row = self.db.execute("SELECT value FROM cache_meta WHERE key='validation_panel'").fetchone()
        if not row:
            return None
        panel = json.loads(row[0])
        digest = panel.get("validation_panel_sha256")
        if digest and digest != self.panel_digest(panel):
            raise InfraError("validation panel SHA-256 mismatch")
        if digest and rows is not None:
            hashes = {r["shard_relpath"]: [r["payload_sha256"], r["manifest_sha256"]]
                      for r in rows if r["split"] == SPLIT_TO_ID["val"]}
            if hashes != panel["shard_hashes"] or sorted(subjects) != panel["subjects"]:
                raise InfraError("published validation membership differs from frozen panel")
        return digest

    @staticmethod
    def panel_digest(panel: Mapping[str, Any]) -> str:
        identity = {k: panel[k] for k in (
            "campaign", "dataset_ids", "subjects", "window_ids", "shard_hashes"
        )}
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def validation_ready(self) -> bool:
        if not self.generation_is_complete(VAL_METADATA_GENERATION):
            return False
        required = self.db.execute(
            "SELECT 1 FROM cache_meta WHERE key='validation_required'"
        ).fetchone()
        return not required or bool(self.validation_panel_hash())

    def ready_generations(self, after: int) -> Dict[int, int]:
        """Count tokens only for complete, resident, unpublished train sets."""
        rows = self.db.execute(
            """SELECT generation, config_json, shards_json FROM metadata
               WHERE generation > ? ORDER BY generation""", (max(-1, after),)
        )
        resident = {r[0] for r in self.db.execute(
            "SELECT shard_relpath FROM shards WHERE state='resident' AND split=0 AND generation>?",
            (after,),
        )}
        return {int(g): int(json.loads(cfg).get("valid_tokens", 0))
                for g, cfg, shards in rows if resident.issuperset(json.loads(shards or "[]"))}

    def generation_is_complete(self, generation: int) -> bool:
        """True when metadata is registered and every shard it lists is resident."""
        row = self.db.execute(
            "SELECT shards_json FROM metadata WHERE generation = ?", (int(generation),)
        ).fetchone()
        if row is None:
            return False
        if row[0] is None:
            # No shard list registered: metadata-only completeness.
            return True
        expected = json.loads(row[0])
        if not expected:
            return True
        resident = {
            row[0]
            for row in self.db.execute(
                "SELECT shard_relpath FROM shards WHERE state = 'resident'"
            ).fetchall()
        }
        return all(rel in resident for rel in expected)

    @_serialized
    def retire_generation(self, generation: int) -> List[str]:
        """Forcibly evict every resident train shard of ``generation``.

        The producer uses this for *abandoned* generations: a generation whose
        metadata was never registered because the producer crashed
        mid-production.  Abandoned shards must not linger — they occupy quota.
        The generation number is reused by the restarted producer, so the
        pending subject usage charged to ``train:{generation}`` is rolled back
        in the same transaction: without this the re-ingested records would be
        charged twice or wrongly rejected as over-budget (P0-1).
        Returns the relpaths dropped.
        """
        rows = self.db.execute(
            """SELECT shard_relpath, manifest_relpath FROM shards
                 WHERE state = 'resident' AND split = ? AND generation = ?""",
            (SPLIT_TO_ID["train"], int(generation)),
        ).fetchall()
        dropped = []
        pinned = self._pinned_relpaths()
        for rel, mrel in rows:
            if rel in pinned:
                continue
            (self.store_dir / rel).unlink(missing_ok=True)
            (self.store_dir / mrel).unlink(missing_ok=True)
            self.db.execute(
                "UPDATE shards SET state = 'retired' WHERE shard_relpath = ?", (rel,)
            )
            dropped.append(rel)
        self.rollback_pending_usage(f"train:{int(generation)}", commit=False)
        self._commit()
        return dropped

    def next_complete_generation(self) -> Optional[int]:
        """Smallest registered-and-complete generation ahead of the current one.

        Incomplete generations are skipped, never advanced into — a partial
        generation exists only when the producer crashed mid-generation, and
        such generations are abandoned by design (generation numbers are
        monotonic, never reused).
        """
        if self.db.execute("SELECT 1 FROM cache_meta WHERE key='catalog_replay'").fetchone():
            nxt = max(-1, self.current_generation) + 1
            return nxt if self.generation_is_complete(nxt) else None
        rows = self.db.execute(
            "SELECT generation FROM metadata WHERE generation > ? ORDER BY generation ASC",
            # Clamp at -1: validation rows live at generation -1 and must never
            # be treated as an advanceable train generation, which matters
            # while the current-generation sentinel is still -2 (unpublished).
            (max(self.current_generation, -1),),
        ).fetchall()
        for (gen,) in rows:
            if self.generation_is_complete(gen):
                return int(gen)
        return None

    def try_advance(self, strict_determinism: bool = False) -> Optional[Path]:
        """Advance to the next complete generation, or report starvation.

        Called by the trainer at cycle boundaries.  Returns the new view path
        on advancement, or ``None`` when no complete generation exists —
        the **replay-padding** default: the consumer keeps re-sampling the
        current generation while the producer catches up.  With
        ``strict_determinism`` starvation raises instead, because replay
        breaks exact-reproducibility accounting.
        """
        # No view is possible before validation exists — treat it as
        # starvation rather than erroring, since the streaming producer
        # legitimately registers early train generations while validation is
        # still being filled.
        nxt = self.next_complete_generation() if self.validation_ready() else None
        if nxt is None:
            if strict_determinism:
                raise GenerationStarvationError(
                    f"no complete generation beyond {self.current_generation}: "
                    "the producer is starved; strict determinism forbids replay-padding"
                )
            return None
        return self.advance_generation(nxt)

    def advance_generation(self, generation: int) -> Path:
        """Publish the training view for ``generation`` and retire older shards.

        Ordering is the safety invariant: the new view is fully built and
        atomically swapped in *before* any retired payload is unlinked, so a
        sampling cycle in flight never observes a missing shard.  The whole
        mutation runs under the cross-process mutation lock and inside the
        publication journal (P0-6): a crash at any point is replayed or
        completed by startup reconciliation, never half-visible.
        Returns the view path.
        """
        generation = int(generation)
        if generation < self.current_generation:
            raise ValueError(
                f"cannot advance backwards: current generation is {self.current_generation}"
            )
        with self._mutation_locked():
            if not self.validation_ready():
                raise ValueError("no complete validation metadata or frozen validation panel")
            # Re-check under the lock: another process may have completed
            # this very advance while we waited.
            if generation == self.current_generation and self._symlink_generation() == generation:
                journal_row = self.db.execute(
                    "SELECT 1 FROM publication_journal WHERE generation = ?",
                    (generation,),
                ).fetchone()
                if journal_row is None:
                    return self.root_dir / "view"
            return self._publish_generation(generation)

    def _build_view(self, generation: int, rows: List[Dict[str, Any]]) -> Path:
        """Materialize a complete layer2_v2 corpus layout and swap it in atomically."""
        final = self.root_dir / f"view_gen{generation}"
        # Build in a temporary directory and rename into place: a view_gen<N>
        # directory then only ever exists complete — a crash mid-build leaves
        # the .tmp directory the startup cleanup reaps, and a leftover
        # complete-but-unpublished final dir is rebuilt-from-scratch safe
        # because rename replaces it atomically.
        target = self.root_dir / f"view_gen{generation}.tmp"
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)

        # The view must use the producer's manifest format: per-shard
        # manifests are hardlinks, and readers pick one format for the whole
        # corpus from build_meta.  Derive it from the manifest extensions and
        # require uniformity.
        fmts = {
            str(row["manifest_relpath"]).rsplit(".", 1)[-1] for row in rows
        }
        if len(fmts) > 1:
            raise ValueError(f"mixed manifest formats in view inputs: {sorted(fmts)}")
        fmt = fmts.pop() if fmts else ("parquet" if _pyarrow_available() else "jsonl")
        ext = "parquet" if fmt == "parquet" else "jsonl"

        # Payloads + per-shard manifests hardlink the verified store inodes.
        index_rows: List[Dict[str, Any]] = []
        for row in sorted(rows, key=lambda r: r["shard_relpath"]):
            _link_or_copy(self.store_dir / row["shard_relpath"], target / row["shard_relpath"])
            _link_or_copy(
                self.store_dir / row["manifest_relpath"], target / row["manifest_relpath"]
            )
            index_rows.append({key: row[key] for key in (
                "shard_relpath", "split", "channel_bucket", "n_rows", "size_bytes",
                "payload_sha256", "manifest_relpath", "manifest_size", "manifest_sha256",
                "generation",
            )})

        # Merge recordings + subjects across the generations present in the view.
        recordings: Dict[int, Dict[str, Any]] = {}
        train_subjects: set[str] = set()
        config: Optional[dict] = None
        generations_present = sorted(
            {int(row["generation"]) for row in rows if row["split"] == SPLIT_TO_ID["train"]}
        )
        for gen in generations_present + [VAL_METADATA_GENERATION]:
            meta = self._load_metadata(gen)
            if meta is None:
                continue
            rec_rows, subjects, cfg = meta
            for rec in rec_rows:
                rec_id = int(rec["recording_id"])
                if rec_id in recordings:
                    raise ValueError(
                        f"duplicate recording_id {rec_id} across generations: "
                        "the producer must keep recording ids globally unique"
                    )
                recordings[rec_id] = dict(rec)
            if gen == VAL_METADATA_GENERATION:
                val_subjects = set(subjects)
            else:
                train_subjects.update(subjects)
                config = cfg
        overlap = train_subjects & val_subjects
        if overlap:
            raise ValueError(
                f"train/val subject overlap in merged view: {sorted(overlap)[:5]}"
            )
        if config is None:
            raise ValueError(f"no train metadata found for generation {generation}")

        recordings_rows = [recordings[k] for k in sorted(recordings)]
        # Older caches and standalone imports may have writer-local indices.
        # Resolve them once per recording, never by assigning IDs in view order.
        registry = IdAllocator(db=self.db)
        identity = {"dataset": {}, "subject": {}}
        with self._db_txn():
            for rec in recordings_rows:
                for kind, field in (("dataset", "dataset_id"), ("subject", "canonical_subject_id")):
                    uid = rec[field]
                    idx = registry._index(kind, uid)
                    rec[kind + "_index"] = identity[kind][uid] = idx
        counts_windows = sum(int(row["n_rows"]) for row in rows)
        by_split: Dict[str, int] = {}
        by_bucket: Dict[str, int] = {}
        # Shards are single-bucket, so window counts per bucket come straight
        # from the index rows — no manifest parsing needed to publish a view.
        for row in rows:
            split_name = ID_TO_SPLIT[int(row["split"])]
            by_split[split_name] = by_split.get(split_name, 0) + int(row["n_rows"])
            b = str(int(row["channel_bucket"]))
            by_bucket[b] = by_bucket.get(b, 0) + int(row["n_rows"])

        index_path = target / f"shard_index.{ext}"
        recordings_path = target / f"recordings.{ext}"
        _write_table(index_rows, index_path, fmt)
        _write_table(recordings_rows, recordings_path, fmt)

        # Governance travels with the published view (P0-4): the exclusion
        # lists and policy fingerprint are facts of the cache the producer
        # registered, so a downstream snapshot can audit exactly which
        # patients/benchmarks were held out instead of trusting an empty
        # array.
        governance = self.governance()
        splits_payload = {
            "train_subjects": sorted(train_subjects),
            "val_subjects": sorted(val_subjects),
            "heldout_datasets": list(governance.get("heldout_datasets", [])),
            "heldout_subject_ids": list(governance.get("heldout_subject_ids", [])),
            "governance_fingerprint": governance.get("governance_fingerprint"),
        }
        splits_path = target / "splits.json"
        splits_path.write_text(
            json.dumps(splits_payload, indent=2, sort_keys=True), encoding="utf-8"
        )

        meta_out = {
            "version": LAYER2_VERSION,
            "manifest_format": fmt,
            "shard_index_file": index_path.name,
            "recordings_file": recordings_path.name,
            "splits_file": splits_path.name,
            "target_sfreq": float(config["target_sfreq"]),
            "window_seconds": float(config["window_seconds"]),
            "window_samples": int(config["window_samples"]),
            "max_abs_uv": float(config["max_abs_uv"]),
            "shard_index_sha256": _sha256_file(index_path),
            "recordings_sha256": _sha256_file(recordings_path),
            "splits_sha256": _sha256_file(splits_path),
            "generation": generation,
            "validation_panel_sha256": self.validation_panel_hash(rows, val_subjects),
            "campaign_id": self.db.execute("SELECT value FROM cache_meta WHERE key='campaign_id'").fetchone()[0],
            "identity_registry": identity,
            "preprocess_fingerprint": config.get("preprocess_fingerprint"),
            "counts": {
                "recordings": len(recordings_rows),
                "windows": counts_windows,
                "shards": len(index_rows),
                "by_bucket": by_bucket,
                "by_split": by_split,
            },
        }
        (target / "build_meta.json").write_text(
            json.dumps(meta_out, indent=2, sort_keys=True), encoding="utf-8"
        )

        # Install the completed build atomically: rename over any stale
        # unpublished view_gen<N> from an earlier crashed attempt.
        if final.exists():
            self._reap(final)
            if final.exists():
                raise InfraError("cannot replace a leased snapshot")
        os.rename(target, final)

        # Atomic swap: `view` is a symlink; os.replace on a symlink is atomic.
        link = self.root_dir / "view"
        tmp_link = self.root_dir / "view.tmplink"
        tmp_link.unlink(missing_ok=True)
        os.symlink(final.name, tmp_link)
        os.replace(tmp_link, link)
        return link

    def stats(self) -> Dict[str, Any]:
        """Quota and residency snapshot for monitoring/tests."""
        rows = self.db.execute(
            "SELECT state, generation, COUNT(*), SUM(size_bytes) FROM shards GROUP BY state, generation"
        ).fetchall()
        by: Dict[str, Dict[str, Any]] = {}
        for state, gen, count, size in rows:
            key = f"{state}:gen{gen}"
            by[key] = {"shards": int(count), "bytes": int(size or 0)}
        return {
            "usage_bytes": self.usage_bytes(),
            "quota_bytes": self.quota_bytes,
            "current_generation": self.current_generation,
            "groups": by,
        }
