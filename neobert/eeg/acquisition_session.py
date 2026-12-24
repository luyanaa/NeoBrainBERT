"""Producer-owned acquisition journal, independent liveness and bounded raw staging.

Raw files belong to a bundle until *every chunk* of that bundle reaches a
terminal commit, and the producer may seal a generation early when raw
staging would otherwise overflow.  Sealing commits the generation's
recordings and releases their raw files, so a raw cap smaller than one full
generation is slow, not a deadlock.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import tempfile

from .acquire import AcquisitionError, _source_release, acquire_recording
from .stream_config import resolve_growing_config


class AcquisitionSession:
    def __init__(self, producer):
        self.producer = producer
        cfg = producer.stream_cfg
        self.interval = float(cfg.get("heartbeat_interval_seconds", 15))
        if self.interval <= 0:
            raise ValueError("heartbeat interval must be positive")
        self.path = producer.cache_dir / "producer_status.json"
        self._main_db = producer.cache.db
        self._db_path = self._main_db.execute("PRAGMA database_list").fetchone()[2]
        self._worker = threading.local()
        self.network_limit = cfg.get("network_quota_bytes")
        fraction = float(cfg.get("raw_staging_fraction", 0) or 0)
        if fraction and not 0.0 < fraction < 1.0:
            raise ValueError("raw_staging_fraction must be in (0, 1)")
        raw = int(cfg.get("raw_quota_bytes") or 0)
        if raw < 0:
            raise ValueError("raw_quota_bytes must be nonnegative")
        if fraction:
            for spec in producer._specs:
                acq = spec.get("acquire") or {}
                if acq.get("mode") != "streaming":
                    continue
                probe = Path(acq.get("mirror_dir") or ".").expanduser().resolve()
                while not probe.exists():
                    probe = probe.parent
                cap = max(1, int(shutil.disk_usage(probe).total * fraction))
                raw = min(raw or cap, cap)
        self.raw_limit = raw or None
        self.raw_high = int(cfg.get("raw_high_watermark", max(1, raw * 9 // 10)))
        if ("raw_high_watermark" in cfg or raw) and not 0 < self.raw_high <= raw:
            raise ValueError("raw_high_watermark must be a positive byte count <= raw quota")
        self.reserve_bytes = producer.cache.disk_reserve_bytes
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS acquisitions (
                 uid TEXT PRIMARY KEY, logical_uid TEXT, paths TEXT NOT NULL,
                 size INTEGER NOT NULL, chunks INTEGER NOT NULL DEFAULT 0,
                 received INTEGER NOT NULL DEFAULT 0, released INTEGER NOT NULL DEFAULT 0)"""
        )
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(acquisitions)")}
        for column, ddl in (
            ("chunks", "ALTER TABLE acquisitions ADD COLUMN chunks INTEGER NOT NULL DEFAULT 0"),
            ("logical_uid", "ALTER TABLE acquisitions ADD COLUMN logical_uid TEXT"),
        ):
            if column not in columns:
                self.db.execute(ddl)
        self.db.execute("CREATE INDEX IF NOT EXISTS staged_raw ON acquisitions(size) WHERE released=0")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS recording_revisions (logical_uid TEXT PRIMARY KEY, uid TEXT NOT NULL)"
        )
        self.db.commit()
        self.growing = resolve_growing_config(cfg) is not None
        self.status = dict(
            state="starting", last_progress_at=time.time(), bytes_received=0,
            finished=False,
        )
        self.error = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    @property
    def db(self):
        return getattr(self._worker, "db", self._main_db)

    def prefetch(self, bundle):
        # The worker thread owns its SQLite connection; WAL keeps the main
        # connection's writes visible without sharing a handle.
        db = self._worker.db = sqlite3.connect(self._db_path, timeout=60)
        try:
            return self.fetch(bundle)
        finally:
            db.close()

    # ------------------------------------------------------------------
    # quota / completeness

    def _used(self, uid, pending_uid="") -> int:
        # Exclude a retry's own .part and reserve an in-flight fetch exactly
        # once, regardless of whether the worker has reached its INSERT yet.
        return self.db.execute(
            "SELECT coalesce(sum(size), 0) FROM acquisitions "
            "WHERE released=0 AND uid NOT IN (?, ?)", (uid, pending_uid)
        ).fetchone()[0]

    def would_block(self, bundle, pending=None) -> bool:
        if not self.raw_limit:
            return False
        used = self._used(bundle.source_key, pending.source_key if pending else "")
        if pending:
            used += pending.projected_bytes
        return used > 0 and used + bundle.projected_bytes > self.raw_high

    def at_high_watermark(self, pending_uid=""):
        return self.raw_limit is not None and self._used("", pending_uid) >= self.raw_high

    def staged(self, uid):
        return self.db.execute(
            "SELECT 1 FROM acquisitions WHERE uid=? AND released=0", (uid,)
        ).fetchone() is not None

    def done(self, uid: str) -> bool:
        """Bundle fully processed: released, or its single-record key committed."""
        row = self.db.execute(
            "SELECT released FROM acquisitions WHERE uid = ?", (uid,)
        ).fetchone()
        if row is not None and row[0]:
            return True
        return self.db.execute(
            "SELECT 1 FROM committed_recordings WHERE recording_key = ?", (uid,)
        ).fetchone() is not None

    def pin_index(self, spec, bundles):
        """Check the whole selected index before skipping or fetching any member.

        Limits can grow and mirrors can move, but a release, reader recipe
        or already planned file revision cannot change during a campaign.
        """
        if self.db.execute("SELECT 1 FROM acquisitions WHERE logical_uid IS NULL LIMIT 1").fetchone():
            raise AcquisitionError("legacy unversioned acquisition ledger; start a fresh cache")
        release = _source_release(spec["acquire"])
        reader = {k: v for k, v in spec.items() if k not in ("acquire", "enabled", "max_files")}
        recipe = hashlib.sha256(json.dumps([release, reader], sort_keys=True, default=str).encode()).hexdigest()
        key = "acquisition_recipe:" + str(spec.get("name") or spec["dataset_id"])
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO cache_meta VALUES (?, ?)", (key, recipe))
            if self.db.execute("SELECT value FROM cache_meta WHERE key=?", (key,)).fetchone()[0] != recipe:
                raise AcquisitionError("source release or reader recipe changed; start a fresh cache")
            for bundle in bundles:
                self.db.execute("INSERT OR IGNORE INTO recording_revisions VALUES (?, ?)",
                                (bundle.logical_uid, bundle.source_key))
                pinned, = self.db.execute("SELECT uid FROM recording_revisions WHERE logical_uid=?",
                                          (bundle.logical_uid,)).fetchone()
                if pinned != bundle.source_key:
                    raise AcquisitionError(
                        f"content revision changed for {bundle.logical_uid}; start a fresh cache"
                    )

    def set_chunks(self, uid: str, chunks: int) -> None:
        """Record how many chunks the bundle yields, then release if complete."""
        with self.db:
            updated = self.db.execute(
                "UPDATE acquisitions SET chunks=? WHERE uid=? AND chunks IN (0, ?)",
                (chunks, uid, chunks),
            )
            if not updated.rowcount:
                raise AcquisitionError("chunk count changed while resuming recording")
        self.release_committed(uid)

    def release_committed(self, only_uid=None) -> None:
        sql = "SELECT uid, paths, chunks FROM acquisitions WHERE released=0 AND chunks>0"
        rows = (self.db.execute(sql) if only_uid is None else
                self.db.execute(sql + " AND uid=?", (only_uid,))).fetchall()
        for uid, paths, chunks in rows:
            if not self.done(uid):
                # Range scan on the primary key, never a LIKE across the
                # entire campaign for each bundle at every generation seal.
                count, = self.db.execute(
                    "SELECT count(*) FROM committed_recordings "
                    "WHERE recording_key>=? AND recording_key<?",
                    (uid + "|", uid + "}"),
                ).fetchone()
                if count != chunks:
                    continue
            for name in json.loads(paths):
                path = Path(name)
                if (
                    path.parent.name != uid.removeprefix("remote:")
                    or path.parent.parent.name != ".bundles"
                    or path.parent.resolve() != path.parent
                ):
                    raise AcquisitionError("invalid managed raw path")
                for suffix in ("", ".part", ".part.etag"):
                    path.with_name(path.name + suffix).unlink(missing_ok=True)
            self.db.execute(
                "UPDATE acquisitions SET released = 1 WHERE uid = ?", (uid,)
            )
        if rows:
            self.db.commit()

    # ------------------------------------------------------------------
    # heartbeat

    def mark(self, state, **fields):
        if self.error:
            raise self.error
        with self.lock:
            if state not in ("backpressure", "cache_pressure") or self.status["state"] != state:
                self.status["last_progress_at"] = time.time()
            self.status.update(state=state, **fields)

    def _status_payload(self) -> dict:
        with self.lock:
            data = dict(self.status)
        metrics = dict(data.pop("metrics", {}) or {})
        metrics["bytes_received"] = int(data.get("bytes_received", 0))
        try:
            persisted = json.loads(self.producer.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            persisted = {}
        for key in (
            "next_generation", "next_recording_id", "next_window_uid",
            "qc_accepted_windows", "admitted_bytes_total",
        ):
            if key in persisted:
                metrics[key] = int(persisted[key])
        if persisted.get("error"):
            data["error"] = str(persisted["error"])
        if persisted.get("finished") and not data.get("error"):
            data["finished"] = True
            data["state"] = "idle"
        else:
            data.setdefault("finished", False)
        if data.get("finished"):
            data["state"] = "idle"
        data["metrics"] = metrics
        data["heartbeat_at"] = time.time()
        return data

    def _write_status(self, data: dict) -> None:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=self.path.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            os.replace(tmp_name, self.path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _beat(self):
        self._write_status(self._status_payload())

    def _pulse(self):
        while not self.stopped.wait(self.interval):
            try:
                self._beat()
            except Exception as error:
                logging.getLogger(__name__).exception("producer heartbeat failed")
                self.error = error
                break

    @contextmanager
    def running(self):
        self.stopped.clear()
        self.mark("starting")
        self._beat()
        thread = threading.Thread(target=self._pulse, name="producer-heartbeat", daemon=True)
        thread.start()
        failure = None
        try:
            self.release_committed()
            yield
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self.stopped.set()
            thread.join()
            if self.growing:
                data = self._status_payload()
                if failure is not None:
                    data.update(
                        state="failed", finished=False,
                        error=f"{type(failure).__name__}: {failure}",
                    )
                else:
                    data.update(state="idle")
                try:
                    self._write_status(data)
                except OSError:
                    pass
            else:
                self.path.unlink(missing_ok=True)
            if failure is None and self.error is not None:
                raise self.error

    # ------------------------------------------------------------------
    # network quota and transfer

    def reserve(self, size):
        # A crash may overcharge a reservation, never refund a possibly sent body.
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO cache_meta VALUES ('network_reserved', '0')")
            total = int(
                self.db.execute(
                    "SELECT value FROM cache_meta WHERE key = 'network_reserved'"
                ).fetchone()[0]
            ) + size
            if self.network_limit is not None and total > self.network_limit:
                raise AcquisitionError("campaign network quota exceeded")
            self.db.execute(
                "UPDATE cache_meta SET value = ? WHERE key = 'network_reserved'",
                (str(total),),
            )

    def fetch(self, bundle):
        uid = bundle.source_key
        self.mark("downloading", current_recording_uid=uid)
        available = self.raw_limit
        if available is not None:
            available -= self._used(uid)
            if bundle.projected_bytes > available:
                raise AcquisitionError(
                    f"recording bundle needs {bundle.projected_bytes} raw bytes "
                    f"but only {max(available, 0)} remain above raw_quota_bytes"
                )
        paths = [str(bundle.root / Path(e["relpath"]).name) for e in bundle.entries]
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO acquisitions"
                " (uid, logical_uid, paths, size, chunks) VALUES (?, ?, ?, ?, ?)",
                (
                    uid,
                    bundle.logical_uid,
                    json.dumps(paths),
                    bundle.projected_bytes,
                    0 if bundle.chunked else 1,
                ),
            )
            stored = self.db.execute(
                "SELECT paths FROM acquisitions WHERE uid = ?", (uid,)
            ).fetchone()[0]
            if json.loads(stored) != paths:
                raise AcquisitionError(
                    "bundle membership or raw staging path changed before commit"
                )
        received = 0

        def progress(count):
            nonlocal received
            received += count
            with self.lock:
                self.status["bytes_received"] += count
                self.status["last_progress_at"] = time.time()

        try:
            with acquire_recording(
                bundle,
                reserve=self.reserve,
                progress=progress,
                reserve_bytes=self.reserve_bytes,
                max_size=available,
            ) as primary:
                return primary
        finally:
            size = sum(
                p.stat().st_size
                for p in bundle.root.glob("*")
                if p.is_file() and not p.name.endswith(".etag")
            )
            with self.db:
                self.db.execute(
                    "UPDATE acquisitions SET received = received + ?, size = ? WHERE uid = ?",
                    (received, size, uid),
                )
