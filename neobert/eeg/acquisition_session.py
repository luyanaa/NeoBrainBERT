"""Producer-owned acquisition journal, independent liveness and bounded raw staging."""
from __future__ import annotations

import json
import os
import threading
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .acquire import AcquisitionError, acquire_recording


class AcquisitionSession:
    def __init__(self, producer):
        self.producer = producer
        cfg = producer.stream_cfg
        self.interval = float(cfg.get('heartbeat_interval_seconds', 15))
        if self.interval <= 0:
            raise ValueError('heartbeat interval must be positive')
        self.path = producer.cache_dir / 'producer_status.json'
        self._main_db = producer.cache.db
        self._db_path = self._main_db.execute("PRAGMA database_list").fetchone()[2]
        self._worker = threading.local()
        self.network_limit = cfg.get("network_quota_bytes")
        self.raw_limit = cfg.get('raw_quota_bytes')
        self.reserve_bytes = producer.cache.disk_reserve_bytes
        self.db.execute('''CREATE TABLE IF NOT EXISTS acquisitions (
            uid TEXT PRIMARY KEY, paths TEXT NOT NULL, size INTEGER NOT NULL,
            received INTEGER NOT NULL DEFAULT 0, released INTEGER NOT NULL DEFAULT 0)''')
        self.db.commit()
        self.status = dict(state='starting', last_progress_at=time.time(), bytes_received=0)
        self.error = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    @property
    def db(self):
        return getattr(self._worker, "db", self._main_db)

    def prefetch(self, bundle):
        db = self._worker.db = sqlite3.connect(self._db_path, timeout=60)
        try:
            return self.fetch(bundle)
        finally:
            db.close()


    def mark(self, state, **fields):
        if self.error:
            raise self.error
        with self.lock:
            if state not in ("backpressure", "cache_pressure") or self.status["state"] != state:
                self.status["last_progress_at"] = time.time()
            self.status.update(state=state, **fields)

    def _beat(self):
        with self.lock:
            data = dict(self.status, heartbeat_at=time.time())
        tmp = self.path.with_suffix('.heartbeat')
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path)

    def _pulse(self):
        while not self.stopped.wait(self.interval):
            try:
                self._beat()
            except OSError as error:
                self.error = error
                break

    @contextmanager
    def running(self):
        self.stopped.clear()
        self.mark("starting")
        self._beat()
        thread = threading.Thread(target=self._pulse, name='producer-heartbeat', daemon=True)
        thread.start()
        try:
            self.release_committed()
            yield
            if self.error:
                raise self.error
        finally:
            self.stopped.set()
            thread.join()
            self.path.unlink(missing_ok=True)

    def reserve(self, size):
        # A crash may overcharge a reservation, never refund a possibly sent body.
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO cache_meta VALUES ('network_reserved', '0')")
            total = int(self.db.execute("SELECT value FROM cache_meta WHERE key='network_reserved'").fetchone()[0]) + size
            if self.network_limit is not None and total > self.network_limit:
                raise AcquisitionError('campaign network quota exceeded')
            self.db.execute("UPDATE cache_meta SET value=? WHERE key='network_reserved'", (str(total),))

    def release_committed(self):
        rows = self.db.execute('''SELECT uid,paths FROM acquisitions a JOIN committed_recordings c
            ON c.recording_key=a.uid WHERE released=0''').fetchall()
        for uid, paths in rows:
            for name in json.loads(paths):
                path = Path(name)
                if (path.parent.name != uid.removeprefix('remote:') or path.parent.parent.name != '.bundles'
                        or path.parent.resolve() != path.parent):
                    raise AcquisitionError('invalid managed raw path')
                for suffix in ('', '.part', '.part.etag'):
                    path.with_name(path.name + suffix).unlink(missing_ok=True)
            self.db.execute('UPDATE acquisitions SET released=1 WHERE uid=?', (uid,))
        if rows:
            self.db.commit()

    def fetch(self, bundle):
        uid = bundle.source_key
        self.mark('downloading', current_recording_uid=uid)
        available = self.raw_limit
        if available is not None:
            occupied = self.db.execute('SELECT coalesce(sum(size),0) FROM acquisitions WHERE released=0 AND uid!=?', (uid,)).fetchone()[0]
            available -= occupied
        paths = [str(bundle.root / Path(e['relpath']).name) for e in bundle.entries]
        projected = sum(e.get('size') or 0 for e in bundle.entries)
        if available is not None and projected > available:
            raise AcquisitionError('raw quota exceeded before generation commit')
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO acquisitions(uid,paths,size) VALUES(?,?,?)',
                            (uid, json.dumps(paths), projected))
            stored = self.db.execute("SELECT paths FROM acquisitions WHERE uid=?", (uid,)).fetchone()[0]
            if json.loads(stored) != paths:
                raise AcquisitionError("bundle membership or raw staging path changed before commit")
        received = 0

        def progress(count):
            nonlocal received
            received += count
            with self.lock:
                self.status['bytes_received'] += count
                self.status['last_progress_at'] = time.time()

        try:
            with acquire_recording(bundle, reserve=self.reserve, progress=progress,
                                   reserve_bytes=self.reserve_bytes, max_size=available) as primary:
                return primary
        finally:
            size = sum(p.stat().st_size for p in bundle.root.glob('*') if p.is_file() and not p.name.endswith('.etag'))
            with self.db:
                self.db.execute('UPDATE acquisitions SET received=received+?,size=? WHERE uid=?', (received, size, uid))
