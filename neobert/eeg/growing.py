"""Growing-corpus producer for remotely published layer2_v2 batches.

Complements :class:`neobert.eeg.producer.Producer`: instead of acquiring raw
EEG locally it polls :class:`neobert.eeg.shard_catalog.ShardCatalog`, admits
complete batches into the existing rolling :class:`ShardCache`, rewrites
recording/window identities into the cache-global id space, and never calls
``advance_generation`` (the trainer owns publication).
"""
from __future__ import annotations

import concurrent.futures
from dataclasses import asdict
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

from .cache import CachePressureError, InfraError, VAL_METADATA_GENERATION, preprocess_fingerprint
from .ingest import _get
from .producer import Producer, ProducerError
from .shards import IdAllocator, _read_table, _write_table, _sha256_file
from .shard_catalog import (
    CatalogAccessError, CatalogError, IncompleteBatchError, RedirectSecurityError,
    RetryableCatalogError,
)
from .stream_config import resolve_growing_config, resolve_token_buffer_config

log = logging.getLogger("neobert.eeg.growing")

__all__ = ["GrowingProducer", "QuarantineError", "TransientBatchError"]

# Statuses that permanently resolve a batch key (never retried).
_TERMINAL_BATCH_STATUSES = frozenset({"admitted", "quarantined", "skipped"})


class QuarantineError(ValueError):
    """Deterministic data/contract violation: quarantine and never retry."""


class TransientBatchError(RuntimeError):
    """Retryable batch fetch/IO failure: back off and retry, keep staging."""


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Write JSON via a unique temp file + atomic os.replace in the same dir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(data), handle, indent=2, sort_keys=True, default=str)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _safe_part(value: Any, default: str = "batch") -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or default)).strip("._")
    return text or default


def _safe_rel(relpath: str) -> str:
    rel = str(relpath).replace("\\", "/").lstrip("/")
    parts = Path(rel).parts
    if not rel or any(part in ("..", ".", "") for part in parts):
        raise QuarantineError(f"invalid relative path: {relpath!r}")
    return rel


def _approx_equal(a: Any, b: Any, tol: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    except (TypeError, ValueError):
        return False


class _ShardDownloadPool:
    """Bounded thread pool for staging downloads only (no SQLite on workers).

    On failure cancels queued-but-unstarted downloads so the producer stops
    hammering the network immediately; in-flight downloads finish atomically
    via ``os.replace`` so staging remains valid for resume.
    """

    def __init__(self, workers: int) -> None:
        self.workers = max(1, int(workers))
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def __enter__(self) -> concurrent.futures.ThreadPoolExecutor:
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix="eeg-shard-dl"
        )
        return self._pool

    def __exit__(self, exc_type, exc, tb) -> None:
        pool = self._pool
        self._pool = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=exc_type is not None)


class GrowingProducer(Producer):
    """Poll a shard catalog and incrementally admit complete batches."""

    def __init__(self, config: Mapping[str, Any], **kwargs: Any) -> None:
        self._closed = False
        self._publisher_stop = threading.Event()
        self._publisher_thread: Optional[threading.Thread] = None
        super().__init__(config, **kwargs)
        try:
            self._init_growing()
        except Exception:
            self.close()
            raise

    # ------------------------------------------------------------------
    # setup / state

    def _init_growing(self) -> None:
        resolved_growing = resolve_growing_config(self.stream_cfg)
        growing = dict(resolved_growing or {})
        self.growing_cfg = growing
        self.campaign = str(growing.get("campaign", "growing"))
        self.validation_datasets = {
            str(ds).lower() for ds in (growing.get("validation_datasets") or [])
        }
        validation = self.stream_cfg.get("validation") or {}
        self.require_all_validation = validation.get("require_all_datasets", True)
        if not validation.get("freeze_before_training", True) or not validation.get("immutable_after_start", True):
            raise ValueError("growing campaigns require frozen, immutable validation")
        self.history_generations = int(growing.get("history_generations", 1) or 0)
        vmax = growing.get("validation_max_bytes")
        self.validation_max_bytes = None if vmax in (None, 0) else int(vmax)
        self.poll_interval_seconds = float(
            growing.get("poll_seconds")
            or _get(self.stream_cfg, "poll_seconds")
            or self._source_poll_seconds()
            or 10.0
        )
        self.heartbeat_interval_seconds = float(
            growing.get("heartbeat_interval_seconds")
            or _get(self.stream_cfg, "heartbeat_interval_seconds", 15.0)
        )
        self.retry_initial_seconds = max(
            0.0, float(growing.get("retry_initial_seconds", 10.0))
        )
        self.retry_max_seconds = max(
            self.retry_initial_seconds,
            float(growing.get("retry_max_seconds", 300.0)),
        )
        self.approvals = self._normalize_approvals(growing.get("approvals"))
        self._preprocess_fp = preprocess_fingerprint(asdict(self.preprocess))
        tw = growing.get("generation_target_windows", _get(self.stream_cfg, "generation_target_windows"))
        self.generation_target_windows = (
            max(1, int(tw))
            if tw
            else max(1, int(self.generation_target_hours * 3600.0 / float(self.preprocess.window_seconds)))
        )
        sub_sh = growing.get("sub_batch_max_shards", _get(self.stream_cfg, "sub_batch_max_shards"))
        self.sub_batch_max_shards = int(sub_sh) if sub_sh else None
        if self.sub_batch_max_shards is not None and self.sub_batch_max_shards < 1:
            raise ValueError("growing.sub_batch_max_shards must be a positive integer")
        self.split_large_batches = bool(
            growing.get("split_large_batches", _get(self.stream_cfg, "split_large_batches", True))
        )

        self.status_path = self.cache_dir / "producer_status.json"
        self.quarantine_path = self.cache_dir / "growing_quarantine.jsonl"
        self._catalogs: Dict[str, Any] = {}
        self._sources: List[Tuple[str, Mapping[str, Any]]] = [
            (self._source_id(spec, idx), spec) for idx, spec in enumerate(self._specs)
        ]
        self._allocator = None
        self._last_progress_at = time.time()
        self._bytes_downloaded = 0
        self._started_at = time.monotonic()
        self._started_at_wall = time.time()
        self._last_status: Dict[str, Any] = {}
        self._status_lock = threading.RLock()
        self._progress_lock = threading.Lock()
        self._instance_id = uuid.uuid4().hex
        self._status_seq = 0
        self._consecutive_poll_failures = 0
        self._force_once = False
        self._sealed_seen = False
        self._replay_lines: Optional[List[Dict[str, Any]]] = None
        self._replay_mode = False
        self._ledger_path = self.cache_dir / "catalog_ledger.jsonl"

        self.cache.db.execute(
            """CREATE TABLE IF NOT EXISTS growing_batches (
                 batch_key TEXT PRIMARY KEY,
                 source TEXT, dataset TEXT, batch_id TEXT,
                 revision TEXT, meta_sha256 TEXT,
                 split TEXT, generation INTEGER,
                 status TEXT NOT NULL, reason TEXT,
                 updated_at REAL NOT NULL, plan_json TEXT
               )"""
        )
        gb_cols = {
            row[1] for row in self.cache.db.execute("PRAGMA table_info(growing_batches)")
        }
        for col, ddl in (
            ("retry_count", "ALTER TABLE growing_batches ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0"),
            ("next_retry_at", "ALTER TABLE growing_batches ADD COLUMN next_retry_at REAL"),
            ("retry_kind", "ALTER TABLE growing_batches ADD COLUMN retry_kind TEXT"),
        ):
            if col not in gb_cols:
                self.cache.db.execute(ddl)
        self.cache.db.commit()
        self._metrics: Dict[str, Any] = {
            key: 0
            for key in (
                "catalog_polls", "catalog_ready", "catalog_ready_now",
                "catalog_pending", "pending", "ready", "quarantined",
                "skipped", "admitted_batches", "admitted_shards",
                "admitted_windows", "new_windows", "growth_windows",
                "new_windows_per_hour", "growth_windows_per_hour",
                "bytes_admitted", "validation_windows", "train_windows",
                "batches_per_hour", "admitted_valid_tokens",
                "admitted_valid_tokens_per_second", "ready_buffer_tokens",
                "ready_buffer_generations", "consumed_valid_tokens_per_second",
                "buffer_remaining_seconds", "low_watermark_tokens",
                "high_watermark_tokens", "buffer_paused_high_watermark",
                "prefetch_priority_low_watermark",
            )
        }
        self.token_buffer_cfg = resolve_token_buffer_config(self.stream_cfg)
        stream_dl = self.stream_cfg.get("download") if isinstance(self.stream_cfg.get("download"), Mapping) else {}
        default_workers = stream_dl.get("workers", 1)
        self._source_download_workers: Dict[str, int] = {}
        for sid, spec in self._sources:
            src_dl = spec.get("download") if isinstance(spec.get("download"), Mapping) else {}
            raw_w = src_dl.get("workers", default_workers)
            try:
                workers = int(raw_w)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"sources[{sid}].download.workers must be an integer, got {raw_w!r}") from exc
            if workers < 1 or (isinstance(raw_w, bool)):
                raise ValueError(f"sources[{sid}].download.workers must be >= 1, got {raw_w!r}")
            self._source_download_workers[sid] = workers
        self._buffer_paused = False
        self._last_priority_ledger_sig: Optional[Tuple[Any, ...]] = None
        self._state = self._load_state()
        self._buffer_paused = bool(self._state.get("buffer_paused", False))
        self._val_panel = self._load_validation_panel()
        self._configure_validation()
        self._normalize_state()
        self._load_metrics()
        self._rate_baseline = dict(self._metrics)
        self._ledger_dirty = False
        self._resolve_replay_ledger(growing)
        if self._replay_mode:
            with self.cache.transaction():
                self.cache.db.execute("INSERT OR IGNORE INTO cache_meta VALUES ('catalog_replay', '1')")
        elif self.cache.db.execute("SELECT 1 FROM growing_batches LIMIT 1").fetchone():
            self._export_ledger()
        # Fresh process: never inherit a stale terminal-looking error/finished
        # from a previous run.  Publish immediately before the first long fetch.
        self._state.pop("error", None)
        self._state["finished"] = False
        self._save_state()
        self._write_status("starting", finished=False)
        self._start_publisher()

    def _source_poll_seconds(self) -> Optional[float]:
        for spec in self._specs:
            discovery = spec.get("discovery") if isinstance(spec, Mapping) else None
            if isinstance(discovery, Mapping) and discovery.get("poll_seconds") is not None:
                return float(discovery["poll_seconds"])
        return None

    @staticmethod
    def _source_id(spec: Any, idx: int) -> str:
        if isinstance(spec, Mapping):
            return str(
                spec.get("name")
                or spec.get("dataset_id")
                or spec.get("repo_id")
                or f"source{idx}"
            )
        return f"source{idx}"

    @staticmethod
    def _normalize_approvals(raw: Any) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        if isinstance(raw, Mapping):
            if {"protocol", "audit_ref", "datasets"} <= set(raw):
                items = [dict(raw)]
            else:
                items = []
                for ds, value in raw.items():
                    if isinstance(value, Mapping):
                        item = dict(value)
                        item.setdefault("datasets", [ds])
                        items.append(item)
        elif isinstance(raw, (list, tuple)):
            items = [dict(item) for item in raw if isinstance(item, Mapping)]
        else:
            items = []
        for item in items:
            protocol = str(item.get("protocol") or "").strip()
            audit_ref = str(item.get("audit_ref") or "").strip()
            datasets = item.get("datasets") or []
            if isinstance(datasets, str):
                datasets = [datasets]
            datasets = [str(d).lower() for d in datasets if str(d).strip()]
            if not (protocol and audit_ref and datasets):
                continue
            entry = {
                "protocol": protocol,
                "audit_ref": audit_ref,
                "datasets": datasets,
                "allow_missing_preprocess_fingerprint": bool(
                    item.get("allow_missing_preprocess_fingerprint", False)
                ),
                "allow_missing_governance_fingerprint": bool(
                    item.get("allow_missing_governance_fingerprint", False)
                ),
            }
            for key in ("expected_preprocess_fingerprint", "expected_governance_fingerprint"):
                value = item.get(key)
                if value is not None and str(value).strip():
                    entry[key] = str(value).strip().lower()
            entries.append(entry)
        return entries

    def _approvals_for(self, dataset: str) -> List[Dict[str, Any]]:
        ds = dataset.lower()
        return [
            entry for entry in self.approvals
            if ds in entry["datasets"] or "*" in entry["datasets"]
        ]

    def _approval_flag(self, approvals: Sequence[Mapping[str, Any]], key: str) -> bool:
        return any(bool(entry.get(key)) for entry in approvals)

    def _approval_expected(
        self, approvals: Sequence[Mapping[str, Any]], key: str
    ) -> Optional[str]:
        for entry in approvals:
            if entry.get(key):
                return str(entry[key]).lower()
        return None

    def _resolve_replay_ledger(self, growing: Mapping[str, Any]) -> None:
        placeholder = {"", "optional", "none", "null", "false", "off", "0"}
        raw_dir = growing.get("replay_dir")
        replay = bool(growing.get("replay"))
        path: Optional[Path] = None
        if isinstance(raw_dir, bool):
            if raw_dir:
                replay = True
                path = self.cache_dir / "catalog_ledger.jsonl"
        elif raw_dir is not None and str(raw_dir).strip().lower() not in placeholder:
            replay = True
            candidate = Path(os.path.expandvars(str(raw_dir))).expanduser()
            if candidate.is_dir() or candidate.suffix == "":
                path = candidate / "catalog_ledger.jsonl"
            else:
                path = candidate
        elif replay:
            configured = (
                growing.get("catalog_ledger")
                or growing.get("ledger_path")
                or self.stream_cfg.get("catalog_ledger")
            )
            path = (
                Path(os.path.expandvars(str(configured))).expanduser()
                if configured
                else self.cache_dir / "catalog_ledger.jsonl"
            )
        if not replay:
            return
        self._replay_mode = True
        assert path is not None
        if not path.is_file():
            self._write_status("failed", finished=False, error=f"replay ledger not found: {path}")
            raise ProducerError(f"replay ledger not found: {path}")
        plans: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ProducerError(f"invalid replay ledger line in {path}: {exc}") from exc
            if isinstance(event, dict) and event.get("event", "batch_plan") == "batch_plan":
                plans.append(event)
        if not plans:
            self._write_status("failed", finished=False, error=f"replay ledger has no plans: {path}")
            raise ProducerError(f"replay ledger has no plans: {path}")
        expected = 0
        for plan in plans:
            if plan.get("status", "admitted") != "admitted" or plan.get("split") == "val":
                continue
            if plan.get("generation") != expected:
                raise ProducerError(f"non-contiguous replay ledger: expected generation {expected}")
            expected += 1
        self._replay_lines = plans
        log.info("replay mode: loaded %d plans from %s", len(plans), path)

    def _normalize_state(self) -> None:
        state = self._state
        state["val_done"] = self.cache.validation_ready()
        row = self.cache.db.execute(
            "SELECT MAX(generation) FROM metadata WHERE generation >= 0"
        ).fetchone()
        registered_next = int(row[0]) + 1 if row and row[0] is not None else 0
        state["next_generation"] = registered_next
        # Retire unregistered train debris left by a crashed batch (fail-closed:
        # never let a half-admitted generation look complete).
        for (gen,) in self.cache.db.execute(
            "SELECT DISTINCT generation FROM shards WHERE state='resident' "
            "AND split=0 AND generation >= 0"
        ).fetchall():
            if self.cache.db.execute(
                "SELECT 1 FROM metadata WHERE generation = ?", (int(gen),)
            ).fetchone() is None:
                self.cache.retire_generation(int(gen))
        self._allocator = IdAllocator(
            db=self.cache.db,
            recording_id=int(state.get("next_recording_id", 0)),
            window_uid=int(state.get("next_window_uid", 0)),
        )
        state["next_recording_id"], state["next_window_uid"] = self._allocator.snapshot()
        self._reconcile_committed_batch_rows()

    def _reconcile_committed_batch_rows(self) -> None:
        """Backfill ledger rows for metadata committed before a legacy crash.

        Historical versions committed ``metadata`` and ``growing_batches`` in
        separate transactions.  ``metadata`` carries ``batch_key`` so any such
        half-committed generation is marked ``admitted`` (never re-admitted
        into a new generation with the same recording_ids).
        """
        rows = self.cache.db.execute(
            "SELECT generation, config_json FROM metadata ORDER BY generation"
        ).fetchall()
        for dataset, entry in self._val_panel["datasets"].items():
            rows.append((VAL_METADATA_GENERATION, json.dumps(dict(entry, dataset=dataset, split="val"))))
        backfilled = 0
        with self.cache.transaction():
            for gen, config_json in rows:
                cfg = json.loads(config_json or "{}")
                batch_key = cfg.get("batch_key")
                if not batch_key:
                    continue
                existing = self.cache.db.execute(
                    "SELECT status, plan_json FROM growing_batches WHERE batch_key = ?",
                    (str(batch_key),),
                ).fetchone()
                if existing is not None and existing[0] == "admitted":
                    continue
                fields = batch_key.split("|")
                source = cfg.get("source") or fields[0]
                sha = cfg.get("meta_sha256") or (fields[-2] if len(fields) >= 5 else "")
                split_raw = str(cfg.get("split") or "train").lower()
                split_name = "val" if split_raw in ("val", "validation", "1") else "train"
                plan = {
                    **(json.loads(existing[1]) if existing and existing[1] else {}),
                    "source": source, "meta_sha256": sha, "revision": cfg.get("catalog_revision"),
                    "event": "batch_plan", "version": 1, "reconciled": True,
                    "batch_key": str(batch_key), "status": "admitted",
                    "generation": int(gen), "split": split_name,
                    "dataset": cfg.get("dataset"), "batch_id": cfg.get("batch_id"),
                }
                if cfg.get("batch"):
                    plan["batch"] = cfg["batch"]
                self.cache.db.execute(
                    """INSERT OR REPLACE INTO growing_batches
                         (batch_key, source, dataset, batch_id, revision, meta_sha256,
                          split, generation, status, reason, updated_at, plan_json,
                          retry_count, next_retry_at, retry_kind)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'admitted', NULL, ?, ?, 0, NULL, NULL)""",
                    (
                        str(batch_key), source, str(cfg.get("dataset") or ""),
                        str(cfg.get("batch_id") or ""), str(cfg.get("catalog_revision") or ""),
                        sha, split_name, int(gen),
                        time.time(), json.dumps(plan, sort_keys=True),
                    ),
                )
                # A deleted validation row must not move to the end of the
                # ledger: replay would assign different recording/window IDs.
                if cfg.get("ledger_position") is not None:
                    self.cache.db.execute(
                        "UPDATE OR IGNORE growing_batches SET rowid=? WHERE batch_key=?",
                        (cfg["ledger_position"], batch_key),
                    )
                backfilled += 1
        if backfilled:
            log.warning("startup reconciliation backfilled %d admitted batch ledger rows", backfilled)

    def _load_metrics(self) -> None:
        saved = self._state.get("growing_metrics")
        if isinstance(saved, Mapping):
            for key in self._metrics:
                if key in saved and isinstance(saved[key], (int, float)):
                    self._metrics[key] = saved[key]
        self._last_progress_at = float(
            self._state.get("last_progress_at") or time.time()
        )

    def _mark_progress(self, nbytes: int = 0) -> None:
        with self._progress_lock:
            now = time.time()
            self._last_progress_at = now
            if nbytes:
                self._bytes_downloaded += int(nbytes)

    def _save_state(self) -> None:
        state = self._state
        with self._progress_lock:
            last_progress = self._last_progress_at
        state.update(
            heartbeat_at=time.time(),
            last_progress_at=last_progress,
            growing_metrics=dict(self._metrics),
            growing_campaign=self.campaign,
        )
        self._state = state
        self._save_state_file(state)

    def _save_state_file(self, state: Mapping[str, Any]) -> None:
        try:
            _atomic_write_json(self.state_path, state)
        except OSError as exc:
            log.warning("could not persist %s: %s", self.state_path, exc)

    # ------------------------------------------------------------------
    # status / metrics

    def _update_rates(self) -> None:
        elapsed = max(time.monotonic() - self._started_at, 1e-3)
        for key, label in (("new_windows", "new_windows"), ("growth_windows", "growth_windows"),
                           ("admitted_batches", "batches")):
            self._metrics[label + "_per_hour"] = round(
                (self._metrics[key] - self._rate_baseline[key]) * 3600 / elapsed, 3
            )
        rate = (self._metrics["admitted_valid_tokens"] - self._rate_baseline["admitted_valid_tokens"]) / elapsed
        self._metrics["producer_admitted_valid_tokens_per_second"] = round(rate, 3)
        self._metrics["admitted_valid_tokens_per_second"] = round(rate, 3)

    def _write_status(
        self,
        state_name: str,
        *,
        finished: bool = False,
        error: Optional[str] = None,
        pending_count: int = 0,
        last_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._status_lock:
            now = time.time()
            self._update_rates()
            with self._progress_lock:
                last_progress = self._last_progress_at
                downloaded = self._bytes_downloaded
            self._status_seq += 1
            metrics = dict(self._metrics)
            payload: Dict[str, Any] = {
                "schema_version": 1,
                "producer_instance_id": self._instance_id,
                "pid": os.getpid(),
                "started_at": self._started_at_wall,
                "status_sequence": self._status_seq,
                "state": state_name,
                "finished": bool(finished),
                "heartbeat_at": now,
                "last_progress_at": last_progress,
                "bytes_downloaded": downloaded,
                "campaign": self.campaign,
                "mode": "replay" if self._replay_mode else "growing",
                "sealed": bool(self._sealed_seen),
                "pending": int(pending_count),
                "generation": int(self._state.get("next_generation", 0)),
                "consumer_generation": int(self.cache.current_generation),
                "validation_fixed": bool(self._state.get("val_done")),
                "validation_panel_sha256": self._val_panel.get("validation_panel_sha256"),
                "ledger_export_pending": self._ledger_dirty,
                "metrics": metrics,
            }
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    payload[k] = v
            if error:
                payload["error"] = error
                payload["fatal_error"] = error
            if last_error:
                payload["last_error"] = last_error
            self._last_status = dict(payload)
            try:
                _atomic_write_json(self.status_path, payload)
            except OSError as exc:
                # Status reporting must never crash the producer (e.g. ENOSPC).
                log.warning("could not write %s: %s", self.status_path, exc)
            return dict(payload)

    def _start_publisher(self) -> None:
        interval = max(0.05, float(self.heartbeat_interval_seconds))
        self._publisher_stop.clear()
        thread = threading.Thread(
            target=self._publish_loop,
            args=(interval,),
            name="growing-producer-heartbeat",
            daemon=True,
        )
        self._publisher_thread = thread
        thread.start()

    def _publish_loop(self, interval: float) -> None:
        """Independent liveness thread: never queries SQLite or blocks on IO locks."""
        while not self._publisher_stop.wait(interval):
            try:
                self._publish_once()
            except Exception as exc:  # pragma: no cover - defensive thread guard
                log.debug("heartbeat publish failed: %s", exc)

    def _publish_once(self) -> None:
        with self._status_lock:
            payload = dict(self._last_status or {})
            if not payload:
                payload = {"state": "starting", "finished": False}
            self._status_seq += 1
            metrics = dict(self._metrics)
            payload["metrics"] = metrics
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    payload[k] = v
            payload["heartbeat_at"] = time.time()
            payload["status_sequence"] = self._status_seq
            payload["producer_instance_id"] = self._instance_id
            payload["pid"] = os.getpid()
            payload["started_at"] = self._started_at_wall
            payload["finished"] = bool(payload.get("finished"))
            with self._progress_lock:
                payload["last_progress_at"] = self._last_progress_at
                payload["bytes_downloaded"] = self._bytes_downloaded
            _atomic_write_json(self.status_path, payload)

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        stop = getattr(self, "_publisher_stop", None)
        if stop is not None:
            stop.set()
        thread = getattr(self, "_publisher_thread", None)
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5.0)
        super().close()

    # ------------------------------------------------------------------
    # catalog / ledger helpers

    def _catalog_for(self, source_id: str) -> Any:
        catalog = self._catalogs.get(source_id)
        if catalog is None:
            from .shard_catalog import ShardCatalog

            spec = next(spec for sid, spec in self._sources if sid == source_id)
            catalog = ShardCatalog(dict(spec), self.cache_dir)
            catalog.on_progress = self._on_catalog_progress
            self._catalogs[source_id] = catalog
        return catalog

    def _append_ledger(self, event: Mapping[str, Any]) -> None:
        if self._replay_mode:
            return
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(event), sort_keys=True) + "\n")

    def _ledger_failed(self, exc: OSError) -> None:
        self._ledger_dirty = True
        self._metrics["ledger_export_errors"] = self._metrics.get("ledger_export_errors", 0) + 1
        log.error("catalog ledger export failed; SQLite plans retained for re-export: %s", exc)

    def _export_ledger(self) -> None:
        """Replace even a torn final line from authoritative terminal plans."""
        path = self._ledger_path
        tmp = path.with_suffix(".jsonl.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8") as handle:
                for (plan,) in self.cache.db.execute(
                    "SELECT plan_json FROM growing_batches WHERE status != 'retry_wait' ORDER BY rowid"
                ):
                    handle.write(plan + "\n")
            os.replace(tmp, path)
            self._ledger_dirty = False
        except OSError as exc:
            self._ledger_failed(exc)

    def _emit_ledger(self, event: Mapping[str, Any]) -> None:
        if not self._ledger_dirty:
            try:
                self._append_ledger(event)
            except OSError as exc:
                self._ledger_failed(exc)

    def _batch_key(
        self, source_id: str, desc: Mapping[str, Any], dataset: str, batch_id: str
    ) -> str:
        meta_sha = desc.get("meta_sha256") or desc.get("meta_hash") or ""
        split = self._normalize_split(desc.get("split"))
        return "|".join(
            [str(source_id), dataset.lower(), str(batch_id), str(meta_sha), split]
        )

    @staticmethod
    def _normalize_split(value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in ("val", "validation", "1"):
            return "val"
        if text in ("train", "0"):
            return "train"
        return ""

    def _on_catalog_progress(self, nbytes: int) -> None:
        self._mark_progress(nbytes)

    def _db_status(self, key: str) -> Optional[str]:
        row = self.cache.db.execute(
            "SELECT status FROM growing_batches WHERE batch_key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    @staticmethod
    def _is_terminal_status(status: Optional[str]) -> bool:
        return status in _TERMINAL_BATCH_STATUSES

    def _retry_row(self, key: str) -> Optional[Tuple[str, int, Optional[float], Optional[str]]]:
        row = self.cache.db.execute(
            "SELECT status, retry_count, next_retry_at, retry_kind FROM growing_batches "
            "WHERE batch_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return str(row[0]), int(row[1] or 0), row[2], row[3]

    def _insert_batch_row(
        self,
        key: str,
        source_id: str,
        desc: Mapping[str, Any],
        dataset: str,
        batch_id: str,
        status: str,
        reason: Optional[str],
        split: Optional[str],
        generation: Optional[int],
        retry_kind: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """SQL insert/upsert into growing_batches; safe inside outer transaction.

        Side effects (metrics, quarantine file, JSONL ledger) are intentionally
        NOT emitted here so callers can commit DB state atomically first.
        """
        plan = {
            "event": "batch_plan",
            "version": 1,
            "batch_key": key,
            "source": source_id,
            "dataset": dataset,
            "batch_id": batch_id,
            "revision": desc.get("revision"),
            "sequence": desc.get("catalog_sequence") or desc.get("sequence") or getattr(self, "_current_sequence", None),
            "meta_sha256": desc.get("meta_sha256") or desc.get("meta_hash"),
            "root": desc.get("root"),
            "batch": dict(desc),
            "status": status,
            "reason": reason,
            "split": split,
            "generation": generation,
            "source_batch_id": desc.get("source_batch_id") or batch_id,
            "shard_relpaths": list(desc["shard_relpaths"]) if desc.get("shard_relpaths") is not None else None,
        }
        if self.token_buffer_cfg.get("enabled"):
            plan["token_buffer"] = {
                "ready_buffer_tokens": int(self._metrics.get("ready_buffer_tokens", 0)),
                "low_watermark_tokens": int(self.token_buffer_cfg.get("low_watermark_tokens", 0)),
                "high_watermark_tokens": int(self.token_buffer_cfg.get("high_watermark_tokens", 0)),
                "priority_low_watermark": bool(self._metrics.get("prefetch_priority_low_watermark", 0)),
            }
        prior_row = self.cache.db.execute(
            "SELECT retry_count, status FROM growing_batches WHERE batch_key = ?", (key,)
        ).fetchone()
        if prior_row and prior_row[1] == "admitted":
            raise InfraError(f"refusing to overwrite admitted batch {key} with {status}")
        prev_retries = int(prior_row[0]) if prior_row and prior_row[0] is not None else 0
        if status == "retry_wait":
            retry_count = prev_retries + 1
            delay = min(
                self.retry_max_seconds,
                self.retry_initial_seconds * (2 ** min(prev_retries, 8)),
            )
            next_retry_at: Optional[float] = time.time() + max(0.0, delay)
            kind: Optional[str] = retry_kind or "network"
        else:
            retry_count = prev_retries
            next_retry_at = None
            kind = None
        self.cache.db.execute(
            """INSERT OR REPLACE INTO growing_batches
                 (batch_key, source, dataset, batch_id, revision, meta_sha256,
                  split, generation, status, reason, updated_at, plan_json,
                  retry_count, next_retry_at, retry_kind)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                key, source_id, dataset, batch_id,
                str(desc.get("revision", "")),
                str(desc.get("meta_sha256") or desc.get("meta_hash") or ""),
                split, generation, status, reason, time.time(),
                json.dumps(plan, sort_keys=True, default=str),
                retry_count, next_retry_at, kind,
            ),
        )
        return plan, kind

    def _record_batch_effects(
        self,
        key: str,
        source_id: str,
        dataset: str,
        batch_id: str,
        status: str,
        reason: Optional[str],
        plan: Mapping[str, Any],
    ) -> None:
        if status == "retry_wait":
            log.info(
                "batch %s/%s deferred for retry: %s",
                dataset, batch_id, reason,
            )
            return
        if status == "quarantined":
            self._metrics["quarantined"] += 1
            line = {
                "time": time.time(),
                "status": "quarantined",
                "batch_key": key,
                "source": source_id,
                "dataset": dataset,
                "batch_id": batch_id,
                "reason": reason,
            }
            with self.quarantine_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, sort_keys=True, default=str) + "\n")
            log.warning("quarantined batch %s/%s: %s", dataset, batch_id, reason)
        elif status == "skipped":
            self._metrics["skipped"] += 1
            log.info("skipped batch %s/%s: %s", dataset, batch_id, reason)
        elif status == "admitted":
            self._metrics["admitted_batches"] += 1
        self._emit_ledger(plan)

    def _record_batch(
        self,
        key: str,
        source_id: str,
        desc: Mapping[str, Any],
        dataset: str,
        batch_id: str,
        status: str,
        reason: Optional[str],
        split: Optional[str],
        generation: Optional[int],
        retry_kind: Optional[str] = None,
    ) -> None:
        with self.cache.transaction():
            plan, _kind = self._insert_batch_row(
                key, source_id, desc, dataset, batch_id, status, reason, split,
                generation, retry_kind=retry_kind,
            )
        self._record_batch_effects(
            key, source_id, dataset, batch_id, status, reason, plan
        )

    # ------------------------------------------------------------------
    # catalog fetch / id rewriting

    def _fetch_file(
        self,
        catalog: Any,
        batch: Mapping[str, Any],
        relpath: str,
        dest: Path,
        size: Optional[int],
        sha256: Optional[str],
        *,
        strict: bool = True,
    ) -> Optional[Path]:
        rel = _safe_rel(relpath)
        dest = dest / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            returned = catalog.fetch(batch, relpath, dest, size, sha256)
        except (CatalogAccessError, RedirectSecurityError):
            raise
        except (RetryableCatalogError, IncompleteBatchError, ConnectionError, TimeoutError) as exc:
            if strict:
                raise TransientBatchError(
                    f"fetch failed for {relpath}: {type(exc).__name__}: {exc}"
                ) from exc
            log.debug("optional metadata fetch failed for %s: %s", relpath, exc)
            return None
        except CatalogError as exc:
            raise QuarantineError(f"invalid file {relpath}: {exc}") from exc
        path = Path(returned) if returned is not None else dest
        if not path.is_file():
            path = dest
        if not path.is_file():
            if strict:
                raise InfraError(f"fetch produced no file for {relpath}")
            return None
        if size is not None and path.stat().st_size != int(size):
            exc = QuarantineError(
                f"size mismatch for {relpath}: expected {size}, got {path.stat().st_size}"
            )
            if strict:
                raise exc
            log.warning("%s", exc)
            return None
        if sha256 and _sha256_file(path).lower() != str(sha256).lower():
            exc = QuarantineError(f"sha256 mismatch for {relpath}")
            if strict:
                raise exc
            log.warning("%s", exc)
            return None
        return path

    def _maybe_fetch_globals(
        self,
        catalog: Any,
        batch: Mapping[str, Any],
        meta: Mapping[str, Any],
        desc: Mapping[str, Any],
        stage_dir: Path,
    ) -> None:
        files = desc.get("files") if isinstance(desc.get("files"), Mapping) else {}
        mfiles = meta.get("files") if isinstance(meta.get("files"), Mapping) else {}
        refs = [
            ("build_meta.json", "meta_size", "meta_sha256"),
            (meta.get("shard_index_file"), "shard_index_size", "shard_index_sha256"),
            (meta.get("recordings_file"), "recordings_size", "recordings_sha256"),
            (meta.get("splits_file"), "splits_size", "splits_sha256"),
        ]
        for relpath, size_key, sha_key in refs:
            if not relpath:
                continue
            size = desc.get(size_key, meta.get(size_key))
            if size is None:
                for source in (files, mfiles):
                    entry = source.get(relpath) if isinstance(source, Mapping) else None
                    if isinstance(entry, Mapping):
                        size = entry.get("size", entry.get("size_bytes"))
                        break
                    if isinstance(entry, int):
                        size = entry
                        break
            sha = meta.get(sha_key)
            if sha_key == "meta_sha256":
                sha = desc.get("meta_sha256") or desc.get("meta_hash") or sha
            if size is not None and sha is not None:
                self._fetch_file(
                    catalog, batch, str(relpath), stage_dir / "global",
                    int(size), str(sha), strict=False,
                )
            elif size is not None or sha is not None:
                self._fetch_file(
                    catalog, batch, str(relpath), stage_dir / "global",
                    None if size is None else int(size), str(sha) if sha else None,
                    strict=False,
                )

    @staticmethod
    def _validate_geometry(meta: Mapping[str, Any], preprocess: Any) -> None:
        for key, expected in (
            ("target_sfreq", preprocess.target_sfreq),
            ("window_seconds", preprocess.window_seconds),
            ("window_samples", preprocess.window_samples),
            ("max_abs_uv", preprocess.max_abs_uv),
        ):
            if key not in meta or not _approx_equal(meta[key], expected):
                raise QuarantineError(
                    f"metadata geometry mismatch for {key}: {meta.get(key)!r} != {expected!r}"
                )

    def _existing_relpaths(self) -> set:
        rows = self.cache.db.execute(
            "SELECT shard_relpath, manifest_relpath FROM shards"
        ).fetchall()
        return {str(r[0]) for r in rows} | {str(r[1]) for r in rows}

    @staticmethod
    def _batch_content_hash(selected: Sequence[Mapping[str, Any]]) -> str:
        keys = sorted(
            str(r.get("payload_sha256") or r.get("shard_relpath") or "") for r in selected
        )
        return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _deterministic_relpath(
        raw: str,
        *,
        dataset: str,
        batch_hash: str,
        subdir: str,
        seq: int,
    ) -> str:
        """Content-scoped deterministic store path (retry hits same path)."""
        rel = _safe_rel(raw)
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(rel).name) or "file"
        digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:8]
        ds = _safe_part(dataset, "ds")
        return f"corpus/{ds}/{batch_hash}/{subdir}/{seq:05d}_{digest}_{name}"

    def _subjects_from_metadata(self, generation: int) -> set:
        row = self.cache.db.execute(
            "SELECT subjects_json FROM metadata WHERE generation = ?", (int(generation),)
        ).fetchone()
        return set(json.loads(row[0])) if row else set()

    def _load_validation_panel(self) -> Dict[str, Any]:
        """Load the durable fixed validation panel from SQLite ``cache_meta``.

        Falls back to committed ``growing_batches``/``metadata`` rows on caches
        created before the panel manifest existed, so restarts never widen an
        already-admitted validation dataset.
        """
        row = self.cache.db.execute(
            "SELECT value FROM cache_meta WHERE key = 'validation_panel'"
        ).fetchone()
        if row is not None and row[0]:
            payload = json.loads(row[0])
            if isinstance(payload, Mapping) and isinstance(payload.get("datasets"), Mapping):
                out = dict(payload)
                out["datasets"] = dict(payload["datasets"])
                out.setdefault("version", 1)
                return out
            raise InfraError("malformed validation panel in cache")
        datasets: Dict[str, Any] = {}
        for ds, bkey, bid, msha in self.cache.db.execute(
            "SELECT dataset, batch_key, batch_id, meta_sha256 FROM growing_batches "
            "WHERE split = 'val' AND status = 'admitted'"
        ).fetchall():
            datasets[str(ds).lower()] = {
                "batch_key": str(bkey), "batch_id": str(bid), "meta_sha256": str(msha or ""),
            }
        val_row = self.cache.db.execute(
            "SELECT subjects_json, shards_json FROM metadata WHERE generation = ?",
            (VAL_METADATA_GENERATION,),
        ).fetchone()
        panel: Dict[str, Any] = {"version": 1, "datasets": datasets}
        if val_row is not None:
            if val_row[0]:
                panel["subjects"] = list(json.loads(val_row[0]))
            if val_row[1]:
                panel["shard_relpaths"] = list(json.loads(val_row[1]))
        return panel

    def _configure_validation(self) -> None:
        if not self.validation_datasets and not self._val_panel["datasets"]:
            return
        policy = json.dumps([self.campaign, sorted(self.validation_datasets), self.require_all_validation])
        with self.cache.transaction():
            db = self.cache.db
            db.execute("INSERT OR IGNORE INTO cache_meta(key,value) VALUES ('validation_required', ?)", (policy,))
            if db.execute("SELECT value FROM cache_meta WHERE key='validation_required'").fetchone()[0] != policy:
                raise ProducerError("validation campaign or dataset selection changed; use a fresh cache")
            panel = self._val_panel
            previous = self.cache.validation_panel_hash()
            if panel["datasets"]:
                self._freeze_panel(panel)
                if previous and previous != panel.get("validation_panel_sha256"):
                    raise ProducerError("frozen validation panel changed")
                db.execute("INSERT OR REPLACE INTO cache_meta(key,value) VALUES ('validation_panel', ?)",
                           (json.dumps(panel, sort_keys=True),))

    def _freeze_panel(self, panel: Dict[str, Any]) -> None:
        datasets = set(panel["datasets"])
        if not datasets.issubset(self.validation_datasets):
            raise ProducerError("validation panel contains unconfigured datasets")
        if self.require_all_validation and datasets != self.validation_datasets:
            return
        # Read the committed identity, not publisher-local IDs. Also upgrades
        # pre-freeze caches without making up window or subject membership.
        subjects, shards = self.cache.db.execute(
            "SELECT subjects_json, shards_json FROM metadata WHERE generation=-1"
        ).fetchone()
        rels = set(json.loads(shards))
        hashes = {}
        windows = []
        for rel, payload_sha, mrel, manifest_sha in self.cache.db.execute(
            "SELECT shard_relpath,payload_sha256,manifest_relpath,manifest_sha256 "
            "FROM shards WHERE state='resident' AND split=1"
        ):
            if rel in rels:
                hashes[rel] = [payload_sha, manifest_sha]
                fmt = "parquet" if mrel.endswith(".parquet") else "jsonl"
                windows.extend(int(r["window_uid"]) for r in _read_table(self.cache.store_dir / mrel, fmt))
        if not windows or rels != hashes.keys():
            raise InfraError("incomplete validation panel cannot be frozen")
        panel.update(version=2, campaign=self.campaign, dataset_ids=sorted(datasets),
                     subjects=sorted(json.loads(subjects)), window_ids=sorted(windows), shard_hashes=hashes)
        panel["validation_panel_sha256"] = self.cache.panel_digest(panel)

    def _plan_sub_batches(self, selected: Sequence[Mapping[str, Any]]) -> List[List[Mapping[str, Any]]]:
        """Partition train shard rows into target-sized logical sub-batches.

        Sub-batches align with the generation window budget (target windows
        derived from ``generation_target_hours`` or ``generation_target_windows``)
        and byte budget (``generation_max_bytes`` capped by cache quota), so
        ``max_prefetch_ahead`` bounds logical generation-sized chunks rather
        than letting an arbitrarily large catalog batch bypass generation
        sizing.  A single shard is atomic and never split across sub-batches.
        """
        quota = int(self.cache.quota_bytes)
        byte_cap = quota if self.generation_max_bytes is None else min(int(self.generation_max_bytes), quota)
        target_windows = int(self.generation_target_windows)
        max_shards = self.sub_batch_max_shards
        chunks: List[List[Mapping[str, Any]]] = []
        cur: List[Mapping[str, Any]] = []
        cur_windows = 0
        cur_bytes = 0
        for row in selected:
            w = int(row.get("n_rows", 0) or 0)
            b = int(row.get("size_bytes", 0) or 0) + int(row.get("manifest_size", 0) or 0)
            if cur and (
                cur_windows + w > target_windows
                or cur_bytes + b > byte_cap
                or (max_shards is not None and len(cur) >= max_shards)
            ):
                chunks.append(cur)
                cur, cur_windows, cur_bytes = [], 0, 0
            cur.append(row)
            cur_windows += w
            cur_bytes += b
        if cur:
            chunks.append(cur)
        return chunks

    # ------------------------------------------------------------------
    # token-buffer watermarks (public stream.buffer config)

    def _time_tokens_per_window(self) -> int:
        cfg = self.config if isinstance(self.config, Mapping) else {}
        data_cfg = cfg.get("data") if isinstance(cfg.get("data"), Mapping) else {}
        model_cfg = cfg.get("model") if isinstance(cfg.get("model"), Mapping) else {}
        buf = self.stream_cfg.get("buffer")
        buf = buf if isinstance(buf, Mapping) else {}
        patch = int(buf.get("patch_samples") or data_cfg.get("patch_samples") or data_cfg.get("patch_len")
                    or model_cfg.get("patch_len") or model_cfg.get("patch_samples") or 32)
        stride = int(buf.get("patch_stride") or data_cfg.get("patch_stride") or model_cfg.get("patch_stride") or patch)
        if not 0 < patch <= self.preprocess.window_samples or stride <= 0:
            raise ValueError("invalid stream patch geometry")
        return 1 + (int(self.preprocess.window_samples) - patch) // stride

    def _batch_rows_valid_tokens(self, manifests: Mapping[str, list]) -> int:
        override = self.token_buffer_cfg.get("tokens_per_window")
        if override is not None:
            return int(override) * sum(map(len, manifests.values()))
        try:
            channels = sum(int(win["valid_mask_hex"], 16).bit_count()
                           for rows in manifests.values() for win in rows)
        except (KeyError, ValueError, TypeError) as exc:
            raise QuarantineError("invalid window channel mask") from exc
        return channels * self._time_tokens_per_window()

    def _observe_token_consumption(self) -> Tuple[float, float]:
        now = time.time()
        report_tps = 0.0
        fresh_tps = 0.0
        try:
            data = json.loads(
                (self.cache_dir / "consumer_status.json").read_text(encoding="utf-8")
            )
            if isinstance(data, Mapping):
                updated = float(data.get("updated_at", 0) or 0)
                timeout = float(
                    self.token_buffer_cfg.get("consumer_status_timeout_seconds", 3600.0)
                )
                if now - updated <= timeout:
                    report_tps = max(0.0, float(data.get("global_valid_tokens_per_sec", 0.0) or 0.0))
                    fresh_tps = max(0.0, float(data.get("fresh_valid_tokens_per_second", 0) or 0))
        except (OSError, ValueError, TypeError):
            pass

        return report_tps, fresh_tps

    def _token_watermark_decision(
        self, *, is_val: bool, forced_generation: Optional[int] = None
    ) -> Tuple[bool, Dict[str, Any]]:
        """Single token-watermark gate and metrics snapshot entry.

        High watermark pauses NEW train downloads once ready tokens exceed the
        high watermark and keeps them paused until ready tokens reach or
        fall below the low watermark. Validation, replay and explicit
        ``force=True`` never block on token watermarks; ``max_prefetch_ahead``
        and ``quota_bytes`` remain independent hard caps.
        """
        enabled = bool(self.token_buffer_cfg.get("enabled", False))
        ready_tokens = 0
        n_ready = 0
        measured_tps, fresh_tps = self._observe_token_consumption()
        low_t = 0
        high_t = 0
        if enabled:
            ready = self.cache.ready_generations(self.cache.current_generation)
            ready_tokens = sum(ready.values())
            n_ready = len(ready)
            low_t = int(self.token_buffer_cfg["low_watermark_tokens"])
            high_t = int(self.token_buffer_cfg["high_watermark_tokens"])

        ref_tps = float(self.token_buffer_cfg.get("reference_tokens_per_second", 20000.0))
        eff_tps = measured_tps if measured_tps > 0 else ref_tps
        bypass = (
            not enabled or is_val or forced_generation is not None
            or self._force_once or self._replay_mode
        )
        block = False
        if not bypass:
            if self._buffer_paused:
                if ready_tokens <= low_t:
                    self._buffer_paused = False
                else:
                    block = True
            elif ready_tokens >= high_t:
                self._buffer_paused = True
                block = True
        if self._state.get("buffer_paused") != self._buffer_paused:
            self._state["buffer_paused"] = self._buffer_paused

        low_active = bool(enabled and ready_tokens < low_t)
        self._metrics.update(
            ready_buffer_tokens=int(ready_tokens),
            ready_buffer_generations=int(n_ready),
            consumed_valid_tokens_per_second=round(measured_tps, 3),
            trainer_consumed_valid_tokens_per_second=round(measured_tps, 3),
            fresh_valid_tokens_per_second=round(fresh_tps, 3),
            buffer_remaining_seconds=round(ready_tokens / eff_tps, 3) if enabled else 0,
            low_watermark_tokens=int(low_t),
            high_watermark_tokens=int(high_t),
            buffer_paused_high_watermark=int(self._buffer_paused),
            prefetch_priority_low_watermark=int(low_active),
        )
        return block, {
            "ready_buffer_tokens": int(ready_tokens),
            "low_watermark_tokens": int(low_t),
            "high_watermark_tokens": int(high_t),
            "buffer_paused": bool(self._buffer_paused),
        }

    def _prioritize_low_watermark_ready(
        self, ready: List[Tuple[str, Any, Mapping[str, Any]]]
    ) -> Tuple[bool, List[str]]:
        """Reorder non-validation descriptors to complete generations fastest.

        Validation items keep their exact front positions.  Among train batches,
        prefer ones that fit a single logical generation (so ``max_prefetch_ahead``
        never strands a partial split batch) and then smaller byte footprints.
        Stable tie-break preserves original catalog order.
        """
        # _ready_priority puts configured validation datasets first; preserve
        # their priority tier explicitly too.
        non_val_positions = [
            i for i, item in enumerate(ready)
            if not (
                str(item[2].get("dataset") or "").lower() in self.validation_datasets
                and self._normalize_split(item[2].get("split")) == "val"
            )
        ]
        non_val_items = [ready[i] for i in non_val_positions]
        before = [self._desc_sort_identity(d) for _, _, d in non_val_items]
        quota = int(self.cache.quota_bytes)
        byte_cap = quota if self.generation_max_bytes is None else min(int(self.generation_max_bytes), quota)

        def _key(pair):
            pos, item = pair
            desc = item[2]
            w = int(desc.get("window_count") or 0)
            b = int(desc.get("total_bytes") or 0)
            fits = w <= int(self.generation_target_windows) and b <= byte_cap
            return (0 if fits else 1, b, pos)

        ordered = [
            item for _, item in sorted(enumerate(non_val_items), key=_key)
        ]
        after = [self._desc_sort_identity(d) for _, _, d in ordered]
        new_ready = list(ready)
        for idx, item in zip(non_val_positions, ordered):
            new_ready[idx] = item
        ready[:] = new_ready
        return before != after, before

    @staticmethod
    def _desc_sort_identity(desc: Mapping[str, Any]) -> str:
        return "|".join([
            str(desc.get("dataset") or ""),
            str(desc.get("root") or ""),
            str(desc.get("split") or ""),
            str(desc.get("batch_id") or ""),
        ])

    def _val_dataset_admitted(self, dataset: str) -> bool:
        ds = str(dataset).lower()
        if ds in (self._val_panel.get("datasets") or {}):
            return True
        row = self.cache.db.execute(
            "SELECT 1 FROM growing_batches WHERE dataset = ? AND split = 'val' "
            "AND status = 'admitted' LIMIT 1",
            (str(dataset).lower(),),
        ).fetchone()
        return row is not None

    def _parse_checked_manifest(
        self,
        mrel: str,
        raw_path: Path,
        row: Mapping[str, Any],
        rec_by_ext: Mapping[int, Mapping[str, Any]],
        windows_by_rec: Dict[int, Dict[int, int]],
    ) -> List[Dict[str, Any]]:
        fmt = "parquet" if mrel.endswith(".parquet") else "jsonl"
        try:
            rows = _read_table(raw_path, fmt)
        except (ValueError, TypeError, KeyError) as exc:
            raise QuarantineError(f"cannot read manifest {mrel}: {exc}") from exc
        if len(rows) != int(row.get("n_rows", len(rows))):
            raise QuarantineError(
                f"manifest {mrel} row count {len(rows)} != index n_rows "
                f"{row.get('n_rows')}"
            )
        for pos, win in enumerate(rows):
            try:
                ext_rec = int(win["recording_id"])
                ext_uid = int(win["window_uid"])
            except (KeyError, TypeError, ValueError) as exc:
                raise QuarantineError(f"manifest {mrel} missing ids") from exc
            if ext_rec not in rec_by_ext:
                raise QuarantineError(
                    f"manifest {mrel} references unknown recording {ext_rec}"
                )
            if "window_samples" in win and not _approx_equal(
                win["window_samples"], self.preprocess.window_samples
            ):
                raise QuarantineError(f"manifest {mrel} window_samples mismatch")
            offset = int(win.get("window_index", pos))
            if offset < 0:
                raise QuarantineError(f"manifest {mrel} negative window_index")
            rec_windows = windows_by_rec.setdefault(ext_rec, {})
            if ext_uid in rec_windows and rec_windows[ext_uid] != offset:
                raise QuarantineError(
                    f"manifest {mrel} conflicting window_uid {ext_uid}"
                )
            rec_windows[ext_uid] = offset
        return rows

    def _build_admission_row(
        self,
        seq: int,
        irow: Mapping[str, Any],
        manifest_rows: Mapping[str, List[Dict[str, Any]]],
        rec_map: Mapping[int, Tuple[Dict[str, Any], Dict[int, int]]],
        *,
        dataset: str,
        batch_hash: str,
        generation: int,
        is_val: bool,
        rewritten_dir: Path,
        payload_path: Path,
    ) -> Tuple[Dict[str, Any], str, Path, Path]:
        mrel = str(irow["manifest_relpath"])
        fmt = "parquet" if mrel.endswith(".parquet") else "jsonl"
        rewritten: List[Dict[str, Any]] = []
        for win in manifest_rows[mrel]:
            ext_rec = int(win["recording_id"])
            ext_uid = int(win["window_uid"])
            new_rec, uid_map = rec_map[ext_rec]
            new_win = dict(win)
            new_win["recording_id"] = int(new_rec["recording_id"])
            new_win["dataset_index"] = int(new_rec["dataset_index"])
            new_win["subject_index"] = int(new_rec["subject_index"])
            new_win["window_uid"] = int(uid_map[ext_uid])
            rewritten.append(new_win)
        rewritten_path = rewritten_dir / f"manifest_{seq:05d}.{fmt}"
        _write_table(rewritten, rewritten_path, fmt)
        msize = rewritten_path.stat().st_size
        msha = _sha256_file(rewritten_path)
        raw_shard = str(irow.get("shard_relpath") or "")
        if not raw_shard:
            raise QuarantineError("shard index row missing shard_relpath")
        shard_rel = self._deterministic_relpath(
            raw_shard, dataset=dataset, batch_hash=batch_hash,
            subdir="shards", seq=seq,
        )
        manifest_rel = self._deterministic_relpath(
            mrel, dataset=dataset, batch_hash=batch_hash,
            subdir="manifests", seq=seq,
        )
        row = dict(irow)
        row.update(
            generation=int(generation),
            split=1 if is_val else int(irow.get("split", 0)),
            shard_relpath=shard_rel,
            manifest_relpath=manifest_rel,
            manifest_size=msize,
            manifest_sha256=msha,
        )
        return row, raw_shard, Path(payload_path), rewritten_path

    # ------------------------------------------------------------------
    # batch admission

    def _process_batch(
        self,
        source_id: str,
        desc: Mapping[str, Any],
        *,
        forced_generation: Optional[int] = None,
        forced_split: Optional[str] = None,
        shard_relpaths: Optional[Sequence[str]] = None,
        write_ledger: bool = True,
    ) -> Dict[str, Any]:
        dataset = str(desc.get("dataset") or desc.get("dataset_id") or "").lower()
        batch_id = str(desc.get("batch_id") or desc.get("id") or "")
        if not dataset or not batch_id:
            raise QuarantineError("batch descriptor missing dataset/batch_id")
        desc = dict(desc)
        raw_subset = shard_relpaths if shard_relpaths is not None else desc.get("shard_relpaths")
        subset_rels: Optional[List[str]] = None
        if raw_subset is not None:
            subset_rels = sorted({str(r) for r in raw_subset})
            if not subset_rels:
                raise QuarantineError("shard_relpaths subset must not be empty")
            sub_hash = hashlib.sha256(
                json.dumps(subset_rels, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:16]
            source_batch_id = str(desc.get("source_batch_id") or batch_id.split("@", 1)[0])
            suffix = f"@{sub_hash}"
            desc["source_batch_id"] = source_batch_id
            desc["batch_id"] = source_batch_id if source_batch_id.endswith(suffix) else f"{source_batch_id}{suffix}"
            desc["shard_relpaths"] = subset_rels
            batch_id = desc["batch_id"]
        desc_split = self._normalize_split(
            forced_split if forced_split is not None else desc.get("split")
        )
        if forced_split is not None and not desc.get("split") and desc_split:
            desc["split"] = desc_split
        key = self._batch_key(source_id, desc, dataset, batch_id)
        prior = self._retry_row(key)
        if prior and prior[0] == "retry_wait" and prior[2] and time.time() < prior[2]:
            return {"status": "retry_wait", "batch_key": key, "backpressure": prior[3] == "pressure"}
        if prior and self._is_terminal_status(prior[0]):
            return {"status": "exists", "batch_key": key, "dataset": dataset, "batch_id": batch_id}

        # Immutable batch identity: the same (source,dataset,batch_id,split)
        # with different content is a conflict, never a second admission.
        meta_sha_value = str(desc.get("meta_sha256") or desc.get("meta_hash") or "")
        conflict_rows = self.cache.db.execute(
            "SELECT batch_key, meta_sha256 FROM growing_batches "
            "WHERE source = ? AND dataset = ? AND batch_id = ? AND split = ?",
            (source_id, dataset, batch_id, desc_split),
        ).fetchall()
        for old_key, old_meta in conflict_rows:
            if str(old_key) != key and str(old_meta or "") != meta_sha_value:
                reason = (
                    f"immutable batch conflict for {dataset}/{batch_id}/{desc_split}: "
                    f"meta_sha256 changed {old_meta!r} -> {meta_sha_value!r}"
                )
                self._record_batch(
                    key, source_id, desc, dataset, batch_id, "quarantined",
                    reason, desc_split or None, None,
                )
                return {
                    "status": "quarantined", "reason": reason, "batch_key": key,
                    "dataset": dataset, "batch_id": batch_id,
                    "split": desc_split or None, "generation": None,
                }

        def decide(status: str, reason: Optional[str] = None, split: Optional[str] = None,
                   generation: Optional[int] = None, retry_kind: Optional[str] = None,
                   **extra: Any) -> Dict[str, Any]:
            self._record_batch(
                key, source_id, desc, dataset, batch_id, status, reason, split, generation,
                retry_kind=retry_kind,
            )
            if status in _TERMINAL_BATCH_STATUSES:
                self._mark_progress()
            out: Dict[str, Any] = {
                "status": status, "reason": reason, "batch_key": key,
                "dataset": dataset, "batch_id": batch_id,
                "split": split, "generation": generation,
            }
            out.update(extra)
            return out

        catalog = self._catalog_for(source_id)
        stage_dir = (
            self.staging_dir
            / "growing"
            / _safe_part(dataset, "ds")
            / f"{_safe_part(batch_id)}_{desc_split or 'any'}"
        )
        try:
            try:
                payload = catalog.metadata(desc)
            except (CatalogAccessError, RedirectSecurityError):
                raise
            except (RetryableCatalogError, IncompleteBatchError, ConnectionError, TimeoutError) as exc:
                raise TransientBatchError(
                    f"catalog metadata fetch failed: {type(exc).__name__}: {exc}"
                ) from exc
            except (CatalogError, ValueError, KeyError, TypeError) as exc:
                raise QuarantineError(f"invalid catalog metadata: {exc}") from exc
            if not isinstance(payload, Mapping):
                raise QuarantineError("catalog metadata returned non-mapping")
            meta = payload.get("meta") or {}
            splits = payload.get("splits") or {}
            index_rows = list(payload.get("index") or [])
            recordings = list(payload.get("recordings") or [])
            if (not isinstance(meta, Mapping) or not isinstance(splits, Mapping)
                    or any(not isinstance(row, Mapping) for row in index_rows)
                    or any(not isinstance(row, Mapping) for row in recordings)):
                raise QuarantineError("invalid metadata schema")
            if not meta or not splits or not index_rows or not recordings:
                raise QuarantineError("metadata incomplete (meta/splits/index/recordings)")
            if meta.get("version") not in (None, "layer2_v2"):
                raise QuarantineError(f"unsupported corpus version: {meta.get('version')!r}")
            self._validate_geometry(meta, self.preprocess)
            approvals = self._approvals_for(dataset)
            meta_fp = meta.get("preprocess_fingerprint")
            expected_meta_fp = (
                self._approval_expected(approvals, "expected_preprocess_fingerprint")
                or self._preprocess_fp
            )
            if meta_fp:
                if str(meta_fp).lower() != expected_meta_fp.lower():
                    raise QuarantineError(
                        "preprocess fingerprint mismatch with growing campaign/approval"
                    )
            elif not self._approval_flag(approvals, "allow_missing_preprocess_fingerprint"):
                raise QuarantineError(
                    "legacy metadata lacks preprocess_fingerprint and no explicit "
                    "approval allows it"
                )

            gov_fp = splits.get("governance_fingerprint")
            expected_gov_fp = (
                self._approval_expected(approvals, "expected_governance_fingerprint")
                or self.policy.fingerprint()
            )
            if gov_fp not in (None, ""):
                if str(gov_fp).lower() != expected_gov_fp.lower():
                    raise QuarantineError(
                        "splits governance_fingerprint mismatch with campaign/approval"
                    )
            elif not self._approval_flag(approvals, "allow_missing_governance_fingerprint"):
                raise QuarantineError(
                    "splits lack governance_fingerprint and no explicit approval allows it"
                )
            split_train = set(splits.get("train_subjects") or [])
            split_val = set(splits.get("val_subjects") or [])
            if split_train & split_val:
                raise QuarantineError("splits train_subjects and val_subjects overlap")

            desc_split = self._normalize_split(
                forced_split if forced_split is not None else desc.get("split")
            )
            if forced_split is not None:
                is_val = desc_split == "val"
            elif desc_split:
                if desc_split == "val":
                    if dataset not in self.validation_datasets:
                        return decide(
                            "skipped", "val descriptor ignored for non-validation dataset",
                            split="val",
                        )
                    is_val = True
                else:
                    is_val = False
            else:
                split_flags = [int(row.get("split", 0)) for row in index_rows]
                is_val = (
                    dataset in self.validation_datasets
                    and bool(split_flags)
                    and all(s == 1 for s in split_flags)
                )
            split_name = "val" if is_val else "train"
            if is_val and (self._val_panel.get("validation_panel_sha256") or self._val_dataset_admitted(dataset)):
                return decide(
                    "skipped", f"validation dataset {dataset} already admitted",
                    split="val",
                )

            generation = VAL_METADATA_GENERATION if is_val else int(self._state["next_generation"])
            if forced_generation is not None and int(forced_generation) != generation:
                raise ProducerError(f"replay expected {forced_generation}, next generation is {generation}")
            if not is_val:
                current = max(int(self.cache.current_generation), -1)
                if (forced_generation is not None or not self._force_once) and generation - current > self.max_prefetch_ahead:
                    return {
                        "status": "blocked", "batch_key": key,
                        "generation": generation, "split": split_name,
                    }

            if not is_val:
                wm_block, wm_snap = self._token_watermark_decision(
                    is_val=False, forced_generation=forced_generation
                )
                if wm_block:
                    return {
                        "status": "buffer_paused", "batch_key": key,
                        "generation": generation, "split": split_name,
                        "ready_buffer_tokens": wm_snap["ready_buffer_tokens"],
                        "low_watermark_tokens": wm_snap["low_watermark_tokens"],
                        "high_watermark_tokens": wm_snap["high_watermark_tokens"],
                        "reason": "token buffer high watermark: new train downloads paused",
                    }
            else:
                self._token_watermark_decision(is_val=True)

            if is_val:
                selected = [
                    row for row in index_rows if int(row.get("split", 0)) == 1
                ]
            else:
                selected = [
                    row for row in index_rows if int(row.get("split", 0)) == 0
                ]
            if subset_rels is not None:
                wanted = set(subset_rels)
                selected = [row for row in selected if str(row.get("shard_relpath")) in wanted]
                if not selected or len(selected) != len(wanted):
                    raise QuarantineError(
                        f"shard_relpaths subset matched {len(selected)}/{len(wanted)} "
                        f"{split_name} shards"
                    )
            elif not selected:
                raise QuarantineError(
                    "val descriptor contains no val shards" if is_val else "batch contains no train shards"
                )

            # Explicit capacity precheck before any manifest/payload download:
            # a shard that cannot fit the cache quota even by itself can never
            # succeed — fail deterministically instead of looping in backpressure.
            for row in selected:
                shard_bytes = int(row.get("size_bytes", 0) or 0) + int(row.get("manifest_size", 0) or 0)
                if shard_bytes > int(self.cache.quota_bytes):
                    raise QuarantineError(
                        f"shard {row.get('shard_relpath')} size {shard_bytes} bytes exceeds "
                        f"cache quota_bytes {self.cache.quota_bytes}: indivisible shard "
                        "cannot ever fit (explicit capacity failure)"
                    )

            # Split oversized train catalog batches into target-window logical
            # generations (sub-batches) BEFORE downloading shards.  Each sub-batch
            # is admitted by shard_relpaths as its own generation sharing
            # source_batch_id, gated per sub-batch by max_prefetch_ahead.
            if (
                not is_val
                and subset_rels is None
                and forced_generation is None
                and self.split_large_batches
                and not self._replay_mode
            ):
                chunks = self._plan_sub_batches(selected)
                if len(chunks) > 1:
                    sub_results: List[Dict[str, Any]] = []
                    current = max(int(self.cache.current_generation), -1)
                    for chunk in chunks:
                        next_gen = int(self._state.get("next_generation", 0))
                        if not self._force_once and next_gen - current > self.max_prefetch_ahead:
                            sub_results.append({
                                "status": "blocked", "generation": next_gen,
                                "split": "train", "batch_key": None,
                                "source_batch_id": batch_id,
                            })
                            break
                        rels = [str(r["shard_relpath"]) for r in chunk]
                        sub_res = self._process_batch(source_id, desc, shard_relpaths=rels)
                        sub_results.append(sub_res)
                        if sub_res.get("status") == "buffer_paused":
                            break
                    return {
                        "status": "split", "batch_key": key, "dataset": dataset,
                        "batch_id": batch_id, "split": split_name, "sub_results": sub_results,
                    }

            plan_payload = {
                "descriptor": {k: v for k, v in desc.items() if k != "files"},
                "shards": [
                    {
                        k: row.get(k)
                        for k in (
                            "shard_relpath", "manifest_relpath", "split",
                            "channel_bucket", "n_rows", "size_bytes",
                            "payload_sha256", "manifest_size", "manifest_sha256",
                        )
                    }
                    for row in selected
                ],
            }
            catalog_hash = hashlib.sha256(
                json.dumps(plan_payload, sort_keys=True, separators=(",", ":"), default=str)
                .encode("utf-8")
            ).hexdigest()
            catalog_sequence = (
                desc.get("catalog_sequence")
                or desc.get("sequence")
                or getattr(self, "_current_sequence", None)
            )
            desc["catalog_hash"] = catalog_hash
            if catalog_sequence is not None:
                desc["sequence"] = catalog_sequence
                desc["catalog_sequence"] = catalog_sequence

            rec_by_ext = {int(rec["recording_id"]): rec for rec in recordings}
            if len(rec_by_ext) != len(recordings):
                raise QuarantineError("duplicate recording_id in batch recordings")
            selected_bytes = sum(
                int(row.get("size_bytes", 0)) + int(row.get("manifest_size", 0))
                for row in selected
            )
            if is_val and self.validation_max_bytes:
                prior_val_bytes = int(self.cache.db.execute(
                    "SELECT COALESCE(SUM(size_bytes + manifest_size), 0) FROM shards "
                    "WHERE split = 1 AND state = 'resident'"
                ).fetchone()[0] or 0)
                resident_val = {
                    r[0] for r in self.cache.db.execute(
                        "SELECT shard_relpath FROM shards WHERE split = 1 AND state = 'resident'"
                    ).fetchall()
                }
                added_bytes = sum(
                    int(r.get("size_bytes", 0) or 0) + int(r.get("manifest_size", 0) or 0)
                    for r in selected if str(r.get("shard_relpath")) not in resident_val
                )
                total_panel_bytes = prior_val_bytes + added_bytes
                if total_panel_bytes > self.validation_max_bytes:
                    raise QuarantineError(
                        f"fixed validation panel {total_panel_bytes} bytes (batch "
                        f"{selected_bytes} + prior {prior_val_bytes}) exceeds validation_max_bytes "
                        f"{self.validation_max_bytes}"
                    )
            if (
                not is_val
                and self.generation_max_bytes is not None
                and selected_bytes > self.generation_max_bytes
            ):
                log.warning(
                    "batch %s/%s is %d bytes, larger than generation_max_bytes=%d; "
                    "admitting as an indivisible generation",
                    dataset, batch_id, selected_bytes, self.generation_max_bytes,
                )

            workers = int(self._source_download_workers.get(source_id, 1))
            for row in selected:
                if not str(row.get("manifest_relpath") or ""):
                    raise QuarantineError("shard index row missing manifest_relpath")
                if not str(row.get("shard_relpath") or ""):
                    raise QuarantineError("shard index row missing shard_relpath")

            self._maybe_fetch_globals(catalog, desc, meta, desc, stage_dir)
            manifest_rows: Dict[str, List[Dict[str, Any]]] = {}
            windows_by_rec: Dict[int, Dict[int, int]] = {}
            manifests_dir = stage_dir / "remote"
            rows_to_admit: List[Tuple[Dict[str, Any], str, Path, Path]] = []
            rewritten_dir = stage_dir / "rewritten"
            rewritten_dir.mkdir(parents=True, exist_ok=True)
            batch_hash = self._batch_content_hash(selected)

            if workers <= 1:
                # Serial path (default when download.workers is unset or 1).
                for row in selected:
                    mrel = str(row.get("manifest_relpath") or "")
                    raw_path = self._fetch_file(
                        catalog, desc, mrel, manifests_dir,
                        int(row.get("manifest_size", 0)),
                        str(row.get("manifest_sha256") or ""),
                    )
                    manifest_rows[mrel] = self._parse_checked_manifest(
                        mrel, Path(raw_path), row, rec_by_ext, windows_by_rec
                    )
            else:
                # Bounded concurrent manifest download; parse/validate on the
                # main thread in deterministic order as each future completes.
                with _ShardDownloadPool(workers) as pool:
                    manifest_futs = [
                        pool.submit(
                            self._fetch_file, catalog, desc,
                            str(row["manifest_relpath"]), manifests_dir,
                            int(row.get("manifest_size", 0)),
                            str(row.get("manifest_sha256") or ""),
                        )
                        for row in selected
                    ]
                    for row, fut in zip(selected, manifest_futs):
                        mrel = str(row["manifest_relpath"])
                        raw_path = fut.result()
                        manifest_rows[mrel] = self._parse_checked_manifest(
                            mrel, Path(raw_path), row, rec_by_ext, windows_by_rec
                        )

            used_subjects: set = set()
            rec_map: Dict[int, Tuple[Dict[str, Any], Dict[int, int]]] = {}
            new_recordings: List[Dict[str, Any]] = []
            for ext_rec in sorted(windows_by_rec):
                rec = rec_by_ext.get(ext_rec)
                if rec is None:
                    continue
                canon_subject = str(
                    rec.get("canonical_subject_id")
                    or f"{dataset}:{rec.get('subject_id', '')}"
                )
                subject_id = str(rec.get("subject_id", ""))
                rec_dataset = str(rec.get("dataset_id") or dataset).lower()
                if (
                    rec_dataset in self.policy.datasets
                    or canon_subject in self.policy.subjects
                    or subject_id in self.policy.subjects
                ):
                    raise QuarantineError(
                        f"batch violates governance holdout: {rec_dataset}/{canon_subject}"
                    )
                uid_to_offset = windows_by_rec[ext_rec]
                offset_values = list(uid_to_offset.values())
                if len(set(offset_values)) != len(offset_values):
                    raise QuarantineError(
                        f"recording {ext_rec} has duplicate window_index offsets"
                    )
                offsets_sorted = sorted(offset_values)
                pos_by_offset = {off: pos for pos, off in enumerate(offsets_sorted)}
                source_key = (
                    f"growing:{source_id}:{dataset}:{batch_id}:"
                    f"{meta_sha_value}:{split_name}:{ext_rec}"
                )
                ds_idx, sub_idx, new_rec_id, first_uid = self._allocator.reserve(
                    rec_dataset,
                    canon_subject,
                    len(uid_to_offset),
                    source_key=source_key,
                    offsets=offsets_sorted,
                )
                uid_map = {
                    ext_uid: first_uid + pos_by_offset[offset]
                    for ext_uid, offset in uid_to_offset.items()
                }
                new_rec = dict(rec)
                new_rec.update(
                    recording_id=new_rec_id,
                    dataset_index=ds_idx,
                    subject_index=sub_idx,
                    canonical_subject_id=canon_subject,
                    dataset_id=rec_dataset,
                    split=1 if is_val else 0,
                )
                new_recordings.append(new_rec)
                rec_map[ext_rec] = (new_rec, uid_map)
                used_subjects.add(canon_subject)

            if not new_recordings:
                raise QuarantineError("batch has recordings rows but no windows")
            if is_val:
                prior_train: set = set()
                for (subjects_json,) in self.cache.db.execute(
                    "SELECT subjects_json FROM metadata WHERE generation >= 0"
                ).fetchall():
                    prior_train.update(json.loads(subjects_json))
                if used_subjects & prior_train:
                    raise QuarantineError(
                        "validation batch subjects overlap existing train subjects"
                    )
                existing_val_subjects = self._subjects_from_metadata(
                    VAL_METADATA_GENERATION
                )
                if used_subjects & existing_val_subjects:
                    raise QuarantineError(
                        "validation batch subjects overlap existing validation subjects"
                    )
                overlap = split_train & used_subjects
                if overlap:
                    raise QuarantineError(
                        f"validation batch contains subjects marked train in splits: "
                        f"{sorted(overlap)[:3]}"
                    )
            else:
                val_subjects = self._subjects_from_metadata(VAL_METADATA_GENERATION)
                if used_subjects & val_subjects:
                    raise QuarantineError(
                        "train batch subjects overlap fixed validation subjects"
                    )
                overlap = split_val & used_subjects
                if overlap:
                    raise QuarantineError(
                        f"train batch contains subjects marked val in splits: {sorted(overlap)[:3]}"
                    )

            if workers <= 1:
                for seq, irow in enumerate(selected):
                    payload_path = self._fetch_file(
                        catalog, desc, str(irow["shard_relpath"]), stage_dir / "payloads",
                        int(irow.get("size_bytes", 0)),
                        str(irow.get("payload_sha256") or ""),
                    )
                    rows_to_admit.append(
                        self._build_admission_row(
                            seq, irow, manifest_rows, rec_map,
                            dataset=dataset, batch_hash=batch_hash,
                            generation=int(generation), is_val=is_val,
                            rewritten_dir=rewritten_dir,
                            payload_path=Path(payload_path),
                        )
                    )
            else:
                # Payload download pipeline (download.workers): worker threads
                # only fetch/verify payload bytes into staging while the main
                # thread rewrites manifests in order; SQLite admission below
                # still runs serially on the main thread in ``selected`` order.
                with _ShardDownloadPool(workers) as pool:
                    payload_futs = [
                        pool.submit(
                            self._fetch_file, catalog, desc,
                            str(irow["shard_relpath"]), stage_dir / "payloads",
                            int(irow.get("size_bytes", 0)),
                            str(irow.get("payload_sha256") or ""),
                        )
                        for irow in selected
                    ]
                    for seq, (irow, fut) in enumerate(zip(selected, payload_futs)):
                        payload_path = fut.result()
                        rows_to_admit.append(
                            self._build_admission_row(
                                seq, irow, manifest_rows, rec_map,
                                dataset=dataset, batch_hash=batch_hash,
                                generation=int(generation), is_val=is_val,
                                rewritten_dir=rewritten_dir,
                                payload_path=Path(payload_path),
                            )
                        )

            admitted: List[str] = []
            for row, _raw_shard, payload_path, rewritten_path in rows_to_admit:
                try:
                    self.cache.admit(row, payload_path, rewritten_path)
                except (CachePressureError, InfraError, OSError):
                    raise
                except QuarantineError:
                    raise
                except ValueError as exc:
                    raise QuarantineError(
                        f"cache admission failed for {row['shard_relpath']}: {exc}"
                    ) from exc
                admitted.append(str(row["shard_relpath"]))

            batch_valid_tokens = self._batch_rows_valid_tokens(manifest_rows)
            reg_config = {
                **asdict(self.preprocess),
                "target_sfreq": float(meta.get("target_sfreq", self.preprocess.target_sfreq)),
                "window_seconds": float(meta.get("window_seconds", self.preprocess.window_seconds)),
                "window_samples": int(meta.get("window_samples", self.preprocess.window_samples)),
                "max_abs_uv": float(meta.get("max_abs_uv", self.preprocess.max_abs_uv)),
                "preprocess_fingerprint": self._preprocess_fp,
                "campaign": self.campaign,
                "catalog_hash": catalog_hash,
                "catalog_sequence": catalog_sequence,
                "sequence": catalog_sequence,
                "catalog_revision": desc.get("revision"),
                "dataset": dataset,
                "batch_id": batch_id,
                "batch_key": key,
                "source": source_id, "meta_sha256": meta_sha_value, "batch": dict(desc),
                "source_batch_id": str(desc.get("source_batch_id") or batch_id),
                "split": split_name,
                "valid_tokens": int(batch_valid_tokens),
            }
            subjects = sorted(used_subjects)
            record_keys = [
                f"growing:{key}:{rec['recording_id']}" for rec in new_recordings
            ]
            # Atomic commit: generation metadata AND growing_batches ledger row
            # (and fixed validation panel manifest for val) land together or
            # roll back together — a crash can never leave metadata without an
            # admitted ledger row (or vice versa).
            new_panel: Optional[Dict[str, Any]] = None
            with self.cache.transaction():
                reg_config["ledger_position"] = self.cache.db.execute(
                    "SELECT COALESCE(MAX(rowid), 0) + 1 FROM growing_batches"
                ).fetchone()[0]
                if is_val:
                    prior_val = self.cache.db.execute(
                        "SELECT recordings_json, subjects_json, shards_json "
                        "FROM metadata WHERE generation = ?",
                        (VAL_METADATA_GENERATION,),
                    ).fetchone()
                    if prior_val is not None:
                        prior_recs = json.loads(prior_val[0])
                        prior_subjects = set(json.loads(prior_val[1]))
                        merged_recs = list(prior_recs) + list(new_recordings)
                        merged_ids = [int(r["recording_id"]) for r in merged_recs]
                        if len(merged_ids) != len(set(merged_ids)):
                            raise QuarantineError(
                                "validation merge produced duplicate recording_id"
                            )
                        val_subjects = sorted(prior_subjects | used_subjects)
                        if prior_val[2] is None:
                            prior_shards = [
                                r[0] for r in self.cache.db.execute(
                                    "SELECT shard_relpath FROM shards "
                                    "WHERE state = 'resident' AND split = 1"
                                ).fetchall()
                            ]
                        else:
                            prior_shards = list(json.loads(prior_val[2]))
                        merged_shards = list(dict.fromkeys(prior_shards + admitted))
                        self.cache.register_metadata(
                            VAL_METADATA_GENERATION,
                            merged_recs,
                            val_subjects,
                            reg_config,
                            shard_relpaths=merged_shards,
                            record_keys=record_keys,
                            usage_writer_tag=None,
                        )
                    else:
                        self.cache.register_metadata(
                            VAL_METADATA_GENERATION,
                            new_recordings,
                            subjects,
                            reg_config,
                            shard_relpaths=admitted,
                            record_keys=record_keys,
                            usage_writer_tag=None,
                        )
                    datasets_map = dict(self._val_panel.get("datasets") or {})
                    datasets_map[dataset] = {
                        "batch_key": key,
                        "batch_id": batch_id,
                        "meta_sha256": meta_sha_value,
                        "source": source_id, "batch": dict(desc), "catalog_revision": desc.get("revision"),
                        "ledger_position": reg_config["ledger_position"],
                        "shard_relpaths": sorted(admitted),
                        "subjects": sorted(used_subjects),
                        "recording_ids": sorted(int(r["recording_id"]) for r in new_recordings),
                        "bytes": int(selected_bytes),
                    }
                    val_meta_row = self.cache.db.execute(
                        "SELECT subjects_json, shards_json FROM metadata WHERE generation = ?",
                        (VAL_METADATA_GENERATION,),
                    ).fetchone()
                    new_panel = {
                        "version": 1,
                        "datasets": datasets_map,
                        "subjects": json.loads(val_meta_row[0]) if val_meta_row else subjects,
                        "shard_relpaths": (
                            json.loads(val_meta_row[1])
                            if val_meta_row and val_meta_row[1] else sorted(admitted)
                        ),
                        "updated_at": time.time(),
                    }
                    self._freeze_panel(new_panel)
                    self.cache.db.execute(
                        "INSERT OR REPLACE INTO cache_meta (key, value) VALUES ('validation_panel', ?)",
                        (json.dumps(new_panel, sort_keys=True),),
                    )
                else:
                    self.cache.register_metadata(
                        int(generation),
                        new_recordings,
                        subjects,
                        reg_config,
                        shard_relpaths=admitted,
                        record_keys=record_keys,
                        usage_writer_tag=None,
                    )
                batch_plan, _ = self._insert_batch_row(
                    key, source_id, desc, dataset, batch_id, "admitted", None,
                    split_name, int(generation),
                )
        except QuarantineError as exc:
            # Deterministic data rejection: discard staging, quarantine forever.
            shutil.rmtree(stage_dir, ignore_errors=True)
            return decide("quarantined", str(exc))
        except CachePressureError as exc:
            # Keep stage_dir (payloads, manifests, .part files) for resume.
            return decide(
                "retry_wait", f"backpressure: {exc}", retry_kind="pressure",
                backpressure=True, retry_after_seconds=max(0.05, float(self.backpressure_poll_seconds)),
            )
        except OSError as exc:
            if getattr(exc, "errno", None) == errno.ENOSPC:
                return decide(
                    "retry_wait", f"backpressure: ENOSPC ({exc})", retry_kind="pressure",
                    backpressure=True, retry_after_seconds=max(0.05, float(self.backpressure_poll_seconds)),
                )
            raise
        except TransientBatchError as exc:
            return decide("retry_wait", str(exc), retry_kind="network")
        else:
            # SQLite COMMIT is irreversible. No exception here is eligible
            # for decide("retry_wait"), including a failed state/ledger write.
            if not is_val:
                self._state["next_generation"] = int(generation) + 1
            if new_panel is not None:
                self._val_panel = new_panel

            # Transaction committed: emit non-DB side effects and advance cursors.
            self._record_batch_effects(
                key, source_id, dataset, batch_id, "admitted", None, batch_plan
            )
            windows = sum(int(row.get("n_rows", 0)) for row in selected)
            batch_bytes = sum(int(row.get("size_bytes", 0)) for row, *_ in rows_to_admit)
            self._metrics["admitted_shards"] += len(admitted)
            self._metrics["bytes_admitted"] += batch_bytes
            self._metrics["admitted_windows"] += windows
            self._metrics["new_windows"] += windows
            if is_val:
                self._metrics["validation_windows"] += windows
                self._state["val_done"] = bool(self._val_panel.get("validation_panel_sha256"))
            else:
                self._metrics["growth_windows"] += windows
                self._metrics["train_windows"] += windows
                self._metrics["admitted_valid_tokens"] += int(batch_valid_tokens)
            self._state["next_recording_id"], self._state["next_window_uid"] = (
                self._allocator.snapshot()
            )
            self._save_state()
            self._mark_progress()
            shutil.rmtree(stage_dir, ignore_errors=True)
            return {
                "status": "admitted", "batch_key": key, "dataset": dataset,
                "batch_id": batch_id, "split": split_name, "generation": int(generation),
                "windows": windows, "shards": len(admitted),
            }

    # ------------------------------------------------------------------
    # polling

    def _poll_normal(self, force: bool) -> Dict[str, Any]:
        self._force_once = bool(force)
        self._metrics["catalog_polls"] += 1
        ready: List[Tuple[str, Any, Mapping[str, Any]]] = []
        quarantined: List[Dict[str, Any]] = []
        pending_total = 0
        all_sealed = bool(self._sources)
        poll_failed = 0
        poll_error_msg: Optional[str] = None
        last_revision = None
        last_sequence = None
        for source_id, _spec in self._sources:
            catalog = self._catalog_for(source_id)
            try:
                result = catalog.poll()
            except (RetryableCatalogError, TimeoutError, ConnectionError) as exc:
                # A 429/5xx/network blip during discovery must never kill the
                # producer or masquerade as sealed EOF.  Back off and retry.
                poll_failed += 1
                poll_error_msg = f"{source_id}: {type(exc).__name__}: {exc}"
                all_sealed = False
                log.warning("catalog poll failed for %s (will retry): %s", source_id, poll_error_msg)
                continue
            result = dict(result or {})
            all_sealed = all_sealed and bool(result.get("sealed"))
            pending = result.get("pending") or []
            for item in pending:
                if not isinstance(item, Mapping) or item.get("status") != "invalid":
                    pending_total += 1
                    continue
                dataset = str(item.get("dataset", "")).lower()
                batch_id = "invalid:" + str(item.get("root", dataset))
                key = self._batch_key(source_id, item, dataset, batch_id)
                if not self._db_status(key):
                    self._record_batch(key, source_id, item, dataset, batch_id, "quarantined",
                                       str(item.get("reason")), None, None)
                    quarantined.append({"dataset": dataset, "batch_id": batch_id, "reason": item.get("reason")})
            batches = result.get("batches") or []
            self._metrics["catalog_ready"] += len(batches)
            last_revision = result.get("revision", last_revision)
            last_sequence = result.get("sequence", last_sequence)
            for batch in batches:
                if isinstance(batch, Mapping):
                    ready.append((source_id, catalog, batch))
        self._metrics["catalog_pending"] = pending_total
        self._metrics["catalog_ready_now"] = len(ready)
        self._metrics["ready"] = len(ready)
        self._metrics["pending"] = pending_total
        self._metrics["revision"] = last_revision
        self._metrics["sequence"] = last_sequence
        self._current_revision = last_revision
        self._current_sequence = last_sequence

        def _ready_priority(item):
            _sid, _cat, desc = item
            ds = str(desc.get("dataset") or desc.get("dataset_id") or "").lower()
            split = self._normalize_split(desc.get("split"))
            configured_val = ds in self.validation_datasets and split == "val"
            return (
                0 if configured_val else 1,
                ds,
                str(desc.get("root") or ""),
                split,
                str(desc.get("batch_id") or desc.get("id") or ""),
            )

        ready.sort(key=_ready_priority)
        self._metrics["prefetch_priority_low_watermark"] = 0
        if self.token_buffer_cfg.get("enabled") and not self._replay_mode:
            _wb, wm_snap = self._token_watermark_decision(is_val=True)
            ready_tokens = int(wm_snap["ready_buffer_tokens"])
            low_t = int(wm_snap["low_watermark_tokens"])
            if ready_tokens < low_t:
                changed, _before = self._prioritize_low_watermark_ready(ready)
                if changed:
                    order_keys = [
                        self._batch_key(
                            sid, d,
                            str(d.get("dataset") or d.get("dataset_id") or "").lower(),
                            str(d.get("batch_id") or d.get("id") or ""),
                        )
                        for sid, _cat, d in ready
                    ]
                    sig = (str(self._current_sequence or ""), tuple(order_keys))
                    if sig != self._last_priority_ledger_sig:
                        self._emit_ledger({
                            "event": "prefetch_priority",
                            "version": 1,
                            "time": time.time(),
                            "reason": "token_low_watermark",
                            "sequence": self._current_sequence,
                            "ready_buffer_tokens": ready_tokens,
                            "low_watermark_tokens": low_t,
                            "high_watermark_tokens": int(wm_snap["high_watermark_tokens"]),
                            "order": order_keys,
                        })
                        self._last_priority_ledger_sig = sig
                    self._metrics["prefetch_priority_low_watermark"] = 1
        splits_seen: Dict[str, set] = {}
        for _sid, _cat, desc in ready:
            ds = str(desc.get("dataset") or desc.get("dataset_id") or "").lower()
            splits_seen.setdefault(ds, set()).add(
                self._normalize_split(desc.get("split"))
            )
        for ds in sorted(self.validation_datasets):
            if ds in splits_seen and "val" not in splits_seen[ds]:
                log.warning(
                    "configured validation dataset %s has no val split in this poll; "
                    "its train descriptor continues",
                    ds,
                )

        admitted: List[Dict[str, Any]] = []
        blocked = False
        buffer_paused_poll = False
        unprocessed_ready = 0
        incomplete_desc = 0
        for source_id, _catalog, desc in ready:
            dataset = str(desc.get("dataset") or desc.get("dataset_id") or "").lower()
            batch_id = str(desc.get("batch_id") or desc.get("id") or "")
            status_field = str(desc.get("status") or "").lower()
            incomplete = (
                desc.get("complete") is False
                or desc.get("sealed") is False
                or status_field in ("pending", "incomplete", "uploading", "partial")
            )
            if incomplete:
                incomplete_desc += 1
                continue
            key = self._batch_key(source_id, desc, dataset, batch_id)
            row_info = self._retry_row(key)
            if row_info and self._is_terminal_status(row_info[0]):
                continue
            if (
                row_info and row_info[0] == "retry_wait" and row_info[2] is not None
                and time.time() < float(row_info[2])
            ):
                # Deferred retry: not due yet this poll.
                continue
            if blocked and not (
                dataset in self.validation_datasets and self._normalize_split(desc.get("split")) == "val"
            ):
                unprocessed_ready += 1
                continue
            try:
                result = self._process_batch(source_id, desc)
            except QuarantineError as exc:
                log.warning("quarantined dataset %s/%s: %s", dataset, batch_id, exc)
                quarantined.append({"dataset": dataset, "batch_id": batch_id, "reason": str(exc)})
                self._record_batch(
                    key, source_id, desc, dataset, batch_id, "quarantined",
                    f"{type(exc).__name__}: {exc}", None, None,
                )
                continue
            except CachePressureError as exc:
                log.warning("cache pressure admitting %s/%s: %s", dataset, batch_id, exc)
                self._record_batch(
                    key, source_id, desc, dataset, batch_id, "retry_wait",
                    f"backpressure: {exc}", None, None, retry_kind="pressure",
                )
                blocked = True
                continue
            if result.get("status") == "split":
                sub_blocked = False
                for sub in result.get("sub_results") or []:
                    sub_status = sub.get("status")
                    if sub_status == "admitted":
                        admitted.append(sub)
                    elif sub_status == "quarantined":
                        quarantined.append(sub)
                    elif sub_status == "blocked":
                        sub_blocked = True
                    elif sub_status == "buffer_paused":
                        sub_blocked = True
                        buffer_paused_poll = True
                    elif sub_status == "retry_wait" and sub.get("backpressure"):
                        sub_blocked = True
                if sub_blocked:
                    blocked = True
                    unprocessed_ready += 1
                continue
            if result.get("status") == "buffer_paused":
                buffer_paused_poll = True
                blocked = True
                unprocessed_ready += 1
                continue
            if result.get("status") == "blocked":
                blocked = True
                unprocessed_ready += 1
                continue
            if result.get("status") == "admitted":
                admitted.append(result)
            elif result.get("status") == "quarantined":
                quarantined.append(result)
            elif result.get("status") == "retry_wait":
                if result.get("backpressure"):
                    blocked = True

        open_retries_row = self.cache.db.execute(
            "SELECT COUNT(*), MIN(next_retry_at) FROM growing_batches WHERE status = 'retry_wait'"
        ).fetchone()
        open_retries = int(open_retries_row[0] or 0) if open_retries_row else 0
        min_next_retry = open_retries_row[1] if open_retries_row else None
        pressure_retries = int(self.cache.db.execute(
            "SELECT COUNT(*) FROM growing_batches WHERE status = 'retry_wait' AND retry_kind = 'pressure'"
        ).fetchone()[0])

        pending_effective = pending_total + incomplete_desc + open_retries + poll_failed
        self._sealed_seen = bool(all_sealed and poll_failed == 0)
        if poll_failed:
            self._consecutive_poll_failures += 1
            state_name, finished = "retry_wait", False
            retry_after = min(
                self.retry_max_seconds,
                self.retry_initial_seconds * (2 ** min(self._consecutive_poll_failures - 1, 8)),
            )
        else:
            self._consecutive_poll_failures = 0
            if min_next_retry is not None:
                retry_after = max(0.01, float(min_next_retry) - time.time())
            else:
                retry_after = max(0.01, self.retry_initial_seconds)
            if blocked or unprocessed_ready or pressure_retries:
                state_name, finished = "backpressure", False
                if pressure_retries and not blocked:
                    retry_after = min(retry_after, max(0.01, float(self.backpressure_poll_seconds)))
            elif self._sealed_seen and pending_effective == 0:
                state_name, finished = "finished", True
            elif open_retries:
                state_name, finished = "retry_wait", False
            elif pending_effective:
                state_name, finished = "waiting", False
            else:
                state_name, finished = "idle", False

        self._state.pop("error", None)
        self._state["finished"] = bool(finished)
        last_error = poll_error_msg
        if last_error is None and open_retries:
            last_error = f"{open_retries} batch(es) awaiting retry"
        if last_error is None:
            self._state.pop("last_error", None)
        else:
            self._state["last_error"] = last_error
        self._token_watermark_decision(is_val=True)
        self._save_state()
        status = self._write_status(
            state_name, finished=finished, pending_count=pending_effective,
            last_error=last_error,
        )
        status.update(
            admitted=admitted, quarantined=quarantined, blocked=bool(blocked),
            buffer_paused=bool(buffer_paused_poll or self._buffer_paused),
            ready_buffer_tokens=int(self._metrics.get("ready_buffer_tokens", 0)),
            unprocessed_ready=unprocessed_ready,
            retry_after_seconds=max(0.01, float(retry_after)),
        )
        return status

    def _poll_replay(self, force: bool) -> Dict[str, Any]:
        self._force_once = bool(force)
        assert self._replay_lines is not None
        admitted: List[Dict[str, Any]] = []
        quarantined: List[Dict[str, Any]] = []
        blocked = False
        self._state["finished"] = False
        for plan in self._replay_lines:
            batch = plan.get("batch")
            if not isinstance(batch, Mapping):
                batch = {
                    key: plan.get(key)
                    for key in (
                        "dataset", "batch_id", "revision", "root", "meta_sha256",
                        "meta_hash", "split", "files", "sequence", "catalog_sequence",
                        "catalog_hash",
                    )
                    if plan.get(key) is not None
                }
                if "sequence" not in batch and plan.get("sequence") is not None:
                    batch["sequence"] = plan.get("sequence")
                if "catalog_sequence" not in batch and plan.get("sequence") is not None:
                    batch["catalog_sequence"] = plan.get("sequence")
            source_id = str(plan.get("source") or (self._sources[0][0] if self._sources else ""))
            dataset = str(
                batch.get("dataset") or batch.get("dataset_id") or plan.get("dataset") or ""
            ).lower()
            batch_id = str(batch.get("batch_id") or batch.get("id") or plan.get("batch_id") or "")
            key = self._batch_key(source_id, batch, dataset, batch_id)
            if source_id not in {sid for sid, _ in self._sources}:
                raise ProducerError(f"unknown replay source {source_id!r}")
            recorded_status = str(plan.get("status") or "admitted")
            row = self.cache.db.execute(
                "SELECT status,generation,next_retry_at,retry_kind FROM growing_batches WHERE batch_key=?",
                (key,),
            ).fetchone()
            if row and self._is_terminal_status(row[0]):
                if row[:2] != (recorded_status, plan.get("generation")):
                    raise ProducerError(f"replay diverged for {key}: {row[:2]}")
                continue
            if row and row[2] and time.time() < row[2]:
                blocked = row[3] == "pressure"
                break
            if recorded_status in ("quarantined", "skipped"):
                self._record_batch(
                    key, source_id, batch, dataset, batch_id, recorded_status,
                    plan.get("reason"), plan.get("split"), plan.get("generation"),
                )
                if recorded_status == "quarantined":
                    quarantined.append({
                        "dataset": dataset, "batch_id": batch_id,
                        "reason": plan.get("reason"),
                    })
                continue
            try:
                result = self._process_batch(
                    source_id,
                    batch,
                    forced_generation=plan.get("generation"),
                    forced_split=plan.get("split"),
                )
            except QuarantineError as exc:
                reason = f"{type(exc).__name__}: {exc}"
                self._record_batch(
                    key, source_id, batch, dataset, batch_id, "quarantined",
                    reason, plan.get("split"), plan.get("generation"),
                )
                result = {
                    "status": "quarantined", "reason": reason,
                    "dataset": dataset, "batch_id": batch_id,
                }
            if result["status"] in ("blocked", "retry_wait"):
                blocked = result["status"] == "blocked" or bool(result.get("backpressure"))
                break
            if result["status"] != "admitted":
                raise ProducerError(f"replay expected admitted batch {key}, got {result}")
            admitted.append(result)
        else:
            self._state["finished"] = True
        finished = self._state["finished"]
        remaining = not finished
        state_name = "finished" if finished else "backpressure" if blocked else "retry_wait"
        self._state["finished"] = bool(finished)
        self._save_state()
        status = self._write_status(state_name, finished=finished, pending_count=int(remaining))
        status.update(
            admitted=admitted, quarantined=quarantined, blocked=blocked,
            unprocessed_ready=int(remaining),
        )
        return status

    def poll_once(self, force: bool = False) -> Dict[str, Any]:
        """Run one bounded poll/admission iteration (never advances the view).

        Transient catalog/network/quota failures never raise ``ProducerError``
        and never write ``state=failed``: they surface as ``retry_wait`` (or
        ``backpressure``) with a non-fatal ``last_error`` diagnostic and clear
        any stale ``error`` key.
        """
        try:
            if self._ledger_dirty:
                self._export_ledger()
            if self._replay_mode:
                return self._poll_replay(force)
            return self._poll_normal(force)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self._state["finished"] = False
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                return self._write_status("backpressure", finished=False, pending_count=1, last_error=message)
            self._state["error"] = message
            self._write_status("failed", finished=False, error=message)
            raise

    # ------------------------------------------------------------------
    # daemon loop

    def _sleep_with_heartbeat(self, seconds: float) -> None:
        remaining = max(0.0, float(seconds))
        interval = max(0.05, min(self.heartbeat_interval_seconds, remaining))
        while remaining > 0:
            step = min(interval, remaining)
            time.sleep(step)
            remaining -= step
            with self._status_lock:
                last = dict(self._last_status or {})
            status_name = last.get("state", "idle")
            finished = bool(last.get("finished"))
            error = last.get("error") if status_name == "failed" else None
            self._write_status(
                str(status_name), finished=finished, error=error,
                pending_count=int(last.get("pending", 0)),
                last_error=last.get("last_error"),
            )

    def run(self) -> int:
        """Poll until the catalog is sealed and drained, or replay is exhausted."""
        start_generation = int(self._state.get("next_generation", 0))
        try:
            while True:
                status = self.poll_once()
                if status.get("finished"):
                    self._write_status("finished", finished=True, pending_count=0)
                    return max(0, int(self._state.get("next_generation", 0)) - start_generation)
                state_name = str(status.get("state") or "")
                if state_name == "retry_wait":
                    wait = float(status.get("retry_after_seconds") or self.retry_initial_seconds)
                elif state_name == "backpressure" or status.get("blocked"):
                    wait = self.backpressure_poll_seconds
                else:
                    wait = self.poll_interval_seconds
                self._sleep_with_heartbeat(max(0.01, float(wait)))
        except KeyboardInterrupt:
            self._write_status("idle", finished=False)
            return max(0, int(self._state.get("next_generation", 0)) - start_generation)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self._state["finished"] = False
            self._state["error"] = message
            try:
                self._save_state()
            except Exception:
                pass
            self._write_status("failed", finished=False, error=message)
            raise
