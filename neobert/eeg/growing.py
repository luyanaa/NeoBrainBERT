"""Growing-corpus producer for remotely published layer2_v2 batches.

Complements :class:`neobert.eeg.producer.Producer`: instead of acquiring raw
EEG locally it polls :class:`neobert.eeg.shard_catalog.ShardCatalog`, admits
complete batches into the existing rolling :class:`ShardCache`, rewrites
recording/window identities into the cache-global id space, and never calls
``advance_generation`` (the trainer owns publication).
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .cache import InfraError, VAL_METADATA_GENERATION, preprocess_fingerprint
from .ingest import _get
from .producer import Producer, ProducerError
from .shards import IdAllocator, _read_table, _write_table, _sha256_file

log = logging.getLogger("neobert.eeg.growing")

__all__ = ["GrowingProducer", "QuarantineError"]


class QuarantineError(ValueError):
    """A batch/dataset is incomplete or invalid; log it and continue others."""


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


class GrowingProducer(Producer):
    """Poll a shard catalog and incrementally admit complete batches."""

    def __init__(self, config: Mapping[str, Any], **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        try:
            self._init_growing()
        except Exception:
            self.close()
            raise

    # ------------------------------------------------------------------
    # setup / state

    def _init_growing(self) -> None:
        growing = dict(_get(self.stream_cfg, "growing", {}) or {})
        self.growing_cfg = growing
        self.campaign = str(growing.get("campaign", "growing"))
        self.validation_datasets = {
            str(ds).lower() for ds in (growing.get("validation_datasets") or [])
        }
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
            _get(self.stream_cfg, "heartbeat_interval_seconds", 15.0)
        )
        self.approvals = self._normalize_approvals(growing.get("approvals"))
        self._preprocess_fp = preprocess_fingerprint(asdict(self.preprocess))

        self.status_path = self.cache_dir / "producer_status.json"
        self.quarantine_path = self.cache_dir / "growing_quarantine.jsonl"
        self._catalogs: Dict[str, Any] = {}
        self._sources: List[Tuple[str, Mapping[str, Any]]] = [
            (self._source_id(spec, idx), spec) for idx, spec in enumerate(self._specs)
        ]
        self._allocator = None
        self._last_progress_at = time.time()
        self._started_at = time.monotonic()
        self._last_status: Dict[str, Any] = {}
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
                "batches_per_hour",
            )
        }
        self._state = self._load_state()
        self._normalize_state()
        self._load_metrics()
        self._resolve_replay_ledger(growing)
        self._write_status("starting", finished=False)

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
        self._replay_lines = plans
        log.info("replay mode: loaded %d plans from %s", len(plans), path)

    def _normalize_state(self) -> None:
        state = self._state
        val_registered = self.cache.db.execute(
            "SELECT 1 FROM metadata WHERE generation = ?", (VAL_METADATA_GENERATION,)
        ).fetchone() is not None
        if val_registered:
            state["val_done"] = True
        row = self.cache.db.execute(
            "SELECT MAX(generation) FROM metadata WHERE generation >= 0"
        ).fetchone()
        registered_next = int(row[0]) + 1 if row and row[0] is not None else 0
        state["next_generation"] = max(int(state.get("next_generation", 0)), registered_next)
        # Retire unregistered train debris left by a crashed batch (fail-closed:
        # never let a half-admitted generation look complete).
        for (gen,) in self.cache.db.execute(
            "SELECT DISTINCT generation FROM shards WHERE state='resident' "
            "AND split=0 AND generation >= 0"
        ).fetchall():
            if self.cache.db.execute(
                "SELECT 1 FROM metadata WHERE generation = ?", (int(gen),)
            ).fetchone() is None:
                try:
                    self.cache.retire_generation(int(gen))
                except Exception:
                    pass
        self._allocator = IdAllocator(
            db=self.cache.db,
            recording_id=int(state.get("next_recording_id", 0)),
            window_uid=int(state.get("next_window_uid", 0)),
        )
        state["next_recording_id"], state["next_window_uid"] = self._allocator.snapshot()

    def _load_metrics(self) -> None:
        saved = self._state.get("growing_metrics")
        if isinstance(saved, Mapping):
            for key in self._metrics:
                if key in saved and isinstance(saved[key], (int, float)):
                    self._metrics[key] = saved[key]
        self._last_progress_at = float(
            self._state.get("last_progress_at") or time.time()
        )

    def _save_state(self) -> None:
        state = self._state
        state.update(
            heartbeat_at=time.time(),
            last_progress_at=self._last_progress_at,
            growing_metrics=dict(self._metrics),
            growing_campaign=self.campaign,
        )
        self._state = state
        self._save_state_file(state)

    def _save_state_file(self, state: Mapping[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(state), indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------
    # status / metrics

    def _update_rates(self) -> None:
        elapsed_h = max((time.monotonic() - self._started_at) / 3600.0, 1.0 / 3600.0)
        self._metrics["new_windows_per_hour"] = round(self._metrics["new_windows"] / elapsed_h, 3)
        self._metrics["growth_windows_per_hour"] = round(
            self._metrics["growth_windows"] / elapsed_h, 3
        )
        self._metrics["batches_per_hour"] = round(
            self._metrics["admitted_batches"] / elapsed_h, 3
        )

    def _write_status(
        self,
        state_name: str,
        *,
        finished: bool = False,
        error: Optional[str] = None,
        pending_count: int = 0,
    ) -> Dict[str, Any]:
        now = time.time()
        self._update_rates()
        payload: Dict[str, Any] = {
            "state": state_name,
            "finished": bool(finished),
            "heartbeat_at": now,
            "last_progress_at": self._last_progress_at,
            "finished": bool(finished),
            "campaign": self.campaign,
            "mode": "replay" if self._replay_mode else "growing",
            "sealed": bool(self._sealed_seen),
            "pending": int(pending_count),
            "generation": int(self._state.get("next_generation", 0)),
            "consumer_generation": int(self.cache.current_generation),
            "validation_fixed": bool(self._state.get("val_done")),
            "metrics": dict(self._metrics),
        }
        payload.update(dict(self._metrics))
        if error:
            payload["error"] = error
        self._last_status = payload
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.status_path)
        return payload

    # ------------------------------------------------------------------
    # catalog / ledger helpers

    def _catalog_for(self, source_id: str) -> Any:
        catalog = self._catalogs.get(source_id)
        if catalog is None:
            from .shard_catalog import ShardCatalog

            spec = next(spec for sid, spec in self._sources if sid == source_id)
            catalog = ShardCatalog(dict(spec), self.cache_dir)
            self._catalogs[source_id] = catalog
        return catalog

    def _append_ledger(self, event: Mapping[str, Any]) -> None:
        if self._replay_mode:
            return
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(event), sort_keys=True) + "\n")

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

    def _db_status(self, key: str) -> Optional[str]:
        row = self.cache.db.execute(
            "SELECT status FROM growing_batches WHERE batch_key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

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
    ) -> None:
        plan = {
            "event": "batch_plan",
            "version": 1,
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
        }
        with self.cache.db:
            self.cache.db.execute(
                """INSERT OR REPLACE INTO growing_batches
                     (batch_key, source, dataset, batch_id, revision, meta_sha256,
                      split, generation, status, reason, updated_at, plan_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    key, source_id, dataset, batch_id,
                    str(desc.get("revision", "")),
                    str(desc.get("meta_sha256") or desc.get("meta_hash") or ""),
                    split, generation, status, reason, time.time(),
                    json.dumps(plan, sort_keys=True),
                ),
            )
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
                handle.write(json.dumps(line, sort_keys=True) + "\n")
            log.warning("quarantined batch %s/%s: %s", dataset, batch_id, reason)
        elif status == "skipped":
            self._metrics["skipped"] += 1
            log.info("skipped batch %s/%s: %s", dataset, batch_id, reason)
        elif status == "admitted":
            self._metrics["admitted_batches"] += 1
        self._append_ledger(plan)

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
        except Exception as exc:
            if strict:
                raise QuarantineError(
                    f"fetch failed for {relpath}: {type(exc).__name__}: {exc}"
                ) from exc
            log.debug("optional metadata fetch failed for %s: %s", relpath, exc)
            return None
        path = Path(returned) if returned is not None else dest
        if not path.is_file():
            path = dest
        if not path.is_file():
            if strict:
                raise QuarantineError(f"fetch produced no file for {relpath}")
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

    def _choose_relpath(
        self,
        raw: str,
        *,
        dataset: str,
        batch_token: str,
        used: set,
        existing: set,
    ) -> str:
        rel = _safe_rel(raw)
        if rel.startswith("corpus/"):
            cand = rel
        else:
            cand = f"corpus/{dataset}/{rel}"
        if cand in used or cand in existing:
            stripped = (
                rel[len(f"corpus/{dataset}/"):]
                if rel.startswith(f"corpus/{dataset}/")
                else rel
            )
            base = f"corpus/{dataset}/{batch_token}/{stripped}"
            cand = base
            suffix = 2
            while cand in used or cand in existing:
                parent, name = os.path.split(base)
                stem, ext = os.path.splitext(name)
                cand = f"{parent}/{stem}_{suffix}{ext}"
                suffix += 1
        used.add(cand)
        return cand

    def _rollback_admitted(self, relpaths: Sequence[str]) -> None:
        for rel in relpaths:
            row = self.cache.db.execute(
                "SELECT manifest_relpath FROM shards WHERE shard_relpath = ?", (rel,)
            ).fetchone()
            if row is None:
                continue
            (self.cache.store_dir / rel).unlink(missing_ok=True)
            (self.cache.store_dir / row[0]).unlink(missing_ok=True)
            self.cache.db.execute(
                "UPDATE shards SET state='retired' WHERE shard_relpath = ?", (rel,)
            )
        self.cache.db.commit()

    def _subjects_from_metadata(self, generation: int) -> set:
        row = self.cache.db.execute(
            "SELECT subjects_json FROM metadata WHERE generation = ?", (int(generation),)
        ).fetchone()
        return set(json.loads(row[0])) if row else set()

    def _val_dataset_admitted(self, dataset: str) -> bool:
        row = self.cache.db.execute(
            "SELECT 1 FROM growing_batches WHERE dataset = ? AND split = 'val' "
            "AND status = 'admitted' LIMIT 1",
            (str(dataset).lower(),),
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # batch admission

    def _process_batch(
        self,
        source_id: str,
        desc: Mapping[str, Any],
        *,
        forced_generation: Optional[int] = None,
        forced_split: Optional[str] = None,
        write_ledger: bool = True,
    ) -> Dict[str, Any]:
        dataset = str(desc.get("dataset") or desc.get("dataset_id") or "").lower()
        batch_id = str(desc.get("batch_id") or desc.get("id") or "")
        if not dataset or not batch_id:
            raise QuarantineError("batch descriptor missing dataset/batch_id")
        desc = dict(desc)
        desc_split = self._normalize_split(
            forced_split if forced_split is not None else desc.get("split")
        )
        if forced_split is not None and not desc.get("split") and desc_split:
            desc["split"] = desc_split
        key = self._batch_key(source_id, desc, dataset, batch_id)
        prior = self._db_status(key)
        if prior is not None:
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
                   generation: Optional[int] = None) -> Dict[str, Any]:
            self._record_batch(
                key, source_id, desc, dataset, batch_id, status, reason, split, generation
            )
            self._last_progress_at = time.time()
            return {
                "status": status, "reason": reason, "batch_key": key,
                "dataset": dataset, "batch_id": batch_id,
                "split": split, "generation": generation,
            }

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
            except Exception as exc:
                raise QuarantineError(
                    f"catalog metadata failed: {type(exc).__name__}: {exc}"
                ) from exc
            if not isinstance(payload, Mapping):
                raise QuarantineError("catalog metadata returned non-mapping")
            meta = payload.get("meta") or {}
            splits = payload.get("splits") or {}
            index_rows = list(payload.get("index") or [])
            recordings = list(payload.get("recordings") or [])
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
            if is_val and self._val_dataset_admitted(dataset):
                return decide(
                    "skipped", f"validation dataset {dataset} already admitted",
                    split="val",
                )

            if forced_generation is not None:
                generation = int(forced_generation)
            elif is_val:
                generation = VAL_METADATA_GENERATION
            else:
                generation = int(self._state.get("next_generation", 0))
                current = max(int(self.cache.current_generation), -1)
                if not self._force_once and generation - current > self.max_prefetch_ahead:
                    return {
                        "status": "blocked", "batch_key": key,
                        "generation": generation, "split": split_name,
                    }

            if is_val:
                selected = [
                    row for row in index_rows if int(row.get("split", 0)) == 1
                ]
                if not selected:
                    raise QuarantineError("val descriptor contains no val shards")
            else:
                selected = [
                    row for row in index_rows if int(row.get("split", 0)) == 0
                ]
                if not selected:
                    raise QuarantineError("batch contains no train shards")
            if not selected:
                raise QuarantineError("batch contains no shards")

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
            if is_val and self.validation_max_bytes and selected_bytes > self.validation_max_bytes:
                raise QuarantineError(
                    f"validation batch {selected_bytes} bytes exceeds validation_max_bytes "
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

            self._maybe_fetch_globals(catalog, desc, meta, desc, stage_dir)
            manifest_rows: Dict[str, List[Dict[str, Any]]] = {}
            windows_by_rec: Dict[int, Dict[int, int]] = {}
            manifests_dir = stage_dir / "remote"
            for row in selected:
                mrel = str(row.get("manifest_relpath") or "")
                if not mrel:
                    raise QuarantineError("shard index row missing manifest_relpath")
                fmt = "parquet" if mrel.endswith(".parquet") else "jsonl"
                raw_path = self._fetch_file(
                    catalog, desc, mrel, manifests_dir,
                    int(row.get("manifest_size", 0)),
                    str(row.get("manifest_sha256") or ""),
                )
                try:
                    rows = _read_table(raw_path, fmt)
                except Exception as exc:
                    raise QuarantineError(f"cannot read manifest {mrel}: {exc}") from exc
                if len(rows) != int(row.get("n_rows", len(rows))):
                    raise QuarantineError(
                        f"manifest {mrel} row count {len(rows)} != index n_rows "
                        f"{row.get('n_rows')}"
                    )
                manifest_rows[mrel] = rows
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

            batch_token = _safe_part(batch_id)
            used_paths: set = set()
            existing_paths = self._existing_relpaths()
            rewritten_dir = stage_dir / "rewritten"
            rewritten_dir.mkdir(parents=True, exist_ok=True)
            rows_to_admit: List[Tuple[Dict[str, Any], str, Path, Path]] = []
            for seq, irow in enumerate(selected):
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
                shard_rel = self._choose_relpath(
                    raw_shard, dataset=dataset, batch_token=batch_token,
                    used=used_paths, existing=existing_paths,
                )
                manifest_rel = self._choose_relpath(
                    mrel, dataset=dataset, batch_token=batch_token,
                    used=used_paths, existing=existing_paths,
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
                payload_dest = stage_dir / "payloads"
                payload_path = self._fetch_file(
                    catalog, desc, raw_shard, payload_dest,
                    int(irow.get("size_bytes", 0)),
                    str(irow.get("payload_sha256") or ""),
                )
                rows_to_admit.append((row, raw_shard, Path(payload_path), rewritten_path))

            admitted: List[str] = []
            try:
                for row, _raw_shard, payload_path, rewritten_path in rows_to_admit:
                    try:
                        self.cache.admit(row, payload_path, rewritten_path)
                    except InfraError:
                        raise
                    except Exception as exc:
                        raise QuarantineError(
                            f"cache admission failed for {row['shard_relpath']}: {exc}"
                        ) from exc
                    admitted.append(str(row["shard_relpath"]))
                    self._metrics["admitted_shards"] += 1
                    self._metrics["bytes_admitted"] += int(row.get("size_bytes", 0))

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
                    "split": split_name,
                }
                subjects = sorted(used_subjects)
                record_keys = [
                    f"growing:{key}:{rec['recording_id']}" for rec in new_recordings
                ]
                if is_val:
                    prior = self.cache.db.execute(
                        "SELECT recordings_json, subjects_json, shards_json "
                        "FROM metadata WHERE generation = ?",
                        (VAL_METADATA_GENERATION,),
                    ).fetchone()
                    if prior is not None:
                        prior_recs = json.loads(prior[0])
                        prior_subjects = set(json.loads(prior[1]))
                        merged_recs = list(prior_recs) + list(new_recordings)
                        merged_ids = [int(r["recording_id"]) for r in merged_recs]
                        if len(merged_ids) != len(set(merged_ids)):
                            raise QuarantineError(
                                "validation merge produced duplicate recording_id"
                            )
                        subjects = sorted(prior_subjects | used_subjects)
                        if prior[2] is None:
                            prior_shards = [
                                r[0] for r in self.cache.db.execute(
                                    "SELECT shard_relpath FROM shards "
                                    "WHERE state = 'resident' AND split = 1"
                                ).fetchall()
                            ]
                        else:
                            prior_shards = list(json.loads(prior[2]))
                        merged_shards = list(dict.fromkeys(prior_shards + admitted))
                        self.cache.register_metadata(
                            VAL_METADATA_GENERATION,
                            merged_recs,
                            subjects,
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
            except InfraError:
                self._rollback_admitted(admitted)
                raise
            except Exception as exc:
                self._rollback_admitted(admitted)
                if isinstance(exc, QuarantineError):
                    raise
                raise QuarantineError(f"batch registration failed: {exc}") from exc

            windows = sum(int(row.get("n_rows", 0)) for row in selected)
            self._metrics["admitted_windows"] += windows
            self._metrics["new_windows"] += windows
            if is_val:
                self._metrics["validation_windows"] += windows
                self._state["val_done"] = True
            else:
                self._metrics["growth_windows"] += windows
                self._metrics["train_windows"] += windows
                self._state["next_generation"] = max(
                    int(self._state.get("next_generation", 0)), int(generation) + 1
                )
            self._state["next_recording_id"], self._state["next_window_uid"] = (
                self._allocator.snapshot()
            )
            self._save_state()
            self._last_progress_at = time.time()
            split_name = "val" if is_val else "train"
            self._record_batch(
                key, source_id, desc, dataset, batch_id, "admitted", None,
                split_name, int(generation),
            )
            shutil.rmtree(stage_dir, ignore_errors=True)
            return {
                "status": "admitted", "batch_key": key, "dataset": dataset,
                "batch_id": batch_id, "split": split_name, "generation": int(generation),
                "windows": windows, "shards": len(admitted),
            }
        except QuarantineError as exc:
            shutil.rmtree(stage_dir, ignore_errors=True)
            return decide("quarantined", str(exc))
        except InfraError:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    # ------------------------------------------------------------------
    # polling

    def _poll_normal(self, force: bool) -> Dict[str, Any]:
        self._force_once = bool(force)
        self._metrics["catalog_polls"] += 1
        ready: List[Tuple[str, Any, Mapping[str, Any]]] = []
        pending_total = 0
        all_sealed = bool(self._sources)
        last_revision = None
        last_sequence = None
        for source_id, _spec in self._sources:
            catalog = self._catalog_for(source_id)
            try:
                result = catalog.poll()
            except Exception as exc:
                raise ProducerError(
                    f"catalog poll failed for {source_id}: {type(exc).__name__}: {exc}"
                ) from exc
            result = dict(result or {})
            all_sealed = all_sealed and bool(result.get("sealed"))
            pending = result.get("pending") or []
            pending_total += len(pending) if isinstance(pending, (list, tuple, set)) else int(bool(pending))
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
        quarantined: List[Dict[str, Any]] = []
        blocked = False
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
            if self._db_status(key) is not None:
                continue
            if blocked:
                unprocessed_ready += 1
                continue
            try:
                result = self._process_batch(source_id, desc)
            except InfraError:
                raise
            except Exception as exc:
                self._metrics["quarantined"] += 1
                log.warning("quarantined dataset %s/%s: %s", dataset, batch_id, exc)
                quarantined.append({"dataset": dataset, "batch_id": batch_id, "reason": str(exc)})
                try:
                    key = self._batch_key(source_id, desc, dataset, batch_id)
                    self._record_batch(
                        key, source_id, desc, dataset, batch_id, "quarantined",
                        f"{type(exc).__name__}: {exc}", None, None,
                    )
                except Exception:
                    pass
                continue
            if result.get("status") == "blocked":
                blocked = True
                unprocessed_ready += 1
                continue
            if result.get("status") == "admitted":
                admitted.append(result)
            elif result.get("status") == "quarantined":
                quarantined.append(result)
            elif result.get("status") in ("skipped",):
                pass

        pending_effective = pending_total + incomplete_desc
        self._sealed_seen = bool(all_sealed)
        if all_sealed and pending_effective == 0 and not blocked and unprocessed_ready == 0:
            state_name, finished = "finished", True
        elif blocked or unprocessed_ready:
            state_name, finished = "backpressure", False
        elif pending_effective:
            state_name, finished = "waiting", False
        else:
            state_name, finished = "idle", False
        self._state["finished"] = bool(finished)
        self._save_state()
        status = self._write_status(state_name, finished=finished, pending_count=pending_effective)
        status.update(
            admitted=admitted, quarantined=quarantined, blocked=blocked,
            unprocessed_ready=unprocessed_ready,
        )
        return status

    def _poll_replay(self, force: bool) -> Dict[str, Any]:
        self._force_once = bool(force)
        assert self._replay_lines is not None
        admitted: List[Dict[str, Any]] = []
        quarantined: List[Dict[str, Any]] = []
        blocked = False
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
            if self._db_status(key) is not None:
                continue
            if blocked:
                continue
            recorded_status = str(plan.get("status") or "admitted")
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
            if source_id not in {sid for sid, _ in self._sources}:
                source_id = self._sources[0][0]
            try:
                result = self._process_batch(
                    source_id,
                    batch,
                    forced_generation=plan.get("generation"),
                    forced_split=plan.get("split"),
                )
            except InfraError:
                raise
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                self._record_batch(
                    key, source_id, batch, dataset, batch_id, "quarantined",
                    reason, plan.get("split"), plan.get("generation"),
                )
                result = {
                    "status": "quarantined", "reason": reason,
                    "dataset": dataset, "batch_id": batch_id,
                }
            if result.get("status") == "blocked":
                blocked = True
                continue
            if result.get("status") == "admitted":
                admitted.append(result)
            elif result.get("status") == "quarantined":
                quarantined.append(result)

        remaining = False
        for plan in self._replay_lines:
            batch = plan.get("batch") if isinstance(plan.get("batch"), Mapping) else plan
            source_id = str(plan.get("source") or (self._sources[0][0] if self._sources else ""))
            dataset = str(
                batch.get("dataset") or batch.get("dataset_id") or plan.get("dataset") or ""
            ).lower()
            batch_id = str(batch.get("batch_id") or batch.get("id") or plan.get("batch_id") or "")
            key = self._batch_key(source_id, batch, dataset, batch_id)
            if self._db_status(key) is None:
                remaining = True
                break
        finished = (not remaining) and (not blocked)
        if finished:
            state_name = "finished"
        elif blocked:
            state_name = "backpressure"
        else:
            state_name = "idle"
        self._state["finished"] = bool(finished)
        self._save_state()
        status = self._write_status(state_name, finished=finished, pending_count=int(remaining))
        status.update(
            admitted=admitted, quarantined=quarantined, blocked=blocked,
            unprocessed_ready=int(remaining),
        )
        return status

    def poll_once(self, force: bool = False) -> Dict[str, Any]:
        """Run one bounded poll/admission iteration (never advances the view)."""
        try:
            if self._replay_mode:
                return self._poll_replay(force)
            return self._poll_normal(force)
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

    # ------------------------------------------------------------------
    # daemon loop

    def _sleep_with_heartbeat(self, seconds: float) -> None:
        remaining = max(0.0, float(seconds))
        interval = max(0.05, min(self.heartbeat_interval_seconds, remaining))
        while remaining > 0:
            step = min(interval, remaining)
            time.sleep(step)
            remaining -= step
            status_name = self._last_status.get("state", "idle")
            finished = bool(self._last_status.get("finished"))
            error = self._last_status.get("error")
            payload = self._write_status(
                status_name, finished=finished, error=error,
                pending_count=int(self._last_status.get("pending", 0)),
            )
            self._last_status = payload

    def run(self) -> int:
        """Poll until the catalog is sealed and drained, or replay is exhausted."""
        start_generation = int(self._state.get("next_generation", 0))
        try:
            while True:
                status = self.poll_once()
                if status.get("finished"):
                    return max(0, int(self._state.get("next_generation", 0)) - start_generation)
                wait = (
                    self.backpressure_poll_seconds
                    if status.get("blocked")
                    else self.poll_interval_seconds
                )
                self._sleep_with_heartbeat(wait)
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
