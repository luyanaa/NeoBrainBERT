"""Streaming corpus producer for rolling EEG pretraining (step 3).

Runs as a separate process alongside the trainer.  Responsibilities:

- **Acquisition → shards**: iterate configured sources (the same spec schema
  as :mod:`neobert.eeg.ingest`, plus ``kind: synthetic``), apply the exact
  same constraint gates, held-out filtering and stable subject-level val
  hashing, and write sealed shards generation by generation.
- **Incremental cache admission**: every shard is admitted to the
  :class:`~neobert.eeg.cache.ShardCache` the moment it seals (writer
  ``on_shard_sealed`` hook), so prefetch overlaps production instead of
  waiting for a whole generation.
- **Bounded validation corpus**: validation is produced first, once, in its
  own writer — subject-leakage-free by construction, and small enough that
  the cache's never-evicted validation set stays cheap.
- **Global id continuity**: recording ids and window uids are allocated from
  counters persisted in ``producer_state.json`` and threaded through
  ``recording_id_start``/``window_uid_start``, surviving producer restarts.
- **Backpressure**: ``max_prefetch_ahead`` caps how far production may run
  ahead of the trainer's consumption pointer; :class:`CachePressureError`
  during admission additionally waits for the consumer to free quota.

Generation discipline: generation numbers are monotonic and never reused.  If
the producer dies mid-generation, that generation is abandoned (its partial
shards are either absent or unregistered, so ``try_advance`` skips it
forever); the restarted producer resumes at ``abandoned + 1`` with id
counters intact.  A generation with zero windows (e.g. sources exhausted
early) is never finalized or registered — an empty generation must not enter
the stream.

The producer deliberately has **no control channel**: its entire output
contract is the cache database plus sealed immutable shards (sqlite3 in this
environment is serialized; each process/thread opens its own cache object).
The trainer
side consumes through :class:`neobert.eeg.streaming.StreamConsumer` and calls
``cache.try_advance()`` at cycle boundaries.

Step-5 stream keys:

- ``compression`` (``none``/``zstd``/``zlib``, default ``none``), plus
  ``compression_level`` and ``compression_delta``: block-compress shard
  payloads.  Measured on clinical scalp EEG (CHB-MIT): zstd-3 + delta only
  reaches ~1.35x at ~2.3x per-window decode cost — enable for transfer or
  disk pressure, not as free capacity.  ``compression_delta`` reorders int16
  samples losslessly (per-channel differences) before compression.
- ``subject_budget_hours`` (default unset = unlimited): per-subject
  acquisition budget enforced by **time-stratified** window selection —
  picks spread across the whole recording timeline with a per-subject seeded
  jitter instead of truncating to the first hours (which would drop late
  clinical events).  Usage accumulates across all of a subject's recordings,
  persists in the cache database (pending per writer, merged atomically with
  the generation's registration transaction — crash-consistent by design),
  and is orthogonal to the sampler's per-epoch ``max_windows_per_subject``
  cap.
  ``subject_budget_hours_by_dataset`` maps dataset ids to their own caps
  (e.g. clinical scalp 1-2 h, ICU 0.5-2 h, high-density 0.5-1 h); an absent
  dataset falls back to the default.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import json
import logging
import os
import shutil
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence
import zlib


import numpy as np
from .cache import CachePressureError, InfraError, ShardCache, VAL_METADATA_GENERATION
from .acquire import AcquisitionError, CorruptRecording, NetworkUnavailable, RecordingBundle, enumerate_recordings
from .acquisition_session import AcquisitionSession
from .ingest import (
    _as_list,
    _get,
    _iter_source,
    ingest_records,
    COMMITTABLE_STATUSES,
    STATUS_POLICY_EXCLUDED,
    STATUS_QC_REJECTED,
)
from .preprocess import PreprocessConfig
from .shards import IdAllocator, ShardWriter
from .stream_config import resolve_growing_config, stream_config_section

__all__ = ["Producer", "ProducerError", "main"]

log = logging.getLogger("neobert.eeg.producer")

STATE_VERSION = 2


def _close_unfinalized(writer: ShardWriter) -> None:
    """Close a writer whose generation is being abandoned without finalizing.

    ShardWriter.close() calls finalize(); abandoning must not, so close the
    shard handles directly.  Partial shards on disk are harmless (unregistered
    generations never enter the stream) and get cleaned with the staging dir.
    """
    if writer._finalized:
        return
    writer._close_handles()
    writer._finalized = True  # make close()/__exit__ a no-op



class ProducerError(InfraError):
    """Fatal producer error — the process exits nonzero.  Subclasses
    ``InfraError`` so ingest paths raise through ``continue_on_error``
    instead of swallowing backpressure-timeout failures as data quality
    (P0-2)."""


def _window_hours(n_windows: int, window_seconds: float) -> float:
    return n_windows * float(window_seconds) / 3600.0

def stratified_window_indices(
    n_passing: int, budget: int, seed: int
) -> "np.ndarray":
    """Pick ``budget`` time-stratified indices out of ``n_passing`` windows.

    The timeline is divided into ``budget`` equal strata and one window is
    drawn per stratum at a seeded-jitter position, so coverage spans the whole
    recording instead of its head — truncating to the first hours would
    systematically drop late clinical events.  Deterministic given
    ``(n_passing, budget, seed)``; collisions (tiny recordings) dedupe, so the
    result can be slightly smaller than ``budget`` — the leftover budget is
    carried by the caller into the subject's next recording.
    """
    if budget >= n_passing:
        return np.arange(n_passing, dtype=np.int64)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    picks = []
    for k in range(int(budget)):
        lo = k * n_passing // budget
        hi = (k + 1) * n_passing // budget
        if hi <= lo:
            hi = lo + 1
        pos = lo + int(rng.integers(0, hi - lo))
        picks.append(min(pos, n_passing - 1))
    return np.unique(np.asarray(picks, dtype=np.int64))



class Producer:
    """Rolling corpus producer.  One instance = one streaming campaign."""

    def __new__(cls, config, *args, **kwargs):
        if cls is Producer:
            stream = _get(config, "stream", config)
            if resolve_growing_config(stream) is not None:
                from .growing import GrowingProducer

                return super().__new__(GrowingProducer)
        return super().__new__(cls)

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        state_path: Optional[Path] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        stream = _get(config, "stream", config)
        self.config = config
        self.stream_cfg = stream
        self.cache_dir = Path(os.path.expandvars(str(_get(stream, "cache_dir")))).expanduser()
        cache_dir = self.cache_dir
        self.staging_dir = Path(
            os.path.expandvars(str(_get(stream, "staging_dir", cache_dir / "staging")))
        ).expanduser()
        self.state_path = Path(state_path) if state_path else cache_dir / "producer_state.json"
        self.cache = ShardCache(
            cache_dir,
            quota_bytes=int(_get(stream, "quota_bytes")),
            # 'auto' hardlinks when staging and cache share a filesystem and
            # falls back to copying otherwise; the producer deletes its
            # staging copy after every successful admission either way, so
            # payloads exist exactly once on disk.
            install_mode=str(_get(stream, "install_mode", "auto")),
            disk_reserve_bytes=int(_get(stream, "disk_reserve_bytes", 256 * 1024 * 1024)),
            physical_high_watermark=_get(stream, "physical_high_watermark"),
            physical_low_watermark=_get(stream, "physical_low_watermark"),
            append_only=bool(_get(stream, "append_only", False)),
        )

        # Exactly one producer per cache.  flock is kernel-held: it dies with
        # the process, unlike a lockfile that goes stale on kill -9.  A second
        # producer on the same cache would corrupt generation/id monotonicity.
        self._lock_file = open(self.cache_dir / "producer.lock", "w")
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.cache.close()
            self._lock_file.close()
            raise ProducerError(
                f"another producer already owns {self.cache_dir / 'producer.lock'}: "
                "concurrent producers on one cache are forbidden"
            ) from error
        preprocess_raw = _get(stream, "preprocess", {})
        self.preprocess = PreprocessConfig(
            **{
                k: v
                for k, v in dict(preprocess_raw).items()
                if k in PreprocessConfig.__dataclass_fields__
            }
        ) if preprocess_raw else PreprocessConfig()
        self.generation_target_hours = float(_get(stream, "generation_target_hours", 100.0))
        self.val_target_hours = float(_get(stream, "val_target_hours", 5.0))
        if self.generation_target_hours <= 0 or self.val_target_hours <= 0:
            raise ValueError("generation/val target hours must be positive")
        self.max_prefetch_ahead = int(_get(stream, "max_prefetch_ahead", 1))
        self.val_fraction = float(_get(stream, "val_fraction", 0.0) or 0.0)
        # Per-subject acquisition budget in windows (stream.subject_budget_hours,
        # 0/None = unlimited).  Stratified time sampling spreads the budget
        # across each recording's full timeline; usage accumulates across all
        # of the subject's recordings and is persisted with the id counters.
        hours = _get(stream, "subject_budget_hours")
        self.subject_budget_hours = None if hours in (None, 0, 0.0) else float(hours)
        ws = float(self.preprocess.window_seconds)
        self.subject_budget_windows = (
            None
            if self.subject_budget_hours is None
            else max(1, int(self.subject_budget_hours * 3600.0 / ws))
        )
        # Optional per-dataset overrides (stream.subject_budget_hours_by_dataset,
        # {dataset_id: hours}) so clinical scalp EEG, ICU monitoring and
        # high-density research caps can differ within one campaign; an
        # absent dataset falls back to the default, and a null default means
        # unbudgeted.
        by_dataset = dict(_get(stream, "subject_budget_hours_by_dataset", {}) or {})
        self.subject_budget_windows_by_dataset = {
            str(ds).lower(): max(1, int(float(h) * 3600.0 / ws))
            for ds, h in by_dataset.items()
        }
        self.constraints = dict(_get(stream, "constraints", {}) or {})
        # Governance: one policy object defines heldout/val routing for every
        # record *before* bytes are written, and the writer receives the same
        # expanded sets as a fail-closed second layer (P0-4).
        from .governance import CorpusGovernancePolicy

        heldout_ids = set(str(v) for v in _as_list(_get(stream, "heldout_subject_ids")))
        # Same contract as offline ingest (P0-4): the patient exclusion file
        # must load identically in the streaming producer — TUEG/TUH patient
        # manifests only protect the corpus if BOTH writer paths read them.
        subject_file = _get(stream, "heldout_subject_ids_file")
        if subject_file:
            subject_path = Path(os.path.expandvars(str(subject_file))).expanduser()
            if not subject_path.is_file():
                raise FileNotFoundError(f"heldout_subject_ids_file not found: {subject_path}")
            for line in subject_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    heldout_ids.add(line)
        from .governance import patient_exclusions
        heldout_ids.update(patient_exclusions(config, stream, _get(config, "sources", [])))
        self.policy = CorpusGovernancePolicy(
            heldout_datasets=_get(stream, "heldout_datasets"),
            heldout_subject_ids=heldout_ids,
            skip_heldout=bool(_get(stream, "skip_heldout", True)),
            val_fraction=self.val_fraction,
            subject_alias_groups=_get(stream, "subject_alias_groups"),
        )
        # Same patient-leakage contract as offline ingest (P0-4): TUAB/TUEV
        # are patient-level corpora — streaming them with skip_heldout
        # disabled and no held-out patient list leaks evaluation patients
        # into training.  One policy, one guard, both writer paths.
        skip_heldout_cfg = bool(_get(stream, "skip_heldout", True))
        tuh_names = {
            str(_get(spec, "dataset_id", _get(spec, "name", ""))).lower()
            for spec in _as_list(_get(config, "sources", []))
            if bool(_get(spec, "enabled", True))
        }
        tuh_names = {name for name in tuh_names if name.startswith(("tuab", "tuev"))}
        if tuh_names and not skip_heldout_cfg and not heldout_ids:
            raise ValueError(
                "TUH sources "
                f"{sorted(tuh_names)} are enabled while skip_heldout is false, "
                "but no heldout_subject_ids/heldout_subject_ids_file is configured: "
                "patient-level leakage is guaranteed. Configure the held-out "
                "patient list or keep skip_heldout: true."
            )
        # Publish the campaign governance identity into the cache: every view
        # the consumer builds then embeds the exact exclusion lists and the
        # policy fingerprint in splits.json (P0-4), and a producer restarted
        # against a cache built under different governance dies at startup
        # instead of silently mixing regimes.
        self.cache.set_governance(
            {
                "heldout_datasets": sorted(self.policy.datasets),
                "heldout_subject_ids": sorted(self.policy.subjects),
                "governance_fingerprint": self.policy.fingerprint(),
            }
        )
        # Byte-based generation cap (stream.generation_max_bytes): measured at
        # shard admission, so it is immune to channel-count estimation error.
        # Finalizing a generation is triggered by whichever of hours/bytes
        # hits first; the cap is approximate because the unsealed tail shard
        # is not yet counted.
        gen_max = _get(stream, "generation_max_bytes")
        self.generation_max_bytes = None if gen_max in (None, 0) else int(gen_max)
        self._admitted_bytes: Dict[int, int] = {}
        self.continue_on_error = bool(_get(stream, "continue_on_error", True))
        self.backpressure_poll_seconds = float(_get(stream, "backpressure_poll_seconds", 10.0))
        self.backpressure_timeout_seconds = float(
            _get(stream, "backpressure_timeout_seconds", 3600.0)
        )
        self.max_shard_bytes = int(_get(stream, "max_shard_bytes", 2 * 1024**3))
        self.shard_target_hours = _get(stream, "shard_target_hours")
        self.manifest_format = _get(stream, "manifest_format")
        # Block compression of shard payloads (step 5).  "none" keeps the raw
        # int16 memmap format; zstd/zlib produce self-describing block shards
        # that the dataset inflates per block.  Ratios are data-dependent —
        # measure with scripts/benchmark_shard_compression.py before enabling.
        self.compression = str(_get(stream, "compression", "none") or "none")
        self.compression_level = int(_get(stream, "compression_level", 3))
        self.compression_delta = bool(_get(stream, "compression_delta", True))
        self.compression_shuffle = bool(_get(stream, "compression_shuffle", False))
        self.sleep_fn = sleep_fn
        self.clock = clock

        # Multi-source acquisition is round-robin per source so no single
        # large corpus dominates a generation; sources that exhaust are
        # dropped, and the stream ends when every source has.
        self._specs: List[Any] = [
            spec for spec in (_get(config, "sources") or []) if bool(_get(spec, "enabled", True))
        ]
        if not self._specs:
            raise ValueError("config must contain a non-empty 'sources' list")
        self.acquisition = AcquisitionSession(self)

    # ------------------------------------------------------------------
    # state persistence

    def _load_state(self) -> Dict[str, Any]:
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(state.get("version", 0)) != STATE_VERSION:
                raise ProducerError(
                    f"producer state version mismatch: {state.get('version')} != {STATE_VERSION}"
                )
            return state
        return {
            "version": STATE_VERSION,
            "next_generation": 0,
            "next_recording_id": 0,
            "next_window_uid": 0,
            "val_done": False,
        }

    def _save_state(self, state: Mapping[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(state), indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------
    # record plumbing

    def _round_robin_records(self) -> Iterator[tuple[Any, Any]]:
        """Yield ``(spec, record)`` interleaving sources fairly."""
        def records(spec):
            if (_get(spec, "acquire") or {}).get("mode") == "streaming":
                name = id(spec)
                if name not in self._indexes:
                    self.acquisition.mark("indexing")
                    self._indexes[name] = list(enumerate_recordings(spec, reserve=self.acquisition.reserve))
                    self.acquisition.pin_index(spec, self._indexes[name])
                return iter(self._indexes[name])
            return iter(_iter_source(spec))
        iterators = [(spec, records(spec)) for spec in self._specs]
        active = list(iterators)
        while active:
            for entry in list(active):
                spec, it = entry
                try:
                    yield spec, next(it)
                except StopIteration:
                    active.remove(entry)
                # A failed source iterator cannot resume: it is not EOF.

    def _ready_records(self, defer_train, state, seal):
        """Single-flight raw prefetch: never fetch a bundle policy will drop.

        Two invariants:
        - skipped entries never overwrite the in-flight slot;
        - raw staging is admitted only after ``seal()`` had a chance to
          finalize the current generation, because finalization is what
          commits recordings and therefore releases their raw files.
        """
        def emit(slot, next_uid=""):
            yield slot
            if slot[2] is not None and self.acquisition.at_high_watermark(next_uid):
                seal()

        pending = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="raw-fetch") as pool:
            for spec, record in self._round_robin_records():
                future = None
                if defer_train and state["val_done"]:
                    break
                if isinstance(record, RecordingBundle):
                    val = self.policy.is_val(record)
                    subject = self.policy.canonical_subject(record)
                    cap = self.subject_budget_windows_by_dataset.get(
                        record.dataset_id, self.subject_budget_windows
                    )
                    if pending and self.policy.canonical_subject(pending[1]) == subject:
                        yield from emit(pending)
                        pending = None
                    if (
                        self.policy.is_heldout(record)
                        or (defer_train and not val)
                        or (val and state["val_done"])
                        or self.acquisition.done(record.source_key)
                        or (cap and self._subject_usage.get(subject, 0) >= cap
                            and not self.acquisition.staged(record.source_key))
                    ):
                        continue
                    if self.acquisition.raw_limit:
                        record = record.with_sizes()
                        if pending and self.acquisition.would_block(record, pending[1]):
                            # Drain the in-flight slot before sealing. Its raw
                            # reservation may not even be in SQLite yet.
                            yield from emit(pending)
                            pending = None
                        if self.acquisition.would_block(record):
                            seal()
                            if val and state["val_done"]:
                                continue
                    future = pool.submit(self.acquisition.prefetch, record)
                if pending:
                    yield from emit(pending, record.source_key if future else "")
                pending = (spec, record, future)
                if defer_train or future is None or not state["val_done"]:
                    yield from emit(pending)
                    pending = None
            if pending:
                yield from emit(pending)

    def _decode(self, spec, bundle, future):
        """Prefetched bundle -> lazy SourceRecord iterator.

        Chunked sources (`chunk_seconds`) yield one record per temporal slice
        and must not be materialized: each chunk is read from the raw file and
        ingested before the next is built, so peak memory stays one chunk.
        """
        try:
            primary = future.result()
        except ValueError as exc:
            raise AcquisitionError(f"invalid transport metadata: {exc}") from exc
        self.acquisition.mark("decoding", current_recording_uid=bundle.source_key)
        local = dict(spec, paths=[primary], dataset_id=bundle.dataset_id,
                     subject_id=bundle.subject_id, recursive=False)
        local.pop("acquire")
        local.pop("subject_regex", None)
        return iter(_iter_source(local))

    def _ingest_one(self, record: Any, spec: Any, writer: ShardWriter, forced_split: Optional[str]) -> Dict[str, Any]:
        """Run one record through the standard gates into ``writer``.

        Returns the structured outcome ``{status, reason, windows}`` (P0-2):
        only COMMITTABLE_STATUSES ever land in committed_recordings.
        Infrastructure failures raise straight through — ingest never
        swallows them as data quality, so a mid-record ENOSPC or a
        cache-pressure escalation kills the producer and the unfinished
        generation rolls back on restart instead of committing half a record.
        Reuses :func:`ingest_records` so the shard path is byte-identical to
        the offline ingest.
        """

        eff_spec: Any = spec
        if forced_split is not None:
            eff_spec = dict(spec) if isinstance(spec, Mapping) else {"name": str(spec)}
            eff_spec = dict(eff_spec)
            eff_spec.update(split=forced_split, split_by_subject=False)
        report = ingest_records(
            [record],
            writer,
            source_name=str(_get(spec, "name", "source")),
            spec=eff_spec,
            corpus={"continue_on_error": self.continue_on_error, "split_by_subject": True},
            constraints=self.constraints,
            report=None,
            policy=self.policy,
        )
        outcomes = report.get("outcomes", {})
        if outcomes:
            return next(iter(outcomes.values()))
        # Heldout records routed away before the shard gate produce no
        # outcome entry; treat them as policy-excluded (committable — the
        # routing is deterministic).
        return {"status": STATUS_POLICY_EXCLUDED, "reason": "policy", "windows": 0}

    # ------------------------------------------------------------------
    # cache admission

    def _make_admission_callback(self, staging_subdir: str):
        def admit(row: Dict[str, Any]) -> None:
            payload_src = self.staging_dir / staging_subdir / row["shard_relpath"]
            manifest_src = self.staging_dir / staging_subdir / row["manifest_relpath"]

            # Backpressure gate (P0-3): train shards of a generation further
            # than max_prefetch_ahead beyond the consumer wait here, at the
            # point where disk cost actually materializes.  Ingestion itself
            # never blocks, so no record is ever dropped; at most one unsealed
            # shard per (split, bucket) accumulates in staging.  Deadlock-free
            # because the gate for generation k+1 opens exactly when the
            # consumer publishes generation k, which requires only k's own
            # shards.  Validation shards (split 1) must flow freely or the
            # consumer's very first advance starves.
            row_generation = int(row["generation"])
            is_train = int(row.get("split", 0)) == 0  # SPLIT_TO_ID["train"] == 0
            while is_train and row_generation - max(self.cache.current_generation, -1) > self.max_prefetch_ahead:
                self.acquisition.mark("backpressure", pending_generation=row_generation)
                if not hasattr(admit, "_gate_logged"):
                    log.info(
                        "backpressure: generation %d shard waits at consumer generation %d",
                        row_generation, self.cache.current_generation,
                    )
                    admit._gate_logged = True  # type: ignore[attr-defined]
                self.sleep_fn(self.backpressure_poll_seconds)
            pressure_started = self.clock()
            while True:
                try:
                    self.cache.admit(row, payload_src, manifest_src)
                    break
                except CachePressureError as pressure_error:
                    self.acquisition.mark("cache_pressure", pending_generation=row_generation)
                    # Pressure here means eviction could not free enough:
                    # debris is gone and rolling eviction only spares the
                    # irreducible working set (validation + active generation
                    # + the in-admission generation).  Space can still free
                    # as the consumer advances — pinned inodes release at
                    # view rotation — so keep waiting, but not forever: a
                    # quota that cannot hold the working set never resolves,
                    # and a silent hang reads as a healthy producer.
                    if self.clock() - pressure_started > self.backpressure_timeout_seconds:
                        raise ProducerError(
                            f"cache pressure unresolved after "
                            f"{self.backpressure_timeout_seconds:.0f}s admitting "
                            f"{row['shard_relpath']}: the working set (validation + "
                            "active generation + prefetch-ahead generations) does not "
                            "fit quota_bytes — shrink generation_target_hours / "
                            "generation_max_bytes, lower max_prefetch_ahead, or "
                            "increase quota_bytes"
                        ) from pressure_error
                    self.sleep_fn(self.backpressure_poll_seconds)
            # The cache now owns the bytes (hardlinked or copied); the staging
            # copy is by definition redundant.  Deleting it here is what makes
            # staging disk usage bounded (P0-1).
            payload_src.unlink(missing_ok=True)
            manifest_src.unlink(missing_ok=True)
            # Byte accounting keyed by (generation, split): validation shards
            # carry writer-generation 0 like the first train generation, so a
            # bare generation key would conflate them.
            byte_key = (row_generation, int(row.get("split", 0)))
            self._admitted_bytes[byte_key] = (
                self._admitted_bytes.get(byte_key, 0) + int(row.get("size_bytes", 0))
            )

        return admit

    def _cleanup_abandoned_generations(self, state: Dict[str, Any]) -> None:
        """Retire cache shards of generations that never completed.

        A generation with resident train shards but no registered metadata is
        abandoned (the producer died before finalize).  Because recording keys
        are committed atomically *with* the metadata, an unregistered
        generation consumed nothing durably: re-ingesting it under the same
        number is exactly-once correct, so the debris is retired and the
        number reused.  A *registered* generation must never be re-produced —
        its keys are committed — so the counter fast-forwards past it.
        """
        from .shards import SPLIT_TO_ID

        # Validation crash window: registered val metadata with val_done
        # still false would otherwise reopen the val writer and re-register
        # generation -1, corrupting its metadata.  Registered means complete —
        # trust it.
        if not state["val_done"]:
            val_registered = self.cache.db.execute(
                "SELECT 1 FROM metadata WHERE generation = ?",
                (VAL_METADATA_GENERATION,),
            ).fetchone() is not None
            if val_registered:
                state["val_done"] = True
                self._save_state(state)
                log.info("validation already registered; marking val_done")
            else:
                # Validation crashed uncommitted: its pending budget usage
                # belongs to shards that were never registered, so it must
                # roll back — the val writer reopens and re-ingests, and
                # without the rollback those subjects' budgets are charged
                # twice (P0-1).  Abandoned train generations roll back inside
                # retire_generation below.
                rolled = self.cache.rollback_pending_usage("val")
                if rolled:
                    log.info("rolled back %d uncommitted validation usage windows", rolled)

        rows = self.cache.db.execute(
            """SELECT DISTINCT generation FROM shards
                 WHERE state = 'resident' AND split = ? AND generation >= 0""",
            (SPLIT_TO_ID["train"],),
        ).fetchall()
        for (gen,) in rows:
            gen = int(gen)
            registered = self.cache.db.execute(
                "SELECT 1 FROM metadata WHERE generation = ?", (gen,)
            ).fetchone() is not None
            if registered:
                # Crash between metadata registration and the state persist:
                # the generation is complete and its recording keys are
                # committed, so it must never be re-produced.  Skip ahead.
                if gen >= int(state["next_generation"]):
                    state["next_generation"] = gen + 1
                    self._save_state(state)
                    log.info("fast-forwarding past registered generation %d", gen)
                continue
            dropped = self.cache.retire_generation(gen)
            if dropped:
                log.warning(
                    "abandoned generation %d: retired %d partial shards; "
                    "nothing was committed, generation number reusable",
                    gen, len(dropped),
                )

        # Pending usage of generations that died before their first shard
        # admission never reaches retire_generation's rollback — but at
        # startup EVERY live writer is dead by definition, so all `train:N`
        # pending rows are either (a) rolled back above with their shards, or
        # (b) orphans of a pre-admission crash.  Committed generations merged
        # their usage in the metadata transaction and deleted the pending
        # rows there, so nothing legitimate can remain: sweep whatever is
        # left (P0-1).
        orphan_tags = [
            row[0] for row in self.cache.db.execute(
                "SELECT DISTINCT writer_tag FROM pending_subject_usage WHERE writer_tag LIKE 'train:%'"
            ).fetchall()
        ]
        for tag in orphan_tags:
            rolled = self.cache.rollback_pending_usage(tag)
            if rolled:
                log.info("rolled back %d orphan budget windows of dead writer %r", rolled, tag)

    # ------------------------------------------------------------------
    # streaming loop

    def _open_writer(self, generation: int, staging_name: str, state: Dict[str, Any], admit: bool = True) -> ShardWriter:
        if getattr(self, "_allocator", None) is None:
            self._allocator = IdAllocator(
                db=self.cache.db,
                recording_id=state["next_recording_id"],
                window_uid=state["next_window_uid"],
            )
        callback = None
        if admit:
            def callback(row: Dict[str, Any]) -> None:  # type: ignore[assignment]
                self._make_admission_callback(staging_name)(row)

        writer = ShardWriter(
            self.staging_dir / staging_name,
            config=self.preprocess,
            max_shard_bytes=self.max_shard_bytes,
            shard_target_hours=self.shard_target_hours,
            manifest_format=self.manifest_format,
            generation=generation,
            recording_id_start=state["next_recording_id"],
            window_uid_start=state["next_window_uid"],
            on_shard_sealed=callback,
            id_allocator=self._allocator,
            compression=self.compression,
            compression_level=self.compression_level,
            delta_encode=self.compression_delta,
            shuffle_encode=self.compression_shuffle,
            # P0-4: the writer enforces the *same expanded* heldout sets the
            # producer routes with — a heldout record reaching the train
            # split raises instead of leaking, regardless of which path it
            # arrived through.
            **self.policy.writer_kwargs(),
        )
        if (
            self.subject_budget_windows is not None
            or self.subject_budget_windows_by_dataset
        ):
            writer._window_selector = self._make_window_selector(
                state,
                "val" if staging_name == "val" else f"train:{generation}",
            )
        return writer

    def _make_window_selector(self, state: Dict[str, Any], writer_tag: str):
        """Build the stratified-budget hook shared by this campaign's writers.

        P0-1: usage charges land in the cache's ``pending_subject_usage``
        table *per record* and merge into committed usage atomically with the
        generation's metadata transaction.  A crashed generation rolls its
        pending usage back, so re-ingested records are charged exactly once —
        the JSON-persisted counters this replaces could charge budget for
        work the restart then rediscovered as uncommitted, silently starving
        subjects.  ``self._subject_usage`` is the in-memory enforcement view
        (committed + pending), seeded once at run start.
        """
        used: Dict[str, int] = self._subject_usage
        charge = self.cache.charge_subject_usage
        default_budget = self.subject_budget_windows
        per_dataset = self.subject_budget_windows_by_dataset

        def select(passing, canon_subj, dataset_id):
            n = int(passing.size)
            if n == 0:
                return passing
            budget = per_dataset.get(str(dataset_id).lower(), default_budget)
            if budget is None:
                return None  # this dataset is unbudgeted
            remaining = budget - int(used.get(canon_subj, 0))
            if remaining <= 0:
                return np.empty(0, dtype=np.int64)
            if n <= remaining:
                used[canon_subj] = int(used.get(canon_subj, 0)) + n
                charge(writer_tag, canon_subj, n)
                return None  # write everything
            seed = zlib.crc32(canon_subj.encode("utf-8")) ^ (n << 8)
            local = stratified_window_indices(n, remaining, seed)
            chosen = passing[local]
            used[canon_subj] = int(used.get(canon_subj, 0)) + int(chosen.size)
            charge(writer_tag, canon_subj, int(chosen.size))
            return chosen

        return select

    def _finalize_and_register(
        self,
        writer: ShardWriter,
        generation: int,
        split: str,
        record_keys: Optional[Sequence[str]] = None,
        record_statuses: Optional[Dict[str, str]] = None,
        record_reasons: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        meta = writer.finalize()
        # The recording keys commit atomically with the generation metadata
        # (same SQLite transaction): a crash either preserves both or neither,
        # so committed work is never duplicated and uncommitted work is never
        # lost — exactly-once at recording granularity (P0-2).
        growing = _get(self.stream_cfg, "growing") or {}
        catalog = {
            key: growing[key]
            for key in ("catalog_hash", "catalog_sequence", "sequence", "campaign")
            if isinstance(growing, Mapping) and key in growing
        }
        self.cache.register_metadata(
            generation,
            recordings_rows=writer.recordings_rows,
            subjects=sorted(writer.val_subjects if split == "val" else writer.train_subjects),
            config={
                **asdict(self.preprocess),
                "target_sfreq": meta["target_sfreq"],
                "window_seconds": meta["window_seconds"],
                "window_samples": meta["window_samples"],
                "max_abs_uv": meta["max_abs_uv"],
                **catalog,
            },
            shard_relpaths=[r["shard_relpath"] for r in writer.shard_index_rows],
            record_keys=list(record_keys) if record_keys else None,
            record_statuses=record_statuses,
            record_reasons=record_reasons,
            usage_writer_tag="val" if split == "val" else f"train:{generation}",
        )
        self.acquisition.release_committed()
        # Every payload of this writer is either admitted (cache-owned, the
        # staging copy already unlinked at admission) or dropped.  Remove the
        # staging subdir so disk accounting stays exact.
        shutil.rmtree(writer.root_dir, ignore_errors=True)

    def run(self) -> int:
        state = self._load_state()
        if state.get("imported_snapshot"):
            raise ProducerError("imported finite snapshot cannot be extended by a live producer")
        state.update(finished=False, heartbeat_at=time.time())
        state.pop("error", None)
        self._save_state(state)
        self._indexes = {}
        with self.acquisition.running():
            try:
                return self._run()
            except Exception as error:
                state = self._load_state()
                state.update(finished=False, error=f"{type(error).__name__}: {error}", heartbeat_at=time.time())
                self._save_state(state)
                raise

    def _run(self) -> int:
        """Run the streaming campaign.  Returns the number of generations produced.

        Single-pass architecture: the validation writer and the current
        generation's train writer run concurrently, fed by one round-robin
        stream; each record is hash-routed to exactly one of them — no
        training data is lost during validation production, and val subjects
        never enter the training stream.
        """
        state = self._load_state()
        self._cleanup_abandoned_generations(state)
        if self.val_fraction <= 0.0:
            raise ProducerError(
                "stream.val_fraction must be in (0, 1): validation is a "
                "bounded hash-selected subject set"
            )
        if self.max_prefetch_ahead < 1:
            # Starting generation k requires current >= k - ahead while the
            # consumer reaching generation k requires k complete.  ahead = 0
            # therefore deadlocks by construction; the minimum viable prefetch
            # pipeline depth is 1 (produce k+1 while the consumer eats k).
            raise ProducerError(
                "stream.max_prefetch_ahead must be >= 1: with 0 the producer "
                "can never start a generation the consumer has not finished"
            )

        # Explicit byte-cap configurations can be checked exactly at startup:
        # the pipeline needs val + generation_max_bytes x (1 + prefetch_ahead)
        # resident concurrently, worst case.  Hours-based generations are
        # checked against measurement after the first generation instead —
        # channel counts per bucket are not known before data is seen.
        if self.generation_max_bytes is not None:
            # Worst-case resident generations: the in-consumption generation,
            # the grace generation the consumer may still hold, prefetch-ahead
            # generations, plus one staging shard (≤ max_shard_bytes, capped
            # by the generation itself — same model as the measured audit).
            # Validation sits on top of all of them.
            staging = min(self.max_shard_bytes, self.generation_max_bytes)
            need = self.generation_max_bytes * (2 + self.max_prefetch_ahead) + staging
            if need > self.cache.quota_bytes:
                raise ProducerError(
                    f"capacity misconfiguration: generation_max_bytes "
                    f"{self.generation_max_bytes / 1024**3:.1f} GiB x "
                    f"(active + grace + prefetch {self.max_prefetch_ahead}) + "
                    f"staging + validation exceeds quota_bytes "
                    f"{self.cache.quota_bytes / 1024**3:.1f} GiB — "
                    "the circular wait this creates is unrecoverable; shrink the "
                    "generation or increase the quota"
                )

        ws = float(self.preprocess.window_seconds)
        val_target_windows = max(1, int(self.val_target_hours * 3600.0 / ws))
        gen_target_windows = max(1, int(self.generation_target_hours * 3600.0 / ws))

        # One shared id space across val/train writers of this process;
        # seeded from persisted counters so restarts stay globally unique.
        self._allocator = IdAllocator(
            db=self.cache.db,
            recording_id=state["next_recording_id"],
            window_uid=state["next_window_uid"],
        )
        # Subject budget enforcement view (P0-1): committed usage of finished
        # generations plus pending usage of writers still open.  Cleanup above
        # already rolled back every uncommitted generation's pending rows, so
        # whatever remains is exactly the durable spend.
        self._subject_usage = self.cache.usage_totals()
        val_writer: Optional[ShardWriter] = None
        val_windows = 0
        val_keys: List[str] = []
        val_statuses: Dict[str, str] = {}
        val_reasons: Dict[str, Optional[str]] = {}
        if not state["val_done"]:
            val_writer = self._open_writer(0, "val", state)
            log.info("validation writer open (target %.3f h)", self.val_target_hours)

        generation = int(state["next_generation"])
        self.acquisition.mark("processing", pending_generation=generation)
        train_writer = self._open_writer(generation, f"gen{generation}", state)
        train_windows = 0
        gen_keys: List[str] = []
        gen_statuses: Dict[str, str] = {}
        gen_reasons: Dict[str, Optional[str]] = {}
        produced = 0
        capacity_checked = False

        def persist_counters() -> None:
            state["next_recording_id"], state["next_window_uid"] = self._allocator.snapshot()
            # Heartbeat for consumer-side crash detection (P0-5): the file is
            # rewritten per record anyway, so a running producer always has a
            # fresh stamp; a dead one goes stale.
            state["heartbeat_at"] = time.time()
            # Exposure-side production accounting: QC-accepted windows and
            # bytes admitted into the cache.  Consumed downstream as
            # corpus-level provenance for the exposure ledger.
            # Cumulative across generations: the uid allocator is shared by
            # every writer, so the next uid IS the count of QC-passing
            # windows written so far in this campaign.
            state["qc_accepted_windows"] = int(state["next_window_uid"])
            state["admitted_bytes_total"] = int(sum(self._admitted_bytes.values()))
            self._save_state(state)

        def finish_validation() -> None:
            nonlocal val_writer, val_windows, val_keys
            if val_writer is None:
                return
            self._finalize_and_register(
                val_writer, VAL_METADATA_GENERATION, "val",
                record_keys=val_keys, record_statuses=val_statuses, record_reasons=val_reasons,
            )
            log.info("validation corpus complete: %d windows", val_windows)
            val_writer = None
            val_keys = []
            state["val_done"] = True
            self._save_state(state)

        # Validation-first acquisition (P0-3): while validation is
        # incomplete, train records are *skipped* — never ingested, never
        # committed — so the first pass fills the bounded validation corpus
        # as fast as the sources yield val subjects, and generation 0 no
        # longer grows unboundedly behind an unfinished validation.  The
        # second pass re-iterates the sources for training; train keys were
        # never committed in pass 1, so exactly-once is preserved.  Sources
        # must be re-iterable (every filesystem/HTTP-backed source is);
        # set stream.validation_first=false for genuinely one-shot sources.
        validation_first = bool(_get(self.stream_cfg, "validation_first", True))

        def finish_generation() -> None:
            nonlocal train_writer, train_windows, gen_keys, generation, produced, capacity_checked
            self._finalize_and_register(
                train_writer, generation, "train",
                record_keys=gen_keys, record_statuses=gen_statuses, record_reasons=gen_reasons,
            )
            gen_keys = []
            gen_statuses.clear()
            gen_reasons.clear()
            log.info(
                "generation %d complete: %d windows (%.2f h, %s)",
                generation, train_windows, _window_hours(train_windows, ws),
                "byte cap" if train_windows < gen_target_windows else "target",
            )
            produced += 1

            # Measured capacity audit (once, after generation 0): the
            # resident footprint worst case is validation + the
            # in-consumption generation + prefetch-ahead generations + the
            # grace generation the consumer may still hold + unsealed
            # staging + the free-space reserve (P0-3).  Registered
            # generations are never evictable, so a misconfiguration here is
            # a guaranteed circular wait — fail fast while the operator can
            # still fix the config.
            if not capacity_checked and generation == 0:
                capacity_checked = True
                measured = self._admitted_bytes.get((generation, 0), 0)
                val_bytes = self._admitted_bytes.get((0, 1), 0)
                # Staging worst case: one sealing shard (≤max_shard_bytes),
                # but never more than the generation itself.  The disk
                # reserve is NOT part of this logical-quota audit — eviction
                # already enforces it online as a second ceiling against real
                # free space, so counting it here would only ever be a false
                # positive for small corpora.
                staging = min(self.max_shard_bytes, measured)
                worst = (
                    val_bytes
                    + measured * (2 + self.max_prefetch_ahead)  # active+grace+prefetch
                    + staging
                )
                if measured > 0 and worst > self.cache.quota_bytes:
                    raise ProducerError(
                        f"measured capacity overflow: generation 0 admitted "
                        f"{measured / 1024**3:.2f} GiB, validation "
                        f"{val_bytes / 1024**3:.2f} GiB; worst-case resident "
                        f"{worst / 1024**3:.2f} GiB > quota "
                        f"{self.cache.quota_bytes / 1024**3:.2f} GiB "
                        "(active + grace + prefetch + staging) — shrink "
                        "generation_target_hours / generation_max_bytes, lower "
                        "max_prefetch_ahead, or increase quota_bytes"
                    )

            generation += 1
            self.acquisition.mark("processing", pending_generation=generation)
            state["next_generation"] = generation
            self._save_state(state)
            train_writer = self._open_writer(
                generation, f"gen{generation}", state
            )
            train_windows = 0

        def commit_rejections(keys, statuses, reasons, gen):
            # A QC-only split has no payload to publish or usage to merge.
            if not keys:
                return
            with self.cache.db:
                self.cache.db.executemany(
                    "INSERT INTO committed_recordings(recording_key,generation,committed_at,status,reason) "
                    "VALUES(?,?,?,?,?)",
                    ((k, gen, time.time(), statuses[k], reasons[k]) for k in keys),
                )
            self.acquisition.release_committed()
            keys.clear()
            statuses.clear()
            reasons.clear()

        def seal_for_raw() -> None:
            if val_writer is not None and not val_windows:
                commit_rejections(val_keys, val_statuses, val_reasons, VAL_METADATA_GENERATION)
            if not train_windows:
                commit_rejections(gen_keys, gen_statuses, gen_reasons, generation)
            if val_writer is not None and (val_windows or train_windows):
                log.info("sealing validation early under raw pressure")
                finish_validation()
            if train_windows:
                log.info("sealing generation %d under raw pressure", generation)
                finish_generation()

        def ingest_record(spec, record, key, defer_train) -> None:
            nonlocal val_windows, train_windows
            self.acquisition.mark(
                "processing", current_recording_uid=key, pending_generation=generation
            )
            # Exactly-once (P0-2): the key is committed atomically with the
            # generation that consumed the record, so a restart skips
            # precisely the work already guaranteed durable.
            if self.cache.db.execute(
                "SELECT 1 FROM committed_recordings WHERE recording_key = ?", (key,)
            ).fetchone() is not None:
                return
            # In-memory exactly-once across passes (val is durable only after
            # its writer finalizes).
            if key in val_statuses or key in gen_statuses:
                return
            if self.policy.is_heldout(record):
                return
            if self.policy.is_val(record):
                if val_writer is not None:
                    outcome = self._ingest_one(record, spec, val_writer, forced_split="val")
                    val_windows += int(outcome["windows"])
                    if outcome["status"] in COMMITTABLE_STATUSES:
                        val_keys.append(key)
                        val_statuses[key] = outcome["status"]
                        val_reasons[key] = outcome["reason"]
                # Val subjects never enter train — even after val closes.
            else:
                if defer_train:
                    return
                outcome = self._ingest_one(record, spec, train_writer, forced_split="train")
                train_windows += int(outcome["windows"])
                if outcome["status"] in COMMITTABLE_STATUSES:
                    gen_keys.append(key)
                    gen_statuses[key] = outcome["status"]
                    gen_reasons[key] = outcome["reason"]
            persist_counters()

            byte_cap_hit = (
                self.generation_max_bytes is not None
                and self._admitted_bytes.get((generation, 0), 0) + train_writer.open_bytes()
                >= self.generation_max_bytes
            )
            # A generation may not finalize while validation is still open:
            # validation must register before any train generation, or the
            # consumer's first advance (which requires validation) can never
            # happen while gen1 admission waits on it.
            if val_writer is None and (
                train_windows >= gen_target_windows
                or (byte_cap_hit and train_windows > 0)
            ):
                finish_generation()

        def ingest_bundle(spec, bundle, future, defer_train):
            uid = bundle.source_key
            chunks = 0
            records = None
            while True:
                try:
                    if records is None:
                        records = self._decode(spec, bundle, future)
                    chunk = next(records, None)
                    if chunk is None and not chunks:
                        raise CorruptRecording("empty remote recording")
                except NetworkUnavailable as exc:
                    # Connectivity-class failure: the link can heal, so this
                    # bundle is deferred, not committed — a later pass (or a
                    # restart) re-acquires it.  Deferred-but-never-recovered
                    # bundles still trip the unreleased-acquisition invariant
                    # at stream end, so this can never become silent loss.
                    # A partially committed recording cannot be deferred for
                    # the same reason it cannot be quarantined.
                    if chunks or self.cache.db.execute(
                        "SELECT 1 FROM committed_recordings WHERE recording_key>=? "
                        "AND recording_key<? LIMIT 1", (uid + "|", uid + "}"),
                    ).fetchone():
                        raise
                    log.warning("network deferral for %s: %s", uid, exc)
                    return
                except (CorruptRecording, ValueError) as exc:
                    # Never quarantine a writer failure or the remainder of a
                    # partially committed recording as a complete bundle.
                    if chunks or not self.continue_on_error or self.cache.db.execute(
                        "SELECT 1 FROM committed_recordings WHERE recording_key>=? "
                        "AND recording_key<? LIMIT 1", (uid + "|", uid + "}"),
                    ).fetchone():
                        raise
                    with self.cache.db:
                        self.cache.db.execute("UPDATE acquisitions SET chunks=1 WHERE uid=?", (uid,))
                        self.cache.db.execute(
                            "INSERT INTO committed_recordings(recording_key,generation,committed_at,status,reason) "
                            "VALUES(?,?,?,?,?)",
                            (uid, VAL_METADATA_GENERATION if self.policy.is_val(bundle) else generation,
                             time.time(), STATUS_QC_REJECTED, str(exc)[:500]),
                        )
                    self.acquisition.release_committed(uid)
                    log.warning("quarantined %s: %s", uid, exc)
                    return
                if chunk is None:
                    break
                if chunk.dataset_id != bundle.dataset_id or chunk.subject_id != bundle.subject_id:
                    raise AcquisitionError("decoded recording identity disagrees with admission")
                if chunks and not bundle.chunked:
                    raise AcquisitionError("multiple records without chunk_seconds")
                chunk.source_key = f"{uid}|{chunks:08d}" if bundle.chunked else uid
                ingest_record(spec, chunk, chunk.source_key, defer_train)
                chunks += 1
                del chunk
            if bundle.chunked:
                self.acquisition.set_chunks(uid, chunks)

        def run_pass(defer_train: bool) -> int:
            """Iterate all sources once; returns how many bundles were seen.

            ``defer_train`` skips train-routed records entirely (validation
            pass): their keys are never committed, so a later pass re-ingests
            them exactly once.
            """
            positions: Dict[str, int] = {}
            seen = 0
            for spec, record, future in self._ready_records(
                defer_train, state, seal_for_raw
            ):
                seen += 1
                spec_name = str(_get(spec, "name", _get(spec, "dataset_id", "source")))
                position = positions.get(spec_name, 0)
                positions[spec_name] = position + 1
                key = getattr(record, "source_key", None) or f"{spec_name}:{position}"

                if future is None:
                    ingest_record(spec, record, key, defer_train)
                else:
                    ingest_bundle(spec, record, future, defer_train)
                # Even if the validation target was reached mid-recording,
                # register only after its final chunk count is durable.
                if val_writer is not None and val_windows >= val_target_windows:
                    finish_validation()
                    if defer_train:
                        break
            return seen

        try:
            pass1_seen = 0
            if validation_first and not state["val_done"]:
                pass1_seen = run_pass(defer_train=True)
                finish_validation()
            pass2_seen = run_pass(defer_train=False)
            if validation_first and pass1_seen > 0 and pass2_seen == 0 and not self._indexes:
                raise ProducerError(
                    "validation-first training pass saw zero records although "
                    "the validation pass saw some: a source is not re-iterable. "
                    "Set stream.validation_first: false for one-shot sources — "
                    "silently training on nothing is never acceptable"
                )
        except Exception:
            _close_unfinalized(train_writer)
            if val_writer is not None:
                _close_unfinalized(val_writer)
            raise

        # Source exhaustion: finalize whatever partial production exists so a
        # finite stream still yields a usable tail generation and validation.
        if val_writer is not None:
            # Register even an empty validation split: hash-based subject
            # selection can yield zero subjects in small corpora, and an
            # unregistered validation means the consumer starves forever.
            if val_windows == 0:
                log.warning(
                    "validation target unfilled at stream end: no hash-selected "
                    "subject present in this corpus (val_fraction %.3f) — "
                    "registering an empty validation split",
                    self.val_fraction,
                )
            finish_validation()
        if train_windows > 0:
            self._finalize_and_register(train_writer, generation, "train", record_keys=gen_keys, record_statuses=gen_statuses, record_reasons=gen_reasons)
            produced += 1
            state["next_generation"] = generation + 1
            self._save_state(state)
        else:
            _close_unfinalized(train_writer)
            commit_rejections(gen_keys, gen_statuses, gen_reasons, generation)
        if self.cache.db.execute("SELECT 1 FROM acquisitions WHERE released=0 LIMIT 1").fetchone():
            raise AcquisitionError("uncommitted raw bundles remain at source exhaustion")
        # EOF signal (P0-5): consumers waiting on the next generation can
        # distinguish "producer is merely slow" from "the corpus is finite
        # and done" — replay-padding past this point double-counts data the
        # campaign already fully consumed.
        state["finished"] = True
        state["heartbeat_at"] = time.time()
        self._save_state(state)
        return produced

    def close(self) -> None:
        try:
            self.cache.close()
        finally:
            lock = getattr(self, "_lock_file", None)
            if lock is not None and not lock.closed:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                lock.close()

    def __enter__(self) -> "Producer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="stream YAML (sources + stream section)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        import yaml
    except ImportError as error:  # pragma: no cover
        raise ImportError("reading stream YAML requires PyYAML") from error
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    is_growing = resolve_growing_config(stream_config_section(config)) is not None
    try:
        if is_growing:
            from .growing import GrowingProducer

            with GrowingProducer(config) as producer:
                produced = producer.run()
            log.info("growing producer exiting after %d generations", produced)
            return 0
        with Producer(config) as producer:
            produced = producer.run()
    except (ProducerError, ValueError) as error:
        log.error("producer failed: %s", error)
        return 1
    log.info("producer exiting after %d generations", produced)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


def __getattr__(name):
    if name == "GrowingProducer":
        from .growing import GrowingProducer

        return GrowingProducer
    raise AttributeError(name)
