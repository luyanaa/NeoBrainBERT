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
  persists in ``producer_state.json`` under ``subject_windows_used``, and is
  orthogonal to the sampler's per-epoch ``max_windows_per_subject`` cap.
  ``subject_budget_hours_by_dataset`` maps dataset ids to their own caps
  (e.g. clinical scalp 1-2 h, ICU 0.5-2 h, high-density 0.5-1 h); an absent
  dataset falls back to the default.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence
import zlib


import numpy as np
from .cache import CachePressureError, ShardCache, VAL_METADATA_GENERATION
from .ingest import (
    _canonical_subject,
    _get,
    _iter_source,
    ingest_records,
    subject_is_val,
)
from .preprocess import PreprocessConfig
from .shards import IdAllocator, ShardWriter

__all__ = ["Producer", "ProducerError", "main"]

log = logging.getLogger("neobert.eeg.producer")

STATE_VERSION = 1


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



class ProducerError(RuntimeError):
    """Fatal producer error — the process exits nonzero."""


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
            install_mode=str(_get(stream, "install_mode", "copy")),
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
        self.continue_on_error = bool(_get(stream, "continue_on_error", True))
        self.backpressure_poll_seconds = float(_get(stream, "backpressure_poll_seconds", 10.0))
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
        iterators = [(spec, iter(_iter_source(spec))) for spec in self._specs]
        active = list(iterators)
        while active:
            for entry in list(active):
                spec, it = entry
                try:
                    yield spec, next(it)
                except StopIteration:
                    active.remove(entry)
                except Exception as error:
                    active.remove(entry)
                    if not self.continue_on_error:
                        raise
                    log.warning("source %r failed: %s", _get(spec, "name", "?"), error)

    def _ingest_one(self, record: Any, spec: Any, writer: ShardWriter, forced_split: Optional[str]) -> int:
        """Run one record through the standard gates into ``writer``.

        Returns windows written.  Reuses :func:`ingest_records` so the shard
        path is byte-identical to the offline ingest.
        """
        eff_spec: Any = spec
        if forced_split is not None:
            eff_spec = dict(spec) if isinstance(spec, Mapping) else {"name": str(spec)}
            eff_spec = dict(eff_spec)
            eff_spec["split"] = forced_split
        report = ingest_records(
            [record],
            writer,
            source_name=str(_get(spec, "name", "source")),
            spec=eff_spec,
            corpus={"continue_on_error": self.continue_on_error, "split_by_subject": True},
            constraints=self.constraints,
            report=None,
        )
        return int(report["written_windows"])

    # ------------------------------------------------------------------
    # cache admission

    def _make_admission_callback(self, staging_subdir: str):
        def admit(row: Dict[str, Any]) -> None:
            payload_src = self.staging_dir / staging_subdir / row["shard_relpath"]
            manifest_src = self.staging_dir / staging_subdir / row["manifest_relpath"]
            while True:
                try:
                    self.cache.admit(row, payload_src, manifest_src)
                    return
                except CachePressureError:
                    log.warning(
                        "cache pressure admitting %s; waiting for consumer", row["shard_relpath"]
                    )
                    self.sleep_fn(self.backpressure_poll_seconds)

        return admit

    def _cleanup_abandoned_generations(self, state: Dict[str, Any]) -> None:
        """Retire cache shards of generations that never completed.

        A generation with resident train shards but no registered metadata is
        abandoned (the producer died before finalize).  Those shards occupy
        quota forever if left alone, and their names are immutable — so the
        restarted producer never reuses the number; it retires the debris and
        resumes at the next number.

        Note on the crash window: admission is incremental but registration is
        generation-end, so a producer dying *after* the last shard sealed but
        *before* ``register_metadata`` also abandons that (complete) work.
        That is intentional — restarting is always generation-monotonic.
        """
        from .shards import SPLIT_TO_ID

        rows = self.cache.db.execute(
            """SELECT DISTINCT generation FROM shards
                 WHERE state = 'resident' AND split = ? AND generation >= 0""",
            (SPLIT_TO_ID["train"],),
        ).fetchall()
        for (gen,) in rows:
            gen = int(gen)
            if self.cache.db.execute(
                "SELECT 1 FROM metadata WHERE generation = ?", (gen,)
            ).fetchone() is not None:
                continue
            if gen >= int(state["next_generation"]):
                dropped = self.cache.retire_generation(gen)
                if dropped:
                    log.warning(
                        "abandoned generation %d: retired %d partial shards, skipping ahead",
                        gen, len(dropped),
                    )
                    state["next_generation"] = max(int(state["next_generation"]), gen + 1)
                    self._save_state(state)

    # ------------------------------------------------------------------
    # streaming loop

    def _open_writer(self, generation: int, staging_name: str, state: Dict[str, Any], admit: bool = True) -> ShardWriter:
        if getattr(self, "_allocator", None) is None:
            self._allocator = IdAllocator(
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
        )
        if (
            self.subject_budget_windows is not None
            or self.subject_budget_windows_by_dataset
        ):
            writer._window_selector = self._make_window_selector(state)
        return writer

    def _make_window_selector(self, state: Dict[str, Any]):
        """Build the stratified-budget hook shared by this campaign's writers.

        Selection charges the subject's persisted usage inside the callback
        (write success is all-or-nothing per record, so in-memory counting is
        consistent); the mutated dict lands in ``producer_state.json`` on the
        next counter persist.
        """
        used: Dict[str, int] = state.setdefault("subject_windows_used", {})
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
                return None  # write everything
            seed = zlib.crc32(canon_subj.encode("utf-8")) ^ (n << 8)
            local = stratified_window_indices(n, remaining, seed)
            chosen = passing[local]
            used[canon_subj] = int(used.get(canon_subj, 0)) + int(chosen.size)
            return chosen

        return select

    def _finalize_and_register(self, writer: ShardWriter, generation: int, split: str) -> None:
        meta = writer.finalize()
        self.cache.register_metadata(
            generation,
            recordings_rows=writer.recordings_rows,
            subjects=sorted(writer.val_subjects if split == "val" else writer.train_subjects),
            config={
                "target_sfreq": meta["target_sfreq"],
                "window_seconds": meta["window_seconds"],
                "window_samples": meta["window_samples"],
                "max_abs_uv": meta["max_abs_uv"],
            },
            shard_relpaths=[r["shard_relpath"] for r in writer.shard_index_rows],
        )

    def run(self) -> int:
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

        ws = float(self.preprocess.window_seconds)
        val_target_windows = max(1, int(self.val_target_hours * 3600.0 / ws))
        gen_target_windows = max(1, int(self.generation_target_hours * 3600.0 / ws))

        # One shared id space across val/train writers of this process;
        # seeded from persisted counters so restarts stay globally unique.
        self._allocator = IdAllocator(
            recording_id=state["next_recording_id"],
            window_uid=state["next_window_uid"],
        )
        val_writer: Optional[ShardWriter] = None
        val_windows = 0
        if not state["val_done"]:
            val_writer = self._open_writer(0, "val", state)
            log.info("validation writer open (target %.3f h)", self.val_target_hours)

        generation = int(state["next_generation"])
        # No backpressure wait before the very first generation: validation is
        # filled from the same stream, and waiting here with an unfinished val
        # corpus deadlocks (consumer waits for val, val waits for records).
        train_writer = self._open_writer(generation, f"gen{generation}", state)
        train_windows = 0
        produced = 0

        def persist_counters() -> None:
            state["next_recording_id"], state["next_window_uid"] = self._allocator.snapshot()
            self._save_state(state)

        stream_iter = self._round_robin_records()
        try:
            for spec, record in stream_iter:
                canonical = _canonical_subject(record)
                is_val = subject_is_val(canonical, self.val_fraction)
                if is_val:
                    if val_writer is None:
                        continue  # val closed: val subjects never enter train
                    written = self._ingest_one(record, spec, val_writer, forced_split="val")
                    val_windows += written
                else:
                    written = self._ingest_one(record, spec, train_writer, forced_split="train")
                    train_windows += written
                persist_counters()

                if val_writer is not None and val_windows >= val_target_windows:
                    self._finalize_and_register(val_writer, VAL_METADATA_GENERATION, "val")
                    log.info("validation corpus complete: %d windows", val_windows)
                    val_writer = None
                    state["val_done"] = True
                    self._save_state(state)

                if train_windows >= gen_target_windows:
                    self._finalize_and_register(train_writer, generation, "train")
                    log.info(
                        "generation %d complete: %d windows (%.2f h)",
                        generation, train_windows, _window_hours(train_windows, ws),
                    )
                    produced += 1
                    generation += 1
                    state["next_generation"] = generation
                    self._save_state(state)
                    # Backpressure: do not start a generation further than
                    # max_prefetch_ahead beyond the consumer.  While blocked,
                    # keep consuming the stream into the validation writer —
                    # the consumer's advance requires val metadata, so starving
                    # val here would deadlock the pipeline.  Train records seen
                    # during the wait are dropped (bounded by val completion
                    # time); generation numbers are unaffected.
                    while generation - self.cache.current_generation > self.max_prefetch_ahead:
                        if val_writer is None:
                            log.info(
                                "backpressure: generation %d waits at consumer generation %d",
                                generation, self.cache.current_generation,
                            )
                            self.sleep_fn(self.backpressure_poll_seconds)
                            continue
                        try:
                            spec, record = next(stream_iter)
                        except StopIteration:
                            break
                        canonical = _canonical_subject(record)
                        if subject_is_val(canonical, self.val_fraction):
                            written = self._ingest_one(record, spec, val_writer, forced_split="val")
                            val_windows += written
                            persist_counters()
                            if val_windows >= val_target_windows:
                                self._finalize_and_register(val_writer, VAL_METADATA_GENERATION, "val")
                                log.info("validation corpus complete: %d windows", val_windows)
                                val_writer = None
                                state["val_done"] = True
                                self._save_state(state)
                    train_writer = self._open_writer(
                        generation, f"gen{generation}", state
                    )
                    train_windows = 0
        except Exception:
            _close_unfinalized(train_writer)
            if val_writer is not None:
                _close_unfinalized(val_writer)
            raise

        # Source exhaustion: finalize whatever partial production exists so a
        # finite stream still yields a usable tail generation and validation.
        if val_writer is not None and val_windows > 0:
            self._finalize_and_register(val_writer, VAL_METADATA_GENERATION, "val")
            state["val_done"] = True
            self._save_state(state)
        if train_windows > 0:
            self._finalize_and_register(train_writer, generation, "train")
            produced += 1
            state["next_generation"] = generation + 1
            self._save_state(state)
        else:
            _close_unfinalized(train_writer)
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
    try:
        with Producer(config) as producer:
            produced = producer.run()
    except ProducerError as error:
        log.error("producer failed: %s", error)
        return 1
    log.info("producer exiting after %d generations", produced)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
