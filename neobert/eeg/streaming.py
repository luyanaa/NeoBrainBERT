"""Streaming consumption: generation advancement, loader rebuilds, ledger.

Bridges the rolling :class:`~neobert.eeg.cache.ShardCache` to the training
loop.  The producer (separate process) fills the cache; the consumer:

1. advances generations at sampling-cycle boundaries via
   :meth:`ShardCache.try_advance` (replay-padding starvation by default),
2. rebuilds dataset / bucket sampler / DataLoader whenever the generation
   changes — the sampler's per-epoch plan is generation-scoped, so the plan
   sequence is (generation, cycle) deterministic and exactly resumable,
3. writes a JSONL ledger so every checkpoint can be traced back to the exact
   data lineage it consumed (which generations, in which cycles, starvation
   replays included).

Resume semantics: the cache is monotonic — generations cannot be revisited.
On resume, if the cache has already advanced past the checkpoint's generation
(consumer killed, producer kept running), exact within-cycle resumption is
impossible.  ``strict_determinism`` raises; the default records a
``generation_jump`` ledger row and restarts the cycle at offset 0 over the
newest available generation, which is the replay-padding-consistent policy.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .cache import GenerationStarvationError, ShardCache, ViewLease
from .data import EEGCollator, resolve_pin_memory
from .shards import DistributedChannelBucketSampler, ShardedEEGDataset, _sha256_file
from .stream_config import resolve_growing_config, resolve_token_buffer_config, resolve_watchdog

log = logging.getLogger(__name__)

__all__ = ["StreamConsumer", "StreamPausedForData", "StreamStateError"]


class StreamStateError(RuntimeError):
    """Checkpointed stream state contradicts the (monotonic) cache."""

class StreamEOF(Exception):
    """The producer declared the finite corpus fully consumed (P0-5).

    Raised by the trainer AFTER the final checkpoint is saved: catching it
    ends the training loop cleanly instead of replay-padding data the
    exposure accounting already counts.
    """


class StreamPausedForData(Exception):
    """Growing stream idle past its grace: a clean, NON-terminal pause.

    The trainer checkpoints first, writes ``paused_for_data.json`` and exits
    so a supervisor can wait for the next complete generation and resume.
    """


class StreamConsumer:
    """Trainer-side consumer of a streaming shard cache.

    Owns the current view path, the train loader built over it, the per-cycle
    sampler coordinates, and the append-only ledger.  One instance per rank;
    only rank ``0`` (or a non-distributed run) should be given the shared
    cache — see ``manages_cache``.
    """

    def __init__(
        self,
        cache: ShardCache,
        data_cfg: "Any",
        ledger_path: str | Path,
        *,
        world_size: int = 1,
        rank: int = 0,
        seed: int = 0,
        strict_determinism: bool = False,
        manages_cache: bool = True,
        startup_timeout: float = 600.0,
        starvation: Optional[Mapping[str, Any]] = None,
        cycle_budget: Optional[Mapping[str, Any]] = None,
        sampling: Optional[Mapping[str, Any]] = None,
        eof_policy: str = "stop",
        eof_epochs: int = 1,
        recover_terminal: bool = False,
        growing: Optional[Mapping[str, Any]] = None,
        recovery: Optional[Mapping[str, Any]] = None,
        buffer: Optional[Mapping[str, Any]] = None,
        watchdog: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.cache = cache
        from .pipeline import EEGDataConfig  # lazy: pipeline imports streaming

        self.data_cfg = (
            data_cfg
            if isinstance(data_cfg, EEGDataConfig)
            else EEGDataConfig.from_mapping(data_cfg)
        )
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.strict_determinism = bool(strict_determinism)
        # Only one writer may mutate the cache (advance/retire).  Under
        # distributed training the non-main ranks rebuild loaders from the
        # view the main rank published.
        self.manages_cache = bool(manages_cache)
        self.startup_timeout = float(startup_timeout)
        # Starvation policy at cycle boundaries.  "replay" (default) pads
        # indefinitely — usable for smoke runs only.  "bounded_replay" caps
        # consecutive replay cycles per generation and then either "wait"s
        # (block-poll for the next complete generation: correct whenever the
        # producer is merely slow) or "stop"s (raise GenerationStarvationError:
        # the honest halt for finite corpora).  "wait"/"stop" as policy apply
        # the after-limit behavior immediately, without any replay.
        stv = dict(starvation or {})
        self._starvation_policy_explicit = "policy" in stv
        self._starvation_max_wait_explicit = "max_wait_seconds" in stv
        self.starvation_policy = str(stv.get("policy", "replay"))
        if self.starvation_policy not in ("replay", "bounded_replay", "wait", "stop"):
            raise ValueError(f"unknown starvation policy {self.starvation_policy!r}")
        self.starvation_max_replay = int(stv.get("max_replay_cycles", 3))
        self.starvation_after_limit = str(stv.get("after_limit", "wait"))
        if self.starvation_after_limit not in ("wait", "stop", "pause"):
            raise ValueError("starvation after_limit must be 'wait', 'stop' or 'pause'")
        self.starvation_poll_seconds = float(stv.get("poll_seconds", 30.0))
        # Wait bounds (P0-5): unbounded starvation waits turn capacity
        # misconfigurations into silent hangs, and a dead producer is
        # indistinguishable from a slow one without the heartbeat.
        self.max_starvation_wait_seconds = float(
            stv.get("max_wait_seconds", 2 * 3600.0)
        )
        self.producer_heartbeat_timeout = float(
            stv.get("producer_heartbeat_timeout", 900.0)
        )
        self.progress_timeout = float(stv.get("progress_timeout_seconds", 0))
        if watchdog is not None:
            limits = resolve_watchdog({"watchdog": watchdog})
            self.producer_heartbeat_timeout = limits["heartbeat_timeout_seconds"]
            self.progress_timeout = limits["no_progress_timeout_seconds"]
        if (self.starvation_poll_seconds <= 0 or self.producer_heartbeat_timeout <= 0
                or self.max_starvation_wait_seconds < 0 or self.progress_timeout < 0):
            raise ValueError("invalid starvation poll/heartbeat/progress timeout")
        budget = dict(cycle_budget or {})
        self.max_cycle_steps = budget.pop("max_optimizer_steps", None)
        self.max_cycle_tokens = budget.pop("max_valid_tokens", None)
        mix = dict(sampling or {})
        self.exposure_aware = bool(mix.pop("exposure_aware", False))
        self.window_cap = mix.pop("max_window_exposure", None)
        self.subject_cap = mix.pop("max_subject_exposure", None)
        self.new_fraction = mix.pop("new_data_fraction", None)
        self.mix_unit = mix.pop("mix_unit", "windows")
        if self.mix_unit not in ("windows", "valid_tokens"):
            raise ValueError("mix_unit must be windows or valid_tokens")
        self._mix_origin = None
        self._plan_debt = 0.0
        history = mix.pop("historical_fraction", None)
        if history is not None:
            if self.new_fraction is None:
                self.new_fraction = 1.0 - history
            if abs(self.new_fraction + history - 1.0) > 1e-9:
                raise ValueError("new_data_fraction + historical_fraction must equal 1")
        if self.new_fraction is not None and not 0 <= self.new_fraction <= 1:
            raise ValueError("new_data_fraction must be in [0, 1]")
        if self.mix_unit == "valid_tokens" and self.new_fraction is None:
            raise ValueError("valid_tokens mixing requires a new or historical fraction")
        if budget or mix:
            raise ValueError(f"unknown cycle_budget/sampling fields: {sorted(budget.keys() | mix.keys())}")
        for limit in (self.window_cap, self.subject_cap, self.max_cycle_steps, self.max_cycle_tokens):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError("sampling caps and cycle budgets must be positive integers")
        # EOF is a data fact, not a training decision.  "stop" keeps the
        # one-shot semantics; "train_to_budget" keeps sampling the final
        # snapshot until max_steps or an exposure cap ends the run.
        self.eof_policy = str(eof_policy)
        if self.eof_policy not in ("stop", "train_to_budget", "fixed_epochs", "freeze_snapshot"):
            raise ValueError(f"unknown eof_policy: {self.eof_policy}")
        if type(eof_epochs) is not int or eof_epochs < 1:
            raise ValueError("eof_epochs must be a positive integer")
        self.eof_epochs = eof_epochs
        self.final_cycles = 0
        # A repaired producer should not require a fresh output_dir: an
        # explicitly recovered terminal error resumes the same generation.
        self.recover_terminal = bool(recover_terminal)
        grow_resolved = resolve_growing_config({"growing": growing})
        self.growing = grow_resolved is not None
        grow = dict(grow_resolved or {})
        self.growing_cfg = grow
        self.buffer = resolve_token_buffer_config({
            "buffer": buffer, "max_prefetch_ahead": (buffer or {}).get("max_prefetch_ahead", 2)
        })
        self._configured_panel = {str(ds).lower() for ds in grow.get("validation_datasets", [])}
        self._last_fresh_rate = 0.0
        self._context_generation = None
        self._context = {}
        self.pause_after_idle_seconds = float(
            grow.get("pause_after_idle_seconds", 1800.0)
        )
        if self.pause_after_idle_seconds < 0:
            raise ValueError("pause_after_idle_seconds must be >= 0")
        history = grow.get("history_generations")
        self.history_generations = None if history is None else int(history)
        if self.history_generations is not None and self.history_generations < 0:
            raise ValueError("history_generations must be >= 0")
        self.replay_dir = grow.get("replay_dir")
        rec = dict(recovery or {})
        pin_opt = rec.pop("pin_checkpoint_generation", None)
        self.exact_resume = bool(rec.pop("exact_resume", False))
        self.pin_checkpoint_generation = (
            self.exact_resume if pin_opt is None else bool(pin_opt)
        )
        if self.exact_resume and not self.pin_checkpoint_generation:
            raise ValueError("recovery.exact_resume requires recovery.pin_checkpoint_generation")
        if rec:
            raise ValueError(f"unknown recovery fields: {sorted(rec)}")
        self._pinned_view_path: Optional[Path] = None
        self._last_consumption_tokens = 0
        self._last_consumption_rate = 0.0
        self._idle_since: Optional[float] = None
        self._paused_for_data = False
        self.exhausted = False
        self._replay_count = 0
        # Explicit stream state (P0-5): training | starved | eof | stop | error.
        self.state = "training"
        self._terminal_decision: Optional[Dict[str, Any]] = None

        # cycle = sampler epoch over the current generation's plan.
        self.cycle = 0
        self.step_offset = 0
        self.generation = cache.current_generation
        self._dataset: Optional[ShardedEEGDataset] = None
        self._sampler: Optional[DistributedChannelBucketSampler] = None
        self._loader: Optional[DataLoader] = None
        self._view: Optional[Path] = None

    # ------------------------------------------------------------------
    # ledger

    def _metadata_context(self, generation: Optional[int] = None) -> Dict[str, Any]:
        """Catalog/hash/sequence provenance from cache metadata if present."""
        gen = self.generation if generation is None else int(generation)
        if gen == self._context_generation:
            return self._context
        rows = self.cache.db.execute(
            """SELECT config_json,shards_json,NULL,NULL FROM metadata WHERE generation=?
               UNION ALL
               SELECT NULL,NULL,payload_sha256,manifest_sha256 FROM shards
               WHERE generation=? AND split=0 AND state='resident' ORDER BY 3,4""",
            (gen, gen),
        )
        first = next(rows, None)
        if first is None or first[0] is None:
            return {}
        cfg = json.loads(first[0])
        out: Dict[str, Any] = {}
        for key in ("catalog_hash", "sequence", "catalog_sequence"):
            if key in cfg:
                out[key] = cfg[key]
        if "catalog_sequence" in cfg and "sequence" not in out:
            out["sequence"] = cfg["catalog_sequence"]
        if "campaign" in cfg:
            out["campaign"] = cfg["campaign"]
        digest = hashlib.sha256()
        count = 0
        for _, _, payload, manifest in rows:
            digest.update(f"{payload}:{manifest}\n".encode("ascii"))
            count += 1
        if count:
            out.update(members_sha256=digest.hexdigest(), member_count=count)
        elif first[1]:
            out["member_count"] = len(json.loads(first[1]))
        self._context_generation, self._context = gen, out
        return out

    def _append_ledger(self, event: Dict[str, Any]) -> None:
        if not self.manages_cache:
            # Ledger is single-writer: non-managing ranks rebuild loaders but
            # never mutate the cache or the lineage record.
            return
        event.setdefault("time", time.time())
        event.setdefault("generation", self.generation)
        event.setdefault("cycle", self.cycle)
        for key, value in self._metadata_context().items():
            event.setdefault(key, value)
        with open(self.ledger_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

    def ledger_rows(self) -> List[Dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        rows = []
        with open(self.ledger_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # ------------------------------------------------------------------
    # loader construction

    def _build_dataset(self, view: Path) -> ShardedEEGDataset:
        cfg = self.data_cfg
        return ShardedEEGDataset(
            root_dir=view,
            split="train",
            patch_samples=cfg.patch_samples,
            patch_stride=cfg.patch_stride,
            normalization=cfg.normalization,
            clamp=cfg.clamp,
            asinh=cfg.asinh,
            augment=cfg.build_augment(),
            augment_seed=self.seed if cfg.augment_seed is None else cfg.augment_seed,
            verify=False,
            block_cache_bytes=cfg.block_cache_bytes,
            block_cache_capacity=cfg.block_cache_capacity,
        )

    def _build_sampler(self, dataset: ShardedEEGDataset) -> DistributedChannelBucketSampler:
        from .pipeline import _resolve_subject_cap

        cfg = self.data_cfg
        return DistributedChannelBucketSampler(
            dataset=dataset,
            bucket_batch_sizes=cfg.bucket_batch_sizes,
            world_size=self.world_size,
            rank=self.rank,
            seed=self.seed,
            max_windows_per_subject=_resolve_subject_cap(cfg, dataset),
            dataset_alpha=cfg.dataset_alpha,
            subject_alpha=cfg.subject_alpha,
            bucket_token_shares=cfg.bucket_token_shares,
            bucket_token_repeat=cfg.bucket_token_repeat,
            drop_last=cfg.drop_last,
            allowed_buckets=cfg.allowed_buckets,
        )

    def _build_loader(self, dataset, sampler) -> DataLoader:
        cfg = self.data_cfg
        pin_memory = resolve_pin_memory(cfg.pin_memory)
        kwargs: Dict[str, Any] = {
            "batch_sampler": sampler,
            "collate_fn": EEGCollator(),
            "num_workers": cfg.num_workers,
            "persistent_workers": cfg.num_workers > 0,
            "pin_memory": pin_memory,
        }
        if cfg.num_workers > 0:
            kwargs["prefetch_factor"] = cfg.prefetch_factor
        return DataLoader(dataset, **kwargs)

    def open(self, *, view_override: Optional[Path] = None, resuming: bool = False) -> DataLoader:
        """Build (or rebuild) the train loader over the current generation view.

        Called once before training starts and internally after every
        advancement.  On the first call no view exists yet: the managing rank
        advances the cache to the first complete generation (polling while the
        producer fills validation + generation 0); non-managing ranks wait for
        the view symlink the managing rank publishes.  ``view_override`` opens
        an immutable pinned snapshot directory directly (durable checkpoint
        resume) without touching the live ``view`` symlink.  Returns the loader;
        the same object identity is NOT stable across advances.
        """
        import weakref

        if view_override is None:
            if not resuming and self._loader is None:
                self._await_view()
            lease = self.cache.lease_view()
            self._pinned_view_path = None
        else:
            lease = ViewLease(Path(view_override).resolve(strict=True))
            self._pinned_view_path = lease.path
        try:
            dataset = self._build_dataset(lease.path)
            digest = self.cache.validation_panel_hash()
            if digest != dataset.meta.get("validation_panel_sha256") or (self._configured_panel and not digest):
                raise StreamStateError("view does not match the frozen validation panel")
            if self._configured_panel:
                policy = self.cache.db.execute(
                    "SELECT value FROM cache_meta WHERE key='validation_required'"
                ).fetchone()
                if not policy or set(json.loads(policy[0])[1]) != self._configured_panel:
                    raise StreamStateError("configured validation datasets differ from frozen campaign")
        except BaseException:
            lease.close()
            raise
        # The loader (including old iterators) may outlive this consumer's
        # current pointer. Tie the pin to the owning dataset, not the symlink.
        weakref.finalize(dataset, lease.close)
        self._view = lease.path
        self.generation = int(dataset.meta["generation"])
        self._dataset = dataset
        self._sampler = self._build_sampler(self._dataset)
        self._sampler.set_epoch(self.cycle)
        self._sampler.set_step_offset(self.step_offset)
        self._loader = self._build_loader(self._dataset, self._sampler)
        self.publish_consumption(
            self._last_consumption_tokens,
            self._last_consumption_rate,
            int(getattr(self, "_last_global_step", 0) or 0),
        )
        return self._loader

    def publish_consumption(
        self, valid_tokens: int, tokens_per_sec: float, global_step: int, *, fresh_rate: Optional[float] = None
    ) -> None:
        """Publish consumption rate/progress for growing producer token watermarks.

        Written by the cache-managing rank only, atomically in ``cache_dir`` so
        the producer can compute ``buffer_remaining_seconds`` and observed TPS
        without coupling to trainer output directories.  Never raises.
        """
        self._last_consumption_tokens = int(valid_tokens)
        self._last_consumption_rate = max(0.0, float(tokens_per_sec or 0.0))
        if fresh_rate is not None:
            self._last_fresh_rate = float(fresh_rate)
        self._last_global_step = int(global_step)
        if not (self.growing and self.manages_cache):
            return
        payload = {
            "schema_version": 1,
            "updated_at": time.time(),
            "generation": int(self.generation),
            "global_step": int(global_step),
            "valid_tokens_consumed": int(valid_tokens),
            "global_valid_tokens_per_sec": float(self._last_consumption_rate),
            "trainer_consumed_valid_tokens_per_second": self._last_consumption_rate,
            "fresh_valid_tokens_per_second": self._last_fresh_rate,
            "repeat_valid_tokens_per_second": max(0.0, self._last_consumption_rate - self._last_fresh_rate),
            "state": str(self.state),
        }
        path = self.cache.root_dir / "consumer_status.json"
        tmp_name: Optional[str] = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.cache.root_dir), prefix="consumer_status.", suffix=".tmp"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
            os.replace(tmp_name, path)
            tmp_name = None
        except OSError as exc:
            log.debug("could not write consumer_status.json: %s", exc)
        finally:
            if tmp_name:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def configure_sampling(self, exposure: Dict[str, Any], *, resuming: bool) -> None:
        """Sampling depends on exposure at cycle *start*, never the mid-cycle tally."""
        if not (self.exposure_aware or self.window_cap or self.subject_cap
                or self.new_fraction is not None):
            return
        import numpy as np

        for key in ("window_counts", "subject_counts"):
            baseline = "plan_" + key
            if self.exposure_aware or self.window_cap or self.subject_cap:
                if not resuming:
                    # merge_fragments returns fresh arrays; no copy is needed.
                    exposure[baseline] = exposure.get(key, np.empty(0, dtype=np.uint64))
                elif baseline not in exposure:
                    raise StreamStateError("missing cycle-start sampling histogram")
        if self.mix_unit == "valid_tokens" and not resuming:
            if self._mix_origin is None:
                self._mix_origin = (int(exposure.get("new_tokens", 0)), int(exposure.get("labelled_tokens", 0)))
            measured = self.token_mix_summary(exposure)
            self._plan_debt = measured["new_tokens"] - self.new_fraction * measured["valid_tokens"]
        self._sampler.set_sampling(
            generation=self.generation, new_data_fraction=self.new_fraction,
            window_counts=exposure.get("plan_window_counts"),
            subject_counts=exposure.get("plan_subject_counts"),
            max_window_exposure=self.window_cap, max_subject_exposure=self.subject_cap,
            exposure_aware=self.exposure_aware,
            mix_unit=self.mix_unit, token_debt=self._plan_debt,
        )

    def token_mix_summary(self, exposure):
        """Actual cross-rank draws since entering this snapshot, not the planned suffix."""
        if self._mix_origin is None:
            return None
        new = int(exposure.get("new_tokens", 0)) - self._mix_origin[0]
        total = int(exposure.get("labelled_tokens", 0)) - self._mix_origin[1]
        return {"target": self.new_fraction, "new_tokens": new, "valid_tokens": total,
                "new_token_fraction": new / total if total else None}

    @property
    def loader(self) -> Optional[DataLoader]:
        return self._loader

    @property
    def sampler(self) -> Optional[DistributedChannelBucketSampler]:
        return self._sampler

    @property
    def dataset(self) -> Optional[ShardedEEGDataset]:
        return self._dataset

    # ------------------------------------------------------------------
    # generation cycling

    @staticmethod
    def _as_finite_float(value: Any) -> Optional[float]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def _read_producer_file(self, name: str) -> Optional[Dict[str, Any]]:
        try:
            data = json.loads((self.cache.root_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return dict(data) if isinstance(data, Mapping) else None

    def _producer_status(self) -> Dict[str, Any]:
        """Read producer status defensively, falling back across status files.

        Corrupt/partially-written JSON never raises or fails training.  In
        growing mode heartbeat/progress timeouts are non-fatal: they trigger a
        clean ``paused_for_data`` checkpoint so the supervisor can resume when
        the producer recovers, instead of a sticky terminal error checkpoint.
        Legacy non-growing streams keep the fail-loud ``error`` contract.
        """
        state: Optional[Dict[str, Any]] = None
        for name in ("producer_status.json", "producer_state.json"):
            state = self._read_producer_file(name)
            if state is not None:
                break
        if state is None:
            return {}
        state_name = str(state.get("state") or "")
        fatal_error = state.get("fatal_error")
        if (
            state_name in ("failed", "error")
            or fatal_error
            or (state.get("error") and not self.growing)
        ):
            detail = fatal_error or state.get("error") or state_name
            return {"action": "error", "reason": f"producer failed: {detail}"}
        if state.get("finished"):
            return {"action": "eof"}
        now = time.time()
        hb = self._as_finite_float(state.get("heartbeat_at"))
        progress = self._as_finite_float(state.get("last_progress_at"))
        if hb is not None and now - hb >= self.producer_heartbeat_timeout:
            if self.growing:
                return {
                    "action": "paused_for_data",
                    "reason": "producer heartbeat stale (non-fatal pause for supervisor)",
                }
            return {"action": "error", "reason": "producer heartbeat stale"}
        if (
            self.progress_timeout
            and progress is not None
            and now - progress >= self.progress_timeout
        ):
            if self.growing:
                return {
                    "action": "paused_for_data",
                    "reason": f"producer progress timeout ({state_name or 'running'}; non-fatal pause)",
                }
            return {
                "action": "error",
                "reason": f"producer progress timeout ({state.get('state')})",
            }
        return {}

    def _broadcast(self, decision: Optional[dict]) -> dict:
        if self.world_size == 1:
            return decision
        objects = [decision]
        torch.distributed.broadcast_object_list(objects, src=0)
        return objects[0]

    def _startup_decision(self) -> dict:
        published = (self.cache.root_dir / "view").exists()
        status = self._producer_status()
        if status.get("action") == "error" and self.growing:
            return status
        if self.growing and self._configured_panel and not self.cache.validation_panel_hash():
            if status.get("action") == "eof":
                return {"action": "error", "reason": "sealed EOF before validation panel was frozen"}
            return {}
        if self.growing and self.buffer["enabled"]:
            current = self.cache.current_generation
            ready = self.cache.ready_generations(current - 1 if published else -1)
            tokens = sum(ready.values())
            minimum = self.buffer["min_startup_generations"]
            target = self.buffer["startup_tokens"]
            if len(ready) < minimum or tokens < target:
                if status.get("action") == "eof":
                    if not ready or (target and not tokens):
                        return {"action": "error", "reason": "sealed EOF without usable training tokens"}
                    log.warning("sealed EOF: starting with %d generations, %d tokens", len(ready), tokens)
                else:
                    producer = self._read_producer_file("producer_status.json") or {}
                    if (len(ready) >= self.buffer["max_prefetch_ahead"] + int(published)
                            or tokens >= self.buffer["high_watermark_tokens"]
                            or producer.get("state") == "backpressure"):
                        return {"action": "error", "reason": (
                            f"unreachable startup buffer: {len(ready)}/{minimum} generations, "
                            f"{tokens}/{target} valid tokens; check max_prefetch_ahead and disk quota"
                        )}
                    return {}
        if published or (self.manages_cache and self.cache.try_advance(
                strict_determinism=self.strict_determinism and not self.growing) is not None):
            return {"action": "ready"}
        return {} if status.get("action") == "paused_for_data" else status

    def _await_view(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while True:
            result = None
            if self.manages_cache or self.world_size == 1:
                try:
                    result = self._startup_decision()
                    if not result and time.monotonic() >= deadline:
                        result = {"action": "timeout"}
                except Exception as exc:
                    result = {"action": "error", "reason": str(exc)}
            result = self._broadcast(result) or {}
            action = result.get("action")
            if action == "ready":
                return
            if action == "timeout":
                raise TimeoutError(f"no complete generation published within {self.startup_timeout}s")
            if action in ("error", "eof", "stop"):
                raise GenerationStarvationError(result.get("reason", "producer finished without a view"))
            if not self.growing and result:
                raise GenerationStarvationError(result.get("reason", "producer finished without a view"))
            # 5s, not 0.1s: a tighter loop makes non-zero ranks busy-spin inside
            # broadcast_object_list collectives — on MTT hardware that spins
            # the GPU at ~100% util for hours of starvation wait. Startup
            # timeouts are measured in tens of minutes; 5s poll latency is
            # noise against that budget.
            time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))

    def _final_decision(self):
        if self.exhausted:
            return {"action": "eof", "reason": "no eligible batches in final snapshot"}
        if self.eof_policy == "stop" or (
            self.eof_policy == "fixed_epochs" and self.final_cycles >= self.eof_epochs
        ):
            return {"action": "eof"}
        return {"action": "replay", "eof_replay": True, "replay_count": self._replay_count}

    def _set_final_cycles(self, cycles):
        self.final_cycles = cycles
        if cycles and self.eof_policy in ("freeze_snapshot", "fixed_epochs"):
            # These policies commit to full passes over a pinned snapshot.
            # Global trainer limits and exposure caps still apply.
            self.max_cycle_steps = self.max_cycle_tokens = None

    def _poll_cycle(self, waited: float) -> dict:
        """A single rank-zero poll; never sleep inside a collective."""
        if self._terminal_decision is not None:
            return dict(self._terminal_decision)
        if self.final_cycles and self.eof_policy in ("freeze_snapshot", "fixed_epochs"):
            return self._final_decision()
        if self._pinned_view_path is not None and self.generation < self.cache.current_generation:
            target = self.generation + 1
            path = self.cache.root_dir / f"view_gen{target}"
            if not path.is_dir():
                return {"action": "error", "reason": f"missing intermediate snapshot generation {target}"}
            self._idle_since = None
            return {"action": "advance", "generation": target, "view_override": str(path)}
        view = self.cache.try_advance()
        if view is not None:
            self._idle_since = None
            return {"action": "advance", "generation": self.cache.current_generation}
        status = self._producer_status()
        if status:
            # EOF may race the final metadata commit after try_advance.
            if status["action"] == "eof" and self.cache.try_advance() is not None:
                self._idle_since = None
                return {"action": "advance", "generation": self.cache.current_generation}
            if status["action"] == "eof":
                self._idle_since = None
                return self._final_decision()
            if status["action"] == "error":
                self._idle_since = None
                return status
            return status
        return self._starvation_decision(waited)

    def _starvation_decision(self, waited: float) -> dict:
        """Single starvation decision entry for both growing and legacy streams.

        Order after ``try_advance`` and producer-status handling: strict
        determinism -> configured policy ladder (replay / bounded_replay /
        wait / stop, with bounded_replay ``after_limit`` in wait/stop/pause).
        Growing mode only defaults to wait (elastic pause after
        ``pause_after_idle_seconds``) when no explicit ``starvation.policy`` was
        configured; an explicit policy always wins so bounded_replay works in
        growing mode too.  EOF still overrides starvation above.
        """
        if self.strict_determinism:
            raise GenerationStarvationError("strict determinism: no next generation available")
        policy = self.starvation_policy
        if self.growing and not self._starvation_policy_explicit:
            policy = "wait"
        if policy == "bounded_replay":
            if not self.exhausted and self._replay_count < self.starvation_max_replay:
                return {"action": "replay", "replay_count": self._replay_count + 1}
            policy = self.starvation_after_limit
        elif policy == "replay":
            if not self.exhausted:
                return {"action": "replay", "replay_count": self._replay_count + 1}
            policy = "wait"
        if policy == "stop":
            return {"action": "stop", "reason": f"generation {self.generation}: starvation or replay limit"}
        if policy == "pause":
            return {
                "action": "paused_for_data",
                "reason": f"generation {self.generation}: starvation after_limit pause",
                "generation": self.generation,
            }
        if self.growing:
            now = time.monotonic()
            if self._idle_since is None:
                self._idle_since = now
            elapsed = now - self._idle_since
            remaining = max(0.0, self.pause_after_idle_seconds - elapsed)
            wait_exceeded = False
            if self._starvation_max_wait_explicit:
                budget_left = self.max_starvation_wait_seconds - waited
                remaining = min(remaining, max(0.0, budget_left))
                wait_exceeded = budget_left <= 0
            if elapsed >= self.pause_after_idle_seconds or wait_exceeded:
                return {
                    "action": "paused_for_data",
                    "reason": (
                        f"growing stream idle for {elapsed:.1f}s with no complete "
                        f"generation beyond {self.generation}"
                    ),
                    "generation": self.generation,
                    "idle_seconds": round(elapsed, 3),
                }
            poll = float(self.starvation_poll_seconds or 1.0)
            return {"action": "wait", "seconds": max(0.01, min(poll, remaining, 30.0))}
        remaining = self.max_starvation_wait_seconds - waited
        if remaining <= 0:
            return {"action": "error", "reason": f"starvation wait exceeded {self.max_starvation_wait_seconds}s"}
        return {"action": "wait", "seconds": min(self.starvation_poll_seconds, remaining, 30.0)}

    def decide_cycle_end(self, global_step: int) -> Dict[str, Any]:
        """Decide locally for a single-process consumer."""
        return self.synchronized_decision(global_step, distributed=False)

    def synchronized_decision(self, global_step: int, *, distributed: bool = True) -> dict:
        start = time.monotonic()
        while True:
            decision = None
            if self.manages_cache or not distributed:
                waited = time.monotonic() - start
                try:
                    decision = self._poll_cycle(waited)
                except Exception as exc:
                    # Strict starvation and publication failures must reach
                    # every rank *before* any rank raises or checkpoints.
                    decision = {"action": "error", "reason": f"{type(exc).__name__}: {exc}"}
                decision.setdefault("generation", self.generation)
                decision.update(step=global_step, waited_seconds=round(waited, 3))
            if distributed:
                decision = self._broadcast(decision)
            if decision["action"] != "wait":
                return decision
            time.sleep(decision["seconds"])

    def apply_cycle_decision(self, decision: Mapping[str, Any], global_step: int) -> bool:
        """Apply a (possibly broadcast) cycle-end decision.  Every rank runs
        the same path so loader state, ledger and checkpoint coordinates
        cannot diverge.  Returns True iff the loader changed (an advance).
        Never raises for terminal states — the trainer checkpoints first and
        inspects :attr:`state` instead.
        """
        action = decision["action"]

        if action == "advance":
            self._paused_for_data = False
            target = int(decision["generation"])
            if target == self.generation and self._loader is not None:
                return False
            previous = self.generation
            self.generation = target
            self._mix_origin = None
            self.cycle = 0
            self.step_offset = 0
            self._replay_count = 0
            self.final_cycles = 0
            self._paused_for_data = False
            self.state = "training"
            event: Dict[str, Any] = {
                "event": "advance",
                "step": int(global_step),
                "from_generation": previous,
                "to_generation": self.generation,
            }
            if "waited_seconds" in decision:
                event["waited_seconds"] = decision["waited_seconds"]
            self._append_ledger(event)
            self.open(view_override=decision.get("view_override"))
            return True

        if action == "replay":
            self._replay_count = int(decision["replay_count"])
            self._paused_for_data = False
            self.cycle += 1
            self.step_offset = 0
            final = bool(decision.get("eof_replay"))
            if final:
                self._set_final_cycles(self.final_cycles + 1)
            self.state = "training" if final else "starved"
            self._append_ledger(
                {
                    "event": "final_cycle" if final else "replay",
                    "final_cycles": self.final_cycles,
                    "step": int(global_step),
                    "generation": self.generation,
                    "cycle": self.cycle,
                    "replay_count": self._replay_count if self.manages_cache else None,
                }
            )
            # Same generation, new cycle: the sampler plan depends on
            # (seed, epoch) so a fresh epoch index yields a fresh permutation
            # over the same pool.
            if self._sampler is not None:
                self._sampler.set_epoch(self.cycle)
                self._sampler.set_step_offset(0)
            return False

        if action == "paused_for_data":
            # Clean non-terminal pause: coordinates stay intact so the
            # checkpoint resumes exactly when new data arrives.
            self._paused_for_data = True
            self._idle_since = None
            self._append_ledger(
                {
                    "event": "paused_for_data",
                    "step": int(global_step),
                    "generation": self.generation,
                    "cycle": self.cycle,
                    "reason": decision.get("reason"),
                    "waited_seconds": decision.get("waited_seconds"),
                }
            )
            return False

        # Terminal states — eof / stop / error.  Sticky on every rank; an
        # already-terminal consumer applying the same decision again is a
        # no-op rather than a second ledger row.
        already_terminal = self.state in ("eof", "error", "stop")
        self.state = action if action in ("eof", "error") else "stop"
        self._terminal_decision = dict(decision)
        if not already_terminal:
            self._append_ledger(
                {
                    "event": f"stream_{action}",
                    "step": int(global_step),
                    "generation": self.generation,
                    "reason": decision.get("reason"),
                    "waited_seconds": decision.get("waited_seconds"),
                }
            )
        return False

    def cycle_end(self, global_step: int) -> bool:
        """Single-process convenience: decide + apply.  Under distributed
        training the trainer must instead broadcast :meth:`decide_cycle_end`'s
        result from the deciding rank and run :meth:`apply_cycle_decision` on
        every rank.  Raises :class:`GenerationStarvationError` for terminal
        stop/error decisions — single-process runs have no checkpoint
        coordination to preserve, and the exception is the honest halt.
        """
        if self.manages_cache:
            decision = self.decide_cycle_end(global_step)
        else:
            # Non-managing ranks follow the cache state mutated by rank 0.
            current = self.cache.current_generation
            if current != self.generation:
                decision = {"action": "advance", "generation": current}
            elif self.state in ("eof", "error", "stop"):
                decision = dict(self._terminal_decision or {"action": self.state})
            else:
                self.cycle += 1
                self.step_offset = 0
                self._append_ledger(
                    {
                        "event": "cycle_end",
                        "step": int(global_step),
                        "generation": self.generation,
                        "cycle": self.cycle,
                    }
                )
                if self._sampler is not None:
                    self._sampler.set_epoch(self.cycle)
                    self._sampler.set_step_offset(0)
                return False
        changed = self.apply_cycle_decision(decision, global_step)
        if decision["action"] in ("stop", "error"):
            raise GenerationStarvationError(
                decision.get("reason") or f"stream terminal state: {decision['action']}"
            )
        return changed

    def status_snapshot(self) -> Dict[str, Any]:
        """Flat runtime status for logging (never raises)."""
        out: Dict[str, Any] = {
            "generation": int(self.generation),
            "cycle": int(self.cycle),
            "step_offset": int(self.step_offset),
            "state": str(self.state),
            "growing": bool(self.growing),
        }
        if self._idle_since is not None:
            out["idle_seconds"] = max(0.0, time.monotonic() - self._idle_since)
        try:
            out["cache_usage_bytes"] = int(self.cache.usage_bytes())
            out["cache_quota_bytes"] = int(self.cache.quota_bytes)
            out["cache_fill_fraction"] = (
                out["cache_usage_bytes"] / out["cache_quota_bytes"]
                if out["cache_quota_bytes"] else 0.0
            )
        except (OSError, sqlite3.Error):
            log.warning("cache usage unavailable", exc_info=True)
        try:
            ready = self.cache.ready_generations(self.generation)
            ready_tokens = sum(ready.values())
            out["ready_buffer_tokens"] = ready_tokens
            out["ready_buffer_generations"] = len(ready)
            out["trainer_consumed_valid_tokens_per_second"] = self._last_consumption_rate
            out["fresh_valid_tokens_per_second"] = self._last_fresh_rate
            out["repeat_valid_tokens_per_second"] = max(0.0, self._last_consumption_rate - self._last_fresh_rate)
            if self.buffer["enabled"]:
                out["buffer_remaining_seconds"] = ready_tokens / self.buffer["reference_tokens_per_second"]
            if self._last_consumption_rate > 0:
                out["consumed_valid_tokens_per_second"] = float(self._last_consumption_rate)
                out["buffer_remaining_seconds"] = float(ready_tokens) / self._last_consumption_rate
        except (ValueError, TypeError, sqlite3.Error):
            log.warning("stream buffer status unavailable", exc_info=True)
        metrics = {}
        for name in ("producer_state.json", "producer_status.json"):
            st = self._read_producer_file(name)
            if st is None:
                continue
            hb = self._as_finite_float(st.get("heartbeat_at"))
            if hb is not None:
                out["producer_heartbeat_age_seconds"] = max(0.0, time.time() - hb)
            if "finished" in st:
                out["producer_finished"] = float(bool(st["finished"]))
            for key, value in st.items():
                if key.startswith("next_") or key in (
                    "qc_accepted_windows", "admitted_bytes_total", "bytes_received",
                    "producer_admitted_valid_tokens_per_second",
                ):
                    metrics[key] = value
            for field in ("growing_metrics", "metrics"):
                if isinstance(st.get(field), Mapping):
                    metrics.update(st[field])
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if key.startswith("catalog_"):
                out[f"catalog/{key[len('catalog_'):]}"] = float(value)
            elif key.startswith("next_") or key in (
                "qc_accepted_windows", "admitted_bytes_total", "bytes_received",
            ):
                out[f"stream/{key}"] = float(value)
            else:
                out[f"growth/{key}"] = float(value)
            if key == "producer_admitted_valid_tokens_per_second":
                out[key] = float(value)
        return out

    # ------------------------------------------------------------------
    # checkpointing

    def state_dict(self) -> Dict[str, Any]:
        return {
            "generation": int(self.generation),
            "validation_panel_sha256": self._dataset.meta.get("validation_panel_sha256") if self._dataset is not None else None,
            "cycle": int(self.cycle),
            "step_offset": int(self.step_offset),
            "seed": int(self.seed),
            "strict_determinism": bool(self.strict_determinism),
            # P0-5: replay exposure and stream state must survive checkpoints —
            # the bounded-replay ladder and terminal-state stickiness are
            # usage accounting, not ephemera.
            "replay_count": int(self._replay_count),
            "final_cycles": self.final_cycles,
            "mix_origin": self._mix_origin,
            "plan_token_debt": self._plan_debt,
            "stream_state": str(self.state),
            "paused_for_data": bool(self._paused_for_data),
            "growing": bool(self.growing),
        }

    def pin_checkpoint_snapshot(self, global_step: int, *, pin_id: str, owner: str) -> Dict[str, Any]:
        """Prepare a single immutable pin before publishing its checkpoint."""
        if not self.pin_checkpoint_generation or not self.manages_cache or self._view is None:
            raise StreamStateError("only the cache manager can pin an open snapshot")
        return self.cache.pin_snapshot(
            self.generation, pin_id=pin_id, source_view=self._view,
            reason=owner, checkpoint_step=global_step,
        )

    def resume_view(self, state: Mapping[str, Any], step: int) -> Optional[Path]:
        """Validate lineage before constructing either train or validation loaders."""
        panel = self.cache.validation_panel_hash()
        if panel != state.get("validation_panel_sha256"):
            raise StreamStateError("checkpoint validation panel SHA-256 mismatch")
        if not self.pin_checkpoint_generation:
            return None
        generation = int(state["generation"])
        pin_id = state.get("snapshot_pin_id", "checkpoint")
        pin = self.cache.get_snapshot_pin(pin_id)
        if (pin and pin["generation"] == generation and pin["checkpoint_step"] == step
                and state.get("checkpoint_step", step) == step
                and state.get("snapshot_generation", generation) == generation):
            path = Path(pin["path"])
            meta_file = path / "build_meta.json"
            if meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
                if (meta["generation"] != generation or meta.get("validation_panel_sha256") != panel
                        or (pin_id != "checkpoint" and digest != state.get("snapshot_sha256"))):
                    raise StreamStateError("checkpoint snapshot SHA-256 or generation mismatch")
                for key in ("shard_index", "recordings", "splits"):
                    if _sha256_file(path / meta[key + "_file"]) != meta[key + "_sha256"]:
                        raise StreamStateError(f"checkpoint snapshot {key} SHA-256 mismatch")
                return path.resolve()
        if self.exact_resume:
            raise StreamStateError(
                f"recovery.exact_resume requires a durable snapshot pin for "
                f"checkpoint generation {generation} at step {step}"
            )
        return None

    def load_state_dict(self, state: Mapping[str, Any], *, global_step: int = 0) -> None:
        """Restore stream coordinates, reconciling with the monotonic cache.

        With ``recovery.pin_checkpoint_generation`` a matching durable pin
        resumes the exact immutable snapshot (generation, cycle, step_offset)
        even if the live cache has moved on.  Without a matching pin, default
        policy advances to a newly completed generation (when the cache
        pointer is still at the checkpoint generation) and records a
        ``generation_jump``; ``strict_determinism`` or ``recovery.exact_resume``
        raises instead.
        """
        generation = int(state["generation"])
        self.cycle = int(state.get("cycle", 0))
        self.step_offset = int(state.get("step_offset", 0))
        self._replay_count = int(state.get("replay_count", 0))
        self._mix_origin = state.get("mix_origin")
        self._plan_debt = float(state.get("plan_token_debt", 0.0))
        restored_state = str(state.get("stream_state", "training"))
        self._paused_for_data = False
        self._pinned_view_path = None
        self._idle_since = None
        cache_generation = self.cache.current_generation
        self._set_final_cycles(int(state.get("final_cycles", 0)))
        frozen_final = bool(self.final_cycles and self.eof_policy in ("freeze_snapshot", "fixed_epochs"))
        pin_path = self.resume_view(state, global_step)
        if pin_path is None and cache_generation != generation and (
            frozen_final or restored_state in ("error", "stop", "eof")
        ):
            raise StreamStateError("recovery or frozen snapshot requires the same generation")
        self._terminal_decision = None
        recovered = None
        if restored_state in ("eof", "error", "stop"):
            if self.recover_terminal and restored_state == "error":
                # An operator explicitly declares the failure repaired; the
                # data lineage check below still guards the generation.
                recovered = restored_state
                self.state = "training"
                self._terminal_decision = None
            else:
                # Terminal states are sticky by default: the data is gone or
                # the producer is dead, and silent replay would falsify the
                # exposure accounting the checkpoint preserved.
                self.state = restored_state
                self._terminal_decision = {"action": restored_state}
        else:
            self.state = (
                "training"
                if restored_state in ("training", "paused_for_data")
                else "starved"
            )

        non_terminal = self.state not in ("eof", "error", "stop")
        if pin_path is not None:
            if self._view != pin_path:
                self.open(view_override=pin_path)
            else:
                self._pinned_view_path = pin_path
                self._sampler.set_epoch(self.cycle)
                self._sampler.set_step_offset(self.step_offset)
            self._append_ledger({
                "event": "resume", "step": int(global_step), "generation": self.generation,
                "cycle": self.cycle, "step_offset": self.step_offset,
                "recovered_terminal": recovered, "pinned_snapshot": str(pin_path),
            })
            return
        if non_terminal and not frozen_final:
            # Resume immediate advance: when paused, the consumer is the only
            # process that advances the cache pointer, so a checkpoint at the
            # current pointer with newer complete generations already admitted
            # would otherwise re-train the stale generation for a whole cycle.
            was_paused = bool(state.get("paused_for_data")) or restored_state == "paused_for_data"
            if (
                was_paused
                and self.manages_cache
                and not self.strict_determinism
                and cache_generation == generation
                and self.cache.next_complete_generation() is not None
            ):
                self.cache.try_advance(strict_determinism=False)
                log.info("resume advanced cache from generation %d to %d before opening loader",
                         generation, self.cache.current_generation)

        if self.world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        cache_generation = self.cache.current_generation

        if cache_generation > generation:
            message = (
                f"cache is at generation {cache_generation} but the checkpoint "
                f"consumes generation {generation} mid-cycle: exact resumption "
                "is impossible because retired generations cannot be revisited"
            )
            if self.strict_determinism:
                raise StreamStateError(message)
            lost_step_offset = self.step_offset
            lost_cycle = self.cycle
            self.generation = cache_generation
            self._mix_origin = None
            self.cycle = 0
            self._replay_count = 0
            self.final_cycles = 0
            self.state = "training"
            self._terminal_decision = None
            self.step_offset = 0
            self._append_ledger(
                {
                    "event": "generation_jump",
                    "step": int(global_step),
                    "from_generation": generation,
                    "to_generation": cache_generation,
                    "lost_step_offset": lost_step_offset,
                    "lost_cycle": lost_cycle,
                }
            )
            log.warning("%s; restarting cycle at generation %d", message, cache_generation)
        elif cache_generation == generation:
            self.generation = generation
        else:
            # Cache behind the checkpoint: the producer/cache directory was
            # reset or the wrong cache was attached.  Never silent — the data
            # lineage would be wrong.
            raise StreamStateError(
                f"cache is at generation {cache_generation}, behind the "
                f"checkpointed generation {generation}: wrong cache directory "
                "or reset producer state"
            )

        self._append_ledger(
            {
                "event": "resume",
                "step": int(global_step),
                "generation": self.generation,
                "cycle": self.cycle,
                "step_offset": self.step_offset,
                "recovered_terminal": recovered,
            }
        )
        self.open(resuming=True)

    def checkpoint_row(self, global_step: int) -> Dict[str, Any]:
        """Ledger payload recorded alongside every trainer checkpoint."""
        row = {
            "event": "checkpoint",
            "step": int(global_step),
            "generation": self.generation,
            "cycle": self.cycle,
            "step_offset": self.step_offset,
        }
        self._append_ledger(row)
        return row
