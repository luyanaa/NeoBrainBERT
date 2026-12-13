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

import json
import logging
from collections.abc import Mapping
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .cache import GenerationStarvationError, ShardCache
from .data import EEGCollator
from .shards import DistributedChannelBucketSampler, ShardedEEGDataset

log = logging.getLogger(__name__)

__all__ = ["StreamConsumer", "StreamStateError"]


class StreamStateError(RuntimeError):
    """Checkpointed stream state contradicts the (monotonic) cache."""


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
        self.starvation_policy = str(stv.get("policy", "replay"))
        if self.starvation_policy not in ("replay", "bounded_replay", "wait", "stop"):
            raise ValueError(f"unknown starvation policy {self.starvation_policy!r}")
        self.starvation_max_replay = int(stv.get("max_replay_cycles", 3))
        self.starvation_after_limit = str(stv.get("after_limit", "wait"))
        if self.starvation_after_limit not in ("wait", "stop"):
            raise ValueError("starvation after_limit must be 'wait' or 'stop'")
        self.starvation_poll_seconds = float(stv.get("poll_seconds", 30.0))
        self._replay_count = 0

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

    def _append_ledger(self, event: Dict[str, Any]) -> None:
        if not self.manages_cache:
            # Ledger is single-writer: non-managing ranks rebuild loaders but
            # never mutate the cache or the lineage record.
            return
        event.setdefault("time", time.time())
        event.setdefault("generation", self.generation)
        event.setdefault("cycle", self.cycle)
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
            verify=False,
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
            drop_last=cfg.drop_last,
            allowed_buckets=cfg.allowed_buckets,
        )

    def _build_loader(self, dataset, sampler) -> DataLoader:
        cfg = self.data_cfg
        pin_memory = (
            torch.cuda.is_available() if cfg.pin_memory is None else bool(cfg.pin_memory)
        )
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

    def open(self) -> DataLoader:
        """Build (or rebuild) the train loader over the current generation view.

        Called once before training starts and internally after every
        advancement.  On the first call no view exists yet: the managing rank
        advances the cache to the first complete generation (polling while the
        producer fills validation + generation 0); non-managing ranks wait for
        the view symlink the managing rank publishes.  Returns the loader; the
        same object identity is NOT stable across advances.
        """
        view = self.cache.root_dir / "view"
        if not view.exists():
            deadline = time.monotonic() + self.startup_timeout
            while not view.exists():
                if self.manages_cache:
                    published = self.cache.try_advance(
                        strict_determinism=self.strict_determinism
                    )
                    if published is not None:
                        view = published
                        break
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"no complete generation published within "
                        f"{self.startup_timeout}s: is the producer running?"
                    )
                time.sleep(0.1)
        self.generation = self.cache.current_generation
        self._view = view
        self._dataset = self._build_dataset(view)
        self._sampler = self._build_sampler(self._dataset)
        self._sampler.set_epoch(self.cycle)
        self._sampler.set_step_offset(self.step_offset)
        self._loader = self._build_loader(self._dataset, self._sampler)
        return self._loader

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

    def cycle_end(self, global_step: int) -> bool:
        """Handle the end of one sampling cycle.  Returns True if the loader changed.

        Tries to advance to the next complete generation.  On starvation the
        default policy replays the current generation with a fresh plan; with
        ``strict_determinism`` a :class:`GenerationStarvationError` propagates
        (training must halt rather than silently duplicate data).
        """
        advanced_to: Optional[int] = None
        if self.manages_cache:
            view = self.cache.try_advance(strict_determinism=self.strict_determinism)
            advanced_to = self.cache.current_generation if view is not None else None
        else:
            # Non-managing ranks follow the cache state mutated by rank 0.
            current = self.cache.current_generation
            if current != self.generation:
                advanced_to = current

        if advanced_to is None and self.manages_cache:
            # Starvation policy.  strict_determinism already raised inside
            # try_advance; what remains is the configurable ladder.
            self._replay_count += 1
            if self.starvation_policy == "stop":
                raise GenerationStarvationError(
                    f"generation {self.generation}: starvation policy 'stop' — "
                    "checkpoint and halt instead of replaying data"
                )
            if self.starvation_policy == "wait" or (
                self.starvation_policy == "bounded_replay"
                and self._replay_count > self.starvation_max_replay
            ):
                after = self.starvation_after_limit if self.starvation_policy == "bounded_replay" else "wait"
                if after == "stop":
                    raise GenerationStarvationError(
                        f"generation {self.generation}: replay limit "
                        f"{self.starvation_max_replay} exceeded — halting per policy"
                    )
                # Wait: block-poll for the next complete generation.  This is
                # the correct behavior whenever the producer is merely slow —
                # replay would silently inflate sample exposures.
                waited = 0.0
                while advanced_to is None:
                    view = self.cache.try_advance(strict_determinism=False)
                    if view is not None:
                        advanced_to = self.cache.current_generation
                        self._append_ledger(
                            {
                                "event": "starvation_wait",
                                "step": int(global_step),
                                "generation": self.generation,
                                "waited_seconds": round(waited, 3),
                            }
                        )
                        break
                    time.sleep(self.starvation_poll_seconds)
                    waited += self.starvation_poll_seconds

        self.cycle += 1
        self.step_offset = 0
        if advanced_to is not None and advanced_to != self.generation:
            previous = self.generation
            self.generation = int(advanced_to)
            self.cycle = 0
            self._replay_count = 0
            self._append_ledger(
                {
                    "event": "advance",
                    "step": int(global_step),
                    "from_generation": previous,
                    "to_generation": self.generation,
                }
            )
            self.open()
            return True

        self._append_ledger(
            {
                "event": "replay" if self.manages_cache else "cycle_end",
                "step": int(global_step),
                "generation": self.generation,
                "cycle": self.cycle,
            }
        )
        # Same generation, new cycle: the sampler plan depends on (seed, epoch)
        # so a fresh epoch index yields a fresh permutation over the same pool.
        if self._sampler is not None:
            self._sampler.set_epoch(self.cycle)
            self._sampler.set_step_offset(0)
        return False

    # ------------------------------------------------------------------
    # checkpointing

    def state_dict(self) -> Dict[str, Any]:
        return {
            "generation": int(self.generation),
            "cycle": int(self.cycle),
            "step_offset": int(self.step_offset),
            "seed": int(self.seed),
            "strict_determinism": bool(self.strict_determinism),
        }

    def load_state_dict(self, state: Mapping[str, Any], *, global_step: int = 0) -> None:
        """Restore stream coordinates, reconciling with the monotonic cache.

        If the cache has already advanced beyond the checkpointed generation,
        exact within-cycle resumption is impossible — the generations that the
        remaining batches of that cycle would have consumed are retired.
        """
        generation = int(state["generation"])
        self.cycle = int(state.get("cycle", 0))
        self.step_offset = int(state.get("step_offset", 0))
        cache_generation = self.cache.current_generation

        if cache_generation > generation:
            message = (
                f"cache is at generation {cache_generation} but the checkpoint "
                f"consumes generation {generation} mid-cycle: exact resumption "
                "is impossible because retired generations cannot be revisited"
            )
            if self.strict_determinism:
                raise StreamStateError(message)
            self._append_ledger(
                {
                    "event": "generation_jump",
                    "step": int(global_step),
                    "from_generation": generation,
                    "to_generation": cache_generation,
                    "lost_step_offset": self.step_offset,
                    "lost_cycle": self.cycle,
                }
            )
            log.warning("%s; restarting cycle at generation %d", message, cache_generation)
            self.generation = cache_generation
            self.cycle = 0
            self.step_offset = 0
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
            }
        )
        self.open()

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
