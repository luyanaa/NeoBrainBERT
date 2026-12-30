"""Layer 3 online pretraining pipeline: config -> sharded loaders -> EEGTrainer.

Bridges the Layer 2 sharded corpus (:mod:`neobert.eeg.shards`) to
:class:`neobert.eeg.trainer.EEGTrainer` under single-node 1-8 GPU DeepSpeed
ZeRO-2, DDP, MPS, or CPU:

- Parses the ``data:`` configuration block into :class:`EEGDataConfig`.
- Verifies manifest SHA-256 integrity on rank 0 before launching workers.
- Constructs synchronized channel-bucket training and validation DataLoaders
  with online augmentations applied strictly to the training split.
- Orchestrates end-to-end pretraining via :func:`run_pretraining`.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
import torch
from torch.utils.data import DataLoader

from .data import EEGAugment, EEGCollator, resolve_pin_memory
from .shards import (
    DistributedChannelBucketSampler,
    ShardedEEGDataset,
    verify_shard_corpus,
)
from .trainer import EEGTrainer, build_trainer, config_fingerprint

__all__ = [
    "EEGDataConfig",
    "build_pretrain_dataloaders",
    "build_val_loader",
    "run_pretraining",
]


def _default_bucket_batch_sizes() -> Dict[int, int]:
    return {0: 16, 1: 12, 2: 8, 3: 4}


@dataclass
class EEGDataConfig:
    """Online data loading and augmentation config for Layer 3 pretraining."""

    corpus_dir: str
    patch_samples: int = 32
    patch_stride: int = 32
    normalization: str = "robust"
    clamp: Optional[float] = 10.0
    asinh: bool = False
    bucket_batch_sizes: Dict[int, int] = field(
        default_factory=_default_bucket_batch_sizes
    )
    val_batch_size: int = 8
    max_windows_per_subject: Optional[int] = 1440
    # Per-subject budget expressed in EEG hours.  Takes precedence over
    # ``max_windows_per_subject`` because the window count is geometry
    # dependent: 1440 windows is 2 h at a 5 s window but 6 h at a 15 s window,
    # so an unqualified window cap silently changes the sampling distribution
    # whenever the window length moves.
    max_hours_per_subject: Optional[float] = None
    dataset_alpha: float = 0.6
    subject_alpha: float = 1.0
    # Per-channel-bucket share of the epoch's valid tokens.  Unset keeps the
    # historical scheduler, where each bucket contributes one pass of batches
    # so token shares follow pool sizes rather than an explicit mixture.
    # Keys are bucket ids 0..3; buckets absent from a snapshot are renormalised
    # away, so a rolling generation that loses a bucket does not fail the run.
    bucket_token_shares: Optional[Dict[int, float]] = None
    # Multiplier on a bucket's one-pass batch count when its target share
    # needs more data than the bucket holds. 1.0 never recycles a batch.
    bucket_token_repeat: float = 1.0
    allowed_buckets: Optional[Tuple[int, ...]] = None
    drop_last: bool = True
    num_workers: int = 4
    pin_memory: Optional[bool] = None
    prefetch_factor: int = 2
    # Decompression-block LRU bounds per Dataset instance.  Worker processes
    # hold independent caches, so the true RAM budget scales with
    # num_workers x world_size x cache bytes — must be explicit for 8-GPU
    # capacity planning.
    block_cache_bytes: int = 512 * 1024 * 1024
    block_cache_capacity: int = 256
    verify_manifest: bool = True
    coord_jitter_std: float = 0.0
    channel_dropout: float = 0.0
    scale_jitter: float = 0.0
    sign_flip_prob: float = 0.0
    # Deterministic augmentation seeding.  None keeps legacy global-RNG
    # behaviour (fine for throwaway experiments); an int makes every
    # augmentation draw a pure function of (seed, epoch, window_uid) —
    # invariant across worker count and resume.  Streaming pretraining
    # should always set it; run_pretraining defaults it to trainer.seed.
    augment_seed: Optional[int] = None
    # Optional sampling seed decoupling data order from trainer.seed (used
    # by controlled multi-seed ablations).  None falls back to trainer.seed.
    data_seed: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.corpus_dir:
            raise ValueError("corpus_dir must be a non-empty path")
        if isinstance(self.bucket_batch_sizes, int):
            self.bucket_batch_sizes = {
                b: int(self.bucket_batch_sizes) for b in range(4)
            }
        else:
            raw = {int(k): int(v) for k, v in dict(self.bucket_batch_sizes).items()}
            self.bucket_batch_sizes = {b: int(raw.get(b, 8)) for b in range(4)}
        if self.allowed_buckets is not None:
            self.allowed_buckets = tuple(int(b) for b in self.allowed_buckets)
        if self.val_batch_size < 1:
            raise ValueError("val_batch_size must be >= 1")
        if self.max_hours_per_subject is not None and self.max_hours_per_subject <= 0:
            raise ValueError("max_hours_per_subject must be positive or None")
        if self.block_cache_bytes < 1:
            raise ValueError("block_cache_bytes must be >= 1")
        if self.block_cache_capacity < 1:
            raise ValueError("block_cache_capacity must be >= 1")
        if self.subject_alpha < 0.0:
            raise ValueError("subject_alpha must be >= 0")
        if self.bucket_token_shares is not None:
            shares = {
                int(k): float(v) for k, v in dict(self.bucket_token_shares).items()
            }
            if any(k not in (0, 1, 2, 3) for k in shares):
                raise ValueError("bucket_token_shares keys must be bucket ids 0..3")
            if any(not math.isfinite(v) or v < 0.0 for v in shares.values()):
                raise ValueError("bucket_token_shares values must be finite and >= 0")
            if sum(shares.values()) <= 0.0:
                raise ValueError("bucket_token_shares must have a positive total")
            self.bucket_token_shares = shares
        if self.bucket_token_repeat < 1.0:
            raise ValueError("bucket_token_repeat must be >= 1.0")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "EEGDataConfig":
        raw = dict(cfg)
        aug = raw.pop("augment", None)
        if isinstance(aug, Mapping):
            for key in (
                "coord_jitter_std",
                "channel_dropout",
                "scale_jitter",
                "sign_flip_prob",
            ):
                if key in aug and key not in raw:
                    raw[key] = aug[key]
        return cls(**raw)

    def build_augment(self) -> Optional[EEGAugment]:
        if (
            self.coord_jitter_std > 0.0
            or self.channel_dropout > 0.0
            or self.scale_jitter > 0.0
            or self.sign_flip_prob > 0.0
        ):
            return EEGAugment(
                coord_jitter_std=self.coord_jitter_std,
                channel_dropout=self.channel_dropout,
                scale_jitter=self.scale_jitter,
                sign_flip_prob=self.sign_flip_prob,
            )
        return None


def _resolve_subject_cap(
    cfg: EEGDataConfig, dataset: ShardedEEGDataset
) -> Optional[int]:
    """Turn the configured per-subject budget into a window count.

    ``max_hours_per_subject`` is the geometry-independent knob and wins when
    both are set; ``max_windows_per_subject`` is the legacy escape hatch.
    """
    if cfg.max_hours_per_subject is None:
        return cfg.max_windows_per_subject
    window_seconds = float(dataset.window_samples) / float(dataset.sfreq)
    if window_seconds <= 0:
        raise ValueError("cannot resolve max_hours_per_subject: corpus has no window length")
    return max(1, int(round(cfg.max_hours_per_subject * 3600.0 / window_seconds)))


def build_pretrain_dataloaders(
    data_cfg: EEGDataConfig | Mapping[str, Any],
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build synchronized bucketed ``(train_loader, val_loader)`` from Layer 2 shards.

    Validation receives no augmentation, no per-subject capping, and
    ``dataset_alpha = 1.0`` so validation metrics reflect the true held-out
    subject distribution. Returns ``val_loader = None`` if the corpus has no
    ``val`` rows.
    """
    cfg = (
        data_cfg
        if isinstance(data_cfg, EEGDataConfig)
        else EEGDataConfig.from_mapping(data_cfg)
    )
    if cfg.verify_manifest and rank == 0:
        verify_shard_corpus(cfg.corpus_dir)

    pin_memory = resolve_pin_memory(cfg.pin_memory)
    train_dataset = ShardedEEGDataset(
        root_dir=cfg.corpus_dir,
        split="train",
        patch_samples=cfg.patch_samples,
        patch_stride=cfg.patch_stride,
        normalization=cfg.normalization,
        clamp=cfg.clamp,
        asinh=cfg.asinh,
        augment=cfg.build_augment(),
        # Same fallback as run_pretraining: per-sample augmentation and the
        # valid-token costing behind dataset_alpha both need a stable seed.
        augment_seed=seed if cfg.augment_seed is None else cfg.augment_seed,
        verify=False,
        block_cache_bytes=cfg.block_cache_bytes,
        block_cache_capacity=cfg.block_cache_capacity,
    )
    train_sampler = DistributedChannelBucketSampler(
        dataset=train_dataset,
        bucket_batch_sizes=cfg.bucket_batch_sizes,
        world_size=world_size,
        rank=rank,
        seed=seed,
        max_windows_per_subject=_resolve_subject_cap(cfg, train_dataset),
        dataset_alpha=cfg.dataset_alpha,
        subject_alpha=cfg.subject_alpha,
        bucket_token_shares=cfg.bucket_token_shares,
        bucket_token_repeat=cfg.bucket_token_repeat,
        drop_last=cfg.drop_last,
        allowed_buckets=cfg.allowed_buckets,
    )
    train_kwargs: Dict[str, Any] = {
        "batch_sampler": train_sampler,
        "collate_fn": EEGCollator(),
        "num_workers": cfg.num_workers,
        "persistent_workers": cfg.num_workers > 0,
        "pin_memory": pin_memory,
    }
    if cfg.num_workers > 0:
        train_kwargs["prefetch_factor"] = cfg.prefetch_factor
    train_loader = DataLoader(train_dataset, **train_kwargs)

    val_loader = build_val_loader(
        cfg, cfg.corpus_dir, world_size=world_size, rank=rank, seed=seed
    )
    return train_loader, val_loader


def build_val_loader(
    cfg: EEGDataConfig,
    corpus_dir,
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
) -> Optional[DataLoader]:
    """Build the augmentation-free validation loader over ``corpus_dir``.

    Shared by the static pipeline and the streaming consumer: validation
    data is generation-independent (val shards are pinned in the cache), so
    one loader built over the current view serves the whole run.
    """
    pin_memory = resolve_pin_memory(cfg.pin_memory)
    val_dataset = ShardedEEGDataset(
        root_dir=corpus_dir,
        split="val",
        patch_samples=cfg.patch_samples,
        patch_stride=cfg.patch_stride,
        normalization=cfg.normalization,
        clamp=cfg.clamp,
        asinh=cfg.asinh,
        augment=None,
        verify=False,
        block_cache_bytes=cfg.block_cache_bytes,
        block_cache_capacity=cfg.block_cache_capacity,
    )
    if len(val_dataset) == 0:
        return None

    val_sampler = DistributedChannelBucketSampler(
        dataset=val_dataset,
        bucket_batch_sizes=cfg.val_batch_size,
        world_size=world_size,
        rank=rank,
        seed=seed,
        max_windows_per_subject=None,
        dataset_alpha=1.0,
        drop_last=False,
        allowed_buckets=cfg.allowed_buckets,
    )
    val_kwargs: Dict[str, Any] = {
        "batch_sampler": val_sampler,
        "collate_fn": EEGCollator(),
        "num_workers": cfg.num_workers,
        "persistent_workers": cfg.num_workers > 0,
        "pin_memory": pin_memory,
    }
    if cfg.num_workers > 0:
        val_kwargs["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(val_dataset, **val_kwargs)


def _get_section(cfg: Any, key: str) -> Mapping[str, Any]:
    if isinstance(cfg, Mapping):
        return cfg[key]
    return getattr(cfg, key)



def run_pretraining(
    cfg: Any,
    accelerator: Optional[Accelerator] = None,
    initial_state_hook: Optional[Any] = None,
) -> EEGTrainer:
    """End-to-end Layer 2 -> Layer 3 pretraining entry point."""
    trainer_cfg = dict(_get_section(cfg, "trainer"))
    data_cfg = EEGDataConfig.from_mapping(_get_section(cfg, "data"))

    if accelerator is None:
        output_dir = trainer_cfg.get("output_dir", "logs/eeg")
        requested_precision = trainer_cfg.get("mixed_precision", "no")
        if (
            str(requested_precision).lower() == "fp16"
            and torch.backends.mps.is_available()
            and not torch.cuda.is_available()
        ):
            requested_precision = "no"
        project_config = ProjectConfiguration(
            output_dir,
            automatic_checkpoint_naming=True,
            total_limit=trainer_cfg.get("max_checkpoints", 3),
        )
        accelerator = Accelerator(
            gradient_accumulation_steps=trainer_cfg.get(
                "gradient_accumulation_steps", 1
            ),
            mixed_precision=requested_precision,
            log_with=trainer_cfg.get("log_with"),
            step_scheduler_with_optimizer=False,
            project_config=project_config,
        )

    seed = int(trainer_cfg.get("seed", 0))
    sampling_seed = seed if data_cfg.data_seed is None else int(data_cfg.data_seed)
    if data_cfg.augment_seed is None:
        data_cfg.augment_seed = seed

    # Seed the global RNG before any model construction or sampling so both
    # weight initialisation and dropout masks are reproducible across reruns
    # and across checkpoint/resume boundaries.  Checkpointed random_states
    # still override this on resume; the per-rank offset keeps stochastic
    # streams diverse across ranks while staying deterministic per rank.
    torch.manual_seed(seed + accelerator.process_index)
    stream_cfg = None
    try:
        stream_cfg = _get_section(cfg, "stream")
    except (KeyError, AttributeError):
        stream_cfg = None

    stream_consumer = None
    resume_root = None
    if stream_cfg is not None:
        # Streaming mode: the train loader is rebuilt per generation from the
        # rolling cache view; validation is generation-independent and built
        # once over the initial view.
        from .cache import ShardCache
        from .streaming import StreamConsumer

        output_dir = trainer_cfg.get("output_dir", "logs/eeg")
        cache = ShardCache(
            root_dir=stream_cfg["cache_dir"],
            quota_bytes=int(stream_cfg["quota_bytes"]),
            verify_hashes=bool(stream_cfg.get("verify_hashes", True)),
            install_mode=str(stream_cfg.get("install_mode", "copy")),
            append_only=bool(stream_cfg.get("append_only", False)),
            disk_reserve_bytes=int(stream_cfg.get("disk_reserve_bytes", 256 * 1024**2)),
            physical_high_watermark=stream_cfg.get("physical_high_watermark"),
            physical_low_watermark=stream_cfg.get("physical_low_watermark"),
        )
        from . import checkpoint
        from .stream_config import resolve_growing_config, resolve_token_buffer_config

        growing = resolve_growing_config(stream_cfg)
        buffer = resolve_token_buffer_config(stream_cfg)
        raw_buffer = stream_cfg.get("buffer")
        if buffer["enabled"] and isinstance(raw_buffer, Mapping):
            for field in ("patch_samples", "patch_stride"):
                if field in raw_buffer and int(raw_buffer[field]) != getattr(data_cfg, field):
                    raise ValueError(f"stream.buffer.{field} differs from trainer patch geometry")
        stream_consumer = StreamConsumer(
            cache,
            data_cfg,
            ledger_path=os.path.join(output_dir, "stream_ledger.jsonl"),
            world_size=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=sampling_seed,
            strict_determinism=bool(stream_cfg.get("strict_determinism", False)),
            manages_cache=accelerator.is_main_process,
            startup_timeout=float(stream_cfg.get("startup_timeout_seconds", 600.0)),
            starvation=stream_cfg.get("starvation"),
            cycle_budget=stream_cfg.get("cycle_budget"),
            sampling=stream_cfg.get("sampling"),
            eof_policy=str(stream_cfg.get("eof_policy", "stop")),
            eof_epochs=stream_cfg.get("eof_epochs", 1),
            recover_terminal=bool(stream_cfg.get("recover_terminal", False)),
            growing=growing,
            recovery=stream_cfg.get("recovery"),
            buffer=buffer,
            watchdog=trainer_cfg.get("stream_watchdog", stream_cfg.get("watchdog")),
        )
        view = None
        if trainer_cfg.get("resume"):
            resume_root = checkpoint.resolve(output_dir, accelerator)
            if resume_root is not None:
                saved = json.loads((resume_root / "trainer_state.json").read_text())
                view = stream_consumer.resume_view(saved["stream_state"], saved["step"])
        stream_consumer.open(view_override=view, resuming=resume_root is not None)
        val_loader = build_val_loader(
            data_cfg,
            stream_consumer.dataset.root_dir,
            world_size=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=sampling_seed,
        )
        if val_loader is not None:
            # Validation payloads are pinned in the store. Do not pin the
            # initial train snapshot for the lifetime of the validation loader.
            val_loader.dataset.root_dir = cache.store_dir
    else:
        train_loader, val_loader = build_pretrain_dataloaders(
            data_cfg,
            world_size=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=sampling_seed,
        )
    accelerator.wait_for_everyone()

    # Seed the global RNG so dropout masks are reproducible across reruns and
    # across checkpoint/resume boundaries.  Checkpointed random_states still
    # override this on resume; the per-rank offset keeps mask streams diverse
    # across ranks while staying deterministic per rank.
    torch.manual_seed(seed + accelerator.process_index)
    if accelerator.is_main_process and trainer_cfg.get("log_with"):
        accelerator.init_trackers(
            project_name=trainer_cfg.get("project_name", "neobert-eeg"),
            config={},
        )

    eeg_trainer = build_trainer(
        cfg,
        accelerator=accelerator,
        initial_state_hook=initial_state_hook,
        stream_consumer=stream_consumer,
    )
    eeg_trainer.fit(
        stream_consumer.loader if stream_consumer is not None else train_loader,
        val_dataloader=val_loader,
        resume_root=resume_root,
    )
    return eeg_trainer
