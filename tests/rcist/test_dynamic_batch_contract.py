"""Dynamic Batch Contract — gates mixed bucket batch sizes (16/12/8/4) for ZeRO-2.

Contract items proven here (CPU, accelerate CPU backend):
  C1 cross-rank synchrony: same bucket per global step with varying batch sizes,
     disjoint windows, identical count.
  C2 checkpoint resume: set_step_offset skips exactly the consumed prefix.
  C3 loss normalization: losses are computed against valid tokens only —
     padded rows never contribute (loss unchanged when padding content changes).
  C4 EMA exactly-once-per-step: _update_ema call count == global_step increments.
  C5 bucket_token_shares realisation reported by the sampler (validation hook).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neobert.eeg.shards import (
    DistributedChannelBucketSampler,
    PreprocessConfig,
    ShardedEEGDataset,
    ShardWriter,
)
from test_eeg_shards import _make_clean_eeg, CH19, CH32, CH64

VARIED = {0: 16, 1: 12, 2: 8, 3: 4}


def _write_mixed_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    with ShardWriter(corpus, config=cfg) as writer:
        # Varied batch sizes 16/12/8/4 at world_size=2 need >= 32/24/16 rows per
        # bucket per batch; generate enough subjects for multiple full batches.
        for s in range(12):
            writer.add_record(
                _make_clean_eeg(19, duration_sec=40.0, sfreq=256.0, seed=100 + s),
                CH19, sfreq=256.0, dataset_id="eegmmidb",
                subject_id=f"S{s:03d}", split="train",
            )
        for s in range(10):
            writer.add_record(
                _make_clean_eeg(32, duration_sec=35.0, sfreq=256.0, seed=200 + s),
                CH32, sfreq=256.0, dataset_id="eegmat",
                subject_id=f"Subject{s}", split="train",
            )
        for s in range(8):
            writer.add_record(
                _make_clean_eeg(64, duration_sec=30.0, sfreq=256.0, seed=300 + s),
                CH64, sfreq=256.0, dataset_id="lemon",
                subject_id=f"l_{s}", split="train",
            )
    return corpus


def test_c1_c2_cross_rank_sync_and_resume_with_varied_batch_sizes(tmp_path):
    corpus = _write_mixed_corpus(tmp_path)
    ds = ShardedEEGDataset(corpus, split="train", verify=True)

    samplers = [
        DistributedChannelBucketSampler(
            ds, bucket_batch_sizes=VARIED, world_size=2, rank=r, seed=42,
            max_windows_per_subject=None,
        )
        for r in range(2)
    ]
    plans = [list(s) for s in samplers]
    assert len(plans[0]) == len(plans[1]) > 0

    for step, (b0, b1) in enumerate(zip(*plans)):
        bk0 = {ds.row(i)["channel_bucket"] for i in b0}
        bk1 = {ds.row(i)["channel_bucket"] for i in b1}
        assert len(bk0) == 1 and bk0 == bk1, f"step {step}: cross-rank bucket mismatch"
        bucket = next(iter(bk0))
        # bucket_batch_sizes is PER-RANK: global width = bs * world_size,
        # each rank sees exactly bs rows of the same bucket.
        assert len(b0) == len(b1) == VARIED[bucket], (
            f"step {step}: bucket {bucket} emitted per-rank {len(b0)}/{len(b1)} "
            f"rows, expected {VARIED[bucket]} each"
        )
        assert set(b0).isdisjoint(b1)

    # C2 resume: skipping k steps reproduces the tail exactly
    for k in (1, 3):
        samplers[0].set_step_offset(k)
        assert list(samplers[0]) == plans[0][k:]
        samplers[0].set_step_offset(0)


def test_c5_bucket_token_shares_reported(tmp_path):
    corpus = _write_mixed_corpus(tmp_path)
    ds = ShardedEEGDataset(corpus, split="train", verify=True)
    sampler = DistributedChannelBucketSampler(
        ds, bucket_batch_sizes=VARIED, world_size=1, rank=0, seed=42,
        bucket_token_shares={0: 0.5, 1: 0.3, 2: 0.2},
        max_windows_per_subject=None,
    )
    list(sampler)
    shares = sampler.last_bucket_token_shares
    assert shares is not None and sum(shares.values()) == pytest.approx(1.0)
    # B0 dominates supply; shares should be within reach of target
    assert shares.get(0, 0) > shares.get(2, 0)


def test_c3_loss_normalization_ignores_padding(tmp_path):
    """Same real tokens + different padding content must give identical loss."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from neobert.eeg.objectives import EEGBatch
    from test_eeg_trainer import make_batch, make_masker, make_objective

    objective = make_objective()
    masker = make_masker()

    def run(b):
        g = torch.Generator().manual_seed(0)
        mask = masker(b["valid"], ratio=0.5, channel_ratio=0.5, generator=g)
        eb = EEGBatch(
            patches=b["patches"], coords=b["coords"], mask=mask,
            valid=b["valid"],
        )
        return objective(eb)

    batch = make_batch(pad=True)
    out1 = run(batch)

    batch2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    # corrupt padded rows: valid=False positions get garbage
    invalid = ~batch2["valid"].bool()
    batch2["patches"] = batch2["patches"].clone()
    patches = batch2["patches"]
    patches[invalid.unsqueeze(-1).expand_as(patches)] = 1e6
    out2 = run(batch2)

    assert torch.allclose(out1["loss"], out2["loss"], atol=1e-5), (
        f"loss shifted by padding content: {out1['loss']} vs {out2['loss']}"
    )


def test_c4_ema_exactly_once_per_optimizer_step(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from accelerate import Accelerator
    from test_eeg_trainer import (
        make_batch, make_loader, make_masker, make_objective,
        make_optimizer, make_schedule, make_scheduler,
    )
    from neobert.eeg.trainer import EEGTrainer

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1, mixed_precision="no")
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    trainer = EEGTrainer(
        objective, make_masker(), make_schedule(), optimizer, scheduler,
        accelerator, output_dir=str(tmp_path), max_steps=4, log_interval=1,
        save_steps=0,
    )
    calls = []
    orig = trainer._update_ema
    def counted():
        calls.append(trainer.global_step)
        return orig()
    trainer._update_ema = counted

    steps = trainer.fit(make_loader([make_batch() for _ in range(8)]))
    assert steps == 4
    assert len(calls) == steps, (
        f"EMA updates {len(calls)} != optimizer steps {steps}"
    )
    # each call happened when global_step was the pre-increment index —
    # exactly one per step, in order
    assert len(set(calls)) == len(calls)
