"""Tests for step 4: streaming consumption — generation advancement in the
trainer loop, stream_state in checkpoints, ledger lineage, exact mid-cycle
resume, generation-jump resume semantics, and strict determinism."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

from neobert.eeg.cache import GenerationStarvationError, ShardCache
from neobert.eeg.pipeline import EEGDataConfig, run_pretraining
from neobert.eeg.producer import Producer
from neobert.eeg.streaming import StreamConsumer, StreamStateError


def _producer_config(tmp_path, *, n_subjects=16, duration_sec=40.0, gen_hours=1 / 90, val_hours=1 / 240, ahead=100, quota=512 * 1024**2):
    return {
        "sources": [
            {
                "name": "syn",
                "kind": "synthetic",
                "n_subjects": n_subjects,
                "duration_sec": duration_sec,
                "sessions_per_subject": 1,
                "seed": 7,
                "dataset_id": "synthetic",
            }
        ],
        "stream": {
            "cache_dir": str(tmp_path / "cache"),
            "staging_dir": str(tmp_path / "staging"),
            "quota_bytes": quota,
            "generation_target_hours": gen_hours,
            "val_target_hours": val_hours,
            "val_fraction": 0.1,
            "max_prefetch_ahead": ahead,
            "backpressure_poll_seconds": 0.02,
            "manifest_format": "parquet",
        },
    }


def _data_cfg(cache_dir):
    return EEGDataConfig(
        corpus_dir=str(cache_dir / "view"),
        bucket_batch_sizes={0: 2, 1: 2, 2: 2, 3: 1},
        val_batch_size=2,
        max_windows_per_subject=None,
        num_workers=0,
        pin_memory=False,
        verify_manifest=False,
    )


def _produce(tmp_path, **kwargs):
    config = _producer_config(tmp_path, **kwargs)
    with Producer(config) as producer:
        produced = producer.run()
    return config, produced


def test_consumer_open_lands_on_generation_zero(tmp_path):
    """The first view must serve generation 0 — a `>` scan over the
    unpublished sentinel must not skip the producer's first generation."""
    config, produced = _produce(tmp_path)
    assert produced >= 1
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
    )
    consumer.open()
    assert consumer.generation == 0
    rows = list(consumer.loader)
    assert len(rows) > 0
    batch = rows[0]
    assert torch.isfinite(batch["patches"]).all()
    cache.close()


def _first_batch_keys(loader, n):
    keys = []
    for i, batch in enumerate(loader):
        if i >= n:
            break
        keys.append(batch["patches"].flatten(1).sum(dim=1).numpy().copy())
    return keys


def test_exact_mid_cycle_resume_replays_same_batches(tmp_path):
    """state_dict -> load_state_dict mid-cycle must continue the identical
    batch sequence an uninterrupted consumer would produce."""
    config, produced = _produce(tmp_path)
    assert produced >= 1
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])

    # Reference: uninterrupted consumer over the full cycle.
    reference = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ref_ledger.jsonl",
    )
    reference.open()
    ref_keys = _first_batch_keys(reference.loader, 4)
    n_total = len(list(reference.loader))
    assert n_total >= 4, "generation too small for a mid-cycle resume test"

    # Interrupted consumer: consume 2, checkpoint, restore, consume 2 more.
    fresh_cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    interrupted = StreamConsumer(
        fresh_cache, _data_cfg(tmp_path / "cache"), tmp_path / "int_ledger.jsonl",
    )
    interrupted.open()
    first = _first_batch_keys(interrupted.loader, 2)
    state = interrupted.state_dict()
    state["step_offset"] = 2  # what the trainer would persist at epoch_step=2

    resumed_cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    resumed = StreamConsumer(
        resumed_cache, _data_cfg(tmp_path / "cache"), tmp_path / "res_ledger.jsonl",
    )
    resumed.load_state_dict(state)
    assert resumed.generation == 0
    assert resumed.step_offset == 2
    rest = _first_batch_keys(resumed.loader, 2)

    assert len(first) == len(rest) == 2
    for expected, actual in zip(ref_keys[:2], first):
        np.testing.assert_allclose(actual, expected)
    for expected, actual in zip(ref_keys[2:4], rest):
        np.testing.assert_allclose(actual, expected)

    # The resume ledger row must capture the exact coordinates.
    rows = resumed.ledger_rows()
    resume_rows = [row for row in rows if row["event"] == "resume"]
    assert resume_rows and resume_rows[-1]["step_offset"] == 2
    fresh_cache.close()
    resumed_cache.close()
    cache.close()


def test_generation_jump_on_resume(tmp_path):
    """If the cache advanced beyond the checkpointed generation while the
    trainer was down, default policy restarts the cycle on the newest
    generation and records the jump; strict determinism raises."""
    config, produced = _produce(tmp_path)
    if produced < 2:
        pytest.skip("need >=2 generations")
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
    )
    consumer.open()
    assert consumer.generation == 0
    state = consumer.state_dict()
    state["step_offset"] = 3
    state["cycle"] = 2

    # Cache keeps advancing while the trainer is down.
    view = cache.advance_generation(1)
    assert view.exists()
    assert cache.current_generation == 1
    cache.close()

    resumed_cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    resumed = StreamConsumer(
        resumed_cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
    )
    resumed.load_state_dict(state)
    assert resumed.generation == 1
    assert resumed.cycle == 0
    assert resumed.step_offset == 0
    events = [row["event"] for row in resumed.ledger_rows()]
    assert "generation_jump" in events
    jump = [row for row in resumed.ledger_rows() if row["event"] == "generation_jump"][-1]
    assert jump["from_generation"] == 0 and jump["to_generation"] == 1
    assert jump["lost_step_offset"] == 3
    assert len(list(resumed.loader)) > 0

    # Strict determinism: the same situation must raise.
    strict_cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    strict = StreamConsumer(
        strict_cache, _data_cfg(tmp_path / "cache"), tmp_path / "strict_ledger.jsonl",
        strict_determinism=True,
    )
    with pytest.raises(StreamStateError):
        strict.load_state_dict(state)

    # Cache *behind* the checkpoint is never silently accepted.
    empty_cache_dir = tmp_path / "empty_cache"
    wrong_cache = ShardCache(empty_cache_dir, quota_bytes=config["stream"]["quota_bytes"])
    wrong = StreamConsumer(
        wrong_cache, _data_cfg(tmp_path / "cache"), tmp_path / "wrong_ledger.jsonl",
    )
    with pytest.raises(StreamStateError, match="behind"):
        wrong.load_state_dict(state)
    wrong_cache.close()
    strict_cache.close()
    resumed_cache.close()


def _mark_producer_unfinished(tmp_path):
    """P0-5: replay padding applies only while the producer is unfinished —
    rewrite the state file as an in-progress producer (fresh heartbeat, no
    finished flag) so starvation exercises the replay ladder rather than EOF."""
    state_path = tmp_path / "cache" / "producer_state.json"
    state = json.loads(state_path.read_text())
    state.pop("finished", None)
    state["heartbeat_at"] = time.time()
    state_path.write_text(json.dumps(state))


def test_cycle_end_replay_padding_and_events(tmp_path):
    """Exhausting the stream while the producer is still running: try_advance
    returns starvation -> the consumer replays the current generation with a
    fresh permutation and logs replay events; the loader object is unchanged
    on replay.  (Once the producer declares EOF, replay is forbidden — that
    behavior is covered by test_stream_eof_terminal.)"""
    config, produced = _produce(tmp_path)
    assert produced >= 1
    _mark_producer_unfinished(tmp_path)
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
    )
    consumer.open()
    gen0 = consumer.generation
    loader_before = consumer.loader
    # Drain every available generation, then the next cycle starves.  The
    # synthetic stream produces ~14 generations at these settings, so the cap
    # must exceed the generation count rather than guess low.
    changed_any = False
    for _ in range(40):
        if consumer.cycle_end(global_step=0):
            changed_any = True
        else:
            break
    assert changed_any, "multi-generation stream never advanced"

    # The drain loop's last call already starved once; the next call must
    # starve again — replay never changes generation or the loader object,
    # it only rolls the cycle (and with it the sampler's permutation seed).
    loader_at_last = consumer.loader
    generation_at_last = consumer.generation
    cycle_before = consumer.cycle
    changed = consumer.cycle_end(global_step=10)
    assert changed is False
    assert consumer.loader is loader_at_last
    assert consumer.cycle == cycle_before + 1
    assert consumer.sampler.epoch == cycle_before + 1
    # Replaying must still yield data (same pool, new permutation).
    assert len(list(consumer.loader)) > 0

    events = [row["event"] for row in consumer.ledger_rows()]
    assert "advance" in events
    assert "replay" in events
    replay = [row for row in consumer.ledger_rows() if row["event"] == "replay"][-1]
    assert replay["generation"] == generation_at_last
    assert replay["step"] == 10
    cache.close()


def test_strict_determinism_starvation_raises(tmp_path):
    config, produced = _produce(tmp_path)
    assert produced >= 1
    # Strict starvation means a live producer is behind, not confirmed EOF.
    (tmp_path / "cache" / "producer_state.json").write_text('{"finished":false}')
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
        strict_determinism=True,
    )
    consumer.open()
    from neobert.eeg.cache import GenerationStarvationError
    raised = False
    for _ in range(40):
        try:
            consumer.cycle_end(global_step=0)
        except GenerationStarvationError:
            raised = True
            break
    assert raised, "strict determinism never raised on starvation"
    cache.close()


def _make_stream_cfg(cache_dir, out_dir, max_steps=6, resume=False):
    return {
        "model": {
            "model_type": "neobert",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 32,
            "layer_types": ("s", "t"),
            "num_queries": 8,
        },
        "objective": {
            "depths": (1, 2),
            "predictor_size": 32,
            "jepa_weight": 1.0,
            "vicreg_weight": 0.05,
        },
        "masking": {
            "span_choices": (2, 4),
            "span_prob": 0.5,
            "channel_prob": 0.3,
            "bilateral_prob": 0.1,
            "spatial_prob": 0.1,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.4,
            "end_channel_ratio": 0.4,
        },
        "optimizer": {"lr": 1e-3, "weight_decay": 0.01},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 1,
            "decay_steps": max(max_steps, 4),
            "final_ratio": 0.1,
        },
        "trainer": {
            "max_steps": max_steps,
            "gradient_accumulation_steps": 1,
            "grad_clip": 1.0,
            "mixed_precision": "no",
            "log_interval": 2,
            "eval_interval": 2,
            "eval_max_batches": 2,
            "save_steps": 2,
            "resume": resume,
            "seed": 7,
            "output_dir": str(out_dir),
        },
        "data": {
            "corpus_dir": str(cache_dir / "view"),  # unused in streaming mode
            "bucket_batch_sizes": {0: 2, 1: 2, 2: 2, 3: 1},
            "val_batch_size": 2,
            "max_windows_per_subject": None,
            "num_workers": 0,
            "pin_memory": False,
            "verify_manifest": False,
        },
        "stream": {
            "cache_dir": str(cache_dir),
            "quota_bytes": 512 * 1024**2,
            "strict_determinism": False,
        },
    }


def _accelerator(out_dir):
    return Accelerator(
        cpu=True,
        mixed_precision="no",
        project_config=ProjectConfiguration(str(out_dir), automatic_checkpoint_naming=True),
    )


def test_streaming_pretraining_end_to_end_and_resume(tmp_path):
    """Trainer consumes the rolling cache: stream_state lands in
    trainer_state.json, the ledger records checkpoint rows, validation metrics
    exist, and resume restores stream coordinates exactly."""
    cache_dir = tmp_path / "cache"
    config, produced = _produce(tmp_path)
    assert produced >= 1
    out_dir = tmp_path / "run"

    cfg = _make_stream_cfg(cache_dir, out_dir, max_steps=3)
    tr1 = run_pretraining(cfg, accelerator=_accelerator(out_dir))
    assert tr1.global_step == 3

    state_path = out_dir / "trainer_state.json"
    assert state_path.exists()
    state = json.loads(state_path.read_text())
    assert "stream_state" in state
    assert state["stream_state"]["generation"] >= 0
    assert "cycle" in state["stream_state"]
    assert "step_offset" in state["stream_state"]

    ledger_path = out_dir / "stream_ledger.jsonl"
    assert ledger_path.exists()
    rows = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    events = [row["event"] for row in rows]
    assert "checkpoint" in events
    assert any(row["generation"] >= 0 for row in rows)

    # Resume to 6 steps: exact same generation, offsets continue.
    cfg2 = _make_stream_cfg(cache_dir, out_dir, max_steps=6, resume=True)
    tr2 = run_pretraining(cfg2, accelerator=_accelerator(out_dir))
    assert tr2.global_step == 6
    state2 = json.loads(state_path.read_text())
    # Generations are tiny here (8 windows ≈ 4 batches per cycle), so steps
    # 3->6 necessarily cross at least one generation boundary: advancement is
    # the correct behavior, not drift.  Exact within-cycle continuation is
    # proven at sampler level in the mid-cycle resume test above.
    assert state2["stream_state"]["generation"] >= state["stream_state"]["generation"]
    assert state2["step"] == 6
    assert 0 <= state2["stream_state"]["step_offset"] <= state2["epoch_step"]
    assert tr2.last_eval_metrics, "validation never ran in streaming mode"
    assert np.isfinite(tr2.last_eval_metrics["val/loss"])

    # The ledger of the resumed run records a resume row with coordinates.
    rows2 = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    resume_rows = [row for row in rows2 if row["event"] == "resume"]
    assert resume_rows, "no resume ledger row written"


def test_streaming_trainer_advances_across_generations(tmp_path):
    """With tiny generations the trainer's cycle-end advancement moves the
    stream forward: ledger records advances and the final generation is
    ahead of the first."""
    cache_dir = tmp_path / "cache"
    # Very small generations: 20 windows each -> short cycles.
    config, produced = _produce(tmp_path, gen_hours=1 / 180, val_hours=1 / 720)
    if produced < 2:
        pytest.skip("need >=2 generations")
    out_dir = tmp_path / "run_advance"

    cfg = _make_stream_cfg(cache_dir, out_dir, max_steps=40)
    cfg["stream"]["quota_bytes"] = config["stream"]["quota_bytes"]
    tr = run_pretraining(cfg, accelerator=_accelerator(out_dir))
    assert tr.global_step == 40

    ledger_path = out_dir / "stream_ledger.jsonl"
    rows = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    events = [row["event"] for row in rows]
    assert "advance" in events, f"never advanced across generations: {events}"
    advance_rows = [row for row in rows if row["event"] == "advance"]
    assert advance_rows[0]["to_generation"] >= 1
    gens = {row["generation"] for row in rows if "generation" in row}
    assert max(gens) >= 1


def test_stream_eof_terminal(tmp_path):
    """P0-5: once the producer declares the corpus finished, starvation must
    decide eof — never replay — and the decision is sticky across further
    cycle ends."""
    config, produced = _produce(tmp_path)
    assert produced >= 1
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
    )
    consumer.open()
    # Drain all complete generations; the producer already wrote finished=true.
    for _ in range(40):
        if not consumer.cycle_end(global_step=0):
            break
    assert consumer.state == "eof", f"expected eof, got {consumer.state}"
    gen_at_eof = consumer.generation
    # Sticky: further cycle ends keep reporting eof without replaying.
    consumer.cycle_end(global_step=1)
    assert consumer.state == "eof"
    assert consumer.generation == gen_at_eof
    events = [row["event"] for row in consumer.ledger_rows()]
    assert "stream_eof" in events
    cache.close()


def test_stream_producer_death_is_error_not_hang(tmp_path):
    """P0-5: a stale heartbeat with an unfinished corpus must produce an
    error decision — waiting for a dead producer is a hang, replaying
    through it is a lie."""
    config, produced = _produce(tmp_path)
    assert produced >= 1
    state_path = tmp_path / "cache" / "producer_state.json"
    state = json.loads(state_path.read_text())
    state.pop("finished", None)
    # Producer died two heartbeat-timeouts ago.
    state["heartbeat_at"] = time.time() - 2000.0
    state_path.write_text(json.dumps(state))

    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
        starvation={"policy": "wait", "poll_seconds": 0.05, "producer_heartbeat_timeout": 900.0},
    )
    consumer.open()
    for _ in range(40):
        changed = True
        try:
            changed = consumer.cycle_end(global_step=0)
        except GenerationStarvationError:
            break
        if not changed:
            break
    assert consumer.state == "error", f"expected error, got {consumer.state}"
    assert any(
        row["event"] == "stream_error" and "heartbeat" in (row.get("reason") or "")
        for row in consumer.ledger_rows()
    )
    cache.close()


def test_stream_replay_count_survives_checkpoint(tmp_path):
    """P0-5: replay_count and stream state round-trip through state_dict —
    exposure accounting must not reset on restart."""
    config, produced = _produce(tmp_path)
    assert produced >= 1
    _mark_producer_unfinished(tmp_path)
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    consumer = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger.jsonl",
    )
    consumer.open()
    for _ in range(40):
        if not consumer.cycle_end(global_step=0):
            break
    # At least one replay happened while starving on the unfinished producer.
    assert consumer._replay_count >= 1
    snapshot = consumer.state_dict()
    assert snapshot["replay_count"] == consumer._replay_count
    assert snapshot["stream_state"] == "starved"

    resumed = StreamConsumer(
        cache, _data_cfg(tmp_path / "cache"), tmp_path / "ledger2.jsonl",
    )
    resumed.load_state_dict(snapshot)
    assert resumed._replay_count == snapshot["replay_count"]
    assert resumed.state == "starved"
    cache.close()


def test_exposure_accounting_exact_counts(tmp_path):
    """P0 exposure round: trainer merges exact per-window/subject exposure
    into trainer_state.json and the npz sidecar; counts cover every consumed
    window with no estimation."""
    cache_dir = tmp_path / "cache"
    config, produced = _produce(tmp_path)
    assert produced >= 1
    out_dir = tmp_path / "run_exposure"

    cfg = _make_stream_cfg(cache_dir, out_dir, max_steps=4)
    cfg["stream"]["quota_bytes"] = config["stream"]["quota_bytes"]
    tr = run_pretraining(cfg, accelerator=_accelerator(out_dir))
    assert tr.global_step == 4

    state = json.loads((out_dir / "trainer_state.json").read_text())
    exposure = state.get("exposure")
    assert exposure is not None, "exposure summary missing from trainer_state.json"
    assert exposure["valid_tokens"] > 0
    assert exposure["unique_windows_seen"] > 0
    # batch size ~2 windows/step x4 steps — orders of magnitude, not exact
    # (masking doesn't change window consumption, only token validity).
    assert 1 <= exposure["unique_windows_seen"] <= 8 * 4

    import numpy as np
    sidecar = np.load(str(out_dir / "exposure_state.npz"))
    wc = sidecar["window_counts"]
    seen = wc[wc > 0]
    assert int(seen.size) == exposure["unique_windows_seen"]
    # Total exposures (sum over windows) equals consumed samples.
    assert int(seen.sum()) == exposure["samples"]
    assert float(sidecar["data_wait_seconds"]) >= 0.0


def test_exposure_token_budget_stops_training(tmp_path):
    """P0 exposure round: max_valid_tokens is a terminal stop — training
    ends before max_steps, after a checkpoint, with the reason recorded."""
    cache_dir = tmp_path / "cache"
    config, produced = _produce(tmp_path)
    assert produced >= 1
    out_dir = tmp_path / "run_budget"

    cfg = _make_stream_cfg(cache_dir, out_dir, max_steps=200)
    cfg["stream"]["quota_bytes"] = config["stream"]["quota_bytes"]
    # Tiny budget: a handful of windows is enough to blow it.
    cfg["trainer"]["exposure"] = {"max_valid_tokens": 4096, "check_interval_steps": 1}
    tr = run_pretraining(cfg, accelerator=_accelerator(out_dir))
    assert tr.global_step < 200, "token budget never stopped training"

    state = json.loads((out_dir / "trainer_state.json").read_text())
    assert state["exposure"]["valid_tokens"] >= 4096
    # The final checkpoint carries exact exposure — resume restores it.
    assert (out_dir / "exposure_state.npz").exists()


def _tiny_corpus(tmp_path, seed=3, nsubj=4):
    """Static corpus for fingerprint/determinism tests (no streaming)."""
    from neobert.eeg.preprocess import PreprocessConfig
    from neobert.eeg.shards import ShardWriter

    ch19 = [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
        "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
    ]
    corpus = tmp_path / "corpus"
    writer = ShardWriter(
        corpus, config=PreprocessConfig(target_sfreq=100.0, window_seconds=5.0),
        max_shard_bytes=600_000, manifest_format="jsonl",
    )
    for s in range(nsubj):
        rng = np.random.default_rng(seed + s)
        t = np.arange(int(100 * 30.0)) / 100.0
        sig = np.stack(
            [
                30 * np.sin(2 * np.pi * 10 * t + seed + s) + 8 * rng.standard_normal(len(t))
                for _ in range(19)
            ]
        ).astype(np.float64)
        writer.add_record(
            sig,
            ch19, 100.0, dataset_id="synth", subject_id=f"sub{s:02d}", split="train",
        )
    writer.finalize()
    return corpus


def test_deterministic_augmentation_seed_invariance(tmp_path):
    """augment_seed makes augmentation a pure function of (seed, epoch, uid):
    worker count and read order cannot change the draws; changing the epoch
    re-randomises; disabling the seed preserves legacy stochasticity."""
    from neobert.eeg.data import EEGAugment
    from neobert.eeg.shards import ShardedEEGDataset, DistributedChannelBucketSampler

    corpus = _tiny_corpus(tmp_path)
    aug = EEGAugment(coord_jitter_std=0.01, channel_dropout=0.2, scale_jitter=0.1, sign_flip_prob=0.3)
    kw = dict(split="train", verify=True, augment=aug, augment_seed=11)

    def read_all(ds):
        return torch.stack([ds[i]["patches"] for i in range(len(ds))])

    ds_a = ShardedEEGDataset(corpus, **kw)
    ds_b = ShardedEEGDataset(corpus, **kw)
    a = read_all(ds_a)
    b = read_all(ds_b)
    assert torch.equal(a, b), "same seed must reproduce identical augmentation"

    # Shuffled access order reads the same per-window values.
    order = np.random.default_rng(0).permutation(len(ds_a))
    for i in order[:8]:
        assert torch.equal(ds_b[int(i)]["patches"], a[int(i)])

    # A different epoch re-randomises (sampler coupling).
    ds_c = ShardedEEGDataset(corpus, **kw)
    sampler = DistributedChannelBucketSampler(ds_c, bucket_batch_sizes=2, world_size=1, rank=0, seed=0)
    sampler.set_epoch(1)
    c = torch.stack([ds_c[i]["patches"] for i in range(len(ds_c))])
    assert not torch.equal(a, c), "epoch change must re-randomise augmentation"

    # Back on epoch 0 the draws return exactly.
    sampler.set_epoch(0)
    c0 = torch.stack([ds_c[i]["patches"] for i in range(len(ds_c))])
    assert torch.equal(a, c0)

    # augment_seed=None keeps nondeterministic legacy behaviour: two draws
    # of the same window differ (with overwhelming probability at these rates).
    ds_n = ShardedEEGDataset(corpus, split="train", verify=True, augment=aug, augment_seed=None)
    x1 = ds_n[0]["patches"]
    x2 = ds_n[0]["patches"]
    assert not torch.equal(x1, x2)


def test_checkpoint_fingerprint_roundtrip_and_mismatch(tmp_path):
    """_save_state stores the fingerprint; _load_state raises on a changed
    config and respects the deliberate override."""
    from neobert.eeg.trainer import StreamFingerprintError, build_trainer

    corpus = _tiny_corpus(tmp_path)
    cfg = {
        "model": {
            "model_type": "neobert",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 32,
            "layer_types": ("s", "t"),
            "num_queries": 8,
        },
        "objective": {"depths": (1, 2), "predictor_size": 32},
        "masking": {},
        "schedule": {},
        "data": {"corpus_dir": str(corpus), "num_workers": 0, "verify_manifest": False},
        "optimizer": {"lr": 1e-3},
        "scheduler": {"decay": "cosine", "warmup_steps": 1, "decay_steps": 8, "final_ratio": 0.1},
        "trainer": {
            "output_dir": str(tmp_path / "out"),
            "max_steps": 4, "save_steps": 2, "log_interval": 1,
            "seed": 5, "resume": True,
        },
    }
    from neobert.eeg.pipeline import config_fingerprint

    # No fingerprint key in the config: build_trainer must compute it, which
    # is the path run_pretraining actually exercises.
    trainer = build_trainer(cfg)
    assert trainer.config_fingerprint == config_fingerprint(cfg)
    # Force a state save without a full fit: trainer internals are the unit.
    trainer.global_step = 2
    trainer.epoch = 0
    trainer.epoch_step = 1
    trainer._exposure_window_sum = 0
    trainer._save_state()

    state = json.loads((tmp_path / "out" / "trainer_state.json").read_text())
    assert state["config_fingerprint"] == config_fingerprint(cfg)

    # Same config: resume loads fine.
    cfg["trainer"]["stream_watchdog"] = {
        "heartbeat_timeout_seconds": 120,
        "no_progress_timeout_seconds": 604800,
    }
    ok = build_trainer(cfg)
    ok._load_state()

    # Changed window geometry -> fingerprint mismatch -> fail loud.
    cfg_bad = json.loads(json.dumps(cfg))
    cfg_bad["data"]["patch_samples"] = 64
    bad = build_trainer(cfg_bad)
    assert bad.config_fingerprint != trainer.config_fingerprint
    with pytest.raises(StreamFingerprintError, match="fingerprint mismatch"):
        bad._load_state()

    # Deliberate override: the mismatch is acknowledged, resume proceeds.
    cfg_bad["trainer"]["resume_ignore_fingerprint"] = True
    over = build_trainer(cfg_bad)
    over._load_state()


def test_config_fingerprint_stability_and_sensitivity(tmp_path):
    from neobert.eeg.pipeline import config_fingerprint

    base = {
        "data": {"corpus_dir": "/x", "patch_samples": 32, "bucket_batch_sizes": {0: 4}},
        "model": {"hidden_size": 64},
        "trainer": {"seed": 3, "output_dir": "/out", "lr_logging": True},
    }
    fp1 = config_fingerprint(base)
    # Irrelevant trainer fields must NOT change the fingerprint (resume-legit knobs).
    tweaked_runtime = json.loads(json.dumps(base))
    tweaked_runtime["trainer"]["stream_watchdog"] = {"no_progress_timeout_seconds": 604800}
    assert config_fingerprint(tweaked_runtime) == fp1
    tweaked = json.loads(json.dumps(base))
    tweaked["trainer"]["output_dir"] = "/other"
    assert config_fingerprint(tweaked) == fp1
    # Data/seed/model changes must.
    for mutate in (
        lambda c: c["data"].update(patch_samples=64),
        lambda c: c["trainer"].update(seed=4),
        lambda c: c["model"].update(hidden_size=128),
    ):
        c = json.loads(json.dumps(base))
        mutate(c)
        assert config_fingerprint(c) != fp1
    # Determinism across key orderings.
    reordered = {"trainer": base["trainer"], "model": base["model"], "data": base["data"]}
    assert config_fingerprint(reordered) == fp1


@pytest.mark.parametrize("policy", ["stop", "train_to_budget", "fixed_epochs", "freeze_snapshot"])
def test_final_snapshot_policies_and_resume(tmp_path, policy, monkeypatch):
    _produce(tmp_path, n_subjects=6, gen_hours=10)
    root = tmp_path / "cache"
    with ShardCache(root, quota_bytes=512 * 1024**2) as cache:
        def consumer():
            return StreamConsumer(cache, _data_cfg(root), tmp_path / "ledger", strict_determinism=True,
                                  eof_policy=policy, eof_epochs=2, cycle_budget={"max_optimizer_steps": 1})
        first = consumer()
        first.open()
        first.cycle_end(1)
        if policy == "stop":
            assert first.state == "eof"
            return
        assert first.state == "training" and first.cycle == 1
        resumed = consumer()
        resumed.load_state_dict(first.state_dict())
        if policy in ("fixed_epochs", "freeze_snapshot"):
            assert resumed.max_cycle_steps is None
            monkeypatch.setattr(cache, "try_advance", lambda: pytest.fail("polled a frozen view"))
        else:
            assert resumed.max_cycle_steps == 1
        resumed.cycle_end(2)
        assert resumed.final_cycles == 2
        resumed.cycle_end(3)
        if policy == "fixed_epochs":
            assert resumed.state == "eof" and resumed.cycle == 2
        else:
            assert resumed.cycle == 3
            resumed.exhausted = True
            resumed.cycle_end(4)
            assert resumed.state == "eof"


def test_repair_is_explicit_and_same_generation_only(tmp_path):
    from neobert.eeg.trainer import config_fingerprint
    _produce(tmp_path, n_subjects=8, gen_hours=1 / 50)
    root = tmp_path / "cache"
    with ShardCache(root, quota_bytes=512 * 1024**2) as cache:
        args = cache, _data_cfg(root), tmp_path / "ledger"
        first = StreamConsumer(*args)
        first.open()
        first.step_offset = 1
        first.apply_cycle_decision({"action": "error", "reason": "network"}, 1)
        state = first.state_dict()
        sticky = StreamConsumer(*args)
        sticky.load_state_dict(state)
        assert sticky.decide_cycle_end(1)["action"] == "error"
        repaired = StreamConsumer(*args, recover_terminal=True)
        repaired.load_state_dict(state)
        assert repaired.state == "training" and repaired.step_offset == 1
        assert repaired.cycle_end(1) and repaired.generation == 1
        with pytest.raises(StreamStateError, match="same generation"):
            StreamConsumer(*args, recover_terminal=True).load_state_dict(state)
        assert config_fingerprint({"stream": {}}) == config_fingerprint({"stream": {"recover_terminal": True}})
