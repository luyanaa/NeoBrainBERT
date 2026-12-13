"""Tests for the streaming producer (step 3): generation rollover, id
continuity, backpressure, restart abandonment, starvation policy, and an
end-to-end separate-process run over the network-free synthetic source."""

import json
import os
import subprocess
import sys
import threading
import time

import pytest
import torch

from neobert.eeg.cache import GenerationStarvationError, ShardCache, VAL_METADATA_GENERATION
from neobert.eeg.producer import Producer, ProducerError
from neobert.eeg.shards import ShardedEEGDataset, verify_shard_corpus


def _config(tmp_path, *, n_subjects=16, sessions=1, duration_sec=40.0, gen_hours=1 / 90, val_hours=1 / 240, ahead=100, quota=512 * 1024**2, frac=0.1):
    return {
        "sources": [
            {
                "name": "syn",
                "kind": "synthetic",
                "n_subjects": n_subjects,
                "duration_sec": duration_sec,
                "sessions_per_subject": sessions,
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
            "val_fraction": frac,
            "max_prefetch_ahead": ahead,
            "backpressure_poll_seconds": 0.02,
            "manifest_format": "parquet",
        },
    }


def _run_producer(config):
    with Producer(config) as producer:
        return producer.run()


def test_producer_generations_ids_and_val_bounds(tmp_path):
    """Generations roll over with globally unique ids; validation is bounded
    and subject-disjoint from every train generation."""
    config = _config(tmp_path, n_subjects=16, sessions=1, duration_sec=40.0)
    produced = _run_producer(config)
    assert produced >= 2, f"expected multiple generations, got {produced}"

    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    generations = [
        row[0]
        for row in cache.db.execute(
            "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
    ]
    assert len(generations) >= 2

    # Recording ids globally unique across generations + validation.
    all_ids = []
    val_subjects = set()
    train_subjects = set()
    gens = [VAL_METADATA_GENERATION] + generations
    for gen in gens:
        row = cache.db.execute(
            "SELECT recordings_json, subjects_json FROM metadata WHERE generation = ?", (gen,)
        ).fetchone()
        assert row is not None
        recordings = json.loads(row[0])
        ids = [int(r["recording_id"]) for r in recordings]
        assert len(ids) == len(set(ids)), "duplicate recording id inside one generation"
        all_ids.extend(ids)
        if gen == VAL_METADATA_GENERATION:
            val_subjects = set(json.loads(row[1]))
        else:
            train_subjects.update(json.loads(row[1]))
    assert len(all_ids) == len(set(all_ids)), "recording ids not globally unique"
    assert not (val_subjects & train_subjects), "val subject leaked into training stream"
    assert val_subjects, "validation corpus must be non-empty"

    # Every registered generation is complete and advances cleanly.
    view = cache.advance_generation(generations[0])
    verify_shard_corpus(view, deep=True)
    for gen in generations[1:]:
        view = cache.advance_generation(gen)
        verify_shard_corpus(view)
        ds = ShardedEEGDataset(view, split="train", verify=True)
        assert torch.isfinite(ds[0]["patches"]).all()
        subjects = {ds.row(i)["canonical_subject_id"] for i in range(len(ds))}
        assert not (subjects & val_subjects)
    cache.close()


def test_try_advance_starvation_policies(tmp_path):
    config = _config(tmp_path, n_subjects=16, duration_sec=30.0)
    _run_producer(config)
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])

    # Before any advance, current=0 and complete generations exist.
    first = cache.try_advance()
    assert first is not None  # advanced to gen0 (or beyond)
    gen_after = cache.current_generation

    # Advance until exhausted; then starvation: default replay-padding returns
    # None, strict determinism raises.
    while cache.try_advance() is not None:
        pass
    assert cache.try_advance() is None
    with pytest.raises(GenerationStarvationError):
        cache.try_advance(strict_determinism=True)
    cache.close()


def test_try_advance_skips_incomplete_generation(tmp_path):
    """An abandoned generation (metadata registered but shards missing — or
    never registered) must never be advanced into."""
    config = _config(tmp_path, n_subjects=16, duration_sec=30.0)
    _run_producer(config)
    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    cache.advance_generation(0)

    gens = [
        row[0]
        for row in cache.db.execute(
            "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
    ]
    if len(gens) < 2:
        pytest.skip("need >=2 generations for skip test")
    victim = gens[1]
    # Simulate abandonment mid-generation: drop one victim shard and orphan it.
    row = cache.db.execute(
        "SELECT shards_json FROM metadata WHERE generation = ?", (victim,)
    ).fetchone()
    rel = json.loads(row[0])[0]
    cache.db.execute("UPDATE shards SET state = 'evicted' WHERE shard_relpath = ?", (rel,))
    cache.db.commit()
    assert not cache.generation_is_complete(victim)

    cache.try_advance()
    # Must have skipped the incomplete victim entirely.
    assert cache.current_generation != victim
    cache.close()


def test_producer_backpressure_waits_for_consumer(tmp_path):
    """With max_prefetch_ahead=1 the producer may finish gen1 but must block
    before completing gen2 until the consumer advances; once the consumer
    keeps advancing, the producer drains the stream and exits."""
    config = _config(
        tmp_path, n_subjects=64, sessions=1, duration_sec=30.0, gen_hours=1 / 360,
        val_hours=1 / 720, ahead=1,
    )
    result = {"produced": None, "error": None}

    def target():
        try:
            result["produced"] = _run_producer(config)
        except Exception as error:  # pragma: no cover - diagnostic path
            result["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()

    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    deadline = time.monotonic() + 30.0
    ready = False
    while time.monotonic() < deadline:
        gen0 = cache.db.execute("SELECT 1 FROM metadata WHERE generation = 0").fetchone()
        val = cache.db.execute("SELECT 1 FROM metadata WHERE generation = -1").fetchone()
        if gen0 and val:
            ready = True
            break
        time.sleep(0.05)
    assert ready, "producer never registered generation 0 + validation"

    # Give the producer time; with ahead=1 it may complete gen1 but must NOT
    # complete gen2 while the consumer is still at generation 0.
    time.sleep(1.0)
    gen2_early = cache.db.execute("SELECT 1 FROM metadata WHERE generation = 2").fetchone()
    assert gen2_early is None, "producer ran ahead despite backpressure cap"

    # Consumer advances step by step; each advance unblocks exactly one more
    # generation.  The producer must eventually finish and exit.
    advanced = []
    deadline = time.monotonic() + 90.0
    while thread.is_alive() and time.monotonic() < deadline:
        target_gen = max(cache.current_generation + 1, 0)
        if cache.db.execute("SELECT 1 FROM metadata WHERE generation = ?", (target_gen,)).fetchone():
            view = cache.advance_generation(target_gen)
            assert verify_shard_corpus(view)
            ds = ShardedEEGDataset(view, split="train", verify=True)
            assert torch.isfinite(ds[0]["patches"]).all()
            advanced.append(target_gen)
        else:
            time.sleep(0.05)
    thread.join(timeout=15.0)
    assert not thread.is_alive(), "producer thread stuck despite consumer advancing"
    assert result["error"] is None
    assert result["produced"] is not None and result["produced"] >= 2
    assert len(advanced) >= 1
    cache.close()


def test_producer_restart_abandons_partial_generation(tmp_path):
    """Kill the producer mid-generation, restart it: the partial generation's
    debris is retired and the generation is re-ingested exactly once — nothing
    committed means nothing lost, and re-using the number is correct."""
    config = _config(tmp_path, n_subjects=64, sessions=1, duration_sec=30.0, gen_hours=1 / 180)

    # Phase 1: run a producer that we kill mid-generation by raising inside the
    # admission callback after the first shard of generation 0 is admitted.
    cache_dir = tmp_path / "cache"
    producer = Producer(config)

    original_admit = producer.cache.admit
    calls = {"gen0_train": 0}

    def killing_admit(row, payload_src, manifest_src):
        result = original_admit(row, payload_src, manifest_src)
        if row["split"] == 0 and row["generation"] == 0:
            calls["gen0_train"] += 1
            raise RuntimeError("simulated producer crash after admission")
        return result

    producer.cache.admit = killing_admit
    with pytest.raises(RuntimeError, match="simulated producer crash"):
        producer.run()
    producer.close()
    assert calls["gen0_train"] >= 1, "crash simulation never fired"

    # The cache holds resident gen0 train shards with no metadata: abandoned.
    cache = ShardCache(cache_dir, quota_bytes=config["stream"]["quota_bytes"])
    debris = cache.db.execute(
        "SELECT COUNT(*) FROM shards WHERE state = 'resident' AND split = 0 AND generation = 0"
    ).fetchone()[0]
    assert debris >= 1
    cache.close()

    # Phase 2: restart — cleanup must retire the debris.  Because recording
    # keys are committed atomically with generation metadata, the abandoned
    # generation consumed nothing durably: it is re-ingested from scratch
    # under the same number, which is exactly-once correct.
    produced = _run_producer(config)
    assert produced >= 1
    cache = ShardCache(cache_dir, quota_bytes=config["stream"]["quota_bytes"])
    generations = [
        row[0]
        for row in cache.db.execute(
            "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
    ]
    assert generations and generations[0] == 0, (
        f"generation 0 must be re-ingested from scratch, got {generations}"
    )
    # Exactly-once: no recording key committed twice.
    dupes = cache.db.execute(
        "SELECT recording_key FROM committed_recordings GROUP BY recording_key HAVING COUNT(*) > 1"
    ).fetchall()
    assert not dupes, f"duplicate committed recording keys: {dupes[:5]}"
    cache.close()


def test_producer_end_to_end_separate_process(tmp_path):
    """User acceptance shape: producer as a separate process, consumer in this
    process advancing generations and sampling from the rolling view."""
    import yaml

    config = _config(
        tmp_path,
        n_subjects=24,
        sessions=1,
        duration_sec=30.0,
        gen_hours=1 / 180,
        val_hours=1 / 360,
        ahead=2,
        quota=256 * 1024**2,
    )
    config_path = tmp_path / "stream.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    env = dict(os.environ)
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "neobert.eeg.producer",
            "--config", str(config_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=str(tmp_path.parent.parent) if False else None,
    )

    cache = ShardCache(tmp_path / "cache", quota_bytes=config["stream"]["quota_bytes"])
    quota_bytes = config["stream"]["quota_bytes"]
    advanced = []
    samples_checked = 0
    quota_max = 0
    deadline = time.monotonic() + 120.0
    try:
        # Keep advancing until the producer process exits: a streaming
        # producer blocks on backpressure when the consumer stops, so the
        # consumer must serve it for the whole finite stream.
        while time.monotonic() < deadline:
            quota_max = max(quota_max, cache.usage_bytes())
            assert cache.usage_bytes() <= quota_bytes, "quota exceeded during streaming"
            advanced_now = False
            view = cache.try_advance()
            if view is not None:
                target = cache.current_generation
                verify_shard_corpus(view, deep=True)
                ds = ShardedEEGDataset(view, split="train", verify=True)
                assert len(ds) > 0
                sample = ds[len(ds) // 2]
                assert torch.isfinite(sample["patches"]).all()
                samples_checked += 1
                advanced.append(target)
                advanced_now = True
            if proc.poll() is not None:
                break
            if not advanced_now:
                time.sleep(0.1)
        assert len(advanced) >= 2, (
            f"consumer advanced only {len(advanced)} generations within deadline"
        )
        assert samples_checked >= 2
    finally:
        try:
            proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        output = proc.stdout.read() if proc.stdout else ""
    assert proc.returncode == 0, f"producer process failed: {output[-2000:]}"
    assert quota_max <= quota_bytes
    cache.close()


def test_concurrent_producers_on_one_cache_forbidden(tmp_path):
    """Two producers on the same cache must not coexist: the flock in the
    cache directory is exclusive for the producer's lifetime."""
    config = _config(tmp_path)
    first = Producer(config)
    try:
        with pytest.raises(ProducerError, match="concurrent producers"):
            Producer(config)
    finally:
        first.close()
    # After close the lock is free again.
    second = Producer(config)
    second.close()
