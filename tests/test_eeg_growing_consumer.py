"""Focused tests for growing-stream consumer, trainer pause/resume, supervisor."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

from neobert.eeg.cache import ShardCache
from neobert.eeg.data import CHANNEL_3D_POSITIONS
from neobert.eeg.pipeline import EEGDataConfig, run_pretraining
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import ShardWriter
from neobert.eeg.streaming import StreamConsumer

ALL_CHANNELS = list(CHANNEL_3D_POSITIONS.keys())
CH19 = ALL_CHANNELS[:19]


def _eeg(n_channels, duration_sec, seed):
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * 256.0))
    t = np.arange(n, dtype=np.float64) / 256.0
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
    return (
        25.0 * np.sin(2.0 * np.pi * 10.0 * t[None, :] + phases)
        + rng.normal(0.0, 4.0, size=(n_channels, n))
    ).astype(np.float32)


def _make_generation(root, generation, *, n_records=3, val=False, seed=0, extra_config=None):
    root = Path(root)
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    base = 900_000 if val else generation * 10_000
    split = "val" if val else "train"
    ds = "growing_val" if val else f"growing_gen{generation}"
    with ShardWriter(
        root,
        config=cfg,
        generation=0 if val else generation,
        manifest_format="jsonl",
        recording_id_start=base,
        window_uid_start=base,
    ) as writer:
        for r in range(n_records):
            writer.add_record(
                _eeg(19, 15.0, seed * 100 + r),
                CH19,
                sfreq=256.0,
                dataset_id=ds,
                subject_id=f"val_s{r}" if val else f"g{generation}_s{r}",
                split=split,
            )
    meta = json.loads((root / "build_meta.json").read_text())
    index_rows = [
        json.loads(line)
        for line in (root / meta["shard_index_file"]).read_text().splitlines()
        if line.strip()
    ]
    recordings = [
        json.loads(line)
        for line in (root / meta["recordings_file"]).read_text().splitlines()
        if line.strip()
    ]
    config = {
        "target_sfreq": meta["target_sfreq"],
        "window_seconds": meta["window_seconds"],
        "window_samples": meta["window_samples"],
        "max_abs_uv": meta["max_abs_uv"],
    }
    config.update(extra_config or {})
    subjects = [
        f"{ds}:{'val' if val else f'g{generation}'}_s{r}" for r in range(n_records)
    ]
    return {
        "root": root,
        "index_rows": index_rows,
        "recordings": recordings,
        "subjects": subjects,
        "config": config,
    }


def _install(cache, generation, info):
    for row in info["index_rows"]:
        cache.admit(
            row,
            payload_src=info["root"] / row["shard_relpath"],
            manifest_src=info["root"] / row["manifest_relpath"],
        )
    cache.register_metadata(
        generation,
        recordings_rows=info["recordings"],
        subjects=info["subjects"],
        config=info["config"],
        shard_relpaths=[r["shard_relpath"] for r in info["index_rows"]],
    )


def _write_status(cache_dir, **fields):
    now = time.time()
    payload = {
        "state": "idle",
        "finished": False,
        "heartbeat_at": now,
        "last_progress_at": now,
        "metrics": {},
    }
    payload.update(fields)
    path = Path(cache_dir) / "producer_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _data_cfg(cache_dir):
    return EEGDataConfig(
        corpus_dir=str(Path(cache_dir) / "view"),
        bucket_batch_sizes={0: 2, 1: 2, 2: 2, 3: 1},
        val_batch_size=2,
        max_windows_per_subject=None,
        num_workers=0,
        pin_memory=False,
        verify_manifest=False,
    )


def _setup_cache(tmp_path, *, install_gen1=False, gen1_catalog=None):
    cache_dir = tmp_path / "cache"
    val = _make_generation(tmp_path / "val_src", 0, n_records=2, val=True, seed=90)
    gen0 = _make_generation(tmp_path / "gen0_src", 0, n_records=3, seed=1)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    _install(cache, -1, val)
    _install(cache, 0, gen0)
    gen1 = None
    if install_gen1:
        gen1 = _make_generation(
            tmp_path / "gen1_src", 1, n_records=3, seed=2,
            extra_config=gen1_catalog,
        )
        _install(cache, 1, gen1)
    cache.close()
    return cache_dir, gen0, gen1


def _stream_cfg(cache_dir, out_dir, *, pause_after=0.05, resume=False, max_steps=100):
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
        "data": {
            "corpus_dir": str(Path(cache_dir) / "view"),
            "bucket_batch_sizes": {0: 2, 1: 2, 2: 2, 3: 1},
            "val_batch_size": 2,
            "max_windows_per_subject": None,
            "num_workers": 0,
            "pin_memory": False,
            "verify_manifest": False,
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
            "eval_interval": 0,
            "save_steps": 0,
            "resume": resume,
            "seed": 7,
            "output_dir": str(out_dir),
        },
        "stream": {
            "cache_dir": str(cache_dir),
            "quota_bytes": 512 * 1024**2,
            "mode": "growing",
            "history_generations": 1,
            "growing": {"pause_after_idle_seconds": pause_after},
            "starvation": {"poll_seconds": 0.01, "producer_heartbeat_timeout": 60.0},
            "eof_policy": "stop",
        },
    }


def _accelerator(out_dir):
    return Accelerator(
        cpu=True,
        mixed_precision="no",
        project_config=ProjectConfiguration(
            str(out_dir), automatic_checkpoint_naming=True
        ),
    )


def test_growing_idle_waits_pauses_and_sealed_eof(tmp_path):
    cache_dir, _gen0, _ = _setup_cache(tmp_path)
    _write_status(cache_dir, state="idle", finished=False)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        growing={"pause_after_idle_seconds": 0.05, "history_generations": 1},
        starvation={"poll_seconds": 0.01, "producer_heartbeat_timeout": 60.0},
    )
    consumer.open()
    assert consumer.generation == 0
    # Open idle producer is not EOF: first poll returns wait.
    assert consumer._poll_cycle(0.0)["action"] == "wait"
    decision = consumer.synchronized_decision(0, distributed=False)
    assert decision["action"] == "paused_for_data"
    assert decision["generation"] == 0
    consumer.apply_cycle_decision(decision, 0)
    assert consumer.state == "training"  # non-terminal pause
    state = consumer.state_dict()
    assert state["stream_state"] == "training"

    _write_status(cache_dir, state="failed", finished=False, error="boom")
    assert consumer._poll_cycle(0.0)["action"] == "error"
    assert "producer failed" in consumer._poll_cycle(0.0)["reason"]

    _write_status(
        cache_dir, state="idle", finished=False, heartbeat_at=time.time() - 120.0,
    )
    consumer.producer_heartbeat_timeout = 60.0
    stale = consumer._poll_cycle(0.0)
    assert stale["action"] == "paused_for_data" and "heartbeat stale" in stale["reason"]
    consumer.apply_cycle_decision(stale, 0)
    assert consumer.state == "training"  # non-terminal, resumable by supervisor

    _write_status(cache_dir, state="idle", finished=True)
    eof = consumer.synchronized_decision(1, distributed=False)
    assert eof["action"] == "eof"
    consumer.apply_cycle_decision(eof, 1)
    assert consumer.state == "eof"
    assert any(r["event"] == "paused_for_data" for r in consumer.ledger_rows())
    cache.close()



def test_growing_startup_awaits_idle_producer_until_complete(tmp_path, monkeypatch):
    import threading
    import neobert.eeg.streaming as streaming_mod

    cache_dir = tmp_path / "cache"
    val = _make_generation(tmp_path / "val_src", 0, n_records=2, val=True, seed=90)
    gen0 = _make_generation(tmp_path / "gen0_src", 0, n_records=3, seed=1)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    _install(cache, -1, val)
    # Register gen0 metadata first but leave its shards non-resident.
    cache.register_metadata(
        0,
        recordings_rows=gen0["recordings"],
        subjects=gen0["subjects"],
        config=gen0["config"],
        shard_relpaths=[r["shard_relpath"] for r in gen0["index_rows"]],
    )
    _write_status(cache_dir, state="idle", finished=False)

    real_sleep = time.sleep
    real_time = time
    monkeypatch.setattr(
        streaming_mod, "time",
        type("T", (), {
            "sleep": staticmethod(lambda _s: real_sleep(0.01)),
            "monotonic": staticmethod(real_time.monotonic),
            "time": staticmethod(real_time.time),
        })(),
    )
    errors = []

    def produce_gen0():
        try:
            real_sleep(0.05)
            with ShardCache(cache_dir, quota_bytes=512 * 1024**2) as producer_cache:
                for row in gen0["index_rows"]:
                    producer_cache.admit(
                        row,
                        payload_src=gen0["root"] / row["shard_relpath"],
                        manifest_src=gen0["root"] / row["manifest_relpath"],
                    )
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    thread = threading.Thread(target=produce_gen0)
    thread.start()
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        growing={"pause_after_idle_seconds": 10.0},
        startup_timeout=3.0,
    )
    try:
        consumer.open()
        assert consumer.generation == 0
    finally:
        consumer.cache.close()
        thread.join(timeout=5.0)
    assert not errors


@pytest.mark.parametrize("exact", [False, True])
def test_growing_trainer_pauses_checkpoints_and_resumes_clean(tmp_path, exact):
    cache_dir = tmp_path / "cache"
    val = _make_generation(tmp_path / "val_src", 0, n_records=2, val=True, seed=90)
    gen0 = _make_generation(tmp_path / "gen0_src", 0, n_records=3, seed=1)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    _install(cache, -1, val)
    _install(cache, 0, gen0)
    cache.close()
    _write_status(cache_dir, state="idle", finished=False)

    out_dir = tmp_path / "out"
    cfg = _stream_cfg(cache_dir, out_dir, pause_after=0.03, max_steps=100)
    cfg["stream"]["recovery"] = {"exact_resume": exact}
    cfg["stream"]["watchdog"] = {
        "heartbeat_timeout_seconds": 120,
        "no_progress_timeout_seconds": 1800,
        "supervisor_max_wait_seconds": 7200,
    }
    trainer = run_pretraining(cfg, accelerator=_accelerator(out_dir))
    assert trainer.exited_paused is True
    assert trainer.global_step > 0
    marker_path = out_dir / "paused_for_data.json"
    assert marker_path.is_file()
    marker = json.loads(marker_path.read_text())
    assert marker == {
        "state": "paused_for_data",
        "generation": 0,
        "step": trainer.global_step,
    }
    committed = out_dir / "latest_checkpoint" / "COMMITTED"
    assert committed.is_file()
    trainer_state = json.loads((out_dir / "trainer_state.json").read_text())
    assert trainer_state["stream_state"]["generation"] == 0
    assert trainer_state["stream_state"]["stream_state"] == "training"

    # New complete generation arrives with catalog metadata, then producer seals.
    gen1 = _make_generation(
        tmp_path / "gen1_src", 1, n_records=3, seed=2,
        extra_config={
            "catalog_hash": "catalog-gen1", "sequence": "seq-7",
            "campaign": "growing-test",
        },
    )
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    _install(cache, 1, gen1)
    cache.close()
    _write_status(cache_dir, state="idle", finished=True)

    cfg_resume = _stream_cfg(cache_dir, out_dir, pause_after=0.03, resume=True, max_steps=100)
    cfg_resume["stream"]["recovery"] = {"exact_resume": exact}
    cfg_resume["stream"]["watchdog"] = dict(cfg["stream"]["watchdog"])
    cfg_resume["trainer"]["stream_watchdog"] = {
        "heartbeat_timeout_seconds": 120,
        "no_progress_timeout_seconds": 604800,
    }
    resumed = run_pretraining(cfg_resume, accelerator=_accelerator(out_dir))
    assert resumed.config_fingerprint == trainer_state["config_fingerprint"]
    assert resumed.stream_consumer.progress_timeout == 604800
    assert resumed.stream_consumer.producer_heartbeat_timeout == 120
    assert resumed.global_step >= trainer.global_step
    assert not marker_path.exists(), "resume marker was not cleared"
    state2 = json.loads((out_dir / "trainer_state.json").read_text())
    assert state2["stream_state"]["generation"] >= 1
    rows = [
        json.loads(line)
        for line in (out_dir / "stream_ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(r.get("catalog_hash") == "catalog-gen1" for r in rows)
    assert any(r.get("sequence") == "seq-7" for r in rows)



def test_growing_producer_metrics_snapshot_and_trainer_logging(tmp_path):
    from types import SimpleNamespace
    from neobert.eeg.trainer import EEGTrainer

    cache_dir, _gen0, _ = _setup_cache(tmp_path)
    metrics = {
        "catalog_polls": 7,
        "catalog_ready": 3,
        "catalog_pending": 2,
        "admitted_batches": 4,
        "admitted_shards": 8,
        "admitted_windows": 40,
        "new_windows": 30,
        "growth_windows": 20,
        "new_windows_per_hour": 15.5,
        "growth_windows_per_hour": 10.25,
        "bytes_admitted": 12345,
        "validation_windows": 5,
        "train_windows": 25,
        "next_generation": 2,
        "qc_accepted_windows": 100,
        "admitted_bytes_total": 999,
        "catalog_sequence": "ignore-non-numeric",
    }
    _write_status(cache_dir, state="idle", finished=True, metrics=metrics)
    (cache_dir / "producer_state.json").write_text(json.dumps({
        "next_window_uid": 77, "growing_metrics": {"catalog_polls": 1, "growth_batches": 9}
    }))
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        growing={"pause_after_idle_seconds": 10},
    )
    consumer.open()
    snap = consumer.status_snapshot()
    assert snap["catalog/polls"] == 7.0
    assert snap["stream/next_window_uid"] == 77.0
    assert snap["growth/growth_batches"] == 9.0
    assert snap["catalog/ready"] == 3.0
    assert snap["catalog/pending"] == 2.0
    assert snap["growth/admitted_batches"] == 4.0
    assert snap["growth/admitted_shards"] == 8.0
    assert snap["growth/admitted_windows"] == 40.0
    assert snap["growth/new_windows"] == 30.0
    assert snap["growth/growth_windows"] == 20.0
    assert snap["growth/new_windows_per_hour"] == 15.5
    assert snap["growth/growth_windows_per_hour"] == 10.25
    assert snap["growth/bytes_admitted"] == 12345.0
    assert snap["growth/validation_windows"] == 5.0
    assert snap["growth/train_windows"] == 25.0
    assert snap["stream/next_generation"] == 2.0
    assert snap["stream/qc_accepted_windows"] == 100.0
    assert snap["stream/admitted_bytes_total"] == 999.0
    assert snap["producer_finished"] == 1.0
    assert snap["producer_heartbeat_age_seconds"] >= 0.0
    assert "catalog_sequence" not in snap

    fake_trainer = SimpleNamespace(
        stream_consumer=consumer,
        _exposure={},
        _exposure_window_sum=0,
        exposure_max_valid_tokens=0,
        max_steps=0,
    )
    payload = {}
    EEGTrainer._stream_log_metrics(fake_trainer, payload)
    assert payload["catalog/polls"] == 7.0
    assert payload["growth/admitted_batches"] == 4.0
    assert payload["growth/bytes_admitted"] == 12345.0
    assert payload["stream/next_generation"] == 2.0
    assert payload["stream/producer_finished"] == 1.0
    assert "stream/catalog/polls" not in payload
    assert "stream/growth/admitted_batches" not in payload
    cache.close()


def test_legacy_stream_still_replay_pads(tmp_path):
    cache_dir, _gen0, _ = _setup_cache(tmp_path)
    _write_status(cache_dir, state="idle", finished=False)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "legacy_ledger.jsonl",
    )
    consumer.open()
    assert consumer.growing is False
    cycle_before = consumer.cycle
    changed = consumer.cycle_end(global_step=0)
    assert changed is False
    assert consumer.cycle == cycle_before + 1
    assert consumer.state == "starved"
    cache.close()


def _load_supervisor():
    path = Path(__file__).resolve().parents[1] / "scripts" / "rcist" / "growing_supervisor.py"
    spec = importlib.util.spec_from_file_location("growing_supervisor", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_supervisor_resumes_preexisting_paused_marker(tmp_path, monkeypatch):
    mod = _load_supervisor()
    cache_dir, _gen0, _ = _setup_cache(
        tmp_path, install_gen1=True,
        gen1_catalog={"catalog_hash": "cat-sup", "sequence": "seq-sup"},
    )
    _write_status(cache_dir, state="idle", finished=False)
    out = tmp_path / "out"
    checkpoint = out / "checkpoints" / "checkpoint_00000003_test"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text("{}")
    (checkpoint / "COMMITTED").write_text(
        __import__("hashlib").sha256(b"{}").hexdigest()
    )
    (out / "latest_checkpoint").symlink_to(checkpoint)
    marker = out / "paused_for_data.json"
    marker.write_text(json.dumps({
        "state": "paused_for_data", "generation": 0, "step": 3,
    }))

    calls = []

    def fake_run(argv):
        calls.append(list(argv))
        marker.unlink()  # trainer clears the marker once resume starts
        return 0

    monkeypatch.setattr(mod, "_run", fake_run)
    rc = mod.main([
        "--cache-dir", str(cache_dir),
        "--output-dir", str(out),
        "--poll-seconds", "0.01",
        "--heartbeat-timeout", "5",
        "--", "/tmp/python", "train.py", "--config", "c.yaml",
    ])
    assert rc == 0
    assert calls == [[
        "/tmp/python", "train.py", "--config", "c.yaml",
        "--set", "trainer.resume=true",
    ]], "pre-existing marker must resume directly, never launch fresh"


def test_supervisor_waits_for_generation_then_relaunches(tmp_path, monkeypatch):
    mod = _load_supervisor()
    cache_dir, _gen0, _ = _setup_cache(tmp_path)
    _write_status(cache_dir, state="idle", finished=False)
    out = tmp_path / "out"
    checkpoint = out / "checkpoints" / "checkpoint_00000002_test"
    checkpoint.mkdir(parents=True)
    (checkpoint / "COMMITTED").write_text("ok")
    (out / "latest_checkpoint").symlink_to(checkpoint)
    marker = out / "paused_for_data.json"
    marker.write_text(json.dumps({
        "state": "paused_for_data", "generation": 0, "step": 2,
    }))

    polls = {"n": 0}

    def fake_next(cache_root, paused_gen):
        polls["n"] += 1
        return 1 if polls["n"] >= 3 else None

    calls = []

    def fake_run(argv):
        calls.append(list(argv))
        marker.unlink()
        return 0

    monkeypatch.setattr(mod, "_next_complete_generation", fake_next)
    monkeypatch.setattr(mod, "_run", fake_run)
    rc = mod.main([
        "--cache-dir", str(cache_dir),
        "--output-dir", str(out),
        "--poll-seconds", "0.01",
        "--heartbeat-timeout", "5",
        "--", "trainer", "--x", "1",
    ])
    assert rc == 0
    assert polls["n"] >= 3
    assert calls == [["trainer", "--x", "1", "--set", "trainer.resume=true"]]


def test_supervisor_rejects_uncommitted_or_failed_producer(tmp_path, monkeypatch):
    mod = _load_supervisor()
    cache_dir, _gen0, _ = _setup_cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    marker = out / "paused_for_data.json"
    marker.write_text(json.dumps({
        "state": "paused_for_data", "generation": 0, "step": 1,
    }))
    called = []
    monkeypatch.setattr(mod, "_run", lambda argv: called.append(argv) or 0)
    with pytest.raises(RuntimeError, match="latest checkpoint"):
        mod.main([
            "--cache-dir", str(cache_dir), "--output-dir", str(out),
            "--", "trainer",
        ])
    assert not called

    checkpoint = out / "checkpoints" / "checkpoint_00000001_test"
    checkpoint.mkdir(parents=True)
    (checkpoint / "COMMITTED").write_text("ok")
    (out / "latest_checkpoint").symlink_to(checkpoint)
    _write_status(cache_dir, state="failed", finished=False, error="dead")
    with pytest.raises(RuntimeError, match="producer failed"):
        mod.main([
            "--cache-dir", str(cache_dir), "--output-dir", str(out),
            "--poll-seconds", "0.01", "--heartbeat-timeout", "0.1", "--", "trainer",
        ])
    assert not called


# ---------------------------------------------------------------------------
# P0 consumer / supervisor defensive status handling


def test_growing_consumer_tolerates_corrupt_status_and_bad_heartbeat_types(tmp_path):
    _setup_cache(tmp_path, install_gen1=False)
    cache_dir = tmp_path / "cache"
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        growing={"pause_after_idle_seconds": 30.0, "history_generations": 1},
        starvation={"producer_heartbeat_timeout": 60.0},
    )
    try:
        (cache_dir / "producer_status.json").write_text("{not json", encoding="utf-8")
        (cache_dir / "producer_state.json").write_text(json.dumps({
            "state": "idle", "finished": False, "heartbeat_at": time.time(),
        }), encoding="utf-8")
        assert consumer._producer_status() == {}

        (cache_dir / "producer_status.json").write_text('["bad"]', encoding="utf-8")
        assert consumer._producer_status() == {}

        (cache_dir / "producer_status.json").write_text(json.dumps({
            "state": "idle", "finished": False, "heartbeat_at": "abc",
        }), encoding="utf-8")
        (cache_dir / "producer_state.json").unlink()
        assert consumer._producer_status() == {}

        (cache_dir / "producer_status.json").write_text(json.dumps({
            "state": "retry_wait", "finished": False, "heartbeat_at": time.time(),
            "error": "transient leftover from old version",
        }), encoding="utf-8")
        assert consumer._producer_status() == {}

        (cache_dir / "producer_status.json").write_text(json.dumps({
            "state": "failed", "finished": False, "fatal_error": "corrupt ledger",
            "heartbeat_at": time.time(),
        }), encoding="utf-8")
        st = consumer._producer_status()
        assert st["action"] == "error" and "corrupt ledger" in st["reason"]
    finally:
        cache.close()


def test_growing_supervisor_waits_through_stale_heartbeat_and_bad_json(tmp_path, monkeypatch):
    mod = _load_supervisor()
    cache_dir = tmp_path / "cache"
    out = tmp_path / "out"
    ckpt = out / "checkpoints" / "checkpoint_00000001_test"
    ckpt.mkdir(parents=True)
    (ckpt / "COMMITTED").write_text("ok", encoding="utf-8")
    out.mkdir(exist_ok=True)
    (out / "latest_checkpoint").symlink_to(ckpt)
    (out / "paused_for_data.json").write_text(json.dumps({
        "state": "paused_for_data", "generation": 0, "step": 1,
    }), encoding="utf-8")

    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "producer_status.json").write_text("{broken", encoding="utf-8")
    _write_status(
        cache_dir, state="idle", finished=False, heartbeat_at=time.time() - 99999,
    )

    polls = {"n": 0}
    calls = []

    def fake_next(cdir, paused_gen):
        polls["n"] += 1
        return 1 if polls["n"] >= 3 else None

    def fake_run(argv):
        calls.append(list(argv))
        (out / "paused_for_data.json").unlink(missing_ok=True)
        return 0

    monkeypatch.setattr(mod, "_next_complete_generation", fake_next)
    monkeypatch.setattr(mod, "_run", fake_run)

    rc = mod.main([
        "--cache-dir", str(cache_dir), "--output-dir", str(out),
        "--poll-seconds", "0.01", "--heartbeat-timeout", "0.05", "--", "trainer",
    ])
    assert rc == 0
    assert polls["n"] >= 3
    assert len(calls) == 1 and calls[0][-2:] == ["--set", "trainer.resume=true"]


# ---------------------------------------------------------------------------
# Stage 1/2: durable checkpoint pin exact resume, unified starvation policy,
# and resume immediate advance after paused_for_data.


def test_durable_checkpoint_pin_exact_resume_after_restart(tmp_path):
    from neobert.eeg.streaming import StreamStateError

    cache_dir = tmp_path / "cache"
    val = _make_generation(tmp_path / "val_src", 0, n_records=2, val=True, seed=90)
    gens = {
        g: _make_generation(tmp_path / f"gen{g}_src", g, n_records=4, seed=g + 1)
        for g in range(3)
    }
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    _install(cache, -1, val)
    for g in range(3):
        _install(cache, g, gens[g])
    cache.close()

    rec_cfg = {"pin_checkpoint_generation": True, "exact_resume": True}
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        recovery=rec_cfg,
    )
    consumer.open()
    assert consumer.generation == 0
    consumer.cycle = 1
    consumer.step_offset = 2
    consumer.open()
    ref_plan = list(consumer.sampler)
    assert ref_plan
    pin = consumer.pin_checkpoint_snapshot(11, pin_id="ckpt_11", owner="test")
    assert pin is not None and pin["generation"] == 0 and pin["checkpoint_step"] == 11
    state = consumer.state_dict()
    state.update(snapshot_pin_id=pin["pin_id"], checkpoint_step=11, snapshot_generation=0,
                 snapshot_sha256=hashlib.sha256(json.dumps(consumer.dataset.meta, sort_keys=True).encode()).hexdigest())
    # Another process advances the live cache pointer well past the checkpoint.
    cache.advance_generation(1)
    cache.advance_generation(2)
    assert cache.current_generation == 2
    cache.close()

    cache2 = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    resumed = StreamConsumer(
        cache2, _data_cfg(cache_dir), tmp_path / "resume_ledger.jsonl",
        recovery=rec_cfg,
    )
    resumed.load_state_dict(state, global_step=11)
    assert resumed.generation == 0
    assert resumed.cycle == 1 and resumed.step_offset == 2
    assert cache2.current_generation == 2  # live pointer not rolled backwards
    assert list(resumed.sampler) == ref_plan
    assert resumed._paused_for_data is False
    with pytest.raises(StreamStateError, match="SHA-256"):
        resumed.load_state_dict(dict(state, snapshot_sha256="0" * 64), global_step=11)
    resumed.load_state_dict(state, global_step=11)
    for target in (1, 2):
        assert resumed.cycle_end(global_step=11 + target)
        assert resumed.generation == target and cache2.current_generation == 2

    # A checkpoint whose step does not match the pin must fail loud under
    # exact_resume rather than silently jumping generations.
    with pytest.raises(StreamStateError, match="durable snapshot pin"):
        resumed.load_state_dict(state, global_step=999)

    # Without exact_resume, a pin mismatch falls back to normal jump policy.
    relaxed = StreamConsumer(
        cache2, _data_cfg(cache_dir), tmp_path / "relaxed_ledger.jsonl",
        recovery={"pin_checkpoint_generation": True, "exact_resume": False},
    )
    relaxed.load_state_dict(state, global_step=999)
    assert relaxed.generation == 2 and relaxed.step_offset == 0
    assert any(r["event"] == "generation_jump" for r in relaxed.ledger_rows())
    cache2.close()


def test_growing_starvation_unified_policies_and_pause_state_consistency(tmp_path):
    from neobert.eeg.cache import GenerationStarvationError

    # 1) bounded_replay after_limit=pause works in growing mode even with a long
    #    pause_after_idle_seconds grace, and _paused_for_data resets on advance.
    cache_dir, _, _ = _setup_cache(tmp_path / "bounded")
    _write_status(cache_dir, state="idle", finished=False)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    c = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "bounded_ledger.jsonl",
        growing={"pause_after_idle_seconds": 600.0},
        starvation={
            "policy": "bounded_replay", "max_replay_cycles": 2,
            "after_limit": "pause", "poll_seconds": 0.01,
            "producer_heartbeat_timeout": 60.0,
        },
    )
    c.open()
    for expected_replay in (1, 2):
        d = c.synchronized_decision(0, distributed=False)
        assert d["action"] == "replay" and d["replay_count"] == expected_replay
        c.apply_cycle_decision(d, 0)
        assert c._paused_for_data is False
    d = c.synchronized_decision(0, distributed=False)
    assert d["action"] == "paused_for_data"
    c.apply_cycle_decision(d, 0)
    assert c._paused_for_data is True and c.state not in ("eof", "error", "stop")
    assert c.state_dict()["paused_for_data"] is True

    # Advance clears pause flag; replay also clears pause flag.
    c.apply_cycle_decision({"action": "replay", "replay_count": 1}, 0)
    assert c._paused_for_data is False and c.state == "starved"
    c.apply_cycle_decision(d, 0)
    assert c._paused_for_data is True
    gen1 = _make_generation(tmp_path / "bounded_gen1_src", 1, n_records=2, seed=5)
    _install(c.cache, 1, gen1)
    adv = c.synchronized_decision(0, distributed=False)
    assert adv["action"] == "advance"
    c.apply_cycle_decision(adv, 0)
    assert c._paused_for_data is False and c.state == "training" and c.generation == 1
    cache.close()

    # 2) Explicit replay / stop policies are honored in growing mode.
    for policy, expected in (("replay", "replay"), ("stop", "stop")):
        cdir, _, _ = _setup_cache(tmp_path / f"p_{policy}")
        _write_status(cdir, state="idle", finished=False)
        sc = ShardCache(cdir, quota_bytes=512 * 1024**2)
        consumer = StreamConsumer(
            sc, _data_cfg(cdir), tmp_path / f"{policy}_ledger.jsonl",
            growing={"pause_after_idle_seconds": 600.0},
            starvation={"policy": policy, "poll_seconds": 0.01, "producer_heartbeat_timeout": 60.0},
        )
        consumer.open()
        decision = consumer.synchronized_decision(0, distributed=False)
        assert decision["action"] == expected
        if policy == "stop":
            with pytest.raises(GenerationStarvationError):
                consumer.cycle_end(0)
            assert consumer.state == "stop"
        sc.close()


def test_resume_from_paused_state_immediately_advances_to_ready_generation(tmp_path):
    cache_dir, _, _ = _setup_cache(tmp_path)
    _write_status(cache_dir, state="idle", finished=False)
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        growing={"pause_after_idle_seconds": 0.01},
        starvation={"poll_seconds": 0.01, "producer_heartbeat_timeout": 60.0},
    )
    consumer.open()
    assert consumer.generation == 0
    consumer.apply_cycle_decision(
        {"action": "paused_for_data", "reason": "idle", "generation": 0}, 0
    )
    assert consumer._paused_for_data is True
    state = consumer.state_dict()
    assert state["paused_for_data"] is True
    cache.close()

    # Producer finishes generation 1 while trainer is paused; cache pointer
    # stays at 0 because only the trainer advances it.
    gen1 = _make_generation(tmp_path / "gen1_src", 1, n_records=3, seed=2)
    with ShardCache(cache_dir, quota_bytes=512 * 1024**2) as pc:
        _install(pc, 1, gen1)
        assert pc.current_generation == 0

    r_cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    resumed = StreamConsumer(
        r_cache, _data_cfg(cache_dir), tmp_path / "resume_ledger.jsonl",
        growing={"pause_after_idle_seconds": 0.01},
        starvation={"poll_seconds": 0.01, "producer_heartbeat_timeout": 60.0},
    )
    resumed.load_state_dict(state, global_step=5)
    assert resumed.generation == 1
    assert r_cache.current_generation == 1
    assert resumed.cycle == 0 and resumed.step_offset == 0
    assert resumed._paused_for_data is False and resumed.state == "training"
    rows = resumed.ledger_rows()
    jumps = [r for r in rows if r["event"] == "generation_jump"]
    assert jumps and jumps[-1]["from_generation"] == 0 and jumps[-1]["to_generation"] == 1
    resume_rows = [r for r in rows if r["event"] == "resume"]
    assert resume_rows and resume_rows[-1]["generation"] == 1
    assert len(list(resumed.loader)) > 0
    r_cache.close()


def test_growing_consumer_ready_buffer_tokens_and_consumption_status(tmp_path):
    cache_dir = tmp_path / "cache"
    gen0 = _make_generation(
        tmp_path / "g0", 0, n_records=3, seed=1, extra_config={"valid_tokens": 100000}
    )
    gen1 = _make_generation(
        tmp_path / "g1", 1, n_records=3, seed=2, extra_config={"valid_tokens": 250000}
    )
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    val = _make_generation(tmp_path / "val_src", 0, n_records=2, val=True, seed=90)
    _install(cache, -1, val)
    _install(cache, 0, gen0)
    cache.advance_generation(0)
    _install(cache, 1, gen1)

    consumer = StreamConsumer(
        cache, _data_cfg(cache_dir), tmp_path / "ledger.jsonl",
        growing={"poll_seconds": 0.01, "pause_after_idle_seconds": 5.0},
        starvation={"poll_seconds": 0.01, "producer_heartbeat_timeout": 60.0},
    )
    try:
        consumer.open()
        assert consumer.generation == 0
        snap = consumer.status_snapshot()
        assert snap["ready_buffer_tokens"] == 250000
        assert snap["ready_buffer_generations"] == 1

        consumer.publish_consumption(500000, 25000.0, global_step=7)
        raw = json.loads((cache_dir / "consumer_status.json").read_text(encoding="utf-8"))
        assert raw["global_valid_tokens_per_sec"] == 25000.0
        assert raw["valid_tokens_consumed"] == 500000
        assert raw["generation"] == 0 and raw["global_step"] == 7
        snap2 = consumer.status_snapshot()
        assert snap2["consumed_valid_tokens_per_second"] == 25000.0
        assert snap2["buffer_remaining_seconds"] == pytest.approx(10.0)
    finally:
        cache.close()


def test_checkpoint_publication_interruptions_keep_resolvable_pins(tmp_path, monkeypatch):
    from neobert.eeg import checkpoint
    from neobert.eeg.cache import InfraError
    from neobert.eeg.shards import verify_shard_corpus

    cache_dir, _, _ = _setup_cache(tmp_path, install_gen1=True)
    out = tmp_path / "out"
    cfg = _stream_cfg(cache_dir, out, max_steps=2)
    cfg["stream"]["recovery"] = {"exact_resume": True}
    cfg["trainer"]["save_steps"] = 2
    acc = _accelerator(out)
    acc.project_configuration.total_limit = 1
    trainer = run_pretraining(cfg, accelerator=acc)
    sc = trainer.stream_consumer
    cache = sc.cache
    latest = out / "latest_checkpoint"

    def validate_latest():
        target = latest.resolve(strict=True)
        checkpoint.validate(target)
        saved = json.loads((target / "trainer_state.json").read_text())
        state = saved["stream_state"]
        assert state["snapshot_pin_id"] == target.name
        assert state["snapshot_sha256"] == saved["contract"]["membership"]
        assert state["checkpoint_step"] == saved["step"]
        path = sc.resume_view(state, saved["step"])
        assert path.name == target.name
        verify_shard_corpus(path, deep=True)
        return target

    original = validate_latest()
    with pytest.raises(InfraError, match="already allocated"):
        cache.pin_snapshot(0, pin_id=original.name)
    assert sc.cycle_end(trainer.global_step)
    trainer.epoch = trainer.epoch_step = 0
    real_link = checkpoint._link
    for after in (False, True):
        def interrupted_link(target, link):
            if link == latest:
                if after:
                    real_link(target, link)
                raise OSError("interrupted switch")
            real_link(target, link)

        with monkeypatch.context() as mp:
            mp.setattr(checkpoint, "_link", interrupted_link)
            with pytest.raises(OSError, match="interrupted switch"):
                trainer._save_state()
        assert (validate_latest() == original) is not after
        assert cache.get_snapshot_pin(original.name)["generation"] == 0
        if not after:
            cfg["trainer"]["resume"] = True
            restored = run_pretraining(cfg, accelerator=_accelerator(out))
            assert restored.stream_consumer.generation == 0
            assert restored.stream_consumer.cache.current_generation == 1
            restored.stream_consumer.cache.close()
    trainer._save_state()
    final = validate_latest()
    assert [row["pin_id"] for row in cache.list_snapshot_pins()] == [final.name]
    assert not original.exists()
    cache.close()


def test_pin_rename_failure_leaves_previous_snapshot(tmp_path, monkeypatch):
    import os
    cache_dir, _, _ = _setup_cache(tmp_path)
    with ShardCache(cache_dir, quota_bytes=512 * 1024**2) as cache:
        cache.advance_generation(0)
        previous = cache.pin_snapshot(0, "old", checkpoint_step=4)
        rename = os.rename
        def fail_new(src, dst):
            if Path(dst).name == "new":
                raise OSError("pin rename")
            return rename(src, dst)
        monkeypatch.setattr(os, "rename", fail_new)
        with pytest.raises(OSError, match="pin rename"):
            cache.pin_snapshot(0, "new", checkpoint_step=5)
        assert cache.get_snapshot_pin("new") is None
        assert cache.get_snapshot_pin("old") == previous
        assert (Path(previous["path"]) / "build_meta.json").is_file()


def test_startup_reservoir_gate_and_eof(tmp_path):
    from neobert.eeg.stream_config import resolve_token_buffer_config
    from neobert.eeg.cache import GenerationStarvationError
    with pytest.raises(ValueError, match="max_prefetch"):
        resolve_token_buffer_config({"buffer": {"min_startup_generations": 3}, "max_prefetch_ahead": 2})
    with pytest.raises(ValueError, match="quota_bytes"):
        resolve_token_buffer_config({"buffer": {"min_startup_generations": 2}, "quota_bytes": 100,
                                     "generation_max_bytes": 60})
    with pytest.raises(ValueError, match="startup_tokens"):
        resolve_token_buffer_config({"buffer": {"startup_seconds": 6000}})
    cache_dir = tmp_path / "cache"
    with ShardCache(cache_dir, quota_bytes=512 * 1024**2) as cache:
        _install(cache, -1, _make_generation(tmp_path / "v", 0, val=True))
        buf = dict(startup_seconds=2, reference_tokens_per_second=100, min_startup_generations=2)
        def consumer(**options):
            return StreamConsumer(cache, _data_cfg(cache_dir), tmp_path / "ledger", growing=True,
                                  buffer={**buf, **options}, startup_timeout=0.01)
        waiting = consumer()
        _write_status(cache_dir, finished=True, sealed=True)
        with pytest.raises(GenerationStarvationError, match="without usable"):
            waiting.open()
        _write_status(cache_dir)
        _install(cache, 0, _make_generation(tmp_path / "g0", 0, extra_config={"valid_tokens": 130}))
        assert not waiting._startup_decision()
        assert not consumer(startup_tokens=100)._startup_decision()
        assert not consumer(min_startup_generations=1)._startup_decision()
        assert not (cache_dir / "view").exists()
        _install(cache, 1, _make_generation(tmp_path / "g1", 1, extra_config={"valid_tokens": 70}))
        with pytest.raises(GenerationStarvationError, match="unreachable startup"):
            consumer(startup_tokens=201).open()
        waiting.open()
        assert waiting.generation == 0
        # A prepublished view does not waive the fresh-run gate.
        degraded = consumer(startup_tokens=201)
        assert not degraded._startup_decision()
        _write_status(cache_dir, finished=True, sealed=True)
        degraded.open()
        assert degraded.generation == 0


@pytest.mark.parametrize("progress_age,heartbeat_age,reason", [
    (604799, 0, None),
    (604800, 0, "progress timeout"),
    (604801, 0, "progress timeout"),
    (0, 120, "heartbeat stale"),
])
def test_consumer_seven_day_watchdog_boundaries(tmp_path, monkeypatch, progress_age, heartbeat_age, reason):
    import neobert.eeg.streaming as streaming
    now = 2 * 604800
    monkeypatch.setattr(streaming.time, "time", lambda: now)
    with ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2) as cache:
        _write_status(cache.root_dir, heartbeat_at=now - heartbeat_age,
                      last_progress_at=now - progress_age)
        consumer = StreamConsumer(
            cache, _data_cfg(cache.root_dir), tmp_path / "ledger", growing=True,
            watchdog={"heartbeat_timeout_seconds": 120, "no_progress_timeout_seconds": 604800},
        )
        decision = consumer._producer_status()
        if reason is None:
            assert decision == {}
        else:
            assert decision["action"] == "paused_for_data"
            assert reason in decision["reason"]


@pytest.mark.parametrize("mode,reason", [
    ("missing", "maximum wait"), ("stale", "maximum wait"),
    ("stalled", "no progress"), ("downloading", "maximum wait"),
])
@pytest.mark.parametrize("no_progress,max_wait", [(4, 9), (604800, 604800), (604800, 1209600)])
def test_supervisor_deadlines_without_sleep(tmp_path, monkeypatch, mode, reason, no_progress, max_wait):
    from types import SimpleNamespace
    supervisor = _load_supervisor()
    now = [0.0]
    clock = lambda: now[0]
    def advance(seconds):
        now[0] += seconds
    def status(_):
        if mode == "missing":
            return None
        return {"heartbeat_at": -100 if mode == "stale" else clock(),
                "last_progress_at": clock() if mode == "downloading" else 0}
    monkeypatch.setattr(supervisor, "time", SimpleNamespace(time=clock, monotonic=clock, sleep=advance))
    monkeypatch.setattr(supervisor, "_producer_status", status)
    expected = "maximum wait" if mode == "stalled" and max_wait <= no_progress else reason
    with pytest.raises(RuntimeError, match=expected):
        supervisor._wait_for_next_generation(tmp_path, 0, min(no_progress, max_wait) / 4,
                                             2, no_progress, max_wait)
    assert now[0] == (no_progress if mode == "stalled" else max_wait)


def test_regular_session_surfaces_heartbeat_exception(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from neobert.eeg.acquisition_session import AcquisitionSession
    with ShardCache(tmp_path, quota_bytes=1 << 27) as cache:
        producer = SimpleNamespace(cache=cache, cache_dir=tmp_path, state_path=tmp_path / "state",
                                   stream_cfg={"heartbeat_interval_seconds": 0.001})
        session = AcquisitionSession(producer)
        entered = threading.Event()
        def beat():
            if threading.current_thread() is not threading.main_thread():
                entered.set()
                raise ValueError("bad heartbeat payload")
        monkeypatch.setattr(session, "_beat", beat)
        with pytest.raises(ValueError, match="bad heartbeat"):
            with session.running():
                assert entered.wait(2)
