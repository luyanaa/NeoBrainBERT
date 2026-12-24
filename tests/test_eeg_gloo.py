"""Two actual CPU ranks; neither the exposure collective nor Accelerate is mocked."""
import json
import os
import socket
import time
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, ProjectConfiguration

from neobert.eeg.cache import ShardCache
from neobert.eeg.streaming import StreamConsumer
from neobert.eeg.trainer import build_trainer
from .test_eeg_streaming import _data_cfg, _make_stream_cfg


def _worker(rank, root, port):
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank),
        WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    torch.set_num_threads(1)
    output = root / "out"
    cache_dir = root / "cache"
    accelerator = Accelerator(
        cpu=True, mixed_precision="no",
        project_config=ProjectConfiguration(str(output), automatic_checkpoint_naming=True),
        kwargs_handlers=[InitProcessGroupKwargs(backend="gloo", timeout=timedelta(seconds=30))],
    )
    try:
        assert dist.get_backend() == "gloo" and accelerator.num_processes == 2
        cfg = _make_stream_cfg(cache_dir, output)
        cfg.pop("stream")
        trainer = build_trainer(cfg, accelerator=accelerator)
        trainer.objective, trainer.optimizer, trainer.scheduler = accelerator.prepare(
            trainer.objective, trainer.optimizer, trainer.scheduler)
        param = next(trainer.objective.parameters())
        initial = param.detach().clone()
        tracker = trainer._exposure_tracker
        tracker.observe(np.array([1, 4 + rank]), np.array([2, 2 + rank]), 10 + rank, rank,
                        dataset_ids=np.array([0, 65 + rank]), tokens_per_draw=np.array([3, 7 + rank]),
                        fresh=np.array([True, False]))
        trainer._data_wait_seconds = 0.5 + rank
        trainer._interval_draws = {1: 3, 4 + rank: 7 + rank}
        assert trainer._first_exposure_tokens() == 18  # UID 1 on both ranks
        trainer._interval_draws = {1: 3, 4 + rank: 7 + rank}
        assert trainer._first_exposure_tokens() == 0
        trainer.global_step = 1
        mask_rng = trainer.generator.get_state()
        trainer._save_state()
        # Cover unequal tails, a rank with no contributions and a second
        # histogram chunk. Never reduce the previously committed totals again.
        if rank:
            tracker.observe(np.array([(1 << 20) + 3]), None, 7, 2)
        summary = trainer._merge_exposure()
        assert summary["valid_tokens"] == 28 and summary["samples"] == 5
        assert summary["unique_subjects_seen"] == 2
        assert summary["new_subject_fraction"] == .5
        assert summary["new_window_fraction"] == .5
        assert summary["new_token_fraction"] == 6 / 21
        assert summary["dataset_exposure"]["0"] == {"samples": 2, "valid_tokens": 6}
        assert summary["dataset_exposure"]["66"]["valid_tokens"] == 8
        assert summary["max_subject_exposure"] == 3
        assert summary["max_window_exposure"] == 2
        assert summary["unique_windows_seen"] == 4
        assert summary["padded_tokens"] == 3 and summary["data_wait_seconds"] == 2
        assert trainer._merge_exposure() == summary
        trainer.generator.manual_seed(100)
        with torch.no_grad():
            param.add_(1)
        trainer._load_state()
        assert torch.equal(initial, param)
        assert torch.equal(mask_rng, trainer.generator.get_state())
        np.testing.assert_array_equal(trainer._exposure["window_counts"], [0, 2, 0, 0, 1, 1])
        assert trainer._exposure["valid_tokens"] == 21
        trainer._interval_draws = {1: 3, 4 + rank: 7 + rank, 10: 4}
        assert trainer._first_exposure_tokens() == 4
        assert trainer._merge_exposure()["new_token_fraction"] == 6 / 21

        with ShardCache(cache_dir, quota_bytes=1 << 27) as cache:
            consumer = StreamConsumer(
                cache, _data_cfg(cache_dir), root / "ledger.jsonl", rank=rank, world_size=2,
                manages_cache=rank == 0, strict_determinism=True,
                starvation={"policy": "wait", "poll_seconds": 0.02, "max_wait_seconds": 0.08},
            )
            decision = consumer.synchronized_decision(1)
            assert decision["action"] == "error" and "strict" in decision["reason"]
            consumer.strict_determinism = False
            decision = consumer.synchronized_decision(1)
            assert decision["action"] == "error" and "wait exceeded" in decision["reason"]
            assert decision["waited_seconds"] >= 0.08
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="PyTorch built without Gloo")
def test_two_rank_exposure_checkpoint_and_starvation(tmp_path):
    with ShardCache(tmp_path / "cache", quota_bytes=1 << 27):
        pass
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(tmp_path, port), nprocs=2)
    state = json.loads((tmp_path / "out" / "latest_checkpoint" / "trainer_state.json").read_text())
    assert state["exposure"]["valid_tokens"] == 21


def test_progress_timeout_is_distinct_from_liveness(tmp_path):
    with ShardCache(tmp_path / "cache", quota_bytes=1 << 27) as cache:
        consumer = StreamConsumer(
            cache, _data_cfg(cache.root_dir), tmp_path / "ledger.jsonl",
            starvation={"producer_heartbeat_timeout": 10, "progress_timeout_seconds": 60},
        )
        path = cache.root_dir / "producer_status.json"
        now = time.time()
        status = {"state": "downloading", "heartbeat_at": now, "last_progress_at": now - 90}
        path.write_text(json.dumps(status))
        assert "progress timeout" in consumer.decide_cycle_end(0)["reason"]
        status.update(last_progress_at=now, heartbeat_at=now - 20)
        path.write_text(json.dumps(status))
        assert "heartbeat stale" in consumer.decide_cycle_end(0)["reason"]
        status.update(heartbeat_at=now)
        path.write_text(json.dumps(status))
        assert consumer.decide_cycle_end(0)["action"] == "replay"
