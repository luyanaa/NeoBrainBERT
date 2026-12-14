"""Cycle boundaries are independent of loader exhaustion and checkpoint cadence."""
import json

import numpy as np
import pytest

from neobert.eeg.pipeline import run_pretraining
from neobert.eeg.streaming import StreamConsumer
from neobert.eeg.cache import ShardCache
from .test_eeg_streaming import _accelerator, _data_cfg, _make_stream_cfg, _produce


@pytest.mark.parametrize("budget", [{"max_optimizer_steps": 1}, {"max_valid_tokens": 1}])
def test_resume_at_budget_boundary_advances_before_next_draw(tmp_path, budget):
    cache = tmp_path / "cache"
    out = tmp_path / "run"
    _, produced = _produce(tmp_path, n_subjects=8, gen_hours=1 / 50)
    assert produced >= 2
    cfg = _make_stream_cfg(cache, out, max_steps=1)
    cfg["stream"].update(cycle_budget=budget, sampling={
        "new_data_fraction": 0.3, "historical_fraction": 0.7,
        "mix_unit": "valid_tokens",
        "exposure_aware": True, "max_window_exposure": 1,
    })
    cfg["trainer"].update(save_steps=1, eval_interval=0)
    run_pretraining(cfg, accelerator=_accelerator(out))
    state_path = out / "trainer_state.json"
    before = json.loads(state_path.read_text())
    assert before["stream_state"]["generation"] == 0
    cfg["trainer"].update(max_steps=2, resume=True)
    run_pretraining(cfg, accelerator=_accelerator(out))
    after = json.loads(state_path.read_text())
    assert after["stream_state"]["generation"] == 1
    assert after["epoch_step"] == 1
    assert after["cycle_start_step"] == 1
    assert after["cycle_start_tokens"] == before["exposure"]["valid_tokens"]
    assert after["exposure"]["max_window_exposure"] == 1
    mix = after["exposure"]["snapshot_token_mix"]
    assert mix["valid_tokens"] == after["exposure"]["valid_tokens"] - before["exposure"]["valid_tokens"]
    assert mix["target"] == .3
    with np.load(out / "exposure_state.npz") as exposure:
        assert exposure["plan_window_counts"].sum() == before["exposure"]["samples"]


def test_reconstructed_plan_uses_start_not_checkpoint_exposure(tmp_path):
    _produce(tmp_path, n_subjects=6, gen_hours=10)
    root = tmp_path / "cache"
    with ShardCache(root, quota_bytes=512 * 1024**2) as cache:
        kw = dict(sampling={"exposure_aware": True, "max_window_exposure": 1})
        first = StreamConsumer(cache, _data_cfg(root), tmp_path / "ledger", **kw)
        first.open()
        counts = np.zeros(int(first.dataset._window_uid.max()) + 1, dtype=np.uint64)
        exposure = {"window_counts": counts}
        first.configure_sampling(exposure, resuming=False)
        batches = list(first.sampler)
        first.step_offset = 1
        after = counts.copy()
        after[first.dataset._window_uid[batches[0]]] += 1
        exposure["window_counts"] = after
        resumed = StreamConsumer(cache, _data_cfg(root), tmp_path / "ledger", **kw)
        resumed.load_state_dict(first.state_dict())
        resumed.configure_sampling(exposure, resuming=True)
        assert len(batches) > 1 and list(resumed.sampler) == batches[1:]
        with pytest.raises(ValueError, match="fraction"):
            StreamConsumer(cache, _data_cfg(root), tmp_path / "ledger", sampling={
                "new_data_fraction": 0.9, "historical_fraction": 0.9,
            })


def test_mixed_prefix_and_cross_dataset_alias_exposure_cap():
    from .test_eeg_pipeline import _fake_bucket_dataset
    from neobert.eeg.shards import DistributedChannelBucketSampler

    ds, _ = _fake_bucket_dataset({"old": {"a": 70}, "new": {"a": 30}})
    ds._shard_generation = np.arange(2)
    ds._shard_slot = ds._dataset_index
    sampler = DistributedChannelBucketSampler(ds, bucket_batch_sizes=10, world_size=1, rank=0,
                                               dataset_alpha=1, subject_alpha=1, drop_last=False)
    sampler.set_sampling(generation=1, new_data_fraction=.3)
    assert all(ds._dataset_index[batch].sum() == 3 for batch in sampler)
    sampler.set_sampling(generation=1, max_subject_exposure=10, subject_counts=np.array([6]),
                         max_window_exposure=1, window_counts=np.ones(70))
    rows = np.concatenate(list(sampler))
    assert len(rows) == len(set(rows)) == 4 and min(rows) >= 70


def test_eof_training_runs_to_budget_and_restores_frozen_plan(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "run"
    _produce(tmp_path, n_subjects=6, gen_hours=10)
    cfg = _make_stream_cfg(cache, out, max_steps=2)
    cfg["stream"].update(eof_policy="train_to_budget", cycle_budget={"max_optimizer_steps": 1},
                         sampling={"exposure_aware": True, "max_window_exposure": 1})
    cfg["trainer"].update(save_steps=1, eval_interval=0)
    run_pretraining(cfg, accelerator=_accelerator(out))
    cfg["trainer"].update(resume=True, max_steps=3)
    run_pretraining(cfg, accelerator=_accelerator(out))
    state = json.loads((out / "trainer_state.json").read_text())
    assert state["step"] == 3
    assert state["stream_state"]["final_cycles"] == 2
    assert state["stream_state"]["replay_count"] == 0
    assert state["exposure"]["max_window_exposure"] == 1
    assert state["exposure"]["new_token_fraction"] == 1
    assert state["exposure"]["new_subject_fraction"] == 1
    assert sum(d["valid_tokens"] for d in state["exposure"]["dataset_exposure"].values()) == state["exposure"]["valid_tokens"]
