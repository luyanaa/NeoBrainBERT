"""Global token share, DDP geometry, exposure caps and snapshot replay."""
import json

import numpy as np
import pytest

from neobert.eeg.cache import ShardCache
from neobert.eeg.data import EEGAugment
from neobert.eeg.shards import DistributedChannelBucketSampler, ShardedEEGDataset, ShardWriter
from neobert.eeg.streaming import StreamConsumer
from .test_eeg_pipeline import _fake_bucket_dataset
from .test_eeg_shards import CH19, CH64, _make_clean_eeg
from .test_eeg_streaming import _data_cfg, _produce


def _corpus(old=140, new=100, separate=True):
    ds, _ = _fake_bucket_dataset({'old': {'a': old}, 'new': {'b': new}})
    ds._shard_generation = np.arange(2)
    ds._shard_slot = ds._dataset_index
    if separate:
        ds._channel_bucket[old:] = 3
    ds._valid_token_counts = lambda rows, epoch: 3 + 6 * ds._dataset_index[rows]
    return ds


def _plan(ds, *, rank=0, fraction=.3, partial=False, offset=0, **kwargs):
    sampler = DistributedChannelBucketSampler(
        ds, bucket_batch_sizes={0: 5, 1: 4, 2: 3, 3: 2}, world_size=2, rank=rank,
        dataset_alpha=1, subject_alpha=1, seed=14, drop_last=not partial,
    )
    sampler.set_sampling(generation=1, new_data_fraction=fraction, mix_unit='valid_tokens',
                         exposure_aware=True, **kwargs)
    sampler.set_step_offset(offset)
    return list(sampler)


@pytest.mark.parametrize('separate', [True, False])
def test_global_token_prefix_and_replay_across_ranks(separate):
    ds = _corpus(separate=separate)
    left, right = _plan(ds), _plan(ds, rank=1)
    assert len(left) == len(right) > 1
    assert _plan(ds, rank=1, offset=3) == right[3:]
    seen = set()
    total = fresh = 0
    for a, b in zip(left, right):
        batch = a + b
        assert len(a) == len(b) and len(set(ds._channel_bucket[batch])) == 1
        assert len(set(batch)) == len(batch) and not seen.intersection(batch)
        seen.update(batch)
        valid = ds._valid_token_counts(batch, 0)
        total += valid.sum()
        fresh += valid[ds._dataset_index[batch] == 1].sum()
        assert abs(fresh - .3 * total) <= 26
    assert (fresh, total) == (180, 600)  # 20 x 9 fresh, 140 x 3 historical


def _dataset_token_mass(ds, alpha):
    sampler = DistributedChannelBucketSampler(
        ds, bucket_batch_sizes={0: 1000}, world_size=1, rank=0,
        dataset_alpha=alpha, subject_alpha=1, seed=5, drop_last=False,
    )
    rows = np.concatenate([np.asarray(batch) for batch in sampler])
    per_ds = [
        float(ds._valid_token_counts(rows[ds._dataset_index[rows] == d], 0).sum())
        for d in (0, 1)
    ]
    return rows, np.asarray(per_ds)


def test_dataset_alpha_weights_valid_token_mass():
    # 140 sparse (3-token) windows versus 100 dense (9-token) windows sharing
    # one bucket: counting windows would give the dense corpus the same GPU
    # mass as the sparse one, costing it ~3x its natural token share.
    ds = _corpus(separate=False)

    rows, mass = _dataset_token_mass(ds, 0.0)
    assert mass[0] == pytest.approx(mass[1], rel=0.02)
    assert len(rows) == 240

    rows, mass = _dataset_token_mass(ds, 1.0)
    assert len(rows) == len(set(rows.tolist())) == 240
    assert mass[1] / mass.sum() == pytest.approx(900 / 1320, rel=1e-6)

    rows, mass = _dataset_token_mass(ds, 0.5)
    share = mass[1] / mass.sum()
    assert 0.5 < share < 900 / 1320


def test_short_cycles_use_observed_debt_instead_of_restarting_with_old():
    ds = _corpus()
    fresh = total = 0
    for _ in range(19):
        debt = fresh - .3 * total
        batch = _plan(ds, token_debt=debt)[0] + _plan(ds, rank=1, token_debt=debt)[0]
        cost = ds._valid_token_counts(batch, 0).sum()
        total += cost
        if batch[0] >= 140:
            fresh += cost
    assert fresh / total == pytest.approx(.3)


def test_caps_bootstrap_extremes_and_aligned_partial_tail():
    ds = _corpus(old=14)
    rows = np.concatenate(_plan(ds, partial=True) + _plan(ds, partial=True, rank=1))
    assert len(set(rows)) == 16 and (rows >= 14).sum() == 2
    for target in (0, 1):
        rows = np.concatenate(_plan(ds, fraction=target))
        assert (ds._dataset_index[rows] == target).all()
    capped = dict(max_window_exposure=1, window_counts=np.ones(14),
                  max_subject_exposure=10, subject_counts=np.array([0, 4]))
    rows = np.concatenate(_plan(ds, partial=True, **capped) + _plan(ds, partial=True, rank=1, **capped))
    assert len(set(rows)) == 6 and min(rows) >= 14
    assert not _plan(ds, max_window_exposure=1, window_counts=np.ones(len(ds)))


@pytest.mark.parametrize('dropout', [0., .25, .99999])
def test_metadata_matches_qc_and_actual_dropout_without_payload_reads(tmp_path, dropout):
    with ShardWriter(tmp_path) as writer:
        for n, names in [(19, CH19), (64, CH64)]:
            x = _make_clean_eeg(n, duration_sec=60)
            x[2] = 0
            writer.add_record(x, names, sfreq=256., dataset_id='example', subject_id=str(n), split='train')
    ds = ShardedEEGDataset(tmp_path, augment_seed=42, augment=EEGAugment(channel_dropout=dropout))
    assert len(ds) >= 4
    for epoch in (0, 5):
        ds.augment_epoch = epoch
        costs = ds._valid_token_counts(np.arange(len(ds)), epoch)
        assert costs.tolist() == [int(ds[i]['valid'].sum()) for i in range(len(ds))]


def test_token_debt_frozen_at_cycle_boundary_and_reset_on_advance(tmp_path):
    _produce(tmp_path, n_subjects=16, gen_hours=1 / 50)
    root = tmp_path / 'cache'
    with ShardCache(root, quota_bytes=512 * 1024**2) as cache:
        def consumer(**sampling):
            return StreamConsumer(cache, _data_cfg(root), tmp_path / 'ledger', sampling=sampling)

        with pytest.raises(ValueError, match='mix_unit'):
            consumer(mix_unit='channels')
        kw = dict(mix_unit='valid_tokens', new_data_fraction=.3, exposure_aware=True)
        cache.advance_generation(1)
        c = consumer(**kw)
        c.open()
        counts = {'new_tokens': 500, 'labelled_tokens': 500}
        c.configure_sampling(counts, resuming=False)
        counts.update(new_tokens=500, labelled_tokens=1800)
        c.configure_sampling(counts, resuming=False)
        batches = list(c.sampler)
        assert len(batches) > 1
        c.step_offset = 1
        restored = consumer(**kw)
        counts.update(new_tokens=1600, labelled_tokens=2900)
        restored.load_state_dict(json.loads(json.dumps(c.state_dict())))
        restored.configure_sampling(counts, resuming=True)
        assert list(restored.sampler) == batches[1:]
        assert restored.token_mix_summary(counts)['new_token_fraction'] == pytest.approx(1100 / 2400)
        cache.advance_generation(2)
        restored.apply_cycle_decision({'action': 'advance', 'generation': 2}, global_step=3)
        restored.configure_sampling(counts, resuming=False)
        assert restored.token_mix_summary(counts)['valid_tokens'] == 0
