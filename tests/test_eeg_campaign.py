import json
import sqlite3
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from neobert.eeg import checkpoint
from neobert.eeg.cache import ShardCache
from neobert.eeg.governance import CorpusGovernancePolicy, patient_exclusions
from neobert.eeg.producer import Producer
from neobert.eeg.shards import IdAllocator, ShardedEEGDataset
from neobert.eeg.trainer import build_trainer, StreamFingerprintError
from .test_eeg_streaming import _producer_config, _produce, _make_stream_cfg, _accelerator


def test_identity_restart_and_interleaved_writers(tmp_path):
    path = tmp_path / 'campaign.sqlite'
    identities = []
    for names in ('AB', 'CA', 'D'):
        db = sqlite3.connect(path)
        try:
            ids = IdAllocator(db=db)
            for name in names:
                identities.append(ids.reserve('second' if name in 'CD' else 'first', name, 3))
        finally:
            db.close()
    assert identities == [(0, 0, 0, 0), (0, 1, 1, 3), (1, 2, 2, 6), (0, 0, 3, 9), (1, 3, 4, 12)]


def _draw(sample, generator):
    return torch.rand((), generator=generator)


def test_leased_snapshot_and_persistent_worker_augmentation(tmp_path):
    cfg, n = _produce(tmp_path, n_subjects=12)
    assert n >= 4
    with ShardCache(tmp_path / 'cache', cfg['stream']['quota_bytes']) as cache:
        root = cache.advance_generation(0)
        with cache.lease_view() as lease:
            ds = ShardedEEGDataset(root, augment=_draw, augment_seed=7)
            assert ds.root_dir == lease.path
            loader = DataLoader(ds, batch_size=2, num_workers=1, persistent_workers=True)
            first = torch.cat(list(loader))
            ds.augment_epoch = 1
            assert not torch.equal(first, torch.cat(list(loader)))
            ds.augment_epoch = 0
            assert torch.equal(first, torch.cat(list(loader)))
            del loader
            cache.advance_generation(1)
            cache.advance_generation(2)
            assert lease.path.exists() and ds[0] == first[0]
            next_ds = ShardedEEGDataset(root, augment=_draw, augment_seed=7)
            new = next_ds._window_uid.tolist().index(int(ds._window_uid[0]))
            assert next_ds[new] != ds[0]
            assert next_ds._subject_index[new] == ds._subject_index[0]
            assert len(set(next_ds._subject_index)) >= 3
            assert cache.physical_bytes() > 0
        cache.advance_generation(3)
        assert not lease.path.exists()


def test_dependency_manifest_and_transitive_aliases(tmp_path):
    specs = [{'dataset_id': 'tuh_tueg'}]
    cfg = _producer_config(tmp_path)
    cfg['sources'] = specs
    with pytest.raises(ValueError, match='tuab'):
        Producer(cfg)
    p = tmp_path / 'patients'
    p.write_text('tuab:a\n')
    rules = {'patient_exclusion_manifests': {'tuab': str(p)}}
    with pytest.raises(ValueError, match='tuev'):
        patient_exclusions({'governance': rules}, {}, specs)
    rules['disabled_benchmarks'] = ['tuev']
    ids = patient_exclusions({'governance': rules}, {}, specs)
    policy = CorpusGovernancePolicy(heldout_subject_ids=ids,
        subject_alias_groups={'tuh_tueg:a': 'x:b', 'x:b': 'y:c'})
    for ds, sub in [('tuh_tueg', 'a'), ('x', 'b'), ('y', 'c')]:
        assert policy.is_heldout(SimpleNamespace(dataset_id=ds, subject_id=sub))


def test_unpublished_save_and_mixed_sidecar_are_rejected(tmp_path, monkeypatch):
    cfg = _make_stream_cfg(tmp_path / 'cache', tmp_path / 'out')
    trainer = build_trainer(cfg, accelerator=_accelerator(tmp_path / 'out'))
    trainer._save_state()
    pointer = tmp_path / 'out' / 'latest_checkpoint'
    previous = pointer.resolve()
    def interrupt(*args):
        raise OSError('out of space')
    monkeypatch.setattr(checkpoint, 'save_sidecar', interrupt)
    trainer.global_step = 1
    with pytest.raises(OSError, match='space'):
        trainer._save_state()
    assert pointer.resolve() == previous
    assert trainer._load_state()['step'] == 0
    cfg['objective']['jepa_weight'] = 0.2
    with pytest.raises(StreamFingerprintError):
        build_trainer(cfg, accelerator=trainer.accelerator)._load_state()
    (pointer / 'exposure_state.npz').write_bytes(b'other step')
    with pytest.raises(ValueError, match='SHA-256'):
        trainer._load_state()


def test_interrupted_range_reallocation_and_subject_drift(tmp_path):
    path = tmp_path / "ids.db"
    with sqlite3.connect(path) as db:
        ids = IdAllocator(db=db)
        first = ids.reserve("ds", "ds:A", 2, source_key="r", offsets=[1, 5])
    with sqlite3.connect(path) as db:
        ids = IdAllocator(db=db)
        assert ids.reserve("ds", "ds:A", 2, source_key="r", offsets=[1, 5]) == first
        with pytest.raises(sqlite3.IntegrityError):
            ids.reserve("ds", "ds:A", 2, source_key="r", offsets=[1, 6])
        assert ids.reserve("ds", "ds:B", 1)[2:] == (1, 2)


def test_physical_pressure_keeps_pinned_members(tmp_path, monkeypatch):
    from neobert.eeg.cache import CachePressureError
    import shutil
    cfg, _ = _produce(tmp_path, n_subjects=8)
    with ShardCache(tmp_path / "cache", cfg["stream"]["quota_bytes"]) as cache:
        cache.advance_generation(0)
        cache.advance_generation(1)
        before = cache.resident_rows()
        monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        with pytest.raises(CachePressureError):
            cache._evict_to_quota(needed_bytes=1024)
        assert cache.resident_rows() == before


def test_heartbeat_pulses_without_progress(tmp_path):
    import time
    cfg = _producer_config(tmp_path)
    cfg["stream"]["heartbeat_interval_seconds"] = .02
    with Producer(cfg) as producer:
        session = producer.acquisition
        with session.running():
            initial = json.loads(session.path.read_text())
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                current = json.loads(session.path.read_text())
                if current["heartbeat_at"] > initial["heartbeat_at"]:
                    break
                time.sleep(.01)
            assert current["heartbeat_at"] > initial["heartbeat_at"]
            assert current["last_progress_at"] == initial["last_progress_at"]
        assert not session.path.exists()
