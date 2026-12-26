"""Edge-case tests for scripts/rcist/freeze_training_cache.py.

The fixture builds a tiny real committed source cache/checkpoint with the
actual ShardWriter/ShardCache machinery, then exercises the frozen copy.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neobert.eeg.cache import ShardCache, VAL_METADATA_GENERATION
from neobert.eeg.data import CHANNEL_3D_POSITIONS
from neobert.eeg.pipeline import EEGDataConfig
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import ShardWriter, ShardedEEGDataset, _read_table
from neobert.eeg.streaming import StreamConsumer
from scripts.rcist import freeze_training_cache as freeze_mod
from scripts.rcist.freeze_training_cache import FreezeError, freeze_training_cache

ALL_CHANNELS = list(CHANNEL_3D_POSITIONS.keys())
CH19 = ALL_CHANNELS[:19]


def _eeg(n_channels: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * 256.0))
    t = np.arange(n, dtype=np.float64) / 256.0
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
    return (
        25.0 * np.sin(2.0 * np.pi * 10.0 * t[None, :] + phases)
        + rng.normal(0.0, 4.0, size=(n_channels, n))
    ).astype(np.float32)


def _make_generation(
    root: Path,
    generation: int,
    *,
    n_records: int = 2,
    val: bool = False,
    seed: int = 0,
) -> dict:
    root = Path(root)
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    base = 900_000 if val else generation * 10_000
    split = "val" if val else "train"
    ds = "val_ds" if val else f"train_ds{generation}"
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
    index_rows = _read_table(root / meta["shard_index_file"], "jsonl")
    recordings = _read_table(root / meta["recordings_file"], "jsonl")
    config = {
        "target_sfreq": meta["target_sfreq"],
        "window_seconds": meta["window_seconds"],
        "window_samples": meta["window_samples"],
        "max_abs_uv": meta["max_abs_uv"],
    }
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


def _install(cache: ShardCache, generation: int, info: dict) -> None:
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


def _db_state(db_path: Path) -> dict:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        out = {}
        for table in (
            "cache_meta",
            "snapshot_pins",
            "shards",
            "metadata",
            "identities",
            "id_cursor",
            "committed_recordings",
        ):
            try:
                out[table] = [tuple(row) for row in conn.execute(f"SELECT * FROM {table}").fetchall()]
            except sqlite3.OperationalError:
                out[table] = []
        return out
    finally:
        conn.close()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _window_ids(root: Path, index_rows: list, fmt: str = "jsonl") -> tuple[set[int], set[int]]:
    train: set[int] = set()
    val: set[int] = set()
    for row in index_rows:
        rows = _read_table(root / row["manifest_relpath"], fmt)
        target = train if int(row["split"]) == 0 else val
        target.update(int(r["window_uid"]) for r in rows)
    return train, val


def _build_source(tmp_path: Path, *, n_train_gens: int = 2, step: int = 7) -> dict:
    source_root = tmp_path / "source"
    cache_dir = source_root / "cache"
    output_dir = source_root / "output"
    output_dir.mkdir(parents=True)
    val = _make_generation(tmp_path / "src_val", 0, n_records=2, val=True, seed=90)
    gens = [
        _make_generation(tmp_path / f"src_gen{g}", g, n_records=2, seed=1 + g)
        for g in range(n_train_gens)
    ]
    cache = ShardCache(cache_dir, quota_bytes=512 * 1024**2)
    governance = {
        "heldout_datasets": ["heldout_ds"],
        "heldout_subject_ids": ["heldout_subj"],
        "governance_fingerprint": "gov-fp-fixture",
    }
    cache.set_governance(governance)
    _install(cache, VAL_METADATA_GENERATION, val)
    for g, info in enumerate(gens):
        _install(cache, g, info)

    window_ids: list[int] = []
    for row in val["index_rows"]:
        window_ids.extend(
            int(r["window_uid"])
            for r in _read_table(val["root"] / row["manifest_relpath"], "jsonl")
        )
    panel = {
        "version": 2,
        "campaign": "source-campaign",
        "dataset_ids": ["val_ds"],
        "subjects": sorted(val["subjects"]),
        "window_ids": sorted(window_ids),
        "shard_hashes": {
            row["shard_relpath"]: [row["payload_sha256"], row["manifest_sha256"]]
            for row in val["index_rows"]
        },
    }
    panel["validation_panel_sha256"] = ShardCache.panel_digest(panel)
    with cache.db:
        cache.db.execute(
            "INSERT OR REPLACE INTO cache_meta(key, value) VALUES ('validation_panel', ?)",
            (json.dumps(panel, sort_keys=True),),
        )
        cache.db.execute(
            "INSERT OR REPLACE INTO cache_meta(key, value) VALUES ('validation_required', ?)",
            (json.dumps(["source-campaign", ["val_ds"], True]),),
        )
    for g in range(n_train_gens):
        cache.advance_generation(g)

    last_gen = n_train_gens - 1
    pin_id = f"checkpoint_{step:08d}_fixture"
    pin = cache.pin_snapshot(
        last_gen,
        pin_id=pin_id,
        source_view=cache.root_dir / f"view_gen{last_gen}",
        checkpoint_step=step,
        reason=f"checkpoint:{output_dir / 'checkpoints'}",
    )
    snapshot_dir = Path(pin["path"])
    snapshot_meta = json.loads((snapshot_dir / "build_meta.json").read_text())
    snapshot_sha = hashlib.sha256(
        json.dumps(snapshot_meta, sort_keys=True).encode()
    ).hexdigest()
    cache.close()

    ckpt = output_dir / "checkpoints" / pin_id
    ckpt.mkdir(parents=True)
    stream_state = {
        "generation": last_gen,
        "validation_panel_sha256": panel["validation_panel_sha256"],
        "cycle": 0,
        "step_offset": 0,
        "seed": 7,
        "snapshot_pin_id": pin_id,
        "snapshot_generation": last_gen,
        "snapshot_sha256": snapshot_sha,
        "checkpoint_step": step,
    }
    state = {
        "step": step,
        "config_fingerprint": "fp-fixture",
        "stream_state": stream_state,
    }
    (ckpt / "trainer_state.json").write_text(json.dumps(state, sort_keys=True))
    (ckpt / "model.pt").write_bytes(b"tiny-model")
    manifest = {
        p.name: _sha256_file(p)
        for p in ckpt.iterdir()
        if p.is_file() and p.name not in ("manifest.json", "COMMITTED")
    }
    (ckpt / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    (ckpt / "COMMITTED").write_text(_sha256_file(ckpt / "manifest.json"))
    (output_dir / "latest_checkpoint").symlink_to(Path("checkpoints") / pin_id)

    status = {
        "state": "running",
        "finished": False,
        "heartbeat_at": 123.0,
        "last_progress_at": 123.0,
        "metrics": {"source": 1},
    }
    (cache_dir / "producer_status.json").write_text(json.dumps(status, sort_keys=True))
    (cache_dir / "producer_state.json").write_text(json.dumps(status, sort_keys=True))

    all_index = val["index_rows"] + [r for info in gens for r in info["index_rows"]]
    snapshot_inodes = {}
    for row in all_index:
        for rel in (row["shard_relpath"], row["manifest_relpath"]):
            st = os.stat(snapshot_dir / rel)
            snapshot_inodes[rel] = (st.st_dev, st.st_ino)
    return {
        "cache_dir": cache_dir,
        "output_dir": output_dir,
        "checkpoint_dir": ckpt,
        "snapshot_dir": snapshot_dir,
        "pin_id": pin_id,
        "step": step,
        "last_gen": last_gen,
        "panel": panel,
        "snapshot_sha": snapshot_sha,
        "snapshot_meta": snapshot_meta,
        "val": val,
        "gens": gens,
        "all_index": all_index,
        "snapshot_inodes": snapshot_inodes,
        "governance": governance,
    }


def _private_data_cfg(cache_dir: Path) -> EEGDataConfig:
    return EEGDataConfig(
        corpus_dir=str(cache_dir / "view"),
        bucket_batch_sizes={0: 2, 1: 2, 2: 2, 3: 1},
        val_batch_size=2,
        max_windows_per_subject=None,
        num_workers=0,
        pin_memory=False,
        verify_manifest=False,
    )


def _stream_kwargs() -> dict:
    return {
        "eof_policy": "freeze_snapshot",
        "eof_epochs": 4,
        "sampling": {
            "exposure_aware": True,
            "max_window_exposure": 4,
            "mix_unit": "valid_tokens",
            "new_data_fraction": 1.0,
            "historical_fraction": 0.0,
        },
        "recovery": {"pin_checkpoint_generation": True, "exact_resume": True},
    }


def test_freeze_preserves_source_and_builds_independent_private_cache(tmp_path):
    src = _build_source(tmp_path)
    target = tmp_path / "frozen"
    db_path = src["cache_dir"] / "cache_state.db"
    before_db_state = _db_state(db_path)
    before_db_sha = _sha256_file(db_path)
    before_status = (src["cache_dir"] / "producer_status.json").read_bytes()
    before_state = (src["cache_dir"] / "producer_state.json").read_bytes()
    before_view = os.readlink(src["cache_dir"] / "view")
    before_entries = sorted(p.name for p in src["cache_dir"].iterdir())
    before_snapshot_entries = sorted(p.name for p in src["snapshot_dir"].iterdir())

    prepared = freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)

    assert target.is_dir()
    assert (target / "corpus").is_dir()
    assert (target / "cache").is_dir()
    assert (target / "staging").is_dir()
    assert list((target / "staging").iterdir()) == []
    assert (target / "prepared.json").is_file()
    on_disk = json.loads((target / "prepared.json").read_text())
    assert on_disk == prepared
    assert prepared["source_checkpoint_step"] == src["step"]
    assert prepared["source_snapshot_generation"] == src["last_gen"]
    assert prepared["source_snapshot_sha256"] == src["snapshot_sha"]
    assert prepared["source_validation_panel_sha256"] == src["panel"]["validation_panel_sha256"]
    assert prepared["no_copy"] is True
    assert prepared["no_rehash"] is True
    assert prepared["corpus_relpath"] == "corpus"
    assert prepared["cache_relpath"] == "cache"
    assert prepared["unique_windows"] == prepared["train_windows"] + prepared["val_windows"]
    assert prepared["train_windows"] > 0 and prepared["val_windows"] > 0
    assert prepared["retained_bytes"] > 0
    assert prepared["physically_pinned_bytes"] > 0
    assert prepared["campaign_id"] != src["snapshot_meta"]["campaign_id"]

    # Source DB/status/pins/view and snapshot directory are untouched.
    assert _db_state(db_path) == before_db_state
    assert _sha256_file(db_path) == before_db_sha
    assert (src["cache_dir"] / "producer_status.json").read_bytes() == before_status
    assert (src["cache_dir"] / "producer_state.json").read_bytes() == before_state
    assert os.readlink(src["cache_dir"] / "view") == before_view
    assert sorted(p.name for p in src["cache_dir"].iterdir()) == before_entries
    assert sorted(p.name for p in src["snapshot_dir"].iterdir()) == before_snapshot_entries
    for rel, inode in src["snapshot_inodes"].items():
        st = os.stat(src["snapshot_dir"] / rel)
        assert (st.st_dev, st.st_ino) == inode

    # Frozen corpus hardlinks source payload/manifests, copies globals.
    for rel, inode in src["snapshot_inodes"].items():
        st = os.stat(target / "corpus" / rel)
        assert (st.st_dev, st.st_ino) == inode
    for name in ("build_meta.json", src["snapshot_meta"]["shard_index_file"],
                 src["snapshot_meta"]["recordings_file"], src["snapshot_meta"]["splits_file"]):
        src_st = os.stat(src["snapshot_dir"] / name)
        dst_st = os.stat(target / "corpus" / name)
        assert (dst_st.st_dev, dst_st.st_ino) != (src_st.st_dev, src_st.st_ino)
        assert (target / "corpus" / name).read_bytes() == (src["snapshot_dir"] / name).read_bytes()

    src_train_ids, src_val_ids = _window_ids(src["snapshot_dir"], src["all_index"])
    corpus_train_ids, corpus_val_ids = _window_ids(target / "corpus", src["all_index"])
    assert corpus_train_ids == src_train_ids
    assert corpus_val_ids == src_val_ids
    assert sorted(corpus_val_ids) == src["panel"]["window_ids"]

    # Private cache view: train generation 0, val generation -1, same IDs.
    view = target / "cache" / "view"
    assert os.path.islink(view)
    assert os.readlink(view) == "view_gen0"
    view_meta = json.loads((view / "build_meta.json").read_text())
    assert view_meta["generation"] == 0
    assert view_meta["campaign_id"] == prepared["campaign_id"]
    assert view_meta["validation_panel_sha256"] == prepared["validation_panel_sha256"]
    assert view_meta["identity_registry"] == src["snapshot_meta"]["identity_registry"]
    view_index = _read_table(view / view_meta["shard_index_file"], view_meta["manifest_format"])
    for row in view_index:
        assert int(row["generation"]) == (0 if int(row["split"]) == 0 else -1)
    view_train_ids, view_val_ids = _window_ids(view, view_index)
    assert view_train_ids == src_train_ids
    assert view_val_ids == src_val_ids

    # Private panel is rekeyed but membership is identical.
    conn = sqlite3.connect(f"file:{target / 'cache' / 'cache_state.db'}?mode=ro&immutable=1", uri=True)
    try:
        private_panel = json.loads(
            conn.execute("SELECT value FROM cache_meta WHERE key='validation_panel'").fetchone()[0]
        )
        assert conn.execute("SELECT COUNT(*) FROM snapshot_pins").fetchone()[0] == 0
        assert conn.execute("SELECT value FROM cache_meta WHERE key='current_generation'").fetchone()[0] == "0"
        assert conn.execute("SELECT 1 FROM cache_meta WHERE key='validation_required'").fetchone()
    finally:
        conn.close()
    assert private_panel["campaign"] == prepared["campaign_id"]
    assert private_panel["validation_panel_sha256"] == prepared["validation_panel_sha256"]
    assert private_panel["subjects"] == src["panel"]["subjects"]
    assert private_panel["window_ids"] == src["panel"]["window_ids"]
    assert private_panel["shard_hashes"] == src["panel"]["shard_hashes"]
    assert private_panel["validation_panel_sha256"] == ShardCache.panel_digest(private_panel)
    assert src["panel"]["validation_panel_sha256"] == ShardCache.panel_digest(src["panel"])

    for name in ("producer_status.json", "producer_state.json"):
        status = json.loads((target / "cache" / name).read_text())
        assert status["state"] == "finished"
        assert status["finished"] is True
        assert status["generation"] == 0
    assert (src["cache_dir"] / "producer_status.json").read_bytes() == before_status

    # Independent consumer opens the private cache and sees EOF/freeze behavior.
    with ShardCache(
        target / "cache",
        quota_bytes=512 * 1024**2,
        verify_hashes=False,
        install_mode="link",
        append_only=True,
    ) as pcache:
        consumer = StreamConsumer(
            pcache,
            _private_data_cfg(target / "cache"),
            tmp_path / "private_ledger.jsonl",
            **_stream_kwargs(),
        )
        consumer.open()
        assert consumer.generation == 0
        assert len(consumer.dataset) == prepared["train_windows"]
        assert consumer.dataset.meta["validation_panel_sha256"] == prepared["validation_panel_sha256"]
        consumer.configure_sampling({}, resuming=False)
        assert consumer.sampler._window_cap == 4
        assert consumer.cycle_end(1) is False
        assert consumer.state == "training"
        assert consumer.cycle == 1
        assert consumer.final_cycles == 1
        assert (src["cache_dir"] / "producer_status.json").read_bytes() == before_status
        consumer = None


def test_deleting_source_files_leaves_private_corpus_readable(tmp_path):
    src = _build_source(tmp_path)
    target = tmp_path / "frozen"
    freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)
    shutil.rmtree(src["cache_dir"])
    shutil.rmtree(src["output_dir"])

    corpus = target / "corpus"
    meta = json.loads((corpus / "build_meta.json").read_text())
    index_rows = _read_table(corpus / meta["shard_index_file"], meta["manifest_format"])
    train_ids, val_ids = _window_ids(corpus, index_rows)
    assert train_ids and val_ids
    for row in index_rows:
        assert (corpus / row["shard_relpath"]).is_file()
        assert (corpus / row["manifest_relpath"]).is_file()

    view = target / "cache" / "view"
    train_ds = ShardedEEGDataset(view, split="train", verify=False)
    val_ds = ShardedEEGDataset(view, split="val", verify=False)
    assert len(train_ds) == len(train_ids)
    assert len(val_ds) == len(val_ids)
    sample = train_ds[0]
    assert "patches" in sample and "subject_id" in sample


@pytest.mark.parametrize(
    "fault",
    [
        "trainer_state_tamper",
        "trainer_state_truncated",
        "committed_tamper",
        "missing_admission",
        "missing_payload",
    ],
)
def test_freeze_rejects_tampered_truncated_or_missing_source(tmp_path, fault):
    src = _build_source(tmp_path)
    target = tmp_path / "frozen"
    parent_before = sorted(p.name for p in tmp_path.iterdir())
    if fault == "trainer_state_tamper":
        path = src["checkpoint_dir"] / "trainer_state.json"
        path.write_text(path.read_text() + " ")
    elif fault == "trainer_state_truncated":
        path = src["checkpoint_dir"] / "trainer_state.json"
        path.write_text(path.read_text()[:20])
    elif fault == "committed_tamper":
        (src["checkpoint_dir"] / "COMMITTED").write_text("0" * 64)
    elif fault == "missing_admission":
        db_path = src["cache_dir"] / "cache_state.db"
        conn = sqlite3.connect(str(db_path))
        try:
            rel = src["all_index"][0]["shard_relpath"]
            conn.execute("DELETE FROM shards WHERE shard_relpath = ?", (rel,))
            conn.commit()
        finally:
            conn.close()
    elif fault == "missing_payload":
        rel = src["all_index"][0]["shard_relpath"]
        (src["snapshot_dir"] / rel).unlink()
    with pytest.raises(FreezeError):
        freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == parent_before


def test_freeze_rejects_overlap_existing_cross_device_low_disk_and_no_copy(tmp_path, monkeypatch):
    src = _build_source(tmp_path)
    target = tmp_path / "frozen"

    with pytest.raises(ValueError, match="overlaps"):
        freeze_training_cache(
            src["cache_dir"], src["output_dir"], src["cache_dir"] / "frozen", disk_reserve_bytes=0
        )
    with pytest.raises(ValueError, match="overlaps"):
        freeze_training_cache(
            src["cache_dir"], src["output_dir"], src["output_dir"] / "frozen", disk_reserve_bytes=0
        )

    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        freeze_training_cache(src["cache_dir"], src["output_dir"], existing, disk_reserve_bytes=0)
    assert (existing / "keep.txt").read_text() == "keep"

    with monkeypatch.context() as m:
        def fake_device(path):
            return 1 if Path(path) == src["cache_dir"] else 2
        m.setattr(freeze_mod, "_device", fake_device)
        with pytest.raises(FreezeError, match="cross-device"):
            freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)
    assert not target.exists()

    with monkeypatch.context() as m:
        def fail_link(src_path, dst_path, *args, **kwargs):
            raise OSError(errno.EXDEV, "cross-device link")
        m.setattr(os, "link", fail_link)
        with pytest.raises(FreezeError, match="hardlink|cross-device"):
            freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)
    assert not target.exists()

    with monkeypatch.context() as m:
        free = freeze_mod.DEFAULT_DISK_RESERVE_BYTES + freeze_mod.METADATA_SAFETY_OVERHEAD_BYTES - 1
        m.setattr(
            shutil,
            "disk_usage",
            lambda _path: SimpleNamespace(total=10**12, free=free),
        )
        with pytest.raises(FreezeError, match="insufficient free space"):
            freeze_training_cache(src["cache_dir"], src["output_dir"], target)
    assert not target.exists()


def test_freeze_rejects_snapshot_path_escape(tmp_path):
    src = _build_source(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    db_path = src["cache_dir"] / "cache_state.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE snapshot_pins SET snapshot_dir = ? WHERE pin_id = ?",
            (str(outside), src["pin_id"]),
        )
        conn.commit()
    finally:
        conn.close()
    target = tmp_path / "frozen"
    with pytest.raises(FreezeError, match="escapes primary cache"):
        freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)
    assert not target.exists()


def test_private_cache_eof_exposure_and_exact_resume(tmp_path):
    src = _build_source(tmp_path)
    target = tmp_path / "frozen"
    prepared = freeze_training_cache(src["cache_dir"], src["output_dir"], target, disk_reserve_bytes=0)
    with ShardCache(
        target / "cache",
        quota_bytes=512 * 1024**2,
        verify_hashes=False,
        install_mode="link",
        append_only=True,
    ) as cache:
        data_cfg = _private_data_cfg(target / "cache")
        consumer = StreamConsumer(
            cache,
            data_cfg,
            tmp_path / "ledger1.jsonl",
            **_stream_kwargs(),
        )
        consumer.open()
        assert consumer.generation == 0
        assert len(consumer.dataset) == prepared["train_windows"]
        consumer.configure_sampling({}, resuming=False)
        assert consumer.window_cap == 4
        assert consumer.sampler._window_cap == 4
        assert consumer.mix_unit == "valid_tokens"
        assert consumer.new_fraction == 1.0
        consumer.cycle_end(1)
        assert consumer.final_cycles == 1
        consumer.cycle = 2
        consumer.step_offset = 1
        state = consumer.state_dict()
        pin = cache.pin_snapshot(
            0,
            pin_id="checkpoint_resume",
            source_view=consumer.dataset.root_dir,
            checkpoint_step=1,
        )
        snapshot_sha = hashlib.sha256(
            json.dumps(consumer.dataset.meta, sort_keys=True).encode()
        ).hexdigest()
        state.update(
            snapshot_pin_id="checkpoint_resume",
            snapshot_generation=0,
            snapshot_sha256=snapshot_sha,
            checkpoint_step=1,
        )
        resumed = StreamConsumer(
            cache,
            data_cfg,
            tmp_path / "ledger2.jsonl",
            **_stream_kwargs(),
        )
        resumed.load_state_dict(state, global_step=1)
        assert resumed.generation == 0
        assert resumed.cycle == 2
        assert resumed.step_offset == 1
        assert Path(resumed.dataset.root_dir) == Path(pin["path"]).resolve()
        resumed.exhausted = True
        resumed.cycle_end(2)
        assert resumed.state == "eof"
        consumer = None
        resumed = None
