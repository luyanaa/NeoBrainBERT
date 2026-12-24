"""Unit tests for SDPA dtype fix, Panel A/B metrics, L1 milestones and L2 archive."""
from __future__ import annotations

import hashlib
import os
import shutil
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, TensorDataset

from neobert.eeg.block import FullAttention, SpatialAttention, TemporalAttention
from neobert.eeg.checkpoint import publish
from neobert.eeg.cache import ShardCache
from neobert.eeg.data import CHANNEL_3D_POSITIONS
from neobert.eeg.pipeline import EEGDataConfig
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import ShardWriter, _read_table
from neobert.eeg.streaming import StreamConsumer
from neobert.eeg.milestones import MilestoneExporter, format_milestone_label, verify_sha256sums
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective, representation_diagnostics
from neobert.eeg.trainer import EEGTrainer
from neobert.eeg.masking import EEGMasker, MaskSchedule
from scripts.archive_l2_checkpoint import build_archive, restore_archive, verify_archive


def test_qk_norm_preserves_input_dtype_under_autocast():
    spatial = SpatialAttention(32, 4, qk_norm=True)
    temporal = TemporalAttention(32, 4, qk_norm=True)
    full = FullAttention(32, 4, qk_norm=True)
    x = torch.randn(1, 4, 5, 32)
    c = torch.randn(1, 4, 5, 4)
    v = torch.ones(1, 4, 5, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s_out = spatial(x, c, v)
        t_out = temporal(x, c, v)
        f_out = full(x, c, v)
    assert s_out.dtype == torch.bfloat16
    assert t_out.dtype == torch.bfloat16
    assert f_out.dtype == torch.bfloat16
    assert torch.isfinite(s_out).all() and torch.isfinite(t_out).all() and torch.isfinite(f_out).all()


def test_panel_b_diagnostics_padding_invariant_and_collapse_sensitive():
    torch.manual_seed(0)
    b, t, c, d = 2, 6, 4, 16
    online = torch.randn(b, t * c, d)
    target = torch.randn(b, t * c, d)
    valid = torch.ones(b, t * c, dtype=torch.bool)
    base = representation_diagnostics(online, target, valid=valid, grid=(t, c))

    # Append pure-padded channels/time and fill with extreme values; valid stats must match.
    online_pad = torch.cat([online.reshape(b, t, c, d), torch.full((b, t, 2, d), 999.0)], dim=2)
    target_pad = torch.cat([target.reshape(b, t, c, d), torch.full((b, t, 2, d), -999.0)], dim=2)
    valid_pad = torch.cat([valid.reshape(b, t, c), torch.zeros((b, t, 2), dtype=torch.bool)], dim=2)
    padded = representation_diagnostics(
        online_pad.reshape(b, t * (c + 2), d),
        target_pad.reshape(b, t * (c + 2), d),
        valid=valid_pad.reshape(b, t * (c + 2)),
        grid=(t, c + 2),
    )
    for key in (
        "repr_std_mean",
        "repr_std_min",
        "repr_eff_rank",
        "online_target_cos",
        "teacher_std_mean",
        "teacher_std_min",
        "student_feature_norm",
        "teacher_feature_norm",
        "mean_pairwise_cosine",
        "temporal_centered_std",
        "temporal_variance",
        "channel_wise_variance",
    ):
        assert torch.isfinite(base[key])
        assert torch.allclose(base[key], padded[key], atol=1e-5, rtol=1e-4), key

    # Collapsed constant representation must show ~0 variance and ~1 pairwise cosine.
    const = torch.ones(b, t * c, d)
    col = representation_diagnostics(const, const, valid=valid, grid=(t, c))
    assert float(col["temporal_variance"]) == pytest.approx(0.0, abs=1e-6)
    assert float(col["temporal_centered_std"]) == pytest.approx(0.0, abs=1e-6)
    assert float(col["channel_wise_variance"]) == pytest.approx(0.0, abs=1e-6)
    assert float(col["mean_pairwise_cosine"]) == pytest.approx(1.0, abs=1e-5)


def test_per_depth_jepa_and_milestone_export_and_resume(tmp_path: Path):
    torch.manual_seed(7)
    cfg = EEGModelConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=8,
        stem_type="hybrid",
        layer_types=["t", "s", "t", "s"],
    )
    trunk = EEGNeoBERT(cfg)
    obj = EEGPretrainObjective(
        trunk=trunk,
        hidden_size=32,
        depths=(2, 4),
        patch_len=8,
        predictor_size=16,
        jepa_weight=1.0,
        sigreg_weight=0.05,
        vicreg_weight=0.0,
        momentum=0.99,
        final_momentum=0.999,
    )
    masker = EEGMasker(span_choices=(2,), span_prob=1.0, channel_prob=0.0, bilateral_prob=0.0, spatial_prob=0.0)
    schedule = MaskSchedule(start_ratio=0.5, end_ratio=0.5, start_channel_ratio=0.4, end_channel_ratio=0.4)
    opt = torch.optim.AdamW(obj.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    acc = Accelerator(mixed_precision="no", cpu=True)

    b, t, c, p = 2, 4, 3, 8
    ds = [
        {
            "patches": torch.randn(b, t, c, p),
            "coords": torch.randn(b, t, c, 4),
            "valid": torch.ones(b, t, c, dtype=torch.bool),
            "window_uids": torch.tensor([i * 2, i * 2 + 1], dtype=torch.long),
            "subject_ids": torch.tensor([0, 1], dtype=torch.long),
            "dataset_ids": torch.tensor([0, 0], dtype=torch.long),
        }
        for i in range(6)
    ]

    # Direct objective check for per-depth JEPA loss.
    batch = EEGBatch(
        patches=ds[0]["patches"],
        coords=ds[0]["coords"],
        valid=ds[0]["valid"],
        mask=masker(ds[0]["valid"], 0.5, 0.4),
    )
    out = obj(batch, step=0, total_steps=4, compute_diagnostics=True)
    assert "jepa_loss_depth_2" in out and "jepa_loss_depth_4" in out
    avg = 0.5 * (out["jepa_loss_depth_2"] + out["jepa_loss_depth_4"])
    assert torch.allclose(avg, out["jepa_loss"].detach(), atol=1e-5)

    out_dir = tmp_path / "run"
    exporter = MilestoneExporter(
        out_dir / "milestones",
        prefix="T5",
        thresholds=(0, 50, 100),
        trigger_on=("total", "fresh"),
        export_step0=True,
        export_final=True,
        full_config={"model": {"hidden_size": 32}},
        state_path=out_dir / "milestone_state.json",
    )
    trainer = EEGTrainer(
        obj,
        masker,
        schedule,
        opt,
        sched,
        acc,
        output_dir=str(out_dir),
        max_steps=3,
        grad_clip=0.05,
        log_interval=1,
        save_steps=2,
        eval_interval=2,
        eval_max_batches=1,
        milestone_exporter=exporter,
    )
    trainer.fit(ds, val_dataloader=ds[:1])

    assert (out_dir / "milestones" / "T5_000000M" / "student.safetensors").is_file()
    assert (out_dir / "milestones" / "T5_000000M" / "teacher_ema.safetensors").is_file()
    assert (out_dir / "milestones" / "T5_000000M" / "predictor.safetensors").is_file()
    assert (out_dir / "milestones" / "T5_FINAL" / "SHA256SUMS").is_file()
    verify_sha256sums(out_dir / "milestones" / "T5_000000M")
    verify_sha256sums(out_dir / "milestones" / "T5_FINAL")

    # Verify both total and fresh token milestones triggered and metrics carry both fields.
    final_metrics = json.loads((out_dir / "milestones" / "T5_FINAL" / "metrics.json").read_text())
    assert final_metrics["valid_tokens"] > 0
    assert final_metrics["fresh_valid_tokens"] > 0
    assert len(trainer.last_diagnostics) >= 12
    assert "val/sigreg_loss" in trainer.last_eval_metrics
    assert "val/jepa_loss_depth_2" in trainer.last_eval_metrics

    # Verify no duplicate export on reload.
    state = json.loads((out_dir / "milestone_state.json").read_text())
    assert 0 in state["init"]
    assert 50 in state["total"] and 50 in state["fresh"]
    reloaded = MilestoneExporter(
        out_dir / "milestones",
        prefix="T5",
        thresholds=(0, 50, 100),
        trigger_on=("total", "fresh"),
        state_path=out_dir / "milestone_state.json",
    )
    assert reloaded.due_milestones(60, 60) == []
    assert format_milestone_label(1_000_000_000, prefix="T29", trigger_kind="total") == "T29_001000M"
    assert format_milestone_label(1_000_000_000, prefix="T29", trigger_kind="fresh") == "T29F_001000M"


@pytest.fixture
def l2_source(tmp_path: Path):
    source = tmp_path / "source"
    out = source / "output"
    out.mkdir(parents=True)
    cache = ShardCache(source / "cache", quota_bytes=1 << 30)
    infos = {}
    for generation in (-1, 0, 1, 2):
        root = source / f"input_{generation}"
        val = generation == -1
        dataset = "l2_val" if val else f"l2_train_{generation}"
        base = 900000 if val else generation * 10000
        rng = np.random.default_rng(base)
        t = np.arange(512) / 256.0
        eeg = (25 * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 4, (19, 512))).astype(np.float32)
        with ShardWriter(root, config=PreprocessConfig(target_sfreq=256, window_seconds=1),
                         generation=0 if val else generation, manifest_format="jsonl",
                         recording_id_start=base, window_uid_start=base) as writer:
            writer.add_record(eeg, list(CHANNEL_3D_POSITIONS)[:19], sfreq=256,
                              dataset_id=dataset, subject_id="subject", split="val" if val else "train")
        meta = json.loads((root / "build_meta.json").read_text())
        rows = _read_table(root / meta["shard_index_file"], "jsonl")
        for row in rows:
            cache.admit(row, payload_src=root / row["shard_relpath"], manifest_src=root / row["manifest_relpath"])
        cache.register_metadata(generation, recordings_rows=_read_table(root / meta["recordings_file"], "jsonl"),
                                subjects=[f"{dataset}:subject"],
                                config={k: meta[k] for k in ("target_sfreq", "window_seconds", "window_samples", "max_abs_uv")},
                                shard_relpaths=[r["shard_relpath"] for r in rows])
        infos[generation] = rows
    panel = {"version": 2, "campaign": "l2-test", "dataset_ids": ["l2_val"],
             "subjects": ["l2_val:subject"], "window_ids": [], "shard_hashes": {}}
    for row in infos[-1]:
        panel["shard_hashes"][row["shard_relpath"]] = [row["payload_sha256"], row["manifest_sha256"]]
        panel["window_ids"].extend(int(r["window_uid"]) for r in _read_table(cache.store_dir / row["manifest_relpath"], "jsonl"))
    panel["window_ids"].sort()
    panel["validation_panel_sha256"] = cache.panel_digest(panel)
    cache.db.execute("INSERT OR REPLACE INTO cache_meta VALUES ('validation_panel', ?)", (json.dumps(panel),))
    cache.db.execute("INSERT OR REPLACE INTO cache_meta VALUES ('validation_required', ?)",
                     (json.dumps(["l2-test", ["l2_val"]]),))
    cache.db.commit()
    cfg = EEGDataConfig(corpus_dir=str(cache.root_dir / "view"), bucket_batch_sizes=1,
                        num_workers=0, pin_memory=False, verify_manifest=False)
    consumer = StreamConsumer(cache, cfg, out / "stream_ledger.jsonl", seed=42,
                              growing={"campaign": "l2-test", "validation_datasets": ["l2_val"]},
                              recovery={"pin_checkpoint_generation": True, "exact_resume": True})
    consumer.open()
    consumer.cycle, consumer.step_offset = 3, 1
    checkpoint = out / "checkpoints/checkpoint_00000010_l2test"
    checkpoint.mkdir(parents=True)
    cache.pin_snapshot(0, pin_id=checkpoint.name, source_view=consumer.dataset.root_dir,
                       reason=f"checkpoint:{checkpoint.parent}", checkpoint_step=10)
    stream = consumer.state_dict()
    stream.update(snapshot_pin_id=checkpoint.name, snapshot_generation=0, checkpoint_step=10,
                  snapshot_sha256=hashlib.sha256(json.dumps(consumer.dataset.meta, sort_keys=True).encode()).hexdigest())
    state = {"step": 10, "contract": {"world_size": 4, "accumulation": 2, "generation": 0},
             "config_fingerprint": "l2-test", "stream_state": stream}
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    torch.save(torch.tensor([1.0]), checkpoint / "model.pt")
    from neobert.eeg.checkpoint import _manifest
    (checkpoint / "manifest.json").write_text(json.dumps(_manifest(checkpoint), sort_keys=True))
    (checkpoint / "COMMITTED").write_text(hashlib.sha256((checkpoint / "manifest.json").read_bytes()).hexdigest())
    (out / "latest_checkpoint").symlink_to(Path("checkpoints") / checkpoint.name)
    cache.advance_generation(1)
    cache.pin_snapshot(1, pin_id="unrelated_pin", checkpoint_step=11)
    cache.advance_generation(2)
    cfg_path = source / "training.yaml"
    cfg_path.write_text("data:\n  corpus_dir: ignored\n  patch_samples: 32\n  bucket_batch_sizes: 1\n")
    (cache.root_dir / "producer_status.json").write_text('{"state":"idle"}')
    (cache.root_dir / "catalog_ledger.jsonl").write_text('{"event":"batch_plan"}\n')
    try:
        yield {"source": source, "output": out, "cache": cache, "checkpoint": checkpoint,
               "config": cfg_path, "infos": infos, "panel": panel}
    finally:
        consumer = None
        cache.close()


def _build_l2(src, tmp_path, **kwargs):
    return build_archive(output_dir=src["output"], cache_dir=src["cache"].root_dir,
                         archive_parent=tmp_path / "archives", label="L2_test",
                         configs=[src["config"]], **kwargs)


def test_l2_wal_single_copy_source_removal_and_relocated_advance(l2_source, tmp_path):
    src = l2_source
    cache = src["cache"]
    assert cache.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert cache.db.execute("SELECT DISTINCT split FROM shards ORDER BY split").fetchall() == [(0,), (1,)]
    # Evicted store members remain protected by the real checkpoint pin.
    rel = src["infos"][0][0]["shard_relpath"]
    (cache.store_dir / rel).unlink(missing_ok=True)
    cache.db.execute("UPDATE shards SET state='evicted' WHERE shard_relpath=?", (rel,))
    cache.db.commit()
    bundle = _build_l2(src, tmp_path)
    manifest = json.loads((bundle / "archive_manifest.json").read_text())
    assert manifest["source_current_generation"] == 2
    assert manifest["archived_future_generations"] == [1]
    snap = bundle / "cache/snapshots" / src["checkpoint"].name
    assert {p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()} == set(manifest["snapshot_metadata_files"])
    for row in src["infos"][-1]:
        assert (bundle / "cache/store" / row["shard_relpath"]).is_file()
        assert (bundle / "cache/store" / row["manifest_relpath"]).is_file()
    assert not (bundle / "cache/cache_state.db-wal").exists()
    assert (bundle / "configs/training.yaml").read_text() == src["config"].read_text()
    assert (bundle / "RELOCATE_README.md").is_file()
    assert os.stat(bundle / "cache/store" / rel).st_ino != os.stat(cache.root_dir / "snapshots" / src["checkpoint"].name / rel).st_ino
    with sqlite3.connect(bundle / "cache/cache_state.db") as db:
        assert db.execute("SELECT pin_id FROM snapshot_pins").fetchall() == [(src["checkpoint"].name,)]
        assert db.execute("SELECT value FROM cache_meta WHERE key='current_generation'").fetchone() == ("0",)
        assert db.execute("SELECT generation FROM metadata WHERE generation>0").fetchall() == [(1,)]
        for r, m in db.execute("SELECT shard_relpath,manifest_relpath FROM shards WHERE state='resident'"):
            assert (bundle / "cache/store" / r).is_file() and (bundle / "cache/store" / m).is_file()
    cache.close()
    shutil.rmtree(src["source"])
    report = verify_archive(bundle, verify_restore=True)
    assert report["checkpoint_resolved"] and report["resume_view_relocated"]
    assert report["stream_coordinates_restored"] and report["advanced_to_generation"] == 1
    assert report["train_windows"] == report["validation_windows"] == 2
    restored = restore_archive(bundle, tmp_path / "different_root")
    for member in manifest["snapshot_members"]:
        assert os.stat(restored["cache_dir"] / "store" / member).st_ino == os.stat(restored["snapshot_dir"] / member).st_ino
        assert os.stat(restored["cache_dir"] / "store" / member).st_ino != os.stat(bundle / "cache/store" / member).st_ino
    for original, copied in ((bundle / "cache/cache_state.db", restored["cache_dir"] / "cache_state.db"),
                             (bundle / "checkpoint/trainer_state.json", restored["checkpoint_dir"] / "trainer_state.json")):
        assert original.stat().st_ino != copied.stat().st_ino
    with sqlite3.connect(restored["cache_dir"] / "cache_state.db") as db:
        assert db.execute("SELECT snapshot_dir,reason FROM snapshot_pins").fetchone() == (
            str(restored["snapshot_dir"]), f"checkpoint:{restored['checkpoint_dir'].parent}")
    (bundle / "cache/store" / rel).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_archive(bundle)


@pytest.mark.parametrize("fault", ["missing", "malformed", "digest", "membership"])
def test_l2_rejects_invalid_frozen_panel(l2_source, tmp_path, fault):
    cache = l2_source["cache"]
    if fault == "missing":
        cache.db.execute("DELETE FROM cache_meta WHERE key='validation_panel'")
    else:
        panel = dict(l2_source["panel"])
        if fault == "malformed":
            panel = []
        elif fault == "digest":
            panel["validation_panel_sha256"] = "0" * 64
        else:
            panel["shard_hashes"] = {}
            panel["validation_panel_sha256"] = cache.panel_digest(panel)
        cache.db.execute("UPDATE cache_meta SET value=? WHERE key='validation_panel'", (json.dumps(panel),))
    cache.db.commit()
    with pytest.raises(ValueError, match="validation panel|frozen validation"):
        _build_l2(l2_source, tmp_path)
    assert not (tmp_path / "archives/L2_test").exists()


def test_l2_rejects_missing_payload_and_untracked_files(l2_source, tmp_path):
    bundle = _build_l2(l2_source, tmp_path)
    rel = l2_source["infos"][-1][0]["shard_relpath"]
    missing = bundle / "cache/store" / rel
    saved = missing.read_bytes()
    missing.unlink()
    with pytest.raises(ValueError, match="file set"):
        verify_archive(bundle)
    missing.write_bytes(saved)
    (bundle / "unexpected").write_text("untracked")
    with pytest.raises(ValueError, match="file set"):
        verify_archive(bundle)


def test_l2_missing_required_source_file_fails_closed(l2_source, tmp_path):
    rel = l2_source["infos"][1][0]["shard_relpath"]
    (l2_source["cache"].store_dir / rel).unlink()
    for view in l2_source["cache"].root_dir.glob("view_gen*"):
        (view / rel).unlink(missing_ok=True)
    (l2_source["cache"].root_dir / "snapshots/unrelated_pin" / rel).unlink(missing_ok=True)
    with pytest.raises(FileNotFoundError, match="referenced store file"):
        _build_l2(l2_source, tmp_path)


def test_l2_zero_future_generations_and_existing_destination(l2_source, tmp_path):
    bundle = _build_l2(l2_source, tmp_path, max_future_generations=0)
    report = verify_archive(bundle, verify_restore=True)
    assert report["archived_future_generations"] == [] and report["advanced_to_generation"] is None
    with pytest.raises(FileExistsError):
        restore_archive(bundle, tmp_path)
    with pytest.raises(ValueError, match="outside the archive"):
        restore_archive(bundle, bundle / "bad")
    with pytest.raises(ValueError, match="max_future_generations"):
        _build_l2(l2_source, tmp_path, max_future_generations=-1)
