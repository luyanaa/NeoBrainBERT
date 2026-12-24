"""Unit tests for SDPA dtype fix, Panel A/B metrics, L1 milestones and L2 archive."""
from __future__ import annotations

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
from neobert.eeg.milestones import MilestoneExporter, format_milestone_label, verify_sha256sums
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective, representation_diagnostics
from neobert.eeg.trainer import EEGTrainer
from neobert.eeg.masking import EEGMasker, MaskSchedule
from scripts.archive_l2_checkpoint import build_archive, verify_archive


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


def test_l2_archive_wal_safe_backup_and_tamper_detection(tmp_path: Path):
    # Minimal committed checkpoint directory matching neobert.eeg.checkpoint format.
    out_dir = tmp_path / "out"
    ckpt_dir = out_dir / "checkpoints" / "checkpoint_00000010_abc12345"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "weights.bin").write_bytes(b"weights")
    (ckpt_dir / "mask_rng_rank0.pt").write_bytes(b"rng")
    state = {
        "step": 10,
        "contract": {"world_size": 1, "accumulation": 1, "generation": 0},
        "config_fingerprint": "deadbeef",
        "stream_state": {
            "snapshot_pin_id": ckpt_dir.name,
            "snapshot_generation": 0,
            "snapshot_sha256": "abc",
        },
    }
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(state))
    from neobert.eeg.checkpoint import _manifest
    from neobert.eeg.shards import _sha256_file
    (ckpt_dir / "manifest.json").write_text(json.dumps(_manifest(ckpt_dir), sort_keys=True))
    (ckpt_dir / "COMMITTED").write_text(_sha256_file(ckpt_dir / "manifest.json"))
    (out_dir / "latest_checkpoint").symlink_to(Path("checkpoints") / ckpt_dir.name)
    (out_dir / "stream_ledger.jsonl").write_text('{"event":"checkpoint"}\n')

    # Cache with active WAL mode and pinned snapshot + referenced shard + val shard.
    cache_dir = tmp_path / "cache"
    store_dir = cache_dir / "store"
    (store_dir / "shards").mkdir(parents=True)
    (store_dir / "shards" / "t0.bin").write_bytes(b"train-shard")
    (store_dir / "shards" / "t0.man").write_bytes(b"train-man")
    (store_dir / "shards" / "v0.bin").write_bytes(b"val-shard")
    (store_dir / "shards" / "v0.man").write_bytes(b"val-man")

    snap_dir = cache_dir / "snapshots" / ckpt_dir.name
    snap_dir.mkdir(parents=True)
    (snap_dir / "build_meta.json").write_text(json.dumps({"shard_index_file": "shard_index.jsonl"}))
    (snap_dir / "shard_index.jsonl").write_text(
        json.dumps({"shard_relpath": "shards/t0.bin", "manifest_relpath": "shards/t0.man"}) + "\n"
    )
    (cache_dir / "producer_status.json").write_text('{"state":"idle"}')
    (cache_dir / "catalog_ledger.jsonl").write_text('{"event":"batch_plan"}\n')

    db_path = cache_dir / "cache_state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE snapshot_pins (pin_id TEXT, generation INT, checkpoint_step INT)")
    conn.execute("CREATE TABLE shards (shard_relpath TEXT, manifest_relpath TEXT, split TEXT)")
    conn.execute("INSERT INTO snapshot_pins VALUES (?, 0, 10)", (ckpt_dir.name,))
    conn.execute("INSERT INTO shards VALUES ('shards/v0.bin', 'shards/v0.man', 'val')")
    conn.commit()
    # Keep writer connection open to prove online WAL-safe backup works.
    try:
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text("model: {}\n")
        bundle = build_archive(
            output_dir=out_dir,
            cache_dir=cache_dir,
            archive_parent=tmp_path / "archive",
            label="L2_test",
            configs=[cfg_file],
            launch_cmd="accelerate launch ...",
        )
        res = verify_archive(bundle)
        assert res["ok"] is True and res["step"] == 10
        assert (bundle / "cache" / "store" / "shards" / "t0.bin").is_file()
        assert (bundle / "cache" / "store" / "shards" / "v0.bin").is_file()
        assert (bundle / "RELOCATE_README.md").is_file()
        assert (bundle / "configs" / "cfg.yaml").is_file()

        # Tamper detection must fail cleanly.
        (bundle / "cache" / "store" / "shards" / "t0.bin").write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify_archive(bundle)
    finally:
        conn.close()
