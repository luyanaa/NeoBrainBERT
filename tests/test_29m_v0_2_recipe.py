"""Unit tests for NeoBrainBERT-29M v0.2 recipe components."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from accelerate import Accelerator
from safetensors.torch import save_file

from neobert.eeg.masking import EEGMasker, MaskSchedule
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective
from neobert.eeg.trainer import build_trainer
from scripts.v0_2_29m.export_spectral_variants import build_spectral_variant_matrix, export_variants

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_full_cfg(tmp_path: Path, **opt_overrides):
    opt = {
        "lr": 0.0005,
        "stem_linear_lr_scale": 0.25,
        "stem_conv_lr_scale": 1.0,
        "stem_spectral_lr_scale": 0.5,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.05,
    }
    opt.update(opt_overrides)
    return {
        "model": {
            "model_type": "neobert",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 128,
            "stem_type": "hybrid",
            "layer_types": ["t", "s"],
            "use_spd": False,
            "use_legendre": False,
            "use_query_unification": False,
            "optimization": {
                "sparse_stem": False,
                "sparse_spatial_attention": False,
                "sparse_temporal_attention": False,
                "fused_swiglu": False,
                "native_rmsnorm": False,
            },
        },
        "objective": {
            "depths": [1, 2],
            "predictor_size": 16,
            "jepa_weight": 1.0,
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.0,
            "jepa_loss_type": "smooth_l1",
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.4,
            "end_channel_ratio": 0.4,
        },
        "optimizer": opt,
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 5,
            "decay_steps": 40,
            "final_ratio": 0.1,
        },
        "trainer": {
            "max_steps": 40,
            "grad_clip": 1.0,
            "mixed_precision": "no",
            "log_interval": 1,
            "eval_interval": 0,
            "save_steps": 0,
            "seed": 42,
            "output_dir": str(tmp_path / "run"),
        },
    }


def test_branch_param_groups_and_proportional_cosine_including_resume(tmp_path: Path):
    cfg = _tiny_full_cfg(tmp_path)
    acc = Accelerator(cpu=True)
    tr = build_trainer(cfg, accelerator=acc)
    names = {tr.group_names[i]: i for i in tr.group_names}
    assert set(names) == {
        "encoder_decay",
        "stem_linear_decay",
        "stem_conv_decay",
        "stem_spectral_decay",
        "head_decay",
        "no_decay",
    }
    assert names["encoder_decay"] == 0
    # Verify stem.proj.bias is placed in no_decay (wd=0.0, lr_scale=1.0), NOT stem_linear_decay.
    proj_bias = tr.objective.trunk.stem.proj.bias
    proj_weight = tr.objective.trunk.stem.proj.weight
    no_decay_ids = {id(p) for p in tr.optimizer.param_groups[names["no_decay"]]["params"]}
    lin_ids = {id(p) for p in tr.optimizer.param_groups[names["stem_linear_decay"]]["params"]}
    assert id(proj_bias) in no_decay_ids and id(proj_bias) not in lin_ids
    assert id(proj_weight) in lin_ids
    assert tr.optimizer.param_groups[names["no_decay"]]["weight_decay"] == 0.0
    assert tr.optimizer.param_groups[names["stem_linear_decay"]]["weight_decay"] == 0.05

    # Exact proportional cosine at EVERY step 0..40 (including peak & eta_min).
    tr._apply_head_lr()
    for step in range(41):
        base = tr.optimizer.param_groups[0]["lr"]
        lin = tr.optimizer.param_groups[names["stem_linear_decay"]]["lr"]
        conv = tr.optimizer.param_groups[names["stem_conv_decay"]]["lr"]
        spec = tr.optimizer.param_groups[names["stem_spectral_decay"]]["lr"]
        nd = tr.optimizer.param_groups[names["no_decay"]]["lr"]
        assert math.isclose(lin, base * 0.25, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        assert math.isclose(conv, base * 1.00, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        assert math.isclose(spec, base * 0.50, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        assert math.isclose(nd, base * 1.00, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        if step == 5:
            assert math.isclose(base, 0.0005, rel_tol=1e-5)
        if step == 40:
            assert math.isclose(base, 0.00005, rel_tol=1e-5)
        tr.scheduler.step()
        tr._apply_head_lr()

    # Check resume restores exact proportional scaling after load_state_dict.
    tr2 = build_trainer(cfg, accelerator=Accelerator(cpu=True))
    tr2.scheduler.step()
    tr2.scheduler.step()
    tr2._apply_head_lr()
    expected_base = tr2.optimizer.param_groups[0]["lr"]
    sd_sched = tr2.scheduler.state_dict()
    tr3 = build_trainer(cfg, accelerator=Accelerator(cpu=True))
    tr3.scheduler.load_state_dict(sd_sched)
    tr3._apply_head_lr()
    assert math.isclose(tr3.optimizer.param_groups[0]["lr"], expected_base, rel_tol=1e-6)
    assert math.isclose(tr3.optimizer.param_groups[names["stem_linear_decay"]]["lr"], expected_base * 0.25, rel_tol=1e-6)
    assert math.isclose(tr3.optimizer.param_groups[names["stem_spectral_decay"]]["lr"], expected_base * 0.50, rel_tol=1e-6)


def test_default_off_two_group_parity(tmp_path: Path):
    cfg = _tiny_full_cfg(tmp_path, stem_linear_lr_scale=1.0, stem_conv_lr_scale=1.0, stem_spectral_lr_scale=1.0)
    tr = build_trainer(cfg, accelerator=Accelerator(cpu=True))
    assert len(tr.optimizer.param_groups) == 2
    masker = EEGMasker(span_choices=(3, 4, 5), span_prob=1.0, channel_prob=0.0, bilateral_prob=0.0, spatial_prob=0.0, channel_consistent=True)
    valid = torch.ones(4, 16, 6, dtype=torch.bool)
    _ = masker(valid, 0.5, 0.0, generator=torch.Generator().manual_seed(1))
    assert masker.last_jepa_mask is None
    assert masker.last_mask_modes is None


def test_mixed_70_20_10_guard_mask_and_panel_c_metrics():
    masker = EEGMasker(
        span_choices=(3, 4, 5),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        spatial_prob=0.0,
        channel_consistent=True,
        guard_span_prob=0.20,
        long_span_prob=0.10,
        long_span_choices=(6, 7, 8),
        guard_gap_width=1,
    )
    gen = torch.Generator().manual_seed(2027)
    counts = {0: 0, 1: 0, 2: 0}
    for _ in range(100):
        valid = torch.ones(10, 30, 6, dtype=torch.bool)
        coords = torch.zeros(10, 30, 6, 4)
        m = masker(valid, 0.5, 0.0, generator=gen, coords=coords)
        jm = masker.last_jepa_mask
        modes = masker.last_mask_modes
        assert jm is not None and modes is not None
        assert masker.last_guard_fallback_ratio == 0.0
        assert not (jm & ~m).any()
        vis = valid & ~m
        for b in range(10):
            mid = int(modes[b].item())
            counts[mid] += 1
            if mid == 1:
                vis_t = torch.nonzero(vis[b].any(dim=-1), as_tuple=False).squeeze(-1)
                tgt_t = torch.nonzero(jm[b].any(dim=-1), as_tuple=False).squeeze(-1)
                assert tgt_t.numel() > 0
                for t in tgt_t.tolist():
                    assert int((vis_t - t).abs().min().item()) >= 2
            else:
                assert torch.equal(jm[b], m[b] & valid[b])
    tot = sum(counts.values())
    assert 0.62 <= counts[0] / tot <= 0.78
    assert 0.14 <= counts[1] / tot <= 0.26
    assert 0.05 <= counts[2] / tot <= 0.15

    # Short T=3 fallback check
    ms = masker(torch.ones(12, 3, 4, dtype=torch.bool), 0.67, 0.0, generator=gen)
    assert masker.last_jepa_mask is not None and masker.last_jepa_mask.flatten(1).any(dim=1).all()
    assert not (masker.last_jepa_mask & ~ms).any()

    # Objective per-mode losses + Panel C Parseval stem diagnostics + guard token attention exclusion
    torch.manual_seed(3)
    cfg = EEGModelConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
        patch_len=128, stem_type="hybrid", layer_types=("t", "s"),
        use_spd=False, use_legendre=False, use_query_unification=False,
        optimization={"sparse_stem": False, "sparse_spatial_attention": False, "sparse_temporal_attention": False, "fused_swiglu": False, "native_rmsnorm": False},
    )
    trunk = EEGNeoBERT(cfg)
    obj = EEGPretrainObjective(trunk, hidden_size=32, depths=(1, 2), patch_len=128, predictor_size=16, sigreg_weight=0.0)
    patches = torch.randn(3, 12, 6, 128)
    coords = torch.zeros(3, 12, 6, 4)
    valid = torch.ones(3, 12, 6, dtype=torch.bool)
    mask = torch.zeros(3, 12, 6, dtype=torch.bool)
    mask[:, 3:8, :] = True
    jepa_m = mask.clone()
    jepa_m[1, 3, :] = False
    jepa_m[1, 7, :] = False
    modes = torch.tensor([0, 1, 2], dtype=torch.long)
    out = obj(EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid, jepa_mask=jepa_m, mask_modes=modes), compute_diagnostics=True)
    for k in (
        "jepa_loss_orig", "jepa_loss_guard", "jepa_loss_long",
        "mask_tokens_orig", "mask_tokens_guard", "mask_tokens_long",
        "stem_e_iso", "stem_pr", "stem_top1_energy", "stem_dc_share",
        "stem_mu_share", "stem_beta_share", "stem_edge_share",
    ):
        assert k in out and torch.isfinite(out[k]), f"bad key {k}"
    assert float(out["mask_tokens_orig"].item()) == 5 * 6
    assert float(out["mask_tokens_guard"].item()) == 3 * 6
    assert float(out["mask_tokens_long"].item()) == 5 * 6
    assert 0.0 <= float(out["stem_mu_share"].item()) <= 1.0
    assert 0.0 <= float(out["stem_beta_share"].item()) <= 1.0
    assert 0.0 <= float(out["stem_top1_energy"].item()) <= 1.0
    out["loss"].backward()


def test_export_spectral_variants_roundtrip(tmp_path: Path):
    torch.manual_seed(5)
    w = torch.randn(64, 32, dtype=torch.float32)
    bundle = tmp_path / "b"
    bundle.mkdir()
    save_file({"stem.proj.weight": w}, str(bundle / "student.safetensors"))
    orig_bytes = (bundle / "student.safetensors").read_bytes()
    meta = export_variants(bundle, write_safetensors=True)
    assert (bundle / "student.safetensors").read_bytes() == orig_bytes
    assert meta["variants"]["gamma_100"]["max_abs_vs_raw"] < 1e-6
    assert abs(meta["variants"]["gamma_000"]["cond"] - 1.0) < 1e-6
    assert (bundle / "student_gamma_050.safetensors").is_file()
    assert (bundle / "student_gamma_000.safetensors").is_file()
    w_p2, _, st_p2 = build_spectral_variant_matrix(w.numpy(), 0.5)
    assert abs(st_p2["frob_norm"] - float(np.linalg.norm(w.numpy()))) < 1e-6
    assert np.isfinite(w_p2).all()


@pytest.mark.parametrize("fname", ["pretrain_29m_v0_2_safe.yaml", "pretrain_29m_v0_2_guard.yaml"])
def test_v0_2_yaml_configs_load(fname: str):
    data = yaml.safe_load((REPO_ROOT / "conf" / "v0_2_29m" / fname).read_text(encoding="utf-8"))
    assert data["model"]["hidden_size"] == 448
    assert data["model"]["num_hidden_layers"] == 12
    assert data["model"]["num_attention_heads"] == 7
    assert data["optimizer"]["stem_linear_lr_scale"] == 0.25
    assert data["optimizer"]["stem_spectral_lr_scale"] == 0.5
    assert data["scheduler"]["decay_steps"] == data["trainer"]["max_steps"]
    assert data["data"]["data_seed"] == 42 and data["data"]["augment_seed"] == 42
    assert len(data["trainer"]["milestones"]["thresholds"]) == 28
