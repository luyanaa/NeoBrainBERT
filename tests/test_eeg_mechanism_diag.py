"""Unit tests for neobert.eeg.mechanism_diag (tiny CPU models)."""

from __future__ import annotations

import math

import torch

from neobert.eeg.mechanism_diag import (
    latent_utilization_analysis,
    montage_robustness,
    preprocessing_sensitivity_analysis,
    spatial_frequency_response,
    spatial_mixing_matrix,
)
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT


def _tiny_inputs(batch: int = 4, times: int = 4, channels: int = 12, patch_len: int = 8):
    torch.manual_seed(7)
    patches = torch.randn(batch, times, channels, patch_len)
    angles = torch.linspace(0, 2 * math.pi * (channels - 1) / channels, channels)
    xyz = torch.stack([0.08 * torch.cos(angles), 0.08 * torch.sin(angles), torch.full((channels,), 0.04)], dim=-1)
    coords = torch.zeros(batch, times, channels, 4)
    coords[..., :3] = xyz[None, None, :, :]
    coords[..., 3] = torch.arange(times, dtype=torch.float32).view(1, times, 1) * 0.5
    valid = torch.ones(batch, times, channels, dtype=torch.bool)
    ch_names = ["C3" if i == 0 else ("C4" if i == 6 else f"CH{i}") for i in range(channels)]
    return patches, coords, valid, ch_names


def _tiny_cfg(channels: int = 12) -> EEGModelConfig:
    return EEGModelConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        patch_len=8,
        layer_types=("t", "s"),
        qk_norm=True,
        num_queries=6,
    )


def test_mechanism_diagnostics_neobert_and_luna():
    patches, coords, valid, ch_names = _tiny_inputs()
    cfg = _tiny_cfg()
    m_neo = EEGNeoBERT(cfg).eval()
    m_luna = LUNAEGNeoBERT(cfg).eval()

    # 1. Spatial frequency response
    sfr = spatial_frequency_response(m_luna, patches, coords, valid, k_nn=4, max_modes=8, max_windows=2)
    assert sfr["final_depth_summary"]["low_gain"] >= 0.0
    assert math.isfinite(sfr["final_depth_summary"]["high_to_low_ratio"])
    assert len(sfr["modes"]) == 8

    # 2. Montage robustness separates drop_channels vs zero_channels
    mr_neo = montage_robustness(m_neo, patches, coords, valid, ch_names)
    mr_luna = montage_robustness(m_luna, patches, coords, valid, ch_names)
    for mr in (mr_neo, mr_luna):
        assert "random_drop_25pct" in mr["channel_perturbations"]
        assert "10mm" in mr["coord_jitter"]
        entry = mr["channel_perturbations"]["random_drop_50pct"]
        assert -1.0 <= entry["drop_channels"]["pooled_emb_cos"] <= 1.0
        assert 0.0 <= entry["zero_channels"]["pooled_linear_cka"] <= 1.0
        assert entry["drop_channels"]["pooled_emb_cos"] != entry["zero_channels"]["pooled_emb_cos"]
        assert "pad_zero_invalid" in entry and "pad_noise_invalid" in entry
        assert entry["pad_zero_invalid"]["max_abs_vs_drop_common"] < 1e-4
        assert entry["pad_zero_invalid"]["max_abs_vs_drop_pooled"] < 1e-4
        assert entry["pad_noise_invalid"]["max_abs_vs_drop_common"] < 1e-4
        assert entry["pad_noise_invalid"]["max_abs_vs_drop_pooled"] < 1e-4

    # 3. LUNA latent utilization (None for EEGNeoBERT)
    assert latent_utilization_analysis(m_neo, patches, coords, valid) is None
    lu = latent_utilization_analysis(m_luna, patches, coords, valid, num_probes=4, max_windows=2)
    assert lu is not None and lu["n_queries"] == 6
    assert len(lu["decoder_query_usage"]) == 6
    assert len(lu["per_query_grad_rms"]) == 6
    assert len(lu["per_query_ablation_rel_l2"]) == 6
    assert math.isclose(sum(lu["decoder_query_usage"]), 1.0, abs_tol=1e-3)
    assert all(x >= 0.0 and math.isfinite(x) for x in lu["per_query_ablation_rel_l2"])

    # 4. Spatial mixing matrix
    sm = spatial_mixing_matrix(m_luna, patches, coords, valid, ch_names, max_windows=2)
    assert len(sm["matrix"]) == 12 and len(sm["matrix"][0]) == 12
    assert sm["diag_mean"] > 0.0 and sm["off_diag_mean"] >= 0.0
    assert sm["c3_to_c4"] is not None and sm["c4_to_c3"] is not None
    assert sm["effective_mixing_radius_mm"] >= 0.0
    assert math.isfinite(sm["self_to_other_ratio"])

    # 5. Preprocessing sensitivity & representation stability
    p_alt = patches + 0.25 * torch.randn_like(patches)
    for mod in (m_neo, m_luna):
        ps = preprocessing_sensitivity_analysis(
            mod,
            (patches, coords, valid),
            {"lowfreq_removed": (p_alt, coords, valid)},
            max_windows=4,
        )
        v = ps["variants"]["lowfreq_removed"]
        assert set(v["depths"].keys()) == {"stem", "mid", "last"}
        assert len(v["layer_propagation"]) == cfg.num_hidden_layers + 2
        assert v["edge_vs_interior_last"] is not None
        assert 0.0 <= v["depths"]["last"]["pooled_cka"] <= 1.0001
