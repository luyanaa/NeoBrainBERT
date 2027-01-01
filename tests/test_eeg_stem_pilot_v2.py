"""Unit tests for the Next-Gen Stem/Masking Pilot v2 (S0-S5)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from neobert.eeg.masking import EEGMasker
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective, _stem_spectral_metrics
from neobert.eeg.pilot_model import SoftDCGatedLinear, build_pilot_trunk

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_cfg(**overrides):
    base = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=16,
        stem_type="hybrid",
        layer_types=("t", "s"),
        use_spd=False,
        use_legendre=False,
        use_query_unification=False,
        optimization={
            "sparse_stem": False,
            "sparse_spatial_attention": False,
            "sparse_temporal_attention": False,
            "fused_swiglu": False,
            "native_rmsnorm": False,
        },
    )
    base.update(overrides)
    return base


def _make_batch(bsz: int = 2, times: int = 12, chans: int = 6, patch_len: int = 16, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    patches = torch.randn(bsz, times, chans, patch_len, generator=gen)
    coords = torch.zeros(bsz, times, chans, 4)
    coords[..., :3] = torch.randn(1, 1, chans, 3, generator=gen) * 0.08
    coords[..., 3] = (torch.arange(times).float() * 0.5)[None, :, None]
    valid = torch.ones(bsz, times, chans, dtype=torch.bool)
    mask = torch.zeros(bsz, times, chans, dtype=torch.bool)
    mask[:, 4:8, :] = True
    return patches, coords, valid, mask


def test_default_off_parity():
    torch.manual_seed(11)
    cfg = EEGModelConfig(**_tiny_cfg())
    trunk = EEGNeoBERT(cfg)
    obj = EEGPretrainObjective(
        trunk, hidden_size=32, depths=(1, 2), patch_len=16, predictor_size=16,
        stem_iso_weight=0.0, stem_iso_target=1.0, sigreg_weight=0.0,
    )
    patches, coords, valid, mask = _make_batch()
    masker = EEGMasker(
        span_choices=(3, 4, 5), span_prob=1.0, channel_prob=0.0,
        bilateral_prob=0.0, spatial_prob=0.0, channel_consistent=True,
        temporal_guard_gap=0,
    )
    g1 = torch.Generator().manual_seed(99)
    m = masker(valid, ratio=0.5, channel_ratio=0.0, generator=g1, coords=coords)
    assert masker.last_jepa_mask is None
    assert masker.last_actual_jepa_target_ratio == masker.last_actual_mask_ratio
    assert masker.last_guard_fallback_ratio == 0.0

    batch_none = EEGBatch(patches=patches, coords=coords, mask=m, valid=valid, jepa_mask=None)
    batch_same = EEGBatch(patches=patches, coords=coords, mask=m, valid=valid, jepa_mask=m.clone())
    out_none = obj(batch_none, compute_diagnostics=True)
    out_same = obj(batch_same, compute_diagnostics=True)
    assert float(out_none["stem_iso_loss"].item()) == 0.0
    assert float((out_none["loss"] - out_same["loss"]).abs().item()) == 0.0
    assert float(out_none["stem_dc_gate"].item()) == 1.0


def test_s1_no_spec_multiscale():
    torch.manual_seed(12)
    trunk, _cfg = build_pilot_trunk(_tiny_cfg(model_type="neobert", stem_type="multiscale"))
    assert trunk.stem.spec_proj is None
    assert trunk.stem.spec_norm is None
    assert trunk.stem.conv_branches is not None
    obj = EEGPretrainObjective(trunk, hidden_size=32, depths=(1, 2), patch_len=16, predictor_size=16, sigreg_weight=0.0)
    patches, coords, valid, mask = _make_batch()
    out = obj(EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid), compute_diagnostics=True)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert torch.isfinite(trunk.stem.proj.weight.grad).all()


def test_s2_stem_iso_hinge_and_scale_invariance():
    torch.manual_seed(13)
    p_dim = 16
    # Isotropic (orthogonal rows) -> E_iso == 0 <= 1.0 -> exact 0 loss
    q, _ = torch.linalg.qr(torch.randn(32, p_dim))
    w_iso = q.clone().requires_grad_(True)
    loss_iso, _ = _stem_spectral_metrics(w_iso, None, iso_target=1.0, compute_diag=False, need_grad=True)
    assert float(loss_iso.item()) == 0.0

    # Strongly anisotropic rank-1-like matrix -> E_iso > 1.0 -> positive finite grad & scale invariant
    v = torch.ones(p_dim) / math.sqrt(float(p_dim))
    w_bad = (torch.randn(32, 1) @ v.unsqueeze(0) + 0.05 * torch.randn(32, p_dim)).detach().clone().requires_grad_(True)
    loss_1, _ = _stem_spectral_metrics(w_bad, None, iso_target=1.0, compute_diag=True, need_grad=True)
    assert float(loss_1.item()) > 0.0
    loss_1.backward()
    assert w_bad.grad is not None and torch.isfinite(w_bad.grad).all() and float(w_bad.grad.abs().sum()) > 0.0

    w_scaled = (w_bad.detach() * 7.5).requires_grad_(True)
    loss_c, _ = _stem_spectral_metrics(w_scaled, None, iso_target=1.0, compute_diag=False, need_grad=True)
    assert torch.allclose(loss_1.detach(), loss_c.detach(), rtol=1e-5, atol=1e-6)


def test_s3_soft_dc_gate_orthogonality_bypass_resistance_and_strict_roundtrip():
    torch.manual_seed(14)
    base = nn.Linear(16, 32, bias=True)
    gated = SoftDCGatedLinear(base, init_logit=-2.1972246)
    x = torch.randn(4, 10, 16)
    y = gated(x)
    w_eff = gated.effective_weight()
    y_ref = torch.nn.functional.linear(x, w_eff, gated.bias)
    assert float((y - y_ref).abs().max().item()) < 1e-6

    # Verify AC/DC orthogonality and norm-matched DC amplitude
    v_dc = torch.full((16,), 1.0 / math.sqrt(16.0))
    dc_col = w_eff @ v_dc
    w_ac = w_eff - dc_col.unsqueeze(1) * v_dc.unsqueeze(0)
    ac_rms = w_ac.norm("fro") / math.sqrt(15.0)
    expected_dc = torch.sigmoid(gated.dc_gate_logit).item() * ac_rms.item()
    assert abs(float(dc_col.norm(2).item()) - expected_dc) < 1e-5

    # Rescaling-bypass resistance: scaling w_dc by 100x leaves W_eff and y invariant!
    w_orig = gated.weight.detach().clone()
    w_dc0 = w_orig @ v_dc
    w_ac0 = w_orig - w_dc0.unsqueeze(1) * v_dc.unsqueeze(0)
    w_bypass = w_ac0 + (100.0 * w_dc0).unsqueeze(1) * v_dc.unsqueeze(0)
    gated_b = copy.deepcopy(gated)
    with torch.no_grad():
        gated_b.weight.copy_(w_bypass)
    assert float((gated_b.effective_weight() - w_eff).abs().max().item()) < 1e-5
    assert float((gated_b(x) - y).abs().max().item()) < 1e-5

    # Gradient reaches dc_gate_logit, EMA updates it, strict=True save/load matches bit-exact
    m_cfg = _tiny_cfg(model_type="neobert_pilot", stem_dc_gate=True, stem_dc_gate_init=-2.1972246)
    trunk, _ = build_pilot_trunk(m_cfg)
    assert isinstance(trunk.stem.proj, SoftDCGatedLinear)
    assert trunk.stem.proj.dc_gate_logit.ndim == 1
    obj = EEGPretrainObjective(trunk, hidden_size=32, depths=(1, 2), patch_len=16, predictor_size=16, sigreg_weight=0.0)
    patches, coords, valid, mask = _make_batch()
    out = obj(EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid), compute_diagnostics=True)
    out["loss"].backward()
    assert trunk.stem.proj.dc_gate_logit.grad is not None
    assert torch.isfinite(trunk.stem.proj.dc_gate_logit.grad).all()
    assert float(trunk.stem.proj.dc_gate_logit.grad.abs().item()) > 0.0
    assert abs(float(out["stem_dc_gate"].item()) - 0.10) < 1e-3

    # Simulate optimizer step on dc_gate_logit and EMA update
    before_ema = float(obj.target.module.stem.proj.dc_gate_logit.item())
    with torch.no_grad():
        trunk.stem.proj.dc_gate_logit.add_(0.5)
    obj.update_ema(step=1, total_steps=10)
    after_ema = float(obj.target.module.stem.proj.dc_gate_logit.item())
    assert after_ema != before_ema

    # strict=True reload round-trip
    sd = trunk.state_dict()
    reloaded, _ = build_pilot_trunk(m_cfg)
    reloaded.load_state_dict(sd, strict=True)
    reloaded.eval()
    trunk.eval()
    with torch.inference_mode():
        o1 = trunk(patches.reshape(2, -1, 16), coords.reshape(2, -1, 4), mask=None, valid=valid.reshape(2, -1), grid=(12, 6))[-1]
        o2 = reloaded(patches.reshape(2, -1, 16), coords.reshape(2, -1, 4), mask=None, valid=valid.reshape(2, -1), grid=(12, 6))[-1]
    assert float((o1 - o2).abs().max().item()) == 0.0


def test_s4_temporal_guard_gap_zero_adjacency_and_fallback():
    masker = EEGMasker(
        span_choices=(3, 4, 5), span_prob=1.0, channel_prob=0.0,
        bilateral_prob=0.0, spatial_prob=0.0, channel_consistent=True,
        temporal_guard_gap=1,
    )
    gen = torch.Generator().manual_seed(2027)
    for _ in range(50):
        valid = torch.ones(2, 30, 8, dtype=torch.bool)
        coords = torch.zeros(2, 30, 8, 4)
        m = masker(valid, ratio=0.5, channel_ratio=0.0, generator=gen, coords=coords)
        jm = masker.last_jepa_mask
        assert jm is not None
        assert not (jm & ~m).any()
        assert not (jm & ~valid).any()
        assert masker.last_guard_fallback_ratio == 0.0
        vis = valid & ~m
        for b in range(2):
            vis_t = torch.nonzero(vis[b].any(dim=-1), as_tuple=False).squeeze(-1)
            tgt_t = torch.nonzero(jm[b].any(dim=-1), as_tuple=False).squeeze(-1)
            assert tgt_t.numel() > 0
            for t in tgt_t.tolist():
                assert int((vis_t - t).abs().min().item()) >= 2

    # Short sequence safety fallback (T=3, g=1)
    valid_s = torch.ones(2, 3, 4, dtype=torch.bool)
    coords_s = torch.zeros(2, 3, 4, 4)
    ms = masker(valid_s, ratio=0.67, channel_ratio=0.0, generator=gen, coords=coords_s)
    jms = masker.last_jepa_mask
    assert jms is not None and not (jms & ~ms).any()
    assert jms.flatten(1).any(dim=1).all()

    # Guard tokens stay excluded from online attention and JEPA loss
    torch.manual_seed(15)
    trunk, _ = build_pilot_trunk(_tiny_cfg(model_type="neobert"))
    obj = EEGPretrainObjective(trunk, hidden_size=32, depths=(1, 2), patch_len=16, predictor_size=16, sigreg_weight=0.0)
    patches, coords, valid, _ = _make_batch(times=12, chans=6)
    mask_in = torch.zeros(2, 12, 6, dtype=torch.bool)
    mask_in[:, 3:8, :] = True  # t=3,7 are guard tokens adjacent to visible t=2,8
    jepa_tgt = torch.zeros(2, 12, 6, dtype=torch.bool)
    jepa_tgt[:, 4:7, :] = True  # strictly interior
    patches_mod = patches.clone()
    patches_mod[:, 3, :, :] += 1000.0  # perturb guard token input!
    with torch.no_grad():
        st1 = trunk(patches.reshape(2, -1, 16), coords.reshape(2, -1, 4), mask=mask_in.reshape(2, -1), valid=valid.reshape(2, -1), grid=(12, 6))[-1]
        st2 = trunk(patches_mod.reshape(2, -1, 16), coords.reshape(2, -1, 4), mask=mask_in.reshape(2, -1), valid=valid.reshape(2, -1), grid=(12, 6))[-1]
    assert float((st1 - st2).abs().max().item()) == 0.0
    out = obj(EEGBatch(patches=patches, coords=coords, mask=mask_in, valid=valid, jepa_mask=jepa_tgt))
    assert torch.equal(out["jepa_mask"], jepa_tgt.reshape(2, -1))
    assert torch.equal(out["mask"], mask_in.reshape(2, -1))


def test_s5_combined_and_diagnostics():
    torch.manual_seed(16)
    trunk, _ = build_pilot_trunk(_tiny_cfg(model_type="neobert"))
    obj = EEGPretrainObjective(
        trunk, hidden_size=32, depths=(1, 2), patch_len=16, predictor_size=16,
        stem_iso_weight=0.02, stem_iso_target=1.0, sigreg_weight=0.0,
    )
    patches, coords, valid, _ = _make_batch(times=16, chans=6)
    masker = EEGMasker(
        span_choices=(3, 4, 5), span_prob=1.0, channel_prob=0.0,
        bilateral_prob=0.0, spatial_prob=0.0, channel_consistent=True,
        temporal_guard_gap=1,
    )
    m = masker(valid, ratio=0.5, channel_ratio=0.0, generator=torch.Generator().manual_seed(5), coords=coords)
    out = obj(
        EEGBatch(patches=patches, coords=coords, mask=m, valid=valid, jepa_mask=masker.last_jepa_mask),
        compute_diagnostics=True,
    )
    for k in ("stem_iso_loss", "stem_e_iso", "stem_pr", "stem_dc_share", "stem_edge_share", "stem_dc_gate"):
        assert k in out and torch.isfinite(out[k])
    out["loss"].backward()
    assert torch.isfinite(trunk.stem.proj.weight.grad).all()


@pytest.mark.parametrize(
    "fname",
    ["s0_hybrid.yaml", "s1_no_spec.yaml", "s2_lin_iso.yaml", "s3_lin_dc_gate.yaml", "s4_guard_gap.yaml", "s5_iso_guard.yaml"],
)
def test_pilot_yaml_configs_load(fname: str):
    data = yaml.safe_load((REPO_ROOT / "conf" / "pilot_stem_v2" / fname).read_text(encoding="utf-8"))
    assert "model" in data and "objective" in data and "masking" in data
    assert data["data"]["data_seed"] == 42 and data["data"]["augment_seed"] == 42
    assert data["masking"]["span_choices"] == [3, 4, 5]
    assert data["masking"]["channel_consistent"] is True
