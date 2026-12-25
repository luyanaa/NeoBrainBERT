"""Contract tests for the patch stem and SPD whitening."""

import pytest
import torch

import importlib.util
from pathlib import Path

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.stem import PatchStem, SPDWhitening, ruiz_pow2_scales


def test_patch_stem_shape():
    stem = PatchStem(patch_len=8, hidden_size=16)
    tokens = torch.randn(2, 6, 8)

    assert stem(tokens).shape == (2, 6, 16)


def test_spd_identity_at_initialisation():
    whitening = SPDWhitening(residual=True)
    x = torch.randn(1, 2, 8, 16)

    torch.testing.assert_close(whitening(x, (2, 8)), x)


def test_spd_whitens_channel_covariance():
    torch.manual_seed(0)
    whitening = SPDWhitening(eps=1e-5, residual=False)
    x = torch.randn(1, 1, 8, 64)

    y = whitening(x, (1, 8))
    covariance = y[0, 0] @ y[0, 0].transpose(0, 1) / 64

    torch.testing.assert_close(
        covariance, torch.eye(8), atol=1e-3, rtol=1e-3
    )


def test_spd_single_channel_is_identity():
    whitening = SPDWhitening(residual=False)
    x = torch.randn(1, 1, 1, 8)

    torch.testing.assert_close(whitening(x, (1, 1)), x)


def test_spd_requires_grid_in_stem():
    stem = PatchStem(patch_len=8, hidden_size=16, use_spd=True)

    with pytest.raises(ValueError, match="grid"):
        stem(torch.randn(2, 6, 8))


def test_stem_variable_channels():
    stem = PatchStem(patch_len=8, hidden_size=16, use_spd=True)

    for channels in (1, 3, 8):
        tokens = torch.randn(2, 2 * channels, 8)
        assert stem(tokens, grid=(2, channels)).shape == (2, 2 * channels, 16)


def test_stem_rejects_bad_patch_length():
    stem = PatchStem(patch_len=8, hidden_size=16)

    with pytest.raises(ValueError, match="patch_len"):
        stem(torch.randn(2, 6, 4))


def test_patch_norm_removes_per_patch_gain_and_offset():
    stem = PatchStem(patch_len=8, hidden_size=16, patch_norm=True)
    tokens = torch.randn(2, 5, 8)

    baseline = stem(tokens)
    transformed = stem(tokens * 10.0 + 3.0)

    torch.testing.assert_close(baseline, transformed, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("stem_type", ["multiscale", "spectral", "hybrid"])
def test_patch_stem_variants_shape_grad_and_token_isolation(stem_type):
    stem = PatchStem(patch_len=16, hidden_size=24, stem_type=stem_type)
    tokens = torch.randn(2, 6, 16, requires_grad=True)

    out = stem(tokens)
    assert out.shape == (2, 6, 24)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()

    # Token-wise isolation: mutating token 0 must not affect tokens 1..5.
    with torch.no_grad():
        altered = tokens.detach().clone()
        altered[:, 0] += 50.0
        torch.testing.assert_close(stem(altered)[:, 1:], stem(tokens.detach())[:, 1:])


def test_patch_stem_rejects_invalid_stem_type():
    with pytest.raises(ValueError, match="stem_type"):
        PatchStem(patch_len=8, hidden_size=16, stem_type="invalid")


def test_ruiz_pow2_scales_are_exact_powers_of_two_and_reduce_conditioning():
    torch.manual_seed(0)
    gains = torch.tensor([1e-3, 1e-2, 0.1, 1.0, 5.0, 20.0, 100.0, 500.0])
    x = torch.randn(2, 2, 8, 64) * gains.view(1, 1, 8, 1)
    cov = x @ x.transpose(-1, -2) / 64
    scales = ruiz_pow2_scales(cov, iters=6)
    log2_s = torch.log2(scales)
    torch.testing.assert_close(log2_s, torch.round(log2_s), atol=0.0, rtol=0.0)
    cov_eq = cov * scales.unsqueeze(-1) * scales.unsqueeze(-2)
    assert torch.linalg.cond(cov_eq).max().item() < torch.linalg.cond(cov).max().item() / 1e4


def test_spd_ruiz_rescues_heterogeneous_channel_impedance():
    torch.manual_seed(0)
    gains = torch.tensor([1e-3, 1e-2, 0.1, 1.0, 5.0, 20.0, 100.0, 500.0])
    x = (torch.randn(1, 2, 8, 64) * gains.view(1, 1, 8, 1)).requires_grad_(True)
    w_raw = SPDWhitening(eps=1e-5, residual=False, ruiz_iters=0)
    w_ruiz = SPDWhitening(eps=1e-5, residual=False, ruiz_iters=6)
    y_raw = w_raw(x.detach(), (2, 8))
    y_ruiz = w_ruiz(x, (2, 8))
    err_raw = (y_raw[0, 0] @ y_raw[0, 0].T / 64 - torch.eye(8)).abs().max().item()
    err_ruiz = (y_ruiz[0, 0] @ y_ruiz[0, 0].T / 64 - torch.eye(8)).abs().max().item()
    assert err_ruiz < 1e-2
    assert err_ruiz < err_raw / 5.0
    y_ruiz.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_spd_newton_schulz_matches_eigh_and_preserves_zero_channel_grads():
    torch.manual_seed(3)
    gains = torch.tensor([1e-2, 5e-2, 0.2, 1.0, 4.0, 15.0, 50.0, 200.0])
    x = (torch.randn(2, 2, 8, 64) * gains.view(1, 1, 8, 1)).requires_grad_(True)
    w_eigh = SPDWhitening(eps=1e-3, residual=False, ruiz_iters=4, method="eigh")
    w_ns = SPDWhitening(
        eps=1e-3, residual=False, ruiz_iters=4, method="newton_schulz", ns_iters=14
    )
    y_eigh = w_eigh(x.detach(), (2, 8))
    y_ns = w_ns(x, (2, 8))
    torch.testing.assert_close(y_ns, y_eigh, atol=1e-3, rtol=1e-3)
    y_ns.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Zeroed channels stay exactly zero with finite gradients.
    xm = x.detach().clone()
    xm[:, :, :2, :] = 0.0
    xm.requires_grad_(True)
    ym = w_ns(xm, (2, 8))
    assert torch.isfinite(ym).all()
    torch.testing.assert_close(ym[:, :, :2, :], torch.zeros_like(ym[:, :, :2, :]))
    ym.pow(2).mean().backward()
    assert torch.isfinite(xm.grad).all()


def test_spd_ruiz_and_newton_schulz_config_wiring_and_validation():
    cfg = EEGModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=16,
        layer_types=("t", "s"),
        use_spd=True,
        spd_eps=1e-3,
        spd_residual=False,
        spd_ruiz_iters=4,
        spd_method="newton_schulz",
        spd_ns_iters=12,
    )
    for cls in (EEGNeoBERT, LUNAEGNeoBERT):
        m = cls(cfg)
        assert m.stem.spd is not None
        assert m.stem.spd.ruiz_iters == 4
        assert m.stem.spd.method == "newton_schulz"
        assert m.stem.spd.ns_iters == 12
    with pytest.raises(ValueError, match="spd_ruiz_iters"):
        EEGModelConfig(spd_ruiz_iters=-1)
    with pytest.raises(ValueError, match="spd_method"):
        EEGModelConfig(spd_method="invalid")
    with pytest.raises(ValueError, match="spd_ns_iters"):
        EEGModelConfig(spd_ns_iters=0)


def test_cross_montage_resolve_arm_model_cfg():
    root = Path(__file__).resolve().parents[1]
    spec_cm = importlib.util.spec_from_file_location("cm_eval", root / "scripts" / "cross_montage_eval.py")
    cm = importlib.util.module_from_spec(spec_cm)
    spec_cm.loader.exec_module(cm)
    abl = cm._load_ablation_module()
    base = {"num_hidden_layers": 6, "stem_type": "linear", "layer_types": ["t", "s", "t", "f", "t", "s"]}
    resolved = cm.resolve_arm_model_cfg(abl, base, "A13_tc_sigreg_hybrid_hard_mask_f0@s42")
    assert resolved["stem_type"] == "hybrid"
    assert resolved["layer_types"] == ("t", "s", "t", "s", "t", "s")
    # Unknown custom labels remain unchanged (backward compatible).
    assert cm.resolve_arm_model_cfg(abl, base, "custom_ckpt") == base
