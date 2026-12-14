"""SADL capacity estimators: normalization, invariance, masking, fp32."""

import math

import pytest
import torch

from neobert.eeg.capacity import (
    capacity_report,
    excitation_capacity,
    regularizer_readout,
    supply_loss,
    transmission_capacity,
)


def _isotropic_rank_batch(n=8, d=32, m=7, scale=1.0, seed=0):
    """Rows whose centred covariance is isotropic on exactly ``m`` directions.

    ``m = min(d, n-1)`` here, so ``F_exc`` must reach its maximum of one.
    """
    generator = torch.Generator().manual_seed(seed)
    basis, _ = torch.linalg.qr(torch.randn(d, m, generator=generator))
    coeffs = torch.randn(n, m, generator=generator)
    # Mean-zero columns keep the *centred* covariance isotropic on m
    # directions; otherwise centring removes one direction and the finite-batch
    # bound is unreachable by construction.
    coeffs = coeffs - coeffs.mean(dim=0, keepdim=True)
    coeffs, _ = torch.linalg.qr(coeffs)
    return scale * math.sqrt(n) * coeffs @ basis.T


def test_excitation_reaches_one_at_finite_batch_rank():
    x = _isotropic_rank_batch(n=8, d=32, m=7)
    assert x.shape == (8, 32)
    assert float(excitation_capacity(x)) == pytest.approx(1.0, abs=1e-5)
    # A different batch shape follows the same m = min(d, N-1) normalization.
    y = _isotropic_rank_batch(n=12, d=8, m=8, seed=1)
    assert float(excitation_capacity(y)) == pytest.approx(1.0, abs=1e-5)


def test_shared_component_lowers_excitation_monotonically():
    generator = torch.Generator().manual_seed(2)
    variation = 0.1 * torch.randn(512, 64, generator=generator)

    def score(mean_scale):
        return float(
            excitation_capacity(variation + mean_scale * torch.ones(1, 64))
        )

    values = [score(scale) for scale in (0.0, 1.0, 5.0, 25.0)]
    assert values[0] > values[1] > values[2] > values[3]
    assert values[3] < 0.05


def test_excitation_is_scale_invariant():
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(128, 32, generator=generator)
    assert float(excitation_capacity(7.3 * x)) == pytest.approx(
        float(excitation_capacity(x)), abs=1e-5
    )


def test_transmission_separates_invertible_maps_from_independence():
    generator = torch.Generator().manual_seed(4)
    h = torch.randn(256, 16, generator=generator)
    invertible = h @ torch.randn(16, 16, generator=generator)
    independent = torch.randn(256, 16, generator=generator)
    assert float(transmission_capacity(h, invertible)) > 0.9
    assert float(transmission_capacity(h, independent)) < 0.1
    # Scale invariance: the ridge is relative to each side's own scale.
    assert float(transmission_capacity(h, 10.0 * invertible)) == pytest.approx(
        float(transmission_capacity(h, invertible)), abs=1e-4
    )


def test_transmission_returns_zero_below_two_samples():
    h = torch.randn(1, 4)
    assert float(transmission_capacity(h, h.clone())) == 0.0


def test_mask_keeps_invalid_tokens_out_of_every_statistic():
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(2, 5, 3, 16, generator=generator)
    mask = torch.rand(2, 5, 3, generator=generator) > 0.3
    clean = x.clone()
    dirty = x.clone()
    dirty[~mask] = 1e6  # padding / dropped-channel garbage

    report = capacity_report([dirty], mask)
    rows = x[mask]
    assert float(report["cap_exc_last"]) == pytest.approx(
        float(excitation_capacity(rows)), abs=1e-6
    )

    weight = mask.float().unsqueeze(-1)
    temporal = (clean - (clean * weight).sum(1, keepdim=True)
                / weight.sum(1, keepdim=True).clamp_min(1.0)) * weight
    spatial = (clean - (clean * weight).sum(2, keepdim=True)
               / weight.sum(2, keepdim=True).clamp_min(1.0)) * weight
    assert float(report["cap_exc_temporal"]) == pytest.approx(
        float(excitation_capacity(temporal[mask])), abs=1e-6
    )
    assert float(report["cap_exc_spatial"]) == pytest.approx(
        float(excitation_capacity(spatial[mask])), abs=1e-6
    )
    total = (clean * weight).pow(2).sum()
    assert float(report["cap_energy_temporal"]) == pytest.approx(
        float(temporal.pow(2).sum() / total), abs=1e-6
    )


def test_static_representation_has_no_temporal_energy():
    generator = torch.Generator().manual_seed(6)
    frame = torch.randn(2, 1, 3, 16, generator=generator)
    static = frame.expand(2, 6, 3, 16)
    mask = torch.ones(2, 6, 3, dtype=torch.bool)
    report = capacity_report([static], mask)
    # The energy fraction, not excitation, is the temporal-collapse signal:
    # F_exc is scale invariant, so float32 centring noise stays fully ranked.
    assert float(report["cap_energy_temporal"]) < 1e-5


def test_statistics_stay_fp32_under_bf16_input():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(64, 32, generator=generator)
    low = excitation_capacity(x.to(torch.bfloat16))
    assert low.dtype == torch.float32
    assert float(low) == pytest.approx(float(excitation_capacity(x)), abs=2e-2)


def test_supply_loss_is_zero_and_gradient_free_when_supply_meets_demand():
    supply = torch.tensor(0.8, requires_grad=True)
    loss = supply_loss(torch.tensor(0.5), supply)
    assert float(loss) == 0.0
    loss.backward()
    assert float(supply.grad) == 0.0

    short = torch.tensor(0.3, requires_grad=True)
    loss = supply_loss(torch.tensor(0.8), short)
    assert float(loss) == pytest.approx(math.log(0.8 / 0.3) ** 2, rel=1e-4)
    loss.backward()
    assert torch.isfinite(short.grad) and float(short.grad) < 0.0


def test_regularizer_readout_clips_and_guards_degenerate_zero_point():
    assert float(regularizer_readout(torch.tensor(0.0), torch.tensor(2.0))) == 1.0
    assert float(regularizer_readout(torch.tensor(4.0), torch.tensor(2.0))) == 0.0
    assert float(regularizer_readout(torch.tensor(1.0), torch.tensor(0.0))) == 0.0


def test_capacity_report_hits_source_pair_and_defaults_transmission():
    generator = torch.Generator().manual_seed(8)
    taps = [torch.randn(2, 4, 3, 16, generator=generator) for _ in range(3)]
    mask = torch.ones(2, 4, 3, dtype=torch.bool)
    report = capacity_report(taps, mask, source_index=0)
    assert 0.0 <= float(report["cap_transmission"]) <= 1.0
    assert float(report["cap_transmission"]) > 0.5  # same underlying samples
    missing = capacity_report(taps[:1], mask, source_index=0)
    assert float(missing["cap_transmission"]) == 0.0
    for value in report.values():
        assert value.dtype == torch.float32 and value.ndim == 0
