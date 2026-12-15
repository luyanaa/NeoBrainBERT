"""SADL supply/demand capacity measures for JEPA encoders.

Finite-batch estimators from Sun et al., *SADL: On the Demand-Supply Geometry
of Representation Collapse* (arXiv:2611.21596):

- :func:`excitation_capacity` - Eq. 3, ``F_exc``: how much sample-dependent
  variation the representation excites relative to its own uncentered energy,
  normalised by ``m = min(d, N-1)`` so a rank-limited batch can still reach 1.
- :func:`transmission_capacity` - Eqs. 4-5, ``F_tr``: regularized-CCA
  association between a source representation and the endpoint, normalised by
  ``m = min(d_H, d_Z, N-1)``.
- :func:`regularizer_readout` - Eq. 6, ``F_reg``: how far the selected Demand
  Regularizer is from satisfied, normalised by its value on zero input.
- :func:`supply_loss` - the one-sided ``[max(0, log((q+eps)/(k+eps)))]**2``.

All statistics run in fp32 regardless of the autocast dtype. The caller
chooses the valid token population (e.g. all, masked or visible) before
centring and sampling. Every capacity is differentiable, so the
same estimators serve the diagnostic-only stage and the later supply loss;
diagnostics wrap the calls in ``torch.no_grad``.

These are second-order linear-association measures.  They bound how much
sample variation exists and how much of it reaches the endpoint; they do not
measure semantic usefulness, and a high score can always be bought with
nuisance variance.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch

__all__ = [
    "CAPACITY_DIAGNOSTIC_KEYS",
    "excitation_capacity",
    "regularizer_zero_value",
    "sadl_excitation_loss",
    "sample_indices",
    "capacity_rows",
    "transmission_capacity",
    "regularizer_readout",
    "supply_loss",
    "capacity_report",
]

_EPS = 1e-8

# Demand readout convention (documented so SADL-E is reproducible):
#
#   D(0) = value of the *same* Demand Regularizer on a shape-matched zero
#          representation.  For TC-SIGReg (Epps-Pulley sketch against N(0,1))
#          a zero representation has empirical CF exactly 1 at every knot, so
#          D(0) is the quadrature sum of (1 - exp(-t^2/2))^2 and depends only
#          on num_knots/t_max/bandwidth - not on batch shape, mask, sample
#          count or the random slice directions.  :func:`regularizer_zero_value`
#          evaluates it in fp64, avoiding a per-step forward pass.
#
#   F_reg = clip(1 - D(Z)/D(0), 0, 1), and if D(0) <= eps the readout is 0:
#          a regularizer whose zero-input value is (numerically) zero carries
#          no scale to normalise against, so it contributes no demand.
#
#   q = F_reg ** alpha * F_exc(Z) ** (1 - alpha), alpha = 0.5 reproduces the
#          paper's sqrt(F_reg * F_exc(Z)); expose alpha only for ablation.

# Keys returned by :func:`capacity_report`; the trainer logs exactly these.
CAPACITY_DIAGNOSTIC_KEYS = (
    "cap_exc_last",
    "cap_exc_temporal",
    "cap_exc_temporal_relative",
    "cap_exc_spatial",
    "cap_energy_temporal",
    "cap_energy_spatial",
    "cap_transmission",
)


def sample_indices(mask: torch.Tensor, max_samples: int, seed: int) -> torch.Tensor:
    """One random valid token per equal-mass stratum in trial/time/channel order.

    Absolute flat offsets, local to this rank and microbatch. A local generator
    keeps the training RNG (masking, dropout, SIGReg slices) untouched.
    """
    valid = mask.flatten().nonzero().flatten()
    n = valid.numel()
    if not max_samples or n <= max_samples:
        return valid
    generator = torch.Generator(device=mask.device).manual_seed(seed)
    edges = torch.arange(max_samples + 1, device=mask.device) * n // max_samples
    jitter = torch.rand(max_samples, generator=generator, device=mask.device)
    return valid[edges[:-1] + (jitter * edges.diff()).long()]


def capacity_rows(x, mask, indices, space):
    """Center over the full valid series *before* sampling aligned rows."""
    if space == "global":
        return x.flatten(0, 2)[indices].float(), None
    if space not in ("temporal", "temporal_relative"):
        raise ValueError(f"unknown SADL space: {space}")
    residual = _masked_center(x.float(), mask, axis=1)
    raw = x.flatten(0, 2)[indices].float() if space == "temporal_relative" else None
    return residual.flatten(0, 2)[indices], raw


def _logdet_gram(x: torch.Tensor, scale) -> torch.Tensor:
    """logdet(I + scale X'X); Sylvester's identity keeps trial-level costs small."""
    gram = x.T @ x if x.shape[1] <= x.shape[0] else x @ x.T
    shifted = gram * scale
    shifted.diagonal().add_(1.0)
    return 2 * torch.linalg.cholesky(shifted).diagonal().log().sum()


def excitation_capacity(
    x: torch.Tensor,
    *,
    gamma: float = 1.0,
    eps: float = _EPS,
    energy_reference: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``F_exc(x)`` for ``(N, D)`` rows, in ``[0, 1]``.

    Centred covariance is normalised by the *uncentered* mean energy per
    coordinate, so a large shared component lowers the score even when the
    centred spectrum looks healthy.  ``m = min(D, N-1)`` matches the paper's
    finite-batch normalization; with more features than samples the score can
    still reach one. For temporal-relative capacity use temporal residuals
    as x but the aligned original rows as ``energy_reference``.
    """
    if x.ndim != 2:
        raise ValueError("excitation_capacity expects (N, D) rows")
    if energy_reference is not None and energy_reference.shape != x.shape:
        raise ValueError("energy_reference must match the sampled rows")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        n, d = x.shape
        m = min(d, n - 1)
        if m < 1:
            return x.sum() * 0
        reference = x if energy_reference is None else energy_reference.float()
        energy = reference.square().mean().clamp_min(eps)
        numerator = _logdet_gram(x - x.mean(0), gamma / (n * energy))
        return (numerator / (m * math.log1p(gamma * d / m))).clamp(0.0, 1.0)


def _whitener(centered: torch.Tensor, rho: float, eps: float) -> torch.Tensor:
    cov = centered.T @ centered / centered.shape[0]
    ridge = rho * cov.diagonal().mean().clamp_min(eps)
    return torch.linalg.cholesky(cov + torch.eye(len(cov), device=cov.device, dtype=cov.dtype) * ridge)


def transmission_capacity(
    h: torch.Tensor,
    z: torch.Tensor,
    *,
    gamma: float = 1.0,
    rho: float = 1e-3,
    eps: float = _EPS,
) -> torch.Tensor:
    """``F_tr(h, z)`` for aligned ``(N, d)`` rows, in ``[0, 1]``.

    Regularized CCA: both covariances get a ridge relative to their own mean
    per-coordinate variance, so the score is invariant to a global rescaling
    of either side while the ridge floor is inactive.  ``m = min(d_h, d_z,
    N-1)`` normalises over every interface mode, not just the leading one.
    """
    if h.ndim != 2 or z.ndim != 2 or h.shape[0] != z.shape[0]:
        raise ValueError("transmission_capacity expects aligned (N, d) rows")
    with torch.autocast(device_type=h.device.type, enabled=False):
        h, z = h.float(), z.float()
        n = h.shape[0]
        m = min(h.shape[1], z.shape[1], n - 1)
        if m < 1:
            return h.sum() * 0
        hc, zc = h - h.mean(0), z - z.mean(0)
        lh, lz = _whitener(hc, rho, eps), _whitener(zc, rho, eps)
        # K = Lh^-1 cross Lz^-T. Orthogonal changes of whitening basis
        # preserve the singular values; no eigenvector/SVD backward.
        left = torch.linalg.solve_triangular(lh, hc.T @ zc / n, upper=False)
        kt = torch.linalg.solve_triangular(lz, left.T, upper=False)
        return (_logdet_gram(kt, gamma) / (m * math.log1p(gamma))).clamp(0.0, 1.0)


def regularizer_readout(
    value: torch.Tensor,
    zero_value: torch.Tensor,
    *,
    eps: float = _EPS,
) -> torch.Tensor:
    """``F_reg = clip(1 - D(Z)/D(0), 0, 1)``; zero when ``D(0)`` is degenerate."""
    zero = zero_value.to(dtype=torch.float32, device=value.device)
    if not bool(torch.isfinite(zero)) or float(zero) <= eps:
        return torch.zeros((), dtype=torch.float32, device=value.device)
    return (1.0 - value.float() / zero).clamp(0.0, 1.0)


def supply_loss(
    demand: torch.Tensor,
    supply: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """One-sided ``[max(0, log((q + eps) / (k + eps)))]**2``.

    Zero (and zero gradient) whenever the measured supply ``k`` already meets
    the demand ``q``.  Detach ``q`` at the call site: the demand is read from
    the endpoint and must not be pushed down by this term.
    """
    ratio = (demand.float() + eps) / (supply.float() + eps)
    return torch.clamp(torch.log(ratio), min=0.0).pow(2)


def regularizer_zero_value(
    *,
    num_knots: int = 17,
    t_max: float = 3.0,
    bandwidth: float = 1.0,
) -> float:
    """``D(0)`` for TC-SIGReg: the Epps-Pulley quadrature at a zero input.

    A zero representation has empirical characteristic function exactly one,
    so the statistic is ``sum_k w_k (1 - exp(-t_k^2/2))^2`` with the same
    trapezoid/Gaussian weights :func:`~neobert.eeg.heads.sigreg_loss` uses.
    Accumulated in fp64; independent of batch shape, mask, sample count and
    slice directions.
    """
    if num_knots < 2:
        raise ValueError("num_knots must be >= 2")
    if t_max <= 0.0 or bandwidth <= 0.0:
        raise ValueError("t_max and bandwidth must be positive")
    knots = torch.linspace(0.0, float(t_max), int(num_knots), dtype=torch.float64)
    target = torch.exp(-0.5 * knots.pow(2))
    weights = torch.exp(-0.5 * (knots / float(bandwidth)).pow(2))
    trap = torch.ones_like(knots)
    trap[0] = 0.5
    trap[-1] = 0.5
    quad = weights * trap * (float(t_max) / float(num_knots - 1))
    return float(((1.0 - target).pow(2) * quad).sum())


def sadl_excitation_loss(
    source: torch.Tensor,
    endpoint: torch.Tensor,
    *,
    regularizer_value: torch.Tensor,
    regularizer_zero: float,
    mode: str = "excitation_only",
    alpha: float = 0.5,
    demand_discount: float = 1.0,
    gamma: float = 1.0,
    rho: float = 1e-3,
    eps: float = _EPS,
    source_reference: Optional[torch.Tensor] = None,
    endpoint_reference: Optional[torch.Tensor] = None,
):
    """One-sided SADL supply loss on aligned ``(N, D)`` row sets.

    The raw demand ``q`` is read from the *detached* endpoint and the current
    Demand Regularizer value; the supply ``k`` keeps the graph through
    ``source``, so the correction reaches the encoder tap and never the
    endpoint side.  The loss compares the calibrated demand ``beta * q`` with
    ``k``; ``beta=0`` therefore gives a zero loss and ``beta=1`` is the
    uncalibrated one-sided loss.  Returns ``(loss, q, k)`` with ``q`` raw and
    detached and ``k`` detached.

    ``mode="excitation_only"`` uses ``F_exc(source)``; ``"excitation_transmission"``
    takes the weaker of excitation and regularized-CCA transmission to the
    detached endpoint. ``fixed_excitation`` uses 1 - F_exc as an unconditional
    control, still reporting q for comparison.
    """
    if mode not in ("excitation_only", "excitation_transmission", "fixed_excitation"):
        raise ValueError(f"unknown SADL mode: {mode}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("demand alpha must be in [0, 1]")
    if not 0.0 <= demand_discount <= 1.0:
        raise ValueError("demand_discount must be in [0, 1]")
    z = endpoint.detach()
    q_reg = regularizer_readout(regularizer_value.detach(), torch.as_tensor(
        regularizer_zero, dtype=torch.float32, device=z.device
    ), eps=eps)
    q_exc = excitation_capacity(
        z, gamma=gamma, eps=eps,
        energy_reference=None if endpoint_reference is None else endpoint_reference.detach(),
    )
    demand = q_reg.pow(alpha) * q_exc.pow(1.0 - alpha)
    supply = excitation_capacity(source, gamma=gamma, eps=eps, energy_reference=source_reference)
    if mode == "fixed_excitation":
        return 1 - supply, demand.detach(), supply.detach()
    if mode == "excitation_transmission":
        supply = torch.minimum(
            supply, transmission_capacity(source, z, gamma=gamma, rho=rho, eps=eps)
        )
    calibrated = demand * float(demand_discount)
    return supply_loss(calibrated, supply), demand.detach(), supply.detach()


def _masked_center(
    x: torch.Tensor, mask: torch.Tensor, axis: int
) -> torch.Tensor:
    """Center ``x`` along ``axis`` over valid entries only; zero elsewhere."""
    support = mask.unsqueeze(-1)
    clean = x.masked_fill(~support, 0)
    denom = support.sum(dim=axis, keepdim=True).clamp_min(1)
    mean = clean.sum(dim=axis, keepdim=True) / denom
    return (clean - mean).masked_fill(~support, 0)


def capacity_report(
    taps: Sequence[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
    *,
    source_index: Optional[int] = None,
    gamma: float = 1.0,
    rho: float = 1e-3,
    max_samples: int = 1024,
    seed: int = 42,
    eps: float = _EPS,
) -> Dict[str, torch.Tensor]:
    """Detached capacity diagnostics over ``(B, T, C, D)`` encoder taps.

    Returns float32 scalars on the tap device:

    - ``cap_exc_last``: global excitation of the endpoint tap.
    - ``cap_exc_temporal`` / ``cap_energy_temporal``: excitation and energy
      fraction of the time-centred residual (how much of the representation
      is genuine temporal variation).
    - ``cap_exc_temporal_relative``: temporal covariance / raw energy.
    - ``cap_exc_spatial`` / ``cap_energy_spatial``: the same after centring
      over channels.
    - ``cap_transmission``: ``F_tr`` from ``taps[source_index]`` to the
      endpoint, 0 when the pair is unavailable.

    Temporal and spatial residuals report the *relative* energy fraction as
    well: a spectrum can look healthy while its absolute energy is negligible.
    """
    if not taps:
        raise ValueError("capacity_report needs at least one tap")
    endpoint = taps[-1]
    if endpoint.ndim != 4:
        raise ValueError("taps must be (B, T, C, D)")
    device = endpoint.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    if mask is None:
        mask = torch.ones(endpoint.shape[:-1], dtype=torch.bool, device=device)
    mask = mask.to(device=device, dtype=torch.bool).reshape(endpoint.shape[:-1])

    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        indices = sample_indices(mask, max_samples, seed)
        x = endpoint.float()
        rows = x.flatten(0, 2)[indices]
        out = {"cap_exc_last": excitation_capacity(rows, gamma=gamma, eps=eps)}
        total = x.masked_fill(~mask.unsqueeze(-1), 0).square().sum().clamp_min(eps)
        for name, axis in (("temporal", 1), ("spatial", 2)):
            residual = _masked_center(x, mask, axis=axis)
            sampled = residual.flatten(0, 2)[indices]
            out[f"cap_energy_{name}"] = (residual.square().sum() / total).clamp(0, 1)
            out[f"cap_exc_{name}"] = excitation_capacity(sampled, gamma=gamma, eps=eps)
            if axis == 1:
                out["cap_exc_temporal_relative"] = excitation_capacity(
                    sampled, gamma=gamma, eps=eps, energy_reference=rows,
                )
        source = None if source_index is None else int(source_index)
        if source is not None and 0 <= source < len(taps) - 1:
            h_rows = taps[source].flatten(0, 2)[indices]
            out["cap_transmission"] = transmission_capacity(
                h_rows, rows, gamma=gamma, rho=rho, eps=eps
            )
        else:
            out["cap_transmission"] = zero

    return {name: value.detach().float() for name, value in out.items()}
