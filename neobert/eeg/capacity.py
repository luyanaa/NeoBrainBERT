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

All statistics run in fp32 regardless of the autocast dtype and take an
optional boolean token mask, so padding, dropped channels and fully masked
tokens never enter a covariance.  Every function is differentiable, so the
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
    "cap_exc_spatial",
    "cap_energy_temporal",
    "cap_energy_spatial",
    "cap_transmission",
)


def _flatten(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """``(..., D)`` float32 rows, optionally restricted to ``mask``."""
    if x.ndim < 1:
        raise ValueError("capacity statistics need at least one dimension")
    rows = x.float()
    if mask is not None:
        if mask.shape != x.shape[:-1]:
            mask = mask.reshape(x.shape[:-1])
        rows = rows[mask.to(device=x.device, dtype=torch.bool)]
    else:
        rows = rows.reshape(-1, x.shape[-1])
    return rows


def _subsample(rows: torch.Tensor, limit: int) -> torch.Tensor:
    if limit and rows.shape[0] > limit:
        stride = max(1, rows.shape[0] // limit)
        rows = rows[::stride][:limit]
    return rows


def excitation_capacity(
    x: torch.Tensor,
    *,
    gamma: float = 1.0,
    eps: float = _EPS,
) -> torch.Tensor:
    """``F_exc(x)`` for ``(N, D)`` rows, in ``[0, 1]``.

    Centred covariance is normalised by the *uncentered* mean energy per
    coordinate, so a large shared component lowers the score even when the
    centred spectrum looks healthy.  ``m = min(D, N-1)`` matches the paper's
    finite-batch normalization; with more features than samples the score can
    still reach one.
    """
    if x.ndim != 2:
        raise ValueError("excitation_capacity expects (N, D) rows")
    x = x.float()
    n, d = x.shape
    if n < 2 or d < 1:
        return x.new_zeros(())
    m = min(d, n - 1)
    centred = x - x.mean(dim=0, keepdim=True)
    cov = centred.transpose(0, 1) @ centred / n
    energy = torch.clamp(x.pow(2).sum() / (n * d), min=eps)
    # logdet(I + gamma*Sigma/e) via Cholesky: the shifted matrix is SPD even
    # when Sigma is rank deficient, and unlike eigvalsh its backward pass has
    # no 1/(lambda_i - lambda_j) terms that blow up on the repeated zero
    # eigenvalues of a finite-batch covariance.
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    factor = torch.linalg.cholesky(eye + gamma * cov / energy)
    numerator = 2.0 * torch.log(torch.diagonal(factor)).sum()
    denominator = m * torch.log1p(torch.tensor(gamma * d / m, dtype=x.dtype, device=x.device))
    return (numerator / denominator).clamp(0.0, 1.0)


def _inv_sqrt(a: torch.Tensor, eps: float) -> torch.Tensor:
    a = 0.5 * (a + a.transpose(0, 1))
    values, vectors = torch.linalg.eigh(a)
    values = values.clamp_min(eps)
    return (vectors * values.rsqrt().unsqueeze(0)) @ vectors.transpose(0, 1)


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
    h, z = h.float(), z.float()
    n = h.shape[0]
    dh, dz = h.shape[1], z.shape[1]
    m = min(dh, dz, n - 1)
    if m < 1:
        return h.new_zeros(())
    hc = h - h.mean(dim=0, keepdim=True)
    zc = z - z.mean(dim=0, keepdim=True)
    cov_h = hc.transpose(0, 1) @ hc / n
    cov_z = zc.transpose(0, 1) @ zc / n
    cross = hc.transpose(0, 1) @ zc / n
    tau_h = torch.clamp(cov_h.diagonal().mean(), min=eps)
    tau_z = torch.clamp(cov_z.diagonal().mean(), min=eps)
    eye_h = torch.eye(dh, dtype=h.dtype, device=h.device)
    eye_z = torch.eye(dz, dtype=z.dtype, device=z.device)
    wh = _inv_sqrt(cov_h + rho * tau_h * eye_h, eps)
    wz = _inv_sqrt(cov_z + rho * tau_z * eye_z, eps)
    k = wh @ cross @ wz
    s = torch.linalg.svdvals(k)[:m]
    numerator = torch.log1p(gamma * s.pow(2)).sum()
    denominator = m * math.log1p(gamma)
    return (numerator / denominator).clamp(0.0, 1.0)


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
    gamma: float = 1.0,
    rho: float = 1e-3,
    eps: float = _EPS,
):
    """One-sided SADL supply loss on aligned ``(N, D)`` row sets.

    The demand ``q`` is read from the *detached* endpoint and the current
    Demand Regularizer value; the supply ``k`` keeps the graph through
    ``source``, so the correction reaches the encoder tap and never the
    endpoint side.  Returns ``(loss, q, k)`` with ``q`` and ``k`` detached.

    ``mode="excitation_only"`` uses ``F_exc(source)``; ``"excitation_transmission"``
    takes the weaker of excitation and regularized-CCA transmission to the
    detached endpoint.
    """
    if mode not in ("excitation_only", "excitation_transmission"):
        raise ValueError(
            "sadl mode must be 'excitation_only' or 'excitation_transmission'"
        )
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("demand alpha must be in [0, 1]")
    z = endpoint.detach()
    q_reg = regularizer_readout(regularizer_value.detach(), torch.as_tensor(
        regularizer_zero, dtype=torch.float32, device=z.device
    ), eps=eps)
    q_exc = excitation_capacity(z, gamma=gamma, eps=eps)
    demand = q_reg.pow(alpha) * q_exc.pow(1.0 - alpha)
    supply = excitation_capacity(source, gamma=gamma, eps=eps)
    if mode == "excitation_transmission":
        supply = torch.minimum(
            supply, transmission_capacity(source, z, gamma=gamma, rho=rho, eps=eps)
        )
    return supply_loss(demand, supply), demand.detach(), supply.detach()


def _masked_center(
    x: torch.Tensor, mask: torch.Tensor, axis: int
) -> torch.Tensor:
    """Center ``x`` along ``axis`` over valid entries only; zero elsewhere."""
    weight = mask.to(dtype=x.dtype, device=x.device).unsqueeze(-1)
    denom = weight.sum(dim=axis, keepdim=True).clamp_min(1.0)
    mean = (x * weight).sum(dim=axis, keepdim=True) / denom
    return (x - mean) * weight


def _energy_fraction(
    x: torch.Tensor, residual: torch.Tensor, mask: torch.Tensor, eps: float
) -> torch.Tensor:
    weight = mask.to(dtype=x.dtype, device=x.device).unsqueeze(-1)
    total = (x * weight).pow(2).sum()
    return (residual.pow(2).sum() / torch.clamp(total, min=eps)).clamp(0.0, 1.0)


def capacity_report(
    taps: Sequence[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
    *,
    source_index: Optional[int] = None,
    gamma: float = 1.0,
    rho: float = 1e-3,
    max_samples: int = 1024,
    eps: float = _EPS,
) -> Dict[str, torch.Tensor]:
    """Detached capacity diagnostics over ``(B, T, C, D)`` encoder taps.

    Returns float32 scalars on the tap device:

    - ``cap_exc_last``: global excitation of the endpoint tap.
    - ``cap_exc_temporal`` / ``cap_energy_temporal``: excitation and energy
      fraction of the time-centred residual (how much of the representation
      is genuine temporal variation).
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

    with torch.no_grad():
        rows = _subsample(_flatten(endpoint, mask), max_samples)
        out = {"cap_exc_last": excitation_capacity(rows, gamma=gamma, eps=eps)}

        temporal = _masked_center(endpoint.float(), mask, axis=1)
        spatial = _masked_center(endpoint.float(), mask, axis=2)
        out["cap_energy_temporal"] = _energy_fraction(
            endpoint.float(), temporal, mask, eps
        )
        out["cap_energy_spatial"] = _energy_fraction(
            endpoint.float(), spatial, mask, eps
        )
        out["cap_exc_temporal"] = excitation_capacity(
            _subsample(_flatten(temporal, mask), max_samples), gamma=gamma, eps=eps
        )
        out["cap_exc_spatial"] = excitation_capacity(
            _subsample(_flatten(spatial, mask), max_samples), gamma=gamma, eps=eps
        )

        source = None if source_index is None else int(source_index)
        if source is not None and 0 <= source < len(taps) - 1:
            h_rows = _subsample(_flatten(taps[source], mask), max_samples)
            z_rows = _subsample(_flatten(endpoint, mask), max_samples)
            out["cap_transmission"] = transmission_capacity(
                h_rows, z_rows, gamma=gamma, rho=rho, eps=eps
            )
        else:
            out["cap_transmission"] = zero

    return {name: value.detach().float() for name, value in out.items()}
