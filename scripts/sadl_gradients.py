"""Per-group JEPA/SADL gradient geometry on the online source path.

The caller passes the source-path parameters already filtered by the pilot's
``_is_source_path_param`` helper.  Both component gradients are obtained with a
single pair of ``torch.autograd.grad(retain_graph=True)`` calls and reduced in
fp32, so the helper neither writes ``.grad`` nor triggers RNG consumption.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from neobert.eeg.capacity import (
    capacity_rows,
    excitation_capacity,
    regularizer_zero_value,
    sadl_excitation_loss,
    sample_indices,
    transmission_capacity,
)
from neobert.eeg.heads import sigreg_loss

GROUPS: Tuple[str, ...] = (
    "shared",
    "stem",
    "early",
    "middle",
    "layer_0",
    "layer_1",
    "layer_2",
)
_GROUP_INDEX = {name: index for index, name in enumerate(GROUPS)}


def _groups_for_name(name: str) -> Tuple[str, ...]:
    groups = ["shared"]
    if name.startswith("trunk.stem."):
        groups.append("stem")
    for layer in range(3):
        if name.startswith(f"trunk.encoder.layers.{layer}."):
            groups.append(f"layer_{layer}")
            groups.append("middle" if layer == 2 else "early")
    return tuple(groups)


def _as_fp32(tensor: torch.Tensor) -> torch.Tensor:
    detached = tensor.detach()
    if detached.dtype == torch.float32:
        return detached
    return detached.to(dtype=torch.float32)


def _scalar_loss_tensor(loss: Any, label: str) -> Optional[torch.Tensor]:
    if loss is None:
        return None
    if not torch.is_tensor(loss):
        raise TypeError(f"{label} must be a scalar tensor or None")
    if loss.numel() != 1:
        raise ValueError(f"{label} must be a scalar tensor")
    return loss if loss.ndim == 0 else loss.reshape(())


def _weighted_grads(
    loss: Optional[torch.Tensor],
    weight: float,
    grad_params: Sequence[torch.nn.Parameter],
) -> Optional[Tuple[Optional[torch.Tensor], ...]]:
    if loss is None or not loss.requires_grad or not grad_params:
        return None
    return torch.autograd.grad(
        loss * float(weight),
        list(grad_params),
        retain_graph=True,
        allow_unused=True,
    )


def _expand_grads(
    grads: Optional[Sequence[Optional[torch.Tensor]]],
    grad_indices: Sequence[int],
    count: int,
) -> List[Optional[torch.Tensor]]:
    result: List[Optional[torch.Tensor]] = [None] * count
    if grads is None:
        return result
    for index, grad in zip(grad_indices, grads):
        result[index] = grad
    return result


def _finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def gradient_groups(
    jepa_loss: Optional[torch.Tensor],
    sadl_loss: Optional[torch.Tensor],
    jepa_weight: float,
    sadl_weight: float,
    named_params: Sequence[Tuple[str, torch.nn.Parameter]],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Measure weighted JEPA and SADL gradient norms per source-path group.

    Returns one entry for each name in :data:`GROUPS`, with ``jepa_grad_norm``,
    ``sadl_grad_norm``, ``ratio`` (``sadl_grad_norm / jepa_grad_norm``), and
    ``cosine`` (weighted gradient cosine) as Python floats or ``None``.
    ``shared`` covers every supplied parameter, including mask/register tokens;
    ``stem``, ``early`` (layers 0 and 1), ``middle`` (layer 2), and
    ``layer_0``/``layer_1``/``layer_2`` split the trunk parameters.
    """
    jepa_loss = _scalar_loss_tensor(jepa_loss, "jepa_loss")
    sadl_loss = _scalar_loss_tensor(sadl_loss, "sadl_loss")

    entries = list(named_params)
    params = [parameter for _, parameter in entries]
    grad_indices = [
        index
        for index, parameter in enumerate(params)
        if parameter.requires_grad
    ]
    grad_params = [params[index] for index in grad_indices]

    if params:
        compute_device = params[0].device
    elif jepa_loss is not None:
        compute_device = jepa_loss.device
    elif sadl_loss is not None:
        compute_device = sadl_loss.device
    else:
        compute_device = torch.device("cpu")

    with torch.autocast(device_type=compute_device.type, enabled=False):
        raw_jepa = _weighted_grads(jepa_loss, jepa_weight, grad_params)
        raw_sadl = _weighted_grads(sadl_loss, sadl_weight, grad_params)
        jepa_grads = _expand_grads(raw_jepa, grad_indices, len(params))
        sadl_grads = _expand_grads(raw_sadl, grad_indices, len(params))

        sums = torch.zeros(
            (len(GROUPS), 3), dtype=torch.float32, device=compute_device
        )
        contributions: List[List[List[torch.Tensor]]] = [
            [[], [], []] for _ in GROUPS
        ]
        for (name, _), jepa_grad, sadl_grad in zip(
            entries, jepa_grads, sadl_grads
        ):
            if jepa_grad is None and sadl_grad is None:
                continue
            jepa_fp32 = None if jepa_grad is None else _as_fp32(jepa_grad)
            sadl_fp32 = None if sadl_grad is None else _as_fp32(sadl_grad)
            jepa_sq = (
                None
                if jepa_fp32 is None
                else jepa_fp32.square().sum(dtype=torch.float32)
            )
            sadl_sq = (
                None
                if sadl_fp32 is None
                else sadl_fp32.square().sum(dtype=torch.float32)
            )
            dot = (
                None
                if jepa_fp32 is None or sadl_fp32 is None
                else (jepa_fp32 * sadl_fp32).sum(dtype=torch.float32)
            )
            for group in _groups_for_name(name):
                bucket = contributions[_GROUP_INDEX[group]]
                if jepa_sq is not None:
                    bucket[0].append(jepa_sq)
                if sadl_sq is not None:
                    bucket[1].append(sadl_sq)
                if dot is not None:
                    bucket[2].append(dot)

        for index, (jepa_items, sadl_items, dot_items) in enumerate(
            contributions
        ):
            if jepa_items:
                sums[index, 0] = torch.stack(jepa_items).sum(
                    dtype=torch.float32
                )
            if sadl_items:
                sums[index, 1] = torch.stack(sadl_items).sum(
                    dtype=torch.float32
                )
            if dot_items:
                sums[index, 2] = torch.stack(dot_items).sum(dtype=torch.float32)
        summed = sums.detach().cpu().tolist()

    result: Dict[str, Dict[str, Optional[float]]] = {}
    for group, (jepa_sq, sadl_sq, dot) in zip(GROUPS, summed):
        jepa_sq = _finite_float(jepa_sq)
        sadl_sq = _finite_float(sadl_sq)
        dot = _finite_float(dot)
        jepa_norm = (
            math.sqrt(max(jepa_sq, 0.0)) if jepa_sq is not None else None
        )
        sadl_norm = (
            math.sqrt(max(sadl_sq, 0.0)) if sadl_sq is not None else None
        )
        ratio = None
        if (
            jepa_norm is not None
            and sadl_norm is not None
            and jepa_norm > 0.0
        ):
            value = sadl_norm / jepa_norm
            ratio = value if math.isfinite(value) else None
        cosine = None
        if (
            jepa_norm is not None
            and sadl_norm is not None
            and dot is not None
            and jepa_norm > 0.0
            and sadl_norm > 0.0
        ):
            value = dot / (jepa_norm * sadl_norm)
            if math.isfinite(value):
                cosine = max(-1.0, min(1.0, value))
        result[group] = {
            "jepa_grad_norm": jepa_norm,
            "sadl_grad_norm": sadl_norm,
            "ratio": ratio,
            "cosine": cosine,
        }
    return result


def summarize_groups(
    measurements: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-group gradient measurements across optimizer steps.

    Each measurement carries a ``groups`` mapping from :func:`gradient_groups`,
    its ``sadl_weight`` and ``step``.  Observations with zero ``sadl_weight``
    are counted as weighted-zero; positive-weight observations without a
    positive SADL gradient are counted as inactive.  Active observations feed
    the ratio/cosine statistics.  Undefined statistics are ``None`` rather
    than zero.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    for group in GROUPS:
        count = 0
        weighted_zero_count = 0
        inactive_count = 0
        active_count = 0
        ratios: List[float] = []
        cosines: List[float] = []
        for measurement in measurements or ():
            count += 1
            entry = (measurement.get("groups") or {}).get(group)
            weight = _finite_float(measurement.get("sadl_weight"))
            if weight == 0.0:
                weighted_zero_count += 1
                continue
            sadl_norm = (
                _finite_float(entry.get("sadl_grad_norm"))
                if isinstance(entry, dict)
                else None
            )
            if weight is not None and weight > 0.0 and (
                sadl_norm is not None and sadl_norm > 0.0
            ):
                active_count += 1
                ratio = (
                    _finite_float(entry.get("ratio"))
                    if isinstance(entry, dict)
                    else None
                )
                if ratio is not None:
                    ratios.append(ratio)
                cosine = (
                    _finite_float(entry.get("cosine"))
                    if isinstance(entry, dict)
                    else None
                )
                if cosine is not None:
                    cosines.append(cosine)
            else:
                inactive_count += 1

        negative_fraction = None
        strong_negative_fraction = None
        if cosines:
            negative_fraction = sum(
                1 for value in cosines if value < 0.0
            ) / len(cosines)
            strong_negative_fraction = sum(
                1 for value in cosines if value < -0.3
            ) / len(cosines)
        summary[group] = {
            "count": count,
            "active_count": active_count,
            "inactive_count": inactive_count,
            "weighted_zero_count": weighted_zero_count,
            "valid_ratio_count": len(ratios),
            "valid_cosine_count": len(cosines),
            "active_median_ratio": (
                float(np.median(ratios)) if ratios else None
            ),
            "p95_ratio": (
                float(np.percentile(ratios, 95)) if ratios else None
            ),
            "median_cosine": (
                float(np.median(cosines)) if cosines else None
            ),
            "negative_fraction": negative_fraction,
            "strong_negative_fraction": strong_negative_fraction,
        }
    return summary


# ---------------------------------------------------------------------------
# G1 path diagnostics: exclusive parameter groups and connected-path hooks.
# ---------------------------------------------------------------------------

PATH_STAGES: Tuple[str, ...] = (
    "stem",
    "post_mask",
    "block_0",
    "block_1",
    "block_2",
    "block_3",
    "block_4",
    "block_5",
    "endpoint",
)
_STANDARD_PARAMETER_GROUPS: Tuple[str, ...] = (
    "linear",
    "conv",
    "fft",
    "norm",
    "mask",
    "other",
)
_SOURCE_STATE = 2
_ENDPOINT_STATE = 6
_PATH_SAMPLE_LIMIT = 1024
_CAPACITY_EPS = 1e-8


def parameter_group(name: str) -> str:
    """Exclusive objective-parameter classification for path diagnostics.

    ``trunk.stem.proj.*`` -> ``linear``; stem conv branches/projection ->
    ``conv``; stem spectral projection -> ``fft``; stem norms only ->
    ``norm``; the mask token -> ``mask``; encoder layer ``i`` -> ``layer_i``;
    every other objective parameter (predictors, registers, ...) -> ``other``.
    """
    if name in ("trunk.mask_token", "mask_token"):
        return "mask"
    parts = str(name).split(".")
    if (
        len(parts) >= 4
        and parts[0] == "trunk"
        and parts[1] == "encoder"
        and parts[2] == "layers"
        and parts[3].isdigit()
    ):
        return f"layer_{int(parts[3])}"
    if len(parts) >= 3 and parts[0] == "trunk" and parts[1] == "stem":
        if "conv_branches" in parts or "conv_proj" in parts:
            return "conv"
        if "spec_proj" in parts:
            return "fft"
        if "proj" in parts:
            return "linear"
        if "norm" in parts or "spec_norm" in parts:
            return "norm"
    return "other"


def _group_sort_key(group: str):
    order = ("linear", "conv", "fft", "norm", "mask")
    if group in order:
        return (0, order.index(group), "")
    if group.startswith("layer_"):
        tail = group[len("layer_"):]
        if tail.isdigit():
            return (1, int(tail), "")
    if group == "other":
        return (2, 0, "")
    return (3, 0, group)


def _as_bcth(
    tensor: torch.Tensor, batch: int, times: int, channels: int, hidden: int
) -> torch.Tensor:
    if tensor.dim() == 3:
        if tuple(tensor.shape) == (batch, times * channels, hidden):
            return tensor.reshape(batch, times, channels, hidden)
    if tensor.dim() == 4:
        if tuple(tensor.shape[:2]) == (batch, times) and tensor.shape[3] == hidden:
            if tensor.shape[2] == channels:
                return tensor
            if tensor.shape[2] > channels:
                return tensor[:, :, :channels, :]
    raise ValueError(
        f"cannot map tensor shape {tuple(tensor.shape)} to "
        f"({batch}, {times}, {channels}, {hidden})"
    )


def _distribution_stats(values: torch.Tensor) -> Optional[Dict[str, Optional[float]]]:
    if not torch.is_tensor(values):
        return None
    flat = values.detach().float().reshape(-1).cpu()
    flat = flat[torch.isfinite(flat)]
    count = int(flat.numel())
    if count == 0:
        return None
    std = flat.std(unbiased=False) if count > 1 else torch.zeros((), dtype=torch.float32)
    q = torch.quantile(
        flat,
        torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32),
    )
    return {
        "count": count,
        "mean": _finite_float(flat.mean()),
        "std": _finite_float(std),
        "min": _finite_float(flat.min()),
        "max": _finite_float(flat.max()),
        "abs_mean": _finite_float(flat.abs().mean()),
        "rms": _finite_float(flat.square().mean().sqrt()),
        "norm": _finite_float(torch.linalg.vector_norm(flat)),
        "p10": _finite_float(q[0]),
        "p50": _finite_float(q[1]),
        "p90": _finite_float(q[2]),
    }


def _layer_scale_stats(layer: torch.nn.Module) -> Dict[str, Any]:
    per: Dict[str, Any] = {}
    gammas: List[torch.Tensor] = []
    for name in ("attn_scale", "ffn_scale", "conv_scale"):
        module = getattr(layer, name, None)
        gamma = getattr(module, "gamma", None) if module is not None else None
        if torch.is_tensor(gamma):
            flat = gamma.detach().float().reshape(-1)
            per[name] = _distribution_stats(flat)
            gammas.append(flat)
        else:
            per[name] = None
    per["all"] = (
        _distribution_stats(torch.cat(gammas)) if gammas else None
    )
    return per


def _logdet_gram_fp32(centered: torch.Tensor, scale: float) -> float:
    if centered.numel() == 0:
        return float("nan")
    gram = (
        centered.T @ centered
        if centered.shape[1] <= centered.shape[0]
        else centered @ centered.T
    )
    shifted = gram * float(scale)
    shifted.diagonal().add_(1.0)
    value = 2.0 * torch.linalg.cholesky(shifted).diagonal().log().sum()
    return float(value.detach().cpu())


def _energy_decomposition(
    rows: torch.Tensor, gamma: float, eps: float = _CAPACITY_EPS
) -> Dict[str, Any]:
    rows = rows.detach().float()
    n, d = rows.shape if rows.dim() == 2 else (0, 0)
    empty = {
        "count_rows": int(n),
        "dim": int(d),
        "raw_energy": None,
        "mean_energy": None,
        "centered_energy": None,
        "mean_energy_fraction": None,
        "centered_energy_fraction": None,
        "raw_excitation": None,
        "centered_excitation": None,
        "spectral_uniformity": None,
        "raw_over_centered_excitation": None,
        "logdet_raw": None,
        "logdet_centered": None,
        "capacity_denominator": None,
        "raw_excitation_preclamp": None,
        "centered_excitation_preclamp": None,
        "raw_excitation_identity_error": None,
    }
    if n < 1 or d < 1:
        return empty
    mean = rows.mean(dim=0)
    centered = rows - mean
    raw_energy = rows.square().mean().clamp_min(eps)
    centered_energy = centered.square().mean().clamp_min(eps)
    mean_energy = mean.square().mean()
    raw_raw_energy = rows.square().mean()
    mean_frac = (
        mean_energy / raw_raw_energy
        if float(raw_raw_energy) > eps
        else None
    )
    centered_frac = (
        centered_energy / raw_energy if float(raw_energy) > 0 else None
    )
    raw_exc = excitation_capacity(rows, gamma=gamma, eps=eps)
    centered_exc = excitation_capacity(
        rows, gamma=gamma, eps=eps, energy_reference=centered
    )
    m = min(d, n - 1)
    logdet_raw = logdet_centered = denom = None
    pre_raw = pre_centered = None
    if m >= 1:
        denom = m * math.log1p(gamma * d / m)
        logdet_raw = _logdet_gram_fp32(
            centered, gamma / (n * float(raw_energy))
        )
        logdet_centered = _logdet_gram_fp32(
            centered, gamma / (n * float(centered_energy))
        )
        pre_raw = logdet_raw / denom if denom > 0 else None
        pre_centered = logdet_centered / denom if denom > 0 else None
    raw_val = _finite_float(raw_exc)
    centered_val = _finite_float(centered_exc)
    identity_error = None
    if pre_raw is not None and math.isfinite(pre_raw) and raw_val is not None:
        identity_error = abs(max(0.0, min(1.0, pre_raw)) - raw_val)
    ratio = None
    if raw_val is not None and centered_val is not None and centered_val > 0.0:
        ratio = _finite_float(raw_val / centered_val)
    return {
        "count_rows": int(n),
        "dim": int(d),
        "raw_energy": _finite_float(raw_raw_energy),
        "mean_energy": _finite_float(mean_energy),
        "centered_energy": _finite_float(centered_energy),
        "mean_energy_fraction": _finite_float(mean_frac),
        "centered_energy_fraction": _finite_float(centered_frac),
        "raw_excitation": raw_val,
        "centered_excitation": centered_val,
        "spectral_uniformity": centered_val,
        "raw_over_centered_excitation": ratio,
        "logdet_raw": _finite_float(logdet_raw),
        "logdet_centered": _finite_float(logdet_centered),
        "capacity_denominator": _finite_float(denom),
        "raw_excitation_preclamp": _finite_float(pre_raw),
        "centered_excitation_preclamp": _finite_float(pre_centered),
        "raw_excitation_identity_error": _finite_float(identity_error),
    }


def _capacity_entry(
    rows: torch.Tensor,
    reference: Optional[torch.Tensor],
    gamma: float,
    eps: float = _CAPACITY_EPS,
) -> Dict[str, Any]:
    rows = rows.detach().float()
    n = rows.shape[0] if rows.ndim == 2 else 0
    if n < 1:
        entry = _energy_decomposition(rows, gamma, eps)
        entry.update(
            {
                "excitation": None,
                "excitation_preclamp": None,
                "excitation_identity_error": None,
                "energy_reference": "self",
            }
        )
        return entry
    primary = excitation_capacity(
        rows, gamma=gamma, eps=eps, energy_reference=reference
    )
    entry = _energy_decomposition(rows, gamma, eps)
    d = rows.shape[1]
    m = min(d, n - 1)
    ref = rows if reference is None else reference.detach().float()
    pre = None
    if m >= 1 and ref.numel():
        ref_energy = ref.square().mean().clamp_min(eps)
        denom = m * math.log1p(gamma * d / m)
        if denom > 0:
            centered = rows - rows.mean(dim=0)
            logdet_ref = _logdet_gram_fp32(
                centered, gamma / (n * float(ref_energy))
            )
            pre = logdet_ref / denom
    primary_val = _finite_float(primary)
    identity_error = None
    if pre is not None and math.isfinite(pre) and primary_val is not None:
        identity_error = abs(max(0.0, min(1.0, pre)) - primary_val)
    entry.update(
        {
            "excitation": primary_val,
            "excitation_preclamp": _finite_float(pre),
            "excitation_identity_error": _finite_float(identity_error),
            "energy_reference": "self" if reference is None else "provided",
        }
    )
    return entry


def _sample_support(
    support: torch.Tensor, limit: int, seed: int
) -> torch.Tensor:
    if not bool(support.any()):
        return torch.empty(0, dtype=torch.long, device=support.device)
    return sample_indices(support, limit, seed)


def _pooled_group_centered_rows(
    rows: torch.Tensor, category: torch.Tensor
) -> torch.Tensor:
    rows = rows.float()
    category = category.to(device=rows.device, dtype=torch.bool).reshape(-1)
    if rows.shape[0] != category.numel():
        raise ValueError("category mask must align with rows")
    result = torch.zeros_like(rows)
    for selector in (~category, category):
        if bool(selector.any()):
            sub = rows[selector]
            result[selector] = sub - sub.mean(dim=0, keepdim=True)
    return result


def _support_bundle(
    x: torch.Tensor,
    z: torch.Tensor,
    valid3: torch.Tensor,
    masked3: torch.Tensor,
    space: str,
    seed: int,
    gamma: float,
    rho: float,
    entries: Sequence[Tuple[str, torch.nn.Parameter]],
    limit: int = _PATH_SAMPLE_LIMIT,
) -> Dict[str, Any]:
    batch, times, channels, hidden = x.shape
    x = x.float()
    z = z.detach().float()
    visible3 = valid3 & ~masked3
    masked_support = valid3 & masked3
    category_flat = (masked3 & valid3).reshape(-1)

    supports: Dict[str, Any] = {}
    all_indices = _sample_support(valid3, limit, seed)
    all_source_rows, all_source_ref = capacity_rows(
        x, valid3, all_indices, space
    )
    all_endpoint_rows, all_endpoint_ref = capacity_rows(
        z, valid3, all_indices, space
    )

    def add_support(
        name: str,
        source_rows: torch.Tensor,
        source_ref: Optional[torch.Tensor],
        endpoint_rows: torch.Tensor,
        endpoint_ref: Optional[torch.Tensor],
        count: int,
    ) -> None:
        source_entry = _capacity_entry(source_rows, source_ref, gamma)
        endpoint_entry = _capacity_entry(endpoint_rows, endpoint_ref, gamma)
        transmission = None
        if count >= 2 and source_rows.numel() and endpoint_rows.numel():
            transmission = _finite_float(
                transmission_capacity(
                    source_rows.detach().float(),
                    endpoint_rows.detach().float(),
                    gamma=gamma,
                    rho=rho,
                )
            )
        supports[name] = {
            "sample_count": int(count),
            "source": source_entry,
            "endpoint": endpoint_entry,
            "transmission": transmission,
        }
        # Isolate routing due to support, rather than gating: a closed hinge
        # has no gradient, even if the supply is highly sensitive to a branch.
        if count >= 2:
            value = excitation_capacity(source_rows, gamma=gamma, energy_reference=source_ref)
            grads = torch.autograd.grad(value, [p for _, p in entries],
                                        retain_graph=True, allow_unused=True)
            supports[name]["supply_gradient"] = {
                group: {k: stats[k] for k in ("grad_norm", "grad_rms", "squared_share")}
                for group, stats in _parameter_gradient_stats(entries, grads).items()
            }

    add_support(
        "all",
        all_source_rows,
        all_source_ref,
        all_endpoint_rows,
        all_endpoint_ref,
        int(all_indices.numel()),
    )

    for name, support in (
        ("visible_only", visible3),
        ("masked_only", masked_support),
    ):
        indices = _sample_support(support, limit, seed)
        if indices.numel() < 1:
            empty_rows = x.new_zeros((0, hidden))
            add_support(name, empty_rows, None, empty_rows, None, 0)
            continue
        source_rows, source_ref = capacity_rows(x, support, indices, space)
        endpoint_rows, endpoint_ref = capacity_rows(z, support, indices, space)
        add_support(
            name,
            source_rows,
            source_ref,
            endpoint_rows,
            endpoint_ref,
            int(indices.numel()),
        )

    # Pooled group-centered rows: center visible and masked rows separately at
    # the selected row level (after space centering), then evaluate the pooled
    # distribution against the original raw rows as energy reference.
    if all_indices.numel() >= 1:
        category = category_flat[all_indices]
        pooled_source = _pooled_group_centered_rows(
            all_source_rows, category
        )
        pooled_endpoint = _pooled_group_centered_rows(
            all_endpoint_rows, category
        )
        raw_reference_source = (
            all_source_ref
            if all_source_ref is not None
            else x.flatten(0, 2)[all_indices].float()
        )
        raw_reference_endpoint = (
            all_endpoint_ref
            if all_endpoint_ref is not None
            else z.flatten(0, 2)[all_indices].float()
        )
        add_support(
            "pooled_group_centered",
            pooled_source,
            raw_reference_source,
            pooled_endpoint,
            raw_reference_endpoint,
            int(all_indices.numel()),
        )
    else:
        empty_rows = x.new_zeros((0, hidden))
        add_support(
            "pooled_group_centered",
            empty_rows,
            None,
            empty_rows,
            None,
            0,
        )

    def _metric(entry: Dict[str, Any], *keys: str):
        value: Any = entry
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                return None
            value = value[key]
        return _finite_float(value)

    comparisons: Dict[str, Any] = {}
    for name in ("visible_only", "masked_only", "pooled_group_centered"):
        entry = supports[name]
        all_entry = supports["all"]
        row: Dict[str, Any] = {}
        for metric, keys in (
            ("source_excitation", ("source", "excitation")),
            ("source_centered_excitation", ("source", "centered_excitation")),
            ("source_raw_excitation", ("source", "raw_excitation")),
            ("endpoint_excitation", ("endpoint", "excitation")),
            ("endpoint_centered_excitation", ("endpoint", "centered_excitation")),
            ("transmission", ("transmission",)),
        ):
            value = _metric(entry, *keys)
            reference = _metric(all_entry, *keys)
            ratio = delta = None
            if value is not None and reference is not None:
                delta = value - reference
                if reference > 0.0:
                    ratio = value / reference
            row[f"{metric}_ratio"] = _finite_float(ratio)
            row[f"{metric}_delta"] = _finite_float(delta)
        all_count = supports["all"]["sample_count"]
        count_ratio = (
            entry["sample_count"] / all_count if all_count > 0 else None
        )
        row["sample_count_ratio"] = _finite_float(count_ratio)
        comparisons[name] = row

    return {
        "space": space,
        "sample_limit": int(limit),
        "seed": int(seed),
        "supports": supports,
        "comparisons_to_all": comparisons,
        "valid_tokens": int(valid3.sum().detach().cpu()),
        "masked_tokens": int(masked_support.sum().detach().cpu()),
        "visible_tokens": int(visible3.sum().detach().cpu()),
        "invalid_tokens": int((~valid3).sum().detach().cpu()),
    }


def _activation_grad_stats(
    grad: Optional[torch.Tensor],
    valid3: torch.Tensor,
    masked3: torch.Tensor,
    batch: int,
    times: int,
    channels: int,
    hidden: int,
) -> Dict[str, Optional[float]]:
    empty = {
        "frobenius": None,
        "rms": None,
        "valid_frobenius": None,
        "masked_frobenius": None,
        "visible_frobenius": None,
    }
    if grad is None:
        return empty
    grad = grad.detach().float()
    if not bool(torch.isfinite(grad).all()):
        return empty
    norm = math.sqrt(max(0.0, float(grad.square().sum().detach().cpu())))
    count = int(grad.numel())
    result = {
        "frobenius": _finite_float(norm),
        "rms": _finite_float(norm / math.sqrt(count)) if count > 0 else None,
        "valid_frobenius": None,
        "masked_frobenius": None,
        "visible_frobenius": None,
    }
    try:
        grad4 = _as_bcth(grad, batch, times, channels, hidden)
    except ValueError:
        return result
    visible3 = valid3 & ~masked3
    for key, mask in (
        ("valid_frobenius", valid3),
        ("masked_frobenius", valid3 & masked3),
        ("visible_frobenius", visible3),
    ):
        if bool(mask.any()):
            selected = grad4[mask].float()
            if bool(torch.isfinite(selected).all()):
                value = math.sqrt(
                    max(0.0, float(selected.square().sum().detach().cpu()))
                )
                result[key] = _finite_float(value)
    return result


def _parameter_gradient_stats(
    entries: Sequence[Tuple[str, torch.nn.Parameter]],
    grads: Optional[Sequence[Optional[torch.Tensor]]],
) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Tuple[str, torch.nn.Parameter, Optional[torch.Tensor]]]] = {}
    for group in _STANDARD_PARAMETER_GROUPS:
        grouped.setdefault(group, [])
    if grads is None:
        grads = [None] * len(entries)
    all_items: List[Tuple[str, torch.nn.Parameter, Optional[torch.Tensor]]] = []
    for (name, parameter), grad in zip(entries, grads):
        group = parameter_group(name)
        grouped.setdefault(group, []).append((name, parameter, grad))
        all_items.append((name, parameter, grad))

    def bucket(items):
        numel = int(sum(parameter.numel() for _, parameter, _ in items))
        tensor_count = len(items)
        grad_tensor_count = 0
        norms: List[float] = []
        sum_sq = 0.0
        finite = True
        for _, _, grad in items:
            if grad is None:
                continue
            grad_tensor_count += 1
            grad32 = _as_fp32(grad)
            if not bool(torch.isfinite(grad32).all()):
                finite = False
                continue
            sq = float(grad32.square().sum().detach().cpu())
            sum_sq += sq
            norms.append(math.sqrt(max(0.0, sq)))
        grad_norm = (
            math.sqrt(sum_sq) if finite and numel > 0 else None
        )
        grad_rms = (
            math.sqrt(sum_sq / numel)
            if finite and numel > 0
            else None
        )
        distribution = (
            _distribution_stats(torch.tensor(norms, dtype=torch.float32))
            if norms
            else None
        )
        return {
            "count": numel,
            "param_tensor_count": tensor_count,
            "grad_tensor_count": grad_tensor_count,
            "grad_norm": _finite_float(grad_norm),
            "grad_rms": _finite_float(grad_rms),
            "squared_share": None,
            "norm_ratio_to_all": None,
            "rms_ratio_to_all": None,
            "squared_share_vs_all": None,
            "tensor_norm_distribution": distribution,
            "tensor_norm_median_ratio_to_all": None,
            "tensor_norm_p90_ratio_to_all": None,
        }, sum_sq

    all_bucket, total_sq = bucket(all_items)
    result: Dict[str, Dict[str, Any]] = {}
    groups = sorted(grouped, key=_group_sort_key)
    for group in groups:
        stats, group_sq = bucket(grouped[group])
        share = (
            _finite_float(group_sq / total_sq)
            if total_sq > 0.0
            else None
        )
        stats["squared_share"] = share
        stats["squared_share_vs_all"] = share
        result[group] = stats
    all_bucket["squared_share"] = 1.0 if total_sq > 0.0 else None
    all_bucket["squared_share_vs_all"] = (
        1.0 if total_sq > 0.0 else None
    )
    all_norm = all_bucket["grad_norm"]
    all_rms = all_bucket["grad_rms"]
    all_dist = all_bucket["tensor_norm_distribution"]
    all_bucket["norm_ratio_to_all"] = (
        1.0 if all_norm not in (None, 0.0) else None
    )
    all_bucket["rms_ratio_to_all"] = (
        1.0 if all_rms not in (None, 0.0) else None
    )
    if all_dist is not None:
        all_bucket["tensor_norm_median_ratio_to_all"] = (
            1.0 if all_dist.get("p50") not in (None, 0.0) else None
        )
        all_bucket["tensor_norm_p90_ratio_to_all"] = (
            1.0 if all_dist.get("p90") not in (None, 0.0) else None
        )
    for group in result:
        stats = result[group]
        norm = stats["grad_norm"]
        rms = stats["grad_rms"]
        stats["norm_ratio_to_all"] = (
            _finite_float(norm / all_norm)
            if norm is not None and all_norm not in (None, 0.0)
            else None
        )
        stats["rms_ratio_to_all"] = (
            _finite_float(rms / all_rms)
            if rms is not None and all_rms not in (None, 0.0)
            else None
        )
        dist = stats["tensor_norm_distribution"]
        if dist is not None and all_dist is not None:
            all_med = all_dist.get("p50")
            all_p90 = all_dist.get("p90")
            stats["tensor_norm_median_ratio_to_all"] = (
                _finite_float(dist["p50"] / all_med)
                if dist.get("p50") is not None and all_med not in (None, 0.0)
                else None
            )
            stats["tensor_norm_p90_ratio_to_all"] = (
                _finite_float(dist["p90"] / all_p90)
                if dist.get("p90") is not None and all_p90 not in (None, 0.0)
                else None
            )
    result["all"] = all_bucket
    # Keep insertion order deterministic with standard groups first.
    ordered: Dict[str, Dict[str, Any]] = {}
    for key in sorted(result, key=lambda k: (1, 0, "") if k == "all" else _group_sort_key(k)):
        ordered[key] = result[key]
    return ordered


def path_diagnostics(
    objective: Any,
    batch: Any,
    *,
    space: str,
    beta: float,
    weight: float,
    seed: int = 42,
) -> Dict[str, Any]:
    """Read-only G1 path diagnostics for one microbatch.

    Hooks the actual connected stem output, post-mask block-0 input, blocks
    0..5 and final norm endpoint; measures weighted JEPA and counterfactual
    SADL-E activation/parameter gradients with ``torch.autograd.grad`` (never
    writing ``.grad``), valid-token residual ratios, actual LayerScale gamma
    statistics, parameter-group shares, and support-conditioned capacity/energy
    decompositions.  The SADL-E counterfactual always uses source state 2,
    endpoint state 6, sample limit 1024 and ``seed``, independent of whether
    the objective enables SADL or its schedule; caller supplies ``beta`` and
    ``weight``.  RNG state and model hooks are always restored.
    """
    if space not in ("global", "temporal", "temporal_relative"):
        raise ValueError(f"unknown SADL space: {space!r}")
    t_beta = float(beta)
    t_weight = float(weight)
    if not math.isfinite(t_beta) or not 0.0 <= t_beta <= 1.0:
        raise ValueError("beta must be finite and in [0, 1]")
    if not math.isfinite(t_weight) or t_weight < 0.0:
        raise ValueError("weight must be finite and >= 0")
    seed = int(seed)
    patches = batch.patches
    if patches.dim() != 4:
        raise ValueError("patches must be (batch, time_windows, channels, patch_len)")
    bsz, times, channels, patch_len = patches.shape
    hidden = int(getattr(objective, "hidden_size", 0))
    if hidden < 1:
        hidden = int(getattr(getattr(objective.trunk, "config", None), "hidden_size", 0))
    if hidden < 1:
        raise ValueError("objective hidden_size is unavailable")
    device = patches.device
    mask_raw = batch.mask
    if not torch.is_tensor(mask_raw) or mask_raw.dtype != torch.bool:
        raise TypeError("batch.mask must be a boolean tensor")
    mask3 = mask_raw.to(device=device)
    if mask3.shape == (bsz, times * channels):
        mask3 = mask3.reshape(bsz, times, channels)
    elif tuple(mask3.shape) != (bsz, times, channels):
        raise ValueError("batch.mask must be (B,T,C) or (B,T*C)")
    valid_raw = getattr(batch, "valid", None)
    if valid_raw is None:
        valid3 = torch.ones(
            bsz, times, channels, dtype=torch.bool, device=device
        )
    else:
        if not torch.is_tensor(valid_raw) or valid_raw.dtype != torch.bool:
            raise TypeError("batch.valid must be a boolean tensor")
        valid3 = valid_raw.to(device=device)
        if valid3.shape == (bsz, times * channels):
            valid3 = valid3.reshape(bsz, times, channels)
        elif tuple(valid3.shape) != (bsz, times, channels):
            raise ValueError("batch.valid must be (B,T,C) or (B,T*C)")
    masked3 = mask3 & valid3
    visible3 = valid3 & ~masked3

    trunk = objective.trunk
    encoder = getattr(trunk, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if layers is None or len(layers) != 6:
        raise ValueError("path_diagnostics requires the six-block Tiny F0 encoder")

    cpu_rng = torch.get_rng_state()
    cuda_rng = (
        torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None
    )
    had_sadl_cache = hasattr(objective, "_sadl_zero_cache")
    saved_sadl_cache = getattr(objective, "_sadl_zero_cache", None)
    captured: Dict[str, Any] = {}
    handles: List[Any] = []

    def _post(key: str):
        def hook(module, args, output):
            captured[key] = output
        return hook

    def _pre(key: str):
        def hook(module, args):
            captured[key] = args[0] if args else None
        return hook

    try:
        with torch.autocast(device_type=device.type, enabled=False):
            handles.append(trunk.stem.register_forward_hook(_post("stem")))
            handles.append(layers[0].register_forward_pre_hook(_pre("post_mask")))
            for index in range(6):
                handles.append(
                    layers[index].register_forward_hook(
                        _post(f"block_{index}")
                    )
                )
            if hasattr(trunk, "norm"):
                handles.append(
                    trunk.norm.register_forward_hook(_post("final_norm"))
                )
            out = objective(batch, compute_diagnostics=False)
            for handle in handles:
                handle.remove()
            handles.clear()

            if not isinstance(out, dict) or "jepa_loss" not in out:
                raise ValueError("objective output must include jepa_loss")
            if "block_5" not in captured or "post_mask" not in captured:
                raise RuntimeError("trunk hooks did not capture the source path")
            endpoint_tensor = captured["final_norm"]
            source_tensor = captured["block_2"]
            source4 = _as_bcth(
                source_tensor, bsz, times, channels, hidden
            )
            endpoint4 = _as_bcth(
                endpoint_tensor, bsz, times, channels, hidden
            )

            jepa_raw = _scalar_loss_tensor(out["jepa_loss"], "jepa_loss")
            weights_map = out.get("weights") or {}
            jepa_weight = float(
                weights_map.get(
                    "jepa", getattr(objective, "jepa_weight", 1.0)
                )
            )
            weighted_jepa = (
                jepa_raw * jepa_weight
                if jepa_raw is not None and jepa_raw.requires_grad
                else None
            )

            gamma = float(getattr(objective, "sadl_gamma", 1.0))
            rho = float(getattr(objective, "sadl_rho", 1e-3))
            alpha = float(getattr(objective, "sadl_demand_alpha", 0.5))
            sigreg_kwargs = dict(
                temporally_centered=bool(
                    getattr(objective, "sigreg_temporally_centered", True)
                ),
                num_slices=int(getattr(objective, "sigreg_num_slices", 64)),
                num_knots=int(getattr(objective, "sigreg_num_knots", 17)),
                t_max=float(getattr(objective, "sigreg_t_max", 3.0)),
            )
            regularizer_zero = regularizer_zero_value(
                num_knots=sigreg_kwargs["num_knots"],
                t_max=sigreg_kwargs["t_max"],
            )
            indices = _sample_support(valid3, _PATH_SAMPLE_LIMIT, seed)
            if indices.numel() < 2:
                raise ValueError(
                    "path_diagnostics requires at least two valid tokens"
                )
            source_rows, source_ref = capacity_rows(
                source4, valid3, indices, space
            )
            endpoint_rows, endpoint_ref = capacity_rows(
                endpoint4.detach(), valid3, indices, space
            )
            tc_generator = torch.Generator(device=device).manual_seed(seed)
            with torch.no_grad():
                tc_value = sigreg_loss(
                    endpoint4.detach().float(),
                    valid=valid3,
                    generator=tc_generator,
                    **sigreg_kwargs,
                )
            sadl_loss, demand, supply = sadl_excitation_loss(
                source_rows,
                endpoint_rows,
                source_reference=source_ref,
                endpoint_reference=endpoint_ref,
                regularizer_value=tc_value,
                regularizer_zero=regularizer_zero,
                mode="excitation_only",
                alpha=alpha,
                demand_discount=t_beta,
                gamma=gamma,
                rho=rho,
            )
            weighted_sadl = sadl_loss * t_weight

            stage_tensors: Dict[str, torch.Tensor] = {
                "stem": captured["stem"],
                "post_mask": captured["post_mask"],
                **{
                    f"block_{index}": captured[f"block_{index}"]
                    for index in range(6)
                },
                "endpoint": endpoint_tensor,
            }
            stage_gradients = {stage: {} for stage in PATH_STAGES}
            entries = [(n, p) for n, p in objective.named_parameters() if p.requires_grad]
            params = [p for _, p in entries]
            inputs = [stage_tensors[stage] for stage in PATH_STAGES] + params
            parameter_gradients = {
                "scope": "all_requires_grad_objective_parameters",
                "group_counts": dict(Counter(parameter_group(name) for name, _ in entries)),
            }
            for label, loss in (("jepa", weighted_jepa), ("sadl", weighted_sadl)):
                grads = (torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)
                         if loss is not None and loss.requires_grad else [None] * len(inputs))
                for stage, grad in zip(PATH_STAGES, grads):
                    stage_gradients[stage][label] = _activation_grad_stats(
                        grad, valid3, masked3, bsz, times, channels, hidden)
                parameter_gradients[label] = _parameter_gradient_stats(entries, grads[len(PATH_STAGES):])
                del grads

            residual_ratios: Dict[str, Any] = {}
            previous = captured["post_mask"]
            for index in range(6):
                output = captured[f"block_{index}"]
                in4 = _as_bcth(previous, bsz, times, channels, hidden)
                out4 = _as_bcth(output, bsz, times, channels, hidden)
                ratio = None
                in_norm = out_norm = diff_norm = None
                if bool(valid3.any()):
                    in_valid = in4[valid3].detach().float()
                    out_valid = out4[valid3].detach().float()
                    if bool(torch.isfinite(in_valid).all()) and bool(
                        torch.isfinite(out_valid).all()
                    ):
                        in_norm_t = torch.linalg.vector_norm(in_valid)
                        out_norm_t = torch.linalg.vector_norm(out_valid)
                        diff_norm_t = torch.linalg.vector_norm(
                            out_valid - in_valid
                        )
                        in_norm = _finite_float(in_norm_t)
                        out_norm = _finite_float(out_norm_t)
                        diff_norm = _finite_float(diff_norm_t)
                        if in_norm is not None and in_norm > 0.0:
                            ratio = _finite_float(
                                float(diff_norm_t.detach().cpu()) / in_norm
                            )
                residual_ratios[f"block_{index}"] = {
                    "ratio": ratio,
                    "input_norm": in_norm,
                    "output_norm": out_norm,
                    "residual_norm": diff_norm,
                    "valid_tokens": int(valid3.sum().detach().cpu()),
                }
                previous = output

            layer_scale = {
                f"block_{index}": _layer_scale_stats(layers[index])
                for index in range(6)
            }

            capacity = _support_bundle(
                source4,
                endpoint4,
                valid3,
                masked3,
                space,
                seed,
                gamma,
                rho,
                entries,
            )

            sadl_loss_val = _finite_float(sadl_loss.detach())
            sadl_weighted_val = _finite_float(
                weighted_sadl.detach()
            )
            demand_val = _finite_float(demand)
            supply_val = _finite_float(supply)
            calibrated = None
            if demand_val is not None:
                calibrated = _finite_float(demand_val * t_beta)
            tc_val = _finite_float(tc_value.detach())
            return {
                "meta": {
                    "space": space,
                    "beta": _finite_float(t_beta),
                    "weight": _finite_float(t_weight),
                    "seed": seed,
                    "sample_limit": _PATH_SAMPLE_LIMIT,
                    "sample_count": int(indices.numel()),
                    "source_state": _SOURCE_STATE,
                    "endpoint_state": _ENDPOINT_STATE,
                    "jepa_weight": _finite_float(jepa_weight),
                    "num_blocks": int(len(layers)),
                    "valid_tokens": int(valid3.sum().detach().cpu()),
                    "masked_tokens": int(masked3.sum().detach().cpu()),
                    "visible_tokens": int(visible3.sum().detach().cpu()),
                    "invalid_tokens": int((~valid3).sum().detach().cpu()),
                },
                "loss": {
                    "jepa": _finite_float(jepa_raw.detach())
                    if jepa_raw is not None
                    else None,
                    "jepa_weighted": _finite_float(
                        weighted_jepa.detach()
                    )
                    if weighted_jepa is not None
                    else None,
                    "sadl": sadl_loss_val,
                    "sadl_weighted": sadl_weighted_val,
                    "demand": demand_val,
                    "calibrated_demand": calibrated,
                    "supply": supply_val,
                    "sadl_active": bool(
                        sadl_loss_val is not None and sadl_loss_val > 0.0
                    ),
                    "tc_regularizer": tc_val,
                    "regularizer_zero": _finite_float(regularizer_zero),
                },
                "stage_gradients": stage_gradients,
                "residual_ratios": residual_ratios,
                "layer_scale": layer_scale,
                "parameter_gradients": parameter_gradients,
                "capacity": capacity,
            }
    finally:
        for handle in handles:
            handle.remove()
        handles.clear()
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        if had_sadl_cache:
            objective._sadl_zero_cache = saved_sadl_cache
