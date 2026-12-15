"""Per-group JEPA/SADL gradient geometry on the online source path.

The caller passes the source-path parameters already filtered by the pilot's
``_is_source_path_param`` helper.  Both component gradients are obtained with a
single pair of ``torch.autograd.grad(retain_graph=True)`` calls and reduced in
fp32, so the helper neither writes ``.grad`` nor triggers RNG consumption.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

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
