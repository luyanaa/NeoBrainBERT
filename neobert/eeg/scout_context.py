"""Structural context and boundary-norm telemetry for the v0.3 architecture scout.

``keys = valid & ~mask`` are the only transmitters.  Per layer each token counts
visible keys in its own one-hop relation (``c``/``x``: same channel, time radius
``kernel_size // 2``; ``t``: same channel, all times; ``s``: same time, all
channels); support is the boolean reach of any visible key through any layer,
starting from keys, so masked/padded tokens never relay.  Neighbour metrics are
direct one-hop key counts of that block, never summed over repeated blocks.
"""

from __future__ import annotations

import numbers
from typing import Any, List, Optional

import torch
import torch.nn.functional as F

_MODES = ("orig", "guard", "long")
_METRICS = ("zero_visible_neighbor_fraction", "visible_neighbors_mean",
            "visible_neighbors_p05", "visible_neighbors_by_mask_mode",
            "target_context_reachability")
_TEMPORAL = ("c", "x", "t")


def _bool(value: Any, name: str) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    if tensor.dtype is not torch.bool:
        raise TypeError(f"{name} must be bool, got {tensor.dtype}")
    return tensor


def _mean(values: torch.Tensor) -> Optional[float]:
    return float(values.mean()) if values.numel() else None


def _count_stats(counts: torch.Tensor) -> dict:
    counts = counts.double()
    return {"zero_visible_neighbor_fraction": float((counts == 0).double().mean()),
            "visible_neighbors_mean": float(counts.mean()),
            "visible_neighbors_p05": float(torch.quantile(counts, 0.05))}


def _by_mode(counts: torch.Tensor, modes: torch.Tensor) -> dict:
    return {name: _count_stats(counts[modes == index])
            for index, name in enumerate(_MODES) if bool((modes == index).any())}


def _empty_metrics() -> dict:
    return {**{key: None for key in _METRICS}, "visible_neighbors_by_mask_mode": {}}


def _neighbor_metrics(counts: torch.Tensor, modes: Optional[torch.Tensor]) -> dict:
    if counts.numel() == 0:
        empty = _empty_metrics()
        empty.pop("target_context_reachability")
        return empty
    stats = _count_stats(counts)
    by_mode = {"orig": stats} if modes is None else _by_mode(counts, modes)
    return {**stats, "visible_neighbors_by_mask_mode": by_mode}


def _reach_fraction(reach: torch.Tensor) -> Optional[float]:
    return float(reach.double().mean()) if reach.numel() else None


def _row(kind: str, state_index: int, n_targets: int, metrics: dict, **extra) -> dict:
    return {"kind": kind, "state_index": int(state_index), "n_targets": int(n_targets), **extra, **metrics}


def _layers(value: Any) -> List[str]:
    types = [str(item).strip().lower() for item in value]
    if not types or any(item not in ("c", "x", "s", "t") for item in types):
        raise ValueError("layer_types must be a non-empty sequence of c/x/s/t")
    return types


def _taps(value: Any) -> List[int]:
    taps = list(value or ())
    if any(isinstance(tap, bool) or not isinstance(tap, numbers.Integral) for tap in taps):
        raise TypeError("depths entries must be integers")
    if any(int(tap) < 0 for tap in taps):
        raise ValueError("depths entries must be >= 0")
    return [int(tap) for tap in taps]


def _modes(value: Any, batch: int) -> Optional[torch.Tensor]:
    if value is None:
        return None
    modes = value if torch.is_tensor(value) else torch.as_tensor(value)
    if modes.dtype is torch.bool or torch.is_floating_point(modes):
        raise TypeError("mask_modes must be an integer tensor")
    if modes.ndim != 1 or modes.shape[0] != batch:
        raise ValueError("mask_modes must be (batch,)")
    if bool(((modes < 0) | (modes > 2)).any()):
        raise ValueError("mask_modes values must be 0/1/2")
    return modes.to(torch.long)


def _target_counts(keys, targets, types, radius):
    """At most three fixed adjacency relations; only retain supervised rows."""
    counts = {}
    if "s" in types:
        counts["s"] = keys.sum(2, keepdim=True).expand_as(keys)[targets]
    if "t" in types:
        counts["t"] = keys.sum(1, keepdim=True).expand_as(keys)[targets]
    if "c" in types or "x" in types:
        if keys.numel() and radius:
            # Zero-extended physical time, including gaps; no montage slicing.
            padded = F.pad(keys, (0, 0, radius + 1, radius))
            prefix = padded.cumsum(dim=1)
            width = 2 * radius + 1
            local = (prefix[:, width:] - prefix[:, :-width])[targets]
        else:
            local = keys[targets].long()
        counts["c"] = local
    return counts


def context_report(valid: Any, mask: Any, jepa_mask: Any = None, layer_types: Any = None,
                   *, kernel_size: int = 7, depths=(3, 7, 12), mask_modes: Any = None) -> dict:
    """Return ``{"encoder": [row per block], "predictor": {tap: row}}``."""
    if layer_types is None:
        raise ValueError("layer_types is required")
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, numbers.Integral):
        raise TypeError("kernel_size must be an integer")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    types, taps = _layers(layer_types), _taps(depths)
    valid, mask = _bool(valid, "valid"), _bool(mask, "mask")
    if valid.ndim != 3 or mask.shape != valid.shape:
        raise ValueError("valid and mask must be boolean (B, T, C) with equal shapes")
    mask = mask & valid  # masked padding is excluded, never an error
    targets = mask
    if jepa_mask is not None:
        jepa = _bool(jepa_mask, "jepa_mask")
        if jepa.shape != valid.shape:
            raise ValueError("jepa_mask must have the shape of valid")
        targets = mask & jepa
    batch, times, channels = valid.shape
    modes, radius = _modes(mask_modes, batch), int(kernel_size) // 2
    counts = _target_counts(valid & ~mask, targets, types, radius)
    n_targets = int(targets.sum())
    target_modes = (modes.view(batch, 1, 1).expand(batch, times, channels)[targets]
                    if modes is not None else None)
    # Every transmitting key is itself a visible source. Repeated relations
    # cannot add support: only a target's own residual persists across layers.
    cache, encoder = {}, []
    reached = torch.zeros(n_targets, dtype=torch.bool, device=valid.device)
    for i, layer_type in enumerate(types):
        key = "c" if layer_type == "x" else layer_type
        if key not in cache:
            reached |= counts[key] > 0
            reachability = _reach_fraction(reached)
            cache[key] = _neighbor_metrics(counts[key], target_modes)
        encoder.append(_row("encoder", i, n_targets, cache[key], layer_type=layer_type,
                            target_context_reachability=reachability))
    blocks, predictor = len(types), {}
    for tap in taps:
        if tap < blocks:
            depth, block, source = tap, tap + 1, "block_output"
        elif tap == blocks:
            depth, block, source = blocks - 1, blocks, "final_norm"
        else:
            predictor[str(tap)] = _row("predictor", tap, n_targets, _empty_metrics(), block=None,
                                       source="out_of_range", count_source_state_index=None,
                                       count_source_layer_type=None, predictor_added_neighbors=0)
            continue
        temporal = next((i for i in range(depth, -1, -1) if types[i] in _TEMPORAL), None)
        reachability = encoder[depth]["target_context_reachability"]
        metrics = _empty_metrics()
        if temporal is not None:
            metrics.update(cache["c" if types[temporal] == "x" else types[temporal]])
        metrics["target_context_reachability"] = reachability
        predictor[str(tap)] = _row("predictor", tap, n_targets, metrics, block=block, source=source,
                                   count_source_state_index=temporal,
                                   count_source_layer_type=types[temporal] if temporal is not None else None,
                                   predictor_added_neighbors=0)
    return {"encoder": encoder, "predictor": predictor}


@torch.no_grad()
def boundary_norm_report(states: Any, valid: Any) -> List[dict]:
    """Per-state token-RMS records: first/last valid time vs inside, per channel."""
    valid = _bool(valid, "valid")
    if valid.ndim != 3:
        raise ValueError("valid must be (B, T, C)")
    state_list = list(states)
    batch, times, channels = valid.shape
    tokens, records = times * channels, []
    first = valid & (valid.cumsum(1) == 1)
    last = valid & (valid.flip(1).cumsum(1).flip(1) == 1)
    masks = {"first_time_rms": first, "last_time_rms": last, "inside_rms": valid & ~(first | last)}
    active = valid.any(dim=(0, 1)).nonzero().flatten().tolist()
    n_valid = int(valid.sum())
    for index, state in enumerate(state_list):
        tensor = state if torch.is_tensor(state) else torch.as_tensor(state)
        if tensor.ndim != 3 or tuple(tensor.shape[:2]) != (batch, tokens) or tensor.shape[2] < 1:
            raise ValueError(f"states[{index}] must be ({batch}, {tokens}, hidden>0)")
        rms = tensor.reshape(batch, times, channels, tensor.size(-1))
        rms = torch.linalg.vector_norm(rms, dim=-1, dtype=torch.float64) / tensor.size(-1) ** .5
        if not torch.isfinite(rms[valid]).all():
            raise ValueError(f"non-finite activation in state {index}")
        by_channel = [
            {"channel": ch, **{name: _mean(rms[..., ch][band[..., ch]]) for name, band in masks.items()}}
            for ch in active
        ]
        records.append({"state_index": index, "is_terminal": index == len(state_list) - 1,
                        "n_valid": n_valid, "per_channel": by_channel,
                        **{name: _mean(rms[band]) for name, band in masks.items()}})
    return records
