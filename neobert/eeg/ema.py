"""EMA target encoder with fp32 master weights.

The momentum copy is kept in fp32 even when the online model runs under fp16
AMP.  At momentum 0.999 a single update is often smaller than one fp16 ulp, so
an fp16 target silently quantises to the fp16 grid instead of averaging.  The
copy is initialised from the online module, frozen, and updated with
``target = m * target + (1 - m) * online`` after every optimizer step.

All ranks start from the same weights and apply the same deterministic update
to DDP-synced online weights, so no broadcast is required.  Under DeepSpeed
ZeRO-2 the online ``parameters()`` are fp16 working copies; pass the fp32
master parameters explicitly via ``params=`` (e.g. ``safe_get_full_fp32_param``)
to keep the target exact.
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn

__all__ = ["EMATarget", "EMAGatherError", "gather_fp32_master_params"]


class EMAGatherError(RuntimeError):
    """Corrupt/invalid fp32 master ownership metadata (fail closed)."""


def _dist_ready() -> bool:
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )


def _all_ranks_true(value: bool, device: torch.device, group=None) -> bool:
    """Synchronized AND across the default process group (no rank-local exits)."""
    if not _dist_ready():
        return bool(value)
    flag = torch.tensor(
        1 if value else 0, dtype=torch.int32, device=device
    )
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.SUM, group=group
    )
    return int(flag.item()) == torch.distributed.get_world_size(group)


def _validate_owner_ranges(metas, numels) -> bool:
    """Every element of each parameter must be owned by exactly one rank."""
    nparams = len(numels)
    for index in range(nparams):
        intervals = []
        for row in metas:
            has, start, numel = int(row[3 * index]), int(
                row[3 * index + 1]
            ), int(row[3 * index + 2])
            if has:
                if numel <= 0 or start < 0:
                    return False
                intervals.append((start, numel))
        intervals.sort()
        cursor = 0
        for start, numel in intervals:
            if start != cursor:
                return False
            cursor += numel
        if cursor != numels[index]:
            return False
    return True


def _owner_coverage_ok(
    parameters: Sequence[nn.Parameter],
    ranges: Sequence,
    device: torch.device,
    group,
) -> bool:
    nparams = len(parameters)
    numels = [int(p.numel()) for p in parameters]
    if not _dist_ready():
        local = []
        for has, start, numel in ranges:
            local.extend((has, start, numel))
        return _validate_owner_ranges([local], numels)
    local = torch.zeros((nparams, 3), dtype=torch.int64, device=device)
    for index, (has, start, numel) in enumerate(ranges):
        if has:
            local[index, 0] = 1
            local[index, 1] = int(start)
            local[index, 2] = int(numel)
    world = torch.distributed.get_world_size(group)
    gathered = [torch.empty_like(local) for _ in range(world)]
    torch.distributed.all_gather(gathered, local, group=group)
    metas = []
    for tensor in gathered:
        metas.append(tensor.reshape(-1).cpu().tolist())
    return _validate_owner_ranges(metas, numels)


def gather_fp32_master_params(
    parameters: Iterable[nn.Parameter],
    *,
    batched: bool = True,
    safe_get_full_fp32_param: Optional[Callable] = None,
    layout_cache: Optional[Dict] = None,
    module_key: Optional[object] = None,
) -> Optional[List[torch.Tensor]]:
    """Gather fp32 master parameters under DeepSpeed ZeRO-1/2.

    ``batched=True`` writes each rank's local master fragments into one flat
    fp32 buffer, runs a single SUM all-reduce, and returns zero-copy views in
    parameter order.  Unsupported layouts fall back to the official
    per-parameter gather; corrupt ownership metadata (gaps/overlaps, missing
    fragments) raises :class:`EMAGatherError` instead of trusting the same
    mapping in a fallback.  All ranks unconditionally synchronize the final
    legacy-gather availability result, so there is no rank-local collective.
    """
    parameters = list(parameters)
    if not parameters:
        return []
    device = parameters[0].device
    dist_ready = _dist_ready()
    if batched:
        local_status = 1  # 0 eligible, 1 unsupported (fallback), 2 corrupt
        dp_group = None
        ranges = []
        local_fragments = []
        offsets = []
        total = 0
        cache_key = None
        cached_ok = False
        if layout_cache is not None:
            cache_key = (
                module_key if module_key is not None else id(parameters)
            )
            cached_ok = layout_cache.get(cache_key) is True
        if dist_ready:
            local_status = 0
            groups = {}
            for index, parameter in enumerate(parameters):
                offsets.append(total)
                total += int(parameter.numel())
                group = getattr(parameter, "_dp_group", None)
                if (
                    hasattr(parameter, "ds_id")
                    or not parameter.requires_grad
                    or group is None
                ):
                    local_status = 1
                    break
                groups[id(group)] = group
                mapping = getattr(parameter, "_hp_mapping", None)
                if mapping is None:
                    ranges.append((0, 0, 0))
                    continue
                address = getattr(mapping, "lp_fragment_address", None)
                get_fragment = getattr(mapping, "get_hp_fragment", None)
                if address is None or get_fragment is None:
                    local_status = 2
                    break
                try:
                    start = int(address.start)
                    numel = int(address.numel)
                    fragment = get_fragment()
                except Exception:
                    local_status = 2
                    break
                if (
                    fragment is None
                    or start < 0
                    or numel <= 0
                    or start + numel > int(parameter.numel())
                    or fragment.numel() < numel
                ):
                    local_status = 2
                    break
                ranges.append((1, start, numel))
                local_fragments.append((index, start, numel, fragment))
            if local_status == 0:
                if len(groups) != 1:
                    local_status = 1
                else:
                    dp_group = next(iter(groups.values()))
                    if (
                        torch.distributed.get_world_size(dp_group)
                        != torch.distributed.get_world_size()
                    ):
                        local_status = 1
        needs_validation = 0 if cached_ok else 1
        if dist_ready:
            status = torch.tensor(
                [
                    1 if local_status == 1 else 0,
                    1 if local_status == 2 else 0,
                    needs_validation,
                ],
                dtype=torch.int32,
                device=device,
            )
            torch.distributed.all_reduce(
                status, op=torch.distributed.ReduceOp.SUM
            )
            unsupported_count = int(status[0].item())
            corrupt_count = int(status[1].item())
            validation_count = int(status[2].item())
        else:
            unsupported_count = 1 if local_status == 1 else 0
            corrupt_count = 1 if local_status == 2 else 0
            validation_count = needs_validation
        if corrupt_count:
            raise EMAGatherError(
                "invalid DeepSpeed fp32 master ownership metadata "
                f"(corrupt ranks: {corrupt_count}); refusing to trust the "
                "same mapping in a per-parameter fallback"
            )
        if unsupported_count == 0:
            if validation_count:
                coverage_ok = _owner_coverage_ok(
                    parameters, ranges, device, dp_group
                )
                if not coverage_ok:
                    raise EMAGatherError(
                        "DeepSpeed fp32 master fragment ownership is "
                        "incomplete or overlapping; refusing fallback"
                    )
                if layout_cache is not None and cache_key is not None:
                    layout_cache[cache_key] = True
            flat = torch.zeros(total, dtype=torch.float32, device=device)
            for index, start, numel, fragment in local_fragments:
                base = offsets[index] + start
                flat[base : base + numel].copy_(
                    fragment.reshape(-1)[:numel]
                )
            torch.distributed.all_reduce(
                flat, op=torch.distributed.ReduceOp.SUM, group=dp_group
            )
            views = []
            offset = 0
            for parameter in parameters:
                n = int(parameter.numel())
                views.append(flat[offset : offset + n].view_as(parameter))
                offset += n
            return views

    if safe_get_full_fp32_param is None:
        return None
    gathered = []
    any_missing = False
    for parameter in parameters:
        result = safe_get_full_fp32_param(parameter)
        if result is None:
            any_missing = True
        gathered.append(result)
    local_ok = not any_missing
    if dist_ready:
        global_ok = _all_ranks_true(local_ok, device)
    else:
        global_ok = local_ok
    return gathered if global_ok else None


class EMATarget(nn.Module):
    """Frozen, fp32, EMA-updated copy of an encoder.

    Build the copy before wrapping the online module in DDP/DeepSpeed: the
    snapshot is taken at construction time.  Parameters are EMA-updated;
    buffers are copied once and left alone (the trunk uses parameter-only
    normalisation, so there are no running statistics to maintain).
    """

    def __init__(
        self,
        module: nn.Module,
        momentum: float = 0.999,
        final_momentum: Optional[float] = None,
        schedule: str = "cosine",
    ):
        super().__init__()
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum must be in [0, 1]")
        if final_momentum is None:
            final_momentum = momentum
        if not momentum <= final_momentum <= 1.0:
            raise ValueError("final_momentum must be in [momentum, 1]")
        if schedule not in ("cosine", "linear"):
            raise ValueError("schedule must be 'cosine' or 'linear'")

        self.base_momentum = float(momentum)
        self.final_momentum = float(final_momentum)
        self.schedule = str(schedule)

        self.module = copy.deepcopy(module)
        self.module.float()
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        self.module.eval()
        return self

    def _apply(self, fn, recurse: bool = True):
        """Allow device transfers while preserving exact fp32 master weights.

        Probe ``fn`` on an empty dummy tensor to discover any target device
        without first casting EMA weights through fp16/bf16 (which would
        permanently truncate fp32 mantissa bits).
        """
        def _keep_fp32(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.is_floating_point():
                probe = fn(
                    torch.empty(0, device=tensor.device, dtype=torch.float32)
                )
                if isinstance(probe, torch.Tensor):
                    return tensor.to(device=probe.device, dtype=torch.float32)
                return tensor.float()
            return fn(tensor)

        return super()._apply(_keep_fp32, recurse=recurse)

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def momentum_at(self, step: int, total_steps: Optional[int] = None) -> float:
        """Ramp from ``base_momentum`` to ``final_momentum``.

        ``linear`` matches EEGPT (0.996 -> 1.0); ``cosine`` is the previous
        default and keeps the update gentler in the second half.
        """
        if total_steps is None or total_steps <= 0:
            return self.base_momentum
        progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
        if self.schedule == "linear":
            weight = progress
        else:
            weight = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.base_momentum + (
            self.final_momentum - self.base_momentum
        ) * weight

    @torch.no_grad()
    def update(
        self,
        online: Optional[nn.Module] = None,
        params: Optional[Iterable[torch.Tensor]] = None,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> float:
        """Update the target and return the momentum used.

        Provide either ``online`` (a module) or ``params`` (an iterable in the
        same order as ``self.module.parameters()``).  ``params`` is the escape
        hatch for ZeRO-2, where ``online.parameters()`` are fp16 workspaces.
        """
        if (online is None) == (params is None):
            raise ValueError("provide exactly one of online= or params=")

        if params is not None:
            online_params = list(params)
        else:
            online_params = list(online.parameters())

        target_params = list(self.module.parameters())
        if len(online_params) != len(target_params):
            raise ValueError(
                f"expected {len(target_params)} parameters, got "
                f"{len(online_params)}"
            )

        momentum = (
            self.momentum_at(step, total_steps)
            if step is not None
            else self.base_momentum
        )
        sources = [
            source.detach().to(device=target.device, dtype=torch.float32)
            for source, target in zip(online_params, target_params)
        ]
        if target_params:
            torch._foreach_mul_(target_params, momentum)
            torch._foreach_add_(target_params, sources, alpha=1.0 - momentum)
        return momentum

    def extra_repr(self) -> str:
        parameter = next(self.module.parameters(), None)
        dtype = parameter.dtype if parameter is not None else "n/a"
        return (
            f"momentum={self.base_momentum}->{self.final_momentum}, "
            f"dtype={dtype}"
        )
