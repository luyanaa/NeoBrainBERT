"""Multi-rank regression tests for DeepSpeed ZeRO fp32 EMA master gather."""

import math
import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

from neobert.eeg.ema import (
    EMAGatherError,
    EMATarget,
    gather_fp32_master_params,
)


class _FakeAddress:
    def __init__(self, start: int, numel: int):
        self.start = int(start)
        self.numel = int(numel)


class _FakeMapping:
    """Stands in for DeepSpeed's tensor_fragment _hp_mapping."""

    def __init__(self, start: int, fragment: torch.Tensor):
        self.lp_fragment_address = _FakeAddress(start, fragment.numel())
        self._fragment = fragment

    def get_hp_fragment(self) -> torch.Tensor:
        return self._fragment


class _SpecModule(nn.Module):
    def __init__(self, specs):
        super().__init__()
        self.specs = [tuple(s) for s in specs]
        self.params = nn.ParameterList(
            [nn.Parameter(torch.zeros(s)) for s in self.specs]
        )


class _TargetModule(_SpecModule):
    def __init__(self, specs):
        super().__init__(specs)
        generator = torch.Generator().manual_seed(1234)
        for index, parameter in enumerate(self.params):
            values = (
                torch.randn(parameter.numel(), generator=generator) * 0.05
                + 0.25 * (index + 1)
            )
            with torch.no_grad():
                parameter.copy_(values.reshape(parameter.shape))


def _masters(specs, step: int):
    out = []
    for index, shape in enumerate(specs):
        n = math.prod(shape)
        base = torch.linspace(-1.5, 1.5, n, dtype=torch.float32)
        values = base + 0.125 * (index + 1) + 0.25 * step
        out.append(values.reshape(shape))
    return out


def _partition_module(
    specs, world_size: int, rank: int, masters, mode: str = "spread"
):
    module = _SpecModule(specs)
    offsets = []
    offset = 0
    for parameter in module.params:
        offsets.append(offset)
        offset += parameter.numel()
    total = offset
    if mode == "rank0":
        part_start, part_end = (0, total) if rank == 0 else (0, 0)
    else:
        part_start = (total * rank) // world_size
        part_end = (total * (rank + 1)) // world_size
    for index, parameter in enumerate(module.params):
        raw = parameter.detach().reshape(-1)
        parameter.requires_grad_(True)
        parameter._dp_group = dist.group.WORLD
        start_global = offsets[index]
        numel = parameter.numel()
        if mode == "gap" and index == len(module.params) - 1:
            parameter._hp_mapping = None
            continue
        lo = max(start_global, part_start)
        hi = min(start_global + numel, part_end)
        if hi > lo:
            start = lo - start_global
            frag = masters[index].reshape(-1)[start : start + (hi - lo)].clone()
            parameter._hp_mapping = _FakeMapping(start, frag)
        else:
            parameter._hp_mapping = None
        del raw
    if mode == "overlap" and rank == 1 and module.params:
        first = module.params[0]
        n = first.numel()
        first._hp_mapping = _FakeMapping(
            0, masters[0].reshape(-1)[:n].clone()
        )
    return module


def _refresh_fragments(module, masters):
    for parameter, values in zip(module.params, masters):
        mapping = getattr(parameter, "_hp_mapping", None)
        if mapping is None:
            continue
        address = mapping.lp_fragment_address
        frag = mapping.get_hp_fragment().reshape(-1)
        frag.copy_(values.reshape(-1)[address.start : address.start + address.numel])


def _legacy_safe_get(parameter: nn.Parameter) -> torch.Tensor:
    """Mirror DeepSpeed safe_get_full_fp32_param: one all-reduce per parameter."""
    buffer = torch.zeros(
        parameter.numel(), dtype=torch.float32, device=parameter.device
    )
    mapping = getattr(parameter, "_hp_mapping", None)
    if mapping is not None:
        address = mapping.lp_fragment_address
        frag = mapping.get_hp_fragment().reshape(-1)
        buffer[address.start : address.start + address.numel].copy_(
            frag[: address.numel]
        )
    dist.all_reduce(
        buffer,
        op=dist.ReduceOp.SUM,
        group=getattr(parameter, "_dp_group", None),
    )
    return buffer.reshape_as(parameter)


def _assert_close(a, b, message=""):
    torch.testing.assert_close(a, b, rtol=0.0, atol=1e-6, msg=message)


def _ema_gather_worker(rank: int, port: int, world_size: int):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://127.0.0.1:{port}",
        timeout=timedelta(seconds=30),
    )
    try:
        specs = [(5,), (7,), (4,), (3,)]
        projection_specs = [(4,), (2,)]
        current = _partition_module(
            specs, world_size, rank, _masters(specs, 0), "spread"
        )
        projection = _partition_module(
            projection_specs,
            world_size,
            rank,
            _masters(projection_specs, 0),
            "rank0",
        )
        target_init = _TargetModule(specs)
        target = EMATarget(
            target_init, momentum=0.996, final_momentum=0.996
        )
        reference_target = [
            p.detach().clone() for p in target.module.parameters()
        ]
        total_steps = 3
        layout_cache = {}

        for step in (1, 2, 3):
            masters = _masters(specs, step)
            _refresh_fragments(current, masters)
            views = gather_fp32_master_params(
                current.parameters(),
                batched=True,
                safe_get_full_fp32_param=_legacy_safe_get,
                layout_cache=layout_cache,
                module_key="cross",
            )
            assert views is not None and len(views) == len(specs)
            assert layout_cache.get("cross") is True
            for view, expected in zip(views, masters):
                _assert_close(view, expected, f"step {step} master")
            legacy = gather_fp32_master_params(
                current.parameters(),
                batched=False,
                safe_get_full_fp32_param=_legacy_safe_get,
            )
            assert legacy is not None and len(legacy) == len(specs)
            for view, ref_view in zip(views, legacy):
                _assert_close(view, ref_view, f"step {step} legacy")

            proj_masters = _masters(projection_specs, step)
            _refresh_fragments(projection, proj_masters)
            proj_views = gather_fp32_master_params(
                projection.parameters(),
                batched=True,
                safe_get_full_fp32_param=_legacy_safe_get,
            )
            assert proj_views is not None and len(proj_views) == len(
                projection_specs
            )
            proj_legacy = gather_fp32_master_params(
                projection.parameters(),
                batched=False,
                safe_get_full_fp32_param=_legacy_safe_get,
            )
            assert proj_legacy is not None
            for view, expected, ref_view in zip(
                proj_views, proj_masters, proj_legacy
            ):
                _assert_close(view, expected, f"step {step} projection")
                _assert_close(view, ref_view, f"step {step} projection legacy")

            momentum = target.momentum_at(step, total_steps)
            target.update(params=views, step=step, total_steps=total_steps)
            for ref, expected, updated in zip(
                reference_target, masters, target.module.parameters()
            ):
                ref.mul_(momentum).add_(expected, alpha=1.0 - momentum)
                _assert_close(updated, ref, f"step {step} EMA recursion")

        # Checkpoint/resume: checkpoint target state + masters after step 1,
        # rebuild module partition from saved masters, and continue to step 3.
        checkpoint_target_init = _TargetModule(specs)
        checkpoint_target = EMATarget(
            checkpoint_target_init, momentum=0.996, final_momentum=0.996
        )
        first_masters = _masters(specs, 1)
        first_module = _partition_module(
            specs, world_size, rank, first_masters, "spread"
        )
        first_views = gather_fp32_master_params(
            first_module.parameters(),
            batched=True,
            safe_get_full_fp32_param=_legacy_safe_get,
        )
        assert first_views is not None
        checkpoint_target.update(
            params=first_views, step=1, total_steps=total_steps
        )
        saved_target_state = {
            key: value.detach().clone()
            for key, value in checkpoint_target.state_dict().items()
        }
        saved_masters = [m.clone() for m in first_masters]

        resumed_target = EMATarget(
            _TargetModule(specs), momentum=0.996, final_momentum=0.996
        )
        resumed_target.load_state_dict(saved_target_state)
        resumed_module = _partition_module(
            specs, world_size, rank, saved_masters, "spread"
        )
        for step in (2, 3):
            masters = _masters(specs, step)
            _refresh_fragments(resumed_module, masters)
            views = gather_fp32_master_params(
                resumed_module.parameters(),
                batched=True,
                safe_get_full_fp32_param=_legacy_safe_get,
            )
            assert views is not None
            resumed_target.update(
                params=views, step=step, total_steps=total_steps
            )
        for resumed, continuous in zip(
            resumed_target.module.parameters(), target.module.parameters()
        ):
            _assert_close(resumed, continuous, f"resume step rank {rank}")

        # Coverage invariants: a gap or duplicate owner is corrupt metadata
        # and must fail closed on every rank (never fall back to per-param
        # SUM, which would sum the same corrupt mapping).
        bad_gap = _partition_module(
            specs, world_size, rank, _masters(specs, 1), "gap"
        )
        bad_overlap = _partition_module(
            specs, world_size, rank, _masters(specs, 1), "overlap"
        )
        for bad_module in (bad_gap, bad_overlap):
            for safe_get in (_legacy_safe_get, None):
                try:
                    gather_fp32_master_params(
                        bad_module.parameters(),
                        batched=True,
                        safe_get_full_fp32_param=safe_get,
                    )
                except EMAGatherError:
                    pass
                else:
                    raise AssertionError(
                        "corrupt ownership coverage must raise EMAGatherError"
                    )

        # A fragment that is present in metadata but unreadable is also
        # corrupt metadata -> fail closed on all ranks.
        bad_fragment = _partition_module(
            specs, world_size, rank, _masters(specs, 2), "spread"
        )
        for parameter in bad_fragment.params:
            mapping = getattr(parameter, "_hp_mapping", None)
            if mapping is not None:
                mapping._fragment = None
                break
        try:
            gather_fp32_master_params(
                bad_fragment.parameters(),
                batched=True,
                safe_get_full_fp32_param=_legacy_safe_get,
            )
        except EMAGatherError:
            pass
        else:
            raise AssertionError("missing fragment must raise EMAGatherError")

        # Fallback path: one rank reports any_missing=True while another
        # reports False.  Every rank must still enter the final status
        # collective and all must agree on None (no rank-local early return).
        missing_module = _partition_module(
            specs, world_size, rank, _masters(specs, 3), "spread"
        )
        for parameter in missing_module.params:
            parameter.requires_grad_(False)  # force unsupported fast path

        def _partial_missing_safe_get(parameter):
            tensor = _legacy_safe_get(parameter)
            if rank == 0 and parameter is missing_module.params[0]:
                return None
            return tensor

        for batched_flag in (False, True):
            result = gather_fp32_master_params(
                missing_module.parameters(),
                batched=batched_flag,
                safe_get_full_fp32_param=_partial_missing_safe_get,
            )
            assert result is None, (
                f"fallback availability must agree across ranks "
                f"(batched={batched_flag})"
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_owner_range_validation_rejects_gap_and_overlap():
    from neobert.eeg.ema import _validate_owner_ranges

    # one parameter of 6 elements split 0..2 + 2..6 across two ranks
    good = [
        [1, 0, 2],
        [1, 2, 4],
    ]
    assert _validate_owner_ranges(good, [6]) is True
    gap = [[1, 0, 2], [1, 3, 3]]
    assert _validate_owner_ranges(gap, [6]) is False
    overlap = [[1, 0, 3], [1, 2, 4]]
    assert _validate_owner_ranges(overlap, [6]) is False
    missing_last = [[1, 0, 2], [0, 0, 0]]
    assert _validate_owner_ranges(missing_last, [6]) is False


@pytest.mark.skipif(not dist.is_gloo_available(), reason="PyTorch built without Gloo")
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_ema_gather_all_ranks_and_checkpoint_resume(world_size):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(
        _ema_gather_worker,
        args=(port, world_size),
        nprocs=world_size,
        join=True,
    )
