"""DeepSpeed + bf16 integration for Moore Threads MTT GPUs (torch_musa).

Proven on 2x MTT S4000 (MUSA 5.2.0, torch 2.11 + torch_musa 2.11,
deepspeed 0.20.3), ZeRO-2 and ZeRO-3, up to 1.34B parameters.

Two portability defects must be patched before ``deepspeed.initialize``:

1. DeepSpeed hardcodes ``torch.cuda`` in several runtime paths; torch_musa
   registers as ``torch.musa``. Redirecting ``torch.cuda`` is the same trick
   the ecosystem uses for other non-CUDA backends.
2. ``deepspeed.runtime.zero.utils.get_norm_dtype()`` checks
   ``accelerator.is_fp64_supported()`` which is True on MUSA, but the
   torch_musa ``norm`` kernel rejects fp64 inputs, so gradient clipping under
   ZeRO-3 crashes. The fp64-less-device fallback (fp32 accumulation) is the
   correct substitute.

Additionally: DeepSpeed's default FusedAdam JIT-compiles CUDA kernels that do
not exist on MUSA. Always pass an instantiated ``torch.optim`` optimizer.

Usage::

    from neobert.eeg.musa_deepspeed import setup_musa_deepspeed, build_engine
    setup_musa_deepspeed()
    engine, optimizer = build_engine(model, zero_stage=3, lr=3e-4, config_extra={...})
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch


def patch_torch_cuda_alias() -> None:
    """Redirect DeepSpeed's hardcoded torch.cuda references to torch.musa."""
    import torch_musa  # noqa: F401  registers the backend

    torch.cuda = torch.musa  # type: ignore[attr-defined]


def patch_norm_dtype_fp32() -> None:
    """Gradient-norm accumulation in fp32; fp64 norm() is unsupported on MUSA.

    Must run after ``import deepspeed`` so the module objects exist, and before
    ``deepspeed.initialize`` builds the ZeRO optimizer.
    """
    import deepspeed.runtime.zero.stage_1_and_2 as s12
    import deepspeed.runtime.zero.stage3 as s3
    import deepspeed.runtime.zero.utils as zu

    def fp32_norm() -> torch.dtype:
        return torch.float

    zu.get_norm_dtype = fp32_norm
    s3.get_norm_dtype = fp32_norm
    s12.get_norm_dtype = fp32_norm


class _DDPLoggerProxy:
    """Wrap a DDP logger without runtime-stat collection.

    torch_musa tensors report ``is_cuda() == True``, so the C++ DDP logger
    thinks CUDA timing events are available while ``reducer_->timer_`` was
    never created (private-use device); the next forward then fails with
    ``TORCH_INTERNAL_ASSERT(reducer_->timer_)`` in logger.cpp.  Skipping the
    runtime-stats hook keeps all other logger methods intact.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: Any):
        self._inner = inner

    def set_runtime_stats_and_log(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def patch_ddp_runtime_logging() -> None:
    """Disable DDP runtime-stat timing on MUSA (no CUDA event timer)."""
    import torch.nn.parallel.distributed as dp

    cls = dp.DistributedDataParallel
    if getattr(cls, "_musa_runtime_logging_patched", False):
        return
    original_init = cls.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if getattr(self, "logger", None) is not None:
            self.logger = _DDPLoggerProxy(self.logger)

    init.__name__ = original_init.__name__
    init.__qualname__ = original_init.__qualname__
    init.__doc__ = original_init.__doc__
    cls.__init__ = init
    cls._musa_runtime_logging_patched = True


def setup_musa_deepspeed() -> None:
    """Apply all portability patches; safe to call repeatedly."""
    patch_torch_cuda_alias()
    patch_norm_dtype_fp32()
    patch_ddp_runtime_logging()


def build_engine(
    model: torch.nn.Module,
    *,
    zero_stage: int = 2,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    micro_batch: int = 8,
    grad_accum: int = 1,
    world_size_hint: int = 2,
    config_extra: Optional[Dict[str, Any]] = None,
    optimizer_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, torch.optim.Optimizer]:
    """Initialize a bf16 ZeRO engine; requires a running mccl process group.

    Use ``deepspeed.init_distributed(dist_backend='mccl')`` (or torchrun with
    ``--backend mccl``) before calling. Always instantiates torch AdamW because
    DeepSpeed's fused CUDA kernels are unavailable on MUSA.
    """
    import deepspeed

    world = world_size_hint
    config: Dict[str, Any] = {
        "train_batch_size": micro_batch * grad_accum * world,
        "train_micro_batch_size_per_gpu": micro_batch,
        "gradient_accumulation_steps": grad_accum,
        "bf16": {"enabled": True},
        "zero_optimization": (
            {
                "stage": zero_stage,
                "overlap_comm": True,
                "reduce_bucket_size": 5e7,
                "contiguous_gradients": True,
            }
            if zero_stage > 0
            else {"stage": 0}
        ),
        "wall_clock_breakdown": False,
    }
    if config_extra:
        for key, value in config_extra.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value

    kwargs = {"lr": lr, "weight_decay": weight_decay}
    if optimizer_kwargs:
        kwargs.update(optimizer_kwargs)
    torch_optim = torch.optim.AdamW(model.parameters(), **kwargs)
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        optimizer=torch_optim,
        config=config,
    )
    return engine, optimizer
