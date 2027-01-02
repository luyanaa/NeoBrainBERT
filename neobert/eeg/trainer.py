"""Accelerate-based pretraining loop for the EEG backbone.

The loop owns the order that matters for JEPA:

1. sample a mask on the device from the scheduled ratios,
2. forward/backward the online trunk and heads,
3. step the optimizer and scheduler,
4. EMA-update the target trunk (and projection) on every synchronised step.

The data loader is deliberately external: it must yield ``EEGBatch`` objects or
mappings with ``patches`` ``(B, T_w, C, patch)``, ``coords`` ``(B, T_w, C, 4)``
and optional ``valid`` / ``patches2`` / ``coords2`` / ``subject_ids``.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from typing import Any, Callable, Dict, Optional

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType, ProjectConfiguration

from ..scheduler import get_scheduler
from .capacity import CAPACITY_DIAGNOSTIC_KEYS
from .masking import EEGMasker, MaskSchedule
from .model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from .objectives import EEGBatch, EEGPretrainObjective
from .cache import GenerationStarvationError
from .exposure import ExposureTracker, load_sidecar, merge_fragments, summarize
from .ema import gather_fp32_master_params
from . import checkpoint
from .milestones import MilestoneExporter
from .streaming import StreamEOF, StreamPausedForData
from .schedule_revision import (
    ScheduleRevision,
    RevisionMomentum,
    build_revision_scheduler,
    rebind_scheduler_refs,
)

__all__ = ["EEGTrainer", "build_trainer", "trainer"]

def _patch_torch_musa_streams() -> bool:
    """Give dynamo the ``torch_musa.streams`` module it guards on.

    torch_musa exposes ``torch.musa.Stream``/``Event`` but ships no
    ``streams`` submodule, so ``torch.compile`` of any ``nn.Module`` dies in
    guard construction (``AttributeError: module 'torch_musa' has no
    attribute 'streams'``).  Re-exporting the real classes is sufficient:
    dynamo only needs them for identity/type guards.  Returns True when the
    patch was applied or unnecessary.
    """
    try:
        import sys
        import types

        import torch_musa
    except ImportError:
        return False
    if hasattr(torch_musa, "streams"):
        return True
    fake = types.ModuleType("torch_musa.streams")
    fake.Stream = torch.musa.Stream
    fake.Event = torch.musa.Event
    torch_musa.streams = fake
    sys.modules["torch_musa.streams"] = fake
    return True


def _torch_musa_available() -> bool:
    musa = getattr(torch, "musa", None)
    return musa is not None and bool(musa.is_available())


def compile_rope_ops() -> int:
    """Compile the pure RoPE helpers; safe on MUSA.

    Rebinds the module-level ``apply_rotary`` lookup used by the attention
    blocks.  Module tree, parameters and ``state_dict`` keys are untouched,
    so checkpoints, ZeRO sharding and EMA deepcopies are unaffected.
    Returns the number of compiled helpers.
    """
    from . import block as block_module
    from .rope import apply_rotary

    block_module.apply_rotary = torch.compile(apply_rotary)
    return 1


def compile_encoder_blocks(model: torch.nn.Module) -> int:
    """Compile the forward of every encoder block in place.

    Rebinding ``layer.forward`` keeps the module tree, the parameter objects
    and every ``state_dict`` key unchanged, so checkpoints, ZeRO sharding and
    EMA deepcopies are unaffected.  Returns the number of compiled blocks.
    """
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if layers is None:
        return 0
    for layer in layers:
        layer.forward = torch.compile(layer.forward)
    return len(layers)


def config_fingerprint(cfg: Any) -> str:
    """Stable hash of the training-defining configuration.

    Covers the data/model/stream sections plus the seed — anything whose
    silent change invalidates a checkpoint resume.  Scheduler/optimizer
    hyperparameters are deliberately excluded: retuning LR mid-run is a
    legitimate resume-time intervention, changing the corpus or window
    geometry is not.  Non-JSON values degrade to repr, which is stable
    enough for change detection (the goal is mismatch detection, not a
    canonical form).
    """
    import hashlib

    def _plain(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple)):
            return [_plain(v) for v in value]
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            return repr(value)

    sections: Dict[str, Any] = {"seed": None}
    for key in ("data", "model", "stream", "objective", "masking", "schedule", "governance"):
        try:
            sections[key] = _plain(dict(_get(cfg, key)))
        except (KeyError, AttributeError, TypeError):
            sections[key] = None
    if sections["stream"] is not None:
        sections["stream"].pop("recover_terminal", None)
    try:
        sections["seed"] = int(dict(_get(cfg, "trainer")).get("seed", 0))
        sections["accumulation"] = int(dict(_get(cfg, "trainer")).get("gradient_accumulation_steps", 1))
        trainer_opt = dict(_get(cfg, "trainer")).get("optimization")
        if trainer_opt is not None:
            sections["trainer_optimization"] = _plain(trainer_opt)
    except (KeyError, AttributeError, TypeError):
        pass
    blob = json.dumps(sections, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class StreamFingerprintError(RuntimeError):
    """Checkpoint fingerprint contradicts the current configuration."""


class EEGTrainer:
    """Training loop around :class:`EEGPretrainObjective`.

    ``output_dir`` must match the accelerator project directory so resume can
    find ``checkpoints/`` and ``trainer_state.json``.
    """

    def __init__(
        self,
        objective: EEGPretrainObjective,
        masker: EEGMasker,
        schedule: MaskSchedule,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        accelerator: Accelerator,
        output_dir: str = "logs/eeg",
        max_steps: int = 100_000,
        grad_clip: float = 1.0,
        log_interval: int = 50,
        save_steps: int = 1000,
        resume: bool = False,
        seed: int = 0,
        subject_alpha: float = 0.0,
        subject_warmup_steps: int = 0,
        head_lr_scale: float = 1.0,
        head_group_indices: Optional[list] = None,
        group_lr_scales: Optional[Mapping[int, float]] = None,
        group_names: Optional[Mapping[int, str]] = None,
        autocast_dtype: Optional[torch.dtype] = None,
        eval_interval: int = 0,
        eval_max_batches: int = 50,
        verbose: bool = False,
        stream_consumer: Optional[Any] = None,
        exposure_limits: Optional[Mapping[str, Any]] = None,
        config_fingerprint: Optional[str] = None,
        resume_ignore_fingerprint: bool = False,
        batched_ema_gather: bool = True,
        allow_bf16_ema_fallback: bool = False,
        milestone_exporter: Optional[MilestoneExporter] = None,
        stop_request_path: Optional[str] = None,
        schedule_revision: Optional[Mapping[str, Any]] = None,
        strict_resume: bool = False,
        stop_after_step: Optional[int] = None,
        step_telemetry: bool = False,
        step_telemetry_every_step: bool = False,
        update_norm_interval: int = 100,
        warmup_steps_hint: int = 0,
    ):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if log_interval < 1:
            raise ValueError("log_interval must be >= 1")
        if save_steps < 0:
            raise ValueError("save_steps must be >= 0")
        if eval_interval < 0:
            raise ValueError("eval_interval must be >= 0")
        if eval_max_batches < 1:
            raise ValueError("eval_max_batches must be >= 1")
        self.resume_ignore_fingerprint = bool(resume_ignore_fingerprint)

        self.accelerator = accelerator
        # Accelerate + DeepSpeed requires the dataloader to be passed in the
        # same prepare() call when batch sizes are set to 'auto'; defer prepare
        # to fit(dataloader) under DeepSpeed while keeping eager prepare else.
        if accelerator.distributed_type == DistributedType.DEEPSPEED:
            self.objective = objective
            self.optimizer = optimizer
            self.scheduler = scheduler
            self._prepared = False
        else:
            self.objective, self.optimizer, self.scheduler = (
                accelerator.prepare(objective, optimizer, scheduler)
            )
            if getattr(self.scheduler, "step_with_optimizer", False):
                self.scheduler.step_with_optimizer = False
            self._prepared = True
        self.masker = masker.to(accelerator.device)
        self.schedule = schedule
        self.seed = int(seed)
        # Per-rank seed: identical masks on every rank waste mask diversity.
        self.generator = torch.Generator(device=accelerator.device).manual_seed(
            self.seed + accelerator.process_index
        )

        self.output_dir = output_dir
        # Checkpoint fingerprint: hash of the training-defining config.  A
        # mismatch on resume means the corpus, window geometry, model or
        # seed silently changed since the checkpoint — training would
        # continue on what is effectively a different experiment.
        self.config_fingerprint = config_fingerprint
        self.max_steps = int(max_steps)
        self.grad_clip = float(grad_clip)
        self.log_interval = int(log_interval)
        self.save_steps = int(save_steps)
        self.eval_interval = int(eval_interval)
        self.eval_max_batches = int(eval_max_batches)
        self.verbose = bool(verbose)
        self.resume = bool(resume)
        self.subject_alpha = float(subject_alpha)
        self.subject_warmup_steps = int(subject_warmup_steps)
        # EEGPT/brain2qwerty use a separate predictor/decoder LR.  The
        # scheduler's eta_min is global, so rescale the head groups after each
        # scheduler step relative to the encoder group instead of relying on
        # the base_lr stored by the scheduler.
        self.head_lr_scale = float(head_lr_scale)
        self.head_group_indices = tuple(head_group_indices or ())
        if group_lr_scales is not None:
            self.group_lr_scales: Dict[int, float] = {int(k): float(v) for k, v in group_lr_scales.items()}
        else:
            self.group_lr_scales = {int(i): self.head_lr_scale for i in self.head_group_indices}
        self.group_names: Dict[int, str] = {int(k): str(v) for k, v in (group_names or {}).items()}
        self.batched_ema_gather = bool(batched_ema_gather)
        self.allow_bf16_ema_fallback = bool(allow_bf16_ema_fallback)
        self._ema_gather_layout_cache: Dict[int, bool] = {}
        # Training-schedule revision (see neobert.eeg.schedule_revision): when
        # the run is resumed with a shortened max_steps/decay, the scheduler
        # and EMA momentum are re-anchored to a continuous cosine so resume
        # does not silently reinstate the original long trajectory.  Inert
        # unless a revision config block is supplied.
        self._schedule_revision_cfg = dict(schedule_revision) if schedule_revision else None
        self._revision_momentum: Optional[Any] = None
        # Accelerate 1.1 rejects mixed_precision='fp16' on MPS.  Keep the
        # model/optimizer in fp32 and use PyTorch autocast for the forward.
        self.autocast_dtype = autocast_dtype
        # Streaming consumer (neobert.eeg.streaming.StreamConsumer) or None for
        # static corpora.  When present the consumer owns the sampler's
        # epoch/offset coordinates; the trainer mirrors cycle -> self.epoch.
        self.stream_consumer = stream_consumer

        self.global_step = 0
        self.micro_step = 0
        self.epoch = 0
        self.epoch_step = 0
        self.last_mask: Optional[torch.Tensor] = None
        self.last_reconstruct_mask: Optional[torch.Tensor] = None
        self.last_loss: Optional[torch.Tensor] = None
        self.last_ratios = (0.0, 0.0)
        self.last_momentum = 0.0
        self.last_diagnostics: Dict[str, float] = {}
        self.last_eval_metrics: Dict[str, float] = {}
        self._interval_samples = 0
        self._interval_tokens = 0
        self._interval_start = time.perf_counter()
        # Exposure accounting (P0 exposure round).  Each rank accumulates a
        # per-window/subject usage fragment; at merge points the fragments
        # are summed into the authoritative cumulative record on the main
        # process, persisted next to every checkpoint.  Limits:
        #   max_valid_tokens      — global compute/data budget
        #   max_subject_exposure  — per-subject exposure cap
        #   max_window_exposure   — per-sample exposure cap
        #   check_interval_steps  — steps between cross-rank scalar checks
        lim = dict(exposure_limits or {})
        self.exposure_max_valid_tokens = int(lim.get("max_valid_tokens", 0))
        self.exposure_max_subject_exposure = int(lim.get("max_subject_exposure", 0))
        self.exposure_max_window_exposure = int(lim.get("max_window_exposure", 0))
        self.exposure_check_interval = max(1, int(lim.get("check_interval_steps", 256)))
        self._exposure_tracker = ExposureTracker()
        # Authoritative cumulative record; meaningful on every rank after a
        # merge, but only the main process writes the sidecar.
        self._exposure: Dict[str, Any] = {}
        self._exposure_since_check = 0
        self._exposure_window_sum = 0
        self._interval_draws = {}
        self._logged_windows = set()
        self._logged_base = ()
        self._logged_tokens = 0
        # Data-wait accounting: time spent inside next() on the loader —
        # the honest measure of whether input pipeline or compute is the
        # bottleneck.  Accumulated per rank, merged with exposure.
        self._data_wait_seconds = 0.0
        self._interval_loader_wait = 0.0
        self._interval_padded_tokens = 0
        self._interval_step_times: list = []
        self._optimizer_step_start: Optional[float] = None
        self.exited_preempted = False
        self.stop_request_path = stop_request_path
        self.strict_resume = bool(strict_resume)
        self.stop_after_step = None if stop_after_step is None else int(stop_after_step)
        self.step_telemetry = bool(step_telemetry)
        self.step_telemetry_every_step = bool(step_telemetry_every_step)
        self.update_norm_interval = int(update_norm_interval)
        self.warmup_steps_hint = int(warmup_steps_hint)
        self._resumed_from_step: Optional[int] = None
        self._interval_target_tokens = 0
        self._total_effective_target_tokens = 0
        self._unflushed_target_tokens = 0
        self._step_target_tokens = 0
        self._last_global_target_tok_per_step = 0.0
        self._wall_seconds_base = 0.0
        self._fit_start_monotonic: Optional[float] = None
        self._step_window_uids: list = []
        self._step_mask_rng_sha256: Optional[str] = None
        self._last_update_rel_norms: Dict[str, float] = {}
        self._exposure_stop_reason_text: Optional[str] = None  # unmerged per-step valid tokens, all ranks unknown — used only for the cheap scalar check
        self.exited_paused = False
        self.milestone_exporter = milestone_exporter
        self._fresh_tokens_total = 0
        self._interval_grad_norms: list = []
        self._interval_clipped_steps = 0
        self._interval_skipped_steps = 0
        self._total_skipped_steps = 0
        os.makedirs(self.output_dir, exist_ok=True)

    def _prepare_batch(self, batch: Any) -> EEGBatch:
        if isinstance(batch, EEGBatch):
            patches = batch.patches
            coords = batch.coords
            valid = batch.valid
            reconstruct_mask = batch.reconstruct_mask
            patches2 = batch.patches2
            coords2 = batch.coords2
            subject_ids = batch.subject_ids
            stimulus = batch.stimulus
            stimulus_valid = batch.stimulus_valid
            target_patches = batch.target_patches
        elif isinstance(batch, Mapping):
            patches = batch["patches"]
            coords = batch["coords"]
            valid = batch.get("valid")
            reconstruct_mask = batch.get("reconstruct_mask")
            patches2 = batch.get("patches2")
            coords2 = batch.get("coords2")
            subject_ids = batch.get("subject_ids")
            stimulus = batch.get("stimulus")
            stimulus_valid = batch.get("stimulus_valid")
            target_patches = batch.get("target_patches")
        else:
            raise TypeError("batches must be EEGBatch objects or mappings")

        device = self.accelerator.device
        # Async host->device copies are only safe with pinned CUDA memory.
        # On MPS with unpinned CPU tensors, ``non_blocking=True`` lets Python
        # free/reuse the CPU buffer before Metal finishes the transfer,
        # corrupting ``coords``/``patches`` with NaN/garbage bytes.
        non_blocking = device.type == "cuda"
        patches = patches.to(device, non_blocking=non_blocking)
        coords = coords.to(device, non_blocking=non_blocking)
        if patches.dim() != 4:
            raise ValueError("patches must be (B, T_w, C, patch)")
        batch_size, times, channels, _ = patches.shape
        if tuple(coords.shape) != (batch_size, times, channels, 4):
            raise ValueError("coords must be (B, T_w, C, 4)")

        if valid is None:
            valid = torch.ones(
                batch_size, times, channels, dtype=torch.bool, device=device
            )
        else:
            valid = valid.to(device, non_blocking=non_blocking)
            if valid.shape == (batch_size, times * channels):
                valid = valid.reshape(batch_size, times, channels)
            elif tuple(valid.shape) != (batch_size, times, channels):
                raise ValueError("valid must be (B, T_w, C) or (B, T_w * C)")

        if patches2 is not None:
            patches2 = patches2.to(device, non_blocking=non_blocking)
        if coords2 is not None:
            coords2 = coords2.to(device, non_blocking=non_blocking)
        if subject_ids is not None:
            subject_ids = subject_ids.to(device, non_blocking=non_blocking)
        if stimulus is not None:
            stimulus = stimulus.to(device, non_blocking=non_blocking)
        if stimulus_valid is not None:
            stimulus_valid = stimulus_valid.to(device, non_blocking=non_blocking)
        if target_patches is not None:
            target_patches = target_patches.to(device, non_blocking=non_blocking)

        return EEGBatch(
            patches=patches,
            coords=coords,
            mask=torch.zeros_like(valid),
            valid=valid,
            reconstruct_mask=reconstruct_mask,
            patches2=patches2,
            coords2=coords2,
            subject_ids=subject_ids,
            stimulus=stimulus,
            stimulus_valid=stimulus_valid,
            target_patches=target_patches,
        )

    def _subject_alpha_at_step(self) -> float:
        if self.subject_warmup_steps <= 0:
            return self.subject_alpha
        progress = min(
            1.0, self.global_step / float(self.subject_warmup_steps)
        )
        return self.subject_alpha * progress

    def _apply_head_lr(self) -> None:
        if not self.group_lr_scales:
            return
        base = self.optimizer.param_groups[0]["lr"]
        for index, scale in self.group_lr_scales.items():
            if scale != 1.0 and index < len(self.optimizer.param_groups):
                self.optimizer.param_groups[index]["lr"] = base * scale

    def _clip_gradients(self) -> Optional[torch.Tensor]:
        if self.grad_clip <= 0:
            return None
        # DeepSpeed performs gradient clipping inside the engine according to
        # ``gradient_clipping`` in the DeepSpeed JSON config.
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            return None
        unwrapped = self.accelerator.unwrap_model(self.objective)
        parameters = [p for p in unwrapped.parameters() if p.requires_grad]
        if parameters:
            return self.accelerator.clip_grad_norm_(parameters, self.grad_clip)
        return None

    def _deepspeed_fp32_params(self, module) -> Optional[list]:
        """Reassemble fp32 master parameters under DeepSpeed ZeRO-1/2.

        Uses ``ema.gather_fp32_master_params``: all ranks agree on fast
        batched path vs official per-parameter fallback before any collective
        (a rank owning no local fragments still participates in the
        all-reduce).  Returns ``None`` only when no fp32 source was available;
        the caller fails closed unless bf16 fallback is explicitly allowed.
        """
        try:
            from deepspeed.utils import safe_get_full_fp32_param
        except ImportError:
            safe_get_full_fp32_param = None
        parameters = gather_fp32_master_params(
            module.parameters(),
            batched=self.batched_ema_gather,
            safe_get_full_fp32_param=safe_get_full_fp32_param,
            layout_cache=getattr(self, "_ema_gather_layout_cache", None),
            module_key=id(module),
        )
        if parameters is None and not self.allow_bf16_ema_fallback:
            raise RuntimeError(
                "DeepSpeed fp32 EMA master gather failed; refusing to "
                "silently update EMA from bf16 working parameters. Set "
                "trainer.optimization.allow_bf16_ema_fallback=true only if "
                "that precision loss is explicitly intended."
            )
        return parameters

    def _apply_schedule_revision(self) -> None:
        """Re-anchor scheduler + EMA momentum to a continuous cosine.

        Runs once, immediately after ``_load_state`` restores the old
        long-horizon scheduler state.  Without this the resumed cosine would
        reinstate the original ``decay_steps`` trajectory (``load_state``
        overwrites any freshly built shorter scheduler), so the LR would
        never reach ``final_ratio`` by the revised ``max_steps``.
        """
        cfg = self._schedule_revision_cfg
        if not cfg:
            return
        s0 = int(self.global_step)
        s1 = int(cfg["s1"])
        peak_lr = float(cfg["peak_lr"])
        final_ratio = float(cfg.get("final_ratio", 0.1))
        # Measured encoder LR at the resume instant: read it from the live
        # optimizer BEFORE rebuilding, since the continuous cosine anchors
        # here.  Group 0 is the encoder decay group.
        # Prefer an explicitly pinned lr0 from config (deterministic,
        # independent of restore-ordering); fall back to the live
        # optimizer group lr, which round-trips through the checkpoint.
        lr0 = float(cfg.get("lr0", self.optimizer.param_groups[0]["lr"]))
        rev = ScheduleRevision(
            s0=s0, s1=s1, lr0=lr0, peak_lr=peak_lr, final_ratio=final_ratio
        )
        new_scheduler = build_revision_scheduler(self.optimizer, rev, start_epoch=s0)
        rebound = rebind_scheduler_refs(self, new_scheduler)

        # EMA momentum: re-anchor continuous with the same s0/s1.  Capture
        # the momentum the ORIGINAL schedule would use at s0 so the revision
        # starts exactly where the trajectory left off.
        unwrapped = self.accelerator.unwrap_model(self.objective)
        ema = getattr(unwrapped, "target", None)
        if ema is not None and hasattr(ema, "momentum_at"):
            # m0 must come from the ORIGINAL long-horizon progress
            # (step/orig_total_steps), not the revised max_steps — the
            # whole point is to anchor where the original trajectory was.
            orig_total = int(cfg.get("orig_total_steps", self.max_steps))
            m0 = float(ema.momentum_at(s0, orig_total))
            final_m = float(getattr(ema, "final_momentum", cfg.get("final_momentum", 0.9999)))
            self._revision_momentum = RevisionMomentum(rev, m0, final_m)
            revision_mom = self._revision_momentum
            # Route every subsequent EMA update through the revised
            # continuous momentum.  The stock momentum_at(step, total)
            # would jump because progress=step/total uses the shortened
            # total; binding the instance method keeps objective/ema
            # call sites untouched.  Re-applied on every resume, so the
            # behavior is reproducible across kill/resume cycles.
            def _revised_momentum_at(step, total_steps=None, _rm=revision_mom):
                if step is None:
                    return _rm.m0
                return _rm.momentum_at(int(step))
            ema.momentum_at = _revised_momentum_at

        if self.verbose:
            print(
                f"[schedule_revision] anchored cosine ({s0}, {lr0:.6e}) -> "
                f"({s1}, {rev.lr1:.6e}); rebound={sorted(rebound)}; "
                f"ema_m0={getattr(self._revision_momentum, 'm0', None)}",
                flush=True,
            )

    def _update_ema(self) -> float:
        unwrapped = self.accelerator.unwrap_model(self.objective)
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            trunk_params = self._deepspeed_fp32_params(unwrapped.trunk)
            proj_params = (
                self._deepspeed_fp32_params(unwrapped.projection)
                if unwrapped.projection is not None
                else None
            )
            if trunk_params is not None:
                return unwrapped.update_ema(
                    params=trunk_params,
                    projection_params=proj_params,
                    step=self.global_step,
                    total_steps=self.max_steps,
                )
        return unwrapped.update_ema(
            step=self.global_step, total_steps=self.max_steps
        )

    def _log(self, out: Dict[str, torch.Tensor]) -> None:
        depth_names = tuple(sorted(k for k in out.keys() if k.startswith("jepa_loss_depth_")))
        names = (
            "loss",
            "jepa_loss",
            "stem_iso_loss",
            "jepa_loss_orig",
            "jepa_loss_guard",
            "jepa_loss_long",
            "mask_tokens_orig",
            "mask_tokens_guard",
            "mask_tokens_long",
            "vicreg_loss",
            "sigreg_loss",
            "sadl_loss",
            "visible_loss",
            "cfm_loss",
            "mae_loss",
            "dict_loss",
            "quantile_loss",
            "fft_loss",
            "summary_loss",
            "stimulus_loss",
            "contrastive_loss",
            "subject_loss",
        ) + depth_names
        diag_names = (
            "repr_std_mean",
            "repr_std_min",
            "repr_eff_rank",
            "online_target_cos",
            "teacher_std_mean",
            "teacher_std_min",
            "student_feature_norm",
            "teacher_feature_norm",
            "mean_pairwise_cosine",
            "temporal_centered_std",
            "temporal_variance",
            "channel_wise_variance",
            "stem_e_iso",
            "stem_pr",
            "stem_top1_energy",
            "stem_dc_share",
            "stem_mu_share",
            "stem_beta_share",
            "stem_edge_share",
            "stem_dc_gate",
            "stem_linear_rms",
            "stem_conv_rms",
            "stem_spectral_rms",
            "sadl_demand",
            "sadl_raw_demand",
            "sadl_calibrated_demand",
            "sadl_supply",
            "sadl_active_fraction",
        ) + CAPACITY_DIAGNOSTIC_KEYS
        all_names = names + diag_names
        values = torch.tensor(
            [
                float(out[name].detach()) if name in out else 0.0
                for name in all_names
            ],
            device=self.accelerator.device,
        )
        values = self.accelerator.reduce(values, reduction="mean")
        payload = {
            name: float(value) for name, value in zip(all_names, values)
        }
        # Global throughput: sum valid/padded tokens across ranks over the
        # wall-clock interval.  samples/tokens_per_sec above stay rank-local.
        counts = torch.tensor(
            [self._interval_tokens, self._interval_padded_tokens, self._interval_target_tokens],
            dtype=torch.int64,
            device=self.accelerator.device,
        )
        counts = self.accelerator.reduce(counts, reduction="sum")
        global_valid, global_padded, global_target = float(counts[0]), float(counts[1]), float(counts[2])
        eff_target_total = self._flush_effective_target_tokens()
        wall_total = self._wall_seconds_total()
        gpu_hours_total = (wall_total * float(max(self.accelerator.num_processes, 1))) / 3600.0
        self.last_diagnostics = {
            name: payload[name] for name in diag_names
        }
        now = time.perf_counter()
        dt = max(now - self._interval_start, 1e-6)
        n_gn = len(self._interval_grad_norms)
        gn_mean = sum(self._interval_grad_norms) / n_gn if n_gn else 0.0
        gn_max = max(self._interval_grad_norms) if n_gn else 0.0
        clip_ratio = float(self._interval_clipped_steps) / n_gn if n_gn else 0.0
        skipped_interval = int(self._interval_skipped_steps)
        s_fracs = getattr(self.masker, "last_mode_sample_fractions", (1.0, 0.0, 0.0))
        t_fracs = getattr(self.masker, "last_mode_target_fractions", (1.0, 0.0, 0.0))
        steps_in_interval = max(n_gn, 1)
        self._last_global_target_tok_per_step = global_target / float(steps_in_interval)
        payload.update(
            {
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "mask_ratio": self.last_ratios[0],
                "channel_ratio": self.last_ratios[1],
                "actual_mask_ratio": float(
                    getattr(self.masker, "last_actual_mask_ratio", 0.0)
                ),
                "actual_jepa_target_ratio": float(
                    getattr(self.masker, "last_actual_jepa_target_ratio", 0.0)
                ),
                "visible_ratio": float(
                    getattr(self.masker, "last_visible_ratio", 0.0)
                ),
                "guard_fallback_ratio": float(
                    getattr(self.masker, "last_guard_fallback_ratio", 0.0)
                ),
                "mask/mode_sample_frac_orig": float(s_fracs[0]),
                "mask/mode_sample_frac_guard": float(s_fracs[1]),
                "mask/mode_sample_frac_long": float(s_fracs[2]),
                "mask/mode_target_frac_orig": float(t_fracs[0]),
                "mask/mode_target_frac_guard": float(t_fracs[1]),
                "mask/mode_target_frac_long": float(t_fracs[2]),
                "mask/effective_target_tokens": float(
                    getattr(self.masker, "last_effective_target_tokens", 0)
                ),
                "mask/guard_fallback_rate": float(
                    getattr(self.masker, "last_guard_fallback_ratio", 0.0)
                ),
                "mask/guard_min_context_dist_min": float(
                    getattr(self.masker, "last_guard_min_context_dist_min", 0.0)
                ),
                "mask/guard_min_context_dist_mean": float(
                    getattr(self.masker, "last_guard_min_context_dist_mean", 0.0)
                ),
                "fully_masked_time_ratio": float(
                    getattr(self.masker, "last_fully_masked_time_ratio", 0.0)
                ),
                "ema_momentum": self.last_momentum,
                "epoch": float(self.epoch),
                "optim/grad_norm_pre_clip": gn_mean,
                "optim/grad_norm_max": gn_max,
                "optim/clip_ratio": clip_ratio,
                "optim/skipped_steps_interval": float(skipped_interval),
                "optim/skipped_steps_total": float(self._total_skipped_steps),
                "samples_per_sec": float(self._interval_samples) / dt,
                "tokens_per_sec": float(self._interval_tokens) / dt,
                "performance/local_valid_tokens_per_sec": float(
                    self._interval_tokens
                ) / dt,
                "performance/global_valid_tokens_per_sec": global_valid / dt,
                "performance/global_padded_tokens_per_sec": global_padded / dt,
                "performance/global_target_tokens_per_sec": global_target / dt,
                "performance/effective_target_tokens_per_step": self._last_global_target_tok_per_step,
                "performance/wall_seconds_total": wall_total,
                "performance/gpu_hours_total": gpu_hours_total,
                "exposure/effective_target_tokens_total": float(eff_target_total),
                "performance/loader_wait_seconds": self._interval_loader_wait,
                "performance/step_seconds_p50": (
                    sorted(self._interval_step_times)[len(self._interval_step_times) // 2]
                    if self._interval_step_times else 0.0
                ),
                "performance/step_seconds_p95": (
                    sorted(self._interval_step_times)[
                        min(len(self._interval_step_times) - 1,
                            int(len(self._interval_step_times) * 0.95))
                    ]
                    if self._interval_step_times else 0.0
                ),
                "performance/padding_efficiency": (
                    global_valid / max(global_padded, 1.0)
                ),
            }
        )
        for gidx, pg in enumerate(self.optimizer.param_groups):
            gname = self.group_names.get(gidx, f"group_{gidx}")
            glr = float(pg["lr"])
            gwd = float(pg.get("weight_decay", 0.0))
            payload[f"lr/{gname}"] = glr
            payload[f"optim/eff_wd_{gname}"] = glr * gwd
        for gname, uval in self._last_update_rel_norms.items():
            payload[f"optim/update_rel_norm_{gname}"] = float(uval)
        self._interval_samples = 0
        self._interval_tokens = 0
        self._interval_padded_tokens = 0
        self._interval_target_tokens = 0
        self._interval_step_times = []
        self._interval_loader_wait = 0.0
        self._interval_grad_norms = []
        self._interval_clipped_steps = 0
        self._interval_skipped_steps = 0
        self._interval_start = now
        is_growing = self.stream_consumer is not None and self.stream_consumer.growing
        if is_growing or self.milestone_exporter is not None:
            self._logged_tokens += int(global_valid)
            fresh = self._first_exposure_tokens()
            self._fresh_tokens_total += int(fresh)
            if is_growing:
                self.stream_consumer.publish_consumption(
                    self._logged_tokens, global_valid / dt, self.global_step, fresh_rate=fresh / dt,
                )
        payload["exposure/valid_tokens_total"] = float(self._logged_tokens)
        payload["exposure/fresh_valid_tokens_total"] = float(self._fresh_tokens_total)
        if self.stream_consumer is not None:
            self._stream_log_metrics(payload)
        self.accelerator.log(payload, step=self.global_step)
        if self.verbose and self.accelerator.is_main_process:
            print(
                f"[step {self.global_step}/{self.max_steps}] "
                f"loss={payload['loss']:.4f} jepa={payload['jepa_loss']:.4f} "
                f"vicreg={payload['vicreg_loss']:.4f} sigreg={payload['sigreg_loss']:.4f} "
                f"eff_rank={payload['repr_eff_rank']:.1f} std_min={payload['repr_std_min']:.3f} "
                f"gn={gn_mean:.3f} skip={skipped_interval} tok/s={payload['tokens_per_sec']:.0f}",
                flush=True,
            )

    def evaluate(
        self, val_dataloader, max_batches: Optional[int] = None
    ) -> Dict[str, float]:
        """Run deterministic validation with an isolated eval RNG."""
        limit = self.eval_max_batches if max_batches is None else int(max_batches)
        if limit < 1:
            raise ValueError("max_batches must be >= 1")
        eval_names = [
            "loss",
            "jepa_loss",
            "vicreg_loss",
            "sigreg_loss",
            "repr_std_mean",
            "repr_std_min",
            "repr_eff_rank",
            "online_target_cos",
            "teacher_std_mean",
            "teacher_std_min",
            "student_feature_norm",
            "teacher_feature_norm",
            "mean_pairwise_cosine",
            "temporal_centered_std",
            "temporal_variance",
            "channel_wise_variance",
            *CAPACITY_DIAGNOSTIC_KEYS,
        ]
        eval_gen = torch.Generator(device=self.accelerator.device).manual_seed(
            self.seed + 9999 + self.accelerator.process_index
        )
        mask_ratio, channel_ratio = self.schedule.at(
            self.global_step, self.max_steps
        )
        was_training = self.objective.training
        self.objective.eval()

        totals: Optional[torch.Tensor] = None
        batches_run = 0
        with torch.no_grad():
            for batch in val_dataloader:
                if batches_run >= limit:
                    break
                batch = self._prepare_batch(batch)
                batch.mask = self.masker(
                    batch.valid,
                    mask_ratio,
                    channel_ratio,
                    generator=eval_gen,
                    coords=batch.coords,
                )
                batch.jepa_mask = getattr(self.masker, "last_jepa_mask", None)
                batch.mask_modes = getattr(self.masker, "last_mask_modes", None)
                reconstruction = getattr(
                    self.masker, "last_reconstruct_mask", None
                )
                batch.reconstruct_mask = (
                    reconstruction
                    if reconstruction is not None
                    else batch.mask
                )
                if self.autocast_dtype is None:
                    out = self.objective(
                        batch,
                        step=self.global_step,
                        total_steps=self.max_steps,
                        subject_alpha=self._subject_alpha_at_step(),
                    )
                else:
                    with torch.autocast(
                        device_type=self.accelerator.device.type,
                        dtype=self.autocast_dtype,
                    ):
                        out = self.objective(
                            batch,
                            step=self.global_step,
                            total_steps=self.max_steps,
                            subject_alpha=self._subject_alpha_at_step(),
                        )
                if totals is None:
                    depth_names = sorted(k for k in out.keys() if k.startswith("jepa_loss_depth_"))
                    eval_names.extend(depth_names)
                    totals = torch.zeros(len(eval_names), device=self.accelerator.device)
                for i, name in enumerate(eval_names):
                    if name in out:
                        totals[i] += float(out[name].detach())
                batches_run += 1

        if was_training:
            self.objective.train()
        if batches_run == 0 or totals is None:
            return {}
        means = self.accelerator.reduce(
            totals / float(batches_run), reduction="mean"
        )
        metrics = {
            f"val/{name}": float(val) for name, val in zip(eval_names, means)
        }
        self.last_eval_metrics = metrics
        self.accelerator.log(metrics, step=self.global_step)
        return metrics

    def _timed_iter(self, loader):
        """Yield batches while accumulating loader-fetch stall time."""
        iterator = iter(loader)
        start = time.perf_counter()
        for batch in iterator:
            wait = time.perf_counter() - start
            self._data_wait_seconds += wait
            self._interval_loader_wait += wait
            yield batch
            start = time.perf_counter()

    def _merge_exposure(self) -> Dict[str, Any]:
        """Merge integer histograms on every rank without pickling rank replicas."""
        from .exposure import reduce_fragment

        frag = self._exposure_tracker.fragment()
        frag["data_wait_seconds"] = self._data_wait_seconds
        self._data_wait_seconds = 0.0
        self._exposure_window_sum = 0
        if self.accelerator.num_processes > 1:
            reduce_fragment(frag, self.accelerator.device)
        fragments = [frag]
        self._exposure = merge_fragments(self._exposure, fragments)
        return summarize(self._exposure)

    def _exposure_stop_reason(self, summary: Dict[str, Any]) -> Optional[str]:
        if self.exposure_max_valid_tokens and summary["valid_tokens"] >= self.exposure_max_valid_tokens:
            return (
                f"valid token budget reached: {summary['valid_tokens']} "
                f">= {self.exposure_max_valid_tokens}"
            )
        if self.exposure_max_subject_exposure and summary["max_subject_exposure"] > self.exposure_max_subject_exposure:
            return (
                f"subject exposure cap exceeded: {summary['max_subject_exposure']} "
                f"> {self.exposure_max_subject_exposure}"
            )
        if self.exposure_max_window_exposure and summary["max_window_exposure"] > self.exposure_max_window_exposure:
            return (
                f"window exposure cap exceeded: {summary['max_window_exposure']} "
                f"> {self.exposure_max_window_exposure}"
            )
        return None

    def _check_exposure_stops(self) -> bool:
        """Cheap scalar token-budget check + periodic full merge.

        Called after every optimizer step.  The full histogram merge only
        happens every ``exposure_check_interval`` steps or at merge points
        (cycle end, checkpoint save), so per-step cost is an int compare.
        """
        consumer = self.stream_consumer
        token_limit = consumer.max_cycle_tokens if consumer is not None else None
        if not (
            token_limit
            or self.exposure_max_valid_tokens
            or self.exposure_max_subject_exposure
            or self.exposure_max_window_exposure
        ):
            return False
        base_tokens = int(self._exposure.get("valid_tokens", 0))
        if self.accelerator.num_processes > 1:
            import torch as _torch
            local = _torch.tensor(
                [self._exposure_window_sum], device=self.accelerator.device, dtype=_torch.long
            )
            import accelerate.utils as _au
            pending = int(_au.gather(local).sum().item())
        else:
            pending = self._exposure_window_sum
        total_tokens = base_tokens + pending
        cycle_due = bool(
            token_limit and total_tokens - self._cycle_state["cycle_start_tokens"] >= token_limit
        )
        scalar_due = (
            self.exposure_max_valid_tokens
            and total_tokens >= self.exposure_max_valid_tokens
        )
        histogram_due = (
            self.exposure_max_subject_exposure or self.exposure_max_window_exposure
        ) and self._exposure_since_check >= self.exposure_check_interval
        self._exposure_since_check += 1
        if not (scalar_due or histogram_due):
            return cycle_due
        summary = self._merge_exposure()
        self._exposure_window_sum = 0
        self._exposure_since_check = 0
        reason = self._exposure_stop_reason(summary)
        if reason is None:
            return cycle_due
        # Exposure budget is a terminal stop, not a crash: checkpoint on
        # every rank first, then leave the loop cleanly like EOF does.
        self._save_state()
        if self.accelerator.num_processes > 1:
            self.accelerator.wait_for_everyone()
        # The batch loop has no natural terminal hook at this point, so the
        # stop rides a flag: the loop unwinds at the next iteration head and
        # fit() exits after its epilogue.  Checkpoint is already saved, on
        # every rank — the exposure record survives the halt.
        self._exposure_stop_reason_text = reason
        return True

    def _preempt_if_requested(self) -> bool:
        """Commit all ranks at an accumulation boundary before yielding devices."""
        if self.stop_request_path is None:
            return False
        requested = checkpoint._main(
            self.accelerator, lambda: os.path.isfile(self.stop_request_path)
        )
        if not requested:
            return False
        self._fresh_tokens_total += int(self._first_exposure_tokens())
        self._save_state()
        if self.accelerator.num_processes > 1:
            self.accelerator.wait_for_everyone()

        def acknowledge():
            path = os.path.join(self.output_dir, "preempted.json")
            payload = {
                "state": "preempted",
                "step": int(self.global_step),
                "checkpoint": os.path.realpath(
                    os.path.join(self.output_dir, "latest_checkpoint")
                ),
                "config_fingerprint": self.config_fingerprint,
            }
            with open(path + ".tmp", "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
            os.replace(path + ".tmp", path)

        checkpoint._main(self.accelerator, acknowledge)
        self.exited_preempted = True
        return True

    def _stop_after_step_if_due(self) -> bool:
        if self.stop_after_step is None or self.global_step < self.stop_after_step:
            return False
        self._fresh_tokens_total += int(self._first_exposure_tokens())
        self._save_state()
        if self.accelerator.num_processes > 1:
            self.accelerator.wait_for_everyone()

        def acknowledge():
            path = os.path.join(self.output_dir, "preempted.json")
            payload = {
                "state": "preempted",
                "reason": "stop_after_step",
                "step": int(self.global_step),
                "checkpoint": os.path.realpath(
                    os.path.join(self.output_dir, "latest_checkpoint")
                ),
                "config_fingerprint": self.config_fingerprint,
            }
            with open(path + ".tmp", "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True)
            os.replace(path + ".tmp", path)

        checkpoint._main(self.accelerator, acknowledge)
        self.exited_preempted = True
        return True

    def _key_schedule_steps(self) -> set:
        w = max(0, self.warmup_steps_hint)
        steps = {1, max(1, self.max_steps // 2), self.max_steps}
        if w > 0:
            steps.add(max(1, w // 2))
            steps.add(w)
        if self._resumed_from_step is not None:
            steps.add(self._resumed_from_step + 1)
        return steps

    def _should_capture_update_norm(self, next_step: int) -> bool:
        if not self.step_telemetry:
            return False
        if next_step in self._key_schedule_steps():
            return True
        return self.update_norm_interval > 0 and next_step % self.update_norm_interval == 0

    def _snapshot_fp32_by_group(self) -> Optional[Dict[str, list]]:
        """Collect FP32 parameter tensors grouped by semantic optimizer group.

        All ranks MUST call this together under DeepSpeed ZeRO-2. Only rank 0
        keeps CPU clones so memory stays bounded.
        """
        unwrapped = self.accelerator.unwrap_model(self.objective)
        trunk_params = None
        pred_params = None
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            try:
                trunk_params = self._deepspeed_fp32_params(unwrapped.trunk)
                pred_params = self._deepspeed_fp32_params(unwrapped.predictors)
            except RuntimeError:
                if self.global_step > 0:
                    raise
                return None
        if not self.accelerator.is_main_process:
            return None
        id_to_fp32: Dict[int, torch.Tensor] = {}
        if trunk_params is not None:
            for p_live, p_fp32 in zip(unwrapped.trunk.parameters(), trunk_params):
                id_to_fp32[id(p_live)] = p_fp32.detach().float().cpu().clone()
        if pred_params is not None:
            for p_live, p_fp32 in zip(unwrapped.predictors.parameters(), pred_params):
                id_to_fp32[id(p_live)] = p_fp32.detach().float().cpu().clone()
        grouped: Dict[str, list] = {}
        for gidx, pg in enumerate(self.optimizer.param_groups):
            gname = self.group_names.get(gidx, f"group_{gidx}")
            tensors = []
            for p in pg["params"]:
                if p.requires_grad:
                    t = id_to_fp32.get(id(p))
                    if t is None:
                        t = p.detach().float().cpu().clone()
                    tensors.append(t)
            grouped[gname] = tensors
        return grouped

    @staticmethod
    def _compute_update_rel_norms(
        pre_snap: Optional[Dict[str, list]],
        post_snap: Optional[Dict[str, list]],
    ) -> Dict[str, float]:
        if pre_snap is None or post_snap is None:
            return {}
        out: Dict[str, float] = {}
        for gname, pre_list in pre_snap.items():
            post_list = post_snap.get(gname, [])
            if len(pre_list) != len(post_list) or not pre_list:
                continue
            sq_diff = 0.0
            sq_base = 0.0
            for a, b in zip(pre_list, post_list):
                diff = b - a
                sq_diff += float(diff.pow(2).sum().item())
                sq_base += float(a.pow(2).sum().item())
            out[gname] = (sq_diff ** 0.5) / ((sq_base ** 0.5) + 1e-12)
        return out

    def _write_step_telemetry(
        self,
        out: Dict[str, torch.Tensor],
        *,
        batch: EEGBatch,
        lrs_for_step: Dict[str, float],
        eff_wd_for_step: Dict[str, float],
        update_rel_norms: Dict[str, float],
    ) -> None:
        if not self.step_telemetry or not self.accelerator.is_main_process:
            return
        should_write = (
            self.step_telemetry_every_step
            or self.global_step in self._key_schedule_steps()
            or self.global_step % self.log_interval == 0
            or bool(update_rel_norms)
        )
        if not should_write:
            return
        import hashlib

        uids_blob = ",".join(str(int(u)) for u in self._step_window_uids).encode("ascii")
        uids_sha = hashlib.sha256(uids_blob).hexdigest()
        s_fracs = getattr(self.masker, "last_mode_sample_fractions", (1.0, 0.0, 0.0))
        t_fracs = getattr(self.masker, "last_mode_target_fractions", (1.0, 0.0, 0.0))
        wall_total = self._wall_seconds_total()
        world = max(int(self.accelerator.num_processes), 1)
        mb_eff_tgt = int(getattr(self.masker, "last_effective_target_tokens", 0))
        rec = {
            "step": int(self.global_step),
            "epoch": int(self.epoch),
            "epoch_step": int(self.epoch_step),
            "first_window_uids": [int(u) for u in self._step_window_uids[:8]],
            "step_window_uids_sha256": uids_sha,
            "mask_rng_sha256": self._step_mask_rng_sha256,
            "ema_momentum": float(self.last_momentum),
            "valid_tokens": int(max(int(self._exposure.get("valid_tokens", 0)), int(self._logged_tokens))),
            "fresh_valid_tokens": int(self._fresh_tokens_total),
            "global_effective_target_tokens_total": int(self._total_effective_target_tokens),
            "global_effective_target_tokens_per_step_interval": float(self._last_global_target_tok_per_step),
            "wall_seconds_total": float(wall_total),
            "gpu_hours_total": float((wall_total * float(world)) / 3600.0),
            "loss": float(out["loss"].detach().item()),
            "jepa_loss": float(out["jepa_loss"].detach().item()),
            "sigreg_loss": float(out["sigreg_loss"].detach().item()),
            "jepa_loss_orig": float(out["jepa_loss_orig"].detach().item()) if "jepa_loss_orig" in out else 0.0,
            "jepa_loss_guard": float(out["jepa_loss_guard"].detach().item()) if "jepa_loss_guard" in out else 0.0,
            "jepa_loss_long": float(out["jepa_loss_long"].detach().item()) if "jepa_loss_long" in out else 0.0,
            "lr_by_group": lrs_for_step,
            "eff_wd_by_group": eff_wd_for_step,
            "update_rel_norm_by_group": update_rel_norms,
            "branch_rms": {
                k: float(out[k].detach().item())
                for k in ("stem_linear_rms", "stem_conv_rms", "stem_spectral_rms")
                if k in out
            },
            "mask_metrics": {
                "mode_sample_frac": [float(x) for x in s_fracs],
                "mode_target_frac": [float(x) for x in t_fracs],
                "effective_target_tokens": mb_eff_tgt,
                "rank0_last_microbatch_effective_target_tokens": mb_eff_tgt,
                "rank0_step_effective_target_tokens": int(self._step_target_tokens),
                "global_step_effective_target_tokens_interval_mean": float(self._last_global_target_tok_per_step),
                "guard_fallback_rate": float(getattr(self.masker, "last_guard_fallback_ratio", 0.0)),
                "guard_has_rows": bool(getattr(self.masker, "last_guard_has_rows", False)),
                "guard_min_context_dist_min": float(getattr(self.masker, "last_guard_min_context_dist_min", 0.0)),
                "guard_min_context_dist_mean": float(getattr(self.masker, "last_guard_min_context_dist_mean", 0.0)),
            },
        }
        from .scout_model import ScoutConfig

        objective = self.accelerator.unwrap_model(self.objective)
        config = getattr(objective.trunk, "config", None)
        if isinstance(config, ScoutConfig):
            from .scout_context import context_report

            rec["rank0_last_microbatch_context"] = context_report(
                batch.valid.cpu(), batch.mask.cpu(),
                None if batch.jepa_mask is None else batch.jepa_mask.cpu(),
                config.layer_types, kernel_size=config.temporal_conv_kernel,
                depths=objective.depths,
                mask_modes=None if batch.mask_modes is None else batch.mask_modes.cpu(),
            )
        path = os.path.join(self.output_dir, "step_telemetry.jsonl")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    def _flush_effective_target_tokens(self) -> int:
        if self.accelerator.num_processes > 1:
            t = torch.tensor(
                [int(self._unflushed_target_tokens)],
                dtype=torch.int64,
                device=self.accelerator.device,
            )
            t = self.accelerator.reduce(t, reduction="sum")
            self._total_effective_target_tokens += int(t[0].item())
        else:
            self._total_effective_target_tokens += int(self._unflushed_target_tokens)
        self._unflushed_target_tokens = 0
        return int(self._total_effective_target_tokens)

    def _wall_seconds_total(self) -> float:
        if self._fit_start_monotonic is None:
            return float(self._wall_seconds_base)
        return float(self._wall_seconds_base) + max(0.0, time.monotonic() - self._fit_start_monotonic)

    def _write_paused_for_data(self) -> None:
        consumer = self.stream_consumer
        payload = {
            "state": "paused_for_data",
            "generation": int(consumer.generation),
            "step": int(self.global_step),
        }
        path = os.path.join(self.output_dir, "paused_for_data.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
        os.replace(tmp, path)

    def _clear_paused_for_data(self) -> None:
        path = os.path.join(self.output_dir, "paused_for_data.json")
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    def _first_exposure_tokens(self) -> int:
        """Deduplicate actual draws across ranks, intervals and checkpoint resumes.

        Generation of birth is not freshness: a replay can draw a previously
        unseen window, and a new generation can repeat a window in one batch.
        """
        draws = self._interval_draws
        if self.accelerator.num_processes > 1:
            pairs = torch.tensor(list(draws.items()), dtype=torch.int64,
                                 device=self.accelerator.device).reshape(-1, 2)
            pairs = self.accelerator.pad_across_processes(pairs, dim=0, pad_index=-1)
            draws = dict(self.accelerator.gather(pairs).cpu().tolist())
            draws.pop(-1, None)
        base = self._logged_base
        seen = self._logged_windows
        fresh = sum(tokens for uid, tokens in draws.items()
                    if uid not in seen and (uid >= len(base) or not base[uid]))
        # A merge replaces the histogram, never mutates it. Compare against
        # the previous interval's baseline even if a save happened mid-log.
        self._logged_base = self._exposure.get("window_counts", ())
        if base is not self._logged_base:
            seen.clear()
        seen.update(draws)
        self._interval_draws.clear()
        return fresh

    def _stream_log_metrics(self, payload: Dict[str, Any]) -> None:
        consumer = self.stream_consumer
        if consumer is None or not hasattr(consumer, "status_snapshot"):
            return
        snap = consumer.status_snapshot()
        for key, value in snap.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                name = str(key)
                if "/" not in name:
                    name = f"stream/{name}"
                payload[name] = float(value)
        limit = getattr(self, "exposure_max_valid_tokens", 0)
        rate = float(payload.get("performance/global_valid_tokens_per_sec", 0.0) or 0.0)
        if limit:
            current = self._logged_tokens if consumer.growing else (
                int(self._exposure.get("valid_tokens", 0)) + int(self._exposure_window_sum)
            )
            remaining_tokens = max(0, int(limit) - current)
            payload["stream/exposure_remaining_tokens"] = float(remaining_tokens)
            if rate > 0:
                payload["stream/estimated_remaining_seconds"] = remaining_tokens / rate
        if "stream/estimated_remaining_seconds" not in payload and self.max_steps > 0:
            p50 = float(payload.get("performance/step_seconds_p50", 0.0) or 0.0)
            remaining_steps = max(0, int(self.max_steps) - int(self.global_step))
            payload["stream/remaining_steps"] = float(remaining_steps)
            if p50 > 0:
                payload["stream/estimated_remaining_seconds"] = remaining_steps * p50

    def _stream_cycle_end(self) -> bool:
        """Advance the streaming consumer one cycle; True if the loader changed.

        Rank-0-decides + broadcast (P0-5): only the cache-managing rank runs
        the starvation state machine — including any bounded starvation wait —
        and the decision is broadcast so every rank applies the identical
        transition.  The pre-P0-5 design had non-managing ranks inferring
        state after a barrier, which deadlocked whenever the managing rank
        raised inside cycle_end and could not propagate eof/error at all.

        Terminal handling: on eof/stop/error the checkpoint is saved BEFORE
        the train loop is interrupted — the whole point of a bounded,
        stateful stream is that the exposure record survives the halt.
        """
        consumer = self.stream_consumer
        decision = consumer.synchronized_decision(self.global_step)
        changed = consumer.apply_cycle_decision(decision, self.global_step)

        if decision["action"] == "paused_for_data":
            # Clean non-terminal pause: checkpoint on every rank, then the
            # main process writes the marker the supervisor watches.
            self._save_state()
            if self.accelerator.num_processes > 1:
                self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                self._write_paused_for_data()
            self.exited_paused = True
            raise StreamPausedForData(
                decision.get("reason") or "growing stream idle: paused for data"
            )
        if decision["action"] in ("eof", "stop", "error"):
            # Checkpoint BEFORE interrupting the loop, on EVERY rank —
            # accelerator.save_state is collective, so guarding it behind
            # is_main_process would deadlock or corrupt the save.  eof ends
            # training cleanly; stop/error propagate as the honest halt.
            self._save_state()
            if self.accelerator.num_processes > 1:
                self.accelerator.wait_for_everyone()
            if decision["action"] == "eof":
                raise StreamEOF(
                    f"stream finished at generation {consumer.generation}: "
                    "corpus fully consumed, final checkpoint saved"
                )
            raise GenerationStarvationError(
                decision.get("reason")
                or f"stream terminal state: {decision['action']}"
            )
        return changed

    def _begin_cycle(self, state: Optional[dict] = None) -> bool:
        """Freeze the plan inputs until the next boundary, even across saves."""
        consumer = self.stream_consumer
        tokens = int(self._exposure.get("valid_tokens", 0))
        if state and state.get("stream_state", {}).get("generation") != consumer.generation:
            state = None
        self._cycle_state = {
            "cycle_start_step": (state or {}).get("cycle_start_step", self.global_step),
            "cycle_start_tokens": (state or {}).get("cycle_start_tokens", tokens),
        }
        consumer.configure_sampling(self._exposure, resuming=state is not None)
        return bool(
            ((state or {}).get("stream_state", {}).get("paused_for_data")
             and state["stream_state"]["generation"] == consumer.generation)
            or
            (consumer.max_cycle_steps and
             self.global_step - self._cycle_state["cycle_start_step"] >= consumer.max_cycle_steps)
            or (consumer.max_cycle_tokens and
                tokens - self._cycle_state["cycle_start_tokens"] >= consumer.max_cycle_tokens)
        )

    def _save_state(self) -> None:
        # Fold outstanding per-rank exposure fragments into the cumulative
        # record BEFORE anything reads it — the checkpoint must carry exact
        # exposure, and the merge is collective so every rank participates.
        exposure_summary = self._merge_exposure()
        eff_target_total = self._flush_effective_target_tokens()
        wall_total = self._wall_seconds_total()
        state = dict(step=self.global_step, micro_step=self.micro_step, epoch=self.epoch,
                     epoch_step=self.epoch_step, mask_ratio=self.last_ratios[0],
                     channel_ratio=self.last_ratios[1], ema_momentum=self.last_momentum,
                     config_fingerprint=self.config_fingerprint, exposure=exposure_summary,
                     fresh_tokens_total=int(self._fresh_tokens_total),
                     effective_target_tokens_total=int(eff_target_total),
                     wall_seconds_total=float(wall_total),
                     total_skipped_steps=int(self._total_skipped_steps))
        if self.milestone_exporter is not None:
            state["milestone_state"] = self.milestone_exporter.state_dict()
        state.update(getattr(self, "_cycle_state", {}))
        if self.stream_consumer is not None:
            self.stream_consumer.step_offset = self.epoch_step
            self.stream_consumer.cycle = self.epoch
            state["stream_state"] = self.stream_consumer.state_dict()
            mix = self.stream_consumer.token_mix_summary(self._exposure)
            if mix is not None:
                exposure_summary["snapshot_token_mix"] = mix
        checkpoint.publish(self, state)

    def _load_state(self, root=None) -> Optional[dict]:
        if root is None:
            root = checkpoint.resolve(self.output_dir, self.accelerator)
        if root is None:
            return None
        state = json.loads((root / "trainer_state.json").read_text())
        saved = dict(state["contract"])
        current = checkpoint.contract(self, verify=True)
        if (self.stream_consumer is not None and saved.get("campaign")
                and saved["campaign"] == current.get("campaign")
                and current["generation"] > saved["generation"]):
            # The consumer enforces explicit generation-jump policy. Comparing
            # different snapshots for equality would disable that policy.
            for key in ("membership", "generation"):
                saved.pop(key)
                current.pop(key)
        if current != saved and not self.resume_ignore_fingerprint:
            raise StreamFingerprintError("checkpoint corpus or distributed geometry fingerprint mismatch")
        saved_fp = state.get("config_fingerprint")
        if (
            self.config_fingerprint is not None
            and saved_fp is not None
            and saved_fp != self.config_fingerprint
            and not self.resume_ignore_fingerprint
        ):
            raise StreamFingerprintError(
                "checkpoint config fingerprint mismatch: the data/model/stream "
                "configuration or seed changed since this checkpoint was written "
                f"(checkpoint {saved_fp[:12]}, current {self.config_fingerprint[:12]}). "
                "Resuming would silently continue a different experiment; start a "
                "fresh output_dir or deliberately override with "
                "trainer.resume_ignore_fingerprint."
            )
        self._exposure = load_sidecar(str(root / "exposure_state.npz"))
        self._logged_windows.clear()
        self._interval_draws.clear()
        self._logged_base = self._exposure.get("window_counts", ())
        self._logged_tokens = int(self._exposure.get("valid_tokens", 0))
        if self._schedule_revision_cfg:
            # A revision checkpoint's scheduler.bin holds the flat LambdaLR
            # saved after a previous revision rebuild — but ``prepare`` has
            # freshly constructed a SequentialLR, and torch>=2.6's strict
            # SequentialLR.load_state_dict requires its ``_schedulers`` key,
            # so restoring the file crashes with KeyError before the revision
            # can run.  The rebuild below reconstructs the exact continuous
            # cosine from (s0, lr0, s1) deterministically, making the stale
            # file redundant: skip loading it.  Optimizer/EMA/model states
            # are independent of the scheduler object, so nothing else is
            # affected.
            import torch.optim.lr_scheduler as _lrsched

            def _passthrough_sequential_load(self, state_dict):
                # Invoke the plain LRScheduler base implementation: accepts
                # flat keys (base_lrs/last_epoch/…) without demanding the
                # ``_schedulers`` nesting the strict SequentialLR override
                # requires.  The state is about to be discarded by the
                # revision rebuild anyway — this only needs to not crash.
                _lrsched.LRScheduler.load_state_dict(self, state_dict)

            _original_seq_load = _lrsched.SequentialLR.load_state_dict
            _lrsched.SequentialLR.load_state_dict = _passthrough_sequential_load
            try:
                self.accelerator.load_state(input_dir=str(root))
            finally:
                _lrsched.SequentialLR.load_state_dict = _original_seq_load
        else:
            self.accelerator.load_state(input_dir=str(root))
        rng_path = root / f"mask_rng_rank{self.accelerator.process_index}.pt"
        self.generator.set_state(torch.load(rng_path, map_location="cpu", weights_only=True))
        self.global_step = int(state.get("step", 0))
        self.micro_step = int(state.get("micro_step", 0))
        self.epoch = int(state.get("epoch", 0))
        self.epoch_step = int(state.get("epoch_step", 0))
        self._fresh_tokens_total = int(state.get("fresh_tokens_total", 0))
        self._total_effective_target_tokens = int(state.get("effective_target_tokens_total", 0))
        self._unflushed_target_tokens = 0
        self._step_target_tokens = 0
        self._wall_seconds_base = float(state.get("wall_seconds_total", 0.0))
        self._total_skipped_steps = int(state.get("total_skipped_steps", 0))
        if self.milestone_exporter is not None and state.get("milestone_state"):
            self.milestone_exporter.load_state_dict(state["milestone_state"])
        return state

    def fit(self, dataloader, val_dataloader=None, *, resume_root=None) -> int:
        """Run until ``max_steps`` optimizer steps have completed."""
        self._fit_start_monotonic = time.monotonic()
        bucket_sampler = getattr(dataloader, "batch_sampler", None)
        is_bucket_sampler = bool(
            getattr(bucket_sampler, "is_distributed_bucket_sampler", False)
        )

        if not self._prepared:
            if is_bucket_sampler:
                # DistributedChannelBucketSampler already shards disjointly
                # across ranks and synchronizes buckets; never double-shard.
                ds_plugin = getattr(
                    self.accelerator.state, "deepspeed_plugin", None
                )
                if (
                    ds_plugin is not None
                    and isinstance(getattr(ds_plugin, "deepspeed_config", None), dict)
                    and ds_plugin.deepspeed_config.get(
                        "train_micro_batch_size_per_gpu"
                    )
                    == "auto"
                ):
                    ds_plugin.deepspeed_config[
                        "train_micro_batch_size_per_gpu"
                    ] = int(getattr(bucket_sampler, "batch_size", 1))
                (
                    self.objective,
                    self.optimizer,
                    self.scheduler,
                ) = self.accelerator.prepare(
                    self.objective, self.optimizer, self.scheduler
                )
            else:
                (
                    self.objective,
                    self.optimizer,
                    dataloader,
                    self.scheduler,
                ) = self.accelerator.prepare(
                    self.objective, self.optimizer, dataloader, self.scheduler
                )
            if getattr(self.scheduler, "step_with_optimizer", False):
                self.scheduler.step_with_optimizer = False
            self._prepared = True
        elif not is_bucket_sampler:
            dataloader = self.accelerator.prepare(dataloader)

        resumed_loader = None
        resumed_bucket = False
        streaming = self.stream_consumer is not None
        self._train_dataset = None if streaming else getattr(dataloader, "dataset", None)
        state = None
        if self.resume:
            state = self._load_state(resume_root)
            if state is None and self.strict_resume:
                raise FileNotFoundError(
                    f"strict_resume=True but no committed checkpoint in {self.output_dir}"
                )
            if state is not None:
                self._resumed_from_step = int(self.global_step)
                # Training-schedule revision: re-anchor the cosine LR
                # and EMA momentum AFTER load_state has restored the
                # original long-horizon scheduler state, so the resume
                # continues on the revised continuous trajectory.
                self._apply_schedule_revision()
                self._apply_head_lr()
            else:
                self._apply_head_lr()
            if state is not None:
                self._exposure_stop_reason_text = self._exposure_stop_reason(summarize(self._exposure))
                if streaming and state.get("stream_state"):
                    # The consumer reconciles its checkpointed generation with
                    # the (monotonic) cache, rebuilds the loader, and owns the
                    # sampler coordinates; trainer epoch mirrors its cycle.
                    self.stream_consumer.load_state_dict(
                        state["stream_state"], global_step=self.global_step
                    )
                    self.epoch = self.stream_consumer.cycle
                    self.epoch_step = self.stream_consumer.step_offset
                    dataloader = self.stream_consumer.loader
                    bucket_sampler = getattr(dataloader, "batch_sampler", None)
                    is_bucket_sampler = bool(
                        getattr(bucket_sampler, "is_distributed_bucket_sampler", False)
                    )
                    resumed_bucket = is_bucket_sampler
                elif is_bucket_sampler:
                    bucket_sampler.set_epoch(self.epoch)
                    bucket_sampler.set_step_offset(self.epoch_step)
                    resumed_bucket = True
                elif state.get("micro_step"):
                    try:
                        length = len(dataloader)
                    except TypeError:
                        length = None
                    if length:
                        skip = int(state["micro_step"]) % length
                        if skip > 0:
                            resumed_loader = self.accelerator.skip_first_batches(
                                dataloader, skip
                            )

        cycle_due = streaming and self._begin_cycle(state)
        terminal = streaming and self.stream_consumer.state in ("eof", "error", "stop")
        if terminal and self.stream_consumer.state != "eof":
            raise GenerationStarvationError("checkpoint records a terminal stream failure")
        # A resumed growing run has consumed the pause; drop the stale marker
        # only after the checkpoint and consumer state loaded successfully.
        if (
            streaming
            and getattr(self.stream_consumer, "growing", False)
            and self.resume
            and state is not None
            and not terminal
            and self.accelerator.is_main_process
        ):
            self._clear_paused_for_data()
        self.objective.train()
        self._apply_head_lr()
        self._interval_start = time.perf_counter()
        self.accelerator.wait_for_everyone()
        if self.stop_request_path is not None:
            def clear_acknowledgement():
                try:
                    os.unlink(os.path.join(self.output_dir, "preempted.json"))
                except FileNotFoundError:
                    pass

            checkpoint._main(self.accelerator, clear_acknowledgement)
            terminal |= self._preempt_if_requested()
        if not terminal and state is None and self.global_step == 0 and self.milestone_exporter is not None:
            self.milestone_exporter.maybe_export_step0(self)

        first_pass = True
        while (not terminal and self.global_step < self.max_steps
               and self._exposure_stop_reason_text is None):
            progressed = False
            step_before_pass = self.global_step
            if is_bucket_sampler and not streaming and not (first_pass and resumed_bucket):
                bucket_sampler.set_epoch(self.epoch)
                bucket_sampler.set_step_offset(0)
            active_loader = (
                resumed_loader
                if (first_pass and resumed_loader is not None)
                else dataloader
            )
            first_pass = False
            for batch in (() if cycle_due else self._timed_iter(active_loader)):
                if self._exposure_stop_reason_text is not None:
                    # Exposure stop requested mid-pass: the checkpoint is
                    # already saved; unwind both loops without further work.
                    break
                if self.global_step >= self.max_steps:
                    break
                progressed = True
                raw_valid = None
                if isinstance(batch, EEGBatch):
                    raw_valid = batch.valid
                elif isinstance(batch, Mapping):
                    raw_valid = batch.get("valid")
                if raw_valid is not None and raw_valid.device.type == "cpu":
                    raw_valid_counts = raw_valid.reshape(
                        raw_valid.shape[0], -1
                    ).sum(1)
                else:
                    raw_valid_counts = None
                if isinstance(batch, Mapping) and "window_uids" in batch:
                    raw_uids = batch["window_uids"]
                    raw_sids = batch.get("subject_ids")
                    raw_dids = batch.get("dataset_ids")
                    raw_gens = batch.get("generations")
                else:
                    raw_uids = raw_sids = raw_dids = raw_gens = None
                batch = self._prepare_batch(batch)
                self._interval_samples += int(batch.patches.shape[0])
                self._interval_padded_tokens += int(batch.valid.numel())
                if self._optimizer_step_start is None:
                    self._optimizer_step_start = time.perf_counter()
                    if self.step_telemetry and self.accelerator.is_main_process:
                        import hashlib
                        self._step_mask_rng_sha256 = hashlib.sha256(
                            self.generator.get_state().cpu().numpy().tobytes()
                        ).hexdigest()
                        self._step_window_uids = []
                if raw_uids is not None:
                    if raw_valid_counts is not None:
                        per_draw = raw_valid_counts.numpy()
                    else:
                        per_draw = (
                            batch.valid.flatten(1).sum(1).cpu().numpy()
                        )
                    valid_now = int(per_draw.sum())
                elif raw_valid_counts is not None:
                    valid_now = int(raw_valid_counts.sum())
                elif raw_valid is None:
                    valid_now = int(batch.valid.numel())
                else:
                    valid_now = int(batch.valid.sum().item())
                self._interval_tokens += valid_now
                if raw_uids is not None:
                    total_now = int(batch.valid.numel())
                    fresh = None
                    if raw_gens is not None and streaming:
                        fresh = raw_gens.detach().cpu().numpy() == self.stream_consumer.generation
                    uids = raw_uids.detach().cpu().numpy()
                    if self.step_telemetry and self.accelerator.is_main_process:
                        self._step_window_uids.extend(int(u) for u in uids.tolist())
                    if (streaming and self.stream_consumer.growing) or self.milestone_exporter is not None:
                        for uid, count in zip(uids, per_draw):
                            self._interval_draws.setdefault(int(uid), int(count))
                    self._exposure_tracker.observe(
                        uids,
                        None if raw_sids is None else raw_sids.detach().cpu().numpy(),
                        valid_now,
                        total_now - valid_now,
                        dataset_ids=(
                            None if raw_dids is None
                            else raw_dids.detach().cpu().numpy()
                        ),
                        tokens_per_draw=per_draw, fresh=fresh,
                    )
                    self._exposure_window_sum += valid_now
                mask_ratio, channel_ratio = self.schedule.at(
                    self.global_step, self.max_steps
                )
                batch.mask = self.masker(
                    batch.valid,
                    mask_ratio,
                    channel_ratio,
                    generator=self.generator,
                    coords=batch.coords,
                )
                batch.jepa_mask = getattr(self.masker, "last_jepa_mask", None)
                batch.mask_modes = getattr(self.masker, "last_mask_modes", None)
                # EEGPT uses a sparse reconstruction target (20% of the
                # non-context channels); the channel-context masker exposes it
                # separately from the representation mask.
                reconstruction = getattr(
                    self.masker, "last_reconstruct_mask", None
                )
                batch.reconstruct_mask = (
                    reconstruction
                    if reconstruction is not None
                    else batch.mask
                )
                self.last_mask = batch.mask.detach()
                self.last_reconstruct_mask = (
                    batch.reconstruct_mask.detach()
                )
                self.last_ratios = (
                    self.masker.last_ratio,
                    self.masker.last_channel_ratio,
                )
                eff_tgt_mask = batch.jepa_mask if batch.jepa_mask is not None else (batch.mask & batch.valid)
                n_tgt_mb = int(eff_tgt_mask.sum().item())
                self._interval_target_tokens += n_tgt_mb
                self._unflushed_target_tokens += n_tgt_mb
                self._step_target_tokens += n_tgt_mb

                with self.accelerator.accumulate(self.objective):
                    next_step_idx = self.global_step + 1
                    is_key_or_upd = self._should_capture_update_norm(next_step_idx)
                    need_diag = self.accelerator.sync_gradients and (
                        next_step_idx % self.log_interval == 0
                        or (
                            self.step_telemetry
                            and (self.step_telemetry_every_step or is_key_or_upd)
                        )
                    )
                    if self.autocast_dtype is None:
                        out = self.objective(
                            batch,
                            step=self.global_step,
                            total_steps=self.max_steps,
                            subject_alpha=self._subject_alpha_at_step(),
                            compute_diagnostics=need_diag,
                        )
                    else:
                        with torch.autocast(
                            device_type=self.accelerator.device.type,
                            dtype=self.autocast_dtype,
                        ):
                            out = self.objective(
                                batch,
                                step=self.global_step,
                                total_steps=self.max_steps,
                                subject_alpha=self._subject_alpha_at_step(),
                                compute_diagnostics=need_diag,
                            )
                    self.last_loss = out["loss"].detach()
                    finite = torch.isfinite(self.last_loss)
                    if self.accelerator.num_processes > 1:
                        # DDP backward itself is collective: skip on all ranks or none.
                        finite = self.accelerator.reduce(
                            finite.long(), reduction="sum"
                        ) == self.accelerator.num_processes
                    capture_upd = False
                    pre_snap = None
                    if bool(finite):
                        # Under Accelerate + DeepSpeed ZeRO-2, DeepSpeedOptimizerWrapper.step()
                        # is a no-op and the actual optimizer update executes inside
                        # accelerator.backward() on sync_gradients=True. Capture pre_snap here.
                        capture_upd = bool(self.accelerator.sync_gradients) and self._should_capture_update_norm(
                            self.global_step + 1
                        )
                        if capture_upd:
                            pre_snap = self._snapshot_fp32_by_group()
                        self.accelerator.backward(out["loss"])
                    elif self.verbose and self.accelerator.is_main_process:
                        print(
                            f"[warn] step {self.global_step} micro {self.micro_step}: "
                            f"non-finite forward loss "
                            f"(loss={float(self.last_loss):.4g}, "
                            f"jepa={float(out['jepa_loss'].detach()):.4g}, "
                            f"vicreg={float(out['vicreg_loss'].detach()):.4g}, "
                            f"sigreg={float(out['sigreg_loss'].detach()):.4g}, "
                            f"n_mask={int(out['mask'].sum().item())})",
                            flush=True,
                        )
                    synced = self.accelerator.sync_gradients
                    step_skipped = False
                    if synced:
                        grad_norm = self._clip_gradients()
                        nonfinite = (
                            not bool(finite)
                            or (
                                grad_norm is not None
                                and not bool(torch.isfinite(grad_norm))
                            )
                        )
                        if self.accelerator.num_processes > 1:
                            nf_flag = torch.tensor(
                                1.0 if nonfinite else 0.0,
                                device=self.accelerator.device,
                            )
                            nonfinite = (
                                float(
                                    self.accelerator.reduce(
                                        nf_flag, reduction="sum"
                                    )
                                )
                                > 0.0
                            )
                        if nonfinite:
                            pre_snap = None
                            step_skipped = True
                            if self.verbose and self.accelerator.is_main_process:
                                bad_params = [
                                    name
                                    for name, p in self.accelerator.unwrap_model(
                                        self.objective
                                    ).named_parameters()
                                    if p.grad is not None
                                    and not bool(torch.isfinite(p.grad).all())
                                ][:3]
                                print(
                                    f"[warn] step {self.global_step}: skipping non-finite "
                                    f"update (loss={float(self.last_loss):.4g}, "
                                    f"jepa={float(out['jepa_loss'].detach()):.4g}, "
                                    f"vicreg={float(out['vicreg_loss'].detach()):.4g}, "
                                    f"sigreg={float(out['sigreg_loss'].detach()):.4g}, "
                                    f"n_mask={int(out['mask'].sum().item())}, "
                                    f"grad_norm={float(grad_norm) if grad_norm is not None else float('nan'):.4g}, "
                                    f"bad_grads={bad_params})",
                                    flush=True,
                                )
                        else:
                            lrs_for_step = {
                                self.group_names.get(gidx, f"group_{gidx}"): float(pg["lr"])
                                for gidx, pg in enumerate(self.optimizer.param_groups)
                            }
                            eff_wd_for_step = {
                                self.group_names.get(gidx, f"group_{gidx}"): float(pg["lr"]) * float(pg.get("weight_decay", 0.0))
                                for gidx, pg in enumerate(self.optimizer.param_groups)
                            }
                            self.optimizer.step()
                            if grad_norm is None:
                                get_gn = getattr(self.objective, "get_global_grad_norm", None)
                                if callable(get_gn):
                                    grad_norm = get_gn()
                            step_skipped = bool(
                                getattr(
                                    self.accelerator,
                                    "optimizer_step_was_skipped",
                                    False,
                                )
                            )
                            update_rel_norms: Dict[str, float] = {}
                            if not step_skipped:
                                if capture_upd:
                                    post_snap = self._snapshot_fp32_by_group()
                                    update_rel_norms = self._compute_update_rel_norms(pre_snap, post_snap)
                                    if update_rel_norms:
                                        self._last_update_rel_norms = dict(update_rel_norms)
                                pre_snap = None
                                if grad_norm is not None:
                                    gn_val = float(grad_norm)
                                    if math.isfinite(gn_val):
                                        self._interval_grad_norms.append(gn_val)
                                        if self.grad_clip > 0 and gn_val > self.grad_clip:
                                            self._interval_clipped_steps += 1
                                self.scheduler.step()
                                self._apply_head_lr()
                                self.global_step += 1
                                if self._optimizer_step_start is not None:
                                    self._interval_step_times.append(
                                        time.perf_counter() - self._optimizer_step_start
                                    )
                                    self._optimizer_step_start = None
                                self.last_momentum = self._update_ema()
                                if self.step_telemetry:
                                    self._write_step_telemetry(
                                        out,
                                        batch=batch,
                                        lrs_for_step=lrs_for_step,
                                        eff_wd_for_step=eff_wd_for_step,
                                        update_rel_norms=update_rel_norms,
                                    )
                                self._step_target_tokens = 0
                            else:
                                pre_snap = None
                                self._step_target_tokens = 0
                        if step_skipped:
                            self._interval_skipped_steps += 1
                            self._total_skipped_steps += 1
                            self._step_target_tokens = 0
                        self.optimizer.zero_grad(set_to_none=True)

                self.micro_step += 1
                self.epoch_step += 1
                if synced and (self._preempt_if_requested() or self._stop_after_step_if_due()):
                    terminal = True
                    break
                if synced and not step_skipped:
                    if self.global_step % self.log_interval == 0:
                        self._log(out)
                        if self.milestone_exporter is not None:
                            due = self.milestone_exporter.due_milestones(
                                self._logged_tokens, self._fresh_tokens_total
                            )
                            if due:
                                summary = self._merge_exposure()
                                total_tok = max(int(summary["valid_tokens"]), int(self._logged_tokens))
                                self.milestone_exporter.maybe_export_due(
                                    self, total_tok, int(self._fresh_tokens_total)
                                )
                    if (
                        val_dataloader is not None
                        and self.eval_interval > 0
                        and self.global_step % self.eval_interval == 0
                    ):
                        self.evaluate(val_dataloader)
                    cycle_due = self._check_exposure_stops()
                    if not self._exposure_stop_reason_text and self.save_steps and self.global_step % self.save_steps == 0:
                        self._save_state()
                    if streaming and self.stream_consumer.max_cycle_steps:
                        elapsed = self.global_step - self._cycle_state["cycle_start_step"]
                        cycle_due |= elapsed >= self.stream_consumer.max_cycle_steps
                if cycle_due or self.global_step >= self.max_steps:
                    break
            if not progressed and not streaming:
                break
            if self.global_step == step_before_pass and not streaming:
                # The loader ended mid-accumulation and no optimizer step was
                # taken; stop instead of looping over the same remainder.
                break
            if (
                not terminal and self.global_step < self.max_steps
                and self._exposure_stop_reason_text is None
            ):
                # Keep the consumed offset until the transition succeeds: a
                # terminal checkpoint belongs to the old generation.
                if streaming:
                    self._merge_exposure()
                    self.stream_consumer.exhausted = not progressed and not self.epoch_step
                    # End of a sampling cycle over the current generation.
                    # Rank 0 decides, every rank applies the same transition
                    # (P0-5).  StreamEOF arrives after the final checkpoint:
                    # break the loop instead of replaying consumed data.
                    try:
                        changed = self._stream_cycle_end()
                    except StreamEOF:
                        terminal = True
                        break
                    except StreamPausedForData as exc:
                        if self.accelerator.is_main_process:
                            print(f"[stream] paused_for_data: {exc}", flush=True)
                        terminal = True
                        break
                    self.epoch = self.stream_consumer.cycle
                    self.epoch_step = self.stream_consumer.step_offset
                    cycle_due = self._begin_cycle()
                    if changed:
                        dataloader = self.stream_consumer.loader
                        bucket_sampler = getattr(dataloader, "batch_sampler", None)
                        is_bucket_sampler = bool(
                            getattr(bucket_sampler, "is_distributed_bucket_sampler", False)
                        )
                        self._train_dataset = None
                else:
                    self.epoch_step = 0
                    self.epoch += 1

        if (
            not terminal and not self._exposure_stop_reason_text and self.save_steps
            and self.global_step > 0
            and self.global_step % self.save_steps != 0
        ):
            self._save_state()
        self._flush_effective_target_tokens()
        if self.milestone_exporter is not None and not self.exited_paused and not self.exited_preempted:
            summary = self._merge_exposure()
            if self._interval_draws:
                self._fresh_tokens_total += int(self._first_exposure_tokens())
            total_tok = max(int(summary["valid_tokens"]), int(self._logged_tokens))
            self.milestone_exporter.maybe_export_due(
                self, total_tok, int(self._fresh_tokens_total)
            )
            self.milestone_exporter.maybe_export_final(
                self, total_tok, int(self._fresh_tokens_total)
            )
        if self._exposure_stop_reason_text is not None and self.accelerator.is_main_process:
            print(f"[exposure] training stopped: {self._exposure_stop_reason_text}")
        if (
            self.stream_consumer is not None
            and getattr(self.stream_consumer, "growing", False)
            and self.resume
            and self.accelerator.is_main_process
            and not self.exited_paused
        ):
            # A resumed run completed without pausing again: never leave a
            # stale marker behind.  Fresh runs do not delete a pre-existing
            # marker (it may carry a legitimate pause for the supervisor).
            self._clear_paused_for_data()
        self.accelerator.end_training()
        return self.global_step


def _get(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        return config[key]
    return getattr(config, key)


def _as_dict(config: Any) -> dict:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    return dict(config)


def build_trainer(
    cfg: Any,
    accelerator: Optional[Accelerator] = None,
    initial_state_hook: Optional[Callable[[nn.Module], None]] = None,
    stream_consumer: Optional[Any] = None,
) -> EEGTrainer:
    """Construct model, objective, masker and optimizer from a config mapping.

    ``initial_state_hook`` receives the freshly built online encoder before any
    optimisation step, so callers can keep an init-matched control.
    """
    model_cfg = _as_dict(_get(cfg, "model"))
    model_type = str(model_cfg.get("model_type", "neobert")).lower()
    if model_type == "neobert_scout":
        from .scout_init import load_matched_scout

        if initial_state_hook is not None:
            raise ValueError("scout initialization is fixed by the matched step-0 bundle")
        model, predictor_state = load_matched_scout(cfg, stream_consumer)
    elif model_type == "neobert_pilot":
        from .pilot_model import build_pilot_trunk

        model, pilot_cfg = build_pilot_trunk(model_cfg)
        model_cfg = {
            **model_cfg,
            "hidden_size": pilot_cfg.hidden_size,
            "patch_len": pilot_cfg.patch_len,
        }
    elif model_type == "neobert":
        model_cfg.pop("model_type", None)
        model = EEGNeoBERT(EEGModelConfig(**model_cfg))
    elif model_type == "luna":
        model_cfg.pop("model_type", None)
        model = LUNAEGNeoBERT(EEGModelConfig(**model_cfg))
    else:
        raise ValueError(f"unsupported model.model_type: {model_type!r}")

    if initial_state_hook is not None:
        initial_state_hook(model)

    objective_cfg = _as_dict(_get(cfg, "objective"))
    # Reject unsupported experiments instead of silently running a baseline.
    sadl = objective_cfg.pop("sadl", None)
    if sadl is not None:
        if not isinstance(sadl, Mapping):
            raise ValueError("objective.sadl must be a mapping")
        supported = {
            "diagnostics",
            "enabled",
            "weight",
            "mode",
            "demand_alpha",
            "demand_discount",
            "start_step",
            "warmup_steps",
            "gamma",
            "rho",
            "source_depth",
            "endpoint_depth",
            "space",
            "seed",
            "max_stat_samples",
        }
        unknown = sorted(set(sadl) - supported)
        if unknown:
            raise ValueError(
                f"objective.sadl keys {unknown} are not implemented; only "
                f"{sorted(supported)} are wired"
            )
        objective_cfg.update({f"sadl_{key}": value for key, value in sadl.items()})
    objective_cfg.setdefault("hidden_size", model_cfg["hidden_size"])
    objective_cfg.setdefault("patch_len", model_cfg["patch_len"])
    objective = EEGPretrainObjective(model, **objective_cfg)
    if model_type == "neobert_scout":
        objective.predictors.load_state_dict(predictor_state, strict=True)
    masker = EEGMasker(**_as_dict(_get(cfg, "masking")))
    schedule = MaskSchedule(**_as_dict(_get(cfg, "schedule")))

    trainer_cfg = _as_dict(_get(cfg, "trainer"))
    trainer_opt_cfg = _as_dict(trainer_cfg.get("optimization"))
    unknown_trainer_opt = sorted(
        set(trainer_opt_cfg)
        - {"batched_ema_gather", "allow_bf16_ema_fallback"}
    )
    if unknown_trainer_opt:
        raise ValueError(
            "unknown trainer.optimization keys "
            f"{unknown_trainer_opt}; supported keys are "
            "['allow_bf16_ema_fallback', 'batched_ema_gather']"
        )
    # Opt-in torch.compile switches.  Block-level compile is unsafe on MUSA:
    # inductor fuses qk-norm/RoPE backward into a kernel that raises illegal
    # memory access for fresh bucket shapes (see compile_rope_ops for the
    # supported subset).
    compile_encoder = bool(trainer_cfg.get("compile_encoder", False))
    compile_rope = bool(trainer_cfg.get("compile_rope", False))
    if compile_encoder and _torch_musa_available():
        raise ValueError(
            "trainer.compile_encoder (block-level torch.compile) is disabled "
            "on MUSA: inductor generates illegal-memory-access kernels for "
            "fresh encoder shapes. Use trainer.compile_rope=true instead."
        )
    if compile_encoder or compile_rope:
        # Patch whenever torch_musa is importable: the model is still on CPU
        # at construction time, so gating on the parameter device would never
        # fire on the MUSA trainer path.
        _patch_torch_musa_streams()
    if compile_rope:
        compiled_rope = compile_rope_ops()
        if compiled_rope == 0:
            raise ValueError(
                "trainer.compile_rope is set but no RoPE helper was compiled"
            )
    if compile_encoder:
        # Each layer's bound forward is wrapped separately while sharing the
        # TransformerBlock.forward code object, and guards specialize on the
        # layer instance (attention type/dilation/shift) plus bucket shape.
        # The default per-frame recompile_limit of 8 makes Dynamo stop
        # compiling mid-stack after a couple of bucket shapes and silently run
        # the rest eagerly; raise both per-frame and accumulated limits for
        # this opt-in path.
        import torch._dynamo as _dynamo

        limit = getattr(_dynamo.config, "recompile_limit", None)
        if limit is not None:
            _dynamo.config.recompile_limit = max(int(limit), 64)
        accumulated = getattr(_dynamo.config, "accumulated_recompile_limit", None)
        if accumulated is not None:
            _dynamo.config.accumulated_recompile_limit = max(int(accumulated), 1024)
        compiled = compile_encoder_blocks(objective.trunk)
        compiled += compile_encoder_blocks(objective.target.module)
        if compiled == 0:
            raise ValueError(
                "trainer.compile_encoder is set but the trunk exposes no "
                "encoder.layers to compile"
            )

    optimizer_cfg = _as_dict(_get(cfg, "optimizer"))
    # LaBraM optimizer hygiene (optim_factory.py:get_parameter_groups): no
    # weight decay on norms, biases or 1-D parameters.
    weight_decay = float(optimizer_cfg.pop("weight_decay", 0.0))
    head_lr = optimizer_cfg.pop("head_lr", None)
    stem_linear_lr_scale = float(optimizer_cfg.pop("stem_linear_lr_scale", 1.0))
    stem_conv_lr_scale = float(optimizer_cfg.pop("stem_conv_lr_scale", 1.0))
    stem_spectral_lr_scale = float(optimizer_cfg.pop("stem_spectral_lr_scale", 1.0))
    force_branch_param_groups = bool(optimizer_cfg.pop("force_branch_param_groups", False))
    for _sname, _sval in (
        ("stem_linear_lr_scale", stem_linear_lr_scale),
        ("stem_conv_lr_scale", stem_conv_lr_scale),
        ("stem_spectral_lr_scale", stem_spectral_lr_scale),
    ):
        if _sval <= 0.0:
            raise ValueError(f"optimizer.{_sname} must be positive")
    base_lr = float(optimizer_cfg["lr"])
    if base_lr <= 0:
        raise ValueError("optimizer.lr must be positive")
    parameters = []
    for name, parameter in objective.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or "mask_token" in name
            or "register_tokens" in name
            or name.endswith(".dc_gate_logit")
        )
        parameters.append((name, parameter, no_decay))

    use_branch_scales = bool(force_branch_param_groups) or (
        stem_linear_lr_scale != 1.0
        or stem_conv_lr_scale != 1.0
        or stem_spectral_lr_scale != 1.0
    )
    group_lr_scales: Dict[int, float] = {}
    group_names: Dict[int, str] = {}
    if not use_branch_scales and head_lr is None:
        decay = [p for _, p, no_decay in parameters if not no_decay]
        no_decay_p = [p for _, p, no_decay in parameters if no_decay]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay_p, "weight_decay": 0.0},
        ]
        head_group_indices = []
        head_lr_scale = 1.0
        group_names = {0: "encoder_decay", 1: "no_decay"}
    elif not use_branch_scales and head_lr is not None:
        head_lr = float(head_lr)
        if head_lr <= 0:
            raise ValueError("optimizer.head_lr must be positive")
        # Encoder groups first so group 0 remains the reference LR.
        # Initialize all groups at base_lr so SequentialLR/CosineAnnealingLR
        # schedules group 0 cleanly; _apply_head_lr applies exact proportional scaling.
        grouped = {
            ("encoder", False): [],
            ("encoder", True): [],
            ("head", False): [],
            ("head", True): [],
        }
        for name, parameter, no_decay in parameters:
            scope = "encoder" if name.startswith("trunk.") else "head"
            grouped[(scope, no_decay)].append(parameter)
        groups = []
        for scope in ("encoder", "head"):
            for no_decay_flag in (False, True):
                groups.append(
                    {
                        "params": grouped[(scope, no_decay_flag)],
                        "weight_decay": 0.0 if no_decay_flag else weight_decay,
                    }
                )
        head_group_indices = [2, 3]
        head_lr_scale = head_lr / base_lr
        group_lr_scales = {2: head_lr_scale, 3: head_lr_scale}
        group_names = {0: "encoder_decay", 1: "encoder_no_decay", 2: "head_decay", 3: "head_no_decay"}
    else:
        head_lr_scale = 1.0 if head_lr is None else float(head_lr) / base_lr
        if head_lr_scale <= 0.0:
            raise ValueError("optimizer.head_lr must be positive")
        buckets: Dict[str, List[torch.Tensor]] = {
            "encoder_decay": [],
            "stem_linear_decay": [],
            "stem_conv_decay": [],
            "stem_spectral_decay": [],
            "head_decay": [],
            "no_decay": [],
            "head_no_decay": [],
        }
        for name, parameter, no_decay in parameters:
            if no_decay:
                if head_lr is not None and not name.startswith("trunk."):
                    buckets["head_no_decay"].append(parameter)
                else:
                    buckets["no_decay"].append(parameter)
            elif name.startswith("trunk.stem.proj."):
                buckets["stem_linear_decay"].append(parameter)
            elif name.startswith(("trunk.stem.conv_branches.", "trunk.stem.conv_proj.")):
                buckets["stem_conv_decay"].append(parameter)
            elif name.startswith("trunk.stem.spec_proj."):
                buckets["stem_spectral_decay"].append(parameter)
            elif name.startswith("trunk."):
                buckets["encoder_decay"].append(parameter)
            else:
                buckets["head_decay"].append(parameter)

        spec_order = [
            ("encoder_decay", weight_decay, 1.0),
            ("stem_linear_decay", weight_decay, stem_linear_lr_scale),
            ("stem_conv_decay", weight_decay, stem_conv_lr_scale),
            ("stem_spectral_decay", weight_decay, stem_spectral_lr_scale),
            ("head_decay", weight_decay, head_lr_scale),
            ("no_decay", 0.0, 1.0),
            ("head_no_decay", 0.0, head_lr_scale),
        ]
        groups = []
        head_group_indices = []
        for gname, wd, scale in spec_order:
            plist = buckets[gname]
            if not plist:
                continue
            gidx = len(groups)
            groups.append({"params": plist, "weight_decay": wd})
            group_names[gidx] = gname
            group_lr_scales[gidx] = scale
            if gname.startswith("head_"):
                head_group_indices.append(gidx)
    optimizer = torch.optim.AdamW(groups, **optimizer_cfg)
    scheduler = get_scheduler(
        optimizer=optimizer,
        lr=optimizer_cfg["lr"],
        **_as_dict(_get(cfg, "scheduler")),
    )

    output_dir = trainer_cfg.get("output_dir", "logs/eeg")
    requested_precision = trainer_cfg.get("mixed_precision", "no")
    autocast_dtype = None
    # Accelerate 1.1 only enables fp16 AMP on CUDA; fall back to PyTorch
    # autocast on Apple Metal instead of raising at Accelerator construction.
    wants_fp16 = str(requested_precision).lower() == "fp16"
    if accelerator is not None:
        if wants_fp16 and accelerator.device.type == "mps":
            autocast_dtype = torch.float16
    elif (
        wants_fp16
        and torch.backends.mps.is_available()
        and not torch.cuda.is_available()
    ):
        requested_precision = "no"
        autocast_dtype = torch.float16
    if accelerator is None:
        project_config = ProjectConfiguration(
            output_dir,
            automatic_checkpoint_naming=True,
            total_limit=trainer_cfg.get("max_checkpoints", 3),
        )
        accelerator = Accelerator(
            gradient_accumulation_steps=trainer_cfg.get(
                "gradient_accumulation_steps", 1
            ),
            mixed_precision=requested_precision,
            log_with=trainer_cfg.get("log_with"),
            step_scheduler_with_optimizer=False,
            project_config=project_config,
        )

    kwargs = {
        key: trainer_cfg[key]
        for key in (
            "max_steps",
            "grad_clip",
            "log_interval",
            "save_steps",
            "eval_interval",
            "eval_max_batches",
            "resume",
            "seed",
            "subject_alpha",
            "subject_warmup_steps",
            "verbose",
            "stop_request_path",
            "strict_resume",
            "stop_after_step",
            "step_telemetry",
            "step_telemetry_every_step",
            "update_norm_interval",
        )
        if key in trainer_cfg
    }
    kwargs["warmup_steps_hint"] = int(_as_dict(_get(cfg, "scheduler")).get("warmup_steps", 0))
    kwargs["head_lr_scale"] = head_lr_scale
    kwargs["head_group_indices"] = head_group_indices
    kwargs["group_lr_scales"] = group_lr_scales
    kwargs["group_names"] = group_names
    kwargs["autocast_dtype"] = autocast_dtype
    # trainer.exposure: stop-condition limits + check cadence (P0 exposure
    # round).  Absent/empty = accounting on, stops off.
    kwargs["exposure_limits"] = _as_dict(trainer_cfg.get("exposure"))
    kwargs["stream_consumer"] = stream_consumer
    kwargs["batched_ema_gather"] = bool(
        trainer_opt_cfg.get("batched_ema_gather", True)
    )
    kwargs["allow_bf16_ema_fallback"] = bool(
        trainer_opt_cfg.get("allow_bf16_ema_fallback", False)
    )
    kwargs["milestone_exporter"] = MilestoneExporter.from_config(
        trainer_cfg.get("milestones"), output_dir=output_dir, full_config=cfg
    )
    # The fingerprint certifies which configuration a checkpoint belongs to:
    # computed here so every build_trainer caller gets it, overridable for
    # exotic flows via trainer.config_fingerprint.
    kwargs["config_fingerprint"] = trainer_cfg.get(
        "config_fingerprint", config_fingerprint(cfg)
    )
    if trainer_cfg.get("resume_ignore_fingerprint"):
        kwargs["resume_ignore_fingerprint"] = True
    if trainer_cfg.get("schedule_revision"):
        kwargs["schedule_revision"] = _as_dict(trainer_cfg.get("schedule_revision"))
    return EEGTrainer(
        objective,
        masker,
        schedule,
        optimizer,
        scheduler,
        accelerator,
        output_dir=output_dir,
        **kwargs,
    )


def trainer(cfg: Any, dataloader, accelerator: Optional[Accelerator] = None) -> EEGTrainer:
    """Build and run the trainer until ``max_steps`` (or the loader ends)."""
    instance = build_trainer(cfg, accelerator)
    instance.fit(dataloader)
    return instance
