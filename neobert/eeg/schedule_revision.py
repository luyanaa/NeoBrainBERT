"""Training-schedule revision: continuous cosine LR + EMA-momentum migration.

This module implements a *training schedule revision*: the same model continues
training, but the remaining schedule is no longer mathematically equivalent to
the original (e.g. 130k-step) trajectory.  It is used when ``trainer.max_steps``
and the cosine ``decay_steps`` are shortened mid-run and the run is resumed from
an existing checkpoint.

Why this exists
---------------
``accelerate.load_state`` restores the *full* ``SequentialLR`` state from the
checkpoint — including the cosine sub-scheduler's ``T_max`` and the outer
``_milestones`` — overwriting any freshly constructed shorter scheduler.  Simply
editing the YAML therefore does **not** change the LR trajectory: the old 130k
cosine is reinstated and the LR never reaches ``final_ratio`` by the new, shorter
end step.

The revision replaces the scheduler with a fresh continuous cosine anchored at

    (S0, LR0)  ->  (S1, LR1)

where ``S0`` is the resume step, ``LR0`` is the *measured* LR at that step,
``S1`` is the new end step and ``LR1 = peak_lr * final_ratio``:

    eta(s) = LR1 + (LR0 - LR1)/2 * [1 + cos(pi * (s - S0) / (S1 - S0))]

Properties, all verified in isolation before production use:
  * LR is continuous at the resume instant (eta(S0) == LR0, zero jump).
  * eta(S1) == LR1 exactly, then flat.
  * No re-warmup; Adam moments are preserved (optimizer state is independent
    of the scheduler object).
  * Deterministic across further kill/resume: the lambda is a pure function of
    the scheduler epoch, and ``base_lrs``/``last_epoch`` round-trip through
    ``state_dict``.

The EMA momentum is migrated with the same anchors so it too is continuous:
from its measured value ``M0`` at ``S0`` it rises along an ascending
half-cosine to ``final_momentum`` at ``S1``:

    mom(s) = M0 + (M1 - M0) * 0.5 * [1 - cos(pi * (s - S0) / (S1 - S0))]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch.optim.lr_scheduler import LambdaLR


@dataclass
class ScheduleRevision:
    """Anchors for a continuous schedule revision.

    Attributes:
        s0: global step at which the revision anchors (the resume step).
        s1: new terminal step at which decay completes.
        lr0: measured encoder LR at ``s0`` (peak units, absolute).
        peak_lr: the original peak/base LR used to normalize the LambdaLR.
        final_ratio: terminal LR as a fraction of ``peak_lr``.
    """

    s0: int
    s1: int
    lr0: float
    peak_lr: float
    final_ratio: float = 0.1

    @property
    def lr1(self) -> float:
        return self.peak_lr * self.final_ratio

    @property
    def span(self) -> int:
        return max(1, self.s1 - self.s0)


def continuous_cosine_eta(rev: ScheduleRevision, step: int) -> float:
    """Absolute LR at ``step`` under the continuous revision cosine."""
    if step <= rev.s0:
        return rev.lr0
    if step >= rev.s1:
        return rev.lr1
    frac = (step - rev.s0) / rev.span
    return rev.lr1 + (rev.lr0 - rev.lr1) / 2.0 * (1.0 + math.cos(math.pi * frac))


def build_revision_scheduler(
    optimizer: torch.optim.Optimizer,
    rev: ScheduleRevision,
    start_epoch: int,
) -> LambdaLR:
    """Build a continuous-cosine ``LambdaLR`` anchored at the revision.

    The optimizer's ``param_groups[0]['lr']`` is first reset to ``peak_lr`` so
    that the LambdaLR captures ``peak_lr`` as its ``base_lr``.  The lambda then
    returns ``eta(step)/peak_lr``; ``base_lr * lambda == eta`` exactly.  Because
    ``base_lrs`` round-trips through ``state_dict`` at the fixed value
    ``peak_lr``, the schedule is reproducible across further kill/resume cycles
    (the fresh process reconstructs the same object and reloads ``last_epoch``).

    Args:
        optimizer: the training optimizer (group 0 is the encoder group).
        rev: the revision anchors.
        start_epoch: the global step at which training resumes; the scheduler's
            ``last_epoch`` is aligned to this so the LR at the resume instant is
            exactly ``lr0``.
    """
    peak = rev.peak_lr

    def lr_lambda(epoch: int) -> float:
        return continuous_cosine_eta(rev, epoch) / peak

    # Snapshot base_lr at peak so the ratio normalization is stable across
    # resumes.  The optimizer's *current* lr is irrelevant here: the first
    # scheduler step / read recomputes group lrs as base_lr * lambda(epoch).
    for group in optimizer.param_groups:
        group["lr"] = peak

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    # Align the counter to the resume step without stepping the optimizer.
    scheduler.last_epoch = int(start_epoch)
    # LambdaLR writes base_lr * lambda(initial_epoch) into the groups at
    # construction time, evaluated at epoch 0 — which already equals lr0 here
    # because the cosine is flat at lr0 for step <= s0.  Rewrite the groups
    # explicitly at the aligned epoch so the very first optimizer step after
    # resume uses exactly the continuous LR regardless of construction order.
    correct = scheduler.base_lrs[0] * scheduler.lr_lambdas[0](scheduler.last_epoch)
    for group in optimizer.param_groups:
        group["lr"] = correct
    return scheduler


class RevisionMomentum:
    """Continuous EMA-momentum revision sharing the LR anchors.

    Produces the momentum for a given step, ascending by half-cosine from the
    measured momentum ``m0`` at ``s0`` to ``final_momentum`` at ``s1``.  The
    trainer calls :meth:`momentum_total_steps` is *not* used; instead the
    trainer is expected to use :func:`momentum_at` directly when a revision is
    active, bypassing the stock ``step/total_steps`` progress mapping.
    """

    def __init__(self, rev: ScheduleRevision, m0: float, final_momentum: float):
        self.rev = rev
        self.m0 = float(m0)
        self.final_momentum = float(final_momentum)

    def momentum_at(self, step: int) -> float:
        if step <= self.rev.s0:
            return self.m0
        if step >= self.rev.s1:
            return self.final_momentum
        frac = (step - self.rev.s0) / self.rev.span
        return self.m0 + (self.final_momentum - self.m0) * 0.5 * (
            1.0 - math.cos(math.pi * frac)
        )


def rebind_scheduler_refs(trainer, new_scheduler) -> dict:
    """Point every live reference at ``new_scheduler``.

    DeepSpeed steps ``engine.lr_scheduler`` directly each batch (verified:
    ``DeepSpeedEngine._take_model_step`` calls ``self.lr_scheduler.step()``).
    Accelerate's ``DeepSpeedSchedulerWrapper`` is a bookkeeping shell whose
    ``step`` is a no-op; it only needs its inner ``.scheduler`` updated so that
    later ``save_state`` reconstructs the correct object.  All four references
    must point at the same object or the LR trajectory silently diverges.

    Returns a dict naming which references were rebound, for logging/audit.
    """
    rebound = {}

    trainer.scheduler = new_scheduler
    rebound["trainer.scheduler"] = True

    engine = None
    wrapper = getattr(trainer.accelerator, "deepspeed_engine_wrapped", None)
    if wrapper is not None:
        engine = getattr(wrapper, "engine", None)
    if engine is not None:
        if hasattr(engine, "lr_scheduler"):
            engine.lr_scheduler = new_scheduler
            rebound["engine.lr_scheduler"] = True
        if hasattr(engine, "client_lr_scheduler"):
            engine.client_lr_scheduler = new_scheduler
            rebound["engine.client_lr_scheduler"] = True

    for sched in getattr(trainer.accelerator, "_schedulers", []):
        inner = getattr(sched, "scheduler", None)
        if inner is not None:
            sched.scheduler = new_scheduler
            rebound["accelerate._schedulers[].scheduler"] = True

    return rebound
