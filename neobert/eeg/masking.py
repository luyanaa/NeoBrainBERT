"""GPU-side EEG masking: time spans, whole channels, and bilateral pairs.

The masker operates on ``valid`` of shape ``(batch, time_windows, channels)``
and returns a boolean mask of the same shape.  Invalid (padded) tokens are never
masked.  If a sample would lose every visible token, one valid token is kept so
the loss and the attention stay finite.

``context_channels > 0`` switches to the EEGPT-style channel-context recipe
(``pretrain/engine_pretraining.py:92-114``): keep a fixed number of electrodes
visible in every non-target time window, mask the rest, and reconstruct only a
random fraction of the masked channels.  A fraction ``whole_time_prob`` of time
windows is fully masked.  The sparse reconstruction target is exposed as
``last_reconstruct_mask`` so the representation and reconstruction losses can
use different supports.

``MaskSchedule`` implements the inverse mask-rate recipe: high masking for the
first ``decay_start`` fraction of training, then a cosine decay to the final,
low rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
from torch import nn

__all__ = ["build_mirror_index", "MaskSchedule", "EEGMasker"]


def build_mirror_index(coords: torch.Tensor) -> torch.Tensor:
    """Nearest contralateral electrode for every channel.

    ``coords`` is ``(channels, 4)`` or a batch tensor whose first sample is
    used.  The map is forced to be an involution: non-mutual nearest neighbours
    become self-pairs, so a masked pair is always closed under the map.
    """
    if coords.dim() == 4:
        coords = coords[0, 0]
    elif coords.dim() == 3:
        coords = coords[0]
    if coords.dim() != 2 or coords.shape[-1] != 4:
        raise ValueError("coords must be (channels, 4)")
    channels = coords.shape[0]
    if channels == 0:
        return torch.empty(0, dtype=torch.long, device=coords.device)

    xyz = coords.detach().float()[:, :3]
    reflected = xyz.clone()
    reflected[:, 0] = -reflected[:, 0]
    mirror = torch.cdist(reflected, xyz).argmin(dim=1)
    index = torch.arange(channels, device=coords.device)
    mutual = mirror[mirror] == index
    return torch.where(mutual, mirror, index)


@dataclass
class MaskSchedule:
    """Inverse mask-rate schedule for token and channel ratios."""

    start_ratio: float = 0.5
    end_ratio: float = 0.15
    start_channel_ratio: float = 0.4
    end_channel_ratio: float = 0.1
    decay_start: float = 0.7

    def __post_init__(self):
        for name in (
            "start_ratio",
            "end_ratio",
            "start_channel_ratio",
            "end_channel_ratio",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0.0 <= self.decay_start < 1.0:
            raise ValueError("decay_start must be in [0, 1)")

    def at(
        self, step: int, total_steps: Optional[int] = None
    ) -> Tuple[float, float]:
        if total_steps is None or total_steps <= 0:
            return self.start_ratio, self.start_channel_ratio

        progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
        if progress <= self.decay_start:
            return self.start_ratio, self.start_channel_ratio

        local = (progress - self.decay_start) / (1.0 - self.decay_start)
        weight = 0.5 * (1.0 - math.cos(math.pi * local))
        return (
            self.start_ratio + (self.end_ratio - self.start_ratio) * weight,
            self.start_channel_ratio
            + (self.end_channel_ratio - self.start_channel_ratio) * weight,
        )


class EEGMasker(nn.Module):
    """Sample a mask on the device; no CPU round-trips besides span choice."""

    def __init__(
        self,
        span_choices: Sequence[int] = (2, 4, 8),
        span_prob: float = 0.5,
        channel_prob: float = 0.3,
        bilateral_prob: float = 0.2,
        # Signal-JEPA/SPERA spatial block masking: pick a random electrode and
        # hide all electrodes within ``spatial_radius`` metres.
        spatial_prob: float = 0.25,
        spatial_radius: float = 0.06,
        ratio_jitter: float = 0.0,
        channel_consistent: bool = False,
        exact_coverage: bool = False,
        # EEGPT-style channel-context recipe: 12/58 context channels, 50% of
        # time windows fully masked, and 20% of the remaining target channels
        # reconstructed (pretrain/engine_pretraining.py:92-114).
        context_channels: int = 0,
        whole_time_prob: float = 0.5,
        extra_target_ratio: float = 0.2,
        # S4 temporal guard gap (in patches): masked tokens within ``g`` patches
        # of any visible time step stay masked to the encoder (excluded from
        # attention) and are omitted from ``last_jepa_mask`` supervision.
        # 0 disables the guard gap and keeps legacy behavior bit-identical.
        temporal_guard_gap: int = 0,
        # 29M v0.2 mixed temporal mask recipe (strictly opt-in; 0.0 keeps
        # legacy behavior bit-identical). Only active when channel_consistent=True.
        guard_span_prob: float = 0.0,
        long_span_prob: float = 0.0,
        long_span_choices: Sequence[int] = (6, 7, 8),
        guard_gap_width: int = 1,
    ):
        super().__init__()
        if not span_choices or any(int(size) < 1 for size in span_choices):
            raise ValueError("span_choices must contain positive integers")
        probabilities = [
            float(span_prob),
            float(channel_prob),
            float(bilateral_prob),
            float(spatial_prob),
        ]
        if any(value < 0 for value in probabilities) or sum(probabilities) <= 0:
            raise ValueError("strategy probabilities must be non-negative")
        if float(spatial_radius) <= 0:
            raise ValueError("spatial_radius must be positive")
        if not 0.0 <= ratio_jitter <= 1.0:
            raise ValueError("ratio_jitter must be in [0, 1]")
        if int(context_channels) < 0:
            raise ValueError("context_channels must be >= 0")
        if not 0.0 <= float(whole_time_prob) <= 1.0:
            raise ValueError("whole_time_prob must be in [0, 1]")
        if not 0.0 <= float(extra_target_ratio) <= 1.0:
            raise ValueError("extra_target_ratio must be in [0, 1]")
        if int(temporal_guard_gap) < 0:
            raise ValueError("temporal_guard_gap must be >= 0")
        if not 0.0 <= float(guard_span_prob) <= 1.0:
            raise ValueError("guard_span_prob must be in [0, 1]")
        if not 0.0 <= float(long_span_prob) <= 1.0:
            raise ValueError("long_span_prob must be in [0, 1]")
        if float(guard_span_prob) + float(long_span_prob) > 1.0 + 1e-8:
            raise ValueError("guard_span_prob + long_span_prob must be <= 1")
        if not long_span_choices or any(int(size) < 1 for size in long_span_choices):
            raise ValueError("long_span_choices must contain positive integers")
        if int(guard_gap_width) < 1:
            raise ValueError("guard_gap_width must be >= 1")
        total = sum(probabilities)

        self.span_choices = tuple(int(size) for size in span_choices)
        self.span_prob = probabilities[0] / total
        self.channel_prob = probabilities[1] / total
        self.bilateral_prob = probabilities[2] / total
        self.spatial_prob = probabilities[3] / total
        self.spatial_radius = float(spatial_radius)
        # TSPulse "var_hybrid": jitter the scheduled ratio per batch instead of
        # training against a perfectly deterministic curriculum.
        self.ratio_jitter = float(ratio_jitter)
        # TSPulse channel_consistent_masking: force whole-time-block masks,
        # identical across channels.
        self.channel_consistent = bool(channel_consistent)
        # Random span starts overlap, so a 50% budget lands at ~42% realized
        # coverage.  Opt in to disjoint spans to hit the budget exactly.
        self.exact_coverage = bool(exact_coverage)
        self.context_channels = int(context_channels)
        self.whole_time_prob = float(whole_time_prob)
        self.extra_target_ratio = float(extra_target_ratio)
        self.temporal_guard_gap = int(temporal_guard_gap)
        self.guard_span_prob = float(guard_span_prob)
        self.long_span_prob = float(long_span_prob)
        self.long_span_choices = tuple(int(size) for size in long_span_choices)
        self.guard_gap_width = int(guard_gap_width)
        self.last_ratio = 0.0
        self.last_channel_ratio = 0.0
        self.last_actual_mask_ratio = 0.0
        self.last_actual_jepa_target_ratio = 0.0
        self.last_visible_ratio = 0.0
        self.last_guard_fallback_ratio = 0.0
        self.last_fully_masked_time_ratio = 0.0
        self.last_mode_sample_fractions: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self.last_mode_target_fractions: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self.last_effective_target_tokens: int = 0
        self.last_guard_min_context_dist_min: float = 0.0
        self.last_guard_min_context_dist_mean: float = 0.0
        self.last_guard_has_rows: bool = False
        # Set by the channel-context mode; ``None`` means the reconstruction
        # objective should use the ordinary mask.
        self.last_reconstruct_mask: Optional[torch.Tensor] = None
        # Set when temporal_guard_gap > 0 or mixed guard/long mask is active.
        self.last_jepa_mask: Optional[torch.Tensor] = None
        # Per-sample mode ids (0=orig, 1=guard, 2=long) when mixed mask is active.
        self.last_mask_modes: Optional[torch.Tensor] = None
        self.register_buffer(
            "probs",
            torch.tensor(
                [
                    self.span_prob,
                    self.channel_prob,
                    self.bilateral_prob,
                    self.spatial_prob,
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "mirror_index", torch.empty(0, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "positions", torch.empty(0, 3), persistent=False
        )

    @torch.no_grad()
    def set_coords(self, coords: torch.Tensor) -> None:
        """Cache electrode geometry for bilateral and spatial masks."""
        mirror = build_mirror_index(coords).to(self.probs.device)
        self.mirror_index = mirror
        if coords.dim() == 4:
            coords = coords[0, 0]
        elif coords.dim() == 3:
            coords = coords[0]
        if coords.dim() != 2 or coords.shape[-1] != 4:
            raise ValueError("coords must be (channels, 4)")
        self.positions = coords.detach().float()[:, :3].to(self.probs.device)

    def _disjoint_starts(
        self, batch, times, span_len, num_spans, generator, device
    ):
        """Sample span starts that do not overlap (best effort, exact if it fits)."""
        span_len = max(1, min(int(span_len), int(times)))
        max_spans = max(1, int(times) // span_len)
        num_spans = max(1, min(int(num_spans), max_spans))
        starts = torch.empty(batch, num_spans, dtype=torch.long, device=device)
        for b in range(batch):
            chosen: list[int] = []
            for slot in range(num_spans):
                for _attempt in range(32):
                    candidate = int(
                        torch.randint(
                            0, times - span_len + 1, (1,), device=device,
                            generator=generator,
                        ).item()
                    )
                    if all(
                        candidate + span_len <= other
                        or candidate >= other + span_len
                        for other in chosen
                    ):
                        break
                chosen.append(candidate)
            starts[b] = torch.tensor(chosen, device=device)
        return starts

    def _span_mask(
        self,
        batch,
        times,
        channels,
        ratio,
        generator,
        device,
        span_choices: Optional[Sequence[int]] = None,
    ):
        if ratio <= 0.0:
            return torch.zeros(
                batch, times, channels, dtype=torch.bool, device=device
            )
        choices = self.span_choices if span_choices is None else tuple(int(s) for s in span_choices)
        span_len = choices[
            int(
                torch.randint(
                    len(choices),
                    (1,),
                    device=device,
                    generator=generator,
                ).item()
            )
        ]
        span_len = min(span_len, times)
        num_spans = max(1, int(round(ratio * times / span_len)))
        if self.exact_coverage:
            starts = self._disjoint_starts(
                batch, times, span_len, num_spans, generator, device
            )
        else:
            starts = torch.randint(
                0,
                times - span_len + 1,
                (batch, num_spans),
                device=device,
                generator=generator,
            )
        index = torch.arange(times, device=device).view(1, 1, times)
        covered = (
            (index >= starts[..., None])
            & (index < starts[..., None] + span_len)
        ).any(dim=1)
        return covered[:, :, None].expand(batch, times, channels)

    def _channel_mask(
        self, batch, times, channels, ratio, generator, device, valid
    ):
        count = max(0, min(channels - 1, int(round(ratio * channels))))
        if count == 0:
            return torch.zeros(
                batch, times, channels, dtype=torch.bool, device=device
            )
        scores = torch.rand(batch, channels, device=device, generator=generator)
        eligible = valid.any(dim=1)
        scores = torch.where(
            eligible, scores, torch.full_like(scores, -1.0)
        )
        selected = torch.zeros(
            batch, channels, dtype=torch.bool, device=device
        )
        selected.scatter_(1, scores.topk(count, dim=1).indices, True)
        return selected[:, None, :].expand(batch, times, channels)

    @torch.no_grad()
    def _resolve_geometry(
        self,
        coords: Optional[torch.Tensor],
        valid: torch.Tensor,
        batch: int,
        channels: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if coords is None:
            return self.mirror_index, self.positions
        if coords.dim() == 4:
            xyz = coords[:, 0, :, :3]
        elif coords.dim() == 3:
            xyz = coords[:, :, :3]
        elif coords.dim() == 2:
            xyz = coords[None, :, :3].expand(batch, -1, -1)
        else:
            raise ValueError(
                "coords must be (C, 4), (B, C, 4) or (B, T, C, 4)"
            )
        xyz = xyz.detach().to(device=device, dtype=torch.float32)
        if tuple(xyz.shape) != (batch, channels, 3):
            raise ValueError("coords shape does not match valid")
        if channels == 0:
            return (
                torch.empty(batch, 0, dtype=torch.long, device=device),
                xyz,
            )
        eligible = valid.any(dim=1)
        reflected = xyz.clone()
        reflected[..., 0] = -reflected[..., 0]
        dist = torch.cdist(reflected, xyz)
        dist = dist.masked_fill(~eligible[:, None, :], float("inf"))
        mirror = dist.argmin(dim=-1)
        index = (
            torch.arange(channels, device=device)
            .view(1, channels)
            .expand(batch, channels)
        )
        back = torch.gather(mirror, 1, mirror)
        mirror = torch.where((back == index) & eligible, mirror, index)
        return mirror, xyz

    def _bilateral_mask(
        self,
        batch,
        times,
        channels,
        ratio,
        generator,
        device,
        valid,
        mirror: Optional[torch.Tensor] = None,
    ):
        if mirror is None:
            mirror = self.mirror_index
        has_1d = mirror.dim() == 1 and mirror.numel() == channels
        has_2d = mirror.dim() == 2 and tuple(mirror.shape) == (batch, channels)
        if (not has_1d and not has_2d) or channels < 2:
            return self._channel_mask(
                batch, times, channels, ratio, generator, device, valid
            )
        pairs = int(round(ratio * channels / 2))
        pairs = max(0, min(channels // 2, pairs))
        if pairs == 0:
            return torch.zeros(
                batch, times, channels, dtype=torch.bool, device=device
            )

        scores = torch.rand(batch, channels, device=device, generator=generator)
        eligible = valid.any(dim=1)
        scores = torch.where(
            eligible, scores, torch.full_like(scores, -1.0)
        )
        seeds = scores.topk(pairs, dim=1).indices
        selected = torch.zeros(
            batch, channels, dtype=torch.bool, device=device
        )
        selected.scatter_(1, seeds, True)
        mirror = mirror.to(device=device)
        mirrored = (
            mirror[seeds] if has_1d else torch.gather(mirror, 1, seeds)
        )
        selected.scatter_(1, mirrored, True)

        span_len = min(
            self.span_choices[
                int(
                    torch.randint(
                        len(self.span_choices),
                        (1,),
                        device=device,
                        generator=generator,
                    ).item()
                )
            ],
            times,
        )
        start = torch.randint(
            0,
            times - span_len + 1,
            (batch,),
            device=device,
            generator=generator,
        )
        index = torch.arange(times, device=device).view(1, times)
        span = (index >= start[:, None]) & (index < start[:, None] + span_len)
        return selected[:, None, :] & span[:, :, None]

    def _spatial_mask(
        self,
        batch,
        times,
        channels,
        generator,
        device,
        valid,
        positions: Optional[torch.Tensor] = None,
    ):
        """Mask a random electrode and its scalp-radius neighbourhood.

        This follows the spatial block masks of Signal-JEPA
        (arXiv:2403.11772) and SPERA (arXiv:2610.10571): all time windows of
        the selected electrodes are hidden, so the model must infer them from
        the surrounding topology.
        """
        if positions is None:
            positions = self.positions
        has_2d = positions.dim() == 2 and tuple(positions.shape) == (
            channels,
            3,
        )
        has_3d = positions.dim() == 3 and tuple(positions.shape) == (
            batch,
            channels,
            3,
        )
        if (not has_2d and not has_3d) or channels < 2:
            return self._channel_mask(
                batch, times, channels, 0.3, generator, device, valid
            )
        pos = positions.to(device=device, dtype=torch.float32)
        if has_2d:
            pos = pos[None, :, :].expand(batch, -1, -1)
        eligible = valid.any(dim=1)
        scores = torch.rand(batch, channels, device=device, generator=generator)
        scores = torch.where(
            eligible, scores, torch.full_like(scores, -1.0)
        )
        centers = scores.argmax(dim=1)
        center_pos = pos[torch.arange(batch, device=device), centers]
        distances = (pos - center_pos[:, None, :]).norm(dim=-1)
        selected = (distances <= self.spatial_radius) & eligible
        # Leave at least one visible electrode whenever the montage allows it.
        too_many = selected.sum(dim=1) >= eligible.sum(dim=1)
        if bool(too_many.any()):
            farthest = distances.masked_fill(~selected, -1.0).argmax(dim=1)
            selected[too_many, farthest[too_many]] = False
        return selected[:, None, :].expand(batch, times, channels)

    @staticmethod
    def _ensure_visible(mask, valid, generator):
        visible = valid & ~mask
        empty = ~visible.flatten(1).any(dim=1)
        if not bool(empty.any()):
            return mask

        scores = torch.rand(mask.shape, device=mask.device, generator=generator)
        scores = torch.where(valid, scores, torch.full_like(scores, -1.0))
        index = scores.flatten(1).argmax(dim=1, keepdim=True)
        flat = mask.flatten(1)
        flat[empty] = flat[empty].scatter(1, index[empty], False)
        return flat.view_as(mask)

    @staticmethod
    def _ensure_target(mask, valid, generator):
        """Keep at least one target token per sample with real tokens."""
        has_target = mask.flatten(1).any(dim=1)
        valid_count = valid.flatten(1).sum(dim=1)
        # A single-channel sample cannot provide both a visible context token
        # and a target token; keep the visible-token invariant instead.
        missing = (valid_count > 1) & ~has_target
        if not bool(missing.any()):
            return mask
        scores = torch.rand(mask.shape, device=mask.device, generator=generator)
        scores = torch.where(valid, scores, torch.full_like(scores, -1.0))
        index = scores.flatten(1).argmax(dim=1, keepdim=True)
        flat = mask.flatten(1)
        flat[missing] = flat[missing].scatter(1, index[missing], True)
        return flat.view_as(mask)

    @torch.no_grad()
    def _channel_context_mask(
        self,
        valid: torch.Tensor,
        generator: Optional[torch.Generator],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """EEGPT channel-context mask plus its sparse reconstruction target.

        Every non-target time window keeps ``context_channels`` valid
        electrodes and masks the rest.  A target time window masks every valid
        electrode.  The reconstruction mask covers all target time windows and
        only ``extra_target_ratio`` of the masked channels in context windows.
        """
        batch, times, channels = valid.shape
        device = valid.device
        if batch == 0 or times == 0 or channels == 0:
            empty = torch.zeros_like(valid)
            return empty, empty.clone()

        whole = torch.rand(
            batch, times, device=device, generator=generator
        ) < self.whole_time_prob
        if times == 1:
            # With one time window there is no way to keep both a context and a
            # fully-masked target window; keep channel-level context instead.
            whole.zero_()
        else:
            all_whole = whole.all(dim=1)
            if bool(all_whole.any()):
                choice = torch.randint(
                    times,
                    (batch,),
                    device=device,
                    generator=generator,
                )
                whole[all_whole, choice[all_whole]] = False

        valid_count = valid.sum(dim=-1)
        # Leave at least one target token in every context window.
        context_count = torch.full(
            (batch, times),
            self.context_channels,
            dtype=torch.long,
            device=device,
        )
        context_count = torch.minimum(
            context_count, (valid_count - 1).clamp_min(0)
        )
        context_count = torch.where(
            whole, torch.zeros_like(context_count), context_count
        )

        # top-k selection without a per-row loop: rank a random score tensor.
        scores = torch.rand(
            batch, times, channels, device=device, generator=generator
        )
        scores = torch.where(valid, scores, torch.full_like(scores, -1.0))
        order = torch.argsort(scores, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(
            -1,
            order,
            torch.arange(channels, device=device).expand_as(order),
        )
        context = (ranks < context_count.unsqueeze(-1)) & valid
        mask = valid & ~context

        mask = self._ensure_visible(mask, valid, generator)
        mask = self._ensure_target(mask, valid, generator)

        reconstruct = mask & (
            torch.rand(
                batch, times, channels, device=device, generator=generator
            )
            < self.extra_target_ratio
        )
        # EEGPT reconstructs every masked channel in a fully-targeted window.
        reconstruct = torch.where(whole[:, :, None], mask, reconstruct)
        reconstruct = reconstruct & mask & valid
        return mask, reconstruct

    @torch.no_grad()
    def forward(
        self,
        valid: torch.Tensor,
        ratio: float,
        channel_ratio: float,
        generator: Optional[torch.Generator] = None,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if valid.dim() != 3:
            raise ValueError("valid must be (batch, time_windows, channels)")
        if valid.dtype != torch.bool:
            raise TypeError("valid must be a boolean tensor")
        ratio = float(ratio)
        channel_ratio = float(channel_ratio)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("ratio must be in [0, 1]")
        if not 0.0 <= channel_ratio <= 1.0:
            raise ValueError("channel_ratio must be in [0, 1]")

        # Reset first: a previous channel-context batch must not leak its
        # sparse reconstruction support into a regular mask.
        self.last_reconstruct_mask = None
        self.last_jepa_mask = None
        self.last_mask_modes = None
        self.last_actual_jepa_target_ratio = 0.0
        self.last_visible_ratio = 0.0
        self.last_guard_fallback_ratio = 0.0
        self.last_mode_sample_fractions = (1.0, 0.0, 0.0)
        self.last_mode_target_fractions = (1.0, 0.0, 0.0)
        self.last_effective_target_tokens = 0
        self.last_guard_min_context_dist_min = 0.0
        self.last_guard_min_context_dist_mean = 0.0
        self.last_guard_has_rows = False
        # Which strategy produced this batch (0 span, 1 channel, 2 bilateral,
        # 3 spatial, None for the forced span / channel-context paths).
        self.last_choice = None
        batch, times, channels = valid.shape
        device = valid.device
        if batch == 0 or times == 0 or channels == 0:
            return torch.zeros_like(valid)

        # TSPulse "var_hybrid": sample the ratio around the scheduled value.
        if self.ratio_jitter > 0:
            low = 1.0 - self.ratio_jitter
            high = 1.0 + self.ratio_jitter
            factors = torch.rand(2, device=device, generator=generator)
            factors = low + factors * (high - low)
            ratio = float(min(max(ratio * float(factors[0]), 0.0), 1.0))
            channel_ratio = float(
                min(max(channel_ratio * float(factors[1]), 0.0), 1.0)
            )
        self.last_ratio = ratio
        self.last_channel_ratio = channel_ratio

        # EEGPT channel-context mode owns the mask support; the scheduled
        # token/channel ratios are logged but not used to choose electrodes.
        mixed_modes: Optional[torch.Tensor] = None
        if self.context_channels > 0:
            mask, reconstruct = self._channel_context_mask(valid, generator)
            self.last_reconstruct_mask = reconstruct
        elif self.channel_consistent:
            if self.guard_span_prob > 0.0 or self.long_span_prob > 0.0:
                p_orig = max(0.0, 1.0 - self.guard_span_prob - self.long_span_prob)
                mode_probs = torch.tensor(
                    [p_orig, self.guard_span_prob, self.long_span_prob],
                    dtype=torch.float32,
                    device=device,
                )
                mixed_modes = torch.multinomial(
                    mode_probs, batch, replacement=True, generator=generator
                )
                span_orig = self._span_mask(
                    batch, times, channels, ratio, generator, device,
                    span_choices=self.span_choices,
                )
                span_long = self._span_mask(
                    batch, times, channels, ratio, generator, device,
                    span_choices=self.long_span_choices,
                )
                span = torch.where((mixed_modes == 2)[:, None, None], span_long, span_orig)
                mask = self._ensure_visible(span & valid, valid, generator)
                self.last_mask_modes = mixed_modes
            else:
                span = self._span_mask(
                    batch, times, channels, ratio, generator, device
                )
                mask = self._ensure_visible(span & valid, valid, generator)
        else:
            mirror, positions = self._resolve_geometry(
                coords, valid, batch, channels, device
            )
            choice = torch.multinomial(
                self.probs, batch, replacement=True, generator=generator
            )
            self.last_choice = choice.detach().cpu()
            span = self._span_mask(
                batch, times, channels, ratio, generator, device
            )
            channel = self._channel_mask(
                batch, times, channels, channel_ratio, generator, device, valid
            )
            bilateral = self._bilateral_mask(
                batch,
                times,
                channels,
                channel_ratio,
                generator,
                device,
                valid,
                mirror=mirror,
            )
            spatial = self._spatial_mask(
                batch,
                times,
                channels,
                generator,
                device,
                valid,
                positions=positions,
            )
            mask = torch.where(
                (choice == 0)[:, None, None],
                span,
                torch.where(
                    (choice == 1)[:, None, None],
                    channel,
                    torch.where(
                        (choice == 2)[:, None, None], bilateral, spatial
                    ),
                ),
            )
            mask = self._ensure_visible(mask & valid, valid, generator)

        valid_total = valid.sum().clamp_min(1)
        self.last_actual_mask_ratio = float(
            (mask & valid).sum().float() / valid_total.float()
        )
        self.last_visible_ratio = float(
            (valid & ~mask).sum().float() / valid_total.float()
        )
        apply_guard_all = self.temporal_guard_gap > 0 and mixed_modes is None
        apply_guard_mixed = mixed_modes is not None
        if apply_guard_all or apply_guard_mixed:
            g = self.temporal_guard_gap if apply_guard_all else self.guard_gap_width
            jepa_mask = (mask & valid).clone()
            guard_rows = (
                torch.ones(batch, dtype=torch.bool, device=device)
                if apply_guard_all
                else (mixed_modes == 1)
            )
            fallbacks = 0
            if bool(guard_rows.any()):
                vis_t = (valid & ~mask).any(dim=-1)  # (B, T)
                near_vis_t = vis_t.clone()
                for off in range(1, g + 1):
                    if off >= times:
                        break
                    near_vis_t[:, off:] |= vis_t[:, :-off]
                    near_vis_t[:, :-off] |= vis_t[:, off:]
                eroded = mask & valid & (~near_vis_t[:, :, None])
                jepa_mask = torch.where(guard_rows[:, None, None], eroded, jepa_mask)
                # Safety fallback on very short sequences (e.g., T <= 2*g):
                # keep the masked time step(s) farthest from any visible step.
                has_masked = guard_rows & (mask & valid).flatten(1).any(dim=1)
                empty_jepa = has_masked & ~jepa_mask.flatten(1).any(dim=1)
                if bool(empty_jepa.any()):
                    t_idx = torch.arange(times, device=device, dtype=torch.float32)
                    for b in torch.nonzero(empty_jepa, as_tuple=False).squeeze(-1).tolist():
                        v_pos = torch.nonzero(vis_t[b], as_tuple=False).squeeze(-1).float()
                        m_t = (mask[b] & valid[b]).any(dim=-1)
                        if v_pos.numel() == 0:
                            jepa_mask[b] = mask[b] & valid[b]
                        else:
                            dists = (t_idx[:, None] - v_pos[None, :]).abs().min(dim=-1).values
                            dists = torch.where(m_t, dists, torch.full_like(dists, -1.0))
                            t_far = int(dists.argmax().item())
                            jepa_mask[b, t_far, :] = mask[b, t_far, :] & valid[b, t_far, :]
                        fallbacks += 1
            self.last_jepa_mask = jepa_mask
            self.last_actual_jepa_target_ratio = float(
                jepa_mask.sum().float() / valid_total.float()
            )
            denom_rows = float(max(int(guard_rows.sum().item()), 1)) if apply_guard_mixed else float(max(batch, 1))
            self.last_guard_fallback_ratio = float(fallbacks) / denom_rows
            if bool(guard_rows.any()):
                vis_t_stat = (valid & ~mask).any(dim=-1)
                tgt_t_stat = jepa_mask.any(dim=-1)
                min_dists = []
                for b in torch.nonzero(guard_rows, as_tuple=False).squeeze(-1).tolist():
                    v_pos = torch.nonzero(vis_t_stat[b], as_tuple=False).squeeze(-1).float()
                    t_pos = torch.nonzero(tgt_t_stat[b], as_tuple=False).squeeze(-1).float()
                    if v_pos.numel() > 0 and t_pos.numel() > 0:
                        d = (t_pos[:, None] - v_pos[None, :]).abs().min(dim=-1).values.min()
                        min_dists.append(float(d.item()))
                if min_dists:
                    self.last_guard_has_rows = True
                    self.last_guard_min_context_dist_min = float(min(min_dists))
                    self.last_guard_min_context_dist_mean = float(sum(min_dists) / len(min_dists))
        else:
            self.last_actual_jepa_target_ratio = self.last_actual_mask_ratio
        eff_mask = self.last_jepa_mask if self.last_jepa_mask is not None else (mask & valid)
        eff_total = int(eff_mask.sum().item())
        self.last_effective_target_tokens = eff_total
        if mixed_modes is not None:
            s_fracs = tuple(float((mixed_modes == m).float().mean().item()) for m in (0, 1, 2))
            self.last_mode_sample_fractions = s_fracs
            denom_eff = float(max(eff_total, 1))
            t_fracs = tuple(
                float(eff_mask[mixed_modes == m].sum().item()) / denom_eff if eff_total > 0 else 0.0
                for m in (0, 1, 2)
            )
            self.last_mode_target_fractions = t_fracs
        elif apply_guard_all:
            self.last_mode_sample_fractions = (0.0, 1.0, 0.0)
            self.last_mode_target_fractions = (0.0, 1.0, 0.0) if eff_total > 0 else (0.0, 0.0, 0.0)
        else:
            self.last_mode_sample_fractions = (1.0, 0.0, 0.0)
            self.last_mode_target_fractions = (1.0, 0.0, 0.0) if eff_total > 0 else (0.0, 0.0, 0.0)
        valid_per_t = valid.sum(dim=-1)
        has_valid_t = valid_per_t > 0
        fully_masked_t = ((mask & valid).sum(dim=-1) == valid_per_t) & has_valid_t
        self.last_fully_masked_time_ratio = float(
            fully_masked_t.sum().float()
            / has_valid_t.sum().clamp_min(1).float()
        )
        return mask
