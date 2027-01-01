"""Pretraining objective orchestration for the EEG backbone.

The trunk is intentionally duck-typed: it receives per-token patches
``(B, N, patch_len)``, per-token coordinates ``(B, N, 4)``, an optional
time-major token mask ``(B, N)`` and the ``grid=(T_w, C)`` layout, and returns a
sequence of hidden states (or an object with ``.hidden_states``) ordered by
depth.  The objective itself only owns heads and losses, so it can be tested
with a tiny dummy trunk before the real encoder lands.

Token order is time-major: ``n = t * C + c``.  ``mask=True`` means "masked"
(the online trunk must replace it with its mask token and exclude it from
attention); the EMA target always sees the full, unmasked input.

JEPA latent prediction is the default objective.  Input-space reconstruction
(CFM/MAE/quantile/FFT), contrastive and subject heads are opt-in diagnostics
with zero default weight; no discrete VQ tokenizer or LLM head is used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .capacity import (
    CAPACITY_DIAGNOSTIC_KEYS,
    capacity_report,
    capacity_rows,
    sample_indices,
    regularizer_zero_value,
    sadl_excitation_loss,
)
from .ema import EMATarget
from .model import LUNAEGNeoBERT
from .heads import (
    CFMHead,
    DiCTTransform,
    FFTMagnitudeHead,
    LatentPredictor,
    PatchDecoder,
    Pooler,
    ProjectionHead,
    QuantileDecoder,
    StimulusHead,
    SubjectAdversary,
    SummaryPredictor,
    dict_loss,
    make_patch_window,
    pinball_loss,
    sigreg_loss,
    stimulus_loss,
    vicreg_loss,
    weighted_reconstruction_loss,
)

__all__ = ["EEGBatch", "representation_diagnostics", "EEGPretrainObjective"]


@dataclass
class EEGBatch:
    """Tokenised batch consumed by :class:`EEGPretrainObjective`.

    ``patches``: ``(B, T_w, C, patch_len)`` standardised raw patches.
    ``coords``: ``(B, T_w, C, 4)`` with ``(x, y, z)`` in metres and ``t`` in
    seconds relative to the window centre.
    ``mask``: ``(B, T_w, C)`` or ``(B, T_w * C)`` boolean, ``True`` = masked.
    ``valid``: same shape, ``True`` = real token (padding is ``False``).
    ``stimulus``: ``(B, stimulus_dim)`` frozen extractor features for the
    window's time-locked stimulus, plus ``(B,)`` boolean ``stimulus_valid``.
    Windows from studies without a stimulus carry no row and are skipped.
    """

    patches: torch.Tensor
    coords: torch.Tensor
    mask: torch.Tensor
    valid: Optional[torch.Tensor] = None
    # Sparse reconstruction support (EEGPT mask_y).  When omitted, every
    # masked token is reconstructed.  It must be a subset of ``mask``.
    reconstruct_mask: Optional[torch.Tensor] = None
    # S4 temporal guard gap JEPA target mask (strict subset of ``mask & valid``).
    # When omitted, JEPA supervises all masked valid tokens.
    jepa_mask: Optional[torch.Tensor] = None
    # 29M v0.2 mixed temporal mask mode per sample (0=orig, 1=guard, 2=long).
    mask_modes: Optional[torch.Tensor] = None
    patches2: Optional[torch.Tensor] = None
    coords2: Optional[torch.Tensor] = None
    subject_ids: Optional[torch.Tensor] = None
    stimulus: Optional[torch.Tensor] = None
    stimulus_valid: Optional[torch.Tensor] = None
    # Optional artifact-cleaned target view (EEG-X Denoising-JEPA): online
    # trunk sees noisy ``patches``, while EMA teacher & reconstruction heads
    # supervise against ``target_patches``.
    target_patches: Optional[torch.Tensor] = None


def _as_states(output) -> Tuple[torch.Tensor, ...]:
    if isinstance(output, torch.Tensor):
        raise TypeError(
            "trunk must return a sequence of hidden states, not a single tensor"
        )
    states = getattr(output, "hidden_states", output)
    return tuple(states)


def _empty_repr_diagnostics(device: torch.device) -> Dict[str, torch.Tensor]:
    zero = torch.zeros((), device=device, dtype=torch.float32)
    return {
        "repr_std_mean": zero,
        "repr_std_min": zero,
        "repr_eff_rank": zero,
        "online_target_cos": zero,
        "teacher_std_mean": zero,
        "teacher_std_min": zero,
        "student_feature_norm": zero,
        "teacher_feature_norm": zero,
        "mean_pairwise_cosine": zero,
        "temporal_centered_std": zero,
        "temporal_variance": zero,
        "channel_wise_variance": zero,
        "stem_e_iso": zero,
        "stem_pr": zero,
        "stem_top1_energy": zero,
        "stem_dc_share": zero,
        "stem_mu_share": zero,
        "stem_beta_share": zero,
        "stem_edge_share": zero,
        "stem_dc_gate": torch.ones((), device=device, dtype=torch.float32),
        "stem_linear_rms": zero,
        "stem_conv_rms": zero,
        "stem_spectral_rms": zero,
    }


@torch.no_grad()
def _stem_branch_rms(
    trunk: nn.Module,
    tokens: torch.Tensor,
    valid: torch.Tensor,
    max_tokens: int = 2048,
) -> Dict[str, torch.Tensor]:
    """Read-only per-branch output RMS on up to ``max_tokens`` valid tokens."""
    zero = torch.zeros((), device=tokens.device, dtype=torch.float32)
    out = {
        "stem_linear_rms": zero,
        "stem_conv_rms": zero,
        "stem_spectral_rms": zero,
    }
    stem = getattr(trunk, "stem", None)
    if stem is None:
        return out
    flat_valid = valid.reshape(-1)
    flat_tok = tokens.reshape(-1, tokens.shape[-1])
    if not bool(flat_valid.any()):
        return out
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        x = flat_tok[flat_valid].float()
        if x.shape[0] > max_tokens:
            stride = max(1, x.shape[0] // max_tokens)
            x = x[::stride][:max_tokens]
        if getattr(stem, "patch_norm", False):
            x = F.layer_norm(x, (x.shape[-1],))

        proj = getattr(stem, "proj", None)
        if proj is not None:
            if hasattr(proj, "effective_weight"):
                w = proj.effective_weight().detach().float()
                b = proj.bias.detach().float() if getattr(proj, "bias", None) is not None else None
            else:
                w = proj.weight.detach().float()
                b = proj.bias.detach().float() if getattr(proj, "bias", None) is not None else None
            h_lin = F.linear(x, w, b)
            out["stem_linear_rms"] = h_lin.pow(2).mean().sqrt().detach()

        conv_branches = getattr(stem, "conv_branches", None)
        conv_proj = getattr(stem, "conv_proj", None)
        if conv_branches is not None and conv_proj is not None:
            xc = x.unsqueeze(1)
            pooled = []
            for br in conv_branches:
                bw = br.weight.detach().float()
                bb = br.bias.detach().float() if br.bias is not None else None
                feat = F.gelu(F.conv1d(xc, bw, bb, stride=br.stride, padding=br.padding, dilation=br.dilation, groups=br.groups))
                pooled.append(feat.mean(dim=-1))
                pooled.append(feat.amax(dim=-1))
            cf = torch.cat(pooled, dim=-1)
            cw = conv_proj.weight.detach().float()
            cb = conv_proj.bias.detach().float() if conv_proj.bias is not None else None
            h_conv = F.linear(cf, cw, cb)
            out["stem_conv_rms"] = h_conv.pow(2).mean().sqrt().detach()

        spec_proj = getattr(stem, "spec_proj", None)
        spec_norm = getattr(stem, "spec_norm", None)
        if spec_proj is not None and spec_norm is not None:
            spec = torch.log1p(torch.fft.rfft(x, dim=-1).abs())
            sn = F.layer_norm(
                spec,
                spec_norm.normalized_shape,
                spec_norm.weight.detach().float() if spec_norm.weight is not None else None,
                spec_norm.bias.detach().float() if spec_norm.bias is not None else None,
                spec_norm.eps,
            )
            sw = spec_proj.weight.detach().float()
            sb = spec_proj.bias.detach().float() if spec_proj.bias is not None else None
            h_spec = F.linear(sn, sw, sb)
            out["stem_spectral_rms"] = h_spec.pow(2).mean().sqrt().detach()
    return out


def _stem_proj_effective_weight(trunk: nn.Module) -> Tuple[Optional[torch.Tensor], Optional[nn.Module]]:
    stem = getattr(trunk, "stem", None)
    proj = getattr(stem, "proj", None) if stem is not None else None
    if proj is None:
        return None, None
    if hasattr(proj, "effective_weight"):
        return proj.effective_weight(), proj
    weight = getattr(proj, "weight", None)
    return weight, proj


def _stem_spectral_metrics(
    w: torch.Tensor,
    proj: Optional[nn.Module],
    *,
    iso_target: float,
    compute_diag: bool,
    need_grad: bool,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute S2 isotropic Gram hinge penalty and Parseval stem diagnostics."""
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx, torch.autocast(device_type=w.device.type, enabled=False):
        wf = w.float()
        p_dim = int(wf.shape[1])
        g = wf.t() @ wf
        alpha = g.trace() / float(max(p_dim, 1))
        eye = torch.eye(p_dim, device=wf.device, dtype=torch.float32)
        denom = alpha * (float(p_dim) ** 0.5) + 1e-8
        e_iso = (g - alpha * eye).norm(p="fro") / denom
        iso_loss = F.relu(e_iso - float(iso_target)).pow(2)

    diag: Dict[str, torch.Tensor] = {}
    if compute_diag:
        with torch.no_grad():
            wd = wf.detach()
            p_dim = int(wd.shape[1])
            e_iso_d = e_iso.detach()
            w_sq = wd.pow(2).sum().clamp_min(1e-8)
            dc_e = wd.sum(dim=1).pow(2).sum() / float(max(p_dim, 1))
            edge_n = min(16, p_dim // 4)
            if edge_n > 0:
                edge_e = wd[:, :edge_n].pow(2).sum() + wd[:, -edge_n:].pow(2).sum()
            else:
                edge_e = wd.new_zeros(())
            gate_val = (
                proj.dc_gate_value().detach().float()
                if (proj is not None and hasattr(proj, "dc_gate_value"))
                else wd.new_ones(())
            )
            diag = {
                "stem_e_iso": e_iso_d,
                "stem_pr": wd.new_tensor(float(p_dim)) / (1.0 + e_iso_d.pow(2)),
                "stem_dc_share": dc_e / w_sq,
                "stem_edge_share": edge_e / w_sq,
                "stem_dc_gate": gate_val,
            }
            # Exact one-sided Parseval SVD spectrum (top-1 energy, Mu 8-13 Hz, Beta 13-30 Hz).
            try:
                _u, sv, vt = torch.linalg.svd(wd, full_matrices=False)
                ev = sv.pow(2)
                ev_sum = ev.sum().clamp_min(1e-8)
                top1 = ev[0] / ev_sum
                vf = torch.fft.rfft(vt, dim=-1, norm="ortho")
                pwr = vf.abs().pow(2)
                if p_dim > 2:
                    if p_dim % 2 == 0:
                        pwr[:, 1:-1] = pwr[:, 1:-1] * 2.0
                    else:
                        pwr[:, 1:] = pwr[:, 1:] * 2.0
                weighted = (ev.unsqueeze(1) * pwr).sum(dim=0)
                w_tot = weighted.sum().clamp_min(1e-8)
                freqs = torch.fft.rfftfreq(p_dim, d=1.0 / 256.0).to(device=wd.device)
                mu_s = weighted[(freqs >= 8.0) & (freqs < 13.0)].sum() / w_tot
                beta_s = weighted[(freqs >= 13.0) & (freqs < 30.0)].sum() / w_tot
            except RuntimeError:
                top1 = wd.new_zeros(())
                mu_s = wd.new_zeros(())
                beta_s = wd.new_zeros(())
            diag["stem_top1_energy"] = top1
            diag["stem_mu_share"] = mu_s
            diag["stem_beta_share"] = beta_s
    return iso_loss, diag


def _masked_axis_variance(
    values: torch.Tensor,
    mask: torch.Tensor,
    axis: int,
) -> torch.Tensor:
    """Mean variance along ``axis`` over slices with >=2 valid positions."""
    valid_f = mask.float().unsqueeze(-1)
    counts = valid_f.sum(dim=axis, keepdim=True)
    safe_counts = counts.clamp_min(1.0)
    mean = (values * valid_f).sum(dim=axis, keepdim=True) / safe_counts
    sq = ((values - mean) * valid_f).pow(2).sum(dim=axis, keepdim=True)
    has_pair = (counts >= 2.0).float()
    var = sq / (counts - 1.0).clamp_min(1.0)
    denom = (has_pair.sum() * values.shape[-1]).clamp_min(1.0)
    return (var * has_pair).sum() / denom


@torch.no_grad()
def representation_diagnostics(
    online: torch.Tensor,
    target: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    max_tokens: int = 2048,
    grid: Optional[Tuple[int, int]] = None,
) -> Dict[str, torch.Tensor]:
    """Compute anti-collapse diagnostics for JEPA representations.

    Returns detached fp32 scalar tensors:
    - ``repr_std_mean`` / ``repr_std_min``: mean and minimum per-dimension
      standard deviation of online token representations.
    - ``repr_eff_rank``: Roy-Vetterli effective rank ``exp(H(sigma))`` of
      centred online representations (ranges in ``[1, D]`` for non-zero
      features; drops sharply under dimensional collapse).
    - ``online_target_cos``: mean cosine similarity between online and target
      representations on the selected tokens.
    - ``teacher_std_mean`` / ``teacher_std_min``: per-dim std of unmasked
      target representations on valid tokens.
    - ``student_feature_norm`` / ``teacher_feature_norm``: mean token L2 norm.
    - ``mean_pairwise_cosine``: mean off-diagonal cosine among up to 256
      subsampled valid online token embeddings.
    - ``temporal_centered_std``, ``temporal_variance``,
      ``channel_wise_variance``: computed over valid tokens only when
      ``grid=(T_w, C)`` is provided (0 otherwise).
    """
    device = online.device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    out = _empty_repr_diagnostics(device)
    if valid is not None:
        mask = valid.to(device=device, dtype=torch.bool)
        if mask.shape != online.shape[:-1]:
            mask = mask.reshape(online.shape[:-1])
        x = online[mask].detach().float()
        y = target[mask].detach().float()
    else:
        mask = None
        x = online.detach().float().reshape(-1, online.shape[-1])
        y = target.detach().float().reshape(-1, target.shape[-1])

    n = x.shape[0]
    if n == 0:
        return out
    if max_tokens > 0 and n > max_tokens:
        stride = max(1, n // max_tokens)
        x = x[::stride]
        y = y[::stride]
        n = x.shape[0]

    cos = F.cosine_similarity(x, y, dim=-1).mean()
    out["online_target_cos"] = cos
    out["student_feature_norm"] = x.norm(dim=-1).mean()
    out["teacher_feature_norm"] = y.norm(dim=-1).mean()
    if n < 2:
        return out

    with torch.autocast(device_type=device.type, enabled=False):
        std = x.std(dim=0, unbiased=False)
        t_std = y.std(dim=0, unbiased=False)
        out["repr_std_mean"] = std.mean()
        out["repr_std_min"] = std.min()
        out["teacher_std_mean"] = t_std.mean()
        out["teacher_std_min"] = t_std.min()

        pw_n = min(n, 256)
        if pw_n >= 2:
            pw_stride = max(1, n // pw_n)
            pw = x[::pw_stride][:pw_n]
            pw = F.normalize(pw, dim=-1, eps=1e-8)
            gram = pw @ pw.t()
            m = gram.shape[0]
            out["mean_pairwise_cosine"] = (gram.sum() - gram.diagonal().sum()) / float(m * (m - 1))

        if grid is not None and online.ndim == 3:
            num_times, channels = int(grid[0]), int(grid[1])
            if num_times > 0 and channels > 0 and online.shape[1] == num_times * channels:
                bsz = online.shape[0]
                hid = online.shape[-1]
                o4 = online.detach().float().reshape(bsz, num_times, channels, hid)
                m3 = (
                    mask.reshape(bsz, num_times, channels)
                    if mask is not None
                    else torch.ones((bsz, num_times, channels), device=device, dtype=torch.bool)
                )
                out["temporal_variance"] = _masked_axis_variance(o4, m3, axis=1)
                out["channel_wise_variance"] = _masked_axis_variance(o4, m3, axis=2)
                m3_f = m3.float().unsqueeze(-1)
                t_counts = m3_f.sum(dim=1, keepdim=True)
                t_mean = (o4 * m3_f).sum(dim=1, keepdim=True) / t_counts.clamp_min(1.0)
                keep = m3 & (t_counts.squeeze(-1) >= 2.0)
                if int(keep.sum().item()) >= 2:
                    tc = (o4 - t_mean)[keep]
                    out["temporal_centered_std"] = tc.std(dim=0, unbiased=False).mean()

        centered = x - x.mean(dim=0, keepdim=True)
        if not bool(torch.isfinite(centered).all()):
            singular = None
        else:
            try:
                if centered.device.type == "mps":
                    # Move to CPU before casting to fp64, and cast back to fp32
                    # on CPU before moving to MPS (MPS rejects float64).
                    singular = (
                        torch.linalg.svdvals(centered.cpu().double())
                        .float()
                        .to(device)
                    )
                else:
                    singular = torch.linalg.svdvals(centered.float())
            except RuntimeError:
                singular = None
    if singular is not None:
        singular = singular.clamp_min(0.0)
        total = singular.sum()
    else:
        total = zero
    if singular is not None and float(total) > 1e-12:
        probs = singular / total
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
        eff_rank = entropy.exp()
    else:
        eff_rank = zero
    out["repr_eff_rank"] = eff_rank
    return out


class EEGPretrainObjective(nn.Module):
    """JEPA + optional CFM / MAE / contrastive / subject heads.

    Typical step::

        out = objective(batch, step=step, total_steps=total_steps)
        accelerator.backward(out["loss"])
        optimizer.step()
        scheduler.step()
        objective.update_ema(step=step, total_steps=total_steps)

    The EMA update must run after the optimizer step on every rank.  Under
    DeepSpeed ZeRO-2 call ``objective.target.update(params=<fp32 masters>)``
    instead of relying on the fp16 working parameters.
    """

    def __init__(
        self,
        trunk: nn.Module,
        hidden_size: int = 448,
        depths: Sequence[int] = (3, 7, 12),
        patch_len: int = 32,
        predictor_size: int = 256,
        num_subjects: int = 100,
        momentum: float = 0.999,
        final_momentum: float = 0.9999,
        # JEPA is the main objective.  Input-space reconstruction heads are
        # diagnostics/ablations only and default to zero weight.
        use_cfm: bool = False,
        use_decoder: bool = False,
        use_contrastive: bool = False,
        use_subject: bool = False,
        jepa_weight: float = 1.0,
        vicreg_weight: float = 0.05,
        cfm_weight: float = 0.0,
        mae_weight: float = 0.0,
        contrastive_weight: float = 0.1,
        subject_weight: float = 0.02,
        cfm_warmup_steps: int = 0,
        temperature: float = 0.2,
        # Overlap-aware patch loss (granite PatchTST-FM, modeling_patchtst_fm.py:219-245).
        patch_loss_windowing: str = "triangular",
        # Target-view augmentation (brain2qwerty_v2/augmentations.py:15-90).
        target_offset_sd: float = 0.0,
        target_noise_sd: float = 0.0,
        # Visible-token auxiliary loss (LaBraM symmetric loss,
        # engine_for_pretraining.py:100-118; TSPulse mask_and_full).
        visible_weight: float = 0.0,
        # Content-aware loss (BrainBERT, criterions/pretrain_masked_criterion.py:20-35).
        content_aware_alpha: float = 0.0,
        content_threshold: float = 1.0,
        # Staged losses (brain2qwerty_v2/config/xp_config.py:72-80).
        jepa_start_step: int = 0,
        cfm_start_step: int = 0,
        mae_start_step: int = 0,
        contrastive_start_step: int = 0,
        subject_start_step: int = 0,
        quantile_start_step: int = 0,
        fft_start_step: int = 0,
        renormalize_active: bool = False,
        # Quantile decoder (granite PatchTST-FM) and FFT magnitude head
        # (LaBraM / BrainBERT / TSPulse spectral target).
        use_quantile: bool = False,
        num_quantiles: int = 5,
        quantile_weight: float = 0.1,
        use_fft: bool = False,
        fft_weight: float = 0.1,
        # EEGPT predictor -> reconstructor skip (pretrain/engine_pretraining.py:
        # 132-138: comb_z is context summaries + predicted target summaries).
        # Only relevant when a reconstruction head is explicitly enabled.
        decoder_conditioning: str = "encoder",
        # Stimulus prediction: align the window latent with frozen text/speech/
        # image/video extractor features.  This is the only objective that ties
        # the representation to semantics rather than to waveform statistics.
        # Requires cached target features, so it defaults to off.
        stimulus_weight: float = 0.0,
        stimulus_dim: int = 5120,
        stimulus_intermediate_size: Optional[int] = None,
        stimulus_loss_type: str = "cosine",
        stimulus_start_step: int = 0,
        # EEGPT-style full-sequence summary alignment
        # (pretrain/modeling_pretraining.py:518-658): a small temporal
        # transformer predicts per-time-window summaries for every window.
        summary_weight: float = 0.0,
        summary_depth: int = 2,
        summary_heads: int = 8,
        summary_intermediate_size: Optional[int] = None,
        summary_start_step: int = 0,
        # EEG-DINO-style channel-subset views for the summary predictor.
        # Each extra view runs the online trunk once and predicts the full
        # EMA teacher summary; 0 disables the extra views.
        summary_views: int = 0,
        summary_view_keep: float = 0.7,
        # EEGPT uses MSE; smooth-L1 is the previous default.
        jepa_loss_type: str = "smooth_l1",
        # EEGPT ramps EMA 0.996 -> 1.0 linearly; cosine is the previous default.
        momentum_schedule: str = "cosine",
        # "ema" is the default JEPA target; "frozen" keeps the initial copy
        # (pEEG-style frozen-teacher ablation).
        teacher_mode: str = "ema",
        # Online-only corruption for Denoising-JEPA when paired clean shards
        # are not precomputed: corrupts online input while EMA teacher sees
        # clean patches (disabled in eval and by default).
        online_offset_sd: float = 0.0,
        online_noise_sd: float = 0.0,
        # Temporally Centered SIGReg (LeJEPA / LeWM Epps-Pulley anti-collapse).
        sigreg_weight: float = 0.0,
        sigreg_temporally_centered: bool = True,
        sigreg_num_slices: int = 64,
        sigreg_num_knots: int = 17,
        sigreg_t_max: float = 3.0,
        sigreg_start_step: int = 0,
        # EEG-X DiCT parameter-free feature-space reconstruction head.
        use_dict: bool = False,
        dict_weight: float = 0.0,
        dict_start_step: int = 0,
        dict_num_groups: int = 8,
        dict_kernels_per_group: int = 8,
        dict_kernel_size: int = 9,
        dict_dilations: Sequence[int] = (1, 2, 4),
        # Compute detached anti-collapse diagnostics (std, effective rank, cos).
        compute_diagnostics: bool = True,
        # SADL-D (arXiv:2611.21596): supply-capacity diagnostics on the encoder
        # taps.  Diagnostics only - no loss, parameters or schedule change.
        sadl_diagnostics: bool = False,
        sadl_source_depth: Optional[int] = None,
        sadl_max_stat_samples: int = 1024,
        # SADL-E: one-sided supply loss.  Defaults keep every existing run
        # byte-identical (weight 0, disabled).
        sadl_enabled: bool = False,
        sadl_weight: float = 0.0,
        sadl_mode: str = "excitation_only",
        sadl_demand_alpha: float = 0.5,
        sadl_gamma: float = 1.0,
        sadl_rho: float = 1e-3,
        sadl_demand_discount: float = 1.0,
        sadl_start_step: int = 0,
        sadl_warmup_steps: int = 0,
        sadl_endpoint_depth: Optional[int] = None,
        sadl_space: str = "global",
        # Teacher forward precision.  "fp32" (default, byte-compatible legacy
        # path) disables autocast so every teacher GEMM runs in fp32; "bf16"
        # keeps autocast enabled inside the no-grad target forward so GEMM /
        # conv ops execute in bf16 while norm reductions, FFT and the loss
        # path stay fp32.  EMA weight storage and updates are unaffected.
        teacher_forward_precision: str = "fp32",
        sadl_seed: int = 42,
        # S2 mild PatchStem linear spectral isotropy hinge penalty (default off).
        stem_iso_weight: float = 0.0,
        stem_iso_target: float = 1.0,
    ):
        super().__init__()
        if not depths:
            raise ValueError("depths must contain at least one layer index")
        depths = tuple(int(d) for d in depths)
        if list(depths) != sorted(set(depths)):
            raise ValueError("depths must be strictly increasing")
        if cfm_warmup_steps < 0:
            raise ValueError("cfm_warmup_steps must be >= 0")
        if sadl_warmup_steps < 0:
            raise ValueError("sadl_warmup_steps must be >= 0")
        if sadl_start_step < 0:
            raise ValueError("sadl_start_step must be >= 0")
        if decoder_conditioning not in ("encoder", "predictor", "both"):
            raise ValueError(
                "decoder_conditioning must be 'encoder', 'predictor' or 'both'"
            )
        if jepa_loss_type not in ("smooth_l1", "mse"):
            raise ValueError("jepa_loss_type must be 'smooth_l1' or 'mse'")
        if momentum_schedule not in ("cosine", "linear"):
            raise ValueError("momentum_schedule must be 'cosine' or 'linear'")
        if teacher_mode not in ("ema", "frozen"):
            raise ValueError("teacher_mode must be 'ema' or 'frozen'")
        if teacher_forward_precision not in ("fp32", "bf16"):
            raise ValueError(
                "teacher_forward_precision must be 'fp32' or 'bf16'"
            )
        if summary_views < 0:
            raise ValueError("summary_views must be >= 0")
        if not 0.0 < summary_view_keep <= 1.0:
            raise ValueError("summary_view_keep must be in (0, 1]")
        if summary_views > 0 and summary_weight <= 0:
            raise ValueError("summary_views requires summary_weight > 0")
        if summary_weight > 0:
            if summary_depth < 1:
                raise ValueError("summary_depth must be >= 1")
            if summary_heads < 1:
                raise ValueError("summary_heads must be >= 1")
            if hidden_size % summary_heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by summary_heads"
                )
        for start in (
            jepa_start_step,
            cfm_start_step,
            mae_start_step,
            contrastive_start_step,
            subject_start_step,
            quantile_start_step,
            fft_start_step,
            summary_start_step,
            sigreg_start_step,
            dict_start_step,
        ):
            if start < 0:
                raise ValueError("loss start steps must be >= 0")
        for name, value in {
            "jepa_weight": jepa_weight,
            "vicreg_weight": vicreg_weight,
            "sigreg_weight": sigreg_weight,
            "dict_weight": dict_weight,
            "cfm_weight": cfm_weight,
            "mae_weight": mae_weight,
            "contrastive_weight": contrastive_weight,
            "subject_weight": subject_weight,
            "visible_weight": visible_weight,
            "content_aware_alpha": content_aware_alpha,
            "quantile_weight": quantile_weight,
            "fft_weight": fft_weight,
            "summary_weight": summary_weight,
        }.items():
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
        if num_quantiles < 2:
            raise ValueError("num_quantiles must be >= 2")
        if float(stem_iso_weight) < 0.0:
            raise ValueError("stem_iso_weight must be >= 0")
        if float(stem_iso_target) < 0.0:
            raise ValueError("stem_iso_target must be >= 0")

        self.trunk = trunk
        self.target = EMATarget(
            trunk,
            momentum=momentum,
            final_momentum=final_momentum,
            schedule=momentum_schedule,
        )

        self.hidden_size = int(hidden_size)
        self.depths = depths
        self.patch_len = int(patch_len)
        self.temperature = float(temperature)
        self.cfm_warmup_steps = int(cfm_warmup_steps)
        self.patch_loss_windowing = str(patch_loss_windowing)
        self.target_offset_sd = float(target_offset_sd)
        self.target_noise_sd = float(target_noise_sd)
        self.online_offset_sd = float(online_offset_sd)
        self.online_noise_sd = float(online_noise_sd)
        self.sigreg_weight = float(sigreg_weight)
        self.sigreg_temporally_centered = bool(sigreg_temporally_centered)
        self.sigreg_num_slices = int(sigreg_num_slices)
        self.sigreg_num_knots = int(sigreg_num_knots)
        self.sigreg_t_max = float(sigreg_t_max)
        self.sigreg_start_step = int(sigreg_start_step)
        self.sadl_diagnostics = bool(sadl_diagnostics)
        self.sadl_source_depth = sadl_source_depth
        self.sadl_endpoint_depth = sadl_endpoint_depth
        self.sadl_seed = int(sadl_seed)
        self.sadl_space = sadl_space
        self.sadl_max_stat_samples = int(sadl_max_stat_samples)
        if self.sadl_max_stat_samples < 2:
            raise ValueError("sadl_max_stat_samples must be >= 2")
        self.sadl_enabled = bool(sadl_enabled)
        self.sadl_weight = float(sadl_weight)
        self.sadl_mode = str(sadl_mode)
        self.sadl_demand_alpha = float(sadl_demand_alpha)
        self.sadl_demand_discount = float(sadl_demand_discount)
        self.sadl_start_step = int(sadl_start_step)
        self.sadl_warmup_steps = int(sadl_warmup_steps)
        self.sadl_gamma = float(sadl_gamma)
        self.sadl_rho = float(sadl_rho)
        if self.sadl_mode not in ("fixed_excitation", "excitation_only", "excitation_transmission"):
            raise ValueError(f"unknown sadl_mode: {self.sadl_mode}")
        if self.sadl_space not in ("global", "temporal", "temporal_relative"):
            raise ValueError(f"unknown sadl_space: {self.sadl_space}")
        if not 0.0 <= self.sadl_demand_alpha <= 1.0:
            raise ValueError("sadl_demand_alpha must be in [0, 1]")
        if not 0.0 <= self.sadl_demand_discount <= 1.0:
            raise ValueError("sadl_demand_discount must be in [0, 1]")
        if self.sadl_weight < 0.0:
            raise ValueError("sadl_weight must be >= 0")
        if self.sadl_gamma <= 0.0 or self.sadl_rho <= 0.0:
            raise ValueError("sadl_gamma and sadl_rho must be positive")
        if self.sadl_enabled and self.sigreg_weight <= 0.0:
            # The demand readout divides by the regularizer's zero-input
            # value; without TC-SIGReg there is no demand to match.
            raise ValueError(
                "sadl_enabled requires sigreg_weight > 0 (the demand readout "
                "normalises by the TC-SIGReg zero-input value)"
            )
        if self.sadl_enabled or self.sadl_diagnostics:
            if (type(sadl_source_depth) is not int or type(sadl_endpoint_depth) is not int
                    or sadl_source_depth not in depths or sadl_endpoint_depth not in depths
                    or not 0 <= sadl_source_depth < sadl_endpoint_depth):
                raise ValueError(
                    f"SADL requires explicit source_depth < endpoint_depth in objective depths {depths}"
                )
            self.sadl_source_index = depths.index(sadl_source_depth)
            self.sadl_endpoint_index = depths.index(sadl_endpoint_depth)
            if self.sadl_enabled and sadl_space != "global" and not self.sigreg_temporally_centered:
                raise ValueError("temporal SADL requires temporally centered SIGReg")
        self._sadl_zero_cache: Optional[float] = None
        self.dict_weight = float(dict_weight)
        self.dict_start_step = int(dict_start_step)
        self.visible_weight = float(visible_weight)
        self.content_aware_alpha = float(content_aware_alpha)
        self.content_threshold = float(content_threshold)
        self.jepa_start_step = int(jepa_start_step)
        self.cfm_start_step = int(cfm_start_step)
        self.mae_start_step = int(mae_start_step)
        self.contrastive_start_step = int(contrastive_start_step)
        self.subject_start_step = int(subject_start_step)
        self.quantile_start_step = int(quantile_start_step)
        self.fft_start_step = int(fft_start_step)
        self.renormalize_active = bool(renormalize_active)
        self.quantile_weight = float(quantile_weight)
        self.fft_weight = float(fft_weight)
        self.decoder_conditioning = str(decoder_conditioning)
        self.summary_weight = float(summary_weight)
        self.summary_start_step = int(summary_start_step)
        self.summary_views = int(summary_views)
        self.summary_view_keep = float(summary_view_keep)
        self.jepa_loss_type = str(jepa_loss_type)
        self.teacher_mode = str(teacher_mode)
        self.teacher_forward_precision = str(teacher_forward_precision)
        self.compute_diagnostics = bool(compute_diagnostics)
        self.stem_iso_weight = float(stem_iso_weight)
        self.stem_iso_target = float(stem_iso_target)

        self.jepa_weight = float(jepa_weight)
        self.vicreg_weight = float(vicreg_weight)
        self.cfm_weight = float(cfm_weight)
        self.mae_weight = float(mae_weight)
        self.contrastive_weight = float(contrastive_weight)
        self.subject_weight = float(subject_weight)
        self.register_buffer(
            "patch_weight", make_patch_window(patch_len, patch_loss_windowing)
        )
        self.register_buffer(
            "quantiles",
            torch.linspace(0.05, 0.95, int(num_quantiles)),
        )

        self.predictors = nn.ModuleList(
            LatentPredictor(hidden_size, predictor_size) for _ in depths
        )
        trunk_cfg = getattr(trunk, "config", None)
        rope_min_wl = float(getattr(trunk_cfg, "rope_min_wavelength", 0.125))
        rope_max_wl = float(getattr(trunk_cfg, "rope_max_wavelength", 8.0))
        self.cfm = (
            CFMHead(
                hidden_size=hidden_size,
                patch_len=patch_len,
                min_wavelength=rope_min_wl,
                max_wavelength=rope_max_wl,
            )
            if use_cfm
            else None
        )
        self._use_decoder = bool(use_decoder)
        self.decoder = (
            PatchDecoder(hidden_size=hidden_size, patch_len=patch_len)
            if (use_decoder or use_dict)
            else None
        )
        self.dict_transform = (
            DiCTTransform(
                num_groups=dict_num_groups,
                kernels_per_group=dict_kernels_per_group,
                kernel_size=dict_kernel_size,
                dilations=dict_dilations,
            )
            if use_dict
            else None
        )

        self.pooler = (
            Pooler(hidden_size) if (use_contrastive or use_subject) else None
        )
        if use_contrastive:
            self.projection = ProjectionHead(hidden_size)
            self.ema_projection = copy.deepcopy(self.projection)
            for parameter in self.ema_projection.parameters():
                parameter.requires_grad_(False)
            self.ema_projection.eval()
        else:
            self.projection = None
            self.ema_projection = None

        self.subject = (
            SubjectAdversary(hidden_size, num_subjects) if use_subject else None
        )
        self.quantile_decoder = (
            QuantileDecoder(
                hidden_size=hidden_size,
                patch_len=patch_len,
                num_quantiles=num_quantiles,
            )
            if use_quantile
            else None
        )
        self.fft_head = (
            FFTMagnitudeHead(hidden_size=hidden_size, patch_len=patch_len)
            if use_fft
            else None
        )
        # EEGPT's reconstructor consumes comb_z (context encoder summaries +
        # predicted target summaries).  ``both`` learns a small fusion of the
        # encoder tap and the last JEPA predictor; ``predictor`` uses the
        # predictor alone; ``encoder`` preserves the pre-EEGPT behaviour.
        reconstructs = any(
            head is not None
            for head in (self.cfm, self.decoder, self.quantile_decoder, self.fft_head)
        )
        self.recon_fusion = (
            nn.Linear(2 * hidden_size, hidden_size)
            if reconstructs and self.decoder_conditioning == "both"
            else None
        )

        if stimulus_weight < 0.0:
            raise ValueError("stimulus_weight must be >= 0")
        if stimulus_loss_type not in ("cosine", "smooth_l1"):
            raise ValueError("stimulus_loss_type must be 'cosine' or 'smooth_l1'")
        self.stimulus_weight = float(stimulus_weight)
        self.stimulus_start_step = int(stimulus_start_step)
        self.stimulus_loss_type = str(stimulus_loss_type)
        self.stimulus = (
            StimulusHead(
                hidden_size=hidden_size,
                stimulus_dim=stimulus_dim,
                intermediate_size=stimulus_intermediate_size,
            )
            if stimulus_weight > 0
            else None
        )

        if summary_weight > 0:
            intermediate = (
                int(summary_intermediate_size)
                if summary_intermediate_size is not None
                else 2 * hidden_size
            )
            if intermediate < 1:
                raise ValueError(
                    "summary_intermediate_size must be positive"
                )
            self.summary = SummaryPredictor(
                hidden_size=hidden_size,
                num_heads=summary_heads,
                intermediate_size=intermediate,
                depth=summary_depth,
                dropout=0.0,
                min_wavelength=rope_min_wl,
                max_wavelength=rope_max_wl,
            )
        else:
            self.summary = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.target.eval()
        if self.ema_projection is not None:
            self.ema_projection.eval()
        return self

    def _apply(self, fn, recurse: bool = True):
        # Move ema_projection without truncating fp32 mantissa bits through
        # fp16/bf16 when DeepSpeed calls module.half() / module.bfloat16().
        ema_proj = self._modules.pop("ema_projection", None)
        try:
            super()._apply(fn, recurse=recurse)
            if ema_proj is not None:
                def _keep_fp32(tensor: torch.Tensor) -> torch.Tensor:
                    if tensor.is_floating_point():
                        probe = fn(
                            torch.empty(
                                0, device=tensor.device, dtype=torch.float32
                            )
                        )
                        if isinstance(probe, torch.Tensor):
                            return tensor.to(
                                device=probe.device, dtype=torch.float32
                            )
                        return tensor.float()
                    return fn(tensor)

                ema_proj._apply(_keep_fp32, recurse=recurse)
        finally:
            if ema_proj is not None:
                self._modules["ema_projection"] = ema_proj
        return self

    @staticmethod
    def _gate(weight: float, start: int, step: int, warmup: int = 0) -> float:
        if step < start:
            return 0.0
        if warmup > 0:
            return weight * min(1.0, float(step - start) / float(warmup))
        return weight

    def effective_weights(self, step: int = 0) -> Dict[str, float]:
        """Staged loss weights (brain2qwerty_v2/config/xp_config.py:72-80).

        Each auxiliary loss is gated by its start step; CFM and SADL keep their
        optional linear warmup.  With ``renormalize_active=True`` the active
        weights are rescaled to the sum of the configured weights, so turning
        a head on does not change the overall loss scale.
        """
        # A head that was not instantiated gets zero weight, so staged
        # renormalisation never counts disabled heads.
        base = {
            "jepa": self.jepa_weight,
            "vicreg": self.vicreg_weight,
            "sigreg": self.sigreg_weight,
            "sadl": self.sadl_weight if self.sadl_enabled else 0.0,
            "visible": self.visible_weight,
            "cfm": self.cfm_weight if self.cfm is not None else 0.0,
            "mae": self.mae_weight if self.decoder is not None else 0.0,
            "dict": (
                self.dict_weight if self.dict_transform is not None else 0.0
            ),
            "contrastive": (
                self.contrastive_weight if self.projection is not None else 0.0
            ),
            "subject": self.subject_weight if self.subject is not None else 0.0,
            "quantile": (
                self.quantile_weight if self.quantile_decoder is not None else 0.0
            ),
            "fft": self.fft_weight if self.fft_head is not None else 0.0,
            "summary": self.summary_weight if self.summary is not None else 0.0,
            "stimulus": (
                self.stimulus_weight if self.stimulus is not None else 0.0
            ),
        }
        weights = {
            "jepa": self._gate(base["jepa"], self.jepa_start_step, step),
            "vicreg": self._gate(
                base["vicreg"], self.jepa_start_step, step
            ),
            "sigreg": self._gate(
                base["sigreg"], self.sigreg_start_step, step
            ),
            "sadl": self._gate(
                base["sadl"],
                self.sadl_start_step,
                step,
                self.sadl_warmup_steps,
            ),
            "visible": self._gate(
                base["visible"], self.jepa_start_step, step
            ),
            "cfm": self._gate(
                base["cfm"],
                self.cfm_start_step,
                step,
                self.cfm_warmup_steps,
            ),
            "mae": self._gate(base["mae"], self.mae_start_step, step),
            "dict": self._gate(base["dict"], self.dict_start_step, step),
            "contrastive": self._gate(
                base["contrastive"], self.contrastive_start_step, step
            ),
            "subject": self._gate(
                base["subject"], self.subject_start_step, step
            ),
            "quantile": self._gate(
                base["quantile"], self.quantile_start_step, step
            ),
            "fft": self._gate(base["fft"], self.fft_start_step, step),
            "summary": self._gate(
                base["summary"], self.summary_start_step, step
            ),
            "stimulus": self._gate(
                base["stimulus"], self.stimulus_start_step, step
            ),
        }
        if self.renormalize_active:
            configured = sum(base.values())
            active = sum(weights.values())
            if active > 0:
                scale = configured / active
                weights = {key: value * scale for key, value in weights.items()}
        return weights

    @torch.no_grad()
    def update_ema(
        self,
        online: Optional[nn.Module] = None,
        params: Optional[list] = None,
        projection_params: Optional[list] = None,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> float:
        """Update the target trunk (and EMA projection) after an optimizer step.

        Pass ``params`` (and ``projection_params`` when contrastive is enabled)
        under DeepSpeed ZeRO-2, where the module exposes fp16/bf16 working
        copies rather than fp32 master weights.
        """
        if self.teacher_mode == "frozen":
            return 1.0
        if online is None and params is None:
            online = self.trunk
        momentum = self.target.update(
            online, params=params, step=step, total_steps=total_steps
        )
        if self.projection is not None:
            proj_sources = (
                projection_params
                if projection_params is not None
                else list(self.projection.parameters())
            )
            pairs = list(zip(proj_sources, self.ema_projection.parameters()))
            targets = [target for _, target in pairs]
            sources = [
                source.detach().to(device=target.device, dtype=torch.float32)
                for source, target in pairs
            ]
            with torch.no_grad():
                if targets:
                    torch._foreach_mul_(targets, momentum)
                    torch._foreach_add_(
                        targets, sources, alpha=1.0 - momentum
                    )
        return momentum

    def _apply_view_noise(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        grid: Tuple[int, int],
        offset_sd: float,
        noise_sd: float,
    ) -> torch.Tensor:
        if not self.training or (offset_sd <= 0 and noise_sd <= 0):
            return tokens
        batch, num_tokens, patch = tokens.shape
        times, channels = grid
        x = tokens.reshape(batch, times, channels, patch)
        v = valid.reshape(batch, times, channels, 1).to(x.dtype)
        if offset_sd > 0:
            offset = (
                torch.randn(batch, 1, channels, 1, device=x.device, dtype=x.dtype)
                * offset_sd
            )
            x = x + offset * v
        if noise_sd > 0:
            x = x + torch.randn_like(x) * noise_sd * v
        return x.reshape(batch, num_tokens, patch)

    def _augment_online(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        grid: Tuple[int, int],
    ) -> torch.Tensor:
        """Online-only noise injection for asymmetric Denoising-JEPA."""
        return self._apply_view_noise(
            tokens, valid, grid, self.online_offset_sd, self.online_noise_sd
        )

    def _augment_target(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        grid: Tuple[int, int],
    ) -> torch.Tensor:
        """Mild target-view augmentation (brain2qwerty augmentations.py:15-90)."""
        return self._apply_view_noise(
            tokens, valid, grid, self.target_offset_sd, self.target_noise_sd
        )

    def _sadl_zero(self) -> float:
        """``D(0)`` for the configured TC-SIGReg quadrature (cached)."""
        if self._sadl_zero_cache is None:
            self._sadl_zero_cache = regularizer_zero_value(
                num_knots=self.sigreg_num_knots, t_max=self.sigreg_t_max
            )
        return self._sadl_zero_cache

    def _sadl_pair(self, taps, valid3):
        return tuple(
            taps[i].reshape(*valid3.shape, self.hidden_size)
            for i in (self.sadl_source_index, self.sadl_endpoint_index)
        )

    def _sadl_terms(
        self,
        taps: Sequence[torch.Tensor],
        valid3: torch.Tensor,
        sigreg_value: torch.Tensor,
    ):
        """Rank-local statistics on one microbatch, never the accumulated batch."""
        idx = sample_indices(valid3, self.sadl_max_stat_samples, self.sadl_seed)
        if idx.numel() < 2:
            zero = taps[-1].new_zeros((), dtype=torch.float32)
            return zero, zero, zero
        h, z = self._sadl_pair(taps, valid3)
        z = z.detach()
        if self.sadl_endpoint_index != len(taps) - 1:
            # Keep the base SIGReg on the final JEPA tap. Read the selected
            # endpoint separately without advancing the training RNG.
            sigreg_value = sigreg_loss(
                z, valid=valid3, temporally_centered=self.sigreg_temporally_centered,
                num_slices=self.sigreg_num_slices, num_knots=self.sigreg_num_knots,
                t_max=self.sigreg_t_max,
                generator=torch.Generator(device=z.device).manual_seed(self.sadl_seed),
            )
        source, raw_h = capacity_rows(h, valid3, idx, self.sadl_space)
        endpoint, raw_z = capacity_rows(z, valid3, idx, self.sadl_space)
        return sadl_excitation_loss(
            source,
            endpoint,
            source_reference=raw_h,
            endpoint_reference=raw_z,
            regularizer_value=sigreg_value,
            regularizer_zero=self._sadl_zero(),
            mode=self.sadl_mode,
            alpha=self.sadl_demand_alpha,
            demand_discount=self.sadl_demand_discount,
            gamma=self.sadl_gamma,
            rho=self.sadl_rho,
        )

    def _check_taps(
        self, states: Tuple[torch.Tensor, ...], batch: int, tokens: int, name: str
    ) -> None:
        if len(states) <= self.depths[-1]:
            raise ValueError(
                f"{name} returned {len(states)} hidden states, but depth "
                f"{self.depths[-1]} was requested"
            )
        expected = (batch, tokens, self.hidden_size)
        for depth in self.depths:
            if tuple(states[depth].shape) != expected:
                raise ValueError(
                    f"{name} state {depth} has shape "
                    f"{tuple(states[depth].shape)}, expected {expected}"
                )

    def _jepa_loss(self, prediction: torch.Tensor, target: torch.Tensor):
        if self.jepa_loss_type == "mse":
            return F.mse_loss(prediction.float(), target)
        return F.smooth_l1_loss(prediction.float(), target)

    def _reconstruct_features(
        self, online_last: torch.Tensor, reconstruct_mask: torch.Tensor
    ) -> torch.Tensor:
        """Build the EEGPT ``comb_z`` equivalent for reconstruction heads."""
        # Cast before boolean indexing: MPS does not implement the backward of
        # half-precision index operations (torch 2.5).
        online_float = online_last.float()
        encoded = online_float[reconstruct_mask]
        if self.decoder_conditioning == "encoder":
            return encoded
        predicted = self.predictors[-1](online_float, reconstruct_mask)
        if self.decoder_conditioning == "predictor":
            return predicted
        if self.recon_fusion is None:
            raise RuntimeError(
                "decoder_conditioning='both' requires a reconstruction head"
            )
        return self.recon_fusion(torch.cat((encoded, predicted), dim=-1))

    def forward(
        self,
        batch: EEGBatch,
        step: int = 0,
        total_steps: Optional[int] = None,
        subject_alpha: float = 0.0,
        compute_diagnostics: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        patches = batch.patches
        if patches.dim() != 4:
            raise ValueError(
                "patches must be (batch, time_windows, channels, patch_len)"
            )
        batch_size, num_times, channels, patch_len = patches.shape
        num_tokens = num_times * channels
        if patch_len != self.patch_len:
            raise ValueError(
                f"patch_len={patch_len} does not match head config "
                f"{self.patch_len}"
            )
        if tuple(batch.coords.shape) != (batch_size, num_times, channels, 4):
            raise ValueError("coords must be (batch, time_windows, channels, 4)")

        mask = batch.mask
        if mask.dtype != torch.bool:
            raise TypeError("mask must be a boolean tensor")
        if mask.shape == (batch_size, num_times, channels):
            mask = mask.reshape(batch_size, num_tokens)
        elif mask.shape != (batch_size, num_tokens):
            raise ValueError(
                "mask must be (batch, time_windows, channels) or "
                "(batch, time_windows * channels)"
            )

        tokens = patches.reshape(batch_size, num_tokens, patch_len)
        coords = batch.coords.reshape(batch_size, num_tokens, 4)
        grid = (num_times, channels)

        if batch.valid is None:
            valid = torch.ones(
                batch_size, num_tokens, dtype=torch.bool, device=tokens.device
            )
        else:
            valid = batch.valid
            if valid.dtype != torch.bool:
                raise TypeError("valid must be a boolean tensor")
            valid = valid.to(device=tokens.device)
            if valid.shape == (batch_size, num_times, channels):
                valid = valid.reshape(batch_size, num_tokens)
            elif valid.shape != (batch_size, num_tokens):
                raise ValueError(
                    "valid must be (batch, time_windows, channels) or "
                    "(batch, time_windows * channels)"
                )
        loss_mask = mask & valid

        if batch.jepa_mask is None:
            jepa_loss_mask = loss_mask
        else:
            jepa_loss_mask = batch.jepa_mask
            if jepa_loss_mask.dtype != torch.bool:
                raise TypeError("jepa_mask must be a boolean tensor")
            jepa_loss_mask = jepa_loss_mask.to(device=tokens.device)
            if jepa_loss_mask.shape == (batch_size, num_times, channels):
                jepa_loss_mask = jepa_loss_mask.reshape(batch_size, num_tokens)
            elif jepa_loss_mask.shape != (batch_size, num_tokens):
                raise ValueError(
                    "jepa_mask must be (batch, time_windows, channels) or "
                    "(batch, time_windows * channels)"
                )
            # S4 guard gap guarantee: supervised JEPA tokens are always a strict
            # subset of the masked valid tokens (guard tokens stay masked).
            jepa_loss_mask = jepa_loss_mask & loss_mask

        if batch.reconstruct_mask is None:
            reconstruct_mask = loss_mask
        else:
            reconstruct_mask = batch.reconstruct_mask
            if reconstruct_mask.dtype != torch.bool:
                raise TypeError("reconstruct_mask must be a boolean tensor")
            reconstruct_mask = reconstruct_mask.to(device=tokens.device)
            if reconstruct_mask.shape == (batch_size, num_times, channels):
                reconstruct_mask = reconstruct_mask.reshape(
                    batch_size, num_tokens
                )
            elif reconstruct_mask.shape != (batch_size, num_tokens):
                raise ValueError(
                    "reconstruct_mask must be (batch, time_windows, channels) "
                    "or (batch, time_windows * channels)"
                )
            # The sparse reconstruction target is always a subset of the
            # representation target and of the real tokens.
            reconstruct_mask = reconstruct_mask & loss_mask
        has_reconstruct = bool(reconstruct_mask.any())

        if batch.target_patches is not None:
            if batch.target_patches.shape != patches.shape:
                raise ValueError("target_patches must match patches")
            target_raw_tokens = (
                batch.target_patches.to(device=tokens.device, dtype=tokens.dtype)
                .reshape(batch_size, num_tokens, patch_len)
            )
        else:
            target_raw_tokens = tokens

        online_tokens = self._augment_online(tokens, valid, grid)
        online_kwargs = (
            {"output_layers": self.depths}
            if isinstance(self.trunk, LUNAEGNeoBERT)
            else {}
        )
        online_states = _as_states(
            self.trunk(
                online_tokens,
                coords=coords,
                mask=mask,
                valid=valid,
                grid=grid,
                **online_kwargs,
            )
        )
        target_kwargs = (
            {"output_layers": self.depths}
            if isinstance(self.target.module, LUNAEGNeoBERT)
            else {}
        )
        with torch.no_grad(), torch.autocast(
            device_type=tokens.device.type,
            dtype=torch.bfloat16,
            enabled=(self.teacher_forward_precision == "bf16"),
        ):
            target_tokens = self._augment_target(
                target_raw_tokens.float(), valid, grid
            )
            target_states = _as_states(
                self.target(
                    target_tokens,
                    coords=coords.float(),
                    mask=None,
                    valid=valid,
                    grid=grid,
                    **target_kwargs,
                )
            )

        self._check_taps(online_states, batch_size, num_tokens, "online trunk")
        self._check_taps(target_states, batch_size, num_tokens, "EMA trunk")

        online_taps = tuple(online_states[d] for d in self.depths)
        target_taps = tuple(target_states[d] for d in self.depths)

        # Keep the zero on the graph so an all-visible batch still supports
        # backward() instead of raising "does not require grad".
        zero = next(self.predictors.parameters()).float().sum() * 0.0
        has_jepa = bool(jepa_loss_mask.any())

        jepa_loss = zero
        jepa_depth_losses: Dict[str, torch.Tensor] = {
            f"jepa_loss_depth_{d}": zero.detach() for d in self.depths
        }
        mode_loss_sums = {0: zero.detach(), 1: zero.detach(), 2: zero.detach()}
        mode_tok_counts = {0: 0, 1: 0, 2: 0}
        modes_tok = None
        if batch.mask_modes is not None and has_jepa:
            m_b = batch.mask_modes.to(device=tokens.device, dtype=torch.long).reshape(batch_size)
            modes_tok = m_b[:, None].expand(batch_size, num_tokens)[jepa_loss_mask]
            for mid in (0, 1, 2):
                mode_tok_counts[mid] = int((modes_tok == mid).sum().item())
        visible_loss = zero
        vicreg = zero
        predictions_by_depth = [[] for _ in self.predictors]
        if has_jepa:
            for index, (depth, predictor, online_tap, target_tap) in enumerate(
                zip(self.depths, self.predictors, online_taps, target_taps)
            ):
                prediction = predictor(online_tap.float(), jepa_loss_mask)
                target = F.layer_norm(
                    target_tap[jepa_loss_mask].float(), (self.hidden_size,)
                )
                depth_loss = self._jepa_loss(
                    prediction, target.detach()
                )
                jepa_depth_losses[f"jepa_loss_depth_{depth}"] = depth_loss.detach().float()
                if modes_tok is not None:
                    with torch.no_grad():
                        if self.jepa_loss_type == "mse":
                            elem_err = F.mse_loss(prediction.float(), target.detach(), reduction="none").mean(dim=-1)
                        else:
                            elem_err = F.smooth_l1_loss(prediction.float(), target.detach(), reduction="none").mean(dim=-1)
                        for mid in (0, 1, 2):
                            if mode_tok_counts[mid] > 0:
                                mode_loss_sums[mid] = mode_loss_sums[mid] + elem_err[modes_tok == mid].mean()
                jepa_loss = jepa_loss + depth_loss
                predictions_by_depth[index].append(prediction)
            jepa_loss = jepa_loss / len(self.predictors)
        n_pred_d = float(len(self.predictors))
        jepa_mode_metrics: Dict[str, torch.Tensor] = {
            "jepa_loss_orig": mode_loss_sums[0] / n_pred_d if mode_tok_counts[0] > 0 else zero.detach(),
            "jepa_loss_guard": mode_loss_sums[1] / n_pred_d if mode_tok_counts[1] > 0 else zero.detach(),
            "jepa_loss_long": mode_loss_sums[2] / n_pred_d if mode_tok_counts[2] > 0 else zero.detach(),
            "mask_tokens_orig": torch.tensor(float(mode_tok_counts[0]), device=zero.device, dtype=torch.float32),
            "mask_tokens_guard": torch.tensor(float(mode_tok_counts[1]), device=zero.device, dtype=torch.float32),
            "mask_tokens_long": torch.tensor(float(mode_tok_counts[2]), device=zero.device, dtype=torch.float32),
        }

        # Visible-token auxiliary loss: LaBraM's symmetric masked/unmasked
        # objective (engine_for_pretraining.py:100-118) and TSPulse
        # mask_and_full.
        visible = valid & ~loss_mask
        if self.visible_weight > 0 and bool(visible.any()):
            for index, (predictor, online_tap, target_tap) in enumerate(
                zip(self.predictors, online_taps, target_taps)
            ):
                prediction = predictor(online_tap.float(), visible)
                target = F.layer_norm(
                    target_tap[visible].float(), (self.hidden_size,)
                )
                visible_loss = visible_loss + self._jepa_loss(
                    prediction, target.detach()
                )
                predictions_by_depth[index].append(prediction)
            visible_loss = visible_loss / len(self.predictors)

        if self.vicreg_weight > 0 and any(predictions_by_depth):
            terms = [
                vicreg_loss(torch.cat(predictions, dim=0))["loss"]
                for predictions in predictions_by_depth
                if predictions
            ]
            if terms:
                vicreg = sum(terms) / len(terms)

        sigreg = zero
        if self.sigreg_weight > 0 and bool(valid.any()):
            sigreg = sigreg_loss(
                online_taps[-1].reshape(
                    batch_size, num_times, channels, self.hidden_size
                ),
                valid=valid.reshape(batch_size, num_times, channels),
                temporally_centered=self.sigreg_temporally_centered,
                num_slices=self.sigreg_num_slices,
                num_knots=self.sigreg_num_knots,
                t_max=self.sigreg_t_max,
            )

        weights = self.effective_weights(step)
        sadl_loss_value = zero
        sadl_raw_demand = zero.detach()
        sadl_calibrated_demand = zero.detach()
        sadl_supply = zero.detach()
        sadl_active_fraction = zero.detach()
        if self.sadl_enabled and self.sadl_weight > 0.0 and bool(valid.any()):
            valid3 = valid.reshape(batch_size, num_times, channels)
            if weights["sadl"] > 0.0:
                sadl_loss_value, sadl_raw_demand, sadl_supply = (
                    self._sadl_terms(online_taps, valid3, sigreg)
                )
            else:
                with torch.no_grad():
                    sadl_loss_value, sadl_raw_demand, sadl_supply = (
                        self._sadl_terms(online_taps, valid3, sigreg)
                    )
                sadl_loss_value = sadl_loss_value.detach()
            sadl_calibrated_demand = (
                sadl_raw_demand * self.sadl_demand_discount
            )
            if weights["sadl"] > 0.0:
                sadl_active_fraction = (
                    sadl_loss_value.detach() > 0.0
                ).to(dtype=torch.float32)

        # EEGPT full-sequence summary alignment: pool the visible channels in
        # every window, replace fully-targeted windows with a learned mask
        # token, and predict summaries for all time windows (not only masked
        # tokens).  This is the summary-level counterpart of the token JEPA.
        summary_loss = zero
        summary_view_loss = zero
        if self.summary is not None:
            online_last = online_taps[-1]
            target_last = target_taps[-1]
            online4 = online_last.reshape(
                batch_size, num_times, channels, self.hidden_size
            )
            target4 = target_last.reshape(
                batch_size, num_times, channels, self.hidden_size
            )
            valid4 = valid.reshape(batch_size, num_times, channels)
            loss4 = loss_mask.reshape(batch_size, num_times, channels)
            context4 = valid4 & ~loss4
            context_count = context4.sum(dim=-1)
            target_count = valid4.sum(dim=-1)
            window_valid = target_count > 0

            online_summary = (
                online4 * context4.unsqueeze(-1).to(online4.dtype)
            ).sum(dim=2) / context_count.clamp_min(1).unsqueeze(-1).to(
                online4.dtype
            )
            target_summary = (
                target4 * valid4.unsqueeze(-1).to(target4.dtype)
            ).sum(dim=2) / target_count.clamp_min(1).unsqueeze(-1).to(
                target4.dtype
            )
            coords4 = coords.reshape(batch_size, num_times, channels, 4)
            summary_coords = torch.zeros(
                batch_size,
                num_times,
                4,
                device=coords.device,
                dtype=coords.dtype,
            )
            summary_coords[..., 3] = (
                coords4[..., 3] * valid4.to(coords4.dtype)
            ).sum(dim=2) / target_count.clamp_min(1).to(coords4.dtype)
            window_target = context_count == 0
            prediction = self.summary(
                online_summary.float(), summary_coords, window_target
            )
            target_normalized = F.layer_norm(
                target_summary.float(), (self.hidden_size,)
            )
            if bool(window_valid.any()):
                summary_loss = self._jepa_loss(
                    prediction[window_valid],
                    target_normalized[window_valid].detach(),
                )

            # Channel-subset views: the student sees only a subset of
            # electrodes, while the teacher target remains the full input.
            # This is a lightweight 2+-view version of EEG-DINO's channel-
            # aware self-distillation (MICCAI 2025, Sec. 2.1).
            if self.summary_views > 0:
                view_losses = []
                keep_count = max(
                    1,
                    min(
                        channels,
                        int(round(self.summary_view_keep * channels)),
                    ),
                )
                for _ in range(self.summary_views):
                    scores = torch.rand(
                        batch_size,
                        channels,
                        device=tokens.device,
                    )
                    keep_indices = scores.topk(keep_count, dim=1).indices
                    keep = torch.zeros(
                        batch_size,
                        channels,
                        dtype=torch.bool,
                        device=tokens.device,
                    )
                    keep.scatter_(1, keep_indices, True)
                    view_valid4 = valid4 & keep[:, None, :]
                    view_valid = view_valid4.reshape(batch_size, num_tokens)
                    if not bool(view_valid.any()):
                        continue
                    view_states = _as_states(
                        self.trunk(
                            tokens,
                            coords=coords,
                            mask=mask,
                            valid=view_valid,
                            grid=grid,
                            **online_kwargs,
                        )
                    )
                    self._check_taps(
                        view_states,
                        batch_size,
                        num_tokens,
                        "online trunk view",
                    )
                    view_last = view_states[self.depths[-1]].reshape(
                        batch_size,
                        num_times,
                        channels,
                        self.hidden_size,
                    )
                    view_context4 = view_valid4 & ~loss4
                    view_context_count = view_context4.sum(dim=-1)
                    view_window_valid = view_valid4.any(dim=-1)
                    view_summary = (
                        view_last
                        * view_context4.unsqueeze(-1).to(view_last.dtype)
                    ).sum(dim=2) / view_context_count.clamp_min(
                        1
                    ).unsqueeze(-1).to(view_last.dtype)
                    view_target = view_context_count == 0
                    view_prediction = self.summary(
                        view_summary.float(), summary_coords, view_target
                    )
                    view_loss_mask = view_window_valid & window_valid
                    if bool(view_loss_mask.any()):
                        view_losses.append(
                            self._jepa_loss(
                                view_prediction[view_loss_mask],
                                target_normalized[view_loss_mask].detach(),
                            )
                        )
                if view_losses:
                    summary_view_loss = sum(view_losses) / len(view_losses)
                    summary_loss = 0.5 * (
                        summary_loss + summary_view_loss
                    )

        stimulus_loss_value = zero
        if self.stimulus is not None and batch.stimulus is not None:
            last = online_taps[-1].float()
            token_weights = valid.to(last.dtype).unsqueeze(-1)
            pooled = (last * token_weights).sum(dim=1) / token_weights.sum(
                dim=1
            ).clamp_min(1.0)
            target_features = batch.stimulus.to(pooled.device).float()
            if target_features.shape[0] != batch_size:
                raise ValueError(
                    "stimulus must be (batch, stimulus_dim), got "
                    f"{tuple(target_features.shape)} for batch={batch_size}"
                )
            if target_features.shape[1] != self.stimulus.stimulus_dim:
                raise ValueError(
                    f"stimulus width {target_features.shape[1]} does not match "
                    f"stimulus_dim={self.stimulus.stimulus_dim}"
                )
            row_valid = (
                torch.ones(batch_size, dtype=torch.bool, device=pooled.device)
                if batch.stimulus_valid is None
                else batch.stimulus_valid.to(pooled.device).bool()
            )
            if bool(row_valid.any()):
                stimulus_loss_value = stimulus_loss_value + stimulus_loss(
                    self.stimulus(pooled[row_valid]),
                    target_features[row_valid],
                    self.stimulus_loss_type,
                )

        cfm_loss = zero
        if self.cfm is not None and has_reconstruct:
            hidden_masked = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            coords_masked = coords[reconstruct_mask].float()
            target_patch = target_raw_tokens[reconstruct_mask].float()
            source = torch.randn_like(target_patch)
            flow = torch.rand(
                target_patch.shape[0], 1, device=target_patch.device
            )
            interpolated = (1.0 - flow) * source + flow * target_patch
            velocity = self.cfm(
                hidden_masked, coords_masked, interpolated, flow.squeeze(-1)
            )
            error = (velocity.float() - (target_patch - source)).pow(2)
            cfm_loss = weighted_reconstruction_loss(
                error,
                target_patch,
                self.patch_weight,
                self.content_aware_alpha,
                self.content_threshold,
            )

        mae_loss = zero
        dict_loss_value = zero
        if self.decoder is not None and has_reconstruct:
            hidden_reconstruct = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            prediction = self.decoder(hidden_reconstruct)
            target_patch = target_raw_tokens[reconstruct_mask].float()
            if self._use_decoder or self.mae_weight > 0:
                error = F.smooth_l1_loss(
                    prediction.float(), target_patch, reduction="none"
                )
                mae_loss = weighted_reconstruction_loss(
                    error,
                    target_patch,
                    self.patch_weight,
                    self.content_aware_alpha,
                    self.content_threshold,
                )
            if self.dict_transform is not None:
                dict_loss_value = dict_loss(
                    prediction, target_patch, self.dict_transform
                )

        quantile_loss_value = zero
        if self.quantile_decoder is not None and has_reconstruct:
            hidden_reconstruct = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            target_patch = target_raw_tokens[reconstruct_mask].float()
            prediction = self.quantile_decoder(hidden_reconstruct)
            error = pinball_loss(
                prediction, target_patch, self.quantiles, reduction="none"
            )
            quantile_loss_value = weighted_reconstruction_loss(
                error,
                target_patch,
                self.patch_weight,
                self.content_aware_alpha,
                self.content_threshold,
            )

        fft_loss_value = zero
        if self.fft_head is not None and has_reconstruct:
            hidden_reconstruct = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            target_patch = target_raw_tokens[reconstruct_mask].float()
            prediction = self.fft_head(hidden_reconstruct)
            magnitude = torch.log1p(
                torch.fft.rfft(
                    target_patch, n=self.fft_head.n_fft, dim=-1
                ).abs()
            )
            fft_loss_value = F.mse_loss(prediction.float(), magnitude)

        contrastive_loss = zero
        if self.projection is not None and batch.patches2 is not None:
            if batch.patches2.shape != patches.shape:
                raise ValueError("patches2 must match patches")
            coords2 = batch.coords2 if batch.coords2 is not None else batch.coords
            if coords2.shape != batch.coords.shape:
                raise ValueError("coords2 must match coords")
            tokens2 = batch.patches2.reshape(
                batch_size, num_tokens, patch_len
            )
            coords2 = coords2.reshape(batch_size, num_tokens, 4)
            with torch.no_grad(), torch.autocast(
                device_type=tokens.device.type,
                dtype=torch.bfloat16,
                enabled=(self.teacher_forward_precision == "bf16"),
            ):
                target_tokens2 = self._augment_target(
                    tokens2.float(), valid, grid
                )
                target_states2 = _as_states(
                    self.target(
                        target_tokens2,
                        coords=coords2.float(),
                        mask=None,
                        valid=valid,
                        grid=grid,
                        **target_kwargs,
                    )
                )
                self._check_taps(
                    target_states2, batch_size, num_tokens, "EMA trunk view 2"
                )
                target_last = target_states2[self.depths[-1]]
                key = self.pooler(target_last.float(), valid).float()
                key = F.normalize(self.ema_projection(key), dim=-1)

            query = self.pooler(online_taps[-1].float(), valid & ~mask)
            query = F.normalize(self.projection(query), dim=-1)
            logits = query @ key.t() / self.temperature
            if batch_size > 1:
                labels = torch.arange(batch_size, device=logits.device)
                contrastive_loss = F.cross_entropy(logits.float(), labels)
            else:
                contrastive_loss = 1.0 - (query * key).sum(dim=-1).mean()

        subject_loss = zero
        if self.subject is not None and batch.subject_ids is not None:
            pooled = self.pooler(online_taps[-1].float(), valid & ~mask)
            logits = self.subject(pooled, alpha=float(subject_alpha))
            subject_loss = F.cross_entropy(
                logits.float(), batch.subject_ids.to(logits.device).long()
            )

        run_diag = (
            self.compute_diagnostics
            if compute_diagnostics is None
            else bool(compute_diagnostics)
        )
        stem_iso_loss = zero
        stem_diag: Dict[str, torch.Tensor] = {}
        w_eff, stem_proj = _stem_proj_effective_weight(self.trunk)
        if w_eff is not None and (self.stem_iso_weight > 0.0 or run_diag):
            iso_val, stem_diag = _stem_spectral_metrics(
                w_eff,
                stem_proj,
                iso_target=self.stem_iso_target,
                compute_diag=run_diag,
                need_grad=(self.stem_iso_weight > 0.0),
            )
            if self.stem_iso_weight > 0.0:
                stem_iso_loss = iso_val

        total = (
            weights["jepa"] * jepa_loss
            + self.stem_iso_weight * stem_iso_loss
            + weights["sadl"] * sadl_loss_value
            + weights["vicreg"] * vicreg
            + weights["sigreg"] * sigreg
            + weights["visible"] * visible_loss
            + weights["cfm"] * cfm_loss
            + weights["mae"] * mae_loss
            + weights["dict"] * dict_loss_value
            + weights["quantile"] * quantile_loss_value
            + weights["fft"] * fft_loss_value
            + weights["summary"] * summary_loss
            + weights["stimulus"] * stimulus_loss_value
            + weights["contrastive"] * contrastive_loss
            + weights["subject"] * subject_loss
        )

        if run_diag:
            diag = representation_diagnostics(
                online_taps[-1], target_taps[-1], valid=valid, grid=grid
            )
            diag.update(stem_diag)
            diag.update(_stem_branch_rms(self.trunk, online_tokens, valid))
            if self.sadl_diagnostics:
                valid3 = valid.reshape(batch_size, num_times, channels)
                diag.update(
                    capacity_report(
                        self._sadl_pair(online_taps, valid3), valid3,
                        source_index=0, seed=self.sadl_seed,
                        gamma=self.sadl_gamma, rho=self.sadl_rho,
                        max_samples=self.sadl_max_stat_samples,
                    )
                )
        else:
            diag = _empty_repr_diagnostics(zero.device)

        return {
            "loss": total,
            "jepa_loss": jepa_loss,
            "stem_iso_loss": stem_iso_loss,
            **jepa_depth_losses,
            **jepa_mode_metrics,
            "vicreg_loss": vicreg,
            "sigreg_loss": sigreg,
            "sadl_loss": sadl_loss_value,
            "sadl_raw_demand": sadl_raw_demand,
            "sadl_calibrated_demand": sadl_calibrated_demand,
            "sadl_demand": sadl_calibrated_demand,
            "sadl_supply": sadl_supply,
            "sadl_active_fraction": sadl_active_fraction,
            "visible_loss": visible_loss,
            "cfm_loss": cfm_loss,
            "mae_loss": mae_loss,
            "dict_loss": dict_loss_value,
            "quantile_loss": quantile_loss_value,
            "fft_loss": fft_loss_value,
            "summary_loss": summary_loss,
            "summary_view_loss": summary_view_loss,
            "stimulus_loss": stimulus_loss_value,
            "contrastive_loss": contrastive_loss,
            "subject_loss": subject_loss,
            **{name: diag.get(name, zero.detach()) for name in CAPACITY_DIAGNOSTIC_KEYS},
            **{
                k: diag[k]
                for k in (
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
                )
            },
            "weights": weights,
            "mask": loss_mask,
            "jepa_mask": jepa_loss_mask,
            "reconstruct_mask": reconstruct_mask,
            "valid": valid,
        }
