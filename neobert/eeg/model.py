"""EEG NeoBERT trunk: patch stem + factorised spatial/temporal encoder.

The token layout is time-major (``n = t * C + c``).  ``forward`` returns
``num_layers + 1`` hidden states, each ``(batch, tokens, hidden)``: the first
``num_layers`` are the block outputs used by multi-depth JEPA, and the last one
is the final-normalised state used for pooling / linear probes.

The default 12-layer stack follows ``t, s, t, f``: factorised temporal and
spatial attention with a periodic full-attention block for cross-axis mixing
(SPERA, arXiv:2610.10571).  Optional windowed/dilated temporal attention
(S-CEReBrO, arXiv:2607.27913) and a Legendre spherical prior (SPERA) are
opt-in ablations; no Mamba/SSM backbone is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .block import HybridStack, RMSNorm, _sdpa
from .stem import PatchStem

__all__ = ["EEGModelConfig", "EEGNeoBERT", "LUNAEGNeoBERT"]

_OPTIMIZATION_DEFAULTS: Dict[str, bool] = {
    "sparse_stem": True,
    "sparse_spatial_attention": True,
    "sparse_temporal_attention": True,
    "fused_swiglu": True,
    "native_rmsnorm": True,
}


@dataclass
class EEGModelConfig:
    """Anchor-sized defaults (29.0M parameters, 448 hidden, 12 layers)."""

    hidden_size: int = 448
    num_hidden_layers: int = 12
    num_attention_heads: int = 7
    intermediate_size: int = 1792
    # 0.5 s @ 256 Hz: matches conf/eeg_pretraining.yaml and the shard writer.
    patch_len: int = 128
    dropout: float = 0.0
    norm_eps: float = 1e-5
    use_spd: bool = False
    spd_eps: float = 1e-5
    spd_residual: bool = True
    # EEGPT PatchNormEmbed: per-patch LayerNorm before token projection.
    patch_norm: bool = False
    # Front-end stem variant: 'linear', 'multiscale', 'spectral' or 'hybrid'.
    # Hybrid is the locked recipe (linear + multi-scale conv + log-FFT).
    stem_type: str = "hybrid"
    stem_conv_kernels: Tuple[int, ...] = (3, 7, 15)
    rope_min_wavelength: float = 0.125
    rope_max_wavelength: float = 8.0
    coord_scale: Tuple[float, float, float, float] = (0.09, 0.09, 0.09, 1.0)
    layer_types: Optional[Tuple[str, ...]] = None
    # LaBraM-style stability knobs (modeling_finetune.py:172-210) and
    # BEiT fix_init_weight (modeling_pretrain.py:100-106).
    qk_norm: bool = True
    layer_scale_init: float = 0.1
    drop_path_rate: float = 0.0
    fix_init_weight: bool = True
    # Depthwise temporal conv (brain2qwerty Conformer) and register tokens
    # (TSPulse / DINOv2).  Both are opt-in.
    conv_kernel: int = 0
    # Pure temporal conv mixer parameters used only by kind='c' blocks.
    temporal_conv_kernel: int = 7
    temporal_conv_width: Optional[int] = None
    num_register_tokens: int = 0
    # S-CEReBrO-style windowed/dilated temporal attention.  0 keeps full
    # temporal attention; a positive value restricts each query to a local
    # dilated neighbourhood (arXiv:2607.27913, Sec. 3.2).
    temporal_window: int = 0
    temporal_dilations: Tuple[int, ...] = (1, 2, 4)
    temporal_shifts: Tuple[int, ...] = (0, 1, -1)
    # SPERA-style Legendre spherical prior in factorised spatial attention
    # (arXiv:2610.10571, Sec. 3.3).  Opt-in; 4D RoPE remains the anchor.
    use_legendre: bool = False
    legendre_degree: int = 4
    # LUNA-style learned-query channel unification in spatial blocks.
    use_query_unification: bool = False
    num_queries: int = 8
    # Exact-equivalence optimization switches (nested under model.optimization
    # in YAML); defaults preserve the optimized path, set to false for the
    # dense reference implementation.
    optimization: Dict[str, bool] = field(default_factory=dict)

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.hidden_size < 2:
            raise ValueError("hidden_size must be >= 2")
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        if self.patch_len < 1:
            raise ValueError("patch_len must be >= 1")
        if len(self.coord_scale) != 4:
            raise ValueError("coord_scale must provide (x, y, z, t) scales")
        if self.layer_types is None:
            # SPERA-style periodic full attention: factorised t/s blocks with
            # every fourth block crossing both axes.
            pattern = ("t", "s", "t", "f")
            self.layer_types = tuple(
                pattern[index % len(pattern)]
                for index in range(self.num_hidden_layers)
            )
        else:
            self.layer_types = tuple(str(kind) for kind in self.layer_types)
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must match num_hidden_layers")
        if any(kind not in ("s", "t", "f", "h", "o", "c", "p") for kind in self.layer_types):
            raise ValueError(
                "layer_types entries must be 's', 't', 'f', 'h', 'o', 'c' or 'p'"
            )
        if "p" in self.layer_types and self.num_attention_heads % 2 != 0:
            raise ValueError(
                "parallel criss-cross ('p') layers require an even num_attention_heads"
            )
        if self.temporal_conv_kernel < 1 or self.temporal_conv_kernel % 2 == 0:
            raise ValueError("temporal_conv_kernel must be a positive odd integer")
        if self.temporal_conv_width is not None and self.temporal_conv_width < 1:
            raise ValueError("temporal_conv_width must be >= 1")
        if self.temporal_window < 0:
            raise ValueError("temporal_window must be >= 0")
        if not self.temporal_dilations or any(
            dilation < 1 for dilation in self.temporal_dilations
        ):
            raise ValueError("temporal_dilations must be positive")
        if not self.temporal_shifts:
            raise ValueError("temporal_shifts must not be empty")
        if self.legendre_degree < 0:
            raise ValueError("legendre_degree must be >= 0")
        if self.num_queries < 1:
            raise ValueError("num_queries must be >= 1")
        if self.use_query_unification and self.use_legendre:
            raise ValueError(
                "use_query_unification and use_legendre are mutually exclusive"
            )
        if not 0.0 <= self.layer_scale_init:
            raise ValueError("layer_scale_init must be >= 0")
        if not 0.0 <= self.drop_path_rate <= 1.0:
            raise ValueError("drop_path_rate must be in [0, 1]")
        if self.conv_kernel < 0 or self.conv_kernel % 2 == 0 and self.conv_kernel:
            raise ValueError("conv_kernel must be zero or a positive odd integer")
        if self.num_register_tokens < 0:
            raise ValueError("num_register_tokens must be >= 0")
        if self.stem_type not in ("linear", "multiscale", "spectral", "hybrid"):
            raise ValueError(
                "stem_type must be 'linear', 'multiscale', 'spectral' or 'hybrid'"
            )
        if not self.stem_conv_kernels or any(
            k < 1 or k % 2 == 0 for k in self.stem_conv_kernels
        ):
            raise ValueError("stem_conv_kernels must contain positive odd integers")
        if self.optimization is None:
            self.optimization = {}
        if not isinstance(self.optimization, Mapping):
            raise ValueError("optimization must be a mapping of flag -> bool")
        unknown = sorted(set(self.optimization) - set(_OPTIMIZATION_DEFAULTS))
        if unknown:
            raise ValueError(
                f"unknown model.optimization flags {unknown}; supported "
                f"flags are {sorted(_OPTIMIZATION_DEFAULTS)}"
            )
        self.optimization = {
            str(key): bool(value) for key, value in self.optimization.items()
        }

    def optimization_flags(self) -> Dict[str, bool]:
        flags = dict(_OPTIMIZATION_DEFAULTS)
        flags.update(self.optimization)
        return flags

    @classmethod
    def channel_independent(cls, num_hidden_layers: int = 12, **kwargs) -> "EEGModelConfig":
        """No spatial mixing: all-temporal blocks (BrainBERT / PatchTST baseline)."""
        kwargs.pop("layer_types", None)
        return cls(
            num_hidden_layers=num_hidden_layers,
            layer_types=tuple("t" for _ in range(num_hidden_layers)),
            **kwargs,
        )

    @property
    def intermediate_width(self) -> int:
        """SwiGLU width: 2/3 of the nominal size, rounded up to a multiple of 8."""
        width = int(2 * self.intermediate_size / 3)
        return 8 * ((width + 7) // 8)


class EEGNeoBERT(nn.Module):
    """Encoder-only EEG trunk."""

    def __init__(self, config: EEGModelConfig):
        super().__init__()
        self.config = config
        self.stem = PatchStem(
            patch_len=config.patch_len,
            hidden_size=config.hidden_size,
            use_spd=config.use_spd,
            spd_eps=config.spd_eps,
            spd_residual=config.spd_residual,
            dropout=config.dropout,
            patch_norm=config.patch_norm,
            stem_type=config.stem_type,
            conv_kernels=config.stem_conv_kernels,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.register_tokens = (
            nn.Parameter(
                torch.zeros(1, 1, config.num_register_tokens, config.hidden_size)
            )
            if config.num_register_tokens > 0
            else None
        )
        flags = config.optimization_flags()
        self.sparse_stem = flags["sparse_stem"]
        self.encoder = HybridStack(
            layer_types=config.layer_types,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_width,
            dropout=config.dropout,
            norm_eps=config.norm_eps,
            coord_scale=config.coord_scale,
            min_wavelength=config.rope_min_wavelength,
            max_wavelength=config.rope_max_wavelength,
            qk_norm=config.qk_norm,
            layer_scale_init=config.layer_scale_init,
            drop_path_rate=config.drop_path_rate,
            conv_kernel=config.conv_kernel,
            temporal_conv_kernel=config.temporal_conv_kernel,
            temporal_conv_width=config.temporal_conv_width,
            temporal_window=config.temporal_window,
            temporal_dilations=config.temporal_dilations,
            temporal_shifts=config.temporal_shifts,
            use_legendre=config.use_legendre,
            legendre_degree=config.legendre_degree,
            use_query_unification=config.use_query_unification,
            num_queries=config.num_queries,
            sparse_spatial_attention=flags["sparse_spatial_attention"],
            sparse_temporal_attention=flags["sparse_temporal_attention"],
            fused_swiglu=flags["fused_swiglu"],
            native_rmsnorm=flags["native_rmsnorm"],
        )
        self.norm = RMSNorm(
            config.hidden_size,
            config.norm_eps,
            use_native=flags["native_rmsnorm"],
        )
        if not flags["native_rmsnorm"]:
            for module in self.modules():
                if isinstance(module, RMSNorm):
                    module.use_native = False
        self.apply(self._init_weights)
        nn.init.normal_(self.mask_token, std=0.02)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=0.02)
        if config.fix_init_weight:
            self._fix_init_weight()

    def _fix_init_weight(self) -> None:
        """BEiT/LaBraM residual rescaling (modeling_pretrain.py:100-106)."""
        for layer_id, block in enumerate(self.encoder.layers, start=1):
            scale = math.sqrt(2.0 * layer_id)
            if hasattr(block.attn, "wo"):
                block.attn.wo.weight.data.div_(scale)
            elif hasattr(block.attn, "out"):
                block.attn.out.weight.data.div_(scale)
            block.ffn.down.weight.data.div_(scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    @staticmethod
    def _flatten_mask(
        mask: torch.Tensor,
        batch: int,
        times: int,
        channels: int,
        name: str,
        device: torch.device,
    ) -> torch.Tensor:
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must be a boolean tensor")
        mask = mask.to(device=device)
        if mask.shape == (batch, times, channels):
            return mask.reshape(batch, times * channels)
        if mask.shape == (batch, times * channels):
            return mask
        raise ValueError(
            f"{name} must be (batch, time_windows, channels) or "
            f"(batch, time_windows * channels)"
        )

    def forward(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        grid: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Encode patches and return every layer output plus the final state.

        ``tokens``: ``(B, T, C, patch)`` or ``(B, T*C, patch)``.
        ``coords``: ``(B, T, C, 4)`` or ``(B, T*C, 4)``.
        ``mask``: ``True`` for tokens replaced by the mask token.
        ``valid``: ``True`` for real tokens; ``False`` for montage padding.
        """
        if tokens.dim() == 4:
            batch, times, channels, patch = tokens.shape
            tokens = tokens.reshape(batch, times * channels, patch)
            if grid is None:
                grid = (times, channels)
        if tokens.dim() != 3:
            raise ValueError("tokens must be (B, T, C, P) or (B, T*C, P)")
        batch, num_tokens, patch = tokens.shape
        if patch != self.config.patch_len:
            raise ValueError(
                f"patch_len={patch} does not match model config "
                f"{self.config.patch_len}"
            )

        if coords.dim() == 4:
            if grid is None:
                grid = (coords.shape[1], coords.shape[2])
            coords = coords.reshape(batch, num_tokens, 4)
        if tuple(coords.shape) != (batch, num_tokens, 4):
            raise ValueError("coords must be (B, T, C, 4) or (B, T*C, 4)")

        if grid is None:
            grid = (1, num_tokens)
        times, channels = grid
        if times * channels != num_tokens:
            raise ValueError("grid does not match the token count")

        if mask is not None:
            mask = self._flatten_mask(
                mask, batch, times, channels, "mask", tokens.device
            )
        if valid is not None:
            valid = self._flatten_mask(
                valid, batch, times, channels, "valid", tokens.device
            )
        else:
            valid = torch.ones(
                batch, num_tokens, dtype=torch.bool, device=tokens.device
            )
        key_valid = valid if mask is None else valid & ~mask

        # Zero masked and padded supports *before* the stem: SPD whitening
        # mixes channels inside a window, and the visible tokens must not see
        # the values hidden by the mask (or arbitrary padding values).
        support = key_valid
        tokens = tokens.masked_fill(~support.unsqueeze(-1), 0.0)
        if (
            mask is not None
            and self.sparse_stem
            and self.stem.spd is None
            and self.stem.dropout.p == 0.0
        ):
            # Token-wise stem (no SPD): masked positions are overwritten by
            # the mask token below and padded positions always carry zero
            # patches, so run the stem only on valid unmasked tokens and
            # stamp the shared zero-patch embedding elsewhere.
            zero = self.stem(
                tokens.new_zeros((1, 1, patch)), grid=None
            ).reshape(self.config.hidden_size)
            hidden = zero.expand(batch, num_tokens, -1).clone()
            keep = key_valid
            if bool(keep.any()):
                kept = self.stem(
                    tokens[keep].unsqueeze(0), grid=None
                ).squeeze(0)
                hidden[keep] = kept
        else:
            hidden = self.stem(tokens, grid=grid)
        if mask is not None:
            hidden = torch.where(
                mask.unsqueeze(-1), self.mask_token.expand_as(hidden), hidden
            )
        hidden = hidden.reshape(
            batch, times, channels, self.config.hidden_size
        )
        coords4 = coords.reshape(batch, times, channels, 4)
        valid4 = key_valid.reshape(batch, times, channels)

        registers = self.config.num_register_tokens
        if registers > 0:
            # Registers are extra channels: they are updated by both spatial
            # and temporal attention but are stripped before the states are
            # returned, so the objective's (B, T*C, H) contract is unchanged.
            reg_hidden = self.register_tokens.expand(
                batch, times, registers, self.config.hidden_size
            )
            hidden = torch.cat((hidden, reg_hidden), dim=2)
            reg_coords = torch.zeros(
                batch, times, registers, 4, device=coords.device, dtype=coords.dtype
            )
            raw_valid4 = valid.reshape(batch, times, channels)
            valid_f = raw_valid4.to(coords.dtype)
            reg_t = (coords4[..., 3] * valid_f).sum(
                dim=2, keepdim=True
            ) / valid_f.sum(dim=2, keepdim=True).clamp_min(1.0)
            reg_coords[..., 3] = reg_t
            coords4 = torch.cat((coords4, reg_coords), dim=2)
            reg_valid = torch.ones(
                batch, times, registers, dtype=torch.bool, device=tokens.device
            )
            valid4 = torch.cat((valid4, reg_valid), dim=2)

        states = self.encoder(hidden, coords4, valid4)
        if registers > 0:
            states = [
                state.reshape(
                    batch, times, channels + registers, self.config.hidden_size
                )[:, :, :channels, :]
                for state in states
            ]
        final = self.norm(states[-1])

        flat = [
            state.reshape(batch, num_tokens, self.config.hidden_size)
            for state in states
        ]
        flat.append(final.reshape(batch, num_tokens, self.config.hidden_size))
        return tuple(flat)


def _fibonacci_sphere(
    num_points: int, scale: Tuple[float, float, float]
) -> torch.Tensor:
    """Deterministic well-separated 3D anchor coordinates for Q latent slots."""
    if num_points == 1:
        pts = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    else:
        golden = math.pi * (3.0 - math.sqrt(5.0))
        coords = []
        for i in range(num_points):
            z = 1.0 - 2.0 * (i + 0.5) / num_points
            radius = math.sqrt(max(0.0, 1.0 - z * z))
            theta = golden * i
            coords.append(
                (radius * math.cos(theta), radius * math.sin(theta), z)
            )
        pts = torch.tensor(coords, dtype=torch.float32)
    return pts * torch.tensor(scale, dtype=torch.float32).view(1, 3)


class _CrossAttention(nn.Module):
    """Lightweight multi-head cross-attention used by :class:`LUNAEGNeoBERT`."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        qk_norm: bool = True,
        norm_eps: float = 1e-5,
        use_spatial_bias: bool = False,
        spatial_beta_init: float = 4.0,
        spatial_beta_min: float = 2.0,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm_q = RMSNorm(hidden_size, norm_eps)
        self.norm_kv = RMSNorm(hidden_size, norm_eps)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.kv_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_dropout = float(dropout)
        self.use_spatial_bias = bool(use_spatial_bias)
        self.spatial_beta_init = float(spatial_beta_init)
        self.spatial_beta_min = float(spatial_beta_min)
        if self.use_spatial_bias:
            self.spatial_log_beta = nn.Parameter(
                torch.full((num_heads,), self.spatial_beta_init)
            )
        else:
            self.register_parameter("spatial_log_beta", None)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
        q_xyz: Optional[torch.Tensor] = None,
        k_xyz: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rows, num_q, hidden = queries.shape
        num_k = context.shape[1]
        q = (
            self.q_proj(self.norm_q(queries))
            .reshape(rows, num_q, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        kv = self.kv_proj(self.norm_kv(context)).reshape(
            rows, num_k, 2, self.num_heads, self.head_dim
        )
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.q_norm is not None:
            # Cast back to v.dtype so LayerNorm never upcasts bf16 SDPA.
            q = self.q_norm(q).to(v.dtype)
            k = self.k_norm(k).to(v.dtype)
        k = k.to(q.dtype)
        v = v.to(q.dtype)

        attn_mask = None
        has_valid = None
        if self.use_spatial_bias and q_xyz is not None and k_xyz is not None:
            dist2 = torch.cdist(q_xyz.float(), k_xyz.float(), p=2).pow(2)
            beta = (
                self.spatial_beta_min + F.softplus(self.spatial_log_beta.float())
            ).view(1, self.num_heads, 1, 1)
            bias = -beta * dist2.unsqueeze(1)
            if key_valid is not None:
                has_valid = key_valid.any(dim=-1)
                safe = key_valid | ~has_valid.unsqueeze(-1)
                bias = bias.masked_fill(~safe[:, None, None, :], -1e9)
            attn_mask = bias.to(q.dtype)
        elif key_valid is not None:
            has_valid = key_valid.any(dim=-1)
            safe = key_valid | ~has_valid.unsqueeze(-1)
            attn_mask = safe[:, None, None, :]

        out = _sdpa(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout,
            training=self.training,
        )
        if has_valid is not None:
            out = out * has_valid[:, None, None, None].to(out.dtype)
        out = out.transpose(1, 2).reshape(rows, num_q, hidden)
        return self.wo(out)


class LUNAEGNeoBERT(nn.Module):
    """Full LUNA temporal-on-latent EEG backbone with Coord-queried Per-channel JEPA.

    Unlike :class:`EEGNeoBERT` with ``use_query_unification=True`` (which mixes
    channels inside each ``'s'`` block and keeps ``(B, T, C, H)`` throughout),
    ``LUNAEGNeoBERT`` compresses ``C -> Q`` once right after the patch stem and
    runs the entire ``HybridStack`` on ``(B, T, Q, H)`` (reducing temporal
    complexity from ``O(C * T^2)`` to ``O(Q * T^2)``).  A lightweight shared
    coordinate-queried cross-attention decoder then expands latent states back
    to ``(B, T*C, H)`` so existing per-channel JEPA objectives, maskers and
    probes work unchanged; pass ``return_latents=True`` to inspect the compact
    ``(B, T*Q, H)`` latent states directly.
    """

    def __init__(self, config: EEGModelConfig):
        super().__init__()
        self.config = config
        self.num_queries = int(config.num_queries)
        self.stem = PatchStem(
            patch_len=config.patch_len,
            hidden_size=config.hidden_size,
            use_spd=config.use_spd,
            spd_eps=config.spd_eps,
            spd_residual=config.spd_residual,
            dropout=config.dropout,
            patch_norm=config.patch_norm,
            stem_type=config.stem_type,
            conv_kernels=config.stem_conv_kernels,
        )
        self.register_buffer(
            "coord_scale_xyz",
            torch.as_tensor(config.coord_scale[:3], dtype=torch.float32),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(3, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.latent_queries = nn.Parameter(
            torch.zeros(1, self.num_queries, config.hidden_size)
        )
        self.latent_mask_token = nn.Parameter(
            torch.zeros(1, 1, self.num_queries, config.hidden_size)
        )
        self.register_buffer(
            "latent_xyz",
            _fibonacci_sphere(self.num_queries, config.coord_scale[:3]),
        )
        self.unify = _CrossAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.dropout,
            qk_norm=config.qk_norm,
            norm_eps=config.norm_eps,
            use_spatial_bias=True,
        )
        flags = config.optimization_flags()
        self.latent_in_norm = RMSNorm(
            config.hidden_size,
            config.norm_eps,
            use_native=flags["native_rmsnorm"],
        )
        # Latent trunk runs strictly on (B, T, Q, H); electrode-specific
        # Legendre/QueryUnification options are disabled inside the latent stack.
        self.encoder = HybridStack(
            layer_types=config.layer_types,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_width,
            dropout=config.dropout,
            norm_eps=config.norm_eps,
            coord_scale=config.coord_scale,
            min_wavelength=config.rope_min_wavelength,
            max_wavelength=config.rope_max_wavelength,
            qk_norm=config.qk_norm,
            layer_scale_init=config.layer_scale_init,
            drop_path_rate=config.drop_path_rate,
            conv_kernel=config.conv_kernel,
            temporal_conv_kernel=config.temporal_conv_kernel,
            temporal_conv_width=config.temporal_conv_width,
            temporal_window=config.temporal_window,
            temporal_dilations=config.temporal_dilations,
            temporal_shifts=config.temporal_shifts,
            use_legendre=False,
            use_query_unification=False,
            sparse_spatial_attention=flags["sparse_spatial_attention"],
            sparse_temporal_attention=flags["sparse_temporal_attention"],
            fused_swiglu=flags["fused_swiglu"],
            native_rmsnorm=flags["native_rmsnorm"],
        )
        self.norm = RMSNorm(
            config.hidden_size,
            config.norm_eps,
            use_native=flags["native_rmsnorm"],
        )
        self.channel_decoder = _CrossAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.dropout,
            qk_norm=config.qk_norm,
            norm_eps=config.norm_eps,
            use_spatial_bias=True,
        )
        self.decode_norm = RMSNorm(
            config.hidden_size,
            config.norm_eps,
            use_native=flags["native_rmsnorm"],
        )
        if not flags["native_rmsnorm"]:
            for module in self.modules():
                if isinstance(module, RMSNorm):
                    module.use_native = False
        self.apply(EEGNeoBERT._init_weights)
        nn.init.normal_(self.latent_queries, std=0.02)
        nn.init.normal_(self.latent_mask_token, std=0.02)
        with torch.no_grad():
            self.unify.spatial_log_beta.fill_(self.unify.spatial_beta_init)
            self.channel_decoder.spatial_log_beta.fill_(
                self.channel_decoder.spatial_beta_init
            )
        if config.fix_init_weight:
            self._fix_init_weight()

    def _fix_init_weight(self) -> None:
        for layer_id, block in enumerate(self.encoder.layers, start=1):
            scale = math.sqrt(2.0 * layer_id)
            if hasattr(block.attn, "wo"):
                block.attn.wo.weight.data.div_(scale)
            elif hasattr(block.attn, "out"):
                block.attn.out.weight.data.div_(scale)
            block.ffn.down.weight.data.div_(scale)

    def forward(
        self,
        tokens: torch.Tensor,
        coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        grid: Optional[Tuple[int, int]] = None,
        return_latents: bool = False,
        output_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        """Encode on ``Q`` latents and decode per-channel states via 3D coords.

        Returns ``num_layers + 1`` hidden states of shape ``(B, T*C, H)`` (or
        ``(B, T*Q, H)`` when ``return_latents=True``).
        """
        if tokens.dim() == 4:
            batch, times, channels, patch = tokens.shape
            tokens = tokens.reshape(batch, times * channels, patch)
            if grid is None:
                grid = (times, channels)
        if tokens.dim() != 3:
            raise ValueError("tokens must be (B, T, C, P) or (B, T*C, P)")
        batch, num_tokens, patch = tokens.shape
        if patch != self.config.patch_len:
            raise ValueError(
                f"patch_len={patch} does not match model config "
                f"{self.config.patch_len}"
            )

        if coords.dim() == 4:
            if grid is None:
                grid = (coords.shape[1], coords.shape[2])
            coords = coords.reshape(batch, num_tokens, 4)
        if tuple(coords.shape) != (batch, num_tokens, 4):
            raise ValueError("coords must be (B, T, C, 4) or (B, T*C, 4)")

        if grid is None:
            grid = (1, num_tokens)
        times, channels = grid
        if times * channels != num_tokens:
            raise ValueError("grid does not match the token count")

        if mask is not None:
            mask = EEGNeoBERT._flatten_mask(
                mask, batch, times, channels, "mask", tokens.device
            )
        if valid is not None:
            valid = EEGNeoBERT._flatten_mask(
                valid, batch, times, channels, "valid", tokens.device
            )
        else:
            valid = torch.ones(
                batch, num_tokens, dtype=torch.bool, device=tokens.device
            )
        key_valid = valid if mask is None else valid & ~mask

        # Zero masked/padded tokens before the stem so SPD/stem never leak.
        tokens = tokens.masked_fill(~key_valid.unsqueeze(-1), 0.0)
        chan_hidden = self.stem(tokens, grid=grid).reshape(
            batch, times, channels, self.config.hidden_size
        )
        coords4 = coords.reshape(batch, times, channels, 4)
        key_valid4 = key_valid.reshape(batch, times, channels)
        raw_valid4 = valid.reshape(batch, times, channels)

        xyz = (
            coords4[..., :3].float() / self.coord_scale_xyz
        ).to(chan_hidden.dtype)
        lxyz_norm = (
            (self.latent_xyz / self.coord_scale_xyz)
            .to(chan_hidden.dtype)
            .view(1, 1, self.num_queries, 3)
            .expand(batch, times, self.num_queries, 3)
        )
        coord_embed = self.coord_mlp(xyz)
        chan_kv = (chan_hidden + coord_embed).reshape(
            batch * times, channels, self.config.hidden_size
        )
        queries = self.latent_queries.expand(batch * times, -1, -1).to(
            chan_hidden.dtype
        )
        latents = self.latent_in_norm(
            self.unify(
                queries,
                chan_kv,
                key_valid4.reshape(batch * times, channels),
                q_xyz=lxyz_norm.reshape(batch * times, self.num_queries, 3),
                k_xyz=xyz.reshape(batch * times, channels, 3),
            )
        ).reshape(batch, times, self.num_queries, self.config.hidden_size)

        # Whole-window masked frames have no visible electrodes: replace their
        # latents with latent_mask_token and mask them on the key side.
        window_has_context = key_valid4.any(dim=-1)
        latents = torch.where(
            window_has_context[:, :, None, None],
            latents,
            self.latent_mask_token.expand_as(latents).to(latents.dtype),
        )
        latent_valid = window_has_context[:, :, None].expand(
            batch, times, self.num_queries
        )

        # Build continuous (x, y, z, t) coordinates for the Q latent slots.
        latent_coords = torch.zeros(
            batch,
            times,
            self.num_queries,
            4,
            device=coords.device,
            dtype=coords.dtype,
        )
        latent_coords[..., :3] = self.latent_xyz.to(coords.dtype).view(
            1, 1, self.num_queries, 3
        )
        valid_f = raw_valid4.to(coords.dtype)
        win_t = (coords4[..., 3] * valid_f).sum(dim=2, keepdim=True) / (
            valid_f.sum(dim=2, keepdim=True).clamp_min(1.0)
        )
        latent_coords[..., 3] = win_t

        latent_states = self.encoder(latents, latent_coords, latent_valid)
        final_latent = self.norm(latent_states[-1])
        all_latents = [*latent_states, final_latent]

        if return_latents:
            return tuple(
                state.reshape(
                    batch, times * self.num_queries, self.config.hidden_size
                )
                for state in all_latents
            )

        coord_q = coord_embed.reshape(
            batch * times, channels, self.config.hidden_size
        )
        num_states = len(all_latents)
        if output_layers is not None:
            decode_indices = {
                (int(idx) + num_states) % num_states for idx in output_layers
            }
        else:
            decode_indices = None
        decoded_states: list[Optional[torch.Tensor]] = []
        for idx, state in enumerate(all_latents):
            if decode_indices is not None and idx not in decode_indices:
                decoded_states.append(None)
                continue
            decoded = self.decode_norm(
                self.channel_decoder(
                    coord_q,
                    state.reshape(
                        batch * times, self.num_queries, self.config.hidden_size
                    ),
                    key_valid=None,
                    q_xyz=xyz.reshape(batch * times, channels, 3),
                    k_xyz=lxyz_norm.reshape(batch * times, self.num_queries, 3),
                )
            )
            decoded_states.append(
                decoded.reshape(batch, num_tokens, self.config.hidden_size)
            )
        return tuple(decoded_states)
