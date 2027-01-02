"""v0.3 temporal architecture scout. No changes to the frozen v0.2 trunk."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from .block import RMSNorm, TransformerBlock
from .model import EEGModelConfig, EEGNeoBERT
from .stem import PatchStem


class EEGConvNeXtBlock(nn.Module):
    """One temporal residual, not a mixer inside a second Transformer block."""

    kind = "x"

    def __init__(self, dim: int, hidden_dim: int, kernel_size: int = 7, *,
                 norm_eps: float = 1e-5, layer_scale_init: float = 0.1):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0 or hidden_dim < 1:
            raise ValueError("expected an odd positive kernel and positive hidden_dim")
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2,
                                groups=dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps=norm_eps)
        self.pw1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
        # pw2 is the sole output projection. Use the Safe Linear initializer,
        # but LayerScale alone on x: no extra 1/sqrt(2*depth) attenuation.
        self.apply(EEGNeoBERT._init_weights)

    def forward(self, x, coords, key_valid, valid):
        b, t, c, d = x.shape
        # Reapply the fixed key support even when a hidden query received a
        # nonzero update at a previous layer. Never compact the physical grid.
        z = x.masked_fill(~key_valid.unsqueeze(-1), 0)
        z = self.dwconv(z.permute(0, 2, 3, 1).reshape(b * c, d, t))
        z = z.reshape(b, c, d, t).permute(0, 3, 1, 2)
        z = self.pw2(self.act(self.pw1(self.norm(z))))
        return (x + self.gamma.to(dtype=z.dtype) * z).masked_fill(~valid.unsqueeze(-1), 0)


@dataclass
class ScoutConfig(EEGModelConfig):
    convnext_hidden_size: int | None = None

    def __post_init__(self):
        layout = tuple(self.layer_types or ())
        if not layout or set(layout) - set("tscx"):
            raise ValueError("scout layer_types must be an explicit t/s/c/x layout")
        # Apply the common EEG schema to x as a temporal slot. Only the
        # scout stack consumes x; no placeholder attention is constructed.
        self.layer_types = tuple("t" if k == "x" else k for k in layout)
        super().__post_init__()
        self.layer_types = layout
        if "x" in layout and (self.convnext_hidden_size is None or self.convnext_hidden_size < 1):
            raise ValueError("x blocks require convnext_hidden_size > 0")
        if (self.num_register_tokens or self.use_spd or self.conv_kernel or self.temporal_window
                or self.use_legendre or self.use_query_unification or self.dropout or self.drop_path_rate):
            raise ValueError("scout supports only the original Safe stem/attention and no dropout")


class _ScoutStack(nn.Module):
    def __init__(self, cfg: ScoutConfig):
        super().__init__()
        options = cfg.optimization_flags()
        self.layers = nn.ModuleList()
        for depth, kind in enumerate(cfg.layer_types, start=1):
            if kind == "x":
                self.layers.append(EEGConvNeXtBlock(
                    cfg.hidden_size, cfg.convnext_hidden_size, cfg.temporal_conv_kernel,
                    norm_eps=cfg.norm_eps, layer_scale_init=cfg.layer_scale_init,
                ))
                continue
            layer = TransformerBlock(
                kind, cfg.hidden_size, cfg.num_attention_heads, cfg.intermediate_width,
                norm_eps=cfg.norm_eps, coord_scale=cfg.coord_scale,
                min_wavelength=cfg.rope_min_wavelength, max_wavelength=cfg.rope_max_wavelength,
                qk_norm=cfg.qk_norm, layer_scale_init=cfg.layer_scale_init,
                temporal_conv_width=cfg.temporal_conv_width, temporal_conv_kernel=cfg.temporal_conv_kernel,
                sparse_spatial_attention=options["sparse_spatial_attention"],
                sparse_temporal_attention=options["sparse_temporal_attention"],
                native_rmsnorm=options["native_rmsnorm"], fused_swiglu=options["fused_swiglu"],
            )
            layer.apply(EEGNeoBERT._init_weights)
            if cfg.fix_init_weight:
                with torch.no_grad():
                    layer.attn.wo.weight.div_(math.sqrt(2 * depth))
                    layer.ffn.down.weight.div_(math.sqrt(2 * depth))
            self.layers.append(layer)

    def forward(self, x, coords, key_valid, valid):
        states = []
        for layer in self.layers:
            if isinstance(layer, EEGConvNeXtBlock):
                x = layer(x, coords, key_valid, valid)
            else:
                x = layer(x, coords, key_valid).masked_fill(~valid.unsqueeze(-1), 0)
            states.append(x.flatten(1, 2))
        return states


class _ConvNeXtTrunk(nn.Module):
    """Safe grid and state interface, with separate query and key supports."""

    def __init__(self, config: ScoutConfig):
        super().__init__()
        self.config = config
        self.stem = PatchStem(config.patch_len, config.hidden_size, patch_norm=config.patch_norm,
                              stem_type=config.stem_type, conv_kernels=config.stem_conv_kernels)
        self.stem.apply(EEGNeoBERT._init_weights)
        self.mask_token = nn.Parameter(torch.empty(1, 1, config.hidden_size))
        nn.init.normal_(self.mask_token, std=0.02)
        flags = config.optimization_flags()
        self.sparse_stem = flags["sparse_stem"]
        self.encoder = _ScoutStack(config)
        self.norm = RMSNorm(config.hidden_size, config.norm_eps, use_native=flags["native_rmsnorm"])

    def forward(self, tokens, coords, mask=None, valid=None, grid=None):
        if tokens.ndim not in (3, 4) or coords.ndim not in (3, 4):
            raise ValueError("expected time-major grids or flattened patch and coordinate tensors")
        if grid is None:
            grid = (tokens.shape[1:3] if tokens.ndim == 4 else
                    coords.shape[1:3] if coords.ndim == 4 else (1, tokens.shape[1]))
        b, (t, c) = tokens.shape[0], grid
        if tokens.shape not in ((b, t, c, self.config.patch_len), (b, t*c, self.config.patch_len)):
            raise ValueError("patch shape does not match grid or patch_len")
        if coords.shape not in ((b, t, c, 4), (b, t*c, 4)):
            raise ValueError("coords do not match grid")
        tokens = tokens.reshape(b, t*c, -1)
        if valid is None:
            valid = torch.ones((b, t*c), dtype=torch.bool, device=tokens.device)
        else:
            valid = EEGNeoBERT._flatten_mask(valid, b, t, c, "valid", tokens.device)
        if mask is not None:
            mask = EEGNeoBERT._flatten_mask(mask, b, t, c, "mask", tokens.device)
        keys = valid if mask is None else valid & ~mask
        if mask is not None and self.sparse_stem:
            # The token-local stem can skip hidden inputs, not time slots in
            # the encoder. Keep the stem in the graph even for an empty batch.
            hidden = self.stem(tokens.new_zeros(1, 1, tokens.size(-1))).expand(b, t*c, -1).clone()
            if keys.any():
                hidden[keys] = self.stem(tokens[keys].unsqueeze(0)).squeeze(0)
        else:
            hidden = self.stem(tokens.masked_fill(~keys.unsqueeze(-1), 0), grid=grid)
        if mask is not None:
            hidden = torch.where(mask.unsqueeze(-1), self.mask_token.to(dtype=hidden.dtype), hidden)
        states = self.encoder(hidden.view(b, t, c, -1), coords.reshape(b, t, c, 4),
                              keys.view(b, t, c), valid.reshape(b, t, c))
        return (*states, self.norm(states[-1]))


def build_scout_trunk(model_cfg: Mapping[str, Any]) -> nn.Module:
    raw = dict(model_cfg)
    raw.pop("model_type", None)
    cfg = ScoutConfig(**raw)
    if "x" not in cfg.layer_types:
        return EEGNeoBERT(cfg)  # A1 and A3_C follow the existing 5M path exactly.
    return _ConvNeXtTrunk(cfg)
