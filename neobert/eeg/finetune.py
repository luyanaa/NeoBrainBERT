"""Downstream adaptation tracks aligned with EEGPT, NeuralBench, and LaBraM.

Implements:
- Track B (``frozen_eegpt_adapter``): ``Conv1dWithConstraint`` spatial channel
  adapter + frozen trunk + constrained output head (EEGPT recipe).
- Track C (``lpft_no-agg_attentive``): attentive head warmup with frozen trunk,
  then joint fine-tuning with layer-wise LR decay (NeuralBench LP-FT recipe).
- Track D (``finetune_full`` / LaBraM E4): end-to-end AdamW with LLRD=0.65,
  cosine warmup, ``betas=(0.9, 0.98)``, ``weight_decay=0.05``,
  ``drop_path=0.1``, ``grad_clip=3.0``, and dev-only checkpoint selection.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .benchmark import classification_metrics, regression_metrics
from .block import DropPath
from .probe import AttentiveProbe

__all__ = [
    "Conv1dWithConstraint",
    "SpatialChannelAdapter",
    "EEGPTAdapterModel",
    "build_llrd_param_groups",
    "set_drop_path_rate",
    "fit_eegpt_adapter",
    "evaluate_eegpt_adapter",
    "fit_lpft",
    "fit_finetune_llrd",
    "predict_trunk_head",
]


class Conv1dWithConstraint(nn.Conv1d):
    """1D convolution whose output-channel filters obey an L2 max-norm bound."""

    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if max_norm <= 0.0:
            raise ValueError("max_norm must be positive")
        self.max_norm = float(max_norm)

    def _scale(self) -> torch.Tensor:
        w = self.weight.detach().reshape(self.weight.shape[0], -1)
        norm = w.norm(dim=1).clamp_min(1e-12)
        return (self.max_norm / norm).clamp(max=1.0).view(-1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(
            x,
            self.weight * self._scale(),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    @torch.no_grad()
    def constrain(self) -> "Conv1dWithConstraint":
        self.weight.mul_(self._scale())
        return self


class SpatialChannelAdapter(nn.Module):
    """EEGPT-style 1x1 constrained spatial channel filter applied before patching.

    Operates on ``(B, T, C, P)`` patches by mixing along the channel axis ``C``
    at every sample instant.  When ``residual=True`` and ``in_channels == out_channels``,
    starts near the identity so early training preserves pretrained coordinates.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        *,
        max_norm: float = 1.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels) if out_channels is not None else self.in_channels
        self.residual = bool(residual) and (self.in_channels == self.out_channels)
        self.chan_conv = Conv1dWithConstraint(
            self.in_channels,
            self.out_channels,
            kernel_size=1,
            bias=False,
            max_norm=max_norm,
        )
        with torch.no_grad():
            if self.residual:
                nn.init.zeros_(self.chan_conv.weight)
            else:
                nn.init.xavier_uniform_(self.chan_conv.weight)
                self.chan_conv.constrain()

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.dim() != 4:
            raise ValueError(f"patches must be (B, T, C, P), got {patches.shape}")
        b, t, c, p = patches.shape
        if c != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {c}")
        x = patches.permute(0, 2, 1, 3).reshape(b, c, t * p)
        y = self.chan_conv(x).reshape(b, self.out_channels, t, p).permute(0, 2, 1, 3)
        if self.residual:
            return patches + y
        return y.contiguous()

    @torch.no_grad()
    def constrain(self) -> "SpatialChannelAdapter":
        self.chan_conv.constrain()
        return self


class EEGPTAdapterModel(nn.Module):
    """Trainable ``SpatialChannelAdapter`` + frozen trunk + constrained head."""

    def __init__(
        self,
        trunk: nn.Module,
        *,
        in_channels: int,
        num_outputs: int,
        out_channels: Optional[int] = None,
        tap_index: int = -1,
        num_queries: int = 4,
        num_heads: int = 4,
        head_hidden: int = 64,
        dropout: float = 0.5,
        max_norm: float = 1.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.trunk = trunk
        for p in self.trunk.parameters():
            p.requires_grad_(False)
        self.trunk.eval()
        self.tap_index = int(tap_index)
        hidden = int(trunk.config.hidden_size)
        n_heads = num_heads if hidden % num_heads == 0 else max(
            d for d in range(1, min(num_heads, hidden) + 1) if hidden % d == 0
        )
        self.adapter = SpatialChannelAdapter(
            in_channels=in_channels,
            out_channels=out_channels,
            max_norm=max_norm,
            residual=residual,
        )
        self.head = AttentiveProbe(
            hidden_size=hidden,
            num_classes=int(num_outputs),
            num_queries=num_queries,
            num_heads=n_heads,
            hidden=head_hidden,
            dropout=dropout,
            max_norm=max_norm,
            output_max_norm=0.25,
            normalize=True,
        )

    def train(self, mode: bool = True) -> "EEGPTAdapterModel":
        super().train(mode)
        self.trunk.eval()
        return self

    def forward(
        self,
        patches: torch.Tensor,
        coords: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, c, p = patches.shape
        adapted = self.adapter(patches)
        out_c = adapted.shape[2]
        if out_c != c:
            coords_in = coords[:, :, :out_c, :]
            valid_in = torch.ones((b, t * out_c), dtype=torch.bool, device=patches.device)
        else:
            coords_in = coords
            valid_in = (
                valid.reshape(b, t * c)
                if valid is not None
                else torch.ones((b, t * c), dtype=torch.bool, device=patches.device)
            )
        states = self.trunk(
            adapted.reshape(b, t * out_c, p),
            coords=coords_in.reshape(b, t * out_c, 4),
            mask=None,
            valid=valid_in,
            grid=(t, out_c),
        )
        tokens = states[self.tap_index]
        return self.head(tokens, valid_in)

    @torch.no_grad()
    def constrain(self) -> "EEGPTAdapterModel":
        self.adapter.constrain()
        self.head.constrain()
        return self


def set_drop_path_rate(model: nn.Module, rate: float) -> nn.Module:
    """Apply linear stochastic-depth ``DropPath`` schedule to encoder blocks."""
    rate = float(rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError("drop_path rate must be in [0, 1]")
    encoder = getattr(model, "encoder", None)
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    if layers is None or len(layers) == 0:
        return model
    n = len(layers)
    for i, block in enumerate(layers):
        p = rate * (float(i) / float(max(1, n - 1))) if n > 1 else rate
        for mod in block.modules():
            if isinstance(mod, DropPath):
                mod.drop_prob = p
    return model


def _no_weight_decay(name: str, param: torch.Tensor) -> bool:
    low = name.lower()
    if param.ndim <= 1:
        return True
    if any(
        tok in low
        for tok in (
            "bias",
            "norm",
            "gamma",
            "mask_token",
            "register_tokens",
            "latent_queries",
            "latent_mask_token",
            "queries",
        )
    ):
        return True
    return False


def build_llrd_param_groups(
    model: nn.Module,
    head: Optional[nn.Module] = None,
    *,
    base_lr: float = 5e-4,
    weight_decay: float = 0.05,
    llrd: float = 0.65,
) -> List[Dict[str, Any]]:
    """Build LaBraM-style layer-wise LR decay AdamW parameter groups.

    Mapping:
    - stem / coordinate / input unification params: ``layer_id = 0``
    - ``encoder.layers.{i}``: ``layer_id = i + 1``
    - ``norm``, ``channel_decoder``, and ``head``: ``layer_id = L + 1``
    LR scale is ``llrd ** (L + 1 - layer_id)``.
    1D params (norms, biases, LayerScale) and token/query embeddings receive
    ``weight_decay = 0.0``.
    """
    cfg = getattr(model, "config", None)
    num_layers = int(getattr(cfg, "num_hidden_layers", 0))
    if num_layers == 0 and hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        num_layers = len(model.encoder.layers)
    top_layer = num_layers + 1

    buckets: Dict[Tuple[int, float], Dict[str, Any]] = {}

    def _add(param: torch.Tensor, name: str, layer_id: int) -> None:
        if not param.requires_grad:
            return
        wd = 0.0 if _no_weight_decay(name, param) else float(weight_decay)
        key = (int(layer_id), wd)
        if key not in buckets:
            scale = float(llrd) ** float(top_layer - layer_id)
            buckets[key] = {
                "params": [],
                "lr": float(base_lr) * scale,
                "lr_scale": scale,
                "weight_decay": wd,
                "layer_id": int(layer_id),
            }
        buckets[key]["params"].append(param)

    layer_re = re.compile(r"encoder\.layers\.(\d+)\.")
    for name, param in model.named_parameters():
        m = layer_re.search(name)
        if m:
            lid = int(m.group(1)) + 1
        elif name.startswith(("norm.", "channel_decoder.")):
            lid = top_layer
        else:
            lid = 0
        _add(param, name, lid)

    if head is not None:
        for name, param in head.named_parameters():
            _add(param, f"head.{name}", top_layer)

    return [buckets[k] for k in sorted(buckets.keys())]


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _compute_loss(logits: torch.Tensor, target: torch.Tensor, task_type: str) -> torch.Tensor:
    if task_type == "classification":
        return F.cross_entropy(logits, target.long())
    pred = logits.squeeze(-1) if logits.dim() > 1 and logits.shape[-1] == 1 else logits
    return F.mse_loss(pred, target.float())


def _safe_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _forward_trunk_and_head(
    trunk: nn.Module,
    head: nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    tap_index: int,
) -> torch.Tensor:
    b, t, c, p = patches.shape
    v_flat = valid.reshape(b, t * c)
    states = trunk(
        patches.reshape(b, t * c, p),
        coords=coords.reshape(b, t * c, 4),
        mask=None,
        valid=v_flat,
        grid=(t, c),
    )
    tokens = states[tap_index]
    return head(tokens, v_flat)


@torch.no_grad()
def predict_trunk_head(
    trunk: nn.Module,
    head: nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    *,
    tap_index: int = -1,
    batch_size: int = 16,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    dev = _safe_device(device)
    trunk.eval()
    head.eval()
    outs = []
    n = patches.shape[0]
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        logits = _forward_trunk_and_head(
            trunk,
            head,
            patches[start:end].to(dev),
            coords[start:end].to(dev),
            valid[start:end].to(dev),
            tap_index,
        )
        outs.append(logits.float().cpu())
    return torch.cat(outs, dim=0)


def fit_eegpt_adapter(
    trunk: nn.Module,
    patches_train: torch.Tensor,
    coords_train: torch.Tensor,
    valid_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    patches_val: Optional[torch.Tensor] = None,
    coords_val: Optional[torch.Tensor] = None,
    valid_val: Optional[torch.Tensor] = None,
    y_val: Optional[torch.Tensor] = None,
    task_type: str = "classification",
    num_outputs: int = 2,
    tap_index: int = -1,
    num_queries: int = 4,
    num_heads: int = 4,
    head_hidden: int = 64,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    max_norm: float = 1.0,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> EEGPTAdapterModel:
    """Train EEGPT spatial channel adapter + constrained head over frozen trunk."""
    dev = _safe_device(device)
    torch.manual_seed(int(seed))
    frozen_trunk = copy.deepcopy(trunk).to(dev)
    in_channels = int(patches_train.shape[2])
    model = EEGPTAdapterModel(
        frozen_trunk,
        in_channels=in_channels,
        num_outputs=num_outputs,
        tap_index=tap_index,
        num_queries=num_queries,
        num_heads=num_heads,
        head_hidden=head_hidden,
        max_norm=max_norm,
    ).to(dev)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    has_val = patches_val is not None and y_val is not None and patches_val.shape[0] > 0
    best_val = float("inf")
    best_adapter = copy.deepcopy(model.adapter.state_dict())
    best_head = copy.deepcopy(model.head.state_dict())
    gen = torch.Generator().manual_seed(int(seed))
    n = patches_train.shape[0]

    for _ in range(int(epochs)):
        model.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            logits = model(
                patches_train[idx].to(dev),
                coords_train[idx].to(dev),
                valid_train[idx].to(dev),
            )
            loss = _compute_loss(logits, y_train[idx].to(dev), task_type)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 3.0)
            opt.step()
            model.constrain()
        if has_val:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for start in range(0, patches_val.shape[0], max(16, batch_size)):
                    end = min(patches_val.shape[0], start + max(16, batch_size))
                    vl = model(
                        patches_val[start:end].to(dev),
                        coords_val[start:end].to(dev),
                        valid_val[start:end].to(dev),
                    )
                    val_losses.append(float(_compute_loss(vl, y_val[start:end].to(dev), task_type).item()) * (end - start))
                vloss = sum(val_losses) / float(patches_val.shape[0])
            if vloss < best_val:
                best_val = vloss
                best_adapter = copy.deepcopy(model.adapter.state_dict())
                best_head = copy.deepcopy(model.head.state_dict())

    if has_val:
        model.adapter.load_state_dict(best_adapter)
        model.head.load_state_dict(best_head)
    return model.eval()


@torch.no_grad()
def evaluate_eegpt_adapter(
    model: EEGPTAdapterModel,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    y_true: torch.Tensor,
    *,
    task_type: str = "classification",
    subject_ids: Optional[Sequence[Any]] = None,
    batch_size: int = 16,
) -> Tuple[Dict[str, float], np.ndarray]:
    dev = next(model.parameters()).device
    model.eval()
    outs = []
    for start in range(0, patches.shape[0], batch_size):
        end = min(patches.shape[0], start + batch_size)
        outs.append(
            model(
                patches[start:end].to(dev),
                coords[start:end].to(dev),
                valid[start:end].to(dev),
            ).float().cpu()
        )
    logits = torch.cat(outs, dim=0)
    if task_type == "classification":
        probs = F.softmax(logits, dim=-1).numpy()
        metrics = classification_metrics(y_true.cpu().numpy(), probs, num_classes=probs.shape[1])
        return metrics, probs
    preds = (logits.squeeze(-1) if logits.shape[-1] == 1 else logits).numpy()
    metrics = regression_metrics(y_true.cpu().numpy(), preds, subject_ids=subject_ids)
    return metrics, preds


def _make_attentive_head(hidden: int, num_outputs: int, num_queries: int, num_heads: int, head_hidden: int, dropout: float) -> AttentiveProbe:
    n_heads = num_heads if hidden % num_heads == 0 else max(
        d for d in range(1, min(num_heads, hidden) + 1) if hidden % d == 0
    )
    return AttentiveProbe(
        hidden_size=hidden,
        num_classes=int(num_outputs),
        num_queries=num_queries,
        num_heads=n_heads,
        hidden=head_hidden,
        dropout=dropout,
        max_norm=1.0,
        output_max_norm=0.25,
        normalize=True,
    )


def _train_joint_llrd(
    trunk: nn.Module,
    head: AttentiveProbe,
    patches_train: torch.Tensor,
    coords_train: torch.Tensor,
    valid_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    patches_val: Optional[torch.Tensor],
    coords_val: Optional[torch.Tensor],
    valid_val: Optional[torch.Tensor],
    y_val: Optional[torch.Tensor],
    task_type: str,
    tap_index: int,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    base_lr: float,
    weight_decay: float,
    betas: Tuple[float, float],
    llrd: float,
    warmup_ratio: float,
    grad_clip: float,
    drop_path_rate: float,
    seed: int,
    device: torch.device,
) -> Tuple[nn.Module, AttentiveProbe]:
    set_drop_path_rate(trunk, drop_path_rate)
    for p in trunk.parameters():
        p.requires_grad_(True)
    for p in head.parameters():
        p.requires_grad_(True)

    param_groups = build_llrd_param_groups(
        trunk, head, base_lr=base_lr, weight_decay=weight_decay, llrd=llrd
    )
    opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=betas)
    n = patches_train.shape[0]
    steps_per_epoch = max(1, math.ceil(math.ceil(n / float(batch_size)) / float(max(1, grad_accum_steps))))
    total_steps = max(1, steps_per_epoch * int(epochs))
    warmup_steps = max(0, int(round(total_steps * float(warmup_ratio))))

    has_val = patches_val is not None and y_val is not None and patches_val.shape[0] > 0
    best_val = float("inf")
    best_trunk = copy.deepcopy(trunk.state_dict())
    best_head = copy.deepcopy(head.state_dict())
    gen = torch.Generator().manual_seed(int(seed))
    global_step = 0
    accum = max(1, int(grad_accum_steps))
    all_params = [p for g in param_groups for p in g["params"]]

    for _ in range(int(epochs)):
        trunk.train()
        head.train()
        order = torch.randperm(n, generator=gen)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            logits = _forward_trunk_and_head(
                trunk,
                head,
                patches_train[idx].to(device),
                coords_train[idx].to(device),
                valid_train[idx].to(device),
                tap_index,
            )
            loss = _compute_loss(logits, y_train[idx].to(device), task_type)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss during fine-tuning at step {global_step}")
            (loss / float(accum)).backward()
            micro += 1
            if micro % accum == 0 or (start + batch_size >= n):
                mult = _cosine_lr_multiplier(global_step, total_steps, warmup_steps)
                for g in opt.param_groups:
                    g["lr"] = float(base_lr) * float(g["lr_scale"]) * mult
                torch.nn.utils.clip_grad_norm_(all_params, float(grad_clip))
                opt.step()
                head.constrain()
                opt.zero_grad(set_to_none=True)
                global_step += 1

        if has_val:
            val_logits = predict_trunk_head(
                trunk, head, patches_val, coords_val, valid_val,
                tap_index=tap_index, batch_size=max(8, batch_size), device=device,
            )
            vloss = float(_compute_loss(val_logits, y_val.cpu(), task_type).item())
            if vloss < best_val:
                best_val = vloss
                best_trunk = copy.deepcopy(trunk.state_dict())
                best_head = copy.deepcopy(head.state_dict())

    if has_val:
        trunk.load_state_dict(best_trunk)
        head.load_state_dict(best_head)
    set_drop_path_rate(trunk, 0.0)
    return trunk.eval(), head.eval()


def fit_lpft(
    trunk: nn.Module,
    patches_train: torch.Tensor,
    coords_train: torch.Tensor,
    valid_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    patches_val: Optional[torch.Tensor] = None,
    coords_val: Optional[torch.Tensor] = None,
    valid_val: Optional[torch.Tensor] = None,
    y_val: Optional[torch.Tensor] = None,
    task_type: str = "classification",
    num_outputs: int = 2,
    tap_index: int = -1,
    num_queries: int = 4,
    num_heads: int = 4,
    head_hidden: int = 64,
    dropout: float = 0.5,
    lp_epochs: int = 10,
    ft_epochs: int = 5,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lp_lr: float = 1e-3,
    ft_lr: float = 2e-4,
    weight_decay: float = 0.05,
    llrd: float = 0.65,
    drop_path_rate: float = 0.1,
    grad_clip: float = 3.0,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[nn.Module, AttentiveProbe]:
    """NeuralBench LP-FT: frozen attentive probe warmup then LLRD fine-tuning."""
    dev = _safe_device(device)
    torch.manual_seed(int(seed))
    ft_trunk = copy.deepcopy(trunk).to(dev)
    for p in ft_trunk.parameters():
        p.requires_grad_(False)
    ft_trunk.eval()
    head = _make_attentive_head(
        int(ft_trunk.config.hidden_size), num_outputs, num_queries, num_heads, head_hidden, dropout
    ).to(dev)

    # Stage 1: extract frozen training tokens once, then warm up attentive head.
    opt_lp = torch.optim.AdamW(head.parameters(), lr=lp_lr, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(int(seed))
    n = patches_train.shape[0]
    store_dtype = torch.float16 if dev.type in ("mps", "cuda") else torch.float32
    ext_bs = max(8, batch_size)
    cached_toks_list = []
    cached_valid_list = []
    with torch.no_grad():
        for start in range(0, n, ext_bs):
            end = min(n, start + ext_bs)
            b, t, c, p = patches_train[start:end].shape
            vf = valid_train[start:end].to(dev).reshape(b, t * c)
            states = ft_trunk(
                patches_train[start:end].to(dev).reshape(b, t * c, p),
                coords=coords_train[start:end].to(dev).reshape(b, t * c, 4),
                mask=None,
                valid=vf,
                grid=(t, c),
            )
            cached_toks_list.append(states[tap_index].detach().to(device="cpu", dtype=store_dtype))
            cached_valid_list.append(vf.detach().cpu())
    cached_toks = torch.cat(cached_toks_list, dim=0)
    cached_valid = torch.cat(cached_valid_list, dim=0)
    del cached_toks_list, cached_valid_list

    lp_batch = max(32, batch_size)
    for _ in range(int(lp_epochs)):
        head.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, lp_batch):
            idx = order[start : start + lp_batch]
            toks = cached_toks[idx].to(device=dev, dtype=torch.float32)
            vf = cached_valid[idx].to(dev)
            logits = head(toks, vf)
            loss = _compute_loss(logits, y_train[idx].to(dev), task_type)
            opt_lp.zero_grad(set_to_none=True)
            loss.backward()
            opt_lp.step()
            head.constrain()

    del cached_toks, cached_valid

    # Stage 2: joint LLRD fine-tuning.
    return _train_joint_llrd(
        ft_trunk,
        head,
        patches_train,
        coords_train,
        valid_train,
        y_train,
        patches_val=patches_val,
        coords_val=coords_val,
        valid_val=valid_val,
        y_val=y_val,
        task_type=task_type,
        tap_index=tap_index,
        epochs=ft_epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        base_lr=ft_lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
        llrd=llrd,
        warmup_ratio=0.1,
        grad_clip=grad_clip,
        drop_path_rate=drop_path_rate,
        seed=seed + 1000,
        device=dev,
    )


def fit_finetune_llrd(
    trunk: nn.Module,
    patches_train: torch.Tensor,
    coords_train: torch.Tensor,
    valid_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    patches_val: Optional[torch.Tensor] = None,
    coords_val: Optional[torch.Tensor] = None,
    valid_val: Optional[torch.Tensor] = None,
    y_val: Optional[torch.Tensor] = None,
    task_type: str = "classification",
    num_outputs: int = 2,
    tap_index: int = -1,
    num_queries: int = 4,
    num_heads: int = 4,
    head_hidden: int = 64,
    dropout: float = 0.5,
    epochs: int = 10,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    base_lr: float = 5e-4,
    weight_decay: float = 0.05,
    betas: Tuple[float, float] = (0.9, 0.98),
    llrd: float = 0.65,
    warmup_ratio: float = 0.1,
    grad_clip: float = 3.0,
    drop_path_rate: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[nn.Module, AttentiveProbe]:
    """LaBraM-style end-to-end fine-tuning with LLRD=0.65 and cosine warmup."""
    dev = _safe_device(device)
    torch.manual_seed(int(seed))
    ft_trunk = copy.deepcopy(trunk).to(dev)
    head = _make_attentive_head(
        int(ft_trunk.config.hidden_size), num_outputs, num_queries, num_heads, head_hidden, dropout
    ).to(dev)
    return _train_joint_llrd(
        ft_trunk,
        head,
        patches_train,
        coords_train,
        valid_train,
        y_train,
        patches_val=patches_val,
        coords_val=coords_val,
        valid_val=valid_val,
        y_val=y_val,
        task_type=task_type,
        tap_index=tap_index,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        base_lr=base_lr,
        weight_decay=weight_decay,
        betas=betas,
        llrd=llrd,
        warmup_ratio=warmup_ratio,
        grad_clip=grad_clip,
        drop_path_rate=drop_path_rate,
        seed=seed,
        device=dev,
    )
