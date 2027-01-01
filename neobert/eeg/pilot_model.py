"""Next-generation Stem Pilot helpers (S3: Soft DC-Gated Linear Projection).

Kept strictly separate from ``neobert/eeg/model.py`` and ``neobert/eeg/stem.py``
so frozen 29M / 5M Stage 2 code remains byte-identical.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT

__all__ = ["SoftDCGatedLinear", "build_pilot_trunk"]

DEFAULT_DC_GATE_INIT_LOGIT = -2.1972246  # sigmoid ~= 0.10


class SoftDCGatedLinear(nn.Module):
    """Linear patch projection with orthogonal AC/DC decomposition and norm-matched DC gate.

    Given ``W`` of shape ``(D, P)`` and unit constant vector ``v_dc = 1_P / sqrt(P)``:
      - ``w_dc = W @ v_dc``
      - ``W_ac = W - w_dc @ v_dc^T``
      - ``s_ac = ||W_ac||_F / sqrt(max(P - 1, 1))``
      - ``w_dc_hat = w_dc * (s_ac / (||w_dc||_2 + 1e-8))``
      - ``W_eff = W_ac + sigmoid(dc_gate_logit) * (w_dc_hat @ v_dc^T)``

    Matching ``||w_dc_hat||_2`` to the per-direction AC RMS ensures AdamW cannot
    bypass the learnable DC gate simply by inflating the magnitude of ``w_dc``.
    ``dc_gate_logit`` is 1-D (shape ``(1,)``), so ``build_trainer`` places it in
    the ``no_decay`` optimizer group automatically.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        init_logit: float = DEFAULT_DC_GATE_INIT_LOGIT,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"SoftDCGatedLinear expects nn.Linear, got {type(base).__name__}")
        if base.in_features < 1:
            raise ValueError("base.in_features must be >= 1")
        if not math.isfinite(float(init_logit)):
            raise ValueError("init_logit must be finite")
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.weight = nn.Parameter(base.weight.detach().clone())
        if base.bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(base.bias.detach().clone())
        else:
            self.register_parameter("bias", None)
        self.dc_gate_logit = nn.Parameter(
            torch.full((1,), float(init_logit), dtype=base.weight.dtype, device=base.weight.device)
        )
        v_dc = torch.full(
            (self.in_features,),
            1.0 / math.sqrt(float(self.in_features)),
            dtype=torch.float32,
            device=base.weight.device,
        )
        self.register_buffer("_v_dc", v_dc, persistent=False)

    def dc_gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.dc_gate_logit.float()).squeeze()

    def effective_weight(self) -> torch.Tensor:
        """Compute the exact fp32-decomposed projection matrix ``W_eff``."""
        w = self.weight.float()
        p_dim = w.shape[1]
        v_dc = self._v_dc.to(device=w.device, dtype=torch.float32)
        w_dc = w @ v_dc  # (D,)
        w_ac = w - w_dc.unsqueeze(1) * v_dc.unsqueeze(0)
        if p_dim <= 1:
            gate = torch.sigmoid(self.dc_gate_logit.float()).reshape(1, 1)
            return gate * w
        ac_rms = w_ac.norm(p="fro") / math.sqrt(float(p_dim - 1))
        dc_norm = w_dc.norm(p=2)
        w_dc_hat = w_dc * (ac_rms / (dc_norm + 1e-8))
        gate = torch.sigmoid(self.dc_gate_logit.float()).squeeze()
        w_eff = w_ac + (gate * w_dc_hat).unsqueeze(1) * v_dc.unsqueeze(0)
        return w_eff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.effective_weight().to(dtype=x.dtype)
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, w_eff, bias)


_TUPLE_FIELDS = (
    "layer_types",
    "stem_conv_kernels",
    "temporal_dilations",
    "temporal_shifts",
    "coord_scale",
)


def build_pilot_trunk(model_cfg: Mapping[str, Any]) -> Tuple[nn.Module, EEGModelConfig]:
    """Construct ``EEGNeoBERT`` / ``LUNAEGNeoBERT`` with optional pilot wrappers.

    Accepts ``model_type`` in ``{"neobert", "luna", "neobert_pilot"}``.
    Optional keys popped before constructing ``EEGModelConfig``:
      - ``stem_dc_gate`` (bool, default ``False``): wrap ``stem.proj`` with
        :class:`SoftDCGatedLinear`.
      - ``stem_dc_gate_init`` (float, default ``-2.1972246``): initial logit.
    """
    raw = dict(model_cfg)
    model_type = str(raw.pop("model_type", "neobert")).lower()
    stem_dc_gate = bool(raw.pop("stem_dc_gate", False))
    stem_dc_gate_init = float(raw.pop("stem_dc_gate_init", DEFAULT_DC_GATE_INIT_LOGIT))

    for key in _TUPLE_FIELDS:
        if key in raw and raw[key] is not None:
            raw[key] = tuple(raw[key])

    valid_fields = set(EEGModelConfig.__dataclass_fields__.keys())
    unknown = sorted(set(raw.keys()) - valid_fields)
    if unknown:
        raise ValueError(f"unknown EEGModelConfig field(s): {unknown}")
    cfg = EEGModelConfig(**raw)

    model: nn.Module
    if model_type in ("luna", "lunaegneobert", "luna_neobert"):
        model = LUNAEGNeoBERT(cfg)
    elif model_type in ("neobert", "neobert_pilot"):
        model = EEGNeoBERT(cfg)
    else:
        raise ValueError("model.model_type must be 'neobert', 'luna' or 'neobert_pilot'")

    if stem_dc_gate:
        model.stem.proj = SoftDCGatedLinear(model.stem.proj, init_logit=stem_dc_gate_init)
    return model, cfg
