"""NeuroAtlas (arXiv:2605.14698, v0.2.0) backbone wrapper for NeoBrainBERT.

Matches the upstream ``kkontras/NeuroAtlas`` ``BenchmarkBackbone`` interface
(``validate_batch``, ``require_signal``, ``extract_embeddings``,
``forward_features``, ``extract_embeddings_perpatch``, ``metadata``) with zero
hard dependency on the ``neuroatlas`` package.

Key design guarantees:
- Strictly loads L1 bundles (``model_config.yaml`` + ``student.safetensors`` /
  ``teacher_ema.safetensors``) with ``strict=True``; never fills missing weights.
- Respects bipolar montages (``is_bipolar_montage``) by skipping Common Average
  Reference (CAR) and resolving bipolar midpoint coordinates on the scalp sphere.
- Allows sparse clinical/sleep montages (``allow_sparse=True``, e.g. 2ch Sleep-EDF).
- Supports Bakas et al. (2025) ocular/drift confound filtering (``4-40 Hz`` +
  dropping initial ``1.0 s`` post-cue).
- Supports ``window_mode="native"`` and ``"chunk_15s"`` (splitting 30 s sleep
  epochs into two 15 s pretraining-length chunks before pooling).
- Optionally appends per-channel ``log_rms`` summaries (mean/std across valid
  channels) so clinical/sleep tasks retain absolute microvolt scale alongside
  robust-normalized representations.
- Tags every dataset against the 116 gen-2499 pretraining corpora so ``ID-Pretrain``
  datasets are never misreported as ``OOD-Unseen``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
import yaml

from .benchmark import apply_confound_filter, count_parameter_budget
from .data import coords_from_names, is_bipolar_montage
from .model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from .preprocess import (
    PreprocessConfig,
    preprocess_and_qc,
    preprocess_continuous_recording,
    slice_continuous_epoch,
)

__all__ = [
    "GEN2499_PRETRAIN_DATASETS",
    "overlap_status_for_dataset",
    "load_l1_trunk",
    "NeoBrainBERTNeuroAtlasBackbone",
]

# Embedded fallback copy of the 116 gen-2499 pretraining dataset IDs from
# evaluation/ablation_5m_v1/source_overlap_audit.json.
GEN2499_PRETRAIN_DATASETS = frozenset(
    {
        "aguilera", "ahphy_sleep", "bi2014b", "bnci2015_009", "bnci2015_010",
        "bnci2016_002", "bnci2020_001", "bnci2020_002", "bnci2024_001", "bnci2025_001",
        "brandl2020", "castilloscvep", "chang2025", "chen2017singleflicker", "chineseeeg2",
        "dreyer2023a_b_c", "ds002721", "ds002778", "ds003061", "ds003490",
        "ds003626", "ds003751", "ds003774", "ds003825", "ds004504",
        "ds004621", "ds004718", "ds004952", "ds005170", "ds005280",
        "ds005286", "ds005289", "ds005291", "ds005292", "ds005293",
        "ds005385", "ds005505", "ds005506", "ds005507", "ds005508",
        "ds005509", "ds005510", "ds005511", "ds005512", "ds005514",
        "ds005515", "ds005540", "ds006036", "ds006465", "ds007012",
        "ds007020", "ds007052", "ds007056", "ds007069", "ds007096",
        "ds007137", "ds007139", "ds007221", "ds007526", "ds008730",
        "ds008809", "ds008875", "ds009198", "epflp300", "erpcore",
        "gao2026", "grossewentrup2009", "guttmann_mi", "guttmann_p300_4l", "guttmann_p300_5l",
        "guttmann_ssvep", "hefmiich2025", "helsinki", "highgamma", "hinss2021",
        "jeong2020", "kaneshiro2015", "karaone", "kaya", "kojima2024b",
        "kumar2024", "lee2021mobile_erp", "lee2024", "lemon", "liu2020beta",
        "liu2022", "liu2024", "liu2025", "ma2020", "mainsah2025",
        "mamem", "meditation", "mipdb", "nmed_t", "nmt",
        "ofner2017", "ofner_upperlimb", "openbmi", "openmiir", "rozado2015",
        "sadt_driving", "sosulski2019", "speier2017", "tdbrain", "thielen2015",
        "things2", "wairagkar2018", "wang2016", "wang2021", "weibo2014",
        "yang2025", "yi2025", "zhou2020", "zuco1", "zuco2", "zuo2025",
    }
)

# Common benchmark aliases mapping external NeuroAtlas/MOABB names to gen-2499 ids.
_DATASET_ALIASES: Dict[str, str] = {
    "lee2019": "openbmi",
    "lee2019_mi": "openbmi",
    "lee2019_erp": "openbmi",
    "lee2019_ssvep": "openbmi",
    "hbn": "ds005505",
    "lifespan": "ds005385",
    "things_eeg": "ds003825",
    "nmt_scalp": "nmt",
    "ad_ftd": "ds004504",
    "mpi_lemon": "lemon",
    "bcic_2a": "bnci2014_001",
    "bcic_2b": "bnci2014_004",
    "bcic2a": "bnci2014_001",
    "bcic2b": "bnci2014_004",
    "bci_iv_2a": "bnci2014_001",
    "bci_iv_2b": "bnci2014_004",
    "physionetmi": "eegmmidb",
    "sleep_edfx": "sleep_edf",
    "sleepedf": "sleep_edf",
    "chbmit": "chb_mit",
    "siena_scalp": "siena",
    "isruc": "isruc_sleep",
}

_LEFT_PREFIX_EXCLUDES = ("z",)


def overlap_status_for_dataset(
    dataset_name: str,
    audit_path: Optional[Union[str, Path]] = None,
) -> str:
    """Tag a dataset against the 116 gen-2499 pretraining corpora.

    Returns ``"ID-Pretrain"`` for exact or alias matches with pretraining,
    or ``"Clean-Heldout-Candidate (unresolved_signal_dedup)"`` otherwise.
    Signal-level deduplication is unclosed, so ``"OOD-Unseen"`` is never returned.
    """
    key = str(dataset_name).strip().lower().split("/")[0]
    canonical = _DATASET_ALIASES.get(key, key)
    pretrain = GEN2499_PRETRAIN_DATASETS
    if audit_path is not None:
        p = Path(audit_path)
        if p.is_file():
            payload = json.loads(p.read_text(encoding="utf-8"))
            pretrain = frozenset(str(d).lower() for d in payload.get("pretrain_datasets", []))
    else:
        default_audit = (
            Path(__file__).resolve().parents[2]
            / "evaluation"
            / "ablation_5m_v1"
            / "source_overlap_audit.json"
        )
        if default_audit.is_file():
            payload = json.loads(default_audit.read_text(encoding="utf-8"))
            pretrain = frozenset(str(d).lower() for d in payload.get("pretrain_datasets", []))
    if key in pretrain or canonical in pretrain:
        return "ID-Pretrain"
    return "Clean-Heldout-Candidate (unresolved_signal_dedup)"


def _strip_trunk_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("trunk.") for k in state):
        return {k[len("trunk.") :]: v for k, v in state.items() if k.startswith("trunk.")}
    if any(k.startswith("module.") for k in state):
        return {k[len("module.") :]: v for k, v in state.items() if k.startswith("module.")}
    return state


def load_l1_trunk(
    bundle_dir: Union[str, Path],
    *,
    component: str = "student",
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[nn.Module, EEGModelConfig, Dict[str, Any]]:
    """Load an immutable L1 bundle's trunk strictly (no random fill-in)."""
    from safetensors.torch import load_file

    bundle = Path(bundle_dir)
    cfg_path = bundle / "model_config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing model_config.yaml in {bundle}")
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg = dict(raw_cfg)
    model_type = str(raw_cfg.get("model_type", "neobert")).lower()
    if model_type == "neobert_scout":
        from .scout_model import build_scout_trunk

        model = build_scout_trunk(raw_cfg)
        model_cfg = model.config
    elif model_type == "neobert_pilot":
        from .pilot_model import build_pilot_trunk

        model, model_cfg = build_pilot_trunk(raw_cfg)
    else:
        raw_cfg.pop("model_type", None)
        if "layer_types" in raw_cfg and raw_cfg["layer_types"] is not None:
            raw_cfg["layer_types"] = tuple(raw_cfg["layer_types"])
        if "stem_conv_kernels" in raw_cfg and raw_cfg["stem_conv_kernels"] is not None:
            raw_cfg["stem_conv_kernels"] = tuple(raw_cfg["stem_conv_kernels"])
        if "temporal_dilations" in raw_cfg and raw_cfg["temporal_dilations"] is not None:
            raw_cfg["temporal_dilations"] = tuple(raw_cfg["temporal_dilations"])
        if "temporal_shifts" in raw_cfg and raw_cfg["temporal_shifts"] is not None:
            raw_cfg["temporal_shifts"] = tuple(raw_cfg["temporal_shifts"])
        if "coord_scale" in raw_cfg and raw_cfg["coord_scale"] is not None:
            raw_cfg["coord_scale"] = tuple(raw_cfg["coord_scale"])
        # Ignore any keys not in EEGModelConfig fields only if explicitly unknown metadata.
        valid_fields = set(EEGModelConfig.__dataclass_fields__.keys())
        unknown = set(raw_cfg.keys()) - valid_fields
        if unknown:
            raise ValueError(f"unknown EEGModelConfig field(s) in {cfg_path}: {sorted(unknown)}")
        model_cfg = EEGModelConfig(**raw_cfg)
        model = None

    weight_name = {
        "student": "student.safetensors",
        "student_bf16": "student_native_bf16.safetensors",
        "teacher_ema": "teacher_ema.safetensors",
        "ema": "teacher_ema.safetensors",
    }.get(component)
    if weight_name is None:
        raise ValueError(f"unsupported component {component!r}")
    weight_path = bundle / weight_name
    if not weight_path.is_file():
        raise FileNotFoundError(f"missing {weight_name} in {bundle}")

    if model is None:
        if model_type in ("luna", "lunaegneobert", "luna_neobert"):
            model = LUNAEGNeoBERT(model_cfg)
        else:
            model = EEGNeoBERT(model_cfg)

    state = _strip_trunk_prefix(load_file(str(weight_path)))
    model.load_state_dict(state, strict=True)
    if device is not None:
        model = model.to(torch.device(device))
    model.eval()
    metrics_path = bundle / "metrics.json"
    meta = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    return model, model_cfg, meta


def _resolve_tap_indices(
    num_layers: int,
    layers: Sequence[Union[str, int]],
) -> List[int]:
    """Map symbolic tap names (``mid``, ``last``, ``last_pre``, ``stem``) to state indices.

    Note: ``EEGNeoBERT.forward`` returns ``num_layers + 1`` states: indices
    ``0..num_layers-1`` are post-block pre-final-norm states (depth ``1..L``) and
    index ``num_layers`` is the final-normalized state (depth ``L``, final_norm).
    """
    indices: List[int] = []
    mid_idx = max(0, (num_layers // 2) - 1)
    for item in layers:
        if isinstance(item, str):
            low = item.strip().lower()
            if low == "mid":
                indices.append(mid_idx)
            elif low in ("last", "final"):
                indices.append(num_layers)
            elif low in ("last_pre", "l_pre"):
                indices.append(num_layers - 1)
            else:
                raise ValueError(f"unknown tap alias {item!r}")
        else:
            idx = int(item)
            if idx < 0:
                idx = (num_layers + 1) + idx
            if not (0 <= idx <= num_layers):
                raise ValueError(f"tap index {item} out of bounds for {num_layers} layers")
            indices.append(idx)
    return indices


def _hemisphere_indices(ch_names: Sequence[str]) -> Tuple[List[int], List[int], List[int]]:
    """Classify 10-20/10-10/10-05 electrode names into left / right / midline."""
    import re

    left, right, mid = [], [], []
    for i, raw in enumerate(ch_names):
        name = str(raw).strip().upper()
        for prefix in ("EEG ", "EEG-"):
            if name.startswith(prefix):
                name = name[len(prefix) :].strip()
                break
        base = name.split("-")[0].rstrip(".")
        if base.endswith("Z"):
            mid.append(i)
            continue
        m = re.search(r"(\d+)", base)
        if m:
            num = int(m.group(1))
            if num % 2 == 1:
                left.append(i)
            else:
                right.append(i)
        else:
            mid.append(i)
    return left, right, mid


def _pool_state(
    state: torch.Tensor,
    valid: torch.Tensor,
    times: int,
    channels: int,
    pooling: str,
    ch_names: Optional[Sequence[str]] = None,
) -> torch.Tensor:
    """Pool ``(B, T*C, H)`` into ``(B, D_pool)`` respecting ``valid``."""
    batch, _, hidden = state.shape
    v = valid.reshape(batch, times * channels).to(state.dtype)
    denom = v.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_v = (state * v.unsqueeze(-1)).sum(dim=1) / denom
    if pooling == "valid_mean":
        return mean_v
    if pooling == "valid_mean_std":
        diff2 = ((state - mean_v.unsqueeze(1)) ** 2) * v.unsqueeze(-1)
        std_v = torch.sqrt(diff2.sum(dim=1) / denom + 1e-8)
        return torch.cat([mean_v, std_v], dim=-1)
    if pooling == "lateralized":
        grid_s = state.reshape(batch, times, channels, hidden)
        grid_v = valid.reshape(batch, times, channels).to(state.dtype)
        if ch_names is None:
            raise ValueError("lateralized pooling requires ch_names")
        left, right, mid = _hemisphere_indices(ch_names)

        def _grp_mean(idxs: List[int]) -> torch.Tensor:
            if not idxs:
                return state.new_zeros((batch, hidden))
            idx_t = torch.as_tensor(idxs, dtype=torch.long, device=state.device)
            gs = grid_s.index_select(2, idx_t)
            gv = grid_v.index_select(2, idx_t).unsqueeze(-1)
            return (gs * gv).sum(dim=(1, 2)) / gv.sum(dim=(1, 2)).clamp_min(1.0)

        l_m = _grp_mean(left)
        r_m = _grp_mean(right)
        m_m = _grp_mean(mid)
        return torch.cat([l_m, r_m, l_m - r_m, m_m], dim=-1)
    raise ValueError(f"unknown pooling {pooling!r}")


@dataclass
class _DefaultSpec:
    identifier: str = "neobrainbert-29m-v0.1"
    model_family: str = "neobrainbert"
    embedding_key: str = "neobrainbert_29m"
    embedding_dim: int = 448


class NeoBrainBERTNeuroAtlasBackbone:
    """``BenchmarkBackbone``-compatible adapter for ``EEGNeoBERT`` / ``LUNAEGNeoBERT``.

    Can be constructed either from an immutable L1 bundle directory
    (``from_l1_bundle``) or around an in-memory ``nn.Module`` trunk.
    """

    def __init__(
        self,
        trunk: nn.Module,
        *,
        spec: Optional[Any] = None,
        device: Optional[Union[str, torch.device]] = None,
        layers: Sequence[Union[str, int]] = ("last",),
        pooling: str = "valid_mean",
        reference_type: str = "auto",
        target_sfreq: float = 256.0,
        bandpass: Optional[Tuple[float, float]] = (0.5, 45.0),
        notch_freqs: Tuple[float, ...] = (50.0, 60.0),
        clamp: float = 10.0,
        confound_filter: str = "none",
        window_mode: str = "native",
        append_log_rms: bool = False,
        allow_sparse: bool = True,
        unit_scale: float = 1.0,
        batch_size: int = 16,
    ) -> None:
        self.trunk = trunk
        self.config: EEGModelConfig = trunk.config
        self.device = torch.device(device) if device is not None else next(trunk.parameters()).device
        self.trunk.to(self.device)
        self.layers = tuple(layers)
        self.tap_indices = _resolve_tap_indices(self.config.num_hidden_layers, self.layers)
        self.pooling = str(pooling)
        self.reference_type = str(reference_type)
        self.target_sfreq = float(target_sfreq)
        self.bandpass = bandpass
        self.notch_freqs = tuple(float(f) for f in notch_freqs)
        self.clamp = float(clamp)
        self.confound_filter = str(confound_filter)
        if window_mode not in ("native", "chunk_15s"):
            raise ValueError(f"window_mode must be 'native' or 'chunk_15s', got {window_mode!r}")
        self.window_mode = str(window_mode)
        self.append_log_rms = bool(append_log_rms)
        self.allow_sparse = bool(allow_sparse)
        self.unit_scale = float(unit_scale)
        self.batch_size = max(1, int(batch_size))

        pool_mult = {"valid_mean": 1, "valid_mean_std": 2, "lateralized": 4}.get(self.pooling)
        if pool_mult is None:
            raise ValueError(f"unsupported pooling {self.pooling!r}")
        dim = self.config.hidden_size * len(self.tap_indices) * pool_mult
        if self.append_log_rms:
            dim += 2  # mean & std of per-channel log_rms
        self.embedding_dim = int(dim)
        self.spec = spec if spec is not None else _DefaultSpec(embedding_dim=self.embedding_dim)
        self.budget = count_parameter_budget(self.trunk)

    @classmethod
    def from_l1_bundle(
        cls,
        bundle_dir: Union[str, Path],
        *,
        component: str = "student",
        device: Optional[Union[str, torch.device]] = None,
        identifier: Optional[str] = None,
        **kwargs,
    ) -> "NeoBrainBERTNeuroAtlasBackbone":
        trunk, _, meta = load_l1_trunk(bundle_dir, component=component, device=device)
        spec = _DefaultSpec(
            identifier=identifier or f"{Path(bundle_dir).name}:{component}",
            model_family="neobrainbert",
            embedding_key=f"neobrainbert_{component}",
        )
        obj = cls(trunk, spec=spec, device=device, **kwargs)
        obj.spec.embedding_dim = obj.embedding_dim
        obj.bundle_metrics = meta
        return obj

    def validate_batch(self, batch: Dict[str, Any]) -> None:
        if "signals" not in batch:
            raise KeyError("Batch missing 'signals' key")
        if "label" not in batch:
            raise KeyError("Batch missing 'label' key")
        if "meta" not in batch or not isinstance(batch["meta"], list):
            raise KeyError("Batch missing 'meta' key (must be a list)")

    def require_signal(self, batch: Dict[str, Any], *signal_keys: str) -> Any:
        signals = batch.get("signals", {})
        if isinstance(signals, (np.ndarray, torch.Tensor)):
            return signals
        for key in signal_keys:
            if key in signals:
                return signals[key]
        raise KeyError(
            f"None of {signal_keys!r} found in batch signals "
            f"(available: {list(signals.keys())})"
        )

    def _resolve_reference(self, ch_names: Sequence[str], override: Optional[str] = None) -> str:
        ref = override or self.reference_type
        if ref == "auto":
            return "bipolar" if is_bipolar_montage(ch_names) else "average"
        return ref

    def _prepare_precomputed_v2_1(
        self,
        normed_256: np.ndarray,
        ch_valid: np.ndarray,
        rms_feat: np.ndarray,
        ch_names: Sequence[str],
        *,
        coords_xyz: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        """Patch an already recording-level preprocessed (C, T_256) epoch."""
        normed = np.asarray(normed_256, dtype=np.float32)
        if normed.ndim != 2 or normed.shape[0] != len(ch_names):
            raise ValueError(
                f"expected normed_256 shape ({len(ch_names)}, T), got {normed.shape}"
            )
        patch_len = int(self.config.patch_len)
        n_patches = normed.shape[-1] // patch_len
        if n_patches < 1:
            pad_len = patch_len - normed.shape[-1]
            normed = np.pad(normed, ((0, 0), (0, pad_len)), mode="constant")
            n_patches = 1
        trimmed = normed[:, : n_patches * patch_len]
        patches = torch.from_numpy(
            trimmed.reshape(len(ch_names), n_patches, patch_len).transpose(1, 0, 2).copy()
        )
        if coords_xyz is not None:
            c4 = torch.zeros(len(ch_names), 4, dtype=torch.float32)
            c4[:, :3] = torch.as_tensor(coords_xyz, dtype=torch.float32)
        else:
            c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)

        step_s = float(patch_len) / self.target_sfreq
        centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * step_s
        centres = centres - centres.mean()
        coords = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
        coords[..., 3] = centres[:, None]

        cv = np.asarray(ch_valid, dtype=bool).reshape(-1)
        if cv.shape != (len(ch_names),):
            raise ValueError(f"expected ch_valid shape ({len(ch_names)},), got {cv.shape}")
        if not cv.any():
            cv = np.isfinite(trimmed).all(axis=-1)
            if not cv.any():
                cv = np.ones(len(ch_names), dtype=bool)
        valid = torch.from_numpy(cv)[None, :].expand(n_patches, len(ch_names)).clone()
        rms_arr = np.asarray(rms_feat, dtype=np.float32).reshape(2)
        return patches, coords, valid, rms_arr

    def _prepare_single(
        self,
        signal: np.ndarray,
        ch_names: Sequence[str],
        sfreq: float,
        *,
        reference_type: Optional[str] = None,
        coords_xyz: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        sig = np.asarray(signal, dtype=np.float32) * self.unit_scale
        if sig.ndim != 2 or sig.shape[0] != len(ch_names):
            raise ValueError(
                f"expected signal shape ({len(ch_names)}, T), got {sig.shape}"
            )
        ref_mode = self._resolve_reference(ch_names, reference_type)
        if self.confound_filter == "bakas2025":
            bp: Optional[Tuple[float, float]] = (4.0, 40.0)
            notches: Tuple[float, ...] = ()
            drop_sec = 1.0
        elif self.confound_filter == "none":
            bp = self.bandpass
            notches = self.notch_freqs
            drop_sec = 0.0
        else:
            raise ValueError(f"unknown confound_filter {self.confound_filter!r}")

        rec_p = preprocess_continuous_recording(
            sig,
            sfreq=sfreq,
            reference_type=ref_mode,
            target_sfreq=self.target_sfreq,
            bandpass=bp,
            notch_freqs=notches,
            max_abs_uv=500.0,
            min_std_uv=0.1,
            unit_scale=1.0,
        )
        normed, ch_valid, rms_feat = slice_continuous_epoch(
            rec_p,
            sig,
            start_native=0,
            len_native=sig.shape[-1],
            drop_initial_sec=drop_sec,
            clamp=self.clamp,
            max_abs_uv=500.0,
            min_std_uv=0.1,
            flatline_run_sec=0.5,
        )
        return self._prepare_precomputed_v2_1(
            normed, ch_valid, rms_feat, ch_names, coords_xyz=coords_xyz
        )

    def _run_trunk_on_window(
        self,
        patches: torch.Tensor,
        coords: torch.Tensor,
        valid: torch.Tensor,
        ch_names: Sequence[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run trunk on ``(B, T, C, P)`` and return pooled emb, tokens, and token valid."""
        batch, times, channels, patch_len = patches.shape
        if self.window_mode == "chunk_15s" and times > 30:
            chunk_t = 30
            pooled_chunks, token_chunks, valid_chunks = [], [], []
            for start in range(0, times, chunk_t):
                end = min(times, start + chunk_t)
                if end - start < 1:
                    continue
                p_c = patches[:, start:end].to(self.device)
                c_c = coords[:, start:end].clone().to(self.device)
                # Re-center time coordinates per 15 s chunk to match pretraining RoPE span.
                t_axis = c_c[..., 3]
                c_c[..., 3] = t_axis - t_axis.mean(dim=1, keepdim=True)
                v_c = valid[:, start:end].to(self.device)
                states = self.trunk(
                    p_c.reshape(batch, (end - start) * channels, patch_len),
                    coords=c_c.reshape(batch, (end - start) * channels, 4),
                    mask=None,
                    valid=v_c.reshape(batch, (end - start) * channels),
                    grid=(end - start, channels),
                )
                sel = [states[i] for i in self.tap_indices]
                chunk_pooled = torch.cat(
                    [
                        _pool_state(s, v_c, end - start, channels, self.pooling, ch_names)
                        for s in sel
                    ],
                    dim=-1,
                )
                pooled_chunks.append(chunk_pooled)
                token_chunks.append(torch.cat(sel, dim=-1))
                valid_chunks.append(v_c.reshape(batch, (end - start) * channels))
            pooled = torch.stack(pooled_chunks, dim=0).mean(dim=0)
            tokens = torch.cat(token_chunks, dim=1)
            tok_valid = torch.cat(valid_chunks, dim=1)
            return pooled, tokens, tok_valid

        p_d = patches.to(self.device)
        c_d = coords.to(self.device)
        v_d = valid.to(self.device)
        states = self.trunk(
            p_d.reshape(batch, times * channels, patch_len),
            coords=c_d.reshape(batch, times * channels, 4),
            mask=None,
            valid=v_d.reshape(batch, times * channels),
            grid=(times, channels),
        )
        sel = [states[i] for i in self.tap_indices]
        pooled = torch.cat(
            [_pool_state(s, v_d, times, channels, self.pooling, ch_names) for s in sel],
            dim=-1,
        )
        tokens = torch.cat(sel, dim=-1)
        return pooled, tokens, v_d.reshape(batch, times * channels)

    def _unpack_batch(
        self, batch: Dict[str, Any]
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        self.validate_batch(batch)
        sig = self.require_signal(batch, "eeg", "EEG", "signal", "raw")
        if isinstance(sig, torch.Tensor):
            sig_np = sig.detach().cpu().numpy()
        else:
            sig_np = np.asarray(sig)
        if sig_np.ndim == 2:
            sig_np = sig_np[None, ...]
        meta = batch["meta"]
        if len(meta) != sig_np.shape[0]:
            raise ValueError("meta length must match batch size")
        return sig_np, meta

    def forward_features(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Grad-enabled ``(B, embedding_dim)`` tensor matching NeuroAtlas API."""
        sig_np, meta = self._unpack_batch(batch)
        embs = []
        for i in range(sig_np.shape[0]):
            m = meta[i]
            ch_names = m.get("ch_names") or m.get("channels")
            if ch_names is None:
                raise KeyError("each meta dict must include 'ch_names'")
            sfreq = float(m.get("sfreq") or m.get("fs") or self.target_sfreq)
            ref = m.get("reference_type")
            coords_xyz = m.get("coords_xyz")
            p, c, v, rms = self._prepare_single(
                sig_np[i], ch_names, sfreq, reference_type=ref, coords_xyz=coords_xyz
            )
            pooled, _, _ = self._run_trunk_on_window(
                p.unsqueeze(0), c.unsqueeze(0), v.unsqueeze(0), ch_names
            )
            if self.append_log_rms:
                rms_t = torch.from_numpy(rms).to(device=pooled.device, dtype=pooled.dtype).unsqueeze(0)
                pooled = torch.cat([pooled, rms_t], dim=-1)
            embs.append(pooled)
        return torch.cat(embs, dim=0)

    def extract_embeddings(self, batch: Dict[str, Any]) -> np.ndarray:
        """Frozen pooled embeddings as float32 numpy array ``(B, embedding_dim)``."""
        self.trunk.eval()
        with torch.inference_mode():
            return self.forward_features(batch).float().cpu().numpy()

    def extract_embeddings_perpatch(self, batch: Dict[str, Any]) -> np.ndarray:
        """Frozen pre-pooling token embeddings ``(B, n_tokens, token_dim)``."""
        self.trunk.eval()
        sig_np, meta = self._unpack_batch(batch)
        chunks = []
        with torch.inference_mode():
            for i in range(sig_np.shape[0]):
                m = meta[i]
                ch_names = m.get("ch_names") or m.get("channels")
                if ch_names is None:
                    raise KeyError("each meta dict must include 'ch_names'")
                sfreq = float(m.get("sfreq") or m.get("fs") or self.target_sfreq)
                p, c, v, _ = self._prepare_single(
                    sig_np[i],
                    ch_names,
                    sfreq,
                    reference_type=m.get("reference_type"),
                    coords_xyz=m.get("coords_xyz"),
                )
                _, tokens, _ = self._run_trunk_on_window(
                    p.unsqueeze(0), c.unsqueeze(0), v.unsqueeze(0), ch_names
                )
                chunks.append(tokens.float().cpu().numpy())
        max_n = max(x.shape[1] for x in chunks)
        dim = chunks[0].shape[-1]
        out = np.zeros((len(chunks), max_n, dim), dtype=np.float32)
        for i, arr in enumerate(chunks):
            out[i, : arr.shape[1]] = arr[0]
        return out

    def extract_dataset_features(
        self,
        signals_uv: Sequence[np.ndarray],
        channel_names: Sequence[str],
        sfreq: float,
        *,
        reference_type: Optional[str] = None,
        coords_xyz: Optional[np.ndarray] = None,
        return_tokens: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Fast batched extraction for homogeneous-montage ``EvalEpochDataset`` arrays."""
        self.trunk.eval()
        n = len(signals_uv)
        if n == 0:
            raise ValueError("signals_uv must be non-empty")
        patches_list, coords_list, valid_list, rms_list = [], [], [], []
        for i in range(n):
            p, c, v, rms = self._prepare_single(
                signals_uv[i],
                channel_names,
                sfreq,
                reference_type=reference_type,
                coords_xyz=coords_xyz,
            )
            patches_list.append(p)
            coords_list.append(c)
            valid_list.append(v)
            rms_list.append(rms)

        pooled_out: List[np.ndarray] = []
        tokens_out: List[np.ndarray] = []
        valid_out: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, n, self.batch_size):
                end = min(n, start + self.batch_size)
                bp = torch.stack(patches_list[start:end], dim=0)
                bc = torch.stack(coords_list[start:end], dim=0)
                bv = torch.stack(valid_list[start:end], dim=0)
                pooled, tokens, tok_valid = self._run_trunk_on_window(
                    bp, bc, bv, channel_names
                )
                if self.append_log_rms:
                    rms_t = torch.from_numpy(np.stack(rms_list[start:end], axis=0)).to(
                        device=pooled.device, dtype=pooled.dtype
                    )
                    pooled = torch.cat([pooled, rms_t], dim=-1)
                pooled_out.append(pooled.float().cpu().numpy())
                if return_tokens:
                    tokens_out.append(tokens.float().cpu().numpy())
                    valid_out.append(tok_valid.cpu().numpy())

        pooled_arr = np.concatenate(pooled_out, axis=0)
        if not return_tokens:
            return pooled_arr
        return (
            pooled_arr,
            np.concatenate(tokens_out, axis=0),
            np.concatenate(valid_out, axis=0),
        )

    def metadata(self) -> Dict[str, object]:
        return {
            "checkpoint_id": getattr(self.spec, "identifier", "neobrainbert"),
            "model_family": getattr(self.spec, "model_family", "neobrainbert"),
            "embedding_key": getattr(self.spec, "embedding_key", "neobrainbert"),
            "embedding_dim": self.embedding_dim,
            "encoder_params": self.budget["encoder_params"],
            "input_proj_params": self.budget["input_proj_params"],
            "total_params": self.budget["total_params"],
            "layers": list(self.layers),
            "tap_indices": list(self.tap_indices),
            "pooling": self.pooling,
            "reference_type": self.reference_type,
            "target_sfreq": self.target_sfreq,
            "bandpass": list(self.bandpass) if self.bandpass is not None else None,
            "confound_filter": self.confound_filter,
            "window_mode": self.window_mode,
            "append_log_rms": self.append_log_rms,
        }
