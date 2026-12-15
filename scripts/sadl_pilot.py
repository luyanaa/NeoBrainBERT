"""Matched S0/S2/S3 SADL pilot on an existing training shard corpus.

Runs the locked A7 Tiny recipe (hybrid stem, hard full-channel temporal
masking, official F0 layout, TC-SIGReg + JEPA) for ``--steps`` optimizer
steps per arm on a pre-built *training* corpus.  No downloads, no corpus
building, and no probe data are touched.

Arms (same seed, data order, schedule and masks):
  S0  baseline: JEPA + TC-SIGReg, no SADL term.
  S2  fixed excitation control: mode ``fixed_excitation``, loss ``1 - k``
      where ``k = F_exc(source)``, at weight 0.01 unless overridden.
  S3  adaptive one-sided SADL-E: mode ``excitation_only``, demand ``q`` read
      from the detached endpoint, at each requested weight.

SADL is configured explicitly as ``source_depth=2, endpoint_depth=6`` on the
Tiny objective taps ``[2, 4, 6]`` (zero-based state indices), with
``space="global"``.  The pilot additionally measures, without changing the
training trajectory:

* actual ``q``/``k`` and SADL loss per optimizer step (from the objective),
* activation fraction (fraction of optimizer steps with ``sadl_loss > 0``),
* weighted SADL vs weighted JEPA gradient-norm ratio on the online source-tap
  parameters (stem, mask token, encoder layers 0..2), computed with
  ``torch.autograd.grad`` on the retained graph and never accumulated,
* source excitation ``k`` change, JEPA and TC-SIGReg convergence,
* wall time with instrumentation time measured separately and subtracted.

``--calibrate`` fixes λ=.003 and runs S0 → d75/d80 → matched TR →
the highest-scoring candidate delayed to step 200. S0 supplies the two
counterfactual distributions and the common frozen EMA reference.

Example:
    .venv/bin/python scripts/sadl_pilot.py \
        --corpus-dir /path/to/training_corpus --steps 500 --seed 42
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neobert.eeg.capacity import (
    capacity_rows,
    excitation_capacity,
    sample_indices,
)
from neobert.eeg.pipeline import EEGDataConfig, build_pretrain_dataloaders
from neobert.eeg.trainer import build_trainer
from scripts.run_eegmmidb_ablation import ABLATION_ARMS, layer_pattern
from scripts.sadl_calibration import (
    TeacherReference, calibration_report, counterfactual, micro_summary,
    probe_capacity, screen,
)
from scripts.sadl_gradients import gradient_groups, summarize_groups

DEFAULT_WEIGHTS = (0.003, 0.01, 0.03)
DEFAULT_ARMS = ("S0", "S2", "S3")
ARM_MODES = {"S2": "fixed_excitation", "S3": "excitation_only"}
SOURCE_DEPTH = 2
ENDPOINT_DEPTH = 6
OBJECTIVE_DEPTHS = [2, 4, 6]
DEFAULT_SPACE = "global"
SADL_SEED = 42
MAX_STAT_SAMPLES = 1024

A7_ARM = "A7_tc_sigreg_hybrid_hard_mask"
SOURCE_PARAM_SCOPE = (
    "online trunk parameters feeding the source tap state[2]: "
    "trunk.stem.*, trunk.mask_token, trunk.register_tokens (if any), "
    "trunk.encoder.layers.0.*, trunk.encoder.layers.1.*, "
    "trunk.encoder.layers.2.*; excludes trunk.norm, encoder.layers.3-5, "
    "predictors, and the EMA target"
)
GRADIENT_RATIO_DEFINITION = (
    "First microbatch before trainer backward on probe optimizer steps: "
    "||d(w_sadl * sadl_loss)/d(theta)||_2 / "
    "||d(w_jepa * jepa_loss)/d(theta)||_2 on the online source-tap parameters "
    f"({SOURCE_PARAM_SCOPE}), using the objective's effective step weights. "
    "Component gradients are obtained with torch.autograd.grad(retain_graph=True) "
    "and are never written to .grad; the CPU RNG state is checked unchanged. "
    "The TC-SIGReg term is excluded from the ratio."
)
TIMING_DEFINITION = (
    "wall_seconds is the full trainer.fit duration; measurement_seconds is the "
    "time spent on probe blocks and S0 counterfactuals (bracketed by device "
    "sync); clean_seconds = max(wall - measurement, 0) "
    "and clean_seconds_per_step = clean_seconds / completed optimizer steps. "
    "objective_forward_seconds is host dispatch time, not GPU kernel time. "
    "Additional capacity diagnostics are disabled in timed training."
)


def _official_f0_layer_types(num_layers: int) -> Tuple[str, ...]:
    return layer_pattern("f0", num_layers)


@dataclass(frozen=True)
class ArmSpec:
    name: str
    family: str
    weight: float
    mode: Optional[str]
    discount: float = 1.0
    start_step: int = 0
    space: Optional[str] = None


def _clean_weights(values: Sequence[float], label: str) -> List[float]:
    clean = sorted({float(weight) for weight in values})
    if not clean:
        raise ValueError(f"{label} must not be empty")
    for weight in clean:
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"{label} must be finite and > 0, got {weight}")
    return clean


def arm_specs(
    families: Sequence[str] = DEFAULT_ARMS,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    *,
    s2_weights: Optional[Sequence[float]] = None,
    s3_weights: Optional[Sequence[float]] = None,
) -> List[ArmSpec]:
    """Expand arm families and SADL weights into concrete run specs."""
    selected = []
    for family in families:
        key = str(family).upper()
        if key not in ("S0", "S2", "S3"):
            raise ValueError(f"unknown arm family {family!r}; use S0, S2 or S3")
        if key not in selected:
            selected.append(key)
    base_weights = _clean_weights(weights, "weights")
    family_weights = {
        "S2": _clean_weights(s2_weights if s2_weights is not None else (0.01,), "s2_weights"),
        "S3": _clean_weights(s3_weights, "s3_weights")
        if s3_weights is not None
        else base_weights,
    }
    specs: List[ArmSpec] = []
    if "S0" in selected:
        specs.append(ArmSpec("S0", "S0", 0.0, None))
    for family in ("S2", "S3"):
        if family not in selected:
            continue
        for weight in family_weights[family]:
            specs.append(
                ArmSpec(
                    name=f"{family}_{weight:g}",
                    family=family,
                    weight=weight,
                    mode=ARM_MODES[family],
                )
            )
    if not specs:
        raise ValueError("no arms selected")
    return specs


def _close(a: Any, b: Any, tol: float = 1e-12) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def _check_recipe(
    cfg: Dict[str, Any], arm: ArmSpec, *, space: str = DEFAULT_SPACE
) -> None:
    """Check the pilot's fixed comparison, not core's SADL validation.

    The core owns SADL key/mode/order validation; this only asserts that the
    runner assembled the protocol it claims: A7 Tiny + official F0, the
    [2, 4, 6] tap interface, and the S0/S2/S3 mode and tap contract.
    """
    model = cfg.get("model") or {}
    objective = cfg.get("objective") or {}
    masking = cfg.get("masking") or {}
    if str(model.get("stem_type", "")) != "hybrid":
        raise ValueError("A7 Tiny pilot requires model.stem_type='hybrid'")
    num_layers = int(model.get("num_hidden_layers", 0))
    if num_layers != 6:
        raise ValueError(
            f"A7 Tiny F0 recipe requires num_hidden_layers=6, got {num_layers}"
        )
    layer_types = tuple(str(kind) for kind in (model.get("layer_types") or ()))
    expected_layers = _official_f0_layer_types(num_layers)
    if layer_types != expected_layers:
        raise ValueError(
            f"layer_types={list(layer_types)} is not the official F0 layout "
            f"{list(expected_layers)} (no full cross-axis attention)"
        )
    depths = [int(d) for d in (objective.get("depths") or ())]
    if depths != OBJECTIVE_DEPTHS:
        raise ValueError(f"objective.depths must be {OBJECTIVE_DEPTHS}, got {depths}")
    if [int(v) for v in (masking.get("span_choices") or ())] != [3, 4, 5]:
        raise ValueError("A7 hard mask must use span_choices=[3, 4, 5]")
    if not _close(masking.get("span_prob"), 1.0) or not all(
        _close(masking.get(key), 0.0)
        for key in ("channel_prob", "bilateral_prob", "spatial_prob")
    ):
        raise ValueError("A7 hard mask must be all-channel temporal spans only")
    if masking.get("channel_consistent") is not True:
        raise ValueError("A7 hard mask requires channel_consistent=True")
    if int(masking.get("context_channels", 0) or 0) != 0:
        raise ValueError("A7 hard mask requires context_channels=0")
    if not _close(masking.get("ratio_jitter", 0.0), 0.0):
        raise ValueError("A7 hard mask requires ratio_jitter=0")
    if int(model.get("num_register_tokens", 0) or 0) != 0:
        raise ValueError("A7 Tiny pilot requires num_register_tokens=0")
    for key, expected in (
        ("jepa_weight", 1.0),
        ("vicreg_weight", 0.0),
        ("sigreg_weight", 0.05),
        ("online_noise_sd", 0.0),
        ("online_offset_sd", 0.0),
    ):
        if not _close(objective.get(key), expected):
            raise ValueError(f"A7 TC recipe requires objective.{key}={expected}")
    if objective.get("sigreg_temporally_centered") is not True:
        raise ValueError("A7 TC recipe requires sigreg_temporally_centered=True")
    if str(objective.get("jepa_loss_type", "")) != "smooth_l1":
        raise ValueError("A7 recipe requires jepa_loss_type='smooth_l1'")
    if int((cfg.get("data") or {}).get("patch_samples", 0)) != int(
        model.get("patch_len", 0)
    ):
        raise ValueError("data.patch_samples must match model.patch_len")

    sadl = objective.get("sadl")
    if arm.family == "S0":
        if sadl is not None:
            raise ValueError("S0 baseline must not configure objective.sadl")
        return
    if not isinstance(sadl, dict):
        raise ValueError(f"{arm.name} requires an explicit objective.sadl mapping")
    for key, expected in (
        ("enabled", True),
        ("mode", arm.mode),
        ("space", space),
        ("source_depth", SOURCE_DEPTH),
        ("endpoint_depth", ENDPOINT_DEPTH),
        ("seed", SADL_SEED),
        ("max_stat_samples", MAX_STAT_SAMPLES),
    ):
        if sadl.get(key) != expected:
            raise ValueError(f"{arm.name} objective.sadl.{key} must be {expected!r}")
    if not _close(sadl.get("weight"), arm.weight):
        raise ValueError(
            f"{arm.name} weight mismatch: {sadl.get('weight')} != {arm.weight}"
        )


def build_arm_config(
    base_cfg: Dict[str, Any],
    arm: ArmSpec,
    *,
    steps: int,
    seed: int,
    corpus_dir: Path,
    output_dir: Path,
    space: str = DEFAULT_SPACE,
    num_workers: int = 0,
    diagnostics: bool = False,
) -> Dict[str, Any]:
    """Resolve the locked A7+F0 recipe and the arm's SADL configuration."""
    if int(steps) < 1:
        raise ValueError("steps must be >= 1")
    if space not in ("global", "temporal", "temporal_relative"):
        raise ValueError(f"unknown SADL space {space!r}")
    cfg = copy.deepcopy(base_cfg)
    a7 = ABLATION_ARMS[A7_ARM]
    cfg.setdefault("model", {}).update(a7.get("model", {}))
    cfg.setdefault("masking", {}).update(a7.get("masking", {}))
    cfg.setdefault("objective", {}).update(a7.get("objective", {}))
    num_layers = int(cfg["model"]["num_hidden_layers"])
    cfg["model"]["layer_types"] = list(_official_f0_layer_types(num_layers))

    trainer_cfg = cfg.setdefault("trainer", {})
    trainer_cfg["max_steps"] = int(steps)
    trainer_cfg["seed"] = int(seed)
    trainer_cfg["output_dir"] = str(output_dir)
    trainer_cfg["eval_interval"] = 0
    trainer_cfg["save_steps"] = 0
    trainer_cfg["verbose"] = False
    base_log = int(trainer_cfg.get("log_interval", 10) or 10)
    trainer_cfg["log_interval"] = min(base_log, max(1, int(steps) // 5))

    scheduler_cfg = cfg.setdefault("scheduler", {})
    decay_steps = max(1, int(steps))
    scheduler_cfg["decay_steps"] = decay_steps
    base_warmup = int(scheduler_cfg.get("warmup_steps", 0) or 0)
    scheduler_cfg["warmup_steps"] = (
        min(base_warmup, decay_steps - 1, max(1, int(steps) // 10))
        if base_warmup > 0
        else 0
    )

    data_cfg = cfg.setdefault("data", {})
    data_cfg["corpus_dir"] = str(corpus_dir)
    data_cfg["num_workers"] = int(num_workers)
    data_cfg["augment_seed"] = int(seed)

    objective = cfg["objective"]
    if arm.family == "S0":
        # Baseline unchanged: no SADL block, no SADL loss, no SADL diagnostics.
        objective.pop("sadl", None)
    else:
        objective["sadl"] = {
            "diagnostics": bool(diagnostics),
            "enabled": True,
            "weight": float(arm.weight),
            "mode": str(arm.mode),
            "space": str(space),
            "source_depth": SOURCE_DEPTH,
            "endpoint_depth": ENDPOINT_DEPTH,
            "demand_alpha": 0.5,
            "demand_discount": arm.discount,
            "start_step": arm.start_step,
            "gamma": 1.0,
            "rho": 1.0e-3,
            "seed": SADL_SEED,
            "max_stat_samples": MAX_STAT_SAMPLES,
        }
    _check_recipe(cfg, arm, space=space)
    return cfg


def _is_source_path_param(name: str) -> bool:
    if name in ("trunk.mask_token", "trunk.register_tokens"):
        return True
    if name.startswith("trunk.stem."):
        return True
    for layer in range(SOURCE_DEPTH + 1):
        if name.startswith(f"trunk.encoder.layers.{layer}."):
            return True
    return False


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _hash_tensor(tensor: torch.Tensor) -> str:
    tensor = tensor.detach()
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(str(tuple(tensor.shape)).encode("utf-8"))
    if tensor.is_floating_point():
        array = tensor.to(device="cpu", dtype=torch.float32).contiguous().numpy()
    else:
        array = tensor.to(device="cpu").contiguous().numpy()
    digest.update(array.tobytes())
    return digest.hexdigest()


def _fingerprint_batch(batch: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in ("mask", "valid", "coords", "patches"):
        value = getattr(batch, name, None)
        if value is not None and torch.is_tensor(value):
            out[name] = _hash_tensor(value)
    return out


def _scalar_or_nan(output: Dict[str, Any], key: str, device: torch.device) -> torch.Tensor:
    value = output.get(key)
    if value is None:
        return torch.tensor(float("nan"), dtype=torch.float32, device=device)
    if torch.is_tensor(value):
        return value.detach().float()
    return torch.tensor(float(value), dtype=torch.float32, device=device)


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if torch.is_tensor(value):
        value = float(value.detach().float().cpu().item())
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@dataclass
class PilotInstrumentation:
    """Read-only training instrumentation installed as forward hooks."""

    measure_every: int
    sadl_enabled: bool
    space: str = DEFAULT_SPACE
    reference: Optional[TeacherReference] = None
    probes: list = field(default_factory=list)
    trainer: Any = None
    objective: Any = None
    params: List[Tuple[str, torch.nn.Parameter]] = field(default_factory=list)
    records: List[Dict[str, Any]] = field(default_factory=list)
    measurements: List[Dict[str, Any]] = field(default_factory=list)
    capacity: List[Dict[str, Any]] = field(default_factory=list)
    fingerprints: List[Dict[str, Any]] = field(default_factory=list)
    measurement_seconds: float = 0.0
    pending: Dict[str, Any] = field(default_factory=dict)
    online: dict = field(default_factory=dict)
    _handles: List[Any] = field(default_factory=list)

    def attach(self, trainer: Any) -> None:
        self.trainer = trainer
        objective = trainer.accelerator.unwrap_model(trainer.objective)
        self.objective = objective
        self.params = [
            (name, parameter)
            for name, parameter in objective.named_parameters()
            if parameter.requires_grad and _is_source_path_param(name)
        ]
        if not self.params:
            raise RuntimeError(
                "pilot could not find online source-tap parameters; check "
                "the trunk parameter names against SOURCE_PARAM_SCOPE"
            )
        self._handles.append(
            objective.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        )
        self._handles.append(objective.register_forward_hook(self._post_hook))
        if self.reference is not None or not self.sadl_enabled:
            self._handles.append(objective.trunk.register_forward_hook(self._capture))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _capture(self, module, args, output):
        if self.pending["probe"] or (self.reference is not None and not self.sadl_enabled):
            self.online = {d: output[d].detach() for d in self.objective.depths}

    def _pre_hook(self, module, args, kwargs):
        batch = args[0] if args else kwargs.get("batch")
        micro_step = int(self.trainer.micro_step)
        accum = int(
            getattr(self.trainer.accelerator, "gradient_accumulation_steps", 1) or 1
        )
        opt_index = int(self.trainer.global_step)
        probe = bool(
            self.measure_every > 0
            and (micro_step % accum) == 0
            and (opt_index % self.measure_every == 0)
        )
        self.pending = {
            "start": time.perf_counter(),
            "batch": batch,
            "diag": bool(kwargs.get("compute_diagnostics", False)),
            "global_step": int(self.trainer.global_step),
            "micro_step": micro_step,
            "opt_index": opt_index,
            "probe": probe,
        }

    def _post_hook(self, module, args, output):
        pending = self.pending
        self.pending = {}
        start = pending.get("start", time.perf_counter())
        forward_seconds = time.perf_counter() - start
        device = self.trainer.accelerator.device
        global_step = int(pending.get("global_step", self.trainer.global_step))
        micro_step = int(pending.get("micro_step", self.trainer.micro_step))
        opt_index = int(pending.get("opt_index", micro_step))
        probe = bool(pending.get("probe", False))
        batch = pending.get("batch")
        source_k = (
            _scalar_or_nan(output, "sadl_supply", device)
            if self.sadl_enabled and probe
            else torch.tensor(float("nan"), dtype=torch.float32, device=device)
        )
        record: Dict[str, Any] = {
            "global_step": global_step,
            "micro_step": micro_step,
            "opt_index": opt_index,
            "loss": _scalar_or_nan(output, "loss", device),
            "jepa_loss": _scalar_or_nan(output, "jepa_loss", device),
            "tc_loss": _scalar_or_nan(output, "sigreg_loss", device),
            "sadl_loss": _scalar_or_nan(output, "sadl_loss", device),
            "q": _scalar_or_nan(output, "sadl_demand", device),
            "raw_q": _scalar_or_nan(output, "sadl_raw_demand", device),
            "weight": float(output["weights"]["sadl"]),
            "k": _scalar_or_nan(output, "sadl_supply", device),
            "source_k": source_k,
            "weights": {
                str(key): float(value)
                for key, value in (output.get("weights") or {}).items()
            },
            "forward_seconds": float(forward_seconds),
            "diag_requested": bool(pending.get("diag", False)),
            "probe": probe,
        }
        mask = getattr(batch, "mask", None) if batch is not None else None
        valid = getattr(batch, "valid", None) if batch is not None else None
        if torch.is_tensor(mask):
            if torch.is_tensor(valid):
                denom = valid.sum().clamp_min(1)
                masked = (mask.to(device=device) & valid.to(device=device)).sum()
                record["mask_fraction"] = (
                    masked.float() / denom.to(device=device).float()
                )
            else:
                record["mask_fraction"] = mask.float().mean().to(device=device)
        else:
            record["mask_fraction"] = torch.tensor(
                float("nan"), dtype=torch.float32, device=device
            )

        if record["diag_requested"]:
            cap: Dict[str, Any] = {
                "global_step": global_step,
                "micro_step": micro_step,
                "opt_index": opt_index,
            }
            for key in ("repr_std_mean", "repr_std_min", "repr_eff_rank", "online_target_cos"):
                if key in output:
                    cap[key] = output[key].detach().float()
            self.capacity.append(cap)

        calibrate_baseline = self.reference is not None and not self.sadl_enabled
        if probe or calibrate_baseline:
            # Flush prior async work before timing the probe itself.
            _sync_device(device)
            probe_start = time.perf_counter()
            if self.online:
                valid3 = output["valid"].reshape(batch.patches.shape[:3])
                h, z = (self.online[d].reshape(*valid3.shape, -1)
                        for d in (SOURCE_DEPTH, ENDPOINT_DEPTH))
                if calibrate_baseline:
                    record["spaces"] = counterfactual(
                        h, z, valid3, record["tc_loss"], self.objective._sadl_zero(),
                        MAX_STAT_SAMPLES, SADL_SEED,
                    )
                    record["q"], record["k"] = record["spaces"]["global"]
                    record["raw_q"] = record["q"]
                    if probe:
                        record["source_k"] = record["k"]
                elif not self.sadl_enabled:
                    indices = sample_indices(valid3, MAX_STAT_SAMPLES, SADL_SEED)
                    rows, raw = capacity_rows(h, valid3, indices, self.space)
                    record["source_k"] = excitation_capacity(rows, energy_reference=raw)
                if probe and self.reference is not None:
                    stats = probe_capacity(h, z, valid3, MAX_STAT_SAMPLES, SADL_SEED)
                    stats.update(self.reference.evaluate(
                        self.objective, batch, output, self.online, opt_index, not self.sadl_enabled,
                    ))
                    self.probes.append({"step": opt_index, **stats})
                self.online.clear()
        if probe:
            fingerprint = _fingerprint_batch(batch)
            self.fingerprints.append({"step": opt_index, **fingerprint})
            if self.sadl_enabled:
                self.measurements.append(
                    self._measure_gradients(output, opt_index, micro_step)
                )
        if probe or calibrate_baseline:
            _sync_device(device)
            self.measurement_seconds += time.perf_counter() - probe_start
        self.records.append(record)

    def _measure_gradients(
        self, output: Dict[str, Any], opt_index: int, micro_step: int
    ) -> Dict[str, Any]:
        device = self.trainer.accelerator.device
        weights = output.get("weights") or {}
        w_jepa = float(weights.get("jepa", 0.0))
        w_sadl = float(weights.get("sadl", 0.0))
        rng_before = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        result: Dict[str, Any] = {
            "step": opt_index,
            "micro_step": micro_step,
            "jepa_weight": w_jepa,
            "sadl_weight": w_sadl,
            "q": _scalar_or_nan(output, "sadl_demand", device),
            "k": _scalar_or_nan(output, "sadl_supply", device),
            "jepa_loss": _scalar_or_nan(output, "jepa_loss", device),
            "sadl_loss": _scalar_or_nan(output, "sadl_loss", device),
            "jepa_grad_norm": None,
            "sadl_grad_norm": None,
            "ratio": None,
            "error": None,
            "rng_unchanged": True,
            "rng_restored": False,
        }
        groups = gradient_groups(
            output["jepa_loss"], output["sadl_loss"], w_jepa, w_sadl, self.params
        )
        result.update(groups["shared"])
        result["groups"] = groups
        if not torch.equal(rng_before, torch.get_rng_state()) or (
            cuda_rng is not None and not torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
        ):
            raise RuntimeError("gradient diagnostics changed training RNG")
        return result

    def finalize(self) -> Dict[str, Any]:
        records = self.records
        keys = ("loss", "jepa_loss", "tc_loss", "sadl_loss", "q", "raw_q", "k", "mask_fraction")
        stacked_keys = keys + ("source_k",)
        if records:
            stacked = {
                key: torch.stack([record[key] for record in records])
                .detach()
                .float()
                .cpu()
                .tolist()
                for key in stacked_keys
            }
        else:
            stacked = {key: [] for key in stacked_keys}

        micros = []
        if self.reference is not None:
            for i, rec in enumerate(records):
                weight = rec["weight"]
                micros.append({
                    "step": rec["opt_index"], "micro_step": rec["micro_step"],
                    "weight": weight, "sadl_raw_demand": stacked["raw_q"][i],
                    "sadl_calibrated_demand": stacked["q"][i],
                    "sadl_supply": stacked["k"][i],
                    "active": weight > 0 and stacked["sadl_loss"][i] > 0,
                })
            if not self.sadl_enabled:
                for space in records[0]["spaces"]:
                    values = torch.stack([torch.stack(r["spaces"][space]) for r in records]).cpu().tolist()
                    for micro, pair in zip(micros, values, strict=True):
                        micro[space] = pair  # [raw q, k]
        groups: List[Tuple[int, List[int]]] = []
        index_by_step: Dict[int, int] = {}
        for index, record in enumerate(records):
            step = int(record["opt_index"])
            if step not in index_by_step:
                index_by_step[step] = len(groups)
                groups.append((step, []))
            groups[index_by_step[step]][1].append(index)

        rows: List[Dict[str, Any]] = []
        micro_active = 0
        micro_total = 0
        for step, indices in groups:
            row: Dict[str, Any] = {
                "step": int(step),
                "global_step": int(records[indices[0]]["global_step"]),
                "micro_batches": len(indices),
            }
            finite_values = True
            for key in keys:
                values = [stacked[key][i] for i in indices]
                finite = [value for value in values if math.isfinite(value)]
                row[key] = (
                    sum(finite) / len(finite) if finite else float("nan")
                )
                if len(finite) != len(values):
                    finite_values = False
            source_values = [
                stacked["source_k"][i]
                for i in indices
                if math.isfinite(stacked["source_k"][i])
            ]
            row["source_k_measured"] = bool(source_values)
            row["source_k"] = (
                sum(source_values) / len(source_values) if source_values else None
            )
            row["active"] = bool(
                records[indices[0]]["weight"] > 0
                and math.isfinite(row["sadl_loss"]) and row["sadl_loss"] > 0.0
            )
            row["binding"] = bool(
                math.isfinite(row["q"])
                and math.isfinite(row["k"])
                and row["q"] > row["k"]
            )
            row["finite"] = bool(
                finite_values
                and all(
                    math.isfinite(row[key])
                    for key in ("loss", "jepa_loss", "tc_loss", "sadl_loss", "q", "k")
                )
            )
            rows.append(row)
            for index in indices:
                value = stacked["sadl_loss"][index]
                micro_total += 1
                if records[index]["weight"] > 0 and math.isfinite(value) and value > 0.0:
                    micro_active += 1

        measurements: List[Dict[str, Any]] = []
        for raw in self.measurements:
            item = {
                "step": int(raw["step"]),
                "micro_step": int(raw["micro_step"]),
                "jepa_weight": float(raw["jepa_weight"]),
                "sadl_weight": float(raw["sadl_weight"]),
                "q": _to_float(raw.get("q")),
                "k": _to_float(raw.get("k")),
                "jepa_loss": _to_float(raw.get("jepa_loss")),
                "sadl_loss": _to_float(raw.get("sadl_loss")),
                "jepa_grad_norm": _to_float(raw.get("jepa_grad_norm")),
                "sadl_grad_norm": _to_float(raw.get("sadl_grad_norm")),
                "ratio": _to_float(raw.get("ratio")),
                "cosine": raw["cosine"],
                "groups": raw["groups"],
                "rng_unchanged": bool(raw.get("rng_unchanged", False)),
                "rng_restored": bool(raw.get("rng_restored", False)),
                "error": raw.get("error"),
            }
            item["finite"] = bool(
                item["error"] is None
                and all(
                    value is not None
                    for value in (
                        item["jepa_grad_norm"],
                        item["sadl_grad_norm"],
                        item["jepa_loss"],
                        item["sadl_loss"],
                    )
                )
            )
            measurements.append(item)

        capacity_records: List[Dict[str, Any]] = []
        for raw in self.capacity:
            item = {
                "step": int(raw["opt_index"]),
                "global_step": int(raw["global_step"]),
            }
            for key, value in raw.items():
                if key in ("opt_index", "global_step", "micro_step"):
                    continue
                item[key] = _to_float(value)
            capacity_records.append(item)
        capacity_summary = _summarize_capacity(capacity_records)

        forward_times = [
            float(record["forward_seconds"]) for record in records
        ]
        forward_times = [value for value in forward_times if value > 0.0]
        forward_mean = float(np.mean(forward_times)) if forward_times else None
        forward_median = float(np.median(forward_times)) if forward_times else None

        return {
            "microbatches": micros,
            "probes": _json_safe(self.probes),
            "rows": rows,
            "measurements": measurements,
            "capacity": capacity_records,
            "capacity_summary": capacity_summary,
            "fingerprints": list(self.fingerprints),
            "source_param_names": [name for name, _ in self.params],
            "source_param_count": len(self.params),
            "micro_activation_fraction": (
                float(micro_active) / float(micro_total) if micro_total else None
            ),
            "forward_seconds_mean": forward_mean,
            "forward_seconds_median": forward_median,
            "forward_sample_count": len(forward_times),
            "measurement_seconds": float(self.measurement_seconds),
        }


def _summarize_capacity(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {}
    keys = sorted(
        {
            key
            for record in records
            for key in record
            if key not in ("step", "global_step")
            and record.get(key) is not None
        }
    )
    count = len(records)
    window = max(1, min(50, count // 10 if count >= 10 else 1))
    out: Dict[str, Any] = {}
    for key in keys:
        values = [record.get(key) for record in records]
        early = _mean(values[:window])
        late = _mean(values[-window:])
        out[key] = {
            "first": values[0],
            "last": values[-1],
            "early_mean": early,
            "late_mean": late,
            "change": (
                late - early if early is not None and late is not None else None
            ),
        }
    return out


def _mean(values: Sequence[Any]) -> Optional[float]:
    clean = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _summary_window(n: int) -> int:
    if n <= 0:
        return 0
    if n >= 10:
        return max(1, min(50, n // 10))
    return 1


def _convergence(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    finite_rows = [
        row
        for row in rows
        if row.get("finite") and _to_float(row.get(key)) is not None
    ]
    window = _summary_window(len(finite_rows))
    if not finite_rows or window == 0:
        return {"early": None, "late": None, "delta": None, "relative_change": None}
    early = _mean([row[key] for row in finite_rows[:window]])
    late = _mean([row[key] for row in finite_rows[-window:]])
    delta = late - early if early is not None and late is not None else None
    relative = (
        delta / abs(early)
        if delta is not None and early not in (None, 0.0)
        else None
    )
    return {
        "early": early,
        "late": late,
        "delta": delta,
        "relative_change": relative,
        "early_window": window,
        "late_window": window,
    }


def _ratio_stats(measurements: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ratios = [
        measurement["ratio"]
        for measurement in measurements
        if measurement.get("ratio") is not None
        and math.isfinite(float(measurement["ratio"]))
    ]
    jepa_norms = [
        measurement["jepa_grad_norm"]
        for measurement in measurements
        if measurement.get("jepa_grad_norm") is not None
    ]
    sadl_norms = [
        measurement["sadl_grad_norm"]
        for measurement in measurements
        if measurement.get("sadl_grad_norm") is not None
    ]
    return {
        "count": len(measurements),
        "valid_ratio_count": len(ratios),
        "median": float(np.median(ratios)) if ratios else None,
        "p95": float(np.percentile(ratios, 95)) if ratios else None,
        "mean": float(np.mean(ratios)) if ratios else None,
        "min": float(min(ratios)) if ratios else None,
        "max": float(max(ratios)) if ratios else None,
        "first": ratios[0] if ratios else None,
        "last": ratios[-1] if ratios else None,
        "jepa_grad_norm_median": (
            float(np.median(jepa_norms)) if jepa_norms else None
        ),
        "sadl_grad_norm_median": (
            float(np.median(sadl_norms)) if sadl_norms else None
        ),
        "rng_unchanged_all": (
            all(m.get("rng_unchanged") for m in measurements)
            if measurements
            else None
        ),
        "errors": sum(1 for m in measurements if m.get("error")),
    }


def summarize_arm(
    arm: ArmSpec,
    trace: Dict[str, Any],
    *,
    wall_seconds: float,
    completed_steps: int,
) -> Dict[str, Any]:
    """Aggregate the per-step trace and gradient measurements for one arm."""
    rows = trace.get("rows") or []
    measurements = trace.get("measurements") or []
    finite_rows = [row for row in rows if row.get("finite")]
    n_attempted = len(rows)
    finite_fraction = (
        float(len(finite_rows)) / float(n_attempted) if n_attempted else None
    )
    sadl_applicable = arm.family != "S0"

    if sadl_applicable:
        activation = _mean([1.0 if row.get("active") else 0.0 for row in finite_rows])
        binding = _mean([1.0 if row.get("binding") else 0.0 for row in finite_rows])
        sadl_summary = _convergence(rows, "sadl_loss")
        q_values = [
            float(row["q"]) for row in finite_rows if math.isfinite(float(row["q"]))
        ]
        q_convergence = _convergence(rows, "q")
        demand = {
            "mean": _mean(q_values),
            "early": q_convergence["early"],
            "late": q_convergence["late"],
            "min": min(q_values) if q_values else None,
            "max": max(q_values) if q_values else None,
        }
    else:
        activation = None
        binding = None
        sadl_summary = None
        demand = None

    # Compare only aligned first microbatches, even when every k is available.
    k_convergence = _convergence(rows, "source_k")
    k_values = [
        float(value)
        for value in (_to_float(row.get("source_k")) for row in rows)
        if value is not None
    ]
    if k_values:
        source_k = {
            "start": k_values[0],
            "end": k_values[-1],
            "mean": _mean(k_values),
            "min": min(k_values),
            "max": max(k_values),
            "sample_count": len(k_values),
            "early": k_convergence["early"],
            "late": k_convergence["late"],
            "change": k_convergence["delta"],
            "relative_change": k_convergence["relative_change"],
        }
        source_excitation_change = k_convergence["delta"]
    else:
        source_k = None
        source_excitation_change = None

    grads = _ratio_stats(measurements)
    measurement_seconds = float(trace.get("measurement_seconds", 0.0))
    clean_seconds = max(0.0, float(wall_seconds) - measurement_seconds)
    clean_per_step = (
        clean_seconds / float(completed_steps) if completed_steps > 0 else None
    )
    measurement_per_step = (
        measurement_seconds / float(completed_steps)
        if completed_steps > 0
        else None
    )
    return {
        "steps_completed": int(completed_steps),
        "steps_attempted": int(n_attempted),
        "finite_fraction": finite_fraction,
        "sadl_applicable": bool(sadl_applicable),
        "activation_fraction": activation,
        "micro_activation_fraction": (
            trace.get("micro_activation_fraction") if sadl_applicable else None
        ),
        "binding_fraction": binding,
        "jepa_convergence": _convergence(rows, "jepa_loss"),
        "tc_convergence": _convergence(rows, "tc_loss"),
        "loss_convergence": _convergence(rows, "loss"),
        "sadl_loss": sadl_summary,
        "demand_q": demand,
        "source_excitation_k": source_k,
        "source_excitation_change": source_excitation_change,
        "gradient_ratio": grads,
        "gradient_groups": summarize_groups([m for m in measurements if "groups" in m]),
        **micro_summary(trace.get("microbatches", [])),
        "timing": {
            "wall_seconds": float(wall_seconds),
            "measurement_seconds": measurement_seconds,
            "clean_seconds": clean_seconds,
            "clean_seconds_per_step": clean_per_step,
            "measurement_seconds_per_step": measurement_per_step,
            "objective_forward_seconds_mean": trace.get("forward_seconds_mean"),
            "objective_forward_seconds_median": trace.get("forward_seconds_median"),
            "objective_forward_samples": trace.get("forward_sample_count"),
        },
        "capacity": trace.get("capacity_summary") or {},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if torch.is_tensor(value):
        return _json_safe(value.detach().float().cpu().item())
    if isinstance(value, Path):
        return str(value)
    return value


def _make_accelerator(cfg: Dict[str, Any], output_dir: Path, device: str) -> Accelerator:
    trainer_cfg = cfg.get("trainer") or {}
    mixed_precision = str(trainer_cfg.get("mixed_precision", "no"))
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps requested but MPS is unavailable")
    project_config = ProjectConfiguration(
        str(output_dir),
        automatic_checkpoint_naming=True,
        total_limit=int(trainer_cfg.get("max_checkpoints", 1) or 1),
    )
    kwargs = dict(
        gradient_accumulation_steps=int(
            trainer_cfg.get("gradient_accumulation_steps", 1)
        ),
        mixed_precision=mixed_precision,
        log_with=trainer_cfg.get("log_with"),
        step_scheduler_with_optimizer=False,
        project_config=project_config,
    )
    if device == "cpu":
        accelerator = Accelerator(cpu=True, **kwargs)
    else:
        accelerator = Accelerator(**kwargs)
    if device != "auto" and accelerator.device.type != device:
        raise SystemExit(
            f"--device {device} requested but Accelerator selected "
            f"{accelerator.device.type}"
        )
    if accelerator.num_processes != 1:
        raise SystemExit(
            "scripts/sadl_pilot.py is single-process; set WORLD_SIZE=1 / no "
            "distributed launch"
        )
    return accelerator


def _prepare_arm(cfg, seed, device, *, load_train=True):
    output_dir = Path(cfg["trainer"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = _make_accelerator(cfg, output_dir, device)
    train_loader = None
    if load_train:
        data_cfg = EEGDataConfig.from_mapping(cfg["data"])
        train_loader, _ = build_pretrain_dataloaders(
            data_cfg, world_size=1, rank=0, seed=int(seed)
        )

    # Seed immediately before model construction so every arm starts from the
    # identical initial parameters and global RNG state.
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    trainer = build_trainer(cfg, accelerator=accelerator)
    return trainer, train_loader


def _run_arm(
    arm: ArmSpec,
    cfg: Dict[str, Any],
    *,
    seed: int,
    measure_every: int,
    device: str,
    space: str,
    reference: Optional[TeacherReference] = None,
) -> Dict[str, Any]:
    trainer, train_loader = _prepare_arm(cfg, seed, device)
    accelerator = trainer.accelerator

    instrumentation = PilotInstrumentation(
        measure_every=int(measure_every),
        sadl_enabled=(arm.family != "S0"),
        space=space,
        reference=reference,
    )
    instrumentation.attach(trainer)

    _sync_device(accelerator.device)
    start = time.perf_counter()
    try:
        completed = trainer.fit(train_loader)
        _sync_device(accelerator.device)
    finally:
        instrumentation.detach()
    wall_seconds = time.perf_counter() - start
    trace = instrumentation.finalize()
    summary = summarize_arm(
        arm,
        trace,
        wall_seconds=wall_seconds,
        completed_steps=int(completed),
    )
    return {
        "arm": arm.name,
        "family": arm.family,
        "mode": arm.mode,
        "weight": float(arm.weight),
        "device": str(accelerator.device),
        "completed_steps": int(completed),
        "config": cfg,
        "summary": summary,
        "steps": trace["rows"],
        "measurements": trace["measurements"],
        "microbatches": trace["microbatches"],
        "probes": trace["probes"],
        "capacity_diagnostics": trace["capacity"],
        "fingerprints": trace["fingerprints"],
        "source_param_count": trace["source_param_count"],
        "source_param_names": trace["source_param_names"],
    }


def _check_fingerprints(
    reference: Tuple[str, Sequence[Dict[str, Any]]],
    arm_name: str,
    fingerprints: Sequence[Dict[str, Any]],
) -> None:
    ref_arm, ref_fps = reference
    if list(ref_fps) == list(fingerprints):
        return
    if len(ref_fps) != len(fingerprints):
        raise RuntimeError(
            f"[sadl-pilot] {arm_name} produced {len(fingerprints)} probe "
            f"fingerprints, {ref_arm} produced {len(ref_fps)}"
        )
    for index, (left, right) in enumerate(zip(ref_fps, fingerprints)):
        if left != right:
            keys = sorted(
                key
                for key in set(left) | set(right)
                if left.get(key) != right.get(key)
            )
            raise RuntimeError(
                f"[sadl-pilot] {arm_name} data/mask order differs from {ref_arm} "
                f"at probe {index} (step {left.get('step')}): keys={keys}"
            )


def _print_summary(payload: Dict[str, Any]) -> None:
    meta = payload["meta"]
    print(
        f"\n[sadl-pilot] matched data/masks/fingerprints={meta['matched']['ok']} "
        f"steps={meta['steps']} seed={meta['seed']} corpus={meta['corpus_dir']}",
        flush=True,
    )
    header = (
        f"{'arm':>10s} {'mode':>18s} {'w':>7s} {'done':>5s} "
        f"{'JEPA e->l':>17s} {'TC e->l':>17s} {'q/k late':>15s} "
        f"{'act':>6s} {'g_ratio':>9s} {'s/step':>8s} {'over%':>8s}"
    )
    print(header)
    for name, result in payload["arms"].items():
        summary = result["summary"]
        jepa = summary["jepa_convergence"]
        tc = summary["tc_convergence"]
        jepa_txt = (
            f"{jepa['early']:.4f}->{jepa['late']:.4f}"
            if jepa["early"] is not None and jepa["late"] is not None
            else "n/a"
        )
        tc_txt = (
            f"{tc['early']:.4f}->{tc['late']:.4f}"
            if tc["early"] is not None and tc["late"] is not None
            else "n/a"
        )
        demand = summary.get("demand_q") or {}
        source_k = summary.get("source_excitation_k") or {}
        if demand.get("late") is not None and source_k.get("late") is not None:
            qk_txt = f"{demand['late']:.3f}/{source_k['late']:.3f}"
        else:
            qk_txt = "n/a"
        act = summary.get("activation_fraction")
        act_txt = f"{act:.3f}" if act is not None else "n/a"
        grads = summary["gradient_ratio"]
        ratio = grads.get("median")
        ratio_txt = f"{ratio:.3f}" if ratio is not None else "n/a"
        timing = summary["timing"]
        clean = timing.get("clean_seconds_per_step")
        clean_txt = f"{clean:.4f}" if clean is not None else "n/a"
        overhead = timing.get("overhead_vs_s0_percent")
        overhead_txt = f"{overhead:+.1f}" if overhead is not None else "n/a"
        print(
            f"{name:>10s} {str(result['mode'] or '-'):>18s} {result['weight']:>7g} "
            f"{result['completed_steps']:>5d} {jepa_txt:>17s} {tc_txt:>17s} "
            f"{qk_txt:>15s} {act_txt:>6s} {ratio_txt:>9s} {clean_txt:>8s} "
            f"{overhead_txt:>8s}",
            flush=True,
        )


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=ROOT / "data" / "eegmmidb_15s_corpus",
        help="existing training shard corpus (build_meta.json + shards/); never downloads",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "conf" / "eeg_tiny_ablation.yaml",
        help="base Tiny config; A7 + official F0 recipe is applied on top",
    )
    parser.add_argument("--steps", type=int, default=500, help="optimizer steps per arm")
    parser.add_argument("--seed", type=int, default=42, help="shared training seed")
    parser.add_argument("--calibrate", action="store_true", help="run the matched second pilot")
    parser.add_argument("--delay-step", type=int, default=200,
                        help="S0 snapshot and delayed SADL start (zero-based)")
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=list(DEFAULT_WEIGHTS),
        help="S3 weights unless overridden",
    )
    parser.add_argument(
        "--s2-weights",
        type=float,
        nargs="+",
        default=None,
        help="fixed S2 weights (default: 0.01)",
    )
    parser.add_argument(
        "--s3-weights",
        type=float,
        nargs="+",
        default=None,
        help="override --weights for S3 only",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=list(DEFAULT_ARMS),
        choices=["S0", "S2", "S3"],
        help="arm families to run",
    )
    parser.add_argument(
        "--space",
        default=DEFAULT_SPACE,
        choices=["global", "temporal", "temporal_relative"],
        help="objective.sadl.space (default: global)",
    )
    parser.add_argument(
        "--measure-every",
        type=int,
        default=25,
        help="measure gradient ratio + data/mask fingerprint every N optimizer steps",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "logs" / "eeg" / "sadl_pilot.json",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "logs" / "eeg" / "sadl_pilot_runs",
    )
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if args.measure_every < 1:
        parser.error("--measure-every must be >= 1")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    if not args.weights:
        parser.error("--weights must not be empty")
    if args.calibrate:
        if args.steps < 3 or not 0 < args.delay_step < args.steps or args.delay_step % args.measure_every:
            parser.error("calibration delay must be a probe step inside the training run")
        if args.space != "global" or args.s2_weights or args.s3_weights or args.arms != list(DEFAULT_ARMS) or args.weights != list(DEFAULT_WEIGHTS):
            parser.error("--calibrate fixes the arm matrix, spaces and weights")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    corpus_dir = args.corpus_dir.expanduser().resolve()
    meta_path = corpus_dir / "build_meta.json"
    if not corpus_dir.is_dir() or not meta_path.is_file():
        raise SystemExit(
            f"[sadl-pilot] --corpus-dir must be an existing shard training "
            f"corpus containing build_meta.json (looked in {corpus_dir}); "
            "this pilot never downloads, builds, or uses probe data"
        )
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise SystemExit(f"[sadl-pilot] missing config {config_path}")
    base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(base_cfg, dict):
        raise SystemExit(f"[sadl-pilot] config {config_path} is not a mapping")

    specs = arm_specs(
        args.arms,
        args.weights,
        s2_weights=args.s2_weights,
        s3_weights=args.s3_weights,
    )
    reference = None
    calibration = {}
    if args.calibrate:
        reference = TeacherReference(args.delay_step)
        specs = [
            ArmSpec("S0", "S0", 0, None),
            ArmSpec("S3-d75", "S3", 0.003, "excitation_only", 0.75),
            ArmSpec("S3-d80", "S3", 0.003, "excitation_only", 0.80),
        ]
    run_root = args.run_dir.expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    reference_fingerprints: Optional[Tuple[str, Sequence[Dict[str, Any]]]] = None
    gradient_param_names: Optional[List[str]] = None
    gradient_param_count: Optional[int] = None

    print(
        f"[sadl-pilot] corpus={corpus_dir} steps={args.steps} seed={args.seed} "
        f"arms={[spec.name for spec in specs]} space={args.space} "
        f"measure_every={args.measure_every}",
        flush=True,
    )
    # Calibration is sequential: TR needs S0, W needs all three immediate arms.
    pending = list(specs)
    while pending:
        arm = pending.pop(0)
        space = arm.space or args.space
        output_dir = run_root / f"{arm.name}_seed{args.seed}"
        cfg = build_arm_config(
            base_cfg,
            arm,
            steps=args.steps,
            seed=args.seed,
            corpus_dir=corpus_dir,
            output_dir=output_dir,
            space=space,
            num_workers=args.num_workers,
        )
        if not results:
            print(
                f"[sadl-pilot] recipe=A7+F0 stem={cfg['model']['stem_type']} "
                f"layers={list(cfg['model']['layer_types'])} "
                f"depths={list(cfg['objective']['depths'])} "
                f"source_depth={SOURCE_DEPTH} endpoint_depth={ENDPOINT_DEPTH} "
                f"space={args.space} seed={args.seed}",
                flush=True,
            )
        result = _run_arm(
            arm,
            cfg,
            seed=args.seed,
            measure_every=args.measure_every,
            device=args.device,
            space=space,
            reference=reference,
        )
        if reference_fingerprints is None:
            reference_fingerprints = (arm.name, result["fingerprints"])
        else:
            _check_fingerprints(
                reference_fingerprints, arm.name, result["fingerprints"]
            )
        if gradient_param_names is None:
            gradient_param_names = list(result["source_param_names"])
            gradient_param_count = int(result["source_param_count"])
        results[arm.name] = result
        summary = result["summary"]
        if args.calibrate:
            if result["completed_steps"] != args.steps or summary["finite_fraction"] != 1:
                raise RuntimeError(f"{arm.name}: incomplete or nonfinite trajectory")
            if arm.name == "S0":
                calibration = calibration_report(result["microbatches"], args.steps)
                pending.append(ArmSpec("S3-TR", "S3", 0.003, "excitation_only",
                                       calibration["tr"]["beta"], space="temporal_relative"))
                print("[calibration] S0:", json.dumps(calibration), flush=True)
            else:
                result["screen"] = screen(result, results["S0"])
            if arm.name == "S3-TR":
                scores = {k: v["screen"] for k, v in results.items() if k != "S0"}
                winner = min(scores, key=lambda k: (-scores[k]["passed"], scores[k]["relative_jepa"]))
                calibration["delay_parent"] = winner
                choice = results[winner]["config"]["objective"]["sadl"]
                pending.append(ArmSpec("S3-W", "S3", 0.003, "excitation_only",
                                       choice["demand_discount"], args.delay_step, choice["space"]))
        print(
            f"[sadl-pilot] {arm.name}: completed={result['completed_steps']} "
            f"finite={summary['finite_fraction']} "
            f"jepa={summary['jepa_convergence']['early']}->"
            f"{summary['jepa_convergence']['late']} "
            f"tc={summary['tc_convergence']['early']}->"
            f"{summary['tc_convergence']['late']} "
            f"clean_s/step={summary['timing']['clean_seconds_per_step']}",
            flush=True,
        )

    # Time/forward overhead relative to S0, with probe instrumentation
    # subtracted from both sides (clean_seconds_per_step).
    s0 = results.get("S0")
    if s0 is not None:
        base_clean = s0["summary"]["timing"]["clean_seconds_per_step"]
        base_forward = s0["summary"]["timing"][
            "objective_forward_seconds_mean"
        ]
        for result in results.values():
            timing = result["summary"]["timing"]
            clean = timing["clean_seconds_per_step"]
            if base_clean not in (None, 0.0) and clean is not None:
                timing["overhead_vs_s0_seconds_per_step"] = clean - base_clean
                timing["overhead_vs_s0_ratio"] = (clean - base_clean) / base_clean
                timing["overhead_vs_s0_percent"] = 100.0 * (
                    clean - base_clean
                ) / base_clean
            forward = timing["objective_forward_seconds_mean"]
            if base_forward not in (None, 0.0) and forward is not None:
                timing["objective_forward_overhead_vs_s0_ratio"] = (
                    forward - base_forward
                ) / base_forward

    first_arm = next(iter(results.values()))
    payload = {
        "calibration": calibration,
        "meta": {
            "script": "scripts/sadl_pilot.py",
            "corpus_dir": str(corpus_dir),
            "config": str(config_path),
            "steps": int(args.steps),
            "seed": int(args.seed),
            "weights": [0.003] if args.calibrate else [float(weight) for weight in args.weights],
            "family_weights": {
                "S2": sorted({spec.weight for spec in specs if spec.family == "S2"}),
                "S3": sorted({spec.weight for spec in specs if spec.family == "S3"}),
            },
            "arm_families": ["S0", "S3"] if args.calibrate else list(args.arms),
            "arms": list(results),
            "space": "per_arm" if args.calibrate else args.space,
            "teacher_snapshot_step": args.delay_step if args.calibrate else None,
            "measure_every": int(args.measure_every),
            "device": first_arm["device"],
            "recipe": {
                "name": "A7 Tiny hybrid hard mask + official F0",
                "model": {
                    "model_type": first_arm["config"]["model"].get("model_type"),
                    "stem_type": first_arm["config"]["model"].get("stem_type"),
                    "layer_types": list(
                        first_arm["config"]["model"].get("layer_types") or ()
                    ),
                    "num_hidden_layers": int(
                        first_arm["config"]["model"]["num_hidden_layers"]
                    ),
                    "hidden_size": int(
                        first_arm["config"]["model"]["hidden_size"]
                    ),
                    "patch_len": int(first_arm["config"]["model"]["patch_len"]),
                },
                "masking": dict(first_arm["config"]["masking"]),
                "objective": {
                    "depths": list(first_arm["config"]["objective"]["depths"]),
                    "jepa_weight": first_arm["config"]["objective"]["jepa_weight"],
                    "vicreg_weight": first_arm["config"]["objective"][
                        "vicreg_weight"
                    ],
                    "sigreg_weight": first_arm["config"]["objective"][
                        "sigreg_weight"
                    ],
                    "sigreg_temporally_centered": first_arm["config"][
                        "objective"
                    ].get("sigreg_temporally_centered"),
                    "jepa_loss_type": first_arm["config"]["objective"].get(
                        "jepa_loss_type"
                    ),
                },
                "sadl": {
                    "source_depth": SOURCE_DEPTH,
                    "endpoint_depth": ENDPOINT_DEPTH,
                    "source_state": f"states[{SOURCE_DEPTH}]",
                    "endpoint_state": f"states[{ENDPOINT_DEPTH}]",
                    "space": "per_arm" if args.calibrate else args.space,
                    "seed": SADL_SEED,
                    "modes": {"S2": ARM_MODES["S2"], "S3": ARM_MODES["S3"]},
                },
                "schedule": dict(first_arm["config"]["scheduler"]),
                "trainer": {
                    "gradient_accumulation_steps": int(
                        first_arm["config"]["trainer"].get(
                            "gradient_accumulation_steps", 1
                        )
                    ),
                    "grad_clip": first_arm["config"]["trainer"].get("grad_clip"),
                    "mixed_precision": first_arm["config"]["trainer"].get(
                        "mixed_precision"
                    ),
                },
            },
            "gradient_ratio_definition": GRADIENT_RATIO_DEFINITION,
            "gradient_source_param_scope": SOURCE_PARAM_SCOPE,
            "gradient_source_param_count": gradient_param_count,
            "gradient_source_param_names": gradient_param_names,
            "timing_definition": TIMING_DEFINITION,
            "notes": {
                "S0": ("no SADL term. In calibration mode, S0 microbatch pairs are "
                       "[raw demand, supply] from the same masked online states in both "
                       "spaces. q/k in steps represent the Global counterfactual. "
                       "Outside calibration q/k are structural zeros."),
                "source_excitation_tap": "online trunk encoder.layers[2] output "
                "(state[2]); first microbatch on probe steps for all arms; "
                "S2/S3 from sadl_supply, S0 from the isolated probe hook",
                "S2": "fixed_excitation loss = 1 - F_exc(source)",
                "S3": "excitation_only one-sided adaptive demand-supply loss",
                "matched_control": "same seed, data order, schedule and masks across "
                "arms; verified by probe-step fingerprint equality of mask, valid, "
                "coords and patches",
                "probe_data": "untouched; only the training split of --corpus-dir is read",
            },
            "matched": {
                "ok": True,
                "reference_arm": reference_fingerprints[0]
                if reference_fingerprints
                else None,
                "fingerprint_count": len(reference_fingerprints[1])
                if reference_fingerprints
                else 0,
                "fields": ["mask", "valid", "coords", "patches"],
                "data": True,
                "masks": True,
            },
        },
        "arms": results,
    }
    out_path = args.out.expanduser()
    _write_json(out_path, payload)
    _print_summary(payload)
    print(f"[sadl-pilot] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
