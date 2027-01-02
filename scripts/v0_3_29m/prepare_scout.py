"""Prepare v0.3 matched-random controls on CPU. No corpus access or training.

From the repository root: python -m scripts.v0_3_29m.prepare_scout
The output is create-only. A3_X and A3_C are optional offline candidates.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator
from safetensors.torch import load_file, save_file

from neobert.eeg.masking import EEGMasker
from neobert.eeg.milestones import _sha256_file, _write_sha256sums, verify_sha256sums
from neobert.eeg.neuroatlas_adapter import load_l1_trunk
from neobert.eeg.scout_context import boundary_norm_report, context_report
from neobert.eeg.scout_init import match_student, protocol_digest
from neobert.eeg.scout_model import build_scout_trunk
from neobert.eeg.trainer import build_trainer
from scripts.ablation_5m.eval_fixed_jepa import _build_components
from scripts.v0_2_29m.checkpoint_utils import read_l1_metrics

PLAN = Path("conf/v0_3_29m/architecture_scout.yaml")
SAFE = Path("checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000000M")
OUTPUT = Path("checkpoints/NeoBrainBERT-29M-v0.3")
GROUPS = {"encoder_decay": 1., "stem_linear_decay": .25, "stem_conv_decay": 1.,
          "stem_spectral_decay": .5, "head_decay": 1., "no_decay": 1.}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def make_recipe(base, plan, arm, bundle):
    cfg = copy.deepcopy(base)
    spec = plan["arms"][arm]
    layout = spec["layout"]
    if len(layout) != 12 or layout[1::2] != "ssssss" or set(layout[::2]) - set("cxt"):
        raise ValueError("only the six Safe temporal slots may change")
    cfg["model"].update(model_type="neobert_scout", layer_types=list(layout), conv_kernel=0,
                        temporal_conv_kernel=plan["temporal_conv_kernel"])
    for key in ("temporal_conv_width", "convnext_hidden_size"):
        if key in spec:
            cfg["model"][key] = spec[key]
    # Paths are repo-relative. The data mount must be an independent frozen
    # g2499 replica, not a live producer cache. Never inherit Safe output paths.
    data = Path(plan["training"]["private_frozen_root"])
    cfg["data"]["corpus_dir"] = str(data / "corpus")
    cfg["stream"].update(cache_dir=str(data / "cache"), staging_dir=str(data / "staging"))
    run = Path("logs/v0_3_29m") / arm / "run"
    trainer = cfg["trainer"]
    trainer.update(output_dir=str(run), stop_request_path=str(run / "stop_requested.json"),
                   scout_init_dir=str(bundle))
    trainer["milestones"].update(dir=str(bundle.parent / "l1"), prefix=f"T29V3_{arm}")
    cfg["governance"] = {"scout_arm": arm, "protocol_sha256": protocol_digest(cfg),
                         "source_generation": plan["pairing"]["generation"], "world_size": plan["pairing"]["world_size"],
                         "dataset_manifest_sha256": plan["reference"]["sha256"]["dataset_manifest.json"],
                         "plan_sha256": _sha256_file(PLAN)}
    return cfg


def audit_groups(trainer):
    names = {id(p): n for n, p in trainer.objective.named_parameters() if p.requires_grad}
    assigned = {}
    if list(trainer.group_names.values()) != list(GROUPS):
        raise ValueError("optimizer group order deviates from Safe")
    for i, group in enumerate(trainer.optimizer.param_groups):
        name = trainer.group_names[i]
        if trainer.group_lr_scales[i] != GROUPS[name] or group["weight_decay"] != (0 if name == "no_decay" else .05):
            raise ValueError(f"unexpected LR scale or weight decay: {name}")
        for p in group["params"]:
            key = names.pop(id(p))  # rejects duplicates as well as nontrainable parameters
            if key.startswith("trunk.encoder.") and p.ndim > 1 and name != "encoder_decay":
                raise ValueError(f"backbone tensor assigned to {name}: {key}")
            assigned[key] = name
    if names:
        raise ValueError("unassigned trainable parameters")
    return assigned


@torch.no_grad()
def audit_activations(model, restored=None):
    rng = torch.Generator().manual_seed(42)
    tokens = torch.randn(2, 12, 4, model.config.patch_len, generator=rng)
    coords = torch.randn(2, 12, 4, 4, generator=rng)
    coords[..., 3] = .5 * torch.arange(12)[:, None]
    valid = torch.ones(2, 12, 4, dtype=torch.bool)
    valid[1, 9:] = False
    valid[1, :, -1] = False
    mask = torch.zeros_like(valid)
    mask[:, 3:8] = valid[:, 3:8]
    states = model(tokens, coords, valid=valid)
    previous = model.stem(tokens.masked_fill(~valid.unsqueeze(-1), 0).flatten(1, 2))
    relative_update = []
    for state in states[:-1]:
        keep = valid.flatten(1)
        relative_update.append(float((state - previous)[keep].norm() / previous[keep].norm()))
        previous = state
    if restored is not None:
        student, teacher, predictors, objective = restored
        online = model(tokens, coords, mask=mask, valid=valid)
        for expected, actual in ((states, teacher(tokens, coords, valid=valid)),
                                 (online, student(tokens, coords, mask=mask, valid=valid))):
            for a, b in zip(expected, actual, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        for i, d in enumerate(objective.depths):
            inputs = online[d][mask.flatten(1)]
            torch.testing.assert_close(objective.predictors[i](inputs), predictors[i](inputs), rtol=0, atol=0)
    return {"boundary_norms": boundary_norm_report(states, valid), "relative_block_updates": relative_update}


def prepare_arm(arm, cfg, bundle, safe, source, plan):
    model = build_scout_trunk(cfg["model"])
    ledger = match_student(model, safe.state_dict(), cfg["trainer"]["seed"])
    count = sum(p.numel() for p in model.parameters())
    reference = sum(p.numel() for p in safe.parameters())
    delta = (count - reference) / reference
    if abs(delta) > plan["max_trunk_parameter_delta_fraction"]:
        raise ValueError(f"{arm} exceeds Safe budget: {delta:+.3%}")
    bundle.mkdir(parents=True, exist_ok=False)
    save_file(model.state_dict(), str(bundle / "student.safetensors"))
    del model
    shutil.copyfile(source / "predictor.safetensors", bundle / "predictor.safetensors")
    cfg["governance"]["matched_sha256"] = {
        name: _sha256_file(bundle / f"{name}.safetensors") for name in ("student", "predictor")
    }
    for name, content in (("model", cfg["model"]), ("training", cfg)):
        (bundle / f"{name}_config.yaml").write_text(yaml.safe_dump(content, sort_keys=False))
    # Test the real config deserialization, matching hook, EMA copy and AdamW grouping.
    recipe = yaml.safe_load((bundle / "training_config.yaml").read_text())
    trainer = build_trainer(recipe, accelerator=Accelerator(cpu=True))
    obj = trainer.objective.eval()
    ledger["optimizer_group"] = audit_groups(trainer)
    ledger["safe_source_sha256"] = plan["reference"]["sha256"]
    ledger["predictor"] = {k: {"shape": list(v.shape), "source": "safe"}
                           for k, v in obj.predictors.state_dict().items()}
    ledger["teacher_ema"] = "frozen exact student copy after matching, same keys and shapes"
    safe_state, student = safe.state_dict(), obj.trunk.state_dict()
    for name, tensor in student.items():
        if ledger["student"][name]["source"] == "safe" and not torch.equal(tensor, safe_state[name]):
            raise ValueError(f"shared initialization mismatch: {name}")
    torch.testing.assert_close(obj.predictors.state_dict(), load_file(str(source / "predictor.safetensors")), rtol=0, atol=0)
    torch.testing.assert_close(obj.target.module.state_dict(), student, rtol=0, atol=0)
    if any(p.requires_grad for p in obj.target.parameters()):
        raise ValueError("trainable EMA")
    save_file(obj.target.module.state_dict(), str(bundle / "teacher_ema.safetensors"))
    write_json(bundle / "parameter_match.json", ledger)
    write_json(bundle / "metrics.json", {
        "milestone_label": f"T29V3_{arm}_000000M",
        "trigger_kind": "init",
        "step": 0,
        "valid_tokens": 0,
        "fresh_valid_tokens": 0,
        "config_fingerprint": trainer.config_fingerprint,
        "last_diagnostics": {},
    })
    _write_sha256sums(bundle)
    verify_sha256sums(bundle)
    read_l1_metrics(bundle, verify=True)
    s, t, p, _, _ = _build_components(bundle)
    evidence = audit_activations(obj.trunk, (s.eval(), t.eval(), p.eval(), obj))
    shared = sum(param.numel() for k, param in obj.trunk.named_parameters() if ledger["student"][k]["source"] == "safe")
    return {"trunk_params": count, "delta_percent": 100 * delta, "shared_trunk_params": shared,
            "new_trunk_params": count - shared, "shared_predictor_params": sum(p.numel() for p in obj.predictors.parameters()),
            "step0_checksums_sha256": _sha256_file(bundle / "SHA256SUMS"),
            "strict_load_and_cpu_parity": True, "lr_scales": GROUPS, **evidence}


def _verify_training_acceptance(base, expected, prefix="training"):
    """Recursively verify every acceptance-check field in plan['training'] against Safe."""
    for key, exp_val in expected.items():
        if prefix == "training" and key == "private_frozen_root":
            continue
        path = f"{prefix}.{key}"
        if not isinstance(base, dict):
            raise ValueError(f"acceptance check {path}: base section is not a mapping")
        if key in base:
            act_val = base[key]
        elif str(key) in base:
            act_val = base[str(key)]
        elif isinstance(key, str) and key.isdigit() and int(key) in base:
            act_val = base[int(key)]
        else:
            raise ValueError(f"acceptance check missing key {path} in Safe training_config.yaml")
        if isinstance(exp_val, dict):
            _verify_training_acceptance(act_val, exp_val, prefix=path)
        elif isinstance(exp_val, float) and not isinstance(exp_val, bool):
            if abs(float(act_val) - exp_val) > 1e-12:
                raise ValueError(f"acceptance check mismatch at {path}: got {act_val!r}, expected {exp_val!r}")
        elif isinstance(exp_val, list):
            if list(act_val) != exp_val:
                raise ValueError(f"acceptance check mismatch at {path}: got {act_val!r}, expected {exp_val!r}")
        elif act_val != exp_val:
            raise ValueError(f"acceptance check mismatch at {path}: got {act_val!r}, expected {exp_val!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--safe", type=Path, default=SAFE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--arms", nargs="+", choices=("A1", "A2", "A3_X", "A3_C"), default=["A1", "A2"])
    args = parser.parse_args()
    plan = yaml.safe_load(PLAN.read_text())
    for name, expected in plan["reference"]["sha256"].items():
        if _sha256_file(args.safe / name) != expected:
            raise ValueError(f"not the pinned Safe step 0: {name}")
    split_cfg = plan["evaluation"]["split"]
    if _sha256_file(Path(split_cfg["file"])) != split_cfg["file_sha256"]:
        raise ValueError("locked EEGMMIDB split changed")
    base = yaml.safe_load((args.safe / "training_config.yaml").read_text())
    _verify_training_acceptance(base, plan["training"])
    safe, _, meta = load_l1_trunk(args.safe, device="cpu")
    if (meta["step"], meta["valid_tokens"], meta["milestone_label"]) != (0, 0, plan["reference"]["label"]):
        raise ValueError("expected the untouched Safe 0M control")
    seed = int(plan["training"]["trainer"]["seed"])
    if list(safe.config.layer_types) != list(plan["arms"]["A0"]["layout"]) or base["trainer"]["seed"] != seed:
        raise ValueError("Safe layout or seed mismatch")
    torch.set_num_threads(1)
    shape = plan["pairing"]["synthetic_panel"]
    valid = torch.ones(shape["batches"] * shape["batch_size"], shape["times"], shape["channels"], dtype=torch.bool)
    masker = EEGMasker(**base["masking"])
    # A single masker call samples only ONE length for the whole batch.
    rng = torch.Generator().manual_seed(seed)
    mask = torch.cat([
        masker(rows, base["schedule"]["start_ratio"], base["schedule"]["start_channel_ratio"], generator=rng)
        for rows in valid.split(shape["batch_size"])
    ])
    if masker.last_jepa_mask is not None or masker.last_mask_modes is not None:
        raise ValueError("expected Safe original masks without guard or mixed spans")
    for arm in ["A0", *args.arms]:
        bundle = args.output / arm / "matched_random"
        if arm == "A0":
            result = {"trunk_params": sum(p.numel() for p in safe.parameters()), **audit_activations(safe)}
        else:
            cfg = make_recipe(base, plan, arm, bundle)
            result = prepare_arm(arm, cfg, bundle, safe, args.safe, plan)
        layout = plan["arms"][arm]["layout"]
        result.update(arm=arm, layout=layout, synthetic_panel=shape, plan_sha256=_sha256_file(PLAN))
        result["synthetic_context"] = context_report(
            valid, mask, None, layout, kernel_size=plan["temporal_conv_kernel"],
            depths=base["objective"]["depths"],
        )
        report = args.output / arm / "step0_audit.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        if report.exists():
            if json.loads(report.read_text()) != result:
                raise FileExistsError(f"conflicting {arm} audit; use a new output directory")
        else:
            write_json(report, result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("boundary_norms", "synthetic_context")}))


if __name__ == "__main__":
    main()
