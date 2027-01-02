#!/usr/bin/env python3
"""Prepare matched ConvNeXt-5M step-0 bundles on CPU. No corpus access or training.

From the repository root:
    evaluation/protocol_v1/.venv/bin/python -m scripts.v0_3_5m.prepare_scout_5m
Outputs are create-only under checkpoints/NeoBrainBERT-5M-v0.3/.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from typing import Any, Dict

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

PLAN = Path("conf/v0_3_5m/convnext_5m_scout.yaml")
REF_DIR = Path("checkpoints/NeoBrainBERT-5M-v0.3/A0_TS_ref/CN5_A0_TS_S42_000000M")
OUTPUT = Path("checkpoints/NeoBrainBERT-5M-v0.3")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _verify_training_acceptance(base: Dict[str, Any], expected: Dict[str, Any], prefix: str = "training") -> None:
    skip_keys = {"private_frozen_root", "milestones", "lr_scout"}
    for key, exp_val in expected.items():
        if prefix == "training" and key in skip_keys:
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
            raise ValueError(f"acceptance check missing key {path} in A0_TS training_config.yaml")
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


def make_profile_recipe(base: Dict[str, Any], plan: Dict[str, Any], profile: str, bundle: Path) -> Dict[str, Any]:
    prof_spec = plan["profiles"][profile]
    arm = str(prof_spec["arm"])
    arm_spec = plan["arms"][arm]
    layout = str(arm_spec["layout"])
    if len(layout) != 12 or layout[1::2] != "ssssss" or set(layout[::2]) - set("cxt"):
        raise ValueError(f"only the six A0_TS temporal slots may change, got {layout!r}")
    cfg = copy.deepcopy(base)
    cfg["model"].update(
        model_type="neobert_scout",
        layer_types=list(layout),
        conv_kernel=0,
        temporal_conv_kernel=int(plan["temporal_conv_kernel"]),
    )
    if "convnext_hidden_size" in arm_spec:
        cfg["model"]["convnext_hidden_size"] = int(arm_spec["convnext_hidden_size"])
    if "temporal_conv_width" in arm_spec:
        cfg["model"]["temporal_conv_width"] = int(arm_spec["temporal_conv_width"])

    cfg["optimizer"]["lr"] = float(prof_spec["lr"])
    data = Path(plan["training"]["private_frozen_root"])
    cfg["data"]["corpus_dir"] = str(data / "corpus")
    cfg["stream"].update(cache_dir=str(data / "cache"), staging_dir=str(data / "staging"))
    run = Path("logs/v0_3_5m") / profile / "run"
    trainer = cfg["trainer"]
    trainer.update(
        output_dir=str(run),
        stop_request_path=str(run / "stop_requested.json"),
        strict_resume=True,
        step_telemetry=True,
        scout_init_dir=str(bundle),
    )
    prefix = f"CN5V3_{profile}"
    trainer["milestones"].update(
        enabled=True,
        prefix=prefix,
        dir=str(bundle.parent / "l1"),
        trigger_on=["total"],
        export_step0=True,
        export_final=True,
        thresholds=list(plan["training"]["milestones"]),
    )
    cfg["governance"] = {
        "scout_arm": profile,
        "scout_arch_arm": arm,
        "profile_lr": float(prof_spec["lr"]),
        "protocol_sha256": protocol_digest(cfg),
        "source_generation": int(plan["pairing"]["generation"]),
        "world_size": int(plan["pairing"]["world_size"]),
        "dataset_manifest_sha256": plan["reference"]["sha256"]["dataset_manifest.json"],
        "plan_sha256": _sha256_file(PLAN),
    }
    return cfg


def audit_groups_5m(trainer) -> Dict[str, str]:
    """Dynamically audit 5M optimizer groups (all params once, encoder 2D+ decayed, gamma/norm/bias no_decay)."""
    names = {id(p): n for n, p in trainer.objective.named_parameters() if p.requires_grad}
    assigned: Dict[str, str] = {}
    group_summary = []
    for i, group in enumerate(trainer.optimizer.param_groups):
        gname = trainer.group_names[i]
        wd = float(group["weight_decay"])
        is_no_decay = gname == "no_decay"
        expected_wd = 0.0 if is_no_decay else 0.05
        if abs(wd - expected_wd) > 1e-12:
            raise ValueError(f"unexpected weight_decay for group {gname}: {wd} != {expected_wd}")
        group_summary.append((gname, len(group["params"]), wd))
        for p in group["params"]:
            key = names.pop(id(p))
            if key.startswith("trunk.encoder.") and p.ndim > 1 and is_no_decay:
                raise ValueError(f"2D+ backbone weight assigned to no_decay: {key}")
            if key.endswith(".gamma") and not is_no_decay:
                raise ValueError(f"LayerScale gamma assigned to decay group {gname}: {key}")
            assigned[key] = gname
    if names:
        raise ValueError(f"unassigned trainable parameters: {sorted(names.values())[:10]}")
    return assigned


@torch.no_grad()
def audit_activations(model, restored=None) -> Dict[str, Any]:
    rng = torch.Generator().manual_seed(42)
    tokens = torch.randn(2, 12, 4, model.config.patch_len, generator=rng)
    coords = torch.randn(2, 12, 4, 4, generator=rng)
    coords[..., 3] = 0.5 * torch.arange(12)[:, None]
    valid = torch.ones(2, 12, 4, dtype=torch.bool)
    valid[1, 9:] = False
    valid[1, :, -1] = False
    mask = torch.zeros_like(valid)
    mask[:, 3:8] = valid[:, 3:8]
    states = model(tokens, coords, valid=valid)
    previous = model.stem(tokens.masked_fill(~valid.unsqueeze(-1), 0).flatten(1, 2))
    keep = valid.flatten(1)
    relative_update = []
    for state in states[:-1]:
        relative_update.append(float((state - previous)[keep].norm() / previous[keep].norm()))
        previous = state
    if restored is not None:
        student, teacher, predictors, objective = restored
        online = model(tokens, coords, mask=mask, valid=valid)
        for expected, actual in (
            (states, teacher(tokens, coords, valid=valid)),
            (online, student(tokens, coords, mask=mask, valid=valid)),
        ):
            for a, b in zip(expected, actual, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        for i, d in enumerate(objective.depths):
            inputs = online[d][mask.flatten(1)]
            torch.testing.assert_close(objective.predictors[i](inputs), predictors[i](inputs), rtol=0, atol=0)
    return {"boundary_norms": boundary_norm_report(states, valid), "relative_block_updates": relative_update}


def prepare_profile(
    profile: str,
    cfg: Dict[str, Any],
    bundle: Path,
    ref_model,
    ref_dir: Path,
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    arm = str(plan["profiles"][profile]["arm"])
    model = build_scout_trunk(cfg["model"])
    ledger = match_student(model, ref_model.state_dict(), int(cfg["trainer"]["seed"]))
    count = sum(p.numel() for p in model.parameters())
    reference = sum(p.numel() for p in ref_model.parameters())
    delta = (count - reference) / reference
    if abs(delta) > float(plan["max_trunk_parameter_delta_fraction"]):
        raise ValueError(f"{profile} ({arm}) exceeds A0_TS budget: {delta:+.3%}")
    expected_params = int(plan["arms"][arm]["expected_params"])
    if count != expected_params:
        raise ValueError(f"{profile} param count {count} != expected {expected_params}")

    bundle.mkdir(parents=True, exist_ok=False)
    save_file(model.state_dict(), str(bundle / "student.safetensors"))
    del model
    shutil.copyfile(ref_dir / "predictor.safetensors", bundle / "predictor.safetensors")
    cfg["governance"]["matched_sha256"] = {
        name: _sha256_file(bundle / f"{name}.safetensors") for name in ("student", "predictor")
    }
    for name, content in (("model", cfg["model"]), ("training", cfg)):
        (bundle / f"{name}_config.yaml").write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")

    recipe = yaml.safe_load((bundle / "training_config.yaml").read_text(encoding="utf-8"))
    trainer = build_trainer(recipe, accelerator=Accelerator(cpu=True))
    obj = trainer.objective.eval()
    ledger["optimizer_group"] = audit_groups_5m(trainer)
    ledger["optimizer_group_names"] = dict(trainer.group_names)
    ledger["optimizer_lr_scales"] = dict(trainer.group_lr_scales)
    ledger["a0_ts_source_sha256"] = plan["reference"]["sha256"]
    ledger["predictor"] = {k: {"shape": list(v.shape), "source": "a0_ts"} for k, v in obj.predictors.state_dict().items()}
    ledger["teacher_ema"] = "frozen exact student copy after matching, same keys and shapes"
    ref_state, student = ref_model.state_dict(), obj.trunk.state_dict()
    for name, tensor in student.items():
        if ledger["student"][name]["source"] == "safe" and not torch.equal(tensor, ref_state[name]):
            raise ValueError(f"shared initialization mismatch: {name}")
    torch.testing.assert_close(obj.predictors.state_dict(), load_file(str(ref_dir / "predictor.safetensors")), rtol=0, atol=0)
    torch.testing.assert_close(obj.target.module.state_dict(), student, rtol=0, atol=0)
    if any(p.requires_grad for p in obj.target.parameters()):
        raise ValueError("trainable EMA")
    save_file(obj.target.module.state_dict(), str(bundle / "teacher_ema.safetensors"))
    _write_json(bundle / "parameter_match.json", ledger)
    _write_json(
        bundle / "metrics.json",
        {
            "milestone_label": f"CN5V3_{profile}_000000M",
            "trigger_kind": "init",
            "step": 0,
            "valid_tokens": 0,
            "fresh_valid_tokens": 0,
            "config_fingerprint": trainer.config_fingerprint,
            "last_diagnostics": {},
        },
    )
    _write_sha256sums(bundle)
    verify_sha256sums(bundle)
    read_l1_metrics(bundle, verify=True)

    s, t, p, _, _ = _build_components(bundle)
    evidence = audit_activations(obj.trunk, (s.eval(), t.eval(), p.eval(), obj))
    shared = sum(param.numel() for k, param in obj.trunk.named_parameters() if ledger["student"][k]["source"] == "safe")
    return {
        "profile": profile,
        "arm": arm,
        "lr": float(cfg["optimizer"]["lr"]),
        "trunk_params": count,
        "delta_percent": 100.0 * delta,
        "shared_trunk_params": shared,
        "new_trunk_params": count - shared,
        "shared_predictor_params": sum(param.numel() for param in obj.predictors.parameters()),
        "student_sha256": cfg["governance"]["matched_sha256"]["student"],
        "predictor_sha256": cfg["governance"]["matched_sha256"]["predictor"],
        "step0_checksums_sha256": _sha256_file(bundle / "SHA256SUMS"),
        "optimizer_group_names": dict(trainer.group_names),
        "strict_load_and_cpu_parity": True,
        **evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, default=REF_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["A2_CNX_lr1e-3", "A2_CNX_lr5e-4", "A2_CNX_lr1p5e-4", "A3_CNXH_lr1e-3"],
    )
    args = parser.parse_args()

    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    for name, expected in plan["reference"]["sha256"].items():
        got = _sha256_file(args.ref_dir / name)
        if got != expected:
            raise ValueError(f"reference mismatch for {name}: got {got}, expected {expected}")

    base = yaml.safe_load((args.ref_dir / "training_config.yaml").read_text(encoding="utf-8"))
    _verify_training_acceptance(base, plan["training"])
    ref_model, _, meta = load_l1_trunk(args.ref_dir, device="cpu")
    if (meta["step"], meta["valid_tokens"], meta["milestone_label"]) != (0, 0, plan["reference"]["label"]):
        raise ValueError(f"expected untouched A0_TS 0M ref, got {meta}")
    seed = int(plan["training"]["trainer"]["seed"])
    if list(ref_model.config.layer_types) != list(plan["arms"]["A0_TS"]["layout"]) or base["trainer"]["seed"] != seed:
        raise ValueError("A0_TS layout or seed mismatch")

    torch.set_num_threads(1)
    shape = plan["pairing"]["synthetic_panel"]
    valid = torch.ones(shape["batches"] * shape["batch_size"], shape["times"], shape["channels"], dtype=torch.bool)
    masker = EEGMasker(**base["masking"])
    rng = torch.Generator().manual_seed(seed)
    mask = torch.cat([
        masker(rows, base["schedule"]["start_ratio"], base["schedule"]["start_channel_ratio"], generator=rng)
        for rows in valid.split(shape["batch_size"])
    ])

    # A0_TS reference audit
    a0_res = {
        "profile": "A0_TS",
        "arm": "A0_TS",
        "layout": plan["arms"]["A0_TS"]["layout"],
        "trunk_params": sum(p.numel() for p in ref_model.parameters()),
        "synthetic_panel": shape,
        "plan_sha256": _sha256_file(PLAN),
        "synthetic_context": context_report(
            valid, mask, None, plan["arms"]["A0_TS"]["layout"],
            kernel_size=int(plan["temporal_conv_kernel"]), depths=base["objective"]["depths"],
        ),
        **audit_activations(ref_model),
    }
    a0_out = args.output / "A0_TS" / "step0_audit.json"
    a0_out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a0_out, a0_res)
    print(f"[ok] A0_TS ref audit -> {a0_out} params={a0_res['trunk_params']:,}", flush=True)

    a2_hashes: Dict[str, tuple[str, str]] = {}
    for profile in args.profiles:
        if profile not in plan["profiles"]:
            raise ValueError(f"unknown profile {profile!r}; choices={sorted(plan['profiles'])}")
        bundle = args.output / profile / "matched_random"
        cfg = make_profile_recipe(base, plan, profile, bundle)
        result = prepare_profile(profile, cfg, bundle, ref_model, args.ref_dir, plan)
        layout = plan["arms"][result["arm"]]["layout"]
        result.update(
            layout=layout,
            synthetic_panel=shape,
            plan_sha256=_sha256_file(PLAN),
            synthetic_context=context_report(
                valid, mask, None, layout,
                kernel_size=int(plan["temporal_conv_kernel"]), depths=base["objective"]["depths"],
            ),
        )
        if result["arm"] == "A2_CNX":
            a2_hashes[profile] = (result["student_sha256"], result["predictor_sha256"])
        report = args.output / profile / "step0_audit.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        _write_json(report, result)
        print(
            f"[ok] {profile}: arm={result['arm']} lr={result['lr']} params={result['trunk_params']:,} "
            f"({result['delta_percent']:+.3f}%) student={result['student_sha256'][:12]} sums={result['step0_checksums_sha256'][:12]}",
            flush=True,
        )

    if len(set(a2_hashes.values())) > 1:
        raise RuntimeError(f"A2_CNX LR profiles do not share identical step-0 weights: {a2_hashes}")
    if a2_hashes:
        print(f"[verify] all {len(a2_hashes)} A2_CNX LR profiles share bit-exact student & predictor SHA-256", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
