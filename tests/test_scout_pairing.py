"""A change in architecture must not silently select a new optimization recipe."""
from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from neobert.eeg.heads import LatentPredictor
from neobert.eeg.milestones import _sha256_file
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import load_l1_trunk
from neobert.eeg.scout_init import match_student, protocol_digest
from neobert.eeg.scout_model import build_scout_trunk
from neobert.eeg.trainer import build_trainer
from scripts.v0_2_29m.checkpoint_utils import read_l2_trainer_state
from scripts.v0_3_29m.prepare_scout import audit_groups
from .test_29m_v0_2_recipe import _DeterministicTinyDataset, _tiny_full_cfg


@pytest.mark.parametrize("kind", ["x", "c"])
def test_matching_obeys_semantic_role_and_absolute_slot(kind):
    # c.wo deliberately has exactly the same shape as Safe attention.wo.
    fields = dict(hidden_size=32, num_attention_heads=4, intermediate_size=64,
                  num_hidden_layers=4, temporal_conv_width=32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        source = EEGNeoBERT(EEGModelConfig(**fields, layer_types="tsts")).state_dict()
        full = build_scout_trunk(dict(**fields, layer_types=f"{kind}s{kind}s", convnext_hidden_size=192))
        partial = build_scout_trunk(dict(**fields, layer_types=f"ts{kind}s", convnext_hidden_size=192))
    ledger = match_student(full, source, 42)
    match_student(partial, source, 42)
    for key, p in full.state_dict().items():
        if key.startswith(("stem.", "encoder.layers.1.", "encoder.layers.3.", "norm.", "mask_token")):
            assert torch.equal(p, source[key])
        if key.startswith("encoder.layers.2."):
            assert torch.equal(p, partial.state_dict()[key])
    if kind == "c":
        assert not torch.equal(full.encoder.layers[0].attn.wo.weight, source["encoder.layers.0.attn.wo.weight"])
        assert torch.equal(full.encoder.layers[2].ffn.down.weight, source["encoder.layers.2.ffn.down.weight"])
        assert "encoder.layers.2.attn.wo.weight" in ledger["safe_only"]
    else:
        x = full.encoder.layers[2]
        assert not hasattr(x, "ffn")
        torch.testing.assert_close(x.gamma, torch.full_like(x.gamma, .1))
        # No second sqrt(2*depth) divisor. All x projections at all depths use the same law.
        assert .019 < x.pw2.weight.detach().std().item() < .021
    bad = dict(source)
    del bad["stem.proj.weight"]
    with pytest.raises(ValueError, match="unmatched"):
        match_student(full, bad, 42)


def test_pinned_step0_optimizer_update_and_context_telemetry(tmp_path):
    cfg = _tiny_full_cfg(tmp_path)
    cfg.update(data={}, stream={})
    cfg["model"].update(model_type="neobert_scout", layer_types=["x", "s"], convnext_hidden_size=192)
    cfg["trainer"].update(scout_init_dir=str(tmp_path), max_steps=2, step_telemetry=True,
                           milestones={"enabled": True, "dir": str(tmp_path / "l1"), "prefix": "SC"})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        student = build_scout_trunk(cfg["model"])
        preds = torch.nn.ModuleList([LatentPredictor(32, 16) for _ in cfg["objective"]["depths"]])
    digests = {}
    for name, module in (("student", student), ("predictor", preds)):
        path = tmp_path / f"{name}.safetensors"
        save_file(module.state_dict(), str(path))
        digests[name] = _sha256_file(path)
    cfg["governance"] = {
        "protocol_sha256": protocol_digest(cfg), "matched_sha256": digests,
        "dataset_manifest_sha256": hashlib.sha256(b"{}").hexdigest(), "world_size": 4,
    }
    acc = Accelerator(cpu=True)
    wrong = SimpleNamespace(dataset=SimpleNamespace(meta={"generation": 1}), world_size=4)
    with pytest.raises(ValueError, match="g2499"):
        build_trainer(cfg, accelerator=acc, stream_consumer=wrong)
    wrong.dataset.meta = {}
    wrong.world_size = 1
    with pytest.raises(ValueError, match="world size"):
        build_trainer(cfg, accelerator=acc, stream_consumer=wrong)
    for section, field, value in (("optimizer", "lr", .001), ("scheduler", "warmup_steps", 990),
                                  ("masking", "guard_span_prob", .2), ("trainer", "seed", 43)):
        drift = copy.deepcopy(cfg)
        drift[section][field] = value
        with pytest.raises(ValueError, match="protocol"):
            build_trainer(drift, accelerator=acc)
    trainer = build_trainer(cfg, accelerator=acc)
    obj = trainer.objective
    torch.testing.assert_close(obj.target.module.state_dict(), student.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(obj.predictors.state_dict(), preds.state_dict(), rtol=0, atol=0)
    groups = audit_groups(trainer)
    assert groups["trunk.encoder.layers.0.dwconv.weight"] == "encoder_decay"
    assert groups["trunk.encoder.layers.0.gamma"] == "no_decay"
    assert groups["trunk.stem.conv_branches.0.weight"] == "stem_conv_decay"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        trainer.fit(DataLoader(_DeterministicTinyDataset(8), batch_size=4))
    records = [json.loads(row) for row in (tmp_path / "run/step_telemetry.jsonl").read_text().splitlines()]
    for row in records:
        context = row["rank0_last_microbatch_context"]
        assert context["predictor"]["2"]["target_context_reachability"] == context["encoder"][-1]["target_context_reachability"]
        assert row["lr_by_group"]["stem_linear_decay"] == pytest.approx(row["lr_by_group"]["encoder_decay"] / 4)
    assert [r["step"] for r in records] == [1, 2]
    assert not torch.equal(obj.trunk.encoder.layers[0].dwconv.weight, student.encoder.layers[0].dwconv.weight)
    for component in ("student", "teacher_ema"):
        model, _, _ = load_l1_trunk(tmp_path / "l1/SC_000000M", component=component, device="cpu")
        torch.testing.assert_close(model.state_dict(), student.state_dict(), rtol=0, atol=0)
    (tmp_path / "predictor.safetensors").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256 mismatch: predictor"):
        build_trainer(cfg, accelerator=acc)


def test_protocol_digest_mount_path_invariance_and_hyperparam_sensitivity(tmp_path):
    cfg = _tiny_full_cfg(tmp_path)
    cfg["model"].update(model_type="neobert_scout", layer_types=["x", "s"], convnext_hidden_size=192)
    cfg["data"] = {"corpus_dir": "/local/g2499/corpus", "data_seed": 42, "bucket_batch_sizes": {0: 32}}
    cfg["stream"] = {
        "cache_dir": "/local/g2499/cache",
        "staging_dir": "/local/g2499/staging",
        "sampling": {"max_window_exposure": 4},
    }
    base = protocol_digest(cfg)

    relocated = copy.deepcopy(cfg)
    relocated["data"]["corpus_dir"] = "/root/autodl-tmp/NeoBERT_data/g2499/corpus"
    relocated["stream"]["cache_dir"] = "/root/autodl-tmp/NeoBERT_data/g2499/cache"
    relocated["stream"]["staging_dir"] = "/root/autodl-tmp/NeoBERT_data/g2499/staging"
    assert protocol_digest(relocated) == base
    assert cfg["data"]["corpus_dir"] == "/local/g2499/corpus"  # never mutated

    mutations = (
        ("data", "data_seed", 43),
        ("optimizer", "lr", 0.001),
        ("scheduler", "warmup_steps", 990),
        ("masking", "guard_span_prob", 0.2),
    )
    for section, key, val in mutations:
        mut = copy.deepcopy(cfg)
        mut[section][key] = val
        assert protocol_digest(mut) != base, f"digest missed mutation {section}.{key}"

    mut_exp = copy.deepcopy(cfg)
    mut_exp["stream"]["sampling"]["max_window_exposure"] = 2
    assert protocol_digest(mut_exp) != base


@pytest.mark.parametrize("kind", ["c", "x"])
def test_l2_checkpoint_save_and_strict_resume_parity(tmp_path, kind):
    run_full = tmp_path / f"full_{kind}"
    run_split = tmp_path / f"split_{kind}"
    init_dir = tmp_path / f"init_{kind}"
    init_dir.mkdir(parents=True)

    cfg = _tiny_full_cfg(run_full)
    cfg["data"] = {"corpus_dir": str(tmp_path / "corpus")}
    cfg["stream"] = {"cache_dir": str(tmp_path / "cache"), "staging_dir": str(tmp_path / "staging")}
    cfg["model"].update(
        model_type="neobert_scout",
        layer_types=[kind, "s"],
        temporal_conv_width=32,
        convnext_hidden_size=192,
    )
    cfg["trainer"].update(
        output_dir=str(run_full / "run"),
        scout_init_dir=str(init_dir),
        max_steps=2,
        save_steps=1,
        strict_resume=True,
        step_telemetry=False,
        milestones={"enabled": False},
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        student = build_scout_trunk(cfg["model"])
        preds = torch.nn.ModuleList([LatentPredictor(32, 16) for _ in cfg["objective"]["depths"]])
    digests = {}
    for name, module in (("student", student), ("predictor", preds)):
        path = init_dir / f"{name}.safetensors"
        save_file(module.state_dict(), str(path))
        digests[name] = _sha256_file(path)
    cfg["governance"] = {
        "protocol_sha256": protocol_digest(cfg),
        "matched_sha256": digests,
        "dataset_manifest_sha256": hashlib.sha256(b"{}").hexdigest(),
        "world_size": 4,
    }

    # Uninterrupted 2-step reference run
    t_full = build_trainer(copy.deepcopy(cfg), accelerator=Accelerator(cpu=True))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        t_full.fit(DataLoader(_DeterministicTinyDataset(8), batch_size=4))
    assert t_full.global_step == 2

    # Part 1: train 1 step, stop cleanly, verify committed L2 checkpoint
    cfg_p1 = copy.deepcopy(cfg)
    cfg_p1["trainer"]["output_dir"] = str(run_split / "run")
    cfg_p1["trainer"]["stop_after_step"] = 1
    t_p1 = build_trainer(cfg_p1, accelerator=Accelerator(cpu=True))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        t_p1.fit(DataLoader(_DeterministicTinyDataset(8), batch_size=4))
    assert t_p1.global_step == 1
    ckpt_step1 = (run_split / "run" / "latest_checkpoint").resolve()
    info1 = read_l2_trainer_state(ckpt_step1, verify=True)
    assert info1["step"] == 1

    # Part 2: strict resume from step 1 to step 2 on a fresh trainer
    cfg_p2 = copy.deepcopy(cfg)
    cfg_p2["trainer"]["output_dir"] = str(run_split / "run")
    t_p2 = build_trainer(cfg_p2, accelerator=Accelerator(cpu=True))
    t_p2.fit(DataLoader(_DeterministicTinyDataset(8), batch_size=4), resume_root=ckpt_step1)
    assert t_p2.global_step == 2
    ckpt_step2 = (run_split / "run" / "latest_checkpoint").resolve()
    info2 = read_l2_trainer_state(ckpt_step2, verify=True)
    assert info2["step"] == 2

    # Verify student, teacher_ema, and predictor parity against uninterrupted 2-step run
    for label, mod_a, mod_b in (
        ("student", t_full.objective.trunk, t_p2.objective.trunk),
        ("teacher_ema", t_full.objective.target.module, t_p2.objective.target.module),
        ("predictor", t_full.objective.predictors, t_p2.objective.predictors),
    ):
        sa, sb = mod_a.state_dict(), mod_b.state_dict()
        assert sa.keys() == sb.keys()
        for k in sa:
            torch.testing.assert_close(sb[k], sa[k], rtol=1e-6, atol=1e-6, msg=f"{kind}/{label}/{k}")
