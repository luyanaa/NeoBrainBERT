"""Focused tests for G1 SADL path diagnostics on a tiny real trunk."""

from __future__ import annotations

import json
import math

import pytest
import torch

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective
from scripts import sadl_gradients as diagnostics
from scripts.sadl_gradients import parameter_group, path_diagnostics


def _tiny_config(**kwargs):
    defaults = dict(
        hidden_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=32,
        patch_len=8,
        stem_type="hybrid",
        layer_types=("t", "s", "t", "s", "t", "s"),
        layer_scale_init=0.1,
        num_register_tokens=0,
    )
    defaults.update(kwargs)
    return EEGModelConfig(**defaults)


def _tiny_objective(*, sadl_enabled=False, sadl_start_step=0, sadl_weight=0.02):
    torch.manual_seed(0)
    trunk = EEGNeoBERT(_tiny_config())
    kwargs = dict(
        hidden_size=16,
        depths=(2, 4, 6),
        patch_len=8,
        predictor_size=8,
        sigreg_weight=0.05,
        sigreg_num_slices=8,
        sigreg_num_knots=17,
        sigreg_t_max=3.0,
    )
    if sadl_enabled:
        kwargs.update(
            sadl_enabled=True,
            sadl_weight=sadl_weight,
            sadl_mode="excitation_only",
            sadl_source_depth=2,
            sadl_endpoint_depth=6,
            sadl_space="global",
            sadl_start_step=sadl_start_step,
            sadl_max_stat_samples=1024,
            sadl_seed=42,
        )
    objective = EEGPretrainObjective(trunk, **kwargs).eval()
    return objective


def _tiny_batch():
    batch_size, times, channels, patch_len = 2, 3, 4, 8
    torch.manual_seed(11)
    patches = torch.randn(batch_size, times, channels, patch_len)
    coords = torch.randn(batch_size, times, channels, 4) * 0.1
    mask = torch.zeros(batch_size, times, channels, dtype=torch.bool)
    mask[:, 0, :2] = True
    valid = torch.ones(batch_size, times, channels, dtype=torch.bool)
    valid[0, -1, -1] = False
    return EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid)


def _assert_json_native(value):
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str)
            _assert_json_native(item)
    elif isinstance(value, list):
        for item in value:
            _assert_json_native(item)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, str)):
        return
    elif isinstance(value, float):
        assert math.isfinite(value)
    else:
        raise AssertionError(f"non-JSON diagnostic value: {type(value)!r}")


def test_parameter_group_is_exclusive_and_matches_real_objective():
    expected = {
        "trunk.stem.proj.weight": "linear",
        "trunk.stem.proj.bias": "linear",
        "trunk.stem.conv_branches.0.weight": "conv",
        "trunk.stem.conv_branches.2.bias": "conv",
        "trunk.stem.conv_proj.weight": "conv",
        "trunk.stem.spec_proj.weight": "fft",
        "trunk.stem.norm.weight": "norm",
        "trunk.stem.spec_norm.weight": "norm",
        "trunk.norm.weight": "other",
        "trunk.mask_token": "mask",
        "trunk.encoder.layers.0.attn.qkv.weight": "layer_0",
        "trunk.encoder.layers.5.ffn.down.weight": "layer_5",
        "trunk.encoder.layers.12.norm_attn.weight": "layer_12",
        "predictors.0.norm.weight": "other",
        "predictors.1.mlp.2.weight": "other",
        "trunk.register_tokens": "other",
        "unrelated": "other",
    }
    for name, group in expected.items():
        assert parameter_group(name) == group
    assert set(expected.values()) <= {
        "linear",
        "conv",
        "fft",
        "norm",
        "mask",
        "layer_0",
        "layer_5",
        "layer_12",
        "other",
    }

    objective = _tiny_objective()
    realized = {
        name: parameter_group(name)
        for name, parameter in objective.named_parameters()
        if parameter.requires_grad
    }
    assert realized["trunk.stem.proj.weight"] == "linear"
    assert realized["trunk.stem.conv_branches.0.weight"] == "conv"
    assert realized["trunk.stem.spec_proj.weight"] == "fft"
    assert realized["trunk.stem.spec_norm.weight"] == "norm"
    assert realized["trunk.stem.norm.weight"] == "norm"
    assert realized["trunk.norm.weight"] == "other"
    assert realized["trunk.mask_token"] == "mask"
    for layer in range(6):
        assert realized[f"trunk.encoder.layers.{layer}.attn.qkv.weight"] == (
            f"layer_{layer}"
        )
    assert realized["predictors.0.norm.weight"] == "other"
    assert all(isinstance(value, str) and value for value in realized.values())


def test_path_diagnostics_connected_stages_residuals_gamma_and_json():
    objective = _tiny_objective()
    batch = _tiny_batch()
    # Actual (non-default) LayerScale gamma must be reported from each block.
    with torch.no_grad():
        objective.trunk.encoder.layers[2].ffn_scale.gamma.fill_(0.25)

    hook_modules = [
        objective,
        objective.trunk.stem,
        objective.trunk.norm,
        *list(objective.trunk.encoder.layers),
    ]
    hooks_before = [
        (
            len(module._forward_hooks),
            len(module._forward_pre_hooks),
        )
        for module in hook_modules
    ]
    rng_before = torch.get_rng_state()
    grad_before = [parameter.grad for parameter in objective.parameters()]
    training_before = objective.training

    result = path_diagnostics(
        objective, batch, space="global", beta=1.0, weight=0.003, seed=42
    )

    assert torch.equal(rng_before, torch.get_rng_state())
    assert objective.training is training_before
    assert all(parameter.grad is None for parameter in objective.parameters())
    assert all(before is None for before in grad_before)
    assert hooks_before == [
        (
            len(module._forward_hooks),
            len(module._forward_pre_hooks),
        )
        for module in hook_modules
    ]
    _assert_json_native(result)
    json.dumps(result, allow_nan=False)

    meta = result["meta"]
    assert meta["space"] == "global"
    assert meta["beta"] == pytest.approx(1.0)
    assert meta["weight"] == pytest.approx(0.003)
    assert meta["seed"] == 42
    assert meta["sample_limit"] == 1024
    assert meta["source_state"] == 2
    assert meta["endpoint_state"] == 6
    assert meta["valid_tokens"] == 23
    assert meta["masked_tokens"] == 4
    assert meta["visible_tokens"] == 19
    assert meta["invalid_tokens"] == 1
    assert meta["sample_count"] == 23  # under the 1024 cap, all valid tokens.

    assert set(result["stage_gradients"]) == set(diagnostics.PATH_STAGES)
    for stage in diagnostics.PATH_STAGES:
        for loss_name in ("jepa", "sadl"):
            stats = result["stage_gradients"][stage][loss_name]
            assert set(stats) == {
                "frobenius",
                "rms",
                "valid_frobenius",
                "masked_frobenius",
                "visible_frobenius",
            }
            for value in stats.values():
                assert value is None or (
                    isinstance(value, float) and math.isfinite(value) and value >= 0
                )
    # JEPA reaches every connected stage; SADL reaches only the source path.
    for stage in diagnostics.PATH_STAGES:
        assert result["stage_gradients"][stage]["jepa"]["frobenius"] is not None
    for stage in ("stem", "post_mask", "block_0", "block_1", "block_2"):
        assert result["stage_gradients"][stage]["sadl"]["frobenius"] is not None
    for stage in ("block_3", "block_4", "block_5", "endpoint"):
        assert result["stage_gradients"][stage]["sadl"]["frobenius"] is None
    assert result["stage_gradients"]["block_2"]["jepa"]["frobenius"] > 0.0
    assert (
        result["stage_gradients"]["block_2"]["jepa"]["masked_frobenius"]
        is not None
    )
    assert (
        result["stage_gradients"]["block_2"]["jepa"]["visible_frobenius"]
        is not None
    )

    assert set(result["residual_ratios"]) == {
        f"block_{index}" for index in range(6)
    }
    for block, stats in result["residual_ratios"].items():
        assert stats["valid_tokens"] == 23
        assert stats["input_norm"] > 0.0
        assert stats["output_norm"] > 0.0
        if stats["ratio"] is not None:
            assert stats["ratio"] == pytest.approx(
                stats["residual_norm"] / stats["input_norm"], rel=1e-5, abs=1e-7
            )

    assert set(result["layer_scale"]) == {
        f"block_{index}" for index in range(6)
    }
    block2 = result["layer_scale"]["block_2"]
    assert block2["attn_scale"]["mean"] == pytest.approx(0.1, rel=1e-5)
    assert block2["ffn_scale"]["mean"] == pytest.approx(0.25, rel=1e-5)
    assert block2["ffn_scale"]["count"] == 16
    assert block2["conv_scale"] is None
    assert block2["all"]["count"] == 32
    assert block2["all"]["min"] == pytest.approx(0.1, rel=1e-5)
    assert block2["all"]["max"] == pytest.approx(0.25, rel=1e-5)

    params = result["parameter_gradients"]
    assert params["scope"] == "all_requires_grad_objective_parameters"
    for loss_name in ("jepa", "sadl"):
        groups = params[loss_name]
        assert "all" in groups
        assert groups["all"]["grad_norm"] is not None
        assert groups["all"]["grad_rms"] is not None
        non_all = {key: value for key, value in groups.items() if key != "all"}
        assert sum(value["count"] for value in non_all.values()) == groups["all"][
            "count"
        ]
        for name, stats in non_all.items():
            assert stats["count"] >= 0
            if stats["count"] > 0 and stats["grad_norm"] is not None:
                assert stats["grad_rms"] == pytest.approx(
                    stats["grad_norm"] / math.sqrt(stats["count"]),
                    rel=1e-5,
                    abs=1e-7,
                )
        if groups["all"]["grad_norm"] > 0.0:
            shares = [
                value["squared_share"]
                for value in non_all.values()
                if value["squared_share"] is not None
            ]
            assert sum(shares) == pytest.approx(1.0, rel=1e-5)
            assert groups["all"]["squared_share"] == 1.0
            assert groups["all"]["norm_ratio_to_all"] == 1.0
            assert groups["linear"]["squared_share"] > 0.0
            assert groups["linear"]["norm_ratio_to_all"] == pytest.approx(
                groups["linear"]["grad_norm"] / groups["all"]["grad_norm"]
            )
    assert params["jepa"]["all"]["grad_norm"] > 0.0
    assert params["jepa"]["linear"]["grad_norm"] > 0.0
    assert params["jepa"]["conv"]["grad_norm"] > 0.0
    assert params["jepa"]["fft"]["grad_norm"] > 0.0
    assert params["jepa"]["norm"]["grad_norm"] > 0.0
    assert params["jepa"]["mask"]["grad_norm"] > 0.0
    assert params["jepa"]["layer_2"]["grad_norm"] > 0.0

    capacity = result["capacity"]
    supports = capacity["supports"]
    assert set(supports) == {
        "all",
        "visible_only",
        "masked_only",
        "pooled_group_centered",
    }
    assert supports["all"]["sample_count"] == 23
    assert supports["visible_only"]["sample_count"] == 19
    assert supports["masked_only"]["sample_count"] == 4
    assert supports["pooled_group_centered"]["sample_count"] == 23
    for name, support in supports.items():
        assert support["supply_gradient"]["all"]["grad_norm"] > 0
        assert support["supply_gradient"]["layer_3"]["grad_norm"] == 0
        for side in ("source", "endpoint"):
            entry = support[side]
            assert entry["raw_energy"] == pytest.approx(
                entry["mean_energy"] + entry["centered_energy"],
                rel=1e-4,
                abs=1e-7,
            )
            assert entry["centered_energy_fraction"] == pytest.approx(
                entry["centered_energy"] / entry["raw_energy"],
                rel=1e-4,
                abs=1e-7,
            )
            if entry["excitation"] is not None:
                assert 0.0 <= entry["excitation"] <= 1.0
            if entry["raw_excitation_identity_error"] is not None:
                assert entry["raw_excitation_identity_error"] < 1e-4
            if name == "all":
                assert entry["excitation"] == pytest.approx(
                    entry["raw_excitation"], rel=1e-6, abs=1e-6
                )
        if support["transmission"] is not None:
            assert 0.0 <= support["transmission"] <= 1.0
    # Pooled group centering removes the between-mask-category mean energy.
    assert supports["pooled_group_centered"]["source"]["mean_energy_fraction"] < 1e-4
    assert capacity["comparisons_to_all"]
    assert set(capacity["comparisons_to_all"]) == {
        "visible_only",
        "masked_only",
        "pooled_group_centered",
    }
    for comparison in capacity["comparisons_to_all"].values():
        assert "source_excitation_ratio" in comparison
        assert "source_excitation_delta" in comparison
        assert "endpoint_excitation_ratio" in comparison
        assert "sample_count_ratio" in comparison
    assert capacity["valid_tokens"] == 23
    assert capacity["masked_tokens"] == 4
    assert capacity["visible_tokens"] == 19


def test_path_diagnostics_sadl_weight_and_objective_independence():
    objective = _tiny_objective(
        sadl_enabled=True, sadl_start_step=0, sadl_weight=0.02
    )
    batch = _tiny_batch()

    active = path_diagnostics(
        objective, batch, space="global", beta=1.0, weight=0.003, seed=42
    )
    assert active["loss"]["sadl_active"] is True
    assert active["loss"]["sadl"] > 0.0
    assert active["loss"]["sadl_weighted"] == pytest.approx(
        0.003 * active["loss"]["sadl"], rel=1e-6
    )
    assert active["loss"]["calibrated_demand"] == pytest.approx(
        active["loss"]["demand"], rel=1e-7
    )
    assert active["stage_gradients"]["block_2"]["sadl"]["frobenius"] > 0.0
    assert active["parameter_gradients"]["sadl"]["all"]["grad_norm"] > 0.0
    assert active["parameter_gradients"]["sadl"]["layer_2"]["grad_norm"] > 0.0

    # Weighting is linear on the counterfactual SADL term.
    doubled = path_diagnostics(
        objective, batch, space="global", beta=1.0, weight=0.006, seed=42
    )
    assert doubled["loss"]["sadl"] == pytest.approx(
        active["loss"]["sadl"], rel=1e-7
    )
    assert doubled["loss"]["sadl_weighted"] == pytest.approx(
        2.0 * active["loss"]["sadl_weighted"], rel=1e-6
    )
    for stage in ("stem", "post_mask", "block_0", "block_1", "block_2"):
        assert doubled["stage_gradients"][stage]["sadl"]["frobenius"] == pytest.approx(
            2.0 * active["stage_gradients"][stage]["sadl"]["frobenius"],
            rel=1e-5,
            abs=1e-12,
        )
        assert doubled["stage_gradients"][stage]["jepa"]["frobenius"] == pytest.approx(
            active["stage_gradients"][stage]["jepa"]["frobenius"],
            rel=1e-6,
        )
    assert doubled["parameter_gradients"]["sadl"]["all"]["grad_norm"] == pytest.approx(
        2.0 * active["parameter_gradients"]["sadl"]["all"]["grad_norm"],
        rel=1e-5,
        abs=1e-12,
    )
    assert doubled["parameter_gradients"]["jepa"]["all"]["grad_norm"] == pytest.approx(
        active["parameter_gradients"]["jepa"]["all"]["grad_norm"],
        rel=1e-6,
    )
    assert doubled["capacity"]["supports"]["all"]["source"][
        "excitation"
    ] == pytest.approx(
        active["capacity"]["supports"]["all"]["source"]["excitation"],
        rel=1e-7,
    )

    # The caller's counterfactual is independent of the objective's own SADL
    # enablement/weight/start step.
    objective.sadl_start_step = 100
    objective.sadl_enabled = False
    disabled = path_diagnostics(
        objective, batch, space="global", beta=1.0, weight=0.003, seed=42
    )
    assert disabled == active

    objective.sadl_enabled = True
    objective.sadl_start_step = 100
    before_start = path_diagnostics(
        objective, batch, space="global", beta=1.0, weight=0.003, seed=42
    )
    assert before_start == active

    # With the same seed and space, the counterfactual reproduces the
    # objective's own SADL-E supply/demand/loss on states[2] -> states[6]
    # (TC-SIGReg directions and stratified valid sampling agree).
    objective.sadl_start_step = 0
    objective.sadl_enabled = True
    objective.sadl_weight = 0.02
    objective.sadl_max_stat_samples = 1024
    objective.sadl_seed = 42
    for space in ("global", "temporal_relative"):
        objective.sadl_space = space
        torch.manual_seed(42)
        out = objective(batch, compute_diagnostics=False)
        result = path_diagnostics(
            objective, batch, space=space, beta=1.0, weight=0.003, seed=42
        )
        assert result["loss"]["supply"] == pytest.approx(
            float(out["sadl_supply"]), rel=1e-5, abs=1e-7
        )
        assert result["loss"]["demand"] == pytest.approx(
            float(out["sadl_raw_demand"]), rel=1e-5, abs=1e-7
        )
        assert result["loss"]["sadl"] == pytest.approx(
            float(out["sadl_loss"]), rel=1e-5, abs=1e-7
        )
        assert result["capacity"]["space"] == space
        assert result["capacity"]["supports"]["all"]["source"][
            "excitation"
        ] == pytest.approx(float(out["sadl_supply"]), rel=1e-5, abs=1e-7)
