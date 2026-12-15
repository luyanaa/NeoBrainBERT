"""Focused analytical tests for grouped SADL/JEPA gradient diagnostics."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import sadl_gradients as diagnostics


def _named_scalars(coefficients):
    entries = []
    losses = {}
    for name, (a, b) in coefficients.items():
        parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        entries.append((name, parameter))
        losses[name] = (parameter, a, b)
    return entries, losses


def _python_expected(group_names, losses, jepa_weight, sadl_weight):
    jepa_sq = 0.0
    sadl_sq = 0.0
    dot = 0.0
    for name in group_names:
        if name not in losses:
            continue
        _, a, b = losses[name]
        j = jepa_weight * a
        s = sadl_weight * b
        jepa_sq += j * j
        sadl_sq += s * s
        dot += j * s
    jepa_norm = math.sqrt(jepa_sq)
    sadl_norm = math.sqrt(sadl_sq)
    ratio = sadl_norm / jepa_norm if jepa_norm > 0.0 else None
    cosine = (
        dot / (jepa_norm * sadl_norm)
        if jepa_norm > 0.0 and sadl_norm > 0.0
        else None
    )
    return jepa_norm, sadl_norm, ratio, cosine


def test_gradient_groups_analytic_group_geometry_and_single_backward_pair(
    monkeypatch,
):
    coefficients = {
        "trunk.mask_token": (1.0, 2.0),
        "trunk.stem.a": (2.0, 0.5),
        "trunk.stem.b": (-1.0, 3.0),
        "trunk.encoder.layers.0.a": (3.0, -2.0),
        "trunk.encoder.layers.0.b": (4.0, 1.0),
        "trunk.encoder.layers.1.a": (-2.0, 4.0),
        "trunk.encoder.layers.1.b": (1.0, 0.0),
        "trunk.encoder.layers.2.a": (1.0, -3.0),
        "trunk.encoder.layers.2.b": (0.5, 2.0),
    }
    entries, losses = _named_scalars(coefficients)
    # An unused layer-2 parameter exercises allow_unused=True without adding
    # any gradient contribution.
    entries.append(
        (
            "trunk.encoder.layers.2.unused",
            torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32)),
        )
    )
    jepa_loss = sum(a * parameter for parameter, a, _ in losses.values())
    sadl_loss = sum(b * parameter for parameter, _, b in losses.values())
    jepa_weight = 2.0
    sadl_weight = 3.0

    sentinels = {
        name: torch.full_like(parameter, 9.0) for name, parameter in entries
    }
    for name, parameter in entries:
        parameter.grad = sentinels[name]

    calls = []
    original_grad = torch.autograd.grad

    def tracked_grad(outputs, inputs, **kwargs):
        calls.append(kwargs)
        return original_grad(outputs, inputs, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", tracked_grad)
    torch.manual_seed(1234)
    rng_state = torch.get_rng_state()

    result = diagnostics.gradient_groups(
        jepa_loss, sadl_loss, jepa_weight, sadl_weight, entries
    )

    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["retain_graph"] is True
        assert kwargs["allow_unused"] is True
    assert torch.equal(rng_state, torch.get_rng_state())
    for name, parameter in entries:
        assert parameter.grad is sentinels[name]
        assert torch.equal(parameter.grad, sentinels[name])

    assert list(result) == list(diagnostics.GROUPS)
    membership = {
        "shared": set(coefficients),
        "stem": {"trunk.stem.a", "trunk.stem.b"},
        "early": {
            "trunk.encoder.layers.0.a",
            "trunk.encoder.layers.0.b",
            "trunk.encoder.layers.1.a",
            "trunk.encoder.layers.1.b",
        },
        "middle": {
            "trunk.encoder.layers.2.a",
            "trunk.encoder.layers.2.b",
        },
        "layer_0": {
            "trunk.encoder.layers.0.a",
            "trunk.encoder.layers.0.b",
        },
        "layer_1": {
            "trunk.encoder.layers.1.a",
            "trunk.encoder.layers.1.b",
        },
        "layer_2": {
            "trunk.encoder.layers.2.a",
            "trunk.encoder.layers.2.b",
        },
    }
    for group, names in membership.items():
        jepa_norm, sadl_norm, ratio, cosine = _python_expected(
            names, losses, jepa_weight, sadl_weight
        )
        stats = result[group]
        assert stats["jepa_grad_norm"] == pytest.approx(
            jepa_norm, rel=1e-6, abs=1e-6
        )
        assert stats["sadl_grad_norm"] == pytest.approx(
            sadl_norm, rel=1e-6, abs=1e-6
        )
        assert stats["ratio"] == pytest.approx(ratio, rel=1e-6, abs=1e-6)
        assert stats["cosine"] == pytest.approx(cosine, rel=1e-6, abs=1e-6)

    # The mask token belongs to shared but not to any layer/stem subgroup.
    stem_only = _python_expected(
        membership["stem"], losses, jepa_weight, sadl_weight
    )
    assert result["shared"]["jepa_grad_norm"] > result["stem"][
        "jepa_grad_norm"
    ]
    assert stem_only[0] == pytest.approx(
        result["stem"]["jepa_grad_norm"], rel=1e-6
    )
    middle_only = _python_expected(
        membership["layer_2"], losses, jepa_weight, sadl_weight
    )
    assert result["middle"]["jepa_grad_norm"] == pytest.approx(
        middle_only[0], rel=1e-6
    )
    json.dumps(result)
    summary = diagnostics.summarize_groups(
        [{"step": 7, "sadl_weight": sadl_weight, "groups": result}]
    )
    assert summary["shared"]["active_count"] == 1
    assert summary["shared"]["active_median_ratio"] == pytest.approx(
        result["shared"]["ratio"], rel=1e-6
    )
    assert summary["shared"]["median_cosine"] == pytest.approx(
        result["shared"]["cosine"], rel=1e-6
    )


def test_zero_sadl_weight_and_constant_loss_give_zero_norm_and_ratio():
    entries = [
        ("trunk.stem.weight", torch.nn.Parameter(torch.tensor(1.0))),
        (
            "trunk.encoder.layers.0.weight",
            torch.nn.Parameter(torch.tensor(1.0)),
        ),
        (
            "trunk.encoder.layers.2.weight",
            torch.nn.Parameter(torch.tensor(1.0)),
        ),
    ]
    parameter_map = dict(entries)
    jepa_loss = (
        2.0 * parameter_map["trunk.stem.weight"]
        - 3.0 * parameter_map["trunk.encoder.layers.0.weight"]
        + 1.0 * parameter_map["trunk.encoder.layers.2.weight"]
    )
    differentiable_sadl = (
        parameter_map["trunk.stem.weight"]
        + 4.0 * parameter_map["trunk.encoder.layers.0.weight"]
    )

    baseline = diagnostics.gradient_groups(
        jepa_loss, differentiable_sadl, 1.5, 0.0, entries
    )
    constant = diagnostics.gradient_groups(
        jepa_loss, torch.tensor(0.25), 1.5, 0.4, entries
    )
    disconnected = diagnostics.gradient_groups(
        jepa_loss,
        torch.tensor(0.25, requires_grad=True),
        1.5,
        0.4,
        entries,
    )

    for group in ("shared", "stem", "layer_0", "layer_2"):
        for result in (baseline, constant, disconnected):
            stats = result[group]
            assert stats["jepa_grad_norm"] > 0.0
            assert stats["sadl_grad_norm"] == 0.0
            assert stats["ratio"] == 0.0
            assert stats["cosine"] is None
        for result in (constant, disconnected):
            assert result[group]["jepa_grad_norm"] == pytest.approx(
                baseline[group]["jepa_grad_norm"], rel=1e-6
            )
    # A layer with no parameters has zero norms but no defined ratio/cosine.
    empty = diagnostics.gradient_groups(
        jepa_loss, differentiable_sadl, 1.5, 0.2, entries[:1]
    )
    for group in ("early", "middle", "layer_0", "layer_1", "layer_2"):
        stats = empty[group]
        assert stats["jepa_grad_norm"] == 0.0
        assert stats["sadl_grad_norm"] == 0.0
        assert stats["ratio"] is None
        assert stats["cosine"] is None

    # Undefined JEPA norm also yields a null ratio and cosine, not zeros.
    constant_jepa = diagnostics.gradient_groups(
        torch.tensor(1.0), differentiable_sadl, 1.5, 0.2, entries
    )
    assert constant_jepa["shared"]["jepa_grad_norm"] == 0.0
    assert constant_jepa["shared"]["sadl_grad_norm"] > 0.0
    assert constant_jepa["shared"]["ratio"] is None
    assert constant_jepa["shared"]["cosine"] is None


def test_fp32_reduction_avoids_half_precision_overflow_and_ignores_autocast():
    half_parameter = torch.nn.Parameter(
        torch.tensor(100.0, dtype=torch.float16)
    )
    entries = [("trunk.encoder.layers.1.weight", half_parameter)]
    # Gradients are +/-300 in fp16, whose square overflows fp16 but not fp32.
    jepa_loss = half_parameter * 300.0
    sadl_loss = half_parameter * -200.0
    result = diagnostics.gradient_groups(
        jepa_loss, sadl_loss, 1.0, 1.0, entries
    )
    layer = result["layer_1"]
    assert layer["jepa_grad_norm"] == pytest.approx(300.0, rel=1e-4)
    assert layer["sadl_grad_norm"] == pytest.approx(200.0, rel=1e-4)
    assert layer["ratio"] == pytest.approx(2.0 / 3.0, rel=1e-4)
    assert layer["cosine"] == pytest.approx(-1.0, rel=1e-4)

    fp32_parameter = torch.nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
    fp32_entries = [("trunk.encoder.layers.0.weight", fp32_parameter)]
    fp32_jepa = fp32_parameter * 4.0
    fp32_sadl = fp32_parameter * 3.0
    expected = diagnostics.gradient_groups(
        fp32_jepa, fp32_sadl, 1.0, 1.0, fp32_entries
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        under_autocast = diagnostics.gradient_groups(
            fp32_jepa, fp32_sadl, 1.0, 1.0, fp32_entries
        )
    assert under_autocast == expected


def test_summarize_groups_counts_active_weighted_zero_and_inactive():
    def entry(sadl_norm, ratio, cosine):
        return {
            "jepa_grad_norm": 1.0,
            "sadl_grad_norm": sadl_norm,
            "ratio": ratio,
            "cosine": cosine,
        }

    shared_entries = [
        entry(0.0, 0.0, None),  # weighted zero
        entry(0.0, 0.0, None),  # positive weight but inactive
        entry(1.0, 1.0, -0.5),
        entry(1.0, 2.0, -0.3),  # strict boundary: not strong negative
        entry(1.0, 3.0, -0.2),
        entry(1.0, 4.0, 0.1),
    ]
    weights = [0.0, 0.01, 0.01, 0.01, 0.01, 0.01]
    measurements = []
    for step, weight, active_entry in zip(
        range(0, 60, 10), weights, shared_entries
    ):
        groups = {
            group: dict(active_entry) for group in diagnostics.GROUPS
        }
        if step >= 20:
            # Layer 2 remains inactive while shared is active.
            groups["layer_2"] = entry(0.0, 0.0, None)
        measurements.append(
            {
                "step": step,
                "sadl_weight": weight,
                "groups": groups,
            }
        )

    summary = diagnostics.summarize_groups(measurements)
    assert list(summary) == list(diagnostics.GROUPS)
    shared = summary["shared"]
    assert shared["count"] == 6
    assert shared["weighted_zero_count"] == 1
    assert shared["inactive_count"] == 1
    assert shared["active_count"] == 4
    assert shared["valid_ratio_count"] == 4
    assert shared["valid_cosine_count"] == 4
    assert shared["active_median_ratio"] == pytest.approx(2.5)
    assert shared["p95_ratio"] == pytest.approx(3.85)
    assert shared["median_cosine"] == pytest.approx(-0.25)
    assert shared["negative_fraction"] == pytest.approx(0.75)
    assert shared["strong_negative_fraction"] == pytest.approx(0.25)

    layer_2 = summary["layer_2"]
    assert layer_2["count"] == 6
    assert layer_2["weighted_zero_count"] == 1
    assert layer_2["inactive_count"] == 5
    assert layer_2["active_count"] == 0
    assert layer_2["valid_ratio_count"] == 0
    assert layer_2["valid_cosine_count"] == 0
    assert layer_2["active_median_ratio"] is None
    assert layer_2["p95_ratio"] is None
    assert layer_2["median_cosine"] is None
    assert layer_2["negative_fraction"] is None
    assert layer_2["strong_negative_fraction"] is None
    json.dumps(summary)


def test_summarize_groups_empty_and_undefined_statistics_are_null():
    empty = diagnostics.summarize_groups([])
    for group in diagnostics.GROUPS:
        stats = empty[group]
        assert stats["count"] == 0
        assert stats["active_count"] == 0
        assert stats["inactive_count"] == 0
        assert stats["weighted_zero_count"] == 0
        assert stats["active_median_ratio"] is None
        assert stats["p95_ratio"] is None
        assert stats["median_cosine"] is None
        assert stats["negative_fraction"] is None
        assert stats["strong_negative_fraction"] is None

    measurements = [
        {
            "step": 1,
            "sadl_weight": 0.01,
            "groups": {
                group: {
                    "jepa_grad_norm": 0.0,
                    "sadl_grad_norm": 0.5,
                    "ratio": None,
                    "cosine": None,
                }
                for group in diagnostics.GROUPS
            },
        }
    ]
    summary = diagnostics.summarize_groups(measurements)
    shared = summary["shared"]
    assert shared["active_count"] == 1
    assert shared["inactive_count"] == 0
    assert shared["valid_ratio_count"] == 0
    assert shared["valid_cosine_count"] == 0
    assert shared["active_median_ratio"] is None
    assert shared["p95_ratio"] is None
    assert shared["median_cosine"] is None
    assert shared["negative_fraction"] is None
    assert shared["strong_negative_fraction"] is None
