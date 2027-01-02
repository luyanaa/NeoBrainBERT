"""Unit tests for v0.3 context-grouped JEPA & empirical reachability diagnostic."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.heads import LatentPredictor
from neobert.eeg.scout_model import build_scout_trunk
from scripts.v0_3_5m.eval_context_reachability_diag import (
    compute_static_reach_and_dist,
    evaluate_context_reachability,
    evaluate_empirical_reachability,
)


def _tiny_model(layout: str, *, hidden: int = 32, heads: int = 2, kernel: int = 7) -> nn.Module:
    cfg = {
        "model_type": "neobert_scout",
        "hidden_size": hidden,
        "num_hidden_layers": len(layout),
        "num_attention_heads": heads,
        "intermediate_size": hidden * 2,
        "patch_len": 16,
        "stem_type": "hybrid",
        "patch_norm": False,
        "rope_min_wavelength": 0.25,
        "rope_max_wavelength": 32.0,
        "dropout": 0.0,
        "qk_norm": True,
        "layer_scale_init": 0.1,
        "fix_init_weight": True,
        "drop_path_rate": 0.0,
        "layer_types": list(layout),
        "conv_kernel": 0,
        "temporal_conv_kernel": kernel,
        "temporal_conv_width": hidden * 2,
        "convnext_hidden_size": hidden * 2,
        "use_spd": False,
        "use_legendre": False,
        "use_query_unification": False,
        "num_register_tokens": 0,
        "optimization": {
            "sparse_stem": False,
            "sparse_spatial_attention": False,
            "sparse_temporal_attention": False,
            "fused_swiglu": False,
            "native_rmsnorm": False,
        },
    }
    return build_scout_trunk(cfg)


def test_static_reach_and_temporal_distances() -> None:
    valid = torch.ones((2, 12, 4), dtype=torch.bool)
    mask = torch.zeros_like(valid)
    # Batch 0: mask contiguous span t=0..8 across all channels -> visible t=9,10,11.
    # For kernel=7 (radius=3): t=6,7,8 reachable (dist=3,2,1); t=0..5 unreachable (dist=9..4).
    mask[0, :9, :] = True
    # Batch 1: mask all times across all channels -> dist_inf (-1) everywhere.
    mask[1, :, :] = True

    reach_a2, dist = compute_static_reach_and_dist(valid, mask, "xsxsxs", kernel_size=7, depths=(1, 3, 6))
    for d in (1, 3, 6):
        assert bool(reach_a2[d][0, 6:9, :].all())
        assert not bool(reach_a2[d][0, :6, :].any())
        assert not bool(reach_a2[d][1, :, :].any())
    assert int(dist[0, 8, 0].item()) == 1
    assert int(dist[0, 7, 0].item()) == 2
    assert int(dist[0, 6, 0].item()) == 3
    assert int(dist[0, 5, 0].item()) == 4
    assert int(dist[1, 0, 0].item()) == -1

    # Hybrid xsxsts: depth 1 & 3 are local-only, depth 6 (after t at slot 4) reaches batch 0 fully.
    reach_a3, _ = compute_static_reach_and_dist(valid, mask, "xsxsts", kernel_size=7, depths=(1, 3, 6))
    assert not bool(reach_a3[3][0, :6, :].any())
    assert bool(reach_a3[6][0, :, :].all())
    assert not bool(reach_a3[6][1, :, :].any())  # still zero visible keys in batch 1


@pytest.mark.parametrize(
    ("layout", "expect_unreach_zero_depths", "expect_unreach_nonzero_depths"),
    [
        ("tststs", (), ()),
        ("cscscs", (1, 3, 6), ()),
        ("xsxsxs", (1, 3, 6), ()),
        ("xsxsts", (1, 3), (6,)),
    ],
)
def test_empirical_reachability_matches_static_support(
    layout: str,
    expect_unreach_zero_depths: tuple[int, ...],
    expect_unreach_nonzero_depths: tuple[int, ...],
) -> None:
    torch.manual_seed(42)
    model = _tiny_model(layout, hidden=32, heads=2, kernel=7)
    batches = [
        {
            "patches": torch.randn(4, 30, 6, 16),
            "coords": torch.randn(4, 30, 6, 4),
            "valid": torch.ones(4, 30, 6, dtype=torch.bool),
        }
    ]
    res = evaluate_empirical_reachability(
        model, batches, layer_types=layout, kernel_size=7, depths=(1, 3, 6),
        panels=("M_train_span345",), eps=1e-2, device=torch.device("cpu"),
    )
    dd = res["panels"]["M_train_span345"]["depths"]
    for d in expect_unreach_zero_depths:
        info = dd[str(d)]
        assert info["unreachable_perturbation"]["n"] > 0
        assert info["reachable_perturbation"]["mean"] > 0.0
        assert info["unreachable_perturbation"]["max"] <= 5e-3 * info["reachable_perturbation"]["mean"]
        assert info["unreachable_max_abs_grad_on_visible_keys"] == 0.0
    for d in expect_unreach_nonzero_depths:
        info = dd[str(d)]
        assert info["unreachable_perturbation"]["n"] == 0
        assert info["reachable_perturbation"]["mean"] > 0.0
    if layout == "tststs":
        for d in (1, 3, 6):
            assert dd[str(d)]["unreachable_perturbation"]["n"] == 0
            assert dd[str(d)]["reachable_perturbation"]["mean"] > 0.0


@pytest.mark.parametrize(
    ("layout", "expect_unreach_zero_depths"),
    [
        ("cscscs", (1, 3, 6)),
        ("xsxsxs", (1, 3, 6)),
        ("xsxsts", (1, 3)),
    ],
)
def test_empirical_reachability_exact_zero_fp64(
    layout: str,
    expect_unreach_zero_depths: tuple[int, ...],
) -> None:
    torch.manual_seed(42)
    model = _tiny_model(layout, hidden=32, heads=2, kernel=7)
    batches = [
        {
            "patches": torch.randn(4, 30, 6, 16),
            "coords": torch.randn(4, 30, 6, 4),
            "valid": torch.ones(4, 30, 6, dtype=torch.bool),
        }
    ]
    res = evaluate_empirical_reachability(
        model, batches, layer_types=layout, kernel_size=7, depths=(1, 3, 6),
        panels=("M_train_span345",), eps=1e-2, dtype=torch.float64, device=torch.device("cpu"),
    )
    dd = res["panels"]["M_train_span345"]["depths"]
    for d in expect_unreach_zero_depths:
        info = dd[str(d)]
        assert info["unreachable_perturbation"]["n"] > 0
        assert info["unreachable_perturbation"]["max"] == 0.0
        assert info["unreachable_max_abs_grad_on_visible_keys"] == 0.0
        assert info["reachable_perturbation"]["mean"] > 0.0


def test_full_context_reachability_schema() -> None:
    torch.manual_seed(7)
    layout = "xsxsxs"
    student = _tiny_model(layout, hidden=32, heads=2, kernel=7)
    teacher = _tiny_model(layout, hidden=32, heads=2, kernel=7)
    preds = nn.ModuleList(LatentPredictor(32, 16) for _ in (1, 3, 6))
    batches = [
        {
            "patches": torch.randn(2, 24, 4, 16),
            "coords": torch.randn(2, 24, 4, 4),
            "valid": torch.ones(2, 24, 4, dtype=torch.bool),
        }
    ]
    out = evaluate_context_reachability(
        student, teacher, preds, batches, layer_types=layout, kernel_size=7,
        depths=(1, 3, 6), hidden_size=32, panels=("J1", "M_train_span345"),
        device=torch.device("cpu"), use_bf16=False, empirical_batches=1,
    )
    assert set(out["panels"].keys()) == {"J1", "M_train_span345"}
    m = out["panels"]["M_train_span345"]["depths"]["6"]
    assert m["all"]["count"] == m["reachable"]["count"] + m["unreachable"]["count"]
    assert m["all"]["smooth_l1"] is not None
    assert out["empirical_verification"] is not None
