"""Metric-level edge tests for neobert.eeg.scout_context (synthetic, CPU only)."""

from __future__ import annotations

import json

import pytest
import torch

from neobert.eeg.scout_context import boundary_norm_report, context_report

_METRICS = (
    "zero_visible_neighbor_fraction",
    "visible_neighbors_mean",
    "visible_neighbors_p05",
    "visible_neighbors_by_mask_mode",
    "target_context_reachability",
)
_NEIGHBORS = _METRICS[:4]


def _grid(times, channels, batch=1):
    return torch.ones(batch, times, channels, dtype=torch.bool), torch.zeros(
        batch, times, channels, dtype=torch.bool
    )


def test_local_long_hole_counts_and_predictor_out_of_range():
    valid, mask = _grid(13, 1)
    mask[0, 3:11] = True  # 8-token hole, radius 3

    report = context_report(valid, mask, None, "c", depths=(3, 7, 12))

    assert set(report) == {"encoder", "predictor"}
    row = report["encoder"][0]
    assert (row["kind"], row["state_index"], row["layer_type"], row["n_targets"]) == (
        "encoder", 0, "c", 8
    )
    assert row["zero_visible_neighbor_fraction"] == pytest.approx(0.25)
    assert row["visible_neighbors_mean"] == pytest.approx(11 / 8)
    assert row["visible_neighbors_p05"] == pytest.approx(0.0)
    assert row["target_context_reachability"] == pytest.approx(0.75)
    assert set(row["visible_neighbors_by_mask_mode"]) == {"orig"}

    assert set(report["predictor"]) == {"3", "7", "12"}
    for tap in ("3", "7", "12"):
        entry = report["predictor"][tap]
        assert entry["source"] == "out_of_range"
        assert entry["block"] is None
        assert entry["n_targets"] == 8
        assert all(entry[key] is None for key in _METRICS[:3] + (_METRICS[4],))
        assert entry["visible_neighbors_by_mask_mode"] == {}
    json.dumps(report)


def test_spatial_global_direct_counts_and_no_masked_relay():
    valid, mask = _grid(2, 4)
    mask[0, 0, 0] = True
    spatial = context_report(valid, mask, None, "s")["encoder"][0]
    assert spatial["visible_neighbors_mean"] == 3.0
    assert spatial["target_context_reachability"] == 1.0

    # Channel 0 masked from t=2; channel 1 stays visible.  Block 1 is the
    # direct local count, block 2 is the direct spatial count (not a sum).
    valid, mask = _grid(8, 2)
    mask[0, 2:, 0] = True
    report = context_report(valid, mask, None, "cs")
    assert report["encoder"][0]["visible_neighbors_mean"] == pytest.approx(5 / 6)
    assert report["encoder"][0]["target_context_reachability"] == 0.5
    assert report["encoder"][1]["visible_neighbors_mean"] == 1.0
    assert report["encoder"][1]["target_context_reachability"] == 1.0

    # Two repeated local blocks must not inflate the direct count; support is
    # still blocked because masked positions never transmit.
    valid, mask = _grid(5, 1)
    mask[0, 1:4, 0] = True  # keys only at t=0 and t=4
    jepa = torch.zeros_like(mask)
    jepa[0, 2:4, 0] = True  # t=3 reachable, t=2 must not relay through t=3
    relay = context_report(valid, mask, jepa, "cx", kernel_size=3)
    assert [row["visible_neighbors_mean"] for row in relay["encoder"]] == [.5, .5]
    assert [row["target_context_reachability"] for row in relay["encoder"]] == [.5, .5]
    mixed = context_report(valid, mask, jepa, "xsxsts" * 2, kernel_size=3)
    taps = mixed["predictor"]
    assert [taps[t]["target_context_reachability"] for t in ("3", "7", "12")] == [.5, 1., 1.]
    # After the first global layer the residual can carry global context
    # even though the next local mixer still has an empty neighborhood.
    assert taps["7"]["zero_visible_neighbor_fraction"] == .5


def test_predictor_uses_last_temporal_layer_and_true_state_indices():
    valid, mask = _grid(3, 2)
    mask[0, 0, 0] = True
    report = context_report(valid, mask, None, "ts" * 6, depths=(3, 7, 12))

    assert len(report["encoder"]) == 12
    assert [row["visible_neighbors_mean"] for row in report["encoder"]] == [2.0, 1.0] * 6
    taps = report["predictor"]
    expected = {"3": (4, 2, 3), "7": (8, 6, 7), "12": (12, 10, 11)}
    for tap, (block, source, depth) in expected.items():
        entry = taps[tap]
        assert entry["block"] == block
        expected_source = "final_norm" if tap == "12" else "block_output"
        assert entry["source"] == expected_source
        assert entry["count_source_state_index"] == source
        assert entry["count_source_layer_type"] == "t"
        assert entry["predictor_added_neighbors"] == 0
        for key in _NEIGHBORS:
            assert entry[key] == report["encoder"][source][key]
        assert entry["target_context_reachability"] == report["encoder"][depth][
            "target_context_reachability"
        ]

    short = context_report(valid, mask, None, "cs" * 3)
    assert short["predictor"]["3"]["block"] == 4
    assert short["predictor"]["3"]["count_source_state_index"] == 2
    assert short["predictor"]["3"]["count_source_layer_type"] == "c"
    assert short["predictor"]["7"]["source"] == "out_of_range"
    assert short["predictor"]["7"]["count_source_state_index"] is None

    spatial_only = context_report(valid, mask, None, "ss", depths=(0,))
    assert spatial_only["predictor"]["0"]["count_source_state_index"] is None
    assert spatial_only["predictor"]["0"]["visible_neighbors_mean"] is None
    assert spatial_only["predictor"]["0"]["target_context_reachability"] == 1.0
    json.dumps(report)


def test_mask_modes_counts_and_empty_contexts():
    batch, times, channels = 3, 3, 2
    valid = torch.ones(batch, times, channels, dtype=torch.bool)
    mask = torch.zeros(batch, times, channels, dtype=torch.bool)
    mask[0, 0, 0] = True  # orig: one target with local context
    mask[1, :, :] = True  # guard: all masked -> empty context
    mask[2, 0, 0] = True  # long: masked but not supervised
    jepa = mask.clone()
    jepa[2] = False
    jepa[0, 2, 1] = True  # unmasked token never becomes a target

    report = context_report(
        valid, mask, jepa, "c", mask_modes=torch.tensor([0, 1, 2], dtype=torch.long)
    )
    row = report["encoder"][0]
    assert row["n_targets"] == 7
    assert row["visible_neighbors_mean"] == pytest.approx(2 / 7)
    assert row["zero_visible_neighbor_fraction"] == pytest.approx(6 / 7)
    assert row["target_context_reachability"] == pytest.approx(1 / 7)
    by_mode = row["visible_neighbors_by_mask_mode"]
    assert set(by_mode) == {"orig", "guard"}
    assert by_mode["orig"]["visible_neighbors_mean"] == 2.0
    assert by_mode["orig"]["zero_visible_neighbor_fraction"] == 0.0
    assert by_mode["guard"]["visible_neighbors_mean"] == 0.0
    assert by_mode["guard"]["zero_visible_neighbor_fraction"] == 1.0
    assert set(by_mode["orig"]) == {
        "zero_visible_neighbor_fraction",
        "visible_neighbors_mean",
        "visible_neighbors_p05",
    }

    plain = context_report(valid, mask, jepa, "c")["encoder"][0]
    assert set(plain["visible_neighbors_by_mask_mode"]) == {"orig"}
    assert plain["visible_neighbors_by_mask_mode"]["orig"]["visible_neighbors_mean"] == pytest.approx(2 / 7)

    empty = context_report(torch.zeros(1, 2, 2, dtype=torch.bool),
                           torch.zeros(1, 2, 2, dtype=torch.bool), None, "s")["encoder"][0]
    assert empty["n_targets"] == 0
    assert all(empty[key] is None for key in _METRICS[:3] + (_METRICS[4],))
    assert empty["visible_neighbors_by_mask_mode"] == {}
    json.dumps(report)


def test_boundary_norm_first_last_vs_inside_per_channel():
    valid = torch.ones(1, 3, 2, dtype=torch.bool)
    valid[0, 1, 0] = False  # padding hole inside channel 0
    values = torch.arange(1, 4, dtype=torch.float64).view(1, 3, 1, 1).expand(1, 3, 2, 2)
    states = (values.reshape(1, 6, 2).clone(), 2 * values.reshape(1, 6, 2))

    records = boundary_norm_report(states, valid)

    assert [record["state_index"] for record in records] == [0, 1]
    assert [record["is_terminal"] for record in records] == [False, True]
    assert records[0]["n_valid"] == 5
    assert records[0]["first_time_rms"] == pytest.approx(1.0)
    assert records[0]["last_time_rms"] == pytest.approx(3.0)
    assert records[0]["inside_rms"] == pytest.approx(2.0)  # only channel 1 at t=1
    per_channel = records[0]["per_channel"]
    assert [entry["channel"] for entry in per_channel] == [0, 1]
    assert per_channel[0]["inside_rms"] is None  # the only inside slot is a hole
    assert per_channel[1]["inside_rms"] == pytest.approx(2.0)
    assert records[1]["first_time_rms"] == pytest.approx(2.0)
    assert records[1]["last_time_rms"] == pytest.approx(6.0)
    assert records[1]["inside_rms"] == pytest.approx(4.0)
    values = values.clone()
    values[:, :, 1] *= 2
    values[~valid] = float("nan")
    rows = boundary_norm_report([values.flatten(1, 2)], valid)[0]["per_channel"]
    assert [r["first_time_rms"] for r in rows] == pytest.approx([1., 2.])
    assert [r["last_time_rms"] for r in rows] == pytest.approx([3., 6.])

    empty = boundary_norm_report((torch.zeros(1, 0, 3),), torch.zeros(1, 0, 2, dtype=torch.bool))
    assert empty[0]["n_valid"] == 0
    assert empty[0]["inside_rms"] is None and empty[0]["per_channel"] == []
    json.dumps(records)

    with pytest.raises(ValueError):
        boundary_norm_report((torch.zeros(1, 5, 2),), valid)
    with pytest.raises(TypeError):
        boundary_norm_report(states, torch.ones(1, 3, 2))


def test_invalid_and_masked_padding_inputs():
    valid, mask = _grid(3, 2)
    padded = valid.clone()
    padded[0, 0, 0] = False
    masked_padding = mask.clone()
    masked_padding[0, 0, 0] = True  # excluded by intersection, not an error
    masked_padding[0, 0, 1] = True
    assert context_report(padded, masked_padding, None, "c")["encoder"][0]["n_targets"] == 1

    with pytest.raises(TypeError):
        context_report(valid.to(torch.int64), mask, None, "c")
    with pytest.raises(ValueError):
        context_report(valid, mask, None, "z")
    with pytest.raises(ValueError):
        context_report(valid, mask, None, "c", kernel_size=4)
    with pytest.raises(ValueError):
        context_report(valid, mask, None, "c", depths=(-1,))
    with pytest.raises(TypeError):
        context_report(valid, mask, None, "c", depths=(1.5,))
    with pytest.raises(ValueError):
        context_report(valid, mask, torch.zeros(2, 2, dtype=torch.bool), "c")
    with pytest.raises(ValueError):
        context_report(valid, mask, None, "c", mask_modes=torch.tensor([0, 3]))
    with pytest.raises(TypeError):
        context_report(valid, mask, None, "c", mask_modes=torch.tensor([0.0, 1.0]))
