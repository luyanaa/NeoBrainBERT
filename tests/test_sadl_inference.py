"""Paired statistics for the SADL inference report."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_inference():
    spec = importlib.util.spec_from_file_location(
        "sadl_inference", ROOT / "scripts" / "sadl_inference.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


inference = _load_inference()


def _row(
    mid_ba,
    last_ba,
    *,
    mid_metrics=None,
    last_metrics=None,
    transmission=None,
    n0=10,
    n1=10,
):
    mid = {metric: 0.5 for metric in inference.CAPACITY_METRICS}
    last = {metric: 0.5 for metric in inference.CAPACITY_METRICS}
    mid.update(mid_metrics or {})
    last.update(last_metrics or {})
    return {
        "probe_ba": {"mid": mid_ba, "last": last_ba},
        "trial_counts": {"n0": n0, "n1": n1},
        "capacity": {
            "mid": mid,
            "last": last,
            "transmission_mid_to_last": transmission,
        },
    }


def _arm(mi, rest=None):
    datasets = {"mi": {"per_subject": mi}}
    if rest is not None:
        datasets["rest"] = {"per_subject": rest}
    return {"datasets": datasets}


def _subject(result, hypothesis_id):
    for row in result["primary_hypotheses"]:
        if row["id"] == hypothesis_id:
            return row
    raise AssertionError(f"missing hypothesis {hypothesis_id}")


def test_primary_hypotheses_are_significant_and_json_is_strict():
    count = 12
    mi = {}
    rest = {}
    for subject in range(1, count + 1):
        frac = (subject - 1) / (count - 1)
        mi[subject] = _row(
            0.3 + 0.02 * subject,
            0.4 + 0.03 * subject,
            mid_metrics={
                "cap_exc_last": frac,
                "cap_energy_temporal": frac,
                "cap_energy_spatial": frac,
            },
            transmission=frac,
        )
        rest[subject] = _row(
            0.3 + 0.02 * subject,
            0.6 + 0.01 * subject,
            last_metrics={"cap_exc_temporal": frac},
            transmission=frac,
        )

    result = inference.analyze({"A7": _arm(mi, rest)}, resamples=400)

    # Strict JSON: no NaN/Infinity may leak into the report.
    encoded = json.dumps(result, allow_nan=False)
    assert json.loads(encoded) == result
    assert "not confirmatory" in result["caveats"]["overlapping_oof"]
    assert "Overlapping OOF" in result["caveats"]["overlapping_oof"]
    assert result["paired"] is None
    assert len(result["primary_hypotheses"]) == 5
    assert result["primary_hypotheses"][4]["metric"] == "transmission_mid_to_last"
    assert set(inference.CAPACITY_METRICS) == {
        "cap_exc_last",
        "cap_energy_temporal",
        "cap_energy_spatial",
        "cap_exc_temporal",
        "cap_exc_spatial",
        "cap_exc_temporal_relative",
        "cap_pooled",
        "cap_lateralized",
        "cap_lr_difference",
        "cap_pool_transmission",
    }
    assert result["metrics"] == list(inference.CAPACITY_METRICS)

    for hypothesis_id in (
        "mi_mid_cap_exc_last",
        "mi_mid_cap_energy_temporal",
        "mi_mid_cap_energy_spatial",
        "rest_last_cap_exc_temporal",
        "mi_transmission_mid_to_last",
    ):
        row = _subject(result["arms"]["A7"], hypothesis_id)
        assert row["role"] == "primary"
        assert row["status"] == "ok"
        assert row["n"] == count
        assert row["rho"] == pytest.approx(1.0)
        assert row["ci95"] == pytest.approx([1.0, 1.0])
        assert row["p_perm"] <= 0.01
        assert row["p_perm"] <= row["p_holm"] <= 1.0
        assert row["significant_holm"] is True
        assert row["loo"]["complete"] is True
        assert row["loo"]["sign_stable"] is True

    exploratory = result["arms"]["A7"]["datasets"]["mi"]["exploratory_correlations"]
    transmission = [
        row for row in exploratory if row["metric"] == "transmission_mid_to_last"
    ]
    assert {row["probe_source"] for row in transmission} == {"mid", "last"}
    assert all(row["role"] == "exploratory" for row in transmission)
    assert all("p_holm" not in row for row in exploratory)


def test_subject_alignment_and_trial_count_verification():
    a7_mi = {
        1: _row(0.4, 0.5, mid_metrics={"cap_exc_last": None}),
        2: _row(0.5, 0.6, mid_metrics={"cap_exc_last": 0.4}, n0=0, n1=10),
        3: _row(0.6, 0.7, mid_metrics={"cap_exc_last": 0.6}, n0=10, n1=10),
        4: _row(None, 0.8, mid_metrics={"cap_exc_last": 0.8}),
    }
    a11_mi = {
        3: _row(0.6, 0.7, mid_metrics={"cap_exc_last": 0.6}, n0=9, n1=11),
        4: _row(0.7, 0.8, mid_metrics={"cap_exc_last": 0.7}, n0=10, n1=10),
        5: _row(0.8, 0.9, mid_metrics={"cap_exc_last": 0.8}),
        6: _row(0.9, 1.0, mid_metrics={"cap_exc_last": 0.9}),
    }
    result = inference.analyze(
        {"A7": _arm(a7_mi), "A11": _arm(a11_mi)}, resamples=100
    )

    arm_row = _subject(result["arms"]["A7"], "mi_mid_cap_exc_last")
    assert (arm_row["n_metric"], arm_row["n_probe"], arm_row["n"]) == (3, 2, 1)
    assert arm_row["status"] == "insufficient_n"
    assert arm_row["rho"] is None and arm_row["p_perm"] is None
    assert arm_row["ci95"] is None and arm_row["loo"] is None
    assert arm_row["p_holm"] is None
    assert arm_row["significant_holm"] is False

    counts = result["arms"]["A7"]["datasets"]["mi"]["counts"]
    assert result["arms"]["A7"]["datasets"]["mi"]["n_subjects"] == 4
    assert counts["with_trial_counts"] == 4
    assert counts["single_class_subjects"] == [2]
    assert counts["probe_valid"]["mid"] == 2
    assert counts["probe_valid"]["last"] == 3
    assert counts["probe_valid"]["last_minus_mid"] == 2
    assert counts["probe_missing_despite_both_classes"] == [4]
    assert counts["probe_present_without_both_classes"] == [2]

    pair = result["paired"]["datasets"]["mi"]
    assert pair["n_subjects_A7"] == 4
    assert pair["n_subjects_A11"] == 4
    assert pair["n_paired_subjects"] == 2
    assert pair["only_A7"] == [1, 2]
    assert pair["only_A11"] == [5, 6]
    assert pair["trial_count_mismatches"] == [3]
    assert pair["trial_counts_checked"] == 2
    assert pair["trial_counts_verified"] is False

    paired_row = _subject(result["paired"], "mi_mid_cap_exc_last")
    assert paired_row["alignment"] == {
        "n_common_subjects": 2,
        "n_valid_A7": 1,
        "n_valid_A11": 2,
        "n_valid_pairs": 0,
        "n_dropped_pairs": 2,
        "n_dropped_A7": 1,
        "n_dropped_A11": 0,
    }
    assert paired_row["n"] == 0
    assert paired_row["status"] == "unavailable"
    assert paired_row["rho"] is None
    assert paired_row["p_holm"] is None
    assert paired_row["significant_holm"] is False


def test_constant_and_small_samples_use_null_statistics():
    constant_mi = {
        subject: _row(0.4 + 0.01 * subject, 0.6 + 0.01 * subject)
        for subject in range(1, 7)
    }
    result = inference.analyze({"A7": _arm(constant_mi)}, resamples=100)
    row = _subject(result["arms"]["A7"], "mi_mid_cap_exc_last")
    assert row["status"] == "constant"
    assert row["constant"] == ["metric"]
    assert row["rho"] is None and row["p_perm"] is None and row["ci95"] is None
    assert row["loo"] is None and row["p_holm"] is None
    assert row["significant_holm"] is False

    constant_probe_mi = {
        subject: _row(0.5, 0.5, mid_metrics={"cap_exc_last": subject / 10})
        for subject in range(1, 7)
    }
    result = inference.analyze({"A7": _arm(constant_probe_mi)}, resamples=100)
    row = _subject(result["arms"]["A7"], "mi_mid_cap_exc_last")
    assert row["status"] == "constant"
    assert row["constant"] == ["probe"]
    assert row["rho"] is None and row["p_holm"] is None
    assert row["significant_holm"] is False

    small_mi = {
        1: _row(0.4, 0.6, mid_metrics={"cap_exc_last": 0.2}),
        2: _row(0.6, 0.8, mid_metrics={"cap_exc_last": 0.7}),
    }
    result = inference.analyze({"A7": _arm(small_mi)}, resamples=100)
    row = _subject(result["arms"]["A7"], "mi_mid_cap_exc_last")
    assert row["status"] == "insufficient_n"
    assert row["n"] == 2
    assert row["rho"] is None and row["p_perm"] is None and row["ci95"] is None
    assert row["loo"] is None and row["p_holm"] is None
    assert row["significant_holm"] is False


def test_paired_deltas_align_subjects_and_correlate():
    a11_mi = {}
    a7_mi = {}
    for subject in range(1, 11):
        frac = (subject - 1) / 9
        base_capacity = 0.2 + 0.6 * frac
        base_ba = 0.4 + 0.2 * frac
        delta_capacity = (subject - 5) / 100
        delta_probe = 2.0 * delta_capacity
        a11_mi[subject] = _row(
            base_ba,
            base_ba + 0.1,
            mid_metrics={"cap_exc_last": base_capacity},
            transmission=0.1 + 0.2 * frac,
        )
        a7_mi[subject] = _row(
            base_ba + delta_probe,
            base_ba + 0.1 + delta_probe,
            mid_metrics={"cap_exc_last": base_capacity + delta_capacity},
            transmission=0.1 + 0.2 * frac,
        )

    result = inference.analyze(
        {"A7": _arm(a7_mi), "A11": _arm(a11_mi)}, resamples=300
    )
    json.dumps(result, allow_nan=False)

    row = _subject(result["paired"], "mi_mid_cap_exc_last")
    assert row["alignment"]["n_common_subjects"] == 10
    assert row["alignment"]["n_valid_pairs"] == 10
    assert row["n"] == 10
    assert row["status"] == "ok"
    assert row["rho"] == pytest.approx(1.0)
    assert row["ci95"] == pytest.approx([1.0, 1.0])
    assert row["significant_holm"] is True
    assert row["loo"]["complete"] is True
    assert row["delta_capacity"]["status"] == "ok"
    assert row["delta_capacity"]["mean"] == pytest.approx(0.005)
    assert row["delta_probe"]["status"] == "ok"
    assert row["delta_probe"]["mean"] == pytest.approx(0.01)
    assert row["delta_capacity"]["inference"] == "descriptive_only"
    assert row["delta_capacity"]["p_signflip"] is not None


def test_arbitrary_single_arm_is_analyzed_without_pairing():
    mi = {
        1: _row(0.4, 0.6, mid_metrics={"cap_exc_last": 0.2}),
        2: _row(0.5, 0.7, mid_metrics={"cap_exc_last": 0.5}),
        3: _row(0.6, 0.8, mid_metrics={"cap_exc_last": 0.8}),
    }
    arms = {"Solo": _arm(mi)}
    first = inference.analyze(arms, seed=7, resamples=50)
    second = inference.analyze(arms, seed=7, resamples=50)
    assert first == second
    assert set(first["arms"]) == {"Solo"}
    assert first["paired"] is None
    json.dumps(first, allow_nan=False)


def test_holm_adjustment_keeps_the_declared_family_size():
    adjusted = inference._holm_adjust([0.01, 0.04, 0.03, None])
    assert adjusted[:3] == pytest.approx([0.04, 0.09, 0.09])
    assert adjusted[3] is None
    assert inference._holm_adjust([None, None]) == [None, None]
    assert inference._holm_adjust([0.4, 0.5]) == pytest.approx([0.8, 0.8])
