"""Scoped tests for the matched S0/S2/S3 SADL pilot script."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.sadl_pilot as pilot
from neobert.eeg.data import CHANNEL_3D_POSITIONS
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import ShardWriter

TINY_CONF = ROOT / "conf" / "eeg_tiny_ablation.yaml"


def _make_eeg(n_channels: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * 256.0))
    t = np.arange(n_samples, dtype=np.float64) / 256.0
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
    signal = (
        25.0 * np.sin(2.0 * np.pi * 10.0 * t[None, :] + phases)
        + rng.normal(0.0, 4.0, size=(n_channels, n_samples))
    )
    return signal.astype(np.float32)


def _build_tiny_corpus(root_dir: Path) -> None:
    names = list(CHANNEL_3D_POSITIONS.keys())[:19]
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=0.5)
    with ShardWriter(root_dir, config=cfg) as writer:
        for index, subject in enumerate(("p1", "p2"), start=1):
            writer.add_record(
                _make_eeg(19, 8.0, seed=index),
                names,
                sfreq=256.0,
                dataset_id="tuh_tueg",
                subject_id=subject,
                split="train",
            )


def _tiny_cfg(corpus_dir: Path) -> dict:
    cfg = yaml.safe_load(TINY_CONF.read_text(encoding="utf-8"))
    cfg["model"].update(
        hidden_size=32,
        num_attention_heads=2,
        intermediate_size=64,
        patch_len=16,
    )
    cfg["objective"].update(predictor_size=16, depths=[2, 4, 6])
    cfg["trainer"].update(
        gradient_accumulation_steps=1,
        mixed_precision="no",
        grad_clip=1.0,
    )
    cfg["data"].update(
        corpus_dir=str(corpus_dir),
        patch_samples=16,
        patch_stride=16,
        bucket_batch_sizes={0: 2, 1: 2, 2: 2, 3: 2},
        val_batch_size=1,
        max_hours_per_subject=1.0,
        dataset_alpha=1.0,
        subject_alpha=1.0,
        drop_last=True,
        num_workers=0,
        verify_manifest=True,
    )
    return cfg


def test_arm_matrix_expands_s0_s2_s3_weight_sweep():
    specs = pilot.arm_specs(("S0", "S2", "S3"), (0.003, 0.01, 0.03), s2_weights=(0.003, 0.01, 0.03))
    assert [spec.name for spec in specs] == [
        "S0",
        "S2_0.003",
        "S2_0.01",
        "S2_0.03",
        "S3_0.003",
        "S3_0.01",
        "S3_0.03",
    ]
    assert specs[0].weight == 0.0 and specs[0].mode is None
    assert [spec.mode for spec in specs[1:4]] == ["fixed_excitation"] * 3
    assert [spec.weight for spec in specs[1:4]] == [0.003, 0.01, 0.03]
    assert [spec.mode for spec in specs[4:]] == ["excitation_only"] * 3
    assert [spec.weight for spec in specs[4:]] == [0.003, 0.01, 0.03]
    with pytest.raises(ValueError):
        pilot.arm_specs(("S9",), (0.01,))
    with pytest.raises(ValueError):
        pilot.arm_specs(("S3",), (-0.01,))

    five = pilot.arm_specs()
    assert [spec.name for spec in five] == [
        "S0",
        "S2_0.01",
        "S3_0.003",
        "S3_0.01",
        "S3_0.03",
    ]


def test_build_arm_config_locks_a7_f0_and_explicit_sadl(tmp_path):
    base = yaml.safe_load(TINY_CONF.read_text(encoding="utf-8"))
    specs = pilot.arm_specs(("S0", "S2", "S3"), (0.003, 0.01, 0.03))
    configs = {
        spec.name: pilot.build_arm_config(
            base,
            spec,
            steps=500,
            seed=42,
            corpus_dir=tmp_path / "corpus",
            output_dir=tmp_path / "runs" / spec.name,
        )
        for spec in specs
    }
    assert pilot._official_f0_layer_types(6) == ("t", "s", "t", "s", "t", "s")
    for name, cfg in configs.items():
        model = cfg["model"]
        objective = cfg["objective"]
        assert model["stem_type"] == "hybrid"
        assert model["layer_types"] == ["t", "s", "t", "s", "t", "s"]
        assert "f" not in model["layer_types"]
        assert model["num_hidden_layers"] == 6
        assert objective["depths"] == [2, 4, 6]
        assert objective["jepa_weight"] == 1.0
        assert objective["vicreg_weight"] == 0.0
        assert objective["sigreg_weight"] == 0.05
        assert objective["sigreg_temporally_centered"] is True
        assert objective["jepa_loss_type"] == "smooth_l1"
        masking = cfg["masking"]
        assert masking["span_choices"] == [3, 4, 5]
        assert masking["span_prob"] == 1.0
        assert masking["channel_prob"] == 0.0
        assert masking["bilateral_prob"] == 0.0
        assert masking["spatial_prob"] == 0.0
        assert masking["channel_consistent"] is True
        assert cfg["scheduler"] == {
            "decay": "cosine",
            "warmup_steps": 50,
            "decay_steps": 500,
            "final_ratio": 0.1,
        }
        assert cfg["trainer"]["max_steps"] == 500
        assert cfg["trainer"]["seed"] == 42
        assert cfg["data"]["corpus_dir"] == str(tmp_path / "corpus")
        if name == "S0":
            assert "sadl" not in objective
        else:
            sadl = objective["sadl"]
            assert sadl["enabled"] is True
            assert sadl["diagnostics"] is False
            assert sadl["space"] == "global"
            assert sadl["source_depth"] == 2
            assert sadl["endpoint_depth"] == 6
            assert sadl["max_stat_samples"] == 1024
            assert sadl["demand_alpha"] == 0.5
            assert sadl["gamma"] == 1.0
            assert sadl["rho"] == 1e-3
            assert sadl["seed"] == 42
            assert sadl["mode"] == specs[list(configs).index(name)].mode
            assert sadl["weight"] == specs[list(configs).index(name)].weight

    one_step = pilot.build_arm_config(
        base,
        specs[0],
        steps=1,
        seed=42,
        corpus_dir=tmp_path / "corpus",
        output_dir=tmp_path / "runs" / "one",
    )
    assert one_step["scheduler"]["decay_steps"] == 1
    assert one_step["scheduler"]["warmup_steps"] == 0

    # Recipe guard: a full-attention layer, wrong stem, or missing explicit
    # SADL depths must fail closed rather than train a different comparison.
    s3_spec = specs[-1]
    bad = json.loads(json.dumps(configs["S3_0.01"]))
    bad["model"]["layer_types"] = ["t", "s", "t", "f", "t", "s"]
    with pytest.raises(ValueError, match="F0"):
        pilot._check_recipe(bad, specs[list(configs).index("S3_0.01")])
    bad = json.loads(json.dumps(configs["S3_0.01"]))
    bad["model"]["stem_type"] = "linear"
    with pytest.raises(ValueError, match="hybrid"):
        pilot._check_recipe(bad, specs[list(configs).index("S3_0.01")])
    bad = json.loads(json.dumps(configs["S3_0.01"]))
    bad["objective"]["sadl"]["endpoint_depth"] = 4
    with pytest.raises(ValueError, match="endpoint_depth"):
        pilot._check_recipe(bad, specs[list(configs).index("S3_0.01")])
    bad = json.loads(json.dumps(configs["S0"]))
    bad["objective"]["sadl"] = {"enabled": False}
    with pytest.raises(ValueError, match="S0 baseline"):
        pilot._check_recipe(bad, specs[0])


def _synthetic_trace(n: int = 10):
    rows = []
    for step in range(n):
        fraction = step / float(n - 1)
        k = 0.20 + 0.50 * fraction
        q = 0.80 - 0.20 * fraction
        sadl = 0.20 if step >= n // 2 else 0.0
        rows.append(
            {
                "step": step,
                "global_step": step,
                "micro_batches": 1,
                "loss": 1.0 - 0.5 * fraction,
                "jepa_loss": 0.8 - 0.3 * fraction,
                "tc_loss": 0.2 - 0.1 * fraction,
                "sadl_loss": sadl,
                "q": q,
                "k": k,
                "source_k": k,
                "mask_fraction": 0.5,
                "active": sadl > 0.0,
                "binding": q > k,
                "finite": True,
            }
        )
    return {
        "rows": rows,
        "measurements": [
            {
                "step": 0,
                "micro_step": 0,
                "jepa_weight": 1.0,
                "sadl_weight": 0.01,
                "q": 0.8,
                "k": 0.2,
                "jepa_loss": 0.8,
                "sadl_loss": 0.2,
                "jepa_grad_norm": 2.0,
                "sadl_grad_norm": 1.0,
                "ratio": 0.5,
                "rng_unchanged": True,
                "rng_restored": False,
                "error": None,
                "finite": True,
            },
            {
                "step": 1,
                "micro_step": 1,
                "jepa_weight": 1.0,
                "sadl_weight": 0.01,
                "q": 0.7,
                "k": 0.3,
                "jepa_loss": 0.7,
                "sadl_loss": 0.2,
                "jepa_grad_norm": 2.0,
                "sadl_grad_norm": 4.0,
                "ratio": 2.0,
                "rng_unchanged": True,
                "rng_restored": False,
                "error": None,
                "finite": True,
            },
        ],
        "capacity": [],
        "capacity_summary": {},
        "fingerprints": [{"step": 0, "mask": "m"}],
        "source_param_names": ["trunk.encoder.layers.0.attn.q.weight"],
        "source_param_count": 1,
        "micro_activation_fraction": 0.4,
        "forward_seconds_mean": 0.01,
        "forward_seconds_median": 0.01,
        "forward_sample_count": 10,
        "measurement_seconds": 0.2,
    }


def test_summarize_arm_reports_convergence_capacity_and_gradient_ratio():
    spec = pilot.ArmSpec("S3_0.01", "S3", 0.01, "excitation_only")
    trace = _synthetic_trace()
    summary = pilot.summarize_arm(
        spec, trace, wall_seconds=1.2, completed_steps=10
    )
    assert summary["steps_completed"] == 10
    assert summary["steps_attempted"] == 10
    assert summary["finite_fraction"] == 1.0
    assert summary["activation_fraction"] == pytest.approx(0.5)
    assert summary["binding_fraction"] == pytest.approx(0.8)
    assert summary["micro_activation_fraction"] == pytest.approx(0.4)
    # n=10 -> summary window of 1 row at each end.
    assert summary["jepa_convergence"]["early"] == pytest.approx(0.8)
    assert summary["jepa_convergence"]["late"] == pytest.approx(0.5)
    assert summary["jepa_convergence"]["delta"] == pytest.approx(-0.3)
    assert summary["tc_convergence"]["early"] == pytest.approx(0.2)
    assert summary["tc_convergence"]["late"] == pytest.approx(0.1)
    assert summary["source_excitation_k"]["start"] == pytest.approx(0.2)
    assert summary["source_excitation_k"]["end"] == pytest.approx(0.7)
    assert summary["source_excitation_change"] == pytest.approx(0.5)
    assert summary["demand_q"]["early"] == pytest.approx(0.8)
    assert summary["demand_q"]["late"] == pytest.approx(0.6)
    grads = summary["gradient_ratio"]
    assert grads["count"] == 2
    assert grads["median"] == pytest.approx(1.25)
    assert grads["mean"] == pytest.approx(1.25)
    assert grads["min"] == pytest.approx(0.5)
    assert grads["max"] == pytest.approx(2.0)
    assert grads["jepa_grad_norm_median"] == pytest.approx(2.0)
    assert grads["sadl_grad_norm_median"] == pytest.approx(2.5)
    assert grads["rng_unchanged_all"] is True
    assert grads["errors"] == 0
    timing = summary["timing"]
    assert timing["wall_seconds"] == pytest.approx(1.2)
    assert timing["measurement_seconds"] == pytest.approx(0.2)
    assert timing["clean_seconds"] == pytest.approx(1.0)
    assert timing["clean_seconds_per_step"] == pytest.approx(0.1)
    assert timing["objective_forward_seconds_mean"] == pytest.approx(0.01)

    baseline = pilot.ArmSpec("S0", "S0", 0.0, None)
    baseline_trace = dict(trace)
    baseline_trace["measurements"] = []
    baseline_summary = pilot.summarize_arm(
        baseline, baseline_trace, wall_seconds=0.8, completed_steps=10
    )
    assert baseline_summary["sadl_applicable"] is False
    assert baseline_summary["activation_fraction"] is None
    assert baseline_summary["source_excitation_change"] == pytest.approx(0.5)
    assert baseline_summary["gradient_ratio"]["count"] == 0
    assert baseline_summary["gradient_ratio"]["median"] is None
    assert baseline_summary["source_excitation_k"]["mean"] == pytest.approx(0.45)


def test_end_to_end_smoke_matched_s0_s2_s3(tmp_path):
    corpus = tmp_path / "corpus"
    _build_tiny_corpus(corpus)
    cfg = _tiny_cfg(corpus)
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_path = tmp_path / "pilot.json"
    run_dir = tmp_path / "runs"

    code = pilot.main(
        [
            "--corpus-dir",
            str(corpus),
            "--config",
            str(cfg_path),
            "--steps",
            "2",
            "--seed",
            "7",
            "--arms",
            "S0",
            "S2",
            "S3",
            "--weights",
            "0.01",
            "--measure-every",
            "1",
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--out",
            str(out_path),
            "--run-dir",
            str(run_dir),
        ]
    )
    assert code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    meta = payload["meta"]
    assert meta["steps"] == 2
    assert meta["seed"] == 7
    assert meta["space"] == "global"
    assert meta["family_weights"] == {"S2": [0.01], "S3": [0.01]}
    assert meta["corpus_dir"] == str(corpus.resolve())
    assert meta["recipe"]["model"]["layer_types"] == ["t", "s", "t", "s", "t", "s"]
    assert meta["recipe"]["sadl"]["source_depth"] == 2
    assert meta["recipe"]["sadl"]["endpoint_depth"] == 6
    assert meta["recipe"]["sadl"]["source_state"] == "states[2]"
    assert meta["recipe"]["sadl"]["endpoint_state"] == "states[6]"
    assert meta["recipe"]["sadl"]["seed"] == 42
    assert meta["matched"]["ok"] is True
    assert meta["matched"]["reference_arm"] == "S0"
    assert meta["matched"]["fingerprint_count"] == 2
    assert "trunk.encoder.layers.0" in meta["gradient_source_param_scope"]
    assert meta["gradient_source_param_names"]
    assert all(
        pilot._is_source_path_param(name)
        for name in meta["gradient_source_param_names"]
    )
    for arm_name in ("S0", "S2_0.01", "S3_0.01"):
        result = payload["arms"][arm_name]
        assert result["completed_steps"] == 2
        assert len(result["steps"]) == 2
        assert result["config"]["trainer"]["seed"] == 7
        assert result["config"]["trainer"]["max_steps"] == 2
        assert result["config"]["scheduler"]["decay_steps"] == 2
        assert result["config"]["model"]["layer_types"] == [
            "t",
            "s",
            "t",
            "s",
            "t",
            "s",
        ]
        assert result["summary"]["finite_fraction"] == 1.0
        assert result["summary"]["timing"]["clean_seconds_per_step"] >= 0.0
        assert result["summary"]["timing"]["objective_forward_seconds_mean"] is not None
        assert result["summary"]["timing"]["objective_forward_samples"] == 2
        assert "overhead_vs_s0_ratio" in result["summary"]["timing"]
        assert len(result["fingerprints"]) == 2
    assert payload["arms"]["S0"]["summary"]["sadl_applicable"] is False
    assert payload["arms"]["S0"]["summary"]["gradient_ratio"]["count"] == 0
    assert payload["arms"]["S0"]["summary"]["source_excitation_change"] is not None
    assert payload["arms"]["S0"]["summary"]["source_excitation_k"]["sample_count"] == 2
    assert 0.0 <= payload["arms"]["S0"]["summary"]["source_excitation_k"]["mean"] <= 1.0
    assert payload["arms"]["S0"]["summary"]["demand_q"] is None
    assert all(
        row["source_k_measured"]
        for row in payload["arms"]["S0"]["steps"]
    )
    assert "sadl" not in payload["arms"]["S0"]["config"]["objective"]

    for arm_name, mode in (
        ("S2_0.01", "fixed_excitation"),
        ("S3_0.01", "excitation_only"),
    ):
        result = payload["arms"][arm_name]
        sadl = result["config"]["objective"]["sadl"]
        assert sadl["enabled"] is True
        assert sadl["mode"] == mode
        assert sadl["space"] == "global"
        assert sadl["source_depth"] == 2
        assert sadl["endpoint_depth"] == 6
        assert sadl["weight"] == 0.01
        summary = result["summary"]
        assert summary["sadl_applicable"] is True
        assert summary["activation_fraction"] is not None
        assert 0.0 <= summary["activation_fraction"] <= 1.0
        assert summary["source_excitation_k"] is not None
        assert summary["source_excitation_change"] is not None
        assert summary["demand_q"]["mean"] is not None
        assert 0.0 <= summary["demand_q"]["mean"] <= 1.0
        assert 0.0 <= summary["source_excitation_k"]["mean"] <= 1.0
        assert summary["gradient_ratio"]["count"] == 2
        assert summary["gradient_ratio"]["rng_unchanged_all"] is True
        assert summary["gradient_ratio"]["errors"] == 0
        for measurement in result["measurements"]:
            assert measurement["error"] is None
            assert measurement["rng_unchanged"] is True
            assert measurement["rng_restored"] is False
            assert measurement["jepa_grad_norm"] is not None
            assert measurement["sadl_grad_norm"] is not None
            assert measurement["jepa_grad_norm"] >= 0.0
            assert measurement["sadl_grad_norm"] >= 0.0
            assert measurement["ratio"] is not None
            assert math.isfinite(measurement["ratio"])
            assert measurement["ratio"] >= 0.0
            assert 0.0 <= measurement["q"] <= 1.0
            assert 0.0 <= measurement["k"] <= 1.0

    fingerprints = [
        payload["arms"][name]["fingerprints"]
        for name in ("S0", "S2_0.01", "S3_0.01")
    ]
    assert fingerprints[0] == fingerprints[1] == fingerprints[2]
    assert [entry["step"] for entry in fingerprints[0]] == [0, 1]

    # Matched step-0 forward: the isolated S0 state[2] measurement must agree
    # with the objective's S2/S3 sadl_supply, and both SADL modes must read the
    # same source/endpoint before their first update.
    s0_k = payload["arms"]["S0"]["steps"][0]["source_k"]
    assert s0_k is not None
    for arm_name in ("S2_0.01", "S3_0.01"):
        step0 = payload["arms"][arm_name]["steps"][0]
        assert step0["source_k"] == pytest.approx(s0_k, abs=1e-5)
        assert step0["k"] == pytest.approx(step0["source_k"], abs=1e-7)
    s2_step0 = payload["arms"]["S2_0.01"]["steps"][0]
    s3_step0 = payload["arms"]["S3_0.01"]["steps"][0]
    assert s2_step0["q"] == pytest.approx(s3_step0["q"], abs=1e-7)
    assert s2_step0["k"] == pytest.approx(s3_step0["k"], abs=1e-7)


def test_missing_corpus_is_rejected_without_training(tmp_path):
    out_path = tmp_path / "pilot.json"
    with pytest.raises(SystemExit, match="corpus"):
        pilot.main(
            [
                "--corpus-dir",
                str(tmp_path / "missing"),
                "--out",
                str(out_path),
                "--run-dir",
                str(tmp_path / "runs"),
            ]
        )
    assert not out_path.exists()


def test_counterfactual_thresholds_use_microbatches_not_step_means():
    # Every step has mean k/q=.75 but half of all microbatches are below .75.
    rows = [{"step": i, "global": (1.0, k), "temporal_relative": (1.0, k / 2)}
            for i in range(5) for k in (0.6, 0.9)]
    report = pilot.calibration_report(rows, 5)
    assert report["global"]["all"]["activation"]["0.75"] == 0.5
    assert report["tr"]["beta"] == pytest.approx(0.375)
    assert report["tr"]["estimated_rate"] == 0.5
    assert report["global"]["middle"]["count"] == 6
    for row in rows:
        row["global"] = (1.0, 0.1)
    fallback = pilot.calibration_report(rows, 5)["tr"]
    assert fallback["matched_global_beta"] is None
    assert fallback["target_rate"] == 0.5
    with pytest.raises(ValueError, match="uninterrupted"):
        pilot.calibration_report(rows[2:], 5)


def test_calibration_keeps_s0_and_delayed_prefix_and_common_teacher(tmp_path):
    corpus = tmp_path / "corpus"
    _build_tiny_corpus(corpus)
    cfg = _tiny_cfg(corpus)
    cfg["trainer"]["gradient_accumulation_steps"] = 2
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(cfg))

    def run(name, *options):
        out = tmp_path / f"{name}.json"
        pilot.main(["--device", "cpu", "--config", str(config), "--corpus-dir", str(corpus),
                    "--steps", "5", "--measure-every", "1", "--out", str(out),
                    "--run-dir", str(tmp_path / name), *options])
        return json.loads(out.read_text())

    control = run("control", "--arms", "S0")["arms"]["S0"]
    payload = run("round_two", "--calibrate", "--delay-step", "2")
    arms = payload["arms"]
    s0, delayed = arms["S0"], arms["S3-W"]
    assert len(s0["microbatches"]) == 10
    assert arms["S3-TR"]["config"]["objective"]["sadl"]["demand_discount"] == payload["calibration"]["tr"]["beta"]
    for i, step in enumerate(s0["steps"]):
        assert step["loss"] == control["steps"][i]["loss"]
        if i < 2:
            assert delayed["steps"][i]["loss"] == step["loss"]
            assert delayed["measurements"][i]["cosine"] is None
            assert delayed["measurements"][i]["sadl_grad_norm"] == 0
    assert all(r["weight"] == 0 and not r["active"] for r in delayed["microbatches"][:4])
    assert delayed["summary"]["scheduled_microbatches"] == 6
    assert delayed["config"]["objective"]["sadl"]["space"] == arms[payload["calibration"]["delay_parent"]]["config"]["objective"]["sadl"]["space"]
    for name, arm in arms.items():
        assert arm["fingerprints"] == control["fingerprints"]
        assert [r["step"] for r in arm["probes"] if "frozen_jepa" in r] == [2, 3, 4]
        if name == "S0":
            continue
        sadl = arm["config"]["objective"]["sadl"]
        first = arm["microbatches"][0]
        q, k = s0["microbatches"][0][sadl["space"]]
        assert first["sadl_raw_demand"] == pytest.approx(q)
        assert first["sadl_supply"] == pytest.approx(k)
        assert first["sadl_calibrated_demand"] == pytest.approx(q * sadl["demand_discount"])
    for arm in (s0, delayed):
        assert arm["probes"][2]["frozen_jepa"] == pytest.approx(arm["probes"][2]["ema_jepa"])
    assert s0["probes"][-1]["frozen_jepa"] != s0["probes"][-1]["ema_jepa"]


def test_s0_fork_replays_uninterrupted_w_with_adamw_and_ema(tmp_path):
    import torch
    from scripts.sadl_routing import configuration, replay_arm

    corpus = tmp_path / "corpus"
    _build_tiny_corpus(corpus)
    base = _tiny_cfg(corpus)
    base["trainer"]["gradient_accumulation_steps"] = 2
    points = [0, 1, 2, 3, 5]
    baseline = configuration(base, corpus, tmp_path, "S0", 5, 2)
    w = configuration(base, corpus, tmp_path, "S3-W", 5, 2)
    s0 = replay_arm(baseline, "S0", tmp_path, points, "cpu")
    fork = replay_arm(w, "S3-W", tmp_path, points, "cpu", s0)
    uninterrupted = pilot._run_arm(
        pilot.ArmSpec("S3-W", "S3", .003, "excitation_only", start_step=2),
        w, seed=42, measure_every=1, device="cpu", space="temporal_relative",
    )
    assert fork["files"]["2"] == s0["files"]["2"]
    assert fork["files"]["3"] != s0["files"]["3"]
    assert fork["fingerprints"] == uninterrupted["fingerprints"][:4]
    for x, y in zip(fork["trace"], uninterrupted["steps"], strict=True):
        assert x["jepa_loss"] == pytest.approx(y["jepa_loss"], abs=1e-7)
        assert x["sigreg_loss"] == pytest.approx(y["tc_loss"], abs=1e-7)
    state = torch.load(tmp_path / fork["files"]["5"], map_location="cpu", weights_only=True)
    assert state["optimizer"]["state"][0]["step"].item() == 5
    assert any(k.startswith("target.module.") for k in state["objective"])
