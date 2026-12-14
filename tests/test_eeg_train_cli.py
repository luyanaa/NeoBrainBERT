"""Formal EEG training entry point: config validation and dry-run wiring."""

from __future__ import annotations

from pathlib import Path

import yaml

from neobert.eeg import train as eeg_train


ROOT = Path(__file__).resolve().parents[1]


def _tiny_config(tmp_path: Path) -> Path:
    cfg = {
        "model": {
            "model_type": "neobert",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 16,
            "stem_type": "hybrid",
            "layer_types": ["t", "s"],
        },
        "objective": {
            "depths": [1, 2],
            "predictor_size": 16,
            "jepa_weight": 1.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "schedule": {"start_ratio": 0.5, "end_ratio": 0.5},
        "optimizer": {"lr": 3.0e-4},
        "scheduler": {"decay": "cosine", "warmup_steps": 1, "decay_steps": 10},
        "trainer": {"max_steps": 2, "mixed_precision": "no", "seed": 0},
        "data": {"corpus_dir": "unused"},
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_dry_run_builds_the_configured_recipe(tmp_path, capsys):
    config = _tiny_config(tmp_path)
    assert eeg_train.main(["--config", str(config), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "trunk_params=" in out
    assert "stem=hybrid" in out
    assert "layout=ts" in out
    assert "p(span/channel/bilateral/spatial)=1.00/0.00/0.00/0.00" in out
    assert "sigreg=0.05" in out


def test_dry_run_applies_overrides(tmp_path, capsys):
    config = _tiny_config(tmp_path)
    code = eeg_train.main(
        [
            "--config", str(config),
            "--dry-run",
            "--set", "masking.span_choices=[3]",
            "--max-steps", "7",
        ]
    )
    assert code == 0
    assert "span=(3,)" in capsys.readouterr().out


def test_locked_config_parses_and_is_complete():
    cfg = yaml.safe_load((ROOT / "conf" / "eeg_pretraining.yaml").read_text())
    eeg_train._validate(cfg)
    assert cfg["model"]["stem_type"] == "hybrid"
    # Locked layout: fully factorised, no full cross-axis attention.
    assert cfg["model"]["layer_types"] == ["t", "s"] * 6
    assert cfg["masking"]["span_prob"] == 1.0
    assert cfg["masking"]["channel_consistent"] is True
    assert cfg["objective"]["sigreg_weight"] == 0.05


def test_057_pilot_advances_using_cli_budget_override(tmp_path):
    import json
    from .test_eeg_streaming import _make_stream_cfg, _produce

    _produce(tmp_path, n_subjects=8, gen_hours=1 / 50)
    out = tmp_path / "run"
    cfg = _make_stream_cfg(tmp_path / "cache", out, max_steps=2)
    del cfg["stream"]
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(cfg))
    eeg_train.main([
        "--config", str(recipe), "--stream-config", str(ROOT / "conf" / "eeg_stream_057.yaml"),
        "--set", f"stream.cache_dir={tmp_path / 'cache'}",
        "--set", "stream.cycle_budget.max_optimizer_steps=1",
    ])
    state = json.loads((out / "trainer_state.json").read_text())
    assert state["stream_state"]["generation"] == 1
    assert state["cycle_start_step"] == 1
