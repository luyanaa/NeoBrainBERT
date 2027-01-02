"""Unit tests for ConvNeXt-5M architecture scout prep and hardened launcher."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.milestones import _sha256_file
from neobert.eeg.scout_init import protocol_digest
from scripts.v0_3_29m.run_29m_v0_3_scout import check_preflight
from scripts.v0_3_5m import run_5m_convnext_scout as launcher_5m

ALL_PROFILES = ("A2_CNX_lr1e-3", "A2_CNX_lr5e-4", "A2_CNX_lr1p5e-4", "A3_CNXH_lr1e-3")


def test_5m_iso_param_bounds_and_a2_weight_identity() -> None:
    plan = yaml.safe_load((REPO_ROOT / "conf" / "v0_3_5m" / "convnext_5m_scout.yaml").read_text(encoding="utf-8"))
    ref_params = int(plan["arms"]["A0_TS"]["expected_params"])
    max_delta = float(plan["max_trunk_parameter_delta_fraction"])
    for arm_name, spec in plan["arms"].items():
        ep = int(spec["expected_params"])
        assert abs(ep - ref_params) / ref_params <= max_delta, f"{arm_name} out of iso-param band"

    a2_hashes = set()
    for profile in ("A2_CNX_lr1e-3", "A2_CNX_lr5e-4", "A2_CNX_lr1p5e-4"):
        bundle = REPO_ROOT / "checkpoints" / "NeoBrainBERT-5M-v0.3" / profile / "matched_random"
        assert bundle.is_dir(), f"missing bundle {bundle}"
        a2_hashes.add((
            _sha256_file(bundle / "student.safetensors"),
            _sha256_file(bundle / "predictor.safetensors"),
        ))
    assert len(a2_hashes) == 1, "A2_CNX LR profiles must share bit-exact student & predictor weights"


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_5m_protocol_digest_invariant_main_and_isolated_scout(profile: str, tmp_path: Path) -> None:
    bundle = REPO_ROOT / "checkpoints" / "NeoBrainBERT-5M-v0.3" / profile / "matched_random"
    cfg_before = (bundle / "training_config.yaml").read_bytes()
    orig = yaml.safe_load(cfg_before.decode("utf-8"))

    main_plan = launcher_5m.build_5m_launch_plan(
        profile=profile,
        stage="main_1b",
        bundle_dir=bundle,
        data_root=Path("/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499"),
        logs_root=tmp_path / "logs" / profile,
        arch_dir=tmp_path / "arch" / profile,
        save_steps=1000,
        verify_bundle=False,
    )
    assert main_plan["protocol_sha256"] == orig["governance"]["protocol_sha256"]
    assert main_plan["max_steps"] == 5045
    assert main_plan["bundle_prefix"] == f"CN5V3_{profile}_"

    scout_plan = launcher_5m.build_5m_launch_plan(
        profile=profile,
        stage="lr_scout",
        bundle_dir=bundle,
        data_root=tmp_path / "data",
        logs_root=tmp_path / "scout" / profile,
        arch_dir=tmp_path / "scout" / profile / "l1",
        save_steps=1000,
        verify_bundle=False,
    )
    assert scout_plan["pilot_only"] is True
    assert scout_plan["max_steps"] == 505
    assert scout_plan["config_payload"]["scheduler"]["warmup_steps"] == 25
    assert scout_plan["config_payload"]["scheduler"]["decay_steps"] == 505
    assert scout_plan["protocol_sha256"] == protocol_digest(scout_plan["config_payload"])
    assert (bundle / "training_config.yaml").read_bytes() == cfg_before


def test_5m_preflight_checks_custom_prefix(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    arch_dir = tmp_path / "l1"
    run_dir.mkdir()
    arch_dir.mkdir()
    assert check_preflight(run_dir, arch_dir, arm="A2_CNX_lr1e-3", resume=False, bundle_prefix="CN5V3_A2_CNX_lr1e-3_") is None
    with pytest.raises(FileNotFoundError):
        check_preflight(run_dir, arch_dir, arm="A2_CNX_lr1e-3", resume=True, bundle_prefix="CN5V3_A2_CNX_lr1e-3_")
    (arch_dir / "CN5V3_A2_CNX_lr1e-3_000000M").mkdir()
    with pytest.raises(FileExistsError):
        check_preflight(run_dir, arch_dir, arm="A2_CNX_lr1e-3", resume=False, bundle_prefix="CN5V3_A2_CNX_lr1e-3_")
    # Different profile prefix is unaffected
    assert check_preflight(run_dir, arch_dir, arm="A3_CNXH_lr1e-3", resume=False, bundle_prefix="CN5V3_A3_CNXH_lr1e-3_") is None


@pytest.mark.parametrize(
    ("profile", "stage"),
    [
        ("A2_CNX_lr1e-3", "main_1b"),
        ("A2_CNX_lr1e-3", "lr_scout"),
        ("A3_CNXH_lr1e-3", "main_1b"),
    ],
)
def test_5m_launcher_dry_run_cpu(profile: str, stage: str, tmp_path: Path) -> None:
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "scripts.v0_3_5m.run_5m_convnext_scout",
            "--profile", profile,
            "--stage", stage,
            "--data-root", str(tmp_path / "frozen_g2499"),
            "--logs-root", str(tmp_path / "logs" / f"{profile}_{stage}"),
            "--arch-dir", str(tmp_path / "arch" / f"{profile}_{stage}"),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        text=True,
    )
    summary = json.loads(out)
    assert summary["pass"] is True
    assert summary["profile"] == profile
    assert summary["stage"] == stage
    assert any("neobert_scout" in line for line in summary["trainer_dry_run_stdout"])
