"""Unit tests for v0.3 Architecture Scout launcher and locked-84 EEGMMIDB evaluator."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.scout_init import protocol_digest
from scripts.v0_3_29m import eval_v0_3_primary_eegmmidb as ev
from scripts.v0_3_29m import run_29m_v0_3_scout as launcher


def _make_fake_l2(ckpt_dir: Path, *, step: int, valid_tokens: int, stream_state: str = "active") -> str:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ts = {
        "step": step,
        "exposure": {"valid_tokens": valid_tokens},
        "fresh_tokens_total": valid_tokens,
        "total_skipped_steps": 0,
        "effective_target_tokens_total": valid_tokens // 2,
        "wall_seconds_total": 120.0,
        "stream_state": {"stream_state": stream_state, "snapshot_pin_id": "pin_test"},
    }
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(ts), encoding="utf-8")
    (ckpt_dir / "manifest.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    sha = hashlib.sha256(f"{step}:{valid_tokens}".encode()).hexdigest()
    (ckpt_dir / "COMMITTED").write_text(sha + "\n", encoding="utf-8")
    return sha


def _make_fake_l1_final(arch_dir: Path, arm: str, *, step: int, valid_tokens: int) -> Path:
    bdir = arch_dir / f"T29V3_{arm}_FINAL"
    bdir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "milestone_label": f"T29V3_{arm}_FINAL",
        "trigger_kind": "final",
        "step": step,
        "valid_tokens": valid_tokens,
        "fresh_valid_tokens": valid_tokens,
        "last_diagnostics": {},
    }
    m_bytes = (json.dumps(metrics, indent=2) + "\n").encode("utf-8")
    (bdir / "metrics.json").write_bytes(m_bytes)
    h = hashlib.sha256(m_bytes).hexdigest()
    (bdir / "SHA256SUMS").write_text(f"{h}  metrics.json\n", encoding="utf-8")
    return bdir


@pytest.mark.parametrize("arm", ("A1", "A2", "A3_X", "A3_C"))
def test_protocol_digest_invariant_under_remote_overrides(arm: str, tmp_path: Path) -> None:
    bundle = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.3" / arm / "matched_random"
    assert bundle.is_dir(), f"missing matched_random bundle for {arm}"
    plan = launcher.build_launch_plan(
        arm=arm,
        bundle_dir=bundle,
        data_root=Path("/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499"),
        logs_root=tmp_path / "logs" / arm,
        arch_dir=tmp_path / "arch" / arm,
        save_steps=500,
        pilot_steps=None,
        resume=False,
        verify_bundle=False,
    )
    orig = yaml.safe_load((bundle / "training_config.yaml").read_text(encoding="utf-8"))
    assert plan["protocol_sha256"] == orig["governance"]["protocol_sha256"]
    assert plan["effective_max_ckpts"] >= launcher.required_max_checkpoints(11000, 500)
    assert "--stream-config" not in launcher._build_accelerate_cmd("acc.yaml", plan["config_path"], plan["sets"])


def test_required_max_checkpoints_and_preflight(tmp_path: Path) -> None:
    assert launcher.required_max_checkpoints(11000, 500) == 26
    run_dir = tmp_path / "run"
    arch_dir = tmp_path / "l1"
    run_dir.mkdir()
    arch_dir.mkdir()

    # Fresh launch passes on clean dirs
    assert launcher.check_preflight(run_dir, arch_dir, arm="A1", resume=False) is None

    # Resume fails without latest_checkpoint
    with pytest.raises(FileNotFoundError):
        launcher.check_preflight(run_dir, arch_dir, arm="A1", resume=True)

    # Fresh launch rejects existing T29V3_A1_* L1 bundle
    (arch_dir / "T29V3_A1_000000M").mkdir()
    with pytest.raises(FileExistsError):
        launcher.check_preflight(run_dir, arch_dir, arm="A1", resume=False)

    # Unrelated arm bundle does not block A2
    assert launcher.check_preflight(run_dir, arch_dir, arm="A2", resume=False) is None


def test_finalize_run_outcome_states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bypass full L2 file manifest hash check on synthetic stub ckpt
    monkeypatch.setattr("scripts.v0_2_29m.checkpoint_utils.validate_l2_checkpoint", lambda _: None)

    run_dir = tmp_path / "run"
    arch_dir = tmp_path / "l1"
    pinned = tmp_path / "pinned"
    ckpt = run_dir / "checkpoints" / "step_100"
    _make_fake_l2(ckpt, step=100, valid_tokens=200_000)
    (run_dir / "latest_checkpoint").symlink_to(ckpt)
    _make_fake_l1_final(arch_dir, "A1", step=100, valid_tokens=200_000)

    # COMPLETED + publishes l2_FINAL
    st_ok = launcher.finalize_run_outcome(
        rc=0, arm="A1", max_steps=100, run_dir=run_dir, arch_dir=arch_dir, pinned_root=pinned
    )
    assert st_ok["terminal_state"] == "COMPLETED"
    assert st_ok["published_l2_final"] is True
    assert (pinned / "l2_FINAL").is_dir()

    # Mismatched existing l2_FINAL raises RuntimeError
    ckpt_bad = run_dir / "checkpoints" / "step_100_bad"
    _make_fake_l2(ckpt_bad, step=100, valid_tokens=200_999)
    (run_dir / "latest_checkpoint").unlink()
    (run_dir / "latest_checkpoint").symlink_to(ckpt_bad)
    with pytest.raises(RuntimeError, match="mismatches"):
        launcher.finalize_run_outcome(
            rc=0, arm="A1", max_steps=100, run_dir=run_dir, arch_dir=arch_dir, pinned_root=pinned
        )

    # PREEMPTED cleanly
    ckpt_p = run_dir / "checkpoints" / "step_40"
    _make_fake_l2(ckpt_p, step=40, valid_tokens=80_000)
    (run_dir / "latest_checkpoint").unlink()
    (run_dir / "latest_checkpoint").symlink_to(ckpt_p)
    (run_dir / "preempted.json").write_text(json.dumps({"step": 40}), encoding="utf-8")
    st_pre = launcher.finalize_run_outcome(
        rc=0, arm="A1", max_steps=100, run_dir=run_dir, arch_dir=arch_dir, pinned_root=tmp_path / "p2"
    )
    assert st_pre["terminal_state"] == "PREEMPTED"

    # FAILED on non-zero rc
    st_fail = launcher.finalize_run_outcome(
        rc=1, arm="A1", max_steps=100, run_dir=run_dir, arch_dir=arch_dir, pinned_root=tmp_path / "p3"
    )
    assert st_fail["terminal_state"] == "FAILED"


def test_pilot_mode_isolates_and_never_mutates_bundle(tmp_path: Path) -> None:
    bundle = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.3" / "A1" / "matched_random"
    cfg_before = (bundle / "training_config.yaml").read_bytes()
    plan = launcher.build_launch_plan(
        arm="A1",
        bundle_dir=bundle,
        data_root=tmp_path / "data",
        logs_root=tmp_path / "A1_pilot_20",
        arch_dir=tmp_path / "A1_pilot_20" / "l1",
        save_steps=500,
        pilot_steps=20,
        verify_bundle=False,
    )
    assert plan["pilot_only"] is True
    assert plan["max_steps"] == 20
    assert plan["config_payload"]["trainer"]["milestones"]["enabled"] is False
    assert plan["config_payload"]["governance"]["pilot_only"] is True
    assert plan["protocol_sha256"] == protocol_digest(plan["config_payload"])
    assert (bundle / "training_config.yaml").read_bytes() == cfg_before


@pytest.mark.parametrize("arm", ("A1", "A2"))
def test_launcher_dry_run_end_to_end_cpu(arm: str, tmp_path: Path) -> None:
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "scripts.v0_3_29m.run_29m_v0_3_scout",
            "--arm",
            arm,
            "--data-root",
            str(tmp_path / "frozen_g2499"),
            "--logs-root",
            str(tmp_path / "logs" / arm),
            "--arch-dir",
            str(tmp_path / "arch" / arm),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        text=True,
    )
    summary = json.loads(out)
    assert summary["pass"] is True
    assert summary["arm"] == arm
    assert any("neobert_scout" in line for line in summary["trainer_dry_run_stdout"])


def test_primary_eval_split_verification_and_stats() -> None:
    plan = yaml.safe_load((REPO_ROOT / "conf" / "v0_3_29m" / "architecture_scout.yaml").read_text(encoding="utf-8"))
    split_info = ev.load_and_verify_locked_split(plan)
    assert len(split_info["locked_eval_pool"]) == 84
    assert len(split_info["legacy_dev"]) == 21
    assert not (set(split_info["locked_eval_pool"]) & set(split_info["legacy_dev"]))
    assert split_info["assignment_sha256"] == plan["evaluation"]["split"]["assignment_sha256"]

    # Synthetic paired subject stats across 84 subjects
    subjs = [f"S{s:03d}" for s in split_info["locked_eval_pool"]]
    a0_s0 = {s: 0.50 for s in subjs}
    a0_fn = {s: 0.60 for s in subjs}
    a1_s0 = {s: 0.50 for s in subjs}
    a1_fn = {s: 0.64 + 0.0005 * (i % 5) for i, s in enumerate(subjs)}
    a2_s0 = {s: 0.50 for s in subjs}
    a2_fn = {s: 0.60 + (0.01 if i % 2 == 0 else -0.01) for i, s in enumerate(subjs)}
    res = ev.compute_paired_contrasts(
        {
            "A0": {"step0": {"per_subject_ba": a0_s0}, "final": {"per_subject_ba": a0_fn}},
            "A1": {"step0": {"per_subject_ba": a1_s0}, "final": {"per_subject_ba": a1_fn}},
            "A2": {"step0": {"per_subject_ba": a2_s0}, "final": {"per_subject_ba": a2_fn}},
        },
        family=("A1", "A2"),
        n_boot=2000,
        seed=20261225,
        practical_margin_pp=1.0,
    )
    assert res["family"] == ["A1-A0", "A2-A0"]
    c1 = res["comparisons"]["A1-A0"]["paired_delta_final_vs_A0"]
    c2 = res["comparisons"]["A2-A0"]["paired_delta_final_vs_A0"]
    assert c1["delta_pp"] > 4.0
    assert c1["holm_p"] < 0.01
    assert c1["equivalence"]["decision"] == "superior"
    assert abs(c2["delta_pp"]) < 0.5
    assert c2["holm_p"] > 0.1
    assert res["comparisons"]["A1-A0"]["paired_gain_delta_vs_A0"]["holm_p"] < 0.01
