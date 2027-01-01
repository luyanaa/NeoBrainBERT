"""Unit tests for NeoBrainBERT-29M v0.2 recipe components and P0/P1 hardening."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from neobert.eeg.checkpoint import _manifest as l2_manifest
from neobert.eeg.masking import EEGMasker
from neobert.eeg.milestones import _write_sha256sums
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective
from neobert.eeg.trainer import build_trainer
from scripts.v0_2_29m.checkpoint_utils import read_l1_metrics, read_l2_trainer_state
from scripts.v0_2_29m.export_spectral_variants import build_spectral_variant_matrix, export_variants
from scripts.v0_2_29m.run_29m_v0_2_main import (
    check_preflight,
    finalize_run_outcome,
    pin_due_checkpoints,
    required_max_checkpoints,
)
from scripts.v0_2_29m.run_29m_v0_2_pilots import (
    evaluate_p4_equivalence,
    evaluate_simple_pilot_acceptance,
    parse_train_log,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_fake_l2(
    ckpt_dir: Path,
    *,
    step: int,
    valid_tokens: int,
    fresh_tokens_total: int = 100,
    total_skipped_steps: int = 0,
    stream_state: dict | None = None,
    use_exposure: bool = True,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ts: dict = {
        "step": step,
        "fresh_tokens_total": fresh_tokens_total,
        "total_skipped_steps": total_skipped_steps,
        "contract": {"world_size": 4, "accumulation": 2},
    }
    if use_exposure:
        ts["exposure"] = {"valid_tokens": valid_tokens}
    if stream_state is not None:
        ts["stream_state"] = stream_state
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(ts, sort_keys=True), encoding="utf-8")
    (ckpt_dir / "weights.bin").write_bytes(f"step-{step}-vt-{valid_tokens}".encode("ascii"))
    mf = l2_manifest(ckpt_dir)
    mf_path = ckpt_dir / "manifest.json"
    mf_path.write_text(json.dumps(mf, sort_keys=True), encoding="utf-8")
    sha = hashlib.sha256(mf_path.read_bytes()).hexdigest()
    (ckpt_dir / "COMMITTED").write_text(sha, encoding="utf-8")
    return ckpt_dir


def _link_latest(run_dir: Path, ckpt_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "latest_checkpoint"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(ckpt_dir)


def _write_fake_l1_final(
    l1_dir: Path,
    *,
    label: str = "T29V2_FINAL",
    step: int,
    valid_tokens: int,
    fresh_valid_tokens: int = 100,
    last_diagnostics: dict | None = None,
) -> Path:
    bundle = l1_dir / label
    bundle.mkdir(parents=True, exist_ok=True)
    diag = {"repr_eff_rank": 42.0, "stem_pr": 12.0} if last_diagnostics is None else last_diagnostics
    metrics = {
        "milestone_label": label,
        "trigger_kind": "final",
        "step": step,
        "valid_tokens": valid_tokens,
        "fresh_valid_tokens": fresh_valid_tokens,
        "last_diagnostics": diag,
    }
    (bundle / "metrics.json").write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")
    _write_sha256sums(bundle)
    return bundle


def _tiny_full_cfg(tmp_path: Path, **opt_overrides):
    opt = {
        "lr": 0.0005,
        "stem_linear_lr_scale": 0.25,
        "stem_conv_lr_scale": 1.0,
        "stem_spectral_lr_scale": 0.5,
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 0.05,
    }
    opt.update(opt_overrides)
    return {
        "model": {
            "model_type": "neobert",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 128,
            "stem_type": "hybrid",
            "layer_types": ["t", "s"],
            "use_spd": False,
            "use_legendre": False,
            "use_query_unification": False,
            "optimization": {
                "sparse_stem": False,
                "sparse_spatial_attention": False,
                "sparse_temporal_attention": False,
                "fused_swiglu": False,
                "native_rmsnorm": False,
            },
        },
        "objective": {
            "depths": [1, 2],
            "predictor_size": 16,
            "jepa_weight": 1.0,
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.0,
            "jepa_loss_type": "smooth_l1",
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.4,
            "end_channel_ratio": 0.4,
        },
        "optimizer": opt,
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 5,
            "decay_steps": 40,
            "final_ratio": 0.1,
        },
        "trainer": {
            "max_steps": 40,
            "grad_clip": 1.0,
            "mixed_precision": "no",
            "log_interval": 1,
            "eval_interval": 0,
            "save_steps": 0,
            "seed": 42,
            "output_dir": str(tmp_path / "run"),
        },
    }


def test_branch_param_groups_and_proportional_cosine_including_resume(tmp_path: Path):
    cfg = _tiny_full_cfg(tmp_path)
    acc = Accelerator(cpu=True)
    tr = build_trainer(cfg, accelerator=acc)
    names = {tr.group_names[i]: i for i in tr.group_names}
    assert set(names) == {
        "encoder_decay",
        "stem_linear_decay",
        "stem_conv_decay",
        "stem_spectral_decay",
        "head_decay",
        "no_decay",
    }
    assert names["encoder_decay"] == 0
    proj_bias = tr.objective.trunk.stem.proj.bias
    proj_weight = tr.objective.trunk.stem.proj.weight
    no_decay_ids = {id(p) for p in tr.optimizer.param_groups[names["no_decay"]]["params"]}
    lin_ids = {id(p) for p in tr.optimizer.param_groups[names["stem_linear_decay"]]["params"]}
    assert id(proj_bias) in no_decay_ids and id(proj_bias) not in lin_ids
    assert id(proj_weight) in lin_ids
    assert tr.optimizer.param_groups[names["no_decay"]]["weight_decay"] == 0.0
    assert tr.optimizer.param_groups[names["stem_linear_decay"]]["weight_decay"] == 0.05

    tr._apply_head_lr()
    for step in range(41):
        base = tr.optimizer.param_groups[0]["lr"]
        lin = tr.optimizer.param_groups[names["stem_linear_decay"]]["lr"]
        conv = tr.optimizer.param_groups[names["stem_conv_decay"]]["lr"]
        spec = tr.optimizer.param_groups[names["stem_spectral_decay"]]["lr"]
        nd = tr.optimizer.param_groups[names["no_decay"]]["lr"]
        assert math.isclose(lin, base * 0.25, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        assert math.isclose(conv, base * 1.00, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        assert math.isclose(spec, base * 0.50, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        assert math.isclose(nd, base * 1.00, rel_tol=1e-6, abs_tol=1e-12), f"step {step}"
        if step == 5:
            assert math.isclose(base, 0.0005, rel_tol=1e-5)
        if step == 40:
            assert math.isclose(base, 0.00005, rel_tol=1e-5)
        tr.scheduler.step()
        tr._apply_head_lr()

    tr2 = build_trainer(cfg, accelerator=Accelerator(cpu=True))
    tr2.scheduler.step()
    tr2.scheduler.step()
    tr2._apply_head_lr()
    expected_base = tr2.optimizer.param_groups[0]["lr"]
    sd_opt = tr2.optimizer.state_dict()
    sd_sched = tr2.scheduler.state_dict()
    tr3 = build_trainer(cfg, accelerator=Accelerator(cpu=True))
    tr3.optimizer.load_state_dict(sd_opt)
    tr3.scheduler.load_state_dict(sd_sched)
    tr3._apply_head_lr()
    assert math.isclose(tr3.optimizer.param_groups[0]["lr"], expected_base, rel_tol=1e-6)
    assert math.isclose(tr3.optimizer.param_groups[names["stem_linear_decay"]]["lr"], expected_base * 0.25, rel_tol=1e-6)
    assert math.isclose(tr3.optimizer.param_groups[names["stem_spectral_decay"]]["lr"], expected_base * 0.50, rel_tol=1e-6)


def test_default_off_two_group_parity(tmp_path: Path):
    cfg = _tiny_full_cfg(tmp_path, stem_linear_lr_scale=1.0, stem_conv_lr_scale=1.0, stem_spectral_lr_scale=1.0)
    tr = build_trainer(cfg, accelerator=Accelerator(cpu=True))
    assert len(tr.optimizer.param_groups) == 2
    masker = EEGMasker(span_choices=(3, 4, 5), span_prob=1.0, channel_prob=0.0, bilateral_prob=0.0, spatial_prob=0.0, channel_consistent=True)
    valid = torch.ones(4, 16, 6, dtype=torch.bool)
    _ = masker(valid, 0.5, 0.0, generator=torch.Generator().manual_seed(1))
    assert masker.last_jepa_mask is None
    assert masker.last_mask_modes is None


def test_mixed_70_20_10_guard_mask_and_panel_c_metrics():
    masker = EEGMasker(
        span_choices=(3, 4, 5),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        spatial_prob=0.0,
        channel_consistent=True,
        guard_span_prob=0.20,
        long_span_prob=0.10,
        long_span_choices=(6, 7, 8),
        guard_gap_width=1,
    )
    gen = torch.Generator().manual_seed(2027)
    counts = {0: 0, 1: 0, 2: 0}
    saw_guard_rows = False
    for _ in range(100):
        valid = torch.ones(10, 30, 6, dtype=torch.bool)
        coords = torch.zeros(10, 30, 6, 4)
        m = masker(valid, 0.5, 0.0, generator=gen, coords=coords)
        jm = masker.last_jepa_mask
        modes = masker.last_mask_modes
        assert jm is not None and modes is not None
        assert masker.last_guard_fallback_ratio == 0.0
        assert not (jm & ~m).any()
        assert math.isclose(sum(masker.last_mode_sample_fractions), 1.0, abs_tol=1e-6)
        assert math.isclose(sum(masker.last_mode_target_fractions), 1.0, abs_tol=1e-6)
        assert masker.last_effective_target_tokens == int(jm.sum().item())
        if masker.last_guard_has_rows:
            saw_guard_rows = True
            assert masker.last_guard_min_context_dist_min >= 2.0
        vis = valid & ~m
        for b in range(10):
            mid = int(modes[b].item())
            counts[mid] += 1
            if mid == 1:
                vis_t = torch.nonzero(vis[b].any(dim=-1), as_tuple=False).squeeze(-1)
                tgt_t = torch.nonzero(jm[b].any(dim=-1), as_tuple=False).squeeze(-1)
                assert tgt_t.numel() > 0
                for t in tgt_t.tolist():
                    assert int((vis_t - t).abs().min().item()) >= 2
            else:
                assert torch.equal(jm[b], m[b] & valid[b])
    assert saw_guard_rows
    tot = sum(counts.values())
    assert 0.62 <= counts[0] / tot <= 0.78
    assert 0.14 <= counts[1] / tot <= 0.26
    assert 0.05 <= counts[2] / tot <= 0.15

    ms = masker(torch.ones(12, 3, 4, dtype=torch.bool), 0.67, 0.0, generator=gen)
    assert masker.last_jepa_mask is not None and masker.last_jepa_mask.flatten(1).any(dim=1).all()
    assert not (masker.last_jepa_mask & ~ms).any()

    torch.manual_seed(3)
    cfg = EEGModelConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
        patch_len=128, stem_type="hybrid", layer_types=("t", "s"),
        use_spd=False, use_legendre=False, use_query_unification=False,
        optimization={"sparse_stem": False, "sparse_spatial_attention": False, "sparse_temporal_attention": False, "fused_swiglu": False, "native_rmsnorm": False},
    )
    trunk = EEGNeoBERT(cfg)
    obj = EEGPretrainObjective(trunk, hidden_size=32, depths=(1, 2), patch_len=128, predictor_size=16, sigreg_weight=0.0)
    patches = torch.randn(3, 12, 6, 128)
    coords = torch.zeros(3, 12, 6, 4)
    valid = torch.ones(3, 12, 6, dtype=torch.bool)
    mask = torch.zeros(3, 12, 6, dtype=torch.bool)
    mask[:, 3:8, :] = True
    jepa_m = mask.clone()
    jepa_m[1, 3, :] = False
    jepa_m[1, 7, :] = False
    modes = torch.tensor([0, 1, 2], dtype=torch.long)
    out = obj(EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid, jepa_mask=jepa_m, mask_modes=modes), compute_diagnostics=True)
    for k in (
        "jepa_loss_orig", "jepa_loss_guard", "jepa_loss_long",
        "mask_tokens_orig", "mask_tokens_guard", "mask_tokens_long",
        "stem_e_iso", "stem_pr", "stem_top1_energy", "stem_dc_share",
        "stem_mu_share", "stem_beta_share", "stem_edge_share",
        "stem_linear_rms", "stem_conv_rms", "stem_spectral_rms",
    ):
        assert k in out and torch.isfinite(out[k]), f"bad key {k}"
    assert float(out["stem_linear_rms"].item()) > 0.0
    assert float(out["stem_conv_rms"].item()) > 0.0
    assert float(out["stem_spectral_rms"].item()) > 0.0
    assert float(out["mask_tokens_orig"].item()) == 5 * 6
    assert float(out["mask_tokens_guard"].item()) == 3 * 6
    assert float(out["mask_tokens_long"].item()) == 5 * 6
    assert 0.0 <= float(out["stem_mu_share"].item()) <= 1.0
    assert 0.0 <= float(out["stem_beta_share"].item()) <= 1.0
    assert 0.0 <= float(out["stem_top1_energy"].item()) <= 1.0
    out["loss"].backward()


def test_p0_1_strict_l1_and_l2_readers_and_pinning(tmp_path: Path):
    run_dir = tmp_path / "run"
    pinned_root = tmp_path / "pinned_l2"
    ckpt = _write_fake_l2(
        run_dir / "checkpoints" / "checkpoint_00005000_abc",
        step=5000,
        valid_tokens=1_000_000_000,
        fresh_tokens_total=950_000_000,
        stream_state={"snapshot_pin_id": "checkpoint_00005000_abc", "stream_state": "training"},
    )
    _link_latest(run_dir, ckpt)
    info = read_l2_trainer_state(ckpt, verify=True)
    assert info["step"] == 5000
    assert info["valid_tokens"] == 1_000_000_000
    assert info["snapshot_pin_id"] == "checkpoint_00005000_abc"

    pinned: set[str] = set()
    newly = pin_due_checkpoints(run_dir, pinned_root, pinned, verify=True)
    assert newly == ["1000M"]
    assert (pinned_root / "l2_1000M_step_005000").is_dir()
    mf = json.loads((pinned_root / "pinned_l2_manifest.json").read_text(encoding="utf-8"))
    assert mf["pins"]["1000M"]["valid_tokens"] == 1_000_000_000
    assert mf["pins"]["1000M"]["source_exists"] is True

    # Missing exposure.valid_tokens MUST raise instead of returning 0.
    bad_ckpt = _write_fake_l2(tmp_path / "bad_ckpt", step=10, valid_tokens=0, use_exposure=False)
    with pytest.raises(KeyError):
        read_l2_trainer_state(bad_ckpt, verify=True)

    # L1 reader reads top-level valid_tokens independently.
    l1_b = _write_fake_l1_final(tmp_path / "l1", step=5000, valid_tokens=1_000_000_000, fresh_valid_tokens=950_000_000)
    l1_info = read_l1_metrics(l1_b, verify=True)
    assert l1_info["valid_tokens"] == 1_000_000_000 and l1_info["step"] == 5000


def test_p0_2_v0_2_yaml_configs_and_max_checkpoints():
    safe = yaml.safe_load((REPO_ROOT / "conf" / "v0_2_29m" / "pretrain_29m_v0_2_safe.yaml").read_text(encoding="utf-8"))
    guard = yaml.safe_load((REPO_ROOT / "conf" / "v0_2_29m" / "pretrain_29m_v0_2_guard.yaml").read_text(encoding="utf-8"))
    unscaled = yaml.safe_load((REPO_ROOT / "conf" / "v0_2_29m" / "pretrain_29m_v0_2_unscaled.yaml").read_text(encoding="utf-8"))
    for data in (safe, guard, unscaled):
        assert data["model"]["hidden_size"] == 448
        assert data["model"]["num_hidden_layers"] == 12
        assert data["model"]["num_attention_heads"] == 7
        assert data["scheduler"]["decay_steps"] == data["trainer"]["max_steps"]
        assert data["trainer"]["max_checkpoints"] == 32
        assert data["trainer"]["save_steps"] == 500
        assert data["trainer"]["strict_resume"] is True
        assert data["trainer"]["step_telemetry"] is True
        assert data["data"]["data_seed"] == 42 and data["data"]["augment_seed"] == 42
        assert len(data["trainer"]["milestones"]["thresholds"]) == 28
    assert safe["optimizer"]["stem_linear_lr_scale"] == 0.25 and safe["optimizer"]["stem_spectral_lr_scale"] == 0.5
    assert guard["optimizer"]["stem_linear_lr_scale"] == 0.25 and guard["optimizer"]["stem_spectral_lr_scale"] == 0.5
    assert unscaled["optimizer"]["stem_linear_lr_scale"] == 1.0
    assert unscaled["optimizer"]["stem_conv_lr_scale"] == 1.0
    assert unscaled["optimizer"]["stem_spectral_lr_scale"] == 1.0
    assert safe["masking"]["guard_span_prob"] == 0.0 and safe["masking"]["long_span_prob"] == 0.0
    assert guard["masking"]["guard_span_prob"] == 0.20 and guard["masking"]["long_span_prob"] == 0.10
    assert unscaled["masking"]["guard_span_prob"] == 0.0 and unscaled["masking"]["long_span_prob"] == 0.0
    assert required_max_checkpoints(11000, 500) == 26


def test_p0_3_main_terminal_states_and_final_guard(tmp_path: Path):
    run_dir = tmp_path / "run"
    arch_dir = tmp_path / "l1"
    pinned_root = tmp_path / "pinned_l2"

    # Preflight refuses --resume on empty dir.
    with pytest.raises(FileNotFoundError):
        check_preflight(run_dir, arch_dir, resume=True)

    # Failed Run 1 (rc=1, step=5000) -> FAILED, NO l2_FINAL.
    ckpt_5k = _write_fake_l2(run_dir / "checkpoints" / "checkpoint_00005000_a", step=5000, valid_tokens=1_000_000_000)
    _link_latest(run_dir, ckpt_5k)
    st1 = finalize_run_outcome(rc=1, max_steps=11000, run_dir=run_dir, arch_dir=arch_dir, pinned_root=pinned_root)
    assert st1["terminal_state"] == "FAILED"
    assert not (pinned_root / "l2_FINAL").exists()

    # Preflight refuses fresh run in non-empty dir.
    with pytest.raises(FileExistsError):
        check_preflight(run_dir, arch_dir, resume=False)
    # Preflight allows --resume when valid L2 exists.
    assert check_preflight(run_dir, arch_dir, resume=True)["step"] == 5000

    # Resumed Run 2 (rc=0, step=11000, matching L1 FINAL) -> COMPLETED, publishes l2_FINAL.
    ckpt_11k = _write_fake_l2(run_dir / "checkpoints" / "checkpoint_00011000_b", step=11000, valid_tokens=2_200_000_000)
    _link_latest(run_dir, ckpt_11k)
    _write_fake_l1_final(arch_dir, step=11000, valid_tokens=2_200_000_000)
    st2 = finalize_run_outcome(rc=0, max_steps=11000, run_dir=run_dir, arch_dir=arch_dir, pinned_root=pinned_root)
    assert st2["terminal_state"] == "COMPLETED"
    assert st2["published_l2_final"] is True
    assert read_l2_trainer_state(pinned_root / "l2_FINAL", verify=True)["step"] == 11000

    # Pre-existing mismatched l2_FINAL (step 5000) -> MUST raise RuntimeError!
    run_bad = tmp_path / "run_bad"
    arch_bad = tmp_path / "l1_bad"
    pin_bad = tmp_path / "pin_bad"
    _write_fake_l2(pin_bad / "l2_FINAL", step=5000, valid_tokens=1_000_000_000)
    c11 = _write_fake_l2(run_bad / "checkpoints" / "checkpoint_00011000_c", step=11000, valid_tokens=2_200_000_000)
    _link_latest(run_bad, c11)
    _write_fake_l1_final(arch_bad, step=11000, valid_tokens=2_200_000_000)
    with pytest.raises(RuntimeError, match="mismatches"):
        finalize_run_outcome(rc=0, max_steps=11000, run_dir=run_bad, arch_dir=arch_bad, pinned_root=pin_bad)

    # DATA_EXHAUSTED (rc=0, step=8000 < 11000, stream_state='eof') -> independent pin, NO l2_FINAL.
    run_eof = tmp_path / "run_eof"
    arch_eof = tmp_path / "l1_eof"
    pin_eof = tmp_path / "pin_eof"
    ceof = _write_fake_l2(
        run_eof / "checkpoints" / "checkpoint_00008000_e",
        step=8000, valid_tokens=1_600_000_000,
        stream_state={"stream_state": "eof"},
    )
    _link_latest(run_eof, ceof)
    st_eof = finalize_run_outcome(rc=0, max_steps=11000, run_dir=run_eof, arch_dir=arch_eof, pinned_root=pin_eof)
    assert st_eof["terminal_state"] == "DATA_EXHAUSTED"
    assert not (pin_eof / "l2_FINAL").exists()
    assert (pin_eof / "l2_DATA_EXHAUSTED_step_008000").is_dir()


def test_p0_4_pilot_acceptance_rejects_empty_and_nan(tmp_path: Path):
    empty_log = tmp_path / "empty.log"
    empty_log.write_text("", encoding="utf-8")
    parsed_empty = parse_train_log(empty_log)
    acc_empty = evaluate_simple_pilot_acceptance(
        rc=0, expected_steps=100, parsed=parsed_empty,
        l1_dir=tmp_path / "no_l1", run_dir=tmp_path / "no_run",
        expected_scales={"encoder_decay": 1.0, "no_decay": 1.0},
    )
    assert acc_empty["ok"] is False
    assert acc_empty["checks"]["has_log_rows"] is False
    assert acc_empty["checks"]["l1_final_valid"] is False

    nan_log = tmp_path / "nan.log"
    nan_log.write_text(
        "[step 20/100] loss=nan jepa=0.5 vicreg=0.0 sigreg=0.1 eff_rank=10.0 std_min=0.1 gn=inf skip=0 tok/s=1000\n",
        encoding="utf-8",
    )
    parsed_nan = parse_train_log(nan_log)
    assert len(parsed_nan["nonfinite_log_lines"]) == 1
    assert len(parsed_nan["anomaly_lines"]) >= 1
    acc_nan = evaluate_simple_pilot_acceptance(
        rc=0, expected_steps=100, parsed=parsed_nan,
        l1_dir=tmp_path / "no_l1", run_dir=tmp_path / "no_run",
        expected_scales={"encoder_decay": 1.0, "no_decay": 1.0},
    )
    assert acc_nan["ok"] is False
    assert acc_nan["checks"]["no_nonfinite_log_lines"] is False


class _DeterministicTinyDataset(Dataset):
    def __init__(self, n: int = 24):
        g = torch.Generator().manual_seed(123)
        self.patches = torch.randn(n, 8, 4, 128, generator=g)
        self.coords = torch.zeros(n, 8, 4, 4)
        self.valid = torch.ones(n, 8, 4, dtype=torch.bool)

    def __len__(self) -> int:
        return self.patches.shape[0]

    def __getitem__(self, idx: int):
        return {
            "patches": self.patches[idx],
            "coords": self.coords[idx],
            "valid": self.valid[idx],
            "window_uids": torch.tensor(idx, dtype=torch.long),
        }


def test_p0_5_true_interrupt_resume_equivalence_and_telemetry(tmp_path: Path):
    def _make_cfg(out_dir: Path, l1_dir: Path, *, resume: bool = False, stop_after_step=None):
        cfg = _tiny_full_cfg(tmp_path)
        cfg["scheduler"]["warmup_steps"] = 2
        cfg["scheduler"]["decay_steps"] = 6
        cfg["trainer"].update({
            "max_steps": 6,
            "save_steps": 3,
            "log_interval": 2,
            "resume": resume,
            "strict_resume": True,
            "step_telemetry": True,
            "step_telemetry_every_step": True,
            "update_norm_interval": 3,
            "output_dir": str(out_dir),
            "milestones": {
                "enabled": True,
                "prefix": "T29V2_T",
                "dir": str(l1_dir),
                "trigger_on": ["total"],
                "export_step0": True,
                "export_final": True,
                "thresholds": [0],
            },
        })
        if stop_after_step is not None:
            cfg["trainer"]["stop_after_step"] = stop_after_step
        return cfg

    # strict_resume=True on empty dir MUST fail loudly.
    empty_cfg = _make_cfg(tmp_path / "empty_run", tmp_path / "empty_l1", resume=True)
    tr_empty = build_trainer(empty_cfg, accelerator=Accelerator(cpu=True))
    with pytest.raises(FileNotFoundError, match="strict_resume"):
        tr_empty.fit(DataLoader(_DeterministicTinyDataset(), batch_size=4, shuffle=False))

    # Continuous 6-step run
    cont_dir, cont_l1 = tmp_path / "cont_run", tmp_path / "cont_l1"
    torch.manual_seed(42)
    tr_c = build_trainer(_make_cfg(cont_dir, cont_l1), accelerator=Accelerator(cpu=True))
    assert tr_c.fit(DataLoader(_DeterministicTinyDataset(), batch_size=4, shuffle=False)) == 6

    # Verify telemetry recorded all 6 groups, FP32 update_rel_norm, and branch RMS
    t_rows = [json.loads(line) for line in (cont_dir / "step_telemetry.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["step"] for r in t_rows] == [1, 2, 3, 4, 5, 6]
    assert set(t_rows[0]["lr_by_group"]) == {
        "encoder_decay", "stem_linear_decay", "stem_conv_decay", "stem_spectral_decay", "head_decay", "no_decay"
    }
    assert t_rows[0]["update_rel_norm_by_group"]["stem_linear_decay"] > 0.0
    assert t_rows[0]["branch_rms"]["stem_linear_rms"] > 0.0

    # Interrupted Phase A (stop_after_step=3) -> no *_FINAL
    res_dir, res_l1 = tmp_path / "res_run", tmp_path / "res_l1"
    torch.manual_seed(42)
    tr_a = build_trainer(_make_cfg(res_dir, res_l1, stop_after_step=3), accelerator=Accelerator(cpu=True))
    assert tr_a.fit(DataLoader(_DeterministicTinyDataset(), batch_size=4, shuffle=False)) == 3
    assert tr_a.exited_preempted is True
    assert not list(res_l1.glob("*_FINAL"))
    st_a = read_l2_trainer_state(Path((res_dir / "latest_checkpoint").resolve()), verify=True)
    assert st_a["step"] == 3 and st_a["valid_tokens"] > 0

    # Phase B strict resume (NO resume_ignore_fingerprint!) -> step 6
    torch.manual_seed(42)
    tr_b = build_trainer(_make_cfg(res_dir, res_l1, resume=True), accelerator=Accelerator(cpu=True))
    assert tr_b.fit(DataLoader(_DeterministicTinyDataset(), batch_size=4, shuffle=False)) == 6

    equiv = evaluate_p4_equivalence(
        cont_run_dir=cont_dir,
        cont_l1_dir=cont_l1,
        res_run_dir=res_dir,
        res_l1_dir=res_l1,
        st_a=st_a,
        rc_cont=0,
        rc_a=0,
        rc_b=0,
        expected_steps=6,
        pause_step=3,
    )
    assert equiv["ok"] is True, json.dumps(equiv, indent=2)
    assert equiv["param_diffs"]["student.safetensors"]["max_abs"] < 1e-5
    assert equiv["param_diffs"]["teacher_ema.safetensors"]["max_abs"] < 1e-5
    assert equiv["param_diffs"]["predictor.safetensors"]["max_abs"] < 1e-5
    # Verify 3-budget telemetry & exact cumulative effective target tokens across resume.
    assert t_rows[0]["mask_metrics"]["rank0_step_effective_target_tokens"] > 0
    assert t_rows[-1]["gpu_hours_total"] > 0.0
    cont_l2 = read_l2_trainer_state(Path((cont_dir / "latest_checkpoint").resolve()), verify=True)
    res_l2 = read_l2_trainer_state(Path((res_dir / "latest_checkpoint").resolve()), verify=True)
    assert cont_l2["effective_target_tokens_total"] > 0
    assert cont_l2["effective_target_tokens_total"] == res_l2["effective_target_tokens_total"]
    assert cont_l2["wall_seconds_total"] > 0.0


def test_backup_stage_only_slash_prefix_and_pinned_l2(tmp_path: Path):
    from scripts.v0_2_29m.backup_29m_v0_2_private import _stage_bundle_tree

    arch_dir = tmp_path / "l1_safe"
    _write_fake_l1_final(arch_dir, step=10, valid_tokens=2000)
    pinned_dir = tmp_path / "pinned_l2"
    _write_fake_l2(pinned_dir / "l2_FINAL", step=10, valid_tokens=2000)
    (pinned_dir / "pinned_l2_manifest.json").write_text(
        json.dumps({"pins": {"FINAL": {"source_ckpt_dir": "/root/autodl-tmp/x"}}}),
        encoding="utf-8",
    )
    stage_root = tmp_path / "v0.2_safe_s42_upload_stage"
    info = _stage_bundle_tree(arch_dir, stage_root, pinned_l2_dir=pinned_dir)
    assert info["root_path_leaks"] == 0
    assert info["pinned_l2"]["n_pinned_l2"] == 1
    assert (stage_root / "pinned_l2" / "l2_FINAL" / "COMMITTED").is_file()
    mf_txt = (stage_root / "pinned_l2" / "pinned_l2_manifest.json").read_text(encoding="utf-8")
    assert "/root/" not in mf_txt


def test_export_spectral_variants_roundtrip(tmp_path: Path):
    torch.manual_seed(5)
    w = torch.randn(64, 32, dtype=torch.float32)
    bundle = tmp_path / "b"
    bundle.mkdir()
    save_file({"stem.proj.weight": w}, str(bundle / "student.safetensors"))
    orig_bytes = (bundle / "student.safetensors").read_bytes()
    meta = export_variants(bundle, write_safetensors=True)
    assert (bundle / "student.safetensors").read_bytes() == orig_bytes
    assert meta["variants"]["gamma_100"]["max_abs_vs_raw"] < 1e-6
    assert abs(meta["variants"]["gamma_000"]["cond"] - 1.0) < 1e-6
    assert (bundle / "student_gamma_050.safetensors").is_file()
    assert (bundle / "student_gamma_000.safetensors").is_file()
    w_p2, _, st_p2 = build_spectral_variant_matrix(w.numpy(), 0.5)
    assert abs(st_p2["frob_norm"] - float(np.linalg.norm(w.numpy()))) < 1e-6
    assert np.isfinite(w_p2).all()
