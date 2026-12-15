"""Tests for round-4 interchange utilities."""
from pathlib import Path

import pytest
import torch
import yaml

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.stem import PatchStem
from scripts import sadl_interchange as ix
from scripts import sadl_pilot as pilot
from scripts import sadl_routing as routing
from scripts.sadl_transmission import (
    TARGET_GROUPS,
    TARGET_SLICES,
    _collect_split,
    _window_targets,
)

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "logs/eeg/kaggle_sadl_routing/S0_0500.pt"
TINY_MODEL = dict(
    model_type="neobert",
    hidden_size=192,
    num_hidden_layers=6,
    num_attention_heads=6,
    intermediate_size=768,
    patch_len=128,
    stem_type="hybrid",
    stem_conv_kernels=(3, 7, 15),
    dropout=0.0,
)


def tiny_trunk(seed=0):
    torch.manual_seed(seed)
    cfg = dict(TINY_MODEL)
    cfg.pop("model_type", None)
    return EEGNeoBERT(EEGModelConfig(**cfg)).eval()


def synth_batch(batch_size=2, times=30, channels=64, patch=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "patches": torch.randn(batch_size, times, channels, patch, generator=g) * 0.02,
        "coords": torch.randn(batch_size, times, channels, 4, generator=g),
        "valid": torch.ones(batch_size, times, channels, dtype=torch.bool),
    }


def test_load_trunk_state_shape_and_dtype():
    if not SNAPSHOT.exists():
        pytest.skip("round-3 snapshot not present")
    state = ix.load_trunk_state(SNAPSHOT)
    assert len(state) == 112
    assert all(v.dtype == torch.float32 for v in state.values())
    assert "stem.proj.weight" in state
    assert "encoder.layers.0.attn.qkv.weight" in state or any(
        k.startswith("encoder.layers.0.") for k in state
    )
    assert "norm.weight" in state
    # no teacher keys leak in
    assert not any(k.startswith("target.") for k in state)


def test_trunk_state_dict_partition_is_total():
    a = {f"stem.x{i}": torch.tensor([float(i)]) for i in range(2)}
    a.update({"encoder.e": torch.tensor([1.0]), "norm.weight": torch.tensor([1.0]),
              "mask_token": torch.tensor([1.0])})
    b = {k: v + 10 for k, v in a.items()}
    states = {"S0": a, "d75": b}
    out = ix.trunk_state_dict(states, "d75", "S0")
    # stem from donor d75, everything else from recipient S0
    for key in a:
        if key.startswith("stem."):
            assert torch.equal(out[key], b[key])
        else:
            assert torch.equal(out[key], a[key])
    assert set(out) == set(a)


def test_branch_state_dict_groups():
    keys = [
        "stem.proj.weight", "stem.conv_branches.0.weight", "stem.conv_proj.weight",
        "stem.spec_norm.weight", "stem.spec_proj.weight", "stem.norm.weight",
        "encoder.layers.0.attn.qkv.weight",
    ]
    a = {k: torch.zeros(2) for k in keys}
    b = {k: torch.ones(2) for k in keys}
    states = {"S0": a, "d75": b}
    out = ix.branch_state_dict(states, "S0", {"fft": "d75", "conv": "d75"})
    for key in keys:
        donor = key.startswith(("stem.spec_", "stem.conv_"))
        expect = b[key] if donor else a[key]
        assert torch.equal(out[key], expect), key
    with pytest.raises(ValueError):
        ix.branch_state_dict(states, "S0", {"bogus": "d75"})


def test_interface_stem_transform_matches_manual():
    torch.manual_seed(0)
    stem = PatchStem(patch_len=128, hidden_size=64, stem_type="hybrid").eval()
    rot = torch.linalg.qr(torch.randn(64, 64))[0]
    wrapped = ix.InterfaceStem(stem, rotation=rot, scale=2.0)
    tokens = torch.randn(2, 32, 128)
    with torch.no_grad():
        manual = stem(tokens) @ rot * 2.0
        out = wrapped(tokens)
    assert torch.allclose(out, manual, atol=1e-6)
    # orthogonal rotation preserves token norms exactly
    wrapped_q = ix.InterfaceStem(stem, rotation=rot)
    with torch.no_grad():
        base = stem(tokens)
        rotated = wrapped_q(tokens)
    assert torch.allclose(base.norm(dim=-1), rotated.norm(dim=-1), atol=1e-5)


def test_fit_interface_recovers_scale_and_rotation():
    torch.manual_seed(0)
    donor = PatchStem(patch_len=128, hidden_size=64, stem_type="hybrid").eval()
    rot = torch.linalg.qr(torch.randn(64, 64))[0]
    batches = [synth_batch(seed=1), synth_batch(seed=2)]

    class Transformed(torch.nn.Module):
        def __init__(self, inner, rot=None, scale=1.0):
            super().__init__()
            self.inner, self.rot, self.scale = inner, rot, scale

        def forward(self, tokens, grid=None):
            out = self.inner(tokens, grid=grid)
            if self.rot is not None:
                out = out @ self.rot
            return out * self.scale

    # pure-scale recipient: RMS-ratio scale estimate must be exact
    scaled = Transformed(donor, scale=2.0)
    fit = ix.fit_interface(donor, scaled, batches, "cpu", "scale")
    assert fit["scale"] == pytest.approx(2.0, rel=1e-4)
    assert fit["relative_residual_fit"] < 1e-4
    # pure-rotation recipient: procrustes rotation must undo it exactly
    rotated = Transformed(donor, rot=rot)
    fitp = ix.fit_interface(donor, rotated, batches, "cpu", "procrustes")
    assert fitp["rotation_orthogonality_deviation"] < 1e-4
    assert fitp["relative_residual_fit"] < 1e-4
    assert fitp["relative_residual_raw"] > 0.1
    fitr = ix.fit_interface(donor, scaled, batches, "cpu", "raw")
    assert fitr["rotation"] is None and fitr["scale_value"] is None


def test_fit_interface_uses_calibration_row_alignment():
    torch.manual_seed(0)
    stem = PatchStem(patch_len=128, hidden_size=64, stem_type="hybrid").eval()
    batches = [synth_batch(seed=3)]
    fit = ix.fit_interface(stem, stem, batches, "cpu", "procrustes")
    # identical stems: rotation ~ identity, residual ~ 0
    assert fit["relative_residual_fit"] < 1e-5
    assert fit["rotation_frobenius_deviation"] < 1e-2


def test_collect_features_matches_round3_collect_split():
    """Same trunk/batches/seeds must reproduce round-3 collections bitwise."""
    torch.manual_seed(0)
    trunk = tiny_trunk()
    batches = [synth_batch(seed=10), synth_batch(seed=11)]
    ref = _collect_split(trunk, batches, 256.0, 13)
    mine = ix.collect_features(trunk, batches, "cpu", max_tokens=4096, seed_offset=13)
    assert mine["windows"] == ref["windows"]
    assert mine["valid_tokens"] == ref["valid_tokens"]
    assert mine["sampled_tokens"] == ref["sampled_tokens"]
    for ours, theirs in (("stem", "stem"), ("block2", "states_2"), ("last", "last")):
        assert torch.equal(mine["rows"][ours], ref["rows"][theirs])
        assert torch.equal(mine["res_t"][ours], ref["res_t"][theirs])
        assert torch.equal(mine["res_s"][ours], ref["res_s"][theirs])
        assert torch.equal(mine["features"][ours]["mean"], ref["features"][theirs]["mean"])
        assert torch.equal(mine["features"][ours]["lateralized"], ref["features"][theirs]["lateralized"])
        for key in ("total", "temporal", "spatial"):
            assert mine["energy"][ours][key] == pytest.approx(ref["energy"][theirs][key])
    assert torch.equal(mine["targets"], ref["targets"])
    # additional block taps are populated
    assert mine["rows"]["block0"] is not None
    assert mine["rows"]["block5"] is not None


def test_collect_features_target_rows_align_with_windows():
    torch.manual_seed(0)
    trunk = tiny_trunk()
    batches = [synth_batch(batch_size=3, seed=20)]
    out = ix.collect_features(trunk, batches, "cpu", seed_offset=0)
    n = out["windows"]
    assert out["targets"].shape[0] == n
    assert out["features"]["stem"]["mean"].shape[0] == n
    assert out["features"]["stem"]["lateralized"].shape[1] == 4 * 192


def test_ridge_roundtrip_and_auc():
    torch.manual_seed(0)
    x = torch.randn(200, 32, dtype=torch.float64)
    w = torch.randn(32, 1, dtype=torch.float64)
    y = x @ w + 0.01 * torch.randn(200, 1, dtype=torch.float64)
    model = ix.ridge_fit(x[:150], y[:150])
    pred = ix.ridge_apply(model, x[150:])
    r2 = ix.r2_scores(pred, y[150:], model["y_mean"])[0]
    assert r2 > 0.95
    labels = torch.tensor([0.0] * 50 + [1.0] * 50, dtype=torch.float64)
    scores = torch.cat([torch.randn(50) - 1, torch.randn(50) + 1])
    auc = ix.auc_score(scores, labels)
    assert auc is not None and auc > 0.9
    assert ix.auc_score(scores, torch.ones(100, dtype=torch.float64)) is None


def test_classification_metrics():
    torch.manual_seed(0)
    x = torch.randn(160, 16, dtype=torch.float64)
    labels = (x[:, :1] + 0.1 * torch.randn(160, 1, dtype=torch.float64) > 0).double()
    model = ix.ridge_fit(x[:100], labels[:100])
    out = ix.classification_metrics(model, x[100:], labels[100:])
    assert out["auc"] is not None and out["auc"] > 0.8
    assert 0.0 <= out["accuracy"] <= 1.0
    assert out["pearson"] is not None


def test_spectral_sensitivity_jacobian_matches_finite_difference():
    torch.manual_seed(0)
    stem = PatchStem(patch_len=128, hidden_size=64, stem_type="hybrid").eval()
    samples = torch.randn(8, 128) * 0.02
    out = ix.spectral_sensitivity(stem, samples, "cpu")
    cols = torch.tensor(out["sensitivity_per_bin"])
    assert cols.shape == (65,)
    assert torch.all(cols > 0)
    # finite-difference check of the total sensitivity scale at one bin
    x = samples[:1].double()
    # finite difference in float64 with a dtype-copied module
    stem64 = PatchStem(patch_len=128, hidden_size=64, stem_type="hybrid").double().eval()
    stem64.load_state_dict({k: v.double() for k, v in stem.state_dict().items()})
    with torch.no_grad():
        base_c = stem64.proj(x)
        conv_in = x.reshape(1, 1, 128)
        pooled = []
        for branch in stem64.conv_branches:
            feat = torch.nn.functional.gelu(branch(conv_in))
            pooled.append(feat.mean(dim=-1))
            pooled.append(feat.amax(dim=-1))
        base_c = base_c + stem64.conv_proj(torch.cat(pooled, dim=-1))
    eps = 1e-4
    spec0 = torch.log1p(torch.fft.rfft(x, dim=-1).abs())
    bin_idx = 10
    plus = spec0.clone()
    plus[0, bin_idx] += eps
    h_plus = stem64.norm(base_c + stem64.spec_proj(stem64.spec_norm(plus)))
    h_base = stem64.norm(base_c + stem64.spec_proj(stem64.spec_norm(spec0)))
    fd = ((h_plus - h_base) / eps).norm().item()
    # autograd column norm at the same bin for the same single token
    single = ix.spectral_sensitivity(stem, samples[:1], "cpu")
    col = single["sensitivity_per_bin"][bin_idx] ** 0.5
    assert col == pytest.approx(fd, rel=0.15)


def test_task_labels_and_contrasts(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    corpus = tmp_path / "corpus"
    (corpus / "manifests/train/g0000").mkdir(parents=True)
    recs = pa.table({
        "recording_id": [0, 1, 2],
        "subject_id": [7, 7, 8],
        "session_id": ["R01", "R02", "R08"],
        "split": [0, 0, 0],
    })
    pq.write_table(recs, corpus / "recordings.parquet")
    man = pa.table({
        "window_uid": [100, 101, 102],
        "recording_id": [0, 1, 2],
        "window_index": [0, 0, 0],
    })
    pq.write_table(man, corpus / "manifests/train/g0000/B2_00000.parquet")
    labels = ix.task_labels(corpus, [100, 101, 102])
    assert [l["task"] for l in labels] == ["eo", "ec", "mi2"]
    assert labels[2]["session"] == "R08"
    assert labels[0]["subject"] == 7
    contrasts = ix.contrast_labels(labels)
    assert contrasts["ec_vs_eo"].tolist()[:2] == [0.0, 1.0]
    assert torch.isnan(contrasts["ec_vs_eo"][2])
    assert contrasts["mi_task1_vs_task2"][2].item() == 0.0  # mi2 is the negative class
    with pytest.raises(KeyError):
        ix.task_labels(corpus, [999])


def test_hybrid_trunk_end_to_end_identity():
    """Self-swap (donor==recipient) must reproduce the pure trunk exactly."""
    torch.manual_seed(0)
    pure = tiny_trunk()
    states = {"S0": pure.state_dict(), "d75": tiny_trunk(seed=1).state_dict()}
    hybrid = tiny_trunk()
    hybrid.load_state_dict(ix.trunk_state_dict(states, "S0", "S0"))
    tokens = torch.randn(2, 64, 128) * 0.02
    coords = torch.randn(2, 64, 4)
    valid = torch.ones(2, 64, dtype=torch.bool)
    with torch.no_grad():
        ref = pure(tokens, coords=coords, mask=None, valid=valid, grid=(2, 32))[-1]
        out = hybrid(tokens, coords=coords, mask=None, valid=valid, grid=(2, 32))[-1]
    assert torch.equal(ref, out)


def test_snapshot_trunk_loads_and_runs(tmp_path):
    if not SNAPSHOT.exists():
        pytest.skip("round-3 snapshot not present")
    base = yaml.safe_load((ROOT / "conf/eeg_tiny_ablation.yaml").read_text())
    cfg = routing.configuration(base, ROOT / "logs/eegmmidb_s1/corpus_15s",
                                tmp_path, "S0", 500, 200, diagnostic=True)
    trunk = ix.instantiate_trunk(cfg["model"], "cpu")
    trunk.load_state_dict(ix.load_trunk_state(SNAPSHOT))
    tokens = torch.randn(1, 128, 128) * 0.02
    coords = torch.randn(1, 128, 4)
    valid = torch.ones(1, 128, dtype=torch.bool)
    with torch.no_grad():
        states = trunk(tokens, coords=coords, mask=None, valid=valid, grid=(2, 64))
    assert len(states) == 7
    assert torch.isfinite(states[-1]).all()


def test_interface_wrapped_stem_tap_consistency():
    """trunk.stem(x) inside collect_features must equal the wrapped output."""
    torch.manual_seed(0)
    stem = PatchStem(patch_len=128, hidden_size=192, stem_type="hybrid",
                     conv_kernels=(3, 7, 15)).eval()
    rot = torch.linalg.qr(torch.randn(192, 192))[0]
    trunk = tiny_trunk()
    # swap stem for wrapped version sharing weights
    trunk.stem.load_state_dict(stem.state_dict())
    inner = trunk.stem
    trunk.stem = ix.InterfaceStem(inner, rotation=rot)
    tokens = torch.randn(1, 64, 128) * 0.02
    with torch.no_grad():
        manual = inner(tokens) @ rot
        wrapped = trunk.stem(tokens)
    assert torch.allclose(manual, wrapped, atol=1e-6)
