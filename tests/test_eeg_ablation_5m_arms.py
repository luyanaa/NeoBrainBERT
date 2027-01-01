"""Contract tests for the 5M spatiotemporal architecture ablation arms.

Compatible with both ``pytest`` and standalone execution::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/test_eeg_ablation_5m_arms.py
"""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest import mock

import torch
import yaml
from torch.nn import functional as F

from neobert.eeg import (
    EEGBatch,
    EEGModelConfig,
    EEGNeoBERT,
    EEGPretrainObjective,
    LUNAEGNeoBERT,
)
from neobert.eeg.block import ParallelCrissCrossAttention, TemporalConvMixer
from neobert.eeg.pipeline import EEGDataConfig, run_pretraining

REPO_ROOT = Path(__file__).resolve().parents[1]
ABLATION_DIR = REPO_ROOT / "conf" / "ablation_5m"

EXPECTED_5M_PARAMS = {
    "arm_a0_ts_baseline.yaml": 5_376_962,
    "arm_a1_conv_t.yaml": 5_391_938,
    "arm_b1_full_joint.yaml": 5_376_962,
    "arm_b2_parallel_cc.yaml": 5_376_962,
    "arm_c1_luna_q16.yaml": 5_717_194,
}


def _small_inputs(batch: int = 2, times: int = 12, channels: int = 6, hidden: int = 16):
    torch.manual_seed(0)
    x = torch.randn(batch, times, channels, hidden)
    coords = torch.randn(batch, 1, channels, 4).expand(batch, times, channels, 4).clone() * 0.05
    coords[..., 3] = torch.arange(times, dtype=torch.float32).view(1, times, 1) * 0.5
    key_valid = torch.ones(batch, times, channels, dtype=torch.bool)
    return x, coords, key_valid


def _build_arm(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    model_cfg = dict(cfg["model"])
    model_type = str(model_cfg.pop("model_type", "neobert")).lower()
    if model_type == "neobert":
        return EEGNeoBERT(EEGModelConfig(**model_cfg))
    if model_type == "luna":
        return LUNAEGNeoBERT(EEGModelConfig(**model_cfg))
    raise AssertionError(f"unexpected model_type={model_type!r}")


def _expect_raises(exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__} to be raised")


def test_5m_arm_exact_parameter_counts():
    for fname, expected in EXPECTED_5M_PARAMS.items():
        path = ABLATION_DIR / fname
        assert path.is_file(), f"missing {path}"
        model = _build_arm(path)
        actual = sum(p.numel() for p in model.parameters())
        assert actual == expected, f"{fname}: got {actual:,}, expected {expected:,}"


def test_temporal_conv_mixer_non_leakage_span_context_and_invariances():
    mixer = TemporalConvMixer(hidden_size=16, kernel_size=7, inner_dim=32, dropout=0.0).eval()
    x, coords, key_valid = _small_inputs(times=12, channels=6, hidden=16)

    # Channel-consistent span-5 mask on t=3..7
    mask = torch.zeros_like(key_valid)
    mask[:, 3:8, :] = True
    kv = key_valid & ~mask

    # Perturbing masked keys by +100 must have zero effect on visible tokens AND masked queries
    changed = x.clone()
    changed[mask] += 100.0
    out = mixer(x, coords, kv)
    out_changed = mixer(changed, coords, kv)
    assert out.shape == x.shape and torch.isfinite(out).all()
    torch.testing.assert_close(out, out_changed, atol=0.0, rtol=0.0)

    # Masked queries within kernel radius (t=3..5, 6..7) receive context from visible neighbors
    assert out[mask].abs().max().item() > 0.0
    neighbor_changed = x.clone()
    neighbor_changed[:, 2, :] += 5.0
    out_neighbor = mixer(neighbor_changed, coords, kv)
    assert (out[:, 3, :] - out_neighbor[:, 3, :]).abs().max().item() > 1e-4

    # Channel permutation equivariance
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    out_perm = mixer(x[:, :, perm], coords[:, :, perm], kv[:, :, perm])
    torch.testing.assert_close(out_perm, out[:, :, perm], atol=1e-5, rtol=1e-5)

    # Time translation invariance (coords ignored)
    shifted = coords.clone()
    shifted[..., 3] += 17.5
    out_shifted = mixer(x, shifted, kv)
    torch.testing.assert_close(out_shifted, out, atol=0.0, rtol=0.0)

    # All-masked stays finite and exact zero (bias-free)
    zero_kv = torch.zeros_like(key_valid)
    out_zero = mixer(x, coords, zero_kv)
    assert torch.isfinite(out_zero).all()
    assert out_zero.abs().max().item() == 0.0


def test_parallel_criss_cross_non_leakage_span_context_and_invariances():
    attn = ParallelCrissCrossAttention(
        hidden_size=16, num_heads=4, qk_norm=True, dropout=0.0
    ).eval()
    dense = ParallelCrissCrossAttention(
        hidden_size=16,
        num_heads=4,
        qk_norm=True,
        dropout=0.0,
        sparse_spatial_frames=False,
        sparse_temporal_frames=False,
    ).eval()
    dense.load_state_dict(attn.state_dict())

    x, coords, key_valid = _small_inputs(times=12, channels=6, hidden=16)
    mask = torch.zeros_like(key_valid)
    mask[:, 3:8, :] = True
    key_valid[:, :, -1] = False  # include a padded channel to exercise sparse skips
    kv = key_valid & ~mask

    # Sparse == dense exact equivalence
    out = attn(x, coords, kv)
    out_dense = dense(x, coords, kv)
    assert out.shape == x.shape and torch.isfinite(out).all()
    torch.testing.assert_close(out, out_dense, atol=1e-5, rtol=1e-5)

    # Masked-key non-leakage on all unmasked key-valid tokens (kv = key_valid & ~mask)
    changed = x.clone()
    changed[mask] += 100.0
    out_changed = attn(changed, coords, kv)
    torch.testing.assert_close(out[kv], out_changed[kv], atol=1e-5, rtol=1e-4)

    # Full-model non-leakage (even at masked query positions) when raw patches[mask] change
    model_p = EEGNeoBERT(
        EEGModelConfig(
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=32,
            patch_len=8,
            layer_types=("p", "p"),
            qk_norm=True,
        )
    ).eval()
    patches_p = torch.randn(2, 12, 6, 8)
    patches_p_changed = patches_p.clone()
    patches_p_changed[mask] += 100.0
    out_mp = model_p(patches_p, coords, mask=mask, valid=key_valid)[-1]
    out_mp_ch = model_p(patches_p_changed, coords, mask=mask, valid=key_valid)[-1]
    torch.testing.assert_close(out_mp, out_mp_ch, atol=0.0, rtol=0.0)

    # Masked queries receive temporal context from visible neighbors under channel_consistent span-5
    assert out[mask & key_valid].abs().max().item() > 0.0
    neighbor_changed = x.clone()
    neighbor_changed[:, 2, 0] += 5.0
    out_neighbor = attn(neighbor_changed, coords, kv)
    assert (out[:, 3, 0] - out_neighbor[:, 3, 0]).abs().max().item() > 1e-4

    # Channel permutation equivariance
    perm = torch.tensor([2, 0, 4, 1, 3, 5])
    out_perm = attn(x[:, :, perm], coords[:, :, perm], kv[:, :, perm])
    torch.testing.assert_close(out_perm, out[:, :, perm], atol=1e-5, rtol=1e-4)

    # Time translation invariance
    shifted = coords.clone()
    shifted[..., 3] += 11.25
    out_shifted = attn(x, shifted, kv)
    torch.testing.assert_close(out_shifted, out, atol=1e-5, rtol=1e-4)

    # All-masked stays finite and keeps every parameter in autograd graph
    zero_kv = torch.zeros_like(key_valid)
    out_zero = attn(x, coords, zero_kv)
    assert torch.isfinite(out_zero).all()
    out_zero.sum().backward()
    for name, p in attn.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"no grad for {name}"

    # Reject odd num_heads
    _expect_raises(
        ValueError,
        lambda: ParallelCrissCrossAttention(hidden_size=14, num_heads=7, qk_norm=True),
    )
    _expect_raises(
        ValueError,
        lambda: EEGModelConfig(
            hidden_size=28,
            num_hidden_layers=4,
            num_attention_heads=7,
            intermediate_size=56,
            patch_len=8,
            layer_types=("p", "p", "p", "p"),
        ),
    )


def test_all_params_get_finite_gradients_under_objective():
    torch.manual_seed(7)
    patches = torch.randn(2, 10, 6, 8)
    coords = torch.randn(2, 1, 6, 4).expand(2, 10, 6, 4).clone() * 0.05
    coords[..., 3] = torch.arange(10, dtype=torch.float32).view(1, 10, 1) * 0.5
    valid = torch.ones(2, 10, 6, dtype=torch.bool)
    valid[:, :, -1] = False
    mask = torch.zeros_like(valid)
    mask[:, 3:6, :5] = True
    batch = EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid)

    for label, model in [
        (
            "conv_c",
            EEGNeoBERT(
                EEGModelConfig(
                    hidden_size=16,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    intermediate_size=32,
                    patch_len=8,
                    layer_types=("c", "s", "c", "s"),
                    temporal_conv_kernel=7,
                    temporal_conv_width=32,
                )
            ),
        ),
        (
            "parallel_p",
            EEGNeoBERT(
                EEGModelConfig(
                    hidden_size=16,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    intermediate_size=32,
                    patch_len=8,
                    layer_types=("p", "p", "p", "p"),
                )
            ),
        ),
        (
            "luna",
            LUNAEGNeoBERT(
                EEGModelConfig(
                    hidden_size=16,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    intermediate_size=32,
                    patch_len=8,
                    layer_types=("t", "s", "t", "s"),
                    num_queries=4,
                )
            ),
        ),
    ]:
        obj = EEGPretrainObjective(
            model,
            hidden_size=16,
            depths=(1, 2, 4),
            patch_len=8,
            predictor_size=16,
            sigreg_weight=0.05,
        )
        out = obj(batch)
        assert torch.isfinite(out["loss"]), f"{label}: non-finite loss"
        out["loss"].backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"{label}: unused param {name}"
            assert torch.isfinite(p.grad).all(), f"{label}: non-finite grad {name}"


def test_sdpa_stays_bf16_under_autocast_for_parallel_and_luna():
    seen = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, *args, **kwargs):
        seen.append((q.dtype, k.dtype, v.dtype))
        return orig_sdpa(q, k, v, *args, **kwargs)

    torch.manual_seed(1)
    patches = torch.randn(1, 6, 4, 8)
    coords = torch.randn(1, 1, 4, 4).expand(1, 6, 4, 4).clone() * 0.05
    coords[..., 3] = torch.arange(6, dtype=torch.float32).view(1, 6, 1) * 0.5
    valid = torch.ones(1, 6, 4, dtype=torch.bool)
    mask = torch.zeros_like(valid)
    mask[:, 2:4, :] = True

    for label, model in [
        (
            "parallel_p",
            EEGNeoBERT(
                EEGModelConfig(
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=32,
                    patch_len=8,
                    layer_types=("p", "p"),
                    qk_norm=True,
                )
            ),
        ),
        (
            "luna",
            LUNAEGNeoBERT(
                EEGModelConfig(
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=32,
                    patch_len=8,
                    layer_types=("t", "s"),
                    num_queries=3,
                    qk_norm=True,
                )
            ),
        ),
    ]:
        seen.clear()
        with mock.patch.object(F, "scaled_dot_product_attention", side_effect=spy_sdpa):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                _ = model(patches, coords, mask=mask, valid=valid)
        assert seen, f"{label}: SDPA was never called"
        for qd, kd, vd in seen:
            assert qd == kd == vd == torch.bfloat16, (
                f"{label}: expected bf16 SDPA inputs, got {(qd, kd, vd)}"
            )


def test_luna_objective_output_layers_exact_parity():
    cfg = EEGModelConfig(
        hidden_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=32,
        patch_len=8,
        layer_types=("t", "s", "t", "s", "t", "s"),
        num_queries=4,
    )
    torch.manual_seed(11)
    m_fast = LUNAEGNeoBERT(cfg)
    m_full = LUNAEGNeoBERT(cfg)
    m_full.load_state_dict(m_fast.state_dict())

    obj_fast = EEGPretrainObjective(
        m_fast,
        hidden_size=16,
        depths=(2, 4, 6),
        patch_len=8,
        predictor_size=16,
        sigreg_weight=0.05,
        teacher_forward_precision="fp32",
    )
    obj_full = EEGPretrainObjective(
        m_full,
        hidden_size=16,
        depths=(2, 4, 6),
        patch_len=8,
        predictor_size=16,
        sigreg_weight=0.05,
        teacher_forward_precision="fp32",
    )
    obj_full.load_state_dict(obj_fast.state_dict())

    patches = torch.randn(2, 6, 5, 8)
    coords = torch.randn(2, 1, 5, 4).expand(2, 6, 5, 4).clone() * 0.05
    coords[..., 3] = torch.arange(6, dtype=torch.float32).view(1, 6, 1) * 0.5
    valid = torch.ones(2, 6, 5, dtype=torch.bool)
    mask = torch.zeros_like(valid)
    mask[:, 1:3, :] = True
    batch = EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid)

    # Count channel_decoder calls: fast should decode 3 taps, full decodes all 7 taps
    fast_calls = []
    full_calls = []
    orig_fast = m_fast.channel_decoder.forward
    orig_full = m_full.channel_decoder.forward
    m_fast.channel_decoder.forward = lambda *a, **kw: (fast_calls.append(1), orig_fast(*a, **kw))[1]
    m_full.channel_decoder.forward = lambda *a, **kw: (full_calls.append(1), orig_full(*a, **kw))[1]

    # Reference path: call trunk/target without output_layers
    orig_trunk_fwd = m_full.forward
    orig_target_fwd = obj_full.target.module.forward
    m_full.forward = lambda *a, output_layers=None, **kw: orig_trunk_fwd(*a, output_layers=None, **kw)
    obj_full.target.module.forward = lambda *a, output_layers=None, **kw: orig_target_fwd(
        *a, output_layers=None, **kw
    )

    torch.manual_seed(99)
    out_fast = obj_fast(batch)
    torch.manual_seed(99)
    out_full = obj_full(batch)

    assert len(fast_calls) == 3, f"expected 3 online decoder calls, got {len(fast_calls)}"
    assert len(full_calls) == 7, f"expected 7 online decoder calls, got {len(full_calls)}"
    assert torch.equal(out_fast["loss"], out_full["loss"])
    for k in ("jepa_loss", "sigreg_loss"):
        assert torch.equal(out_fast[k], out_full[k])

    out_fast["loss"].backward()
    out_full["loss"].backward()
    for (n1, p1), (n2, p2) in zip(m_fast.named_parameters(), m_full.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1.grad, p2.grad), f"grad mismatch at {n1}"


def test_data_seed_decouples_sampling_from_trainer_seed():
    cfg_a = EEGDataConfig.from_mapping({"corpus_dir": "/tmp/dummy", "data_seed": 42, "augment_seed": 42})
    cfg_b = EEGDataConfig.from_mapping({"corpus_dir": "/tmp/dummy"})
    assert cfg_a.data_seed == 42 and cfg_a.augment_seed == 42
    assert cfg_b.data_seed is None and cfg_b.augment_seed is None

    captured_seeds = []

    class _FakeAcc:
        num_processes = 1
        process_index = 0
        is_main_process = True

        def wait_for_everyone(self):
            pass

        def init_trackers(self, **kw):
            pass

    class _FakeTrainer:
        def fit(self, *a, **kw):
            pass

    def _fake_loaders(data_cfg, world_size=1, rank=0, seed=0):
        captured_seeds.append((seed, data_cfg.augment_seed))
        return object(), None

    base_cfg = yaml.safe_load((ABLATION_DIR / "arm_a0_ts_baseline.yaml").read_text(encoding="utf-8"))
    for trainer_seed in (42, 43, 44):
        run_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        run_cfg["trainer"]["seed"] = trainer_seed
        run_cfg["trainer"]["log_with"] = None
        with (
            mock.patch("neobert.eeg.pipeline.build_pretrain_dataloaders", side_effect=_fake_loaders),
            mock.patch("neobert.eeg.pipeline.build_trainer", return_value=_FakeTrainer()),
        ):
            run_pretraining(run_cfg, accelerator=_FakeAcc())

    assert captured_seeds == [(42, 42), (42, 42), (42, 42)], captured_seeds


def test_eval_fixed_jepa_smoke_cpu_and_mask_determinism():
    import importlib.util

    script = REPO_ROOT / "scripts" / "ablation_5m" / "eval_fixed_jepa.py"
    spec = importlib.util.spec_from_file_location("eval_fixed_jepa", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from neobert.eeg.heads import LatentPredictor

    torch.manual_seed(21)
    cfg = EEGModelConfig(
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=32,
        patch_len=8,
        layer_types=("t", "s", "t", "s"),
        num_queries=4,
    )
    depths = (1, 2, 4)
    batches = [
        {
            "patches": torch.randn(2, 10, 6, 8),
            "coords": torch.randn(2, 1, 6, 4).expand(2, 10, 6, 4).clone() * 0.05,
            "valid": torch.ones(2, 10, 6, dtype=torch.bool),
        }
    ]
    batches[0]["coords"][..., 3] = torch.arange(10, dtype=torch.float32).view(1, 10, 1) * 0.5
    batches[0]["valid"][:, :, -1] = False

    for label, cls in (("neobert", EEGNeoBERT), ("luna", LUNAEGNeoBERT)):
        student = cls(cfg)
        teacher = cls(cfg)
        teacher.load_state_dict(student.state_dict())
        preds = torch.nn.ModuleList(LatentPredictor(16, 16) for _ in depths)
        r1 = mod.evaluate_batches(
            student,
            teacher,
            preds,
            batches,
            depths=depths,
            hidden_size=16,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        r2 = mod.evaluate_batches(
            student,
            teacher,
            preds,
            batches,
            depths=depths,
            hidden_size=16,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        assert r1["mean_j1_j4_smooth_l1"] == r2["mean_j1_j4_smooth_l1"], label
        assert r1["panel_b_health"]["all_finite"], label
        for p in ("J1", "J2", "J3", "J4"):
            assert r1["panels"][p]["mask_sha256"] == r2["panels"][p]["mask_sha256"], (label, p)
            assert r1["panels"][p]["masked_tokens"] > 0, (label, p)


def test_luna_matched_random_preserves_rbf_and_rmsnorm():
    from neobert.eeg.benchmark import make_random_init_reference

    model = _build_arm(ABLATION_DIR / "arm_c1_luna_q16.yaml")
    with torch.no_grad():
        model.unify.spatial_log_beta.fill_(7.5)
        model.channel_decoder.spatial_log_beta.fill_(8.5)
        model.latent_in_norm.weight.fill_(2.5)
        model.decode_norm.weight.fill_(3.0)

    rand_ref = make_random_init_reference(model, seed=42)
    assert sum(p.numel() for p in rand_ref.parameters()) == EXPECTED_5M_PARAMS["arm_c1_luna_q16.yaml"]
    assert rand_ref.unify.use_spatial_bias and rand_ref.channel_decoder.use_spatial_bias
    assert torch.allclose(rand_ref.unify.spatial_log_beta, torch.full((4,), 4.0))
    assert torch.allclose(rand_ref.channel_decoder.spatial_log_beta, torch.full((4,), 4.0))
    assert torch.allclose(rand_ref.latent_in_norm.weight, torch.ones_like(rand_ref.latent_in_norm.weight))
    assert torch.allclose(rand_ref.decode_norm.weight, torch.ones_like(rand_ref.decode_norm.weight))
    assert not torch.allclose(model.latent_queries, rand_ref.latent_queries)


def _run_all() -> None:
    tests = [
        obj
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj) and inspect.isfunction(obj)
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    _run_all()
