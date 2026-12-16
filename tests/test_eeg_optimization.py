"""Dense-reference switches, all-empty attention graph, EMA fail-closed policy."""

import copy

import pytest
import torch
from accelerate import Accelerator

from neobert.eeg.block import SwiGLU, RMSNorm, SpatialAttention, TemporalAttention
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.trainer import EEGTrainer, build_trainer, config_fingerprint


def _small_model_cfg(**optimization):
    cfg = dict(
        patch_len=16,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=4,
        layer_types=("t", "s", "t", "s"),
        stem_type="hybrid",
        stem_conv_kernels=(3, 7),
    )
    if optimization:
        cfg["optimization"] = optimization
    return EEGModelConfig(**cfg)


def _tiny_trainer_cfg(**trainer_optimization):
    return {
        "model": {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "patch_len": 4,
            "layer_types": ["t", "s"],
            "optimization": {"fused_swiglu": False},
        },
        "objective": {"depths": [1, 2], "predictor_size": 8},
        "masking": {
            "span_choices": [2],
            "span_prob": 0.0,
            "channel_prob": 1.0,
            "bilateral_prob": 0.0,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.5,
            "end_channel_ratio": 0.5,
        },
        "optimizer": {"lr": 1e-3},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 0,
            "decay_steps": 10,
            "final_ratio": 0.1,
        },
        "trainer": {
            "max_steps": 1,
            "gradient_accumulation_steps": 1,
            "log_interval": 1,
            "save_steps": 0,
            "mixed_precision": "no",
            "output_dir": "logs/test",
            "optimization": trainer_optimization,
        },
    }


def test_model_optimization_flags_defaults_and_validation():
    flags = EEGModelConfig().optimization_flags()
    assert flags == {
        "sparse_stem": True,
        "sparse_spatial_attention": True,
        "sparse_temporal_attention": True,
        "fused_swiglu": True,
        "native_rmsnorm": True,
    }
    partial = EEGModelConfig(optimization={"fused_swiglu": False})
    assert partial.optimization_flags()["fused_swiglu"] is False
    assert partial.optimization_flags()["sparse_stem"] is True

    with pytest.raises(ValueError, match="unknown model.optimization"):
        EEGModelConfig(optimization={"not_a_flag": True})
    with pytest.raises(ValueError, match="must be a mapping"):
        EEGModelConfig(optimization=["sparse_stem"])


def test_dense_reference_and_optimized_model_match_forward_and_gradients():
    torch.manual_seed(0)
    opt_cfg = _small_model_cfg()
    dense_cfg = _small_model_cfg(
        **{key: False for key in opt_cfg.optimization_flags()}
    )
    optimized = EEGNeoBERT(opt_cfg)
    dense = EEGNeoBERT(dense_cfg)
    dense.load_state_dict(optimized.state_dict())
    for layer in dense.encoder.layers:
        if isinstance(layer.attn, (SpatialAttention, TemporalAttention)):
            assert layer.attn.sparse_frames is False
        assert layer.ffn.fused is False
        assert layer.norm_attn.use_native is False
        assert layer.norm_ffn.use_native is False
    for layer in optimized.encoder.layers:
        if isinstance(layer.attn, (SpatialAttention, TemporalAttention)):
            assert layer.attn.sparse_frames is True
        assert layer.ffn.fused is True
        assert layer.norm_attn.use_native is True

    batch, times, channels, patch = 2, 6, 8, 16
    tokens = torch.randn(batch, times, channels, patch)
    coords = torch.randn(batch, times, channels, 4) * 0.1
    valid = torch.ones(batch, times, channels, dtype=torch.bool)
    valid[1, :, 6:] = False
    mask = torch.zeros(batch, times, channels, dtype=torch.bool)
    mask[:, ::2, :] = True

    out_opt = optimized(tokens, coords, mask=mask, valid=valid, grid=(times, channels))
    out_dense = dense(tokens, coords, mask=mask, valid=valid, grid=(times, channels))
    for a, b in zip(out_opt, out_dense):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    sum(o.float().pow(2).mean() for o in out_opt).backward()
    sum(o.float().pow(2).mean() for o in out_dense).backward()
    for p_opt, p_dense in zip(optimized.parameters(), dense.parameters()):
        assert p_opt.grad is not None and p_dense.grad is not None
        torch.testing.assert_close(
            p_opt.grad, p_dense.grad, atol=1e-5, rtol=1e-5
        )


@pytest.mark.parametrize("attn_cls", [SpatialAttention, TemporalAttention])
def test_all_empty_mask_falls_back_to_dense_graph(attn_cls):
    torch.manual_seed(0)
    sparse = attn_cls(16, 4, dropout=0.0, qk_norm=True, sparse_frames=True)
    dense = attn_cls(16, 4, dropout=0.0, qk_norm=True, sparse_frames=False)
    dense.load_state_dict(sparse.state_dict())
    x = torch.randn(2, 4, 5, 16)
    coords = torch.randn(2, 4, 5, 4) * 0.1
    all_invalid = torch.zeros(2, 4, 5, dtype=torch.bool)

    x_sparse = x.clone().requires_grad_(True)
    out_sparse = sparse(x_sparse, coords, all_invalid)
    assert float(out_sparse.abs().max()) == 0.0
    out_sparse.sum().backward()
    for parameter in sparse.parameters():
        assert parameter.grad is not None, "all-empty path left an unused parameter"

    x_dense = x.clone().requires_grad_(True)
    out_dense = dense(x_dense, coords, all_invalid)
    assert float(out_dense.abs().max()) == 0.0
    out_dense.sum().backward()
    for p_sparse, p_dense in zip(sparse.parameters(), dense.parameters()):
        torch.testing.assert_close(p_sparse.grad, p_dense.grad)
    torch.testing.assert_close(x_sparse.grad, x_dense.grad)

    # Partial masks: sparse skip must match dense reference.
    partial = torch.ones(2, 4, 5, dtype=torch.bool)
    partial[:, 1::2, :] = False
    partial[0, 0, 3:] = False
    x_sparse = x.clone().requires_grad_(True)
    sparse.zero_grad(set_to_none=True)
    out_sparse = sparse(x_sparse, coords, partial)
    out_sparse.pow(2).mean().backward()
    x_dense = x.clone().requires_grad_(True)
    dense.zero_grad(set_to_none=True)
    out_dense = dense(x_dense, coords, partial)
    out_dense.pow(2).mean().backward()
    torch.testing.assert_close(out_sparse, out_dense)
    torch.testing.assert_close(x_sparse.grad, x_dense.grad)
    for p_sparse, p_dense in zip(sparse.parameters(), dense.parameters()):
        torch.testing.assert_close(p_sparse.grad, p_dense.grad)


@pytest.mark.parametrize("attn_cls", [SpatialAttention, TemporalAttention])
def test_sparse_frames_false_avoids_nonzero_sync(attn_cls, monkeypatch):
    attn = attn_cls(16, 4, dropout=0.0, sparse_frames=False)
    x = torch.randn(2, 3, 5, 16)
    coords = torch.randn(2, 3, 5, 4) * 0.1
    kv = torch.ones(2, 3, 5, dtype=torch.bool)

    def _fail(*args, **kwargs):
        raise AssertionError("dense reference must not call torch.nonzero")

    monkeypatch.setattr(torch, "nonzero", _fail)
    out = attn(x, coords, kv)
    assert torch.isfinite(out).all()


def test_rmsnorm_and_swiglu_dense_reference_paths():
    torch.manual_seed(0)
    x = torch.randn(4, 8, 32)
    native = RMSNorm(32, 1e-5, use_native=True)
    reference = RMSNorm(32, 1e-5, use_native=False)
    reference.load_state_dict(native.state_dict())
    torch.testing.assert_close(native(x), reference(x))
    y = native(x)
    y.pow(2).mean().backward()
    y2 = reference(x)
    y2.pow(2).mean().backward()
    torch.testing.assert_close(native.weight.grad, reference.weight.grad)

    fused = SwiGLU(32, 64, fused=True)
    dense = SwiGLU(32, 64, fused=False)
    dense.load_state_dict(fused.state_dict())
    xin = torch.randn(4, 8, 32)
    a = fused(xin)
    b = dense(xin)
    assert torch.equal(a, b)
    a.pow(2).mean().backward()
    b.pow(2).mean().backward()
    for p_fused, p_dense in zip(fused.parameters(), dense.parameters()):
        torch.testing.assert_close(p_fused.grad, p_dense.grad)


def test_build_trainer_parses_optimization_switches_and_rejects_unknown():
    accelerator = Accelerator(cpu=True, mixed_precision="no")
    cfg = _tiny_trainer_cfg(
        batched_ema_gather=False, allow_bf16_ema_fallback=True
    )
    trainer = build_trainer(copy.deepcopy(cfg), accelerator=accelerator)
    assert trainer.batched_ema_gather is False
    assert trainer.allow_bf16_ema_fallback is True
    assert trainer.objective.trunk.encoder.layers[0].ffn.fused is False

    bad = copy.deepcopy(cfg)
    bad["trainer"]["optimization"]["bogus"] = True
    with pytest.raises(ValueError, match="unknown trainer.optimization"):
        build_trainer(bad, accelerator=accelerator)


def test_config_fingerprint_tracks_optimization_switches():
    base = {
        "model": {"optimization": {"fused_swiglu": True}},
        "trainer": {"optimization": {"batched_ema_gather": True}},
    }
    fp = config_fingerprint(base)
    changed_model = {
        "model": {"optimization": {"fused_swiglu": False}},
        "trainer": {"optimization": {"batched_ema_gather": True}},
    }
    changed_trainer = {
        "model": {"optimization": {"fused_swiglu": True}},
        "trainer": {"optimization": {"batched_ema_gather": False}},
    }
    assert config_fingerprint(changed_model) != fp
    assert config_fingerprint(changed_trainer) != fp


def test_ema_gather_fails_closed_without_explicit_bf16_fallback():
    trainer = EEGTrainer.__new__(EEGTrainer)
    trainer.batched_ema_gather = True
    trainer.allow_bf16_ema_fallback = False
    trainer._ema_gather_layout_cache = {}
    module = torch.nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="refusing to silently update EMA"):
        trainer._deepspeed_fp32_params(module)
    trainer.allow_bf16_ema_fallback = True
    assert trainer._deepspeed_fp32_params(module) is None
