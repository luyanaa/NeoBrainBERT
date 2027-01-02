"""Invariance/leakage tests for the v0.3 architecture scout (A1/A2/A3).

Synthetic CPU-only edge cases: stacked masked-key isolation and masked-query
context, the single-residual ConvNeXt x block (physical k=7), interior holes,
padding extension, mixed lengths/montage, channel permutation, extreme/NaN
invalid noise, and the objective's teacher/student split, 0-based taps,
JEPA-subset validity and padding/valid-mean invariance.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from neobert.eeg.block import SwiGLU, TransformerBlock
from neobert.eeg.data import EEGAugment
from neobert.eeg.neuroatlas_adapter import _pool_state
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective
from neobert.eeg.scout_model import EEGConvNeXtBlock, build_scout_trunk

D, HEADS, P = 16, 4, 8
A1, A2 = ("c", "s") * 3, ("x", "s") * 3
A3X = ("x", "s", "x", "s", "t", "s")
ARMS = {"A1": A1, "A2": A2, "A3X": A3X}


def _build(layout, seed=0, **overrides):
    layout = tuple(layout)
    cfg = dict(model_type="neobert_scout", hidden_size=D,
               num_hidden_layers=len(layout), num_attention_heads=HEADS,
               intermediate_size=32, patch_len=P, layer_types=layout,
               temporal_conv_kernel=7, temporal_conv_width=2 * D,
               convnext_hidden_size=6 * D, dropout=0.0)
    cfg.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return build_scout_trunk(cfg).eval()


@pytest.fixture(autouse=True)
def isolated_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


def _inputs(times=8, channels=4, batch=2, seed=1, span=(1, 3)):
    gen = torch.Generator().manual_seed(seed)
    patches = torch.randn(batch, times, channels, P, generator=gen)
    coords = torch.randn(batch, times, channels, 4, generator=gen) * 0.05
    coords[..., 3] = torch.linspace(-0.25, 0.25, times).view(1, times, 1)
    valid = torch.ones(batch, times, channels, dtype=torch.bool)
    mask = torch.zeros(batch, times, channels, dtype=torch.bool)
    if span is not None:
        mask[:, span[0] : span[1]] = True
    return patches, coords, valid, mask & valid


def _forward(layer, x, coords, keys, valid):
    if layer.kind == "x":
        return layer(x, coords, keys, valid)
    return layer(x, coords, keys)


@pytest.mark.parametrize("name", list(ARMS))
@torch.no_grad()
def test_flat_objective_grid_and_four_dimensional_grid_match(name):
    trunk = _build(ARMS[name])
    patches, coords, valid, mask = _inputs(times=6)
    valid[:, 2::2, -1] = False
    flat = trunk(patches.flatten(1, 2), coords.flatten(1, 2),
                 mask=mask.flatten(1), valid=valid.flatten(1), grid=(6, 4))
    states = trunk(patches, coords, mask=mask, valid=valid)
    assert len(states) == len(ARMS[name]) + 1
    assert all(s.shape == (2, 24, D) and torch.isfinite(s).all() for s in states)
    torch.testing.assert_close(flat, states, rtol=0, atol=0)
    if "x" in ARMS[name]:
        assert all(not s[~valid.flatten(1)].count_nonzero() for s in states)
    with pytest.raises(ValueError, match="no dropout"):
        _build(ARMS[name], dropout=0.1)


def test_x_block_single_residual_k7_no_ffn():
    torch.random.default_generator.manual_seed(3)
    block = EEGConvNeXtBlock(D, 6 * D).eval()
    assert isinstance(block.norm, nn.LayerNorm) and isinstance(block.act, nn.GELU)
    assert block.dwconv.groups == D and block.pw1.out_features == 6 * D
    assert not any(isinstance(m, (SwiGLU, TransformerBlock)) for m in block.modules())
    assert torch.allclose(block.gamma.detach(), torch.full((D,), 0.1))

    x = torch.randn(1, 12, 3, D)
    coords = torch.zeros(1, 12, 3, 4)
    valid = torch.ones(1, 12, 3, dtype=torch.bool)
    with torch.no_grad():
        block.gamma.zero_()
    assert torch.equal(_forward(block, x, coords, valid, valid), x)  # one residual
    with torch.no_grad():
        block.gamma.fill_(0.1)
    base = _forward(block, x, coords, valid, valid)
    perturbed = x.clone()
    perturbed[:, 6, 1] += 3.0
    delta = (_forward(block, perturbed, coords, valid, valid) - base).abs()
    assert delta[:, :, [0, 2], :].max() == 0  # depthwise over channels
    outside = delta.clone()
    outside[:, 3:10, 1, :] = 0  # physical k=7 support around t=6
    assert outside.max() == 0
    assert delta[:, 3, 1].max() > 0 and delta[:, 9, 1].max() > 0


@pytest.mark.parametrize("name", ["A1", "A2"])
@torch.no_grad()
def test_temporal_mixers_masks_holes_and_padding(name):
    trunk = _build(ARMS[name])
    _, coords, valid, mask = _inputs(times=10, seed=6, span=(2, 5))
    valid[:, -2:, :] = False
    valid[:, :, -1] = False
    mask = mask & valid
    keys = valid & ~mask
    torch.random.default_generator.manual_seed(7)
    x = torch.randn(2, 10, 4, D)
    noisy = x.clone()
    noisy[~keys] += 1e3
    clean, dirty = x, noisy
    for depth, layer in enumerate(trunk.encoder.layers):
        clean = _forward(layer, clean, coords, keys, valid)
        dirty = _forward(layer, dirty, coords, keys, valid)
        assert torch.equal(clean[keys], dirty[keys]), f"leak at layer {depth}"
    first = trunk.encoder.layers[0]
    base = _forward(first, x, coords, keys, valid)
    neighbour = x.clone()
    neighbour[:, 1, 0] += 3.0
    moved = _forward(first, neighbour, coords, keys, valid)
    assert (moved[:, 3, 0] - base[:, 3, 0]).abs().max() > 1e-6

    layer = first
    torch.random.default_generator.manual_seed(8)
    x = torch.randn(1, 24, 2, D)
    zero_coords = torch.zeros(1, 24, 2, 4)
    valid = torch.ones(1, 24, 2, dtype=torch.bool)
    valid[:, 8:17, :] = False  # interior hole wider than the kernel
    out = _forward(layer, x, zero_coords, valid, valid)
    assert torch.isfinite(out).all() and out[:, [4, 19]].abs().max() > 0

    across = x.clone()
    across[:, 17, 0] += 5.0
    moved = _forward(layer, across, zero_coords, valid, valid)
    # No compaction: 5 and 17 are 12 physical slots apart, outside k=7.
    assert (moved[:, 5, 0] - out[:, 5, 0]).abs().max() == 0
    assert (moved[:, 17, 0] - out[:, 17, 0]).abs().max() > 0
    last = x.clone()
    last[:, -1, 0] += 5.0
    wrapped = _forward(layer, last, zero_coords, valid, valid)[:, 0, 0]
    assert (wrapped - out[:, 0, 0]).abs().max() == 0  # no circular padding

    short = _forward(layer, x[:, :10], zero_coords[:, :10],
                     valid[:, :10], valid[:, :10])
    padded = torch.zeros(1, 14, 2, D)
    padded[:, :10] = x[:, :10]
    padded_valid = torch.zeros(1, 14, 2, dtype=torch.bool)
    padded_valid[:, :10] = valid[:, :10]
    padded_coords = torch.zeros(1, 14, 2, 4)
    padded_coords[:, :10] = zero_coords[:, :10]
    padded_out = _forward(layer, padded, padded_coords, padded_valid, padded_valid)
    assert torch.equal(short, padded_out[:, :10])


@pytest.mark.parametrize("name", ["A1", "A2", "A3X"])
def test_batch_padding_montage_noise_and_channel_permutation(name):
    trunk = _build(ARMS[name])
    pa, ca, va, _ = _inputs(batch=1, times=5, channels=3, seed=11, span=None)
    pb, cb, vb, _ = _inputs(batch=1, times=7, channels=4, seed=12, span=None)
    vb[:, 1::2, -1] = False
    bt, bc = 8, 5
    patches, coords = torch.zeros(2, bt, bc, P), torch.zeros(2, bt, bc, 4)
    valid = torch.zeros(2, bt, bc, dtype=torch.bool)
    patches[0, :5, :3], coords[0, :5, :3], valid[0, :5, :3] = pa[0], ca[0], True
    patches[1, :7, :4], coords[1, :7, :4], valid[1, :7, :4] = pb[0], cb[0], vb[0]
    with torch.no_grad():
        solo_a = trunk(pa, ca, mask=None, valid=va, grid=(5, 3))[-1].reshape(5, 3, D)
        solo_b = trunk(pb, cb, mask=None, valid=vb, grid=(7, 4))[-1].reshape(7, 4, D)
        batched = trunk(patches, coords, mask=None, valid=valid, grid=(bt, bc))[-1]
    batched = batched.reshape(2, bt, bc, D)
    assert torch.allclose(batched[0, :5, :3], solo_a, atol=1e-5, rtol=1e-5)
    assert torch.allclose(batched[1, :7, :4][vb[0]], solo_b[vb[0]],
                          atol=1e-5, rtol=1e-5)

    perm = torch.tensor([4, 2, 0, 3, 1])
    with torch.no_grad():
        permuted = trunk(patches[..., perm, :], coords[..., perm, :], mask=None,
                         valid=valid[..., perm], grid=(bt, bc))[-1]
    permuted = permuted.reshape(2, bt, bc, D)[:, :, torch.argsort(perm), :]
    assert torch.allclose(permuted, batched, atol=1e-5, rtol=1e-5)

    # Extreme/NaN noise on every non-key slot cannot reach valid key states.
    mask = torch.zeros_like(valid)
    mask[:, 1:3, :] = True
    mask &= valid
    keys = (valid & ~mask).reshape(2, -1)
    with torch.no_grad():
        base = trunk(patches, coords, mask=mask, valid=valid, grid=(bt, bc))[-1]
        noisy_p, noisy_c = patches.clone(), coords.clone()
        noisy_p[~valid | mask], noisy_c[~valid | mask] = 1e4, 1e2
        noisy = trunk(noisy_p, noisy_c, mask=mask, valid=valid, grid=(bt, bc))[-1]
        nan_p = patches.clone()
        nan_p[mask] = float("nan")
        nan_out = trunk(nan_p, coords, mask=mask, valid=valid, grid=(bt, bc))[-1]
    torch.testing.assert_close(noisy[keys], base[keys], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(nan_out[keys], base[keys], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", ["A1", "A2", "A3X"])
@torch.no_grad()
def test_channel_dropout_keeps_grid_and_valid_mean(name):
    trunk = _build(ARMS[name])
    p, c, v, _ = _inputs(batch=1, times=9, channels=19)
    sample = EEGAugment(channel_dropout=.5)(
        {"patches": p[0], "coords": c[0], "valid": v[0]},
        generator=torch.Generator().manual_seed(42),
    )
    valid = sample["valid"][None]
    assert valid.any() and not valid.all()
    valid[:, 1::2, :] = False
    patches = sample["patches"][None]
    coords = sample["coords"][None]
    clean = trunk(patches, coords, valid=valid)[-1]
    noisy = trunk(patches.masked_fill(~valid[..., None], 1e5), coords, valid=valid)[-1]
    torch.testing.assert_close(clean, noisy, rtol=0, atol=0)
    pooled = _pool_state(noisy, valid, 9, 19, "valid_mean")
    torch.testing.assert_close(pooled[0], clean[valid.flatten(1)].mean(0))


@pytest.mark.parametrize("name", ["A1", "A2", "A3X"])
def test_objective_teacher_student_taps_padding_and_jepa_subset(name):
    trunk = _build(ARMS[name])
    layers = len(trunk.encoder.layers)

    def objective(depths):
        return EEGPretrainObjective(
            trunk, hidden_size=D, depths=depths, patch_len=P,
            predictor_size=16, compute_diagnostics=False,
            vicreg_weight=0., sigreg_weight=.05, sigreg_temporally_centered=True).eval()

    model = objective((1, 3, layers))
    patches, coords, valid, mask = _inputs(times=8, seed=31, span=(1, 4))
    valid[:, 6:, :] = valid[:, :, -1] = False
    mask = mask & valid
    jepa = mask.clone()
    jepa[:, 1, :] = False

    def batch(p, c=coords, m=mask, v=valid, j=jepa, target=None):
        # Use identical SIGReg projection draws in every comparison.
        torch.random.default_generator.manual_seed(131)
        return EEGBatch(patches=p, coords=c, mask=m, valid=v, jepa_mask=j,
                        target_patches=target)

    patches = patches.clone().requires_grad_(True)
    model(batch(patches))["loss"].backward()
    grad = patches.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[~valid | mask].abs().max() == 0
    assert grad[valid & ~mask].abs().max() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in trunk.parameters() if p.requires_grad)

    with torch.no_grad():
        reference = model(batch(patches.detach()))["loss"]
        full = patches.detach().clone()
        full[mask] = 50.0
        teacher_loss = model(batch(full))["loss"]
        fixed = patches.detach().clone()
        clean = model(batch(fixed, target=fixed))["loss"]
        leaked = fixed.clone()
        leaked[mask] = 50.0
        student = model(batch(leaked, target=fixed))["loss"]
    assert abs(float(teacher_loss - reference)) > 1e-6  # EMA teacher: full target
    assert torch.equal(student, clean)  # student never reads masked patches
    with pytest.raises(ValueError, match="depth"):  # 0-based: layers = final norm
        objective((layers + 1,))(batch(patches.detach()))

    # Padding exercises the valid-token denominators (SIGReg); supervision
    # flags on padded slots must be ignored.
    extra = 2
    p2 = torch.cat((patches.detach(), torch.zeros(2, extra, 4, P)), dim=1)
    c2 = torch.cat((coords, coords[:, -1:].expand(-1, extra, -1, -1)), dim=1)
    v2 = torch.cat((valid, torch.zeros(2, extra, 4, dtype=torch.bool)), dim=1)
    m2 = torch.cat((mask, torch.zeros(2, extra, 4, dtype=torch.bool)), dim=1)
    j2 = torch.cat((jepa, torch.zeros(2, extra, 4, dtype=torch.bool)), dim=1)
    fm, fj = m2.clone(), j2.clone()
    fm[:, -1, 0] = fj[:, -1, 0] = True
    with torch.no_grad():
        padded = model(batch(p2, c2, m2, v2, j2))["loss"]
        flagged = model(batch(p2, c2, fm, v2, fj))["loss"]
    assert torch.allclose(padded, reference, atol=1e-6, rtol=1e-6)
    assert torch.allclose(flagged, reference, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("name", ["A1", "A2", "A3X"])
def test_bf16_autocast_forward_backward_finite(name):
    trunk = _build(ARMS[name])
    layers = len(trunk.encoder.layers)
    model = EEGPretrainObjective(
        trunk, hidden_size=D, depths=(1, 3, layers), patch_len=P,
        predictor_size=16, compute_diagnostics=False,
        vicreg_weight=0., sigreg_weight=.05, sigreg_temporally_centered=True,
    ).train()
    patches, coords, valid, mask = _inputs(times=8, seed=71, span=(1, 4))
    valid[:, 6:, :] = valid[:, :, -1] = False
    mask = mask & valid
    patches = patches.clone().requires_grad_(True)
    batch = EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(batch)
        loss = out["loss"]
    assert torch.isfinite(loss), f"{name}: non-finite bf16 loss {loss}"
    loss.backward()
    grad = patches.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert grad[~valid | mask].abs().max() == 0
    assert grad[valid & ~mask].abs().max() > 0
    for pname, param in trunk.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"{name}: missing grad on {pname}"
            assert torch.isfinite(param.grad).all(), f"{name}: non-finite grad on {pname}"
            assert param.grad.abs().max() > 0, f"{name}: zero grad on {pname}"
