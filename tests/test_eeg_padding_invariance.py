"""Regression tests for montage padding, invalid-channel masking, and non-leakage.

Compatible with both ``pytest`` and standalone execution::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/test_eeg_padding_invariance.py
"""

from __future__ import annotations

import math

import torch

from neobert.eeg import (
    EEGBatch,
    EEGModelConfig,
    EEGNeoBERT,
    EEGPretrainObjective,
    LUNAEGNeoBERT,
)
from neobert.eeg.data import EEGAugment, EEGCollator
from neobert.eeg.mechanism_diag import _exact_xattn_weights
from neobert.eeg.neuroatlas_adapter import _pool_state
from neobert.eeg.probe import pool_features
from scripts.run_eegmmidb_ablation import _pool_representation


def _make_opt_flags(sparse: bool) -> dict:
    return {
        "sparse_stem": sparse,
        "sparse_spatial_attention": sparse,
        "sparse_temporal_attention": sparse,
        "fused_swiglu": True,
        "native_rmsnorm": True,
    }


def _make_models(sparse: bool = True, include_spd: bool = True, patch_len: int = 32):
    opt = _make_opt_flags(sparse)
    specs = [
        (
            "A0_TS",
            EEGNeoBERT,
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=32,
                patch_len=patch_len,
                layer_types=("t", "s"),
                qk_norm=True,
                optimization=opt,
            ),
        ),
        (
            "A1_CONV",
            EEGNeoBERT,
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=32,
                patch_len=patch_len,
                layer_types=("c", "s"),
                temporal_conv_kernel=5,
                temporal_conv_width=32,
                qk_norm=True,
                optimization=opt,
            ),
        ),
        (
            "B1_FULL",
            EEGNeoBERT,
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=32,
                patch_len=patch_len,
                layer_types=("f", "f"),
                qk_norm=True,
                optimization=opt,
            ),
        ),
        (
            "B2_PAR",
            EEGNeoBERT,
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=32,
                patch_len=patch_len,
                layer_types=("p", "p"),
                qk_norm=True,
                optimization=opt,
            ),
        ),
        (
            "C1_LUNA",
            LUNAEGNeoBERT,
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=32,
                patch_len=patch_len,
                layer_types=("t", "s"),
                qk_norm=True,
                num_queries=6,
                optimization=opt,
            ),
        ),
    ]
    if include_spd:
        specs.append(
            (
                "SPD_TS",
                EEGNeoBERT,
                EEGModelConfig(
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=32,
                    patch_len=patch_len,
                    layer_types=("t", "s"),
                    qk_norm=True,
                    use_spd=True,
                    spd_residual=False,
                    optimization=opt,
                ),
            )
        )
    out = []
    for name, cls, cfg in specs:
        torch.manual_seed(123)
        mod = cls(cfg).eval()
        out.append((name, mod))
    return out


def _make_64ch_inputs(batch: int = 2, times: int = 4, channels: int = 64, patch_len: int = 32, seed: int = 7):
    torch.manual_seed(seed)
    patches = torch.randn(batch, times, channels, patch_len)
    angles = torch.linspace(0, 2 * math.pi * (channels - 1) / channels, channels)
    z = torch.linspace(-0.02, 0.08, channels)
    r = torch.sqrt((0.09**2 - z**2).clamp_min(0.01**2))
    xyz = torch.stack([r * torch.cos(angles), r * torch.sin(angles), z], dim=-1)
    coords = torch.zeros(batch, times, channels, 4)
    coords[..., :3] = xyz[None, None, :, :]
    coords[..., 3] = torch.arange(times, dtype=torch.float32).view(1, times, 1) * 0.5
    valid = torch.ones(batch, times, channels, dtype=torch.bool)
    return patches, coords, valid


def test_padding_invariance():
    # Use patch_len=32 > 19 kept channels so SPD whitening covariance is full-rank.
    patches, coords, valid = _make_64ch_inputs(batch=2, times=4, channels=64, patch_len=32)
    keep_configs = [
        ("trailing", list(range(19))),
        ("interleaved", [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54]),
    ]
    for sparse in (True, False):
        for name, model in _make_models(sparse=sparse, include_spd=True):
            for mode_name, keep in keep_configs:
                drop = sorted(set(range(64)) - set(keep))
                # Condition A: physically sliced 19ch
                p_a = patches[:, :, keep, :].contiguous()
                c_a = coords[:, :, keep, :].contiguous()
                v_a = valid[:, :, keep].contiguous()
                states_a = model(p_a, c_a, mask=None, valid=v_a, grid=(4, 19))

                # Condition C: zero dropped patches & xyz, mark valid=False
                p_c = patches.clone()
                c_c = coords.clone()
                v_c = valid.clone()
                p_c[:, :, drop, :] = 0.0
                c_c[:, :, drop, :3] = 0.0
                v_c[:, :, drop] = False
                states_c = model(p_c, c_c, mask=None, valid=v_c, grid=(4, 64))

                assert len(states_a) == len(states_c)
                for l_idx, (sa, sc) in enumerate(zip(states_a, states_c)):
                    sa4 = sa.reshape(2, 4, 19, -1)
                    sc4 = sc.reshape(2, 4, 64, -1)[:, :, keep, :]
                    torch.testing.assert_close(
                        sc4,
                        sa4,
                        atol=1e-4,
                        rtol=1e-4,
                        msg=f"{name} (sparse={sparse}, {mode_name}) layer {l_idx} Condition C vs A mismatch",
                    )


def test_invalid_channel_noise_invariance():
    patches, coords, valid = _make_64ch_inputs(batch=2, times=4, channels=64, patch_len=32)
    keep = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54]
    drop = sorted(set(range(64)) - set(keep))

    torch.manual_seed(999)
    p_c = patches.clone()
    c_c = coords.clone()
    v_pad = valid.clone()
    p_c[:, :, drop, :] = 0.0
    c_c[:, :, drop, :3] = 0.0
    v_pad[:, :, drop] = False

    p_d = patches.clone()
    c_d = coords.clone()
    p_d[:, :, drop, :] = torch.randn(2, 4, len(drop), 32) * 50.0
    c_d[:, :, drop, :3] = torch.randn(2, 4, len(drop), 3) * 10.0
    c_d[:, :, drop, 3] = torch.randn(2, 4, len(drop)) * 100.0

    p_a = patches[:, :, keep, :].contiguous()
    c_a = coords[:, :, keep, :].contiguous()
    v_a = valid[:, :, keep].contiguous()

    for sparse in (True, False):
        for name, model in _make_models(sparse=sparse, include_spd=True):
            states_a = model(p_a, c_a, mask=None, valid=v_a, grid=(4, 19))
            states_c = model(p_c, c_c, mask=None, valid=v_pad, grid=(4, 64))
            states_d = model(p_d, c_d, mask=None, valid=v_pad, grid=(4, 64))
            for l_idx, (sa, sc, sd) in enumerate(zip(states_a, states_c, states_d)):
                sa4 = sa.reshape(2, 4, 19, -1)
                sc4 = sc.reshape(2, 4, 64, -1)[:, :, keep, :]
                sd4 = sd.reshape(2, 4, 64, -1)[:, :, keep, :]
                torch.testing.assert_close(
                    sd4,
                    sa4,
                    atol=1e-4,
                    rtol=1e-4,
                    msg=f"{name} (sparse={sparse}) layer {l_idx} Condition D vs A mismatch",
                )
                torch.testing.assert_close(
                    sd4,
                    sc4,
                    atol=1e-4,
                    rtol=1e-4,
                    msg=f"{name} (sparse={sparse}) layer {l_idx} Condition D vs C mismatch",
                )

            if isinstance(model, LUNAEGNeoBERT):
                with torch.no_grad():
                    bsz, times, chans, pl = p_d.shape
                    hid = model.config.hidden_size
                    toks = p_d.reshape(bsz, times * chans, pl).masked_fill(~v_pad.reshape(bsz, times * chans, 1), 0.0)
                    ch_h = model.stem(toks, grid=(times, chans)).reshape(bsz, times, chans, hid)
                    xyz = c_d[..., :3].float() / model.coord_scale_xyz
                    lxyz = (model.latent_xyz / model.coord_scale_xyz).view(1, 1, model.num_queries, 3).expand(bsz, times, model.num_queries, 3)
                    kv = (ch_h + model.coord_mlp(xyz)).reshape(bsz * times, chans, hid)
                    q_in = model.latent_queries.expand(bsz * times, -1, -1)
                    w = _exact_xattn_weights(
                        model.unify,
                        q_in,
                        kv,
                        key_valid=v_pad.reshape(bsz * times, chans),
                        q_xyz=lxyz.reshape(bsz * times, model.num_queries, 3),
                        k_xyz=xyz.reshape(bsz * times, chans, 3),
                    )
                    invalid_w = w[:, :, :, drop].abs().max().item()
                    valid_sum = w[:, :, :, keep].sum(dim=-1)
                    assert invalid_w <= 1e-12, f"LUNA unify leaked weight {invalid_w} onto invalid keys"
                    torch.testing.assert_close(valid_sum, torch.ones_like(valid_sum), atol=1e-5, rtol=1e-5)


def test_mixed_montage_batch_invariance():
    p_all, c_all, v_all = _make_64ch_inputs(batch=3, times=4, channels=64, patch_len=32, seed=17)
    s19 = {"patches": p_all[0, :, :19], "coords": c_all[0, :, :19], "valid": v_all[0, :, :19]}
    s64 = {"patches": p_all[1, :, :64], "coords": c_all[1, :, :64], "valid": v_all[1, :, :64]}
    s8 = {"patches": p_all[2, :, :8], "coords": c_all[2, :, :8], "valid": v_all[2, :, :8]}
    collator = EEGCollator()

    batch_combos = [
        ("19_64", [s19, s64], 0),
        ("64_19", [s64, s19], 1),
        ("19_64_8", [s19, s64, s8], 0),
    ]

    for sparse in (True, False):
        for name, model in _make_models(sparse=sparse, include_spd=False):
            solo = model(
                s19["patches"].unsqueeze(0),
                s19["coords"].unsqueeze(0),
                mask=None,
                valid=s19["valid"].unsqueeze(0),
                grid=(4, 19),
            )
            solo_pool = pool_features(solo[-1], s19["valid"].unsqueeze(0))

            for cname, samples, idx19 in batch_combos:
                bat = collator(samples)
                bsz, times, max_c, _ = bat["patches"].shape
                out = model(bat["patches"], bat["coords"], mask=None, valid=bat["valid"], grid=(times, max_c))
                for l_idx, (ss, sb) in enumerate(zip(solo, out)):
                    sb19 = sb.reshape(bsz, times, max_c, -1)[idx19 : idx19 + 1, :, :19, :]
                    ss19 = ss.reshape(1, times, 19, -1)
                    torch.testing.assert_close(
                        sb19,
                        ss19,
                        atol=1e-4,
                        rtol=1e-4,
                        msg=f"{name} (sparse={sparse}, {cname}) layer {l_idx} mixed-batch mismatch",
                    )
                bat_pool = pool_features(out[-1][idx19 : idx19 + 1], bat["valid"][idx19 : idx19 + 1])
                torch.testing.assert_close(
                    bat_pool,
                    solo_pool,
                    atol=1e-4,
                    rtol=1e-4,
                    msg=f"{name} (sparse={sparse}, {cname}) pooled mismatch",
                )


def test_valid_mean_denominator_invariance():
    torch.manual_seed(21)
    bsz, times, c_valid, c_pad, hid = 2, 4, 19, 64, 16
    ch_names_19 = [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
        "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
    ]
    ch_names_64 = ch_names_19 + [f"PAD{i}" for i in range(c_pad - c_valid)]
    h19 = torch.randn(bsz, times, c_valid, hid)
    v19 = torch.ones(bsz, times, c_valid, dtype=torch.bool)
    coords19 = torch.randn(bsz, times, c_valid, 4) * 0.06

    h64 = torch.full((bsz, times, c_pad, hid), 1e4)
    h64[:, :, :c_valid, :] = h19
    v64 = torch.zeros(bsz, times, c_pad, dtype=torch.bool)
    v64[:, :, :c_valid] = True
    coords64 = torch.full((bsz, times, c_pad, 4), 0.5)
    coords64[:, :, :c_valid, :] = coords19

    # 1. probe.pool_features
    torch.testing.assert_close(
        pool_features(h64.reshape(bsz, times * c_pad, hid), v64),
        pool_features(h19.reshape(bsz, times * c_valid, hid), v19),
        atol=1e-5,
        rtol=1e-5,
    )

    # 2. neuroatlas_adapter._pool_state across all modes
    for mode in ("valid_mean", "valid_mean_std", "lateralized"):
        p19 = _pool_state(h19.reshape(bsz, times * c_valid, hid), v19, times, c_valid, mode, ch_names_19)
        p64 = _pool_state(h64.reshape(bsz, times * c_pad, hid), v64, times, c_pad, mode, ch_names_64)
        torch.testing.assert_close(p64, p19, atol=1e-4, rtol=1e-4, msg=f"_pool_state mode={mode} mismatch")

    # 3. protocol_v1 _pool_representation
    m19, l19 = _pool_representation(h19.reshape(bsz, times * c_valid, hid), v19, coords19)
    m64, l64 = _pool_representation(h64.reshape(bsz, times * c_pad, hid), v64, coords64)
    torch.testing.assert_close(torch.from_numpy(m64), torch.from_numpy(m19), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.from_numpy(l64), torch.from_numpy(l19), atol=1e-5, rtol=1e-5)


def test_invalid_channel_gradient_is_zero():
    p_base, c_base, v_base = _make_64ch_inputs(batch=2, times=4, channels=64, patch_len=32, seed=31)
    keep = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54]
    drop = sorted(set(range(64)) - set(keep))
    v_pad = v_base.clone()
    v_pad[:, :, drop] = False

    torch.manual_seed(32)
    p_base[:, :, drop, :] = torch.randn(2, 4, len(drop), 32) * 5.0
    c_base[:, :, drop, :3] = torch.randn(2, 4, len(drop), 3) * 0.5

    for sparse in (True, False):
        for name, model in _make_models(sparse=sparse, include_spd=False):
            model.zero_grad(set_to_none=True)
            p_in = p_base.clone().detach().requires_grad_(True)
            c_in = c_base.clone().detach().requires_grad_(True)
            states = model(p_in, c_in, mask=None, valid=v_pad, grid=(4, 64))
            last4 = states[-1].reshape(2, 4, 64, -1)
            loss = last4[v_pad].pow(2).mean() + pool_features(states[-1], v_pad).sum()
            loss.backward()

            assert p_in.grad is not None and c_in.grad is not None
            assert torch.isfinite(p_in.grad).all(), f"{name}: non-finite patch grad"
            assert torch.isfinite(c_in.grad).all(), f"{name}: non-finite coord grad"
            p_inv_max = p_in.grad[~v_pad].abs().max().item()
            c_inv_max = c_in.grad[~v_pad].abs().max().item()
            p_val_max = p_in.grad[v_pad].abs().max().item()
            assert p_inv_max == 0.0, f"{name} (sparse={sparse}): non-zero invalid patch grad {p_inv_max}"
            assert c_inv_max == 0.0, f"{name} (sparse={sparse}): non-zero invalid coord grad {c_inv_max}"
            assert p_val_max > 0.0, f"{name} (sparse={sparse}): zero valid patch grad"
            for pname, param in model.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"{name}: non-finite param grad {pname}"


def test_channel_dropout_matches_padding_semantics():
    p_base, c_base, v_base = _make_64ch_inputs(batch=2, times=4, channels=64, patch_len=32, seed=41)
    sample = {"patches": p_base, "coords": c_base, "valid": v_base}
    aug = EEGAugment(channel_dropout=0.5)
    gen = torch.Generator(device="cpu").manual_seed(42)
    aug_out = aug(sample, generator=gen)

    # Verify dropped channels are both valid=False and zeroed in patches
    dropped_mask = ~aug_out["valid"]
    assert bool(dropped_mask.any()), "channel_dropout=0.5 dropped no channels"
    assert aug_out["patches"][dropped_mask].abs().max().item() == 0.0

    # Compare augmented output vs manually constructed Condition C (zeros on dropped)
    p_c = p_base.clone()
    p_c[dropped_mask] = 0.0
    for name, model in _make_models(sparse=True, include_spd=False):
        s_aug = model(aug_out["patches"], aug_out["coords"], mask=None, valid=aug_out["valid"], grid=(4, 64))[-1]
        s_c = model(p_c, c_base, mask=None, valid=aug_out["valid"], grid=(4, 64))[-1]
        torch.testing.assert_close(s_aug, s_c, atol=0.0, rtol=0.0, msg=f"{name}: EEGAugment != Condition C")

    # Verify EEGPretrainObjective loss invariance on mixed-montage batch under invalid-channel noise
    s19 = {"patches": p_base[0, :, :19], "coords": c_base[0, :, :19], "valid": v_base[0, :, :19]}
    s64 = {"patches": p_base[1, :, :64], "coords": c_base[1, :, :64], "valid": v_base[1, :, :64]}
    bat = EEGCollator()([s19, s64])
    valid_b = bat["valid"]
    mask_b = torch.zeros_like(valid_b)
    mask_b[:, 1:3, :19] = True
    mask_b = mask_b & valid_b

    torch.manual_seed(55)
    p_noisy = bat["patches"].clone()
    c_noisy = bat["coords"].clone()
    inv_b = ~valid_b
    p_noisy[inv_b] = torch.randn(int(inv_b.sum().item()), 32) * 50.0
    c_noisy[inv_b] = torch.randn(int(inv_b.sum().item()), 4) * 10.0

    batch_clean = EEGBatch(patches=bat["patches"], coords=bat["coords"], mask=mask_b, valid=valid_b)
    batch_noisy = EEGBatch(patches=p_noisy, coords=c_noisy, mask=mask_b, valid=valid_b)

    for name, model in _make_models(sparse=True, include_spd=False):
        torch.manual_seed(77)
        obj = EEGPretrainObjective(
            model,
            hidden_size=16,
            depths=(1, 2),
            patch_len=32,
            predictor_size=16,
            sigreg_weight=0.05,
        ).eval()
        with torch.no_grad():
            # Reset RNG before each call because SIGReg draws fresh random projections.
            torch.manual_seed(100)
            loss_clean = obj(batch_clean)["loss"]
            torch.manual_seed(100)
            loss_noisy = obj(batch_noisy)["loss"]
        torch.testing.assert_close(
            loss_noisy,
            loss_clean,
            atol=1e-6,
            rtol=1e-6,
            msg=f"{name}: EEGPretrainObjective leaked invalid-channel noise into loss",
        )


if __name__ == "__main__":
    test_padding_invariance()
    test_invalid_channel_noise_invariance()
    test_mixed_montage_batch_invariance()
    test_valid_mean_denominator_invariance()
    test_invalid_channel_gradient_is_zero()
    test_channel_dropout_matches_padding_semantics()
    print("ALL 6 PADDING/MASK-LEAKAGE REGRESSION TESTS PASSED")
