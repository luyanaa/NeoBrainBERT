"""Tests verifying P2 Native bitwise equivalence with ShardWriter + ShardedEEGDataset.

Compatible with both standalone execution and pytest::

    MPLCONFIGDIR=/tmp/mpl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/test_eeg_native_pipeline.py
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from neobert.eeg.data import coords_from_names
from neobert.eeg.preprocess import (
    PreprocessConfig,
    preprocess_native_recording,
    slice_native_epoch,
)
from neobert.eeg.shards import ShardedEEGDataset, ShardWriter


_CH_19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]


def _synth_eeg(n_ch: int = 19, sec: float = 45.0, sfreq: float = 160.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(sec * sfreq)), dtype=np.float64) / sfreq
    sig = np.zeros((n_ch, t.size), dtype=np.float64)
    for c in range(n_ch):
        sig[c] = (
            25.0 * np.sin(2.0 * np.pi * 10.0 * t + 0.3 * c)
            + 12.0 * np.sin(2.0 * np.pi * 1.2 * t + 0.2 * c)
            + 4.0 * rng.standard_normal(t.size)
        )
    return sig.astype(np.float32)


def test_p2_native_bitwise_matches_shard_writer_and_dataset():
    sig = _synth_eeg(n_ch=19, sec=45.0, sfreq=160.0, seed=42)
    cfg = PreprocessConfig(
        target_sfreq=256.0,
        bandpass=(0.5, 45.0),
        highpass_before_resample=0.5,
        notch_freqs=(50.0, 60.0),
        window_seconds=15.0,
        window_stride_seconds=15.0,
        max_abs_uv=500.0,
        min_std_uv=0.1,
        max_constant_frac=0.20,
        min_valid_channel_frac=0.50,
        min_valid_channels=8,
        allow_sparse=False,
        unit_scale=1.0,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "corpus"
        writer = ShardWriter(root_dir=root, config=cfg, compression="none")
        n_written = writer.add_record(
            signal=sig,
            sfreq=160.0,
            channel_names=_CH_19,
            dataset_id="synth_p2",
            subject_id="S01",
            reference_type="average",
            split="train",
        )
        assert n_written == 3
        writer.finalize()

        ds = ShardedEEGDataset(
            root_dir=root,
            split="train",
            patch_samples=128,
            patch_stride=128,
            normalization="robust",
            clamp=10.0,
            asinh=False,
            verify=True,
        )
        assert len(ds) == 3
        shard_sample = ds[1]  # window [15s, 30s)

    qc = preprocess_native_recording(
        sig, sfreq=160.0, reference_type="average",
        target_sfreq=256.0, bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0),
        window_seconds=15.0, allow_sparse=False,
    )
    seg_norm, ch_valid, rms_feat = slice_native_epoch(
        qc, native_sfreq=160.0, start_native=15 * 160, len_native=15 * 160,
        drop_initial_sec=0.0, clamp=10.0, int16_roundtrip=True, max_abs_uv=500.0,
    )
    assert seg_norm.shape == (19, 3840)
    assert rms_feat.shape == (2,) and np.isfinite(rms_feat).all()

    patches_p2 = torch.from_numpy(seg_norm).unfold(-1, 128, 128).transpose(0, 1).contiguous()
    c4 = coords_from_names(_CH_19, strict=True, normalize=False)
    coords_p2 = c4[None, :, :].expand(30, 19, 4).clone()
    centres = (torch.arange(30, dtype=torch.float32) * 128 + 64 - 1920) / 256.0
    coords_p2[..., 3] = centres[:, None]
    valid_p2 = torch.from_numpy(ch_valid)[None, :].expand(30, 19).clone()

    p_diff = (patches_p2 - shard_sample["patches"]).abs().max().item()
    c_diff = (coords_p2 - shard_sample["coords"]).abs().max().item()
    v_eq = bool(torch.equal(valid_p2, shard_sample["valid"]))
    assert p_diff == 0.0, f"patches max_abs vs ShardedEEGDataset = {p_diff}"
    assert c_diff == 0.0, f"coords max_abs vs ShardedEEGDataset = {c_diff}"
    assert v_eq, "valid mask mismatch vs ShardedEEGDataset"

    # Also verify float32 vs int16_roundtrip stays tiny (< 5e-4)
    seg_f32, _, _ = slice_native_epoch(
        qc, native_sfreq=160.0, start_native=15 * 160, len_native=15 * 160,
        drop_initial_sec=0.0, clamp=10.0, int16_roundtrip=False,
    )
    f32_diff = float(np.max(np.abs(seg_f32 - seg_norm)))
    assert f32_diff < 5e-4, f"float32 vs int16_roundtrip diff {f32_diff}"


def test_p2_native_half_open_lengths_bipolar_isolation_and_bleed():
    sig_160 = _synth_eeg(n_ch=19, sec=45.0, sfreq=160.0, seed=1)
    qc_std = preprocess_native_recording(sig_160, 160.0, "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0))
    qc_clean = preprocess_native_recording(sig_160, 160.0, "average", bandpass=(4.0, 40.0), notch_freqs=())
    ep_std, _, _ = slice_native_epoch(qc_std, 160.0, 15 * 160, 4 * 160, drop_initial_sec=0.0)
    ep_clean, _, _ = slice_native_epoch(qc_clean, 160.0, 15 * 160, 4 * 160, drop_initial_sec=1.0)
    assert ep_std.shape == (19, 1024)
    assert ep_clean.shape == (19, 768)

    # Zero cross-recording leakage
    sig_other = _synth_eeg(n_ch=19, sec=45.0, sfreq=160.0, seed=9) * 5.0
    _ = preprocess_native_recording(sig_other, 160.0, "average")
    qc_std2 = preprocess_native_recording(sig_160, 160.0, "average", bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0))
    ep_std2, _, _ = slice_native_epoch(qc_std2, 160.0, 15 * 160, 4 * 160, drop_initial_sec=0.0)
    assert np.array_equal(ep_std, ep_std2)

    # Bipolar skips CAR
    t = np.arange(30 * 100, dtype=np.float64) / 100.0
    cm = 40.0 * np.sin(2.0 * np.pi * 10.0 * t)
    bi_sig = np.stack([cm, cm + 2.0 * np.sin(2.0 * np.pi * 20.0 * t)], axis=0).astype(np.float32)
    qc_bi = preprocess_native_recording(bi_sig, 100.0, "bipolar", allow_sparse=True)
    qc_avg = preprocess_native_recording(bi_sig, 100.0, "average", allow_sparse=True)
    assert qc_bi.signal_uv.std() > 20.0 and qc_avg.signal_uv.std() < 5.0

    # Quantify zero-phase impulse bleed from t = -0.5 s into [0, 4 s)
    imp = np.zeros((2, 30 * 160), dtype=np.float32)
    t_imp = 15 * 160 - 80  # 0.5 s before t=15.0 s
    imp[0, t_imp] = 200.0
    imp[1, t_imp] = -200.0
    for name, bp, nf in [("P2_0.5_45", (0.5, 45.0), (50.0, 60.0)), ("P3_4_40", (4.0, 40.0), ())]:
        qci = preprocess_native_recording(imp, 160.0, "average", bandpass=bp, notch_freqs=nf, allow_sparse=True)
        st = 15 * 256
        pre_e = float(np.sum(qci.signal_uv[0, st - 256 : st + 1] ** 2))
        post_e = float(np.sum(qci.signal_uv[0, st : st + 1024] ** 2))
        ratio = post_e / max(pre_e + post_e, 1e-12)
        print(f"[bleed] {name}: impulse@-0.5s post-[0,4s) energy_frac={ratio:.4f}")
        assert math.isfinite(ratio)


if __name__ == "__main__":
    test_p2_native_bitwise_matches_shard_writer_and_dataset()
    test_p2_native_half_open_lengths_bipolar_isolation_and_bleed()
    print("ALL P2 NATIVE PIPELINE TESTS PASSED")
