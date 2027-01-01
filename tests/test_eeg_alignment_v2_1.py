"""Unit and real-data smoke tests for Alignment v2.1 continuous preprocessing.

Compatible with both standalone execution and pytest::

    MPLCONFIGDIR=/tmp/mpl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/test_eeg_alignment_v2_1.py
"""

from __future__ import annotations

import math

import numpy as np
import torch

from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.runner import _prepare_model_tensors
from neobert.eeg.eval_suite.schema import EvalEpochDataset
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone
from neobert.eeg.preprocess import (
    preprocess_continuous_recording,
    slice_continuous_epoch,
)


def _synth_eeg(n_ch: int = 8, sec: float = 40.0, sfreq: float = 160.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(sec * sfreq)), dtype=np.float64) / sfreq
    sig = np.zeros((n_ch, t.size), dtype=np.float64)
    for c in range(n_ch):
        phase = 0.4 * c
        sig[c] = (
            20.0 * np.sin(2.0 * np.pi * 10.0 * t + phase)
            + 12.0 * np.sin(2.0 * np.pi * 1.0 * t + 0.2 * c)
            + 8.0 * np.sin(2.0 * np.pi * 22.0 * t + 0.1 * c)
            + 3.0 * rng.standard_normal(t.size)
        )
    return sig.astype(np.float32)


def test_single_pass_interior_no_edge_transient():
    sig = _synth_eeg(n_ch=8, sec=40.0, sfreq=160.0)
    rec = preprocess_continuous_recording(
        sig, sfreq=160.0, reference_type="average", target_sfreq=256.0, bandpass=(0.5, 45.0)
    )
    ep, cv, rf = slice_continuous_epoch(rec, sig, start_native=15 * 160, len_native=4 * 160)
    assert ep.shape == (8, 1024)
    assert cv.shape == (8,) and bool(cv.all())
    assert rf.shape == (2,) and np.all(np.isfinite(rf))
    # Interior window endpoints should match continuous neighbors smoothly.
    st_256 = 15 * 256
    en_256 = st_256 + 1024
    left_jump = np.abs(rec.signal_uv_256[:, st_256] - rec.signal_uv_256[:, st_256 - 1]).max()
    right_jump = np.abs(rec.signal_uv_256[:, en_256] - rec.signal_uv_256[:, en_256 - 1]).max()
    typical_step = np.percentile(np.abs(np.diff(rec.signal_uv_256[:, st_256:en_256], axis=-1)), 99)
    assert left_jump < 2.0 * typical_step, f"unexpected left edge jump {left_jump} vs {typical_step}"
    assert right_jump < 2.0 * typical_step, f"unexpected right edge jump {right_jump} vs {typical_step}"


def test_1uv_quantized_safe_and_long_flatline_caught():
    sig = np.round(_synth_eeg(n_ch=8, sec=20.0, sfreq=160.0, seed=11)).astype(np.float32)
    # Use a low-amplitude region quantized to 1 uV so >20% consecutive diffs are 0.
    rng = np.random.default_rng(12)
    sig[0] = np.round(1.5 * np.sin(2.0 * np.pi * 2.0 * (np.arange(sig.shape[1]) / 160.0)) + 0.3 * rng.standard_normal(sig.shape[1]))
    # Sanity check that channel 0 indeed triggers old raw_const > 0.20 heuristic.
    old_raw_const = float((np.abs(np.diff(sig[0, 5 * 160 : 9 * 160])) < 1e-6).mean())
    assert old_raw_const > 0.20, f"expected quantized ch0 raw_const > 0.20, got {old_raw_const}"

    # Inject a genuine 0.6 s (96 native samples) stuck-ADC flatline into channel 3.
    sig[3, 6 * 160 : 6 * 160 + 96] = 17.0
    rec = preprocess_continuous_recording(sig, sfreq=160.0, reference_type="average", target_sfreq=256.0)
    _, cv, _ = slice_continuous_epoch(rec, sig, start_native=5 * 160, len_native=4 * 160, flatline_run_sec=0.5)
    assert bool(cv[0]) is True, "quantized low-amp channel should not be falsely dropped"
    assert bool(cv[3]) is False, "0.6 s stuck-ADC flatline must be flagged invalid"
    for c in (1, 2, 4, 5, 6, 7):
        assert bool(cv[c]) is True


def test_bipolar_skips_car():
    t = np.arange(20 * 100, dtype=np.float64) / 100.0
    # Common-mode signal identical on both bipolar channels; CAR would kill it to zero.
    common = 50.0 * np.sin(2.0 * np.pi * 10.0 * t)
    sig = np.stack([common, common + 2.0 * np.sin(2.0 * np.pi * 20.0 * t)], axis=0).astype(np.float32)
    rec_bi = preprocess_continuous_recording(sig, sfreq=100.0, reference_type="bipolar", target_sfreq=256.0)
    rec_avg = preprocess_continuous_recording(sig, sfreq=100.0, reference_type="average", target_sfreq=256.0)
    assert rec_bi.signal_uv_256.std() > 25.0
    assert rec_avg.signal_uv_256.std() < 5.0


def test_epoch_level_log_rms_preserves_amplitude_contrast():
    t = np.arange(70 * 100, dtype=np.float64) / 100.0
    wave = np.sin(2.0 * np.pi * 2.0 * t)
    ch0 = wave.copy()
    ch1 = 0.9 * wave.copy()
    # First 30 s: low-amplitude wake (~5 uV); next 30 s: high-amplitude N3 delta (~80 uV).
    ch0[:3000] *= 5.0; ch1[:3000] *= 5.0
    ch0[3000:6000] *= 80.0; ch1[3000:6000] *= 80.0
    ch0[6000:] *= 10.0; ch1[6000:] *= 10.0
    sig = np.stack([ch0, ch1], axis=0).astype(np.float32)
    rec = preprocess_continuous_recording(sig, sfreq=100.0, reference_type="bipolar", target_sfreq=256.0)
    _, _, rf_low = slice_continuous_epoch(rec, sig, start_native=0, len_native=3000)
    _, _, rf_high = slice_continuous_epoch(rec, sig, start_native=3000, len_native=3000)
    assert rf_high[0] - rf_low[0] > 2.0, f"expected >2 log-RMS gap, got low={rf_low[0]:.3f}, high={rf_high[0]:.3f}"


def test_zero_cross_recording_leakage():
    sig_a = _synth_eeg(n_ch=8, sec=20.0, sfreq=160.0, seed=1)
    sig_b1 = _synth_eeg(n_ch=8, sec=20.0, sfreq=160.0, seed=2)
    sig_b2 = sig_b1 * 10.0 + 300.0
    rec_a1 = preprocess_continuous_recording(sig_a, sfreq=160.0)
    _ = preprocess_continuous_recording(sig_b1, sfreq=160.0)
    ep_a1, cv_a1, rf_a1 = slice_continuous_epoch(rec_a1, sig_a, start_native=4 * 160, len_native=4 * 160)

    rec_a2 = preprocess_continuous_recording(sig_a, sfreq=160.0)
    _ = preprocess_continuous_recording(sig_b2, sfreq=160.0)
    ep_a2, cv_a2, rf_a2 = slice_continuous_epoch(rec_a2, sig_a, start_native=4 * 160, len_native=4 * 160)
    assert np.array_equal(ep_a1, ep_a2)
    assert np.array_equal(cv_a1, cv_a2)
    assert np.array_equal(rf_a1, rf_a2)


def test_bakas_recording_mode_and_filter_mismatch_guard():
    t = np.arange(30 * 250, dtype=np.float64) / 250.0
    drift = 30.0 * np.sin(2.0 * np.pi * 1.0 * t)
    alpha = 15.0 * np.sin(2.0 * np.pi * 10.0 * t)
    sig = np.stack([(drift + alpha) * (1.0 + 0.05 * c) for c in range(4)], axis=0).astype(np.float32)
    sig -= sig.mean(axis=0, keepdims=True)
    # Add distinct per-channel components so CAR does not cancel.
    for c in range(4):
        sig[c] += 20.0 * np.sin(2.0 * np.pi * 1.0 * t + c * 1.5) + 12.0 * np.sin(2.0 * np.pi * 10.0 * t + c * 1.2)

    rec_b = preprocess_continuous_recording(
        sig, sfreq=250.0, reference_type="average", target_sfreq=256.0,
        bandpass=(4.0, 40.0), notch_freqs=(),
    )
    ep_b, cv_b, rf_b = slice_continuous_epoch(rec_b, sig, start_native=10 * 250, len_native=4 * 250, drop_initial_sec=1.0)
    assert ep_b.shape == (4, 768)  # 3.0 s @ 256 Hz = 6 patches
    spec = np.abs(np.fft.rfft(ep_b[0])) ** 2
    freqs = np.fft.rfftfreq(768, d=1.0 / 256.0)
    p_1hz = float(spec[(freqs >= 0.5) & (freqs <= 1.5)].sum())
    p_10hz = float(spec[(freqs >= 9.0) & (freqs <= 11.0)].sum())
    assert p_1hz < 0.02 * p_10hz, f"1 Hz drift not attenuated enough: p1={p_1hz}, p10={p_10hz}"

    # Verify runner._prepare_model_tensors raises ValueError on confound_filter mismatch.
    ds = EvalEpochDataset(
        signals_uv=ep_b[None, ...],
        channel_names=["C3", "Cz", "C4", "Pz"],
        sfreq=256.0,
        reference_type="average",
        labels=np.array([0], dtype=np.int64),
        subject_ids=["S1"],
        recording_ids=["R1"],
        starts_sec=np.array([10.0]),
        ends_sec=np.array([14.0]),
        task_type="classification",
        num_classes=2,
        dataset_id="synth",
        overlap_status="test",
        split_protocol="test",
        metadata={
            "preproc_applied": "recording_v2_1",
            "confound_filter": "bakas2025",
            "channel_valid": cv_b[None, ...],
            "rms_feat": rf_b[None, ...],
        },
    )
    tiny = EEGNeoBERT(EEGModelConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32, patch_len=128))
    adapter_bad = NeoBrainBERTNeuroAtlasBackbone(tiny, device="cpu", confound_filter="none")
    try:
        _prepare_model_tensors(adapter_bad, ds)
    except ValueError as exc:
        assert "confound_filter" in str(exc)
    else:
        raise AssertionError("expected ValueError on confound_filter mismatch")


def test_real_eegmmidb_v2_1_smoke():
    for cfilt, exp_len in (("none", 1024), ("bakas2025", 768)):
        ds = load_eegmmidb(
            subset="legacy_21_dev",
            task="mi",
            preprocess_mode="recording_v2_1",
            confound_filter=cfilt,
            download=False,
        )
        assert len(ds) == 942
        assert math.isclose(ds.sfreq, 256.0)
        assert ds.signals_uv.shape == (942, 64, exp_len)
        assert np.isfinite(ds.signals_uv).all()
        assert ds.metadata["preproc_applied"] == "recording_v2_1"
        assert ds.metadata["confound_filter"] == cfilt
        cv = ds.metadata["channel_valid"]
        rf = ds.metadata["rms_feat"]
        assert cv.shape == (942, 64) and rf.shape == (942, 2)
        assert np.isfinite(rf).all()
        n_inv = int((~cv).sum())
        n_tot = int(cv.size)
        print(
            f"[v2.1 smoke] filter={cfilt:9s} shape={ds.signals_uv.shape} "
            f"invalid={n_inv}/{n_tot} ({100.0*n_inv/n_tot:.2f}%) "
            f"trials_with_drop={int((~cv).any(axis=1).sum())}/942"
        )


if __name__ == "__main__":
    test_single_pass_interior_no_edge_transient()
    test_1uv_quantized_safe_and_long_flatline_caught()
    test_bipolar_skips_car()
    test_epoch_level_log_rms_preserves_amplitude_contrast()
    test_zero_cross_recording_leakage()
    test_bakas_recording_mode_and_filter_mismatch_guard()
    test_real_eegmmidb_v2_1_smoke()
    print("ALL 7 ALIGNMENT v2.1 TESTS PASSED")
