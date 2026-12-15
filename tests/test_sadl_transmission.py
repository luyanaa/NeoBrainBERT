"""Narrow deterministic tests for SADL task-conditioned transmission diagnostics."""

import copy
import json
import math

import pytest
import torch

from neobert.eeg.capacity import excitation_capacity
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.objectives import EEGBatch
from scripts.sadl_transmission import (
    BANDS_HZ,
    TARGET_DIM,
    TARGET_GROUPS,
    _band_power_from_psd,
    _geometry,
    _one_sided_psd,
    _ridge_scores,
    _window_targets,
    luna_report,
    transmission_report,
)


def _assert_json_native(value):
    text = json.dumps(value, allow_nan=False)
    assert isinstance(text, str)


def _assert_no_tensors(value):
    if torch.is_tensor(value):
        raise AssertionError("tensor stored in final JSON")
    if isinstance(value, dict):
        for item in value.values():
            _assert_no_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_tensors(item)


def _coords(batch, times, channels):
    coords = torch.zeros(batch, times, channels, 4)
    xs = [-0.06, 0.06, 0.0, -0.03][:channels]
    ys = [0.0, 0.0, -0.06, -0.06][:channels]
    coords[..., 0] = torch.tensor(xs + [0.0] * (channels - len(xs)))
    coords[..., 1] = torch.tensor(ys + [0.0] * (channels - len(ys)))
    coords[..., 2] = 0.05
    coords[..., 3] = torch.arange(times).view(1, times, 1) * 0.5
    return coords


def _ee_model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return EEGNeoBERT(
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=4,
                num_attention_heads=2,
                intermediate_size=32,
                patch_len=128,
                stem_type="hybrid",
                layer_types=("t", "s", "t", "f"),
                fix_init_weight=False,
            )
        )


def _luna_model(num_queries=4):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        return LUNAEGNeoBERT(
            EEGModelConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=32,
                patch_len=8,
                stem_type="linear",
                layer_types=("s", "t"),
                num_queries=num_queries,
                fix_init_weight=False,
            )
        )


def _batch(sid, seed, batch=2, times=4, channels=4, patch_len=128, mask_value=False):
    generator = torch.Generator().manual_seed(seed)
    patches = torch.randn(batch, times, channels, patch_len, generator=generator)
    coords = _coords(batch, times, channels)
    valid = torch.ones(batch, times, channels, dtype=torch.bool)
    if channels >= 4:
        valid[..., -1] = False
    mask = torch.full((batch, times, channels), mask_value, dtype=torch.bool)
    mask[:, :2] = True
    return EEGBatch(
        patches=patches,
        coords=coords,
        mask=mask,
        valid=valid,
        subject_ids=torch.full((batch,), sid),
    )


def test_transmission_report_readonly_mask_ignored_and_json_native():
    model = _ee_model()
    model.train()  # report must temporarily eval and restore this
    cal_a = _batch(1, 21)
    cal_b = _batch(2, 22)
    ev = _batch(3, 23)
    state_before = {k: v.clone() for k, v in model.state_dict().items()}
    rng_before = torch.random.get_rng_state()
    modes_before = [m.training for m in model.modules()]

    report = transmission_report(model, [cal_a, cal_b], [ev])
    _assert_json_native(report)
    _assert_no_tensors(report)
    assert report["masked"] is False
    assert report["subjects"]["subject_disjoint"] is True
    assert report["subjects"]["calibration"] == [1, 2]
    assert report["subjects"]["evaluation"] == [3]
    assert report["capacity"]["calibration"]["valid_tokens"] == 48
    assert report["capacity"]["calibration"]["sampled_tokens"] == 48
    assert report["capacity"]["calibration"]["windows"] == 4
    assert "NOT labeled motor-imagery (MI)" in report["targets"]["proxy_note"]
    assert set(report["decodability"]["taps"]) == {"stem", "states_2", "last"}
    for tap in ("stem", "states_2", "last"):
        stats = report["capacity"]["evaluation"]["taps"][tap]
        assert stats["sample_count"] == 24
        for key in ("excitation", "temporal_excitation", "spatial_excitation"):
            assert stats[key] is None or 0.0 <= stats[key] <= 1.0
        for key in ("temporal_energy_fraction", "spatial_energy_fraction"):
            assert stats[key] is None or 0.0 <= stats[key] <= 1.0
    for key, value in report["capacity"]["evaluation"]["transmission"].items():
        assert value is None or 0.0 <= value <= 1.0

    # Read-only: params, grads, requires_grad, training modes, and RNG untouched.
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert [m.training for m in model.modules()] == modes_before
    for k, v in model.state_dict().items():
        assert torch.equal(v, state_before[k]), k
    for parameter in model.parameters():
        assert parameter.requires_grad and parameter.grad is None

    # Mask is ignored: identical data with different mask flags gives same report.
    cal_masked = [_batch(1, 21, mask_value=True), _batch(2, 22, mask_value=False)]
    ev_masked = _batch(3, 23, mask_value=True)
    assert transmission_report(model, cal_masked, [ev_masked]) == report


def test_transmission_report_matches_unmasked_taps_and_honors_valid():
    model = _ee_model().eval()
    cal = [_batch(1, 31), _batch(2, 32)]
    ev = [_batch(3, 33)]
    report = transmission_report(model, cal, ev)
    with torch.no_grad():
        rows = []
        for batch in cal:
            states = model(
                batch.patches, batch.coords, mask=None, valid=batch.valid
            )
            states_2 = states[2].reshape(-1, states[2].shape[-1])[batch.valid.flatten()]
            rows.append(states_2)
        expected = float(excitation_capacity(torch.cat(rows, dim=0)))
    got = report["capacity"]["calibration"]["taps"]["states_2"]["excitation"]
    assert got == pytest.approx(expected, abs=1e-6)

    # Dirty values in invalid padding cannot leak into report or targets.
    clean = _batch(1, 41)
    dirty = copy.deepcopy(clean)
    dirty.patches[~dirty.valid] = 1e5
    dirty.coords[~dirty.valid] = float("nan")
    clean_ev = _batch(2, 42)
    dirty_ev = copy.deepcopy(clean_ev)
    dirty_ev.patches[~dirty_ev.valid] = 1e5
    dirty_ev.coords[~dirty_ev.valid] = float("nan")
    assert transmission_report(model, [clean], [clean_ev]) == transmission_report(
        model, [dirty], [dirty_ev]
    )

    overlap = _batch(1, 51)
    with pytest.raises(ValueError, match="disjoint"):
        transmission_report(model, [clean], [overlap])
    no_subjects = _batch(1, 52)
    no_subjects.subject_ids = None
    eval_no_subjects = _batch(2, 53)
    eval_no_subjects.subject_ids = None
    report_no_ids = transmission_report(model, [no_subjects], [eval_no_subjects])
    assert report_no_ids["subjects"]["subject_disjoint"] is None


def test_spectral_targets_use_proper_psd_units_and_proxies():
    sfreq = 256.0
    times, patch_len, channels = 30, 128, 4
    t = torch.arange(times * patch_len, dtype=torch.float32) / sfreq

    def sig(freqs, amps):
        return torch.stack(
            [a * torch.sin(2.0 * math.pi * f * t) for f, a in zip(freqs, amps)]
        )

    base = sig([10.0, 20.0, 10.0, 5.0], [1.0, 1.0, 1.0, 1.0])  # (C, L)
    patches = base.reshape(channels, times, patch_len).permute(
        1, 0, 2
    ).unsqueeze(0)
    coords = _coords(1, times, channels)
    valid = torch.ones(1, times, channels, dtype=torch.bool)
    targets = _window_targets(patches, coords, valid, sfreq)
    assert targets.shape == (1, TARGET_DIM)
    values = {}
    offset = 0
    for name, components in TARGET_GROUPS:
        values[name] = targets[0, offset : offset + len(components)]
        offset += len(components)
    assert values["lateral_mu_beta_asymmetry"][0].item() == pytest.approx(1.0, abs=1e-4)
    assert values["lateral_mu_beta_asymmetry"][1].item() == pytest.approx(-1.0, abs=1e-4)
    # Channels 2 and 3 both have y < -0.015 m; only channel 2 carries 10 Hz.
    assert values["posterior_alpha"][0].item() == pytest.approx(
        math.log(0.25), abs=1e-4
    )
    assert values["temporal_bandpower_envelope"][0].item() < 1e-4
    assert values["nuisance_amplitude"][0].item() == pytest.approx(
        math.log(0.5) / 2.0, abs=1e-3
    )

    # Proper spectral units: PSD density integrated over Hz recovers mean square.
    psd, freqs, df = _one_sided_psd(base[:1], sfreq)
    assert df == pytest.approx(1.0 / 15.0)
    band_powers = _band_power_from_psd(psd, freqs, df)
    assert float(band_powers.sum()) == pytest.approx(
        float(base[0].square().mean()), abs=1e-5
    )
    assert float(band_powers[0, 2]) == pytest.approx(0.5, abs=1e-5)
    assert BANDS_HZ["alpha_mu"] == (8.0, 12.0)
    assert BANDS_HZ["beta"] == (12.0, 30.0)
    geometry = _geometry([(1, times, channels, patch_len)], sfreq)
    assert geometry["patch_seconds"] == [0.5]
    assert geometry["window_seconds"] == [15.0]
    assert geometry["full_window_df_hz"] == [pytest.approx(1.0 / 15.0)]
    assert geometry["patch_df_hz"] == [2.0]

    # Invalid dirty patches/channel are ignored.
    dirty = patches.clone()
    dirty[:, :, 3, :] = float("nan")
    dirty_valid = valid.clone()
    dirty_valid[..., 3] = False
    clean_masked = patches.clone()
    clean_masked[:, :, 3, :] = 0.0
    clean_targets = _window_targets(clean_masked, coords, dirty_valid, sfreq)
    dirty_targets = _window_targets(dirty, coords, dirty_valid, sfreq)
    assert torch.isfinite(dirty_targets[0, [0, 1, 2, 3, 4]]).all()
    torch.testing.assert_close(dirty_targets, clean_targets, rtol=0, atol=1e-6, equal_nan=True)

    # Amplitude control scales with signal amplitude.
    scaled = _window_targets(patches * 2.0, coords, valid, sfreq)
    delta = scaled[0, TARGET_DIM - 2] - targets[0, TARGET_DIM - 2]
    assert delta.item() == pytest.approx(math.log(2.0), abs=1e-5)


def test_transmission_report_geometry_and_probes_are_deterministic():
    model = _ee_model().eval()
    cal = [_batch(1, 61, batch=3), _batch(2, 62, batch=3)]
    ev = [_batch(3, 63, batch=3)]
    report = transmission_report(model, cal, ev)
    _assert_json_native(report)
    assert report["geometry"]["patch_seconds"] == [0.5]
    assert report["geometry"]["patch_df_hz"] == [2.0]
    assert report["geometry"]["full_window_df_hz"] == [0.5]  # T=4, 2 s window
    dec = report["decodability"]
    assert dec["ridge_lambda"] == 1.0
    for tap in ("stem", "states_2", "last"):
        for pool in ("mean", "lateralized"):
            for group, components in TARGET_GROUPS:
                entry = dec["taps"][tap][pool][group]
                assert entry["components"] == list(components)
                assert entry["n_cal"] == 6
                assert entry["n_eval"] == 3
                for value in entry["r2_components"] + entry["pearson_components"]:
                    assert value is None or math.isfinite(value)
    # Exact deterministic repeat.
    assert transmission_report(model, cal, ev) == report


def test_ridge_probe_fits_calibration_only_and_does_not_use_eval_for_scaling():
    # Closed-form reference trained on calibration means/std only.
    generator = torch.Generator().manual_seed(9)
    x_cal = torch.randn(24, 3, generator=generator, dtype=torch.float64)
    y_cal = x_cal @ torch.tensor([[2.0], [-1.0], [0.5]], dtype=torch.float64)
    x_eval = torch.randn(4, 3, generator=generator, dtype=torch.float64)
    y_eval = x_eval @ torch.tensor([[2.0], [-1.0], [0.5]], dtype=torch.float64)
    r2s, pearsons = _ridge_scores(x_cal, y_cal, x_eval, y_eval)
    mean = x_cal.mean(0)
    std = x_cal.std(0, unbiased=False)
    zc, ze = (x_cal - mean) / std, (x_eval - mean) / std
    ym = y_cal.mean(0, keepdim=True)
    gram = zc.T @ zc + torch.eye(3, dtype=torch.float64)
    pred = ze @ torch.linalg.solve(gram, zc.T @ (y_cal - ym)) + ym
    denom = (y_eval - ym).square().sum()
    expected_r2 = 1.0 - (y_eval - pred).square().sum() / denom
    assert r2s[0] == pytest.approx(float(expected_r2), abs=1e-9)
    assert pearsons[0] > 0.99
    # A constant calibration target yields a cal-intercept-only prediction; R2
    # is measured against calibration mean, never refit on eval labels.
    y_const = torch.ones_like(y_cal)
    r2_const, pearson_const = _ridge_scores(
        x_cal,
        y_const,
        x_eval,
        torch.tensor([[9.0], [11.0], [13.0], [15.0]], dtype=torch.float64),
    )
    assert r2_const[0] == pytest.approx(0.0)
    assert pearson_const[0] is None  # constant eval prediction has undefined r
    with pytest.raises(ValueError, match="sfreq"):
        transmission_report(_ee_model().eval(), [], [], sfreq=0.0)
    empty = transmission_report(_ee_model().eval(), [], [])
    _assert_json_native(empty)
    assert empty["capacity"]["calibration"]["taps"]["last"]["excitation"] is None
    assert empty["decodability"]["taps"]["last"]["mean"]["posterior_alpha"]["r2"] is None


def test_luna_report_native_alignment_query_utilization_and_readonly():
    model = _luna_model(num_queries=4)
    model.train()
    batch = _batch(1, 71, batch=2, times=3, channels=5, patch_len=8, mask_value=True)
    batch.valid[0, 1, :] = False  # fully masked window
    batch.valid[..., 4] = False  # padded channel
    state_before = {k: v.clone() for k, v in model.state_dict().items()}
    rng_before = torch.random.get_rng_state()
    modes_before = [m.training for m in model.modules()]

    report = luna_report(model, batch)
    _assert_json_native(report)
    _assert_no_tensors(report)
    assert report["weights"]["status"] == "initialization-only"
    assert report["weights"]["trained"] is False
    assert report["model"]["num_queries"] == 4
    assert report["model"]["type"] == "LUNAEGNeoBERT"
    assert report["batch"]["valid_windows"] == 5
    assert report["batch"]["valid_tokens"] == 20
    layout = report["compression"]["layout"]
    assert layout["per_time_window"] is True
    assert layout["channel_shape"][1:3] == [3, 5]
    assert layout["latent_shape"][1:3] == [3, 4]
    assert report["compression"]["queries_per_channel"] == pytest.approx(0.8)

    align = report["channel_to_query_alignment"]
    assert 0.0 <= align["attention_entropy_mean"] <= 1.0
    assert len(align["attention_entropy_per_query"]) == 4
    assert all(0.0 <= v <= 1.0 for v in align["attention_entropy_per_query"])
    assert 0.0 < align["attention_max_weight_mean"] <= 1.0
    assert 1.0 <= align["attention_effective_channels_mean"] <= 4.0

    util = report["query_utilization"]
    assert len(util["energy_share"]) == 4
    assert sum(util["energy_share"]) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < util["effective_queries"] <= 4.0
    assert util["dead_queries"] >= 0
    assert util["within_window_effective_rank_fraction_mean"] <= 1.0
    assert -1.0 <= util["within_window_latent_cosine_mean"] <= 1.0

    fidelity = report["compression_fidelity"]
    for key in (
        "window_mean_transmission",
        "channel_roundtrip_transmission",
        "window_mean_channel_excitation",
        "window_mean_latent_excitation",
    ):
        value = fidelity[key]
        assert value is None or 0.0 <= value <= 1.0
    assert fidelity["roundtrip_sampled_tokens"] == 20

    # Read-only checks.
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert [m.training for m in model.modules()] == modes_before
    for k, v in model.state_dict().items():
        assert torch.equal(v, state_before[k])
    for parameter in model.parameters():
        assert parameter.requires_grad and parameter.grad is None

    # Deterministic, mask ignored, and dirty invalid tokens/coords ignored.
    assert luna_report(model, batch) == report
    mask_changed = copy.deepcopy(batch)
    mask_changed.mask = ~mask_changed.mask
    assert luna_report(model, mask_changed) == report
    dirty = copy.deepcopy(batch)
    dirty.patches[~dirty.valid] = 1e5
    dirty.coords[~dirty.valid] = float("nan")
    assert luna_report(model, dirty) == report


def test_luna_report_rejects_non_luna_and_handles_empty_valid():
    with pytest.raises(ValueError, match="LUNAEGNeoBERT"):
        luna_report(_ee_model().eval(), _batch(1, 81, times=2, channels=4, patch_len=128))
    luna = _luna_model(num_queries=3).eval()
    batch = _batch(1, 82, batch=1, times=2, channels=4, patch_len=8)
    batch.valid[:] = False
    report = luna_report(luna, batch)
    _assert_json_native(report)
    _assert_no_tensors(report)
    assert report["batch"]["valid_windows"] == 0
    assert report["batch"]["valid_tokens"] == 0
    assert report["query_utilization"]["energy_share"] is None
    assert report["channel_to_query_alignment"]["attention_entropy_mean"] is None
    assert report["compression_fidelity"]["window_mean_transmission"] is None
