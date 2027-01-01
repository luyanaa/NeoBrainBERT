"""Comprehensive tests for Alignment v2 (Priority A, B, and C)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import savemat

from neobert.eeg.benchmark import (
    PROTOCOL_EVAL_DATASETS,
    PROTOCOLS,
    apply_confound_filter,
    classification_metrics,
    make_random_init_reference,
    regression_metrics,
    sleep_cohort_hypnogram_metrics,
    sleep_hypnogram_metrics,
    szcore_event_metrics,
)
from neobert.eeg.data import coords_from_names, is_bipolar_montage
from neobert.eeg.eval_suite.baselines import CSPLDABaseline, EEGNetBaseline
from neobert.eeg.eval_suite.datasets import (
    load_brain_age_csv,
    load_chb_mit,
    load_faced,
    load_isruc_sleep,
    load_seed_v,
    load_siena,
    load_tuab,
    load_tuev,
    parse_bnci2014_001_mat,
    parse_chb_mit_summary,
    parse_siena_seizure_list,
)
from neobert.eeg.eval_suite.schema import (
    BlockedDatasetResult,
    EvalEpochDataset,
    lodo_dataset_splits,
    official_patient_splits,
    session_splits,
    split_fingerprint,
    subject_grouped_kfold_splits,
    subject_loso_splits,
)
from neobert.eeg.eval_suite.stats import (
    bonferroni_equivalence_ci,
    holm_adjust,
    paired_subject_bootstrap,
)
from neobert.eeg.finetune import (
    EEGPTAdapterModel,
    SpatialChannelAdapter,
    build_llrd_param_groups,
    fit_eegpt_adapter,
    fit_finetune_llrd,
    fit_lpft,
    set_drop_path_rate,
)
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.neuroatlas_adapter import (
    GEN2499_PRETRAIN_DATASETS,
    NeoBrainBERTNeuroAtlasBackbone,
    overlap_status_for_dataset,
)
from neobert.eeg.preprocess import DEFAULT_HELD_OUT_DATASETS
from neobert.eeg.probe import (
    evaluate_probe,
    evaluate_regression_probe,
    fit_probe,
    fit_regression_probe,
    fit_sklearn_linear_probe,
)


def _tiny_cfg(**kwargs) -> EEGModelConfig:
    base = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=32,
        stem_type="hybrid",
        layer_types=("t", "s"),
        qk_norm=True,
        layer_scale_init=0.1,
        fix_init_weight=True,
    )
    base.update(kwargs)
    return EEGModelConfig(**base)


def test_heldout_registry_expanded_and_protocol_eval_separate():
    expected = {
        "bnci2014_001", "bcic_2a", "bnci2014_004", "bcic_2b",
        "tuab", "tuev", "tusz", "faced", "seed", "seed_v", "mobi",
        "kaggle_ern", "bci_ner", "physiop300", "isruc_sleep",
        "sleep_edf", "hmc", "chb_mit", "siena", "caueeg",
    }
    assert expected <= set(DEFAULT_HELD_OUT_DATASETS)
    assert "eegmmidb" not in DEFAULT_HELD_OUT_DATASETS
    assert "eegmmidb" in PROTOCOL_EVAL_DATASETS
    assert "frozen_eegpt_adapter" in PROTOCOLS


def test_random_init_resets_luna_bare_parameters_and_norms():
    cfg = _tiny_cfg(num_queries=4)
    model = LUNAEGNeoBERT(cfg)
    with torch.no_grad():
        model.latent_queries.fill_(7.5)
        model.latent_mask_token.fill_(-3.5)
        model.norm.weight.fill_(9.0)
        model.encoder.layers[0].attn_scale.gamma.fill_(4.2)
    ref = make_random_init_reference(model, seed=99)
    assert not torch.allclose(ref.latent_queries, model.latent_queries)
    assert not torch.allclose(ref.latent_mask_token, model.latent_mask_token)
    assert torch.allclose(ref.norm.weight, torch.ones_like(ref.norm.weight))
    assert torch.allclose(
        ref.encoder.layers[0].attn_scale.gamma,
        torch.full_like(ref.encoder.layers[0].attn_scale.gamma, 0.1),
    )
    assert not any(p.requires_grad for p in ref.parameters())
    # Verify deterministic equality for same seed and difference across seeds.
    ref2 = make_random_init_reference(model, seed=99)
    ref3 = make_random_init_reference(model, seed=100)
    assert torch.equal(ref.latent_queries, ref2.latent_queries)
    assert not torch.equal(ref.latent_queries, ref3.latent_queries)


def test_bipolar_midpoint_coords_and_montage_detection():
    ch_sleep = ["EEG Fpz-Cz", "EEG Pz-Oz"]
    assert is_bipolar_montage(ch_sleep) is True
    assert is_bipolar_montage(["Fp1", "Fp2", "Cz"]) is False

    c_bi = coords_from_names(["EEG Fpz-Cz", "T8-P8-0", "C3-A2"])
    c_mono = coords_from_names(["Fpz", "Cz"])
    assert c_bi.shape == (3, 4)
    assert torch.isfinite(c_bi).all()
    # Midpoint sits between Fpz and Cz on the scalp sphere.
    r_mid = float(c_bi[0, :3].norm())
    r_avg = 0.5 * (float(c_mono[0, :3].norm()) + float(c_mono[1, :3].norm()))
    assert abs(r_mid - r_avg) < 1e-5
    with pytest.raises(ValueError, match="unknown"):
        coords_from_names(["FOO-BAR"])


def test_clinical_and_regression_metrics_and_confound_filter():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
    cm = classification_metrics([0, 0, 1, 1], probs)
    assert cm["balanced_accuracy"] == pytest.approx(1.0)
    assert cm["normalized_balanced_accuracy"] == pytest.approx(1.0)
    assert cm["auroc"] == pytest.approx(1.0)
    assert cm["auc_pr"] == pytest.approx(1.0)
    assert cm["weighted_f1"] == pytest.approx(1.0)

    rm = regression_metrics([20.0, 22.0, 40.0, 42.0], [21.0, 21.0, 41.0, 41.0], ["a", "a", "b", "b"])
    assert rm["mae"] == pytest.approx(1.0)
    assert rm["subject_mae"] == pytest.approx(0.0)
    assert rm["pearson_r"] > 0.99

    y_sleep = [0, 0, 1, 2, 3, 4, 2, 0, 0]
    hm = sleep_hypnogram_metrics(y_sleep, y_sleep, epoch_seconds=30.0)
    assert hm["kappa"] == pytest.approx(1.0)
    assert hm["tst_min_abs_err"] == pytest.approx(0.0)
    assert hm["rem_latency_min_abs_err"] == pytest.approx(0.0)
    chm = sleep_cohort_hypnogram_metrics(y_sleep * 2, y_sleep * 2, ["s1"] * 9 + ["s2"] * 9)
    assert chm["n_subjects"] == 2
    assert chm["stage_frac_mae"] == pytest.approx(0.0)

    sz = szcore_event_metrics(
        window_scores=[0.1, 0.9, 0.85, 0.05, 0.05],
        window_starts_sec=[0, 10, 20, 30, 40],
        window_ends_sec=[10, 20, 30, 40, 50],
        events_sec=[(12.0, 25.0)],
        duration_hours=1.0,
        threshold=0.5,
    )
    assert sz["event_sens_at_fa_auc_szcore"] == pytest.approx(1.0)
    assert sz["event_sensitivity"] == pytest.approx(1.0)
    assert sz["fa_per_24h"] == pytest.approx(0.0)

    t = np.arange(1024, dtype=np.float32) / 256.0
    sig = np.stack([np.sin(2 * np.pi * 1.0 * t) + np.sin(2 * np.pi * 10.0 * t)], axis=0)
    filtered = apply_confound_filter(sig, 256.0, mode="bakas2025")
    assert filtered.shape == (1, 1024 - 256)
    assert float(filtered.std()) > 0.3


def test_probe_backward_compat_and_extended_metrics_and_sklearn_linear():
    torch.manual_seed(0)
    x = torch.randn(40, 12)
    y = torch.tensor([0, 1] * 20)
    probe = fit_probe(x, y, epochs=3, batch_size=16, seed=0)
    base_m = evaluate_probe(probe, x, y)
    assert set(base_m.keys()) == {"accuracy", "balanced_accuracy", "kappa", "macro_f1", "n"}
    ext_m = evaluate_probe(probe, x, y, extended_metrics=True)
    assert {"auroc", "auc_pr", "weighted_f1", "normalized_balanced_accuracy"} <= set(ext_m.keys())

    subjs = np.array(["s0"] * 10 + ["s1"] * 10 + ["s2"] * 10 + ["s3"] * 10)
    sk_cls = fit_sklearn_linear_probe(x, y, subjects=subjs, task="classification")
    assert sk_cls["pipeline"].predict_proba(x.numpy()).shape == (40, 2)
    y_reg = x[:, 0] * 2.0 + 1.0
    sk_reg = fit_sklearn_linear_probe(x, y_reg, subjects=subjs, task="regression")
    assert sk_reg["pipeline"].predict(x.numpy()).shape == (40,)

    rp = fit_regression_probe(x, y_reg, epochs=5, batch_size=16, seed=0)
    rm = evaluate_regression_probe(rp, x, y_reg, subject_ids=subjs)
    assert "subject_mae" in rm and "pearson_r" in rm


def test_neuroatlas_adapter_and_overlap_tagger():
    assert len(GEN2499_PRETRAIN_DATASETS) == 116
    assert overlap_status_for_dataset("nmt") == "ID-Pretrain"
    assert overlap_status_for_dataset("lee2019_mi") == "ID-Pretrain"
    assert overlap_status_for_dataset("bnci2014_001") == "Clean-Heldout-Candidate (unresolved_signal_dedup)"
    assert overlap_status_for_dataset("sleep_edf") == "Clean-Heldout-Candidate (unresolved_signal_dedup)"

    trunk = EEGNeoBERT(_tiny_cfg())
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        trunk,
        device="cpu",
        layers=("mid", "last"),
        pooling="valid_mean",
        append_log_rms=True,
        window_mode="chunk_15s",
    )
    rng = np.random.default_rng(0)
    sig = rng.normal(0.0, 20.0, size=(2, 2, 100 * 30)).astype(np.float32)  # 30 s 2ch @100Hz
    batch = {
        "signals": {"eeg": sig},
        "label": np.array([0, 1]),
        "meta": [
            {"ch_names": ["EEG Fpz-Cz", "EEG Pz-Oz"], "sfreq": 100.0},
            {"ch_names": ["EEG Fpz-Cz", "EEG Pz-Oz"], "sfreq": 100.0},
        ],
    }
    emb = adapter.extract_embeddings(batch)
    assert emb.shape == (2, 32 * 2 + 2)
    assert np.isfinite(emb).all()
    toks = adapter.extract_embeddings_perpatch(batch)
    assert toks.shape[0] == 2 and toks.shape[2] == 64
    meta = adapter.metadata()
    assert meta["embedding_dim"] == 66


def test_stats_and_splits_and_baselines():
    sa = {f"s{i}": 0.65 + 0.01 * (i % 3) for i in range(10)}
    sb = {f"s{i}": 0.50 + 0.01 * (i % 3) for i in range(10)}
    res = paired_subject_bootstrap(sa, sb)
    assert res["test"] == "exact_sign_flip"
    assert res["delta"] == pytest.approx(0.15)
    assert res["p_value"] < 0.01
    adj = holm_adjust([0.01, 0.04, 0.2])
    assert adj[0] == pytest.approx(0.03)
    eq = bonferroni_equivalence_ci([0.001, -0.002, 0.000, 0.002, -0.001], k=2, delta=0.01)
    assert eq["decision"] == "equivalent"

    subjs = ["s0"] * 4 + ["s1"] * 4 + ["s2"] * 4 + ["s3"] * 4
    kf = subject_grouped_kfold_splits(subjs, n_folds=2, val_frac=0.33)
    assert len(split_fingerprint(kf)) == 64
    assert len(subject_loso_splits(subjs)) == 4
    off = official_patient_splits(["train"] * 8 + ["eval"] * 8, subjs, val_frac=0.5)
    assert off.val_idx is not None and len(off.test_idx) == 8
    lodo = lodo_dataset_splits(["a", "a", "b", "b"])
    assert len(lodo) == 2
    sess = session_splits(["T", "T", "E", "E"] * 2, train_sessions=("T",), test_sessions=("E",), subject_ids=["s0"] * 4 + ["s1"] * 4)
    assert len(sess) == 2

    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, size=(24, 4, 256)).astype(np.float32)
    y = np.array([0, 1] * 12, dtype=np.int64)
    x[y == 1, 0, :] *= 2.5
    csp = CSPLDABaseline(sfreq=256.0).fit(x[:18], y[:18])
    assert csp.predict_proba(x[18:]).shape == (6, 2)
    en = EEGNetBaseline(sfreq=256.0, num_outputs=2, epochs=2, batch_size=8, device="cpu").fit(x[:18], y[:18])
    assert en.predict_proba(x[18:]).shape == (6, 2)


def test_parsers_and_blocked_adapters(tmp_path: Path):
    # Synthetic BNCI2014_001 .mat fixture
    rng = np.random.default_rng(0)
    run_struct = {
        "X": rng.normal(0, 10, size=(250 * 20, 25)).astype(np.float32),
        "trial": np.array([250, 2000], dtype=np.int64),
        "y": np.array([1, 2], dtype=np.int64),
        "fs": 250,
    }
    mat_file = tmp_path / "A01T.mat"
    savemat(str(mat_file), {"data": np.array([run_struct], dtype=object)})
    sig, y, st, en, fs = parse_bnci2014_001_mat(mat_file, subject=1, session="T", binary_lr=True)
    assert sig.shape == (2, 22, 1000) and y.tolist() == [0, 1] and fs == 250.0

    # CHB-MIT & Siena parsers
    chb = parse_chb_mit_summary(
        "File Name: chb01_03.edf\nSeizure Start Time: 2996 seconds\nSeizure End Time: 3036 seconds\n"
    )
    assert chb["chb01_03.edf"] == [(2996.0, 3036.0)]
    sie = parse_siena_seizure_list(
        "File name: PN00-1.edf\nRegistration start time: 23.59.00\nstart time: 00.01.00\nend time: 00.02.00\n"
        "File name: PN00-2.edf\nRegistration start time: 02.18.17\nSeizure start time: 02.38.37\nSeizure end time: 02.39.31\n"
        "File name: PN00-3.edf\nRegistration start time: 18.15.44\nSeizure start time: 18.28.29\nSeizure end time: 19.29.29\n"
    )
    assert sie["PN00-1.edf"] == [(120.0, 180.0)]
    assert sie["PN00-2.edf"] == [(1220.0, 1274.0)]
    assert sie["PN00-3.edf"] == []  # >600s header typo filtered out

    # All missing-data adapters fail cleanly with BlockedDatasetResult.
    for fn in (load_chb_mit, load_siena, load_tuab, load_tuev, load_isruc_sleep, load_faced, load_seed_v, load_brain_age_csv):
        res = fn(data_dir=tmp_path / "missing")
        assert isinstance(res, BlockedDatasetResult)
        assert res.status == "blocked_missing_local_data"


def test_finetune_llrd_eegpt_adapter_and_lpft():
    trunk = EEGNeoBERT(_tiny_cfg())
    set_drop_path_rate(trunk, 0.2)
    assert trunk.encoder.layers[0].drop_path.drop_prob == pytest.approx(0.0)
    assert trunk.encoder.layers[1].drop_path.drop_prob == pytest.approx(0.2)
    set_drop_path_rate(trunk, 0.0)

    groups = build_llrd_param_groups(trunk, base_lr=1e-3, weight_decay=0.05, llrd=0.5)
    lrs = sorted({round(g["lr"], 6) for g in groups})
    assert len(lrs) >= 3  # stem < layer0 < layer1 < norm
    assert any(g["weight_decay"] == 0.0 for g in groups)

    torch.manual_seed(0)
    p = torch.randn(12, 2, 4, 32)
    c = torch.randn(12, 2, 4, 4)
    v = torch.ones(12, 2, 4, dtype=torch.bool)
    y = torch.tensor([0, 1] * 6)

    ad = fit_eegpt_adapter(
        trunk, p[:8], c[:8], v[:8], y[:8],
        patches_val=p[8:], coords_val=c[8:], valid_val=v[8:], y_val=y[8:],
        num_outputs=2, epochs=2, batch_size=4, device="cpu",
    )
    assert not any(par.requires_grad for par in ad.trunk.parameters())
    assert ad.adapter.chan_conv.weight.norm(dim=1).max() <= 1.0 + 1e-5

    ft_t, ft_h = fit_lpft(
        trunk, p[:8], c[:8], v[:8], y[:8],
        patches_val=p[8:], coords_val=c[8:], valid_val=v[8:], y_val=y[8:],
        num_outputs=2, lp_epochs=2, ft_epochs=2, batch_size=4, grad_accum_steps=1, device="cpu",
    )
    assert ft_t is not None and ft_h is not None

    ll_t, ll_h = fit_finetune_llrd(
        trunk, p[:8], c[:8], v[:8], y[:8],
        patches_val=p[8:], coords_val=c[8:], valid_val=v[8:], y_val=y[8:],
        num_outputs=2, epochs=2, batch_size=4, grad_accum_steps=1, device="cpu",
    )
    assert ll_t is not None and ll_h is not None
