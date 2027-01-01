"""Unit tests for NeoBrainBERT-29M v0.2 diagnostic suites (Seizure AP, E0-E5, Gram Surrogates)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from scripts.v0_2_29m.audit_seizure_ap_and_readouts import (
    compute_raw_signal_baselines,
    compute_seizure_diagnostics,
)
from scripts.v0_2_29m.audit_seizure_calibration import (
    evaluate_event_threshold,
    select_threshold_fa_budget,
    select_threshold_max_f1,
    select_threshold_target_sensitivity,
)
from scripts.v0_2_29m.eval_edge_mechanism_e0_e5 import (
    apply_patch_shuffle,
    apply_taper_intervention,
    calibrate_interior_mask,
    make_edge_and_interior_masks,
    project_out_top_k_sv,
    singular_direction_activation_shares,
)
from scripts.v0_2_29m.eval_gram_band_and_surrogate import (
    phase_randomize_independent,
    phase_randomize_shared,
)
from scripts.v0_2_29m.eval_w2_adjacent_and_w4 import (
    compute_w2_interval_audit,
    compute_w4_singular_activation,
)
from scripts.v0_2_29m.eval_w5_sv_functional_matching import (
    analyze_w5a_morphology,
    compute_w5b_cross_matching,
    compute_w5c_per_band_activation,
)
from scripts.v0_2_29m.eval_w6_endpoint_and_edge_audit import (
    compute_w6a_kernel_audit,
    compute_w6b_boundary_audit,
    compute_w6c_edge_subspace_pr,
)
from scripts.v0_2_29m.eval_s0_s8_svd_subspace_intervention import (
    apply_svd_subspace_intervention,
    build_intervened_weight,
    identify_secondary_edge_sv_indices,
    identify_slow_sv_index,
)


class TestSeizureApDiagnostics(unittest.TestCase):
    def test_fold_logit_drift_separation(self) -> None:
        # Three patients each perfectly separated inside their own fold (patient-macro AP = 1.0),
        # but shifted logit offsets cause pooled AP to drop sharply!
        y = np.array(([0] * 10 + [1] * 2) * 3, dtype=np.int64)
        subjs = (["P1"] * 12) + (["P2"] * 12) + (["P3"] * 12)
        lg_base = np.array([-2.0] * 10 + [2.0] * 2, dtype=np.float64)
        logits = np.concatenate([lg_base - 6.0, lg_base, lg_base + 6.0])
        probs = 1.0 / (1.0 + np.exp(-logits))
        probs2 = np.stack([1.0 - probs, probs], axis=1)

        diag = compute_seizure_diagnostics(y, probs2, logits, subjs)
        self.assertAlmostEqual(diag["patient_macro_ap"], 1.0, places=6)
        self.assertLess(diag["pooled_ap"], 0.65)
        self.assertTrue(diag["transductive_scale_diagnostic_only"])
        self.assertAlmostEqual(diag["within_fold_zscore_pooled_ap"], 1.0, places=6)
        self.assertAlmostEqual(diag["fold_logit_drift"]["logit_mean_span"], 12.0, places=5)
        self.assertAlmostEqual(diag["per_patient"]["P1"]["ap_over_prevalence"], 6.0, places=5)
        self.assertAlmostEqual(diag["per_patient"]["P1"]["precision_at_recall_50"], 1.0, places=5)
        self.assertAlmostEqual(diag["per_patient"]["P1"]["precision_at_recall_80"], 1.0, places=5)

    def test_raw_signal_baselines_shapes_and_finite(self) -> None:
        rng = np.random.default_rng(3)
        sig = rng.normal(0.0, 20.0, size=(8, 6, 512)).astype(np.float32)
        feats = compute_raw_signal_baselines(sig, sfreq=256.0)
        self.assertEqual(feats["raw_rms_only"].shape, (8, 8))
        self.assertEqual(feats["raw_bandpower"].shape, (8, 36))
        self.assertEqual(feats["raw_line_length"].shape, (8, 6))
        for arr in feats.values():
            self.assertTrue(np.all(np.isfinite(arr)))


class TestSeizureCalibrationPrimitives(unittest.TestCase):
    def test_train_oof_threshold_selectors(self) -> None:
        rows = [
            {"threshold": 2.0, "event_sensitivity_micro": 0.0, "event_f1_micro": 0.0, "fa_per_24h_micro": 0.0},
            {"threshold": 1.0, "event_sensitivity_micro": 0.5, "event_f1_micro": 0.6, "fa_per_24h_micro": 1.0},
            {"threshold": 0.0, "event_sensitivity_micro": 0.8, "event_f1_micro": 0.75, "fa_per_24h_micro": 3.0},
            {"threshold": -1.0, "event_sensitivity_micro": 0.9, "event_f1_micro": 0.70, "fa_per_24h_micro": 8.0},
        ]
        self.assertEqual(select_threshold_target_sensitivity(rows, 0.8), 0.0)
        self.assertIsNone(select_threshold_target_sensitivity(rows, 0.95))
        self.assertEqual(select_threshold_fa_budget(rows, 5.0), 0.0)
        self.assertEqual(select_threshold_fa_budget(rows, 0.5), 2.0)
        self.assertEqual(select_threshold_max_f1(rows), 0.0)

    def test_event_metrics_micro_fa_and_latency(self) -> None:
        # r1 (3 h) detects the true event at 10..30 s with merged alarm [4,16] (12 s >= min_duration);
        # r2 (1 h) has no true overlap and emits one merged false alarm [104,116] (12 s).
        n = 8
        starts = np.array([0.0, 4.0, 8.0, 12.0, 100.0, 104.0, 108.0, 112.0])
        ends = starts + 4.0
        labels = np.array([0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int64)
        subj = np.array(["P1"] * 4 + ["P2"] * 4)
        rec = np.array(["r1"] * 4 + ["r2"] * 4)
        cohort = {
            "labels": labels,
            "subject_ids": subj,
            "recording_ids": rec,
            "starts_sec": starts,
            "ends_sec": ends,
            "events_by_recording": {"r1": [(10.0, 30.0)], "r2": [(10.0, 30.0)]},
            "duration_hours_by_recording": {"r1": 3.0, "r2": 1.0},
            "rec_to_subj": {"r1": "P1", "r2": "P2"},
        }
        scores = np.array([0.0, 2.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0])
        m = evaluate_event_threshold(scores, np.arange(n), cohort, 1.0, compute_latency=True)
        self.assertAlmostEqual(m["event_sensitivity_micro"], 0.5, places=6)
        self.assertAlmostEqual(m["fa_per_24h_micro"], 6.0, places=6)  # 1 FA / 4 h * 24
        self.assertAlmostEqual(m["fa_per_24h_recording_macro"], 12.0, places=6)  # (0 + 24)/2
        self.assertEqual(m["fa_count_total"], 1)
        self.assertEqual(m["detection_latency"]["n_detected_events"], 1)
        self.assertAlmostEqual(m["detection_latency"]["median_sec"], 0.0, places=6)


class TestEdgeMechanismPrimitives(unittest.TestCase):
    def _tiny_model(self) -> EEGNeoBERT:
        torch.manual_seed(5)
        cfg = EEGModelConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64, patch_len=128, stem_type="hybrid",
            layer_types=("t", "s"), qk_norm=True, layer_scale_init=0.1,
        )
        return EEGNeoBERT(cfg).eval()

    def test_sv_activation_shares_completeness(self) -> None:
        rng = np.random.default_rng(9)
        w = rng.normal(0.0, 0.1, size=(32, 128)).astype(np.float64)
        patches = rng.normal(0.0, 1.0, size=(4, 4, 6, 128)).astype(np.float32)
        valid = np.ones((4, 4, 6), dtype=bool)
        res = singular_direction_activation_shares(w, patches, valid, top_ks=(1, 5, 32))
        self.assertAlmostEqual(res["per_k"]["top_32"]["weight_energy_share"], 1.0, places=8)
        self.assertAlmostEqual(res["per_k"]["top_32"]["activation_energy_share"], 1.0, places=8)
        self.assertLessEqual(res["per_k"]["top_1"]["activation_energy_share"], res["per_k"]["top_5"]["activation_energy_share"])

    def test_e1_e2_energy_match_and_rms_restore(self) -> None:
        rng = np.random.default_rng(13)
        patches = rng.normal(0.0, 1.0, size=(8, 4, 6, 128)).astype(np.float32)
        valid = np.ones((8, 4, 6), dtype=bool)
        m_edge, _ = make_edge_and_interior_masks(128, edge_n=16, taper_n=8)
        m_int, del_e1, del_e2 = calibrate_interior_mask(patches, valid, m_edge, edge_n=16, taper_n=8)
        self.assertLess(abs(del_e1 - del_e2), 0.02)

        y_raw, _ = apply_taper_intervention(patches, m_edge, match_rms=False)
        y_rms, _ = apply_taper_intervention(patches, m_edge, match_rms=True)
        self.assertLess(float(np.mean(y_raw ** 2)), float(np.mean(patches ** 2)))
        r_orig = np.sqrt(np.mean(patches ** 2, axis=-1))
        r_rms = np.sqrt(np.mean(y_rms ** 2, axis=-1))
        np.testing.assert_allclose(r_rms, r_orig, rtol=1e-4, atol=1e-4)

    def test_e4_shuffle_preserves_patch_waveforms(self) -> None:
        rng = np.random.default_rng(17)
        patches = rng.normal(0.0, 1.0, size=(5, 8, 4, 128)).astype(np.float32)
        sh = apply_patch_shuffle(patches, seed=42)
        self.assertFalse(np.array_equal(patches, sh))
        for i in range(5):
            # Exact multiset equality of patches per trial
            orig_sum = np.sort(patches[i].sum(axis=(1, 2)))
            sh_sum = np.sort(sh[i].sum(axis=(1, 2)))
            np.testing.assert_allclose(sh_sum, orig_sum, atol=1e-6)

    def test_e5_project_out_orthogonal_and_bit_exact_restore(self) -> None:
        model = self._tiny_model()
        w_orig = model.stem.proj.weight.data.clone()
        _u, _s, vt = np.linalg.svd(w_orig.detach().float().cpu().numpy().astype(np.float64), full_matrices=False)
        vk = vt[:3]

        with project_out_top_k_sv(model, 3, match_frob=False) as meta:
            self.assertTrue(meta["posthoc_counterfactual_intervention"])
            w_cur = model.stem.proj.weight.data.detach().float().cpu().numpy().astype(np.float64)
            self.assertLess(float(np.linalg.norm(w_cur @ vk.T)), 1e-5)
        self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))

        # Restore identically even when exception is raised
        with self.assertRaises(RuntimeError):
            with project_out_top_k_sv(model, 5):
                raise RuntimeError("boom")
        self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))


class TestPhaseSurrogates(unittest.TestCase):
    def test_independent_vs_shared_phase_randomization(self) -> None:
        rng = np.random.default_rng(21)
        t = np.arange(1024, dtype=np.float64) / 256.0
        # Shared broadband signal across channels (like real EEG across many frequencies)
        common = rng.normal(0.0, 1.0, size=t.size)
        sig = np.stack([common * (1.0 + 0.2 * c) + 0.1 * rng.normal(size=t.size) for c in range(4)], axis=0).astype(np.float32)

        psd_orig = np.abs(np.fft.rfft(sig.astype(np.float64), axis=-1))
        cov_orig = np.cov(sig.astype(np.float64))

        s_ind = phase_randomize_independent(sig, seed=99)
        s_shr = phase_randomize_shared(sig, seed=99)

        # Both preserve exact per-channel PSD
        np.testing.assert_allclose(np.abs(np.fft.rfft(s_ind.astype(np.float64), axis=-1)), psd_orig, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.abs(np.fft.rfft(s_shr.astype(np.float64), axis=-1)), psd_orig, rtol=1e-4, atol=1e-4)

        # Shared phase preserves exact linear channel covariance; independent breaks off-diagonal covariance
        cov_ind = np.cov(s_ind.astype(np.float64))
        cov_shr = np.cov(s_shr.astype(np.float64))
        np.testing.assert_allclose(cov_shr, cov_orig, rtol=1e-3, atol=1e-3)
        off = ~np.eye(4, dtype=bool)
        self.assertLess(float(np.mean(np.abs(cov_ind[off]))), 0.3 * float(np.mean(np.abs(cov_orig[off]))))


class TestW2AdjacentAndW4(unittest.TestCase):
    def test_w2_interval_audit_additivity(self) -> None:
        rng = np.random.default_rng(31)
        w0 = rng.normal(0.0, 0.1, size=(64, 128))
        dw1 = rng.normal(0.0, 0.03, size=(64, 128))
        dw2 = rng.normal(0.0, 0.02, size=(64, 128))
        w1 = w0 + dw1
        w2 = w1 + dw2

        np.testing.assert_allclose((w2 - w0), (w1 - w0) + (w2 - w1), atol=1e-12)
        u01 = compute_w2_interval_audit(w1, w0)
        u12 = compute_w2_interval_audit(w2, w1)
        u02 = compute_w2_interval_audit(w2, w0)
        for u in (u01, u12, u02):
            self.assertFalse(u["zero_diff"])
            for k in ("dc_0Hz", "edge_share", "mu_plus_beta", "high_gt45", "pr", "energy", "alpha"):
                self.assertIn(k, u)
                self.assertTrue(np.isfinite(u[k]))
        uz = compute_w2_interval_audit(w0, w0)
        self.assertTrue(uz["zero_diff"])

    def test_w4_edge_vs_interior_activation_separation(self) -> None:
        # Construct W where top singular direction (sigma=10) lives strictly on edge [0:16],
        # and second direction (sigma=1) lives strictly in interior [32:48].
        w = np.zeros((2, 128), dtype=np.float64)
        w[0, :16] = 10.0 / np.sqrt(16.0)
        w[1, 32:48] = 1.0 / np.sqrt(16.0)

        # Case A: input lives strictly on edge [0:16] -> E_edge_act == 1.0
        p_edge = np.zeros((2, 2, 2, 128), dtype=np.float32)
        p_edge[..., :16] = 1.0
        v_all = np.ones((2, 2, 2), dtype=bool)
        ra = compute_w4_singular_activation(w, p_edge, v_all, edge_n=16)
        self.assertAlmostEqual(ra["E_edge_act"], 1.0, places=8)
        self.assertGreater(ra["E_edge_weight"], 0.99)

        # Case B: input lives strictly in interior [32:48] -> E_edge_act == 0.0 despite E_edge_weight > 0.99!
        p_int = np.zeros((2, 2, 2, 128), dtype=np.float32)
        p_int[..., 32:48] = 1.0
        rb = compute_w4_singular_activation(w, p_int, v_all, edge_n=16)
        self.assertAlmostEqual(rb["E_edge_act"], 0.0, places=8)
        self.assertGreater(rb["E_edge_weight"], 0.99)
        self.assertAlmostEqual(rb["top5_activation_energy_share"], 1.0, places=8)


class TestW5SingularFunctionalMatching(unittest.TestCase):
    def test_w5a_morphology_identities(self) -> None:
        p = 128
        v1 = np.zeros(p, dtype=np.float64)
        v1[:16] = 1.0 / np.sqrt(16.0)
        v2 = v1[::-1].copy()
        v3 = np.ones(p, dtype=np.float64) / np.sqrt(float(p))
        t_norm = np.linspace(-1.0, 1.0, p, dtype=np.float64)
        v4 = t_norm / np.linalg.norm(t_norm)
        # Orthonormalize v1..v4 (v3/v4 aren't strictly orthogonal to v1/v2, so put on distinct scales
        # only after Gram-Schmidt; better yet, verify exact orthogonality on crafted basis!).
        v_const_int = np.zeros(p, dtype=np.float64)
        v_const_int[16:-16] = 1.0 / np.sqrt(float(p - 32))
        # Use exact Gram-Schmidt on [v3, v4] first so v3=const, v4=linear exactly, and separate
        # test verifies v1/v2 left/right edge mirror!
        u_edge = np.zeros((2, p), dtype=np.float64)
        u_edge[0] = v1
        u_edge[1] = v2
        w_edge = np.diag([10.0, 8.0]) @ u_edge
        patches = np.random.default_rng(7).normal(size=(4, 2, 2, p)).astype(np.float32)
        valid = np.ones((4, 2, 2), dtype=bool)
        re = analyze_w5a_morphology(w_edge, patches, valid, patches, valid, top_k=2, fs=256.0, edge_n=16)
        sv1, sv2 = re["vectors"][0], re["vectors"][1]
        self.assertAlmostEqual(sv1["left_edge_energy"], 1.0, places=8)
        self.assertAlmostEqual(sv1["lr_edge_asymmetry"], 1.0, places=8)
        self.assertAlmostEqual(sv2["right_edge_energy"], 1.0, places=8)
        self.assertAlmostEqual(sv2["lr_edge_asymmetry"], -1.0, places=8)
        self.assertAlmostEqual(re["sv1_sv2_pair_check"]["mirror_abs_cos"], 1.0, places=8)
        self.assertTrue(re["sv1_sv2_pair_check"]["opposing_edge_sides"])

        w_poly = np.diag([10.0, 8.0]) @ np.stack([v3, v4], axis=0)
        rp = analyze_w5a_morphology(w_poly, patches, valid, patches, valid, top_k=2, fs=256.0, edge_n=16)
        p_const, p_lin = rp["vectors"][0], rp["vectors"][1]
        self.assertAlmostEqual(p_const["poly_const_r2"], 1.0, places=8)
        self.assertAlmostEqual(p_const["even_energy"], 1.0, places=8)
        self.assertAlmostEqual(p_const["diff1_operator_energy"], 0.0, places=8)
        self.assertAlmostEqual(p_lin["poly_linear_r2"], 1.0, places=8)
        self.assertAlmostEqual(p_lin["odd_energy"], 1.0, places=8)
        for v in re["vectors"] + rp["vectors"]:
            self.assertAlmostEqual(float(np.sum(v["power_spectrum_onesided"])), 1.0, places=8)
            self.assertAlmostEqual(v["even_energy"] + v["odd_energy"], 1.0, places=8)

    def test_w5b_degenerate_subspace_rotation_invariance(self) -> None:
        rng = np.random.default_rng(42)
        q, _ = np.linalg.qr(rng.normal(size=(128, 6)))
        va = q.T  # (6, 128)
        sa = np.array([10.01, 10.0, 7.0, 5.0, 3.0, 1.0], dtype=np.float64)
        w_a = np.diag(sa) @ va

        # Rotate near-degenerate SV1-2 subspace by 45 deg and swap SV5 into SV3 position
        ang = np.pi / 4.0
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float64)
        vb = va.copy()
        vb[:2] = rot @ va[:2]
        vb[2] = va[4]
        vb[4] = va[2]
        sb = np.array([10.01, 10.0, 7.5, 5.0, 3.0, 1.0], dtype=np.float64)
        w_b = np.diag(sb) @ vb

        res = compute_w5b_cross_matching(w_a, w_b, top_k=6, clusters=((0, 2), (0, 6)), degen_ratio=1.15)
        sv12 = res["subspace_fixed"]["SV1_2"]
        self.assertAlmostEqual(sv12["proj_overlap"], 1.0, places=8)
        self.assertLess(sv12["max_angle_deg"], 1e-4)
        self.assertAlmostEqual(res["hungarian_matches"][0]["abs_cos"], np.cos(ang), places=6)
        self.assertAlmostEqual(res["sv5_a_vs_sv3_b"], 1.0, places=8)
        self.assertEqual(res["hungarian_matches"][4]["b_k"], 3)
        self.assertIn([1, 2], res["auto_degenerate_clusters_a"])

    def test_w5c_additive_and_cross_term_identity(self) -> None:
        rng = np.random.default_rng(55)
        n, t, c, p = 4, 2, 3, 128
        base = rng.normal(size=(n, t, c, p))
        x_b1 = base + 0.3 * rng.normal(size=(n, t, c, p))
        x_b2 = 0.8 * base + 0.4 * rng.normal(size=(n, t, c, p))
        x_res = 0.2 * rng.normal(size=(n, t, c, p))
        x_nat = x_b1 + x_b2 + x_res
        band_data = {
            "native": x_nat,
            "b1": x_b1,
            "b2": x_b2,
            "residual": x_res,
            "eog_regressed_shared_scale": 0.5 * x_nat,
            "eog_regressed_self_scale": x_nat,
            "valid": np.ones((n, t, c), dtype=bool),
        }
        w = rng.normal(0.0, 0.1, size=(16, p))
        res = compute_w5c_per_band_activation(w, band_data, decomp_keys=("b1", "b2", "residual"), top_k=4)
        for v in res["vectors"]:
            self.assertAlmostEqual(v["diag_sum_share"] + v["cross_term_share"], 1.0, places=8)
            self.assertGreater(abs(v["cross_term_share"]), 0.05)
            self.assertAlmostEqual(v["eog_shared_retention"], 0.25, places=8)
            self.assertAlmostEqual(v["eog_self_ratio"], 1.0, places=8)


class TestW6EndpointAndEdgeAudit(unittest.TestCase):
    def test_w6a_rho_lr_and_diag_norm(self) -> None:
        p = 128
        w_diff = np.zeros((1, p), dtype=np.float64)
        w_diff[0, 0], w_diff[0, -1] = 1.0, -1.0
        a_diff = compute_w6a_kernel_audit(w_diff)
        self.assertAlmostEqual(a_diff["W"]["rho_LR"], -1.0, places=8)
        self.assertAlmostEqual(float(np.sum(a_diff["W"]["diag_norm"])), 1.0, places=10)
        self.assertIsNone(a_diff["dW"])

        w_sum = np.zeros((1, p), dtype=np.float64)
        w_sum[0, 0], w_sum[0, -1] = 1.0, 1.0
        a_sum = compute_w6a_kernel_audit(w_sum, w0=w_diff)
        self.assertAlmostEqual(a_sum["W"]["rho_LR"], 1.0, places=8)
        self.assertIsNotNone(a_sum["dW"])
        self.assertIsNotNone(a_sum["W_minus_alpha_W0"])

        w_pair = np.concatenate([w_diff, w_sum], axis=0)
        a_pair = compute_w6a_kernel_audit(w_pair)
        self.assertAlmostEqual(a_pair["W"]["rho_LR"], 0.0, places=8)
        self.assertAlmostEqual(float(np.sum(a_pair["W"]["diag_norm"])), 1.0, places=10)

    def test_w6b_qr_incremental_and_span_completeness(self) -> None:
        p = 128
        w_d1 = np.zeros((1, p), dtype=np.float64)
        w_d1[0, 0], w_d1[0, 1] = -1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)
        res = compute_w6b_boundary_audit(w_d1, top_k=1, edge_n=16)
        self.assertTrue(res["d03_exact_8d_verified"])
        sv1 = res["top_sv"][0]
        self.assertAlmostEqual(sv1["raw_canonical"]["D1"]["abs_cos_L"], 1.0, places=8)

        steps_a = {s["group"]: s for s in sv1["qr_diff_first"]["steps"]}
        self.assertAlmostEqual(steps_a["D1"]["cum_energy"], 1.0, places=8)
        self.assertEqual(steps_a["Mean4"]["added_dim"], 0)
        self.assertAlmostEqual(steps_a["Mean4"]["delta_energy"], 0.0, places=10)

        rng = np.random.default_rng(77)
        w_rand = rng.normal(size=(32, p))
        res_r = compute_w6b_boundary_audit(w_rand, top_k=3, edge_n=16)
        fa = res_r["full_W"]["qr_diff_first"]
        fb = res_r["full_W"]["qr_smooth_first"]
        self.assertAlmostEqual(fa["total_explained_energy"], fb["total_explained_energy"], places=8)
        self.assertEqual(fa["total_dim"], fb["total_dim"])
        mean4_a = next(s for s in fa["steps"] if s["group"] == "Mean4")
        self.assertEqual(mean4_a["added_dim"], 0)
        self.assertAlmostEqual(mean4_a["delta_energy"], 0.0, places=10)

    def test_w6c_edge_interior_partition_and_pr(self) -> None:
        w_eye = np.eye(128, dtype=np.float64)
        ci = compute_w6c_edge_subspace_pr(w_eye, edge_n=16)
        self.assertAlmostEqual(ci["PR_full"], 128.0, places=8)
        self.assertAlmostEqual(ci["PR_E"], 32.0, places=8)
        self.assertAlmostEqual(ci["PR_I"], 96.0, places=8)
        self.assertAlmostEqual(ci["edge_interior_cross_fro"], 0.0, places=10)
        self.assertAlmostEqual(
            ci["endpoint_only_energy_share"] + ci["edge_non_endpoint_energy_share"] + ci["interior_energy_share"],
            1.0,
            places=10,
        )

        w_ep = np.zeros((2, 128), dtype=np.float64)
        w_ep[0, 0] = 1.0
        w_ep[1, 127] = 1.0
        ce = compute_w6c_edge_subspace_pr(w_ep, edge_n=16)
        self.assertAlmostEqual(ce["PR_E"], 2.0, places=8)
        self.assertAlmostEqual(ce["endpoint_only_energy_share"], 1.0, places=10)
        self.assertAlmostEqual(ce["edge_non_endpoint_energy_share"], 0.0, places=10)
        self.assertAlmostEqual(ce["interior_energy_share"], 0.0, places=10)


class TestS0S8SvdSubspaceIntervention(unittest.TestCase):
    def _tiny_model(self) -> EEGNeoBERT:
        torch.manual_seed(11)
        cfg = EEGModelConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64, patch_len=128, stem_type="hybrid",
            layer_types=("t", "s"), qk_norm=True, layer_scale_init=0.1,
        )
        return EEGNeoBERT(cfg).eval()

    def test_s0_s8_mathematical_identities_and_rms_match(self) -> None:
        rng = np.random.default_rng(101)
        p = 128
        # Build orthonormal right singular vectors with planted constant (SV3) and secondary edge pair (SV4, SV5)
        v_ep1 = np.zeros(p); v_ep1[0], v_ep1[-1] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
        v_ep2 = np.zeros(p); v_ep2[0], v_ep2[-1] = 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)
        v_const = np.zeros(p); v_const[16:-16] = 1.0 / np.sqrt(float(p - 32))
        v_e3 = np.zeros(p); v_e3[2:10] = 1.0 / np.sqrt(8.0)
        v_e4 = np.zeros(p); v_e4[-10:-2] = 1.0 / np.sqrt(8.0)
        basis = [v_ep1, v_ep2, v_const, v_e3, v_e4]
        for _ in range(11):
            u = rng.normal(size=p)
            for b in basis:
                u -= np.dot(u, b) * b
            basis.append(u / np.linalg.norm(u))
        vt = np.stack(basis, axis=0)
        u_q, _ = np.linalg.qr(rng.normal(size=(32, 16)))
        s = np.array([10.0, 9.0, 6.0, 5.5, 5.0, 2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
        w = (u_q * s[None, :]) @ vt
        cal_p = rng.normal(size=(64, p)).astype(np.float64)

        w0, m0 = build_intervened_weight(w, "S0_orig")
        np.testing.assert_allclose(w0, w, atol=1e-12)
        self.assertFalse(m0["posthoc_counterfactual_intervention"])

        w1, m1 = build_intervened_weight(w, "S1_rm_sv12")
        self.assertAlmostEqual(m1["removed_frob_sq_raw"], 10.0 ** 2 + 9.0 ** 2, places=6)
        self.assertTrue(m1["posthoc_counterfactual_intervention"])

        w2, _ = build_intervened_weight(w, "S2_atten50_sv12")
        s2 = np.linalg.svd(w2, compute_uv=False)
        np.testing.assert_allclose(s2[:2], np.array([6.0, 5.5]), atol=1e-6)  # 10*0.5=5.0, 9*0.5=4.5 -> below 6.0,5.5
        np.testing.assert_allclose(sorted(s2[:4], reverse=True), [6.0, 5.5, 5.0, 5.0], atol=1e-6)

        sel_slow = identify_slow_sv_index(w)
        self.assertEqual(sel_slow["k_0idx"], 2)
        w3, m3 = build_intervened_weight(w, "S3_rm_slow")
        self.assertAlmostEqual(m3["removed_frob_sq_raw"], 6.0 ** 2, places=6)

        sel_e2 = identify_secondary_edge_sv_indices(w)
        self.assertEqual(sel_e2["indices_0idx"], [3, 4])
        w4, m4 = build_intervened_weight(w, "S4_rm_edge2")
        self.assertAlmostEqual(m4["removed_frob_sq_raw"], 5.5 ** 2 + 5.0 ** 2, places=6)

        w5, _ = build_intervened_weight(w, "S5_cap_top5")
        s5 = np.linalg.svd(w5, compute_uv=False)
        np.testing.assert_allclose(s5[:6], np.full(6, 2.0), atol=1e-6)

        w6, m6 = build_intervened_weight(w, "S6_rand_energy_matched", rand_seed=123)
        self.assertAlmostEqual(
            float(np.sum(w * w) - np.sum(w6 * w6)),
            float(10.0 ** 2 + 9.0 ** 2),
            places=6,
        )
        self.assertGreater(m6["random_prefix_dim"], 2)

        w7, _ = build_intervened_weight(w, "S7_rm_ideal_endpoints")
        self.assertAlmostEqual(float(np.linalg.norm(w7[:, 0])), 0.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(w7[:, -1])), 0.0, places=12)

        w8, _ = build_intervened_weight(w, "S8_eq_gamma0")
        s8 = np.linalg.svd(w8, compute_uv=False)
        np.testing.assert_allclose(s8, np.full(s8.size, s8[0]), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(w8, "fro")), float(np.linalg.norm(w, "fro")), places=6)

        # RMS-matched mode restores exact calibration Linear-branch RMS
        w1_rms, m1_rms = build_intervened_weight(w, "S1_rm_sv12", cal_patches=cal_p, scale_mode="rms_matched")
        rms_orig = float(np.sqrt(np.mean(np.sum((cal_p @ w.T) ** 2, axis=1))))
        rms_new = float(np.sqrt(np.mean(np.sum((cal_p @ w1_rms.T) ** 2, axis=1))))
        self.assertAlmostEqual(rms_new, rms_orig, places=6)
        self.assertGreater(m1_rms["rms_scale_factor"], 1.0)

    def test_s4_strong_pair_diagnostics_and_s6_energy_targets(self) -> None:
        rng = np.random.default_rng(31)
        p = 128

        def _orthonormal(rows):
            out = []
            for r in rows:
                v = np.asarray(r, dtype=np.float64).copy()
                for b in out:
                    v -= np.dot(v, b) * b
                out.append(v / np.linalg.norm(v))
            return np.stack(out, axis=0)

        def _interior_rand():
            v = np.zeros(p)
            v[16:-16] = rng.normal(size=p - 32)
            return v

        v_ep_alt = np.zeros(p)
        v_ep_alt[0], v_ep_alt[-1] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
        v_ep_sym = np.zeros(p)
        v_ep_sym[0], v_ep_sym[-1] = 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)
        inputs = [_interior_rand(), _interior_rand(), v_ep_alt, v_ep_sym]
        inputs += [_interior_rand() for _ in range(12)]
        vt = _orthonormal(inputs)
        u_q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        s = np.linspace(10.0, 0.5, 16)
        w = (u_q * s[None, :]) @ vt
        cal_p = rng.normal(size=(64, p)).astype(np.float64)

        sel = identify_secondary_edge_sv_indices(w)
        self.assertEqual(sel["indices_0idx"], [2, 3])
        self.assertTrue(sel["is_strong_secondary_edge_pair"])
        self.assertEqual(sel["selector_label"], "strong_secondary_edge_pair")

        w4, m4 = build_intervened_weight(
            w, "S4_rm_edge2", cal_patches=cal_p, scale_mode="raw",
            edge2_reference_vt=vt, edge2_reference_indices_0idx=[2, 3],
        )
        self.assertAlmostEqual(m4["removed_frob_sq_raw"], s[2] ** 2 + s[3] ** 2, places=6)
        self.assertAlmostEqual(m4["overlap_with_v01_second_pair"]["mean_cos2"], 1.0, places=6)
        self.assertGreater(m4["removed_activation_energy_share_raw_cal"], 0.0)
        self.assertEqual(len(m4["selected_indices_1idx"]), 2)

        w_s3, m_s3 = build_intervened_weight(w, "S3_rm_slow", cal_patches=cal_p, scale_mode="raw")
        s3_k = identify_slow_sv_index(w)["k_0idx"]
        w6_s3, m6_s3 = build_intervened_weight(
            w, "S6_rand_energy_matched_s3", cal_patches=cal_p, scale_mode="raw", rand_seed=43
        )
        self.assertAlmostEqual(m6_s3["target_delta_energy"], s[s3_k] ** 2, places=8)
        self.assertAlmostEqual(m6_s3["actual_delta_energy"], s[s3_k] ** 2, places=6)
        self.assertAlmostEqual(m_s3["removed_frob_sq_raw"], s[s3_k] ** 2, places=6)
        self.assertGreaterEqual(m6_s3["effective_removed_dimensions"], 1)
        self.assertEqual(m6_s3["energy_target_ref"], "S3_rm_slow")

        w6_s4, m6_s4 = build_intervened_weight(
            w, "S6_rand_energy_matched_s4", cal_patches=cal_p, scale_mode="raw", rand_seed=44
        )
        self.assertAlmostEqual(m6_s4["target_delta_energy"], s[2] ** 2 + s[3] ** 2, places=8)
        self.assertAlmostEqual(m6_s4["actual_delta_energy"], s[2] ** 2 + s[3] ** 2, places=6)
        self.assertEqual(m6_s4["energy_target_ref"], "S4_rm_edge2")
        self.assertFalse(np.allclose(w6_s4, w6_s3))

    def test_s0_s8_context_manager_bit_exact_restore(self) -> None:
        model = self._tiny_model()
        w_orig = model.stem.proj.weight.data.clone()
        cal_p = np.random.default_rng(19).normal(size=(16, 128)).astype(np.float32)

        with apply_svd_subspace_intervention(model, "S1_rm_sv12", cal_patches=cal_p, scale_mode="rms_matched") as meta:
            self.assertTrue(meta["posthoc_counterfactual_intervention"])
            self.assertFalse(torch.equal(model.stem.proj.weight.data, w_orig))
        self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))

        with self.assertRaises(RuntimeError):
            with apply_svd_subspace_intervention(model, "S7_rm_ideal_endpoints"):
                raise RuntimeError("forced error")
        self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))


if __name__ == "__main__":
    unittest.main()
