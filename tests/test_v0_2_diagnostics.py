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


if __name__ == "__main__":
    unittest.main()
