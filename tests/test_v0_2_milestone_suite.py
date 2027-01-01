"""Unit tests for NeoBrainBERT-29M v0.2 Track 1 offline milestone suite.

Runnable via both:
  - evaluation/protocol_v1/.venv/bin/python -m unittest -v tests/test_v0_2_milestone_suite.py
  - pytest -q tests/test_v0_2_milestone_suite.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.eval_suite.schema import EvalEpochDataset, subject_grouped_kfold_splits
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from scripts.ablation_5m.eval_covariance_depth_decomp import _extract_d0b_raw_patch_grams
from scripts.run_alignment_v2_29m import _probe_linear_oof
from scripts.v0_2_29m.compare_v0_2_arms import build_comparison, render_markdown
from scripts.v0_2_29m.eval_v0_2_milestone_suite import (
    BENCHMARK_ROLES,
    BNCI_TRACK_MAP,
    EEGMMIDB_TRACK_MAP,
    _load_step0_proj_weight,
    _merge_track_module_result,
    _missing_tracks_for_module,
    _probe_linear_oof_ncg,
    apply_spectral_gamma,
    compute_w123_module,
    extract_gram_depth_profile,
)
from scripts.v0_2_29m.pull_v0_2_milestones import resolve_milestone_names


class TestPullMilestoneResolution(unittest.TestCase):
    def test_shorthand_and_final_resolution(self) -> None:
        avail = ["T29V2_000000M", "T29V2_000500M", "T29V2_001000M", "T29V2_002184M_FINAL"]
        got = resolve_milestone_names(["0M", "500M", "1000M", "FINAL", "T29V2_000500M"], avail)
        self.assertEqual(got, ["T29V2_000000M", "T29V2_000500M", "T29V2_001000M", "T29V2_002184M_FINAL"])

    def test_missing_or_ambiguous_final_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_milestone_names(["FINAL"], ["T29V2_000000M"])
        with self.assertRaises(ValueError):
            resolve_milestone_names(["FINAL"], ["T29V2_002000M_FINAL", "T29V2_002184M_FINAL"])
        with self.assertRaises(FileNotFoundError):
            resolve_milestone_names(["1500M"], ["T29V2_000000M", "T29V2_000500M"])


class TestSpectralAndGramPrimitives(unittest.TestCase):
    def _tiny_model(self) -> EEGNeoBERT:
        torch.manual_seed(123)
        cfg = EEGModelConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            patch_len=128,
            stem_type="hybrid",
            layer_types=("t", "s"),
            qk_norm=True,
            layer_scale_init=0.1,
        )
        return EEGNeoBERT(cfg).eval()

    def test_w123_parseval_and_step0_guard(self) -> None:
        model = self._tiny_model()
        w0 = model.stem.proj.weight.detach().float().cpu().clone()
        res0 = compute_w123_module(
            model, w0_proj=w0, w0_source="step0", w3_band_patches=None,
            w3a_dft_patches=None, w3a_dft_err=None, w3_max_id_err=None, dev=torch.device("cpu"),
        )
        self.assertTrue(res0["w1"]["parseval_one_sided"])
        self.assertTrue(res0["w2_dw"]["zero_diff"])
        self.assertAlmostEqual(sum(res0["w1"]["freq_band_shares"].values()), 1.0, places=8)

        # Perturbed weights -> non-zero paired dW and W - alpha*W0
        w_pert = w0 * 1.1 + 0.01 * torch.randn_like(w0)
        with torch.no_grad():
            model.stem.proj.weight.copy_(w_pert)
        res1 = compute_w123_module(
            model, w0_proj=w0, w0_source="step0", w3_band_patches=None,
            w3a_dft_patches=None, w3a_dft_err=None, w3_max_id_err=None, dev=torch.device("cpu"),
        )
        self.assertFalse(res1["w2_dw"].get("zero_diff", False))
        self.assertGreater(res1["w2_dw"]["energy"], 0.0)
        self.assertGreater(res1["w2_w_minus_alpha_w0"]["energy"], 0.0)

        # Missing step0_bundle for step > 0 raises ValueError
        with self.assertRaises(ValueError):
            _load_step0_proj_weight(
                step0_bundle=None, current_bundle=Path("/tmp/nonexistent"),
                current_step=500, component="student",
            )

        # Non-zero step in step0_bundle raises ValueError
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_s0"
            bad.mkdir()
            (bad / "metrics.json").write_text(json.dumps({
                "step": 100, "valid_tokens": 1000, "fresh_valid_tokens": 1000, "last_diagnostics": {}
            }), encoding="utf-8")
            (bad / "SHA256SUMS").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_step0_proj_weight(
                    step0_bundle=bad, current_bundle=Path("/tmp/cur"),
                    current_step=500, component="student",
                )

    def test_apply_spectral_gamma_restores_bit_exact(self) -> None:
        model = self._tiny_model()
        w_orig = model.stem.proj.weight.data.clone()
        frob_orig = float(torch.linalg.norm(w_orig.float(), ord="fro").item())

        with apply_spectral_gamma(model, 1.0) as meta1:
            self.assertFalse(meta1["posthoc_counterfactual_intervention"])
            self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))

        with apply_spectral_gamma(model, 0.0) as meta0:
            self.assertTrue(meta0["posthoc_counterfactual_intervention"])
            frob_new = float(torch.linalg.norm(model.stem.proj.weight.data.float(), ord="fro").item())
            self.assertAlmostEqual(frob_new, frob_orig, places=4)
            # For (32, 128) matrix, gamma=0 equalizes all 32 singular values -> PR == 32
            self.assertAlmostEqual(meta0["pr"], 32.0, places=4)
            self.assertFalse(torch.equal(model.stem.proj.weight.data, w_orig))

        # Restored identically after exit
        self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))

        # Also restored identically when exception is raised inside context
        with self.assertRaises(RuntimeError):
            with apply_spectral_gamma(model, 0.5):
                raise RuntimeError("boom")
        self.assertTrue(torch.equal(model.stem.proj.weight.data, w_orig))

    def test_gram_invalid_channel_isolation(self) -> None:
        model = self._tiny_model()
        rng = np.random.default_rng(11)
        p1 = rng.standard_normal((2, 4, 6, 128)).astype(np.float32)
        c1 = rng.standard_normal((2, 4, 6, 4)).astype(np.float32)
        v1 = np.ones((2, 4, 6), dtype=bool)
        v1[:, :, 4] = False
        p2 = p1.copy()
        p2[:, :, 4, :] = 1e6

        _, d0b_tc = _extract_d0b_raw_patch_grams(p1, v1)
        g1 = extract_gram_depth_profile(model, p1, c1, v1, d0b_tc, torch.device("cpu"))
        g2 = extract_gram_depth_profile(model, p2, c1, v1, d0b_tc, torch.device("cpu"))

        for lname in g1["layers"]:
            self.assertEqual(g1["layers"][lname]["frob_cos"]["mean"], g2["layers"][lname]["frob_cos"]["mean"])
            self.assertEqual(g1["layers"][lname]["offdiag_cos"]["mean"], g2["layers"][lname]["offdiag_cos"]["mean"])
        for bkey in g1["branch_energy"]:
            self.assertAlmostEqual(g1["branch_energy"][bkey], g2["branch_energy"][bkey], places=6)


class TestCompareV02Arms(unittest.TestCase):
    def _make_milestone_json(self, variant: str, label: str, step: int, vt: int, base_ba: float, ph_ba: float) -> dict:
        subjs = {f"A0{i}": base_ba + 0.01 * i for i in range(1, 10)}
        ph_subjs = {f"A0{i}": ph_ba + 0.01 * i for i in range(1, 10)}
        sl_subjs = {f"SC4{i:02d}": base_ba for i in range(6)}
        return {
            "schema": "neobrainbert-29m-v0-2-milestone-eval/1",
            "mode": "milestone",
            "variant": variant,
            "label": label,
            "overlap_status": "unresolved",
            "bundle_meta": {"step": step, "valid_tokens": vt, "fresh_valid_tokens": vt},
            "results": {
                "student": {
                    "native": {
                        "posthoc_counterfactual_intervention": False,
                        "modules": {
                            "w123": {"w1": {"participation_ratio": 80.0, "erank": 90.0, "top1_energy_share": 0.05, "edge_energy_share": 0.25, "freq_band_shares": {"dc_0Hz": 0.01}}},
                            "bnci": {
                                "benchmark_role": "development",
                                "overlap_status": "unresolved",
                                "tracks": {"B3_mi_8_30": {"taps": {"mid_pre_norm": {"2cls": {"R0_valid_mean": {"per_subject_loso": subjs}}}}}},
                            },
                            "sleep_edf": {
                                "benchmark_role": "confirmation",
                                "overlap_status": "unresolved",
                                "window_modes": {"chunk_15s": {"valid_mean_mid_last": {"rms_0": {"per_subject_ba": sl_subjs}}}},
                            },
                        },
                    },
                    "posthoc_interventions": {
                        "posthoc_gamma_000": {
                            "gamma": 0.0,
                            "posthoc_counterfactual_intervention": True,
                            "modules": {
                                "bnci": {
                                    "tracks": {"B3_mi_8_30": {"taps": {"mid_pre_norm": {"2cls": {"R0_valid_mean": {"per_subject_loso": ph_subjs}}}}}},
                                }
                            },
                        }
                    },
                }
            },
        }

    def test_compare_separates_native_posthoc_and_roles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "baselines").mkdir(parents=True)
            (root / "milestones" / "safe").mkdir(parents=True)
            (root / "milestones" / "guard").mkdir(parents=True)

            rnd_map = {f"A0{i}": 0.50 + 0.01 * i for i in range(1, 10)}
            base = {
                "results": {
                    f"random_{s}": {
                        "native": {
                            "modules": {
                                "bnci": {"tracks": {"B3_mi_8_30": {"taps": {"mid_pre_norm": {"2cls": {"R0_valid_mean": {"per_subject_loso": rnd_map}}}}}}}
                            }
                        }
                    }
                    for s in (42, 43, 44)
                }
            }
            (root / "baselines" / "reference_baselines.json").write_text(json.dumps(base), encoding="utf-8")
            (root / "milestones" / "safe" / "T29V2_000000M.json").write_text(json.dumps(self._make_milestone_json("safe", "T29V2_000000M", 0, 0, 0.50, 0.51)), encoding="utf-8")
            (root / "milestones" / "safe" / "T29V2_000500M.json").write_text(json.dumps(self._make_milestone_json("safe", "T29V2_000500M", 2520, 500_000_000, 0.58, 0.62)), encoding="utf-8")
            (root / "milestones" / "guard" / "T29V2_000500M.json").write_text(json.dumps(self._make_milestone_json("guard", "T29V2_000500M", 2520, 500_000_000, 0.61, 0.64)), encoding="utf-8")

            summary = build_comparison(root)
            self.assertEqual(summary["overlap_status"], "unresolved")
            self.assertEqual(summary["variants_present"], ["guard", "safe"])

            # Verify native rows never carry posthoc flag
            self.assertTrue(all(not r["posthoc_counterfactual_intervention"] for r in summary["development_native"]))
            self.assertTrue(all(r["benchmark_role"] == "development" for r in summary["development_native"]))
            self.assertTrue(all(r["benchmark_role"] == "confirmation" for r in summary["confirmation_native"]))
            self.assertTrue(all(r["posthoc_counterfactual_intervention"] for r in summary["posthoc_interventions"]))

            gms = [r for r in summary["guard_minus_safe"] if r["milestone"] == "500M" and r["endpoint"] == "B3_mi_8_30/mid/2cls/R0/loso"]
            self.assertEqual(len(gms), 1)
            self.assertAlmostEqual(gms[0]["guard_minus_safe"]["delta_pp"], 3.0, places=5)

            md = render_markdown(summary)
            self.assertIn("overlap_status = unresolved", md)
            self.assertIn("Counterfactual Only", md)
            self.assertIn("Guard − Safe", md)


class TestNewtonCGParity(unittest.TestCase):
    def test_probe_linear_oof_ncg_matches_sklearn(self) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from scripts.ablation_5m.eval_bnci_eog_and_fewshot import _fit_newton_cg_mps

        rng = np.random.default_rng(7)
        n_subj = 6
        n_per_subj = 40
        n_cls = 5
        d_feat = 16
        centers = rng.normal(0.0, 1.5, size=(n_cls, d_feat))
        xs, ys, subjs, recs = [], [], [], []
        for s in range(n_subj):
            y_s = np.tile(np.arange(n_cls, dtype=np.int64), n_per_subj // n_cls)
            x_s = centers[y_s] + rng.normal(0.0, 1.0, size=(n_per_subj, d_feat))
            xs.append(x_s)
            ys.append(y_s)
            subjs.extend([f"SC4{s:02d}"] * n_per_subj)
            recs.extend([f"SC4{s:02d}1"] * n_per_subj)
        feats = np.concatenate(xs, axis=0).astype(np.float32)
        labels = np.concatenate(ys, axis=0)
        ds = EvalEpochDataset(
            signals_uv=np.zeros((len(labels), 2, 16), dtype=np.float32),
            channel_names=["EEG Fpz-Cz", "EEG Pz-Oz"],
            sfreq=100.0,
            reference_type="bipolar",
            labels=labels,
            subject_ids=subjs,
            recording_ids=recs,
            starts_sec=np.arange(len(labels), dtype=np.float64),
            ends_sec=np.arange(len(labels), dtype=np.float64) + 1.0,
            task_type="classification",
            num_classes=n_cls,
            dataset_id="sleep_edf_synth",
            overlap_status="unresolved",
            split_protocol="subject_grouped_3fold",
            metadata={},
        )
        splits = subject_grouped_kfold_splits(subjs, n_folds=3, seed=42, val_frac=0.0)

        # Fixed C=0.1 exact probability parity check
        for sp in splits:
            sc = StandardScaler().fit(feats[sp.train_idx])
            clf = LogisticRegression(penalty="l2", C=0.1, solver="lbfgs", max_iter=5000, tol=1e-8)
            clf.fit(sc.transform(feats[sp.train_idx]), labels[sp.train_idx])
            p_sk = clf.predict_proba(sc.transform(feats[sp.test_idx]))
            _pr, _lg, p_ncg = _fit_newton_cg_mps(
                feats[sp.train_idx], labels[sp.train_idx], feats[sp.test_idx], (0.1,),
                torch.device("cpu"), sample_weight=None, max_newton=15, max_cg=16, newton_tol=1e-4, n_cls_force=n_cls,
            )
            self.assertLess(float(np.max(np.abs(p_sk - p_ncg[0]))), 5e-3)

        # End-to-end OOF comparison (single-C grid ensures identical C selection)
        r_sk = _probe_linear_oof(feats, ds, splits, seed=42, c_grid=(0.1,), inner_folds=3, max_iter=5000)
        r_ncg = _probe_linear_oof_ncg(feats, ds, splits, torch.device("cpu"), c_grid=(0.1,), inner_folds=3)
        self.assertEqual(r_ncg["solver"], "newton_cg_torch")
        self.assertLess(
            abs(r_sk["metrics"]["balanced_accuracy"] - r_ncg["metrics"]["balanced_accuracy"]),
            1e-3,
        )
        # Verify inner-CV multi-C selection executes cleanly
        r_cv = _probe_linear_oof_ncg(feats, ds, splits, torch.device("cpu"), c_grid=(0.01, 0.1, 1.0), inner_folds=3)
        self.assertEqual(len(r_cv["best_cs"]), len(splits))


class TestMilestoneSuiteUpgrades(unittest.TestCase):
    def test_confirmation_pilot_roles(self) -> None:
        self.assertEqual(BENCHMARK_ROLES["chb_mit"], "confirmation_pilot")
        self.assertEqual(BENCHMARK_ROLES["siena"], "confirmation_pilot")
        self.assertEqual(BENCHMARK_ROLES["sleep_edf"], "confirmation")

    def test_track_aware_resume_and_merge(self) -> None:
        bucket: dict = {}
        self.assertEqual(_missing_tracks_for_module(bucket, "bnci", ("b3", "b0", "b6"), BNCI_TRACK_MAP), ["b3", "b0", "b6"])
        r_b3 = {"benchmark_role": "development", "tracks": {"B3_mi_8_30": {"ok": 1}}}
        bucket["bnci"] = r_b3
        self.assertEqual(_missing_tracks_for_module(bucket, "bnci", ("b3",), BNCI_TRACK_MAP), [])
        self.assertEqual(_missing_tracks_for_module(bucket, "bnci", ("b3", "b0", "b6"), BNCI_TRACK_MAP), ["b0", "b6"])
        r_06 = {"benchmark_role": "development", "tracks": {"B0_native": {"ok": 2}, "B6_eog_regressed_native": {"ok": 3}}}
        bucket["bnci"] = _merge_track_module_result(bucket["bnci"], r_06)
        self.assertEqual(_missing_tracks_for_module(bucket, "bnci", ("b3", "b0", "b6"), BNCI_TRACK_MAP), [])
        self.assertEqual(set(bucket["bnci"]["tracks"].keys()), {"B3_mi_8_30", "B0_native", "B6_eog_regressed_native"})

        bucket["eegmmidb"] = {"tracks": {"P2_native": {"ok": 1}}}
        self.assertEqual(_missing_tracks_for_module(bucket, "eegmmidb", ("p2", "p3"), EEGMMIDB_TRACK_MAP), ["p3"])
        bucket["eegmmidb"] = _merge_track_module_result(bucket["eegmmidb"], {"tracks": {"P3_clean_4_40": {"ok": 2}}})
        self.assertEqual(_missing_tracks_for_module(bucket, "eegmmidb", ("p2", "p3"), EEGMMIDB_TRACK_MAP), [])

    def test_w123_prev_bundle_and_w4_no_circular_import(self) -> None:
        # Ensure reverse import order succeeds without circular import errors
        import scripts.v0_2_29m.eval_w2_adjacent_and_w4  # noqa: F401

        torch.manual_seed(29)
        cfg = EEGModelConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64, patch_len=128, stem_type="hybrid",
            layer_types=("t", "s"), qk_norm=True, layer_scale_init=0.1,
        )
        model = EEGNeoBERT(cfg).eval()
        w0 = model.stem.proj.weight.detach().float().cpu().clone()
        w_prev = w0 + 0.01 * torch.randn_like(w0)
        with torch.no_grad():
            model.stem.proj.weight.copy_(w_prev + 0.02 * torch.randn_like(w0))
        rng = np.random.default_rng(17)
        from scripts.ablation_5m.eval_spectral_intervention import W3_BANDS

        arr = rng.normal(size=(2, 4, 4, 128)).astype(np.float32)
        band_patches = {"full": arr, "residual": np.zeros_like(arr)}
        for bname, _, _ in W3_BANDS:
            band_patches[bname] = np.zeros_like(arr)
        band_patches[W3_BANDS[0][0]] = arr.copy()
        res = compute_w123_module(
            model,
            w0_proj=w0,
            w0_source="s0",
            w3_band_patches=band_patches,
            w3a_dft_patches=None,
            w3a_dft_err=None,
            w3_max_id_err=0.0,
            dev=torch.device("cpu"),
            w_prev_proj=w_prev,
            w_prev_source="prev",
        )
        self.assertEqual(res["w2_prev_source"], "prev")
        self.assertFalse(res["w2_prev_delta"]["zero_diff"])
        self.assertGreater(res["w2_prev_delta"]["energy"], 0.0)
        self.assertIn("E_edge_act", res["w4_b0_native"])
        self.assertGreaterEqual(res["w4_b0_native"]["E_edge_act"], 0.0)
        self.assertLessEqual(res["w4_b0_native"]["E_edge_act"], 1.0)


if __name__ == "__main__":
    unittest.main()
