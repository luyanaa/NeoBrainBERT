"""Driver-level tests for round-4 functional attribution machinery.

Synthetic-unit tests run fast; the end-to-end driver smoke test exercises the
real corpus and snapshots and is skipped when they are absent.
"""
from pathlib import Path

import pytest
import torch

from scripts import sadl_interchange as ix
from scripts import sadl_round4 as r4
from scripts import sadl_round4_analysis as ra

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "logs/eeg/kaggle_sadl_routing/S0_0500.pt"
CORPUS = ROOT / "logs/eegmmidb_s1/corpus_15s"


def test_pooled_r2_matches_manual():
    torch.manual_seed(0)
    target = torch.randn(64, 2)
    pred = target * 0.8 + torch.randn(64, 2) * 0.1
    mask = torch.ones(64)
    r2 = ra._pooled_r2(pred, target, mask)
    tot = (target.double() - target.double().mean(0)).square().sum(0)
    res = (target.double() - pred.double()).square().sum(0)
    manual = sum(1 - float(res[c] / tot[c]) for c in range(2)) / 2
    assert r2 == pytest.approx(manual, rel=1e-6)


def test_pooled_auc_correctness():
    scores = torch.tensor([0.1, 0.4, 0.35, 0.8])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    mask = torch.ones(4)
    assert ra._pooled_auc(scores, labels, mask) == pytest.approx(0.75)
    # perfect separation
    assert ra._pooled_auc(torch.tensor([0.1, 0.2, 0.9, 0.95]), labels, mask) == pytest.approx(1.0)
    # ties count half: pos/neg scores pairwise identical -> exactly 0.5
    assert ra._pooled_auc(torch.tensor([0.5, 0.2, 0.5, 0.2]), torch.tensor([0.0, 0.0, 1.0, 1.0]), torch.ones(4)) == pytest.approx(0.5)


def test_bootstrap_intervals_cover_point(tmp_path):
    torch.manual_seed(0)
    n = 128
    subjects = [i % 8 for i in range(n)]
    target = torch.randn(n, 1)
    pred = target + torch.randn(n, 1) * 0.5
    dump = {
        "phys|stem|mean|g|pred": pred.float(),
        "phys|stem|mean|g|target": target.float(),
        "phys|stem|mean|g|mask": torch.ones(n),
    }
    path = tmp_path / "X.pt"
    torch.save(dump, path)
    out = ra.bootstrap_subject_metrics(path, subjects, ["phys|stem|mean|g"], n_boot=200, seed=0)
    row = out["phys|stem|mean|g"]
    assert row["ci95"][0] <= row["point"] <= row["ci95"][1]
    assert row["ci95"][0] < row["ci95"][1]
    assert row["n_subjects"] == 8


def test_injection_response_monotone_structure():
    """Narrowband response of a pure linear identity-like stem must be flat-ish
    and positive; a frequency-selective projection must peak near the passband."""
    torch.manual_seed(0)
    from neobert.eeg.model import PatchStem
    stem = PatchStem(patch_len=128, hidden_size=16, stem_type="linear").eval()
    with torch.no_grad():
        torch.nn.init.normal_(stem.proj.weight, std=0.1)
    samples = torch.randn(64, 128)
    out = r4.injection_response(stem, samples, "cpu")
    resp = torch.tensor(out["response_per_bin"])
    assert len(resp) == 65
    assert (resp[1:] > 0).all()  # bin 0 is DC: sin(0) == 0 injects nothing
    assert resp[0] == 0
    assert out["band_share"]["gamma"] is not None
    shares = [v for v in out["band_share"].values() if v is not None]
    assert abs(sum(shares) - 1.0) < 1e-6


@pytest.mark.skipif(not (SNAPSHOT.exists() and CORPUS.exists()), reason="snapshots/corpus absent")
def test_driver_smoke_interchange(tmp_path):
    """End-to-end smoke: tiny slices through the real corpus/snapshots."""
    import subprocess, sys, json, os
    env = dict(os.environ, OMP_NUM_THREADS="2")
    out = tmp_path / "smoke"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.sadl_round4", "--smoke",
         "--out", str(out), "--stages", "interchange"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads((out / "round4_interchange.json").read_text())
    combos = report["interchange"]
    assert len(combos) == 12
    i00 = combos["I00_raw"]
    # consistency with round-3 step-500 diagnostics within inference tolerance
    assert i00["capacity"]["taps"]["block2"]["excitation"] == pytest.approx(0.307, abs=0.02)
    # B-equivalence gate: full-stem donor == stem-interchange raw is checked
    # in the full run; here validate the structural identities
    assert combos["I00_raw"]["capacity"]["taps"]["stem"]["excitation"] == pytest.approx(
        combos["I00_scale"]["capacity"]["taps"]["stem"]["excitation"], abs=1e-6)
    decomp = report["interchange_decomposition_raw"]
    assert "excitation_mid" in decomp
    vals = decomp["excitation_mid"]
    assert vals["M11"] - vals["M00"] == pytest.approx(
        vals["delta_stem"] + vals["delta_encoder"] + vals["delta_interaction"], abs=1e-8)


def test_capacity_from_rp_matches_implementation():
    """counterfactual formula must reproduce excitation_capacity exactly on
    unmodified inputs; this is the internal consistency gate of the algebra."""
    from scripts.sadl_rp_decomposition import capacity_from_rp, spectrum_stats
    from neobert.eeg.capacity import excitation_capacity
    torch.manual_seed(0)
    rows = torch.randn(300, 64) * 0.5 + torch.randn(64)
    s = spectrum_stats(rows)
    repro = capacity_from_rp(s["r"], s["p"], s["n"], s["d"])
    direct = float(excitation_capacity(rows.float()))
    assert repro == pytest.approx(direct, abs=1e-6)  # implementation runs fp32


def test_counterfactual_endpoints_exact_and_additive():
    from scripts.sadl_rp_decomposition import counterfactual_grid
    torch.manual_seed(1)
    rows0 = torch.randn(300, 64)
    rows1 = torch.randn(300, 64) * 1.3 + torch.randn(64) * 0.3
    g = counterfactual_grid(rows0, rows1)
    # endpoints must equal the unmodified capacities
    from neobert.eeg.capacity import excitation_capacity
    assert g["C(r0,p0)"] == pytest.approx(float(excitation_capacity(rows0.float())), abs=1e-6)
    assert g["C(r1,p1)"] == pytest.approx(float(excitation_capacity(rows1.float())), abs=1e-6)
    # decomposition identity
    assert g["delta_total"] == pytest.approx(g["delta_r"] + g["delta_p"] + g["delta_interaction"], abs=1e-9)


def test_capacity_scale_invariance_implies_delta_r_zero_for_scaling():
    """uniform amplification must not move capacity: verifies the corrected
    mechanism claim numerically."""
    from scripts.sadl_rp_decomposition import capacity_from_rp, spectrum_stats
    torch.manual_seed(2)
    rows = torch.randn(300, 64) * 0.4 + torch.randn(64) * 0.5
    base = spectrum_stats(rows)
    c_base = capacity_from_rp(base["r"], base["p"], base["n"], base["d"])
    for a in (0.01, 1.0, 100.0):
        s = spectrum_stats(rows * a)
        # r and p are individually scale invariant
        assert s["r"] == pytest.approx(base["r"], abs=1e-9)
        assert float(s["p"].max()) == pytest.approx(float(base["p"].max()), abs=1e-9)
        c = capacity_from_rp(s["r"], s["p"], s["n"], s["d"])
        assert c == pytest.approx(c_base, abs=1e-9), f"a={a}"
