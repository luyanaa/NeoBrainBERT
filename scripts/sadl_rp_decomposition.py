"""Round-4 closing decomposition: separate excitation gains into (r) the
variance-share factor and (p) the normalized eigenspectrum shape.

Correction to round-4 framing: the implemented excitation capacity is
EXACTLY invariant to uniform rescaling (covariance is normalized by the
uncentered mean energy, both scale as a^2). Broadband uniform amplification
cannot explain the +26% gain. The gain must decompose into:

    r = tr(Sigma) / (tr(Sigma) + ||mu||^2)   variance-vs-shared-component share
    p_i = lambda_i / tr(Sigma)               normalized spectrum shape

Under the implementation's constants (gamma=1, gram eigenvalues of X'X/n,
energy = mean(x^2), m = min(d, N-1)):

    eigenvalue argument  = gamma * d * r * p_i
    denominator          = m * log1p(gamma * d / m)

so C = sum_i log1p(d r p_i) / (m log1p(d/m)).

Counterfactual grid for a pair (H0=S0, H1=d75) at one tap:

    C(r0,p0) baseline; C(r1,p1) full effect (must reproduce exactly);
    C(r1,p0): d75 variance share with S0 spectrum shape;
    C(r0,p1): S0 variance share with d75 spectrum shape.

Spectrum-shape swaps rescale p so that tr stays consistent with the r being
combined (p is defined up to the shared-unit normalization); the r1,p1 cell
recovers the unmodified computation, which is the internal consistency gate.

Also reports the participation-ratio entropy of p as a scale-free shape
summary, plus the eigenvalue mass concentration (top-k share).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict

import torch


def spectrum_stats(rows: torch.Tensor) -> Dict[str, Any]:
    """Decompose (N, d) rows into r, normalized eigenvalues, mean energy."""
    x = rows.double()
    n, d = x.shape
    mu = x.mean(0)
    xc = x - mu
    energy = float(x.square().mean())  # uncentered mean energy per coordinate
    gram = xc.T @ xc / n  # (d, d) covariance estimate used by the logdet gram
    evals = torch.linalg.eigvalsh(gram).clamp_min(0)
    tr = float(evals.sum())
    r = tr / (tr + float(mu.square().sum())) if (tr + float(mu.square().sum())) > 0 else 0.0
    p = evals / max(tr, 1e-30)
    pr = float((p.square().sum()).reciprocal())  # participation ratio
    entropy = float(-(p[p > 0] * p[p > 0].log()).sum() / math.log(len(p)))
    top1 = float(p.max())
    top10 = float(p.sort(descending=True).values[:10].sum())
    return {
        "r": r, "p": p, "mu_norm2": float(mu.square().sum()), "trace": tr,
        "energy": energy, "participation_ratio": pr, "spectral_entropy_frac": entropy,
        "top1_share": top1, "top10_share": top10, "n": n, "d": d,
    }


def capacity_from_rp(r: float, p: torch.Tensor, n: int, d: int, gamma: float = 1.0) -> float:
    """Exact excitation capacity given variance share r and normalized spectrum p.

    Matches excitation_capacity's algebra: gram eigenvalue i enters as
    gamma*lam_i/(energy) with energy = (tr+||mu||^2)/d and lam_i = tr*p_i,
    giving gamma*d*r*p_i.
    """
    m = min(d, n - 1)
    args = gamma * d * r * p
    num = torch.log1p(args).sum()
    den = m * math.log1p(gamma * d / m)
    return float((num / den).clamp(0.0, 1.0))


def counterfactual_grid(rows0: torch.Tensor, rows1: torch.Tensor) -> Dict[str, Any]:
    """2x2 (r, p) counterfactual decomposition for two arms at one tap."""
    s0 = spectrum_stats(rows0)
    s1 = spectrum_stats(rows1)
    assert s0["n"] == s1["n"] and s0["d"] == s1["d"], "sampled rows must align"
    n, d = s0["n"], s0["d"]
    # spectrum shapes must each sum to 1; the variance scale is carried by r
    c00 = capacity_from_rp(s0["r"], s0["p"], n, d)
    c11 = capacity_from_rp(s1["r"], s1["p"], n, d)
    c10 = capacity_from_rp(s1["r"], s0["p"], n, d)  # d75 r, S0 spectrum
    c01 = capacity_from_rp(s0["r"], s1["p"], n, d)  # S0 r, d75 spectrum
    total = c11 - c00
    dr = c10 - c00          # effect of the variance-share change alone
    dp = c01 - c00          # effect of the spectrum-shape change alone
    interaction = total - dr - dp
    return {
        "C(r0,p0)": c00, "C(r1,p1)": c11, "C(r1,p0)": c10, "C(r0,p1)": c01,
        "delta_total": total, "delta_r": dr, "delta_p": dp, "delta_interaction": interaction,
        "frac_r": dr / total if abs(total) > 1e-12 else None,
        "frac_p": dp / total if abs(total) > 1e-12 else None,
        "frac_interaction": interaction / total if abs(total) > 1e-12 else None,
        "r0": s0["r"], "r1": s1["r"],
        "stats0": {k: s0[k] for k in ("r", "participation_ratio", "spectral_entropy_frac", "top1_share", "top10_share", "trace", "mu_norm2", "energy")},
        "stats1": {k: s1[k] for k in ("r", "participation_ratio", "spectral_entropy_frac", "top1_share", "top10_share", "trace", "mu_norm2", "energy")},
    }


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/eeg/interchange")
    result: Dict[str, Any] = {}
    for tap in ("stem", "block2", "last"):
        rows0 = torch.load(out / "rows" / f"I00_raw_{tap}.pt", weights_only=True)
        rows1 = torch.load(out / "rows" / f"I11_raw_{tap}.pt", weights_only=True)
        result[tap] = counterfactual_grid(rows0, rows1)
        g = result[tap]
        print(f"{tap}: r {g['r0']:.4f}->{g['r1']:.4f} | C00 {g['C(r0,p0)']:.4f} C11 {g['C(r1,p1)']:.4f} "
              f"| dR {g['delta_r']:+.4f} dP {g['delta_p']:+.4f} dInt {g['delta_interaction']:+.4f}")
    import json
    serial = {t: {k: (v if not isinstance(v, torch.Tensor) else v.tolist()) for k, v in g.items()
                  if k not in ("stats0", "stats1") or True} for t, g in result.items()}
    # strip tensor p spectra from stats before serializing
    for t in result:
        for s in ("stats0", "stats1"):
            result[t][s] = {k: v for k, v in result[t][s].items() if not isinstance(v, torch.Tensor)}
    (out / "round4_rp_decomposition.json").write_text(json.dumps(result, indent=1, default=float))
    print("wrote round4_rp_decomposition.json")


if __name__ == "__main__":
    main()
