#!/usr/bin/env python3
"""Exploratory Bakas x Depth interaction test at the canonical subject level.

Computes:
    I = (Delta_last - Delta_mid)_Bakas - (Delta_last - Delta_mid)_None
where Delta = BA(Model) - BA(mean of 3-seed matched random-init controls),
using 10,000 paired subject bootstrap replicates (seed=20261225) and exact
two-sided sign-flip p-values (or 10k permutation for N > 21).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.eval_suite.stats import aggregate_subject_scores, paired_subject_bootstrap


def _diff_maps(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    common = sorted(set(a) & set(b))
    return {s: float(a[s]) - float(b[s]) for s in common}


def _interaction_from_block(block_none: Dict[str, Any], block_bakas: Dict[str, Any], comp: str) -> Dict[str, Any]:
    """Compute I = (d_last - d_mid)_bakas - (d_last - d_mid)_none for one arm."""
    def _delta(block: Dict[str, Any], readout: str) -> Dict[str, float]:
        r = block["frozen_linear"][readout]
        comp_sba = r["components"][comp]["per_subject_ba"]
        rnd_sba = aggregate_subject_scores([v["per_subject_ba"] for v in r["random"].values()])
        return _diff_maps(comp_sba, rnd_sba)

    d_mid_n = _delta(block_none, "valid_mean_mid")
    d_last_n = _delta(block_none, "valid_mean_last")
    d_mid_b = _delta(block_bakas, "valid_mean_mid")
    d_last_b = _delta(block_bakas, "valid_mean_last")

    depth_n = _diff_maps(d_last_n, d_mid_n)
    depth_b = _diff_maps(d_last_b, d_mid_b)
    return {
        "depth_none": paired_subject_bootstrap(d_last_n, d_mid_n),
        "depth_bakas": paired_subject_bootstrap(d_last_b, d_mid_b),
        "interaction_bakas_minus_none": paired_subject_bootstrap(depth_b, depth_n),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--scope", choices=["run1", "run2_session", "run2_loso"], default="run1")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.report_json.read_text(encoding="utf-8"))
    if args.scope == "run1":
        bn = data["by_filter"]["none"]
        bb = data["by_filter"]["bakas2025"]
    elif args.scope == "run2_session":
        bn = data["by_filter"]["none"]["session"]
        bb = data["by_filter"]["bakas2025"]["session"]
    else:
        bn = data["by_filter"]["none"]["loso"]
        bb = data["by_filter"]["bakas2025"]["loso"]

    comps = list(bn["frozen_linear"]["valid_mean_mid"]["components"].keys())
    has_subj = "per_subject_ba" in bn["frozen_linear"]["valid_mean_mid"]["components"][comps[0]]
    if not has_subj:
        raise SystemExit(
            f"per_subject_ba missing in {args.report_json}; pass a JSON produced with per_subject_ba retained."
        )

    out: Dict[str, Any] = {
        "schema": "neobrainbert-bakas-depth-interaction/1",
        "status": "exploratory",
        "source_report": str(args.report_json),
        "scope": args.scope,
        "arms": {},
    }
    for comp in comps:
        out["arms"][comp] = _interaction_from_block(bn, bb, comp)
        inter = out["arms"][comp]["interaction_bakas_minus_none"]
        print(
            f"[interaction] {args.scope} {comp:12s} | I={inter['delta']*100:+.2f} pp "
            f"95%CI=[{inter['ci_low']*100:+.2f}, {inter['ci_high']*100:+.2f}] p={inter['p_value']:.4f}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[interaction] saved {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
