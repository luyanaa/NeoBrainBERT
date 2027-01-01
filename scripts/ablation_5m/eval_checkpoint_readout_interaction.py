#!/usr/bin/env python3
"""Zero-GPU subject-level paired Checkpoint x Readout interaction tests.

Reads evaluation/alignment_v2_1/reports/preproc_sensitivity_29m.json and tests,
for each of the 7 protocols (21 subjects in EEGMMIDB legacy_21_dev):
  - I_final_c5 = (Final - C5)_{vm_last} - (Final - C5)_{lat_mid}
  - I_ema_c5   = (EMA   - C5)_{vm_last} - (EMA   - C5)_{lat_mid}
  - I_delta_final_c5 = (Delta_Final - Delta_C5)_{vm_last} - (Delta_Final - Delta_C5)_{lat_mid}
    (algebraically identical to I_final_c5 because Random cancels within readout)
  - Readout gap within each checkpoint vs Random:
    G_m = (m - Rnd)_{vm_last} - (m - Rnd)_{lat_mid} for m in {c5, final_student, final_ema}
  - Also raw checkpoint jumps within each readout:
    (Final - C5)_{vm_last}, (Final - C5)_{lat_mid}, (EMA - C5)_{vm_last}, (EMA - C5)_{lat_mid}.

Reports mean (pp), 95% subject-level paired bootstrap CI (10,000 resamples, seed=42),
two-sided bootstrap p, and two-sided paired sign-flip permutation p (100,000 flips, seed=42).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
IN_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "preproc_sensitivity_29m.json"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "checkpoint_readout_interaction.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "CHECKPOINT_READOUT_INTERACTION.md"

PROTO_ORDER = [
    "P2_native",
    "P5_slow_05_4",
    "P3_clean_4_40",
    "P4_mi_8_30",
    "P0_fft640_poly",
    "P1_align_v2_epoch_sos",
    "P0_legacy_fft641",
]


def _paired_stats(diffs: np.ndarray, *, n_boot: int = 10_000, n_flip: int = 100_000, seed: int = 42) -> Dict[str, float]:
    """Compute mean (pp), paired bootstrap 95% CI & two-sided p, and sign-flip two-sided p."""
    d = np.asarray(diffs, dtype=np.float64) * 100.0  # percentage points
    n = d.size
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)

    # Paired bootstrap
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    # Two-sided bootstrap p around 0 (matches standard paired bootstrap convention)
    p_boot = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    p_boot = min(1.0, p_boot)

    # Vectorized Monte Carlo sign-flip test under H0: symmetric around 0
    # Chunk to keep memory tiny even on 8 GB RAM.
    ge_count = 0
    chunk = 20_000
    done = 0
    abs_obs = abs(obs)
    while done < n_flip:
        m = min(chunk, n_flip - done)
        signs = rng.choice([-1.0, 1.0], size=(m, n))
        perm_means = (signs * d[None, :]).mean(axis=1)
        ge_count += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        done += m
    p_sign_flip = float((ge_count + 1) / (n_flip + 1))

    return {
        "n_subjects": int(n),
        "mean_pp": obs,
        "sd_pp": float(np.std(d, ddof=1)) if n > 1 else 0.0,
        "ci_low_pp": float(ci_low),
        "ci_high_pp": float(ci_high),
        "p_boot": p_boot,
        "p_sign_flip": p_sign_flip,
        "n_pos": int(np.sum(d > 1e-12)),
        "n_neg": int(np.sum(d < -1e-12)),
    }


def _subj_vec(proto_dict: dict, readout: str, model_key: str, subjects: List[str]) -> np.ndarray:
    m = proto_dict[readout]["models"][model_key]["per_subject_ba_cv"]
    return np.asarray([float(m[s]) for s in subjects], dtype=np.float64)


def _rnd_vec(proto_dict: dict, readout: str, subjects: List[str]) -> np.ndarray:
    r42 = _subj_vec(proto_dict, readout, "random_42", subjects)
    r43 = _subj_vec(proto_dict, readout, "random_43", subjects)
    r44 = _subj_vec(proto_dict, readout, "random_44", subjects)
    return (r42 + r43 + r44) / 3.0


def main() -> int:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    protos = data["protocols"]
    out: Dict[str, object] = {
        "schema": "neobrainbert-checkpoint-readout-interaction/1",
        "source_json": str(IN_JSON.relative_to(REPO_ROOT)),
        "n_boot": 10_000,
        "n_sign_flip": 100_000,
        "seed": 42,
        "protocols": {},
    }

    lines = [
        "# Checkpoint × Readout Interaction Test (29M, EEGMMIDB `legacy_21_dev`, `n=21` Subjects)",
        "",
        "Subject-level paired bootstrap (`10,000` resamples, seed `42`) and two-sided paired sign-flip test (`100,000` permutations, seed `42`).",
        "Note: Because `Random(3)` cancels identically within each readout, `I_delta = (Δ_Final − Δ_C5)_{vm_last} − (Δ_Final − Δ_C5)_{lat_mid}` equals `I_raw = (Final − C5)_{vm_last} − (Final − C5)_{lat_mid}` exactly (verified numerically below).",
        "",
        "## 1. Primary Interaction Contrasts (`vm_last` vs `lat_mid`)",
        "",
        "| Protocol | `I_final_c5` (pp) [95% CI] | `p_boot` / `p_flip` | `I_ema_c5` (pp) [95% CI] | `p_boot` / `p_flip` | Max `|I_raw − I_delta|` |",
        "|---|---:|---|---:|---|---:|",
    ]

    sub_lines = [
        "",
        "## 2. Simple Effects (`Final−C5` & `EMA−C5` Within Each Readout) and `Δ_{vm_last} − Δ_{lat_mid}`",
        "",
        "| Protocol | `(Fin−C5)_vm_last` | `(Fin−C5)_lat_mid` | `(EMA−C5)_vm_last` | `(EMA−C5)_lat_mid` | `Δgap_C5` (`p_flip`) | `Δgap_Fin` (`p_flip`) | `Δgap_EMA` (`p_flip`) |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]

    for proto in PROTO_ORDER:
        if proto not in protos:
            continue
        pd = protos[proto]
        subjects = sorted(pd["valid_mean_last"]["models"]["c5"]["per_subject_ba_cv"].keys())

        c5_vl = _subj_vec(pd, "valid_mean_last", "c5", subjects)
        fin_vl = _subj_vec(pd, "valid_mean_last", "final_student", subjects)
        ema_vl = _subj_vec(pd, "valid_mean_last", "final_ema", subjects)
        rnd_vl = _rnd_vec(pd, "valid_mean_last", subjects)

        c5_lm = _subj_vec(pd, "lateralized_mid", "c5", subjects)
        fin_lm = _subj_vec(pd, "lateralized_mid", "final_student", subjects)
        ema_lm = _subj_vec(pd, "lateralized_mid", "final_ema", subjects)
        rnd_lm = _rnd_vec(pd, "lateralized_mid", subjects)

        i_fin = (fin_vl - c5_vl) - (fin_lm - c5_lm)
        i_fin_delta = ((fin_vl - rnd_vl) - (c5_vl - rnd_vl)) - ((fin_lm - rnd_lm) - (c5_lm - rnd_lm))
        max_id_diff = float(np.max(np.abs(i_fin - i_fin_delta)))

        i_ema = (ema_vl - c5_vl) - (ema_lm - c5_lm)
        i_ema_delta = ((ema_vl - rnd_vl) - (c5_vl - rnd_vl)) - ((ema_lm - rnd_lm) - (c5_lm - rnd_lm))
        max_id_diff = max(max_id_diff, float(np.max(np.abs(i_ema - i_ema_delta))))

        # Also check mid-vs-last within valid_mean (final_student vs c5)
        c5_vm = _subj_vec(pd, "valid_mean_mid", "c5", subjects)
        fin_vm = _subj_vec(pd, "valid_mean_mid", "final_student", subjects)
        ema_vm = _subj_vec(pd, "valid_mean_mid", "final_ema", subjects)
        i_fin_vm_last_mid = (fin_vl - c5_vl) - (fin_vm - c5_vm)
        i_ema_vm_last_mid = (ema_vl - c5_vl) - (ema_vm - c5_vm)

        entry = {
            "I_final_c5_vmlast_vs_latmid": _paired_stats(i_fin, seed=42),
            "I_ema_c5_vmlast_vs_latmid": _paired_stats(i_ema, seed=43),
            "I_final_c5_vmlast_vs_vmmid": _paired_stats(i_fin_vm_last_mid, seed=44),
            "I_ema_c5_vmlast_vs_vmmid": _paired_stats(i_ema_vm_last_mid, seed=45),
            "simple_final_minus_c5_vmlast": _paired_stats(fin_vl - c5_vl, seed=46),
            "simple_final_minus_c5_latmid": _paired_stats(fin_lm - c5_lm, seed=47),
            "simple_ema_minus_c5_vmlast": _paired_stats(ema_vl - c5_vl, seed=48),
            "simple_ema_minus_c5_latmid": _paired_stats(ema_lm - c5_lm, seed=49),
            "delta_gap_c5_vmlast_minus_latmid": _paired_stats((c5_vl - rnd_vl) - (c5_lm - rnd_lm), seed=50),
            "delta_gap_final_vmlast_minus_latmid": _paired_stats((fin_vl - rnd_vl) - (fin_lm - rnd_lm), seed=51),
            "delta_gap_ema_vmlast_minus_latmid": _paired_stats((ema_vl - rnd_vl) - (ema_lm - rnd_lm), seed=52),
            "max_abs_raw_minus_delta_interaction": max_id_diff,
        }
        out["protocols"][proto] = entry

        isf = entry["I_final_c5_vmlast_vs_latmid"]
        ise = entry["I_ema_c5_vmlast_vs_latmid"]
        lines.append(
            f"| `{proto}` | **{isf['mean_pp']:+.2f}** [{isf['ci_low_pp']:+.2f}, {isf['ci_high_pp']:+.2f}] | "
            f"{isf['p_boot']:.4f} / **{isf['p_sign_flip']:.4f}** | "
            f"**{ise['mean_pp']:+.2f}** [{ise['ci_low_pp']:+.2f}, {ise['ci_high_pp']:+.2f}] | "
            f"{ise['p_boot']:.4f} / **{ise['p_sign_flip']:.4f}** | `{max_id_diff:.1e}` |"
        )
        sfv = entry["simple_final_minus_c5_vmlast"]
        sfl = entry["simple_final_minus_c5_latmid"]
        sev = entry["simple_ema_minus_c5_vmlast"]
        sel = entry["simple_ema_minus_c5_latmid"]
        gc5 = entry["delta_gap_c5_vmlast_minus_latmid"]
        gfn = entry["delta_gap_final_vmlast_minus_latmid"]
        gem = entry["delta_gap_ema_vmlast_minus_latmid"]
        sub_lines.append(
            f"| `{proto}` | {sfv['mean_pp']:+.2f} | {sfl['mean_pp']:+.2f} | {sev['mean_pp']:+.2f} | {sel['mean_pp']:+.2f} | "
            f"{gc5['mean_pp']:+.2f} ({gc5['p_sign_flip']:.4f}) | "
            f"{gfn['mean_pp']:+.2f} ({gfn['p_sign_flip']:.4f}) | "
            f"{gem['mean_pp']:+.2f} ({gem['p_sign_flip']:.4f}) |"
        )

    lines.extend(sub_lines)
    lines.extend([
        "",
        "## 3. Secondary Interaction (`valid_mean_last` vs `valid_mean_mid`)",
        "",
        "| Protocol | `I_final_c5` (pp) [95% CI] | `p_flip` | `I_ema_c5` (pp) [95% CI] | `p_flip` |",
        "|---|---:|---:|---:|---:|",
    ])
    for proto in PROTO_ORDER:
        if proto not in out["protocols"]:
            continue
        isf2 = out["protocols"][proto]["I_final_c5_vmlast_vs_vmmid"]
        ise2 = out["protocols"][proto]["I_ema_c5_vmlast_vs_vmmid"]
        lines.append(
            f"| `{proto}` | {isf2['mean_pp']:+.2f} [{isf2['ci_low_pp']:+.2f}, {isf2['ci_high_pp']:+.2f}] | {isf2['p_sign_flip']:.4f} | "
            f"{ise2['mean_pp']:+.2f} [{ise2['ci_low_pp']:+.2f}, {ise2['ci_high_pp']:+.2f}] | {ise2['p_sign_flip']:.4f} |"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[interaction] saved {OUT_JSON} and {OUT_MD}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
