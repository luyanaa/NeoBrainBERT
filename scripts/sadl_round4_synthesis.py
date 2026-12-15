"""Extract round-4 results into a compact evidence table (JSON -> markdown).

Run after logs/eeg/interchange/round4_*.json are complete. Produces
logs/eeg/interchange/round4_summary.md with the mechanism-relevant numbers,
clearly separating observation from interpretation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/eeg/interchange")


def load(name):
    path = OUT / f"round4_{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fmt(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


lines = []
lines.append("# Round-4 functional attribution: extracted evidence\n")

ic = load("interchange")
if ic:
    combos = ic["interchange"]
    lines.append("## P0-1 stem/encoder interchange (evaluation split)\n")
    lines.append("| config | exc stem | exc mid | exc last | Tr stem→mid | Tr mid→last | Tr stem→last |")
    lines.append("|---|---|---|---|---|---|---|")
    for key in sorted(combos):
        c = combos[key]
        t = c["capacity"]["taps"]
        tr = c["capacity"]["transmission"]
        lines.append(
            f"| {key} | {fmt(t['stem']['excitation'])} | {fmt(t['block2']['excitation'])} | "
            f"{fmt(t['last']['excitation'])} | {fmt(tr['stem_to_block2'])} | "
            f"{fmt(tr['block2_to_last'])} | {fmt(tr['stem_to_last'])} |")
    decomp = ic.get("interchange_decomposition_raw", {})
    if decomp:
        lines.append("\n### effect decomposition (raw interfaces)\n")
        lines.append("| metric | M00 | M01 (enc) | M10 (stem) | M11 | ΔS | ΔE | interaction |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for label, d in decomp.items():
            lines.append(
                f"| {label} | {fmt(d['M00'])} | {fmt(d['M01'])} | {fmt(d['M10'])} | {fmt(d['M11'])} | "
                f"{fmt(d['delta_stem'])} | {fmt(d['delta_encoder'])} | {fmt(d['delta_interaction'])} |")
    # interface residuals
    lines.append("\n### interface alignment residuals\n")
    lines.append("| config | mode | resid raw | resid fit | donor rms | recipient rms | rot frob dev |")
    lines.append("|---|---|---|---|---|---|---|")
    for key in sorted(combos):
        fit = combos[key].get("interface_fit", {})
        if fit.get("mode") in ("scale", "procrustes") and fit.get("relative_residual_fit") is not None:
            lines.append(
                f"| {key} | {fit['mode']} | {fmt(fit.get('relative_residual_raw'))} | "
                f"{fmt(fit.get('relative_residual_fit'))} | {fmt(fit.get('donor_rms'))} | "
                f"{fmt(fit.get('recipient_rms'))} | {fmt(fit.get('rotation_frobenius_deviation'))} |")
    # gain curve on I00: ec_vs_eo + physiology
    lines.append("\n## P0-5 layer gain curve on reference config (I00 raw)\n")
    i00 = combos.get("I00_raw")
    if i00:
        cls_gain = i00["probes"]["classification_gain"]["mean"].get("ec_vs_eo", {})
        lines.append("### classification ΔAUC vs stem-only (ec_vs_eo, clean labels)\n")
        lines.append("| tap | auc | Δauc vs stem |")
        lines.append("|---|---|---|")
        for tap, row in cls_gain.items():
            lines.append(f"| {tap} | {fmt(row['auc'])} | {fmt(row['delta_auc'])} |")
        gain = i00["probes"]["augmentation_gain"]["lateralized"].get("lateral_mu_beta_asymmetry", {})
        lines.append("\n### physiology augmentation ΔR² (joint [stem;tap] − stem-only, lateral mu/beta)\n")
        lines.append("| tap | stem-only R² | joint R² | ΔR² |")
        lines.append("|---|---|---|---|")
        for tap, row in gain.items():
            lines.append(f"| {tap} | {fmt(row['stem_only_r2'])} | {fmt(row['joint_r2'])} | {fmt(row['delta_r2'])} |")
        lines.append("\n(ΔR² is a controlled-capacity readout increment, not conditional mutual information.)")

br = load("branches")
if br:
    lines.append("\n## P0-2 branch-level interchange (fixed S0 encoder, raw)\n")
    lines.append("| config | exc stem | exc mid | exc last | Tr stem→last |")
    lines.append("|---|---|---|---|---|")
    for key in sorted(br["branches"]):
        c = br["branches"][key]
        t = c["capacity"]["taps"]
        tr = c["capacity"]["transmission"]
        lines.append(
            f"| {key} | {fmt(t['stem']['excitation'])} | {fmt(t['block2']['excitation'])} | "
            f"{fmt(t['last']['excitation'])} | {fmt(tr['stem_to_last'])} |")

sp = load("spectral")
if sp:
    lines.append("\n## P0-3 spectral sensitivity\n")
    for arm in ("S0", "d75"):
        jac = sp["spectral"][arm]["spectral_jacobian"]
        inj = sp["spectral"][arm]["injection_response"]
        lines.append(f"### {arm}\n")
        lines.append(f"- jacobian band share: {json.dumps({k: round(v, 4) for k, v in jac['band_share'].items() if v is not None})}")
        lines.append(f"- injection band share: {json.dumps({k: round(v, 4) for k, v in inj['band_share'].items() if v is not None})}")
    delta = sp["spectral"].get("delta_d75_minus_S0", {})
    lines.append(f"\n- Δ(d75−S0) jacobian: {json.dumps({k: round(v, 4) for k, v in delta.get('spectral_jacobian', {}).items()})}")
    lines.append(f"- Δ(d75−S0) injection: {json.dumps({k: round(v, 4) for k, v in delta.get('injection_response', {}).items()})}")

tc = load("teacher")
if tc:
    lines.append("\n## P1-2/P1-4 teacher cross-loss and three-interface transmission\n")
    for key in sorted(tc["teacher_cross"]):
        rec = tc["teacher_cross"][key]
        dm = rec["depth_mean"]
        lines.append(f"### {key} (stem {rec['stem_arm']}, encoder {rec['encoder_arm']})\n")
        lines.append("| cell | smooth_l1 | mse | cosine | procrustes resid |")
        lines.append("|---|---|---|---|---|")
        for cell in sorted(dm):
            row = dm[cell]
            if cell == "transmission":
                lines.append(
                    f"| transmission | ctx→tgt {fmt(row['context_to_target'])} / "
                    f"ctx→pred {fmt(row['context_to_prediction'])} / "
                    f"pred→tgt {fmt(row['prediction_to_target'])} | | | |")
                continue
            lines.append(
                f"| {cell} | {fmt(row['smooth_l1'])} | {fmt(row['mse'])} | "
                f"{fmt(row['cosine_distance'])} | {fmt(row['procrustes_residual'])} |")

ad = load("adamw")
if ad:
    lines.append("\n## P0-4 AdamW single-step functional attribution\n")
    for arm in ("S0", "d75"):
        a = ad["adamw"].get(arm)
        if not a:
            continue
        lines.append(f"### {arm} (preclip base {a['preclip_base']:.4f})\n")
        lines.append("| variant | inc norm | χ stem | χ mid | χ last | Δexc mid | Δnoise sens |")
        lines.append("|---|---|---|---|---|---|---|")
        for v in ("stem_only", "encoder_layers0to2", "encoder_all", "full"):
            chi = a["chi"].get(v)
            if not chi:
                continue
            lines.append(
                f"| {v} | {fmt(chi['increment_norm'], 6)} | {fmt(chi['chi_per_tap']['stem'], 3)} | "
                f"{fmt(chi['chi_per_tap']['block2'], 3)} | {fmt(chi['chi_per_tap']['last'], 3)} | "
                f"{fmt(chi['delta_excitation']['block2'], 5)} | {fmt(chi['delta_noise_sensitivity'], 7)} |")

boot_path = OUT / "round4_bootstrap.json"
if boot_path.exists():
    boot = json.loads(boot_path.read_text())
    lines.append("\n## P1-3 subject-cluster bootstrap (physiology probes)\n")
    lines.append("| config | key | point | CI95 | std |")
    lines.append("|---|---|---|---|---|")
    for cfg in sorted(boot["results"]):
        for key, row in boot["results"][cfg].items():
            if "error" in row:
                continue
            lines.append(
                f"| {cfg} | {key.split('|')[-1]} | {fmt(row['point'])} | "
                f"[{fmt(row['ci95'][0])}, {fmt(row['ci95'][1])}] | {fmt(row['std'])} |")

dst = OUT / "round4_summary.md"
dst.write_text("\n".join(lines) + "\n")
print(f"wrote {dst}")
