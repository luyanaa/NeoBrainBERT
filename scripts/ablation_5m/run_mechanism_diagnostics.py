#!/usr/bin/env python3
"""CLI runner for the 4 offline P1 mechanism diagnostics on L1 bundles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.mechanism_diag import (
    latent_utilization_analysis,
    montage_robustness,
    spatial_frequency_response,
    spatial_mixing_matrix,
)
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone, load_l1_trunk


def _select_diverse(ds, n_windows: int = 16) -> List[int]:
    by_subj: Dict[str, List[int]] = {}
    for i, s in enumerate(ds.subject_ids):
        by_subj.setdefault(str(s), []).append(i)
    picked: List[int] = []
    round_idx = 0
    while len(picked) < n_windows:
        added = False
        for s in sorted(by_subj):
            idxs = by_subj[s]
            if round_idx < len(idxs):
                picked.append(idxs[len(idxs) // 2 if round_idx == 0 else round_idx])
                added = True
                if len(picked) >= n_windows:
                    break
        if not added:
            break
        round_idx += 1
    return picked


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# Offline Mechanism Diagnostics Report (P1)",
        "",
        f"- **Windows**: `{payload['n_windows']}` real EEGMMIDB windows (`{payload['n_channels']}` ch × `{payload['n_patches']}` patches @ 256 Hz).",
        "- **Device**: CPU-only (`torch.set_num_threads(2)`, zero interference with training or MPS runs).",
        "",
        "## 1. Spatial Frequency Response (Final Depth, k-NN Graph Laplacian)",
        "",
        "| Arm | DC Gain | Low Gain | Mid Gain | High Gain | High/Low Ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in payload["arms"].items():
        sfr = d["spatial_frequency_response"]["final_depth_summary"]
        lines.append(
            f"| `{name}` | {sfr['dc_gain']:.4f} | {sfr['low_gain']:.4f} | {sfr['mid_gain']:.4f} | "
            f"{sfr['high_gain']:.4f} | **{sfr['high_to_low_ratio']:.4f}** |"
        )

    lines.extend([
        "",
        "## 2. Full C×C Spatial Mixing Matrix Summary",
        "",
        "| Arm | Diag Mean | Off-Diag Mean | Self/Other | Ipsi/Contra | C3→C4 / C4→C3 | Geodesic Spearman r | $r_{\\text{eff}}$ (mm) | $r_{\\text{eff,off}}$ (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, d in payload["arms"].items():
        sm = d["spatial_mixing_matrix"]
        c34 = f"{sm['c3_to_c4']:.4f} / {sm['c4_to_c3']:.4f}" if sm["c3_to_c4"] is not None else "—"
        lines.append(
            f"| `{name}` | {sm['diag_mean']:.4f} | {sm['off_diag_mean']:.4f} | **{sm['self_to_other_ratio']:.2f}×** | "
            f"{sm['ipsi_to_contra_ratio']:.2f}× | {c34} | {sm['geodesic_decay_spearman_r']:.3f} | "
            f"{sm['effective_mixing_radius_mm']:.1f} | {sm['effective_mixing_radius_offdiag_mm']:.1f} |"
        )

    lines.extend([
        "",
        "## 3. Montage Robustness (Conditions A/B/C/D: Drop vs Zero vs PadZero vs PadNoise)",
        "",
        "| Arm | Setting | A: Drop Cos | B: Zero Cos | C: PadZero Cos (max vs Drop) | D: PadNoise Cos (max vs Drop) | Drop Common Cos | Zero CKA |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, d in payload["arms"].items():
        cp = d["montage_robustness"]["channel_perturbations"]
        for setting in ("downsample_32", "downsample_19", "downsample_8", "random_drop_10pct", "random_drop_25pct", "random_drop_50pct", "regional_drop_left", "regional_drop_right", "regional_drop_central"):
            if setting not in cp:
                continue
            dr, zr = cp[setting]["drop_channels"], cp[setting]["zero_channels"]
            pz = cp[setting].get("pad_zero_invalid")
            pn = cp[setting].get("pad_noise_invalid")
            pz_str = f"{pz['pooled_emb_cos']:.4f} ({pz['max_abs_vs_drop_common']:.2e})" if pz else "—"
            pn_str = f"{pn['pooled_emb_cos']:.4f} ({pn['max_abs_vs_drop_common']:.2e})" if pn else "—"
            lines.append(
                f"| `{name}` | `{setting}` | {dr['pooled_emb_cos']:.4f} | {zr['pooled_emb_cos']:.4f} | "
                f"{pz_str} | {pn_str} | {dr['common_ch_cos']:.4f} | {zr['pooled_linear_cka']:.4f} |"
            )

    lines.extend([
        "",
        "### 3D Coordinate Jitter Robustness (Pooled Cos / Common Ch Cos)",
        "",
        "| Arm | 2 mm | 5 mm | 10 mm |",
        "|---|---|---|---|",
    ])
    for name, d in payload["arms"].items():
        cj = d["montage_robustness"]["coord_jitter"]
        lines.append(
            f"| `{name}` | {cj['2mm']['pooled_emb_cos']:.4f} / {cj['2mm']['common_ch_cos']:.4f} | "
            f"{cj['5mm']['pooled_emb_cos']:.4f} / {cj['5mm']['common_ch_cos']:.4f} | "
            f"{cj['10mm']['pooled_emb_cos']:.4f} / {cj['10mm']['common_ch_cos']:.4f} |"
        )

    luna_arms = [(n, d["latent_utilization"]) for n, d in payload["arms"].items() if d["latent_utilization"] is not None]
    if luna_arms:
        lines.extend([
            "",
            "## 4. LUNA Latent Query Utilization, Gradient Norm & LOO Ablation",
            "",
            "| Arm | Eff Q (/16) | Norm Entropy | Frame Rank | Query Cos | ρ(usage, grad) | ρ(usage, LOO) | ρ(grad, LOO) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, lu in luna_arms:
            lines.append(
                f"| `{name}` | {lu['decoder_query_eff_count']:.2f} | {lu['decoder_query_entropy_norm']:.3f} | "
                f"{lu['latent_query_eff_rank_per_frame']:.2f} | {lu['latent_query_mean_cos']:.4f} | "
                f"{lu['spearman_usage_vs_grad']:.3f} | {lu['spearman_usage_vs_ablation']:.3f} | {lu['spearman_grad_vs_ablation']:.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, help="NAME=L1_DIR (repeatable)")
    parser.add_argument("--component", default="student")
    parser.add_argument("--include-matched-random", action="store_true")
    parser.add_argument("--n-windows", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    models: List[tuple[str, torch.nn.Module]] = []
    for spec in args.arm:
        name, path = spec.split("=", 1)
        trunk, _, _ = load_l1_trunk(Path(path), component=args.component, device="cpu")
        models.append((name, trunk))
        if args.include_matched_random:
            models.append((f"{name}_matched_random", make_random_init_reference(trunk, seed=42)))

    ds = load_eegmmidb(subset="legacy_21_dev", task="mi", download=False)
    idxs = _select_diverse(ds, n_windows=args.n_windows)
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        models[0][1],
        device=torch.device("cpu"),
        layers=("last",),
        pooling="valid_mean",
        reference_type=ds.reference_type,
        allow_sparse=False,
    )
    ps, cs, vs = [], [], []
    for i in idxs:
        p, c, v, _ = adapter._prepare_single(ds.signals_uv[i], ds.channel_names, ds.sfreq, reference_type=ds.reference_type)
        ps.append(p)
        cs.append(c)
        vs.append(v)
    patches = torch.stack(ps, dim=0)
    coords = torch.stack(cs, dim=0)
    valid = torch.stack(vs, dim=0)

    out_arms: Dict[str, Any] = {}
    for name, mod in models:
        print(f"[mech] === {name} ===", flush=True)
        sfr = spatial_frequency_response(mod, patches, coords, valid, max_modes=24, max_windows=4)
        print(f"  [sfr] final={sfr['final_depth_summary']}", flush=True)
        mr = montage_robustness(mod, patches, coords, valid, ds.channel_names)
        print(f"  [montage] 19ch drop_cos={mr['channel_perturbations']['downsample_19']['drop_channels']['pooled_emb_cos']:.4f} zero_cos={mr['channel_perturbations']['downsample_19']['zero_channels']['pooled_emb_cos']:.4f}", flush=True)
        lu = latent_utilization_analysis(mod, patches, coords, valid, num_probes=8, max_windows=4)
        if lu is not None:
            print(f"  [luna] eff_q={lu['decoder_query_eff_count']:.2f} rho_u_ab={lu['spearman_usage_vs_ablation']:.3f} rho_u_g={lu['spearman_usage_vs_grad']:.3f}", flush=True)
        sm = spatial_mixing_matrix(mod, patches, coords, valid, ds.channel_names, max_windows=4)
        print(f"  [mix] self/other={sm['self_to_other_ratio']:.2f}x ipsi/contra={sm['ipsi_to_contra_ratio']:.2f}x r_eff={sm['effective_mixing_radius_mm']:.1f}mm geo_r={sm['geodesic_decay_spearman_r']:.3f}", flush=True)
        out_arms[name] = {
            "params": sum(p.numel() for p in mod.parameters()),
            "spatial_frequency_response": sfr,
            "montage_robustness": mr,
            "latent_utilization": lu,
            "spatial_mixing_matrix": sm,
        }

    payload = {
        "schema": "neobrainbert-5m-mechanism-diag/1",
        "n_windows": int(patches.shape[0]),
        "n_patches": int(patches.shape[1]),
        "n_channels": int(patches.shape[2]),
        "arms": out_arms,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[mech] saved {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
