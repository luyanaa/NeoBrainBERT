#!/usr/bin/env python3
"""Stage 2.5: 2x2x3 LR-Crossed Control (A0_TS@1e-3, A1_CONV@1.5e-4).

Completes the full balanced 2x2x3 factorial design alongside Stage 2:
    Architecture   LR=1.5e-4              LR=1e-3
    A0_TS          Stage 2 (seeds 42-44)  Stage 2.5 (seeds 42-44)
    A1_CONV        Stage 2.5 (seeds 42-44) Stage 2 (seeds 42-44)

Strict isolation guarantees:
  - Writes exclusively to stage2_5_lr_cross/ (NEVER overwrites Stage 2).
  - Never alters preregistered Stage 2 LR or architecture selections.
  - Delegates training to scripts/ablation_5m/run_stage2_main.py with the
    exact same 1B budget, 5% warmup/cosine, optimizer, wd, data_seed=42,
    augment_seed=42, milestones, and fixed validation panel.
  - Includes built-in Step-0 bit-for-bit SHA256 parity audit against Stage 2
    (--verify-only) and 2x2x3 Architecture x LR x Interaction summary with
    Parseval-exact PatchStem W1/W2 spectra (--summarize-only).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_S2_LOGS = Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage2_main")
DEFAULT_S2_ARCH = Path("/root/autodl-tmp/NeoBERT_archive/ablation_5m_v1/stage2_main")
DEFAULT_OUT_ROOT = Path("/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage2_5_lr_cross")
DEFAULT_ARCH_ROOT = Path("/root/autodl-tmp/NeoBERT_archive/ablation_5m_v1/stage2_5_lr_cross")
DEFAULT_CORPUS_DIR = "/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499/corpus"

CROSS_LRS: Dict[str, float] = {
    "A0_TS": 0.001,
    "A1_CONV": 0.00015,
}
SEEDS: Tuple[int, ...] = (42, 43, 44)
ARM_PREFIX: Dict[str, str] = {"A0_TS": "CN5_A0_TS", "A1_CONV": "CN5_A1_CONV"}
FREQ_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("dc_0Hz", 0.0, 0.5),
    ("slow_2Hz", 0.5, 4.0),
    ("theta_4_6Hz", 4.0, 8.0),
    ("mu_8_12Hz", 8.0, 13.0),
    ("beta_14_28Hz", 13.0, 30.0),
    ("lgam_30_44Hz", 30.0, 45.0),
    ("high_46_128Hz", 45.0, 128.01),
)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _parseval_w_audit(w_arr: np.ndarray, fs: float = 256.0) -> Dict[str, Any]:
    w = np.asarray(w_arr, dtype=np.float64)
    _d, p = w.shape
    g = w.T @ w
    alpha = float(np.trace(g) / max(p, 1))
    ae = alpha * np.eye(p, dtype=np.float64)
    e_iso = float(np.linalg.norm(g - ae, "fro") / max(np.linalg.norm(ae, "fro"), 1e-12))
    pr = float(p / (1.0 + e_iso ** 2))
    _u, s, vt = np.linalg.svd(w, full_matrices=False)
    ev = np.maximum(s ** 2, 0.0)
    prob = ev / max(float(ev.sum()), 1e-12)
    erank = float(np.exp(-np.sum(np.where(prob > 1e-12, prob * np.log(np.maximum(prob, 1e-12)), 0.0))))
    vf = np.fft.rfft(vt, axis=-1, norm="ortho")
    pwr = np.abs(vf) ** 2
    if p % 2 == 0:
        pwr[:, 1:-1] *= 2.0
    else:
        pwr[:, 1:] *= 2.0
    wt = (s[:, None] ** 2 * pwr).sum(axis=0)
    np.testing.assert_allclose(wt.sum(), float(np.sum(s ** 2)), rtol=1e-8, atol=1e-10)
    freqs = np.fft.rfftfreq(p, d=1.0 / fs)
    bands = {b: float(wt[(freqs >= f0) & (freqs < f1)].sum() / max(float(wt.sum()), 1e-12)) for b, f0, f1 in FREQ_BANDS}
    return {
        "e_iso": e_iso,
        "pr": pr,
        "erank": erank,
        "cond": float(s[0] / max(s[-1], 1e-12)),
        "energy": float(np.sum(s ** 2)),
        "bands": bands,
    }


def verify_step0_parity(s2_arch: Path, s25_arch: Path) -> Dict[str, Any]:
    from safetensors.torch import load_file

    checks: List[Dict[str, Any]] = []
    all_ok = True
    for seed in SEEDS:
        for arm in ("A0_TS", "A1_CONV"):
            al = arm.lower()
            pref = f"{ARM_PREFIX[arm]}_S{seed}_000000M"
            p2 = s2_arch / f"seed_{seed}" / al / pref / "student.safetensors"
            p25 = s25_arch / f"seed_{seed}" / al / pref / "student.safetensors"
            if not (p2.is_file() and p25.is_file()):
                checks.append({"seed": seed, "arm": arm, "status": "missing", "p2_exists": p2.is_file(), "p25_exists": p25.is_file()})
                all_ok = False
                continue
            sha2 = _sha256(p2)
            sha25 = _sha256(p25)
            max_abs = 0.0
            if sha2 != sha25:
                st2 = load_file(str(p2))
                st25 = load_file(str(p25))
                max_abs = float(max((st2[k].float() - st25[k].float()).abs().max().item() for k in st2))
            ok = (sha2 == sha25) and (max_abs == 0.0)
            if not ok:
                all_ok = False
            checks.append({"seed": seed, "arm": arm, "status": "ok" if ok else "mismatch", "sha_stage2": sha2, "sha_stage2_5": sha25, "max_abs": max_abs})
    return {"all_ok": all_ok, "checks": checks}


def _collect_cell(logs_root: Path, arch_root: Path, arm: str, lr_val: float) -> Dict[str, Any]:
    from safetensors.torch import load_file

    al = arm.lower()
    runs: List[Dict[str, Any]] = []
    for seed in SEEDS:
        res_p = logs_root / f"seed_{seed}" / al / "run_result.json"
        if not res_p.is_file():
            continue
        res = json.loads(res_p.read_text(encoding="utf-8"))
        fj = res.get("fixed_jepa_val") or {}
        pb = fj.get("panel_b_health") or {}
        pref = f"{ARM_PREFIX[arm]}_S{seed}"
        sf0 = arch_root / f"seed_{seed}" / al / f"{pref}_000000M" / "student.safetensors"
        sff = arch_root / f"seed_{seed}" / al / f"{pref}_FINAL" / "student.safetensors"
        w1 = w2 = None
        if sf0.is_file() and sff.is_file():
            st0 = load_file(str(sf0))
            stf = load_file(str(sff))
            kp = [k for k in st0 if k.endswith("stem.proj.weight")][0]
            w0 = st0[kp].float().numpy().astype(np.float64)
            wf = stf[kp].float().numpy().astype(np.float64)
            w1 = _parseval_w_audit(wf)
            w2 = _parseval_w_audit(wf - w0)
        runs.append(
            {
                "seed": seed,
                "status": res.get("status"),
                "val_l1": fj.get("mean_j1_j4_smooth_l1"),
                "health": fj.get("health_gate_passed"),
                "eff_rank": pb.get("repr_eff_rank") or pb.get("effective_rank"),
                "tok_s": res.get("steady_state_tok_s"),
                "w1": w1,
                "w2_dw": w2,
            }
        )
    vals = [r["val_l1"] for r in runs if r["val_l1"] is not None]
    ers = [r["eff_rank"] for r in runs if r["eff_rank"] is not None]
    prs = [r["w1"]["pr"] for r in runs if r["w1"] is not None]
    ser = [r["w1"]["erank"] for r in runs if r["w1"] is not None]
    eis = [r["w1"]["e_iso"] for r in runs if r["w1"] is not None]
    return {
        "arm": arm,
        "lr": lr_val,
        "n_runs": len(runs),
        "val_l1_mean": float(np.mean(vals)) if vals else None,
        "val_l1_std": float(np.std(vals, ddof=1)) if len(vals) >= 2 else None,
        "eff_rank_mean": float(np.mean(ers)) if ers else None,
        "stem_pr_mean": float(np.mean(prs)) if prs else None,
        "stem_erank_mean": float(np.mean(ser)) if ser else None,
        "stem_e_iso_mean": float(np.mean(eis)) if eis else None,
        "runs": runs,
    }


def summarize_2x2x3(s2_logs: Path, s2_arch: Path, s25_logs: Path, s25_arch: Path) -> Tuple[Dict[str, Any], str]:
    cells = {
        "A0_1p5e4": _collect_cell(s2_logs, s2_arch, "A0_TS", 1.5e-4),
        "A0_1e3": _collect_cell(s25_logs, s25_arch, "A0_TS", 1e-3),
        "A1_1p5e4": _collect_cell(s25_logs, s25_arch, "A1_CONV", 1.5e-4),
        "A1_1e3": _collect_cell(s2_logs, s2_arch, "A1_CONV", 1e-3),
    }
    effects: Dict[str, Any] = {}
    if all(cells[k]["val_l1_mean"] is not None for k in cells):
        a0_lo, a0_hi = cells["A0_1p5e4"]["val_l1_mean"], cells["A0_1e3"]["val_l1_mean"]
        a1_lo, a1_hi = cells["A1_1p5e4"]["val_l1_mean"], cells["A1_1e3"]["val_l1_mean"]
        effects["val_l1"] = {
            "arch_at_1p5e4_A1_minus_A0": a1_lo - a0_lo,
            "arch_at_1e3_A1_minus_A0": a1_hi - a0_hi,
            "lr_on_A0_hi_minus_lo": a0_hi - a0_lo,
            "lr_on_A1_hi_minus_lo": a1_hi - a1_lo,
            "interaction_DiD": (a1_hi - a1_lo) - (a0_hi - a0_lo),
        }
    parity = verify_step0_parity(s2_arch, s25_arch)
    payload = {
        "schema": "neobrainbert-5m-stage2-5-2x2x3/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "step0_parity": parity,
        "cells": cells,
        "effects": effects,
    }

    lines = [
        "# Stage 2.5 `2×2×3` LR-Crossed Control Summary (`A0_TS` × `A1_CONV` × `{1.5e-4, 1e-3}`)",
        "",
        f"> **Step-0 Bit-Exact Parity vs Stage 2**: `all_ok={parity['all_ok']}`",
        "> **Isolation**: Stage 2.5 never overwrites Stage 2 or changes preregistered Stage 2 LR/architecture selection.",
        "",
        "| Cell | `n` | `val_L1` mean ± std | `repr_eff_rank` | `stem PR` | `stem erank` | `stem E_iso` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ck in ("A0_1p5e4", "A0_1e3", "A1_1p5e4", "A1_1e3"):
        c = cells[ck]
        vl = "—" if c["val_l1_mean"] is None else f"{c['val_l1_mean']:.5f}" + (f" ± {c['val_l1_std']:.5f}" if c["val_l1_std"] is not None else "")
        er = "—" if c["eff_rank_mean"] is None else f"{c['eff_rank_mean']:.2f}"
        pr = "—" if c["stem_pr_mean"] is None else f"{c['stem_pr_mean']:.2f}"
        sr = "—" if c["stem_erank_mean"] is None else f"{c['stem_erank_mean']:.1f}"
        ei = "—" if c["stem_e_iso_mean"] is None else f"{c['stem_e_iso_mean']:.3f}"
        lines.append(f"| `{ck}` | {c['n_runs']} | {vl} | {er} | {pr} | {sr} | {ei} |")
    if "val_l1" in effects:
        e = effects["val_l1"]
        lines += [
            "",
            "## Main Effects & Interaction (`val_L1`, lower is better)",
            "",
            f"- `Arch @ 1.5e-4 (A1 − A0)`: `{e['arch_at_1p5e4_A1_minus_A0']:+.5f}`",
            f"- `Arch @ 1.0e-3 (A1 − A0)`: `{e['arch_at_1e3_A1_minus_A0']:+.5f}`",
            f"- `LR on A0 (1e-3 − 1.5e-4)`: `{e['lr_on_A0_hi_minus_lo']:+.5f}`",
            f"- `LR on A1 (1e-3 − 1.5e-4)`: `{e['lr_on_A1_hi_minus_lo']:+.5f}`",
            f"- `Arch × LR Interaction (DiD)`: `{e['interaction_DiD']:+.5f}`",
        ]
    return payload, "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-logs", type=Path, default=DEFAULT_S2_LOGS)
    parser.add_argument("--s2-archive", type=Path, default=DEFAULT_S2_ARCH)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCH_ROOT)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--stream-config", default="conf/ablation_5m/stream_frozen_g2499.yaml")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        rep = verify_step0_parity(args.s2_archive, args.archive_root)
        print(json.dumps(rep, indent=2))
        return 0 if rep["all_ok"] else 1

    if args.summarize_only:
        payload, md = summarize_2x2x3(args.s2_logs, args.s2_archive, args.out_root, args.archive_root)
        _write_json_atomic(args.out_root / "stage2_5_2x2x3_summary.json", payload)
        (args.out_root / "STAGE2_5_2X2X3_SUMMARY.md").write_text(md, encoding="utf-8")
        print(md)
        return 0

    cross_lr_path = args.out_root / "cross_lrs.json"
    _write_json_atomic(
        cross_lr_path,
        {
            "preregistered_stage2_untouched": True,
            "purpose": (
                "Stage 2.5 2x2x3 LR-crossed control (A0_TS@1e-3, A1_CONV@1.5e-4); "
                "never overwrites Stage 2 or changes preregistered Stage 2 LR/architecture selection."
            ),
            "locked_lrs": {k: {"status": "locked", "locked_lr": v} for k, v in CROSS_LRS.items()},
        },
    )

    cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "scripts" / "ablation_5m" / "run_stage2_main.py"),
        "--locked-lrs",
        str(cross_lr_path),
        "--arms",
        "A0_TS",
        "A1_CONV",
        "--seeds",
        "42",
        "43",
        "44",
        "--b-target",
        "1000000000",
        "--tokens-per-step",
        "198229.42",
        "--stream-config",
        args.stream_config,
        "--corpus-dir",
        args.corpus_dir,
        "--out-root",
        str(args.out_root),
        "--archive-root",
        str(args.archive_root),
        "--resume",
    ]
    print("[stage2.5] launching:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
    payload, md = summarize_2x2x3(args.s2_logs, args.s2_archive, args.out_root, args.archive_root)
    _write_json_atomic(args.out_root / "stage2_5_2x2x3_summary.json", payload)
    (args.out_root / "STAGE2_5_2X2X3_SUMMARY.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    if rc != 0 or not payload["step0_parity"]["all_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
