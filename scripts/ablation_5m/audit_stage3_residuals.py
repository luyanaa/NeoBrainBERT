#!/usr/bin/env python3
"""Close Stage 3 residual discrepancies:
1. Exact element-wise & CV-tie audit of lateralized_mid/last (V1 vs V2 paths).
2. Exact 940 vs 942 CV reconciliation (decomposing S034 vs other 20 subjects,
   fixed C=1.0, fixed inner-CV C, and fixed inner subject folds).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.schema import subject_grouped_kfold_splits
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone, _hemisphere_indices
from neobert.eeg.probe import fit_sklearn_linear_probe
from scripts.ablation_5m.audit_stage3_v1_v2 import (
    PROTO_DIR,
    _align_trials,
    _extract_features,
    _load_c5_model,
    _load_configs,
    _prepare_v2_arrays,
)

OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "stage3_residuals.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "STAGE3_RESIDUALS.md"


def _per_subj_ba(y_true: np.ndarray, y_pred: np.ndarray, subjs: Sequence[str]) -> Dict[str, float]:
    arr = np.asarray(subjs)
    return {str(s): float(balanced_accuracy_score(y_true[arr == s], y_pred[arr == s])) for s in sorted(set(arr.tolist()))}


def _eval_fixed_cs(
    feats: np.ndarray,
    y: np.ndarray,
    subjs: Sequence[str],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    cs_per_fold: Sequence[float],
    seed: int = 42,
) -> Tuple[float, Dict[str, float]]:
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    for (tr, te), c_val in zip(splits, cs_per_fold):
        sc = StandardScaler()
        x_tr = sc.fit_transform(feats[tr].astype(np.float64))
        x_te = sc.transform(feats[te].astype(np.float64))
        clf = LogisticRegression(penalty="l2", C=float(c_val), solver="lbfgs", max_iter=5000, random_state=seed)
        clf.fit(x_tr, y[tr])
        oof_pred[te] = clf.predict(x_te)
    sba = _per_subj_ba(y, oof_pred, subjs)
    return float(np.mean(list(sba.values()))), sba


def _eval_inner_cv(
    feats: np.ndarray,
    y: np.ndarray,
    subjs: Sequence[str],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Tuple[float, List[float], Dict[str, float]]:
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    best_cs: List[float] = []
    sub_arr = np.asarray(subjs)
    for f_idx, (tr, te) in enumerate(splits):
        fit = fit_sklearn_linear_probe(
            feats, y, tr, subjects=sub_arr, task="classification",
            c_grid=(0.001, 0.01, 0.1, 1.0, 10.0, 100.0), inner_folds=4, max_iter=5000, seed=seed + f_idx,
        )
        best_cs.append(float(fit["best_c"]))
        oof_pred[te] = fit["pipeline"].predict(feats[te])
    sba = _per_subj_ba(y, oof_pred, subjs)
    return float(np.mean(list(sba.values()))), best_cs, sba


def main() -> int:
    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    model = _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))

    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    ds_v2 = load_eegmmidb(subset="legacy_21_dev", task="mi", preprocess_mode="raw_epoch", download=False)
    v1_to_v2, unmatched_v2 = _align_trials(rows_v1, ds_v2)
    ch_names = list(ds_v2.channel_names)
    left_n, right_n, mid_n = _hemisphere_indices(ch_names)

    v1_patches = np.load(PROTO_DIR / "data" / "p0_1" / "patches.npy").astype(np.float32)
    v1_coords = np.load(PROTO_DIR / "data" / "p0_1" / "coords.npy").astype(np.float32)
    v1_valid = np.ones((len(rows_v1), 8, 64), dtype=bool)
    y_940 = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs_940 = [f"S{int(r['subject']):03d}" for r in rows_v1]
    sp_940 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subjs_940, n_folds=5, seed=42, val_frac=0.15)]
    sp_942 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(ds_v2.subject_ids, n_folds=5, seed=42, val_frac=0.15)]

    adapter = NeoBrainBERTNeuroAtlasBackbone(
        model, device=dev, layers=("mid", "last"), pooling="valid_mean",
        reference_type=ds_v2.reference_type, confound_filter="none", allow_sparse=True, batch_size=8,
    )
    v2_p942, v2_c942, v2_v942 = _prepare_v2_arrays(adapter, ds_v2, list(range(len(ds_v2))))
    v2_p940, v2_c940, v2_v940 = v2_p942[v1_to_v2], v2_c942[v1_to_v2], v2_v942[v1_to_v2]

    # 1. Exact lateralized feature reconciliation (V1 vs V2 pooling paths)
    lat_res: Dict[str, Any] = {
        "hemisphere_counts": {"left": len(left_n), "right": len(right_n), "mid": len(mid_n)},
        "ordering": "[L_mean, R_mean, L_mean - R_mean, M_mean]",
        "pairs": {},
    }
    for tag, pp, cc, vv in (("v1_input", v1_patches, v1_coords, v1_valid), ("v2_input", v2_p940, v2_c940, v2_v940)):
        f1, _ = _extract_features(model, pp, cc, vv, ch_names, mode="v1", device=dev, batch_size=8)
        f2, _ = _extract_features(model, pp, cc, vv, ch_names, mode="v2", device=dev, batch_size=8)
        pair_out: Dict[str, Any] = {}
        for key in ("lateralized_mid", "lateralized_last"):
            a, b = f1[key], f2[key]
            diff = np.abs(a - b)
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            ba1, cs1, _ = _eval_inner_cv(a, y_940, subjs_940, sp_940)
            ba2, cs2, _ = _eval_inner_cv(b, y_940, subjs_940, sp_940)
            ba2_cs1, _ = _eval_fixed_cs(b, y_940, subjs_940, sp_940, cs1)
            ba1_r5, _, _ = _eval_inner_cv(np.round(a, 5), y_940, subjs_940, sp_940)
            ba2_r5, _, _ = _eval_inner_cv(np.round(b, 5), y_940, subjs_940, sp_940)
            ba1_c1, _ = _eval_fixed_cs(a, y_940, subjs_940, sp_940, [1.0] * 5)
            ba2_c1, _ = _eval_fixed_cs(b, y_940, subjs_940, sp_940, [1.0] * 5)
            pair_out[key] = {
                "max_abs": float(diff.max()),
                "rel_l2": float(np.linalg.norm(a - b) / (na + 1e-12)),
                "cosine": float(np.dot(a.ravel(), b.ravel()) / (na * nb)),
                "innercv_ba_v1": ba1, "innercv_cs_v1": cs1,
                "innercv_ba_v2": ba2, "innercv_cs_v2": cs2,
                "innercv_diff_pp": float((ba2 - ba1) * 100.0),
                "v2_with_v1_best_cs_ba": ba2_cs1,
                "v2_with_v1_best_cs_diff_pp": float((ba2_cs1 - ba1) * 100.0),
                "rounded_1e5_ba_v1": ba1_r5, "rounded_1e5_ba_v2": ba2_r5,
                "rounded_1e5_diff_pp": float((ba2_r5 - ba1_r5) * 100.0),
                "fixed_c1_ba_v1": ba1_c1, "fixed_c1_ba_v2": ba2_c1,
                "fixed_c1_diff_pp": float((ba2_c1 - ba1_c1) * 100.0),
            }
            print(
                f"[lat] {tag} {key:16s} | max_abs={diff.max():.3e} | "
                f"CV v1={ba1*100:.2f}% {cs1} vs v2={ba2*100:.2f}% {cs2} | "
                f"v2@cs1={ba2_cs1*100:.2f}% | round5 diff={(ba2_r5-ba1_r5)*100:+.2f}pp | C=1 diff={(ba2_c1-ba1_c1)*100:+.2f}pp",
                flush=True,
            )
        lat_res["pairs"][tag] = pair_out

    # 2. Exact 940 vs 942 reconciliation on V2 input + V2 path
    f942, _ = _extract_features(model, v2_p942, v2_c942, v2_v942, ch_names, mode="v2", device=dev, batch_size=8)
    f940_sub = {k: v[v1_to_v2] for k, v in f942.items()}
    bridge_res: Dict[str, Any] = {
        "unmatched_v2_trials": unmatched_v2,
        "outer_subject_folds_identical": all(
            sorted({subjs_940[i] for i in a[1]}) == sorted({ds_v2.subject_ids[i] for i in b[1]})
            for a, b in zip(sp_940, sp_942)
        ),
        "readouts": {},
    }
    for key in ("valid_mean_mid", "valid_mean_last", "lateralized_mid", "lateralized_last"):
        ba940, cs940, sba940 = _eval_inner_cv(f940_sub[key], y_940, subjs_940, sp_940)
        ba942, cs942, sba942 = _eval_inner_cv(f942[key], ds_v2.labels, ds_v2.subject_ids, sp_942)
        ba942_cs940, sba942_cs940 = _eval_fixed_cs(f942[key], ds_v2.labels, ds_v2.subject_ids, sp_942, cs940)
        ba940_c1, sba940_c1 = _eval_fixed_cs(f940_sub[key], y_940, subjs_940, sp_940, [1.0] * 5)
        ba942_c1, sba942_c1 = _eval_fixed_cs(f942[key], ds_v2.labels, ds_v2.subject_ids, sp_942, [1.0] * 5)

        other_subjs = [s for s in sorted(sba940) if s != "S034"]
        delta_s034_cv = (sba942["S034"] - sba940["S034"]) * 100.0
        delta_other_cv = float(np.mean([sba942[s] - sba940[s] for s in other_subjs])) * 100.0
        delta_s034_c1 = (sba942_c1["S034"] - sba940_c1["S034"]) * 100.0
        delta_other_c1 = float(np.mean([sba942_c1[s] - sba940_c1[s] for s in other_subjs])) * 100.0
        bridge_res["readouts"][key] = {
            "cv_940": ba940, "cs_940": cs940, "cv_942": ba942, "cs_942": cs942,
            "cv_diff_pp": float((ba942 - ba940) * 100.0),
            "cv_942_with_cs940": ba942_cs940, "cv_942_with_cs940_diff_pp": float((ba942_cs940 - ba940) * 100.0),
            "cv_s034_diff_pp": delta_s034_cv, "cv_other20_mean_diff_pp": delta_other_cv,
            "c1_940": ba940_c1, "c1_942": ba942_c1, "c1_diff_pp": float((ba942_c1 - ba940_c1) * 100.0),
            "c1_s034_diff_pp": delta_s034_c1, "c1_other20_mean_diff_pp": delta_other_c1,
        }
        print(
            f"[940->942] {key:16s} | CV {ba940*100:.2f}% {cs940} -> {ba942*100:.2f}% {cs942} "
            f"(S034={delta_s034_cv:+.2f}pp, other20={delta_other_cv:+.2f}pp) | "
            f"942@cs940={ba942_cs940*100:.2f}% | C=1 {ba940_c1*100:.2f}%->{ba942_c1*100:.2f}% "
            f"(S034={delta_s034_c1:+.2f}pp, other20={delta_other_c1:+.2f}pp)",
            flush=True,
        )

    payload = {
        "schema": "neobrainbert-stage3-residuals/1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "lateralized_reconciliation": lat_res,
        "bridge_940_to_942": bridge_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Stage 3 Residual Reconciliation (`lateralized` & `940 → 942` CV)",
        "",
        "## 1. `lateralized_mid` / `lateralized_last` (V1 vs V2 Pooling Paths, 940 Shared Trials)",
        "",
        "| Input | Readout | Feature `max_abs` | Inner-CV V1 (`best_cs`) | Inner-CV V2 (`best_cs`) | Diff (pp) | V2 @ V1 `best_cs` | Rounded `1e-5` Diff | Fixed `C=1` Diff |",
        "|---|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for tag, po in lat_res["pairs"].items():
        for k, d in po.items():
            lines.append(
                f"| `{tag}` | `{k}` | {d['max_abs']:.2e} | {d['innercv_ba_v1']*100:.2f}% `{d['innercv_cs_v1']}` | "
                f"{d['innercv_ba_v2']*100:.2f}% `{d['innercv_cs_v2']}` | {d['innercv_diff_pp']:+.2f} | "
                f"{d['v2_with_v1_best_cs_ba']*100:.2f}% | {d['rounded_1e5_diff_pp']:+.2f} | {d['fixed_c1_diff_pp']:+.2f} |"
            )
    lines.extend([
        "",
        "## 2. `940 → 942` Extra Two `S034` Trials (Outer Subject Folds Identical = " + str(bridge_res["outer_subject_folds_identical"]) + ")",
        "",
        "| Readout | CV 940 (`best_cs`) | CV 942 (`best_cs`) | CV Diff | `942 @ cs940` | `S034` Δ (CV) | Other-20 Δ (CV) | `C=1` 940→942 | `S034` Δ (`C=1`) | Other-20 Δ (`C=1`) |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for k, d in bridge_res["readouts"].items():
        lines.append(
            f"| `{k}` | {d['cv_940']*100:.2f}% `{d['cs_940']}` | {d['cv_942']*100:.2f}% `{d['cs_942']}` | "
            f"{d['cv_diff_pp']:+.2f} pp | {d['cv_942_with_cs940']*100:.2f}% | {d['cv_s034_diff_pp']:+.2f} pp | "
            f"{d['cv_other20_mean_diff_pp']:+.2f} pp | {d['c1_940']*100:.2f}%→{d['c1_942']*100:.2f}% | "
            f"{d['c1_s034_diff_pp']:+.2f} pp | {d['c1_other20_mean_diff_pp']:+.2f} pp |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[residuals] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
