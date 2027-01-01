#!/usr/bin/env python3
"""Attribute C5 subject-macro BA differences between protocol_v1 and alignment_v2.

Read-only with respect to evaluation/protocol_v1/ and checkpoints/.
Runs strictly on CPU (torch.set_num_threads(2)) with zero MPS interference.

Stages:
  0. Exact protocol_v1 reproduction (frozen features, p0_1_folds, C=1.0, 3 seeds)
  1. Probe regularization swap (fixed C=1.0 -> inner-CV C in [1e-3..100])
  2a. Split assignment swap (p0_1_folds -> alignment_v2 5-fold, val_frac=0.0)
  2b. Training-size swap (val_frac=0.0 -> val_frac=0.15, inner-CV C)
  2c. Split + val_frac=0.15 with fixed C=1.0 (isolates CV-C variance)
  3. Alignment v2 preprocessing + 940->942 rows + hemisphere rule swap
     (|x|>0.015 anatomical vs odd/even channel name _hemisphere_indices)
"""

from __future__ import annotations

import argparse
import json
import sys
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

from neobert.eeg.data import coords_from_names
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.eval_suite.schema import subject_grouped_kfold_splits
from neobert.eeg.neuroatlas_adapter import (
    NeoBrainBERTNeuroAtlasBackbone,
    _hemisphere_indices,
    _strip_trunk_prefix,
)
from neobert.eeg.probe import fit_sklearn_linear_probe

PROTO_DIR = REPO_ROOT / "evaluation" / "protocol_v1"
C5_WEIGHT = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "C5" / "student.safetensors"
CFG_YAML = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "final_l1" / "model_config.yaml"
COMBOS = [
    ("valid_mean", "mid"),
    ("valid_mean", "last"),
    ("lateralized", "mid"),
    ("lateralized", "last"),
]
RANDOM_ARMS = ("R0_seed42", "R0_seed43", "R0_seed44")


def _subject_macro_ba(y_true: np.ndarray, y_pred: np.ndarray, subjs: Sequence[str]) -> Tuple[float, Dict[str, float]]:
    arr = np.asarray(subjs)
    per_s: Dict[str, float] = {}
    for s in sorted(set(arr.tolist())):
        m = arr == s
        per_s[str(s)] = float(balanced_accuracy_score(y_true[m], y_pred[m]))
    return float(np.mean(list(per_s.values()))), per_s


def _eval_fixed_c_folds(
    feats: np.ndarray,
    y: np.ndarray,
    subjs: Sequence[str],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    *,
    c_val: float = 1.0,
    seed: int = 42,
) -> float:
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    for tr, te in splits:
        sc = StandardScaler()
        x_tr = sc.fit_transform(feats[tr].astype(np.float64))
        x_te = sc.transform(feats[te].astype(np.float64))
        clf = LogisticRegression(penalty="l2", C=c_val, solver="lbfgs", max_iter=5000, random_state=seed)
        clf.fit(x_tr, y[tr])
        oof_pred[te] = clf.predict(x_te)
    assert np.all(oof_pred >= 0)
    ba, _ = _subject_macro_ba(y, oof_pred, subjs)
    return ba


def _eval_inner_cv_folds(
    feats: np.ndarray,
    y: np.ndarray,
    subjs: Sequence[str],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    *,
    seed: int = 42,
) -> Tuple[float, List[float]]:
    oof_pred = np.full(len(y), -1, dtype=np.int64)
    best_cs: List[float] = []
    sub_arr = np.asarray(subjs)
    for f_idx, (tr, te) in enumerate(splits):
        fit = fit_sklearn_linear_probe(
            feats, y, tr, subjects=sub_arr, task="classification", seed=seed + f_idx
        )
        best_cs.append(float(fit["best_c"]))
        oof_pred[te] = fit["pipeline"].predict(feats[te])
    assert np.all(oof_pred >= 0)
    ba, _ = _subject_macro_ba(y, oof_pred, subjs)
    return ba, best_cs


def _load_c5_cpu() -> torch.nn.Module:
    import yaml
    from safetensors.torch import load_file
    from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

    raw = dict(yaml.safe_load(CFG_YAML.read_text(encoding="utf-8")))
    raw.pop("model_type", None)
    for k in ("layer_types", "stem_conv_kernels", "temporal_dilations", "temporal_shifts", "coord_scale"):
        if k in raw and raw[k] is not None:
            raw[k] = tuple(raw[k])
    model = EEGNeoBERT(EEGModelConfig(**raw))
    model.load_state_dict(_strip_trunk_prefix(load_file(str(C5_WEIGHT))), strict=True)
    return model.eval()


def _extract_c5_align_v2(ds) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    model = _load_c5_cpu()
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        model,
        device=torch.device("cpu"),
        layers=("mid", "last"),
        pooling="valid_mean",
        reference_type=ds.reference_type,
        confound_filter="none",
        allow_sparse=False,
        batch_size=8,
    )
    ps, cs, vs = [], [], []
    for i in range(len(ds)):
        p, c, v, _ = adapter._prepare_single(ds.signals_uv[i], ds.channel_names, ds.sfreq, reference_type=ds.reference_type)
        ps.append(p)
        cs.append(c)
        vs.append(v)

    coords_v2 = coords_from_names(ds.channel_names, strict=False, normalize=False, allow_bipolar=True).numpy()
    x_coord = coords_v2[:, 0]
    hemi_x = (
        np.flatnonzero(x_coord < -0.015).tolist(),
        np.flatnonzero(x_coord > 0.015).tolist(),
        np.flatnonzero(np.abs(x_coord) <= 0.015).tolist(),
    )
    hemi_name = _hemisphere_indices(ds.channel_names)

    def _lat_pool(st: torch.Tensor, tv: torch.Tensor, bs: int, times: int, chans: int, h: int, groups):
        g = st.reshape(bs, times, chans, h)
        gv = tv.reshape(bs, times, chans).to(st.dtype)
        parts = []
        for idxs in groups:
            it = torch.as_tensor(idxs, dtype=torch.long)
            gs = g.index_select(2, it)
            gvi = gv.index_select(2, it).unsqueeze(-1)
            parts.append((gs * gvi).sum(dim=(1, 2)) / gvi.sum(dim=(1, 2)).clamp_min(1.0))
        return torch.cat([parts[0], parts[1], parts[0] - parts[1], parts[2]], dim=-1).float().numpy()

    out_lists: Dict[str, List[np.ndarray]] = {
        "valid_mean_mid": [],
        "valid_mean_last": [],
        "lateralized_name_mid": [],
        "lateralized_name_last": [],
        "lateralized_xcoord_mid": [],
        "lateralized_xcoord_last": [],
    }
    h = int(model.config.hidden_size)
    n = len(ds)
    with torch.inference_mode():
        for start in range(0, n, 8):
            end = min(n, start + 8)
            bp = torch.stack(ps[start:end], dim=0)
            bc = torch.stack(cs[start:end], dim=0)
            bv = torch.stack(vs[start:end], dim=0)
            bs, times, chans, _ = bp.shape
            _, toks, tv = adapter._run_trunk_on_window(bp, bc, bv, ds.channel_names)
            t_mid, t_last = toks[..., :h], toks[..., h:]
            vf = tv.to(toks.dtype).unsqueeze(-1)
            den = vf.sum(dim=1).clamp_min(1.0)
            out_lists["valid_mean_mid"].append(((t_mid * vf).sum(dim=1) / den).float().numpy())
            out_lists["valid_mean_last"].append(((t_last * vf).sum(dim=1) / den).float().numpy())
            out_lists["lateralized_name_mid"].append(_lat_pool(t_mid, tv, bs, times, chans, h, hemi_name))
            out_lists["lateralized_name_last"].append(_lat_pool(t_last, tv, bs, times, chans, h, hemi_name))
            out_lists["lateralized_xcoord_mid"].append(_lat_pool(t_mid, tv, bs, times, chans, h, hemi_x))
            out_lists["lateralized_xcoord_last"].append(_lat_pool(t_last, tv, bs, times, chans, h, hemi_x))
            if (end % 240 == 0) or (end == n):
                print(f"  [stage3] extracted C5 alignment_v2 {end}/{n}", flush=True)

    meta = {
        "hemi_xcoord_counts": [len(g) for g in hemi_x],
        "hemi_name_counts": [len(g) for g in hemi_name],
        "hemi_partition_identical": [sorted(a) for a in hemi_x] == [sorted(b) for b in hemi_name],
    }
    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}, meta


def _find_extra_trials(rows_v1: List[dict], ds_v2) -> List[Dict[str, Any]]:
    counts_v1: Dict[Tuple[str, int], int] = {}
    for r in rows_v1:
        key = (f"S{int(r['subject']):03d}", int(r["run"]))
        counts_v1[key] = counts_v1.get(key, 0) + 1
    counts_v2: Dict[Tuple[str, int], int] = {}
    for s, rec in zip(ds_v2.subject_ids, ds_v2.recording_ids):
        run = int(str(rec).split("R")[-1])
        key = (str(s), run)
        counts_v2[key] = counts_v2.get(key, 0) + 1
    diffs = []
    for k in sorted(set(counts_v1) | set(counts_v2)):
        c1, c2 = counts_v1.get(k, 0), counts_v2.get(k, 0)
        if c1 != c2:
            diffs.append({"subject": k[0], "run": k[1], "n_v1": c1, "n_v2": c2, "delta": c2 - c1})
    return diffs


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# C5 Old-vs-New Protocol Attribution (`protocol_v1` vs `alignment_v2`)",
        "",
        f"- **Row count diff**: `protocol_v1 = {payload['n_rows_v1']}` vs `alignment_v2 = {payload['n_rows_v2']}` (per-run diffs: `{payload['extra_trials_by_run']}`).",
        f"- **Hemisphere rule diff**: `{payload.get('hemisphere_meta', 'not_run')}`.",
        "- **Device / Scope**: CPU-only (`torch.set_num_threads(2)`), strictly read-only on `evaluation/protocol_v1/` and `checkpoints/`.",
        "",
        "## C5 Subject-Macro BA Waterfall (%)",
        "",
        "| Readout / Tap | `p0_1` Reported | S0 Repro (C=1, 3-seed) | S1 Inner-CV C (same split) | S2a New Split (`val=0`, CV-C) | S2b New Split (`val=0.15`, CV-C) | S2c New Split (`val=0.15`, C=1) | S3 v2 Feats (name hemi) | S3 v2 Feats (x-coord hemi) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pool, tap in COMBOS:
        key = f"{pool}_{tap}"
        st = payload["stages"]
        rep = payload["protocol_v1_reported"][key]["c5"] * 100.0
        s0 = st["stage0_exact_v1_repro"][key]["c5"] * 100.0
        s1 = st["stage1_inner_cv_same_split"][key]["c5"] * 100.0
        s2a = st["stage2a_new_split_val0_cv"][key]["c5"] * 100.0
        s2b = st["stage2b_new_split_val15_cv"][key]["c5"] * 100.0
        s2c = st["stage2c_new_split_val15_fixed_c1"][key]["c5"] * 100.0
        s3n = f"{st['stage3_v2_features'][key]['c5']*100.0:.2f}" if "stage3_v2_features" in st else "—"
        s3x = (
            f"{st['stage3_v2_features_xcoord'][key]['c5']*100.0:.2f}"
            if "stage3_v2_features_xcoord" in st and key in st["stage3_v2_features_xcoord"]
            else "—"
        )
        lines.append(
            f"| `{key}` | {rep:.2f} | {s0:.2f} | {s1:.2f} | {s2a:.2f} | {s2b:.2f} | {s2c:.2f} | {s3n} | {s3x} |"
        )
    lines.extend([
        "",
        "## Matched 3-Seed Random-Init Waterfall (`protocol_v1` Features, %)",
        "",
        "| Readout / Tap | `p0_1` Reported | S0 Repro | S1 Inner-CV C | S2a New Split (`val=0`) | S2b New Split (`val=0.15`) | S2c (`val=0.15`, C=1) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for pool, tap in COMBOS:
        key = f"{pool}_{tap}"
        st = payload["stages"]
        lines.append(
            f"| `{key}` | {payload['protocol_v1_reported'][key]['random']*100.0:.2f} | "
            f"{st['stage0_exact_v1_repro'][key]['random']*100.0:.2f} | "
            f"{st['stage1_inner_cv_same_split'][key]['random']*100.0:.2f} | "
            f"{st['stage2a_new_split_val0_cv'][key]['random']*100.0:.2f} | "
            f"{st['stage2b_new_split_val15_cv'][key]['random']*100.0:.2f} | "
            f"{st['stage2c_new_split_val15_fixed_c1'][key]['random']*100.0:.2f} |"
        )
    lines.extend(["", "## Stage-by-Stage ΔBA Decomposition for C5 (pp)", ""])
    for pool, tap in COMBOS:
        key = f"{pool}_{tap}"
        st = payload["stages"]
        d_cv = (st["stage1_inner_cv_same_split"][key]["c5"] - st["stage0_exact_v1_repro"][key]["c5"]) * 100.0
        d_sp = (st["stage2a_new_split_val0_cv"][key]["c5"] - st["stage1_inner_cv_same_split"][key]["c5"]) * 100.0
        d_vf = (st["stage2b_new_split_val15_cv"][key]["c5"] - st["stage2a_new_split_val0_cv"][key]["c5"]) * 100.0
        msg = f"- `{key}`: reg_CV={d_cv:+.2f} pp, fold_assign={d_sp:+.2f} pp, val_frac_0.15={d_vf:+.2f} pp"
        if "stage3_v2_features" in st:
            d_pp = (st["stage3_v2_features"][key]["c5"] - st["stage2b_new_split_val15_cv"][key]["c5"]) * 100.0
            msg += f", preproc_942_hemi={d_pp:+.2f} pp"
        lines.append(msg)
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-stage3-forward", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "evaluation" / "alignment_v2" / "reports" / "c5_protocol_attribution.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "evaluation" / "alignment_v2" / "reports" / "C5_PROTOCOL_ATTRIBUTION.md",
    )
    args = parser.parse_args()

    torch.set_num_threads(2)
    rows = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    folds_raw = json.loads((PROTO_DIR / "splits" / "p0_1_folds.json").read_text(encoding="utf-8"))
    res_v1 = json.loads((PROTO_DIR / "reports" / "p0_1_results.json").read_text(encoding="utf-8"))
    y_v1 = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    subj_v1 = [f"S{int(r['subject']):03d}" for r in rows]

    reported: Dict[str, Dict[str, float]] = {}
    for c in res_v1["comparisons"]:
        m = c["metrics"]["balanced_accuracy"]
        reported[f"{c['pooling']}_{c['tap']}"] = {
            "c5": float(m["c5_estimate"]),
            "random": float(m["random_estimate"]),
        }

    # Preload frozen features
    feats_v1: Dict[str, Dict[str, np.ndarray]] = {}
    for arm in ("C5",) + RANDOM_ARMS:
        feats_v1[arm] = {}
        for pool, tap in COMBOS:
            key = f"{pool}_{tap}"
            feats_v1[arm][key] = np.load(PROTO_DIR / "features" / f"{arm}_{key}.npy")

    # Splits
    p0_splits_by_seed = {
        s: [
            (np.asarray(f["train_row_indices"], dtype=np.int64), np.asarray(f["test_row_indices"], dtype=np.int64))
            for f in folds_raw["folds_by_readout_seed"][str(s)]["folds"]
        ]
        for s in (42, 43, 44)
    }
    sp_v2_val0 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subj_v1, n_folds=5, seed=42, val_frac=0.0)]
    sp_v2_val15 = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(subj_v1, n_folds=5, seed=42, val_frac=0.15)]

    stages: Dict[str, Any] = {
        "stage0_exact_v1_repro": {},
        "stage1_inner_cv_same_split": {},
        "stage2a_new_split_val0_cv": {},
        "stage2b_new_split_val15_cv": {},
        "stage2c_new_split_val15_fixed_c1": {},
    }

    for pool, tap in COMBOS:
        key = f"{pool}_{tap}"
        # Stage 0: exact protocol_v1 reproduction
        c5_s0 = float(np.mean([_eval_fixed_c_folds(feats_v1["C5"][key], y_v1, subj_v1, p0_splits_by_seed[s], c_val=1.0, seed=s) for s in (42, 43, 44)]))
        rnd_s0 = float(np.mean([
            np.mean([_eval_fixed_c_folds(feats_v1[ra][key], y_v1, subj_v1, p0_splits_by_seed[s], c_val=1.0, seed=s) for s in (42, 43, 44)])
            for ra in RANDOM_ARMS
        ]))
        stages["stage0_exact_v1_repro"][key] = {"c5": c5_s0, "random": rnd_s0}
        diff_rep = abs(c5_s0 - reported[key]["c5"]) * 100.0
        assert diff_rep <= 0.10, f"Stage 0 failed to reproduce protocol_v1 {key}: {c5_s0:.4f} vs {reported[key]['c5']:.4f}"

        # Stage 1: inner-CV C on exact p0_1_folds (seed=42)
        c5_s1, cs1 = _eval_inner_cv_folds(feats_v1["C5"][key], y_v1, subj_v1, p0_splits_by_seed[42], seed=42)
        rnd_s1 = float(np.mean([_eval_inner_cv_folds(feats_v1[ra][key], y_v1, subj_v1, p0_splits_by_seed[42], seed=42 + i)[0] for i, ra in enumerate(RANDOM_ARMS)]))
        stages["stage1_inner_cv_same_split"][key] = {"c5": c5_s1, "random": rnd_s1, "c5_best_cs": cs1}

        # Stage 2a: alignment_v2 split (val_frac=0.0) + inner-CV C
        c5_s2a, cs2a = _eval_inner_cv_folds(feats_v1["C5"][key], y_v1, subj_v1, sp_v2_val0, seed=42)
        rnd_s2a = float(np.mean([_eval_inner_cv_folds(feats_v1[ra][key], y_v1, subj_v1, sp_v2_val0, seed=42 + i)[0] for i, ra in enumerate(RANDOM_ARMS)]))
        stages["stage2a_new_split_val0_cv"][key] = {"c5": c5_s2a, "random": rnd_s2a, "c5_best_cs": cs2a}

        # Stage 2b: alignment_v2 split (val_frac=0.15) + inner-CV C
        c5_s2b, cs2b = _eval_inner_cv_folds(feats_v1["C5"][key], y_v1, subj_v1, sp_v2_val15, seed=42)
        rnd_s2b = float(np.mean([_eval_inner_cv_folds(feats_v1[ra][key], y_v1, subj_v1, sp_v2_val15, seed=42 + i)[0] for i, ra in enumerate(RANDOM_ARMS)]))
        stages["stage2b_new_split_val15_cv"][key] = {"c5": c5_s2b, "random": rnd_s2b, "c5_best_cs": cs2b}

        # Stage 2c: alignment_v2 split (val_frac=0.15) + fixed C=1.0
        c5_s2c = _eval_fixed_c_folds(feats_v1["C5"][key], y_v1, subj_v1, sp_v2_val15, c_val=1.0, seed=42)
        rnd_s2c = float(np.mean([_eval_fixed_c_folds(feats_v1[ra][key], y_v1, subj_v1, sp_v2_val15, c_val=1.0, seed=42 + i) for i, ra in enumerate(RANDOM_ARMS)]))
        stages["stage2c_new_split_val15_fixed_c1"][key] = {"c5": c5_s2c, "random": rnd_s2c}

        print(
            f"[attr] {key:18s} | rep={reported[key]['c5']*100:5.2f} s0={c5_s0*100:5.2f} "
            f"s1={c5_s1*100:5.2f} s2a={c5_s2a*100:5.2f} s2b={c5_s2b*100:5.2f} s2c={c5_s2c*100:5.2f}",
            flush=True,
        )

    ds_v2 = load_eegmmidb(subset="legacy_21_dev", task="mi", download=False)
    extra_trials = _find_extra_trials(rows, ds_v2)
    print(f"[attr] row count v1={len(rows)} vs v2={len(ds_v2)} diffs={extra_trials}", flush=True)

    hemi_meta = None
    if not args.skip_stage3_forward:
        f_v2, hemi_meta = _extract_c5_align_v2(ds_v2)
        sp_v2_full = [(sp.train_idx, sp.test_idx) for sp in subject_grouped_kfold_splits(ds_v2.subject_ids, n_folds=5, seed=42, val_frac=0.15)]
        stages["stage3_v2_features"] = {}
        stages["stage3_v2_features_xcoord"] = {}
        for pool, tap in COMBOS:
            key = f"{pool}_{tap}"
            fk = f"valid_mean_{tap}" if pool == "valid_mean" else f"lateralized_name_{tap}"
            ba_n, cs_n = _eval_inner_cv_folds(f_v2[fk], ds_v2.labels, ds_v2.subject_ids, sp_v2_full, seed=42)
            stages["stage3_v2_features"][key] = {"c5": ba_n, "c5_best_cs": cs_n}
            if pool == "lateralized":
                fxk = f"lateralized_xcoord_{tap}"
                ba_x, cs_x = _eval_inner_cv_folds(f_v2[fxk], ds_v2.labels, ds_v2.subject_ids, sp_v2_full, seed=42)
                stages["stage3_v2_features_xcoord"][key] = {"c5": ba_x, "c5_best_cs": cs_x}
            print(f"[stage3] {key:18s} | v2_name={ba_n*100:5.2f}%" + (f" v2_xcoord={ba_x*100:5.2f}%" if pool == "lateralized" else ""), flush=True)

    payload = {
        "schema": "neobrainbert-c5-protocol-attribution/1",
        "n_rows_v1": len(rows),
        "n_rows_v2": len(ds_v2),
        "extra_trials_by_run": extra_trials,
        "hemisphere_meta": hemi_meta,
        "protocol_v1_reported": reported,
        "stages": stages,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[attr] saved {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
