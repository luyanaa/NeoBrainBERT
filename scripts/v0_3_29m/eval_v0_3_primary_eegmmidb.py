#!/usr/bin/env python3
"""Locked primary EEGMMIDB (84-subject, 5-fold) evaluator for NeoBrainBERT-29M v0.3.

Strictly implements ``conf/v0_3_29m/architecture_scout.yaml``:
  - Split manifest: ``evaluation/ablation_5m_v1/eegmmidb_splits_v1.json``
    verifying BOTH ``file_sha256`` and ``locked_eval_5folds`` ``split_sha256``
    (``assignment_sha256``), plus 0-overlap disjointness against ``legacy_dev``.
  - Primary protocol: ``native_p2`` (continuous recording 0.5-45 Hz + 50/60 Hz notch,
    256 Hz, average ref, 15s native QC window, ``confound_filter=none``),
    ``epoch_seconds=4.0``, runs (4, 8, 12), MI classes T1 vs T2.
  - Readout: ``component=student`` (plus optional ``--include-ema``), ``tap=final_norm``
    (``layers=("last",)``), ``pooling=valid_mean``, frozen L2 ``LogisticRegression``
    with 4-fold inner subject-grouped CV over ``C in [0.001, 0.01, 0.1, 1, 10, 100]``,
    ``seed=42``.
  - Inference: paired-subject bootstrap (10,000 draws, ``seed=20261225``, 95% CI),
    paired sign-flip test (permutation for N > 21, exact for N <= 21), and Holm
    step-down FWER correction over ``[A1-A0, A2-A0]`` (``practical_margin_pp=1.0``).
  - Never downloads data silently or alters the locked 84-subject pool; fails loudly
    with exact missing subject IDs if any EDFs are absent locally.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.eval_suite.datasets.eegmmidb import _find_local_edf
from neobert.eeg.eval_suite.stats import (
    bonferroni_equivalence_ci,
    holm_adjust,
    paired_subject_bootstrap,
)
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone, load_l1_trunk
from neobert.eeg.preprocess import preprocess_native_recording, slice_native_epoch

DEFAULT_PLAN = REPO_ROOT / "conf" / "v0_3_29m" / "architecture_scout.yaml"
DEFAULT_OUT_PREFIX = REPO_ROOT / "evaluation" / "v0_3_arch_scout" / "primary_eegmmidb_locked84"
DEFAULT_SEARCH_DIRS = (
    REPO_ROOT / "evaluation" / "protocol_v1" / "data" / "eegmmidb_raw",
    REPO_ROOT / "evaluation" / "alignment_v2" / "data" / "eegmmidb_raw",
)
RUNS_MI = (4, 8, 12)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_obj(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(arg)


def _disable_sparse_on_mps(model: torch.nn.Module, dev: torch.device) -> torch.nn.Module:
    if dev.type != "mps":
        return model
    for m in model.modules():
        for attr in ("sparse_frames", "sparse_spatial_frames", "sparse_temporal_frames", "sparse_stem"):
            if hasattr(m, attr):
                setattr(m, attr, False)
    return model


def load_and_verify_locked_split(plan: Mapping[str, Any], *, repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify split file SHA-256, canonical assignment SHA-256, and strict 84/21 disjointness."""
    split_cfg = plan["evaluation"]["split"]
    split_path = Path(split_cfg["file"])
    if not split_path.is_absolute():
        split_path = repo_root / split_path
    if not split_path.is_file():
        raise FileNotFoundError(f"locked split manifest missing: {split_path}")
    file_sha = _sha256_file(split_path)
    if file_sha != split_cfg["file_sha256"]:
        raise ValueError(
            f"split file SHA-256 mismatch for {split_path}: "
            f"got {file_sha}, expected {split_cfg['file_sha256']}"
        )
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    fold_key = str(split_cfg["fold_key"])
    folds = payload[fold_key]
    assignment_sha = _sha256_obj(
        {
            "legacy_dev": payload["legacy_dev"],
            "locked_eval_pool": payload["locked_eval_pool"],
            "locked_eval_5folds": folds,
        }
    )
    if assignment_sha != split_cfg["assignment_sha256"] or payload.get("split_sha256") != assignment_sha:
        raise ValueError(
            f"split assignment SHA-256 mismatch: computed={assignment_sha}, "
            f"file_field={payload.get('split_sha256')}, plan={split_cfg['assignment_sha256']}"
        )
    legacy = set(int(s) for s in payload["legacy_dev"])
    pool = set(int(s) for s in payload["locked_eval_pool"])
    if legacy & pool:
        raise ValueError(f"legacy_dev and locked_eval_pool overlap: {sorted(legacy & pool)}")
    seen: List[int] = []
    for fk in sorted(folds.keys()):
        seen.extend(int(s) for s in folds[fk])
    if len(seen) != len(set(seen)):
        raise ValueError("duplicate subject detected across locked_eval_5folds")
    if set(seen) != pool or len(pool) != 84 or len(folds) != int(plan["evaluation"]["primary"]["folds"]):
        raise ValueError(
            f"locked fold union mismatch: union={len(set(seen))}, pool={len(pool)}, n_folds={len(folds)}"
        )
    return {
        "path": str(split_path),
        "file_sha256": file_sha,
        "assignment_sha256": assignment_sha,
        "legacy_dev": sorted(legacy),
        "locked_eval_pool": sorted(pool),
        "folds": {fk: [int(s) for s in folds[fk]] for fk in sorted(folds.keys())},
    }


def check_local_locked_edfs(
    subjects: Sequence[int],
    search_dirs: Sequence[Path],
) -> Tuple[Dict[Tuple[int, int], Path], List[str]]:
    found: Dict[Tuple[int, int], Path] = {}
    missing: List[str] = []
    for subj in subjects:
        for run in RUNS_MI:
            hit: Optional[Path] = None
            for root in search_dirs:
                if root.is_dir():
                    hit = _find_local_edf(root, int(subj), int(run))
                    if hit is not None:
                        break
            if hit is not None:
                found[(int(subj), int(run))] = hit
            else:
                missing.append(f"S{int(subj):03d}R{int(run):02d}")
    return found, missing


def load_native_p2_locked_dataset(
    subjects: Sequence[int],
    edf_map: Mapping[Tuple[int, int], Path],
    *,
    epoch_seconds: float = 4.0,
) -> Dict[str, Any]:
    """Load exact native_p2 MI epochs for the locked subjects (no silent fallback)."""
    import mne

    signals: List[np.ndarray] = []
    ch_valids: List[np.ndarray] = []
    rms_feats: List[np.ndarray] = []
    labels: List[int] = []
    subj_ids: List[str] = []
    ch_names: Optional[List[str]] = None
    sfreq_ref: Optional[float] = None
    skipped_runs: List[str] = []

    for subj in subjects:
        for run in RUNS_MI:
            edf = edf_map[(int(subj), int(run))]
            raw = mne.io.read_raw_edf(str(edf), preload=True, verbose=False)
            mne.datasets.eegbci.standardize(raw)
            raw.pick("eeg")
            sfreq = float(raw.info["sfreq"])
            if sfreq < 159.0:
                skipped_runs.append(f"S{subj:03d}R{run:02d}:sfreq={sfreq}")
                continue
            if ch_names is None:
                ch_names = list(raw.ch_names)
                sfreq_ref = sfreq
            elif list(raw.ch_names) != ch_names or abs(sfreq - sfreq_ref) > 1e-3:
                skipped_runs.append(f"S{subj:03d}R{run:02d}:layout_or_sfreq_mismatch")
                continue

            data_uv = (raw.get_data() * 1e6).astype(np.float32)
            native_qc = preprocess_native_recording(
                data_uv,
                sfreq=sfreq,
                reference_type="average",
                target_sfreq=256.0,
                bandpass=(0.5, 45.0),
                notch_freqs=(50.0, 60.0),
                window_seconds=15.0,
                allow_sparse=False,
            )
            ep_len = int(round(float(epoch_seconds) * sfreq))
            events, event_id = mne.events_from_annotations(raw, verbose=False)
            t1_id = event_id.get("T1")
            t2_id = event_id.get("T2")
            if t1_id is None or t2_id is None:
                skipped_runs.append(f"S{subj:03d}R{run:02d}:missing_T1_T2")
                continue
            for ev in events:
                code = int(ev[2])
                if code == t1_id:
                    y = 0
                elif code == t2_id:
                    y = 1
                else:
                    continue
                onset = int(ev[0])
                if onset + ep_len > data_uv.shape[-1]:
                    continue
                ep, cv, rf = slice_native_epoch(native_qc, sfreq, onset, ep_len, drop_initial_sec=0.0)
                signals.append(ep)
                ch_valids.append(cv)
                rms_feats.append(rf)
                labels.append(y)
                subj_ids.append(f"S{int(subj):03d}")

    if not signals or ch_names is None:
        raise RuntimeError("no native_p2 epochs extracted from locked EEGMMIDB EDFs")
    return {
        "signals_uv": np.stack(signals, axis=0),
        "channel_valid": np.stack(ch_valids, axis=0),
        "rms_feat": np.stack(rms_feats, axis=0),
        "channel_names": ch_names,
        "labels": np.asarray(labels, dtype=np.int64),
        "subject_ids": subj_ids,
        "skipped_runs": skipped_runs,
    }


@torch.no_grad()
def extract_final_norm_valid_mean(
    bundle_dir: Path,
    dataset: Mapping[str, Any],
    *,
    component: str,
    batch_size: int,
    dev: torch.device,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract (N, H) ``final_norm`` ``valid_mean`` pooled features for one bundle."""
    trunk, _, meta = load_l1_trunk(bundle_dir, component=component, device=dev)
    trunk = _disable_sparse_on_mps(trunk, dev).eval()
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        trunk,
        device=dev,
        layers=("last",),
        pooling="valid_mean",
        reference_type="average",
        confound_filter="none",
        window_mode="native",
        append_log_rms=False,
        allow_sparse=(dev.type != "mps"),
        batch_size=batch_size,
    )
    sigs = dataset["signals_uv"]
    cvs = dataset["channel_valid"]
    rfs = dataset["rms_feat"]
    ch_names = dataset["channel_names"]
    patches_l, coords_l, valid_l = [], [], []
    for i in range(sigs.shape[0]):
        p, c, v, _ = adapter._prepare_precomputed_v2_1(sigs[i], cvs[i], rfs[i], ch_names)
        patches_l.append(p)
        coords_l.append(c)
        valid_l.append(v)

    feats_chunks: List[np.ndarray] = []
    for start in range(0, len(patches_l), batch_size):
        end = min(len(patches_l), start + batch_size)
        pb = torch.stack(patches_l[start:end], dim=0).to(dev)
        cb = torch.stack(coords_l[start:end], dim=0).to(dev)
        vb = torch.stack(valid_l[start:end], dim=0).to(dev)
        out = adapter._forward_batch(pb, cb, vb, ch_names)
        feats_chunks.append(out.detach().cpu().float().numpy())
    feats = np.concatenate(feats_chunks, axis=0)
    del trunk, adapter
    gc.collect()
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return feats, meta


def eval_frozen_linear_locked_folds(
    features: np.ndarray,
    labels: np.ndarray,
    subject_ids: Sequence[str],
    folds: Mapping[str, Sequence[int]],
    *,
    c_grid: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    inner_folds: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run locked 5-fold outer subject-grouped CV with inner subject-grouped C selection."""
    x_all = np.asarray(features, dtype=np.float64)
    y_all = np.asarray(labels, dtype=np.int64)
    sub_arr = np.asarray([str(s) for s in subject_ids])
    oof_pred = np.full(len(y_all), -1, dtype=np.int64)
    chosen_c: Dict[str, float] = {}

    fold_keys = sorted(folds.keys())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for f_idx, fk in enumerate(fold_keys):
            test_subjs = {f"S{int(s):03d}" for s in folds[fk]}
            te_mask = np.isin(sub_arr, sorted(test_subjs))
            tr_mask = ~te_mask
            x_tr, y_tr, s_tr = x_all[tr_mask], y_all[tr_mask], sub_arr[tr_mask]
            n_sp = min(int(inner_folds), len(set(s_tr.tolist())))
            inner = list(GroupKFold(n_splits=n_sp).split(x_tr, y_tr, s_tr))
            scaled_inner = []
            for ti, vi in inner:
                if np.unique(y_tr[ti]).size < 2:
                    continue
                sc_i = StandardScaler()
                scaled_inner.append((sc_i.fit_transform(x_tr[ti]), y_tr[ti], sc_i.transform(x_tr[vi]), y_tr[vi], s_tr[vi]))
            scores: Dict[float, List[float]] = {float(c): [] for c in c_grid}
            for xti, yti, xvi, yvi, svi in scaled_inner:
                clf_i = LogisticRegression(
                    penalty="l2",
                    C=float(c_grid[0]),
                    solver="lbfgs",
                    max_iter=500,
                    warm_start=True,
                    random_state=int(seed) + f_idx,
                )
                u_s = np.unique(svi)
                for c_val in c_grid:
                    clf_i.C = float(c_val)
                    clf_i.fit(xti, yti)
                    pred_i = clf_i.predict(xvi)
                    scores[float(c_val)].append(
                        float(np.mean([balanced_accuracy_score(yvi[svi == g], pred_i[svi == g]) for g in u_s]))
                    )
            best_c = float(c_grid[0])
            best_sc = -float("inf")
            for c_val in c_grid:
                ms = float(np.mean(scores[float(c_val)])) if scores[float(c_val)] else -float("inf")
                if ms > best_sc + 1e-12:
                    best_sc = ms
                    best_c = float(c_val)
            chosen_c[fk] = best_c
            sc = StandardScaler()
            xs_tr = sc.fit_transform(x_tr)
            xs_te = sc.transform(x_all[te_mask])
            clf = LogisticRegression(
                penalty="l2", C=best_c, solver="lbfgs", max_iter=1000, random_state=int(seed) + f_idx
            ).fit(xs_tr, y_tr)
            oof_pred[te_mask] = clf.predict(xs_te)

    if np.any(oof_pred < 0):
        raise RuntimeError("some locked samples were not assigned to any outer fold")
    per_subj = {
        str(s): float(balanced_accuracy_score(y_all[sub_arr == s], oof_pred[sub_arr == s]))
        for s in sorted(set(sub_arr.tolist()))
    }
    return {
        "subject_macro_ba": float(np.mean(list(per_subj.values()))),
        "n_subjects": len(per_subj),
        "n_trials": int(len(y_all)),
        "chosen_c_by_fold": chosen_c,
        "per_subject_ba": per_subj,
    }


def compute_paired_contrasts(
    arm_results: Mapping[str, Mapping[str, Any]],
    *,
    family: Sequence[str] = ("A1", "A2"),
    n_boot: int = 10_000,
    seed: int = 20261225,
    practical_margin_pp: float = 1.0,
) -> Dict[str, Any]:
    """Compute paired-subject bootstrap, sign-flip test, equivalence CI, and Holm adjustment vs A0."""
    if "A0" not in arm_results:
        return {"family": [], "comparisons": {}}
    a0_final = arm_results["A0"].get("final", {}).get("per_subject_ba")
    a0_step0 = arm_results["A0"].get("step0", {}).get("per_subject_ba")
    margin = float(practical_margin_pp) / 100.0

    comps: Dict[str, Any] = {}
    p_final: List[float] = []
    keys_final: List[str] = []
    p_gain: List[float] = []
    keys_gain: List[str] = []

    for arm in family:
        if arm not in arm_results:
            continue
        res = arm_results[arm]
        entry: Dict[str, Any] = {"arm": arm, "vs": "A0"}
        af = res.get("final", {}).get("per_subject_ba")
        a_s0 = res.get("step0", {}).get("per_subject_ba")
        if af and a0_final:
            st = paired_subject_bootstrap(af, a0_final, n_boot=n_boot, seed=seed, alpha=0.05)
            shared = sorted(set(af) & set(a0_final))
            diffs = [float(af[s]) - float(a0_final[s]) for s in shared]
            eq = bonferroni_equivalence_ci(diffs, k=len(family), delta=margin, n_boot=n_boot, seed=seed, alpha=0.05)
            entry["paired_delta_final_vs_A0"] = {
                **st,
                "delta_pp": st["delta"] * 100.0,
                "ci_low_pp": st["ci_low"] * 100.0,
                "ci_high_pp": st["ci_high"] * 100.0,
                "equivalence": eq,
            }
            keys_final.append(arm)
            p_final.append(float(st["p_value"]))
        if af and a_s0 and a0_final and a0_step0:
            shared = sorted(set(af) & set(a_s0) & set(a0_final) & set(a0_step0))
            gain_arm = {s: float(af[s]) - float(a_s0[s]) for s in shared}
            gain_a0 = {s: float(a0_final[s]) - float(a0_step0[s]) for s in shared}
            stg = paired_subject_bootstrap(gain_arm, gain_a0, n_boot=n_boot, seed=seed, alpha=0.05)
            entry["paired_gain_delta_vs_A0"] = {
                **stg,
                "delta_pp": stg["delta"] * 100.0,
                "ci_low_pp": stg["ci_low"] * 100.0,
                "ci_high_pp": stg["ci_high"] * 100.0,
            }
            keys_gain.append(arm)
            p_gain.append(float(stg["p_value"]))
        comps[f"{arm}-A0"] = entry

    if p_final:
        adj_f = holm_adjust(p_final)
        for arm, p_adj in zip(keys_final, adj_f):
            comps[f"{arm}-A0"]["paired_delta_final_vs_A0"]["holm_p"] = float(p_adj)
    if p_gain:
        adj_g = holm_adjust(p_gain)
        for arm, p_adj in zip(keys_gain, adj_g):
            comps[f"{arm}-A0"]["paired_gain_delta_vs_A0"]["holm_p"] = float(p_adj)
    return {"family": [f"{a}-A0" for a in family if f"{a}-A0" in comps], "comparisons": comps}


def _parse_arm_spec(raw_list: Sequence[str]) -> Dict[str, Dict[str, Optional[Path]]]:
    """Parse ``ARM:step0=PATH[,final=PATH]`` specs."""
    parsed: Dict[str, Dict[str, Optional[Path]]] = {}
    for item in raw_list:
        arm, sep, rhs = item.partition(":")
        if not sep or not rhs:
            raise ValueError(f"expected ARM:step0=PATH[,final=PATH], got {item!r}")
        spec: Dict[str, Optional[Path]] = {"step0": None, "final": None}
        for part in rhs.split(","):
            k, s2, v = part.partition("=")
            if not s2 or k.strip() not in spec:
                raise ValueError(f"bad key in arm spec {item!r}: {part!r}")
            spec[k.strip()] = Path(v.strip()) if v.strip() else None
        parsed[arm.strip()] = spec
    return parsed


def _render_md(payload: Mapping[str, Any]) -> str:
    lines = [
        "# v0.3 Architecture Scout — Locked Primary EEGMMIDB (`locked_84`, 5-fold)",
        "",
        f"> Protocol: `native_p2`, `confound_filter=none`, `epoch_seconds=4.0`, `component=student`, `tap=final_norm`, `pooling=valid_mean`, frozen L2 linear probe (4-fold inner subject CV).",
        f"> Split file SHA-256: `{payload['split']['file_sha256']}` | Assignment SHA-256: `{payload['split']['assignment_sha256']}`.",
        f"> Interpretation: `{payload['interpretation']}`. `overlap_status = unresolved`.",
        "",
        "| Arm | BA_step0% | BA_final% | Final − Step0 (pp) | Δ vs A0 (pp) [95% CI] | Holm p | ΔGain vs A0 (pp) [95% CI] | Gain Holm p |",
        "|---|---:|---:|---:|---|---:|---|---:|",
    ]
    comps = payload.get("contrasts", {}).get("comparisons", {})
    for arm, res in sorted(payload.get("arms", {}).items()):
        s0 = res.get("step0", {}).get("subject_macro_ba")
        fn = res.get("final", {}).get("subject_macro_ba")
        s0_s = f"{s0*100:.2f}" if s0 is not None else "—"
        fn_s = f"{fn*100:.2f}" if fn is not None else "—"
        g_s = f"{(fn-s0)*100:+.2f}" if (fn is not None and s0 is not None) else "—"
        ce = comps.get(f"{arm}-A0", {})
        df = ce.get("paired_delta_final_vs_A0")
        dg = ce.get("paired_gain_delta_vs_A0")
        df_s = f"{df['delta_pp']:+.2f} [{df['ci_low_pp']:+.2f}, {df['ci_high_pp']:+.2f}]" if df else "—"
        hp_s = f"{df['holm_p']:.4f}" if (df and "holm_p" in df) else "—"
        dg_s = f"{dg['delta_pp']:+.2f} [{dg['ci_low_pp']:+.2f}, {dg['ci_high_pp']:+.2f}]" if dg else "—"
        gp_s = f"{dg['holm_p']:.4f}" if (dg and "holm_p" in dg) else "—"
        lines.append(f"| `{arm}` | {s0_s} | {fn_s} | {g_s} | {df_s} | {hp_s} | {dg_s} | {gp_s} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--arm-spec",
        action="append",
        default=[],
        help="ARM:step0=PATH[,final=PATH] (repeatable). Defaults to A0/A1/A2 local paths.",
    )
    parser.add_argument("--data-dir", type=Path, action="append", default=None)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--component", choices=("student", "teacher_ema"), default="student")
    parser.add_argument("--include-ema", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    split_info = load_and_verify_locked_split(plan)
    search_dirs = tuple(args.data_dir) if args.data_dir else DEFAULT_SEARCH_DIRS
    edf_map, missing = check_local_locked_edfs(split_info["locked_eval_pool"], search_dirs)
    print(
        f"[split] verified file_sha={split_info['file_sha256'][:12]} "
        f"assign_sha={split_info['assignment_sha256'][:12]} "
        f"locked_edfs_present={len(edf_map)}/{len(split_info['locked_eval_pool'])*len(RUNS_MI)} "
        f"missing={len(missing)}",
        flush=True,
    )
    if args.check_data_only:
        print(json.dumps({"missing_count": len(missing), "missing_sample": missing[:12]}, indent=2))
        return 0 if not missing else 2
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)}/{len(split_info['locked_eval_pool'])*len(RUNS_MI)} locked EEGMMIDB EDFs "
            f"(first 12: {missing[:12]}). Searched {[str(d) for d in search_dirs]}. "
            "Refusing to silently alter locked_84 split or download without approval."
        )

    if args.arm_spec:
        arm_specs = _parse_arm_spec(args.arm_spec)
    else:
        arm_specs = {
            "A0": {
                "step0": REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000000M",
                "final": REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_FINAL",
            },
            "A1": {"step0": REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.3/A1/matched_random", "final": None},
            "A2": {"step0": REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.3/A2/matched_random", "final": None},
        }

    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    existing: Dict[str, Any] = {}
    if args.resume and out_json.is_file():
        existing = json.loads(out_json.read_text(encoding="utf-8")).get("arms", {})

    readout = plan["evaluation"]["readout"]
    unc = plan["evaluation"]["uncertainty"]
    ds = load_native_p2_locked_dataset(
        split_info["locked_eval_pool"],
        edf_map,
        epoch_seconds=float(readout["epoch_seconds"]),
    )
    dev = _resolve_device(args.device)
    arm_results: Dict[str, Any] = dict(existing)

    for arm, spec in arm_specs.items():
        entry = dict(arm_results.get(arm, {}))
        for stage in ("step0", "final"):
            bdir = spec.get(stage)
            if bdir is None:
                continue
            if args.resume and stage in entry:
                continue
            feats, meta = extract_final_norm_valid_mean(
                bdir, ds, component=args.component, batch_size=args.batch_size, dev=dev
            )
            ev = eval_frozen_linear_locked_folds(
                feats,
                ds["labels"],
                ds["subject_ids"],
                split_info["folds"],
                c_grid=readout["c_grid"],
                inner_folds=int(readout["inner_folds"]),
                seed=int(readout["seed"]),
            )
            ev["bundle_dir"] = str(bdir)
            ev["component"] = args.component
            ev["step"] = meta.get("step")
            ev["valid_tokens"] = meta.get("valid_tokens")
            entry[stage] = ev
            if args.include_ema and stage == "final" and (bdir / "teacher_ema.safetensors").is_file():
                ef, _ = extract_final_norm_valid_mean(
                    bdir, ds, component="teacher_ema", batch_size=args.batch_size, dev=dev
                )
                entry["final_ema"] = eval_frozen_linear_locked_folds(
                    ef,
                    ds["labels"],
                    ds["subject_ids"],
                    split_info["folds"],
                    c_grid=readout["c_grid"],
                    inner_folds=int(readout["inner_folds"]),
                    seed=int(readout["seed"]),
                )
            print(f"[eval] {arm}/{stage}: subject_macro_ba={ev['subject_macro_ba']*100:.2f}% (n={ev['n_subjects']})", flush=True)
        arm_results[arm] = entry

    contrasts = compute_paired_contrasts(
        arm_results,
        family=("A1", "A2"),
        n_boot=int(unc["bootstrap"]),
        seed=int(unc["seed"]),
        practical_margin_pp=float(unc["practical_margin_pp"]),
    )
    payload = {
        "schema": "neobrainbert-29m-v0-3-primary-eegmmidb-locked84/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "overlap_status": "unresolved",
        "interpretation": plan["evaluation"]["interpretation"],
        "split": split_info,
        "skipped_runs": ds["skipped_runs"],
        "arms": arm_results,
        "contrasts": contrasts,
    }
    _write_json_atomic(out_json, payload)
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
