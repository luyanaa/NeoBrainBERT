"""Round-4 post-analysis: subject-cluster bootstrap uncertainty for probe
readouts. Consumes per-window prediction dumps written by sadl_round4.

Protocol (locked before execution): cluster bootstrap over subjects with
replacement, 2000 replicates, BCa-free percentile intervals at 95%. Pooled
metrics are recomputed per replicate over the resampled windows. This is
subject-level variability only: no seed ensembling, no training variance,
no window-level temporal correlation correction beyond subject clustering.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch


def _pooled_r2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
               ymean: torch.Tensor | None = None) -> float | None:
    sel = mask > 0.5
    if int(sel.sum()) < 4:
        return None
    p, t = pred[sel].double(), target[sel].double()
    # denominator centered on the CALIBRATION mean when available, matching
    # compare_decodability; a resampled-subject grand mean would make the
    # baseline itself a bootstrap random variable.
    base = ymean.double() if ymean is not None else t.mean(0)
    tot = (t - base).square().sum(0)
    res = (t - p).square().sum(0)
    vals = []
    for c in range(t.shape[1]):
        if float(tot[c]) > 1e-12:
            vals.append(1.0 - float(res[c] / tot[c]))
    return float(sum(vals) / len(vals)) if vals else None


def _pooled_auc(scores: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float | None:
    sel = mask > 0.5
    if int(sel.sum()) < 4:
        return None
    s, y = scores[sel].double(), labels[sel].double()
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).double() + 0.5 * (diff == 0).double()).mean())


def bootstrap_subject_metrics(
    pred_path: Path,
    subject_ids: List[int],
    keys: List[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    dump = torch.load(pred_path, weights_only=True)
    subjects = torch.tensor(subject_ids, dtype=torch.long)
    uniq = torch.unique(subjects)
    gen = torch.Generator().manual_seed(seed)
    out: Dict[str, Any] = {}
    for key in keys:
        if key.startswith("phys"):
            pred = dump[key + "|pred"]
            target = dump[key + "|target"]
            mask = dump[key + "|mask"]
            ymean = dump.get(key + "|ymean")
            fn = lambda idx: _pooled_r2(pred[idx], target[idx], mask[idx], ymean)
        else:
            scores = dump[key + "|refit"]
            mask = dump[key + "|mask"]
            if key + "|labels" not in dump:
                out[key] = {"error": "no labels recorded for classification key"}
                continue
            labels = dump[key + "|labels"]
            fn = lambda idx: _pooled_auc(scores[idx], labels[idx], mask[idx])
        point = fn(torch.arange(len(subjects)))
        boots: List[float] = []
        for _ in range(n_boot):
            pick = uniq[torch.randint(0, len(uniq), (len(uniq),), generator=gen)]
            idx = torch.cat([(subjects == s).nonzero(as_tuple=True)[0] for s in pick])
            val = fn(idx)
            if val is not None and math.isfinite(val):
                boots.append(val)
        if not boots:
            out[key] = {"point": point, "ci95": [None, None], "n": 0}
            continue
        arr = torch.tensor(boots).sort().values
        lo = arr[int(0.025 * len(arr))].item()
        hi = arr[min(int(0.975 * len(arr)), len(arr) - 1)].item()
        out[key] = {
            "point": point, "ci95": [lo, hi], "std": float(arr.std()),
            "n": len(boots), "n_subjects": len(uniq),
        }
    return out


def paired_bootstrap_difference(
    path_a: Path,
    path_b: Path,
    subject_ids: List[int],
    key: str,
    *,
    n_boot: int = 2000,
    seed: int = 1,
) -> Dict[str, Any]:
    """Cluster bootstrap of the metric DIFFERENCE (a - b) under one resample.

    Both configs see identical windows; resampling subjects once and
    evaluating both metrics on the same bootstrap population removes the
    shared window-level variance that independent intervals cannot.
    """
    da = torch.load(path_a, weights_only=True)
    db = torch.load(path_b, weights_only=True)
    subjects = torch.tensor(subject_ids, dtype=torch.long)
    uniq = torch.unique(subjects)

    def make_fn(dump):
        if key.startswith("phys"):
            pred = dump[key + "|pred"]
            target = dump[key + "|target"]
            mask = dump[key + "|mask"]
            ymean = dump.get(key + "|ymean")
            return lambda idx: _pooled_r2(pred[idx], target[idx], mask[idx], ymean)
        scores = dump[key + "|refit"]
        mask = dump[key + "|mask"]
        labels = dump[key + "|labels"]
        return lambda idx: _pooled_auc(scores[idx], labels[idx], mask[idx])

    fa, fb = make_fn(da), make_fn(db)
    all_idx = torch.arange(len(subjects))
    pa, pb = fa(all_idx), fb(all_idx)
    if pa is None or pb is None:
        return {"error": "undefined point metric"}
    gen = torch.Generator().manual_seed(seed)
    diffs: List[float] = []
    for _ in range(n_boot):
        pick = uniq[torch.randint(0, len(uniq), (len(uniq),), generator=gen)]
        idx = torch.cat([(subjects == s).nonzero(as_tuple=True)[0] for s in pick])
        va, vb = fa(idx), fb(idx)
        if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
            diffs.append(va - vb)
    arr = torch.tensor(diffs).sort().values
    return {
        "point_a": pa, "point_b": pb, "point_diff": pa - pb,
        "ci95_diff": [arr[int(0.025 * len(arr))].item(), arr[min(int(0.975 * len(arr)), len(arr) - 1)].item()],
        "frac_positive": float((arr > 0).float().mean()),
        "n": len(diffs),
    }


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/eeg/interchange")
    report = json.loads((out_dir / "round4_interchange.json").read_text())
    subjects = report["protocol"]["eval_subject_ids"]
    keys = sys.argv[2:] or [
        "phys|block2|lateralized|lateral_mu_beta_asymmetry",
        "phys|block2|lateralized|posterior_alpha",
    ]
    result = {}
    for pt in sorted((out_dir / "predictions").glob("*.pt")):
        try:
            result[pt.stem] = bootstrap_subject_metrics(pt, subjects, keys)
        except Exception as exc:  # surface per-config failures, keep going
            result[pt.stem] = {"error": str(exc)}
    dst = out_dir / "round4_bootstrap.json"
    dst.write_text(json.dumps({"keys": keys, "results": result}, indent=1))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
