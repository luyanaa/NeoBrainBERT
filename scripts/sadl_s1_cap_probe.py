"""S1: correlate SADL supply capacity with frozen-probe accuracy.

Runs the diagnostic-only SADL stage on existing checkpoints: for every probe
subject it measures the encoder's capacity statistics (excitation, temporal /
spatial energy fractions, depth transmission) at the same readout layers the
frozen probes use, then correlates them with per-subject out-of-fold probe
accuracy (MI mid/last, EC/EO mid/last).

No training happens here.  Capacity is measured on the probe epochs
themselves, so each subject contributes one value per (dataset, readout);
probe accuracy is that subject's out-of-fold balanced accuracy, giving paired
units for a Spearman correlation.

Example:
    .venv/bin/python scripts/sadl_s1_cap_probe.py \
        --checkpoint A7=checkpoints/.../A7.../model.safetensors \
        --checkpoint A11=checkpoints/.../A11.../model.safetensors
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neobert.eeg.capacity import (
    capacity_report, excitation_capacity, sample_indices, transmission_capacity,
)
from neobert.eeg.masking import EEGMasker
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

from scripts import run_eegmmidb_ablation as ablation
from scripts.paired_probe_stats import _subject_ba
from scripts.sadl_coverage import load_datasets
from scripts.sadl_inference import analyze


MASK_RECIPES = {
    "A7": "A7_tc_sigreg_hybrid_hard_mask",
    "A11": "A11_tc_sigreg_hybrid_hard_mask_mixed",
}


def _parse_checkpoint(text: str) -> Tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("use ARM=PATH")
    arm, path = text.split("=", 1)
    path = Path(path).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"missing checkpoint {path}")
    return arm, path


def _load_trunk(model: torch.nn.Module, path: Path) -> None:
    from safetensors.torch import load_file

    state = load_file(str(path))
    trunk = {k[len("trunk."):]: v for k, v in state.items() if k.startswith("trunk.")}
    if not trunk:
        raise SystemExit(f"{path} has no trunk.* tensors (found {list(state)[:3]})")
    missing, unexpected = model.load_state_dict(trunk, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"checkpoint/config mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
        )


def _readout_indices(config):
    """Require the actual probe pair, not a nearby objective tap."""
    n = config["model"]["num_hidden_layers"] + 1
    mid, last = (
        ablation._resolve_readout_layers(n, ablation.READOUT_SPECS[name])[0]
        for name in ("mid", "last")
    )
    objective = config["objective"]
    sadl = objective.get("sadl", {})
    pair = (sadl.get("source_depth"), sadl.get("endpoint_depth"))
    if pair != (mid, last) or not set(pair).issubset(objective["depths"]):
        raise ValueError(
            f"S1 requires explicit objective.sadl source_depth={mid}, "
            f"endpoint_depth={last} in objective.depths; got {pair}"
        )
    return {"mid": mid, "last": last}


def _collect_states(model, patches, coords, valid, mask, device, batch_size, indices):
    """Preallocate just one subject on CPU; the masked pass needs two taps."""
    result = {}
    for start in range(0, len(patches), batch_size):
        batch = slice(start, start + batch_size)
        states = model(
            patches[batch].to(device), coords=coords[batch].to(device),
            mask=None if mask is None else mask[batch].to(device),
            valid=valid[batch].to(device),
        )
        for i in indices:
            if i not in result:
                result[i] = torch.empty(*valid.shape, states[i].shape[-1], dtype=torch.float32)
            result[i][batch].copy_(states[i].reshape(*valid[batch].shape, -1))
    return result


def _report(x, valid, limit, seed, source=None):
    taps = [x] if source is None else [source, x]
    stats = capacity_report(
        taps, valid, source_index=None if source is None else 0,
        max_samples=limit, seed=seed,
    )
    if source is None:
        stats.pop("cap_transmission")
    return {k: float(v) for k, v in stats.items()}


def _pool_transmission(tokens, pooled, valid, seed):
    """Trial-aligned low-dimensional CCA, NOT a full-token information bound.

    Compare one fixed electrode per time patch with the trial mean across
    trials. Use the same label-independent sketch on both sides; at least
    eight trials per projected dimension. Never tile a pooled row over tokens.
    """
    n, times, _, width = tokens.shape
    rank = min(3, n // 8, width)
    if not rank:
        return None
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(width, rank, generator=generator)
    pooled_small = pooled @ projection
    scores = []
    for t in range(times):
        channels = valid[:, t].all(0).nonzero().flatten()
        if not len(channels):
            continue
        index = channels[torch.randint(len(channels), (), generator=generator)]
        scores.append(transmission_capacity(tokens[:, t, index] @ projection, pooled_small))
    return float(torch.stack(scores).mean()) if scores else None


def _pool(tokens, valid, coords, seed):
    mean, spatial = ablation._pool_representation(tokens.flatten(1, 2), valid, coords)
    pooled = torch.from_numpy(mean)
    lateralized = torch.from_numpy(spatial)
    lr = lateralized.chunk(4, dim=1)[2]
    return spatial, {
        "cap_pooled": float(excitation_capacity(pooled)),
        "cap_lateralized": float(excitation_capacity(lateralized)),
        "cap_lr_difference": float(excitation_capacity(lr)),
        "cap_pool_transmission": _pool_transmission(tokens, pooled, valid, seed),
    }


def _sensitivity(mid, last, valid, limit, seed, capacity):
    rows = []
    for count in sorted({max(2, limit // 2), limit}):
        for sample_seed in (seed, seed + 1):
            if (count, sample_seed) == (limit, seed):
                rows.append({
                    "limit": limit, "n": min(limit, int(valid.sum())), "seed": seed,
                    "mid": capacity["mid"]["cap_exc_last"],
                    "last": capacity["last"]["cap_exc_last"],
                    "transmission": capacity["transmission_mid_to_last"],
                })
                continue
            idx = sample_indices(valid, count, sample_seed)
            h, z = (x.flatten(0, 2)[idx] for x in (mid, last))
            rows.append({
                "limit": count, "n": len(idx), "seed": sample_seed,
                "mid": float(excitation_capacity(h)), "last": float(excitation_capacity(z)),
                "transmission": float(transmission_capacity(h, z)),
            })
    return rows


def _mask_comparison(states, online, indices, valid, mask, limit, seed):
    # Training measures the joint population; per-group centering below
    # removes between-group effects and cannot reconstruct that statistic.
    result = {"online_all": {
        key: _report(online[i], valid, limit, seed,
                     online[indices["mid"]] if key == "last" else None)
        for key, i in indices.items()
    }}
    for name, support in (("masked", valid & mask), ("visible", valid & ~mask)):
        result[name] = {
            "tokens": int(support.sum()),
            "sampled": min(limit, int(support.sum())),
            **{
                view: {
                    key: _report(taps[i], support, limit, seed)
                    for key, i in indices.items()
                }
                for view, taps in (("online", online), ("unmasked_same_positions", states))
            },
        }
    return result


def _subject(model, patches, coords, valid, device, args, indices, seed):
    if not valid.flatten(1).any(1).all():
        raise ValueError("cannot pool a trial with no valid tokens")
    limit = args.max_stat_samples
    states = _collect_states(
        model, patches, coords, valid, None, device, args.batch_size,
        range(model.config.num_hidden_layers + 1),
    )
    mid, last = indices["mid"], indices["last"]
    layers = {
        i: _report(x, valid, limit, seed, states[mid] if i == last else None)
        for i, x in states.items()
    }
    transmission = layers[last].pop("cap_transmission")
    capacity = {"transmission_mid_to_last": transmission}
    features = {}
    for name, i in indices.items():
        features[name], pooled = _pool(states[i], valid, coords, args.stat_seed)
        capacity[name] = {**layers[i], **pooled}

    # The final learned gain is a separate control, not part of either
    # affine-free comparison. Keep the original probe readouts unchanged.
    controls = {"mid_raw": capacity["mid"], "last_norm": capacity["last"]}
    features["last_raw"], pooled = _pool(states[last - 1], valid, coords, args.stat_seed)
    controls["last_raw"] = {**layers[last - 1], **pooled}
    for name, i in (("mid_norm", mid), ("last_affine_free", last - 1)):
        x = states[i]
        normalized = torch.nn.functional.rms_norm(x, (x.shape[-1],), eps=model.norm.eps)
        features[name], pooled = _pool(normalized, valid, coords, args.stat_seed)
        controls[name] = {**_report(normalized, valid, limit, seed), **pooled}
    mask = EEGMasker(**ablation.ABLATION_ARMS[MASK_RECIPES[args.mask_recipe]]["masking"])(
        valid, ratio=0.5, channel_ratio=0.4, coords=coords,
        generator=torch.Generator().manual_seed(seed),
    )
    online = _collect_states(
        model, patches, coords, valid, mask, device, args.batch_size, indices.values(),
    )
    return features, {
        "capacity": capacity, "states": layers, "normalization": controls,
        "unmasked_tokens": int(valid.sum()),
        "mask_groups": _mask_comparison(states, online, indices, valid, mask, limit, seed),
        "sampling": _sensitivity(states[mid], states[last], valid, limit, seed, capacity),
    }


def _evaluate_dataset(name, data, model, device, args, indices):
    patches, coords, valid, labels, subjects = data
    rows, features = {}, {}
    with torch.no_grad():
        for sid in np.unique(subjects):
            subject = int(sid)
            select = subjects == sid
            spatial, row = _subject(
                model, patches[select], coords[select], valid[select], device,
                args, indices, args.stat_seed + subject,
            )
            row["probe_ba"] = {}
            row["normalization_ba"] = {}
            rows[subject] = row
            for key, values in spatial.items():
                if key not in features:
                    features[key] = np.empty((len(labels), values.shape[1]), dtype=values.dtype)
                features[key][select] = values
    probes, controls = {}, {}
    aliases = {"mid": "mid_raw", "last": "last_norm"}
    for name_key, values in features.items():
        probe = ablation.evaluate_subject_grouped_probe(
            values, labels, subjects, n_folds=args.probe_folds,
            seed=args.probe_seed, reg_c=args.probe_c, return_oof=True,
        )
        counts = probe.pop("oof_subjects")
        scores = _subject_ba(counts)
        for subject, row in rows.items():
            row["normalization_ba"][aliases.get(name_key, name_key)] = scores.get(str(subject))
            if name_key in indices:
                row["probe_ba"][name_key] = scores.get(str(subject))
                row["trial_counts"] = {k: counts[str(subject)][k] for k in ("n0", "n1")}
        if name_key in indices:
            probes[name_key] = probe
        else:
            controls[name_key] = probe
    return {"dataset": name, "readouts": probes, "control_readouts": controls, "per_subject": rows}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        type=_parse_checkpoint,
        metavar="ARM=PATH",
        help="trained objective state dict containing trunk.* weights",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "conf/eeg_tiny_ablation.yaml")
    parser.add_argument("--num-subjects", type=int, default=105)
    parser.add_argument(
        "--probe-subjects",
        type=int,
        nargs="+",
        default=None,
        help="explicit probe subject ids (default: the seed-42 split)",
    )
    parser.add_argument("--mi-runs", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--rest-runs", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seed", type=int, default=42, help="training-seed split")
    parser.add_argument("--probe-seed", type=int, default=42)
    parser.add_argument("--probe-folds", type=int, default=5)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "logs/eegmmidb_s1/raw")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/eeg/s1_cap_probe.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--stat-seed", type=int, default=42)
    parser.add_argument("--probe-c", type=float, default=0.1,
                        help="lateralized probe C as in the ablation runner (legacy S1: 1.0)")
    parser.add_argument("--checkpoint-note", help="training revision and interpretation limits")
    parser.add_argument("--mask-recipe", choices=MASK_RECIPES, default="A7",
                        help="one common masking intervention for both checkpoints")
    parser.add_argument("--require-complete", action="store_true",
                        help="fail before inference unless every requested subject/run and both classes are present")
    parser.add_argument("--offline", action="store_true", help="read only cached EDF files")
    parser.add_argument("--max-stat-samples", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--max-probe-subjects",
        type=int,
        default=None,
        help="smoke test: cap the number of probe subjects",
    )
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.max_stat_samples < 2 or args.probe_folds < 2:
        parser.error("require positive batch size, >=2 samples and >=2 folds")
    if len(dict(args.checkpoint)) != len(args.checkpoint):
        parser.error("checkpoint arm names must be unique")
    if not np.isfinite(args.probe_c) or args.probe_c <= 0:
        parser.error("--probe-c must be positive and finite")
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    indices = _readout_indices(base_cfg)
    _, _, heldout = ablation._select_subjects(args.num_subjects, args.seed)
    if args.probe_subjects:
        probe_subjects = sorted(int(s) for s in args.probe_subjects)
    else:
        probe_subjects = heldout
    if args.max_probe_subjects is not None:
        probe_subjects = probe_subjects[: args.max_probe_subjects]
    if len(set(probe_subjects)) != len(probe_subjects) or len(probe_subjects) < 2:
        parser.error("need at least two distinct subjects and no duplicates")
    if any(len(set(runs)) != len(runs) for runs in (args.mi_runs, args.rest_runs)):
        parser.error("duplicate run numbers")
    print(f"[s1] requested subjects ({len(probe_subjects)}): {probe_subjects}", flush=True)

    device = torch.device(args.device)
    raw_dir = args.raw_dir.expanduser()
    mi, rest, coverage = load_datasets(
        ablation, probe_subjects, raw_dir, args.mi_runs, args.rest_runs, offline=args.offline,
    )
    coverage_path = args.out.with_suffix(".coverage.json")
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage_path.write_text(json.dumps(coverage, indent=2, allow_nan=False), encoding="utf-8")
    if not coverage["complete"]:
        print(f"[s1] incomplete coverage: {coverage_path}", file=sys.stderr)
        if args.require_complete:
            return 2
    for data in (mi, rest):
        if data is None or len(np.unique(data[4])) < 2:
            print(f"[s1] insufficient subjects for grouped CV: {coverage_path}", file=sys.stderr)
            return 2
        if any(len(np.unique(data[3][data[4] == s])) < 2 for s in np.unique(data[4])):
            print(f"[s1] one-class subject cannot support BA: {coverage_path}", file=sys.stderr)
            return 2

    model_cfg = dict(base_cfg["model"])
    model_cfg.pop("model_type", None)
    model_cfg["stem_type"] = "hybrid"  # A7/A11 override; both saved arms use it

    payload = {
        "coverage": coverage,
        "full_protocol": bool(
            coverage["complete"] and probe_subjects == heldout and args.seed == 42
            and args.num_subjects == 105 and sorted(args.mi_runs) == [4, 8, 12]
            and sorted(args.rest_runs) == [1, 2]
            and args.probe_seed == 42 and args.probe_folds == 5 and args.probe_c == 0.1
        ),
        "state_indices": indices,
        "model": model_cfg,
        "probe_seed": args.probe_seed,
        "probe_c": args.probe_c,
        "checkpoint_note": args.checkpoint_note,
        "stat_seed": args.stat_seed,
        "sampling_seed": "stat_seed + subject ID; same sample across layers and checkpoints",
        "cap_token": "capacity[readout].cap_exc_last",
        "mask_recipe": args.mask_recipe,
        "normalization": "mid_norm and last_affine_free: unit gain; last_norm: checkpoint gain",
        "pool_transmission": "mean across time of trial CCA: one fixed electrode vs mean pool, shared Gaussian projection rank min(3, trials//8); descriptive only",
        "probe_subjects": [int(s) for s in probe_subjects],
        "max_stat_samples": args.max_stat_samples,
        "arms": {},
    }
    for arm, path in args.checkpoint:
        model = EEGNeoBERT(EEGModelConfig(**model_cfg)).to(device).eval()
        _load_trunk(model, path)
        arm_out = {"checkpoint": str(path), "datasets": {}}
        for name, data in (("mi", mi), ("rest", rest)):
            evaluation = _evaluate_dataset(
                name, data, model, device, args, indices
            )
            print(
                f"[s1] {arm}/{name}: {len(evaluation['per_subject'])} subjects",
                flush=True,
            )
            arm_out["datasets"][name] = evaluation
            rows = evaluation["per_subject"].values()
            for key, probe in evaluation["readouts"].items():
                excitation = np.median([row["capacity"][key]["cap_exc_last"] for row in rows])
                print(f"  {key}: fold BA={probe['balanced_accuracy_mean']:.3f} median excitation={excitation:.3f}")
        payload["arms"][arm] = arm_out
    payload["analysis"] = analyze(payload["arms"], seed=args.stat_seed)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[s1] wrote {args.out} full_protocol={payload['full_protocol']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
