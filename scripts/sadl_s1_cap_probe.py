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
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neobert.eeg.capacity import CAPACITY_DIAGNOSTIC_KEYS, capacity_report
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT


def _ablation():
    path = ROOT / "scripts" / "run_eegmmidb_ablation.py"
    spec = importlib.util.spec_from_file_location("eegmmidb_ablation", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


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


def _mid_index(num_states: int) -> int:
    return max(0, num_states // 2 - 1)


@torch.no_grad()
def _collect_states(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Per-token states at the probe readouts: ``mid`` and ``last``."""
    mid_chunks: List[torch.Tensor] = []
    last_chunks: List[torch.Tensor] = []
    for start in range(0, patches.shape[0], batch_size):
        p = patches[start : start + batch_size].to(device)
        c = coords[start : start + batch_size].to(device)
        v = valid[start : start + batch_size].to(device)
        states = model(p, coords=c, mask=None, valid=v)
        mid_chunks.append(states[_mid_index(len(states))].float().cpu())
        last_chunks.append(states[-1].float().cpu())
    return {"mid": torch.cat(mid_chunks), "last": torch.cat(last_chunks)}


def _subject_tap(
    state: torch.Tensor,
    subjects: np.ndarray,
    subject: int,
    n_times: int,
    n_channels: int,
) -> torch.Tensor:
    """One subject's states as ``(epochs, T, C, D)``.

    Probe epochs are fully valid (the loaders emit an all-true mask), so the
    flattened token axis maps back to ``(T, C)`` one-to-one; anything else is
    rejected rather than silently mixing padding into a covariance.
    """
    mask = subjects == subject
    rows = state[mask]
    if rows.ndim != 3 or rows.shape[1] != n_times * n_channels:
        raise SystemExit(
            "capacity requires fully valid probe epochs: tokens per epoch "
            f"{tuple(rows.shape[1:])} != ({n_times} x {n_channels}, D)"
        )
    return rows.reshape(rows.shape[0], n_times, n_channels, rows.shape[-1])


def _subject_report(
    state: torch.Tensor,
    subjects: np.ndarray,
    subject: int,
    n_times: int,
    n_channels: int,
    *,
    max_samples: int,
) -> Dict[str, float]:
    tokens = _subject_tap(state, subjects, subject, n_times, n_channels)
    valid = torch.ones(tokens.shape[:3], dtype=torch.bool)
    report = capacity_report([tokens], valid, max_samples=max_samples)
    return {k: float(v) for k, v in report.items() if k != "cap_transmission"}


def _subject_transmission(
    mid: torch.Tensor,
    last: torch.Tensor,
    subjects: np.ndarray,
    subject: int,
    n_times: int,
    n_channels: int,
    *,
    max_samples: int,
) -> float:
    tokens_mid = _subject_tap(mid, subjects, subject, n_times, n_channels)
    tokens_last = _subject_tap(last, subjects, subject, n_times, n_channels)
    valid = torch.ones(tokens_mid.shape[:3], dtype=torch.bool)
    report = capacity_report(
        [tokens_mid, tokens_last], valid, source_index=0, max_samples=max_samples
    )
    return float(report["cap_transmission"])


def _oof_balanced_accuracy(oof: Dict[str, Dict[str, int]]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for subject, counts in oof.items():
        recalls = []
        if counts["n0"]:
            recalls.append(counts["c0"] / counts["n0"])
        if counts["n1"]:
            recalls.append(counts["c1"] / counts["n1"])
        out[int(subject)] = float(np.mean(recalls)) if recalls else float("nan")
    return out


def _spearman(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    from scipy.stats import spearmanr

    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x_arr) & np.isfinite(y_arr)
    if keep.sum() < 3 or np.unique(x_arr[keep]).size < 2 or np.unique(y_arr[keep]).size < 2:
        return {"rho": float("nan"), "p": float("nan"), "n": int(keep.sum())}
    rho, p = spearmanr(x_arr[keep], y_arr[keep])
    return {"rho": float(rho), "p": float(p), "n": int(keep.sum())}


def _evaluate_dataset(
    name: str,
    data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray],
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    module,
) -> Dict[str, object]:
    patches, coords, valid, labels, subjects = data
    n_times, n_channels = int(patches.shape[1]), int(patches.shape[2])
    states = _collect_states(model, patches, coords, valid, device, args.batch_size)
    out: Dict[str, object] = {"dataset": name, "readouts": {}, "per_subject": {}}
    probe_rows: Dict[str, Dict[int, float]] = {}
    for readout in ("mid", "last"):
        _, spatial = module._pool_representation(states[readout], valid, coords)
        probe = module.evaluate_subject_grouped_probe(
            spatial,
            labels,
            subjects,
            n_folds=args.probe_folds,
            seed=args.probe_seed,
            return_oof=True,
        )
        probe_rows[readout] = _oof_balanced_accuracy(probe.pop("oof_subjects"))
        out["readouts"][readout] = probe  # type: ignore[index]
    for subject in sorted(set(int(s) for s in subjects)):
        row: Dict[str, object] = {
            "probe_ba": {r: probe_rows[r].get(subject) for r in ("mid", "last")},
            "capacity": {},
        }
        for readout in ("mid", "last"):
            row["capacity"][readout] = _subject_report(  # type: ignore[index]
                states[readout], subjects, subject, n_times, n_channels,
                max_samples=args.max_stat_samples,
            )
        row["capacity"]["transmission_mid_to_last"] = _subject_transmission(  # type: ignore[index]
            states["mid"], states["last"], subjects, subject, n_times, n_channels,
            max_samples=args.max_stat_samples,
        )
        out["per_subject"][subject] = row  # type: ignore[index]
    return out


def _correlations(
    evaluation: Dict[str, object], dataset: str
) -> List[Dict[str, object]]:
    rows = evaluation["per_subject"]  # type: ignore[index]
    subjects = sorted(rows)
    out: List[Dict[str, object]] = []
    for readout in ("mid", "last"):
        probe_key = f"{dataset}_{readout}"
        ba = [rows[s]["probe_ba"][readout] for s in subjects]
        # cap_transmission is a depth-interface metric, not a per-readout one;
        # it is correlated separately below.
        for metric in CAPACITY_DIAGNOSTIC_KEYS:
            if metric == "cap_transmission":
                continue
            values = [rows[s]["capacity"][readout][metric] for s in subjects]
            stats = _spearman(values, ba)
            out.append({"probe": probe_key, "metric": metric, **stats})
        transmission = [
            rows[s]["capacity"]["transmission_mid_to_last"] for s in subjects
        ]
        out.append(
            {
                "probe": probe_key,
                "metric": "cap_transmission",
                **{**{"source": "mid_to_last"}, **_spearman(transmission, ba)},
            }
        )
    return out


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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-stat-samples", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--max-probe-subjects",
        type=int,
        default=None,
        help="smoke test: cap the number of probe subjects",
    )
    args = parser.parse_args(argv)

    module = _ablation()
    if args.probe_subjects:
        probe_subjects = sorted(int(s) for s in args.probe_subjects)
    else:
        _, _, probe_subjects = module._select_subjects(args.num_subjects, args.seed)
    if args.max_probe_subjects is not None:
        probe_subjects = probe_subjects[: args.max_probe_subjects]
    print(f"[s1] probe subjects ({len(probe_subjects)}): {probe_subjects}", flush=True)

    device = torch.device(args.device)
    raw_dir = args.raw_dir.expanduser()
    mi = module.load_probe_dataset(
        probe_subjects=probe_subjects, raw_dir=raw_dir, runs=tuple(args.mi_runs)
    )
    rest = module.load_rest_probe_dataset(
        probe_subjects=probe_subjects, raw_dir=raw_dir, runs=tuple(args.rest_runs)
    )
    print(
        f"[s1] MI epochs={len(mi[3])} subjects={len(set(mi[4].tolist()))} | "
        f"EC/EO epochs={len(rest[3])} subjects={len(set(rest[4].tolist()))}",
        flush=True,
    )

    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_cfg = dict(base_cfg["model"])
    model_cfg.pop("model_type", None)
    model_cfg["stem_type"] = "hybrid"  # A7/A11 override; both saved arms use it

    payload: Dict[str, object] = {
        "probe_subjects": [int(s) for s in probe_subjects],
        "max_stat_samples": args.max_stat_samples,
        "arms": {},
    }
    for arm, path in args.checkpoint:
        model = EEGNeoBERT(EEGModelConfig(**model_cfg)).to(device).eval()
        _load_trunk(model, path)
        arm_out: Dict[str, object] = {"checkpoint": str(path), "datasets": {}}
        correlations: List[Dict[str, object]] = []
        for name, data in (("mi", mi), ("rest", rest)):
            evaluation = _evaluate_dataset(
                name, data, model, device, args, module
            )
            print(
                f"[s1] {arm}/{name}: {len(evaluation['per_subject'])} subjects",
                flush=True,
            )
            arm_out["datasets"][name] = evaluation  # type: ignore[index]
            correlations.extend(_correlations(evaluation, name))
        arm_out["correlations"] = correlations
        payload["arms"][arm] = arm_out  # type: ignore[index]
        print(f"[s1] {arm}: {len(correlations)} correlations", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _print_summary(payload)
    print(f"[s1] wrote {args.out}")
    return 0


def _print_summary(payload: Dict[str, object]) -> None:
    for arm, arm_out in payload["arms"].items():  # type: ignore[index]
        print(f"\n## {arm}")
        for name, dataset in arm_out["datasets"].items():  # type: ignore[index]
            rows = dataset["per_subject"]  # type: ignore[index]
            subjects = sorted(rows)
            for readout in ("mid", "last"):
                levels = [rows[s]["capacity"][readout]['cap_exc_last'] for s in subjects]
                energy = [rows[s]["capacity"][readout]['cap_energy_temporal'] for s in subjects]
                ba = [rows[s]["probe_ba"][readout] for s in subjects]
                probe = dataset["readouts"][readout]  # type: ignore[index]
                print(
                    f"{name}/{readout}: n={len(subjects)} "
                    f"probe_BA={probe['balanced_accuracy_mean']:.3f} "
                    f"median_exc={np.median(levels):.3f} "
                    f"median_temporal_energy={np.median(energy):.3f}"
                )
        corr = [row for row in arm_out["correlations"] if np.isfinite(row["rho"])]  # type: ignore[index]
        corr.sort(key=lambda row: -abs(float(row["rho"])))
        print("top |rho| (probe, metric, rho, p, n):")
        for row in corr[:6]:
            print(
                f"  {row['probe']:>10s} {row['metric']:>22s} "
                f"{row['rho']:+.3f} p={row['p']:.3f} n={row['n']}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
