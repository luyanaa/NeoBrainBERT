"""Round-4 functional attribution: stem/encoder interchange and probe utilities.

No training. Everything here is inference-time weight surgery on the matched
Tiny F0 checkpoints plus fixed linear readouts.

Key contracts:
- "Stem" is the whole ``PatchStem`` module (proj, conv branches, FFT branch,
  stem-internal norm). ``trunk.norm`` (final RMSNorm) belongs to the encoder.
- Interface alignment transforms are fit on calibration windows ONLY, by
  matching donor-stem to recipient-stem outputs on identical inputs. No
  evaluation data, labels, or encoder outputs are used for fitting.
- Unmasked forwards (mask=None); montage padding via ``valid`` is honoured.
- ``collect_features`` mirrors round-3 ``_collect_split`` semantics exactly,
  generalized to all taps: device-resident forward, energy decomposition,
  stratified token sampling, pooled window features in float64.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from neobert.eeg.capacity import excitation_capacity, sample_indices
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from scripts.sadl_transmission import (
    _batch_parts,
    _finite,
    _pool_features,
    _window_targets,
)

__all__ = [
    "CONTRASTS",
    "MODES",
    "RUN_TASKS",
    "TAP_KEYS",
    "InterfaceStem",
    "auc_score",
    "branch_state_dict",
    "classification_metrics",
    "collect_features",
    "compare_decodability",
    "fit_interface",
    "instantiate_trunk",
    "load_trunk_state",
    "ridge_apply",
    "ridge_fit",
    "r2_scores",
    "spectral_sensitivity",
    "task_labels",
    "trunk_state_dict",
]

MODES = ("raw", "scale", "procrustes")
TAP_KEYS = ("stem",) + tuple(f"block{i}" for i in range(6)) + ("last",)
# EEGMMIDB run -> task family. R01/R02 baselines; R03-R06,R13,R14 motor
# execution; R07-R12 motor imagery. Odd task runs = task1, even = task2.
RUN_TASKS = {
    "R01": "eo", "R02": "ec",
    "R03": "me1", "R04": "me2", "R05": "me1", "R06": "me2",
    "R07": "mi1", "R08": "mi2", "R09": "mi1", "R10": "mi2",
    "R11": "mi1", "R12": "mi2", "R13": "me1", "R14": "me2",
}
CONTRASTS = {
    # clean run-level states
    "ec_vs_eo": ({"ec"}, {"eo"}),
    # noisy window-level labels: 15s windows are not trial-aligned
    "mi_vs_me": ({"mi1", "mi2"}, {"me1", "me2"}),
    "mi_vs_baseline": ({"mi1", "mi2"}, {"eo", "ec"}),
    "mi_task1_vs_task2": ({"mi1"}, {"mi2"}),
}
BRANCH_PREFIXES = {
    "linear": ("stem.proj.",),
    "conv": ("stem.conv_branches.", "stem.conv_proj."),
    "fft": ("stem.spec_norm.", "stem.spec_proj."),
    "norm": ("stem.norm.",),
}


def load_trunk_state(path) -> Dict[str, torch.Tensor]:
    """Online-trunk fp32 state dict (prefix stripped) from a round-3 snapshot."""
    snap = torch.load(Path(path), map_location="cpu", weights_only=True)
    weights = snap["objective"]
    state = {}
    for key, value in weights.items():
        if key.startswith("trunk."):
            state[key[len("trunk."):]] = value.float()
    if len(state) != 112:
        raise ValueError(f"expected 112 trunk tensors in {path}, got {len(state)}")
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError(f"non-finite trunk weights in {path}")
    return state


def instantiate_trunk(model_cfg: Mapping[str, Any], device: str = "cpu") -> EEGNeoBERT:
    cfg = dict(model_cfg)
    cfg.pop("model_type", None)
    torch.manual_seed(42)  # deterministic init; weights are overwritten
    trunk = EEGNeoBERT(EEGModelConfig(**cfg))
    return trunk.to(device).eval()


def trunk_state_dict(
    states: Mapping[str, Dict[str, torch.Tensor]],
    stem_arm: str,
    encoder_arm: str,
) -> Dict[str, torch.Tensor]:
    """Hybrid trunk weights: donor stem + recipient encoder.

    Encoder covers every non-stem trunk parameter: encoder blocks, final norm,
    mask token. The mask token is irrelevant for unmasked forwards but rides
    with the encoder to keep the partition total.
    """
    out: Dict[str, torch.Tensor] = {}
    donor, recipient = states[stem_arm], states[encoder_arm]
    for key in recipient:
        if key.startswith("stem."):
            out[key] = donor[key].clone()
        else:
            out[key] = recipient[key].clone()
    return out


def branch_state_dict(
    states: Mapping[str, Dict[str, torch.Tensor]],
    base_arm: str,
    donors: Mapping[str, str],
) -> Dict[str, torch.Tensor]:
    """Stem branch-level surgery. ``donors`` maps branch name -> donor arm.

    Branches: ``linear`` (stem.proj), ``conv`` (conv_branches+conv_proj),
    ``fft`` (spec_norm+spec_proj), ``norm`` (stem-internal final LayerNorm).
    Everything else comes from ``base_arm``.
    """
    unknown = set(donors) - set(BRANCH_PREFIXES)
    if unknown:
        raise ValueError(f"unknown stem branches {sorted(unknown)}")
    out = {k: v.clone() for k, v in states[base_arm].items()}
    for branch, arm in donors.items():
        donor = states[arm]
        for key in out:
            if any(key.startswith(p) for p in BRANCH_PREFIXES[branch]):
                out[key] = donor[key].clone()
    return out


class InterfaceStem(nn.Module):
    """Donor stem followed by a fixed interface transform (encoder's input).

    Exposes the same forward contract as ``PatchStem`` so it can replace
    ``trunk.stem``; the trunk's own stem tap then measures exactly what the
    encoder receives, which is the quantity of interest. The orthogonal
    (procrustes) transform preserves token norms exactly, so energy- and
    RMS-based stem statistics are invariant under it by construction.
    """

    def __init__(self, inner: nn.Module, rotation=None, scale: float = 1.0):
        super().__init__()
        self.inner = inner
        if rotation is not None:
            self.register_buffer("rotation", rotation.float())
        else:
            self.rotation = None
        self.scale = float(scale)

    def forward(self, tokens: torch.Tensor, grid=None) -> torch.Tensor:
        hidden = self.inner(tokens, grid=grid)
        if self.rotation is not None:
            hidden = hidden @ self.rotation.to(hidden.dtype)
        if self.scale != 1.0:
            hidden = hidden * self.scale
        return hidden


@torch.no_grad()
def _collect_stem_outputs(stem, batches, device, quota_total: int) -> torch.Tensor:
    """Sampled valid-token stem outputs (rows x hidden), CPU float32."""
    rows: List[torch.Tensor] = []
    quota = max(1, quota_total // max(1, len(batches)))
    hidden_size = None
    for index, batch in enumerate(batches):
        patches, coords, valid = _batch_parts(batch)
        batch_size, times, channels, patch_len = patches.shape
        grid = (times, channels)
        tokens = patches.reshape(batch_size, times * channels, patch_len).float()
        valid_flat = valid.reshape(batch_size, times * channels)
        tokens = tokens.masked_fill(~valid_flat.unsqueeze(-1), 0.0)
        hidden = stem(tokens.to(device), grid=grid).float().cpu()
        hidden_size = hidden.shape[-1]
        nvalid = int(valid_flat.sum())
        if nvalid == 0:
            continue
        take = min(quota, nvalid)
        idx = sample_indices(valid.cpu(), take, seed=97 + index)
        rows.append(hidden.reshape(-1, hidden_size)[idx])
    if not rows:
        raise ValueError("no valid tokens for interface fit")
    return torch.cat(rows, dim=0)


def fit_interface(
    donor_stem,
    recipient_stem,
    batches,
    device: str,
    mode: str,
    quota_total: int = 8192,
) -> Dict[str, Any]:
    """Fit the encoder-input interface transform on calibration windows only.

    ``donor_stem`` belongs to the stem arm; ``recipient_stem`` is the stem the
    recipient encoder was co-adapted with (the encoder arm's own stem). Returns
    transform tensors plus fit diagnostics; ``raw`` is the identity.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    x = _collect_stem_outputs(donor_stem, batches, device, quota_total).double()
    y = _collect_stem_outputs(recipient_stem, batches, device, quota_total).double()
    if x.shape != y.shape:
        raise ValueError("donor/recipient row mismatch in interface fit")
    rms_d = float(x.square().mean().sqrt())
    rms_r = float(y.square().mean().sqrt())
    out: Dict[str, Any] = {
        "mode": mode,
        "fit_rows": int(x.shape[0]),
        "donor_rms": rms_d,
        "recipient_rms": rms_r,
    }
    denom_r = max(rms_r, 1e-12)
    residual_raw = float((x - y).square().mean().sqrt()) / denom_r
    rotation = scale = None
    if mode == "scale":
        # RMS-ratio matching: give the recipient encoder inputs of the
        # magnitude it was co-adapted with. A least-squares projection would
        # underestimate the scale whenever donor/recipient representations
        # are decorrelated, confounding magnitude with orientation.
        scale = rms_r / max(rms_d, 1e-12)
        out["scale"] = scale
    elif mode == "procrustes":
        u, _, vt = torch.linalg.svd(x.T @ y)
        rotation = (u @ vt).float()
        eye = torch.eye(rotation.shape[0], dtype=rotation.dtype)
        deviation = float((rotation @ rotation.T - eye).abs().max())
        if deviation > 1e-4:
            raise FloatingPointError("procrustes rotation is not orthogonal")
        out["rotation_orthogonality_deviation"] = deviation
        out["rotation_frobenius_deviation"] = float((rotation - eye).norm())
    if mode == "raw":
        aligned = x
    elif mode == "scale":
        aligned = x * scale
    else:
        aligned = x @ rotation.double()
    out["relative_residual_raw"] = residual_raw
    out["relative_residual_fit"] = float((aligned - y).square().mean().sqrt()) / denom_r
    out["rotation"] = rotation
    out["scale_value"] = scale
    return out


@torch.no_grad()
def collect_features(
    trunk,
    batches,
    device: str,
    taps: Sequence[str] = TAP_KEYS,
    max_tokens: int = 4096,
    sfreq: float = 256.0,
    seed_offset: int = 0,
    precomputed_targets: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Unmasked feature collection for every tap (generalized round-3 protocol).

    ``batches`` may live on CPU; tensors are moved to ``device`` per batch.
    Returns sampled token rows (capacity/CCA), mean-centred residuals, pooled
    window features (float64), raw-signal window targets (float64), and the
    energy decomposition. Token sampling uses the same stratified
    ``sample_indices`` seeds as round 3 (seed_offset + batch_index).
    """
    quota = max(1, max_tokens // max(1, len(batches)))
    rows: Dict[str, List[torch.Tensor]] = {name: [] for name in taps}
    res_t: Dict[str, List[torch.Tensor]] = {name: [] for name in taps}
    res_s: Dict[str, List[torch.Tensor]] = {name: [] for name in taps}
    feats: Dict[str, Dict[str, List[torch.Tensor]]] = {
        name: {"mean": [], "lateralized": []} for name in taps
    }
    target_chunks: List[torch.Tensor] = []
    energy = {name: {"total": 0.0, "temporal": 0.0, "spatial": 0.0} for name in taps}
    windows = valid_tokens = sampled = 0
    trunk = trunk.to(device)

    for batch_index, batch in enumerate(batches):
        patches, coords, valid = _batch_parts(batch)
        patches = patches.to(device)
        coords = coords.to(device)
        valid = valid.to(device)
        batch_size, times, channels, patch_len = patches.shape
        grid = (times, channels)
        valid_tokens += int(valid.sum())
        if precomputed_targets is not None:
            # input-only window targets are identical across configurations;
            # precompute once on CPU (linalg.eigvalsh is unavailable on MPS)
            targets = precomputed_targets[batch_index]
        else:
            targets = _window_targets(patches.cpu(), coords.cpu(), valid.cpu(), sfreq)

        tokens = patches.reshape(batch_size, times * channels, patch_len).float()
        coords_f = coords.float()
        if not bool(valid.all()):
            coords_f = coords_f.masked_fill(~valid.unsqueeze(-1), 0.0)
        coords_flat = coords_f.reshape(batch_size, times * channels, 4)
        valid_flat = valid.reshape(batch_size, times * channels)
        states = trunk(tokens, coords=coords_flat, mask=None, valid=valid_flat, grid=grid)
        if not isinstance(states, (tuple, list)):
            states = getattr(states, "hidden_states", states)
        states = tuple(states)
        tokens_masked = tokens.masked_fill(~valid_flat.unsqueeze(-1), 0.0)
        stem = trunk.stem(tokens_masked, grid=grid)
        tap_map: Dict[str, torch.Tensor] = {"stem": stem}
        for i, state in enumerate(states[:-1]):
            tap_map[f"block{i}"] = state
        tap_map["last"] = states[-1]
        missing = set(taps) - set(tap_map)
        if missing:
            raise ValueError(f"trunk does not expose taps {sorted(missing)}")

        nvalid = int(valid.sum())
        if nvalid > 0:
            # Sample on CPU: torch's RNG is device-dependent, so sampling on
            # the accelerator would make results depend on the hardware. CPU
            # sampling keeps every round-4 configuration exactly comparable.
            idx_cpu = sample_indices(valid.cpu(), min(quota, nvalid), seed=seed_offset + batch_index)
            idx = idx_cpu.to(device)
            b_idx = idx // (times * channels)
            rem = idx % (times * channels)
            t_idx = rem // channels
            c_idx = rem % channels
        else:
            idx = torch.empty(0, dtype=torch.long, device=patches.device)
            b_idx = t_idx = c_idx = idx
        sampled += int(idx.numel())

        has_win = valid.flatten(1).any(dim=1)
        windows += int(has_win.sum())
        vf = valid.float()
        n_t = vf.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        n_s = vf.sum(dim=2).clamp_min(1.0).unsqueeze(-1)

        for name in taps:
            tap = tap_map[name]
            hidden = tap.shape[-1]
            x = tap.reshape(batch_size, times, channels, hidden).float()
            safe = x.masked_fill(~valid.unsqueeze(-1), 0.0)
            sq = safe.square()
            energy[name]["total"] += float(sq.sum())
            sum_t = safe.sum(dim=1)
            energy[name]["temporal"] += float(
                (sq.sum(dim=1) - sum_t.square() / n_t).clamp_min(0.0).sum()
            )
            sum_s = safe.sum(dim=2)
            energy[name]["spatial"] += float(
                (sq.sum(dim=2) - sum_s.square() / n_s).clamp_min(0.0).sum()
            )
            if idx.numel() > 0:
                flat_rows = safe.reshape(batch_size * times * channels, hidden)[idx]
                mean_t = sum_t / n_t
                mean_s = sum_s / n_s
                rows[name].append(flat_rows.detach().float().cpu())
                res_t[name].append((flat_rows - mean_t[b_idx, c_idx]).detach().float().cpu())
                res_s[name].append((flat_rows - mean_s[b_idx, t_idx]).detach().float().cpu())
            if bool(has_win.any()):
                mean_f, lat_f = _pool_features(safe, valid, coords)
                sel = has_win.nonzero(as_tuple=False).flatten()
                feats[name]["mean"].append(mean_f[sel].detach().cpu().to(dtype=torch.float64))
                feats[name]["lateralized"].append(lat_f[sel].detach().cpu().to(dtype=torch.float64))
            del tap, x, safe, sq
        if bool(has_win.any()):
            target_chunks.append(targets[has_win.cpu()])
        del states, tap_map, stem

    def cat(parts):
        return torch.cat(parts, dim=0) if parts else None

    return {
        "windows": windows,
        "valid_tokens": valid_tokens,
        "sampled_tokens": sampled,
        "rows": {name: cat(rows[name]) for name in taps},
        "res_t": {name: cat(res_t[name]) for name in taps},
        "res_s": {name: cat(res_s[name]) for name in taps},
        "features": {
            name: {pool: cat(feats[name][pool]) for pool in ("mean", "lateralized")}
            for name in taps
        },
        "targets": cat(target_chunks),
        "energy": energy,
    }


def ridge_fit(x: torch.Tensor, y: torch.Tensor, lam: float = 1.0) -> Dict[str, torch.Tensor]:
    """Closed-form multi-output ridge with calibration-only feature scaling."""
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    z = (x - mean) / std
    y_mean = y.mean(dim=0, keepdim=True)
    gram = z.T @ z + lam * torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
    weights = torch.linalg.solve(gram, z.T @ (y - y_mean))
    return {"mean": mean, "std": std, "weights": weights, "y_mean": y_mean, "lambda": lam}


def ridge_apply(model: Dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    z = (x - model["mean"]) / model["std"]
    return z @ model["weights"] + model["y_mean"]


def r2_scores(pred: torch.Tensor, y_eval: torch.Tensor, y_mean: torch.Tensor):
    denom = (y_eval - y_mean).square().sum(dim=0)
    sse = (y_eval - pred).square().sum(dim=0)
    out = []
    for k in range(y_eval.shape[1]):
        if float(denom[k]) <= 1e-12:
            out.append(None)
        else:
            out.append(_finite(1.0 - float(sse[k] / denom[k])))
    return out


def auc_score(scores: torch.Tensor, labels: torch.Tensor) -> Optional[float]:
    """Rank-based binary AUC with tie correction; None if a class is absent."""
    scores = scores.double().flatten()
    labels = labels.double().flatten()
    pos = labels > 0.5
    npos, nneg = int(pos.sum()), int((~pos).sum())
    if npos == 0 or nneg == 0:
        return None
    order = torch.argsort(scores)
    ranks = torch.empty(len(scores), dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    unique, inverse, counts = torch.unique(scores, return_inverse=True, return_counts=True)
    if int((counts > 1).sum()) > 0:
        sums = torch.zeros(len(unique), dtype=torch.float64).index_add_(0, inverse, ranks)
        ranks = sums[inverse] / counts[inverse].double()
    auc = (ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
    return _finite(float(auc))


def classification_metrics(model, x_eval, y_eval) -> Dict[str, Any]:
    """Score a ridge binary readout: AUC, threshold accuracy, Pearson."""
    pred = ridge_apply(model, x_eval).flatten().double()
    labels = y_eval.flatten().double()
    pos = labels > 0.5
    acc = None
    if int(pos.sum()) > 0 and int((~pos).sum()) > 0:
        acc = _finite(float(((pred > 0.5) == pos).double().mean()))
    pearson = None
    pc = pred - pred.mean()
    lc = labels - labels.mean()
    norm = math.sqrt(float(pc.square().sum() * lc.square().sum()))
    if norm > 1e-12:
        pearson = _finite(float((pc * lc).sum() / norm))
    return {"auc": auc_score(pred, labels), "accuracy": acc, "pearson": pearson}


def compare_decodability(
    cal: Dict[str, Any],
    ev: Dict[str, Any],
    taps: Sequence[str],
    lam: float = 1.0,
) -> Dict[str, Any]:
    """Refit-ridge physiological decodability for arbitrary tap lists.

    Mirrors round-3 semantics: fit on calibration, score on evaluation with
    the calibration intercept in the R2 denominator.
    """
    from scripts.sadl_transmission import TARGET_GROUPS, TARGET_SLICES

    y_cal, y_eval = cal["targets"], ev["targets"]
    report: Dict[str, Any] = {}
    for tap in taps:
        tap_report: Dict[str, Any] = {}
        for pool in ("mean", "lateralized"):
            x_cal = cal["features"][tap][pool]
            x_eval = ev["features"][tap][pool]
            pool_report: Dict[str, Any] = {}
            for group in TARGET_GROUPS:
                name, components = group
                sl = TARGET_SLICES[name]
                if x_cal is None or x_eval is None or y_cal is None or y_eval is None:
                    pool_report[name] = {"r2": None, "n_cal": 0, "n_eval": 0}
                    continue
                cal_mask = torch.isfinite(y_cal[:, sl]).all(dim=1) & torch.isfinite(x_cal).all(dim=1)
                eval_mask = torch.isfinite(y_eval[:, sl]).all(dim=1) & torch.isfinite(x_eval).all(dim=1)
                nc, ne = int(cal_mask.sum()), int(eval_mask.sum())
                if nc < 2 or ne < 1:
                    pool_report[name] = {"r2": None, "n_cal": nc, "n_eval": ne}
                    continue
                model = ridge_fit(x_cal[cal_mask], y_cal[cal_mask][:, sl], lam)
                pred = ridge_apply(model, x_eval[eval_mask])
                r2s = r2_scores(pred, y_eval[eval_mask][:, sl], model["y_mean"])
                finite = [v for v in r2s if v is not None]
                pool_report[name] = {
                    "r2": float(sum(finite) / len(finite)) if finite else None,
                    "r2_components": r2s,
                    "n_cal": nc,
                    "n_eval": ne,
                }
            tap_report[pool] = pool_report
        report[tap] = tap_report
    return report


def task_labels(corpus_dir, window_uids: Sequence[int]) -> List[Dict[str, Any]]:
    """Join window UIDs through the shard manifests to recording session labels."""
    import pyarrow.parquet as pq

    corpus = Path(corpus_dir)
    rec_table = pq.read_table(corpus / "recordings.parquet")
    sessions = dict(zip(
        rec_table.column("recording_id").to_pylist(),
        rec_table.column("session_id").to_pylist(),
    ))
    subjects = dict(zip(
        rec_table.column("recording_id").to_pylist(),
        rec_table.column("subject_id").to_pylist(),
    ))
    uid_map: Dict[int, Tuple[int, int]] = {}
    for manifest in sorted((corpus / "manifests").rglob("*.parquet")):
        table = pq.read_table(manifest, columns=["window_uid", "recording_id", "window_index"])
        for uid, rec, win in zip(
            table.column("window_uid").to_pylist(),
            table.column("recording_id").to_pylist(),
            table.column("window_index").to_pylist(),
        ):
            uid_map[int(uid)] = (int(rec), int(win))
    labels = []
    for uid in window_uids:
        uid = int(uid)
        if uid not in uid_map:
            raise KeyError(f"window_uid {uid} missing from corpus manifests")
        rec, win = uid_map[uid]
        session = sessions[rec]
        labels.append({
            "window_uid": uid,
            "recording_id": rec,
            "window_index": win,
            "session": session,
            "task": RUN_TASKS[session],
            "subject": subjects[rec],
        })
    return labels


def contrast_labels(labels: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Binary label vectors (or None-marked NaN rows) per contrast.

    Rows outside both classes of a contrast are NaN and must be excluded.
    """
    out: Dict[str, List[float]] = {name: [] for name in CONTRASTS}
    for entry in labels:
        for name, (pos, neg) in CONTRASTS.items():
            if entry["task"] in pos:
                out[name].append(1.0)
            elif entry["task"] in neg:
                out[name].append(0.0)
            else:
                out[name].append(float("nan"))
    return {name: torch.tensor(values, dtype=torch.float64) for name, values in out.items()}


def spectral_sensitivity(stem, samples: torch.Tensor, device: str) -> Dict[str, Any]:
    """Per-frequency sensitivity of the stem output through the spectral path.

    ``samples``: (n, patch_len) real patch waveforms. For each token, the
    Jacobian J = dH/dS with S = log1p(|rfft(x)|) isolates the spectral
    pathway: the linear and conv branch outputs are detached constants, so J
    is exact for the spectral path (including the final LayerNorm coupling),
    not an approximation. Column f of J measures how frequency bin f of the
    log-magnitude spectrum moves the stem output.
    """
    stem = stem.to(device).eval()
    if getattr(stem, "spec_proj", None) is None:
        raise ValueError("stem has no spectral branch")
    patch_len = samples.shape[-1]
    n_bins = patch_len // 2 + 1
    cols = torch.zeros(n_bins, dtype=torch.float64)
    count = 0
    for chunk in samples.split(256):
        chunk = chunk.to(device).float()
        with torch.no_grad():
            base = stem.proj(chunk)
            if stem.conv_branches is not None:
                x = chunk.reshape(chunk.shape[0], 1, patch_len)
                pooled = []
                for branch in stem.conv_branches:
                    feat = torch.nn.functional.gelu(branch(x))
                    pooled.append(feat.mean(dim=-1))
                    pooled.append(feat.amax(dim=-1))
                conv_feat = torch.cat(pooled, dim=-1)
                base = base + stem.conv_proj(conv_feat)

        def spectral_only(spec, const):
            hidden = const + stem.spec_proj(stem.spec_norm(spec))
            return stem.norm(hidden)

        specs = torch.log1p(torch.fft.rfft(chunk, dim=-1).abs()).to(chunk.dtype)
        jac = torch.func.vmap(torch.func.jacrev(spectral_only))(specs, base)
        # jac: (n, hidden, n_bins)
        cols += jac.square().sum(dim=(0, 1)).cpu().to(torch.float64)
        count += chunk.shape[0]
    cols = cols / max(count, 1)
    total = float(cols.sum())
    freqs = torch.arange(n_bins, dtype=torch.float64) * (256.0 / patch_len)
    bands = {
        "delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha_mu": (8.0, 13.0),
        "beta": (13.0, 30.0), "gamma": (30.0, 200.0),
    }
    band_share = {}
    for name, (lo, hi) in bands.items():
        sel = (freqs >= lo) & (freqs < hi)
        band_share[name] = float(cols[sel].sum() / total) if total > 0 else None
    return {
        "sensitivity_per_bin": cols.tolist(),
        "freqs_hz": freqs.tolist(),
        "band_share": band_share,
        "tokens": count,
        "note": (
            "mean squared column norm of dH/dS per frequency bin, spectral "
            "path only; patch_len 128 @ 256 Hz gives 2 Hz bins, so delta/theta "
            "resolution is coarse"
        ),
    }
