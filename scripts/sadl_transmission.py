"""Task-conditioned SADL transmission diagnostics and LUNA compression report.

Offline, read-only diagnostics over ``EEGBatch`` objects. Every forward pass is
unmasked (``mask=None``) and honours ``valid``; model parameters, gradients,
training flags and the global RNG are left untouched. No classifier is trained:
the fixed linear readouts are closed-form ridge regressions fit on calibration
subjects and scored on disjoint evaluation subjects.

Targets are label-free proxies computed from input patches only. They are NOT
motor-imagery (MI) labels or clinically-defined ERD/ERS measures.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from neobert.eeg.capacity import (
    excitation_capacity,
    sample_indices,
    transmission_capacity,
)

__all__ = ["transmission_report", "luna_report"]

TAP_NAMES = ("stem", "states_2", "last")
MID_STATE_INDEX = 2
MAX_TOKENS = 4096
PROBE_SEED = 13
RIDGE_LAMBDA = 1.0
LATERAL_MIN_X_M = 0.015
POSTERIOR_MAX_Y_M = -0.015
BAND_ORDER = ("delta", "theta", "alpha_mu", "beta", "gamma")
BANDS_HZ = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha_mu": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma": (30.0, 45.0),
}
TARGET_GROUPS = (
    ("lateral_mu_beta_asymmetry", ("mu_asymmetry", "beta_asymmetry")),
    ("posterior_alpha", ("log_alpha_power",)),
    (
        "spatial_covariance",
        ("top_eigenvalue_fraction", "effective_rank", "mean_abs_offdiag_corr"),
    ),
    ("temporal_bandpower_envelope", ("alpha_std", "beta_std", "alpha_beta_corr")),
    ("stable_part_readout", BAND_ORDER),
    ("nuisance_amplitude", ("log_rms", "channel_rms_cv")),
)
TARGET_SLICES: Dict[str, slice] = {}
_start = 0
for _name, _components in TARGET_GROUPS:
    TARGET_SLICES[_name] = slice(_start, _start + len(_components))
    _start += len(_components)
TARGET_DIM = _start
_NAN = float("nan")


def _finite(value: Any) -> Optional[float]:
    """Return a finite Python float or ``None`` (never NaN/Inf)."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _attr(batch: Any, name: str, default: Any = None) -> Any:
    if isinstance(batch, dict):
        return batch.get(name, default)
    return getattr(batch, name, default)


def _resolve_trunk(module: Any) -> Any:
    if hasattr(module, "stem") and hasattr(module, "encoder"):
        return module
    inner = getattr(module, "trunk", None)
    if inner is not None and hasattr(inner, "stem") and hasattr(inner, "encoder"):
        return inner
    raise ValueError(
        "trunk must be an EEGNeoBERT/LUNAEGNeoBERT encoder "
        "(or a wrapper with a compatible .trunk)"
    )


@contextmanager
def _readonly_eval(module: Any, device_type: str):
    """Temporarily eval + no-grad + autocast-off, restoring training flags."""
    modes = [(sub, sub.training) for sub in module.modules()]
    module.eval()
    try:
        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        for sub, training in modes:
            sub.training = training


def _batch_parts(batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (patches, coords, valid) for an EEGBatch; mask is ignored."""
    patches = _attr(batch, "patches")
    coords = _attr(batch, "coords")
    if not torch.is_tensor(patches) or not torch.is_tensor(coords):
        raise ValueError("batch must provide tensor patches and coords")
    if patches.dim() != 4:
        raise ValueError("patches must be (batch, time_windows, channels, patch_len)")
    batch_size, times, channels, patch_len = patches.shape
    if tuple(coords.shape) != (batch_size, times, channels, 4):
        raise ValueError("coords must be (batch, time_windows, channels, 4)")
    valid = _attr(batch, "valid", None)
    if valid is None:
        valid = torch.ones(
            batch_size, times, channels, dtype=torch.bool, device=patches.device
        )
    else:
        if not torch.is_tensor(valid) or valid.dtype != torch.bool:
            raise TypeError("valid must be a boolean tensor")
        if valid.shape == (batch_size, times, channels):
            pass
        elif valid.shape == (batch_size, times * channels):
            valid = valid.reshape(batch_size, times, channels)
        else:
            raise ValueError(
                "valid must be (batch, time_windows, channels) or "
                "(batch, time_windows * channels)"
            )
        valid = valid.to(device=patches.device)
    return patches, coords, valid


def _norm_subject(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if torch.is_tensor(value):
        value = value.item()
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def _collect_subjects(batches: Sequence[Any]) -> Tuple[set, bool]:
    found: set = set()
    missing = 0
    for batch in batches:
        raw = _attr(batch, "subject_ids", None)
        if raw is None:
            missing += 1
            continue
        if torch.is_tensor(raw):
            values = raw.detach().cpu().reshape(-1).tolist()
        elif isinstance(raw, (list, tuple, set)):
            values = list(raw)
        else:
            values = [raw]
        for value in values:
            found.add(_norm_subject(value))
    return found, bool(batches) and missing == 0


def _one_sided_psd(x: torch.Tensor, sfreq: float):
    """One-sided PSD density in input^2/Hz, plus freqs and df."""
    n = x.shape[-1]
    spec = torch.fft.rfft(x.float(), dim=-1)
    psd = (spec.real.square() + spec.imag.square()) * (2.0 / (sfreq * n))
    psd[..., 0] = psd[..., 0] * 0.5
    if n % 2 == 0:
        psd[..., -1] = psd[..., -1] * 0.5
    freqs = torch.fft.rfftfreq(
        n, d=1.0 / sfreq, device=x.device, dtype=torch.float32
    )
    return psd, freqs, sfreq / float(n)


def _band_power_from_psd(
    psd: torch.Tensor, freqs: torch.Tensor, df: float
) -> torch.Tensor:
    cols = []
    for band in BAND_ORDER:
        lo, hi = BANDS_HZ[band]
        mask = (freqs >= lo) & (freqs < hi)
        if bool(mask.any()):
            cols.append(psd[..., mask].sum(dim=-1) * df)
        else:
            cols.append(
                torch.full(
                    psd.shape[:-1], _NAN, dtype=psd.dtype, device=psd.device
                )
            )
    return torch.stack(cols, dim=-1)


def _pool_features(
    hidden_masked: torch.Tensor,
    valid: torch.Tensor,
    coords: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-window stable mean and hemisphere-lateralized readout features."""
    h = hidden_masked.float()
    x = coords[..., 0]
    masks = (
        valid,
        valid & (x < -LATERAL_MIN_X_M),
        valid & (x > LATERAL_MIN_X_M),
        valid & (x.abs() <= LATERAL_MIN_X_M),
    )
    pools = []
    for mask in masks:
        w = mask.to(h.dtype).unsqueeze(-1)
        total = (h * w).sum(dim=(1, 2))
        count = mask.to(h.dtype).sum(dim=(1, 2)).clamp_min(1.0).unsqueeze(-1)
        pools.append(total / count)
    mean, left, right, mid = pools
    lateralized = torch.cat((left, right, left - right, mid), dim=-1)
    return mean, lateralized

def _window_targets(
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    sfreq: float,
) -> torch.Tensor:
    """Label-free window targets from raw patches (CPU float64, NaN if undefined)."""
    device = patches.device
    batch_size, times, channels, patch_len = patches.shape
    eps = 1e-12
    patches_f = patches.float()
    if not bool(valid.all()):
        patches_f = patches_f.masked_fill(~valid.unsqueeze(-1), 0.0)
    w = valid.float()
    ch_valid = valid.any(dim=1)
    full_ch = valid.all(dim=1)

    # Channel coordinates averaged over each channel's valid time tokens.
    coords_xyz = coords[..., :3].float()
    if not bool(valid.all()):
        coords_xyz = coords_xyz.masked_fill(~valid.unsqueeze(-1), 0.0)
    w4 = w.unsqueeze(-1)
    xyz = coords_xyz.sum(dim=1) / w4.sum(dim=1).clamp_min(1.0)
    x_pos, y_pos = xyz[..., 0], xyz[..., 1]

    # Proper spectral units: full-window periodogram for 15 s concatenated patches.
    length = times * patch_len
    signal = patches_f.permute(0, 2, 1, 3).reshape(
        batch_size, channels, length
    )
    psd_full, freqs_full, df_full = _one_sided_psd(signal, sfreq)
    bp_full = _band_power_from_psd(psd_full, freqs_full, df_full)
    psd_patch, freqs_patch, df_patch = _one_sided_psd(patches_f, sfreq)
    bp_patch = _band_power_from_psd(psd_patch, freqs_patch, df_patch)
    n_t_ch = w.sum(dim=1).clamp_min(1.0)
    bp_patch_mean = (bp_patch * w.unsqueeze(-1)).sum(dim=1) / n_t_ch.unsqueeze(-1)
    bp_ch = torch.where(full_ch.unsqueeze(-1), bp_full, bp_patch_mean)

    # Lateral mu/beta asymmetry: (left - right) / (left + right).
    lateral = torch.full((batch_size, 2), _NAN, dtype=torch.float32, device=device)
    side_l = ch_valid & (x_pos < -LATERAL_MIN_X_M)
    side_r = ch_valid & (x_pos > LATERAL_MIN_X_M)
    has_sides = side_l.any(dim=1) & side_r.any(dim=1)
    l_den = side_l.float().sum(dim=1).clamp_min(1.0)
    r_den = side_r.float().sum(dim=1).clamp_min(1.0)
    for j, band_index in enumerate((2, 3)):  # alpha_mu, beta
        band = bp_ch[..., band_index]
        left = (band * side_l.float()).sum(dim=1) / l_den
        right = (band * side_r.float()).sum(dim=1) / r_den
        asym = (left - right) / (left + right).clamp_min(eps)
        lateral[:, j] = torch.where(has_sides, asym, lateral[:, j])

    # Posterior alpha: log mean alpha/mu band power over posterior channels.
    post = ch_valid & (y_pos < POSTERIOR_MAX_Y_M)
    alpha_power = (bp_ch[..., 2] * post.float()).sum(dim=1) / post.float().sum(
        dim=1
    ).clamp_min(1.0)
    posterior_alpha = torch.log(alpha_power.clamp_min(eps)).where(
        post.any(dim=1), torch.full_like(alpha_power, _NAN)
    )

    # Spatial covariance descriptors of full-window valid channels.
    spatial = torch.full((batch_size, 3), _NAN, dtype=torch.float32, device=device)
    for b in range(batch_size):
        sel = full_ch[b].nonzero(as_tuple=False).flatten()
        n_ch = int(sel.numel())
        if n_ch < 2:
            continue
        sig = signal[b, sel]
        if not bool(torch.isfinite(sig).all()):
            continue
        sig = sig - sig.mean(dim=-1, keepdim=True)
        cov = (sig @ sig.T) / float(length)
        var = cov.diagonal().clamp_min(0.0)
        std = var.sqrt().clamp_min(eps)
        corr = (cov / (std[:, None] * std[None, :])).clamp(-1.0, 1.0)
        corr.fill_diagonal_(1.0)
        if not bool(torch.isfinite(corr).all()):
            continue
        vals = torch.linalg.eigvalsh(corr).clamp_min(0.0)
        total = vals.sum().clamp_min(eps)
        probs = vals / total
        top_fraction = vals[-1] / total
        eff_rank = torch.exp(-(probs * torch.log(probs.clamp_min(eps))).sum())
        off = corr.abs().sum() - corr.diagonal().abs().sum()
        spatial[b, 0] = top_fraction
        spatial[b, 1] = eff_rank
        spatial[b, 2] = off / float(n_ch * (n_ch - 1))

    # Temporal bandpower envelope from per-patch spectra.
    t_valid = valid.any(dim=2)
    n_ch_t = w.sum(dim=2).clamp_min(1.0)
    bp_t = (bp_patch * w.unsqueeze(-1)).sum(dim=2) / n_ch_t.unsqueeze(-1)
    alpha_log = torch.log(bp_t[..., 2].clamp_min(eps))
    beta_log = torch.log(bp_t[..., 3].clamp_min(eps))
    t_count = t_valid.float().sum(dim=1)
    t_den = t_count.clamp_min(1.0)
    mean_a = (alpha_log * t_valid).sum(dim=1) / t_den
    mean_b = (beta_log * t_valid).sum(dim=1) / t_den
    var_a = (((alpha_log - mean_a[:, None]) ** 2) * t_valid).sum(dim=1) / t_den
    var_b = (((beta_log - mean_b[:, None]) ** 2) * t_valid).sum(dim=1) / t_den
    cov_ab = (
        ((alpha_log - mean_a[:, None]) * (beta_log - mean_b[:, None])) * t_valid
    ).sum(dim=1) / t_den
    std_a, std_b = var_a.clamp_min(0.0).sqrt(), var_b.clamp_min(0.0).sqrt()
    ab_den = std_a * std_b
    corr_ab = torch.where(
        ab_den > eps, cov_ab / ab_den.clamp_min(eps), torch.zeros_like(ab_den)
    ).clamp(-1.0, 1.0)
    envelope = torch.stack((std_a, std_b, corr_ab), dim=-1)
    envelope = envelope.masked_fill((t_count < 2)[:, None], _NAN)

    # Stable-part readout: log median-over-time per-patch band profile.
    stable = torch.full(
        (batch_size, len(BAND_ORDER)), _NAN, dtype=torch.float32, device=device
    )
    for b in range(batch_size):
        sel_t = t_valid[b].nonzero(as_tuple=False).flatten()
        if sel_t.numel() == 0:
            continue
        median_bp = bp_t[b, sel_t].median(dim=0).values
        stable[b] = torch.log(median_bp.clamp_min(eps))

    # Nuisance amplitude control target.
    token_ms = patches_f.square().mean(dim=-1)
    valid_count = w.sum(dim=(1, 2))
    mean_ms = (token_ms * w).sum(dim=(1, 2)) / valid_count.clamp_min(1.0)
    log_rms = 0.5 * torch.log(mean_ms.clamp_min(eps))
    log_rms = torch.where(valid_count > 0, log_rms, torch.full_like(log_rms, _NAN))
    ch_ms = (token_ms * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
    ch_count = ch_valid.float().sum(dim=1)
    ch_mean = (ch_ms * ch_valid.float()).sum(dim=1) / ch_count.clamp_min(1.0)
    ch_var = (
        ((ch_ms - ch_mean[:, None]) ** 2) * ch_valid.float()
    ).sum(dim=1) / ch_count.clamp_min(1.0)
    ch_cv = ch_var.clamp_min(0.0).sqrt() / ch_mean.clamp_min(eps)
    ch_cv = torch.where(ch_count >= 2, ch_cv, torch.zeros_like(ch_cv))
    nuisance = torch.stack((log_rms, ch_cv), dim=-1)

    targets = torch.cat(
        (
            lateral,
            posterior_alpha.unsqueeze(-1),
            spatial,
            envelope,
            stable,
            nuisance,
        ),
        dim=-1,
    )
    targets = torch.where(
        torch.isfinite(targets), targets, torch.full_like(targets, _NAN)
    )
    return targets.detach().to(device="cpu", dtype=torch.float64)

def _forward_taps(
    trunk: Any,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Unmasked forward; returns stem, states[2], and final normalized state."""
    batch_size, times, channels, patch_len = patches.shape
    grid = (times, channels)
    tokens = patches.reshape(batch_size, times * channels, patch_len).float()
    coords_f = coords.float()
    if not bool(valid.all()):
        coords_f = coords_f.masked_fill(~valid.unsqueeze(-1), 0.0)
    coords_flat = coords_f.reshape(batch_size, times * channels, 4)
    valid_flat = valid.reshape(batch_size, times * channels)
    states = trunk(
        tokens, coords=coords_flat, mask=None, valid=valid_flat, grid=grid
    )
    if not isinstance(states, (tuple, list)):
        states = getattr(states, "hidden_states", states)
    states = tuple(states)
    if len(states) <= MID_STATE_INDEX:
        raise ValueError(
            f"trunk must return at least {MID_STATE_INDEX + 1} hidden states"
        )
    tokens_masked = tokens.masked_fill(~valid_flat.unsqueeze(-1), 0.0)
    stem = trunk.stem(tokens_masked, grid=grid)
    taps = {"stem": stem, "states_2": states[MID_STATE_INDEX], "last": states[-1]}
    expected = (batch_size, times * channels)
    for name, tap in taps.items():
        if tap.ndim != 3 or tuple(tap.shape[:2]) != expected:
            raise ValueError(
                f"tap {name} has shape {tuple(tap.shape)}, expected {expected} + (H,)"
            )
    return taps


def _cat_or_none(chunks: List[torch.Tensor]) -> Optional[torch.Tensor]:
    if not chunks:
        return None
    return torch.cat(chunks, dim=0)


def _collect_split(
    trunk: Any,
    batches: Sequence[Any],
    sfreq: float,
    seed_offset: int,
) -> Dict[str, Any]:
    quota = max(1, MAX_TOKENS // max(1, len(batches)))
    rows: Dict[str, List[torch.Tensor]] = {name: [] for name in TAP_NAMES}
    res_t: Dict[str, List[torch.Tensor]] = {name: [] for name in TAP_NAMES}
    res_s: Dict[str, List[torch.Tensor]] = {name: [] for name in TAP_NAMES}
    feats: Dict[str, Dict[str, List[torch.Tensor]]] = {
        name: {"mean": [], "lateralized": []} for name in TAP_NAMES
    }
    target_chunks: List[torch.Tensor] = []
    energy = {
        name: {"total": 0.0, "temporal": 0.0, "spatial": 0.0}
        for name in TAP_NAMES
    }
    valid_tokens = 0
    sampled_tokens = 0
    windows = 0
    shapes: List[Tuple[int, int, int, int]] = []

    for batch_index, batch in enumerate(batches):
        patches, coords, valid = _batch_parts(batch)
        batch_size, times, channels, patch_len = patches.shape
        shapes.append((batch_size, times, channels, patch_len))
        valid_tokens += int(valid.sum())
        targets = _window_targets(patches, coords, valid, sfreq)
        taps = _forward_taps(trunk, patches, coords, valid)

        nvalid = int(valid.sum())
        if nvalid > 0:
            idx = sample_indices(
                valid, min(quota, nvalid), seed=seed_offset + batch_index
            )
            b_idx = idx // (times * channels)
            rem = idx % (times * channels)
            t_idx = rem // channels
            c_idx = rem % channels
        else:
            idx = torch.empty(0, dtype=torch.long, device=patches.device)
            b_idx = t_idx = c_idx = idx
        sampled_tokens += int(idx.numel())

        has_win = valid.flatten(1).any(dim=1)
        windows += int(has_win.sum())
        vf = valid.float()
        n_t = vf.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        n_s = vf.sum(dim=2).clamp_min(1.0).unsqueeze(-1)

        for name in TAP_NAMES:
            tap = taps[name]
            hidden = tap.shape[-1]
            x = tap.reshape(batch_size, times, channels, hidden).float()
            safe = x.masked_fill(~valid.unsqueeze(-1), 0.0)
            sq = safe.square()
            total_e = float(sq.sum())
            sum_t = safe.sum(dim=1)
            temporal_e = float(
                (sq.sum(dim=1) - sum_t.square() / n_t).clamp_min(0.0).sum()
            )
            sum_s = safe.sum(dim=2)
            spatial_e = float(
                (sq.sum(dim=2) - sum_s.square() / n_s).clamp_min(0.0).sum()
            )
            energy[name]["total"] += total_e
            energy[name]["temporal"] += temporal_e
            energy[name]["spatial"] += spatial_e
            if idx.numel() > 0:
                flat_rows = safe.reshape(batch_size * times * channels, hidden)[idx]
                mean_t = sum_t / n_t
                mean_s = sum_s / n_s
                rows[name].append(flat_rows.detach().float().cpu())
                res_t[name].append(
                    (flat_rows - mean_t[b_idx, c_idx]).detach().float().cpu()
                )
                res_s[name].append(
                    (flat_rows - mean_s[b_idx, t_idx]).detach().float().cpu()
                )
            if bool(has_win.any()):
                mean_f, lat_f = _pool_features(safe, valid, coords)
                sel = has_win.nonzero(as_tuple=False).flatten()
                feats[name]["mean"].append(
                    mean_f[sel].detach().to(device="cpu", dtype=torch.float64)
                )
                feats[name]["lateralized"].append(
                    lat_f[sel].detach().to(device="cpu", dtype=torch.float64)
                )
            del safe, sq
        if bool(has_win.any()):
            target_chunks.append(targets[has_win.cpu()])
        del taps

    return {
        "shapes": shapes,
        "valid_tokens": valid_tokens,
        "sampled_tokens": sampled_tokens,
        "windows": windows,
        "rows": {name: _cat_or_none(rows[name]) for name in TAP_NAMES},
        "res_t": {name: _cat_or_none(res_t[name]) for name in TAP_NAMES},
        "res_s": {name: _cat_or_none(res_s[name]) for name in TAP_NAMES},
        "features": {
            name: {
                pool: _cat_or_none(feats[name][pool])
                for pool in ("mean", "lateralized")
            }
            for name in TAP_NAMES
        },
        "targets": _cat_or_none(target_chunks),
        "energy": energy,
    }


def _excitation_or_none(rows: Optional[torch.Tensor]) -> Optional[float]:
    if (
        rows is None
        or rows.shape[0] < 2
        or not bool(torch.isfinite(rows).all())
    ):
        return None
    return _finite(excitation_capacity(rows))


def _split_capacity(split: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "valid_tokens": int(split["valid_tokens"]),
        "sampled_tokens": int(split["sampled_tokens"]),
        "windows": int(split["windows"]),
        "taps": {},
        "transmission": {},
    }
    for name in TAP_NAMES:
        rows = split["rows"][name]
        energy = split["energy"][name]
        total = energy["total"]
        if total > 1e-12 and math.isfinite(total):
            t_frac = _finite(max(0.0, min(1.0, energy["temporal"] / total)))
            s_frac = _finite(max(0.0, min(1.0, energy["spatial"] / total)))
        else:
            t_frac = s_frac = None
        result["taps"][name] = {
            "sample_count": 0 if rows is None else int(rows.shape[0]),
            "excitation": _excitation_or_none(rows),
            "temporal_excitation": _excitation_or_none(split["res_t"][name]),
            "spatial_excitation": _excitation_or_none(split["res_s"][name]),
            "temporal_energy_fraction": t_frac,
            "spatial_energy_fraction": s_frac,
        }
    for src, dst in (
        ("stem", "states_2"),
        ("states_2", "last"),
        ("stem", "last"),
    ):
        h, z = split["rows"][src], split["rows"][dst]
        value = None
        if (
            h is not None
            and z is not None
            and h.shape[0] >= 2
            and h.shape[0] == z.shape[0]
            and bool(torch.isfinite(h).all())
            and bool(torch.isfinite(z).all())
        ):
            value = _finite(transmission_capacity(h, z))
        result["transmission"][f"{src}_to_{dst}"] = value
    return result


def _ridge_scores(
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Closed-form ridge fit on calibration rows; score on evaluation rows."""
    mean = x_cal.mean(dim=0)
    std = x_cal.std(dim=0, unbiased=False).clamp_min(1e-6)
    z_cal = (x_cal - mean) / std
    z_eval = (x_eval - mean) / std
    y_mean = y_cal.mean(dim=0, keepdim=True)
    gram = z_cal.T @ z_cal
    gram = gram + RIDGE_LAMBDA * torch.eye(
        gram.shape[0], dtype=gram.dtype, device=gram.device
    )
    rhs = z_cal.T @ (y_cal - y_mean)
    weights = torch.linalg.solve(gram, rhs)
    pred = z_eval @ weights + y_mean
    denom = (y_eval - y_mean).square().sum(dim=0)
    sse = (y_eval - pred).square().sum(dim=0)
    r2s: List[Optional[float]] = []
    pearson: List[Optional[float]] = []
    for k in range(y_cal.shape[1]):
        if float(denom[k]) <= 1e-12:
            r2s.append(None)
        else:
            r2s.append(_finite(1.0 - float(sse[k] / denom[k])))
        true_k = y_eval[:, k] - y_eval[:, k].mean()
        pred_k = pred[:, k] - pred[:, k].mean()
        norm = math.sqrt(float(true_k.square().sum() * pred_k.square().sum()))
        if norm <= 1e-12:
            pearson.append(None)
        else:
            value = float((true_k * pred_k).sum() / norm)
            pearson.append(_finite(max(-1.0, min(1.0, value))))
    return r2s, pearson

def _mean_available(values: Sequence[Optional[float]]) -> Optional[float]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(sum(finite) / len(finite)) if finite else None


def _empty_target_entry(components: Sequence[str], n_cal: int, n_eval: int):
    count = len(components)
    return {
        "components": list(components),
        "n_cal": int(n_cal),
        "n_eval": int(n_eval),
        "r2": None,
        "pearson": None,
        "r2_components": [None] * count,
        "pearson_components": [None] * count,
    }


def _decodability(cal: Dict[str, Any], ev: Dict[str, Any]) -> Dict[str, Any]:
    y_cal, y_eval = cal["targets"], ev["targets"]
    n_cal = 0 if y_cal is None else int(y_cal.shape[0])
    n_eval = 0 if y_eval is None else int(y_eval.shape[0])
    report: Dict[str, Any] = {
        "probe": "fixed closed-form ridge linear regression (multi-output)",
        "ridge_lambda": RIDGE_LAMBDA,
        "feature_scaling": "calibration mean/std only (std floor 1e-6)",
        "target_scaling": "none (calibration intercept)",
        "feature_pools": {
            "mean": "mean over valid tokens (time-stable pooled readout)",
            "lateralized": "[left, right, left-right, midline] token means (4H)",
        },
        "target_groups": {name: list(comps) for name, comps in TARGET_GROUPS},
        "taps": {},
    }
    for tap in TAP_NAMES:
        report["taps"][tap] = {}
        for pool in ("mean", "lateralized"):
            x_cal = cal["features"][tap][pool]
            x_eval = ev["features"][tap][pool]
            pool_report: Dict[str, Any] = {}
            for group, components in TARGET_GROUPS:
                count = len(components)
                if (
                    y_cal is None
                    or y_eval is None
                    or x_cal is None
                    or x_eval is None
                    or x_cal.shape[0] == 0
                    or x_eval.shape[0] == 0
                ):
                    pool_report[group] = _empty_target_entry(
                        components, 0, 0
                    )
                    continue
                sl = TARGET_SLICES[group]
                cal_mask = torch.isfinite(y_cal[:, sl]).all(dim=1) & torch.isfinite(
                    x_cal
                ).all(dim=1)
                eval_mask = torch.isfinite(y_eval[:, sl]).all(dim=1) & torch.isfinite(
                    x_eval
                ).all(dim=1)
                nc, ne = int(cal_mask.sum()), int(eval_mask.sum())
                if nc < 2 or ne < 1 or x_cal.shape[1] == 0:
                    entry = _empty_target_entry(components, nc, ne)
                else:
                    r2s, pearsons = _ridge_scores(
                        x_cal[cal_mask],
                        y_cal[cal_mask][:, sl],
                        x_eval[eval_mask],
                        y_eval[eval_mask][:, sl],
                    )
                    entry = {
                        "components": list(components),
                        "n_cal": nc,
                        "n_eval": ne,
                        "r2": _mean_available(r2s),
                        "pearson": _mean_available(pearsons),
                        "r2_components": r2s,
                        "pearson_components": pearsons,
                    }
                assert len(entry["r2_components"]) == count
                pool_report[group] = entry
            report["taps"][tap][pool] = pool_report
    return report


def _geometry(shapes: Sequence[Tuple[int, int, int, int]], sfreq: float) -> Dict[str, Any]:
    patch_samples = sorted({shape[3] for shape in shapes})
    time_windows = sorted({shape[1] for shape in shapes})
    channels = sorted({shape[2] for shape in shapes})
    batch_sizes = sorted({shape[0] for shape in shapes})
    return {
        "sfreq_hz": float(sfreq),
        "batch_sizes": batch_sizes,
        "time_windows": time_windows,
        "channels": channels,
        "patch_samples": patch_samples,
        "patch_seconds": [float(p / sfreq) for p in patch_samples],
        "window_seconds": sorted(
            {float(times * patch / sfreq) for _, times, _, patch in shapes}
        ),
        "full_window_df_hz": sorted(
            {float(sfreq / (times * patch)) for _, times, _, patch in shapes}
        ),
        "patch_df_hz": [float(sfreq / p) for p in patch_samples],
    }


def _target_metadata(
    shapes: Sequence[Tuple[int, int, int, int]], sfreq: float
) -> Dict[str, Any]:
    geometry = _geometry(shapes, sfreq)
    return {
        "source": "input patches only (label-free; no labels or classifier training)",
        "proxy_note": (
            "Band-power asymmetry, posterior alpha power, covariance structure, "
            "temporal envelopes, stable band profile, and amplitude are "
            "signal-derived proxies, NOT labeled motor-imagery (MI) labels or "
            "clinically-defined ERD/ERS measures."
        ),
        "bands_hz": {name: [lo, hi] for name, (lo, hi) in BANDS_HZ.items()},
        "band_bin_convention": "lower-inclusive, upper-exclusive; bins from rfftfreq",
        "spectral_units": (
            "one-sided PSD density in input-patch-units^2/Hz; band power = "
            "sum(PSD * df) in input-patch-units^2. Inputs are standardized "
            "patches, so these are normalized variance units, not microvolts^2."
        ),
        "spectral_estimator": (
            "full-window rectangular periodogram over concatenated valid patches "
            "(15 s window with T=30, patch_len=128, sfreq=256 -> df=1/15 Hz); "
            "partially valid channels use mean per-patch periodogram (df=2 Hz); "
            "temporal envelope and stable profile use per-patch periodograms"
        ),
        "sfreq_hz": float(sfreq),
        "patch_samples": geometry["patch_samples"],
        "time_windows": geometry["time_windows"],
        "patch_seconds": geometry["patch_seconds"],
        "window_seconds": geometry["window_seconds"],
        "full_window_df_hz": geometry["full_window_df_hz"],
        "patch_df_hz": geometry["patch_df_hz"],
        "target_groups": {name: list(comps) for name, comps in TARGET_GROUPS},
        "nuisance_controls": ["nuisance_amplitude"],
        "target_definitions": {
            "lateral_mu_beta_asymmetry": (
                "(left - right) / (left + right) of mean band power over valid "
                "channels with |x| >= 0.015 m; mu=alpha_mu [8,12) Hz, beta [12,30) Hz"
            ),
            "posterior_alpha": (
                "log mean alpha_mu [8,12) Hz band power over valid channels "
                "with y < -0.015 m"
            ),
            "spatial_covariance": (
                "valid-channel full-window correlation matrix: top eigenvalue "
                "fraction, effective rank, mean |off-diagonal correlation|"
            ),
            "temporal_bandpower_envelope": (
                "per-patch channel-mean log band power over valid times: "
                "std(alpha_mu), std(beta), alpha-beta correlation"
            ),
            "stable_part_readout": (
                "log median-over-time per-patch channel-mean band power across "
                "delta/theta/alpha_mu/beta/gamma (time-stable spectral profile)"
            ),
            "nuisance_amplitude": (
                "log RMS across valid tokens and coefficient of variation of "
                "valid-channel RMS (nuisance control)"
            ),
        },
    }

def _device_type(module: Any, batches: Sequence[Any]) -> str:
    for batch in batches:
        patches = _attr(batch, "patches", None)
        if torch.is_tensor(patches):
            return patches.device.type
    for parameter in module.parameters():
        return parameter.device.type
    return "cpu"


@torch.no_grad()
def transmission_report(
    trunk: Any,
    calibration_batches: Sequence[Any],
    evaluation_batches: Sequence[Any],
    *,
    sfreq: float = 256.0,
) -> Dict[str, Any]:
    """Task-conditioned, read-only transmission diagnostics.

    ``calibration_batches`` and ``evaluation_batches`` are sequences of EEGBatch
    objects with the same device as ``trunk``. ``mask`` is ignored (``mask=None``
    unmasked forward); ``valid`` is honoured. Subject IDs, when present on every
    batch, must be disjoint across the two splits (overlap raises ``ValueError``).
    """
    sfreq = float(sfreq)
    if not math.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError("sfreq must be positive and finite")
    trunk = _resolve_trunk(trunk)
    cal_batches = list(calibration_batches)
    eval_batches = list(evaluation_batches)

    cal_ids, cal_complete = _collect_subjects(cal_batches)
    eval_ids, eval_complete = _collect_subjects(eval_batches)
    shared = sorted(cal_ids & eval_ids, key=str)
    if shared:
        raise ValueError(
            "calibration and evaluation subjects must be disjoint; "
            f"overlap: {shared}"
        )
    disjoint = True if (cal_complete and eval_complete) else None
    subjects_report = {
        "subject_disjoint": disjoint,
        "calibration": sorted(cal_ids, key=str) if cal_complete else None,
        "evaluation": sorted(eval_ids, key=str) if eval_complete else None,
        "shared": [],
    }

    device_type = _device_type(trunk, cal_batches + eval_batches)
    with _readonly_eval(trunk, device_type):
        cal = _collect_split(trunk, cal_batches, sfreq, seed_offset=0)
        ev = _collect_split(trunk, eval_batches, sfreq, seed_offset=1000)
        shapes = cal["shapes"] + ev["shapes"]
        capacity = {
            "calibration": _split_capacity(cal),
            "evaluation": _split_capacity(ev),
        }
        decodability = _decodability(cal, ev)
        targets_meta = _target_metadata(shapes, sfreq)
        geometry = _geometry(shapes, sfreq)
        return {
            "diagnostic": "sadl_task_conditioned_transmission",
            "mask_policy": "ignored: mask=None in every forward; valid honored",
            "masked": False,
            "taps": {
                "stem": "PatchStem output",
                "states_2": "trunk output index 2",
                "last": "trunk output index -1 (final normalized state)",
            },
            "sfreq_hz": sfreq,
            "geometry": geometry,
            "subjects": subjects_report,
            "targets": targets_meta,
            "capacity": capacity,
            "decodability": decodability,
            "latent_tensors_stored": False,
        }

def _unify_attention(
    unify: Any,
    queries: torch.Tensor,
    context: torch.Tensor,
    key_valid: torch.Tensor,
) -> torch.Tensor:
    """Head-averaged attention of LUNA's native channel->Q cross-attention."""
    rows, num_q, _ = queries.shape
    num_k = context.shape[1]
    q = (
        unify.q_proj(unify.norm_q(queries))
        .reshape(rows, num_q, unify.num_heads, unify.head_dim)
        .permute(0, 2, 1, 3)
    )
    kv = unify.kv_proj(unify.norm_kv(context)).reshape(
        rows, num_k, 2, unify.num_heads, unify.head_dim
    )
    k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
    if unify.q_norm is not None:
        q = unify.q_norm(q)
        k = unify.k_norm(k)
    k = k.to(q.dtype)
    v = v.to(q.dtype)
    logits = torch.matmul(q, k.transpose(-2, -1)) * (
        1.0 / math.sqrt(unify.head_dim)
    )
    safe = key_valid | ~key_valid.any(dim=-1, keepdim=True)
    logits = logits.masked_fill(~safe[:, None, None, :], float("-inf"))
    attn = torch.softmax(logits, dim=-1)
    return attn.mean(dim=1)  # (rows, Q, C)


def _luna_attention_util_stats(
    attn_cpu: torch.Tensor,
    unify_cpu: torch.Tensor,
    valid_cpu: torch.Tensor,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Channel->Q attention alignment and per-query latent utilization."""
    batch_size, times, num_q, _ = attn_cpu.shape
    win_valid = valid_cpu.any(dim=2)  # (B, T)
    n_win = int(win_valid.sum())
    if n_win == 0:
        alignment = {
            "attention_entropy_mean": None,
            "attention_entropy_per_query": None,
            "attention_max_weight_mean": None,
            "attention_effective_channels_mean": None,
            "attention_effective_channels_fraction_mean": None,
            "top1_channel_coverage_fraction_mean": None,
            "attention_query_cosine_mean": None,
        }
        return alignment, {
            "queries": num_q,
            "energy_definition": (
                "per-query variance across valid windows of unify output (or "
                "squared norm for one window), summed over hidden dims; shares "
                "sum to 1"
            ),
            "energy_share": None,
            "effective_queries": None,
            "dead_queries": None,
            "dead_share_threshold": 1e-6,
            "min_share": None,
            "max_share": None,
            "within_window_effective_rank_mean": None,
            "within_window_effective_rank_fraction_mean": None,
            "within_window_latent_cosine_mean": None,
        }
    attn_valid = attn_cpu[win_valid].double()
    mask_valid = valid_cpu[win_valid]
    sum_ent = [0.0] * num_q
    sum_max = [0.0] * num_q
    sum_eff_ch = 0.0
    sum_eff_frac = 0.0
    sum_coverage = 0.0
    sum_q_cos = 0.0
    q_cos_count = 0
    for i in range(n_win):
        vmask = mask_valid[i]
        n_ch = int(vmask.sum())
        if n_ch == 0:
            continue
        qv = attn_valid[i][:, vmask]
        row_sum = qv.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(qv, 1.0 / n_ch)
        qv = torch.where(row_sum > 1e-12, qv / row_sum.clamp_min(1e-12), uniform)
        p = qv.clamp_min(1e-300)
        ent = -(p * p.log()).sum(dim=-1)
        ent_norm = ent / math.log(n_ch) if n_ch > 1 else torch.zeros_like(ent)
        ent_norm = ent_norm.clamp(0.0, 1.0)
        max_w = qv.max(dim=-1).values
        for qi in range(num_q):
            sum_ent[qi] += float(ent_norm[qi])
            sum_max[qi] += float(max_w[qi])
        avg_attn = qv.mean(dim=0)
        pa = avg_attn.clamp_min(1e-300)
        eff_ch = float(torch.exp(-(pa * pa.log()).sum()))
        sum_eff_ch += eff_ch
        sum_eff_frac += eff_ch / n_ch
        top1 = qv.argmax(dim=-1)
        sum_coverage += int(torch.unique(top1).numel()) / float(n_ch)
        if num_q > 1:
            norms = qv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            qn = qv / norms
            cos = qn @ qn.T
            off = (cos.sum() - torch.diagonal(cos).sum()) / (num_q * (num_q - 1))
            sum_q_cos += float(off.clamp(-1.0, 1.0))
            q_cos_count += 1

    per_query = [_finite(value / n_win) for value in sum_ent]
    alignment = {
        "attention_entropy_mean": _mean_available(per_query),
        "attention_entropy_per_query": per_query,
        "attention_max_weight_mean": _mean_available(
            [value / n_win for value in sum_max]
        ),
        "attention_effective_channels_mean": _finite(sum_eff_ch / n_win),
        "attention_effective_channels_fraction_mean": _finite(
            sum_eff_frac / n_win
        ),
        "top1_channel_coverage_fraction_mean": _finite(sum_coverage / n_win),
        "attention_query_cosine_mean": (
            _finite(sum_q_cos / q_cos_count) if q_cos_count else None
        ),
    }

    # Query utilization from the native channel->Q unify outputs (valid windows).
    u = unify_cpu[win_valid].double()  # (N, Q, H)
    energy_q = (
        u.var(dim=0, unbiased=False).sum(dim=-1)
        if u.shape[0] >= 2
        else u[0].square().sum(dim=-1)
    )
    total_energy = float(energy_q.sum())
    if total_energy > 1e-12 and math.isfinite(total_energy):
        shares = energy_q / total_energy
        p = shares.clamp_min(1e-300)
        eff_q = _finite(torch.exp(-(p * p.log()).sum()))
        dead = int((shares < 1e-6).sum())
        share_list = [_finite(value) for value in shares.tolist()]
        min_share, max_share = _finite(shares.min()), _finite(shares.max())
    else:
        eff_q = None
        dead = num_q if total_energy <= 1e-12 else None
        share_list = None
        min_share = max_share = None

    eff_ranks: List[Optional[float]] = []
    eff_fracs: List[Optional[float]] = []
    cosines: List[Optional[float]] = []
    for i in range(u.shape[0]):
        lat = u[i]  # (Q, H)
        if num_q >= 2:
            singular = torch.linalg.svdvals(lat)
            vals = singular.square()
            total = float(vals.sum())
            if total > 1e-12:
                probs = vals / vals.sum()
                nz = probs > 0
                entropy = -(
                    probs[nz] * probs[nz].log()
                ).sum()
                eff_rank = float(torch.exp(entropy))
                eff_ranks.append(_finite(eff_rank))
                eff_fracs.append(_finite(eff_rank / num_q))
            else:
                eff_ranks.append(0.0)
                eff_fracs.append(0.0)
            norms = lat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            l_norm = lat / norms
            gram = l_norm @ l_norm.T
            off = (gram.sum() - torch.diagonal(gram).sum()) / (
                num_q * (num_q - 1)
            )
            cosines.append(_finite(off.clamp(-1.0, 1.0)))
        else:
            eff_ranks.append(1.0)
            eff_fracs.append(1.0)
            cosines.append(1.0)

    utilization = {
        "queries": num_q,
        "energy_definition": (
            "per-query variance across valid windows of unify output (or "
            "squared norm for one window), summed over hidden dims; shares sum to 1"
        ),
        "energy_share": share_list,
        "effective_queries": eff_q,
        "dead_queries": dead,
        "dead_share_threshold": 1e-6,
        "min_share": min_share,
        "max_share": max_share,
        "within_window_effective_rank_mean": _mean_available(eff_ranks),
        "within_window_effective_rank_fraction_mean": _mean_available(eff_fracs),
        "within_window_latent_cosine_mean": _mean_available(cosines),
    }
    return alignment, utilization


def _luna_fidelity_stats(
    chan_kv_cpu: torch.Tensor,
    unify_cpu: torch.Tensor,
    decoded_cpu: torch.Tensor,
    valid_cpu: torch.Tensor,
) -> Dict[str, Any]:
    """Native aligned per-time/window compression and channel round-trip stats."""
    batch_size, times, channels, hidden = chan_kv_cpu.shape
    win_valid = valid_cpu.any(dim=2)
    n_win = int(win_valid.sum())
    w = valid_cpu.double().unsqueeze(-1)
    chan_means = (chan_kv_cpu.double() * w).sum(dim=2) / w.sum(dim=2).clamp_min(
        1.0
    )
    chan_rows = chan_means[win_valid]
    lat_rows = unify_cpu[win_valid].double().mean(dim=1)
    if (
        n_win >= 2
        and bool(torch.isfinite(chan_rows).all())
        and bool(torch.isfinite(lat_rows).all())
    ):
        win_trans = _finite(
            transmission_capacity(chan_rows.float(), lat_rows.float())
        )
        chan_exc = _finite(excitation_capacity(chan_rows.float()))
        lat_exc = _finite(excitation_capacity(lat_rows.float()))
    else:
        win_trans = chan_exc = lat_exc = None

    n_valid = int(valid_cpu.sum())
    roundtrip_trans = roundtrip_exc_decoded = roundtrip_exc_chan = None
    sampled_tokens = 0
    if n_valid >= 2:
        idx = sample_indices(valid_cpu, min(MAX_TOKENS, n_valid), seed=PROBE_SEED)
        sampled_tokens = int(idx.numel())
        dec_rows = decoded_cpu.reshape(batch_size * times * channels, hidden)[idx]
        src_rows = chan_kv_cpu.reshape(batch_size * times * channels, hidden)[idx]
        if bool(torch.isfinite(dec_rows).all()) and bool(
            torch.isfinite(src_rows).all()
        ):
            roundtrip_trans = _finite(
                transmission_capacity(dec_rows.float(), src_rows.float())
            )
            roundtrip_exc_decoded = _finite(
                excitation_capacity(dec_rows.float())
            )
            roundtrip_exc_chan = _finite(excitation_capacity(src_rows.float()))
    return {
        "window_mean_transmission": win_trans,
        "window_mean_channel_excitation": chan_exc,
        "window_mean_latent_excitation": lat_exc,
        "channel_roundtrip_transmission": roundtrip_trans,
        "channel_roundtrip_excitation_decoded": roundtrip_exc_decoded,
        "channel_roundtrip_excitation_channel": roundtrip_exc_chan,
        "roundtrip_sampled_tokens": sampled_tokens,
        "definition": (
            "window_mean_transmission: CCA between valid-channel mean chan_kv and "
            "mean native unify latents aligned per (batch, time_window); "
            "channel_roundtrip_transmission: CCA between native channel_decoder "
            "outputs from final latents and chan_kv over valid (batch, time, channel)"
        ),
    }

@torch.no_grad()
def luna_report(trunk: Any, batch: Any) -> Dict[str, Any]:
    """Initialization-only report for real LUNAEGNeoBERT native channel->Q compression.

    Inspects native ``unify`` cross-attention (channels C -> Q learned queries,
    per time window), query utilization, and aligned compression/round-trip
    statistics. Only aggregate JSON-native stats are returned; no latent tensors
    are stored. ``mask`` is ignored and ``valid`` is honoured.
    """
    trunk = _resolve_trunk(trunk)
    required = ("unify", "latent_queries", "channel_decoder", "coord_mlp")
    if not all(hasattr(trunk, name) for name in required):
        raise ValueError(
            "luna_report requires a LUNAEGNeoBERT trunk with native "
            "channel->Q cross-attention"
        )
    patches, coords, valid = _batch_parts(batch)
    batch_size, times, channels, patch_len = patches.shape
    num_q = int(getattr(trunk, "num_queries", trunk.latent_queries.shape[1]))
    device_type = patches.device.type
    with _readonly_eval(trunk, device_type):
        tokens = patches.reshape(batch_size, times * channels, patch_len).float()
        valid_flat = valid.reshape(batch_size, times * channels)
        tokens_masked = tokens.masked_fill(~valid_flat.unsqueeze(-1), 0.0)
        coords_safe = coords.float()
        if not bool(valid.all()):
            coords_safe = coords_safe.masked_fill(~valid.unsqueeze(-1), 0.0)
        coords_flat = coords_safe.reshape(batch_size, times * channels, 4)
        grid = (times, channels)

        lat_states = tuple(
            trunk(
                tokens,
                coords=coords_flat,
                mask=None,
                valid=valid_flat,
                grid=grid,
                return_latents=True,
            )
        )
        if not lat_states:
            raise ValueError("LUNA trunk returned no latent states")
        hidden = int(lat_states[-1].shape[-1])
        expected_latent = (batch_size, times * num_q, hidden)
        if tuple(lat_states[-1].shape) != expected_latent:
            raise ValueError(
                "LUNA return_latents does not match (B, T*Q, H): "
                f"{tuple(lat_states[-1].shape)}"
            )
        latents_last = lat_states[-1].reshape(batch_size, times, num_q, hidden)

        chan_hidden = trunk.stem(tokens_masked, grid=grid).reshape(
            batch_size, times, channels, hidden
        )
        xyz = (coords_safe[..., :3] / trunk.coord_scale_xyz).to(
            chan_hidden.dtype
        )
        coord_embed = trunk.coord_mlp(xyz)
        chan_kv = chan_hidden + coord_embed
        rows = batch_size * times
        queries = trunk.latent_queries.expand(rows, -1, -1).to(chan_hidden.dtype)
        chan_kv_flat = chan_kv.reshape(rows, channels, hidden)
        key_valid = valid.reshape(rows, channels)
        unify_out = trunk.unify(queries, chan_kv_flat, key_valid).reshape(
            batch_size, times, num_q, hidden
        )
        attn = _unify_attention(
            trunk.unify, queries, chan_kv_flat, key_valid
        ).reshape(batch_size, times, num_q, channels)
        coord_q = coord_embed.reshape(rows, channels, hidden)
        decoded_last = trunk.channel_decoder(
            coord_q,
            latents_last.reshape(rows, num_q, hidden),
            key_valid=None,
        ).reshape(batch_size, times, channels, hidden)

        unify_cpu = unify_out.detach().float().cpu()
        attn_cpu = attn.detach().float().cpu()
        chan_kv_cpu = chan_kv.detach().float().cpu()
        decoded_cpu = decoded_last.detach().float().cpu()
        valid_cpu = valid.detach().cpu()

        win_valid = valid_cpu.any(dim=2)
        n_win = int(win_valid.sum())
        channel_counts = valid_cpu.sum(dim=2).float()[win_valid]
        if n_win > 0:
            ch_min = _finite(channel_counts.min())
            ch_mean = _finite(channel_counts.mean())
            ch_max = _finite(channel_counts.max())
        else:
            ch_min = ch_mean = ch_max = None
        alignment, utilization = _luna_attention_util_stats(
            attn_cpu, unify_cpu, valid_cpu
        )
        fidelity = _luna_fidelity_stats(
            chan_kv_cpu, unify_cpu, decoded_cpu, valid_cpu
        )
        config = getattr(trunk, "config", None)
        stem_type = getattr(config, "stem_type", None)
        return {
            "report": "luna_compression",
            "weights": {
                "status": "initialization-only",
                "trained": False,
                "note": (
                    "No trained LUNA checkpoints are available; parent supplies "
                    "freshly initialized Q=8/16/32 models. Metrics characterize "
                    "initialization geometry only and are not evidence of "
                    "learned compression or downstream usefulness."
                ),
            },
            "model": {
                "type": type(trunk).__name__,
                "num_queries": num_q,
                "hidden_size": hidden,
                "num_hidden_layers": len(lat_states) - 1,
                "stem_type": stem_type if isinstance(stem_type, str) else None,
                "patch_samples": int(patch_len),
            },
            "batch": {
                "batch_size": int(batch_size),
                "time_windows": int(times),
                "channels": int(channels),
                "valid_tokens": int(valid_cpu.sum()),
                "valid_windows": n_win,
            },
            "compression": {
                "queries": num_q,
                "channels": int(channels),
                "queries_per_channel": _finite(num_q / float(channels)),
                "valid_channels_per_window": {
                    "min": ch_min,
                    "mean": ch_mean,
                    "max": ch_max,
                },
                "queries_per_valid_channel_mean": (
                    _finite(num_q / ch_mean) if ch_mean else None
                ),
                "layout": {
                    "channel_shape": [
                        int(batch_size),
                        int(times),
                        int(channels),
                        hidden,
                    ],
                    "latent_shape": [
                        int(batch_size),
                        int(times),
                        num_q,
                        hidden,
                    ],
                    "channel_token_order": "time-major: n = t*C + c",
                    "latent_token_order": "time-major: n = t*Q + q",
                    "per_time_window": True,
                },
            },
            "channel_to_query_alignment": alignment,
            "query_utilization": utilization,
            "compression_fidelity": fidelity,
            "native_architecture": {
                "channel_compression": (
                    "unify cross-attention maps channels C -> learned queries Q "
                    "once per (batch, time_window)"
                ),
                "token_alignment": (
                    "return_latents=True yields time-major (B, T*Q, H); native "
                    "channel_decoder expands Q latents to channel coords (B, T*C, H)"
                ),
                "mask_policy": "ignored: mask=None; valid honored",
                "latent_tensors_stored": False,
            },
        }





