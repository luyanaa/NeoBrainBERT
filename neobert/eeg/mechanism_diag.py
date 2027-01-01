"""Offline mechanism diagnostics for EEG spatiotemporal architectures.

Four low-cost, zero-training-interference diagnostics:
1. Spatial frequency response via normalized k-NN graph Laplacian eigenmodes.
2. Montage robustness (32/19/8, random 10/25/50%, regional, 2/5/10 mm jitter),
   strictly separating physical channel removal from zeroing inputs.
3. LUNA latent query utilization, per-query gradient norm, and leave-one-out
   ablation contribution.
4. Full C x C spatial mixing matrix (ipsi/contra, C3<->C4, geodesic decay,
   and effective mixing radius).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from .model import LUNAEGNeoBERT

__all__ = [
    "spatial_frequency_response",
    "montage_robustness",
    "latent_utilization_analysis",
    "spatial_mixing_matrix",
    "preprocessing_sensitivity_analysis",
]


def _clean_ch_name(name: str) -> str:
    s = str(name).strip().upper()
    for prefix in ("EEG ", "EEG-"):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
            break
    return s.rstrip(".")


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered linear CKA between two (N, D) feature matrices."""
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.astype(np.float64).mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((xc.T @ yc) ** 2))
    hsic_xx = float(np.sum((xc.T @ xc) ** 2))
    hsic_yy = float(np.sum((yc.T @ yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 0.0))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def _spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    from scipy.stats import spearmanr

    res = spearmanr(a, b)
    return float(res.statistic) if math.isfinite(float(res.statistic)) else float("nan")


def _geodesic_distances(xyz: np.ndarray) -> np.ndarray:
    """Pairwise spherical geodesic distance matrix (C, C) in metres."""
    norms = np.linalg.norm(xyz.astype(np.float64), axis=-1, keepdims=True)
    radius = float(np.mean(norms[norms[:, 0] > 1e-6])) if np.any(norms > 1e-6) else 0.09
    unit = xyz.astype(np.float64) / np.maximum(norms, 1e-8)
    cos = np.clip(unit @ unit.T, -1.0, 1.0)
    return radius * np.arccos(cos)


def _build_laplacian_modes(xyz: np.ndarray, k_nn: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric normalized k-NN graph Laplacian eigendecomposition."""
    c = xyz.shape[0]
    k = max(1, min(int(k_nn), c - 1))
    diff = xyz[:, None, :].astype(np.float64) - xyz[None, :, :].astype(np.float64)
    dist = np.linalg.norm(diff, axis=-1)
    knn_dists = []
    w = np.zeros((c, c), dtype=np.float64)
    for i in range(c):
        order = np.argsort(dist[i])
        nbrs = [j for j in order if j != i][:k]
        knn_dists.extend(dist[i, nbrs].tolist())
    sigma = max(float(np.median(knn_dists)) if knn_dists else 0.05, 1e-6)
    for i in range(c):
        order = np.argsort(dist[i])
        nbrs = [j for j in order if j != i][:k]
        for j in nbrs:
            val = math.exp(-(dist[i, j] ** 2) / (2.0 * sigma * sigma))
            w[i, j] = max(w[i, j], val)
            w[j, i] = max(w[j, i], val)
    deg = w.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(c, dtype=np.float64) - (inv_sqrt[:, None] * w * inv_sqrt[None, :])
    lap = 0.5 * (lap + lap.T)
    eigvals, eigvecs = np.linalg.eigh(lap)
    order = np.argsort(eigvals)
    return eigvals[order], eigvecs[:, order]


@torch.no_grad()
def spatial_frequency_response(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    *,
    k_nn: int = 6,
    epsilon: float = 0.25,
    max_modes: int = 24,
    depths: Optional[Sequence[int]] = None,
    max_windows: int = 4,
    seed: int = 20261230,
) -> Dict[str, Any]:
    """Measure per-layer perturbation gain across spatial graph Laplacian modes."""
    model.eval()
    sub_b = min(int(max_windows), patches.shape[0])
    p0 = patches[:sub_b].float()
    c0 = coords[:sub_b].float()
    v0 = valid[:sub_b].bool()
    bsz, times, chans, patch_len = p0.shape

    # Use valid electrodes from frame 0 of window 0; assume shared montage.
    xyz = c0[0, 0, :, :3].cpu().numpy()
    eigvals, eigvecs = _build_laplacian_modes(xyz, k_nn=k_nn)

    if chans <= max_modes:
        mode_indices = list(range(chans))
    else:
        picked = sorted(set(np.linspace(0, chans - 1, num=max_modes, dtype=int).tolist()))
        if 0 not in picked:
            picked = [0] + picked
        mode_indices = picked

    # Band partition excluding DC (mode 0) from Low.
    low_hi = max(1, chans // 3)
    mid_hi = max(low_hi + 1, (2 * chans) // 3)

    def _band_of(k: int) -> str:
        if k == 0:
            return "dc"
        if k <= low_hi:
            return "low"
        if k <= mid_hi:
            return "mid"
        return "high"

    base_states = model(p0, c0, mask=None, valid=v0, grid=(times, chans))
    n_states = len(base_states)
    if depths is None:
        raw_depths = [0, n_states // 4, n_states // 2, max(0, n_states - 2), n_states - 1]
        sel_depths = sorted(set(min(max(0, d), n_states - 1) for d in raw_depths))
    else:
        sel_depths = sorted(set(min(max(0, int(d)), n_states - 1) for d in depths))

    # Normalized temporal carrier shared across modes for controlled input norm.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    carrier = torch.randn(bsz, times, 1, patch_len, generator=gen)
    carrier = carrier / carrier.reshape(bsz, -1).norm(dim=-1).view(bsz, 1, 1, 1).clamp_min(1e-12)
    v_flat = v0.reshape(bsz, times * chans)

    mode_rows: List[Dict[str, Any]] = []
    band_gains: Dict[str, Dict[str, List[float]]] = {
        str(d): {"dc": [], "low": [], "mid": [], "high": []} for d in sel_depths
    }

    for k in mode_indices:
        u_k = torch.from_numpy(eigvecs[:, k].astype(np.float32)).view(1, 1, chans, 1)
        delta_x = float(epsilon) * u_k * carrier * v0.unsqueeze(-1).float()
        x_norm = float(delta_x.norm().item())
        p_pert = p0 + delta_x
        pert_states = model(p_pert, c0, mask=None, valid=v0, grid=(times, chans))
        gains_d: Dict[str, float] = {}
        band = _band_of(k)
        for d in sel_depths:
            diff = (pert_states[d].float() - base_states[d].float())[v_flat]
            g_val = float(diff.norm().item()) / max(x_norm, 1e-12)
            gains_d[str(d)] = round(g_val, 6)
            band_gains[str(d)][band].append(g_val)
        mode_rows.append(
            {
                "mode": int(k),
                "eigenvalue": round(float(eigvals[k]), 6),
                "band": band,
                "gains_by_depth": gains_d,
            }
        )

    band_summary: Dict[str, Dict[str, float]] = {}
    for d in sel_depths:
        sd = str(d)
        dc_m = float(np.mean(band_gains[sd]["dc"])) if band_gains[sd]["dc"] else float("nan")
        lo_m = float(np.mean(band_gains[sd]["low"])) if band_gains[sd]["low"] else float("nan")
        mi_m = float(np.mean(band_gains[sd]["mid"])) if band_gains[sd]["mid"] else float("nan")
        hi_m = float(np.mean(band_gains[sd]["high"])) if band_gains[sd]["high"] else float("nan")
        hl_ratio = hi_m / (lo_m + 1e-12) if math.isfinite(lo_m) and math.isfinite(hi_m) else float("nan")
        band_summary[sd] = {
            "dc_gain": round(dc_m, 6),
            "low_gain": round(lo_m, 6),
            "mid_gain": round(mi_m, 6),
            "high_gain": round(hi_m, 6),
            "high_to_low_ratio": round(hl_ratio, 4),
        }

    return {
        "k_nn": int(k_nn),
        "epsilon": float(epsilon),
        "n_windows": sub_b,
        "depths": sel_depths,
        "band_summary_by_depth": band_summary,
        "final_depth_summary": band_summary[str(sel_depths[-1])],
        "modes": mode_rows,
    }


def _fps_indices(xyz: np.ndarray, n_keep: int, seed_idx: int = 0) -> List[int]:
    c = xyz.shape[0]
    k = max(1, min(int(n_keep), c))
    chosen = [int(seed_idx)]
    d_min = np.linalg.norm(xyz - xyz[seed_idx : seed_idx + 1], axis=-1)
    for _ in range(1, k):
        d_min[chosen] = -1.0
        nxt = int(np.argmax(d_min))
        chosen.append(nxt)
        d_new = np.linalg.norm(xyz - xyz[nxt : nxt + 1], axis=-1)
        d_min = np.minimum(d_min, d_new)
    return sorted(chosen)


def _match_subset(ch_names: Sequence[str], targets: Sequence[str]) -> List[int]:
    norm_to_idx = {_clean_ch_name(n): i for i, n in enumerate(ch_names)}
    aliases = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    keep: List[int] = []
    for t in targets:
        key = _clean_ch_name(t)
        if key in norm_to_idx:
            keep.append(norm_to_idx[key])
        elif key in aliases and aliases[key] in norm_to_idx:
            keep.append(norm_to_idx[aliases[key]])
    return sorted(set(keep))


@torch.no_grad()
def montage_robustness(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    channel_names: Sequence[str],
    *,
    seed: int = 20261230,
) -> Dict[str, Any]:
    """Evaluate robustness to channel downsampling, dropout, and coord jitter.

    Separates physical channel removal (``drop_channels``) from input zeroing
    (``zero_channels``) for every channel-removal configuration.
    """
    model.eval()
    bsz, times, chans, _ = patches.shape
    xyz = coords[0, 0, :, :3].cpu().numpy()
    cz_idx = int(np.argmin(xyz[:, 0] ** 2 + xyz[:, 1] ** 2))

    ref_states = model(patches, coords, mask=None, valid=valid, grid=(times, chans))
    ref_grid = ref_states[-1].float().reshape(bsz, times, chans, -1)
    ref_vf = valid.float().unsqueeze(-1)
    ref_pooled = (ref_grid * ref_vf).sum(dim=(1, 2)) / ref_vf.sum(dim=(1, 2)).clamp_min(1.0)
    ref_pooled_np = ref_pooled.cpu().numpy()

    # Deterministic channel subsets
    std_19 = [
        "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
        "T7", "C3", "CZ", "C4", "T8",
        "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
    ]
    std_8 = ["FP1", "FP2", "C3", "C4", "P3", "P4", "O1", "O2"]
    keep_32 = _fps_indices(xyz, min(32, chans), seed_idx=cz_idx)
    keep_19 = _match_subset(channel_names, std_19)
    if len(keep_19) < min(10, chans):
        keep_19 = _fps_indices(xyz, min(19, chans), seed_idx=cz_idx)
    keep_8 = _match_subset(channel_names, std_8)
    if len(keep_8) < min(6, chans):
        keep_8 = _fps_indices(xyz, min(8, chans), seed_idx=cz_idx)

    rng = np.random.default_rng(seed)
    perm_drop = rng.permutation(chans)
    subsets: Dict[str, List[int]] = {
        "downsample_32": keep_32,
        "downsample_19": keep_19,
        "downsample_8": keep_8,
        "random_drop_10pct": sorted(perm_drop[max(1, int(round(0.10 * chans))) :].tolist()),
        "random_drop_25pct": sorted(perm_drop[max(1, int(round(0.25 * chans))) :].tolist()),
        "random_drop_50pct": sorted(perm_drop[max(1, int(round(0.50 * chans))) :].tolist()),
        "regional_drop_left": [i for i in range(chans) if xyz[i, 0] >= -0.015],
        "regional_drop_right": [i for i in range(chans) if xyz[i, 0] <= 0.015],
        "regional_drop_central": [
            i for i, n in enumerate(channel_names)
            if not _clean_ch_name(n).startswith(("FC", "CP", "C"))
        ],
    }

    def _compare_outputs(pert_grid: torch.Tensor, pert_valid: torch.Tensor, keep_idx: List[int]) -> Dict[str, Any]:
        vf = pert_valid.float().unsqueeze(-1)
        pert_pooled = (pert_grid * vf).sum(dim=(1, 2)) / vf.sum(dim=(1, 2)).clamp_min(1.0)
        p_cos = float(F.cosine_similarity(pert_pooled, ref_pooled, dim=-1).mean().item())
        p_cka = _linear_cka(pert_pooled.cpu().numpy(), ref_pooled_np)

        if pert_grid.shape[2] == chans:
            common_pert = pert_grid[:, :, keep_idx, :]
        else:
            common_pert = pert_grid
        common_ref = ref_grid[:, :, keep_idx, :]
        common_v = valid[:, :, keep_idx]
        cp_flat = common_pert[common_v]
        cr_flat = common_ref[common_v]
        c_cos = float(F.cosine_similarity(cp_flat, cr_flat, dim=-1).mean().item())
        c_rel = float((cp_flat - cr_flat).norm().item()) / (float(cr_flat.norm().item()) + 1e-12)
        return {
            "n_kept_channels": len(keep_idx),
            "pooled_emb_cos": round(p_cos, 6),
            "pooled_linear_cka": round(p_cka, 6),
            "common_ch_cos": round(c_cos, 6),
            "common_ch_rel_l2": round(c_rel, 6),
        }

    results: Dict[str, Any] = {"channel_perturbations": {}, "coord_jitter": {}}
    all_set = set(range(chans))
    pad_gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    for name, keep_idx in subsets.items():
        if not keep_idx or len(keep_idx) >= chans:
            continue
        drop_idx = sorted(all_set - set(keep_idx))
        # Condition A: physically remove dropped channels
        p_drop = patches[:, :, keep_idx, :].contiguous()
        c_drop = coords[:, :, keep_idx, :].contiguous()
        v_drop = valid[:, :, keep_idx].contiguous()
        z_drop = model(p_drop, c_drop, mask=None, valid=v_drop, grid=(times, len(keep_idx)))[-1].float()
        z_drop4 = z_drop.reshape(bsz, times, len(keep_idx), -1)
        m_drop = _compare_outputs(z_drop4, v_drop, keep_idx)
        vf_drop = v_drop.float().unsqueeze(-1)
        pooled_drop = (z_drop4 * vf_drop).sum(dim=(1, 2)) / vf_drop.sum(dim=(1, 2)).clamp_min(1.0)
        common_v_drop = valid[:, :, keep_idx]

        def _vs_drop_metrics(pert_grid: torch.Tensor, pert_valid: torch.Tensor) -> Dict[str, float]:
            vf_p = pert_valid.float().unsqueeze(-1)
            pooled_p = (pert_grid * vf_p).sum(dim=(1, 2)) / vf_p.sum(dim=(1, 2)).clamp_min(1.0)
            common_p = pert_grid[:, :, keep_idx, :]
            diff_c = (common_p - z_drop4)[common_v_drop].abs().max().item()
            diff_p = (pooled_p - pooled_drop).abs().max().item()
            return {
                "max_abs_vs_drop_common": float(diff_c),
                "max_abs_vs_drop_pooled": float(diff_p),
            }

        # Condition B: keep all channels valid=True, zero patches on dropped channels
        p_zero = patches.clone()
        p_zero[:, :, drop_idx, :] = 0.0
        z_zero = model(p_zero, coords, mask=None, valid=valid, grid=(times, chans))[-1].float()
        z_zero4 = z_zero.reshape(bsz, times, chans, -1)
        m_zero = _compare_outputs(z_zero4, valid, keep_idx)

        # Condition C: zero dropped patches AND mark dropped channels valid=False
        v_pad = valid.clone()
        v_pad[:, :, drop_idx] = False
        z_pad_zero = model(p_zero, coords, mask=None, valid=v_pad, grid=(times, chans))[-1].float()
        z_pad_zero4 = z_pad_zero.reshape(bsz, times, chans, -1)
        m_pad_zero = _compare_outputs(z_pad_zero4, v_pad, keep_idx)
        m_pad_zero.update(_vs_drop_metrics(z_pad_zero4, v_pad))

        # Condition D: fill dropped patches & xyz coords with finite random noise, valid=False
        p_noise = patches.clone()
        p_noise[:, :, drop_idx, :] = torch.randn(
            (bsz, times, len(drop_idx), patches.shape[-1]), generator=pad_gen, dtype=patches.dtype
        ) * 5.0
        c_noise = coords.clone()
        c_noise[:, :, drop_idx, :3] = torch.randn(
            (bsz, times, len(drop_idx), 3), generator=pad_gen, dtype=coords.dtype
        ) * 0.5
        z_pad_noise = model(p_noise, c_noise, mask=None, valid=v_pad, grid=(times, chans))[-1].float()
        z_pad_noise4 = z_pad_noise.reshape(bsz, times, chans, -1)
        m_pad_noise = _compare_outputs(z_pad_noise4, v_pad, keep_idx)
        m_pad_noise.update(_vs_drop_metrics(z_pad_noise4, v_pad))

        results["channel_perturbations"][name] = {
            "drop_channels": m_drop,
            "zero_channels": m_zero,
            "pad_zero_invalid": m_pad_zero,
            "pad_noise_invalid": m_pad_noise,
        }

    gen = torch.Generator(device="cpu").manual_seed(seed)
    all_idx = list(range(chans))
    for mm in (2.0, 5.0, 10.0):
        std_m = mm / 1000.0
        c_jit = coords.clone()
        c_jit[..., :3] = c_jit[..., :3] + torch.randn(c_jit[..., :3].shape, generator=gen) * std_m
        z_jit = model(patches, c_jit, mask=None, valid=valid, grid=(times, chans))[-1].float()
        z_jit4 = z_jit.reshape(bsz, times, chans, -1)
        results["coord_jitter"][f"{int(mm)}mm"] = _compare_outputs(z_jit4, valid, all_idx)

    return results


def _exact_xattn_weights(
    mod: torch.nn.Module,
    queries: torch.Tensor,
    context: torch.Tensor,
    *,
    key_valid: Optional[torch.Tensor] = None,
    q_xyz: Optional[torch.Tensor] = None,
    k_xyz: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rows, num_q, _ = queries.shape
    num_k = context.shape[1]
    q = (
        mod.q_proj(mod.norm_q(queries))
        .reshape(rows, num_q, mod.num_heads, mod.head_dim)
        .permute(0, 2, 1, 3)
    )
    kv = mod.kv_proj(mod.norm_kv(context)).reshape(rows, num_k, 2, mod.num_heads, mod.head_dim)
    k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
    if mod.q_norm is not None:
        q = mod.q_norm(q).to(v.dtype)
        k = mod.k_norm(k).to(v.dtype)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(mod.head_dim)
    if getattr(mod, "use_spatial_bias", False) and q_xyz is not None and k_xyz is not None:
        dist2 = torch.cdist(q_xyz.float(), k_xyz.float(), p=2).pow(2)
        beta = (mod.spatial_beta_min + F.softplus(mod.spatial_log_beta.float())).view(1, mod.num_heads, 1, 1)
        scores = scores - beta * dist2.unsqueeze(1)
    if key_valid is not None:
        has_valid = key_valid.any(dim=-1)
        safe = key_valid | ~has_valid.unsqueeze(-1)
        scores = scores.masked_fill(~safe[:, None, None, :], -1e9)
    return torch.softmax(scores, dim=-1)


def latent_utilization_analysis(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_probes: int = 8,
    max_windows: int = 4,
    seed: int = 20261230,
) -> Optional[Dict[str, Any]]:
    """Analyze LUNA latent query usage, gradient norms, and LOO ablations."""
    if not isinstance(model, LUNAEGNeoBERT):
        return None
    model.eval()
    sub_b = min(int(max_windows), patches.shape[0])
    p0 = patches[:sub_b].float()
    c0 = coords[:sub_b].float()
    v0 = valid[:sub_b].bool()
    bsz, times, chans, patch_len = p0.shape
    q_num = model.num_queries
    hid = model.config.hidden_size

    with torch.no_grad():
        tokens = p0.reshape(bsz, times * chans, patch_len).masked_fill(~v0.reshape(bsz, times * chans, 1), 0.0)
        chan_hidden = model.stem(tokens, grid=(times, chans)).reshape(bsz, times, chans, hid)
        xyz = c0[..., :3] / model.coord_scale_xyz
        lxyz = (model.latent_xyz / model.coord_scale_xyz).view(1, 1, q_num, 3).expand(bsz, times, q_num, 3)
        coord_embed = model.coord_mlp(xyz)
        chan_kv = (chan_hidden + coord_embed).reshape(bsz * times, chans, hid)
        q_init = model.latent_queries.expand(bsz * times, -1, -1)
        u_attn = _exact_xattn_weights(
            model.unify, q_init, chan_kv,
            key_valid=v0.reshape(bsz * times, chans),
            q_xyz=lxyz.reshape(bsz * times, q_num, 3),
            k_xyz=xyz.reshape(bsz * times, chans, 3),
        )
        u_ent = -(u_attn * u_attn.clamp_min(1e-12).log()).sum(dim=-1)
        unify_eff_ch = float(torch.exp(u_ent).mean().item())

        lat_final = model(p0, c0, mask=None, valid=v0, grid=(times, chans), return_latents=True)[-1]
        lat4 = lat_final.reshape(bsz * times, q_num, hid).float()
        lat_n = F.normalize(lat4, dim=-1, eps=1e-8)
        gram = torch.matmul(lat_n, lat_n.transpose(-2, -1))
        q_cos = float(((gram.sum(dim=(-2, -1)) - gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)) / float(q_num * (q_num - 1))).mean().item())

        q_ranks = []
        for r in range(lat4.shape[0]):
            lc = lat4[r] - lat4[r].mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(lc).clamp_min(0.0)
            tot = sv.sum()
            if float(tot) > 1e-12:
                pr = (sv / tot).clamp_min(1e-12)
                q_ranks.append(float(torch.exp(-(pr * pr.log()).sum()).item()))
        q_rank = float(np.mean(q_ranks)) if q_ranks else 0.0

        coord_q = coord_embed.reshape(bsz * times, chans, hid)
        q_xyz_dec = xyz.reshape(bsz * times, chans, 3)
        k_xyz_dec = lxyz.reshape(bsz * times, q_num, 3)
        d_attn = _exact_xattn_weights(
            model.channel_decoder, coord_q, lat4, key_valid=None, q_xyz=q_xyz_dec, k_xyz=k_xyz_dec
        )
        vmask = v0.reshape(bsz * times, 1, chans, 1).float()
        w_sum = (d_attn * vmask).sum(dim=(0, 1, 2))
        usage = (w_sum / w_sum.sum().clamp_min(1e-12)).cpu().numpy()
        ent = float(-np.sum(usage * np.log(np.maximum(usage, 1e-12))))
        eff_q = float(math.exp(ent))

        # Full decoder output baseline
        z_full = model.decode_norm(
            model.channel_decoder(coord_q, lat4, key_valid=None, q_xyz=q_xyz_dec, k_xyz=k_xyz_dec)
        ).reshape(bsz, times, chans, hid)
        z_full_v = z_full[v0]
        z_full_norm = float(z_full_v.norm().item()) + 1e-12

        # Per-query leave-one-out ablation contribution
        loo_rel: List[float] = []
        for q in range(q_num):
            km = torch.ones((bsz * times, q_num), dtype=torch.bool)
            km[:, q] = False
            z_ab = model.decode_norm(
                model.channel_decoder(coord_q, lat4, key_valid=km, q_xyz=q_xyz_dec, k_xyz=k_xyz_dec)
            ).reshape(bsz, times, chans, hid)
            delta = float((z_full_v - z_ab[v0]).norm().item()) / z_full_norm
            loo_rel.append(delta)

    # Per-query Hutchinson gradient sensitivity w.r.t. final latent slot q
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_flat = v0.reshape(bsz * times, chans, 1).float()
    g_sq = torch.zeros(q_num, dtype=torch.float64)
    n_valid = float(v0.sum().item())
    for _ in range(int(num_probes)):
        lat_in = lat4.detach().clone().requires_grad_(True)
        z_out = model.decode_norm(
            model.channel_decoder(coord_q.detach(), lat_in, key_valid=None, q_xyz=q_xyz_dec, k_xyz=k_xyz_dec)
        )
        probe = (torch.randint(0, 2, z_out.shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * v_flat
        (glat,) = torch.autograd.grad((z_out * probe).sum(), (lat_in,))
        g_sq += glat.detach().double().pow(2).sum(dim=(0, 2)) / max(n_valid, 1.0)
    g_rms = torch.sqrt(g_sq / max(int(num_probes), 1)).numpy()

    loo_arr = np.asarray(loo_rel, dtype=np.float64)
    return {
        "n_queries": int(q_num),
        "decoder_query_eff_count": round(eff_q, 4),
        "decoder_query_entropy_norm": round(ent / math.log(q_num), 4),
        "latent_query_eff_rank_per_frame": round(q_rank, 4),
        "latent_query_mean_cos": round(q_cos, 6),
        "decoder_active_queries_gt_half_unif": int((usage > (0.5 / q_num)).sum()),
        "unify_attn_eff_channels": round(unify_eff_ch, 4),
        "decoder_query_usage": [round(float(x), 5) for x in usage.tolist()],
        "per_query_grad_rms": [round(float(x), 5) for x in g_rms.tolist()],
        "per_query_ablation_rel_l2": [round(float(x), 5) for x in loo_arr.tolist()],
        "spearman_usage_vs_grad": round(_spearman_r(usage, g_rms), 4),
        "spearman_usage_vs_ablation": round(_spearman_r(usage, loo_arr), 4),
        "spearman_grad_vs_ablation": round(_spearman_r(g_rms, loo_arr), 4),
    }


@torch.no_grad()
def spatial_mixing_matrix(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    channel_names: Optional[Sequence[str]] = None,
    *,
    eps: float = 1.0,
    max_windows: int = 4,
    seed: int = 20261230,
) -> Dict[str, Any]:
    """Compute exact C x C sensitivity matrix M_{ij} = E[||dh_i|| / ||dx_j||]."""
    model.eval()
    sub_b = min(int(max_windows), patches.shape[0])
    p0 = patches[:sub_b].float()
    c0 = coords[:sub_b].float()
    v0 = valid[:sub_b].bool()
    bsz, times, chans, patch_len = p0.shape

    z_base = model(p0, c0, mask=None, valid=v0, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(bsz, times, patch_len, generator=gen)
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12) * float(eps)

    mat = np.zeros((chans, chans), dtype=np.float64)
    for j in range(chans):
        vj = v0[:, :, j]
        if not bool(vj.any()):
            continue
        p_pert = p0.clone()
        p_pert[:, :, j, :] = p_pert[:, :, j, :] + noise * vj.unsqueeze(-1).float()
        z_pert = model(p_pert, c0, mask=None, valid=v0, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)
        # (B, T, C) L2 output diff per input unit perturbation norm (eps)
        diff = (z_pert - z_base).norm(dim=-1) / max(float(eps), 1e-12)
        # Average over valid (B, T) entries per output channel i
        vm = v0.float() * vj.unsqueeze(-1).float()
        col = (diff * vm).sum(dim=(0, 1)) / vm.sum(dim=(0, 1)).clamp_min(1.0)
        mat[:, j] = col.cpu().numpy()

    xyz = c0[0, 0, :, :3].cpu().numpy()
    d_geo = _geodesic_distances(xyz)
    d_mm = d_geo * 1000.0
    diag = np.diag(mat)
    off_mask = ~np.eye(chans, dtype=bool)
    diag_mean = float(np.mean(diag))
    off_mean = float(np.mean(mat[off_mask])) if off_mask.any() else 0.0

    # Ipsilateral vs contralateral (exclude midline |x| <= 0.015)
    left = xyz[:, 0] < -0.015
    right = xyz[:, 0] > 0.015
    ipsi_vals, contra_vals = [], []
    for i in range(chans):
        for j in range(chans):
            if i == j:
                continue
            if (left[i] and left[j]) or (right[i] and right[j]):
                ipsi_vals.append(mat[i, j])
            elif (left[i] and right[j]) or (right[i] and left[j]):
                contra_vals.append(mat[i, j])
    ipsi_mean = float(np.mean(ipsi_vals)) if ipsi_vals else float("nan")
    contra_mean = float(np.mean(contra_vals)) if contra_vals else float("nan")

    # C3 <-> C4 motor cortex coupling
    c3_idx = c4_idx = None
    if channel_names is not None:
        cleaned = [_clean_ch_name(n) for n in channel_names]
        c3_idx = cleaned.index("C3") if "C3" in cleaned else None
        c4_idx = cleaned.index("C4") if "C4" in cleaned else None

    bins = [(0.0, 40.0), (40.0, 80.0), (80.0, 120.0), (120.0, 1e9)]
    binned_decay = {}
    for lo, hi in bins:
        m_b = off_mask & (d_mm >= lo) & (d_mm < hi)
        label = f"{int(lo)}-{int(hi)}mm" if hi < 1e6 else f">{int(lo)}mm"
        binned_decay[label] = round(float(np.mean(mat[m_b])), 6) if np.any(m_b) else None

    total_mass = float(np.sum(mat))
    off_mass = float(np.sum(mat[off_mask]))
    r_eff = float(np.sum(mat * d_mm) / max(total_mass, 1e-12))
    r_eff_off = float(np.sum(mat[off_mask] * d_mm[off_mask]) / max(off_mass, 1e-12))
    geo_r = _spearman_r(mat[off_mask], d_mm[off_mask])

    return {
        "n_windows": sub_b,
        "eps": float(eps),
        "diag_mean": round(diag_mean, 6),
        "off_diag_mean": round(off_mean, 6),
        "self_to_other_ratio": round(diag_mean / (off_mean + 1e-12), 4),
        "ipsi_mean": round(ipsi_mean, 6),
        "contra_mean": round(contra_mean, 6),
        "ipsi_to_contra_ratio": round(ipsi_mean / (contra_mean + 1e-12), 4) if math.isfinite(contra_mean) else None,
        "c3_self": round(float(mat[c3_idx, c3_idx]), 6) if c3_idx is not None else None,
        "c4_self": round(float(mat[c4_idx, c4_idx]), 6) if c4_idx is not None else None,
        "c3_to_c4": round(float(mat[c4_idx, c3_idx]), 6) if (c3_idx is not None and c4_idx is not None) else None,
        "c4_to_c3": round(float(mat[c3_idx, c4_idx]), 6) if (c3_idx is not None and c4_idx is not None) else None,
        "geodesic_decay_spearman_r": round(geo_r, 4),
        "binned_decay_mean": binned_decay,
        "effective_mixing_radius_mm": round(r_eff, 2),
        "effective_mixing_radius_offdiag_mm": round(r_eff_off, 2),
        "channel_names": list(channel_names) if channel_names is not None else [str(i) for i in range(chans)],
        "matrix": np.round(mat, 5).tolist(),
    }


def _pool_valid_mean_np(state: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    bsz = state.shape[0]
    s = state.float()
    vf = valid.reshape(bsz, -1).to(s.dtype).unsqueeze(-1)
    return ((s * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)).cpu().numpy()


def _cos_and_rel_l2_np(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
    rel = float(np.linalg.norm(af - bf) / (na + 1e-12))
    return cos, rel


def preprocessing_sensitivity_analysis(
    model: torch.nn.Module,
    ref_inputs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    paired_variants: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    max_windows: int = 16,
) -> Dict[str, Any]:
    """5th P1 offline mechanism diagnostic: preprocessing & perturbation stability.

    Compares ``ref_inputs = (patches, coords, valid)`` against each named variant
    in ``paired_variants`` (e.g. ``continuous_vs_epoch``, ``lowfreq_removed``,
    ``car_vs_nocar``, ``car64_vs_car19``) on a unified footing across depths:
      - Unified pooled CKA (valid-mean trial vectors) at ``stem``, ``mid``, ``last``.
      - Unified token-level CKA, cosine, and relative L2 at every block output
        plus ``stem`` and ``final_norm``.
      - Edge (``t=0, t=-1``) vs interior (``t=1..-2``) patch sensitivity.
    """
    model.eval()
    sub = min(int(max_windows), int(ref_inputs[0].shape[0]))
    p_r = ref_inputs[0][:sub].float()
    c_r = ref_inputs[1][:sub].float()
    v_r = ref_inputs[2][:sub].bool()
    bsz, times, chans, _ = p_r.shape

    def _run_capture(p: torch.Tensor, c: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        cap: Dict[str, torch.Tensor] = {}
        hh = model.stem.register_forward_hook(lambda _m, _i, o: cap.__setitem__("stem", o.detach().float()))
        try:
            with torch.inference_mode():
                states = model(p, c, mask=None, valid=v, grid=(p.shape[1], p.shape[2]))
        finally:
            hh.remove()
        return cap["stem"], tuple(s.float() for s in states)

    ref_stem, ref_states = _run_capture(p_r, c_r, v_r)
    n_blocks = len(ref_states) - 1
    mid_idx = max(0, (n_blocks // 2) - 1)
    results: Dict[str, Any] = {
        "n_windows": sub,
        "num_layers": n_blocks,
        "mid_tap_index": mid_idx,
        "variants": {},
    }

    for vname, (pa_in, ca_in, va_in) in paired_variants.items():
        p_a = pa_in[:sub].float()
        c_a = ca_in[:sub].float()
        v_a = va_in[:sub].bool()
        if p_a.shape != p_r.shape:
            raise ValueError(f"variant {vname!r} shape {tuple(p_a.shape)} != ref shape {tuple(p_r.shape)}")
        alt_stem, alt_states = _run_capture(p_a, c_a, v_a)

        # Common valid tokens for fair comparison
        common_v = (v_r & v_a).reshape(bsz, times * chans)
        depth_summary: Dict[str, Any] = {}
        for d_label, s_ref, s_alt in (
            ("stem", ref_stem, alt_stem),
            ("mid", ref_states[mid_idx], alt_states[mid_idx]),
            ("last", ref_states[-1], alt_states[-1]),
        ):
            pool_r = _pool_valid_mean_np(s_ref, common_v)
            pool_a = _pool_valid_mean_np(s_alt, common_v)
            p_cos, p_rel = _cos_and_rel_l2_np(pool_r, pool_a)
            p_cka = _linear_cka(pool_r, pool_a) if sub >= 2 else float("nan")
            t_r = s_ref.reshape(bsz, -1).cpu().numpy()
            t_a = s_alt.reshape(bsz, -1).cpu().numpy()
            t_cos, t_rel = _cos_and_rel_l2_np(t_r, t_a)
            t_cka = _linear_cka(t_r, t_a) if sub >= 2 else float("nan")
            depth_summary[d_label] = {
                "pooled_cos": round(p_cos, 6),
                "pooled_rel_l2": round(p_rel, 6),
                "pooled_cka": round(p_cka, 6) if math.isfinite(p_cka) else None,
                "token_cos": round(t_cos, 6),
                "token_rel_l2": round(t_rel, 6),
                "token_cka": round(t_cka, 6) if math.isfinite(t_cka) else None,
            }

        # Full layer-by-layer perturbation propagation curve
        curve: List[Dict[str, Any]] = []
        for idx, (sr, sa) in enumerate([(ref_stem, alt_stem)] + list(zip(ref_states, alt_states))):
            tag = "stem" if idx == 0 else ("final_norm" if idx == len(ref_states) else f"block_{idx - 1}")
            tr = sr.reshape(bsz, -1).cpu().numpy()
            ta = sa.reshape(bsz, -1).cpu().numpy()
            cos_t, rel_t = _cos_and_rel_l2_np(tr, ta)
            cka_t = _linear_cka(tr, ta) if sub >= 2 else float("nan")
            curve.append({
                "layer": tag,
                "token_cos": round(cos_t, 6),
                "token_rel_l2": round(rel_t, 6),
                "token_cka": round(cka_t, 6) if math.isfinite(cka_t) else None,
            })

        # Edge (t=0, t=-1) vs interior (t=1..-2) patch sensitivity at final_norm
        last_r4 = ref_states[-1].reshape(bsz, times, chans, -1)
        last_a4 = alt_states[-1].reshape(bsz, times, chans, -1)
        if times >= 3:
            edge_idx = [0, times - 1]
            int_idx = list(range(1, times - 1))
            ec, er = _cos_and_rel_l2_np(last_r4[:, edge_idx].cpu().numpy(), last_a4[:, edge_idx].cpu().numpy())
            ic, ir = _cos_and_rel_l2_np(last_r4[:, int_idx].cpu().numpy(), last_a4[:, int_idx].cpu().numpy())
            edge_vs_int = {
                "edge_cos": round(ec, 6),
                "edge_rel_l2": round(er, 6),
                "interior_cos": round(ic, 6),
                "interior_rel_l2": round(ir, 6),
                "edge_to_interior_rel_l2_ratio": round(er / (ir + 1e-12), 4),
            }
        else:
            edge_vs_int = None

        results["variants"][vname] = {
            "depths": depth_summary,
            "layer_propagation": curve,
            "edge_vs_interior_last": edge_vs_int,
        }
    return results
