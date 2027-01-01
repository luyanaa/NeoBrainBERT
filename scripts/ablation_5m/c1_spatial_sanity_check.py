#!/usr/bin/env python3
"""Independent CPU-only C1_LUNA Spatial Sanity Check.

Tests whether LUNAEGNeoBERT's recovered channel_wise_variance after the
RBF spatial bias + RMSNorm fix reflects genuine signal diversity f(x_{c,t})
or predominantly a static coordinate prior g(p_c).

Compares 5 arms across 6 counterfactual conditions:
  - C1_LUNA_400step_student
  - C1_LUNA_400step_ema
  - C1_LUNA_matched_random   (repaired RBF + RMSNorm architecture, 5,717,194 params)
  - A0_TS_400step_student
  - A0_TS_matched_random
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.eval_suite.datasets import load_eegmmidb
from neobert.eeg.model import LUNAEGNeoBERT
from neobert.eeg.neuroatlas_adapter import NeoBrainBERTNeuroAtlasBackbone, load_l1_trunk
from neobert.eeg.objectives import _masked_axis_variance, representation_diagnostics

DIAG_SEED = 20261230


def _derangement(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(1000):
        p = torch.randperm(n, generator=g)
        if not bool((p == torch.arange(n)).any()):
            return p
    return torch.roll(torch.arange(n), shifts=1)


def _select_diverse_windows(ds, n_windows: int = 16) -> List[int]:
    by_subj: Dict[str, List[int]] = {}
    for i, s in enumerate(ds.subject_ids):
        by_subj.setdefault(str(s), []).append(i)
    subjects = sorted(by_subj.keys())
    picked: List[int] = []
    # Take one window per distinct subject first, cycling if n_windows > len(subjects).
    round_idx = 0
    while len(picked) < n_windows:
        added = False
        for s in subjects:
            idxs = by_subj[s]
            if round_idx < len(idxs):
                picked.append(idxs[len(idxs) // 2 if round_idx == 0 else round_idx])
                added = True
                if len(picked) >= n_windows:
                    break
        if not added:
            break
        round_idx += 1
    return picked


def _prepare_real_batch(trunk: torch.nn.Module, n_windows: int = 16) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    ds = load_eegmmidb(subset="legacy_21_dev", task="mi", download=False)
    idxs = _select_diverse_windows(ds, n_windows=n_windows)
    adapter = NeoBrainBERTNeuroAtlasBackbone(
        trunk,
        device=torch.device("cpu"),
        layers=("last",),
        pooling="valid_mean",
        reference_type=ds.reference_type,
        confound_filter="none",
        window_mode="native",
        append_log_rms=False,
        allow_sparse=False,
    )
    ps, cs, vs = [], [], []
    for i in idxs:
        p, c, v, _ = adapter._prepare_single(
            ds.signals_uv[i], ds.channel_names, ds.sfreq, reference_type=ds.reference_type
        )
        ps.append(p)
        cs.append(c)
        vs.append(v)
    return (
        torch.stack(ps, dim=0),
        torch.stack(cs, dim=0),
        torch.stack(vs, dim=0),
        list(ds.channel_names),
    )


def _find_cz_channel(coords: torch.Tensor, valid: torch.Tensor) -> int:
    # Choose valid electrode closest to scalp apex (x=0, y=0) across frame 0.
    v0 = valid[0, 0]
    xyz0 = coords[0, 0, :, :3]
    dist = xyz0[:, 0].pow(2) + xyz0[:, 1].pow(2)
    dist = dist.masked_fill(~v0, float("inf"))
    return int(dist.argmin().item())


def _build_conditions(
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    seed: int = DIAG_SEED,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor, int]:
    bsz, times, chans, _ = patches.shape
    cz_idx = _find_cz_channel(coords, valid)
    perm = _derangement(chans, seed=seed)

    # Broadcast one valid channel (Cz-nearest) into every valid channel.
    bcast = torch.zeros_like(patches)
    for b in range(bsz):
        src_c = cz_idx if bool(valid[b, 0, cz_idx]) else int(torch.nonzero(valid[b, 0])[0].item())
        src = patches[b, :, src_c : src_c + 1, :].expand(times, chans, -1)
        bcast[b] = torch.where(valid[b].unsqueeze(-1), src, torch.zeros_like(src))

    # Uniform spatial coordinates (mean valid xyz per window), preserving time axis.
    uni_coords = coords.clone()
    vf = valid.unsqueeze(-1).float()
    mean_xyz = (coords[..., :3] * vf).sum(dim=2, keepdim=True) / vf.sum(dim=2, keepdim=True).clamp_min(1.0)
    uni_coords[..., :3] = torch.where(valid.unsqueeze(-1), mean_xyz.expand_as(coords[..., :3]), coords[..., :3])

    conditions = {
        "normal": (patches, coords, valid),
        "zero_eeg": (torch.zeros_like(patches), coords, valid),
        "broadcast_eeg": (bcast, coords, valid),
        "perm_eeg_only": (patches[:, :, perm, :].contiguous(), coords, valid[:, :, perm].contiguous()),
        "perm_joint": (
            patches[:, :, perm, :].contiguous(),
            coords[:, :, perm, :].contiguous(),
            valid[:, :, perm].contiguous(),
        ),
        "uniform_coords": (patches, uni_coords, valid),
    }
    return conditions, perm, cz_idx


def _compute_global_eff_rank(z4: torch.Tensor, valid3: torch.Tensor, max_tokens: int = 4096) -> float:
    toks = z4[valid3].detach().float()
    if toks.shape[0] < 2:
        return 0.0
    if toks.shape[0] > max_tokens:
        stride = max(1, toks.shape[0] // max_tokens)
        toks = toks[::stride][:max_tokens]
    centered = toks - toks.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered).clamp_min(0.0)
    total = sv.sum()
    if float(total) <= 1e-12:
        return 0.0
    p = (sv / total).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def _compute_dynamic_channel_var(z4: torch.Tensor, valid3: torch.Tensor) -> float:
    vf = valid3.float().unsqueeze(-1)
    t_cnt = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    t_mean = (z4.float() * vf).sum(dim=1, keepdim=True) / t_cnt
    z_dyn = z4.float() - t_mean
    return float(_masked_axis_variance(z_dyn, valid3, axis=2).item())


def _exact_xattn_weights(
    mod: torch.nn.Module,
    queries: torch.Tensor,
    context: torch.Tensor,
    *,
    key_valid: Optional[torch.Tensor] = None,
    q_xyz: Optional[torch.Tensor] = None,
    k_xyz: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reproduce _CrossAttention attention probabilities (rows, heads, nq, nk)."""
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
    q_f, k_f = q.float(), k.float()
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) / math.sqrt(mod.head_dim)
    if getattr(mod, "use_spatial_bias", False) and q_xyz is not None and k_xyz is not None:
        dist2 = torch.cdist(q_xyz.float(), k_xyz.float(), p=2).pow(2)
        beta = (mod.spatial_beta_min + F.softplus(mod.spatial_log_beta.float())).view(1, mod.num_heads, 1, 1)
        scores = scores - beta * dist2.unsqueeze(1)
    if key_valid is not None:
        has_valid = key_valid.any(dim=-1)
        safe = key_valid | ~has_valid.unsqueeze(-1)
        scores = scores.masked_fill(~safe[:, None, None, :], -1e9)
    return torch.softmax(scores, dim=-1)


@torch.no_grad()
def _luna_query_diagnostics(
    model: LUNAEGNeoBERT,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, Any]:
    bsz, times, chans, patch = patches.shape
    num_tokens = times * chans
    tokens = patches.reshape(bsz, num_tokens, patch).masked_fill(~valid.reshape(bsz, num_tokens, 1), 0.0)
    chan_hidden = model.stem(tokens, grid=(times, chans)).reshape(bsz, times, chans, model.config.hidden_size)
    xyz = (coords[..., :3].float() / model.coord_scale_xyz).to(chan_hidden.dtype)
    lxyz = (
        (model.latent_xyz / model.coord_scale_xyz)
        .to(chan_hidden.dtype)
        .view(1, 1, model.num_queries, 3)
        .expand(bsz, times, model.num_queries, 3)
    )
    coord_embed = model.coord_mlp(xyz)
    chan_kv = (chan_hidden + coord_embed).reshape(bsz * times, chans, model.config.hidden_size)
    q_init = model.latent_queries.expand(bsz * times, -1, -1).to(chan_hidden.dtype)
    unify_attn = _exact_xattn_weights(
        model.unify,
        q_init,
        chan_kv,
        key_valid=valid.reshape(bsz * times, chans),
        q_xyz=lxyz.reshape(bsz * times, model.num_queries, 3),
        k_xyz=xyz.reshape(bsz * times, chans, 3),
    )
    # Effective number of source channels attended per query.
    u_ent = -(unify_attn * unify_attn.clamp_min(1e-12).log()).sum(dim=-1)
    unify_eff_ch = float(torch.exp(u_ent).mean().item())

    # Final latent states (return_latents=True).
    lat_final = model(patches, coords, mask=None, valid=valid, grid=(times, chans), return_latents=True)[-1]
    lat4 = lat_final.reshape(bsz * times, model.num_queries, model.config.hidden_size).float()

    # Mean off-diagonal cosine among the 16 latent queries.
    lat_n = F.normalize(lat4, dim=-1, eps=1e-8)
    gram = torch.matmul(lat_n, lat_n.transpose(-2, -1))
    q_num = model.num_queries
    off_diag = (gram.sum(dim=(-2, -1)) - gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)) / float(q_num * (q_num - 1))
    q_mean_cos = float(off_diag.mean().item())

    # Effective rank across the 16 queries per (b, t) frame (max = 16).
    q_ranks = []
    for r in range(lat4.shape[0]):
        lc = lat4[r] - lat4[r].mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(lc).clamp_min(0.0)
        tot = sv.sum()
        if float(tot) > 1e-12:
            pr = (sv / tot).clamp_min(1e-12)
            q_ranks.append(float(torch.exp(-(pr * pr.log()).sum()).item()))
    q_eff_rank = float(np.mean(q_ranks)) if q_ranks else 0.0

    # Exact channel_decoder attention weights over the 16 queries.
    coord_q = coord_embed.reshape(bsz * times, chans, model.config.hidden_size)
    dec_attn = _exact_xattn_weights(
        model.channel_decoder,
        coord_q,
        lat4.to(coord_q.dtype),
        key_valid=None,
        q_xyz=xyz.reshape(bsz * times, chans, 3),
        k_xyz=lxyz.reshape(bsz * times, model.num_queries, 3),
    )
    # Average across valid (b*t, c) electrodes and heads -> length-16 usage distribution.
    vmask = valid.reshape(bsz * times, 1, chans, 1).float()
    w_sum = (dec_attn * vmask).sum(dim=(0, 1, 2))
    usage = (w_sum / w_sum.sum().clamp_min(1e-12)).cpu().numpy()
    ent = float(-np.sum(usage * np.log(np.maximum(usage, 1e-12))))
    eff_q = float(math.exp(ent))

    beta_u = (model.unify.spatial_beta_min + F.softplus(model.unify.spatial_log_beta.float())).tolist()
    beta_d = (
        model.channel_decoder.spatial_beta_min + F.softplus(model.channel_decoder.spatial_log_beta.float())
    ).tolist()
    return {
        "latent_query_mean_cos": round(q_mean_cos, 6),
        "latent_query_eff_rank_per_frame": round(q_eff_rank, 4),
        "decoder_query_usage": [round(float(x), 4) for x in usage.tolist()],
        "decoder_query_eff_count": round(eff_q, 4),
        "decoder_query_entropy_norm": round(ent / math.log(q_num), 4),
        "decoder_query_min": round(float(usage.min()), 4),
        "decoder_query_max": round(float(usage.max()), 4),
        "decoder_active_queries_gt_half_unif": int((usage > (0.5 / q_num)).sum()),
        "unify_attn_eff_channels": round(unify_eff_ch, 4),
        "beta_unify": [round(float(b), 4) for b in beta_u],
        "beta_decoder": [round(float(b), 4) for b in beta_d],
    }


def _jacobian_sensitivity(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_probes: int = 8,
    seed: int = DIAG_SEED,
) -> Dict[str, float]:
    """Hutchinson RMS Jacobian norm w.r.t. EEG patches and normalized xyz."""
    sub_b = min(4, patches.shape[0])
    p_base = patches[:sub_b].detach().float()
    c_base = coords[:sub_b].detach().float()
    v_sub = valid[:sub_b]
    bsz, times, chans, _ = p_base.shape
    scale = (
        model.coord_scale_xyz.detach().float().view(1, 1, 1, 3)
        if hasattr(model, "coord_scale_xyz")
        else torch.tensor([0.09, 0.09, 0.09], dtype=torch.float32).view(1, 1, 1, 3)
    )
    xyz_norm_base = c_base[..., :3] / scale
    t_col = c_base[..., 3:4]
    n_valid = float(v_sub.sum().item())
    v_flat = v_sub.reshape(bsz, times * chans).unsqueeze(-1).float()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    eeg_sq_sum = 0.0
    xyz_sq_sum = 0.0
    for _ in range(num_probes):
        x_in = p_base.clone().requires_grad_(True)
        xyz_in = xyz_norm_base.clone().requires_grad_(True)
        coords_in = torch.cat([xyz_in * scale, t_col], dim=-1)
        out = model(x_in, coords_in, mask=None, valid=v_sub, grid=(times, chans))[-1].float()
        probe = (torch.randint(0, 2, out.shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * v_flat
        scalar = (out * probe).sum()
        gx, gxyz = torch.autograd.grad(scalar, (x_in, xyz_in), retain_graph=False, allow_unused=True)
        if gx is not None:
            eeg_sq_sum += float(gx.pow(2).sum().item()) / max(n_valid, 1.0)
        if gxyz is not None:
            xyz_sq_sum += float(gxyz.pow(2).sum().item()) / max(n_valid, 1.0)
    eeg_rms = math.sqrt(eeg_sq_sum / max(num_probes, 1))
    xyz_rms = math.sqrt(xyz_sq_sum / max(num_probes, 1))
    return {
        "grad_eeg_rms": round(eeg_rms, 6),
        "grad_xyz_rms": round(xyz_rms, 6),
        "grad_eeg_to_xyz_ratio": round(eeg_rms / (xyz_rms + 1e-12), 4),
    }


@torch.no_grad()
def _single_channel_perturbation(
    model: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    c0: int,
    seed: int = DIAG_SEED,
) -> Dict[str, float]:
    sub_b = min(4, patches.shape[0])
    p0 = patches[:sub_b]
    c_sub = coords[:sub_b]
    v_sub = valid[:sub_b]
    bsz, times, chans, patch_len = p0.shape
    z_base = model(p0, c_sub, mask=None, valid=v_sub, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(sub_b, times, patch_len, generator=gen)
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    p_pert = p0.clone()
    p_pert[:, :, c0, :] = p_pert[:, :, c0, :] + noise * v_sub[:, :, c0 : c0 + 1].float()
    z_pert = model(p_pert, c_sub, mask=None, valid=v_sub, grid=(times, chans))[-1].float().reshape(bsz, times, chans, -1)

    diff_l2 = (z_pert - z_base).norm(dim=-1)  # (B, T, C)
    self_d = float(diff_l2[:, :, c0][v_sub[:, :, c0]].mean().item())
    other_mask = v_sub.clone()
    other_mask[:, :, c0] = False
    other_d = float(diff_l2[other_mask].mean().item()) if bool(other_mask.any()) else 0.0
    return {
        "single_ch_self_delta_l2": round(self_d, 6),
        "single_ch_other_delta_l2": round(other_d, 6),
        "single_ch_self_to_other_ratio": round(self_d / (other_d + 1e-12), 4),
    }


def _evaluate_arm(
    arm_name: str,
    model: torch.nn.Module,
    conditions: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    perm: torch.Tensor,
    cz_idx: int,
) -> Dict[str, Any]:
    model.eval()
    inv_perm = torch.argsort(perm)
    is_luna = isinstance(model, LUNAEGNeoBERT)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[sanity] === {arm_name} (params={n_params:,}, is_luna={is_luna}) ===", flush=True)

    p_n, c_n, v_n = conditions["normal"]
    bsz, times, chans, _ = p_n.shape
    with torch.no_grad():
        z_norm = model(p_n, c_n, mask=None, valid=v_n, grid=(times, chans))[-1].float()
    z_norm4 = z_norm.reshape(bsz, times, chans, -1)
    norm_frob = float(z_norm4[v_n].norm().item())

    cond_results: Dict[str, Any] = {}
    for cname, (p_c, c_c, v_c) in conditions.items():
        with torch.no_grad():
            z_c = model(p_c, c_c, mask=None, valid=v_c, grid=(times, chans))[-1].float()
        z_c4 = z_c.reshape(bsz, times, chans, -1)
        v_flat = v_c.reshape(bsz, times * chans)
        diag = representation_diagnostics(z_c, z_c, valid=v_flat, grid=(times, chans))
        v_ch = float(diag["channel_wise_variance"].item())
        v_t = float(diag["temporal_variance"].item())
        v_ch_dyn = _compute_dynamic_channel_var(z_c4, v_c)
        g_rank = _compute_global_eff_rank(z_c4, v_c)

        entry: Dict[str, Any] = {
            "channel_wise_variance": round(v_ch, 6),
            "temporal_variance": round(v_t, 6),
            "dynamic_channel_variance": round(v_ch_dyn, 6),
            "repr_eff_rank": round(float(diag["repr_eff_rank"].item()), 4),
            "global_repr_eff_rank": round(g_rank, 4),
            "feature_norm": round(float(diag["student_feature_norm"].item()), 4),
            "repr_std_mean": round(float(diag["repr_std_mean"].item()), 6),
            "mean_pairwise_cosine": round(float(diag["mean_pairwise_cosine"].item()), 6),
        }

        if cname == "perm_joint":
            z_unp = z_c4[:, :, inv_perm, :]
            diff = (z_unp - z_norm4)[v_n]
            entry["equivariance_max_abs"] = float(diff.abs().max().item())
            entry["equivariance_mean_l2"] = round(float(diff.norm(dim=-1).mean().item()), 8)
            entry["equivariance_cos"] = round(
                float(F.cosine_similarity(z_unp[v_n], z_norm4[v_n], dim=-1).mean().item()), 8
            )
            entry["emb_l2_vs_normal"] = entry["equivariance_mean_l2"]
            entry["emb_rel_l2_vs_normal"] = round(float(diff.norm().item()) / (norm_frob + 1e-12), 8)
            entry["emb_cos_vs_normal"] = entry["equivariance_cos"]
        else:
            diff = (z_c4 - z_norm4)[v_n]
            entry["emb_l2_vs_normal"] = round(float(diff.norm(dim=-1).mean().item()), 6)
            entry["emb_rel_l2_vs_normal"] = round(float(diff.norm().item()) / (norm_frob + 1e-12), 6)
            entry["emb_cos_vs_normal"] = round(
                float(F.cosine_similarity(z_c4[v_n], z_norm4[v_n], dim=-1).mean().item()), 6
            )

        if cname in ("normal", "zero_eeg", "broadcast_eeg"):
            entry["jacobian"] = _jacobian_sensitivity(model, p_c, c_c, v_c)
        if cname == "normal":
            entry["single_ch_perturbation"] = _single_channel_perturbation(model, p_c, c_c, v_c, cz_idx)
        if is_luna and cname != "perm_joint":
            entry["luna_queries"] = _luna_query_diagnostics(model, p_c, c_c, v_c)

        cond_results[cname] = entry
        print(
            f"  {cname:14s} | V_C={v_ch:.5f} V_C_dyn={v_ch_dyn:.5f} V_T={v_t:.5f} "
            f"gRank={g_rank:6.2f} pCos={entry['mean_pairwise_cosine']:.3f} "
            f"dL2={entry['emb_l2_vs_normal']:.4f} cosN={entry['emb_cos_vs_normal']:.4f}",
            flush=True,
        )

    vc_norm = cond_results["normal"]["channel_wise_variance"]
    vt_norm = cond_results["normal"]["temporal_variance"]
    ratios = {
        "R_pos": round(cond_results["zero_eeg"]["channel_wise_variance"] / (vc_norm + 1e-12), 6),
        "R_bcast": round(cond_results["broadcast_eeg"]["channel_wise_variance"] / (vc_norm + 1e-12), 6),
        "R_dyn": round(cond_results["normal"]["dynamic_channel_variance"] / (vc_norm + 1e-12), 6),
        "R_uniform_coord": round(cond_results["uniform_coords"]["channel_wise_variance"] / (vc_norm + 1e-12), 6),
        "V_T_zero_ratio": round(cond_results["zero_eeg"]["temporal_variance"] / (vt_norm + 1e-12), 6),
    }
    print(f"  RATIOS: {ratios}", flush=True)
    return {
        "arm_name": arm_name,
        "params": n_params,
        "is_luna": is_luna,
        "ratios": ratios,
        "conditions": cond_results,
    }


def _assert_matched_luna_random(pretrained: LUNAEGNeoBERT, rand_ref: LUNAEGNeoBERT) -> Dict[str, Any]:
    p_cnt = sum(p.numel() for p in pretrained.parameters())
    r_cnt = sum(p.numel() for p in rand_ref.parameters())
    assert p_cnt == r_cnt == 5_717_194, f"param mismatch: pre={p_cnt}, rand={r_cnt}"
    assert rand_ref.unify.use_spatial_bias and rand_ref.channel_decoder.use_spatial_bias
    assert torch.allclose(rand_ref.unify.spatial_log_beta, torch.full((rand_ref.unify.num_heads,), 4.0))
    assert torch.allclose(
        rand_ref.channel_decoder.spatial_log_beta,
        torch.full((rand_ref.channel_decoder.num_heads,), 4.0),
    )
    assert torch.allclose(rand_ref.latent_in_norm.weight, torch.ones_like(rand_ref.latent_in_norm.weight))
    assert torch.allclose(rand_ref.decode_norm.weight, torch.ones_like(rand_ref.decode_norm.weight))
    max_diff_stem = float(
        (pretrained.stem.proj.weight - rand_ref.stem.proj.weight).abs().max().item()
        if hasattr(pretrained.stem, "proj")
        else sum(
            float((pa - pb).abs().max().item())
            for (_, pa), (_, pb) in zip(pretrained.named_parameters(), rand_ref.named_parameters())
        )
    )
    assert max_diff_stem > 0.0, "random reference unexpectedly shares pretrained weights"
    return {
        "param_count_match": p_cnt,
        "use_spatial_bias": True,
        "spatial_log_beta_init": 4.0,
        "latent_in_norm_ones": True,
        "decode_norm_ones": True,
        "weights_distinct_from_pretrained": True,
    }


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# C1_LUNA Spatial Sanity Check Report (400-step Stage 1A Repair Verification)",
        "",
        f"- **Device / Threads**: CPU only (`torch.set_num_threads(2)`, zero interference with Stage 1B or MPS `run1`).",
        f"- **Windows**: `{payload['n_windows']}` real EEGMMIDB windows (`{payload['n_channels']}` channels × `{payload['n_patches']}` patches = 4.0 s @ 256 Hz, real 3D 10-20 coords, seed `{payload['seed']}`).",
        f"- **Matched Random Verification (`C1_LUNA_matched_random`)**: `{json.dumps(payload['c1_matched_random_check'])}`",
        "",
        "## 1. Position-Contribution Ratios (Headline Diagnostics)",
        "",
        "| Arm | Params | $V_C(\\text{normal})$ | $V_C(\\text{zero})$ | $R_{\\mathrm{pos}}$ | $R_{\\mathrm{bcast}}$ | $R_{\\mathrm{dyn}}$ | $R_{\\mathrm{uniform\\_coord}}$ | $V_T(0)/V_T(x)$ | `grad_eeg` | `grad_xyz` | `eeg/xyz` | `self/other` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, a in payload["arms"].items():
        r = a["ratios"]
        cn = a["conditions"]["normal"]
        cz = a["conditions"]["zero_eeg"]
        jac = cn["jacobian"]
        sc = cn["single_ch_perturbation"]
        lines.append(
            f"| `{arm_name}` | {a['params']:,} | {cn['channel_wise_variance']:.4f} | {cz['channel_wise_variance']:.4f} | "
            f"**{r['R_pos']:.4f}** | **{r['R_bcast']:.4f}** | **{r['R_dyn']:.4f}** | {r['R_uniform_coord']:.4f} | "
            f"{r['V_T_zero_ratio']:.4f} | {jac['grad_eeg_rms']:.4f} | {jac['grad_xyz_rms']:.4f} | "
            f"{jac['grad_eeg_to_xyz_ratio']:.2f}× | {sc['single_ch_self_to_other_ratio']:.2f}× |"
        )

    lines.extend(["", "## 2. Counterfactual Condition Breakdown", ""])
    for arm_name, a in payload["arms"].items():
        lines.extend([
            f"### `{arm_name}`",
            "",
            "| Condition | $V_C$ | $V_C^{\\text{dyn}}$ | $V_T$ | Global Rank | Pair Cos | L2 vs Norm | Rel L2 | Cos vs Norm | Equiv Max Abs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for cname, c in a["conditions"].items():
            eq = f"{c['equivariance_max_abs']:.2e}" if "equivariance_max_abs" in c else "—"
            lines.append(
                f"| `{cname}` | {c['channel_wise_variance']:.5f} | {c['dynamic_channel_variance']:.5f} | "
                f"{c['temporal_variance']:.5f} | {c['global_repr_eff_rank']:.2f} | {c['mean_pairwise_cosine']:.4f} | "
                f"{c['emb_l2_vs_normal']:.4f} | {c['emb_rel_l2_vs_normal']:.4f} | {c['emb_cos_vs_normal']:.4f} | {eq} |"
            )
        lines.append("")

    lines.extend([
        "## 3. LUNA 16-Query Usage & Latent Diversity (`normal` / `zero_eeg` / `broadcast_eeg` / `uniform_coords`)",
        "",
        "| Arm | Condition | Query Mean Cos | Query Rank (/16) | Dec Eff Q (/16) | Norm Entropy | Min / Max Usage | Active (>1/32) | Unify Eff Ch | β Unify | β Decoder |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for arm_name, a in payload["arms"].items():
        if not a["is_luna"]:
            continue
        for cname in ("normal", "zero_eeg", "broadcast_eeg", "perm_eeg_only", "uniform_coords"):
            lq = a["conditions"][cname]["luna_queries"]
            lines.append(
                f"| `{arm_name}` | `{cname}` | {lq['latent_query_mean_cos']:.4f} | "
                f"{lq['latent_query_eff_rank_per_frame']:.2f} | {lq['decoder_query_eff_count']:.2f} | "
                f"{lq['decoder_query_entropy_norm']:.3f} | {lq['decoder_query_min']:.4f} / {lq['decoder_query_max']:.4f} | "
                f"{lq['decoder_active_queries_gt_half_unif']}/16 | {lq['unify_attn_eff_channels']:.2f} | "
                f"`{lq['beta_unify']}` | `{lq['beta_decoder']}` |"
            )
    lines.extend(["", "### Full 16-Query Usage Vectors (`normal`)", ""])
    for arm_name, a in payload["arms"].items():
        if not a["is_luna"]:
            continue
        u = a["conditions"]["normal"]["luna_queries"]["decoder_query_usage"]
        lines.append(f"- `{arm_name}`: `{u}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1-l1-dir", type=Path, required=True)
    parser.add_argument("--a0-l1-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(2)
    c1_stu, _, _ = load_l1_trunk(args.c1_l1_dir, component="student", device="cpu")
    c1_ema, _, _ = load_l1_trunk(args.c1_l1_dir, component="teacher_ema", device="cpu")
    a0_stu, _, _ = load_l1_trunk(args.a0_l1_dir, component="student", device="cpu")
    c1_rnd = make_random_init_reference(c1_stu, seed=42)
    a0_rnd = make_random_init_reference(a0_stu, seed=42)

    matched_check = _assert_matched_luna_random(c1_stu, c1_rnd)
    print(f"[sanity] matched_random_check={matched_check}", flush=True)

    patches, coords, valid, ch_names = _prepare_real_batch(c1_stu, n_windows=args.n_windows)
    conditions, perm, cz_idx = _build_conditions(patches, coords, valid, seed=DIAG_SEED)
    print(
        f"[sanity] prepared real EEG batch shape={tuple(patches.shape)} valid_ch={int(valid[0,0].sum())} "
        f"cz_ref={ch_names[cz_idx]} (idx={cz_idx})",
        flush=True,
    )

    arms_out = {}
    for arm_name, mod in [
        ("C1_LUNA_400step_student", c1_stu),
        ("C1_LUNA_400step_ema", c1_ema),
        ("C1_LUNA_matched_random", c1_rnd),
        ("A0_TS_400step_student", a0_stu),
        ("A0_TS_matched_random", a0_rnd),
    ]:
        arms_out[arm_name] = _evaluate_arm(arm_name, mod, conditions, perm, cz_idx)

    payload = {
        "schema": "neobrainbert-5m-c1-spatial-sanity/1",
        "seed": DIAG_SEED,
        "n_windows": int(patches.shape[0]),
        "n_patches": int(patches.shape[1]),
        "n_channels": int(patches.shape[2]),
        "cz_ref_channel": ch_names[cz_idx],
        "c1_matched_random_check": matched_check,
        "arms": arms_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"[sanity] saved {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
