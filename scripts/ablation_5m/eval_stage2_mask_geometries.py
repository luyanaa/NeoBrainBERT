#!/usr/bin/env python3
"""Offline 4-mask-geometry & normalized S_JEPA evaluator for frozen Stage 2 L1 bundles.

Evaluates whether temporal CNN (A1_CONV) vs Transformer (A0_TS, B1_FULL, B2_PAR,
C1_LUNA) advantages stem from local temporal interpolation, long-range temporal
prediction, or spatial completion.

Mask Geometries (deterministic CPU seeds + SHA-256 digests):
  G1_orig_train      : Stage 2 training mask (span_choices=(3,4,5), channel_consistent, ratio=0.50)
  G2_local_time_block: Interior contiguous 2-patch (1.0s) time block, flanked on both sides
  G3_fullch_time_seg : Long contiguous full-channel time segment (max(4, min(T-2, ceil(0.5*T))))
  G4_elec_region     : Whole-electrode spatial region across all time steps (0.06 m radius,
                       clamped to [max(2, round(0.25*C_v)), C_v - 2] valid electrodes)

Normalized Skill Metrics (ZERO target leakage — references computed ONLY on vis = valid & ~mask):
  S_JEPA_mean    = 1 - L_pred / L_ref_mean
  S_JEPA_nearest = 1 - L_pred / L_ref_nearest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import yaml
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.heads import LatentPredictor  # noqa: E402
from neobert.eeg.masking import EEGMasker  # noqa: E402
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT  # noqa: E402
from neobert.eeg.pipeline import EEGDataConfig, build_val_loader  # noqa: E402
from scripts.ablation_5m.eval_fixed_jepa import (  # noqa: E402
    BASE_SEED,
    _build_components,
    _forward_trunk,
    _resolve_device,
)

GEOMETRY_NAMES = (
    "G1_orig_train",
    "G2_local_time_block",
    "G3_fullch_time_seg",
    "G4_elec_region",
    "G5_guarded_time_block",
)


def _make_geometry_masks(
    geom: str,
    valid_cpu: torch.Tensor,
    coords_cpu: torch.Tensor,
    gen: torch.Generator,
    *,
    spatial_radius: float = 0.06,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(input_mask, target_mask)`` boolean tensors (B, T, C) on CPU.

    For G1-G4 ``input_mask == target_mask``. For ``G5_guarded_time_block``,
    ``temporal_guard_gap=1`` keeps guard patches masked from the encoder and
    reference predictors while supervising strictly on ``target_mask``.
    """
    if geom == "G5_guarded_time_block":
        masker = EEGMasker(
            span_choices=(3, 4, 5),
            span_prob=1.0,
            channel_prob=0.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
            channel_consistent=True,
            temporal_guard_gap=1,
        )
        m = masker(valid_cpu, ratio=0.50, channel_ratio=0.0, generator=gen, coords=coords_cpu) & valid_cpu
        t_m = masker.last_jepa_mask if masker.last_jepa_mask is not None else m
        return m, (t_m & m)
    m = _make_geometry_mask(geom, valid_cpu, coords_cpu, gen, spatial_radius=spatial_radius)
    return m, m


def _make_geometry_mask(
    geom: str,
    valid_cpu: torch.Tensor,
    coords_cpu: torch.Tensor,
    gen: torch.Generator,
    *,
    spatial_radius: float = 0.06,
) -> torch.Tensor:
    """Deterministic boolean mask (B, T, C) on CPU; True = masked."""
    bsz, times, chans = valid_cpu.shape
    if geom == "G1_orig_train":
        masker = EEGMasker(
            span_choices=(3, 4, 5),
            span_prob=1.0,
            channel_prob=0.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
            channel_consistent=True,
        )
        return masker(valid_cpu, ratio=0.50, channel_ratio=0.0, generator=gen, coords=coords_cpu) & valid_cpu

    mask = torch.zeros_like(valid_cpu)
    if geom == "G2_local_time_block":
        block = min(2, max(1, times - 2))
        st_lo = 1 if times >= block + 2 else 0
        st_hi = max(st_lo, times - block - (1 if times >= block + 2 else 0))
        starts = torch.randint(st_lo, st_hi + 1, (bsz,), generator=gen).tolist()
        for b, st in enumerate(starts):
            mask[b, st : st + block, :] = valid_cpu[b, st : st + block, :]
            if not (valid_cpu[b] & ~mask[b]).any() and times > 1:
                mask[b, 0 if st > 0 else times - 1, :] = False
        return mask & valid_cpu

    if geom == "G3_fullch_time_seg":
        target_blk = max(4, min(times - 2, int(math.ceil(0.5 * times)))) if times >= 6 else max(1, times - 1)
        st_lo = 1 if times >= target_blk + 2 else 0
        st_hi = max(st_lo, times - target_blk - (1 if times >= target_blk + 2 else 0))
        starts = torch.randint(st_lo, st_hi + 1, (bsz,), generator=gen).tolist()
        for b, st in enumerate(starts):
            mask[b, st : st + target_blk, :] = valid_cpu[b, st : st + target_blk, :]
            if not (valid_cpu[b] & ~mask[b]).any() and times > 1:
                mask[b, 0 if st > 0 else times - 1, :] = False
        return mask & valid_cpu

    if geom == "G4_elec_region":
        for b in range(bsz):
            ch_valid = valid_cpu[b].any(dim=0)
            v_idx = torch.nonzero(ch_valid, as_tuple=False).squeeze(-1)
            nv = int(v_idx.numel())
            if nv <= 2:
                continue
            anchor_pos = int(torch.randint(0, nv, (1,), generator=gen).item())
            anchor = int(v_idx[anchor_pos].item())
            xyz = coords_cpu[b, 0, v_idx, :3].float()
            a_xyz = coords_cpu[b, 0, anchor, :3].float().unsqueeze(0)
            dists = torch.cdist(a_xyz, xyz).squeeze(0)
            order = torch.argsort(dists, stable=True)
            k_min = max(2, int(round(0.25 * nv)))
            k_max = max(1, nv - 2)
            k_min = min(k_min, k_max)
            in_rad = int((dists <= spatial_radius).sum().item())
            k = max(k_min, min(k_max, in_rad))
            chosen = v_idx[order[:k]]
            mask[b, :, chosen] = valid_cpu[b, :, chosen]
        return mask & valid_cpu

    raise ValueError(f"unknown mask geometry: {geom}")


def _compute_reference_predictions(
    y_tgt: torch.Tensor,
    valid_3d: torch.Tensor,
    mask_3d: torch.Tensor,
    coords_4d: torch.Tensor,
    target_mask_3d: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly visible-only reference predictions aligned with target_mask_flat.

    Inputs:
      y_tgt          : (B, T*C, H) normalized teacher states (float32)
      valid_3d       : (B, T, C) boolean
      mask_3d        : (B, T, C) boolean encoder visibility mask (True = masked incl. guard)
      coords_4d      : (B, T, C, 4) float32
      target_mask_3d : optional (B, T, C) boolean supervised target mask (defaults to mask_3d)
    Returns:
      (ref_mean, ref_nearest), each of shape (N_target, H).
    """
    bsz, times, chans = valid_3d.shape
    hid = y_tgt.shape[-1]
    y4 = y_tgt.reshape(bsz, times, chans, hid)
    vis_3d = valid_3d & (~mask_3d)
    mask_eff = valid_3d & (mask_3d if target_mask_3d is None else (target_mask_3d & mask_3d))

    # Zero out non-visible tokens defensively so masked targets can NEVER leak
    y4_vis = torch.where(vis_3d.unsqueeze(-1), y4, torch.zeros_like(y4))

    ref_mean_list: List[torch.Tensor] = []
    ref_near_list: List[torch.Tensor] = []
    for b in range(bsz):
        mb = mask_eff[b]
        vb = vis_3d[b]
        n_m = int(mb.sum().item())
        if n_m == 0:
            continue
        if not bool(vb.any().item()):
            z = torch.zeros((n_m, hid), device=y_tgt.device, dtype=y_tgt.dtype)
            ref_mean_list.append(z)
            ref_near_list.append(z)
            continue

        # Reference 1: per-sample mean of strictly visible valid tokens
        vis_vecs = y4_vis[b][vb]  # (N_vis, H)
        mean_vec = vis_vecs.mean(dim=0, keepdim=True).expand(n_m, hid)
        ref_mean_list.append(mean_vec)

        # Reference 2: nearest visible token in time on same channel c,
        # else nearest visible electrode c' at same time t (3D xyz),
        # else nearest visible token overall in (normalized t, xyz).
        m_coords = torch.nonzero(mb, as_tuple=False)  # (N_m, 2) -> (t, c)
        mt = m_coords[:, 0]
        mc = m_coords[:, 1]
        picks = torch.empty((n_m, hid), device=y_tgt.device, dtype=y_tgt.dtype)

        # Compute per-(t, c) best visible (t', c') using vectorized tie-breaking
        t_idx = torch.arange(times, device=y_tgt.device)
        dt_mat = (t_idx[:, None] - t_idx[None, :]).abs().float()  # (T, T)
        xyz = coords_4d[b, 0, :, :3].float()  # (C, 3)
        dc_mat = torch.cdist(xyz, xyz)  # (C, C)
        vis_all = torch.nonzero(vb, as_tuple=False)  # (N_vis, 2)
        vt_all = vis_all[:, 0]
        vc_all = vis_all[:, 1]

        for i in range(n_m):
            ti = int(mt[i].item())
            ci = int(mc[i].item())
            # Priority 1: nearest visible time step on same channel ci
            v_t = torch.nonzero(vb[:, ci], as_tuple=False).squeeze(-1)
            if v_t.numel() > 0:
                dists = dt_mat[ti, v_t]
                best_t = int(v_t[int(torch.argmin(dists).item())].item())
                picks[i] = y4_vis[b, best_t, ci]
                continue
            # Priority 2: nearest visible 3D electrode at same time step ti
            v_c = torch.nonzero(vb[ti, :], as_tuple=False).squeeze(-1)
            if v_c.numel() > 0:
                dists = dc_mat[ci, v_c]
                best_c = int(v_c[int(torch.argmin(dists).item())].item())
                picks[i] = y4_vis[b, ti, best_c]
                continue
            # Priority 3: nearest visible token overall
            dists = dt_mat[ti, vt_all] + dc_mat[ci, vc_all]
            bi = int(torch.argmin(dists).item())
            picks[i] = y4_vis[b, int(vt_all[bi].item()), int(vc_all[bi].item())]
        ref_near_list.append(picks)

    return torch.cat(ref_mean_list, dim=0), torch.cat(ref_near_list, dim=0)


def evaluate_geometries(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    predictors: torch.nn.ModuleList,
    batches: Sequence[dict],
    *,
    depths: Sequence[int],
    hidden_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    student.eval().to(device)
    teacher.eval().to(device)
    predictors.eval().to(device)

    gens = {
        name: torch.Generator(device="cpu").manual_seed(BASE_SEED + 100 + idx)
        for idx, name in enumerate(GEOMETRY_NAMES)
    }
    hashers = {name: hashlib.sha256() for name in GEOMETRY_NAMES}
    acc = {
        name: {
            "masked_tokens": 0,
            "valid_tokens": 0,
            "w_pred": 0.0,
            "w_ref_mean": 0.0,
            "w_ref_near": 0.0,
            "w_cos": 0.0,
            "w_rms": 0.0,
            "d_pred": {str(d): 0.0 for d in depths},
            "d_ref_mean": {str(d): 0.0 for d in depths},
            "d_ref_near": {str(d): 0.0 for d in depths},
        }
        for name in GEOMETRY_NAMES
    }

    with torch.inference_mode():
        for batch in batches:
            p_cpu = batch["patches"]
            c_cpu = batch["coords"]
            v_cpu = batch["valid"].bool()
            bsz, times, chans, _ = p_cpu.shape
            grid = (times, chans)
            n_valid = int(v_cpu.sum().item())
            if n_valid == 0:
                continue

            patches = p_cpu.to(device)
            coords = c_cpu.to(device)
            valid = v_cpu.to(device)
            valid_flat = valid.reshape(bsz, times * chans)

            te_states = _forward_trunk(
                teacher, patches, coords, mask=None, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
            )

            for name in GEOMETRY_NAMES:
                m_cpu, tm_cpu = _make_geometry_masks(name, v_cpu, c_cpu, gens[name])
                hashers[name].update(m_cpu.numpy().tobytes())
                if name == "G5_guarded_time_block":
                    hashers[name].update(tm_cpu.numpy().tobytes())
                n_masked = int((tm_cpu & v_cpu).sum().item())
                acc[name]["valid_tokens"] += n_valid
                if n_masked == 0:
                    continue
                mask = m_cpu.to(device)
                tgt_mask = tm_cpu.to(device)
                tgt_mask_flat = tgt_mask.reshape(bsz, times * chans) & valid_flat
                st_states = _forward_trunk(
                    student, patches, coords, mask=mask, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
                )
                b_pred = b_rm = b_rn = b_cos = b_rms = 0.0
                for d, pred_mod in zip(depths, predictors):
                    s_tap = st_states[d]
                    t_tap = te_states[d].float()
                    y_tgt_all = F.layer_norm(t_tap, (hidden_size,))
                    tgt_m = y_tgt_all[tgt_mask_flat]
                    pred = pred_mod(s_tap.float(), tgt_mask_flat)
                    ref_m, ref_n = _compute_reference_predictions(
                        y_tgt_all, valid, mask, coords, target_mask_3d=tgt_mask
                    )
                    l_pred = float(F.smooth_l1_loss(pred, tgt_m, reduction="mean").item())
                    l_rm = float(F.smooth_l1_loss(ref_m, tgt_m, reduction="mean").item())
                    l_rn = float(F.smooth_l1_loss(ref_n, tgt_m, reduction="mean").item())
                    cos = float(F.cosine_similarity(pred, tgt_m, dim=-1).mean().item())
                    rms = float(t_tap[tgt_mask_flat].pow(2).mean().sqrt().item())
                    ds = str(d)
                    acc[name]["d_pred"][ds] += l_pred * n_masked
                    acc[name]["d_ref_mean"][ds] += l_rm * n_masked
                    acc[name]["d_ref_near"][ds] += l_rn * n_masked
                    b_pred += l_pred
                    b_rm += l_rm
                    b_rn += l_rn
                    b_cos += cos
                    b_rms += rms
                nd = float(len(depths))
                acc[name]["masked_tokens"] += n_masked
                acc[name]["w_pred"] += (b_pred / nd) * n_masked
                acc[name]["w_ref_mean"] += (b_rm / nd) * n_masked
                acc[name]["w_ref_near"] += (b_rn / nd) * n_masked
                acc[name]["w_cos"] += (b_cos / nd) * n_masked
                acc[name]["w_rms"] += (b_rms / nd) * n_masked

    out_geoms = {}
    for name in GEOMETRY_NAMES:
        a = acc[name]
        mt = max(1, a["masked_tokens"])
        vt = max(1, a["valid_tokens"])
        lp = a["w_pred"] / mt
        lrm = a["w_ref_mean"] / mt
        lrn = a["w_ref_near"] / mt
        per_depth = {}
        for d in depths:
            ds = str(d)
            dp = a["d_pred"][ds] / mt
            drm = a["d_ref_mean"][ds] / mt
            drn = a["d_ref_near"][ds] / mt
            per_depth[ds] = {
                "smooth_l1": round(dp, 8),
                "ref_mean_smooth_l1": round(drm, 8),
                "ref_nearest_smooth_l1": round(drn, 8),
                "s_jepa_mean": round(1.0 - dp / max(drm, 1e-12), 6),
                "s_jepa_nearest": round(1.0 - dp / max(drn, 1e-12), 6),
            }
        out_geoms[name] = {
            "masked_tokens": a["masked_tokens"],
            "valid_tokens": a["valid_tokens"],
            "realized_mask_ratio": round(a["masked_tokens"] / vt, 6),
            "mask_sha256": hashers[name].hexdigest(),
            "smooth_l1": round(lp, 8),
            "ref_mean_smooth_l1": round(lrm, 8),
            "ref_nearest_smooth_l1": round(lrn, 8),
            "s_jepa_mean": round(1.0 - lp / max(lrm, 1e-12), 6),
            "s_jepa_nearest": round(1.0 - lp / max(lrn, 1e-12), 6),
            "cosine_similarity": round(a["w_cos"] / mt, 8),
            "target_rms": round(a["w_rms"] / mt, 8),
            "per_depth": per_depth,
        }
    return {
        "schema": "neobrainbert-5m-mask-geometries/1",
        "geometries": out_geoms,
    }


def _build_synthetic_arm(yaml_path: Path):
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    mcfg = dict(raw["model"])
    mtype = str(mcfg.pop("model_type", "neobert")).lower()
    # Disable MUSA-specific fused/native flags safely for CPU dry-run
    if "optimization" in mcfg:
        mcfg["optimization"] = {k: False for k in mcfg["optimization"]}
    cfg = EEGModelConfig(**mcfg)
    student = LUNAEGNeoBERT(cfg) if mtype == "luna" else EEGNeoBERT(cfg)
    teacher = LUNAEGNeoBERT(cfg) if mtype == "luna" else EEGNeoBERT(cfg)
    depths = tuple(int(d) for d in raw["objective"]["depths"])
    pred_size = int(raw["objective"]["predictor_size"])
    predictors = torch.nn.ModuleList(LatentPredictor(cfg.hidden_size, pred_size) for _ in depths)
    return student, teacher, predictors, depths, cfg.hidden_size


def _dry_run() -> int:
    print("[dry-run] testing 4 mask geometries + zero-leakage assertion on A0_TS, A1_CONV, C1_LUNA...", flush=True)
    torch.manual_seed(0)
    bsz, times, chans, pl = 2, 8, 16, 128
    patches = torch.randn(bsz, times, chans, pl)
    xyz = torch.randn(chans, 3)
    xyz = xyz / xyz.norm(dim=-1, keepdim=True) * 0.09
    coords = torch.zeros(bsz, times, chans, 4)
    coords[..., :3] = xyz[None, None, :, :]
    coords[..., 3] = (torch.arange(times).float() * 0.5)[None, :, None]
    valid = torch.ones(bsz, times, chans, dtype=torch.bool)
    valid[:, :, -1] = False  # 1 padded invalid channel to verify padding invariance
    batch = {"patches": patches, "coords": coords, "valid": valid}

    # Explicit ZERO-LEAKAGE check across all 5 geometries (incl. G5 guard tokens)
    for gi, geom in enumerate(GEOMETRY_NAMES):
        gen = torch.Generator(device="cpu").manual_seed(BASE_SEED + 100 + gi)
        m, tm = _make_geometry_masks(geom, valid, coords, gen)
        assert not (m & ~valid).any(), f"{geom}: masked an invalid token!"
        assert not (tm & ~m).any(), f"{geom}: target token not inside input mask!"
        assert (tm & valid).any(), f"{geom}: empty target mask!"
        assert (valid & ~m).any(), f"{geom}: no visible tokens left!"
        t_clean = torch.randn(bsz, times * chans, 192)
        t_corrupt = t_clean.clone()
        t_corrupt[m.reshape(bsz, times * chans)] += 1000.0
        rm1, rn1 = _compute_reference_predictions(t_clean, valid, m, coords, target_mask_3d=tm)
        rm2, rn2 = _compute_reference_predictions(t_corrupt, valid, m, coords, target_mask_3d=tm)
        d_rm = float((rm1 - rm2).abs().max().item())
        d_rn = float((rn1 - rn2).abs().max().item())
        assert d_rm == 0.0 and d_rn == 0.0, f"{geom}: LEAKAGE DETECTED d_rm={d_rm}, d_rn={d_rn}"
        print(
            f"  [leak-check] {geom:22s} in={(m & valid).sum().item()/valid.sum().item():.3f} "
            f"tgt={(tm & valid).sum().item()/valid.sum().item():.3f} max_diff_rm={d_rm} max_diff_rn={d_rn} PASS"
        )

    # End-to-end forward test on synthetic A0_TS, A1_CONV, C1_LUNA
    for arm_name, yfile in (
        ("A0_TS", "arm_a0_ts_baseline.yaml"),
        ("A1_CONV", "arm_a1_conv_t.yaml"),
        ("C1_LUNA", "arm_c1_luna_q16.yaml"),
    ):
        yp = REPO_ROOT / "conf" / "ablation_5m" / yfile
        st, te, pr, depths, hid = _build_synthetic_arm(yp)
        res = evaluate_geometries(st, te, pr, [batch], depths=depths, hidden_size=hid, device=torch.device("cpu"), use_bf16=False)
        sm = {g: res["geometries"][g]["s_jepa_mean"] for g in GEOMETRY_NAMES}
        print(f"  [arm] {arm_name:8s} depths={depths} S_JEPA_mean={sm} PASS")
    print("[dry-run] PASS", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--l1-dir", type=Path)
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "musa", "cpu"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if args.dry_run:
        return _dry_run()

    if not args.l1_dir or not args.corpus_dir or not args.output:
        parser.error("--l1-dir, --corpus-dir, and --output are required unless --dry-run is set")

    device = _resolve_device(args.device)
    use_bf16 = device.type == "musa"
    student, teacher, predictors, mcfg_raw, tcfg = _build_components(args.l1_dir)
    depths = tuple(int(d) for d in tcfg["objective"]["depths"])
    hidden_size = int(mcfg_raw["hidden_size"])

    data_dict = dict(tcfg["data"])
    data_dict["corpus_dir"] = str(args.corpus_dir)
    data_dict["val_batch_size"] = int(args.batch_size)
    data_dict["num_workers"] = int(args.num_workers)
    data_dict["verify_manifest"] = False
    data_dict["augment"] = None
    for k in ("coord_jitter_std", "channel_dropout", "scale_jitter", "sign_flip_prob"):
        data_dict.pop(k, None)
    data_cfg = EEGDataConfig.from_mapping(data_dict)
    val_loader = build_val_loader(data_cfg, args.corpus_dir, world_size=1, rank=0, seed=BASE_SEED)
    if val_loader is None:
        raise RuntimeError(f"no validation split found in {args.corpus_dir}")

    batches = []
    for idx, batch in enumerate(val_loader):
        batches.append(batch)
        if args.max_batches > 0 and idx + 1 >= args.max_batches:
            break

    result = evaluate_geometries(
        student, teacher, predictors, batches,
        depths=depths, hidden_size=hidden_size, device=device, use_bf16=use_bf16,
    )
    result.update({
        "l1_dir": str(args.l1_dir),
        "corpus_dir": str(args.corpus_dir),
        "device": str(device),
        "use_bf16": use_bf16,
        "model_type": str(mcfg_raw.get("model_type", "neobert")),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, args.output)
    print(f"[eval_stage2_mask_geometries] {args.l1_dir.name} saved {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
