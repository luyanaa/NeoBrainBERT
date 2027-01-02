#!/usr/bin/env python3
"""Context-grouped JEPA loss & empirical reachability diagnostic for v0.3 scout arms.

Directly answers whether A2_CNX's loss difference vs A0_TS / A1_CONV / A3_CNXH stems
from the 15.98% statically unreachable target tokens induced by channel-consistent
span masking on pure local (c/x + s) stacks, or from reachable local prediction.

Panels (deterministic CPU masks, BASE_SEED=20261225):
  - J1_span1_30      (span=1, ratio=0.30, channel_consistent=True)
  - J2_span1_60      (span=1, ratio=0.60, channel_consistent=True)
  - J3_channel_30    (channel masking, ratio=0.30)
  - J4_block6        (contiguous 6-patch full-channel block)
  - M_train_span345  (training geometry: span=(3,4,5), ratio=0.50, channel_consistent=True)

Grouping dimensions per predictor depth d in depths (3, 7, 12):
  1. Static reachability: reachable vs unreachable (exact scout_context.py definition).
  2. Nearest visible same-channel temporal distance: dist=1, dist=2, dist=3, dist>=4, dist=inf (plus dist>=3).
  3. Mask type / panel (target count & fraction).
  4. Predictor tap depth (3, 7, 12 + macro mean).

Empirical verification (--empirical-batches, fp32 eval):
  - Visible-key input perturbation sensitivity: ||h_d(x + eps*noise*keys) - h_d(x)||_2 / eps
  - Exact autograd Jacobian check on statically unreachable targets:
    max |d (sum h_d[unreachable]^2) / d x[visible_keys]|
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.masking import EEGMasker
from neobert.eeg.pipeline import EEGDataConfig, build_val_loader
from scripts.ablation_5m.eval_fixed_jepa import (
    BASE_SEED,
    _build_components,
    _forward_trunk,
    _make_panel_mask,
    _resolve_device,
)

PANELS: Tuple[str, ...] = ("J1", "J2", "J3", "J4", "M_train_span345")
DIST_BUCKETS: Tuple[str, ...] = ("dist_1", "dist_2", "dist_3", "dist_ge4", "dist_ge3", "dist_inf")


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def make_diag_mask(panel: str, valid_cpu: torch.Tensor, coords_cpu: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    if panel in ("J1", "J2", "J3", "J4"):
        return _make_panel_mask(panel, valid_cpu, coords_cpu, gen)
    if panel == "M_train_span345":
        masker = EEGMasker(
            span_choices=(3, 4, 5),
            span_prob=1.0,
            channel_prob=0.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
            channel_consistent=True,
        )
        return masker(valid_cpu, ratio=0.50, channel_ratio=0.0, generator=gen, coords=coords_cpu) & valid_cpu
    raise ValueError(f"unknown panel {panel!r}")


def compute_static_reach_and_dist(
    valid: torch.Tensor,
    mask: torch.Tensor,
    layer_types: Sequence[str],
    *,
    kernel_size: int = 7,
    depths: Sequence[int] = (3, 7, 12),
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
    """Return (reach_by_depth, temporal_dist) matching scout_context.py exactly.

    - ``reach_by_depth[d]``: bool ``(B, T, C)`` indicating whether position ``(b,t,c)``
      can reach at least one visible key (``valid & ~mask``) through layers up to tap ``d``.
    - ``temporal_dist``: long ``(B, T, C)`` with minimum ``|t - t'|`` to a visible key
      in the same channel, or ``-1`` if no visible key exists in that channel (``dist_inf``).
    """
    valid = valid.bool()
    mask = (mask.bool()) & valid
    keys = valid & ~mask
    bsz, times, chans = valid.shape
    radius = int(kernel_size) // 2
    types = [str(x).strip().lower() for x in layer_types]

    # Precompute 3 adjacency reach masks over (B, T, C).
    has_s = (keys.sum(dim=2, keepdim=True) > 0).expand_as(keys)
    has_t = (keys.sum(dim=1, keepdim=True) > 0).expand_as(keys)
    if keys.numel() and radius > 0:
        padded = F.pad(keys.to(torch.int32), (0, 0, radius + 1, radius))
        prefix = padded.cumsum(dim=1)
        width = 2 * radius + 1
        has_c = (prefix[:, width:] - prefix[:, :-width]) > 0
    else:
        has_c = keys

    per_layer_reach = torch.zeros((len(types), bsz, times, chans), dtype=torch.bool, device=valid.device)
    cum = torch.zeros_like(keys)
    for i, lt in enumerate(types):
        if lt in ("c", "x"):
            cum = cum | has_c
        elif lt == "t":
            cum = cum | has_t
        elif lt == "s":
            cum = cum | has_s
        else:
            raise ValueError(f"unsupported layer type {lt!r}")
        per_layer_reach[i] = cum

    reach_by_depth: Dict[int, torch.Tensor] = {}
    n_layers = len(types)
    for d in depths:
        idx = d if d < n_layers else (n_layers - 1)
        reach_by_depth[int(d)] = per_layer_reach[idx]

    # Nearest visible same-channel temporal distance (-1 encodes inf / no visible key in channel).
    t_idx = torch.arange(times, device=valid.device)
    diff = (t_idx[:, None] - t_idx[None, :]).abs()  # (T, T)
    # keys: (B, T, C) -> (B, C, 1, T)
    inf_val = times + 1
    key_mask = keys.permute(0, 2, 1).unsqueeze(2)  # (B, C, 1, T)
    dmat = torch.where(key_mask, diff.view(1, 1, times, times), torch.full((1, 1, times, times), inf_val, device=valid.device))
    min_d = dmat.min(dim=-1).values.permute(0, 2, 1)  # (B, T, C)
    min_d = torch.where(min_d >= inf_val, torch.full_like(min_d, -1), min_d)
    return reach_by_depth, min_d


class _OnlineGroupStats:
    """Exact streaming accumulator for Smooth L1, cosine, and cross-target variance."""

    def __init__(self, hidden_size: int) -> None:
        self.h = int(hidden_size)
        self.n = 0
        self.l1_sum = 0.0
        self.cos_sum = 0.0
        self.p_sum = torch.zeros(self.h, dtype=torch.float64)
        self.p_sq = 0.0
        self.t_sum = torch.zeros(self.h, dtype=torch.float64)
        self.t_sq = 0.0

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        if pred.numel() == 0:
            return
        pf = pred.detach().float()
        tf = target.detach().float()
        cnt = int(pf.shape[0])
        self.n += cnt
        self.l1_sum += float(F.smooth_l1_loss(pf, tf, reduction="mean").item()) * cnt
        self.cos_sum += float(F.cosine_similarity(pf, tf, dim=-1).sum().item())
        p64 = pf.double().cpu()
        t64 = tf.double().cpu()
        self.p_sum += p64.sum(dim=0)
        self.p_sq += float((p64 * p64).sum().item())
        self.t_sum += t64.sum(dim=0)
        self.t_sq += float((t64 * t64).sum().item())

    def finalize(self, total_n: int) -> Dict[str, Any]:
        if self.n == 0:
            return {
                "count": 0,
                "frac": 0.0,
                "smooth_l1": None,
                "cosine": None,
                "pred_var": None,
                "target_var": None,
                "pred_to_target_var_ratio": None,
            }
        denom = float(self.n * self.h)
        p_mean = self.p_sum / float(self.n)
        t_mean = self.t_sum / float(self.n)
        p_var = max(0.0, float((self.p_sq - float((p_mean * p_mean).sum().item()) * self.n) / max(denom, 1.0)))
        t_var = max(0.0, float((self.t_sq - float((t_mean * t_mean).sum().item()) * self.n) / max(denom, 1.0)))
        return {
            "count": int(self.n),
            "frac": float(self.n / max(total_n, 1)),
            "smooth_l1": float(self.l1_sum / float(self.n)),
            "cosine": float(self.cos_sum / float(self.n)),
            "pred_var": p_var,
            "target_var": t_var,
            "pred_to_target_var_ratio": None if t_var <= 1e-12 else float(p_var / t_var),
        }


def _bucket_masks(dist_flat: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {
        "dist_1": dist_flat == 1,
        "dist_2": dist_flat == 2,
        "dist_3": dist_flat == 3,
        "dist_ge4": dist_flat >= 4,
        "dist_ge3": dist_flat >= 3,
        "dist_inf": dist_flat < 0,
    }


def evaluate_empirical_reachability(
    student: torch.nn.Module,
    batches: Sequence[Mapping[str, Any]],
    *,
    layer_types: Sequence[str],
    kernel_size: int = 7,
    depths: Sequence[int] = (3, 7, 12),
    panels: Sequence[str] = ("M_train_span345", "J4"),
    eps: float = 1e-2,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
    seed: int = BASE_SEED + 777,
) -> Dict[str, Any]:
    """Verify static reachability via visible-context perturbation and exact autograd."""
    student_eval = copy.deepcopy(student).to(device=device, dtype=dtype).eval()
    # Use dense stem if needed? No, leave architecture intact; sparse_stem only skips masked tokens.
    out: Dict[str, Any] = {"eps": float(eps), "dtype": str(dtype), "device": str(device), "panels": {}}

    for p_idx, panel in enumerate(panels):
        gen_mask = torch.Generator(device="cpu").manual_seed(seed + p_idx * 100)
        gen_noise = torch.Generator(device="cpu").manual_seed(seed + p_idx * 100 + 50)
        per_depth_reach_vals: Dict[str, List[float]] = {str(d): [] for d in depths}
        per_depth_unreach_vals: Dict[str, List[float]] = {str(d): [] for d in depths}
        per_depth_grad_max: Dict[str, Optional[float]] = {str(d): None for d in depths}

        for b_idx, batch in enumerate(batches):
            patches_cpu = batch["patches"].to(dtype)
            coords_cpu = batch["coords"].to(dtype)
            valid_cpu = batch["valid"].bool()
            bsz, times, chans, plen = patches_cpu.shape
            grid = (times, chans)
            mask_cpu = make_diag_mask(panel, valid_cpu, coords_cpu, gen_mask)
            keys_cpu = valid_cpu & ~mask_cpu
            if not mask_cpu.any() or not keys_cpu.any():
                continue

            reach_by_d, _ = compute_static_reach_and_dist(
                valid_cpu, mask_cpu, layer_types, kernel_size=kernel_size, depths=depths
            )
            noise_cpu = torch.randn(patches_cpu.shape, generator=gen_noise, dtype=torch.float32).to(dtype)
            noise_cpu = noise_cpu * keys_cpu.unsqueeze(-1).to(dtype)

            patches = patches_cpu.to(device)
            patches_pert = (patches_cpu + float(eps) * noise_cpu).to(device)
            coords = coords_cpu.to(device)
            valid = valid_cpu.to(device)
            mask = mask_cpu.to(device)
            keys_dev = keys_cpu.to(device)

            with torch.no_grad():
                h_base = student_eval(patches, coords, mask=mask, valid=valid, grid=grid)
                h_pert = student_eval(patches_pert, coords, mask=mask, valid=valid, grid=grid)

            mask_flat = mask_cpu.reshape(-1)
            for d in depths:
                diff = (h_pert[d] - h_base[d]).reshape(-1, h_base[d].shape[-1]).detach().cpu()
                sens = (diff.norm(dim=-1) / float(eps))
                rmask = reach_by_d[int(d)].reshape(-1)
                r_sel = mask_flat & rmask
                u_sel = mask_flat & ~rmask
                if r_sel.any():
                    per_depth_reach_vals[str(d)].extend(sens[r_sel].tolist())
                if u_sel.any():
                    per_depth_unreach_vals[str(d)].extend(sens[u_sel].tolist())

            # Exact autograd check on batch 0 for every depth that has statically unreachable targets.
            if b_idx == 0:
                for d in depths:
                    u_sel = (mask_cpu & ~reach_by_d[int(d)]).reshape(-1)
                    if not u_sel.any():
                        continue
                    patches_g = patches_cpu.clone().to(device).requires_grad_(True)
                    h_g = student_eval(patches_g, coords, mask=mask, valid=valid, grid=grid)
                    u_dev = u_sel.to(device)
                    target_states = h_g[d].reshape(-1, h_g[d].shape[-1])[u_dev]
                    obj = (target_states * target_states).sum()
                    obj.backward()
                    assert patches_g.grad is not None
                    g_vis = patches_g.grad.reshape(-1, plen)[keys_dev.reshape(-1)]
                    g_max = float(g_vis.abs().max().item()) if g_vis.numel() else 0.0
                    per_depth_grad_max[str(d)] = g_max

        def _stats(vals: List[float]) -> Dict[str, Any]:
            if not vals:
                return {"n": 0, "mean": None, "median": None, "max": None, "frac_gt_1e-6": None}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "n": int(arr.size),
                "mean": float(arr.mean()),
                "median": float(np.median(arr)),
                "max": float(arr.max()),
                "frac_gt_1e-6": float((arr > 1e-6).mean()),
            }

        out["panels"][panel] = {
            "depths": {
                str(d): {
                    "reachable_perturbation": _stats(per_depth_reach_vals[str(d)]),
                    "unreachable_perturbation": _stats(per_depth_unreach_vals[str(d)]),
                    "unreachable_max_abs_grad_on_visible_keys": per_depth_grad_max[str(d)],
                }
                for d in depths
            }
        }
    return out


def evaluate_context_reachability(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    predictors: torch.nn.ModuleList,
    batches: Sequence[Mapping[str, Any]],
    *,
    layer_types: Sequence[str],
    kernel_size: int = 7,
    depths: Sequence[int] = (3, 7, 12),
    hidden_size: int,
    panels: Sequence[str] = PANELS,
    device: torch.device = torch.device("cpu"),
    use_bf16: bool = False,
    empirical_batches: int = 4,
    empirical_eps: float = 1e-2,
) -> Dict[str, Any]:
    """Run full context-grouped JEPA evaluation plus empirical reachability verification."""
    student.eval().to(device)
    teacher.eval().to(device)
    predictors.eval().to(device)

    panel_results: Dict[str, Any] = {}
    with torch.inference_mode():
        for p_idx, panel in enumerate(panels):
            gen = torch.Generator(device="cpu").manual_seed(BASE_SEED + p_idx)
            by_depth = {
                str(d): {
                    "all": _OnlineGroupStats(hidden_size),
                    "reachable": _OnlineGroupStats(hidden_size),
                    "unreachable": _OnlineGroupStats(hidden_size),
                    **{bk: _OnlineGroupStats(hidden_size) for bk in DIST_BUCKETS},
                }
                for d in depths
            }
            valid_total = 0
            masked_total = 0

            for batch in batches:
                patches_cpu = batch["patches"]
                coords_cpu = batch["coords"]
                valid_cpu = batch["valid"].bool()
                grid = (patches_cpu.shape[1], patches_cpu.shape[2])
                if int(valid_cpu.sum().item()) == 0:
                    continue
                mask_cpu = make_diag_mask(panel, valid_cpu, coords_cpu, gen)
                if int(mask_cpu.sum().item()) == 0:
                    continue
                valid_total += int(valid_cpu.sum().item())
                masked_total += int(mask_cpu.sum().item())

                reach_by_d, dist_map = compute_static_reach_and_dist(
                    valid_cpu, mask_cpu, layer_types, kernel_size=kernel_size, depths=depths
                )
                patches = patches_cpu.to(device)
                coords = coords_cpu.to(device)
                valid = valid_cpu.to(device)
                mask = mask_cpu.to(device)
                mask_flat_cpu = mask_cpu.reshape(-1)
                mask_flat_dev = mask.reshape(-1)
                dist_flat = dist_map.reshape(-1)[mask_flat_cpu]
                dbuckets = _bucket_masks(dist_flat)

                t_states = _forward_trunk(
                    teacher, patches, coords, mask=None, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
                )
                s_states = _forward_trunk(
                    student, patches, coords, mask=mask, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
                )

                for p_i, d in enumerate(depths):
                    ds = str(d)
                    t_flat = t_states[d].reshape(-1, hidden_size)[mask_flat_dev]
                    s_flat = s_states[d].reshape(-1, hidden_size)[mask_flat_dev]
                    tgt = F.layer_norm(t_flat.float(), (hidden_size,))
                    pred = predictors[p_i](s_flat.float()).float()
                    rm = reach_by_d[int(d)].reshape(-1)[mask_flat_cpu]
                    um = ~rm
                    grp = by_depth[ds]
                    grp["all"].update(pred, tgt)
                    if rm.any():
                        grp["reachable"].update(pred[rm.to(device)], tgt[rm.to(device)])
                    if um.any():
                        grp["unreachable"].update(pred[um.to(device)], tgt[um.to(device)])
                    for bk, bmask in dbuckets.items():
                        if bmask.any():
                            b_dev = bmask.to(device)
                            grp[bk].update(pred[b_dev], tgt[b_dev])

            depth_final: Dict[str, Any] = {}
            for d in depths:
                ds = str(d)
                tot_n = by_depth[ds]["all"].n
                depth_final[ds] = {k: v.finalize(tot_n) for k, v in by_depth[ds].items()}

            def _macro(group_key: str, metric_key: str) -> Optional[float]:
                vals = [depth_final[str(d)][group_key][metric_key] for d in depths]
                vals = [v for v in vals if v is not None]
                return float(np.mean(vals)) if vals else None

            panel_results[panel] = {
                "valid_tokens": valid_total,
                "masked_tokens": masked_total,
                "masked_fraction": float(masked_total / max(valid_total, 1)),
                "macro_all_smooth_l1": _macro("all", "smooth_l1"),
                "macro_reachable_smooth_l1": _macro("reachable", "smooth_l1"),
                "macro_unreachable_smooth_l1": _macro("unreachable", "smooth_l1"),
                "depths": depth_final,
            }

    empirical = None
    if empirical_batches > 0 and batches:
        emp_panels = tuple(p for p in ("M_train_span345", "J4") if p in panels) or (panels[0],)
        empirical = evaluate_empirical_reachability(
            student,
            batches[: int(empirical_batches)],
            layer_types=layer_types,
            kernel_size=kernel_size,
            depths=depths,
            panels=emp_panels,
            eps=empirical_eps,
            device=device,
        )

    return {
        "layer_types": list(layer_types),
        "kernel_size": int(kernel_size),
        "depths": [int(d) for d in depths],
        "panels": panel_results,
        "empirical_verification": empirical,
    }


def _parse_bundles(raw: str) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, sep, path_s = item.partition("=")
        if not sep or not path_s.strip():
            raise ValueError(f"expected name=bundle_dir, got {item!r}")
        out.append((name.strip(), Path(path_s.strip())))
    return out


def _fmt(v: Optional[float], nd: int = 4) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def _render_md(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Context-Grouped JEPA & Empirical Reachability Diagnostic",
        "",
        f"> Generated: `{payload['generated_utc']}` | Device: `{payload['device']}` | Batches: `{payload['batches_evaluated']}`",
        "",
        "## 1. `M_train_span345` — Static Reachability Breakdown (Macro & Per-Depth)",
        "",
        "| Arm | Layout | Depth | All L1 | Reach% | Reach L1 | Reach cos | Reach VarRatio | Unreach% | Unreach L1 | Unreach cos | Unreach VarRatio |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in payload["arms"].items():
        layout = "".join(res["layer_types"])
        pr = res["panels"].get("M_train_span345")
        if not pr:
            continue
        for ds in [str(d) for d in res["depths"]]:
            dd = pr["depths"][ds]
            a, r, u = dd["all"], dd["reachable"], dd["unreachable"]
            lines.append(
                f"| `{name}` | `{layout}` | `{ds}` | {_fmt(a['smooth_l1'])} | "
                f"{r['frac']*100:.1f}% | {_fmt(r['smooth_l1'])} | {_fmt(r['cosine'], 3)} | {_fmt(r['pred_to_target_var_ratio'], 3)} | "
                f"{u['frac']*100:.1f}% | {_fmt(u['smooth_l1'])} | {_fmt(u['cosine'], 3)} | {_fmt(u['pred_to_target_var_ratio'], 3)} |"
            )

    lines += [
        "",
        "## 2. Temporal Distance to Nearest Visible Context Token (`M_train_span345`, Depth `12`)",
        "",
        "| Arm | `dist=1` (frac / L1 / cos) | `dist=2` (frac / L1 / cos) | `dist>=3` (frac / L1 / cos) | `dist=inf` (frac / L1 / cos) |",
        "|---|---|---|---|---|",
    ]
    for name, res in payload["arms"].items():
        pr = res["panels"].get("M_train_span345")
        if not pr:
            continue
        dd = pr["depths"][str(res["depths"][-1])]
        cols = []
        for bk in ("dist_1", "dist_2", "dist_ge3", "dist_inf"):
            g = dd[bk]
            if g["count"] == 0:
                cols.append("0.0% / — / —")
            else:
                cols.append(f"{g['frac']*100:.1f}% / {_fmt(g['smooth_l1'])} / {_fmt(g['cosine'], 3)}")
        lines.append(f"| `{name}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## 3. Panel / Mask Geometry Summary (Macro Smooth L1 across Depths)",
        "",
        "| Arm | " + " | ".join(f"`{p}`" for p in PANELS) + " |",
        "|---|" + "|".join("---:" for _ in PANELS) + "|",
    ]
    for name, res in payload["arms"].items():
        vals = [_fmt(res["panels"].get(p, {}).get("macro_all_smooth_l1")) for p in PANELS]
        lines.append(f"| `{name}` | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 4. Empirical Reachability Verification (`M_train_span345`, `fp32`)",
        "",
        "> Note: `Unreach max |grad|` is the exact autograd zero-leakage check; `fp32` forward perturbation may show tiny SIMD/Conv1d non-associativity noise (`~1e-6..1e-3`).",
        "",
        "| Arm | Depth | Reach pert mean | Reach `>1e-6` | Unreach pert max | Unreach `>1e-6` | Unreach max `|grad|` on vis keys |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in payload["arms"].items():
        emp = (res.get("empirical_verification") or {}).get("panels", {}).get("M_train_span345", {}).get("depths", {})
        for ds in [str(d) for d in res["depths"]]:
            if ds not in emp:
                continue
            rp = emp[ds]["reachable_perturbation"]
            up = emp[ds]["unreachable_perturbation"]
            gm = emp[ds]["unreachable_max_abs_grad_on_visible_keys"]
            lines.append(
                f"| `{name}` | `{ds}` | {_fmt(rp['mean'], 5)} | {_fmt(rp['frac_gt_1e-6'], 3)} | "
                f"{_fmt(up['max'], 8)} | {_fmt(up['frac_gt_1e-6'], 3)} | {_fmt(gm, 8)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=str, required=True, help="Comma-separated name=l1_bundle_dir,...")
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=0, help="0 = full validation loader")
    parser.add_argument("--empirical-batches", type=int, default=4)
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args(argv)

    bundles = _parse_bundles(args.bundles)
    dev = _resolve_device(args.device)
    use_bf16 = (dev.type in ("musa", "cuda")) and (not args.no_bf16)

    # Load deterministic validation batches identically to eval_fixed_jepa.py.
    first_tcfg = yaml.safe_load((bundles[0][1] / "training_config.yaml").read_text(encoding="utf-8"))
    dcfg_raw = dict(first_tcfg["data"])
    dcfg_raw["corpus_dir"] = str(args.corpus_dir)
    dcfg_raw["val_batch_size"] = int(args.batch_size)
    dcfg_raw["num_workers"] = int(args.num_workers)
    dcfg_raw["verify_manifest"] = False
    dcfg_raw["augment"] = None
    dcfg_raw.pop("coord_jitter_std", None)
    dcfg_raw.pop("channel_dropout", None)
    dcfg_raw.pop("scale_jitter", None)
    dcfg_raw.pop("sign_flip_prob", None)
    dcfg = EEGDataConfig.from_mapping(dcfg_raw)
    loader = build_val_loader(dcfg, args.corpus_dir, world_size=1, rank=0, seed=BASE_SEED)
    if loader is None:
        raise RuntimeError(f"no validation split found in {args.corpus_dir}")
    batches: List[dict] = []
    for batch in loader:
        batches.append({
            "patches": batch.patches.cpu() if hasattr(batch, "patches") else batch["patches"].cpu(),
            "coords": batch.coords.cpu() if hasattr(batch, "coords") else batch["coords"].cpu(),
            "valid": batch.valid.cpu() if hasattr(batch, "valid") else batch["valid"].cpu(),
        })
        if args.max_batches > 0 and len(batches) >= args.max_batches:
            break
    print(f"[diag] loaded {len(batches)} validation batches on CPU (device={dev}, bf16={use_bf16})", flush=True)

    arms_out: Dict[str, Any] = {}
    for name, bdir in bundles:
        print(f"[diag] evaluating {name} ({bdir}) ...", flush=True)
        student, teacher, predictors, mcfg_raw, tcfg = _build_components(bdir)
        cfg = student.config
        depths = tuple(int(d) for d in tcfg["objective"]["depths"])
        ksize = int(mcfg_raw.get("temporal_conv_kernel", 7) or 7)
        arms_out[name] = evaluate_context_reachability(
            student,
            teacher,
            predictors,
            batches,
            layer_types=list(cfg.layer_types),
            kernel_size=ksize,
            depths=depths,
            hidden_size=int(cfg.hidden_size),
            device=dev,
            use_bf16=use_bf16,
            empirical_batches=args.empirical_batches,
        )
        m_pr = arms_out[name]["panels"]["M_train_span345"]
        print(
            f"[done] {name}: M_train all={_fmt(m_pr['macro_all_smooth_l1'])} "
            f"reach={_fmt(m_pr['macro_reachable_smooth_l1'])} "
            f"unreach={_fmt(m_pr['macro_unreachable_smooth_l1'])}",
            flush=True,
        )
        del student, teacher, predictors

    payload = {
        "schema": "neobrainbert-v0-3-context-reachability-diag/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(dev),
        "use_bf16": use_bf16,
        "batches_evaluated": len(batches),
        "panels": list(PANELS),
        "arms": arms_out,
    }
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    _write_json_atomic(out_json, payload)
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
