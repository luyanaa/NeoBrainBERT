#!/usr/bin/env python3
"""Deterministic offline fixed-mask J1-J4 + Panel B health evaluator for L1 bundles.

Masks are generated on CPU with fixed seeds so every arm and learning rate is
evaluated on bit-identical validation mask patterns regardless of backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import yaml
from safetensors.torch import load_file
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.heads import LatentPredictor  # noqa: E402
from neobert.eeg.masking import EEGMasker  # noqa: E402
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT  # noqa: E402
from neobert.eeg.objectives import representation_diagnostics  # noqa: E402
from neobert.eeg.pipeline import EEGDataConfig, build_val_loader  # noqa: E402

BASE_SEED = 20261225
J4_BLOCK_PATCHES = 6  # 3.0 s contiguous block at 256 Hz / 128-sample patch


def _resolve_device(requested: str) -> torch.device:
    req = requested.lower()
    if req in ("auto", "musa"):
        try:
            import torch_musa  # noqa: F401

            if hasattr(torch, "musa") and torch.musa.is_available():
                return torch.device("musa:0")
        except Exception:
            if req == "musa":
                raise RuntimeError("requested --device musa, but torch_musa is unavailable")
    return torch.device("cpu")


def _build_components(l1_dir: Path) -> Tuple[torch.nn.Module, torch.nn.Module, torch.nn.ModuleList, dict, dict]:
    mcfg_raw = yaml.safe_load((l1_dir / "model_config.yaml").read_text(encoding="utf-8"))
    tcfg = yaml.safe_load((l1_dir / "training_config.yaml").read_text(encoding="utf-8"))
    mcfg = dict(mcfg_raw)
    model_type = str(mcfg.get("model_type", "neobert")).lower()
    if model_type == "neobert_scout":
        from neobert.eeg.scout_model import build_scout_trunk

        student = build_scout_trunk(mcfg)
        teacher = build_scout_trunk(mcfg)
        cfg = student.config
    elif model_type == "neobert_pilot":
        from neobert.eeg.pilot_model import build_pilot_trunk

        student, cfg = build_pilot_trunk(mcfg)
        teacher, _ = build_pilot_trunk(mcfg)
    else:
        mcfg.pop("model_type", None)
        cfg = EEGModelConfig(**mcfg)
        if model_type == "neobert":
            student = EEGNeoBERT(cfg)
            teacher = EEGNeoBERT(cfg)
        elif model_type == "luna":
            student = LUNAEGNeoBERT(cfg)
            teacher = LUNAEGNeoBERT(cfg)
        else:
            raise ValueError(f"unsupported model_type: {model_type}")

    obj_cfg = tcfg["objective"]
    depths = tuple(int(d) for d in obj_cfg["depths"])
    pred_size = int(obj_cfg["predictor_size"])
    predictors = torch.nn.ModuleList(
        LatentPredictor(cfg.hidden_size, pred_size) for _ in depths
    )

    for name, module, fname in (
        ("student", student, "student.safetensors"),
        ("teacher_ema", teacher, "teacher_ema.safetensors"),
        ("predictor", predictors, "predictor.safetensors"),
    ):
        state = load_file(str(l1_dir / fname), device="cpu")
        for key, tensor in state.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite tensor in {name}/{key}")
        module.load_state_dict(state, strict=True)
    return student, teacher, predictors, mcfg_raw, tcfg


def _make_panel_mask(panel_name: str, valid_cpu: torch.Tensor, coords_cpu: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Generate deterministic boolean mask (B, T, C) on CPU."""
    if panel_name == "J1":
        masker = EEGMasker(
            span_choices=(1,),
            span_prob=1.0,
            channel_prob=0.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
            channel_consistent=True,
            exact_coverage=True,
        )
        return masker(valid_cpu, ratio=0.30, channel_ratio=0.0, generator=gen, coords=coords_cpu)
    if panel_name == "J2":
        masker = EEGMasker(
            span_choices=(1,),
            span_prob=1.0,
            channel_prob=0.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
            channel_consistent=True,
            exact_coverage=True,
        )
        return masker(valid_cpu, ratio=0.60, channel_ratio=0.0, generator=gen, coords=coords_cpu)
    if panel_name == "J3":
        masker = EEGMasker(
            span_choices=(1,),
            span_prob=0.0,
            channel_prob=1.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
        )
        return masker(valid_cpu, ratio=0.0, channel_ratio=0.30, generator=gen, coords=coords_cpu)
    if panel_name == "J4":
        batch, times, channels = valid_cpu.shape
        mask = torch.zeros_like(valid_cpu)
        block = min(J4_BLOCK_PATCHES, max(1, times - 1))
        max_start = max(0, times - block)
        starts = torch.randint(0, max_start + 1, (batch,), generator=gen).tolist()
        for b, st in enumerate(starts):
            mask[b, st : st + block, :] = valid_cpu[b, st : st + block, :]
            # Keep at least one valid visible frame if possible
            if not (valid_cpu[b] & ~mask[b]).any() and times > 1:
                mask[b, 0 if st > 0 else times - 1, :] = False
        return mask & valid_cpu
    raise ValueError(f"unknown panel {panel_name}")


def _forward_trunk(
    module: torch.nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    *,
    mask: Optional[torch.Tensor],
    valid: torch.Tensor,
    grid: Tuple[int, int],
    depths: Sequence[int],
    use_bf16: bool,
):
    kwargs = {"output_layers": depths} if isinstance(module, LUNAEGNeoBERT) else {}
    with torch.autocast(device_type=patches.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        return module(patches, coords, mask=mask, valid=valid, grid=grid, **kwargs)


def _global_health_from_tokens(tokens: torch.Tensor, max_pair: int = 256) -> Tuple[float, float]:
    if tokens.shape[0] < 2:
        return 0.0, 0.0
    x = tokens.float()
    x_c = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(x_c)
    s_sum = sv.sum().clamp_min(1e-12)
    p = (sv / s_sum).clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * p.log()).sum()).item())

    if x.shape[0] > max_pair:
        stride = max(1, x.shape[0] // max_pair)
        sub = x[::stride][:max_pair]
    else:
        sub = x
    sub = F.normalize(sub, dim=-1)
    sim = sub @ sub.t()
    n = sim.shape[0]
    off_diag = sim.sum() - sim.diagonal().sum()
    mean_cos = float((off_diag / max(1, n * (n - 1))).item())
    return eff_rank, mean_cos


def evaluate_batches(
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

    panel_names = ("J1", "J2", "J3", "J4")
    gens = {
        name: torch.Generator(device="cpu").manual_seed(BASE_SEED + idx)
        for idx, name in enumerate(panel_names)
    }
    mask_hashers = {name: hashlib.sha256() for name in panel_names}
    panel_acc = {
        name: {
            "masked_tokens": 0,
            "valid_tokens": 0,
            "weighted_smooth_l1": 0.0,
            "weighted_cos": 0.0,
            "weighted_target_rms": 0.0,
            "depth_weighted_l1": {str(d): 0.0 for d in depths},
        }
        for name in panel_names
    }

    diag_keys = (
        "repr_std_mean",
        "repr_std_min",
        "repr_eff_rank",
        "online_target_cos",
        "teacher_std_mean",
        "teacher_std_min",
        "student_feature_norm",
        "teacher_feature_norm",
        "mean_pairwise_cosine",
        "temporal_centered_std",
        "temporal_variance",
        "channel_wise_variance",
    )
    diag_sums = {k: 0.0 for k in diag_keys}
    diag_count = 0
    all_finite = True
    sample_tokens: List[torch.Tensor] = []
    collected = 0
    max_collect = 4096

    with torch.inference_mode():
        for batch in batches:
            patches_cpu = batch["patches"]
            coords_cpu = batch["coords"]
            valid_cpu = batch["valid"].bool()
            bsz, times, chans, _ = patches_cpu.shape
            grid = (times, chans)
            n_valid = int(valid_cpu.sum().item())
            if n_valid == 0:
                continue

            patches = patches_cpu.to(device)
            coords = coords_cpu.to(device)
            valid = valid_cpu.to(device)
            valid_flat = valid.reshape(bsz, times * chans)

            # Unmasked teacher states serve all 4 panels + Panel B health
            te_states = _forward_trunk(
                teacher, patches, coords, mask=None, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
            )
            # Unmasked student states for Panel B health
            st_unmasked = _forward_trunk(
                student, patches, coords, mask=None, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
            )
            last_d = depths[-1]
            st_last = st_unmasked[last_d]
            te_last = te_states[last_d]
            if not (torch.isfinite(st_last).all() and torch.isfinite(te_last).all()):
                all_finite = False

            diag = representation_diagnostics(st_last, te_last, valid=valid_flat, grid=grid)
            for k in diag_keys:
                val = float(diag[k].item())
                if not torch.isfinite(torch.tensor(val)):
                    all_finite = False
                diag_sums[k] += val
            diag_count += 1

            if collected < max_collect:
                toks = st_last[valid_flat].detach().float().cpu()
                take = min(max_collect - collected, max(1, min(toks.shape[0], 128)))
                stride = max(1, toks.shape[0] // take)
                picked = toks[::stride][:take]
                sample_tokens.append(picked)
                collected += picked.shape[0]

            for name in panel_names:
                mask_cpu = _make_panel_mask(name, valid_cpu, coords_cpu, gens[name])
                mask_hashers[name].update(mask_cpu.numpy().tobytes())
                n_masked = int((mask_cpu & valid_cpu).sum().item())
                panel_acc[name]["valid_tokens"] += n_valid
                if n_masked == 0:
                    continue
                mask = mask_cpu.to(device)
                mask_flat = mask.reshape(bsz, times * chans) & valid_flat
                st_states = _forward_trunk(
                    student, patches, coords, mask=mask, valid=valid, grid=grid, depths=depths, use_bf16=use_bf16
                )
                batch_l1 = 0.0
                batch_cos = 0.0
                batch_rms = 0.0
                for d, pred_mod in zip(depths, predictors):
                    s_tap = st_states[d]
                    t_tap = te_states[d]
                    if not (torch.isfinite(s_tap).all() and torch.isfinite(t_tap).all()):
                        all_finite = False
                    pred = pred_mod(s_tap.float(), mask_flat)
                    raw_t = t_tap[mask_flat].float()
                    target = F.layer_norm(raw_t, (hidden_size,))
                    d_l1 = float(F.smooth_l1_loss(pred, target, reduction="mean").item())
                    d_cos = float(F.cosine_similarity(pred, target, dim=-1).mean().item())
                    d_rms = float(raw_t.pow(2).mean().sqrt().item())
                    panel_acc[name]["depth_weighted_l1"][str(d)] += d_l1 * n_masked
                    batch_l1 += d_l1
                    batch_cos += d_cos
                    batch_rms += d_rms
                n_d = float(len(depths))
                panel_acc[name]["masked_tokens"] += n_masked
                panel_acc[name]["weighted_smooth_l1"] += (batch_l1 / n_d) * n_masked
                panel_acc[name]["weighted_cos"] += (batch_cos / n_d) * n_masked
                panel_acc[name]["weighted_target_rms"] += (batch_rms / n_d) * n_masked

    panels_out = {}
    l1_list = []
    for name in panel_names:
        acc = panel_acc[name]
        mt = max(1, acc["masked_tokens"])
        vt = max(1, acc["valid_tokens"])
        mean_l1 = acc["weighted_smooth_l1"] / mt
        l1_list.append(mean_l1)
        panels_out[name] = {
            "masked_tokens": acc["masked_tokens"],
            "valid_tokens": acc["valid_tokens"],
            "realized_mask_ratio": round(acc["masked_tokens"] / vt, 6),
            "mask_sha256": mask_hashers[name].hexdigest(),
            "smooth_l1": round(mean_l1, 8),
            "cosine_similarity": round(acc["weighted_cos"] / mt, 8),
            "target_rms": round(acc["weighted_target_rms"] / mt, 8),
            "per_depth_smooth_l1": {
                d: round(v / mt, 8) for d, v in acc["depth_weighted_l1"].items()
            },
        }

    health = {
        k: round(diag_sums[k] / max(1, diag_count), 8) for k in diag_keys
    }
    if sample_tokens:
        g_rank, g_cos = _global_health_from_tokens(torch.cat(sample_tokens, dim=0))
        health["global_subsample_tokens"] = collected
        health["global_repr_eff_rank"] = round(g_rank, 6)
        health["global_mean_pairwise_cosine"] = round(g_cos, 6)
    else:
        health["global_subsample_tokens"] = 0
        health["global_repr_eff_rank"] = 0.0
        health["global_mean_pairwise_cosine"] = 1.0
    health["batches_evaluated"] = diag_count
    health["all_finite"] = all_finite

    gate_ok = bool(
        all_finite
        and health["global_repr_eff_rank"] > 0.05 * hidden_size
        and health["global_mean_pairwise_cosine"] < 0.95
        and health["temporal_variance"] > 1e-6
    )
    return {
        "schema": "neobrainbert-5m-fixed-jepa-eval/1",
        "panels": panels_out,
        "mean_j1_j4_smooth_l1": round(sum(l1_list) / len(l1_list), 8),
        "panel_b_health": health,
        "health_gate_passed": gate_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1-dir", required=True, type=Path)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "musa", "cpu"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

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
    data_dict.pop("coord_jitter_std", None)
    data_dict.pop("channel_dropout", None)
    data_dict.pop("scale_jitter", None)
    data_dict.pop("sign_flip_prob", None)
    data_cfg = EEGDataConfig.from_mapping(data_dict)
    val_loader = build_val_loader(data_cfg, args.corpus_dir, world_size=1, rank=0, seed=BASE_SEED)
    if val_loader is None:
        raise RuntimeError(f"no validation split found in {args.corpus_dir}")

    batches = []
    for idx, batch in enumerate(val_loader):
        batches.append(batch)
        if args.max_batches > 0 and idx + 1 >= args.max_batches:
            break

    result = evaluate_batches(
        student,
        teacher,
        predictors,
        batches,
        depths=depths,
        hidden_size=hidden_size,
        device=device,
        use_bf16=use_bf16,
    )
    result.update(
        {
            "l1_dir": str(args.l1_dir),
            "corpus_dir": str(args.corpus_dir),
            "device": str(device),
            "use_bf16": use_bf16,
            "strict_load_ok": True,
            "student_params": sum(p.numel() for p in student.parameters()),
            "predictor_params": sum(p.numel() for p in predictors.parameters()),
            "model_type": str(mcfg_raw.get("model_type", "neobert")),
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, args.output)
    print(
        f"[eval_fixed_jepa] {args.l1_dir.name} device={device} "
        f"mean_J1_J4={result['mean_j1_j4_smooth_l1']:.6f} "
        f"eff_rank={result['panel_b_health']['global_repr_eff_rank']:.2f} "
        f"health_ok={result['health_gate_passed']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
