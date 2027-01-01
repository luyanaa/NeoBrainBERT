#!/usr/bin/env python3
"""Read-only CPU-only capacity audit for the frozen gen-2499 corpus.

Simulates DistributedChannelBucketSampler + valid_token_counts step-by-step
with ZERO waveform I/O, ZERO GPU usage, and ZERO mutations to cache_state.db,
snapshot pins, or ledgers.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neobert.eeg.pipeline import EEGDataConfig, _resolve_subject_cap
from neobert.eeg.shards import DistributedChannelBucketSampler, ShardedEEGDataset


def _inspect_cache_hygiene(cache_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "view_exists": (cache_dir / "view").exists(),
        "view_realpath": os.path.realpath(cache_dir / "view") if (cache_dir / "view").exists() else None,
        "snapshot_pins": [],
        "producer_status": None,
        "consumer_status": None,
        "db_meta": {},
    }
    for name in ("producer_status.json", "consumer_status.json"):
        p = cache_dir / name
        if p.is_file():
            try:
                out[name.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                out[name.replace(".json", "")] = {"read_error": str(exc)}
    db_path = cache_dir / "cache_state.db"
    if db_path.is_file():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "snapshot_pins" in tables:
                cols = [r[1] for r in conn.execute("PRAGMA table_info(snapshot_pins)").fetchall()]
                rows = conn.execute("SELECT * FROM snapshot_pins").fetchall()
                out["snapshot_pins"] = [dict(zip(cols, r)) for r in rows]
            if "cache_meta" in tables:
                for k, v in conn.execute("SELECT key, value FROM cache_meta").fetchall():
                    if k in ("current_generation", "validation_panel_sha256", "frozen_from"):
                        out["db_meta"][k] = v
        finally:
            conn.close()
    return out


def _render_md(audit: Dict[str, Any]) -> str:
    inv = audit["inventory"]
    sim = audit["simulation"]
    gate = audit["gate"]
    lines = [
        "# Frozen Corpus Capacity Audit (`gen-2499` for NeoBrainBERT-29M v0.2)",
        "",
        f"**Gate Status**: `{'PASS' if gate['passed'] else 'FAIL'}` "
        f"(reachable steps = **{sim['max_reachable_steps']:,}** vs required >= **{gate['required_steps']:,}** = 110% × {gate['target_steps']:,})",
        "",
        "## 1. Corpus Inventory (Read-Only)",
        "",
        f"- View: `{audit['cache_hygiene']['view_realpath']}` (generation `{inv['snapshot_generation']}`)",
        f"- Train windows: **{inv['n_windows']:,}**",
        f"- Recordings: **{inv['n_recordings']:,}** | Canonical subjects: **{inv['n_subjects']:,}** | Datasets: **{inv['n_datasets']}**",
        f"- Unique window valid tokens (raw, no dropout): **{inv['unique_raw_valid_tokens']:,}**",
        f"- Unique window valid tokens (epoch 0 post-10% dropout): **{inv['unique_post_drop_valid_tokens_e0']:,}**",
        f"- Shard generations present: `{inv['shard_generation_counts']}`",
        "",
        "## 2. Step-by-Step Distributed Simulation (`world_size=4`, `grad_accum=2`)",
        "",
        f"- Global valid tokens / optimizer step: mean **{sim['global_valid_tok_per_step_mean']:,.0f}**, p50 **{sim['global_valid_tok_per_step_p50']:,.0f}**",
        f"- First repeated UID (first replay) step: **{sim['first_replay_step']}**",
        f"- First window hitting `max_window_exposure=4` step: **{sim['first_cap4_step']}**",
        f"- EOF / exhausted triggered: **{sim['eof_triggered']}** (step `{sim['eof_step']}`)",
        f"- Max reachable steps in audit horizon (`{sim['horizon_steps']:,}`): **{sim['max_reachable_steps']:,}**",
        "",
        "### Horizon Snapshots",
        "",
        "| Step | Cum. Valid Tokens | Fresh Valid Tokens | Fresh / Total | Mean Exp | p95 Exp | Max Exp |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_key, snap in sim["snapshots"].items():
        lines.append(
            f"| {int(s_key):,} | {snap['valid_tokens']:,} | {snap['fresh_valid_tokens']:,} | "
            f"{snap['fresh_ratio']:.3f} | {snap['mean_exposure']:.2f} | {snap['p95_exposure']} | {snap['max_exposure']} |"
        )
    lines += [
        "",
        "### Per-Cycle Summary",
        "",
        "| Cycle | Opt Steps | Global BS drop_last loss (win) | Valid Tokens | Fresh Tokens Added |",
        "|---:|---:|---:|---:|---:|",
    ]
    for cyc in sim["cycles"]:
        lines.append(
            f"| {cyc['cycle']} | {cyc['opt_steps']:,} | {cyc['drop_last_windows_lost']:,} | "
            f"{cyc['valid_tokens']:,} | {cyc['fresh_tokens_added']:,} |"
        )
    lines += [
        "",
        "### Per-Bucket Stats (over simulated steps)",
        "",
        "| Bucket | Steps | Valid Token Share | Mean Padding Ratio |",
        "|---:|---:|---:|---:|",
    ]
    for b, bs in sorted(sim["bucket_stats"].items(), key=lambda kv: int(kv[0])):
        lines.append(f"| B{b} | {bs['batches']:,} | {bs['valid_token_share']:.4f} | {bs['mean_padding_ratio']:.4f} |")
    lines += [
        "",
        "### Top 15 & Bottom 5 Datasets (by sampled valid-token share)",
        "",
        "| Dataset | Sampled Valid Tokens | Share |",
        "|---|---:|---:|",
    ]
    ds_rows = sorted(sim["dataset_valid_token_shares"].items(), key=lambda kv: kv[1]["valid_tokens"], reverse=True)
    for dname, dval in ds_rows[:15] + ([("...", {"valid_tokens": 0, "share": 0.0})] if len(ds_rows) > 20 else []) + ds_rows[-5:]:
        if dname == "...":
            lines.append("| … | … | … |")
        else:
            lines.append(f"| `{dname}` | {dval['valid_tokens']:,} | {dval['share']:.4f} |")
    lines += [
        "",
        "## 3. Cache Hygiene",
        "",
        f"- Snapshot pins count: **{len(audit['cache_hygiene']['snapshot_pins'])}**",
        f"- `producer_status`: `{audit['cache_hygiene']['producer_status']}`",
        f"- `consumer_status`: `{audit['cache_hygiene']['consumer_status']}`",
        f"- `db_meta`: `{audit['cache_hygiene']['db_meta']}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stream-config", type=Path, required=True)
    parser.add_argument("--target-steps", type=int, default=11000)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stream_cfg = yaml.safe_load(args.stream_config.read_text(encoding="utf-8"))["stream"]
    data_cfg = EEGDataConfig.from_mapping(cfg["data"])
    cache_dir = Path(stream_cfg["cache_dir"])
    view_dir = cache_dir / "view"
    if not view_dir.exists():
        raise FileNotFoundError(f"cache view missing: {view_dir}")

    hygiene = _inspect_cache_hygiene(cache_dir)
    ds = ShardedEEGDataset(
        root_dir=view_dir,
        split="train",
        patch_samples=data_cfg.patch_samples,
        patch_stride=data_cfg.patch_stride,
        normalization=data_cfg.normalization,
        clamp=data_cfg.clamp,
        asinh=data_cfg.asinh,
        augment=data_cfg.build_augment(),
        augment_seed=data_cfg.augment_seed if data_cfg.augment_seed is not None else int(cfg["trainer"].get("seed", 42)),
        verify=False,
    )
    n_win = len(ds)
    raw_aug = ds.augment
    ds.augment = None
    raw_costs = ds._valid_token_counts(np.arange(n_win, dtype=np.int64), 0)
    ds.augment = raw_aug
    drop_costs_e0 = ds._valid_token_counts(np.arange(n_win, dtype=np.int64), 0)
    gen_arr = ds._shard_generation[ds._shard_slot]
    gen_counts = {str(int(g)): int(c) for g, c in zip(*np.unique(gen_arr, return_counts=True))}

    # Map dataset index -> name
    idx_to_ds_name: Dict[int, str] = {}
    if hasattr(ds, "_dataset_names"):
        idx_to_ds_name = {i: str(nm) for i, nm in enumerate(ds._dataset_names)}
    elif hasattr(ds, "_recordings"):
        for r in ds._recordings.values() if isinstance(ds._recordings, dict) else ds._recordings:
            idx_to_ds_name.setdefault(int(r.get("dataset_index", -1)), str(r.get("dataset_id", "unknown")))
    if not idx_to_ds_name or -1 in idx_to_ds_name:
        idx_to_ds_name = {int(d): f"ds_{int(d)}" for d in np.unique(ds._dataset_index)}

    sampling_cfg = stream_cfg.get("sampling") or {}
    new_frac = sampling_cfg.get("new_data_fraction")
    exp_aware = bool(sampling_cfg.get("exposure_aware", False))
    win_cap = sampling_cfg.get("max_window_exposure")
    subj_cap = sampling_cfg.get("max_subject_exposure")
    mix_unit = str(sampling_cfg.get("mix_unit", "windows"))
    seed = int(data_cfg.data_seed if data_cfg.data_seed is not None else cfg["trainer"].get("seed", 42))
    eof_epochs = int(stream_cfg.get("eof_epochs", 1))
    eof_policy = str(stream_cfg.get("eof_policy", "freeze_snapshot"))

    sampler = DistributedChannelBucketSampler(
        dataset=ds,
        bucket_batch_sizes=data_cfg.bucket_batch_sizes,
        world_size=args.world_size,
        rank=0,
        seed=seed,
        max_windows_per_subject=_resolve_subject_cap(data_cfg, ds),
        dataset_alpha=data_cfg.dataset_alpha,
        subject_alpha=data_cfg.subject_alpha,
        bucket_token_shares=data_cfg.bucket_token_shares,
        bucket_token_repeat=data_cfg.bucket_token_repeat,
        drop_last=data_cfg.drop_last,
        allowed_buckets=data_cfg.allowed_buckets,
    )

    max_uid = int(ds._window_uid.max()) if n_win else 0
    win_counts = np.zeros(max_uid + 1, dtype=np.int64)
    seen_uids = np.zeros(max_uid + 1, dtype=bool)
    n_patches_per_win = len(ds._patch_centres)
    bucket_max_ch = {0: 19, 1: 32, 2: 64, 3: 128}
    for b in range(4):
        bm = ds._channel_bucket == b
        if bm.any():
            bucket_max_ch[b] = int(ds._n_channels[bm].max())

    horizon = int(math.ceil(args.target_steps * 1.25))
    snapshot_targets = sorted({args.target_steps, 12000, 13000, int(math.ceil(args.target_steps * 1.10)), horizon})

    cum_valid_tokens = 0
    cum_fresh_tokens = 0
    opt_step = 0
    micro_in_step = 0
    step_tok = 0
    step_tok_list: List[int] = []
    first_replay_step: Optional[int] = None
    first_cap4_step: Optional[int] = None
    eof_triggered = False
    eof_step: Optional[int] = None
    snapshots: Dict[str, Dict[str, Any]] = {}
    cycle_summaries: List[Dict[str, Any]] = []
    bucket_batches: Counter = Counter()
    bucket_valid_tok: Counter = Counter()
    bucket_pad_sum: Dict[int, float] = defaultdict(float)
    ds_valid_tok: Counter = Counter()

    def _take_snapshot(s: int) -> Dict[str, Any]:
        nz = win_counts[win_counts > 0]
        return {
            "valid_tokens": int(cum_valid_tokens),
            "fresh_valid_tokens": int(cum_fresh_tokens),
            "fresh_ratio": float(cum_fresh_tokens / max(cum_valid_tokens, 1)),
            "unique_windows_seen": int(nz.size),
            "mean_exposure": float(nz.mean()) if nz.size else 0.0,
            "p95_exposure": int(np.percentile(nz, 95)) if nz.size else 0,
            "max_exposure": int(nz.max()) if nz.size else 0,
        }

    # Cost cache per epoch to stay fast on CPU
    for cycle in range(50):
        if opt_step >= horizon:
            break
        sampler.set_sampling(
            generation=ds.snapshot_generation,
            new_data_fraction=new_frac,
            window_counts=win_counts.copy(),
            subject_counts=None,
            max_window_exposure=win_cap,
            max_subject_exposure=subj_cap,
            exposure_aware=exp_aware,
            mix_unit=mix_unit,
            token_debt=0.0,
        )
        sampler.set_epoch(cycle)
        sampler.set_step_offset(0)
        sampler._build_epoch_plan(cycle)
        n_batches = int(sampler._batch_meta.shape[0])
        if n_batches == 0:
            eof_triggered = True
            eof_step = opt_step
            break
        if eof_policy == "fixed_epochs" and cycle >= eof_epochs:
            eof_triggered = True
            eof_step = opt_step
            break

        # Compute drop_last losses from pools
        drop_lost = 0
        for b, pool in sampler._pools.items():
            gbs = data_cfg.bucket_batch_sizes[b] * args.world_size
            drop_lost += int(pool.shape[0] % gbs) if data_cfg.drop_last else 0

        # Precompute post-dropout valid token count for every unique row used in this cycle
        all_rows = np.unique(np.concatenate([p for p in sampler._pools.values() if len(p)]))
        all_costs = ds._valid_token_counts(all_rows, cycle)
        row_cost_map = np.zeros(n_win, dtype=np.int64)
        row_cost_map[all_rows] = all_costs

        cyc_steps = 0
        cyc_valid = 0
        cyc_fresh = 0
        for pos in sampler._batch_order:
            b, s, e = (int(v) for v in sampler._batch_meta[pos])
            chunk = sampler._pools[b][s:e]
            uids = ds._window_uid[chunk]
            costs = row_cost_map[chunk]
            dids = ds._dataset_index[chunk]

            b_valid = int(costs.sum())
            b_max_ch = int(ds._n_channels[chunk].max())
            b_padded = int(len(chunk) * n_patches_per_win * b_max_ch)
            bucket_batches[b] += 1
            bucket_valid_tok[b] += b_valid
            bucket_pad_sum[b] += 1.0 - (float(b_valid) / max(float(b_padded), 1.0))
            for d_id, c_val in zip(dids.tolist(), costs.tolist()):
                ds_valid_tok[d_id] += int(c_val)

            unseen = ~seen_uids[uids]
            if first_replay_step is None and not unseen.all():
                first_replay_step = opt_step + 1
            fresh_here = int(costs[unseen].sum()) if unseen.any() else 0
            # Deduplicate duplicate uids inside same batch
            if unseen.any():
                u_unseen, idx_first = np.unique(uids[unseen], return_index=True)
                fresh_here = int(costs[unseen][idx_first].sum())
                seen_uids[u_unseen] = True
            np.add.at(win_counts, uids, 1)
            if first_cap4_step is None and win_cap and bool((win_counts[uids] >= win_cap).any()):
                first_cap4_step = opt_step + 1

            cum_valid_tokens += b_valid
            cum_fresh_tokens += fresh_here
            cyc_valid += b_valid
            cyc_fresh += fresh_here
            step_tok += b_valid
            micro_in_step += 1
            if micro_in_step == args.grad_accum:
                opt_step += 1
                cyc_steps += 1
                step_tok_list.append(step_tok)
                step_tok = 0
                micro_in_step = 0
                if opt_step in snapshot_targets:
                    snapshots[str(opt_step)] = _take_snapshot(opt_step)
                if opt_step >= horizon:
                    break
        cycle_summaries.append(
            {
                "cycle": cycle,
                "opt_steps": cyc_steps,
                "drop_last_windows_lost": drop_lost,
                "valid_tokens": cyc_valid,
                "fresh_tokens_added": cyc_fresh,
            }
        )

    required_steps = int(math.ceil(1.10 * args.target_steps))
    total_b_tok = max(sum(bucket_valid_tok.values()), 1)
    total_d_tok = max(sum(ds_valid_tok.values()), 1)
    audit = {
        "schema": "neobrainbert-29m-v0-2-capacity-audit/1",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": str(args.config),
        "stream_config": str(args.stream_config),
        "cache_hygiene": hygiene,
        "inventory": {
            "snapshot_generation": int(ds.snapshot_generation),
            "n_windows": n_win,
            "n_recordings": int(len(ds._recordings)),
            "n_subjects": int(ds._n_subjects),
            "n_datasets": int(ds._n_datasets),
            "unique_raw_valid_tokens": int(raw_costs.sum()),
            "unique_post_drop_valid_tokens_e0": int(drop_costs_e0.sum()),
            "shard_generation_counts": gen_counts,
        },
        "simulation": {
            "world_size": args.world_size,
            "grad_accum": args.grad_accum,
            "eof_policy": eof_policy,
            "eof_epochs": eof_epochs,
            "new_data_fraction": new_frac,
            "max_window_exposure": win_cap,
            "horizon_steps": horizon,
            "max_reachable_steps": opt_step,
            "eof_triggered": eof_triggered,
            "eof_step": eof_step,
            "first_replay_step": first_replay_step,
            "first_cap4_step": first_cap4_step,
            "global_valid_tok_per_step_mean": float(np.mean(step_tok_list)) if step_tok_list else 0.0,
            "global_valid_tok_per_step_p50": float(np.median(step_tok_list)) if step_tok_list else 0.0,
            "snapshots": snapshots,
            "cycles": cycle_summaries,
            "bucket_stats": {
                str(b): {
                    "batches": int(bucket_batches[b]),
                    "valid_token_share": float(bucket_valid_tok[b] / total_b_tok),
                    "mean_padding_ratio": float(bucket_pad_sum[b] / max(bucket_batches[b], 1)),
                }
                for b in sorted(bucket_batches)
            },
            "dataset_valid_token_shares": {
                idx_to_ds_name.get(did, f"ds_{did}"): {
                    "valid_tokens": int(vt),
                    "share": float(vt / total_d_tok),
                }
                for did, vt in sorted(ds_valid_tok.items(), key=lambda kv: kv[1], reverse=True)
            },
        },
        "gate": {
            "target_steps": args.target_steps,
            "required_steps": required_steps,
            "passed": (opt_step >= required_steps) and not (eof_triggered and opt_step < required_steps),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "frozen_corpus_capacity_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = _render_md(audit)
    (args.out_dir / "FROZEN_CORPUS_CAPACITY_AUDIT.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if audit["gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
