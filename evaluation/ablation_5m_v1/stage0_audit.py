"""Stage 0 local read-only audit, split locking, power simulation & preregistration.

Reads strictly from:
  - checkpoints/NeoBrainBERT-29M-v0.1/local_only/balance/*
  - checkpoints/NeoBrainBERT-29M-v0.1/local_only/recovery/nb29_recovery_deid/cache/snapshots/checkpoint_00038837_k4secrot/splits.json
  - evaluation/protocol_v1/probes/p0_1_per_subject.csv
  - evaluation/protocol_v1/splits/p0_1_folds.json
  - conf/ablation_5m/*.yaml

Writes strictly to evaluation/ablation_5m_v1/. Zero GPU, zero remote calls, zero
mutation of checkpoints/ or evaluation/protocol_v1/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
ARCHIVE_ROOT = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1"
BALANCE_DIR = ARCHIVE_ROOT / "local_only" / "balance"
RECOVERY_SPLITS = (
    ARCHIVE_ROOT
    / "local_only"
    / "recovery"
    / "nb29_recovery_deid"
    / "cache"
    / "snapshots"
    / "checkpoint_00038837_k4secrot"
    / "splits.json"
)
P01_PER_SUBJECT = REPO_ROOT / "evaluation" / "protocol_v1" / "probes" / "p0_1_per_subject.csv"
P01_FOLDS = REPO_ROOT / "evaluation" / "protocol_v1" / "splits" / "p0_1_folds.json"
CONF_DIR = REPO_ROOT / "conf" / "ablation_5m"

KNOWN_PROBLEMATIC_SUBJECTS = {88, 89, 92, 100}
SPLIT_SALT = "neobrainbert-5m-ablation-v1|eegmmidb"
BOOTSTRAP_SEED = 20261225
ALPHA = 0.05
DELTA_PRACTICAL = 0.01  # 1.0 percentage point
HOLM_K = 4  # A1_CONV, B1_FULL, B2_PAR, C1_LUNA vs A0_TS

ARMS = [
    {
        "id": "A0_TS",
        "family": "baseline",
        "config": "conf/ablation_5m/arm_a0_ts_baseline.yaml",
        "prefix": "CN5_A0_TS",
        "layout": "[t, s] x 6",
        "model_type": "neobert",
        "encoder_params": 5_376_962,
        "param_delta_vs_base": 0,
        "param_delta_pct": 0.0,
        "notes": "Locked F0 5M baseline (H=192, L=12, heads=4, intermediate=768, hybrid stem).",
    },
    {
        "id": "A1_CONV",
        "family": "A_temporal_mixer",
        "config": "conf/ablation_5m/arm_a1_conv_t.yaml",
        "prefix": "CN5_A1_CONV",
        "layout": "[c, s] x 6",
        "model_type": "neobert",
        "encoder_params": 5_391_938,
        "param_delta_vs_base": 14_976,
        "param_delta_pct": round(14_976 / 5_376_962 * 100.0, 4),
        "notes": "Pure depthwise-separable temporal conv (pw-dw(k=7)-SiLU-pw, M=384) strictly replacing TemporalAttention; disclosed +0.279%.",
    },
    {
        "id": "B1_FULL",
        "family": "B_spatiotemporal_topology",
        "config": "conf/ablation_5m/arm_b1_full_joint.yaml",
        "prefix": "CN5_B1_FULL",
        "layout": "[f] x 12",
        "model_type": "neobert",
        "encoder_params": 5_376_962,
        "param_delta_vs_base": 0,
        "param_delta_pct": 0.0,
        "notes": "Joint full attention topology (4D AxisRoPE, exact iso-param). Report tok/s, peak VRAM & Pareto GPU-hours.",
    },
    {
        "id": "B2_PAR",
        "family": "B_spatiotemporal_topology",
        "config": "conf/ablation_5m/arm_b2_parallel_cc.yaml",
        "prefix": "CN5_B2_PAR",
        "layout": "[p] x 12",
        "model_type": "neobert",
        "encoder_params": 5_376_962,
        "param_delta_vs_base": 0,
        "param_delta_pct": 0.0,
        "notes": "Parallel Criss-Cross (2 xyz-RoPE spatial heads + 2 t-RoPE temporal heads, shared qkv/wo, no ACPE; exact iso-param).",
    },
    {
        "id": "C1_LUNA",
        "family": "C_spatial_bottleneck",
        "config": "conf/ablation_5m/arm_c1_luna_q16.yaml",
        "prefix": "CN5_C1_LUNA",
        "layout": "LUNA Q=16, [t, s] x 6",
        "model_type": "luna",
        "encoder_params": 5_716_802,
        "param_delta_vs_base": 339_840,
        "param_delta_pct": round(339_840 / 5_376_962 * 100.0, 4),
        "notes": "LUNAEGNeoBERT(Q=16) native intermediate_size=768 (+6.320% params disclosed). Uses output_layers=depths (3/13 decoder taps).",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_obj(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _write_json(path: Path, obj) -> str:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return _sha256_file(path)


def build_corpus_capacity_audit() -> dict:
    br_path = BALANCE_DIR / "balance_reconciliation.json"
    buckets_path = BALANCE_DIR / "balance_buckets.csv"
    br = json.loads(br_path.read_text(encoding="utf-8"))
    with buckets_path.open("r", encoding="utf-8") as f:
        bucket_rows = list(csv.DictReader(f))

    mbs = br["manifest_bitcount_summary"]
    cfg_ex = br["config_extract"]
    channel_dropout = float(cfg_ex["data.augment.channel_dropout"])
    keep_ratio = 1.0 - channel_dropout

    train_windows = int(br["catalog"]["declared_train"]["windows"])
    val_windows = int(br["catalog"]["declared_val"]["windows"])
    train_pre_tokens = int(mbs["pre_dropout_valid_tokens_train"])
    val_pre_tokens = int(mbs["pre_dropout_valid_tokens_val"])
    actual_keep_ratio_29m = float(br["exposure_summary"]["fresh_tokens_vs_observed_pre_dropout"])
    # Conservative post-dropout 1x pass estimate uses 1 - channel_dropout (=0.90)
    est_single_pass_post_dropout = int(round(train_pre_tokens * keep_ratio))
    cap = 4
    est_cap4_post_dropout = est_single_pass_post_dropout * cap
    target_b = 1_000_000_000

    audit = {
        "schema": "neobrainbert-5m-ablation-corpus-capacity/1",
        "donor_checkpoint": "checkpoint_00038837_k4secrot",
        "donor_generation": 2499,
        "donor_step": 38837,
        "source_balance_reconciliation_sha256": _sha256_file(br_path),
        "source_balance_buckets_sha256": _sha256_file(buckets_path),
        "datasets_total": int(br["catalog"]["unique_admitted_datasets"]),
        "shards_total": int(br["catalog"]["declared_shards"]),
        "shards_train": int(br["catalog"]["declared_train"]["shards"]),
        "shards_val": int(br["catalog"]["declared_val"]["shards"]),
        "windows_total": int(br["catalog"]["declared_windows"]),
        "windows_train": train_windows,
        "windows_val_fixed_panel": val_windows,
        "val_datasets": ["ds002778", "lemon", "nmt"],
        "payload_bytes_total": int(br["bytes_categories"]["payload_bytes_admitted"]),
        "manifest_bytes_total": int(br["bytes_categories"]["manifest_metadata_bytes"]),
        "pre_dropout_valid_tokens_train": train_pre_tokens,
        "pre_dropout_valid_tokens_val": val_pre_tokens,
        "pre_dropout_valid_tokens_all": int(mbs["pre_dropout_valid_tokens_all_windows"]),
        "pre_dropout_tokens_per_train_window": round(train_pre_tokens / train_windows, 4),
        "channel_dropout": channel_dropout,
        "nominal_keep_ratio": keep_ratio,
        "observed_29m_fresh_vs_observed_pre_ratio": round(actual_keep_ratio_29m, 6),
        "est_single_pass_post_dropout_tokens": est_single_pass_post_dropout,
        "max_window_exposure": cap,
        "est_cap4_post_dropout_ceiling_tokens": est_cap4_post_dropout,
        "target_budget_B_valid_tokens": target_b,
        "target_B_mean_exposure_est": round(target_b / est_single_pass_post_dropout, 4),
        "target_B_fraction_of_cap4_ceiling": round(target_b / est_cap4_post_dropout, 4),
        "hardlink_freeze_note": "To be built in Stage 1 via scripts/rcist/freeze_training_cache.py into /root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499; hardlinks share inodes with 29M store (minimal extra disk beyond ~750 MB SQLite/metadata).",
        "duplicate_uid_rows": int(mbs["duplicate_uid_rows"]),
        "invalid_mask_rows": int(mbs["invalid_mask_rows"]),
        "bucket_summary": bucket_rows,
    }
    return audit


def build_source_overlap_audit() -> dict:
    ds_csv = BALANCE_DIR / "balance_datasets.csv"
    with ds_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    splits = json.loads(RECOVERY_SPLITS.read_text(encoding="utf-8"))
    heldout = sorted(splits.get("heldout_datasets", []))

    pretrain_by_ds: Dict[str, dict] = {}
    for r in rows:
        name = r["dataset"]
        entry = pretrain_by_ds.setdefault(
            name,
            {
                "dataset": name,
                "splits": [],
                "windows": 0,
                "pre_tokens_total": 0,
                "actual_consumed_valid_tokens": 0,
                "recordings": 0,
            },
        )
        entry["splits"].append(r["split"])
        entry["windows"] += int(r["windows"])
        entry["pre_tokens_total"] += int(r["pre_tokens_total"])
        entry["actual_consumed_valid_tokens"] += int(r["actual_consumed_valid_tokens"])
        entry["recordings"] += int(r["recordings"])

    all_pretrain = sorted(pretrain_by_ds.keys())
    exact_target_tokens = {
        "eegmmidb": ["eegmmidb", "physionetmi", "physionet_mi", "eegbci", "schalk2004"],
        "bnci2014_001": ["bnci2014_001", "bnci2014001", "bcic_2a", "bcic2a", "bci_iv_2a", "tangermann2012"],
    }
    exact_matches = {
        target: [d for d in all_pretrain if any(tok in d.lower() for tok in toks)]
        for target, toks in exact_target_tokens.items()
    }
    heldout_intersection_with_pretrain = sorted(set(all_pretrain) & set(heldout))

    # Known MI / movement / motor / BCI-adjacent datasets present in the 116 pretraining datasets
    mi_adjacent_keywords = ["mi", "motor", "bnci", "highgamma", "jeong", "ofner", "weibo", "kaya", "dreyer", "grossewentrup", "zhou2020", "kumar2024", "lee2024", "brandl", "cho", "openbmi", "hefmiich"]
    mi_adjacent = [
        pretrain_by_ds[d]
        for d in all_pretrain
        if d not in ("lemon", "nmt", "meditation", "openmiir", "mipdb", "mainsah2025")
        and any(kw in d.lower() for kw in mi_adjacent_keywords)
    ]

    # EC/EO or resting-state adjacent names
    rest_adjacent_keywords = ["lemon", "nmt", "tdbrain", "mipdb", "meditation", "rest", "eyes"]
    rest_adjacent = [
        pretrain_by_ds[d]
        for d in all_pretrain
        if any(kw in d.lower() for kw in rest_adjacent_keywords)
    ]

    return {
        "schema": "neobrainbert-5m-ablation-source-overlap/1",
        "source_balance_datasets_sha256": _sha256_file(ds_csv),
        "source_recovery_splits_sha256": _sha256_file(RECOVERY_SPLITS),
        "pretrain_dataset_count": len(all_pretrain),
        "pretrain_datasets": all_pretrain,
        "heldout_datasets_declared": heldout,
        "heldout_exact_intersection_with_pretrain": heldout_intersection_with_pretrain,
        "downstream_targets_exact_name_matches": exact_matches,
        "mi_adjacent_pretrain_datasets": mi_adjacent,
        "rest_or_val_adjacent_pretrain_datasets": rest_adjacent,
        "overlap_status": "unresolved",
        "unresolved_reasons": [
            "Name-level absence of eegmmidb/physionetmi/bnci2014_001/bcic_2a does not rule out repackaged releases, dataset aliases, or duplicate source recordings inside the 116 pretraining datasets (e.g. OpenNeuro ds* IDs or composite benchmarks).",
            "Raw EEG signal-hash and interval-level cross-dataset deduplication has not been executed.",
        ],
        "claim_policy": "Report downstream EEGMMIDB (and BNCI2014_001 if added) strictly as 'cross-subject/cross-dataset transfer'. Do NOT claim 'OOD-Unseen' until alias and signal-level deduplication closes.",
    }


def build_eegmmidb_splits() -> dict:
    p01 = json.loads(P01_FOLDS.read_text(encoding="utf-8"))
    legacy_from_p01 = sorted(int(s) for s in p01["sorted_subjects"])

    # Independently reproduce _select_subjects(105, 42)
    pool_all = [s for s in range(1, 110) if s not in KNOWN_PROBLEMATIC_SUBJECTS]
    assert len(pool_all) == 105
    rng = np.random.default_rng(42)
    perm = rng.permutation(pool_all).tolist()
    n_probe = max(5, int(round(len(perm) * 0.2)))
    legacy_recomputed = sorted(int(x) for x in perm[:n_probe])
    assert legacy_from_p01 == legacy_recomputed, (legacy_from_p01, legacy_recomputed)

    locked_pool = sorted(set(pool_all) - set(legacy_from_p01))
    assert len(locked_pool) == 84
    assert not (set(legacy_from_p01) & set(locked_pool))

    # Deterministic canonical SHA-256 hash order -> round-robin 5 balanced folds (17,17,17,17,16)
    hashed = sorted(
        (
            (hashlib.sha256(f"{SPLIT_SALT}|S{sid:03d}".encode("utf-8")).hexdigest(), sid)
            for sid in locked_pool
        ),
        key=lambda t: (t[0], t[1]),
    )
    folds: Dict[str, List[int]] = {f"fold_{i}": [] for i in range(5)}
    for idx, (_, sid) in enumerate(hashed):
        folds[f"fold_{idx % 5}"].append(sid)
    for k in folds:
        folds[k].sort()

    # Strict disjointness assertions
    seen = set()
    fold_sizes = []
    for k in sorted(folds):
        fs = set(folds[k])
        assert not (fs & seen), f"overlap in {k}"
        assert not (fs & set(legacy_from_p01)), f"dev leak in {k}"
        seen |= fs
        fold_sizes.append(len(fs))
    assert seen == set(locked_pool)
    assert fold_sizes == [17, 17, 17, 17, 16], fold_sizes

    payload = {
        "schema": "neobrainbert-5m-ablation-eegmmidb-splits/1",
        "dataset": "PhysioNet EEGMMIDB v1.0.0",
        "excluded_problematic_subjects": sorted(KNOWN_PROBLEMATIC_SUBJECTS),
        "total_clean_subjects": 105,
        "hash_salt": SPLIT_SALT,
        "legacy_dev": legacy_from_p01,
        "legacy_dev_count": len(legacy_from_p01),
        "legacy_dev_verified_against_p0_1_folds": True,
        "legacy_dev_sha256": _sha256_obj(legacy_from_p01),
        "locked_eval_pool": locked_pool,
        "locked_eval_count": len(locked_pool),
        "locked_eval_pool_sha256": _sha256_obj(locked_pool),
        "locked_eval_5folds": folds,
        "locked_eval_fold_sizes": fold_sizes,
        "disjointness_checks": {
            "dev_vs_locked_pool_overlap": 0,
            "within_5fold_overlap": 0,
            "union_matches_84_pool": True,
        },
        "role_policy": {
            "legacy_dev": "21 subjects; development/debugging/readout sanity only. Never included in locked confirmatory inference.",
            "locked_eval_pool": "84 clean non-Legacy subjects evaluated via fixed 5-fold subject-grouped CV; model/readout/hyperparams frozen prior to first access.",
        },
    }
    payload["split_sha256"] = _sha256_obj(
        {
            "legacy_dev": payload["legacy_dev"],
            "locked_eval_pool": payload["locked_eval_pool"],
            "locked_eval_5folds": payload["locked_eval_5folds"],
        }
    )
    return payload


def _analytical_holm_worstcase(sd_diff: float, n: int, k: int = HOLM_K, alpha: float = ALPHA, power: float = 0.80):
    df = n - 1
    se = sd_diff / math.sqrt(n)
    t_crit_unadj = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    t_crit_bonf = float(stats.t.ppf(1.0 - alpha / (2.0 * k), df))
    # Exact non-central t search for 80% power at worst-case Holm threshold alpha/k
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pwr = float(1.0 - stats.nct.cdf(t_crit_bonf, df, mid) + stats.nct.cdf(-t_crit_bonf, df, mid))
        if pwr < power:
            lo = mid
        else:
            hi = mid
    mde_80_worst = hi * se
    return {
        "n": n,
        "df": df,
        "se_pp": round(se * 100.0, 4),
        "ci95_half_pp": round(t_crit_unadj * se * 100.0, 4),
        "bonf_k4_ci95_half_pp": round(t_crit_bonf * se * 100.0, 4),
        "mde80_holm_worstcase_pp": round(mde_80_worst * 100.0, 4),
        "equiv_possible_delta_1pp": bool(t_crit_bonf * se <= DELTA_PRACTICAL),
    }


def _mc_holm_power(rng: np.random.Generator, sd_diff: float, n: int, deltas: List[float], n_trials: int = 10_000) -> Dict[str, dict]:
    """10,000-trial Monte Carlo under two scenarios:
    - single_alternative: 1 arm has true effect `delta`, 3 arms have 0 (worst-case for Holm k=4).
    - all_four_same: all 4 arms have true effect `delta` (best-case for Holm k=4).
    Assumes independent null/alt paired diffs conservatively (worst-case step-down).
    """
    df = n - 1
    se = sd_diff / math.sqrt(n)
    out = {}
    for d in deltas:
        # Simulate k=4 t-statistics for single alternative (arm 0 = delta, arms 1..3 = 0)
        # Paired differences are normally distributed with variance sd_diff^2 / n; sample var ~ chi2(df)/df
        s_scale = np.sqrt(rng.chisquare(df, size=(n_trials, HOLM_K)) / df)
        means_single = np.zeros((n_trials, HOLM_K))
        means_single[:, 0] = rng.normal(d, se, size=n_trials)
        means_single[:, 1:] = rng.normal(0.0, se, size=(n_trials, HOLM_K - 1))
        t_single = means_single / (se * s_scale)
        p_single = 2.0 * stats.t.sf(np.abs(t_single), df)
        # Holm step-down rejection of arm 0
        order = np.argsort(p_single, axis=1)
        sorted_p = np.take_along_axis(p_single, order, axis=1)
        thresholds = ALPHA / (HOLM_K - np.arange(HOLM_K))
        passed = sorted_p <= thresholds
        # Rejection stops at first failure
        cum_pass = np.cumprod(passed, axis=1).astype(bool)
        arm0_rank = np.argmax(order == 0, axis=1)
        rej_single = cum_pass[np.arange(n_trials), arm0_rank]

        # All-four-same scenario
        s_scale_all = np.sqrt(rng.chisquare(df, size=(n_trials, HOLM_K)) / df)
        means_all = rng.normal(d, se, size=(n_trials, HOLM_K))
        t_all = means_all / (se * s_scale_all)
        p_all = 2.0 * stats.t.sf(np.abs(t_all), df)
        order_all = np.argsort(p_all, axis=1)
        sorted_p_all = np.take_along_axis(p_all, order_all, axis=1)
        cum_pass_all = np.cumprod(sorted_p_all <= thresholds, axis=1).astype(bool)
        arm0_rank_all = np.argmax(order_all == 0, axis=1)
        rej_all = cum_pass_all[np.arange(n_trials), arm0_rank_all]

        out[f"{d * 100:.1f}pp"] = {
            "power_single_alt_holm_k4": round(float(rej_single.mean()), 4),
            "power_all4_same_holm_k4": round(float(rej_all.mean()), 4),
        }
    return out


def build_power_simulation() -> dict:
    by_cell = defaultdict(lambda: defaultdict(list))
    with P01_PER_SUBJECT.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            arm_grp = "C5" if r["arm"] == "C5" else "Random"
            ba = float(r["balanced_accuracy"])
            by_cell[(r["pooling"], r["tap"], arm_grp)][r["subject"]].append(ba)

    empirical = {}
    for pool in ("valid_mean", "lateralized"):
        for tap in ("mid", "last"):
            c5_d = {s: float(np.mean(v)) for s, v in by_cell[(pool, tap, "C5")].items()}
            rn_d = {s: float(np.mean(v)) for s, v in by_cell[(pool, tap, "Random")].items()}
            subjs = sorted(set(c5_d) & set(rn_d))
            c5 = np.array([c5_d[s] for s in subjs])
            rn = np.array([rn_d[s] for s in subjs])
            diff = c5 - rn
            sd_c5 = float(np.std(c5, ddof=1))
            sd_rn = float(np.std(rn, ddof=1))
            sd_diff = float(np.std(diff, ddof=1))
            corr = float(np.corrcoef(c5, rn)[0, 1])
            empirical[f"{pool}_{tap}"] = {
                "n_subjects": len(subjs),
                "c5_mean_pct": round(float(c5.mean()) * 100.0, 4),
                "c5_sd_pp": round(sd_c5 * 100.0, 4),
                "random_mean_pct": round(float(rn.mean()) * 100.0, 4),
                "random_sd_pp": round(sd_rn * 100.0, 4),
                "paired_diff_mean_pp": round(float(diff.mean()) * 100.0, 4),
                "paired_diff_sd_pp": round(sd_diff * 100.0, 4),
                "corr_c5_random": round(corr, 4),
                "analytical_vs_c5_minus_random": {
                    "N17": _analytical_holm_worstcase(sd_diff, 17),
                    "N84": _analytical_holm_worstcase(sd_diff, 84),
                },
            }

    # Primary readout calibration: valid_mean_last (PROTOCOL_v1.0 §6.3 / 5M primary tap 12)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sd_c5_primary = empirical["valid_mean_last"]["c5_sd_pp"] / 100.0
    sd_diff_c5_rand = empirical["valid_mean_last"]["paired_diff_sd_pp"] / 100.0
    deltas = [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050]

    inter_arm_grid = {}
    for rho in (0.50, 0.65, 0.75, 0.85):
        # For two similarly trained pretrained arms with marginal SD = sd_c5_primary and correlation rho:
        sd_pair = sd_c5_primary * math.sqrt(2.0 * (1.0 - rho))
        inter_arm_grid[f"rho_{rho:.2f}"] = {
            "assumed_rho": rho,
            "implied_paired_diff_sd_pp": round(sd_pair * 100.0, 4),
            "N17_analytical": _analytical_holm_worstcase(sd_pair, 17),
            "N84_analytical": _analytical_holm_worstcase(sd_pair, 84),
            "N84_mc_10000": _mc_holm_power(rng, sd_pair, 84, deltas, n_trials=10_000),
            "N17_mc_10000": _mc_holm_power(rng, sd_pair, 17, deltas, n_trials=10_000),
        }

    # Also simulate conservative upper-bound SD = empirical C5 - Random diff_SD (7.85 pp)
    conservative = {
        "assumed_diff_sd_pp": round(sd_diff_c5_rand * 100.0, 4),
        "N17_analytical": _analytical_holm_worstcase(sd_diff_c5_rand, 17),
        "N84_analytical": _analytical_holm_worstcase(sd_diff_c5_rand, 84),
        "N84_mc_10000": _mc_holm_power(rng, sd_diff_c5_rand, 84, deltas, n_trials=10_000),
        "N17_mc_10000": _mc_holm_power(rng, sd_diff_c5_rand, 17, deltas, n_trials=10_000),
    }

    mde_n84_rho65 = inter_arm_grid["rho_0.65"]["N84_analytical"]["mde80_holm_worstcase_pp"]
    mde_n84_cons = conservative["N84_analytical"]["mde80_holm_worstcase_pp"]
    if mde_n84_rho65 > 2.5:
        bnci_rec = (
            f"RECOMMEND_ADD_BNCI2014_001: N=84 MDE80%(Holm k=4, rho=0.65)={mde_n84_rho65:.2f} pp > 2.50 pp."
        )
    else:
        bnci_rec = (
            f"OPTIONAL_SECONDARY: N=84 MDE80%(Holm k=4, rho=0.65)={mde_n84_rho65:.2f} pp <= 2.50 pp "
            f"(conservative C5-vs-Random SD gives {mde_n84_cons:.2f} pp; equivalence within +/-1.0 pp still "
            f"requires rho>=0.75-0.85, so BNCI2014_001 remains a recommended secondary transfer benchmark "
            f"if dataset access & alias audit are cleared)."
        )

    return {
        "schema": "neobrainbert-5m-ablation-power-simulation/1",
        "source_per_subject_csv_sha256": _sha256_file(P01_PER_SUBJECT),
        "seed": BOOTSTRAP_SEED,
        "mc_trials": 10_000,
        "alpha": ALPHA,
        "holm_k": HOLM_K,
        "practical_margin_delta_pp": DELTA_PRACTICAL * 100.0,
        "primary_calibration_readout": "valid_mean_last (depth 12 / final_norm)",
        "empirical_legacy_21_stats": empirical,
        "inter_arm_pretrained_grid_valid_mean_last": inter_arm_grid,
        "conservative_c5_minus_random_sd_valid_mean_last": conservative,
        "bnci2014_001_contingency_recommendation": bnci_rec,
        "caveats": [
            "Calibrated from a single 29M trajectory (C5 vs Random) on Legacy 21 EEGMMIDB subjects; true 5M inter-arm correlation rho and 5M subject SD must be audited post-hoc without altering the frozen comparison family.",
            "Analytical/MC model treats paired subject means as i.i.d. normal across N subjects; actual confirmatory inference uses 10,000 paired canonical-subject bootstraps (seed 20261225) + Holm step-down + Bonferroni simultaneous CI.",
            "5-fold subject-grouped CV yields N=84 out-of-fold subject predictions; folds share training subjects so effective inference unit remains canonical subject (not fold or window).",
        ],
    }


def build_preregistration(
    corpus_audit: dict,
    overlap_audit: dict,
    splits: dict,
    power: dict,
    artifact_hashes: dict,
) -> tuple[dict, str]:
    config_hashes = {
        "stream_frozen_g2499.yaml": _sha256_file(CONF_DIR / "stream_frozen_g2499.yaml"),
    }
    for arm in ARMS:
        fname = Path(arm["config"]).name
        config_hashes[fname] = _sha256_file(CONF_DIR / fname)

    prereg = {
        "schema": "neobrainbert-5m-ablation-preregistration/1",
        "study_id": "NeoBrainBERT-5M-Ablation-v1",
        "stage_completed": "Stage 0 (local CPU preparation, locked before any Stage 1/2 GPU execution)",
        "authorization_state": {
            "stage0_local_cpu": "COMPLETED",
            "stage1_remote_gpu": "PENDING_PLANNER_AND_USER_GO",
            "stage2_remote_gpu": "PENDING_STAGE1_LOCK",
            "archived_v01_d1_d4_status": "SUPERSEDED_BY_V1_STUDY (29M v0.1 records remain ARCHIVED_UNEXECUTED)",
        },
        "compute_and_lease": {
            "host": "seeta-neobert (4x MTT S4000, 48 GiB each)",
            "lease_deadline_utc8": "2027-01-05 19:30:41 UTC+8",
            "isolation_paths": {
                "frozen_cache_root": "/root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499",
                "logs_root": "/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1",
                "l1_archive_root": "/root/autodl-tmp/NeoBERT_archive/ablation_5m_v1",
                "rule": "Never write into 29M v0.1 cache/logs/archive or modify 29M store/DB.",
            },
        },
        "arms": ARMS,
        "config_sha256": config_hashes,
        "artifact_sha256": artifact_hashes,
        "donor_corpus": {
            "checkpoint": corpus_audit["donor_checkpoint"],
            "generation": corpus_audit["donor_generation"],
            "train_windows": corpus_audit["windows_train"],
            "val_windows_fixed_panel": corpus_audit["windows_val_fixed_panel"],
            "pre_dropout_valid_tokens_train": corpus_audit["pre_dropout_valid_tokens_train"],
            "est_single_pass_post_dropout_tokens": corpus_audit["est_single_pass_post_dropout_tokens"],
            "max_window_exposure": 4,
            "overlap_status": overlap_audit["overlap_status"],
        },
        "training_contract": {
            "target_budget_B_valid_tokens": 1_000_000_000,
            "seeds_model_and_mask": [42, 43, 44],
            "data_seed_fixed": 42,
            "augment_seed_fixed": 42,
            "bucket_batch_sizes": {"0": 32, "1": 24, "2": 16, "3": 8},
            "gradient_accumulation_steps": 2,
            "mixed_precision": "bf16",
            "schedule_rule": "max_steps = round(B_target / measured_tokens_per_step); scheduler.decay_steps = max_steps; warmup_steps = round(0.05 * max_steps); complete cosine (NO exposure hard stop).",
            "lr_scout_grid": [1.5e-4, 3.0e-4, 5.0e-4, 1.0e-3],
            "lr_scout_budget_tokens": 100_000_000,
            "lr_scout_seed": 42,
            "lr_scout_selection_rule": "Within each arm independently: lowest fixed offline J1-J4 validation JEPA loss passing Panel B health gates (finite grads, skipped_steps ~= 0, no collapse).",
            "degradation_rule": "If Stage 1 wall-clock projection exceeds lease headroom, lower B_target proportionally for ALL 5 arms simultaneously, recompute max_steps/decay_steps, and re-run LR scout if B shifts by >=2x. Never starve slow arms individually.",
            "stage2_execution_order": "Seed-interleaved: seed 42 (A0->A1->B1->B2->C1) -> seed 43 (all 5) -> seed 44 (all 5).",
        },
        "evaluation_contract": {
            "dataset": "PhysioNet EEGMMIDB v1.0.0",
            "dev_subjects": 21,
            "locked_eval_subjects": 84,
            "locked_eval_cv": "5-fold subject-grouped (17, 17, 17, 17, 16)",
            "split_sha256": splits["split_sha256"],
            "component_primary": "student",
            "component_secondary": "teacher_ema",
            "primary_readout": "depth 12 / final_norm (tap 12), valid_mean pooling, L2 logistic regression (train-only StandardScaler, C selected via inner subject-grouped CV), readout seeds {42, 43, 44}",
            "secondary_readouts": ["depth 6 / pre_final_norm (tap 5) valid_mean", "lateralized V1/V4 (exploratory/secondary)"],
            "matched_random_init_control": "Per-arm freshly instantiated random encoder (seeds 42/43/44) reporting both BA_PT and net gain (BA_PT - BA_random).",
            "primary_endpoint": "MI (runs 4,8,12; T1 vs T2) subject-macro Balanced Accuracy on N=84 locked pool, 4 contrasts vs A0_TS, Holm-Bonferroni alpha=0.05 (k=4).",
            "secondary_families": [
                "EC/EO (runs 1 vs 2) subject-macro BA (separate Holm k=4 family)",
                "Cross-montage ladder [64, 32, 19 (STANDARD_19), 8] (both re-referenced sensor drop and valid=False token drop; zero-adaptation primary readout)",
                "Counterfactuals: temporal shuffle, temporal reversal, phase randomization, paired channel perm, signal-only perm, coord-only perm, zero-signal geometry baseline",
                "Pareto efficiency frontier: BA & net gain vs measured wall-clock GPU-hours, tok/s, and peak VRAM",
                "Fixed offline val panel J1-J4 & Panel B layer health (never live val/jepa_loss across arms)",
                "Contingency: BNCI2014_001 Left/Right MI transfer benchmark (pending alias & access audit)",
            ],
            "decision_rules": {
                "unit_of_inference": "canonical subject (N=84); never windows, folds, or seeds",
                "bootstrap": "10,000 paired subject bootstraps, seed 20261225",
                "practical_margin_delta": 0.01,
                "superior": "Bonferroni simultaneous 95% CI lower bound > +0.01 (and Holm p < 0.05)",
                "inferior": "Bonferroni simultaneous 95% CI upper bound < -0.01 (and Holm p < 0.05)",
                "equivalent": "Bonferroni simultaneous 95% CI fully contained in [-0.01, +0.01]",
                "inconclusive": "All other intervals (never equate p > 0.05 with equivalence)",
            },
        },
        "stage1_remote_commands": {
            "freeze_g2499": (
                "python3 scripts/rcist/freeze_training_cache.py "
                "--primary-cache-dir /root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/cache "
                "--primary-output-dir /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run "
                "--target-root /root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499 "
                "--disk-reserve-bytes 161061273600"
            ),
            "microbench_template": (
                "MUSA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 accelerate launch "
                "--config_file conf/accelerate_eeg_musa_4gpu_auto.yaml scripts/train_musa.py "
                "--config <ARM_YAML> --stream-config conf/ablation_5m/stream_frozen_g2499.yaml "
                "--set trainer.max_steps=400 --set scheduler.decay_steps=400 "
                "--set trainer.milestones.enabled=false --set trainer.output_dir=<BENCH_DIR>"
            ),
            "lr_scout_template": (
                "MUSA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 accelerate launch "
                "--config_file conf/accelerate_eeg_musa_4gpu_auto.yaml scripts/train_musa.py "
                "--config <ARM_YAML> --stream-config conf/ablation_5m/stream_frozen_g2499.yaml "
                "--set optimizer.lr=<LR> --set trainer.max_steps=<SCOUT_STEPS> "
                "--set scheduler.decay_steps=<SCOUT_STEPS> --set scheduler.warmup_steps=<SCOUT_WARMUP> "
                "--set trainer.seed=42 --set trainer.output_dir=<SCOUT_DIR>"
            ),
        },
    }

    md_lines = [
        "# NeoBrainBERT-5M 架构消融实验预注册方案（v1）",
        "",
        "> **状态**：Stage 0 本地筹备完成并冻结（零 GPU、零远端改动；未修改 `checkpoints/` 与 `evaluation/protocol_v1/`）。",
        "> **算力与租期**：复用已续租至 `2027-01-05 19:30:41 UTC+8` 的 `seeta-neobert`（4×MTT S4000），全部隔离新目录运行。",
        "> **历史归档关系**：29M v0.1 中的旧 D1–D4 / Stage 0–2 记录继续保持 `ARCHIVED_UNEXECUTED` 原状；本文件为新立版本 `NeoBrainBERT-5M-Ablation-v1`。",
        "",
        "## 1. 五臂定义与精确参数核账",
        "",
        "| 臂 ID | 比较族 | 拓扑结构 | `model_type` | 编码器参数 | 较基线差值 | 配置文件 |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for a in ARMS:
        md_lines.append(
            f"| `{a['id']}` | `{a['family']}` | `{a['layout']}` | `{a['model_type']}` | "
            f"{a['encoder_params']:,} | {a['param_delta_vs_base']:+,} ({a['param_delta_pct']:+.3f}%) | `{a['config']}` |"
        )

    md_lines += [
        "",
        "- **D3 修正说明**：`A1_CONV` 使用新增的 `TemporalConvMixer`（`kind='c'`，`pw-dw(k=7)-SiLU-pw`，`M=384`，全无偏置）**严格替代** `TemporalAttention`，而非旧评审误认的 Conformer 叠加 `conv_kernel=7`。",
        "- **B2 说明**：`ParallelCrissCrossAttention`（`kind='p'`）在 5M `num_heads=4` 下均分为 2 个空间头（3D xyz AxisRoPE）+ 2 个时间头（1D t AxisRoPE），共享 `qkv`/`wo`，禁用通道下标 ACPE。",
        "- **C1 说明**：`LUNAEGNeoBERT(Q=16)` 保持原生 `intermediate_size=768`（+6.320% 参数如实披露），并在 `objectives.py` 中启用 `output_layers=self.depths`（仅解码 3/13 个 tap，数值逐位一致）。",
        "- **不含 Hydra**：第一批排除 Hydra（避免 `fp32` 局部段吞吐及改 gate 结构混杂）。",
        "",
        "## 2. 冻结语料容量与重叠审计摘要",
        "",
        f"- **供体快照**：29M v0.1 终态 gen-`{corpus_audit['donor_generation']}`（`{corpus_audit['donor_checkpoint']}`，{corpus_audit['datasets_total']} 数据集，{corpus_audit['shards_total']:,} 分片）。",
        f"- **训练 / 验证窗口**：`{corpus_audit['windows_train']:,}` 训练窗口 / `{corpus_audit['windows_val_fixed_panel']:,}` 固定验证窗口（`ds002778`、`lemon`、`nmt`）。",
        f"- **Token 容量**：dropout 前训练有效 token `{corpus_audit['pre_dropout_valid_tokens_train']:,}`；按 10% `channel_dropout` 折算单遍约 `{corpus_audit['est_single_pass_post_dropout_tokens']:,}`，cap=4 上限约 `{corpus_audit['est_cap4_post_dropout_ceiling_tokens']:,}`。",
        f"- **主预算 `B = 1B` 有效 token**：估计平均曝光约 **{corpus_audit['target_B_mean_exposure_est']:.2f}×**（仅占 cap=4 上限的 {corpus_audit['target_B_fraction_of_cap4_ceiling']*100:.1f}%）。",
        f"- **重叠审计状态**：`{overlap_audit['overlap_status']}`。名称层面无 `eegmmidb`/`physionetmi`/`bnci2014_001`/`bcic_2a` 精确命中，但预训练含 {len(overlap_audit['mi_adjacent_pretrain_datasets'])} 个 MI/BCI 相近数据集且未做信号级去重，故下游结果一律表述为“跨被试/跨数据集迁移”，**禁止宣称 OOD-Unseen**。",
        "",
        "## 3. 锁定划分与功效模拟（N=84 vs N=17）",
        "",
        f"- **Legacy Dev（21 人，仅调读出/排障）**：已与 `evaluation/protocol_v1/splits/p0_1_folds.json` 及 `_select_subjects(105, 42)` 逐人校验一致。",
        f"- **Locked Eval Pool（84 人，5 折 subject-grouped）**：折大小 `{splits['locked_eval_fold_sizes']}`，互斥检查 0 重叠，`split_sha256 = {splits['split_sha256']}`。",
        "- **功效校准**（源自实测 `valid_mean_last`，`SD(C5) = "
        f"{power['empirical_legacy_21_stats']['valid_mean_last']['c5_sd_pp']:.2f} pp`，"
        f"`C5−Random diff_SD = {power['empirical_legacy_21_stats']['valid_mean_last']['paired_diff_sd_pp']:.2f} pp`）：",
        "",
        "| 假设场景 | `N=17` Bonf CI 半宽 (pp) | `N=17` MDE80% Holm-4 (pp) | `N=84` Bonf CI 半宽 (pp) | `N=84` MDE80% Holm-4 (pp) | `N=84` 在 δ=2pp 功效 (single-alt) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in power["inter_arm_pretrained_grid_valid_mean_last"].items():
        md_lines.append(
            f"| 臂间相关 `{v['assumed_rho']:.2f}` (diff SD `{v['implied_paired_diff_sd_pp']:.2f} pp`) | "
            f"±{v['N17_analytical']['bonf_k4_ci95_half_pp']:.2f} | {v['N17_analytical']['mde80_holm_worstcase_pp']:.2f} | "
            f"±{v['N84_analytical']['bonf_k4_ci95_half_pp']:.2f} | {v['N84_analytical']['mde80_holm_worstcase_pp']:.2f} | "
            f"{v['N84_mc_10000']['2.0pp']['power_single_alt_holm_k4']:.3f} |"
        )
    cv = power["conservative_c5_minus_random_sd_valid_mean_last"]
    md_lines += [
        f"| 保守上界 C5−Random SD (`{cv['assumed_diff_sd_pp']:.2f} pp`) | "
        f"±{cv['N17_analytical']['bonf_k4_ci95_half_pp']:.2f} | {cv['N17_analytical']['mde80_holm_worstcase_pp']:.2f} | "
        f"±{cv['N84_analytical']['bonf_k4_ci95_half_pp']:.2f} | {cv['N84_analytical']['mde80_holm_worstcase_pp']:.2f} | "
        f"{cv['N84_mc_10000']['2.0pp']['power_single_alt_holm_k4']:.3f} |",
        "",
        f"- **BNCI2014_001 预案判定**：`{power['bnci2014_001_contingency_recommendation']}`",
        "",
        "## 4. Stage 1 / Stage 2 执行与统计纪律",
        "",
        "- **种子解耦**：所有臂固定 `data.data_seed=42` 与 `data.augment_seed=42`，`trainer.seed ∈ {42, 43, 44}` 仅驱动模型初始化与掩码流。",
        "- **Stage 1（隔离 4×S4000）**：",
        "  1. 硬链构建 gen-2499 冻结缓存（不触碰 29M）：",
        f"     ```bash\n     {prereg['stage1_remote_commands']['freeze_g2499']}\n     ```",
        "  2. 每臂 400 步 bf16 微基准，实测 `valid_tokens/step`、`tok/s`、峰值显存、ZeRO-2 梯度完整性及 L1 `strict_load`；确认 `B1_FULL` 与 `C1_LUNA` 显存/吞吐与 `A1_CONV` grouped Conv1d MUSA 算子正常。",
        "  3. 对称 LR 短跑：`{1.5e-4, 3e-4, 5e-4, 1e-3}` @ 100M tokens（`seed=42`），各臂按固定离线 J1–J4 验证面板 + Panel B 健康门禁各自锁定唯一 LR。",
        "  4. 写入各臂 `max_steps = decay_steps = round(B_target / tokens_per_step)`、`warmup_steps = round(0.05 * max_steps)`，确保完整余弦退火（禁止靠 `exposure_max_valid_tokens` 硬停）。若总时长超出租期余量，所有臂同步等比例下调 `B_target`。",
        "- **Stage 2 主跑**：按 **seed 轮转**（先跑完 `seed 42` 全部 5 臂，再 `seed 43`，再 `seed 44`），导出独立 `CN5_*` L1 bundle。",
        "- **下游锁定评测**：主终点为 MI subject-macro BA（`N=84` 5-fold subject-grouped，depth 12 / `final_norm` / `valid_mean`，每臂配 matched random-init 对照报告 `BA_PT` 与 `BA_PT - BA_random`，Holm `k=4`, `α=0.05`, `δ=1.0 pp`, 10,000 次配对被试 bootstrap `seed=20261225`）。并列报告 EC/EO、跨 montage `[64, 32, 19, 8]`、反事实干预及 `BA vs GPU·hour` 帕累托前沿。",
        "- **产物哈希清单**：",
        "",
    ]
    for k, h in sorted({**config_hashes, **artifact_hashes}.items()):
        md_lines.append(f"  - `{k}`: `{h}`")

    return prereg, "\n".join(md_lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus_audit = build_corpus_capacity_audit()
    overlap_audit = build_source_overlap_audit()
    splits = build_eegmmidb_splits()
    power = build_power_simulation()

    artifact_hashes = {
        "corpus_capacity_audit.json": _write_json(OUT_DIR / "corpus_capacity_audit.json", corpus_audit),
        "source_overlap_audit.json": _write_json(OUT_DIR / "source_overlap_audit.json", overlap_audit),
        "eegmmidb_splits_v1.json": _write_json(OUT_DIR / "eegmmidb_splits_v1.json", splits),
        "power_simulation.json": _write_json(OUT_DIR / "power_simulation.json", power),
    }

    prereg, md = build_preregistration(corpus_audit, overlap_audit, splits, power, artifact_hashes)
    _write_json(OUT_DIR / "preregistration.json", prereg)
    (OUT_DIR / "PREREGISTRATION.md").write_text(md, encoding="utf-8")

    print("Stage 0 artifacts written to", OUT_DIR)
    print("  corpus train windows:", f"{corpus_audit['windows_train']:,}", "pre-dropout tokens:", f"{corpus_audit['pre_dropout_valid_tokens_train']:,}")
    print("  est 1B mean exposure:", corpus_audit["target_B_mean_exposure_est"])
    print("  overlap_status:", overlap_audit["overlap_status"], "MI-adjacent datasets:", len(overlap_audit["mi_adjacent_pretrain_datasets"]))
    print("  EEGMMIDB splits: dev=21, locked_eval=84, folds=", splits["locked_eval_fold_sizes"], "sha=", splits["split_sha256"][:16])
    print("  power valid_mean_last N=84 rho=0.65 MDE80%(k=4):", power["inter_arm_pretrained_grid_valid_mean_last"]["rho_0.65"]["N84_analytical"]["mde80_holm_worstcase_pp"], "pp")
    print("  BNCI2014_001 contingency:", power["bnci2014_001_contingency_recommendation"])


if __name__ == "__main__":
    main()
