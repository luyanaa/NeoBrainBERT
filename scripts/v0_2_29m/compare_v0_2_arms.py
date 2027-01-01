#!/usr/bin/env python3
"""Aggregate & compare NeoBrainBERT-29M v0.2 milestones across arms and baselines.

Reads:
  - ``<in-dir>/baselines/reference_baselines.json`` (optional)
  - ``<in-dir>/milestones/<variant>/*.json``
  - Optional ``--run-status`` JSON(s) (e.g. ``dual_run_summary.json``) for
    exact 3-budget tables (``global_valid_token_draws``,
    ``global_effective_target_token_draws``, ``gpu_hours``).

Outputs:
  - ``<out-prefix>.json``
  - ``<out-prefix>.md``

Statistical rules:
  - Independent unit is canonical subject.
  - 3-seed Random (``random_42/43/44``) averaged per subject via
    ``aggregate_subject_scores`` before paired bootstrap + sign-flip tests.
  - Strictly separates ``native`` (``gamma=1.0``) from ``posthoc_interventions``
    (``posthoc_counterfactual_intervention=True``).
  - Strictly separates ``development`` (BNCI, EEGMMIDB) from ``confirmation``
    (Sleep-EDF, CHB-MIT, Siena).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from neobert.eeg.eval_suite.stats import aggregate_subject_scores
from scripts.ablation_5m.eval_bnci2014_001_matrix import _exact_sign_flip_and_boot

DEFAULT_IN_DIR = REPO_ROOT / "evaluation" / "v0_2_29m"
_LABEL_M_RE = re.compile(r"T29V2_(\d+)M")


def _canonical_milestone_key(payload: Dict[str, Any]) -> str:
    label = str(payload.get("label", ""))
    if label.endswith("_FINAL"):
        return "FINAL"
    m = _LABEL_M_RE.match(label)
    if m:
        return f"{int(m.group(1))}M"
    return label


def _milestone_sort_key(key: str) -> Tuple[int, str]:
    if key == "FINAL":
        return (10**9, key)
    if key.endswith("M") and key[:-1].isdigit():
        return (int(key[:-1]), key)
    return (10**8, key)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _get_random_agg_subj_map(
    baselines: Optional[Dict[str, Any]],
    extractor,
) -> Optional[Dict[str, float]]:
    if not baselines:
        return None
    res = baselines.get("results", {})
    maps: List[Dict[str, float]] = []
    for rk in ("random_42", "random_43", "random_44"):
        if rk not in res:
            continue
        m = extractor(res[rk].get("native", {}).get("modules", {}))
        if m:
            maps.append(m)
    if not maps:
        return None
    return aggregate_subject_scores(maps)


def _pair_stats(a: Optional[Dict[str, float]], b: Optional[Dict[str, float]]) -> Optional[Dict[str, Any]]:
    if not a or not b:
        return None
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    return _exact_sign_flip_and_boot(a, b)


def _subj_mean_pct(m: Optional[Dict[str, float]]) -> Optional[float]:
    if not m:
        return None
    return float(np.mean(list(m.values())) * 100.0)


def _bnci_extract(track: str, tap: str, task: str, readout: str, split: str):
    key = "per_subject_loso" if split == "loso" else "per_subject_te"
    def _fn(mods: Dict[str, Any]) -> Optional[Dict[str, float]]:
        return (
            mods.get("bnci", {})
            .get("tracks", {})
            .get(track, {})
            .get("taps", {})
            .get(tap, {})
            .get(task, {})
            .get(readout, {})
            .get(key)
        )
    return _fn


def _eegm_extract(track: str, readout: str, c_mode: str = "inner_cv"):
    def _fn(mods: Dict[str, Any]) -> Optional[Dict[str, float]]:
        return (
            mods.get("eegmmidb", {})
            .get("tracks", {})
            .get(track, {})
            .get("readouts", {})
            .get(readout, {})
            .get(c_mode, {})
            .get("per_subject_ba")
        )
    return _fn


def _sleep_extract(wmode: str, readout: str, rms_key: str = "rms_0"):
    def _fn(mods: Dict[str, Any]) -> Optional[Dict[str, float]]:
        return (
            mods.get("sleep_edf", {})
            .get("window_modes", {})
            .get(wmode, {})
            .get(readout, {})
            .get(rms_key, {})
            .get("per_subject_ba")
        )
    return _fn


def _seizure_extract(cohort: str, readout: str, rms_key: str = "rms_0"):
    def _fn(mods: Dict[str, Any]) -> Optional[Dict[str, float]]:
        return (
            mods.get("seizure", {})
            .get("cohorts", {})
            .get(cohort, {})
            .get("readouts", {})
            .get(readout, {})
            .get(rms_key, {})
            .get("per_subject_ba")
        )
    return _fn


def _collect_endpoints(
    variants_data: Dict[str, Dict[str, Dict[str, Any]]],
    baselines: Optional[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (dev_rows, conf_rows, posthoc_rows) with paired stats."""
    specs_dev = [
        ("bnci2014_001", "B3_mi_8_30/mid/2cls/R0/loso", _bnci_extract("B3_mi_8_30", "mid_pre_norm", "2cls", "R0_valid_mean", "loso")),
        ("bnci2014_001", "B3_mi_8_30/mid/2cls/R2/loso", _bnci_extract("B3_mi_8_30", "mid_pre_norm", "2cls", "R2_mean_std", "loso")),
        ("bnci2014_001", "B3_mi_8_30/mid/2cls/R6/loso", _bnci_extract("B3_mi_8_30", "mid_pre_norm", "2cls", "R6_latent_csp_lda", "loso")),
        ("bnci2014_001", "B0_native/mid/2cls/R0/loso", _bnci_extract("B0_native", "mid_pre_norm", "2cls", "R0_valid_mean", "loso")),
        ("bnci2014_001", "B0_native/mid/2cls/R2/loso", _bnci_extract("B0_native", "mid_pre_norm", "2cls", "R2_mean_std", "loso")),
        ("bnci2014_001", "B0_native/mid/2cls/R6/loso", _bnci_extract("B0_native", "mid_pre_norm", "2cls", "R6_latent_csp_lda", "loso")),
        ("bnci2014_001", "B6_eog_regressed_native/mid/2cls/R0/loso", _bnci_extract("B6_eog_regressed_native", "mid_pre_norm", "2cls", "R0_valid_mean", "loso")),
        ("bnci2014_001", "B6_eog_regressed_native/mid/2cls/R2/loso", _bnci_extract("B6_eog_regressed_native", "mid_pre_norm", "2cls", "R2_mean_std", "loso")),
        ("eegmmidb", "P2_native/valid_mean_last/inner_cv", _eegm_extract("P2_native", "valid_mean_last", "inner_cv")),
        ("eegmmidb", "P2_native/lateralized_mid/inner_cv", _eegm_extract("P2_native", "lateralized_mid", "inner_cv")),
        ("eegmmidb", "P3_clean_4_40/valid_mean_mid/inner_cv", _eegm_extract("P3_clean_4_40", "valid_mean_mid", "inner_cv")),
        ("eegmmidb", "P3_clean_4_40/valid_mean_last/inner_cv", _eegm_extract("P3_clean_4_40", "valid_mean_last", "inner_cv")),
    ]
    specs_conf = [
        ("confirmation", "sleep_edf", "chunk_15s/valid_mean_mid_last/rms_0", _sleep_extract("chunk_15s", "valid_mean_mid_last", "rms_0")),
        ("confirmation", "sleep_edf", "native/valid_mean_mid_last/rms_0", _sleep_extract("native", "valid_mean_mid_last", "rms_0")),
        ("confirmation", "sleep_edf", "chunk_15s/valid_mean_mid_last/rms_1", _sleep_extract("chunk_15s", "valid_mean_mid_last", "rms_1")),
        ("confirmation_pilot", "chb_mit", "valid_mean_mid_last/rms_0", _seizure_extract("chb_mit", "valid_mean_mid_last", "rms_0")),
        ("confirmation_pilot", "siena", "valid_mean_mid_last/rms_0", _seizure_extract("siena", "valid_mean_mid_last", "rms_0")),
    ]

    def _build_native_rows(specs, default_role: Optional[str] = None) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for item in specs:
            if default_role is not None:
                ds_name, ep_name, ext_fn = item
                role = default_role
            else:
                role, ds_name, ep_name, ext_fn = item
            rnd_map = _get_random_agg_subj_map(baselines, ext_fn)
            rnd_ba = _subj_mean_pct(rnd_map)
            for variant, by_mk in sorted(variants_data.items()):
                step0_pl = by_mk.get("0M")
                for mk in sorted(by_mk, key=_milestone_sort_key):
                    pl = by_mk[mk]
                    meta = pl.get("bundle_meta") or {}
                    for comp, cdata in sorted(pl.get("results", {}).items()):
                        native_mods = cdata.get("native", {}).get("modules", {})
                        smap = ext_fn(native_mods)
                        if smap is None:
                            continue
                        s0_map = None
                        if step0_pl is not None and mk != "0M":
                            s0_res = step0_pl.get("results", {})
                            s0_comp = s0_res.get("student") or s0_res.get(comp)
                            if s0_comp is not None:
                                s0_map = ext_fn(s0_comp.get("native", {}).get("modules", {}))
                        row: Dict[str, Any] = {
                            "benchmark_role": role,
                            "overlap_status": "unresolved",
                            "posthoc_counterfactual_intervention": False,
                            "dataset": ds_name,
                            "endpoint": ep_name,
                            "variant": variant,
                            "milestone": mk,
                            "step": meta.get("step"),
                            "valid_tokens": meta.get("valid_tokens"),
                            "fresh_valid_tokens": meta.get("fresh_valid_tokens"),
                            "component": comp,
                            "ba_pct": _subj_mean_pct(smap),
                            "random_3seed_ba_pct": rnd_ba,
                            "delta_vs_random": _pair_stats(smap, rnd_map),
                            "delta_vs_step0": _pair_stats(smap, s0_map),
                        }
                        rows.append(row)
        return rows

    dev_rows = _build_native_rows(specs_dev, default_role="development")
    conf_rows = _build_native_rows(specs_conf, default_role=None)

    # Strictly separated post-hoc counterfactual rows (W_gamma - native)
    posthoc_rows: List[Dict[str, Any]] = []
    ph_specs = [("development", d, e, fn) for d, e, fn in specs_dev] + list(specs_conf)
    for role, ds_name, ep_name, ext_fn in ph_specs:
            for variant, by_mk in sorted(variants_data.items()):
                for mk in sorted(by_mk, key=_milestone_sort_key):
                    pl = by_mk[mk]
                    meta = pl.get("bundle_meta") or {}
                    for comp, cdata in sorted(pl.get("results", {}).items()):
                        native_map = ext_fn(cdata.get("native", {}).get("modules", {}))
                        for rname, ph_data in sorted(cdata.get("posthoc_interventions", {}).items()):
                            ph_map = ext_fn(ph_data.get("modules", {}))
                            if ph_map is None:
                                continue
                            posthoc_rows.append(
                                {
                                    "benchmark_role": role,
                                    "overlap_status": "unresolved",
                                    "posthoc_counterfactual_intervention": True,
                                    "regime": rname,
                                    "gamma": ph_data.get("gamma"),
                                    "dataset": ds_name,
                                    "endpoint": ep_name,
                                    "variant": variant,
                                    "milestone": mk,
                                    "step": meta.get("step"),
                                    "component": comp,
                                    "posthoc_ba_pct": _subj_mean_pct(ph_map),
                                    "native_ba_pct": _subj_mean_pct(native_map),
                                    "delta_posthoc_minus_native": _pair_stats(ph_map, native_map),
                                }
                            )
    return dev_rows, conf_rows, posthoc_rows


def _collect_guard_minus_safe(variants_data: Dict[str, Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if "safe" not in variants_data or "guard" not in variants_data:
        return []
    shared_mks = sorted(set(variants_data["safe"]) & set(variants_data["guard"]), key=_milestone_sort_key)
    specs = [
        ("development", "bnci2014_001", "B3_mi_8_30/mid/2cls/R0/loso", _bnci_extract("B3_mi_8_30", "mid_pre_norm", "2cls", "R0_valid_mean", "loso")),
        ("development", "bnci2014_001", "B3_mi_8_30/mid/2cls/R2/loso", _bnci_extract("B3_mi_8_30", "mid_pre_norm", "2cls", "R2_mean_std", "loso")),
        ("development", "bnci2014_001", "B3_mi_8_30/mid/2cls/R6/loso", _bnci_extract("B3_mi_8_30", "mid_pre_norm", "2cls", "R6_latent_csp_lda", "loso")),
        ("development", "bnci2014_001", "B0_native/mid/2cls/R0/loso", _bnci_extract("B0_native", "mid_pre_norm", "2cls", "R0_valid_mean", "loso")),
        ("development", "eegmmidb", "P2_native/valid_mean_last/inner_cv", _eegm_extract("P2_native", "valid_mean_last", "inner_cv")),
        ("development", "eegmmidb", "P2_native/lateralized_mid/inner_cv", _eegm_extract("P2_native", "lateralized_mid", "inner_cv")),
        ("confirmation", "sleep_edf", "chunk_15s/valid_mean_mid_last/rms_0", _sleep_extract("chunk_15s", "valid_mean_mid_last", "rms_0")),
        ("confirmation_pilot", "chb_mit", "valid_mean_mid_last/rms_0", _seizure_extract("chb_mit", "valid_mean_mid_last", "rms_0")),
        ("confirmation_pilot", "siena", "valid_mean_mid_last/rms_0", _seizure_extract("siena", "valid_mean_mid_last", "rms_0")),
    ]
    out: List[Dict[str, Any]] = []
    for mk in shared_mks:
        s_pl = variants_data["safe"][mk]
        g_pl = variants_data["guard"][mk]
        for comp in sorted(set(s_pl.get("results", {})) & set(g_pl.get("results", {}))):
            s_mods = s_pl["results"][comp].get("native", {}).get("modules", {})
            g_mods = g_pl["results"][comp].get("native", {}).get("modules", {})
            for role, ds_name, ep_name, ext_fn in specs:
                sm = ext_fn(s_mods)
                gm = ext_fn(g_mods)
                if sm is None or gm is None:
                    continue
                out.append(
                    {
                        "benchmark_role": role,
                        "milestone": mk,
                        "component": comp,
                        "dataset": ds_name,
                        "endpoint": ep_name,
                        "guard_ba_pct": _subj_mean_pct(gm),
                        "safe_ba_pct": _subj_mean_pct(sm),
                        "guard_minus_safe": _pair_stats(gm, sm),
                    }
                )
    return out


def _collect_spectral_and_gram(variants_data: Dict[str, Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for variant, by_mk in sorted(variants_data.items()):
        for mk in sorted(by_mk, key=_milestone_sort_key):
            pl = by_mk[mk]
            meta = pl.get("bundle_meta") or {}
            for comp, cdata in sorted(pl.get("results", {}).items()):
                mods = cdata.get("native", {}).get("modules", {})
                w1 = mods.get("w123", {}).get("w1")
                gb3 = mods.get("gram", {}).get("B3_mi_8_30")
                gb0 = mods.get("gram", {}).get("B0_native")
                if not w1 and not gb3 and not gb0:
                    continue
                row: Dict[str, Any] = {
                    "variant": variant,
                    "milestone": mk,
                    "step": meta.get("step"),
                    "valid_tokens": meta.get("valid_tokens"),
                    "fresh_valid_tokens": meta.get("fresh_valid_tokens"),
                    "component": comp,
                    "w1_pr": None if not w1 else w1.get("participation_ratio"),
                    "w1_erank": None if not w1 else w1.get("erank"),
                    "w1_top1_pct": None if not w1 else w1.get("top1_energy_share", 0.0) * 100.0,
                    "w1_dc_pct": None if not w1 else w1.get("freq_band_shares", {}).get("dc_0Hz", 0.0) * 100.0,
                    "w1_edge_pct": None if not w1 else w1.get("edge_energy_share", 0.0) * 100.0,
                    "gram_b3_key": None if not gb3 else {
                        k: gb3["key_depths"][k]["frob_cos"]["mean"]
                        for k in ("D2a_stem_pre_norm", "D2b_stem_post_norm", "D4_mid_block5", "D5b_final_norm")
                        if k in gb3.get("key_depths", {})
                    },
                    "gram_b0_key": None if not gb0 else {
                        k: gb0["key_depths"][k]["frob_cos"]["mean"]
                        for k in ("D2a_stem_pre_norm", "D2b_stem_post_norm", "D4_mid_block5", "D5b_final_norm")
                        if k in gb0.get("key_depths", {})
                    },
                    "branch_rms_b0": None if not gb0 else gb0.get("branch_energy"),
                }
                rows.append(row)
    return rows


def _fmt_num(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _fmt_delta(st: Optional[Dict[str, Any]]) -> str:
    if not st:
        return "—"
    return f"{st['delta_pp']:+.2f} pp (p={st['p_exact_flip']:.4f})"


def render_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# NeoBrainBERT-29M v0.2 Milestone Comparison Report",
        "",
        "> **Governance & Provenance Banner**",
        "> - `overlap_status = unresolved` (see `evaluation/v0_2_29m/OVERLAP_AUDIT_29M_V0_2.md`; **never** claim `OOD-Unseen`).",
        "> - **Development benchmarks**: `BNCI2014_001`, `EEGMMIDB` (used repeatedly in design diagnostics).",
        "> - **Confirmation benchmark**: `Sleep-EDF-20` (`confirmation`).",
        "> - **Confirmation pilots**: 3-patient `CHB-MIT` (`chb01,02,03`) and 3-patient `Siena` (`PN00,05,09`) are tagged `confirmation_pilot`; remaining patients are reserved for true independent confirmation.",
        "> - **Strict separation**: Native (`gamma=1.0`) tables NEVER mix with post-hoc counterfactual `W_gamma < 1.0` interventions.",
        "",
    ]

    budgets = summary.get("run_budgets")
    if budgets:
        lines += ["## 0. Three-Budget Accounting", "", "```json", json.dumps(budgets, indent=2, sort_keys=True), "```", ""]

    lines += [
        "## 1. Spectral Evolution (`W1`) & Key-Depth Gram Similarity (`D2a / D2b / D4 / D5b`)",
        "",
        "| Variant | Milestone | Comp | `PR` | `erank` | `top1%` | `dc%` | `edge%` | B3 `D2a/D2b/D4/D5b` | B0 `D2a/D2b/D4/D5b` |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in summary["spectral_and_gram"]:
        def _gk(d):
            if not d:
                return "—"
            return "/".join(f"{d.get(k, float('nan')):.3f}" for k in ("D2a_stem_pre_norm", "D2b_stem_post_norm", "D4_mid_block5", "D5b_final_norm"))
        lines.append(
            f"| `{r['variant']}` | `{r['milestone']}` | `{r['component']}` | {_fmt_num(r['w1_pr'])} | "
            f"{_fmt_num(r['w1_erank'], 1)} | {_fmt_num(r['w1_top1_pct'], 1)} | {_fmt_num(r['w1_dc_pct'], 2)} | "
            f"{_fmt_num(r['w1_edge_pct'], 1)} | {_gk(r['gram_b3_key'])} | {_gk(r['gram_b0_key'])} |"
        )
    lines.append("")

    for heading, key in (
        ("## 2. Development Benchmarks (`BNCI2014_001`, `EEGMMIDB`) — Native Only", "development_native"),
        ("## 3. Confirmation (`Sleep-EDF-20`) & Confirmation Pilots (3-pat `CHB-MIT`, `Siena`) — Native Only", "confirmation_native"),
    ):
        lines += [
            heading,
            "",
            "| Dataset | Endpoint | Variant | Milestone | Comp | BA% | Rnd3% | `Δ vs Rnd3` | `Δ vs Step0` |",
            "|---|---|---|---|---|---:|---:|---|---|",
        ]
        for r in summary[key]:
            lines.append(
                f"| `{r['dataset']}` | `{r['endpoint']}` | `{r['variant']}` | `{r['milestone']}` | `{r['component']}` | "
                f"{_fmt_num(r['ba_pct'])} | {_fmt_num(r['random_3seed_ba_pct'])} | {_fmt_delta(r['delta_vs_random'])} | {_fmt_delta(r['delta_vs_step0'])} |"
            )
        lines.append("")

    if summary["guard_minus_safe"]:
        lines += [
            "## 4. Matched-Milestone `Guard − Safe` (Native Only)",
            "",
            "| Role | Milestone | Comp | Dataset | Endpoint | Guard% | Safe% | `Guard − Safe` |",
            "|---|---|---|---|---|---:|---:|---|",
        ]
        for r in summary["guard_minus_safe"]:
            lines.append(
                f"| `{r['benchmark_role']}` | `{r['milestone']}` | `{r['component']}` | `{r['dataset']}` | `{r['endpoint']}` | "
                f"{_fmt_num(r['guard_ba_pct'])} | {_fmt_num(r['safe_ba_pct'])} | {_fmt_delta(r['guard_minus_safe'])} |"
            )
        lines.append("")

    lines += [
        "## 5. Post-Hoc Spectral Interventions (`gamma < 1.0`) — Counterfactual Only",
        "",
        "> Strictly tagged `posthoc_counterfactual_intervention=True`. NEVER rank fairly as native architectures.",
        "",
        "| Role | Regime | Dataset | Endpoint | Variant | Milestone | Comp | PostHoc% | Native% | `Δ (PostHoc − Native)` |",
        "|---|---|---|---|---|---|---|---:|---:|---|",
    ]
    for r in summary["posthoc_interventions"]:
        lines.append(
            f"| `{r['benchmark_role']}` | `{r['regime']}` | `{r['dataset']}` | `{r['endpoint']}` | `{r['variant']}` | "
            f"`{r['milestone']}` | `{r['component']}` | {_fmt_num(r['posthoc_ba_pct'])} | {_fmt_num(r['native_ba_pct'])} | {_fmt_delta(r['delta_posthoc_minus_native'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_comparison(
    in_dir: Path,
    *,
    run_status_paths: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    base_path = in_dir / "baselines" / "reference_baselines.json"
    baselines = json.loads(base_path.read_text(encoding="utf-8")) if base_path.is_file() else None

    variants_data: Dict[str, Dict[str, Dict[str, Any]]] = {}
    ms_root = in_dir / "milestones"
    if ms_root.is_dir():
        for vdir in sorted(p for p in ms_root.iterdir() if p.is_dir()):
            v_map: Dict[str, Dict[str, Any]] = {}
            for jf in sorted(vdir.glob("*.json")):
                pl = json.loads(jf.read_text(encoding="utf-8"))
                mk = _canonical_milestone_key(pl)
                v_map[mk] = pl
            if v_map:
                variants_data[vdir.name] = v_map

    dev_rows, conf_rows, ph_rows = _collect_endpoints(variants_data, baselines)
    budgets = None
    if run_status_paths:
        budgets = {str(p.name): json.loads(p.read_text(encoding="utf-8")) for p in run_status_paths if p.is_file()}

    return {
        "schema": "neobrainbert-29m-v0-2-comparison/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "overlap_status": "unresolved",
        "has_baselines": baselines is not None,
        "variants_present": sorted(variants_data.keys()),
        "run_budgets": budgets,
        "spectral_and_gram": _collect_spectral_and_gram(variants_data),
        "development_native": dev_rows,
        "confirmation_native": conf_rows,
        "guard_minus_safe": _collect_guard_minus_safe(variants_data),
        "posthoc_interventions": ph_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_IN_DIR / "V0_2_MILESTONE_COMPARISON")
    parser.add_argument("--run-status", type=Path, nargs="*", default=None)
    args = parser.parse_args()

    summary = build_comparison(args.in_dir, run_status_paths=args.run_status)
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    _write_json_atomic(out_json, summary)
    out_md.write_text(render_markdown(summary), encoding="utf-8")
    print(f"[compare] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
