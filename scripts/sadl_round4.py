"""Round-4 functional attribution driver. Run via python -m scripts.sadl_round4.

No training. Inference-time weight surgery on the matched Tiny F0 step-500
checkpoints (S0 and S3-d75) plus fixed linear readouts:

- P0-1 2x2 stem/encoder interchange x {raw, scale, procrustes} interfaces
- P0-2 stem branch-level interchange (fixed S0 encoder)
- P0-3 stem spectral Jacobian + end-to-end narrowband injection response
- P0-4 AdamW single-step functional attribution (chi metrics)
- P0-5 frozen-readout probe gain curves across all taps
- P1-1 fixed vs refit readout separation (folded into the probe evaluation)

Data protocol reuses round 3 exactly: build_pretrain_dataloaders with
augment={} val_batch_size=8 bucket_batch_sizes=8 seed=SEED+2; first 128 train
batches are calibration, first 32 val batches evaluation. Token sampling uses
CPU generators so results are device-independent.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml

from neobert.eeg.capacity import excitation_capacity, transmission_capacity
from neobert.eeg.pipeline import build_pretrain_dataloaders
from scripts import sadl_interchange as ix
from scripts import sadl_pilot as pilot
from scripts import sadl_routing as routing
from scripts.sadl_transmission import _batch_parts, _finite, TARGET_GROUPS, TARGET_SLICES

SEED = 42
CAL_BATCHES = 128
EV_BATCHES = 32
MAX_TOKENS = 4096
INTERFACE_QUOTA = 8192
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

INTERCHANGE_ARMS = ("S0", "d75")
SNAPSHOTS = {
    "S0": "S0_0500.pt",
    "d75": "S3-d75_0500.pt",
}
BRANCH_DONORS = {
    "B0": {},
    "B1": {"fft": "d75"},
    "B2": {"conv": "d75"},
    "B3": {"conv": "d75", "fft": "d75"},
    "B4": {"linear": "d75"},
    "B5": {"norm": "d75"},
    "B6": {"linear": "d75", "conv": "d75", "fft": "d75", "norm": "d75"},
}
# transmission pairs: consecutive depth chain plus stem->last endpoints
DEPTH_CHAIN = ("stem", "block0", "block1", "block2", "block3", "block4", "block5", "last")


def finite_or_none(value) -> Optional[float]:
    return _finite(value) if value is not None else None


def capacity_metrics(cal: Dict[str, Any], ev: Dict[str, Any], taps: Sequence[str]) -> Dict[str, Any]:
    """Excitation, energy fractions and depth-chain transmission per tap."""
    out: Dict[str, Any] = {"taps": {}, "transmission": {}, "split": "evaluation"}
    for name in taps:
        rows = ev["rows"][name]
        entry = {
            "sample_count": 0 if rows is None else int(rows.shape[0]),
            "excitation": None,
            "temporal_excitation": None,
            "spatial_excitation": None,
        }
        if rows is not None and rows.shape[0] >= 2 and bool(torch.isfinite(rows).all()):
            entry["excitation"] = finite_or_none(excitation_capacity(rows))
        for key, res in (("temporal_excitation", "res_t"), ("spatial_excitation", "res_s")):
            rows_r = ev[res][name]
            if rows_r is not None and rows_r.shape[0] >= 2 and bool(torch.isfinite(rows_r).all()):
                entry[key] = finite_or_none(excitation_capacity(rows_r))
        energy = ev["energy"][name]
        total = energy["total"]
        if total > 1e-12 and math.isfinite(total):
            entry["temporal_energy_fraction"] = finite_or_none(max(0.0, min(1.0, energy["temporal"] / total)))
            entry["spatial_energy_fraction"] = finite_or_none(max(0.0, min(1.0, energy["spatial"] / total)))
        else:
            entry["temporal_energy_fraction"] = entry["spatial_energy_fraction"] = None
        out["taps"][name] = entry
    chain = list(zip(DEPTH_CHAIN[:-1], DEPTH_CHAIN[1:])) + [("stem", "last"), ("stem", "block2"), ("block2", "last")]
    for src, dst in chain:
        h, z = ev["rows"].get(src), ev["rows"].get(dst)
        value = None
        if (
            h is not None and z is not None
            and h.shape[0] >= 2 and h.shape == z.shape
            and bool(torch.isfinite(h).all()) and bool(torch.isfinite(z).all())
        ):
            value = finite_or_none(transmission_capacity(h, z))
        out["transmission"][f"{src}_to_{dst}"] = value
    return out


def align_labels(
    collects_meta: List[Dict[str, Any]],
    labels_cal: List[Dict[str, Any]],
    labels_ev: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    return labels_cal, labels_ev


def _pool_select(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return features[mask]


def probe_suite(
    cal: Dict[str, Any],
    ev: Dict[str, Any],
    labels_cal: List[Dict[str, Any]],
    labels_ev: List[Dict[str, Any]],
    taps: Sequence[str],
    reference: Optional[Dict[str, Dict[str, Any]]] = None,
    predictions_out: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Classification + physiology probes for every tap.

    ``reference``: optional fitted reference-readout bundle (from the S0/S0
    raw configuration). When given, each tap also reports the fixed-readout
    evaluation (no refit, no rescaling) alongside the refit numbers, which
    separates coordinate displacement from information content.
    """
    cls_cal = ix.contrast_labels(labels_cal)
    cls_ev = ix.contrast_labels(labels_ev)
    report: Dict[str, Any] = {"taps": {}, "contrasts": {}}
    for name in ix.CONTRASTS:
        pos, neg = ix.CONTRASTS[name]
        yc, ye = cls_cal[name], cls_ev[name]
        report["contrasts"][name] = {
            "positive": sorted(pos), "negative": sorted(neg),
            "n_cal": int(torch.isfinite(yc).sum()), "n_eval": int(torch.isfinite(ye).sum()),
            "cal_pos": int((yc == 1).sum()), "eval_pos": int((ye == 1).sum()),
            "noise_note": None if name == "ec_vs_eo" else (
                "run-level labels only: 15s windows span trials and rest, "
                "treat as exploratory"
            ),
        }
    for tap in taps:
        tap_report: Dict[str, Any] = {"classification": {}, "physiology": {}}
        for pool in ("mean", "lateralized"):
            x_cal = cal["features"][tap][pool]
            x_ev = ev["features"][tap][pool]
            pool_report: Dict[str, Any] = {}
            for name in ix.CONTRASTS:
                yc, ye = cls_cal[name], cls_ev[name]
                mc = torch.isfinite(yc)
                me = torch.isfinite(ye)
                if int(mc.sum()) < 8 or int(me.sum()) < 4 or len(set(yc[mc].tolist())) < 2:
                    pool_report[name] = {"auc": None, "accuracy": None, "pearson": None, "refit": True}
                    continue
                model = ix.ridge_fit(x_cal[mc], yc[mc, None])
                metrics = ix.classification_metrics(model, x_ev[me], ye[me])
                metrics["refit"] = True
                if predictions_out is not None:
                    scores = ix.ridge_apply(model, x_ev)
                    predictions_out[f"cls|{tap}|{pool}|{name}|refit"] = scores.squeeze(1).float()
                    predictions_out[f"cls|{tap}|{pool}|{name}|mask"] = me.float()
                    predictions_out[f"cls|{tap}|{pool}|{name}|labels"] = ye.float()
                if reference is not None and pool in reference.get(tap, {}).get("classification", {}):
                    ref_entry = reference[tap]["classification"][pool].get(name)
                    if ref_entry is None:
                        pool_report[name] = metrics
                        continue
                    ref_model = ref_entry["model"]
                    fixed = ix.classification_metrics(ref_model, x_ev[me], ye[me])
                    metrics["fixed_readout"] = fixed
                    metrics["fixed_minus_refit_auc"] = (
                        None if fixed["auc"] is None or metrics["auc"] is None
                        else fixed["auc"] - metrics["auc"]
                    )
                pool_report[name] = metrics
            tap_report["classification"][pool] = pool_report
        report["taps"][tap] = tap_report
    # layer-alone vs stem-alone classification gain (replacement readout)
    cls_gain: Dict[str, Any] = {}
    for pool in ("mean", "lateralized"):
        pool_cls: Dict[str, Any] = {}
        for name in ix.CONTRASTS:
            stem_auc = report["taps"]["stem"]["classification"][pool].get(name, {}).get("auc")
            rows: Dict[str, Any] = {}
            for tap in taps:
                if tap == "stem":
                    continue
                auc = report["taps"][tap]["classification"][pool].get(name, {}).get("auc")
                if auc is None or stem_auc is None:
                    continue
                rows[tap] = {"auc": auc, "stem_auc": stem_auc, "delta_auc": auc - stem_auc}
            pool_cls[name] = rows
        cls_gain[pool] = pool_cls
    report["classification_gain"] = cls_gain
    # physiology probes via the shared closed-form ridge (refit per config)
    report["physiology"] = ix.compare_decodability(cal, ev, taps)
    if predictions_out is not None:
        y_cal, y_eval = cal["targets"], ev["targets"]
        for tap in taps:
            for pool in ("mean", "lateralized"):
                x_cal = cal["features"][tap][pool]
                x_ev = ev["features"][tap][pool]
                for group, components in TARGET_GROUPS:
                    sl = TARGET_SLICES[group]
                    mc = torch.isfinite(y_cal[:, sl]).all(dim=1) & torch.isfinite(x_cal).all(dim=1)
                    me = torch.isfinite(y_eval[:, sl]).all(dim=1) & torch.isfinite(x_ev).all(dim=1)
                    if int(mc.sum()) < 2 or int(me.sum()) < 2:
                        continue
                    model = ix.ridge_fit(x_cal[mc], y_cal[mc][:, sl])
                    pred = ix.ridge_apply(model, x_ev)
                    # subject-level bootstrap consumes per-window residuals;
                    # store predictions and validity jointly
                    key = f"phys|{tap}|{pool}|{group}"
                    predictions_out[key + "|pred"] = pred.float()
                    predictions_out[key + "|target"] = y_eval[:, sl].float()
                    predictions_out[key + "|mask"] = me.float()
                    predictions_out[key + "|ymean"] = model["y_mean"].float().reshape(-1)

    # fixed-readout physiology: apply the reference configuration's readouts
    # verbatim (weights and calibration scaling) to this config's features.
    if reference is not None:
        y_eval = ev["targets"]
        fixed_physio: Dict[str, Any] = {}
        for tap in taps:
            tap_fixed: Dict[str, Any] = {}
            for pool in ("mean", "lateralized"):
                x_ev = ev["features"][tap][pool]
                pool_fixed: Dict[str, Any] = {}
                ref_models = reference.get(tap, {}).get("physiology", {}).get(pool, {})
                for group, ref in ref_models.items():
                    sl = ref["slice"]
                    mask = torch.isfinite(y_eval[:, sl]).all(dim=1) & torch.isfinite(x_ev).all(dim=1)
                    if int(mask.sum()) < 2:
                        pool_fixed[group] = {"r2": None}
                        continue
                    pred = ix.ridge_apply(ref["model"], x_ev[mask])
                    r2s = ix.r2_scores(pred, y_eval[mask][:, sl], ref["model"]["y_mean"])
                    finite = [v for v in r2s if v is not None]
                    pool_fixed[group] = {
                        "r2": float(sum(finite) / len(finite)) if finite else None,
                        "r2_components": r2s,
                        "n_eval": int(mask.sum()),
                    }
                tap_fixed[pool] = pool_fixed
            fixed_physio[tap] = tap_fixed
        report["physiology_fixed_readout"] = fixed_physio

    # augmentation gain curve: joint [stem, tap] readout vs stem alone.
    # delta_R2_l = R2(Y|H0,Hl) - R2(Y|H0) measures what layer l adds over the
    # stem under identical readout capacity scaling and split control. It is
    # NOT conditional mutual information.
    y_cal, y_eval = cal["targets"], ev["targets"]
    gain: Dict[str, Any] = {"note": "joint ridge on concatenated [stem, tap] pooled features minus stem-only; controlled readout capacity/split, not conditional mutual information"}
    for pool in ("mean", "lateralized"):
        stem_cal = cal["features"]["stem"][pool]
        stem_ev = ev["features"]["stem"][pool]
        pool_gain: Dict[str, Any] = {}
        for group, components in TARGET_GROUPS:
            sl = TARGET_SLICES[group]
            mc = torch.isfinite(y_cal[:, sl]).all(dim=1) & torch.isfinite(stem_cal).all(dim=1)
            me = torch.isfinite(y_eval[:, sl]).all(dim=1) & torch.isfinite(stem_ev).all(dim=1)
            if int(mc.sum()) < 2 or int(me.sum()) < 2:
                continue
            base_model = ix.ridge_fit(stem_cal[mc], y_cal[mc][:, sl])
            base_pred = ix.ridge_apply(base_model, stem_ev[me])
            base_r2 = ix.r2_scores(base_pred, y_eval[me][:, sl], base_model["y_mean"])
            base_mean = _finite(sum(v for v in base_r2 if v is not None) / max(1, len([v for v in base_r2 if v is not None])))
            tap_rows: Dict[str, Any] = {}
            for tap in taps:
                if tap == "stem":
                    continue
                x_cal = cal["features"][tap][pool]
                x_ev = ev["features"][tap][pool]
                mcj = mc & torch.isfinite(x_cal).all(dim=1)
                mej = me & torch.isfinite(x_ev).all(dim=1)
                if int(mcj.sum()) < 2 or int(mej.sum()) < 2:
                    continue
                joint_cal = torch.cat([stem_cal[mcj], x_cal[mcj]], dim=1)
                joint_ev = torch.cat([stem_ev[mej], x_ev[mej]], dim=1)
                jm = ix.ridge_fit(joint_cal, y_cal[mcj][:, sl])
                jp = ix.ridge_apply(jm, joint_ev)
                jr2 = ix.r2_scores(jp, y_eval[mej][:, sl], jm["y_mean"])
                finite = [v for v in jr2 if v is not None]
                if not finite or base_mean is None:
                    continue
                joint_mean = float(sum(finite) / len(finite))
                tap_rows[tap] = {
                    "stem_only_r2": base_mean,
                    "joint_r2": joint_mean,
                    "delta_r2": joint_mean - base_mean,
                    "n_cal": int(mcj.sum()), "n_eval": int(mej.sum()),
                }
            pool_gain[group] = tap_rows
        gain[pool] = pool_gain
    report["augmentation_gain"] = gain
    return report


def fit_reference_readouts(
    cal: Dict[str, Any],
    labels_cal: List[Dict[str, Any]],
    taps: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Reference ridge readouts (fit on the S0/S0 raw calibration features).

    Stores both classification and physiology models plus their target masks
    so fixed-readout evaluation never refits or rescales anything.
    """
    cls_cal = ix.contrast_labels(labels_cal)
    y_cal = cal["targets"]
    out: Dict[str, Dict[str, Any]] = {}
    for tap in taps:
        entry: Dict[str, Any] = {"classification": {}, "physiology": {}}
        for pool in ("mean", "lateralized"):
            x_cal = cal["features"][tap][pool]
            pool_models: Dict[str, Any] = {}
            for name in ix.CONTRASTS:
                yc = cls_cal[name]
                mc = torch.isfinite(yc)
                if int(mc.sum()) < 8 or len(set(yc[mc].tolist())) < 2:
                    continue
                pool_models[name] = {"model": ix.ridge_fit(x_cal[mc], yc[mc, None])}
            entry["classification"][pool] = pool_models
            physio_models: Dict[str, Any] = {}
            for group, components in TARGET_GROUPS:
                sl = TARGET_SLICES[group]
                mask = torch.isfinite(y_cal[:, sl]).all(dim=1) & torch.isfinite(x_cal).all(dim=1)
                if int(mask.sum()) < 2:
                    continue
                physio_models[group] = {
                    "model": ix.ridge_fit(x_cal[mask], y_cal[mask][:, sl]),
                    "slice": sl,
                }
            entry["physiology"][pool] = physio_models
        out[tap] = entry
    return out


def evaluate_config(
    name: str,
    trunk,
    cal_batches,
    ev_batches,
    labels_cal,
    labels_ev,
    device: str,
    reference=None,
    taps=ix.TAP_KEYS,
    cal_targets=None,
    ev_targets=None,
    predictions_out=None,
) -> Dict[str, Any]:
    """One forward pass per split; every metric derives from the collection."""
    t0 = time.time()
    cal = ix.collect_features(trunk, cal_batches, device, taps=taps,
                              max_tokens=MAX_TOKENS, seed_offset=13,
                              precomputed_targets=cal_targets)
    ev = ix.collect_features(trunk, ev_batches, device, taps=taps,
                             max_tokens=MAX_TOKENS, seed_offset=997,
                             precomputed_targets=ev_targets)
    result = {
        "capacity": capacity_metrics(cal, ev, taps),
        "capacity_cal": capacity_metrics(cal, cal, taps),
        "probes": probe_suite(cal, ev, labels_cal, labels_ev, taps, reference=reference,
                              predictions_out=predictions_out),
        "counts": {"cal_windows": cal["windows"], "eval_windows": ev["windows"],
                   "sampled_tokens": ev["sampled_tokens"]},
        "seconds": round(time.time() - t0, 2),
    }
    return result, cal, ev


def build_diagnostic_batches(cfg) -> Tuple[list, list, List[int], List[int], List[int], List[int]]:
    """Round-3 data protocol plus per-window uid/subject tracking."""
    data = dict(cfg["data"], augment={}, val_batch_size=8, bucket_batch_sizes=8)
    train_loader, val_loader = build_pretrain_dataloaders(data, seed=SEED + 2)

    def take(loader, count):
        batches, uids, subjects = [], [], []
        for raw in islice(loader, count):
            uids.extend(int(u) for u in raw["window_uids"].tolist())
            subjects.extend(int(s) for s in raw["subject_ids"].tolist())
            # fp16 caching keeps 160 batches within the 8GB RAM budget; every
            # forward upcasts to fp32. Quantization is identical across all
            # round-4 configurations, so internal comparisons are unaffected.
            batches.append({
                "patches": raw["patches"].to(torch.float16),
                "coords": raw["coords"],
                "valid": raw["valid"],
            })
        return batches, uids, subjects

    cal, cal_uids, cal_subjects = take(train_loader, CAL_BATCHES)
    ev, ev_uids, ev_subjects = take(val_loader, EV_BATCHES)
    return cal, ev, cal_uids, ev_uids, cal_subjects, ev_subjects


def spectral_stage(states, cfg, cal_batches, device) -> Dict[str, Any]:
    """P0-3: spectral-path Jacobian and end-to-end narrowband injection."""
    out: Dict[str, Any] = {}
    # token samples from the first calibration batches
    samples: List[torch.Tensor] = []
    for batch in cal_batches[:4]:
        patches, coords, valid = _batch_parts(batch)
        b, t, c, p = patches.shape
        tokens = patches.reshape(b * t * c, p).float()
        flat_valid = valid.reshape(-1)
        samples.append(tokens[flat_valid][:2048])
    samples = torch.cat(samples, dim=0)[:8192]

    for arm in INTERCHANGE_ARMS:
        trunk = ix.instantiate_trunk(cfg["model"], device)
        trunk.load_state_dict(ix.trunk_state_dict(states, arm, arm))
        jac = ix.spectral_sensitivity(trunk.stem, samples, device)
        # end-to-end narrowband injection response, all branches engaged
        resp = injection_response(trunk.stem, samples[:512], device)
        out[arm] = {"spectral_jacobian": jac, "injection_response": resp}
        del trunk
    # deltas
    for key in ("spectral_jacobian", "injection_response"):
        a, b = out["S0"][key], out["d75"][key]
        bands = {}
        for band in a["band_share"]:
            if a["band_share"][band] is not None and b["band_share"][band] is not None:
                bands[band] = b["band_share"][band] - a["band_share"][band]
        out.setdefault("delta_d75_minus_S0", {})[key] = bands
    return out


@torch.no_grad()
def injection_response(stem, samples: torch.Tensor, device: str, sfreq: float = 256.0) -> Dict[str, Any]:
    """End-to-end narrowband response: inject a unit-amplitude sinusoid at each
    FFT bin frequency into the raw patch and measure the relative stem-output
    perturbation. Engages every branch (linear, conv, spectral) and the final
    LayerNorm, answering whether routing changed broadband/amplitude
    sensitivity rather than spectral selectivity alone.
    """
    stem = stem.to(device).eval()
    patch_len = samples.shape[-1]
    n_bins = patch_len // 2 + 1
    t = torch.arange(patch_len, dtype=torch.float32) / sfreq
    tokens = samples[:512].float().to(device)
    base_out = stem(tokens[None])[0]
    h0 = base_out.norm(dim=-1).clamp_min(1e-9)
    responses = torch.zeros(n_bins, dtype=torch.float64)
    for k in range(n_bins):
        fk = k * (sfreq / patch_len)
        sinusoid = torch.sin(2 * math.pi * fk * t).to(device)
        out = stem((tokens + sinusoid[None, :])[None])[0]
        delta = (out - base_out).norm(dim=-1) / h0
        responses[k] = float(delta.mean().cpu().double())
    freqs = torch.arange(n_bins, dtype=torch.float64) * (sfreq / patch_len)
    bands = {
        "delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha_mu": (8.0, 13.0),
        "beta": (13.0, 30.0), "gamma": (30.0, 200.0),
    }
    total = float(responses.sum())
    band_share = {}
    for name, (lo, hi) in bands.items():
        sel = (freqs >= lo) & (freqs < hi)
        band_share[name] = float(responses[sel].sum() / total) if total > 0 else None
    return {
        "response_per_bin": responses.tolist(),
        "freqs_hz": freqs.tolist(),
        "band_share": band_share,
        "tokens": int(tokens.shape[0]),
        "note": (
            "relative stem-output perturbation from a unit-amplitude narrowband "
            "sinusoid injected into the raw patch; end-to-end over all branches; "
            "bins below 4 Hz are poorly resolved at patch_len 128; bin 0 (DC) is "
            "exactly zero since a sinusoid vanishes there, bin 64 is the "
            "alternating Nyquist sinusoid"
        ),
    }


def _noise_sensitivity(trunk, batches, device, noise_sd=0.05, max_batches=4):
    """Relative representation change under fixed-seed input noise."""
    rows = []
    for i, batch in enumerate(batches[:max_batches]):
        patches, coords, valid = _batch_parts(batch)
        patches = patches.float()
        dev_patches = patches.to(device)
        gen = torch.Generator(device="cpu").manual_seed(7919 + i)
        noise = torch.randn(patches.shape, generator=gen).to(device) * noise_sd * patches.std()
        with torch.no_grad():
            h0 = trunk(dev_patches, coords=coords.to(device), mask=None,
                       valid=valid.to(device), grid=None)[-1]
            h1 = trunk(dev_patches + noise, coords=coords.to(device), mask=None,
                       valid=valid.to(device), grid=None)[-1]
        num = (h1 - h0).norm()
        den = h0.norm().clamp_min(1e-9)
        rows.append(float((num / den).cpu()))
    return float(sum(rows) / len(rows))


def adamw_stage(base, cfg, args, states, cal_batches, ev_batches, cal_targets, ev_targets,
                labels_cal, labels_ev, device):
    """P0-4: functional attribution of one AdamW step's routed increment.

    increment = after_full - before, where both are produced by real AdamW
    deepcopy simulations on the same checkpoint/optimizer state/accumulated
    gradients. Reference model = before (base-updated). Injection groups:
    stem, encoder layers 0-2 (round-3 routing), encoder all, full.
    This is a LOCAL single-step linearization at step 500, not the 500-step
    cumulative decomposition.
    """
    from scripts import sadl_updates as upd
    from scripts.sadl_gradients import parameter_group

    out: Dict[str, Any] = {"note": (
        "single-step local effect at step 500, not the cumulative 500-step "
        "decomposition; injection weights w = before + mask_g * (after_full - before); "
        "gradients accumulated on CPU for fidelity, forwards on the run device; "
        "masks/gradients differ from round-3 bitwise (RNG device-dependence) but "
        "are identical across all round-4 variants")}

    # probe-shift needs arm-internal reference readouts fit on the before
    # (base-updated) trunk; built inside the arm loop where calibration
    # features of the reference variant are available.
    taps = ("stem", "block2", "last")
    for arm, snap_name in (("S0", "S0_0500.pt"), ("d75", "S3-d75_0500.pt")):
        t0 = time.time()
        routing_name = "S0" if arm == "S0" else "S3-d75"
        arm_cfg = routing.configuration(base, args.corpus, args.out / "runs",
                                        routing_name, 500, 200, diagnostic=True)
        # gradient fidelity: accumulate on CPU (MPS fp32/fallback capacity ops
        # distort gradients, verified preclip 111 vs reference 0.05)
        trainer, _ = pilot._prepare_arm(arm_cfg, SEED, "cpu", load_train=False)
        snap = torch.load(args.snapshots / snap_name, weights_only=True, map_location="cpu")
        trainer.accelerator.unwrap_model(trainer.objective).load_state_dict(snap["objective"])
        trainer.optimizer.load_state_dict(snap["optimizer"])
        train_batches, _val = routing.diagnostic_data(trainer, arm_cfg)
        obj = trainer.accelerator.unwrap_model(trainer.objective)
        optimizer = trainer.optimizer.optimizer
        groups_map = {p: parameter_group(n) for n, p in obj.named_parameters()}
        name_by_id = {id(p): n for n, p in obj.named_parameters()}
        params = [p for g in optimizer.param_groups for p in g["params"]]
        base_g, extra_g, active = upd.accumulated_gradients(
            obj, train_batches, params, step=500, steps=trainer.max_steps, seed=SEED + 1)
        before, preclip_base = upd._simulate(optimizer, base_g, [None] * len(base_g), trainer.grad_clip)
        after_full, preclip_full = upd._simulate(optimizer, base_g, extra_g, trainer.grad_clip)

        increments: Dict[str, Dict[str, torch.Tensor]] = {}
        group_delta_norm: Dict[str, float] = {}
        group_param_index: Dict[str, list] = {}
        for idx, p in enumerate(params):
            name = name_by_id.get(id(p))
            if name is None or not name.startswith("trunk."):
                continue
            group = groups_map[p]
            key = name[len("trunk."):]
            delta = (after_full[idx] - before[idx]).detach().cpu()
            increments.setdefault(group, {})[key] = delta
            group_param_index.setdefault(group, []).append(idx)
        for group, idxs in group_param_index.items():
            total = math.sqrt(sum(float((after_full[i] - before[i]).square().sum().cpu()) for i in idxs))
            group_delta_norm[group] = total

        # reference trunk (base-updated) state
        ckpt_sd = ix.trunk_state_dict(states, arm, arm)
        base_sd = dict(ckpt_sd)
        for idx, p in enumerate(params):
            name = name_by_id.get(id(p))
            if name is None or not name.startswith("trunk."):
                continue
            base_sd[name[len("trunk."):]] = before[idx].detach().cpu().clone()

        STEM_G = frozenset(("linear", "conv", "fft", "norm"))
        ENC02_G = frozenset(("layer_0", "layer_1", "layer_2"))
        variants = {
            "reference": set(),
            "stem_only": STEM_G,
            "encoder_layers0to2": ENC02_G,
            "encoder_all": "ALL_LAYERS",
            "full": "FULL",
        }
        arm_out: Dict[str, Any] = {
            "active_microbatches": active, "preclip_base": preclip_base,
            "preclip_full": preclip_full,
            "group_increment_norm": group_delta_norm,
            "variants": {},
        }
        ref_features: Dict[str, torch.Tensor] = {}
        ref_pooled: Dict[str, torch.Tensor] = {}
        ref_models: Dict[str, Any] = {}
        for vname, groups in variants.items():
            sd = {k: v.clone() for k, v in base_sd.items()}
            for group, keys in increments.items():
                include = (
                    (groups == "FULL")
                    or (groups == "ALL_LAYERS" and group.startswith("layer_"))
                    or (isinstance(groups, frozenset) and group in groups)
                )
                if include:
                    for key, delta in keys.items():
                        if key in sd:
                            sd[key] = sd[key] + delta
            trunk = ix.instantiate_trunk(cfg["model"], device)
            trunk.load_state_dict(sd)
            ev = ix.collect_features(trunk, ev_batches, device, taps=taps,
                                     max_tokens=4096, seed_offset=997,
                                     precomputed_targets=ev_targets)
            noise = _noise_sensitivity(trunk, ev_batches, device)
            vout: Dict[str, Any] = {
                "noise_sensitivity_rel": noise,
                "taps": {},
            }
            for tap in taps:
                rows = ev["rows"][tap]
                exc = float(excitation_capacity(rows)) if rows is not None and rows.shape[0] >= 2 else None
                entry = {"excitation": exc}
                if vname != "reference":
                    delta = (rows - ref_features[tap]).norm() / math.sqrt(rows.shape[0] * rows.shape[1])
                    entry["delta_h_rms_vs_reference"] = float(delta)
                vout["taps"][tap] = entry
            if vname == "reference":
                ref_features = {tap: ev["rows"][tap] for tap in taps}
                ref_noise = noise
                ref_exc = {tap: vout["taps"][tap]["excitation"] for tap in taps}
            vout["transmission"] = {}
            for src_t, dst_t in (("stem", "block2"), ("block2", "last"), ("stem", "last")):
                h, z = ev["rows"][src_t], ev["rows"][dst_t]
                if h is not None and z is not None and h.shape == z.shape and h.shape[0] >= 2:
                    vout["transmission"][f"{src_t}_to_{dst_t}"] = float(transmission_capacity(h, z))
            # fixed-readout probe prediction shift vs the reference variant:
            # same pooled features, difference of ridge predictions under the
            # reference-fit readout = coordinate displacement per unit scale.
            if vname != "reference" and ref_pooled:
                shift: Dict[str, Any] = {}
                for tap in taps:
                    rows_shift: Dict[str, Any] = {}
                    for cname, mdl in ref_models.get(tap, {}).get("classification", {}).get("mean", {}).items():
                        ref_pred = ix.ridge_apply(mdl["model"], ref_pooled[tap])
                        new_pred = ix.ridge_apply(mdl["model"], ev["features"][tap]["mean"])
                        scale = ref_pred.std().clamp_min(1e-9)
                        rows_shift[cname] = float(((new_pred - ref_pred).abs().mean() / scale).mean())
                    shift[tap] = rows_shift
                vout["fixed_readout_prediction_shift"] = shift
            elif vname == "reference":
                ref_pooled = {tap: ev["features"][tap]["mean"] for tap in taps}
                cal_ref = ix.collect_features(trunk, cal_batches[:16], device, taps=taps,
                                              max_tokens=1024, seed_offset=13,
                                              precomputed_targets=cal_targets[:16])
                # labels are per-window: 16 batches x 8 windows = first 128 entries
                ref_models = fit_reference_readouts(cal_ref, labels_cal[:16 * 8], taps)
                del cal_ref
            arm_out["variants"][vname] = vout
            del trunk, ev, sd
            if device == "mps":
                torch.mps.empty_cache()

        # chi metrics: functional displacement per unit parameter increment
        chi: Dict[str, Any] = {}
        for vname, groups in variants.items():
            if vname == "reference":
                continue
            if groups == "FULL":
                denom = math.sqrt(sum(v ** 2 for v in group_delta_norm.values()))
            elif groups == "ALL_LAYERS":
                denom = math.sqrt(sum(v ** 2 for g, v in group_delta_norm.items() if g.startswith("layer_")))
            else:
                denom = math.sqrt(sum(v ** 2 for g, v in group_delta_norm.items() if g in groups))
            per_tap = {}
            for tap in taps:
                dh = arm_out["variants"][vname]["taps"][tap].get("delta_h_rms_vs_reference")
                per_tap[tap] = (dh / (denom + 1e-12)) if dh is not None else None
            chi[vname] = {
                "increment_norm": denom,
                "chi_per_tap": per_tap,
                "delta_excitation": {
                    tap: (arm_out["variants"][vname]["taps"][tap]["excitation"] - ref_exc[tap])
                    if arm_out["variants"][vname]["taps"][tap]["excitation"] is not None and ref_exc[tap] is not None else None
                    for tap in taps
                },
                "delta_noise_sensitivity": arm_out["variants"][vname]["noise_sensitivity_rel"] - ref_noise,
            }
        arm_out["chi"] = chi
        arm_out["seconds"] = round(time.time() - t0, 2)
        out[arm] = arm_out
        del trainer, obj, optimizer
        if device == "mps":
            torch.mps.empty_cache()
        print(f"[round4]   adamw {arm} done in {arm_out['seconds']}s", flush=True)
    return out


def teacher_stage(base, cfg, args, states, device):
    """P1-2: predictor->teacher cross-losses for interchange hybrids with
    rotation-invariance-separating metrics. Smooth-L1 is NOT rotation
    invariant, so each cell also reports MSE, cosine distance and the
    Procrustes residual of prediction vs teacher rows. Cross cells align the
    teacher rows by the calibration-fitted rotation before scoring (aligned
    block); raw block uses unrotated targets.
    """
    import torch.nn.functional as F
    from scripts.sadl_teacher import teacher_sample, _rotation

    def metrics(pred, y):
        mse = float(F.mse_loss(pred, y))
        smooth = float(F.smooth_l1_loss(pred, y))
        cos = float((1 - F.cosine_similarity(pred, y, dim=-1)).mean())
        # procrustes residual: best orthogonal alignment of pred rows to y
        x = pred.double().reshape(-1, pred.shape[-1])
        t = y.double().reshape(-1, y.shape[-1])
        u, _, vh = torch.linalg.svd(x.T @ t)
        resid = float(((x @ (u @ vh) - t).norm() / t.norm().clamp_min(1e-12)).float())
        return {"smooth_l1": smooth, "mse": mse, "cosine_distance": cos,
                "procrustes_residual": resid}

    out: Dict[str, Any] = {"note": (
        "hybrid online trunk (weight surgery) + donor-arm predictors/EMA teacher; "
        "rotation-invariance separation: smooth-L1 and MSE are not rotation "
        "invariant, cosine-distance and procrustes_residual capture orientation "
        "vs magnitude structure")}
    trainers: Dict[str, Any] = {}
    combos = [("S0", "S0"), ("S0", "d75"), ("d75", "S0"), ("d75", "d75")]
    for stem_arm, enc_arm in combos:
        if enc_arm not in trainers:
            routing_name = "S0" if enc_arm == "S0" else "S3-d75"
            arm_cfg = routing.configuration(base, args.corpus, args.out / "runs",
                                            routing_name, 500, 200, diagnostic=True)
            trainer, _ = pilot._prepare_arm(arm_cfg, SEED, device, load_train=False)
            snap = torch.load(args.snapshots / SNAPSHOTS[enc_arm], weights_only=True, map_location="cpu")
            trainer.accelerator.unwrap_model(trainer.objective).load_state_dict(snap["objective"])
            train_batches, val_batches = routing.diagnostic_data(trainer, arm_cfg)
            trainers[enc_arm] = dict(trainer=trainer, train=train_batches, val=val_batches)
    samples: Dict[str, Dict[str, Any]] = {}
    for stem_arm, enc_arm in combos:
        key = f"S{INTERCHANGE_ARMS.index(stem_arm)}E{INTERCHANGE_ARMS.index(enc_arm)}"
        entry = trainers[enc_arm]
        obj = trainer_obj = entry["trainer"].accelerator.unwrap_model(entry["trainer"].objective)
        # inject hybrid online-trunk weights; predictors + EMA teacher remain
        # the encoder arm's own. Deepcopy-free: reload per combo.
        snap = torch.load(args.snapshots / SNAPSHOTS[enc_arm], weights_only=True, map_location="cpu")
        obj.load_state_dict(snap["objective"])
        hybrid = ix.trunk_state_dict(states, stem_arm, enc_arm)
        with torch.no_grad():
            for name, p in obj.named_parameters():
                if name.startswith("trunk."):
                    p.copy_(hybrid[name[len("trunk."):]].to(p.device))
        obj.eval()
        samples[key] = {}
        for split, batches in (("calibration", entry["train"]), ("evaluation", entry["val"])):
            samples[key][split] = teacher_sample(obj, batches[0])
    report_layers: Dict[str, Any] = {}
    for key, sample in samples.items():
        for split in ("evaluation",):
            ev = sample[split]
            layers_out: Dict[str, Any] = {}
            for depth, layer in ev["layers"].items():
                rows: Dict[str, Any] = {}
                for teacher_arm in INTERCHANGE_ARMS:
                    teacher_key = f"S{INTERCHANGE_ARMS.index(teacher_arm)}E{INTERCHANGE_ARMS.index(teacher_arm)}"
                    y = samples[teacher_key]["evaluation"]["layers"][depth]["target"]
                    rows[f"vs_{teacher_arm}_raw"] = metrics(layer["prediction"], y)
                    fit_y = samples[teacher_key]["calibration"]["layers"][depth]["target"]
                    fit_self = sample["calibration"]["layers"][depth]["target"]
                    rot = _rotation(fit_y, fit_self)
                    rows[f"vs_{teacher_arm}_aligned"] = metrics(layer["prediction"], y @ rot)
                # P1-4: context->masked->predictor transmission interfaces on
                # held-out rows. Regularized-CCA capacity is invariant to
                # invertible linear transforms of either side, so these measure
                # SHARED SUBSPACE capacity, not rotation-specific alignment
                # (complements the rotation-sensitive cross-losses above).
                ctx = ev["context"].double()
                pred_rows = layer["prediction"].double()
                tgt_rows = layer["target"].double()
                finite_rows = (torch.isfinite(ctx).all(1) & torch.isfinite(pred_rows).all(1)
                               & torch.isfinite(tgt_rows).all(1))
                if int(finite_rows.sum()) >= 8:
                    c, p_, t_ = ctx[finite_rows], pred_rows[finite_rows], tgt_rows[finite_rows]
                    rows["transmission"] = {
                        "context_to_target": float(transmission_capacity(c.float(), t_.float())),
                        "context_to_prediction": float(transmission_capacity(c.float(), p_.float())),
                        "prediction_to_target": float(transmission_capacity(p_.float(), t_.float())),
                        "n_rows": int(finite_rows.sum()),
                        "note": "regularized CCA capacity, transform-invariant shared subspace, not heldout ridge R2",
                    }
                layers_out[depth] = rows
            report_layers[key] = {
                "stem_arm": stem_arm if key else None,
                "layers": layers_out,
                "eval_rows": int(ev["indices"].shape[0]),
            }
    # mean over depths for readability
    for key, rec in report_layers.items():
        means: Dict[str, Any] = {}
        depth_keys = [k for k in list(rec["layers"].values())[0].keys() if k != "transmission"]
        for cell in depth_keys:
            vals = {m: sum(rec["layers"][d][cell][m] for d in rec["layers"]) / len(rec["layers"])
                    for m in ("smooth_l1", "mse", "cosine_distance", "procrustes_residual")}
            means[cell] = vals
        tr_rows = [rec["layers"][d].get("transmission") for d in rec["layers"]
                   if rec["layers"][d].get("transmission")]
        if tr_rows:
            means["transmission"] = {
                k: sum(r[k] for r in tr_rows) / len(tr_rows)
                for k in ("context_to_target", "context_to_prediction", "prediction_to_target")}
        rec["depth_mean"] = means
    # fix metadata
    for key in report_layers:
        s, e = int(key[1]), int(key[3])
        report_layers[key]["stem_arm"] = INTERCHANGE_ARMS[s]
        report_layers[key]["encoder_arm"] = INTERCHANGE_ARMS[e]
    return report_layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("logs/eegmmidb_s1/corpus_15s"))
    parser.add_argument("--snapshots", type=Path, default=Path("logs/eeg/kaggle_sadl_routing"))
    parser.add_argument("--out", type=Path, default=Path("logs/eeg/interchange"))
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--stages", type=str, default="interchange,branches,spectral")
    parser.add_argument("--smoke", action="store_true", help="tiny slice for pipeline validation")
    args = parser.parse_args()

    global CAL_BATCHES, EV_BATCHES, MAX_TOKENS
    if args.smoke:
        CAL_BATCHES, EV_BATCHES, MAX_TOKENS = 2, 1, 512

    args.out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(Path("conf/eeg_tiny_ablation.yaml").read_text())
    cfg = routing.configuration(base, args.corpus, args.out / "runs", "S0", 500, 200, diagnostic=True)

    print("[round4] building diagnostic batches", flush=True)
    cal_batches, ev_batches, cal_uids, ev_uids, cal_subjects, ev_subjects = build_diagnostic_batches(cfg)
    labels_cal = ix.task_labels(args.corpus, cal_uids)
    labels_ev = ix.task_labels(args.corpus, ev_uids)
    for labels, subjects in ((labels_cal, cal_subjects), (labels_ev, ev_subjects)):
        assert len(labels) == len(subjects)
    expect_cal, expect_ev = CAL_BATCHES * 8, EV_BATCHES * 8
    if len(labels_cal) != expect_cal or len(labels_ev) != expect_ev:
        raise RuntimeError(
            f"window count mismatch: cal {len(labels_cal)} vs {expect_cal}, "
            f"ev {len(labels_ev)} vs {expect_ev}; feature rows must stay aligned")

    print("[round4] precomputing input-only window targets on CPU", flush=True)
    from scripts.sadl_transmission import _window_targets

    def precompute(batches):
        out = []
        for batch in batches:
            patches, coords, valid = _batch_parts(batch)
            out.append(_window_targets(patches, coords, valid, 256.0))
        return out

    cal_targets = precompute(cal_batches)
    ev_targets = precompute(ev_batches)

    states = {
        arm: ix.load_trunk_state(args.snapshots / SNAPSHOTS[arm]) for arm in INTERCHANGE_ARMS
    }
    report: Dict[str, Any] = {
        "protocol": {
            "device": args.device,
            "cal_batches": CAL_BATCHES, "eval_batches": EV_BATCHES,
            "max_tokens": MAX_TOKENS, "interface_quota": INTERFACE_QUOTA,
            "seed": SEED, "data_seed": SEED + 2,
            "sampling": "CPU-generator stratified token sampling, device-independent",
            "input_precision": "raw patches cached fp16, upcast fp32 at forward; uniform across configurations",
            "eval_window_uids": ev_uids, "eval_subject_ids": ev_subjects,
            "cal_window_uids": cal_uids, "cal_subject_ids": cal_subjects,
            "stems": "whole PatchStem incl. stem-internal norm; encoder incl. trunk final RMSNorm",
        },
    }

    def write(tag):
        tmp = args.out / "round4.tmp"
        tmp.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")))
        tmp.replace(args.out / f"round4_{tag}.json")
        print(f"[round4] wrote round4_{tag}.json", flush=True)

    stages = set(args.stages.split(","))

    if "interchange" in stages:
        print("[round4] stage: 2x2 interchange", flush=True)
        combos = {}
        reference = None
        ref_models: Dict[str, Any] = {}
        for stem_arm in INTERCHANGE_ARMS:
            for enc_arm in INTERCHANGE_ARMS:
                for mode in ix.MODES:
                    key = f"I{INTERCHANGE_ARMS.index(stem_arm)}{INTERCHANGE_ARMS.index(enc_arm)}_{mode}"
                    donor_sd = ix.trunk_state_dict(states, stem_arm, stem_arm)
                    recip_sd = ix.trunk_state_dict(states, enc_arm, enc_arm)
                    trunk = ix.instantiate_trunk(cfg["model"], args.device)
                    trunk.load_state_dict(ix.trunk_state_dict(states, stem_arm, enc_arm))
                    fit = {"mode": mode, "relative_residual_fit": None, "relative_residual_raw": None}
                    if stem_arm != enc_arm and mode != "raw":
                        donor_stem = ix.instantiate_trunk(cfg["model"], args.device)
                        donor_stem.load_state_dict(donor_sd)
                        recip_stem = ix.instantiate_trunk(cfg["model"], args.device)
                        recip_stem.load_state_dict(recip_sd)
                        fit = ix.fit_interface(
                            donor_stem.stem, recip_stem.stem, cal_batches, args.device, mode,
                            quota_total=INTERFACE_QUOTA,
                        )
                        rotation = fit.pop("rotation")
                        scale = fit.pop("scale_value")
                        trunk.stem = ix.InterfaceStem(
                            trunk.stem,
                            rotation=None if rotation is None else rotation.to(args.device),
                            scale=scale or 1.0,
                        )
                        del donor_stem, recip_stem
                    fit = {k: v for k, v in fit.items() if k in (
                        "mode", "fit_rows", "donor_rms", "recipient_rms", "scale",
                        "relative_residual_raw", "relative_residual_fit",
                        "rotation_orthogonality_deviation", "rotation_frobenius_deviation")}
                    ref = reference if (stem_arm, enc_arm, mode) != ("S0", "S0", "raw") else None
                    predictions: Dict[str, torch.Tensor] = {}
                    result, cal, ev = evaluate_config(
                        key, trunk, cal_batches, ev_batches, labels_cal, labels_ev,
                        args.device, reference=ref, cal_targets=cal_targets,
                        ev_targets=ev_targets, predictions_out=predictions,
                    )
                    if predictions:
                        pred_dir = args.out / "predictions"
                        pred_dir.mkdir(exist_ok=True)
                        torch.save({k: v for k, v in predictions.items()},
                                   pred_dir / f"{key}.pt")
                    if (stem_arm, enc_arm, mode) == ("S0", "S0", "raw"):
                        reference = fit_reference_readouts(cal, labels_cal, ix.TAP_KEYS)
                        # re-score with fixed readouts for self-comparison
                        result["probes"] = probe_suite(
                            cal, ev, labels_cal, labels_ev, ix.TAP_KEYS, reference=reference
                        )
                    result["interface_fit"] = fit
                    result["stem_arm"] = stem_arm
                    result["encoder_arm"] = enc_arm
                    result["interface_mode"] = mode
                    combos[key] = result
                    del trunk, cal, ev
                    if args.device == "mps":
                        torch.mps.empty_cache()
                    print(f"[round4]   {key} done in {result['seconds']}s", flush=True)
                    report["interchange"] = combos
                    write("interchange")
        # effect decomposition on raw interfaces
        raw = {k: combos[f"{k}_raw"] for k in ("I00", "I01", "I10", "I11")}
        decomp: Dict[str, Any] = {}
        metric_paths = [
            ("excitation_mid", lambda r: r["capacity"]["taps"]["block2"]["excitation"]),
            ("excitation_stem", lambda r: r["capacity"]["taps"]["stem"]["excitation"]),
            ("excitation_last", lambda r: r["capacity"]["taps"]["last"]["excitation"]),
            ("transmission_stem_to_block2", lambda r: r["capacity"]["transmission"]["stem_to_block2"]),
            ("transmission_block2_to_last", lambda r: r["capacity"]["transmission"]["block2_to_last"]),
            ("transmission_stem_to_last", lambda r: r["capacity"]["transmission"]["stem_to_last"]),
        ]
        for label, fn in metric_paths:
            vals = {k: fn(r) for k, r in raw.items()}
            if any(v is None for v in vals.values()):
                continue
            decomp[label] = {
                "M00": vals["I00"], "M01": vals["I01"], "M10": vals["I10"], "M11": vals["I11"],
                "delta_stem": vals["I10"] - vals["I00"],
                "delta_encoder": vals["I01"] - vals["I00"],
                "delta_interaction": vals["I11"] - vals["I10"] - vals["I01"] + vals["I00"],
            }
        report["interchange_decomposition_raw"] = decomp
        write("interchange")

    if "branches" in stages:
        print("[round4] stage: branch interchange", flush=True)
        branches = {}
        reference = None
        ref_path = args.out / "round4_interchange.json"
        if (args.out / "round4_interchange.json").exists():
            pass  # reference readouts are refit below from B0 == I00 raw
        for bname, donors in BRANCH_DONORS.items():
            sd = ix.branch_state_dict(states, "S0", donors)
            trunk = ix.instantiate_trunk(cfg["model"], args.device)
            trunk.load_state_dict(sd)
            ref = reference if bname != "B0" else None
            predictions = {}
            result, cal, ev = evaluate_config(
                bname, trunk, cal_batches, ev_batches, labels_cal, labels_ev,
                args.device, reference=ref, cal_targets=cal_targets,
                ev_targets=ev_targets, predictions_out=predictions,
            )
            if predictions:
                pred_dir = args.out / "predictions"
                pred_dir.mkdir(exist_ok=True)
                torch.save(predictions, pred_dir / f"{bname}.pt")
            if bname == "B0":
                reference = fit_reference_readouts(cal, labels_cal, ix.TAP_KEYS)
                result["probes"] = probe_suite(
                    cal, ev, labels_cal, labels_ev, ix.TAP_KEYS, reference=reference
                )
            result["donors"] = donors
            branches[bname] = result
            del trunk, cal, ev
            if args.device == "mps":
                torch.mps.empty_cache()
            print(f"[round4]   {bname} done in {result['seconds']}s", flush=True)
            report["branches"] = branches
            write("branches")

    if "spectral" in stages:
        print("[round4] stage: spectral sensitivity", flush=True)
        report["spectral"] = spectral_stage(states, cfg, cal_batches, args.device)
        write("spectral")

    if "teacher" in stages:
        print("[round4] stage: teacher cross-loss", flush=True)
        report["teacher_cross"] = teacher_stage(base, cfg, args, states, args.device)
        write("teacher")

    if "adamw" in stages:
        print("[round4] stage: adamw single-step attribution", flush=True)
        report["adamw"] = adamw_stage(base, cfg, args, states, cal_batches, ev_batches,
                                      cal_targets, ev_targets, labels_cal, labels_ev,
                                      args.device)
        write("adamw")

    print("[round4] complete", flush=True)


if __name__ == "__main__":
    main()
