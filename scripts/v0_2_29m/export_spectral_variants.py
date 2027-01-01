#!/usr/bin/env python3
"""Offline SVD spectral-equalized variant metadata & optional safetensors exporter.

Computes ``W_gamma = c_gamma * U * diag(Sigma^gamma) * V^T`` with exact
Frobenius-norm preservation (``c_gamma = ||W||_F / ||Sigma^gamma||_2``) for
``gamma in (1.00, 0.75, 0.50, 0.00)``. NEVER modifies ``student.safetensors``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

DEFAULT_GAMMAS: Tuple[float, ...] = (1.0, 0.75, 0.5, 0.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_spectral_variant_matrix(w_arr: np.ndarray, gamma: float) -> Tuple[np.ndarray, float, Dict[str, float]]:
    w = np.asarray(w_arr, dtype=np.float64)
    frob = float(np.linalg.norm(w, "fro"))
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    if gamma == 0.0:
        s_new = np.ones_like(s)
    else:
        s_new = np.power(np.maximum(s, 0.0), float(gamma))
    c_gamma = frob / max(float(np.linalg.norm(s_new)), 1e-12)
    s_scaled = s_new * c_gamma
    w_new = (u * s_scaled[None, :]) @ vt
    g = w_new.T @ w_new
    p_dim = w_new.shape[1]
    alpha = float(np.trace(g) / max(p_dim, 1))
    ae = alpha * np.eye(p_dim, dtype=np.float64)
    e_iso = float(np.linalg.norm(g - ae, "fro") / max(np.linalg.norm(ae, "fro"), 1e-12))
    pr = float(p_dim / (1.0 + e_iso ** 2))
    ev = np.maximum(s_scaled ** 2, 0.0)
    ev_sum = max(float(ev.sum()), 1e-12)
    prob = ev / ev_sum
    erank = float(np.exp(-np.sum(np.where(prob > 1e-12, prob * np.log(np.maximum(prob, 1e-12)), 0.0))))
    stats = {
        "gamma": float(gamma),
        "c_gamma": float(c_gamma),
        "frob_norm": float(np.linalg.norm(w_new, "fro")),
        "e_iso": e_iso,
        "pr": pr,
        "erank": erank,
        "cond": float(s_scaled[0] / max(s_scaled[-1], 1e-12)),
        "top1_energy_share": float(ev[0] / ev_sum),
    }
    return w_new, float(c_gamma), stats


def export_variants(
    bundle_dir: Path,
    *,
    write_safetensors: bool = False,
    gammas: Tuple[float, ...] = DEFAULT_GAMMAS,
) -> Dict[str, object]:
    src = bundle_dir / "student.safetensors"
    if not src.is_file():
        raise FileNotFoundError(f"missing {src}")
    sd = load_file(str(src), device="cpu")
    proj_keys = [k for k in sd if k.endswith("stem.proj.weight")]
    if len(proj_keys) != 1:
        raise RuntimeError(f"expected 1 stem.proj.weight key in {src}, got {proj_keys}")
    k_proj = proj_keys[0]
    w_orig = sd[k_proj].float().numpy().astype(np.float64)
    orig_dtype = sd[k_proj].dtype

    variants: Dict[str, object] = {}
    for g in gammas:
        tag = f"{int(round(g * 100)):03d}"
        w_new, _cg, stats = build_spectral_variant_matrix(w_orig, g)
        entry = dict(stats)
        if g == 1.0:
            entry["max_abs_vs_raw"] = float(np.max(np.abs(w_new - w_orig)))
        if write_safetensors and g != 1.0:
            out_st = bundle_dir / f"student_gamma_{tag}.safetensors"
            sd_new = dict(sd)
            sd_new[k_proj] = torch.from_numpy(w_new).to(dtype=orig_dtype).contiguous()
            save_file(sd_new, str(out_st))
            entry["safetensors_file"] = out_st.name
            entry["safetensors_sha256"] = _sha256(out_st)
        variants[f"gamma_{tag}"] = entry

    meta = {
        "schema": "neobrainbert-29m-v0-2-spectral-variants/1",
        "source_file": src.name,
        "source_sha256": _sha256(src),
        "proj_key": k_proj,
        "variants": variants,
        "note": "Raw student.safetensors is never modified; gamma < 1.0 variants are post-hoc counterfactual/post-processing exports.",
    }
    (bundle_dir / "spectral_variants.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--write-safetensors", action="store_true")
    args = parser.parse_args()
    meta = export_variants(args.bundle_dir, write_safetensors=args.write_safetensors)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
