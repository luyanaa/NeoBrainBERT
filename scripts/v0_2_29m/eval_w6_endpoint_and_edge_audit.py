#!/usr/bin/env python3
"""W6 Endpoint Subspace & Higher-Order Edge Structure Audit (pure NumPy/SciPy/Matplotlib CPU).

Zero MPS/GPU contention; safe to run alongside an active MPS evaluation job.

Modules:
  - W6a: Direct spatial-kernel audit of K = M^T M in R^{128 x 128} for M in {W, dW, W - alpha W0},
    computing endpoint coupling rho_LR = K_{0,127} / sqrt(K_{0,0} K_{127,127}), adjacent & cross
    16x16 blocks, normalized diagonal K_{tt} / tr(K), and 5-panel heatmaps + diagonal trajectory plot.
  - W6b: Boundary filter dictionary (canonical 7-basis D0, D1, D2, D3, Mean4, Mean8, Ramp8 plus
    extended 16-pt smooth/derivative probe and coordinate shells). Evaluates both unorthogonalized
    raw morphology cosines and dual-order QR/SVD incremental explained energy (diff-first and
    smooth-first), transparently logging added_dim so linear redundancy is never double-counted.
  - W6c: Edge subspace effective dimension & unified checkpoint trajectory table partitioning
    tr(K) exactly into Endpoint ({0,127}), Edge non-endpoint ({1..15,112..126}), and Interior
    ({16..111}), alongside PR_full, PR_E, PR_I, PR_edge_non_endpoint, and edge-interior cross Fro.
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.v0_2_29m.eval_w2_adjacent_and_w4 import _load_proj_weight, _write_json_atomic

DEFAULT_OUT_PREFIX = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "w6_endpoint_and_edge_audit"
DEFAULT_FIG_DIR = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "w6_figures"

CANONICAL_ORDER_DIFF_FIRST: Tuple[str, ...] = ("D0", "D1", "D2", "D3", "Mean4", "Mean8", "Ramp8")
CANONICAL_ORDER_SMOOTH_FIRST: Tuple[str, ...] = ("Mean8", "Ramp8", "Mean4", "D0", "D1", "D2", "D3")
EXTENDED_ORDER: Tuple[str, ...] = ("D1_4pt", "D1_8pt", "D2_6pt", "Mean16", "Ramp16", "ExpTau3", "DerivExpTau3")

# (name, bundle_dir, component, step0_ref)
DEFAULT_MODELS: Tuple[Tuple[str, Path, str, Optional[str]], ...] = (
    ("v01_0M", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_000000M", "student", None),
    ("safe_0M", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000000M", "student", None),
    ("v01_500M", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_000500M", "student", "v01_0M"),
    ("v01_1B", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_001000M", "student", "v01_0M"),
    ("v01_C5", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/C5", "student", "v01_0M"),
    ("v01_final_stu", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/final_L1", "student", "v01_0M"),
    ("v01_final_ema", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.1/payload/final_L1", "teacher_ema", "v01_0M"),
    ("safe_500M_stu", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M", "student", "safe_0M"),
    ("safe_500M_ema", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M", "teacher_ema", "safe_0M"),
    ("safe_1B_stu", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_001000M", "student", "safe_0M"),
    ("safe_1B_ema", REPO_ROOT / "checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_001000M", "teacher_ema", "safe_0M"),
)

PLOT_MODELS: Tuple[str, ...] = (
    "v01_0M",
    "v01_500M",
    "v01_1B",
    "v01_C5",
    "v01_final_stu",
    "safe_0M",
    "safe_500M_stu",
    "safe_1B_stu",
    "safe_1B_ema",
)

PENDING_PLACEHOLDERS: Tuple[str, ...] = ("Safe FINAL", "Guard 1B", "Unscaled 1B")


def _canonicalize_rows_sign(vt: np.ndarray) -> np.ndarray:
    out = np.array(vt, dtype=np.float64, copy=True)
    for i in range(out.shape[0]):
        idx = int(np.argmax(np.abs(out[i])))
        if out[i, idx] < 0.0:
            out[i] = -out[i]
    return out


def _unit_vec(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _pr_sym(mat: np.ndarray) -> float:
    tr = float(np.trace(mat))
    tr2 = float(np.sum(mat * mat))
    if tr2 <= 1e-24:
        return 0.0
    return float((tr * tr) / tr2)


# ---------------------------------------------------------------------------
# W6a: Spatial kernel K = M^T M audit
# ---------------------------------------------------------------------------
def _kernel_metrics(m: np.ndarray, edge_n: int = 16) -> Dict[str, Any]:
    mat = np.asarray(m, dtype=np.float64)
    p = int(mat.shape[1])
    k_mat = mat.T @ mat
    tr_k = float(np.trace(k_mat))
    if tr_k <= 1e-24:
        return {"zero_matrix": True, "trace_K": 0.0}

    diag = np.diag(k_mat)
    diag_norm = diag / tr_k
    np.testing.assert_allclose(float(diag_norm.sum()), 1.0, atol=1e-10)

    def _corr(i: int, j: int) -> float:
        denom = float(np.sqrt(max(float(k_mat[i, i] * k_mat[j, j]), 0.0)))
        if denom <= 1e-12:
            return 0.0
        return float(k_mat[i, j] / denom)

    inv_sd = np.where(diag > 1e-24, 1.0 / np.sqrt(np.maximum(diag, 1e-24)), 0.0)
    r_mat = k_mat * np.outer(inv_sd, inv_sd)
    k_fro = max(float(np.linalg.norm(k_mat, "fro")), 1e-12)
    lr_cross = k_mat[:edge_n, -edge_n:]
    lr_cross_corr = r_mat[:edge_n, -edge_n:]

    return {
        "zero_matrix": False,
        "patch_len": p,
        "trace_K": tr_k,
        "fro_K": float(k_fro),
        "K_0_0": float(k_mat[0, 0]),
        "K_127_127": float(k_mat[p - 1, p - 1]),
        "K_0_127": float(k_mat[0, p - 1]),
        "rho_LR": _corr(0, p - 1),
        "rho_L1_R1": _corr(1, p - 2),
        "rho_L0_L1": _corr(0, 1),
        "rho_R1_R0": _corr(p - 2, p - 1),
        "lr_cross_16x16_fro_rel": float(np.linalg.norm(lr_cross, "fro") / k_fro),
        "lr_cross_16x16_mean_abs_corr": float(np.mean(np.abs(lr_cross_corr))),
        "diag_max_over_uniform": float(np.max(diag_norm) * p),
        "diag_t0_share": float(diag_norm[0]),
        "diag_t127_share": float(diag_norm[p - 1]),
        "diag_norm": [float(x) for x in diag_norm.tolist()],
    }


def compute_w6a_kernel_audit(
    w: np.ndarray, w0: Optional[np.ndarray] = None, *, edge_n: int = 16
) -> Dict[str, Any]:
    """Compute W6a spatial-kernel metrics for W and optionally dW and W - alpha*W0."""
    wc = np.asarray(w, dtype=np.float64)
    out: Dict[str, Any] = {
        "W": _kernel_metrics(wc, edge_n=edge_n),
        "alpha_vs_step0": None,
        "dW": None,
        "W_minus_alpha_W0": None,
    }
    if w0 is not None:
        w0c = np.asarray(w0, dtype=np.float64)
        dw = wc - w0c
        if float(np.linalg.norm(dw, "fro")) > 1e-12:
            w0_sq = max(float(np.sum(w0c * w0c)), 1e-12)
            alpha = float(np.sum(wc * w0c) / w0_sq)
            out["alpha_vs_step0"] = alpha
            out["dW"] = _kernel_metrics(dw, edge_n=edge_n)
            out["W_minus_alpha_W0"] = _kernel_metrics(wc - alpha * w0c, edge_n=edge_n)
    return out


# ---------------------------------------------------------------------------
# W6b: Boundary filter dictionary & dual-order QR/SVD incremental energy
# ---------------------------------------------------------------------------
def build_w6b_boundary_dictionary(patch_len: int = 128) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Build deterministic canonical 7-basis and extended 16-pt boundary dictionaries."""
    p = int(patch_len)

    def _pair(left_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        vl = np.zeros(p, dtype=np.float64)
        vl[: left_vals.size] = left_vals
        vl = _unit_vec(vl)
        vr = vl[::-1].copy()
        return vl, vr

    canonical: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "D0": _pair(np.array([1.0], dtype=np.float64)),
        "D1": _pair(np.array([-1.0, 1.0], dtype=np.float64)),
        "D2": _pair(np.array([1.0, -2.0, 1.0], dtype=np.float64)),
        "D3": _pair(np.array([-1.0, 3.0, -3.0, 1.0], dtype=np.float64)),
        "Mean4": _pair(np.ones(4, dtype=np.float64)),
        "Mean8": _pair(np.ones(8, dtype=np.float64)),
        "Ramp8": _pair(np.linspace(-1.0, 1.0, 8, dtype=np.float64)),
    }

    n16 = np.arange(min(16, p), dtype=np.float64)
    exp3 = np.exp(-n16 / 3.0)
    dexp3 = (1.0 - n16 / 3.0) * exp3
    dexp3 = dexp3 - np.mean(dexp3)
    extended: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "D1_4pt": _pair(np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)),
        "D1_8pt": _pair(np.array([-1.0] * 4 + [1.0] * 4, dtype=np.float64)),
        "D2_6pt": _pair(np.array([1.0, 1.0, -2.0, -2.0, 1.0, 1.0], dtype=np.float64)),
        "Mean16": _pair(np.ones(min(16, p), dtype=np.float64)),
        "Ramp16": _pair(np.linspace(-1.0, 1.0, min(16, p), dtype=np.float64)),
        "ExpTau3": _pair(exp3),
        "DerivExpTau3": _pair(dexp3),
    }
    return {"canonical": canonical, "extended": extended}


def _qr_incremental_energy(
    groups: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    order: Sequence[str],
    target: np.ndarray,
    *,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Compute incremental explained energy via Modified Gram-Schmidt + SVD residual orthonormalization."""
    t_mat = np.asarray(target, dtype=np.float64)
    if t_mat.ndim == 1:
        t_mat = t_mat[None, :]
    tot_e = max(float(np.sum(t_mat * t_mat)), 1e-24)
    p = int(t_mat.shape[1])

    q_accum = np.zeros((0, p), dtype=np.float64)
    steps: List[Dict[str, Any]] = []
    cum_e = 0.0
    for gname in order:
        cand = np.stack(groups[gname], axis=0).astype(np.float64)  # (2, P)
        # Double Modified Gram-Schmidt for numerical stability
        res = cand.copy()
        if q_accum.shape[0] > 0:
            res = res - (res @ q_accum.T) @ q_accum
            res = res - (res @ q_accum.T) @ q_accum
        _u, sv, vt = np.linalg.svd(res, full_matrices=False)
        keep = sv > tol
        q_new = vt[keep]  # (added_dim, P)
        added_dim = int(q_new.shape[0])
        if added_dim > 0:
            proj = t_mat @ q_new.T
            de = float(np.sum(proj * proj) / tot_e)
            q_accum = np.concatenate([q_accum, q_new], axis=0)
        else:
            de = 0.0
        cum_e += de
        steps.append(
            {
                "group": str(gname),
                "added_dim": added_dim,
                "delta_energy": de,
                "cum_energy": float(cum_e),
            }
        )

    total_span_e = float(np.sum((t_mat @ q_accum.T) ** 2) / tot_e) if q_accum.shape[0] > 0 else 0.0
    np.testing.assert_allclose(cum_e, total_span_e, atol=1e-10)
    return {
        "order": list(order),
        "total_dim": int(q_accum.shape[0]),
        "total_explained_energy": total_span_e,
        "steps": steps,
        "_Q_accum": q_accum,
    }


def _strip_q(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "_Q_accum"}


def _raw_dict_match(v: np.ndarray, groups: Mapping[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for gname, (bl, br) in groups.items():
        cl = float(abs(np.dot(v, bl)))
        cr = float(abs(np.dot(v, br)))
        out[gname] = {
            "abs_cos_L": cl,
            "abs_cos_R": cr,
            "max_abs_cos": max(cl, cr),
            "pair_energy": float(cl * cl + cr * cr) if float(abs(np.dot(bl, br))) < 1e-8 else float("nan"),
        }
    return out


def _shell_energies(v: np.ndarray) -> Dict[str, float]:
    p = int(v.size)
    e = v * v
    return {
        "shell_0": float(e[0] + e[p - 1]),
        "shell_1_3": float(np.sum(e[1:4]) + np.sum(e[p - 4 : p - 1])),
        "shell_4_7": float(np.sum(e[4:8]) + np.sum(e[p - 8 : p - 4])),
        "shell_8_15": float(np.sum(e[8:16]) + np.sum(e[p - 16 : p - 8])),
        "interior_16_111": float(np.sum(e[16 : p - 16])),
    }


def compute_w6b_boundary_audit(
    w: np.ndarray, *, top_k: int = 6, edge_n: int = 16
) -> Dict[str, Any]:
    """Compute W6b unorthogonalized & dual-order QR/SVD boundary dictionary audit."""
    wc = np.asarray(w, dtype=np.float64)
    p = int(wc.shape[1])
    dicts = build_w6b_boundary_dictionary(p)
    canon = dicts["canonical"]
    ext = dicts["extended"]

    # Verify Order A D0..D3 spans exact 8D coordinate subspace {0..3, P-4..P-1}
    d03_res = _qr_incremental_energy(canon, ("D0", "D1", "D2", "D3"), wc)
    q_d03 = d03_res["_Q_accum"]
    coord_idx = np.array([0, 1, 2, 3, p - 4, p - 3, p - 2, p - 1], dtype=np.int64)
    e_coord = np.zeros((8, p), dtype=np.float64)
    e_coord[np.arange(8), coord_idx] = 1.0
    np.testing.assert_allclose(q_d03.T @ q_d03, e_coord.T @ e_coord, atol=1e-10)

    w_diff_first = _strip_q(_qr_incremental_energy(canon, CANONICAL_ORDER_DIFF_FIRST, wc))
    w_smooth_first = _strip_q(_qr_incremental_energy(canon, CANONICAL_ORDER_SMOOTH_FIRST, wc))
    w_ext_qr = _strip_q(_qr_incremental_energy(ext, EXTENDED_ORDER, wc))

    _u, s, vt_raw = np.linalg.svd(wc, full_matrices=False)
    vt = _canonicalize_rows_sign(vt_raw)
    kk = min(int(top_k), int(s.size))
    tot_w = max(float(np.sum(s * s)), 1e-24)

    sv_rows: List[Dict[str, Any]] = []
    for i in range(kk):
        v = vt[i]
        raw_c = _raw_dict_match(v, canon)
        raw_e = _raw_dict_match(v, ext)
        top_c = max(raw_c.items(), key=lambda kv: kv[1]["max_abs_cos"])
        top_e = max(raw_e.items(), key=lambda kv: kv[1]["max_abs_cos"])
        sv_rows.append(
            {
                "k": int(i + 1),
                "sigma": float(s[i]),
                "weight_share": float((s[i] * s[i]) / tot_w),
                "edge_energy_share": float(np.sum(v[:edge_n] ** 2) + np.sum(v[-edge_n:] ** 2)),
                "shells": _shell_energies(v),
                "raw_canonical": raw_c,
                "raw_extended": raw_e,
                "top_canonical_name": str(top_c[0]),
                "top_canonical_cos": float(top_c[1]["max_abs_cos"]),
                "top_extended_name": str(top_e[0]),
                "top_extended_cos": float(top_e[1]["max_abs_cos"]),
                "qr_diff_first": _strip_q(_qr_incremental_energy(canon, CANONICAL_ORDER_DIFF_FIRST, v)),
                "qr_smooth_first": _strip_q(_qr_incremental_energy(canon, CANONICAL_ORDER_SMOOTH_FIRST, v)),
                "qr_extended": _strip_q(_qr_incremental_energy(ext, EXTENDED_ORDER, v)),
                "left_16_taps": [float(x) for x in v[:edge_n].tolist()],
                "right_16_taps": [float(x) for x in v[-edge_n:].tolist()],
            }
        )

    return {
        "patch_len": p,
        "edge_n": int(edge_n),
        "d03_exact_8d_verified": True,
        "full_W": {
            "qr_diff_first": w_diff_first,
            "qr_smooth_first": w_smooth_first,
            "qr_extended": w_ext_qr,
        },
        "top_sv": sv_rows,
    }


# ---------------------------------------------------------------------------
# W6c: Edge subspace effective dimension & exact energy partition
# ---------------------------------------------------------------------------
def compute_w6c_edge_subspace_pr(w: np.ndarray, *, edge_n: int = 16) -> Dict[str, Any]:
    """Compute W6c exact energy partition, PR_E, PR_I, PR_edge_non_endpoint, and cross Fro."""
    wc = np.asarray(w, dtype=np.float64)
    p = int(wc.shape[1])
    k_mat = wc.T @ wc
    tr_k = max(float(np.trace(k_mat)), 1e-24)

    idx_ep = np.array([0, p - 1], dtype=np.int64)
    idx_e = np.concatenate([np.arange(edge_n), np.arange(p - edge_n, p)])
    idx_ene = np.concatenate([np.arange(1, edge_n), np.arange(p - edge_n, p - 1)])
    idx_i = np.arange(edge_n, p - edge_n)

    k_e = k_mat[np.ix_(idx_e, idx_e)]
    k_ene = k_mat[np.ix_(idx_ene, idx_ene)]
    k_i = k_mat[np.ix_(idx_i, idx_i)]
    k_ei = k_mat[np.ix_(idx_e, idx_i)]

    e_share = float(np.trace(k_e) / tr_k)
    ep_share = float((k_mat[idx_ep[0], idx_ep[0]] + k_mat[idx_ep[1], idx_ep[1]]) / tr_k)
    ene_share = float(np.trace(k_ene) / tr_k)
    i_share = float(np.trace(k_i) / tr_k)
    np.testing.assert_allclose(ep_share + ene_share + i_share, 1.0, atol=1e-10)
    np.testing.assert_allclose(e_share, ep_share + ene_share, atol=1e-10)

    pr_full = _pr_sym(k_mat)
    pr_e = _pr_sym(k_e)
    pr_ene = _pr_sym(k_ene)
    pr_i = _pr_sym(k_i)

    cross_fro = float(np.linalg.norm(k_ei, "fro"))
    k_fro_sq = max(float(np.sum(k_mat * k_mat)), 1e-24)
    cross_fro_share = float((2.0 * cross_fro * cross_fro) / k_fro_sq)

    return {
        "patch_len": p,
        "edge_n": int(edge_n),
        "dim_E": int(idx_e.size),
        "dim_ENE": int(idx_ene.size),
        "dim_I": int(idx_i.size),
        "trace_K": float(tr_k),
        "edge_energy_share": e_share,
        "endpoint_only_energy_share": ep_share,
        "edge_non_endpoint_energy_share": ene_share,
        "interior_energy_share": i_share,
        "PR_full": pr_full,
        "PR_E": pr_e,
        "PR_E_fill": float(pr_e / max(idx_e.size, 1)),
        "PR_edge_non_endpoint": pr_ene,
        "PR_I": pr_i,
        "PR_I_fill": float(pr_i / max(idx_i.size, 1)),
        "edge_interior_cross_fro": cross_fro,
        "edge_interior_cross_fro_energy_share": cross_fro_share,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _plot_w6a_kernel_figure(
    name: str, w: np.ndarray, rho_lr: float, out_path: Path, *, edge_n: int = 16
) -> None:
    k_mat = np.asarray(w, dtype=np.float64).T @ np.asarray(w, dtype=np.float64)
    p = int(k_mat.shape[0])
    diag_norm = np.diag(k_mat) / max(float(np.trace(k_mat)), 1e-24)
    off = k_mat.copy()
    np.fill_diagonal(off, 0.0)
    clim = max(float(np.percentile(np.abs(off), 99.5)), 1e-6)
    clim_corner = max(
        float(np.max(np.abs(k_mat[:edge_n, :edge_n]))),
        float(np.max(np.abs(k_mat[-edge_n:, -edge_n:]))),
        1e-6,
    )
    clim_cross = max(float(np.max(np.abs(k_mat[:edge_n, -edge_n:]))), 1e-6)

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.0), constrained_layout=True)
    im0 = axes[0].imshow(k_mat, cmap="RdBu_r", vmin=-clim, vmax=clim, aspect="equal")
    axes[0].set_title(f"{name}\nFull 128×128 K (clim=±{clim:.3f})")
    axes[0].set_xlabel("t'")
    axes[0].set_ylabel("t")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(k_mat[:edge_n, :edge_n], cmap="RdBu_r", vmin=-clim_corner, vmax=clim_corner, aspect="equal")
    axes[1].set_title("Top-left 16×16\n(K[0:16, 0:16])")
    axes[1].set_xlabel("t'")
    axes[1].set_ylabel("t")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(
        k_mat[-edge_n:, -edge_n:],
        cmap="RdBu_r",
        vmin=-clim_corner,
        vmax=clim_corner,
        aspect="equal",
        extent=[p - edge_n - 0.5, p - 0.5, p - 0.5, p - edge_n - 0.5],
    )
    axes[2].set_title("Bottom-right 16×16\n(K[112:128, 112:128])")
    axes[2].set_xlabel("t'")
    axes[2].set_ylabel("t")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    im3 = axes[3].imshow(
        k_mat[:edge_n, -edge_n:],
        cmap="RdBu_r",
        vmin=-clim_cross,
        vmax=clim_cross,
        aspect="equal",
        extent=[p - edge_n - 0.5, p - 0.5, edge_n - 0.5, -0.5],
    )
    axes[3].set_title(f"Endpoint cross 16×16\nρ_LR = {rho_lr:+.4f}")
    axes[3].set_xlabel("t' (right)")
    axes[3].set_ylabel("t (left)")
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    t = np.arange(p)
    axes[4].plot(t, diag_norm, linewidth=1.4, color="#1f77b4", label="K_tt / tr(K)")
    axes[4].axhline(1.0 / p, color="#666666", linestyle="--", linewidth=1.0, label="uniform 1/128")
    axes[4].set_title("Normalized diagonal\nK_tt / tr(K)")
    axes[4].set_xlabel("t (sample)")
    axes[4].set_ylabel("share")
    axes[4].legend(fontsize=8, loc="upper center")
    axes[4].grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_diagonal_trajectory(diag_by_model: Mapping[str, Sequence[float]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    palette = {
        "v01_0M": ("#999999", "--"),
        "v01_500M": ("#fdae6b", "-"),
        "v01_1B": ("#e6550d", "-"),
        "v01_C5": ("#a63603", "-"),
        "v01_final_stu": ("#67000d", "-"),
        "safe_500M_stu": ("#6baed6", "-"),
        "safe_1B_stu": ("#2171b5", "-"),
        "safe_1500M_stu": ("#08519c", "--"),
        "safe_2000M_stu": ("#084594", "-."),
        "safe_final_stu": ("#08306b", "-"),
        "guard_200M_stu": ("#74c476", "--"),
        "guard_500M_stu": ("#238b45", "-"),
        "guard_1B_stu": ("#005a32", "-"),
    }
    p = len(next(iter(diag_by_model.values())))
    t = np.arange(p)
    extra_cols = ["#41ab5d", "#238b45", "#006d2c", "#6a51a3", "#88419d"]
    ei = 0
    for mname, dn_vals in diag_by_model.items():
        if mname in palette:
            col, ls = palette[mname]
        elif mname.startswith("guard_") and mname.endswith("_stu"):
            col, ls = extra_cols[ei % len(extra_cols)], "-"
            ei += 1
        elif mname.startswith("safe_") and mname.endswith("_stu"):
            col, ls = "#08306b", "-"
        else:
            continue
        dn = np.asarray(dn_vals, dtype=np.float64)
        axes[0].plot(t, dn, color=col, linestyle=ls, linewidth=1.3, label=mname)
        axes[1].plot(np.arange(16), dn[:16], color=col, linestyle=ls, linewidth=1.5, marker="o", markersize=2.5, label=mname)
        axes[2].plot(np.arange(p - 16, p), dn[-16:], color=col, linestyle=ls, linewidth=1.5, marker="o", markersize=2.5, label=mname)

    axes[0].axhline(1.0 / p, color="black", linestyle=":", linewidth=0.9, label="1/128")
    axes[0].set_yscale("log")
    axes[0].set_title("Full patch K_tt / tr(K) (log scale)")
    axes[0].set_xlabel("sample index t")
    axes[0].set_ylabel("share")
    axes[0].grid(alpha=0.25)

    axes[1].axhline(1.0 / p, color="black", linestyle=":", linewidth=0.9)
    axes[1].set_title("Left edge zoom (t = 0..15)")
    axes[1].set_xlabel("sample index t")
    axes[1].grid(alpha=0.25)

    axes[2].axhline(1.0 / p, color="black", linestyle=":", linewidth=0.9)
    axes[2].set_title("Right edge zoom (t = 112..127)")
    axes[2].set_xlabel("sample index t")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8, loc="upper left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI & Markdown rendering
# ---------------------------------------------------------------------------
def _parse_extra_models(raw: str) -> List[Tuple[str, Path, str, Optional[str]]]:
    out: List[Tuple[str, Path, str, Optional[str]]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, rhs = item.split("=", 1)
        parts = rhs.split(":")
        if len(parts) == 2:
            bdir_s, comp = parts
            ref = None
        elif len(parts) == 3:
            bdir_s, comp, ref_s = parts
            ref = None if ref_s.strip().lower() in ("", "none") else ref_s.strip()
        else:
            raise ValueError(f"Expected name=bundle_dir:component[:step0_ref], got {item!r}")
        out.append((name.strip(), Path(bdir_s.strip()), comp.strip(), ref))
    return out


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# `W6` Endpoint Subspace & Higher-Order Edge Structure Audit",
        "",
        "> Pure NumPy/SciPy/Matplotlib CPU analysis on `stem.proj.weight` (`448 x 128`).",
        "> Figures saved under `evaluation/v0_2_29m/diagnostics/w6_figures/`.",
        "",
        "## 1. `W6c` Unified Trajectory Table (Energy Partition & Effective Dimension)",
        "",
        "| Model | `Endpoint%` | `Edge non-EP%` | `Interior%` | `Edge tot%` | `PR_full` (/128) | `PR_E` (/32) | `PR_I` (/96) | `PR_ENE` (/30) | `EI Cross%` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["models"]:
        mname = m["name"]
        c = payload["w6c"][mname]
        lines.append(
            f"| `{mname}` | {c['endpoint_only_energy_share']*100:.2f}% | "
            f"{c['edge_non_endpoint_energy_share']*100:.2f}% | {c['interior_energy_share']*100:.2f}% | "
            f"{c['edge_energy_share']*100:.2f}% | {c['PR_full']:.2f} | "
            f"{c['PR_E']:.2f} ({c['PR_E_fill']*100:.0f}%) | {c['PR_I']:.2f} ({c['PR_I_fill']*100:.0f}%) | "
            f"{c['PR_edge_non_endpoint']:.2f} | {c['edge_interior_cross_fro_energy_share']*100:.2f}% |"
        )
    present_names = {m["name"] for m in payload["models"]}
    for ph in PENDING_PLACEHOLDERS:
        if ph == "Safe FINAL" and "safe_final_stu" in present_names:
            continue
        if ph == "Guard 1B" and "guard_1B_stu" in present_names:
            continue
        if ph == "Unscaled 1B" and "unscaled_1B_stu" in present_names:
            continue
        lines.append(f"| *{ph} (pending)* | — | — | — | — | — | — | — | — | — |")

    lines += [
        "",
        "## 2. `W6a` Spatial Kernel `K = M^T M` Endpoint Coupling",
        "",
        "| Model | Matrix | `α` | `K[0,0]` | `K[127,127]` | `K[0,127]` | **`ρ_LR`** | `ρ_L1,R1` | `ρ_L0,L1` | `ρ_R1,R0` | `t=0%` | `t=127%` | `LR16 Fro rel` | `LR16 |corr|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["models"]:
        mname = m["name"]
        a = payload["w6a"][mname]
        alpha_s = "—" if a["alpha_vs_step0"] is None else f"{a['alpha_vs_step0']:.3f}"
        for mkey in ("W", "dW", "W_minus_alpha_W0"):
            km = a[mkey]
            if km is None or km.get("zero_matrix"):
                continue
            lines.append(
                f"| `{mname}` | `{mkey}` | {alpha_s if mkey != 'W' else '—'} | "
                f"{km['K_0_0']:.4f} | {km['K_127_127']:.4f} | {km['K_0_127']:+.4f} | "
                f"**{km['rho_LR']:+.4f}** | {km['rho_L1_R1']:+.4f} | {km['rho_L0_L1']:+.4f} | {km['rho_R1_R0']:+.4f} | "
                f"{km['diag_t0_share']*100:.2f}% | {km['diag_t127_share']*100:.2f}% | "
                f"{km['lr_cross_16x16_fro_rel']:.4f} | {km['lr_cross_16x16_mean_abs_corr']:.4f} |"
            )

    lines += [
        "",
        "## 3. `W6b` Boundary Filter Dictionary — Full `W` Dual-Order QR Incremental Energy",
        "",
        "### Order A (Diff-first: `D0 -> D1 -> D2 -> D3 -> Mean4 -> Mean8 -> Ramp8`)",
        "",
        "> `Mean4` adds `dim=0` after `[D0..D3]` because `{D0, D1, D2, D3}` already spans the exact 8D coordinate subspace `{0..3, 124..127}`.",
        "",
        "| Model | `D0` | `D1` | `D2` | `D3` | `Mean4` (d=0) | `Mean8` | `Ramp8` | `Total` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["models"]:
        mname = m["name"]
        st = {s["group"]: s["delta_energy"] for s in payload["w6b"][mname]["full_W"]["qr_diff_first"]["steps"]}
        tot = payload["w6b"][mname]["full_W"]["qr_diff_first"]["total_explained_energy"]
        lines.append(
            f"| `{mname}` | {st['D0']*100:.2f}% | {st['D1']*100:.2f}% | {st['D2']*100:.2f}% | "
            f"{st['D3']*100:.2f}% | {st['Mean4']*100:.2f}% | {st['Mean8']*100:.2f}% | "
            f"{st['Ramp8']*100:.2f}% | {tot*100:.2f}% |"
        )

    lines += [
        "",
        "### Order B (Smooth-first: `Mean8 -> Ramp8 -> Mean4 -> D0 -> D1 -> D2 -> D3`)",
        "",
        "| Model | `Mean8` | `Ramp8` | `Mean4` | `D0` | `D1` | `D2` | `D3` | `Total` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in payload["models"]:
        mname = m["name"]
        st = {s["group"]: s["delta_energy"] for s in payload["w6b"][mname]["full_W"]["qr_smooth_first"]["steps"]}
        tot = payload["w6b"][mname]["full_W"]["qr_smooth_first"]["total_explained_energy"]
        lines.append(
            f"| `{mname}` | {st['Mean8']*100:.2f}% | {st['Ramp8']*100:.2f}% | {st['Mean4']*100:.2f}% | "
            f"{st['D0']*100:.2f}% | {st['D1']*100:.2f}% | {st['D2']*100:.2f}% | "
            f"{st['D3']*100:.2f}% | {tot*100:.2f}% |"
        )

    lines += [
        "",
        "## 4. `W6b` Spotlight: Top-5 SVs (`v01_1B` vs `safe_1B_stu` vs `v01_final_stu`)",
        "",
    ]
    for mname in ("v01_1B", "safe_1B_stu", "v01_final_stu", "v01_C5", "safe_500M_stu"):
        if mname not in payload["w6b"]:
            continue
        lines += [
            f"### `{mname}`",
            "",
            "| SV | `σ` | `Edge%` | `sh0%` | `sh1-3%` | `sh4-7%` | `sh8-15%` | Top Canon (`|cos|`) | Top Ext (`|cos|`) | Raw `D0/D1/D2/D3` max | Smooth-first `D0+D1+D2+D3` res% |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|",
        ]
        for sv in payload["w6b"][mname]["top_sv"][:5]:
            sh = sv["shells"]
            rc = sv["raw_canonical"]
            sf = {s["group"]: s["delta_energy"] for s in sv["qr_smooth_first"]["steps"]}
            hi_res = sf["D0"] + sf["D1"] + sf["D2"] + sf["D3"]
            raw_d = f"{rc['D0']['max_abs_cos']:.2f}/{rc['D1']['max_abs_cos']:.2f}/{rc['D2']['max_abs_cos']:.2f}/{rc['D3']['max_abs_cos']:.2f}"
            lines.append(
                f"| SV{sv['k']} | {sv['sigma']:.3f} | {sv['edge_energy_share']*100:.1f}% | "
                f"{sh['shell_0']*100:.1f}% | {sh['shell_1_3']*100:.1f}% | {sh['shell_4_7']*100:.1f}% | {sh['shell_8_15']*100:.1f}% | "
                f"`{sv['top_canonical_name']}` ({sv['top_canonical_cos']:.2f}) | "
                f"`{sv['top_extended_name']}` ({sv['top_extended_cos']:.2f}) | `{raw_d}` | {hi_res*100:.1f}% |"
            )
        lines.append("")

    # Explicit edge tap readout for v01_1B SV3/SV4 vs safe_1B_stu SV3/SV4
    if "v01_1B" in payload["w6b"] and "safe_1B_stu" in payload["w6b"]:
        lines += ["### Edge Sample Profiles (first 8 / last 8 taps, rounded 3 dp)", ""]
        for mname in ("v01_1B", "safe_1B_stu"):
            for k_idx in (0, 1, 2, 3):
                sv = payload["w6b"][mname]["top_sv"][k_idx]
                l8 = ", ".join(f"{x:+.3f}" for x in sv["left_16_taps"][:8])
                r8 = ", ".join(f"{x:+.3f}" for x in sv["right_16_taps"][-8:])
                lines.append(f"- `{mname} SV{k_idx+1}`: L[0:8]=`[{l8}]` | R[120:128]=`[{r8}]`")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--edge-n", type=int, default=16)
    parser.add_argument("--extra-models", type=str, default="", help="name=bundle_dir:component[:step0_ref],...")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    model_specs = list(DEFAULT_MODELS) + _parse_extra_models(args.extra_models)
    weights: Dict[str, np.ndarray] = {}
    for mname, bdir, comp, _ref in model_specs:
        w = _load_proj_weight(bdir, comp)
        if w.shape != (448, 128):
            raise RuntimeError(f"Unexpected stem.proj.weight shape for {mname}: {w.shape}")
        weights[mname] = w
        print(f"[load] {mname:14s}: shape={w.shape} norm={np.linalg.norm(w):.4f}", flush=True)

    w6a_out: Dict[str, Any] = {}
    w6b_out: Dict[str, Any] = {}
    w6c_out: Dict[str, Any] = {}
    diag_by_model: Dict[str, Sequence[float]] = {}
    figures_written: List[str] = []

    for mname, _bdir, _comp, ref in model_specs:
        w = weights[mname]
        w0 = None if ref is None else weights[ref]
        w6a_out[mname] = compute_w6a_kernel_audit(w, w0, edge_n=args.edge_n)
        w6b_out[mname] = compute_w6b_boundary_audit(w, top_k=args.top_k, edge_n=args.edge_n)
        w6c_out[mname] = compute_w6c_edge_subspace_pr(w, edge_n=args.edge_n)
        diag_by_model[mname] = w6a_out[mname]["W"]["diag_norm"]
        if not args.skip_figures and (
            mname in PLOT_MODELS
            or mname.endswith("_final_stu")
            or (mname not in {x[0] for x in DEFAULT_MODELS} and mname.endswith("_stu"))
        ):
            fig_path = args.fig_dir / f"w6a_kernel_{mname}.png"
            _plot_w6a_kernel_figure(mname, w, w6a_out[mname]["W"]["rho_LR"], fig_path, edge_n=args.edge_n)
            figures_written.append(str(fig_path))
        print(
            f"[done] {mname:14s}: rho_LR={w6a_out[mname]['W']['rho_LR']:+.4f} "
            f"EP={w6c_out[mname]['endpoint_only_energy_share']*100:.2f}% "
            f"PR_E={w6c_out[mname]['PR_E']:.2f} PR_I={w6c_out[mname]['PR_I']:.2f}",
            flush=True,
        )

    if not args.skip_figures:
        traj_path = args.fig_dir / "w6a_diagonal_trajectory.png"
        _plot_diagonal_trajectory(diag_by_model, traj_path)
        figures_written.append(str(traj_path))

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-29m-v0-2-w6-endpoint-edge-audit/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "edge_n": int(args.edge_n),
        "top_k": int(args.top_k),
        "models": [
            {"name": n, "bundle_dir": str(d), "component": c, "step0_ref": r}
            for n, d, c, r in model_specs
        ],
        "figures": figures_written,
        "w6a": w6a_out,
        "w6b": w6b_out,
        "w6c": w6c_out,
    }
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    _write_json_atomic(out_json, payload)
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json}, {out_md}, and {len(figures_written)} figures", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
