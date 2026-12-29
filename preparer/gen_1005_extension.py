#!/usr/bin/env python3
"""Generate 10-05 extension entries for NeoBrainBERT's CHANNEL_3D_POSITIONS.

Rationale: the existing table is a hand-crafted spherical template (x right,
y anterior, z superior; bilateral pairs exact +/-x). MNE standard_1005 positions
come from a different head model (direction dot vs table 0.97-1.00), so they
must NOT be used verbatim. Instead:
  1. MNE standard_1005 provides only the *relative* geometry (which electrodes
     are neighbours of a query name, and at what angular distance).
  2. Query positions are inverse-distance-weighted interpolations of the
     *table's own* anchor positions (k=6 nearest anchors by angular distance
     in MNE frame, weight 1/(theta+0.05)^2).
  3. Bilateral query pairs are symmetrised to exact +/-x; midline queries snap
     x to 0. Existing entries are never modified.

Output: python literal dict entries (rounded to 3 decimals, matching table
style) for every standard_1005 name not currently resolvable.
"""
import json
import numpy as np
import mne
import sys

sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
import neobert.eeg.data as D

m = mne.channels.make_standard_montage("standard_1005")
pos = m.get_positions()["ch_pos"]
mne_names = [n for n in m.ch_names if n in pos]
P_mne = np.array([pos[n] for n in mne_names], dtype=float)

# --- resolvable set under current table (via _canonical_name) ---
resolvable = set()
for n in mne_names:
    if D._canonical_name(n) is not None:
        resolvable.add(n)
queries = [n for n in mne_names if n not in resolvable]
anchors = [n for n in mne_names if n in resolvable]
print(f"mne standard_1005: {len(mne_names)} names; resolvable {len(resolvable)}; queries {len(queries)}; anchors {len(anchors)}")

# --- sphere fit for direction frames (neighbour selection only) ---
def fit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    R = float(np.sqrt(sol[3] + (c ** 2).sum()))
    resid = np.abs(np.linalg.norm(P - c, axis=1) - R)
    return c, R, float(resid.max()), float(resid.mean())

c_mne, R_mne, rmax, rmean = fit_sphere(P_mne)
print(f"MNE sphere: center={np.round(c_mne,4)} R={R_mne:.4f} resid max={rmax:.4f} mean={rmean:.4f}")

def unit_dirs(P, c):
    V = P - c
    return V / np.linalg.norm(V, axis=1, keepdims=True)

U_mne = unit_dirs(P_mne, c_mne)
anchor_idx = [mne_names.index(a) for a in anchors]
U_anchor = U_mne[anchor_idx]
# table positions for anchors, keyed by canonical lower name
tab_pos = {}
for a in anchors:
    key = D._canonical_name(a)
    tab_pos[a] = np.array(D.CHANNEL_3D_POSITIONS[[k for k in D.CHANNEL_3D_POSITIONS if k.lower() == key][0]], dtype=float)
P_anchor_tab = np.array([tab_pos[a] for a in anchors])

K = 6
result = {}
for q in queries:
    qi = mne_names.index(q)
    u = U_mne[qi]
    cos = U_anchor @ u
    cos = np.clip(cos, -1.0, 1.0)
    theta = np.arccos(cos)
    order = np.argsort(theta)[:K]
    w = 1.0 / (theta[order] + 0.05) ** 2
    p = (w[:, None] * P_anchor_tab[order]).sum(0) / w.sum()
    result[q] = p
    near = [anchors[i] for i in order[:3]]
    print(f"  {q:10s} nearest={near} theta_deg={np.degrees(theta[order[:3]]).round(1)}")

# --- symmetrise bilateral pairs, snap midline ---
# MNE standard_1005 is itself not perfectly symmetric, so pair queries
# geometrically with a 2 mm tolerance (MNE units are metres).
PAIR_TOL = 4.5e-3
MIDLINE_TOL = 2e-3
qset = set(queries)
paired = set()
unpaired_nonmidline = []
final = {}
for q in queries:
    if q in paired:
        continue
    p = result[q]
    mirrored = np.array([-pos[q][0], pos[q][1], pos[q][2]])
    d = np.linalg.norm(P_mne - mirrored, axis=1)
    j = int(np.argmin(d))
    q2 = mne_names[j]
    if d[j] < PAIR_TOL and q2 in qset and q2 != q:
        p2 = result[q2]
        m2 = np.array([-p2[0], p2[1], p2[2]])
        p_new = (p + m2) / 2.0
        if p_new[0] < 0:
            final[q] = p_new
            final[q2] = np.array([-p_new[0], p_new[1], p_new[2]])
        else:
            final[q2] = p_new
            final[q] = np.array([-p_new[0], p_new[1], p_new[2]])
        paired.add(q); paired.add(q2)
    else:
        if abs(pos[q][0]) < MIDLINE_TOL:
            p = p.copy(); p[0] = 0.0  # midline: exact x=0
        else:
            unpaired_nonmidline.append(q)
        final[q] = p
        paired.add(q)
print(f"\npaired+symmetrised: {len([q for q in paired if q in final])} queries; "
      f"unpaired non-midline: {len(unpaired_nonmidline)} {unpaired_nonmidline[:10]}")

# --- validation ---
print("\n=== validation ===")
table_norms = [np.linalg.norm(v) for v in D.CHANNEL_3D_POSITIONS.values()]
new_norms = [np.linalg.norm(v) for v in final.values()]
print(f"table norm range: {min(table_norms):.3f}-{max(table_norms):.3f}")
print(f"new   norm range: {min(new_norms):.3f}-{max(new_norms):.3f}")
# symmetry check
bad = 0
for q, p in final.items():
    mirrored = np.array([-pos[q][0], pos[q][1], pos[q][2]])
    d = np.linalg.norm(P_mne - mirrored, axis=1)
    j = int(np.argmin(d))
    q2 = mne_names[j]
    if d[j] < PAIR_TOL and q2 in final and q2 != q:
        p2 = final[q2]
        err = np.abs(np.array([-p2[0], p2[1], p2[2]]) - p).max()
        if err > 1e-9:
            bad += 1
            print(f"  ASYMMETRY {q}/{q2}: {err}")
print(f"asymmetry violations: {bad}")
# midline check
mid = [(q, p) for q, p in final.items() if abs(pos[q][0]) < MIDLINE_TOL]
print(f"midline queries: {len(mid)}; max |x| = {max((abs(p[0]) for q,p in mid), default=0):.4f}")
# spot check: FFC5h should sit between FC5 and C5
for probe, neighbors in [("FFC5h", ["FC5", "C5"]), ("TPP9h", ["TP9", "P9"]), ("POO4h", ["PO4", "O2"])]:
    if probe in final:
        p = final[probe]
        ds = {n: float(np.linalg.norm(p - tab_pos[n])) for n in neighbors if n in tab_pos}
        print(f"  {probe}: dist to {ds}")

# --- emit literal entries ---
lines = []
for q in sorted(final):
    p = final[q]
    lines.append(f'    "{q}": ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}),')
out = "\n".join(lines)
open("/home/debian/data/eeg_work/1005_extension_entries.py", "w").write(out + "\n")
json.dump({q: [round(float(x), 4) for x in final[q]] for q in final},
          open("/home/debian/data/eeg_work/1005_extension.json", "w"), indent=0)
print(f"\nwrote {len(final)} entries -> 1005_extension_entries.py / .json")
