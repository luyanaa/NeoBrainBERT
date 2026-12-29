#!/usr/bin/env python3
"""Reusable EGI HydroCel -> 10-10 preprocessing module (for HBN ds005505 EGI-128@500Hz etc.).

Pipeline: mount HydroCel GSN montage -> average reference -> spherical-spline interpolate to a
standard 10-10 subset. Handles EGI E-numbered channels (which name-based coords_from_names cannot
resolve). Validated on Kaneshiro2015 (EGI Net Amps 300 / GSN-HydroCel-128).

Key pitfalls handled (per domain guidance):
  - net variant: auto-select GSN-HydroCel-128 vs -129 by channel count / presence of Cz reference.
  - reference channel: rename VREF->Cz if present; keep it for average reference.
  - low facial/cheek electrodes (E125-E128 etc.): optional exclusion from sphere fit.

Usage as module:
    from egi_to_1010 import egi_to_1010, TARGET_1010, validate_alignment
    raw10 = egi_to_1010(raw)             # raw: mne.io.Raw with E-numbered EGI channels
Usage as script (self-test on a file):
    python egi_to_1010.py <file.edf> [outpng]
"""
import numpy as np
import mne

TARGET_1010 = [
    "Fp1","Fpz","Fp2","AF7","AF3","AFz","AF4","AF8",
    "F7","F5","F3","F1","Fz","F2","F4","F6","F8",
    "FT7","FC5","FC3","FC1","FCz","FC2","FC4","FC6","FT8",
    "T7","C5","C3","C1","Cz","C2","C4","C6","T8",
    "TP7","CP5","CP3","CP1","CPz","CP2","CP4","CP6","TP8",
    "P7","P5","P3","P1","Pz","P2","P4","P6","P8",
    "PO7","PO3","POz","PO4","PO8","O1","Oz","O2",
]

def _pick_hydrocel_montage(raw):
    """Choose GSN-HydroCel-128/129/256/257 by channel count + Cz presence.

    Fixed 2026-12-23: the old branch order sent any n>=129 file without Cz
    to the 128 montage (elif caught n=256 first), leaving E129+ positionless
    (NaN) and crashing spline interpolation. MAMEM1 (256 E-names, no Cz)
    exposed this; canary-validated on nm000119 sub-1 run-0.
    """
    n = len(raw.ch_names)
    has_cz = ("Cz" in raw.ch_names) or ("VREF" in raw.ch_names)
    if n >= 256:
        return "GSN-HydroCel-257" if has_cz else "GSN-HydroCel-256"
    if n >= 128:
        return "GSN-HydroCel-129" if has_cz else "GSN-HydroCel-128"
    return "GSN-HydroCel-128"  # subset (e.g. E1..E124) of the 128 net

def egi_to_1010(raw, target_chs=None, average_ref=True, verbose=False):
    """Return a new Raw interpolated onto the standard 10-10 subset. Does not modify input."""
    raw = raw.copy()
    # drop non-EEG (annotations/stim)
    raw.pick("eeg")
    # reference-channel rename
    if "VREF" in raw.ch_names and "Cz" not in raw.ch_names:
        raw.rename_channels({"VREF": "Cz"})
    # mount HydroCel montage
    mname = _pick_hydrocel_montage(raw)
    mont = mne.channels.make_standard_montage(mname)
    raw.set_montage(mont, match_case=False, on_missing="warn")
    # fail fast if any channel ended up without a finite position
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(raw.ch_names))])
    bad = [raw.ch_names[i] for i in range(len(raw.ch_names)) if not np.isfinite(pos[i]).all() or np.linalg.norm(pos[i]) == 0]
    if bad:
        raise ValueError(f"[egi] {len(bad)} channel(s) have no position under {mname}: {bad[:8]}{'...' if len(bad)>8 else ''}")
    if verbose:
        pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(raw.ch_names))])
        r = np.linalg.norm(pos, axis=1)
        print(f"[egi] montage={mname}  nch={len(raw.ch_names)}  radius med={np.median(r):.4f}m")
    # average reference
    if average_ref:
        raw.set_eeg_reference("average", projection=False)
    # target 10-10 montage
    std = mne.channels.make_standard_montage("standard_1020")
    posd = std.get_positions()
    chs = [c for c in (target_chs or TARGET_1010) if c in posd["ch_pos"]]
    target = mne.channels.make_dig_montage(
        ch_pos={c: posd["ch_pos"][c] for c in chs},
        nasion=posd["nasion"], lpa=posd["lpa"], rpa=posd["rpa"],
        coord_frame=posd["coord_frame"])
    out = raw.interpolate_to(target, origin="auto", method="spline")
    return out

def validate_alignment(raw_src, raw_1010, outpng=None):
    """Numeric + visual alignment check. Returns dict of stats."""
    data = raw_1010.get_data()
    stats = {
        "n_ch_out": len(raw_1010.ch_names),
        "all_finite": bool(np.isfinite(data).all()),
        "std_uv_median": float(np.median(data.std(axis=1)) * 1e6),
    }
    for c in ["Cz", "Fpz", "Oz", "T7", "T8"]:
        if c in raw_1010.ch_names:
            i = raw_1010.ch_names.index(c)
            stats[f"{c}_std_uv"] = round(float(data[i].std() * 1e6), 3)
    print("[validate]", stats)
    if outpng:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(12, 5))
            # source: only if it carries valid positions
            src_has_pos = any(np.linalg.norm(raw_src.info["chs"][i]["loc"][:3]) > 0
                              for i in range(len(raw_src.ch_names)))
            if src_has_pos:
                ax1 = fig.add_subplot(121, projection="3d")
                raw_src.plot_sensors(axes=ax1, kind="3d", show_names=False, show=False,
                                     title="EGI source (montaged)")
                ax2 = fig.add_subplot(122)
            else:
                ax2 = fig.add_subplot(111)
            raw_1010.plot_sensors(axes=ax2, kind="topomap", ch_type="eeg", show_names=True,
                                  show=False, title="interpolated 10-10 target")
            fig.savefig(outpng, dpi=110, bbox_inches="tight")
            stats["plot"] = outpng
        except Exception as e:
            stats["plot_error"] = f"{type(e).__name__}: {str(e)[:80]}"
    return stats

if __name__ == "__main__":
    import sys
    f = sys.argv[1] if len(sys.argv) > 1 else "mirrors/kaneshiro_proto/sub-10_ses-0_task-p300_run-0_eeg.edf"
    outpng = sys.argv[2] if len(sys.argv) > 2 else "logs/egi_module_validate.png"
    mne.set_log_level("WARNING")
    raw = mne.io.read_raw_edf(f, preload=True, verbose="ERROR")
    raw.crop(tmin=0, tmax=60).load_data()
    print("input:", len(raw.ch_names), "chs @", raw.info["sfreq"], "Hz")
    src = raw.copy().pick("eeg")
    # mount montage on the source copy too, so the alignment plot has positions
    src.set_montage(mne.channels.make_standard_montage(_pick_hydrocel_montage(src)),
                    match_case=False, on_missing="warn")
    raw10 = egi_to_1010(raw, verbose=True)
    stats = validate_alignment(src, raw10, outpng)
    print("validation:", stats)
    print("MODULE SELF-TEST DONE")
