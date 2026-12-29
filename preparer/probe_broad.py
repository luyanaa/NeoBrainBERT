#!/usr/bin/env python3
"""Broad probe: triage candidate small/medium datasets for the 'many datasets' push.
For each candidate, use multi_acquire indexers to list files, download the smallest
EEG file, and probe with MNE (channel names, sfreq, duration, signal std, units).
Reports which look auto-ingestable vs need a user decision (non-canonical channels,
unit ambiguity, low sfreq, too few channels).

Usage: python probe_broad.py [name ...]   (default: all zenodo/figshare candidates)
"""
import os
import sys
import json
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import multi_acquire as MA

# zenodo/figshare APIs can be slow; raise the default HTTP timeout for indexers
_orig_http_get_json = MA.http_get_json
def _slow_http_get_json(url, timeout=90):
    return _orig_http_get_json(url, timeout=max(timeout, 90))
MA.http_get_json = _slow_http_get_json

import mne
import numpy as np
import warnings
import logging
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

WORK = Path("/home/debian/data/eeg_work")
PROBE_DIR = WORK / "stream_staging" / "broad_probe"

# name -> (source, id, eeg_suffixes)
CANDIDATES = {
    "helsinki_neonatal": ("zenodo", "2547147", (".edf", ".bdf", ".set", ".fif", ".gdf")),
    "sadt_driving":      ("figshare", "12923264", (".edf", ".bdf", ".set", ".fif", ".mat")),
    "emoeeg_mc":         ("figshare", "29152022", (".edf", ".bdf", ".set", ".fif", ".mat")),
    "gao2026":           ("figshare", "30227503", (".edf", ".bdf", ".set", ".fif", ".mat")),
    "dream":             ("figshare", "22133105", (".edf", ".bdf", ".set", ".fif", ".mat", ".zip")),
    "zhou2020":          ("zenodo", "18988317", (".edf", ".bdf", ".set", ".fif", ".mat", ".zip")),
}

CANON = None  # filled lazily


def canon_set():
    global CANON
    if CANON is None:
        sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
        from neobert.eeg.data import CHANNEL_3D_POSITIONS
        CANON = {k.upper() for k in CHANNEL_3D_POSITIONS.keys()}
    return CANON


def log(m):
    print(m, flush=True)


def download(url, dest):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-batch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
        shutil.copyfileobj(r, fh, 1024 * 1024)


def probe_file(path):
    """Return dict with ch info or error."""
    suffix = path.suffix.lower()
    raw = None
    try:
        if suffix == ".edf":
            raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
        elif suffix == ".bdf":
            raw = mne.io.read_raw_bdf(str(path), preload=True, verbose="ERROR")
        elif suffix == ".set":
            raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
        elif suffix == ".fif":
            raw = mne.io.read_raw_fif(str(path), preload=True, verbose="ERROR")
        elif suffix == ".gdf":
            raw = mne.io.read_raw_gdf(str(path), preload=True, verbose="ERROR")
        else:
            return {"error": f"no reader for {suffix}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    ch = raw.ch_names
    sfreq = float(raw.info["sfreq"])
    dur = raw.n_times / sfreq
    try:
        d = raw.get_data(units="uV")
        std = float(np.nanstd(d))
        mx = float(np.nanmax(np.abs(d)))
    except Exception:
        std = mx = None
    canon = canon_set()
    # canonical match (case-insensitive, strip)
    def is_canon(c):
        return c.strip().upper() in canon
    n_canon = sum(1 for c in ch if is_canon(c))
    noncanon = [c for c in ch if not is_canon(c)]
    return {"n_ch": len(ch), "sfreq": sfreq, "dur_s": round(dur, 1),
            "std_uv": std, "max_uv": mx, "ch_names": ch[:8],
            "n_canon": n_canon, "noncanon": noncanon[:12]}


def probe_one(name):
    src, rid, suffixes = CANDIDATES[name]
    log(f"\n=== {name} ({src} {rid}) ===")
    try:
        if src == "zenodo":
            files = MA.zenodo_index(rid)
        elif src == "figshare":
            files = MA.figshare_index(rid)
        else:
            log("  unknown source"); return
    except Exception as e:
        log(f"  index failed: {type(e).__name__}: {str(e)[:120]}"); return
    log(f"  {len(files)} files indexed")
    # pick smallest file matching an eeg suffix
    cands = [f for f in files if any(str(f.get("relpath", "")).lower().endswith(s) for s in suffixes)]
    if not cands:
        log(f"  no file matching suffixes {suffixes}; sample relpaths: "
            f"{[f.get('relpath') for f in files[:6]]}")
        return
    cands.sort(key=lambda f: float(f.get("size") or 0))
    pick = cands[0]
    log(f"  probing smallest: {pick.get('relpath')} ({float(pick.get('size') or 0)/1e6:.1f}MB)")
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    dest = PROBE_DIR / f"{name}{Path(str(pick.get('relpath'))).suffix}"
    try:
        download(pick["url"], dest)
    except Exception as e:
        log(f"  download failed: {type(e).__name__}: {str(e)[:120]}"); return
    # sidecars for .set (.fdt) / brainvision (.eeg,.vmrk)
    res = probe_file(dest)
    log("  " + json.dumps(res, default=str)[:600])
    try:
        dest.unlink()
    except Exception:
        pass


def main():
    names = sys.argv[1:] or list(CANDIDATES.keys())
    for n in names:
        if n in CANDIDATES:
            probe_one(n)
        else:
            log(f"unknown candidate {n}")


if __name__ == "__main__":
    main()
