#!/usr/bin/env python3
"""Probe one Kara-One subject tar.bz2: download, extract, list, probe raw EEG files."""
import os, sys, json, shutil, tarfile, urllib.request, collections
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
STAGE = WORK / "stream_staging" / "kara_probe"
BASE = "http://www.cs.toronto.edu/~complingweb/data/karaOne/"
SUBJ = sys.argv[1] if len(sys.argv) > 1 else "MM21"

def log(m):
    print(m, flush=True)

STAGE.mkdir(parents=True, exist_ok=True)
tz = STAGE / f"{SUBJ}.tar.bz2"
part = STAGE / f"{SUBJ}.tar.bz2.part"
if not tz.exists():
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(BASE + SUBJ + ".tar.bz2",
                                 headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={have}-"})
    log(f"downloading {SUBJ}.tar.bz2 (resume from {have/1e6:.1f}MB) ...")
    with urllib.request.urlopen(req, timeout=180) as r, open(part, "ab") as f:
        if r.status == 200 and have > 0:
            f.seek(0); f.truncate()
        shutil.copyfileobj(r, f, 1024 * 1024)
    os.replace(part, tz)
log(f"tar.bz2 size {tz.stat().st_size/1e9:.2f} GB")

ex = STAGE / SUBJ
if not ex.exists():
    ex.mkdir(parents=True)
    log("extracting ...")
    with tarfile.open(tz) as t:
        t.extractall(ex)
files = [p for p in ex.rglob("*") if p.is_file()]
log(f"{len(files)} files extracted")
ext = collections.Counter(p.suffix.lower() for p in files)
log("extensions: " + str(ext.most_common(12)))
big = sorted(files, key=lambda p: -p.stat().st_size)[:15]
for p in big:
    log(f"  {p.relative_to(ex)}  {p.stat().st_size/1e6:.1f} MB")

# probe raw EEG files FIRST (never *_features.mat derivatives)
raw_exts = (".cnt", ".set", ".edf", ".bdf", ".fif", ".gdf", ".vhdr")
cand = sorted([p for p in files if p.suffix.lower() in raw_exts],
              key=lambda p: -p.stat().st_size)
result = {"subject": SUBJ, "n_files": len(files), "extensions": ext.most_common(12),
          "largest": [str(p.relative_to(ex)) for p in big[:8]],
          "raw_candidates": [str(p.relative_to(ex)) for p in cand]}
import mne, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
from neobert.eeg.data import coords_from_names
readers = {".cnt": mne.io.read_raw_cnt, ".edf": mne.io.read_raw_edf,
           ".bdf": mne.io.read_raw_bdf, ".set": mne.io.read_raw_eeglab,
           ".fif": mne.io.read_raw_fif, ".gdf": mne.io.read_raw_gdf,
           ".vhdr": mne.io.read_raw_brainvision}
for p in cand:
    log(f"probing raw EEG: {p.relative_to(ex)} ({p.stat().st_size/1e6:.1f}MB, {p.suffix})")
    try:
        raw = readers[p.suffix.lower()](str(p), preload=False, verbose="ERROR")
        ch = list(raw.ch_names)
        unresolved = []
        for nm in ch:
            try:
                coords_from_names([nm], strict=True, normalize=False)
            except Exception:
                unresolved.append(nm)
        info = {"file": str(p.relative_to(ex)), "n_ch": len(ch),
                "sfreq": float(raw.info["sfreq"]),
                "dur_s": round(raw.n_times / raw.info["sfreq"], 1),
                "ch_types": sorted(set(raw.get_channel_types())),
                "ch_names": ch, "unresolved_coords": unresolved}
        result.setdefault("probes", []).append(info)
        log("probe: " + json.dumps({k: v for k, v in info.items() if k != "ch_names"})[:900])
    except Exception as e:
        result.setdefault("probes", []).append(
            {"file": str(p.relative_to(ex)), "error": f"{type(e).__name__}: {str(e)[:300]}"})
        log("probe error: " + str(e)[:200])

out = STAGE / f"{SUBJ}_probe.json"
out.write_text(json.dumps(result, indent=1, default=str))
log("wrote " + str(out))
log("RESULT " + json.dumps(result, default=str)[:1500])
