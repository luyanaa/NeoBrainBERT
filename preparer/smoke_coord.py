#!/usr/bin/env python3
"""Smoke test v2: inject ChineseEEG-2 provided CapTrak coords via montage->FIF->iter_mne_records.
Fixed: BOM-safe electrodes parsing; session-matched electrodes.tsv; fixed staging dir (resume)."""
import sys, csv
from pathlib import Path
sys.path.insert(0, "/home/debian/data/eeg_work")
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
from zip_cd import compute_http_zip_config
from neobert.eeg.remote_zip import zip_index, download_member

URL = "https://china.scidb.cn/download?fileId=5e7fbcd5d5424a9fa8cb65352b844070&traceId=400226ba-c6e0-42a4-bf5d-86761900147a"
SIZE = 5874616455
TMP = Path("/home/debian/data/eeg_work/stream_staging/cne2_smoke")
TMP.mkdir(parents=True, exist_ok=True)

cfg = compute_http_zip_config(URL, SIZE)
acq = dict(cfg); acq["timeout"] = 60
entries = zip_index(acq)
print("total members:", len(entries))

vhdrs = sorted([e for e in entries if e["relpath"].endswith(".vhdr")], key=lambda e: e["size"])
run_vhdr = vhdrs[0]
stem = run_vhdr["relpath"][:-len("_eeg.vhdr")]
session = stem.split("/")[1]  # e.g. ses-garnettdream
print("run stem:", stem, "| session:", session)

# session-matched electrodes.tsv
elec = [e for e in entries if e["relpath"].endswith("electrodes.tsv") and session in e["relpath"]]
e0 = elec[0]
edest = TMP / "electrodes.tsv"
if not edest.exists():
    download_member(e0, edest, timeout=60)

# BOM-safe parse
ch_pos = {}
with open(edest, encoding="utf-8-sig") as f:
    rdr = csv.DictReader(f, delimiter="\t")
    for row in rdr:
        name = (row.get("name") or "").strip()
        try:
            ch_pos[name] = (float(row["x"]), float(row["y"]), float(row["z"]))
        except Exception:
            pass
print("parsed ch_pos:", len(ch_pos), "sample:", list(ch_pos.items())[:2])

# download run triplet (resume-aware)
triplet = {e["relpath"]: e for e in entries if e["relpath"].startswith(stem)}
for relpath, e in triplet.items():
    dest = TMP / Path(relpath).name
    if not (dest.exists() and dest.stat().st_size == e["size"]):
        download_member(e, dest, timeout=180)
vhdr_path = TMP / Path(run_vhdr["relpath"]).name
print("triplet ready:", [p.name for p in TMP.iterdir()][:8])

import mne, numpy as np, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
raw = mne.io.read_raw_brainvision(str(vhdr_path), preload=False, verbose="ERROR")
print("raw channels:", len(raw.ch_names), "sfreq:", raw.info["sfreq"], "ch_names[:4]:", raw.ch_names[:4])

import mne.channels as mc
montage = mc.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
raw.set_montage(montage, match_case=False, on_missing="ignore")
mg = raw.get_montage()
pos = mg.get_positions()["ch_pos"] if mg else {}
print("montage ch_pos after set:", len(pos))

from neobert.eeg.sources import _mne_montage_coords, iter_mne_records
coords = _mne_montage_coords(raw, raw.ch_names)
print("_mne_montage_coords ->", None if coords is None else coords.shape)

fif = TMP / (Path(run_vhdr["relpath"]).name.replace("_eeg.vhdr", ".fif"))
if not fif.exists():
    raw.save(str(fif), overwrite=True, verbose="ERROR")
print("fif:", fif.name)
recs = iter_mne_records([str(fif)], dataset_id="chineseeeg2", subject_regex=r"(sub-[A-Za-z0-9]+)",
                        reference_type="unknown", units="uV", coords=True, chunk_seconds=600.0)
first = next(recs, None)
if first is None:
    print("NO records produced")
else:
    print("FIRST RECORD: n_ch=", len(first.channel_names),
          "coords=", None if first.coords is None else first.coords.shape,
          "sfreq=", first.sfreq,
          "signal_shape=", getattr(first.signal, "shape", None) if hasattr(first, "signal") else "n/a")
    print("  ch_names[:4]:", first.channel_names[:4])
    if first.coords is not None:
        print("  coords[0]:", first.coords[0], " coords[1]:", first.coords[1])
print("SMOKE DONE")
