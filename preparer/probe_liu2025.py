#!/usr/bin/env python3
"""Probe the Liu2025 sample: electrodes.tsv frame, channel names vs coords gate, signal."""
import glob, os, re
import numpy as np

tout = "tmp/liu2025_scout"
etsv = glob.glob(tout + "/*_electrodes.tsv")[0]
csjs = glob.glob(tout + "/*_coordsystem.json")[0]
print("=== coordsystem.json ===")
print(open(csjs).read()[:400])
print("=== electrodes.tsv (head) ===")
lines = open(etsv).read().splitlines()
print("\n".join(lines[:6]))
print("... n_electrodes=", len(lines) - 1)

import mne
mne.set_log_level("ERROR")
from neobert.eeg.data import coords_from_names

vhdr = glob.glob(tout + "/*.vhdr")[0]
txt = open(vhdr, encoding="utf-8", errors="replace").read()
d = os.path.dirname(vhdr)
eegs = [p for p in os.listdir(d) if p.endswith(".eeg")]
vmrks = [p for p in os.listdir(d) if p.endswith(".vmrk")]
mm = re.search(r"^DataFile\s*=\s*(\S+)", txt, re.M)
if mm and eegs and mm.group(1) not in eegs:
    txt = re.sub(r"^DataFile\s*=\s*\S+", "DataFile=" + eegs[0], txt, flags=re.M)
mm = re.search(r"^MarkerFile\s*=\s*(\S+)", txt, re.M)
if mm and vmrks and mm.group(1) not in vmrks:
    txt = re.sub(r"^MarkerFile\s*=\s*\S+", "MarkerFile=" + vmrks[0], txt, flags=re.M)
open(vhdr, "w", encoding="utf-8").write(txt)

raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose=False)
ch = list(raw.ch_names)
sf = float(raw.info["sfreq"])
print("=== BrainVision read === nch=%d sfreq=%s dur_s=%s" % (len(ch), sf, round(raw.n_times / sf, 1)))
print("ch_names=", ch)

unresolved = []
for nm in ch:
    try:
        coords_from_names([nm], strict=True, normalize=False)
    except Exception:
        unresolved.append(nm)
print("UNRESOLVED by name (%d):" % len(unresolved), unresolved)
print("resolved count:", len(ch) - len(unresolved))

d = raw.get_data(start=0, stop=int(20 * sf)) * 1e6
print("raw RMS uV (first 8):", [round(float(np.sqrt((x ** 2).mean())), 1) for x in d[:8]])
print("raw std  uV (first 8):", [round(float(x.std()), 1) for x in d[:8]])

# electrode TSV name coverage vs channel names
et_names = set(l.split("\t")[0] for l in lines[1:] if l.strip())
print("electrodes.tsv n_names:", len(et_names))
print("channels NOT in electrodes.tsv:", [c for c in ch if c not in et_names])
