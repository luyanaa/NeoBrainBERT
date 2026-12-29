#!/usr/bin/env python3
"""Selectively download ONLY the .bdf EEG files from NEMAR nm000265 (GuttmannFlury2025_MI).
Skips .avi video (18GB), sourcedata zips (26GB), and metadata. Preserves sub-X/ses-Y/eeg/ structure.
Resume-safe (skips existing correct-size files)."""
import json, os, subprocess, sys

MAN = "/tmp/nm265.json"
OUT = "mirrors/gutm_mi"
os.makedirs(OUT, exist_ok=True)

m = json.load(open(MAN))
bdfs = [f for f in m if f["path"].lower().endswith(".bdf")]
total = sum(f["size"] for f in bdfs)
print(f"{len(bdfs)} .bdf files, total {total/1e9:.2f}GB", flush=True)

ok = fail = 0
for i, f in enumerate(bdfs):
    rel = f["path"]
    dest = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
        ok += 1
        continue
    r = subprocess.run(["curl", "-s", "-L", "-A", "moabb-ingest/1.0", "--max-time", "1800",
                        "-o", dest, f["bytes_url"]])
    good = os.path.exists(dest) and os.path.getsize(dest) == f["size"]
    if good:
        ok += 1
    else:
        fail += 1
        print(f"  FAIL {rel} {os.path.getsize(dest) if os.path.exists(dest) else 0}/{f['size']}", flush=True)
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/{len(bdfs)} done (ok={ok} fail={fail})", flush=True)
print(f"ALL_DONE ok={ok} fail={fail}", flush=True)
