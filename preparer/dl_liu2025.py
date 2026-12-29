#!/usr/bin/env python3
"""Selectively download the Liu2025 .bdf subset (ses-0pre, 27 subjects) from NEMAR nm000270.
Skips the 30.83GB BrainVision sourcedata and metadata. Resume-safe."""
import json, os, subprocess, urllib.request

MAN = "/tmp/nm270.json"
if not os.path.exists(MAN):
    urllib.request.urlretrieve("https://data.nemar.org/nm000270/latest/manifest.json", MAN)
OUT = "mirrors/liu2025"
os.makedirs(OUT, exist_ok=True)

m = json.load(open(MAN))
bdfs = [f for f in m if f["path"].lower().endswith(".bdf")]
total = sum(f["size"] for f in bdfs)
print(f"{len(bdfs)} .bdf files, total {total/1e9:.2f}GB", flush=True)

ok = fail = 0
for i, f in enumerate(bdfs):
    dest = os.path.join(OUT, f["path"])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
        ok += 1; continue
    subprocess.run(["curl", "-s", "-L", "-A", "moabb-ingest/1.0", "--max-time", "1800",
                    "-o", dest, f["bytes_url"]])
    good = os.path.exists(dest) and os.path.getsize(dest) == f["size"]
    if good: ok += 1
    else:
        fail += 1
        print(f"  FAIL {f['path']}", flush=True)
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/{len(bdfs)} (ok={ok} fail={fail})", flush=True)
print(f"ALL_DONE ok={ok} fail={fail}", flush=True)
