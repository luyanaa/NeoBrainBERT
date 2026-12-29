#!/usr/bin/env python3
"""Download all Wang2021Combined .cnt files from NEMAR nm000131, preserving SXX/ structure."""
import json, os, subprocess, sys

MAN = "/tmp/nm131.json"
OUT = "mirrors/wang2021/cnts"
os.makedirs(OUT, exist_ok=True)

m = json.load(open(MAN))
cnts = [f for f in m if f["path"].lower().endswith(".cnt")]
print(f"{len(cnts)} .cnt files, total {sum(f['size'] for f in cnts)/1e9:.2f}GB", flush=True)

for f in cnts:
    # path like sourcedata/S01/cuijingwen_1_1.cnt -> keep S01/<file>
    p = f["path"]
    parts = p.split("/")
    # find the SXX dir
    sxx = next((x for x in parts if x.startswith("S") and x[1:].isdigit()), None)
    fname = parts[-1]
    dest_dir = os.path.join(OUT, sxx) if sxx else OUT
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, fname)
    if os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
        print(f"skip {dest} (done)", flush=True)
        continue
    print(f"dl {f['size']/1e6:.0f}MB -> {dest}", flush=True)
    r = subprocess.run(["curl", "-s", "-L", "-A", "moabb-ingest/1.0", "--max-time", "1800",
                        "-o", dest, f["bytes_url"]])
    ok = os.path.exists(dest) and os.path.getsize(dest) == f["size"]
    print(f"  {'OK' if ok else 'FAIL'} {os.path.getsize(dest) if os.path.exists(dest) else 0}/{f['size']}", flush=True)
print("ALL_DONE", flush=True)
