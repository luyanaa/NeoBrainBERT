#!/usr/bin/env python3
import json, urllib.request, collections
UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://data.nemar.org/nm001695/v1.0.2"

def gj(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))

def gt(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
        return r.read().decode("utf-8", "ignore")

man = gj(BASE + "/manifest.json")
ext = collections.Counter(); extgb = collections.Counter(); vhdrs = []
for f in man:
    p = f["path"]; e = ".".join(p.split("/")[-1].split(".")[1:]) or "(none)"
    ext[e] += 1; extgb[e] += f.get("size", 0)
    if p.lower().endswith(".vhdr"):
        vhdrs.append((f.get("size", 0), p, f["url"]))
print("extensions:", ext.most_common(10))
print("GB by ext:", [(k, round(v/1e9, 2)) for k, v in extgb.most_common(6)])
print("n .vhdr:", len(vhdrs))
vhdrs.sort()
print("smallest .vhdr:", vhdrs[0][1], vhdrs[0][0], "bytes")

KEYS = ["ChannelCount", "SamplingInterval", "DataFile", "MarkerFile", "DataOrientation", "DataFormat", "SegmentDataPoints"]
txt = gt(vhdrs[0][2])
print("=== vhdr key fields ===")
for line in txt.splitlines():
    if any(k in line for k in KEYS):
        print(" ", line)
inch = False; names = []
for line in txt.splitlines():
    s = line.strip()
    if s.startswith("[Channels]"):
        inch = True; continue
    if inch and s.startswith("["):
        break
    if inch and s and not s.startswith(";"):
        parts = line.split(",")
        if len(parts) >= 2:
            names.append(parts[1].strip())
print("n channels parsed:", len(names))
print("ch names:", names[:70])

# sfreq from SamplingInterval (microseconds)
sfreq = None
for line in txt.splitlines():
    if "SamplingInterval" in line:
        try:
            us = float(line.split("=")[1].strip())
            sfreq = 1e6 / us
        except Exception:
            pass
print("sfreq:", sfreq)
