#!/usr/bin/env python3
"""Validate ChineseEEG-2 sub-01: compute http_zip config, zip_index, download the
smallest .vhdr member via download_member, parse channel count/names/sfreq."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "/home/debian/data/eeg_work")
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
from zip_cd import compute_http_zip_config
from neobert.eeg.remote_zip import zip_index, download_member

URL = "https://china.scidb.cn/download?fileId=5e7fbcd5d5424a9fa8cb65352b844070&traceId=400226ba-c6e0-42a4-bf5d-86761900147a"
SIZE = 5874616455

cfg = compute_http_zip_config(URL, SIZE)
print("cd_offset:", cfg["cd_offset"], "directory_bytes:", cfg["directory_bytes"])
acq = dict(cfg); acq["suffixes"] = [".vhdr", ".eeg", ".vmrk"]; acq["timeout"] = 60
entries = zip_index(acq)
vhdrs = [e for e in entries if e["relpath"].lower().endswith(".vhdr")]
vhdrs.sort(key=lambda e: e["size"])
print("n vhdr:", len(vhdrs), "smallest:", vhdrs[0]["relpath"], vhdrs[0]["size"], "bytes")

dest = Path(tempfile.mkdtemp()) / "probe.vhdr"
res = download_member(vhdrs[0], dest, timeout=60)
print("download_member:", res)
txt = dest.read_text(encoding="utf-8", errors="ignore")
KEYS = ["NumberOfChannels", "SamplingInterval", "DataFormat", "DataOrientation", "BinaryFormat"]
for line in txt.splitlines():
    if any(k in line for k in KEYS):
        print("  ", line)
# channel names are in [Channel Infos] as ChN=Name,...
names = []
for line in txt.splitlines():
    s = line.strip()
    if s.startswith("Ch") and "=" in s and not s.startswith(";"):
        name = s.split("=", 1)[1].split(",")[0].strip()
        names.append(name)
print("n channels:", len(names))
print("channel names:", names[:40])
# sfreq
for line in txt.splitlines():
    if "SamplingInterval" in line:
        us = float(line.split("=")[1].strip()); print("sfreq:", 1e6 / us)
