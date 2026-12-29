#!/usr/bin/env python3
"""MAMEM1 (NEMAR nm000119, Oikonomou2016 SSVEP) EGI pipeline driver.

3 stages, each resumable:
  1. download 47 self-contained .set files (~5.7GB) -> mirrors/mamem/
  2. EGI transform: read_raw_eeglab -> egi_to_1010 (GSN-HydroCel-256 ->
     average ref -> spline to 61ch 10-10) -> mirrors/mamem/stream_staging/*.fif
  3. ingest: local_ingest.py --ds mamem --ext .fif

Canary validated 2026-12-23 on sub-1 run-0: 256ch@250Hz continuous 471.7s,
transform 2.6s, ingest rec=1 win=31 errors=0.
"""
import json, os, subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/mamem"
STAGING = MIRROR / "stream_staging"
NEMAR = "nm000119"
DS = "mamem"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def fetch_manifest():
    import urllib.request
    with urllib.request.urlopen(f"https://data.nemar.org/{NEMAR}/latest/manifest.json", timeout=40) as r:
        m = json.loads(r.read().decode())
    return m if isinstance(m, list) else m.get("files", [])

def stage1_download(files):
    sets = [f for f in files if f["path"].lower().endswith(".set")]
    MIRROR.mkdir(parents=True, exist_ok=True)
    log(f"stage1: {len(sets)} .set files")
    for i, f in enumerate(sets):
        dest = MIRROR / Path(f["path"]).name
        if dest.exists() and dest.stat().st_size == (f.get("size") or -1):
            continue
        url = f.get("bytes_url") or f"https://data.nemar.org/{NEMAR}/latest/{f['path']}"
        tmp = dest.with_suffix(".set.part")
        log(f"  [{i+1}/{len(sets)}] {dest.name} ({(f.get('size') or 0)/1e6:.0f}MB)")
        r = subprocess.run(["curl", "-gsL", "-m", "600", "-C", "-", url, "-o", str(tmp)])
        if r.returncode != 0:
            log(f"    curl failed rc={r.returncode}"); continue
        tmp.rename(dest)
    log("stage1 done")

def stage2_transform():
    STAGING.mkdir(parents=True, exist_ok=True)
    sets = sorted(MIRROR.glob("*.set"))
    log(f"stage2: transform {len(sets)} .set -> .fif")
    code = '''
import mne, sys, time
sys.path.insert(0, "/home/debian/data/eeg_work")
mne.set_log_level("ERROR")
from egi_to_1010 import egi_to_1010
src, dst = sys.argv[1], sys.argv[2]
raw = mne.io.read_raw_eeglab(src, preload=True, verbose="ERROR")
raw10 = egi_to_1010(raw)
raw10.save(dst, overwrite=True, verbose="ERROR")
'''
    for i, s in enumerate(sets):
        dst = STAGING / (s.stem + "_1010.fif")
        if dst.exists():
            continue
        log(f"  [{i+1}/{len(sets)}] {s.name}")
        r = subprocess.run([str(WORK / "venv/bin/python"), "-c", code, str(s), str(dst)],
                           cwd=WORK, capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                                "TMPDIR": str(WORK / "tmp")})
        if r.returncode != 0:
            log(f"    FAIL: {r.stderr.strip()[-300:]}")
    log("stage2 done")

def stage3_ingest():
    log("stage3: local_ingest")
    r = subprocess.run([str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
                        "--ds", DS, "--src-dir", str(STAGING), "--ext", ".fif",
                        "--subject-regex", r"(?P<subject>sub-[0-9]+)"],
                       cwd=WORK, env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                                      "TMPDIR": str(WORK / "tmp")})
    log(f"stage3 exit={r.returncode}")
    return r.returncode

if __name__ == "__main__":
    files = fetch_manifest()
    stage1_download(files)
    stage2_transform()
    rc = stage3_ingest()
    log(f"ALL DONE rc={rc}")
    sys.exit(rc)
