#!/usr/bin/env python3
"""GrosseWentrup2009 (MPI MI) direct-link driver — Zenodo record 1217449.

"Beamforming in Noninvasive Brain-Computer Interfaces Dataset", CC-BY-4.0.
20 files = 10 subjects x (subjectN.set ~6.7MB + subjectN.fdt ~771MB), 7.81GB.
VERIFIED on subject1.set: 128ch @500Hz, trials=1 CONTINUOUS 3116.7s (~52min).

Stages: download (resume by size) -> local_ingest --ext .set.
Canary mode limits to subject1.
"""
import json, os, subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/grossewentrup2009"
RECORD = "1217449"
DS = "grossewentrup2009"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def fetch_files():
    import urllib.request
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}", timeout=40) as r:
        d = json.loads(r.read().decode())
    return [(f["key"], f["size"], f["links"]["self"]) for f in d["files"]]

def stage_download(canary=False):
    MIRROR.mkdir(parents=True, exist_ok=True)
    files = fetch_files()
    if canary:
        files = [f for f in files if f[0].startswith("subject1.")]
    log(f"downloading {len(files)} files")
    for key, size, url in files:
        dest = MIRROR / key
        if dest.exists() and dest.stat().st_size == size:
            continue
        log(f"  {key} ({size/1e6:.0f}MB)")
        r = subprocess.run(["curl", "-gsL", "-m", "1800", "-C", "-", url, "-o", str(dest)])
        if r.returncode != 0:
            log(f"    FAIL rc={r.returncode}")
    log("download done")

def stage_ingest(canary=False):
    cmd = [str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
           "--ds", DS + ("_canary" if canary else ""),
           "--src-dir", str(MIRROR), "--ext", ".set",
           "--subject-regex", r"(?P<subject>subject[0-9]+)", "--units", "uV"]
    if canary:
        cmd += ["--max-files", "1"]
    log("running: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=WORK,
                       env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                            "TMPDIR": str(WORK / "tmp")})
    log(f"ingest exit={r.returncode}")
    return r.returncode

if __name__ == "__main__":
    canary = "--canary" in sys.argv
    stage_download(canary=canary)
    if "--download-only" not in sys.argv:
        rc = stage_ingest(canary=canary)
        sys.exit(rc)
    log("DRIVER DONE")
