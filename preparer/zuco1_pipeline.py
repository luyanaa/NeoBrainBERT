#!/usr/bin/env python3
"""ZuCo 1.0 pipeline (OSF q3zws) — EGI 128ch@500Hz continuous .mat -> 10-10 fif -> ingest.

Raw data: 273 EEG.mat / 18.11GB (cached filetree logs/zuco1_q3zws_filetree.json;
Preprocessed/ copies are NOT downloaded). Verified on scout: 128ch E1-E128
@500Hz, trials=1 continuous, chanlocs EMPTY -> egi_to_1010 (GSN-HydroCel-128
-> average ref -> spline to 61ch 10-10). MNE read_raw_eeglab reads the .mat
via a .set symlink.

Requires OSF reachable. Download URLs: waterbutler by file id from the cached
filetree (v2 file id == waterbutler guid for osfstorage).

Stages: download -> transform -> ingest. All resumable.
"""
import json, os, subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/zuco1"
STAGING = WORK / "stream_staging/zuco1"
FILETREE = WORK / "logs/zuco1_q3zws_filetree.json"
NODE = "q3zws"
WB = f"https://files.de-1.osf.io/v1/resources/{NODE}/providers/osfstorage"
DS = "zuco1"
MIN_FREE_GB = 40.0  # don't start if disk below this (watcher queue also running)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def free_gb():
    return os.statvfs(WORK).f_bavail * os.statvfs(WORK).f_frsize / 1e9

def raw_files():
    d = json.loads(FILETREE.read_text())
    out = []
    for f in d:
        p = str(f.get("path", ""))
        if p.endswith("EEG.mat") and "/Raw data/" in p:
            out.append({"path": p, "size": f.get("size"), "id": f["id"]})
    return out

def stage_download(files):
    MIRROR.mkdir(parents=True, exist_ok=True)
    log(f"download: {len(files)} files, {sum(f['size'] or 0 for f in files)/1e9:.2f}GB total")
    for i, f in enumerate(files):
        # mirror layout: <task>/<SUBJ>/<file> (drop 'Raw data' component)
        parts = f["path"].split("/")
        rel = Path(parts[0]) / parts[2] / parts[3]
        dest = MIRROR / rel
        if dest.exists() and f["size"] and dest.stat().st_size == f["size"]:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if free_gb() < 10.0:
            log(f"DISK GUARD: free {free_gb():.1f}GB < 10GB, pausing download")
            return False
        url = f"{WB}/{f['id']}"
        r = subprocess.run(["curl", "-gsL", "-m", "900", "-C", "-", url, "-o", str(dest)])
        if r.returncode != 0:
            log(f"  FAIL {f['path']} rc={r.returncode}")
        if (i + 1) % 20 == 0:
            log(f"  [{i+1}/{len(files)}] free={free_gb():.1f}GB")
    log("download done")
    return True

TRANSFORM_CODE = '''
import mne, numpy as np, sys, os
sys.path.insert(0, "/home/debian/data/eeg_work")
sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
mne.set_log_level("ERROR")
from egi_to_1010 import egi_to_1010
src, dst = sys.argv[1], sys.argv[2]
# MNE read_raw_eeglab wants a .set extension; symlink the .mat
link = dst + ".link.set"
if os.path.exists(link): os.unlink(link)
os.symlink(src, link)
try:
    raw = mne.io.read_raw_eeglab(link, preload=True, verbose="ERROR")
finally:
    os.unlink(link)
raw10 = egi_to_1010(raw)
raw10.save(dst, overwrite=True, verbose="ERROR")
print(f"[ok] {os.path.basename(dst)} {len(raw10.ch_names)}ch {raw10.n_times/raw10.info['sfreq']:.0f}s")
'''

def stage_transform():
    STAGING.mkdir(parents=True, exist_ok=True)
    mats = sorted(MIRROR.rglob("*_EEG.mat"))
    log(f"transform: {len(mats)} .mat -> .fif")
    for i, m in enumerate(mats):
        rel = m.relative_to(MIRROR)
        out = STAGING / rel.parent / (m.stem + ".fif")
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([str(WORK / "venv/bin/python"), "-c", TRANSFORM_CODE, str(m), str(out)],
                           cwd=WORK, capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                                "TMPDIR": str(WORK / "tmp")})
        if r.returncode != 0:
            log(f"  FAIL {m.name}: {(r.stderr or r.stdout).strip()[-200:]}")
        elif (i + 1) % 20 == 0:
            log(f"  [{i+1}/{len(mats)}] {r.stdout.strip()[-80:]}")
    log("transform done")

def stage_ingest():
    cmd = [str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
           "--ds", DS, "--src-dir", str(STAGING), "--ext", ".fif",
           "--subject-regex", r"(?P<subject>[A-Z]{3})", "--units", "uV"]
    log("running: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=WORK,
                       env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                            "TMPDIR": str(WORK / "tmp")})
    log(f"ingest exit={r.returncode}")
    return r.returncode

if __name__ == "__main__":
    if free_gb() < MIN_FREE_GB and "--force" not in sys.argv:
        log(f"free {free_gb():.1f}GB < {MIN_FREE_GB}GB minimum, abort (use --force to override)")
        sys.exit(3)
    files = raw_files()
    log(f"{len(files)} raw EEG.mat files queued")
    ok = stage_download(files)
    if not ok:
        sys.exit(4)
    stage_transform()
    rc = stage_ingest()
    sys.exit(rc)
