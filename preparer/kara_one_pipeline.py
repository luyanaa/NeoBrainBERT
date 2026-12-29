#!/usr/bin/env python3
"""Kara-One full download + selective extract + ingest driver.

Source: https://www.cs.toronto.edu/~complingweb/data/karaOne/<SUBJ>.tar.bz2
14 archives verified present (HEAD 200) 2026-12-23:
  MM05 MM08 MM09 MM10 MM11 MM12 MM14 MM15 MM16 MM18 MM19 MM20 MM21 P02
(MM06/07/13/17 are 404.)

Each archive contains p/spoclab/users/szhao/EEG/data/<SUBJ>/ with
"Acquisition 01 Data.set" + ".fdt" (62ch@1kHz continuous, verified on MM21)
plus large non-EEG files (.wav/.animu/.3d) that we skip via selective extract.

Disk strategy: download one archive -> selective extract (.set/.fdt only,
preserving relative paths so MNE finds the .fdt next to the .set) -> delete
archive. Peak disk ~ max(archive) + extracted .fdt total (~0.5GB/subject).

MM21.tar.bz2 already present at stream_staging/kara_probe/MM21.tar.bz2 is
moved into the mirror (no re-download).

Stages: download+extract (--download-only to stop before ingest), ingest.
"""
import os, subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/karaone"
STAGING = WORK / "stream_staging/karaone"
BASE = "https://www.cs.toronto.edu/~complingweb/data/karaOne"
SUBJECTS = ["MM05","MM08","MM09","MM10","MM11","MM12","MM14","MM15","MM16","MM18","MM19","MM20","MM21","P02"]
DS = "karaone"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def stage_download_extract():
    MIRROR.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    # reuse existing MM21 archive
    probe_mm21 = WORK / "stream_staging/kara_probe/MM21.tar.bz2"
    if probe_mm21.exists() and not (MIRROR / "MM21.tar.bz2").exists():
        log("reusing kara_probe MM21.tar.bz2")
        subprocess.run(["mv", str(probe_mm21), str(MIRROR / "MM21.tar.bz2")])
    for subj in SUBJECTS:
        arch = MIRROR / f"{subj}.tar.bz2"
        marker = STAGING / subj / ".extracted"
        if marker.exists():
            log(f"{subj}: already extracted, skip")
            continue
        # 1. download (resume)
        if not arch.exists():
            log(f"{subj}: downloading {arch.name}...")
            r = run(["curl", "-gsL", "-m", "3600", "-C", "-", f"{BASE}/{subj}.tar.bz2", "-o", str(arch)])
            if r.returncode != 0:
                log(f"{subj}: DOWNLOAD FAILED rc={r.returncode} {r.stderr[-200:]}"); continue
        log(f"{subj}: archive {arch.stat().st_size/1e9:.2f}GB")
        # 2. list contents, find .set/.fdt members
        r = run(["tar", "-tjf", str(arch)])
        if r.returncode != 0:
            log(f"{subj}: tar list FAILED {r.stderr[-200:]}"); continue
        members = [m for m in r.stdout.splitlines()
                   if m.endswith(("Acquisition 01 Data.set", "Acquisition 01 Data.fdt"))]
        if not members:
            log(f"{subj}: NO .set/.fdt members found! skipping"); continue
        log(f"{subj}: extracting {len(members)} members")
        # 3. selective extract preserving paths
        dest = STAGING / subj
        dest.mkdir(parents=True, exist_ok=True)
        r = run(["tar", "-xjf", str(arch), "-C", str(dest)] + members)
        if r.returncode != 0:
            log(f"{subj}: EXTRACT FAILED {r.stderr[-300:]}"); continue
        marker.write_text("ok")
        # 4. delete archive to cap disk
        arch.unlink()
        log(f"{subj}: extracted, archive deleted")
    log("download+extract stage done")

def stage_ingest():
    log("ingest stage: local_ingest --ext .set")
    cmd = [str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
           "--ds", DS, "--src-dir", str(STAGING), "--ext", ".set",
           "--subject-regex", r"(?P<subject>(?:MM|P)[0-9]+)",
           "--exclude", "CB1,CB2", "--units", "uV"]
    log("running: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=WORK,
                       env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                            "TMPDIR": str(WORK / "tmp")})
    log(f"ingest exit={r.returncode}")
    return r.returncode

if __name__ == "__main__":
    stage_download_extract()
    if "--download-only" not in sys.argv:
        rc = stage_ingest()
        sys.exit(rc)
    log("DRIVER DONE (download+extract only)")
