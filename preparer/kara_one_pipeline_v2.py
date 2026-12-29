#!/usr/bin/env python3
"""Kara-One pipeline v2 — fixed member detection.

Bug fix 2026-12-23: v1 filtered members by the literal name "Acquisition 01
Data.set/.fdt", but the acquisition NUMBER varies per participant (MM21="01",
MM05="232") and some archives keep duplicate copies under set_files/.
v2: cache the tar listing per subject, match ANY "Acquisition <n> Data.set/.fdt",
pick the (acquisition, directory) pair that has BOTH .set and .fdt with the
shallowest path (top-level preferred over set_files/ duplicates), extract only
that pair (MNE needs them colocated).

14 archives: MM05 MM08 MM09 MM10 MM11 MM12 MM14 MM15 MM16 MM18 MM19 MM20 MM21 P02.
Stages: download (resume) -> list (cached) -> selective extract -> delete
archive -> ingest (local_ingest --ext .set --exclude CB1,CB2).
"""
import os, re, subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/karaone"
STAGING = WORK / "stream_staging/karaone"
LIST_CACHE = WORK / "logs/karaone_lists"
BASE = "https://www.cs.toronto.edu/~complingweb/data/karaOne"
SUBJECTS = ["MM05","MM08","MM09","MM10","MM11","MM12","MM14","MM15","MM16","MM18","MM19","MM20","MM21","P02"]
DS = "karaone"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def get_listing(subj, arch):
    """tar -tjf with on-disk cache (listing a 2GB bz2 takes ~5 min)."""
    LIST_CACHE.mkdir(parents=True, exist_ok=True)
    cache = LIST_CACHE / f"{subj}.txt"
    if cache.exists():
        return cache.read_text().splitlines()
    log(f"{subj}: listing archive (slow, ~5min)...")
    r = run(["tar", "-tjf", str(arch)])
    if r.returncode != 0:
        log(f"{subj}: LIST FAILED {r.stderr[-200:]}")
        return None
    cache.write_text(r.stdout)
    return r.stdout.splitlines()

def pick_members(listing):
    """Return a colocated .set/.fdt pair; Acquisition naming first, generic fallback."""
    pairs = {}
    for line in listing:
        m = re.match(r"^(.*)/Acquisition (\d+) Data\.(set|fdt)$", line.strip())
        if m:
            dirp, acq, ext = m.group(1), m.group(2), m.group(3)
            pairs.setdefault((acq, dirp), {})[ext] = line.strip()
    cands = [(acq, dirp, d) for (acq, dirp), d in pairs.items() if "set" in d and "fdt" in d]
    if cands:
        cands.sort(key=lambda x: (x[1].count("/"), int(x[0])))
        acq, dirp, d = cands[0]
        log(f"  chosen: acquisition {acq} at {dirp} ({len(cands)} candidate pair(s))")
        return d["set"], d["fdt"]

    # P02 uses EEG_SPEECH_TEST_20140530.set/.fdt, not "Acquisition <n> Data".
    # Never pair across directories: MNE needs the .fdt beside its .set.
    # Preserve the same shallowest-path rule used for Acquisition pairs.
    generic = {}
    for line in listing:
        m = re.match(r"^(.*)/([^/]+)\.(set|fdt)$", line.strip(), re.IGNORECASE)
        if m:
            dirp, stem, ext = m.group(1), m.group(2), m.group(3).lower()
            generic.setdefault((dirp, stem), {})[ext] = line.strip()
    fallback = [(dirp, stem, d) for (dirp, stem), d in generic.items()
                if "set" in d and "fdt" in d]
    if not fallback:
        return None
    fallback.sort(key=lambda x: (x[0].count("/"), x[0], x[1]))
    dirp, stem, d = fallback[0]
    log(f"  chosen generic same-directory pair: {stem} at {dirp} ({len(fallback)} candidate pair(s))")
    return d["set"], d["fdt"]

def stage_download_extract():
    MIRROR.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    probe_mm21 = WORK / "stream_staging/kara_probe/MM21.tar.bz2"
    if probe_mm21.exists() and not (MIRROR / "MM21.tar.bz2").exists():
        log("reusing kara_probe MM21.tar.bz2")
        subprocess.run(["mv", str(probe_mm21), str(MIRROR / "MM21.tar.bz2")])
    for subj in SUBJECTS:
        marker = STAGING / subj / ".extracted"
        if marker.exists():
            log(f"{subj}: already extracted, skip")
            continue
        arch = MIRROR / f"{subj}.tar.bz2"
        if not arch.exists():
            log(f"{subj}: downloading...")
            r = run(["curl", "-gsL", "-m", "3600", "-C", "-", f"{BASE}/{subj}.tar.bz2", "-o", str(arch)])
            if r.returncode != 0:
                log(f"{subj}: DOWNLOAD FAILED rc={r.returncode}"); continue
        log(f"{subj}: archive {arch.stat().st_size/1e9:.2f}GB")
        listing = get_listing(subj, arch)
        if listing is None:
            continue
        pick = pick_members(listing)
        if not pick:
            log(f"{subj}: NO .set/.fdt pair found — archive kept for manual review")
            continue
        dest = STAGING / subj
        dest.mkdir(parents=True, exist_ok=True)
        log(f"{subj}: extracting {len(pick)} members")
        r = run(["tar", "-xjf", str(arch), "-C", str(dest)] + list(pick))
        if r.returncode != 0:
            log(f"{subj}: EXTRACT FAILED {r.stderr[-300:]}"); continue
        marker.write_text("ok")
        arch.unlink()
        log(f"{subj}: extracted, archive deleted")
    log("download+extract stage done")

def stage_ingest():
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
