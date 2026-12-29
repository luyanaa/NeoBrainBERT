#!/usr/bin/env python3
"""Lee2021Mobile_ERP direct-link driver (OSF r7s9b sourcedata, 50ch@500Hz).

Layout on OSF: sourcedata/sub-XX/ses-YY/eeg/*_{vhdr,eeg,vmrk} (+ channels.tsv).
VERIFIED 2026-12-23: .vhdr NumberOfChannels=50, SamplingInterval=2000us (500Hz);
32 standard 10-20 scalp + 4 EOG (HEOGL/HEOGR/VEOGU/VEOGL) + 14 ear-EEG (L*/R*).

IMPORTANT: local_ingest.py filters out any path containing "sourcedata", so the
mirror layout drops that path component: mirrors/lee2021mobile_erp/sub-XX/ses-YY/eeg/.

Stages:
  1. traverse waterbutler folder GUIDs (sourcedata -> sub -> ses -> eeg)
  2. fetch all _channels.tsv, compute union of coords-unresolvable names -> exclude list
  3. download .vhdr/.eeg/.vmrk triplets (resume by size)
  4. optionally run local_ingest with the computed exclude list

Usage: python osf_lee2021.py [--canary] [--ingest]
"""
import json, os, subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/lee2021mobile_erp"
NODE = "r7s9b"
WB = f"https://files.de-1.osf.io/v1/resources/{NODE}/providers/osfstorage"
SOURCEDATA_GUID = "60fe48260c4cba0107bc7d11"  # verified top-level sourcedata folder
DS = "lee2021mobile_erp"

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def wb_get(url, retries=4):
    import urllib.request
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            last = e
            log(f"  wb_get retry {attempt+1}/{retries}: {type(e).__name__}")
            time.sleep(3 * (attempt + 1))
    raise last

TRAVERSE_CACHE = WORK / "logs/lee2021_traverse.json"

def list_folder(guid):
    d = wb_get(f"{WB}/{guid}/")
    out = []
    for f in d.get("data", []):
        a = f["attributes"]
        fid = f["id"].split("osfstorage/")[-1].rstrip("/")
        out.append({"kind": a["kind"], "name": a["name"], "guid": fid,
                    "size": a.get("size")})
    return out

def traverse():
    """Return list of sessions: {sub, ses, files:[...]} (cached)."""
    if TRAVERSE_CACHE.exists():
        log("using cached traversal")
        return json.loads(TRAVERSE_CACHE.read_text())
    sessions = []
    subs = list_folder(SOURCEDATA_GUID)
    log(f"sourcedata: {len(subs)} entries")
    for sub in subs:
        if sub["kind"] != "folder" or not sub["name"].startswith("sub-"):
            continue
        for ses in list_folder(sub["guid"]):
            if ses["kind"] != "folder" or not ses["name"].startswith("ses-"):
                continue
            eeg_folder = None
            for ch in list_folder(ses["guid"]):
                if ch["kind"] == "folder" and ch["name"] == "eeg":
                    eeg_folder = ch
            if not eeg_folder:
                continue
            files = list_folder(eeg_folder["guid"])
            sessions.append({"sub": sub["name"], "ses": ses["name"],
                             "files": files})
        log(f"  traversed {sub['name']} ({len(sessions)} sessions so far)")
    TRAVERSE_CACHE.write_text(json.dumps(sessions))
    return sessions

def stage_channels_tsv(sessions):
    """Download all channels.tsv, return union of unresolvable channel names."""
    sys.path.insert(0, "/home/debian/data/NeoBrainBERT")
    from neobert.eeg.data import coords_from_names
    tsv_dir = MIRROR / "_channels_tsv"
    tsv_dir.mkdir(parents=True, exist_ok=True)
    all_names = set()
    per_sub = {}
    for s in sessions:
        for f in s["files"]:
            if f["kind"] == "file" and f["name"].endswith("_channels.tsv"):
                dest = tsv_dir / f"{s['sub']}_{s['ses']}_channels.tsv"
                if not dest.exists():
                    url = f"{WB}/{f['guid']}"
                    r = subprocess.run(["curl", "-gsL", "-m", "60", url, "-o", str(dest)])
                    if r.returncode != 0:
                        log(f"  tsv fetch failed {f['name']}"); continue
                txt = dest.read_text(encoding="utf-8-sig", errors="replace")
                lines = [l for l in txt.splitlines() if l.strip()]
                hdr = lines[0].split("\t")
                ni = hdr.index("name")
                names = [l.split("\t")[ni] for l in lines[1:] if len(l.split("\t")) > ni]
                all_names.update(names)
                per_sub.setdefault(s["sub"], set()).update(names)
    # resolve check
    unresolvable = set()
    for n in sorted(all_names):
        try:
            coords_from_names([n], strict=True, normalize=False)
        except ValueError:
            unresolvable.add(n)
    log(f"channels.tsv union: {len(all_names)} names; unresolvable: {sorted(unresolvable)}")
    for sub, names in sorted(per_sub.items()):
        res = [n for n in names if n not in unresolvable]
        if len(res) < 19:
            log(f"  WARNING {sub}: only {len(res)} resolvable channels!")
    return sorted(unresolvable), per_sub

def stage_download(sessions, canary=False):
    n_done = 0
    for s in sessions:
        if canary and not (s["sub"] == "sub-01" and s["ses"] == "ses-01"):
            continue
        d = MIRROR / s["sub"] / s["ses"] / "eeg"
        d.mkdir(parents=True, exist_ok=True)
        for f in s["files"]:
            if f["kind"] != "file":
                continue
            if not f["name"].lower().endswith((".vhdr", ".eeg", ".vmrk")):
                continue
            dest = d / f["name"]
            if dest.exists() and f["size"] and dest.stat().st_size == f["size"]:
                continue
            url = f"{WB}/{f['guid']}"
            r = subprocess.run(["curl", "-gsL", "-m", "300", url, "-o", str(dest)])
            if r.returncode != 0:
                log(f"  FAIL {f['name']} rc={r.returncode}")
            else:
                n_done += 1
        log(f"  {s['sub']}/{s['ses']}: {len([f for f in s['files'] if f['name'].lower().endswith(('.vhdr','.eeg','.vmrk'))])} files")
    log(f"download stage done, {n_done} new files")

def stage_ingest(exclude, canary=False):
    cmd = [str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
           "--ds", DS + ("_canary" if canary else ""),
           "--src-dir", str(MIRROR), "--ext", ".vhdr",
           "--subject-regex", r"(?P<subject>sub-[0-9]+)",
           "--exclude", ",".join(exclude), "--units", "uV"]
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
    do_ingest = "--ingest" in sys.argv
    log("traversing OSF sourcedata...")
    sessions = traverse()
    log(f"found {len(sessions)} sessions across {len(set(s['sub'] for s in sessions))} subjects")
    exclude, per_sub = stage_channels_tsv(sessions if not canary else [s for s in sessions if s['sub']=='sub-01' and s['ses']=='ses-01'])
    stage_download(sessions, canary=canary)
    if do_ingest:
        rc = stage_ingest(exclude, canary=canary)
        sys.exit(rc)
    log("DRIVER DONE (download only; run with --ingest to ingest)")
