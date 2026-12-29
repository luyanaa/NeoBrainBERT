#!/usr/bin/env python3
"""Full download of Kaneshiro2015 / OCED (Stanford SDR tc919dd5388).

Manifest comes from the PURL Cocina JSON (filename, size, md5). Downloads into
mirrors/kaneshiro2015/ with .part temporary files, HTTP Range resume, md5
verification, and a disk guard so other tenants/pipelines keep headroom.
"""
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from urllib.parse import quote
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
DRUID = "tc919dd5388"
DEST = WORK / "mirrors" / "kaneshiro2015"
LOG = WORK / "logs" / "kaneshiro_download.log"
PURL_JSON = WORK / "logs" / "kaneshiro_sdr_manifest.json"
BASE = f"https://stacks.stanford.edu/file/druid:{DRUID}/"
MIN_FREE_GB = 12.0  # hard floor; this download intentionally uses ~74GB
UA = {"User-Agent": "eeg-corpus-preparer/1.0"}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def free_gb():
    return shutil.disk_usage(WORK).free / 1e9


def manifest():
    if PURL_JSON.exists():
        data = json.loads(PURL_JSON.read_text())
    else:
        url = f"https://purl.stanford.edu/{DRUID}.json"
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            data = json.load(r)
        PURL_JSON.write_text(json.dumps(data, indent=1))
    files = []
    for fs in data["structural"]["contains"]:
        for f in fs.get("structural", {}).get("contains", []):
            digests = {d["type"]: d["digest"] for d in f.get("hasMessageDigests", [])}
            files.append({
                "name": f["filename"],
                "size": int(f["size"]),
                "md5": digests.get("md5"),
                "sha1": digests.get("sha1"),
            })
    return files


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(entry, retries=12):
    name, size, md5 = entry["name"], entry["size"], entry["md5"]
    final = DEST / name
    part = DEST / (name + ".part")
    if final.exists() and final.stat().st_size == size:
        if not md5 or md5_of(final) == md5:
            log(f"SKIP {name} ({size/1e9:.2f}GB, md5 OK)")
            return True
        log(f"RETRY {name}: existing size OK but md5 mismatch")
        final.unlink()
    for attempt in range(retries):
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > size:
                part.unlink()
                have = 0
            while have < size:
                if free_gb() < MIN_FREE_GB:
                    log(f"DISK GUARD: free {free_gb():.1f}GB < {MIN_FREE_GB}GB -> STOP")
                    return False
                req = urllib.request.Request(BASE + quote(name), headers={**UA, "Range": f"bytes={have}-"})
                try:
                    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as fh:
                        if r.status not in (200, 206):
                            raise RuntimeError(f"HTTP {r.status}")
                        if r.status == 200 and have > 0:
                            fh.seek(0)
                            fh.truncate()
                            have = 0
                        while True:
                            chunk = r.read(1024 * 1024)
                            if not chunk:
                                break
                            fh.write(chunk)
                            have += len(chunk)
                except Exception as e:
                    log(f"  {name} attempt {attempt+1} interrupted at {have/1e9:.2f}GB: "
                        f"{type(e).__name__}: {str(e)[:100]}")
                    time.sleep(min(120, 10 * (attempt + 1)))
                    break
                if have < size:
                    log(f"  {name} short stream {have}/{size}, resuming")
                    time.sleep(2)
            if part.exists() and part.stat().st_size == size:
                got = md5_of(part)
                if md5 and got != md5:
                    log(f"  {name} MD5 MISMATCH got={got} want={md5}; deleting .part")
                    part.unlink()
                    continue
                os.replace(part, final)
                log(f"OK {name} ({size/1e9:.2f}GB, md5 OK, free {free_gb():.1f}GB)")
                return True
        except Exception as e:
            log(f"  {name} attempt {attempt+1} error {type(e).__name__}: {str(e)[:120]}")
            time.sleep(min(120, 10 * (attempt + 1)))
    log(f"FAIL {name} after {retries} attempts")
    return False


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    files = manifest()
    mats = [f for f in files if f["name"].lower().endswith(".mat")]
    total = sum(f["size"] for f in mats)
    log(f"START Kaneshiro2015/OCED: {len(files)} files ({len(mats)} .mat, {total/1e9:.2f}GB), "
        f"free {free_gb():.1f}GB -> {DEST}")
    t0 = time.time()
    done_bytes = 0
    for i, entry in enumerate(files, 1):
        if not download_one(entry):
            log(f"ABORT at {i-1}/{len(files)}; resume by re-running this script")
            return 1
        done_bytes += entry["size"]
        if i % 10 == 0 or i == len(files):
            el = time.time() - t0
            log(f"progress {i}/{len(files)} ({done_bytes/1e9:.1f}GB, "
                f"{done_bytes/1e6/max(el,1):.1f}MB/s, free {free_gb():.1f}GB)")
    log(f"ALL DONE in {(time.time()-t0)/60:.1f}min, free {free_gb():.1f}GB")
    (DEST / "DOWNLOAD_DONE.marker").write_text(
        json.dumps({"druid": DRUID, "files": len(files), "bytes": sum(f["size"] for f in files),
                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
