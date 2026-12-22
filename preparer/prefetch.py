#!/usr/bin/env python3
"""Disk-guarded prefetcher: stage upcoming dataset mirrors while the batch ingests.

Safety model:
- Stages into mirrors_pre/<ds> (separate from the batch's mirrors/<ds>).
- On completion, promotes via os.rename only if mirrors/<ds> does not exist
  (POSIX rename onto a non-empty dir fails -> we delete the staging copy).
  The batch's resume logic skips size-matching files, so a won race is harmless.
- Only prefetches while free disk > PREFETCH_MIN_FREE and total staged < CAP.
- Never touches corpus/, configs/, or the batch's own mirrors.
"""
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import batch as B

STAGING = B.WORK / "mirrors_pre"
PREFETCH_MIN_FREE = 45 * 1024**3   # keep >=45GB free for the batch + reserve
PREFETCH_CAP = 60 * 1024**3        # max total staged bytes (round 3)

# round 3 queue (after main batch 10/10 + TDBrain): SMALL datasets only.
# 50GB+ datasets are handled by stream_ingest.py (no full mirror), so they are
# deliberately NOT prefetched here.
QUEUE = [
    ("ds008809", ".vhdr", [".vhdr", ".eeg", ".vmrk"], ["derivatives", "sourcedata"]),
]


def staged_bytes():
    if not STAGING.exists():
        return 0
    return sum(p.stat().st_size for p in STAGING.rglob("*") if p.is_file())


def already_done(ds):
    """Batch already processed or currently mirroring this ds."""
    if (B.MIRRORS / ds).exists():
        return True
    if B.RESULTS.exists():
        for line in B.RESULTS.read_text().splitlines():
            if f'"ds": "{ds}"' in line:
                return True
    return False


def main():
    only = set(sys.argv[1:])
    client = B.s3_client()
    for ds, read_suffix, mirror_suffixes, exclude in QUEUE:
        if only and ds not in only:
            continue
        if already_done(ds):
            B.log(f"prefetch {ds}: batch already holds it, skip")
            continue
        files = B.list_dataset_files(client, ds, mirror_suffixes, exclude)
        total = sum(s for _, s in files)
        if B.free_bytes() < PREFETCH_MIN_FREE + total or staged_bytes() + total > PREFETCH_CAP:
            B.log(f"prefetch {ds}: disk guard stop (free {B.free_bytes()/1e9:.1f} GB, staged {staged_bytes()/1e9:.1f} GB)")
            break
        B.log(f"prefetch {ds}: staging {len(files)} files, {total/1e9:.2f} GB")
        stage = STAGING / ds
        stage.mkdir(parents=True, exist_ok=True)
        done = 0
        for key, size in files:
            rel = key[len(ds) + 1:]
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.stat().st_size == size:
                done += size
                continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            for attempt in range(4):
                try:
                    with open(tmp, "wb") as fh:
                        resp = client.get_object(Bucket="openneuro.org", Key=key)
                        shutil.copyfileobj(resp["Body"], fh, 1024 * 1024)
                    if tmp.stat().st_size != size:
                        raise IOError("size mismatch")
                    tmp.replace(dest)
                    break
                except Exception as e:
                    B.log(f"  prefetch retry {attempt+1} {rel}: {e}")
                    time.sleep(3 * (attempt + 1))
            else:
                B.log(f"prefetch {ds}: FAILED {key}, abort staging")
                shutil.rmtree(stage, ignore_errors=True)
                return
            done += size
            if done % (500 * 1024**2) < size:
                B.log(f"  prefetch {ds}: {done/1e9:.2f}/{total/1e9:.2f} GB")
        # promote
        target = B.MIRRORS / ds
        if target.exists():
            B.log(f"prefetch {ds}: batch mirror appeared first, dropping staging")
            shutil.rmtree(stage, ignore_errors=True)
        else:
            try:
                os.rename(stage, target)
                B.log(f"prefetch {ds}: promoted to mirrors/ ({total/1e9:.2f} GB)")
            except OSError as e:
                B.log(f"prefetch {ds}: promote failed ({e}), dropping staging")
                shutil.rmtree(stage, ignore_errors=True)
    B.log("prefetch: queue done")


if __name__ == "__main__":
    main()
