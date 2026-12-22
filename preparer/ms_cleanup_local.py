#!/usr/bin/env python3
"""Periodic local cleanup: delete local .bin shards for datasets whose ModelScope
upload is VERIFIED (remote file count AND total bytes match local). Keeps all
metadata (manifests/, recordings.parquet, ingest_report.json, shard_index.parquet,
splits.json, build_meta.json) as a local record.

Policy (user decision 2026-12-22): raw originals already deleted, so local corpus
is the primary copy; after verified upload, ModelScope becomes the copy of record.
Only datasets in upload-state "done" are eligible (in-progress lemon/ds004621 and
partial ds004718 are never touched). Re-verifies independently before deleting.

Usage:
  python ms_cleanup_local.py --dry-run      # preview, delete nothing
  python ms_cleanup_local.py                # actually delete verified .bin shards
  python ms_cleanup_local.py --only ds1,ds2 # limit scope
"""
import os
import sys
import json
import time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
CORPUS = WORK / "corpus"
STATE = WORK / "logs" / "ms_upload_state.json"
LOG = WORK / "logs" / "ms_cleanup.log"
REPO = "luyanaa/Data"
PREFIX = "corpus"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def get_token():
    tok = os.environ.get("MS_TOKEN", "").strip()
    if tok:
        return tok
    return (WORK / ".ms_token").read_text().strip()


def local_stats(ds_dir):
    """Return (count, total_bytes, bin_bytes, bin_files) for non-dotfiles."""
    count = 0
    total = 0
    bin_bytes = 0
    bin_files = []
    for f in Path(ds_dir).rglob("*"):
        if not f.is_file() or f.name.startswith("."):
            continue
        sz = f.stat().st_size
        count += 1
        total += sz
        if f.suffix == ".bin" and "shards" in f.parts:
            bin_bytes += sz
            bin_files.append(f)
    return count, total, bin_bytes, bin_files


def remote_stats(api, prefix):
    """Return (count, total_bytes) of remote blobs under prefix, using root_path
    scoping to avoid the 100-entry pagination truncation of a whole-repo listing."""
    count = 0
    total = 0
    try:
        files = api.get_dataset_files(REPO, root_path=prefix, recursive=True, page_size=500)
    except Exception:
        return -1, -1
    for f in files:
        if f.get("Type") != "blob":
            continue
        count += 1
        total += int(f.get("Size") or 0)
    return count, total


def main():
    dry = "--dry-run" in sys.argv
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))

    st = json.loads(STATE.read_text()) if STATE.exists() else {"done": []}
    done = st.get("done", [])
    if only:
        done = [d for d in done if d in only]
    log(f"cleanup {'DRY-RUN' if dry else 'LIVE'}: {len(done)} uploaded datasets eligible")

    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(get_token())

    total_freed = 0
    for ds in done:
        ds_dir = CORPUS / ds
        if not ds_dir.exists():
            log(f"{ds}: no local dir, skip")
            continue
        lc, lb, binb, binfiles = local_stats(ds_dir)
        rc, rb = remote_stats(api, f"{PREFIX}/{ds}")
        match = (lc == rc) and (lb == rb)
        log(f"{ds}: local(count={lc},bytes={lb}) remote(count={rc},bytes={rb}) "
            f"-> {'MATCH' if match else 'MISMATCH'}; bin_to_free={binb/1e6:.0f}MB in {len(binfiles)} files")
        if not match:
            log(f"{ds}: SKIP delete (verification failed)")
            continue
        if binb == 0:
            log(f"{ds}: no .bin to free")
            continue
        if dry:
            log(f"{ds}: DRY-RUN would delete {len(binfiles)} .bin files, free {binb/1e9:.2f}GB")
            total_freed += binb
        else:
            for f in binfiles:
                f.unlink()
            # remove now-empty shard dirs
            for d in sorted(ds_dir.rglob("shards"), reverse=True):
                pass
            total_freed += binb
            log(f"{ds}: DELETED {len(binfiles)} .bin files, freed {binb/1e9:.2f}GB (metadata kept)")

    log(f"cleanup {'DRY-RUN' if dry else 'LIVE'} total freed: {total_freed/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
