#!/usr/bin/env python3
"""Controlled experiment: does upload max_workers change aggregate throughput?

Uploads the SAME set of incompressible test files to a scratch prefix
(corpus/__conntest__/w<N>) with different max_workers, times each, then deletes
the scratch files. Distinguishes per-connection throttling (more workers ->
faster) from a total-bandwidth cap (workers don't help).

Run ONLY when no other upload/download is active (clean bandwidth).
"""
import os, time, sys, json
from pathlib import Path
from modelscope.hub.api import HubApi

REPO = "luyanaa/Data"
BASE_PREFIX = "corpus/__conntest__"
TOKEN = Path("/home/debian/data/eeg_work/.ms_token").read_text().strip()
TESTDIR = Path("/home/debian/data/eeg_work/tmp/conntest")
NFILES = 4
SIZE = 40 * 1024 * 1024  # 40MB each -> 160MB total; large enough that burst allowance is negligible (sustained-rate test)
WORKERS_LIST = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "4", "12"])]

def make_files():
    TESTDIR.mkdir(parents=True, exist_ok=True)
    for i in range(NFILES):
        f = TESTDIR / f"test_{i:02d}.bin"
        if not f.exists() or f.stat().st_size != SIZE:
            with open(f, "wb") as fh:
                fh.write(os.urandom(SIZE))
    return NFILES * SIZE

def remote_files(api, prefix):
    try:
        files = api.get_dataset_files(REPO, root_path=prefix, recursive=True, page_size=500)
        return [f["Path"] if "Path" in f else f.get("path") for f in files if f.get("Type") == "blob"]
    except Exception as e:
        print(f"  list remote failed: {e}")
        return []

def cleanup(api, prefix):
    paths = remote_files(api, prefix)
    paths = [p for p in paths if p]
    if paths:
        try:
            api.delete_files(repo_id=REPO, repo_type="dataset", file_paths=paths,
                             commit_message="conn-test cleanup")
            print(f"  cleaned {len(paths)} remote test files under {prefix}")
        except Exception as e:
            print(f"  cleanup failed: {type(e).__name__} {str(e)[:120]}")

def main():
    total = make_files()
    print(f"test data: {NFILES} files x {SIZE/1e6:.0f}MB = {total/1e6:.0f}MB (incompressible)")
    api = HubApi(); api.login(TOKEN)
    results = []
    for w in WORKERS_LIST:
        prefix = f"{BASE_PREFIX}/w{w}"
        cleanup(api, prefix)  # ensure clean slate
        t0 = time.time()
        try:
            api.upload_folder(repo_id=REPO, folder_path=str(TESTDIR), path_in_repo=prefix,
                              repo_type="dataset", commit_message=f"conn-test w{w}",
                              max_workers=w)
            dt = time.time() - t0
            rate = total / dt / 1e6  # MB/s
            print(f"workers={w:2d}: {dt:6.1f}s  ->  {rate:6.3f} MB/s  ({rate*1000:6.0f} kB/s)")
            results.append({"workers": w, "seconds": round(dt, 1), "MBps": round(rate, 3)})
        except Exception as e:
            print(f"workers={w:2d}: ERROR {type(e).__name__} {str(e)[:120]}")
            results.append({"workers": w, "error": str(e)[:120]})
        cleanup(api, prefix)
    print("\n=== summary ===")
    for r in results:
        print(r)
    with open("logs/conn_test_result.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
