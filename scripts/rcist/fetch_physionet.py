"""Parallel PhysioNet fetcher with checksum verification + resume.

Single-connection throughput on the validation host is 17-25 KB/s, so
16-way parallelism is mandatory.  Files are fetched per RECORDS index,
verified against SHA256SUMS.txt when present, and written atomically
(partial files carry .part suffix and are resumed via HTTP Range).
"""
import concurrent.futures as cf
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files"

def fetch_index(project):
    url = f"{BASE}/{project}/RECORDS"
    with urllib.request.urlopen(url, timeout=60) as r:
        return [l.strip() for l in r.read().decode().splitlines() if l.strip()]

def fetch_checksums(project):
    url = f"{BASE}/{project}/SHA256SUMS.txt"
    out = {}
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            for line in r.read().decode().splitlines():
                parts = line.split()
                if len(parts) == 2:
                    out[parts[1]] = parts[0]
    except Exception:
        pass
    return out

def fetch_one(project, rel, dest_root, checksums):
    dest = Path(dest_root) / rel
    part = Path(str(dest) + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return (rel, "cached", dest.stat().st_size)
    url = f"{BASE}/{project}/{rel}"
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url)
    if have:
        req.add_header("Range", f"bytes={have}-")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            mode = "ab" if (have and r.status == 206) else "wb"
            if mode == "wb":
                have = 0
            with open(part, mode) as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
    except Exception as e:
        return (rel, f"error:{e}", 0)
    if checksums.get(rel):
        h = hashlib.sha256(part.read_bytes()).hexdigest()
        if h != checksums[rel]:
            part.unlink(missing_ok=True)
            return (rel, "checksum_mismatch", 0)
    part.rename(dest)
    return (rel, "ok", dest.stat().st_size)

def fetch_with_retry(project, rel, dest_root, checksums, attempts=4):
    for attempt in range(attempts):
        rel_, status, size = fetch_one(project, rel, dest_root, checksums)
        if status in ("ok", "cached"):
            return (rel_, status, size)
        if status == "checksum_mismatch":
            continue
        time.sleep(min(2 ** attempt * 2, 15))
    return (rel, status, size)


def main():
    project = sys.argv[1]              # e.g. eegmat/1.0.0
    dest_root = sys.argv[2]
    max_files = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    suffix = sys.argv[5] if len(sys.argv) > 5 else ".edf"
    records = [r for r in fetch_index(project) if r.endswith(suffix)][:max_files]
    checksums = fetch_checksums(project)
    print(f"[fetch] {project}: {len(records)} files, checksums={len(checksums)}", flush=True)
    t0 = time.time()
    done = ok = err = 0
    total = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_with_retry, project, r, dest_root, checksums) for r in records]
        for fut in cf.as_completed(futs):
            rel, status, size = fut.result()
            done += 1
            total += size
            if status in ("ok", "cached"):
                ok += 1
            else:
                err += 1
                print(f"  [{status}] {rel}", flush=True)
            if done % 10 == 0 or done == len(records):
                dt = time.time() - t0
                print(f"[fetch] {done}/{len(records)} ok={ok} err={err} "
                      f"{total/1e6:.1f}MB {total/dt/1024:.0f}KB/s", flush=True)
    print(f"[fetch] DONE {ok}/{len(records)} in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
