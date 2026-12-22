#!/usr/bin/env python3
"""Streaming wave 2: runs after stream_queue.py (wave 1) and batch.py release CPU.
Waits for both, then streams each large OpenNeuro dataset (fetch-process-delete
per recording bundle). Fail-closed, same strict verification as mirror path.
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import stream_ingest as S

# (ds, read_suffix, sidecar_suffixes) — ascending size. S3-censused 2026-12-21.
# HELD per user decision 2026-12-21: ds005170 (97GB) + ds004952 (222GB) exceed
# free disk (~61GB). Do not re-enable until disk frees up. Kept here for easy re-enable.
HELD = [
    ("ds005170", ".edf", []),                    # Chisco 97.4GB (225 edf) — HELD
    ("ds004952", ".vhdr", [".eeg", ".vmrk"]),    # ChineseEEG 222.4GB (245 vhdr triplets) — HELD
]
QUEUE = []  # both wave-2 datasets held; nothing to stream


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def python_running(name):
    r = subprocess.run(["pgrep", "-af", name], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if "pgrep" in line or "stream_queue2" in line:
            continue
        if name in line and "eeg_work" in line:
            return True
    return False


def main():
    only = set(sys.argv[1:])
    # Wave-2 streaming starts when wave-1 stream_queue finishes; batch.py may
    # still be running (they share the 2 CPUs, as wave-1 did).
    while python_running("stream_queue.py"):
        log("stream_queue2: waiting for wave-1 stream_queue to finish...")
        time.sleep(120)
    log("stream_queue2: CPU free, starting wave-2 streaming queue")
    for ds, read_suffix, sidecars in QUEUE:
        if only and ds not in only:
            continue
        log(f"stream_queue2: === {ds} ===")
        ok = S.stream_dataset(ds, read_suffix, sidecars)
        if not ok:
            log(f"stream_queue2: stopped at {ds} (fail-closed)")
            return 1
    log("stream_queue2: queue done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
