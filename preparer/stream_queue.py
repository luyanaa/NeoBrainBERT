#!/usr/bin/env python3
"""Streaming queue for 50GB+ datasets: waits for the mirror batch to release CPU,
then streams each large dataset sequentially (fetch-process-delete per recording).
Stop-on-first-failure (fail-closed), same strict verification as mirror path.
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/data/eeg_work")
import stream_ingest as S
import batch as B

# (ds, read_suffix, sidecar_suffixes) — 50GB+ OpenNeuro datasets, ascending size.
# ds007012 (mixed bdf+set) and ds000221 LEMON (format investigation) are deferred.
# ds003825, ds005385 DONE. ds004621 = current (in progress).
# HELD per user 2026-12-22: ds005280+ds007221 (~300GB) held to protect the
# Christmas (12-25) milestone; resume during training (post-Christmas) via:
#   python stream_queue.py ds005280 ds007221   (after editing QUEUE back, or use HELD)
HELD = [
    ("ds005280", ".set", [".fdt"]),                    # Laser pain 147.7GB — HELD
    ("ds007221", ".vhdr", [".vmrk", ".eeg"]),          # Cross-Env MI 154.2GB — HELD
]
QUEUE = [
    ("ds003825", ".set", [".fdt"]),                    # THINGS-EEG 59.4GB (done)
    ("ds005385", ".edf", []),                          # Lifespan 79.5GB (done)
    ("ds004621", ".vhdr", [".vmrk", ".eeg"]),          # Nencki 83.1GB (current)
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def batch_running():
    r = subprocess.run(["pgrep", "-af", "batch.py"], capture_output=True, text=True)
    return any("eeg_work" in line and "pgrep" not in line and "stream_queue" not in line
               for line in r.stdout.splitlines())


def main():
    only = set(sys.argv[1:])
    while batch_running():
        log("stream_queue: waiting for mirror batch to finish...")
        time.sleep(60)
    log("stream_queue: CPU free, starting streaming queue")
    for ds, read_suffix, sidecars in QUEUE:
        if only and ds not in only:
            continue
        log(f"stream_queue: === {ds} ===")
        ok = S.stream_dataset(ds, read_suffix, sidecars)
        if not ok:
            log(f"stream_queue: stopped at {ds} (fail-closed)")
            return 1
    log("stream_queue: queue done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
