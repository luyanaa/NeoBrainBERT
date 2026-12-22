#!/usr/bin/env python3
"""Phase-2 queue — run AFTER the Christmas milestone / during training
(user decision 2026-12-22: "训练期间追加排队"). Streams the currently-HELD large
datasets in ascending size order. NOT launched now — invoke manually when ready:

    cd /home/debian/data/eeg_work
    TMPDIR=/home/debian/data/eeg_work/tmp PYTHONPATH=/home/debian/data/NeoBrainBERT \
      ./venv/bin/python phase2_queue.py            # run all held
    ./venv/bin/python phase2_queue.py ds005170     # or a subset

Each dataset uses stream_ingest.stream_dataset (fetch->process->delete per bundle,
fail-closed, built-in disk guard at B.DISK_RESERVE_BYTES). Uploads to ModelScope and
local .bin cleanup are handled by the separate upload driver / cleanup cron.
"""
import sys
import time

sys.path.insert(0, "/home/debian/data/eeg_work")
import stream_ingest as S

# (ds, read_suffix, sidecar_suffixes) — all currently HELD, ascending size.
PHASE2 = [
    ("ds005170", ".edf", []),                    # Chisco 97.4GB
    ("ds005280", ".set", [".fdt"]),              # Laser pain 147.7GB
    ("ds007221", ".vhdr", [".vmrk", ".eeg"]),    # Cross-Env MI 154.2GB
    ("ds004952", ".vhdr", [".eeg", ".vmrk"]),    # ChineseEEG 222.4GB
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    only = set(sys.argv[1:])
    for ds, read_suffix, sidecars in PHASE2:
        if only and ds not in only:
            continue
        log(f"phase2: === {ds} ===")
        ok = S.stream_dataset(ds, read_suffix, sidecars)
        if not ok:
            log(f"phase2: stopped at {ds} (fail-closed)")
            return 1
    log("phase2: queue done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
