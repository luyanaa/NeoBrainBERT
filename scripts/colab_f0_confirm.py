#!/usr/bin/env python3
"""Run the F0 confirmatory arm on a fresh Colab VM (GPU), print the summary.

Uploaded by ``colab run``; clones the repo, installs the few missing deps, and
runs the ablation harness for one seed.  The VM is released afterwards, so the
result must reach stdout (the CLI streams it) and the parsed JSON is printed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

REPO = "https://github.com/luyanaa/NeoBERT"
BRANCH = "exp/kaggle-f0-3seed"
WORK = "/content/NeoBERT"
RUN_DIR = "/content/eeg_f0"


def run(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def main() -> int:
    argv = sys.argv[1:]
    smoke = "--smoke" in argv
    seeds = ["43", "44"]
    if "--seeds" in argv:
        seeds = argv[argv.index("--seeds") + 1 :]
    num_subjects = 10 if smoke else 105
    max_steps = 20 if smoke else 5000
    arms = (
        ["A13_tc_sigreg_hybrid_hard_mask_f0"]
        if smoke
        else ["A0_random_init_hybrid_f0", "A13_tc_sigreg_hybrid_hard_mask_f0"]
    )
    keep = os.path.isdir(WORK)
    if not keep:
        run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, WORK])
    run(["git", "rev-parse", "HEAD"], cwd=WORK)
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-input",
            "mne>=1.6",
            "pyarrow",
            "accelerate==1.1.*",
        ]
    )
    import torch

    print(f"[env] torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[env] gpu={torch.cuda.get_device_name(0)}", flush=True)

    run(
        [
            sys.executable,
            "scripts/run_eegmmidb_ablation.py",
            "--config",
            "conf/eeg_tiny_ablation.yaml",
            "--num-subjects",
            str(num_subjects),
            "--max-steps",
            str(max_steps),
            "--seeds",
            *seeds,
            "--arms",
            *arms,
            "--work-dir",
            RUN_DIR + ("_smoke" if smoke else ""),
        ],
        cwd=WORK,
    )

    summary_path = os.path.join(RUN_DIR + ("_smoke" if smoke else ""), "ablation_summary.json")
    summary = json.load(open(summary_path))
    print("===SUMMARY_JSON_START===", flush=True)
    print(json.dumps(summary), flush=True)
    print("===SUMMARY_JSON_END===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
