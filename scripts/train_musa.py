"""MUSA entry point for the formal EEG pretraining pipeline.

Must run BEFORE any accelerate/deepspeed device initialization so the
portability patches (torch.cuda alias, fp32 grad-norm accumulation) are in
place.  Training itself is the unchanged ``neobert.eeg.train`` pipeline —
Accelerate + DeepSpeed own backward/accumulation/step; this file only
bootstraps the hardware backend.

    MUSA_VISIBLE_DEVICES=0,1 accelerate launch \
        --config_file conf/accelerate_eeg_musa.yaml \
        scripts/train_musa.py --config conf/eeg_musa_smoke.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: F401
import torch_musa  # noqa: F401  registers the backend

from neobert.eeg.musa_deepspeed import setup_musa_deepspeed

setup_musa_deepspeed()

from neobert.eeg.train import main

if __name__ == "__main__":
    raise SystemExit(main())
