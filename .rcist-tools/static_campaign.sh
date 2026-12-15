#!/bin/bash
# Static-corpus campaign launcher — replaces network-dependent streaming.
# Semantics preserved: trainer kill/resume (F09), rank skew (F10), soak (R4).
set -u
cd /root/NeoBERT
pkill -9 -f 'train_musa' 2>/dev/null; sleep 2
# dense checkpoints so F09 resume window is tight and observable
MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 nohup accelerate launch \
  --config_file conf/accelerate_eeg_musa.yaml scripts/train_musa.py \
  --config conf/eeg_pretraining.yaml \
  --max-steps 1000 \
  --set data.corpus_dir=data/rcist/static \
  --set trainer.save_steps=20 \
  --set trainer.eval_interval=0 \
  --set trainer.log_interval=5 \
  --set trainer.output_dir=logs/rcist/STATIC/train \
  > logs/rcist/static_trainer.log 2>&1 &
echo "static trainer launched pid $!"
