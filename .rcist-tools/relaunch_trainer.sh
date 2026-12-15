#!/bin/bash
# Relaunch trainer only (producer stays up). Uses the throttled _await_view.
set -u
cd /root/NeoBERT
pkill -f 'accelerate launch.*train_musa' 2>/dev/null
pkill -f 'train_musa.py' 2>/dev/null
sleep 3
MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 nohup accelerate launch \
  --config_file conf/accelerate_eeg_musa.yaml scripts/train_musa.py \
  --config conf/eeg_pretraining.yaml \
  --stream-config conf/eeg_stream_physionet.yaml \
  --max-steps 1000 \
  --set training.save_steps=50 \
  --set training.eval_interval=50 \
  --set training.output_dir=logs/rcist/R1A/train \
  >> logs/rcist/R1A/trainer.log 2>&1 &
echo "trainer relaunched pid $!"
sleep 8
ps aux | grep -cE 'train_musa' 
