#!/bin/bash
set -u
cd /root/NeoBERT
pkill -9 -f 'train_musa' 2>/dev/null; sleep 2
MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 nohup accelerate launch \
  --config_file conf/accelerate_eeg_musa.yaml scripts/train_musa.py \
  --config conf/eeg_pretraining.yaml \
  --max-steps 2600 \
  --set data.corpus_dir=data/rcist/static \
  --set trainer.save_steps=20 \
  --set trainer.eval_interval=0 \
  --set trainer.log_interval=1 \
  --set trainer.log_with=tensorboard \
  --set trainer.resume=true \
  --set trainer.output_dir=logs/rcist/STATIC/train \
  > logs/rcist/static_trainer3.log 2>&1 &
echo "trainer3 pid $!"
