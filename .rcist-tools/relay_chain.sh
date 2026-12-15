#!/bin/bash
# Static campaign with fault injection + R4 soak telemetry, all serialized.
set -u
cd /root/NeoBERT
pkill -9 -f 'train_musa' 2>/dev/null; sleep 3

# 1) relaunch trainer resuming from latest checkpoint, tensorboard ON
MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 nohup accelerate launch \
  --config_file conf/accelerate_eeg_musa.yaml scripts/train_musa.py \
  --config conf/eeg_pretraining.yaml \
  --max-steps 1500 \
  --set data.corpus_dir=data/rcist/static \
  --set trainer.save_steps=20 \
  --set trainer.eval_interval=0 \
  --set trainer.log_interval=1 \
  --set trainer.log_with=tensorboard \
  --set trainer.resume=true \
  --set trainer.output_dir=logs/rcist/STATIC/train \
  > logs/rcist/static_trainer2.log 2>&1 &
echo "trainer2 pid $!"

# 2) R4 telemetry (2h)
DURATION=7200 SAMPLE=15 bash scripts/rcist/r4_soak.sh > logs/rcist/r4_soak_driver.log 2>&1 &
echo "r4 telemetry pid $!"
