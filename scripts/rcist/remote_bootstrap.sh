#!/bin/bash
# Remote bootstrap — re-establish the R1-A campaign state after a container
# restart.  NEVER reinstalls locked deps (torch/torch_musa/deepspeed).
# Idempotent: safe to run repeatedly.
set -uo pipefail
cd /root/NeoBERT
mkdir -p logs/rcist/R1A data/rcist/mirror/eegmat data/rcist/mirror/eegmmidb

echo "[bootstrap] process inventory:"
ps aux | grep -E "train_musa|producer|fetch_physionet" | grep -v grep || echo "  none running"

# mirror fetchers
if ! pgrep -f "fetch_physionet.py eegmat" > /dev/null; then
  nohup python3 /root/fetch_physionet.py eegmat/1.0.0 data/rcist/mirror/eegmat 72 20 .edf \
    > logs/rcist-fastfetch-eegmat.log 2>&1 &
  echo "[bootstrap] eegmat fetcher pid $!"
fi
if ! pgrep -f "fetch_physionet.py eegmmidb" > /dev/null; then
  nohup python3 /root/fetch_physionet.py eegmmidb/1.0.0 data/rcist/mirror/eegmmidb 200 20 .edf \
    > logs/rcist-fastfetch-eegmmidb.log 2>&1 &
  echo "[bootstrap] eegmmidb fetcher pid $!"
fi

# streaming producer (starvation path — do NOT prefill)
if ! pgrep -f "neobert.eeg.producer" > /dev/null; then
  nohup python3 -m neobert.eeg.producer --config conf/eeg_stream_physionet.yaml --verbose \
    > logs/rcist/R1A/producer.log 2>&1 &
  echo "[bootstrap] producer pid $!"
fi

# trainer
if ! pgrep -f "train_musa" > /dev/null; then
  nohup env MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
    accelerate launch --config_file conf/accelerate_eeg_musa.yaml \
    scripts/train_musa.py \
    --config conf/eeg_musa_rcist.yaml \
    --stream-config conf/eeg_stream_physionet.yaml \
    --max-steps 1000 \
    --set scheduler.decay_steps=1000 \
    --set trainer.save_steps=50 \
    --set trainer.eval_interval=50 \
    --set trainer.output_dir=logs/rcist/R1A/train \
    > logs/rcist/R1A/trainer.log 2>&1 &
  echo "[bootstrap] trainer pid $!"
fi

echo "[bootstrap] done"
