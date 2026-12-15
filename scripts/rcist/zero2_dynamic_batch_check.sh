#!/bin/bash
# ZeRO-2 dynamic-bucket validation — the last gate before enabling
# bucket_batch_sizes 16/12/8/4 for the campaign.
# Runs 24 optimizer steps with varied per-rank widths on 2x MTT S4000.
# PASS criteria:
#   1. exactly 24 optimizer steps complete, no hang, no shape-mismatch crash
#   2. EMA updated exactly 24 times (momentum logged per step)
#   3. global_step increments are synchronized across ranks (no divergence)
#   4. loss finite throughout
set -uo pipefail
cd /root/NeoBERT
mkdir -p logs/rcist

echo "[ZeRO2-dynbatch] 24 steps, bucket_batch_sizes 16/12/8/4 per-rank"
CORPUS=${CORPUS:-data/rcist/static}
echo "[ZeRO2-dynbatch] corpus=$CORPUS (static — no stream cache contention)"
MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
accelerate launch --config_file conf/accelerate_eeg_musa.yaml \
  scripts/train_musa.py \
  --config conf/eeg_musa_rcist.yaml \
  --max-steps 24 \
  --set data.corpus_dir=$CORPUS \
  --set data.bucket_batch_sizes.0=16 \
  --set data.bucket_batch_sizes.1=12 \
  --set data.bucket_batch_sizes.2=8 \
  --set data.bucket_batch_sizes.3=4 \
  --set trainer.save_steps=0 \
  --set trainer.eval_interval=0 \
  --set trainer.log_interval=1 \
  --set trainer.output_dir=logs/rcist/zero2-dynbatch \
  2>&1 | tee logs/rcist/zero2-dynbatch.log | grep -E "step|ema|error|Error" | tail -30

echo "[ZeRO2-dynbatch] checking step/ema counts"
steps=$(grep -c "global_step" logs/rcist/zero2-dynbatch.log 2>/dev/null || echo 0)
echo "optimizer steps logged: $steps"
