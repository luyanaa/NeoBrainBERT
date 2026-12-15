#!/bin/bash
# VRAM/throughput sweep under ZeRO-2: escalating bucket_batch_sizes multiples.
# Each run: 30 steps, static corpus, no resume interference (fresh output dir).
set -u
cd /root/NeoBERT
OUT=logs/rcist/sweep
mkdir -p $OUT

run_point() {
  local tag=$1 b0=$2 b1=$3 b2=$4 b3=$5
  local dir=$OUT/$tag
  rm -rf $dir
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 timeout 900 accelerate launch \
    --config_file conf/accelerate_eeg_musa.yaml scripts/train_musa.py \
    --config conf/eeg_pretraining.yaml \
    --max-steps 30 \
    --set data.corpus_dir=data/rcist/static \
    --set data.bucket_batch_sizes.0=$b0 \
    --set data.bucket_batch_sizes.1=$b1 \
    --set data.bucket_batch_sizes.2=$b2 \
    --set data.bucket_batch_sizes.3=$b3 \
    --set trainer.eval_interval=0 \
    --set trainer.log_interval=5 \
    --set trainer.verbose=true \
    --set trainer.output_dir=$dir \
    > $OUT/$tag.log 2>&1
  echo "$tag rc=$?"
}

# concurrent VRAM sampler
( for i in $(seq 1 200); do
    ts=$(date +%s)
    line=$(mthreads-gmi 2>/dev/null | grep -E '^[01] ' | awk '{print}' | head -2)
    echo "== $ts" >> $OUT/vram.log
    echo "$line" >> $OUT/vram.log
    sleep 2
  done ) >/dev/null 2>&1 &
echo "sampler $!"

run_point x1  16 12 8 4
run_point x2  32 24 16 8
run_point x4  64 48 32 16
run_point x8  128 96 64 32
echo SWEEP-DONE
