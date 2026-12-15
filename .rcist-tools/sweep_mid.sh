#!/bin/bash
set -u
cd /root/NeoBERT
OUT=logs/rcist/sweep
( for i in $(seq 1 200); do
    echo "== $(date +%s)" >> $OUT/vram2.log
    mthreads-gmi 2>/dev/null | grep -E '^[01] ' | head -2 >> $OUT/vram2.log
    sleep 2
  done ) >/dev/null 2>&1 &

run_point() {
  local tag=$1 b0=$2 b1=$3 b2=$4 b3=$5
  local dir=$OUT/$tag
  rm -rf $dir
  echo "== START-$tag $(date +%s)" >> $OUT/vram2.log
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
  echo "== END-$tag $(date +%s)" >> $OUT/vram2.log
}
run_point x6  96 72 48 24
run_point x5  80 60 40 20
echo SWEEP2-DONE
