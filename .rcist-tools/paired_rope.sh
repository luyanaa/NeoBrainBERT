#!/bin/bash
cd /root/NeoBERT
DRIVER=/root/paired_rope_driver.log
rm -rf /root/ti_rope /root/triton_rope
run_arm() {
  local tag=$1 rope=$2
  local OUT=logs/rcist/paired_rope/$tag
  rm -rf $OUT; mkdir -p $OUT
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
  TORCHINDUCTOR_CACHE_DIR=/root/ti_rope TRITON_CACHE_DIR=/root/triton_rope \
  timeout 1800 accelerate launch \
    --config_file conf/accelerate_eeg_musa.yaml \
    scripts/train_musa.py --config conf/eeg_pretraining.yaml \
    --max-steps 40 \
    --set data.corpus_dir=data/rcist/static \
    --set data.bucket_batch_sizes.0=32 --set data.bucket_batch_sizes.1=24 \
    --set data.bucket_batch_sizes.2=16 --set data.bucket_batch_sizes.3=8 \
    --set trainer.compile_rope=$rope \
    --set trainer.eval_interval=0 --set trainer.log_interval=5 \
    --set trainer.verbose=true --set trainer.output_dir=$OUT \
    > $OUT/run.log 2>&1
  echo "$tag(compile_rope=$rope) rc=$?" >> $DRIVER
}
run_arm eager false
run_arm rope true
echo PAIRED-ROPE-DONE >> $DRIVER
