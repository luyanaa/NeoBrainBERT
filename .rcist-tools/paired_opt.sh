#!/bin/bash
set -u
cd /root/NeoBERT
DRIVER=/root/paired_opt_driver.log
rm -f $DRIVER
run_arm() {
  local tag=$1
  local OUT=logs/rcist/paired_opt/$tag
  rm -rf $OUT; mkdir -p $OUT
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
  TORCHINDUCTOR_CACHE_DIR=/root/ti_opt TRITON_CACHE_DIR=/root/triton_opt \
  timeout 1800 accelerate launch \
    --config_file conf/accelerate_eeg_musa.yaml \
    scripts/train_musa.py --config conf/eeg_pretraining.yaml \
    --max-steps 40 \
    --set data.corpus_dir=data/rcist/static \
    --set data.bucket_batch_sizes.0=32 \
    --set data.bucket_batch_sizes.1=24 \
    --set data.bucket_batch_sizes.2=16 \
    --set data.bucket_batch_sizes.3=8 \
    --set trainer.compile_rope=true \
    --set objective.teacher_forward_precision=bf16 \
    --set trainer.eval_interval=0 \
    --set trainer.log_interval=5 \
    --set trainer.save_steps=0 \
    --set trainer.verbose=true \
    --set trainer.output_dir=$OUT \
    > $OUT/run.log 2>&1
  echo "$tag rc=$?" >> $DRIVER
}
cp /root/opt_base/block.py neobert/eeg/block.py
cp /root/opt_base/ema.py neobert/eeg/ema.py
cp /root/opt_base/objectives.py neobert/eeg/objectives.py
cp /root/opt_base/trainer.py neobert/eeg/trainer.py
run_arm base
cp /root/opt_new/block.py neobert/eeg/block.py
cp /root/opt_new/ema.py neobert/eeg/ema.py
cp /root/opt_new/objectives.py neobert/eeg/objectives.py
cp /root/opt_new/trainer.py neobert/eeg/trainer.py
run_arm opt
echo PAIRED-OPT-DONE >> $DRIVER
