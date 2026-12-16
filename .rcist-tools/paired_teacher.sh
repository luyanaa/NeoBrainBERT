#!/bin/bash
set -u
cd /root/NeoBERT
OUT=logs/rcist/teacher_precision
mkdir -p $OUT

run_arm() {
  local tag=$1 prec=$2
  local dir=$OUT/$tag
  rm -rf $dir
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 timeout 900 accelerate launch \
    --config_file conf/accelerate_eeg_musa.yaml scripts/train_musa.py \
    --config conf/eeg_pretraining.yaml \
    --max-steps 40 \
    --set data.corpus_dir=data/rcist/static \
    --set data.bucket_batch_sizes.0=32 \
    --set data.bucket_batch_sizes.1=24 \
    --set data.bucket_batch_sizes.2=16 \
    --set data.bucket_batch_sizes.3=8 \
    --set objective.teacher_forward_precision=$prec \
    --set trainer.eval_interval=0 \
    --set trainer.log_interval=5 \
    --set trainer.verbose=true \
    --set trainer.output_dir=$dir \
    > $OUT/$tag.log 2>&1
  echo "$tag($prec) rc=$?"
}
run_arm fp32 fp32
run_arm bf16 bf16
echo PAIRED-DONE
