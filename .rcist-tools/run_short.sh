#!/bin/bash
set -u
cd /root/NeoBERT
rm -f /root/short_driver.log
run_one() {
  local tag=$1 prec=$2 dense=$3
  mkdir -p logs/rcist/regression/$tag
  MODE=continuous OUT_DIR=/root/NeoBERT/logs/rcist/regression/$tag \
  TEACHER_PREC=$prec SAVE_STEPS=0 DENSE=$dense \
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
  TORCHINDUCTOR_CACHE_DIR=/root/ti_opt TRITON_CACHE_DIR=/root/triton_opt \
  timeout 600 accelerate launch --config_file conf/accelerate_eeg_musa.yaml \
    /root/remote_regression.py > /root/short_${tag}.log 2>&1
  echo "$tag rc=$?" >> /root/short_driver.log
}
run_one fp32teacher fp32 0
run_one dense_ref bf16 1
echo SHORT-DONE >> /root/short_driver.log
