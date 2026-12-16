#!/bin/bash
set -u
cd /root/NeoBERT
mkdir -p logs/rcist/regression/continuous logs/rcist/regression/resumed logs/rcist/regression/fp32teacher
rm -f /root/reg_driver.log
run_one() {
  local tag=$1 mode=$2 out=$3 prec=${4:-bf16}
  MODE=$mode OUT_DIR=$out TEACHER_PREC=$prec \
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
  TORCHINDUCTOR_CACHE_DIR=/root/ti_opt TRITON_CACHE_DIR=/root/triton_opt \
  timeout 900 accelerate launch --config_file conf/accelerate_eeg_musa.yaml \
    /root/remote_regression.py > /root/reg_${tag}.log 2>&1
  echo "$tag rc=$?" >> /root/reg_driver.log
}
rm -rf logs/rcist/regression/continuous logs/rcist/regression/resumed logs/rcist/regression/fp32teacher
mkdir -p logs/rcist/regression/continuous logs/rcist/regression/resumed logs/rcist/regression/fp32teacher
run_one continuous continuous /root/NeoBERT/logs/rcist/regression/continuous bf16
run_one stop2 stop2 /root/NeoBERT/logs/rcist/regression/resumed bf16
run_one resume resume /root/NeoBERT/logs/rcist/regression/resumed bf16
run_one fp32teacher continuous /root/NeoBERT/logs/rcist/regression/fp32teacher fp32
echo REG-DONE >> /root/reg_driver.log
