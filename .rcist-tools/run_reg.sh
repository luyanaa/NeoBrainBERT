#!/bin/bash
set -u
cd /root/NeoBERT
rm -f /root/reg_driver.log
run_one() {
  local tag=$1 mode=$2 out=$3 prec=${4:-bf16} save=${5:-2} dense=${6:-0}
  MODE=$mode OUT_DIR=$out TEACHER_PREC=$prec \
  SAVE_STEPS=$save DENSE=$dense \
  MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
  TORCHINDUCTOR_CACHE_DIR=/root/ti_opt TRITON_CACHE_DIR=/root/triton_opt \
  timeout 900 accelerate launch --config_file conf/accelerate_eeg_musa.yaml \
    /root/remote_regression.py > /root/reg_${tag}.log 2>&1
  echo "$tag rc=$?" >> /root/reg_driver.log
}
rm -rf logs/rcist/regression/continuous logs/rcist/regression/resumed logs/rcist/regression/fp32teacher logs/rcist/regression/dense_ref
mkdir -p logs/rcist/regression/continuous logs/rcist/regression/resumed logs/rcist/regression/fp32teacher logs/rcist/regression/dense_ref
run_one continuous continuous /root/NeoBERT/logs/rcist/regression/continuous bf16 2 0
run_one stop2 stop2 /root/NeoBERT/logs/rcist/regression/resumed bf16 2 0
run_one resume resume /root/NeoBERT/logs/rcist/regression/resumed bf16 2 0
python3 /root/reg_compare.py \
  /root/NeoBERT/logs/rcist/regression/continuous \
  /root/NeoBERT/logs/rcist/regression/resumed \
  /root/reg_continuous.log /root/reg_stop2.log /root/reg_resume.log \
  > /root/reg_compare.log 2>&1
echo "compare rc=$?" >> /root/reg_driver.log
run_one fp32teacher continuous /root/NeoBERT/logs/rcist/regression/fp32teacher fp32 0 0
run_one dense_ref continuous /root/NeoBERT/logs/rcist/regression/dense_ref bf16 0 1
echo REG-DONE >> /root/reg_driver.log
