#!/bin/bash
# R0 DataLoader benchmark matrix (D0-D5) — fixed corpus, no network.
# Each arm: 30 optimizer steps, first 5 = warmup.  Checkpoints/eval disabled
# so I/O overhead does not contaminate throughput measurements.
set -uo pipefail
cd /root/NeoBERT

CORPUS=${CORPUS:-data/rcist/static}
mkdir -p logs/rcist

run_arm() {
    local arm=$1 workers=$2 prefetch=$3 pinmem=$4
    echo "[R0-$arm] workers=$workers prefetch=$prefetch pin_memory=$pinmem"
    MUSA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
    accelerate launch --config_file conf/accelerate_eeg_musa.yaml \
      scripts/train_musa.py \
      --config conf/eeg_musa_rcist.yaml \
      --max-steps 30 \
      --set data.corpus_dir=$CORPUS \
      --set data.num_workers=$workers \
      --set data.prefetch_factor=$prefetch \
      --set data.pin_memory=$pinmem \
      --set trainer.save_steps=0 \
      --set trainer.eval_interval=0 \
      --set trainer.log_interval=5 \
      --set trainer.output_dir=logs/rcist/R0-$arm \
      > logs/rcist/R0-$arm.log 2>&1
    echo "[R0-$arm] rc=$?"
}

# RSS monitor: sample the whole process group every 2s during one arm
monitor_rss() {
    local tag=$1 duration=${2:-600}
    # stdout MUST be detached: $(monitor_rss) blocks on pipe EOF until every
    # writer closes, and the background loop inherits that pipe — without this
    # redirect each arm stalls the full monitor duration before starting.
    ( for i in $(seq $((duration/2))); do
        ts=$(date +%s)
        rss=$(ps -eo rss,comm,args 2>/dev/null | grep -E "train_musa" | grep -v grep | awk '{s+=$1} END {print s/1024}')
        echo "$ts $rss" >> logs/rcist/rss-$tag.log
        sleep 2
      done ) >/dev/null 2>&1 &
    echo $!
}

for spec in "D0 0 2 false" "D1 2 2 false" "D2 4 2 false" "D3 8 2 false" "D4 4 4 false" "D5 4 2 true"; do
    set -- $spec
    mpid=$(monitor_rss $1 600)
    run_arm "$@"
    kill $mpid 2>/dev/null
done
echo "[R0] matrix complete"
