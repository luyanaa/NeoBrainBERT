#!/bin/bash
# R4 endurance + performance attribution.
# Soak-A: 2h streaming campaign with telemetry capture.
# vmstat/iostat/mthreads-gmi sampled every 15s for attribution.
set -uo pipefail
cd /root/NeoBERT
mkdir -p logs/rcist/R4

DURATION=${DURATION:-7200}   # 2h default
SAMPLE=15

echo "[R4] telemetry capture starting (${DURATION}s soak)"
(
  end=$((SECONDS + DURATION))
  while [ $SECONDS -lt $end ]; do
    ts=$(date +%s)
    echo "== $ts" >> logs/rcist/R4/vmstat.log
    vmstat 1 2 | tail -1 >> logs/rcist/R4/vmstat.log
    iostat -x 1 2 2>/dev/null | tail -4 >> logs/rcist/R4/iostat.log || true
    mthreads-gmi 2>/dev/null | grep -E "util|mem|temp|power" >> logs/rcist/R4/gpu.log || true
    sleep $SAMPLE
  done
) &
MONPID=$!
echo "[R4] monitor pid $MONPID; run the streaming campaign in parallel, then: kill $MONPID"
echo "[R4] attribution analysis: scripts/rcist/r4_attribute.py logs/rcist/R4"
