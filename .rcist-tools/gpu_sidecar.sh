#!/bin/bash
# supplemental gpu telemetry, epoch-tagged like r4_soak.sh vmstat stream
cd /root/NeoBERT
END=$(( $(date +%s) + 5500 ))
while [ "$(date +%s)" -lt "$END" ]; do
  ts=$(date +%s)
  echo "== $ts" >> logs/rcist/R4/gpu.log
  mthreads-gmi 2>/dev/null | grep -E "^[0-9]+ " >> logs/rcist/R4/gpu.log
  sleep 15
done
