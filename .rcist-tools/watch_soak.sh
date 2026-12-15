#!/bin/bash
# soak started ~epoch 1797355411 (01:23 remote); ends +7200s => ~1797362611 (03:23)
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "python3 /root/NeoBERT/r0sum.py >/dev/null 2>&1; tail -1 /root/NeoBERT/logs/rcist/R4/vmstat.log 2>/dev/null; grep -c '==' /root/NeoBERT/logs/rcist/R4/vmstat.log 2>/dev/null; ls /root/NeoBERT/logs/rcist/STATIC/train/checkpoints/ 2>/dev/null | tail -1" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr '\n' '|')
  cnt=$(echo "$out" | grep -oE '\|[0-9]+\|' | tr -dc 0-9 | head -c 4)
  # 2h / 15s = 480 samples
  if [ -n "$cnt" ] && [ "$cnt" -ge 470 ] 2>/dev/null; then echo "SOAK-COMPLETE samples=$cnt"; exit 0; fi
  # also fire if trainer died
  echo "$out" | grep -q "SOAKX" && exit 1
  sleep 300
done
