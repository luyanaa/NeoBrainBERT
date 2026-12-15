#!/bin/bash
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -c 'SWEEP-DONE' /root/NeoBERT/logs/rcist/sweep_driver.log 2>/dev/null; grep -cE 'rc=' /root/NeoBERT/logs/rcist/sweep_driver.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr '\n' '|')
  echo "$out" | grep -q "^1|" && echo "SWEEP-COMPLETE" && exit 0
  sleep 180
done
