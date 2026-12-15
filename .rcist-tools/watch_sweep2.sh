#!/bin/bash
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -c 'SWEEP2-DONE' /root/NeoBERT/logs/rcist/sweep_driver2.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr -dc '0-9')
  [ "$out" = "1" ] && echo "SWEEP2-COMPLETE" && exit 0
  sleep 180
done
