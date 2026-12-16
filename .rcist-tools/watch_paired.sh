#!/bin/bash
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -c 'PAIRED-DONE' /root/NeoBERT/logs/rcist/paired_driver.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr -dc '0-9')
  [ "$out" = "1" ] && echo "PAIRED-COMPLETE" && exit 0
  sleep 120
done
