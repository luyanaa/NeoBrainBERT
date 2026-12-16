#!/bin/bash
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -c 'COMPILE-PAIRED-DONE' /root/NeoBERT/logs/rcist/cpaired_driver.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr -dc '0-9')
  [ "$out" = "1" ] && echo "COMPILE-PAIRED-COMPLETE" && exit 0
  # also surface early failure
  fail=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -cE 'rc=[1-9]' /root/NeoBERT/logs/rcist/cpaired_driver.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr -dc '0-9')
  [ -n "$fail" ] && [ "$fail" -ge 1 ] && echo "COMPILE-PAIRED-ARM-FAILED" && exit 1
  sleep 240
done
