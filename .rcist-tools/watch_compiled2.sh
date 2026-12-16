#!/bin/bash
while true; do
  done_cnt=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -c 'compiled-rc' /root/NeoBERT/logs/rcist/cpaired_driver.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr -dc '0-9')
  [ "$done_cnt" = "1" ] && echo "COMPILED-ARM-DONE" && exit 0
  sleep 240
done
