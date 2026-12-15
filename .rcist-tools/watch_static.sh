#!/bin/bash
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "ls /root/NeoBERT/logs/rcist/STATIC/train/checkpoints/ 2>/dev/null | sed 's/checkpoint_0*//' | sed 's/_.*//' | sort -n | tail -1" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr -dc 0-9)
  if [ -n "$out" ] && [ "$out" -ge 500 ] 2>/dev/null; then echo "STEP-REACHED ckpt=$out"; exit 0; fi
  sleep 240
done
