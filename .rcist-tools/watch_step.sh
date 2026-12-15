#!/bin/bash
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -oE '\[step [0-9]+/[0-9]+\][^]]*tok/s=[0-9.]+' /root/NeoBERT/logs/rcist/R1A/trainer.log 2>/dev/null | tail -1; echo TB; grep -c 'Traceback' /root/NeoBERT/logs/rcist/R1A/trainer.log 2>/dev/null | tail -1" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr '\n' '|')
  if echo "$out" | grep -q "tok/s="; then echo "TRAINING-STEP $out"; exit 0; fi
  sleep 180
done
