#!/bin/bash
# fires on first training step OR new traceback growth
last_tb=""
while true; do
  out=$(REMOTE_PW="$REMOTE_PW" expect /tmp/rcist/ssh_long.exp "grep -oE '\[step [0-9]+/[0-9]+\][^]]*tok/s=[0-9.]+' /root/NeoBERT/logs/rcist/R1A/trainer.log 2>/dev/null | tail -1; echo TB; grep -cE 'GenerationStarvationError|RuntimeError' /root/NeoBERT/logs/rcist/R1A/trainer.log 2>/dev/null" 2>/dev/null | grep -v "password\|spawn\|Warning" | tr '\n' '|')
  if echo "$out" | grep -q "tok/s="; then echo "TRAINING-STEP $out"; exit 0; fi
  tb=$(echo "$out" | sed 's/.*TB|//; s/|.*//' | tr -dc 0-9)
  if [ -n "$tb" ] && [ -n "$last_tb" ] && [ "$tb" -gt "$last_tb" ]; then echo "TRAINER-NEW-ERROR tb=$tb"; exit 0; fi
  [ -n "$tb" ] && last_tb=$tb
  sleep 300
done
