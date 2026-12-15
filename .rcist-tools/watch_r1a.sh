#!/bin/bash
# Event-driven R1-A watcher: emits WATCH-CHANGE only when state changes.
# REMOTE_PW must be in the environment (passed at launch, never on disk).
export LC_ALL=C
last=""
while true; do
  LINE=$(expect /tmp/rcist/ssh_long.exp "GEN=\$(ls /root/NeoBERT/data/rcist/physionet/cache/view 2>/dev/null | wc -l); VALDONE=\$(grep -c 'validation corpus complete' /root/NeoBERT/logs/rcist/R1A/producer.log 2>/dev/null); STEP=\$(grep -oE '\[step [0-9]+' /root/NeoBERT/logs/rcist/R1A/trainer.log 2>/dev/null | tail -1); PERR=\$(grep -ciE 'error|traceback' /root/NeoBERT/logs/rcist/R1A/producer.log 2>/dev/null); TERR=\$(grep -ciE 'error|traceback' /root/NeoBERT/logs/rcist/R1A/trainer.log 2>/dev/null); PALIVE=\$(ps aux | grep -c 'neobert.eeg.producer' 2>/dev/null); TALIVE=\$(ps aux | grep -c 'train_musa' 2>/dev/null); MMIDB=\$(ls /root/NeoBERT/data/rcist/mirror/eegmmidb 2>/dev/null | wc -l); echo \"GEN:\$GEN VALDONE:\$VALDONE STEP:\$STEP PERR:\$PERR TERR:\$TERR PALIVE:\$PALIVE TALIVE:\$TALIVE MMIDB:\$MMIDB\"" 2>&1 | grep -v "password\|spawn\|Warning" | grep "^GEN:" | head -1)
  if [ -n "$LINE" ] && [ "$LINE" != "$last" ]; then
    echo "WATCH-CHANGE $LINE"
    last="$LINE"
  fi
  sleep 180
done
