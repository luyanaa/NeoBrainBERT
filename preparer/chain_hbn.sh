#!/bin/bash
# Chain: wait for LEMON stream to finish, then launch HBN ds005510 (user decision
# 2026-12-21: "等LEMON完再启动HBN"). Only launches if free disk > 45GB (standing
# policy threshold); otherwise holds and logs. wave-1 queue is left untouched.
cd /home/debian/data/eeg_work
exec > >(tee -a logs/chain_hbn.log) 2>&1
echo "[$(date +%H:%M:%S)] chain_hbn: waiting for lemon_stream.py to finish..."
# Manual approval guard: full ds005510 streaming must not auto-start without explicit go-ahead.
if [ "${HBN_STREAM_APPROVED:-0}" != "1" ]; then
  echo "[$(date +%H:%M:%S)] chain_hbn: DISABLED (set HBN_STREAM_APPROVED=1 only with explicit user approval); exiting"
  exit 0
fi
# anchored pattern matches ONLY the python process (no self-match / wrapper match)
while pgrep -f "^\./venv/bin/python lemon_stream\.py$" > /dev/null; do
  sleep 30
done
echo "[$(date +%H:%M:%S)] chain_hbn: LEMON process ended."
# brief settle so final corpus write / verify completes and disk reading stabilizes
sleep 15
FREE_GB=$(df -BG / | tail -1 | awk '{print $4}' | tr -d 'G')
echo "[$(date +%H:%M:%S)] chain_hbn: free disk = ${FREE_GB}GB (need >45 to launch HBN)"
if [ "$FREE_GB" -gt 45 ]; then
  echo "[$(date +%H:%M:%S)] chain_hbn: launching HBN ds005510"
  TMPDIR=/home/debian/data/eeg_work/tmp PYTHONPATH=/home/debian/data/NeoBrainBERT \
    ./venv/bin/python hbn_stream.py ds005510 2>&1 | tee logs/hbn_ds005510.log
  echo "[$(date +%H:%M:%S)] chain_hbn: HBN ds005510 exited rc=$?"
else
  echo "[$(date +%H:%M:%S)] chain_hbn: disk too low (${FREE_GB}GB) — HBN ds005510 HELD, not launched"
fi
echo "[$(date +%H:%M:%S)] chain_hbn: done"
