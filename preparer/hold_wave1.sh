#!/bin/bash
# Hold wave-1's ds005280/ds007221 (user decision 2026-12-22, protect Christmas
# milestone). The running wave-1 (PID 2186001) has the OLD queue in memory and
# CANNOT be restarted without wiping ds004621's progress (stream_dataset rmtree's
# the corpus dir). So: let ds004621 finish, then kill wave-1 the moment it is
# about to advance to ds005280, and clean any partial ds005280 from the race window.
# File stream_queue.py is already edited (ds005280/ds007221 moved to HELD), so any
# FUTURE restart will not pick them up.
cd /home/debian/data/eeg_work
exec > >(tee -a logs/hold_wave1.log) 2>&1
WPID=2186001
echo "[$(date +%H:%M:%S)] hold_wave1: watching ds004621 (wave-1 PID $WPID)..."
while true; do
  if [ -f corpus/ds004621/ingest_report.json ]; then
    echo "[$(date +%H:%M:%S)] ds004621 finished (ingest_report.json present)"
    break
  fi
  if ! kill -0 "$WPID" 2>/dev/null; then
    echo "[$(date +%H:%M:%S)] wave-1 PID $WPID already exited (e.g. fail-closed)"
    break
  fi
  sleep 3
done
# stop wave-1 so it does NOT advance to ds005280 (only if it's still our process)
if kill -0 "$WPID" 2>/dev/null && ps -o args= -p "$WPID" 2>/dev/null | grep -q "stream_queue.py"; then
  kill "$WPID" && echo "[$(date +%H:%M:%S)] killed wave-1 PID $WPID -> ds005280/ds007221 HELD"
  sleep 2
else
  echo "[$(date +%H:%M:%S)] wave-1 already stopped; nothing to kill"
fi
# clean any partial ds005280 from the race window (safe: it is HELD, not completed)
rm -rf corpus/ds005280 stream_staging/ds005280
echo "[$(date +%H:%M:%S)] hold_wave1: done. ds005280/ds007221 held for post-Christmas resume."
echo "[$(date +%H:%M:%S)] ds004621 corpus retained at: $(du -sh corpus/ds004621 2>/dev/null | cut -f1)"
