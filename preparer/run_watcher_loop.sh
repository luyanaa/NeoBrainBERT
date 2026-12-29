#!/bin/bash
# Watcher loop: repeatedly run dual_line.py --max 3 (small-first) until queue drains
# or disk falls below the user's temporary 10GB threshold (code hard guard: 8GB).
# Started 2026-12-23 per user instruction "重启 watcher 继续跑小数据队列".
cd /home/debian/data/eeg_work
echo "=== watcher loop started $(date) ==="
while true; do
  N=$(python3 -c "
import json, os, re
st=json.load(open('logs/ms_upload_state.json')); done=st.get('done',[])
if isinstance(done,dict): done=list(done.keys())
done=set(done)
q=json.load(open('moabb_nemar_queue.json'))
def _ds(n): return re.sub(r'[^a-z0-9_]','_',n.lower()).strip('_')
print(sum(1 for e in q if e.get('nemar') and _ds(e['name']) not in done and not os.path.exists('corpus/'+_ds(e['name'])+'/ingest_report.json')))
")
  FREE_BYTES=$(df -B1 --output=avail / | tail -1 | tr -d ' ')
  FREE_GB=$(awk "BEGIN{printf \"%.1f\", $FREE_BYTES/1e9}")
  echo "[$(date +%H:%M:%S)] free=${FREE_GB}GB actionable=${N}"
  if [ "$N" -eq 0 ]; then echo "queue drained -> stopping loop"; break; fi
  if [ "$FREE_BYTES" -lt 10000000000 ]; then echo "disk below 10GB (user temp threshold) -> pausing loop"; break; fi
  ./venv/bin/python -u dual_line.py --max 3 >> logs/watcher_loop.log 2>&1
  echo "[$(date +%H:%M:%S)] batch exit=$?"
done
echo "=== watcher loop ended $(date) ==="