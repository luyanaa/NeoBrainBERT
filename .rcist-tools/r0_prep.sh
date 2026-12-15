#!/bin/bash
# R0 phase-1 (CPU only): wait for mirror completion -> derive config -> ingest static corpus.
# GPU matrix runs later, after R1-A acceptance.
set -uo pipefail
cd /root/NeoBERT
mkdir -p logs/rcist

# wait for the mirror fetcher to finish (fetch log goes quiet at 200/200)
echo "[R0-prep] waiting for mirror fetch completion"
for i in $(seq 1 240); do
  done_count=$(tail -1 logs/rcist-fastfetch-eegmmidb.log 2>/dev/null | grep -oE "200/200" | head -1)
  fetcher_alive=$(pgrep -cf "fetch" 2>/dev/null || echo 0)
  if [ -n "$done_count" ]; then echo "[R0-prep] mirror complete"; break; fi
  sleep 30
done
ls data/rcist/mirror/eegmmidb | wc -l
ls data/rcist/mirror/eegmat | wc -l

echo "[R0-prep] deriving corpus config"
python3 scripts/rcist/derive_r0_corpus_config.py data/rcist/static conf/eeg_rcist_r0_corpus.yaml data/rcist/mirror 2>&1 | tail -2

if [ -d data/rcist/static/shards ] && [ "$(ls data/rcist/static/shards 2>/dev/null | wc -l)" -gt 0 ]; then
  echo "[R0-prep] static corpus already ingested, skipping"
else
  echo "[R0-prep] ingesting static corpus (CPU-bound, streaming trainer unaffected)"
  OMP_NUM_THREADS=8 python3 -m neobert.eeg.ingest --config conf/eeg_rcist_r0_corpus.yaml > logs/rcist/r0_ingest.log 2>&1
  echo "[R0-prep] ingest rc=$?"
  tail -4 logs/rcist/r0_ingest.log 2>/dev/null | cut -c1-150
fi
echo "[R0-prep] static corpus: $(du -sh data/rcist/static 2>/dev/null | cut -f1) shards=$(ls data/rcist/static/shards 2>/dev/null | wc -l)"
echo "[R0-prep] PREP-DONE"
