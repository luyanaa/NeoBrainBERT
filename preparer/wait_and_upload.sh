#!/bin/bash
# Wait for any running ms_upload to finish (state file has no lock), then upload ofner2017.
cd /home/debian/data/eeg_work
while pgrep -f "ms_upload_corpus.py --only" > /dev/null; do
  sleep 15
done
echo "[$(date +%H:%M:%S)] no upload running -> starting ofner2017 upload"
./venv_ms/bin/python -u ms_upload_corpus.py --only ofner2017
