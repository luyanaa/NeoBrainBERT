#!/bin/bash
# Wait for OpenMIIR torrent completion, then full ingest (nice'd to yield CPU to watcher)
cd /home/debian/data/eeg_work
while [ ! -f mirrors/openmiir/DOWNLOAD_DONE.marker ]; do sleep 30; done
echo "=== download done: $(date) ==="
PYTHONPATH=/home/debian/data/NeoBrainBERT TMPDIR=/home/debian/data/eeg_work/tmp \
  nice -n 10 ./venv/bin/python -u local_ingest.py --ds openmiir \
  --src-dir mirrors/openmiir/OpenMIIR/data --ext .fif \
  --subject-regex '(?P<subject>P[0-9]+)'
echo "=== ingest exit=$? ==="
