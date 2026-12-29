#!/usr/bin/env python3
"""OSF recovery watcher: wait for OSF infrastructure to recover, then run the
OSF-dependent pipelines in order:
  1. osf_lee2021.py --ingest   (Lee2021Mobile_ERP sourcedata 50ch@500Hz, ~5GB)
  2. zuco1_pipeline.py         (ZuCo 1.0 raw 273 .mat / 18.11GB, disk-guarded)

Polls the waterbutler sourcedata folder URL every POLL_SECONDS until HTTP 200
(OSF was returning 500/502 on 2026-12-23 ~10:08-10:25 CST). Logs to
logs/osf_recovery_watcher.log. Exits when both pipelines have run (or on
--once if OSF already healthy).
"""
import subprocess, sys, time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
POLL_SECONDS = 120
CHECK_URL = "https://files.de-1.osf.io/v1/resources/r7s9b/providers/osfstorage/60fe48260c4cba0107bc7d11/"  # waterbutler = actual dependency (api.osf.io was 500 while waterbutler recovered first)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def osf_healthy():
    r = subprocess.run(["curl", "-gsL", "-m", "20", "-o", "/dev/null", "-w", "%{http_code}", CHECK_URL],
                       capture_output=True, text=True)
    return r.stdout.strip() == "200"

def run(cmd, logfile):
    log(f"running: {' '.join(cmd)}")
    with open(logfile, "a") as lf:
        r = subprocess.run(cmd, cwd=WORK, stdout=lf, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ,
                                "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                                "TMPDIR": str(WORK / "tmp")})
    log(f"exit={r.returncode}: {' '.join(cmd)}")
    return r.returncode

if __name__ == "__main__":
    once = "--once" in sys.argv
    log("OSF recovery watcher started")
    while True:
        if osf_healthy():
            log("OSF healthy -> starting pipelines")
            break
        if once:
            log("OSF still down (--once), exiting")
            sys.exit(2)
        log(f"OSF down, retry in {POLL_SECONDS}s")
        time.sleep(POLL_SECONDS)
    # 1. Lee2021Mobile_ERP
    run([str(WORK / "venv/bin/python"), "-u", str(WORK / "osf_lee2021.py"), "--ingest"],
        WORK / "logs/osf_lee2021_full.log")
    # 2. ZuCo 1.0 (self disk-guarded)
    run([str(WORK / "venv/bin/python"), "-u", str(WORK / "zuco1_pipeline.py")],
        WORK / "logs/zuco1_pipeline.log")
    log("watcher done")
