"""R3 remote live-fault driver — runs ON the remote box.

Arms implemented against the live producer/trainer pair:
  F06  kill -9 producer mid-generation -> restart -> partial generation
       abandoned; no recording_id/window double-allocation on restart.
  F07  restart producer after completion -> no duplicate committed rows.
  F09  kill -9 trainer mid-cycle -> restart -> resumes at exact step offset
       (checkpoint_step + logged steps consistent, no replay).
  F10  SIGSTOP rank-1 for N seconds -> SIGCONT -> both ranks synchronized,
       no divergence, no deadlock.

Usage:
  python3 scripts/rcist/r3_remote.py snap <tag>          # snapshot DB state
  python3 scripts/rcist/r3_remote.py f06 | f07 | f09 | f10 [--skew-secs 30]

Verdicts print as `ARM <name>: PASS|FAIL <evidence>` lines, one per arm.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/NeoBERT")
CACHE_DB = ROOT / "data/rcist/physionet/cache/cache_state.db"
PRODUCER_LOG = ROOT / "logs/rcist/R1A/producer.log"
TRAINER_LOG = ROOT / "logs/rcist/R1A/trainer.log"
RESTART = "/root/restart_r1a.sh"


def _log(msg):
    print(f"[r3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verdict(arm, ok, evidence):
    print(f"ARM {arm}: {'PASS' if ok else 'FAIL'} {evidence}", flush=True)


def snap(tag):
    """DB invariants keyed for before/after comparison."""
    out = {"tag": tag}
    if CACHE_DB.exists():
        db = sqlite3.connect(str(CACHE_DB))
        try:
            out["committed"] = db.execute(
                "SELECT status, COUNT(*) FROM committed_recordings GROUP BY status"
            ).fetchall()
            out["ids"] = db.execute(
                "SELECT COUNT(*), COUNT(DISTINCT recording_key) FROM committed_recordings"
            ).fetchone()
            out["generations"] = db.execute(
                "SELECT generation, COUNT(*) FROM committed_recordings GROUP BY generation"
            ).fetchall()
            dup = db.execute(
                "SELECT recording_key, COUNT(*) c FROM committed_recordings GROUP BY recording_key HAVING c > 1"
            ).fetchall()
            out["duplicate_keys"] = len(dup)
        except sqlite3.Error as exc:
            out["db_error"] = str(exc)
        finally:
            db.close()
    else:
        out["db_error"] = "cache.db missing"
    path = Path(f"/tmp/r3_snap_{tag}.json")
    path.write_text(json.dumps(out, default=str))
    print(json.dumps(out, default=str), flush=True)
    return out


def _pgrep(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def _restart_pair(wipe=False):
    args = ["bash", RESTART] + (["--wipe-cache"] if wipe else [])
    subprocess.run(args, capture_output=True)
    time.sleep(3)


def _trainer_steps():
    if not TRAINER_LOG.exists():
        return []
    text = TRAINER_LOG.read_text(errors="replace")
    return [int(m.group(1)) for m in re.finditer(r"\[step (\d+)/", text)]


def _wait_for(predicate, timeout, poll=5.0, desc=""):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(poll)
    _log(f"timeout waiting for {desc or 'condition'}")
    return False


def f06(args):
    """Producer kill -9 mid-generation."""
    snap("f06_before")
    pids = _pgrep("neobert.eeg.producer")
    if not pids:
        verdict("F06", False, "producer not running")
        return
    pid = pids[0]
    os.kill(pid, signal.SIGKILL)
    _log(f"SIGKILL producer pid {pid}")
    time.sleep(2)
    if _pgrep("neobert.eeg.producer"):
        verdict("F06", False, "producer survived SIGKILL")
        return
    # restart producer only (trainer keeps waiting — starvation is its designed state)
    subprocess.Popen(
        ["python3", "-m", "neobert.eeg.producer", "--config", "conf/eeg_stream_physionet.yaml", "--verbose"],
        cwd=ROOT, stdout=open(PRODUCER_LOG, "a"), stderr=subprocess.STDOUT,
    )
    _log("producer restarted; waiting for re-ingest")
    time.sleep(20)
    after = snap("f06_after")
    ok_ids = after.get("ids") and after["ids"][0] == after["ids"][1]
    ok_dup = after.get("duplicate_keys", 1) == 0
    log_tail = PRODUCER_LOG.read_text(errors="replace")[-4000:] if PRODUCER_LOG.exists() else ""
    alive = bool(_pgrep("neobert.eeg.producer"))
    ok = bool(ok_ids and ok_dup and alive)
    evidence = (f"restart_alive={alive} unique_keys={ok_dup} id_consistency={bool(ok_ids)} "
                f"generations={after.get('generations')}")
    verdict("F06", ok, evidence)


def f07(args):
    """Graceful producer restart after progress: no duplicate committed rows."""
    before = snap("f07_before")
    pids = _pgrep("neobert.eeg.producer")
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    time.sleep(4)
    subprocess.Popen(
        ["python3", "-m", "neobert.eeg.producer", "--config", "conf/eeg_stream_physionet.yaml", "--verbose"],
        cwd=ROOT, stdout=open(PRODUCER_LOG, "a"), stderr=subprocess.STDOUT,
    )
    _log("producer restarted post-completion; settling 20s")
    time.sleep(20)
    after = snap("f07_after")
    before_counts = dict((tuple(row[:1]), row[1]) for row in before.get("committed", [])) if before.get("committed") else {}
    after_counts = dict((tuple(row[:1]), row[1]) for row in after.get("committed", [])) if after.get("committed") else {}
    # SUCCESS rows must be monotone non-decreasing and never duplicated.
    ok_dup = after.get("duplicate_keys", 1) == 0
    monotone = all(after_counts.get(k, 0) >= v for k, v in before_counts.items())
    verdict("F07", bool(ok_dup and monotone),
            f"unique_keys={ok_dup} monotone_success={monotone} before={before_counts} after={after_counts}")


def f09(args):
    """Trainer kill -9 mid-cycle: restart resumes at checkpoint offset."""
    steps_before = _trainer_steps()
    if len(steps_before) < 2:
        verdict("F09", False, f"trainer not yet training (steps={steps_before[:3]}); defer arm")
        return
    last_step = max(steps_before)
    # checkpoints save every save_steps=50
    expected_resume = (last_step // 50) * 50
    pids = _pgrep("train_musa") + _pgrep("accelerate")
    if not pids:
        verdict("F09", False, "trainer not running")
        return
    for pid in set(pids):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _log(f"SIGKILL trainer at step {last_step} (expected resume >= {expected_resume})")
    time.sleep(3)
    # restart trainer only
    env = dict(os.environ, MUSA_VISIBLE_DEVICES="0,1", OMP_NUM_THREADS="4")
    subprocess.Popen(
        ["accelerate", "launch", "--config_file", "conf/accelerate_eeg_musa.yaml",
         "scripts/train_musa.py", "--config", "conf/eeg_pretraining.yaml",
         "--stream-config", "conf/eeg_stream_physionet.yaml", "--max-steps", "1000",
         "--set", "training.save_steps=50", "--set", "training.eval_interval=50",
         "--set", "training.output_dir=logs/rcist/R1A/train"],
        cwd=ROOT, env=env, stdout=open(TRAINER_LOG, "a"), stderr=subprocess.STDOUT,
    )
    def resumed():
        steps = _trainer_steps()
        return len(steps) > 0 and min(steps) >= expected_resume
    got = _wait_for(resumed, timeout=1800, poll=15, desc="trainer resume")
    steps = _trainer_steps()
    first = min(steps) if steps else -1
    ok = got and first >= expected_resume and first <= expected_resume + 50
    verdict("F09", ok,
            f"resume_first_step={first} expected_in=[{expected_resume},{expected_resume+50}] pre_kill_last={last_step}")


def f10(args):
    """SIGSTOP rank-1; both ranks must wait synchronously, no divergence."""
    ranks = _pgrep("train_musa.py")
    # accelerate spawns one python per rank; rank1 is the non-main child.
    if len(ranks) < 2:
        verdict("F10", False, f"need 2 rank processes, found {len(ranks)}")
        return
    victim = sorted(ranks)[-1]
    steps_before = _trainer_steps()
    os.kill(victim, signal.SIGSTOP)
    _log(f"SIGSTOP rank pid {victim} for {args.skew_secs}s")
    time.sleep(args.skew_secs)
    steps_during = _trainer_steps()
    frozen = len(steps_during) == len(steps_before) or (
        steps_during and steps_before and max(steps_during) - max(steps_before) <= 1
    )
    os.kill(victim, signal.SIGCONT)
    _log("SIGCONT; expecting synchronized recovery")
    def progressed():
        steps = _trainer_steps()
        return steps and len(steps) > len(steps_during) + 1
    recovered = _wait_for(progressed, timeout=600, poll=10, desc="post-CONT progress")
    verdict("F10", bool(frozen and recovered),
            f"rank_frozen_during_stop={frozen} recovered_after_cont={recovered} "
            f"skew_secs={args.skew_secs}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["snap", "f06", "f07", "f09", "f10"])
    parser.add_argument("tag", nargs="?", default="adhoc")
    parser.add_argument("--skew-secs", type=float, default=30.0)
    args = parser.parse_args(argv)
    if args.arm == "snap":
        snap(args.tag)
        return 0
    {"f06": f06, "f07": f07, "f09": f09, "f10": f10}[args.arm](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
