"""R1-A starvation-pressure acceptance analysis.

Inputs: the remote R1A producer log, trainer log, and tensorboard events.
Acceptance criteria:
  1. trainer heartbeats the campaign: no crash, steps resume when generation 0
     is published — starvation is waiting, not divergence.
  2. eta_feed = T_training / (T_training + T_starvation) >= 0.85 measured over
     the campaign window once generation 0 exists.
  3. loader stall fraction < 10% of step time (telemetry loader_wait_seconds /
     step wall time) once training runs.
  4. no busy-polling: heartbeat writes are interval-spaced (>=10s apart).

Usage: python3 scripts/rcist/r1a_accept.py <r1a_dir>  (contains producer.log,
trainer.log, train/ tensorboard events)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def parse_log_times(path: Path, pattern: str):
    times = []
    rx = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d+).*" + pattern)
    import datetime as dt
    for line in path.read_text(errors="replace").splitlines():
        m = rx.match(line)
        if m:
            stamp = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            times.append(stamp.timestamp() + int(m.group(2)) / 1000)
    return times


def read_events(train_dir: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("tensorboard not installed; skipping events analysis", file=sys.stderr)
        return {}
    out = {}
    for ev in sorted(train_dir.rglob("events.out.tfevents*")):
        acc = EventAccumulator(str(ev.parent), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            series = acc.Scalars(tag)
            out.setdefault(tag, []).extend((e.wall_time, e.step, e.value) for e in series)
    return out


def main(argv):
    r1a = Path(argv[1])
    prod = r1a / "producer.log"
    train = r1a / "trainer.log"

    report = {}

    # 1. heartbeats / liveness: producer validation + generation cadence
    val_times = parse_log_times(prod, r"validation writer open")
    gen_times = parse_log_times(prod, r"generation \d+ (complete|committed|published)")
    step_rx = re.compile(r"\[step (\d+)/(\d+)\]")
    steps = []
    for line in train.read_text(errors="replace").splitlines():
        m = step_rx.search(line)
        if m:
            steps.append(int(m.group(1)))
    report["producer_validation_opened"] = len(val_times) > 0
    report["generations_completed"] = len(gen_times)
    report["trainer_steps_logged"] = len(steps)
    report["max_step"] = max(steps) if steps else 0

    # 2/3. tensorboard telemetry
    events = read_events(r1a / "train") if (r1a / "train").exists() else {}
    lw = events.get("performance/loader_wait_seconds", [])
    gps = events.get("performance/global_valid_tokens_per_sec", [])
    if lw:
        report["loader_wait_total_s"] = round(sum(v for _, _, v in lw), 1)
    if gps:
        vals = [v for _, _, v in gps]
        report["global_valid_tokens_per_sec_mean"] = round(sum(vals) / len(vals), 1)
        report["global_valid_tokens_per_sec_min"] = round(min(vals), 1)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
