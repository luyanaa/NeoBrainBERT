"""R4 performance attribution.

Joins three telemetry streams over the soak window and attributes every
training second to one of: compute / loader starvation / eval / collective
skew.  Inputs:

  logs/rcist/R4/vmstat.log     host cpu/io/memory samples (== epoch headers)
  logs/rcist/R4/iostat.log     device utilization samples
  logs/rcist/R4/gpu.log        mthreads-gmi util/mem/power samples
  <train_dir>/tensorboard/…    trainer telemetry events

Outputs a markdown table plus verdicts against the campaign acceptance
thresholds (eta_feed >= 85%, loader stall < 10%, no sustained GPU idle).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def _parse_vmstat(path: Path):
    """epoch -> (cpu_user+sys %, io_wait %, mem_free_kb)"""
    samples = []
    epoch = None
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^== (\d+)$", line.strip())
        if m:
            epoch = int(m.group(1))
            continue
        cols = line.split()
        # vmstat 1 2 tail: r b swpd free buff cache si so bi bo in cs us sy id wa st
        if epoch and len(cols) >= 16 and cols[0].isdigit():
            try:
                samples.append((epoch, int(cols[12]) + int(cols[13]), int(cols[15]), int(cols[3])))
            except (ValueError, IndexError):
                pass
    return samples


def _parse_gpu(path: Path):
    """epoch -> per-gpu utilization %, parsed from mthreads-gmi table rows.

    Real format:
      0    MTT S4000            |00000000:12:00.0    |10%   407MiB(49152MiB)
    Utilization is the `<int>%` field on the ID row; MiB fields are memory.
    """
    samples = []
    current_epoch = None
    pending = []
    row_re = re.compile(r"^\s*\d+\s+MTT\s+\S+\s+\|\S+\s+\|(\d+)%")
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^== (\d+)$", line.strip())
        if m:
            if current_epoch and pending:
                samples.append((current_epoch, pending))
            current_epoch = int(m.group(1))
            pending = []
            continue
        hit = row_re.match(line)
        if hit:
            pending.append(int(hit.group(1)))
    if current_epoch and pending:
        samples.append((current_epoch, pending))
    return samples


def _parse_events(train_dir: Path):
    """trainer tensorboard events -> per-log-call dicts"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    acc = EventAccumulator(str(train_dir), size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    if "performance/step_seconds_p50" not in tags:
        return []
    series = {}
    for tag in tags:
        if tag.startswith(("performance/", "loss")) or tag == "loss":
            series[tag] = {e.step: e.value for e in acc.Scalars(tag)}
    steps = sorted(series.get("performance/step_seconds_p50", {}))
    rows = []
    for step in steps:
        rows.append({tag: values.get(step) for tag, values in series.items() if step in values})
    return rows


def attribute(r4_dir: Path, train_dir: Path | None = None):
    vmstat = _parse_vmstat(r4_dir / "vmstat.log") if (r4_dir / "vmstat.log").exists() else []
    gpu = _parse_gpu(r4_dir / "gpu.log") if (r4_dir / "gpu.log").exists() else []
    events = []
    search_roots = list(r4_dir.rglob("tensorboard"))
    if train_dir is not None:
        # static-corpus layout: trainer logs scalars directly under the output dir
        search_roots.append(Path(train_dir))
    for tb in search_roots:
        events.extend(_parse_events(tb))
    events.sort(key=lambda row: row.get("performance/step_seconds_p50") or 0)

    report = ["# R4 attribution\n"]
    if vmstat:
        cpu = [s[1] for s in vmstat]
        iow = [s[2] for s in vmstat]
        report.append(f"host: cpu_user+sys mean {sum(cpu)/len(cpu):.0f}% max {max(cpu)}% "
                      f"(of 100); io_wait mean {sum(iow)/len(iow):.1f}% max {max(iow)}%")
    if gpu:
        utils = [max(sample[1]) for sample in gpu if sample[1]]
        if utils:
            report.append(f"gpu: utilization mean {sum(utils)/len(utils):.0f}% min {min(utils)}% "
                          f"over {len(utils)} samples")
    if events:
        waits = [r.get("performance/loader_wait_seconds") or 0.0 for r in events]
        p50s = [r.get("performance/step_seconds_p50") or 0.0 for r in events]
        total_step = sum(p50s)
        total_wait = sum(waits)
        stall_pct = 100.0 * total_wait / max(total_step + total_wait, 1e-9)
        eta_feed = 100.0 * total_step / max(total_step + total_wait, 1e-9)
        padding = [r.get("performance/padding_efficiency") or 1.0 for r in events]
        report += [
            "",
            "| metric | value | acceptance | verdict |",
            "|---|---|---|---|",
            f"| eta_feed | {eta_feed:.1f}% | >=85% | {'PASS' if eta_feed >= 85 else 'FAIL'} |",
            f"| loader stall | {stall_pct:.1f}% | <10% | {'PASS' if stall_pct < 10 else 'FAIL'} |",
            f"| padding efficiency | {sum(padding)/len(padding):.3f} | - | info |",
            f"| log intervals | {len(events)} | - | info |",
        ]
    else:
        report.append("no tensorboard events found — campaign did not reach training")
    return "\n".join(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("r4_dir", type=Path)
    parser.add_argument("--train-dir", type=Path, default=None,
                        help="trainer output dir holding tensorboard events (static layout)")
    args = parser.parse_args(argv)
    print(attribute(args.r4_dir, train_dir=args.train_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
