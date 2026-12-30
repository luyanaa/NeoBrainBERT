#!/usr/bin/env python3
"""Read-only periodic posix_fadvise(POSIX_FADV_DONTNEED) page-cache sweeper.

Prevents container page-cache buildup on AutoDL 400 GiB cgroup hosts during
large shard-store reads without modifying any shard or database file.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import os
import signal
import sys
import time
from pathlib import Path
from typing import Tuple

_STOP = False


def _handle_signal(signum, _frame) -> None:
    global _STOP
    _STOP = True


def _evict_one(path: Path) -> bool:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    finally:
        os.close(fd)


def sweep_once(store_dir: Path, max_workers: int = 16) -> Tuple[int, int, int, float]:
    t0 = time.perf_counter()
    files = [p for p in store_dir.rglob("*.bin") if p.is_file() and not p.is_symlink()]
    evicted = 0
    errors = 0
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return 0, len(files), 0, time.perf_counter() - t0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_evict_one, p) for p in files]
        for fut in concurrent.futures.as_completed(futures):
            try:
                if fut.result():
                    evicted += 1
            except OSError:
                errors += 1
    return evicted, len(files), errors, time.perf_counter() - t0


def _emit(line: str, log_path: Path | None) -> None:
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-dir", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if not args.store_dir.is_dir():
        _emit(f"ERROR store_dir does not exist: {args.store_dir}", args.log)
        return 2

    while not _STOP:
        evicted, total, errors, elapsed = sweep_once(args.store_dir, max_workers=args.workers)
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _emit(
            f"{ts} sweep evicted={evicted} errors={errors} files={total} elapsed_s={elapsed:.2f}",
            args.log,
        )
        if args.once:
            break
        deadline = time.monotonic() + max(1.0, float(args.interval))
        while not _STOP and time.monotonic() < deadline:
            time.sleep(min(1.0, deadline - time.monotonic()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
