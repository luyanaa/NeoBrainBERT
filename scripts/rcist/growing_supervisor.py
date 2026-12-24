#!/usr/bin/env python3
"""CPU-only supervisor for a growing EEG stream training job.

Usage:
    growing_supervisor.py --cache-dir DIR --output-dir DIR \
        [--poll-seconds 10] [--heartbeat-timeout 900] -- <trainer argv>

Never writes training markers; the trainer owns output_dir/paused_for_data.json.
Runs argv, waits for the next complete cache generation after a clean pause,
and relaunches with ``--set trainer.resume=true``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _marker_identity(marker: Optional[Dict[str, Any]]) -> Optional[Tuple[Any, Any, Any]]:
    if not isinstance(marker, dict):
        return None
    return (marker.get("state"), marker.get("generation"), marker.get("step"))


def _require_committed_checkpoint(output_dir: Path) -> None:
    latest = output_dir / "latest_checkpoint"
    if not latest.exists():
        raise RuntimeError(
            f"paused marker without committed latest checkpoint: {latest}/COMMITTED"
        )
    committed = latest / "COMMITTED"
    if not committed.is_file():
        raise RuntimeError(f"latest checkpoint is not COMMITTED: {committed}")
    manifest = latest / "manifest.json"
    if manifest.is_file():
        expected = committed.read_text(encoding="utf-8").strip()
        actual = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if expected and expected != actual:
            raise RuntimeError("latest checkpoint COMMITTED hash mismatch")


def _next_complete_generation(cache_dir: Path, paused_generation: int) -> Optional[int]:
    db_path = cache_dir / "cache_state.db"
    if not db_path.is_file():
        return None
    try:
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
    except sqlite3.Error:
        return None
    try:
        rows = db.execute(
            "SELECT generation, shards_json FROM metadata "
            "WHERE generation > ? AND generation >= 0 ORDER BY generation ASC",
            (int(paused_generation),),
        ).fetchall()
        resident = {
            row[0]
            for row in db.execute(
                "SELECT shard_relpath FROM shards WHERE state='resident'"
            ).fetchall()
        }
        for generation, shards_json in rows:
            expected = json.loads(shards_json) if shards_json else []
            if all(rel in resident for rel in expected):
                return int(generation)
        return None
    except (sqlite3.Error, ValueError, TypeError):
        return None
    finally:
        db.close()


def _producer_status(cache_dir: Path) -> Optional[Dict[str, Any]]:
    for name in ("producer_status.json", "producer_state.json"):
        status = _read_json(cache_dir / name)
        if status is not None:
            return status
    return None


def _wait_for_next_generation(
    cache_dir: Path,
    paused_generation: int,
    poll_seconds: float,
    heartbeat_timeout: float,
) -> Tuple[str, Optional[int]]:
    started = time.monotonic()
    last_notice = started
    while True:
        generation = _next_complete_generation(cache_dir, paused_generation)
        if generation is not None:
            return "generation", generation
        status = _producer_status(cache_dir)
        now = time.monotonic()
        if status is not None:
            if status.get("fatal_error") or status.get("state") in ("failed", "error"):
                raise RuntimeError(
                    f"producer failed: {status.get('fatal_error') or status.get('error') or status.get('state')}"
                )
            if status.get("finished"):
                return "finished", None
            heartbeat = status.get("heartbeat_at")
            fresh = False
            if heartbeat is not None:
                try:
                    fresh = (time.time() - float(heartbeat)) < heartbeat_timeout
                except (TypeError, ValueError):
                    fresh = False
            if not fresh and now - last_notice >= max(30.0, heartbeat_timeout):
                print(
                    "[supervisor] producer heartbeat missing/stale; waiting for producer recovery",
                    flush=True,
                )
                last_notice = now
        elif now - last_notice >= max(30.0, heartbeat_timeout):
            print("[supervisor] producer status missing; waiting for producer", flush=True)
            last_notice = now
        time.sleep(max(0.01, poll_seconds))


def _run(argv: list[str]) -> int:
    try:
        return int(subprocess.run(argv).returncode)
    except FileNotFoundError as exc:
        print(f"[supervisor] trainer argv not found: {exc}", file=sys.stderr, flush=True)
        return 127


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--heartbeat-timeout", type=float, default=900.0)
    parser.add_argument("trainer_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    trainer_argv = list(args.trainer_argv)
    if trainer_argv and trainer_argv[0] == "--":
        trainer_argv = trainer_argv[1:]
    if not trainer_argv:
        parser.error("missing trainer argv after --")
    if args.poll_seconds <= 0 or args.heartbeat_timeout <= 0:
        parser.error("poll-seconds and heartbeat-timeout must be positive")

    cache_dir = args.cache_dir.expanduser()
    output_dir = args.output_dir.expanduser()
    marker_path = output_dir / "paused_for_data.json"

    marker = _read_json(marker_path)
    if marker is not None and marker.get("state") == "paused_for_data":
        # Supervisor restarted while the job is already paused: never launch a
        # fresh run; validate the checkpoint and wait for new data to resume.
        pending = marker
    else:
        before_marker = _marker_identity(marker)
        rc = _run(trainer_argv)
        marker = _read_json(marker_path)
        identity = _marker_identity(marker)
        if rc != 0 or marker is None or marker.get("state") != "paused_for_data":
            return rc
        # A marker that predates this run and was not rewritten is stale: never
        # relaunch an unchanged pause marker.
        if identity == before_marker:
            return rc
        pending = marker

    while True:
        _require_committed_checkpoint(output_dir)
        generation, paused_at = pending.get("generation"), pending.get("step")
        if generation is None:
            raise RuntimeError("paused_for_data.json missing generation")
        result, next_generation = _wait_for_next_generation(
            cache_dir,
            int(generation),
            args.poll_seconds,
            args.heartbeat_timeout,
        )
        if result == "finished":
            print(
                f"[supervisor] producer finished with no complete generation "
                f"after {generation}; exiting",
                flush=True,
            )
            return 0
        print(
            f"[supervisor] generation {next_generation} complete after pause "
            f"at generation {generation} step {paused_at}; resuming",
            flush=True,
        )
        previous_identity = _marker_identity(pending)
        rc = _run(trainer_argv + ["--set", "trainer.resume=true"])
        marker = _read_json(marker_path)
        identity = _marker_identity(marker)
        if marker is None or marker.get("state") != "paused_for_data":
            return rc
        if identity == previous_identity:
            print(
                "[supervisor] paused marker unchanged after relaunch; not "
                "relaunching again",
                flush=True,
            )
            return rc
        pending = marker


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f"[supervisor] error: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)
