#!/usr/bin/env python3
"""CPU-only supervisor for a growing EEG stream training job.

Usage:
    growing_supervisor.py --cache-dir DIR --output-dir DIR \
        [--stream-config FILE] [--poll-seconds 10] [--heartbeat-timeout 120]
        [--no-progress-timeout 1800] [--supervisor-max-wait 7200] -- <trainer argv>

Never writes training markers; the trainer owns output_dir/paused_for_data.json.
Runs argv, waits for the next complete cache generation after a clean pause,
and relaunches with ``--set trainer.resume=true``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
        replay = db.execute("SELECT 1 FROM cache_meta WHERE key='catalog_replay'").fetchone()
        for generation, shards_json in rows:
            if replay and generation != paused_generation + 1:
                return None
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
    no_progress_timeout: float = 1800,
    supervisor_max_wait: float = 7200,
) -> Tuple[str, Optional[int]]:
    started = time.monotonic()
    last_notice = started
    progress_at = started
    progress = None
    deadline = started + supervisor_max_wait
    while True:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"supervisor maximum wait exceeded after generation {paused_generation}")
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
            marker = (status.get("generation"), status.get("last_progress_at"),
                      status.get("bytes_downloaded"))
            if marker != progress:
                progress, progress_at = marker, now
            if fresh and now - progress_at >= no_progress_timeout:
                raise RuntimeError(f"producer alive but no progress for {no_progress_timeout:g}s")
            if not fresh and now - last_notice >= heartbeat_timeout:
                print(
                    "[supervisor] producer heartbeat missing/stale; waiting for producer recovery",
                    flush=True,
                )
                last_notice = now
        elif now - last_notice >= heartbeat_timeout:
            print("[supervisor] producer status missing; waiting for producer", flush=True)
            last_notice = now
        remaining = deadline - now
        if status and fresh:
            remaining = min(remaining, progress_at + no_progress_timeout - now)
        time.sleep(max(0.0, min(remaining, poll_seconds, heartbeat_timeout)))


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
    parser.add_argument("--stream-config", type=Path)
    parser.add_argument("--heartbeat-timeout", type=float)
    parser.add_argument("--no-progress-timeout", type=float)
    parser.add_argument("--supervisor-max-wait", type=float)
    parser.add_argument("trainer_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    trainer_argv = list(args.trainer_argv)
    if trainer_argv and trainer_argv[0] == "--":
        trainer_argv = trainer_argv[1:]
    if not trainer_argv:
        parser.error("missing trainer argv after --")
    config = args.stream_config
    if config is None and "--stream-config" in trainer_argv:
        config = Path(trainer_argv[trainer_argv.index("--stream-config") + 1])
    watchdog = {}
    if config is not None:
        import yaml
        watchdog = yaml.safe_load(config.read_text(encoding="utf-8"))["stream"].get("watchdog", {})
    for attr, key, default in (
        ("heartbeat_timeout", "heartbeat_timeout_seconds", 120),
        ("no_progress_timeout", "no_progress_timeout_seconds", 1800),
        ("supervisor_max_wait", "supervisor_max_wait_seconds", 7200),
    ):
        if getattr(args, attr) is None:
            setattr(args, attr, float(watchdog.get(key, default)))
    if any(not math.isfinite(v) or v <= 0 for v in (
        args.poll_seconds, args.heartbeat_timeout, args.no_progress_timeout, args.supervisor_max_wait
    )):
        parser.error("watchdog and poll intervals must be positive and finite")

    cache_dir = args.cache_dir.expanduser()
    output_dir = args.output_dir.expanduser()
    marker_path = output_dir / "paused_for_data.json"

    marker = _read_json(marker_path)
    if marker is not None and marker.get("state") == "paused_for_data":
        # Supervisor restarted while the job is already paused: never launch a
        # fresh run; validate the checkpoint and wait for new data to resume.
        pending = marker
    else:
        resume_argv = list(trainer_argv)
        latest = output_dir / "latest_checkpoint"
        if (latest / "COMMITTED").is_file():
            # No pause marker but a committed checkpoint exists: this is a
            # crash/kill restart, not a fresh experiment. Without resume the
            # trainer would silently fork a new chain from step zero and the
            # crash-restart watchdog would amplify that corruption.
            resume_argv = trainer_argv + ["--set", "trainer.resume=true"]
            print(
                "[supervisor] committed checkpoint present without pause "
                "marker; first launch resumes after crash",
                flush=True,
            )
        before_marker = _marker_identity(marker)
        rc = _run(resume_argv)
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
            args.no_progress_timeout,
            args.supervisor_max_wait,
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


def _declare_ptraceable() -> None:
    """Allow the priority scheduler to ptrace-seize this supervisor.

    yama ptrace_scope=1 otherwise limits ptrace to descendants, and the
    priority scheduler is a sibling process, not a descendant.  Declaring
    PR_SET_PTRACER_ANY is confined to this process: it changes no system
    policy and exposes nothing beyond what the owning user can already do.
    Failure is non-fatal — adoption then fails closed per spec."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_SET_PTRACER = 0x59616D61
        libc.prctl(PR_SET_PTRACER, ctypes.c_ulong(-1).value, 0, 0, 0)
    except Exception:
        pass


if __name__ == "__main__":
    _declare_ptraceable()
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f"[supervisor] error: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)
