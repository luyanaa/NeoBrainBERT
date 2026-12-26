#!/usr/bin/env python3
"""Priority supervisor for the 29M primary and isolated 5M secondary EEG runs.

The supervisor is CPU-only and stdlib-driven (Linux /proc + POSIX flock).  It
adopts an existing growing_supervisor.py CPU parent by stopping only that
process, waits for its active trainer tree to reach a clean pause, and then
owns scheduling between the primary (29M) and secondary (5M) jobs.  The
primary always wins when a complete newer cache generation exists; the
secondary only runs between primary pauses and is asked to preempt through
secondary_output_dir/stop_requested.json.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import errno
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:  # imported as scripts.rcist.priority_supervisor
    from . import growing_supervisor as _legacy
except ImportError:  # executed directly as python scripts/rcist/priority_supervisor.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import growing_supervisor as _legacy  # type: ignore

_next_complete_generation = _legacy._next_complete_generation
_producer_status = _legacy._producer_status
_require_committed_checkpoint = _legacy._require_committed_checkpoint
_read_json = _legacy._read_json

PROC_ROOT = Path("/proc")
UTC8 = _dt.timezone(_dt.timedelta(hours=8))

_NON_PROCESS_BASENAMES = {
    "sh", "bash", "dash", "zsh", "fish", "screen", "tmux", "watch",
    "grep", "egrep", "fgrep", "rg", "tail", "head", "less", "more",
    "vim", "vi", "nano", "ps", "pgrep", "lsof",
}


class SupervisorError(RuntimeError):
    """Fatal fail-closed condition for the supervisor."""


class LaunchConfigError(SupervisorError):
    """Invalid CLI / launch JSON / profile path configuration."""


class SecondaryUnavailable(RuntimeError):
    """Secondary checkpoint/launch failure: disable 5M for this pause."""


class ShutdownRequested(Exception):
    """Internal flow-control exception for a handled SIGTERM/SIGINT."""


@dataclass(frozen=True)
class ProcStat:
    pid: int
    comm: str
    state: str
    ppid: int
    pgrp: int
    session: int
    starttime: int

    @property
    def zombie(self) -> bool:
        return self.state in ("Z", "X", "x")


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    starttime: int


@dataclass(frozen=True)
class ProfileProcess:
    pid: int
    starttime: int
    ppid: int
    state: str
    argv: Tuple[str, ...]


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    step: int
    committed_sha256: str
    stream_state: Any


@dataclass(frozen=True)
class LaunchSpec:
    primary_cache_dir: Path
    primary_output_dir: Path
    secondary_cache_dir: Path
    secondary_output_dir: Path
    secondary_corpus_dir: Path
    primary_config: Path
    secondary_config: Path
    state_dir: Path
    primary_argv: Tuple[str, ...]
    secondary_argv: Tuple[str, ...]
    primary_log_path: Path
    secondary_log_path: Path
    primary_effective: Dict[str, Any]
    secondary_effective: Dict[str, Any]


# ---------------------------------------------------------------------------
# Small pure/stdlib helpers


def _utc8_now() -> str:
    return _dt.datetime.now(UTC8).isoformat(timespec="seconds")


def _normalize_path(value: Any, *, base: Optional[Path] = None) -> Path:
    if value is None or not str(value).strip():
        raise LaunchConfigError("empty path value")
    expanded = os.path.expanduser(str(value))
    path = Path(expanded)
    if not path.is_absolute():
        path = (base if base is not None else Path.cwd()) / path
    return Path(os.path.realpath(os.path.abspath(str(path))))


def _paths_overlap(a: Path, b: Path) -> bool:
    if a == b:
        return True
    return a in b.parents or b in a.parents


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _unlink_quiet(path: Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _marker_identity(marker: Optional[Dict[str, Any]]) -> Optional[Tuple[Any, Any, Any]]:
    if not isinstance(marker, dict):
        return None
    return (marker.get("state"), marker.get("generation"), marker.get("step"))


def _int_field(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


# ---------------------------------------------------------------------------
# Linux /proc inspection (never signals anything here)


def _proc_stat(pid: int) -> Optional[ProcStat]:
    try:
        raw = (PROC_ROOT / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    left = raw.find("(")
    right = raw.rfind(")")
    if left < 0 or right <= left:
        return None
    comm = raw[left + 1:right]
    fields = raw[right + 2:].split()
    if len(fields) < 20:
        return None
    try:
        return ProcStat(
            pid=pid,
            comm=comm,
            state=fields[0],
            ppid=int(fields[1]),
            pgrp=int(fields[2]),
            session=int(fields[3]),
            starttime=int(fields[19]),
        )
    except ValueError:
        return None


def _proc_cmdline(pid: int) -> Tuple[str, ...]:
    try:
        raw = (PROC_ROOT / str(pid) / "cmdline").read_bytes()
    except OSError:
        return ()
    parts = raw.split(b"\0")
    while parts and parts[-1] == b"":
        parts.pop()
    return tuple(part.decode("utf-8", "replace") for part in parts)


def _proc_cwd(pid: int) -> Optional[Path]:
    try:
        return Path(os.readlink(str(PROC_ROOT / str(pid) / "cwd")))
    except OSError:
        return None


def _scan_stats() -> Dict[int, ProcStat]:
    stats: Dict[int, ProcStat] = {}
    try:
        entries = list(PROC_ROOT.iterdir())
    except OSError:
        return stats
    for entry in entries:
        if not entry.name.isdigit():
            continue
        stat = _proc_stat(int(entry.name))
        if stat is not None:
            stats[stat.pid] = stat
    return stats


def _descendant_pids(root_pid: int, stats: Optional[Dict[int, ProcStat]] = None) -> Set[int]:
    stats = stats if stats is not None else _scan_stats()
    children: Dict[int, List[int]] = {}
    for stat in stats.values():
        if stat.ppid > 0:
            children.setdefault(stat.ppid, []).append(stat.pid)
    result: Set[int] = set()
    stack = list(children.get(root_pid, ()))
    while stack:
        pid = stack.pop()
        if pid == root_pid or pid in result:
            continue
        result.add(pid)
        stack.extend(children.get(pid, ()))
    return result


def _identity_current(identity: ProcessIdentity) -> Optional[ProcStat]:
    stat = _proc_stat(identity.pid)
    if stat is None or stat.zombie or stat.starttime != identity.starttime:
        return None
    return stat


def _identity_alive(identity: ProcessIdentity) -> bool:
    return _identity_current(identity) is not None


def _signal_identity(identity: ProcessIdentity, sig: int) -> bool:
    """Signal only when PID starttime identity still matches."""
    stat = _identity_current(identity)
    if stat is None:
        return False
    try:
        os.kill(identity.pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


PTRACE_SEIZE = 0x4206
PTRACE_INTERRUPT = 0x4207
PTRACE_CONT = 7
PTRACE_DETACH = 17

_LIBC = None


def _libc():
    global _LIBC
    if _LIBC is None:
        import ctypes
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    return _LIBC


def _ptrace(request: int, pid: int, addr: int = 0, data: int = 0) -> int:
    """Raw ptrace syscall; returns 0 on success, errno on failure."""
    import ctypes
    libc = _libc()
    rc = libc.ptrace(request, pid, ctypes.c_void_p(addr), ctypes.c_void_p(data))
    if rc == -1:
        return ctypes.get_errno()
    return 0


def _ptrace_seize_freeze(identity: ProcessIdentity, timeout: float) -> Optional[str]:
    """Seize and ptrace-stop a process so external SIGCONT cannot resume it.

    A SIGSTOPped process resumes on SIGCONT no matter who sent it; screen and
    other session managers inject SIGCONT into their children.  A process held
    in ptrace-stop instead reports the SIGCONT to the tracer and stays stopped,
    which is the only freeze that survives inside a managed session.  Returns
    None on success or a failure description; the caller decides policy.
    """
    import errno as _errno
    stat = _identity_current(identity)
    if stat is None or stat.zombie:
        return "process already exited before ptrace seize"
    err = _ptrace(PTRACE_SEIZE, identity.pid)
    if err:
        if err in (_errno.EPERM, _errno.EACCES):
            return (
                f"ptrace seize denied (errno {err}); spec forbids SIGSTOP "
                "fallback — adoption must fail closed"
            )
        return f"ptrace seize failed errno {err}"
    try:
        stat = _identity_current(identity)
        if stat is None or stat.zombie:
            return "process exited after seize"
        err = _ptrace(PTRACE_INTERRUPT, identity.pid)
        if err:
            return f"ptrace interrupt failed errno {err}"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            stat = _proc_stat(identity.pid)
            if stat is None or stat.zombie or stat.starttime != identity.starttime:
                return "process exited while entering ptrace-stop"
            # ptrace interrupt stops surface as 't' (tracing stop)
            if stat.state in ("t", "T"):
                return None
            time.sleep(0.01)
        return "timed out waiting for ptrace-stop state"
    except Exception:
        # never leave a half-seized process behind on unexpected errors
        _ptrace(PTRACE_DETACH, identity.pid)
        raise


def _ptrace_release(identity: ProcessIdentity, sig: int = 0) -> bool:
    """Detach a seized process, optionally delivering a pending-style signal.

    Detaching from ptrace-stop resumes execution; callers that want the process
    running again pass sig=0, callers retiring it deliver SIGTERM/SIGKILL first
    or pass the signal number here."""
    if not _identity_alive(identity):
        return False
    err = _ptrace(PTRACE_DETACH, identity.pid, 0, sig)
    return err == 0 or not _identity_alive(identity)


def _argv_config_values(argv: Sequence[str]) -> List[str]:
    values: List[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in ("--config", "--stream-config"):
            if index + 1 < len(argv):
                values.append(argv[index + 1])
                index += 2
                continue
        for flag in ("--config=", "--stream-config="):
            if arg.startswith(flag):
                values.append(arg[len(flag):])
                break
        index += 1
    return values


def _resolve_argv_path(value: str, cwd: Optional[Path]) -> Optional[Path]:
    if not value:
        return None
    expanded = os.path.expanduser(value)
    path = Path(expanded)
    if not path.is_absolute():
        if cwd is None:
            return None
        path = cwd / path
    return Path(os.path.realpath(os.path.abspath(str(path))))


def _is_non_process_argv(argv: Sequence[str]) -> bool:
    if not argv:
        return True
    return Path(argv[0]).name in _NON_PROCESS_BASENAMES


def _find_profile_processes(
    config: Path,
    *,
    exclude_pids: Iterable[int] = (),
) -> List[ProfileProcess]:
    """Exact --config/--stream-config profile matches under /proc."""
    config_real = Path(os.path.realpath(os.path.abspath(str(config))))
    excluded = {int(pid) for pid in exclude_pids}
    excluded.add(os.getpid())
    result: List[ProfileProcess] = []
    for pid, stat in _scan_stats().items():
        if pid in excluded or stat.zombie:
            continue
        argv = _proc_cmdline(pid)
        if _is_non_process_argv(argv):
            continue
        cwd = _proc_cwd(pid)
        matched = False
        for value in _argv_config_values(argv):
            resolved = _resolve_argv_path(value, cwd)
            if resolved is not None and resolved == config_real:
                matched = True
                break
        if matched:
            result.append(
                ProfileProcess(
                    pid=pid,
                    starttime=stat.starttime,
                    ppid=stat.ppid,
                    state=stat.state,
                    argv=argv,
                )
            )
    return result


def _last_flag_value(argv: Sequence[str], flag: str) -> Optional[str]:
    value: Optional[str] = None
    index = 0
    prefix = flag + "="
    while index < len(argv):
        arg = argv[index]
        if arg == flag and index + 1 < len(argv):
            value = argv[index + 1]
            index += 2
            continue
        if arg.startswith(prefix):
            value = arg[len(prefix):]
        index += 1
    return value


# ---------------------------------------------------------------------------
# Checkpoint and pause-marker validation


def _validate_committed_checkpoint(output_dir: Path) -> CheckpointInfo:
    latest = output_dir / "latest_checkpoint"
    if not latest.exists():
        raise RuntimeError(f"missing latest_checkpoint: {latest}")
    latest_resolved = latest.resolve()
    if not latest_resolved.is_dir():
        raise RuntimeError(f"latest_checkpoint does not resolve to a directory: {latest}")
    manifest = latest_resolved / "manifest.json"
    committed = latest_resolved / "COMMITTED"
    if not committed.is_file():
        raise RuntimeError(f"latest checkpoint is not COMMITTED: {committed}")
    if not manifest.is_file():
        raise RuntimeError(f"latest checkpoint has no manifest.json: {manifest}")
    expected = committed.read_text(encoding="utf-8").strip()
    if not expected:
        raise RuntimeError(f"latest checkpoint COMMITTED hash is empty: {committed}")
    manifest_bytes = manifest.read_bytes()
    actual = hashlib.sha256(manifest_bytes).hexdigest()
    if expected != actual:
        raise RuntimeError("latest checkpoint COMMITTED hash mismatch")
    try:
        manifest_data = json.loads(manifest_bytes.decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"latest checkpoint manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest_data, dict):
        raise RuntimeError("latest checkpoint manifest must map paths to SHA-256 hashes")
    if "trainer_state.json" not in manifest_data:
        raise RuntimeError("latest checkpoint manifest lacks trainer_state.json")
    for relative, digest in manifest_data.items():
        rel_path = Path(str(relative))
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise RuntimeError(f"latest checkpoint manifest has unsafe path: {relative!r}")
        if not isinstance(digest, str) or not digest:
            raise RuntimeError(f"latest checkpoint manifest has invalid digest for {relative!r}")
        if not (latest_resolved / rel_path).is_file():
            raise RuntimeError(f"latest checkpoint missing manifest file: {relative}")
    state_path = latest_resolved / "trainer_state.json"
    state_bytes = state_path.read_bytes()
    if manifest_data["trainer_state.json"] != hashlib.sha256(state_bytes).hexdigest():
        raise RuntimeError("latest checkpoint trainer_state.json hash mismatch")
    try:
        _require_committed_checkpoint(output_dir)
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc
    try:
        state = json.loads(state_bytes.decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"latest checkpoint trainer_state.json is not valid JSON: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("latest checkpoint trainer_state.json must be an object")
    try:
        step = _int_field(state.get("step"), "trainer_state.step")
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    return CheckpointInfo(path=latest_resolved, step=step, committed_sha256=expected,
                          stream_state=state.get("stream_state"))


def _validate_primary_pause(
    output_dir: Path,
    *,
    require_changed: bool = False,
    initial_identity: Optional[Tuple[Any, Any, Any]] = None,
) -> Dict[str, Any]:
    marker = _read_json(output_dir / "paused_for_data.json")
    if marker is None or marker.get("state") != "paused_for_data":
        raise SupervisorError("primary did not publish a valid paused_for_data marker")
    try:
        generation = _int_field(marker.get("generation"), "paused_for_data.generation")
        step = _int_field(marker.get("step"), "paused_for_data.step")
    except ValueError as exc:
        raise SupervisorError(str(exc)) from exc
    if generation < 0:
        raise SupervisorError("paused_for_data.generation must be non-negative")
    if step < 0:
        raise SupervisorError("paused_for_data.step must be non-negative")
    try:
        checkpoint = _validate_committed_checkpoint(output_dir)
    except Exception as exc:
        raise SupervisorError(str(exc)) from exc
    if checkpoint.step != step:
        raise SupervisorError(
            f"paused_for_data step {step} does not match checkpoint "
            f"trainer_state step {checkpoint.step}"
        )
    stream_state = checkpoint.stream_state
    if (not isinstance(stream_state, dict)
            or stream_state.get("generation") != generation
            or stream_state.get("paused_for_data") is not True):
        raise SupervisorError("paused_for_data marker does not match checkpoint stream state")
    identity = _marker_identity(marker)
    if require_changed and initial_identity is not None and identity == initial_identity:
        raise SupervisorError("paused_for_data marker identity unchanged after primary exit")
    return marker


def _has_checkpoint_artifacts(output_dir: Path) -> bool:
    latest = output_dir / "latest_checkpoint"
    if os.path.lexists(latest) or os.path.exists(output_dir / "trainer_state.json"):
        return True
    checkpoints = output_dir / "checkpoints"
    try:
        return checkpoints.is_dir() and any(checkpoints.iterdir())
    except OSError:
        return True


# ---------------------------------------------------------------------------
# Launch configuration / YAML effective config


def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment error
        raise LaunchConfigError(f"PyYAML is required to inspect {path}: {exc}") from exc
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, Exception) as exc:
        raise LaunchConfigError(f"cannot read YAML config {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LaunchConfigError(f"YAML config {path} must be a mapping")
    return value


def _apply_set_override(cfg: Dict[str, Any], item: str, *, path: Path) -> None:
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise LaunchConfigError(f"--set expects KEY=VALUE in {path}, got {item!r}")
    try:
        import yaml
        value = yaml.safe_load(raw)
    except Exception:
        value = raw
    node: Any = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _get_dotted(cfg: Dict[str, Any], key: str) -> Any:
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _extract_config_paths(argv: Sequence[str]) -> Tuple[Optional[Path], Optional[Path]]:
    config_path: Optional[Path] = None
    stream_config_path: Optional[Path] = None
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in ("--config", "--stream-config"):
            if index + 1 >= len(argv):
                raise LaunchConfigError(f"{arg} requires a value in argv")
            value = argv[index + 1]
            resolved = _normalize_path(value)
            if arg == "--config":
                config_path = resolved
            else:
                stream_config_path = resolved
            index += 2
            continue
        for flag, is_stream in (("--config=", False), ("--stream-config=", True)):
            if arg.startswith(flag):
                resolved = _normalize_path(arg[len(flag):])
                if is_stream:
                    stream_config_path = resolved
                else:
                    config_path = resolved
                break
        index += 1
    return config_path, stream_config_path


def _load_effective_config(argv: Sequence[str]) -> Tuple[Dict[str, Any], Set[Path]]:
    config_path, stream_config_path = _extract_config_paths(argv)
    referenced: Set[Path] = set()
    base: Dict[str, Any] = {}
    if config_path is not None:
        referenced.add(config_path)
        base = _load_yaml(config_path)
    if stream_config_path is not None:
        referenced.add(stream_config_path)
        stream_doc = _load_yaml(stream_config_path)
        stream_section = stream_doc.get("stream", stream_doc)
        if not isinstance(stream_section, dict):
            raise LaunchConfigError(f"stream config {stream_config_path} has no mapping stream section")
        base = dict(base)
        base["stream"] = stream_section
    cfg = base
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--set":
            if index + 1 >= len(argv):
                raise LaunchConfigError("--set requires KEY=VALUE in argv")
            _apply_set_override(cfg, argv[index + 1], path=config_path or Path("<argv>"))
            index += 2
            continue
        if arg.startswith("--set="):
            _apply_set_override(cfg, arg[len("--set="):], path=config_path or Path("<argv>"))
        index += 1
    return cfg, referenced


def _require_string_path(raw: Dict[str, Any], key: str) -> Path:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise LaunchConfigError(f"launch config missing required path string {key!r}")
    return _normalize_path(value)


def _require_argv(raw: Dict[str, Any], key: str) -> Tuple[str, ...]:
    value = raw.get(key)
    if not isinstance(value, list) or not value:
        raise LaunchConfigError(f"launch config {key!r} must be a non-empty argv list")
    if not all(isinstance(item, str) for item in value):
        raise LaunchConfigError(f"launch config {key!r} must contain only strings")
    if not value[0]:
        raise LaunchConfigError(f"launch config {key!r} has an empty executable")
    return tuple(value)


def load_launch_spec(args: argparse.Namespace) -> LaunchSpec:
    launch_path = args.launch_config.expanduser()
    try:
        raw = json.loads(launch_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LaunchConfigError(f"cannot read launch config {launch_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise LaunchConfigError("launch config JSON must be an object")

    primary_argv = _require_argv(raw, "primary_argv")
    secondary_argv = _require_argv(raw, "secondary_argv")
    primary_cache_dir = _require_string_path(raw, "primary_cache_dir")
    primary_output_dir = _require_string_path(raw, "primary_output_dir")
    secondary_cache_dir = _require_string_path(raw, "secondary_cache_dir")
    secondary_output_dir = _require_string_path(raw, "secondary_output_dir")
    secondary_corpus_dir = _require_string_path(raw, "secondary_corpus_dir")
    primary_log_path = _require_string_path(raw, "primary_log_path")
    secondary_log_path = _require_string_path(raw, "secondary_log_path")
    primary_corpus_dir = (
        _require_string_path(raw, "primary_corpus_dir")
        if raw.get("primary_corpus_dir") is not None
        else None
    )

    cli_primary_cache = _normalize_path(args.primary_cache_dir)
    cli_primary_output = _normalize_path(args.primary_output_dir)
    cli_secondary_output = _normalize_path(args.secondary_output_dir)
    cli_state_dir = _normalize_path(args.state_dir)
    primary_config = _normalize_path(args.primary_config)
    secondary_config = _normalize_path(args.secondary_config)

    for cli_name, cli_value, json_name, json_value in (
        ("--primary-cache-dir", cli_primary_cache, "primary_cache_dir", primary_cache_dir),
        ("--primary-output-dir", cli_primary_output, "primary_output_dir", primary_output_dir),
        ("--secondary-output-dir", cli_secondary_output, "secondary_output_dir", secondary_output_dir),
    ):
        if cli_value != json_value:
            raise LaunchConfigError(
                f"{cli_name} {cli_value} does not match launch config {json_name} {json_value}"
            )
    if primary_log_path == secondary_log_path:
        raise LaunchConfigError("primary_log_path and secondary_log_path must be distinct")
    for config_path in (primary_config, secondary_config):
        if not config_path.is_file():
            raise LaunchConfigError(f"profile config does not exist: {config_path}")

    primary_effective, primary_referenced = _load_effective_config(primary_argv)
    secondary_effective, secondary_referenced = _load_effective_config(secondary_argv)
    if primary_config not in primary_referenced:
        raise LaunchConfigError(
            "--primary-config must match a --config/--stream-config value in primary_argv"
        )
    if secondary_config not in secondary_referenced:
        raise LaunchConfigError(
            "--secondary-config must match a --config/--stream-config value in secondary_argv"
        )

    def check_effective(cfg: Dict[str, Any], key: str, expected: Path, label: str) -> None:
        raw_value = _get_dotted(cfg, key)
        if raw_value is None or not str(raw_value).strip():
            return
        normalized = _normalize_path(raw_value)
        if normalized != expected:
            raise LaunchConfigError(
                f"{label} effective {key} {normalized} does not match {expected}"
            )

    check_effective(primary_effective, "trainer.output_dir", primary_output_dir, "primary")
    check_effective(primary_effective, "stream.cache_dir", primary_cache_dir, "primary")
    check_effective(secondary_effective, "trainer.output_dir", secondary_output_dir, "secondary")
    check_effective(secondary_effective, "stream.cache_dir", secondary_cache_dir, "secondary")

    desired_secondary_stop = _normalize_path(secondary_output_dir / "stop_requested.json")
    effective_stop = _get_dotted(secondary_effective, "trainer.stop_request_path")
    if effective_stop is not None and str(effective_stop).strip():
        if _normalize_path(effective_stop) != desired_secondary_stop:
            raise LaunchConfigError(
                f"secondary trainer.stop_request_path {effective_stop} must equal {desired_secondary_stop}"
            )

    primary_paths: Set[Path] = {primary_cache_dir, primary_output_dir}
    if primary_corpus_dir is not None:
        primary_paths.add(primary_corpus_dir)
    for key in ("stream.staging_dir",):
        value = _get_dotted(primary_effective, key)
        if value is not None and str(value).strip():
            primary_paths.add(_normalize_path(value))
    if not isinstance(primary_effective.get("stream"), dict):
        value = _get_dotted(primary_effective, "data.corpus_dir")
        if value is not None and str(value).strip():
            primary_paths.add(_normalize_path(value))

    secondary_paths: Set[Path] = {
        secondary_cache_dir,
        secondary_output_dir,
        secondary_corpus_dir,
    }
    for key in ("stream.staging_dir",):
        value = _get_dotted(secondary_effective, key)
        if value is not None and str(value).strip():
            secondary_paths.add(_normalize_path(value))
    value = _get_dotted(secondary_effective, "data.corpus_dir")
    if value is not None and str(value).strip():
        secondary_paths.add(_normalize_path(value))

    def check_set_nonoverlap(paths: Set[Path], label: str) -> None:
        ordered = sorted(paths)
        for index, first in enumerate(ordered):
            for second in ordered[index + 1:]:
                if _paths_overlap(first, second):
                    raise LaunchConfigError(
                        f"{label} paths overlap: {first} and {second}"
                    )

    check_set_nonoverlap(primary_paths, "primary")
    check_set_nonoverlap(secondary_paths, "secondary")
    for first in sorted(primary_paths):
        for second in sorted(secondary_paths):
            if _paths_overlap(first, second):
                raise LaunchConfigError(
                    f"primary/secondary paths overlap: {first} ({first}) and {second}"
                )
    all_paths = primary_paths | secondary_paths
    for path in sorted(all_paths):
        if _paths_overlap(cli_state_dir, path):
            raise LaunchConfigError(
                f"state dir {cli_state_dir} overlaps primary/secondary path {path}"
            )

    return LaunchSpec(
        primary_cache_dir=primary_cache_dir,
        primary_output_dir=primary_output_dir,
        secondary_cache_dir=secondary_cache_dir,
        secondary_output_dir=secondary_output_dir,
        secondary_corpus_dir=secondary_corpus_dir,
        primary_config=primary_config,
        secondary_config=secondary_config,
        state_dir=cli_state_dir,
        primary_argv=primary_argv,
        secondary_argv=secondary_argv,
        primary_log_path=primary_log_path,
        secondary_log_path=secondary_log_path,
        primary_effective=primary_effective,
        secondary_effective=secondary_effective,
    )


# ---------------------------------------------------------------------------
# Status and process tracking


class StatusWriter:
    def __init__(self, state_dir: Path) -> None:
        self.path = state_dir / "status.json"
        self.data: Dict[str, Any] = {
            "state": "starting",
            "updated_at": _utc8_now(),
            "scheduler_pid": os.getpid(),
            "legacy_supervisor_pid": None,
            "owned_launch_pid": None,
            "owned_role": None,
            "owned_launch_starttime": None,
            "last_primary_step": None,
            "last_secondary_step": None,
            "paused_generation": None,
            "paused_step": None,
            "error": None,
        }

    def update(self, **fields: Any) -> None:
        self.data.update(fields)
        self.data["updated_at"] = _utc8_now()
        self.data["scheduler_pid"] = os.getpid()
        _atomic_write_json(self.path, self.data)


class ProcessTracker:
    """Track an owned process tree by ancestry + starttime identities."""

    def __init__(
        self,
        proc: Optional[subprocess.Popen],
        root_identity: Optional[ProcessIdentity],
        profile_config: Path,
        *,
        preexisting: Optional[Set[Tuple[int, int]]] = None,
    ) -> None:
        self.proc = proc
        self.root_identity = root_identity
        self.root_pid = (
            root_identity.pid if root_identity is not None
            else (proc.pid if proc is not None else None)
        )
        self.profile_config = profile_config
        self.preexisting = set(preexisting or ())
        self.owned: Dict[int, int] = {}
        if root_identity is not None:
            self.owned[root_identity.pid] = root_identity.starttime

    def refresh(self) -> None:
        stats = _scan_stats()
        seeds: List[int] = []
        for pid, starttime in list(self.owned.items()):
            stat = stats.get(pid)
            if stat is not None and not stat.zombie and stat.starttime == starttime:
                seeds.append(pid)
        if self.root_pid is not None and self.root_pid not in seeds:
            stat = stats.get(self.root_pid)
            if (stat is not None and not stat.zombie
                    and (self.root_identity is None
                         or stat.starttime == self.root_identity.starttime)):
                seeds.append(self.root_pid)
        for seed in seeds:
            for pid in _descendant_pids(seed, stats):
                stat = stats.get(pid)
                if stat is not None and not stat.zombie:
                    self.owned[pid] = stat.starttime
        root_starttime = self.root_identity.starttime if self.root_identity is not None else None
        if root_starttime is not None:
            for proc in _find_profile_processes(self.profile_config):
                if (proc.pid, proc.starttime) in self.preexisting:
                    continue
                if proc.starttime >= root_starttime:
                    self.owned[proc.pid] = proc.starttime

    def alive(self) -> List[ProcessIdentity]:
        result: List[ProcessIdentity] = []
        for pid, starttime in list(self.owned.items()):
            identity = ProcessIdentity(pid, starttime)
            if _identity_alive(identity):
                result.append(identity)
        return result


@dataclass
class ProcessHandle:
    role: str
    tracker: ProcessTracker
    proc: Optional[subprocess.Popen]
    log_handle: Optional[Any]
    identity: Optional[ProcessIdentity]
    recovered: bool = False

    def poll(self) -> Optional[int]:
        if self.proc is not None:
            return self.proc.poll()
        if self.identity is not None and _identity_alive(self.identity):
            return None
        return 0

    def close_log(self) -> None:
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except OSError:
                pass
            self.log_handle = None


def _capture_identity(proc: subprocess.Popen, timeout: float = 2.0) -> Optional[ProcessIdentity]:
    deadline = time.monotonic() + timeout
    while True:
        stat = _proc_stat(proc.pid)
        if stat is not None:
            return ProcessIdentity(proc.pid, stat.starttime)
        if proc.poll() is not None:
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.005)


def _producer_fatal(status: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(status, dict):
        return None
    if status.get("fatal_error"):
        return str(status.get("fatal_error"))
    if status.get("state") in ("failed", "error"):
        return str(status.get("error") or status.get("state"))
    return None


def _producer_healthy(status: Optional[Dict[str, Any]], heartbeat_timeout: float) -> bool:
    if not isinstance(status, dict) or _producer_fatal(status) is not None:
        return False
    if status.get("finished"):
        return False
    heartbeat = status.get("heartbeat_at")
    if heartbeat is None:
        return False
    try:
        value = float(heartbeat)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(value):
        return False
    return (time.time() - value) < heartbeat_timeout


# ---------------------------------------------------------------------------
# Supervisor state machine


class PrioritySupervisor:
    def __init__(self, args: argparse.Namespace, spec: LaunchSpec) -> None:
        self.args = args
        self.spec = spec
        self.status = StatusWriter(spec.state_dir)
        self._shutdown_requested = False
        self._shutdown_signal: Optional[int] = None
        self.legacy_identity: Optional[ProcessIdentity] = None
        self.legacy_retired = False
        self.owned_handle: Optional[ProcessHandle] = None
        self.pending: Optional[Dict[str, Any]] = None
        self.pending_identity: Optional[Tuple[Any, Any, Any]] = None

    # -- signals / shutdown -------------------------------------------------

    def install_signal_handlers(self) -> Dict[int, Any]:
        previous: Dict[int, Any] = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                previous[sig] = signal.getsignal(sig)
                signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                continue
        return previous

    def restore_signal_handlers(self, previous: Dict[int, Any]) -> None:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self._shutdown_requested = True
        self._shutdown_signal = signum

    def _log(self, message: str) -> None:
        print(f"[priority_supervisor] {message}", flush=True)

    def _sleep_poll(
        self,
        seconds: Optional[float] = None,
        *,
        interruptible: bool = True,
    ) -> None:
        total = self.args.poll_seconds if seconds is None else seconds
        deadline = time.monotonic() + max(0.0, float(total))
        while True:
            if interruptible and self._shutdown_requested:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.25, remaining))

    def _sleep_short(self, seconds: float = 0.02) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.05, remaining))

    # -- status helpers -----------------------------------------------------

    def _status(self, **fields: Any) -> None:
        self.status.update(**fields)

    def _primary_profile_processes(self, *, exclude_pids: Iterable[int] = ()) -> List[ProfileProcess]:
        return _find_profile_processes(self.spec.primary_config, exclude_pids=exclude_pids)

    def _secondary_profile_processes(self) -> List[ProfileProcess]:
        return _find_profile_processes(self.spec.secondary_config)

    def _assert_no_secondary_workers(self) -> None:
        remaining = self._secondary_profile_processes()
        if remaining:
            pids = ", ".join(str(proc.pid) for proc in remaining)
            raise SupervisorError(f"secondary workers still present before primary launch: {pids}")

    def _secondary_workers(self, handle: ProcessHandle) -> List[Tuple[int, int]]:
        remaining: Set[Tuple[int, int]] = set()
        handle.tracker.refresh()
        for identity in handle.tracker.alive():
            remaining.add((identity.pid, identity.starttime))
        for proc in self._secondary_profile_processes():
            remaining.add((proc.pid, proc.starttime))
        return sorted(remaining)

    # -- adopted legacy supervisor -----------------------------------------

    def _adopt_state_path(self) -> Path:
        return self.spec.state_dir / "adopted_supervisor.json"

    def _record_adopted_state(self, identity: ProcessIdentity, **extra: Any) -> None:
        payload = {
            "pid": identity.pid,
            "starttime": identity.starttime,
            "updated_at": _utc8_now(),
        }
        payload.update(extra)
        _atomic_write_json(self._adopt_state_path(), payload)

    def _validate_legacy(self, pid: int) -> Tuple[ProcessIdentity, bool]:
        stat = _proc_stat(pid)
        if stat is None or stat.zombie:
            raise SupervisorError(f"adopt supervisor PID {pid} is not running")
        argv = _proc_cmdline(pid)
        if not argv:
            raise SupervisorError(f"adopt supervisor PID {pid} has no cmdline")
        if not any(Path(token).name == "growing_supervisor.py" for token in argv):
            raise SupervisorError(
                f"adopt supervisor PID {pid} cmdline does not contain growing_supervisor.py"
            )
        if _is_non_process_argv(argv):
            raise SupervisorError(f"adopt supervisor PID {pid} is not a supervisor process")
        cwd = _proc_cwd(pid)
        supervisor_argv: Sequence[str] = (
            argv[: argv.index("--")] if "--" in argv else argv
        )
        cache_value = _last_flag_value(supervisor_argv, "--cache-dir")
        output_value = _last_flag_value(supervisor_argv, "--output-dir")
        if cache_value is None or output_value is None:
            raise SupervisorError(
                f"adopt supervisor PID {pid} cmdline lacks --cache-dir/--output-dir"
            )
        legacy_cache = _normalize_path(cache_value, base=cwd)
        legacy_output = _normalize_path(output_value, base=cwd)
        if legacy_cache != self.spec.primary_cache_dir:
            raise SupervisorError(
                f"adopt supervisor PID {pid} cache {legacy_cache} != {self.spec.primary_cache_dir}"
            )
        if legacy_output != self.spec.primary_output_dir:
            raise SupervisorError(
                f"adopt supervisor PID {pid} output {legacy_output} != {self.spec.primary_output_dir}"
            )
        adopt_state = _read_json(self._adopt_state_path())
        if isinstance(adopt_state, dict) and adopt_state.get("pid") == pid:
            recorded = adopt_state.get("starttime")
            try:
                recorded_start = int(recorded) if recorded is not None else None
            except (TypeError, ValueError):
                recorded_start = None
            if recorded_start is not None and recorded_start != stat.starttime:
                raise SupervisorError(
                    f"stale adopted supervisor start time for PID {pid}: "
                    f"recorded {recorded_start}, current {stat.starttime}"
                )
        identity = ProcessIdentity(pid, stat.starttime)
        descendants = _descendant_pids(pid)
        profile = self._primary_profile_processes(exclude_pids={pid})
        for proc in profile:
            if proc.pid not in descendants:
                raise SupervisorError(
                    f"primary profile process {proc.pid} is not a descendant of adopted PID {pid}"
                )
        self._log(
            f"validated legacy supervisor pid={pid} starttime={stat.starttime} "
            f"cache={legacy_cache} output={legacy_output}"
        )
        return identity, bool(descendants) or bool(profile)

    def _freeze_legacy(self, identity: ProcessIdentity) -> bool:
        # Spec: freeze the legacy CPU parent with ptrace so screen's automatic
        # SIGCONT cannot revive it.  A SIGSTOPped process resumes on any
        # SIGCONT; a ptrace-stopped process reports the signal to the tracer
        # and stays stopped.  Permission failure is fatal — no SIGSTOP
        # fallback, no 5M startup.
        timeout = max(2.0, min(self.args.preempt_timeout_seconds, 10.0))
        failure = _ptrace_seize_freeze(identity, timeout)
        if failure is not None:
            stat = _proc_stat(identity.pid)
            if (
                stat is None
                or stat.zombie
                or stat.starttime != identity.starttime
            ):
                self._record_adopted_state(identity, stopped=False, retired=True, reason="exited")
                self._log(f"legacy supervisor pid={identity.pid} gone while freezing")
                return False
            # detach so a failed freeze never leaves the legacy in a worse
            # state than adoption found it
            _ptrace(PTRACE_DETACH, identity.pid)
            raise SupervisorError(
                f"could not ptrace-freeze legacy supervisor PID {identity.pid}: {failure}"
            )
        self.legacy_identity = identity
        self._record_adopted_state(identity, stopped=True, retired=False, cache_dir=str(self.spec.primary_cache_dir), output_dir=str(self.spec.primary_output_dir))
        self._status(legacy_supervisor_pid=identity.pid, state="adopted_waiting_primary")
        self._log(f"ptrace-froze legacy supervisor pid={identity.pid} starttime={identity.starttime}")
        return True

    def _restore_legacy_if_stopped(self) -> None:
        identity = self.legacy_identity
        if identity is None or self.legacy_retired:
            return
        if _identity_alive(identity):
            if _ptrace_release(identity, sig=0):
                self._log(f"restored legacy supervisor pid={identity.pid} via ptrace detach")
                self._record_adopted_state(identity, stopped=False, retired=False, restored=True)
            else:
                self._log(f"legacy supervisor pid={identity.pid} could not be continued")
        self.legacy_identity = None

    def _retire_legacy(self) -> None:
        identity = self.legacy_identity
        if identity is None:
            self.legacy_retired = True
            return
        self._status(state="retiring_legacy")
        if _identity_alive(identity):
            # Detach delivering SIGTERM: the ptrace-stop ends and the pending
            # termination is acted on immediately; no SIGCONT window exists in
            # which screen or another session manager could resume it first.
            if not _ptrace_release(identity, sig=int(signal.SIGTERM)):
                _signal_identity(identity, signal.SIGTERM)
            deadline = time.monotonic() + self.args.preempt_timeout_seconds
            while _identity_alive(identity) and time.monotonic() < deadline:
                time.sleep(0.02)
            if _identity_alive(identity):
                _signal_identity(identity, signal.SIGKILL)
                kill_deadline = time.monotonic() + max(2.0, self.args.poll_seconds * 4.0)
                while _identity_alive(identity) and time.monotonic() < kill_deadline:
                    time.sleep(0.02)
            if _identity_alive(identity):
                raise SupervisorError(
                    f"legacy supervisor PID {identity.pid} did not exit after SIGTERM"
                )
        self._record_adopted_state(identity, stopped=False, retired=True, retired_at=_utc8_now())
        self.legacy_identity = None
        self.legacy_retired = True
        self._status(legacy_supervisor_pid=identity.pid)

    def _legacy_wait_status(self, legacy_pid: int) -> Tuple[bool, Optional[str]]:
        stats = _scan_stats()
        descendants = _descendant_pids(legacy_pid, stats)
        for pid in descendants:
            stat = stats.get(pid)
            if stat is not None and not stat.zombie:
                return True, None
        for proc in self._primary_profile_processes(exclude_pids={legacy_pid}):
            if proc.pid not in descendants:
                return False, (
                    f"primary profile process {proc.pid} is not a descendant of "
                    f"adopted supervisor PID {legacy_pid}"
                )
            return True, None
        return False, None

    def _run_with_adoption(self, prev_status: Optional[Dict[str, Any]]) -> int:
        pid = int(self.args.adopt_supervisor_pid)
        identity, had_active_primary = self._validate_legacy(pid)
        initial_marker = _read_json(self.spec.primary_output_dir / "paused_for_data.json")
        if isinstance(initial_marker, dict) and initial_marker.get("state") == "paused_for_data":
            initial_identity = _marker_identity(initial_marker)
        else:
            initial_identity = None
        if prev_status is not None and not isinstance(prev_status, dict):
            prev_status = None
        self._status(state="adopting", legacy_supervisor_pid=pid, error=None)
        frozen = self._freeze_legacy(identity)
        if not frozen:
            identity = None
        self._status(state="adopted_waiting_primary", legacy_supervisor_pid=pid)
        deadline = time.monotonic() + self.args.supervisor_max_wait
        while True:
            if self._shutdown_requested:
                self._restore_legacy_if_stopped()
                self._status(state="stopped", error=None)
                return 0
            try:
                active, external = self._legacy_wait_status(pid)
            except Exception:
                self._restore_legacy_if_stopped()
                raise
            if external is not None:
                self._restore_legacy_if_stopped()
                raise SupervisorError(external)
            if self.legacy_identity is not None:
                stat = _proc_stat(self.legacy_identity.pid)
                if (
                    stat is not None
                    and not stat.zombie
                    and stat.starttime == self.legacy_identity.starttime
                    and stat.state not in ("T", "t")
                ):
                    # A frozen legacy that is running again was continued from
                    # outside (screen/session managers inject SIGCONT).  Two
                    # live supervisors would race the next trainer relaunch and
                    # contend for the same devices; hand control back and fail
                    # closed instead of freezing it a second time.
                    self._restore_legacy_if_stopped()
                    raise SupervisorError(
                        f"adopted legacy supervisor pid={pid} revived externally "
                        "while waiting for primary workers; aborting adoption"
                    )
            if not active:
                break
            if time.monotonic() >= deadline:
                self._restore_legacy_if_stopped()
                raise SupervisorError(
                    "timed out waiting for adopted primary workers to exit"
                )
            self._sleep_poll()
        try:
            pending = _validate_primary_pause(
                self.spec.primary_output_dir,
                require_changed=had_active_primary and initial_identity is not None,
                initial_identity=initial_identity,
            )
        except Exception:
            self._restore_legacy_if_stopped()
            raise
        self.pending = pending
        self.pending_identity = _marker_identity(pending)
        self._status(
            last_primary_step=int(pending["step"]),
            paused_generation=int(pending["generation"]),
            paused_step=int(pending["step"]),
        )
        if self._shutdown_requested:
            self._restore_legacy_if_stopped()
            self._status(state="stopped", error=None)
            return 0
        self._retire_legacy()
        if self._shutdown_requested:
            self._status(state="stopped", error=None)
            return 0
        self._status(state="waiting_data")
        return self._scheduling_loop()

    # -- startup without adoption / crash discovery -------------------------

    def _recover_owned_secondary(
        self,
        prev_status: Optional[Dict[str, Any]],
        procs: List[ProfileProcess],
    ) -> ProcessHandle:
        if not isinstance(prev_status, dict) or prev_status.get("owned_role") != "secondary":
            raise SupervisorError(
                "secondary profile is already running without an owned launch registry"
            )
        try:
            pid = int(prev_status.get("owned_launch_pid"))
            starttime = int(prev_status.get("owned_launch_starttime"))
        except (TypeError, ValueError) as exc:
            raise SupervisorError("status owned launch registry lacks valid PID/starttime") from exc
        matches = [proc for proc in procs if proc.pid == pid and proc.starttime == starttime]
        if len(matches) != 1:
            raise SupervisorError(
                f"secondary profile occupied by PID {[p.pid for p in procs]} without matching "
                f"owned registry pid={pid} starttime={starttime}"
            )
        for proc in procs:
            if proc.pid != pid and proc.starttime < starttime:
                raise SupervisorError(
                    f"secondary profile occupied by unrelated process PID {proc.pid}"
                )
        identity = ProcessIdentity(pid, starttime)
        tracker = ProcessTracker(None, identity, self.spec.secondary_config)
        tracker.refresh()
        self._log(
            f"recovering owned secondary pid={pid} starttime={starttime} from status registry"
        )
        return ProcessHandle("secondary", tracker, None, None, identity, recovered=True)

    def _monitor_discovered_primary(self) -> Optional[Dict[str, Any]]:
        initial_marker = _read_json(self.spec.primary_output_dir / "paused_for_data.json")
        if isinstance(initial_marker, dict) and initial_marker.get("state") == "paused_for_data":
            initial_identity = _marker_identity(initial_marker)
        else:
            initial_identity = None
        current = self._primary_profile_processes()
        if current:
            first = current[0]
            self._status(
                state="running_primary",
                owned_launch_pid=first.pid,
                owned_role="primary",
                owned_launch_starttime=first.starttime,
                error=None,
            )
            self._log(
                f"discovered active primary profile pids={[p.pid for p in current]}; monitoring"
            )
        deadline = time.monotonic() + self.args.supervisor_max_wait
        while True:
            remaining = self._primary_profile_processes()
            if not remaining:
                break
            if not self._shutdown_requested and time.monotonic() >= deadline:
                raise SupervisorError("timed out waiting for discovered primary to exit")
            if self._shutdown_requested:
                # Stop request while observing a primary run: never signal it;
                # wait for its clean pause and exit afterwards.
                self._sleep_short(0.05)
            else:
                self._sleep_poll(interruptible=True)
        if self._shutdown_requested:
            pending = _validate_primary_pause(
                self.spec.primary_output_dir,
                require_changed=initial_identity is not None,
                initial_identity=initial_identity,
            )
            self._status(
                last_primary_step=int(pending["step"]),
                paused_generation=int(pending["generation"]),
                paused_step=int(pending["step"]),
                owned_launch_pid=None,
                owned_role=None,
                owned_launch_starttime=None,
                state="stopped",
                error=None,
            )
            return None
        pending = _validate_primary_pause(
            self.spec.primary_output_dir,
            require_changed=initial_identity is not None,
            initial_identity=initial_identity,
        )
        self._status(
            state="waiting_data",
            last_primary_step=int(pending["step"]),
            paused_generation=int(pending["generation"]),
            paused_step=int(pending["step"]),
            owned_launch_pid=None,
            owned_role=None,
            owned_launch_starttime=None,
        )
        return pending

    def _run_without_adoption(self, prev_status: Optional[Dict[str, Any]]) -> int:
        primary_procs = self._primary_profile_processes()
        secondary_procs = self._secondary_profile_processes()
        if primary_procs and secondary_procs:
            raise SupervisorError(
                "both primary and secondary exact profiles are active; refusing to run both"
            )
        if secondary_procs:
            handle = self._recover_owned_secondary(prev_status, secondary_procs)
            self.owned_handle = handle
            pending = _validate_primary_pause(
                self.spec.primary_output_dir, require_changed=False, initial_identity=None
            )
            self.pending = pending
            self.pending_identity = _marker_identity(pending)
            step = self._read_secondary_step()
            self._status(
                state="running_secondary",
                owned_launch_pid=handle.identity.pid if handle.identity else None,
                owned_role="secondary",
                owned_launch_starttime=handle.identity.starttime if handle.identity else None,
                last_primary_step=int(pending["step"]),
                last_secondary_step=step,
                paused_generation=int(pending["generation"]),
                paused_step=int(pending["step"]),
                error=None,
            )
            return self._scheduling_loop(initial_secondary=handle)
        if primary_procs:
            pending = self._monitor_discovered_primary()
            if pending is None or self._shutdown_requested:
                return 0
            self.pending = pending
            self.pending_identity = _marker_identity(pending)
            self._status(
                state="waiting_data",
                last_primary_step=int(pending["step"]),
                paused_generation=int(pending["generation"]),
                paused_step=int(pending["step"]),
                error=None,
            )
            return self._scheduling_loop()
        marker = _read_json(self.spec.primary_output_dir / "paused_for_data.json")
        artifacts = _has_checkpoint_artifacts(self.spec.primary_output_dir)
        if marker is not None or artifacts:
            pending = _validate_primary_pause(
                self.spec.primary_output_dir, require_changed=False, initial_identity=None
            )
            self.pending = pending
            self.pending_identity = _marker_identity(pending)
            self._status(
                state="waiting_data",
                last_primary_step=int(pending["step"]),
                paused_generation=int(pending["generation"]),
                paused_step=int(pending["step"]),
                error=None,
            )
            if self._shutdown_requested:
                self._status(state="stopped", error=None)
                return 0
            return self._scheduling_loop()
        # Fresh primary (no marker/checkpoint yet): launch it once; a later
        # exit without a valid clean pause fails closed.
        pending = self._launch_and_wait_primary(
            resume=False, previous_identity=None, generation=None
        )
        self.pending = pending
        self.pending_identity = _marker_identity(pending)
        if self._shutdown_requested:
            self._status(state="stopped", error=None)
            return 0
        self._status(state="waiting_data")
        return self._scheduling_loop()

    # -- primary launch / wait ---------------------------------------------

    def _launch_and_wait_primary(
        self,
        *,
        resume: bool,
        previous_identity: Optional[Tuple[Any, Any, Any]],
        generation: Optional[int],
    ) -> Dict[str, Any]:
        if self._shutdown_requested:
            raise ShutdownRequested()
        active_primary = self._primary_profile_processes()
        if active_primary:
            pids = ", ".join(str(proc.pid) for proc in active_primary)
            raise SupervisorError(f"primary profile already active before launch: {pids}")
        self._assert_no_secondary_workers()
        argv = list(self.spec.primary_argv)
        if resume:
            argv += ["--set", "trainer.resume=true"]
        self.spec.primary_output_dir.mkdir(parents=True, exist_ok=True)
        self.spec.primary_log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(self.spec.primary_log_path, "ab", buffering=0)
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                close_fds=True,
            )
        except OSError as exc:
            log_handle.close()
            raise SupervisorError(f"primary launch failed: {exc}") from exc
        identity = _capture_identity(proc)
        tracker = ProcessTracker(proc, identity, self.spec.primary_config)
        handle = ProcessHandle("primary", tracker, proc, log_handle, identity)
        self.owned_handle = handle
        self._status(
            state="running_primary",
            owned_launch_pid=proc.pid,
            owned_role="primary",
            owned_launch_starttime=identity.starttime if identity is not None else None,
            error=None,
        )
        self._log(
            f"launched primary pid={proc.pid} resume={resume} "
            f"generation={generation} argv0={argv[0]}"
        )
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            tracker.refresh()
            self._sleep_poll(interruptible=False)
        # Root exited. Wait for every owned descendant and exact-profile worker
        # to be gone; never launch another job while they remain.
        deadline = time.monotonic() + self.args.supervisor_max_wait
        while True:
            tracker.refresh()
            alive = tracker.alive()
            profile = self._primary_profile_processes()
            if not alive and not profile:
                break
            if not self._shutdown_requested and time.monotonic() >= deadline:
                raise SupervisorError(
                    "primary process exited but descendants/workers remain: "
                    f"owned={[i.pid for i in alive]} profile={[p.pid for p in profile]}"
                )
            self._sleep_poll(0.02 if self._shutdown_requested else None, interruptible=False)
        rc = proc.returncode
        handle.close_log()
        self.owned_handle = None
        self._status(owned_launch_pid=None, owned_role=None, owned_launch_starttime=None)
        if rc != 0:
            raise SupervisorError(f"primary exited with code {rc}; fail closed")
        pending = _validate_primary_pause(
            self.spec.primary_output_dir,
            require_changed=resume,
            initial_identity=previous_identity,
        )
        self._status(
            last_primary_step=int(pending["step"]),
            paused_generation=int(pending["generation"]),
            paused_step=int(pending["step"]),
        )
        self._log(
            f"primary clean pause generation={pending['generation']} step={pending['step']}"
        )
        return pending

    # -- secondary launch / preemption -------------------------------------

    def _read_secondary_step(self) -> Optional[int]:
        try:
            checkpoint = _validate_committed_checkpoint(self.spec.secondary_output_dir)
            return checkpoint.step
        except Exception:
            return None

    def _record_secondary_outputs(self) -> None:
        step: Optional[int] = None
        ack = _read_json(self.spec.secondary_output_dir / "preempted.json")
        if isinstance(ack, dict):
            raw_step = ack.get("step")
            if isinstance(raw_step, int) and not isinstance(raw_step, bool):
                step = raw_step
        if step is None:
            step = self._read_secondary_step()
        if step is not None:
            self._status(last_secondary_step=step)

    def _launch_secondary(self) -> ProcessHandle:
        if self._shutdown_requested:
            raise ShutdownRequested()
        if self._primary_profile_processes():
            raise SupervisorError("primary profile is active; refusing to launch secondary")
        occupied = self._secondary_profile_processes()
        if occupied:
            pids = ", ".join(str(proc.pid) for proc in occupied)
            raise SecondaryUnavailable(f"secondary profile occupied by pids={pids}")
        if not self.spec.secondary_corpus_dir.is_dir():
            raise SecondaryUnavailable(
                f"secondary corpus dir missing: {self.spec.secondary_corpus_dir}"
            )
        if not self.spec.secondary_cache_dir.is_dir():
            raise SecondaryUnavailable(
                f"secondary cache dir missing: {self.spec.secondary_cache_dir}"
            )

        resume = False
        initial_step: Optional[int] = None
        if _has_checkpoint_artifacts(self.spec.secondary_output_dir):
            try:
                checkpoint = _validate_committed_checkpoint(self.spec.secondary_output_dir)
            except Exception as exc:
                raise SecondaryUnavailable(f"secondary checkpoint invalid: {exc}") from exc
            resume = True
            initial_step = checkpoint.step
        else:
            initial_step = self._read_secondary_step()

        # Ensure no running workers before clearing stale control files.
        if self._secondary_profile_processes():
            raise SecondaryUnavailable("secondary workers appeared before fresh launch")
        stop_request = self.spec.secondary_output_dir / "stop_requested.json"
        preempted = self.spec.secondary_output_dir / "preempted.json"
        _unlink_quiet(stop_request)
        _unlink_quiet(preempted)

        argv = list(self.spec.secondary_argv)
        effective_stop = _get_dotted(self.spec.secondary_effective, "trainer.stop_request_path")
        if effective_stop is None or not str(effective_stop).strip():
            argv += ["--set", f"trainer.stop_request_path={_normalize_path(stop_request)}"]
        if resume:
            argv += ["--set", "trainer.resume=true"]

        self.spec.secondary_output_dir.mkdir(parents=True, exist_ok=True)
        self.spec.secondary_log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(self.spec.secondary_log_path, "ab", buffering=0)
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=log_handle,
                close_fds=True,
            )
        except OSError as exc:
            log_handle.close()
            raise SecondaryUnavailable(f"secondary launch failed: {exc}") from exc
        identity = _capture_identity(proc)
        tracker = ProcessTracker(proc, identity, self.spec.secondary_config)
        handle = ProcessHandle("secondary", tracker, proc, log_handle, identity)
        self.owned_handle = handle
        self._status(
            state="running_secondary",
            owned_launch_pid=proc.pid,
            owned_role="secondary",
            owned_launch_starttime=identity.starttime if identity is not None else None,
            last_secondary_step=initial_step if initial_step is not None else self.status.data.get("last_secondary_step"),
            error=None,
        )
        self._log(f"launched secondary pid={proc.pid} resume={resume} argv0={argv[0]}")
        return handle

    def _finish_secondary_exit(self, handle: ProcessHandle, *, forced: bool = False) -> None:
        rc = handle.poll()
        try:
            self._record_secondary_outputs()
        except Exception:
            pass
        handle.close_log()
        self.owned_handle = None
        self._status(
            state="waiting_data",
            owned_launch_pid=None,
            owned_role=None,
            owned_launch_starttime=None,
        )
        if forced:
            self._log("secondary tree terminated after stop timeout")
        elif rc not in (0, None):
            message = f"secondary exited with code {rc}; disabled until next primary pause"
            self._log(message)
            self._status(error=message)
        else:
            self._log("secondary exited without an active stop request")

    def _terminate_secondary_tree(self, handle: ProcessHandle) -> None:
        root_identity = handle.tracker.root_identity
        if root_identity is not None:
            _signal_identity(root_identity, signal.SIGSTOP)
        handle.tracker.refresh()
        root_identity = handle.tracker.root_identity
        targets = handle.tracker.alive()
        for identity in targets:
            if root_identity is not None and identity == root_identity:
                _signal_identity(identity, signal.SIGTERM)
                _signal_identity(identity, signal.SIGCONT)
            else:
                _signal_identity(identity, signal.SIGTERM)
        grace = min(2.0, max(0.05, self.args.poll_seconds))
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            handle.tracker.refresh()
            if handle.poll() is not None and not handle.tracker.alive():
                return
            time.sleep(0.02)
        kill_deadline = time.monotonic() + max(2.0, self.args.poll_seconds * 4.0)
        while True:
            handle.tracker.refresh()
            alive = handle.tracker.alive()
            if handle.poll() is not None and not alive:
                return
            for identity in alive:
                _signal_identity(identity, signal.SIGKILL)
            if time.monotonic() >= kill_deadline:
                break
            time.sleep(0.02)
        handle.tracker.refresh()
        if handle.poll() is None or handle.tracker.alive():
            remaining = [identity.pid for identity in handle.tracker.alive()]
            raise SupervisorError(
                f"failed to terminate owned secondary process tree; remaining={remaining}"
            )

    def _stop_secondary_and_wait(
        self,
        handle: ProcessHandle,
        *,
        reason: str,
        primary_generation: Optional[int] = None,
        paused_generation: Optional[int] = None,
    ) -> None:
        request_path = self.spec.secondary_output_dir / "stop_requested.json"
        payload: Dict[str, Any] = {
            "state": "preempt_requested",
            "reason": reason,
            "requested_at": _utc8_now(),
        }
        if primary_generation is not None:
            payload["primary_generation"] = int(primary_generation)
        if paused_generation is not None:
            payload["paused_generation"] = int(paused_generation)
        _atomic_write_json(request_path, payload)
        self._status(
            state="preempting_5m",
            owned_launch_pid=handle.identity.pid if handle.identity else (handle.proc.pid if handle.proc else self.status.data.get("owned_launch_pid")),
            owned_role="secondary",
            owned_launch_starttime=handle.identity.starttime if handle.identity else self.status.data.get("owned_launch_starttime"),
            error=None,
        )
        self._log(
            f"requested secondary stop reason={reason} primary_generation={primary_generation}"
        )
        deadline = time.monotonic() + self.args.preempt_timeout_seconds
        timed_out = False
        while True:
            rc = handle.poll()
            workers = self._secondary_workers(handle)
            if rc is not None and not workers:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                self._status(state="terminating_5m")
                self._log(
                    f"secondary stop timed out after {self.args.preempt_timeout_seconds:g}s; "
                    "terminating owned tree"
                )
                self._terminate_secondary_tree(handle)
                break
            self._sleep_poll(min(self.args.poll_seconds, 1.0), interruptible=False)
        _unlink_quiet(request_path)
        self._record_secondary_outputs()
        handle.close_log()
        self.owned_handle = None
        self._status(
            owned_launch_pid=None,
            owned_role=None,
            owned_launch_starttime=None,
        )
        ack = _read_json(self.spec.secondary_output_dir / "preempted.json")
        if isinstance(ack, dict):
            self._log(
                f"secondary acknowledged preemption step={ack.get('step')} "
                f"timed_out={timed_out}"
            )
        break_phase = "terminated" if timed_out else "stopped"
        self._log(f"secondary {break_phase} reason={reason}")

    # -- shutdown / failure cleanup ----------------------------------------

    def _stop_owned_for_shutdown(self) -> None:
        handle = self.owned_handle
        if handle is None:
            return
        if handle.role == "secondary":
            try:
                self._stop_secondary_and_wait(handle, reason="scheduler_shutdown")
            except Exception as exc:
                self._log(f"shutdown secondary cleanup failed: {exc}")
                self._terminate_secondary_tree(handle)
                handle.close_log()
                self.owned_handle = None
        else:
            # Shutdown while a primary is running is handled inside
            # _launch_and_wait_primary: wait for clean pause, never kill it.
            pass

    def _cleanup_secondary_on_failure(self) -> None:
        handle = self.owned_handle
        if handle is not None and handle.role == "secondary":
            try:
                self._stop_secondary_and_wait(handle, reason="scheduler_failure")
            except Exception as exc:
                self._log(f"failure secondary cleanup failed: {exc}")
                try:
                    self._terminate_secondary_tree(handle)
                except Exception:
                    pass
                handle.close_log()
                self.owned_handle = None

    # -- wait / priority scheduling loop -----------------------------------

    def _scheduling_loop(
        self,
        initial_secondary: Optional[ProcessHandle] = None,
    ) -> int:
        if self.pending is None:
            raise SupervisorError("scheduling loop entered without a paused primary marker")
        pending = self.pending
        paused_generation = int(pending["generation"])
        wait_started = time.monotonic()
        deadline = wait_started + self.args.supervisor_max_wait
        progress_at = wait_started
        progress: Optional[Tuple[Any, Any, Any]] = None
        last_notice = wait_started
        secondary_attempted = False
        secondary_disabled = False
        secondary_handle: Optional[ProcessHandle] = initial_secondary
        secondary_root_exit_at: Optional[float] = None
        if secondary_handle is not None:
            self.owned_handle = secondary_handle

        while True:
            if self._shutdown_requested:
                if secondary_handle is not None:
                    self._stop_owned_for_shutdown()
                    secondary_handle = None
                self._status(
                    state="stopped",
                    error=None,
                    owned_launch_pid=None,
                    owned_role=None,
                    owned_launch_starttime=None,
                )
                return 0

            now = time.monotonic()
            next_generation = _next_complete_generation(
                self.spec.primary_cache_dir, paused_generation
            )
            if next_generation is not None:
                if secondary_handle is not None:
                    self._stop_secondary_and_wait(
                        secondary_handle,
                        reason="primary_generation_complete",
                        primary_generation=int(next_generation),
                        paused_generation=paused_generation,
                    )
                    secondary_handle = None
                    secondary_root_exit_at = None
                    if self._shutdown_requested:
                        self._status(
                            state="stopped",
                            error=None,
                            owned_launch_pid=None,
                            owned_role=None,
                            owned_launch_starttime=None,
                        )
                        return 0
                self._assert_no_secondary_workers()
                pending = self._launch_and_wait_primary(
                    resume=True,
                    previous_identity=self.pending_identity,
                    generation=int(next_generation),
                )
                self.pending = pending
                self.pending_identity = _marker_identity(pending)
                self._status(state="waiting_data", error=None)
                if self._shutdown_requested:
                    self._status(
                        state="stopped",
                        error=None,
                        owned_launch_pid=None,
                        owned_role=None,
                        owned_launch_starttime=None,
                    )
                    return 0
                paused_generation = int(pending["generation"])
                wait_started = time.monotonic()
                deadline = wait_started + self.args.supervisor_max_wait
                progress_at = wait_started
                progress = None
                last_notice = wait_started
                secondary_attempted = False
                secondary_disabled = False
                secondary_root_exit_at = None
                continue

            producer_status = _producer_status(self.spec.primary_cache_dir)
            now = time.monotonic()
            fatal = _producer_fatal(producer_status)
            if fatal is not None:
                self._cleanup_secondary_on_failure()
                raise SupervisorError(f"producer failed: {fatal}")
            if isinstance(producer_status, dict) and producer_status.get("finished"):
                if secondary_handle is not None:
                    self._stop_secondary_and_wait(
                        secondary_handle, reason="producer_finished"
                    )
                    secondary_handle = None
                    self.owned_handle = None
                self._status(
                    state="stopped",
                    error=None,
                    owned_launch_pid=None,
                    owned_role=None,
                    owned_launch_starttime=None,
                )
                return 0

            healthy = _producer_healthy(producer_status, self.args.heartbeat_timeout)
            if isinstance(producer_status, dict):
                marker_tuple = (
                    producer_status.get("generation"),
                    producer_status.get("last_progress_at"),
                    producer_status.get("bytes_downloaded"),
                )
                if marker_tuple != progress:
                    progress = marker_tuple
                    progress_at = now
                if healthy and now - progress_at >= self.args.no_progress_timeout:
                    self._cleanup_secondary_on_failure()
                    raise SupervisorError(
                        f"producer alive but no progress for {self.args.no_progress_timeout:g}s"
                    )
            if not healthy and now - last_notice >= self.args.heartbeat_timeout:
                self._log(
                    "producer heartbeat missing/stale; waiting for producer recovery"
                )
                last_notice = now
            if now >= deadline:
                self._cleanup_secondary_on_failure()
                raise SupervisorError(
                    f"supervisor maximum wait exceeded after generation {paused_generation}"
                )

            if secondary_handle is not None:
                rc = secondary_handle.poll()
                workers = self._secondary_workers(secondary_handle)
                if rc is not None and not workers:
                    self._finish_secondary_exit(secondary_handle)
                    secondary_handle = None
                    secondary_root_exit_at = None
                    secondary_attempted = True
                elif rc is not None and workers:
                    if secondary_root_exit_at is None:
                        secondary_root_exit_at = now
                    elif now - secondary_root_exit_at >= self.args.preempt_timeout_seconds:
                        self._status(state="terminating_5m")
                        self._log("secondary root exited with leftover workers; terminating tree")
                        self._terminate_secondary_tree(secondary_handle)
                        self._finish_secondary_exit(secondary_handle, forced=True)
                        secondary_handle = None
                        secondary_root_exit_at = None
                        secondary_attempted = True
                else:
                    secondary_root_exit_at = None
            else:
                if not secondary_attempted and not secondary_disabled and healthy:
                    if self._primary_profile_processes():
                        raise SupervisorError(
                            "primary profile became active while primary is paused"
                        )
                    occupied = self._secondary_profile_processes()
                    if occupied:
                        pids = ", ".join(str(proc.pid) for proc in occupied)
                        secondary_disabled = True
                        message = f"secondary profile occupied by pids={pids}"
                        self._log(message)
                        self._status(state="waiting_data", error=message)
                    else:
                        try:
                            handle = self._launch_secondary()
                        except SecondaryUnavailable as exc:
                            secondary_disabled = True
                            self._log(f"secondary unavailable for this pause: {exc}")
                            self._status(state="waiting_data", error=str(exc))
                        except Exception as exc:
                            secondary_disabled = True
                            self._log(f"secondary launch failed for this pause: {exc}")
                            self._status(state="waiting_data", error=str(exc))
                        else:
                            secondary_handle = handle
                            secondary_root_exit_at = None
            self._sleep_poll()

    # -- process scan / cleanup entry points -------------------------------

    def _terminate_handle(self, handle: ProcessHandle) -> None:
        if handle.role == "secondary":
            self._terminate_secondary_tree(handle)
        else:
            # Primary is never killed by signal; this path is not used.
            handle.close_log()

    # -- run / fail cleanup -------------------------------------------------

    def run(self, prev_status: Optional[Dict[str, Any]]) -> int:
        try:
            if self.args.adopt_supervisor_pid is not None:
                return self._run_with_adoption(prev_status)
            return self._run_without_adoption(prev_status)
        except ShutdownRequested:
            self._stop_owned_for_shutdown()
            self._status(
                state="stopped",
                error=None,
                owned_launch_pid=None,
                owned_role=None,
                owned_launch_starttime=None,
            )
            return 0
        except SupervisorError as exc:
            self._fail(str(exc))
            return 2
        except Exception as exc:
            self._fail(f"{type(exc).__name__}: {exc}")
            return 2

    def _fail(self, message: str) -> None:
        self._log(f"error: {message}")
        self._cleanup_secondary_on_failure()
        if self.legacy_identity is not None and not self.legacy_retired:
            try:
                self._restore_legacy_if_stopped()
            except Exception as exc:  # pragma: no cover - defensive logging
                self._log(f"failed to restore legacy supervisor: {exc}")
        if self.owned_handle is not None and self.owned_handle.role == "secondary":
            try:
                self._cleanup_secondary_on_failure()
            except Exception:
                pass
        self._status(
            state="failed",
            error=message,
            owned_launch_pid=None,
            owned_role=None,
            owned_launch_starttime=None,
        )


# ---------------------------------------------------------------------------
# CLI


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-cache-dir", type=Path, required=True)
    parser.add_argument("--primary-output-dir", type=Path, required=True)
    parser.add_argument("--primary-config", type=Path, required=True)
    parser.add_argument("--secondary-output-dir", type=Path, required=True)
    parser.add_argument("--secondary-config", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--launch-config", type=Path, required=True)
    parser.add_argument("--adopt-supervisor-pid", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--preempt-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--heartbeat-timeout", type=float, default=120.0)
    parser.add_argument("--no-progress-timeout", type=float, default=604800.0)
    parser.add_argument("--supervisor-max-wait", type=float, default=604800.0)
    args = parser.parse_args(argv)
    for name in (
        "poll_seconds",
        "preempt_timeout_seconds",
        "heartbeat_timeout",
        "no_progress_timeout",
        "supervisor_max_wait",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.adopt_supervisor_pid is not None and args.adopt_supervisor_pid <= 0:
        parser.error("--adopt-supervisor-pid must be a positive integer")
    return args


def _acquire_lock(state_dir: Path) -> Any:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "scheduler.lock"
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            raise SupervisorError(
                f"another priority supervisor holds the exclusive lock {lock_path}"
            ) from exc
        raise
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    os.fsync(fd)
    return fd


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        spec = load_launch_spec(args)
        lock_fd = _acquire_lock(spec.state_dir)
    except SupervisorError as exc:
        print(f"[priority_supervisor] error: {exc}", file=sys.stderr, flush=True)
        return 2
    prev_status = _read_json(spec.state_dir / "status.json")
    supervisor = PrioritySupervisor(args, spec)
    previous_handlers = supervisor.install_signal_handlers()
    try:
        return supervisor.run(prev_status)
    except KeyboardInterrupt:
        supervisor._shutdown_requested = True
        try:
            return supervisor.run(prev_status)
        except Exception:
            return 0
    finally:
        supervisor.restore_signal_handlers(previous_handlers)
        try:
            os.close(lock_fd)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
