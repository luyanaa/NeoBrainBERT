"""Linux integration tests for the 29M priority / isolated 5M supervisor.

These tests spawn tiny fake trainer subprocesses, tiny temporary SQLite cache
metadata and committed fake checkpoints.  They require Linux /proc, POSIX
signals and flock; they do not touch GPUs or real training data.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not Path("/proc").is_dir(),
    reason="priority supervisor requires Linux /proc, POSIX signals and flock",
)

SUPERVISOR = Path(__file__).resolve().parents[1] / "scripts" / "rcist" / "priority_supervisor.py"

FAKE_WORKER = r'''#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def arg(flag, default=None):
    if flag in sys.argv:
        index = sys.argv.index(flag)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return default


def has(flag):
    return flag in sys.argv


def emit(role, event, **extra):
    events = arg("--events")
    record = {
        "ts": time.time(),
        "role": role,
        "event": event,
        "pid": os.getpid(),
        "argv": sys.argv[1:],
    }
    record.update(extra)
    if events:
        with open(events, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    print(f"[{role}] {event} pid={os.getpid()}", flush=True)


def write_checkpoint(output_dir, step, *, state_step=None, corrupt=False):
    out = Path(output_dir)
    ckpt = out / "checkpoints" / f"checkpoint_{int(step):08d}_fake"
    if ckpt.exists():
        shutil.rmtree(ckpt)
    ckpt.mkdir(parents=True)
    state = {"step": int(state_step if state_step is not None else step),
             "stream_state": {"generation": int(arg("--generation", "0")),
                              "paused_for_data": True}}
    state_bytes = json.dumps(state, sort_keys=True).encode("utf-8")
    (ckpt / "trainer_state.json").write_bytes(state_bytes)
    manifest_bytes = json.dumps(
        {"trainer_state.json": hashlib.sha256(state_bytes).hexdigest()},
        sort_keys=True,
    ).encode("utf-8")
    (ckpt / "manifest.json").write_bytes(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if corrupt:
        digest = "0" * 64
    (ckpt / "COMMITTED").write_text(digest, encoding="utf-8")
    latest = out / "latest_checkpoint"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    tmp = out / ".latest_checkpoint.new"
    if os.path.lexists(tmp):
        os.unlink(tmp)
    tmp.symlink_to(Path("checkpoints") / ckpt.name)
    os.replace(tmp, latest)


def write_marker(output_dir, generation, step):
    path = Path(output_dir) / "paused_for_data.json"
    tmp = path.with_name(".paused_for_data.json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "state": "paused_for_data",
                "generation": int(generation),
                "step": int(step),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def wait_file(path):
    while not Path(path).exists():
        time.sleep(0.005)


def scan_forbidden():
    forbid = arg("--forbid-config")
    violation = arg("--violation")
    if not forbid or not violation:
        return
    target = str(Path(forbid).resolve())
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            argv = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
        except OSError:
            continue
        try:
            cwd = Path(os.readlink(entry / "cwd"))
        except OSError:
            cwd = None
        values = []
        index = 0
        while index < len(argv):
            if argv[index] == "--config" and index + 1 < len(argv):
                values.append(argv[index + 1])
                index += 2
                continue
            if argv[index].startswith("--config="):
                values.append(argv[index][len("--config="):])
            index += 1
        for value in values:
            path = Path(os.path.expanduser(value))
            if not path.is_absolute():
                if cwd is None:
                    continue
                path = cwd / path
            if str(Path(os.path.realpath(str(path)))) == target:
                Path(violation).write_text(
                    json.dumps({"pid": pid, "argv": argv}), encoding="utf-8"
                )
                return


mode = arg("--mode", "pause")
role = arg("--role", "primary")
output_dir = arg("--output-dir")
generation = int(arg("--generation", "0"))
step = int(arg("--step", "0"))

if mode == "secondary_child":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    emit("secondary_child", "child_start")
    while True:
        time.sleep(0.1)

if mode.startswith("secondary"):
    emit("secondary", "start")
    if mode == "secondary_kill":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child = subprocess.Popen(
            [
                sys.executable,
                __file__,
                "--mode",
                "secondary_child",
                "--events",
                arg("--events", ""),
            ],
            start_new_session=True,
        )
        pid_file = arg("--child-pid-file")
        if pid_file:
            path = Path(pid_file)
            tmp = path.with_name(".child_pid.tmp")
            tmp.write_text(str(child.pid), encoding="utf-8")
            os.replace(tmp, path)
        emit("secondary", "child_spawned", child_pid=child.pid)
        while True:
            time.sleep(0.1)
    if mode == "secondary_final":
        emit("secondary", "exit", rc=0)
        sys.exit(0)
    if mode == "secondary_crash":
        emit("secondary", "exit", rc=1)
        sys.exit(1)
    stop_path = Path(output_dir) / "stop_requested.json"
    wait_file(stop_path)
    emit("secondary", "stop_seen")
    if has("--manual-ack") and arg("--release-ack"):
        wait_file(arg("--release-ack"))
    write_checkpoint(output_dir, step)
    ack = {
        "state": "preempted",
        "step": step,
        "checkpoint": str((Path(output_dir) / "latest_checkpoint").resolve()),
        "config_fingerprint": "fake-fp",
    }
    ack_path = Path(output_dir) / "preempted.json"
    tmp = ack_path.with_name(".preempted.json.tmp")
    tmp.write_text(json.dumps(ack, sort_keys=True), encoding="utf-8")
    os.replace(tmp, ack_path)
    emit("secondary", "ack", step=step)
    emit("secondary", "exit", rc=0)
    sys.exit(0)

emit("primary", "start")
scan_forbidden()
trigger = arg("--trigger")
if trigger:
    wait_file(trigger)
if mode == "no_marker":
    emit("primary", "exit", rc=0)
    sys.exit(0)
if mode == "bad_hash":
    write_checkpoint(output_dir, step, corrupt=True)
    write_marker(output_dir, generation, step)
    emit("primary", "pause", generation=generation, step=step)
    emit("primary", "exit", rc=0)
    sys.exit(0)
if mode == "step_mismatch":
    write_checkpoint(output_dir, step, state_step=step - 1)
    write_marker(output_dir, generation, step)
    emit("primary", "pause", generation=generation, step=step)
    emit("primary", "exit", rc=0)
    sys.exit(0)
if mode == "uncommitted":
    write_checkpoint(output_dir, step)
    (Path(output_dir) / "latest_checkpoint").resolve().joinpath("COMMITTED").unlink(
        missing_ok=True
    )
    write_marker(output_dir, generation, step)
    emit("primary", "exit", rc=0)
    sys.exit(0)
write_checkpoint(output_dir, step)
write_marker(output_dir, generation, step)
emit("primary", "pause", generation=generation, step=step)
emit("primary", "exit", rc=0)
sys.exit(0)
'''

FAKE_LEGACY = r'''#!/usr/bin/env python3
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

try:
    import ctypes
    _libc = ctypes.CDLL("libc.so.6", use_errno=True)
    _libc.prctl(0x59616D61, ctypes.c_ulong(-1).value, 0, 0, 0)  # PR_SET_PTRACER ANY
except Exception:
    pass


def arg(flag):
    index = sys.argv.index(flag)
    return sys.argv[index + 1]


cfg = json.loads(Path(arg("--fake-config")).read_text(encoding="utf-8"))
events = Path(cfg["events"])


def emit(event, **extra):
    record = {
        "ts": time.time(),
        "role": "legacy",
        "event": event,
        "pid": os.getpid(),
    }
    record.update(extra)
    with open(events, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"[legacy] {event} pid={os.getpid()}", flush=True)


def on_cont(signum, frame):
    emit("legacy_continued")


signal.signal(signal.SIGCONT, on_cont)
emit("legacy_start")
child = subprocess.Popen(cfg["child_argv"])
emit("legacy_child_start", child_pid=child.pid)
child.wait()
emit("legacy_child_exit", rc=child.returncode)
while True:
    time.sleep(0.05)
'''


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _set_generation(cache_dir: Path, generation: int, shards=None) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    shards = list(shards or [f"gen{generation}/shard_0.npz"])
    connection = sqlite3.connect(str(cache_dir / "cache_state.db"), timeout=5.0)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS metadata (generation INTEGER PRIMARY KEY, shards_json TEXT)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS shards (shard_relpath TEXT PRIMARY KEY, state TEXT)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS cache_meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        connection.execute(
            "INSERT OR REPLACE INTO metadata (generation, shards_json) VALUES (?, ?)",
            (int(generation), json.dumps(shards)),
        )
        for shard in shards:
            connection.execute(
                "INSERT OR REPLACE INTO shards (shard_relpath, state) VALUES (?, 'resident')",
                (shard,),
            )
        connection.commit()
    finally:
        connection.close()


def _write_producer_status(cache_dir: Path, **fields) -> None:
    now = time.time()
    payload = {
        "state": "idle",
        "finished": False,
        "heartbeat_at": now,
        "last_progress_at": now,
        "bytes_downloaded": 0,
        "generation": 0,
    }
    payload.update(fields)
    path = Path(cache_dir) / "producer_status.json"
    tmp = path.with_name(".producer_status.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _write_checkpoint(
    output_dir: Path,
    step: int,
    *,
    manifest_step=None,
    corrupt_hash: bool = False,
    committed: bool = True,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt = output_dir / "checkpoints" / f"checkpoint_{int(step):08d}_test"
    if ckpt.exists():
        shutil.rmtree(ckpt)
    ckpt.mkdir(parents=True)
    state = {"step": int(manifest_step if manifest_step is not None else step),
             "stream_state": {"generation": 0, "paused_for_data": True}}
    state_bytes = json.dumps(state, sort_keys=True).encode("utf-8")
    (ckpt / "trainer_state.json").write_bytes(state_bytes)
    manifest_bytes = json.dumps(
        {"trainer_state.json": hashlib.sha256(state_bytes).hexdigest()},
        sort_keys=True,
    ).encode("utf-8")
    (ckpt / "manifest.json").write_bytes(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if corrupt_hash:
        digest = "0" * 64
    if committed:
        (ckpt / "COMMITTED").write_text(digest, encoding="utf-8")
    latest = output_dir / "latest_checkpoint"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(Path("checkpoints") / ckpt.name)


def _write_pause(output_dir: Path, generation: int, step: int) -> None:
    _write_json(
        Path(output_dir) / "paused_for_data.json",
        {"state": "paused_for_data", "generation": int(generation), "step": int(step)},
    )


def _write_yaml_json(path: Path, cfg: dict) -> None:
    _write_json(path, cfg)  # JSON is valid YAML for yaml.safe_load


def _make_workspace(
    tmp_path: Path,
    *,
    primary_args,
    secondary_args,
) -> dict:
    root = Path(tmp_path)
    names = [
        "primary_cache",
        "primary_output",
        "primary_staging",
        "secondary_cache",
        "secondary_output",
        "secondary_corpus",
        "secondary_staging",
        "state",
        "logs",
        "conf",
        "work",
    ]
    for name in names:
        (root / name).mkdir(parents=True, exist_ok=True)
    worker = root / "fake_worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    events = root / "work" / "events.jsonl"
    primary_config = root / "conf" / "primary.yaml"
    primary_stream = root / "conf" / "primary_stream.yaml"
    secondary_config = root / "conf" / "secondary.yaml"
    secondary_stream = root / "conf" / "secondary_stream.yaml"
    _write_yaml_json(
        primary_config,
        {
            "trainer": {"output_dir": str(root / "primary_output")},
            "data": {"corpus_dir": str(root / "primary_static_unused")},
        },
    )
    _write_yaml_json(
        primary_stream,
        {
            "stream": {
                "cache_dir": str(root / "primary_cache"),
                "staging_dir": str(root / "primary_staging"),
            }
        },
    )
    _write_yaml_json(
        secondary_config,
        {
            "trainer": {"output_dir": str(root / "secondary_output")},
            "data": {"corpus_dir": str(root / "secondary_corpus")},
        },
    )
    _write_yaml_json(
        secondary_stream,
        {
            "stream": {
                "cache_dir": str(root / "secondary_cache"),
                "staging_dir": str(root / "secondary_staging"),
            }
        },
    )
    primary_argv = [
        sys.executable,
        str(worker),
        "--role",
        "primary",
        "--config",
        str(primary_config),
        "--stream-config",
        str(primary_stream),
        "--events",
        str(events),
        *primary_args,
    ]
    secondary_argv = [
        sys.executable,
        str(worker),
        "--role",
        "secondary",
        "--config",
        str(secondary_config),
        "--stream-config",
        str(secondary_stream),
        "--events",
        str(events),
        *secondary_args,
    ]
    launch = {
        "primary_argv": primary_argv,
        "secondary_argv": secondary_argv,
        "primary_cache_dir": str(root / "primary_cache"),
        "primary_output_dir": str(root / "primary_output"),
        "secondary_cache_dir": str(root / "secondary_cache"),
        "secondary_output_dir": str(root / "secondary_output"),
        "secondary_corpus_dir": str(root / "secondary_corpus"),
        "primary_log_path": str(root / "logs" / "primary_train.log"),
        "secondary_log_path": str(root / "logs" / "secondary_train.log"),
    }
    launch_path = root / "launch.json"
    _write_json(launch_path, launch)
    return {
        "root": root,
        "worker": worker,
        "events": events,
        "work": root / "work",
        "primary_cache": root / "primary_cache",
        "primary_output": root / "primary_output",
        "primary_staging": root / "primary_staging",
        "secondary_cache": root / "secondary_cache",
        "secondary_output": root / "secondary_output",
        "secondary_corpus": root / "secondary_corpus",
        "secondary_staging": root / "secondary_staging",
        "state": root / "state",
        "logs": root / "logs",
        "primary_config": primary_config,
        "primary_stream": primary_stream,
        "secondary_config": secondary_config,
        "secondary_stream": secondary_stream,
        "primary_log_path": root / "logs" / "primary_train.log",
        "secondary_log_path": root / "logs" / "secondary_train.log",
        "launch_path": launch_path,
        "primary_argv": primary_argv,
        "secondary_argv": secondary_argv,
    }


def _scheduler_cmd(ws: dict, *extra) -> list:
    return [
        sys.executable,
        str(SUPERVISOR),
        "--primary-cache-dir",
        str(ws["primary_cache"]),
        "--primary-output-dir",
        str(ws["primary_output"]),
        "--primary-config",
        str(ws["primary_config"]),
        "--secondary-output-dir",
        str(ws["secondary_output"]),
        "--secondary-config",
        str(ws["secondary_config"]),
        "--state-dir",
        str(ws["state"]),
        "--launch-config",
        str(ws["launch_path"]),
        "--poll-seconds",
        "0.01",
        "--preempt-timeout-seconds",
        "2",
        "--heartbeat-timeout",
        "5",
        "--no-progress-timeout",
        "60",
        "--supervisor-max-wait",
        "30",
        *extra,
    ]


def _start_scheduler(ws: dict, *extra) -> subprocess.Popen:
    return subprocess.Popen(
        _scheduler_cmd(ws, *extra),
        cwd=str(ws["root"]),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _run_scheduler(ws: dict, *extra, timeout: float = 10.0):
    return subprocess.run(
        _scheduler_cmd(ws, *extra),
        cwd=str(ws["root"]),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _pid_stat(pid: int) -> dict | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    right = raw.rfind(")")
    if right < 0:
        return None
    fields = raw[right + 2:].split()
    if len(fields) < 20:
        return None
    return {
        "state": fields[0],
        "ppid": int(fields[1]),
        "session": int(fields[3]),
        "starttime": int(fields[19]),
    }


def _pid_alive(pid: int) -> bool:
    stat = _pid_stat(pid)
    return stat is not None and stat["state"] not in ("Z", "X")


def _wait_until(predicate, *, timeout: float = 6.0, message: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {message}")


def _read_events(path: Path) -> list:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _wait_event(path: Path, *, role=None, event=None, timeout: float = 6.0) -> dict:
    def check():
        for record in _read_events(path):
            if role is not None and record.get("role") != role:
                continue
            if event is not None and record.get("event") != event:
                continue
            return record
        return None

    return _wait_until(check, timeout=timeout, message=f"event role={role} event={event}")


def _has_resume(argv) -> bool:
    return any(
        argv[index] == "--set" and argv[index + 1] == "trainer.resume=true"
        for index in range(len(argv) - 1)
    )


def _read_status(state_dir: Path) -> dict | None:
    try:
        return json.loads((Path(state_dir) / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _wait_status(state_dir: Path, *, state=None, predicate=None, timeout: float = 6.0) -> dict:
    def check():
        status = _read_status(state_dir)
        if status is None:
            return None
        if state is not None and status.get("state") != state:
            return None
        if predicate is not None and not predicate(status):
            return None
        return status

    return _wait_until(check, timeout=timeout, message=f"status state={state}")


def _terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def _kill_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _wait_scheduler_exit(proc: subprocess.Popen, timeout: float = 8.0):
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate(timeout=2.0)
        raise AssertionError(
            f"scheduler did not exit within {timeout}s; stdout={stdout!r} stderr={stderr!r}"
        )
    return proc.returncode, stdout, stderr


def _spawn_legacy(ws: dict, child_args, *, fake_config_path: Path):
    legacy_script = ws["root"] / "growing_supervisor.py"
    legacy_script.write_text(FAKE_LEGACY, encoding="utf-8")
    _write_json(
        fake_config_path,
        {
            "events": str(ws["events"]),
            "child_argv": [
                sys.executable,
                str(ws["worker"]),
                "--role",
                "primary",
                "--config",
                str(ws["primary_config"]),
                "--stream-config",
                str(ws["primary_stream"]),
                "--events",
                str(ws["events"]),
                *child_args,
            ],
        },
    )
    return subprocess.Popen(
        [
            sys.executable,
            str(legacy_script),
            "--cache-dir",
            str(ws["primary_cache"]),
            "--output-dir",
            str(ws["primary_output"]),
            "--fake-config",
            str(fake_config_path),
            "--",
            sys.executable,
            str(ws["worker"]),
            "--config",
            str(ws["primary_config"]),
        ],
        cwd=str(ws["root"]),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _spawn_dummy(root: Path, name: str) -> subprocess.Popen:
    script = root / f"{name}.py"
    script.write_text("import time\nwhile True:\n    time.sleep(0.2)\n", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


# ---------------------------------------------------------------------------
# Contract-visible mutual exclusion and priority


def test_mutual_exclusion_secondary_graceful_preemption(tmp_path):
    release_ack = tmp_path / "work" / "release_ack"
    primary_release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--role",
            "primary",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(primary_release),
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
            "--manual-ack",
            "--release-ack",
            str(release_ack),
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=0)
    scheduler = _start_scheduler(ws)
    try:
        sec_start = _wait_event(ws["events"], role="secondary", event="start")
        assert not _has_resume(sec_start["argv"]), "first secondary run must not resume"
        assert not any(r.get("role") == "primary" for r in _read_events(ws["events"]))
        assert not (ws["secondary_output"] / "stop_requested.json").exists()

        _set_generation(ws["primary_cache"], 1)
        _write_producer_status(ws["primary_cache"], generation=1)

        status = _wait_status(ws["state"], state="preempting_5m")
        assert status["owned_role"] == "secondary"
        request_path = ws["secondary_output"] / "stop_requested.json"
        _wait_until(lambda: request_path.is_file(), message="stop_requested.json")
        request = json.loads(request_path.read_text(encoding="utf-8"))
        assert request["state"] == "preempt_requested"
        assert request["primary_generation"] == 1
        assert request["paused_generation"] == 0
        assert request["requested_at"].endswith("+08:00")

        _wait_event(ws["events"], role="secondary", event="stop_seen")
        assert not any(
            r.get("role") == "primary" and r.get("event") == "start"
            for r in _read_events(ws["events"])
        ), "primary must not start before secondary acknowledges"
        release_ack.write_text("go", encoding="utf-8")
        _wait_event(ws["events"], role="secondary", event="ack")
        _wait_event(ws["events"], role="primary", event="start")

        _write_producer_status(ws["primary_cache"], generation=1, finished=True)
        primary_release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"

        events = _read_events(ws["events"])
        secondary_starts = [
            r for r in events if r.get("role") == "secondary" and r.get("event") == "start"
        ]
        primary_starts = [
            r for r in events if r.get("role") == "primary" and r.get("event") == "start"
        ]
        assert len(secondary_starts) == 1
        assert len(primary_starts) == 1
        assert _has_resume(primary_starts[0]["argv"])
        sec_ack = next(
            r for r in events if r.get("role") == "secondary" and r.get("event") == "ack"
        )
        sec_exit = next(
            r for r in events if r.get("role") == "secondary" and r.get("event") == "exit"
        )
        pri_start = primary_starts[0]
        assert sec_start["ts"] <= sec_ack["ts"] <= sec_exit["ts"] <= pri_start["ts"]

        ack = json.loads((ws["secondary_output"] / "preempted.json").read_text(encoding="utf-8"))
        assert ack["state"] == "preempted" and ack["step"] == 42
        final_status = _read_status(ws["state"])
        assert final_status["state"] == "stopped"
        assert final_status["last_primary_step"] == 30
        assert final_status["last_secondary_step"] == 42
        assert final_status["owned_launch_pid"] is None

        primary_log = ws["primary_log_path"].read_text(encoding="utf-8")
        secondary_log = ws["secondary_log_path"].read_text(encoding="utf-8")
        assert "[primary]" in primary_log and "[secondary]" not in primary_log
        assert "[secondary]" in secondary_log and "[primary]" not in secondary_log
    finally:
        _terminate_process(scheduler)


def test_primary_goes_first_when_newer_generation_exists(tmp_path):
    primary_release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--role",
            "primary",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "20",
            "--trigger",
            str(primary_release),
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _set_generation(ws["primary_cache"], 1)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=1)
    scheduler = _start_scheduler(ws)
    try:
        pri_start = _wait_event(ws["events"], role="primary", event="start")
        assert _has_resume(pri_start["argv"])
        assert not any(r.get("role") == "secondary" for r in _read_events(ws["events"]))
        _write_producer_status(ws["primary_cache"], generation=1, finished=True)
        primary_release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        events = _read_events(ws["events"])
        assert not any(r.get("role") == "secondary" for r in events)
        assert len([r for r in events if r.get("event") == "start"]) == 1
        assert _wait_status(ws["state"], state="stopped")["last_primary_step"] == 20
        assert not ws["secondary_log_path"].exists()
    finally:
        _terminate_process(scheduler)


def test_adoption_freezes_only_legacy_parent_and_retires_cleanly(tmp_path):
    child_trigger = tmp_path / "work" / "child_trigger"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "30",
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    legacy = _spawn_legacy(
        ws,
        [
            "--mode",
            "pause",
            "--output-dir",
            str(ws["primary_output"]),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(child_trigger),
        ],
        fake_config_path=ws["work"] / "legacy_config.json",
    )
    dummy_producer = _spawn_dummy(ws["root"], "fake_producer")
    dummy_screen = _spawn_dummy(ws["root"], "fake_screen")
    scheduler = None
    try:
        child_event = _wait_event(ws["events"], role="legacy", event="legacy_child_start")
        child_pid = int(child_event["child_pid"])
        _wait_event(ws["events"], role="primary", event="start")
        scheduler = _start_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") in ("T", "t"),
            message="adopted legacy supervisor stopped",
        )
        _wait_status(ws["state"], state="adopted_waiting_primary")
        assert _pid_alive(child_pid), "active primary child must keep running"
        assert (_pid_stat(child_pid) or {}).get("state") not in ("T", "t")
        assert _pid_alive(dummy_producer.pid) and _pid_alive(dummy_screen.pid)

        _write_producer_status(ws["primary_cache"], finished=True)
        child_trigger.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        _wait_until(lambda: legacy.poll() is not None, message="legacy supervisor retired")
        _wait_until(lambda: not _pid_alive(child_pid), message="legacy child exited")
        assert _pid_alive(dummy_producer.pid) and _pid_alive(dummy_screen.pid)
        events = _read_events(ws["events"])
        assert (
            len(
                [
                    r
                    for r in events
                    if r.get("role") == "primary" and r.get("event") == "start"
                ]
            )
            == 1
        )
        assert not any(r.get("role") == "secondary" for r in events)
        status = _read_status(ws["state"])
        assert status["state"] == "stopped"
        assert status["legacy_supervisor_pid"] == legacy.pid
        assert status["last_primary_step"] == 30
        adopted = json.loads(
            (ws["state"] / "adopted_supervisor.json").read_text(encoding="utf-8")
        )
        assert adopted["retired"] is True and adopted["pid"] == legacy.pid
    finally:
        if scheduler is not None:
            _terminate_process(scheduler)
        _terminate_process(legacy)
        if _pid_alive(child_pid if "child_pid" in locals() else -1):
            _kill_pid(child_pid)
        _terminate_process(dummy_producer)
        _terminate_process(dummy_screen)


@pytest.mark.parametrize(
    "case",
    ["no_marker", "bad_hash", "step_mismatch", "stale_marker"],
)
def test_adoption_without_valid_primary_pause_fails_closed(tmp_path, case):
    trigger = tmp_path / "work" / "child_trigger"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "30",
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 1)
    _write_producer_status(ws["primary_cache"], generation=1)
    if case == "stale_marker":
        _write_checkpoint(ws["primary_output"], 10)
        _write_pause(ws["primary_output"], 0, 10)
    child_mode = {
        "no_marker": "no_marker",
        "bad_hash": "bad_hash",
        "step_mismatch": "step_mismatch",
        "stale_marker": "no_marker",
    }[case]
    legacy = _spawn_legacy(
        ws,
        [
            "--mode",
            child_mode,
            "--output-dir",
            str(ws["primary_output"]),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(trigger),
        ],
        fake_config_path=ws["work"] / "legacy_config.json",
    )
    scheduler = None
    try:
        _wait_event(ws["events"], role="primary", event="start")
        scheduler = _start_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") in ("T", "t"),
            message="legacy frozen before invalid pause",
        )
        trigger.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 2, f"stdout={stdout}\nstderr={stderr}"
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t")
            and legacy.poll() is None,
            message="legacy supervisor restored with SIGCONT",
        )
        assert _pid_alive(legacy.pid)
        events = _read_events(ws["events"])
        assert not any(r.get("role") == "secondary" for r in events)
        assert (
            len(
                [
                    r
                    for r in events
                    if r.get("role") == "primary" and r.get("event") == "start"
                ]
            )
            == 1
        )
        status = _read_status(ws["state"])
        assert status["state"] == "failed" and status["error"]
    finally:
        if scheduler is not None:
            _terminate_process(scheduler)
        _terminate_process(legacy)


def test_duplicate_scheduler_rejects_before_any_signal(tmp_path):
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "20"],
    )
    legacy = _spawn_legacy(
        ws,
        ["--mode", "no_marker"],
        fake_config_path=ws["work"] / "legacy_config.json",
    )
    lock_path = ws["state"] / "scheduler.lock"
    lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _wait_until(lambda: _pid_alive(legacy.pid), message="legacy running")
        result = _run_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        assert result.returncode == 2
        assert "lock" in (result.stderr + result.stdout).lower()
        assert _pid_alive(legacy.pid)
        assert (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t")
        assert not any(r.get("role") == "secondary" for r in _read_events(ws["events"]))
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)
        _terminate_process(legacy)


# ---------------------------------------------------------------------------
# Secondary expiry, checkpoint/launch failure, primary failure


def test_secondary_timeout_kills_owned_tree_then_primary_resumes(tmp_path):
    child_pid_file = tmp_path / "work" / "secondary_child.pid"
    violation = tmp_path / "work" / "violation.json"
    primary_release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(primary_release),
            "--forbid-config",
            str(tmp_path / "conf" / "secondary.yaml"),
            "--violation",
            str(violation),
        ],
        secondary_args=[
            "--mode",
            "secondary_kill",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
            "--child-pid-file",
            str(child_pid_file),
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=0)
    dummy = _spawn_dummy(ws["root"], "unrelated_producer")
    scheduler = _start_scheduler(ws, "--preempt-timeout-seconds", "0.35")
    root_pid = None
    child_pid = None
    try:
        child_spawned = _wait_event(ws["events"], role="secondary", event="child_spawned")
        root_pid = int(child_spawned["pid"])
        child_pid = int(child_spawned["child_pid"])
        _wait_until(lambda: child_pid_file.is_file(), message="child pid file")
        _wait_until(
            lambda: _pid_stat(child_pid) is not None and _pid_alive(child_pid),
            message="secondary child running",
        )
        assert os.getsid(child_pid) != os.getsid(root_pid), "child must be in a new session"
        assert _pid_alive(dummy.pid)

        _set_generation(ws["primary_cache"], 1)
        _write_producer_status(ws["primary_cache"], generation=1)
        _wait_status(ws["state"], state="preempting_5m")
        pri_start = _wait_event(ws["events"], role="primary", event="start", timeout=8.0)
        assert _has_resume(pri_start["argv"])
        assert not violation.exists(), "primary started while secondary worker remained"
        assert not _pid_alive(root_pid)
        assert not _pid_alive(child_pid)
        assert _pid_alive(dummy.pid)

        _write_producer_status(ws["primary_cache"], generation=1, finished=True)
        primary_release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        assert _wait_status(ws["state"], state="stopped")["last_primary_step"] == 30
        assert _pid_alive(dummy.pid)
    finally:
        _terminate_process(scheduler)
        if root_pid is not None and _pid_alive(root_pid):
            _kill_pid(root_pid)
        if child_pid is not None and _pid_alive(child_pid):
            _kill_pid(child_pid)
        _terminate_process(dummy)


@pytest.mark.parametrize("case", ["bad_checkpoint", "missing_corpus", "launch_failure"])
def test_secondary_checkpoint_or_launch_failure_keeps_primary_priority(tmp_path, case):
    primary_release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "20",
            "--trigger",
            str(primary_release),
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=0)
    if case == "bad_checkpoint":
        _write_checkpoint(ws["secondary_output"], 5, corrupt_hash=True)
    elif case == "missing_corpus":
        shutil.rmtree(ws["secondary_corpus"])
    elif case == "launch_failure":
        launch = json.loads(ws["launch_path"].read_text(encoding="utf-8"))
        launch["secondary_argv"][0] = str(ws["root"] / "no_such_binary")
        _write_json(ws["launch_path"], launch)
    scheduler = _start_scheduler(ws)
    try:
        status = _wait_status(
            ws["state"],
            state="waiting_data",
            predicate=lambda value: bool(value.get("error")),
        )
        assert status["error"]
        assert scheduler.poll() is None, "secondary failure must not terminate scheduler"
        assert not any(r.get("role") == "secondary" for r in _read_events(ws["events"]))

        _set_generation(ws["primary_cache"], 1)
        _write_producer_status(ws["primary_cache"], generation=1)
        pri_start = _wait_event(ws["events"], role="primary", event="start")
        assert _has_resume(pri_start["argv"])
        assert not any(r.get("role") == "secondary" for r in _read_events(ws["events"]))
        _write_producer_status(ws["primary_cache"], generation=1, finished=True)
        primary_release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        assert _wait_status(ws["state"], state="stopped")["last_primary_step"] == 20
    finally:
        _terminate_process(scheduler)


def test_primary_failure_after_resume_is_terminal_and_never_starts_secondary(tmp_path):
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "bad_hash",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "20",
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _set_generation(ws["primary_cache"], 1)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=1)
    scheduler = _start_scheduler(ws)
    try:
        _wait_event(ws["events"], role="primary", event="start")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 2, f"stdout={stdout}\nstderr={stderr}"
        events = _read_events(ws["events"])
        assert len([r for r in events if r.get("role") == "primary" and r.get("event") == "start"]) == 1
        assert not any(r.get("role") == "secondary" for r in events)
        status = _read_status(ws["state"])
        assert status["state"] == "failed" and status["error"]
    finally:
        _terminate_process(scheduler)


@pytest.mark.parametrize("case", ["step_mismatch", "corrupt_hash", "missing_marker", "generation_mismatch"])
def test_invalid_primary_pause_at_startup_fails_closed(tmp_path, case):
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_producer_status(ws["primary_cache"], generation=0)
    if case == "step_mismatch":
        _write_checkpoint(ws["primary_output"], 10, manifest_step=9)
        _write_pause(ws["primary_output"], 0, 10)
    elif case == "corrupt_hash":
        _write_checkpoint(ws["primary_output"], 10, corrupt_hash=True)
        _write_pause(ws["primary_output"], 0, 10)
    elif case == "generation_mismatch":
        _write_checkpoint(ws["primary_output"], 10)
        _write_pause(ws["primary_output"], 1, 10)
    else:
        _write_checkpoint(ws["primary_output"], 10)
    result = _run_scheduler(ws)
    assert result.returncode == 2, result.stderr + result.stdout
    assert not any(r.get("role") == "secondary" for r in _read_events(ws["events"]))
    assert not any(r.get("role") == "primary" for r in _read_events(ws["events"]))
    status = _read_status(ws["state"])
    assert status["state"] == "failed" and status["error"]


def test_producer_heartbeat_gate_fatal_failure_and_eof(tmp_path):
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(
        ws["primary_cache"], generation=0, heartbeat_at=time.time() - 10.0
    )
    scheduler = _start_scheduler(
        ws, "--heartbeat-timeout", "0.3", "--no-progress-timeout", "30"
    )
    try:
        time.sleep(0.2)
        assert not any(
            r.get("role") == "secondary" for r in _read_events(ws["events"])
        ), "secondary must not launch on stale producer heartbeat"
        _write_producer_status(ws["primary_cache"], generation=0)
        _wait_event(ws["events"], role="secondary", event="start")
        _write_producer_status(ws["primary_cache"], generation=0, finished=True)
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        assert _wait_status(ws["state"], state="stopped")["state"] == "stopped"
    finally:
        _terminate_process(scheduler)

    # Fatal producer: fail closed, never launch secondary.
    fatal_ws = _make_workspace(
        tmp_path / "fatal",
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(fatal_ws["primary_cache"], 0)
    _write_checkpoint(fatal_ws["primary_output"], 10)
    _write_pause(fatal_ws["primary_output"], 0, 10)
    _write_producer_status(
        fatal_ws["primary_cache"], generation=0, state="failed", fatal_error="dead"
    )
    result = _run_scheduler(fatal_ws)
    assert result.returncode == 2
    assert "producer failed" in (result.stderr + result.stdout)
    assert not any(r.get("role") == "secondary" for r in _read_events(fatal_ws["events"]))
    assert _read_status(fatal_ws["state"])["state"] == "failed"

    # Terminal EOF (producer finished) must not start secondary.
    eof_ws = _make_workspace(
        tmp_path / "eof",
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(eof_ws["primary_cache"], 0)
    _write_checkpoint(eof_ws["primary_output"], 10)
    _write_pause(eof_ws["primary_output"], 0, 10)
    _write_producer_status(eof_ws["primary_cache"], generation=0, finished=True)
    result = _run_scheduler(eof_ws)
    assert result.returncode == 0, result.stderr
    assert not any(r.get("role") == "secondary" for r in _read_events(eof_ws["events"]))
    assert _read_status(eof_ws["state"])["state"] == "stopped"


# ---------------------------------------------------------------------------
# Stale PID / overlap / crash recovery


def test_stale_pid_and_overlap_paths_send_no_signals(tmp_path):
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    legacy_script = ws["root"] / "sleeping_supervisor.py"
    # basename must be growing_supervisor.py for adoption identity validation
    legacy_script = ws["root"] / "growing_supervisor.py"
    legacy_script.write_text("import time\nwhile True:\n    time.sleep(0.2)\n", encoding="utf-8")
    legacy = subprocess.Popen(
        [
            sys.executable,
            str(legacy_script),
            "--cache-dir",
            str(ws["primary_cache"]),
            "--output-dir",
            str(ws["primary_output"]),
        ],
        cwd=str(ws["root"]),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    unrelated = _spawn_dummy(ws["root"], "unrelated")
    try:
        _wait_until(lambda: _pid_alive(legacy.pid), message="legacy process running")
        actual = _pid_stat(legacy.pid)
        assert actual is not None
        _write_json(
            ws["state"] / "adopted_supervisor.json",
            {
                "pid": legacy.pid,
                "starttime": actual["starttime"] + 99999,
                "stopped": True,
                "retired": False,
            },
        )
        result = _run_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        assert result.returncode == 2
        assert "start time" in (result.stderr + result.stdout).lower()
        assert _pid_alive(legacy.pid)
        assert (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t")

        # Unrelated PID (wrong cmdline) must never be signalled.
        result = _run_scheduler(ws, "--adopt-supervisor-pid", str(unrelated.pid))
        assert result.returncode == 2
        assert _pid_alive(unrelated.pid)
        assert (_pid_stat(unrelated.pid) or {}).get("state") not in ("T", "t")

        # Overlapping paths are rejected before lock/signal.
        launch = json.loads(ws["launch_path"].read_text(encoding="utf-8"))
        launch["secondary_cache_dir"] = str(ws["primary_cache"])
        _write_json(ws["launch_path"], launch)
        result = _run_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        assert result.returncode == 2
        assert "overlap" in (result.stderr + result.stdout).lower()
        assert _pid_alive(legacy.pid)
        assert (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t")
        assert not any(r.get("role") == "secondary" for r in _read_events(ws["events"]))
    finally:
        _terminate_process(legacy)
        _terminate_process(unrelated)


def test_unregistered_secondary_profile_fails_closed(tmp_path):
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=0)
    external = subprocess.Popen(
        [
            sys.executable,
            str(ws["worker"]),
            "--role",
            "secondary",
            "--mode",
            "secondary_graceful",
            "--config",
            str(ws["secondary_config"]),
            "--stream-config",
            str(ws["secondary_stream"]),
            "--events",
            str(ws["events"]),
            "--output-dir",
            str(ws["secondary_output"]),
            "--step",
            "42",
        ],
        cwd=str(ws["root"]),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_event(ws["events"], role="secondary", event="start")
        result = _run_scheduler(ws)
        assert result.returncode == 2
        assert _pid_alive(external.pid)
        assert _read_status(ws["state"])["state"] == "failed"
    finally:
        _terminate_process(external)


def test_forced_kill_recovers_registered_secondary_without_relaunch(tmp_path):
    primary_release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(primary_release),
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=0)
    first = _start_scheduler(ws)
    second = None
    try:
        _wait_event(ws["events"], role="secondary", event="start")
        status = _wait_status(ws["state"], state="running_secondary")
        sec_pid = int(status["owned_launch_pid"])
        assert status["owned_launch_starttime"] == _pid_stat(sec_pid)["starttime"]
        assert _pid_alive(sec_pid)
        first.kill()
        first.wait(timeout=3.0)
        assert _pid_alive(sec_pid), "secondary survives forced scheduler kill"

        second = _start_scheduler(ws)
        recovered = _wait_status(
            ws["state"],
            state="running_secondary",
            predicate=lambda value: value.get("scheduler_pid") == second.pid,
        )
        assert recovered["owned_launch_pid"] == sec_pid
        events = _read_events(ws["events"])
        assert len(
            [r for r in events if r.get("role") == "secondary" and r.get("event") == "start"]
        ) == 1

        _set_generation(ws["primary_cache"], 1)
        _write_producer_status(ws["primary_cache"], generation=1)
        pri_start = _wait_event(ws["events"], role="primary", event="start")
        assert _has_resume(pri_start["argv"])
        _write_producer_status(ws["primary_cache"], generation=1, finished=True)
        primary_release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(second)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        events = _read_events(ws["events"])
        assert len(
            [r for r in events if r.get("role") == "secondary" and r.get("event") == "start"]
        ) == 1
        assert len(
            [r for r in events if r.get("role") == "primary" and r.get("event") == "start"]
        ) == 1
    finally:
        _terminate_process(first)
        if second is not None:
            _terminate_process(second)


def test_forced_kill_discovers_and_monitors_existing_primary_without_relaunch(tmp_path):
    primary_release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "20",
            "--trigger",
            str(primary_release),
        ],
        secondary_args=[
            "--mode",
            "secondary_graceful",
            "--output-dir",
            str(tmp_path / "secondary_output"),
            "--step",
            "42",
        ],
    )
    _set_generation(ws["primary_cache"], 0)
    _set_generation(ws["primary_cache"], 1)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=1)
    first = _start_scheduler(ws)
    second = None
    try:
        pri_start = _wait_event(ws["events"], role="primary", event="start")
        primary_pid = int(pri_start["pid"])
        assert _pid_alive(primary_pid)
        first.kill()
        first.wait(timeout=3.0)
        assert _pid_alive(primary_pid)

        second = _start_scheduler(ws)
        status = _wait_status(
            ws["state"],
            state="running_primary",
            predicate=lambda value: value.get("scheduler_pid") == second.pid,
        )
        assert status["owned_launch_pid"] == primary_pid
        events = _read_events(ws["events"])
        assert len(
            [r for r in events if r.get("role") == "primary" and r.get("event") == "start"]
        ) == 1
        _write_producer_status(ws["primary_cache"], generation=1, finished=True)
        primary_release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(second)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        events = _read_events(ws["events"])
        assert len(
            [r for r in events if r.get("role") == "primary" and r.get("event") == "start"]
        ) == 1
        assert not any(r.get("role") == "secondary" for r in events)
        assert _wait_status(ws["state"], state="stopped")["last_primary_step"] == 20
    finally:
        _terminate_process(first)
        if second is not None:
            _terminate_process(second)


def test_sigterm_while_adopted_legacy_restores_parent(tmp_path):
    trigger = tmp_path / "work" / "never_released"
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(ws["primary_cache"], 0)
    legacy = _spawn_legacy(
        ws,
        [
            "--mode",
            "pause",
            "--output-dir",
            str(ws["primary_output"]),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(trigger),
        ],
        fake_config_path=ws["work"] / "legacy_config.json",
    )
    scheduler = None
    child_pid = None
    try:
        child_event = _wait_event(ws["events"], role="legacy", event="legacy_child_start")
        child_pid = int(child_event["child_pid"])
        scheduler = _start_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") in ("T", "t"),
            message="legacy frozen",
        )
        _wait_status(ws["state"], state="adopted_waiting_primary")
        scheduler.send_signal(signal.SIGTERM)
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t"),
            message="legacy resumed by SIGCONT",
        )
        assert _pid_alive(legacy.pid)
        assert _read_status(ws["state"])["state"] == "stopped"
    finally:
        if scheduler is not None:
            _terminate_process(scheduler)
        _terminate_process(legacy)
        if child_pid is not None and _pid_alive(child_pid):
            _kill_pid(child_pid)


def test_sigterm_while_owned_primary_waits_for_clean_pause(tmp_path):
    release = tmp_path / "work" / "primary_release"
    ws = _make_workspace(
        tmp_path,
        primary_args=[
            "--mode",
            "pause",
            "--output-dir",
            str(tmp_path / "primary_output"),
            "--generation",
            "1",
            "--step",
            "20",
            "--trigger",
            str(release),
        ],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(ws["primary_cache"], 0)
    _set_generation(ws["primary_cache"], 1)
    _write_checkpoint(ws["primary_output"], 10)
    _write_pause(ws["primary_output"], 0, 10)
    _write_producer_status(ws["primary_cache"], generation=1)
    scheduler = _start_scheduler(ws)
    try:
        pri_start = _wait_event(ws["events"], role="primary", event="start")
        primary_pid = int(pri_start["pid"])
        scheduler.send_signal(signal.SIGTERM)
        time.sleep(0.15)
        assert scheduler.poll() is None, "scheduler must wait for primary clean pause"
        assert _pid_alive(primary_pid), "SIGTERM must not kill owned primary"
        release.write_text("go", encoding="utf-8")
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        events = _read_events(ws["events"])
        assert not any(r.get("role") == "secondary" for r in events)
        status = _read_status(ws["state"])
        assert status["state"] == "stopped" and status["last_primary_step"] == 20
    finally:
        _terminate_process(scheduler)


def test_reused_launch_pid_does_not_claim_unrelated_descendants(monkeypatch, tmp_path):
    from scripts.rcist import priority_supervisor as scheduler

    root = scheduler.ProcessIdentity(101, 1000)
    tracker = scheduler.ProcessTracker(None, root, tmp_path / "secondary.yaml")
    stats = {
        101: scheduler.ProcStat(101, "python", "S", 1, 101, 101, 2000),
        102: scheduler.ProcStat(102, "python", "S", 101, 101, 101, 2001),
    }
    monkeypatch.setattr(scheduler, "_scan_stats", lambda: stats)
    monkeypatch.setattr(scheduler, "_find_profile_processes", lambda config: [])
    monkeypatch.setattr(scheduler, "_identity_alive", lambda identity:
                        identity.pid in stats and stats[identity.pid].starttime == identity.starttime)
    tracker.refresh()
    assert tracker.alive() == []


def test_tracer_death_releases_legacy_supervisor(tmp_path):
    """29M-priority safety contract: if the scheduler dies unexpectedly while
    holding the ptrace freeze, the kernel auto-detaches and resumes the legacy
    supervisor, so 29M training is never orphaned by a frozen parent.  This is
    the property that makes adoption safe to attempt at all."""
    trigger = tmp_path / "work" / "never_released"
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(ws["primary_cache"], 0)
    legacy = _spawn_legacy(
        ws,
        [
            "--mode",
            "pause",
            "--output-dir",
            str(ws["primary_output"]),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(trigger),
        ],
        fake_config_path=ws["work"] / "legacy_config.json",
    )
    scheduler = None
    child_pid = None
    try:
        child_event = _wait_event(ws["events"], role="legacy", event="legacy_child_start")
        child_pid = int(child_event["child_pid"])
        scheduler = _start_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") in ("T", "t"),
            message="legacy frozen",
        )
        _wait_status(ws["state"], state="adopted_waiting_primary")
        # hard-kill the tracer: no cleanup path, no signal handler
        scheduler.kill()
        scheduler.wait(timeout=5.0)
        # kernel must auto-release the tracee to a running state
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t"),
            message="legacy auto-released after tracer death",
        )
        assert _pid_alive(legacy.pid)
    finally:
        if scheduler is not None:
            _terminate_process(scheduler)
        _terminate_process(legacy)
        if child_pid is not None and _pid_alive(child_pid):
            _kill_pid(child_pid)


def test_external_sigcont_cannot_revive_ptrace_frozen_legacy(tmp_path):
    """Spec property: the ptrace freeze must survive the screen/session-manager
    SIGCONT injection that defeated the original SIGSTOP freeze in the live
    drill.  After an external SIGCONT the legacy stays stopped, the scheduler
    keeps waiting, and a clean scheduler shutdown still restores the legacy."""
    trigger = tmp_path / "work" / "never_released"
    ws = _make_workspace(
        tmp_path,
        primary_args=["--mode", "pause", "--step", "10"],
        secondary_args=["--mode", "secondary_graceful", "--step", "42"],
    )
    _set_generation(ws["primary_cache"], 0)
    legacy = _spawn_legacy(
        ws,
        [
            "--mode",
            "pause",
            "--output-dir",
            str(ws["primary_output"]),
            "--generation",
            "1",
            "--step",
            "30",
            "--trigger",
            str(trigger),
        ],
        fake_config_path=ws["work"] / "legacy_config.json",
    )
    scheduler = None
    child_pid = None
    try:
        child_event = _wait_event(ws["events"], role="legacy", event="legacy_child_start")
        child_pid = int(child_event["child_pid"])
        scheduler = _start_scheduler(ws, "--adopt-supervisor-pid", str(legacy.pid))
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") in ("T", "t"),
            message="legacy frozen",
        )
        _wait_status(ws["state"], state="adopted_waiting_primary")
        # the drill failure mode: screen injects SIGCONT into the frozen child
        os.kill(legacy.pid, signal.SIGCONT)
        time.sleep(0.5)
        stat = _pid_stat(legacy.pid)
        assert stat is not None and stat.get("state") in ("T", "t"), (
            f"ptrace-frozen legacy revived by external SIGCONT (state={stat}); "
            "this is the drill defect the ptrace freeze exists to prevent"
        )
        assert scheduler.poll() is None, "scheduler must keep waiting, not abort"
        # clean shutdown still restores the legacy to running
        scheduler.send_signal(signal.SIGTERM)
        rc, stdout, stderr = _wait_scheduler_exit(scheduler)
        assert rc == 0, f"stdout={stdout}\nstderr={stderr}"
        _wait_until(
            lambda: (_pid_stat(legacy.pid) or {}).get("state") not in ("T", "t"),
            message="legacy resumed after restore",
        )
        assert _pid_alive(legacy.pid)
    finally:
        if scheduler is not None:
            _terminate_process(scheduler)
        _terminate_process(legacy)
        if child_pid is not None and _pid_alive(child_pid):
            _kill_pid(child_pid)
