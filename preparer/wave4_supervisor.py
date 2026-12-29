#!/usr/bin/env python3
"""Round-robin persistent supervisor for wave4 A/B datasets.

Two worker slots (one A lane, one B lane while both have work), one batch per
worker invocation, one global upload lock inside wave4_stream. HBN B releases
are a single sequential chain: per-release production canary, then batches,
then independent remote verification before the next release is enabled.
Failed sources are recorded/deferred and skipped so remaining sources and
releases continue; deferred releases backfill immediately without waiting
for the chain, with uploads still serialized by the global upload lock.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/home/debian/data/eeg_work")
LOGS = BASE / "logs"
STATE_DIR = LOGS / "stream_state"
CORPUS = BASE / "corpus"
PY = BASE / "venv" / "bin" / "python"
DRIVER = BASE / "wave4_stream.py"
SUP_STATE = LOGS / "wave4_supervisor_state.json"
SUP_LOCK = LOGS / "wave4_supervisor.lock"

WORKERS = max(1, int(os.environ.get("WAVE4_WORKERS", "2")))
DOWNLOAD_CHUNKS = max(1, int(os.environ.get("WAVE4_DOWNLOAD_CHUNKS", "12")))
UPLOAD_WORKERS = max(1, int(os.environ.get("WAVE4_UPLOAD_WORKERS", "4")))
MAX_RETRIES = max(1, int(os.environ.get("WAVE4_MAX_RETRIES", "5")))
MIN_FREE_BYTES = 12 * 1024**3
RETRY_DELAYS = [30, 120, 300, 600, 1200]
RESERVE_BYTES = 8 * 1024**3
HBN_CANARY_SHORT_SKIP_MAX = 32
HBN_CANARY_DEFERRED_SKIP_MAX = 32

A_ROTATION = [
    "ma2020",
    "zhou2020",
    "ds007221",
    "ds004952",
    "ds008730",
    "ds005286",
    "ds005289",
    "ds005291",
    "ds005292",
    "ds005293",
]

B_ROTATION_BASE = [
    "openbmi",
    "mipdb",
    "gao2026",
    "yang2025",
    "jeong2020",
    "liu2022",
    "guttmann_ssvep",
    "guttmann_p300_4l",
    "guttmann_p300_5l",
]

HBN_ORDER = [
    "ds005505",
    "ds005506",
    "ds005507",
    "ds005512",
    "ds005515",
    "ds005514",
    "ds005509",
    "ds005508",
    "ds005511",
]

ALL_DATASETS = A_ROTATION + B_ROTATION_BASE + HBN_ORDER
META_FILES = (
    "shard_index.parquet",
    "recordings.parquet",
    "splits.json",
    "build_meta.json",
    "ingest_report.json",
)

ENV = os.environ.copy()
ENV["PYTHONPATH"] = (
    f"{BASE}:{BASE.parent / 'NeoBrainBERT'}:"
    f"{BASE / 'venv_moabb/lib/python3.13/site-packages'}:"
    f"{BASE / 'venv_ms/lib/python3.13/site-packages'}"
)
ENV["TMPDIR"] = str(BASE / "tmp")
ENV["PYTHONUNBUFFERED"] = "1"

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "NeoBrainBERT"))

STOP = False
LAST_THROTTLE_LOG = 0.0


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def free_bytes() -> int:
    return shutil.disk_usage(BASE).free


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def default_state() -> dict:
    datasets = {}
    for ds in A_ROTATION:
        datasets[ds] = {
            "lane": "A", "kind": "A", "status": "queued",
            "canary_passed": False, "attempts": 0, "consecutive_errors": 0,
            "batches": 0, "completed": 0, "failed": 0,
            "next_attempt_at": 0, "last_error": "",
        }
    for ds in B_ROTATION_BASE:
        datasets[ds] = {
            "lane": "B", "kind": "B", "status": "queued",
            "canary_passed": False, "attempts": 0, "consecutive_errors": 0,
            "batches": 0, "completed": 0, "failed": 0,
            "next_attempt_at": 0, "last_error": "",
        }
    for idx, ds in enumerate(HBN_ORDER):
        datasets[ds] = {
            "lane": "B", "kind": "HBN_B", "status": "queued" if idx == 0 else "waiting_chain",
            "canary_passed": False, "attempts": 0, "consecutive_errors": 0,
            "batches": 0, "completed": 0, "failed": 0,
            "next_attempt_at": 0, "last_error": "",
        }
    return {
        "version": 1,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "pid": os.getpid(),
        "config": {
            "workers": WORKERS,
            "download_chunks": DOWNLOAD_CHUNKS,
            "upload_workers": UPLOAD_WORKERS,
            "max_retries": MAX_RETRIES,
            "min_free_bytes": MIN_FREE_BYTES,
            "a_rotation": A_ROTATION,
            "b_rotation": B_ROTATION_BASE,
            "hbn_order": HBN_ORDER,
        },
        "pointers": {"A": 0, "B": 0},
        "last_lane": "A",
        "datasets": datasets,
        "hbn": {
            "order": HBN_ORDER,
            "index": 0,
            "current": HBN_ORDER[0],
            "canary_passed": False,
            "blocked": False,
            "status": "active",
            "verified_releases": [],
        },
        "active": {},
        "history": [],
    }


def load_state() -> dict:
    if not SUP_STATE.exists():
        st = default_state()
        return st
    st = json.loads(SUP_STATE.read_text(encoding="utf-8"))
    base = default_state()
    for key in ("version", "created_at", "updated_at", "config", "pointers",
                "last_lane", "datasets", "hbn", "active", "history"):
        if key not in st:
            st[key] = base[key]
    for ds in ALL_DATASETS:
        if ds not in st["datasets"]:
            st["datasets"][ds] = base["datasets"][ds]
    return st


def save_state(st: dict) -> None:
    st["updated_at"] = now_iso()
    st["pid"] = os.getpid()
    atomic_write_json(SUP_STATE, st)


def append_history(st: dict, event: str, **fields) -> None:
    rec = {"at": now_iso(), "event": event}
    rec.update(fields)
    st.setdefault("history", []).append(rec)
    if len(st["history"]) > 1000:
        st["history"] = st["history"][-1000:]


def load_stream_state(ds: str):
    p = STATE_DIR / f"{ds}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def tail_from(path: Path, offset: int, max_bytes: int = 50000) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            start = max(int(offset), end - max_bytes)
            if start > end:
                start = end
            fh.seek(start)
            return fh.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"<log read error: {exc}>"


def data_failure_reason(snap) -> str:
    if not snap:
        return ""
    failed = snap.get("failed_files") or {}
    errors = snap.get("report_errors") or []
    if failed:
        first_k = next(iter(failed))
        sample = failed[first_k].get("error", "") if isinstance(failed[first_k], dict) else str(failed[first_k])
        return f"failed_files={len(failed)} first={first_k}: {sample[:200]}"
    if errors:
        first = errors[0]
        return f"report_errors={len(errors)} first={str(first)[:220]}"
    return ""


def report_errors_unexpected(snap) -> list:
    if not snap:
        return []
    failed = set((snap.get("failed_files") or {}).keys())
    out: list = []
    for err in snap.get("report_errors") or []:
        if not isinstance(err, dict):
            out.append(err)
            continue
        src = err.get("source") or err.get("source_file") or err.get("rel")
        if src in failed:
            continue
        out.append(err)
    return out


def unaccounted_sources(snap) -> list[str]:
    if not snap:
        return []
    completed = set((snap.get("completed") or {}).keys())
    failed = set((snap.get("failed_files") or {}).keys())
    return [
        rel for rel in (snap.get("source_order") or [])
        if rel not in completed and rel not in failed
    ]


def failed_sources(snap) -> list[str]:
    return sorted((snap or {}).get("failed_files", {}).keys())


def verify_local_complete(ds: str, snap: dict) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not snap:
        return False, ["missing stream state"]
    if snap.get("dataset") != ds:
        errs.append(f"dataset mismatch {snap.get('dataset')}")
    if snap.get("status") != "complete":
        errs.append(f"state status={snap.get('status')}")
    if snap.get("pending_batch") is not None:
        errs.append("pending_batch not null")
    completed = snap.get("completed") or {}
    failed = snap.get("failed_files") or {}
    order = snap.get("source_order") or []
    errors = snap.get("report_errors") or []
    accepted_ok = False
    if failed or errors or len(completed) != len(order) or set(completed) != set(order):
        try:
            import stream_publish as SP
            accepted_ok = SP.accepted_partial_ok(snap)
        except Exception as exc:
            errs.append(f"accepted_partial check error: {exc}")
    if not accepted_ok:
        if len(completed) != len(order) or set(completed) != set(order):
            errs.append(f"completed {len(completed)} != order {len(order)}")
        if failed:
            errs.append(f"failed_files={len(failed)}")
        if errors:
            errs.append(f"report_errors={len(errors)}")
    fver = snap.get("final_remote_verification") or {}
    if not fver.get("ok"):
        errs.append("final_remote_verification.ok false/missing")
    if fver.get("exact") is not True:
        errs.append("final_remote_verification.exact not true")
    for name in META_FILES:
        if not (CORPUS / ds / name).is_file():
            errs.append(f"missing corpus/{ds}/{name}")
    rep_path = CORPUS / ds / "ingest_report.json"
    if rep_path.is_file():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            if rep.get("status") != "ok":
                errs.append(f"report status={rep.get('status')}")
            ver = rep.get("verified") or {}
            if not ver.get("remote") or ver.get("mode") != "remote_sha256_exact":
                errs.append("report verified mode not remote_sha256_exact")
            st_rep = rep.get("streaming") or {}
            sources_failed = int(st_rep.get("sources_failed") or 0)
            if accepted_ok:
                rep_acc = rep.get("accepted_partial") or {}
                if rep_acc.get("accepted") is not True:
                    errs.append("report accepted_partial missing")
                else:
                    if set(rep_acc.get("excluded_sources") or []) != set(failed):
                        errs.append("report accepted_partial excluded_sources mismatch")
                    if int(rep_acc.get("source_total") or -1) != len(order):
                        errs.append("report accepted_partial source_total mismatch")
                    if int(rep_acc.get("sources_completed") or -1) != len(completed):
                        errs.append("report accepted_partial sources_completed mismatch")
                    if int(rep_acc.get("sources_excluded") or -1) != len(failed):
                        errs.append("report accepted_partial sources_excluded mismatch")
                if set(st_rep.get("failed_files") or {}) != set(failed):
                    errs.append("report failed_files mismatch accepted exclusions")
                if sources_failed != len(failed):
                    errs.append(
                        f"report sources_failed={sources_failed} != accepted exclusions {len(failed)}"
                    )
                rep_err_sources = {
                    str(e.get("source") or e.get("source_file") or e.get("rel") or "")
                    for e in (rep.get("errors") or []) if isinstance(e, dict)
                }
                if rep_err_sources != set(failed):
                    errs.append("report errors mismatch accepted exclusions")
            elif sources_failed:
                errs.append(f"report sources_failed={sources_failed}")
            counts = rep.get("counts") or {}
            if int(counts.get("recordings") or 0) <= 0 or int(counts.get("windows") or 0) <= 0:
                errs.append(f"bad counts {counts}")
        except Exception as exc:
            errs.append(f"report parse error {exc}")
    try:
        ust = json.loads((LOGS / "ms_upload_state.json").read_text(encoding="utf-8"))
        if ds not in (ust.get("done") or []):
            errs.append("not registered in ms_upload_state.done")
        if ds in (ust.get("failed") or {}):
            errs.append("present in ms_upload_state.failed")
    except Exception as exc:
        errs.append(f"ms_upload_state read error {exc}")
    return not errs, errs


def verify_local_canary(ds: str, snap: dict) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not snap:
        return False, ["missing stream state after canary"]
    if snap.get("dataset") != ds:
        errs.append(f"dataset mismatch {snap.get('dataset')}")
    if snap.get("pending_batch") is not None:
        errs.append("pending_batch not null after canary")
    unexpected = report_errors_unexpected(snap)
    if unexpected:
        errs.append(f"report_errors={len(unexpected)} first={str(unexpected[0])[:220]}")
    completed = snap.get("completed") or {}
    if len(completed) < 1:
        errs.append("no completed source after canary")
    stats = snap.get("stats") or {}
    if int(stats.get("files_processed") or 0) < 1:
        errs.append("files_processed < 1 after canary")
    if not (snap.get("shard_rows") or []):
        errs.append("no shard rows after canary")
    return not errs, errs


def canary_short_only(snap: dict) -> bool:
    if not snap:
        return False
    completed = snap.get("completed") or {}
    if not completed:
        return False
    for ent in completed.values():
        if not isinstance(ent, dict):
            return False
        if int(ent.get("records") or 0) != 0 or int(ent.get("windows") or 0) != 0:
            return False
    report_sources = snap.get("report_sources") or []
    if not report_sources:
        return False
    covered: set[str] = set()
    for src in report_sources:
        if not isinstance(src, dict):
            return False
        rel = str(src.get("source_file") or "")
        if not rel:
            return False
        if int(src.get("written_records") or 0) != 0:
            return False
        if int(src.get("written_windows") or 0) != 0:
            return False
        if int(src.get("errors") or 0) != 0:
            return False
        outcomes = src.get("outcomes") or {}
        if not outcomes:
            return False
        for out in outcomes.values():
            if not isinstance(out, dict):
                return False
            status = str(out.get("status") or "")
            reason = str(out.get("reason") or "")
            if not (
                (status == "POLICY_EXCLUDED" and reason == "record_too_short")
                or (status == "QC_REJECTED" and reason == "no_qc_windows")
            ):
                return False
            if int(out.get("windows") or 0) != 0:
                return False
        covered.add(rel)
    return covered == set(completed)


class UploadLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.fh = None
        self.waited = 0.0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a+")
        while True:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if self.waited == 0.0:
                    log("verification waiting for global upload lock")
                time.sleep(1.0)
                self.waited += 1.0
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.fh is not None:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()
                self.fh = None


def independent_remote_verify(ds: str, snap: dict, complete: bool) -> tuple[bool, dict, str]:
    try:
        import stream_publish as SP
    except Exception as exc:
        return False, {}, f"import stream_publish failed: {exc}"
    expected: dict[str, tuple[int, str]] = {}
    for row in snap.get("shard_rows") or []:
        try:
            expected[str(row["shard_relpath"])] = (
                int(row["size_bytes"]), str(row["payload_sha256"]).lower()
            )
            expected[str(row["manifest_relpath"])] = (
                int(row["manifest_size"]), str(row["manifest_sha256"]).lower()
            )
        except Exception as exc:
            return False, {}, f"bad shard row: {exc}"
    if complete:
        for name in META_FILES:
            if name == "ingest_report.json":
                continue
            p = CORPUS / ds / name
            if not p.is_file():
                return False, {}, f"missing metadata file {name}"
            expected[name] = (p.stat().st_size, SP.sha256_file(p))
        rp = CORPUS / ds / "ingest_report.json"
        if not rp.is_file():
            return False, {}, "missing ingest_report.json"
        expected["ingest_report.json"] = (rp.stat().st_size, SP.sha256_file(rp))
    if not expected:
        return False, {}, "no expected remote files"
    try:
        with UploadLock(LOGS / "stream_upload.lock"):
            remote = SP.RemoteStore(backend="modelscope", workers=UPLOAD_WORKERS,
                                    log_fn=lambda msg: None)
            ver = remote.verify_expected(ds, expected, exact=bool(complete))
    except Exception as exc:
        return False, {}, f"remote verify error {type(exc).__name__}: {exc}"
    ok = bool(ver.get("ok")) and ver.get("checked_files") == ver.get("expected_files")
    if complete:
        ok = ok and ver.get("exact") is True
    if not ok:
        return False, ver, f"remote verify mismatch: {json.dumps(ver)[:800]}"
    return True, ver, ""


def record_hbn_deferred(st: dict, ds: str, reason: str, snap=None,
                        ver: dict | None = None, kind: str = "deferred") -> dict:
    h = st["hbn"]
    failed = (snap or {}).get("failed_files") or {}
    rec = {
        "ds": ds,
        "at": now_iso(),
        "kind": kind,
        "reason": reason[:800],
        "failed_files": len(failed),
        "failed_sources": sorted(failed.keys())[:20],
        "checked_files": (ver or {}).get("checked_files"),
        "checked_bytes": (ver or {}).get("checked_bytes"),
        "exact": (ver or {}).get("exact"),
    }
    lst = [x for x in (h.get("deferred_releases") or []) if x.get("ds") != ds]
    lst.append(rec)
    h["deferred_releases"] = lst
    if failed:
        ent = st["datasets"][ds]
        ent["deferred_sources"] = sorted(set(ent.get("deferred_sources") or []) | set(failed))
    return rec


def _advance_hbn_pointer(st: dict, after_ds: str, *, skipped: bool = False) -> str | None:
    h = st["hbn"]
    order = h.get("order") or HBN_ORDER
    idx = int(h.get("index") or 0)
    if idx < len(order) and order[idx] == after_ds:
        idx += 1
    deferred_ds = {x.get("ds") for x in (h.get("deferred_releases") or [])}
    while idx < len(order):
        cand = order[idx]
        if st["datasets"].get(cand, {}).get("status") == "complete" or cand in deferred_ds:
            idx += 1
            continue
        break
    h["index"] = idx
    h["blocked"] = False
    h.pop("blocked_reason", None)
    h.pop("blocked_at", None)
    if idx >= len(order):
        h["current"] = None
        h["canary_passed"] = False
        deferred_ds = {x.get("ds") for x in (h.get("deferred_releases") or [])}
        h["status"] = "complete_pending_backfill" if deferred_ds else "complete"
        append_history(st, "hbn_chain_complete",
                       releases=len(h.get("verified_releases") or []),
                       deferred=sorted(deferred_ds))
        log(f"HBN CHAIN COMPLETE: {len(h.get('verified_releases') or [])} releases verified; "
            f"deferred={sorted(deferred_ds)}")
        return None
    nxt = order[idx]
    h["current"] = nxt
    h["status"] = "active"
    h["canary_passed"] = False
    ent = st["datasets"][nxt]
    if ent.get("status") not in ("complete", "deferred", "blocked"):
        ent["status"] = "queued"
        ent["canary_passed"] = False
        ent["consecutive_errors"] = 0
        ent["next_attempt_at"] = 0
    if skipped:
        append_history(st, "hbn_next_release_after_skip",
                       ds=nxt, index=idx, skipped_ds=after_ds)
        log(f"HBN NEXT RELEASE ENABLED {nxt} after skipping/deferring {after_ds}")
    else:
        append_history(st, "hbn_next_release", ds=nxt, index=idx)
        log(f"HBN NEXT RELEASE ENABLED {nxt} after {after_ds} exact remote verification")
    return nxt


def defer_partial_release(st: dict, ds: str, snap: dict) -> None:
    reason = data_failure_reason(snap) or "state status=failed_partial"
    ok_r, ver, verr = independent_remote_verify(ds, snap, complete=True)
    if not ok_r:
        block_dataset(st, ds, f"partial release remote verify failed: {verr}")
        return
    ent = st["datasets"][ds]
    failed = failed_sources(snap)
    ent["status"] = "deferred"
    ent["deferred_at"] = now_iso()
    ent["last_error"] = f"deferred: {reason}"[:1000]
    ent["batches"] = int(snap.get("batch_count") or ent.get("batches") or 0)
    ent["completed"] = len(snap.get("completed") or {})
    ent["failed"] = len(failed)
    ent["deferred_sources"] = sorted(set(ent.get("deferred_sources") or []) | set(failed))
    ent["independent_remote_verify"] = {
        "ok": ver.get("ok"),
        "exact": ver.get("exact"),
        "checked_files": ver.get("checked_files"),
        "checked_bytes": ver.get("checked_bytes"),
    }
    append_history(st, "release_deferred", ds=ds, failed=len(failed),
                   failed_sources=failed[:20], reason=reason[:300],
                   checked_files=ver.get("checked_files"),
                   checked_bytes=ver.get("checked_bytes"),
                   exact=ver.get("exact"))
    log(f"DEFERRED {ds}: state=failed_partial failed={len(failed)} "
        f"first={failed[0] if failed else ''} uploaded files exact-verified "
        f"files={ver.get('checked_files')} bytes={ver.get('checked_bytes')}; "
        "will backfill later")
    if ds in HBN_ORDER:
        record_hbn_deferred(st, ds, reason, snap, ver, kind="partial")
        h = st["hbn"]
        order = h.get("order") or HBN_ORDER
        idx = int(h.get("index") or 0)
        current = order[idx] if idx < len(order) else None
        if current == ds:
            _advance_hbn_pointer(st, ds, skipped=True)
        else:
            if h.get("current") is None:
                h["status"] = "complete_pending_backfill"
            append_history(st, "hbn_backfill_partial", ds=ds, reason=reason[:300])
            log(f"HBN BACKFILL {ds} still partial/deferred: {reason[:300]}")


def block_dataset(st: dict, ds: str, reason: str) -> None:
    ent = st["datasets"][ds]
    ent["status"] = "blocked"
    ent["blocked_at"] = now_iso()
    ent["last_error"] = reason[:1000]
    if ds in HBN_ORDER:
        h = st["hbn"]
        order = h.get("order") or HBN_ORDER
        idx = int(h.get("index") or 0)
        current = order[idx] if idx < len(order) else None
        snap = load_stream_state(ds)
        if current == ds:
            ver: dict = {}
            if snap and snap.get("shard_rows"):
                ok_v, ver, verr = independent_remote_verify(ds, snap, complete=False)
                if not ok_v:
                    h["blocked"] = True
                    h["status"] = "blocked"
                    h["blocked_reason"] = reason[:1000]
                    h["blocked_at"] = now_iso()
                    append_history(st, "blocked", ds=ds, reason=reason[:500],
                                   hbn_deferred=False, remote_verify_error=verr[:300])
                    log(f"BLOCKED {ds}: {reason[:500]} (uploaded files remote verify failed: {verr[:300]})")
                    return
            record_hbn_deferred(st, ds, reason, snap, ver, kind="blocked")
            append_history(st, "blocked", ds=ds, reason=reason[:500],
                           hbn_deferred=True,
                           checked_files=ver.get("checked_files"),
                           checked_bytes=ver.get("checked_bytes"))
            log(f"BLOCKED {ds}: {reason[:500]}; deferring and advancing HBN chain")
            _advance_hbn_pointer(st, ds, skipped=True)
            return
        record_hbn_deferred(st, ds, reason, snap, None, kind="blocked")
        if h.get("current") is None:
            h["status"] = "complete_pending_backfill"
        append_history(st, "blocked", ds=ds, reason=reason[:500],
                       hbn_deferred=True, hbn_backfill=True)
        log(f"BLOCKED {ds}: {reason[:500]} (HBN backfill; current={h.get('current')})")
        return
    append_history(st, "blocked", ds=ds, reason=reason[:500])
    log(f"BLOCKED {ds}: {reason[:500]}")


def mark_complete(st: dict, ds: str, snap: dict, remote_ver: dict | None = None) -> None:
    ent = st["datasets"][ds]
    ent["status"] = "complete"
    ent["completed_at"] = now_iso()
    ent["last_error"] = ""
    ent["batches"] = int(snap.get("batch_count") or ent.get("batches") or 0)
    ent["completed"] = len(snap.get("completed") or {})
    ent["failed"] = len(snap.get("failed_files") or {})
    ent.pop("deferred_at", None)
    accepted_excluded = []
    try:
        import stream_publish as SP
        if SP.accepted_partial_ok(snap):
            accepted = dict(snap.get("accepted_partial") or {})
            ent["accepted_partial"] = accepted
            accepted_excluded = sorted(accepted.get("excluded_sources") or [])
            ent["accepted_excluded_sources"] = accepted_excluded
    except Exception:
        pass
    if remote_ver:
        ent["independent_remote_verify"] = {
            "ok": remote_ver.get("ok"),
            "exact": remote_ver.get("exact"),
            "checked_files": remote_ver.get("checked_files"),
            "checked_bytes": remote_ver.get("checked_bytes"),
        }
    append_history(st, "complete", ds=ds, completed=ent["completed"], batches=ent["batches"],
                   accepted_excluded=len(accepted_excluded))
    log(f"COMPLETE {ds}: completed={ent['completed']} batches={ent['batches']}"
        + (f" accepted_excluded={len(accepted_excluded)}" if accepted_excluded else ""))


def current_hbn_ds(st: dict) -> str | None:
    h = st["hbn"]
    if h.get("blocked"):
        return None
    idx = int(h.get("index") or 0)
    order = h.get("order") or HBN_ORDER
    if idx >= len(order):
        return None
    return order[idx]


def lane_items(st: dict, lane: str) -> list[str]:
    if lane == "A":
        return list(A_ROTATION)
    items = list(B_ROTATION_BASE)
    hbn_ds = current_hbn_ds(st)
    if hbn_ds is not None:
        items.append(hbn_ds)
    for hbn in HBN_ORDER:
        if hbn not in items and st["datasets"].get(hbn, {}).get("backfill_override"):
            items.append(hbn)
    return items


def dataset_ready(st: dict, ds: str, running_ds: set[str], now_ts: float) -> bool:
    ent = st["datasets"][ds]
    if ent.get("status") in ("complete", "blocked", "deferred", "running"):
        return False
    if ds in running_ds:
        return False
    if ent.get("status") == "retry_wait" and now_ts < float(ent.get("next_attempt_at") or 0):
        return False
    if ds in HBN_ORDER:
        h = st["hbn"]
        if h.get("blocked"):
            return False
        if current_hbn_ds(st) == ds:
            return True
        if not ent.get("backfill_override"):
            return False
    return True


def ready_items(st: dict, lane: str, running_ds: set[str], now_ts: float) -> list[str]:
    return [ds for ds in lane_items(st, lane) if dataset_ready(st, ds, running_ds, now_ts)]


def recover_active(st: dict) -> dict:
    active: dict[str, dict] = {}
    saved = st.get("active") or {}
    for pid_s, info in saved.items():
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        proc = Path(f"/proc/{pid}")
        if not proc.exists():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().decode("utf-8", errors="replace")
        except Exception:
            cmd = ""
        ds = str(info.get("ds") or "")
        if "wave4_stream.py" in cmd and ds in cmd:
            active[str(pid)] = dict(info)
            active[str(pid)]["recovered"] = True
            st["datasets"][ds]["status"] = "running"
            log(f"recovered active worker pid={pid} ds={ds} mode={info.get('mode')}")
    return active


def launch_worker(st: dict, ds: str, lane: str, mode: str) -> tuple[dict, subprocess.Popen]:
    log_path = LOGS / f"wave4_prod_{ds}.log"
    start_offset = log_path.stat().st_size if log_path.exists() else 0
    cmd = [
        str(PY), str(DRIVER), ds,
        "--upload-backend", "modelscope",
        "--delete-raw",
        "--download-chunks", str(DOWNLOAD_CHUNKS),
        "--workers", str(UPLOAD_WORKERS),
        "--max-batches", "1",
    ]
    if mode == "hbn_canary":
        cmd += ["--max-files", "1"]
    header = (
        f"\n=== supervisor worker start {now_iso()} ds={ds} lane={lane} mode={mode} "
        f"download_chunks={DOWNLOAD_CHUNKS} workers={UPLOAD_WORKERS} ===\n"
    ).encode("utf-8")
    lf = log_path.open("ab", buffering=0)
    lf.write(header)
    lf.flush()
    proc = subprocess.Popen(
        cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        cwd=str(BASE), env=ENV,
    )
    lf.close()
    ent = st["datasets"][ds]
    ent["status"] = "running"
    ent["last_mode"] = mode
    ent["last_started"] = now_iso()
    ent["attempts"] = int(ent.get("attempts") or 0) + 1
    info = {
        "pid": proc.pid, "ds": ds, "lane": lane, "mode": mode,
        "started": time.time(), "started_at": now_iso(),
        "log": str(log_path), "start_offset": start_offset,
    }
    st["active"][str(proc.pid)] = info
    st["last_lane"] = lane
    append_history(st, "worker_start", ds=ds, mode=mode, pid=proc.pid)
    log(f"START {ds} lane={lane} mode={mode} pid={proc.pid}")
    return info, proc


def finish_worker(st: dict, active: dict, pid_s: str, rc: int) -> None:
    info = active.pop(pid_s)
    st["active"].pop(pid_s, None)
    ds = info["ds"]
    ent = st["datasets"][ds]
    log_path = Path(info["log"])
    tail = tail_from(log_path, int(info.get("start_offset") or 0))
    snap = load_stream_state(ds)
    ent["last_rc"] = int(rc)
    ent["last_finished"] = now_iso()
    if snap:
        ent["batches"] = int(snap.get("batch_count") or ent.get("batches") or 0)
        ent["completed"] = len(snap.get("completed") or {})
        ent["failed"] = len(snap.get("failed_files") or {})
    log(f"EXIT {ds} mode={info['mode']} rc={rc} completed={ent.get('completed')} "
        f"failed={ent.get('failed')} batches={ent.get('batches')}")
    fail_reason = data_failure_reason(snap)
    unexpected = report_errors_unexpected(snap)
    if snap and snap.get("status") == "failed_partial":
        defer_partial_release(st, ds, snap)
        return
    if fail_reason and unexpected:
        block_dataset(
            st, ds,
            f"data failure: {fail_reason}; unexpected report_errors={len(unexpected)}"
        )
        return
    if fail_reason and snap and int(rc) == 0:
        failed = failed_sources(snap)
        remaining = unaccounted_sources(snap)
        prev_deferred = set(ent.get("deferred_sources") or [])
        new_failed = sorted(set(failed) - prev_deferred)
        ent["deferred_sources"] = sorted(prev_deferred | set(failed))
        ent["deferred_failures"] = len(failed)
        if info["mode"] == "hbn_canary":
            has_shards = bool(snap.get("shard_rows") or [])
            if has_shards:
                pass
            elif remaining:
                if new_failed:
                    skips = int(ent.get("canary_deferred_skips") or 0) + 1
                    ent["canary_deferred_skips"] = skips
                    ent["deferred_last_source"] = new_failed[-1]
                else:
                    skips = int(ent.get("canary_deferred_skips") or 0)
                if skips <= HBN_CANARY_DEFERRED_SKIP_MAX:
                    ent["status"] = "queued"
                    ent["consecutive_errors"] = 0
                    ent["next_attempt_at"] = 0
                    ent["last_error"] = f"deferred: {fail_reason}"[:1000]
                    if new_failed:
                        append_history(st, "hbn_canary_failed_source_deferred", ds=ds,
                                       skip=skips, max_skips=HBN_CANARY_DEFERRED_SKIP_MAX,
                                       new_failed=new_failed[:5], failed=len(failed),
                                       remaining=len(remaining))
                        log(f"HBN CANARY DEFER SOURCE {ds}: "
                            f"{skips}/{HBN_CANARY_DEFERRED_SKIP_MAX} "
                            f"new_failed={new_failed[:2]} failed={len(failed)} "
                            f"remaining={len(remaining)}; continuing next source")
                    return
                block_dataset(
                    st, ds,
                    f"canary state invalid: no shard rows after {skips} "
                    f"deferred failed sources ({fail_reason})"
                )
                return
            elif snap.get("status") == "in_progress":
                ent["status"] = "queued"
                ent["consecutive_errors"] = 0
                ent["next_attempt_at"] = 0
                ent["last_error"] = f"deferred: {fail_reason}"[:1000]
                if new_failed:
                    append_history(st, "hbn_canary_failed_source_deferred", ds=ds,
                                   skip=int(ent.get("canary_deferred_skips") or 0),
                                   failed=len(failed), remaining=0,
                                   new_failed=new_failed[:5])
                return
        else:
            if remaining or snap.get("status") == "in_progress":
                ent["status"] = "queued"
                ent["consecutive_errors"] = 0
                ent["next_attempt_at"] = 0
                ent["last_error"] = f"deferred: {fail_reason}"[:1000]
                if new_failed:
                    append_history(st, "failed_sources_deferred", ds=ds,
                                   new_failed=new_failed[:5], failed=len(failed),
                                   remaining=len(remaining), reason=fail_reason[:300])
                    log(f"DEFER SOURCES {ds}: failed={len(failed)} "
                        f"new={new_failed[:2]} remaining={len(remaining)}; "
                        "continuing other sources")
                return
    if rc != 0:
        err_lines = [
            ln.strip() for ln in tail.splitlines()
            if any(k in ln for k in ("Error", "Exception", "Traceback", "FAIL ", "refusing", "failed"))
        ]
        sample = " | ".join(err_lines[-4:])[:900] if err_lines else tail[-600:]
        ent["consecutive_errors"] = int(ent.get("consecutive_errors") or 0) + 1
        n_err = ent["consecutive_errors"]
        if n_err <= MAX_RETRIES:
            delay = RETRY_DELAYS[min(n_err - 1, len(RETRY_DELAYS) - 1)]
            ent["status"] = "retry_wait"
            ent["next_attempt_at"] = time.time() + delay
            ent["last_error"] = sample
            append_history(st, "retry_wait", ds=ds, attempt=n_err, delay=delay, sample=sample[:300])
            log(f"RETRY_WAIT {ds} attempt={n_err}/{MAX_RETRIES} delay={delay}s sample={sample[:300]}")
        else:
            block_dataset(st, ds, f"rc={rc} after {n_err} errors: {sample}")
        return

    ent["consecutive_errors"] = 0
    ent["next_attempt_at"] = 0
    ent["last_error"] = f"deferred: {fail_reason}"[:1000] if fail_reason else ""

    if info["mode"] == "hbn_canary":
        ok_c, errs_c = verify_local_canary(ds, snap)
        if not ok_c:
            if errs_c == ["no shard rows after canary"] and canary_short_only(snap):
                skips = int(ent.get("canary_short_skips") or 0) + 1
                ent["canary_short_skips"] = skips
                if skips <= HBN_CANARY_SHORT_SKIP_MAX:
                    ent["status"] = "queued"
                    ent["consecutive_errors"] = 0
                    ent["next_attempt_at"] = 0
                    ent["last_error"] = ""
                    append_history(st, "hbn_canary_short_skip", ds=ds,
                                   skip=skips, max_skips=HBN_CANARY_SHORT_SKIP_MAX,
                                   completed=len(snap.get("completed") or {}))
                    log(f"HBN CANARY ZERO-OUTPUT SKIP {ds}: {skips}/{HBN_CANARY_SHORT_SKIP_MAX} "
                        "source(s) policy-excluded record_too_short or QC_REJECTED no_qc_windows; "
                        "advancing to next source")
                    return
                block_dataset(
                    st, ds,
                    f"canary state invalid: no shard rows after {skips} "
                    "zero-output sources"
                )
                return
            block_dataset(st, ds, f"canary state invalid: {'; '.join(errs_c)}")
            return
        ok_r, ver, verr = independent_remote_verify(ds, snap, complete=False)
        if not ok_r:
            block_dataset(st, ds, f"canary remote verify failed: {verr}")
            return
        ent["canary_passed"] = True
        ent["canary_short_skips"] = 0
        ent["canary_deferred_skips"] = 0
        ent["canary_verified_at"] = now_iso()
        ent["canary_remote_verify"] = {
            "ok": ver.get("ok"),
            "checked_files": ver.get("checked_files"),
            "expected_files": ver.get("expected_files"),
            "checked_bytes": ver.get("checked_bytes"),
        }
        st["hbn"]["canary_passed"] = True
        st["hbn"]["canary_ds"] = ds
        append_history(st, "hbn_canary_passed", ds=ds,
                       checked_files=ver.get("checked_files"),
                       checked_bytes=ver.get("checked_bytes"))
        log(f"HBN CANARY PASSED {ds}: remote batch verified "
            f"files={ver.get('checked_files')} bytes={ver.get('checked_bytes')}")
        if snap and snap.get("status") == "complete":
            _complete_hbn_release(st, ds, snap)
        else:
            ent["status"] = "queued"
        return

    if snap and snap.get("status") == "complete":
        ok_c, errs_c = verify_local_complete(ds, snap)
        if not ok_c:
            block_dataset(st, ds, f"completion state invalid: {'; '.join(errs_c)}")
            return
        if ds in HBN_ORDER:
            _complete_hbn_release(st, ds, snap)
        else:
            mark_complete(st, ds, snap)
        return

    if ds in HBN_ORDER and not ent.get("canary_passed"):
        block_dataset(st, ds, "HBN release produced batches without passed canary")
        return

    if ds not in HBN_ORDER and not ent.get("canary_passed"):
        if snap and int(snap.get("batch_count") or 0) >= 1 and len(snap.get("completed") or {}) >= 1:
            ent["canary_passed"] = True
            ent["first_batch_verified_at"] = now_iso()
            append_history(st, "first_batch_ok", ds=ds,
                           completed=len(snap.get("completed") or {}),
                           batches=snap.get("batch_count"))
            log(f"FIRST BATCH OK {ds}: completed={len(snap.get('completed') or {})} "
                f"batches={snap.get('batch_count')}")
        else:
            block_dataset(st, ds, "no progress after first batch")
            return
    ent["status"] = "queued"
    append_history(st, "batch_done", ds=ds,
                   completed=len((snap or {}).get("completed") or {}),
                   batches=int((snap or {}).get("batch_count") or 0))
    log(f"BATCH DONE {ds}: completed={ent.get('completed')} batches={ent.get('batches')}")


def _complete_hbn_release(st: dict, ds: str, snap: dict) -> None:
    ok_r, ver, verr = independent_remote_verify(ds, snap, complete=True)
    if not ok_r:
        block_dataset(st, ds, f"HBN release remote exact verify failed: {verr}")
        return
    mark_complete(st, ds, snap, remote_ver=ver)
    h = st["hbn"]
    if ds not in [x.get("ds") for x in h.get("verified_releases", [])]:
        h.setdefault("verified_releases", []).append({
            "ds": ds, "at": now_iso(), "ok": True,
            "checked_files": ver.get("checked_files"),
            "checked_bytes": ver.get("checked_bytes"),
            "exact": ver.get("exact"),
        })
    h["deferred_releases"] = [
        x for x in (h.get("deferred_releases") or []) if x.get("ds") != ds
    ]
    st["datasets"][ds].pop("backfill_override", None)
    order = h.get("order") or HBN_ORDER
    idx = int(h.get("index") or 0)
    current = order[idx] if idx < len(order) else None
    if current == ds:
        _advance_hbn_pointer(st, ds, skipped=False)
        return
    append_history(st, "hbn_backfill_complete", ds=ds,
                   checked_files=ver.get("checked_files"),
                   checked_bytes=ver.get("checked_bytes"),
                   exact=ver.get("exact"))
    log(f"HBN BACKFILL COMPLETE {ds}: release exact remote verified after chain passed it "
        f"(files={ver.get('checked_files')} bytes={ver.get('checked_bytes')})")
    deferred_ds = {x.get("ds") for x in (h.get("deferred_releases") or [])}
    all_complete = all(
        st["datasets"].get(x, {}).get("status") == "complete" for x in order
    )
    if all_complete and not deferred_ds:
        h["current"] = None
        h["status"] = "complete"
        h["canary_passed"] = False
        append_history(st, "hbn_chain_complete",
                       releases=len(h.get("verified_releases") or []), deferred=[])
        log(f"HBN CHAIN COMPLETE after backfill {ds}: "
            f"{len(h.get('verified_releases') or [])} releases verified")
    elif h.get("current") is None and deferred_ds:
        h["status"] = "complete_pending_backfill"


def pick_lane(st: dict, active: dict, running_ds: set[str], now_ts: float) -> str | None:
    ready_a = ready_items(st, "A", running_ds, now_ts)
    ready_b = ready_items(st, "B", running_ds, now_ts)
    if not ready_a and not ready_b:
        return None
    if ready_a and ready_b:
        a_active = sum(1 for e in active.values() if e.get("lane") == "A")
        b_active = sum(1 for e in active.values() if e.get("lane") == "B")
        if a_active < b_active:
            return "A"
        if b_active < a_active:
            return "B"
        return "A" if st.get("last_lane") == "B" else "B"
    return "A" if ready_a else "B"


def pick_dataset(st: dict, lane: str, running_ds: set[str], now_ts: float) -> str | None:
    items = lane_items(st, lane)
    ready = set(ready_items(st, lane, running_ds, now_ts))
    if not ready:
        return None
    ptr = int((st.get("pointers") or {}).get(lane, 0)) % max(1, len(items))
    for offset in range(len(items)):
        idx = (ptr + offset) % len(items)
        ds = items[idx]
        if ds in ready:
            st.setdefault("pointers", {})[lane] = (idx + 1) % len(items)
            return ds
    return None


def summarize(st: dict) -> str:
    counts: dict[str, int] = {}
    for ent in st["datasets"].values():
        counts[ent["status"]] = counts.get(ent["status"], 0) + 1
    blocked = [ds for ds, e in st["datasets"].items() if e["status"] == "blocked"]
    deferred = [ds for ds, e in st["datasets"].items() if e["status"] == "deferred"]
    complete = [ds for ds, e in st["datasets"].items() if e["status"] == "complete"]
    h = st["hbn"]
    hbn_deferred = [x.get("ds") for x in (h.get("deferred_releases") or [])]
    return (
        f"status_counts={counts} complete={len(complete)} blocked={blocked} "
        f"deferred={deferred} hbn_deferred={hbn_deferred} "
        f"hbn_index={h.get('index')}/{len(h.get('order') or HBN_ORDER)} "
        f"hbn_current={h.get('current')} hbn_blocked={h.get('blocked')} "
        f"hbn_status={h.get('status')} "
        f"free={free_bytes()/1e9:.1f}GB active={list(st.get('active').keys())}"
    )


def main() -> int:
    global STOP, LAST_THROTTLE_LOG
    SUP_LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = SUP_LOCK.open("a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another wave4 supervisor holds {SUP_LOCK}", flush=True)
        return 2
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(f"{os.getpid()}\n")
    lock_fh.flush()

    def _stop(signum, frame):
        global STOP
        STOP = True
        log(f"signal {signum}: supervisor stop requested; active workers will be awaited")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    if not DRIVER.is_file():
        log(f"missing driver {DRIVER}")
        return 2
    if not PY.is_file():
        log(f"missing python {PY}")
        return 2
    st = load_state()
    active = recover_active(st)
    st["active"] = {pid: {k: v for k, v in info.items() if k != "proc"}
                    for pid, info in active.items()}
    log(f"supervisor start pid={os.getpid()} workers={WORKERS} "
        f"download_chunks={DOWNLOAD_CHUNKS} upload_workers={UPLOAD_WORKERS} "
        f"free={free_bytes()/1e9:.1f}GB")
    log(f"initial {summarize(st)}")
    save_state(st)

    procs: dict[str, subprocess.Popen] = {}
    for pid_s, info in active.items():
        if info.get("recovered"):
            # Cannot poll a non-child process; wait for /proc disappearance.
            procs[pid_s] = None  # type: ignore[assignment]

    last_heartbeat = 0.0
    while True:
        now_ts = time.time()
        for pid_s, info in list(active.items()):
            proc = procs.get(pid_s)
            rc = None
            if proc is None:
                if not Path(f"/proc/{pid_s}").exists():
                    rc = 0
            else:
                rc = proc.poll()
            if rc is not None:
                finish_worker(st, active, pid_s, int(rc))
                procs.pop(pid_s, None)
                save_state(st)

        if STOP:
            if not active:
                log("supervisor stopped with no active workers")
                save_state(st)
                return 0
            time.sleep(2)
            continue

        running_ds = {e["ds"] for e in active.values()}
        while len(active) < WORKERS:
            free = free_bytes()
            if free < MIN_FREE_BYTES:
                if now_ts - LAST_THROTTLE_LOG >= 60:
                    log(f"disk throttle: free={free/1e9:.2f}GB < {MIN_FREE_BYTES/1e9:.0f}GB; "
                        f"not starting new worker")
                    LAST_THROTTLE_LOG = now_ts
                break
            lane = pick_lane(st, active, running_ds, now_ts)
            if lane is None:
                break
            ds = pick_dataset(st, lane, running_ds, now_ts)
            if ds is None:
                break
            mode = "hbn_canary" if (
                ds in HBN_ORDER and not st["datasets"][ds].get("canary_passed")
            ) else "batch"
            try:
                info, proc = launch_worker(st, ds, lane, mode)
            except Exception as exc:
                block_dataset(st, ds, f"spawn failed: {type(exc).__name__}: {exc}")
                save_state(st)
                break
            pid_s = str(info["pid"])
            active[pid_s] = info
            procs[pid_s] = proc
            save_state(st)
            running_ds = {e["ds"] for e in active.values()}

        if now_ts - last_heartbeat >= 300:
            log(f"heartbeat {summarize(st)}")
            save_state(st)
            last_heartbeat = now_ts

        if not active:
            pending_retry = False
            for ent in st["datasets"].values():
                if ent.get("status") == "retry_wait":
                    if now_ts < float(ent.get("next_attempt_at") or 0):
                        pending_retry = True
                        break
            ready_any = bool(
                ready_items(st, "A", set(), now_ts)
                or ready_items(st, "B", set(), now_ts)
            )
            if not ready_any and not pending_retry:
                log(f"supervisor finished all schedulable work: {summarize(st)}")
                save_state(st)
                return 0
            if ready_any and free_bytes() < MIN_FREE_BYTES:
                time.sleep(5)
                continue
        time.sleep(2)


if __name__ == "__main__":
    raise SystemExit(main())
