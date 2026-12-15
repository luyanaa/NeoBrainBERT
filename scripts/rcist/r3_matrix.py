"""R3 fault-injection campaign matrix F01-F12.

Each arm is one network/disk/process fault injected against a live producer +
trainer pair.  Acceptance is behavioral: the campaign either survives
(heartbeat, no corruption, resume to exact continuation) or fails loudly
with the contract-mandated error — silent wrongness is the failure.

Fault surface, derived from the actual ingestion path:
  acquire.py    network layer: interruption, 5xx, 4xx, corruption, ETag
  producer.py   process layer: producer crash/restart mid-generation
  cache.py      storage layer: quota pressure, partial shard, disk-full-ish
  streaming.py  consumption: trainer stall/recovery, rank skew

F01  mid-download TCP interruption        acquire: Range resume, byte-exact
F02  repeated 503 then recovery           acquire: bounded retry, no duplicate
F03  permanent 403                        acquire: exact-once failure, no retry
F04  corrupt payload (bad CRC/sha)        acquire: bounded refetch then raise
F05  ETag revision change mid-campaign    acquire: revision detected, recording redone
F06  producer kill -9 mid-generation      producer: partial generation abandoned,
                                            ids not double-allocated on restart
F07  producer restart after completion    producer: no duplicate recordings/windows
F08  cache quota pressure mid-generation  cache: rolling eviction, active gen protected
F09  trainer kill -9 mid-cycle            streaming: resume at exact step offset
F10  rank-1 skewed (delayed)              streaming: synchronized wait, no divergence
F11  network partition (source unreachable) acquire: explicit error, heartbeat continues
F12  disk near-full during admission      cache: CachePressureError, never silent shrink

Run modes:
  --fixture-only   run F01-F05 against the HTTP fixture (no GPU needed)
  --remote         drive the full matrix on the remote box (needs SSH)
"""
from __future__ import annotations

import argparse
import sys


ARMS = {
    "F01": {"layer": "acquire", "inject": "tcp_interrupt", "bytes_before_cut": 4096,
            "expect": "range_resume_byte_exact"},
    "F02": {"layer": "acquire", "inject": "http_503", "count": 3,
            "expect": "retry_then_success_no_duplicate"},
    "F03": {"layer": "acquire", "inject": "http_403",
            "expect": "exactly_one_request_permanent_failure"},
    "F04": {"layer": "acquire", "inject": "corrupt_bytes", "max_refetch": 2,
            "expect": "bounded_refetch_then_raise"},
    "F05": {"layer": "acquire", "inject": "etag_revision_change",
            "expect": "revision_detected_recording_redone"},
    "F06": {"layer": "producer", "inject": "sigkill_mid_generation",
            "expect": "partial_generation_abandoned_ids_consistent"},
    "F07": {"layer": "producer", "inject": "restart_after_completion",
            "expect": "no_duplicate_recordings_or_windows"},
    "F08": {"layer": "cache", "inject": "quota_pressure",
            "expect": "rolling_eviction_active_gen_protected"},
    "F09": {"layer": "streaming", "inject": "trainer_sigkill_mid_cycle",
            "expect": "resume_exact_step_offset"},
    "F10": {"layer": "streaming", "inject": "rank_delay",
            "expect": "synchronized_wait_no_divergence"},
    "F11": {"layer": "acquire", "inject": "blackhole_source",
            "expect": "explicit_error_heartbeat_continues"},
    "F12": {"layer": "cache", "inject": "disk_pressure",
            "expect": "cache_pressure_error_no_silent_shrink"},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-only", action="store_true")
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    if args.list or not (args.fixture_only or args.remote):
        for name, arm in ARMS.items():
            print(f"{name}  [{arm['layer']}] {arm['inject']} -> {arm['expect']}")
        return 0
    print("fixture/remote drivers are deployed per-campaign; see scripts/rcist/README", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
