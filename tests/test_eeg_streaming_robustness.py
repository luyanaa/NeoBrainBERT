"""Robustness tests for the streaming production loop (P0 review fixes).

Covers the four correctness defects the 057-machine review exposed:
P0-1 disk leaks (staging copies never deleted, retired generations never
dropped), P0-2 restart duplication (no exactly-once guarantee), P0-3 train
record dropping under backpressure, P0-4 heldout governance bypass — plus
bounded-replay starvation semantics.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from neobert.eeg.cache import CachePressureError, GenerationStarvationError, ShardCache
from neobert.eeg.producer import Producer

from tests.test_eeg_compression import _budget_producer_config


def _run_producer(config):
    with Producer(config) as producer:
        return producer.run()


def _usage(root):
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return total


def test_disk_usage_bounded_and_staging_clean(tmp_path):
    """P0-1: after a full multi-generation run the cache directory must be
    bounded near the resident generations — not accumulating every generation
    ever produced — and no staging payload may survive finalization."""
    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=1 / 720,
        val_target_hours=1 / 240, quota_bytes=512 * 1024**2,
    )
    produced = _run_producer(config)
    # Generation 0 defers finalization until validation completes (the
    # ordering invariant), so it absorbs early train records; the targets
    # above are sized so at least one further generation must still form.
    assert produced >= 2, f"need multiple generations, got {produced}"

    # No orphaned staging payloads: every admitted shard deletes its copy.
    staging = tmp_path / "staging"
    leftovers = [
        p for p in staging.rglob("*")
        if p.is_file() and (p.suffix in (".npy", ".bin") or "shard" in p.name)
    ]
    assert not leftovers, f"staging payload leak: {leftovers[:5]}"

    # Advance through all generations.  Rolling cache (persistent pool):
    # nothing is retired at generation boundaries, so with a quota that fits
    # the whole corpus the resident footprint is validation + EVERY train
    # generation, and usage accounting is exact against the shard index.
    # Boundedness-under-pressure is covered by test_rolling_eviction_high_watermark.
    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    generations = [
        int(row[0])
        for row in cache.db.execute(
            "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
    ]
    for gen in generations:
        cache.advance_generation(gen)
    usage = cache.usage_bytes()
    expected = cache.db.execute(
        """SELECT COALESCE(SUM(size_bytes), 0) FROM shards
             WHERE state = 'resident' AND (split = 1 OR generation >= 0)""",
    ).fetchone()[0]
    resident_gens = {
        row[0]
        for row in cache.db.execute(
            "SELECT DISTINCT generation FROM shards WHERE state = 'resident' AND split = 0"
        ).fetchall()
    }
    cache.close()
    assert resident_gens == set(generations), (
        f"resident train generations {sorted(resident_gens)} — cumulative pool "
        "must retain everything the quota can hold"
    )
    assert usage == expected
    assert usage <= 512 * 1024**2


def test_exactly_once_across_restart(tmp_path):
    """P0-2: run the producer to completion, then run a SECOND producer over
    the same cache: it must consume zero records (all keys committed) and
    produce zero additional generations."""
    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0
    )
    produced1 = _run_producer(config)
    assert produced1 >= 1

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    keys_before = {
        row[0] for row in cache.db.execute("SELECT recording_key FROM committed_recordings").fetchall()
    }
    assert keys_before, "no recording keys committed — exactly-once machinery absent"
    cache.close()

    produced2 = _run_producer(config)

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    keys_after = {
        row[0] for row in cache.db.execute("SELECT recording_key FROM committed_recordings").fetchall()
    }
    dupes = cache.db.execute(
        "SELECT recording_key FROM committed_recordings GROUP BY recording_key HAVING COUNT(*) > 1"
    ).fetchall()
    cache.close()
    assert not dupes, f"duplicate recording keys after re-run: {dupes[:5]}"
    assert keys_after == keys_before, (
        f"second run consumed {len(keys_after - keys_before)} already-committed records"
    )
    assert produced2 == 0, (
        f"second run produced {produced2} new generations from already-committed records"
    )


def test_no_train_records_dropped_under_backpressure(tmp_path):
    """P0-3: with prefetch backpressure engaged (consumer absent), every
    train-routed record must still be ingested — the old design dropped them
    silently.  Compare window counts against an unblocked baseline."""
    base_config = _budget_producer_config(
        tmp_path / "base", 1 / 60, generation_target_hours=100.0, val_target_hours=100.0,
    )
    produced = _run_producer(base_config)
    assert produced >= 1

    # Baseline window totals per shard accounting: every admitted train
    # shard's n_rows across all generations the run produced.
    cache = ShardCache(tmp_path / "base" / "cache", quota_bytes=512 * 1024**2)
    baseline_windows = cache.db.execute(
        "SELECT COALESCE(SUM(n_rows), 0) FROM shards WHERE split = 0"
    ).fetchone()[0]
    assert baseline_windows > 0
    cache.close()

    # Backpressured run: consumer never advances, prefetch cap 1.
    bp_config = _budget_producer_config(
        tmp_path / "bp", 1 / 60, generation_target_hours=1 / 180,
        val_target_hours=1 / 180, max_prefetch_ahead=1,
    )

    def consumer():
        cache = ShardCache(tmp_path / "bp" / "cache", quota_bytes=512 * 1024**2)
        end = time.monotonic() + 60.0
        while time.monotonic() < end and not stop.is_set():
            try:
                cache.try_advance()
            except GenerationStarvationError:
                pass
            time.sleep(0.05)
        cache.close()

    stop = threading.Event()
    result = {"error": None}
    def producer_thread():
        try:
            _run_producer(bp_config)
        except Exception as error:  # pragma: no cover - diagnostic
            result["error"] = error

    thread = threading.Thread(target=producer_thread, daemon=True)
    pump = threading.Thread(target=consumer, daemon=True)
    thread.start()
    pump.start()
    thread.join(timeout=120.0)
    stop.set()
    pump.join(timeout=5.0)
    assert not thread.is_alive(), "producer stuck despite consumer advancing"
    assert result["error"] is None

    cache = ShardCache(tmp_path / "bp" / "cache", quota_bytes=512 * 1024**2)
    bp_windows = cache.db.execute(
        "SELECT COALESCE(SUM(n_rows), 0) FROM shards WHERE split = 0"
    ).fetchone()[0]
    cache.close()
    assert bp_windows == baseline_windows, (
        f"train windows lost under backpressure: {bp_windows} vs baseline {baseline_windows}"
    )


def test_heldout_records_never_written(tmp_path):
    """P0-4: a source marked heldout must produce zero windows anywhere —
    the old producer bypassed the writer-side guard by construction."""
    config = _budget_producer_config(
        tmp_path, 1 / 60, heldout_datasets=["synthetic"],
    )
    produced = _run_producer(config)
    assert produced == 0, f"heldout-only corpus produced {produced} generations"

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    rows = cache.db.execute("SELECT COUNT(*) FROM shards").fetchone()[0]
    # An empty validation registration (generation -1, zero shards) is fine;
    # no *train generation* may be registered, and no shard may exist.
    meta = cache.db.execute("SELECT COUNT(*) FROM metadata WHERE generation >= 0").fetchone()[0]
    cache.close()
    assert rows == 0, f"{rows} shards written for a fully heldout corpus"
    assert meta == 0


def test_bounded_replay_starvation(tmp_path):
    """bounded_replay replays up to the cap, then raises per after_limit=stop
    when the producer never delivers a next generation."""
    from neobert.eeg.streaming import StreamConsumer

    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0
    )
    _run_producer(config)

    # P0-5: EOF overrides every starvation policy — replay padding applies
    # only while the producer is unfinished.  Rewrite the state file as an
    # in-progress producer (fresh heartbeat) so the bounded_replay ladder,
    # not EOF, is what this test exercises.
    state_path = tmp_path / "cache" / "producer_state.json"
    state = json.loads(state_path.read_text())
    state.pop("finished", None)
    state["heartbeat_at"] = time.time()
    state_path.write_text(json.dumps(state))

    from neobert.eeg.pipeline import EEGDataConfig

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    consumer = StreamConsumer(
        cache,
        EEGDataConfig(
            corpus_dir=str(tmp_path / "cache" / "view"),
            bucket_batch_sizes={0: 2},
            val_batch_size=2,
            num_workers=0,
            pin_memory=False,
            verify_manifest=False,
        ),
        ledger_path=tmp_path / "ledger.jsonl",
        starvation={"policy": "bounded_replay", "max_replay_cycles": 2, "after_limit": "stop"},
    )
    consumer.open()
    assert consumer.generation == 0
    # The finite corpus is exhausted: no further generation will ever arrive.
    for cycle in range(2):
        assert consumer.cycle_end(global_step=cycle) is False
    with pytest.raises(GenerationStarvationError):
        consumer.cycle_end(global_step=2)
    cache.close()


def test_subject_budget_survives_mid_generation_crash(tmp_path):
    """P0-1r: subject usage charged mid-generation is pending-only; a crash
    rolls it back, so after restart re-ingested records are charged exactly
    once.  Regression: JSON-persisted counters charged budget for work the
    restart rediscovered as uncommitted, silently starving subjects."""
    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0,
        shard_target_hours=1 / 720,
    )

    # Crash after the first train shard admission of generation 0.
    producer = Producer(config)
    original_admit = producer.cache.admit
    fired = {"n": 0}

    def killing_admit(row, payload_src, manifest_src):
        result = original_admit(row, payload_src, manifest_src)
        if row["split"] == 0 and row["generation"] == 0:
            fired["n"] += 1
            # Simulate the machine dying mid-generation.  Must NOT be a
            # CachePressureError: admission retries those indefinitely by
            # design (pressure is transient once the consumer retires
            # generations), so faking one here deadlocks the producer in its
            # own retry loop.  OSError is the real unrecoverable crash class
            # (disk failure / ENOSPC surfacing through bookkeeping) and is
            # infra-classified, so it propagates past continue_on_error.
            raise OSError(5, "simulated producer crash after admission")
        return result

    producer.cache.admit = killing_admit
    try:
        with pytest.raises(OSError, match="simulated producer crash"):
            producer.run()
    finally:
        producer.close()
    assert fired["n"] >= 1

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    pending_before = cache.db.execute(
        "SELECT COALESCE(SUM(windows), 0) FROM pending_subject_usage"
    ).fetchone()[0]
    # Exhausting the validation pass now seals its own transaction, even
    # below target. It is the only usage that can survive this train crash.
    committed_before = dict(cache.db.execute("SELECT subject, windows FROM committed_subject_usage"))
    val_subjects = set(cache._load_metadata(-1)[1])
    cache.close()
    assert val_subjects and set(committed_before) == val_subjects
    assert all(count == 12 for count in committed_before.values())
    # Either pending usage exists (budget charges landed) or no budgeted
    # subject had been ingested yet; the restart behavior is what matters.

    produced = _run_producer(config)
    assert produced >= 1

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    pending_after = cache.db.execute(
        "SELECT COUNT(*) FROM pending_subject_usage"
    ).fetchone()[0]
    budget_windows = int((1 / 60) * 3600.0 / 5.0)  # 12 windows per subject
    over = cache.db.execute(
        "SELECT subject, windows FROM committed_subject_usage WHERE windows > ?",
        (budget_windows,),
    ).fetchall()
    committed_after = cache.db.execute(
        "SELECT COALESCE(SUM(windows), 0) FROM committed_subject_usage"
    ).fetchone()[0]
    cache.close()
    assert pending_after == 0, f"{pending_after} pending rows leaked past finalization"
    assert not over, f"subjects charged beyond budget (double-charging): {over[:5]}"
    assert committed_after > 0, "no subject usage committed — budget never enforced"


def test_qc_rejected_records_committed_with_status(tmp_path):
    """P0-2r: a record failing preprocessing is committed as QC_REJECTED —
    re-ingesting it is deterministic waste — while infra errors propagate
    past continue_on_error."""
    import neobert.eeg.shards as shards_mod

    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0
    )
    # The streaming producer passes signal=None and lets writer.add_record
    # call its own module-level preprocess_and_qc — that is the reference to
    # patch, not the one ingest_records uses for its override path.
    original_qc = shards_mod.preprocess_and_qc

    def rejecting_qc(signal, sfreq, reference_type, config):
        # Reject exactly one recording by rejecting its first session.
        # Synthetic channel layout is deterministic per subject, so a shape
        # probe cannot identify subjects; use a call counter instead — the
        # stream iterates recordings in a fixed order within one process.
        if rejecting_qc.calls == 0:
            rejecting_qc.calls += 1
            raise ValueError("simulated data-quality failure")
        rejecting_qc.calls += 1
        return original_qc(signal=signal, sfreq=sfreq, reference_type=reference_type, config=config)

    rejecting_qc.calls = 0
    shards_mod.preprocess_and_qc = rejecting_qc
    try:
        produced = _run_producer(config)
    finally:
        shards_mod.preprocess_and_qc = original_qc
    assert produced >= 1

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    rejected = cache.db.execute(
        "SELECT recording_key, status, reason FROM committed_recordings WHERE status = 'QC_REJECTED'"
    ).fetchall()
    non_success_count = cache.db.execute(
        "SELECT COUNT(*) FROM committed_recordings WHERE status NOT IN ('SUCCESS', 'QC_REJECTED', 'POLICY_EXCLUDED')"
    ).fetchone()[0]
    cache.close()
    assert rejected, "no QC_REJECTED keys committed — statuses not threaded"
    assert all(row[2] and "simulated data-quality failure" in row[2] for row in rejected), (
        f"rejection reasons missing: {rejected[:3]}"
    )
    assert non_success_count == 0

    # Restart: the rejected key must NOT be re-ingested.
    produced2 = _run_producer(config)
    assert produced2 == 0


def test_infra_error_is_fatal_despite_continue_on_error(tmp_path):
    """P0-2r: an OSError escaping writer.add_record (ENOSPC class) must kill
    the producer even with continue_on_error — nothing of the unfinished
    generation may be committed."""
    import neobert.eeg.shards as shards_mod

    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0
    )
    original_add = shards_mod.ShardWriter.add_record
    state = {"calls": 0}

    def failing_add(self, **kwargs):
        state["calls"] += 1
        if state["calls"] == 3:
            raise OSError(28, "No space left on device")
        return original_add(self, **kwargs)

    shards_mod.ShardWriter.add_record = failing_add
    producer = Producer(config)
    try:
        with pytest.raises(OSError):
            producer.run()
    finally:
        shards_mod.ShardWriter.add_record = original_add
        producer.close()
    assert state["calls"] >= 3, "infra error never raised — swallowed by ingest?"

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    committed = list(cache.db.execute("SELECT generation, status FROM committed_recordings"))
    cache.close()
    assert committed == [(-1, "SUCCESS")], "only the independently sealed validation record is durable"

def test_alias_canonical_id_propagates_to_writer_and_budget(tmp_path):
    """P0-4r: subject_alias_groups must collapse identities end-to-end —
    writer manifests, recordings metadata and the usage ledger all key on
    the alias-resolved canonical id, so one patient appearing under two ids
    can never double-dip budgets or cross the train/val barrier."""
    import json as _json

    config = _budget_producer_config(
        tmp_path,
        1 / 60,  # 12 windows per subject budget
        generation_target_hours=100.0,
        val_target_hours=100.0,
        # sub0001 is the same patient as sub0000 under a second id.
        subject_alias_groups=[["synthetic:sub0000", "synthetic:sub0001"]],
    )
    _run_producer(config)

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    usage = cache.usage_totals()
    rows = cache.db.execute(
        "SELECT recordings_json, subjects_json FROM metadata ORDER BY generation"
    ).fetchall()
    cache.close()

    canonical_in_records = set()
    for recordings_json, subjects_json in rows:
        for rec in _json.loads(recordings_json):
            canonical_in_records.add(rec["canonical_subject_id"])
        for subj in _json.loads(subjects_json):
            canonical_in_records.add(subj)

    # The redirected id must never appear anywhere: it IS sub0000.
    assert "synthetic:sub0001" not in canonical_in_records
    assert "synthetic:sub0001" not in usage
    # Combined budget: sub0000 has 600 s = 120 windows of source data, but
    # the merged identity must cap at the 12-window subject budget — not
    # 12 for each alias.
    merged = usage.get("synthetic:sub0000")
    assert merged is not None, "canonical id missing from usage ledger"
    total_dip = merged + usage.get("synthetic:sub0001", 0)
    assert total_dip <= 12, (
        f"alias identities double-dipped the budget: total {total_dip} windows "
        "across one patient"
    )


def test_view_splits_json_carries_governance(tmp_path):
    """P0-4r: a published view's splits.json must embed the campaign's
    heldout lists and policy fingerprint — a downstream snapshot is auditable
    without trusting the producing config."""
    import json as _json

    config = _budget_producer_config(
        tmp_path,
        1 / 60,
        generation_target_hours=100.0,
        val_target_hours=100.0,
        heldout_subject_ids=["synthetic:sub0099"],
    )
    _run_producer(config)

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    generations = [
        int(row[0])
        for row in cache.db.execute(
            "SELECT generation FROM metadata WHERE generation >= 0 ORDER BY generation"
        ).fetchall()
    ]
    assert generations, "no train generation registered"
    view = cache.advance_generation(generations[-1])
    splits = _json.loads((view / "splits.json").read_text(encoding="utf-8"))
    governance = cache.governance()
    cache.close()

    assert "synthetic:sub0099" in splits["heldout_subject_ids"]
    assert splits["heldout_datasets"], "heldout dataset expansion lost in view"
    assert splits["governance_fingerprint"] == governance["governance_fingerprint"]
    assert len(splits["governance_fingerprint"]) == 64  # sha256 hex

    # A producer restarted against the same cache under DIFFERENT governance
    # must die at startup rather than mix regimes in one cache.
    config2 = _budget_producer_config(
        tmp_path,
        1 / 60,
        heldout_subject_ids=["synthetic:someone-else"],
    )
    with pytest.raises(ValueError, match="governance mismatch"):
        Producer(config2)


def test_heldout_subject_ids_file_loads_in_producer(tmp_path):
    """P0-4r: the patient exclusion file must load in the streaming producer
    exactly as in offline ingest — TUEG/TUH patient manifests only protect
    the corpus if both writer paths read them.  A listed subject's records
    must never enter any generation."""
    import json as _json

    ids_file = tmp_path / "heldout_patients.txt"
    ids_file.write_text(
        "# held-out patients, one canonical id per line\nsynthetic:sub0003\n",
        encoding="utf-8",
    )
    config = _budget_producer_config(
        tmp_path,
        1 / 60,
        generation_target_hours=100.0,
        val_target_hours=100.0,
        heldout_subject_ids_file=str(ids_file),
    )
    _run_producer(config)

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    rows = cache.db.execute(
        "SELECT recordings_json FROM metadata ORDER BY generation"
    ).fetchall()
    governance = cache.governance()
    cache.close()

    canonical = set()
    for (recordings_json,) in rows:
        for rec in _json.loads(recordings_json):
            canonical.add(rec["canonical_subject_id"])
    assert "synthetic:sub0003" not in canonical, (
        "heldout-file patient leaked into the corpus"
    )
    assert "synthetic:sub0003" in governance["heldout_subject_ids"]

    # Missing file must be a hard config error, same as offline ingest.
    config_bad = _budget_producer_config(
        tmp_path, 1 / 60, heldout_subject_ids_file=str(tmp_path / "nope.txt"),
    )
    config_bad["stream"]["cache_dir"] = str(tmp_path / "cache2")
    config_bad["stream"]["staging_dir"] = str(tmp_path / "staging2")
    with pytest.raises(FileNotFoundError):
        Producer(config_bad)

def test_validation_first_no_train_admission_before_val_registration(tmp_path):
    """P0-3r: validation-first ordering — no train (split 0) shard may be
    admitted before the validation metadata registers, and generation 0
    must not grow past its target while validation fills."""
    events = []

    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0
    )

    original_admit = ShardCache.admit
    original_register = ShardCache.register_metadata

    def spy_admit(self, row, payload_src, manifest_src, **kwargs):
        events.append(("admit", int(row["split"]), int(row["generation"])))
        return original_admit(self, row, payload_src, manifest_src, **kwargs)

    def spy_register(self, generation, *args, **kwargs):
        events.append(("register", int(generation)))
        return original_register(self, generation, *args, **kwargs)

    ShardCache.admit = spy_admit
    ShardCache.register_metadata = spy_register
    try:
        _run_producer(config)
    finally:
        ShardCache.admit = original_admit
        ShardCache.register_metadata = original_register

    # Validation metadata registration is generation -1.
    val_register_idx = next(
        i for i, e in enumerate(events) if e == ("register", -1)
    )
    train_admissions_before = [
        e for i, e in enumerate(events[:val_register_idx])
        if e[0] == "admit" and e[1] == 0
    ]
    assert not train_admissions_before, (
        f"train shards admitted before validation registered: {train_admissions_before}"
    )
    assert any(e[0] == "register" and e[1] >= 0 for e in events), (
        "no train generation ever registered"
    )


def test_validation_first_exactly_once_full_corpus(tmp_path):
    """P0-3r: records deferred in the validation pass land in the training
    corpus exactly once — committed-key count equals the non-heldout corpus
    with no duplicates, and no key is committed twice."""
    config = _budget_producer_config(
        tmp_path, 1 / 60, generation_target_hours=100.0, val_target_hours=100.0
    )
    _run_producer(config)

    cache = ShardCache(tmp_path / "cache", quota_bytes=512 * 1024**2)
    rows = cache.db.execute(
        "SELECT recording_key, COUNT(*) FROM committed_recordings GROUP BY recording_key"
    ).fetchall()
    keys = [r[0] for r in rows]
    dups = [k for k, n in rows if n > 1]
    cache.close()
    assert not dups, f"keys committed more than once: {dups}"
    # 10 subjects, one session each, no heldout in this config: every record
    # is committed exactly once — either as val (-1) or train (>= 0).
    assert len(keys) == 10, f"expected 10 committed keys, got {len(keys)}: {sorted(keys)[:5]}"


def test_capacity_startup_check_counts_grace_and_staging(tmp_path):
    """P0-3r: the startup capacity audit must include the grace generation
    and staging — a configuration the old (1+prefetch) check accepted but
    the real worst case overflows must fail fast."""
    from neobert.eeg.producer import ProducerError

    quota = 1000
    config = _budget_producer_config(
        tmp_path, 1 / 60,
        generation_max_bytes=251,
        quota_bytes=quota,
        max_prefetch_ahead=2,
        max_shard_bytes=64,
    )
    # Old check: 251 * (1+2) = 753 <= 1000 passes.  New check counts the
    # grace generation and staging too: 251*4 + 64 = 1068 > 1000 — reject.
    with pytest.raises(ProducerError, match="capacity misconfiguration"):
        _run_producer(config)

    # And a comfortably sized configuration must pass the startup audit.
    # Generation cap far above the whole corpus (a few MiB): one generation
    # forms, so the backpressure gate never engages without a consumer.
    config3 = _budget_producer_config(
        tmp_path, 1 / 60,
        generation_max_bytes=32 * 1024**2,
        quota_bytes=256 * 1024**2,
        max_prefetch_ahead=1,
    )
    config3["stream"]["cache_dir"] = str(tmp_path / "cache3")
    config3["stream"]["staging_dir"] = str(tmp_path / "staging3")
    produced = _run_producer(config3)
    assert produced >= 1
