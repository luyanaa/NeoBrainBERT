# Growing EEG stream runbook

The growing stream decouples corpus publication, cache admission and training.
The producer admits complete batches into a rolling `ShardCache`; only the
trainer publishes views with `try_advance()`.

## Mirror layout and publication

A local mirror (`source.mirror_dir`) has:

```
corpus/<dataset>/build_meta.json
corpus/<dataset>/recordings.{parquet,jsonl}
corpus/<dataset>/shard_index.{parquet,jsonl}
corpus/<dataset>/splits.json
corpus/<dataset>/manifests/...
corpus/<dataset>/shards/...
corpus/<dataset>/ingest_report.json   # optional; status must be "ok"
```

The publisher writes complete datasets there with the normal Layer-2 writer.
Datasets whose `ingest_report.json` is not `status: ok` (partial/interrupted),
or whose metadata/sizes are incomplete, are excluded from polls as `pending`.
For mixed-split datasets the catalog emits separate `train` and `val`
descriptors. Each dataset in `stream.growing.validation_datasets` contributes
its val split once to the fixed validation metadata (`generation = -1`); the
producer merges validation batches into one metadata row and admits configured
validation descriptors ahead of training descriptors. The fixed panel manifest
is persisted atomically in SQLite `cache_meta.validation_panel` (and in
`metadata` generation -1 `shards_json`, which bounds the validation shard set of
every published view) and survives restarts; later val descriptors for an
already-fixed dataset are skipped without growing the panel. Cumulative
`validation_max_bytes` caps the whole panel, not just individual batches. The
same datasets' train descriptors still become training generations (subject
leakage is rejected).

Audit before release (verifies metadata hashes and referenced file sizes, not
payload contents):

```bash
python -m neobert.eeg.shard_catalog audit --mirror data/eeg_modelscope/mirror
```

Seal a publisher snapshot atomically (`catalog/SEALED.json` contains sequence,
revision and descriptors):

```bash
python -m neobert.eeg.shard_catalog seal \
  --mirror data/eeg_modelscope/mirror --campaign eeg-pretrain-v1
# optional: --output-file /path/to/SEALED.json
```

## Producer

Use `conf/eeg_stream_modelscope.yaml` (uncomment `mirror_dir` for a local
mirror; otherwise the public ModelScope HTTP API is used without credentials).
For a bounded single-dataset smoke or targeted campaign, restrict discovery
with `sources[].include_datasets: [ds002778]`; remote listing then scopes the
tree request to `corpus/<dataset>` and downloads metadata only for selected
datasets:

```bash
python -m neobert.eeg.producer --config conf/eeg_stream_modelscope.yaml
```

The producer holds `producer.lock`, writes `cache_dir/producer_status.json`
(heartbeat, state, flat catalog/admission/growth metrics) and never advances
the consumer view. `state: idle` means a successful poll found no new work;
`finished: true` only after the sealed catalog has no pending/backlogged work.
The current real ModelScope corpus metadata (all previously inspected
`build_meta.json` files) predates `preprocess_fingerprint`, and some splits
predate `governance_fingerprint`. Without an approval entry those datasets are
quarantined (`cache_dir/growing_quarantine.jsonl`) and training will not start.
`conf/eeg_stream_modelscope.yaml` therefore enables an explicit audited
pipeline policy:

```yaml
  growing:
    approvals:
      - protocol: legacy-layer2-v2-metadata-review
        audit_ref: metadata-audit-4a721037-2026-12-24
        datasets: ['*']                      # applies only to the audited pipeline
        allow_missing_preprocess_fingerprint: true
        allow_missing_governance_fingerprint: true
        # optional, stricter pins:
        # expected_preprocess_fingerprint: <sha256>
        # expected_governance_fingerprint: <e2efd9...>
```

A future unapproved dataset is still subject to structural checks (partial or
pending `ingest_report.json`, metadata SHA-256, shard/manifest exact sizes,
geometry, global ID rewriting, split/subject leakage) and quarantined on any
failure. For per-dataset approval, replace `['*']` with the exact audited
dataset names; list them from the audit output:

```bash
python -m neobert.eeg.shard_catalog audit --mirror data/eeg_modelscope/mirror \
  | python -c "import json,sys; print(sorted({b['dataset'] for b in json.load(sys.stdin)['batches']}))"
```

If a fingerprint is present it must match the campaign policy (or the
approval's `expected_*` pin); missing fingerprints are allowed only by the
corresponding explicit allow flag.

Oversized train catalog batches are split before downloading shards into
target-sized logical sub-batches (`stream.growing.generation_target_windows`,
default derived from `generation_target_hours`; `sub_batch_max_shards` shard cap;
`split_large_batches: true` toggle). Each sub-batch is admitted by an explicit
`shard_relpaths` subset into its own logical generation sharing
`source_batch_id` and a deterministic sub-batch `batch_id`/`batch_key`, gated
per sub-batch by `stream.max_prefetch_ahead` against the consumer's published
generation. Sub-batch plans (with `shard_relpaths` and assigned `generation`)
are recorded in `catalog_ledger.jsonl`, so ledger replay reproduces identical
generations and IDs. An indivisible shard larger than `cache.quota_bytes` fails
deterministically as quarantined capacity error instead of looping in
backpressure.

## Trainer follow and supervisor

```bash
python -m neobert.eeg.train --stream-config conf/eeg_stream_modelscope.yaml \
  --set trainer.output_dir=logs/eeg_modelscope --set trainer.log_with=tensorboard
```

The CPU-only supervisor can wait for a new generation and invoke the
user-supplied trainer argv (no shell), appending `--set trainer.resume=true` on
restart:

```bash
python scripts/rcist/growing_supervisor.py \
  --cache-dir data/eeg_modelscope/cache \
  --output-dir logs/eeg_modelscope -- \
  python -m neobert.eeg.train --stream-config conf/eeg_stream_modelscope.yaml \
  --set trainer.output_dir=logs/eeg_modelscope --set trainer.log_with=tensorboard
```

The supervisor waits CPU-only for a new complete generation in the cache,
validates the committed checkpoint, and relaunches the supplied trainer argv
with `--set trainer.resume=true`.

## Resume and replay

- **Resume:** keep the same `cache_dir`, `staging_dir` and trainer
  `output_dir`; the producer resumes ID counters/state and the trainer resumes
  from its checkpoint (`--set trainer.resume=true`). When a checkpoint was
  taken at `paused_for_data` and the cache pointer is still at the checkpoint
  generation while a newer complete generation is already in cache, resume
  advances once to that complete generation before opening the loader and
  records `generation_jump` (instead of burning a cycle on stale data);
  `strict_determinism` skips this proactive advance.
- **Durable checkpoint pin (`stream.recovery`):**
  ```yaml
  stream:
    recovery:
      pin_checkpoint_generation: true   # exact_resume: true also enables this
      exact_resume: true                # fail (StreamStateError) instead of generation_jump if pin missing
  ```
  After each checkpoint is atomically published via `latest_checkpoint`, the
  cache hardlinks the consumer's exact view into `cache_dir/snapshots/checkpoint`
  and upserts one `snapshot_pins` row (with `checkpoint_step` and shard
  relpaths) in SQLite. Unlike kernel-flock `ViewLease`s these pins survive
  process exit and producer eviction: `_evict_to_quota` never unlinks pinned
  store files and raises `CachePressureError` if the irreducible working set
  exceeds quota. On resume a matching `(generation, checkpoint_step)` pin opens
  that immutable snapshot directly with exact `cycle`/`step_offset` (without
  moving the live `view` pointer); the next real `advance` returns to the live
  view. Replacing the single `checkpoint` pin on the next committed checkpoint
  releases the previous generation's pin atomically, and
  `ShardCache.release_snapshot_pin(pin_id)` frees a pin explicitly.
- **Unified starvation policy (`stream.starvation`):** growing mode no longer
  bypasses an explicit `starvation.policy` (`replay`, `bounded_replay`, `wait`,
  `stop`; `bounded_replay.after_limit` also accepts `pause` -> non-fatal
  `paused_for_data`). When `starvation.policy` is omitted in growing mode, the
  default stays elastic `wait` bounded by `growing.pause_after_idle_seconds`
  (legacy non-growing streams keep `replay` default). Producer EOF still
  overrides starvation, and `_paused_for_data` is cleared on resume/advance/
  replay.
- **Replay on a fresh cache/output:** archive
  `cache_dir/catalog_ledger.jsonl` (and `output_dir/stream_ledger.jsonl` for
  lineage) in a replay directory, point `stream.growing.replay_dir` at it, and
  use new cache/staging/output paths. The producer replays the recorded batch
  admission plans and sequence/generation assignments from the catalog ledger;
  a missing or empty ledger fails loudly. This is producer plan replay, not
  exact trainer wall-clock/pause replay — training replays whatever generations
  the consumer advances over.
