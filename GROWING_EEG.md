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

**Manifest-last publication protocol:** `build_meta.json` is the commit
marker and is always published strictly AFTER all shard payloads, per-shard
manifests, global tables (`shard_index`, `recordings`, `splits.json`) and
`ingest_report.json` are already uploaded and verified remotely:

1. `payload` phase: shard `.bin` payloads and per-shard manifests.
2. `metadata` phase: global index/recordings/splits tables and `ingest_report.json`.
3. `manifest` phase (last commit): `build_meta.json` alone. Before this phase,
   phases 1-2 are verified on the remote (file presence + byte sizes); if any
   file is missing/mismatched, upload aborts without publishing `build_meta.json`.

`preparer/ms_upload.py`, `preparer/ms_upload_corpus.py` and
`preparer/ms_helper.py upload` all use this protocol; CLI equivalent:

```bash
python -m neobert.eeg.shard_catalog upload \
  --root /path/to/corpus/<dataset> --repo-id luyanaa/Data \
  --path-in-repo corpus/<dataset> --workers 4
```

Pre-upload validation refuses partial/interrupted markers, non-`ok`
`ingest_report.json`, SHA-256 mismatches on global files, or missing/mis-sized
referenced shard files. On the consumer side, any `corpus/<dataset>` content
without a visible `build_meta.json` (local mirror or remote tree) and any root
whose `build_meta.json` exists but referenced files are not yet visible at the
pinned revision are reported in `pending` (`status: pending`, `retryable: true`)
and never admitted.
For mixed-split datasets the catalog emits separate `train` and `val`
descriptors. Each dataset in `stream.growing.validation_datasets` contributes
its val split once to the fixed validation metadata (`generation = -1`); the
producer merges validation batches into one metadata row and admits configured
validation descriptors ahead of training descriptors. The fixed panel manifest
is persisted atomically in SQLite `cache_meta.validation_panel` (and in
`metadata` generation -1 `shards_json`, which bounds the validation shard set of
every published view). With `stream.validation.require_all_datasets: true`,
publication waits for **every** configured dataset. `freeze_before_training`
and `immutable_after_start` are required: dataset, subject and window IDs
and shard/manifest hashes form `validation_panel_sha256`. A different panel
requires a fresh campaign/cache, not a resume. Later validation is skipped.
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
mirror; otherwise the ModelScope HTTP API is used — anonymous by default, or
authenticated with a bearer token).

ModelScope token and redirect safety (`sources[]`):

```yaml
sources:
  - kind: modelscope_shards
    repo_id: luyanaa/Data
    # token: ...                    # explicit token (highest precedence)
    # token_env: MODELSCOPE_API_TOKEN  # env var name to read token from
    # auth:
    #   token: ...                  # nested equivalent of token
    #   trusted_domains: [modelscope.cn]
    download:
      workers: 4
      max_redirects: 10
```

- Token resolution order: `sources[].token` > `sources[].auth.token` >
  `token_env` (source or `auth`) > `MODELSCOPE_API_TOKEN` env > `MS_TOKEN` env.
- `Authorization: Bearer <token>` is attached ONLY to `https://` URLs whose
  host is in `trusted_domains` (default `modelscope.cn` dot-boundary matched,
  so `modelscope.cn.evil.com` or `evilmodelscope.cn` never receive it). Custom
  `api_base` hosts must be listed explicitly in `trusted_domains`. Cleartext
  `http://` never carries the token.
- All API and blob downloads use a hardened opener (`SafeRedirectHandler`):
  only `http`/`https` allowed (rejects `file://`, `ftp://`, etc.); cross-origin
  redirects (scheme/host/port change) strip `Authorization`/`Cookie`/token
  headers while keeping normal headers (`User-Agent`, `Range`, `Accept`);
  `https` -> `http` downgrades are refused unless explicitly enabled via
  `download.allow_insecure_redirect: true` (and still never carry credentials);
  total hops (`download.max_redirects`, default 10) and per-URL repeats are
  capped. Security violations raise non-retryable `RedirectSecurityError`.

Concurrent shard download pipeline (`sources[].download.workers`, default 1
when unset, `4` in `conf/eeg_stream_modelscope.yaml`): manifest and payload
downloads into staging run in a bounded thread pool of `workers` threads while
manifest parsing, ID allocation, manifest rewriting and SQLite admission remain
serial on the main thread in deterministic order. Worker threads never touch
SQLite; `.part` resume (`download.resume`) and retries (`download.retries`) run
inside each fetch; failures cancel queued downloads and preserve staging for
resume (`retry_wait`), keeping admission order and results identical to serial.

For a bounded single-dataset smoke or targeted campaign, restrict discovery
with `sources[].include_datasets: [ds002778]` **and** set
`stream.growing.validation_datasets: [ds002778]`; remote listing then scopes the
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

### Token-watermark prefetch (`stream.buffer`)

In addition to generation-count `max_prefetch_ahead` (which still applies as a
hard cap, alongside `quota_bytes`), the producer can gate prefetch on ready
buffer valid tokens. Validation admission is never blocked by token watermarks.

```yaml
stream:
  buffer:
    unit: valid_tokens
    min_startup_generations: 2
    patch_samples: 128
    patch_stride: 128
    startup_seconds: 1800
    low_watermark_seconds: 600
    high_watermark_seconds: 5400
    reference_tokens_per_second: 68000
    # explicit token thresholds override *_seconds conversion:
    # low_watermark_tokens: 40800000
    # high_watermark_tokens: 367200000
    # tokens_per_window: 190   # optional explicit override
```

- Startup requires the frozen panel, `min_startup_generations` and `startup_tokens`
  (or `startup_seconds` × reference rate) together. At sealed EOF only, a
  smaller nonempty training buffer suffices. Exact resume does not wait for
  another startup buffer. The example 30-minute target is **122,400,000** tokens,
  not a promise that two generations hold that much. Check the first full
  prefetch against the target before renting GPUs. Capacity conflicts fail
  rather than wait for the consumer to free space; size prefetch and quota
  together or explicitly lower the target. Budget extra disk for staging,
  checkpoints, leased views, retained generations and SQLite/WAL.
- `ready_buffer_tokens` is the sum of `valid_tokens` of complete admitted train
  generations ahead of `cache.current_generation` (persisted per generation in
  `metadata.config_json["valid_tokens"]`, computed from valid channels in each
  window mask × patch time-tokens). Match patch geometry to the trainer.
- Hysteresis gate (`_token_watermark_decision`): once `ready_buffer_tokens >=
  high_watermark_tokens` new train downloads pause (`status: buffer_paused`,
  `state: backpressure`, `buffer_paused: true`) until consumer advance drops
  `ready_buffer_tokens <= low_watermark_tokens`. Explicit token thresholds take
  precedence; otherwise `*_seconds` convert via `reference_tokens_per_second`.
- Low watermark (`ready_buffer_tokens < low_watermark_tokens`): non-validation
  descriptors are reordered so batches fitting a single logical generation and
  smaller byte footprint complete first. The chosen order is written to
  `catalog_ledger.jsonl` as `event: "prefetch_priority"` and batch plans carry a
  `token_buffer` context block; replay still replays `batch_plan` entries in
  their original admission order on a fresh cache.
- `producer_admitted_valid_tokens_per_second` counts newly committed train
  data since producer start. `trainer_consumed_valid_tokens_per_second`
  counts all draws across ranks; `fresh_valid_tokens_per_second` counts only
  first exposure of each window UID, including across resume. The remainder
  is `repeat_valid_tokens_per_second`. `buffer_remaining_seconds` uses the
  measured rate from `consumer_status.json`, or the reference rate for ETA
  only. A generation transition is not evidence of token consumption.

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
with `--set trainer.resume=true`. It reads `stream.watchdog` from the trainer's
`--stream-config` or an explicit supervisor config. Missing/stale heartbeat
(120 s) allows recovery. A live producer without progress (1800 s), or any
wait reaching 7200 s, exits nonzero. Override with `--heartbeat-timeout`,
`--no-progress-timeout`, `--supervisor-max-wait` in seconds.

For an existing checkpoint, leave `stream.watchdog` unchanged: it is part of
the training fingerprint. Set `trainer.stream_watchdog` with the same timeout
keys to change the consumer's runtime limits without changing corpus identity.
For seven-day waiting, use `no_progress_timeout_seconds: 604800` there and
pass `--no-progress-timeout 604800 --supervisor-max-wait 604800` to the supervisor.
Keep `heartbeat_timeout_seconds: 120`; idle pauses still checkpoint and hand
control to the supervisor rather than ending the campaign.

## Resume and replay

- **Resume:** keep the same `cache_dir`, `staging_dir` and trainer
  `output_dir`; the producer resumes ID counters/state and the trainer resumes
  from its checkpoint (`--set trainer.resume=true`). A paused exact resume
  polls the next cycle boundary before drawing again. Without pinning, a
  relaxed resume may instead record a `generation_jump`.
- **Durable checkpoint pin (`stream.recovery`):**
  ```yaml
  stream:
    recovery:
      pin_checkpoint_generation: true   # exact_resume: true also enables this
      exact_resume: true                # fail (StreamStateError) instead of generation_jump if pin missing
  ```
  Each checkpoint has its own immutable `snapshots/<checkpoint-id>` and SQLite
  pin. `stream_state` binds `snapshot_pin_id`, `snapshot_generation`,
  `snapshot_sha256`, `checkpoint_step` and the validation hash. Only after
  verifying the staged checkpoint and pin does `latest_checkpoint` switch.
  Expiring a checkpoint releases its pin after directory removal. Interrupting
  publication or cleanup may leave extra disk usage, not a dangling pointer.
  Resume verifies the pinned corpus and visits intervening immutable views in
  order without rewinding the live cache. Do not manually unpin retained saves.
- SQLite batch plans are authoritative. Failed catalog JSONL writes set
  `ledger_export_pending`; the next poll or restart rebuilds terminal plans.
  Replay stops at the first deferred batch, honors prefetch capacity, and
  fails on a changed admission. Authentication and unsafe redirects are fatal;
  exhausted integrity retries quarantine the batch.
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

## Independent frozen baseline and priority scheduling

`scripts/rcist/freeze_training_cache.py` prepares a disjoint baseline corpus and sealed cache from a committed primary checkpoint snapshot. It checks the committed metadata, source admission hashes and file sizes without rehashing large payloads; immutable payloads/manifests are hardlinked on the same filesystem. Source cache state, pins, validation membership and Producer remain unchanged. The private cache has its own campaign, SQLite, status, leases and exposure ledger, with `growing: false`, `eof_policy: freeze_snapshot`, exact checkpoint resume and `max_window_exposure: 4`. Hardlinks retain physical data after primary eviction; enforce the disk floor and never silently copy across filesystems.

For the isolated 5M profile use `conf/eeg_pretraining_5m_musa.yaml` and `conf/eeg_stream_5m_frozen.yaml`. Keep its corpus/cache/staging, output, L1 archive and code runtime disjoint from the primary. Launch through `scripts/rcist/priority_supervisor.py`, not a second independent training supervisor.

The priority scheduler holds an exclusive lock and adopts a live primary by tracing only its legacy CPU supervisor with Linux ptrace. A trace-stop stays frozen even when screen sends SIGCONT; primary accelerator workers and the Producer are never signalled. The host must permit this attachment: missing ptrace permission fails closed without launching the secondary or changing system security policy. Secondary launch requires a valid committed `paused_for_data` checkpoint and complete primary-worker exit. A complete new primary generation requests secondary preemption through `output_dir/stop_requested.json`; all secondary ranks commit at an optimizer boundary and publish `preempted.json`. Primary resume requires full secondary-worker exit. A timeout may reclaim only scheduler-owned secondary workers, retaining the last committed checkpoint; unresolved workers or a damaged primary checkpoint fail closed. A graceful scheduler stop detaches the adopted legacy supervisor; tracer exit also releases it without killing it. Check the scheduler's `status.json` and both consumer statuses; do not infer device exclusivity from the launcher parent exiting alone.


