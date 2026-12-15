"""Derive conf/eeg_stream_physionet.yaml from the proven 057 config.

Per approved plan: EEGMAT (P0 low-density) + EEGMMIDB (P0 mid-density,
160Hz native -> min_sfreq relaxed to 160, resampled to 256).
Probe-heldout EEGMMIDB subjects (seed=42/105-split canonical list) are
excluded at acquisition time via the subjects whitelist so pretraining
never touches them.
"""
import yaml

PROBE_HELDOUT = [1, 3, 5, 19, 26, 28, 29, 34, 38, 39, 47, 51, 56, 57, 62,
                 80, 82, 84, 86, 104, 109]
# EEGMMIDB pretraining pool: clean subjects minus heldout
KNOWN_BAD = {88, 89, 92, 100}
POOL = [s for s in range(1, 110) if s not in KNOWN_BAD and s not in PROBE_HELDOUT]
EEGMMIDB_WHITELIST = [f"S{s:03d}" for s in POOL]

with open("conf/eeg_stream_057.yaml") as f:
    c = yaml.safe_load(f)

c["sources"] = [
    {
        "name": "eegmat",
        "dataset_id": "eegmat",
        "kind": "mne",
        "subject_regex": r"^(?P<subject>Subject[0-9]+)_",
        "reference_type": "unknown",
        "acquire": {
            "mode": "streaming",
            "kind": "physionet",
            "project_path": "eegmat/1.0.0",
            "suffixes": [".edf"],
            "mirror_dir": "data/rcist/physionet/raw/eegmat",
            "selection_seed": 57,
            "max_files": 72,
        },
    },
    {
        "name": "eegmmidb",
        "dataset_id": "eegmmidb",
        "kind": "mne",
        "subject_regex": r"^(?P<subject>S[0-9]+)R",
        "reference_type": "unknown",
        "acquire": {
            "mode": "streaming",
            "kind": "physionet",
            "project_path": "eegmmidb/1.0.0",
            "suffixes": [".edf"],
            "mirror_dir": "data/rcist/physionet/raw/eegmmidb",
            "selection_seed": 57,
            "max_files": 200,
            "subjects": EEGMMIDB_WHITELIST,
        },
    },
]

c["stream"] = {
    "cache_dir": "data/rcist/physionet/cache",
    "staging_dir": "data/rcist/physionet/staging",

    "quota_bytes": 2147483648,
    "network_quota_bytes": 1073741824,
    "raw_quota_bytes": 268435456,
    "disk_reserve_bytes": 2147483648,

    "generation_target_hours": 0.10,
    "generation_max_bytes": 33554432,
    "max_shard_bytes": 16777216,

    "validation_first": True,
    "val_target_hours": 0.10,
    "val_fraction": 0.15,
    "max_prefetch_ahead": 1,

    "manifest_format": "parquet",
    "compression": "zstd",
    "compression_delta": True,
    "continue_on_error": False,
    "skip_heldout": True,
    "subject_budget_hours": 2,
    "physical_high_watermark": 0.80,
    "physical_low_watermark": 0.65,
    "raw_staging_fraction": 0.12,

    "constraints": {
        "min_channels": 19,
        "min_sfreq": 160,
        "min_record_seconds": 15,
    },
    "preprocess": {
        "target_sfreq": 256.0,
        "window_seconds": 15.0,
        "window_stride_seconds": 15.0,
    },
    "heartbeat_interval_seconds": 10,
    "starvation": {
        "policy": "wait",
        "poll_seconds": 2,
        "producer_heartbeat_timeout": 120,
        "progress_timeout_seconds": 1800,
        "max_wait_seconds": 3600,
    },
    "cycle_budget": {
        "max_optimizer_steps": 10,
    },
    "sampling": {
        "mix_unit": "valid_tokens",
        "new_data_fraction": 0.3,
        "historical_fraction": 0.7,
        "exposure_aware": True,
        "max_window_exposure": 4,
    },
    "eof_policy": "train_to_budget",
}

with open("conf/eeg_stream_physionet.yaml", "w") as f:
    yaml.safe_dump(c, f, sort_keys=False)
print(f"written conf/eeg_stream_physionet.yaml; eegmmidb whitelist n={len(EEGMMIDB_WHITELIST)}")
