"""Derive conf/eeg_stream_rcist_r1.yaml from the proven 057 config.

Disk budget on the validation host is 18 GiB free, so quotas shrink vs
the original user-proposed values (4/3/1/4 GiB): cache 3 GiB, network
2 GiB, raw 0.75 GiB, reserve 3 GiB.  Generation cadence is unchanged.
"""
import yaml

with open("conf/eeg_stream_057.yaml") as f:
    c = yaml.safe_load(f)

s = c["stream"]
s.update({
    "cache_dir": "data/rcist/r1/cache",
    "staging_dir": "data/rcist/r1/staging",

    "quota_bytes": 3 * 1024**3,
    "network_quota_bytes": 2 * 1024**3,
    "raw_quota_bytes": int(0.75 * 1024**3),
    "disk_reserve_bytes": 3 * 1024**3,

    "generation_target_hours": 0.5,
    "generation_max_bytes": 128 * 1024**2,
    "max_shard_bytes": 32 * 1024**2,
    "val_target_hours": 0.25,
    "max_prefetch_ahead": 1,

    "eof_policy": "train_to_budget",
    "continue_on_error": False,
})

s["cycle_budget"] = {
    "max_optimizer_steps": 20,
    "max_valid_tokens": 1_000_000,
}

s["sampling"]["max_window_exposure"] = 4

for source in c["sources"]:
    if source["name"] == "nmt":
        source["acquire"]["max_files"] = 31
        source["acquire"]["mirror_dir"] = "data/rcist/r1/raw/nmt"
    elif source["name"] == "hbn_r1":
        source["acquire"]["max_files"] = 16
        source["acquire"]["mirror_dir"] = "data/rcist/r1/raw/hbn"

with open("conf/eeg_stream_rcist_r1.yaml", "w") as f:
    yaml.safe_dump(c, f, sort_keys=False)
print("written conf/eeg_stream_rcist_r1.yaml")
