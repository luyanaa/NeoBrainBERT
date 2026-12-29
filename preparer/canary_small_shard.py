#!/usr/bin/env python3
"""Empirical canary: does a corpus written with SMALL max_shard_bytes (many small
shards in one split) read back correctly via the training reader ShardedEEGDataset?"""
import os, glob, shutil
import numpy as np
from neobert.eeg.shards import ShardWriter, ShardedEEGDataset, verify_shard_corpus
from neobert.eeg.preprocess import PreprocessConfig

ROOT = "/home/debian/data/eeg_work/tmp/shard_canary"
shutil.rmtree(ROOT, ignore_errors=True)

names = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2',
         'F7','F8','T7','T8','P7','P8','Fz','Cz','Pz','Oz']
C = len(names); sfreq = 256.0; dur_s = 200; T = int(sfreq*dur_s)
rng = np.random.default_rng(0)
t = np.arange(T)/sfreq
sig = (rng.standard_normal((C, T)).astype(np.float32)*15.0
       + (5.0*np.sin(2*np.pi*10*t))[None, :].astype(np.float32))  # ~15uV noise + 10Hz alpha

PROTOCOL = PreprocessConfig(
    target_sfreq=256.0, bandpass=(0.5,45.0), highpass_before_resample=0.5,
    notch_freqs=(50.0,60.0), notch_q=30.0, filter_order=4,
    window_seconds=15.0, window_stride_seconds=15.0, max_abs_uv=500.0,
    min_std_uv=0.1, max_constant_frac=0.20, min_valid_channel_frac=0.50,
    min_valid_channels=8, allow_sparse=False)

SMALL = 400*1024  # 400KB -> forces many small shards within one split
writer = ShardWriter(root_dir=ROOT, config=PROTOCOL, max_shard_bytes=SMALL,
                     manifest_format="parquet", heldout_datasets=frozenset(),
                     heldout_subject_ids=frozenset(), skip_heldout=False)
n_written = writer.add_record(signal=sig, channel_names=names, sfreq=sfreq,
                              dataset_id="canary", subject_id="sub-01",
                              split="train", reference_type="average", coords=None)
meta = writer.finalize()
print("add_record wrote windows:", n_written)
print("finalize counts:", meta.get("counts"))

shards = sorted(glob.glob(ROOT+"/shards/train/g0000/*.bin"))
print("num train shards written (small max_shard_bytes=400KB):", len(shards))
print("shard sizes (KB):", [round(os.path.getsize(s)/1024) for s in shards])

v = verify_shard_corpus(ROOT)
print("verify windows:", v.get("counts", {}).get("windows"))

ds = ShardedEEGDataset(ROOT, split="train")  # training reader, verify=True
print("reader len:", len(ds), " (writer wrote:", n_written, ")")
ok = (len(ds) == n_written) and len(shards) > 1
for i in [0, len(ds)//2, len(ds)-1]:
    w = ds[i]
    print(f"  win[{i}]: patches={tuple(w['patches'].shape)} mean|x|={float(w['patches'].abs().mean()):.3f} subj={int(w['subject_id'])}")
print("RESULT:", "PASS - small-shard corpus reads back correctly" if ok else "CHECK")
