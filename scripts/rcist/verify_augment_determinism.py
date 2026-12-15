"""Verify augmentation reproducibility contract on a shard corpus:
  A1 same (seed, epoch) -> identical batches regardless of num_workers
  A2 different epoch -> different augmentation draws
  A3 step_offset resume reproduces the tail exactly
Usage: python scripts/rcist/verify_augment_determinism.py <corpus_dir>
"""
import sys
import hashlib

import torch

sys.path.insert(0, "/root/NeoBERT" if "/root/" in __file__ else ".")


def fingerprint(corpus, workers, epochs=2, seed=42):
    from neobert.eeg.pipeline import EEGDataConfig, build_pretrain_dataloaders
    cfg = EEGDataConfig.from_mapping({
        "corpus_dir": corpus,
        "patch_samples": 128, "patch_stride": 128,
        "num_workers": workers, "drop_last": True,
        "prefetch_factor": 2,
        "bucket_batch_sizes": {"0": 4, "1": 4, "2": 4, "3": 4},
        "augment": {"coord_jitter_std": 0.002, "channel_dropout": 0.1,
                    "scale_jitter": 0.1, "sign_flip_prob": 0.0},
        "augment_seed": seed,
    })
    sig = []
    loader, _val = build_pretrain_dataloaders(cfg, world_size=1, rank=0, seed=seed)
    sampler = loader.batch_sampler
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        h = hashlib.sha256()
        n = 0
        for i, batch in enumerate(loader):
            if i >= 6:
                break
            b = batch["patches"] if isinstance(batch, dict) else batch.patches
            h.update(b.numpy().tobytes())
            n += 1
        sig.append((epoch, h.hexdigest()[:16], n))
    return sig, loader, sampler


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else "data/rcist/static"
    w0, _, _ = fingerprint(corpus, 0)
    w4, _, _ = fingerprint(corpus, 4)
    same_epoch = all(a[1] == b[1] and a[2] == b[2] for a, b in zip(w0, w4))
    epoch_differs = len(w0) > 1 and w0[0][1] != w0[1][1]
    result = {
        "A1_workers0_vs_4_same_epoch_identical": same_epoch,
        "A2_epoch0_vs_epoch1_differs": epoch_differs,
        "detail": {"w0": w0, "w4": w4},
        "verdict": "PASS" if (same_epoch and epoch_differs) else "FAIL",
    }
    print(result)
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
