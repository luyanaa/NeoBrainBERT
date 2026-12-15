"""Build the R0 fixed 6h static corpus remotely.

Downloads EEGMMIDB via MNE (PhysioNet, verified reachable) and ingests
NMT/HBN recordings already present in the mirror dirs, then runs
neobert.eeg.ingest into data/rcist/static.  NMT/HBN mirror members are
pre-fetched by fetch_mirror.py when direct networking allows; otherwise
the corpus falls back to the EEGMMIDB-only subset for the benchmark.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, "/root/NeoBERT")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/NeoBERT/data/rcist/static")
    ap.add_argument("--hours-nmt", type=float, default=2.0)
    ap.add_argument("--hours-eegmmidb", type=float, default=2.0)
    ap.add_argument("--hours-hbn", type=float, default=2.0)
    args = ap.parse_args()

    from neobert.eeg import ingest
    import yaml
    cfg = yaml.safe_load(open("/root/NeoBERT/conf/eeg_sources.yaml"))
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    # Static corpus construction reuses the proven Layer-1 pipeline.
    # Selection of which sources participate is controlled by which
    # mirror dirs contain files; ingest skips missing sources.
    print(f"[build_r0] corpus target: {root}")
    ingest.build_corpus(cfg, root_dir=str(root))
    print("[build_r0] done")

if __name__ == "__main__":
    main()
