#!/usr/bin/env python3
"""Scan a mirror dir for unreadable/corrupt EEG files (head+mid+tail reads),
quarantine them to mirrors_quarantine/<ds>/ with a QUARANTINE.txt that
batch.py respects (no re-download). Usage: python scan_quarantine.py <mirror_rel_dir> <ds>
"""
import json
import re
import shutil
import sys
import warnings
import logging
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

WORK = Path("/home/debian/data/eeg_work")


def main():
    mirror_rel, ds = sys.argv[1], sys.argv[2]
    mirror = WORK / "mirrors" / mirror_rel
    qdir = WORK / "mirrors_quarantine" / ds
    qdir.mkdir(parents=True, exist_ok=True)

    import mne
    suffixes = {".edf", ".bdf", ".vhdr", ".set", ".gdf", ".fif", ".cnt"}
    files = sorted(p for p in mirror.rglob("*") if p.suffix.lower() in suffixes)
    log = print
    log(f"scanning {len(files)} files in {mirror}")
    bad = []
    for i, p in enumerate(files):
        try:
            suf = p.suffix.lower()
            if suf == ".edf":
                raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
            elif suf == ".bdf":
                raw = mne.io.read_raw_bdf(p, preload=False, verbose="ERROR")
            elif suf == ".vhdr":
                raw = mne.io.read_raw_brainvision(p, preload=False, verbose="ERROR")
            elif suf == ".set":
                raw = mne.io.read_raw_eeglab(p, preload=False, verbose="ERROR")
            elif suf == ".gdf":
                raw = mne.io.read_raw_gdf(p, preload=False, verbose="ERROR")
            elif suf == ".fif":
                raw = mne.io.read_raw_fif(p, preload=False, verbose="ERROR")
            else:
                raw = mne.io.read_raw_cnt(p, preload=False, verbose="ERROR")
            n = raw.n_times
            if n == 0:
                raise ValueError("empty recording")
            if p.stat().st_size < 200 * 1024 * 1024:
                raw.load_data()  # full read: catches truncation anywhere
            else:
                _ = raw.get_data(start=0, stop=min(500, n))
                mid = n // 2
                _ = raw.get_data(start=mid, stop=min(n, mid + 500))
                _ = raw.get_data(start=max(0, n - 500), stop=n)
        except Exception as e:
            bad.append((p, f"{type(e).__name__}: {str(e)[:120]}"))
        if (i + 1) % 100 == 0:
            log(f"  {i+1}/{len(files)} scanned, {len(bad)} bad so far")
    log(f"scan done: {len(bad)} bad / {len(files)}")
    rels = []
    for p, err in bad:
        log(f"BAD: {p.relative_to(mirror)} | {err}")
        # file-level quarantine: the bad file + same-stem sidecars only
        rel = p.relative_to(mirror)
        targets = [p]
        for sfx in (".fdt", ".eeg", ".vmrk", ".dat"):
            sib = p.with_suffix(sfx)
            if sib.exists():
                targets.append(sib)
        for t in targets:
            trel = t.relative_to(mirror)
            dest = qdir / trel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest.unlink()
            shutil.move(str(t), str(dest))
            rels.append(str(trel))
    seen = set()
    rels = [r for r in rels if not (r in seen or seen.add(r))]
    (qdir / "QUARANTINE.txt").write_text("\n".join(rels) + "\n")
    summary = {"ds": ds, "scanned": len(files), "bad": len(bad),
               "bad_files": [f"{p.relative_to(mirror)}" for p, _ in bad]}
    (qdir / "scan_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"quarantined -> {qdir}; QUARANTINE.txt has {len(rels)} entries")


if __name__ == "__main__":
    main()
