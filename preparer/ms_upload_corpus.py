#!/usr/bin/env python3
"""Upload COMPLETED EEG corpus datasets to ModelScope (luyanaa/Data), one at a time.

Scope (user decision 2026-12-22): upload only status=ok datasets (~72GB), exclude
in-progress (lemon, ds004621), partial (ds004718), and queued (ds005280/07221/05510).
Structure: local corpus/<ds>/  ->  remote corpus/<ds>/  (path_in_repo prefix "corpus").
max_workers=4 (bandwidth share with running pipeline). Resumable via state file.

Token: read from .ms_token (chmod 600) or env MS_TOKEN. Never printed/logged.
Usage: python ms_upload_corpus.py [--only ds1,ds2] [--workers N]
"""
import os
import sys
import json
import time
import subprocess
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from neobert.eeg.shard_catalog import upload_manifest_last  # noqa: E402

WORK = Path("/home/debian/data/eeg_work")
CORPUS = WORK / "corpus"
STATE = WORK / "logs" / "ms_upload_state.json"
LOG = WORK / "logs" / "ms_upload_corpus.log"
REPO = "luyanaa/Data"
PREFIX = "corpus"

# 28 status=ok datasets (from corpus survey 2026-12-22). ds004718(partial) excluded.
DATASETS = [
    "ds002778", "ds006036", "ds007020", "ds003626", "ds003061", "ds003751",
    "ds002721", "ds004504", "ds009198", "ofner_upperlimb", "ds003490",
    "ds008875", "ds007056", "ds003774", "ds006465", "ds007052", "ds007526",
    "ds007096", "ds007137", "ds007069", "chang2025", "ds007139", "meditation",
    "ds008809", "tdbrain", "ds003825", "nmt", "ds005385",
    "lemon",  # LEMON raw BrainVision, completed 2026-12-22 (429rec/14860win/6.96GB)
    "ds005540",  # EmoEEG-MC OpenNeuro, completed 2026-12-22 (646rec/17756win/8.73GB)
    "ds007012",  # FOODEEG OpenNeuro, completed 2026-12-22 (519rec/18559win/9.12GB, Status-exclusion fix)
    "chineseeeg2",  # ChineseEEG-2 scidb, PARTIAL 2026-12-22 (299rec/5630win/5.2GB, graceful SIGINT finalize ~82% due to scidb throttling)
    "kaya",  # Kaya binary MI NEMAR nm001695, completed 2026-12-22 (298rec/11204win/1.64GB, 21ch@200Hz BrainVision)
    "helsinki",  # Helsinki neonatal Zenodo 2547147, completed 2026-12-22 (709rec/26236win/3.83GB, 19ch@256Hz EDF, aux -REF exclusion fix)
    "ds005280",  # Laser pain OpenNeuro, completed 2026-12-22 (660rec/23078win/11.17GB, 64ch@1kHz BrainVision; 9 rec skipped on 'IO' aux channel)
    "speier2017",  # MOABB Speier2017 NEMAR nm000259, completed 2026-12-22 (60rec/779win/0.19GB, 32ch@256Hz BrainVision, P300 continuous raw)
    "aguilera",  # MOABB AguileraRodriguez2025 NEMAR nm000174, completed 2026-12-22 (45rec/1190win/0.20GB, 24ch@500Hz BrainVision, MI continuous raw)
    "epflp300",  # MOABB EPFLP300 NEMAR nm000231, completed 2026-12-22 (192rec/620win/0.15GB, 32ch@2048Hz BDF, P300 continuous raw; V-unit normalized OK)
    "thielen2015",  # MOABB Thielen2015 NEMAR nm000196, completed 2026-12-22 (36rec/613win/0.30GB, 64ch@2048Hz, SSVEP continuous raw)
]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def get_token():
    tok = os.environ.get("MS_TOKEN", "").strip() or os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    if tok:
        return tok
    tf = WORK / ".ms_token"
    if tf.exists():
        return tf.read_text().strip()
    raise RuntimeError("no token: set MS_TOKEN or create .ms_token")


def dir_size_bytes(p):
    r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 else 0


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"done": [], "failed": {}}


def save_state(st):
    STATE.write_text(json.dumps(st, indent=1))


def remote_stats(api, ds):
    """Return (count, total_bytes) of remote blobs under corpus/<ds>/ using root_path
    scoping (avoids the 100-entry pagination truncation of a whole-repo listing)."""
    try:
        files = api.get_dataset_files(REPO, root_path=f"{PREFIX}/{ds}",
                                      recursive=True, page_size=500)
        blobs = [f for f in files if f.get("Type") == "blob"]
        return len(blobs), sum(int(f.get("Size") or 0) for f in blobs)
    except Exception:
        return -1, -1


def local_stats(p):
    """Return (count, total_bytes) of local non-dotfiles (exclude .ms_upload_cache)."""
    count = 0
    total = 0
    for f in Path(p).rglob("*"):
        if f.is_file() and not any(part.startswith(".") for part in f.relative_to(p).parts):
            count += 1
            total += f.stat().st_size
    return count, total


def local_file_count(p):
    # exclude modelscope's own .ms_upload_cache (created in source dir during upload)
    # and any hidden dotfiles — they are not uploaded to the repo
    return sum(1 for f in Path(p).rglob("*")
               if f.is_file() and not any(part.startswith(".") for part in f.relative_to(p).parts))


def main():
    only = None
    workers = 4
    args = sys.argv[1:]
    if "--only" in args:
        only = set(args[args.index("--only") + 1].split(","))
    if "--workers" in args:
        workers = int(args[args.index("--workers") + 1])

    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(get_token())
    log(f"auth OK -> {REPO}; workers={workers}")

    # order ascending by size for visible early progress
    items = []
    for ds in DATASETS:
        if only and ds not in only:
            continue
        d = CORPUS / ds
        if not d.exists():
            log(f"SKIP {ds}: no local dir")
            continue
        items.append((dir_size_bytes(d), ds))
    items.sort()
    total_bytes = sum(s for s, _ in items)
    log(f"{len(items)} datasets queued, total {total_bytes/1e9:.1f} GB")

    st = load_state()
    t0 = time.time()
    for size, ds in items:
        if ds in st["done"]:
            log(f"SKIP {ds}: already done")
            continue
        src = CORPUS / ds
        prefix = f"{PREFIX}/{ds}"
        log(f"=== {ds} ({size/1e6:.0f} MB) -> {prefix} ===")
        try:
            summary = upload_manifest_last(
                api, src, prefix, repo_id=REPO, repo_type="dataset",
                commit_message=f"corpus {ds}", max_workers=workers,
                verify=True, log_fn=log,
            )
            r = summary.get("results", [])
            nl, lb = local_stats(src)
            nr, rb = remote_stats(api, ds)
            ok = (nr == nl) and (rb == lb) and nr > 0
            log(f"{ds}: uploaded local(count={nl},bytes={lb}) remote(count={nr},bytes={rb}) "
                f"{'OK' if ok else 'MISMATCH'} commit={json.dumps(r, default=str)[:80]}")
            if ok:
                st["done"].append(ds)
                st["failed"].pop(ds, None)
            else:
                st["failed"][ds] = f"mismatch local={nl}/{lb} remote={nr}/{rb}"
        except Exception as e:
            log(f"{ds}: ERROR {type(e).__name__}: {str(e)[:200]}")
            st["failed"][ds] = f"{type(e).__name__}: {str(e)[:150]}"
        save_state(st)
        el = time.time() - t0
        log(f"progress: {len(st['done'])}/{len(items)} done, {el/60:.1f} min elapsed")

    log(f"ALL DONE. ok={len(st['done'])} failed={len(st['failed'])} "
        f"total={(time.time()-t0)/60:.1f} min")
    if st["failed"]:
        log("failed: " + json.dumps(st["failed"]))
    return 0 if not st["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
