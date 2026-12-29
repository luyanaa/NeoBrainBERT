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
    "erpcore",  # ERPcore NEMAR nm000181, completed 2026-12-23 (309rec/8918win/9 shards/2.05GB, verified counts match, 0 errors)
    "karaone",  # Kara-One Toronto 14 subjects, completed 2026-12-23 (55rec/1875win/4 shards/864MB, verified counts match, 0 errors)
    "bnci2025_001",  # BNCI2025_001 NEMAR nm000162, completed 2026-12-23 (279rec/10581win/19 shards/4.88GB, verified counts match, 0 errors)
    "mainsah2025",  # Mainsah2025 NEMAR nm000269, completed 2026-12-23 (390rec/3588win/5 shards/0.88GB, verified counts match, 0 errors)
    "yi2025",  # Yi2025 Figshare FineMI.zip, completed 2026-12-23 (288rec/7724win/14 shards/3.56GB, 60ch@1000Hz, 141 cnt, verified counts match, 0 errors)
    "lee2024",  # Lee2024 Home-Appliance-Control GitHub, completed 2026-12-23 (778rec/2287win/3 shards/0.52GB, 82 subj, 25/31ch@500Hz, verified counts match, 0 errors)
    "rozado2015",  # Rozado2015 NEMAR nm000148 v1.1.0 corrected BDF, completed 2026-12-23 (62rec/1282win/3 shards/0.32GB, 30 subj, 32ch@512Hz, verified counts match, 0 errors)
    "zuco1",  # ZuCo 1.0 OSF q3zws via EGI-128 pipeline, completed 2026-12-23 (195rec/3282win/6 shards/1.54GB, verified counts match, 0 errors)
    "sadt_driving",  # SADT_Driving NEMAR nm000275, completed 2026-12-23 (525rec/19624win/18 shards/4.52GB, verified counts match, 0 errors)
    "highgamma",  # HighGamma NEMAR nm000172, completed 2026-12-23 (196rec/6875win/25 shards/6.65GB, independent hashes and verified counts match, 0 errors)
    "ofner2017",  # Ofner2017 NEMAR nm000173 via 10-05 coord extension, completed 2026-12-23 (300rec/6098win/2.86GB, 61ch@512Hz incl 30 h-suffixed)
    "lee2021mobile_erp",  # Lee2021Mobile_ERP OSF r7s9b sourcedata direct, completed 2026-12-23 (315rec/8410win/2.07GB, 32ch@500Hz after EOG+ear-EEG exclusion)
    "dreyer2023a_b_c",  # Dreyer2023 A/B/C NEMAR nm000250, completed 2026-12-23 (501rec/13971win/2.7GB, 27ch@512Hz)
    "grossewentrup2009",  # GrosseWentrup2009 MPI MI via NEMAR nm000145 + CapTrak measured coords, completed 2026-12-23 (54rec/2009win/1.98GB, 128ch@500Hz continuous)
    "mamem",  # MAMEM1 Oikonomou2016 NEMAR nm000119 via EGI-256 pipeline, completed 2026-12-23 (47rec/1448win/0.68GB, 256ch EGI->61ch 10-10)
    "wang2016",  # MOABB Wang2016 NEMAR nm000126, completed 2026-12-23 (105rec/3570win/1.65GB, 64ch@250Hz, CB1/CB2 auto-excluded)
    "zuo2025",  # MOABB Zuo2025 NEMAR nm000230, completed 2026-12-23 (238rec/9016win/2.08GB)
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
    "kojima2024b",  # MOABB Kojima2024B NEMAR nm000207, completed 2026-12-22 (180rec/5122win/2.52GB, 64ch@1000Hz BrainVision; fixed via --exclude vEOG,hEOG)
    "bnci2016_002",  # MOABB BNCI2016_002 NEMAR nm000243, completed 2026-12-22 (210rec/8077win/3.66GB, 59ch@200Hz BDF, P300 continuous raw; first with 256MB shards=14)
    "liu2020beta",  # MOABB Liu2020BETA NEMAR nm000129, completed 2026-12-22 (125rec/3070win/1.42GB, 62ch@250Hz EEGLAB .set continuous, SSVEP; auto-exclude CB1/CB2)
    "liu2024",  # BIDS stroke MI figshare 21679035, completed 2026-12-22 (50rec/1049win/0.23GB, 29ch@500Hz EDF continuous; exclude CPz/ref+HEOL/HEOR EOG+empty; coords via names)
    "wang2021",  # MOABB Wang2021Combined NEMAR nm000131, completed 2026-12-22 (22rec/1467win/0.34GB, 30ch@1000Hz Neuroscan CNT continuous SSVEP; exclude HEOG/VEOG/M2)
    "ds005170",  # Chisco OpenNeuro, streaming ingest 2026-12-22 (225 raw edf/97.4GB, 133ch high-density->64 standard 10-10 ch@1000Hz->256Hz; exclude 69 non-standard/trigger ch via probe+ALWAYS_EXCLUDE)
    "guttmann_mi",  # GuttmannFlury2025_MI NEMAR nm000265 (=zenodo 18970793), parallel 2026-12-22 (189 bdf/14.88GB EEG raw, 65ch->60 standard 10-05 @1000Hz->256Hz; exclude CB1/CB2/HEO, M1/M2 auto; DC-offset removed by protocol highpass -> healthy 7-51uV)
    "liu2025",  # Liu2025 NEMAR nm000270, QUEUED 2026-12-22 (bdf subset ses-0pre only: 110 bdf/6.22GB, 27 subj, 64ch->59 standard @1000Hz->256Hz; exclude ECG/HEOR/HEOL/VEOU/VEOL; scout yield GOOD median 6.6uV 100% windows; starts after NEMAR frees; FULL 5-session set held)
    "castilloscvep",  # CastillosCVEP/BurstVEP NEMAR nm000163, auto-ingested via dual_line watcher 2026-12-23 (12 bdf, 32ch@500Hz->256Hz, coords clean; DONE OK 12rec/206win/0err)
    "wairagkar2018",  # Wairagkar2018 NEMAR nm000141, auto-ingested via dual_line watcher 2026-12-23 (14 bdf, 19ch@1024Hz->256Hz, coords clean; DONE OK 28rec/663win/0err)
    "kumar2024",  # Kumar2024 NEMAR nm000177, auto-ingested via dual_line watcher 2026-12-23 (359rec/5034win/0err, 0.85GB, .edf continuous)
    "hefmiich2025",  # HefmiIch2025 NEMAR nm000347, auto-ingested via dual_line watcher 2026-12-23 (196rec/7426win/0err, 1.83GB, .bdf continuous - NOT trial-array as first suspected)
    "bnci2024_001",  # BNCI2024_001 NEMAR nm000161, dual_line3 2026-12-23 (220rec/8001win/0err, .bdf; handwritten character classification)
    "bi2014b",  # Bi2014b NEMAR nm000215, dual_line4 2026-12-23 (38rec/546win/0err, .bdf, P300 Brain Invaders)
    "openmiir",  # OpenMIIR hyper.ai torrent, local_ingest 2026-12-23 (79rec/2926win/0err, 1.44GB, 64ch@512Hz->256Hz continuous .fif; EXG1-6+STI014 excluded; license: hyper.ai tags Non-Commercial, authors say public domain - user to confirm)
    "bnci2020_002",  # BNCI2020_002 NEMAR nm000219, watcher loop 2026-12-23 (3171win/0err, 0.66GB, .vhdr full-zip mode)
    "hinss2021",  # Hinss2021 NEMAR nm000343, watcher loop 2026-12-23 (1890win/0err, 0.89GB, .bdf)
    "weibo2014",  # Weibo2014 NEMAR nm000146, watcher loop 2026-12-23 (80rec/3136win/0err, 1.45GB, 60ch@200Hz .bdf)
    "chen2017singleflicker",  # Chen2017 NEMAR nm000122, watcher loop 2026-12-23 (73rec/2044win/0err, 0.50GB, 32ch@512Hz BrainVision .vhdr; recovered after companion-file selective-download fix)
    "bnci2015_010",  # BNCI2015_010 NEMAR nm000194, watcher loop 2026-12-23 (3862win/0err, 1.86GB, .bdf, RSVP P300)
    "bnci2015_009",  # BNCI2015_009 NEMAR nm000234, watcher loop 2026-12-23 (7162win/0err, 3.19GB, .bdf, AMUSE auditory ERP)
    "sosulski2019",  # Sosulski2019 NEMAR nm000266, watcher loop 2026-12-23 (1699win/0err, 0.40GB, .vhdr BrainVision full-zip mode)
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
