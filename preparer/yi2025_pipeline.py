#!/usr/bin/env python3
"""Yi2025 pipeline: Figshare FineMI.zip -> selective .cnt extract -> local_ingest.

Coordinates: the .cnt file montage is unit-normalized and geometrically
inconsistent with the canonical 10-05 template, so we use --template-coords and
exclude CB1/CB2 (plus the six aux channels), retaining 60 standard channels.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

WORK = Path("/home/debian/data/eeg_work")
MIRROR = WORK / "mirrors/yi2025"
STAGING = WORK / "stream_staging/yi2025"
ZIP = MIRROR / "FineMI.zip"
URL = "https://ndownloader.figshare.com/files/42320127"
EXPECTED_ZIP_SIZE = 15257713606
EXPECTED_CNT_FILES = 141
DS = "yi2025"
EXCLUDE = "M1,M2,HEO,VEO,EKG,EMG,CB1,CB2"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download_zip():
    MIRROR.mkdir(parents=True, exist_ok=True)
    if ZIP.exists() and ZIP.stat().st_size == EXPECTED_ZIP_SIZE:
        log(f"zip already complete: {ZIP}")
        return
    if ZIP.exists() and ZIP.stat().st_size > EXPECTED_ZIP_SIZE:
        raise RuntimeError(f"zip larger than expected: {ZIP.stat().st_size}")
    for attempt in range(1, 31):
        have = ZIP.stat().st_size if ZIP.exists() else 0
        log(f"download attempt {attempt}: have {have/1e9:.2f}GB")
        cmd = ["curl", "-fL", "-C", "-", "-sS", "--retry", "3", "--retry-delay", "10",
               "--connect-timeout", "30", "-o", str(ZIP), URL]
        p = subprocess.Popen(cmd)
        last = time.time()
        while p.poll() is None:
            time.sleep(10)
            if time.time() - last >= 60:
                cur = ZIP.stat().st_size if ZIP.exists() else 0
                log(f"  downloaded {cur/1e9:.2f}GB / {EXPECTED_ZIP_SIZE/1e9:.2f}GB")
                last = time.time()
        rc = p.wait()
        cur = ZIP.stat().st_size if ZIP.exists() else 0
        if rc == 0 and cur == EXPECTED_ZIP_SIZE:
            log(f"download complete: {cur} bytes")
            return
        log(f"download rc={rc}, size={cur}; retrying")
        time.sleep(5)
    raise RuntimeError("download failed after 30 attempts")


def staging_complete():
    manifest_path = STAGING / ".extraction_manifest.json"
    if not manifest_path.exists():
        return False
    try:
        done = json.loads(manifest_path.read_text())
    except Exception:
        return False
    if len(done) != EXPECTED_CNT_FILES:
        return False
    return all((STAGING / name).is_file() and (STAGING / name).stat().st_size == size
               for name, size in done.items())


def extract_cnt():
    STAGING.mkdir(parents=True, exist_ok=True)
    manifest_path = STAGING / ".extraction_manifest.json"
    done = {}
    if manifest_path.exists():
        try:
            done = json.loads(manifest_path.read_text())
        except Exception:
            done = {}
    with zipfile.ZipFile(ZIP) as zf:
        infos = [zi for zi in zf.infolist()
                 if not zi.is_dir() and zi.filename.lower().endswith(".cnt")]
        if len(infos) != EXPECTED_CNT_FILES:
            raise RuntimeError(f"expected {EXPECTED_CNT_FILES} .cnt members, got {len(infos)}")
        for zi in infos:
            p = PurePosixPath(zi.filename)
            if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != "FineMI":
                raise RuntimeError(f"unsafe/off-prefix member path: {zi.filename}")
        total = sum(zi.file_size for zi in infos)
        log(f"zip contains {len(infos)} .cnt files, {total/1e9:.2f}GB uncompressed")
        for i, zi in enumerate(infos, 1):
            dest = STAGING / zi.filename
            rec = done.get(zi.filename)
            if dest.exists() and dest.stat().st_size == zi.file_size and rec == zi.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            with zf.open(zi) as src, open(part, "wb") as out:
                while True:
                    buf = src.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            if part.stat().st_size != zi.file_size:
                raise RuntimeError(f"size mismatch extracting {zi.filename}")
            os.replace(part, dest)
            done[zi.filename] = zi.file_size
            tmp = manifest_path.with_name(manifest_path.name + ".tmp")
            tmp.write_text(json.dumps(done, sort_keys=True))
            os.replace(tmp, manifest_path)
            if i % 10 == 0 or i == len(infos):
                log(f"extracted {i}/{len(infos)}")
    missing = [zi.filename for zi in infos
               if not (STAGING / zi.filename).exists()
               or (STAGING / zi.filename).stat().st_size != zi.file_size]
    if missing:
        raise RuntimeError(f"missing/size-mismatched files after extraction: {missing[:5]}")
    log("all .cnt files extracted and verified")
    if ZIP.exists():
        ZIP.unlink()
        log(f"removed archive after verified extraction: {ZIP}")


def ingest_ok():
    rp = WORK / "corpus" / DS / "ingest_report.json"
    if not rp.exists():
        return False
    try:
        r = json.loads(rp.read_text())
        c = r.get("counts", {})
        vc = (r.get("verified") or {}).get("counts", {})
        return (r.get("status") == "ok" and not r.get("errors") and c.get("windows", 0) > 0
                and c.get("recordings", 0) > 0 and vc.get("windows") == c.get("windows"))
    except Exception:
        return False


def run_ingest():
    if ingest_ok():
        log(f"corpus/{DS} already DONE OK, skipping ingest")
        return 0
    cmd = [str(WORK / "venv/bin/python"), "-u", str(WORK / "local_ingest.py"),
           "--ds", DS, "--src-dir", str(STAGING), "--ext", ".cnt",
           "--subject-regex", r"(?P<subject>subject\d+)",
           "--exclude", EXCLUDE, "--template-coords", "--units", "uV",
           "--session-from-stem"]
    log("running: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=WORK,
                       env={**os.environ, "PYTHONPATH": "/home/debian/data/NeoBrainBERT",
                            "TMPDIR": str(WORK / "tmp")})
    log(f"ingest exit={r.returncode}, ok={ingest_ok()}")
    return r.returncode if r.returncode != 0 else (0 if ingest_ok() else 1)


def main():
    args = sys.argv[1:]
    if ingest_ok() and "--force" not in args:
        log(f"{DS}: already complete")
        return 0
    if "--ingest-only" not in args:
        if staging_complete():
            log("staging already complete (141 .cnt files verified)")
            if ZIP.exists():
                ZIP.unlink()
                log(f"removed archive: {ZIP}")
        else:
            if not ZIP.exists():
                download_zip()
            extract_cnt()
    if "--download-only" in args or "--extract-only" in args:
        log("DRIVER DONE (download/extract stage)")
        return 0
    return run_ingest()


if __name__ == "__main__":
    sys.exit(main())
