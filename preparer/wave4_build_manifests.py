#!/usr/bin/env python3
"""Build wave4 manifests for all A/B datasets from pinned probe evidence.

Reads saved probe/metadata JSON under logs/ and writes logs/wave4_<ds>_sources.json.
No dataset payloads are downloaded here; ZIP indexes are pinned central-directory
metadata already fetched into logs/wave4_zip_configs.json.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import re
import time
import urllib.parse
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
LOGS = WORK / "logs"
ASSETS_DIR = LOGS / "wave4_assets"
ZIP_CONFIGS = LOGS / "wave4_zip_configs.json"
GEN = time.strftime("%Y-%m-%dT%H:%M:%S%z")


def q(path: str) -> str:
    return urllib.parse.quote(str(path), safe="/")


def s3_url(ds: str, rel: str) -> str:
    return f"https://s3.amazonaws.com/openneuro.org/{q(ds)}/{q(rel)}"


def make_manifest(ds, reader, processing, sources, order, assets=None, notes=None, zips=None):
    return {
        "dataset": ds,
        "reader": reader,
        "processing": processing,
        "generated_at": GEN,
        "assets": assets or {},
        "notes": notes or {},
        "zips": zips or {},
        "sources": sources,
        "order": order,
    }


def add_source(sources, order, rel, files, meta):
    rel = str(rel)
    if rel in sources:
        raise ValueError(f"duplicate source rel {rel!r}")
    fsum = 0
    norm_files = []
    for f in files:
        fe = dict(f)
        fe["rel"] = str(fe["rel"])
        fe["size"] = int(fe["size"])
        if fe.get("url") is None:
            fe["url"] = ""
        if fe.get("md5"):
            fe["md5"] = str(fe["md5"]).lower()
        if fe.get("sha256"):
            fe["sha256"] = str(fe["sha256"]).lower()
        fsum += fe["size"]
        norm_files.append(fe)
    size = int(sum(int(x["size"]) for x in norm_files))
    if size <= 0:
        raise ValueError(f"source {rel} non-positive size")
    sources[rel] = {
        "size": size,
        "fdt_rel": str(meta.get("fdt_rel") or "") if meta else "",
        "fdt_size": int(meta.get("fdt_size") or 0) if meta else 0,
        "files": norm_files,
        "meta": dict(meta or {}),
    }
    order.append(rel)


def write_manifest(ds, payload, report):
    path = LOGS / f"wave4_{ds}_sources.json"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    total = sum(int(v["size"]) for v in payload["sources"].values())
    report[ds] = {
        "path": str(path),
        "sources": len(payload["order"]),
        "bytes": total,
        "gb": total / 1e9,
        "zips": len(payload.get("zips") or {}),
        "notes": payload.get("notes") or {},
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(f"wrote {path.name}: {len(payload['order'])} sources, {total/1e9:.3f} GB, "
          f"{len(payload.get('zips') or {})} zips", flush=True)
    return path


def read_tsv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def census_files(ds):
    return json.loads((LOGS / f"wave4_{ds}_census.json").read_text())["files"]


def raw_bv_triplets(ds, exclude_prefixes=("derivatives/", "sourcedata/")):
    files = census_files(ds)
    raw = [f for f in files
           if not any(f["rel"].startswith(p) for p in exclude_prefixes)]
    groups = collections.defaultdict(dict)
    for f in raw:
        m = re.match(r"^(.*)\.(vhdr|eeg|vmrk)$", f["rel"], re.I)
        if m:
            groups[m.group(1)][m.group(2).lower()] = f
    bad = {k: sorted(v) for k, v in groups.items() if set(v) != {"vhdr", "eeg", "vmrk"}}
    if bad:
        raise ValueError(f"{ds}: incomplete BV triplets: {list(bad.items())[:3]}")
    return {k: {e: v[e] for e in ("vhdr", "eeg", "vmrk")} for k, v in groups.items()}


def session_from_rel(rel, default=None):
    for part in rel.split("/"):
        if part.lower().startswith("ses-"):
            return part
    m = re.search(r"ses-?\d+", rel, re.I)
    if m:
        return m.group(0)
    return default or Path(rel).stem


def build_behavioral(ds, excluded_pre=None, keep_subjects=None, labels_asset=None, notes_extra=None):
    files = census_files(ds)
    raw = [f for f in files
           if not f["rel"].startswith(("derivatives/", "sourcedata/"))]
    sources, order = {}, []
    is_bdf = ds == "ds005292"
    if is_bdf:
        heads = [f for f in raw if f["rel"].lower().endswith(".bdf")]
        if not heads:
            raise ValueError(f"{ds}: no raw bdf")
        for f in heads:
            rel = f["rel"]
            subj = rel.split("/")[0]
            if keep_subjects is not None and subj not in keep_subjects:
                continue
            meta = {
                "subject": subj,
                "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(rel),
                "reference_type": "unknown",
                "labels_asset": labels_asset or "",
                "prep_disk_bytes": int(256 * 1024**2),
            }
            if meta.get("fdt_rel") is not None:
                pass
            add_source(sources, order, rel, [{
                "rel": rel, "size": int(f["size"]), "url": s3_url(ds, rel),
            }], meta)
    else:
        triplets = raw_bv_triplets(ds)
        for stem, tr in triplets.items():
            rel = tr["vhdr"]["rel"]
            subj = rel.split("/")[0]
            if keep_subjects is not None and subj not in keep_subjects:
                continue
            meta = {
                "subject": subj,
                "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(rel),
                "reference_type": "unknown",
            }
            if labels_asset:
                meta["labels_asset"] = labels_asset
            files_list = []
            for ext in ("vhdr", "eeg", "vmrk"):
                f = tr[ext]
                files_list.append({
                    "rel": f["rel"], "size": int(f["size"]),
                    "url": s3_url(ds, f["rel"]),
                })
            add_source(sources, order, rel, files_list, meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": f"OpenNeuro S3 {ds} raw BIDS (census logs/wave4_{ds}_census.json)",
        "raw_only": "derivatives/ and sourcedata/ excluded; raw BV triplets/BDF only",
        "expected_reference_type": "unknown",
        "subject_policy": "DONE ds005280 Pre_ID overlap subjects excluded whole-subject; distinct tasks retained",
    }
    if excluded_pre:
        notes["excluded_done_ds005280_pre_ids"] = sorted(excluded_pre)
    if notes_extra:
        notes.update(notes_extra)
    return make_manifest(
        ds, "wave4_readers:wave4_bv" if not is_bdf else "wave4_readers:wave4_bdf",
        ("BehavioMed raw BrainVision triplets (non-EEG/EOG/EMG/EKG/mastoids/aux excluded) "
         "-> standard_1005 spline 61ch -> 600s chunks"
         if not is_bdf else
         "BehavioMed raw BDF (ds005292 channels.tsv 64-label override; non-EEG/aux excluded) "
         "-> standard_1005 spline 61ch -> 600s chunks"),
        sources, order,
        assets={"ds005292_channels": str(ASSETS_DIR / "ds005292_channels.tsv")} if ds == "ds005292" else {},
        notes=notes,
    )


def build_nemar(ds, manifest_file, nm, version, notes_extra=None):
    entries = json.loads((LOGS / manifest_file).read_text())
    bdfs = [e for e in entries if str(e.get("path", "")).lower().endswith(".bdf")]
    if not bdfs:
        raise ValueError(f"{ds}: no .bdf entries in {manifest_file}")
    sources, order = {}, []
    for e in bdfs:
        rel = e["path"]
        subj = rel.split("/")[0]
        url = e.get("bytes_url") or e.get("url")
        f = {"rel": rel, "size": int(e["size"]), "url": url}
        if str(e.get("checksum_algorithm", "")).lower() == "sha256" and e.get("checksum"):
            f["sha256"] = e["checksum"]
        meta = {
            "subject": subj,
            "canonical_subject_id": f"{ds}:{subj}",
            "session_id": session_from_rel(rel),
            "reference_type": "unknown",
        }
        add_source(sources, order, rel, [f], meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    total_cnt = sum(1 for e in entries if str(e.get("path", "")).lower().endswith(".cnt"))
    notes = {
        "source": f"NEMAR {nm} {version} manifest {manifest_file}",
        "format_policy": "use .bdf only; duplicate .cnt sources excluded",
        "bdf_entries": len(bdfs),
        "excluded_cnt_entries": total_cnt,
        "checksum": "per-file sha256 from NEMAR manifest embedded and verified",
        "expected_reference_type": "unknown",
    }
    if notes_extra:
        notes.update(notes_extra)
    return make_manifest(
        ds, "wave4_readers:wave4_bdf",
        "NEMAR BDF continuous raw (non-EEG fields/CB1/CB2/aux excluded) "
        "-> standard_1005 spline 61ch -> 600s chunks",
        sources, order, notes=notes,
    )


def build_zip_datasets(zip_cfgs, report, errors):
    # Gao2026
    ds = "gao2026"
    meta_gao = json.loads((LOGS / "wave4_meta_gao.json").read_text())
    sources, order, zips = {}, [], {}
    zmeta = {}
    for f in meta_gao["files"]:
        if not f["name"].endswith(".zip"):
            continue
        zid = f"gao2026:{f['name']}"
        ent = zip_cfgs.get(zid) or {}
        if not ent.get("ok") or not ent.get("entries"):
            errors[zid] = "zip config/index unavailable"
            continue
        cfg = dict(ent["config"])
        cfg["suffixes"] = [".bdf"]
        cfg["index_timeout"] = 90
        cfg["member_timeout"] = 120
        cfg["archive_md5"] = ent.get("md5") or ""
        zips[zid] = cfg
        zmeta[zid] = {"archive_size": cfg["archive_size"], "md5": ent.get("md5") or "",
                      "entries": len(ent["entries"])}
        for e in ent["entries"]:
            mrel = e["relpath"]
            if not mrel.lower().endswith(".bdf"):
                continue
            local = mrel
            m = re.search(r"sub-\d+", mrel)
            subj = m.group(0) if m else Path(mrel).parts[0]
            meta = {
                "subject": subj,
                "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(mrel),
                "reference_type": "unknown",
                "source_reference": "CPz",
            }
            add_source(sources, order, local, [{
                "rel": local, "size": int(e["size"]), "zip_id": zid,
                "zip_member": mrel, "crc32": int(e["crc32"]),
                "url": cfg["url"],
            }], meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": "Figshare 30227503 Gao2026 Visual Imagery 22 subject zips",
        "format_policy": "select only .bdf members from each zip; streams member ranges via pinned central directory",
        "zip_count": len(zips),
        "bdf_sources": len(order),
        "archive_md5_provenance": {k: v["md5"] for k, v in zmeta.items()},
        "expected_reference_type": "unknown",
        "source_reference": "CPz",
        "channels": "32 standard labels (channels.tsv); non-EEG/aux excluded",
        "bdf_member_pattern": "125 BDF members across 22 subject zips: 19 zips x 6, sub-08 x 5, sub-09/sub-10 x 3 (not 132)",
        "processing": "BDF continuous raw -> standard_1005 spline 61ch -> 600s chunks",
    }
    report[ds] = {"path": str(LOGS / f"wave4_{ds}_sources.json"),
                  "sources": len(order), "bytes": sum(int(v["size"]) for v in sources.values()),
                  "gb": sum(int(v["size"]) for v in sources.values()) / 1e9,
                  "zips": len(zips), "notes": notes,
                  "sha256": ""}
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_bdf",
        "Gao2026 zip-member BDF continuous @1000Hz (CPz ref; 32 std 10-10 -> 61ch spline) -> 600s chunks",
        sources, order, notes=notes, zips=zips), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Guttmann SSVEP / P300 4-letter / P300 5-letter
    gutt_specs = [
        ("guttmann_ssvep", "logs/probe_zenodo_18978288_api.json", 18978288,
         "GuttmannFlury2025 SSVEP (Zenodo 18978288)"),
        ("guttmann_p300_4l", "logs/probe_zenodo_18980192_api.json", 18980192,
         "GuttmannFlury2025 P300 Speller 4-letter (Zenodo 18980192)"),
        ("guttmann_p300_5l", "logs/probe_zenodo_18982867_api.json", 18982867,
         "GuttmannFlury2025 P300 Speller 5-letter (Zenodo 18982867)"),
    ]
    for ds, apifn, rid, desc in gutt_specs:
        api = json.loads((LOGS / Path(apifn).name).read_text())
        sources, order, zips = {}, [], {}
        fail_zips = []
        for f in api["files"]:
            if not f["key"].endswith(".zip"):
                continue
            zid = f"{ds}:{f['key']}"
            ent = zip_cfgs.get(zid) or {}
            if not ent.get("ok") or not ent.get("entries"):
                errors[zid] = "zip config/index unavailable"
                fail_zips.append(f["key"])
                continue
            cfg = dict(ent["config"])
            cfg["suffixes"] = [".bdf"]
            cfg["index_timeout"] = 90
            cfg["member_timeout"] = 120
            cfg["archive_md5"] = ent.get("md5") or ""
            zips[zid] = cfg
            zstem = Path(f["key"]).stem
            for e in ent["entries"]:
                mrel = e["relpath"]
                if not mrel.lower().endswith(".bdf"):
                    continue
                local = f"{zstem}/{mrel}"
                subj = zstem
                session = Path(mrel).parent.name or Path(mrel).stem
                meta = {
                    "subject": subj,
                    "canonical_subject_id": f"{ds}:{subj}",
                    "session_id": session,
                    "reference_type": "unknown",
                }
                add_source(sources, order, local, [{
                    "rel": local, "size": int(e["size"]), "zip_id": zid,
                    "zip_member": mrel, "crc32": int(e["crc32"]),
                    "url": cfg["url"],
                }], meta)
        order.sort(key=lambda r: (int(sources[r]["size"]), r))
        notes = {
            "source": desc + " re-hosted from Synapse, EEG converted to BDF",
            "format_policy": "select .bdf members only; stream via pinned central directory",
            "zip_count": len(zips),
            "bdf_sources": len(order),
            "subjects": sorted(set(str(v["meta"]["subject"]) for v in sources.values())),
            "failed_zips": fail_zips,
            "failed_zip_reasons": {k: errors[k] for k in errors if k.startswith(ds + ":")},
            "s12_note": ("S12.zip at Zenodo is corrupt/non-ZIP: head bytes not PK; EOCD cd_off=1,273,783,402 exceeds archive_size 1,077,766,958; 30 usable zips / 60 BDF sources remain" if ds == "guttmann_ssvep" else ""),
            "subject_overlap_policy": "distinct dataset IDs; subject overlap with completed guttmann_mi allowed and documented (guttmann_mi has sub-1..sub-31; new S01..S31 overlap subject-level, distinct task/paradigm)",
            "expected_reference_type": "unknown",
        }
        report[ds] = {"path": str(LOGS / f"wave4_{ds}_sources.json"),
                      "sources": len(order), "bytes": sum(int(v["size"]) for v in sources.values()),
                      "gb": sum(int(v["size"]) for v in sources.values()) / 1e9,
                      "zips": len(zips), "notes": notes, "sha256": ""}
        p = write_manifest(ds, make_manifest(
            ds, "wave4_readers:wave4_bdf",
            f"{ds} zip-member BDF continuous raw -> standard_1005 spline 61ch -> 600s chunks",
            sources, order, notes=notes, zips=zips), report)
        report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Yang2025
    ds = "yang2025"
    meta_yang = json.loads((LOGS / "wave4_meta_yang.json").read_text())
    yfile = meta_yang["files"][0]
    zid = f"yang2025:{yfile['name']}"
    ent = zip_cfgs.get(zid) or {}
    sources, order, zips = {}, [], {}
    if ent.get("ok") and ent.get("entries"):
        cfg = dict(ent["config"])
        cfg["suffixes"] = [".bdf"]
        cfg["index_timeout"] = 120
        cfg["member_timeout"] = 180
        cfg["archive_md5"] = ent.get("md5") or ""
        zips[zid] = cfg
        for e in ent["entries"]:
            mrel = e["relpath"]
            if Path(mrel).name != "data.bdf":
                continue
            if "2C dataset" in mrel:
                cohort = "2C"
            elif "3C dataset" in mrel:
                cohort = "3C"
            else:
                cohort = "unknown"
            m = re.search(r"sub-\d+", mrel)
            subj = m.group(0) if m else Path(mrel).parts[-3]
            local = mrel.replace(" ", "_")
            meta = {
                "subject": subj,
                "canonical_subject_id": f"{ds}:{cohort}:{subj}",
                "cohort": cohort,
                "session_id": session_from_rel(mrel),
                "reference_type": "unknown",
            }
            add_source(sources, order, local, [{
                "rel": local, "size": int(e["size"]), "zip_id": zid,
                "zip_member": mrel, "crc32": int(e["crc32"]),
                "url": cfg["url"],
            }], meta)
        order.sort(key=lambda r: (int(sources[r]["size"]), r))
        counts = collections.Counter(v["meta"]["cohort"] for v in sources.values())
        subj_counts = {c: len({v["meta"]["subject"] for v in sources.values() if v["meta"]["cohort"] == c})
                       for c in ("2C", "3C")}
        notes = {
            "source": "Figshare+ 22671172 Yang2025 WBCIC-SHU Motor Imagery single zip",
            "format_policy": "only data.bdf members; evt.bdf excluded; stream via pinned central directory",
            "sources_by_cohort": dict(counts),
            "subjects_by_cohort": subj_counts,
            "cohort_policy": "2C and 3C share local subject IDs but differ in ages/details; canonical IDs are cohort-qualified yang2025:2C:sub-001 / yang2025:3C:sub-001",
            "participants_note": "participants_2C.tsv has 52 rows but only 51 2C data.bdf subject directories; 3C has 11 participants",
            "expected_reference_type": "unknown",
            "channels": "59 standard labels in task-motorimagery_channels.tsv",
            "archive_md5_provenance": ent.get("md5") or "",
        }
    else:
        errors[zid] = "zip config/index unavailable"
        notes = {"source": "Figshare+ 22671172 Yang2025", "failed": True}
    report[ds] = {"path": str(LOGS / f"wave4_{ds}_sources.json"),
                  "sources": len(order), "bytes": sum(int(v["size"]) for v in sources.values()),
                  "gb": sum(int(v["size"]) for v in sources.values()) / 1e9,
                  "zips": len(zips), "notes": notes, "sha256": ""}
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_bdf",
        "Yang2025 zip-member data.bdf continuous raw (cohort-qualified canonical subjects) -> standard_1005 spline 61ch -> 600s chunks",
        sources, order, notes=notes, zips=zips), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Jeong2020
    ds = "jeong2020"
    records = [19021436, 19021439, 19021438, 19021435, 19021437]
    sources, order, zips = {}, [], {}
    found_zids = set()
    for rid in records:
        api = json.loads((LOGS / f"wave4_zenodo_{rid}_api.json").read_text())
        for f in api["files"]:
            if not f["key"].endswith(".zip"):
                continue
            zid = f"{ds}:{f['key']}"
            found_zids.add(zid)
            ent = zip_cfgs.get(zid) or {}
            if not ent.get("ok") or not ent.get("entries"):
                errors[zid] = "zip config/index unavailable"
                continue
            cfg = dict(ent["config"])
            cfg["suffixes"] = [".vhdr", ".eeg", ".vmrk"]
            cfg["index_timeout"] = 90
            cfg["member_timeout"] = 180
            cfg["archive_md5"] = ent.get("md5") or ""
            zips[zid] = cfg
            subj = Path(f["key"]).stem.lower()
            groups = collections.defaultdict(dict)
            for e in ent["entries"]:
                m = re.match(r"^(.*)\.(vhdr|eeg|vmrk)$", e["relpath"], re.I)
                if m:
                    groups[m.group(1)][m.group(2).lower()] = e
            for stem in sorted(groups):
                tr = groups[stem]
                if set(tr) != {"vhdr", "eeg", "vmrk"}:
                    errors[f"{zid}:{stem}"] = f"incomplete BV triplet {sorted(tr)}"
                    continue
                local = {ext: f"{subj}/{stem}.{ext}" for ext in ("vhdr", "eeg", "vmrk")}
                files_list = []
                for ext in ("vhdr", "eeg", "vmrk"):
                    e = tr[ext]
                    files_list.append({
                        "rel": local[ext], "size": int(e["size"]),
                        "zip_id": zid, "zip_member": e["relpath"],
                        "crc32": int(e["crc32"]), "url": cfg["url"],
                    })
                meta = {
                    "subject": subj,
                    "canonical_subject_id": f"{ds}:{subj}",
                    "session_id": stem,
                    "reference_type": "unknown",
                }
                add_source(sources, order, local["vhdr"], files_list, meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": "Zenodo Jeong2020 all 5 parts: " + ", ".join(str(r) for r in records),
        "format_policy": "25 subject zips; 13-18 BV triplets per subject as archived (426 total triplet sources / 1278 files; 254.681GB uncompressed); streamed via pinned zip central directories",
        "zip_count": len(zips),
        "sources": len(order),
        "subjects": len({v["meta"]["subject"] for v in sources.values()}),
        "expected_reference_type": "unknown",
    }
    report[ds] = {"path": str(LOGS / f"wave4_{ds}_sources.json"),
                  "sources": len(order), "bytes": sum(int(v["size"]) for v in sources.values()),
                  "gb": sum(int(v["size"]) for v in sources.values()) / 1e9,
                  "zips": len(zips), "notes": notes, "sha256": ""}
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_bv",
        "Jeong2020 zip-member BrainVision triplets (13-18 sessions/subject as archived, 426 sources) -> standard_1005 spline 61ch -> 600s chunks",
        sources, order, notes=notes, zips=zips), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    errors = {}
    report = {}
    # NEMAR A
    report["ma2020"] = {}
    p = write_manifest("ma2020", build_nemar(
        "ma2020", "probe_nemar_nm000167_manifest.json", "nm000167", "v1.0.2",
        {"note": "375 BDF selected, 375 duplicate .cnt excluded; 60/62 channel names resolvable; CB1/CB2 excluded"}),
        report)
    report["ma2020"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    p = write_manifest("zhou2020", build_nemar(
        "zhou2020", "probe_nemar_nm000237_manifest.json", "nm000237", "v1.1.0",
        {"note": "833 BDF selected, duplicate .cnt excluded; 41 std 10-10 + hEOG/vEOG/M1/M2/Annotations excluded"}),
        report)
    report["zhou2020"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # BehavioMed A
    done_rows = read_tsv(LOGS / "wave4_ds005280_participants.tsv")
    done_pre = {str(r.get("Pre_ID", "")).strip() for r in done_rows if str(r.get("Pre_ID", "")).strip()}
    for ds in ["ds005286", "ds005289", "ds005291", "ds005292", "ds005293"]:
        rows = read_tsv(LOGS / f"wave4_{ds}_participants.tsv")
        keep = {r["participant_id"] for r in rows if str(r.get("Pre_ID", "")).strip() not in done_pre}
        excl = {r["participant_id"] for r in rows if str(r.get("Pre_ID", "")).strip() in done_pre}
        payload = build_behavioral(
            ds, excluded_pre=[r.get("Pre_ID", "") for r in rows if str(r.get("Pre_ID", "")).strip() in done_pre],
            keep_subjects=keep,
            labels_asset="ds005292_channels" if ds == "ds005292" else None,
            notes_extra={
                "participants_rows": len(rows),
                "subjects_kept": len(keep),
                "subjects_excluded_pre_id_overlap": len(excl),
                "excluded_subject_ids": sorted(excl),
            })
        p = write_manifest(ds, payload, report)
        report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # OpenNeuro A: ds007221, ds004952, ds008730
    # ds007221
    ds = "ds007221"
    sources, order = {}, []
    for stem, tr in raw_bv_triplets(ds).items():
        rel = tr["vhdr"]["rel"]
        subj = rel.split("/")[0]
        files_list = [{"rel": tr[ext]["rel"], "size": int(tr[ext]["size"]),
                       "url": s3_url(ds, tr[ext]["rel"])} for ext in ("vhdr", "eeg", "vmrk")]
        meta = {"subject": subj, "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(rel), "reference_type": "unknown"}
        add_source(sources, order, rel, files_list, meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    allfiles = census_files(ds)
    all_bytes = sum(int(f["size"]) for f in allfiles)
    deriv_bytes = sum(int(f["size"]) for f in allfiles if f["rel"].startswith("derivatives/"))
    notes = {
        "source": "OpenNeuro S3 ds007221 Cross-Environment MI census logs/wave4_ds007221_census.json",
        "milestone_hold": "old milestone HOLD lifted by explicit user instruction 'A 级候选全部开启' (2026-12-24); recorded here",
        "raw_only": "derivatives/ excluded",
        "raw_triplets": len(order),
        "raw_triplet_bytes": sum(int(v["size"]) for v in sources.values()),
        "census_total_bytes": all_bytes,
        "derivatives_bytes_excluded": deriv_bytes,
        "size_discrepancy": "census total 154.154GB includes derivatives 20.170GB; raw BV triplets 133.974GB",
        "labels_note": "69ch FP1..O2 + CB1/CB2/HEO/VEO/EKG/EMG/Trigger; mastoids/aux excluded",
        "expected_reference_type": "unknown",
    }
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_bv",
        "ds007221 raw BrainVision triplets (non-EEG/EOG/EMG/EKG/trigger/CB1/CB2 excluded) -> standard_1005 spline 61ch -> 600s chunks",
        sources, order, notes=notes), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # ds004952 raw only EGI BV (staging typo fix)
    ds = "ds004952"
    sources, order = {}, []
    for stem, tr in raw_bv_triplets(ds, exclude_prefixes=("derivatives/",)).items():
        rel = tr["vhdr"]["rel"]
        subj = rel.split("/")[0]
        files_list = [{"rel": tr[ext]["rel"], "size": int(tr[ext]["size"]),
                       "url": s3_url(ds, tr[ext]["rel"])} for ext in ("vhdr", "eeg", "vmrk")]
        meta = {"subject": subj, "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(rel), "reference_type": "average"}
        add_source(sources, order, rel, files_list, meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    allfiles = census_files(ds)
    raw_all = [f for f in allfiles if not f["rel"].startswith("derivatives/")]
    notes = {
        "source": "OpenNeuro S3 ds004952 ChineseEEG census logs/wave4_ds004952_census.json",
        "raw_only": "ONLY raw BIDS; derivatives/filtered_0.5_30 excluded",
        "raw_triplets": len(order),
        "raw_triplet_bytes": sum(int(v["size"]) for v in sources.values()),
        "census_total_bytes": sum(int(f["size"]) for f in allfiles),
        "raw_nonderiv_all_bytes": sum(int(f["size"]) for f in raw_all),
        "size_discrepancy": "census 748.096GB includes 525.702GB derivatives; raw files 1,782 = 222.394GB, raw triplets (vhdr+eeg+vmrk) 222.385GB, eeg=222.377GB",
        "staging_note": "vhdr DataFile typo GranettDream vs actual GarnettDream handled by _stage_bv symlink/rewrite",
        "egi_note": "128ch BDF -> GSN-128 template, flat channels dropped, CAR + spherical spline to 61ch",
        "expected_reference_type": "average",
    }
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_egi_bv",
        "ds004952 raw BrainVision EGI 128ch -> GSN-128 + CAR + spline standard_1005 61ch @256Hz -> 600s chunks",
        sources, order, notes=notes), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # ds008730 EGI BV
    ds = "ds008730"
    sources, order = {}, []
    for stem, tr in raw_bv_triplets(ds).items():
        rel = tr["vhdr"]["rel"]
        subj = rel.split("/")[0]
        files_list = [{"rel": tr[ext]["rel"], "size": int(tr[ext]["size"]),
                       "url": s3_url(ds, tr[ext]["rel"])} for ext in ("vhdr", "eeg", "vmrk")]
        meta = {"subject": subj, "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(rel), "reference_type": "average"}
        add_source(sources, order, rel, files_list, meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": "OpenNeuro S3 ds008730 Reward Positivity census logs/wave4_ds008730_census.json",
        "raw_triplets": len(order),
        "raw_triplet_bytes": sum(int(v["size"]) for v in sources.values()),
        "egi_note": "139ch E1..E128 + VREF + SESS/CELL/bgin/resp/Stm+/Fix+/Fbk+/ITI+/TRSP; only E1..E128 + VREF used, GSN-128 + vertex Cz, CAR + spline 61ch",
        "expected_reference_type": "average",
    }
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_egi_bv",
        "ds008730 raw BrainVision EGI 128+VREF -> GSN-128/Cz + CAR + spline standard_1005 61ch @256Hz -> 600s chunks",
        sources, order, notes=notes), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # OpenBMI
    ds = "openbmi"
    s3j = json.loads((LOGS / "wave4_openbmi_s3.json").read_text())
    prefix = s3j["prefix"]
    md5map = {}
    for line in (LOGS / "wave4_openbmi_100542.md5").read_text().splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            md5map[parts[1].strip().lstrip("./")] = parts[0].strip().lower()
    sources, order = {}, []
    for obj in s3j["objects"]:
        key = obj["key"]
        if not key.lower().endswith(".mat"):
            continue
        if "random_cell_order" in key:
            continue
        rel = key[len(prefix):]
        if not re.match(r"^session[12]/[^/]+/sess0[12]_subj\d+_EEG_.+\.mat$", rel, re.I):
            continue
        base = Path(rel).name
        msub = re.search(r"(subj\d+)", base, re.I)
        if not msub:
            raise ValueError(f"OpenBMI subject not found in {rel}")
        subject = msub.group(1).lower()
        msess = re.search(r"(sess0\d)", base, re.I)
        sess = msess.group(1).lower() if msess else ""
        mpar = re.search(r"_EEG_([A-Za-z0-9]+)\.mat$", base, re.I)
        paradigm = mpar.group(1) if mpar else ""
        folder = rel.split("/")[1]
        url = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/" + q(key)
        f = {"rel": rel, "size": int(obj["size"]), "url": url}
        if rel in md5map:
            f["md5"] = md5map[rel]
        meta = {
            "subject": subject,
            "canonical_subject_id": f"{ds}:{subject}",
            "session_id": f"{folder}_{sess}_{paradigm}",
            "paradigm": paradigm,
            "reference_type": "unknown",
        }
        add_source(sources, order, rel, [f], meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": "GigaDB 100542 OpenBMI via Wasabi S3 (logs/wave4_openbmi_s3.json + 100542.md5)",
        "canonical_policy": "merged canonical dataset openbmi; subject-level canonical IDs openbmi:subj01 across sessions and paradigms",
        "structure": "54 subjects x 2 sessions x 4 paradigms = 432 .mat; random_cell_order.mat excluded",
        "units": "x already in uV; only x continuous used; smt/epoched, EMG, pre_rest/post_rest and other non-EEG fields excluded",
        "exceptional_note": "Wasabi redirect resolved to s3.ap-northeast-1.wasabisys.com; MD5s from bucket 100542.md5 manifest embedded",
        "expected_reference_type": "unknown",
    }
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_openbmi",
        "OpenBMI .mat EEG_* struct x continuous (uV already; 62 std 10-10; smt/pre/post/EMG excluded) -> standard_1005 spline 61ch -> 600s chunks",
        sources, order, notes=notes), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # MIPDB
    ds = "mipdb"
    raws = json.loads((LOGS / "wave4_mipdb_raws.json").read_text())
    sources, order = {}, []
    for r in raws:
        key = r["key"]
        parts = key.split("/")
        subj = parts[3] if len(parts) > 3 else "unknown"
        url = "https://fcp-indi.s3.amazonaws.com/" + q(key)
        meta = {
            "subject": subj,
            "canonical_subject_id": f"{ds}:{subj}",
            "session_id": Path(key).stem,
            "reference_type": "average",
        }
        add_source(sources, order, key, [{"rel": key, "size": int(r["size"]), "url": url}], meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": "fcp-indi S3 raw_format .raw files (logs/wave4_mipdb_raws.json)",
        "raw_format_only": ".raw only; other MIPDB modalities/formats excluded",
        "counts": {"sources": len(order), "subjects": len({v['meta']['subject'] for v in sources.values()}),
                   "bytes": sum(int(v['size']) for v in sources.values())},
        "short_records_policy": "records shorter than 15s are POLICY_EXCLUDED by ingest constraints, not errors",
        "egi_note": "EGI GSN/HydroCel mapping (E1..E128 + optional E129/VREF), flat channel drop, CAR + spline 61ch; trailing junk/stim channels ignored",
        "url_note": "spaces in S3 keys are percent-encoded for download; local rel keeps original key",
        "expected_reference_type": "average",
    }
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_mipdb",
        "MIPDB EGI .raw (GSN mapping, flat drop, CAR + spline standard_1005 61ch) -> 600s chunks; <15s records policy-excluded",
        sources, order, notes=notes), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Liu2022
    ds = "liu2022"
    meta_liu = json.loads((LOGS / "wave4_meta_liu.json").read_text())
    tars = [f for f in meta_liu["files"] if re.match(r"^S\d+\.tar\.gz$", f["name"])]
    sources, order = {}, []
    for f in tars:
        subj = Path(f["name"]).name.split(".")[0]
        url = f["download_url"]
        ff = {"rel": f["name"], "size": int(f["size"]), "url": url}
        md5 = f.get("computed_md5") or f.get("supplied_md5")
        if md5:
            ff["md5"] = md5
        meta = {"subject": subj, "canonical_subject_id": f"{ds}:{subj}",
                "session_id": subj, "reference_type": "unknown"}
        add_source(sources, order, f["name"], [ff], meta)
    order.sort(key=lambda r: (int(sources[r]["size"]), r))
    notes = {
        "source": "Figshare 18032669 eldBETA/DeldBETA 100 subject tar.gz (Description.tar.gz excluded)",
        "tar_policy": "untrusted tar.gz streamed with safe basename extraction; per-session EDF/GDF members; GDF header block-count sanitization applied for GDF2.11 .edf files",
        "subject_count": len(order),
        "description_excluded": True,
        "expected_reference_type": "unknown",
    }
    p = write_manifest(ds, make_manifest(
        ds, "wave4_readers:wave4_liu",
        "Liu2022 tar.gz streamed EDF/GDF continuous (GDF header sanitized; non-EEG/aux excluded) -> standard_1005 spline 61ch -> 600s chunks",
        sources, order, notes=notes), report)
    report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Zhangyang? no, HBN B releases
    hbn = json.loads((LOGS / "wave4_hbn_bundles.json").read_text())
    inv = json.loads((LOGS / "wave4_hbn_inventory.json").read_text())
    done_subj = set(inv["subjects"]["ds005510"])
    pairwise = {}
    all_subs = set()
    for ds in ["ds005505", "ds005506", "ds005507", "ds005508", "ds005509", "ds005511", "ds005512", "ds005514", "ds005515"]:
        rec = hbn[ds]
        bundles = rec["bundles"]
        order = rec["order"]
        subjects = {r.split("/")[0] for r in order}
        if subjects & done_subj:
            raise ValueError(f"HBN {ds} overlaps done ds005510: {sorted(subjects & done_subj)[:5]}")
        pairwise[ds] = {"subjects": len(subjects),
                        "overlap_ds005510": len(subjects & done_subj),
                        "overlap_with_prior_B": sorted(subjects & all_subs)[:20],
                        "overlap_with_prior_B_count": len(subjects & all_subs)}
        if subjects & all_subs:
            raise ValueError(f"HBN {ds} overlaps prior B release")
        all_subs |= subjects
        sources = {}
        for rel in order:
            b = bundles[rel]
            fdt_rel = b.get("fdt_rel")
            fdt_size = int(b.get("fdt_size") or 0)
            size = int(b["size"]) + (fdt_size if fdt_rel else 0)
            files_list = [{
                "rel": rel, "size": int(b["size"]), "url": s3_url(ds, rel),
            }]
            et = str(b.get("etag") or "").lower()
            if re.fullmatch(r"[0-9a-f]{32}", et):
                files_list[0]["md5"] = et
            if fdt_rel:
                fe = {"rel": fdt_rel, "size": fdt_size, "url": s3_url(ds, fdt_rel)}
                fet = str(b.get("fdt_etag") or "").lower()
                if re.fullmatch(r"[0-9a-f]{32}", fet):
                    fe["md5"] = fet
                files_list.append(fe)
            subj = rel.split("/")[0]
            meta = {
                "subject": subj,
                "canonical_subject_id": f"{ds}:{subj}",
                "session_id": session_from_rel(rel, Path(rel).stem),
                "reference_type": "average",
                "fdt_rel": fdt_rel or "",
                "fdt_size": fdt_size,
            }
            sources[rel] = {"size": size, "fdt_rel": str(fdt_rel or ""),
                            "fdt_size": fdt_size, "files": files_list, "meta": meta}
        payload = make_manifest(
            ds, "wave4_readers:wave4_hbn",
            "HBN .set (all 9 B releases have no .fdt pairs) -> EGI GSN-129/128, bad interpolation, mean subtraction, spherical spline standard_1005 61ch @256Hz -> 600s chunks",
            sources, order,
            notes={
                "source": f"OpenNeuro S3 {ds} raw .set bundles (all 9 B releases currently have only .set; no .fdt pairs present)",
                "bundle_count": len(order),
                "bytes": sum(int(v["size"]) for v in sources.values()),
                "subject_overlap_vs_ds005510": 0,
                "subject_overlap_vs_prior_B_releases": 0,
                "hbn_chain": "9 B releases run one-process-at-a-time after per-release canary and previous release verified",
                "expected_reference_type": "average",
            })
        p = write_manifest(ds, payload, report)
        report[ds]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    report["_hbn_subject_overlap"] = pairwise
    report["_hbn_union_subjects"] = len(all_subs)

    # ZIP B/A datasets
    zip_cfgs = json.loads(ZIP_CONFIGS.read_text()) if ZIP_CONFIGS.exists() else {}
    build_zip_datasets(zip_cfgs, report, errors)

    # Policy skips / errors
    report["_policy_skips"] = {
        "stieger2021": {
            "decision": "policy skip (mat_trial)",
            "reason": "BCI.data is a cell array of epoched trial arrays, not continuous raw; no ingest",
            "evidence": "tmp/wave4_probe/stieger_S39_3.mat structure probe (epoched trial cell in BCI.data)",
        }
    }
    report["_zip_errors"] = errors
    report["_generated_at"] = GEN
    out = LOGS / "wave4_manifest_report.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=1))
    os.replace(tmp, out)
    print(f"report {out}; datasets={len(report)-4}; zip_errors={len(errors)}")
    if errors:
        print("ZIP/node errors:")
        for k, v in errors.items():
            print(" ", k, v)


if __name__ == "__main__":
    main()
