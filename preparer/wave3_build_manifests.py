#!/usr/bin/env python3
"""Build stable wave3 source manifests from read-only probe censuses."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

WORK = Path("/home/debian/data/eeg_work")
LOGS = WORK / "logs"
ASSETS = LOGS / "wave3_assets"


def natural_key(value: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", value)]


def write_manifest(name: str, ds: str, reader: str, processing: str,
                   sources: dict[str, dict], order: list[str],
                   assets: dict | None = None, notes: dict | None = None) -> None:
    payload = {
        "dataset": ds,
        "reader": reader,
        "processing": processing,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "assets": assets or {},
        "notes": notes or {},
        "sources": sources,
        "order": order,
    }
    path = LOGS / f"wave3_{ds}_sources.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")
    total = sum(int(sources[k]["size"]) for k in order)
    print(f"{ds}: {len(order)} sources, {total/1e9:.3f} GB -> {path}")


def main() -> None:
    # ---------------- ZuCo 2.0 ----------------
    zuco_groups = json.loads(Path("/tmp/zuco2_all_files.json").read_text())
    zsources: dict[str, dict] = {}
    for group in zuco_groups:
        task = str(group["task"])
        subject = str(group["subject"])
        task_code = "NR" if "NR" in task else "TSR"
        for f in group["files"]:
            name = str(f["name"])
            if not name.endswith("_EEG.mat"):
                continue
            rel = f"{task}/{subject}/{name}"
            entry = {
                "size": int(f["size"]),
                "fdt_rel": "",
                "fdt_size": 0,
                "files": [{
                    "rel": rel,
                    "size": int(f["size"]),
                    "url": f"https://files.de-1.osf.io/v1/resources/2urht/providers/osfstorage/{f['id']}",
                    "osf_guid": f.get("guid"),
                    "osf_id": f.get("id"),
                }],
                "meta": {
                    "task": task,
                    "task_code": task_code,
                    "subject": subject,
                    "filename": name,
                },
            }
            zsources[rel] = entry
    zorder = sorted(zsources, key=natural_key)
    write_manifest(
        "zuco2", "zuco2", "zuco2",
        "EEGLAB EGI-128 500Hz .mat -> GSN-HydroCel-128 -> CAR -> spline 61ch 10-10 -> 600s chunks",
        zsources, zorder,
        notes={"source": "OSF 2urht task1-NR/task2-TSR Raw data EEG .mat only; ET skipped",
               "expected_reference_type": "unknown"},
    )

    # ---------------- BNCI2020_001 ----------------
    bnci_sizes = {}
    # sizes were fetched by HTTPS HEAD; keep exact map explicitly for reproducibility
    raw = {
        "G01.mat": 175618425, "G02.mat": 166889197, "G03.mat": 243399806,
        "G04.mat": 198439436, "G05.mat": 176080103, "G06.mat": 177404742,
        "G07.mat": 209631064, "G08.mat": 202545315, "G09.mat": 164562174,
        "G10.mat": 179935873, "G11.mat": 208318715, "G12.mat": 190621321,
        "G13.mat": 193362020, "G14.mat": 151909130, "G15.mat": 211449860,
        "V01.mat": 214391634, "V02.mat": 218026096, "V03.mat": 213419694,
        "V04.mat": 208547632, "V05.mat": 219628379, "V06.mat": 210601189,
        "V07.mat": 228918145, "V08.mat": 225473417, "V09.mat": 226249938,
        "V10.mat": 196938983, "V11.mat": 226501357, "V12.mat": 197904119,
        "V13.mat": 230282665, "V14.mat": 188861185, "V15.mat": 223367937,
    }
    bsources = {}
    for name, size in raw.items():
        subject = Path(name).stem
        group = "gel" if subject.startswith("G") else "water"
        bsources[name] = {
            "size": int(size), "fdt_rel": "", "fdt_size": 0,
            "files": [{
                "rel": name, "size": int(size),
                "url": f"https://lampx.tugraz.at/~bci/database/001-2020/{name}",
            }],
            "meta": {"subject": subject, "group": group},
        }
    border = sorted(bsources, key=natural_key)
    write_manifest(
        "bnci2020_001", "bnci2020_001", "bnci2020_001",
        "BNCI .mat signal uV @256Hz (gel 58 EEG; water 32 EEG; EOG excluded) -> standard_1005 spline 61ch -> 600s chunks",
        bsources, border,
        notes={"source": "https://lampx.tugraz.at/~bci/database/001-2020/ G01-G15 + V01-V15 only; dry excluded",
               "expected_reference_type": "unknown"},
    )

    # ---------------- NMED-T ----------------
    nmed_meta = json.loads(Path("/tmp/next_probe_meta.json").read_text())["nmed_purl"]
    nsources = {}
    for f in nmed_meta["files"]:
        name = str(f["name"])
        m = re.fullmatch(r"(\d+)_(\d+)_raw\.mat", name)
        if not m:
            continue
        subject = m.group(1)
        run = m.group(2)
        nsources[name] = {
            "size": int(f["size"]), "fdt_rel": "", "fdt_size": 0,
            "files": [{"rel": name, "size": int(f["size"]), "url": str(f["url"])}],
            "meta": {"subject": subject, "run": run},
        }
    norder = sorted(nsources, key=natural_key)
    write_manifest(
        "nmed_t", "nmed_t", "nmed_t",
        "NMED-T raw HDF5 MAT7.3 X(1,T,129) @1000Hz uV -> GSN HydroCel 128+vertex -> bad-channel -> CAR -> spline 61ch -> 600s chunks",
        nsources, norder,
        assets={"sfp": str(ASSETS / "nmed_hydrocel128.sfp")},
        notes={"source": "Stanford SDR purl jn859kj8079 raw .mat only; Imputed/behavioral/Code skipped",
               "expected_reference_type": "average"},
    )

    # ---------------- Brandl2020 ----------------
    brandl_files = {f["name"]: f for f in json.loads(Path("/tmp/brandl_files.json").read_text())}
    brsources = {}
    for i in range(1, 17):
        name = f"pp{i}.mat"
        f = brandl_files[name]
        brsources[name] = {
            "size": int(f["size"]), "fdt_rel": "", "fdt_size": 0,
            "files": [{
                "rel": name, "size": int(f["size"]),
                "md5": str(f["md5"]).lower(),
                "url": f"https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/{f['uuid']}/content",
            }],
            "meta": {"subject": Path(name).stem},
        }
    brorder = sorted(brsources, key=natural_key)
    mnt = brandl_files["mnt.mat"]
    write_manifest(
        "brandl2020", "brandl2020", "brandl2020",
        "Brandl pp*.mat (calibration + 6 feedback runs + rest) 63ch @1000Hz uV -> mnt similarity -> standard_1005 spline 61ch -> 600s chunks",
        brsources, brorder,
        assets={"mnt_mat": str(ASSETS / "brandl_mnt.mat"),
                "mnt_md5": str(mnt["md5"]).lower(),
                "mnt_size": int(mnt["size"])},
        notes={"source": "TU Berlin DepositOnce Brandl2020 pp1..pp16; cnt_imp skipped",
               "expected_reference_type": "unknown"},
    )

    # ---------------- ds004621 ----------------
    census621 = json.loads(Path("/tmp/census_ds004621.json").read_text())
    files621 = {str(f["rel"]): int(f["size"]) for f in census621["files"]}
    trips: dict[str, dict[str, int]] = {}
    for rel, size in files621.items():
        if "/eeg/" not in rel:
            continue
        m = re.fullmatch(r"(sub-[^/]+)/eeg/([^/]+)_eeg\.(vhdr|vmrk|eeg)", rel)
        if not m:
            continue
        base = rel[: -(len(m.group(3)) + 1)]
        trips.setdefault(base, {})[m.group(3)] = size
    ds621_sources = {}
    for base, parts in trips.items():
        if set(parts) != {"vhdr", "vmrk", "eeg"}:
            raise RuntimeError(f"incomplete ds004621 triplet: {base} {parts}")
        subject = base.split("/")[0]
        fm = re.search(r"_task-([^_]+)_eeg$", base)
        task = fm.group(1) if fm else "unknown"
        flist = []
        for ext in ("vhdr", "eeg", "vmrk"):
            rel = f"{base}.{ext}"
            flist.append({
                "rel": rel, "size": int(files621[rel]),
                "url": f"https://s3.amazonaws.com/openneuro.org/ds004621/{rel}",
            })
        ds621_sources[base] = {
            "size": sum(int(files621[f"{base}.{e}"]) for e in ("vhdr", "eeg", "vmrk")),
            "fdt_rel": "", "fdt_size": 0,
            "files": flist,
            "meta": {"subject": subject, "task": task, "session": f"task-{task}"},
        }
    order621 = sorted(ds621_sources, key=natural_key)
    write_manifest(
        "ds004621", "ds004621", "brainvision",
        "BrainVision 127ch @1000Hz vectorized (drop O9/O10; normalize ear labels) -> standard_1005 spline 61ch -> 600s chunks",
        ds621_sources, order621,
        notes={"source": "OpenNeuro ds004621 167 BrainVision triplets / 42 subjects (sub-29 has no srt)",
               "expected_reference_type": "unknown"},
    )

    # ---------------- ds004718 ----------------
    census718 = json.loads(Path("/tmp/census_ds004718.json").read_text())
    files718 = {str(f["rel"]): int(f["size"]) for f in census718["files"]}
    excluded718 = ["sub-HK019", "sub-HK023", "sub-HK030", "sub-HK042", "sub-HK044", "sub-HK045"]
    ds718_sources = {}
    for rel, size in files718.items():
        if not rel.endswith(".set"):
            continue
        subject = rel.split("/")[0]
        if subject in excluded718:
            continue
        fdt_rel = rel[:-4] + ".fdt"
        if fdt_rel not in files718:
            raise RuntimeError(f"missing fdt for {rel}")
        files = [
            {"rel": rel, "size": size,
             "url": f"https://s3.amazonaws.com/openneuro.org/ds004718/{rel}"},
            {"rel": fdt_rel, "size": int(files718[fdt_rel]),
             "url": f"https://s3.amazonaws.com/openneuro.org/ds004718/{fdt_rel}"},
        ]
        ds718_sources[rel] = {
            "size": int(size) + int(files718[fdt_rel]),
            "fdt_rel": "", "fdt_size": 0,
            "files": files,
            "meta": {"subject": subject, "task": "lppHK"},
        }
    order718 = sorted(ds718_sources, key=natural_key)
    write_manifest(
        "ds004718", "ds004718", "eeglab_set",
        "EEGLAB .set/.fdt 56 standard EEG @1000Hz uV (M1/M2/aux excluded) -> standard_1005 spline 61ch -> 600s chunks",
        ds718_sources, order718,
        notes={
            "source": "OpenNeuro ds004718 45 complete subjects x 2 files = 90 files",
            "excluded_upstream_truncated": excluded718,
            "expected_reference_type": "unknown",
        },
    )

    # ---------------- THINGS-EEG2 ----------------
    things_sizes = {
        "sub-01": 11135024187, "sub-02": 12252888131, "sub-03": 9369195598,
        "sub-04": 13336721374, "sub-05": 11872023889, "sub-06": 11331529227,
        "sub-07": 11099310597, "sub-08": 13146079800, "sub-09": 10138407255,
        "sub-10": 13428438241,
    }
    things_guids = {
        "sub-01": "z3xya", "sub-02": "yjcqp", "sub-03": "5evgd", "sub-04": "6b4tq",
        "sub-05": "vxrja", "sub-06": "bcsm8", "sub-07": "wftvu", "sub-08": "xr4f9",
        "sub-09": "rh28b", "sub-10": "wf2xp",
    }
    tsources = {}
    for sub in sorted(things_sizes, key=natural_key):
        name = f"{sub}.zip"
        tsources[name] = {
            "size": int(things_sizes[sub]), "fdt_rel": "", "fdt_size": 0,
            "files": [{
                "rel": name, "size": int(things_sizes[sub]),
                "url": f"https://osf.io/download/{things_guids[sub]}/",
                "osf_guid": things_guids[sub],
            }],
            "meta": {"subject": sub},
        }
    torder = sorted(tsources, key=natural_key)
    write_manifest(
        "things2", "things2", "things_npy",
        "THINGS-EEG2 raw zip: 4 sessions x (train/test) raw_eeg_data 64xN float64 V @1000Hz (63 EEG + stim) -> standard_1005 spline 61ch -> 600s chunks",
        tsources, torder,
        notes={"source": "OSF 3jk45 Raw EEG 10 sub-01..10.zip; 8 npy entries per zip; Resting/Preprocessed/Source skipped",
               "expected_reference_type": "unknown"},
    )

    # ---------------- AHPHY-SLEEP ----------------
    ap_top = json.loads(Path("/tmp/next_probe_meta.json").read_text())["osf_ahphy"]["top"]
    ahsources = {}
    for f in ap_top:
        name = str(f.get("name", ""))
        if not re.fullmatch(r"EPCTL\d+(?:-2025)?\.zip", name):
            continue
        subject = re.match(r"(EPCTL\d+)", name).group(1)
        gid = f["id"]
        ahsources[name] = {
            "size": int(f["size"]), "fdt_rel": "", "fdt_size": 0,
            "files": [{
                "rel": name, "size": int(f["size"]),
                "url": f"https://files.de-1.osf.io/v1/resources/r26fh/providers/osfstorage/{gid}",
                "osf_id": gid,
                "osf_guid": (f.get("links", {}).get("download", "") or "").strip("/").split("/")[-1] or None,
            }],
            "meta": {"subject": subject, "zip_name": name},
        }
    ahorder = sorted(ahsources, key=natural_key)
    write_manifest(
        "ahphy_sleep", "ahphy_sleep", "ahphy_zip",
        "AHPHY-SLEEP zip: fixed EDF 83 EEG ch @1000Hz + polygraphy/annotations excluded -> positions similarity -> standard_1020 spline 61ch -> 600s chunks",
        ahsources, ahorder,
        assets={"positions_pos": str(ASSETS / "ahphy_positions.pos")},
        notes={"source": "OSF R26FH 29 EPCTL*.zip; only fixed EDF 83 EEG channels",
               "expected_reference_type": "unknown"},
    )


if __name__ == "__main__":
    main()
