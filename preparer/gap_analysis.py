#!/usr/bin/env python3
"""Gap analysis: which <50GB datasets in MOABB and Scalp-EEG(nonMOABB) are NOT yet covered.
Ground truth coverage = upload done list + corpus/ dirs. Sizes = note-parse + scout real + table dict.
Reflects recent scout drop/dedup decisions."""
import json, os, re
WORK = "/home/debian/data/eeg_work"
done = set(json.load(open(f"{WORK}/logs/ms_upload_state.json"))["done"])
corpus = set(os.listdir(f"{WORK}/corpus"))

# ---- parse CAT catalog from coverage_report.py ----
src = open(f"{WORK}/coverage_report.py").read()
cat_block = src[src.index("CAT = ["): src.index("]", src.index("CAT = ["))]
CAT = re.findall(r'\("(nonMOABB|MOABB)",\s*"([^"]+)",\s*(None|"[^"]*"),\s*"([^"]*)"\)', cat_block)

# ---- scout real sizes (MOABB-NEMAR) ----
scout = {}
try:
    for e in json.load(open(f"{WORK}/logs/scout_moabb_parallel.json")):
        scout[e["name"]] = e
except Exception:
    pass

# ---- size map from user's table (GB). key = catalog table_name ----
TABLE_GB = {
 # nonMOABB
 "HBN ds005505":1770,"TDBrain":54.81,"MIPDB":110.3,"Cuban HBM":27,"Latin American BH":30,
 "LEMON ds000221":126.9,"Lifespan Resting ds005385":74.07,"NMT Scalp EEG":13.8,
 "Vianney2026 ds007358":16.1,"AHPHY-SLEEP":150,"DREAM":80,"DOD-H/DOD-O":58.1,"ISRUC-Sleep":17.67,
 "BCI Comp IV-1":1.37,"BCI IV-2a":1.38,"BCI IV-2b":0.66,"PhysioNet MI eegmmidb":3.4,
 "OpenBMI":209,"High-Gamma":31.3,"Cho2017 Left-Right MI":16.7,"WAY-EEG-GAL":1.12,"Weibo 7-class":5.64,
 "Kaya binary MI":1.2,"Upper Limb MI":6.19,"Ofner upper limb":34,"Zuo 2025":19.4,"Stieger long-term":377,
 "Zhou 2020 ZJU":94.6,"BNCI2020_001":8.67,"Chang 2025":3.5,"Gao 2026":75.4,
 "Cross-Environment MI ds007221":143.6,"EmoEEG-MC":70.4,"FACED":31.4,"DENS ds003751":4.46,
 "BCI-NER Challenge":2,"bi2014b/2015a/2015b":25.9,"ERP Core":14.1,"Nencki-Symfonia ds004621":77.4,
 "PURSUE ds007096/07137/07139/07052/07056/07069":72,"SADT Driving":18.21,"TxState Resting":1.2,
 "SPIS Resting ds003061":0.3,"BIDS EEG Meditation":5.69,"Iowa PD resting ds008768":59.2,
 "Iowa PD/DBS ds008875":9.34,"COVID-19 ds009198":1.5,"Le Petit Prince ds004718":37.03,"ZuCo":19.3,
 "ChineseEEG ds004952":697,"ChineseEEG-2":56.3,"Chisco ds005170":262,"Kara-One":24,
 "Inner Speech Nieto ds003626":24.6,"ChineseInnerSpeech ds008809":40.44,"THINGS-EEG2":241.5,
 "THINGS-EEG ds003825":55.5,"EEG-ImageNet":15.88,"FOODEEG ds007012":91.1,"OpenMIIR":5.88,
 "NMED-T/H/M/E/RP":57,"Auditory EEG":0.79,"MUSIN-G ds003774":10.1,"Affective Music ds002721":3.4,
 "3M-CPSEED ds006465":14.1,"Siena Scalp":13,"CHB-MIT":42.6,"Parkinson ds002778":0.4,
 "Alzheimer/FTD ds006036":1.8,"UCI EEG Alcoholism":0.76,"OpenNeuro Clinical ds004504+ds003490":9.6,
 "Juvenile offenders ds006923":8.1,"PD mortality ds007020":1.7,"CLN3/Batten ds008896":0.3,
 "Laser pain ds005280":45,"PD resting+walking ds007526":4.26,"ValidPain2 ds008115":0.13,
 "PhysioNet Sleep-EDF":8.1,"Helsinki Neonatal":4.3,"VitalDB":94.2,
 # MOABB (table estimates; scout real overrides where available)
 "Dreyer2023A/B/C":15.8,"Yang2025":65.6,"Ma2020":29.8,"Jeong2020":326,"Forenzo2023":184,
 "TrianaGuzman2024 ds005342":2.03,"Rozado2015":1.2,"Brandl2020":1.2,"Wairagkar2018":1.2,
 "GrosseWentrup2009":1.2,"BNCI2015_001":2.83,"Liu2024":1.1,"Kumar2024":1.2,"Yi2025":1.2,
 "Liu2025":1.2,"GuttmannFlury2025_MI":33.6,"HefmiIch2025":1.2,"AguileraRodriguez2025":1.2,
 "BNCI2024_001":1.2,"BNCI2025_001":36.5,"Tavakolan2017":1.2,"Lee2019_ERP":0,"BNCI2015_009":1.2,
 "Mainsah2025_Q/R/A-P/S1/S2":44.6,"GuttmannFlury2025_P300":1.2,"Lee2021Mobile_ERP":1.2,
 "Zheng2020":1.2,"EPFLP300":1.2,"Sosulski2019":6.15,"Cattan2019_VR":1.2,"BNCI2015_010":1.2,
 "BNCI2014_009/2015_003":1.2,"Kojima2024B":1.2,"Huebner2017/2018":10,"Simoes2020":1.2,
 "Speier2017":1.2,"Chailloux2020 ds003190":1.2,"RomaniBF2025ERP":1.2,"BNCI2016_002":1.2,
 "BNCI2020_002":1.2,"BCIComp2020WalkingERP":1.2,"Lee2024_TV/DL/EL/BS/AC":1.2,"Zhang2025":1.2,
 "Kaneshiro2015":3.5,"Liu2020BETA":7.72,"Liu2022EldBETA":34.8,"Lee2019_SSVEP":0,
 "Kim2025BetaRange":16.5,"Dong2023":1.04,"Wang2016":6.48,"Han2024Fatigue":1.2,
 "GuttmannFlury2025_SSVEP":1.2,"Lee2021Mobile_SSVEP":1.2,"MAMEM1/2/3":8,"Nakanishi2015":0.2,
 "Chen2017SingleFlicker":1.2,"Kalunga2016":1.2,"Wang2021Combined":1.2,"Thielen2021":3.16,
 "MartinezCagigal2023":1.2,"Thielen2015":10.9,"CastillosCVEP/BurstVEP":0.64,
 "Nguyen2017_V/S/L/SL":1.2,"Cattan2019_PHMD":1.2,"Hinss2021":1.2,"Rodrigues2017":1.2,
 "ds000117":0,"HAD-MEEG ds007353":0,"Pressel2016":1.2,"Bi2014b":25.9,"Weibo2014":5.64,
}

def note_size(note):
    m = re.search(r'(\d+(?:\.\d+)?)\s*GB', note)
    return float(m.group(1)) if m else None

def _norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())

# covered tokens = done ids + corpus dirs, normalized
COVERED = {_norm(x) for x in done} | {_norm(x) for x in corpus}
# explicit name->localid aliases for catalog entries whose local_id is None but are covered
ALIAS = {
 "Wairagkar2018":"wairagkar2018","CastillosCVEP/BurstVEP":"castilloscvep","Kumar2024":"kumar2024",
 "Bi2014b":"bi2014b","Hinss2021":"hinss2021","Weibo2014":"weibo2014","BNCI2015_010":"bnci2015_010",
 "Kalunga2016":"kalunga2016","ChineseInnerSpeech ds008809":"ds008809",
}
MEG = {"ds000117","HAD-MEEG ds007353"}  # MEG(+EEG) datasets, not scalp-EEG <50G plan

def status(local_id, name):
    cands = set()
    if local_id: cands.add(_norm(local_id))
    cands.add(_norm(name))
    if name in ALIAS: cands.add(_norm(ALIAS[name]))
    if cands & COVERED:
        # done if any candidate in done, else ingesting/partial (in corpus only)
        if {_norm(x) for x in done} & cands: return "done"
        return "ingesting/partial"
    return "not-started"

# recent scout-driven drops (queue edits) + catalog DROP notes + held
RECENT_DROP = {"HefmiIch2025","Zhang2025","Kim2025BetaRange","BNCI2014_009","Chailloux2020 ds003190","Kaneshiro2015","Nakanishi2015","Dong2023"}
DUP_DROP = {"Lee2021Mobile_SSVEP","Rodrigues2017","Lee2019_ERP","Lee2019_SSVEP","TxState Resting","WAY-EEG-GAL"}

def size_of(name, note):
    # scout real raw size overrides (MOABB-NEMAR), reliable for bdf/edf
    s = scout.get(name)
    if s and s.get("ext") in (".bdf", ".edf") and s.get("raw_gb"):
        return s["raw_gb"], "scout"
    n = note_size(note)
    if n: return n, "note"
    if name in TABLE_GB: return TABLE_GB[name], "table"
    return None, "?"

rows = []
for cat, name, lid, note in CAT:
    lid = None if lid == "None" else lid.strip('"')
    if name in MEG:
        continue  # MEG(+EEG) datasets excluded from scalp-EEG <50G plan
    st = status(lid, name)
    gb, gsrc = size_of(name, note)
    held = any(k in note.lower() for k in ["held","register","paused","pause-use","dup of","forbidden","deferred","giant"])
    isdrop = ("DROP" in note) or (name in RECENT_DROP) or (name in DUP_DROP)
    sc = scout.get(name) or {}
    rows.append({"cat":cat,"name":name,"lid":lid,"note":note,"status":st,"gb":gb,"gsrc":gsrc,"held":held,"drop":isdrop,
                 "nch":sc.get("nch"),"coords":sc.get("coords_resolvable"),"ext":sc.get("ext")})

def show(cat):
    print(f"\n================ {cat} : <50GB NOT-covered ================")
    sel = [r for r in rows if r["cat"]==cat and r["status"]=="not-started" and not r["drop"] and not r["held"]
           and r["gb"] is not None and r["gb"]<50]
    sel.sort(key=lambda r:r["gb"])
    print(f"{'dataset':<38}{'GB':>7}  {'src':<6}{'ext':<6}{'nch':>5}{'coords':>9}  note")
    for r in sel:
        print(f"{r['name']:<38}{r['gb']:>7}  {r['gsrc']:<6}{str(r['ext'] or ''):<6}{str(r['nch'] or ''):>5}{str(r['coords'] or ''):>9}  {r['note'][:36]}")
    print(f"--> {len(sel)} datasets, total ~{sum(r['gb'] for r in sel):.1f} GB")
    # also show not-covered but size unknown or >=50 or held, briefly
    unk = [r for r in rows if r["cat"]==cat and r["status"]=="not-started" and not r["drop"] and r["gb"] is None]
    big = [r for r in rows if r["cat"]==cat and r["status"]=="not-started" and not r["drop"] and not r["held"] and r["gb"] is not None and r["gb"]>=50]
    heldn = [r for r in rows if r["cat"]==cat and r["status"]=="not-started" and not r["drop"] and r["held"]]
    print(f"   (also not-covered: size-unknown={len(unk)}, >=50GB={len(big)}, held/blocked={len(heldn)})")
    if unk: print("   size-unknown:", ", ".join(r["name"] for r in unk[:20]))
    if big: print("   >=50GB:", ", ".join(f"{r['name']}({r['gb']:.0f}G)" for r in big[:20]))

show("nonMOABB")
show("MOABB")
