#!/usr/bin/env python3
"""Coverage report: map the user's catalog (non-MOABB Scalp EEG + MOABB) to local state.
Ground truth = corpus/ dirs + upload done list. Table's own status markers ignored (per user)."""
import json, os

WORK = "/home/debian/data/eeg_work"
done = set(json.load(open(f"{WORK}/logs/ms_upload_state.json"))["done"])
corpus = set(os.listdir(f"{WORK}/corpus"))
# local status helper
def st(local_id):
    if local_id is None:
        return None
    if local_id in done:
        return "done"
    if local_id in corpus:
        return "ingesting/partial"
    return "not-started"

HELDOUT = {"isruc_sleep","chb_mit","faced","seed","siena","sleep_edf","bcic_2a","bnci2014_001","tuab","tuev"}

# (category, table_name, local_id, note)
# category: "nonMOABB" or "MOABB"
CAT = [
 # ===== non-MOABB Scalp EEG A.1-A.4 =====
 ("nonMOABB","HBN ds005505","ds005505","giant 1770GB held"),
 ("nonMOABB","TDBrain","tdbrain","needs ORCID; done via mirror"),
 ("nonMOABB","MIPDB",None,"110GB held"),
 ("nonMOABB","Cuban HBM",None,"Synapse register"),
 ("nonMOABB","Latin American BH",None,"Synapse register"),
 ("nonMOABB","LEMON ds000221","lemon",""),
 ("nonMOABB","Lifespan Resting ds005385","ds005385",""),
 ("nonMOABB","NMT Scalp EEG","nmt",""),
 ("nonMOABB","SzCORE",None,"benchmark framework, not new data"),
 ("nonMOABB","HarMNqEEG",None,"Synapse; tensors only no raw"),
 ("nonMOABB","Vianney2026 ds007358",None,""),
 ("nonMOABB","AHPHY-SLEEP",None,"150GB OSF"),
 ("nonMOABB","DREAM",None,"figshare; partial auth"),
 ("nonMOABB","BIDSleep",None,"no EEG waveforms -> drop"),
 ("nonMOABB","DOD-H/DOD-O",None,"PSG mostly"),
 ("nonMOABB","ISRUC-Sleep","isruc_sleep","HELDOUT forbidden"),
 ("nonMOABB","BCI Comp IV-1",None,""),
 ("nonMOABB","BCI IV-2a","bnci2014_001","HELDOUT forbidden (frozen eval)"),
 ("nonMOABB","BCI IV-2b",None,""),
 ("nonMOABB","PhysioNet MI eegmmidb",None,""),
 ("nonMOABB","OpenBMI",None,"209GB"),
 ("nonMOABB","High-Gamma",None,""),
 ("nonMOABB","Cho2017 Left-Right MI",None,""),
 ("nonMOABB","WAY-EEG-GAL",None,"Kaggle; dup of Grasp-and-Lift"),
 ("nonMOABB","Weibo 7-class",None,""),
 ("nonMOABB","Kaya binary MI","kaya",""),
 ("nonMOABB","Upper Limb MI",None,""),
 ("nonMOABB","Ofner upper limb","ofner_upperlimb",""),
 ("nonMOABB","Zuo 2025",None,""),
 ("nonMOABB","Stieger long-term",None,"377GB"),
 ("nonMOABB","Zhou 2020 ZJU",None,""),
 ("nonMOABB","BNCI2020_001",None,""),
 ("nonMOABB","Chang 2025","chang2025",""),
 ("nonMOABB","Gao 2026",None,""),
 ("nonMOABB","Cross-Environment MI ds007221",None,"held"),
 ("nonMOABB","VitalDB",None,"94GB BIS/EEG tracks"),
 # ===== non-MOABB Scalp EEG A.5-A.12 =====
 ("nonMOABB","EmoEEG-MC","ds005540",""),
 ("nonMOABB","FACED","faced","HELDOUT forbidden (frozen eval)"),
 ("nonMOABB","DENS ds003751","ds003751",""),
 ("nonMOABB","BCI-NER Challenge",None,"Kaggle register"),
 ("nonMOABB","bi2014b/2015a/2015b",None,""),
 ("nonMOABB","ERP Core",None,""),
 ("nonMOABB","Nencki-Symfonia ds004621","ds004621","USER-SIGSTOP paused"),
 ("nonMOABB","PURSUE ds007096/07137/07139/07052/07056/07069","ds007096","6 accessions done"),
 ("nonMOABB","SADT Driving",None,""),
 ("nonMOABB","TxState Resting",None,"dup of Resting State"),
 ("nonMOABB","SPIS Resting ds003061","ds003061",""),
 ("nonMOABB","BIDS EEG Meditation","meditation",""),
 ("nonMOABB","Iowa PD resting ds008768",None,"author pause-use warning"),
 ("nonMOABB","Iowa PD/DBS ds008875","ds008875",""),
 ("nonMOABB","COVID-19 ds009198","ds009198",""),
 ("nonMOABB","Le Petit Prince ds004718","ds004718","PARTIAL"),
 ("nonMOABB","ZuCo",None,""),
 ("nonMOABB","ChineseEEG ds004952",None,"giant 697GB held"),
 ("nonMOABB","ChineseEEG-2","chineseeeg2",""),
 ("nonMOABB","Chisco ds005170","ds005170","IN PROGRESS streaming"),
 ("nonMOABB","Kara-One",None,""),
 ("nonMOABB","Inner Speech Nieto ds003626","ds003626",""),
 ("nonMOABB","ChineseInnerSpeech ds008809","ds008809",""),
 ("nonMOABB","THINGS-EEG2",None,"241GB OSF"),
 ("nonMOABB","THINGS-EEG ds003825","ds003825",""),
 ("nonMOABB","EEG-ImageNet",None,""),
 ("nonMOABB","FOODEEG ds007012","ds007012",""),
 ("nonMOABB","OpenMIIR",None,""),
 ("nonMOABB","NMED-T/H/M/E/RP",None,"only T/H public"),
 ("nonMOABB","Auditory EEG",None,""),
 ("nonMOABB","MUSIN-G ds003774","ds003774",""),
 ("nonMOABB","Affective Music ds002721","ds002721",""),
 ("nonMOABB","3M-CPSEED ds006465","ds006465",""),
 ("nonMOABB","Siena Scalp","siena","HELDOUT forbidden"),
 ("nonMOABB","CHB-MIT","chb_mit","HELDOUT forbidden"),
 ("nonMOABB","Parkinson ds002778","ds002778",""),
 ("nonMOABB","Alzheimer/FTD ds006036","ds006036",""),
 ("nonMOABB","UCI EEG Alcoholism",None,""),
 ("nonMOABB","OpenNeuro Clinical ds004504+ds003490","ds004504",""),
 ("nonMOABB","Juvenile offenders ds006923",None,""),
 ("nonMOABB","PD mortality ds007020","ds007020",""),
 ("nonMOABB","CLN3/Batten ds008896",None,""),
 ("nonMOABB","Laser pain ds005280","ds005280",""),
 ("nonMOABB","PD resting+walking ds007526","ds007526",""),
 ("nonMOABB","ValidPain2 ds008115",None,""),
 ("nonMOABB","PhysioNet Sleep-EDF","sleep_edf","HELDOUT forbidden"),
 ("nonMOABB","Helsinki Neonatal","helsinki",""),
 # ===== MOABB & MEG-fNIRS A.13-A.15 =====
 ("MOABB","Dreyer2023A/B/C",None,""),
 ("MOABB","Yang2025",None,"65.6GB mixed bdf+mat deferred"),
 ("MOABB","Ma2020",None,"disk-blocked earlier"),
 ("MOABB","Jeong2020",None,"326GB"),
 ("MOABB","Forenzo2023",None,"mat_trial DROP"),
 ("MOABB","TrianaGuzman2024 ds005342",None,""),
 ("MOABB","Rozado2015",None,""),
 ("MOABB","Brandl2020",None,""),
 ("MOABB","Wairagkar2018",None,""),
 ("MOABB","GrosseWentrup2009",None,""),
 ("MOABB","BNCI2015_001",None,""),
 ("MOABB","Liu2024","liu2024",""),
 ("MOABB","Kumar2024",None,""),
 ("MOABB","Yi2025",None,""),
 ("MOABB","Liu2025","liu2025","QUEUED bdf subset; full held"),
 ("MOABB","GuttmannFlury2025_MI","guttmann_mi","parallel downloading"),
 ("MOABB","HefmiIch2025",None,""),
 ("MOABB","AguileraRodriguez2025","aguilera",""),
 ("MOABB","BNCI2024_001",None,""),
 ("MOABB","BNCI2025_001",None,""),
 ("MOABB","Tavakolan2017",None,"nested zip"),
 ("MOABB","Lee2019_ERP",None,"dup of OpenBMI"),
 ("MOABB","BNCI2015_009",None,""),
 ("MOABB","Mainsah2025_Q/R/A-P/S1/S2",None,""),
 ("MOABB","GuttmannFlury2025_P300",None,"deferred (28.4GB)"),
 ("MOABB","Lee2021Mobile_ERP",None,""),
 ("MOABB","Zheng2020",None,"mat_trial DROP"),
 ("MOABB","EPFLP300","epflp300",""),
 ("MOABB","Sosulski2019",None,""),
 ("MOABB","Cattan2019_VR",None,""),
 ("MOABB","BNCI2015_010",None,""),
 ("MOABB","BNCI2014_009/2015_003",None,""),
 ("MOABB","Kojima2024B","kojima2024b",""),
 ("MOABB","Huebner2017/2018",None,"mat_trial DROP"),
 ("MOABB","Simoes2020",None,"mat_trial DROP"),
 ("MOABB","Speier2017","speier2017",""),
 ("MOABB","Chailloux2020 ds003190",None,""),
 ("MOABB","RomaniBF2025ERP",None,"csv only DROP"),
 ("MOABB","BNCI2016_002","bnci2016_002",""),
 ("MOABB","BNCI2020_002",None,""),
 ("MOABB","BCIComp2020WalkingERP",None,""),
 ("MOABB","Lee2024_TV/DL/EL/BS/AC",None,""),
 ("MOABB","Zhang2025",None,""),
 ("MOABB","Kaneshiro2015",None,""),
 ("MOABB","Liu2020BETA","liu2020beta",""),
 ("MOABB","Liu2022EldBETA",None,"tar.gz unprobed"),
 ("MOABB","Lee2019_SSVEP",None,"dup of OpenBMI"),
 ("MOABB","Kim2025BetaRange",None,""),
 ("MOABB","Dong2023",None,""),
 ("MOABB","Wang2016",None,""),
 ("MOABB","Han2024Fatigue",None,"mat_trial DROP"),
 ("MOABB","GuttmannFlury2025_SSVEP",None,"deferred"),
 ("MOABB","Lee2021Mobile_SSVEP",None,""),
 ("MOABB","MAMEM1/2/3",None,""),
 ("MOABB","Nakanishi2015",None,""),
 ("MOABB","Chen2017SingleFlicker",None,""),
 ("MOABB","Kalunga2016",None,""),
 ("MOABB","Wang2021Combined","wang2021",""),
 ("MOABB","Thielen2021",None,""),
 ("MOABB","MartinezCagigal2023",None,""),
 ("MOABB","Thielen2015","thielen2015",""),
 ("MOABB","CastillosCVEP/BurstVEP",None,"eeglab .set"),
 ("MOABB","Nguyen2017_V/S/L/SL",None,"mat_trial DROP"),
 ("MOABB","Cattan2019_PHMD",None,""),
 ("MOABB","Hinss2021",None,"eeglab .set unverified"),
 ("MOABB","Rodrigues2017",None,""),
 ("MOABB","ds000117",None,"MEG+EEG fif"),
 ("MOABB","HAD-MEEG ds007353",None,"MEG+EEG"),
 ("MOABB","Pressel2016",None,"mat_trial DROP"),
]

rows = []
for cat, name, lid, note in CAT:
    status = st(lid)
    # override with note-driven status
    if "HELDOUT" in note:
        status = "heldout-excluded"
    elif "DROP" in note:
        status = "drop"
    elif status is None:
        status = "not-started"
    rows.append((cat, name, lid or "-", status, note))

# aggregate
from collections import Counter, defaultdict
agg = defaultdict(Counter)
for cat, name, lid, status, note in rows:
    agg[cat][status] += 1

for cat in ["nonMOABB", "MOABB"]:
    total = sum(agg[cat].values())
    print(f"\n===== {cat} =====  total catalog entries={total}")
    for status, n in agg[cat].most_common():
        print(f"  {status:20s} {n:3d}  ({100*n/total:.0f}%)")
    done_n = agg[cat].get("done", 0)
    print(f"  --> DONE coverage: {done_n}/{total} = {100*done_n/total:.0f}%")

# detail: list done and the actionable not-started
print("\n===== DONE datasets (local truth) =====")
for cat, name, lid, status, note in rows:
    if status == "done":
        print(f"  [{cat}] {name}  ({lid})")

print("\n===== actionable NOT-STARTED (viable, no blocker noted) =====")
for cat, name, lid, status, note in rows:
    if status == "not-started" and not any(k in note for k in ["held","register","dup","giant","framework","no EEG","PSG","auth","pause","tensors"]):
        print(f"  [{cat}] {name}  {note}")

print("\n===== DROP list =====")
for cat, name, lid, status, note in rows:
    if status == "drop":
        print(f"  [{cat}] {name}  ({note})")

print("\n===== HELD / blocked =====")
for cat, name, lid, status, note in rows:
    if status in ("ingesting/partial",) or (status=="not-started" and any(k in note for k in ["held","giant","register","pause","dup"])):
        print(f"  [{cat}] {name}  status={status}  {note}")
