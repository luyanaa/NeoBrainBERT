#!/usr/bin/env python3
"""Build the MOABB->NEMAR candidate queue: map viable MOABB small datasets to NEMAR ids + sizes."""
import json, os, re, urllib.request

IDX = "/tmp/nemar_index.json"
if not os.path.exists(IDX):
    urllib.request.urlretrieve("https://data.nemar.org/", IDX)
idx = json.load(open(IDX))["datasets"]

# viable MOABB candidates (from coverage report: not-started, not drop, not giant-deferred)
# (moabb_name, match_keywords, table_size_GB)
CANDS = [
    ("Dreyer2023A/B/C", ["dreyer"], 15.8),
    ("TrianaGuzman2024", ["triana"], 2.03),
    ("Rozado2015", ["rozado"], 1.2),
    ("Brandl2020", ["brandl"], 1.2),
    ("Wairagkar2018", ["wairagkar"], 1.2),
    ("GrosseWentrup2009", ["grosse"], 1.2),
    ("BNCI2015_001", ["bnci 2015-001","bnci2015_001","001-2015"], 2.83),
    ("Kumar2024", ["kumar"], 1.2),
    ("Yi2025", ["yi 2025","yi2025"], 1.2),
    ("HefmiIch2025", ["hefmi"], 1.2),
    ("BNCI2024_001", ["bnci 2024-001","2024-001"], 1.2),
    ("BNCI2025_001", ["bnci 2025-001","2025-001","001-2025"], 36.5),
    ("BNCI2015_009", ["bnci 2015-009","2015-009"], 1.2),
    ("Mainsah2025", ["mainsah","bigp3bci","p300"], 44.6),
    ("Lee2021Mobile_ERP", ["lee 2021","mobile"], 1.2),
    ("Sosulski2019", ["sosulski"], 6.15),
    ("Cattan2019_VR", ["cattan","vr"], 1.2),
    ("Cattan2019_PHMD", ["cattan","phmd"], 1.2),
    ("BNCI2015_010", ["bnci 2015-010","2015-010"], 1.2),
    ("BNCI2014_009", ["bnci 2014-009","2014-009"], 1.2),
    ("Chailloux2020", ["chailloux"], 1.2),
    ("BNCI2020_002", ["bnci 2020-002","2020-002"], 1.2),
    ("BCIComp2020WalkingERP", ["walking","bci comp 2020"], 1.2),
    ("Lee2024", ["lee 2024","home-appliance"], 1.2),
    ("Zhang2025", ["zhang 2025"], 1.2),
    ("Kaneshiro2015", ["kaneshiro"], 3.5),
    ("Kim2025BetaRange", ["kim 2025","betarange","beta range"], 16.5),
    ("Dong2023", ["dong 2023"], 1.04),
    ("Wang2016", ["wang 2016"], 6.48),
    ("Lee2021Mobile_SSVEP", ["lee 2021","ssvep","mobile"], 1.2),
    ("MAMEM", ["mamem"], 8.0),
    ("Nakanishi2015", ["nakanishi"], 0.2),
    ("Chen2017SingleFlicker", ["chen 2017","single flicker","single-flicker"], 1.2),
    ("Kalunga2016", ["kalunga"], 1.2),
    ("Thielen2021", ["thielen 2021"], 3.16),
    ("MartinezCagigal2023", ["martinez","cagigal"], 1.2),
    ("Rodrigues2017", ["rodrigues"], 1.2),
    ("Hinss2021", ["hinss"], 1.2),
    ("CastillosCVEP", ["castillos","cvep","burstvep"], 0.64),
    ("EPFLP300", ["epfl","p300"], 1.2),
    ("Ofner2017", ["ofner"], 6.19),
    ("Cho2017", ["cho 2017"], 16.7),
    ("Zhou2020", ["zhou 2020","zju"], 94.6),
    ("Lee2019", ["lee 2019","openbmi","gigadb"], 209),
    ("PhysioNetMI", ["eegmmidb","motor movement","physionet mi"], 3.4),
    ("Weibo2014", ["weibo"], 5.64),
    ("HighGamma", ["high-gamma","high gamma","tibor"], 31.3),
    ("ERPcore", ["erp core","erpcore"], 14.1),
    ("Bi2014b", ["bi2014","bi 2014","brain invader"], 25.9),
]

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

results = []
for name, kws, size in CANDS:
    match = None
    for e in idx:
        t = norm(e.get("title") or "")
        if all(norm(k) in t for k in kws):
            match = e
            break
    results.append((name, size, match["id"] if match else None,
                    (match.get("title") or "")[:55] if match else "NO NEMAR MATCH"))

results.sort(key=lambda r: r[1])  # small first
print(f"{'MOABB dataset':28s} {'GB':>6s}  {'NEMAR':9s} title")
matched = 0
for name, size, nid, title in results:
    if nid:
        matched += 1
    print(f"{name:28s} {size:6.1f}  {str(nid):9s} {title}")
print(f"\nmatched {matched}/{len(results)} to NEMAR")
json.dump([{"name": n, "size_gb": s, "nemar": nid, "title": t} for n, s, nid, t in results],
          open("moabb_nemar_queue.json", "w"), indent=1)
print("saved moabb_nemar_queue.json")
