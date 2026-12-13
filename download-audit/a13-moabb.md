## Repo/platform cheat-sheet entries found

- **MOABB (primary route)** — `pip install moabb` (PyPI current release **1.7.2**, Python ≥3.11; GitHub `develop` is 1.8.0). API: `from moabb.datasets import X; X().get_data()` → auto-downloads and caches under `~/mne_data` (override with `MNE_DATASETS_<SIGNIFIER>_PATH`). Per-dataset docs: `https://moabb.neurotechx.com/docs/generated/moabb.datasets.<ClassName>.html`. All 103 dataset classes in this slice were confirmed present in the released 1.7.2 sdist (checked by class-definition grep), not just on `develop`. Open, no registration.
- **BNCI Horizon 2020** — `https://bnci-horizon-2020.eu/database/data-sets`, free click-through per dataset (no login), serves per-dataset `.zip`; also reachable over plain `http://`. Live (HTTP 200) at audit time. Hosts BNCI2003/2014/2015/2016/2019/2020/2024/2025 families, plus Ofner2017 and Wang2016 mirrors.
- **GigaDB open S3 (Wasabi, ap-northeast-1)** — `https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/<accession>/`. Object GET works anonymously (verified `Range` request on `100295/mat_data/s01.mat` → HTTP 206); directories themselves return 403, so you must know filenames (MOABB does). Cho2017 = `100295`, Lee2019 = `100542`. DOIs `10.5524/100295`, `10.5524/100542`.
- **PhysioNet** — open, no login for these: `https://physionet.org/content/bigp3bci/1.0.0/` (Mainsah2025; MOABB reads `physionet.org/files/bigp3bci/1.0.0/`) and `https://archive.physionet.org/physiobank/database/mssvepdb/` (MAMEM1/2/3 = `dataset1/`, `dataset2/`, `dataset3/`). MOABB rewrites PhysioNet URLs to the anonymous mirror `https://physionet-open.s3.amazonaws.com`.
- **OpenNeuro** — open S3, `https://openneuro.org/datasets/dsXXXXXX` + `https://s3.amazonaws.com/openneuro.org/dsXXXXXX/`. Used: ds005342 (TrianaGuzman2024), ds003626 (Nieto2022), ds003190 (Chailloux2020). NEMAR mirrors (`nemar.org/dataset/on003626`) are used by MOABB for some, with the S3 path as primary.
- **Zenodo** — per-record open `.zip`/BIDS archives, `https://zenodo.org/records/<id>/files/...`. ~15 datasets in this slice are served from Zenodo, many as MOABB-curated re-uploads (record IDs in the 18–19 M range, i.e. 2025 ingests of older data).
- **figshare** — DOI form `10.6084/m9.figshare.<id>`; direct file fetch via `https://ndownloader.figshare.com/files/<file_id>` and API `https://api.figshare.com/v2`. DOIs resolve (HTTP 202 = anti-bot interstitial, not an error).
- **OSF** — `https://osf.io/<code>/`, direct file via `https://osf.io/download/<file_id>/` (Dreyer2023 = **osf.io/8tdk5**, multi-GB BIDS). Open.
- **Harvard Dataverse** — `https://dataverse.harvard.edu/api/access/datafile/<id>`, DOI `10.7910/DVN/<id>`. Used by Ma2020, Rozado2015, Weibo2014, Kojima2024B, Speier2017 (DVN/PHHHB6), Kaya2018 (Kaya2018 uses figshare, not Dataverse).
- **TU Berlin (two separate hosts)** — `https://doc.ml.tu-berlin.de/hBCI/` for Shin2017 (GNU-GPL checkbox on the page, then direct `EEG/EEG_01-29.zip` and `NIRS/NIRS_01-29.zip`; also `http://doc.ml.tu-berlin.de/bbci/BNCIHorizon2020-EmergencyBraking/` for BNCI2016_002); and `https://depositonce.tu-berlin.de/handle/11303/10934.2` (Brandl2020, bitstreams via `api-depositonce.tu-berlin.de`).
- **Radboud DCC** — `https://public.data.ru.nl/dcc/DSC_2018.00047_553_v3` (Thielen2015) and `.../DSC_2018.00122_448_v3` (Thielen2021, DOI `10.34973/9txv-z787`). Direct HTTPS, open.
- **UVaDOC (Universidad de Valladolid)** — `https://uvadoc.uva.es/handle/10324/70945` (Pary) and `/70973` (Checker); DOIs `10.71569/025s-eq10`, `10.71569/7c67-v596`. Open.
- **TU Graz (lampx)** — `https://lampx.tugraz.at/~bci/database/001-2025/` (BNCI2025_001), `/002-2025/`. Root returns 403 to directory listing but is the source MOABB uses; open per-file.
- **Stanford PURL** — `https://purl.stanford.edu/bq914sc3730` (Kaneshiro2015), files under `stacks.stanford.edu/file/bq914sc3730`. Open.
- **EPFL** — legacy `http://bci.epfl.ch/p300` is **dead/unreachable** (DNS resolves into a filtered range; HTTP 000). Working mirror used by MOABB: `http://documents.epfl.ch/groups/m/mm/mmspg/www/BCI/p300/subject<N>.zip` (verified HTTP 200).
- **Tsinghua BCI lab** — `https://bci.med.tsinghua.edu.cn/upload/liubingchuan/` (Liu2020BETA) and `http://www.thubci.com/uploads/down/` (Wang2016 mirror). BETA host confirmed live via its `description.pdf`; `thubci.com` unreachable from this network.
- **FreiDok (Univ. Freiburg)** — `https://freidok.uni-freiburg.de/data/154576` (Sosulski2019), single download `.../dnb/download/154576`. Open.
- **Mendeley Data** — `https://data.mendeley.com/public-files/datasets/57g8z63tmy/files/<uuid>/file_downloaded` (AguileraRodriguez2025). Open.
- **KiltHub (CMU)** — `https://kilthub.cmu.edu/articles/dataset/23677098` (Forenzo2023). Open.
- **University of Reading research data** — `https://researchdata.reading.ac.uk/117/` (Wairagkar2018), direct `.../117/2/EEG_finger_tapping_data.zip`. Open.
- **HuggingFace** — `https://huggingface.co/datasets/Perun-w/ZJU-MI-EEG` (Zhou2020 mirror; MOABB primary is a Zenodo record).
- **GitHub raw** — `https://github.com/mnakanishi/12JFPM_SSVEP/raw/master/data/` (Nakanishi2015), `https://github.com/jml226/Home-Appliance-Control-Dataset` (Lee2024), `https://github.com/neuroergoISAE/burst_codes` (Castillos2023, data actually on Zenodo).
- **G-Node — NOT usable.** `https://gin.g-node.org/neurotech_2021/stieger2021` and even `https://gin.g-node.org/neurotech_2021/` return **404**; the G-Node search API returns no `stieger` repository. Stieger2021 has moved to figshare (see below). The doc's "Open (G-Node)" is stale.

## Per-dataset verification

### Stieger2021
- status: corrected
- download: `moabb.datasets.Stieger2021().get_data()` → pulls MAT files from `https://ndownloader.figshare.com/files/` (DOI `10.6084/m9.figshare.13123148`, ~377 GB); open, no registration. G-Node path is 404 and no longer a source.
- notes: 62 electrodes recorded, 60 retained after montage intersection — not 64. 1,000 Hz / 62 subjects / 7–11 sessions / 250 K trials confirmed.

### Cho2017
- status: corrected
- download: `Cho2017().get_data()` → GigaDB S3 `.../10.5524/100001_101000/100295/mat_data/s01.mat`…`s52.mat` (DOI `10.5524/100295`); open, anonymous object GET.
- notes: one recorded session per subject (doc's "5–6 sessions" is wrong). 52 subj / 64 ch / 512 Hz / 10,520 trials confirmed. Duplicate of "Left/Right Hand MI" (A.3, line 58), which lists it as 1,000 Hz.

### Lee2019_MI
- status: verified
- download: `Lee2019_MI().get_data()` → GigaDB S3 `.../100001_101000/100542/` (DOI `10.5524/100542`); open.
- notes: 54 / 62 / 1,000 Hz / 2 sessions confirmed; 10,800 trials (doc ~11,000).

### Dreyer2023 (A+B+C)
- status: verified
- download: `Dreyer2023A/B/C` or aggregated `Dreyer2023().get_data()` → OSF project `https://osf.io/8tdk5/` (files via `https://files.de-1.osf.io/v1/resources/8tdk5/providers/osfstorage/`); open.
- notes: 60+21+6 = 87 subjects, 27 ch, 512 Hz confirmed; 20,800 trials.

### Yang2025
- status: verified
- download: `Yang2025().get_data()` → figshare `https://plus.figshare.com/articles/dataset/22671172` (`ndownloader.figshare.com/files/51001884`); open.
- notes: 64-ch recording (59 retained). MOABB now exposes it as two variants: 2C (51 subjects, left/right) and 3C (11 subjects, +feet); 62 is their sum, so "62 / 3-class" conflates the two.

### Zuo2025
- status: verified
- download: `Zuo2025().get_data()` → figshare article `28740260` (`ndownloader.figshare.com/files/{file_id}`); open.
- notes: 30 / 30 / 500 Hz / 2 classes / 5 sessions / 15,000 trials confirmed.

### Ma2020
- status: corrected
- download: `Ma2020().get_data()` → Harvard Dataverse DOI `10.7910/DVN/RBN3XG` (`dataverse.harvard.edu/api/access/datafile/`); open.
- notes: sampled at 1,000 Hz (65 ch recorded, 3 auxiliary dropped → 62), not 200 Hz. 25 subj / 15 sessions / 15,000 trials confirmed.

### Jeong2020
- status: verified
- download: `Jeong2020().get_data()` → Zenodo record `19021436` (per-subject ZIPs); open.
- notes: original GigaDB release is 2,500 Hz but MOABB's Zenodo copy is resampled to 1,000 Hz — 11 classes / 3 sessions / 41,250 trials confirmed.

### Forenzo2023
- status: verified
- download: `Forenzo2023().get_data()` → KiltHub CMU `https://kilthub.cmu.edu/articles/dataset/23677098`; open.
- notes: 25 / 64 / 1,000 Hz / 5 sessions / 60 s trials confirmed.

### Chang2025
- status: verified
- download: `Chang2025().get_data()` → figshare article `28831730` (`ndownloader.figshare.com/files/`); open.
- notes: 28 / 59 / 1,000 Hz / 3 classes / 4 sessions confirmed.

### Gao2026
- status: verified
- download: `Gao2026().get_data()` → figshare DOI `10.6084/m9.figshare.30227503` (`ndownloader.figshare.com/files/{file_id}`); open.
- notes: 22 / 32 / 1,000 Hz / 10 classes / 2 sessions / 16,800 trials confirmed.

### TrianaGuzman2024
- status: verified
- download: `TrianaGuzman2024().get_data()` → OpenNeuro `ds005342` (`s3.amazonaws.com/openneuro.org/ds005342`); open.
- notes: 32 / 17 / 250 Hz / 4 classes / 1 session / 15 s trials / 7,680 trials confirmed.

### Zhou2020
- status: verified
- download: `Zhou2020().get_data()` → Zenodo record (MOABB) with a public HuggingFace mirror `huggingface.co/datasets/Perun-w/ZJU-MI-EEG`; open.
- notes: 20 / 26 / 500 Hz / 4 classes / 7 sessions / 33,600 trials confirmed. Not the same dataset as Zhou2016 (graph-feedback, 4 subj).

### Rozado2015
- status: verified
- download: `Rozado2015().get_data()` → Harvard Dataverse DOI `10.7910/DVN/28932`; open.
- notes: 30 / 32 / 512 Hz / 2 classes / 1,550 trials confirmed.

### Brandl2020
- status: verified
- download: `Brandl2020().get_data()` → TU Berlin deposit-once handle `11303/10934.2` (bitstream API); open.
- notes: 16 / 63 / 1,000 Hz / 7 runs / 8,064 trials confirmed.

### Wairagkar2018
- status: verified
- download: `Wairagkar2018().get_data()` → `https://researchdata.reading.ac.uk/117/2/EEG_finger_tapping_data.zip`; open.
- notes: 14 / 19 / 1,024 Hz / 3 classes / 1,665 trials confirmed.

### GrosseWentrup2009
- status: verified
- download: `GrosseWentrup2009().get_data()` → Zenodo record `1217449` (`zenodo.org/record/1217449/files/`); open.
- notes: 10 / 128 / 500 Hz / 2 classes / 3,000 trials confirmed.

### Ofner2017
- status: corrected
- download: `Ofner2017().get_data()` → Zenodo record `834976` plus `bnci-horizon-2020.eu/database/data-sets`; open.
- notes: ~12,600 trials (15 subj × 7 classes × 120), not ~63,000; 61 ch / 512 Hz / 10 runs confirmed.

### Weibo2014
- status: verified
- download: `Weibo2014().get_data()` → Harvard Dataverse DOI `10.7910/DVN/27306` (per-file access API); open.
- notes: 10 / 60 / 200 Hz / 7 classes / 5,540 trials confirmed.

### BNCI2014_001
- status: corrected
- download: `BNCI2014_001().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (001-2014); original source `https://www.bbci.de/competition/iv/`; open.
- notes: 5,184 trials (9 × 2 sessions × 6 runs × 48), not ~6,220. 9 / 22 / 250 Hz / 4 classes / 2 sessions confirmed. This is BCI Competition IV-**2a**; the doc's A.3 "BCI Competition IV-1" row (7 subj, 64 ch) is a different dataset (BNCI2014_002 territory), not a duplicate.

### BNCI2015_001
- status: verified
- download: `BNCI2015_001().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (001-2015); open.
- notes: 12 / 13 / 512 Hz / 2 classes confirmed; session count and trial total disputed between MOABB releases (3 sess/14,400 in 1.7.2 = doc; 2–3 sess/5,600 on develop) — treat as approximate.

### BNCI2014_004
- status: verified
- download: `BNCI2014_004().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (004-2014); open.
- notes: 9 / 3 ch / 250 Hz / 5 sessions confirmed; trial total differs between MOABB releases (32,400 in 1.7.2 = doc; 6,520 on develop).

### Shin2017A
- status: corrected
- download: `Shin2017A().get_data()` → `http://doc.ml.tu-berlin.de/hBCI/EEG/EEG_01-29.zip` (+ `NIRS/NIRS_01-29.zip` via `fnirs=True`); open after ticking the GNU-GPL checkbox.
- notes: 36 fNIRS channels (14 sources × 16 detectors), not 30. 29 / 30 EEG ch / 200 Hz / 3 sessions confirmed.

### Shin2017B
- status: corrected
- download: `Shin2017B().get_data()` → same TU Berlin hBCI archive; open.
- notes: 36 fNIRS channels, not 30. Mental-arithmetic task and 29 / 30 / 200 Hz / 3 sessions confirmed.

### Liu2024
- status: corrected
- download: `Liu2024().get_data()` → figshare DOI `10.6084/m9.figshare.21679035` (`ndownloader.figshare.com/files/…`); open.
- notes: 47 subjects, not 50 (1,880 trials). 29 ch / 500 Hz / 2 classes / 1 session confirmed.

### Kumar2024
- status: verified
- download: `Kumar2024().get_data()` → Zenodo record `10694880` (`Online_Offline_Race.zip`); open.
- notes: 18 / 22 / 512 Hz / 6 sessions / 7,156 trials confirmed.

### Yi2025
- status: corrected
- download: `Yi2025().get_data()` → figshare article `24123303` (`ndownloader.figshare.com/files/42320127`); open.
- notes: 1,000 Hz (64-ch Neuroscan SynAmps2), not 250 Hz. 18 / 62 ch / 8 classes / 1 session / 5,760 trials confirmed.

### Liu2025
- status: corrected
- download: `Liu2025().get_data()` → Zenodo record `18987384` (`.../files/sub-{NN}.zip`); open.
- notes: 1 session / 2,160 trials, not 3 sessions / ~8,640. 27 / 64 / 1,000 Hz / 4 runs confirmed.

### GuttmannFlury2025_MI
- status: verified
- download: `GuttmannFlury2025_MI().get_data()` → Zenodo records `18970793` (+ `18971758`, `18978288` for the other paradigms); open.
- notes: 31 / 62 ch / 1,000 Hz / 7.5 s trials / 2,520 trials confirmed; sessions are 2 (1–3 depending on subject), not a flat 3.

### HefmiIch2025
- status: verified
- download: `HefmiIch2025().get_data()` → figshare article `28955456` (`ndownloader.figshare.com/files/{file_id}`); open.
- notes: 37 / 32 / 256 Hz / 27 s trials / 3 sessions confirmed; total trials 2,940 (doc ~3,330).

### AguileraRodriguez2025
- status: verified
- download: `AguileraRodriguez2025().get_data()` → Mendeley Data `https://data.mendeley.com/datasets/57g8z63tmy` (public file URLs); open.
- notes: session count differs by release (1 in 1.7.2 = doc; 2 on develop). 15 / 24 / 500 Hz / 4 classes / 1,800 trials confirmed. MOABB classifies it under both imagery and imagined-speech tables.

### BNCI2020_001
- status: corrected
- download: `BNCI2020_001().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (001-2020); open.
- notes: 45 subjects (15 gel + 15 water + 15 dry electrode groups), not 15 — 15 is the per-electrode-type count. 3 classes / 7,200 trials confirmed.

### BNCI2024_001
- status: corrected
- download: `BNCI2024_001().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (001-2024); open.
- notes: a **cognitive/handwriting** dataset (10 handwritten letters a,d,e,f,j,n,o,s,t,v), not motor imagery; 20 / 60 ch / 500 Hz / 1 session, not 64 ch / 512 Hz. Doc files it under Motor Imagery.

### BNCI2025_001
- status: corrected
- download: `BNCI2025_001().get_data()` → `https://lampx.tugraz.at/~bci/database/001-2025/` (TU Graz); open.
- notes: 60 channels, not 64. 20 subjects / 500 Hz / 16 classes / 1 session confirmed.

### Tavakolan2017
- status: verified
- download: `Tavakolan2017().get_data()` → Zenodo record `18967205`; open.
- notes: 12 / 32 / 1,000 Hz / 3 classes / 4 sessions / 2,880 trials confirmed.

### Kaya2018
- status: verified
- download: `Kaya2018().get_data()` → figshare collection `3917698` (`ndownloader.figshare.com/files`); open.
- notes: 7 / 19 / 200 Hz / 3 classes / 16,126 trials confirmed; sessions are 3 for most subjects, 1 for subjects 1 and 4.

### BCIComp2020UpperLimb
- status: verified
- download: `BCIComp2020UpperLimb().get_data()` → OSF per-file downloads (`https://osf.io/download/2wu68/` etc.); open.
- notes: 15 / 60 / 250 Hz / 3 upper-limb classes / 3 sessions / 6,750 trials confirmed.

### Lee2019_ERP
- status: verified
- download: `Lee2019_ERP().get_data()` → GigaDB S3 `.../100001_101000/100542/` (DOI `10.5524/100542`); open.
- notes: 54 / 62 / 1,000 Hz / 2 sessions confirmed; same 54 subjects as Lee2019_MI/SSVEP (dedup relevant).

### BNCI2015_009
- status: corrected
- download: `BNCI2015_009().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (009-2015); open.
- notes: 60 channels (not 62) and **1** session (not 2); 21 subjects / 1,000 Hz / 10,071 non-target trials confirmed.

### Mainsah2025_Q
- status: corrected
- download: `Mainsah2025_Q().get_data()` → PhysioNet `https://physionet.org/content/bigp3bci/1.0.0/` (open S3 mirror `physionet-open.s3.amazonaws.com`); open.
- notes: 3 sessions (doc says 1). 36 / 32 / 256 Hz confirmed — largest single sub-dataset in the Mainsah collection.

### Mainsah2025_R
- status: verified
- download: `Mainsah2025_R().get_data()` → PhysioNet `bigp3bci` 1.0.0; open.
- notes: 20 / 32 / 256 Hz / 2 sessions confirmed.

### GuttmannFlury2025_P300
- status: verified
- download: `GuttmannFlury2025_P300().get_data()` → Zenodo record `18978288`; open.
- notes: 31 / 1,000 Hz confirmed; channel count is 66 in MOABB 1.7.2 (doc) but 62 on develop.

### Lee2021Mobile_ERP
- status: verified
- download: `Lee2021Mobile_ERP().get_data()` → OSF project `https://osf.io/r7s9b/` (BIDS BrainVision); open.
- notes: 24 / 32 / 500 Hz confirmed; 5 sessions for subjects 1–18, 4 for 19–24.

### Zheng2020
- status: verified
- download: `Zheng2020().get_data()` → figshare article `12824771` (`ndownloader.figshare.com/files/{file_id}`); open.
- notes: 14 / 62 / 1,000 Hz / 2 sessions / 168 targets per session confirmed.

### EPFLP300
- status: corrected
- download: `EPFLP300().get_data()` → `http://documents.epfl.ch/groups/m/mm/mmspg/www/BCI/p300/subject<N>.zip`; open. The advertised `http://bci.epfl.ch/p300` is dead.
- notes: 8 / 32 / 2,048 Hz / 4 sessions confirmed.

### Sosulski2019
- status: corrected
- download: `Sosulski2019().get_data()` → `https://freidok.uni-freiburg.de/dnb/download/154576` (DOI landing `freidok.uni-freiburg.de/data/154576`); open.
- notes: 60 sessions (80 for subject 1), not 1. 13 / 31 / 1,000 Hz confirmed; 7,500 NT / 1,500 T per **session** in 1.7.2, 4,500/900 on develop.

### Cattan2019_VR
- status: verified
- download: `Cattan2019_VR().get_data()` → Zenodo record `2617085` (DOI `10.5281/zenodo.2617084`); open.
- notes: 21 / 16 / 512 Hz / 2 sessions confirmed; VR P300 confirmed.

### BNCI2015_010
- status: corrected
- download: `BNCI2015_010().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (010-2015); open.
- notes: 200 Hz, not 1,000 Hz. 12 subjects / 63 ch / 18,850 NT trials confirmed.

### BNCI2014_009
- status: verified
- download: `BNCI2014_009().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (009-2014); open.
- notes: 10 / 16 / 256 Hz / 3 sessions confirmed.

### BNCI2015_003
- status: verified
- download: `BNCI2015_003().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (003-2015); open.
- notes: 10 / 8 / 256 Hz / 1 session confirmed.

### Kojima2024B
- status: verified
- download: `Kojima2024B().get_data()` → Harvard Dataverse DOI `10.7910/DVN/1UJDV6`; open.
- notes: 15 / 64 / 1,000 Hz / 2,160 NT / 720 T confirmed.

### Huebner2017/2018
- status: verified
- download: `Huebner2017` / `Huebner2018` → Zenodo DOI `10.5281/zenodo.192684` and record `5831879`; open.
- notes: 13 and 12 subjects / 31 ch / 1,000 Hz / 3 sessions each confirmed.

### Simoes2020
- status: verified
- download: `Simoes2020().get_data()` → Zenodo record `19005186`; open.
- notes: 15 / 8 / 250 Hz / 7 sessions confirmed.

### Speier2017
- status: verified
- download: `Speier2017().get_data()` → Harvard Dataverse DOI `10.7910/DVN/PHHHB6` (`api/access/datafile/{id}`); open.
- notes: 10 / 32 / 256 Hz / 2 sessions confirmed.

### Chailloux2020
- status: verified
- download: `Chailloux2020().get_data()` → OpenNeuro `ds003190` (`s3.amazonaws.com/openneuro.org/ds003190`); open.
- notes: 19 / 8 / 256 Hz / 3 sessions confirmed.

### RomaniBF2025ERP
- status: verified
- download: `RomaniBF2025ERP().get_data()` → Zenodo record `17225966` (`BIDS.zip`); open.
- notes: 22 / 8 / 250 Hz confirmed; session count 2 on develop, "up to 3" in 1.7.2.

### BNCI2016_002
- status: verified
- download: `BNCI2016_002().get_data()` → `http://doc.ml.tu-berlin.de/bbci/BNCIHorizon2020-EmergencyBraking/`; open.
- notes: 15 / 200 Hz / 1 session, brake-detection ERP confirmed; channel count 69 in 1.7.2 (doc) vs 61 on develop.

### BNCI2020_002
- status: verified
- download: `BNCI2020_002().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` (002-2020); open.
- notes: 18 / 250 Hz / 16 s trials confirmed; 31 ch in 1.7.2 (doc) vs 30 on develop.

### BCIComp2020WalkingERP
- status: verified
- download: `BCIComp2020WalkingERP().get_data()` → OSF per-file downloads; open.
- notes: 15 / 46 / 100 Hz / walking P300 confirmed.

### Mainsah2025_A–P,S1,S2
- status: verified
- download: `Mainsah2025_A()` … `Mainsah2025_P()`, `Mainsah2025_S1()`, `Mainsah2025_S2()` → all from PhysioNet `bigp3bci` 1.0.0; open.
- notes: 18 sub-datasets A–P + S1/S2 confirmed; 5–36 subjects, 16–32 ch, 256 Hz as stated.

### Lee2024_TV/DL/EL/BS/AC
- status: verified
- download: `Lee2024_TV/DL/EL/BS/AC` → `https://github.com/jml226/Home-Appliance-Control-Dataset` (raw.githubusercontent.com); open.
- notes: 5 variants confirmed; 10–30 subjects, 25–31 ch, 500 Hz.

### Zhang2025
- status: verified
- download: `Zhang2025().get_data()` → figshare article `27201003` (`ndownloader.figshare.com/files/{file_id}`); open.
- notes: 15 / 57 / 1,000 Hz / 4 sessions confirmed.

### Kaneshiro2015
- status: corrected
- download: `Kaneshiro2015().get_data()` → `https://purl.stanford.edu/bq914sc3730` (files on `stacks.stanford.edu`); open.
- notes: 51,840 trials total (10 subj × 6 classes × 864), not 5,184. 124 ch / 62.5 Hz confirmed.

### Liu2020BETA
- status: verified
- download: `Liu2020BETA().get_data()` → `http://bci.med.tsinghua.edu.cn/upload/liubingchuan/` (per-subject tarballs); open.
- notes: 70 / 64 / 250 Hz / 40 classes confirmed.

### Liu2022EldBETA
- status: verified
- download: `Liu2022EldBETA().get_data()` → figshare DOI `10.6084/m9.figshare.18032669`; open.
- notes: 100 / 64 / 1,000 Hz / 9 classes / 7 sessions confirmed.

### Lee2019_SSVEP
- status: verified
- download: `Lee2019_SSVEP().get_data()` → GigaDB S3 `.../100542/` (DOI `10.5524/100542`); open.
- notes: 54 / 62 / 1,000 Hz / 4 classes / 2 sessions confirmed.

### Kim2025BetaRange
- status: verified
- download: `Kim2025BetaRange().get_data()` → figshare DOI `10.6084/m9.figshare.28806815`; open.
- notes: 40 / 33 / 1,024 Hz / 40 classes / 6 sessions confirmed.

### Dong2023
- status: verified
- download: `Dong2023().get_data()` → Zenodo record `18847318` (`zenodo.org/records/18847318/files/`); open.
- notes: 59 / 8 / 250 Hz / 40 classes confirmed.

### Wang2016
- status: corrected
- download: `Wang2016().get_data()` → `https://bnci-horizon-2020.eu/database/data-sets` with Tsinghua mirror `http://www.thubci.com/uploads/down/`; open.
- notes: 35 subjects, not 34. 64 / 250 Hz / 40 classes / 6 trials-per-class confirmed.

### Han2024Fatigue
- status: verified
- download: `Han2024Fatigue().get_data()` → Zenodo record `10507229` (`zenodo.org/records/10507229/files/`); open.
- notes: 24 / 64 / 1,000 Hz / 32 classes / 2 sessions confirmed.

### GuttmannFlury2025_SSVEP
- status: verified
- download: `GuttmannFlury2025_SSVEP().get_data()` → Zenodo record `18971758`; open.
- notes: 31 subjects / 1,000 Hz / 4 classes confirmed; 66 ch in 1.7.2 (doc) vs 62 on develop; sessions 2 (1–3).

### Lee2021Mobile_SSVEP
- status: verified
- download: `Lee2021Mobile_SSVEP().get_data()` → OSF project `https://osf.io/r7s9b/`; open.
- notes: 24-subject pool confirmed, but subject 24 has no SSVEP data on OSF → 23 usable (MOABB develop reports 23). 32 / 500 Hz / 3 classes.

### MAMEM1
- status: corrected
- download: `MAMEM1().get_data()` → PhysioNet `https://archive.physionet.org/physiobank/database/mssvepdb/dataset1/`; open.
- notes: 11 subjects (8 M / 3 F), not 10; 5 classes / 256 ch / 250 Hz confirmed.

### MAMEM2
- status: corrected
- download: `MAMEM2().get_data()` → PhysioNet `.../mssvepdb/dataset2/`; open.
- notes: 11 subjects, not 10; 5 classes / 256 ch / 250 Hz confirmed.

### MAMEM3
- status: corrected
- download: `MAMEM3().get_data()` → PhysioNet `.../mssvepdb/dataset3/`; open.
- notes: 11 subjects and **5** classes, not 10 subjects / 4 classes; 14 ch (Emotiv EPOC) / 128 Hz confirmed.

### Nakanishi2015
- status: corrected
- download: `Nakanishi2015().get_data()` → `https://github.com/mnakanishi/12JFPM_SSVEP/raw/master/data/`; open.
- notes: 10 subjects, not 9. 8 ch / 256 Hz / 12 classes confirmed.

### Chen2017SingleFlicker
- status: verified
- download: `Chen2017SingleFlicker().get_data()` → Zenodo record `580485` (`single flicker SSVEP BCI raw data.zip`); open.
- notes: 12 / 32 / 512 & 2,048 Hz / 4 classes / 2 sessions confirmed.

### Kalunga2016
- status: verified
- download: `Kalunga2016().get_data()` → Zenodo record `2392979`; open.
- notes: 12 / 8 / 256 Hz / 4 classes confirmed.

### Wang2021Combined
- status: verified
- download: `Wang2021Combined().get_data()` → Zenodo record `18873228`; open.
- notes: 8 / 1,000 Hz / 4 classes confirmed; 31 ch in 1.7.2 (doc) vs 32 on develop.

### Thielen2021
- status: verified
- download: `Thielen2021().get_data()` → Radboud DCC `https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3` (DOI `10.34973/9txv-z787`); open.
- notes: 30 / 8 / 512 Hz / 20 classes / 1 session confirmed.

### MartinezCagigal2023Pary
- status: verified
- download: `MartinezCagigal2023Pary().get_data()` → UVaDOC `https://uvadoc.uva.es/handle/10324/70945` (DOI `10.71569/025s-eq10`); open.
- notes: 16 / 16 / 256 Hz / 16 classes / 5 sessions confirmed.

### MartinezCagigal2023Checker
- status: verified
- download: `MartinezCagigal2023Checker().get_data()` → UVaDOC `https://uvadoc.uva.es/handle/10324/70973` (DOI `10.71569/7c67-v596`); open.
- notes: 16 / 16 / 256 Hz / 16 classes / 8 sessions confirmed.

### Thielen2015
- status: verified
- download: `Thielen2015().get_data()` → Radboud DCC `https://public.data.ru.nl/dcc/DSC_2018.00047_553_v3`; open.
- notes: 12 / 64 / 2,048 Hz / 36 classes confirmed.

### CastillosCVEP40/100
- status: verified
- download: `CastillosCVEP40` / `CastillosCVEP100` → Zenodo record `8255618` (`github.com/neuroergoISAE/burst_codes` is code-only); open.
- notes: 12 subjects / 500 Hz / 4 classes / 1 session confirmed; channel count 32 in 1.7.2 (doc) vs 28 on develop.

### CastillosBurstVEP40/100
- status: verified
- download: `CastillosBurstVEP40` / `CastillosBurstVEP100` → Zenodo record `8255618`; open.
- notes: 12 / 500 Hz / 4 classes confirmed; same ch-count caveat as the CVEP variants.

### Shin2017A
- status: corrected
- download: `moabb.datasets.Shin2017A(fnirs=True).get_data()` → TU Berlin `http://doc.ml.tu-berlin.de/hBCI/NIRS/NIRS_01-29.zip` + `EEG/EEG_01-29.zip`; open (GPL checkbox). Row duplicates the MI-table Shin2017A.
- notes: 30 EEG + **36 fNIRS** channels (per the dataset description / NEMAR nm000267), not 30 fNIRS; 29 / 3 sessions / 200 Hz confirmed.

### Shin2017B
- status: corrected
- download: `Shin2017B(fnirs=True).get_data()` → same TU Berlin archive; open.
- notes: 36 fNIRS channels, not 30. Mental arithmetic (2 classes) confirmed.

### Nieto2022
- status: corrected
- download: `Nieto2022().get_data()` → OpenNeuro `ds003626` (`s3.amazonaws.com/openneuro.org/ds003626`); open.
- notes: not "4 vowels" — 4 directional words (up/down/left/right) each in 3 conditions (inner speech, pronounced, visualized) = 12 classes in MOABB develop (4 in 1.7.2). 10 / 128 / 1,024 Hz / 3 sessions confirmed.

### Nguyen2017_V
- status: verified
- download: `Nguyen2017_V().get_data()` → Zenodo record `19502794`; open.
- notes: 8 / 256 Hz / 3 vowels (a, i, u) / 2,400 trials confirmed; 60 ch on develop vs 64 in 1.7.2.

### Nguyen2017_S
- status: verified
- download: `Nguyen2017_S().get_data()` → Zenodo record `19502794`; open.
- notes: 6 / 256 Hz / 3 classes / 1,800 trials confirmed.

### Nguyen2017_L
- status: verified
- download: `Nguyen2017_L().get_data()` → Zenodo record `19502794`; open.
- notes: 6 / 256 Hz / 2 classes / 1,200 trials confirmed.

### Nguyen2017_SL
- status: verified
- download: `Nguyen2017_SL().get_data()` → Zenodo record `19502794`; open.
- notes: 6 / 256 Hz / 2 classes / 1,200 trials confirmed.

### Pressel2016
- status: verified
- download: `Pressel2016().get_data()` → Zenodo record `19502780`; open.
- notes: 15 / 6 ch / 1,024 Hz / 11 classes / 8,670 trials confirmed.

### Cattan2019_PHMD
- status: verified
- download: `Cattan2019_PHMD().get_data()` → Zenodo DOI `10.5281/zenodo.2617084` (record `2617085`); open.
- notes: 12 / 16 / 512 Hz / 2 workload classes / 60 s blocks confirmed.

### Hinss2021
- status: verified
- download: `Hinss2021().get_data()` → Zenodo DOI `10.5281/zenodo.5055046` (record `5055046`); open.
- notes: 15 subjects / 250 Hz / 4 resting conditions confirmed; 62 ch & 1 session in 1.7.2 (doc) vs 61 ch & 2 sessions on develop.

### Rodrigues2017
- status: verified
- download: `Rodrigues2017().get_data()` → Zenodo DOI `10.5281/zenodo.2348891` (record `2348892`); open.
- notes: 16 ch / 512 Hz / 2 classes confirmed; subject count 20 in 1.7.2 (doc) vs 19 on develop.
