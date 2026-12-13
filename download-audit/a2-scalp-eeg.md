## Repo/platform cheat-sheet entries found

- **PhysioNet** — open, no registration: direct HTTPS at `physionet.org/content/<slug>/<ver>/`, per-file and `get_zip`; most EEG corpora also mirrored in the AWS Open Data `physionet-open` bucket (us-east-1). Some sleep corpora (SHHS-PSG) need credentialed access instead.
- **OpenNeuro** — open: accession `dsXXXXXX`; click-through data-use attestation, then direct download, S3 `s3://openneuro.org/dsXXXXXX`, or `datalad clone https://github.com/OpenNeuroDatasets/dsXXXXXX`. Every ds ID below was checked to exist.
- **NEMAR** — mirrors OpenNeuro as `onXXXXXX` (raw) / `nmXXXXXX` (NEMAR-native); CLI `nemar dataset download onXXXXXX`, or anonymous S3/Zarr at `data.nemar.org`.
- **BCMI / SJTU (SEED family)** — license agreement PDF + upload on `bcmi.sjtu.edu.cn/ApplicationForm/apply_form/`; download link + password emailed after review. Free, human-reviewed (days).
- **GigaDB** — open direct download, dataset `100295` (DOI 10.5524/100295).
- **figshare** — open direct download (collections and per-file); Kaya 2018 collection `3917698`, WAY-EEG-GAL per-participant articles.
- **Kaggle** — free account + accept per-competition/dataset rules before download (`kaggle.com/c/...` or `kaggle.com/datasets/...`).
- **OSF** — open; `osf.io/<id>` web download or `osfclient -p <id> clone`. Hosts ERP CORE (`thsqg`), ZuCo (`q3zws`), THINGS-EEG2 (`3jk45`).
- **Zenodo** — open, direct HTTPS/Zenodo API DOIs; hosts Brain Invaders bi2014b/2015a/2015b and the Helsinki neonatal corpus.
- **Synapse** — free account + click-through conditions; FACED is `syn50614194`.
- **NSRR (sleepdata.org)** — free account + **Data Access and Use Agreement** per dataset; review ~1–2 weeks; can be denied.
- **NDA (NIMH Data Archive)** — account + institutional signing official + Data Use Certification; per-collection permissions.
- **TUH / NEDC (piconepress)** — registration form, signed agreement emailed to `help@nedcdata.org`, then rsync over SSH (or credentialed HTTP via `tueg-tools`).
- **Stanford Digital Repository** — open PURLs (`purl.stanford.edu/...`), zipped MATLAB data, no login.
- **Texas Data Repository (Dataverse, TDL)** — open, CC0, `dataverse.tdl.org/dataset.xhtml?persistentId=doi:10.18738/...`.
- **Mendeley Data** — open, DOI-addressed download.
- **Science Data Bank (China)** — open, DOI `10.57760/sciencedb...`; hosts ChineseEEG-2.
- **Campus Technologies Freiburg** — EPILEPSIAE commercial/academic licence, paid, tiered.
- **eecs.qmul.ac.uk (DEAP)** — print/sign/scan EULA via request form; credentials emailed.
- **IEEE DataPort / GitHub / Google Drive** — account sometimes needed; Drive folders in this slice are login-gated or of unknown sharing.
- **University sites that are now dead**: `meb.uni-bonn.de` EEG page, `epilepsiae.eu` (memorial archive), `enterface.net` (403), `mahnob-db.eu/hci-tagging/` (404).

## Per-dataset verification

### Grasp and Lift EEG Challenge
- status: verified
- download: Kaggle competition data `https://www.kaggle.com/c/grasp-and-lift-eeg-detection/data` — free-registration (Kaggle account + accept competition rules). Raw CSVs, 1.12 GB zip.
- notes: Identical corpus to row 2 (WAY-EEG-GAL, Luciw/Jarocka/Edin 2014, Sci Data 1:140047) — same 12 subjects / 32 ch / 500 Hz / 3,936 trials. Not two datasets.

### WAY-EEG-GAL
- status: verified
- download: figshare, per-participant articles under the WAY-EEG-GAL collection (`figshare.com`, e.g. DOI 10.6084/m9.figshare.988376) — open. Same data also on Kaggle (see above).
- notes: Duplicate of "Grasp and Lift EEG Challenge". Figshare version adds EMG, kinetics, 3D hand/object kinematics.

### Mental-Imagery Dataset
- status: corrected
- download: figshare collection `3917698` (`https://doi.org/10.6084/m9.figshare.c.3917698`) — open, CC BY 4.0, 77 articles.
- notes: = Kaya et al. 2018 Sci Data. 13 participants total across 4 paradigms, but 19 EEG ch (22 columns) at **200 Hz**, not 38 ch / 1000 Hz; classic-MI subset is 7 subjects.

### High-Gamma Dataset
- status: verified
- download: `https://github.com/robintibor/high-gamma-dataset` — open download of preprocessed HDF5/MNE files (CC BY 4.0).
- notes: 14 subjects, 128 electrodes (44 used), 500 Hz, 4 classes — matches doc.

### Left/Right Hand MI
- status: verified
- download: GigaDB `https://gigadb.org/dataset/100295` (DOI 10.5524/100295) — open direct file download.
- notes: = Cho2017; 52 subjects, 64 ch, **512 Hz** (not 1000). Also on NEMAR `nm000245`, MOABB `Cho2017`.

### Motor Movement/Imagery
- status: verified
- download: PhysioNet `https://physionet.org/content/eegmmidb/1.0.0/` — open; also BIDS copy OpenNeuro ds004362; MOABB `PhysionetMI`.
- notes: 109 subjects, 64 ch, 160 Hz — matches doc.

### BCI Competition IV-1
- status: verified
- download: `http://www.bbci.de/competition/iv/#dataset1` (desc_1.html) — open direct `.mat`/ASCII download, no registration.
- notes: 7 subjects confirmed, but **59 EEG channels**, not 64; 1000 Hz; 2 classes + idle (asynchronous).

### DEAP
- status: verified
- download: `http://www.eecs.qmul.ac.uk/mmv/datasets/deap/` — free-registration: print/sign/scan EULA, upload via request form, username+password emailed.
- notes: 32 subjects, 32 EEG ch (+8 peripheral), 512 Hz — matches doc.

### HCI-Tagging
- status: unverifiable
- download: was `mahnob-db.eu/hci-tagging/` with account + signed EULA (edu email). Page now returns **404**; MAHNOB root still lists it but the IHP-Lab resources page states "the server hosting MAHNOB-HCI is down and I am unable to help with this issue." No working mirror found (searched MAHNOB-HCI + mirror/2024/2025).
- notes: = MAHNOB-HCI-Tagging (Soleymani et al. 2012). Treat as unobtainable today unless someone shares a copy.

### Enterface'06
- status: unverifiable
- download: historically `www.enterface.net/results/` (project 7, free download). Site returns **403** to automated requests; no Zenodo/figshare/IEEE DataPort mirror found; only the project report (ISC A archive) survives.
- notes: 16 subjects, 64-ch EEG + fNIRS + face video per the eNTERFACE'06 final report. Availability today is not demonstrable.

### SEED
- status: verified
- download: license PDF at `bcmi.sjtu.edu.cn/home/seed/resource/license/license.pdf`, upload at `https://bcmi.sjtu.edu.cn/ApplicationForm/apply_form/` — signed-DUA-style application, free, link+password emailed.
- notes: 15 subjects, 62 ch; delivered preprocessed at 200 Hz (raw 1000 Hz) — doc's 200 Hz is fine.

### SEED-IV
- status: verified
- download: same SJTU BCMI apply form (dataset page `bcmi.sjtu.edu.cn/home/seed/seed-iv.html`) — application.
- notes: 15 subjects, 62 ch, 3 sessions, 4 classes — matches doc.

### SEED-FRA / SEED-GER
- status: corrected
- download: same SJTU BCMI apply form; listed under "SEED Culture" (`seed-FRA`, `seed-GER` pages). Distributed on request together with SEED — do not assume instant download.
- notes: **8 French + 8 German subjects**, not ~30. 62 ch; labels positive/negative/neutral. Contact seed2022@sjtu.edu.cn.

### SEED-V (5-class)
- status: verified
- download: SJTU BCMI apply form (`seed-v.html`) — application; EEG + SMI eye-tracking.
- notes: 16 subjects, 62 ch; raw 1000 Hz / preprocessed 200 Hz.

### SEED-VIG (vigilance)
- status: verified
- download: SJTU BCMI apply form (`seed-vig.html`); readme at `bcmi.sjtu.edu.cn/home/seed/style/Readme_SEED_VIG.txt`.
- notes: 17 EEG ch + forehead EOG, 200 Hz, 23 sessions (~118 min each) — matches doc.

### MPED (Multi-modal)
- status: verified
- download: `https://github.com/Tengfei000/MPED` — download license, sign, return to authors; features + raw EEG/ECG/GSR/respiration shipped by link. Email-request friction.
- notes: 23 subjects, 62 ch, 1000 Hz, 7 discrete emotions — matches doc.

### CEEA (Chinese Emotion Atlas)
- status: likely-fabricated
- download: none found. Searched "CEEA EEG/Chinese Emotion Atlas", "CEEA 情绪 脑电 数据集", plus dataset-survey tables (which list SEED, SEED-IV, CAS-THU, FACED, MPED — not CEEA). "CEEA" resolves only to the Canadian Engineering Education Association and a Brazilian ad agency.
- notes: No such corpus. Nearest real analogues: FACED (123 subj) and EmoEEG-MC (60 subj). Drop or replace.

### EmoEEG-MC
- status: verified
- download: OpenNeuro **ds005540** (`https://openneuro.org/datasets/ds005540`) — open, CC0, ~70 GB; also NEMAR `on005540`.
- notes: **60 participants** (sub-55–60 have missing trials), 64 ch — doc's "~30" is wrong. 7 emotions, video- and imagery-induced.

### DENS
- status: verified
- download: OpenNeuro **ds003751** (`https://openneuro.org/datasets/ds003751`) — open, CC0, 4.5 GB.
- notes: **40 participants**, **128 EEG ch** (+ECG/EMG), naturalistic video stimuli — doc's "~50, 64 ch" wrong.

### FACED (Tsinghua)
- status: verified
- download: Synapse project **syn50614194** (`https://www.synapse.org/Synapse:syn50614194`) — free Synapse account + terms acceptance, then download. Mirror: NEMAR `nm000112`.
- notes: 123 subjects, 32 ch, 9 emotions, 28 clips; raw 250 or 1000 Hz — matches doc.

### BCI-NER Challenge
- status: verified
- download: Kaggle `https://www.kaggle.com/c/inria-bci-challenge` — free-registration (account + accept competition rules).
- notes: 26 subjects, 56 ch, P300 speller ErrP — matches doc.

### Target vs Non-Target (bi2014b)
- status: verified
- download: Zenodo record **3267302** (`https://zenodo.org/record/3267302`), dataset id `bi2014b` — open direct download; MOABB `BrainInvaders2014b`; code `github.com/plcrodrigues/py.BI.EEG.2014b-GIPSA`.
- notes: 38 subjects, 32 wet electrodes, 2-player collaborative Brain Invaders — matches doc.

### Target vs Non-Target (bi2015a)
- status: verified
- download: Zenodo record **3266930** (`https://zenodo.org/record/3266930`), id `bi2015a` — open; MOABB `BrainInvaders2015a`.
- notes: 50 subjects, 32 wet electrodes, 3 sessions — matches doc.

### Target vs Non-Target (bi2015b)
- status: verified
- download: Zenodo record **3268762** (`https://zenodo.org/record/3268762`), id `bi2015b` — open; MOABB `BrainInvaders2015b`.
- notes: 44 subjects, 32 wet electrodes, competitive 2-player — matches doc. (Sampling 512 Hz.)

### ERP Core
- status: verified
- download: `https://erpinfo.org/erp-core` → OSF project **`https://osf.io/thsqg/`** — open, no registration (BIDS + ERPLAB/MNE versions); code `github.com/lucklab/ERP_CORE`; NEMAR `nm000132`.
- notes: 40 subjects, 6 paradigms / 7 components, 30 ch (some 32/64-cap sessions) — doc roughly right.

### Nencki-Symfonia
- status: verified
- download: OpenNeuro **ds004621** (`https://openneuro.org/datasets/ds004621`) — open, CC0, 77.4 GB; NEMAR `on004621` (`nemar dataset download on004621`).
- notes: 42 subjects, **127–128 ch** (10-05), 500 Hz; MSIT+, oddball, SRT, resting — matches doc except channel count.

### Impedance Data
- status: unverifiable
- download: only a Google Drive folder (`drive.google.com/drive/folders/0B3jfvN2T6iLMLWJMMVJMSXBqajg`) listed by the source catalog; folder resolves to a Google sign-in wall (not anonymously shared). No citable DOI/repo.
- notes: 12 subjects, P300 oddball, single recording with mixed electrode impedances (Kappenman & Luck 2010 background). Provenance is a personal Drive link; do not rely on it.

### Face vs House
- status: corrected
- download: Stanford Digital Repository **`https://purl.stanford.edu/xd109qh3109`** — open zip (MATLAB data + scripts), no login.
- notes: 7 epilepsy patients with **subdural ECoG grids** (Miller et al. 2016, PLoS Comput Biol) — not 64-ch scalp EEG; 50 faces + 50 houses × 3 runs = 300 trials. 1000 Hz is plausible for the ECoG acquisition.

### SADT (Driving)
- status: verified
- download: figshare `https://figshare.com/articles/Multi-channel_EEG_recordings_during_a_sustained-attention_driving_task/6427334` (raw) and `/7666055` (preprocessed) — open, CC BY 4.0.
- notes: 27 subjects, 32 ch, 500 Hz, 62 sessions × 90 min — matches doc. Also NEMAR `nm000275`.

### Working Memory Filtering
- status: unverifiable
- download: no dataset with this name found on OSF (searched "Working Memory Filtering EEG OSF 64ch 30 subj" and OSF-distractor/change-detection variants). OSF hits were CDA reproducibility re-analyses, not a named corpus.
- notes: Likely a paraphrase of a specific lab's distractor-filtering change-detection study. Needs a DOI before use.

### CDA Working Memory
- status: unverifiable
- download: no single named OSF dataset matched. The CDA reproducibility literature (Roy et al. 2023, Psychophysiology) re-analyses third-party data; the multi-site CDA replication (2026) deposits per-site data but no single "CDA Working Memory" corpus was located.
- notes: Vague row; would need an explicit OSF ID.

### Gambling Task
- status: unverifiable
- download: no OSF-hosted 100-subject/64-ch gambling EEG corpus found. Real alternatives: Iowa Gambling Task EEG, 59 subjects, 21 ch (Mendeley `10.17632/2pw2m39yct`, Sci Data 2026); OpenNeuro ds003458 (3-armed bandit, 23 subj); ds004511 (deception + gambling game, 44 subj).
- notes: The "~100 subj, OSF" claim does not correspond to any dataset I could find.

### TxState Resting
- status: verified
- download: Texas Data Repository (Dataverse) **`https://dataverse.tdl.org/dataset.xhtml?persistentId=doi:10.18738/T8/ANS9Q1`** — open, CC0, per-subject `.bdf`.
- notes: Trujillo et al. 2017 (Front Neurosci); 22 participants, **72 ch**, resting eyes-open/closed. Same corpus as the "Resting State EEG" row below.

### SPIS Resting State
- status: verified
- download: `https://github.com/mastaneht/SPIS-Resting-State-Dataset` — open GitHub download (contact authors for questions).
- notes: 10 subjects, 64 ch, 2.5 min eyes-closed + 2.5 min eyes-open before a 105-min SART; recorded 2048 Hz, released downsampled to 256 Hz.

### Resting State EEG
- status: corrected
- download: `https://dataverse.tdl.org/dataverse/txstatecogelectro` → the Trujillo datasets (see TxState Resting, DOI 10.18738/T8/ANS9Q1) — open, CC0.
- notes: **Duplicate of "TxState Resting"**. Channel count is 72, not 64.

### BIDS EEG Meditation
- status: verified
- download: Zenodo record **2536267** (`https://zenodo.org/records/2536267`) — open, CC0-ish, direct zip; NEMAR `on001787`.
- notes: **24 subjects** (not ~20), 64 ch; meditation with ~2-min interruption ratings.

### Lifespan Resting (ds005385)
- status: verified
- download: OpenNeuro **ds005385** (`https://openneuro.org/datasets/ds005385`) — open, CC0, 74 GB; NEMAR `on005385`.
- notes: 608 subjects, 64 ch, resting before/after cognitive battery; 208-subject ~5-year follow-up — matches doc.

### Le Petit Prince HK
- status: verified
- download: OpenNeuro **ds004718** (`https://openneuro.org/datasets/ds004718`) — open, CC0; also DataLad hub `hub.datalad.org/naturalistic-imaging`.
- notes: 52 older Cantonese speakers (EEG); fMRI subset 46. Not 64-ch-only info verified — channel count left as-is.

### ZuCo
- status: verified
- download: OSF **`https://osf.io/q3zws/`** (ZuCo 1.0 and 2.0, same format) — open OSF download; NEMAR `nm000279` for ZuCo 2.0.
- notes: ZuCo 1.0 = 12 subjects, 128-ch EEG, 500 Hz — matches doc; ZuCo 2.0 = 18 subjects.

### ChineseEEG
- status: corrected
- download: OpenNeuro **ds004952** (`https://openneuro.org/datasets/ds004952`) — open, ~697 GB; NEMAR `on004952`.
- notes: **10 participants** (not 20), 128 ch, 1 kHz, ~11 h silent reading each; also mirrored at Science Data Bank `10.57760/sciencedb.CHNNeuro.00007`.

### ChineseEEG-2
- status: verified
- download: **Science Data Bank DOI `10.57760/sciencedb.CHNNeuro.00001`** (not OpenNeuro); code/docs `https://github.com/ncclab-sustech/ChineseEEG-2` — open download.
- notes: 12 participants (4 reading aloud, 8 passive listening), 128-ch HydroCel GSN; 250 Hz (RA) / 1000 Hz (PL).

### Chisco Dataset
- status: verified
- download: OpenNeuro **ds005170** (`https://openneuro.org/datasets/ds005170`) — open, CC0; NEMAR `on005170`; code `github.com/zhangzihan-is-good/Chisco`.
- notes: **5 participants** (sub-01…05), 5–6 sessions each, high-density EEG, >20k imagined-speech sentences — doc's "~20" is wrong.

### Kara-One
- status: verified
- download: `http://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html` — open direct download, 14 sets (~24 GB); free for academic use with citation.
- notes: **14 subjects**, 64-ch Neuroscan, **1 kHz** sampling (not 500 Hz) — doc's subject count and rate both off.

### Inner Speech
- status: verified
- download: OpenNeuro **ds003626** (`https://openneuro.org/datasets/ds003626`) — open; NEMAR `on003626`; code `github.com/N-Nieto/Inner_Speech_Dataset`.
- notes: 10 participants, 3 sessions, EEG (BDF) + fMRI variant (ds004196/ds006033) — matches doc.

### THINGS-EEG / THINGS-EEG2
- status: corrected
- download: THINGS-EEG2 → OSF **`https://osf.io/3jk45/`** (`pip install osfclient; osf -p 3jk45 clone THINGS-EEG2`) — open, CC BY 4.0. THINGS-EEG → OpenNeuro ds003825 (next row). **Neither is on figshare** (figshare holds only single-subject RDMs for THINGS-EEG).
- notes: THINGS-EEG2 = 10 subjects, 64-ch actiCHamp, 1000 Hz, 16,540 train + 200 test images.

### THINGS-EEG (OpenNeuro ds003825)
- status: verified
- download: OpenNeuro **ds003825** (`https://openneuro.org/datasets/ds003825`) — open, 55.5 GB; NEMAR `on003825`; single-subject RDMs on figshare.
- notes: 50 subjects, **63 EEG ch**, 22,248 images / 1,854 concepts, 1000 Hz — doc row correct (channel count 63, not 128).

### SEED-DV
- status: verified
- download: SJTU BCMI apply form (dataset listed as `SEED-DV` under the SEED collection) — application.
- notes: 15 participants, 62 ch, 200 Hz, 72 video segments, 4 emotion labels — vision/emotion video corpus, not a visual-object task.

### MNIST Brain Digits
- status: verified
- download: `https://mindbigdata.com/opendb/index.html` — open direct zips (`MindBigData-MW/EP/MU/IN-*.zip`), ODbL; HF mirror `DavidVivancos/MindBigData2022`.
- notes: 1,207,293 two-second signals, 1 subject, 4 consumer devices (MindWave/EPOC/Muse/Insight), 1–14 ch — matches doc.

### EEG-ImageNet
- status: corrected
- download: no official DOI; community distribution is the Kaggle mirror `https://www.kaggle.com/datasets/mahdiesoltani/eeg-imagenet-cvpr-all-subjects` (free Kaggle account). Original = Spampinato et al. CVPR 2017 ("EEGCVPR").
- notes: 6 subjects, 128 ch, 40 classes, **1000 Hz** (doc says 500); 11,940 segments × 440 samples. Provenance is a re-upload, not the authors' server.

### MAMEM SSVEP
- status: corrected
- download: PhysioNet **`https://physionet.org/content/mssvepdb/1.0.0/`** (MAMEM SSVEP Database) — open direct `.dat`/`.hea`; AWS mirror in `physionet-open`.
- notes: **11 subjects, 256-ch EGI** (not 10 subj / 8–14 ch); 3 experiments, up to 5 sessions. Not 250 Hz.

### OpenMIIR
- status: verified
- download: metadata/code `https://github.com/sstober/openmiir`; raw EEG via HTTP mirrors (U Potsdam / U Western Ontario) or Academic Torrents "OpenMIIR RawEEG v1.0" — open, PDDL.
- notes: 10 subjects, 64 ch, 512 Hz, 12 fragments, listen + imagine — matches doc.

### NMED-T/H/M/E/RP
- status: corrected
- download: Stanford Digital Repository — NMED-T `purl.stanford.edu/jn859kj8079`, NMED-H `purl.stanford.edu/sd922db3535` — open zips, no login. (M/E variants via CCRMA/Stanford; no "NMED-RP" record found.)
- notes: NMED-T = 20 subjects, 125-ch EEG; NMED-H = 48 subjects. **NMED-RP does not exist** in any search — drop or rename.

### Auditory EEG
- status: verified
- download: PhysioNet **`https://physionet.org/content/auditory-eeg/1.0.0/`** ("Auditory evoked potential EEG-Biometric dataset") — open.
- notes: 20 volunteers, 240+ two-minute recordings; in-ear and bone-conduction music stimuli, plus eyes-open/closed rest. Channel count not 64 (doc's 64 ch unverified).

### MUSIN-G
- status: verified
- download: OpenNeuro **ds003774** (`https://openneuro.org/datasets/ds003774`) — open, CC0, 10.1 GB; NEMAR `on003774` (`nemar dataset download on003774`).
- notes: "Music Listening – Genre EEG" dataset; **20 participants**, 12 clips (6 music genres + speech), familiarity/enjoyment ratings.

### Affective Music
- status: verified
- download: OpenNeuro **ds002721** (`https://openneuro.org/datasets/ds002721`) — open, CC0, 3.4 GB; NEMAR `on002721`.
- notes: **31 participants**, **19 ch**, 40 clips × 12 s, 6 runs; related sets ds002723 (8 subj) and ds002373 (EEG-fMRI).

### TUH EEG
- status: verified
- download: `https://isip.piconepress.com/projects/nedc/html/tuh_eeg/index.shtml` — registration form + signed agreement emailed to `help@nedcdata.org` ("Download The TUH EEG Corpus"), then rsync over SSH (`data/tuh_eeg/tuh_eeg/v2.0.2`); `tueg-tools` wrapper available. Free for research.
- notes: 60,000+ recordings claimed site-wide; TUEG v2.0.2 = 26,846 sessions. Friction is moderate (no fee).

### Siena Scalp EEG
- status: verified
- download: PhysioNet **`https://physionet.org/content/siena-scalp-eeg/1.0.0/`** — open direct EDF.
- notes: 14 patients, 512 Hz, 10-20 montage, 1–5 EDF files each — matches doc.

### CHB-MIT
- status: verified
- download: PhysioNet **`https://physionet.org/content/chbmit/1.0.0/`** — open direct EDF; NEMAR `nm000110`.
- notes: 22 pediatric subjects / 23 cases, 256 Hz, 23 signals (22 EEG + 1) — matches doc.

### ADHD Dataset
- status: unverifiable
- download: no matching NDA collection found. NDA EEG experiments exist but searches for a ~300-subject/32-ch ADHD EEG collection returned only ADHD-200 (fMRI/morphometry) and unrelated NDA EEG experiment pages.
- notes: Needs a specific NDA collection/DOI. Candidate substitutes are not equivalent.

### Epilepsy pre/post-surgical
- status: unverifiable
- download: no identifiable corpus. Searched pre/post-surgical epilepsy EEG with HFO annotations; found only papers using private data and the Freiburg/Bonn sets (no pre/post contrast, no HFO labels).
- notes: Vague aggregate row; nothing to download.

### Cognitive Decline
- status: corrected
- download: Mendeley Data **`https://data.mendeley.com/datasets/wttpypkctg/2`** (DOI 10.17632/wttpypkctg.2) — open download. "INSPECDS" is the study name (Meghdadi et al., PLOS ONE 2021), not a repository.
- notes: **325 participants** across 5 groups (HC young/old, MCI, AD), not ~100; the deposit is supporting/derived data, not raw EEG.

### Parkinson's Disease
- status: verified
- download: OpenNeuro **ds002778** (`https://openneuro.org/datasets/ds002778`) — open; author asks for an email to arockhil@uoregon.edu before publishing. Kaggle mirror exists.
- notes: UC San Diego resting-state EEG, PD vs HC; **31 participants total** (doc's ~50 overstates).

### Alzheimer's / FTD
- status: corrected
- download: OpenNeuro **ds006036** (`https://openneuro.org/datasets/ds006036`) — open, CC0; NEMAR `on006036`.
- notes: Exists. **88 participants** (36 AD, 23 FTD, 29 HC), open-eyes **intermittent photic stimulation** (5–30 Hz), not resting 500 Hz; companion resting set is ds004504.

### Stroke Rehabilitation
- status: unverifiable
- download: no single corpus. Public fragments only (e.g. Zenodo `10.5281/zenodo.18987384` re-host of a Liu2025 lower-limb MI stroke set from figshare). No "~100 subj, 19–64 ch" aggregate exists.
- notes: Aggregate row; must be replaced by named studies with DOIs.

### UCI EEG Alcoholism
- status: verified
- download: UCI ML Repository **`https://archive.ics.uci.edu/dataset/121/eeg+database`** (legacy `archive.ics.uci.edu/ml/datasets/eeg+database`) — open direct zip; KDD archive mirror.
- notes: 122 subjects (77 alcoholic / 45 control), 64 ch, 256 Hz, 120 trials each — matches doc.

### EPILEPSIAE (Europe)
- status: corrected
- download: **paid licence** via Campus Technologies Freiburg, `https://www.epilepsy-database.eu/` (also `campus-technologies.de`): Academic Starter 25 datasets €2,500, Standard 50 / €4,500, Extended 100 / €9,000, Complete 275 on request; 2-year licence, research-only. The old `epilepsiae.eu` / `epilepsiae.uni-freiburg.de` are dead/memorial pages.
- notes: 275 patients, long-term scalp + iEEG — matches doc's 300+. Still obtainable, but only commercially.

### TMS-EEG (aggregated)
- status: unverifiable
- download: no aggregated public TMS-EEG corpus with 50–100 subjects found. Available pieces: FieldTrip's single-subject TMS-EEG tutorial dataset (`fieldtriptoolbox.org/tutorial/tms/tms-eeg`, download server), NEMAR TMS-EEG deposits (e.g. `nm001317`, 24 subjects, 64 ch, 2048 Hz).
- notes: Vague row; replace with named deposits.

### Chinese Hospital Archives
- status: unverifiable
- download: nothing public; the row itself says "not public". No Chinese hospital 10,000-recording EEG archive is advertised for external access (TUH is the only comparable open corpus).
- notes: Speculative upside, no access path.

### VA/TBI EEG
- status: unverifiable
- download: nothing public. No VA/military TBI/PTSD EEG corpus with open or application access surfaced.
- notes: Not a retrievable resource; would require a DUA with the VA.

### Japanese AIST Sleep
- status: likely-fabricated
- download: nothing found. Searched "AIST Japanese sleep EEG dataset / polysomnography limited access" — no AIST sleep-EEG corpus exists publicly; AIST appears only as an institute with generic "research data access" pages.
- notes: No evidence such a dataset is distributed.

### CNEP (Chinese Neonatal)
- status: likely-fabricated
- download: nothing found twice ("CNEP neonatal EEG", "CNEP 中国 新生儿 脑电"). Real Chinese neonatal option: CHSZ (27 pediatric patients, Zenodo `10.5281/zenodo.19333249`); real open neonatal corpora are Helsinki (Zenodo 2547147) and Cork.
- notes: No "CNEP" corpus, and no "partially open" Chinese neonatal EEG of ~200 subjects.

### CAUEEG (Chung-Ang Univ., Korea)
- status: corrected
- download: GitHub **`https://github.com/ipis-mjkim/caueeg-dataset`** — **not open**: submit an ethics-committee approval form; link + password mailed after review. Also `ipis-mjkim/caueeg-ceednet`.
- notes: 1,155 patients, 19 ch, 200 Hz, Normal/MCI/Dementia — numbers match; only the "Open" label is wrong. No official Kaggle mirror (Kaggle "EEG Alzheimer's Dataset" is a different, 848,640-row derivative).

### OpenNeuro Clinical (ds004504 & ds003490)
- status: verified
- download: **ds004504** `https://openneuro.org/datasets/ds004504` (open, CC0, 88 subj, 19 ch, 500 Hz, AD/FTD/HC) and **ds003490** `https://openneuro.org/datasets/ds003490` (open; 25 PD + 25 controls, rest + 3-stimulus auditory oddball, 60 ch).
- notes: Both IDs and contents match. ds004504 = 36 AD / 23 FTD / 29 HC; ds003490 = Cavanagh lab, collection circa 2015.

### MODMA (Lanzhou Univ., China)
- status: verified
- download: `https://modma.lzu.edu.cn/data/application` — download EULA, print/sign/scan, upload, submit; credentials/link issued after review. Mirrors: UK Data Service ReShare `854301`, GitHub `UAIS-LANZHOU/MODMA-Dataset`.
- notes: 128-ch subset = 24 MDD + 29 HC (plus 3-electrode wearable subset); resting and ERP/dot-probe — doc's 55 total is consistent.

### Muse Headband (various)
- status: unverifiable
- download: no single "Muse" corpus. Individual options: OpenNeuro ds001787 (EEG meditation, 24 subj, not confirmed Muse), MindBigData Muse subset (1 subject, TP9/FP1/FP2/TP10, 220 Hz), assorted Kaggle Muse meditation sets. "~50–200 subjects" as one dataset is not real.
- notes: Treat as a device class, not a dataset; pick named deposits.

### MindBigData
- status: verified
- download: `https://mindbigdata.com/opendb/index.html` — open direct zips (MW/EP/MU/IN), ODbL; HF `DavidVivancos/MindBigData2022`; also "IMAGENET of the Brain" (`/opendb/imagenet.html`).
- notes: 1 subject, 1,207,293 trials, 1–14 ch depending on device (MindWave 512 Hz, EPOC 128, Muse 220, Insight 128) — doc correct.

### NeuroSky MindWave
- status: unverifiable
- download: no ~30-subject attention/meditation Kaggle corpus matched. Real MindWave data: MindBigData MW subset (1 subject, FP1, 512 Hz), Kaggle re-uploads, UCI "EEG Eye State" (1 subject, Emotiv not MindWave).
- notes: Single-channel FP1 @512 Hz is right for the hardware; the "~30 subjects" corpus is not locatable.

### OpenBCI Ganglion
- status: likely-fabricated
- download: the only official Ganglion data is `https://github.com/openbci-archive/Ganglion-Prototype-Data` — 1 subject, 256 Hz, eyes-open/closed + noise tests. No ~20-subject MI/SSVEP Ganglion corpus exists.
- notes: OpenBCI studies with public data (e.g. 16-ch Cyton MI sets) are different hardware.

### Emotiv EPOC
- status: unverifiable
- download: no single "Emotiv EPOC" dataset. Index of real ones: `https://github.com/Emotiv/emotiv-eeg-datasets`. Example: GAMEEMO on Kaggle (28 subjects, 14-ch EPOC+, 4 games); MindBigData EPOC subset (1 subject, 128 Hz); DEAP is Emotiv-era but 32-ch Biosemi.
- notes: 14-ch/128 Hz hardware spec correct; "~100 subjects" aggregate is not a dataset.

### EEGNet Motor Imagery
- status: likely-fabricated
- download: no such Kaggle dataset. All hits are re-uploads/derivatives of PhysioNet eegmmidb (109 subj, 64 ch) or BCI IV-2a, e.g. `kaggle.com/datasets/utsavsinghal2604/eeg-motorimagery-eegmmidb-v1-0-0`.
- notes: "1–14 channels aggregated from multiple devices" does not describe any real corpus; use eegmmidb directly.

### Steinfeld BCI
- status: likely-fabricated
- download: nothing found across 3 searches ("Steinfeld motor imagery EEG OpenNeuro", "Steinfeld 3 electrodes C3 C4 Fz", site:openneuro.org Steinfeld). The 3-channel 250 Hz MI dataset that does match the numbers is BCI IV-2b (C3/Cz/C4, 9 subjects) or BNCI 2014-004 (NEMAR `nm000135`).
- notes: Almost certainly a confused reference to BCI IV-2b.

### Bonn Seizure
- status: corrected
- download: original Bonn page (`meb.uni-bonn.de/epileptologie/science/physik/eegdata.html`) is **dead** (now redirects to the UKB epilepsy clinic homepage). Obtain via mirrors: `https://eeg.neurokinetikz.com/datasets/bonn`, Kaggle/GitHub re-uploads; 5 ZIPs of 100 `.txt` files.
- notes: 5 sets A–E, 100 files each, 23.6 s @173.61 Hz, single channel. Sets A/B = 5 healthy volunteers; C/D/E = 5 epilepsy patients (not "5 subjects" total).

### PhysioNet Sleep-EDF
- status: verified
- download: PhysioNet **`https://physionet.org/content/sleep-edfx/1.0.0/`** — open, 197 whole-night PSG recordings.
- notes: 197 recordings total; 2 EEG ch (Fpz-Cz, Pz-Oz) at 100 Hz — matches doc.

### Sleep Cassette (EDF)
- status: corrected
- download: same PhysioNet `sleep-edfx` release (the `SC` files) — open. No separate distribution.
- notes: **Duplicate of row 9** — Sleep Cassette is the 153-recording subset (78 subjects) of Sleep-EDF Expanded; the remainder is Sleep Telemetry (44 ST recordings).

### SHHS (Sleep Heart Health)
- status: verified
- download: NSRR **`https://sleepdata.org/datasets/shhs`** — free account + Data Access and Use Agreement, 1–2 week review; also credentialed PhysioNet `https://physionet.org/content/shhpsgdb/`.
- notes: 6,441 subjects (5,000+ is an undercount), 2 EEG ch (C3-A2, C4-A1) at 125 Hz — matches doc.

### MESA Sleep
- status: corrected
- download: NSRR **`https://sleepdata.org/datasets/mesa`** — Data Access and Use Agreement (can be denied).
- notes: 2,237 subjects, in-home PSG; EEG (C4-M1) at **256 Hz**, not 200 Hz.

### DREAM (Monash)
- status: corrected
- download: **`https://www.monash.edu/dream-database`** — open public access; metadata record on figshare `bridges.monash.edu/articles/dataset/The_DREAM_database/22133105`; Kaggle mirror of the pooled EEG+reports.
- notes: Not 18 subjects — initial release is 20 contributing datasets, 505 participants, 2,643 awakenings; access to some source PSGs still follows the originating study's terms.

### Neonatal EEG (Shellhaas)
- status: unverifiable
- download: no public Shellhaas dataset. Searches return only her 2007/2005 clinical papers (reduced-montage vs full 10-20 comparison). No repository, no application form.
- notes: "60 infants, 8–12 ch, application" is not backed by anything public.

### Helsinki Neonatal
- status: corrected
- download: Zenodo **`https://zenodo.org/records/2547147`** (also `10.5281/zenodo.1280684`, v1.0.1 at 4940267) — open, CC BY 4.0, no account.
- notes: 79 term neonates (39 with expert-annotated seizures, 22 seizure-free), **19 referential ch**, 256 Hz — not 39 subjects / 8 ch.

### Intra-op EEG (anesthesia)
- status: unverifiable
- download: nothing public. Searches surface only papers using hospital archives under DUA; no application portal or repository for intraoperative bifrontal EEG depth-of-anesthesia data.
- notes: Aggregate/hospital-archive claim; no access path.
