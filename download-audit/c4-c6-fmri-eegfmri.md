# Download audit — C.4 Naturalistic/Task fMRI, C.5 Developmental/Lifespan, C.6 Simultaneous EEG-fMRI

## Repo/platform cheat-sheet entries found

- **OpenNeuro** — open, free, no registration. Landing `https://openneuro.org/datasets/<dsID>`; bulk: `aws s3 sync --no-sign-request s3://openneuro.org/<dsID>` (public S3 mirror) or `openneuro-py download --dataset <dsID>`. License varies per dataset (mostly CC0/CC BY).
- **OpenNeuro via DataLad** — `datalad clone https://github.com/OpenNeuroDatasets/<dsID>` then `datalad get`.
- **studyforrest (G-Node GIN / Psychoinformatics Forgejo)** — open, no registration. `datalad clone https://gin.g-node.org/studyforrest/studyforrest-data-phase2` (and `-structural`, `-annotations`, etc.), then `datalad get`. Landing `https://www.studyforrest.org/`.
- **FCP/INDI (NITRC)** — open. Landing `https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html`; data in public S3 `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/` (`--no-sign-request`). Legacy DLBS wave 1 via NITRC-IR XNAT (`https://nitrc.org/xnat/`, free account).
- **NIMH Data Archive (NDA)** — free account + repository-specific Data Use Certification (DUC) signed by institution; request via NDA Data Permissions dashboard. Used for BCP.
- **ConnectomeDB (now "powered by BALSA")** — free account + acceptance of HCP data use terms; download from `https://db.humanconnectome.org`.
- **DANDI Archive** — open. `dandi download DANDI:000623` (or web/S3). No registration.
- **CONP / Zenodo (CNeuroMod open subset)** — open, CC0. `datalad clone https://hub.datalad.org/naturalistic-imaging/cneuromod-opendata`; portal `https://portal.conp.ca/dataset?id=projects/cneuromod`, DOI 10.5281/zenodo.8256585.
- **AWS Open Data S3 (NSD)** — anonymous public bucket `s3://natural-scenes-dataset` (us-east-2), `aws s3 ls --no-sign-request s3://natural-scenes-dataset/`. No account. Data Access Agreement form only required for the NSD Data Manual (and some hosted mirrors).
- **KiltHub / figshare (CMU)** — direct HTTPS/DOI download, no registration (BOLD5000 Release 2.0 processed GLM).
- **Hugging Face Datasets** — public, no gate: `huggingface-cli download Fudan-fMRI/CineBrain` (Apache-2.0).
- **ATR BICR (Kyoto)** — DUA by email (signed form), then login/download. `https://bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/`.
- **brain-development.org** — direct HTTP zip download, no registration, CC BY-SA 3.0 (IXI).
- **GitHub + DataLad (Haxby lab)** — `datalad install https://github.com/HaxbyLab/raiders_data` / `http://datasets.datalad.org/?dir=/labs/haxby/raiders`, no registration.

## Per-dataset verification

### Narratives
- status: verified
- download: OpenNeuro ds002345 (345 subjects, MRI/BIDS, CC0), `https://openneuro.org/datasets/ds002345`; bulk `aws s3 sync --no-sign-request s3://openneuro.org/ds002345`. open
- notes:

### NNDb (Naturalistic Neuroimaging DB)
- status: corrected
- download: OpenNeuro ds002837 (`https://openneuro.org/datasets/ds002837`), CC0; S3 `s3://openneuro.org/ds002837`. open
- notes: 86 subjects, not ~180+. Not Nastase lab and not dialogue: Aliko/Gibson (UCL) full-length feature films (Pulp Fiction, Forrest Gump, etc.).

### studyforrest
- status: verified
- download: `https://www.studyforrest.org/`; DataLad clone from `https://gin.g-node.org/studyforrest/studyforrest-data-phase2` (+ `-structural`, `-annotations`) then `datalad get`. open
- notes:

### Courtois Neuromod (CNeuroMod)
- status: corrected
- download: 5 of 6 subjects open (CC0) via CONP: `datalad clone https://hub.datalad.org/naturalistic-imaging/cneuromod-opendata`; all 6 subjects require access form `https://ls.unf-montreal.ca/index.php/971272?newtest=Y&lang=en` + signed inter-institutional Data Transfer Agreement (docs: `https://docs.cneuromod.ca/contents/access.html`). free-registration/DTA
- notes: Not simply "Open (reg)": sub-01/02/03/05/06 are fully open; only sub-04 is DTA-only (per docs).

### Budapest Movie
- status: corrected
- download: OpenNeuro **ds003017** (`https://openneuro.org/datasets/ds003017`), CC0; S3 `s3://openneuro.org/ds003017`. open
- notes: ds001769 is not this dataset (it is "studyforrest_movie_denoised", 1 subject). Budapest has 25 subjects, not ~30.

### Raiders
- status: verified
- download: `datalad install http://datasets.datalad.org/?dir=/labs/haxby/raiders` (or `datalad clone https://github.com/HaxbyLab/raiders_data`), then `datalad get`. open
- notes: Not on OpenNeuro; ds000105 is the separate Haxby 2001 object-recognition set.

### HCP 7T Movie / Retinotopy
- status: verified
- download: ConnectomeDB/BALSA (`https://db.humanconnectome.org`), free account + HCP data use terms. 184 subjects with reprocessed 7T fMRI (rest, movie, retinotopy). free-registration
- notes:

### BOLD5000
- status: verified
- download: Raw BIDS on OpenNeuro ds001499 (`https://openneuro.org/datasets/ds001499`), CC0; processed Release 2.0 on KiltHub/figshare via `https://bold5000-dataset.github.io/website/download.html`. open
- notes:

### NSD (Natural Scenes Dataset)
- status: verified
- download: `https://naturalscenesdataset.org`; anonymous S3 `s3://natural-scenes-dataset` (us-east-2) with `--no-sign-request`; DAA form on the site for the Data Manual. open (DAA only for manual)
- notes: 8 subjects, 7T, 1.8 mm, TR 1.6 s — as stated.

### MyConnectome
- status: corrected
- download: OpenNeuro ds000031 (`https://openneuro.org/datasets/ds000031`), CC0; S3 `s3://openneuro.org/ds000031`. open
- notes: MRI only (rs- and task-fMRI, ~104 sessions over 18 months); no MEG in the release.

### MSC (Midnight Scan Club)
- status: verified
- download: OpenNeuro ds000224 (`https://openneuro.org/datasets/ds000224`), 10 subjects, CC0; S3 `s3://openneuro.org/ds000224`. open
- notes:

### Baby Connectome Project
- status: verified
- download: NDA (`https://nda.nih.gov`), account + BCP-specific Data Use Certification; landing `https://www.humanconnectome.org/study/lifespan-baby-connectome-project`. signed-DUA
- notes: 500 participants, 0–5 y, longitudinal — as stated.

### Dallas Lifespan Brain Study
- status: corrected
- download: OpenNeuro **ds004856** (`https://openneuro.org/datasets/ds004856`, ~212 GB, BIDS) — open, no registration; wave-1 legacy copy also at INDI/NITRC `https://fcon_1000.projects.nitrc.org/indi/retro/dlbs.html`. open
- notes: Primary modern host is OpenNeuro, not NITRC. First epoch n=464 (not ~300), three epochs; includes task fMRI, ASL, PET.

### Neurocognitive Aging (Spreng)
- status: corrected
- download: OpenNeuro **ds003592** (`https://openneuro.org/datasets/ds003592`), CC0; behavior on OSF. open
- notes: 301 subjects (181 younger 18–34, 120 older 60–89), not ~150; two 10-min multi-echo resting runs + T1w (no task fMRI).

### IXI
- status: corrected
- download: `https://brain-development.org/ixi-dataset/` direct HTTP download, no registration, CC BY-SA 3.0. open
- notes: No fMRI at all — T1/T2/PD, MRA, DTI only ("limited fMRI" is wrong).

### Drakenstein Child Health
- status: verified
- download: No public repository; de-identified data "available from the authors upon reasonable request as per cohort guidelines" (NeuroImage 2020, PMC7443699). email-request
- notes: 239 children imaged at age 2–3 y; access is author-mediated, not a formal open application portal.

### CineBrain
- status: corrected
- download: Public Hugging Face dataset `https://huggingface.co/datasets/Fudan-fMRI/CineBrain` (Apache-2.0, ungated; `huggingface-cli download Fudan-fMRI/CineBrain`). open
- notes: No need to contact the Feng group. 6 subjects, 64-ch EEG, 3T; fMRI TR = 0.8 s (not ~2.0 s).

### Carbon Wire Loop (ATR)
- status: verified
- download: DOI `https://doi.org/10.34860/atr-EfP-2025` resolves to `https://bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/`; email signed DUA (form on page) to request login/download. free-registration (DUA)
- notes: 39 participants confirmed; noncommercial use only; 63-ch EEG + ECG + 4 CWL (not 64-ch).

### ds006040 gradCPT
- status: verified
- download: OpenNeuro ds006040 (`https://openneuro.org/datasets/ds006040`), 28 subjects, EEG+fMRI (+DTI). open
- notes:

### ds007216 experience sampling
- status: verified
- download: OpenNeuro ds007216 (`https://openneuro.org/datasets/ds007216`), multi-session simultaneous EEG-fMRI. open
- notes: 24 subjects, not 25.

### ds003768 sleep
- status: verified
- download: OpenNeuro ds003768 (`https://openneuro.org/datasets/ds003768`), simultaneous EEG-fMRI rest/sleep. open
- notes: 33 subjects, not ~20.

### ds005127 NIH sleep
- status: verified
- download: OpenNeuro ds005127 (`https://openneuro.org/datasets/ds005127`), "AMRI 16-N-0031 sleep1", simultaneous EEG-fMRI sleep. open
- notes: 16 subjects, not ~20.

### EEG-PET-MRI sleep
- status: corrected
- download: No public repository; raw PET/fMRI + EEG sleep scoring "available upon request from the corresponding author, with no data access restrictions" (Nat Commun 2025, 10.1038/s41467-025-64414-x). email-request
- notes: Study is from Athinoula A. Martinos Center/MGH (Boston), not Geneva. n=21 as stated.

### NE arousal
- status: corrected
- download: ds001242 is MRI-only (52 subjects, LC/arousal; `https://openneuro.org/datasets/ds001242`); no simultaneous EEG-fMRI arousal dataset is released. ds003768 is sleep EEG-fMRI, a different study. open (components)
- notes: Treat as a composite row, not a single 28-subject EEG-fMRI dataset.

### NAT_VIEW (NKI)
- status: verified
- download: INDI/NITRC page `https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html`; public bucket `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/` (`--no-sign-request`). open
- notes: 22 subjects, 64-ch BrainCapMR, 5000 Hz EEG, movie + checkerboard + rest — as stated.

### INDI Naturalistic
- status: likely-fabricated
- download: No distinct dataset found; the INDI naturalistic EEG-fMRI release is NAT_VIEW (22 subjects) at `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/`. Searched INDI Retrospective page and NITRC listings. open (same as NAT_VIEW)
- notes: Duplicate of the NAT_VIEW row; no separate ~20-subject INDI naturalistic EEG-fMRI dataset.

### HCP 7T EEG-fMRI
- status: likely-fabricated
- download: Does not exist. HCP 7T is MRI-only (rfMRI, movie, retinotopy, dMRI; 184 subjects) at ConnectomeDB. Separate real 7T simultaneous EEG-fMRI data: 8 subjects, `https://zenodo.org/records/15781280`.
- notes: HCP never collected EEG; TR 0.72 s/20-subject EEG-fMRI claim matches no HCP release.

### ds002338 NF XP2
- status: verified
- download: OpenNeuro ds002338 (`https://openneuro.org/datasets/ds002338`), simultaneous EEG-fMRI motor-imagery neurofeedback. open
- notes: 17 subjects, not 23.

### ds002158 Pereira
- status: verified
- download: OpenNeuro ds002158 (`https://openneuro.org/datasets/ds002158`), simultaneous EEG-fMRI speeded discrimination + confidence. open
- notes: 20 subjects as stated.

### ds002718 Wakeman & Henson
- status: corrected
- download: OpenNeuro ds002718 (`https://openneuro.org/datasets/ds002718`), EEGLAB-format MEEG repackaging of ds000117. open
- notes: 18 subjects, not 13. EEG was simultaneous with **MEG**, not fMRI (fMRI was a separate session) — not usable as simultaneous EEG-fMRI.

### ds002725 music emotion
- status: verified
- download: OpenNeuro ds002725 (`https://openneuro.org/datasets/ds002725`), joint EEG-fMRI affective music listening. open
- notes: 21 subjects, not 20.

### ds004752 Zurich
- status: corrected
- download: OpenNeuro ds004752 (`https://openneuro.org/datasets/ds004752`), iEEG + scalp EEG verbal WM. open
- notes: No fMRI in this dataset (modalities: iEEG, EEG); 15 subjects. "TR ~2.0 s" is inapplicable.

### DANDI:000623
- status: verified
- download: DANDI `https://dandiarchive.org/dandiset/000623`, `dandi download DANDI:000623`. open
- notes: "Multimodal single-neuron, iEEG, and fMRI during movie watching in human patients" — matches.

### DANDI:000574
- status: verified
- download: DANDI `https://dandiarchive.org/dandiset/000574`, `dandi download DANDI:000574`. open
- notes: "Human MTL neurons, scalp and intracranial EEG during a verbal working memory task" — matches (no fMRI).

### Other (ds002336, ds004196, ds006033, Allen et al.)
- status: corrected
- download: ds002336 XP1 `https://openneuro.org/datasets/ds002336` (10 subj); ds004196 inner-speech prestudy `https://openneuro.org/datasets/ds004196` (4 subj); ds006033 inner speech `https://openneuro.org/datasets/ds006033` (3 subj). open
- notes: All three accessions exist and are simultaneous EEG-fMRI; "Allen et al." could not be matched to any identifiable dataset — drop or replace.
