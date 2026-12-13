## Repo/platform cheat-sheet entries found

- **Cam-CAN Data Portal** (camcan-archive.mrc-cbu.cam.ac.uk) — free but *approved application*: create account, submit the online request form at `/projects/camcan/request`, Cam-CAN reviews, then pull via SFTP/FTP after email approval. Undergraduate/MSc/PhD students must have their supervisor submit. No cost.
- **ConnectomeDB** (db.humanconnectome.org) — free registration + acceptance of HCP "Open Access Data Use Terms"; downloads run through the Aspera Connect browser plugin (some individual files over plain HTTPS). MEG data are packaged per subject/modality; whole MEG release ≈20 TB.
- **HCP open S3 bucket** (`s3://hcp-openaccess`, us-east-1) — was an AWS Public Data Set; as of this audit anonymous access is denied (403 on both ListBucket and GetObject of a known MR key), so S3 is no longer a frictionless mirror — use ConnectomeDB.
- **NDA / NIMH Data Archive** (nda.nih.gov) — account + electronically signed Data Use Certification (DUC) requiring NIH-recognized institution, authorized signatory, active FWA; approval valid 1 year, must be renewed. Used for all HCP-Development/Lifespan data (Collection #2846).
- **OpenNeuro** (openneuro.org) — fully open, no registration, no DUA (licenses vary per dataset, mostly CC0/CC-BY). Access: web dataset page, `openneuro download <dsid> <dir>` (openneuro-cli), or anonymous S3 `https://s3.amazonaws.com/openneuro.org/<dsid>/...`. Public GraphQL endpoint `https://openneuro.org/crn/graphql` gives authoritative dataset/modality/subject counts.
- **MNE-Python dataset fetchers** — not shipped in the PyPI wheel; `mne.datasets.<name>.data_path()` downloads on first call from MNE/OSF mirrors.
- **TU Berlin hBCI page** (doc.ml.tu-berlin.de/hBCI) — free direct download after ticking "I have read and agree with the GNU license terms"; no account. (Not depositonce.)
- **NEMAR** (nemar.org) — open BIDS mirror of OpenNeuro + NEMAR-native BIDS datasets, per-dataset pages `nemar.org/dataset/nmXXXXXX`, open download.
- **openfnirs.org/data/** — live WordPress page, plain HTML table of ~16 fNIRS datasets, each cell links out to the actual host (Zenodo, OpenNeuro, figshare, lab pages). Page is explicitly "kept for historical purposes"; no hosting of its own.

## Per-dataset verification

### Cam-CAN MEG
- status: corrected
- download: https://camcan-archive.mrc-cbu.cam.ac.uk → "Request Data" form at https://camcan-archive.mrc-cbu.cam.ac.uk/projects/camcan/request ; account + application, Cam-CAN approval by email, then SFTP/FTP. Free; supervisor must apply for students. Phases 2/3 MEG released as "CC700 Raw MEG" / "CC280 Raw MEG" (raw + MaxFiltered FIF).
- notes: Not instant "open (reg)" — it is a reviewed application. MEG actually processed for ~623 subjects (656 in repo; ~700 was the cohort target). 306-ch VectorView @1 kHz is correct.

### HCP MEP (Young Adult)
- status: verified
- download: register at https://db.humanconnectome.org and accept the Open Access Data Use Terms, then download the "500 Subjects + MEG2" (or S900) MEG packages via Aspera Connect / HTTPS; ~20 TB total. S3 mirror s3://hcp-openaccess now returns 403 anonymously.
- notes: Name is HCP **MEG**, not "MEP". 95 subjects have some MEG (only ~50 completed the full protocol; 67 in the MEG2 release), 248 magnetometers + 23 refs at 2034.51 Hz.

### HCP Development MEG
- status: likely-fabricated
- download: no MEG exists. HCP-D lives in NDA Collection #2846 (https://nda.nih.gov/edit_collection.html?id=2846) behind NDA account + signed DUC; released modalities are structural MRI, resting-state fMRI, task fMRI and dMRI for 655 subjects.
- notes: HCP-Development (and HCP-Aging) never collected MEG. Delete this row; the doc's "~50–100 pediatric MEG subjects" has no source.

### ds000117 (OpenNeuro)
- status: verified
- download: https://openneuro.org/datasets/ds000117 — open, no registration. `openneuro download ds000117 ds000117`, or anonymous S3 `https://s3.amazonaws.com/openneuro.org/ds000117/`.
- notes: 16 participants + sub-emptyroom; ses-meg (306 MEG + 70 EEG channels in the same .fif, 1100 Hz) and ses-mri (fMRI/anat). EEG has no separate session/files and OpenNeuro tags modalities as mri+meg only.

### MNE Sample
- status: corrected
- download: not bundled in the pip package — `python -c "import mne; mne.datasets.sample.data_path()"` downloads ~1.5 GB on first use (mne.tools/OSF mirror).
- notes: 1 subject, 306 MEG + 60 EEG, 600.6 Hz. Auditory/visual checkerboard + tone, not "left/right tone" only.

### OpenNeuro MEG aggregate
- status: corrected
- download: https://openneuro.org/search/modality/meg (open); count programmatically at `https://openneuro.org/crn/graphql` with `datasets(modality:"MEG"){ pageInfo{count} }`.
- notes: As of Dec 2026 there are **70** MEG datasets (not ~15), summing ~1,779 subject entries (median 21/dataset, max 251 = ds005752 NIMH Healthy Research Volunteer). ~200 subjects is a large undercount (empty-room labels inflate slightly).

### Shin2017A
- status: corrected
- download: https://doc.ml.tu-berlin.de/hBCI — tick the GNU-license checkbox and download the subject archives directly (free, no account). Mirrors: NEMAR https://nemar.org/dataset/nm000267 ; auto-fetch via MOABB `moabb.datasets.Shin2017A()`.
- notes: 29 subjects; fNIRS is 36 channels (14 sources × 16 detectors) at 12.5 Hz, EEG is 30 ch at 200 Hz — the doc's "30 optodes / 10 Hz" conflates EEG channel count/rate with fNIRS. Host is doc.ml.tu-berlin.de, not depositonce.

### Shin2017B
- status: corrected
- download: same TU Berlin page https://doc.ml.tu-berlin.de/hBCI (mental-arithmetic experiment); mirror https://nemar.org/dataset/nm000268 ; `moabb.datasets.Shin2017B()`.
- notes: Same 29 subjects / 36 fNIRS ch @12.5 Hz / 30 EEG ch @200 Hz.

### OpenFNIRS aggregate
- status: corrected
- download: https://openfnirs.org/data/ — HTML table of ~16 datasets; each row links out to Zenodo, OpenNeuro, figshare or a lab server. Site is alive (HTTP 200) but flagged "kept for historical purposes"; it now tells users to deposit BIDS-fNIRS data on OpenNeuro instead.
- notes: 16 entries, not ~20. Larger modern aggregate is OpenNeuro's NIRS filter: 32 datasets, ~1,392 subject entries (incl. ds009191 "Cognitive Aging", 480).

### Liu2020BETA-fNIRS
- status: likely-fabricated
- download: none exists. The real BETA is EEG-only, 64-ch, 70 subjects, 40-target SSVEP: https://nemar.org/dataset/nm000129 (also bci.med.tsinghua.edu.cn).
- notes: No fNIRS variant of BETA was ever released; the row is a non-dataset placeholder and should be dropped.

### fNIRS during walking (various)
- status: unverifiable
- download: no single collection — nothing published under this name. Real walking/mobile fNIRS items: NEMAR nm001056 (fNIRS + freezing of gait in Parkinson's, 44 subjects, https://nemar.org/dataset/nm001056), OpenNeuro ds008544 (mobile/wearable diffuse optical tomography, cognitive-motor dual-task, 39, https://openneuro.org/datasets/ds008544), NEMAR nm000320 (motor imagery during walking with lower-limb exoskeleton).
- notes: "~50 aggregate, Open" is not a verifiable dataset; walking fNIRS is scattered across NEMAR/OpenNeuro/Zenodo with no unified landing page.
