## Repo/platform cheat-sheet entries found

- **PhysioNet** — open-access = free account + click-through license (no DUA review); credentialed = separate credentialed-access agreement (data use training + signed DUA). Per-project license varies (I-CARE CC BY-NC-SA 4.0; BIDSleep ODC-BY 1.0). Files: `https://physionet.org/files/<project>/<ver>/…`; wget/curl or `wget -r -N -c -np`.
- **OpenNeuro** — fully open (CC0 or CC BY-SA per dataset), no registration. Download: `openneuro download --snapshot <v> dsXXXXXX out/`, `datalad install https://github.com/OpenNeuroDatasets/dsXXXXXX`, or `aws s3 sync --no-sign-request s3://openneuro.org/dsXXXXXX`.
- **NEMAR** — mirror of OpenNeuro/other EEG in BIDS; `nemar dataset download nmXXXXXX`; free account.
- **NDA (NIMH Data Archive)** — `https://nda.nih.gov`: free account + institutional **Data Use Certification (DUC)** approved by a data access committee (no cost, non-commercial only); then NDA Query/Filter Cart → data package → NDA Download Manager or NDA-issued S3 credentials.
- **NSRR (sleepdata.org)** — free account + **Data Access and Use Agreement (DAUA)** signed by an institutional official, reviewed by NSRR DAC (~1–2 weeks). Downloads via `nsrr` Ruby gem (`nsrr download <ds>/polysomnography/edfs`) after `sleepdata.org/token`.
- **Synapse (synapse.org)** — free Synapse account required for every project; per-project Terms of Use (some CC BY 4.0, some click-through, some DUA). Direct HTTPS/S3 via `synapseclient`.
- **NITRC / INDI (fcon_1000)** — no registration; direct HTTP file lists per subject/paradigm, plus anonymous S3 for INDI buckets (`fcp-indi/...`, HTTP GET only, no FTP).
- **AWS Open Data buckets** — anonymous `s3://fcp-indi/data/Projects/{HBN/BIDS_EEG, INDI/MPI-LEMON}`; `--no-sign-request` or plain HTTPS.
- **NEDC / TUH (isip.piconepress.com)** — automated e-mail registration → username/password → `rsync -auxv <user>@www.isip.piconepress.com:data/tuh_eeg/...`; unencumbered license (research **and** commercial use), no fee.
- **OSF (osf.io)** — open project, direct ZIP/file download, no account for public projects.
- **Zenodo** — open, direct HTTPS per file, DOI-resolvable; license per record (NMT; DOD = MIT).
- **Bridges/Monash figshare (10.26180/…)** — Monash research repository; open registry table + per-dataset links.
- **LORIS** — `chbmp-open.loris.ca`: web-based cohort browser with direct file download, open.
- **BDSP (bdsp.io)** — credentialed access tier for full I-CARE (1,020 patients) and other clinical EEG; separate registration + DUA.
- **GitHub** — code/annotation-only releases (SzCORE `esl-epfl/szcore`; RAMSES annotations `jbernabei/ICU_EEG`, `nathanielnyema/RAMSES`); no EEG waveforms in-repo.
- **Brainclinics (TDBrain)** — ORCID login + data-use-agreement acceptance on `brainclinics.com/resources/tdbrain-dataset`, then direct ~15 GB download (zip password mailed).
- **vitaldb.net** — open, no key: web downloader + REST API `https://api.vitaldb.net` (FHIR R4 + per-case parquet/.vital), CC BY 4.0.

## Per-dataset verification

### HBN (Healthy Brain Networks)
- status: corrected
- download: OpenNeuro releases **ds005505–ds005515** (11 releases, CC BY-SA 4.0), e.g. https://openneuro.org/datasets/ds005505 ; anonymous S3 `s3://fcp-indi/data/Projects/HBN/BIDS_EEG/` (per-release dirs `cmi_bids_R1…R12`); NeurIPS-2025 challenge subset/splits documented at https://eeg2025.github.io/data (access via CMI data-use agreement for R12 test release). Access: **open**.
- notes: Not NDA/DUC-gated as the doc claims; >3,000 participants already released (doc's ~2,000 stale). 128-ch EGI @500 Hz correct.

### ABCD Study EEG
- status: verified
- download: NIMH Data Archive https://nda.nih.gov (ABCD collection) — free NDA account, institutional **DUC** approval, then Query → image/EEG package → NDA Download Manager or NDA S3 credentials. Release notes list "raw and derived brain imaging, **EEG**, and motion (actigraphy) data using the BIDS standard". Access: **signed-DUA** (free).
- notes: EEG is part of the standard NDA release; no separate EEG-only portal.

### TDBrain
- status: verified
- download: https://brainclinics.com/resources/tdbrain-dataset → accept data-use agreement + **ORCID login** → direct download (~15 GB BDF/BIDS, zips password-protected, password e-mailed). Access: **free-registration** (CC BY 4.0).
- notes: 1,274 EEGs incl. healthy + psychiatric (doc's 1,200 low but harmless).

### TUH EEG Corpus v2.0.2
- status: corrected
- download: https://isip.piconepress.com/projects/nedc/html/tuh_eeg/ → automated registration (name/e-mail/institution) returns username+password → `rsync -auxv <user>@www.isip.piconepress.com:data/tuh_eeg/tuh_eeg/v2.0.2/ ./`. Free, "unencumbered" license permitting commercial use. Access: **free-registration**.
- notes: v2.0.2 is **26,846 recordings (2002–2017)**; the 60,000+ figure is the aggregate ongoing NEDC corpus (TUEG+TUAB+TUSZ+…), not v2.0.2.

### MIPDB (Multimodal)
- status: corrected
- download: Child Mind Institute / INDI direct HTTP: http://fcon_1000.projects.nitrc.org/indi/cmi_eeg/eeg.html (per-paradigm `.raw`/`.csv` + `.sfp` channel locations), no registration, no NDA. Access: **open**.
- notes: Not distributed via NDA; host is CMI/INDI-NITRC.

### Cuban Human Brain Mapping
- status: corrected
- download: Synapse project **syn22324937** (https://www.synapse.org/Synapse:syn22324937) — free Synapse account + project terms; open LORIS mirror https://chbmp-open.loris.ca for browsing/direct file download. Access: **free-registration**.
- notes: 282 participants, 64–120 ch (doc's ~200 / 64 ch understates).

### Latin American Brain Health
- status: corrected
- download: Synapse project **syn51549340** (BrainLat; https://www.synapse.org/Synapse:syn51549340) — free Synapse account; dataset licensed CC BY 4.0 per the Sci Data paper. Access: **free-registration**.
- notes: 780 participants (530 patients + 250 HC) overall, BIDS MRI + high-density resting EEG; doc's ~200 is the EEG-bearing subset at best.

### LEMON (Leipzig)
- status: verified
- download: NITRC/INDI landing page https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html → anonymous S3 `fcp-indi/data/Projects/INDI/MPI-LEMON` (HTTPS GET, or Cyberduck anonymous); mirrors OpenNeuro **ds000221** and NEMAR **nm000179**. Access: **open**.
- notes: 228 participants in the release (doc ~200 fine); NITRC is the index, MPI Leipzig is the data owner.

### Resting-State across Lifespan
- status: verified
- download: OpenNeuro **ds005385** https://openneuro.org/datasets/ds005385 — `openneuro download --snapshot 1.0.x ds005385 out/` or datalad clone. Access: **open**.
- notes: 608 subjects, 64-ch, Dortmund Vital Study + 208-subject 5-y follow-up — matches doc.

### Large EEG gambling task
- status: unverifiable
- download: no OSF/OpenNeuro/DataCite record found for "~100 subjects, 64 ch, 512 Hz, ~1 h". Only large open gambling-task EEG located: 500-participant reward-positivity dataset, https://osf.io/65x4v/ (64- and 32-electrode subsets) cited as the source in bioRxiv 2022.08.03.502683. Access: **open** (if that is the intended set).
- notes: Searched OSF, OpenNeuro, DataCite for "gambling task EEG dataset"; doc's subject count/channel/rate combination does not match any single record found.

### NMT Scalp EEG (India)
- status: corrected
- download: **Zenodo** https://doi.org/10.5281/zenodo.10909103 (direct per-file download); mirror NEMAR **nm000181**. Access: **open**.
- notes: 2,417 recordings / ~625 h (not ~2,000); hosted on Zenodo, **not figshare**; 19 EEG ch + 2 refs, EDF.

### VitalDB (Korea)
- status: verified
- download: https://vitaldb.net/dataset (web downloader, per-case `.vital`/parquet) + open REST API https://api.vitaldb.net (FHIR R4, no key); Python `vitaldb` package. Access: **open** (CC BY 4.0).
- notes: BIS/EEG track available for 5,867 of 6,388 cases.

### RAMSES ICU cEEG
- status: unverifiable
- download: dataset exists (77 ICU cEEG records, UPenn Health System 2017–2019, 27 with seizures, 265 seizures) and the paper states it was made public, but no public raw-EEG repository could be located. Public artefacts: annotation `.mat` files at https://github.com/jbernabei/ICU_EEG and system code at https://github.com/nathanielnyema/RAMSES. Access: **email-request** (authors) / unclear.
- notes: Doc's "Open" and 19–21 ch are unsupported; channels are the clinical ICU montage. Not on PhysioNet, Zenodo, OpenNeuro or Synapse.

### NDA EEG Aggregates
- status: verified
- download: https://nda.nih.gov — free account, institutional **DUC**, then Data Query/Filter Cart filtered on EEG experiment structures (`eeg_sub_files01`, `eeg_details01`) → data package → NDA Download Manager / NDA S3. Access: **signed-DUA** (free).
- notes: This is an access route, not a dataset; there is no single "NDA EEG Aggregates" release.

### SzCORE Benchmark
- status: corrected
- download: framework/benchmark repo https://github.com/esl-epfl/szcore + https://epilepsybenchmarks.com/datasets — benchmark aggregates existing corpora converted to BIDS/HED-SCORE: CHB-MIT (PhysioNet, open), TUH EEG Seizure Corpus (NEDC registration), Siena Scalp EEG (open), plus TUH Sz 675 subj / 1,476 h / 4,029 seizures. 2025 challenge evaluation set is **private**. Access: **open** (framework) but underlying data inherit each corpus's terms.
- notes: Not a standalone ~100-subject/500-h dataset; it is a validation harness over public datasets.

### I-CARE (PhysioNet 2023)
- status: corrected
- download: https://physionet.org/content/i-care/2.1/ — PhysioNet account + click-through **Open Access** license (CC BY-NC-SA 4.0, non-commercial); 607-patient training set. Full 1,020 patients: credentialed at https://bdsp.io/content/bdsp-icare/2.0. Access: **open** (training) / **signed-DUA** (full).
- notes: 18 bipolar channel pairs downsampled to **100 Hz**, 32,712 h in v1.0 training set — doc's 19 ch / 200–512 Hz / 56,000 h wrong. Non-commercial license blocks commercial pretraining.

### HarMNqEEG
- status: corrected
- download: Synapse project **syn26712979** (https://www.synapse.org/Synapse:syn26712979) — free Synapse account. Contains anonymized metadata + **cross-spectral tensors**, not raw EEG time series (raw waveforms are not redistributed). Access: **free-registration**.
- notes: 1,564 subjects, 14 studies, 9 countries, 12 devices; unusable as raw-waveform pretraining data.

### SLEEP Dataset
- status: unverifiable
- download: no dataset named "SLEEP Dataset" with ~100 subjects / 2–19+ ch / 200 Hz / 8 h could be identified. Closest candidates: Sleep-EDF Expanded (https://physionet.org/content/sleep-edfx/, 197 nights, 2 EEG ch @100 Hz) and ISRUC Cohort I (100 subj, 19 ch @200 Hz — already row 12). Access: **unclear**.
- notes: Searched PhysioNet, OpenNeuro, NSRR, Zenodo for "SLEEP dataset 100 subjects 19 channels 200 Hz"; row appears to be a placeholder.

### AHPHY-SLEEP
- status: corrected
- download: **ANPHY-Sleep** on OSF, DOI https://doi.org/10.17605/OSF.IO/R26FH — single `ANPHY-Sleep.zip`, direct download, no registration. Access: **open**.
- notes: Name is ANPHY-Sleep; 29 healthy adults recorded with **83-ch hdEEG @1000 Hz** (doc's ~50 subj / "varies" wrong).

### DREAM (Dream EEG)
- status: corrected
- download: registry landing page https://monash.edu/dream-database, DOI **10.26180/22133105** (Bridges/Monash); metadata table open, each dataset's raw EEG either a public URL in the "Data URL" field or by request to the contributing author. Access: **mixed** (open registry / per-dataset request).
- notes: 505 participants and 2,643 awakenings across 20 studies in v1 (not ~50 subj); CC BY 4.0.

### SHHS (Sleep Heart Health)
- status: verified
- download: https://sleepdata.org/datasets/shhs — free NSRR account + institutional **DAUA** signed and approved by NSRR DAC (1–2 wk), then token + `nsrr download shhs/polysomnography/edfs`. Access: **signed-DUA** (free).
- notes: —

### MrOS Sleep
- status: verified
- download: https://sleepdata.org/datasets/mros — same NSRR account + DAUA flow; `nsrr download mros/polysomnography/edfs`. Access: **signed-DUA** (free).
- notes: —

### Wisconsin Sleep Cohort
- status: verified
- download: https://sleepdata.org/datasets/wsc — NSRR account + DAUA; multi-visit PSGs under `polysomnography/edfs`. Access: **signed-DUA** (free).
- notes: —

### Cleveland Family Sleep
- status: verified
- download: https://sleepdata.org/datasets/cfs — NSRR account + DAUA; `nsrr download cfs/polysomnography/edfs`. Access: **signed-DUA** (free).
- notes: —

### SOF Sleep (older women)
- status: verified
- download: https://sleepdata.org/datasets/sof — NSRR account + DAUA. Access: **signed-DUA** (free).
- notes: —

### CHAT (Childhood Adenotonsillectomy)
- status: verified
- download: https://sleepdata.org/datasets/chat — NSRR account + DAUA. Access: **signed-DUA** (free).
- notes: 464 randomized children (1,447 screening PSGs), not "~1,000+".

### BIDSleep (wearable + EEG)
- status: corrected
- download: https://physionet.org/content/bidsleep-dataset/1.0.1/ — PhysioNet account + click-through **Open Access**, ODC-BY 1.0; per-night `motion.csv`, `hr.csv`, `labels.mat`. Access: **open**.
- notes: Exists (47 subjects, 253 nights) but ships **no EEG waveforms** — only Apple Watch accelerometry/HR plus Dreem-2-derived sleep labels; unusable as 5-ch EEG pretraining data.

### DOD-H / DOD-O (Dreem Open Datasets)
- status: corrected
- download: **Zenodo** https://doi.org/10.5281/zenodo.15900394 — `dodh.zip` (21.9 GB) and `dodo.zip` (36.2 GB), MIT license, direct HTTPS; code at https://github.com/Dreem-Organization/dreem-learning-open. Access: **open**.
- notes: Not on PhysioNet; 25 healthy + 55 OSA (56 h5 files in the release).

### ISRUC-Sleep
- status: verified
- download: https://sleeptight.isr.uc.pt/index.html@p=48.html — direct download links (Cohort I 14.12 GB, II 2.2 GB, III 1.35 GB), **no registration**; alternate `http://dataset.isr.uc.pt/ISRUC_Sleep/subgroupI/<id>.rar`; mirror NEMAR nm000111. Access: **open**.
- notes: Cohort I = 100 subjects, 19 ch @200 Hz; cohorts II/III are 8 and 10 healthy subjects.
