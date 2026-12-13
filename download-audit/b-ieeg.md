## Repo/platform cheat-sheet entries found

- **DANDI Archive** — `dandiarchive.org`; free, no account for public dandisets. `pip install dandi` then `dandi download DANDI:<id>` (or `https://dandiarchive.org/dandiset/<id>`). Draft-only dandisets need `DANDI:<id>@draft`. Direct open S3 (`s3://dandiarchive`, no credentials) also works. Cost: none.
- **OpenNeuro** — `openneuro.org/datasets/<id>`; free, no registration, CC0. Open S3 bucket `openneuro.org` (us-east-1): `aws s3 sync --no-sign-request s3://openneuro.org/<id> <dir>`. Also DataLad (`datalad install https://github.com/OpenNeuroDatasets/<id>.git`) and `openneuro-py` (pip) / `@openneuro/cli` (npm). Cost: none.
- **IEEG.org** — `https://www.ieeg.org` / `main.ieeg.org`; free account *application* (`main.ieeg.org/?q=user/register`) requiring institutional contact, data-use justification and acceptance of a Data Usage Agreement. Data are streamed via `pip install ieegpy` (username/password) or the MATLAB toolbox / cloud API; whole-dataset bulk download is explicitly not supported; providers set per-dataset permissions. Cost: none.
- **CRCNS.org** — free account registration (`crcns.org/request-account`) accepting the Terms of Use (scientific use only, no redistribution, cite papers); some individual datasets additionally require PI permission/password. Bulk-download tooling exists. Cost: none.
- **EPILEPSIAE / European Epilepsy Database** — `epilepsiae.eu` is dead ("site desactivated"). Data now licensed by Freiburg via `campus-technologies.de/en/the-european-epilepsy-database-2/` / `epilepsy-database.eu`: Academic Starter €2,500 (25 datasets), Standard €4,500 (50), Extended €9,000 (100), full 275 on request; contact `matthias.duempelmann@uniklinik-freiburg.de`.
- **GitHub (iSEED)** — `github.com/WangJunjie1998/iSEED`; data released only on email request to `junjie.wang@rmlab.cn`; CC BY-NC-ND 4.0.
- **OSF** — `osf.io/<id>/`; public project files downloadable over HTTPS with no login (used by SingleWordProductionDutch `nrgx6` and SMA `7vs4d`).
- **NEMAR** — `nemar.org/dataset/<id>`; free/open, no registration; `nemar dataset download nm000241`, direct HTTPS at `data.nemar.org/nm000241/...`, or anonymous S3 zarr (`s3://nemar/...`, us-east-2). Licences set per dataset.

## Per-dataset verification

### AJILE12
- status: corrected
- download: DANDI 000055 — `pip install dandi && dandi download DANDI:000055` (or https://dandiarchive.org/dandiset/000055); open, no account; 845 GB NWB.
- notes: 12 subjects / 845 GB confirmed, but the task is naturalistic upper-body movement with pose tracking over 55 days — no speech component.

### iEEG+fMRI movie
- status: corrected
- download: DANDI 000623 — `dandi download DANDI:000623`; published version 0.240227.2023; open.
- notes: 16 iEEG subjects (20 participants total), not 10; fMRI was recorded pre-surgery in 11 participants, not simultaneously with iEEG.

### Scalp+iEEG verbal WM
- status: verified
- download: DANDI 000574 — `dandi download DANDI:000574`; published; open; 107 GB.
- notes: 9 subjects with simultaneous scalp EEG + depth iEEG confirmed.

### PtNRGrids
- status: corrected
- download: DANDI 000465 and 000554 — `dandi download DANDI:000465` (or 000554); both published and open.
- notes: Both are **rat** (Rattus norvegicus) barrel-cortex recordings from 4 animals with a 1024-ch/150-µm PtNRGrid, 129 GB; not human and not ~30 subjects. The two dandisets duplicate the same data.

### Hippocampal WM PAC
- status: verified
- download: DANDI 000673 — `dandi download DANDI:000673`; published; open; 23.4 GB.
- notes: 36 subjects confirmed (Rutishauser lab, Nature 2024).

### Human Neuropixels
- status: verified
- download: DANDI 000397 — draft only, no published version: `dandi download DANDI:000397@draft`; open; 24 GB.
- notes: 3 acute intraoperative subjects confirmed.

### FALCON H2 Handwriting
- status: corrected
- download: DANDI 000950 — `dandi download DANDI:000950`; published version 0.241029.1403; open; 1.2 GB.
- notes: One participant (T5, BrainGate2) but two 96-channel Utah arrays = 192 ch, not 96.

### FALCON H1 Reach/Grasp
- status: corrected
- download: DANDI 000954 — only a draft, flagged Invalid in DANDI: `dandi download DANDI:000954@draft`; open but unpublished/incomplete.
- notes: Single participant from the University of Pittsburgh trial (NCT01894802), not BrainGate2; two 96-ch arrays.

### Mouse iEEG+widefield (001211)
- status: verified
- download: DANDI 001211 — draft only: `dandi download DANDI:001211@draft`; open; 2.19 TB.
- notes: 9 mice confirmed; non-human.

### Mouse iEEG+widefield (001543)
- status: verified
- download: DANDI 001543 — `dandi download DANDI:001543`; published version 0.260130.1715; open; 6.81 TB.
- notes: 19 mice confirmed; non-human.

### Scalp+iEEG Zurich
- status: verified
- download: OpenNeuro ds004752 — https://openneuro.org/datasets/ds004752; `aws s3 sync --no-sign-request s3://openneuro.org/ds004752 ds004752`, or DataLad/`openneuro-py`; open, CC0; 11 GB.
- notes: 15 subjects, modalities ieeg+eeg, task verbalWM — matches.

### Podcast ECoG
- status: verified
- download: OpenNeuro ds005574 — https://openneuro.org/datasets/ds005574; open S3 `s3://openneuro.org/ds005574`; 6.1 GB.
- notes: 9 subjects, "The Podcast ECoG dataset", task podcast.

### Visual ECoG
- status: verified
- download: OpenNeuro ds004194 — https://openneuro.org/datasets/ds004194; open S3 `s3://openneuro.org/ds004194`; 8.4 GB.
- notes: 14 subjects; tasks soc/prf/temporalpattern/spatialpattern.

### Romanian iEEG motor
- status: verified
- download: OpenNeuro ds006519 — https://openneuro.org/datasets/ds006519; open S3 `s3://openneuro.org/ds006519`; 1.1 GB.
- notes: 21 subjects; task dcs (cortical stimulation evoking negative motor responses).

### Romanian iEEG visual
- status: verified
- download: OpenNeuro ds005169 — https://openneuro.org/datasets/ds005169; open S3 `s3://openneuro.org/ds005169`; 4.3 GB.
- notes: 20 subjects; task dcs, visual effects.

### sEEG natural speech
- status: verified
- download: OpenNeuro ds004703 — https://openneuro.org/datasets/ds004703; open S3 `s3://openneuro.org/ds004703`; 13.3 GB.
- notes: 10 subjects; task PassiveListen.

### Chinese sEEG resting
- status: verified
- download: OpenNeuro ds005670 — https://openneuro.org/datasets/ds005670; open S3 `s3://openneuro.org/ds005670`; 743 MB.
- notes: 2 subjects; task rest.

### Intraop ECoG
- status: corrected
- download: OpenNeuro ds004944 — https://openneuro.org/datasets/ds004944; open S3 `s3://openneuro.org/ds004944`; 473 MB.
- notes: participants.tsv lists **22** subjects (ages 3–34), not ~5; BCI2000-compatible intraoperative ECoG.

### WIRED ICM
- status: verified
- download: OpenNeuro ds004993 — https://openneuro.org/datasets/ds004993; open S3 `s3://openneuro.org/ds004993`; 320 MB.
- notes: 3 subjects; tasks movietrailers/timit.

### MNI, Grenoble, etc.
- status: corrected
- download: IEEG.org (https://www.ieeg.org) — apply for a free account at https://main.ieeg.org/?q=user/register (institutional contact, data-use purpose, DUA); then stream via `pip install ieegpy` or the MATLAB toolbox/cloud API. No bulk download of whole datasets; per-dataset permissions apply.
- notes: The portal exists and reports >1,200 datasets, but "Open (portal)" understates the registration/DUA and streaming-only access; individual MNI/Grenoble holdings must be checked after login.

### Freiburg, etc.
- status: corrected
- download: CRCNS.org — free account at https://crcns.org/request-account accepting the Terms of Use, then per-dataset download from https://crcns.org/data-sets; some datasets need extra PI permission/password.
- notes: No Freiburg ECoG dataset exists on CRCNS. Its iEEG/ECoG holdings are ieeg-1 (epilepsy HFO iEEG), tes-1 (14-subject ECoG) and mc-1 (monkey motor cortex); "~50+ subjects" is not a single collection.

### European DB
- status: corrected
- download: Paid licence from Freiburg — https://campus-technologies.de/en/the-european-epilepsy-database-2/ (or epilepsy-database.eu): Academic Starter €2,500/25 datasets, Standard €4,500/50, Extended €9,000/100, complete 275 on request; contact matthias.duempelmann@uniklinik-freiburg.de. Original epilepsiae.eu is dead.
- notes: 275 datasets total, but only 60 are invasive iEEG; not freely downloadable.

### iSEED (Chinese emotion)
- status: verified
- download: GitHub https://github.com/WangJunjie1998/iSEED — data provided on request by email to junjie.wang@rmlab.cn; CC BY-NC-ND 4.0.
- notes: sEEG emotion dataset from Ruijin Hospital, Shanghai Jiao Tong; subject count not stated in the repo.

### SingleWordProductionDutch
- status: corrected
- download: Public OSF project https://osf.io/nrgx6/ — direct download of `SingleWordProductionDutch-iBIDS.zip` (2.79 GB), no registration; code at https://github.com/neuralinterfacinglab/SingleWordProductionDutch.
- notes: Fully open, not "partial"; the shared iBIDS dataset covers 10 subjects. Also mirrored on NEMAR as nm000371.

### CerebroVoice
- status: corrected
- download: NEMAR nm000241 — https://nemar.org/dataset/nm000241; `nemar dataset download nm000241` or direct HTTPS https://data.nemar.org/nm000241/latest/; CC BY 4.0, open, no registration.
- notes: 2 subjects (not "TBD"), 1.87 GB; bilingual Mandarin/English sEEG speech.

### SMA iEEG Speech
- status: corrected
- download: Bullock et al., iScience 2025 (115 patients) — deidentified SMA data public on OSF https://osf.io/7vs4d/ (single derived file `SMA_all_scrambled.mat`, 123 KB); raw iEEG is not released, further data only from the lead contact on request.
- notes: Cohort is 115 patients, not merely ">50"; only derived/aggregated SMA data is publicly available.
