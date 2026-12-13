## Repo/platform cheat-sheet entries found

- **UK Biobank AMS + UKB-RAP** — online application (ukbiobank.ac.uk/enable-your-research/apply-for-access); access fee Tier 3 £9,000/3 yr (£500 students/LMIC), VAT excl.; all analysis on DNAnexus-run UKB-RAP with separate £ compute/storage/egress billing.
- **NDA (NIMH Data Archive, nda.nih.gov)** — free account + Data Use Certification (DUC); PI or institution signs; per-collection permission groups. Now also used for ABCD, HCP-A, HCP-D, HBCD-successor NBDC, B-SNIP, PING.
- **NBDC Data Hub** — new NIH Brain Development Cohorts portal (ABCD + HBCD); DUC + Responsible Data Use training + NIST SP 800-171 attestation.
- **ConnectomeDB powered by BALSA** — free registration + electronic Open Access Data Use Terms; "ConnectomeDB Classic" being retired; per-project DUTs (HCP-YA 2025, AABC).
- **Connectome S3** — HCP data on AWS S3 with researcher AWS credentials after Open Access terms acceptance.
- **NITRC / NITRC-IR (fcon_1000.projects.nitrc.org)** — free NITRC account; request membership of the "1000 Functional Connectomes / INDI" group (auto-approved, hours); direct `/frs` downloads and XNAT projects.
- **FCP/INDI S3** — anonymous public buckets, e.g. `s3://fcp-indi/data/Projects/RocklandSample/RawDataBIDSLatest`, `s3://fcp-indi/data/Projects/INDI/SALD`, `s3://fcp-indi/data/Projects/ABIDE_Initiative/Outputs/lle/`.
- **OpenNeuro (openneuro.org)** — CC0/terms click-through; no account; `aws s3 sync --no-sign-request s3://openneuro.org/dsXXXXXX`.
- **COINS Data Exchange** — parallel distribution for CoRR/ABIDE after data-owner approval.
- **LONI IDA (ida.loni.usc.edu)** — account + per-project online DUA application (`appApply.jsp?project=ADNI|PPMI|AIBL`).
- **OASIS XNAT (oasis-brains.org)** — web DUA form; download via XNAT "Browse Data"; or e-mail signed DUA + summary to oasis-brains@nrg.wustl.edu.
- **ScienceDB / Science Data Bank (scidb.cn)** — public dataset + customised Data Use Agreement click-through; DOI 10.11922/sciencedb.01374.
- **ATR DecNef Brain Data Repository (bicr-resource.atr.jp)** — Application Form for Data Usage, signed and submitted; account credentials issued by e-mail.
- **Harvard Dataverse** — accept "Open Access Data Use Terms", then tar downloads.
- **dbGaP** — eRA Commons PI + Data Access Request, reviewed by NIH DAC.
- **Edinburgh DataShare (hdl.handle.net/10283/720)** — open collection, supplementary material only for BRAINS.
- **figshare** — direct download, no account.
- **Brain-CODE (braincode.ca)** — register + Data Access Request with ethics approval, reviewed by Data Access Committee.
- **NACC (naccdata.org)** — free data request form, worldwide, 3-business-day acknowledgement.
- **NRU / Cimbi (nru.dk/cimbidb)** — application form reviewed case-by-case.
- **SchizConnect (schizconnect.org)** — federated mediation over FBIRN/NUSDAST/etc.; NITRC project has "no file packages".
- **NiDB (olinnidb.org)** — public instance previously served ABIDE/B-SNIP/MID; **TLS certificate expired, site unreachable** at audit time.
- **rfmri.org (R-fMRI Network)** — DUA form downloaded, signed, e-mailed to rfmrilab@gmail.com.

## Per-dataset verification

### UK Biobank
- status: verified
- download: Application via UK Biobank Access Management System (ukbiobank.ac.uk/enable-your-research/apply-for-access); approved projects pay a tiered access fee (Tier 3 £9,000 for 3 years, £500 for students/low-income-country researchers, excl. VAT) and must work inside the DNAnexus-run UKB-RAP, billed separately for compute/storage/egress.
- notes: friction = paid-application + mandatory cloud workspace; no bulk local download of imaging.

### ABCD Study
- status: verified
- download: NIMH Data Archive (nda.nih.gov) — free NDA account plus an approved Data Use Certification (individual or group-level); annual curated releases (5.0/5.1) plus fast-track unprocessed imaging; now also surfaced through the NBDC Data Hub. See abcdstudy.org/scientists/data-sharing/annual-curated-data.
- notes: free-registration→signed-DUC; trainees must be on a group DUC.

### HCP Young Adult
- status: corrected
- download: Register at "ConnectomeDB powered by BALSA" (entry via humanconnectome.org/study/hcp-young-adult/data-releases), accept the HCP-YA Open Access Data Use Terms, then queue subjects; AWS S3 access also available after acceptance.
- notes: legacy ConnectomeDB is being shut down; current release = 1,071 processed subjects (45 retest), 1,113 with unprocessed data, 1,206 with phenotypes.

### HCP Development
- status: corrected
- download: Raw MRI is NDA-restricted (NDA account + DUC; Lifespan 2.0 release). Derived products only are openly available under CC BY-SA 4.0 at github.com/data-hcp/lifespan.
- notes: doc's "Open" is wrong for raw HCP-D; only derivatives are open.

### HCP Aging
- status: corrected
- download: Raw HCP-A on NDA (part of NDA's ABCD permission group; request in Permissions Dashboard). Imaging + phenotype also on ConnectomeDB/BALSA after registering and accepting the AABC Data Use Terms (academic/non-profit/government e-mail required). Derived files CC BY-SA at github.com/data-hcp/lifespan.
- notes: two distinct routes; neither is unauthenticated.

### HBCD (HEALthy Brain)
- status: verified
- download: Access via the NIH Brain Development Cohorts (NBDC) Data Hub — apply for a Data Use Certification, complete Responsible Data and Biospecimen Use training, and attest to NIST SP 800-171 (or ISO 27001/27002) compliance; route described at hbcdstudy.org/data-sharing.
- notes: signed-DUA; no standalone NDA-only route any more.

### eNKI Rockland
- status: verified
- download: Register a free NITRC account and join the 1000 Functional Connectomes/INDI group, then download from fcon_1000.projects.nitrc.org/indi/enhanced/ (DUA required) or anonymously from `s3://fcp-indi/data/Projects/RocklandSample/` (BIDS).
- notes: open-after-registration, CC BY-NC.

### NeuroSTORM pretraining
- status: corrected
- download: Code + weights only — github.com/CUHK-AIM-Group/NeuroSTORM; checkpoints on Hugging Face (`zxcvb20001/NeuroSTORM`). There is no downloadable "50,000-subject" corpus.
- notes: this row is a model, not a dataset; the pretraining corpora are the individually gated sets listed elsewhere.

### ADNI
- status: verified
- download: Create an IDA account at ida.loni.usc.edu, then submit the ADNI online application/Data Use Agreement (`ida.loni.usc.edu/collaboration/access/appApply.jsp?project=ADNI`); approved users download from IDA.
- notes: free but signed-DUA; no redistribution of subject-level data.

### PPMI
- status: corrected
- download: Register at ppmi-info.org → "Access Data", then apply for the PPMI Data Use Agreement on LONI IDA (`appApply.jsp?project=PPMI`); data downloaded from IDA.
- notes: friction is signed-DUA + application, not merely "open (reg)".

### OASIS-3
- status: verified
- download: Submit the OASIS Data Use Agreement at oasis-brains.org/access (or e-mail a signed DUA + one-page summary to oasis-brains@nrg.wustl.edu); download via XNAT "Browse Data".
- notes: free, click-through DUA; each collaborator must apply separately.

### OASIS-4
- status: verified
- download: Same OASIS DUA/access form at oasis-brains.org/access; OASIS-4 distributed through the same XNAT.
- notes:

### AIBL
- status: verified
- download: Imaging/clinical core via LONI IDA (`appApply.jsp?project=AIBL`, account + AIBL/ADNI DUA). Extended dataset (full clinical history, genotype, methylation, actigraphy) requires a separate AIBL Expression of Interest form to the AIBL management committee/CSIRO (aibl.org.au/collaboration).
- notes: two-tier access; the EOI route is the real gate for non-imaging data.

### NUSDAST
- status: verified
- download: Free NITRC login, then NITRC-IR XNAT project "NUDataSharing" (nitrc.org/ir, search NUDataSharing); non-imaging data are in each session's "Resources".
- notes: 139 schizophrenia + 136 controls = 275.

### COBRE
- status: corrected
- download: fcon_1000.projects.nitrc.org/indi/retro/cobre.html — free NITRC account + INDI/FCP group membership, then `COBRE_scan_data.tgz` etc. CC BY-NC.
- notes: **ds000030 is not COBRE** — it is the UCLA Consortium for Neuropsychiatric Phenomics LA5c study (272 subjects). COBRE = 72 schizophrenia + 75 controls.

### REST-meta-MDD
- status: corrected
- download: rfmri.org/REST-meta-MDD — download the sharing package directly, sign the DIRECT/REST-meta-MDD Data Use Agreement and e-mail the scan to rfmrilab@gmail.com; unrestricted sharing since 2020-01-01.
- notes: distributes DPARSF-preprocessed derived indices/time series + demographics, **not raw BOLD**; it is DUA-gated open, not consortium-restricted.

### Brain-CODE (Ontario Brain Institute)
- status: verified
- download: Register at braincode.ca/user/register, submit a Data Access Request with ethics approval; reviewed by the Brain-CODE Data Access Committee/Steering Committee, then Terms of Use + DUA. Some public data releases need no DAC review (braincode.ca/content/public-data-releases).
- notes:

### PAIN Repository
- status: unverifiable
- download: No live route found. painrepository.org (and /repositories/) now serves an unrelated gambling page; re3data record r3d100011913 still lists "restricted" access via institutional membership agreement + registration, contact info@painrepository.org.
- notes: treat as defunct/at-risk; the related OpenPain platform (openpain.org) is a different repository.

### IMAGEN
- status: corrected
- download: Submit a one-manuscript proposal sponsored by an IMAGEN PI to the IMAGEN Executive Committee (databank contact imagendatabase@cea.fr, imagen-project.org/the-imagen-dataset); non-EU applicants must additionally sign a GDPR data sharing agreement plus a Transfer Impact Assessment, then receive a database account.
- notes: imagen-europe.com is not the data portal.

### ALSPAC
- status: verified
- download: Read the ALSPAC access policy, then submit a proposal through the Online Proposal System ("Request a Proposal Form" at bristol.ac.uk/alspac/researchers/access); Executive Committee decision within 10 working days; cost-recovery fee applies.
- notes: paid-application (cost recovery), not merely a proposal.

### Generation R
- status: verified
- download: Collaboration request to the Generation R management (Prof. V. Jaddoe, v.jaddoe@erasmusmc.nl) with aims, analyses and funding; approval by Study Management Team + Erasmus MC Medical Ethical Committee, then DUA/DTA.
- notes: collaboration-only; no public download.

### Cam-CAN
- status: verified
- download: Apply through the Cam-CAN data portal (camcan-archive.mrc-cbu.cam.ac.uk) — supervisor must apply on behalf of students — then download from the project sftp with the issued credentials.
- notes: no OpenNeuro mirror exists; registration + terms, not raw-open.

### PNC
- status: verified
- download: dbGaP study phs000607 — eRA Commons PI submits a Data Access Request with institutional sign-off; reviewed by the NIH Joint Addiction, Aging and Mental Health DAC.
- notes: controlled-access; imaging + genotype + phenotype released together.

### CHCP (Chinese HCP)
- status: corrected
- download: Science Data Bank package, DOI 10.11922/sciencedb.01374 (`scidb.cn/en/detail?dataSetId=f512d085f3d3452a9b14689e9997ca94`); accept the CHCP Data Use Agreement to download — raw 1.85 TB and HCP-minimal-preprocessed 6.90 TB (734 files, 8.74 TB total).
- notes: 366 Chinese Han adults, 3T Siemens Prisma only — no 7T pilot; preprocessed beyond the shared set is case-by-case by e-mail (chcp_resource@163.com).

### AOMIC (Amsterdam Open MRI)
- status: verified
- download: OpenNeuro — PIOP1 ds002785, PIOP2 ds002790, ID1000 ds003097; bulk via `aws s3 sync --no-sign-request s3://openneuro.org/ds002790 ...`.
- notes: 928 + 216 + 226 subjects; raw + fMRIPrep derivatives + NeuroVault group maps.

### CoRR
- status: verified
- download: fcon_1000.projects.nitrc.org/indi/CoRR/html/download.html — free NITRC login + INDI/FCP registration (permission error otherwise); also mirrored on COINS.
- notes: 1,629 subjects / 5,093 sessions across 33 datasets; CC BY-NC.

### 1000 FCP Classic
- status: verified
- download: NITRC "1000 Functional Connectomes Project" project page — register NITRC account and request FCP permission, then download NIfTI/DICOM per site.
- notes: 1,355 subjects from 33 sites (35 samples).

### ABIDE I & II
- status: verified
- download: fcon_1000.projects.nitrc.org/indi/abide/ — free NITRC account + INDI registration (auto-approved for ABIDE); preprocessed PCP derivatives on the public bucket `s3://fcp-indi/data/Projects/ABIDE_Initiative/Outputs/lle/`.
- notes:

### ADHD-200
- status: verified
- download: NITRC ADHD-200 / Neuro Bureau pages — free NITRC registration, no DUA; preprocessed derivatives on a public S3 bucket (preprocessed-connectomes-project.org/adhd200/download.html).
- notes: 973 subjects (8 sites); doc's "800-1,000" fine.

### GSP (Brain Genomics Superstruct)
- status: corrected
- download: Harvard Dataverse — accept the "Brain Genomics Superstruct Project Open Access Data Use Terms", then download the 10 imaging tars + `GSP_list_140630.csv`. More sensitive phenotypes are separately held on LONI IDA under restricted terms.
- notes: the main 1,570-subject imaging release is open-with-terms, not "restricted (Harvard)".

### NKI/Rockland (Original)
- status: verified
- download: NITRC 1000 FCP/INDI registration (pilot/Phase I release) at fcon_1000.projects.nitrc.org/indi/; enhanced release additionally anonymous on `s3://fcp-indi/data/Projects/RocklandSample/RawDataBIDSLatest`.
- notes: pilot ~207 subjects; CC BY-NC.

### CoRR Chinese Sites
- status: verified
- download: CoRR member datasets (BNU/C-BIRD, HNU, IPCAS 1-8, SWU 1-4, JHNU, XHCUMS) distributed like all CoRR data — NITRC login + INDI registration; per-site DOIs under `10.15387/fcp_indi.corr.*`.
- notes: registration-gated, not INDI-browsable without joining the group.

### CoRR European Sites
- status: verified
- download: Same CoRR route (NITRC + INDI registration, or COINS): LMU Munich, MPG Leipzig, UM Montreal are confirmed CoRR members.
- notes: "BMB Berlin" was not found in the CoRR site list; verify before citing.

### Beijing Enhanced
- status: verified
- download: fcon_1000.projects.nitrc.org/indi/retro/BeijingEnhanced.html — free NITRC account + INDI registration, then download.
- notes: 180 subjects, IQ for n=55; CC BY-NC.

### Beijing EOEC
- status: verified
- download: fcon_1000.projects.nitrc.org/indi/retro/BeijingEOEC.html — free NITRC account + INDI registration.
- notes: 48 subjects, 3×6-min runs with EO/EC counterbalanced; CC BY-NC.

### SRPBS / Brain/MINDS
- status: corrected
- download: ATR DecNef Project Brain Data Repository — bicr-resource.atr.jp/srpbsopen (and .../srpbs1600): complete and sign the Application Form for Data Usage; account credentials e-mailed after approval. Connectivity matrices also on Synapse.
- notes: 1,627 participants from 12 sites, 1,410 released; this is the DecNef/SRPBS repository, not a Brain/MINDS portal.

### fBIRN
- status: unverifiable
- download: No direct download exists. FBIRN schizophrenia/control data are federated through SchizConnect (schizconnect.org) and the BIRN HID; the NITRC "SchizConnect" project shows "No File Packages".
- notes: "Mixed" access is generous — expect mediation requests, not a download link.

### PING (Pediatric Imaging, Neurocognition, Genetics)
- status: corrected
- download: pingstudy.ucsd.edu is dead; PING data have moved to the NIMH Data Archive — NDA account + Data Use Certification (nda.nih.gov), help via NDA Help Desk.
- notes: 1,493 children, 10 sites; old portal accounts must re-apply at NDA.

### SALD (Southwest University Adult Lifespan)
- status: verified
- download: fcon_1000.projects.nitrc.org/indi/retro/sald.html — anonymous AWS S3 `s3://fcp-indi/data/Projects/INDI/SALD` (RawData_BIDS / RawData_tar).
- notes: 494 subjects, 19-80 y.

### Cimbi Database
- status: verified
- download: Application form on the NRU site (nru.dk/cimbidb, "The Cimbi Database and Biobank"); request reviewed case-by-case, contacts P.S. Jensen (database) / A. Nasser (biobank).
- notes: ~2,000 participants; PET + MRI + genetics.

### PTBP (Pediatric Template of Brain Perfusion)
- status: corrected
- download: figshare, DOI 10.6084/m9.figshare.1190933 (v35) — direct download, no account.
- notes: 120 children aged 7-18 in the data descriptor, not 210; later users downloaded 174 datasets from the same record.

### BRAINS (Brain Images of Normal Subjects)
- status: unverifiable
- download: The official portal www.brainsimagebank.ac.uk no longer responds (TLS handshake failure / empty reply). The archival record is Edinburgh DataShare hdl.handle.net/10283/720, which hosts documentation/supplementary material only.
- notes: no working bulk-download route found; 763 subjects in the initial collection.

### Age-ility
- status: verified
- download: NITRC project "age-ility" (nitrc.org/projects/age-ility) — free NITRC account, direct file downloads; CC BY-NC-SA.
- notes: hosted on NITRC, not OpenNeuro; 136 subjects scanned, 131 released (15-35 y) with MRI + 64-ch EEG.

### Kirby 21
- status: verified
- download: NITRC "Multi-Modal MRI Reproducibility Resource" (nitrc.org/projects/multimodal) — free account, `Kirby21-999.tar.gz` and per-session files; convenience downloaders in the CRAN packages `kirby21.base`, `kirby21.t1`, `kirby21.flair`, `kirby21.asl`, `kirby21.dti`, `kirby21.fmri`.
- notes: 21 subjects × 2 sessions; no NeuroData AWS bucket involvement.

### NACC (National Alzheimer's Coordinating Center)
- status: verified
- download: naccdata.org/requesting-data/nacc-data — submit the online data request (free, worldwide, acknowledged within 3 business days); genomic data separately via NIAGADS.
- notes: free but requester-account + project description.

### OMEGA (Open MEG Archive)
- status: corrected
- download: OMEGA registration form at mcgill.ca/bic/omega-registration — full name, institutional e-mail (no Gmail/Yahoo/iCloud), DUA acceptance and a one-paragraph project summary; scientific-committee review, then credentials for the BIC Nextcloud download.
- notes: controlled access, not open download; current release 3.1.1 (2025-07-17) covers 600+ participants with MRI co-registration.

### B-SNIP (Bipolar-Schizophrenia Network)
- status: corrected
- download: NIMH Data Archive collection 2274 "Bipolar & Schizophrenia Consortium for Parsing Intermediate Phenotypes (B-SNIP 1)", DOI 10.15154/tnzs-a323, 2,440 subjects shared — NDA account + DUC. The NiDB public instance (olinnidb.org) that once served B-SNIP1 now fails with an expired TLS certificate.
- notes: not open; NDA permission group required.

### MID (Monetary Incentive Delay)
- status: unverifiable
- download: Only documented host is the NiDB public instance (olinnidb.org), per Book et al. 2015 (PMC4608854); that host is unreachable (expired certificate, 301→TLS failure). No NITRC, OpenNeuro or NDA mirror for the NiDB MID collection was found.
- notes: NiDB table lists MID as consortium-only at the time; doc's "Open (NiDB)" is unsupported today.
