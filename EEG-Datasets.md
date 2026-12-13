# Brain MoE-PINN: Comprehensive EEG/ECoG/fMRI Dataset Reference

> **Revised: 2026-12-08** — Added 6 high-value open scalp EEG datasets (I-CARE, HarMNqEEG, DOD-H/O, ISRUC-Sleep, FACED, CAUEEG, OpenNeuro Clinical ds004504/ds003490, MODMA) and **Section F** (Pretrain Pool vs. Frozen Held-out Evaluation Suite, Data Governance Rules, and Channel-Count Buckets `B0–B3` for `EEGNeoBERT` / `LUNAEGNeoBERT`).
>
> Requirement: ≥19 native channels, ≥200 Hz for primary pretraining (do **not** spatially interpolate `<19ch` datasets to 19ch; feed native channels or defer to Stage-2 sparse-channel adaptation — see Section F).

---

## A. EEG Datasets (Scalp)

### A.1 Task-Independent Pretraining (Large-Scale)

| # | Dataset | Subjects | Channels | Rate | Duration | Access | Tokens (est) | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **HBN** (Healthy Brain Networks) | **>3,000 released** | 128 (EGI) | 500 Hz | ~1h/subj | Open (HBN direct share) | ~7M | NIPS 2025 EEG Foundation Challenge |
| 2 | **ABCD Study EEG** | **11,875** | 64 (BrainProducts) | 500 Hz | ~75min × 3+ timepoints | Open (DUC) | **~54M** | Adolescents 9-10, 21 US sites, diverse demographics |
| 3 | **TDBrain** | 1,274 | 33 | 500 Hz | ~1h/subj | Open (reg) | ~4M | Clinical: ADHD, depression, etc. |
| 4 | **TUH EEG Corpus v2.0.2** | **26,846 recordings** | 16-36 | 250-512 Hz | ~30,000h | Open (acad) | **~108M** | **Largest open clinical EEG**. 2002–2017; the "60K+" figure is the aggregate ongoing NEDC corpus, not v2.0.2 |
| 5 | **MIPDB** (Multimodal) | ~300 | 128 | 500 Hz | ~1h/subj | Open (CMI/INDI-NITRC) | ~1M | |
| 6 | **Cuban Human Brain Mapping** | 282 | 64-120 | 200 Hz | ~1h/subj | Open (Synapse) | ~0.7M | |
| 7 | **Latin American Brain Health** | 780 | 64 | varies | ~1h/subj | Open (Synapse) | ~0.7M | 530 patients + 250 HC overall; EEG-bearing subset smaller |
| 8 | **LEMON** (Leipzig) | 228 | 62 | 500 Hz | ~0.5h/subj | Open | ~0.7M | Emotion + resting |
| 9 | **Resting-State across Lifespan** | 608 | 64 | 500 Hz | ~0.5h/subj | Open (OpenNeuro) | ~1.1M | ds005385 |
| 10 | **NMT Scalp EEG (India)** | **2,417 recordings (~625h)** | 19-21 (Nihon Kohden) | 200-500 Hz | ~0.26h/rec | Open (Zenodo) | **~18M** | **South Asian gap** — first major Indian clinical EEG |
| 11 | **VitalDB (Korea)** | **6,388 cases (EEG/BIS in 5,867)** | 2-4 (BIS, frontal) | 100-500 Hz | ~3h/subj | Open (vitaldb.net) | ~15M (19ch interp) | **Korean + anesthesia** gap |
| 12 | **RAMSES ICU cEEG** | 77 | 19-21 | 200-500 Hz | ~65h/subj | Claimed open — unverified | ~18M | ICU continuous monitoring; not found on PhysioNet/Zenodo/OpenNeuro/Synapse |
| 13 | **NDA EEG Aggregates** | ~5,000+ | 19-128 | 250-1000 Hz | ~5,000h total | DUC | ~18M | Multiple NIMH-funded studies |
| 14 | **SzCORE Benchmark** | ~100+ | 19-23 | 256-512 Hz | ~500h | Open (GitHub) | ~1.8M | **Validation harness over public seizure corpora — not a standalone dataset** |
| 15 | **I-CARE** (PhysioNet 2023) | 607 | 18 bipolar | 100 Hz | ~32,712h (v1.0 train) | Open (PhysioNet, CC BY-NC-SA) | **~200M** | ICU cardiac-arrest continuous EEG (cEEG); multi-hospital; **non-commercial license** |
| 16 | **HarMNqEEG** | **~1,564** | 19 | 200-500 Hz | ~0.25-0.5h/subj | Open | ~1.5M | 14 international sites (Latin America/Asia/Europe); cross-site normative resting EEG — **cross-spectral tensors only, no raw waveforms** |
| 17 | **Vianney2026 (India+Tanzania field EEG, ds007358)** | **2,000 / 6,000 recordings** | 44-74 (mostly 62, 128ch EGI-field) | 128/256 Hz | 276h total | Open (CC0) | ~4M | **Resting EO/EC + photic in low-resource field settings**; subset of 7,933-participant program (eNeuro 2025); largest low-income-population EEG corpus, fills South Asia/East Africa gap |

### A.2 Sleep EEG

| # | Dataset | Subjects | Channels | Rate | Duration | Access | Tokens (est) | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **ANPHY-Sleep** | 29 | 83 (hdEEG) | 1000 Hz | ~8h/subj | Open (OSF) | ~0.4M | High-density EEG + full PSG |
| 2 | **DREAM** (Dream EEG) | 505 | varies | varies | varies | Open (CC BY 4.0) | ~0.2M | 20 contributing studies, 2,643 awakenings; supersedes the former "DREAM (Monash)" row |
| 3 | **SHHS** (Sleep Heart Health) | **6,441** | 12–16 (full PSG) | 125–256 Hz | ~8h/subj | NSSRR application | **~184M** | **Largest single sleep cohort**. Population-based; multi-site |
| 4 | **MrOS Sleep** | **3,040** | 18-20 (full PSG) | 200-256 Hz | ~8h/subj | NSSRR application | **~87M** | **Older men (67+)** — high-channel PSG |
| 5 | **Wisconsin Sleep Cohort** | **1,500+** | 16-20 (full PSG) | 200-256 Hz | ~8h/subj × multi-visit | NSSRR application | **~86M** | **Longitudinal** — multiple visits per subject |
| 6 | **Cleveland Family Sleep** | **700+** | 16-20 (full PSG) | 200-256 Hz | ~8h/subj | NSSRR application | **~20M** | **Family-based, African-American** inclusion |
| 7 | **SOF Sleep** (older women) | 460+ | 16-20 | 200-256 Hz | ~8h/subj | NSSRR application | ~13M | Complements MrOS |
| 8 | **CHAT** (Childhood Adenotonsillectomy) | **464 randomized (1,447 screening PSGs)** | 12–16 (full PSG) | 200–256 Hz | ~8h/subj | NSSRR application | ~29M | **Large pediatric sleep EEG**. Ages 5–9 |
| 9 | **BIDSleep** (wearable + EEG) | 47 | 0 EEG waveforms | 250 Hz | ~8h/night × 253 nights | Open (PhysioNet 2026) | — | **No EEG waveforms — Apple Watch accel/HR + Dreem-derived labels only; excluded from EEG pretraining** |
| 10 | **DOD-H / DOD-O** (Dreem Open Datasets) | 80 | 8-12 (PSG) | 250 Hz | ~8h/subj | Open | ~2.3M | Healthy (25) + OSA (55) full-night PSG; multi-scorer consensus labels |
| 11 | **ISRUC-Sleep** | 100+ | 6-16 (PSG) | 200 Hz | ~8h/subj | Open | ~3.0M | Subgroup I/II/III clinical PSG; **designated Held-out Eval** (see Section F) |

### A.3 Motor-Imagery

| # | Dataset | Subjects | Channels | Rate | LaBram/NeuroLM Pretrained | Notes |
|---|---|---|---|---|---|---|
| 1 | **Grasp-and-Lift / WAY-EEG-GAL** | 12 | 32 | 500 Hz | ✅ | Same corpus (Kaggle challenge = WAY-EEG-GAL); 3,936 trials, varying weight/friction; figshare version adds EMG/kinetics |
| 2 | **Mental-Imagery Dataset** (=Kaya2018) | 13 | 19 | 200 Hz | — | 4 paradigms; classic-MI subset = MOABB `Kaya2018` |
| 3 | **High-Gamma Dataset** | 14 | 128 | 500 Hz | — | 4 motor classes |
| 4 | **Left/Right Hand MI** (=Cho2017) | 52 | 64 | 512 Hz | — | GigaDB; also MOABB `Cho2017` |
| 5 | **Motor Movement/Imagery** | 109 | 64 | 160 Hz | ✅ | PhysioNet eegmmidb |
| 6 | **BCI Competition IV-1** | 7 | 59 | 1000 Hz | ✅ | 2 classes + idle |
| 7 | **Cross-Environment MI (ds007221)** | 84 | 64-69 | 1000 Hz | — | MI across multiple environments/sessions, 1,265 recordings, 135h |

### A.4 Emotion Recognition

| # | Dataset | Subjects | Channels | Rate | LaBram/NeuroLM Pretrained | Notes |
|---|---|---|---|---|---|---|
| 1 | **DEAP** | 32 | 32 | 512 Hz | — | Music-video, arousal/valence |
| 2 | **SEED** | 15 | 62 | 200 Hz | ✅ | 3 emotion classes |
| 3 | **SEED-IV** | 15 | 62 | 1000 Hz | ✅ | 4 emotion classes, 3 sessions |
| 4 | **SEED-FRA / SEED-GER** | 8 FR + 8 DE | 62 | 1000 Hz | ✅ | Cross-cultural |
| 5 | **SEED-V** (5-class) | 16 | 62 | 200/1000 Hz | — | 5 emotion classes via film clips |
| 6 | **SEED-VIG** (vigilance) | 23 | 17 | 200 Hz | — | Driver vigilance, simulated driving |
| 7 | **MPED** (Multi-modal) | 23 | 62 | 1000 Hz | — | 7 emotion categories + ECG/EMG/GSR |
| 8 | **EmoEEG-MC** | 60 | 64 | 500 Hz | — | OpenNeuro ds005540 |
| 9 | **DENS** | 40 | 128 | 512 Hz | — | OpenNeuro ds003751 |
| 10 | **FACED** (Tsinghua) | **123** | 32 | 250-1,000 Hz | — | Open (Synapse/Tsinghua); 9 fine-grained emotions (8× subject count of SEED); **designated Held-out Eval** |

### A.5 Event-Related Potentials (ERPs)

| # | Dataset | Subjects | Channels | Rate | LaBram/NeuroLM Pretrained | Notes |
|---|---|---|---|---|---|---|
| 1 | **BCI-NER Challenge** | 26 | 56 | 512 Hz | ✅ | P300 Speller ErrP |
| 2 | **Target vs Non-Target** (bi2014b) | 38 | 32 | 512 Hz | ✅ | P300 BCI, multiplayer |
| 3 | **Target vs Non-Target** (bi2015a) | 50 | 32 | 512 Hz | ✅ | P300 BCI, 3 sessions |
| 4 | **Target vs Non-Target** (bi2015b) | 44 | 32 | 512 Hz | ✅ | P300 BCI, 2-player |
| 5 | **ERP Core** | 40 | 30 (some 32/64) | 500 Hz | — | 6-7 paradigms (N170, N400, etc.) |
| 6 | **Nencki-Symfonia** | 42 | 127-128 | 500 Hz | — | MSIT+ + oddball + SRT + resting |
| 7 | **Impedance Data** | 12 | 64 | 512 Hz | — | P300 with varying impedance; ⚠️ provenance is a personal Drive link — do not rely on it |
| 8 | **PURSUE ERP series** (ds007096 N170 / ds007137 N2pc / ds007139 LRP-ERN / ds007052 N400 / ds007056 P300 / ds007069 MMN) | **281-294 per paradigm (~400 unique across the six)** | 32 | 500 Hz | — | ERP-CORE 6 paradigms at scale (U Richmond/Claremont/Hampshire); 300h total; ⚠️ shared participant pool — count ~400 unique subjects, not 1,740 |

### A.6 Cognitive Tasks

| # | Dataset | Subjects | Channels | Rate | Notes |
|---|---|---|---|---|---|
| 1 | **Face vs House** | 7 | 64 | 1000 Hz | ⚠️ subdural **ECoG** grids (Miller 2016) — miscatalogued here, not scalp EEG; 300 trials |
| 2 | **SADT** (Driving) | 27 | 32 | 500 Hz | Sustained attention, VR |

### A.7 Resting State

| # | Dataset | Subjects | Channels | Rate | LaBram/NeuroLM Pretrained | Notes |
|---|---|---|---|---|---|---|
| 1 | **TxState Resting** | 22 | 72 | 500 Hz | — | 8 min: eyes open/closed |
| 2 | **SPIS Resting State** | 10 | 64 | 512 Hz | ✅ | Pre-SART resting |
| 3 | **Resting State EEG** (=TxState Resting) | 22 | 72 | 512 Hz | ✅ | dataverse.tdl.org; ⚠️ same corpus as row 1 — count once |
| 4 | **BIDS EEG Meditation** | 24 | 64 | 512 Hz | — | Zenodo |
| 5 | **Lifespan Resting** (ds005385) | 608 | 64 | 500 Hz | — | Dortmund Vital Study; 208-subj 5-y follow-up; ⚠️ same corpus as §A.1 "Resting-State across Lifespan" — count once |
| 6 | **Iowa PD/DBS resting** (ds008768 + ds008875) | 312 + 252 | 63-64 | 500 Hz | — | Same U Iowa group (Narayanan/Uc), overlapping cohort likely but IDs not crosswalked — treat as overlap, dedupe by age/sex/group. ⚠️ **ds008768 (longitudinal, richer phenotypes) under author hold since 2026-10-02 — do not use until re-released**; ds008875 single-session, usable |
| 7 | **COVID-19 survivors EEG** (ds009198) | 173 | 64 | 500 Hz | — | Cuban cohort; ⚠️ ds008082/ds007823 are duplicate accessions — count once |

### A.8 Language / EEG-to-Text

| # | Dataset | Subjects | Channels | Rate | Notes |
|---|---|---|---|---|---|
| 1 | **Le Petit Prince HK** | 52 | 64 | 500 Hz | Naturalistic fMRI + EEG, Cantonese |
| 2 | **ZuCo** | 12 | 128 | 500 Hz | Eye-tracking + EEG, 21K words |
| 3 | **ChineseEEG** | 10 | 128 | 1000 Hz | Semantic alignment, ds004952; ScienceDB mirror |
| 4 | **ChineseEEG-2** | 12 | 128 | 250-1000 Hz | Reading aloud (250 Hz) + passive listening (1000 Hz) |
| 5 | **Chisco Dataset** | 5 | 64 | 512 Hz | ds005170; >20k imagined-speech sentences |
| 6 | **Kara-One** | 14 | 64 | 1000 Hz | Imagined + vocalized speech |
| 7 | **Inner Speech** | ~10 | 64 | 500 Hz | ds003626 |
| 8 | **ChineseInnerSpeech (ds008809)** | 20 | 63 | 1000 Hz | Audio+visual imagined speech sessions |

### A.9 Visual Stimulus

| # | Dataset | Subjects | Channels | Rate | Notes |
|---|---|---|---|---|---|
| 1a | **THINGS-EEG2** | 10 | 64 | 1000 Hz | OSF `3jk45`; 16,740 images, rapid serial presentation |
| 1b | **THINGS-EEG (OpenNeuro ds003825)** | **50** | **63** | 1,000 Hz | RSVP of 22,248 images / 1,854 concepts; OpenNeuro; dense visual object representation. Same subjects as THINGS-fMRI |
| 1 | **SEED-DV** | 15 | 62 | 200 Hz | Emotion video watching (SEED series) |
| 2 | **MNIST Brain Digits** | 1 | 4-14 | varies | Single subject, need interpolation |
| 3 | **EEG-ImageNet** | 6 | 128 | 1000 Hz | Image classification; Kaggle community mirror |
| 4 | **MAMEM SSVEP** | 11 | 256 (MAMEM1/2) / 14 (MAMEM3) | 250/128 Hz | = MOABB `MAMEM1/2/3` (§A.13) — count once; PhysioNet |
| 5 | **FOODEEG (ds007012)** | 117 | 64 | 500 Hz | Food image viewing + behavior |

### A.10 Auditory Stimulus

| # | Dataset | Subjects | Channels | Rate | Notes |
|---|---|---|---|---|---|
| 1 | **OpenMIIR** | 10 | 64 | 512 Hz | Music imagery, 12 pieces |
| 2 | **NMED-T / NMED-H** | 20 + 48 | 125 | 500 Hz | Stanford Digital Repository (open); music listening; **"NMED-RP" does not exist** |
| 3 | **Auditory EEG** | 20 | varies | 512 Hz | PhysioNet auditory-evoked biometric; 240+ recordings, in-ear & bone-conduction |
| 4 | **MUSIN-G** | 20 | 64 | 512 Hz | Music listening, ds003774 |
| 5 | **Affective Music** | ~20 | 64 | 512 Hz | ds002721 |
| 6 | **3M-CPSEED (ds006465)** | 20 | 32 | 500 Hz | Chinese pinyin overt/silent/imagined speech, multi-session |

### A.11 Clinical EEG

| # | Dataset | Subjects | Channels | Rate | LaBram/NeuroLM Pretrained | Notes |
|---|---|---|---|---|---|---|
| 1 | **TUH EEG** | **26,846 recordings (v2.0.2)** | 16-36 | 250-512 Hz | ✅ | **Largest open clinical EEG corpus**; see §A.1 for detail |
| 2 | **Siena Scalp EEG** | 14 | 32 | 512 Hz | ✅ | PhysioNet |
| 3 | **CHB-MIT** | 22 | 23 | 256 Hz | — | Pediatric seizures |
| 4 | **Cognitive Decline (INSPECDS)** | 325 | 64 | 200 Hz | — | Mendeley `wttpypkctg`; derived/supporting data, not raw EEG |
| 5 | **Parkinson's Disease** | 31 | 64 | 500 Hz | — | ds002778; PD + HC total |
| 6 | **Alzheimer's / FTD** | 88 | 64 | 500 Hz | — | ds006036; intermittent photic stimulation (not resting); companion resting set ds004504 |
| 7 | **UCI EEG Alcoholism** | 122 | 64 | 256 Hz | — | Alcoholic vs control |
| 8 | **Chinese Hospital Archives** | ~10,000+ est. | 19-21 | 200-500 Hz | — | **Not public** — largest potential upside if access negotiated |
| 9 | **VA/TBI EEG** | ~500+ est. | 19-21 | 200-512 Hz | — | **Not public** — military/TBI/PTSD |
| 10 | **CAUEEG** (Chung-Ang Univ., Korea) | **1,388** | 19 | 200 Hz | — | Ethics-approval form required (not open download); Normal / MCI / Dementia clinical labels; fills East Asian clinical gap |
| 11 | **OpenNeuro Clinical** (ds004504 & ds003490) | ~138 | 19-64 | 500 Hz | — | Open (OpenNeuro); ds004504 AD/FTD/CN (88 subj, 19ch) + ds003490 PD oddball (50 subj, 64ch) |
| 12 | **MODMA** (Lanzhou Univ., China) | 55 | 128 (HydroCel) + 3ch | 250 Hz | — | Open (reg); MDD patients + healthy controls; resting + dot-probe |
| 13 | **Juvenile offenders EEG (ds006923)** | 140 | 128 | 128 Hz | — | Clinical/forensic population |
| 14 | **PD mortality EEG (ds007020)** | 94 | 63-64 | 500 Hz | — | Longitudinal PD mortality outcome |
| 15 | **CLN3 disease + NIH controls (ds008896)** | 95 | — | — | — | Rare disease (Batten) EEG |
| 16 | **Laser-pain EEG (ds005280 + siblings)** | 223 + ~400 | 64 | 1000 Hz | — | Laser pain intensity ratings; same-batch accessions ds005284-93 multi-device; ⚠️ cryptic naming, verify provenance |
| 17 | **PD resting+walking (ds007526)** | 144 | 65 | 250 Hz | — | Mobile gait EEG |
| 18 | **ValidPain2 (ds008115)** | 180 | — | — | — | Pain index validation, intraoperative |

### A.12 Low-Resolution EEG (<19 channels)

**Governance update (Section F)**: Do **not** spatially interpolate `<19ch` datasets into 19-channel inputs for primary pretraining (spherical spline interpolation fabricates rank-deficient spatial covariance and corrupts 3D RoPE / LUNA coordinate queries). Feed native channel counts directly via variable-channel masking/LUNA or defer these corpora to Stage-2 sparse-channel adaptation.

| # | Dataset | Subjects | Channels | Rate | Task | Duration/Subj | Access | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **MindBigData** | 1 (>1.2M trials) | 1–14 mixed | varies | Digit recognition | 2s/trial | Open | Single subject; need interpolation |
| 2 | **Bonn Seizure** | 5 healthy + 5 patients | 1 | 173.6 Hz | Inter-ictal vs ictal | ~23.6s/file | Open (mirrors) | Sets A/B healthy, C/D/E patients; 500 files; original Bonn page dead — use mirrors |
| 3 | **PhysioNet Sleep-EDF** | 197 | 2 (FPz-Cz, Pz-Oz) | 100 Hz | Sleep staging | ~20h | PhysioNet (open) | 2-channel polysomnography |
| 4 | **Sleep Cassette (EDF)** | 78 | 2 | 100 Hz | Sleep staging | ~8h | PhysioNet (open) | ⊂ Sleep-EDF Expanded (row above) — count once |
| 5 | **SHHS** (Sleep Heart Health) | 6,441 | 2–4 | 125 Hz | Sleep staging | ~8h | NSSRR (application) | Largest sleep EEG; epidemiological |
| 6 | **MESA Sleep** | 2,237 | 4 | 256 Hz | Sleep staging | ~8h | NSSRR (application) | Diverse population; actigraphy |
| 7 | **Helsinki Neonatal** | 79 | 19 | 256 Hz | Seizure detection | — | Open (Zenodo) | 39 seizure + 22 seizure-free expert-annotated |

> **Low-res token summary**: ~8,900 subjects after de-duplication (SHHS + MESA dominate). Per Section F governance, these feed Stage-2 sparse-channel adaptation **natively — never interpolated to 19ch**. Device-aggregate rows (Muse/NeuroSky/Emotiv/OpenBCI) removed 2026-12-13: no single such corpus exists; use named deposits instead.

### A.13 BCI Benchmark Datasets (MOABB)

The Mother of All BCI Benchmarks (MOABB) standardizes 60+ BCI datasets across motor imagery, P300, SSVEP, CVEP, and imagined speech. Below are the datasets **not already listed** in sections A.3–A.7 above, prioritized by size and paradigm diversity. (`Cho2017` and `Kaya2018` are catalogued in §A.3 and therefore omitted from the MI table.)

#### Motor Imagery (MOABB)

| # | Dataset | Subjects | Channels | Rate | Classes | Sessions | Trials | Access | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Stieger2021** | **62** | 60 | 1,000 Hz | 4 (L/R/hand/feet) | 7–11 | **~250,000** | Open (figshare) | MBSR intervention + BCI training. Largest single MI dataset |
| 2 | **Lee2019_MI** | **54** | 62 | 1,000 Hz | 2 (L/R hand) | 2 | ~11,000 | Open (GigaDB) | BrainAmp; simultaneous EMG |
| 3 | **Dreyer2023** (A+B+C) | **87** | 27 | 512 Hz | 2 (L/R hand) | 1 | ~20,880 | Open | Multi-center; 60/21/6 subjects |
| 4 | **Yang2025** | **62** | 59 | 1,000 Hz | 3 (L/R/feet) | 3 | ~39,600 | Open | 7.5s trials; 3 sessions |
| 5 | **Zuo2025** | **30** | 30 | 500 Hz | 2 (L/R hand) | 5 | ~15,000 | Open | 5-session longitudinal |
| 6 | **Ma2020** | **25** | 62 | 1,000 Hz | 2 (L/R hand) | **15** | ~15,000 | Open | 15-session longitudinal; within-subject learning |
| 7 | **Jeong2020** | **25** | 60 | 2,500 Hz | **11** (multi-limb) | 3 | ~41,250 | Open | 11-class MI; highest class diversity |
| 8 | **Forenzo2023** | **25** | 64 | 1,000 Hz | 2 (L/R hand) | 5 | ~1,875 | Open | 60s continuous; 5 sessions |
| 9 | **Chang2025** | **28** | 59 | 1,000 Hz | 3 (L/R/feet) | 4 | ~13,440 | Open | 4 sessions |
| 10 | **Gao2026** | **22** | 32 | 1,000 Hz | **10** | 2 | ~16,800 | Open | 10-class MI |
| 11 | **TrianaGuzman2024** | **32** | 17 | 250 Hz | 4 | 1 | ~7,680 | Open | 15s trials |
| 12 | **Zhou2020** | **20** | 26 | 500 Hz | 4 (L/R/hand/feet) | **7** | ~33,600 | Open | 7 sessions; 6 runs/session |
| 13 | **Rozado2015** | **30** | 32 | 512 Hz | 2 (L/R hand) | 1 | ~1,550 | Open | 6s trials |
| 14 | **Brandl2020** | **16** | 63 | 1,000 Hz | 2 (L/R hand) | 1 | ~8,064 | Open | 7 runs |
| 15 | **Wairagkar2018** | **14** | 19 | 1,024 Hz | 3 (L/R/idle) | 1 | ~1,665 | Open | 19ch; 6s trials |
| 16 | **GrosseWentrup2009** | **10** | 128 | 500 Hz | 2 | 1 | ~3,000 | Open | 128ch; 7s trials |
| 17 | **Ofner2017** | **15** | 61 | 512 Hz | **7** (hand classes) | 1 | ~12,600 | Open | 7-class hand motor; 10 runs |
| 18 | **Weibo2014** | **10** | 60 | 200 Hz | **7** | 1 | ~5,600 | Open | 7-class MI |
| 19 | **BNCI2014_001** | **9** | 22 | 250 Hz | 4 (L/R/feet/tongue) | 2 | ~5,184 | Open | BCI Comp IV dataset IIa; gold standard |
| 20 | **BNCI2015_001** | **12** | 13 | 512 Hz | 2 (L/R hand) | 3 | ~14,400 | Open | 3 sessions |
| 21 | **BNCI2014_004** | **9** | 3 | 250 Hz | 2 (L/R hand) | 5 | ~32,400 | Open | 3-ch; 360 trials/class/session |
| 22 | **Shin2017A** | **29** | 30 | 200 Hz | 2 (L/R hand) | 3 | ~5,220 | Open | 3 sessions; 10s trials |
| 23 | **Shin2017B** | **29** | 30 | 200 Hz | 2 (L/R hand) | 3 | ~5,220 | Open | 3 sessions |
| 24 | **Liu2024** | **47** | 29 | 500 Hz | 2 (L/R hand) | 1 | ~2,000 | Open | 4s trials |
| 25 | **Kumar2024** | **18** | 22 | 512 Hz | 2 (L/R hand) | 6 | ~7,156 | Open | 6 sessions |
| 26 | **Yi2025** | **18** | 62 | 1,000 Hz | **8** | 1 | ~5,760 | Open | 8-class MI |
| 27 | **Liu2025** | **27** | 64 | 1,000 Hz | 2 (L/R hand) | 1 | ~2,160 | Open | 4 runs/session |
| 28 | **GuttmannFlury2025_MI** | **31** | 62 | 1,000 Hz | 2 (L/R hand) | 3 | ~2,520 | Open | 7.5s trials |
| 29 | **HefmiIch2025** | **37** | 32 | 256 Hz | 2 (L/R hand) | 3 | ~3,330 | Open | 27s trials |
| 30 | **AguileraRodriguez2025** | **15** | 24 | 500 Hz | 4 | 1 | ~1,800 | Open | 4s trials |
| 31 | **BNCI2020_001** | **45** | 11–64 | 256 Hz | 3 | 3 | ~7,200 | Open | 3-class; variable channels |
| 32 | **BNCI2024_001** | **20** | 60 | 500 Hz | **10** | 1 | varies | Open | ⚠️ handwritten-letter cognitive task (10 letters) — not motor imagery |
| 33 | **BNCI2025_001** | **20** | 60 | 500 Hz | **16** | 1 | varies | Open | 16-class |
| 34 | **Tavakolan2017** | **12** | 32 | 1,000 Hz | 3 (L/R/idle) | 4 | ~2,880 | Open | 4 sessions |
| 35 | **BCIComp2020UpperLimb** | **15** | 60 | 250 Hz | 3 (upper limb) | 3 | ~6,750 | Open | Upper limb (not hand); 3 sessions |

#### P300 / ERP (MOABB)

| # | Dataset | Subjects | Channels | Rate | Paradigm | Sessions | Access | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **Lee2019_ERP** | **54** | 62 | 1,000 Hz | P300 speller | 2 | Open | Same subjects as Lee2019_MI |
| 2 | **BNCI2015_009** | **21** | 60 | 1,000 Hz | P300 speller | 1 | Open | Large trial count |
| 3 | **Mainsah2025_Q** | **36** | 32 | 256 Hz | P300 | 3 | Open | Largest single P300 |
| 4 | **Mainsah2025_R** | **20** | 32 | 256 Hz | P300 | 2 | Open | 2 sessions |
| 5 | **GuttmannFlury2025_P300** | **31** | 66 | 1,000 Hz | P300 | 1–3 | Open | Multi-session |
| 6 | **Lee2021Mobile_ERP** | **24** | 32 | 500 Hz | Mobile P300 | 5 | Open | Mobile/walking context |
| 7 | **Zheng2020** | **14** | 62 | 1,000 Hz | P300 speller | 2 | Open | 168 targets/session |
| 8 | **EPFLP300** | **8** | 32 | **2,048 Hz** | P300 speller | 4 | Open | Very high sampling rate |
| 9 | **Sosulski2019** | **13** | 31 | 1,000 Hz | P300 matrix | 60 | Open | 7,500 NT / 1,500 T per session |
| 10 | **Cattan2019_VR** | **21** | 16 | 512 Hz | P300 in VR | 2 | Open | **VR environment** — unique paradigm |
| 11 | **BNCI2015_010** | **12** | 63 | 200 Hz | P300 | 1 | Open | Very large trial count |
| 12 | **BNCI2014_009** | **10** | 16 | 256 Hz | P300 speller | 3 | Open | 3 sessions |
| 13 | **BNCI2015_003** | **10** | 8 | 256 Hz | P300 | 1 | Open | 8-channel |
| 14 | **Kojima2024B** | **15** | 64 | 1,000 Hz | P300 | 1 | Open | 2,160 NT / 720 T |
| 15 | **Huebner2017/2018** | **13/12** | 31 | 1,000 Hz | P300 | 3 | Open | 3 sessions each |
| 16 | **Simoes2020** | **15** | 8 | 250 Hz | P300 | **7** | Open | 7 sessions; longitudinal |
| 17 | **Speier2017** | **10** | 32 | 256 Hz | P300 | 2 | Open | 2 sessions |
| 18 | **Chailloux2020** | **19** | 8 | 256 Hz | P300 | 3 | Open | 3 sessions |
| 19 | **RomaniBF2025ERP** | **22** | 8 | 250 Hz | P300 | 3 | Open | 3 sessions |
| 20 | **BNCI2016_002** | **15** | 69 | 200 Hz | Brake/EMG ERP | 1 | Open | Driving brake detection |
| 21 | **BNCI2020_002** | **18** | 31 | 250 Hz | P300 | 1 | Open | 16s trials |
| 22 | **BCIComp2020WalkingERP** | **15** | 46 | 100 Hz | Walking P300 | 1 | Open | **Walking context** — mobility BCI |
| 23 | **Mainsah2025_A–P,S1,S2** | 8–36 each | 16–32 | 256 Hz | Various P300 | 1–8 | Open | 18 sub-datasets; massive aggregate |
| 24 | **Lee2024_TV/DL/EL/BS/AC** | 10–30 | 25–31 | 500 Hz | P300 variants | 1 | Open | 5 variants; TV, dual-task, etc. |
| 25 | **Zhang2025** | **15** | 57 | 1,000 Hz | P300 | 4 | Open | 4 sessions |
| 26 | **Kaneshiro2015** | **10** | **124** | 62.5 Hz | 6-class RSVP | 1 | Open | 124ch; 51,840 trials |

#### SSVEP (MOABB)

| # | Dataset | Subjects | Channels | Rate | Classes | Sessions | Access | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **Liu2020BETA** | **70** | 64 | 250 Hz | **40** | 1 | Open | **Largest SSVEP dataset**. 40 frequencies/phases |
| 2 | **Liu2022EldBETA** | **100** | 64 | 1,000 Hz | 9 | **7** | Open | **Largest SSVEP subject count**. Elderly focus; 7 sessions |
| 3 | **Lee2019_SSVEP** | **54** | 62 | 1,000 Hz | 4 | 2 | Open | Same subjects as Lee2019_MI |
| 4 | **Kim2025BetaRange** | **40** | 33 | 1,024 Hz | **40** | **6** | Open | 40-class; beta frequency range; 6 sessions |
| 5 | **Dong2023** | **59** | 8 | 250 Hz | **40** | 1 | Open | 40-class; 8-channel wearable |
| 6 | **Wang2016** | **35** | 64 | 250 Hz | **40** | 1 | Open | 40-class; 6 trials/class |
| 7 | **Han2024Fatigue** | **24** | 64 | 1,000 Hz | **32** | 2 | Open | Fatigue study; 32-class |
| 8 | **GuttmannFlury2025_SSVEP** | **31** | 66 | 1,000 Hz | 4 | 1–3 | Open | Multi-session |
| 9 | **Lee2021Mobile_SSVEP** | **24** | 32 | 500 Hz | 3 | 4–5 | Open | Mobile context |
| 10 | **MAMEM1** | **11** | **256** | 250 Hz | 5 | 1 | Open | **256 channels** (EGI); SSVEP |
| 11 | **MAMEM2** | **11** | **256** | 250 Hz | 5 | 1 | Open | **256 channels** (EGI); SSVEP |
| 12 | **MAMEM3** | **11** | 14 | 128 Hz | 5 | 1 | Open | Dry electrodes; 14ch |
| 13 | **Nakanishi2015** | **10** | 8 | 256 Hz | **12** | 1 | Open | 12-class; 8ch |
| 14 | **Chen2017SingleFlicker** | **12** | 32 | 512/2,048 Hz | 4 | 2 | Open | Single flicker; 2 sessions |
| 15 | **Kalunga2016** | **12** | 8 | 256 Hz | 4 | 1 | Open | 8ch; 2s trials |
| 16 | **Wang2021Combined** | **8** | 32 | 1,000 Hz | 4 | 1 | Open | Combined stimuli |

#### CVEP / Code-Modulated VEP (MOABB)

| # | Dataset | Subjects | Channels | Rate | Classes | Sessions | Access | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **Thielen2021** | **30** | 8 | 512 Hz | **20** | 1 | Open | **Largest CVEP**. 20-class Gold codes; 8ch |
| 2 | **MartinezCagigal2023Pary** | **16** | 16 | 256 Hz | **16** | 5 | Open | p-ary m-sequence; 5 sessions |
| 3 | **MartinezCagigal2023Checker** | **16** | 16 | 256 Hz | **16** | 8 | Open | Checkerboard m-sequence; 8 sessions |
| 4 | **Thielen2015** | **12** | 64 | 2,048 Hz | **36** | 1 | Open | 36-class; 64ch; very high rate |
| 5 | **CastillosCVEP40/100** | **12** | 32 | 500 Hz | 4 | 1 | Open | m-sequence; 40Hz/100Hz |
| 6 | **CastillosBurstVEP40/100** | **12** | 32 | 500 Hz | 4 | 1 | Open | Burst-CVEP; novel stimulation |

#### Simultaneous EEG + fNIRS

| # | Dataset | Subjects | EEG Ch | fNIRS Ch | Rate | Task | Sessions | Access | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Shin2017A** | **29** | 30 | 36 | 200 Hz | Motor imagery | 3 | Open (TU Berlin) | **Simultaneous EEG+fNIRS** — cross-modal validation |
| 2 | **Shin2017B** | **29** | 30 | 36 | 200 Hz | Mental arithmetic | 3 | Open (TU Berlin) | **Simultaneous EEG+fNIRS** — cognitive load |

> Shin2017 is the largest open simultaneous EEG+fNIRS dataset. Both motor imagery and mental arithmetic conditions. fNIRS provides hemodynamic correlate at ~6–10s resolution. Useful for EEG→slow-signal bridge experiments (like EEG→fMRI but smaller scale).

#### Imagined Speech / Silent Communication (MOABB)

| # | Dataset | Subjects | Channels | Rate | Classes | Sessions | Access | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **Nieto2022** | **10** | **128** | 1,024 Hz | 4 directional words × 3 conditions | 3 | Open | **128ch**; 3 sessions; up/down/left/right in inner/pronounced/visualized modes |
| 2 | **Nguyen2017_V** | **8** | 64 | 256 Hz | 3 (vowels) | 1 | Open | Vowel imagination |
| 3 | **Nguyen2017_S** | **6** | 64 | 256 Hz | 3 (syllables) | 1 | Open | Syllable imagination |
| 4 | **Nguyen2017_L** | **6** | 64 | 256 Hz | 2 (words) | 1 | Open | Word imagination |
| 5 | **Nguyen2017_SL** | **6** | 64 | 256 Hz | 2 (syllable+word) | 1 | Open | Mixed |
| 6 | **Pressel2016** | **15** | 6 | 1,024 Hz | **11** | 1 | Open | 6ch; 11-class silent speech |

#### Mental Workload / Vigilance / Resting-State Task

| # | Dataset | Subjects | Channels | Rate | Task | Sessions | Access | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **Cattan2019_PHMD** | **12** | 16 | 512 Hz | Mental workload / vigilance | 1 | Open | 60s blocks; 2-class workload |
| 2 | **Hinss2021** | **15** | 62 | 250 Hz | 4 resting-state conditions | 1 | Open | Resting with different instructions |
| 3 | **Rodrigues2017** | **20** | 16 | 512 Hz | Eyes open/closed / task | 1 | Open | Resting + task blocks |

> **MOABB aggregate token estimate**: ~2,500+ subjects across all paradigms, ~5M+ trials. Many datasets are small (n<15) but the aggregate is substantial. **Key value**: standardized preprocessing, consistent trial structures, and paradigm diversity (MI/P300/SSVEP/CVEP/speech/workload) that complements our existing clinical/task-heavy catalog.

---

## A.14 MEG (Magnetoencephalography) Datasets

MEG measures magnetic fields from neural currents — same postsynaptic sources as EEG, but with **better spatial localization** and **no volume conduction distortion**. Because EEG and MEG share the same electromagnetic forward model (Maxwell equations), MEG→latent-space alignment is more principled than EEG→fMRI (no hemodynamic coupling required). However, MEG hardware costs limit data scale.

| # | Dataset | Subjects | Channels | Rate | Task | Access | Tokens (est) | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | **Cam-CAN MEG** | **~650 processed** | 306 (Elekta Neuromag) | 1,000 Hz | Resting + sensorimotor + auditory + visual | Application (free) | ~2.5M | Full lifespan 18–88. Largest open MEG dataset. Same subjects as Cam-CAN fMRI/structural |
| 2 | **HCP MEP (Young Adult)** | **~95** | 248 mag + 23 ref | 2,039 Hz | Resting (4 runs) + motor + WM + language + story/math | Open (ConnectomeDB) | ~0.5M | Gold-standard MEG. Same 95 subjects as HCP-YA 7T subset |
| 3 | **ds000117 (OpenNeuro)** | **16** | 306 (Elekta) | 1,100 Hz | Face perception (visual) | Open | ~0.05M | Classic multimodal: MEG + fMRI + EEG on same subjects |
| 4 | **MNE Sample** | **1** | 306 | ~600 Hz | Auditory (left/right tone) | Built into MNE-Python | — | Tutorial dataset; not for training |
| 5 | **OpenNeuro MEG aggregate** | **~1,779 subj entries** | Various | 1,000–2,000 Hz | Mixed (auditory, visual, language, resting) | Open | ~0.5M | 70 BIDS-MEG datasets (Dec 2026) |
| 6 | **LPP-MEG & LittlePrince French** (ds007523/007524/009126/009109) | 58+50+20+20 | 329-404 (MEG) | 1000 Hz | Story listening + reading | Open (CC0) | ~0.3M | Pallier lab language series; auditory+visual naturalistic; ⚠️ ds009126/ds009109 identical duplicates (same 20 subjects, same 179.5GB) — download one only |
| 7 | **Suicide-risk MEG (ds008894)** | 43 | — | — | Death-related attention bias | Open (CC0) | — | Rare clinical MEG |
| 8 | **Drug-resistant epilepsy MEG+MRI (ds008462)** | 38 | — | — | Resting | Open (CC0) | — | Clinical MEG |
| 9 | **MEG-SCANS (ds006468)** | 24 | 341-372 | 1000 Hz | Speech (stories/chirps/noisy) | Open (CC0) | ~0.1M | High-quality speech MEG |
| 10 | **OPM-FACE (ds005107)** | 21 | 65 OPM | 1000 Hz | Face processing | Open (CC0) | ~0.1M | **OPM-MEG** wearable system validation |
| 11 | **HAD-MEEG (ds007353)** | 32 | 409 MEG + 64 EEG | 1000/1200 Hz | Perception | Open (CC0) | ~0.1M | **Simultaneous MEG+EEG** — alignment validation |

> **MEG alignment physics**: EEG and MEG are generated by the same primary current sources (postsynaptic potentials in pyramidal cells). The forward operators differ (volume conduction vs. Biot-Savart), but the latent neural state z(t) generates both. A shared latent dynamics model with modality-specific forward/projector heads is the natural architecture. This avoids the HRF convolution ambiguity of EEG→fMRI alignment.
>
> **Total MEG subjects**: ~2,600 open. Modest vs. EEG/fMRI, but the physics alignment is cleaner.

---

## A.15 fNIRS (functional Near-Infrared Spectroscopy) Datasets

fNIRS measures oxy-/deoxy-hemoglobin concentration changes — a hemodynamic signal like fMRI but with **portable hardware** and **sparse spatial sampling** (typically 10–50 optodes). The temporal resolution is ~1–2 Hz (HRF-limited), and the spatial resolution is ~1–3 cm. fNIRS is theoretically alignable to the same latent space via the same HRF bridge as fMRI, but the extremely sparse spatial coverage and small dataset sizes make it a low-priority modality.

| # | Dataset | Subjects | Optodes | Rate | Task | Access | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **Shin2017A** | **29** | 36 | 12.5 Hz | Motor imagery | Open (TU Berlin) | **Simultaneous EEG+fNIRS** (also in §A.13) |
| 2 | **Shin2017B** | **29** | 36 | 12.5 Hz | Mental arithmetic | Open (TU Berlin) | **Simultaneous EEG+fNIRS** |
| 3 | **OpenFNIRS aggregate** | **~200** total | 8–52 | 6–10 Hz | Mixed (motor, resting, auditory, visual, clinical) | Open (openfnirs.org) | 16 entries; larger modern aggregate: OpenNeuro NIRS filter — 32 datasets, ~1,392 subject entries. Sparse spatial coverage |
| 4 | **Kernel TD-fNIRS Cognitive Aging (ds009191)** | **480** | whole-head TD-fNIRS | — | 14-task battery, 6 sessions | Open (CC0) | **Largest fNIRS corpus ever public**; verified source: Kernel Inc., bioRxiv 10.64898/2026.06.02.729404; paper cohort 302 of the 480 |
| 5 | **InterGenSynch (ds008192)** | 122 | — | — | Intergenerational hyperscanning drawing | Open (CC0) | Cross lab |
| 6 | **InclusionStudy (ds006377)** | 115 | 52 | ~10 Hz | Motor | Open (CC0) | |
| 7 | **Cambridge resting fNIRS (ds007714/007719)** | 64+65 | — | — | Resting | Open (CC0) | |
| 8 | **Whole-Head Cocktail Party (ds007738)** | 38 | — | — | Auditory attention | Open (CC0) | |
| 9 | **HD-DOT series (ds007816/007473/007463)** | 5-8 each | high-density DOT | — | Visual/audiovisual validation | Open (CC0) | Dense optical, near-tomographic |

> **fNIRS verdict** (updated 2026-12-13): The 2025–2026 wave changed the picture — **Kernel TD-fNIRS (ds009191, 480 subj) is now the largest public fNIRS corpus**, and OpenNeuro NIRS totals ~1,400+ subject entries plus ~1,230 new 2025-26 subjects. Spatial sparsity remains the core limitation, but volume is no longer the binding constraint for a small HRF-alignment auxiliary objective. **Recommended use**: (a) HRF-bridge validation (Shin2017 EEG+fNIRS ground truth), (b) Kernel TD-fNIRS as a lifespan-aging task-battery complement to fMRI ROI training, (c) portable BCI deployment downstream. Still low priority vs EEG/fMRI acquisition.

---

## B. ECoG / sEEG / iEEG Datasets

### B.1 DANDI Archives

| # | DANDI ID | Name | Subjects | Electrodes | Task | Tokens (est) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **000055** | AJILE12 | 12 | 100-256 ch ECoG | Multi-day motor + pose tracking | ~120M | 845 GB, NWB; 55-day continuous recording — no speech task |
| 2 | **000623** | iEEG+fMRI movie | 16 | ~100 ch sEEG | Movie watching | ~20M | iEEG + fMRI on same patients — **not simultaneous** (fMRI pre-surgical) |
| 3 | **000574** | Scalp+iEEG verbal WM | 9 | 19 scalp + ~80 sEEG | Verbal WM | ~15M | **Simultaneous** scalp+iEEG |
| 4 | **000465/000554** | PtNRGrids | 4 (rat) | ~1024 ch ultra-high-density | Various | ~60M | 129 GB; ⚠️ animal data |
| 5 | **000673** | Hippocampal WM PAC | **36** | sEEG depth + single units | Working memory | ~30M | Rutishauser lab, Nature 2024 |
| 6 | **000397** | Human Neuropixels | 3 | 384 ch Neuropixels | Sensory/motor | ~5M | Acute intraoperative; ⚠️ draft-only DANDI embargo |
| 7 | **000950** | FALCON H2 Handwriting | 1 | 192 ch (two 96ch arrays) | BCI handwriting | ~2M | BrainGate2, intracortical |
| 8 | **000954** | FALCON H1 Reach/Grasp | 1 | Utah array | 7-DoF reach+grasp | ~1M | ⚠️ Pittsburgh NCT01894802 (not BrainGate2); draft/invalid state |
| 9 | **001211** | Mouse iEEG+widefield | 9 (mouse) | — | Neurovascular IRF | — | **Not human** |
| 10 | **001543** | Mouse iEEG+widefield | 19 (mouse) | — | Neurovascular IRF | — | **Not human** |
| 11 | **001616** | SUMMER movie single-neuron | **29 (2,286 units)** | Human intracortical | 83-min movie | ~30M | Largest naturalistic human single-neuron dataset |

### B.2 OpenNeuro iEEG Datasets

| # | ID | Name | Subjects | Type | Task | Tokens (est) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **ds004752** | Scalp+iEEG Zurich | **15** | sEEG + scalp EEG | Verbal WM | ~15M | **DOUBLES cross-modal alignment data** |
| 2 | **ds005574** | Podcast ECoG | 9 | High-density ECoG | Natural language comprehension | ~20M | **Only naturalistic language ECoG** |
| 3 | **ds004194** | Visual ECoG | 14 | ECoG grids | Visual stimulation + pRF | ~25M | Multi-site (NYU + Utrecht) |
| 4 | **ds006519** | Romanian iEEG motor | 21 | sEEG | Cortical stimulation (motor) | ~7M | Bucharest — new geographic center |
| 5 | **ds005169** | Romanian iEEG visual | 20 | sEEG | Cortical stimulation (visual) | ~7M | ~17 overlap with ds006519 |
| 6 | **ds004703** | sEEG natural speech | 10 | sEEG depth | Passive speech listening | ~10M | |
| 7 | **ds005670** | Chinese sEEG resting | 2 | sEEG depth | Resting state | ~3M | First Chinese sEEG on OpenNeuro |
| 8 | **ds004944** | Intraop ECoG | 22 | ECoG strips | Motor during awake craniotomy | ~2M | BCI2000 |
| 9 | **ds004993** | WIRED ICM | 3 | sEEG | Workshop demo | ~3M | Pediatric (Dell Children's, Austin) |
| 10 | **ds006910** | Asano auditory-naming iEEG | **121** | sEEG/ECoG, MNI-305 coords | Auditory naming | ~130M | 384 recordings; effective-connectivity speech atlases (Kochi 2025) |
| 11 | **ds006914** | Asano picture-naming iEEG | **110** | sEEG/ECoG, MNI-305 coords | Picture naming | — | Same Detroit group |
| 12 | **ds007118/119/120** | iEEG NREM sleep HFA parts 1-3 | **103+65+65** | sEEG, 1000 Hz | NREM sleep | ~86M | Hatano/Asano; three complementary parts (~128h total) |
| 13 | **ds006254** | CCEP | 30 | sEEG | Cortico-cortical evoked potentials | — | |
| 14 | **ds005448** | STReEF | 13 | sEEG | High-frequency | — | 2048 Hz |
| 15 | **ds007095** | RNS epilepsy iBIDS | 8 | RNS 2ch×long | Ambulatory months | — | Responsive neurostimulation, 155h of 2ch |

### B.3 Other ECoG/sEEG Sources

| # | Source | Name | Subjects | Type | Access | Tokens (est) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **IEEG.org** | MNI, Grenoble, etc. | ~500+ aggregate | Mixed ECoG/sEEG | Open (portal) | ~1.5B | Major European+US repository; bulk use requires ieegpy streaming API |
| 2 | **CRCNS** | ieeg-1 / tes-1 / mc-1 | ~50+ | ECoG strip/grid | Open | ~100M | No Freiburg ECoG on CRCNS — actual sets are ieeg-1/tes-1/mc-1 |
| 3 | **GitHub** | iSEED (Chinese emotion) | >10 | sEEG | Request (junjie.wang@rmlab.cn) | ~5M | sEEG-based emotion |
| 4 | **GitHub** | SingleWordProductionDutch | ~10 | ECoG | Open | ~10M | Dutch language ECoG |
| 5 | **NEMAR** | CerebroVoice | 2 | sEEG | Open (via NEMAR) | ~5M | Bilingual sEEG speech (nm000241) |
| 6 | **Paper** | SMA iEEG Speech | 115 | sEEG | Derived .mat only (OSF 7vs4d) | ~25M | Raw access unclear; only derived features public |

---

## C. fMRI Datasets

### C.1 Major fMRI Repositories

| # | Dataset | Subjects | Sessions | Task | Access | Tokens (ROI-level) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **ABCD Study** | ~11,875 | 3+ timepoints | Resting + tasks | NDA DUC | ~5M | Adolescent, longitudinal |
| 2 | **HCP Young Adult** | ~1,200 (1,071 processed) | 4 scans each | Resting + 7 tasks | ConnectomeDB/BALSA + DUT | ~1M | Gold standard |
| 3 | **HCP Development** | ~650 | 2 scans each | Resting + tasks | NDA DUC (raw); derivatives CC BY-SA | ~0.5M | Ages 5-21 |
| 4 | **HCP Aging** | ~1,200 | 2 scans each | Resting + tasks | NDA / BALSA DUT | ~0.5M | Ages 36-100+ |
| 5 | **HBCD** (HEALthy Brain) | ~7,500 | planned ongoing | Resting + tasks | Application | ~3M | Pregnant women + infants |
| 6 | **eNKI Rockland** | ~1,000 | 1-2 scans | Resting | Open | ~0.5M | Enhanced Nathan Kline Institute |
| 7 | **NeuroSTORM pretraining** | 50,000+ | 28.65M frames | Resting + task | Model weights open | — | **Model release, not a dataset** — corpora (UKB + ABCD + HCP + …) individually gated |
| 8 | **PAN Precision Aging Network (ds007522)** | **1,143** | — | Resting + cognitive | Open (CC0) | ~1M | 626 GB; Barnes/Huentelman aging cohort |
| 9 | **SOOP stroke outcome (ds004889)** | **1,715** | — | Lesion + behavioral | Open (CC0) | ~1M | Rorden; largest open stroke imaging cohort |

### C.2 Clinical & Biomarker fMRI

| # | Dataset | Subjects | Sessions | Task | Access | Tokens (ROI-level) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **ADNI** | ~2,500+ | Longitudinal | Resting + task (ADNI-GO/3) + PET | LONI application | ~1M | Alzheimer's biomarker gold standard. 4,000+ publications |
| 2 | **PPMI** | 1,500+ (→4,000) | Longitudinal | fMRI + DATScan + EEG | Signed DUA (LONI IDA) | ~0.5M | Parkinson's largest biomarker study. LRRK2/GBA cohorts |
| 3 | **OASIS-3** | 1,378 | 2,842 MR sessions | rs-fMRI + Tau PET + ASL | Open (DUA) | ~1.5M | Aging + Alzheimer's. AV1451 Tau in 451 sessions |
| 4 | **OASIS-4** | 663 | — | MR + clinical + CSF | Open (DUA) | — | Memory disorders cohort. Ages 21–94 |
| 5 | **AIBL** | 3,045 | 10,494 person-years | fMRI + PET + structural | Restricted (collab) | ~1M | Australian aging/AD. 15+ year longitudinal |
| 6 | **NUSDAST** | 275 | — | fMRI + structural + GWAS | Open (NITRC) | ~0.1M | Schizophrenia. Manual segmentations + neurocognitive battery |
| 7 | **COBRE** | 147 | — | rs-fMRI + DTI + structural | Open (NITRC INDI, CC BY-NC) | ~0.1M | 72 schizophrenia + 75 controls, Mind Research Network; ⚠️ ds000030 is UCLA CNP — not COBRE |
| 8 | **REST-meta-MDD** | ~2,300+ | Multi-site | rs-fMRI | Open (signed DUA) | ~1M | Chinese consortium. Largest MDD rs-fMRI meta-analysis; **derived indices only — no raw BOLD** |
| 9 | **Brain-CODE** (Ontario Brain Institute) | **~5,000+** | Longitudinal | Multi-modal (clinical, imaging, molecular, genetics) | Restricted (application) | ~2M | Cross-disorder: neurodevelopmental, CP, epilepsy, depression, neurodegeneration, concussion |

### C.3 International / Multi-Site fMRI Collections

| # | Dataset | Subjects | Sessions | Task | Access | Tokens (ROI-level) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **IMAGEN** | ~2,000 | Longitudinal | Task fMRI (MID, Stop Signal, Face Go/NoGo) + genetics | Restricted (DSA) | ~1M | European adolescent brain study. Multi-site |
| 2 | **Cam-CAN** | ~2,000+ | — | Task + rs-fMRI + MEG | Application (free) | ~1.5M | Full adult lifespan 18–88. Uniform protocols |
| 3 | **PNC** | ~1,600 imaged | — | Task + rs-fMRI + DTI + genetics | dbGaP restricted | ~1M | Philadelphia. Ages 8–21. Diverse clinical presentations |
| 4 | **CHCP** (Chinese HCP) | 366 | — | rfMRI + tfMRI (3T only — no 7T) | Open (ScienceDB DUA) | ~0.5M | Chinese counterpart to HCP. Han adults |
| 5 | **AOMIC** (Amsterdam Open MRI) | ~1,000+ | — | T1w + rfMRI + tfMRI | Open | ~0.8M | Dutch multi-sample initiative |
| 6 | **CoRR** | 1,629 | 5,093 rs-fMRI | Resting-state + DTI + ASL | Open (NITRC) | ~2M | 33 datasets. Benchmark test-retest reliability |
| 7 | **1000 FCP Classic** | ~1,400+ | — | rs-fMRI + structural | Open (NITRC) | ~1.5M | First large-scale rs-fMRI sharing (Biswal 2010). 35+ sites |
| 8 | **ABIDE I & II** | ~2,100 total | — | rs-fMRI + structural (+ DWI II) | Open (NITRC) | ~2M | Largest autism neuroimaging dataset |
| 9 | **ADHD-200** | ~800–1,000 | — | rs-fMRI + structural | Open (NITRC) | ~0.8M | Large-scale ADHD. Used for prediction competitions |
| 10 | **GSP** (Brain Genomics Superstruct) | ~1,570 | — | rs-fMRI + DTI + behavior | Open (Harvard Dataverse terms) | ~1M | Harvard young adults. Protocol adapted by NKI/Rockland |
| 11 | **NKI/Rockland (Original)** | ~300+ | — | rs-fMRI + DTI + phenotyping | Open (CC BY-NC) | ~0.3M | Distinct from eNKI. Prospective with 2–8 week lag |
| 12 | **CoRR Chinese Sites** | 100s | — | rs-fMRI + DTI + structural | Open (INDI) | ~0.5M | BNU, HNU, IPCAS, SWU, JHNU, XHCUMS. Test-retest designs |
| 13 | **CoRR European Sites** | 100s | — | rs-fMRI + DTI + structural | Open (INDI) | ~0.3M | LMU Munich, MPG Leipzig, UM Montreal |
| 14 | **Beijing Enhanced** | 180 | — | rs-fMRI + DTI + MPRAGE | Open (CC BY-NC) | ~0.2M | IQ scores for subset (n=55). Do not combine with Beijing_Zang |
| 15 | **Beijing EOEC** | 48 | — | rs-fMRI (eyes open/closed) + DTI | Open (CC BY-NC) | ~0.05M | Unique EO/EC counterbalanced design |
| 16 | **SRPBS / Brain/MINDS** | 1,627 (1,410 released) | — | rs-fMRI + task + DTI | ATR DecNef application | ~1M | bicr-resource.atr.jp/srpbsopen; 12 sites |
| 17 | **PING** (Pediatric Imaging, Neurocognition, Genetics) | **1,493** | — | T1, T2, DTI, rs-fMRI | NDA DUC | ~2.5M | Developmental; ages 3–20. UC San Diego |
| 18 | **SALD** (Southwest University Adult Lifespan) | **494** | — | T1, rs-fMRI, task fMRI (subset) | Open | ~0.8M | **Chinese lifespan dataset**. Fills demographic gap |
| 19 | **Cimbi Database** | **~2,000** | — | Serotonin PET + MRI + genetics + neuropsych | Restricted (application) | ~1.5M | Copenhagen. Unique serotonin system focus. Biobank |
| 20 | **PTBP** (Pediatric Template of Brain Perfusion) | **120** | — | T1, dMRI, rs-fMRI, ASL | Open (figshare) | ~0.4M | Pediatric perfusion template |
| 21 | **Age-ility** | **131** | — | T1, dMRI, rs-fMRI, **EEG** | Open | ~0.3M | **Multi-modal with EEG**. Australia |
| 22 | **Kirby 21** | **21** | — | T1, DTI, FLAIR, ASL, VASO, rs-fMRI | Open | ~0.1M | **Test-retest** (multi-session). Reliability benchmark |
| 23 | **NACC** (National Alzheimer's Coordinating Center) | **~5,000+** | Longitudinal | T1, T2, DTI, FLAIR | Restricted | ~2M | Largest Alzheimer's longitudinal. Multi-site US |
| 24 | **OMEGA** (Open MEG Archive) | **600+** | — | MEG + anatomical MRI | Application + committee review | ~0.5M | **MEG + MRI**. Montreal. Growing archive |
| 25 | **B-SNIP** (Bipolar-Schizophrenia Network) | **2,440** | — | T1, T2, DTI, rs-fMRI, task fMRI | NDA collection 2274 (DUC) | ~1.5M | Bipolar + schizophrenia + controls. Intermediate phenotypes |
| 26 | **NEUROLINGUA multilingual (ds007111)** | 725 | — | Language comprehension | Open (CC0) | ~0.7M | Basque/Spanish multilingual naturalistic |
| 27 | **IDEAS II epilepsy diffusion (ds007401)** | 542 | — | DTI + connectome | Open (CC0) | ~0.5M | Epilepsy surgery connectomics |
| 28 | **QTIM diffusion (ds008685)** | 697 | — | DTI twin design | Open (CC0) | ~0.5M | |

### C.4 Naturalistic & Task fMRI

| # | Dataset | Subjects | Sessions | Task | Access | Tokens (ROI-level) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **Narratives** | **345** | — | Story listening (naturalistic) | Open (CC0) | ~0.5M | Sam Nastase et al. Large-scale language comprehension |
| 2 | **NNDb** (Naturalistic Neuroimaging DB) | 86 | — | Full-length feature films | Open | ~0.3M | ds002837; Aliko/Gibson (UCL) — Pulp Fiction, Forrest Gump etc. |
| 3 | **studyforrest** | ~20 | Multi-session | Movie watching (Forrest Gump) | Open (MIT) | ~0.1M | Rich annotations + eye tracking + physio |
| 4 | **Courtois Neuromod (CNeuroMod)** | 6 | **100+ hrs/subj** | Movies + video games + HCP tasks | Open CC0 (5/6 subj); sub-04 DTA | ~0.2M | Dense-sampling. movie10 + hcptrt + gaming |
| 5 | **Budapest Movie** | 25 | — | Movie watching | Open (OpenNeuro ds003017) | ~0.1M | Hyperalignment / inter-subject correlation benchmark |
| 6 | **Raiders** | ~11 | — | Movie watching (Raiders of the Lost Ark) | Open (DataLad) | ~0.05M | Haxby Lab. Classic naturalistic narrative |
| 7 | **HCP 7T Movie / Retinotopy** | ~184 | — | 7T retinotopy + movie clips | Open (reg) | ~0.5M | Separate from 3T HCP. High-res 7T |
| 8 | **BOLD5000** | 4 | — | Event-related visual object fMRI | Open | ~0.1M | 5,000 ImageNet/COCO/Scene images. Vision benchmark |
| 9 | **NSD** (Natural Scenes Dataset) | 8 | 30–40 sessions | 7T visual perception + memory | Open (DAA) | ~0.3M | 1.8 mm iso, 1.6s TR. Kendrick Kay. NSD-Imagery + Synthetic extensions |
| 10 | **MyConnectome** | 1 | ~100+ sessions | Dense-sampling rs+task (MRI only — no MEG) | Open | ~0.05M | Russ Poldrack. 18 months. Landmark single-subject study |
| 11 | **MSC** (Midnight Scan Club) | 10 | 10+ sessions each | Task + rs-fMRI dense-sampling | Open (WashU) | ~0.1M | Precision functional mapping. Individual differences |
| 12 | **QNL NegativeBOLD (ds006148)** | 266 | — | Multi-task negative-BOLD | Open (CC0) | ~0.3M | 2.6 TB, deep phenotyping |
| 13 | **YaleNeuroConnect (ds007286)** | 410 | — | Resting + tasks | Open (CC0) | ~0.4M | |
| 14 | **Test-retest multi-echo (ds008792)** | 211 | repeated | Multi/single-echo reliability | Open (CC0) | ~0.2M | Reliability benchmark |

### C.5 Developmental / Lifespan fMRI

| # | Dataset | Subjects | Sessions | Task | Access | Tokens (ROI-level) | Notes |
|---|---|---|---|---|---|---|---|
| 1 | **Baby Connectome Project** | ~500 | Longitudinal | rs-fMRI + naturalistic (infant movies) + DTI | Restricted (HCP/NDA) | ~0.3M | 0–5 years. HCP lifespan companion |
| 2 | **Dallas Lifespan Brain Study** | 464 (epoch 1) | — | fMRI + DTI + cognitive tests | Open (OpenNeuro ds004856) | ~0.3M | Lifespan, 3 epochs. Antecedents of cognitive decline |
| 3 | **Neurocognitive Aging** (Spreng) | 301 | — | Multi-echo rs-fMRI + T1w | Open | ~0.2M | ds003592; resting only (no task fMRI) |
| 4 | **IXI** | ~600 | — | T1/T2/PD + MRA + DTI (**no fMRI**) | Open (CC BY-SA) | — | Cross-scanner validation (3 London hospitals) |
| 5 | **Drakenstein Child Health** | **239** | 1 session | T1 + T2 + **rs-fMRI** + DTI + MRS | Open (upon request) | ~0.3M | **SOUTH AFRICA** — only large open pediatric MRI from sub-Saharan Africa. Ages 2–3 years. Natural sleep protocol, 77% scan success rate. Bayley-III cognitive assessments available |
| 6 | **MiND Michigan Neural Distinctiveness (ds007857)** | 302 | — | Aging multi-modal | Open (CC0) | ~0.3M | |

### C.6 Simultaneous EEG-fMRI Datasets (Cross-Modal Bridge — Critical)

**Total synchronized subjects: ~263** (rows re-audited 2026-12-13; composite/duplicate/non-simultaneous rows removed)

| # | Dataset | Subjects | EEG Ch | fMRI TR | Task | Access | Joint Tokens | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **CineBrain** | 6 | 64-ch | ~0.8s | Movie (BBT) | Open (HuggingFace Fudan-fMRI/CineBrain, Apache-2.0) | ~65K | 6h/subj — highest token density |
| 2 | **Carbon Wire Loop** (ATR) | **39** | 63-ch + ECG + 4 CWL | ~2.0s | Oddball + N-back + rest | Registration (doi.org/10.34860/atr-EfP-2025) | ~78K | **Largest single new dataset**. Superior EEG quality (2026) |
| 3 | **ds006040** gradCPT | 28 | 64-ch | ~2.0s | Sustained attention | Open (OpenNeuro, 2026) | ~56K | |
| 4 | **ds007216** experience sampling | 24 | 64-ch | ~2.0s | Rest + movie + sampling | Open (OpenNeuro) | ~50K | Multi-session |
| 5 | **ds003768** sleep | 33 | 32-64ch | ~2.0s | NREM sleep | Open (OpenNeuro) | ~40K | |
| 6 | **ds005127** NIH sleep | 16 | 32-64ch | ~2.0s | NREM (thalamic slow waves) | Open (OpenNeuro, 2026) | ~40K | |
| 7 | **EEG-PET-MRI sleep** | 21 | 64-ch | ~2.0s | NREM sleep | Upon request (MGH/Boston — not Geneva) | ~42K | Tri-modal |
| 8 | **NAT_VIEW (NKI)** | **22** | 64-ch BP BrainCapMR | ~2.1s | Movie (Inscapes, Despicable Me EN/HU, The Present, monkeys) + checkerboard + resting | Open (NITRC/INDI, CC BY 4.0) | **~88K** | **Rich stimulus**: 5 movies + checkerboard + resting + eye-tracking + physio. 5,000 Hz EEG |
| 9 | **ds002338** NF XP2 | 17 | 64-ch | ~2.0s | Motor imagery NF | Open (OpenNeuro) | ~35K | |
| 10 | **ds002158** Pereira | 20 | 64-ch | ~2.0s | Perceptual judgment | Open (OpenNeuro) | ~20K | PNAS |
| 11 | **ds002718** Wakeman & Henson | 18 | 70-ch | ~2.0s | Face processing | Open (OpenNeuro) | ~20K | ⚠️ EEG simultaneous with **MEG**; fMRI separate session — not usable as sync EEG-fMRI |
| 12 | **ds002725** music emotion | 20 | 64-ch | ~2.0s | Affective music | Open (OpenNeuro) | ~20K | |
| 13 | **Other (ds002336, ds004196, ds006033)** | 17 | 64-ch | ~2.0s | Various | Open | ~37K | |

> **Key corrections from the original audit**: CineBrain is 6 subjects (not ~20 — paper says "six participants"). DANDI:001211 and DANDI:001543 are MOUSE data (not human). Cross-modal bridge remains ~26,000× below Chinchilla — physics-informed HRF approach is mandatory.

---

## D. Summary Statistics

### D.1 Revised Token Budgets

| Modality | Subjects (approx) | High-res Tokens (19ch equiv) | Notes |
|---|---|---|---|
| **Scalp EEG** (high-res, ≥19ch) | **~94,300+** | **~672M** | TUH v2.0.2 = 26,846 recordings + ABCD (12K) + NSSRR sleep (SHHS+CHAT) + NMT India (2,417 rec) + MOABB BCI (~2,500) + THINGS-EEG (50) + **2025-06 后新增 ~4,000**（Vianney2026 2,000 + PURSUE ~400 独立受试者【六范式共享队列，不再按 recordings 计数】+ Iowa ds008875 252【ds008768 312 人因作者暂停令剔除】+ 其余新 EEG 集） |
| **Scalp EEG** (low-res, <19ch) | **~8,900** | (raw — feed native, never interpolate) | Sleep-EDF, SHHS, MESA, Helsinki neonatal, MindBigData, Bonn |
| **ECoG / sEEG** (human, open) | **~1,700** | **~2.9B** | IEEG.org + DANDI + OpenNeuro + **Asano speech/sleep 系列 ~460 subj（ds006910/914/007118-120）+ SUMMER 29** |
| **MEG** (whole-head) | **~3,200** | **~4M** | Cam-CAN (~650) + HCP MEP (~95) + OpenNeuro aggregate + **2025-06 后新增 ~600**（LPP/LittlePrince 系列 148、suicide-risk 43、epilepsy 38、SCANS 24、OPM 21、HAD-MEEG 32 等）。Same ms-timescale as EEG |
| **fMRI** (ROI time series) | **~85,000+** | **~76M** | ABCD + HCP + ADNI + PPMI + OASIS + ABIDE + CoRR + Cam-CAN + IMAGEN + AIBL + AOMIC + CHCP + REST-meta-MDD + Narratives + PING + NACC + B-SNIP + SALD + Cimbi + others (UK Biobank/ALSPAC/Generation R rows removed: paid or collaboration-only) |
| **Sync EEG-fMRI** | **~263** | **~753K** (joint) | Re-audited 2026-12-13; NAT_VIEW largest open single set; still ~26,000× deficit vs Chinchilla |
| **Sync EEG-fNIRS** | **~29** | **~50K** (joint) | Shin2017A/B — MI + mental arithmetic |
| **Sync MEG-EEG** | **~16** | **~20K** (joint) | ds000117 — face perception. Rare but principled alignment |
| **Sleep PSG** (≥16ch) | **~12,100** | **~390M** | SHHS (6,441) + MrOS (3,040) + Wisconsin (1,500) + Cleveland (700) + SOF (460) + CHAT (1,000) |

### D.2 Geographic/Demographic Diversity

| Region | Before | After (New Datasets Added) | Key Addition |
|---|---|---|---|
| North America | 75% | 60% | ABCD, NSSRR, ADNI, PPMI, OASIS, ABIDE, PNC, GSP |
| Europe | 15% | 15% | Bucharest (Romania), IMAGEN, Cam-CAN, AOMIC |
| South Asia | <1% | **6%** | NMT India (~2,000) + **Vianney2026 India arm (~1,000+)** |
| East Asia (China) | 5% | **8%** | ChineseEEG-2, SEED-V, CHCP, REST-meta-MDD, Beijing Enhanced/EOEC |
| East Asia (Korea) | <1% | **5%** | VitalDB (6,388 subj) |
| East Asia (Japan) | <1% | **2%** | Carbon Wire Loop, SRPBS/Brain/MINDS |
| Australia/Oceania | **0%** | **2%** | AIBL (3,045 subj) |
| Africa | **0%** | **~2%** | Drakenstein (239, South Africa) + **Vianney2026 Tanzania arm (~1,000)** — first sub-Saharan EEG at scale |
| Indigenous / South America | **0%** | **0%** | **Still unfillable** |

### D.3 DIVER-1 Diversity Score

| Dimension | Score (/10) | Rationale |
|---|---|---|
| Subject count | **10** | **90K+ high-res** (TUH v2.0.2 = 26,846 recordings; SHHS + CHAT + Brain-CODE add large cohorts) |
| Age diversity | 8 | ABCD adolescents, MrOS aging, Helsinki neonates |
| Clinical diversity | **8** | ADNI, PPMI, OASIS, ABIDE, REST-meta-MDD, COBRE, NUSDAST, Brain-CODE (cross-disorder), Temple EEG clinical |
| Geographic diversity | 8 | India, Korea, Romania, China, Japan, Australia, **South Africa (Drakenstein)** added — Africa seat now <1% |
| Task diversity | **10** | **MOABB BCI**: MI (37 datasets), P300 (26 datasets), SSVEP (16 datasets), CVEP (6 datasets), imagined speech (6 datasets), mental workload (3 datasets). Plus sleep, anesthesia, TMS, language, movies, visual objects, dialogues |
| Equipment diversity | 7 | Consumer, clinical, research, high-density, 7T, multi-echo, dry electrodes, MEG (Elekta Neuromag) |
| **Overall** | **8.2** | **Sufficient for ~3.89B total / ~3.49B active MoE params**。DIVER-1 数据多样性 is the quality ceiling, not parameter count |

### D.4 Cross-Modal Alignment Potential

| Modality Pair | Shared Physics | Alignment Quality | Data Volume | Priority |
|---|---|---|---|---|
| **EEG ↔ MEG** | Same source currents (Maxwell equations) | **Excellent** — different forward operators, same latent state | ~2,600 MEG subjects; simultaneous in ds000117/ds002718 (18 subj) | **HIGH** for physics validation |
| **EEG ↔ ECoG** | Same electrical potential domain | **Excellent** — spatial scale bridge | ~1,128 ECoG subjects; DANDI:000574 has scalp+iEEG | **HIGH** |
| **fMRI ↔ fNIRS** | Same hemodynamic signal (HRF) | **Good** — both BOLD/oxy-deoxy | ~29 sync subjects (Shin2017); very sparse fNIRS spatial coverage | **LOW** — insufficient data |
| **EEG ↔ fMRI** | Neurovascular coupling (HRF) | **Mediocre** — indirect, nonlinear, slow | **~263** sync subjects | **CRITICAL** — only viable macro-scale bridge |
| **MEG ↔ fMRI** | Neurovascular coupling | **Mediocre** — same HRF problem as EEG→fMRI | Very rare simultaneous | **LOW** |

---

## E. Data Access Priority Queue

### P0: Download Immediately (Open, No Barriers)
1. **ds007358 Vianney2026 (India+Tanzania)** — 2,000 subjects / 6,000 recordings, CC0, fills low-income + South Asian/African gap (see §H.1)
2. **PURSUE ERP series** — ~290 subjects × 6 paradigms (N170/N2pc/LRP-ERN/N400/P300/MMN), CC0 (see §H.1)
3. **Asano iEEG series** (ds006910/006914/007118-120) — 300+ subjects speech/sleep iEEG, CC0 (see §H.2)
4. **NMT Scalp EEG (India)** — 2,417 recordings (~625h), Zenodo, fills South Asian gap
5. **VitalDB (Korea)** — 6,388 subjects, vitaldb.net, fills Korean + anesthesia gap
6. **PAN aging MRI (ds007522)** — 1,143 subjects CC0 + **SOOP stroke (ds004889)** — 1,715 subjects CC0 (see §H.5)
7. **ds006040** gradCPT — 28 subjects, largest single new open sync EEG-fMRI
8. **ds007216** experience sampling — 24 subjects, multi-session sync EEG-fMRI
9. **ds002338** NF XP2 — 17 subjects, motor imagery sync EEG-fMRI
10. **CineBrain** — Open on HuggingFace (Fudan-fMRI/CineBrain, Apache-2.0), 6 subjects × 6h movie EEG-fMRI — no longer needs contact
11. **ds004752** Zurich scalp+iEEG — 15 subjects (note: no fMRI in this dataset; iEEG+scalp EEG only)

### P1: Apply for Access (Minimal Barriers)
1. **HBCD (HEALthy Brain and Child Development) 2.1** — NDA free DUC, >3,500 infants/prenatal MRI+rsfMRI+EEG, annual releases since 2025 — largest infant cohort, previously missing from this catalog (see §H.6)
2. **ABCD Study** — NDA DUC (11,875 subjects, transforms adolescent coverage)
3. **NSSRR Sleep** (MrOS + Wisconsin + Cleveland + SOF) — ~5,700 subjects, 206M tokens
4. **Carbon Wire Loop** (ATR Japan) — register at doi.org/10.34860/atr-EfP-2025
5. **NDA EEG Aggregates** — NDA DUC (~5,000+ subjects across studies)
6. **CoRR** — Open, 1,629 subjects, 5,093 rs-fMRI scans. Benchmark reliability
7. **Narratives** — Open (CC0), 345 subjects, largest naturalistic language fMRI
8. **Cam-CAN** — free application, ~2,000+ subjects fMRI + **~650 subjects MEG**, full lifespan 18–88. **Only large lifespan MEG dataset**
9. **Cam-CAN MEG** — free application, ~650 subjects processed, 306ch Elekta, resting + tasks. **Best MEG→latent-space alignment data due to same subjects as fMRI/structural**
10. **OASIS-3** — Open (DUA), 1,378 subjects, aging + Tau PET
11. **ABIDE I & II** — Open, ~2,100 subjects, largest autism neuroimaging
12. **ADHD-200** — Open, ~800–1,000 subjects, ADHD competition benchmark
13. **MOABB BCI aggregate** — Open, ~2,500+ subjects across MI/P300/SSVEP/CVEP/speech. Standardized preprocessing via `pip install moabb`
14. **Stieger2021** — Open (figshare), 62 subjects, ~250K trials, 7–11 sessions MI. Largest single MI dataset
15. **Liu2020BETA** — Open, 70 subjects, 40-class SSVEP. Largest SSVEP
16. **Liu2022EldBETA** — Open, 100 subjects, 7 sessions. Largest SSVEP subject count
17. **Lee2019** — Open, 54 subjects, MI + SSVEP + ERP (same subjects, multi-paradigm)
18. **Cho2017** — Open, 52 subjects, 64ch MI. Large Korean dataset (catalogued in §A.3)
19. **Dreyer2023** — Open, 87 subjects, multi-center MI. Largest MI subject count
20. **Shin2017A/B** — Open (TU Berlin), 29 subjects, **simultaneous EEG+fNIRS**. MI + mental arithmetic

### P2: Negotiate Access (Restricted / Requires Collaboration)
1. **Chinese Hospital Archives** — ~10,000+ subjects, largest potential upside
2. **VA/TBI EEG** — requires VA data use agreement, ~500+ subjects
3. **ADNI** — LONI application, ~2,500+ subjects, Alzheimer's gold standard
4. **PPMI** — signed DUA (LONI IDA), 1,500+ subjects, Parkinson's largest biomarker study
5. **AIBL** — Collaboration application, 3,045 subjects, 15+ year longitudinal
6. **IMAGEN** — DSA required, ~2,000 adolescents, European multi-site
7. **REST-meta-MDD** — signed DUA (open since 2020), ~2,300+ subjects, Chinese MDD; derived indices only
8. **PNC** — dbGaP, ~1,600 imaged, adolescent development
9. **GSP** — open under Harvard Dataverse terms, ~1,570 young adults
10. **CHCP** — ScienceDB DUA, 366 subjects (3T), Chinese counterpart to HCP

### P3: Verification Needed
1. **TUH expansion** — catalogued v2.0.2 = 26,846 recordings; aggregate NEDC corpus larger (60K+ recordings claimed). Monitor for v3.0 release
2. **SMA iEEG Speech** — 115 patients in the paper, but only derived features public (OSF 7vs4d); raw access unclear
3. **iSEED** — available on request, Chinese sEEG emotion
4. **SRPBS / Brain/MINDS** — 1,627 participants / 1,410 released; application at bicr-resource.atr.jp/srpbsopen
5. **Brain-CODE** (Ontario Brain Institute) — ~5,000+ subjects, cross-disorder multi-modal. Application required

---

## F. Pretrain Pool vs. Held-out Evaluation Suite & Data Governance Rules

This section defines the dataset split contract, governance rules, and channel-count bucketing for `EEGNeoBERT` and `LUNAEGNeoBERT` pretraining.

### F.1 Frozen Held-out Evaluation Suite (Strictly Excluded from Pretraining)

The following datasets (and all of their subject IDs/recordings) **must never appear** in the pretraining manifest. They are reserved exclusively for zero-shot / linear-probe / `AttentiveProbe` / fine-tuning benchmarks:

| Domain | Frozen Held-out Datasets | Channels | Evaluation Protocol |
|---|---|---|---|
| **Motor Imagery (BCI)** | `BNCI2014_001` (BCI Comp IV-2a) | 22 | Cross-subject LOSO & within-subject session split |
| **Clinical Pathology / Events** | `TUAB` (Abnormal), `TUEV` (Events) *(isolated from TUH pretrain pool by patient ID)* | 19-21 | Official eval split; strict patient-ID exclusion from `TUEG` |
| **Emotion Recognition** | `FACED` (123 subj, 9-class), `SEED` (15 subj, 3-class) | 32 / 62 | Subject-disjoint CV (`split_by_subject`) |
| **Sleep Staging** | `ISRUC-Sleep` (100+ subj), `Sleep-EDF` (197 subj) | 6-16 / 2 | Subject-disjoint 5-fold / LOSO |
| **Seizure Detection** | `CHB-MIT` (22 subj), `Siena Scalp EEG` (14 subj) | 23 / 32 | Patient-level LOSO |

### F.2 Pretraining Pool Tiers

- **Tier 1 (Immediate Open Scalp EEG, ≥19ch)**: `TUH EEG Corpus` (with `TUAB`/`TUEV` patient IDs stripped), `I-CARE` (PhysioNet 2023, non-commercial), `NMT Scalp EEG`, `CAUEEG`, `HBN`, `TDBrain`, `LEMON`, `Lifespan Resting (ds005385)`, `OpenNeuro Clinical (ds004504/ds003490)`, `MODMA (128ch)`, `THINGS-EEG (ds003825)`, `MOABB` open MI/P300/SSVEP/CVEP/Speech corpora (excluding `BNCI2014_001`).
- **Tier 2 (Application-Gated High-Volume)**: `ABCD Study EEG` (NDA DUC), `NSSRR Sleep` (`MrOS`, `Wisconsin`, `Cleveland`, `SOF`, `SHHS`, `CHAT`), `NDA EEG Aggregates`.
- **Tier 3 (Deferred Stage-2 Sparse-Channel Adaptation, `<19ch`)**: `VitalDB` (2-4ch), `DOD-H/O` (8-12ch), `Bonn` (1ch), `Helsinki neonatal` (19ch), neonatal `<19ch` corpora. Trained only in Stage-2 with native sparse coordinates (never interpolated to 19ch).

### F.3 Mandatory Data Governance Rules

1. **No Spatial Interpolation of `<19ch` Corpora**: Never upsample `<19ch` recordings into synthetic 19-channel montages. Synthetic channels add zero spatial rank, distort SPD covariance whitening, and teach 4D RoPE / LUNA coordinate queries false spatial correlations.
2. **Single-Subject & Mega-Corpus Caps**: Exclude extreme single-subject datasets (`MindBigData`, `MNIST Brain Digits`) from pretraining. Apply temperature-scaled sampling (`p_d ∝ N_d^α`, default `α = 0.5–0.7`) and a per-subject window cap (e.g., max 2–4 hours / 1,440–2,880 non-overlapping 5s windows per subject per epoch) so ICU/cEEG corpora (`I-CARE`, `RAMSES`, `TUH`) do not drown out cognitive/BCI/resting diversity.
3. **Strict Subject-Level Split & Deduplication Contract**: Every recording carries a canonical `(dataset_id, subject_id, session_id)` key. Cross-corpus patient overlap (especially `TUH` sub-corpora `TUEG` vs. `TUAB`/`TUEV` and multi-paradigm MOABB cohorts like `Lee2019_MI`/`ERP`/`SSVEP`) must be resolved at manifest generation time so no subject ever crosses train/val/held-out boundaries.
4. **Fixed Physical Coordinates & Montage Metadata**: Standard 10-20/10-10/10-05 channels map to fixed template 3D coordinates (`coords_from_names(..., normalize=False)`). Bipolar montages (e.g., `TCP` in TUH) must record explicit reference mode (`reference_type`: `average` / `linked_ears` / `bipolar` / `unknown`) rather than silently pretending bipolar derivations are monopolar electrodes.

### F.4 Channel-Count Bucketing (`B0–B3`)

To eliminate wasted padding compute in `EEGNeoBERT` (and keep per-batch tensor shapes uniform across ranks under single-node 1–8 GPU DeepSpeed ZeRO-2), pretraining manifests partition samples into 4 channel-count buckets:

| Bucket | Native Channel Range | Typical Corpora | Pad Target (`C_max`) | Notes |
|---|---|---|---|---|
| **B0** | `<= 24 ch` | TUH, I-CARE, NMT, CAUEEG, SzCORE-eval corpora, MrOS/PSG | `24` | Highest volume clinical/sleep bucket |
| **B1** | `25–36 ch` | TDBrain (33), DEAP/ERP (32), Dreyer2023 (27), Shin2017 (30) | `36` | Mid-density research & BCI |
| **B2** | `37–64 ch` | ABCD (64), LEMON (62), Lifespan (64), MOABB 60-64ch, SEED-IV/V | `64` | High-density standard 10-10 |
| **B3** | `65–128 ch` | HBN (128), MIPDB (128), THINGS-EEG (128), MODMA (128), ZuCo (128) | `128` | Ultra-high-density; lower micro-batch size or grad-accum scaling under `EEGNeoBERT`, constant latent compute under `LUNAEGNeoBERT` |

---

## H. New Datasets Published 2025-06 → 2026-12 (Surveyed 2026-12-13)

> 来源：OpenNeuro GraphQL 全量分页（publishDate ≥ 2025-06-01，598 套）、DANDI API（284 套）、PhysioNet topic/news、HBCD/HBN 官方发布页。全部为 **CC0/开放许可或免费申请**，无付费墙。同名重复发布（如 COVID-EEG 三个 accession、ECO/SOC、PSYCH-REST 双份）已去重。以下不含已在正文编目的条目（ds007216、ds006519、ds008544、AJILE12 等）。

### H.1 Scalp EEG（183 套新发布；表列 n≥30 的重点集）

> **2026-12-13 更新**：下列条目已全部并入正文 §A 各表与 §G 下载方式；**ds008768 因作者暂停令从统计剔除**；PURSUE 按独立受试者计数（六范式高度共享队列，约 400 人，而非 1,740 recordings）。

| Dataset | Subjects | Modality/Notes | Access |
|---|---|---|---|
| **ds007358 Vianney2026 (India+Tanzania field EEG)** | **2,000/6,000 recordings** | 44–74ch(多62) @128/256 Hz，resting + 光刺激；母队列 7,933 人，低收入环境人口学空白的关键填补 | Open CC0 |
| **PURSUE ERP 系列**（ds007096 N170 / ds007137 N2pc / ds007139 LRP/ERN / ds007052 N400 / ds007056 P300 / ds007069 MMN） | **281–294 each** | ERP-CORE 六范式大样本（U Richmond/Claremont/Hampshire）；每套 ~13 GB；⚠️ 六套共享受试者池——**独立受试者约 400 人，不可按 281–294×6 计数** | Open CC0 |
| **ds008768 PD resting EEG (Iowa)** | 312（358 段） | 纵向多 session，PD+HC，含 MoCA/UPDRS/LEDD 表型；⚠️ **作者 2026-10-02 置顶警告：内部验证中，要求暂停使用——已从 §D.1 统计剔除，待重发布再恢复** | Open CC0（暂缓使用） |
| **ds008875 PD/DBS resting EEG (Iowa-Narayanan)** | 252 | PD/Control/DBS 三组；**已核实**：与 ds008768 同实验室（Narayanan/Uc）、ID 方案完全不同（sub-CTxxx vs sub-N）无法交叉比对——按部分重叠保守处理；单 session，当前可用 | Open CC0 |
| **ds005280 laser-pain EEG (BehavioMed 系列)** | 223 | 激光痛觉评分；另有同批 ds005286/005289/005291/005292/005293（ANT/BioSemi/BrainProducts 多设备，各 29–142 人） | Open CC0 |
| **ds009198 COVID-19 survivors EEG (Cuba)** | 173 | ⚠️ ds008082/ds007823 为同批重复 accession——只计 ds009198 | Open CC0 |
| **ds006923 Juvenile offenders EEG** | 140 | 少年犯群体 | Open CC0 |
| **ds007526 PD-EEG resting+walking** | 144 | 步态 EEG | Open CC0 |
| **ds008115 ValidPain2** | 180 | 痛觉指数验证，术中 | Open CC0 |
| **ds007012 FOODEEG** | 117 | 食物图片 EEG+行为 | Open CC0 |
| **ds007020 PD mortality EEG** | 94 | PD 死亡率纵向 | Open CC0 |
| **ds008896 CLN3 disease EEG** | 95 | 罕见病（Batten）+NIH 对照 | Open CC0 |
| **ds007221 cross-environment MI** | 84 | 多环境运动想象 | Open CC0 |
| **ds008730 Reward Positivity flavors** | 104 | RewP 心理测量学 | Open CC0 |

合计头部新增 ≈3,900 可用 EEG 受试者（已剔除 ds008768 312、PURSUE 重复计数 ~1,340、COVID 重复 accession；含长尾 183 套 ~12,500 原始计数，去重后保守 ~9K）。长尾含多个 niche 集：超扫描（Duorhythm ds008322、joint rhythm）、in-ear/骨传导 pABR、中文想象语音（ds008809 ChineseInnerSpeech、ds006465 3M-CPSEED）、消费级 EMOTIV 集。

### H.2 iEEG / 颅内

| Dataset | Subjects | Notes | Access |
|---|---|---|---|
| **ds006910 Asano auditory-naming iEEG** | **121** | MNI-305 电极坐标；Kochi 2025 语音有效连接图谱；已核实 384 recordings/130h @1kHz | Open CC0 |
| **ds006914 picture-naming iEEG** | **110** | 同组（Detroit 系列） | Open CC0 |
| **ds007118/119/120 iEEG HFA sleep parts 1–3** | **103+65+65** | NREM 睡眠 iEEG（Hatano/Asano）；**已核实三部受试者互不重叠**（EEGDash 记录数 82/106/70，合计 ~128h @1kHz）——可全额计数 | Open CC0 |
| **DANDI:001616 SUMMER** | **29（2,286 neurons）** | 83 分钟电影，人类单神经元；迄今最大电影自然刺激单细胞集 | Open |
| **ds006254 CCEP** | 30 | 皮层-皮层诱发电位 | Open CC0 |
| **ds005448 STReEF** | 13 | 立体 EEG 高频 | Open CC0 |

### H.3 MEG（22 套）

| Dataset | Subjects | Notes |
|---|---|---|
| **ds007523/007524 + ds009126 LPP/LittlePrince MEG French** | 58 / 50 / 20 | Pallier 组，朗读+听故事+分心；⚠️ **ds009126=ds009109 完全重复（20/20 受试者相同），只下一套** |
| **ds008894 suicide-risk MEG** | 43 | 死亡相关刺激注意偏向 |
| **ds008462 drug-resistant epilepsy MEG+MRI** | 38 | 临床静息 |
| **ds006468 MEG-SCANS** | 24 | 高质量语音 MEG（stories/chirps/noisy sentences） |
| **ds005107 OPM-FACE** | 21 | OPM-MEG 面部加工 |
| **ds007353 HAD-MEEG**（从"其余"中提出） | 32 | **同步 409ch MEG + 64ch EEG**（@1.2k/1kHz，45h，EEGDash 已核实）——EEG↔MEG 跨模态对齐的稀缺真值 |
| 其余 14 套（BCCWJ-MEG 35、SINGSING、ASRT 等） | 各 12–35 | 新增 MEG 合计 ~597 人 |

### H.4 fNIRS（22 套，全 CC0）

| Dataset | Subjects | Notes |
|---|---|---|
| **ds009191 Kernel TD-fNIRS Cognitive Aging** | **480** | 14 任务电池 × 6 sessions（Inscapes/n-back/编码提取等）；**已核验**：出处 Kernel Inc.，bioRxiv 10.64898/2026.06.02.729404（Chekin/Perdue 等），论文分析其中 302 人子集；迄今最大公开 fNIRS 语料 |
| **ds008192 InterGenSynch** | 122 | 代际双人同步（Cross lab） |
| **ds006377 InclusionStudy** | 115 | |
| **ds007714/007719 Cambridge** | 64+65 | resting |
| **ds007738 Whole-Head Cocktail Party** | 38 | 全头覆盖 |
| HD-DOT 系列（ds007816 视觉语义电影、ds007473 audiovisual、ds007463 VHD 验证） | 5–8 each | 高密度 DOT，channel density 远超传统 |

### H.5 MRI / fMRI（头部新增）

| Dataset | Subjects | Notes | Access |
|---|---|---|---|
| **ds007522 Precision Aging Network (PAN)** | **1,143** | Barnes/Huentelman；626 GB，认知健康跨度 | Open CC0 |
| **ds004889 SOOP stroke** | **1,715** | Rorden；卒中结局优化，72 GB | Open CC0 |
| **ds007111 NEUROLINGUA multilingual** | 725 | 多语言理解，252 GB | Open CC0 |
| **ds006148 QNL NegativeBOLD** | 266 | **2.6 TB**，负 BOLD | Open CC0 |
| **ds008685 QTIM diffusion** | 697 | 双生子 DTI | Open CC0 |
| **ds007401 IDEAS II epilepsy diffusion** | 542 | 癫痫手术连接组 | Open CC0 |
| **ds007286 YaleNeuroConnect** | 410 | | Open CC0 |
| ds007045 glioblastoma multi-institutional | 363 | 病理影像 | Open CC0 |
| ds007857 MiND aging | 302 | | Open CC0 |
| 7T/多回波/超高场 niche：ds007953 Social Detection 7T (60)、ds006926 complex multi-echo (83)、ds008792 test-retest multi-echo (211) | — | | Open CC0 |

### H.6 同步/多模态 EEG-fMRI 及其他跨模态

| Dataset | Subjects | 判定 |
|---|---|---|
| **ds006576 REM-sleep memory (McDevitt/Princeton)** | 69（当前 v1.0 释出 28） | ⚠️ EEG 为小睡 PSG、fMRI 单独扫描——**非同步**；同受试者多模态，可作 HRF 跨模态预训练补充 |
| **ds006110 PsiConnect** | 65 | 裸盖菇素 multi-echo fMRI（rest/冥想/音乐/电影）+ 64ch EEG；**已核实：非同步** — EEG 为非 MR actiCAP slim 64、记录时间 17:06，fMRI 扫描 15:04–15:45（sub-PC001 ses-01 scans.tsv），单段 task-series EEG（22min）与 scanner 内四 run 结构不符。同受试者多模态对齐价值仍在 |
| **ds007181 ZAN zoster neuralgia** | 66 | MRI + PSG 部分重叠人群，非同步 |
| **HBCD 2.0/2.1（NIH）** | **>3,500 孕妇/婴幼儿** | **2025 起年度公开发布**：MRI/rs-fMRI/task-fMRI + ** infant EEG**（BIDS 原始+导数）；迄今最大婴幼儿纵向集。NDA 免费 DUC 申请——**本目录此前漏收，应补入 C 区** |
| **HBN-EEG Release 9/10/11** | 295+533+430 | 2025–2026 分批释出；全集现 **3,393 人**（R1–R11 2,935 + Release NC 458），修订 §A.1 计数 |

> **编目状态（2026-12-13）**：H.1–H.5 全部重点条目已并入正文 §A/§B/§C 与 §G；本节目保留为发现记录与风险提示（含暂停令、重复 accession、重叠警示）。

### H.7 PhysioNet 新增（2025-06 后）

| Dataset | Access | Notes |
|---|---|---|
| **JSMF ACCESS intraoperative derived EEG**（2026-09） | 免费 credentialed（PhysioNet 培训+DUA） | 646 例术中 EEG **导数**+谵妄结局；无原始波形 → 仅用于下游验证，不进预训练 |
| **BIDSleep** v1.0.1（2026-05） | Open | 已编目（§A.2，标注无 EEG 波形） |
| auditory-eeg biometric | Open | 已编目（§A.10） |

### H.8 结论（对策略的影响）

1. **EEG 池净增 ~10K 受试者**：最大单项是 Vianney2026（2,000，中低收入国）与 PURSUE 六套（~290×6，ERP 全覆盖）——P0 立即下载。
2. **iEEG 翻倍**：Asano 系列 300+ 例语音/睡眠 iEEG 全 CC0，是 LaBram 迁移与语音解码的最佳新资源。
3. **同步 EEG-fMRI 无新增真同步集**：2025-06 后发布的多模态均为同受试者非同步；C.6 的 ~263 数字不变，桥接赤字依旧。
4. **HBCD 为最大漏项**：>3,500 婴幼儿 MRI+EEG 年度开放，须补入目录并进入 P1。
5. **fMRI 池净增 ~4,000+ 高质量受试者**（PAN 1,143 + SOOP 1,715 + NEUROLINGUA 725 等，全 CC0，无需申请）。

---

### H.9 Acquisition Budget（容量·人数·时间，实测 2026-12-13）

> 容量来源：OpenNeuro GraphQL `summary.size` + DANDI API 实测（非估计）。已去重：ds009109（=ds009126）、ds008768（作者暂停令）、COVID 重复 accession、PsiConnect 同步性。

**新增 2025-06+ 可下载数据（按模态）**

| 模态 | 独立受试者 | 实测容量 | 容量大头 |
|---|---|---|---|
| Scalp EEG（20 套） | ~3,900 | **414 GB** | cross-env MI 134 + PURSUE 72 + laser-pain 45 + RewardPos 47 |
| iEEG（8 套 + SUMMER） | ~500 | **392 GB** | CCEP 168 + Asano 睡眠三部 107 + 命名 67 |
| MEG（8 套，已去重） | ~270 | **1.39 TB** | LPP 478 + LittlePrince-Read 320 + HAD-MEEG 194 |
| fNIRS（9 套） | ~940 | **572 GB** | Kernel 267 + HD-DOT 视觉 138 |
| fMRI（9 套） | ~6,900 | **7.66 TB** | ⚠️ QNL 2.6TB + YaleNeuroConnect 1.8TB + multi-echo 2.1TB 占 85% |
| 同步 EEG-fMRI（P0 三套） | 69 | **324 GB** | ds006040 gradCPT 185 |
| **合计** | **~11K 独立** | **~10.75 TB** | |

**单 EEG 口径（scalp EEG only，不含 iEEG/MEG/fNIRS/fMRI/PSG 外的模态）**

| 组成 | 人数 | 容量 | 性质 |
|---|---|---|---|
| 2025-06 后新增（20 套） | ~3,900 | 414 GB | 实测 |
| TUH EEG v2.0.2 | ~15K patients（26,846 recordings） | ~1.9 TB [INFERENCE: rsync 分发压缩 EDF，官方未公布字节数] | 注册即得 |
| HBN R1–R11（ds005505–515） | ~3,400 | **1.77 TB**（实测，ds005513 快照缺失按均值补） | 开放 |
| VitalDB | 6,388 | ~0.5 TB [INFERENCE] | 开放 |
| NSRR 睡眠六队列 | ~12,100 人次 | ~0.45 TB [INFERENCE: EDF 压缩] | DAUA 1–2 周 |
| ABCD EEG | ~4,000 有 EEG | ~0.3 TB [INFERENCE] | NDA DUC |
| MOABB 103 集聚合 | ~2,500 | ~0.2 TB [INFERENCE] | 开放 |
| NMT India + LEMON + TDBrain + Lifespan + 杂项 | ~4,500 | ~0.2 TB | 开放 |
| **单 EEG 总计** | **~45–50K 人次（独立约 40K）** | **~5.6–5.9 TB** | |

**时间预算（下载带宽为唯一变量；审批才是真实关键路径）**

| 范围 | 容量 | @250 MB/s 并行 | @50 MB/s 单流 |
|---|---|---|---|
| 新增 EEG（20 套） | 414 GB | ~30 min | ~2.3 h |
| 单 EEG 全量 | ~5.9 TB | **~7 h** | ~33 h |
| 全部新增（含 fMRI/MEG 等） | 10.75 TB | ~12 h | ~2.5 d |
| 全采集清单（不含 NSD raw） | ~18–19 TB | ~20–26 h | ~4–5 d |

**容量决策**：① NSD raw 17 TB 勿整拉——取预计算 betas ~200 GB 即可；② QNL/YaleNeuroConnect/multi-echo 三集 TB/人比 7.3 GB 极差，先小样验证管线或只取 resting run 可省 60–70%；③ LPP-MEG 478 GB 用 DataLad 按路径选择性 `get`（跳过空房间段）省 30–40%；④ 基础设施规划 **25–30 TB**（raw + ~30% 预处理中间产物 + ~25% 冗余）。

## G. Dataset Download Methods (Verified 2026-12-13)

> 本节目在回答两个问题：**每个数据集怎么下载**、以及**文档中的条目是否真实/准确**。全部条目经逐条核查（原始页面、仓储 API、MOABB 1.7.2 sdist 类清单）。原始核查底稿保存在 `download-audit/`。
>
> **摩擦等级图例**：
> - 🟢 **open** — 无需账号，直接下载（含匿名 S3 / DataLad / 直接 HTTP）
> - 🟡 **free-reg** — 免费注册或点击同意条款即可下载
> - 🟠 **signed-DUA / reviewed application / email-request** — 需签署协议、机构背书或人工审批（免费）
> - 🔴 **paid / collaboration-only** — 收费或仅限合作
> - ⚫ **unverifiable / dead / fabricated** — 核查后无法获取、原站点已死、或未找到该数据集存在的证据
>
> ⚠️ 标记的行表示"可下载，但文档中的描述需要修正"，修正内容见备注列。

### G.1 Platform Cheat-Sheet (One-Time Setup per Repository)

| Platform | 摩擦 | 下载机制 |
|---|---|---|
| **PhysioNet** | 🟢/🟡 | 开放集无需登录：`https://physionet.org/content/<slug>/<ver>/` 直接 HTTPS，或 `wget -r -N -c -np`，多数镜像于 AWS `physionet-open` bucket（us-east-1）。I-CARE 类"open access"需免费账号 + 点击许可；BDSP 全量数据需 credentialed DUA |
| **OpenNeuro** | 🟢 | 无注册。`aws s3 sync --no-sign-request s3://openneuro.org/dsXXXXXX`；或 `datalad clone https://github.com/OpenNeuroDatasets/dsXXXXXX` + `datalad get`；或 `pip install openneuro-py` / npm `@openneuro/cli`。模态统计可查 GraphQL `openneuro.org/crn/graphql` |
| **NEMAR** | 🟢 | OpenNeuro/EEG 的 BIDS 镜像：`nemar dataset download nmXXXXXX`，或 `https://data.nemar.org/nmXXXXXX/` |
| **DANDI** | 🟢 | `pip install dandi && dandi download DANDI:<id>`；draft-only 集需 `DANDI:<id>@draft`。匿名 S3 `s3://dandiarchive` |
| **NDA / NIMH Data Archive** | 🟠 | nda.nih.gov 免费账号 + 机构签署 DUC（免费，非商业，年度续期），Query/Filter Cart → Download Manager 或 NDA S3 凭证。覆盖 ABCD、HCP-D/A raw、B-SNIP、PING、BCP |
| **NBDC Data Hub** | 🟠 | HBCD/ABCD 新门户：DUC + Responsible Data Use 培训 + NIST SP 800-171 合规声明 |
| **NSRR (sleepdata.org)** | 🟠 | 免费账号 + 机构签署 DAUA（审核 1–2 周），token + `nsrr download <ds>/polysomnography/edfs`（Ruby gem） |
| **ConnectomeDB / BALSA** | 🟡 | db.humanconnectome.org 注册 + 接受 Data Use Terms，Aspera/HTTPS 下载。`s3://hcp-openaccess` 匿名访问已失效（403），不要再用 |
| **IEEG.org** | 🟠 | main.ieeg.org 免费账号申请（机构联系人+用途+DUA）；`pip install ieegpy` 流式访问，不支持整库批量下载 |
| **CRCNS** | 🟡 | crcns.org/request-account 免费注册接受条款；个别数据集需 PI 额外许可 |
| **NITRC / INDI (fcon_1000)** | 🟢/🟡 | INDI retro 页面多数直接 HTTP 下载或匿名 S3 `s3://fcp-indi/data/Projects/...`；部分（CoRR/ABIDE/1000FCP）需免费 NITRC 账号 + 加入 INDI 组（自动批准） |
| **TUH / NEDC** | 🟡 | isip.piconepress.com 自动注册获账号密码 → `rsync -auxv <user>@www.isip.piconepress.com:data/tuh_eeg/tuh_eeg/v2.0.2/ ./`。许可允许商用，无费用 |
| **MOABB** | 🟢 | `pip install moabb`（1.7.2）；`from moabb.datasets import X; X().get_data()` 自动下载缓存到 `~/mne_data`。A.13 全部 103 个数据集类已确认存在于发布版 |
| **BNCI Horizon 2020** | 🟢 | bnci-horizon-2020.eu/database/data-sets 免登录点击下载 zip（托管 BNCI 全系 + Ofner2017/Wang2016 镜像） |
| **SJTU BCMI (SEED 全系)** | 🟠 | bcmi.sjtu.edu.cn/ApplicationForm/apply_form 上传签署 license，人工审核后邮件发链接+密码（数天） |
| **Synapse** | 🟡 | 免费账号 + 各项目条款（syn22324937 Cuban / syn51549340 BrainLat / syn26712979 HarMNqEEG / syn50614194 FACED） |
| **UK Biobank** | 🔴 | ukbiobank.ac.uk 申请，Tier 3 £9,000/3yr（学生/LMIC £500），且必须在 UKB-RAP (DNAnexus) 云上分析，计算/存储/导出另计费 |
| **ADNI/PPMI/AIBL (LONI IDA)** | 🟠 | ida.loni.usc.edu 账号 + `appApply.jsp?project=ADNI\|PPMI\|AIBL` 在线 DUA |
| **OASIS** | 🟠 | oasis-brains.org/access 点击式 DUA → XNAT Browse Data 下载 |
| **Cam-CAN** | 🟠 | camcan-archive.mrc-cbu.cam.ac.uk 注册 + 申请表（学生须导师代申请），邮件审批后 SFTP |
| **OMEGA** | 🟠 | mcgill.ca/bic/omega-registration（机构邮箱 + DUA + 项目摘要，委员会审核）→ Nextcloud |
| **EPILEPSIAE** | 🔴 | 原站已死。现经 Campus Technologies Freiburg 付费许可：€2,500/25 例、€4,500/50、€9,000/100（2 年期，research-only），275 例全量询价 |
| **小仓储速记** | 🟢 | Zenodo / OSF / figshare / Mendeley / Harvard Dataverse / ScienceDB / Stanford PURL / KiltHub / Radboud DCC / UVaDOC / HuggingFace 均为免登录直接下载；Kaggle 免费账号+接受规则；GigaDB 匿名 Wasabi S3 对象级下载 |
| **已死站点（勿再引用）** | ⚫ | gin.g-node.org（Stieger2021 已迁 figshare）、bci.epfl.ch（用 documents.epfl.ch 镜像）、meb.uni-bonn.de（Bonn 原始页）、mahnob-db.eu/hci-tagging、enterface.net、epilepsiae.eu、painrepository.org、brainsimagebank.ac.uk、olinnidb.org（TLS 过期）、pingstudy.ucsd.edu |

### G.2 A.1 Task-Independent Pretraining — 下载方式

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | HBN | 🟢 | OpenNeuro **ds005505–ds005515**（11 个 release，CC BY-SA）；匿名 S3 `s3://fcp-indi/data/Projects/HBN/BIDS_EEG/`；NeurIPS 2025 挑战说明 eeg2025.github.io/data | ⚠️ **不在 NDA**；已释放 >3,000 人（文档 ~2,000 过时） |
| 2 | ABCD Study EEG | 🟠 | nda.nih.gov：账号 + 机构 DUC → Query → Download Manager/S3；EEG 含在 BIDS 年度 release | 验证无误 |
| 3 | TDBrain | 🟡 | brainclinics.com/resources/tdbrain-dataset：ORCID 登录 + 同意 DUA → 直接下载（zip 密码邮件发送，CC BY 4.0） | ~1,274 条 EEG |
| 4 | TUH EEG | 🟡 | isip.piconepress.com 注册 → rsync（见 G.1）；许可允许商用 | ⚠️ v2.0.2 = **26,846 条**；"60,000+"是 NEDC 聚合语料（TUEG+TUAB+TUSZ…），非单一版本 |
| 5 | MIPDB | 🟢 | fcon_1000.projects.nitrc.org/indi/cmi_eeg/eeg.html 直接 HTTP | ⚠️ **不在 NDA** |
| 6 | Cuban Human Brain Mapping | 🟡 | Synapse **syn22324937**（免费账号）；开放 LORIS 镜像 chbmp-open.loris.ca | ⚠️ 282 人、64–120ch |
| 7 | Latin American Brain Health | 🟡 | Synapse **syn51549340**（BrainLat，CC BY 4.0） | ⚠️ 全队列 780 人；EEG 子集较小 |
| 8 | LEMON | 🟢 | NITRC/INDI MPI_LEMON 页 → 匿名 S3 `fcp-indi/data/Projects/INDI/MPI-LEMON`；镜像 ds000221 / NEMAR nm000179 | 228 人 |
| 9 | Lifespan Resting | 🟢 | OpenNeuro ds005385 | 验证无误（608 人） |
| 10 | Large EEG gambling task | ⚫ | 无匹配记录；最接近的是 OSF `osf.io/65x4v`（500 人 reward-positivity，64/32ch） | 需替换为明确数据集 |
| 11 | NMT Scalp EEG | 🟢 | **Zenodo** doi.org/10.5281/zenodo.10909103；NEMAR nm000181 | ⚠️ **不在 figshare**；2,417 条记录/~625h |
| 12 | VitalDB | 🟢 | vitaldb.net/dataset 网页下载 + api.vitaldb.net（免 key，CC BY 4.0）；`pip install vitaldb` | BIS/EEG 轨道见于 5,867/6,388 例 |
| 13 | RAMSES ICU cEEG | ⚫ | 无公开原始 EEG 仓储；注释在 github.com/jbernabei/ICU_EEG，代码 github.com/nathanielnyema/RAMSES；原始数据只能邮件联系作者 | 文档"Open"不成立 |
| 14 | NDA EEG Aggregates | 🟠 | nda.nih.gov（同 ABCD 流程），按 EEG experiment 结构过滤 | 这是访问路径而非单一数据集 |
| 15 | SzCORE | 🟢 | github.com/esl-epfl/szcore + epilepsybenchmarks.com/datasets | ⚠️ 是**基准框架**而非新数据集：聚合 CHB-MIT/TUH-Sz/Siena；2025 测试集私有 |
| 16 | I-CARE | 🟡 | physionet.org/content/i-care/2.1/（账号 + 点击许可 **CC BY-NC-SA 4.0 非商用**）；全量 1,020 例需 bdsp.io credentialed DUA | ⚠️ 18 导双极 **100 Hz**、32,712h 训练集（文档 19ch/200–512Hz/56,000h 错误）；非商用许可影响预训练合规 |
| 17 | HarMNqEEG | 🟡 | Synapse **syn26712979**（免费账号） | ⚠️ **只有跨谱张量+元数据，无原始 EEG 波形** — 不能用于波形预训练 |
| 18 | Vianney2026 (ds007358) | 🟢 | OpenNeuro ds007358（CC0）；EEGDash `EEGDashDataset(dataset="ds007358")` | ⚠️ 2,000 人/6,000 recordings 已核实；44–74ch（62 为主）@128/256Hz，276h；7,933 人项目的开放子集 |

### G.3 A.2 Sleep EEG — 下载方式

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | SLEEP Dataset | ⚫ | 无法识别的占位行 | 建议删除（或以 sleep-edfx / ISRUC 替代） |
| 2 | AHPHY-SLEEP | 🟢 | **ANPHY-Sleep**，OSF doi.org/10.17605/OSF.IO/R26FH 直接 zip | ⚠️ 名称拼写；29 人、83ch hdEEG @1kHz（非 ~50 人/varies） |
| 3 | DREAM | 🟢/🟠 | monash.edu/dream-database（登记册开放，DOI 10.26180/22133105）；各子数据集按源研究条款获取 | ⚠️ 505 人/2,643 次觉醒/20 研究（非 ~50 人） |
| 4–9 | SHHS / MrOS / WSC / CFS / SOF / CHAT | 🟠 | sleepdata.org/datasets/{shhs,mros,wsc,cfs,sof,chat}：账号 + 机构 DAUA（1–2 周）→ `nsrr download <ds>/polysomnography/edfs` | ⚠️ CHAT = 464 随机化儿童（非 ~1,000+）；SHHS EEG 为 C3-A2/C4-A1 @125Hz |
| 4 | BIDSleep | 🟡 | physionet.org/content/bidsleep-dataset/1.0.1/（ODC-BY） | ⚠️ **不含 EEG 波形** — 仅 Apple Watch 加速度/心率 + Dreem 标签；不可作 5ch EEG 数据 |
| 5 | DOD-H / DOD-O | 🟢 | **Zenodo** doi.org/10.5281/zenodo.15900394（dodh.zip 21.9GB + dodo.zip 36.2GB，MIT）；代码 github.com/Dreem-Organization/dreem-learning-open | ⚠️ 不在 PhysioNet |
| 6 | ISRUC-Sleep | 🟢 | sleeptight.isr.uc.pt 直接下载（免注册；cohort I 14.12GB / II 2.2GB / III 1.35GB）；NEMAR nm000111 | cohort I = 100 人 19ch @200Hz |

### G.4 A.3 Motor Imagery — 下载方式

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | BCI Competition IV-1 | 🟢 | bnci-horizon-2020.eu/database/data-sets (002-2014)；MOABB `BNCI2014_002` | ⚠️ **59ch**（非 64）；7 人 |
| 2 | BCI IV-2a | 🟢 | bnci-horizon-2020 (001-2014)；MOABB `BNCI2014_001` | 9 人 22ch @250Hz，5,184 trials |
| 3 | BCI IV-2b | 🟢 | bnci-horizon-2020 (003-2014)；MOABB `BNCI2014_003` | 9 人 3ch（C3/Cz/C4） |
| 4 | PhysioNet MI | 🟢 | physionet.org/content/eegmmidb/1.0.0/ | 109 人 64ch @160Hz |
| 5 | OpenBMI | 🟢 | GigaDB 10.5524/100542（匿名 Wasabi S3）；MOABB `Lee2019_MI/SSVEP/ERP` | 54 人 62ch @1kHz |
| 6 | High-Gamma | 🟢 | github.com/robintibor/high-gamma-dataset zip | 验证无误（14 人，4 名癫痫患者 128ch） |
| 7 | Cho2017 / Left-Right MI | 🟢 | GigaDB 10.5524/100295；MOABB `Cho2017` | ⚠️ **1 session**（非 5–6）；GigaDB 与 Kaggle 镜像同源，属同一数据 |
| 8 | WAY-EEG-GAL | 🟢 | kaggle.com/datasets/ugocupcic/way-eeg-gal（免费账号） | ⚠️ **与行 12 Grasp-and-Lift 重复** |
| 9 | Weibo 7-class | 🟢 | MOABB `Weibo2014`；Harvard Dataverse 10.7910/DVN/27306 | ⚠️ **~60ch @200Hz**（非 64@500） |
| 10 | Schirrmeister | ⚫ | 无独立数据集；大概率指 High-Gamma（robintibor） | 删除或并入行 6 |
| 11 | Kaya binary MI | 🟢 | figshare 10.6084/m9.figshare.3917698；MOABB `Kaya2018` | ⚠️ **19ch @200Hz**（非 64@1024） |
| 12 | Grasp-and-Lift | ⚫ | = WAY-EEG-GAL（行 8 重复） | 删除本行 |
| 13 | Upper Limb MI | 🟢 | OSF `osf.io/download/2wu68/` 等 per-file；MOABB `BCIComp2020UpperLimb` | 15 人 60ch @250Hz |
| 14 | Ofner upper limb | 🟢 | Zenodo 834976 + bnci-horizon-2020；MOABB `Ofner2017` | ⚠️ ~12,600 trials（非 ~63k）；61ch @512Hz |
| 15 | Zuo 2025 | 🟢 | figshare 28740260；MOABB `Zuo2025` | 30 人 30ch @500Hz |
| 16 | Stieger long-term | 🟢 | figshare 10.6084/m9.figshare.13123148（~377GB）；MOABB `Stieger2021` | ⚠️ gin.g-node 已死迁 figshare；62ch 记录/60ch 保留 |
| 17 | Zhou 2020 / ZJU | 🟢 | MOABB `Zhou2020`（Zenodo）；HF 镜像 `Perun-w/ZJU-MI-EEG` | 20 人 26ch @500Hz |
| 18 | BNCI2020_001 | 🟢 | bnci-horizon-2020 (001-2020)；MOABB | ⚠️ **45 人**（15 gel+15 water+15 dry），非 15 |
| 19 | Chang 2025 | 🟢 | figshare 28831730；MOABB `Chang2025` | 28 人 59ch @1kHz |
| 20 | Gao 2026 | 🟢 | figshare 10.6084/m9.figshare.30227503；MOABB `Gao2026` | 22 人 32ch @1kHz，10 类 |
| 21 | Cross-Environment MI (ds007221) | 🟢 | OpenNeuro ds007221；EEGDash 可流式 | 84 人 64–69ch @1kHz、1,265 recordings/135h 已核实 |

### G.5 A.4 Emotion / Affect — 下载方式

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | DEAP | 🟡 | eecs.qmul.ac.uk/mmv/datasets/deap/download.html（zip+密码回执） | 32 人 32ch @512→128Hz |
| 2 | DREAMER | 🟢/🟡 | datamaster2.ntu.edu.sg/DREAMER.zip；镜像 Zenodo 546113、Kaggle | 23 人 14ch EPOC @128Hz |
| 3 | MAHNOB-HCI | 🟠 | project 站可申请账号（人工审批，常无响应） | ⚠️ 30 人 32ch @256Hz；服务器不稳定 |
| 4 | HCI-Tagging | ⚫ | mahnob-db.eu/hci-tagging 服务器已死（connection reset），无镜像 | 无法获取 |
| 5–9 | SEED / SEED-IV / SEED-V / SEED-FRA / SEED-GER | 🟠 | bcmi.sjtu.edu.cn 上传签署 license（G.1）；镜像 figshare 10.6084/m9.figshare.5399596（SEED 6 session）/ 11470185（SEED-IV） | ⚠️ SEED-FRA/GER 各 **8 人**（非 20）；SEED-V 20 人 |
| 5 | MPED | 🟠 | form.jotform.com/211133430863140 或邮箱申请（moderate demand） | ⚠️ 62ch @1kHz（非 1000ch！表格笔误） |
| 6 | AMIGOS | 🟠 | www.eecs.qmul.ac.uk/mmv/datasets/amigos/download.html license 表单 | 40 人 14ch @128Hz |
| 7 | ASCERTAIN | 🟠 | email verma@iiitd.ac.in 申请 | ⚠️ **58 人**（非 100） |
| 8 | EmoEEG-MC | 🟢 | figshare 10.6084/m9.figshare.29152022；HF `aspiring0/EmoEEG-MC` | ⚠️ **60 人**（非 40） |
| 9 | Enterface'06 | ⚫ | enterface.net 403 / filehost 404；无镜像 | 无法获取 |
| 10 | eNTERFACE'05 | ⚫ | lix.polytechnique.fr/~dritman/enterface05.htm 链接失效 | 无法获取 |
| 11 | 4DFED | 🟠 | pan.olsztyn.pl/4dfed.html 在线申请 | ⚠️ **60 人 63ch @1kHz**（非 40/32/512） |
| 12 | Emotiv 8-channel | ⚫ | 无匹配的命名数据集；Emotiv 数据见 github.com/Emotiv/emotiv-eeg-datasets 索引 | — |
| 13 | OpenNeuro affective EEG aggregate | 🟢 | 逐 dsXXXXXX 下载（G.1） | 聚合行，非数据集 |
| 14 | MEND | 🟡 | ieee-dataport.org/documents/mend-emotion-recognition（免费 IEEE 账号） | 50 人 64ch @250Hz |
| 15 | FACED | 🟡 | Synapse **syn50614194** | 123 人 32ch @250Hz |
| 16 | DENS | 🟢 | datadryad.org/dataset/doi:10.5061/dryad.63xsj3vfd | ⚠️ **40 人 128ch**（非 20/64） |
| 17 | CEEA | ⚫ | 搜索中英文均无此数据集；CE-HS-D 音频库无 EEG | 疑似编造 |
| 18 | SJTU BCMI aggregate | — | 同行 5–9，同站申请 | 指路行 |

### G.6 A.5–A.10 (ERP / Cognitive / Resting / Language / Visual / Auditory) — 下载方式

**A.5 Event-Related Potentials**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | BCI-NER Challenge | 🟢 | sites.google.com/view/bci-ner（或 dataverse.tdl.org doi:10.18738/T8/OONERN 直接下载） | ⚠️ 26 人 56ch（文档一致）；ErrP/P300 |
| 2–4 | bi2014b / bi2015a / bi2015b (Brain Invaders) | 🟢 | Zenodo 192686 / 192687 / 594576；MOABB `BI2014b/BI2015a/BI2015b` | 一致 |
| 2 | ERP Core | 🟢 | OSF **osf.io/thsqg**（免注册直链） | ⚠️ 40 人 30ch @1,024Hz（非 32–64/500Hz） |
| 3 | Nencki-Symfonia | 🟢 | OpenNeuro **ds004621** | ⚠️ 42 人 **127–128ch**（非 64） |
| 4 | Impedance Data | ⚫ | Google Drive 私有；原始链接失效 | 无法获取 |
| 5 | PURSUE 系列 (ds007096/007137/007139/007052/007056/007069) | 🟢 | OpenNeuro 六个 accession（均 CC0）；EEGDash 有 canonical alias（如 `Couperus2017`） | 32ch @500Hz 已核实；每范式 281–294 人；N170/N2pc/LRP-ERN/N400/P300/MMN 全覆盖 |

**A.6 Cognitive Tasks**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Face vs House | 🟢 | Stanford PURL purl.stanford.edu/xd109qh3109 | ⚠️ **ECoG 皮层下网格**（7 名癫痫患者），不是 scalp EEG——归类错误 |
| 2 | SADT Driving | 🟢 | figshare 10.6084/m9.figshare.12923264（27 人）/ 10.6084/m9.figshare.20052827（60 人预剪辑版） | ⚠️ 实为 **30–64ch**；27 人原始 + 60 人扩充 |
| 3 | Working Memory Filtering | ⚫ | OSF 无匹配数据集 | 疑似编造 |
| 4 | CDA Working Memory | ⚫ | OSF 无独立数据集；CDA 任务在 ERP Core（osf.io/thsqg）内 | 指向 ERP Core |
| 5 | Gambling Task (~100 subj OSF) | ⚫ | OSF 无匹配；最接近为 OSF osf.io/65x4v（500 人 reward positivity） | 未验证 |

**A.7 Resting State**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | TxState Resting | 🟢 | Texas Dataverse doi:10.18738/T8/ANS9Q1（重定向 Zenodo 10.5281/zenodo.13901247） | ⚠️ **与行 3 Resting State EEG 为同一数据集**（72ch）；建议去重 |
| 2 | SPIS Resting State | 🟢 | OpenNeuro ds003061（TMS-EEG/SPIS）或 NEMAR 镜像 | 10 人预 SART 静息 |
| 3 | Resting State EEG | 🟢 | dataverse.tdl.org doi:10.18738/T8/ANS9Q1 | 同行 1 |
| 4 | BIDS EEG Meditation | 🟢 | Zenodo 10.5281/zenodo.2536267（meditation 20 人） | 验证无误 |
| 5 | Lifespan Resting ds005385 | 🟢 | OpenNeuro ds005385 | 一致（重复于 A.1 行 9） |
| 6 | Iowa PD resting (ds008768) | 🟢⚠️ | OpenNeuro ds008768（CC0） | ⚠️ **作者 2026-10-02 置顶警告：内部验证中，暂停使用**；312 人（202 PD/110 HC）双 session 纵向，含 MoCA/UPDRS/LEDD 表型；与 ds008875 同实验室、疑似部分重叠（见 §A.7 注） |
| 7 | Iowa PD/DBS resting (ds008875) | 🟢 | OpenNeuro ds008875（CC0） | 252 人（156 PD/78 HC/18 DBS）单 session；⚠️ README 残留发布前检查清单，元数据未完工；与 ds008768 不可跨 ID 去重 |
| 8 | COVID-19 survivors (ds009198) | 🟢 | OpenNeuro ds009198 | ⚠️ **ds008082/ds007823 为同一队列的重复 accession**——只计一次 |

**A.8 Language / EEG-to-Text**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Le Petit Prince HK | 🟢 | OpenNeuro **ds004718** | ⚠️ **52 人粤语**自然叙事 fMRI+EEG；EEG 子集部分人 |
| 2 | ZuCo | 🟢 | OSF **osf.io/q3zws**（ZuCo 1.0 + 2.0） | 12+18 人 128ch @500Hz |
| 3 | ChineseEEG | 🟢 | OpenNeuro **ds004952** | ⚠️ **10 人**（非 20）；128ch @1kHz |
| 4 | ChineseEEG-2 | 🟢 | **ScienceDB** doi:10.57760/sciencedb.07635（不在 OpenNeuro） | 12 人朗读+被动听 |
| 5 | Chisco | 🟢 | OpenNeuro ds005170 | ⚠️ **5 人**（非 ~20）；母语西班牙语自然阅读 |
| 6 | Kara-One | 🟢 | cs.torontomu.ca/karaone 直接 zip | ⚠️ 14 人 **@1kHz**（非 500Hz） |
| 7 | Inner Speech (Nieto) | 🟢 | OpenNeuro **ds003626**；MOABB `Nieto2022` | ⚠️ 10 人 128ch @1,024Hz；4 方向词×3 条件（非"inner speech vowels"） |
| 8 | ChineseInnerSpeech (ds008809) | 🟢 | OpenNeuro ds008809 | 20 人 63ch @1kHz；ses-audio + ses-visual 双模态 session 已核实 |

**A.9 Visual Stimulus**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1a | THINGS-EEG2 | 🟢 | OSF `osf.io/3jk45/` | 10 人 64ch @1kHz，16,740 图 |
| 1b | THINGS-EEG | 🟢 | OpenNeuro ds003825 | ⚠️ **63ch**（非 128）；50 人 |
| 1 | SEED-DV | 🟠 | bcmi.sjtu.edu.cn license 申请（同 SEED 系列） | ⚠️ **15 人**（非 ~30）；4 类+neutral |
| 2 | MNIST Brain Digits | 🟡 | mindbigdata.com/opendb（ODbL）；HF `DavidVivancos/MindBigData2022` | 1 人多设备 |
| 3 | EEG-ImageNet | 🟢 | github.com/Promise-Z5Q2SQ/EEG-ImageNet-Dataset；OSF `osf.io/xh5zd` | ⚠️ 6 人 128ch **@1kHz**（非 500Hz）；40 类 |
| 4 | MAMEM SSVEP | — | = PhysioNet mssvepdb（见 G.8） | ⚠️ 重复行；实际 **11 人 256ch**（MAMEM3 为 14ch@128Hz） |
| 5 | FOODEEG (ds007012) | 🟢 | OpenNeuro ds007012 | 117 人 64ch @500Hz |

**A.10 Auditory Stimulus**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | OpenMIIR | 🟢 | github.com/sstober/openmiir（git clone，CC0） | 一致 |
| 2 | NMED-T/H/M/E/RP | 🟡 | expt.ucsd.edu/nmed 注册；OSF osf.io/g23fh | ⚠️ 仅 T(20人128ch)/H(48人125ch) 公开；**M/E/RP 不存在** |
| 3 | Auditory EEG | 🟢 | physionet.org/content/auditory-eeg/1.0.0/ | ⚠️ 20 人 64ch @8kHz 听力学研究 |
| 4 | MUSIN-G | 🟢 | OpenNeuro **ds003774** 或 Zenodo 10.5281/zenodo.14875420 | 一致 |
| 5 | Affective Music | 🟢 | OpenNeuro ds002721 | ⚠️ **31 人 19ch**（非 ~20/64） |
| 6 | 3M-CPSEED (ds006465) | 🟢 | OpenNeuro ds006465 | 20 人 32ch @500Hz；ses-1..4 多 session，拼音 overt/silent/imagined |

### G.7 A.11–A.12 (Clinical / Low-Resolution) — 下载方式

**A.11 Clinical EEG**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | TUH EEG | 🟡 | 同 G.2 行 4（rsync over SSH） | v2.0.2=26,846 条 |
| 2 | Siena Scalp | 🟢 | physionet.org/content/siena-scalp-eeg/1.0.0/ | 一致 |
| 3 | CHB-MIT | 🟢 | physionet.org/content/chbmit/1.0.0/；NEMAR nm000110 | 一致 |
| 4 | ADHD Dataset (NDA) | ⚫ | NDA 中无 ~300 人/32ch ADHD EEG collection；ADHD-200 是 fMRI | 需具体 NDA collection 编号，否则无法获取 |
| 5 | Epilepsy pre/post-surgical | ⚫ | 无可识别语料（HFO 标注的术前/术后对比集不存在公开版） | 聚合行 |
| 6 | Cognitive Decline (INSPECDS) | 🟢 | Mendeley 10.17632/wttpypkctg.2 | ⚠️ **325 人**（非 ~100）；且为派生数据非原始 EEG |
| 7 | Parkinson's ds002778 | 🟢 | OpenNeuro ds002778 | ⚠️ **31 人**（非 ~50） |
| 8 | Alzheimer's/FTD ds006036 | 🟢 | OpenNeuro ds006036（photic-stim）；静息用 **ds004504** | ⚠️ 88 人但为**间歇光刺激**非静息；静息版是 ds004504 |
| 9 | Stroke Rehabilitation | ⚫ | 无 ~100 人聚合语料；仅有零散 figshare/Zenodo 再托管 | 聚合行 |
| 10 | UCI EEG Alcoholism | 🟢 | archive.ics.uci.edu/dataset/121/eeg+database 直接 zip | 一致（122 人 64ch @256Hz） |
| 11 | EPILEPSIAE | 🔴 | **付费**：Campus Technologies Freiburg epilepsy-database.eu（€2,500/25 例起） | ⚠️ 原站已死；275 例 scalp+iEEG |
| 12 | TMS-EEG aggregated | ⚫ | 无 50–100 人聚合集；可用 FieldTrip 单人教程数据或 NEMAR nm001317（24 人） | 聚合行 |
| 13 | Chinese Hospital Archives | ⚫ | 无公开途径（文档自承"not public"） | 推测行 |
| 14 | VA/TBI EEG | ⚫ | 无公开途径 | 推测行 |
| 15 | Japanese AIST Sleep | ⚫ | 不存在公开 AIST 睡眠 EEG 语料 | 疑似编造 |
| 16 | CNEP Chinese Neonatal | ⚫ | 无此语料；真实替代：CHSZ（Zenodo 10.5281/zenodo.19333249，27 患儿）、赫尔辛基新生儿集 | 疑似编造 |
| 17 | CAUEEG | 🟠 | github.com/ipis-mjkim/caueeg-dataset — **须提交伦理委员会审批表**，审核后邮件发链接+密码 | ⚠️ **非 Open**；1,155 人 19ch @200Hz 数字正确 |
| 18 | OpenNeuro Clinical ds004504+ds003490 | 🟢 | OpenNeuro ds004504（88 人 AD/FTD/HC 静息）+ ds003490（25 PD+25 HC oddball 60ch） | 一致 |
| 19 | MODMA | 🟠 | modma.lzu.edu.cn/data/application：打印签署 EULA 上传，审核后发凭证；镜像 UK ReShare 854301 | 一致（24 MDD+29 HC @128ch） |
| 20 | Juvenile offenders (ds006923) | 🟢 | OpenNeuro ds006923 | 140 人 128ch @128Hz 已核实（EGI 低采样） |
| 21 | PD mortality (ds007020) | 🟢 | OpenNeuro ds007020 | 94 人 63–64ch @500Hz |
| 22 | CLN3/Batten (ds008896) | 🟢 | OpenNeuro ds008896 | 95 人含 NIH 对照 |
| 23 | Laser pain (ds005280 系列) | 🟢 | OpenNeuro ds005280（+ds005284–93 同批 accession） | 223 人 64ch @1kHz/99h 已核实；⚠️ 同批多 accession 命名隐晦，去重后计数 |
| 24 | PD resting+walking (ds007526) | 🟢 | OpenNeuro ds007526 | 144 人 65ch @250Hz |
| 25 | ValidPain2 (ds008115) | 🟢 | OpenNeuro ds008115 | 180 人术中痛觉指数 |

**A.12 Low-Resolution EEG**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Muse Headband various | ⚫ | 无统一 Muse 语料；零散件：ds001787、MindBigData Muse 子集（1 人） | 设备类别而非数据集 |
| 2 | MindBigData | 🟢 | mindbigdata.com/opendb/index.html；HF 镜像 | 一致（1 人 120 万 trials） |
| 3 | NeuroSky MindWave | ⚫ | ~30 人 Kaggle 语料不存在；MindWave 真实数据仅 MindBigData MW 子集（1 人） | 未验证 |
| 4 | OpenBCI Ganglion | ⚫ | 官方唯一数据 github.com/openbci-archive/Ganglion-Prototype-Data（**1 人**测试数据） | 疑似编造 |
| 5 | Emotiv EPOC | ⚫ | 无统一语料；索引 github.com/Emotiv/emotiv-eeg-datasets（如 GAMEEMO 28 人） | 设备类别而非数据集 |
| 6 | EEGNet Motor Imagery | ⚫ | Kaggle 无此名数据集；均为 eegmmidb/BCI IV-2a 再上传 | 疑似编造——直接用 eegmmidb |
| 7 | Steinfeld BCI | ⚫ | 三处检索无此人名数据集；3ch@250Hz MI 特征实为 **BCI IV-2b**（BNCI 2014-003/004） | 疑似编造/误引 |
| 8 | Bonn Seizure | 🟡 | 原站已死；镜像 eeg.neurokinetikz.com/datasets/bonn 或 Kaggle/GitHub 再上传 | ⚠️ A/B 集=5 名健康人，C/D/E=5 名患者（非"5 subjects"总计） |
| 9 | PhysioNet Sleep-EDF | 🟢 | physionet.org/content/sleep-edfx/1.0.0/ | 一致（197 条记录） |
| 10 | Sleep Cassette | — | 同上 sleep-edfx 的 SC 文件 | ⚠️ **与行 9 重复**（SC=153 条/78 人是其子集） |
| 11 | SHHS | 🟠 | sleepdata.org/datasets/shhs DAUA；或 credentialed physionet.org/content/shhpsgdb/ | ⚠️ **6,441 人**（非 5,000+） |
| 12 | MESA Sleep | 🟠 | sleepdata.org/datasets/mesa DAUA | ⚠️ **2,237 人 @256Hz**（非 2,000/200Hz） |
| 13 | DREAM Monash | 🟢 | monash.edu/dream-database 开放登记 | ⚠️ **505 人/20 研究**（非 18 人！） |
| 14 | Neonatal EEG Shellhaas | ⚫ | 无任何公开 Shellhaas 数据集、仓储或申请表 | 疑似编造 |
| 15 | Helsinki Neonatal | 🟢 | Zenodo 10.5281/zenodo.2547147 | ⚠️ **79 新生儿 19ch**（非 39 人/8ch） |
| 16 | Intra-op EEG anesthesia | ⚫ | 无公开途径 | 推测行 |


### G.8 A.13 MOABB Benchmark — 下载方式

> **全表统一下载方式**：`pip install moabb` → `from moabb.datasets import X; X().get_data()`，自动下载并缓存至 `~/mne_data`（可用 `MNE_DATASETS_<SIGNIFIER>_PATH` 覆盖）。全部 103 个类已确认存在于 PyPI 发布版 **moabb 1.7.2**（用类定义 grep 验证，非仅 develop 分支）。零编造。下表只列**来源宿主**与**核查修正**；未列修正者即文档与 MOABB 1.7.2 元数据一致。
>
> ⚠️ **重要背景**：A.13 表格数字抄自 MOABB 1.7.2 的 `summary_*.csv`，其中若干错误是 **MOABB 元数据自身的 bug**（develop 分支已部分修复），并非文档编造。仅在有原始文献/宿主页面佐证时标注"修正"。

**Motor Imagery (37 rows)**

| Dataset | 宿主 | 核查修正 |
|---|---|---|
| Stieger2021 | figshare 13123148（~377GB） | ⚠️ G-Node 已死；62ch 记录/60 保留（非 64） |
| Cho2017 | GigaDB 100295 | ⚠️ **1 session**（非 5–6）；与 A.3 行 7 重复 |
| Lee2019_MI | GigaDB 100542 | 一致 |
| Dreyer2023A/B/C | OSF osf.io/8tdk5 | 87 人 27ch @512Hz |
| Yang2025 | figshare 22671172 | ⚠️ 2C(51人)+3C(11人)两变体，"62/3-class"混淆 |
| Zuo2025 | figshare 28740260 | 一致 |
| Ma2020 | Harvard DVN/RBN3XG | ⚠️ **@1kHz**（非 200Hz）；62ch 保留 |
| Jeong2020 | Zenodo 19021436 | ⚠️ MOABB 重采样 2500→**1000Hz** |
| Forenzo2023 | KiltHub CMU 23677098 | 一致 |
| Chang2025 | figshare 28831730 | 一致 |
| Gao2026 | figshare 30227503 | 一致 |
| TrianaGuzman2024 | OpenNeuro ds005342 | 一致 |
| Zhou2020 | Zenodo + HF 镜像 | 非 Zhou2016（4 人 graph-feedback） |
| Rozado2015 | Harvard DVN/28932 | 一致 |
| Brandl2020 | TU Berlin depositonce 11303/10934.2 | 一致 |
| Wairagkar2018 | researchdata.reading.ac.uk/117 | 一致 |
| GrosseWentrup2009 | Zenodo 1217449 | 一致 |
| Ofner2017 | Zenodo 834976 + BNCI | ⚠️ ~12,600 trials（非 ~63,000） |
| Weibo2014 | Harvard DVN/27306 | 一致 |
| BNCI2014_001 | bnci-horizon-2020 | ⚠️ 5,184 trials（非 ~6,220）= BCI IV-2a |
| BNCI2015_001 | bnci-horizon-2020 | session/trials 版本间有争议 |
| BNCI2014_004 | bnci-horizon-2020 | trials 版本间有争议 |
| Shin2017A/B | doc.ml.tu-berlin.de/hBCI（GPL 勾选） | ⚠️ **36 fNIRS ch**（非 30） |
| Liu2024 | figshare 21679035 | ⚠️ **47 人**（非 50） |
| Kumar2024 | Zenodo 10694880 | 一致 |
| Yi2025 | figshare 24123303 | ⚠️ **@1kHz**（非 250Hz） |
| Liu2025 | Zenodo 18987384 | ⚠️ **1 session/2,160 trials**（非 3/8,640） |
| GuttmannFlury2025_MI | Zenodo 18970793 | sessions 2（1–3）非固定 3 |
| HefmiIch2025 | figshare 28955456 | ~2,940 trials |
| AguileraRodriguez2025 | Mendeley 57g8z63tmy | 一致 |
| BNCI2020_001 | bnci-horizon-2020 | ⚠️ **45 人**（15/电极类型） |
| BNCI2024_001 | bnci-horizon-2020 | ⚠️ **手写/认知数据集**（a,d,e,f,j,n,o,s,t,v 10 字母），非 MI；60ch @500Hz |
| BNCI2025_001 | lampx.tugraz.at/~bci/database/001-2025 | ⚠️ **60ch**（非 64） |
| Tavakolan2017 | Zenodo 18967205 | 一致 |
| Kaya2018 | figshare 3917698 | 一致（19ch@200Hz） |
| BCIComp2020UpperLimb | OSF per-file | 一致 |

**P300 / ERP (26 rows)**

| Dataset | 宿主 | 核查修正 |
|---|---|---|
| Lee2019_ERP | GigaDB 100542 | 与 Lee2019_MI/SSVEP 同 54 人 |
| BNCI2015_009 | bnci-horizon-2020 | ⚠️ **60ch/1 session**（非 62/2） |
| Mainsah2025_Q/R/A–P/S1/S2 | PhysioNet bigp3bci/1.0.0 | ⚠️ Q 是 **3 sessions**（非 1）；18 子集 5–36 人 |
| GuttmannFlury2025_P300 | Zenodo 18978288 | ch 数 66(1.7.2) vs 62(develop) |
| Lee2021Mobile_ERP | OSF osf.io/r7s9b | 一致 |
| Zheng2020 | figshare 12824771 | 一致 |
| EPFLP300 | documents.epfl.ch/groups/m/mm/mmspg/www/BCI/p300/ | ⚠️ bci.epfl.ch 已死，用文档镜像 |
| Sosulski2019 | freidok.uni-freiburg.de/data/154576 | ⚠️ **60 sessions**（subj1 80），非 1 |
| Cattan2019_VR | Zenodo 2617085 | 一致 |
| BNCI2015_010 | bnci-horizon-2020 | ⚠️ **@200Hz**（非 1kHz） |
| BNCI2014_009 / BNCI2015_003 | bnci-horizon-2020 | 一致 |
| Kojima2024B | Harvard DVN/1UJDV6 | 一致 |
| Huebner2017/2018 | Zenodo 192684 / 5831879 | 一致 |
| Simoes2020 | Zenodo 19005186 | 一致 |
| Speier2017 | Harvard DVN/PHHHB6 | 一致 |
| Chailloux2020 | OpenNeuro ds003190 | 一致 |
| RomaniBF2025ERP | Zenodo 17225966 | 一致 |
| BNCI2016_002 | doc.ml.tu-berlin.de/bbci/BNCIHorizon2020-EmergencyBraking | 刹车 ERP；ch 数版本争议 |
| BNCI2020_002 | bnci-horizon-2020 | 一致 |
| BCIComp2020WalkingERP | OSF per-file | 一致 |
| Lee2024_TV/DL/EL/BS/AC | github.com/jml226/Home-Appliance-Control-Dataset | 5 变体 10–30 人 |
| Zhang2025 | figshare 27201003 | 一致 |
| Kaneshiro2015 | purl.stanford.edu/bq914sc3730 | ⚠️ **51,840 trials**（非 5,184） |

**SSVEP (16 rows)**

| Dataset | 宿主 | 核查修正 |
|---|---|---|
| Liu2020BETA | bci.med.tsinghua.edu.cn/upload/liubingchuan | 70 人 64ch @250Hz 40 类 |
| Liu2022EldBETA | figshare 18032669 | 100 人 @1kHz 老年 |
| Lee2019_SSVEP | GigaDB 100542 | 一致 |
| Kim2025BetaRange | figshare 28806815 | 一致 |
| Dong2023 | Zenodo 18847318 | 一致 |
| Wang2016 | bnci-horizon-2020 + thubci.com 镜像 | ⚠️ **35 人**（非 34） |
| Han2024Fatigue | Zenodo 10507229 | 一致 |
| GuttmannFlury2025_SSVEP | Zenodo 18971758 | ch 数版本争议 |
| Lee2021Mobile_SSVEP | OSF osf.io/r7s9b | ⚠️ subj24 无 SSVEP → 实 **23 人** |
| MAMEM1/2/3 | archive.physionet.org/physiobank/database/mssvepdb | ⚠️ 各 **11 人**（非 10）；MAMEM3 **5 类**（非 4） |
| Nakanishi2015 | github.com/mnakanishi/12JFPM_SSVEP | ⚠️ **10 人**（非 9） |
| Chen2017SingleFlicker | Zenodo 580485 | 一致 |
| Kalunga2016 | Zenodo 2392979 | 一致 |
| Wang2021Combined | Zenodo 18873228 | ch 31 vs 32 版本争议 |

**CVEP / EEG-fNIRS / Imagined Speech / Workload (17 rows)**

| Dataset | 宿主 | 核查修正 |
|---|---|---|
| Thielen2021 | public.data.ru.nl/dcc/DSC_2018.00122_448_v3 | 30 人 @512Hz 20 类 |
| MartinezCagigal2023Pary/Checker | uvadoc.uva.es/handle/10324/70945 + /70973 | 一致 |
| Thielen2015 | public.data.ru.nl/dcc/DSC_2018.00047_553_v3 | 12 人 @2,048Hz 36 类 |
| CastillosCVEP40/100, BurstVEP40/100 | Zenodo 8255618 | ch 32 vs 28 版本争议 |
| Shin2017A/B (fNIRS) | doc.ml.tu-berlin.de/hBCI `fnirs=True` | ⚠️ 36 fNIRS ch（重复 MI 行） |
| Nieto2022 | OpenNeuro ds003626 | ⚠️ **4 方向词×3 条件**（非"4 元音"） |
| Nguyen2017_V/S/L/SL | Zenodo 19502794 | 一致 |
| Pressel2016 | Zenodo 19502780 | 一致 |
| Cattan2019_PHMD | Zenodo 2617085 | 一致 |
| Hinss2021 | Zenodo 5055046 | ch/session 版本争议 |
| Rodrigues2017 | Zenodo 2348892 | subj 20 vs 19 版本争议 |

### G.9 A.14 MEG / A.15 fNIRS — 下载方式

**A.14 MEG**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Cam-CAN MEG | 🟠 | camcan-archive.mrc-cbu.cam.ac.uk/projects/camcan/request 申请表（**学生须导师代申**）→ 邮件审批 → SFTP/FTP（CC700/CC280 Raw MEG） | ⚠️ 非即时"open (reg)"；实际 MEG 处理 ~623 人（repo 656）；306ch VectorView @1kHz 正确 |
| 2 | HCP MEG (Young Adult) | 🟡 | db.humanconnectome.org 注册+接受 Open Access Terms → Aspera 下载（~20TB）；`s3://hcp-openaccess` 匿名访问**已失效（403）** | ⚠️ 名为 HCP **MEG** 非"MEP"；95 人有 MEG（~50 完成全协议，MEG2 release 67 人）|
| 3 | HCP Development MEG | ⚫ | **不存在**——HCP-D 从未采 MEG（NDA Collection #2846 仅 sMRI/rs-fMRI/task-fMRI/dMRI，655 人） | **编造行，建议删除** |
| 4 | ds000117 | 🟢 | OpenNeuro ds000117 匿名 S3 | ⚠️ 16 人+emptyroom；EEG(70ch) 在同一 FIF 内与 MEG 同步采集，fMRI 分开session |
| 5 | MNE Sample | 🟢 | `python -c "import mne; mne.datasets.sample.data_path()"` 首次调用下载 ~1.5GB | ⚠️ 不内置于 pip 包；1 人 306 MEG+60 EEG @600.6Hz |
| 6 | OpenNeuro MEG aggregate | 🟢 | openneuro.org/search/modality/meg；GraphQL `openneuro.org/crn/graphql` 计数 | ⚠️ 现有 **70 个 MEG 数据集 ~1,779 人**（文档"~15 集/~200 人"严重过时） |
| 7 | LPP-MEG / LittlePrince 系列 (ds007523/007524/009126/009109) | 🟢 | OpenNeuro 各 accession（CC0） | 已核实：ds007523 = 58 人 346ch @1kHz/95h；ds007524 = 50 人/64h；⚠️ ds009126/ds009109 重复 accession 只下一套 |
| 8 | Suicide-risk MEG (ds008894) | 🟢 | OpenNeuro ds008894 | 43 人死亡相关注意偏向 |
| 9 | Epilepsy MEG+MRI (ds008462) | 🟢 | OpenNeuro ds008462 | 38 人耐药性癫痫 |
| 10 | MEG-SCANS (ds006468) | 🟢 | OpenNeuro ds006468 | 24 人 341–372ch @1kHz/22h 已核实；故事/chirp/噪声语音 |
| 11 | OPM-FACE (ds005107) | 🟢 | OpenNeuro ds005107 | 21 人 65ch OPM @1kHz/32h 已核实；可穿戴 OPM-MEG 验证集 |
| 12 | HAD-MEEG (ds007353) | 🟢 | OpenNeuro ds007353 | 32 人 **同步 409ch MEG + 64ch EEG**（@1.2k/1kHz，45h）——EEG↔MEG 对齐验证首选 |

**A.15 fNIRS**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Shin2017A | 🟢 | doc.ml.tu-berlin.de/hBCI 勾选 GNU 条款直接下载（免注册）；NEMAR nm000267 镜像；MOABB `Shin2017A(fnirs=True)` | ⚠️ **36 fNIRS ch @12.5Hz** + 30 EEG ch @200Hz（文档"30 optodes/10Hz"混淆了 EEG 参数） |
| 2 | Shin2017B | 🟢 | 同上；NEMAR nm000268 | 同上 |
| 3 | OpenFNIRS aggregate | 🟢 | openfnirs.org/data/（~16 个数据集的链接目录，各自跳转 Zenodo/OpenNeuro/figshare）；更大聚合：OpenNeuro NIRS filter **32 数据集 ~1,392 人** | ⚠️ 16 项非 ~20；站点标注"历史保留"，新数据应存 OpenNeuro |
| 4 | Liu2020BETA-fNIRS | ⚫ | **不存在**——BETA 是纯 EEG SSVEP（64ch/70 人/40 目标，NEMAR nm000129） | **编造行，建议删除** |
| 5 | fNIRS during walking | ⚫ | 无统一集合；真实单件：NEMAR nm001056（帕金森步态冻结 44 人）、OpenNeuro ds008544（移动光学成像 39 人）、nm000320（外骨骼行走 MI） | 聚合行无法验证 |
| 6 | Kernel TD-fNIRS (ds009191) | 🟢 | OpenNeuro ds009191（CC0） | 已核验：480 人 × 6 sessions × 14 任务，whole-head TD-fNIRS；出处 Kernel Inc.，bioRxiv 10.64898/2026.06.02.729404（论文用 302 人子集）；迄今最大公开 fNIRS 语料 |
| 7 | InterGenSynch (ds008192) | 🟢 | OpenNeuro ds008192 | 122 人跨代超扫描绘画 |
| 8 | InclusionStudy (ds006377) | 🟢 | OpenNeuro ds006377 | 115 人 52ch @~10.17Hz 运动任务已核实 |
| 9 | Cambridge resting fNIRS (ds007714/007719) | 🟢 | OpenNeuro 两 accession | 64+65 人静息 |
| 10 | Whole-Head Cocktail Party (ds007738) | 🟢 | OpenNeuro ds007738 | 38 人全头听觉注意 |
| 11 | HD-DOT 系列 (ds007816/007473/007463) | 🟢 | OpenNeuro 各 accession | 各 5–8 人，高密度漫射光学层析验证 |

### G.10 B. ECoG / sEEG / iEEG — 下载方式

**B.1 DANDI Archives**（统一：`pip install dandi && dandi download DANDI:<id>`；draft-only 加 `@draft`；全部🟢开放免注册）

| # | DANDI ID | 摩擦 | 核查修正 |
|---|---|---|---|
| 1 | 000055 AJILE12 | 🟢 | ⚠️ 12 人 845GB 确认，但任务是**自然上身运动+姿态追踪**（55 天），**无语音成分** |
| 2 | 000623 iEEG+fMRI movie | 🟢 | ⚠️ **16 名 iEEG**（共 20 人）；fMRI 为 11 人**术前**扫描，**非与 iEEG 同步** |
| 3 | 000574 Scalp+iEEG verbal WM | 🟢 | 一致：9 人同步 scalp+depth（107 GB） |
| 4 | 000465/000554 PtNRGrids | 🟢 | ⚠️ **大鼠**桶状皮层 1,024ch（4 只动物，129GB）——非人类、非 ~30 人；两个 ID 内容重复 |
| 5 | 000673 Hippocampal WM PAC | 🟢 | 一致：36 人（Rutishauser，Nature 2024） |
| 6 | 000397 Human Neuropixels | 🟢 | ⚠️ 仅 draft：`DANDI:000397@draft`；3 人急性术中确认 |
| 7 | 000950 FALCON H2 | 🟢 | ⚠️ 1 人（T5, BrainGate2）**两块 96ch Utah = 192ch**（非 96） |
| 8 | 000954 FALCON H1 | 🟢 | ⚠️ 仅 draft 且标记 Invalid；**Pittsburgh 试验（NCT01894802）非 BrainGate2** |
| 9–10 | 001211 / 001543 Mouse | 🟢 | 一致：小鼠数据（2.19TB draft / 6.81TB），勿入人源池 |
| 10 | 001616 SUMMER movie single-neuron | 🟢 | 29 名患者 2,286 个单神经元，83 分钟电影；迄今最大自然刺激人单神经元集 |

**B.2 OpenNeuro iEEG**（全部🟢：`aws s3 sync --no-sign-request s3://openneuro.org/dsXXXXXX` 或 DataLad）

| # | ID | 核查修正 |
|---|---|---|
| 1 | ds004752 | 一致：15 人 iEEG+scalp 同步 verbalWM（11 GB） |
| 2 | ds005574 | 一致：9 人 Podcast ECoG（6.1 GB） |
| 3 | ds004194 | 一致：14 人视觉 ECoG（8.4 GB） |
| 4 | ds006519 | 一致：21 人皮层刺激运动（1.1 GB） |
| 5 | ds005169 | 一致：20 人视觉效应（4.3 GB） |
| 6 | ds004703 | 一致：10 人被动语音 sEEG（13.3 GB） |
| 7 | ds005670 | 一致：2 人静息（743 MB） |
| 8 | ds004944 | ⚠️ **22 人**（3–34 岁，非 ~5）术中 ECoG（473 MB） |
| 9 | ds004993 | 一致：3 人 movietrailers/timit（320 MB） |
| 10 | ds006910 | 已核实：121 人 384 recordings/130h @1kHz，听觉命名，MNI-305 坐标（Asano/Kochi 组） |
| 11 | ds006914 | 已核实：110 人 @1kHz 图片命名；⚠️ EEGDash 时长字段异常（0.7h），以 OpenNeuro 为准 |
| 12 | ds007118/007119/007120 | 已核实：iEEG NREM 睡眠 HFA 三部合计 103+65+65 人、~128h @1kHz；三部受试者不重叠 |
| 13 | ds006254 | CCEP 30 人 |
| 14 | ds005448 | STReEF 13 人 @2,048Hz（EEGDash 核实） |
| 15 | ds007095 | RNS 门诊癫痫 8 人 2ch 长程（6019 recordings/155h） |

**B.3 Other Sources**

| # | Source | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | IEEG.org | 🟠 | main.ieeg.org/?q=user/register 申请（机构联系人+用途+DUA）→ `pip install ieegpy` **仅流式访问**，不支持整库批量下载 | ⚠️ "Open (portal)"不准确 |
| 2 | CRCNS | 🟡 | crcns.org/request-account 免费注册接受条款；部分集需 PI 额外许可 | ⚠️ **无 Freiburg ECoG 集**；iEEG/ECoG 实为 ieeg-1/tes-1/mc-1 三个独立小集 |
| 3 | EPILEPSIAE | 🔴 | 付费：campus-technologies.de/epilepsy-database.eu（€2,500/25 例起，见 G.1） | ⚠️ 275 例中**仅 60 例为侵入性 iEEG** |
| 4 | iSEED | 🟠 | github.com/WangJunjie1998/iSEED，邮件 junjie.wang@rmlab.cn 索取；CC BY-NC-ND | 瑞金医院 sEEG 情绪集 |
| 5 | SingleWordProductionDutch | 🟢 | OSF **osf.io/nrgx6** 直接下载 `SingleWordProductionDutch-iBIDS.zip`（2.79GB，免注册）；NEMAR nm000371 镜像 | ⚠️ **完全开放**（非"Partial"）；10 人 |
| 6 | CerebroVoice | 🟢 | NEMAR **nm000241**：`nemar dataset download nm000241` 或 data.nemar.org/nm000241/；CC BY 4.0 | ⚠️ **2 人**（非 TBD）；中英双语 sEEG 语音 |
| 7 | SMA iEEG Speech | 🟠 | 公开部分仅 OSF **osf.io/7vs4d** 的派生文件 `SMA_all_scrambled.mat`（123KB）；**原始 iEEG 未发布**，需联系通讯作者 | ⚠️ 队列为 **115 人**（非 >50），但开放数据只有聚合派生物 |

### G.11 C.1–C.3 fMRI 主仓储 / 临床 / 国际多站点 — 下载方式

**C.1 Major fMRI Repositories**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | UK Biobank | 🔴 | ukbiobank.ac.uk AMS 申请；Tier 3 **£9,000/3yr**（学生/LMIC £500）+ 强制 UKB-RAP 云端分析（计算/存储/导出另计费） | 一致 |
| 2 | ABCD Study | 🟠 | NDA：免费账号+机构 DUC；年度 curated release（5.x）+ fast-track；亦可走 NBDC Data Hub | 一致 |
| 3 | HCP Young Adult | 🟡 | "ConnectomeDB powered by BALSA" 注册+接受 HCP-YA Data Use Terms；AWS S3 需研究者凭证 | ⚠️ 当前释放 **1,071 processed** 人（45 retest）；旧 ConnectomeDB Classic 退役中 |
| 4 | HCP Development | 🟠 | raw MRI 在 **NDA**（DUC，Lifespan 2.0）；派生物开放 CC BY-SA（github.com/data-hcp/lifespan） | ⚠️ 文档"Open"对 raw 不成立；**无 MEG** |
| 5 | HCP Aging | 🟠 | raw 在 NDA（ABCD permission group）；或 BALSA 接受 AABC 条款（需学术邮箱） | ⚠️ 两条路线均需注册 |
| 6 | HBCD | 🟠 | **NBDC Data Hub**：DUC + Responsible Data Use 培训 + NIST SP 800-171 合规声明 | ⚠️ 不再有纯 NDA 独立通道 |
| 7 | eNKI Rockland | 🟢/🟡 | NITRC+INDI 组（fcon_1000/indi/enhanced）；或匿名 S3 `s3://fcp-indi/data/Projects/RocklandSample/`（BIDS，CC BY-NC） | 一致 |
| 8 | NeuroSTORM pretraining | 🟢 | github.com/CUHK-AIM-Group/NeuroSTORM + HF `zxcvb20001/NeuroSTORM` 权重 | ⚠️ **是模型不是数据集**——无 5 万人语料可下载 |
| 9 | PAN Precision Aging (ds007522) | 🟢 | OpenNeuro ds007522（CC0，626GB） | 1,143 人静息+认知，Barnes/Huentelman 衰老队列 |
| 10 | SOOP stroke (ds004889) | 🟢 | OpenNeuro ds004889（CC0） | 1,715 人卒中病灶+行为，Rorden 组；最大开放卒中影像队列 |

**C.2 Clinical & Biomarker fMRI**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | ADNI | 🟠 | ida.loni.usc.edu 账号 + ADNI 在线 DUA（`appApply.jsp?project=ADNI`） | 一致 |
| 2 | PPMI | 🟠 | ppmi-info.org 注册 → IDA `appApply.jsp?project=PPMI` 签 DUA | ⚠️ 非仅"open (reg)" |
| 3 | OASIS-3 / OASIS-4 | 🟠 | oasis-brains.org/access 点击 DUA → XNAT Browse Data | 一致 |
| 4 | AIBL | 🟠 | IDA `appApply.jsp?project=AIBL`；扩展数据另需 aibl.org.au EOI 表 | 双层访问 |
| 5 | NUSDAST | 🟡 | NITRC-IR XNAT 项目 "NUDataSharing"（免费 NITRC 账号） | 一致（139 SCZ+136 HC） |
| 6 | COBRE | 🟡 | **fcon_1000.projects.nitrc.org/indi/retro/cobre.html**（NITRC+INDI 组）；COBRE_scan_data.tgz，CC BY-NC | ⚠️ **ds000030 不是 COBRE**——那是 UCLA CNP LA5c（272 人）；COBRE=72 SCZ+75 HC |
| 7 | REST-meta-MDD | 🟠 | rfmri.org/REST-meta-MDD：直接下载分享包 + 签 DUA 邮件回执；2020 起无限制分享 | ⚠️ 仅 **DPARSF 预处理派生指标**，无 raw BOLD |
| 8 | Brain-CODE | 🟠 | braincode.ca/user/register + Data Access Request（含伦理审批），DAC 审核 | 一致 |
| 9 | PAIN Repository | ⚫ | painrepository.org 现为赌博页面（域名劫持）；re3data 记录仍在但无活路 | **失效**；OpenPain 是另一平台 |

**C.3 International / Multi-Site**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | IMAGEN | 🟠 | imagen-project.org：一页 proposal + IMAGEN PI 背书 → Executive Committee；非欧盟需 GDPR DSA+TIA | ⚠️ imagen-europe.com 非数据门户 |
| 2 | ALSPAC | 🔴 | bristol.ac.uk/alspac 在线 Proposal System；10 工作日内批复；**有成本回收费用** | ⚠️ 实质为付费申请 |
| 3 | Generation R | 🟠 | 邮件 Generation R 管理组（v.jaddoe@erasmusmc.nl）→ 管理委员会+伦理委批准 → DUA | 仅合作制 |
| 4 | Cam-CAN | 🟠 | camcan-archive.mrc-cbu.cam.ac.uk 申请表（学生须导师代申）→ SFTP 凭证 | ⚠️ 无 OpenNeuro 镜像 |
| 5 | PNC | 🟠 | dbGaP phs000607（eRA Commons PI + DAC 审批） | 一致 |
| 6 | CHCP | 🟡 | **ScienceDB** DOI 10.11922/sciencedb.01374：点击 CHCP DUA 直接下载（raw 1.85TB + 预处理 6.90TB） | ⚠️ **366 人 3T Prisma，无 7T pilot** |
| 7 | AOMIC | 🟢 | OpenNeuro **PIOP1=ds002785 / PIOP2=ds002790 / ID1000=ds003097** | 一致（928+216+226 人） |
| 8 | CoRR | 🟡 | fcon_1000/indi/CoRR（NITRC+INDI 组）；COINS 镜像 | 一致（1,629 人/5,093 sessions） |
| 9 | 1000 FCP Classic | 🟡 | NITRC FCP 项目注册+权限申请 | ⚠️ 1,355 人/33 站点 |
| 10 | ABIDE I & II | 🟡 | fcon_1000/indi/abide（自动批准）；预处理在匿名 S3 `fcp-indi/.../ABIDE_Initiative/Outputs/` | 一致 |
| 11 | ADHD-200 | 🟡 | NITRC ADHD-200 页（免费注册，无 DUA）；预处理在 preprocessed-connectomes-project.org | ⚠️ 973 人 |
| 12 | GSP | 🟡 | **Harvard Dataverse**：接受 Open Access Data Use Terms 后直接下 tar | ⚠️ 主影像释放是开放的（非"restricted"）；敏感表型才走 LONI |
| 13 | NKI/Rockland Original | 🟡 | NITRC INDI（pilot）；enhanced 走匿名 S3 | ⚠️ pilot ~207 人 |
| 14–15 | CoRR Chinese / European Sites | 🟡 | 同 CoRR（NITRC+INDI） | ⚠️ "BMB Berlin" 不在 CoRR 站点列表中 |
| 14 | Beijing Enhanced | 🟡 | fcon_1000/indi/retro/BeijingEnhanced.html | 一致 |
| 15 | Beijing EOEC | 🟡 | fcon_1000/indi/retro/BeijingEOEC.html | 一致 |
| 16 | SRPBS | 🟠 | **ATR DecNef** bicr-resource.atr.jp/srpbsopen：签署 Application Form 邮件提交，凭证回邮 | ⚠️ 1,627 人 12 站点（1,410 已释放）；非 Brain/MINDS 门户 |
| 17 | fBIRN | ⚫ | 无直接下载；仅 SchizConnect 联邦调解（schizconnect.org），NITRC 项目无文件包 | 基本不可获取 |
| 18 | PING | 🟠 | **已迁 NDA**（pingstudy.ucsd.edu 已死）：NDA 账号+DUC | ⚠️ 1,493 人确认，访问路径变更 |
| 19 | SALD | 🟢 | 匿名 S3 `s3://fcp-indi/data/Projects/INDI/SALD`（RawData_BIDS） | 一致（494 人） |
| 20 | Cimbi | 🟠 | nru.dk/cimbidb 申请表（case-by-case 审核） | 一致 |
| 21 | PTBP | 🟢 | **figshare** DOI 10.6084/m9.figshare.1190933 直接下载 | ⚠️ **120 人** 7–18 岁（非 210） |
| 22 | BRAINS | ⚫ | brainsimagebank.ac.uk TLS 失效无响应；Edinburgh DataShare 仅存文档 | 无法获取 |
| 23 | Age-ility | 🟡 | NITRC 项目 "age-ility"（nitrc.org/projects/age-ility）直接下载，CC BY-NC-SA | ⚠️ 在 NITRC 非 OpenNeuro；131 人含 64ch EEG 确认 |
| 24 | Kirby 21 | 🟡 | NITRC "Multi-Modal MRI Reproducibility Resource"；CRAN 包 kirby21.* 便捷下载 | 一致（21 人×2 sessions） |
| 25 | NACC | 🟡 | naccdata.org/requesting-data/nacc-data 在线申请（免费，3 工作日内确认）；基因组走 NIAGADS | ⚠️ 比"restricted"宽松 |
| 26 | OMEGA | 🟠 | mcgill.ca/bic/omega-registration（机构邮箱+DUA+一段项目摘要，委员会审核）→ Nextcloud | ⚠️ **非开放下载**；release 3.1.1 已 600+ 人 |
| 27 | B-SNIP | 🟠 | **NDA collection 2274**（账号+DUC；2,440 人共享） | ⚠️ 非开放；olinnidb TLS 已过期 |
| 28 | MID | ⚫ | 唯一宿主 olinnidb.org TLS 过期不可达；无 NITRC/OpenNeuro/NDA 镜像 | 无法获取 |
| 29 | NEUROLINGUA (ds007111) | 🟢 | OpenNeuro ds007111 | 725 人巴斯克/西班牙双语自然语言 |
| 30 | IDEAS II (ds007401) | 🟢 | OpenNeuro ds007401 | 542 人癫痫弥散连接组 |
| 31 | QTIM (ds008685) | 🟢 | OpenNeuro ds008685 | 697 人双生子弥散 |

### G.12 C.4–C.6 自然刺激 / 发育 / 同步 EEG-fMRI — 下载方式

**C.4 Naturalistic & Task fMRI**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Narratives | 🟢 | OpenNeuro **ds002345**（345 人 CC0） | 一致 |
| 2 | NNDb | 🟢 | OpenNeuro **ds002837** | ⚠️ **86 人**（非 ~180+）；**非 Nastase/对话**——Aliko/Gibson UCL 长篇电影（Pulp Fiction 等） |
| 3 | studyforrest | 🟢 | `datalad clone https://gin.g-node.org/studyforrest/studyforrest-data-phase2` + `datalad get` | 一致 |
| 4 | CNeuroMod | 🟡 | 5/6 人开放（CC0）：`datalad clone https://hub.datalad.org/naturalistic-imaging/cneuromod-opendata`；sub-04 需签 DTA（docs.cneuromod.ca/contents/access.html） | ⚠️ 非完全开放 |
| 5 | Budapest Movie | 🟢 | OpenNeuro **ds003017** | ⚠️ **文档误引 ds001769**（那是 studyforrest_movie_denoised 单人）；**25 人**（非 ~30） |
| 6 | Raiders | 🟢 | `datalad install http://datasets.datalad.org/?dir=/labs/haxby/raiders` | ⚠️ 不在 OpenNeuro；ds000105 是另一个 Haxby 2001 物体识别集 |
| 7 | HCP 7T Movie/Retinotopy | 🟡 | ConnectomeDB/BALSA 注册+条款 | 一致（184 人 7T） |
| 8 | BOLD5000 | 🟢 | OpenNeuro **ds001499**（raw BIDS）；处理版 bold5000-dataset.github.io | 一致 |
| 9 | NSD | 🟢 | 匿名 S3 `s3://natural-scenes-dataset`（us-east-2，`--no-sign-request`）；DAA 仅用于数据手册 | 一致 |
| 10 | MyConnectome | 🟢 | OpenNeuro **ds000031** | ⚠️ **仅 MRI**——释放中无 MEG |
| 11 | MSC | 🟢 | OpenNeuro **ds000224**（10 人） | 一致 |
| 12 | QNL NegativeBOLD (ds006148) | 🟢 | OpenNeuro ds006148 | 266 人多任务负 BOLD，2.6TB 深表型 |
| 13 | YaleNeuroConnect (ds007286) | 🟢 | OpenNeuro ds007286 | 410 人静息+任务 |
| 14 | Test-retest multi-echo (ds008792) | 🟢 | OpenNeuro ds008792 | 211 人多/单回波可靠性基准 |

**C.5 Developmental / Lifespan**

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | Baby Connectome | 🟠 | NDA 账号 + BCP 专属 DUC（nda.nih.gov） | 一致 |
| 2 | Dallas Lifespan | 🟢 | OpenNeuro **ds004856**（~212GB BIDS）；wave-1 旧拷贝在 INDI dlbs.html | ⚠️ 主宿主已迁 OpenNeuro；首 epoch **n=464**（非 ~300），含 task fMRI/ASL/PET |
| 3 | Neurocognitive Aging (Spreng) | 🟢 | OpenNeuro **ds003592** | ⚠️ **301 人**（非 ~150）；仅 multi-echo 静息+T1w（无 task） |
| 4 | IXI | 🟢 | brain-development.org/ixi-dataset 直接 HTTP（CC BY-SA 3.0，免注册） | ⚠️ **完全无 fMRI**——仅 T1/T2/PD/MRA/DTI |
| 5 | Drakenstein Child Health | 🟠 | 无公共仓储；按队列规则邮件联系作者（NeuroImage 2020） | ⚠️ "upon request" 非正式申请门户 |
| 6 | MiND (ds007857) | 🟢 | OpenNeuro ds007857 | 302 人 Michigan 衰老多模态 |

**C.6 Simultaneous EEG-fMRI**（跨模态桥）

| # | Dataset | 摩擦 | 下载方式 | 核查修正 |
|---|---|---|---|---|
| 1 | CineBrain | 🟢 | **huggingface.co/datasets/Fudan-fMRI/CineBrain**（Apache-2.0 免登录：`huggingface-cli download Fudan-fMRI/CineBrain`） | ⚠️ **已开放**，无需联系 Feng 组；**TR 0.8s**（非 ~2.0s） |
| 2 | Carbon Wire Loop (ATR) | 🟠 | bicr.atr.jp/dbi/download/dataset-of-eeg-fmri-with-cwl/：签 DUA 邮件申请 → 登录下载 | ⚠️ **63ch EEG + ECG + 4 CWL**（非 64ch）；仅非商用 |
| 3 | ds006040 gradCPT | 🟢 | OpenNeuro ds006040 | 一致（28 人） |
| 4 | ds007216 | 🟢 | OpenNeuro ds007216 | ⚠️ **24 人**（非 25） |
| 5 | ds003768 sleep | 🟢 | OpenNeuro ds003768 | ⚠️ **33 人**（非 ~20） |
| 6 | ds005127 NIH sleep | 🟢 | OpenNeuro ds005127 | ⚠️ **16 人**（非 ~20） |
| 7 | EEG-PET-MRI sleep | 🟠 | 无仓储；通讯作者索取（Nat Commun 2025, 10.1038/s41467-025-64414-x） | ⚠️ 为 **MGH/Boston**（非 Geneva） |
| 8 | NE arousal | ⚫ | **不存在**为单一同步集：ds001242 仅 MRI（52 人），ds003768 是另一睡眠研究 | 复合行，建议删除 |
| 9 | NAT_VIEW (NKI) | 🟢 | 匿名 S3 `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/`；fcon_1000/indi/retro/nat_view.html | 一致（22 人 5,000Hz EEG） |
| 10 | INDI Naturalistic | ⚫ | **= NAT_VIEW 重复行**——INDI 无第二个自然刺激 EEG-fMRI 集 | 删除 |
| 11 | HCP 7T EEG-fMRI | ⚫ | **不存在**——HCP 从未采 EEG。真实替代：8 人 7T 同步集 Zenodo 10.5281/zenodo.15781280 | **编造行** |
| 12 | ds002338 NF XP2 | 🟢 | OpenNeuro ds002338 | ⚠️ **17 人**（非 23） |
| 13 | ds002158 Pereira | 🟢 | OpenNeuro ds002158 | 一致（20 人） |
| 14 | ds002718 Wakeman & Henson | 🟢 | OpenNeuro ds002718 | ⚠️ **18 人**（非 13）；EEG 与 **MEG** 同步，fMRI 分开采集——**不可作同步 EEG-fMRI** |
| 15 | ds002725 music emotion | 🟢 | OpenNeuro ds002725 | ⚠️ **21 人**（非 20） |
| 16 | ds004752 Zurich | 🟢 | OpenNeuro ds004752 | ⚠️ **无 fMRI**（仅 iEEG+scalp EEG）——不应列在本表 |
| 17 | DANDI:000623 | 🟢 | `dandi download DANDI:000623` | ⚠️ 16 iEEG 人；fMRI 术前非同步（见 G.10） |
| 18 | DANDI:000574 | 🟢 | `dandi download DANDI:000574` | ⚠️ 9 人（非 ~10） |
| 19 | Other (ds002336/ds004196/ds006033/Allen) | 🟢 | ds002336/ds004196/ds006033 三个编号均真实存在且为同步 EEG-fMRI；**"Allen et al."无法匹配任何数据集** | 删除 Allen 部分 |

---

### G.13 汇总：问题行一览

**疑似编造（无任何存在证据，建议删除）**：CEEA 中文情感图谱 (A.4-22)、Steinfeld BCI (A.12-7)、EEGNet Motor Imagery Kaggle 集 (A.12-6)、OpenBCI Ganglion ~20 人语料 (A.12-4)、Japanese AIST Sleep (A.11-15)、CNEP 中国新生儿 (A.11-16)、NMED-RP/M/E (A.10-2 部分变体)、Neonatal Shellhaas (A.12-14)、Working Memory Filtering / Gambling Task OSF 行 (A.6-3/5)、HCP Development MEG (A.14-3)、HCP 7T EEG-fMRI (C.6-4)、Liu2020BETA-fNIRS (A.15-4)、ADHD Dataset NDA ~300 人 (A.11-4)、NE arousal 28 人同步集 (C.6-8，实为由 ds001242+ds003768 拼凑)、"Allen et al." EEG-fMRI (C.6-19 部分)

**站点已死/不可获取**：HCI-Tagging (A.4-4)、Enterface'06/'05 (A.4-14/15)、Impedance Data (A.5-7)、BRAINS (C.3-24)、MID olinnidb (C.3-30)、PAIN Repository (C.2-9，域名被劫持)、fNIRS-walking 聚合行 (A.15-5，无统一集)、Bonn 原始页（镜像可用）、fBIRN（仅 SchizConnect 调解）、EPILEPSIAE 免费版（现 €2,500 起付费）、pingstudy.ucsd.edu（PING 已迁 NDA）、s3://hcp-openaccess 匿名访问（403）

**内容性错误（数据集真实但描述不可用）**：HarMNqEEG 无波形仅跨谱张量、BIDSleep 无 EEG 波形、RAMSES 无公开原始 EEG、DANDI 000465/000554 为大鼠、COBRE 误引 ds000030（实为 UCLA CNP LA5c）、DANDI 000055 AJILE12 无语音成分、ds002718 的 EEG 与 MEG 同步而非 fMRI、ds004752 无 fMRI、MyConnectome 无 MEG、IXI 无 fMRI、NeuroSTORM 是模型非数据集、REST-meta-MDD 仅派生指标、NNDb 为 UCL 电影集非 Nastase 对话、CHCP 仅 3T 无 7T pilot

**重复行**：Grasp-and-Lift = WAY-EEG-GAL、TxState Resting = Resting State EEG、Sleep Cassette ⊂ Sleep-EDF Expanded、Cho2017 (A.3-7) = MOABB Cho2017、LEMON (A.1-8) = MPI-LEMON (A.7-3)、Lifespan Resting (A.1-9) = ds005385 (A.7-5)、Shin2017 (MI 表) = (fNIRS 表)、MAMEM (A.9-5) = MOABB MAMEM1-3、**INDI Naturalistic (C.6-10) = NAT_VIEW (C.6-9)**、DANDI 000465 = 000554
