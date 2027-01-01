# NeoBrainBERT-29M v0.2 Pre-Launch Benchmark Overlap & Corpus Capacity Audit

- **Corpus**: Frozen `gen-2499` snapshot (`116` datasets, `4,798` shards, `1,389,450` training windows).
- **Capacity**:
  - Single-pass valid tokens (with `10%` channel dropout): **`~2.021B`**
  - `max_window_exposure = 4` theoretical capacity: **`~8.085B`**
  - Recommended `29M v0.2` budget (`2.2B` valid tokens): **`~1.09×` nominal pass** (vs `29M v0.1` `7.75B` draws ≈ `3.9×`).
  - Zero streaming / download dependency (`growing: false`, `eof_policy: freeze_snapshot`).
- **Source manifest**: Derived from [source_overlap_audit.json](file:///Users/yanlu/Documents/NeoBERT/evaluation/ablation_5m_v1/source_overlap_audit.json) (`heldout_exact_intersection_with_pretrain = []`).

## Name / Alias Audit Against 5 Target Evaluation Benchmarks

| Benchmark | Aliases Checked | Exact / Alias Hits in 116 `gen-2499` IDs | Declared in `heldout_datasets` | Status |
|---|---|---:|---|---|
| `EEGMMIDB` | `eegmmidb`, `physionetmi`, `physionet_mi`, `eegbci`, `schalk2004`, `motor_movement` | `0` | No (separate split file; see PREREGISTRATION) | `unresolved` |
| `BNCI2014_001` | `bnci2014_001`, `bnci2014001`, `bcic_2a`, `bcic2a`, `bci_iv_2a`, `tangermann2012` | `0` | Yes (`bnci2014_001`, `bcic_2a`) | `unresolved` |
| `Sleep-EDF` | `sleep_edf`, `sleep-edf`, `sleepedf`, `sleepedfx`, `kemp2000` | `0` | Yes (`sleep_edf`) | `unresolved` |
| `CHB-MIT` | `chb_mit`, `chb-mit`, `chbmit`, `shoeb2009` | `0` | Yes (`chb_mit`) | `unresolved` |
| `Siena` | `siena`, `detti2020` | `0` | Yes (`siena`) | `unresolved` |

## Adjacent / Unverified Sources Requiring Caution

- **22 MI-adjacent datasets** remain in the `116`-dataset train pool (`bnci2015_009`, `bnci2015_010`, `bnci2016_002`, `bnci2020_001`, `bnci2020_002`, `bnci2024_001`, `bnci2025_001`, `brandl2020`, `dreyer2023a_b_c`, `grossewentrup2009`, `guttmann_mi`, `hefmiich2025`, `highgamma`, `jeong2020`, `kaya`, `kumar2024`, `lee2024`, `ofner2017`, `ofner_upperlimb`, `openbmi`, `weibo2014`, `zhou2020`).
- **1 sleep-named dataset**: `ahphy_sleep` (not named `sleep_edf`; upstream URL/DOI manifest not present in this repository).
- **47 OpenNeuro `ds*` IDs** (`ds002721..ds009198`): local repository contains only `ds005505` (HBN) and `ds005385` (clinical EDF/BIDS) descriptions; full per-ID OpenNeuro DOI/URL metadata is not checked into git, and raw signal-hash / interval-level cross-dataset deduplication has not been executed.

## Governance Decision (`overlap_status = unresolved`)

- **Do NOT exclude any dataset blindly** without confirmed alias/recording-level overlap (avoid reducing corpus size on speculation).
- **Claim Policy**: Report all downstream results on `EEGMMIDB`, `BNCI2014_001`, `Sleep-EDF`, `CHB-MIT`, and `Siena` strictly as **cross-subject / cross-dataset transfer** — **NOT** `OOD-Unseen` — until URL/DOI registry verification and signal-level deduplication are completed.
- **Note on `29M v0.1` resolved config**: Confirmed from [training_config.yaml](file:///Users/yanlu/Documents/NeoBERT/checkpoints/NeoBrainBERT-29M-v0.1/payload/final_L1/training_config.yaml) that `v0.1` ran `lr=3e-4`, `warmup_steps=4500`, `decay_steps=55000`, `max_steps=55000` (with `schedule_revision.orig_total_steps=130000`, `lr0=2.804e-4`), and actually halted at step `38,837` (`7.75B` draws, `2.006B` fresh tokens).
