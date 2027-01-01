# NeoBrainBERT Evaluation Alignment Specification v2.0

Aligned against **LaBraM** (ICLR 2024, `arXiv:2405.18765`), **EEGPT** (NeurIPS 2024), and **NeuroAtlas** (NeurIPS 2026 Evaluations & Datasets Track, `arXiv:2605.14698`, `kkontras/NeuroAtlas` v0.2.0).

---

## 1. Side-by-Side Comparison Matrix

| Dimension | NeoBrainBERT v1.0 | LaBraM (`2405.18765`) | EEGPT (NeurIPS 2024) | NeuroAtlas (`2605.14698`) | NeoBrainBERT v2.0 (This Spec) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Benchmarks** | EEGMMIDB only | TUAB, TUEV, SEED-V, MoBI | BCIC-2A/2B, Sleep-EDF, HMC, KaggleERN, PhysioP300, TUAB, TUEV | 42 datasets, ~260k h, 12 tasks, 4 domains | Unified `eval_suite`: EEGMMIDB, BNCI2014_001, Sleep-EDF, CHB-MIT, Siena, TUAB, TUEV, ISRUC, FACED, SEED-V, Brain-Age + NeuroAtlas `BenchmarkBackbone` wrapper |
| **Signal contract** | 256 Hz, `0.5–45 Hz`, 50/60 Hz notch, CAR, robust median/IQR, clamp 10, `patch=128` (0.5 s) | 200 Hz, `0.1–75 Hz`, 50 Hz notch, `x/100 µV`, `patch=200` (1 s) | 256 Hz, 4 s, `patch=64` (0.25 s), 58 standard channels | `0.5 Hz` HPF + notch + per-model wrapper; BCI confound track `4–40 Hz` + drop `[0,1 s)` | Model-native `256 Hz / 0.5–45 Hz / robust IQR` + **bipolar auto-protection**, **`allow_sparse=True`**, **optional `append_log_rms`**, **`chunk_15s`** for 30 s sleep, **`bakas2025`** confound toggle |
| **Adaptation tracks** | Frozen sklearn L2 (`valid_mean` / `lateralized`) | Full FT + **LLRD=0.65**, AdamW `5e-4`, wd `0.05`, β `(0.9,0.98)`, 50 ep / 5 warmup, `drop_path=0.1` | Input `chan_conv` (`Conv1dWithConstraint`) + 2-layer `LinearWithConstraint` | Pure frozen encoder + L2 Logistic / Ridge regression (inner CV) | **All 4 tracks side-by-side**: `frozen_linear` (Track A), `frozen_attentive` & `frozen_eegpt_adapter` (Track B), `lpft_attentive` (Track C), `finetune_llrd` (Track D) |
| **Splits** | Subject-grouped 5-fold CV / locked split | TUH official + 80/20; SEED-V 5:5:5 / MoBI time split (non-subject-disjoint) | Official TUH; LOSO for ERP/Sleep; Session T→E (+ LOSO) for BCIC | Subject-disjoint + **LODO** (Leave-One-Dataset-Out) | Subject-disjoint, LOSO, Session T→E, official patient splits, **LODO** (`EEGMMIDB↔BNCI2014_001`, `CHB-MIT↔Siena`, `Sleep-EDF↔ISRUC`); SEED-V non-disjoint parity labeled separately |
| **Metrics** | Acc, BA, κ, Macro-F1, AUROC | BA, AUROC, AUC-PR, κ, Weighted-F1, Pearson r / R² / RMSE | BA, Acc, κ, AUROC, Weighted-F1 | Event-Sens@FA AUC (SzCORE), Hypnogram macro-features, Brain-Age MAE/R²/BAG, Chance-Normalized BA | **Full union**: `classification_metrics`, `regression_metrics`, `sleep_cohort_hypnogram_metrics`, `szcore_event_metrics` |
| **Controls & Baselines** | 3-seed random init, 6-arm swap, counterfactuals | Supervised/SSL baselines | Supervised/SSL baselines | EEG-FM vs TS-FM vs Supervised vs Random-init | 3-seed fixed random init (**fixing `LUNAEGNeoBERT` bare parameters**), `CSPLDABaseline`, `EEGNetBaseline`, NeuroAtlas external comparison |
| **Statistics** | Canonical subject unit, 10k paired bootstrap, exact sign-flip, Holm + Bonferroni equivalence | Mean ± SD | Mean ± SD | Multi-dataset ranking / LODO gap | Retains full v1.0 subject-level paired bootstrap + Holm + Bonferroni equivalence across every track and baseline |

---

## 2. Pretraining Corpus Overlap Boundaries (Gen-2499 Audit)

Source of truth: `evaluation/ablation_5m_v1/source_overlap_audit.json` (116 pretraining datasets, `overlap_status="unresolved"` because signal-level deduplication across releases is not yet closed).

- **ID-Pretrain (NEVER claim OOD or Held-out)**:
  `nmt`, `tdbrain`, `lemon`, `ds005505–515` (HBN), `ds005385` (Lifespan Resting), `ds004504` (AD/FTD), `helsinki` (neonatal seizure), `openbmi` (`Lee2019`), `highgamma`, `bi2014b`, `epflp300`, `erpcore`, `wang2016`, `liu2020beta`, `mamem`, and remaining entries in `GEN2499_PRETRAIN_DATASETS`.
- **Clean Held-out Candidates (`DEFAULT_HELD_OUT_DATASETS`, 20 IDs)**:
  `bnci2014_001` (`bcic_2a`), `bnci2014_004` (`bcic_2b`), `tuab`, `tuev`, `tusz`, `faced`, `seed`, `seed_v`, `mobi`, `kaggle_ern`, `bci_ner`, `physiop300`, `isruc_sleep`, `sleep_edf`, `hmc`, `chb_mit`, `siena`, `caueeg`.
- **`PROTOCOL_EVAL_DATASETS`**:
  `eegmmidb` is excluded from `DEFAULT_HELD_OUT_DATASETS` only so legacy self-contained `ShardWriter` ablation scripts stay backward compatible; in all 29M/5M evaluations it is reported strictly as `cross-subject/cross-dataset transfer` (`overlap_status="unresolved"`).
- **Reporting Rule**: Never emit the label `"OOD-Unseen"`; use `"ID-Pretrain"` or `"Clean-Heldout-Candidate (unresolved_signal_dedup)"`.

---

## 3. Four-Track Adaptation Contract

Every dataset run produces per-track metrics alongside matched 3-seed fresh random-init controls (`make_random_init_reference`) and classical baselines (`CSP+LDA`, `EEGNet`):

1. **Track A — `frozen_linear` (NeuroAtlas / Protocol v1.0 Primary)**
   - Frozen trunk (`mid` and `last` taps), pooled via `valid_mean` (plus optional `lateralized` and `append_log_rms`).
   - Train-only `StandardScaler` + inner subject-grouped CV L2 `LogisticRegression` (`C in [1e-3, 1e-2, 1e-1, 1, 10, 100]`) or `Ridge` (`alpha = 1/C`).
2. **Track B — `frozen_attentive` & `frozen_eegpt_adapter` (NeuralBench / EEGPT Parity)**
   - `frozen_attentive`: frozen per-token outputs + `AttentiveProbe` (4 queries, 2-layer `ConstrainedLinear`).
   - `frozen_eegpt_adapter`: trainable `SpatialChannelAdapter` (`Conv1dWithConstraint`, 1×1 spatial filter, `max_norm=1.0`) + frozen trunk + trainable constrained head (`EEGProbe` or `AttentiveProbe`).
3. **Track C — `lpft_attentive` (NeuralBench LP-FT)**
   - Stage 1 warms up the `AttentiveProbe` head with the trunk frozen; Stage 2 unfreezes the trunk with LLRD and cosine decay.
4. **Track D — `finetune_llrd` (LaBraM E4 Full Fine-Tune)**
   - AdamW (`betas=(0.9, 0.98)`, `weight_decay=0.05`, `llrd=0.65`, `grad_clip=3.0`, cosine warmup, `drop_path=0.1`).
   - Zero weight decay on 1D params (norms, biases, LayerScale) and bare token/query embeddings.
   - Dev-only checkpoint selection; locked test touched once.

---

## 4. Signal Harmonization, Bipolar Protection & Confound Control

- **Bipolar Derivations**: `is_bipolar_montage()` detects bipolar recordings (`FPz-Cz`, `Pz-Oz`, `FP1-F7`, `T8-P8-0`, `C3-A2`) and enforces `reference_type="bipolar"` (skipping CAR so 2-channel sleep recordings do not collapse to rank 1). `coords_from_names(..., allow_bipolar=True)` maps pairs to spherical midpoints.
- **Sparse Montages**: Clinical/sleep datasets with `<8` channels (`Sleep-EDF` 2ch, `ISRUC` 6ch, `BCIC-2B` 3ch) run with `allow_sparse=True`.
- **Absolute Voltage Scale**: Because robust IQR normalization removes absolute µV amplitude (critical for TUAB slowing/suppression, seizure bursts, and sleep slow waves), `append_log_rms=True` appends `[mean(log_rms), std(log_rms)]` over valid channels as an explicit ablation column.
- **30 s Sleep Windows**: `window_mode="native"` (60 patches @ 0.5 s) vs `window_mode="chunk_15s"` (two 15 s pretraining-length chunks re-centered in RoPE time, mean-pooled).
- **Bakas et al. (2025) Confound Filter**: All MI benchmarks report BOTH standard (`0.5–45 Hz`, full trial) and `confound_filter="bakas2025"` (`4–40 Hz` zero-phase Butterworth + drop first `1.0 s` post-cue) side by side.

---

## 5. Statistical Inference Rules

- Independent unit is the **canonical subject** (never folds, windows, or seeds).
- Within each subject: average readout seeds first, then (for random-init controls) average the 3 init seeds `{42, 43, 44}`.
- Paired subject bootstrap: `10,000` replicates, `seed=20261225`, two-sided exact sign-flip `p` for `N <= 21` and 10,000-draw sign-flip permutation `p` for `N > 21`.
- Multiple comparisons: Holm FWER (`α = 0.05`) per predeclared family.
- Equivalence: Bonferroni simultaneous tails `α/(2k), 1 - α/(2k)` inside `[-δ, +δ]` (`δ = 0.01`). Never equate `p > 0.05` with equivalence.

---

## 6. External NeuroAtlas Integration

`neobert/eeg/neuroatlas_adapter.py` exposes `NeoBrainBERTNeuroAtlasBackbone` matching `kkontras/NeuroAtlas` (`v0.2.0`) `BenchmarkBackbone`:
- `validate_batch`, `require_signal`, `extract_embeddings`, `forward_features`, `extract_embeddings_perpatch`, `metadata`.
- To register inside an external `neuroatlas-bench` environment, wrap the checkpoint path with `NeoBrainBERTNeuroAtlasBackbone.from_l1_bundle(bundle_dir, component="student", pooling="valid_mean", layers=("mid", "last"))`.

---

## 7. Addendum: Alignment v2.1 — Exact Pretraining `P2 Native` Reuse & Protocol Matrix (2026-12-30)

Triggered by the Stage 3 numerical audit and 2×2 crossover (`evaluation/alignment_v2/reports/STAGE3_V1_V2_AUDIT.md`), which verified zero bugs in trunk/tap/pooling/weights/MPS (`v1in_v1ep` vs `v1in_v2ep` `trunk_max_abs = 0.000e+00`) and identified high preprocessing sensitivity (`valid_mean_last` spanning `50.35%–60.13%`, `lateralized_mid` `58.81%–68.99%` on `C5`).

- **Filter-order correction**: Cascading `butter(4, 0.5, 'highpass')` + `butter(4, [0.5, 45], 'bandpass')` with zero-phase `sosfiltfilt` produces a **24th-order total cascade** (the 4th-order bandpass prototype has order 8 in SciPy, doubled by forward-backward filtering: `8 + 16 = 24`), with an effective **16th-order low-frequency roll-off** (`≈ −12 dB @ 0.5 Hz`).
- **Low-frequency framing (neutral)**: Part of `C5`'s discriminative performance on EEGMMIDB shows high sensitivity to low-frequency components (`< 1.5 Hz`) and preprocessing boundary conditions; its neurophysiological origin (ocular movement vs slow cortical potential vs drift vs boundary/FFT effects) remains to be verified.

### Preprocessing Protocol Matrix (`P0`–`P5`)

| Protocol | Processing Pipeline | Role |
|---|---|---|
| **`P0` Legacy** | 641-pt brick-wall FFT + CAR + linear resample (`protocol_v1` frozen) | Historical reproduction |
| **`P1` Alignment v2** | 4 s short-window double-stage SOS (`evaluation/alignment_v2/reports/`, immutable) | Sensitivity control |
| **`P2` Native (new primary)** | Directly calls pretraining `preprocess_and_qc` (`window_seconds=15.0`, `0.5–45 Hz`, notch `50/60`) + exact `shards.py` normalization & invalid-channel zeroing on continuous recording, then slices `[t, t+4s)` | Train–eval distribution match |
| **`P3` Clean** | Continuous `preprocess_and_qc` `4–40 Hz` (no notch) + drop first `1.0 s` (`[1s, 4s)`) | Low-frequency sensitivity (Bakas 2025) |
| **`P4` MI** | Continuous `preprocess_and_qc` `8–30 Hz` | Classical MI band diagnostic |
| **`P5` Slow** | Continuous `preprocess_and_qc` `0.5–4 Hz` | Slow-wave contribution diagnostic |

- Continuous filtering is strictly confined inside each individual recording (never crosses train/test or subject boundaries).
- Protocol selection for `P2 Native` is governed strictly by **train–inference distribution consistency**, never by maximizing dev-set BA (do NOT promote `640-pt FFT` even if its BA is higher).
- **Epoch-level absolute voltage feature (`rms_feat`)**: `[mean(log_rms), std(log_rms)]` over valid channels is computed on the filtered µV epoch before robust normalization, preserving N3 slow-wave and ictal amplitude contrast for Sleep-EDF and Seizure.
- **Backward compatibility**: `preprocess_and_qc` (pretraining shards) and dataset loaders' default `preprocess_mode="raw_epoch"` remain unchanged; legacy `recording_v2_1` (single-pass continuous SOS + `flatline_run_sec=0.5`) remains supported as a causal comparison arm. Classical baselines (`CSP+LDA`, `EEGNet`) continue to operate on raw microvolt epochs.
- All Alignment v2.1 outputs write strictly under `evaluation/alignment_v2_1/reports/`; `evaluation/alignment_v2/reports/` and `evaluation/protocol_v1/` remain immutable.

