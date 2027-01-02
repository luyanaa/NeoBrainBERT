# v0.3 Architecture Scout (`A1 / A2 / A3`) — Forensic Audit & Takeover Report

> **Date**: 2027-01-02 | **Base commit audited**: `fc9d546` | **Frozen v0.2 status**: Untouched (`Safe` & `Guard` core files, configs, and checkpoints read-only).
> **Note**: `checkpoints/NeoBrainBERT-29M-v0.3/` is gitignored and holds the locally generated, SHA256-verified matched Step-0 bundles ready to sync to `seeta-neobert`.

---

## 1. Forensic Audit Findings & Fixes Applied

Six concrete defects were found in the uncommitted local v0.3 scout stack and resolved before generating Step-0 bundles:

| # | Severity | File | Defect Found | Fix Applied |
|---|---|---|---|---|
| 1 | **P0** | [scout_init.py](file:///Users/yanlu/Documents/NeoBERT/neobert/eeg/scout_init.py) | `protocol_digest(cfg)` hashed raw `data.corpus_dir`, `stream.cache_dir`, and `stream.staging_dir` — any host/mount path change between local bundle creation and remote launch would fail `load_matched_scout`. | Deep-copies `cfg["data"]` and `cfg["stream"]` (never mutating caller dict) and pops ONLY those 3 filesystem mount paths. All algorithmic/seed/sampling/exposure/LR/scheduler/masking/model/objective/trainer fields remain strictly hashed; `dataset_manifest_sha256` still binds the exact `g2499` snapshot. |
| 2 | **P0** | [prepare_scout.py](file:///Users/yanlu/Documents/NeoBERT/scripts/v0_3_29m/prepare_scout.py) | 3 schema mismatches vs [architecture_scout.yaml](file:///Users/yanlu/Documents/NeoBERT/conf/v0_3_29m/architecture_scout.yaml): (a) hardcoded `"data/eeg_ablation_5m_g2499"` instead of `plan["training"]["private_frozen_root"]`; (b) `plan["evaluation"]["split_sha256"]` instead of `plan["evaluation"]["split"]["file"]` / `["file_sha256"]`; (c) `plan["pairing"]["seed"]` instead of `plan["training"]["trainer"]["seed"]`. | Fixed all 3 lookups and added recursive `_verify_training_acceptance(base, plan["training"])` checking every acceptance key against `Safe` `training_config.yaml` (float tol `1e-12`, int/str YAML dict keys). |
| 3 | **P1** | [prepare_scout.py](file:///Users/yanlu/Documents/NeoBERT/scripts/v0_3_29m/prepare_scout.py) | Generated `metrics.json` omitted `"last_diagnostics": {}`, which causes strict `read_l1_metrics(..., verify=True)` in the v0.2/v0.3 offline eval suite to raise `KeyError`. | Added `"last_diagnostics": {}` to `metrics.json` and now asserts `read_l1_metrics(bundle, verify=True)` on every generated `matched_random/` bundle. |
| 4 | **P1** | [scout_model.py](file:///Users/yanlu/Documents/NeoBERT/neobert/eeg/scout_model.py) | `self.gamma * z` in `EEGConvNeXtBlock.forward` and `torch.where(..., self.mask_token, hidden)` in `_ConvNeXtTrunk.forward` silently promote `bf16` autocast tensors to `fp32`. | Cast to active dtype: `self.gamma.to(dtype=z.dtype)` and `self.mask_token.to(dtype=hidden.dtype)`. |
| 5 | **P1** | [prepare_scout.py](file:///Users/yanlu/Documents/NeoBERT/scripts/v0_3_29m/prepare_scout.py) | `audit_activations` computed the stem baseline `previous = model.stem(tokens.flatten(1, 2))` without zeroing invalid slots first. | Masked invalid tokens first: `tokens.masked_fill(~valid.unsqueeze(-1), 0).flatten(1, 2)`. |
| 6 | **P1** | [test_scout_pairing.py](file:///Users/yanlu/Documents/NeoBERT/tests/test_scout_pairing.py) & [test_scout_invariance.py](file:///Users/yanlu/Documents/NeoBERT/tests/test_scout_invariance.py) | Missing tests for (a) `protocol_digest` mount-path invariance & hyperparameter sensitivity, (b) `L2` checkpoint save + `strict_resume` parity on `A1` (`c`) and `A2` (`x`), and (c) `bf16` autocast forward/backward finiteness. | Added all 3 test families (`test_protocol_digest_mount_path_invariance_and_hyperparam_sensitivity`, `test_l2_checkpoint_save_and_strict_resume_parity[c,x]`, `test_bf16_autocast_forward_backward_finite[A1,A2,A3X]`). |

---

## 2. Verification Matrix (Sandboxed CPU)

| Suite | Command / Scope | Result |
|---|---|---|
| Bytecode compile | `py_compile` across all 11 v0.3 & touched files | **PASS** |
| v0.3 Scout pytest | `test_scout_context.py`, `test_scout_invariance.py`, `test_scout_pairing.py` | **30 / 30 PASS** |
| v0.2 Recipe pytest | `test_29m_v0_2_recipe.py` | **9 / 10 PASS** *(1 unrelated failure: `test_backup_stage_only_slash_prefix_and_pinned_l2` requires optional `modelscope` package not installed in `evaluation/protocol_v1/.venv`)* |
| v0.2 Eval & Diagnostics unittest | `test_v0_2_milestone_suite.py`, `test_v0_2_diagnostics.py` | **30 / 30 PASS** (`0.469s`) |
| `bench_musa.py --device cpu` | All 7 scaled `bf16` operator cases (`dwconv_d448_k7`, `dwconv_d896_k7`, `dwconv_d448_k3`, `ln_gelu_d448/896`, `block_x_d448_k7`, `layout_copy_d448`) | **PASS** (`"pass": true`, all grads finite) |
| Reference SHA256 audit | All 7 `Safe 0M` files + `Safe FINAL SHA256SUMS` + locked `eegmmidb_splits_v1.json` + `dataset_manifest.json` round-trip | **10 / 10 exact match** |
| `prepare_scout.py` | `--arms A1 A2 A3_X A3_C` | **PASS** (`strict_load_and_cpu_parity=True`, `read_l1_metrics(..., verify=True)` PASS, all deltas within `±0.13%`) |

*(Note: `protocol_digest` is for cross-host Step-0 launch verification; `config_fingerprint` in `neobert/eeg/trainer.py` still intentionally hashes full paths for same-host L2 `strict_resume`.)*

---

## 3. Matched Step-0 Audit Summary (`A0 / A1 / A2 / A3_X / A3_C`)

Generated under `checkpoints/NeoBrainBERT-29M-v0.3/<arm>/{matched_random/,step0_audit.json}` from pinned `Safe 0M` (`student.safetensors` `9a7a6a9f8677...`, `predictor.safetensors` `9dc58508c617...`, `plan_sha256` `5a15b704060e...`).

| Arm | Layout | Trunk Params | Delta vs `A0` | Shared | New | `SHA256SUMS` (12) | `enc[0]` zero / mean / reach | Pred depth `3 / 7 / 12` reachability | `bn[0]` / `bn[-1]` RMS (1st / last / in) |
|---|---|---:|---:|---:|---:|---|---|---|---|
| **`A0`** (`Safe`) | `tstststststs` | `29,201,294` | `+0.000%` | `29,201,294` | `0` | *(ref)* | `0.00% / 17.117 / 100.00%` | `100.0% / 100.0% / 100.0%` | `1.0001/1.0000/1.0000` \| `1.0000/1.0000/1.0000` |
| **`A1`** (`first`) | `cscscscscscs` | `29,237,390` | `+0.124%` | `24,382,862` | `4,854,528` | `8fb5a4e8c1ba` | **`15.98%` / `1.962` / `84.02%`** | `84.02% / 84.02% / 84.02%` | `1.0002/0.9999/1.0000` \| `1.0000/1.0000/1.0000` |
| **`A2`** (`second`) | `xsxsxsxsxsxs` | `29,191,694` | `-0.033%` | `14,695,310` | `14,496,384` | `d3f6a54c076d` | **`15.98%` / `1.962` / `84.02%`** | `84.02% / 84.02% / 84.02%` | `1.0002/1.0009/1.0001` \| `1.0000/1.0000/1.0000` |
| **`A3_X`** (*offline*) | `xsxstsxsxsts` | `29,194,894` | `-0.022%` | `19,530,638` | `9,664,256` | `726ce574acb4` | `15.98% / 1.962 / 84.02%` | `84.02% /` **`100.0% / 100.0%`** | `1.0002/1.0009/1.0001` \| `1.0000/1.0000/1.0000` |
| **`A3_C`** (*offline*) | `cscstscscsts` | `29,225,358` | `+0.082%` | `25,989,006` | `3,236,352` | `d48be5308821` | `15.98% / 1.962 / 84.02%` | `84.02% /` **`100.0% / 100.0%`** | `1.0002/0.9999/1.0000` \| `1.0000/1.0000/1.0000` |

### Key Scientific Observations at Step 0
1. **Context Reachability Gap (`A1/A2` vs `A3`)**: Under Safe's exact channel-consistent `span_choices=[3,4,5]` masking (`start_ratio=0.5`, 30×8 panel), pure local stacks (`A1`, `A2`) leave **`15.98%` of target tokens with zero visible one-hop neighbors** (`target_context_reachability = 84.02%` at all depths `3/7/12`), because spatial layers carry no visible keys inside fully masked time slices. Adding just two `t` blocks (`A3_X`, `A3_C` at slots 5 and 11) lifts depth `7` and `12` reachability to **`100.00%`** (`visible_neighbors_mean = 17.117` at depth `12`). **During `A1/A2` training, monitor `reachable_vs_unreachable_loss` explicitly.**
2. **Initial Relative Block Updates (`A2` watch item)**:
   - `A0` (`t/s`): `0.0111 → 0.0033` (decays with `1/sqrt(2*depth)`).
   - `A1` (`c` slots): `0.0068, 0.0039, 0.0030, 0.0025, 0.0023, 0.0021` (matches `1/sqrt(2*depth)` scaling).
   - **`A2` (`x` slots)**: `0.0245, 0.0247, 0.0249, 0.0252, 0.0254, 0.0256` (~`3.6–12×` larger than `A1`'s `c` slots at Step 0 because `x` uses `layer_scale_init=0.1` alone without `1/sqrt(2*depth)` division). Check update norms and `grad_norm` closely in the `A2` 4-GPU pilot.
3. **Optimizer Grouping**: All 4 candidate arms match Safe's exact 6-group topology (`encoder_decay=1.0`, `stem_linear_decay=0.25`, `stem_conv_decay=1.0`, `stem_spectral_decay=0.5`, `head_decay=1.0`, `no_decay=1.0`), with new temporal conv weights in `encoder_decay` and `gamma` in `no_decay`.

---

## 4. Remote 4×S4000 MUSA Gate Checklist (After `Unscaled` / `Unscaled-Guard` Finish)

1. **Sync matched Step-0 bundles** (read-only copy into clean remote dir, never overwrite v0.2):
   ```bash
   rsync -az checkpoints/NeoBrainBERT-29M-v0.3/ seeta-neobert:/root/autodl-tmp/NeoBERT_archive/v0_3_arch_scout/
   ```
2. **Stage 0 — Single-GPU MUSA `bf16` operator benchmark**:
   ```bash
   MUSA_VISIBLE_DEVICES=0 python -B scripts/v0_3_29m/bench_musa.py --device musa
   ```
   Confirm `"pass": true` and inspect `dwconv_d448_k7`, `dwconv_d896_k7`, `block_x_d448_k7`, and `layout_copy_d448` forward/backward latency.
3. **Stage 1 — 4-GPU DeepSpeed ZeRO-2 full-update & EMA preflight (`A1` then `A2`)**:
   ```bash
   MUSA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --config_file conf/accelerate_eeg_musa_4gpu_auto.yaml \
     scripts/v0_3_29m/bench_musa.py --config /root/autodl-tmp/NeoBERT_archive/v0_3_arch_scout/A1/matched_random/training_config.yaml

   MUSA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --config_file conf/accelerate_eeg_musa_4gpu_auto.yaml \
     scripts/v0_3_29m/bench_musa.py --config /root/autodl-tmp/NeoBERT_archive/v0_3_arch_scout/A2/matched_random/training_config.yaml
   ```
   Confirm all 6 checks pass on all 4 ranks: `all_params_gradded`, `grads_nonzero`, `all_params_updated`, `groups_updated`, `ema_matches_formula`, `layer_kinds`.
4. **Stage 2 — Execution priority** (with Safe seed42 frozen; all arms share identical `5e-4`, `0.25/1.0/0.5`, original Safe mask, `990` warmup, `11,000` steps, `g2499`):
   - **P0**: Short pilot + full **11k-step `A1`** (`cscscscscscs`) — cleanest causal mixer contrast vs `A0` (`Safe`).
   - **P0/P1**: **`Safe` seed43** replication (if budget >= 32h) and full **11k-step `A2`** (`xsxsxsxsxsxs`, conditional on Stage 0/1 MUSA throughput and pilot `grad_norm` stability).
   - **P2** *(if budget remains)*: `A3_X` / `A3_C` (100% context reachability at depths 7/12) or winning-arm seed43.
   - **Primary locked endpoint**: `EEGMMIDB` `locked_84` 5-fold subject-macro BA at `FINAL`, `student`, `final_norm`, `valid_mean` (Holm-corrected over `{A1-A0, A2-A0}`), plus full secondary matrix (`B3/B0/B6`, `Sleep-EDF`, `Seizure AP`, `W1–W6`, `Gram`, `valid tok/s`, `GPU·h`).
