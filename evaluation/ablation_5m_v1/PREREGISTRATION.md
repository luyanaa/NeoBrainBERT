# NeoBrainBERT-5M 架构消融实验预注册方案（v1）

> **状态**：Stage 0 本地筹备完成并冻结（零 GPU、零远端改动；未修改 `checkpoints/` 与 `evaluation/protocol_v1/`）。
> **算力与租期**：复用已续租至 `2027-01-05 19:30:41 UTC+8` 的 `seeta-neobert`（4×MTT S4000），全部隔离新目录运行。
> **历史归档关系**：29M v0.1 中的旧 D1–D4 / Stage 0–2 记录继续保持 `ARCHIVED_UNEXECUTED` 原状；本文件为新立版本 `NeoBrainBERT-5M-Ablation-v1`。

## 1. 五臂定义与精确参数核账

| 臂 ID | 比较族 | 拓扑结构 | `model_type` | 编码器参数 | 较基线差值 | 配置文件 |
|---|---|---|---|---:|---:|---|
| `A0_TS` | `baseline` | `[t, s] x 6` | `neobert` | 5,376,962 | +0 (+0.000%) | `conf/ablation_5m/arm_a0_ts_baseline.yaml` |
| `A1_CONV` | `A_temporal_mixer` | `[c, s] x 6` | `neobert` | 5,391,938 | +14,976 (+0.279%) | `conf/ablation_5m/arm_a1_conv_t.yaml` |
| `B1_FULL` | `B_spatiotemporal_topology` | `[f] x 12` | `neobert` | 5,376,962 | +0 (+0.000%) | `conf/ablation_5m/arm_b1_full_joint.yaml` |
| `B2_PAR` | `B_spatiotemporal_topology` | `[p] x 12` | `neobert` | 5,376,962 | +0 (+0.000%) | `conf/ablation_5m/arm_b2_parallel_cc.yaml` |
| `C1_LUNA` | `C_spatial_bottleneck` | `LUNA Q=16, [t, s] x 6` | `luna` | 5,716,802 | +339,840 (+6.320%) | `conf/ablation_5m/arm_c1_luna_q16.yaml` |

- **D3 修正说明**：`A1_CONV` 使用新增的 `TemporalConvMixer`（`kind='c'`，`pw-dw(k=7)-SiLU-pw`，`M=384`，全无偏置）**严格替代** `TemporalAttention`，而非旧评审误认的 Conformer 叠加 `conv_kernel=7`。
- **B2 说明**：`ParallelCrissCrossAttention`（`kind='p'`）在 5M `num_heads=4` 下均分为 2 个空间头（3D xyz AxisRoPE）+ 2 个时间头（1D t AxisRoPE），共享 `qkv`/`wo`，禁用通道下标 ACPE。
- **C1 说明**：`LUNAEGNeoBERT(Q=16)` 保持原生 `intermediate_size=768`（+6.320% 参数如实披露），并在 `objectives.py` 中启用 `output_layers=self.depths`（仅解码 3/13 个 tap，数值逐位一致）。
- **不含 Hydra**：第一批排除 Hydra（避免 `fp32` 局部段吞吐及改 gate 结构混杂）。

## 2. 冻结语料容量与重叠审计摘要

- **供体快照**：29M v0.1 终态 gen-`2499`（`checkpoint_00038837_k4secrot`，116 数据集，4,798 分片）。
- **训练 / 验证窗口**：`1,389,450` 训练窗口 / `2,747` 固定验证窗口（`ds002778`、`lemon`、`nmt`）。
- **Token 容量**：dropout 前训练有效 token `2,245,818,270`；按 10% `channel_dropout` 折算单遍约 `2,021,236,443`，cap=4 上限约 `8,084,945,772`。
- **主预算 `B = 1B` 有效 token**：估计平均曝光约 **0.49×**（仅占 cap=4 上限的 12.4%）。
- **重叠审计状态**：`unresolved`。名称层面无 `eegmmidb`/`physionetmi`/`bnci2014_001`/`bcic_2a` 精确命中，但预训练含 22 个 MI/BCI 相近数据集且未做信号级去重，故下游结果一律表述为“跨被试/跨数据集迁移”，**禁止宣称 OOD-Unseen**。

## 3. 锁定划分与功效模拟（N=84 vs N=17）

- **Legacy Dev（21 人，仅调读出/排障）**：已与 `evaluation/protocol_v1/splits/p0_1_folds.json` 及 `_select_subjects(105, 42)` 逐人校验一致。
- **Locked Eval Pool（84 人，5 折 subject-grouped）**：折大小 `[17, 17, 17, 17, 16]`，互斥检查 0 重叠，`split_sha256 = 6cc3ab35b548ef52321fc8c859efa6ca38d9465ca368392984420b2fc9732e9e`。
- **功效校准**（源自实测 `valid_mean_last`，`SD(C5) = 4.99 pp`，`C5−Random diff_SD = 7.85 pp`）：

| 假设场景 | `N=17` Bonf CI 半宽 (pp) | `N=17` MDE80% Holm-4 (pp) | `N=84` Bonf CI 半宽 (pp) | `N=84` MDE80% Holm-4 (pp) | `N=84` 在 δ=2pp 功效 (single-alt) |
|---|---:|---:|---:|---:|---:|
| 臂间相关 `0.50` (diff SD `4.99 pp`) | ±3.41 | 4.49 | ±1.39 | 1.85 | 0.868 |
| 臂间相关 `0.65` (diff SD `4.18 pp`) | ±2.85 | 3.75 | ±1.16 | 1.55 | 0.967 |
| 臂间相关 `0.75` (diff SD `3.53 pp`) | ±2.41 | 3.17 | ±0.98 | 1.31 | 0.996 |
| 臂间相关 `0.85` (diff SD `2.73 pp`) | ±1.87 | 2.46 | ±0.76 | 1.02 | 1.000 |
| 保守上界 C5−Random SD (`7.85 pp`) | ±5.35 | 7.06 | ±2.19 | 2.91 | 0.430 |

- **BNCI2014_001 预案判定**：`OPTIONAL_SECONDARY: N=84 MDE80%(Holm k=4, rho=0.65)=1.55 pp <= 2.50 pp (conservative C5-vs-Random SD gives 2.91 pp; equivalence within +/-1.0 pp still requires rho>=0.75-0.85, so BNCI2014_001 remains a recommended secondary transfer benchmark if dataset access & alias audit are cleared).`

## 4. Stage 1 / Stage 2 执行与统计纪律

- **种子解耦**：所有臂固定 `data.data_seed=42` 与 `data.augment_seed=42`，`trainer.seed ∈ {42, 43, 44}` 仅驱动模型初始化与掩码流。
- **Stage 1（隔离 4×S4000）**：
  1. 硬链构建 gen-2499 冻结缓存（不触碰 29M）：
     ```bash
     python3 scripts/rcist/freeze_training_cache.py --primary-cache-dir /root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/cache --primary-output-dir /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run --target-root /root/autodl-tmp/NeoBERT_data/eeg_ablation_5m_g2499 --disk-reserve-bytes 161061273600
     ```
  2. 每臂 400 步 bf16 微基准，实测 `valid_tokens/step`、`tok/s`、峰值显存、ZeRO-2 梯度完整性及 L1 `strict_load`；确认 `B1_FULL` 与 `C1_LUNA` 显存/吞吐与 `A1_CONV` grouped Conv1d MUSA 算子正常。
  3. 对称 LR 短跑：`{1.5e-4, 3e-4, 5e-4, 1e-3}` @ 100M tokens（`seed=42`），各臂按固定离线 J1–J4 验证面板 + Panel B 健康门禁各自锁定唯一 LR。
  4. 写入各臂 `max_steps = decay_steps = round(B_target / tokens_per_step)`、`warmup_steps = round(0.05 * max_steps)`，确保完整余弦退火（禁止靠 `exposure_max_valid_tokens` 硬停）。若总时长超出租期余量，所有臂同步等比例下调 `B_target`。
- **Stage 2 主跑**：按 **seed 轮转**（先跑完 `seed 42` 全部 5 臂，再 `seed 43`，再 `seed 44`），导出独立 `CN5_*` L1 bundle。
- **下游锁定评测**：主终点为 MI subject-macro BA（`N=84` 5-fold subject-grouped，depth 12 / `final_norm` / `valid_mean`，每臂配 matched random-init 对照报告 `BA_PT` 与 `BA_PT - BA_random`，Holm `k=4`, `α=0.05`, `δ=1.0 pp`, 10,000 次配对被试 bootstrap `seed=20261225`）。并列报告 EC/EO、跨 montage `[64, 32, 19, 8]`、反事实干预及 `BA vs GPU·hour` 帕累托前沿。
- **产物哈希清单**：

  - `arm_a0_ts_baseline.yaml`: `c8a2cb695e6385240d756ab35449d2bbb3d74f99024b6efe2f263a7e597e177e`
  - `arm_a1_conv_t.yaml`: `3a17b3a3cd9566ee4274e54f55ebf04a26b8e199f9aa9226c33134ad407709ad`
  - `arm_b1_full_joint.yaml`: `3d10cf01ef6744bb497293506c64f431efb996342b9e8206b724dd8b87b5818a`
  - `arm_b2_parallel_cc.yaml`: `f0be2e1ab86916132aacab90b6fb94a2a3ad1a59ef429d17b8a960313ebaeb55`
  - `arm_c1_luna_q16.yaml`: `bae003ec60f002bcd87464c90f34f5942523f00c040e7fe7a989348b6bda7eb1`
  - `corpus_capacity_audit.json`: `6708f9e26573e43949b15c21d00712c33a9890547c0efd9a574d50a993e8c4fb`
  - `eegmmidb_splits_v1.json`: `8e7b302807756759dbc633a6a61b708de7c1d4c520b029d29ecc4f815ee7846c`
  - `power_simulation.json`: `63b999031739ac7fbee19fd054678a9a29d5440cc10261ec6efce857b4537c12`
  - `source_overlap_audit.json`: `a293885ce999cf6ecb0e949a6a4401a2668201b85765bd96062e9f4588e7000b`
  - `stream_frozen_g2499.yaml`: `b436152b295f5617e6a7ed49b98a36c80499013bc930de8a4f61fb681a24fa11`
