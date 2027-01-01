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

## 5. Stage 1A 实测补充（2026-12-30）

- **400 步 bf16 微基准**（`stage1_microbench_summary.json`、`stage1_microbench_c1fix_summary.json`；全 5 臂 `skip=0`、`sdpa_fp32_warnings=0`、`strict_load_ok=true`、`valid_tokens_per_step=198,229.42`）：

| 臂 ID | 编码器参数 | 稳态 `tok/s` | `val_L1` | `global_eff_rank` | `ch_var` | `online_target_cos` | `pair_cos` | `peak_vram` | 健康门禁 | 预计 S1B (4 LR) | 预计 S2 (3 seed×1B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `A0_TS` | 5,376,962 | 40,206 | 0.3222 | 64.24 | 0.8676 | 0.8272 | 0.1001 | —¹ | PASS | 3.164 h | 21.177 h |
| `A1_CONV` | 5,391,938 | 45,067 | 0.3540 | 68.10 | 0.8404 | 0.8625 | 0.1158 | —¹ | PASS | 2.865 h | 18.941 h |
| `B1_FULL` | 5,376,962 | 29,701 | 0.3200 | 58.60 | 0.6983 | 0.8332 | 0.2946 | —¹ | PASS | 4.141 h | 28.508 h |
| `B2_PAR` | 5,376,962 | 35,803 | 0.3256 | 64.50 | 0.8671 | 0.8246 | 0.0927 | —¹ | PASS | 3.503 h | 23.725 h |
| `C1_LUNA` (初测) | 5,716,802 | 63,108 | 0.1250 | **3.22** | **4.95e-6** | **-0.0877** | 0.0798 | —¹ | **FAIL (塌缩)** | — | — |
| `C1_LUNA` (修复) | **5,717,194** | **58,798** | 0.3867 | **64.75** | **0.6396** | **0.7683** | 0.1778 | **6,226 MiB** | **PASS** | 2.290 h | 14.623 h |

¹ 初轮 `mthreads-gmi` 正则未匹配 `XMiB(YMiB)` 格式，已在 `C1_LUNA` 复测前修复。

- **`C1_LUNA` 塌缩诊断与修复**：初版 `unify` 与 `channel_decoder` 交叉注意力忽略 `latent_xyz` 空间几何且输出缺少 `RMSNorm`，导致第 0 步即发生方差萎缩（`norm=1.05`、`std_mean=0.0157`、`ch_var=1e-6`、`pair_cos=0.956`）。在两处 `_CrossAttention` 加入可学习下界高斯 RBF 空间偏置（`beta_min=2.0`, `beta_init≈6.02`）及 `latent_in_norm` / `decode_norm`（+392 参数，总计 `5,717,194`，较 `A0_TS` `+6.328%`）后，400 步复测全部健康指标与 `A0_TS` 对齐且吞吐仍达 `1.46×`。
- **Stage 1B 启动**：5 臂 × 4 LR（`{1.5e-4, 3e-4, 5e-4, 1e-3}`）× `504` 步（`warmup=25`，100M tokens，`seed=42`，`data_seed=42`），总预计 `~15.96 h`；已于 `seeta-neobert` 独立 `screen -dmS stage1b_lr_scout` 后台启动（`--resume`），日志见 `/root/autodl-tmp/NeoBERT_logs/ablation_5m_v1/stage1b_lr_scout/runner.log`。
- **C1 Spatial Sanity Check（独立 CPU 验证，`c1_spatial_sanity_check.json` / `C1_SPATIAL_SANITY_REPORT.md`）**：
  - 排除位置先验主导：`C1_LUNA_400step_student` 的 $R_{\mathrm{pos}} = 2.0\times 10^{-5}$、$R_{\mathrm{bcast}} = 1.3\times 10^{-5}$、$R_{\mathrm{dyn}} = 0.7080$（EMA：$R_{\mathrm{pos}} = 5\times 10^{-6}$、$R_{\mathrm{dyn}} = 0.7661$）；排列等变性 `max_abs = 3.10e-6`；`perm_eeg_only` 使 $V_C^{\mathrm{dyn}}$ 从 `0.558` 降至 `0.228`。
  - 结构性观察（非塌缩，留作下游解读）：无每通道残差直连导致 `uniform_coords` 时 $V_C = 0$（`eeg/xyz` 梯度比 `0.48×`、`self/other = 3.94×`，对比 `A0_TS` 为 `11.65×` / `397.73×`）；16 个 Fibonacci 球面锚点有效使用 `12.67/16`（`11/16` 高于 `1/32`），底部接近 `z < -0.5` 无电极区的 2–3 个锚点自然低权重（`0.0012–0.010`）。
  - **Matched Random Baseline 锁定规则**：所有 `C1_LUNA` 预训练增益（`BA_PT - BA_random`）**强制使用修复后的 RBF + `RMSNorm` 架构**（`5,717,194` 参数、`spatial_log_beta = 4.0`、`latent_in_norm = 1.0`、`decode_norm = 1.0`），严禁混用旧版未修复基线；已由单元测试 `test_luna_matched_random_preserves_rbf_and_rmsnorm` 锁定。
  - **正式验收与冻结**：修复版 `C1_LUNA`（`5,717,194` 参数）正式通过 Stage 1A 验收并冻结用于 Stage 1B 与 Stage 2；`grad_eeg / grad_xyz` 受输入单位、坐标归一化与维度影响，仅作同协议诊断，不解读为绝对相对依赖比。
- **Stage 2 里程碑快照规范（更新锁定）**：
  - 全部 5 臂 × 3 种子（`42, 43, 44`，固定 `data_seed=42`, `augment_seed=42`）统一保存 **`Init (0) → 100M → 250M → 500M → 750M → 1B`**（`thresholds=[0, 100000000, 250000000, 500000000, 750000000, 1000000000]`，`trigger_on=[total]`，`export_step0=true`，`export_final=true`）。
  - 每份里程碑保留 `student`、`teacher_ema`、`predictor`、`model_config.yaml`、`training_config.yaml`、`metrics.json`、实际 token 计数与 `dataset_manifest.json`（数据指纹），支撑架构对比、训练动态、空间归纳偏置及表征演化分析。
- **后续工作优先级（P0–P3）**：
  - **P0**：Stage 1B 剩余 LR scout；Stage 2 五臂 × 三种子 × 1B；Alignment v2 `run1–4`；29M 与 5M checkpoint 异地备份核验。
  - **P1（独立离线机制附录，不改训练与预注册主终点）**：① 空间频率响应（归一化 kNN 图 Laplacian 特征模增益 $G_l(k)$）；② Montage robustness（`64/32/19/8`、随机缺失 `10/25/50%`、局部缺失、坐标抖动 `2/5/10 mm`，严格区分物理删通道 vs 置零）；③ Latent utilization trajectory（有效 query、熵、frame rank、梯度范数与逐 query 留一消融贡献）；④ 完整 $C\times C$ 空间混合矩阵 $M_{ij}$（同/对侧、`C3↔C4`、测地衰减、有效半径及演化）；⑤ `C5` 新旧评测协议差异归因；⑥ `run1` / `BNCI2014_001` Bakas × 深度探索性交互检验 $I=(\Delta_{\text{last}}-\Delta_{\text{mid}})_{\text{Bakas}}-(\Delta_{\text{last}}-\Delta_{\text{mid}})_{\text{None}}$。
  - **P2（视租期余量）**：`A0_TS`、`A1_CONV` 延长至独立 2B 实验。
  - **P3（下一轮版本，当前冻结；待 Stage 2 确认空间响应与下游任务关系后再实施）**：LUNA v2 候选路线：

| 版本 | 修改 | 主要检验假设 |
|---|---|---|
| `C1` | 当前冻结版本（RBF + RMSNorm，5,717,194 参数） | 原始基准 |
| `C2` | 头皮覆盖优化的 16 anchors（语料电极分布 spherical k-means / 带覆盖约束 FPS） | 低利用 query 是否浪费容量 |
| `C3` **[优先]** | `C1` + gated local residual / 分离低频与高频路径：$Z_{\text{global}}=\operatorname{LUNA}(X,P)$，$Z_{\text{local}}=X-\operatorname{Smooth}_G(X)$，$H=D(Z_{\text{global}},P)+\alpha_l W_l Z_{\text{local}}$（严格遵守 JEPA 可见性 mask） | 空间高频衰减是否影响 MI |
| `C4` | `C2` + gated local residual | 两项改进是否互补 |
| `C5-LUNA` | 多尺度 RBF | 不同空间尺度是否互补 |
- **租期余量提示**：Stage 1B + Stage 2 (3 seed × 1B) 合计预计 `~122.9 h`（~5.12 天），距 `2027-01-05 19:30:41 UTC+8`（`11:30:41 UTC`）余量约 `~28 h`；待 Stage 1B 完成后核定各臂唯一 LR 及是否等比例调整 `B_target`。

## 修订附录（2026-12-31）：Stage 2 锁定 LR 启动、Stage 1C 延后与 `Mid` 次级终点

- **Stage 2 立即按预注册锁定 LR 启动（不等待扩探）**：采用 Stage 1B 20/20 全过门禁结果（`A0_TS = 1.5e-4`, `A1_CONV = 1e-3`, `B1_FULL = 1.5e-4`, `B2_PAR = 1.5e-4`, `C1_LUNA = 1.5e-4`），保证五臂超参数搜索预算完全对称；种子轮转 `42 → 43 → 44`，`data_seed=42`、`augment_seed=42` 锁定，`B_target = 1B`（`5,045` steps，`252` warmup）。
- **Checkpoint 协议**：每个 run 导出 `Init → 100M → 250M → 500M → 750M → 1B`（共 **90** 个 L1 bundle，含 `student`、`teacher_ema`、`predictor`、配置、指标、数据指纹与 `SHA256SUMS`）；恢复用完整 checkpoint 滚动保留最近 2 个。
- **Stage 1C 延后为补充实验**：针对 Stage 1B 五臂均命中边界（`A0_TS/B1_FULL/B2_PAR/C1_LUNA` 命中下界 `1.5e-4`，`A1_CONV` 命中上界 `1e-3`）的对称扩探（例如 `7.5e-5` / `2e-3`），登记为 **Stage 2 完成后的独立 Stage 1C 补充实验**，不改变 Stage 2 主表预注册设计。
- **预先声明 `Mid`（`block_5`）为次级评估终点**：受 29M BNCI2014_001 初步跨被试结果（`C5` 中间层提升 `+6.0~+10.4 pp` 而最后一层仅 `+0.14 pp`）启发，将 `Mid`（`block_5`）**预先声明为次级读出终点**，原冻结的 **`Last` 主终点保持不变**，避免事后择层。
- **执行顺序**：`1. Stage 2 (15 runs, ~35–46h)` → `2. Stage 1C 对称扩探 (~2.7h)` → `3. 五臂离线机制诊断` → `4. A0/A1 独立 2B × 3 seeds (~32–39h)` → `5. 最终完整校验与备份 (12h)`。
