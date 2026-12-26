# NeoBrainBERT Evaluation Protocol v1.0

版本：1.0。模式：`preparation_only`。适用对象：已暂停的 29M 单次预训练轨迹及其 EMA；不包含恢复预训练或 GPU 实验授权。远端检查点盘点时间为 `2026-12-25T19:05:28+08:00`，静态 UID 容量审计时间为 `2026-12-25T19:14:13+08:00`。本文的实验设置是预先规定的评估方案，不是已经测得的模型结果。

## 🔒 1. 范围、隔离与结论边界

本协议回答三个问题：表征是否健康，冻结表征是否具有可迁移的任务信息，以及增加训练暴露是否仍带来可辨识的增益。JEPA 预测损失只是其中一项证据，不能替代标签任务与捷径对照；I-JEPA 的目标表征预测思想见原始论文[^2]，本文 EEG 掩码、门槛与统计规则均为项目自己的评估约定。

所有新文件、离线复制、派生权重、特征和报告仅写入 `evaluation/protocol_v1/`。当前目录中只有协议与清单，没有导入模型权重、锁定标签测试集或运行 GPU 评估。

| 允许的筹备操作 | 禁止的操作 |
| :--- | :--- |
| 本地协议、schema 与执行计划编写；已有源码静态核查；远端只读盘点 | 写入 `/root/autodl-tmp/NeoBERT_logs/pretrain_29m/run` 或远端数据 |
| 后续经授权将 L1/L0 只读复制到隔离目录，CPU 离线提取 | 调用 live trainer、MilestoneExporter、resume 或修改 cosine LR |
| 审计既往实际暴露，提出未来排除清单 | 将评估数据加入 growing pretraining corpus；以未来排除抹除过去暴露 |
| 独立记录 gate 的 pass / fail / blocked | 清理 stream cache、释放 `checkpoint_00019872_p9rmo_l1` snapshot pin、提高 `max_window_exposure` |

保持 `paused_for_data`。不重启、不 signal Producer PID `109479`、growing supervisor PID `360137`、priority supervisor PID `603515` 或 `neobert-29m-monitor`。5M/ptrace 相关源码、配置、测试与运行态不在本次修改范围内；不读取或输出凭据文件。P0 gate 全部通过也只是决策证据，**不构成恢复授权**。

### 1.1 状态用语

- `verified`：源码或只读资产审计支持的事实；说明来源和时间。
- `not_run`：方案已定义但实验未执行；指标必须为空，不填零。
- `blocked`：所需权重、标签、访问权限或 runner 尚缺。
- `not_identifiable`：现有日志不足以识别该量，例如真实观测 channel-time 并集。
- `unresolved`：别名、重复源或历史重叠未闭合；禁止宣称 OOD-Unseen。

### 1.2 已确认模型规模与 scaling 边界

C5 属于 **29M F0 EEGNeoBERT**，不是 5M Tiny。`conf/eeg_pretraining_29m_musa.yaml` 锁定 hidden size 448、12 blocks、7 attention heads、intermediate size 1792，交替 `[t,s]×6`；JEPA depths `[3,7,12]`，TC-SIGReg weight 0.05，SADL diagnostics 开、loss 关。29M 是配置的模型规模标签；本次未加载权重，不能据此报告重新实测的精确参数数。

将其定位为**首个可系统评估的 29M 基线候选**，效果仍待测。200M–300M 的结论需要更多经 source 去重的独立数据、受控的中间规模模型、同协议任务和独立预训练重复；单条 29M growing/replay 轨迹不能证明扩大参数一定有效，也不能给出因果 scaling law。
## 🧭 2. E0–E5 分级、优先级与恢复前门槛

```mermaid
flowchart TD
    accTitle: Isolated Evaluation Evidence Workflow
    accDescr: Immutable checkpoints and audited splits feed fixed diagnostics and frozen probes, then transfer and saturation decisions; optional fine tuning never authorizes training resume.
    asset_inventory["只读资产盘点"] --> e0_audit["E0 身份、暴露与泄漏审计"]
    e0_audit --> e1_health["E1 固定 JEPA 与逐层健康度"]
    e0_audit --> e2_probe["E2 冻结探针与组件对照"]
    e2_probe --> e3_transfer["E3 跨域与鲁棒性"]
    e0_audit --> e3_transfer
    e1_health --> e5_decision["E5 饱和度与决策证据"]
    e2_probe --> e5_decision
    e3_transfer --> e5_decision
    e2_probe -.-> e4_adapt["E4 P2 少样本与微调"]
    e3_transfer -.-> e4_adapt
    e5_decision --> keep_paused["保持暂停；另行授权"]
```

| 层级 | 优先级 | 必要前置 | 主要证据与输出 | 恢复前要求 |
| :--- | :--- | :--- | :--- | :--- |
| E0 | P0 | 只读资产盘点 | 不可变权重、身份/源重叠、暴露审计 | 主比较资产和划分可信；未解去重不得支持 unique-hour/OOD 结论 |
| E1 | P0 | E0 | 固定 J1–J4、逐层统计、捷径矩阵 | 无未解释的数值异常或表征坍缩；禁止用耦合 live val 排序 |
| E2 | P0 | E0 | Legacy dev、locked test、六臂交换与深度截断 | 读出在 dev 冻结；subject-disjoint test 完成；组件结论有对照 |
| E3 | P0 | E0、E2 | 至少一个有共同标签语义的跨数据集任务，跨被试与鲁棒性 | 数据访问、标签和 ID/OOD 已核实；未完成不能当作通过 |
| E4 | P2 | E0、E2、E3 | 少样本与有界微调 | 非本轮恢复前必需；不得取代 E2/E3 |
| E5 | P0 | E0、E1、E2、E3 | 单轨迹饱和曲线、被试级区间、决策清单 | 信息不足、退化或 P0 缺口均保持暂停 |

恢复前必要 gate 严格为 `E0, E1, E2, E3, E5`；E4 为 P2 交付。每个 gate 分别保存 `status`、证据路径、资产 hash、未解问题与可支持的结论。准备完成不等于 gate 通过。

### 2.1 逐项结果交付顺序

E0–E5 是证据层级；P0-1…P2 是交付顺序，不要求等全套结束。每项只等待自身不可变权重、身份/划分/标签前置；缺口只阻塞受影响项，未闭合去重不支持 OOD 结论。P0-3 可先交付描述性 E5 曲线，但最终 E5 gate 仍要求 E0/E1/E2/E3。

| 顺序 | 首要结果 | 独立产物 | 当前状态 |
| :--- | :--- | :--- | :--- |
| P0-1 | C5 vs Random Init，MI mid/last | `reports/p0_1_mi_random.csv` | 待测 |
| P0-2 | C5 Student vs Teacher，同一 S1 设置 | `reports/p0_2_student_teacher.csv` | 待测 |
| P0-3 | R0、C1–C5 与实际曝光阶段曲线；C4→C5 边际增益 | `reports/checkpoint_probe_curve.csv`、`reports/c4_c5_marginal_gain.csv` | 待测 |
| P0-4 | Stem-only vs Full Encoder，含随机两臂 | `reports/p0_4_stem_encoder.csv` | 待测 |
| P0-5 | 全层 effective rank 与 temporal ratio | `diagnostics/layer_health.csv` | 待测 |
| P1-1 | EC/EO 跨数据集迁移，原生共同语义 | `reports/p1_1_ec_eo_transfer.csv` | 待测；标签/访问缺口单列 |
| P1-2 | Subject ID / Dataset ID 捷径探针 | `reports/p1_2_identity_shortcuts.csv` | 待测 |
| P1-3 | Exposure-conditioned 0–4 匹配评估 | `diagnostics/exposure_conditioned.csv`、`reports/exposure_generalization_gap.csv` | 待测 |
| P1-4 | Temporal shuffle / channel dropout | `reports/p1_4_temporal_channel.csv` | 待测 |
| P2 | Few-shot 与 fine-tuning | `reports/e4.csv` | 待测 |

逐项公开 coverage、缺失原因、hash、预声明终点与区间；未运行写 `null/not_run`，不写“执行中”。首次 locked-test 访问前冻结全部比较族，不能根据流式结果换层/读出或只选有利项发布。P1 是交付排序，不降低 E3 恢复前要求；E4 改为 P2 交付，仍非必需 gate。
## 📦 3. 检查点谱系与不可变权重

### 3.1 主检查点

完整 15 个 L1 bundle、时间、generation、exposure 和已公布 SHA-256 保存在 `manifests/checkpoint_inventory.json`。以下是主比较；不能用名称中的触发阈值代替实际 token 数。

| ID | 资产 | step | 实际 `valid_tokens` | `fresh_tokens_total` | observed UID 数 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| R0 | `T29_000000M` | 0 | 0 | 0 | 0 |
| C1 | `T29_000100M` | 640 | 101,311,560 | 33,032,460 | 43,147 |
| C2 | `T29_000500M` | 2,820 | 500,491,770 | 143,115,210 | 137,842 |
| C3 | `T29_001000M` | 5,580 | 1,001,349,060 | 282,670,740 | 258,731 |
| C4 | `T29_003000M` | 15,720 | 3,003,795,000 | 876,188,910 | 686,892 |
| C5 | paused L0 `checkpoint_00019872_p9rmo_l1` | 19,872 | 3,851,826,120 | 1,084,857,510 | 815,908 |

C1-EMA 至 C4-EMA 使用同 bundle 的 `teacher_ema.safetensors`；C5-EMA 需从 L0 离线恢复。R0 EMA 只作初始化一致性检查。`T29F_*` 是 first-draw token 触发点，不能称作 source-deduplicated unique-token 检查点。密集轨迹按实际 step 排序，将 `T29_*` 与 `T29F_*` 合并为同一次运行的相关观测。

L1 必需资产为 `student.safetensors`、`teacher_ema.safetensors`、`predictor.safetensors`、`exposure_state.npz`、`dataset_manifest.json`、`validation_panel.json`、`metrics.json`、`model_config.yaml`、`training_config.yaml`、`git_commit.txt` 与 `SHA256SUMS`。已盘点所有 bundle 的清单存在性；**尚未通过本地导入重新核算全部权重校验和**。导入时逐文件核验，失败即停止，不随机补缺失参数。

#### 曝光驱动阶段，不按完成百分比选点

主选择为 R0 + 最近的真实归档曝光阶段 + C5，不额外训练。用户的曝光 E1–E5 在清单中命名 **X1–X5**，避免与评估层级 E1–E5 冲突。选择轴是 `mean_window_exposure`，不是 `T/U`；非零 L1 中取绝对距离最小者，同距按最早 step、资产名裁决，C5 单独保留。

| 阶段（用户标签） | 目标 mean exposure | 最近真实资产 | step | 实际 mean exposure | 绝对偏差 |
| :--- | ---: | :--- | ---: | ---: | ---: |
| X1（E1） | 1.0× | `T29_000010M` | 80 | 2.266142× | 1.266142 |
| X2（E2） | 1.5× | `T29_000010M` | 80 | 2.266142× | 0.766142 |
| X3（E3） | 2.0× | `T29_000010M` | 80 | 2.266142× | 0.266142 |
| X4（E4） | 2.5× | `T29_000010M` | 80 | 2.266142× | 0.233858 |
| X5（E5） | 3.0× | `T29F_000030M` | 580 | 2.891066× | 0.108934 |

最早非零归档已为 2.266142×；不存在 <2.266× 的非零归档，也没有精确 1/1.5/2/2.5× 点。X1–X4 合并一次评估，不能当作四个独立阶段或插值出指标；五个目标实际只有两个不同资产。3× 的邻近参考包括 C1=2.875475× 与 `T29_000300M`=3.139496×。growing corpus 增加分母，曝光并不单调：C2→C3 的 window mean 从 3.366287× 降到 3.312599×；`T29F_000300M`→`T29_002000M` 的 T/U 从 3.547266× 降到 3.401040×。不能以平均曝光轴重排时间先后。

#### Exposure / probe 曲线模板

`U=fresh_tokens_total` 是首次 UID draw 的有效 tokens；`T=valid_tokens` 是含重复的有效 draws。`T/U` 是 token 加权 draw 比，不是 window mean，更不是 source-deduplicated unique 数据量。R0 的两种比值都未定义。下表保留 C1–C5 时间锚点，曝光阶段作补充，不以重复资产填充曲线。

| ID | U | T | T/U | window mean | MI BA mid / last | EC/EO BA | OOD |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| R0 | 0 | 0 | 未定义 | 未定义 | 待测 / 待测 | 待测 | 待测；身份未解 |
| C1 | 33,032,460 | 101,311,560 | 3.067030× | 2.875475× | 待测 / 待测 | 待测 | 待测；身份未解 |
| C2 | 143,115,210 | 500,491,770 | 3.497125× | 3.366287× | 待测 / 待测 | 待测 | 待测；身份未解 |
| C3 | 282,670,740 | 1,001,349,060 | 3.542457× | 3.312599× | 待测 / 待测 | 待测 | 待测；身份未解 |
| C4 | 876,188,910 | 3,003,795,000 | 3.428250× | 3.444712× | 待测 / 待测 | 待测 | 待测；身份未解 |
| C5 | 1,084,857,510 | 3,851,826,120 | 3.550536× | 3.561460× | 待测 / 待测 | 待测 | 待测；身份未解 |

固定 29M mid=depth 6/pre_final_norm（tap 5）、last=depth 12/final_norm（tap 12）；raw/affine-free 为次级。Student/EMA 分栏，任务、split、readout 与 coverage 不随 checkpoint 改变。未执行指标在 JSON 中均为 null/not_run。
### 3.2 C5/C5-EMA 的 CPU 离线提取契约

`EEGTrainer` 在 `exited_paused=True` 时跳过 L1 milestone 导出，因此 C5 不能假定已有标准 L1。已盘点 L0 的 `COMMITTED`、`manifest.json`、`trainer_state.json`、`exposure_state.npz`、`zero_to_fp32.py` 和如下模型状态：

- `pytorch_model/mp_rank_00_model_states.pt`，约 293.6 MB。
- `pytorch_model/bf16_zero_pp_rank_{0,1,2,3}_mp_rank_00_optim_states.pt`，四份 ZeRO-2 optimizer shard，各约 89.7 MB。
- `COMMITTED` 内容为 `fc29d158509227826d9d18142b07fcc330e84db1914a57f21747bfb3740ed1ed`；这是提交标记，不能代替所有文件的 checksum。
- config fingerprint 为 `028a534d6e2a7d0b452ecd29cb9b6987e0a66e69dd61061c9e135024966f9adf`；C5 的 git commit 尚未确认，不从 C4 推填。

提取顺序：只读复制完整 committed L0 → 核验 manifest/文件 → 在隔离 CPU 进程检查真实 tensor key、shape、冻结参数布局 → 从全部四份 optimizer shard 重建 fp32 trainable master weights → 单独恢复 frozen `teacher_ema` → 严格加载同配置 student/EMA → 输出 safetensors、配置、来源/工具版本、逐文件 hash 与 lineage。

简单把 bf16 module 值转 fp32 不等于恢复 fp32 master weights，不能与 L1 `MilestoneExporter._deepspeed_fp32_params` 约定混用。未读取 tensor 布局前不预填 key prefix；不得调用 live exporter、构建 live trainer 或恢复训练以获取 C5。当前状态 `not_extracted`。

### 3.3 历史参考

`R1-A7` 与 `R1-S1` 保留为独立历史参考 ID，不能冒充 29M R0/C1–C5。源码存在，但远端盘点未找到对应权重、历史逐被试预测和 S1 结果文件。恢复历史比较必须同时取得原权重、配置、预处理、subject split、标签映射、seed 与预测 hash；缺失时只报告缺口，不复写历史显著性。

## 🔍 4. E0：数据身份、实际暴露与泄漏审计

### 4.1 五种计数及不可识别量

| 量 | C5 已核实值 | 定义与使用边界 |
| :--- | ---: | :--- |
| `exposure.valid_tokens` | 3,851,826,120 | 所有 rank/step 累积的有效 token draws，含重复暴露，不含 padding |
| `fresh_tokens_total` | 1,084,857,510 | `_first_exposure_tokens()` 按 `window_uid` 首次 draw 去重的有效 token；在在线通道 dropout 后计数 |
| `exposure_state.npz:new_tokens` | 1,091,331,810 | draw 时 shard birth generation 等于 active generation 的 token；不是 UID 首次暴露 |
| `static_uid_tokens_before_dropout` | 1,158,201,960 | 815,908 个 observed UID 的 manifest 有效电极 × patches；计入 dropout 前完整电极支持 |
| `static_total_tokens_before_dropout` | 4,112,105,580 | 上述静态容量乘 UID draw 次数求和；仍不是实际 dropout 后 `valid_tokens` |
| `true_unique_observed_channel_time_tokens` | 未识别 | 各次 draw 存活电极的 channel-time 支持并集；现有聚合日志不能重建 |
| `source_deduplicated_unique_hours` | 未计算 | 跨 release/数据集/重叠区间去重后的源录制时长 |

`new_tokens - fresh_tokens_total = 6,474,300`，是口径差异，不是擅自校正其中一个数的理由。两者都不是 source-level 唯一数据量。

已审计全部 1,319 个 view-relative window manifests，815,908 个 observed UID 全部映射成功，缺失数为 0。静态容量按 `bit_count(valid_mask_hex) × (window_samples / 128)` 计算；应使用 manifest 的既定编码和 campaign 索引，不跨 campaign 拼接整数 UID。仅能恢复非源去重窗口时长 `3,399.6167 h` 和 observed campaign recording IDs `35,608`；不能将它们写成独立录制小时数/个体数。

### 4.2 admitted、observed 与曝光上限

C5 的 admitted train windows 为 `818,033`，observed UID 为 `815,908`；尚未实际观察的差额为 `2,125`。累计 sample draws `2,905,824`，padding tokens `632,799,480`。observed subjects `8,373`、registry subjects `8,472`、observed datasets `99`。

| UID draw 次数 | UID 数 |
| ---: | ---: |
| 1 | 32,350 |
| 2 | 84,302 |
| 3 | 92,154 |
| 4 | 607,102 |

平均窗口曝光 `3.5614603607`，P50/P95/P99/max 均为 4，达到 cap 的窗口占 `74.4081%`。subject draw 平均 `347.0469`、P50 `156`、P95 `1,509.6`、P99 `2,797.92`、max `14,142`。窗口分布并不说明被试贡献均衡，也不证明任务性能饱和。

E0 必须按 checkpoint 分开记录 admitted/observed、dataset/subject draw、有效 token、首次 draw、birth-generation novelty、窗口 exposure histogram 和数据等待。C5 的 generation 为 `1090`、micro_step `39744`、累计 skipped steps 为 0；这些事实不能替代 E1/E2 指标。

### 4.3 ID/OOD 的已知分类

`view/splits.json` 已核对：train subjects `8,373`，val subjects `99`，canonical ID 交集为 0。此项只验证现有 registry 划分，不自动排除跨别名的同一被试/录制。

| 数据集 | 已观测 draws | 已观测有效 token | val subjects / windows | 分类 |
| :--- | ---: | ---: | :--- | :--- |
| `ds002778` | 2,224 | 1,924,560 | 2 / 25，`sub-hc29`、`sub-hc30` | 已见训练被试为 ID-Seen；这两名 val 被试为 ID-Unseen |
| `lemon` | 56,920 | 93,697,050 | 9 / 630；206 名 train subjects | 同上；数据集不是 OOD |
| `nmt` | 113,475 | 45,083,250 | 88 / 2,092；1,511 名 train subjects | 同上；数据集不是 OOD |

`eegmmidb`、`physionetmi`、`bcic_2a`、`bnci2014_001`、`sleep_edf`、`tuab`、`tuev` 这些字符串未出现在已盘点的 identity registry；但别名、重发版本和源重复审计尚未闭合，因此它们只是 **OOD 候选，状态 unresolved**。它们的下游标签数据也未在盘点的 `/root/autodl-tmp` 中找到。数据集名称 absent 不等于数据未被观察。

分类同时记录历史时间：一个 dataset/subject 在早期 checkpoint 未见、晚期已见时不得沿用同一标签。`OOD-Montage` 是额外设备/通道配置轴，不覆盖 subject/source 的 ID-Seen/ID-Unseen/OOD-Unseen；使用 schema 单字段时用该枚举标记干预，同时在报告中保留基线 overlap 分类。

### 4.4 排除清单与 source-level 去重

`manifests/evaluation_exclusion_manifest.template.json` 是 `draft_not_locked_not_applied`，campaign `fcc909858ad43d88070db6faac23702e`，基线 governance fingerprint `e2efd9fa7169ece07fa35f30f60cd1d2b3dafaeb1b15378dea166ae5f5adfc05`。现有 heldout 集合记录于模板；不是新应用的训练规则。

E0 完整审计需建立：dataset alias/release 表 → canonical subject 表 → source recording 指纹 → 采样区间重叠表 → 每 checkpoint observed UID 连接。先核验源文件/解码信号 hash；必要时审计重采样、截段和参考变换导致的近重复，并留证据。无法判定的条目标记 unresolved，而不是凭不同 hash 宣称独立。

所有窗口区间使用声明采样率上的零基半开区间 `[start_sample, stop_sample)`。同 canonical subject、同 source recording 或重叠时间段不得跨 train/dev/test；窗口不能随机拆分来制造 subject-disjoint。EEGMMIDB runs/session 必须仍属于同一被试分组。

锁定前填写 alias、recording、observed-window 与 split hash；显式保存数据版本、标签出处、预处理、class order 和审批。未来排除只影响经授权的新 campaign，不能删除既往曝光。源去重未完成不阻止如实报告 ID 诊断，但阻止 unique-hour 与 confirmatory OOD 结论及其依赖 gate。

## 🧪 5. E1：固定 JEPA 与逐层健康度

### 5.1 固定输入、目标与掩码

复用三组现有 ID-Unseen val panel，总计 `2,747` windows；首次离线导入核验 `validation_panel.json` 是否与 view 列表完全一致，锁定 UID、顺序、预处理、valid support 和实际 mask hashes。每个被试先汇总，再对被试等权；分别报告三个数据集，不把 nmt 的窗口数当作更大的独立样本量。

`EEGTrainer.evaluate()` 从 `schedule.at(global_step, max_steps)` 取 mask，并向 objective 传入 step/total_steps；MaskSchedule 在 `decay_start=0.7` 后变化。故现有 live `val/` 可监测运行，却不能在此协议中跨 checkpoint 排序。

离线 runner 直接用字面 mask 设置，或不传 step-dependent 总步数；同时锁定所有 objective 权重、target depths、loss reduction、teacher 路径与预处理，关闭在线 dropout/noise。保存每个样本 valid target/context 计数，不能仅记录 nominal ratio。

| 子面板 | 固定定义 | 对应现有接口与必要补充 |
| :--- | :--- | :--- |
| J1 | 时间位置随机遮盖 30%；短跨度，默认 `span_choices=(1,)` | `span_prob=1`，其余策略为 0，`exact_coverage=True`，ratio jitter 为 0；保存实际覆盖 |
| J2 | 同 J1，时间遮盖 60% | 同样固定 mask；padding 不进入分母 |
| J3 | 遮盖 30% 有效电极的全时间支持 | channel-only、`channel_ratio=0.30`；按有效电极数取整，至少保留一个上下文电极；区域连续遮盖单列 sensitivity |
| J4 | 全有效电极同步遮盖一个连续 2/3/4 s 块，三个固定子面板 | 256 Hz、patch_len=128 时为 4/6/8 patches；`channel_consistent=True`，离线包装器保证单个连续块并锁定起点 |

J4 不伪称覆盖等于 J1 的 30%；按实际时间支持独立比较。`span_choices` 的单位是 patches，不是秒。当前 `exact_coverage` 是选项而非覆盖证明，受跨度取整、可见性修复与 best-effort starts 影响；离线 runner 必须验证并持久化真实 mask。上下文与 target 均存在的样本才计入 JEPA loss；极短/单 token 不可行样本记录为不可用，不用空损失冒充零误差。

主要 JEPA 量为 checkpoint 自己 student/predictor 对其配套 EMA 的 masked-target smooth-L1/MSE 与 cosine，报告损失定义及 target RMS。EMA 本身随 checkpoint 改变，因此此曲线只是配套预测难度，不是固定真值性能。另以固定 C5-EMA 计算**无标签表征 cosine/距离诊断**；C5 未提取时缺失，不将不配套 predictor 的 loss 当作主比较。

### 5.2 深度与 normalization

29M encoder 有 12 blocks。`HybridStack.forward()` 收集 post-block states；`EEGNeoBERT.forward()` 返回 12 个原始 post-block taps，再追加 final norm，合计 13 taps。统一使用 `depth` 与 `normalization`，不要把返回 tuple 下标误当 block 深度。

| 协议读出 | tensor 约定 |
| :--- | :--- |
| depth 0 | stem-native 输出，需独立包装器提取；不在现有 forward 返回 tuple 中 |
| depth d=1…12，pre_final_norm | `taps[d-1]` |
| depth 12，final_norm | `taps[12]` |
| depth d，affine_free_rms | 对 `taps[d-1]` 做 `h / sqrt(mean(h²)+norm.eps)`，不用 learned affine gain |

历史 Tiny S1 的 `mid=2`、`last=6` 是该 6-block 模型的 tuple 下标；`last=6` 是追加的 normalized tap，不是第七个 encoder block。不得照搬为 29M 的 mid/last。`tests/test_sadl_s1_readouts.py` 已提供 gain、masked/visible support 与 trial pooling 的现有断言。
29M S1 相对中层为 tap 5=depth 6/pre_final_norm，末层为 tap 12=depth 12/final_norm；objective training taps 与 probe readouts 是不同约定。


每层在同一 valid population 记录：feature norm、逐维 std mean/min、centered effective rank、mean pairwise cosine、temporal/channel variance、temporal-centered std、student/teacher cosine，以及 `excitation_capacity`、temporal-relative capacity、stem→layer 和 layer→pooled 的 transmission。后者在相同 trial rows 上计算；不能把 tokens 数当作独立 trial 数。`representation_diagnostics()` 可复用，但其现有 max_tokens stride 不是新的 subject-balanced sampler。

锁定统计抽样为每被试、每层相同窗口与有效位置；主预算不超过 512 个 token rows/被试，sensitivity 用 256/512，统计 seeds 42/43/44。保存实际 N、D、秩上限 `min(D,N-1)` 和 sampled row indices。all-valid、masked-target、visible-context 分开计算；两个表征比较必须使用同一支持，padding 完全排除。所有容量/statistics 用 fp32，必要的 SVD 在离线 CPU；不复制完整 token tensor 仅为计算 pooled 指标。

### 5.3 健康度与捷径判读

数值硬失败：非有限特征/损失、无有效上下文却计入 loss、错误 padding support、权重 key/shape 不匹配。坍缩警报（需结合任务确认）：normalized effective rank ≤0.05 或 mean pairwise cosine ≥0.95，并同时出现 temporal-centered std / excitation 接近零，且至少两个 ID panel 一致；阈值是本协议警报值，不是通用生理标准。高容量也可能是 nuisance variance，不是语义充分性的证明。

捷径矩阵比较真 EEG、零信号但保留真实 valid/coords、同幅度噪声、时间反转、相位随机化、信号-坐标错配。仅几何模型保留 coords/valid，禁止加入 dataset ID、subject ID、路径、窗口序号或标签派生元数据。若零信号/几何对照接近真实读出（差值区间落入 E5 的等效带），优先解释为潜在几何/采集捷径，不能宣称神经表征成功。

capacity 源码中的论文引用尚未在本协议重新核验，故只按项目实现函数与公式语义报告，不据此添加未经验证的外部引用。

### 5.4 Exposure-conditioned Evaluation（P1-3）

以 C5 的实际 UID draw count 定义 Exposure=1/2/3/4；**Held-out=0** 只含经身份/源审计的 subject-disjoint、从未预训练 draw 的窗口。2,125 个 admitted-but-undrawn train windows 是另一队列，不能混入 held-out。每组最多 **4,096** 个不重复 windows、每被试最多 128、抽样 seed 42；这是上限，不是配额。现有 held-out 总共 2,747 windows，仅来自 ds002778/lemon/nmt，联合五组同大小必然 ≤2,747，匹配后可更少。

模型输出不可参与选样或分箱。固定同 dataset、原生有效通道数、recording type/task；source recording duration 和 quality 用同 dataset 候选元数据的固定 quartiles，source/shard admission generation 用 `floor(generation/50)`。每组共同 strata 取最小可用数、不放回、平衡被试贡献及可用 age/sex 分布；held-out 是不同被试，只匹配分布，不能宣称匹配同一 subject ID。

**入库时间是必要控制**：匹配 source/shard admission generation，不用 C5 的 checkpoint generation=1090 或 UID 首次被抽到时间代替。新加入数据既更少曝光又可能质量/任务不同。held-out 也需同一 governance 下的 admission provenance；缺失 recording type、quality 或入库记录就标记 missing_metadata，不能宣称充分匹配。精确通道数或联合 strata 无交集时不强行凑数：先公开匹配前后分布、保留/丢弃数与差异，再分别交付 pairwise common-support 和 unmatched 描述面板；后者不能支持泛化因果判断。

锁定 cohort UID/metadata/split hashes、J1–J4 同 UID mask 与顺序。主 JEPA 为 J2，J1/J3/J4 分栏；窗口长度/valid support 不可行则记录不可用。固定 C5 选出的队列复用到 C3/C4/C5，每 checkpoint 另列自身实际 exposure，不能把 C5 的 count 当作历史 count；独立 held-out/downstream split 始终不变。按 subject 汇总后等权，跨组 seen 与 held-out 不是配对 subject，跨 checkpoint 同一队列才可做配对变化。

| 输出列 | 精确定义与源码 | 必须控制 |
| :--- | :--- | :--- |
| Fixed JEPA | §5.1：student/predictor 对配套 EMA 的 masked-target smooth-L1，depths 3/7/12；另列 cosine、target RMS | 同输入、mask、reduction；EMA 变化不是固定真值 |
| TC-SIGReg | `heads.sigreg_loss`：逐 window/channel 沿有效时间去均值，再求随机单位投影 empirical CF 与 N(0,1) CF 的 Gaussian-weighted trapezoid 平方距离 | 64 slices、17 knots、t_max=3、bandwidth=1；独立 generator seeds 42/43/44，同 seed/depth 共用并保存投影矩阵；原始 loss 为主 |
| Effective rank | `representation_diagnostics`：centered X 的奇异值 p=σ/Σσ，exp(−Σp log p)，不是 covariance eigenvalue entropy | 相同 ≤512 rows/subject/depth，记录 N/D 与 rank/min(D,N−1)；SVD 失败不可用 |
| Temporal variance | `_masked_axis_variance(axis=1)`：每 window/channel/dimension 的时间残差平方和/(有效时间数−1)，仅平均至少两个有效时间点的 series | 显式 time/channel grid；缺 grid/有效支持不能用函数默认 0 冒充测量 |
| Teacher std | `representation_diagnostics`：同支持 unmasked target 的 `std(dim=0,unbiased=False).mean()`；min 另列 | 不是 mean token L2 norm；相同 valid row selection |

主健康统计用 unmasked/all-valid 特征；masked-target 与 visible-context 另列同支持比较，不能合并各组独立中心化统计。TC-SIGReg 的 zero-feature CF=1，不是 N(0,1)；可另列 F_reg=clip(1−D(Z)/D(0),0,1)，但不与 raw loss 混称。temporal ratio 是 `capacity_report.cap_energy_temporal`：有效时间残差能量/原始未中心化能量，**不是 Temporal variance**。不同 N/D、normalization 或分母的历史数值不可直接比较。

| 组 | 现有候选 windows | Fixed JEPA | TC-SIGReg | Effective rank | Temporal variance | Teacher std |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| Held-out 0 | 2,747 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Exposure 1 | 32,350 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Exposure 2 | 84,302 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Exposure 3 | 92,154 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Exposure 4 | 607,102 | 待测 | 待测 | 待测 | 待测 | 待测 |

产物：`splits/exposure_cohorts.parquet`、`diagnostics/exposure_match_balance.csv`、`diagnostics/exposure_conditioned.csv`、`reports/exposure_generalization_gap.csv`。五组单 checkpoint 关联是描述性证据；结合 §11 的纵向/迁移规则，不能仅凭高曝光组 JEPA 更低宣称“学得更多”或“发生记忆”。

### 5.5 Subject ID / Dataset ID 捷径探针（P1-2）

ID 仅作 probe **标签**，从不作为模型/任务特征输入。Subject ID 是 closed-set recognition：仅用至少两个独立 source recordings 的被试，train/test 同被试但不同 recording/不重叠区间；这不是 unseen-subject 任务成绩。只有单录制的被试不以随机拆窗口补入，列 coverage。

Dataset ID 在各 dataset 内 subject/source-disjoint，匹配任务/recording type、通道数/几何、时长、质量和 admission。同一 frozen feature 用 train-only scaler/L2 logistic regression，冻结 folds、类顺序；报告 BA、macro-F1、classes、chance baseline 与 coverage，配 random features、零信号真实几何和同几何匹配对照。可解码身份说明 nuisance 信息存在，不能单独证明任务 classifier 使用了它，也不据 test identities 回归消除特征。输出 `reports/p1_2_identity_shortcuts.csv`。
## 🎯 6. E2：Frozen Linear Probe

### 6.1 Legacy S1 只作 development

EEGMMIDB 的公开版本与原始来源以 PhysioNet v1.0.0 为准[^1]。现有 `_select_subjects(105,42)` 排除 `{88,89,92,100}`，得到 pretrain-train 76 名、pretrain-val 8 名、probe 21 名。按源码的 NumPy permutation 只读重算得到：

`[1, 3, 5, 19, 26, 28, 29, 34, 38, 39, 47, 51, 56, 57, 62, 80, 82, 84, 86, 104, 109]`

这是**给定参数生成的 Legacy split**，并不是已找回每个历史 run 的保存清单。`MODEL_CARD.md` 记载历史 EC/EO 21 被试、3 seeds、`p<=0.002`；原始预测未找到，不能作为本次显著性结果复述。这 21 名被试已用于历史调参/消融，全部归入 dev，不再用于 locked confirmatory test。

现有脚本的 MI 是 runs `4,8,12`，`T1→0`、`T2→1`；EC/EO 是 runs `1→0`、`2→1`，4 s epochs，256 Hz、patch_len=128。现有预处理为 0.5–45 Hz、50/60 Hz notch、average reference、robust normalization、clamp 10；新协议先核验原始 annotation 和历史配置，再锁定复现 fingerprint。丢失文件、run 或类别必须在 coverage report 中列出，不按下载顺序推断标签。

Legacy S1 的 lateralized probe C=1.0；现有 ablation/cross-montage 的部分 spatial 分支 C=0.1。两者必须分栏，不能混成同一 baseline。旧脚本可选择多训练 seeds，但这不证明 29M 有多次预训练；本轮仅 readout seeds `[42,43,44]`。

### 6.2 新 locked subject-disjoint test

从未用于历史 dev 的可用 EEGMMIDB subjects 中预选测试被试，候选池为其余 84 名 clean subjects，再排除 source alias/历史暴露冲突、缺失 run 和无共同类别者。按 canonical subject hash 排序取前 20%（84 名全可用时为 17 名），在查看预测前保存确切 IDs、counts 与 split hash。其余非 Legacy dev、非 test 被试用于 readout train；Legacy 21 名只用于 dev。每个数据集另立版本化 split，不能借用 live pretraining val 充当 locked label test。

若经审计可用被试不足，以实际计数与不确定性报告，不补用 Legacy dev 被试作新 test。测试标签对模型/读出选择保持封存。技术性权重/shape/coverage 检查可以先做，但不能检查 test accuracy 后改层、pooling、C、seed 或测试名单。

### 6.3 冻结读出与指标

主模型为 R0、C1–C5 student，EMA 为配对次级比较。trunk `eval()`、不训练、不加 mask，全部 feature extraction 与 label/class order hash 固定。主读出使用 dev 选择的 depth、normalization 与 valid_mean；lateralized、valid_mean_var 和 fixed_grid 是预声明次级，不在 test 上择优。

- dev 可选深度 `[0,2,4,6,8,10,12]`；depth 12 同时检查 raw/final_norm/affine_free_rms。
- 主线性分类器为 train-only StandardScaler + L2 logistic regression；C 主值 1.0，若调参只在 train 内 subject-grouped CV 从 `[0.01,0.1,1,10]` 选择。每个特征分支单独保存 scaler 与 classifier；不在 train+test 联合标准化。
- readout seeds `[42,43,44]` 只反映读出/抽样波动。Legacy grouped 5-fold CV 为 dev 可比性结果，不称为 locked test；locked test 用 train 拟合、dev 选择、test 一次测量。
- 主指标为 subject-macro balanced accuracy；次级为 macro-F1、Cohen κ、二分类 AUROC、逐类 recall 与混淆矩阵。保存 window/trial 级 `class_order`、probabilities、labels 和 subject IDs。
- 无某类的单个被试：BA 只在其有共同类别的预声明范围计算并明确 N；AUROC 不可定义时为空。不得静默删被试或把未定义值当零。

比较先对每被试三个 readout seeds 求均值，再做被试配对推断，使用共同被试、共同样本覆盖；同时公开原始 coverage 与缺失原因。不得将 fold、window 或 3×subjects 当作独立实验重复。

### 6.4 C5 与历史 A7 的同 S1 对照契约

历史值是**用户提供的参考**；本地未核验到对应 S1 CSV/JSON、逐被试预测/hash，远端盘点也未找回原权重/结果。它们不是本次实测或可用的显著性证据。S1 是探针协议而非唯一任务名：必须确认参考是 MI 还是 EC/EO，不能自行把以下 BA 放入 MI/EC/EO 结果栏。

| 同 S1 指标 | A7 用户参考 mid | A7 用户参考 last | C5 mid | C5 last |
| :--- | ---: | ---: | :--- | :--- |
| S1 BA | 0.783 | 0.917 | 待测 | 待测 |
| cap_exc | 0.159 | 0.525 | 待测 | 待测 |
| Temporal energy / ratio | 0.173 | 0.671 | 待测 | 待测 |

复现门槛：原 checkpoint/config/hash、student 或 EMA 组件、确切 task/label mapping、实际 subject/run split、预处理、train-only scaler/classifier C、grouped folds、seed、pooling、valid support、逐被试 aggregation 完全可追溯且一致。cap_exc 锁定 `excitation_capacity` 的未中心化 mean energy 分母、centered logdet、m=min(D,N−1)、gamma=1；transmission 另锁 rho=1e−3，公开实际 N/D。Temporal energy 必须是时间中心残差能量/原始能量的 `cap_energy_temporal`，不能替换为 temporal variance。

若原 A7 确认为 6-block Tiny，mid tap 2=depth 3/pre_final_norm，last tap 6=depth 6/final_norm；29M 对应相对深度为 mid tap 5=depth 6/pre_final_norm、last tap 12=depth 12/final_norm，不使用相同整数下标。另给 raw/final/affine-free sensitivity，容量比较仍有 hidden width/参数规模差异，不能把归一化 capacity 当作同结构因果对照。

`sadl_s1_cap_probe._readout_indices()` 要求 objective.sadl 的 pair 等于 probe taps 并在 objective.depths 内；29M 实际配置 source_depth=7、endpoint_depth=12、objective.depths=[3,7,12]，与 probe tap 5/12 不符，现成脚本不能直接运行。后续独立离线 readout adapter 只解析模型 taps，不改训练配置、objective taps 或历史权重。缺任一 parity 产物则 comparison=blocked，C5 指标仍 null/not_run；即使恢复也只作 Legacy development，同新的 locked test 分栏。输出 `reports/c5_a7_s1_same_protocol.csv`。
## 🧩 7. Stem/Encoder 六臂交换与截断

### 7.1 六臂冻结对照

PT 取 C5，附 C4 作时间 sensitivity；C5 未提取前不能用 C4 冒名替代。Random component seeds `[42,43,44]` 为相同配置独立初始化，并在同一 seed 的相关 arms 中重用。归档 R0 是单个初始化主参考，不因新增 random controls 变成三次预训练。

| Arm | Stem | Encoder | 用途 |
| :--- | :--- | :--- | :--- |
| S0 | random | random | 完整随机模型基线 |
| S1 | PT | PT | 完整预训练表征 |
| S2 | PT | random | PT stem 信息能否穿过随机 encoder |
| S3 | random | PT | PT encoder 在失配输入下的表现 |
| S4 | PT | 无，depth 0 | 预训练 stem-only 读出 |
| S5 | random | 无，depth 0 | 随机 stem-only 读出 |

切分契约：`stem.*`（含 patch normalization/SPD 等内部参数）归 Stem；`encoder.*`、`norm.*`、`mask_token` 和存在时的 register tokens 归 Encoder-side。预测器/EMA 不进入 frozen swap trunk。主比较同时给出 pre_final_norm/affine_free_rms，防止只由 Encoder-side final gain 驱动；stem-only 保留 stem_native，不施加 PT final norm。组装后严格 key/shape 检查，禁止随机填漏项、静默 prefix 截断或训练桥接层。

主效应是配对的 S1−S0、S4−S5、S2−S0；S3 的下降可能来自 stem/encoder distribution mismatch，不能直接推断 encoder 没学到有用信息。组件匹配的 RMS/variance 诊断用于解释，但不得据 test label 校准桥接。主报告同时记录 encoder 参数数、feature dimension、pooling 和 train-only classifier，自始保持特征/读出预算可比。

### 7.2 截断深度

深度 `[0,2,4,6,8,10,12]` 只保留前 d 个原始 blocks，保留原 layer type 顺序及初始化/残差 scaling；不重新按新的 depth 初始化权重。depth 0 直接走 stem wrapper。d<12 使用 pre_final_norm/affine_free_rms，不把完整模型训练过的 final_norm 默认为每个截断模型的匹配读出。

语义 feature scan 可以在一次完整 forward 中读取 taps；**运行时间与 FLOPs 比较必须真正截断执行**，不能完整 forward 后取早期 tap 冒充加速。择层只用 dev；locked test 只执行已冻结主深度及预声明次级扫描，并做 multiplicity correction。禁止在 test 挑出最优深度再称主结果。

当前缺少独立 depth-0/截断与六臂 runner，现有完整模型接口不自动完成这些实验。

## 🌍 8. E3：跨数据集与跨被试迁移

### 8.1 任务边界

主要候选为 EEGMMIDB↔`bcic_2a`/`bnci2014_001` 的共同 Left/Right MI 语义；先核验数据版本、annotation、任务范式、run/session 和左右类标签，再预注册方向与 subset。只评估共同原生类别时须报告丢弃哪些类；不得将不相容任务重新二分来制造迁移结果。

其他候选为经核验语义一致的临床二分类或 sleep-stage 迁移，作为独立任务；不假设 `nmt`、TUAB、Sleep-EDF 或其他候选已有可用标签。sleep 任务保留原生 epoch 时长和 stage ontology，不强制截成 4 s MI 窗。`ds002778/lemon/nmt` 当前仅可用于已存在的无标签 ID panel；有标签评价需另行获得可追溯 metadata/label join。

E3 P0 至少完成一个真实 source→target label transfer 和其 subject-disjoint 对照；别名未解或标签不存在时状态 blocked，不用无标签 JEPA 代替跨任务成功。

### 8.2 冻结迁移契约

只在 source train 拟合 scaler/readout，source dev 选择超参数。target subjects 不进入 source train/dev；target labels 只供一次评价，不训练分类器、不选择 C、不拟合联合 normalization。训练时用 target 无标签分布适配属于另一个实验，不能混成本轮冻结迁移。

所有 dataset 保留相同物理单位、采样率/patch_len、参考定义、有效电极/坐标和 class order；不同原生 epoch、设备和预处理差异如实列出。source 与 target 仅共同标签语义映射可对齐，不要求将所有数据机械转成同一时长。跨 dataset 的统一 mapping 与 exclusions 在 test 访问前 hash 冻结。

跨被试：source 内 subject-heldout/LOSO 为 ID-Unseen 或审计后的 OOD-Unseen；跨 session 另列，不与跨 subject 混写。target 若被 29M 历史观察则报告 ID transfer，不称 OOD。每个 checkpoint 独立连接 observed registry，报告 target overlap 与 montage novelty 两轴。

主结果 subject-macro BA、macro-F1、逐类 recall 与 source→target 差；AUROC 仅定义时报告。跨 dataset 不直接平均不相容的指标，汇总时每任务/数据集等权并保留分表。

### 8.3 现有接口与缺口

`neobert/eeg/probe.py` 有 frozen-trunk constrained linear/attentive probe 和 LOSO；`neobert/eeg/benchmark.py` 有协议 registry。`scripts/run_eegmmidb_ablation.py` 已有 EEGMMIDB MNE fetch/epoch glue，`scripts/cross_montage_eval.py` 有其 19-channel 入口；这些不等于完整 E3 数据集适配层。缺少多数据集 MNE/BIDS/MOABB 标签与 split glue、共同任务映射、source-only transfer runner 和离线权重标准化导入。

## 🛡️ 9. 反事实与电极缺失鲁棒性

### 9.1 EEG 反事实

这些是 protocol-side 离线 transforms；当前没有通用 `counterfactual_shuffle` 或 `channel_meta` API。`EEGBatch` 有 patches `(B,T,C,P)`、coords `(B,T,C,4)`、valid `(B,T,C)`，但没有通道名称标签；名称/坐标必须从 source recording metadata 接回，不能按 bucket 推断电极名。

| 干预 | 被改变的内容 | 不改变的内容与解释 |
| :--- | :--- | :--- |
| temporal shuffle | 同一 window 有效时间 patches 的固定随机排列，跨有效电极共享；只在 identical-valid-support 时间 strata 内排列 signal，保留目标时间网格 | 不移动 padding 或生成标签；与时间反转分列，测 order dependence，不单独证明神经语义 |
| 时间反转 | 在完整有效 epoch 内反转信号后再 patchify | 保留评估时间网格/label；测方向依赖，不宣称必然破坏 EEG 语义 |
| 相位随机化 | 全 epoch real FFT，保留幅度/DC/Nyquist、共轭对称，随机相位 | 共相位（跨通道相位差保留）与独立相位（破坏跨通道相位）分列；保留功率谱不等于保留所有语义 |
| paired channel permutation | 同一 permutation 同时作用 signal/coords/valid/name | 测索引等变性；非语义破坏性正控 |
| signal-only permutation | 只换 signal，固定真实 coords | 测信号-解剖位置错配；不可与 paired permutation 混写 |
| coord-only permutation | 只换 coords，固定 signal/valid | 测空间 metadata 依赖 |
| 零信号/噪声/几何基线 | 去掉可用 EEG 内容 | 保留真实 valid/coords；排查 montage、coverage 或 nuisance 捷径 |

固定每个 window 的 permutation/phase seed 与 transform hash；所有 checkpoint 共用同一干预。标签不重新生成。主方案为在原始 train features 拟合的 frozen classifier 直接评价干预 features，测 invariance；再训练干预 classifier 属于次级信息剩余实验，必须 source-train-only 且分栏。

相位 transforms 在连续 epoch 上执行，不按 patch 独立随机相位制造边界伪迹；只处理 valid 原生电极，不将 padding 变成信号。每个干预保存无变换 identity 对照和覆盖，比较配对 subject-macro 指标/representation distance。性能下降是依赖证据，不是单独的生理因果结论。

### 9.2 电极数阶梯

固定阶梯 `[64,48,32,19,16,8]`；仅对确实有至少 64 个有效原生电极的 source 使用完整阶梯。其他 montage 从实际可用数量开始，禁止复制或补零电极冒充有效 64-channel 数据。19-channel 主对照为现有 `STANDARD_19`：

`Fp1, Fp2, F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2`。

- 固定解剖 subset 为主，坐标/电极名对齐；不存在的标准电极明确缺失，不最近邻伪装。
- 随机缺失 seeds `[0,1,2,3,4,5,6,7,8,9]`，每 seed 使用同一排列的 nested prefixes，保持 64→48→32→19→16→8 的随机子集嵌套；固定 STANDARD_19 是独立分支，不谎称与随机序列相同。
- **传感器缺失**：原始信号先 subselect，再按保留电极重新 average-reference 和预处理；现有 cross_montage 19-channel 分支提供该模式。
- **token 缺失**：固定原 64-channel 预处理后设置 drop 电极 valid=False，信号/coords/valid 同步支持；测推理缺失鲁棒性。二者改变 reference 的方式不同，必须分栏。
- 主线 readout 用完整通道 source train 拟合，直接测 reduced montage；reduced-channel readout 重拟合为次级适配，不替代零适配结果。

报告每 subject、每 count、每 mask seed 的 BA/AUROC/κ 与变化、有效支持、topology coverage、模型 feature norm。对 seed 先取被试内均值，再做 subject bootstrap；随机 mask seeds 不是独立受试者。固定 19 通道只能称 montage stress test；source 已见时仍是 ID subject/source，不变成 OOD-Unseen。

## 🌱 10. E4：Few-shot 与有界 Fine-tuning（P2）

少样本与微调不能遮盖 frozen probe 失败。对已通过 E0 的每个 target dataset，从非 test 被试建立 target-train/target-dev，测试名单保持 E2/E3 锁定版本。预算主轴为 `[1,2,4,8,16]` 个 labeled train subjects，在同 seed 下嵌套，超过可用数记不可用；每 subject 另做 `[1,2,4,8,16,32]` trials/class sensitivity，所有 trials 来自允许的 train subjects。

support 被试随机 seeds `[42,43,44]`，与 readout seeds 分开保存；各 arm 同一 support。单个 target test 被试的 trial calibration 如需研究，必须另命名 within-subject adaptation，预留不重叠 query runs/intervals，不可合并进 subject-disjoint 结论。预算与停止规则不能按 test 表现更改。

| 模式 | 可训练参数 | 选择/约束 |
| :--- | :--- | :--- |
| frozen readout | linear classifier | 基线；train-only preprocessing |
| last-block tuning | 最后 2 blocks + head；stem/其余 blocks 冻结 | encoder LR `[1e-5,3e-5,1e-4]`，head LR `[1e-4,3e-4,1e-3]` |
| full fine-tuning | student trunk + head | 同候选 LR；EMA 不作为并行训练重复 |

统一 AdamW，weight decay `[0,0.01]`，至多 50 epochs、dev patience 5，固定 batch budget/更新次数上限并记录实际值；在 source/target-dev 内选择，不基于 test early stopping。每个预算与 arm 使用相同允许更新预算，公开参数数、训练时间、峰值内存与 class coverage。样本不足不能补取 test labels。

输出 support IDs/hash、预算、seed、最佳 dev epoch、test predictions 和 frozen→tuned 的配对增益。当前未运行，也未获得目标标签数据；少样本预算不是已完成的实验。

## 📈 11. E5：饱和曲线、统计与后续决策

### 11.1 曲线与预声明比较

同一固定 E1 panel 和 E2/E3 split、同一 readout 设置重测 R0/C1–C5；密集轨迹加入全部 15 L1。主横轴分别为实际 `valid_tokens`、`fresh_tokens_total`、observed UID、observed subject 和 mean window exposure；静态容量另列。source-deduplicated unique hours 与真实 observed channel-time 并集未知时不画伪造的 unique-data 曲线。

C3→C4 与 C4→C5 为预声明主增量；晚期密集检查使用 C4、`T29F_001000M`（step 17,880，实际 valid_tokens 3,441,552,150）、C5。增量同时报告原始差和每额外 10^8 valid draws 的描述性斜率，不能将不同长度区间的原始差直接比较。训练 LR、generation、数据集加入和 exposure 共同变化；这是一条相关轨迹，不拟合或宣称因果 scaling law。

主终点为 locked-test subject-macro BA；实用增益阈值为 **1 percentage point（δ=0.01）**。macro-F1/AUROC 的次级阈值为绝对 0.01，需在各自可定义任务内判断，不把各指标单位混用。阈值是 v1.0 的决策约定，不是领域共识。

#### C4→C5 首次暴露比例与 late replay 对照

定义 ΔT=T_C5−T_C4，ΔU=U_C5−U_C4，F_fresh=ΔU/ΔT；U 是首次 UID draw 的有效 tokens，不是独立源数据。以下算术已核实，任务/健康增益尚未运行。

| 区间 | step / generation | ΔT | ΔU | F_fresh | 非首次 draw 比例 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| C4→C5 | 15,720→19,872 / 757→1090 | 848,031,120 | 208,668,600 | 24.606243% | 75.393757% |
| `T29F_001000M`→C5 | 17,880→19,872 / 952→1090 | 410,273,970 | 84,153,450 | 20.511526% | 79.488474% |

两段均 replay-dominated，但不是 near-zero-fresh；“纯重复、极低 fresh”前提不成立。ΔU 不恢复跨 draw 存活 channel-time 并集，非首次 draw 也可能出现此前未存活电极。按同 task/readout 固定 cohort 比较晚期 BA/held-out 与健康变化，再记录 cosine LR、EMA momentum/target、dataset mix、入库 generation、channel dropout support 和 code revision。当前 C5 git commit 未确认，不能忽略这一缺口。

P0-3 报告 C4→C5 的 ΔBA/CI、ΔJEPA、Δrank/temporal ratio（均待测）、ΔU/ΔT 及每额外 10^8 valid draws 的描述性增益；不能从 replay 比例单独判断记忆，也不能把观测时间段当随机化 fresh-vs-replay 实验。
### 11.2 被试级不确定性与多重比较

保存每个 subject 的配对预测；每被试内先平均 readout/random-mask/support seeds。bootstrap seed `20261225`、10,000 次，重采样 canonical subjects，保留同 subject 的所有 checkpoint、arm、seed 与 trials。多数据集则在各 dataset 内按 subject 重采样，汇总时 dataset 等权。不同数据集若有同一人，需先合并 canonical identity/聚类，不能双计。

主 BA 报告 paired Δ、95% bootstrap CI、原始 N 和缺失覆盖；标签窗口不能当独立单位。选择/比较族预声明为：晚期 checkpoint 增量、六臂组件比较、深度比较、干预/通道数比较；在每族内对配对随机化检验 p 值用 Holm 控制 α=0.05。探索性扫描明确标记，不能事后拆族降低 correction。

“无显著提升”不等于饱和。等效/饱和需同时区间落在 `[-δ,+δ]` 内；同族 k 个比较采用 Bonferroni-adjusted bootstrap tails `α/(2k)` 和 `1-α/(2k)` 给出保守同时区间。若 10,000 次对所需尾部精度不足，报告不确定，不宣布等效。实用提升需 Δ 的同时区间下界 >δ；退化为上界 <−δ；其余为 inconclusive。

`pretraining_runs=1`。三个 readout seeds、三个 random-component seeds、十个 electrode-mask seeds 和 15 个 checkpoint 都不能扩大为独立预训练重复。现有 `scripts/paired_probe_stats.py` 可读取 OOF subject counts、被试跨 seed 平均和部分配对统计；尚无完整 v1.0 bootstrap/族校正/多数据集决策 runner，不能称已实现全部规则。

### 11.3 决策规则

```mermaid
flowchart TD
    accTitle: Saturation Evidence Decision Rules
    accDescr: Missing gates keep the campaign paused; verified degradation, practical gain, equivalence, or wide uncertainty lead to distinct evidence recommendations without resuming training.
    p0_evidence{"E0、E1、E2、E3 完整？"}
    p0_evidence -->|否| missing_evidence["补齐资产、标签或审计；保持暂停"]
    p0_evidence -->|是| health_signal{"异常、坍缩或退化？"}
    health_signal -->|是| root_cause["先诊断数据、目标或捷径；保持暂停"]
    health_signal -->|否| useful_gain{"晚期增益下界大于 δ？"}
    useful_gain -->|是| useful_data["保留权重；评估新增合规数据价值"]
    useful_gain -->|否| equivalent_curve{"晚期同时区间均在等效带内？"}
    equivalent_curve -->|是| bounded_plateau["固定读出下的平台；优先数据或目标对照"]
    equivalent_curve -->|否| insufficient_precision["证据不确定；不宣称饱和"]
    useful_data --> separate_authorization["任何恢复或新实验另行授权"]
    bounded_plateau --> separate_authorization
    insufficient_precision --> separate_authorization
```

可支持的推荐：

- 健康且晚期仍有实用提升：评估新的、经过排除审计的未见数据是否值得收集；不是提高 replay cap 的理由。
- 只有 ID/dev 改善而 OOD 不改善：检查 nuisance/domain shortcut 和标签任务，不用更多重复暴露自动解释为有效。
- 组件证据显示 stem 足够、后层损失或容量传输异常：提出明确的后续 objective/encoder 对照；不能据不匹配的 S3 单独裁决。
- 同时区间支持晚期等效：仅称“在固定任务、固定读出和该单次轨迹下的平台”；不称所有 EEG 信息已经学完。
- 区间宽、source 去重未解、label test 缺失：状态 inconclusive/blocked；保持暂停，不用 p>0.05 代替证据。

`reports/decision.json` 后续记录 gate、比较族、margin、N、区间、证据文件/hash、支持/不支持的结论和保持暂停规则。当前无 measured saturation 或恢复建议。

### 11.4 迁移改善、记忆警报与健康平台

以下基于固定 cohort/任务和被试级同时区间；单 checkpoint 曝光关联不作因果判断。seen/held-out gap 的原始与 target-RMS 校准结果分开，所有 checkpoint 复用同一支持；不同 EMA target 的 JEPA loss 差异不能独立解释成泛化。

| 模式 | 需同时观察的证据 | 可支持的判读 |
| :--- | :--- | :--- |
| 持续迁移改善 | 晚期 held-out/downstream ΔBA 同时 CI 下界 >0.01；无健康退化、匹配 seen–heldout gap 未扩大；迁移 labels/overlap 可信 | 在此任务/读出/轨迹下仍有实用改善；不能归因纯 replay 或支持直接扩到 300M |
| 记忆/捷径警报 | seen/高曝光配套预测改善，但 held-out/downstream 等效或退化，且相同 cohort 的 seen–heldout gap 扩大；身份/几何对照一致支持 nuisance | 仅“与记忆或捷径一致”，不是已证明记忆；入库时间、subject/mix、LR/EMA 仍可混杂 |
| 健康但平台 | C3→C4 与 C4→C5 的 BA 同时区间均在 ±0.01，健康稳定，独立 transfer 无实用改善 | 固定任务/读出下的单轨迹平台，不宣称 EEG 信息全部学完 |
| 不可判定 | 区间宽、缺标签/原历史产物、joint common support 为空、quality/admission 缺失或 EMA confounding 未说明 | inconclusive/blocked；不以 p>0.05、TC-SIGReg 低或 rank 高替代泛化证据 |

所有模式保持 paused_for_data；不提高 max_window_exposure、不改 snapshot pin/LR，不启动 GPU 或恢复训练。逐项结果发布只交付证据，不修改未来 test 选择或授权状态。
## 🗂️ 12. 隔离目录、资产契约与执行顺序

### 12.1 目录与已创建资产

```text
evaluation/protocol_v1/
  PROTOCOL_v1.0.md
  manifests/
    contracts.schema.json
    evaluation_exclusion_manifest.template.json
    execution_plan.json
    checkpoint_inventory.json
  checkpoints/   # 后续只读导入副本与派生 C5；当前空
  splits/        # 后续锁定 subjects、recordings、windows、labels
  features/      # 后续分块 pooled features 与 row-index manifests
  probes/        # 后续 train-only scaler、classifier、selection
  diagnostics/   # 后续 exposure、J1–J4、layer health、shortcuts
  predictions/   # 后续逐 trial/window 预测
  reports/       # 后续指标、饱和度与 gate decision
```

七个空资产目录仅有 `.gitkeep`，不表示产物已完成。四个 JSON 是已创建的筹备资产；`execution_plan.json` 明确禁止 GPU execution、remote mutation 和 pretraining resume。

`contracts.schema.json` 是 JSON Schema 2020-12 **定义库**，包含 split_row、feature_manifest、prediction_row、metric_record 与 exposure_cohort_row；校验具体资产时必须选择对应 `$defs`，不能只用顶层定义库验证任意 JSON 后宣称合同通过。语义不变量另由 validator 验证：区间顺序、split identity/source 不交叉、row order 一对一、class/probability 一致、finite probabilities 总和、全部 hash、null 与状态一致、实际 exposure count 与 admission/match provenance。

当前只有 JSON 语法与筹备清单交叉不变量可执行；没有实际 split/features/predictions 时不宣称完成下游 schema 校验。`depth=0`、`stem_native`、`affine_free_rms`、`lateralized` 已纳入合同；全局 window_uid 必须 dataset-qualified，不能复用 campaign-local 整数。

特征缓存按 weights/split/preprocess/depth/normalization/pooling/intervention hash 连接；重复的 readout seeds 重用相同 frozen features，不重新算 encoder。默认缓存 pooled fp32 features，只有 E1 fixed sampling 保存所需 token rows，避免所有层/窗口全量复制。任何缓存 hash 不一致即失效；不能复用旧 split 的特征。

### 12.2 紧邻可执行事项与真正缺口

| 项目 | 当前可执行部分 | 尚缺且不得伪称完成 |
| :--- | :--- | :--- |
| 清单校验 | 本地 JSON 语法、协议交叉不变量、protected-file checksum | 实际 split/feature/prediction 校验 |
| E0 | 既有 exposure 与 UID/view 只读审计结果 | alias/duplicate-release/source interval 去重、locked exclusions |
| 权重 | 已有 15 L1 bundle 的来源清单、C1–C4 公布 hash | 本地导入校验；C5/C5-EMA fp32 提取与 strict-load |
| E1 | masker、representation_diagnostics、capacity API 可复用 | 独立固定 J1–J4/逐层/subject sampler runner |
| E2 | EEGMMIDB loader、grouped probe、S1 normalization 测试 | 数据访问、锁定新 test、v1.0 feature/readout runner；R1 历史资产 |
| 组件/截断 | 已核对 stem/encoder 参数归属与 tap 语义 | 六臂与真实截断 runner |
| E3 | registry/LOSO；EEGMMIDB 单数据集 glue | 多数据集有标签 adapters、共同任务映射、source-only runner |
| 反事实/通道 | EEGMMIDB STANDARD_19 subset-before-reference 入口 | channel metadata join、全阶梯、phase/permutation 和 paired runner |
| E4 | 预算、分组与训练限制已定义 | 标签支持集、nested budget/finetune runner |
| E5 | 单轨迹实际 token/exposure 清单；部分 paired stats | 冻结任务结果、完整 bootstrap/multiplicity 与 decision runner |

### 12.3 执行与授权顺序

当前筹备验证 → 后续获授权后只读导入与各项 E0 审计 → CPU 提取/strict-load C5 → 锁定标签/split/全部终点 → 按 §2.1 独立交付 P0-1…P1-4 → E5 全 gate 汇总 → 单独决定 P2/E4 或其他实验。某项缺口不迫使其他已满足前置的描述性结果等待全套；完整恢复前证据要求不变。任何 GPU 实验、数据下载/纳入或预训练恢复均需要独立授权；本协议不会自动执行它们。

筹备交付检查：四份 JSON 能被 `python3 -m json.tool` 读取；E0–E5、P0-1…P2 与 plan 一致；模型配置、C1–C5 及 X1–X5 实际曝光/ΔU/ΔT 与 inventory 一致；0–4 matching、指标公式、A7 parity 与 null/not_run 一致；single-run/seeds/unknown token 口径一致；Markdown/Mermaid 结构完整；protected files 与筹备前指纹一致。没有实际 split/features/predictions 时不宣称下游 schema/任务完成，不运行训练或整套测试验证纯协议筹备。

## 📚 13. 已核验来源

[^1]: PhysioNet. EEG Motor Movement/Imagery Dataset, version 1.0.0. DOI: 10.13026/C28G6P. 官方数据与说明：https://physionet.org/content/eegmmidb/1.0.0/ 。其引用包括 Schalk et al. (2004), *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*, IEEE Transactions on Biomedical Engineering, 51(6), 1034–1043。
[^2]: Assran et al. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. arXiv:2301.08243. https://arxiv.org/abs/2301.08243
