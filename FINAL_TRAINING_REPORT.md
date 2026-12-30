# NeoBrainBERT-29M v0.1 收官报告

2026-12-30 · 正式终点 **step 38,837** · 归档，不再续训。下文路径相对本地包 `checkpoints/NeoBrainBERT-29M-v0.1/`；恢复边界见 `RESTORE_REPORT.md`，语料口径见 `CORPUS_RECONCILIATION.md`。

## 终止原因

2026-12-29 22:56:02（UTC+8），训练端在 generation 2499 等待 1,800.012 秒仍未收到完整下一代，进入 `starved / paused_for_data`，22:56:05 记录最终 checkpoint。38,826 步进入该代，38,832 步用完唯一一次 bounded replay，终点 cycle=1、step_offset=9。随后按指令收官。不是达到 55,000 步、不是数值失败、也不能由此推断训练已饱和。维持 `max_window_exposure=4`。

证据：`local_only/operations/logs/stream_ledger.jsonl` 第 2608–2611 行、`paused_for_data.json`、`supervisor_stdout.log`；`payload/final_38837/checkpoint_00038837_k4secrot/trainer_state.json`。

| 资产 | Step | 有效 token（含重放） | 已入账的 UID 首曝有效 token |
|---|---:|---:|---:|
| C5 | 19,872 | 3,851,826,120 | 1,084,857,510 |
| 最后一个历史 L1：T29F_002000M | 38,740 | 7,730,717,010 | 2,000,353,170 |
| Final | 38,837 | 7,750,486,350 | 2,006,024,220 |

最终 77,674 个 microsteps，跳步 0；116 个数据集、11,381 个训练被试索引、1,384,200 个已见窗口、5,354,688 次抽样，平均 3.8684 次/已见窗口。总有效量扣除已记首曝为 5,744,462,130，另有 1,217,543,250 个 padding token。首曝计数并未在数据暂停时补齐日志尾段，误差边界见语料对账。窗口 UID、注册表被试索引不等于跨版本去重过的自然人或源录制。C5 后增加 3,898,660,230 个有效 token，其中已记首曝增加 921,166,710。最后一份历史 L1 比真实终点早 97 步。

## 训练配方与可复现性

29,201,294 个编码器参数；Hybrid stem，H=448、12 层、7 头、MLP 1792，`[t,s]×6`；256 Hz、15 秒、每 patch 128 点。JEPA 训练索引 `[3,7,12]`，TC-SIGReg 权重 0.05；SADL 仅诊断。4×S4000，BF16/ZeRO-2，梯度累积 2，seed 42。实际配置以 `payload/runtime/deployment/conf/`、`payload/runtime/launch_cmd.txt` 和 L1 内对应时间的 YAML 为准。命令是历史记录，不是启动授权。

配置时点：`T29F_002000M` 的配置指纹与终点一致，已解析 `trainer.resume=true`、`stream.quota_bytes=751619276800`（700 GiB）。收官时磁盘上的生产者配置已改为 990 GiB，不能据此把训练进程解释为全程使用新配额。磁盘配额与窗口曝光上限无关。

远端部署基线 `457d28c32731009474f3c0a22446a85711deacd4` 有覆盖，不等于裸提交。`payload/runtime/deployment.patch` 包含 6 个跟踪文件差异及 3 个未跟踪 Python 文件，包括 `schedule_revision.py`。已在空白 git archive 副本上重放并逐字节比对 90 个部署文件。`dependencies.txt` 为版本清单，不是离线安装介质。早期 L1 的 `da4493f…` 标注按原样保留；见 `deployment_provenance_*`，不将最后部署冒充全程代码。

## 实际调度：学习率比原预期衰减得快

| 项目 | 实际状态 | 证据层级 |
|---|---|---|
| Checkpoint 保存的 LR | `5.1586893008465735e-05` | `scheduler.bin`，两组 `_last_lr` |
| Scheduler | `last_epoch=49845`，`_step_count=22017` | 对应 38,837 次优化器更新，不是 49,845 次训练 |
| EMA momentum | `0.9976520667012196` | 终点 trainer state |
| Mask 调度值 / channel_ratio | `0.50 / 0.40` | 终点 trainer state；此配方 `channel_prob=0` |
| 实际 mask 覆盖 | 42.6761%，step 38,820 | 最后一笔 TensorBoard `actual_mask_ratio`；不是终步测量 |
| 最后训练日志 | loss 0.0882119，effective rank 401.94 | step 38,820 |
| 最后验证日志 | loss 0.1043866，JEPA 0.1042747，effective rank 297.08 | step 38,500；不是终点评估 |

最初是 130k 计划。在 26,307、27,829 两次恢复时，部署代码分别以当时的 global step 重新锚定，沿用同一配置 LR0 `2.803801209146216e-4`，目标 55k 时 `3e-5`。第二次锚定前最后记录 LR 约 `2.73572e-4`，之后约 `2.80380e-4`，不能描述为全程无跳变。

**取证结果**：修订把同一个原生 `LambdaLR` 绑定到 DeepSpeed 引擎和 trainer。引擎更新时调用一次 `step()`，trainer 又显式调用一次，绕过原本空操作的 Accelerate wrapper。第二段计数精确满足 `27829 + 2 × (38837 − 27829) = 49845`。按双步进曲线核对两个区间全部 76 + 550 个 LR 观测，最大绝对误差小于 `1.5e-11`。单步进反事实终值为 `1.91949e-4`，不是实际 LR。按更新顺序推算，最后一次参数更新前 LR 约 `5.16031e-5`；表中列的是更新后存档值。EMA 则按 global step 推进。见 `proof/schedule.json`、`proof/schedule_calls.json`、`payload/runtime/schedule_observations.json`。本次不回写修正后的状态。

掩码的实际覆盖分母为有效位置，日志记录最后 microbatch 的比率。1,941 个观测点的非加权均值为 41.6751%，不能当作全程按 token 加权均值。终点只保存计划比率及采样后的 RNG，未保存最后的 mask 张量或覆盖标量，因此无法直接核实 38,837 步实际覆盖；不得用 50% 代替。见 `payload/runtime/deployment/neobert/eeg/{trainer,masking}.py`、`payload/runtime/telemetry.json`。

## 评估证据与边界

C5 是已完成开发评估的模型，**不是** Final。EEGMMIDB 运动想象，21 名历史开发被试，940 个 trials，五折分组；1 条预训练轨迹，3 个随机初始化及 3 个读出种子。以下由脱敏后的 45,120 行 OOF 重新汇总，均为被试宏平均。另保留 631,680 行探索性 OOF，无原始脑电或身份对照表。

| 读出 | C5 BA | Random BA | 配对增益（pp） |
|---|---:|---:|---:|
| 中层均值 | 55.24% | 50.19% | +5.05 |
| 末层均值 | 56.40% | 50.29% | +6.11 |
| 中层侧化 | 62.97% | 57.28% | +5.69 |
| 末层侧化 | 54.59% | 57.18% | −2.58 |

探索性“层 × 读出”交互为 −9.34 pp（95% CI −13.18 至 −5.53）。这提示需要复核侧化读出的深度依赖，不证明空间信息消失。见 `payload/C5/aggregate/`、`proof/c5_reaggregated.json`。本轮没有进行新下游评估，不能以训练 loss、恢复通过或重复暴露证明泛化改善。

## 下一期：先评估，后决定是否重训

本轮 D1–D4 和 Stage 0–2 全部 `ARCHIVED_UNEXECUTED`，原提案与配置见 `local_only/ablations/`。以下是新的候选计划，不是恢复旧 TODO 或启动许可。

1. **E0 与 P0-2**：按 C5、Final 各自 observed UID 审计别名、重发、源录制和被试交叠。先固定旧开发折及训练折内标准化、L2 logistic C=1，在两个时间点配对 Student/EMA 与独立随机对照。统一深度 6 的 tap 5、深度 12 的 final norm tap 12，均值/侧化分列。交互为预声明次级复核。
2. **P0-3**：按真实步数评估 R0、C1–C5、5B、Fresh2B、Final；累计量和首次暴露量双轴，标注两次 LR 重锚。C5→Final 的增益不能归因于单一数据量或学习率因素。保留固定掩码 J1–J4、逐层秩和身份/几何捷径对照。
3. **P0-4 与迁移**：预训练/随机的 Stem × Encoder 四组及两个 stem-only 对照。随机 stem 接已训 encoder 的分布错配需单列。验证 64→19→8 导联、时间扰动和信号/坐标配对置换；经数据核验后再做 BNCI2014_001 左右手对齐迁移。测试集锁定前不声称 OOD。
4. **训练前置条件**：先在隔离环境修正并回归验证单一 scheduler 所有权、恢复锚点和实际 mask 记录。只有新审批、效应功效分析及算力实测通过后才讨论 5M 五臂。以同批次、同增强、独立初始化/掩码种子、各臂 step-0 为对照；主比较按被试配对、Holm 四比较、同时区间与 ±1 pp 实用界限解释。区间宽即证据不足。
