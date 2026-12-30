# NeoBrainBERT-29M v0.1 恢复与回读报告

路径相对本地归档 `checkpoints/NeoBrainBERT-29M-v0.1/`。原件保留，任何副本验证都不代表原始数据可公开；恢复原始精确状态还需要访问受控源载荷。报告所列检查均为离线 CPU，未启动训练、未进行 GPU/MUSA 数值重放。

## 备份边界与本地原材料

| 归档层次 | 内容和核实 | 发布范围 |
|---|---|---|
| L1 | 17 份历史 L1：10 份累计、7 份首次暴露阈值；每份原清单验证，保留权重/配置/指标/曝光数组；数据集主体注册表和验证身份列表仅留聚合计数 | 私有模型归档 |
| C5 | L0 完整 19/19 + COMMITTED，提取的 Student；历史评估证据保留聚合报告和脱敏 OOF | 私有模型归档仅模型/聚合 |
| Final | `checkpoint_00038837_k4secrot` 19/19 + COMMITTED；Student、教师、Predictor 三组件；Final 独立 L1 | 私有模型归档 |
| 运行与部署 | 源码补丁、配置、依赖版本、运行命令；四类日志与两套账本、40 个 TensorBoard 文件、调度观测 | 模型归档只含部署和聚合；逐事件操作日志本地 `local_only` |
| 受控恢复 | pin、简化受试者标识后的缓存元数据与数据库、验证集窗口哈希；完整原始数据库和身份映射只在服务器隔离副本 | 不上传受限元数据，要求原授权依赖 |
| 训练状态 | 原 optimizer、scheduler、EMA、RNG、exposure 文件保存于完整 checkpoint。Student 同时有 fp32 重建和原生 bf16；另存 Predictor fp32/原始 bf16 | Final L1 按明确列出的文件上传 |

模型来源：Final 的 `manifest.json`、`COMMITTED` 和全部训练状态。`payload/final_L1/lineage.json` 记录 ZeRO-2 fp32 重建、分片覆盖、原生 bf16 往返和权重差异。Student 为 29,201,294 参数，Predictor 692,928 参数。Student/Predictor 的 fp32 重建与原始 bf16 不是同一组字节，因此两种精度都保留；不能把 bf16 升格冒充 master weights。

## 历史评估和恢复依赖

C5 已完成的是按 21 名历史开发受试者汇总的交叉验证证据，不是 Final 评估。`payload/C5/aggregate/` 的三份汇总 CSV 去掉姓名、录制与窗口关联列；五组标量 OOF 保留公共匿名分组和 trial 键，未来仅能用于内部一致的汇总或复核，不能再与身份表重连。38,820 和 38,837 的指标、终止原因、调度差异见 `FINAL_TRAINING_REPORT.md`；原始数据没有打开或移出。

`local_only/recovery/nb29_recovery_deid` 包含 16 个文件。数据库以冷副本和 SQLite backup 验证，主体/会话局部字符串换成内部代理名。哈希链重建后，checkpoint 校验、pin 恢复时必须同时使用归档的绑定关系和验证面板，不能把去标识后的面板哈希与原 checkpoint 字符串直接比较。`rehydration_requirements.json` 列出 9,596 个外部保留文件及大小/hash：4,798 个原始 EEG shard、4,798 个含源身份的 manifest，以及三个固定验证 shard。实际路径和身份数据只留在服务器私有目录。

替代恢复是先取回原始训练缓存与匹配的 checkpoint，再用原清单审核其来源。纯去标识恢复副本主要用于保真检查、结构恢复和研究审计，不能恢复被删除的身份。恢复绑定和许可见 `local_only/recovery/nb29_recovery_deid/{checkpoint_binding,recovery_manifest,rehydration_requirements}.json`，不将临时测试生成的去标识快照当作原始训练 checkpoint。

## 已验证的恢复行为

1. C5/Final 的源文件和复制副本独立存放，均检查 19/19 manifest 文件，COMMITTED 指向 manifest；另核对最终原文件的存在、尺寸及哈希，未进行原件改写。
2. 已在远端原始副本及独立回读副本上验证 Student、Teacher、Predictor 的 strict load、固定合成输入输出一致性、scheduler、EMA、AdamW 重建与 RNG 状态；回读证据在 `proof/model_verify_readback.json` 和 `proof/history_readback.json`。部分原生 RNG 为 MUSA 设备状态，CPU 不能执行其回放，未标为通过。
3. 独立回读 checkpoint 配合去标识恢复数据库、隔离 snapshot 和只读受控外部 store，在无训练条件下验证 `checkpoint.resolve()`、`resume_view()`、`load_state_dict()`，恢复 generation=2499 / cycle=1 / step_offset=9、1,389,450 训练窗口、2,747 验证窗口。只读取首批样本，未推进下一代或训练；外部 store 的 4,798 份 manifest 全部 hash 校验，原始 585GB 信号载荷只做 3 份抽样校验，不声称全量信号哈希复核。见 `proof/recovery_validate_readback.json`。
4. 私有上传与回读已完成：`luyanaa/NeoBrainBERT-29M-v0-1-private` 的新版本 `v0.1/step_00038837`，revision `8eec24b51e2d26663c95fefa56caf8cbcfd10d87`。378 个白名单文件、5,873,204,476 bytes 从空缓存下载到独立目录，378/378 SHA-256 一致，0 mismatch；根 `SHA256SUMS` 为 `f59492e91f6adcd328dbe2c3ed314753614718e44d2cd64b284b437fa41fefec`。私有可见性及匿名元数据/目录拒绝在发布前后均为 404（`proof/readback.json`）。旧公开仓库未改动。回读 Final L1 的 Student fp32/native bf16、Teacher fp32、Predictor fp32/native bf16 strict load 与固定输入 parity 全部 max_abs=0；17 份历史 L1 的 51 个权重及 C5 同样复核通过。
5. 原文件、cache、账本及实例未删未释放；`local_only/operations/integrity.json` 保留制作本地归档时的摘要。

## 使用限制

不承诺跨 MUSA/CPU 位级相同，也不以单进程不训练恢复代替四卡数值重放。没有回到未训练时的历史调度状态做续训，所以不要将当前文件直接送去恢复：**实际存在双步进 scheduler 与最后一次数据饥饿暂停未补结转计数**。这两项要在新实验或恢复退役模型前单独修复并有新版本的审批。私有归档不可视为公开发布或已认证临床模型。
