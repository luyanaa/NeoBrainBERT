# NeoBERT 29M（4× MTT S4000）正式训练交接笔记

> 更新时间：2026-12-24（不含任何明文令牌或 SSH 密码）  
> 目标机器：`ssh seeta-neobert`（`connect.sha1.seetacloud.com:19271`，已在 `~/.ssh/config` 启用 `ControlMaster` 长连接复用）  
> 远程代码目录：`/root/NeoBERT`；旧部署为 `main @ da4493f` + 覆盖文件（核心内容对应 `d03182d`），正式配置随 L2 修复收口入库。既有 L1 的 `git_commit.txt` 保持原样，以部署指纹补充溯源。

### 历史 L1 部署溯源
`T29_000000M..T29_000100M` 及同期 `T29F_*` 原始 `git_commit.txt=da4493f`，属于旧 HEAD 加覆盖文件的部署；不得改写已受 `SHA256SUMS` 保护的文件。核心内容对应 `d03182d1a506fc7ced4e9923c252b4c6e9ffffa4`。外置清单：`/root/autodl-tmp/NeoBERT_logs/pretrain_29m/deployment_provenance_before_l2_fix.json`，包含原始 L1 sums 摘要、四份正式配置及核心文件指纹。

| 核心文件 | SHA-256 |
|---|---|
| `neobert/eeg/block.py` | `ed693d7ae68cca819aecd4691a9ab5cd7349c94f3bd2b441192ecd2abcbd30c3` |
| `neobert/eeg/objectives.py` | `536bbde6c3a68002ded70087cbdc5b62a75577edb27b371836a01cfae69f7f65` |
| `neobert/eeg/trainer.py` | `40fb83c3bef3b864b6ba87f4ce9d08e5811aa541a820539a173f1079cc5168b0` |
| `neobert/eeg/milestones.py` | `54409658f02a4ce6524388f52ab0cd3d4ee586e3bd2ef73e57dfb20f713fe946` |


---

## 1. 实验契约

### 1.1 硬件、磁盘与时间预算
- **算力**：4× MTT S4000（48 GiB × 4，驱动 5.2.0），128 vCPU，1 TiB RAM；系统 Python `/usr/bin/python`（3.10.12，`torch 2.11.0.post1`、`torch_musa 2.11.0.post1+b431668`、`deepspeed 0.20.3`、`accelerate 1.12.0`、`zstandard 0.25.0`、`safetensors 0.8.0`、`modelscope 1.40.3`）。
- **磁盘分配（`/root/autodl-tmp`，总计 `1000G`）**：
  - 数据集缓存配额上限（**3/4**）：`quota_bytes: 751619276800`（`700 GiB`，加 staging 峰值不超过 `750 GiB`）
  - 预留空间（**1/4**）：`disk_reserve_bytes: 161061273600`（`150 GiB` 最低空闲地板，允许模型权重 L0/L1/L2 + 日志自由使用剩余 `250 GiB`）
  - `physical_high_watermark: 0.85` / `physical_low_watermark: 0.80`；`install_mode: auto`（同盘硬链，避免双倍拷贝）
- **停机期限**：`2027-01-01 19:30:41 UTC+8`；运维、监控与后续预算统一使用 UTC+8。预算不得随监控重启向后顺延。
- **日志后端**：`tensorboard`（远程 `wandb` 存在 protobuf `ImportError`，禁止启用）。
- **令牌位置**：仅存于远程 `chmod 600 /root/.config/neobert/modelscope.env`（变量名 `MODELSCOPE_API_TOKEN`），严禁写入仓库或日志。

### 1.2 模型与训练配方（F0，本轮主模型 29M；有余力后续接 5M）
- **配置文件**：
  - 模型与训练：`conf/eeg_pretraining_29m_musa.yaml`（`29,201,294` encoder params）
  - 数据流：`conf/eeg_stream_modelscope_29m_full.yaml`（ModelScope `luyanaa/Data` 全量数据集，保留固定验证面板 `[ds002778, nmt, lemon]`）
  - 分布式：`conf/accelerate_eeg_musa_4gpu_auto.yaml` + `conf/eeg_musa_zero2_4gpu_auto.json`（ZeRO-2，动态 batch `"auto"`，`bf16` + `torch_autocast: bf16`）
  - **注意**：MUSA 上严禁使用缺少 `torch_autocast` 的 `conf/eeg_deepspeed_zero2_bf16.json`。
- **核心超参**（由 4 卡 Pilot `p3_b32_bf16` 锁定）：
  - `hidden_size=448`, `layers=12`, `heads=7`, `intermediate=1792`, `stem=hybrid`, `layout=[t,s]×6`, `patch=128`, `window=15s`, `BF16`
  - `optimization` 全开：`sparse_stem`, `sparse_spatial_attention`, `sparse_temporal_attention`, `fused_swiglu`, `native_rmsnorm`, `batched_ema_gather`
  - `objective`: `depths=[3,7,12]`, `jepa=1.0`, `sigreg=0.05` (`temporally_centered=true`), **`teacher_forward_precision=bf16`**, `EMA=FP32`, `sadl.diagnostics=true`, **`sadl.enabled=false` (SADL-E OFF)**
  - `bucket_batch_sizes={0: 32, 1: 24, 2: 16, 3: 8}`, `gradient_accumulation_steps=2`, `grad_clip=1.0`, `seed=42`, `lr=3e-4`
  - **Schedule**（一次定死，中途不拉长 horizon）：`max_steps=130000`, `decay_steps=130000`, `warmup_steps=4500`（3.46%）, `final_ratio=0.1`
    - Pilot 估算：`130,000` 步 ≈ `12.4B` valid tokens；正式动态桶应按运行中的 `valid_tokens_consumed / global_step` 外推，不能将 Pilot token/step 当作正式实测值。保持 `130000` 步及 scheduler horizon 不变。
    - **实测带宽匹配**：`workers=8` 下 ModelScope 均速约 `7.3 MB/s`（约 `24–27k fresh valid tok/s`）；配合 `new_data_fraction=0.30 / historical_fraction=0.70` 可稳态支撑约 `80k+ tok/s`，大于当前 `60.3k tok/s`。
- **5M 基线采用方案 A，预算待 scouting**：`conf/eeg_pretraining_tiny.yaml`，`192×12`、4 heads、intermediate `768`、`depths=[3,7,12]`，encoder **`5,376,962`** params（`head_dim=48`，精确 8/8/8 RoPE）。配置现有步数不是已批准的新预算；29M 完成并验收归档前不启动。

### 1.3 语料容量与增量监控
- 上游审计基线（`luyanaa/Data @ b1ec8c3d`）：108 数据集 / 2,280 文件 / 257.69 GiB；88 ready 数据集 / 249.73 GiB，其中 train shard 237.02 GiB、val shard 12.63 GiB；20 pending 数据集约 7.96 GiB，HBN 尚在排期。
- 当前 ready train 唯一 valid tokens 仅估计 **0.77B–1.00B**（257.52–330 B/token），不是全量 metadata 精确求和；`max_window_exposure: 4` 下曝光上限约 3.1B–4.0B，无法支撑当前完整 schedule。5.1B 唯一 tokens 是最低参照，正式实测 token/step 可能要求更高。
- 监控区分上游 tree 的 ready/pending **数据集数**和 Producer 的 ready/pending **批次描述符数**；跟踪 revision、字节、已入库 valid tokens 与缓冲余量。revision 更新不等于可训练 tokens 增长。
- 不自动提高曝光上限、不改 scheduler、不自动重启或删除数据。上游停滞、容量缺口和缓冲饥饿分别告警。


### 1.4 三层 Checkpoint 契约
- **L0（Rolling 恢复）**：`/root/autodl-tmp/NeoBERT_logs/pretrain_29m/run/checkpoints/`，`save_steps=600`（约 `16–18 min`），`max_checkpoints=3`，每份原子写入 `COMMITTED` + `manifest.json` + `mask_rng_rank{0..3}.pt` + `exposure_state.npz` + `trainer_state.json` + SQLite `snapshot_pin`。
- **L1（科研永久里程碑，实时导出）**：`/root/autodl-tmp/NeoBERT_archive/l1_29m/`
  - 阈值：`0, 10M, 30M, 100M, 300M, 500M, 1B, 2B, 3B, 5B, 8B, 10B, 12B, FINAL`
  - 同时记录并独立触发 **`valid_tokens`**（目录前缀 `T29_`）与 **`fresh_valid_tokens`**（目录前缀 `T29F_`）；小于 `1M` 的非零阈值以 `K` 后缀防碰撞。
  - 内容：`student.safetensors`, `teacher_ema.safetensors`, `predictor.safetensors`, `model_config.yaml`, `training_config.yaml`, `metrics.json`, `exposure_state.npz`, `dataset_manifest.json`, `validation_panel.json`, `git_commit.txt`, `SHA256SUMS`。
- **L2（长期完整恢复点，上传 ModelScope）**：
  - 关键节点：首次 kill/resume 通过点、`100M`、`1B`、`3B`、之后每 `3B–5B`、`FINAL`、数据源/campaign 变更前。
  - 归档脚本：`scripts/archive_l2_checkpoint.py` v2：`sqlite3.Connection.backup()` 在线 WAL 备份；整数 `split=1` 的固定验证面板闭包；重型 shard/manifest 仅存 `cache/store/` 一份，snapshot 仅存元数据。`restore_archive()` 在新根目录重建内部硬链、独立复制 DB/checkpoint 并重定位 pin；`--verify-restore` 实跑 `checkpoint.resolve()`、`resume_view()`、train/val 读取及可用后继 generation 推进（单进程数据恢复，不代表四卡数值重放）。包含 ledgers、`RELOCATE_README.md`、`SHA256SUMS`，manifest-last 上传 `ARCHIVE_COMMITTED.json` 至 ModelScope。
  - **三条禁令**：① 禁止只拷 `latest_checkpoint` 软链；② 禁止漏拷绑定的 `snapshots/<id>/`；③ 禁止训练中直接 `cp` 活跃 SQLite 主文件（必须用 `Connection.backup()`）。

---

## 2. 如何启动 / 观察 / 运维

### 2.1 连接与会话管理
远程已预装 `screen`（无 `tmux`），常驻两个分离会话：
- `neobert_producer`（`109476.neobert_producer`）：ModelScope 全量拉取预热（`cache_dir=/root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/cache`）
- `neobert_train`（`179596.neobert_train`）：`growing_supervisor.py` 托管 4 卡训练（`output_dir=/root/autodl-tmp/NeoBERT_logs/pretrain_29m/run`）

```bash
ssh seeta-neobert
screen -ls
# 只看不打断：Ctrl+A 再按 D 退出 attach
screen -r neobert_producer
screen -r neobert_train
```

### 2.2 常用监控命令
```bash
# 1) 训练日志与 4 卡显存/利用率
tail -n 30 /root/autodl-tmp/NeoBERT_logs/pretrain_29m/train.log
mthreads-gmi

# 2) Producer 预热进度与隔离/错误检查
python3 -c '
import json
d=json.load(open("/root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/cache/producer_status.json"))
print({k:d.get(k) for k in ["state","generation","ready","pending","quarantined","admitted_batches","ready_buffer_generations","ready_buffer_tokens","bytes_downloaded","bytes_admitted","validation_fixed","fatal_error","error"]})
'
cat /root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/cache/growing_quarantine.jsonl 2>/dev/null || echo "no quarantine"

# 3) 磁盘水位与里程碑/Checkpoint 列表
df -h / /root/autodl-tmp
du -sh /root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/* /root/autodl-tmp/NeoBERT_archive/* 2>/dev/null
ls -la /root/autodl-tmp/NeoBERT_archive/l1_29m
ls -la /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run/checkpoints
readlink /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run/latest_checkpoint
tail -n 10 /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run/stream_ledger.jsonl

# 4) 启动 TensorBoard（建议通过 AutoDL 自定义服务代理查看）
tensorboard --logdir /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run --port 6006 --bind_all
```

### 2.3 手动 L2 归档与上传命令
```bash
cd /root/NeoBERT
set -a; source /root/.config/neobert/modelscope.env; set +a
python3 scripts/archive_l2_checkpoint.py \
  --output-dir /root/autodl-tmp/NeoBERT_logs/pretrain_29m/run \
  --cache-dir /root/autodl-tmp/NeoBERT_data/eeg_pretrain_29m/cache \
  --archive-dir /root/autodl-tmp/NeoBERT_archive/l2_29m \
  --label T29_L2_000100M \
  --config conf/eeg_pretraining_29m_musa.yaml \
  --config conf/eeg_stream_modelscope_29m_full.yaml \
  --config conf/accelerate_eeg_musa_4gpu_auto.yaml \
  --config conf/eeg_musa_zero2_4gpu_auto.json \
  --launch-cmd "$(cat /root/autodl-tmp/NeoBERT_logs/pretrain_29m/launch_cmd.txt)" \
  --verify-restore \
  --upload-modelscope \
  --repo-id luyanaa/NeoBrainBERT \
  --path-in-repo l2/29m/T29_L2_000100M
```

上传后必须远端验收，再按最新 1 份策略清理已验收旧归档：
```bash
python3 scripts/verify_l2_remote.py \
  --archive-dir /root/autodl-tmp/NeoBERT_archive/l2_29m/T29_L2_000100M \
  --repo-id luyanaa/NeoBrainBERT \
  --path-in-repo l2/29m/T29_L2_000100M \
  --retention-parent /root/autodl-tmp/NeoBERT_archive/l2_29m \
  --keep-local1 --prune
```

### 2.4 崩溃重启与安全强杀
- `growing_supervisor.py` **仅在 `rc==0` 且重写 `paused_for_data.json` 时自动拉起 `--set trainer.resume=true`**；若训练崩溃（`rc!=0`）会直接退出，需手动检查显存清零后带 `--set trainer.resume=true` 重启（`supervisor` 也不重启 `producer`）。
- **七天等待与旧检查点兼容**：`stream.watchdog` 保留原值 `1800/7200`（参与恢复指纹）；Consumer 使用训练配置 `trainer.stream_watchdog`（心跳 `120`、无进展 `604800` 秒）。Supervisor 命令必须带 `--no-progress-timeout 604800 --supervisor-max-wait 604800`。30 分钟 idle 仍可触发干净 checkpoint，由 Supervisor 接续七天等待；不启用 `resume_ignore_fingerprint`。
- 若需强杀训练：**务必同时杀掉 4 个 `scripts/train_musa.py` rank 子进程**（只杀 `accelerate launch` 父 PID 会遗留孤儿 worker 占用显存！），杀完用 `mthreads-gmi` 确认 4 卡全部 `0 MiB` 后再恢复：
  ```bash
  ps -eo pid,cmd | awk '/[u] scripts\/train_musa.py/ || /[a]ccelerate launch/ {print $1}'
  # 核对 PID 后再执行 kill -KILL <PIDS>
  ```

---

## 3. 验收事项

### 3.1 已完成验证（2026-12-24 基准）
- [x] `pytest` 回归套件 **124 passed**（含 `test_eeg_monitoring_and_l1_l2.py` 4 项新增单测：SDPA bf16 dtype、Panel B padding 无关性与坍缩敏感性、逐层 JEPA + L1 导出 + 去重、L2 WAL 在线备份 + 篡改检测）
- [x] **SDPA fp32 回退修复**：`q_norm`/`k_norm` 改为 `.to(value.dtype)` + `teacher_forward_precision: bf16`；4 卡 `SDPA_FP32_WARNINGS=0`
- [x] **多卡 L1 死锁修复**：[milestones.py](file:///Users/yanlu/Documents/NeoBERT/neobert/eeg/milestones.py) 改为所有 rank 同步更新 `self.exported`（修复此前仅 rank 0 更新导致 `all_reduce` 撞车 `fsum=32681` 死锁）
- [x] **4 卡 Pilot 压测**（`p3_b32_bf16`）：`60.3k global valid tok/s`，`1.575s/step p50`，`8×128ch` 峰值显存 `11.89 GB / 48 GB`，`skip=0`，`clip_ratio=0`
- [x] **4 卡 Pilot SIGKILL 恢复证据**：`gen 1` pin 恢复后 step 55 四位小数与崩溃前一致，随后 `advance gen 1→2` 并在 step 60 退出。用户决定以 Pilot 为准；正式动态桶 + teacher bf16 + milestones + 全量流没有强杀恢复证据，禁止为补证据中断正式训练。
- [ ] **L2 历史校验不足**：旧 `l2_smoke_4gpu_step60` 仅哈希/SQLite/pin 校验；整数 split 查询漏掉 val、payload 双份复制均已确认。必须以修复后的异路径 `checkpoint.resolve()`、`resume_view()`、跨 generation 验证作为归档验收，不能继续沿用旧 `verify ok` 结论。
- [x] **ModelScope 模型仓库写权限**：`luyanaa/NeoBrainBERT` `_probe/upload_check.json` 探针 `MS_UPLOAD_PROBE_OK`

### 3.2 训练中持续验收（交接人员必查）
- [ ] **Step 0 基线**：确认 `/root/autodl-tmp/NeoBERT_archive/l1_29m/T29_000000M/` 已导出且 `SHA256SUMS` 校验通过
- [ ] **Panel A（学习状态，每 20 steps）**：
  - `loss`、`jepa_loss`、`sigreg_loss`、`jepa_loss_depth_3/7/12` 均下降且三层无停滞
  - `optim/grad_norm_pre_clip`、`optim/grad_norm_max` 有限，`optim/clip_ratio` 不过高，`optim/skipped_steps_total` 持续为 0 或偶发
  - `lr` 按 `4500 → 130000` cosine 正常变化，`ema_momentum` 按 cosine 递增，`mask_ratio/channel_ratio` 符合 schedule
- [ ] **Panel B（坍缩监控，train + 无增强固定 val probe，建议以 step 100–500 建立参考基线）**：
  - `repr_std_mean/min`、`teacher_std_mean/min`、`student/teacher_feature_norm`、`temporal_centered_std`、`temporal_variance`、`channel_wise_variance`、`repr_eff_rank`、`mean_pairwise_cosine`、`online_target_cos`、`cap_*`（SADL-D）
  - **预警信号**：JEPA loss 骤降同时 `temporal_variance` 暴跌、`mean_pairwise_cosine → 1`、`repr_eff_rank` 连续多 checkpoint 下滑、student/teacher 同时坍缩
- [ ] **数据流健康度**：`quarantined` 增量、`pending` 变化、`stream/loader_wait_seconds` 是否上升、`ready_buffer_tokens` 是否持续大于 0（若长期趋零说明拉取跟不上消费）
- [ ] **L0 周期检查**：`save_steps=600`（15–30 min）按时产出 `checkpoint_*`，目录内 `COMMITTED` 存在且 `checkpoints/` 保持 ≤3 份
- [ ] **L1 里程碑检查**：跨过 `10M`, `30M`, `100M`, ..., `12B`, `FINAL` 时核对 `T29_*` 与 `T29F_*` 目录文件完整且 `metrics.json` 同时记录 `valid_tokens` / `fresh_valid_tokens`
- [ ] **L2 长期恢复点上传**：在 `100M`、`1B`、`3B`、每 `3B–5B`、`FINAL` 执行异路径恢复验证及上传，确认 ModelScope `luyanaa/NeoBrainBERT` 的 `ARCHIVE_COMMITTED.json` 与抽检校验；恢复证据沿用 Pilot，不对正式训练强杀。
- 本地正式 L2 保留最新 **1** 份；仅在远端 `ARCHIVE_COMMITTED.json`、下载的 `SHA256SUMS` 与抽检文件均通过后清理更旧且已验收的正式 L2。未验收归档不得自动删除。
- 已授权清理旧 `l2_verify_test`、`eeg_modelscope` 及 5 个旧测试日志目录；3 份早期配置保留在正式日志目录的 `inactive_configs/`，不混入正式 `conf/`。正式缓存、日志、L0、L1 不在清理范围。
- [ ] **停机前动作（`2027-01-01 19:30:41 UTC+8` 前）**：确认 `T29_FINAL` 导出完成、最后一份 L2 归档上传并验收，检查 `screen` 无遗留任务；有预算时才启动已选方案 A 的 5M 基线。

## 4. 独立 5M 与 29M 优先调度

- 5M 使用 `conf/eeg_pretraining_5m_musa.yaml` 与 `conf/eeg_stream_5m_frozen.yaml`；编码器 5,376,962 参数，F0/TC-SIGReg、固定验证面板、全局 batch geometry 与 4× 曝光上限保留。
- `scripts/rcist/freeze_training_cache.py` 从已提交检查点的不可变 snapshot 建立 `/root/autodl-tmp/NeoBERT_data/eeg_pretrain_5m/{corpus,cache,staging}`。仅硬链已入库验证的 payload/manifest；独立 SQLite、campaign、状态与 ledger，无第二个 Producer。硬链会延长对应 inode 生命周期；始终保留 150 GiB 空间底线，不跨盘退化为复制。
- 5M 的日志、检查点与里程碑分别在 `/root/autodl-tmp/NeoBERT_logs/pretrain_5m`、该目录的 `run/checkpoints`、`/root/autodl-tmp/NeoBERT_archive/l1_5m`（`T5_*` / `T5F_*`），不得复用 29M 路径。
- `scripts/rcist/priority_supervisor.py` 独占 scheduler lock。接管时用 Linux ptrace 只冻结旧 `growing_supervisor.py` CPU 父进程，避免 screen 的自动 SIGCONT 恢复；不向 accelerate 或 4 个 rank 发信号。需要宿主允许该单进程 ptrace；权限不足时接管失败，不启动 5M、不改系统安全策略。只有 `paused_for_data` 已提交且所有 29M worker 退出后才允许启动 5M。
- 新的 29M generation 完成时，调度器写入 5M `run/stop_requested.json`；5M 在 optimizer/梯度累积边界集体保存完整检查点，写 `preempted.json` 后退出。调度器确认所有 5M worker 退出才恢复 29M；超时只回收调度器拥有的 5M worker，保留最后已提交检查点，若未退出则禁止恢复 29M。
- 5M 使用独立代码 runtime；不覆盖运行中 29M 的 trainer。29M 配置指纹、130000 步、7 天等待、Producer 与 `neobert-29m-monitor` 的 `read_only=true` 均不改变。正常停止接管中的调度器会解除旧 CPU supervisor 的冻结；调度器异常退出也不强杀被接管进程。未取得 ptrace 权限时保持旧调度器运行，不启用 5M。

