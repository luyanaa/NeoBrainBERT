# NeoBERT 29M（4× MTT S4000）正式训练交接笔记

> 更新时间：2026-12-24（不含任何明文令牌或 SSH 密码）  
> 目标机器：`ssh seeta-neobert`（`connect.sha1.seetacloud.com:19271`，已在 `~/.ssh/config` 启用 `ControlMaster` 长连接复用）  
> 远程代码目录：`/root/NeoBERT`（`main` @ `da4493f` + 已测试的 SDPA / Panel A-B / L1 / L2 改动）

---

## 1. 实验契约

### 1.1 硬件、磁盘与时间预算
- **算力**：4× MTT S4000（48 GiB × 4，驱动 5.2.0），128 vCPU，1 TiB RAM；系统 Python `/usr/bin/python`（3.10.12，`torch 2.11.0.post1`、`torch_musa 2.11.0.post1+b431668`、`deepspeed 0.20.3`、`accelerate 1.12.0`、`zstandard 0.25.0`、`safetensors 0.8.0`、`modelscope 1.40.3`）。
- **磁盘分配（`/root/autodl-tmp`，总计 `1000G`）**：
  - 数据集缓存配额上限（**3/4**）：`quota_bytes: 751619276800`（`700 GiB`，加 staging 峰值不超过 `750 GiB`）
  - 预留空间（**1/4**）：`disk_reserve_bytes: 161061273600`（`150 GiB` 最低空闲地板，允许模型权重 L0/L1/L2 + 日志自由使用剩余 `250 GiB`）
  - `physical_high_watermark: 0.85` / `physical_low_watermark: 0.80`；`install_mode: auto`（同盘硬链，避免双倍拷贝）
- **停机期限**：`2027-01-01 19:30:41`（自 2026-12-24 21:20 JST 起约 **190 小时**；90%–95% 有效训练窗约 **172–181 小时**，余量留给故障恢复、L2 上传与后续 5M 基线）。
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
    - 按 `p3_b32_bf16` 实测 `60.3k global valid tok/s` / `1.575s/step p50`（含 eval/save 约 `1.75s/step`）：`130,000` 步 ≈ **`12.4B` valid tokens / ~63 小时**（覆盖至 `12B+` 里程碑，留足时间应对波动、L2 归档与 5M 基线）。
    - **实测带宽匹配**：`workers=8` 下 ModelScope 均速约 `7.3 MB/s`（约 `24–27k fresh valid tok/s`）；配合 `new_data_fraction=0.30 / historical_fraction=0.70` 可稳态支撑约 `80k+ tok/s`，大于当前 `60.3k tok/s`。
- **5M 备选基线参数确认**（待 29M 稳定/完成后视余力启动）：
  - 仓库现成 `conf/eeg_pretraining_tiny.yaml`：`192×12`, 4h, inter `768`, `[t,s]×6`, `depths=[3,7,12]` → **`5,376,962`** params（`head_dim=48`，精确 8/8/8 RoPE）
  - 浅层方案 `256×6`, 4h, inter `1024`, `[t,s]×3`, `depths=[2,4,6]` → **`4,834,510`** params

### 1.3 三层 Checkpoint 契约
- **L0（Rolling 恢复）**：`/root/autodl-tmp/NeoBERT_logs/pretrain_29m/run/checkpoints/`，`save_steps=600`（约 `16–18 min`），`max_checkpoints=3`，每份原子写入 `COMMITTED` + `manifest.json` + `mask_rng_rank{0..3}.pt` + `exposure_state.npz` + `trainer_state.json` + SQLite `snapshot_pin`。
- **L1（科研永久里程碑，实时导出）**：`/root/autodl-tmp/NeoBERT_archive/l1_29m/`
  - 阈值：`0, 10M, 30M, 100M, 300M, 500M, 1B, 2B, 3B, 5B, 8B, 10B, 12B, FINAL`
  - 同时记录并独立触发 **`valid_tokens`**（目录前缀 `T29_`）与 **`fresh_valid_tokens`**（目录前缀 `T29F_`）；小于 `1M` 的非零阈值以 `K` 后缀防碰撞。
  - 内容：`student.safetensors`, `teacher_ema.safetensors`, `predictor.safetensors`, `model_config.yaml`, `training_config.yaml`, `metrics.json`, `exposure_state.npz`, `dataset_manifest.json`, `validation_panel.json`, `git_commit.txt`, `SHA256SUMS`。
- **L2（长期完整恢复点，上传 ModelScope）**：
  - 关键节点：首次 kill/resume 通过点、`100M`、`1B`、`3B`、之后每 `3B–5B`、`FINAL`、数据源/campaign 变更前。
  - 归档脚本：`scripts/archive_l2_checkpoint.py`（`sqlite3.Connection.backup()` WAL 安全一致性备份 + 解引用真实 checkpoint 与 `snapshots/<pin_id>/` + 关联 shard/manifest + ledgers + `RELOCATE_README.md` + `SHA256SUMS` + `--verify-restore` + manifest-last `ARCHIVE_COMMITTED.json` 上传至 `https://modelscope.cn/models/luyanaa/NeoBrainBERT`）。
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

### 2.4 崩溃重启与安全强杀
- `growing_supervisor.py` **仅在 `rc==0` 且重写 `paused_for_data.json` 时自动拉起 `--set trainer.resume=true`**；若训练崩溃（`rc!=0`）会直接退出，需手动检查显存清零后带 `--set trainer.resume=true` 重启（`supervisor` 也不重启 `producer`）。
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
- [x] **4 卡 SIGKILL 强杀精确恢复**：`gen 1` pin 恢复后 step 55 四位小数与崩溃前完全一致，随后 `advance gen 1→2` 并在 step 60 干净退出
- [x] **L2 归档校验**：`l2_smoke_4gpu_step60` `verify ok`（64 文件，SHA-256 + SQLite `integrity_check` + `snapshot_pin` 全通）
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
- [ ] **L2 长期恢复点上传**：在 **首次 kill/resume、`100M`、`1B`、`3B`、每 `3B–5B`、`FINAL`** 执行 `archive_l2_checkpoint.py --verify-restore --upload-modelscope`，确认 ModelScope `luyanaa/NeoBrainBERT` 出现对应 `ARCHIVE_COMMITTED.json`；**另需找时间清理测试残留 `/root/autodl-tmp/NeoBERT_archive/l2_verify_test`（约 11G）**
- [ ] **停机前动作（`2027-01-01 19:30:41` 前）**：确认 `T29_FINAL` 导出完成、最后一份 L2 归档已上传 `luyanaa/NeoBrainBERT` 且含 `ARCHIVE_COMMITTED.json`，检查 `screen` 无遗留任务；若时间充裕再基于 `conf/eeg_pretraining_tiny.yaml`（5.38M）或 `256×6`（4.83M）启动 5M 基线。
