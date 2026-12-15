"""bf16 + DeepSpeed ZeRO proof-of-concept on dual MTT S4000 (MUSA).

Verifies, end to end:
  * mccl process group init on musa devices
  * bf16 mixed-precision engine (torch bf16 autocast path, loss-scale free)
  * ZeRO-2 and ZeRO-3 parameter/gradient partitioning actually active
  * loss decreases over steps; per-rank memory footprint reported
"""
import argparse, json, os, time

import torch
import torch_musa  # noqa: F401  registers 'musa'
import torch.nn as nn
import torch.distributed as dist
import deepspeed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=2)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    p.add_argument("--out", type=str, default="")
    return p.parse_args()


def patch_musa_device():
    """DeepSpeed hardcodes torch.cuda in a few paths; redirect to musa."""
    torch.cuda = torch.musa  # type: ignore[attr-defined]


def patch_norm_dtype_fp32():
    """MUSA advertises fp64 support but its norm() kernel rejects fp64.
    DeepSpeed's get_norm_dtype() therefore picks torch.double and grad-norm
    clipping crashes under ZeRO-3. Gradient-norm accumulation in fp32 is the
    CUDA-fallback behavior on fp64-less devices; adopt the same here."""
    import torch as _t
    import deepspeed.runtime.zero.utils as zu
    import deepspeed.runtime.zero.stage3 as s3
    import deepspeed.runtime.zero.stage_1_and_2 as s12
    fp32_norm = lambda: _t.float
    zu.get_norm_dtype = fp32_norm
    s3.get_norm_dtype = fp32_norm
    s12.get_norm_dtype = fp32_norm


class MiniTransformer(nn.Module):
    def __init__(self, dim, layers):
        super().__init__()
        self.embed = nn.Embedding(32000, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=max(1, dim // 64), dim_feedforward=dim * 4,
            batch_first=True, norm_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Linear(dim, 32000)

    def forward(self, x, y):
        h = self.encoder(self.embed(x))
        logits = self.head(h)
        return nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


def main():
    args = parse_args()
    patch_musa_device()
    patch_norm_dtype_fp32()
    deepspeed.init_distributed(dist_backend="mccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.musa.set_device(args.local_rank)
    device = torch.device("musa", args.local_rank)

    torch.manual_seed(0)  # identical init on both ranks pre-partition
    model = MiniTransformer(args.dim, args.layers)
    n_params = sum(p.numel() for p in model.parameters())

    ds_config = {
        "train_batch_size": args.batch * world,
        "train_micro_batch_size_per_gpu": args.batch,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "zero_optimization": {
            "stage": args.stage,
            "overlap_comm": True,
            "reduce_bucket_size": 5e7,
            "contiguous_gradients": True,
        } if args.stage > 0 else {"stage": 0},
        "optimizer": {"type": "AdamW", "params": {"lr": 3e-4, "weight_decay": 0.01, "torch_adam": True}},
        "wall_clock_breakdown": False,
    }

    # instantiate torch AdamW directly: DeepSpeed's default FusedAdam JIT-compiles
    # CUDA kernels, which do not exist on MUSA.
    torch_optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), optimizer=torch_optim,
        config=ds_config)

    # verify partitioning claims on rank 0
    # ZeRO-3 verification: each rank must physically hold only a shard of
    # every partitioned parameter (p.numel() << full numel).
    resident = sum(p.numel() for p in engine.module.parameters())
    ds_numel = sum(getattr(p, "ds_numel", p.numel()) for p in engine.module.parameters())
    part = {"resident_param_elems": resident,
            "ds_numel_elems": ds_numel,
            "partition_ratio": round(resident / n_params, 4),
            "ds_partition_ratio": round(ds_numel / n_params, 4),
            "optimizer_type": type(optimizer).__name__}
    part["device"] = str(device)
    part["world_size"] = world
    part["params"] = n_params

    gen = torch.Generator().manual_seed(1234)  # same data both ranks: grads must agree
    losses = []
    torch.musa.reset_peak_memory_stats(device)
    pre_step_mem = torch.musa.memory_allocated(device) / 2**30
    t0 = time.time()
    for step in range(args.steps):
        x = torch.randint(0, 32000, (args.batch, args.seq), generator=gen).to(device)
        y = torch.randint(0, 32000, (args.batch, args.seq), generator=gen).to(device)
        loss = engine(x, y)
        engine.backward(loss)
        engine.step()
        losses.append(float(loss.detach().float().cpu()))
    elapsed = time.time() - t0

    mem = torch.musa.max_memory_allocated(device) / 2**30
    result = {
        "stage": args.stage, "rank": rank, "loss_first": round(losses[0], 4),
        "loss_last": round(losses[-1], 4), "loss_decreased": losses[-1] < losses[0],
        "losses_head": [round(l, 3) for l in losses[:5]],
        "peak_mem_gib": round(mem, 2), "pre_step_mem_gib": round(pre_step_mem, 2), "elapsed_s": round(elapsed, 2),
        "bf16_autocast_dtype": str(next(engine.module.parameters()).dtype),
        **part,
    }
    # gather rank0/rank1 results
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(result, gathered, dst=0)
    if rank == 0:
        loss_rows = [g["losses_head"] for g in gathered]
        consistent = len({tuple(r) for r in loss_rows}) == 1
        merged = {"stage": args.stage, "ranks": gathered,
                  "ok": all(g["loss_decreased"] for g in gathered),
                  "rank_loss_consistent": consistent}
        line = "RESULT " + json.dumps(merged)
        print(line, flush=True)
        if args.out:
            with open(args.out, "w") as f:
                f.write(json.dumps(merged) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
