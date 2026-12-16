import sys, time, copy, torch
sys.path.insert(0, '/root/NeoBERT')
import torch_musa  # noqa
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed
setup_musa_deepspeed()
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.block import SpatialAttention

dev = 'musa'
torch.manual_seed(0)
cfg = EEGModelConfig(
    layer_types=tuple('ts' * 6),
    stem_type='hybrid',
)
m_full = EEGNeoBERT(cfg).to(dev).to(torch.bfloat16).train()
m_sparse = copy.deepcopy(m_full)
m_sparse.sparse_stem = True
m_full.sparse_stem = False
B, T, C, P = 16, 30, 64, 128
torch.manual_seed(1)
tokens = torch.randn(B, T, C, P, device=dev, dtype=torch.float32)
coords = torch.randn(B, T, C, 4, device=dev, dtype=torch.float32) * 0.1
valid = torch.ones(B, T, C, device=dev, dtype=torch.bool)
mask = torch.rand(B, T, 1, device=dev) < 0.5
mask = mask.expand(B, T, C).contiguous()
print('masked fraction', float(mask.float().mean()), flush=True)

def trunk_step(model, x_requires_grad=False):
    x = tokens.detach()
    if x_requires_grad:
        x.requires_grad_(True)
    states = model(x, coords, mask=mask, valid=valid, grid=(T, C))
    loss = states[-1].float().pow(2).mean() + states[3].float().pow(2).mean()
    loss.backward()
    return [s.detach().clone() for s in states]

def bench(fn, n=2):
    fn()
    model_ = args_models[0] if False else None
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1e3

with torch.autocast(device_type='musa', dtype=torch.bfloat16):
    args_models = [m_full]
    for m in (m_full, m_sparse):
        m.zero_grad(set_to_none=True)
    states_full = trunk_step(m_full)
    grads_full = [p.grad.detach().float().clone() for p in m_full.parameters()]
    m_sparse.zero_grad(set_to_none=True)
    states_sparse = trunk_step(m_sparse)
    grads_sparse = [p.grad.detach().float().clone() for p in m_sparse.parameters()]
out_diff = max(float((a.float() - b.float()).abs().max()) for a, b in zip(states_full, states_sparse))
gdiff = max(float((a - b).abs().max()) for a, b in zip(grads_full, grads_sparse))
print('model sparse out max diff', out_diff, 'grad max diff', gdiff, flush=True)

def time_model(m):
    def run():
        m.zero_grad(set_to_none=True)
        with torch.autocast(device_type='musa', dtype=torch.bfloat16):
            trunk_step(m)
    return bench(run, 2)
t_full = time_model(m_full)
t_sparse = time_model(m_sparse)
print(f'model fwd+bwd ms full={t_full:.1f} sparse={t_sparse:.1f} ratio={t_sparse/t_full:.3f}', flush=True)

# Spatial attention isolated
attn = SpatialAttention(448, 7, dropout=0.0).to(dev).to(torch.bfloat16).train()
x = torch.randn(B, T, C, 448, device=dev, dtype=torch.float32)
kv = torch.ones(B, T, C, device=dev, dtype=torch.bool)
frame_mask = (torch.rand(B, T, 1, device=dev) < 0.5).expand(B, T, C)
kv = kv & ~frame_mask
raw_mask = kv.reshape(B * T, C)
x_flat = x.reshape(B * T, C, 448)
c_flat = coords.reshape(B * T, C, 4)

def attn_ref():
    xr = x.detach().clone().requires_grad_(True)
    attn.zero_grad(set_to_none=True)
    o = attn._run_frames(xr.reshape(B*T, C, 448), c_flat, raw_mask).reshape(B, T, C, 448)
    o.float().pow(2).mean().backward()
    return o.detach().clone(), xr.grad.detach().clone()

def attn_opt():
    xr = x.detach().clone().requires_grad_(True)
    attn.zero_grad(set_to_none=True)
    o = attn(xr, coords, kv)
    o.float().pow(2).mean().backward()
    return o.detach().clone(), xr.grad.detach().clone()

with torch.autocast(device_type='musa', dtype=torch.bfloat16):
    o_ref, g_ref = attn_ref()
    o_opt, g_opt = attn_opt()
print('spatial out max diff', float((o_ref.float() - o_opt.float()).abs().max()),
      'xgrad max diff', float((g_ref.float() - g_opt.float()).abs().max()), flush=True)
with torch.autocast(device_type='musa', dtype=torch.bfloat16):
    t_ref = bench(attn_ref, 2)
    t_opt = bench(attn_opt, 2)
print(f'spatial attention fwd+bwd ms full={t_ref:.1f} skip={t_opt:.1f} ratio={t_opt/t_ref:.3f}', flush=True)
print('SPARSE-BENCH-DONE', flush=True)
