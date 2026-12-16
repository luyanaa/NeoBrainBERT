import sys, time, torch
import torch.nn.functional as F
sys.path.insert(0, '/root/NeoBERT')
import torch_musa  # noqa
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed
setup_musa_deepspeed()
from neobert.eeg.stem import PatchStem

dev = 'musa'
torch.manual_seed(0)
M, P = 15360, 128
stem = PatchStem(patch_len=P, hidden_size=448, stem_type='hybrid',
                 conv_kernels=(3, 7, 15), dropout=0.0).to(dev).to(torch.bfloat16).train()
tokens0 = torch.randn(1, M, P, device=dev, dtype=torch.float32)

def bench(fn, n=3):
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1e3

def old_forward(tokens):
    return stem(tokens, grid=(1, M))

def pool_conv(conv_out, branch_ch):
    out = conv_out.reshape(-1, 3 * branch_ch, P)
    pooled = []
    for i in range(3):
        feat = F.gelu(out[:, i*branch_ch:(i+1)*branch_ch])
        pooled.append(feat.mean(dim=-1))
        pooled.append(feat.amax(dim=-1))
    return torch.cat(pooled, dim=-1).reshape(1, M, -1)

def fused_gemm(tokens):
    bn = tokens.shape[0] * tokens.shape[1]
    hidden_conv = tokens.reshape(bn, 1, P)
    pooled = []
    for branch in stem.conv_branches:
        feat = F.gelu(branch(hidden_conv))
        pooled.append(feat.mean(dim=-1))
        pooled.append(feat.amax(dim=-1))
    conv_feat = torch.cat(pooled, dim=-1).reshape(tokens.shape[0], tokens.shape[1], -1)
    spec = torch.log1p(torch.fft.rfft(tokens.float(), dim=-1).abs()).to(tokens.dtype)
    spec_feat = stem.spec_norm(spec)
    dtype = conv_feat.dtype
    feats = torch.cat((tokens.to(dtype), conv_feat, spec_feat.to(dtype)), dim=-1)
    w = torch.cat((stem.proj.weight, stem.conv_proj.weight, stem.spec_proj.weight), dim=1)
    hidden = F.linear(feats, w, stem.proj.bias)
    return stem.dropout(stem.norm(hidden))

# fused conv weights (kernels 3/7/15 padded into 15), built per call
KMAX = 15
def _fused_conv_params():
    ws, bs = [], []
    for branch in stem.conv_branches:
        k = branch.weight.shape[-1]
        w = torch.zeros(branch.weight.shape[0], 1, KMAX,
                        device=branch.weight.device, dtype=branch.weight.dtype)
        off = (KMAX - k) // 2
        w[:, :, off:off+k] = branch.weight
        ws.append(w)
        bs.append(branch.bias)
    return torch.cat(ws, dim=0), torch.cat(bs, dim=0), stem.conv_branches[0].weight.shape[0]

def fused_conv(tokens):
    x = tokens.reshape(-1, 1, P)
    W_cat, b_cat, branch_ch = _fused_conv_params()
    c = F.conv1d(x, W_cat, b_cat, padding=KMAX // 2)
    conv_feat = pool_conv(c, branch_ch)
    hidden = stem.proj(tokens)
    conv_h = stem.conv_proj(conv_feat)
    spec = torch.log1p(torch.fft.rfft(tokens.float(), dim=-1).abs()).to(tokens.dtype)
    hidden = hidden + conv_h + stem.spec_proj(stem.spec_norm(spec))
    return stem.dropout(stem.norm(hidden))

def run_loss(fn, tokens):
    t = tokens.detach().clone().requires_grad_(True)
    stem.zero_grad(set_to_none=True)
    with torch.autocast(device_type=dev, dtype=torch.bfloat16):
        y = fn(t)
        loss = y.float().pow(2).mean()
    loss.backward()
    return y.detach().clone(), t.grad.detach().clone(), [p.grad.detach().clone() for p in stem.parameters()]

y0, gt0, gp0 = run_loss(old_forward, tokens0)
for name, fn in (('fused_gemm', fused_gemm), ('fused_conv', fused_conv)):
    try:
        y, gt, gp = run_loss(fn, tokens0)
        out_d = float((y.float()-y0.float()).abs().max())
        in_d = float((gt.float()-gt0.float()).abs().max())
        pd = max(float((a.float()-b.float()).abs().max()) for a,b in zip(gp, gp0))
        with torch.autocast(device_type=dev, dtype=torch.bfloat16):
            t_old = bench(lambda: run_loss(old_forward, tokens0), 2)
            t_new = bench(lambda: run_loss(fn, tokens0), 2)
        print(f'{name}: out_diff={out_d:.4g} grads_in_diff={in_d:.4g} grads_p_diff={pd:.4g} ms_old={t_old:.1f} ms_new={t_new:.1f} ratio={t_new/t_old:.3f}', flush=True)
    except Exception as e:
        print(name, 'FAILED', repr(e)[:200], flush=True)
# conv-only timing
def conv_only_old():
    x = tokens0.reshape(M, 1, P)
    pooled = []
    for branch in stem.conv_branches:
        feat = F.gelu(branch(x))
        pooled.append(feat.mean(-1)); pooled.append(feat.amax(-1))
    return pooled
def conv_only_new():
    x = tokens0.reshape(M, 1, P)
    W_cat, b_cat, branch_ch = _fused_conv_params()
    with torch.autocast(device_type=dev, dtype=torch.bfloat16):
        c = F.conv1d(x, W_cat, b_cat, padding=KMAX // 2)
        return pool_conv(c, branch_ch)
with torch.autocast(device_type=dev, dtype=torch.bfloat16):
    print('conv-only ms old=', round(bench(conv_only_old,3),1), 'fused=', round(bench(conv_only_new,3),1), flush=True)
print('STEM-BENCH-DONE', flush=True)
