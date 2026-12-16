import sys, time, torch
import torch.nn.functional as F
sys.path.insert(0, '/root/NeoBERT')
import torch_musa  # noqa
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed
setup_musa_deepspeed()
from neobert.eeg.block import RMSNorm

dev = 'musa'
H = 448
torch.manual_seed(0)

def bench(fn, n=25):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1e3

class RMSNormNative(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(H, dtype=torch.float32))
        self.eps = 1e-5
    def forward(self, x):
        dtype = x.dtype
        return F.rms_norm(x.float(), (H,), self.weight.float(), self.eps).to(dtype)

def _rms_exact(x, w, eps):
    dtype = x.dtype
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * w.float()).to(dtype)

class RMSNormCompiled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(H, dtype=torch.float32))
        self.eps = 1e-5
        self._fn = torch.compile(_rms_exact)
    def forward(self, x):
        return self._fn(x, self.weight, self.eps)

x = torch.randn(18240, H, device=dev, dtype=torch.float32)
old = RMSNorm(H).to(dev)
with torch.no_grad(): old.weight.data = old.weight.data.to(torch.bfloat16)
native = RMSNormNative().to(dev)
comp = RMSNormCompiled().to(dev)
with torch.no_grad():
    native.weight.data.copy_(old.weight.data.float())
    comp.weight.data.copy_(old.weight.data.float())

def run(m, x):
    x = x.detach().clone().requires_grad_(True)
    m.zero_grad(set_to_none=True)
    y = m(x)
    y.pow(2).mean().backward()
    return y.detach(), x.grad.detach().clone(), m.weight.grad.detach().clone()

ref = run(old, x)
for name, m in (('native', native), ('compiled', comp)):
    try:
        out = run(m, x)
        print(name, 'max out diff', float((ref[0]-out[0]).abs().max()),
              'xgrad', float((ref[1]-out[1]).abs().max()),
              'wgrad', float((ref[2]-out[2]).abs().max()), flush=True)
    except Exception as e:
        print(name, 'FAILED', str(e)[:160], flush=True)

for name, m in (('old', old), ('native', native), ('compiled', comp)):
    try:
        t = bench(lambda: run(m, x), 15)
        print(f'rmsnorm {name} ms={t:.3f}', flush=True)
    except Exception as e:
        print(name, 'bench failed', str(e)[:120], flush=True)
print('MICRO2-DONE', flush=True)
