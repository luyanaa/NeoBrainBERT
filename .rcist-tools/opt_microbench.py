import sys, time, torch
sys.path.insert(0, '/root/NeoBERT')
import torch_musa  # noqa
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed
setup_musa_deepspeed()
from neobert.eeg.rope import AxisRoPE
from neobert.eeg.block import RMSNorm
import torch.nn.functional as F

dev = 'musa'
torch.manual_seed(0)

def bench(fn, n=30):
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1e3

H, I = 448, 1200
B = 9120  # tokens per microbatch example

# ---- 1) SwiGLU gate/up fusion (cat weights JIT) ----
class SwiGLUOld(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(H, I, bias=False)
        self.up = torch.nn.Linear(H, I, bias=False)
        self.down = torch.nn.Linear(I, H, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class SwiGLUFused(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(H, I, bias=False)
        self.up = torch.nn.Linear(H, I, bias=False)
        self.down = torch.nn.Linear(I, H, bias=False)
    def forward(self, x):
        w = torch.cat((self.gate.weight, self.up.weight), dim=0)
        gate, up = F.linear(x, w).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)

x0 = torch.randn(B, H, device=dev, dtype=torch.bfloat16)
m_old = SwiGLUOld().to(dev).to(torch.bfloat16)
m_new = SwiGLUFused().to(dev).to(torch.bfloat16)
m_new.load_state_dict(m_old.state_dict())

def run_swiglu(m, x):
    x = x.detach().clone().requires_grad_(True)
    for p in m.parameters(): p.grad = None
    y = m(x)
    loss = y.float().pow(2).mean()
    loss.backward()
    return y.detach(), [p.grad.detach().clone() for p in m.parameters()]

y_old, g_old = run_swiglu(m_old, x0)
y_new, g_new = run_swiglu(m_new, x0)
print('swiglu max out diff', float((y_old.float()-y_new.float()).abs().max()),
      'grad diffs', [float((a.float()-b.float()).abs().max()) for a,b in zip(g_old,g_new)], flush=True)
t_old = bench(lambda: run_swiglu(m_old, x0), 15)
t_new = bench(lambda: run_swiglu(m_new, x0), 15)
print(f'swiglu fwd+bwd ms old={t_old:.3f} fused={t_new:.3f} ratio={t_new/t_old:.3f}', flush=True)

# ---- 2) RMSNorm variants ----
class RMSNormFast(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(H, dtype=torch.float32))
        self.eps = 1e-5
    def forward(self, x):
        return F.rms_norm(x, (H,), self.weight, self.eps)

xr = torch.randn(18240, H, device=dev, dtype=torch.float32)
rn_old = RMSNorm(H).to(dev)
with torch.no_grad():
    rn_old.weight.data = rn_old.weight.data.to(torch.bfloat16)
rn_new = RMSNormFast().to(dev)
with torch.no_grad():
    rn_new.weight.data.copy_(rn_old.weight.data.float())

def run_rn(m, x):
    x = x.detach().clone().requires_grad_(True)
    m.zero_grad(set_to_none=True)
    y = m(x)
    y.pow(2).mean().backward()
    return y.detach(), x.grad.detach().clone(), m.weight.grad.detach().clone()

yo, go, wo = run_rn(rn_old, xr)
try:
    yn, gn, wn = run_rn(rn_new, xr)
    print('rmsnorm max out diff', float((yo-yn).abs().max()), 'grad diff', float((go-gn).abs().max()), flush=True)
    tn = bench(lambda: run_rn(rn_new, xr), 15)
except Exception as e:
    tn = float('nan'); print('rmsnorm fast failed:', str(e)[:150], flush=True)
to = bench(lambda: run_rn(rn_old, xr), 15)
print(f'rmsnorm fwd+bwd ms old={to:.3f} fast={tn:.3f} ratio={tn/to:.3f}' if tn==tn else f'rmsnorm old={to:.3f}', flush=True)

# ---- 3) EMA foreach ----
# emulate ~190 trunk params totaling ~24M elements
sizes = [448*448]*12 + [448*1200]*12 + [448*1200]*12 + [448]*60 + [1200]*6 + [448]*12
targets = [torch.randn(s, device=dev, dtype=torch.float32) for s in sizes]
sources = [torch.randn_like(t) for t in targets]
m0 = 0.996
ref = [t.clone() for t in targets]

def ema_loop():
    for t, s in zip(targets, sources):
        t.mul_(m0).add_(s, alpha=1.0 - m0)
def ema_foreach():
    torch._foreach_mul_(targets, m0)
    torch._foreach_add_(targets, sources, alpha=1.0 - m0)

for t, r in zip(targets, ref):
    t.copy_(r)
ema_loop()
loop_res = [t.clone() for t in targets]
for t, r in zip(targets, ref):
    t.copy_(r)
ema_foreach()
print('ema foreach equal loop:', all(torch.equal(a, b) for a, b in zip(targets, loop_res)), flush=True)
print(f'ema ms loop={bench(ema_loop,20):.3f} foreach={bench(ema_foreach,20):.3f}', flush=True)

# ---- 4) AxisRoPE forward cost (spatial/temporal) ----
rope_s = AxisRoPE(64, axes=(0,1,2), coord_scale=(0.09,0.09,0.09,1.0), min_wavelength=0.25, max_wavelength=32.0).to(dev)
rope_t = AxisRoPE(64, axes=(3,), coord_scale=(0.09,0.09,0.09,1.0), min_wavelength=0.25, max_wavelength=32.0).to(dev)
cs = torch.randn(960, 19, 4, device=dev, dtype=torch.float32) * 0.1
ct = torch.randn(32*19, 30, 4, device=dev, dtype=torch.float32) * 0.1
print(f'rope spatial ms={bench(lambda: rope_s(cs), 20):.3f} temporal ms={bench(lambda: rope_t(ct), 20):.3f}', flush=True)
print('MICROBENCH-DONE', flush=True)
