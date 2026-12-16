import sys, time, torch
sys.path.insert(0, '/root/NeoBERT')
import torch_musa  # noqa
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed
setup_musa_deepspeed()
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

dev = 'musa'
base = dict(patch_len=128, stem_type='hybrid', stem_conv_kernels=(3, 7, 15),
            rope_min_wavelength=0.25, rope_max_wavelength=32.0,
            dropout=0.0, qk_norm=True, layer_scale_init=0.1,
            fix_init_weight=True, drop_path_rate=0.0, use_spd=False)
configs = [
    ('A_448x12_1792', 448, 7, 12, 1792),
    ('B_512x9_2048', 512, 8, 9, 2048),
    ('E_512x10_1792', 512, 8, 10, 1792),
    ('F_512x12_2048', 512, 8, 12, 2048),
]
B, T, C, P = 16, 30, 64, 128
torch.manual_seed(0)
tokens = torch.randn(B, T, C, P, device=dev, dtype=torch.float32)
coords = torch.randn(B, T, C, 4, device=dev, dtype=torch.float32) * 0.1
valid = torch.ones(B, T, C, device=dev, dtype=torch.bool)
tokens_per_fwd = B * T * C

def bench(fn, n=2):
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / n * 1e3

for name, H, heads, L, I in configs:
    lt = tuple(('ts' * ((L + 1) // 2))[:L])
    cfg = EEGModelConfig(hidden_size=H, num_attention_heads=heads,
        num_hidden_layers=L, intermediate_size=I, layer_types=lt, **base)
    model = EEGNeoBERT(cfg).to(dev).to(torch.bfloat16).train()
    nparams = sum(p.numel() for p in model.parameters())
    def step():
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev, dtype=torch.bfloat16):
            states = model(tokens, coords, mask=None, valid=valid, grid=(T, C))
            loss = states[-1].float().pow(2).mean()
        loss.backward()
    ms = bench(step, 2)
    print(f'{name}: params={nparams/1e6:.2f}M fwd+bwd={ms:.1f}ms tok/s={tokens_per_fwd/(ms/1e3):.0f}', flush=True)
    del model
    torch.musa.empty_cache()
print('ARCH512-DONE', flush=True)
