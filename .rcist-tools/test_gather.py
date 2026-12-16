import sys, torch, yaml
sys.path.insert(0, '/root/NeoBERT')
import torch_musa  # noqa
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed
setup_musa_deepspeed()
from accelerate import Accelerator
from neobert.eeg.trainer import build_trainer

cfg = yaml.safe_load(open('/root/NeoBERT/conf/eeg_pretraining.yaml'))
cfg['trainer'].update(compile_encoder=False, compile_rope=False, max_steps=1,
                      eval_interval=0, eval_max_batches=1, save_steps=0, verbose=True)
acc = Accelerator()
trainer = build_trainer(cfg, accelerator=acc)
trainer.objective, trainer.optimizer, trainer.scheduler = acc.prepare(
    trainer.objective, trainer.optimizer, trainer.scheduler)
unwrapped = acc.unwrap_model(trainer.objective)
params = list(unwrapped.trunk.parameters())
views = trainer._deepspeed_fp32_params(unwrapped.trunk)
print('rank', acc.process_index, 'nparams', len(params), 'views_ok', views is not None and len(views) == len(params), flush=True)
assert views is not None
# 1) every view must approximate current bf16 working param (checks no zeros / misalignment)
max_vs_bf16 = max(float((v - p.detach().float()).abs().max()) for v, p in zip(views, params))
# 2) compare selected params against per-parameter safe_get_full_fp32_param.
# Must call the same indices on every rank: DeepSpeed allreduces all params.
from deepspeed.utils import safe_get_full_fp32_param
selected = [0, 1, 2, 3, 50, 100, 150, 170, 171]
ref_diffs = []
for idx in selected:
    ref = safe_get_full_fp32_param(params[idx])
    ref_diffs.append(float((views[idx] - ref).abs().max()))
# 3) local fragment identity check (no collective)
missing_attr_none = 0
frag_diff = 0.0
for v, p in zip(views, params):
    m = getattr(p, '_hp_mapping', None)
    if m is None:
        missing_attr_none += 1
        continue
    a = m.lp_fragment_address
    loc = v.reshape(-1)[int(a.start):int(a.start) + int(a.numel)]
    frag = m.get_hp_fragment().reshape(-1)[:int(a.numel)]
    frag_diff = max(frag_diff, float((loc - frag).abs().max()))
# 4) cross-rank consistency of reconstructed views
sig = torch.tensor([float(v.sum()) for v in views], device=views[0].device)
gathered = [torch.zeros_like(sig) for _ in range(acc.num_processes)]
torch.distributed.all_gather(gathered, sig)
rank_diff = max(float((sig - g).abs().max()) for g in gathered)
print('rank', acc.process_index, 'none_mapping_attr', missing_attr_none,
      'max_vs_bf16', max_vs_bf16,
      'ref_max_diff', max(ref_diffs),
      'frag_diff', frag_diff,
      'cross_rank_sum_diff', rank_diff, flush=True)
acc.end_training()
