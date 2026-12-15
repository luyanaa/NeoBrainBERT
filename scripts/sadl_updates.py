"""SADL-only routes and one-step interventions on a matched Tiny F0 snapshot."""
from __future__ import annotations

import copy
import math
from collections import defaultdict

import torch

from scripts.sadl_gradients import parameter_group

STEM = frozenset(('linear', 'conv', 'fft', 'norm'))
ENCODER = frozenset(('layer_0', 'layer_1', 'layer_2'))
ROUTES = {'stem': STEM, 'encoder': ENCODER}


def base_loss(out):
    # The locked pilot has no other nonzero terms. Do not cancel two large
    # opposing gradients through (total - SADL) on the shared graph.
    weights = out['weights']
    return weights['jepa'] * out['jepa_loss'] + weights['sigreg'] * out['sigreg_loss']


class _Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, gradients, *params):
        ctx.save_for_backward(*gradients)
        return value

    @staticmethod
    def backward(ctx, scale):
        # Accelerate's accumulation and AMP factors arrive here exactly once;
        # the trainer unscales/clips the combined gradients at the sync boundary.
        return None, None, *(scale * g for g in ctx.saved_tensors)


def route_hook(module, route):
    """Single-process pilot only. No freezing or hooks on shared parameters."""
    groups = ROUTES[route]
    params = tuple(p for name, p in module.named_parameters()
                   if p.requires_grad and parameter_group(name) in groups)
    if not params:
        raise ValueError(f'empty {route} route')

    def apply_route(_module, _args, out):
        term = out['weights']['sadl'] * out['sadl_loss']
        if term.requires_grad:
            gradients = torch.autograd.grad(term, params, retain_graph=True)
            out['loss'] = base_loss(out) + _Route.apply(term.detach(), gradients, *params)

    return module.register_forward_hook(apply_route)


def _accumulate(acc, grads):
    for i, grad in enumerate(grads):
        if grad is not None:
            if acc[i] is None:
                acc[i] = grad.detach()
            else:
                acc[i].add_(grad.detach())


def accumulated_gradients(objective, batches, params, *, step, steps, seed):
    """Equal microbatch weights, not a single covariance over the effective batch."""
    base, extra = [None] * len(params), [None] * len(params)
    active = 0
    with torch.random.fork_rng(devices=[params[0].device] if params[0].is_cuda else []):
        torch.manual_seed(seed)
        for batch in batches:
            out = objective(batch, step=step, total_steps=steps, compute_diagnostics=False)
            term = out['sadl_loss'] * out['weights']['sadl']
            active += int(term.detach() > 0)
            if term.requires_grad:
                _accumulate(extra, torch.autograd.grad(
                    term / len(batches), params, allow_unused=True, retain_graph=True))
            _accumulate(base, torch.autograd.grad(
                base_loss(out) / len(batches), params, allow_unused=True))
    return base, extra, active


def _simulate(optimizer, base, extra, clip):
    # Execute PyTorch AdamW itself, including real step counters, group LR,
    # weight decay, eps and moments. A load_state_dict alone may alias moments.
    trial = copy.deepcopy(optimizer)
    params = [p for group in trial.param_groups for p in group['params']]
    for p, b, s in zip(params, base, extra, strict=True):
        if b is not None and s is not None:
            p.grad = b + s
        elif b is not None or s is not None:
            p.grad = (b if b is not None else s).clone()
    norm = torch.nn.utils.clip_grad_norm_(params, clip if clip > 0 else math.inf,
                                         error_if_nonfinite=True)
    trial.step()
    return [p.detach() for p in params], float(norm)


@torch.no_grad()
def _stats(groups, params, before, after, base, dose):
    accum = defaultdict(list)
    counts = defaultdict(int)
    for g, p, x, y, b, s in zip(groups, params, before, after, base, dose, strict=True):
        zero = p.new_zeros(())
        row = torch.stack([p.square().sum(), (x-p).square().sum(), (y-x).square().sum(),
                           zero if b is None else b.square().sum(),
                           zero if s is None else s.square().sum()])
        for group in [g, 'all'] + (['stem'] if g in STEM else ['encoder'] if g in ENCODER else []):
            accum[group].append(row)
            counts[group] += p.numel()
    rows = torch.stack([torch.stack(parts).sum(0) for parts in accum.values()]).cpu()
    if not torch.isfinite(rows).all():
        raise FloatingPointError('non-finite gradient or update')
    total = rows[list(accum).index('all')]
    result = {}
    for group, (p, j, d, b, s) in zip(accum, rows.tolist()):
        result[group] = dict(count=counts[group], parameter_norm=math.sqrt(p),
                             base_update=math.sqrt(j), delta=math.sqrt(d),
                             relative_update=math.sqrt(d)/(math.sqrt(p)+1e-12),
                             update_share=d/float(total[2]) if total[2] else None,
                             base_gradient=math.sqrt(b), gradient=math.sqrt(s),
                             gradient_rms=math.sqrt(s/counts[group]),
                             gradient_share=s/float(total[4]) if total[4] else None)
    return result


def counterfactuals(optimizer, groups, base, extra, clip):
    """Compare route-specific *post-clip* updates against the same JEPA+TC step."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError('AdamW optimizer required')
    params = [p for group in optimizer.param_groups for p in group['params']]
    before, norm = _simulate(optimizer, base, [None] * len(base), clip)
    results = {'lr': [g['lr'] for g in optimizer.param_groups], 'base_preclip': norm}
    for key, route in [('full', None), *ROUTES.items()]:
        dose = [s if route is None or group in route else None
                for group, s in zip(groups, extra, strict=True)]
        after, combined = _simulate(optimizer, base, dose, clip)
        stats = _stats(groups, params, before, after, base, dose)
        # A masked-out group can still move when the global clip factor changes.
        outside = None
        if route is not None and stats['all']['delta']:
            outside = sum(s['update_share'] for g, s in stats.items()
                          if g in groups and g not in route)
        results[key] = dict(preclip=combined, outside_share=outside, groups=stats)
    return results


def adamw_diagnostics(trainer, batches, *, step, seed):
    obj = trainer.accelerator.unwrap_model(trainer.objective)
    optimizer = trainer.optimizer.optimizer
    groups = {p: parameter_group(name) for name, p in obj.named_parameters()}
    params = [p for group in optimizer.param_groups for p in group['params']]
    if len(batches) != trainer.accelerator.gradient_accumulation_steps:
        raise ValueError('incomplete diagnostic accumulation')
    base, extra, active = accumulated_gradients(
        obj, batches, params, step=step, steps=trainer.max_steps, seed=seed)
    result = counterfactuals(optimizer, [groups[p] for p in params], base, extra,
                            trainer.grad_clip)
    return dict(active=active, micros=len(batches), **result)
