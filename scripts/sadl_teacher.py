"""Teacher drift and cross-arm JEPA loss on matched masked F0 tokens."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _visible_context(batch, masked):
    # A7 masks *all* electrodes in a frame. The same-frame visible mean is
    # therefore identically zero. Gather nearest visible patches on each side
    # from the same channel, including a distance and presence indicator.
    # cummax/cummin are unavailable on MPS: compute indices on CPU (bool/int
    # scans are input-only and device-invariant), then index device tensors.
    visible_cpu = (batch.valid & ~batch.mask).cpu()
    t_cpu = torch.arange(visible_cpu.size(1))[None, :, None]
    left_cpu = t_cpu.masked_fill(~visible_cpu, -1).cummax(1).values
    right_cpu = t_cpu.masked_fill(~visible_cpu, visible_cpu.size(1)).flip(1).cummin(1).values.flip(1)
    device = batch.mask.device
    t = torch.arange(batch.mask.size(1), device=device)[None, :, None]
    left = left_cpu.to(device)
    right = right_cpu.to(device)
    visible = visible_cpu.to(device)
    b, time, c = masked.nonzero(as_tuple=True)
    features = [batch.coords[masked].float()]
    for index in (left[masked], right[masked]):
        present = (index >= 0) & (index < visible.size(1))
        neighbor = batch.patches[b, index.clamp(0, visible.size(1)-1), c]
        features.extend([neighbor.masked_fill(~present[:, None], 0), present[:, None],
                         (index - time).masked_fill(~present, 0)[:, None]])
    return torch.cat(features, dim=1).float()


@torch.no_grad()
def teacher_sample(objective, batch):
    """Unaugmented F0 eval; return CPU rows only, never write them to the report."""
    if objective.training:
        raise ValueError('teacher comparison requires eval mode')
    masked = batch.mask & batch.valid
    if not masked.any():
        raise ValueError('no valid masked targets')
    with torch.autocast(batch.patches.device.type, enabled=False):
        args = dict(coords=batch.coords.float(), valid=batch.valid)
        online = objective.trunk(batch.patches.float(), mask=batch.mask, **args)
        target = objective.target(batch.patches.float(), mask=None, **args)
        context = _visible_context(batch, masked)
        loss_mask = masked.flatten(1)
        layers = {}
        for depth, predictor in zip(objective.depths, objective.predictors, strict=True):
            pred = predictor(online[depth].float(), loss_mask)
            x = target[depth].float().reshape(*masked.shape, -1)
            raw = x[masked]
            valid = batch.valid[..., None]
            x = x.masked_fill(~valid, 0)
            mean = x.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
            residual = (x - mean).masked_fill(~valid, 0)
            energy = x.square().sum()
            layers[str(depth)] = dict(prediction=pred.cpu(), raw=raw.cpu(),
                                      target=F.layer_norm(raw, (x.size(-1),)).cpu(),
                                      temporal=float(residual.square().sum()/energy) if energy else None)
    return dict(layers=layers, context=context.cpu(), indices=masked.nonzero().cpu())


def _ratio(a, b):
    return float(a / b) if b > 0 else None


def _geometry(x, ref):
    # Use regular centered feature-space CKA, not a token-by-token Gram matrix.
    distance = _ratio((x-ref).norm(), ref.norm())
    x, ref = x - x.mean(0), ref - ref.mean(0)
    gram = x.T @ x
    cka = _ratio((x.T @ ref).square().sum(), gram.norm() * (ref.T @ ref).norm())
    eig = torch.linalg.eigvalsh(gram.double()).clamp_min(0).flip(0) / len(x)
    p = eig / eig.sum().clamp_min(1e-30)
    rank = float((-torch.special.xlogy(p, p).sum()).exp()) if eig.sum() else None
    return dict(relative_distance=distance, linear_cka=cka, covariance_spectrum=eig.tolist(),
                effective_rank=rank)


def _linear_map(cal, test):
    # Fixed ridge regression. All transforms are fitted on the calibration split.
    x = cal.double()
    mean = x.mean(0)
    std = x.std(0, correction=0)
    std[std < 1e-6] = 1
    x = (x-mean)/std
    z = (test.double()-mean)/std
    gram = x.T @ x
    gram.diagonal().add_(.01 * len(x))
    return x, torch.linalg.solve(gram, z.T).T


def _linear_metrics(linear, fit, y):
    x, z = linear
    mean = fit.double().mean(0)
    pred = (mean + z @ (x.T @ (fit - mean))).float()
    error = _ratio((pred-y).square().sum(), (y-mean).square().sum())
    return dict(r2=1-error if error is not None else None,
                smooth_l1=float(F.smooth_l1_loss(pred, y)))


def _rotation(source, dest):
    # Pure orthogonal map j -> i, no fitted translation, scale or predictor.
    u, _, vh = torch.linalg.svd(source.double().T @ dest.double())
    return (u @ vh).float()


@torch.no_grad()
def teacher_comparison(calibration, evaluation, reference='S0'):
    """Rows = students i, columns = teachers j. Align EMA j to EMA i only
    on the independent calibration subjects, never optimize against a prediction.
    """
    names = list(evaluation)
    if reference not in names or set(names) != set(calibration):
        raise ValueError('need reference and matching arms on both splits')
    for split in (calibration, evaluation):
        ref = split[reference]
        for record in split.values():
            if not (torch.equal(record['indices'], ref['indices']) and
                    torch.equal(record['context'], ref['context'])):
                raise ValueError('mismatched inputs or masked token order')
    linear = _linear_map(calibration[reference]['context'], evaluation[reference]['context'])
    layers = {}
    for depth in evaluation[reference]['layers']:
        fit = {n: calibration[n]['layers'][depth]['target'] for n in names}
        test = {n: evaluation[n]['layers'][depth] for n in names}
        drift, raw, aligned = {}, {}, {}
        for i, a in test.items():
            drift[i] = {key: _geometry(a[key], test[reference][key]) for key in ('raw', 'target')}
            drift[i].update(temporal_energy=a['temporal'], linear=_linear_metrics(linear, fit[i], a['target']))
            raw[i], aligned[i] = {}, {}
            for j, b in test.items():
                y = b['target']
                raw[i][j] = float(F.smooth_l1_loss(a['prediction'], y))
                if i == j:
                    aligned[i][j] = raw[i][j]
                    continue
                rotated = y @ _rotation(fit[j], fit[i])
                aligned[i][j] = float(F.smooth_l1_loss(a['prediction'], rotated))
        layers[depth] = dict(raw=raw, aligned=aligned, drift=drift)
    result = dict(layers=layers, reference=reference, fit_rows=len(calibration[reference]['indices']),
                  eval_rows=len(evaluation[reference]['indices']))
    for metric in ('raw', 'aligned'):
        result[metric] = {i: {j: sum(row[metric][i][j] for row in layers.values())/len(layers)
                              for j in names} for i in names}
    return result
