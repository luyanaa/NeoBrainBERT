"""Matched, read-only measurements and selection rules for the second SADL pilot."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from neobert.eeg.capacity import (
    capacity_report, capacity_rows, sadl_excitation_loss, sample_indices,
)

SPACES = ('global', 'temporal_relative')
DISCOUNTS = (0.75, 0.80)


@torch.no_grad()
def counterfactual(h, z, valid, tc, zero, limit, seed):
    """Same online states, TC sketch, and stratified sample for both spaces."""
    indices = sample_indices(valid, limit, seed)
    if indices.numel() < 2:
        raise ValueError('S0 calibration requires at least two valid tokens')
    readings = {}
    for space in SPACES:
        x, raw_x = capacity_rows(h, valid, indices, space)
        y, raw_y = capacity_rows(z, valid, indices, space)
        _, q, k = sadl_excitation_loss(
            x, y, regularizer_value=tc, regularizer_zero=zero,
            source_reference=raw_x, endpoint_reference=raw_y,
        )
        readings[space] = (q, k)
    return readings


@dataclass
class TeacherReference:
    """One immutable copy of S0 EMA, shared by all successive arms."""

    step: int
    model: torch.nn.Module | None = None

    @torch.no_grad()
    def evaluate(self, objective, batch, output, online, step, baseline):
        if step < self.step:
            return {}
        if self.model is None:
            if not baseline or step != self.step:
                raise RuntimeError('missing S0 teacher snapshot at the calibration boundary')
            self.model = copy.deepcopy(objective.target).eval().requires_grad_(False)
        if objective.target_noise_sd or objective.target_offset_sd or objective.visible_weight:
            raise ValueError('frozen comparison requires clean teacher views and masked JEPA')
        x = batch.patches if batch.target_patches is None else batch.target_patches
        mask = output['mask']
        if not mask.any():
            raise ValueError('common teacher probe has no masked valid tokens')
        with torch.autocast(device_type=x.device.type, enabled=False):
            target = self.model(
                x.flatten(1, 2).float(), coords=batch.coords.flatten(1, 2).float(),
                mask=None, valid=output['valid'], grid=tuple(x.shape[1:3]),
            )
            losses = []
            for d, predictor in zip(objective.depths, objective.predictors, strict=True):
                pred = predictor(online[d].float(), mask)
                ref = F.layer_norm(target[d][mask].float(), (objective.hidden_size,))
                losses.append(objective._jepa_loss(pred, ref))
            return {'frozen_jepa': torch.stack(losses).mean(), 'ema_jepa': output['jepa_loss'].detach()}


@torch.no_grad()
def probe_capacity(h, z, valid, limit, seed):
    src = capacity_report([h], valid, max_samples=limit, seed=seed)
    endpoint = capacity_report([h, z], valid, source_index=0, max_samples=limit, seed=seed)
    return {
        'sadl_temporal_capacity': src['cap_exc_temporal'],
        'sadl_temporal_relative': src['cap_exc_temporal_relative'],
        'sadl_spatial_capacity': src['cap_exc_spatial'],
        'source_global': src['cap_exc_last'],
        'source_temporal_energy': src['cap_energy_temporal'],
        'source_spatial_energy': src['cap_energy_spatial'],
        'endpoint_global': endpoint['cap_exc_last'],
        'endpoint_temporal_relative': endpoint['cap_exc_temporal_relative'],
        'transmission': endpoint['cap_transmission'],
    }


def _quantiles(values, levels=(10, 25, 50, 75)):
    quantiles = np.percentile(values, levels)
    return {f'p{p}': float(x) for p, x in zip(levels, quantiles, strict=True)}


def _activation(q, k, beta):
    return float(np.mean(k < beta * q))


def calibration_report(rows, steps):
    """Predefine early/middle/late by optimizer step; fit on individual microbatches."""
    times = np.array([r['step'] for r in rows])
    if steps < 3 or not np.array_equal(np.unique(times), np.arange(steps)):
        raise ValueError('calibration needs an uninterrupted S0 trajectory of >=3 steps')
    edge = max(1, steps // 5)
    bounds = {'all': (0, steps), 'early': (0, edge), 'middle': (edge, steps-edge),
              'late': (steps-edge, steps)}
    report = {'step_intervals_exclusive_end': bounds}
    for space in SPACES:
        q, k = np.array([r[space] for r in rows], dtype=float).T
        if not np.isfinite([q, k]).all():
            raise ValueError('nonfinite baseline capacity')
        ratio = (k + 1e-8) / (q + 1e-8)
        report[space] = {}
        for phase, (lo, hi) in bounds.items():
            select = (times >= lo) & (times < hi)
            report[space][phase] = {
                'count': int(select.sum()), 'mean_q': float(q[select].mean()),
                'mean_k': float(k[select].mean()), 'ratio': _quantiles(ratio[select]),
                'activation': {str(b): _activation(q[select], k[select], b) for b in DISCOUNTS},
            }
        if space == 'global':
            rates = report[space]['all']['activation']
            reference = min(rates, key=lambda b: abs(rates[b] - 0.5))
            target = rates[reference]
            if not 0.1 <= target <= 0.9:
                reference, target = None, 0.5
        else:
            beta = float(np.clip(np.quantile(ratio, target), 0, 1))
            report['tr'] = {'matched_global_beta': reference, 'target_rate': target,
                            'beta': beta, 'estimated_rate': _activation(q, k, beta)}
            for phase, (lo, hi) in bounds.items():
                select = (times >= lo) & (times < hi)
                report[space][phase]['tr_activation'] = _activation(q[select], k[select], beta)
    return report


def micro_summary(rows):
    """Keep scheduling off-time out of the diagnostic dose denominator."""
    enabled = [r for r in rows if r['weight'] > 0]
    if not enabled:
        return {}
    gap = np.array([r['sadl_calibrated_demand'] - r['sadl_supply'] for r in enabled])
    return {
        'scheduled_microbatches': len(enabled),
        'sadl_active_fraction': float(np.mean([r['active'] for r in enabled])),
        'sadl_gap_quantiles': _quantiles(gap, (5, 25, 50, 75, 95)),
        'raw_gap_quantiles': _quantiles([r['sadl_raw_demand'] - r['sadl_supply'] for r in enabled]),
    }


def screen(result, baseline):
    """Engineering gate only; no probe outcomes are used to pick the delayed arm."""
    s, ref = result['summary'], baseline['summary']
    def delta(metric):
        return s[metric]['late'] / ref[metric]['late'] - 1
    groups = s['gradient_groups']
    shared = groups['shared']
    ratio = shared['active_median_ratio']
    overhead = s['timing']['clean_seconds_per_step'] / ref['timing']['clean_seconds_per_step'] - 1
    jepa, tc = delta('jepa_convergence'), delta('tc_convergence')
    checks = {
        'finite': (s['finite_fraction'] == 1 and s['gradient_ratio']['errors'] == 0
                   and all(m['finite'] for m in result['measurements'])),
        'selective': 0.10 <= s['sadl_active_fraction'] <= 0.90,
        'gradient': ratio is not None and 0.01 <= ratio <= 0.05,
        'direction': all(groups[key]['strong_negative_fraction'] is not None and
                         groups[key]['strong_negative_fraction'] < 0.5
                         for key in ('shared', 'stem', 'early', 'middle')),
        'jepa': jepa < 0.03, 'tc': tc < 0.05, 'time': overhead < 0.05,
    }
    return {'checks': checks, 'passed': sum(bool(v) for v in checks.values()),
            'relative_jepa': jepa, 'relative_tc': tc, 'relative_step_time': overhead,
            'eligible': bool(checks['finite'] and checks['selective'] and checks['jepa']
                             and shared['active_count'] >= 3 and sum(checks.values()) >= 6)}
