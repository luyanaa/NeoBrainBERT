import copy
import json

import pytest
import torch
from torch.nn import functional as F

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective
from scripts.sadl_teacher import teacher_sample, teacher_comparison


def _batch(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 5, 3, 8, generator=g)
    valid = torch.ones(x.shape[:-1], dtype=torch.bool)
    valid[:, 0, 1] = False
    mask = torch.zeros_like(valid)
    mask[:, 1:3] = True
    mask[:, 0, 1] = True
    return EEGBatch(patches=x, coords=torch.randn(2, 5, 3, 4, generator=g), mask=mask, valid=valid)


def test_diagonal_matches_actual_jepa_and_uses_only_visible_context():
    torch.manual_seed(4)
    trunk = EEGNeoBERT(EEGModelConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                                    num_hidden_layers=6, layer_types=tuple('tststs'), patch_len=8))
    obj = EEGPretrainObjective(trunk, hidden_size=16, patch_len=8, depths=(2,4,6),
                              predictor_size=8, sigreg_weight=0, vicreg_weight=0).eval()
    b = _batch(8)
    fit = teacher_sample(obj, _batch(7))
    rng = torch.get_rng_state()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        sample = teacher_sample(obj, b)
    assert torch.equal(rng, torch.get_rng_state()) and all(p.grad is None for p in obj.parameters())
    result = teacher_comparison({'S0': fit}, {'S0': sample})
    assert result['raw']['S0']['S0'] == pytest.approx(float(obj(b, step=0, total_steps=5)['jepa_loss']))
    assert result['eval_rows'] == int((b.valid & b.mask).sum())
    assert result['layers']['2']['drift']['S0']['target']['linear_cka'] == pytest.approx(1, abs=1e-5)
    json.dumps(result, allow_nan=False)
    corrupted = copy.deepcopy(b)
    corrupted.patches[~b.valid] = torch.nan
    torch.testing.assert_close(teacher_sample(obj, corrupted), sample)
    corrupted.patches[b.mask & b.valid] += 10
    after = teacher_sample(obj, corrupted)
    assert torch.equal(after['context'], sample['context'])
    assert not torch.equal(after['layers']['2']['raw'], sample['layers']['2']['raw'])
    b.mask.zero_()
    with pytest.raises(ValueError, match='no valid'):
        teacher_sample(obj, b)


def test_cross_arm_alignment_uses_calibration_teacher_only():
    def make_split(seed):
        x = torch.randn(48, 6, generator=torch.Generator().manual_seed(seed))
        def record(y, pred):
            return dict(indices=torch.arange(len(x)), context=x,
                        layers={'2': dict(target=y, raw=y, prediction=pred, temporal=.5)})
        return {'S0': record(x, x), 'B': record(x.roll(1, 1), x.roll(1, 1) + .1)}
    fit, test = make_split(6), make_split(8)
    a = teacher_comparison(fit, test)
    s0, b = [test[n]['layers']['2'] for n in ('S0', 'B')]
    assert a['raw']['S0']['B'] == pytest.approx(float(F.smooth_l1_loss(s0['prediction'], b['target'])))
    assert a['aligned']['S0']['B'] < 1e-11
    assert a['aligned']['B']['S0'] == pytest.approx(.005)
    assert a['aligned']['B']['B'] == a['raw']['B']['B']
    assert a['layers']['2']['drift']['B']['linear']['r2'] > .99
    fit['B']['layers']['2']['prediction'].zero_()
    assert teacher_comparison(fit, test)['aligned'] == a['aligned']
    fit['B']['layers']['2']['target'] = fit['S0']['layers']['2']['target']
    assert teacher_comparison(fit, test)['aligned']['S0']['B'] == pytest.approx(a['raw']['S0']['B'])
    test['B']['indices'] = test['B']['indices'].flip(0)
    with pytest.raises(ValueError, match='mismatched'):
        teacher_comparison(fit, test)
