"""S1 controls: depth, gain, mask support, and trial-aligned pooling."""

from argparse import Namespace

import pytest
import torch
import yaml

from neobert.eeg.capacity import excitation_capacity
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from scripts import sadl_s1_cap_probe as s1


def test_source_must_match_the_actual_probe_not_just_any_objective_tap():
    config = yaml.safe_load((s1.ROOT / 'conf/eeg_tiny_ablation.yaml').read_text())
    assert s1._readout_indices(config) == {'mid': 2, 'last': 6}
    config['objective']['sadl']['source_depth'] = 4
    with pytest.raises(ValueError, match='source_depth=2'):
        s1._readout_indices(config)


@torch.no_grad()
def test_s1_separates_affine_gain_and_depth_and_preserves_probe_geometry():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = EEGNeoBERT(EEGModelConfig(
            hidden_size=16, num_attention_heads=1, intermediate_size=32,
            num_hidden_layers=6, patch_len=16, stem_type='linear',
        )).eval()
        model.norm.weight[0] = 12
        patches = torch.randn(9, 8, 4, 16)
    coords = torch.zeros(9, 8, 4, 4)
    coords[..., 0] = torch.tensor([-.05, .05, 0., 0.])
    valid = torch.ones(9, 8, 4, dtype=torch.bool)
    valid[..., -1] = False
    args = Namespace(max_stat_samples=64, batch_size=4, stat_seed=42, mask_recipe='A7')
    rng = torch.random.get_rng_state()
    features, row = s1._subject(model, patches, coords, valid, 'cpu', args, {'mid': 2, 'last': 6}, 43)
    assert torch.equal(rng, torch.random.get_rng_state())
    taps = model(patches, coords, valid=valid)
    controls = row['normalization']
    for key, tap in [('mid_raw', taps[2]), ('last_raw', taps[5]), ('last_norm', taps[6]),
                     ('mid_norm', taps[2]), ('last_affine_free', taps[5])]:
        if key in ('mid_norm', 'last_affine_free'):
            tap = tap / (tap.square().mean(-1, keepdim=True) + model.norm.eps).sqrt()
        rows = tap.flatten(0, 1)[s1.sample_indices(valid, 64, 43)]
        assert controls[key]['cap_exc_last'] == pytest.approx(float(excitation_capacity(rows)), abs=1e-5)
    assert controls['last_norm']['cap_exc_last'] < controls['last_affine_free']['cap_exc_last']
    assert set(row['states']) == set(range(7))
    for key, index in [('mid', 2), ('last', 6)]:
        _, expected = s1.ablation._pool_representation(taps[index], valid, coords)
        torch.testing.assert_close(torch.from_numpy(features[key]), torch.from_numpy(expected))
        assert row['capacity'][key]['cap_lateralized'] == pytest.approx(
            float(excitation_capacity(torch.from_numpy(expected))), abs=1e-5)
    assert {(r['n'], r['seed']) for r in row['sampling']} == {(32, 43), (32, 44), (64, 43), (64, 44)}
    groups = row['mask_groups']
    assert groups['masked']['tokens'] + groups['visible']['tokens'] == int(valid.sum())


def test_masked_and_visible_supports_do_not_leak_into_each_other():
    valid = torch.ones(2, 8, 3, dtype=torch.bool)
    valid[..., 2] = False
    mask = torch.zeros_like(valid)
    mask[:, :4] = True
    x = torch.randn(2, 8, 3, 8, generator=torch.Generator().manual_seed(33))
    indices = {'mid': 2, 'last': 6}
    states = {2: x, 6: x}
    dirty = x.clone()
    dirty[mask | ~valid] = 1e4
    result = s1._mask_comparison(states, {2: dirty, 6: dirty}, indices, valid, mask, 16, 1)
    assert result['visible']['online'] == result['visible']['unmasked_same_positions']
    assert result['masked']['online']['mid']['cap_exc_last'] == 0.0
    assert result['masked']['unmasked_same_positions']['mid']['cap_exc_last'] > 0.1


def test_pool_transmission_uses_trials_not_number_of_tokens():
    x = torch.arange(32.).reshape(-1, 1, 1, 1).expand(-1, 8, 4, 4)
    valid = torch.ones(x.shape[:-1], dtype=torch.bool)
    mean = x.mean((1, 2))
    assert s1._pool_transmission(x[:7], mean[:7], valid[:7], 1) is None
    assert s1._pool_transmission(x, mean, valid, 1) > 0.3
    assert s1._pool_transmission(x, mean * 0, valid, 1) == 0.0
