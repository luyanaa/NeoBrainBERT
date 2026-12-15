import copy

import pytest
import torch
from torch import nn

from scripts.sadl_updates import accumulated_gradients, counterfactuals, route_hook


class SmallPath(nn.Module):
    """Every parameter has a nonzero base gradient and a different extra one."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Module()
        self.trunk.stem = nn.Module()
        self.trunk.stem.proj = nn.Linear(1, 1, bias=False)
        self.trunk.encoder = nn.Module()
        self.trunk.encoder.layers = nn.ModuleList([nn.Linear(1, 1, bias=False)])
        self.trunk.mask_token = nn.Parameter(torch.ones(1))
        with torch.no_grad():
            for p in self.parameters():
                p.fill_(1)

    def forward(self, x, **kwargs):
        stem = self.trunk.stem.proj.weight.squeeze()
        block = self.trunk.encoder.layers[0].weight.squeeze()
        mask = self.trunk.mask_token.squeeze()
        j = (stem + block + mask) * x
        tc = (stem + 2 * block + 3 * mask) * x**2
        sadl = (4 * stem + 5 * block + 6 * mask) * x
        return dict(weights=dict(jepa=1., sigreg=.05, sadl=.003),
                    jepa_loss=j, sigreg_loss=tc, sadl_loss=sadl, loss=j + .05 * tc + .003 * sadl)


@pytest.mark.parametrize('route,ds,db', [('stem', 4, 0), ('encoder', 0, 5)])
def test_only_sadl_is_routed_with_accumulation_and_loss_scaling(route, ds, db):
    obj = SmallPath()
    handle = route_hook(obj, route)
    scale = 1024
    for x in (1., 3.):
        out = obj(x)
        assert float(out['loss'].detach()) == pytest.approx(3*x + .05*6*x**2 + .003*15*x)
        (out['loss'] * (scale / 2)).backward()
    handle.remove()
    assert obj.trunk.stem.proj.weight.grad.item() / scale == pytest.approx(2 + .25 + .006*ds)
    assert obj.trunk.encoder.layers[0].weight.grad.item() / scale == pytest.approx(2 + .50 + .006*db)
    assert obj.trunk.mask_token.grad.item() / scale == pytest.approx(2 + .75)


def test_components_include_tc_and_never_touch_training_gradients():
    obj = SmallPath()
    params = [obj.trunk.stem.proj.weight, obj.trunk.encoder.layers[0].weight, obj.trunk.mask_token]
    base, extra, active = accumulated_gradients(obj, [1., 3.], params, step=1, steps=2, seed=42)
    assert [x.item() for x in base] == pytest.approx([2.25, 2.5, 2.75])
    assert [x.item() for x in extra] == pytest.approx([.024, .030, .036])
    assert active == 2 and all(p.grad is None for p in params)


def test_adamw_delta_matches_real_clipped_steps_and_preserves_state():
    ps = [nn.Parameter(torch.tensor([1., -.2])), nn.Parameter(torch.tensor([.1]))]
    opt = torch.optim.AdamW([{'params': ps[:1]}, {'params': ps[1:], 'lr': .03}], lr=.02, weight_decay=.1)
    for p in ps:
        p.grad = torch.full_like(p, .25)
    opt.step()
    original = copy.deepcopy(opt.state_dict())
    values = [p.detach().clone() for p in ps]
    base = [torch.tensor([1., .2]), torch.tensor([.3])]
    extra = [torch.tensor([-2., 1.]), torch.tensor([.7])]
    groups = ['linear', 'layer_0']
    results = counterfactuals(opt, groups, base, extra, .6)

    def reference(indices):
        params = [nn.Parameter(x.clone()) for x in values]
        other = torch.optim.AdamW([{'params': [p]} for p in params])
        other.load_state_dict(copy.deepcopy(original))
        for i, p in enumerate(params):
            p.grad = (base[i] + extra[i]) if i in indices else base[i].clone()
        nn.utils.clip_grad_norm_(params, .6)
        other.step()
        return torch.cat(params).detach()

    j = reference([])
    for route, ids in [('stem', [0]), ('encoder', [1]), ('full', [0, 1])]:
        d = reference(ids) - j
        assert results[route]['groups']['all']['delta'] == pytest.approx(float(d.norm()))
        assert results[route]['groups']['stem']['update_share'] == pytest.approx(float(d[:2].square().sum()/d.square().sum()))
    assert results['stem']['outside_share'] > 0
    idle = counterfactuals(opt, groups, base, [None, None], .6)
    assert idle['full']['groups']['all']['delta'] == 0
    assert idle['full']['groups']['stem']['update_share'] is None
    torch.testing.assert_close(original, opt.state_dict(), atol=0, rtol=0)
    for p, value in zip(ps, values):
        torch.testing.assert_close(p, value, atol=0, rtol=0)
        assert torch.equal(p.grad, torch.full_like(p, .25))
