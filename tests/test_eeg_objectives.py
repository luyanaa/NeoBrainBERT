"""Contract tests for the EEG pretraining objective orchestration."""

import pytest
import torch
from torch import nn

from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective


class DummyTrunk(nn.Module):
    def __init__(self, hidden: int = 16, patch_len: int = 4, layers: int = 4):
        super().__init__()
        self.embed = nn.Linear(patch_len, hidden)
        self.blocks = nn.ModuleList(
            nn.Linear(hidden, hidden) for _ in range(layers)
        )
        self.last_mask = "unset"
        self.last_valid = "unset"

    def forward(self, tokens, coords, mask=None, valid=None, grid=None):
        self.last_mask = mask
        self.last_valid = valid
        x = self.embed(tokens) + coords[..., :1]
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        states = []
        for block in self.blocks:
            x = torch.tanh(block(x))
            states.append(x)
        return tuple(states)


class SeparatedTapTrunk(nn.Module):
    """Depth 2 is token-constant (zero supply); depth 3 varies."""

    def __init__(self, hidden: int = 16, patch_len: int = 4):
        super().__init__()
        self.embed = nn.Linear(patch_len, hidden)
        self.mix = nn.Linear(hidden, hidden)

    def forward(self, tokens, coords, mask=None, valid=None, grid=None):
        x = torch.tanh(self.embed(tokens) + coords[..., :1])
        endpoint = torch.tanh(self.mix(x))
        source = x.mean(dim=(0, 1), keepdim=True).expand_as(x)
        return (source, source, source, endpoint)


def make_batch(batch=2, times=2, channels=3, patch_len=4, masked=True):
    torch.manual_seed(0)
    patches = torch.randn(batch, times, channels, patch_len)
    coords = torch.randn(batch, times, channels, 4) * 0.1
    mask = torch.zeros(batch, times, channels, dtype=torch.bool)
    if masked:
        mask[..., 0] = True
    return EEGBatch(patches=patches, coords=coords, mask=mask)


def make_objective(trunk=None, **kwargs):
    trunk = DummyTrunk() if trunk is None else trunk
    config = dict(
        hidden_size=16, depths=(0, 2, 3), patch_len=4, predictor_size=8
    )
    config.update(kwargs)
    return EEGPretrainObjective(trunk, **config)


@pytest.mark.parametrize("source,endpoint", [(None, 3), (7, 3), (2, 1), (3, 2), (2, 2)])
def test_sadl_never_substitutes_another_tap(source, endpoint):
    with pytest.raises(ValueError, match="source_depth"):
        make_objective(sadl_diagnostics=True, sadl_source_depth=source, sadl_endpoint_depth=endpoint)


@pytest.mark.parametrize("source,endpoint,space", [
    (2, 6, "global"), (4, 6, "temporal"), (2, 4, "temporal_relative"),
])
def test_sadl_space_and_demand_follow_selected_pair(source, endpoint, space):
    from neobert.eeg.capacity import capacity_report

    obj = make_objective(
        depths=(2, 4, 6), sadl_source_depth=source, sadl_endpoint_depth=endpoint,
        sadl_enabled=True, sadl_weight=0.01, sadl_space=space, sigreg_weight=0.05,
    )
    gen = torch.Generator().manual_seed(2)
    taps = {i: torch.randn(3, 8, 4, 16, generator=gen, requires_grad=True) for i in obj.depths}
    valid = torch.rand(3, 8, 4, generator=gen) > 0.05
    rng = torch.random.get_rng_state()
    _, q, k = obj._sadl_terms(tuple(taps.values()), valid, torch.tensor(0.0))
    key = {"global": "cap_exc_last", "temporal": "cap_exc_temporal",
           "temporal_relative": "cap_exc_temporal_relative"}[space]
    torch.testing.assert_close(k, capacity_report([taps[source]], valid)[key])
    assert q > 0
    taps[endpoint] = torch.zeros_like(taps[endpoint])
    _, zero_q, _ = obj._sadl_terms(tuple(taps.values()), valid, torch.tensor(0.0))
    assert zero_q == 0
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"sadl_demand_discount": -0.1}, "sadl_demand_discount"),
        ({"sadl_demand_discount": 1.1}, "sadl_demand_discount"),
        ({"sadl_start_step": -1}, "sadl_start_step"),
        ({"sadl_warmup_steps": -1}, "sadl_warmup_steps"),
    ],
)
def test_sadl_discount_and_schedule_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_objective(
            sadl_enabled=True,
            sadl_weight=0.01,
            sigreg_weight=0.05,
            sadl_source_depth=2,
            sadl_endpoint_depth=3,
            **kwargs,
        )


def test_sadl_start_and_linear_warmup_gate_weight():
    base = dict(
        sadl_enabled=True,
        sadl_weight=0.04,
        sigreg_weight=0.05,
        sadl_source_depth=2,
        sadl_endpoint_depth=3,
    )
    scheduled = make_objective(
        sadl_start_step=4, sadl_warmup_steps=4, **base
    )
    assert scheduled.effective_weights(3)["sadl"] == 0.0
    assert scheduled.effective_weights(4)["sadl"] == 0.0
    assert scheduled.effective_weights(5)["sadl"] == pytest.approx(0.01)
    assert scheduled.effective_weights(6)["sadl"] == pytest.approx(0.02)
    assert scheduled.effective_weights(8)["sadl"] == pytest.approx(0.04)
    assert scheduled.effective_weights(20)["sadl"] == pytest.approx(0.04)

    immediate = make_objective(**base)
    assert immediate.effective_weights(0)["sadl"] == pytest.approx(0.04)
    abrupt = make_objective(sadl_start_step=4, **base)
    assert abrupt.effective_weights(3)["sadl"] == 0.0
    assert abrupt.effective_weights(4)["sadl"] == pytest.approx(0.04)


def test_sadl_before_start_reports_real_demands_without_grad_or_rng_change():
    from neobert.eeg.capacity import supply_loss

    objective = EEGPretrainObjective(
        SeparatedTapTrunk(),
        hidden_size=16,
        depths=(2, 3),
        patch_len=4,
        predictor_size=8,
        sigreg_weight=0.05,
        sadl_enabled=True,
        sadl_weight=0.02,
        sadl_mode="excitation_only",
        sadl_demand_alpha=0.0,
        sadl_demand_discount=0.5,
        sadl_start_step=5,
        sadl_warmup_steps=2,
        sadl_source_depth=2,
        sadl_endpoint_depth=3,
    )
    batch = make_batch()

    state = torch.random.get_rng_state()
    objective.sadl_enabled = False
    torch.set_rng_state(state)
    disabled = objective(batch, step=0)
    disabled_rng = torch.random.get_rng_state()

    objective.sadl_enabled = True
    torch.set_rng_state(state)
    before = objective(batch, step=0)
    before_rng = torch.random.get_rng_state()

    assert torch.equal(before_rng, disabled_rng)
    torch.testing.assert_close(
        before["loss"], disabled["loss"], rtol=0, atol=0
    )
    assert before["weights"]["sadl"] == 0.0
    assert before["sadl_loss"].requires_grad is False
    assert float(before["sadl_loss"]) > 0.0
    assert float(before["sadl_raw_demand"]) > 0.0
    assert float(before["sadl_supply"]) == pytest.approx(0.0, abs=1e-7)
    assert float(before["sadl_calibrated_demand"]) == pytest.approx(
        0.5 * float(before["sadl_raw_demand"])
    )
    assert float(before["sadl_demand"]) == pytest.approx(
        float(before["sadl_calibrated_demand"])
    )
    assert float(before["sadl_active_fraction"]) == 0.0

    # At the start step with warmup the gate is still zero; after one warmup
    # step the loss is weighted and differentiated.
    at_start = objective(batch, step=5)
    assert at_start["weights"]["sadl"] == 0.0
    assert at_start["sadl_loss"].requires_grad is False
    assert float(at_start["sadl_active_fraction"]) == 0.0

    active = objective(batch, step=6)
    assert active["weights"]["sadl"] == pytest.approx(0.01)
    assert active["sadl_loss"].requires_grad
    assert float(active["sadl_active_fraction"]) == 1.0
    torch.testing.assert_close(
        active["sadl_loss"].detach(),
        supply_loss(
            active["sadl_calibrated_demand"], active["sadl_supply"]
        ),
    )

    objective.sadl_demand_discount = 0.0
    discounted_zero = objective(batch, step=6)
    assert float(discounted_zero["sadl_raw_demand"]) > 0.0
    assert float(discounted_zero["sadl_calibrated_demand"]) == 0.0
    assert float(discounted_zero["sadl_demand"]) == 0.0
    assert float(discounted_zero["sadl_loss"]) == 0.0
    assert float(discounted_zero["sadl_active_fraction"]) == 0.0


def test_sadl_temporal_relative_and_disabled_outputs():
    objective = make_objective(
        sadl_enabled=True,
        sadl_weight=0.01,
        sigreg_weight=0.05,
        sadl_source_depth=2,
        sadl_endpoint_depth=3,
        sadl_space="temporal_relative",
        sadl_demand_discount=0.25,
    )
    out = objective(make_batch())
    assert objective.sadl_space == "temporal_relative"
    assert out["weights"]["sadl"] == pytest.approx(0.01)
    assert float(out["sadl_calibrated_demand"]) == pytest.approx(
        0.25 * float(out["sadl_raw_demand"])
    )
    assert float(out["sadl_demand"]) == pytest.approx(
        float(out["sadl_calibrated_demand"])
    )
    assert float(out["sadl_active_fraction"]) in (0.0, 1.0)

    disabled = make_objective()
    out_off = disabled(make_batch())
    for key in (
        "sadl_loss",
        "sadl_raw_demand",
        "sadl_calibrated_demand",
        "sadl_demand",
        "sadl_supply",
        "sadl_active_fraction",
    ):
        assert float(out_off[key]) == 0.0
    assert out_off["weights"]["sadl"] == 0.0


def test_default_objective_is_jepa_only():
    objective = make_objective()
    out = objective(make_batch())

    assert out["loss"].requires_grad
    assert torch.isfinite(out["loss"])
    assert out["jepa_loss"].item() > 0
    assert out["cfm_loss"].item() == 0.0
    assert objective.cfm is None
    assert objective.effective_weights()["cfm"] == 0.0

    out["loss"].backward()
    assert objective.trunk.embed.weight.grad is not None
    assert objective.predictors[0].mlp[0].weight.grad is not None
    assert all(p.grad is None for p in objective.target.parameters())


def test_cfm_is_an_explicit_diagnostic_head():
    objective = make_objective(
        use_cfm=True, cfm_weight=0.1, decoder_conditioning="both"
    )
    out = objective(make_batch())

    assert out["cfm_loss"].item() > 0
    assert objective.cfm is not None
    out["cfm_loss"].backward()
    assert objective.cfm.cond_proj.weight.grad is not None
    assert objective.recon_fusion.weight.grad is not None


def test_train_keeps_ema_branches_in_eval():
    objective = make_objective(use_contrastive=True)
    objective.train()

    assert not objective.target.training
    assert not objective.ema_projection.training


def test_contrastive_single_sample_fallback():
    batch = make_batch(batch=1)
    batch.patches2 = torch.randn_like(batch.patches)

    objective = make_objective(use_contrastive=True)
    out = objective(batch)

    assert torch.isfinite(out["contrastive_loss"])
    assert out["contrastive_loss"].item() > 0


def test_update_ema_accepts_explicit_fp32_params():
    objective = make_objective()
    before = objective.target.module.embed.weight.detach().clone()
    params = [
        parameter.detach().clone() + 0.01
        for parameter in objective.trunk.parameters()
    ]

    momentum = objective.update_ema(params=params, step=0)

    assert momentum == pytest.approx(0.999)
    assert not torch.equal(
        before, objective.target.module.embed.weight
    )


def test_valid_padding_is_passed_and_excluded_from_loss():
    batch = make_batch()
    batch.valid = torch.ones_like(batch.mask)
    batch.valid[..., 1] = False

    objective = make_objective()
    out = objective(batch)

    expected_valid = batch.valid.reshape(2, -1)
    assert torch.equal(objective.trunk.last_valid, expected_valid)
    assert torch.equal(
        objective.target.module.last_valid, expected_valid
    )
    assert torch.equal(
        out["mask"], batch.mask.reshape(2, -1) & expected_valid
    )


def test_ema_target_sees_the_full_input():
    objective = make_objective()
    objective(make_batch())

    assert objective.trunk.last_mask is not None
    assert objective.target.module.last_mask is None


def test_all_visible_batch_is_zero_and_backward_safe():
    objective = make_objective()
    out = objective(make_batch(masked=False))

    assert out["loss"].item() == 0.0
    out["loss"].backward()

    grad = objective.predictors[0].norm.weight.grad
    assert grad is not None
    assert torch.count_nonzero(grad) == 0


def test_cfm_warmup_scales_the_weight():
    objective = make_objective(
        use_cfm=True, cfm_warmup_steps=10, cfm_weight=0.2
    )

    assert objective.effective_weights(0)["cfm"] == 0.0
    assert objective.effective_weights(5)["cfm"] == pytest.approx(0.1)
    assert objective.effective_weights(10)["cfm"] == pytest.approx(0.2)
    assert objective.effective_weights(50)["cfm"] == pytest.approx(0.2)


def test_decoder_head_adds_mae_loss():
    objective = make_objective(use_decoder=True, mae_weight=1.0)
    out = objective(make_batch())

    assert out["mae_loss"].item() > 0
    out["loss"].backward()
    assert objective.decoder.decoder[0].weight.grad is not None


def test_contrastive_and_subject_heads():
    batch = make_batch()
    batch.patches2 = torch.randn_like(batch.patches)
    batch.coords2 = batch.coords.clone()
    batch.subject_ids = torch.tensor([0, 1])

    objective = make_objective(
        use_contrastive=True, use_subject=True, num_subjects=3
    )
    out = objective(batch)

    assert out["contrastive_loss"].item() > 0
    assert out["subject_loss"].item() > 0
    out["loss"].backward()
    assert objective.projection.net[1].weight.grad is not None
    assert objective.subject.classifier[0].weight.grad is not None


def test_update_ema_moves_target_and_projection():
    objective = make_objective(use_contrastive=True)
    target_before = objective.target.module.embed.weight.detach().clone()
    projection_before = objective.ema_projection.net[1].weight.detach().clone()

    with torch.no_grad():
        objective.trunk.embed.weight.add_(0.05)
        objective.projection.net[1].weight.add_(0.05)

    momentum = objective.update_ema(step=0)

    assert momentum == pytest.approx(0.999)
    assert not torch.equal(target_before, objective.target.module.embed.weight)
    assert not torch.equal(
        projection_before, objective.ema_projection.net[1].weight
    )


def test_missing_depth_raises():
    trunk = DummyTrunk(layers=2)
    objective = EEGPretrainObjective(
        trunk,
        hidden_size=16,
        depths=(0, 2),
        patch_len=4,
        predictor_size=8,
    )
    with pytest.raises(ValueError, match="hidden states"):
        objective(make_batch())


def test_patch_length_mismatch_raises():
    objective = make_objective(patch_len=8)
    with pytest.raises(ValueError, match="patch_len"):
        objective(make_batch())


def test_mask_must_be_boolean():
    batch = make_batch()
    batch.mask = batch.mask.to(torch.int8)
    with pytest.raises(TypeError, match="boolean"):
        make_objective()(batch)


def test_coords_shape_is_checked():
    batch = make_batch()
    batch.coords = batch.coords[..., :3]
    with pytest.raises(ValueError, match="coords"):
        make_objective()(batch)


class TensorTrunk(DummyTrunk):
    def forward(self, tokens, coords, mask=None, valid=None, grid=None):
        return torch.zeros(tokens.shape[0], tokens.shape[1], 16)


def test_trunk_must_return_a_sequence():
    objective = EEGPretrainObjective(
        TensorTrunk(),
        hidden_size=16,
        depths=(0,),
        patch_len=4,
        predictor_size=8,
    )
    with pytest.raises(TypeError, match="sequence"):
        objective(make_batch())


def test_depths_must_be_strictly_increasing():
    with pytest.raises(ValueError, match="increasing"):
        EEGPretrainObjective(DummyTrunk(), depths=(1, 1))
    with pytest.raises(ValueError, match="increasing"):
        EEGPretrainObjective(DummyTrunk(), depths=(2, 1))


def test_depths_must_not_be_empty():
    with pytest.raises(ValueError, match="at least one"):
        EEGPretrainObjective(DummyTrunk(), depths=())


def test_visible_token_loss_on_all_visible_batch():
    objective = make_objective(visible_weight=0.1)
    out = objective(make_batch(masked=False))

    assert out["visible_loss"].item() > 0
    assert out["loss"].requires_grad
    out["loss"].backward()
    assert objective.predictors[0].mlp[0].weight.grad is not None


def test_staged_loss_gating_and_renormalization():
    objective = make_objective(
        use_cfm=True,
        cfm_start_step=10,
        cfm_warmup_steps=5,
        cfm_weight=0.5,
        renormalize_active=False,
    )
    assert objective.effective_weights(0)["cfm"] == 0.0
    assert objective.effective_weights(10)["cfm"] == 0.0
    assert objective.effective_weights(15)["cfm"] == pytest.approx(0.5)

    renorm = make_objective(
        use_cfm=True,
        cfm_start_step=10,
        cfm_weight=0.5,
        renormalize_active=True,
    )
    early = renorm.effective_weights(0)
    assert early["cfm"] == 0.0
    assert early["jepa"] > renorm.jepa_weight


def test_target_augmentation_is_train_only():
    objective = make_objective(target_offset_sd=0.1, target_noise_sd=0.05)
    batch = make_batch()

    objective.eval()
    with torch.no_grad():
        first = objective(batch)["jepa_loss"].item()
        second = objective(batch)["jepa_loss"].item()
    assert first == pytest.approx(second, rel=1e-6, abs=1e-6)

    objective.train()
    torch.manual_seed(0)
    left = objective(batch)["jepa_loss"].item()
    torch.manual_seed(1)
    right = objective(batch)["jepa_loss"].item()
    assert left != pytest.approx(right)


def test_quantile_and_fft_heads_add_losses():
    objective = make_objective(
        use_quantile=True,
        quantile_weight=0.2,
        use_fft=True,
        fft_weight=0.2,
    )
    out = objective(make_batch())

    assert out["quantile_loss"].item() > 0
    assert out["fft_loss"].item() > 0
    out["loss"].backward()
    assert objective.quantile_decoder.decoder[0].weight.grad is not None
    assert objective.fft_head.decoder[0].weight.grad is not None


def test_patch_window_is_registered_and_mean_one():
    objective = make_objective()

    assert objective.patch_weight.shape == (1, 4)
    assert objective.patch_weight.mean().item() == pytest.approx(1.0)


def test_reconstruct_mask_selects_sparse_reconstruction_support():
    batch = make_batch()
    batch.reconstruct_mask = batch.mask.clone()
    batch.reconstruct_mask[..., 1] = False
    objective = make_objective(use_decoder=True, decoder_conditioning="encoder")
    out = objective(batch)

    expected = (batch.mask.reshape(2, -1) & batch.reconstruct_mask.reshape(2, -1))
    assert torch.equal(out["reconstruct_mask"], expected)
    assert out["mae_loss"].item() > 0
    out["loss"].backward()
    assert objective.decoder.decoder[0].weight.grad is not None


@pytest.mark.parametrize("conditioning", ["encoder", "predictor", "both"])
def test_decoder_conditioning_variants(conditioning):
    objective = make_objective(
        use_decoder=True,
        mae_weight=1.0,
        decoder_conditioning=conditioning,
    )
    out = objective(make_batch())

    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert objective.decoder.decoder[0].weight.grad is not None
    if conditioning == "both":
        assert objective.recon_fusion is not None
        assert objective.recon_fusion.weight.grad is not None
    else:
        assert objective.recon_fusion is None


def test_summary_predictor_adds_full_sequence_alignment_loss():
    objective = make_objective(
        summary_weight=0.1,
        summary_depth=1,
        summary_heads=4,
        summary_intermediate_size=16,
    )
    out = objective(make_batch())

    assert out["summary_loss"].item() > 0
    assert objective.effective_weights()["summary"] == pytest.approx(0.1)
    out["loss"].backward()
    assert objective.summary.blocks[0].attn.qkv.weight.grad is not None


def test_jepa_loss_type_and_reconstruct_mask_validation():
    mse = make_objective(jepa_loss_type="mse")
    assert torch.isfinite(mse(make_batch())["jepa_loss"])

    with pytest.raises(ValueError, match="jepa_loss_type"):
        make_objective(jepa_loss_type="l1")

    batch = make_batch()
    batch.reconstruct_mask = batch.mask.to(torch.int8)
    with pytest.raises(TypeError, match="reconstruct_mask"):
        make_objective()(batch)


def test_channel_subset_summary_views_add_distillation_loss():
    objective = make_objective(
        summary_weight=0.1,
        summary_depth=1,
        summary_heads=4,
        summary_intermediate_size=16,
        summary_views=1,
        summary_view_keep=0.7,
    )
    out = objective(make_batch())

    assert out["summary_loss"].item() > 0
    assert out["summary_view_loss"].item() > 0
    out["loss"].backward()
    assert objective.summary.blocks[0].attn.qkv.weight.grad is not None


def test_summary_views_require_summary_weight():
    with pytest.raises(ValueError, match="summary_weight"):
        make_objective(summary_views=1, summary_weight=0.0)


def test_frozen_teacher_does_not_update():
    objective = make_objective(teacher_mode="frozen", use_contrastive=True)
    before = objective.target.module.embed.weight.detach().clone()
    projection_before = objective.ema_projection.net[1].weight.detach().clone()

    with torch.no_grad():
        objective.trunk.embed.weight.add_(0.05)
        objective.projection.net[1].weight.add_(0.05)

    momentum = objective.update_ema(step=10, total_steps=100)

    assert momentum == 1.0
    torch.testing.assert_close(before, objective.target.module.embed.weight)
    torch.testing.assert_close(
        projection_before, objective.ema_projection.net[1].weight
    )


def test_invalid_teacher_mode_rejected():
    with pytest.raises(ValueError, match="teacher_mode"):
        make_objective(teacher_mode="online")


def test_stimulus_head_is_off_by_default():
    objective = make_objective()
    assert objective.stimulus is None
    out = objective(make_batch())
    assert out["stimulus_loss"].item() == 0.0
    assert out["weights"]["stimulus"] == 0.0


def test_stimulus_head_scores_only_valid_rows():
    objective = make_objective(
        stimulus_weight=0.5, stimulus_dim=7, stimulus_intermediate_size=8
    )
    assert objective.stimulus is not None

    batch = make_batch(batch=3)
    stimulus = torch.zeros(3, 7)
    stimulus[0] = torch.arange(7, dtype=torch.float32)
    batch.stimulus = stimulus
    # Only the first row carries a real target.
    batch.stimulus_valid = torch.tensor([True, False, False])

    out = objective(batch)
    assert torch.isfinite(out["loss"])
    assert out["weights"]["stimulus"] == pytest.approx(0.5)
    # Cosine loss of an untrained head against a unit-scale target is in [0, 2].
    assert 0.0 <= out["stimulus_loss"].item() <= 2.0

    # Dropping every row must not produce NaN, only a zero contribution.
    batch.stimulus_valid = torch.zeros(3, dtype=torch.bool)
    out = objective(batch)
    assert out["stimulus_loss"].item() == 0.0
    assert torch.isfinite(out["loss"])


def test_stimulus_width_mismatch_is_rejected():
    objective = make_objective(
        stimulus_weight=0.5, stimulus_dim=7, stimulus_intermediate_size=8
    )
    batch = make_batch(batch=2)
    batch.stimulus = torch.zeros(2, 5)
    with pytest.raises(ValueError, match="does not match stimulus_dim"):
        objective(batch)


def test_stimulus_head_has_no_targets_when_batch_has_none():
    objective = make_objective(
        stimulus_weight=0.5, stimulus_dim=7, stimulus_intermediate_size=8
    )
    out = objective(make_batch())
    assert out["stimulus_loss"].item() == 0.0
    assert torch.isfinite(out["loss"])
