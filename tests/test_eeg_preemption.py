"""Preemption/resume contract tests for the EEG trainer."""

from __future__ import annotations

import json
import os
import socket
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
)
from torch.utils.data import DataLoader, Dataset

import neobert.eeg.checkpoint as checkpoint
from neobert.eeg import (
    EEGMasker,
    EEGModelConfig,
    EEGNeoBERT,
    EEGPretrainObjective,
    MaskSchedule,
)
from neobert.eeg.exposure import load_sidecar
from neobert.eeg.trainer import EEGTrainer

HIDDEN = 16
PATCH = 4
CHANNELS = 4
TIMES = 2


def _make_config():
    return EEGModelConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=32,
        patch_len=PATCH,
    )


def _make_sample(index, *, nonfinite=False):
    generator = torch.Generator().manual_seed(10_000 + index)
    valid = torch.ones(TIMES, CHANNELS, dtype=torch.bool)
    patches = torch.randn(TIMES, CHANNELS, PATCH, generator=generator)
    if nonfinite:
        patches = torch.full_like(patches, float("nan"))
    coords = torch.randn(TIMES, CHANNELS, 4, generator=generator) * 0.05
    return {
        "patches": patches,
        "coords": coords,
        "valid": valid,
        "window_uids": torch.tensor(index, dtype=torch.long),
        "subject_ids": torch.tensor(index % 2, dtype=torch.long),
        "dataset_ids": torch.tensor(0, dtype=torch.long),
    }


def _make_batch(index=0, *, nonfinite=False):
    samples = [
        _make_sample(2 * index, nonfinite=nonfinite),
        _make_sample(2 * index + 1, nonfinite=nonfinite),
    ]
    return {
        key: torch.stack([sample[key] for sample in samples])
        for key in samples[0]
    }


def _make_objective():
    # Defaults intentionally leave every input/target augmentation disabled.
    return EEGPretrainObjective(
        EEGNeoBERT(_make_config()),
        hidden_size=HIDDEN,
        depths=(1, 2, 3),
        patch_len=PATCH,
        predictor_size=8,
    )


def _make_masker():
    return EEGMasker(
        span_choices=(2,),
        span_prob=0.0,
        channel_prob=1.0,
        bilateral_prob=0.0,
        spatial_prob=0.0,
    )


def _make_schedule():
    return MaskSchedule(
        start_ratio=0.5,
        end_ratio=0.5,
        start_channel_ratio=0.5,
        end_channel_ratio=0.5,
    )


def _make_optimizer(objective):
    return torch.optim.AdamW(
        [p for p in objective.parameters() if p.requires_grad], lr=1e-2
    )


def _make_scheduler(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


def _new_accelerator(output_dir, accumulation):
    project = ProjectConfiguration(
        str(output_dir), automatic_checkpoint_naming=True, total_limit=2
    )
    return Accelerator(
        cpu=True,
        gradient_accumulation_steps=accumulation,
        mixed_precision="no",
        project_config=project,
    )


def _build_trainer(
    output_dir,
    *,
    accelerator=None,
    stop_request_path=None,
    max_steps=2,
    gradient_accumulation_steps=2,
    save_steps=0,
    eval_interval=0,
    resume=False,
    seed=1234,
    config_fingerprint="preempt-test",
    milestone_exporter=None,
):
    if accelerator is None:
        accelerator = _new_accelerator(output_dir, gradient_accumulation_steps)
    # Deterministic model initialisation independent of loader construction.
    torch.manual_seed(seed)
    objective = _make_objective()
    optimizer = _make_optimizer(objective)
    scheduler = _make_scheduler(optimizer)
    return EEGTrainer(
        objective,
        _make_masker(),
        _make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(output_dir),
        max_steps=max_steps,
        log_interval=1,
        save_steps=save_steps,
        eval_interval=eval_interval,
        eval_max_batches=1,
        resume=resume,
        seed=seed,
        config_fingerprint=config_fingerprint,
        milestone_exporter=milestone_exporter,
        stop_request_path=stop_request_path,
    )


def _unwrapped(trainer):
    return trainer.accelerator.unwrap_model(trainer.objective)


def _clone_state(module):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def _assert_state_equal(left, right):
    assert left.keys() == right.keys()
    for name in left:
        assert torch.equal(left[name], right[name]), name


def _checkpoint_state(output_dir):
    latest = Path(os.path.realpath(str(Path(output_dir) / "latest_checkpoint")))
    checkpoint.validate(latest)
    state = json.loads(
        (latest / "trainer_state.json").read_text(encoding="utf-8")
    )
    return latest, state


class _RecordingMilestones:
    """Records exporter calls without performing any export."""

    def __init__(self):
        self.exports = []

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        return None

    def due_milestones(self, total_tokens, fresh_tokens):
        self.exports.append("due")
        return []

    def maybe_export_step0(self, trainer):
        self.exports.append("step0")
        return None

    def maybe_export_due(self, trainer, valid_tokens, fresh_valid_tokens):
        self.exports.append("due_export")
        return []

    def maybe_export_final(self, trainer, valid_tokens, fresh_valid_tokens):
        self.exports.append("final")
        return None


class _SampleDataset(Dataset):
    """Two-sample batches built by the real DataLoader default collate.

    ``DataLoader(dataset, batch_size=2)`` gives ``skip_first_batches`` a real
    batch sampler for exact mid-accumulation resume.
    """

    def __init__(
        self,
        num_batches,
        *,
        request_path=None,
        trigger_batch=0,
        nonfinite=False,
    ):
        self.num_batches = int(num_batches)
        self.request_path = None if request_path is None else Path(request_path)
        self.trigger_batch = int(trigger_batch)
        self.nonfinite = bool(nonfinite)
        self.fetched = []

    def __len__(self):
        return 2 * self.num_batches

    def __getitem__(self, sample_index):
        sample_index = int(sample_index)
        self.fetched.append(sample_index)
        batch_index = sample_index // 2
        if (
            self.request_path is not None
            and batch_index == self.trigger_batch
            and sample_index % 2 == 0
        ):
            self.request_path.parent.mkdir(parents=True, exist_ok=True)
            self.request_path.write_text("stop\n", encoding="utf-8")
        return _make_sample(sample_index, nonfinite=self.nonfinite)


def _make_loader(dataset):
    return DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)


class _RequestingIterable:
    """Iterable that materialises the request after fit's initial boundary."""

    def __init__(self, batches, *, request_path=None):
        self.batches = list(batches)
        self.request_path = None if request_path is None else Path(request_path)

    def __iter__(self):
        if self.request_path is not None:
            self.request_path.parent.mkdir(parents=True, exist_ok=True)
            self.request_path.write_text("stop\n", encoding="utf-8")
        yield from self.batches


def test_preemption_mid_accumulation_commits_after_step_and_skips_eval_and_final(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    request = output_dir / "stop_requested.json"
    recorder = _RecordingMilestones()
    trainer = _build_trainer(
        output_dir,
        stop_request_path=str(request),
        max_steps=3,
        gradient_accumulation_steps=2,
        save_steps=0,
        eval_interval=1,
        seed=2024,
        config_fingerprint="fp-preempt",
        milestone_exporter=recorder,
    )
    initial_rng = trainer.generator.get_state().clone()
    eval_calls = []
    trainer.evaluate = lambda *args, **kwargs: eval_calls.append((args, kwargs))

    # The request appears after fit's initial boundary check but while the
    # first microbatch is in flight.  The trainer must finish the two-microbatch
    # accumulation and commit at step 1 / micro 2.
    dataset = _SampleDataset(
        6, request_path=request, trigger_batch=0
    )
    steps = trainer.fit(
        _make_loader(dataset), _make_loader(_SampleDataset(1))
    )

    assert steps == 1
    assert trainer.global_step == 1
    assert trainer.micro_step == 2
    assert trainer.exited_preempted is True
    assert eval_calls == []
    assert "final" not in recorder.exports
    assert "due_export" not in recorder.exports
    assert request.exists()

    ack_path = output_dir / "preempted.json"
    assert ack_path.is_file()
    assert not (output_dir / "preempted.json.tmp").exists()
    ack = json.loads(ack_path.read_text(encoding="utf-8"))
    expected_checkpoint = os.path.realpath(str(output_dir / "latest_checkpoint"))
    assert ack["state"] == "preempted"
    assert ack["step"] == 1
    assert ack["checkpoint"] == expected_checkpoint
    assert ack["config_fingerprint"] == "fp-preempt"

    latest, state = _checkpoint_state(output_dir)
    assert str(latest) == expected_checkpoint
    assert (latest / "COMMITTED").is_file()
    assert state["step"] == 1
    assert state["micro_step"] == 2
    assert state["total_skipped_steps"] == 0
    assert state["fresh_tokens_total"] == 32
    assert state["exposure"]["valid_tokens"] == 32
    assert state["exposure"]["samples"] == 4

    exposure = load_sidecar(latest / "exposure_state.npz")
    assert exposure["valid_tokens"] == 32
    assert exposure["samples"] == 4
    assert exposure["window_counts"].tolist() == [1, 1, 1, 1]
    assert exposure["subject_counts"].tolist() == [2, 2]

    saved_rng = torch.load(
        latest / "mask_rng_rank0.pt", map_location="cpu", weights_only=True
    )
    assert torch.equal(saved_rng, trainer.generator.get_state())
    assert not torch.equal(initial_rng, trainer.generator.get_state())


def test_preexisting_request_stops_before_any_model_update(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    request = output_dir / "stop_requested.json"
    request.write_text("stop\n", encoding="utf-8")
    recorder = _RecordingMilestones()
    trainer = _build_trainer(
        output_dir,
        stop_request_path=str(request),
        max_steps=2,
        gradient_accumulation_steps=2,
        save_steps=0,
        eval_interval=1,
        seed=77,
        config_fingerprint="fp-step0",
        milestone_exporter=recorder,
    )
    initial_model = _clone_state(_unwrapped(trainer))
    initial_rng = trainer.generator.get_state().clone()
    eval_calls = []
    trainer.evaluate = lambda *args, **kwargs: eval_calls.append((args, kwargs))
    dataset = _SampleDataset(4)

    steps = trainer.fit(_make_loader(dataset), _make_loader(_SampleDataset(1)))

    assert steps == 0
    assert trainer.global_step == 0
    assert trainer.micro_step == 0
    assert trainer.exited_preempted is True
    assert dataset.fetched == []
    assert trainer.optimizer.state_dict()["state"] == {}
    assert eval_calls == []
    assert recorder.exports == []
    _assert_state_equal(initial_model, _clone_state(_unwrapped(trainer)))

    ack = json.loads((output_dir / "preempted.json").read_text(encoding="utf-8"))
    assert ack["state"] == "preempted"
    assert ack["step"] == 0
    assert ack["checkpoint"] == os.path.realpath(
        str(output_dir / "latest_checkpoint")
    )
    assert ack["config_fingerprint"] == "fp-step0"

    latest, state = _checkpoint_state(output_dir)
    assert state["step"] == 0
    assert state["micro_step"] == 0
    assert state["exposure"]["valid_tokens"] == 0
    saved_rng = torch.load(
        latest / "mask_rng_rank0.pt", map_location="cpu", weights_only=True
    )
    assert torch.equal(saved_rng, initial_rng)
    assert request.exists()


def test_stray_request_is_ignored_without_stop_request_path(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    stray_request = output_dir / "stop_requested.json"
    stray_request.write_text("stop\n", encoding="utf-8")
    trainer = _build_trainer(
        output_dir,
        stop_request_path=None,
        max_steps=1,
        gradient_accumulation_steps=1,
        save_steps=0,
        seed=88,
        config_fingerprint="fp-off",
    )
    initial_model = _clone_state(_unwrapped(trainer))

    steps = trainer.fit(_make_loader(_SampleDataset(1)))

    assert steps == 1
    assert trainer.global_step == 1
    assert trainer.micro_step == 1
    assert trainer.exited_preempted is False
    assert not (output_dir / "preempted.json").exists()
    assert stray_request.exists()
    final_model = _clone_state(_unwrapped(trainer))
    assert initial_model.keys() == final_model.keys()
    assert any(
        not torch.equal(initial_model[name], final_model[name])
        for name in initial_model
    )


def test_publication_failure_preserves_previous_latest_without_ack(tmp_path, monkeypatch):
    output_dir = tmp_path / "run"
    first = _build_trainer(
        output_dir,
        max_steps=1,
        gradient_accumulation_steps=1,
        save_steps=1,
        seed=99,
        config_fingerprint="fp-fail",
    )
    assert first.fit(_make_loader(_SampleDataset(1))) == 1
    previous_latest = Path(
        os.path.realpath(str(output_dir / "latest_checkpoint"))
    )
    checkpoint.validate(previous_latest)
    previous_state = json.loads(
        (previous_latest / "trainer_state.json").read_text(encoding="utf-8")
    )
    assert previous_state["step"] == 1

    request = output_dir / "stop_requested.json"
    request.write_text("stop\n", encoding="utf-8")
    resumed = _build_trainer(
        output_dir,
        resume=True,
        stop_request_path=str(request),
        max_steps=2,
        gradient_accumulation_steps=1,
        save_steps=0,
        seed=99,
        config_fingerprint="fp-fail",
    )

    def fail_save(*args, **kwargs):
        raise RuntimeError("simulated checkpoint publication failure")

    monkeypatch.setattr(resumed.accelerator, "save_state", fail_save)

    with pytest.raises(RuntimeError, match="simulated checkpoint publication failure"):
        resumed.fit(_make_loader(_SampleDataset(2)))

    assert not (output_dir / "preempted.json").exists()
    assert not (output_dir / "preempted.json.tmp").exists()
    assert resumed.exited_preempted is False
    assert request.exists()
    assert os.path.realpath(str(output_dir / "latest_checkpoint")) == str(
        previous_latest
    )
    checkpoint.validate(previous_latest)
    committed = sorted(
        path
        for path in (output_dir / "checkpoints").glob("checkpoint_*")
        if (path / "COMMITTED").is_file()
    )
    assert committed == [previous_latest]
    state = json.loads(
        (previous_latest / "trainer_state.json").read_text(encoding="utf-8")
    )
    assert state["step"] == 1


def test_skipped_optimizer_boundary_still_preempts_without_spinning(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    request = output_dir / "stop_requested.json"
    recorder = _RecordingMilestones()
    trainer = _build_trainer(
        output_dir,
        stop_request_path=str(request),
        max_steps=2,
        gradient_accumulation_steps=2,
        save_steps=0,
        seed=404,
        config_fingerprint="fp-skip",
        milestone_exporter=recorder,
    )
    initial_model = _clone_state(_unwrapped(trainer))
    initial_rng = trainer.generator.get_state().clone()
    dataset = _SampleDataset(
        4,
        request_path=request,
        trigger_batch=0,
        nonfinite=True,
    )

    steps = trainer.fit(_make_loader(dataset))

    assert steps == 0
    assert trainer.global_step == 0
    assert trainer.micro_step == 2
    assert trainer._total_skipped_steps == 1
    assert trainer.exited_preempted is True
    assert "final" not in recorder.exports
    assert "due_export" not in recorder.exports
    assert trainer.optimizer.state_dict()["state"] == {}
    _assert_state_equal(initial_model, _clone_state(_unwrapped(trainer)))
    assert not torch.equal(initial_rng, trainer.generator.get_state())

    ack = json.loads((output_dir / "preempted.json").read_text(encoding="utf-8"))
    assert ack["state"] == "preempted"
    assert ack["step"] == 0
    assert ack["checkpoint"] == os.path.realpath(
        str(output_dir / "latest_checkpoint")
    )

    latest, state = _checkpoint_state(output_dir)
    assert state["step"] == 0
    assert state["micro_step"] == 2
    assert state["total_skipped_steps"] == 1
    assert state["fresh_tokens_total"] == 32
    assert state["exposure"]["valid_tokens"] == 32
    saved_rng = torch.load(
        latest / "mask_rng_rank0.pt", map_location="cpu", weights_only=True
    )
    assert torch.equal(saved_rng, trainer.generator.get_state())


def test_resume_after_preemption_is_bit_exact_with_uninterrupted_step2(tmp_path):
    baseline_dir = tmp_path / "baseline"
    baseline = _build_trainer(
        baseline_dir,
        max_steps=2,
        gradient_accumulation_steps=2,
        save_steps=0,
        seed=5150,
        config_fingerprint="fp-resume",
    )
    baseline_initial = _clone_state(_unwrapped(baseline))
    baseline_initial_rng = baseline.generator.get_state().clone()
    baseline_steps = baseline.fit(_make_loader(_SampleDataset(8)))

    output_dir = tmp_path / "interrupted"
    output_dir.mkdir()
    request = output_dir / "stop_requested.json"
    first = _build_trainer(
        output_dir,
        stop_request_path=str(request),
        max_steps=2,
        gradient_accumulation_steps=2,
        save_steps=0,
        seed=5150,
        config_fingerprint="fp-resume",
    )
    dataset = _SampleDataset(
        8, request_path=request, trigger_batch=0
    )
    interrupted_steps = first.fit(_make_loader(dataset))

    assert baseline_steps == 2
    assert baseline.global_step == 2
    assert baseline.micro_step == 4
    assert interrupted_steps == 1
    assert first.global_step == 1
    assert first.micro_step == 2
    assert first.exited_preempted is True

    ack_path = output_dir / "preempted.json"
    assert ack_path.is_file()
    ack = json.loads(ack_path.read_text(encoding="utf-8"))
    assert ack["step"] == 1
    assert request.exists()

    # Remove the scheduler request; resume clears the stale acknowledgement.
    request.unlink()
    resumed = _build_trainer(
        output_dir,
        resume=True,
        stop_request_path=str(request),
        max_steps=2,
        gradient_accumulation_steps=2,
        save_steps=0,
        seed=5150,
        config_fingerprint="fp-resume",
    )
    resumed_steps = resumed.fit(_make_loader(_SampleDataset(8)))

    assert resumed_steps == 2
    assert resumed.global_step == 2
    assert resumed.micro_step == 4
    assert resumed.exited_preempted is False
    assert not ack_path.exists()

    baseline_state = _clone_state(_unwrapped(baseline))
    resumed_state = _clone_state(_unwrapped(resumed))
    assert any(name.startswith("target.") for name in baseline_state)
    _assert_state_equal(baseline_state, resumed_state)
    assert any(
        not torch.equal(baseline_initial[name], baseline_state[name])
        for name in baseline_initial
    )
    assert not torch.equal(baseline_initial_rng, baseline.generator.get_state())
    assert torch.equal(
        baseline.generator.get_state(), resumed.generator.get_state()
    )
    assert torch.equal(baseline.last_mask, resumed.last_mask)


def _two_rank_worker(rank, root, port):
    root = Path(root)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    torch.set_num_threads(1)
    output_dir = root / "out"
    project = ProjectConfiguration(
        str(output_dir), automatic_checkpoint_naming=True, total_limit=2
    )
    accelerator = Accelerator(
        cpu=True,
        gradient_accumulation_steps=2,
        mixed_precision="no",
        project_config=project,
        kwargs_handlers=[
            InitProcessGroupKwargs(backend="gloo", timeout=timedelta(seconds=15)),
            DistributedDataParallelKwargs(find_unused_parameters=True),
        ],
    )
    try:
        assert dist.get_backend() == "gloo"
        assert accelerator.num_processes == 2
        visible_request = output_dir / "stop_requested.json"
        # Only rank 0's configured path can ever exist.  Non-main ranks must
        # still stop via the broadcast decision in checkpoint._main.
        local_stop_path = (
            visible_request
            if accelerator.is_main_process
            else root / f"rank{rank}_never_visible.json"
        )
        trainer = _build_trainer(
            output_dir,
            accelerator=accelerator,
            stop_request_path=str(local_stop_path),
            max_steps=2,
            gradient_accumulation_steps=2,
            save_steps=0,
            seed=555,
            config_fingerprint="fp-gloo",
            milestone_exporter=_RecordingMilestones(),
        )
        loader = _RequestingIterable(
            [_make_batch(i) for i in range(8)],
            request_path=visible_request if accelerator.is_main_process else None,
        )
        steps = trainer.fit(loader)
        assert steps == 1, steps
        assert trainer.global_step == 1
        assert trainer.micro_step == 2
        assert trainer.exited_preempted is True
        result = {
            "rank": rank,
            "steps": int(steps),
            "global_step": int(trainer.global_step),
            "micro_step": int(trainer.micro_step),
            "exited_preempted": bool(trainer.exited_preempted),
            "checkpoint": os.path.realpath(
                str(output_dir / "latest_checkpoint")
            ),
        }
        (root / f"rank{rank}.json").write_text(
            json.dumps(result, sort_keys=True), encoding="utf-8"
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="PyTorch built without Gloo")
def test_two_rank_gloo_preemption_uses_main_request_and_commits_rank_rng(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(
        _two_rank_worker, args=(str(tmp_path), port), nprocs=2, join=True
    )

    output_dir = tmp_path / "out"
    ack = json.loads((output_dir / "preempted.json").read_text(encoding="utf-8"))
    assert ack["state"] == "preempted"
    assert ack["step"] == 1
    assert ack["config_fingerprint"] == "fp-gloo"
    latest, state = _checkpoint_state(output_dir)
    assert ack["checkpoint"] == str(latest)
    assert state["step"] == 1
    assert state["micro_step"] == 2
    assert state["contract"]["world_size"] == 2
    assert state["contract"]["accumulation"] == 2
    for rank in (0, 1):
        result = json.loads(
            (tmp_path / f"rank{rank}.json").read_text(encoding="utf-8")
        )
        assert result["steps"] == 1
        assert result["global_step"] == 1
        assert result["micro_step"] == 2
        assert result["exited_preempted"] is True
        assert result["checkpoint"] == str(latest)
        rng_state = torch.load(
            latest / f"mask_rng_rank{rank}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert torch.is_tensor(rng_state)
    assert (output_dir / "stop_requested.json").exists()
