import json
import math
import os
import sys

import torch
import yaml

sys.path.insert(0, "/root/NeoBERT")
import torch_musa  # noqa: F401
from neobert.eeg.musa_deepspeed import setup_musa_deepspeed

setup_musa_deepspeed()

MODE = os.environ.get("MODE", "continuous")
OUT = os.environ.get(
    "OUT_DIR", "/root/NeoBERT/logs/rcist/regression/continuous"
)
TEACHER_PREC = os.environ.get("TEACHER_PREC", "bf16")

cfg = yaml.safe_load(open("/root/NeoBERT/conf/eeg_pretraining.yaml"))
trainer_cfg = cfg["trainer"]
trainer_cfg.update(
    max_steps=4,
    save_steps=int(os.environ.get("SAVE_STEPS", "2")),
    eval_interval=0,
    log_interval=1,
    verbose=True,
    output_dir=OUT,
    compile_rope=True,
    max_checkpoints=1,
)
if os.environ.get("DENSE", "0") == "1":
    cfg["model"]["optimization"] = {
        key: False for key in cfg["model"]["optimization"]
    }
    cfg["trainer"]["optimization"]["batched_ema_gather"] = False
if MODE == "resume":
    trainer_cfg["resume"] = True
cfg["data"]["corpus_dir"] = "data/rcist/static"
cfg["data"]["bucket_batch_sizes"] = {0: 32, 1: 24, 2: 16, 3: 8}
cfg["objective"]["teacher_forward_precision"] = TEACHER_PREC

if MODE == "stop2":
    from neobert.eeg.trainer import EEGTrainer

    _orig_save = EEGTrainer._save_state

    def _hooked_save(self):
        _orig_save(self)
        if self.global_step >= 2:
            if self.accelerator.is_main_process:
                print("STOP-AFTER-CHECKPOINT step", self.global_step, flush=True)
            raise SystemExit(0)

    EEGTrainer._save_state = _hooked_save

from neobert.eeg.pipeline import run_pretraining


def _verify_trainer(trainer):
    acc = trainer.accelerator
    unwrapped = acc.unwrap_model(trainer.objective)
    from deepspeed.utils import safe_get_full_fp32_param
    from neobert.eeg.ema import gather_fp32_master_params

    fast_only = gather_fp32_master_params(
        unwrapped.trunk.parameters(),
        batched=True,
        safe_get_full_fp32_param=None,
    )
    assert fast_only is not None, "batched EMA gather fast path unavailable"
    fast = trainer._deepspeed_fp32_params(unwrapped.trunk)
    assert fast is not None
    official = [
        safe_get_full_fp32_param(p) for p in unwrapped.trunk.parameters()
    ]
    legacy = gather_fp32_master_params(
        unwrapped.trunk.parameters(),
        batched=False,
        safe_get_full_fp32_param=safe_get_full_fp32_param,
    )
    assert legacy is not None
    max_official = max(
        float((a.float() - b.float()).abs().max())
        for a, b in zip(fast, official)
    )
    max_legacy = max(
        float((a.float() - b.float()).abs().max())
        for a, b in zip(fast, legacy)
    )
    max_fast_only = max(
        float((a.float() - b.float()).abs().max())
        for a, b in zip(fast, fast_only)
    )
    param_count = len(list(unwrapped.trunk.parameters()))
    assert len(fast) == param_count == len(official) == len(legacy) == len(fast_only)
    assert math.isfinite(max_official) and max_official <= 1e-6, (
        f"fast gather differs from official safe_get: {max_official}"
    )
    assert math.isfinite(max_legacy) and max_legacy <= 1e-6, (
        f"fast gather differs from legacy fp32 path: {max_legacy}"
    )
    assert math.isfinite(max_fast_only) and max_fast_only <= 1e-6, (
        f"fast-only gather differs from trainer gather: {max_fast_only}"
    )
    prev = [
        p.detach().clone()
        for p in unwrapped.target.module.parameters()
    ]
    masters = [
        v.detach().float()
        for v in trainer._deepspeed_fp32_params(unwrapped.trunk)
    ]
    momentum = trainer._update_ema()
    max_ema = 0.0
    for target, before, source in zip(
        unwrapped.target.module.parameters(), prev, masters
    ):
        expected = before * momentum + source * (1.0 - momentum)
        max_ema = max(
            max_ema, float((target.detach() - expected).abs().max())
        )
    assert math.isfinite(max_ema) and max_ema <= 1e-6, (
        f"EMA recursion mismatch: {max_ema}"
    )
    assert 0.0 <= momentum <= 1.0
    save_steps = int(os.environ.get("SAVE_STEPS", "2"))
    if save_steps > 0:
        state_path = os.path.join(
            OUT, "latest_checkpoint", "trainer_state.json"
        )
        assert os.path.exists(state_path), "missing committed checkpoint"
        state = json.load(open(state_path))
        assert int(state.get("step", -1)) == trainer.global_step, (
            "checkpoint step mismatch"
        )
        assert "exposure" in state and state["exposure"]
    payload = {
        "rank": acc.process_index,
        "nparams": len(fast),
        "max_diff_fast_vs_official": max_official,
        "max_diff_fast_vs_legacy_path": max_legacy,
        "max_diff_fast_only_vs_trainer": max_fast_only,
        "momentum": momentum,
        "max_diff_ema_recursive": max_ema,
        "global_step": trainer.global_step,
    }
    print("GATHER-CHECK", json.dumps(payload), flush=True)
    if acc.process_index == 0:
        print("REMOTE-REGRESSION-OK", flush=True)


if MODE in ("continuous", "resume"):
    from neobert.eeg.trainer import EEGTrainer

    _orig_fit = EEGTrainer.fit

    def _hooked_fit(self, *args, **kwargs):
        _orig_end = self.accelerator.end_training

        def _end():
            if not getattr(self, "_reg_verified", False):
                self._reg_verified = True
                _verify_trainer(self)
            return _orig_end()

        self.accelerator.end_training = _end
        return _orig_fit(self, *args, **kwargs)

    EEGTrainer.fit = _hooked_fit

trainer = run_pretraining(cfg)

if MODE in ("continuous", "resume"):
    state_path = os.path.join(OUT, "latest_checkpoint", "trainer_state.json")
    if trainer.accelerator.is_main_process and os.path.exists(state_path):
        state = json.load(open(state_path))
        print(
            "STATE-CHECK",
            json.dumps(
                {
                    "step": state.get("step"),
                    "epoch": state.get("epoch"),
                    "epoch_step": state.get("epoch_step"),
                    "micro_step": state.get("micro_step"),
                    "ema_momentum": state.get("ema_momentum"),
                }
            ),
            flush=True,
        )
