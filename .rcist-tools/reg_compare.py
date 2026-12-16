"""Strict comparison of continuous vs stop/resume MUSA regression runs."""
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/NeoBERT")
from neobert.eeg.checkpoint import validate


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(path: str):
    out = {}
    for line in open(path):
        line = line.strip()
        match = re.match(r"\[step (\d+)/4\] (.*?) tok/s=", line)
        if match:
            out[int(match.group(1))] = match.group(2)
    return out


def main():
    cont_dir, resumed_dir, cont_log, stop2_log, resume_log = sys.argv[1:6]
    cont_ckpt = (Path(cont_dir) / "latest_checkpoint").resolve(strict=True)
    res_ckpt = (Path(resumed_dir) / "latest_checkpoint").resolve(strict=True)
    validate(cont_ckpt)
    validate(res_ckpt)

    cont_state = json.loads((cont_ckpt / "trainer_state.json").read_text())
    res_state = json.loads((res_ckpt / "trainer_state.json").read_text())
    semantic_fields = [
        "step",
        "micro_step",
        "epoch",
        "epoch_step",
        "mask_ratio",
        "channel_ratio",
        "ema_momentum",
        "config_fingerprint",
        "contract",
    ]
    for field in semantic_fields:
        assert field in cont_state and field in res_state, field
        assert cont_state[field] == res_state[field], (
            f"checkpoint field mismatch: {field}: "
            f"{cont_state[field]!r} != {res_state[field]!r}"
        )
    assert cont_state["step"] == 4 and res_state["step"] == 4

    cont_exp = dict(cont_state["exposure"])
    res_exp = dict(res_state["exposure"])
    cont_wait = float(cont_exp.pop("data_wait_seconds"))
    res_wait = float(res_exp.pop("data_wait_seconds"))
    assert np.isfinite(cont_wait) and cont_wait >= 0.0
    assert np.isfinite(res_wait) and res_wait >= 0.0
    assert cont_exp == res_exp, (
        "exposure state differs outside data_wait_seconds: "
        f"{sorted(k for k in set(cont_exp) | set(res_exp) if cont_exp.get(k) != res_exp.get(k))}"
    )

    with np.load(cont_ckpt / "exposure_state.npz") as c_npz, np.load(
        res_ckpt / "exposure_state.npz"
    ) as r_npz:
        assert set(c_npz.files) == set(r_npz.files)
        for key in c_npz.files:
            if key == "data_wait_seconds":
                assert float(c_npz[key]) >= 0.0
                assert float(r_npz[key]) >= 0.0
                continue
            assert np.array_equal(c_npz[key], r_npz[key]), (
                f"exposure sidecar mismatch: {key}"
            )

    same_files = [
        "scheduler.bin",
        "mask_rng_rank0.pt",
        "mask_rng_rank1.pt",
    ]
    for relative in same_files:
        assert _sha(cont_ckpt / relative) == _sha(res_ckpt / relative), (
            f"checkpoint artifact mismatch: {relative}"
        )

    def _compare_tree(cont, res, path="", max_diff=None):
        if isinstance(cont, dict) and isinstance(res, dict):
            assert set(cont) == set(res), f"dict keys mismatch at {path}"
            for key in cont:
                _compare_tree(
                    cont[key], res[key], f"{path}/{key}", max_diff
                )
        elif isinstance(cont, (list, tuple)) and isinstance(
            res, (list, tuple)
        ):
            assert len(cont) == len(res), f"length mismatch at {path}"
            for index, (a, b) in enumerate(zip(cont, res)):
                _compare_tree(a, b, f"{path}/{index}", max_diff)
        elif torch.is_tensor(cont) and torch.is_tensor(res):
            assert cont.shape == res.shape, f"shape mismatch at {path}"
            if cont.is_floating_point() or res.is_floating_point():
                diff = float(
                    (cont.float() - res.float()).abs().max()
                )
                # Resumed DeepSpeed optimizer state and bf16 model weights
                # may differ at rounding scale; require <= 1e-5 absolute.
                assert np.isfinite(diff) and diff <= 1e-5, (
                    f"tensor mismatch at {path}: max diff {diff}"
                )
                if max_diff is not None:
                    max_diff[0] = max(max_diff[0], diff)
            else:
                assert torch.equal(cont, res), f"tensor mismatch at {path}"
        elif hasattr(cont, "__dict__") and hasattr(res, "__dict__"):
            assert type(cont) is type(res), (
                f"object type mismatch at {path}: "
                f"{type(cont)} != {type(res)}"
            )
            _compare_tree(cont.__dict__, res.__dict__, path, max_diff)
        elif isinstance(cont, float) and isinstance(res, float):
            if math.isnan(cont) or math.isnan(res):
                assert math.isnan(cont) and math.isnan(res), (
                    f"NaN mismatch at {path}: {cont} != {res}"
                )
            elif math.isinf(cont) or math.isinf(res):
                assert cont == res, (
                    f"inf mismatch at {path}: {cont} != {res}"
                )
            else:
                assert abs(cont - res) <= 1e-9, (
                    f"scalar mismatch at {path}: {cont} != {res}"
                )
        else:
            assert cont == res, f"value mismatch at {path}: {cont!r} != {res!r}"

    artifact_diffs = {}
    model_diff = [0.0]
    cont_model = torch.load(
        cont_ckpt / "pytorch_model/mp_rank_00_model_states.pt",
        map_location="cpu",
        weights_only=False,
    )
    res_model = torch.load(
        res_ckpt / "pytorch_model/mp_rank_00_model_states.pt",
        map_location="cpu",
        weights_only=False,
    )
    _compare_tree(cont_model, res_model, "/model", model_diff)
    artifact_diffs["model_states"] = model_diff[0]

    for rank in (0, 1):
        relative = (
            f"pytorch_model/bf16_zero_pp_rank_{rank}_"
            "mp_rank_00_optim_states.pt"
        )
        opt_diff = [0.0]
        cont_opt = torch.load(
            cont_ckpt / relative, map_location="cpu", weights_only=False
        )
        res_opt = torch.load(
            res_ckpt / relative, map_location="cpu", weights_only=False
        )
        _compare_tree(
            cont_opt, res_opt, f"/optim_rank{rank}", opt_diff
        )
        artifact_diffs[f"optim_rank{rank}"] = opt_diff[0]
    opt_diffs = artifact_diffs

    # Sampler stream equivalence: state offsets + identical resumed losses.
    cont_metrics = _metrics(cont_log)
    stop2_metrics = _metrics(stop2_log)
    resume_metrics = _metrics(resume_log)
    for step in (1, 2):
        assert step in cont_metrics and step in stop2_metrics
        assert cont_metrics[step] == stop2_metrics[step], (
            f"pre-checkpoint step {step} metrics differ"
        )
    for step in (3, 4):
        assert step in cont_metrics and step in resume_metrics
        assert cont_metrics[step] == resume_metrics[step], (
            f"resumed step {step} metrics differ"
        )

    print(
        "REGRESSION-COMPARE-OK",
        json.dumps(
            {
                "step": cont_state["step"],
                "epoch": cont_state["epoch"],
                "epoch_step": cont_state["epoch_step"],
                "micro_step": cont_state["micro_step"],
                "ema_momentum": cont_state["ema_momentum"],
                "exposure_wait_seconds": [cont_wait, res_wait],
                "optimizer_max_diffs": opt_diffs,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
