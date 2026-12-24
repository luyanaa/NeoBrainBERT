"""Permanent L1 research milestone exporter (safetensors + metadata + SHA256).

Exports immutable directories under ``<output_dir>/milestones`` (or a configured
``root_dir``) at step 0 (before the first optimizer update), token exposure
milestones (both total ``valid_tokens`` and first-exposure ``fresh_valid_tokens``
can trigger independently and are always recorded), and ``FINAL``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import yaml

from .exposure import save_sidecar, summarize

DEFAULT_TOKEN_MILESTONES: Tuple[int, ...] = (
    0,
    10_000_000,
    30_000_000,
    100_000_000,
    300_000_000,
    500_000_000,
    1_000_000_000,
    2_000_000_000,
    3_000_000_000,
    5_000_000_000,
    8_000_000_000,
    10_000_000_000,
    12_000_000_000,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repo_root: Optional[Path] = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _strip_prefix(name: str) -> str:
    for prefix in ("_orig_mod.", "module."):
        while name.startswith(prefix):
            name = name[len(prefix):]
    return name


def _module_fp32_state(
    module: torch.nn.Module,
    *,
    gathered_params: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Return a clean CPU fp32 state_dict with contiguous tensors."""
    state: Dict[str, torch.Tensor] = {}
    if gathered_params is not None:
        param_list = list(module.named_parameters())
        if len(param_list) != len(gathered_params):
            raise ValueError(
                f"gathered_params length {len(gathered_params)} != "
                f"named_parameters length {len(param_list)}"
            )
        for (name, _), tensor in zip(param_list, gathered_params):
            state[_strip_prefix(name)] = tensor.detach().float().cpu().contiguous()
    else:
        for name, param in module.named_parameters():
            state[_strip_prefix(name)] = param.detach().float().cpu().contiguous()
    for name, buf in module.named_buffers():
        clean = _strip_prefix(name)
        if clean not in state:
            state[clean] = buf.detach().cpu().contiguous()
    return state


def format_milestone_label(
    tokens: int,
    *,
    prefix: str = "T29",
    trigger_kind: str = "total",
) -> str:
    if trigger_kind == "final":
        return f"{prefix}_FINAL"
    tag = prefix if trigger_kind in ("total", "init") else f"{prefix}F"
    val = int(tokens)
    if val > 0 and val < 1_000_000:
        return f"{tag}_{val // 1_000:06d}K"
    millions = val // 1_000_000
    return f"{tag}_{millions:06d}M"


def _read_validation_panel(trainer: Any) -> Dict[str, Any]:
    consumer = getattr(trainer, "stream_consumer", None)
    cache = getattr(consumer, "cache", None) if consumer is not None else None
    if cache is None:
        return {}
    db_path = Path(cache.root_dir) / "cache_state.db"
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            row = conn.execute(
                "SELECT value FROM cache_meta WHERE key='validation_panel'"
            ).fetchone()
        finally:
            conn.close()
        if not row or not row[0]:
            return {}
        return json.loads(row[0])
    except Exception:
        return {}


def _read_dataset_manifest(trainer: Any) -> Dict[str, Any]:
    consumer = getattr(trainer, "stream_consumer", None)
    dataset = (
        consumer.dataset
        if consumer is not None
        else getattr(trainer, "_train_dataset", None)
    )
    meta = getattr(dataset, "meta", None)
    if isinstance(meta, Mapping):
        return dict(meta)
    return {}


def _write_sha256sums(root: Path) -> None:
    lines: List[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        rel = path.relative_to(root).as_posix()
        lines.append(f"{_sha256_file(path)}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_sha256sums(root: Path) -> None:
    sums_path = Path(root) / "SHA256SUMS"
    if not sums_path.is_file():
        raise ValueError(f"missing SHA256SUMS in {root}")
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, _, rel = line.partition("  ")
        target = Path(root) / rel
        if not target.is_file() or _sha256_file(target) != expected:
            raise ValueError(f"SHA-256 mismatch for {rel} in {root}")


class MilestoneExporter:
    """Tracks crossed token milestones and atomically exports L1 bundles."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        prefix: str = "T29",
        thresholds: Sequence[int] = DEFAULT_TOKEN_MILESTONES,
        trigger_on: Sequence[str] = ("total", "fresh"),
        export_step0: bool = True,
        export_final: bool = True,
        full_config: Optional[Mapping[str, Any]] = None,
        state_path: Optional[Path | str] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.prefix = str(prefix)
        self.thresholds = tuple(sorted({int(t) for t in thresholds if int(t) >= 0}))
        self.trigger_on = tuple(str(k).lower() for k in trigger_on)
        self.export_step0 = bool(export_step0)
        self.export_final = bool(export_final)
        self.full_config = dict(full_config or {})
        self.state_path = Path(state_path) if state_path else (self.root_dir / "milestone_state.json")
        self.exported: Dict[str, List[int]] = {
            "total": [],
            "fresh": [],
            "init": [],
            "final": [],
        }
        self._load_state()

    @classmethod
    def from_config(
        cls,
        cfg: Optional[Mapping[str, Any]],
        output_dir: str,
        full_config: Optional[Mapping[str, Any]] = None,
    ) -> Optional["MilestoneExporter"]:
        if not isinstance(cfg, Mapping) or not bool(cfg.get("enabled", False)):
            return None
        root = cfg.get("dir") or os.path.join(output_dir, "milestones")
        return cls(
            root_dir=root,
            prefix=str(cfg.get("prefix", "T29")),
            thresholds=cfg.get("thresholds", DEFAULT_TOKEN_MILESTONES),
            trigger_on=cfg.get("trigger_on", ("total", "fresh")),
            export_step0=bool(cfg.get("export_step0", True)),
            export_final=bool(cfg.get("export_final", True)),
            full_config=full_config,
            state_path=cfg.get("state_path") or os.path.join(output_dir, "milestone_state.json"),
        )

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, Mapping):
            return
        for key in ("total", "fresh", "init", "final"):
            vals = data.get(key)
            if isinstance(vals, list):
                self.exported[key] = sorted({int(v) for v in vals})

    def state_dict(self) -> Dict[str, List[int]]:
        return {k: list(v) for k, v in self.exported.items()}

    def load_state_dict(self, state: Optional[Mapping[str, Any]]) -> None:
        if not isinstance(state, Mapping):
            return
        for key in ("total", "fresh", "init", "final"):
            vals = state.get(key)
            if isinstance(vals, list):
                merged = set(self.exported[key]) | {int(v) for v in vals}
                self.exported[key] = sorted(merged)

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.exported, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def due_milestones(self, total_tokens: int, fresh_tokens: int) -> List[Tuple[str, int]]:
        due: List[Tuple[str, int]] = []
        counts = {"total": int(total_tokens), "fresh": int(fresh_tokens)}
        for kind in self.trigger_on:
            if kind not in counts:
                continue
            current = counts[kind]
            done = set(self.exported[kind])
            for thresh in self.thresholds:
                if thresh <= 0:
                    continue
                if current >= thresh and thresh not in done:
                    due.append((kind, thresh))
        return due

    def _write_bundle(
        self,
        trainer: Any,
        *,
        label: str,
        trigger_kind: str,
        threshold: int,
        valid_tokens: int,
        fresh_valid_tokens: int,
        student_state: Dict[str, torch.Tensor],
        teacher_state: Dict[str, torch.Tensor],
        predictor_state: Dict[str, torch.Tensor],
    ) -> Path:
        from safetensors.torch import save_file

        self.root_dir.mkdir(parents=True, exist_ok=True)
        final_dir = self.root_dir / label
        if final_dir.exists() and (final_dir / "SHA256SUMS").is_file():
            verify_sha256sums(final_dir)
            return final_dir
        stage = Path(tempfile.mkdtemp(dir=self.root_dir, prefix=f".tmp-{label}-"))
        try:
            save_file(student_state, str(stage / "student.safetensors"))
            save_file(teacher_state, str(stage / "teacher_ema.safetensors"))
            save_file(predictor_state, str(stage / "predictor.safetensors"))

            model_cfg = self.full_config.get("model") if isinstance(self.full_config, Mapping) else {}
            if not model_cfg:
                unwrapped = trainer.accelerator.unwrap_model(trainer.objective)
                raw_cfg = getattr(getattr(unwrapped, "trunk", None), "config", None)
                if raw_cfg is not None and hasattr(raw_cfg, "__dict__"):
                    model_cfg = dict(raw_cfg.__dict__)
            (stage / "model_config.yaml").write_text(
                yaml.safe_dump(model_cfg or {}, sort_keys=False), encoding="utf-8"
            )
            (stage / "training_config.yaml").write_text(
                yaml.safe_dump(self.full_config or {}, sort_keys=False), encoding="utf-8"
            )

            exposure = getattr(trainer, "_exposure", {}) or {}
            save_sidecar(exposure, stage / "exposure_state.npz")
            dataset_manifest = _read_dataset_manifest(trainer)
            (stage / "dataset_manifest.json").write_text(
                json.dumps(dataset_manifest, sort_keys=True, indent=2, default=str),
                encoding="utf-8",
            )
            val_panel = _read_validation_panel(trainer)
            (stage / "validation_panel.json").write_text(
                json.dumps(val_panel, sort_keys=True, indent=2, default=str),
                encoding="utf-8",
            )
            consumer = getattr(trainer, "stream_consumer", None)
            metrics = {
                "milestone_label": label,
                "trigger_kind": trigger_kind,
                "threshold_tokens": int(threshold),
                "step": int(trainer.global_step),
                "micro_step": int(trainer.micro_step),
                "epoch": int(trainer.epoch),
                "epoch_step": int(trainer.epoch_step),
                "generation": int(consumer.generation) if consumer is not None else None,
                "valid_tokens": int(valid_tokens),
                "fresh_valid_tokens": int(fresh_valid_tokens),
                "exposure_summary": summarize(exposure),
                "last_diagnostics": dict(getattr(trainer, "last_diagnostics", {})),
                "last_eval_metrics": dict(getattr(trainer, "last_eval_metrics", {})),
                "config_fingerprint": getattr(trainer, "config_fingerprint", None),
                "git_commit": _git_commit(),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            (stage / "metrics.json").write_text(
                json.dumps(metrics, sort_keys=True, indent=2, default=str),
                encoding="utf-8",
            )
            (stage / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")
            _write_sha256sums(stage)
            verify_sha256sums(stage)
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.rename(stage, final_dir)
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
        return final_dir

    def _gather_states(
        self, trainer: Any
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Collect fp32 student, teacher EMA and predictor states across ranks.

        All ranks MUST call this together under DeepSpeed ZeRO-2.
        """
        from accelerate.utils import DistributedType

        unwrapped = trainer.accelerator.unwrap_model(trainer.objective)
        trunk_params = None
        if trainer.accelerator.distributed_type == DistributedType.DEEPSPEED:
            # Before first backward/step DeepSpeed may not have partitioned master
            # fragments yet; fall back cleanly if gather reports unavailable.
            try:
                trunk_params = trainer._deepspeed_fp32_params(unwrapped.trunk)
            except RuntimeError:
                if trainer.global_step > 0:
                    raise
                trunk_params = None
        if trainer.accelerator.is_main_process:
            student_state = _module_fp32_state(unwrapped.trunk, gathered_params=trunk_params)
            teacher_state = _module_fp32_state(unwrapped.target)
            predictor_state = _module_fp32_state(unwrapped.predictors)
            return student_state, teacher_state, predictor_state
        return {}, {}, {}

    def export_one(
        self,
        trainer: Any,
        *,
        trigger_kind: str,
        threshold: int,
        valid_tokens: int,
        fresh_valid_tokens: int,
    ) -> Optional[Path]:
        if trigger_kind == "init":
            label = format_milestone_label(0, prefix=self.prefix, trigger_kind="init")
        elif trigger_kind == "final":
            label = format_milestone_label(valid_tokens, prefix=self.prefix, trigger_kind="final")
        else:
            label = format_milestone_label(threshold, prefix=self.prefix, trigger_kind=trigger_kind)

        student_state, teacher_state, predictor_state = self._gather_states(trainer)
        exported_path: Optional[Path] = None
        if trainer.accelerator.is_main_process:
            exported_path = self._write_bundle(
                trainer,
                label=label,
                trigger_kind=trigger_kind,
                threshold=threshold,
                valid_tokens=valid_tokens,
                fresh_valid_tokens=fresh_valid_tokens,
                student_state=student_state,
                teacher_state=teacher_state,
                predictor_state=predictor_state,
            )
            if getattr(trainer, "verbose", False):
                print(
                    f"[milestone] exported {label} "
                    f"(step={trainer.global_step}, valid_tokens={valid_tokens}, "
                    f"fresh_valid_tokens={fresh_valid_tokens})",
                    flush=True,
                )
        if int(threshold) not in self.exported[trigger_kind]:
            self.exported[trigger_kind].append(int(threshold))
            self.exported[trigger_kind].sort()
        if trainer.accelerator.is_main_process:
            self._save_state()
        if trainer.accelerator.num_processes > 1:
            trainer.accelerator.wait_for_everyone()
        return exported_path

    def maybe_export_step0(self, trainer: Any) -> Optional[Path]:
        if not self.export_step0 or trainer.global_step != 0:
            return None
        if 0 in self.exported["init"]:
            return None
        return self.export_one(
            trainer,
            trigger_kind="init",
            threshold=0,
            valid_tokens=0,
            fresh_valid_tokens=0,
        )

    def maybe_export_due(
        self, trainer: Any, valid_tokens: int, fresh_valid_tokens: int
    ) -> List[Path]:
        due = self.due_milestones(valid_tokens, fresh_valid_tokens)
        if not due:
            return []
        # Gather once for all milestones crossed simultaneously.
        student_state, teacher_state, predictor_state = self._gather_states(trainer)
        paths: List[Path] = []
        if trainer.accelerator.is_main_process:
            for kind, thresh in due:
                label = format_milestone_label(thresh, prefix=self.prefix, trigger_kind=kind)
                p = self._write_bundle(
                    trainer,
                    label=label,
                    trigger_kind=kind,
                    threshold=thresh,
                    valid_tokens=valid_tokens,
                    fresh_valid_tokens=fresh_valid_tokens,
                    student_state=student_state,
                    teacher_state=teacher_state,
                    predictor_state=predictor_state,
                )
                paths.append(p)
                if getattr(trainer, "verbose", False):
                    print(
                        f"[milestone] exported {label} "
                        f"(step={trainer.global_step}, valid_tokens={valid_tokens}, "
                        f"fresh_valid_tokens={fresh_valid_tokens})",
                        flush=True,
                    )
        for kind, thresh in due:
            if thresh not in self.exported[kind]:
                self.exported[kind].append(thresh)
                self.exported[kind].sort()
        if trainer.accelerator.is_main_process:
            self._save_state()
        if trainer.accelerator.num_processes > 1:
            trainer.accelerator.wait_for_everyone()
        return paths

    def maybe_export_final(
        self, trainer: Any, valid_tokens: int, fresh_valid_tokens: int
    ) -> Optional[Path]:
        if not self.export_final:
            return None
        return self.export_one(
            trainer,
            trigger_kind="final",
            threshold=int(trainer.global_step),
            valid_tokens=valid_tokens,
            fresh_valid_tokens=fresh_valid_tokens,
        )
