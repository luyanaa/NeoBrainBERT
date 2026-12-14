"""Exact exposure accounting for streamed pretraining (P0 exposure round).

The training campaign is subject to three stop conditions:

- ``max_valid_tokens``: total valid (non-padding) tokens consumed, summed
  over every rank and every replay — the global compute/data budget.
- ``max_replay_cycles``: a cap on sample RE-exposure.  The canonical
  enforcement lives in the streaming starvation ladder
  (:class:`neobert.eeg.streaming.StreamConsumer`); the tracker mirrors
  ``replay_count`` into the exposure record so the same checkpoint carries
  both the cause and the effect.
- ``max_subject_exposure``: no subject may be exposed more times than this
  cap.  Enforced online: subject exposures are exact per-window counts,
  aggregated per subject at merge time.

Data collection is per-rank and cheap:

- window usage is a dense ``uint32`` histogram indexed by ``window_uid``
  (the allocator hands out uids contiguously from 0, so the array grows to
  the campaign's window count once and stays there);
- subject usage is a dense ``uint32`` histogram indexed by
  ``subject_index`` (same contiguity argument);
- per-persistent-corpus usage is a dense histogram pair indexed by
  ``dataset_index``: draws and valid tokens.  Dataset ids come from the
  corpus identity registry, so they name the same corpus in every
  generation and every snapshot, and the pair can be added across ranks,
  cycles and restarts exactly like the window/subject histograms;
- novelty is labelled at draw time, not planned: a window is *new* when its
  shard's birth generation equals the generation active when it was drawn.
  The subject fraction counts distinct subjects with at least one such
  draw among distinct subjects with known generation labels. These counts
  survive a merge, a DDP reduce and a
  checkpoint round-trip instead of being a per-step average;
- scalar counters (tokens, samples, padded tokens, new tokens, new draws)
  are ints.

At a merge point (cycle end / checkpoint / stop check), all ranks reduce
bounded integer chunks into identical cumulative exposure records.
Histogram merges are exact integer addition —
no sketches, no estimation: exposure accounting is an audit record, and an
approximate audit is no audit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _grow(arr: np.ndarray, size: int) -> np.ndarray:
    if arr.shape[0] >= size:
        return arr
    grown = np.zeros(size, dtype=arr.dtype)
    grown[: arr.shape[0]] = arr
    return grown


_HISTOGRAMS = ("window_counts", "subject_counts", "dataset_counts", "dataset_valid_tokens",
               "labelled_subject_counts", "new_subject_counts")
_SCALARS = ("valid_tokens", "padded_tokens", "samples", "new_tokens", "new_samples",
            "labelled_tokens", "labelled_samples")


@dataclass
class ExposureTracker:
    """Per-rank exposure fragment, merged at cycle boundaries.

    Usage::

        tracker.observe(window_uids, subject_ids, valid_tokens, padded_tokens)
        ...
        fragment = tracker.fragment()          # this rank, since last reset
        merged = merge_fragments(prior_state, [fragment])

    Every per-window quantity is passed as a parallel array, so one draw is
    counted once in every histogram it belongs to; scalars are only used for
    totals that cannot be attributed to a window (loader wait).
    """

    counts: Dict[str, np.ndarray] = field(default_factory=lambda: {
        key: np.empty(0, dtype=np.uint64 if key.startswith("dataset_") else np.uint32)
        for key in _HISTOGRAMS
    })
    ends: Dict[str, int] = field(default_factory=dict)
    valid_tokens: int = 0
    padded_tokens: int = 0
    samples: int = 0
    new_tokens: int = 0
    new_samples: int = 0
    labelled_tokens: int = 0
    labelled_samples: int = 0

    def _add(self, key, ids, values=1):
        if not ids.size:
            return
        end = int(ids.max()) + 1
        self.ends[key] = max(self.ends.get(key, 0), end)
        hist = self.counts[key]
        if end > len(hist):
            hist = self.counts[key] = _grow(hist, max(end, 64, 2 * len(hist)))
        np.add.at(hist, ids, values)

    def observe(
        self,
        window_uids: np.ndarray,
        subject_ids: Optional[np.ndarray],
        valid_tokens: int,
        padded_tokens: int,
        dataset_ids: Optional[np.ndarray] = None,
        *,
        tokens_per_draw: Optional[np.ndarray] = None,
        fresh: Optional[np.ndarray] = None,
    ) -> None:
        uids = np.asarray(window_uids, dtype=np.int64).reshape(-1)
        if tokens_per_draw is not None:
            tokens_per_draw = np.asarray(tokens_per_draw, dtype=np.uint64).reshape(uids.shape)
        if fresh is not None:
            if tokens_per_draw is None:
                raise ValueError("new-data accounting requires valid token counts per draw")
            fresh = np.asarray(fresh, dtype=bool).reshape(uids.shape)
            self.labelled_samples += int(uids.size)
            self.labelled_tokens += int(valid_tokens)
            self.new_samples += int(fresh.sum())
            self.new_tokens += int(tokens_per_draw[fresh].sum())
        self._add("window_counts", uids)
        if subject_ids is not None:
            sids = np.asarray(subject_ids, dtype=np.int64).reshape(uids.shape)
            known = sids >= 0
            subjects = sids[known]
            self._add("subject_counts", subjects)
            if fresh is not None:
                self._add("labelled_subject_counts", subjects)
                self._add("new_subject_counts", sids[known & fresh])
        if dataset_ids is not None:
            dids = np.asarray(dataset_ids, dtype=np.int64).reshape(uids.shape)
            known = dids >= 0
            datasets = dids[known]
            self._add("dataset_counts", datasets)
            if tokens_per_draw is not None:
                self._add("dataset_valid_tokens", datasets, tokens_per_draw[known])
        self.valid_tokens += int(valid_tokens)
        self.padded_tokens += int(padded_tokens)
        self.samples += int(uids.size)

    def fragment(self) -> Dict[str, Any]:
        """The since-last-reset fragment; resets the per-rank accumulators."""
        frag = {}
        for key, hist in self.counts.items():
            used = hist[:self.ends.get(key, 0)]
            frag[key] = used.copy()
            used.fill(0)
        self.ends.clear()
        for key in _SCALARS:
            frag[key] = getattr(self, key)
            setattr(self, key, 0)
        return frag


def reduce_fragment(fragment: Dict[str, Any], device: Any) -> None:
    """Sum one delta, not the cumulative record. Gloo/NCCL support signed int64."""
    import torch
    import torch.distributed as dist

    histograms, scalars = _HISTOGRAMS, _SCALARS
    ends = torch.tensor([len(fragment[k]) for k in histograms], device=device)
    dist.all_reduce(ends, op=dist.ReduceOp.MAX)
    totals = torch.tensor([fragment[k] for k in scalars], device=device, dtype=torch.int64)
    dist.all_reduce(totals)
    fragment.update(zip(scalars, totals.tolist()))
    wait = torch.tensor(fragment["data_wait_seconds"], device=device, dtype=torch.float64)
    dist.all_reduce(wait)
    fragment["data_wait_seconds"] = wait.item()

    lengths = ends.tolist()
    scratch = torch.empty(min(max(lengths), 1 << 20), device=device, dtype=torch.int64)
    for key, length in zip(histograms, lengths):
        local = fragment[key]
        summed = np.empty(length, dtype=np.uint64)
        for start in range(0, length, 1 << 20):
            block = scratch[:length - start]
            values = local[start:start + block.numel()]
            block[:len(values)].copy_(torch.from_numpy(values))
            block[len(values):].zero_()
            dist.all_reduce(block)
            summed[start:start + block.numel()] = block.cpu().numpy()
        fragment[key] = summed


_PLAN_KEYS = ("plan_window_counts", "plan_subject_counts")


def merge_fragments(base: Dict[str, Any], fragments: list) -> Dict[str, Any]:
    """Sum per-rank fragments into the authoritative cumulative record.

    ``base`` is the prior merged state dict (``{}`` on first merge).  The
    result is a plain dict of numpy arrays and ints — serialisable via the
    sidecar .npz written next to every checkpoint.  Counts are uint64
    everywhere: exposure must survive long campaigns exactly.
    """
    parts = [base, *(frag for frag in fragments if frag is not None)]
    merged = {key: base[key] for key in _PLAN_KEYS if key in base}
    for key in _HISTOGRAMS:
        arrays = [part[key] for part in parts if key in part]
        total = np.zeros(max(map(len, arrays), default=0), dtype=np.uint64)
        for arr in arrays:
            total[:len(arr)] += arr
        merged[key] = total
    for key in _SCALARS:
        merged[key] = sum(int(part.get(key, 0)) for part in parts)
    merged["data_wait_seconds"] = sum(float(part.get("data_wait_seconds", 0)) for part in parts)
    return merged


def summarize(exposure: Dict[str, Any]) -> Dict[str, Any]:
    """Campaign ratios over labelled draws only; never invent history for old sidecars."""
    wc = np.asarray(exposure.get("window_counts", []), dtype=np.uint64)
    sc = np.asarray(exposure.get("subject_counts", []), dtype=np.uint64)
    dc = np.asarray(exposure.get("dataset_counts", []), dtype=np.uint64)
    samples = int(exposure.get("samples", 0))
    valid = int(exposure.get("valid_tokens", 0))
    labelled = int(exposure.get("labelled_samples", 0))
    tokens = int(exposure.get("labelled_tokens", 0))
    subjects = int(np.count_nonzero(exposure.get("labelled_subject_counts", [])))
    dt = exposure.get("dataset_valid_tokens", ())
    def fraction(count, total):
        return int(count) / total if total else None
    return {
        "valid_tokens": valid,
        "padded_tokens": int(exposure.get("padded_tokens", 0)),
        "samples": samples,
        "unique_windows_seen": int(np.count_nonzero(wc)),
        "unique_subjects_seen": int(np.count_nonzero(sc)),
        "unique_datasets_seen": int(np.count_nonzero(dc)),
        "max_window_exposure": int(wc.max()) if wc.size else 0,
        "max_subject_exposure": int(sc.max()) if sc.size else 0,
        "max_dataset_exposure": int(dc.max()) if dc.size else 0,
        "labelled_samples": labelled,
        "labelled_tokens": tokens,
        "new_token_fraction": fraction(exposure.get("new_tokens", 0), tokens),
        "new_window_fraction": fraction(exposure.get("new_samples", 0), labelled),
        "new_subject_fraction": fraction(np.count_nonzero(exposure.get("new_subject_counts", [])), subjects),
        "dataset_exposure": {
            str(i): {"samples": int(dc[i]), "valid_tokens": int(dt[i]) if i < len(dt) else None}
            for i in np.flatnonzero(dc)
        },
        "data_wait_seconds": float(exposure.get("data_wait_seconds", 0.0)),
    }


def save_sidecar(exposure: Dict[str, Any], path: Path) -> None:
    """Persist the exact histograms next to a checkpoint as .npz."""
    np.savez(
        str(path),
        **{k: np.asarray(exposure.get(k, ()), dtype=np.uint64) for k in _HISTOGRAMS},
        **{k: np.int64(exposure.get(k, 0)) for k in _SCALARS},
        data_wait_seconds=np.float64(exposure.get("data_wait_seconds", 0.0)),
        **{key: exposure[key] for key in _PLAN_KEYS if key in exposure},
    )


def load_sidecar(path: Path) -> Dict[str, Any]:
    with np.load(str(path)) as data:
        return {
            **{k: data[k] for k in _HISTOGRAMS if k in data},
            **{k: int(data.get(k, 0)) for k in _SCALARS},
            "data_wait_seconds": float(data.get("data_wait_seconds", 0.0)),
            **{key: data[key] for key in _PLAN_KEYS if key in data},
        }
