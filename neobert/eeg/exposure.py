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
- scalar counters (tokens, samples, padded tokens) are ints.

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


@dataclass
class ExposureTracker:
    """Per-rank exposure fragment, merged at cycle boundaries.

    Usage::

        tracker.observe(window_uids_tensor, subject_ids_tensor, valid_tokens)
        ...
        fragment = tracker.fragment()          # this rank, since last reset
        merged = merge_fragments(prior_state, [fragment])
    """

    window_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(1 << 16, dtype=np.uint32)
    )
    subject_counts: np.ndarray = field(
        default_factory=lambda: np.zeros(1 << 12, dtype=np.uint32)
    )
    valid_tokens: int = 0
    padded_tokens: int = 0
    samples: int = 0
    _window_end: int = field(default=0, init=False)
    _subject_end: int = field(default=0, init=False)

    def observe(
        self,
        window_uids: np.ndarray,
        subject_ids: Optional[np.ndarray],
        valid_tokens: int,
        padded_tokens: int,
    ) -> None:
        uids = np.asarray(window_uids, dtype=np.int64).reshape(-1)
        if uids.size:
            need = int(uids.max()) + 1
            self._window_end = max(self._window_end, need)
            if need > self.window_counts.shape[0]:
                self.window_counts = _grow(self.window_counts, max(need, self.window_counts.shape[0] * 2))
            # bincount with clip: uids are unique per window, so counts can
            # never overflow uint32 within any conceivable campaign.
            np.add.at(self.window_counts, uids, 1)
        if subject_ids is not None:
            sids = np.asarray(subject_ids, dtype=np.int64).reshape(-1)
            sids = sids[sids >= 0]
            if sids.size:
                need = int(sids.max()) + 1
                self._subject_end = max(self._subject_end, need)
                if need > self.subject_counts.shape[0]:
                    self.subject_counts = _grow(self.subject_counts, max(need, self.subject_counts.shape[0] * 2))
                np.add.at(self.subject_counts, sids, 1)
        self.valid_tokens += int(valid_tokens)
        self.padded_tokens += int(padded_tokens)
        self.samples += int(uids.size)

    def fragment(self) -> Dict[str, Any]:
        """The since-last-reset fragment; resets the per-rank accumulators."""
        frag = {
            "window_counts": self.window_counts[:self._window_end].copy(),
            "subject_counts": self.subject_counts[:self._subject_end].copy(),
            "valid_tokens": self.valid_tokens,
            "padded_tokens": self.padded_tokens,
            "samples": self.samples,
        }
        self.window_counts[:self._window_end] = 0
        self.subject_counts[:self._subject_end] = 0
        self._window_end = self._subject_end = 0
        self.valid_tokens = 0
        self.padded_tokens = 0
        self.samples = 0
        return frag


def reduce_fragment(fragment: Dict[str, Any], device: Any) -> None:
    """Sum one delta, not the cumulative record. Gloo/NCCL support signed int64."""
    import torch
    import torch.distributed as dist

    histograms = ("window_counts", "subject_counts")
    scalars = ("valid_tokens", "padded_tokens", "samples")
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
    raw_wc = base.get("window_counts")
    raw_sc = base.get("subject_counts")
    wc = np.zeros(1, dtype=np.uint64) if raw_wc is None else np.asarray(raw_wc, dtype=np.uint64).copy()
    sc = np.zeros(1, dtype=np.uint64) if raw_sc is None else np.asarray(raw_sc, dtype=np.uint64).copy()
    valid = int(base.get("valid_tokens", 0))
    padded = int(base.get("padded_tokens", 0))
    samples = int(base.get("samples", 0))
    wait = float(base.get("data_wait_seconds", 0.0))
    for frag in fragments:
        if frag is None:
            continue
        fw = np.asarray(frag["window_counts"], dtype=np.uint64)
        fs = np.asarray(frag["subject_counts"], dtype=np.uint64)
        if fw.shape[0] > wc.shape[0]:
            wc = _grow(wc, fw.shape[0])
        if fs.shape[0] > sc.shape[0]:
            sc = _grow(sc, fs.shape[0])
        wc[: fw.shape[0]] += fw
        sc[: fs.shape[0]] += fs
        valid += int(frag["valid_tokens"])
        padded += int(frag["padded_tokens"])
        samples += int(frag["samples"])
        wait += float(frag.get("data_wait_seconds", 0.0))
    return {
        **{key: base[key] for key in _PLAN_KEYS if key in base},
        "window_counts": wc,
        "subject_counts": sc,
        "valid_tokens": valid,
        "padded_tokens": padded,
        "samples": samples,
        "data_wait_seconds": wait,
    }


def summarize(exposure: Dict[str, Any]) -> Dict[str, Any]:
    """Scalar summary for logs, ledgers, and stop-condition checks."""
    wc = np.asarray(exposure.get("window_counts", []), dtype=np.uint64)
    sc = np.asarray(exposure.get("subject_counts", []), dtype=np.uint64)
    return {
        "valid_tokens": int(exposure.get("valid_tokens", 0)),
        "padded_tokens": int(exposure.get("padded_tokens", 0)),
        "samples": int(exposure.get("samples", 0)),
        "unique_windows_seen": int(np.count_nonzero(wc)),
        "unique_subjects_seen": int(np.count_nonzero(sc)),
        "max_window_exposure": int(wc.max()) if wc.size else 0,
        "max_subject_exposure": int(sc.max()) if sc.size else 0,
        "data_wait_seconds": float(exposure.get("data_wait_seconds", 0.0)),
    }


def save_sidecar(exposure: Dict[str, Any], path: Path) -> None:
    """Persist the exact histograms next to a checkpoint as .npz."""
    np.savez(
        str(path),
        window_counts=np.asarray(exposure.get("window_counts", []), dtype=np.uint64),
        subject_counts=np.asarray(exposure.get("subject_counts", []), dtype=np.uint64),
        valid_tokens=np.int64(exposure.get("valid_tokens", 0)),
        padded_tokens=np.int64(exposure.get("padded_tokens", 0)),
        samples=np.int64(exposure.get("samples", 0)),
        data_wait_seconds=np.float64(exposure.get("data_wait_seconds", 0.0)),
        **{key: exposure[key] for key in _PLAN_KEYS if key in exposure},
    )


def load_sidecar(path: Path) -> Dict[str, Any]:
    with np.load(str(path)) as data:
        return {
            "window_counts": data["window_counts"],
            "subject_counts": data["subject_counts"],
            "valid_tokens": int(data["valid_tokens"]),
            "padded_tokens": int(data["padded_tokens"]),
            "samples": int(data["samples"]),
            "data_wait_seconds": float(data.get("data_wait_seconds", 0.0)),
            **{key: data[key] for key in _PLAN_KEYS if key in data},
        }
