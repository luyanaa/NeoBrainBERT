"""Deterministic global valid-token scheduling over already capped EEG pools."""
from bisect import bisect_left

import numpy as np


class _Queue:
    """One age stratum in exposure-priority order; cost only the lookahead."""

    def __init__(self, rows, dataset, epoch):
        self.rows = rows
        self.dataset = dataset
        self.epoch = epoch
        self.pos = self.start = 0
        self.prefix = np.zeros(1, dtype=np.int64)

    def __len__(self):
        return len(self.rows) - self.pos

    def tokens(self, count):
        if not count:
            return 0
        if self.pos + count >= self.start + len(self.prefix):
            self.start = self.pos
            stop = self.pos + max(2048, count)
            costs = self.dataset._valid_token_counts(self.rows[self.pos:stop], self.epoch)
            self.prefix = np.empty(len(costs) + 1, dtype=np.int64)
            self.prefix[0] = 0
            np.cumsum(costs, out=self.prefix[1:])
        offset = self.pos - self.start
        return int(self.prefix[offset + count] - self.prefix[offset])

    def take(self, count):
        self.pos += count
        return self.rows[self.pos - count:self.pos]


def _nearest(options, residual):
    """Nearest zero of a monotone token imbalance, preferring more rows on ties."""
    i = bisect_left(options, 0, key=residual)
    if i == len(options) or (i and abs(residual(options[i - 1])) < abs(residual(options[i]))):
        i -= 1
    return options[i]


class _Bucket:
    def __init__(self, pool, fresh, priorities, batch_size, dataset, epoch):
        self.new = _Queue(pool[fresh], dataset, epoch)
        self.old = _Queue(pool[~fresh], dataset, epoch)
        self.batch_size = batch_size
        self.priorities = priorities
        self.step = 0
        self.written = 0

    def candidate(self, debt, fraction, world_size, *, last_old, last_new):
        # Replacing an old row by a fresh one monotonically increases
        # new_tokens - target * total_tokens, even with different QC masks.
        size = min(self.batch_size, (len(self.new) + len(self.old)) // world_size * world_size)
        lo, hi = max(0, size - len(self.old)), min(size, len(self.new))

        def error(new, old):
            return debt + (1 - fraction) * self.new.tokens(new) - fraction * self.old.tokens(old)

        n = _nearest(range(lo, hi + 1), lambda k: error(k, size - k)) if lo != hi else lo
        h = size - n
        # At the last feasible batch of the scarce side, don't pad with
        # surplus from the other. Partial batches must still split evenly.
        if last_old and h == len(self.old) and error(n, h) > 0:
            n = _nearest(range(n % world_size, n + 1, world_size), lambda k: error(k, h))
        elif last_new and n == len(self.new) and error(n, h) < 0:
            h = _nearest(range(h % world_size, h + 1, world_size), lambda k: -error(n, k))
        return error(n, h), n, h

    def emit(self, dest, n, h, rng):
        start = self.written
        end = start + n + h
        dest[start:start + n] = self.new.take(n)
        dest[start + n:end] = self.old.take(h)
        if n and h:
            rng.shuffle(dest[start:end])  # don't assign all fresh rows to rank zero
        self.step += 1
        self.written = end
        return start, end


def plan_token_batches(dataset, pools, meta, order, generation, epoch, fraction,
                       debt, world_size, drop_last, rng):
    """Pay one signed token debt across buckets *before* contiguous rank slicing.

    The original shuffled slots break ties and retain bucket diversity. Never
    duplicate draws to hit a target: once one side runs out, take only batches
    that reduce the residual. If only one side was eligible at entry (e.g. gen
    zero), consume that side normally rather than producing an empty cycle.
    """
    shuffled = meta[order, 0]
    active = {}
    for b, first in zip(*np.unique(meta[:, 0], return_index=True)):
        pool = pools[b]
        fresh = dataset._shard_generation[dataset._shard_slot[pool]] == generation
        active[b] = _Bucket(pool, fresh, np.flatnonzero(shuffled == b),
                            int(meta[first, 2]), dataset, epoch)

    both = any(q.new for q in active.values()) and any(q.old for q in active.values())
    if not both:
        # No token calculation needed. Preserve the original exposure order.
        cursor = {b: int(i) for b, i in zip(*np.unique(meta[:, 0], return_index=True))}
        for i, b in enumerate(shuffled):
            order[i] = cursor[b]
            cursor[b] += 1
        return meta, order

    steps = 0
    while active:
        # At most four buckets. Consider the next shuffled slot for each
        # age, not every bucket (which would favour small batches forever).
        ranked = sorted(active, key=lambda b: active[b].priorities[active[b].step])
        new = [b for b in ranked if active[b].new]
        old = [b for b in ranked if active[b].old]
        one_sided = not new or not old
        choices = []
        for b in ranked:
            if not one_sided and b != new[0] and b != old[0]:
                continue
            q = active[b]
            residual, n, h = q.candidate(
                debt, fraction, world_size,
                last_old=not drop_last and (not old or old == [b]),
                last_new=not drop_last and (not new or new == [b]),
            )
            if n + h:
                choices.append((b, residual, n, h))
        if not choices:
            break
        b, residual, n, h = min(choices, key=lambda option: abs(option[1]))
        if one_sided and abs(residual) >= abs(debt):
            break
        q = active[b]
        start, end = q.emit(pools[b], n, h, rng)
        meta[steps] = b, start, end
        debt = residual
        steps += 1
        if q.step == len(q.priorities):
            del active[b]
    return meta[:steps], np.arange(steps, dtype=np.int64)
