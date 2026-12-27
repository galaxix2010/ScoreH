"""Sampling: temperature / top-k / top-p / min-p + penalties over fp32 logits.

the reference engine defaults for qwen4exp: temp=1.0, top_k=20, top_p=0.95. temp<=0 is
greedy (argmax) — the verified comparison mode against the engine gold; the
greedy path ignores every penalty and min-p, so it stays bit-identical.

Penalty semantics (sampling path only, applied to raw logits before
temperature): repetition divides/multiplies seen-token logits (the reference engine-style),
frequency subtracts penalty*count, presence subtracts penalty once per seen
token (OpenAI-style). Counts cover prompt + generated tokens.
"""
from __future__ import annotations

import numpy as np


class Sampler:
    def __init__(self, temperature: float = 1.0, top_k: int = 20, top_p: float = 0.95,
                 seed: int | None = None, context_ids: list[int] | None = None,
                 repetition_penalty: float = 1.0, min_p: float = 0.0,
                 frequency_penalty: float = 0.0, presence_penalty: float = 0.0):
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.min_p = float(min_p)
        self.frequency_penalty = float(frequency_penalty)
        self.presence_penalty = float(presence_penalty)
        ctx = [int(t) for t in (context_ids or ())]
        self._seen: set[int] = set(ctx)
        self._counts: dict[int, int] = {}
        for t in ctx:
            self._counts[t] = self._counts.get(t, 0) + 1
        self._rng = np.random.default_rng(seed)

    def note(self, token_id: int) -> None:
        """Record a generated token so penalties can see it."""
        t = int(token_id)
        self._seen.add(t)
        self._counts[t] = self._counts.get(t, 0) + 1

    def __call__(self, logits: np.ndarray) -> int:
        x = np.asarray(logits, dtype=np.float64)
        n = x.size
        # Penalties apply on the greedy path too: returning argmax first made
        # repetition_penalty / frequency_penalty / presence_penalty silent no-ops,
        # so a greedy degeneration loop could not be broken at all (the chat UI is
        # greedy). With the defaults this block changes nothing.
        if self._seen:
            if self.repetition_penalty != 1.0:
                idx = np.fromiter(self._seen, dtype=np.int64, count=len(self._seen))
                idx = idx[(idx >= 0) & (idx < n)]
                if idx.size:
                    pos = x[idx] > 0.0
                    x[idx[pos]] /= self.repetition_penalty
                    x[idx[~pos]] *= self.repetition_penalty
            if self.frequency_penalty or self.presence_penalty:
                idx = np.fromiter(self._counts.keys(), dtype=np.int64,
                                  count=len(self._counts))
                idx = idx[(idx >= 0) & (idx < n)]
                if idx.size:
                    cnt = np.fromiter((self._counts[int(i)] for i in idx),
                                      dtype=np.float64, count=idx.size)
                    if self.frequency_penalty:
                        x[idx] -= self.frequency_penalty * cnt
                    if self.presence_penalty:
                        x[idx] -= self.presence_penalty
        if self.temperature <= 0.0:
            return int(np.argmax(x))          # greedy over the penalised logits
        x = x / self.temperature
        m = float(x.max())
        e = np.exp(x - m)
        if self.top_k > 0:
            k = min(self.top_k, e.size)
            # stable descending order, ties by index (engine convention)
            idx = np.argsort(-e, kind="stable")[:k]
            e = np.zeros_like(e)
            e[idx] = np.exp(x[idx] - m)
        if 0.0 < self.top_p < 1.0:
            order = np.argsort(-e, kind="stable")
            cum = np.cumsum(e[order])
            keep = int(np.searchsorted(cum, self.top_p) + 1)
            cut = order[keep:]
            e[cut] = 0.0
        if self.min_p > 0.0:
            emax = float(e.max())
            if emax > 0.0:
                e[e < self.min_p * emax] = 0.0   # keep p >= min_p * p_top
        s = float(e.sum())
        if not np.isfinite(s) or s <= 0.0:
            return int(np.argmax(logits))
        e /= s
        return int(self._rng.choice(e.size, p=e))