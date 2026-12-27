"""Greedy speculative decoding: MTP draft + batched trunk verification (Phase C).

The MTP draft head (scoreh/mtp.MtpDraft) proposes the next ``k`` tokens from the
trunk's current hidden state; the trunk verifies them in ONE batched forward
(Qwen4Forward.forward_multi); the longest draft prefix that matches the trunk's
own greedy is accepted, and on the first mismatch the trunk's greedy token is
emitted instead. Every emitted token is therefore either a draft the trunk
confirms or the trunk's own greedy, so the output is IDENTICAL to plain greedy
decoding -- speculation changes only speed, never tokens (verified by
tests/test_spec_greedy.py against Qwen4Forward.generate).

State management: forward_multi mutates the trunk KV / GDN / conv caches and
``t``. On a partial rejection the loop snapshots that state
(_spec_checkpoint), restores it, reprocesses only the accepted prefix, then
consumes the rejected-position greedy, so the trunk always ends an iteration
consistent with "consumed everything through the last emitted token."

Serving hooks (all optional, defaults preserve the pure batch behavior used by
the invariance test): ``emit`` streams each token as it is finalized; ``eos_id``
stops before emitting it (matching the engine's greedy stop); ``stop_check`` is
consulted between tokens for cancellation.

Draft mechanics are tuned empirically (see mtp.py: cell = (R_i, tok_i) at rope
i, (1+w) fusion norms, whole-residual hnorm RMS, prompt KV prefill); on
rejection the MTP KV keeps the ground-truth-input cells and drops the rejected
tail. Correctness (greedy invariance) does not depend on draft quality.
Dense-attention regime only (forward_multi raises past idx_top_k); PLE must be
off (the checkpoint does not snapshot PLE n-gram state).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .mtp import MtpDraft


def spec_greedy(model, mtp: MtpDraft, ids: list[int], max_new: int, k: int = 3,
                emit: Callable[[int], None] | None = None,
                eos_id: int | None = None,
                stop_check: Callable[[], bool] | None = None) -> list[int]:
    """Greedy speculative decoding; returns the same tokens as plain greedy.

    ``model`` is a Qwen4Forward trunk, ``mtp`` its MTP draft head. With the
    default hooks it runs ``max_new`` tokens (no EOS stop), matching
    Qwen4Forward.generate; pass ``eos_id`` / ``emit`` / ``stop_check`` for
    serving (EOS stop, incremental streaming, cancellation).
    """
    if max_new <= 0:
        return []
    model.reset()
    mtp.reset()
    out: list[int] = []

    def _halt() -> bool:
        return len(out) >= max_new or (stop_check is not None and stop_check())

    def _emit(tok: int) -> None:
        out.append(tok)
        if emit is not None:
            emit(tok)

    # Prefill the trunk, saving each position's final residual: the MTP layer's
    # KV-context cells are (R_i, tok_i) at rope i (tuned mechanics, see mtp.py).
    residuals: list[np.ndarray] = []
    for tid in ids[:-1]:                       # prefill: everything but the last prompt token
        if _halt():
            return out
        model.forward(tid)
        residuals.append(model.streams.copy())
    logits = model.forward(ids[-1])            # distribution for the first generated token
    residuals.append(model.streams.copy())
    hidden = model.streams                      # (hc, hidden) after ids[-1]
    last = ids[-1]
    pos = len(ids) - 1                          # cell position of `last`
    mtp.prefill(residuals[:-1], ids[:-1])       # MTP KV context: cells 0..P-2

    l40 = model.cfg.n_layers
    while not _halt():
        ckpt = model._spec_checkpoint()         # trunk + MTP KV at "consumed through last"
        kv40_pre = ckpt["kv"][l40][0].shape[0] if l40 in ckpt["kv"] else 0
        # --- draft k tokens from (hidden, last); rope advances with the cell ---
        drafts: list[int] = []
        h, tok, p = hidden, last, pos
        for _ in range(k):
            lg, h = mtp.step(h, tok, p)
            d = int(np.argmax(lg))
            drafts.append(d)
            tok = d
            p += 1
        kv40_post = model.kv_cache[l40]         # post-draft MTP KV (valid cells inside)
        # --- verify with one batched trunk forward ---
        vlog = model.forward_multi(drafts)      # vlog[i] = trunk distribution after drafts[i]
        # --- accept the longest prefix matching the trunk's greedy ---
        j = 0
        while j < k:
            cand = logits if j == 0 else vlog[j - 1]
            if drafts[j] != int(np.argmax(cand)):
                break
            j += 1
        rejected = j < k
        if rejected:
            cand = logits if j == 0 else vlog[j - 1]
            seq = drafts[:j] + [int(np.argmax(cand))]   # accepted drafts + trunk greedy
        else:
            seq = drafts                                    # all k accepted
        # --- emit the block, halting at EOS / max_new / cancellation ---
        stop = False
        for t in seq:
            if _halt() or (eos_id is not None and t == eos_id):
                stop = True
                break
            _emit(t)
        if stop:
            break
        # --- advance trunk state for the next iteration ---
        if rejected:
            model._spec_restore(ckpt)            # back to "consumed through last"
            # MTP KV: keep the cells whose inputs were ground truth -- the step-0
            # cell (trunk residual + last token) is always valid, and chain cell
            # m stays valid while its input draft was accepted (j of them). Drop
            # the tail built on rejected drafts; the next round rebuilds it.
            K_post, V_post = kv40_post
            n_keep = kv40_pre + 1 + j
            model.kv_cache[l40] = (K_post[:n_keep], V_post[:n_keep])
            if j > 0:
                model.forward_multi(drafts[:j])  # reprocess the accepted prefix
            logits = model.forward(seq[-1])      # consume the greedy token g
            hidden = model.streams
            last = seq[-1]
            pos = pos + 1 + j                    # g sits at that cell position
        else:
            logits = vlog[k - 1]                 # distribution after drafts[k-1]
            hidden = model.streams               # forward_multi left it at drafts[k-1]
            last = seq[-1]
            pos = pos + k                        # last draft sits at that cell position
    return out