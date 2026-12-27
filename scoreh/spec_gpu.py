"""GPU speculative decoding: MTP draft (blk.40 on device) + batched trunk verify.

Mirrors scoreh/spec.py's spec_greedy for the cuda backend: the tuned MTP
mechanics live on DeviceForward (mtp_step / mtp_prefill -- cell i = (trunk
residual R_i, token tok_i) at rope i, (1+w) fusion norms, whole-residual hnorm
RMS), and the trunk verify is forward_multi (bit-exact vs sequential forward).
Greedy invariance holds by construction: every emitted token is a trunk-
confirmed draft or the trunk's own greedy.

State rollback on rejection: the trunk KV needs no copy (attention reads slots
0..t, so resetting t ignores the speculative tail); the GDN/conv recurrent
states are snapshotted around the round and restored on rejection. The MTP
layer's own KV (kv[40]) uses the same window semantics -- rejected cells sit
beyond the next round's read window and are overwritten as the chain rebuilds.
"""
from __future__ import annotations

from typing import Callable

from .cuda import bindings


def gpu_spec_greedy(fwd, ids: list[int], max_new: int, k: int = 3,
                    emit: Callable[[int], None] | None = None,
                    eos_id: int | None = None,
                    stop_check: Callable[[], bool] | None = None,
                    stats: dict | None = None) -> list[int]:
    """Greedy speculative decoding on DeviceForward; same tokens as plain greedy.

    ``fwd`` is a DeviceForward (cuda backend). Serving hooks match spec_greedy:
    ``emit`` streams each token, ``eos_id`` stops before emitting it,
    ``stop_check`` is consulted between tokens. Dense-attention regime only
    (forward_multi raises past idx_top_k); PLE-on is supported (the rejected-
    block rollback snapshots the host n-gram history + the device conv ring).
    ``stats`` (optional dict) receives ``rounds``/``offered``/``accepted`` —
    the draft acceptance rate decides whether spec is worth its verify cost.
    """
    if max_new <= 0:
        return []
    c = fwd.cfg
    HC, HID = c.hc_count, c.hidden
    stride = HC * HID * 4
    if getattr(fwd, "_graph_mode", False):
        raise NotImplementedError(
            "gpu_spec_greedy cannot follow forward_graph in one process (the graph "
            "keeps a device-side position counter); create a fresh DeviceForward")
    fwd.reset()
    out: list[int] = []

    def _halt() -> bool:
        return len(out) >= max_new or (stop_check is not None and stop_check())

    def _emit(tok: int) -> None:
        out.append(tok)
        if emit is not None:
            emit(tok)

    P = len(ids)
    rows = fwd._alloc(P * stride, "mtp residual rows")
    snap_g = snap_c = 0
    try:
        # --- trunk prefill, saving each position's residual for the MTP cells ---
        # argmax_only: the prefill only needs the last position's greedy token;
        # the full 600KB logits read per prompt token was pure overhead.
        lg = None
        for i, tid in enumerate(ids):
            if i < P - 1 and _halt():
                return out
            lg = fwd.forward(tid, argmax_only=True)
            bindings.dev_call("scoreh_kv_append_dev", rows + i * stride,
                              fwd._last_streams, 0, HC * HID)
        hidden = fwd._last_streams           # R_{P-1} (device pointer)
        last = ids[-1]
        pos = P - 1
        # --- MTP KV context: cells 0..P-2 = (R_i, tok_i) at rope i ---
        fwd.mtp_prefill(rows, P - 1, ids[:-1])

        # --- PLE state: the host n-gram history AND the device conv ring/head
        # advance with every consumed token, so the per-round checkpoint below
        # snapshots all of it (a rejected block rewinds it). ---
        ple = getattr(fwd, "ple", None)
        ple_ckpt: list = [None]
        snap_p = 0
        ple_ring_n = 0
        ple_ring = ple_head = 0
        if ple is not None:
            ple_ring, ple_head = fwd._ple_ring()
            state_len = (c.ple_conv_kernel - 1) * c.ple_ngram_size
            ple_ring_n = state_len * c.hc_count * c.hidden * 4
            snap_p = fwd._alloc(ple_ring_n + 8, "ple snap")

        # --- recurrent-state snapshots (trunk KV rolls back via t) ---
        n_gdn = c.gdn_v_heads * c.gdn_state * c.gdn_state
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        n_conv = (c.conv_kernel - 1) * conv_dim
        gdn_ls = sorted(fwd._gdn_states)
        conv_ls = sorted(fwd._conv)
        snap_g = fwd._alloc(max(1, len(gdn_ls)) * n_gdn * 4, "gdn snap")
        snap_c = fwd._alloc(max(1, len(conv_ls)) * n_conv * 4, "conv snap")

        def _ckpt() -> int:
            t0 = fwd.t
            for off, l in enumerate(gdn_ls):
                bindings.dev_call("scoreh_kv_append_dev", snap_g + off * n_gdn * 4,
                                  fwd._gdn_states[l], 0, n_gdn)
            for off, l in enumerate(conv_ls):
                bindings.dev_call("scoreh_kv_append_dev", snap_c + off * n_conv * 4,
                                  fwd._conv[l], 0, n_conv)
            if ple is not None:
                ple_ckpt[0] = (list(ple.emb.hist), ple.emb.t)
                bindings.dev_call("scoreh_kv_append_dev", snap_p, ple_ring,
                                  0, ple_ring_n // 4)
                bindings.dev_call("scoreh_kv_append_dev", snap_p + ple_ring_n,
                                  ple_head, 0, 1)
            return t0

        def _restore(t0: int) -> None:
            fwd.t = t0
            for off, l in enumerate(gdn_ls):
                bindings.dev_call("scoreh_kv_append_dev", fwd._gdn_states[l],
                                  snap_g + off * n_gdn * 4, 0, n_gdn)
            for off, l in enumerate(conv_ls):
                bindings.dev_call("scoreh_kv_append_dev", fwd._conv[l],
                                  snap_c + off * n_conv * 4, 0, n_conv)
            if ple is not None and ple_ckpt[0] is not None:
                hist, t_ple = ple_ckpt[0]
                ple.emb.hist = list(hist)
                ple.emb.t = t_ple
                bindings.dev_call("scoreh_kv_append_dev", ple_ring, snap_p,
                                  0, ple_ring_n // 4)
                bindings.dev_call("scoreh_kv_append_dev", ple_head,
                                  snap_p + ple_ring_n, 0, 1)

        while not _halt():
            t0 = _ckpt()
            # --- draft k tokens; the rope advances with the cell ---
            drafts: list[int] = []
            h, tok, p = hidden, last, pos
            for _ in range(k):
                lg_dev, h = fwd.mtp_step(h, tok, p)
                drafts.append(fwd._argmax_dev(lg_dev))   # 4-byte read, not 600KB
                tok = drafts[-1]
                p += 1
            # --- verify with one batched trunk forward (greedy argmax only) ---
            vlog = fwd.forward_multi(drafts, argmax_only=True)  # vlog[i] = trunk argmax after drafts[i]
            # --- accept the longest prefix matching the trunk's greedy ---
            j = 0
            while j < k:
                cand = lg if j == 0 else vlog[j - 1]
                if drafts[j] != cand:
                    break
                j += 1
            rejected = j < k
            if stats is not None:
                stats["rounds"] = stats.get("rounds", 0) + 1
                stats["offered"] = stats.get("offered", 0) + k
                stats["accepted"] = stats.get("accepted", 0) + j
                by_depth = stats.setdefault("accept_by_depth", {})
                by_depth[j] = by_depth.get(j, 0) + 1
            if rejected:
                cand = lg if j == 0 else vlog[j - 1]
                seq = drafts[:j] + [cand]
            else:
                seq = drafts
            # --- emit the block, halting at EOS / max_new / cancellation ---
            stop = False
            for t_ in seq:
                if _halt() or (eos_id is not None and t_ == eos_id):
                    stop = True
                    break
                _emit(t_)
            if stop:
                break
            # --- advance state for the next round ---
            if rejected:
                _restore(t0)                   # t + gdn/conv/ple back to "consumed through last"
                if j > 0:
                    fwd.forward_multi(drafts[:j], argmax_only=True)
                lg = fwd.forward(seq[-1], argmax_only=True)  # consume the greedy token g
                hidden = fwd._last_streams
                last = seq[-1]
                pos = pos + 1 + j
            else:
                lg = vlog[k - 1]
                hidden = fwd._last_streams
                last = seq[-1]
                pos = pos + k
        return out
    finally:
        for p_ in (rows, snap_g, snap_c, snap_p):
            if p_:
                bindings.vram_free(p_)
                if p_ in fwd._tracked:
                    fwd._tracked.remove(p_)
