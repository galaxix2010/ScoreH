"""MTP (Multi-Token Prediction) draft model for speculative decoding (Phase C).

The MTP block is ``blk.40`` in the GGUF (``nextn_predict_layers=1``): a full
attention layer — structurally identical, tensor-for-tensor, to the trunk's
full-attention layers — plus the ``nextn.*`` input-fusion and output-head
tensors. It is the DRAFT model in draft-verify speculative decoding: it proposes
the next token(s) from the trunk's last hidden state and the trunk verifies.
Greedy output is identical with or without speculation regardless of draft
quality (verify rejects any draft the trunk would not have produced), so draft
accuracy moves only the acceptance rate / speed, never correctness.

Structure derived from the ``blk.40`` tensor shapes and the MTP checkpoint layout:

  input fusion, per HC stream i:
      e_n   = rms(e) * enorm                 # e = token_embd[token_id]
      h_n   = rms(streams, axis=1) * hnorm   # hnorm (hc*hidden,) -> (hc,hidden)
      fused_i = eh_proj @ [e_n ; h_n[i]]     # eh_proj [in=2*hidden, out=hidden]
             == fc_embedding @ e_n + fc_hidden @ h_n[i]
  block:  reuses Qwen4Forward.gr / attn / moe at layer index ``n_layers`` (blk.40)
  head:   hc_head low-rank mixer (gr.read, no inject) -> shared output.weight

Mechanics tuned empirically against greedy drafts (the reference engine window 2026-12-08;
probe-prompt chain acceptance 2/3 with steps 1-2 exact):
  * cell i = (trunk residual R_i, token tok_i) at rope position i, predicting
    tok_{i+1}; the block's attention ropes q/k at the cell position (``pos``)
    against its own KV (kv_cache[40]), dense over the cells built so far.
  * enorm/hnorm apply as (1 + w) (the reference engine core/mtp.hpp convention); hnorm's RMS
    spans the WHOLE residual (hc*hidden), not per stream.
  * ``prefill`` builds the prompt-context cells 0..P-2 from the trunk's saved
    residuals; a draft chain continues on the block's own residual.
Draft quality moves acceptance / speed, never greedy invariance (verify decides).
"""
from __future__ import annotations

import numpy as np

from .model_ref import rms_norm

# nextn.* tensors that make blk.40 an MTP block rather than a plain trunk layer.
_NEXTN_TENSORS = (
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_up.weight",
)


class MtpDraft:
    """MTP draft head: (trunk hidden streams, token_id) -> next-token logits.

    Reuses the trunk forward's weight access and gr/attn/moe machinery at layer
    index ``cfg.n_layers`` (blk.40). See the module docstring for the decoded
    structure and the reference engine-verification flags.
    """

    def __init__(self, fwd):
        self.f = fwd
        c = fwd.cfg
        self.l = c.n_layers  # blk.40: the trunk occupies layers 0 .. n_layers-1
        b = f"blk.{self.l}."
        for nm in _NEXTN_TENSORS:
            fwd.w(b + nm)  # dequant-validates presence + shape at construction
        self._hc_head = {k: fwd.w(b + "nextn.hc_head_" + k + ".weight")
                         for k in ("norm", "down", "up")}

    def fuse(self, hidden: np.ndarray, token_id: int) -> np.ndarray:
        """[e_n ; h_n] per HC stream through eh_proj -> (hc_count, hidden).

        the reference engine MTP convention (core/mtp.hpp): norms apply as (1 + w); hnorm's
        RMS spans the whole residual (hc*hidden), not per stream.
        """
        f, c = self.f, self.f.cfg
        b = f"blk.{self.l}."
        e = f.w("token_embd.weight")[:, token_id].astype(np.float32)
        e_n = rms_norm(e, -1, c.rms_eps) * (1.0 + f.w(b + "nextn.enorm.weight"))
        h_w = 1.0 + f.w(b + "nextn.hnorm.weight").reshape(-1)
        h_n = rms_norm(hidden.reshape(1, -1), -1, c.rms_eps)[0] * h_w
        h_n = h_n.reshape(c.hc_count, c.hidden)
        eh = f.w(b + "nextn.eh_proj.weight")  # [in=2*hidden, out=hidden]
        x = np.concatenate([np.broadcast_to(e_n, (c.hc_count, c.hidden)), h_n],
                           axis=1)
        return x @ eh

    def block(self, streams: np.ndarray) -> np.ndarray:
        """One MTP transformer block (attention + MoE), reusing trunk machinery."""
        f, c = self.f, self.f.cfg
        hc_a = f.hc(self.l, "attn")
        x1, inj1 = f.gr.read(hc_a, streams, c, c.rms_eps)
        y1 = f.attn(self.l, x1)
        s = f.gr.write(hc_a, streams, y1, c, c.rms_eps, inj1)
        hc_f = f.hc(self.l, "ffn")
        x2, inj2 = f.gr.read(hc_f, s, c, c.rms_eps)
        y2 = f.moe(self.l, x2)
        return f.gr.write(hc_f, s, y2, c, c.rms_eps, inj2)

    def head(self, streams: np.ndarray) -> np.ndarray:
        """hc_head low-rank read -> shared lm_head -> next-token logits."""
        f, c = self.f, self.f.cfg
        x, _ = f.gr.read(self._hc_head, streams, c, c.rms_eps)  # no inject -> None
        return (x @ f.w("output.weight")).astype(np.float32)

    def step(self, hidden: np.ndarray, token_id: int, pos: int = 0):
        """One MTP draft step -> (next-token logits, updated hidden state).

        ``pos`` is the cell position: the block's attention ropes q/k at ``pos``
        (the MTP KV accumulates cells 0, 1, 2, ...); the trunk counter is saved
        and restored around the block. The updated hidden state (the block
        output) feeds the next draft token.
        """
        f = self.f
        saved_t = f.t
        f.t = pos
        try:
            out = self.block(self.fuse(hidden, token_id))
        finally:
            f.t = saved_t
        return self.head(out), out

    def draft_logits(self, hidden: np.ndarray, token_id: int, pos: int = 0) -> np.ndarray:
        """Propose the distribution for the token following ``token_id``."""
        return self.step(hidden, token_id, pos)[0]

    def prefill(self, R_rows: list[np.ndarray], tokens: list[int]) -> None:
        """Build the MTP layer's KV context: cell i = (R_i, tok_i) at rope i.

        R_i is the trunk's final residual after consuming token i. Call once
        after trunk prefill, before drafting; gives the draft attention its
        prompt context (the reference engine: dense over every cell the layer has seen).
        """
        f = self.f
        saved_t = f.t
        try:
            for i, (R, tid) in enumerate(zip(R_rows, tokens)):
                f.t = i
                self.block(self.fuse(R, tid))
        finally:
            f.t = saved_t

    def reset(self) -> None:
        """Drop this block's attention state (the trunk reset clears all layers)."""
        f = self.f
        for d in (f.kv_cache, f.idx_raw_k, f.idx_block_k):
            d.pop(self.l, None)