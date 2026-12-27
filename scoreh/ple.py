r"""PLE (layer-1 n-gram hash embedding) — numpy reference, decode-oriented.

Authoritative semantics: transformers 5.26.0 ``modeling_qwen4_moe.py``
(Qwen4MoeTextNGramEmbedding + Qwen4MoeTextPLELayer), cross-checked against
the GGUF-stored constants (head vocab sizes reproduce via the n-th-prime-
after-9999999 rule; multipliers/offsets are used exactly as stored — the
converter read them as int64 to avoid float rounding).

One token per ``step()``; persistent state = EOS-aware n-gram token buffer +
dilated depthwise conv state ring. The big IQ4_NL table (shard2,
``per_layer_token_embd.weight``, 160,003,584 rows x 128 dims, 72 B/row) is
gathered lazily row-by-row — never fully dequantized (that would be ~82 GB).
"""
from __future__ import annotations

import numpy as np

from .dequant_ref import dequant_blocks

IQ4_NL_BLOCK_BYTES = 18
IQ4_NL_BLOCK_ELEMS = 32


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid(x)).astype(np.float32)


def group_rms(x: np.ndarray, weight: np.ndarray, group: int, eps: float) -> np.ndarray:
    """RMS-norm within ``group``-sized chunks of the last axis.

    ``weight`` is the stored (1+w) multiplier — the converter adds +1 at
    export (Gemma zero-centred gammas), so it is used as-is, the same
    convention as the attn_q/k norms in model_ref.
    """
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[-1]
    g = x.reshape(-1, n // group, group)
    w = np.asarray(weight, dtype=np.float32).reshape(1, n // group, group)
    rms = np.sqrt((g * g).mean(axis=2, keepdims=True) + eps)
    return (g / rms * w).reshape(x.shape).astype(np.float32)


class PleTable:
    """Lazy IQ4_NL row gather over the PLE n-gram table (shard2)."""

    def __init__(self, weights, name: str = "per_layer_token_embd.weight",
                 row_dim: int = 128):
        if weights._find(name) is None:
            raise KeyError(f"PLE table {name!r} not found (shard2 required)")
        if row_dim % IQ4_NL_BLOCK_ELEMS:
            raise ValueError(f"row_dim {row_dim} not a multiple of {IQ4_NL_BLOCK_ELEMS}")
        self.raw = weights.raw(name)          # memmap uint8 view, block-major
        self.row_dim = int(row_dim)
        self.blocks_per_row = self.row_dim // IQ4_NL_BLOCK_ELEMS

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """Row indices (n,) -> float32 values (n, row_dim)."""
        idx = np.asarray(idx, dtype=np.int64)
        first = idx * self.blocks_per_row                    # (n,)
        need = (first[:, None]
                + np.arange(self.blocks_per_row)[None, :]).ravel()
        uq, _ = np.unique(need, return_inverse=True)
        offs = uq * IQ4_NL_BLOCK_BYTES
        data = np.ascontiguousarray(
            self.raw[offs[:, None] + np.arange(IQ4_NL_BLOCK_BYTES)[None, :]])
        deq = dequant_blocks(data, "IQ4_NL")                 # (n_uq, 32) fp32
        pos = np.searchsorted(uq, first[:, None]
                              + np.arange(self.blocks_per_row)[None, :])
        return deq[pos].reshape(len(idx), self.row_dim)


class PleNgramEmbedding:
    """EOS-aware n-gram hash -> row gather -> (n_heads*row_dim,) embedding."""

    def __init__(self, multipliers, head_offsets, head_vocab_sizes, eos_id,
                 ngram_size: int = 3, heads_per_ngram: int = 8, row_dim: int = 128,
                 table=None):
        self.mult = [int(m) for m in multipliers]
        self.off = [int(o) for o in head_offsets]
        self.voc = [int(v) for v in head_vocab_sizes]
        self.eos = int(eos_id)
        self.ngram = int(ngram_size)
        self.hpn = int(heads_per_ngram)
        self.row_dim = int(row_dim)
        self.n_heads = (self.ngram - 1) * self.hpn
        if len(self.mult) != self.ngram:
            raise ValueError("multipliers count != ngram_size")
        if len(self.off) != self.n_heads or len(self.voc) != self.n_heads:
            raise ValueError("head constants count != (ngram_size-1)*heads_per_ngram")
        self.table = table
        self.reset()

    def reset(self):
        self.hist = [self.eos, self.eos]   # [tok(t-1), tok(t-2)]
        self.t = 0                        # absolute position of the next token

    def shifted_tokens(self, token_id: int) -> list:
        """[shift0=current, shift1, shift2].

        EOS-segment rule (transformers _shift_right_ignore_eos): a shifted
        token is filled with eos whenever the source position is before the
        segment start, i.e. whenever an eos sits in [t-s, t-1] or t-s < 0.
        """
        t1, t2 = self.hist
        s1 = self.eos if (self.t < 1 or t1 == self.eos) else t1
        s2 = self.eos if (self.t < 2 or t1 == self.eos or t2 == self.eos) else t2
        return [int(token_id), s1, s2]

    def row_indices(self, token_id: int) -> np.ndarray:
        sh = self.shifted_tokens(token_id)
        rows = np.empty(self.n_heads, dtype=np.int64)
        hi = 0
        for ngram in range(2, self.ngram + 1):
            mixed = 0
            for pos in range(ngram):
                mixed ^= sh[pos] * self.mult[pos]   # Python int; products < 2^63
            for h in range(self.hpn):
                g = hi + h
                rows[g] = mixed % self.voc[g] + self.off[g]
            hi += self.hpn
        return rows

    def embedding(self, token_id: int) -> np.ndarray:
        rows = self.row_indices(token_id)
        if self.table is None:
            emb = np.zeros(self.n_heads * self.row_dim, dtype=np.float32)
        else:
            emb = self.table.rows(rows).reshape(-1)
        self.hist = [int(token_id), self.hist[0]]
        self.t += 1
        return np.asarray(emb, dtype=np.float32)


class PleLayer:
    """The blk.1 PLE addend: n-gram emb -> per-stream gated value + dilated
    depthwise causal conv (silu). ``step`` returns (hc_count, hidden) to ADD
    to the streams at the layer head (decoder forward: hidden += ple(...),
    before the attn hyper-connection read)."""

    def __init__(self, cfg, w, table=None):
        self.hidden = int(cfg.hidden)
        self.hc = int(cfg.hc_count)
        self.eps = float(cfg.rms_eps)
        self.ngram = int(cfg.ple_ngram_size)
        self.dilation = self.ngram              # conv dilation = ngram_size
        self.kernel = int(cfg.ple_conv_kernel)
        self.state_len = (self.kernel - 1) * self.dilation
        self.emb = PleNgramEmbedding(
            cfg.ple_multipliers, cfg.ple_head_offsets, cfg.ple_head_vocab_sizes,
            cfg.ple_eos_id, self.ngram, int(cfg.ple_heads_per_ngram),
            int(cfg.ple_row_dim), table)
        self.conv_w = np.asarray(w("blk.1.ple_conv1d.weight"), dtype=np.float32)
        self.key_w = np.asarray(w("blk.1.ple_key.weight"), dtype=np.float32)
        self.value_w = np.asarray(w("blk.1.ple_value.weight"), dtype=np.float32)
        self.norm_key = np.asarray(w("blk.1.ple_norm_key.weight"), dtype=np.float32)
        self.norm_query = np.asarray(w("blk.1.ple_norm_query.weight"), dtype=np.float32)
        self.norm_conv = np.asarray(w("blk.1.ple_norm_conv.weight"), dtype=np.float32)
        chan = self.hc * self.hidden
        if self.conv_w.shape != (self.kernel, chan):
            raise ValueError(f"ple_conv1d {self.conv_w.shape} != {(self.kernel, chan)}")
        if self.key_w.shape != (self.emb.n_heads * self.emb.row_dim, chan):
            raise ValueError(f"ple_key {self.key_w.shape} unexpected")
        if self.value_w.shape[0] != self.emb.n_heads * self.emb.row_dim:
            raise ValueError(f"ple_value {self.value_w.shape} unexpected")
        self.conv_state = np.zeros((self.state_len, chan), dtype=np.float32)

    def reset(self):
        self.emb.reset()
        self.conv_state[:] = 0.0

    def post(self, key: np.ndarray, value: np.ndarray, streams_flat: np.ndarray) -> np.ndarray:
        """Per-stream gated value + dilated depthwise conv (silu) -> (hc*hidden,)
        addend; advances the conv state. Shared by ``step`` (numpy projections)
        and the device forward (projections on GPU, identical math here)."""
        kn = group_rms(key, self.norm_key, self.hidden, self.eps).reshape(self.hc, self.hidden)
        qn = group_rms(np.asarray(streams_flat, dtype=np.float32),
                       self.norm_query, self.hidden, self.eps).reshape(self.hc, self.hidden)
        gate = (kn * qn).sum(axis=1) / np.sqrt(np.float32(self.hidden))
        gate = np.sign(gate) * np.sqrt(np.maximum(np.abs(gate), np.float32(1e-6)))
        gv = (_sigmoid(gate)[:, None] * value[None, :]).astype(np.float32)
        gv_flat = gv.reshape(-1)
        gvn = group_rms(gv_flat, self.norm_conv, self.hidden, self.eps)
        seq = np.concatenate([self.conv_state, gvn[None, :]], axis=0)
        acc = np.zeros(self.hc * self.hidden, dtype=np.float32)
        last = len(seq) - 1
        for k in range(self.kernel):
            acc += self.conv_w[k] * seq[last - k * self.dilation]
        self.conv_state = np.ascontiguousarray(seq[-self.state_len:])
        return (gv_flat + _silu(acc)).astype(np.float32)

    def step(self, token_id: int, streams: np.ndarray) -> np.ndarray:
        emb = self.emb.embedding(token_id)                       # (E,)
        key = emb @ self.key_w                                   # (hc*hidden,)
        value = emb @ self.value_w                               # (hidden,)
        return self.post(key, value,
                         np.asarray(streams, dtype=np.float32).reshape(-1)
                         ).reshape(self.hc, self.hidden)