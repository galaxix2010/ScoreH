"""ScoreH CPU reference forward — qwen4exp (Qwen4-35B-A3B / Qwen3.8-Flash-Next family).

numpy, float32, correctness-first. Semantics sources (all local, verified):
- GDN / attention / MoE / norms: transformers 5.15 qwen3_5_moe modeling (the
  qwen4exp converter states it "shares the Qwen3.5 gated delta net"), adjusted
  to the GGUF tensor layout ([in, out] axes, fused-name splits, tiled v heads,
  1+w norm weights, -exp(A_log) ssm_a).
- rope: partial rotary on the first `rope_dim` dims, split-half rotation;
  text-only mrope sections are identical position streams -> plain rope.
- Gated Residual (hyper-connections): formula pluggable via gr_mode; the
  default is the leading candidate pending dump-based identification.

PLE/Engram (layer-1 n-gram hash embeddings) and MTP are NOT implemented; runs
skip PLE (layer-1 input differs from a PLE-on engine — fine for identification
workloads that ablate or match PLE state on both sides).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .gguf import GGUFFile


@dataclass
class Config:
    n_layers: int          # trunk layers (block_count - nextn_predict_layers)
    hidden: int
    vocab: int
    n_head: int
    n_head_kv: int
    head_dim: int
    rope_dim: int
    rope_base: float
    rms_eps: float
    # GDN
    gdn_state: int         # state_size = head_k_dim
    gdn_groups: int        # group_count = num k heads
    gdn_v_heads: int       # time_step_rank = num v heads
    gdn_inner: int         # inner_size = value_dim
    conv_kernel: int
    # QSA indexer
    idx_heads: int
    idx_head_dim: int
    idx_top_k: int
    idx_compress_ratio: int  # block-pooling stride; budget/top_blocks = 2048/512 = 4
    # HC
    hc_count: int
    hc_low_rank: int
    # MoE
    n_experts: int
    n_expert_used: int
    expert_ffn: int
    shared_ffn: int
    # PLE
    ple_layers: list
    recurrent: list        # per trunk layer: True = GDN
    # v-head -> k-head pairing for GGUF-native reads: TILED/modulo (gdn.cu
    # STRATA_GDN_QH default). Verified against engine captures at 0.1% (bf16 noise).
    # The HF/MLX reference uses repeat_interleave (GROUPED), but the GGUF stores
    # V-heads in tiled order; the q4lite slab path's GROUPED macro does not apply.
    gdn_pair_grouped: bool = False
    eos_token_id: int = 248046   # <|im_end|> (generation stop)
    # PLE (layer-1 n-gram hash embedding; empty multipliers = model has none)
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_conv_kernel: int = 4
    ple_row_dim: int = 128
    ple_eos_id: int = 248044
    ple_multipliers: tuple = ()
    ple_head_offsets: tuple = ()
    ple_head_vocab_sizes: tuple = ()

    @staticmethod
    def from_gguf(f: GGUFFile) -> "Config":
        p = "qwen4exp."
        kv = f.kv
        block_count = int(kv(p + "block_count"))
        n_mtp = int(kv(p + "nextn_predict_layers", 0) or 0)
        n_layers = block_count - n_mtp
        tokens = kv("tokenizer.ggml.tokens", [])
        recurrent = [bool(x) for x in kv(p + "attention.recurrent_layers", [])][:n_layers]
        if len(recurrent) < n_layers:
            # Missing KV (e.g. Flash-Next IQ3_S): qwen4exp convention — every
            # full_attn_interval-th layer is full attention, the rest are GDN.
            interval = int(kv(p + "full_attention_interval", 4))
            recurrent = [(l % interval) != (interval - 1) for l in range(n_layers)]
        return Config(
            n_layers=n_layers,
            hidden=int(kv(p + "embedding_length")),
            vocab=len(tokens),
            n_head=int(kv(p + "attention.head_count")),
            n_head_kv=int(kv(p + "attention.head_count_kv")),
            head_dim=int(kv(p + "attention.key_length")),
            rope_dim=int(kv(p + "rope.dimension_count")),
            rope_base=float(kv(p + "rope.freq_base", 1e7)),
            rms_eps=float(kv(p + "attention.layer_norm_rms_epsilon", 1e-6)),
            gdn_state=int(kv(p + "ssm.state_size")),
            gdn_groups=int(kv(p + "ssm.group_count")),
            gdn_v_heads=int(kv(p + "ssm.time_step_rank")),
            gdn_inner=int(kv(p + "ssm.inner_size")),
            conv_kernel=int(kv(p + "ssm.conv_kernel")),
            idx_heads=int(kv(p + "attention.indexer.head_count")),
            idx_head_dim=int(kv(p + "attention.indexer.key_length")),
            idx_top_k=int(kv(p + "attention.indexer.top_k")),
            idx_compress_ratio=int(kv(p + "attention.indexer.compress_ratio", 4)),
            hc_count=int(kv(p + "hyper_connection.count")),
            hc_low_rank=int(kv(p + "hyper_connection.low_rank")),
            n_experts=int(kv(p + "expert_count")),
            n_expert_used=int(kv(p + "expert_used_count")),
            expert_ffn=int(kv(p + "expert_feed_forward_length")),
            shared_ffn=int(kv(p + "expert_shared_feed_forward_length")),
            ple_layers=[int(x) for x in kv(p + "ple.layers", [])],
            recurrent=recurrent,
            eos_token_id=int(kv("tokenizer.ggml.eos_token_id", 248046)),
            ple_ngram_size=int(kv(p + "ple.ngram_size", 3)),
            ple_heads_per_ngram=int(kv(p + "ple.heads_per_ngram", 8)),
            ple_conv_kernel=int(kv(p + "ple.conv_kernel", 4)),
            ple_row_dim=int(kv(p + "embedding_length_per_layer_input", 128)),
            ple_eos_id=int(kv(p + "ple.eos_token_id", 248044)),
            ple_multipliers=tuple(int(x) for x in kv(p + "ple.layer_multipliers", [])),
            ple_head_offsets=tuple(int(x) for x in kv(p + "ple.head_offsets", [])),
            ple_head_vocab_sizes=tuple(int(x) for x in kv(p + "ple.head_vocab_sizes", [])),
        )


def silu(x: np.ndarray) -> np.ndarray:
    # numerically stable: reuse the branch-stable sigmoid. The raw 1/(1+exp(-x))
    # overflows for x << 0 (RuntimeWarning in the PLE smoke); mathematically
    # identical for all finite x, so the gold capture match is untouched.
    return (x * sigmoid(x)).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def softplus(x: np.ndarray) -> np.ndarray:
    return (np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))).astype(np.float32)


def rms_norm(x: np.ndarray, axis: int, eps: float) -> np.ndarray:
    return (x / np.sqrt((x * x).sum(axis=axis, keepdims=True) / x.shape[axis] + eps)).astype(np.float32)


def l2norm(x: np.ndarray, eps: float) -> np.ndarray:
    return (x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)).astype(np.float32)


class GR:
    """Gated Residual (hyper-connection), transcribed from the reference engine engine
    src/kernels/cuda/gr.cu (gr_read/gr_write) and include/reference engine/kernels/gr.hpp
    (which transcribes llama.cpp qwen4exp build_hc_mix/build_hc_combine).

    read:  per-stream RMSNorm (gamma stored as 1+w) -> xn
           lo    = silu((xn_flat @ down) / hc)        [the /hc is INSIDE the silu]
           gate  = sigmoid(lo @ up)                   [hc_dim wide]
           x     = mean over streams of xn * gate     [mean, not sum]
           inject = xn_flat @ inject_w                [hc]  (final mixer: none)
    write: w[c] = 2*sigmoid(inject[c] / hc)           [the /hc is INSIDE the sigmoid]
           R[c] += y * w[c]                           (same y to every stream)
    """

    def read(self, hc: dict, streams: np.ndarray, cfg: Config, eps: float):
        # Norms are used exactly as stored in the GGUF (dense.bin verification:
        # the pack's hc norms are byte-identical to the GGUF Q8_0 values).
        gamma = hc["norm"]
        xn = rms_norm(streams, 1, eps) * gamma.reshape(cfg.hc_count, cfg.hidden)
        flat = xn.reshape(-1)
        lo = silu((flat @ hc["down"]) / np.float32(cfg.hc_count))
        gate = sigmoid(lo @ hc["up"]).reshape(cfg.hc_count, cfg.hidden)
        x = (xn * gate).mean(0)
        inject = flat @ hc["inject"] if "inject" in hc else None
        return x, inject

    def write(self, hc: dict, streams: np.ndarray, y: np.ndarray, cfg: Config,
              eps: float, inject: np.ndarray) -> np.ndarray:
        w = 2.0 * sigmoid(inject / np.float32(cfg.hc_count))
        return streams + w[:, None] * y[None, :]


class Qwen4Forward:
    """Single-sequence CPU reference forward with KV/recurrent caches."""

    def __init__(self, shard1: str, cfg: Optional[Config] = None, weights=None,
                 init_mode: str = "s0", expert_cache_cap: int = 160,
                 shard2: Optional[str] = None, ple: bool = False):
        from .weights import Weights
        self.W = weights or Weights(shard1, shard2)
        self.f = self.W.f1
        self.cfg = cfg or Config.from_gguf(self.f)
        self.gr = GR()
        self.init_mode = init_mode
        c = self.cfg
        # per-token residual streams + persistent caches
        self.t = 0
        self.streams: Optional[np.ndarray] = None
        self.gdn_state: dict[int, np.ndarray] = {}
        self.conv_hist: dict[int, np.ndarray] = {}
        self.kv_cache: dict[int, tuple] = {}
        self.idx_raw_k: dict[int, np.ndarray] = {}
        self.idx_block_k: dict[int, np.ndarray] = {}
        self._expert_cache: dict[tuple, np.ndarray] = {}
        self._expert_order: list[tuple] = []
        self._expert_cap = expert_cache_cap
        self._wcache: dict[str, np.ndarray] = {}
        dim = c.rope_dim
        self._inv_freq = (1.0 / (c.rope_base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))).astype(np.float32)
        self._rope_cache: dict[int, tuple] = {}
        # PLE (layer-1 n-gram hash embedding) — OFF by default: the gold engine
        # captures are PLE-zero, so enabling it must be explicit
        self.ple = None
        if ple:
            if not c.ple_multipliers:
                raise ValueError("ple=True but the GGUF config has no ple.layer_multipliers")
            if self.W.f2 is None:
                raise ValueError("ple=True requires shard2 (the PLE n-gram table)")
            from .ple import PleLayer, PleTable
            self.ple = PleLayer(c, self.w, PleTable(self.W, row_dim=c.ple_row_dim))
        # per-position residual ladder (the engine's --dump-layers oracle): list of
        # (n_layers+1, hc, hidden) snapshots, one per forward() call, in token order.
        # Slot 0 = the streams ENTERING the layers (the embedding broadcast), slot
        # l+1 = the streams after layer l — exactly the engine's slot semantics.
        self.layer_trace: list[np.ndarray] = []
        # routing trace for the engine's --dump-routing comparison: (layer, top-k ids)
        # appended by moe() while record_routing is on (cleared per forward()).
        self.record_routing = False
        self.routing_trace: list[tuple[int, list[int]]] = []

    # ---- weights ----
    def w(self, name: str) -> np.ndarray:
        if name not in self._wcache:
            self._wcache[name] = self.W.tensor(name)
        return self._wcache[name]

    def hc(self, l: int, site: str) -> dict:
        b = f"blk.{l}.hc_{site}_"
        return {k: self.w(b + k + ".weight") for k in ("norm", "down", "up", "inject")}

    def expert(self, l: int, which: str, e: int) -> np.ndarray:
        key = (l, which, e)
        if key in self._expert_cache:
            return self._expert_cache[key]
        from .dequant_ref import dequant_blocks
        t = self.f.tensor(f"blk.{l}.ffn_{which}_exps.weight")
        shape = {"gate": (self.cfg.hidden, self.cfg.expert_ffn),
                 "up": (self.cfg.hidden, self.cfg.expert_ffn),
                 "down": (self.cfg.expert_ffn, self.cfg.hidden)}[which]
        per = shape[0] * shape[1] // t.block_size
        raw = np.ascontiguousarray(
            t.view(self.f.mm).reshape(-1)[e * per * t.type_size:(e + 1) * per * t.type_size].reshape(per, t.type_size))
        m = dequant_blocks(raw, t.type_name).reshape(-1).reshape(shape, order="F").astype(np.float32)
        if len(self._expert_order) >= self._expert_cap:
            self._expert_cache.pop(self._expert_order.pop(0), None)
        self._expert_cache[key] = m
        self._expert_order.append(key)
        return m

    # ---- rope ----
    def _rope(self, pos: int):
        if pos not in self._rope_cache:
            f = pos * self._inv_freq
            cos = np.concatenate([np.cos(f), np.cos(f)]).astype(np.float32)
            sin = np.concatenate([np.sin(f), np.sin(f)]).astype(np.float32)
            self._rope_cache[pos] = (cos, sin)
        return self._rope_cache[pos]

    def _apply_rope(self, x: np.ndarray, pos: int) -> np.ndarray:
        """Partial rotary on the first rope_dim dims, split-half within them."""
        d = self.cfg.rope_dim
        cos, sin = self._rope(pos)
        out = x.copy()
        xr = x[..., :d]
        half = d // 2
        x1, x2 = xr[..., :half], xr[..., half:]
        out[..., :d] = xr * cos[:d] + np.concatenate([-x2, x1], axis=-1) * sin[:d]
        return out

    # ---- GDN ----
    def gdn(self, l: int, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        b = f"blk.{l}."
        qkv_w = self.w(b + "attn_qkv.weight")
        gate_w = self.w(b + "attn_gate.weight")
        conv_w = self.w(b + "ssm_conv1d.weight").T          # [conv_dim, kernel]
        ssm_a = self.w(b + "ssm_a")
        alpha_w = self.w(b + "ssm_alpha.weight")
        beta_w = self.w(b + "ssm_beta.weight")
        dt_bias = self.w(b + "ssm_dt.bias")
        norm_w = self.w(b + "ssm_norm.weight")
        out_w = self.w(b + "ssm_out.weight")

        qkv = (x @ qkv_w).astype(np.float32)                # [q|k|v] along ne1
        k = c.conv_kernel
        hist = self.conv_hist.get(l)
        if hist is None:
            hist = np.zeros((k - 1, qkv.shape[0]), dtype=np.float32)
        ext = np.concatenate([hist, qkv[None, :]], axis=0)  # [k, dim], newest last
        conv_out = silu(np.einsum("jc,cj->c", ext, conv_w))  # causal cross-correlation
        self.conv_hist[l] = ext[-(k - 1):]

        qk = c.gdn_state * c.gdn_groups
        q = l2norm(qkv_conv_split(conv_out, 0, qk, c), c.rms_eps)
        kk = l2norm(qkv_conv_split(conv_out, qk, qk, c), c.rms_eps)
        v = conv_out[2 * qk:].reshape(c.gdn_v_heads, c.gdn_state)
        q = (q * np.float32(1.0 / np.sqrt(c.gdn_state))).astype(np.float32)

        z = (x @ gate_w).astype(np.float32).reshape(c.gdn_v_heads, c.gdn_state)
        beta = sigmoid(x @ beta_w)
        a = (x @ alpha_w).astype(np.float32) + dt_bias
        g = ssm_a * softplus(a)                             # log-decay per v head

        st = self.gdn_state.get(l)
        if st is None:
            st = np.zeros((c.gdn_v_heads, c.gdn_state, c.gdn_state), dtype=np.float32)
        nv, hd = c.gdn_v_heads, c.gdn_state
        # v-head -> k-head pairing. Qwen4 (HF checkpoint order, reference
        # repeat_interleave / gdn_pairing.hpp STRATA_GDN_PAIR_GROUPED): GROUPED.
        # Flash-Next (tiled order): set cfg.gdn_pair_grouped = False.
        kh_map = (np.arange(nv) // (nv // c.gdn_groups)) if c.gdn_pair_grouped else (np.arange(nv) % c.gdn_groups)
        o = np.zeros((nv, hd), dtype=np.float32)
        for p in range(nv):
            kh = kh_map[p]
            st[p] *= np.float32(np.exp(g[p]))
            m = (st[p] * kk[kh][:, None]).sum(0)           # k^T S over the K axis
            delta = (v[p] - m) * beta[p]
            st[p] += np.outer(kk[kh], delta)
            o[p] = (st[p] * q[kh][:, None]).sum(0)         # S^T q
        self.gdn_state[l] = st

        # y = rms_norm(o) * ssm_norm * SIGMOID(z)  (engine gdn_out_norm_kernel — sigmoid, NOT silu)
        y = np.concatenate([rms_norm(o[p], -1, c.rms_eps) * norm_w * sigmoid(z[p]) for p in range(nv)])
        return (y @ out_w).astype(np.float32)

    # ---- full attention (+ QSA hook) ----
    def attn(self, l: int, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        b = f"blk.{l}."
        q_w, k_w, v_w = self.w(b + "attn_q.weight"), self.w(b + "attn_k.weight"), self.w(b + "attn_v.weight")
        o_w = self.w(b + "attn_output.weight")
        qn, kn = self.w(b + "attn_q_norm.weight"), self.w(b + "attn_k_norm.weight")

        qg = (x @ q_w).astype(np.float32).reshape(c.n_head, 2 * c.head_dim)
        q, gate = qg[:, :c.head_dim], qg[:, c.head_dim:]
        # q4_attn_ref.py rms_1pw: Qwen4MoeTextRMSNorm applies (1 + w); the GGUF
        # stores the raw HF weight (attn_gamma_1pw in the engine prepares 1+w).
        q = rms_norm(q, -1, c.rms_eps) * (1.0 + qn)
        kk = rms_norm((x @ k_w).astype(np.float32).reshape(c.n_head_kv, c.head_dim), -1, c.rms_eps) * (1.0 + kn)
        v = (x @ v_w).astype(np.float32).reshape(c.n_head_kv, c.head_dim)
        t = self.t
        q = self._apply_rope(q, t)
        kk = self._apply_rope(kk, t)
        if l not in self.kv_cache:
            # EMPTY cache — a pre-seeded zero row would act as a phantom key/value
            # in every softmax (score 0 -> non-negligible weight) and corrupt output.
            # fp16 storage matches the engine's --kv fp16.
            zshape = (0, c.n_head_kv, c.head_dim)
            self.kv_cache[l] = (np.zeros(zshape, dtype=np.float16), np.zeros(zshape, dtype=np.float16))
        K, V = self.kv_cache[l]
        K = np.concatenate([K, kk[None].astype(np.float16)], axis=0)
        V = np.concatenate([V, v[None].astype(np.float16)], axis=0)
        self.kv_cache[l] = (K, V)

        # ---- QSA indexer + block-sparse selection (nanoattention qwen4.metal) ----
        cr = c.idx_compress_ratio
        idx_heads, idx_dim = c.idx_heads, c.idx_head_dim
        iq_w, ik_w = self.w(b + "indexer.q_proj.weight"), self.w(b + "indexer.k_proj.weight")
        iqn, ikn = self.w(b + "indexer.q_norm.weight"), self.w(b + "indexer.k_norm.weight")
        # idx_q: RMSNorm*(1+w) then partial-RoPE at t. idx_k: stored RAW (no norm).
        # (1+w) for the indexer norms mirrors the main attn_q/k_norm convention;
        # pending engine-capture confirmation (see analysis/05 QSA notes).
        idx_q = rms_norm((x @ iq_w).astype(np.float32).reshape(idx_heads, idx_dim), -1, c.rms_eps) * (1.0 + iqn)
        idx_q = self._apply_rope(idx_q, t)
        idx_k = (x @ ik_w).astype(np.float32).reshape(-1, idx_dim)
        prev = self.idx_raw_k.get(l)
        self.idx_raw_k[l] = idx_k if prev is None else np.concatenate([prev, idx_k], 0)
        # pool every completed block of cr raw keys: mean -> RMSNorm*(1+w) -> RoPE(block start)
        n_complete = self.idx_raw_k[l].shape[0] // cr
        blk_k = self.idx_block_k.get(l)
        if blk_k is None:
            blk_k = np.zeros((0, idx_dim), np.float32)
        for blk in range(blk_k.shape[0], n_complete):
            pooled = self.idx_raw_k[l][blk * cr:(blk + 1) * cr].mean(0)
            pooled = rms_norm(pooled[None], -1, c.rms_eps)[0] * (1.0 + ikn)
            pooled = self._apply_rope(pooled[None], blk * cr)[0]
            blk_k = np.concatenate([blk_k, pooled[None]], 0)
        self.idx_block_k[l] = blk_k

        T = K.shape[0]
        n_rep = c.n_head // c.n_head_kv
        if T <= c.idx_top_k:
            # dense path: selection is trivially all keys — bit-matches the engine
            K_rep = np.repeat(K, n_rep, axis=1).astype(np.float32)
            V_rep = np.repeat(V, n_rep, axis=1).astype(np.float32)
            scores = np.einsum("hd,nhd->hn", q, K_rep) / np.sqrt(np.float32(c.head_dim))
            scores -= scores.max(axis=-1, keepdims=True)
            w = np.exp(scores)
            w /= w.sum(axis=-1, keepdims=True)
            out = np.einsum("hn,nhd->hd", w, V_rep).reshape(-1) * sigmoid(gate.flatten())
            return (out @ o_w).astype(np.float32)

        # sparse path: attend the indexer's top blocks + the partial tail block
        Kf = K.astype(np.float32)
        Vf = V.astype(np.float32)
        scale = np.float32(1.0 / np.sqrt(c.head_dim))
        iscale = np.float32(1.0 / np.sqrt(idx_dim))
        n_sel = min(c.idx_top_k // cr, n_complete)
        tail = np.arange(n_complete * cr, T)
        out = np.zeros(c.n_head * c.head_dim, dtype=np.float32)
        for h in range(c.n_head):
            kvh = h // n_rep
            # score[b] = rsqrt(idx_dim) * sum_ih max(idx_q[ih] . block_key[b], 0)
            s = np.zeros(n_complete, dtype=np.float32)
            for ih in range(idx_heads):
                s += np.maximum(blk_k @ idx_q[ih], 0.0)
            s *= iscale
            sel = np.arange(n_complete) if n_sel >= n_complete else np.argpartition(-s, n_sel - 1)[:n_sel]
            tok = np.concatenate([(sel[:, None] * cr + np.arange(cr)).reshape(-1), tail])
            sc = Kf[tok, kvh] @ (q[h] * scale)
            sc -= sc.max()
            e = np.exp(sc)
            e /= e.sum()
            out[h * c.head_dim:(h + 1) * c.head_dim] = (e[:, None] * Vf[tok, kvh]).sum(0)
        out = out * sigmoid(gate.flatten())
        return (out @ o_w).astype(np.float32)

    # ---- MoE ----
    def moe(self, l: int, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        b = f"blk.{l}."
        logits = (x @ self.w(b + "ffn_gate_inp.weight")).astype(np.float32)
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        # engine moe_route: softmax over ALL experts -> stable descending argsort
        # (ties by index) -> gather top-k -> renormalize
        top = np.argsort(-probs, kind="stable")[:c.n_expert_used]
        if self.record_routing:
            self.routing_trace.append((l, [int(x) for x in top]))
        wts = probs[top]
        wts = wts / wts.sum()
        y = np.zeros(c.hidden, dtype=np.float32)
        for wi, ei in zip(wts, top):
            wg, wu, wd = self.expert(l, "gate", int(ei)), self.expert(l, "up", int(ei)), self.expert(l, "down", int(ei))
            h = silu(x @ wg) * (x @ wu)
            y += wi * (h @ wd)
        shared = silu(x @ self.w(b + "ffn_gate_shexp.weight")) * (x @ self.w(b + "ffn_up_shexp.weight"))
        y += sigmoid(x @ self.w(b + "ffn_gate_inp_shexp.weight")) * (shared @ self.w(b + "ffn_down_shexp.weight"))
        return y.astype(np.float32)

    # ---- layer + step ----
    def layer(self, l: int, streams: np.ndarray, token_id: Optional[int] = None) -> np.ndarray:
        c = self.cfg
        if self.ple is not None and l in c.ple_layers and token_id is not None:
            # PLE addend lands at the layer head, before the attn HC read
            streams = streams + self.ple.step(token_id, streams)
        eps = c.rms_eps
        mixer = self.gdn if c.recurrent[l] else self.attn
        hc_a = self.hc(l, "attn")
        x1, inj1 = self.gr.read(hc_a, streams, c, eps)
        y1 = mixer(l, x1)
        s = self.gr.write(hc_a, streams, y1, c, eps, inj1)
        hc_f = self.hc(l, "ffn")
        x2, inj2 = self.gr.read(hc_f, s, c, eps)
        y2 = self.moe(l, x2)
        return self.gr.write(hc_f, s, y2, c, eps, inj2)

    def head_logits(self, streams: np.ndarray) -> np.ndarray:
        c = self.cfg
        # final HC mixer (output_hc_*): same gated-mean read, no inject/write-back
        hc_out = {k: self.w(f"output_hc_{k}.weight") for k in ("norm", "down", "up")}
        x, _ = self.gr.read(hc_out, streams, c, c.rms_eps)
        return (x @ self.w("output.weight")).astype(np.float32)

    def reset(self) -> None:
        """Clear all per-sequence state (streams, GDN/conv history, KV cache)."""
        self.t = 0
        self.streams = None
        self.gdn_state.clear()
        self.conv_hist.clear()
        self.kv_cache.clear()
        self.idx_raw_k.clear()
        self.idx_block_k.clear()
        self.layer_trace.clear()
        self.routing_trace.clear()
        if self.ple is not None:
            self.ple.reset()

    def _spec_checkpoint(self) -> dict:
        """Snapshot KV / GDN / conv / t for speculative-decode rollback.

        forward_multi mutates these; on draft rejection the spec loop restores
        this snapshot and reprocesses only the accepted prefix. The QSA indexer
        cache is deliberately not snapshotted: forward_multi is dense-regime
        only and never touches it.
        """
        return {
            "t": self.t,
            "kv": {l: (K.copy(), V.copy()) for l, (K, V) in self.kv_cache.items()},
            "gdn": {l: s.copy() for l, s in self.gdn_state.items()},
            "conv": {l: h.copy() for l, h in self.conv_hist.items()},
        }

    def _spec_restore(self, ckpt: dict) -> None:
        """Restore state snapshotted by _spec_checkpoint."""
        self.t = ckpt["t"]
        self.kv_cache = {l: (K.copy(), V.copy()) for l, (K, V) in ckpt["kv"].items()}
        self.gdn_state = {l: s.copy() for l, s in ckpt["gdn"].items()}
        self.conv_hist = {l: h.copy() for l, h in ckpt["conv"].items()}

    def forward(self, token_id: int) -> np.ndarray:
        """Process one token end-to-end; return the final logits (no argmax).

        Streams are per-token (reset to the init pattern each call); GDN state,
        conv history and the KV cache persist across calls.
        """
        c = self.cfg
        emb = self.w("token_embd.weight")[:, token_id].astype(np.float32)
        if self.init_mode == "s0":
            self.streams = np.zeros((c.hc_count, c.hidden), dtype=np.float32)
            self.streams[0] = emb
        else:
            self.streams = np.repeat(emb[None], c.hc_count, axis=0)
        ladder = [self.streams.copy()]          # slot 0: the residual ENTERING layer 0
        if self.record_routing:
            self.routing_trace.clear()
        for l in range(c.n_layers):
            self.streams = self.layer(l, self.streams, token_id)
            ladder.append(self.streams.copy())  # slot l+1: after layer l (engine semantics)
        self.layer_trace.append(np.stack(ladder).astype(np.float32))
        logits = self.head_logits(self.streams)
        self.t += 1
        return logits

    # ---- batched multi-token forward (speculative verification / chunked prefill) ----
    def attn_batch(self, l: int, X: np.ndarray, t0: int) -> np.ndarray:
        """Batched DENSE causal attention for k tokens at positions t0..t0+k-1.

        X: (k, hidden) -> (k, hidden). Appends k keys/values to the layer cache
        and attends causally (query at position t0+i sees keys 0..t0+i). Dense
        regime only (total cached length must stay <= idx_top_k); the QSA sparse
        path and its indexer-cache maintenance are deliberately not part of this
        fast path -- long-context batched attention is a follow-up. RoPE is
        applied per token at its own position, matching single-token attn().
        """
        c = self.cfg
        b = f"blk.{l}."
        k = X.shape[0]
        q_w, k_w, v_w = self.w(b + "attn_q.weight"), self.w(b + "attn_k.weight"), self.w(b + "attn_v.weight")
        o_w = self.w(b + "attn_output.weight")
        qn, kn = self.w(b + "attn_q_norm.weight"), self.w(b + "attn_k_norm.weight")
        qg = (X @ q_w).astype(np.float32).reshape(k, c.n_head, 2 * c.head_dim)
        q, gate = qg[:, :, :c.head_dim], qg[:, :, c.head_dim:]
        q = rms_norm(q, -1, c.rms_eps) * (1.0 + qn)
        kk = rms_norm((X @ k_w).astype(np.float32).reshape(k, c.n_head_kv, c.head_dim),
                      -1, c.rms_eps) * (1.0 + kn)
        v = (X @ v_w).astype(np.float32).reshape(k, c.n_head_kv, c.head_dim)
        for i in range(k):
            q[i] = self._apply_rope(q[i], t0 + i)
            kk[i] = self._apply_rope(kk[i], t0 + i)
        if l not in self.kv_cache:
            z = (0, c.n_head_kv, c.head_dim)
            self.kv_cache[l] = (np.zeros(z, dtype=np.float16), np.zeros(z, dtype=np.float16))
        K, V = self.kv_cache[l]
        K = np.concatenate([K, kk.astype(np.float16)], axis=0)
        V = np.concatenate([V, v.astype(np.float16)], axis=0)
        self.kv_cache[l] = (K, V)
        T = K.shape[0]
        if T > c.idx_top_k:
            raise NotImplementedError(
                f"forward_multi batched attention covers the dense regime "
                f"(T<=idx_top_k={c.idx_top_k}); got T={T}. Long-context/sparse "
                f"batched attention is a follow-up; use sequential forward().")
        n_rep = c.n_head // c.n_head_kv
        K_rep = np.repeat(K, n_rep, axis=1).astype(np.float32)   # (T, n_head, head_dim)
        V_rep = np.repeat(V, n_rep, axis=1).astype(np.float32)
        scores = np.einsum("ihr,nhr->ihn", q, K_rep) / np.sqrt(np.float32(c.head_dim))
        # causal mask: query i (position t0+i) may attend key n (position n) iff n <= t0+i
        future = np.arange(T)[None, :] > (t0 + np.arange(k))[:, None]   # (k, T) blocked
        scores = np.where(future[:, None, :], -np.inf, scores)          # (k, 1, T) over heads
        scores -= scores.max(axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= w.sum(axis=-1, keepdims=True)
        out = np.einsum("ihn,nhr->ihr", w, V_rep).reshape(k, -1) * sigmoid(gate.reshape(k, -1))
        return (out @ o_w).astype(np.float32)

    def _layer_multi(self, l: int, streams: np.ndarray, token_ids: list[int], t0: int) -> np.ndarray:
        """One layer over k tokens. streams: (k, hc_count, hidden) -> same shape.

        HC read/write, GDN and MoE run per token (GDN state is a recurrence; HC
        and the router are per-token); only full attention is batched (attn_batch).
        """
        c = self.cfg
        k = streams.shape[0]
        eps = c.rms_eps
        if self.ple is not None and l in c.ple_layers:
            for i in range(k):   # PLE n-gram state advances per token, in order
                streams[i] = streams[i] + self.ple.step(token_ids[i], streams[i])
        hc_a = self.hc(l, "attn")
        reads = [self.gr.read(hc_a, streams[i], c, eps) for i in range(k)]
        X = np.stack([r[0] for r in reads])                        # (k, hidden)
        if c.recurrent[l]:
            Y = np.stack([self.gdn(l, X[i]) for i in range(k)])    # sequential state
        else:
            Y = self.attn_batch(l, X, t0)
        for i in range(k):
            streams[i] = self.gr.write(hc_a, streams[i], Y[i], c, eps, reads[i][1])
        hc_f = self.hc(l, "ffn")
        reads_f = [self.gr.read(hc_f, streams[i], c, eps) for i in range(k)]
        X2 = np.stack([r[0] for r in reads_f])
        Y2 = np.stack([self.moe(l, X2[i]) for i in range(k)])
        for i in range(k):
            streams[i] = self.gr.write(hc_f, streams[i], Y2[i], c, eps, reads_f[i][1])
        return streams

    def forward_multi(self, token_ids: list[int]) -> list[np.ndarray]:
        """Batched multi-token forward; returns next-position logits per token.

        Processes ``token_ids`` continuing from the current state and leaves the
        KV / GDN / recurrent caches and ``t`` exactly as if the tokens were fed
        one at a time through ``forward`` (verified against it in
        tests/test_forward_multi.py). ``streams`` is per-token transient (each
        forward re-seeds it from the embedding), so the (k, hc, hidden) result is
        not persistent state. Dense-attention regime only (see attn_batch).
        """
        c = self.cfg
        k = len(token_ids)
        if k == 0:
            return []
        emb_w = self.w("token_embd.weight")
        embs = np.stack([emb_w[:, t].astype(np.float32) for t in token_ids])   # (k, hidden)
        if self.init_mode == "s0":
            streams = np.zeros((k, c.hc_count, c.hidden), dtype=np.float32)
            streams[:, 0] = embs
        else:
            streams = np.repeat(embs[:, None], c.hc_count, axis=1)             # (k, hc, hidden)
        t0 = self.t
        for l in range(c.n_layers):
            streams = self._layer_multi(l, streams, token_ids, t0)
        self.streams = streams[-1]   # leave state as if the last token was processed (hidden for the spec loop / next draft)
        out = [self.head_logits(streams[i]) for i in range(k)]
        self.t += k
        return out

    def step(self, token_id: int) -> int:
        """Process one token end-to-end; return the greedy next token."""
        return int(np.argmax(self.forward(token_id)))

    def generate(self, ids: list[int], n_new: int) -> list[int]:
        self.reset()
        out: list[int] = []
        for tid in ids[:-1]:
            self.step(tid)                       # build caches, discard prediction
        nxt = self.step(ids[-1])
        out.append(nxt)
        while len(out) < n_new:
            nxt = self.step(nxt)
            out.append(nxt)
        return out


def qkv_conv_split(conv_out: np.ndarray, start: int, width: int, cfg: Config) -> np.ndarray:
    """Slice the conv output plane [start, start+width) and reshape to heads."""
    n_heads = width // cfg.gdn_state
    return conv_out[start:start + width].reshape(n_heads, cfg.gdn_state)