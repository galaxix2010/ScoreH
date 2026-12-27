"""GPU-forward orchestration: the full Qwen4 forward driven by the native CUDA
kernels (analysis/05 §1). Mirrors model_ref.Qwen4Forward op-for-op; validated
end-to-end against it (tests/test_gpu_forward.py, per-layer 7.4e-7).

VRAM budget (ONE GPU is shared with the reference engine engine on the dev box):
  resident=False  streaming (V1) — every GEMV transfers W per call; small GPU
                  footprint, safe alongside the reference engine.
  resident=True   trunk-resident — trunk weights uploaded to VRAM once (lazy,
                  budget-guarded); experts stream. Removes the dominant W
                  traffic (~3.7 GB/token: hc/attn/gdn/router/shared/head).
  resident="full" trunk + experts resident (~22 GB) — needs a dedicated GPU
                  (the reference engine stopped); activations-only traffic, fastest.

The budget manager queries free VRAM (cudaMemGetInfo) before every large
allocation and raises MemoryError with actionable guidance when short.
"""
from __future__ import annotations

import numpy as np

from ..cuda import bindings
from ..gguf import GGUFFile
from ..model_ref import Config
from ..weights import Weights


class GpuForward:
    MARGIN = 512 * 1024 * 1024   # VRAM headroom kept free after any allocation

    def __init__(self, gguf_path: str, init_mode: str = "all", resident=False):
        self.f = GGUFFile(gguf_path)
        self.cfg = Config.from_gguf(self.f)
        self.W = Weights(gguf_path)
        self.init_mode = init_mode
        self.resident = resident
        c = self.cfg
        self._flat_cache: dict[str, np.ndarray] = {}
        self._expert_cache: dict[tuple, tuple] = {}
        self._dev: dict[str, int] = {}          # weight name -> device pointer
        self._dev_exp: dict[tuple, int] = {}    # (l, which, e) -> device pointer
        self._inv_freq = (1.0 / (c.rope_base ** (np.arange(0, c.rope_dim, 2, dtype=np.float32)
                                                / c.rope_dim))).astype(np.float32)
        self.t = 0
        self.streams: np.ndarray | None = None
        self.gdn_state: dict[int, np.ndarray] = {}
        self.conv_hist: dict[int, np.ndarray] = {}
        self.kv_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # ---- weights ----
    def wf32(self, name: str) -> np.ndarray:
        """Kernel-ready f32 flat buffer (column n contiguous: flat[k + K*n])."""
        if name not in self._flat_cache:
            a = self.W.tensor(name)
            if a.ndim == 1:
                self._flat_cache[name] = np.ascontiguousarray(a, dtype=np.float32)
            else:
                lead = a.reshape(a.shape[0], -1)
                self._flat_cache[name] = np.ascontiguousarray(lead.T).ravel()
        return self._flat_cache[name]

    def expert_packed(self, l: int, which: str, e: int) -> tuple[np.ndarray, str, int, int]:
        """(packed bytes, qtype, K, N) for one expert matrix — fused-GEMV ready."""
        key = (l, which, e)
        if key not in self._expert_cache:
            t = self.f.tensor(f"blk.{l}.ffn_{which}_exps.weight")
            shape = {"gate": (self.cfg.hidden, self.cfg.expert_ffn),
                     "up": (self.cfg.hidden, self.cfg.expert_ffn),
                     "down": (self.cfg.expert_ffn, self.cfg.hidden)}[which]
            per = shape[0] * shape[1] // t.block_size
            raw = np.ascontiguousarray(
                t.view(self.f.mm).reshape(-1)[e * per * t.type_size:(e + 1) * per * t.type_size])
            self._expert_cache[key] = (raw, t.type_name, shape[0], shape[1])
        return self._expert_cache[key]

    def hc(self, l: int, site: str) -> dict:
        b = f"blk.{l}.hc_{site}_"
        return {k: b + k + ".weight" for k in ("norm", "down", "up", "inject")}

    # ---- VRAM budget ----
    def _require_free(self, nbytes: int, what: str) -> None:
        free, _total = bindings.vram_info()
        if free < nbytes + self.MARGIN:
            raise MemoryError(
                f"VRAM budget: {what} needs {nbytes / 2**30:.2f}GB "
                f"(+{self.MARGIN / 2**30:.2f}GB margin), only {free / 2**30:.2f}GB free — "
                f"stop the other GPU engine or use resident=False (streaming)")

    def _dev_ptr(self, name: str) -> int:
        dp = self._dev.get(name)
        if dp is None:
            flat = self.wf32(name)
            self._require_free(flat.nbytes, name)
            dp = bindings.vram_alloc(flat.nbytes)
            bindings.vram_write(dp, flat)
            self._dev[name] = dp
        return dp

    def _dev_expert(self, l: int, which: str, e: int) -> int:
        key = (l, which, e)
        dp = self._dev_exp.get(key)
        if dp is None:
            packed = self.expert_packed(l, which, e)[0]
            self._require_free(packed.nbytes, f"expert {l}/{which}/{e}")
            dp = bindings.vram_alloc(packed.nbytes)
            bindings.vram_write(dp, packed)
            self._dev_exp[key] = dp
        return dp

    def close(self) -> None:
        """Release all VRAM (budget hygiene when sharing the GPU)."""
        for dp in self._dev.values():
            bindings.vram_free(dp)
        for dp in self._dev_exp.values():
            bindings.vram_free(dp)
        self._dev.clear()
        self._dev_exp.clear()
        bindings.vram_trim()   # pool retention would otherwise look like a leak

    # ---- resident-aware GEMV helpers ----
    def _gemv(self, name: str, x: np.ndarray, K: int, N: int) -> np.ndarray:
        if self.resident:
            return bindings.gemv_f32_devw(self._dev_ptr(name), x, K, N)
        return bindings.gemv_f32(self.wf32(name), x, K, N)

    def _gemv_expert(self, l: int, which: str, e: int, x: np.ndarray) -> np.ndarray:
        packed, qtype, K, N = self.expert_packed(l, which, e)
        if self.resident == "full":
            return bindings.gemv_q_devw(self._dev_expert(l, which, e), x, K, N, qtype)
        return bindings.gemv_q(packed, x, K, N, qtype)

    # ---- rope ----
    def _rope(self, pos: int) -> tuple[np.ndarray, np.ndarray]:
        f = pos * self._inv_freq
        cos = np.concatenate([np.cos(f), np.cos(f)]).astype(np.float32)
        sin = np.concatenate([np.sin(f), np.sin(f)]).astype(np.float32)
        return cos, sin

    # ---- GR read / write ----
    def gr_read(self, hc: dict, streams: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        c = self.cfg
        eps = c.rms_eps
        xn = bindings.hc_norm(streams, self.wf32(hc["norm"]), c.hc_count, c.hidden, eps)
        flat = np.ascontiguousarray(xn.reshape(-1))
        lo_pre = self._gemv(hc["down"], flat, c.hc_count * c.hidden, c.hc_low_rank)
        lo = (lo_pre / np.float32(c.hc_count)).astype(np.float32)
        lo = lo * (1.0 / (1.0 + np.exp(-lo)))          # silu (small tensor, numpy)
        gate_pre = self._gemv(hc["up"], lo, c.hc_low_rank, c.hc_count * c.hidden)
        x = bindings.hc_mix(xn, gate_pre, c.hc_count, c.hidden)
        inject = self._gemv(hc["inject"], flat, c.hc_count * c.hidden, c.hc_count)
        return x, inject

    def gr_write(self, streams: np.ndarray, y: np.ndarray, inject: np.ndarray | None) -> np.ndarray:
        c = self.cfg
        if inject is None:
            return streams
        w = (2.0 / (1.0 + np.exp(-inject.astype(np.float64) / c.hc_count))).astype(np.float32)
        return bindings.hc_write(streams, y, w, c.hc_count, c.hidden)

    # ---- GDN ----
    def gdn(self, l: int, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        b = f"blk.{l}."
        eps = c.rms_eps
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        qkv = self._gemv(b + "attn_qkv.weight", x, c.hidden, conv_dim)
        z = self._gemv(b + "attn_gate.weight", x, c.hidden, c.gdn_inner)
        alpha = self._gemv(b + "ssm_alpha.weight", x, c.hidden, c.gdn_v_heads)
        beta_raw = self._gemv(b + "ssm_beta.weight", x, c.hidden, c.gdn_v_heads)
        conv_w = self.wf32(b + "ssm_conv1d.weight")    # small — host pointer fine
        taps = c.conv_kernel
        hist = self.conv_hist.get(l)
        if hist is None:
            hist = np.zeros((taps - 1, conv_dim), dtype=np.float32)
        conv_out, hist = bindings.gdn_conv(hist, qkv, conv_w, taps)
        self.conv_hist[l] = hist
        qk = c.gdn_state * c.gdn_groups
        q = bindings.l2norm(conv_out[:qk].reshape(c.gdn_groups, c.gdn_state), eps,
                            float(1.0 / np.sqrt(c.gdn_state)))
        k = bindings.l2norm(conv_out[qk:2 * qk].reshape(c.gdn_groups, c.gdn_state), eps, 1.0)
        v = np.ascontiguousarray(conv_out[2 * qk:].reshape(c.gdn_v_heads, c.gdn_state))
        beta = (1.0 / (1.0 + np.exp(-beta_raw.astype(np.float64)))).astype(np.float32)
        dt_bias = self.W.tensor(b + "ssm_dt.bias")
        ssm_a = self.W.tensor(b + "ssm_a")
        a = alpha.astype(np.float64) + dt_bias.astype(np.float64)
        sp = np.maximum(a, 0.0) + np.log1p(np.exp(-np.abs(a)))
        gexp = np.exp(ssm_a.astype(np.float64) * sp).astype(np.float32)
        state = self.gdn_state.get(l)
        if state is None:
            state = np.zeros((c.gdn_v_heads, c.gdn_state, c.gdn_state), dtype=np.float32)
        state, o = bindings.gdn_step(state, q, k, v, gexp, beta, c.gdn_v_heads, c.gdn_groups, c.gdn_state)
        self.gdn_state[l] = state
        norm_w = self.W.tensor(b + "ssm_norm.weight")
        y = bindings.gdn_out_norm(o, z, norm_w, c.gdn_v_heads, c.gdn_state, eps)
        return self._gemv(b + "ssm_out.weight", y, c.gdn_v_heads * c.gdn_state, c.hidden)

    # ---- attention (QSA within budget; sparse selection = M4) ----
    def attn(self, l: int, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        b = f"blk.{l}."
        eps = c.rms_eps
        NH, NKV, HD = c.n_head, c.n_head_kv, c.head_dim
        qkv_gate = self._gemv(b + "attn_q.weight", x, c.hidden, NH * 2 * HD)
        k_out = self._gemv(b + "attn_k.weight", x, c.hidden, NKV * HD)
        v_out = self._gemv(b + "attn_v.weight", x, c.hidden, NKV * HD)
        cos, sin = self._rope(self.t)
        qn = self.W.tensor(b + "attn_q_norm.weight")
        kn = self.W.tensor(b + "attn_k_norm.weight")
        q_buf = bindings.norm_rope(qkv_gate, qn, cos, sin, NH, HD, 2 * HD, c.rope_dim, eps, True)
        k_buf = bindings.norm_rope(k_out, kn, cos, sin, NKV, HD, HD, c.rope_dim, eps, True)
        if l not in self.kv_cache:
            zshape = (0, NKV, HD)
            self.kv_cache[l] = (np.zeros(zshape, dtype=np.float16), np.zeros(zshape, dtype=np.float16))
        K, V = self.kv_cache[l]
        K = np.concatenate([K, k_buf[None].astype(np.float16)], axis=0)
        V = np.concatenate([V, v_out.reshape(NKV, HD)[None].astype(np.float16)], axis=0)
        self.kv_cache[l] = (K, V)
        T = K.shape[0]
        if T > c.idx_top_k:
            raise NotImplementedError("QSA sparse selection beyond top_k budget: pending (M4)")
        scale = float(HD) ** -0.5
        attn_out = bindings.attention(q_buf, K.astype(np.float32), V.astype(np.float32),
                                      NH, NKV, HD, scale)
        gated = bindings.gate_mul(np.ascontiguousarray(attn_out.reshape(-1)), qkv_gate, NH, HD)
        return self._gemv(b + "attn_output.weight", gated, NH * HD, c.hidden)

    # ---- MoE ----
    def moe(self, l: int, x: np.ndarray) -> np.ndarray:
        c = self.cfg
        b = f"blk.{l}."
        logits = self._gemv(b + "ffn_gate_inp.weight", x, c.hidden, c.n_experts)
        idx, wts = bindings.router_topk(logits, c.n_expert_used)
        outs = np.empty((c.n_expert_used, c.hidden), dtype=np.float32)
        for i in range(c.n_expert_used):
            e = int(idx[i])
            g = self._gemv_expert(l, "gate", e, x)
            u = self._gemv_expert(l, "up", e, x)
            h = (g * (1.0 / (1.0 + np.exp(-g.astype(np.float64))))).astype(np.float32) * u
            outs[i] = self._gemv_expert(l, "down", e, np.ascontiguousarray(h))
        shg = self._gemv(b + "ffn_gate_shexp.weight", x, c.hidden, c.shared_ffn)
        shu = self._gemv(b + "ffn_up_shexp.weight", x, c.hidden, c.shared_ffn)
        shh = (shg * (1.0 / (1.0 + np.exp(-shg.astype(np.float64))))).astype(np.float32) * shu
        sh_out = self._gemv(b + "ffn_down_shexp.weight", shh, c.shared_ffn, c.hidden)
        sh_scalar_raw = self._gemv(b + "ffn_gate_inp_shexp.weight", x, c.hidden, 1)
        sh_scalar = float(1.0 / (1.0 + np.exp(-float(sh_scalar_raw[0]))))
        extra = (sh_out * np.float32(sh_scalar)).astype(np.float32)
        return bindings.weighted_sum(outs, wts, extra, c.hidden)

    # ---- layer / head / forward ----
    def layer(self, l: int, streams: np.ndarray) -> np.ndarray:
        c = self.cfg
        hc_a = self.hc(l, "attn")
        x1, inj1 = self.gr_read(hc_a, streams)
        y1 = self.gdn(l, x1) if c.recurrent[l] else self.attn(l, x1)
        streams = self.gr_write(streams, y1, inj1)
        hc_f = self.hc(l, "ffn")
        x2, inj2 = self.gr_read(hc_f, streams)
        y2 = self.moe(l, x2)
        return self.gr_write(streams, y2, inj2)

    def head_logits(self, streams: np.ndarray) -> np.ndarray:
        c = self.cfg
        eps = c.rms_eps
        xn = bindings.hc_norm(streams, self.wf32("output_hc_norm.weight"), c.hc_count, c.hidden, eps)
        flat = np.ascontiguousarray(xn.reshape(-1))
        lo_pre = self._gemv("output_hc_down.weight", flat, c.hc_count * c.hidden, c.hc_low_rank)
        lo = (lo_pre / np.float32(c.hc_count)).astype(np.float32)
        lo = lo * (1.0 / (1.0 + np.exp(-lo)))
        gate_pre = self._gemv("output_hc_up.weight", lo, c.hc_low_rank, c.hc_count * c.hidden)
        x = bindings.hc_mix(xn, gate_pre, c.hc_count, c.hidden)
        return self._gemv("output.weight", x, c.hidden, c.vocab)

    def reset(self) -> None:
        self.t = 0
        self.streams = None
        self.gdn_state.clear()
        self.conv_hist.clear()
        self.kv_cache.clear()

    def forward(self, token_id: int) -> np.ndarray:
        c = self.cfg
        emb = self.W.tensor("token_embd.weight")[:, token_id].astype(np.float32)
        if self.init_mode == "s0":
            self.streams = np.zeros((c.hc_count, c.hidden), dtype=np.float32)
            self.streams[0] = emb
        else:
            self.streams = np.repeat(emb[None], c.hc_count, axis=0)
        for l in range(c.n_layers):
            self.streams = self.layer(l, self.streams)
        logits = self.head_logits(self.streams)
        self.t += 1
        return logits

    def generate(self, ids: list[int], n_new: int) -> list[int]:
        self.reset()
        out: list[int] = []
        for tid in ids[:-1]:
            self.forward(tid)
        nxt = int(np.argmax(self.forward(ids[-1])))
        out.append(nxt)
        while len(out) < n_new:
            nxt = int(np.argmax(self.forward(nxt)))
            out.append(nxt)
        return out