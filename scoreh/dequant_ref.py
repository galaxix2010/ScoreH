"""ScoreH numpy reference dequantizers (bit-exact oracle for the CUDA kernels).

Ported 1:1 from the vendored gguf-py quants semantics (= the reference engine's quants.py,
which is proven bit-identical to llama.cpp's gguf-py). Every float32 op is done in the
same order as the reference: separate multiplies/subtracts, no fused ops, int8 bias
applied before the single float32 multiply where the format requires it.

Data contract: `blocks` is a uint8 array of shape (n_blocks, type_size); output is
(n_blocks, block_size) float32. The CUDA kernel in scoreh/cuda/kernels.cu must match
this bit-for-bit — tests/test_dequant.py enforces that against real model tensors.
"""
from __future__ import annotations

import numpy as np

from .quant_tables import BLOCK, KVALUES_IQ4NL, iq2s_grid, iq3s_grid, iq3xxs_grid, ksigns_iq2xs

f32 = np.float32


def _f16(b: np.ndarray, a: int) -> np.ndarray:
    """the fp16 at byte offset a of every block, as float32, shape (n, 1)"""
    return np.ascontiguousarray(b[:, a:a + 2]).view(np.float16).astype(f32)


def _u16(b: np.ndarray, a: int, n: int) -> np.ndarray:
    return np.ascontiguousarray(b[:, a:a + 2 * n]).view("<u2")


def _u32(b: np.ndarray, a: int, n: int) -> np.ndarray:
    return np.ascontiguousarray(b[:, a:a + 4 * n]).view("<u4")


def _bits(b: np.ndarray, width: int) -> np.ndarray:
    """(n, k) uint8 -> (n, k*8) bits, least significant first"""
    return ((b[:, :, None] >> np.arange(8, dtype=np.uint8)) & 1).reshape(b.shape[0], -1)


def _signs(bits: np.ndarray) -> np.ndarray:
    return np.where(bits == 0, f32(1), f32(-1))


def _iq_signs_k(idx7: np.ndarray) -> np.ndarray:
    """7-bit sign indices -> (..., 8) float32 signs through ksigns_iq2xs"""
    ks = ksigns_iq2xs()
    return _signs((ks[idx7][..., None] >> np.arange(8, dtype=np.uint8)) & 1)


_GRID_CACHE: dict[str, np.ndarray] = {}


def _grid(name: str) -> np.ndarray:
    if name not in _GRID_CACHE:
        _GRID_CACHE[name] = {"iq3xxs": iq3xxs_grid, "iq3s": iq3s_grid, "iq2s": iq2s_grid}[name]()
    return _GRID_CACHE[name]


def _deq_f32(b: np.ndarray) -> np.ndarray:
    return b.view(f32)


def _deq_f16(b: np.ndarray) -> np.ndarray:
    return b.view(np.float16).astype(f32)


def _deq_bf16(b: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(b).view("<i2").astype(np.int32) << 16).view(f32)


def _deq_q8_0(b: np.ndarray) -> np.ndarray:
    # y = float(int8 q) * d ; block = d(fp16)@0, qs(int8, 32)@2
    return np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(f32) * _f16(b, 0)


def _scale_min_k4(sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """12 bytes of 6-bit scales/mins (Q4_K/Q5_K layout) -> (scales, mins), each (n, 8).

    gguf-py Q4_K.get_scale_min pattern, bytes d=sc[0:4], m=sc[4:8], md=sc[8:12]:
      scales[i]   = d[i] & 0x3F            (i < 4)
                  = (md[i-4] & 0x0F) | ((d[i-4] >> 2) & 0x30)   (i >= 4)
      mins[i]     = m[i] & 0x3F            (i < 4)
                  = (md[i-4] >> 4) | ((m[i-4] >> 2) & 0x30)     (i >= 4)
    """
    n = sc.shape[0]
    d, m, md = sc[:, 0:4], sc[:, 4:8], sc[:, 8:12]
    s = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=1)
    mn = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=1)
    return s.reshape(n, 8), mn.reshape(n, 8)


def _deq_q4_k(b: np.ndarray) -> np.ndarray:
    # block(144B): d(fp16)@0, dmin(fp16)@2, scales(12)@4, qs(128)@16
    n = b.shape[0]
    d, dmin = _f16(b, 0), _f16(b, 2)
    s, m = _scale_min_k4(b[:, 4:16])
    dd = (d * s.astype(f32)).reshape(n, 8, 1)
    dm = (dmin * m.astype(f32)).reshape(n, 8, 1)
    # codes: byte j of qs holds elems (j*2, j*2+1)?? No — ggml 4-bit order: within each
    # 32-elem sub-block of 16 bytes, low nibbles are elems 0..15, high nibbles 16..31.
    q = ((b[:, 16:].reshape(n, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1))
         & np.uint8(0x0F)).reshape(n, 8, 32)
    return (dd * q.astype(f32) - dm).reshape(n, 256)


def _deq_q5_k(b: np.ndarray) -> np.ndarray:
    # block(176B): d@0, dmin@2, scales(12)@4, qh(32)@16, qs(128)@48
    n = b.shape[0]
    d, dmin = _f16(b, 0), _f16(b, 2)
    s, m = _scale_min_k4(b[:, 4:16])
    dd = (d * s.astype(f32)).reshape(n, 8, 1)
    dm = (dmin * m.astype(f32)).reshape(n, 8, 1)
    qh, qs = b[:, 16:48], b[:, 48:]
    ql = ((qs.reshape(n, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1))
          & np.uint8(0x0F)).reshape(n, 8, 32)
    # 5th bit: qh byte t bit i -> elem i*32+t  (gguf-py: qh.reshape(n,1,1,32) >> arange(8))
    hb = ((qh.reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1))
          & np.uint8(1)).reshape(n, 8, 32)
    return (dd * (ql | (hb << np.uint8(4))).astype(f32) - dm).reshape(n, 256)


def _deq_q6_k(b: np.ndarray) -> np.ndarray:
    # block(210B): ql(128)@0, qh(64)@128, scales(int8, 16)@192, d(fp16)@208
    n = b.shape[0]
    ql, qh, sc, d = b[:, :128], b[:, 128:192], b[:, 192:208], _f16(b, 208)
    dl = (d * np.ascontiguousarray(sc).view(np.int8).astype(f32)).reshape(n, 16, 1)
    lo = ((ql.reshape(n, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1))
          & np.uint8(0x0F)).reshape(n, 8, 32)
    hi = ((qh.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1))
          & np.uint8(3)).reshape(n, 8, 32)
    q = (lo | (hi << np.uint8(4))).astype(np.int8) - np.int8(32)
    return (dl * q.reshape(n, 16, 16).astype(f32)).reshape(n, 256)


def _deq_iq4_nl(b: np.ndarray) -> np.ndarray:
    # block(18B, 32 elems): d(fp16)@0, qs(16)@2; low nibbles = elems 0..15, high = 16..31
    d = _f16(b, 0)
    qs = b[:, 2:]
    codes = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=1)
    return d * KVALUES_IQ4NL[codes].astype(f32)


def _deq_iq4_xs(b: np.ndarray) -> np.ndarray:
    # block(136B, 256 elems): d(fp16)@0, scales_h(u16, 8x2bit)@2, scales_l(4B, 8x4bit)@4,
    # qs(128)@8 (8 sub-blocks x 16B -> 32 elems each, low nibbles first)
    n = b.shape[0]
    d = _f16(b, 0)
    sh = np.ascontiguousarray(b[:, 2:4]).view("<u2")
    sl = b[:, 4:8]
    lo = ((sl.reshape(n, 4, 1) >> np.array([0, 4], dtype=np.uint8)) & np.uint8(0x0F)).reshape(n, 8)
    hi = ((sh >> (2 * np.arange(8, dtype=np.uint16)).reshape(1, 8)) & np.uint16(3)).astype(np.uint8)
    s = (lo | (hi << np.uint8(4))).astype(np.int8) - np.int8(32)
    dl = (d * s.astype(f32)).reshape(n, 8, 1)
    qs = b[:, 8:].reshape(n, 8, 16)
    codes = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=2)
    v = KVALUES_IQ4NL[codes].astype(f32)
    return (dl * v).reshape(n, 256)


def _deq_iq3_xxs(b: np.ndarray) -> np.ndarray:
    # block(98B, 256 elems): d(fp16)@0, qs(64)@2 (byte -> 4 grid values), w(8xu32)@66
    # (top 4 bits = group scale frac, bits [0,7,14,21]&0x7F = sign indices)
    n = b.shape[0]
    d = _f16(b, 0)
    qs = b[:, 2:66]
    w = _u32(b, 66, 8)
    db = (d * (f32(0.5) + (w >> 28).astype(f32)) * f32(0.5)).reshape(n, 8, 1, 1)
    sidx = ((w.reshape(n, 8, 1) >> np.array([0, 7, 14, 21], dtype=np.uint32)) & np.uint32(0x7F)).astype(np.intp)
    signs = _iq_signs_k(sidx).reshape(n, 8, 4, 8)
    grid = _grid("iq3xxs")[qs.astype(np.intp)].reshape(n, 8, 4, 8)
    return (db * grid * signs).reshape(n, 256)


def _deq_iq2_s(b: np.ndarray) -> np.ndarray:
    # block(82B, 256 elems): d(fp16)@0, qs(32)@2, sg(32 sign bytes)@34, qh(8)@66, sc(8)@74
    n = b.shape[0]
    d = _f16(b, 0)
    qs, sg, qh, sc = b[:, 2:34], b[:, 34:66], b[:, 66:74], b[:, 74:82]
    s = ((sc.reshape(n, 8, 1) >> np.array([0, 4], dtype=np.uint8)) & 0x0F).reshape(n, 16)
    db = (d * (f32(0.5) + s) * f32(0.25)).reshape(n, 16, 1, 1)
    signs = _signs(_bits(sg, 8)).reshape(n, 16, 2, 8)
    hi = ((qh.reshape(n, 8, 1) >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).astype(np.uint16).reshape(n, 32) << np.uint16(8)
    gi = (qs.astype(np.uint16) | hi).astype(np.intp)
    grid = _grid("iq2s")[gi].reshape(n, 16, 2, 8)
    return (db * grid * signs).reshape(n, 16, 2, 8).reshape(n, 256)


def _deq_iq3_s(b: np.ndarray) -> np.ndarray:
    # block(110B, 256 elems): d(fp16)@0, qs(64)@2, qh(8)@66, sg(32 sign bytes)@74, sc(4)@106
    n = b.shape[0]
    d = _f16(b, 0)
    qs, qh, sg, sc = b[:, 2:66], b[:, 66:74], b[:, 74:106], b[:, 106:110]
    s = ((sc.reshape(n, 4, 1) >> np.array([0, 4], dtype=np.uint8)) & 0x0F).reshape(n, 8)
    db = (d * (1 + 2 * s)).reshape(n, 8, 1, 1)
    signs = _signs(_bits(sg, 8)).reshape(n, 8, 4, 8)
    hi = _bits(qh, 8).astype(np.uint16) << np.uint16(8)
    gi = (qs.astype(np.uint16) | hi).astype(np.intp)
    grid = _grid("iq3s")[gi].reshape(n, 8, 4, 8)
    return (db * grid * signs).reshape(n, 256)


def _deq_q2_0(b: np.ndarray) -> np.ndarray:
    # the reference engine GSQ-RCO 2-bit: block(18B, 64 elems): d(fp16)@0, codes(16)@2, 2 bits/elem
    # shifts [0,2,4,6], value = (code - 1) * d
    d = _f16(b, 0)
    q = ((b[:, 2:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(b.shape[0], 64)
    return (q.astype(f32) - f32(1.0)) * d


_DEQ = {
    "F32": _deq_f32, "F16": _deq_f16, "BF16": _deq_bf16, "Q8_0": _deq_q8_0,
    "Q4_K": _deq_q4_k, "Q5_K": _deq_q5_k, "Q6_K": _deq_q6_k,
    "IQ4_NL": _deq_iq4_nl, "IQ4_XS": _deq_iq4_xs,
    "IQ3_XXS": _deq_iq3_xxs, "IQ3_S": _deq_iq3_s, "IQ2_S": _deq_iq2_s, "Q2_0": _deq_q2_0,
}


def dequant_blocks(blocks: np.ndarray, qtype: str) -> np.ndarray:
    """(n, type_size) uint8 blocks -> (n, block_size) float32, bit-exact vs gguf-py."""
    fn = _DEQ.get(qtype)
    if fn is None:
        raise NotImplementedError(f"ScoreH reference dequant: {qtype}")
    bs, ts = BLOCK[qtype]
    blocks = np.ascontiguousarray(blocks)
    if blocks.shape[-1] != ts:
        raise ValueError(f"{qtype}: expected {ts} bytes/block, got {blocks.shape[-1]}")
    return fn(blocks).reshape(blocks.shape[0], bs)


def dequant_tensor(data: np.ndarray, qtype: str) -> np.ndarray:
    """Flat/whole-tensor uint8 bytes -> float32 values (row-major, block-interleaved).

    Handles arbitrary leading shape; the last axis is the raw byte axis.
    """
    bs, ts = BLOCK[qtype]
    data = np.asarray(data)
    flat = data.reshape(-1)
    if flat.size % ts:
        raise ValueError(f"{qtype}: {flat.size} bytes is not a multiple of {ts}")
    out = dequant_blocks(flat.reshape(-1, ts), qtype)
    return out.reshape(-1)