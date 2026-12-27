"""Activation quantization f32 -> Q8_0, matching the reference engine's CPU-reference rule.

the reference engine computes every routed expert's activation through ``act_quant_q8_1``
(cpu/expert.cpp) and its GPU hit path through the same rule
(quantize_act.cu, R4.2h): the per-32 scale ``s = amax/127`` is fp32 with an
amax>0 guard, the integers come from a reciprocal multiply rounded half away
from zero and clamped to [-127, 127]. The 34-byte block stores the fp16 scale;
the parallel fp32 array carries the unrounded d32 that dot kernels multiply by
(f16 vs fp32 scale differ by up to 2^-11 -- conflating them misaligns every
near-boundary value). This is the numpy twin of ``scoreh_act_quant_q8_0_dev``.
"""
from __future__ import annotations

import numpy as np

QK8_0 = 32
BLOCK_BYTES = 34


def quantize_q8_0(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x (..., n) f32 with n % 32 == 0 -> (blocks (..., n//32, 34) u8,
    scales (..., n//32) f32)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    shape = x.shape
    n = shape[-1]
    if n % QK8_0:
        raise ValueError(f"last dim {n} not a multiple of {QK8_0}")
    nb = n // QK8_0
    rows = int(np.prod(shape[:-1])) if shape[:-1] else 1
    g = x.reshape(rows, nb, QK8_0)
    amax = np.abs(g).max(axis=2)
    s = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    safe = np.where(s > 0.0, s, np.float32(1.0))
    inv = np.where(s > 0.0, np.float32(1.0) / safe, np.float32(0.0)).astype(np.float32)
    t = (g * inv[:, :, None]).astype(np.float32)
    half = np.where(t >= 0.0, np.float32(0.5), np.float32(-0.5)).astype(np.float32)
    v = np.trunc((t + half).astype(np.float32)).astype(np.int32)
    v = np.clip(v, -127, 127).astype(np.int8)
    blocks = np.zeros((rows, nb, BLOCK_BYTES), dtype=np.uint8)
    u16 = s.astype(np.float16).view(np.uint16)
    blocks[:, :, 0] = u16 & 0xFF
    blocks[:, :, 1] = u16 >> 8
    blocks[:, :, 2:] = v.view(np.uint8)
    return blocks.reshape(shape[:-1] + (nb, BLOCK_BYTES)), s.reshape(shape[:-1] + (nb,))


Q8_K_BLOCK = 256
Q8_K_BLOCK_BYTES = 292   # fp32 d (4) + int8 qs[256] (256) + int16 bsums[16] (32)


def _nearest_int_q8k(fval: np.ndarray) -> np.ndarray:
    """ggml's nearest_int (magic constant 1.5*2^23), float32 — transcribed from
    the reference engine quantize_act_dev.cuh nearest_int_dev. NOT rintf: the two differ on
    exact ties, which is the whole point (the magic add rounds, the bit-mask
    extracts the integer)."""
    val = (fval + np.float32(12582912.0)).astype(np.float32)
    i = val.view(np.uint32).astype(np.int64)
    return ((i & 0x007FFFFF) - 0x00400000).astype(np.int32)


def quantize_q8_K(x: np.ndarray) -> np.ndarray:
    """x (..., n) f32 with n % 256 == 0 -> blocks (..., n//256, 292) u8.

    the reference engine block_q8_K rule (quantize_act_dev.cuh quantize_q8_K_block, verbatim):
    the signed max (largest-magnitude value, sign kept) gives iscale = -127/max;
    codes are ggml nearest_int(iscale*x) clamped min(127, v); bsums are the
    per-16 consecutive code sums (int16); d = 1/iscale stored fp32 in the block.
    A zero block yields d=0 and zero codes/bsums. No parallel scale array (unlike
    Q8_0): the fp32 d lives inside the block.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    shape = x.shape
    n = shape[-1]
    if n % Q8_K_BLOCK:
        raise ValueError(f"last dim {n} not a multiple of {Q8_K_BLOCK}")
    nb = n // Q8_K_BLOCK
    rows = int(np.prod(shape[:-1])) if shape[:-1] else 1
    g = x.reshape(rows, nb, Q8_K_BLOCK)
    absx = np.abs(g)
    amax = absx.max(axis=2)
    idx = absx.argmax(axis=2)                       # first max == CUDA strict->
    mx = np.take_along_axis(g, idx[:, :, None], axis=2)[:, :, 0]
    nonzero = amax > 0.0
    safe = np.where(nonzero, mx, np.float32(1.0))
    iscale = np.where(nonzero, np.float32(-127.0) / safe, np.float32(0.0)).astype(np.float32)
    d = np.where(nonzero, np.float32(1.0) / np.where(nonzero, iscale, np.float32(1.0)),
                 np.float32(0.0)).astype(np.float32)
    prod = (g * iscale[:, :, None]).astype(np.float32)
    v = np.minimum(_nearest_int_q8k(prod), 127).astype(np.int8)
    v = np.where(nonzero[:, :, None], v, np.int8(0))
    bsums = v.reshape(rows, nb, 16, 16).sum(axis=3).astype(np.int16)
    blocks = np.zeros((rows, nb, Q8_K_BLOCK_BYTES), dtype=np.uint8)
    blocks[:, :, 0:4] = np.ascontiguousarray(d).view(np.uint8).reshape(rows, nb, 4)
    blocks[:, :, 4:260] = v.view(np.uint8).reshape(rows, nb, 256)
    blocks[:, :, 260:292] = bsums.view(np.uint8).reshape(rows, nb, 32)
    return blocks.reshape(shape[:-1] + (nb, Q8_K_BLOCK_BYTES))


Q8_1_BLOCK = 32
Q8_1_BLOCK_BYTES = 36   # half d (2) + half s=raw-sum (2) + int8 qs[32] (32)
_HALF_MAX = 65504.0     # largest finite fp16


def _q8_1_finite(v: np.ndarray) -> np.ndarray:
    """Clamp |v| to the largest finite fp16 (the reference engine q8_1_finite), float32."""
    return np.where(np.abs(v) > _HALF_MAX, np.copysign(_HALF_MAX, v), v).astype(np.float32)


def _roundf_away(t: np.ndarray) -> np.ndarray:
    """CUDA roundf: round half AWAY from zero, float32 (not rint's half-even)."""
    return (np.sign(t) * np.floor(np.abs(t) + np.float32(0.5))).astype(np.float32)


def _bf16_sum(g: np.ndarray) -> np.ndarray:
    """Butterfly (xor 16,8,4,2,1) float32 sum over the 32-wide last axis — the
    exact __shfl_xor_sync reduction order of the reference engine q8_1_store, bit for bit."""
    s = g.copy()
    for off in (16, 8, 4, 2, 1):
        s = s + s[:, :, np.arange(32) ^ off]
    return s[:, :, 0]


def quantize_q8_1(x: np.ndarray) -> np.ndarray:
    """x (..., n) f32, n % 32 == 0 -> blocks (..., n//32, 36) u8.

    the reference engine block_q8_1 (q8_1_store + q8_1_finite.hpp, transcribed): per 32-value
    block, d = finite(amax/127); codes qs[i] = 0 if amax==0 else
    clamp(roundf(x_i/d), -127, 127) with roundf = half away from zero and IEEE
    x/d; the block stores {d half, s = finite(sum of the 32 RAW values) half,
    qs[32] int8} little-endian. The raw sum (s) feeds the dot products'
    weight-scale/min correction; this is the decode-GEMV activation format
    (iq_kernels.cu vec_dot_*_q8_1).
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    shape = x.shape
    n = shape[-1]
    if n % Q8_1_BLOCK:
        raise ValueError(f"last dim {n} not a multiple of {Q8_1_BLOCK}")
    nb = n // Q8_1_BLOCK
    rows = int(np.prod(shape[:-1])) if shape[:-1] else 1
    g = x.reshape(rows, nb, Q8_1_BLOCK)
    amax = np.abs(g).max(axis=2)
    rsum = _bf16_sum(g)
    d = _q8_1_finite(amax / np.float32(127.0))
    safe = np.where(d > 0.0, d, np.float32(1.0))
    q = _roundf_away((g / safe[:, :, None]).astype(np.float32))
    q = np.clip(q, -127.0, 127.0)
    q = np.where((amax > 0.0)[:, :, None], q, np.float32(0.0)).astype(np.int8)
    s = _q8_1_finite(rsum)
    blocks = np.zeros((rows, nb, Q8_1_BLOCK_BYTES), dtype=np.uint8)
    blocks[:, :, 0:2] = d.astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    blocks[:, :, 2:4] = s.astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    blocks[:, :, 4:36] = q.view(np.uint8).reshape(rows, nb, 32)
    return blocks.reshape(shape[:-1] + (nb, Q8_1_BLOCK_BYTES))
