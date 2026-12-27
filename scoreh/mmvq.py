"""numpy reference for the mmvq quantized GEMV engine (alignment step 2b-3).

ScoreH's decode must run quantized GEMVs (Q8_1 activations x quantized weights)
to match the reference engine's arithmetic: speed (weights stay 4-8 bit, ~2-4x less bandwidth
than the bf16/f32 path) and coherence (the quantization perturbation that escapes
the greedy loop attractor). The canonical source is llama.cpp's ggml-cuda
vecdotq.cuh / mmvq.cuh (now vendored in cankao/), which the reference engine transcribed; this
module is the numpy reference, Q8_0 case first — the simplest dot (dp4a of codes
times the two fp16 scales, no per-sub-block min correction). The K-quant (Q4_K/
Q5_K/Q6_K) and IQ4_XS types, with their 6-bit scale/min unpack and trellis
chains, follow on the same row_dot structure.

row_dot semantics being mirrored (llama.cpp mmvq): each output row is a warp;
lane L owns k = L, L+32, ... over nb*ipb (kbx, iqs) pairs; each pair does
VDR dp4a calls of 4 codes; the lane partials reduce by butterfly (warp_sum).
The numpy reference computes the same integer code-dots and scale products; the
CUDA kernel must reproduce the warp/butterfly order for bit-exactness.
"""
from __future__ import annotations

import numpy as np


def _half(view: np.ndarray) -> np.ndarray:
    """(…, 2) little-endian uint8 -> (…) float32 via fp16 (drops the pair axis)."""
    return np.ascontiguousarray(view).view(np.float16).astype(np.float32)[..., 0]


def gemv_q8_0_numpy(w_blocks: np.ndarray, a_blocks: np.ndarray) -> np.ndarray:
    """Q8_0-weight x Q8_1-activation matrix-vector product (one column).

    w_blocks: (n_out, nb, 34) — each Q8_0 block {fp16 d, int8 qs[32]}.
    a_blocks: (nb, 36) — each Q8_1 block {fp16 d, fp16 s, int8 qs[32]}; Q8_0
    weights carry no per-sub-block min, so the activation sum ``s`` is unused
    here (it matters for the K-quant types).
    out[row] = sum_b d8_0[row,b] * d8_1[b] * dot_int(w_codes[row,b], a_codes[b]),
    the code dot in exact integer arithmetic (models dp4a's int32 accumulation).
    """
    w_blocks = np.asarray(w_blocks)
    a_blocks = np.asarray(a_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 34:
        raise ValueError(f"w_blocks must be (n_out, nb, 34), got {w_blocks.shape}")
    if a_blocks.shape != (w_blocks.shape[1], 36):
        raise ValueError(f"a_blocks must be (nb, 36), got {a_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    d8_0 = _half(w_blocks[:, :, 0:2])          # (n_out, nb)
    d8_1 = _half(a_blocks[:, 0:2])             # (nb,)
    wq = np.ascontiguousarray(w_blocks[:, :, 2:34]).view(np.int8).astype(np.int64)
    aq = np.ascontiguousarray(a_blocks[:, 4:36]).view(np.int8).astype(np.int64)
    dot = np.einsum("rob,ob->ro", wq, aq)      # (n_out, nb) exact integer code-dot
    return (dot.astype(np.float32) * d8_0 * d8_1[None, :]).sum(axis=1)


def dequant_q8_0(w_blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n_out, nb, 34) Q8_0 blocks -> (n_out, n_in) f32 weights, for reference checks."""
    n_out, nb, _ = w_blocks.shape
    d = _half(w_blocks[:, :, 0:2])                                   # (n_out, nb)
    q = np.ascontiguousarray(w_blocks[:, :, 2:34]).view(np.int8)     # (n_out, nb, 32)
    return (q.astype(np.float32) * d[:, :, None]).reshape(n_out, nb * 32)


def dequant_q8_1_acts(a_blocks: np.ndarray) -> np.ndarray:
    """(nb, 36) Q8_1 blocks -> (n_in,) f32 activations (qs * d; s unused)."""
    d = _half(a_blocks[:, 0:2])                                      # (nb,)
    q = np.ascontiguousarray(a_blocks[:, 4:36]).view(np.int8)        # (nb, 32)
    return (q.astype(np.float32) * d[:, None]).ravel()


# ------------------------------- Q5_K ---------------------------------------
# block_q5_K = 176 B: dm half2 (d, dmin) @0:4, scales[12] @4:16 (6-bit scale+min
# for 8 sub-blocks of 32), qh[32] @16:48 (5th weight bit), qs[128] @48:176 (low
# 4 bits). QK_K=256. Transcribed from llama.cpp ggml-cpu/quants.c generic dot +
# the vecdotq.cuh Q8_1 decode path: dequant w_i = d*sc_s*code_i - dmin*m_s, so
# the Q8_1 dot is  d*sum_s(d8_s*sc_s*dot1_s) - dmin*sum_s(d8_s*m_s*dot2_s)  with
# dot1_s = sum(code*act), dot2_s = sum(act) over each 32-value sub-block.

_Q5K_M0F = np.uint32(0x0F0F0F0F)
_Q5K_M3F = np.uint32(0x3F3F3F3F)
_Q5K_M03 = np.uint32(0x03030303)


def _unpack_k_scales(scales12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """12 packed bytes -> (sc[8], m[8]) int64 6-bit sub-block scale/min.

    Mirrors quants.c: copy 12 B into utmp[0..2], then the kmask repack that
    splits the 6-bit fields back out; scales = bytes of utmp[0..1], mins of utmp[2..3].
    """
    utmp = np.zeros(4, dtype=np.uint32)
    utmp[0:3] = np.frombuffer(np.ascontiguousarray(scales12, dtype=np.uint8), dtype=np.uint32)
    u0, u1, u2 = utmp[0], utmp[1], utmp[2]
    utmp[3] = ((u2 >> 4) & _Q5K_M0F) | (((u1 >> 6) & _Q5K_M03) << 4)
    uaux = u1 & _Q5K_M3F
    utmp[1] = (u2 & _Q5K_M0F) | (((u0 >> 6) & _Q5K_M03) << 4)
    utmp[2] = uaux
    utmp[0] = u0 & _Q5K_M3F
    b = utmp.view(np.uint8)
    return b[0:8].astype(np.int64), b[8:16].astype(np.int64)


def _q5_K_codes(qs: np.ndarray, qh: np.ndarray) -> np.ndarray:
    """qs[128] (low 4 bits) + qh[32] (5th bit) -> code[256] in 0..31.

    quants.c layout: 4 groups of 64; group j takes the low nibble then the high
    nibble of qs[j*32:(j+1)*32], each plus 16 where qh[l] carries bit (2j)/(2j+1).
    """
    qs = np.ascontiguousarray(qs, dtype=np.uint8)
    qh = np.ascontiguousarray(qh, dtype=np.uint8)
    code = np.zeros(256, dtype=np.int64)
    for j in range(4):
        m1 = np.uint8(1 << (2 * j))
        m2 = np.uint8(1 << (2 * j + 1))
        q4 = qs[j * 32:(j + 1) * 32]
        b5a = ((qh & m1) != 0).astype(np.int64) * 16
        b5b = ((qh & m2) != 0).astype(np.int64) * 16
        code[j * 64:j * 64 + 32] = (q4 & np.uint8(0xF)).astype(np.int64) + b5a
        code[j * 64 + 32:j * 64 + 64] = (q4 >> np.uint8(4)).astype(np.int64) + b5b
    return code


def dequant_q5_K(w_blocks: np.ndarray) -> np.ndarray:
    """(n_out, nb, 176) Q5_K blocks -> (n_out, nb*256) f32 weights."""
    w_blocks = np.asarray(w_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 176:
        raise ValueError(f"w_blocks must be (n_out, nb, 176), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    w = np.zeros((n_out, nb, 256), dtype=np.float32)
    for row in range(n_out):
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = np.float32(_half(blk[0:2]))
            dmin = np.float32(_half(blk[2:4]))
            sc, mn = _unpack_k_scales(blk[4:16])
            code = _q5_K_codes(blk[48:176], blk[16:48]).astype(np.float32)
            sc_rep = np.repeat(sc.astype(np.float32), 32)
            mn_rep = np.repeat(mn.astype(np.float32), 32)
            w[row, wb] = d * sc_rep * code - dmin * mn_rep
    return w.reshape(n_out, nb * 256)


def gemv_q5_K_numpy(w_blocks: np.ndarray, a_blocks: np.ndarray) -> np.ndarray:
    """Q5_K-weight x Q8_1-activation matrix-vector product (one column).

    w_blocks: (n_out, nb, 176). a_blocks: (nb*8, 36) — each 256-value weight
    block pairs with 8 Q8_1 activation blocks (32 values each). Exact-integer
    code dots (dot1/dot2 per sub-block) times the fp scales; float64 accumulation
    is the correctness reference (the CUDA kernel reproduces the reference engine's mmvq order
    in fp32/int32 for bit-exactness).
    """
    w_blocks = np.asarray(w_blocks)
    a_blocks = np.asarray(a_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 176:
        raise ValueError(f"w_blocks must be (n_out, nb, 176), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    if a_blocks.shape != (nb * 8, 36):
        raise ValueError(f"a_blocks must be ({nb * 8}, 36), got {a_blocks.shape}")
    out = np.zeros(n_out, dtype=np.float32)
    for row in range(n_out):
        acc = 0.0
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = float(_half(blk[0:2]))
            dmin = float(_half(blk[2:4]))
            sc, mn = _unpack_k_scales(blk[4:16])
            code = _q5_K_codes(blk[48:176], blk[16:48])
            sumf_d = 0.0
            sumf_m = 0.0
            for s in range(8):
                ab = a_blocks[wb * 8 + s]
                d8 = float(_half(ab[0:2]))
                act = np.ascontiguousarray(ab[4:36]).view(np.int8).astype(np.int64)
                c = code[s * 32:(s + 1) * 32]
                dot1 = int(np.dot(c, act))
                dot2 = int(np.sum(act))
                sumf_d += d8 * (int(sc[s]) * dot1)
                sumf_m += d8 * (int(mn[s]) * dot2)
            acc += d * sumf_d - dmin * sumf_m
        out[row] = acc
    return out


# ------------------------------- Q4_K ---------------------------------------
# block_q4_K = 144 B: dm half2 (d, dmin) @0:4, scales[12] @4:16 (same 6-bit
# K-quant packing as Q5_K/Q6_K), qs[128] @16:144 (4-bit codes, no qh). Codes are
# 0..15 (quants.c: 4 groups of 64, group j = low then high nibble of
# qs[j*32:(j+1)*32]); dequant w_i = d*sc_s*code_i - dmin*m_s; same Q8_1 dot.

def _q4_K_codes(qs: np.ndarray) -> np.ndarray:
    """qs[128] (4-bit) -> code[256] in 0..15."""
    qs = np.ascontiguousarray(qs, dtype=np.uint8)
    code = np.zeros(256, dtype=np.int64)
    for j in range(4):
        q4 = qs[j * 32:(j + 1) * 32]
        code[j * 64:j * 64 + 32] = (q4 & np.uint8(0xF)).astype(np.int64)
        code[j * 64 + 32:j * 64 + 64] = (q4 >> np.uint8(4)).astype(np.int64)
    return code


def dequant_q4_K(w_blocks: np.ndarray) -> np.ndarray:
    """(n_out, nb, 144) Q4_K blocks -> (n_out, nb*256) f32 weights."""
    w_blocks = np.asarray(w_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 144:
        raise ValueError(f"w_blocks must be (n_out, nb, 144), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    w = np.zeros((n_out, nb, 256), dtype=np.float32)
    for row in range(n_out):
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = np.float32(_half(blk[0:2]))
            dmin = np.float32(_half(blk[2:4]))
            sc, mn = _unpack_k_scales(blk[4:16])
            code = _q4_K_codes(blk[16:144]).astype(np.float32)
            sc_rep = np.repeat(sc.astype(np.float32), 32)
            mn_rep = np.repeat(mn.astype(np.float32), 32)
            w[row, wb] = d * sc_rep * code - dmin * mn_rep
    return w.reshape(n_out, nb * 256)


def gemv_q4_K_numpy(w_blocks: np.ndarray, a_blocks: np.ndarray) -> np.ndarray:
    """Q4_K-weight x Q8_1-activation matrix-vector product (one column).

    w_blocks: (n_out, nb, 144). a_blocks: (nb*8, 36). Same K-quant dot as Q5_K
    with 4-bit codes: d*sum_s(d8_s*sc_s*dot1_s) - dmin*sum_s(d8_s*m_s*dot2_s).
    """
    w_blocks = np.asarray(w_blocks)
    a_blocks = np.asarray(a_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 144:
        raise ValueError(f"w_blocks must be (n_out, nb, 144), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    if a_blocks.shape != (nb * 8, 36):
        raise ValueError(f"a_blocks must be ({nb * 8}, 36), got {a_blocks.shape}")
    out = np.zeros(n_out, dtype=np.float32)
    for row in range(n_out):
        acc = 0.0
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = float(_half(blk[0:2]))
            dmin = float(_half(blk[2:4]))
            sc, mn = _unpack_k_scales(blk[4:16])
            code = _q4_K_codes(blk[16:144])
            sumf_d = 0.0
            sumf_m = 0.0
            for s in range(8):
                ab = a_blocks[wb * 8 + s]
                d8 = float(_half(ab[0:2]))
                act = np.ascontiguousarray(ab[4:36]).view(np.int8).astype(np.int64)
                c = code[s * 32:(s + 1) * 32]
                dot1 = int(np.dot(c, act))
                dot2 = int(np.sum(act))
                sumf_d += d8 * (int(sc[s]) * dot1)
                sumf_m += d8 * (int(mn[s]) * dot2)
            acc += d * sumf_d - dmin * sumf_m
        out[row] = acc
    return out


# ------------------------------- Q6_K ---------------------------------------
# block_q6_K = 210 B and structurally DISTINCT from the Q4_K/Q5_K K-quant family:
# ql[128] @0:128 (low 4 bits), qh[64] @128:192 (high 2 bits), scales[16] @192:208
# (int8 8-bit scales for 16 sub-blocks of 16 values), d (half) @208:210. NO dmin
# and NO 6-bit scale/min packing. The 6-bit codes are SIGNED: code = (ql nibble |
# qh 2-bit << 4) - 32, in -32..31. Dequant w_i = d * scale_{i//16} * code_i; the
# Q8_1 dot has no min term: d * sum_s scale_s * d8_{s//2} * dot1_s, where each
# 16-value Q6_K sub-block s dots against its 16 activations (Q8_1 block s//2 at
# offset 16*(s%2)) — Q6_K's 16-value sub-blocks pair two-to-one with Q8_1's
# 32-value blocks, so d8 is shared by sub-blocks 2b and 2b+1.

def _q6_K_codes(ql: np.ndarray, qh: np.ndarray) -> np.ndarray:
    """ql[128] + qh[64] -> code[256] signed in -32..31 (quants.c transcription)."""
    ql = np.ascontiguousarray(ql, dtype=np.uint8)
    qh = np.ascontiguousarray(qh, dtype=np.uint8)
    code = np.zeros(256, dtype=np.int64)
    for j in range(2):
        q4 = ql[j * 64:(j + 1) * 64]
        qhl = qh[j * 32:(j + 1) * 32]
        base = j * 128
        for l in range(32):
            code[base + l] = int((q4[l] & 0xF) | (((qhl[l] >> 0) & 3) << 4)) - 32
            code[base + l + 32] = int((q4[l + 32] & 0xF) | (((qhl[l] >> 2) & 3) << 4)) - 32
            code[base + l + 64] = int((q4[l] >> 4) | (((qhl[l] >> 4) & 3) << 4)) - 32
            code[base + l + 96] = int((q4[l + 32] >> 4) | (((qhl[l] >> 6) & 3) << 4)) - 32
    return code


def dequant_q6_K(w_blocks: np.ndarray) -> np.ndarray:
    """(n_out, nb, 210) Q6_K blocks -> (n_out, nb*256) f32 weights."""
    w_blocks = np.asarray(w_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 210:
        raise ValueError(f"w_blocks must be (n_out, nb, 210), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    w = np.zeros((n_out, nb, 256), dtype=np.float32)
    for row in range(n_out):
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = np.float32(_half(blk[208:210]))
            scales = np.ascontiguousarray(blk[192:208]).view(np.int8).astype(np.float32)
            code = _q6_K_codes(blk[0:128], blk[128:192]).astype(np.float32)
            w[row, wb] = d * np.repeat(scales, 16) * code
    return w.reshape(n_out, nb * 256)


def gemv_q6_K_numpy(w_blocks: np.ndarray, a_blocks: np.ndarray) -> np.ndarray:
    """Q6_K-weight x Q8_1-activation matrix-vector product (one column).

    w_blocks: (n_out, nb, 210). a_blocks: (nb*8, 36). No min term: d *
    sum_s scale_s * d8_{s//2} * dot1_s over the 16 sixteen-value sub-blocks.
    """
    w_blocks = np.asarray(w_blocks)
    a_blocks = np.asarray(a_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 210:
        raise ValueError(f"w_blocks must be (n_out, nb, 210), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    if a_blocks.shape != (nb * 8, 36):
        raise ValueError(f"a_blocks must be ({nb * 8}, 36), got {a_blocks.shape}")
    out = np.zeros(n_out, dtype=np.float32)
    for row in range(n_out):
        acc = 0.0
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = float(_half(blk[208:210]))
            scales = np.ascontiguousarray(blk[192:208]).view(np.int8).astype(np.int64)
            code = _q6_K_codes(blk[0:128], blk[128:192])
            sumf = 0.0
            for s in range(16):
                ab = a_blocks[wb * 8 + (s >> 1)]
                d8 = float(_half(ab[0:2]))
                act = np.ascontiguousarray(ab[4:36]).view(np.int8).astype(np.int64)
                off = 16 * (s & 1)
                dot1 = int(np.dot(code[s * 16:s * 16 + 16], act[off:off + 16]))
                sumf += int(scales[s]) * d8 * dot1
            acc += d * sumf
        out[row] = acc
    return out


# ------------------------------- IQ4_XS -------------------------------------
# block_iq4_xs = 136 B: d (half) @0:2, scales_h (uint16) @2:4, scales_l[4] @4:8,
# qs[128] @8:136. 4-bit codes mapped through the IQ4_NL codebook kvalues_iq4nl
# (16 int8 values); 8 sub-blocks of 32 values, each a 6-bit signed scale
# (ls - 32, in -32..31) packed as 4 bits in scales_l (nibbles) + 2 bits in
# scales_h; single d (no dmin, no min term). Sub-block s codes: qs[s*16..],
# values 0..15 = low nibbles, 16..31 = high nibbles. Sub-blocks pair 1:1 with
# Q8_1's 32-value blocks. Dot = sum_s d*d8_s*(ls_s-32)*sum_v kvalues[code_v]*act_v.

_KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                           1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int64)


def _iq4_xs_scales(scales_h: int, scales_l: np.ndarray) -> np.ndarray:
    """scales_h (uint16) + scales_l[4] -> scales[8] (6-bit, 0..63)."""
    scales = np.zeros(8, dtype=np.int64)
    h = int(scales_h) & 0xFFFF
    for idx in range(4):
        sl = int(scales_l[idx])
        scales[2 * idx] = (sl & 0xF) | ((h << 4) & 0x30)
        scales[2 * idx + 1] = (sl >> 4) | ((h << 2) & 0x30)
        h >>= 4
    return scales


def _iq4_xs_codes(qs: np.ndarray) -> np.ndarray:
    """qs[128] -> codes[256] in 0..15 (per 32-value sub-block: low then high nibbles)."""
    qs = np.ascontiguousarray(qs, dtype=np.uint8)
    codes = np.zeros(256, dtype=np.int64)
    for s in range(8):
        q16 = qs[s * 16:(s + 1) * 16]
        codes[s * 32:s * 32 + 16] = (q16 & np.uint8(0xF)).astype(np.int64)
        codes[s * 32 + 16:s * 32 + 32] = (q16 >> np.uint8(4)).astype(np.int64)
    return codes


def dequant_iq4_XS(w_blocks: np.ndarray) -> np.ndarray:
    """(n_out, nb, 136) IQ4_XS blocks -> (n_out, nb*256) f32 weights."""
    w_blocks = np.asarray(w_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 136:
        raise ValueError(f"w_blocks must be (n_out, nb, 136), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    w = np.zeros((n_out, nb, 256), dtype=np.float32)
    for row in range(n_out):
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = np.float32(_half(blk[0:2]))
            scales_h = int(blk[2]) | (int(blk[3]) << 8)
            scales = _iq4_xs_scales(scales_h, blk[4:8])
            codes = _iq4_xs_codes(blk[8:136])
            kv = _KVALUES_IQ4NL[codes].astype(np.float32)
            scale_rep = np.repeat((scales - 32).astype(np.float32), 32)
            w[row, wb] = d * scale_rep * kv
    return w.reshape(n_out, nb * 256)


def gemv_iq4_XS_numpy(w_blocks: np.ndarray, a_blocks: np.ndarray) -> np.ndarray:
    """IQ4_XS-weight x Q8_1-activation matrix-vector product (one column).

    w_blocks: (n_out, nb, 136). a_blocks: (nb*8, 36). No min term:
    sum_s d*d8_s*(ls_s-32)*dot1_s with dot1_s = sum(kvalues[code]*act).
    """
    w_blocks = np.asarray(w_blocks)
    a_blocks = np.asarray(a_blocks)
    if w_blocks.ndim != 3 or w_blocks.shape[2] != 136:
        raise ValueError(f"w_blocks must be (n_out, nb, 136), got {w_blocks.shape}")
    n_out, nb, _ = w_blocks.shape
    if a_blocks.shape != (nb * 8, 36):
        raise ValueError(f"a_blocks must be ({nb * 8}, 36), got {a_blocks.shape}")
    out = np.zeros(n_out, dtype=np.float32)
    for row in range(n_out):
        acc = 0.0
        for wb in range(nb):
            blk = w_blocks[row, wb]
            d = float(_half(blk[0:2]))
            scales_h = int(blk[2]) | (int(blk[3]) << 8)
            scales = _iq4_xs_scales(scales_h, blk[4:8])
            codes = _iq4_xs_codes(blk[8:136])
            kv = _KVALUES_IQ4NL[codes]
            sumf = 0.0
            for s in range(8):
                ab = a_blocks[wb * 8 + s]
                d8 = float(_half(ab[0:2]))
                act = np.ascontiguousarray(ab[4:36]).view(np.int8).astype(np.int64)
                dot1 = int(np.dot(kv[s * 32:(s + 1) * 32], act))
                sumf += d8 * (int(scales[s]) - 32) * dot1
            acc += d * sumf
        out[row] = acc
    return out
