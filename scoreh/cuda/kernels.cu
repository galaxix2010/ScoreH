/* ScoreH native dequantization kernels (M1).
 *
 * Bit-exact contract: every float32 operation below mirrors scoreh/dequant_ref.py
 * (which mirrors the vendored gguf-py semantics) one-for-one:
 *   - separate rounded multiplies / subtracts -- build with -fmad=false so the
 *     compiler never contracts a*b-c into an FMA;
 *   - int8 bias (-32 / -128 etc.) applied in integer domain before the single
 *     float32 multiply, exactly where the format demands it;
 *   - fp16 -> fp32 via the hardware convert (exact), int8/uint8 -> float32 exact.
 *
 * M1 geometry: one thread dequantizes one quantization block (32 or 256 elems).
 * Uncoalesced by design -- this surface exists to prove correctness and to serve
 * PLE / expert-streaming paths. M2 fuses dequantization into GEMV/GEMM kernels
 * where the access pattern is chosen for bandwidth, not tested here.
 */
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "scoreh.h"

/* tensor-core GEMM tile shape (see gemm_q8_tc_kernel) */
#define TC_BM 64
#define TC_BN 32
#define TC_BK 32
#define TC_AS (TC_BK + 8)     /* fp16 row padding for A (rows x k) */
#define TC_BS (TC_BN + 8)     /* fp16 row padding for B (k x tokens) */
#define TC_THREADS 256


#define SCOREH_DEV static __device__ __forceinline__

/* Dedicated CUDA stream for every kernel launch (M5c CUDA graphs). Default 0
 * (legacy default stream) = behavior identical to before; during graph capture
 * it is set to a created stream so the decode-step kernels land on one
 * capturable stream. Host-side only - read at launch-config time, never in
 * device code. */
static cudaStream_t g_stream = 0;

__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

/* fp16 (little-endian 2 bytes) -> float32, exact. */
SCOREH_DEV float scoreh_h2f(const uint8_t *p) {
    __half_raw hr;
    hr.x = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
    return __half2float(*reinterpret_cast<__half *>(&hr));
}

/* ---- Q8_0: block = d(fp16)@0, qs(int8 x32)@2 ---------------------------- */
SCOREH_DEV void deq_q8_0(const uint8_t *__restrict__ b, float *__restrict__ out) {
    const float d = scoreh_h2f(b);
    const int8_t *q = reinterpret_cast<const int8_t *>(b + 2);
    for (int i = 0; i < 32; ++i) out[i] = (float)q[i] * d;
}

/* ---- Activation quantization: f32 -> Q8_0 (34B block) + parallel fp32 scale
 * the reference engine CPU-reference rule (quantize_act.cu hit path, R4.2h): the per-32 scale
 * s = amax/127 is computed in fp32 with an amax>0 guard; the integers come from
 * a reciprocal multiply and round-half-AWAY-from-zero (t + copysign(0.5,t),
 * truncated toward zero), clamped to [-127,127]. The block stores the fp16
 * scale; the parallel fp32 array carries the unrounded d32 that the dot kernels
 * multiply by (f16 vs fp32 scale differ by up to 2^-11 -- conflating them
 * misaligns every near-boundary value). One thread per 32-value block. */
__global__ void quantize_q8_0_act_kernel(const float *__restrict__ x,
                                         uint8_t *__restrict__ blocks,
                                         float *__restrict__ scales,
                                         long long n_blocks) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float *xb = x + b * 32;
    uint8_t *out = blocks + b * 34;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xb[i]));
    const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    scales[b] = s;
    const __half hs = __float2half(s);
    const uint16_t d16 = *reinterpret_cast<const uint16_t *>(&hs);
    out[0] = (uint8_t)(d16 & 0xFF);
    out[1] = (uint8_t)(d16 >> 8);
    for (int i = 0; i < 32; ++i) {
        const float t = xb[i] * inv;
        const float r = t + (t >= 0.0f ? 0.5f : -0.5f);
        int v = (int)r;
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        out[2 + i] = (uint8_t)(int8_t)v;
    }
}

/* ggml's nearest_int (magic constant 1.5*2^23), transcribed verbatim from
 * the reference engine quantize_act_dev.cuh — differs from rintf on exact ties by design. */
SCOREH_DEV int scoreh_nearest_int(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

/* ---- Activation quantization: f32 -> block_q8_K (292B) --------------------
 * the reference engine block_q8_K rule (quantize_act_dev.cuh quantize_q8_K_block, verbatim):
 * the signed max (largest-magnitude value, sign kept) gives iscale = -127/max;
 * codes are ggml nearest_int(iscale*x) clamped min(127,v); bsums are the
 * per-16 consecutive code sums (int16); d = 1/iscale fp32 in the block. Zero
 * block -> d/codes/bsums 0. One thread per 256-element block. */
__global__ void quantize_q8_K_act_kernel(const float *__restrict__ x,
                                         uint8_t *__restrict__ blocks,
                                         long long n_blocks) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float *xb = x + b * 256;
    uint8_t *out = blocks + b * 292;
    float *d = (float *)out;
    int8_t *qs = (int8_t *)(out + 4);
    int16_t *bsums = (int16_t *)(out + 4 + 256);
    float mx = 0.0f, amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        const float ax = fabsf(xb[j]);
        if (ax > amax) { amax = ax; mx = xb[j]; }
    }
    if (amax == 0.0f) {
        *d = 0.0f;
        for (int j = 0; j < 256; ++j) qs[j] = 0;
        for (int j = 0; j < 16; ++j) bsums[j] = 0;
        return;
    }
    const float iscale = -127.0f / mx;
    for (int j = 0; j < 256; ++j) {
        const int v = scoreh_nearest_int(__fmul_rn(iscale, xb[j]));
        qs[j] = (int8_t)min(127, v);
    }
    for (int j = 0; j < 16; ++j) {
        int sum = 0;
        for (int ii = 0; ii < 16; ++ii) sum += qs[j * 16 + ii];
        bsums[j] = (int16_t)sum;
    }
    *d = 1.0f / iscale;
}

/* ---- Activation quantization: f32 -> block_q8_1 (36B) ----------------------
 * the reference engine block_q8_1 (q8_1_store + q8_1_finite.hpp, transcribed): one WARP per
 * 32-value block; d = finite(amax/127); qs[lane] = 0 if amax==0 else
 * clamp(roundf(x/d), -127, 127) (roundf = half away from zero, IEEE x/d); the
 * block stores {d half, s = finite(warp-sum of the 32 raw values) half,
 * qs[32] int8}. amax/sum use the __shfl_xor_sync butterfly (16..1), matching
 * the numpy twin bit for bit. This is the decode-GEMV activation format. */
__global__ void quantize_q8_1_act_kernel(const float *__restrict__ x,
                                         uint8_t *__restrict__ blocks,
                                         long long n_blocks) {
    const long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= n_blocks) return;
    const float xi = x[w * 32 + lane];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    uint8_t *out = blocks + w * 36;
    float d = amax / 127.0f;
    d = fabsf(d) > 65504.0f ? copysignf(65504.0f, d) : d;   /* q8_1_finite */
    float s = sum;
    s = fabsf(s) > 65504.0f ? copysignf(65504.0f, s) : s;
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = roundf(xi / d);
        q = (int8_t)(r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    ((int8_t *)(out + 4))[lane] = q;
    if (lane == 0) {
        const __half hd = __float2half(d);
        const __half hs = __float2half(s);
        const uint16_t bd = *reinterpret_cast<const uint16_t *>(&hd);
        const uint16_t bs = *reinterpret_cast<const uint16_t *>(&hs);
        out[0] = (uint8_t)(bd & 0xFF);
        out[1] = (uint8_t)(bd >> 8);
        out[2] = (uint8_t)(bs & 0xFF);
        out[3] = (uint8_t)(bs >> 8);
    }
}

/* ---- K-quant 6-bit scale/min unpack (Q4_K / Q5_K), 12 bytes -> 8+8 ------ */
SCOREH_DEV void kq_scale_min(const uint8_t *__restrict__ sc, float *__restrict__ dd,
                             float *__restrict__ dm, float d, float dmin) {
    for (int i = 0; i < 4; ++i) {
        const int s_lo = sc[i] & 0x3F;
        const int s_hi = (sc[8 + i] & 0x0F) | ((sc[i] >> 2) & 0x30);
        const int m_lo = sc[4 + i] & 0x3F;
        const int m_hi = (sc[8 + i] >> 4) | ((sc[4 + i] >> 2) & 0x30);
        dd[i]     = d * (float)s_lo;
        dd[4 + i] = d * (float)s_hi;
        dm[i]     = dmin * (float)m_lo;
        dm[4 + i] = dmin * (float)m_hi;
    }
}

/* ---- Q4_K: block(144B) = d@0, dmin@2, scales(12)@4, qs(128)@16 ---------- */
SCOREH_DEV void deq_q4_k(const uint8_t *__restrict__ b, float *__restrict__ out) {
    const float d = scoreh_h2f(b), dmin = scoreh_h2f(b + 2);
    float dd[8], dm[8];
    kq_scale_min(b + 4, dd, dm, d, dmin);
    const uint8_t *qs = b + 16;
    for (int e = 0; e < 256; ++e) {
        /* ggml 4-bit order: elem e -> byte qs[32*(e>>6) + (e&31)], nibble (e>>5)&1 */
        const int q = (qs[(e >> 6) * 32 + (e & 31)] >> (4 * ((e >> 5) & 1))) & 0xF;
        const int sub = e >> 5;
        out[e] = dd[sub] * (float)q - dm[sub];
    }
}

/* ---- Q5_K: block(176B) = d@0, dmin@2, scales(12)@4, qh(32)@16, qs(128)@48 */
SCOREH_DEV void deq_q5_k(const uint8_t *__restrict__ b, float *__restrict__ out) {
    const float d = scoreh_h2f(b), dmin = scoreh_h2f(b + 2);
    float dd[8], dm[8];
    kq_scale_min(b + 4, dd, dm, d, dmin);
    const uint8_t *qh = b + 16;
    const uint8_t *qs = b + 48;
    for (int e = 0; e < 256; ++e) {
        const int ql = (qs[(e >> 6) * 32 + (e & 31)] >> (4 * ((e >> 5) & 1))) & 0xF;
        const int hb = (qh[e & 31] >> (e >> 5)) & 1;   /* 5th bit: qh[t] bit (e>>5) */
        const int sub = e >> 5;
        out[e] = dd[sub] * (float)(ql | (hb << 4)) - dm[sub];
    }
}

/* ---- Q6_K: block(210B) = ql(128)@0, qh(64)@128, scales(int8 x16)@192, d@208 */
SCOREH_DEV void deq_q6_k(const uint8_t *__restrict__ b, float *__restrict__ out) {
    const float d = scoreh_h2f(b + 208);
    const int8_t *sc = reinterpret_cast<const int8_t *>(b + 192);
    const uint8_t *ql = b, *qh = b + 128;
    for (int e = 0; e < 256; ++e) {
        const int a = e >> 7, c = e & 63, k = (e >> 6) & 1;
        const int lo = (ql[a * 64 + c] >> (4 * k)) & 0xF;
        const int c2 = e & 31, d2 = (e >> 5) & 3;
        const int hi = (qh[a * 32 + c2] >> (2 * d2)) & 3;
        const int q = (int)(int8_t)((uint8_t)(lo | (hi << 4))) - 32;
        const int g = e >> 4;                          /* 16 scale groups of 16 elems */
        out[e] = (d * (float)sc[g]) * (float)q;       /* two separate multiplies */
    }
}

/* ---- IQ4_NL: block(18B, 32 elems) = d(fp16)@0, qs(16)@2 ------------------ */
SCOREH_DEV void deq_iq4_nl(const uint8_t *__restrict__ b, float *__restrict__ out) {
    const float d = scoreh_h2f(b);
    const uint8_t *qs = b + 2;
    for (int e = 0; e < 32; ++e) {
        const int code = (qs[e & 15] >> (4 * (e >> 4))) & 0xF;  /* low nibbles 0..15, high 16..31 */
        out[e] = d * (float)c_kvalues_iq4nl[code];
    }
}

/* ---- IQ4_XS: block(136B, 256 elems) = d@0, sh(u16)@2, sl(4B)@4, qs(128)@8 */
SCOREH_DEV void deq_iq4_xs(const uint8_t *__restrict__ b, float *__restrict__ out) {
    const float d = scoreh_h2f(b);
    const uint16_t sh = (uint16_t)((uint16_t)b[2] | ((uint16_t)b[3] << 8));
    const uint8_t *sl = b + 4;
    float dl[8];
    for (int i = 0; i < 8; ++i) {
        const int lo = (sl[i >> 1] >> (4 * (i & 1))) & 0xF;
        const int hi = (sh >> (2 * i)) & 3;
        const int s = (int)(int8_t)((uint8_t)(lo | (hi << 4))) - 32;
        dl[i] = d * (float)s;
    }
    const uint8_t *qs = b + 8;
    for (int e = 0; e < 256; ++e) {
        const int g = e >> 5, m = e & 31;
        const int code = (qs[g * 16 + (m & 15)] >> (4 * (m >> 4))) & 0xF;
        out[e] = dl[g] * (float)c_kvalues_iq4nl[code];
    }
}

/* ---- BF16 / F32 / F16: 1 element per "block" ------------------------------ */
SCOREH_DEV void deq_bf16(const uint8_t *__restrict__ b, float *__restrict__ out) {
    uint32_t bits = ((uint32_t)(uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8))) << 16;
    memcpy(out, &bits, 4);
}
SCOREH_DEV void deq_f32(const uint8_t *__restrict__ b, float *__restrict__ out) {
    memcpy(out, b, 4);
}
SCOREH_DEV void deq_f16(const uint8_t *__restrict__ b, float *__restrict__ out) {
    out[0] = scoreh_h2f(b);
}

/* ---- device-side block geometry (mirrors scoreh_block_bytes/elems) -------- */
static __device__ __forceinline__ int dev_block_bytes(int qtype) {
    switch (qtype) {
        case SCOREH_F32: return 4;
        case SCOREH_F16: case SCOREH_BF16: return 2;
        case SCOREH_Q8_0: return 34;
        case SCOREH_Q4_K: return 144;
        case SCOREH_Q5_K: return 176;
        case SCOREH_Q6_K: return 210;
        case SCOREH_IQ4_NL: return 18;
        case SCOREH_IQ4_XS: return 136;
        default: return 0;
    }
}

static __device__ __forceinline__ int dev_block_elems(int qtype) {
    switch (qtype) {
        case SCOREH_F32: case SCOREH_F16: case SCOREH_BF16: return 1;
        case SCOREH_Q8_0: case SCOREH_IQ4_NL: return 32;
        case SCOREH_Q4_K: case SCOREH_Q5_K: case SCOREH_Q6_K: case SCOREH_IQ4_XS: return 256;
        default: return 0;
    }
}

/* ---- M3b: fused dequant GEMV ----------------------------------------------
 * y[n] = sum_k x[k] * W[k, n], W packed GGUF-flat (k fastest): column n lives
 * at packed bytes [n*(K/256)*BB, ...). One warp per output column; the 32
 * lanes cooperatively decode each 256-element block, 8 elements per lane —
 * 8 divides 32, so all 8 elements of a lane share one scale group/sub-block.
 * Dequant muls stay separate (-fmad=false) exactly as the bit-exact contract;
 * the dot-product accumulation order differs from numpy, so GEMV is verified
 * by tolerance (tests/test_gemv.py), not bit equality.
 *
 * kb: the 16-entry IQ4_NL codebook. Passing the __constant__ table with
 * lane-divergent indices serializes the constant cache (measured: the IQ4_XS
 * expert GEMV ran at 163 GB/s); callers stage it in shared memory instead —
 * same values, same arithmetic, only the lookup location changes.
 */
template <int QT>
SCOREH_DEV void deq8(const uint8_t *__restrict__ b, int e0, float *__restrict__ w8,
                     const int8_t *__restrict__ kb) {
    if constexpr (QT == SCOREH_IQ4_XS) {
        const int sub = e0 >> 5;   /* 32-elem group/sub-block, shared by 8 elems */
        const float d = scoreh_h2f(b);
        const uint16_t sh = (uint16_t)((uint16_t)b[2] | ((uint16_t)b[3] << 8));
        const uint8_t *sl = b + 4;
        const int lo = (sl[sub >> 1] >> (4 * (sub & 1))) & 0xF;
        const int hi = (sh >> (2 * sub)) & 3;
        const int s = (int)(int8_t)((uint8_t)(lo | (hi << 4))) - 32;
        const float dl = d * (float)s;
        const uint8_t *qs = b + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m = (e0 + j) & 31;
            const int code = (qs[sub * 16 + (m & 15)] >> (4 * (m >> 4))) & 0xF;
            w8[j] = dl * (float)kb[code];
        }
    } else if constexpr (QT == SCOREH_Q4_K) {
        const int sub = e0 >> 5;
        const float d = scoreh_h2f(b), dmin = scoreh_h2f(b + 2);
        const uint8_t *sc = b + 4;
        float dd, dm;
        if (sub < 4) {
            dd = d * (float)(sc[sub] & 0x3F);
            dm = dmin * (float)(sc[4 + sub] & 0x3F);
        } else {
            const int i = sub - 4;
            dd = d * (float)((sc[8 + i] & 0x0F) | ((sc[i] >> 2) & 0x30));
            dm = dmin * (float)((sc[8 + i] >> 4) | ((sc[4 + i] >> 2) & 0x30));
        }
        const uint8_t *qs = b + 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = e0 + j;
            const int q = (qs[(e >> 6) * 32 + (e & 31)] >> (4 * ((e >> 5) & 1))) & 0xF;
            w8[j] = dd * (float)q - dm;
        }
    } else if constexpr (QT == SCOREH_Q6_K) {
        /* Q6_K block (210B): ql[128]@0, qh[64]@128, scales[16] int8 @192, d@208.
         * 16 sub-blocks of 16 values. ALIGNED FAST PATH (e0 % 8 == 0 — every
         * caller decodes e0 = lane*8): 8 consecutive values never straddle a
         * 16-value scale group, a 32-value code group, or the 128-value ql/qh
         * half, so half/g/scale hoist out of the element loop and the nibble
         * bytes load as two uint32 words — branchless, ~6 loads per lane instead
         * of ~24 (the HC-up Q6_K gemv was ~216GB/s, deq8-load bound).
         * BIT-IDENTICAL: same per-element arithmetic, same order. Unaligned e0
         * falls back to the straddle-safe per-element form. */
        const float d = scoreh_h2f(b + 208);
        const int8_t *scales = reinterpret_cast<const int8_t *>(b + 192);
        if ((e0 & 7) == 0) {
            const int half = e0 >> 7;
            const int l0 = e0 & 31;
            const int g = (e0 >> 5) & 3;
            const float sc = (float)scales[e0 >> 4];
            const uint8_t *q4 = b + half * 64 + l0 + (g & 1) * 32;
            const uint8_t *qhl = b + 128 + half * 32 + l0;
            uint32_t q4w[2], qhlw[2];
            memcpy(q4w, q4, 8);
            memcpy(qhlw, qhl, 8);
            const int nsh = (g >> 1) << 2;   /* 0: low nibble (g<2), 4: high (g>=2) */
            const int hsh = g << 1;         /* qhl bit offset 2g */
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t q4b = (q4w[j >> 2] >> ((j & 3) * 8)) & 0xFF;
                const uint32_t qhlb = (qhlw[j >> 2] >> ((j & 3) * 8)) & 0xFF;
                const int code = ((q4b >> nsh) & 0xF) | (((qhlb >> hsh) & 3) << 4);
                w8[j] = d * sc * (float)(code - 32);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int e = e0 + j;
                const int half = e >> 7;
                const int l = e & 31;
                const int g = (e >> 5) & 3;
                const uint8_t *q4 = b + half * 64;
                const uint8_t *qhl = b + 128 + half * 32;
                int code;
                if (g == 0)      code = (q4[l] & 0xF)      | (((qhl[l] >> 0) & 3) << 4);
                else if (g == 1) code = (q4[l + 32] & 0xF) | (((qhl[l] >> 2) & 3) << 4);
                else if (g == 2) code = (q4[l] >> 4)       | (((qhl[l] >> 4) & 3) << 4);
                else             code = (q4[l + 32] >> 4)  | (((qhl[l] >> 6) & 3) << 4);
                w8[j] = d * (float)scales[e >> 4] * (float)(code - 32);
            }
        }
    } else {  /* SCOREH_Q5_K */
        const int sub = e0 >> 5;
        const float d = scoreh_h2f(b), dmin = scoreh_h2f(b + 2);
        const uint8_t *sc = b + 4;
        float dd, dm;
        if (sub < 4) {
            dd = d * (float)(sc[sub] & 0x3F);
            dm = dmin * (float)(sc[4 + sub] & 0x3F);
        } else {
            const int i = sub - 4;
            dd = d * (float)((sc[8 + i] & 0x0F) | ((sc[i] >> 2) & 0x30));
            dm = dmin * (float)((sc[8 + i] >> 4) | ((sc[4 + i] >> 2) & 0x30));
        }
        const uint8_t *qh = b + 16;
        const uint8_t *qs = b + 48;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = e0 + j;
            const int ql = (qs[(e >> 6) * 32 + (e & 31)] >> (4 * ((e >> 5) & 1))) & 0xF;
            const int hb = (qh[e & 31] >> (e >> 5)) & 1;
            w8[j] = dd * (float)(ql | (hb << 4)) - dm;
        }
    }
}

template <int QT>
__global__ void gemv_q_kernel(const uint8_t *__restrict__ W,
                              const float *__restrict__ x,
                              float *__restrict__ y, int K, int N,
                              int ncols, long long x_stride, long long y_stride) {
    extern __shared__ float sx[];
    __shared__ int8_t kb[16];
    if constexpr (QT == SCOREH_IQ4_XS) {
        if (threadIdx.x < 16) kb[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int n = (blockIdx.x * (blockDim.x >> 5)) + warp;
    // NC (multi-column) extension, 2026-12-11 (OVERTAKE_ROADMAP P0): one warp
    // per output row computes `ncols` activation columns (x + c*x_stride,
    // y + c*y_stride); the weight row Wcol is L1-resident across the column
    // loop, so one weight read serves all ncols columns. Each column keeps the
    // exact lane->K mapping + warp reduce of the single-column kernel, so every
    // column is BIT-IDENTICAL to a single-column call (bit-invariance contract).
    // ncols=1 reproduces the original exactly. `active` guards the compute so
    // out-of-range warps still participate in the cooperative staging + barriers
    // (an early return would leave sx half-staged for the active warps).
    const int active = (n < N);
    const int BB = dev_block_bytes(QT);
    const uint8_t *Wcol = W + (size_t)n * (size_t)(K >> 8) * (size_t)BB;
    const int nb = K >> 8;
    for (int c = 0; c < ncols; ++c) {
        const float *xc = x + (size_t)c * x_stride;
        /* Pure-copy staging: float4 when the base is 16-byte aligned (the
         * contiguous decode path), scalar tail for K % 4 != 0. Same smem bytes
         * -> the dequant dot below is bit-identical. */
        if ((((uintptr_t)xc) & 15u) == 0) {
            const int n4 = K & ~3;
            int i = tid * 4;
            for (; i < n4; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(xc + i);
                *reinterpret_cast<float4 *>(sx + i) = v;
            }
            for (int j = n4 + tid; j < K; j += blockDim.x) sx[j] = xc[j];
        } else {
            for (int i = tid; i < K; i += blockDim.x) sx[i] = xc[i];
        }
        __syncthreads();
        if (active) {
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                float w8[8];
                deq8<QT>(Wcol + (size_t)b * BB, lane * 8, w8, kb);
                const int k0 = (b << 8) + (lane << 3);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc += sx[k0 + j] * w8[j];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[(size_t)c * y_stride + n] = acc;
        }
        __syncthreads();
    }
}

__global__ void gemv_f32_kernel(const float *__restrict__ W,
                                const float *__restrict__ x,
                                float *__restrict__ y, int K, int N) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int n = (blockIdx.x * (blockDim.x >> 5)) + warp;
    if (n >= N) return;
    const float *Wcol = W + (size_t)n * (size_t)K;
    float acc = 0.0f;
    /* vectorized: 4 floats (16B) per lane per step (was 1 float per lane, which
       issues 4x the load instructions and reads 64B transactions). */
    const int vlim = (K % 4 == 0) ? (K & ~127) : 0;
    int k = lane * 4;
    for (; k + 3 < vlim; k += 128) {
        const float4 v = *reinterpret_cast<const float4 *>(Wcol + k);
        acc += sx[k] * v.x;
        acc += sx[k + 1] * v.y;
        acc += sx[k + 2] * v.z;
        acc += sx[k + 3] * v.w;
    }
    for (int kk = vlim + lane; kk < K; kk += 32) acc += sx[kk] * Wcol[kk];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[n] = acc;
}

/* Block-per-output f32 gemv: all threads split K, deterministic block reduce.
 * Used for small N, where one warp per row yields too few blocks/latency.
 *
 * NC (multi-column) extension, 2026-12-11 (OVERTAKE_ROADMAP P0): one block per
 * output row computes `ncols` activation columns (x + c*x_stride, y + c*y_stride)
 * with the SAME thread->K mapping and the SAME reduction per column, so every
 * column is BIT-IDENTICAL to a single-column call (the bit-invariance contract:
 * the per-column arithmetic order depends only on (K, blockDim), not on ncols).
 * The weight row Wcol is read once per block and stays L1-resident across the
 * column loop, so one weight read serves all ncols columns (the prefill batching
 * win). ncols=1 reproduces the original single-column behaviour exactly. */
__global__ void gemv_f32_block_kernel(const float *__restrict__ W,
                                      const float *__restrict__ x,
                                      float *__restrict__ y, int K, int N,
                                      int ncols, long long x_stride,
                                      long long y_stride) {
    extern __shared__ float sx[];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const int n = blockIdx.x;
    if (n >= N) return;
    const float *Wcol = W + (size_t)n * (size_t)K;
    const int vlim = (K % 4 == 0) ? (K & ~127) : 0;
    const int lane = tid & 31, warp = tid >> 5;
    for (int c = 0; c < ncols; ++c) {
        const float *xc = x + (size_t)c * x_stride;
        /* Pure-copy staging: float4 when the base is 16-byte aligned (the
         * contiguous decode path), scalar tail for K % 4 != 0. Same smem bytes
         * -> the dot below is bit-identical. */
        if ((((uintptr_t)xc) & 15u) == 0) {
            const int n4 = K & ~3;
            int i = tid * 4;
            for (; i < n4; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(xc + i);
                *reinterpret_cast<float4 *>(sx + i) = v;
            }
            for (int j = n4 + tid; j < K; j += blockDim.x) sx[j] = xc[j];
        } else {
            for (int i = tid; i < K; i += blockDim.x) sx[i] = xc[i];
        }
        __syncthreads();
        float acc = 0.0f;
        int k = tid * 4;
        for (; k + 3 < vlim; k += blockDim.x * 4) {
            const float4 v = *reinterpret_cast<const float4 *>(Wcol + k);
            acc += sx[k] * v.x + sx[k + 1] * v.y + sx[k + 2] * v.z + sx[k + 3] * v.w;
        }
        for (int kk = vlim + tid; kk < K; kk += blockDim.x) acc += sx[kk] * Wcol[kk];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) red[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            const int nw = ((int)blockDim.x + 31) >> 5;
            float s = 0.0f;
            for (int w = 0; w < nw; ++w) s += red[w];
            y[(size_t)c * y_stride + n] = s;
        }
        __syncthreads();
    }
}

/* ---- M3c.1: hc / norm / activation kernels --------------------------------
 * Building blocks of the GPU layer forward (analysis/05 §1.2-1.3). Numerics
 * mirror the engine kernels (rsqrtf, 1/(1+exp(-x))) and the CPU reference
 * within fp32 rounding; verified by tolerance in tests/test_kernels_hc.py.
 */
SCOREH_DEV float block_sum(float v, float *__restrict__ red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = ((int)blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

/* Per-stream RMSNorm x gamma (gr.cu gr_norm): one block per stream.
 * xn[c*hidden+d] = s[c*hidden+d] * rsqrt(mean(s_c^2) + eps) * gamma[c*hidden+d]
 * Batch extension (P1, 2026-12-11): `hc` lets one launch cover n_tokens*hc
 * contiguous streams (chunked prefill) — gamma is per-HC-stream and shared
 * across tokens, so the gamma index is (c % hc). For a single token (grid=hc,
 * c<hc) c%hc==c, i.e. bit-identical to the original. */
__global__ void hc_norm_kernel(const float *__restrict__ s, const float *__restrict__ gamma,
                               float *__restrict__ xn, int hidden, float eps, int hc) {
    __shared__ float red[32];
    const int c = blockIdx.x;
    const float *sc = s + (size_t)c * hidden;
    const float *gc = gamma + (size_t)(c % hc) * hidden;
    float *xc = xn + (size_t)c * hidden;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = sc[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) xc[i] = sc[i] * rs * gc[i];
}

/* Gated stream-mean mix (gr.cu gr_gate+gr_mean):
 * x[d] = (1/hc) * sum_c xn[c*hidden+d] * sigmoid(gate[c*hidden+d]) */
__global__ void hc_mix_kernel(const float *__restrict__ xn, const float *__restrict__ gate,
                              float *__restrict__ x, int hc, int hidden) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float g = gate[(size_t)c * hidden + d];
        acc += xn[(size_t)c * hidden + d] * (1.0f / (1.0f + expf(-g)));
    }
    x[d] = acc / (float)hc;
}

/* Fused gated-mean mix + inject projection, BLOCK-ROLE dispatch (P1 HC fusion,
 * revised after the window profile measured the single-block variant at 13.6us
 * vs 6.8us for the two kernels it replaced — the serial phases under one block
 * were the bottleneck). Grid = nb_mix mix blocks + hc inject blocks:
 *   blockIdx < nb_mix   -> hc_mix_kernel's arithmetic verbatim (x BIT-IDENTICAL)
 *   blockIdx >= nb_mix  -> gemv_f32_block_kernel clone for inj[c] (same smem
 *                          staging + float4 loop + warp/block reduce ->
 *                          BIT-IDENTICAL to the split inject gemv)
 * The two roles run concurrently on different SMs, so the launch costs
 * ~max(mix, inject) instead of their sequential sum, and the hc_mix+inject
 * pair is one launch. hc <= 8 enforced at the entry; K = hc*hidden must fit
 * the 48KB smem budget (K*4 bytes).
 *
 * Batch extension (P1, 2026-12-11): `n_tokens` contiguous tokens; grid =
 * n_tokens * (nb_mix + hc), token = blockIdx / blocks_per_tok, role =
 * blockIdx % blocks_per_tok. x is [n_tokens][hidden], inj [n_tokens][hc],
 * xn/gate [n_tokens*hc][hidden]. Each (token, element/output) keeps the exact
 * arithmetic of the single-token kernel -> bit-identical; n_tokens=1 reproduces
 * the original exactly. */
__global__ void __launch_bounds__(256) hc_mix_inj_kernel(
        const float *__restrict__ xn, const float *__restrict__ gate,
        const float *__restrict__ w_inj, float *__restrict__ x,
        float *__restrict__ inj, int hc, int hidden, int do_inject, int nb_mix,
        int n_tokens) {
    extern __shared__ float sx[];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const int blocks_per_tok = nb_mix + (do_inject ? hc : 0);
    const int token = (int)blockIdx.x / blocks_per_tok;
    const int role = (int)blockIdx.x % blocks_per_tok;
    if (role < nb_mix) {
        /* mix role: one element per thread, hc_mix_kernel's exact expression */
        const int d = role * blockDim.x + tid;
        if (d >= hidden) return;
        const size_t base = (size_t)token * hc * hidden;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float g = gate[base + (size_t)c * hidden + d];
            acc += xn[base + (size_t)c * hidden + d] * (1.0f / (1.0f + expf(-g)));
        }
        x[(size_t)token * hidden + d] = acc / (float)hc;
        return;
    }
    if (!do_inject) return;
    /* inject role: block-per-output clone of gemv_f32_block_kernel.
     * No smem staging: each inject block reads xn exactly once (its single
     * output), so staging 32KB per block was pure overhead — the global reads
     * are coalesced and L2-resident like sx was, and the values are identical. */
    const int n = role - nb_mix;
    const int K = hc * hidden;
    const float *xnt = xn + (size_t)token * K;
    const float *Wcol = w_inj + (size_t)n * (size_t)K;
    float acc = 0.0f;
    const int vlim = (K % 4 == 0) ? (K & ~127) : 0;
    int k = tid * 4;
    for (; k + 3 < vlim; k += blockDim.x * 4) {
        const float4 v = *reinterpret_cast<const float4 *>(Wcol + k);
        acc += xnt[k] * v.x + xnt[k + 1] * v.y + xnt[k + 2] * v.z + xnt[k + 3] * v.w;
    }
    for (int kk = vlim + tid; kk < K; kk += blockDim.x) acc += xnt[kk] * Wcol[kk];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const int nw = ((int)blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += red[w];
        inj[(size_t)token * hc + n] = s;
    }
}

/* In-place gated write (gr.cu gr_write): streams[c*hidden+d] += w[c] * y[d] */
__global__ void hc_write_kernel(float *__restrict__ streams, const float *__restrict__ y,
                                const float *__restrict__ w, int hc, int hidden) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hc * hidden) return;
    const int c = idx / hidden;
    streams[idx] += w[c] * y[idx - c * hidden];
}

/* Elementwise activation with input scale: act 0 = silu (x*sigmoid), 1 = sigmoid.
 * y[i] = act(scale * x[i]). */
__global__ void act_kernel(const float *__restrict__ x, float *__restrict__ y, int n, int act,
                           float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = scale * x[i];
    const float s = 1.0f / (1.0f + expf(-v));
    y[i] = (act == 0) ? v * s : s;
}

/* GDN output norm (gdn.cu gdn_out_norm): one block per v-head.
 * y[h*hd+j] = o[h*hd+j] * rsqrt(mean(o_h^2)+eps) * norm_w[j] * sigmoid(z[h*hd+j]) */
__global__ void gdn_out_norm_kernel(const float *__restrict__ o, const float *__restrict__ z,
                                    const float *__restrict__ norm_w, float *__restrict__ y,
                                    int heads, int hd, float eps) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    if (h >= heads) return;
    const float *oh = o + (size_t)h * hd;
    const float *zh = z + (size_t)h * hd;
    float *yh = y + (size_t)h * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = oh[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float g = zh[i];
        yh[i] = oh[i] * rs * norm_w[i] * (1.0f / (1.0f + expf(-g)));
    }
}

/* ---- M3c.2: GDN kernels (conv / l2norm / recurrent step) -------------------
 * Numerics mirror model_ref.gdn (verified 5e-7 vs the torch reference);
 * verified by tolerance here (tests/test_kernels_gdn.py).
 */

/* Causal conv (4-tap) + SiLU over the whole conv output (gdn.cu gdn_conv +
 * activate): out[c] = silu(sum_j w[c,j]*ext[j,c]), ext = [hist(taps-1), new].
 * hist_new = last (taps-1) taps of ext. w is [C, taps] row-major. */
__global__ void gdn_conv_kernel(const float *__restrict__ hist, const float *__restrict__ qkv_new,
                                const float *__restrict__ w, float *__restrict__ out,
                                float *__restrict__ hist_new, int C, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    for (int j = 0; j < taps - 1; ++j) acc += hist[(size_t)j * C + c] * w[(size_t)c * taps + j];
    acc += qkv_new[c] * w[(size_t)c * taps + (taps - 1)];
    const float s = 1.0f / (1.0f + expf(-acc));
    out[c] = acc * s;
    /* shift history: hist_new[j] = ext[j+1] for j < taps-1 */
    for (int j = 0; j < taps - 1; ++j) {
        hist_new[(size_t)j * C + c] = (j + 1 < taps - 1) ? hist[(size_t)(j + 1) * C + c] : qkv_new[c];
    }
}

/* Per-row L2 norm x scale: out[r] = x[r] * rsqrt(sum(x[r]^2) + eps) * scale.
 * One block per row (gdn.cu l2: q/k rows of length S). */
__global__ void l2norm_kernel(const float *__restrict__ x, float *__restrict__ out,
                              int rows, int cols, float eps, float scale) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float *xr = x + (size_t)r * cols;
    float *orow = out + (size_t)r * cols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = xr[i] * rs * scale;
}

/* Gated delta-net recurrent step (gdn.cu gdn_step, TILED pairing kh = h % NK):
 * one block per v-head, one thread per v-column j (column j of state[i][j] is
 * owned entirely by thread j -> coalesced, no cross-thread reduction).
 *   st[:,j] *= exp(g[h]);  m = k^T st;  delta = (v-m)*beta;
 *   st[:,j] += k*delta;    o[j] = q^T st   (readout on the UPDATED state).
 * q/k are already L2-normed and q pre-scaled by the caller. state: [NV,S,S]. */
__global__ void gdn_step_kernel(float *__restrict__ state,
                                const float *__restrict__ q, const float *__restrict__ k,
                                const float *__restrict__ v, const float *__restrict__ gexp,
                                const float *__restrict__ beta, float *__restrict__ o_out,
                                int NV, int NK, int S) {
    const int h = blockIdx.x;
    if (h >= NV) return;
    const int j = threadIdx.x;
    if (j >= S) return;
    const int kh = h % NK;
    __shared__ float sq[128], sk[128], sv[128];
    if (j < S) {
        sq[j] = q[(size_t)kh * S + j];
        sk[j] = k[(size_t)kh * S + j];
        sv[j] = v[(size_t)h * S + j];
    }
    __syncthreads();
    float *st = state + (size_t)h * S * S;
    const float eg = gexp[h];
    const float b = beta[h];
    float m = 0.0f;
    for (int i = 0; i < S; ++i) {
        const float s = st[(size_t)i * S + j] * eg;
        st[(size_t)i * S + j] = s;
        m += s * sk[i];
    }
    const float delta = (sv[j] - m) * b;
    float o = 0.0f;
    for (int i = 0; i < S; ++i) {
        const float s = st[(size_t)i * S + j] + sk[i] * delta;
        st[(size_t)i * S + j] = s;
        o += s * sq[i];
    }
    o_out[(size_t)h * S + j] = o;
}

/* GDN step, split for occupancy (same math as gdn_step_kernel, S == 128 only).
 * The shipped kernel runs one block per v-head (32 blocks, 128 threads = 4 warps
 * per SM at best) and touches the 2MB state twice (read+write per pass). This
 * variant splits each head's columns across 4 blocks (32 columns each, NV*4 = 128
 * blocks = one per SM) and keeps each thread's 32-row state slice in REGISTERS:
 * one state read + one write per pass pair instead of two, and the decay is
 * folded into the load. Warp w owns rows [32w, 32w+32) of the 128-row state, so
 * every access is a coalesced 128B row segment; the per-column sums combine the
 * four warps' partials in shared memory in a fixed 0..3 order (deterministic, a
 * last-bit rounding difference from the sequential kernel). */
__global__ void gdn_step_split_kernel(float *__restrict__ state,
                                      const float *__restrict__ q,
                                      const float *__restrict__ k,
                                      const float *__restrict__ v,
                                      const float *__restrict__ gexp,
                                      const float *__restrict__ beta,
                                      float *__restrict__ o_out,
                                      int NV, int NK) {
    const int S = 128;                       /* enforced by the entry point */
    const int R = S / 4;                     /* rows per warp */
    const int h = blockIdx.x >> 2;           /* v-head */
    const int part = blockIdx.x & 3;         /* column group */
    if (h >= NV) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = h % NK;
    __shared__ float sq[128], sk[128], sv[128];
    __shared__ float mred[4][32], ored[4][32];
    if (threadIdx.x < S) {
        sq[threadIdx.x] = q[(size_t)kh * S + threadIdx.x];
        sk[threadIdx.x] = k[(size_t)kh * S + threadIdx.x];
        sv[threadIdx.x] = v[(size_t)h * S + threadIdx.x];
    }
    __syncthreads();
    const int j = part * 32 + lane;          /* state column owned by this lane */
    const float eg = gexp[h];
    const float b = beta[h];
    const int i0 = warp * R;
    float *st = state + (size_t)h * S * S;
    float reg[32];
    float m = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {           /* one read; decay folded in */
        const float s = st[(size_t)(i0 + r) * S + j] * eg;
        reg[r] = s;
        m += s * sk[i0 + r];
    }
    mred[warp][lane] = m;
    __syncthreads();
    const float mtot = (mred[0][lane] + mred[1][lane]) + (mred[2][lane] + mred[3][lane]);
    const float delta = (sv[j] - mtot) * b;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const float s = reg[r] + sk[i0 + r] * delta;
        reg[r] = s;
        o += s * sq[i0 + r];
    }
    ored[warp][lane] = o;
    __syncthreads();
    if (warp == 0) {
        const float otot = (ored[0][lane] + ored[1][lane]) + (ored[2][lane] + ored[3][lane]);
        o_out[(size_t)h * S + j] = otot;
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[(size_t)(i0 + r) * S + j] = reg[r];
}

/* GDN persistent chunk scan, split (same math as gdn_step_split_kernel, S == 128).
 * A prefill chunk used to launch the split step once per token, so every token
 * re-read and re-wrote the 2MB per-head state it had just finished with. Here
 * the same NV*4 CTAs loop over all C tokens of the chunk: each thread keeps its
 * 32-row state slice in registers for the whole chunk (one state read + one
 * write per chunk), and only q/k/v/gates are re-staged per token. The per-token
 * arithmetic, the four-partial mred/ored reduction order and the update order
 * (state after output) are unchanged, so the result is bit-identical to the
 * per-token split step. q/k: [C][NK][128] (normed; q pre-scaled), v: [C] rows
 * of (2*NK*128 + NV*128) with the v part at offset 2*NK*128, gexp/beta:
 * [C][NV], o: [C][NV][128], state: [NV][128][128] updated in place. */
__global__ void gdn_scan_split_kernel(float *__restrict__ state,
                                      const float *__restrict__ q,
                                      const float *__restrict__ k,
                                      const float *__restrict__ v,
                                      const float *__restrict__ gexp,
                                      const float *__restrict__ beta,
                                      float *__restrict__ o_out,
                                      int C, int NV, int NK) {
    const int S = 128;
    const int R = S / 4;                     /* rows per warp */
    const int h = blockIdx.x >> 2;           /* v-head */
    const int part = blockIdx.x & 3;         /* column group */
    if (h >= NV) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = h % NK;
    const int qstride = NK * S;              /* q/k row per token */
    const int vstride = (2 * NK + NV) * S;   /* conv row per token */
    const int ostride = NV * S;              /* o row per token */
    __shared__ float sq[128], sk[128], sv[128];
    __shared__ float mred[4][32], ored[4][32];
    const int j = part * 32 + lane;          /* state column owned by this lane */
    const int i0 = warp * R;
    float *st = state + (size_t)h * S * S;
    float reg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) reg[r] = st[(size_t)(i0 + r) * S + j];
    for (int t = 0; t < C; ++t) {
        __syncthreads();                     /* previous token's shared reads done */
        if (threadIdx.x < S) {
            const size_t qi = (size_t)t * qstride + (size_t)kh * S + threadIdx.x;
            sq[threadIdx.x] = q[qi];
            sk[threadIdx.x] = k[qi];
            sv[threadIdx.x] = v[(size_t)t * vstride + (size_t)h * S + threadIdx.x];
        }
        __syncthreads();
        const float eg = gexp[(size_t)t * NV + h];
        const float b = beta[(size_t)t * NV + h];
        float m = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {       /* decay folded into the register */
            const float s = reg[r] * eg;
            reg[r] = s;
            m += s * sk[i0 + r];
        }
        mred[warp][lane] = m;
        __syncthreads();
        const float mtot = (mred[0][lane] + mred[1][lane]) + (mred[2][lane] + mred[3][lane]);
        const float delta = (sv[j] - mtot) * b;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float s = reg[r] + sk[i0 + r] * delta;
            reg[r] = s;
            o += s * sq[i0 + r];
        }
        ored[warp][lane] = o;
        __syncthreads();
        if (warp == 0) {
            const float otot = (ored[0][lane] + ored[1][lane]) + (ored[2][lane] + ored[3][lane]);
            o_out[(size_t)t * ostride + (size_t)h * S + j] = otot;
        }
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[(size_t)(i0 + r) * S + j] = reg[r];
}

/* ---- M3c.3: attention kernels (norm+rope / attention / gate-mul) -----------
 * Mirror model_ref.attn (verified 1e-7 vs the torch reference q4_attn_ref).
 */

/* Per-row RMSNorm x (1+w) [plus_one] then partial split-half RoPE on the first
 * `rot` elements. x rows have stride x_stride (q reads the [q|gate] plane with
 * stride 2*hd, cols=hd); y is contiguous [rows, cols]. One block per row. */
__global__ void norm_rope_kernel(const float *__restrict__ x, const float *__restrict__ w,
                                 const float *__restrict__ cos_t, const float *__restrict__ sin_t,
                                 float *__restrict__ y, int rows, int cols, int x_stride,
                                 int rot, float eps, int plus_one) {
    __shared__ float red[32];
    extern __shared__ float normed[];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float *xr = x + (size_t)r * x_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float g = plus_one ? (1.0f + w[i]) : w[i];
        normed[i] = xr[i] * rs * g;
    }
    __syncthreads();
    float *yr = y + (size_t)r * cols;
    const int half = rot >> 1;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        if (j < rot) {
            const float other = (j < half) ? -normed[j + half] : normed[j - half];
            yr[j] = normed[j] * cos_t[j] + other * sin_t[j];
        } else {
            yr[j] = normed[j];
        }
    }
}

template <class KV>
__device__ __forceinline__ float kv_load(KV v);
template <>
__device__ __forceinline__ float kv_load<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float kv_load<float>(float v) { return v; }

/* Attention: out[h] = softmax(q[h]·K[kv,:]^T * scale) · V[kv,:], GQA grouped
 * (kv = h / (n_head/n_kv)). One block per q-head, 256 threads; scores staged
 * in dynamic smem [T]. T <= 12288 (48 KB smem); longer contexts need the
 * flash-style tiling of M5. */
template <class KV>
__global__ void attention_kernel(const float *__restrict__ q, const KV *__restrict__ K,
                                 const KV *__restrict__ V, float *__restrict__ out,
                                 int T, int n_head, int n_kv, int hd, float scale) {
    extern __shared__ float scores[];
    __shared__ float red[32];
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    /* One warp per key row: lane L reads values L, L+32, ... of the SAME row, so each
     * iteration is one coalesced transaction. A thread-per-row shape instead made a warp
     * touch 32 rows n_kv*hd apart -- 33 GB/s, against the 98 GB/s the same coalesced
     * shape reaches in attention_masked. */
    const int alane = threadIdx.x & 31;
    const int awarp = threadIdx.x >> 5;
    const int anwarps = (int)(blockDim.x >> 5);
    for (int t = awarp; t < T; t += anwarps) {
        const KV *kt = K + ((size_t)t * n_kv + kv) * hd;
        float acc = 0.0f;
        for (int i = alane; i < hd; i += 32) acc += qh[i] * kv_load<KV>(kt[i]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (alane == 0) scores[t] = acc * scale;
    }
    __syncthreads();
    /* softmax: max -> exp -> sum -> normalize (all in smem) */
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {   /* block max reduce (block_sum pattern with fmaxf) */
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {   /* block sum reduce */
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) acc += scores[t] * kv_load<KV>(V[((size_t)t * n_kv + kv) * hd + j]);
        out[(size_t)h * hd + j] = acc;
    }
}

/* Masked dense attention over a PADDED key/value buffer (A2, QSA fixed-shape).
 * qsa_gather pads Kg/Vg to cap_tok so the launch shapes (grid, smem) are
 * constant -> capturable; the softmax masks t >= valid (the real G). The padded
 * rows are never scored, and their probability is 0, so their (stale) V is
 * multiplied out. For t < valid this is attention_kernel's arithmetic verbatim. */
__global__ void attention_masked_kernel(const float *__restrict__ q,
                                        const float *__restrict__ K,
                                        const float *__restrict__ V, float *__restrict__ out,
                                        int T, int valid, int n_head, int n_kv, int hd,
                                        float scale, const int *__restrict__ qp) {
    if (qp) valid = qp[3];           /* G, on device */
    extern __shared__ float scores[];
    __shared__ float red[32];
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    /* One warp per key row: the lanes read consecutive floats of the SAME row, so
     * each iteration is a coalesced transaction. A thread-per-row shape instead made
     * a warp touch 32 rows 512 floats apart (measured 32 GB/s, 265 us per call). */
    const int mlane = threadIdx.x & 31;
    const int mwarp = threadIdx.x >> 5;
    const int mnwarps = (int)(blockDim.x >> 5);
    for (int t = mwarp; t < T; t += mnwarps) {
        if (t < valid) {
            const float *kt = K + ((size_t)t * n_kv + kv) * hd;
            float acc = 0.0f;
            for (int i = mlane; i < hd; i += 32) acc += qh[i] * kt[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (mlane == 0) scores[t] = acc * scale;
        } else if (mlane == 0) {
            scores[t] = -3.4e38f;   /* masked: zero probability */
        }
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) acc += scores[t] * V[((size_t)t * n_kv + kv) * hd + j];
        out[(size_t)h * hd + j] = acc;
    }
}

/* Output gate: y[i] = attn[i] * sigmoid(gate[i]); gate is read strided from
 * the [q|gate] projection plane (row stride qkv_stride, gate at offset hd). */
__global__ void gate_mul_kernel(const float *__restrict__ attn, const float *__restrict__ qkv,
                                float *__restrict__ y, int n_head, int hd, int qkv_stride) {    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_head * hd) return;
    const int h = idx / hd;
    const int d = idx - h * hd;
    const float g = qkv[(size_t)h * qkv_stride + hd + d];
    y[idx] = attn[idx] * (1.0f / (1.0f + expf(-g)));
}

/* ---- M4: QSA block-sparse attention kernels (nanoattention qwen4.metal) ----
 * Indexer selects, per query token, the top block_keys by
 *   s[b] = rsqrt(idx_dim) * sum_ih max(block_key[b] . idx_q[ih], 0)
 * then attention runs over the selected blocks' tokens + the partial tail.
 * Mirrors model_ref.Qwen4Forward.attn (CPU reference) op-for-op. */

/* QSA scalars, recomputed on the device each step so a captured graph can replay
 * them: qp = {n_complete, n_sel, tail_start, G, T}. Host code used to compute these
 * from self.t, which is exactly what makes the sparse path uncapturable. */
#define QSA_TOPK_CAP 8192     /* max n_complete the in-block sort supports (24k ctx) */

__global__ void qsa_prep_kernel(const long long *__restrict__ pos_dev, int *__restrict__ qp,
                                int cr, int top_k) {
    const int T = (int)(*pos_dev) + 1;
    const int n_complete = T / cr;
    int n_sel = top_k / cr;
    if (n_sel > n_complete) n_sel = n_complete;
    qp[0] = n_complete;
    qp[1] = n_sel;
    qp[2] = n_complete * cr;
    qp[3] = n_sel * cr + (T - qp[2]);
    qp[4] = T;
}


/* idx_k rolling-window store at (T-1) % cr, by device position. */
__global__ void idxwin_store_kernel(char *__restrict__ win, const int *__restrict__ qp,
                                    const float *__restrict__ src, int idx_dim, int cr) {
    const int slot = (qp[4] - 1) % cr;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < idx_dim) reinterpret_cast<float *>(win + (size_t)slot * idx_dim * 4)[i] = src[i];
}


/* Pool one completed block: mean of the cr raw idx_k rows (rolling window),
 * RMSNorm*(1+k_norm), partial RoPE at the block start position. One block. */
__global__ void qsa_pool_kernel(const float *__restrict__ raw, const float *__restrict__ knorm,
                                const float *__restrict__ cos_t, const float *__restrict__ sin_t,
                                float *__restrict__ block_k, int b, int idx_dim, int cr,
                                int rot, float eps, const int *__restrict__ qp) {
    /* Captured replay cannot skip a launch, so the "a block just completed" test is
     * an early return here instead of a host `if (T % cr == 0)`. */
    if (qp) {
        if (qp[4] % cr != 0) return;
        b = qp[4] / cr - 1;
        if (b < 0) return;
    }
    /* cos_t/sin_t are the BLOCK-START ROPE TABLE base, indexed by the block index:
     * the angle only depends on b, so the host writes the table once instead of one
     * pair per completed block (10,240 synchronous writes, 6.5 s of a 4k prefill). */
    const float *cosp = cos_t + (size_t)b * rot;
    const float *sinp = sin_t + (size_t)b * rot;
    extern __shared__ float pooled[];          /* [idx_dim] */
    __shared__ float red[32];
    const int t = threadIdx.x;
    float ss = 0.0f;
    for (int d = t; d < idx_dim; d += blockDim.x) {
        float m = 0.0f;
        for (int j = 0; j < cr; ++j) m += raw[(size_t)j * idx_dim + d];
        m /= (float)cr;
        pooled[d] = m;
        ss += m * m;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)idx_dim + eps);
    __syncthreads();
    for (int d = t; d < idx_dim; d += blockDim.x) pooled[d] = pooled[d] * rs * (1.0f + knorm[d]);
    __syncthreads();
    const int half = rot >> 1;
    float *out = block_k + (size_t)b * idx_dim;
    for (int d = t; d < idx_dim; d += blockDim.x) {
        if (d < rot) {
            const float other = (d < half) ? -pooled[d + half] : pooled[d - half];
            out[d] = pooled[d] * cosp[d] + other * sinp[d];
        } else {
            out[d] = pooled[d];
        }
    }
}

/* Score every complete block against the query's idx_q. One thread per block;
 * idx_q (idx_heads*idx_dim) staged in smem. scores[b] = iscale*sum_ih max(dot,0). */
__global__ void qsa_score_kernel(const float *__restrict__ block_k, const float *__restrict__ idx_q,
                                 float *__restrict__ scores, int n_complete, int idx_heads,
                                 int idx_dim, float iscale, const int *__restrict__ qp) {
    if (qp) n_complete = qp[0];      /* device scalar: host must not read qp */
    extern __shared__ float iq[];              /* [idx_heads * idx_dim] */
    for (int i = threadIdx.x; i < idx_heads * idx_dim; i += blockDim.x) iq[i] = idx_q[i];
    __syncthreads();
    // One warp per block row. The 32 lanes sweep d in strides of 32, so every
    // load is coalesced into full 128B lines; the old per-thread row walk put
    // adjacent threads idx_dim floats apart -- one line per 4B element, ~32x
    // wasted bandwidth (it measured 50.4ms per call at n_complete~2200).
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= n_complete) return;
    const float *bk = block_k + (size_t)warp * idx_dim;
    float s = 0.0f;
    for (int ih = 0; ih < idx_heads; ++ih) {
        const float *q = iq + (size_t)ih * idx_dim;
        float dot = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) dot += bk[d] * q[d];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) s += fmaxf(dot, 0.0f);
    }
    if (lane == 0) scores[warp] = s * iscale;
}

/* Batch pool: every block that completes in a full-sparse chunk in ONE launch.
 * Block j pools the cr raw rows at raw[j*cr ..] into block_k[first_block+j].
 * The caller lays raw out as the retained window slots [0, p0) (p0 = t0 % cr)
 * followed by the chunk's C raw rows at [p0, p0+C): the first block completed
 * in the chunk is then p0 old rows + cr-p0 new rows, contiguous, and every
 * later block starts at row j*cr.  Same per-block arithmetic and reduction
 * order as qsa_pool_kernel (one 256-thread block per completed block).
 */
__global__ void qsa_pool_batch_kernel(const float *__restrict__ raw,
                                      const float *__restrict__ knorm,
                                      const float *__restrict__ cos_t,
                                      const float *__restrict__ sin_t,
                                      float *__restrict__ block_k, int first_block,
                                      int nblocks, int idx_dim, int cr, int rot,
                                      float eps) {
    const int j = blockIdx.x;
    if (j >= nblocks) return;
    const int b = first_block + j;
    const float *rawp = raw + (size_t)j * cr * idx_dim;
    const float *cosp = cos_t + (size_t)b * rot;
    const float *sinp = sin_t + (size_t)b * rot;
    extern __shared__ float pooled[];          /* [idx_dim] */
    __shared__ float red[32];
    const int t = threadIdx.x;
    float ss = 0.0f;
    for (int d = t; d < idx_dim; d += blockDim.x) {
        float m = 0.0f;
        for (int k = 0; k < cr; ++k) m += rawp[(size_t)k * idx_dim + d];
        m /= (float)cr;
        pooled[d] = m;
        ss += m * m;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)idx_dim + eps);
    __syncthreads();
    for (int d = t; d < idx_dim; d += blockDim.x) pooled[d] = pooled[d] * rs * (1.0f + knorm[d]);
    __syncthreads();
    const int half = rot >> 1;
    float *out = block_k + (size_t)b * idx_dim;
    for (int d = t; d < idx_dim; d += blockDim.x) {
        if (d < rot) {
            const float other = (d < half) ? -pooled[d + half] : pooled[d - half];
            out[d] = pooled[d] * cosp[d] + other * sinp[d];
        } else {
            out[d] = pooled[d];
        }
    }
}

/* Batch score: all C queries of a sparse chunk against n_max pooled blocks in
 * ONE launch.  Grid (C, ceil(n_max/8)): blockIdx.x is the query; each CTA
 * stages that query's idx_q in shared memory and one warp per block row runs
 * the same lane loop / shfl_down reduction as qsa_score_kernel, so every
 * (query, block) score is bit-identical.  Query q sees
 * n = min(n_max, (n_base + q) / cr) blocks (n_base = t0 + 1); entries >= n are
 * left untouched, exactly as the per-token kernel does when it is launched
 * with n_complete = n (so the future blocks pooled early by the chunk are
 * never read or scored for an earlier query).
 */
__global__ void qsa_score_batch_kernel(const float *__restrict__ block_k,
                                       const float *__restrict__ idx_q,
                                       float *__restrict__ scores, int n_base,
                                       int nq, int n_max, int cr, int idx_heads,
                                       int idx_dim, float iscale) {
    const int qi = blockIdx.x;
    if (qi >= nq) return;
    int n = (n_base + qi) / cr;
    if (n > n_max) n = n_max;
    const int b0 = blockIdx.y * 8;
    if (b0 >= n) return;
    extern __shared__ float iq[];              /* [idx_heads * idx_dim] */
    const float *qrow = idx_q + (size_t)qi * idx_heads * idx_dim;
    for (int i = threadIdx.x; i < idx_heads * idx_dim; i += blockDim.x) iq[i] = qrow[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = b0 + (threadIdx.x >> 5);
    if (warp >= n) return;
    const float *bk = block_k + (size_t)warp * idx_dim;
    float s = 0.0f;
    for (int ih = 0; ih < idx_heads; ++ih) {
        const float *qp = iq + (size_t)ih * idx_dim;
        float dot = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) dot += bk[d] * qp[d];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) s += fmaxf(dot, 0.0f);
    }
    if (lane == 0) scores[(size_t)qi * n_max + warp] = s * iscale;
}

/* Save the rolling window after a batched indexer chunk.  The window slots
 * [0, cr) take the last cr raw rows of the chunk in slot order (slot = row %
 * cr): src holds the chunk's C raw rows in token order, the last cr of them
 * sit at [C-cr, C) and slot s takes row C-cr + ((s - p1) mod cr), where
 * p1 = (t0 % cr + C) % cr = T_end % cr.  Reads src and writes raw[0..cr), so
 * it is safe only after the pool launch (which still reads the old window rows
 * and the chunk rows).
 */
__global__ void qsa_idxwin_save_kernel(float *__restrict__ raw,
                                       const float *__restrict__ src, int C,
                                       int idx_dim, int cr, int p1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cr * idx_dim) return;
    const int s = i / idx_dim, d = i - s * idx_dim;
    int j = (s - p1) % cr;
    if (j < 0) j += cr;
    raw[(size_t)s * idx_dim + d] = src[(size_t)(C - cr + j) * idx_dim + d];
}

/* Top-k block selection (k <= n): iterative block argmax, selected entries set
 * to -inf so later rounds skip them; k >= n is the identity (all blocks). Ties
 * break toward the lower index. Placeholder O(k*n) single-block select — M5c
 * replaces it with a radix/bucket select once n_complete reaches 1M scale. */
__global__ void qsa_topk_kernel(float *__restrict__ scores, int *__restrict__ sel, int n, int k) {
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) sel[i] = i;
        return;
    }
    __shared__ float wval[32];
    __shared__ int widx[32];
    __shared__ int g_idx;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int nw = ((int)blockDim.x + 31) >> 5;
    for (int r = 0; r < k; ++r) {
        float lv = -3.4e38f;
        int li = -1;
        for (int i = t; i < n; i += blockDim.x) {
            if (scores[i] > lv) { lv = scores[i]; li = i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, lv, off);
            const int oi = __shfl_down_sync(0xffffffffu, li, off);
            if (ov > lv || (ov == lv && oi != -1 && (li == -1 || oi < li))) { lv = ov; li = oi; }
        }
        if (lane == 0) { wval[warp] = lv; widx[warp] = li; }
        __syncthreads();
        if (warp == 0) {
            float tv = (t < nw) ? wval[t] : -3.4e38f;
            int ti = (t < nw) ? widx[t] : -1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, tv, off);
                const int oi = __shfl_down_sync(0xffffffffu, ti, off);
                if (ov > tv || (ov == tv && oi != -1 && (ti == -1 || oi < ti))) { tv = ov; ti = oi; }
            }
            if (lane == 0) g_idx = ti;
        }
        __syncthreads();
        if (t == 0) { sel[r] = g_idx; scores[g_idx] = -3.4e38f; }
        __syncthreads();
    }
}

/* Gather the selected blocks' tokens + the partial tail into a contiguous
 * [G, n_kv*hd] K/V pair so the dense single-query attention kernel can run on
 * it unchanged. Slot g < n_sel*cr maps to sel[g/cr]*cr + g%cr; the rest is the
 * tail [tail_start, T). */
/* Row index g -> source row. Shared by both gather variants. */
__device__ __forceinline__ int qsa_src_row(int g, const int *__restrict__ sel, int n_sel,
                                           int cr, int tail_start) {
    if (g < n_sel * cr) {
        const int s = g / cr;
        return sel[s] * cr + (g - s * cr);
    }
    return tail_start + (g - n_sel * cr);
}

/* One thread per 4-float chunk, grid-stride: the previous shape gave a 2052-row
 * gather two blocks of threads, each looping 512 scalar loads twice. */
__global__ void qsa_gather_kernel(const float *__restrict__ K, const float *__restrict__ V,
                                  float *__restrict__ Kg, float *__restrict__ Vg,
                                  const int *__restrict__ sel, int n_sel, int cr,
                                  int tail_start, int G, int nkv_hd) {
    const int nv = nkv_hd >> 2;
    const long long total = (long long)G * nv;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int g = (int)(idx / nv), v = (int)(idx - (long long)g * nv);
        const int orig = qsa_src_row(g, sel, n_sel, cr, tail_start);
        const float4 ks4 = *reinterpret_cast<const float4 *>(K + (size_t)orig * nkv_hd + 4 * v);
        const float4 vs4 = *reinterpret_cast<const float4 *>(V + (size_t)orig * nkv_hd + 4 * v);
        *reinterpret_cast<float4 *>(Kg + (size_t)g * nkv_hd + 4 * v) = ks4;
        *reinterpret_cast<float4 *>(Vg + (size_t)g * nkv_hd + 4 * v) = vs4;
    }
}

/* ---- M3c.4a: MoE routing + combine kernels ---------------------------------
 * Mirror layer.cpp moe_route/moe_finish (analysis/05 §1.4).
 */

/* Router: softmax over ALL experts -> stable descending top-k (ties by lowest
 * index) -> renormalize. One block, E <= blockDim.x elements per thread pass.
 * Outputs idx_out[k] (expert ids) and wts_out[k] (renormalized weights). */
__global__ void router_topk_kernel(const float *__restrict__ logits0, int *__restrict__ idx0,
                                   float *__restrict__ wts0, int E, int k,
                                   int ld_l, int ld_i, int ld_w) {
    /* blockIdx.x is the token; with one block and zero strides this is the
     * original single-token call, unchanged. */
    const int tok = blockIdx.x;
    const float *__restrict__ logits = logits0 + (long long)tok * ld_l;
    int *__restrict__ idx_out = idx0 + (long long)tok * ld_i;
    float *__restrict__ wts_out = wts0 + (long long)tok * ld_w;
    extern __shared__ float probs[];          /* [E] */
    __shared__ float red[32];
    __shared__ float selv[32];                /* per-warp best value (top-k rounds) */
    __shared__ int seli[32];                  /* per-warp best index */
    __shared__ int sel_idx[64];
    __shared__ float sel_wts[64];
    const int t = threadIdx.x;
    /* softmax */
    float m = -3.4e38f;
    for (int i = t; i < E; i += blockDim.x) m = fmaxf(m, logits[i]);
    {   /* block max */
        const int lane = t & 31, warp = t >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tm = (t < nw) ? red[t] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_down_sync(0xffffffffu, tm, off));
            if (lane == 0) red[0] = tm;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int i = t; i < E; i += blockDim.x) {
        const float e = expf(logits[i] - m);
        probs[i] = e;
        ssum += e;
    }
    __syncthreads();
    {   /* block sum */
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int i = t; i < E; i += blockDim.x) probs[i] *= inv;
    }
    __syncthreads();
    /* top-k selection: k rounds of BLOCK-WIDE argmax (ties -> lowest index).
       Previously a single thread scanned all E experts k times (~35us/token);
       the scan and the reduce are now parallel over the block. */
    {
        const int lane2 = t & 31, warp2 = t >> 5;
        const int nw2 = ((int)blockDim.x + 31) >> 5;
        for (int s = 0; s < k; ++s) {
            float bv = -3.4e38f;
            int bi = -1;
            for (int i = t; i < E; i += blockDim.x) {
                const float v = probs[i];
                if (v > bv || (v == bv && (bi < 0 || i < bi))) { bv = v; bi = i; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
            }
            if (lane2 == 0) { selv[warp2] = bv; seli[warp2] = bi; }
            __syncthreads();
            if (warp2 == 0) {
                float v = (t < nw2) ? selv[t] : -3.4e38f;
                int ix = (t < nw2) ? seli[t] : -1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, v, off);
                    const int oi = __shfl_down_sync(0xffffffffu, ix, off);
                    if (ov > v || (ov == v && oi >= 0 && (ix < 0 || oi < ix))) { v = ov; ix = oi; }
                }
                if (t == 0) { selv[0] = v; seli[0] = ix; }
            }
            __syncthreads();
            if (t == 0) {
                sel_idx[s] = seli[0];
                sel_wts[s] = selv[0];
                probs[seli[0]] = -3.4e38f;   /* mask the winner for the next round */
            }
            __syncthreads();
        }
    }
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int s = 0; s < k; ++s) tot += sel_wts[s];
        const float inv = 1.0f / tot;
        for (int s = 0; s < k; ++s) {
            idx_out[s] = sel_idx[s];
            wts_out[s] = sel_wts[s] * inv;
        }
    }
}

/* Combine: y[d] = extra[d] + sum_i wts[i] * outs[i, d]  (extra = shared expert
 * output, or nullptr when has_extra == 0). outs [n_exp, n] stacked. */
__global__ void weighted_sum_kernel(const float *__restrict__ outs, const float *__restrict__ wts,
                                    const float *__restrict__ extra, float *__restrict__ y,
                                    int n_exp, int n, int has_extra) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float acc = has_extra ? extra[d] : 0.0f;
    for (int i = 0; i < n_exp; ++i) acc += wts[i] * outs[(size_t)i * n + d];
    y[d] = acc;
}

/* ---- dispatcher: one thread per quantized block --------------------------- */
__global__ void scoreh_dequant_kernel(const uint8_t *__restrict__ src,
                                      float *__restrict__ dst,
                                      long long n_blocks, int qtype) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const uint8_t *b = src + i * dev_block_bytes(qtype);
    float *out = dst + i * dev_block_elems(qtype);
    switch (qtype) {
        case SCOREH_F32:    deq_f32(b, out); break;
        case SCOREH_F16:    deq_f16(b, out); break;
        case SCOREH_BF16:   deq_bf16(b, out); break;
        case SCOREH_Q8_0:   deq_q8_0(b, out); break;
        case SCOREH_Q4_K:   deq_q4_k(b, out); break;
        case SCOREH_Q5_K:   deq_q5_k(b, out); break;
        case SCOREH_Q6_K:   deq_q6_k(b, out); break;
        case SCOREH_IQ4_NL: deq_iq4_nl(b, out); break;
        case SCOREH_IQ4_XS: deq_iq4_xs(b, out); break;
        default: break;  /* unreachable: host validates qtype before launch */
    }
}

/* ---- host side ------------------------------------------------------------- */
static thread_local char t_err[256] = "";

/* Stream-ordered pool allocator: ~µs regardless of size class (the V1 forward
 * allocates ~2000 varying-size buffers per token; plain cudaMalloc costs
 * ~0.5-5ms per cold size and dominated the profile). Semantically equivalent
 * for our synchronous wrappers (default stream). */
static inline cudaError_t sh_malloc(void **p, size_t n) { return cudaMallocAsync(p, n, 0); }
static inline void sh_free(void *p) { cudaFreeAsync(p, 0); }

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(t_err, sizeof(t_err), fmt, ap);
    va_end(ap);
}

const char *scoreh_last_error(void) { return t_err; }

static int launch_async(const char *what) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { set_err("%s launch: %s", what, cudaGetErrorString(err)); return 1; }
    return 0;
}

int scoreh_qsa_prep_dev(const long long *pos_dev, int *qp, int cr, int top_k) {
    t_err[0] = '\0';
    if (!pos_dev || !qp || cr <= 0 || top_k <= 0) { set_err("qsa_prep: bad args"); return 1; }
    qsa_prep_kernel<<<1, 32, 0, g_stream>>>(pos_dev, qp, cr, top_k);
    return launch_async("qsa_prep");
}

int scoreh_idxwin_store_dev(void *win, const int *qp, const float *src, int idx_dim, int cr) {
    t_err[0] = '\0';
    if (!win || !qp || !src || idx_dim <= 0 || cr <= 0) { set_err("idxwin_store: bad args"); return 1; }
    idxwin_store_kernel<<<(unsigned)((idx_dim + 127) / 128), 128, 0, g_stream>>>(
        (char *)win, qp, src, idx_dim, cr);
    return launch_async("idxwin_store");
}

/* Chunk form of gate_scale + weighted_sum: one launch for C tokens. Each token
 * owns its shared-expert row, its scalar gate and its k routed slabs; nothing is
 * reduced across tokens. */
__global__ void moe_epilogue_nc_kernel(const float *__restrict__ sh_out,
                                       const float *__restrict__ sh_raw,
                                       const float *__restrict__ outs,
                                       const float *__restrict__ wts,
                                       float *__restrict__ y, int C, int n_exp, int n) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)C * n) return;
    const int tok = (int)(idx / n);
    const int d = (int)(idx - (long long)tok * n);
    const float s = 1.0f / (1.0f + expf(-sh_raw[tok]));
    float acc = s * sh_out[(long long)tok * n + d];
    const float *w = wts + (long long)tok * n_exp;
    const float *o = outs + (long long)tok * n_exp * n + d;
    for (int i = 0; i < n_exp; ++i) acc += w[i] * o[(long long)i * n];
    y[(long long)tok * n + d] = acc;
}

int scoreh_moe_epilogue_nc_dev(const float *sh_out, const float *sh_raw,
                               const float *outs, const float *wts,
                               float *y, int C, int n_exp, int n) {
    t_err[0] = '\0';
    if (!sh_out || !sh_raw || !outs || !wts || !y || C <= 0 || n_exp <= 0 || n <= 0) {
        set_err("moe_epilogue_nc: bad args");
        return 1;
    }
    const long long total = (long long)C * n;
    moe_epilogue_nc_kernel<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>(
        sh_out, sh_raw, outs, wts, y, C, n_exp, n);
    return launch_async("moe_epilogue_nc");
}

const char *scoreh_build_info(void) {
    static char info[128];
    if (info[0] == '\0') {
        /* CUDA_VERSION = major*1000 + minor*10 (e.g. 12060 = 12.6, 13030 = 13.3) */
        snprintf(info, sizeof(info), "ScoreH 0.1.0 cuda%d.%d",
                 CUDA_VERSION / 1000, (CUDA_VERSION / 10) % 100);
    }
    return info;
}

int scoreh_block_bytes(int qtype) {
    switch (qtype) {
        case SCOREH_F32: return 4;
        case SCOREH_F16: case SCOREH_BF16: return 2;
        case SCOREH_Q8_0: return 34;
        case SCOREH_Q4_K: return 144;
        case SCOREH_Q5_K: return 176;
        case SCOREH_Q6_K: return 210;
        case SCOREH_IQ4_NL: return 18;
        case SCOREH_IQ4_XS: return 136;
        default: return 0;
    }
}

int scoreh_block_elems(int qtype) {
    switch (qtype) {
        case SCOREH_F32: case SCOREH_F16: case SCOREH_BF16: return 1;
        case SCOREH_Q8_0: case SCOREH_IQ4_NL: return 32;
        case SCOREH_Q4_K: case SCOREH_Q5_K: case SCOREH_Q6_K: case SCOREH_IQ4_XS: return 256;
        default: return 0;
    }
}

int scoreh_dequant(const void *src, float *dst, long long n_blocks, int qtype) {
    t_err[0] = '\0';
    if (!src || !dst) { set_err("scoreh_dequant: null pointer"); return 1; }
    if (n_blocks < 0) { set_err("scoreh_dequant: negative n_blocks"); return 1; }
    if (n_blocks == 0) return 0;
    const int ts = scoreh_block_bytes(qtype);
    const int bs = scoreh_block_elems(qtype);
    if (!ts || !bs) { set_err("scoreh_dequant: unsupported qtype %d", qtype); return 2; }

    uint8_t *d_src = NULL;
    float *d_dst = NULL;
    int rc = 0;
    cudaError_t err = sh_malloc((void **)&d_src, (size_t)n_blocks * ts);
    if (err != cudaSuccess) { set_err("cudaMalloc src: %s", cudaGetErrorString(err)); return 3; }
    err = cudaMemcpy(d_src, src, (size_t)n_blocks * ts, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("cudaMemcpy H2D: %s", cudaGetErrorString(err)); rc = 4; }
    if (rc == 0) {
        err = sh_malloc((void **)&d_dst, (size_t)n_blocks * bs * sizeof(float));
        if (err != cudaSuccess) { set_err("cudaMalloc dst: %s", cudaGetErrorString(err)); rc = 5; }
    }
    if (rc == 0) {
        const int threads = 256;
        const unsigned blocks = (unsigned)((n_blocks + threads - 1) / threads);
        scoreh_dequant_kernel<<<blocks, threads, 0, g_stream>>>(d_src, d_dst, n_blocks, qtype);
        err = cudaGetLastError();
        if (err != cudaSuccess) { set_err("kernel launch: %s", cudaGetErrorString(err)); rc = 6; }
    }
    if (rc == 0) {
        err = cudaMemcpy(dst, d_dst, (size_t)n_blocks * bs * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("cudaMemcpy D2H: %s", cudaGetErrorString(err)); rc = 7; }
    }
    if (d_dst) sh_free(d_dst);
    if (d_src) sh_free(d_src);
    if (rc != 0) cudaGetLastError();  /* clear sticky errors so later calls work */
    return rc;
}

/* ---- M3b host: fused dequant GEMV (device pointers, synchronous) ----------- */
static const int GEMV_THREADS = 256;          /* 8 warps -> 8 columns per block */
static const int GEMV_COLS = GEMV_THREADS / 32;

int scoreh_gemv_q(const void *dW, const float *dx, float *dy,
                  long long K, long long N, int qtype) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy) { set_err("scoreh_gemv_q: null pointer"); return 1; }
    if (K <= 0 || N <= 0 || (K % 256) != 0) {
        set_err("scoreh_gemv_q: K must be > 0 and a multiple of 256"); return 2;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K &&
        qtype != SCOREH_Q6_K) {
        set_err("scoreh_gemv_q: qtype %d not supported (IQ4_XS/Q4_K/Q5_K/Q6_K)", qtype); return 3;
    }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("scoreh_gemv_q: K too large for default smem"); return 4; }
    const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const uint8_t *W = (const uint8_t *)dW;
    switch (qtype) {
        case SCOREH_IQ4_XS:
            gemv_q_kernel<SCOREH_IQ4_XS><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
        case SCOREH_Q4_K:
            gemv_q_kernel<SCOREH_Q4_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
        case SCOREH_Q6_K:
            gemv_q_kernel<SCOREH_Q6_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
        default:
            gemv_q_kernel<SCOREH_Q5_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { set_err("scoreh_gemv_q launch: %s", cudaGetErrorString(err)); return 5; }
    err = cudaStreamSynchronize(0);
    if (err != cudaSuccess) { set_err("scoreh_gemv_q sync: %s", cudaGetErrorString(err)); return 6; }
    return 0;
}

int scoreh_gemv_f32(const float *dW, const float *dx, float *dy, long long K, long long N) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy) { set_err("scoreh_gemv_f32: null pointer"); return 1; }
    if (K <= 0 || N <= 0) { set_err("scoreh_gemv_f32: K and N must be > 0"); return 2; }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("scoreh_gemv_f32: K too large for default smem"); return 3; }
    if (N <= 1024) {
        gemv_f32_block_kernel<<<(unsigned)N, GEMV_THREADS, smem, g_stream>>>(dW, dx, dy, (int)K, (int)N, 1, 0, 0);
    } else {
        const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
        gemv_f32_kernel<<<blocks, GEMV_THREADS, smem, g_stream>>>(dW, dx, dy, (int)K, (int)N);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { set_err("scoreh_gemv_f32 launch: %s", cudaGetErrorString(err)); return 4; }
    err = cudaStreamSynchronize(0);
    if (err != cudaSuccess) { set_err("scoreh_gemv_f32 sync: %s", cudaGetErrorString(err)); return 5; }
    return 0;
}

/* ---- host-pointer convenience wrappers (transfers managed internally) ------ */
int scoreh_gemv_q_host(const void *W, const float *x, float *y,
                       long long K, long long N, int qtype) {
    t_err[0] = '\0';
    if (!W || !x || !y) { set_err("scoreh_gemv_q_host: null pointer"); return 1; }
    if (K <= 0 || N <= 0 || (K % 256) != 0) {
        set_err("scoreh_gemv_q_host: K must be > 0 and a multiple of 256"); return 2;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K &&
        qtype != SCOREH_Q6_K) {
        set_err("scoreh_gemv_q_host: qtype %d not supported", qtype); return 3;
    }
    const int BB = scoreh_block_bytes(qtype);
    uint8_t *dW = NULL; float *dx = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dW, (size_t)N * (size_t)(K >> 8) * BB);
    if (err != cudaSuccess) { set_err("gemv_q_host malloc W: %s", cudaGetErrorString(err)); return 4; }
    err = cudaMemcpy(dW, W, (size_t)N * (size_t)(K >> 8) * BB, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("gemv_q_host copy W: %s", cudaGetErrorString(err)); sh_free(dW); return 5; }
    err = sh_malloc((void **)&dx, (size_t)K * sizeof(float));
    if (err == cudaSuccess) err = cudaMemcpy(dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("gemv_q_host copy x: %s", cudaGetErrorString(err)); sh_free(dW); sh_free(dx); return 6; }
    err = sh_malloc((void **)&dy, (size_t)N * sizeof(float));
    if (err != cudaSuccess) { set_err("gemv_q_host malloc y: %s", cudaGetErrorString(err)); sh_free(dW); sh_free(dx); return 7; }
    const int rc = scoreh_gemv_q(dW, dx, dy, K, N, qtype);
    if (rc == 0) {
        err = cudaMemcpy(y, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("gemv_q_host copy y: %s", cudaGetErrorString(err)); }
    }
    sh_free(dW); sh_free(dx); sh_free(dy);
    return rc != 0 ? rc : 0;
}

int scoreh_gemv_f32_host(const float *W, const float *x, float *y, long long K, long long N) {
    t_err[0] = '\0';
    if (!W || !x || !y) { set_err("scoreh_gemv_f32_host: null pointer"); return 1; }
    if (K <= 0 || N <= 0) { set_err("scoreh_gemv_f32_host: K and N must be > 0"); return 2; }
    float *dW = NULL, *dx = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dW, (size_t)K * N * sizeof(float));
    if (err != cudaSuccess) { set_err("gemv_f32_host malloc W: %s", cudaGetErrorString(err)); return 3; }
    err = cudaMemcpy(dW, W, (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("gemv_f32_host copy W: %s", cudaGetErrorString(err)); sh_free(dW); return 4; }
    err = sh_malloc((void **)&dx, (size_t)K * sizeof(float));
    if (err == cudaSuccess) err = cudaMemcpy(dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("gemv_f32_host copy x: %s", cudaGetErrorString(err)); sh_free(dW); sh_free(dx); return 5; }
    err = sh_malloc((void **)&dy, (size_t)N * sizeof(float));
    if (err != cudaSuccess) { set_err("gemv_f32_host malloc y: %s", cudaGetErrorString(err)); sh_free(dW); sh_free(dx); return 6; }
    const int rc = scoreh_gemv_f32(dW, dx, dy, K, N);
    if (rc == 0) {
        err = cudaMemcpy(y, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("gemv_f32_host copy y: %s", cudaGetErrorString(err)); }
    }
    sh_free(dW); sh_free(dx); sh_free(dy);
    return rc != 0 ? rc : 0;
}

/* ---- M3c.1 host wrappers (host pointers, synchronous) ---------------------- */
static int launch_check(const char *what) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { set_err("%s launch: %s", what, cudaGetErrorString(err)); return 1; }
    err = cudaStreamSynchronize(0);
    if (err != cudaSuccess) { set_err("%s sync: %s", what, cudaGetErrorString(err)); return 2; }
    return 0;
}

int scoreh_hc_norm(const float *streams, const float *gamma, float *xn,
                   int hc, int hidden, float eps) {
    t_err[0] = '\0';
    if (!streams || !gamma || !xn || hc <= 0 || hidden <= 0) { set_err("scoreh_hc_norm: bad args"); return 1; }
    const size_t n = (size_t)hc * hidden * 4;
    float *ds = NULL, *dg = NULL, *dx = NULL;
    cudaError_t err = sh_malloc((void **)&ds, n);
    if (err != cudaSuccess) { set_err("hc_norm malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(ds, streams, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dg, n);
    if (err == cudaSuccess) err = cudaMemcpy(dg, gamma, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dx, n);
    if (err != cudaSuccess) { set_err("hc_norm copy: %s", cudaGetErrorString(err)); sh_free(ds); sh_free(dg); sh_free(dx); return 3; }
    hc_norm_kernel<<<hc, 1024, 0, g_stream>>>(ds, dg, dx, hidden, eps, hc);
    const int rc = launch_check("hc_norm");
    if (rc == 0) {
        err = cudaMemcpy(xn, dx, n, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("hc_norm copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(ds); sh_free(dg); sh_free(dx);
    return rc;
}

int scoreh_hc_mix(const float *xn, const float *gate, float *x, int hc, int hidden) {
    t_err[0] = '\0';
    if (!xn || !gate || !x || hc <= 0 || hidden <= 0) { set_err("scoreh_hc_mix: bad args"); return 1; }
    const size_t n = (size_t)hc * hidden * 4;
    float *dxn = NULL, *dg = NULL, *dx = NULL;
    cudaError_t err = sh_malloc((void **)&dxn, n);
    if (err != cudaSuccess) { set_err("hc_mix malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dxn, xn, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dg, n);
    if (err == cudaSuccess) err = cudaMemcpy(dg, gate, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dx, (size_t)hidden * 4);
    if (err != cudaSuccess) { set_err("hc_mix copy: %s", cudaGetErrorString(err)); sh_free(dxn); sh_free(dg); sh_free(dx); return 3; }
    const unsigned blocks = (unsigned)((hidden + 255) / 256);
    hc_mix_kernel<<<blocks, 256, 0, g_stream>>>(dxn, dg, dx, hc, hidden);
    const int rc = launch_check("hc_mix");
    if (rc == 0) {
        err = cudaMemcpy(x, dx, (size_t)hidden * 4, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("hc_mix copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dxn); sh_free(dg); sh_free(dx);
    return rc;
}

int scoreh_hc_write(float *streams, const float *y, const float *w, int hc, int hidden) {
    t_err[0] = '\0';
    if (!streams || !y || !w || hc <= 0 || hidden <= 0) { set_err("scoreh_hc_write: bad args"); return 1; }
    const size_t n = (size_t)hc * hidden * 4;
    float *ds = NULL, *dy = NULL, *dw = NULL;
    cudaError_t err = sh_malloc((void **)&ds, n);
    if (err != cudaSuccess) { set_err("hc_write malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(ds, streams, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, (size_t)hidden * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dy, y, (size_t)hidden * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dw, (size_t)hc * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dw, w, (size_t)hc * 4, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("hc_write copy: %s", cudaGetErrorString(err)); sh_free(ds); sh_free(dy); sh_free(dw); return 3; }
    const int total = hc * hidden;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    hc_write_kernel<<<blocks, 256, 0, g_stream>>>(ds, dy, dw, hc, hidden);
    const int rc = launch_check("hc_write");
    if (rc == 0) {
        err = cudaMemcpy(streams, ds, n, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("hc_write copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(ds); sh_free(dy); sh_free(dw);
    return rc;
}

int scoreh_act(const float *x, float *y, int n, int act) {
    t_err[0] = '\0';
    if (!x || !y || n <= 0 || (act != 0 && act != 1)) { set_err("scoreh_act: bad args"); return 1; }
    float *dx = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dx, (size_t)n * 4);
    if (err != cudaSuccess) { set_err("act malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dx, x, (size_t)n * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, (size_t)n * 4);
    if (err != cudaSuccess) { set_err("act copy: %s", cudaGetErrorString(err)); sh_free(dx); sh_free(dy); return 3; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    act_kernel<<<blocks, 256, 0, g_stream>>>(dx, dy, n, act, 1.0f);
    const int rc = launch_check("act");
    if (rc == 0) {
        err = cudaMemcpy(y, dy, (size_t)n * 4, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("act copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dx); sh_free(dy);
    return rc;
}

int scoreh_gdn_out_norm(const float *o, const float *z, const float *norm_w, float *y,
                        int heads, int hd, float eps) {
    t_err[0] = '\0';
    if (!o || !z || !norm_w || !y || heads <= 0 || hd <= 0) { set_err("scoreh_gdn_out_norm: bad args"); return 1; }
    const size_t n = (size_t)heads * hd;
    float *do_ = NULL, *dz = NULL, *dw = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&do_, n * 4);
    if (err != cudaSuccess) { set_err("gdn_out_norm malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(do_, o, n * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dz, n * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dz, z, n * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dw, (size_t)hd * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dw, norm_w, (size_t)hd * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, n * 4);
    if (err != cudaSuccess) { set_err("gdn_out_norm copy: %s", cudaGetErrorString(err)); sh_free(do_); sh_free(dz); sh_free(dw); sh_free(dy); return 3; }
    gdn_out_norm_kernel<<<heads, hd, 0, g_stream>>>(do_, dz, dw, dy, heads, hd, eps);
    const int rc = launch_check("gdn_out_norm");
    if (rc == 0) {
        err = cudaMemcpy(y, dy, n * 4, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("gdn_out_norm copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(do_); sh_free(dz); sh_free(dw); sh_free(dy);
    return rc;
}

/* ---- M3c.2 host wrappers --------------------------------------------------- */
int scoreh_gdn_conv(const float *hist, const float *qkv_new, const float *w,
                    float *out, float *hist_new, int C, int taps) {
    t_err[0] = '\0';
    if (!hist || !qkv_new || !w || !out || !hist_new || C <= 0 || taps <= 1) {
        set_err("scoreh_gdn_conv: bad args"); return 1;
    }
    const size_t nh = (size_t)(taps - 1) * C * 4;
    float *dh = NULL, *dn = NULL, *dw = NULL, *do_ = NULL, *dh_new = NULL;
    cudaError_t err = sh_malloc((void **)&dh, nh);
    if (err != cudaSuccess) { set_err("gdn_conv malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dh, hist, nh, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dn, (size_t)C * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dn, qkv_new, (size_t)C * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dw, (size_t)C * taps * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dw, w, (size_t)C * taps * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&do_, (size_t)C * 4);
    if (err == cudaSuccess) err = sh_malloc((void **)&dh_new, nh);
    if (err != cudaSuccess) { set_err("gdn_conv copy: %s", cudaGetErrorString(err)); sh_free(dh); sh_free(dn); sh_free(dw); sh_free(do_); sh_free(dh_new); return 3; }
    const unsigned blocks = (unsigned)((C + 255) / 256);
    gdn_conv_kernel<<<blocks, 256, 0, g_stream>>>(dh, dn, dw, do_, dh_new, C, taps);
    const int rc = launch_check("gdn_conv");
    if (rc == 0) {
        err = cudaMemcpy(out, do_, (size_t)C * 4, cudaMemcpyDeviceToHost);
        if (err == cudaSuccess) err = cudaMemcpy(hist_new, dh_new, nh, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("gdn_conv copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dh); sh_free(dn); sh_free(dw); sh_free(do_); sh_free(dh_new);
    return rc;
}

int scoreh_l2norm(const float *x, float *out, int rows, int cols, float eps, float scale) {
    t_err[0] = '\0';
    if (!x || !out || rows <= 0 || cols <= 0) { set_err("scoreh_l2norm: bad args"); return 1; }
    const size_t n = (size_t)rows * cols * 4;
    float *dx = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dx, n);
    if (err != cudaSuccess) { set_err("l2norm malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dx, x, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, n);
    if (err != cudaSuccess) { set_err("l2norm copy: %s", cudaGetErrorString(err)); sh_free(dx); sh_free(dy); return 3; }
    l2norm_kernel<<<rows, 128, 0, g_stream>>>(dx, dy, rows, cols, eps, scale);
    const int rc = launch_check("l2norm");
    if (rc == 0) {
        err = cudaMemcpy(out, dy, n, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("l2norm copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dx); sh_free(dy);
    return rc;
}

int scoreh_gdn_step(float *state, const float *q, const float *k, const float *v,
                    const float *gexp, const float *beta, float *o_out,
                    int NV, int NK, int S) {
    t_err[0] = '\0';
    if (!state || !q || !k || !v || !gexp || !beta || !o_out) { set_err("scoreh_gdn_step: null"); return 1; }
    if (NV <= 0 || NK <= 0 || S <= 0 || S > 128) { set_err("scoreh_gdn_step: bad dims (S<=128)"); return 2; }
    const size_t nst = (size_t)NV * S * S * 4;
    const size_t nq = (size_t)NK * S * 4;
    const size_t nv_ = (size_t)NV * S * 4;
    const size_t ngb = (size_t)NV * 4;
    float *dst = NULL, *dq = NULL, *dk = NULL, *dv = NULL, *dg = NULL, *db = NULL, *do_ = NULL;
    cudaError_t err = sh_malloc((void **)&dst, nst);
    if (err != cudaSuccess) { set_err("gdn_step malloc state: %s", cudaGetErrorString(err)); return 3; }
    err = cudaMemcpy(dst, state, nst, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dq, nq);
    if (err == cudaSuccess) err = cudaMemcpy(dq, q, nq, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dk, nq);
    if (err == cudaSuccess) err = cudaMemcpy(dk, k, nq, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dv, nv_);
    if (err == cudaSuccess) err = cudaMemcpy(dv, v, nv_, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dg, ngb);
    if (err == cudaSuccess) err = cudaMemcpy(dg, gexp, ngb, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&db, ngb);
    if (err == cudaSuccess) err = cudaMemcpy(db, beta, ngb, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&do_, nv_);
    if (err != cudaSuccess) { set_err("gdn_step copy: %s", cudaGetErrorString(err)); goto cleanup; }
    gdn_step_kernel<<<NV, S, 0, g_stream>>>(dst, dq, dk, dv, dg, db, do_, NV, NK, S);
    {
        const int rc0 = launch_check("gdn_step");
        if (rc0 == 0) {
            err = cudaMemcpy(state, dst, nst, cudaMemcpyDeviceToHost);
            if (err == cudaSuccess) err = cudaMemcpy(o_out, do_, nv_, cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) { set_err("gdn_step copy out: %s", cudaGetErrorString(err)); }
        }
        sh_free(dst); sh_free(dq); sh_free(dk); sh_free(dv); sh_free(dg); sh_free(db); sh_free(do_);
        return rc0;
    }
cleanup:
    sh_free(dst); sh_free(dq); sh_free(dk); sh_free(dv); sh_free(dg); sh_free(db); sh_free(do_);
    return 4;
}

/* ---- M3c.3 host wrappers --------------------------------------------------- */
int scoreh_norm_rope(const float *x, const float *w, const float *cos_t, const float *sin_t,
                     float *y, int rows, int cols, int x_stride, int rot, float eps, int plus_one) {
    t_err[0] = '\0';
    if (!x || !w || !cos_t || !sin_t || !y || rows <= 0 || cols <= 0 || x_stride < cols || rot <= 0) {
        set_err("scoreh_norm_rope: bad args"); return 1;
    }
    const size_t nx = (size_t)rows * x_stride * 4;
    const size_t ny = (size_t)rows * cols * 4;
    float *dx = NULL, *dw = NULL, *dc = NULL, *ds = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dx, nx);
    if (err != cudaSuccess) { set_err("norm_rope malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dx, x, nx, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dw, (size_t)cols * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dw, w, (size_t)cols * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dc, (size_t)rot * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dc, cos_t, (size_t)rot * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&ds, (size_t)rot * 4);
    if (err == cudaSuccess) err = cudaMemcpy(ds, sin_t, (size_t)rot * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, ny);
    if (err != cudaSuccess) { set_err("norm_rope copy: %s", cudaGetErrorString(err)); sh_free(dx); sh_free(dw); sh_free(dc); sh_free(ds); sh_free(dy); return 3; }
    norm_rope_kernel<<<rows, 256, (size_t)cols * 4, g_stream>>>(dx, dw, dc, ds, dy, rows, cols, x_stride, rot, eps, plus_one);
    const int rc = launch_check("norm_rope");
    if (rc == 0) {
        err = cudaMemcpy(y, dy, ny, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("norm_rope copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dx); sh_free(dw); sh_free(dc); sh_free(ds); sh_free(dy);
    return rc;
}

int scoreh_attention(const float *q, const float *K, const float *V, float *out,
                     int T, int n_head, int n_kv, int hd, float scale) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || T <= 0 || n_head <= 0 || n_kv <= 0 || hd <= 0) {
        set_err("scoreh_attention: bad args"); return 1;
    }
    if (T > 12288) { set_err("scoreh_attention: T > 12288 needs flash tiling (M5)"); return 2; }
    const size_t nq = (size_t)n_head * hd * 4;
    const size_t nkv = (size_t)T * n_kv * hd * 4;
    float *dq = NULL, *dK = NULL, *dV = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dq, nq);
    if (err != cudaSuccess) { set_err("attention malloc: %s", cudaGetErrorString(err)); return 3; }
    err = cudaMemcpy(dq, q, nq, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dK, nkv);
    if (err == cudaSuccess) err = cudaMemcpy(dK, K, nkv, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dV, nkv);
    if (err == cudaSuccess) err = cudaMemcpy(dV, V, nkv, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, nq);
    if (err != cudaSuccess) { set_err("attention copy: %s", cudaGetErrorString(err)); sh_free(dq); sh_free(dK); sh_free(dV); sh_free(dy); return 4; }
    attention_kernel<float><<<n_head, 256, (size_t)T * 4, g_stream>>>(dq, dK, dV, dy, T, n_head, n_kv, hd, scale);
    const int rc = launch_check("attention");
    if (rc == 0) {
        err = cudaMemcpy(out, dy, nq, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("attention copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dq); sh_free(dK); sh_free(dV); sh_free(dy);
    return rc;
}

int scoreh_gate_mul(const float *attn, const float *qkv, float *y,
                    int n_head, int hd, int qkv_stride) {
    t_err[0] = '\0';
    if (!attn || !qkv || !y || n_head <= 0 || hd <= 0 || qkv_stride < 2 * hd) {
        set_err("scoreh_gate_mul: bad args"); return 1;
    }
    const int n = n_head * hd;
    const size_t na = (size_t)n * 4;
    const size_t nq = (size_t)n_head * qkv_stride * 4;
    float *da = NULL, *dq = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&da, na);
    if (err != cudaSuccess) { set_err("gate_mul malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(da, attn, na, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dq, nq);
    if (err == cudaSuccess) err = cudaMemcpy(dq, qkv, nq, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, na);
    if (err != cudaSuccess) { set_err("gate_mul copy: %s", cudaGetErrorString(err)); sh_free(da); sh_free(dq); sh_free(dy); return 3; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    gate_mul_kernel<<<blocks, 256, 0, g_stream>>>(da, dq, dy, n_head, hd, qkv_stride);
    const int rc = launch_check("gate_mul");
    if (rc == 0) {
        err = cudaMemcpy(y, dy, na, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("gate_mul copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(da); sh_free(dq); sh_free(dy);
    return rc;
}

/* ---- M5a: VRAM budget manager + device-resident weight GEMV ----------------
 * The dev box has ONE GPU shared with the the reference engine engine (which serves the
 * development agent). ScoreH therefore needs a VRAM budget: query free memory
 * before any large allocation, and pick resident (dedicated GPU) vs streaming
 * (host-pointer V1, small footprint) accordingly.
 */
int scoreh_vram_info(long long *free_bytes, long long *total_bytes) {
    t_err[0] = '\0';
    size_t fb = 0, tb = 0;
    cudaError_t err = cudaMemGetInfo(&fb, &tb);
    if (err != cudaSuccess) { set_err("vram_info: %s", cudaGetErrorString(err)); return 1; }
    if (free_bytes) *free_bytes = (long long)fb;
    if (total_bytes) *total_bytes = (long long)tb;
    return 0;
}

long long scoreh_vram_alloc(long long bytes) {
    t_err[0] = '\0';
    if (bytes <= 0) { set_err("vram_alloc: bad size"); return 0; }
    void *p = NULL;
    cudaError_t err = cudaMalloc(&p, (size_t)bytes);
    if (err != cudaSuccess) { set_err("vram_alloc: %s", cudaGetErrorString(err)); return 0; }
    return (long long)(uintptr_t)p;
}

/* ---- tensor-core GEMM over a repacked (SoA) Q8_0 matrix --------------------
 * `qs` is int8[rows][nblk][32], `ds` is half[rows][nblk]; every 32-quant block is
 * 16-byte aligned, so it is two int4 loads and the scale is read once per block
 * instead of once per element. v1 read the interleaved on-disk layout (34-byte
 * stride), could not widen it, and sat at a flat 0.11 ms whatever the shape.
 *
 * Four blocks per stage, so one barrier pair covers 128 k-values.
 */
#define T3_BM 64
#define T3_BN 32
#define T3_NKB 4
#define T3_BK (32 * T3_NKB)
#define T3_AS (T3_BK + 8)
#define T3_BS (T3_BN + 8)
#define T3_THREADS 256

__global__ void __launch_bounds__(T3_THREADS)
gemm_q8t_tc_kernel(const int8_t *__restrict__ qs, const __half *__restrict__ ds,
                   const float *__restrict__ X, float *__restrict__ Y,
                   int K, int N, int ncols) {
    using namespace nvcuda;
    __shared__ __half sA[T3_BM * T3_AS];
    __shared__ __half sB[T3_BK * T3_BS];
    __shared__ float sC[T3_BM * T3_BN];

    const int nblk = K >> 5;
    const int m0 = blockIdx.x * T3_BM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp & 3) * 16;
    const int wn = (warp >> 2) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < K; k0 += T3_BK) {
        const int b0 = k0 >> 5;
        /* one thread per (row, block): one scale load + two int4 quant loads */
        for (int i = tid; i < T3_BM * T3_NKB; i += T3_THREADS) {
            const int r = i >> 2, b = i & 3;
            const int row = m0 + r, blk = b0 + b;
            __half *dst = &sA[r * T3_AS + b * 32];
            if (row < N && blk < nblk) {
                const long long base = (long long)row * nblk + blk;
                const float d = __half2float(ds[base]);
                const int8_t *q = qs + base * 32;
                const int4 lo = *reinterpret_cast<const int4 *>(q);
                const int4 hi = *reinterpret_cast<const int4 *>(q + 16);
                int v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                int8_t *o = reinterpret_cast<int8_t *>(v);
#pragma unroll
                for (int e = 0; e < 32; ++e) dst[e] = __float2half(d * (float)o[e]);
            } else {
#pragma unroll
                for (int e = 0; e < 32; ++e) dst[e] = __float2half(0.0f);
            }
        }
        for (int i = tid; i < T3_BK * T3_BN; i += T3_THREADS) {
            const int e = i >> 5, c = i & 31;
            const int k = k0 + e;
            sB[e * T3_BS + c] = (c < ncols && k < K)
                ? __float2half(X[(long long)c * K + k]) : __float2half(0.0f);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T3_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, sA + wm * T3_AS + kk, T3_AS);
            wmma::load_matrix_sync(fb, sB + kk * T3_BS + wn, T3_BS);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(sC + wm * T3_BN + wn, acc, T3_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < T3_BM * T3_BN; i += T3_THREADS) {
        const int r = i >> 5, c = i & 31;
        const int row = m0 + r, tok = blockIdx.y * T3_BN + c;
        if (row < N && tok < ncols) Y[(long long)tok * N + row] = sC[i];
    }
}

int scoreh_gemm_q8t_tc_dev(const void *qs, const void *ds, const float *x,
                           float *y, int K, int N, int ncols) {
    t_err[0] = '\0';
    if (!qs || !ds || !x || !y || K <= 0 || N <= 0 || ncols <= 0 ||
        ncols > T3_BN || (K & 31)) {
        set_err("gemm_q8t_tc: bad args (K multiple of 32, 1 <= ncols <= 32)");
        return 1;
    }
    dim3 grid((unsigned)((N + T3_BM - 1) / T3_BM),
              (unsigned)((ncols + T3_BN - 1) / T3_BN));
    gemm_q8t_tc_kernel<<<grid, T3_THREADS, 0, g_stream>>>(
        (const int8_t *)qs, (const __half *)ds, x, y, K, N, ncols);
    return launch_async("gemm_q8t_tc");
}

int scoreh_vram_write(long long dev_ptr, const void *host, long long bytes) {
    t_err[0] = '\0';
    if (!host || bytes <= 0) { set_err("vram_write: bad args"); return 1; }
    cudaError_t err = cudaMemcpy((void *)(uintptr_t)dev_ptr, host, (size_t)bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { set_err("vram_write: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

int scoreh_vram_read(void *host, long long dev_ptr, long long bytes) {
    t_err[0] = '\0';
    if (!host || bytes <= 0) { set_err("vram_read: bad args"); return 1; }
    cudaError_t err = cudaMemcpy(host, (void *)(uintptr_t)dev_ptr, (size_t)bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) { set_err("vram_read: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

void scoreh_vram_free(long long dev_ptr) {
    sh_free((void *)(uintptr_t)dev_ptr);
}

/* Return unused stream-ordered-pool memory to the OS. The async allocator
 * retains freed blocks for reuse, which cudaMemGetInfo still counts as used —
 * on a shared GPU (the reference engine coexistence) that retention looks like a leak and
 * can starve the other engine. Call after releasing ScoreH's buffers. */
int scoreh_vram_trim() {
    t_err[0] = '\0';
    cudaMemPool_t pool;
    cudaError_t err = cudaDeviceGetDefaultMemPool(&pool, 0);
    if (err != cudaSuccess) { set_err("vram_trim pool: %s", cudaGetErrorString(err)); return 1; }
    err = cudaMemPoolTrimTo(pool, 0);
    if (err != cudaSuccess) { set_err("vram_trim: %s", cudaGetErrorString(err)); return 2; }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { set_err("vram_trim sync: %s", cudaGetErrorString(err)); return 3; }
    return 0;
}

/* Mapped pinned host memory for the KV overflow tier (P1b). The host pointer is
 * kept by Python; the device pointer is what the existing KV store / gather
 * kernels receive. UVA normally makes the two equal, but ask the runtime. */
long long scoreh_host_alloc(long long bytes) {
    t_err[0] = '\0';
    if (bytes <= 0) { set_err("host_alloc: bad size"); return 0; }
    void *p = NULL;
    cudaError_t err = cudaHostAlloc(&p, (size_t)bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) { set_err("host_alloc: %s", cudaGetErrorString(err)); return 0; }
    return (long long)(uintptr_t)p;
}

long long scoreh_host_devptr(long long host_ptr) {
    t_err[0] = '\0';
    if (!host_ptr) { set_err("host_devptr: null"); return 0; }
    void *d = NULL;
    cudaError_t err = cudaHostGetDevicePointer(&d, (void *)(uintptr_t)host_ptr, 0);
    if (err != cudaSuccess) { set_err("host_devptr: %s", cudaGetErrorString(err)); return 0; }
    return (long long)(uintptr_t)d;
}

int scoreh_host_free(long long host_ptr) {
    t_err[0] = '\0';
    if (!host_ptr) { set_err("host_free: null"); return 1; }
    cudaError_t err = cudaFreeHost((void *)(uintptr_t)host_ptr);
    if (err != cudaSuccess) { set_err("host_free: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

/* Device-resident-weight GEMV: W already in VRAM (scoreh_vram_alloc+write);
 * x/y are HOST pointers (activations are small — the win is skipping the W
 * transfer, which dominates V1's per-call traffic). Same kernels, same error
 * contract. */
int scoreh_gemv_q_devw(long long dW, const float *x, float *y,
                       long long K, long long N, int qtype) {
    t_err[0] = '\0';
    if (!dW || !x || !y) { set_err("scoreh_gemv_q_devw: null"); return 1; }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K) {
        set_err("scoreh_gemv_q_devw: qtype %d not supported", qtype); return 2;
    }
    float *dx = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&dx, (size_t)K * sizeof(float));
    if (err != cudaSuccess) { set_err("devw malloc x: %s", cudaGetErrorString(err)); return 3; }
    err = cudaMemcpy(dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, (size_t)N * sizeof(float));
    if (err != cudaSuccess) { set_err("devw copy x: %s", cudaGetErrorString(err)); sh_free(dx); return 4; }
    const int rc = scoreh_gemv_q((const void *)(uintptr_t)dW, dx, dy, K, N, qtype);
    if (rc == 0) {
        err = cudaMemcpy(y, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("devw copy y: %s", cudaGetErrorString(err)); }
    }
    sh_free(dx); sh_free(dy);
    return rc;
}

int scoreh_gemv_f32_devw(long long dW, const float *x, float *y, long long K, long long N) {
    t_err[0] = '\0';
    if (!dW || !x || !y) { set_err("scoreh_gemv_f32_devw: null"); return 1; }
    float *dx = NULL, *dy = NULL;
    cudaError_t err = cudaMalloc((void **)&dx, (size_t)K * sizeof(float));
    if (err != cudaSuccess) { set_err("devw32 malloc x: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMalloc((void **)&dy, (size_t)N * sizeof(float));
    if (err != cudaSuccess) { set_err("devw32 copy x: %s", cudaGetErrorString(err)); cudaFree(dx); return 3; }
    const int rc = scoreh_gemv_f32((const float *)(uintptr_t)dW, dx, dy, K, N);
    if (rc == 0) {
        err = cudaMemcpy(y, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("devw32 copy y: %s", cudaGetErrorString(err)); }
    }
    cudaFree(dx); cudaFree(dy);
    return rc;
}

/* ---- M5a: device-pointer async wrappers ------------------------------------
 * ALL pointers device-side; launch only (async) — the caller orders work on
 * the default stream and syncs where it needs values. This is the speed path:
 * no per-call H2D/D2H, no per-call malloc, no per-call sync.
 */

/* ---- tensor-core trunk GEMM (Q8_0 weights) -------------------------------
 * The scalar path runs one f32 FMA per weight element on the CUDA cores. This
 * keeps the weights as they already sit on the device (fp16 scale + 32 int8 per
 * 34-byte Q8_0 block), dequantises one 32-value block into shared memory as
 * fp16, lays the chunk's activations beside it, and multiplies with
 * wmma::mma_sync, accumulating in fp32.
 *
 * Tiles: 64 output rows x 32 tokens per block, K walked one Q8_0 block at a time.
 * 8 warps cover the 4x2 grid of 16x16 output tiles.
 *
 * A is [rows][k] and B is [k][tokens], the order mma expects for
 * D[m,n] = sum_k A[m,k] * B[k,n] with m = output features, n = tokens.
 */
__global__ void __launch_bounds__(TC_THREADS)
gemm_q8_tc_kernel(const char *__restrict__ W, int row_bytes,
                  const float *__restrict__ X, float *__restrict__ Y,
                  int K, int N, int ncols) {
    using namespace nvcuda;
    __shared__ __half sA[TC_BM * TC_AS];
    __shared__ __half sB[TC_BK * TC_BS];
    __shared__ float sC[TC_BM * TC_BN];

    const int m0 = blockIdx.x * TC_BM;
    const int n0 = blockIdx.y * TC_BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp & 3) * 16;      /* warp's 16-row slice of A */
    const int wn = (warp >> 2) * 16;     /* warp's 16-token slice of B */

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < K; k0 += TC_BK) {
        const int blk = k0 >> 5;
        for (int i = tid; i < TC_BM * TC_BK; i += TC_THREADS) {
            const int r = i >> 5, e = i & 31;
            const int row = m0 + r;
            __half v = __float2half(0.0f);
            if (row < N) {
                const char *p = W + (long long)row * row_bytes + blk * 34;
                const float d = __half2float(*reinterpret_cast<const __half *>(p));
                const signed char q = reinterpret_cast<const signed char *>(p + 2)[e];
                v = __float2half(d * (float)q);
            }
            sA[r * TC_AS + e] = v;
        }
        for (int i = tid; i < TC_BK * TC_BN; i += TC_THREADS) {
            const int e = i >> 5, c = i & 31;         /* sB[k][token] */
            const int k = k0 + e;
            sB[e * TC_BS + c] = (c < ncols && k < K)
                ? __float2half(X[(long long)c * K + k]) : __float2half(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, sA + wm * TC_AS + kk, TC_AS);
            wmma::load_matrix_sync(fb, sB + kk * TC_BS + wn, TC_BS);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(sC + wm * TC_BN + wn, acc, TC_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < TC_BM * TC_BN; i += TC_THREADS) {
        const int r = i >> 5, c = i & 31;
        const int row = m0 + r, tok = n0 + c;
        if (row < N && tok < ncols) Y[(long long)tok * N + row] = sC[i];
    }
}

int scoreh_gemm_q8_tc_dev(const void *w_raw, int row_bytes, const float *x,
                           float *y, int K, int N, int ncols) {
    t_err[0] = '\0';
    if (!w_raw || !x || !y || row_bytes <= 0 || K <= 0 || N <= 0 ||
        ncols <= 0 || ncols > TC_BN || (K & 31)) {
        set_err("gemm_q8_tc: bad args (K multiple of 32, 1 <= ncols <= 32)");
        return 1;
    }
    dim3 grid((unsigned)((N + TC_BM - 1) / TC_BM),
              (unsigned)((ncols + TC_BN - 1) / TC_BN));
    gemm_q8_tc_kernel<<<grid, TC_THREADS, 0, g_stream>>>(
        (const char *)w_raw, row_bytes, x, y, K, N, ncols);
    return launch_async("gemm_q8_tc");
}

/* ---- bf16 tensor-core GEMM with fused scale+SiLU (rc273) -------------------
 * W is row-major bf16 [N][K] (the HC-down weights already live as bf16 in
 * VRAM), X is f32 [ncols][K], Y is f32 [ncols][N] = silu(scale * W @ x).
 * Same 64x32 output tile / 32-wide K stage as the Q8 TC kernel; W and X are
 * converted to bf16 for mma.sync with f32 accumulation.  This replaces the
 * 2-row-per-block scalar NC GEMV that made HC down 10.4s of the T3 64K
 * prefill (2.0 TFLOPS); the tensor-core path is expected to be several times
 * faster and only changes the f32 reduction order. */
__global__ void __launch_bounds__(TC_THREADS)
gemm_bf16_silu_tc_kernel(const uint16_t *__restrict__ W, const float *__restrict__ X,
                         float *__restrict__ Y, int K, int N, int ncols, float scale) {
    using namespace nvcuda;
    __shared__ __nv_bfloat16 sA[TC_BM * TC_AS];
    __shared__ __nv_bfloat16 sB[TC_BK * TC_BS];
    __shared__ float sC[TC_BM * TC_BN];

    const int m0 = blockIdx.x * TC_BM;
    const int n0 = blockIdx.y * TC_BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp & 3) * 16;
    const int wn = (warp >> 2) * 16;
    const __nv_bfloat16 *wb = reinterpret_cast<const __nv_bfloat16 *>(W);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < K; k0 += TC_BK) {
        for (int i = tid; i < TC_BM * TC_BK; i += TC_THREADS) {
            const int r = i >> 5, e = i & 31;
            const int row = m0 + r;
            __nv_bfloat16 v = __float2bfloat16(0.0f);
            if (row < N && k0 + e < K) v = wb[(size_t)row * K + k0 + e];
            sA[r * TC_AS + e] = v;
        }
        for (int i = tid; i < TC_BK * TC_BN; i += TC_THREADS) {
            const int e = i >> 5, c = i & 31;
            const int k = k0 + e;
            sB[e * TC_BS + c] = (c < ncols && k < K)
                ? __float2bfloat16(X[(size_t)(n0 + c) * K + k]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, sA + wm * TC_AS + kk, TC_AS);
            wmma::load_matrix_sync(fb, sB + kk * TC_BS + wn, TC_BS);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(sC + wm * TC_BN + wn, acc, TC_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < TC_BM * TC_BN; i += TC_THREADS) {
        const int r = i >> 5, c = i & 31;
        const int row = m0 + r, tok = n0 + c;
        if (row < N && tok < ncols) {
            const float v = scale * sC[i];
            Y[(size_t)tok * N + row] = v * (1.0f / (1.0f + expf(-v)));
        }
    }
}

int scoreh_gemm_bf16_silu_tc_dev(const uint16_t *dW, const float *dx, float *dy,
                                 int K, int N, int ncols, float scale) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || ncols <= 0 || (K & 31)) {
        set_err("gemm_bf16_silu_tc: bad args (K multiple of 32)");
        return 1;
    }
    dim3 grid((unsigned)((N + TC_BM - 1) / TC_BM),
              (unsigned)((ncols + TC_BN - 1) / TC_BN));
    gemm_bf16_silu_tc_kernel<<<grid, TC_THREADS, 0, g_stream>>>(
        dW, dx, dy, K, N, ncols, scale);
    return launch_async("gemm_bf16_silu_tc");
}

/* ---- tf32 tensor-core GEMM over f32 weights (rc274) ------------------------
 * Shared-expert gate/up/down are f32 weights on the quality arm and currently
 * dominate gemv_f32_block_nc (T3 64K: shared expert ~70% of that 17.1s).  This
 * kernel keeps the weights/activations f32 in memory (no extra copy) and runs
 * the multiply on tf32 tensor cores (10-bit mantissa, f32 accumulate), which
 * is closer to the f32 scalar path than bf16.  W is row-major [N][K], X is
 * [ncols][K], Y is [ncols][N]; K must be a multiple of 32. */
__global__ void __launch_bounds__(TC_THREADS)
gemm_tf32_tc_kernel(const float *__restrict__ W, const float *__restrict__ X,
                    float *__restrict__ Y, int K, int N, int ncols) {
    using namespace nvcuda;
    __shared__ float sA[TC_BM * TC_AS];
    __shared__ float sB[TC_BK * TC_BS];
    __shared__ float sC[TC_BM * TC_BN];
    const int m0 = blockIdx.x * TC_BM;
    const int n0 = blockIdx.y * TC_BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp & 3) * 16;
    const int wn = (warp >> 2) * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k0 = 0; k0 < K; k0 += TC_BK) {
        for (int i = tid; i < TC_BM * TC_BK; i += TC_THREADS) {
            const int r = i >> 5, e = i & 31;
            const int row = m0 + r;
            sA[r * TC_AS + e] = (row < N && k0 + e < K)
                ? W[(size_t)row * K + k0 + e] : 0.0f;
        }
        for (int i = tid; i < TC_BK * TC_BN; i += TC_THREADS) {
            const int e = i >> 5, c = i & 31;
            const int k = k0 + e;
            sB[e * TC_BS + c] = (c < ncols && k < K)
                ? X[(size_t)(n0 + c) * K + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 8) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, sA + wm * TC_AS + kk, TC_AS);
            wmma::load_matrix_sync(fb, sB + kk * TC_BS + wn, TC_BS);
            for (int i = 0; i < fa.num_elements; ++i) fa.x[i] = wmma::__float_to_tf32(fa.x[i]);
            for (int i = 0; i < fb.num_elements; ++i) fb.x[i] = wmma::__float_to_tf32(fb.x[i]);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(sC + wm * TC_BN + wn, acc, TC_BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < TC_BM * TC_BN; i += TC_THREADS) {
        const int r = i >> 5, c = i & 31;
        const int row = m0 + r, tok = n0 + c;
        if (row < N && tok < ncols) Y[(size_t)tok * N + row] = sC[i];
    }
}

int scoreh_gemm_tf32_dev(const float *dW, const float *dx, float *dy,
                         int K, int N, int ncols) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || ncols <= 0 || (K & 31)) {
        set_err("gemm_tf32: bad args (K multiple of 32)");
        return 1;
    }
    dim3 grid((unsigned)((N + TC_BM - 1) / TC_BM),
              (unsigned)((ncols + TC_BN - 1) / TC_BN));
    gemm_tf32_tc_kernel<<<grid, TC_THREADS, 0, g_stream>>>(dW, dx, dy, K, N, ncols);
    return launch_async("gemm_tf32");
}


/* Inject-fused gated write: w[c] = 2*sigmoid(inject[c]/hc); streams[c] += w[c]*y. */
__global__ void hc_write_inj_kernel(float *__restrict__ streams, const float *__restrict__ y,
                                    const float *__restrict__ inject, int hc, int hidden) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hc * hidden) return;
    const int c = idx / hidden;
    const float w = 2.0f * (1.0f / (1.0f + expf(-inject[c] / (float)hc)));
    streams[idx] += w * y[idx - c * hidden];
}

/* Chunk form of the above: one launch for C tokens. Each token has its own y row
 * and its own hc-long inject vector, both contiguous across the chunk. */
__global__ void hc_write_inj_nc_kernel(float *__restrict__ streams, int ld_s,
                                       const float *__restrict__ y, int ld_y,
                                       const float *__restrict__ inject, int ld_i,
                                       int C, int hc, int hidden) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)C * hc * hidden) return;
    const int c = (int)(idx / (hc * hidden));
    const int r = (int)(idx - (long long)c * hc * hidden);
    const int h = r / hidden;
    const float w = 2.0f * (1.0f / (1.0f + expf(-inject[(long long)c * ld_i + h] / (float)hc)));
    streams[(long long)c * ld_s + r] += w * y[(long long)c * ld_y + (r - h * hidden)];
}

int scoreh_hc_write_inj_nc_dev(float *streams, int ld_s, const float *y, int ld_y,
                               const float *inject, int ld_i,
                               int C, int hc, int hidden) {
    t_err[0] = '\0';
    if (!streams || !y || !inject || C <= 0 || hc <= 0 || hidden <= 0 ||
        ld_s < hc * hidden || ld_y < hidden || ld_i < hc) {
        set_err("hc_write_inj_nc: bad args");
        return 1;
    }
    const long long total = (long long)C * hc * hidden;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    hc_write_inj_nc_kernel<<<blocks, 256, 0, g_stream>>>(
        streams, ld_s, y, ld_y, inject, ld_i, C, hc, hidden);
    return launch_async("hc_write_inj_nc");
}

/* Broadcast: streams[c*hidden+d] = emb[d] (init = embedding to every stream). */
__global__ void broadcast_kernel(const float *__restrict__ emb, float *__restrict__ streams,
                                 int hc, int hidden) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hc * hidden) return;
    streams[idx] = emb[idx % hidden];
}

/* Chunk embedding init: streams[c][hc][hidden] = emb[c][hidden], one launch
 * replacing C host writes + C broadcasts. Plain float copies, so bit-identical. */
__global__ void broadcast_nc_kernel(const float *__restrict__ emb, float *__restrict__ streams,
                                    int C, int hc, int hidden) {
    const long long total = (long long)C * hc * hidden;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(idx / ((long long)hc * hidden));
        const int d = (int)(idx % hidden);
        streams[idx] = emb[(long long)c * hidden + d];
    }
}

/* GDN gates from raw projections: gexp[i] = exp(ssm_a[i]*softplus(alpha[i]+dt_bias[i]));
 * beta[i] = sigmoid(beta_raw[i]). One block, NV threads. */
__global__ void gdn_gates_kernel(const float *__restrict__ alpha, const float *__restrict__ beta_raw,
                                 const float *__restrict__ dt_bias, const float *__restrict__ ssm_a,
                                 float *__restrict__ gexp, float *__restrict__ beta, int NV) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NV) return;
    const float a = alpha[i] + dt_bias[i];
    const float sp = fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)));
    gexp[i] = expf(ssm_a[i] * sp);
    beta[i] = 1.0f / (1.0f + expf(-beta_raw[i]));
}

/* y = silu(a) * b (expert SwiGLU intermediate, all-device). */
__global__ void silu_mul_kernel(const float *__restrict__ a, const float *__restrict__ b,
                                float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = a[i];
    y[i] = (v * (1.0f / (1.0f + expf(-v)))) * b[i];
}

/* extra = sigmoid(raw[0]) * a (shared-expert scalar gate, raw read on device —
 * no host sync). */
__global__ void gate_scale_kernel(const float *__restrict__ a, const float *__restrict__ raw,
                                  float *__restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = 1.0f / (1.0f + expf(-raw[0]));
    y[i] = s * a[i];
}

/* Greedy argmax over n (vocab-wide) logits: first-max semantics, matching
 * np.argmax. One block, strided scan (no E*4 shared array — the router kernel's
 * dynamic shared memory overflows the 48KB limit at a 152k vocab). */
__global__ void argmax_kernel(const float *__restrict__ x, int *__restrict__ out, int n) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int t = threadIdx.x;
    float best = -3.402823466e+38F;   /* -FLT_MAX: any logit beats it, and the
                                         first element ties it only at -FLT_MAX */
    int bi = 0;
    for (int i = t; i < n; i += blockDim.x) {
        const float v = x[i];
        if (v > best) { best = v; bi = i; }
    }
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            if (sv[t + s] > sv[t] || (sv[t + s] == sv[t] && si[t + s] < si[t])) {
                sv[t] = sv[t + s];
                si[t] = si[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) out[0] = si[0];
}

/* Greedy argmax with a repetition penalty + on-device "seen" mask (rc207).
 * Replaces the host Sampler on the greedy path when repetition_penalty != 1.0
 * (the web UI sends 1.05): for every token already seen (prompt + generated so
 * far) the score is v>0 ? v/rp : v*rp, exactly as the Sampler computes it, in
 * double so the ranking matches the host float64 path bit for bit. First-max /
 * lowest-index tie semantics as argmax_kernel. After picking the token it sets
 * seen[token]=1, so the next step penalises it too. */
__global__ void argmax_penalized_kernel(const float *__restrict__ x,
                                        unsigned char *__restrict__ seen,
                                        double rp, int *__restrict__ out, int n) {
    __shared__ double sv[256];
    __shared__ int si[256];
    const int t = threadIdx.x;
    double best = -1.7976931348623157e+308;   /* -DBL_MAX */
    int bi = 0;
    for (int i = t; i < n; i += blockDim.x) {
        double v = (double)x[i];
        if (seen[i]) v = (v > 0.0) ? (v / rp) : (v * rp);
        if (v > best) { best = v; bi = i; }
    }
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            if (sv[t + s] > sv[t] || (sv[t + s] == sv[t] && si[t + s] < si[t])) {
                sv[t] = sv[t + s];
                si[t] = si[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        out[0] = si[0];
        seen[si[0]] = 1;
    }
}

/* ---- PLE post-op (M4, graph-capturable): the whole layer-head addend on device ----
 * Transcribes scoreh/ple.py PleLayer.post: group RMS (key/query/conv-norm, group =
 * hidden) -> per-stream gate = dot/sqrt(hidden) -> signed sqrt -> sigmoid ->
 * gv = sigmoid(gate)*value -> dilated depthwise causal conv (taps, dilation) with
 * silu -> streams += gv + silu(acc). The conv history is a circular ring of
 * (taps-1)*dilation rows with a device head counter: row r of the chronological
 * state lives at ring[(head + r) % state_len]; the kernel writes gvn over the
 * oldest row and advances head, so graph replay needs no host state.
 * conv_w is k-major: conv_w[k*chan + j] (the (kernel, chan) C-order flat). */
__device__ __forceinline__ float ple_block_sum(float v, float *sh, float *tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += sh[i];
        *tot = s;
    }
    __syncthreads();
    return *tot;
}

__global__ void ple_post_kernel(const float *__restrict__ key, const float *__restrict__ value,
                                float *__restrict__ streams, const float *__restrict__ w_key,
                                const float *__restrict__ w_query, const float *__restrict__ w_conv,
                                const float *__restrict__ conv_w, float *__restrict__ ring,
                                int *__restrict__ head, float *__restrict__ scratch,
                                float eps, int hidden, int hc, int taps, int dil) {
    __shared__ float sh[8];
    __shared__ float tot_s[1];
    __shared__ float sig[64];
    float *tot = tot_s;
    const int tid = threadIdx.x;
    const int NT = blockDim.x;
    const int chan = hc * hidden;
    const int state_len = (taps - 1) * dil;
    float *kn = scratch;
    float *qn = scratch + chan;
    float *gv = scratch + 2 * chan;
    float *gvn = scratch + 3 * chan;
    const int h = *head;

    /* phase A: kn = group_rms(key, w_key); qn = group_rms(streams, w_query) */
    for (int g = 0; g < hc; ++g) {
        float ss = 0.0f;
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) { float v = key[i]; ss += v * v; }
        ss = ple_block_sum(ss, sh, tot);
        const float r = rsqrtf(ss / (float)hidden + eps);
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) kn[i] = key[i] * r * w_key[i];
        ss = 0.0f;
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) { float v = streams[i]; ss += v * v; }
        ss = ple_block_sum(ss, sh, tot);
        const float r2 = rsqrtf(ss / (float)hidden + eps);
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) qn[i] = streams[i] * r2 * w_query[i];
    }
    __syncthreads();

    /* phase B: gate[c] = sigmoid(sign*sqrt(max(|dot|/sqrt(hidden), 1e-6))) */
    for (int g = 0; g < hc; ++g) {
        float d = 0.0f;
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) d += kn[i] * qn[i];
        d = ple_block_sum(d, sh, tot);
        if (tid == 0) {
            float gt = d * rsqrtf((float)hidden);
            const float s = (gt > 0.0f) ? 1.0f : ((gt < 0.0f) ? -1.0f : 0.0f);
            gt = s * sqrtf(fmaxf(fabsf(gt), 1e-6f));
            sig[g] = 1.0f / (1.0f + expf(-gt));
        }
    }
    __syncthreads();

    /* phase C: gv = sigmoid(gate) * value (broadcast per stream) */
    for (int i = tid; i < chan; i += NT) gv[i] = sig[i / hidden] * value[i % hidden];

    /* phase D: gvn = group_rms(gv, w_conv) */
    for (int g = 0; g < hc; ++g) {
        float ss = 0.0f;
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) { float v = gv[i]; ss += v * v; }
        ss = ple_block_sum(ss, sh, tot);
        const float r = rsqrtf(ss / (float)hidden + eps);
        for (int i = g * hidden + tid; i < (g + 1) * hidden; i += NT) gvn[i] = gv[i] * r * w_conv[i];
    }
    __syncthreads();

    /* phase E: dilated conv (taps at dilation) + silu + in-place streams add.
     * Taps: gvn (newest), then state rows taps-1-dil*k ... chronological indices
     * (state_len - dil*k) for k = 1..taps-1, at ring[(head + row) % state_len]. */
    const int r0 = h % state_len;
    for (int j = tid; j < chan; j += NT) {
        float acc = conv_w[j] * gvn[j];
        for (int k = 1; k < taps; ++k) {
            const int row = state_len - k * dil;
            acc += conv_w[k * chan + j] * ring[((h + row) % state_len) * chan + j];
        }
        const float s = acc / (1.0f + expf(-acc));
        streams[j] += (gv[j] + s);
        ring[r0 * chan + j] = gvn[j];
    }
    if (tid == 0) *head = (h + 1) % state_len;
}

/* Chunk PLE post-op: one block per HC stream group, each walking the chunk's
 * tokens in order. Per (token, group) the reductions, gate, conv taps and
 * in-place add are the same expressions as ple_post_kernel, with the group's
 * slice of the scratch buffers disjoint, so every token is bit-identical to
 * the per-token launch. `t0` is the first token's absolute position: the ring
 * head invariant is head == t0 % state_len, and block 0 writes head after C. */
__global__ void ple_post_nc_kernel(const float *__restrict__ key, const float *__restrict__ value,
                                   float *__restrict__ streams, const float *__restrict__ w_key,
                                   const float *__restrict__ w_query, const float *__restrict__ w_conv,
                                   const float *__restrict__ conv_w, float *__restrict__ ring,
                                   int *__restrict__ head, float *__restrict__ scratch,
                                   float eps, int hidden, int hc, int taps, int dil,
                                   int C, long long t0) {
    __shared__ float sh[8];
    __shared__ float tot_s[1];
    __shared__ float sig_s[1];
    float *tot = tot_s;
    const int tid = threadIdx.x;
    const int NT = blockDim.x;
    const int g = blockIdx.x;
    const int chan = hc * hidden;
    const int state_len = (taps - 1) * dil;
    const int base = g * hidden;
    float *kn = scratch + g * hidden;
    float *qn = scratch + chan + g * hidden;
    float *gv = scratch + 2 * chan + g * hidden;
    float *gvn = scratch + 3 * chan + g * hidden;
    int h = (int)(t0 % state_len);
    for (int i = 0; i < C; ++i) {
        const float *key_i = key + (long long)i * chan;
        const float *value_i = value + (long long)i * hidden;
        float *st = streams + (long long)i * chan;

        /* phase A: kn = group_rms(key, w_key); qn = group_rms(streams, w_query) */
        float ss = 0.0f;
        for (int j = tid; j < hidden; j += NT) { float v = key_i[base + j]; ss += v * v; }
        ss = ple_block_sum(ss, sh, tot);
        const float r = rsqrtf(ss / (float)hidden + eps);
        for (int j = tid; j < hidden; j += NT) kn[j] = key_i[base + j] * r * w_key[base + j];
        ss = 0.0f;
        for (int j = tid; j < hidden; j += NT) { float v = st[base + j]; ss += v * v; }
        ss = ple_block_sum(ss, sh, tot);
        const float r2 = rsqrtf(ss / (float)hidden + eps);
        for (int j = tid; j < hidden; j += NT) qn[j] = st[base + j] * r2 * w_query[base + j];

        /* phase B: gate = sigmoid(sign*sqrt(max(|dot|/sqrt(hidden), 1e-6))) */
        float d = 0.0f;
        for (int j = tid; j < hidden; j += NT) d += kn[j] * qn[j];
        d = ple_block_sum(d, sh, tot);
        if (tid == 0) {
            float gt = d * rsqrtf((float)hidden);
            const float s = (gt > 0.0f) ? 1.0f : ((gt < 0.0f) ? -1.0f : 0.0f);
            gt = s * sqrtf(fmaxf(fabsf(gt), 1e-6f));
            sig_s[0] = 1.0f / (1.0f + expf(-gt));
        }
        __syncthreads();
        const float sig = sig_s[0];

        /* phase C: gv = sigmoid(gate) * value (broadcast per stream) */
        for (int j = tid; j < hidden; j += NT) gv[j] = sig * value_i[j];

        /* phase D: gvn = group_rms(gv, w_conv) */
        ss = 0.0f;
        for (int j = tid; j < hidden; j += NT) { float v = gv[j]; ss += v * v; }
        ss = ple_block_sum(ss, sh, tot);
        const float r3 = rsqrtf(ss / (float)hidden + eps);
        for (int j = tid; j < hidden; j += NT) gvn[j] = gv[j] * r3 * w_conv[base + j];
        __syncthreads();

        /* phase E: dilated conv (taps at dilation) + silu + in-place streams add. */
        const int r0 = h % state_len;
        for (int j = tid; j < hidden; j += NT) {
            const int idx = base + j;
            float acc = conv_w[idx] * gvn[j];
            for (int k = 1; k < taps; ++k) {
                const int row = state_len - k * dil;
                acc += conv_w[k * chan + idx] * ring[((h + row) % state_len) * chan + idx];
            }
            const float s = acc / (1.0f + expf(-acc));
            st[idx] += (gv[j] + s);
            ring[r0 * chan + idx] = gvn[j];
        }
        h = (h + 1) % state_len;
        __syncthreads();
    }
    if (g == 0 && tid == 0) *head = (int)((t0 + C) % state_len);
}

int scoreh_hc_norm_dev(const float *streams, const float *gamma, float *xn,
                       int hc, int hidden, float eps) {
    t_err[0] = '\0';
    if (!streams || !gamma || !xn || hc <= 0 || hidden <= 0) { set_err("hc_norm_dev: bad args"); return 1; }
    hc_norm_kernel<<<hc, 1024, 0, g_stream>>>(streams, gamma, xn, hidden, eps, hc);
    return launch_async("hc_norm_dev");
}

/* Batched HC RMSNorm (P1 chunked prefill): `n_tokens` contiguous tokens x hc
 * streams (streams/xn are [n_tokens*hc][hidden]); one launch. Bit-identical per
 * stream to scoreh_hc_norm_dev. */
int scoreh_hc_norm_batch_dev(const float *streams, const float *gamma, float *xn,
                             int hc, int hidden, float eps, int n_tokens) {
    t_err[0] = '\0';
    if (!streams || !gamma || !xn || hc <= 0 || hidden <= 0 || n_tokens <= 0) {
        set_err("hc_norm_batch_dev: bad args"); return 1;
    }
    hc_norm_kernel<<<(unsigned)(hc * n_tokens), 1024, 0, g_stream>>>(
        streams, gamma, xn, hidden, eps, hc);
    return launch_async("hc_norm_batch_dev");
}

int scoreh_hc_mix_dev(const float *xn, const float *gate, float *x, int hc, int hidden) {
    t_err[0] = '\0';
    if (!xn || !gate || !x || hc <= 0 || hidden <= 0) { set_err("hc_mix_dev: bad args"); return 1; }
    const unsigned blocks = (unsigned)((hidden + 255) / 256);
    hc_mix_kernel<<<blocks, 256, 0, g_stream>>>(xn, gate, x, hc, hidden);
    return launch_async("hc_mix_dev");
}

int scoreh_hc_mix_inj_dev(const float *xn, const float *gate, const float *w_inj,
                          float *x, float *inj, int hc, int hidden, int do_inject) {
    t_err[0] = '\0';
    if (!xn || !gate || !x || hc <= 0 || hc > 8 || hidden <= 0 ||
        (do_inject && (!w_inj || !inj))) {
        set_err("hc_mix_inj_dev: bad args"); return 1;
    }
    const int nb_mix = (hidden + 255) / 256;
    /* no dynamic smem: the inject role reads xn directly (no staging) */
    hc_mix_inj_kernel<<<(unsigned)(nb_mix + (do_inject ? hc : 0)), 256, 0, g_stream>>>(
        xn, gate, w_inj, x, inj, hc, hidden, do_inject, nb_mix, 1);
    return launch_async("hc_mix_inj_dev");
}

/* Batched fused mix+inject (P1 chunked prefill): `n_tokens` contiguous tokens in
 * one launch (grid = n_tokens * blocks_per_token). Each (token, element/output)
 * is bit-identical to scoreh_hc_mix_inj_dev. */
int scoreh_hc_mix_inj_batch_dev(const float *xn, const float *gate, const float *w_inj,
                                float *x, float *inj, int hc, int hidden,
                                int do_inject, int n_tokens) {
    t_err[0] = '\0';
    if (!xn || !gate || !x || hc <= 0 || hc > 8 || hidden <= 0 || n_tokens <= 0 ||
        (do_inject && (!w_inj || !inj))) {
        set_err("hc_mix_inj_batch_dev: bad args"); return 1;
    }
    const int nb_mix = (hidden + 255) / 256;
    /* no dynamic smem: the inject role reads xn directly (no staging) */
    const unsigned grid = (unsigned)(n_tokens * (nb_mix + (do_inject ? hc : 0)));
    hc_mix_inj_kernel<<<grid, 256, 0, g_stream>>>(
        xn, gate, w_inj, x, inj, hc, hidden, do_inject, nb_mix, n_tokens);
    return launch_async("hc_mix_inj_batch_dev");
}

int scoreh_hc_write_inj_dev(float *streams, const float *y, const float *inject,
                            int hc, int hidden) {
    t_err[0] = '\0';
    if (!streams || !y || !inject || hc <= 0 || hidden <= 0) { set_err("hc_write_inj_dev: bad args"); return 1; }
    const int total = hc * hidden;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    hc_write_inj_kernel<<<blocks, 256, 0, g_stream>>>(streams, y, inject, hc, hidden);
    return launch_async("hc_write_inj_dev");
}

int scoreh_act_dev(const float *x, float *y, int n, int act, float scale) {
    t_err[0] = '\0';
    if (!x || !y || n <= 0 || (act != 0 && act != 1)) { set_err("act_dev: bad args"); return 1; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    act_kernel<<<blocks, 256, 0, g_stream>>>(x, y, n, act, scale);
    return launch_async("act_dev");
}

int scoreh_gdn_conv_dev(const float *hist, const float *qkv_new, const float *w,
                        float *out, float *hist_new, int C, int taps) {
    t_err[0] = '\0';
    if (!hist || !qkv_new || !w || !out || !hist_new || C <= 0 || taps <= 1) { set_err("gdn_conv_dev: bad args"); return 1; }
    const unsigned blocks = (unsigned)((C + 255) / 256);
    gdn_conv_kernel<<<blocks, 256, 0, g_stream>>>(hist, qkv_new, w, out, hist_new, C, taps);
    return launch_async("gdn_conv_dev");
}

int scoreh_l2norm_dev(const float *x, float *out, int rows, int cols, float eps, float scale) {
    t_err[0] = '\0';
    if (!x || !out || rows <= 0 || cols <= 0) { set_err("l2norm_dev: bad args"); return 1; }
    l2norm_kernel<<<rows, 128, 0, g_stream>>>(x, out, rows, cols, eps, scale);
    return launch_async("l2norm_dev");
}

int scoreh_gdn_gates_dev(const float *alpha, const float *beta_raw, const float *dt_bias,
                         const float *ssm_a, float *gexp, float *beta, int NV) {
    t_err[0] = '\0';
    if (!alpha || !beta_raw || !dt_bias || !ssm_a || !gexp || !beta || NV <= 0) { set_err("gdn_gates_dev: bad args"); return 1; }
    const unsigned blocks = (unsigned)((NV + 255) / 256);
    gdn_gates_kernel<<<blocks, 256, 0, g_stream>>>(alpha, beta_raw, dt_bias, ssm_a, gexp, beta, NV);
    return launch_async("gdn_gates_dev");
}

int scoreh_gdn_step_dev(float *state, const float *q, const float *k, const float *v,
                        const float *gexp, const float *beta, float *o_out,
                        int NV, int NK, int S) {
    t_err[0] = '\0';
    if (!state || !q || !k || !v || !gexp || !beta || !o_out) { set_err("gdn_step_dev: null"); return 1; }
    if (NV <= 0 || NK <= 0 || S <= 0 || S > 128) { set_err("gdn_step_dev: bad dims"); return 2; }
    gdn_step_kernel<<<NV, S, 0, g_stream>>>(state, q, k, v, gexp, beta, o_out, NV, NK, S);
    return launch_async("gdn_step_dev");
}

int scoreh_gdn_step_split_dev(float *state, const float *q, const float *k, const float *v,
                              const float *gexp, const float *beta, float *o_out,
                              int NV, int NK, int S) {
    t_err[0] = '\0';
    if (!state || !q || !k || !v || !gexp || !beta || !o_out) {
        set_err("gdn_step_split_dev: null"); return 1;
    }
    if (NV <= 0 || NK <= 0 || S != 128) {
        set_err("gdn_step_split_dev: dims need S == 128"); return 2;
    }
    gdn_step_split_kernel<<<NV * 4, 128, 0, g_stream>>>(state, q, k, v, gexp, beta,
                                                        o_out, NV, NK);
    return launch_async("gdn_step_split_dev");
}

int scoreh_gdn_scan_split_dev(float *state, const float *q, const float *k, const float *v,
                              const float *gexp, const float *beta, float *o_out,
                              int C, int NV, int NK) {
    t_err[0] = '\0';
    if (!state || !q || !k || !v || !gexp || !beta || !o_out) {
        set_err("gdn_scan_split_dev: null"); return 1;
    }
    if (C <= 0 || NV <= 0 || NK <= 0) {
        set_err("gdn_scan_split_dev: bad dims"); return 2;
    }
    gdn_scan_split_kernel<<<NV * 4, 128, 0, g_stream>>>(state, q, k, v, gexp, beta,
                                                         o_out, C, NV, NK);
    return launch_async("gdn_scan_split_dev");
}

int scoreh_gdn_out_norm_dev(const float *o, const float *z, const float *norm_w, float *y,
                            int heads, int hd, float eps) {
    t_err[0] = '\0';
    if (!o || !z || !norm_w || !y || heads <= 0 || hd <= 0) { set_err("gdn_out_norm_dev: bad args"); return 1; }
    gdn_out_norm_kernel<<<heads, hd, 0, g_stream>>>(o, z, norm_w, y, heads, hd, eps);
    return launch_async("gdn_out_norm_dev");
}

int scoreh_norm_rope_dev(const float *x, const float *w, const float *cos_t, const float *sin_t,
                         float *y, int rows, int cols, int x_stride, int rot, float eps, int plus_one) {
    t_err[0] = '\0';
    if (!x || !w || !cos_t || !sin_t || !y || rows <= 0 || cols <= 0 || x_stride < cols || rot <= 0) {
        set_err("norm_rope_dev: bad args"); return 1;
    }
    norm_rope_kernel<<<rows, 256, (size_t)cols * 4, g_stream>>>(x, w, cos_t, sin_t, y, rows, cols, x_stride, rot, eps, plus_one);
    return launch_async("norm_rope_dev");
}

int scoreh_attention_dev(const float *q, const float *K, const float *V, float *out,
                         int T, int n_head, int n_kv, int hd, float scale) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || T <= 0 || n_head <= 0 || n_kv <= 0 || hd <= 0) { set_err("attention_dev: bad args"); return 1; }
    if (T > 12288) { set_err("attention_dev: T > 12288 needs flash tiling (M5b)"); return 2; }
    attention_kernel<float><<<n_head, 256, (size_t)T * 4, g_stream>>>(q, K, V, out, T, n_head, n_kv, hd, scale);
    return launch_async("attention_dev");
}

/* Same, for an f16 KV cache. Without this the ungraphed path had no f16 kernel
 * and silently ran the f32 one against 2-byte rows: it read four bytes per
 * element, walked past the end of the KV block (compute-sanitizer counted 97
 * out-of-bounds reads on rc109) and returned garbage — the first answer after a
 * cold start was nonsense. K/V are the raw f16 rows, same layout as
 * scoreh_attention_dev but half the stride. */
int scoreh_attention_h_dev(const float *q, const void *K, const void *V, float *out,
                           int T, int n_head, int n_kv, int hd, float scale) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || T <= 0 || n_head <= 0 || n_kv <= 0 || hd <= 0) { set_err("attention_h_dev: bad args"); return 1; }
    if (T > 12288) { set_err("attention_h_dev: T > 12288 needs flash tiling (M5b)"); return 2; }
    attention_kernel<__half><<<n_head, 256, (size_t)T * 4, g_stream>>>(
        q, (const __half *)K, (const __half *)V, out, T, n_head, n_kv, hd, scale);
    return launch_async("attention_h_dev");
}

/* Masked attention over a padded [T] buffer; only t < valid is scored. T must be
 * the padded cap (constant -> capturable); smem = T*4. */
/* The masked kernel with a half Kg/Vg: same body, converting on read. */
__global__ void attention_masked_h_kernel(const float *__restrict__ q,
                                          const __half *__restrict__ K,
                                          const __half *__restrict__ V, float *__restrict__ out,
                                          int T, int valid, int n_head, int n_kv, int hd,
                                          float scale) {
    extern __shared__ float scores[];
    __shared__ float red[32];
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    const int alane = threadIdx.x & 31;
    const int awarp = threadIdx.x >> 5;
    const int anwarps = (int)(blockDim.x >> 5);
    for (int t = awarp; t < T; t += anwarps) {
        if (t < valid) {
            const __half *kt = K + ((size_t)t * n_kv + kv) * hd;
            float acc = 0.0f;
            for (int i = alane; i < hd; i += 32) acc += qh[i] * __half2float(kt[i]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (alane == 0) scores[t] = acc * scale;
        } else if (alane == 0) {
            scores[t] = -3.4e38f;
        }
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t)
            acc += scores[t] * __half2float(V[((size_t)t * n_kv + kv) * hd + j]);
        out[(size_t)h * hd + j] = acc;
    }
}

/* Split-KV masked attention, part 1: one block per (head, t segment). */
__global__ void attention_masked_split_kernel(const float *__restrict__ q,
                                              const __half *__restrict__ K,
                                              const __half *__restrict__ V,
                                              float *__restrict__ pv, float *__restrict__ lout,
                                              float *__restrict__ mout, int T, int valid,
                                              int n_head, int n_kv, int hd, float scale, int S,
                                              const int *__restrict__ qp) {
    extern __shared__ float sc[];                    /* (t1s - t0s) floats */
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    if (h >= n_head) return;
    if (qp) valid = qp[3];                           /* G, on device */
    const int t0s = (int)((long long)T * s / S);
    const int t1s = (int)((long long)T * (s + 1) / S);
    const int nloc = t1s - t0s;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    const int alane = threadIdx.x & 31;
    const int awarp = threadIdx.x >> 5;
    const int anwarps = (int)(blockDim.x >> 5);
    for (int i = awarp; i < nloc; i += anwarps) {
        const int t = t0s + i;
        if (t < valid) {
            const __half *kt = K + ((size_t)t * n_kv + kv) * hd;
            float acc = 0.0f;
            for (int d = alane; d < hd; d += 32) acc += qh[d] * __half2float(kt[d]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (alane == 0) sc[i] = acc * scale;
        } else if (alane == 0) {
            sc[i] = -3.4e38f;
        }
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int i = threadIdx.x; i < nloc; i += blockDim.x) m = fmaxf(m, sc[i]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int i = threadIdx.x; i < nloc; i += blockDim.x) {
        const float e = expf(sc[i] - m);
        sc[i] = e;
        ssum += e;
    }
    __syncthreads();
    const float l = block_sum(ssum, red);
    float *pvh = pv + ((size_t)s * n_head + h) * hd;
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < nloc; ++i)
            acc += sc[i] * __half2float(V[((size_t)(t0s + i) * n_kv + kv) * hd + j]);
        pvh[j] = acc;
    }
    if (threadIdx.x == 0) {
        lout[(size_t)s * n_head + h] = l;
        mout[(size_t)s * n_head + h] = m;
    }
}

/* Part 2: max over segments, rescale and sum their P*V, divide by the total weight. */
__global__ void attention_masked_combine_kernel(const float *__restrict__ pv,
                                                const float *__restrict__ lout,
                                                const float *__restrict__ mout,
                                                float *__restrict__ out, int S, int n_head,
                                                int hd) {
    const int h = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= n_head || j >= hd) return;
    float m = -3.4e38f;
    for (int s = 0; s < S; ++s) m = fmaxf(m, mout[(size_t)s * n_head + h]);
    float acc = 0.0f, l = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float w = expf(mout[(size_t)s * n_head + h] - m);
        acc += w * pv[((size_t)s * n_head + h) * hd + j];
        l += w * lout[(size_t)s * n_head + h];
    }
    out[(size_t)h * hd + j] = (l > 0.0f) ? acc / l : 0.0f;
}

int scoreh_attention_masked_split_h_dev(const float *q, const void *K, const void *V,
                                        float *pv, float *lout, float *mout, float *out,
                                        int T, int valid, int n_head, int n_kv, int hd,
                                        float scale, int S, const int *qp) {
    t_err[0] = '\0';
    if (!q || !K || !V || !pv || !lout || !mout || !out || T <= 0 ||
        (!qp && (valid <= 0 || valid > T)) || n_head <= 0 || n_kv <= 0 || hd <= 0 ||
        S <= 0 || S > 32) {
        set_err("attention_masked_split: bad args"); return 1;
    }
    const int nloc = (int)(((long long)T * (S + 1) / S) - ((long long)T * S / S)) + 1;
    const size_t smem = (size_t)(T / S + 2) * 4;
    (void)nloc;
    const dim3 grid((unsigned)n_head, (unsigned)S);
    attention_masked_split_kernel<<<grid, 1024, smem, g_stream>>>(
        q, (const __half *)K, (const __half *)V, pv, lout, mout, T, valid, n_head, n_kv,
        hd, scale, S, qp);
    if (cudaGetLastError() != cudaSuccess) { set_err("attention_masked_split launch"); return 1; }
    const dim3 grid2((unsigned)n_head, (unsigned)((hd + 255) / 256));
    attention_masked_combine_kernel<<<grid2, 256, 0, g_stream>>>(pv, lout, mout, out, S,
                                                                 n_head, hd);
    return launch_async("attention_masked_split");
}

int scoreh_attention_masked_h_dev(const float *q, const void *K, const void *V, float *out,
                                  int T, int valid, int n_head, int n_kv, int hd, float scale) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || T <= 0 || valid <= 0 || valid > T ||
        n_head <= 0 || n_kv <= 0 || hd <= 0) {
        set_err("attention_masked_h: bad args"); return 1;
    }
    if (T > 12288) { set_err("attention_masked_h: T > 12288 needs flash tiling"); return 2; }
    attention_masked_h_kernel<<<n_head, 1024, (size_t)T * 4, g_stream>>>(
        q, (const __half *)K, (const __half *)V, out, T, valid, n_head, n_kv, hd, scale);
    return launch_async("attention_masked_h");
}

int scoreh_attention_masked_dev(const float *q, const float *K, const float *V, float *out,
                                int T, int valid, int n_head, int n_kv, int hd, float scale,
                                const int *qp) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || T <= 0 || (!qp && (valid <= 0 || valid > T)) ||
        n_head <= 0 || n_kv <= 0 || hd <= 0) {
        set_err("attention_masked_dev: bad args"); return 1;
    }
    if (T > 12288) { set_err("attention_masked_dev: T > 12288 needs flash tiling"); return 2; }
    attention_masked_kernel<<<n_head, 1024, (size_t)T * 4, g_stream>>>(
        q, K, V, out, T, valid, n_head, n_kv, hd, scale, qp);
    return launch_async("attention_masked_dev");
}

/* Chunk form of gate_mul: C tokens' attention output gated by their own q|gate plane. */
__global__ void gate_mul_nc_kernel(const float *__restrict__ attn, const float *__restrict__ qkv,
                                   float *__restrict__ y, int C, int n_head, int hd,
                                   int qkv_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * n_head * hd) return;
    const int t = idx / (n_head * hd);
    const int r = idx - t * (n_head * hd);
    const int h = r / hd;
    const int d = r - h * hd;
    const float g = qkv[(size_t)t * n_head * qkv_stride + (size_t)h * qkv_stride + hd + d];
    y[idx] = attn[idx] * (1.0f / (1.0f + expf(-g)));
}

int scoreh_gate_mul_nc_dev(const float *attn, const float *qkv, float *y, int C,
                           int n_head, int hd, int qkv_stride) {
    t_err[0] = '\0';
    if (!attn || !qkv || !y || C <= 0 || n_head <= 0 || hd <= 0 || qkv_stride < 2 * hd) {
        set_err("gate_mul_nc: bad args"); return 1;
    }
    const long long n = (long long)C * n_head * hd;
    gate_mul_nc_kernel<<<(unsigned)((n + 255) / 256), 256, 0, g_stream>>>(
        attn, qkv, y, C, n_head, hd, qkv_stride);
    return launch_async("gate_mul_nc");
}

int scoreh_gate_mul_dev(const float *attn, const float *qkv, float *y,
                        int n_head, int hd, int qkv_stride) {
    t_err[0] = '\0';
    if (!attn || !qkv || !y || n_head <= 0 || hd <= 0 || qkv_stride < 2 * hd) { set_err("gate_mul_dev: bad args"); return 1; }
    const int n = n_head * hd;
    const unsigned blocks = (unsigned)((n + 255) / 256);
    gate_mul_kernel<<<blocks, 256, 0, g_stream>>>(attn, qkv, y, n_head, hd, qkv_stride);
    return launch_async("gate_mul_dev");
}

int scoreh_qsa_pool_dev(const float *raw, const float *knorm, const float *cos_t,
                        const float *sin_t, float *block_k, int b, int idx_dim, int cr,
                        int rot, float eps, const int *qp) {
    t_err[0] = '\0';
    if (!raw || !knorm || !cos_t || !sin_t || !block_k || idx_dim <= 0 || cr <= 0 || rot <= 0 ||
        (!qp && b < 0)) {
        set_err("qsa_pool_dev: bad args"); return 1;
    }
    qsa_pool_kernel<<<1, 256, (size_t)idx_dim * 4, g_stream>>>(raw, knorm, cos_t, sin_t,
                                                               block_k, b, idx_dim, cr, rot,
                                                               eps, qp);
    return launch_async("qsa_pool_dev");
}

int scoreh_qsa_score_dev(const float *block_k, const float *idx_q, float *scores,
                         int n_complete, int idx_heads, int idx_dim, float iscale,
                         const int *qp) {
    t_err[0] = '\0';
    if (!block_k || !idx_q || !scores || idx_heads <= 0 || idx_dim <= 0 ||
        (!qp && n_complete <= 0)) {
        set_err("qsa_score_dev: bad args"); return 1;
    }
    // Constant grid when captured (QSA_TOPK_CAP / 8 blocks): warps past n_complete
    // return as they always did, so the launch shape never changes. The value itself
    // is read on the device.
    const unsigned blocks = qp ? (unsigned)((QSA_TOPK_CAP + 7) / 8)
                               : (unsigned)((n_complete + 7) / 8);
    qsa_score_kernel<<<blocks, 256, (size_t)idx_heads * idx_dim * 4, g_stream>>>(
        block_k, idx_q, scores, n_complete, idx_heads, idx_dim, iscale, qp);
    return launch_async("qsa_score_dev");
}

int scoreh_qsa_pool_batch_dev(const float *raw, const float *knorm, const float *cos_t,
                              const float *sin_t, float *block_k, int first_block,
                              int nblocks, int idx_dim, int cr, int rot, float eps) {
    t_err[0] = '\0';
    if (!raw || !knorm || !cos_t || !sin_t || !block_k || first_block < 0 ||
        nblocks <= 0 || idx_dim <= 0 || cr <= 0 || rot <= 0) {
        set_err("qsa_pool_batch_dev: bad args"); return 1;
    }
    qsa_pool_batch_kernel<<<(unsigned)nblocks, 256, (size_t)idx_dim * 4, g_stream>>>(
        raw, knorm, cos_t, sin_t, block_k, first_block, nblocks, idx_dim, cr, rot, eps);
    return launch_async("qsa_pool_batch_dev");
}

int scoreh_qsa_score_batch_dev(const float *block_k, const float *idx_q, float *scores,
                               int n_base, int nq, int n_max, int cr, int idx_heads,
                               int idx_dim, float iscale) {
    t_err[0] = '\0';
    if (!block_k || !idx_q || !scores || n_base < 0 || nq <= 0 || n_max <= 0 ||
        cr <= 0 || idx_heads <= 0 || idx_dim <= 0) {
        set_err("qsa_score_batch_dev: bad args"); return 1;
    }
    const unsigned rows = (unsigned)((n_max + 7) / 8);
    qsa_score_batch_kernel<<<dim3((unsigned)nq, rows), 256,
                             (size_t)idx_heads * idx_dim * 4, g_stream>>>(
        block_k, idx_q, scores, n_base, nq, n_max, cr, idx_heads, idx_dim, iscale);
    return launch_async("qsa_score_batch_dev");
}

int scoreh_qsa_idxwin_save_dev(float *raw, const float *src, int C, int idx_dim,
                               int cr, int p1) {
    t_err[0] = '\0';
    if (!raw || !src || cr <= 0 || idx_dim <= 0 || C < cr || p1 < 0 || p1 >= cr) {
        set_err("qsa_idxwin_save_dev: bad args"); return 1;
    }
    const int total = cr * idx_dim;
    qsa_idxwin_save_kernel<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>(
        raw, src, C, idx_dim, cr, p1);
    return launch_async("qsa_idxwin_save_dev");
}

/* Top-k block selection by one in-block bitonic sort.
 *
 * The previous kernel ran k (512) rounds, each a full scan plus a two-level
 * reduction and two __syncthreads, in a single block: 0.46 ms per call at any n,
 * 4.8 ms per token across the attention layers. Sorting the (score, index) pairs
 * once with the total order (score desc, index asc) yields exactly the same
 * selection -- same set, same order, same tie-break -- for O(n log^2 n).
 *
 * Padded to the next power of two; the caller must allow the dynamic shared memory
 * (64 KB at a 24k context) via cudaFuncSetAttribute.
 */
__device__ __forceinline__ bool tk_before(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void qsa_topk_sort_kernel(const float *__restrict__ scores, int *__restrict__ sel,
                                     int n, int k, int ncap, const int *__restrict__ qp,
                                     const int *__restrict__ ids, int base) {
    if (qp) { n = qp[0]; if (qp[1] < k) k = qp[1]; }
    extern __shared__ char smem[];
    float *v = reinterpret_cast<float *>(smem);
    int *ix = reinterpret_cast<int *>(smem + (size_t)ncap * 4);
    const int t = threadIdx.x;
    /* ids == NULL: candidate i is global index base + i (a plain scores slice;
     * base != 0 for chunk c > 0). ids != NULL: candidate i is global index ids[i]
     * (rc210 chunk merge: candidate buffer holds indices into the ORIGINAL scores). */
    for (int i = t; i < ncap; i += blockDim.x) {
        const bool real = i < n;
        const int id = real ? (ids ? ids[i] : (base + i)) : i;
        v[i] = real ? scores[id] : -3.4e38f;
        ix[i] = id;
    }
    __syncthreads();
    for (int size = 2; size <= ncap; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < ncap; i += blockDim.x) {
                const int partner = i ^ stride;
                if (partner <= i) continue;
                const bool up = ((i & size) == 0);   /* ascending block: better first */
                const bool swap = up ? tk_before(v[partner], ix[partner], v[i], ix[i])
                                     : tk_before(v[i], ix[i], v[partner], ix[partner]);
                if (swap) {
                    const float tv = v[i]; v[i] = v[partner]; v[partner] = tv;
                    const int ti = ix[i]; ix[i] = ix[partner]; ix[partner] = ti;
                }
            }
            __syncthreads();
        }
    }
    for (int i = t; i < k; i += blockDim.x) sel[i] = ix[i];
}

int scoreh_qsa_topk_dev(const float *scores, int *sel, int n, int k, const int *qp) {
    t_err[0] = '\0';
    /* With qp set, n and k live on the device (both can legitimately be 0 during a
     * capture at position 0), so only the pointers are checked here. */
    if (!scores || !sel || (!qp && (k <= 0 || n <= 0 || k > n))) {
        set_err("qsa_topk_dev: bad args"); return 1;
    }
    /* Captured: n and k come from the device and ncap is the constant cap, so the
     * sort's shared-memory footprint is the same at capture and at replay. The
     * sparse graph is parked (qp is always NULL today), so the large-n path
     * below is host-driven only. */
    int ncap;
    if (qp) {
        ncap = QSA_TOPK_CAP;      /* constant footprint; n and k are read on device */
    } else if (n <= QSA_TOPK_CAP) {
        ncap = 1;
        while (ncap < n) ncap <<= 1;
    } else {
        ncap = QSA_TOPK_CAP;      /* chunk size = 8192 = 64 KB smem */
    }
    const size_t smem = (size_t)ncap * 8;
    /* sm_89 allows 99 KB of shared memory per block, so the opt-in is raised to
     * exactly what this ncap needs (and only when it grows). ncap 8192 -- a 24k
     * context -- needs 64 KB; anything larger would not fit this formulation. */
    if (smem > 96u * 1024u) {
        set_err("qsa_topk_dev: n too large for the in-block sort (%d)", n); return 2;
    }
    static size_t smem_ok = 0;
    if (smem > smem_ok) {
        if (cudaFuncSetAttribute(qsa_topk_sort_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem) != cudaSuccess) {
            set_err("qsa_topk_dev: cannot raise dynamic smem to %zu", smem); return 2;
        }
        smem_ok = smem;
    }
    if (qp || n <= QSA_TOPK_CAP) {
        qsa_topk_sort_kernel<<<1, 1024, smem, g_stream>>>(scores, sel, n, k, ncap, qp, NULL, 0);
        return launch_async("qsa_topk_dev");
    }
    /* rc210: n > QSA_TOPK_CAP (context > 32768 at cr=4). The in-block sort cannot
     * hold more than 8192 (score,index) pairs, so reduce by chunk-wise top-k
     * passes: sort each 8192-candidate chunk, keep its top k, repeat on the union
     * until <= 8192 remain, then the final sort. The k-th best of the union of
     * per-chunk top-k is the global k-th best, and both sorts use the same total
     * order (score desc, index asc), so the result is exactly the single-sort
     * selection (same set, same order, same tie-break). DSH prompts used to hit
     * the old 8193-candidate wall at ~32.7k tokens. */
    const int CH = QSA_TOPK_CAP;
    int nch = (n + CH - 1) / CH;
    const int need = nch * k;
    static int *cand = NULL;
    static int cand_cap = 0;
    if (need > cand_cap) {
        if (cand) cudaFree(cand);
        if (cudaMalloc((void **)&cand, (size_t)need * 4) != cudaSuccess) {
            cand = NULL; cand_cap = 0;
            set_err("qsa_topk_dev: scratch alloc failed (%d ints)", need); return 2;
        }
        cand_cap = need;
    }
    int m = n;
    int use_ids = 0;      /* 0: candidate i == global i; 1: candidate i == cand[i] */
    while (m > CH) {
        nch = (m + CH - 1) / CH;
        int nm = 0;
        for (int c = 0; c < nch; ++c) {
            int cnt = m - c * CH;
            if (cnt > CH) cnt = CH;
            const int kk = k < cnt ? k : cnt;
            qsa_topk_sort_kernel<<<1, 1024, smem, g_stream>>>(
                scores, cand + (size_t)c * k, cnt, kk, CH, NULL,
                use_ids ? (const int *)(cand + (size_t)c * CH) : NULL,
                use_ids ? 0 : c * CH);
            nm += kk;
        }
        /* next round reads the candidates in place: chunk c reads [c*CH, ...)
         * and writes [c*k, c*k+k); k <= CH and chunks run in increasing c, so
         * no unread chunk is overwritten (a sort loads its chunk before writing). */
        use_ids = 1;
        m = nm;
    }
    qsa_topk_sort_kernel<<<1, 1024, smem, g_stream>>>(
        scores, sel, m, k, ncap, NULL, use_ids ? (const int *)cand : NULL, 0);
    return launch_async("qsa_topk_dev");
}

/* Chunked QSA top-k (P0): one block per query, so a whole prefill chunk's
 * selections run in one launch instead of one launch per token.
 *
 * Every block runs the exact same in-block bitonic sort with the same total
 * order (score desc, index asc) as `qsa_topk_sort_kernel`; only the grid and
 * the per-query candidate count differ. Query q sees blocks
 * 0 .. min(max_blocks, (n_base + q) / cr) - 1 (n_base = t0 + 1 for a chunk
 * starting at position t0), selects k = min(kmax, n) and writes them to
 * sel[q*sel_stride ..] in best-first order. The per-query ncap is the next
 * power of two of n, so the result is bit-for-bit the per-token selection.
 *
 * The host guarantees max n <= QSA_TOPK_CAP (8192 -> 64 KB shared memory);
 * longer contexts keep the per-token path.
 */
__global__ void qsa_topk_sort_batch_kernel(const float *__restrict__ scores,
                                           int *__restrict__ sel, int nq,
                                           int score_stride, int sel_stride,
                                           int n_base, int cr, int kmax,
                                           int max_blocks) {
    const int q = blockIdx.x;
    if (q >= nq) return;
    int n = (n_base + q) / cr;
    if (n > max_blocks) n = max_blocks;
    if (n <= 0) return;
    int k = kmax < n ? kmax : n;
    int ncap = 1;
    while (ncap < n) ncap <<= 1;
    extern __shared__ char smem[];
    float *v = reinterpret_cast<float *>(smem);
    int *ix = reinterpret_cast<int *>(smem + (size_t)ncap * 4);
    const int t = threadIdx.x;
    const float *srow = scores + (size_t)q * score_stride;
    for (int i = t; i < ncap; i += blockDim.x) {
        const bool real = i < n;
        v[i] = real ? srow[i] : -3.4e38f;
        ix[i] = i;
    }
    __syncthreads();
    for (int size = 2; size <= ncap; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < ncap; i += blockDim.x) {
                const int partner = i ^ stride;
                if (partner <= i) continue;
                const bool up = ((i & size) == 0);
                const bool swap = up ? tk_before(v[partner], ix[partner], v[i], ix[i])
                                     : tk_before(v[i], ix[i], v[partner], ix[partner]);
                if (swap) {
                    const float tv = v[i]; v[i] = v[partner]; v[partner] = tv;
                    const int ti = ix[i]; ix[i] = ix[partner]; ix[partner] = ti;
                }
            }
            __syncthreads();
        }
    }
    int *orow = sel + (size_t)q * sel_stride;
    for (int i = t; i < k; i += blockDim.x) orow[i] = ix[i];
}

int scoreh_qsa_topk_batch_dev(const float *scores, int *sel, int nq, int score_stride,
                              int sel_stride, int n_base, int cr, int kmax,
                              int max_blocks) {
    t_err[0] = '\0';
    if (!scores || !sel || nq <= 0 || cr <= 0 || kmax <= 0 || max_blocks <= 0 ||
        n_base < 0) {
        set_err("qsa_topk_batch_dev: bad args"); return 1;
    }
    /* Largest per-query candidate count in this batch (same min() the kernel
     * applies, for the last query). */
    long long last = (long long)n_base + nq - 1;
    int nmax = (int)(last / cr);
    if (nmax > max_blocks) nmax = max_blocks;
    if (nmax <= 0) { set_err("qsa_topk_batch_dev: no candidates"); return 1; }
    if (nmax > QSA_TOPK_CAP) {
        set_err("qsa_topk_batch_dev: n too large for the in-block sort (%d)", nmax);
        return 2;
    }
    if (score_stride < nmax || sel_stride < kmax) {
        set_err("qsa_topk_batch_dev: stride too small (score %d < %d or sel %d < %d)",
                score_stride, nmax, sel_stride, kmax); return 1;
    }
    int ncap = 1;
    while (ncap < nmax) ncap <<= 1;
    const size_t smem = (size_t)ncap * 8;
    /* sm_89 allows 99 KB per block; ncap 8192 needs 64 KB. Raise the opt-in
     * only when this launch needs more than the last one did. */
    static size_t smem_ok = 0;
    if (smem > smem_ok) {
        if (cudaFuncSetAttribute(qsa_topk_sort_batch_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem) != cudaSuccess) {
            set_err("qsa_topk_batch_dev: cannot raise dynamic smem to %zu", smem);
            return 2;
        }
        smem_ok = smem;
    }
    qsa_topk_sort_batch_kernel<<<dim3((unsigned)nq, 1), 1024, smem, g_stream>>>(
        scores, sel, nq, score_stride, sel_stride, n_base, cr, kmax, max_blocks);
    return launch_async("qsa_topk_batch_dev");
}

/* Long-context chunked QSA top-k (P0 extension): sorts one <= QSA_TOPK_CAP
 * candidate slice per query block.  `scores` is either the raw score row
 * (ids == NULL: candidate i of the slice is global block base + i) or a
 * gathered candidate array (ids != NULL: ids[q*score_stride + lo + i] is the
 * original block index, -1 marks padding whose score is -inf).  Every block
 * runs the same bitonic sort and `tk_before` total order as the per-token
 * kernel; k = min(kmax, n) per query where n is the query's candidate count
 * (fixed_n overrides it with a uniform count for the merge rounds), and each
 * output row is padded with -1 past the k written ids.
 */
__global__ void qsa_topk_sort_ids_batch_kernel(
        const float *__restrict__ scores, const int *__restrict__ ids,
        int *__restrict__ sel, int nq, int score_stride, int sel_stride,
        int n_base, int cr, int kmax, int max_blocks, int fixed_n, int base) {
    const int q = blockIdx.x;
    if (q >= nq) return;
    const int t = threadIdx.x;
    int *orow = sel + (size_t)q * sel_stride;
    int n = fixed_n > 0 ? fixed_n : (n_base + q) / cr;
    if (fixed_n <= 0 && n > max_blocks) n = max_blocks;
    if (n <= 0) {
        for (int i = t; i < kmax; i += blockDim.x) orow[i] = -1;
        return;
    }
    const int k = kmax < n ? kmax : n;
    const int lo = base;
    int hi = base + QSA_TOPK_CAP;
    if (hi > n) hi = n;
    const int cnt = hi > lo ? hi - lo : 0;
    if (cnt <= 0) {
        for (int i = t; i < kmax; i += blockDim.x) orow[i] = -1;
        return;
    }
    const int kc = k < cnt ? k : cnt;
    int ncap = 1;
    while (ncap < cnt) ncap <<= 1;
    extern __shared__ char smem[];
    float *v = reinterpret_cast<float *>(smem);
    int *ix = reinterpret_cast<int *>(smem + (size_t)ncap * 4);
    const size_t rowbase = (size_t)q * score_stride;
    for (int i = t; i < ncap; i += blockDim.x) {
        const bool real = i < cnt;
        float val = -3.4e38f;
        int id = 1000000000 + i;
        if (real) {
            if (ids) {
                const int g = ids[rowbase + lo + i];
                if (g >= 0) { id = g; val = scores[rowbase + lo + i]; }
                else id = 1000000000 + lo + i;
            } else {
                id = lo + i;
                val = scores[rowbase + lo + i];
            }
        }
        v[i] = val;
        ix[i] = id;
    }
    __syncthreads();
    for (int size = 2; size <= ncap; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < ncap; i += blockDim.x) {
                const int partner = i ^ stride;
                if (partner <= i) continue;
                const bool up = ((i & size) == 0);
                const bool swap = up ? tk_before(v[partner], ix[partner], v[i], ix[i])
                                     : tk_before(v[i], ix[i], v[partner], ix[partner]);
                if (swap) {
                    const float tv = v[i]; v[i] = v[partner]; v[partner] = tv;
                    const int ti = ix[i]; ix[i] = ix[partner]; ix[partner] = ti;
                }
            }
            __syncthreads();
        }
    }
    for (int i = t; i < kmax; i += blockDim.x) orow[i] = (i < kc) ? ix[i] : -1;
}

/* Gather the original score of every candidate id into the candidate row.
 * Slots hold -1 for padding; their score is -inf and can never be selected
 * over a real candidate (qsa_score outputs are non-negative, and the raw
 * per-token kernel already uses -3.4e38f as its unreachable padding value). */
__global__ void qsa_topk_gather_cand_kernel(
        const float *__restrict__ scores, const int *__restrict__ cand_idx,
        float *__restrict__ cand_scores, int nq, int score_stride,
        int cand_stride, int n_base, int cr, int max_blocks, int total) {
    const long long work = (long long)nq * total;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < work;
         i += (long long)gridDim.x * blockDim.x) {
        const int q = (int)(i / total);
        const int j = (int)(i - (long long)q * total);
        int n = (n_base + q) / cr;
        if (n > max_blocks) n = max_blocks;
        const int id = cand_idx[(size_t)q * cand_stride + j];
        float val = -3.4e38f;
        if (id >= 0 && id < n) val = scores[(size_t)q * score_stride + id];
        cand_scores[(size_t)q * cand_stride + j] = val;
    }
}

/* Chunked QSA top-k for n > QSA_TOPK_CAP, batched over queries.
 *
 * The in-block sort can hold at most QSA_TOPK_CAP (8192) candidates, so each
 * query's n candidates are selected chunk-wise: every 8192-block chunk keeps
 * its top-k (k = min(kmax, n)), the union of those per-chunk winners is
 * gathered back to the original scores and sorted once more.  The global top-k
 * is contained in the union of the per-chunk top-k (with the same total order
 * score desc / index asc), so the final order is exactly the single-sort
 * selection of the per-token path.  When the union is larger than one sort
 * (large kmax), the same "chunk top-k -> gather -> merge" round repeats until
 * it fits; kmax values whose merge cannot shrink are rejected with rc=2.
 * Scratch [nq][nch*kmax] is allocated once, grown on demand, and reused; the
 * caller's `sel` receives the final global block ids (k = min(kmax, n) per
 * query, same as `scoreh_qsa_topk_dev`).
 */
int scoreh_qsa_topk_batch_long_dev(const float *scores, int *sel, int nq, int score_stride,
                                   int sel_stride, int n_base, int cr, int kmax,
                                   int max_blocks) {
    t_err[0] = '\0';
    if (!scores || !sel || nq <= 0 || cr <= 0 || kmax <= 0 || max_blocks <= 0 ||
        n_base < 0) {
        set_err("qsa_topk_batch_long_dev: bad args"); return 1;
    }
    long long last = (long long)n_base + nq - 1;
    int nmax = (int)(last / cr);
    if (nmax > max_blocks) nmax = max_blocks;
    if (nmax <= 0) { set_err("qsa_topk_batch_long_dev: no candidates"); return 1; }
    if (score_stride < nmax || sel_stride < kmax) {
        set_err("qsa_topk_batch_long_dev: stride too small (score %d < %d or sel %d < %d)",
                score_stride, nmax, sel_stride, kmax); return 1;
    }
    const int CH = QSA_TOPK_CAP;
    const int nch = (nmax + CH - 1) / CH;
    const long long cap0 = (long long)nch * kmax;
    /* Bound the scratch and prove the merge shrinks before allocating it: each
     * round replaces cap by ceil(cap/CH)*kmax candidates per query. */
    if ((long long)nq * cap0 > (1LL << 23)) {
        set_err("qsa_topk_batch_long_dev: candidate union too large (%d queries x %lld)",
                nq, cap0); return 2;
    }
    int cap = (int)cap0;
    while (cap > CH) {
        const int nxt = ((cap + CH - 1) / CH) * kmax;
        if (nxt >= cap) {
            set_err("qsa_topk_batch_long_dev: kmax %d cannot be merged from %d candidates",
                    kmax, cap); return 2;
        }
        cap = nxt;
    }
    const size_t slots = (size_t)nq * (size_t)cap0;
    static int *cand_a = NULL;
    static int *cand_b = NULL;
    static float *cand_s = NULL;
    static size_t cand_cap = 0;
    if (slots > cand_cap) {
        if (cand_a) cudaFree(cand_a);
        if (cand_b) cudaFree(cand_b);
        if (cand_s) cudaFree(cand_s);
        cand_a = cand_b = NULL;
        cand_s = NULL;
        cand_cap = 0;
        if (cudaMalloc((void **)&cand_a, slots * 4) != cudaSuccess ||
            cudaMalloc((void **)&cand_b, slots * 4) != cudaSuccess ||
            cudaMalloc((void **)&cand_s, slots * 4) != cudaSuccess) {
            if (cand_a) cudaFree(cand_a);
            if (cand_b) cudaFree(cand_b);
            if (cand_s) cudaFree(cand_s);
            cand_a = cand_b = NULL;
            cand_s = NULL;
            set_err("qsa_topk_batch_long_dev: scratch alloc failed (%zu slots)", slots);
            return 2;
        }
        cand_cap = slots;
        if (cudaFuncSetAttribute(qsa_topk_sort_ids_batch_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)((size_t)CH * 8)) != cudaSuccess) {
            set_err("qsa_topk_batch_long_dev: cannot raise dynamic smem to %d", CH * 8);
            return 2;
        }
    }
    const size_t smem = (size_t)CH * 8;
    auto launch_sort = [&](const float *sp, const int *ids, int *out, int n,
                           int sstride, int ostride, int fixed_n, int base) {
        qsa_topk_sort_ids_batch_kernel<<<dim3((unsigned)nq, 1), 1024, smem, g_stream>>>(
            sp, ids, out, nq, sstride, ostride, n_base, cr, kmax, max_blocks,
            fixed_n, base);
    };
    auto launch_gather = [&](int *cand, int stride, int total) {
        const long long work = (long long)nq * total;
        unsigned blocks = (unsigned)((work + 255) / 256);
        if (blocks > 65535u) blocks = 65535u;
        qsa_topk_gather_cand_kernel<<<blocks, 256, 0, g_stream>>>(
            scores, cand, cand_s, nq, score_stride, stride, n_base, cr, max_blocks,
            total);
    };

    int ncur = (int)(nch * kmax);           /* candidate slots per query, round 0 */
    for (int c = 0; c < nch; ++c) {
        launch_sort(scores, NULL, cand_a + (size_t)c * kmax, nq, score_stride,
                    ncur, 0, c * CH);
    }
    while (ncur > CH) {
        launch_gather(cand_a, ncur, ncur);
        const int n2 = (ncur + CH - 1) / CH;
        const int nxt = n2 * kmax;
        for (int c = 0; c < n2; ++c) {
            launch_sort(cand_s, cand_a, cand_b + (size_t)c * kmax, nq, ncur,
                        nxt, ncur, c * CH);
        }
        int *tmp = cand_a; cand_a = cand_b; cand_b = tmp;
        ncur = nxt;
    }
    launch_gather(cand_a, ncur, ncur);
    launch_sort(cand_s, cand_a, sel, nq, ncur, sel_stride, ncur, 0);
    return launch_async("qsa_topk_batch_long_dev");
}

/* rc253: force the current token's own block into the selection.
 *
 * The reference selection always keeps the current token's block: top
 * (kmax - 1) other blocks plus the own block.  For a query at T = n_base + q:
 *   - T % cr != 0: the own block is partial and its tail cells are already
 *     attended, so the selected complete blocks stay unchanged.
 *   - T % cr == 0: the own block is the last complete block, own = T/cr - 1.
 *     It is added only when the top-k missed it: the lowest-ranked selected
 *     entry (index k-1, score desc / index asc order) is replaced.  The other
 *     k-1 entries keep their exact order; when own is already selected the row
 *     is untouched.  own must be a scored candidate (own < n); with a
 *     max_blocks cap below T/cr it is not, and nothing changes.
 *
 * One thread per query; rows are disjoint so there is no synchronisation and
 * no host readback.  k <= 0 / tiny n are no-ops.
 */
__global__ void qsa_topk_force_own_kernel(int *__restrict__ sel, int nq,
                                          int sel_stride, int n_base, int cr,
                                          int kmax, int max_blocks) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nq) return;
    const int T = n_base + q;
    if (T % cr != 0) return;
    int n = T / cr;
    if (n > max_blocks) n = max_blocks;
    const int k = kmax < n ? kmax : n;
    const int own = T / cr - 1;
    if (k <= 0 || own < 0 || own >= n) return;
    int *row = sel + (size_t)q * sel_stride;
    for (int i = 0; i < k; ++i) {
        if (row[i] == own) return;      /* already selected: keep the order */
    }
    row[k - 1] = own;                   /* replace the lowest-ranked entry */
}

int scoreh_qsa_topk_force_own_dev(int *sel, int nq, int sel_stride, int n_base,
                                  int cr, int kmax, int max_blocks) {
    t_err[0] = '\0';
    if (!sel || nq <= 0 || sel_stride < kmax || n_base < 0 || cr <= 0 ||
        kmax <= 0 || max_blocks <= 0) {
        set_err("qsa_topk_force_own_dev: bad args"); return 1;
    }
    const unsigned blocks = (unsigned)((nq + 127) / 128);
    qsa_topk_force_own_kernel<<<blocks, 128, 0, g_stream>>>(sel, nq, sel_stride,
                                                            n_base, cr, kmax, max_blocks);
    return launch_async("qsa_topk_force_own_dev");
}

int scoreh_qsa_gather_dev(const float *K, const float *V, float *Kg, float *Vg,
                          const int *sel, int n_sel, int cr, int tail_start, int G, int nkv_hd) {
    t_err[0] = '\0';
    if (!K || !V || !Kg || !Vg || !sel || n_sel <= 0 || cr <= 0 || G <= 0 || nkv_hd <= 0) {
        set_err("qsa_gather_dev: bad args"); return 1;
    }
    const long long work = (long long)G * (nkv_hd >> 2);
    unsigned blocks = (unsigned)((work + 255) / 256);
    if (blocks > 65535u) blocks = 65535u;
    qsa_gather_kernel<<<blocks, 256, 0, g_stream>>>(K, V, Kg, Vg, sel, n_sel, cr, tail_start, G, nkv_hd);
    return launch_async("qsa_gather_dev");
}

/* Padded gather (A2, QSA fixed-shape): grid covers cap_tok rows (constant ->
 * capturable); rows g >= G are skipped (left stale; the masked attention
 * multiplies them by probability 0). */
int scoreh_qsa_gather_padded_dev(const float *K, const float *V, float *Kg, float *Vg,
                                 const int *sel, int n_sel, int cr, int tail_start,
                                 int G, int cap_tok, int nkv_hd) {
    t_err[0] = '\0';
    if (!K || !V || !Kg || !Vg || !sel || n_sel <= 0 || cr <= 0 || G <= 0 ||
        cap_tok < G || nkv_hd <= 0) {
        set_err("qsa_gather_padded_dev: bad args"); return 1;
    }
    const unsigned blocks = (unsigned)((cap_tok + 255) / 256);
    qsa_gather_kernel<<<blocks, 256, 0, g_stream>>>(K, V, Kg, Vg, sel, n_sel, cr, tail_start, G, nkv_hd);
    return launch_async("qsa_gather_padded_dev");
}

int scoreh_router_topk_dev(const float *logits, int *idx_out, float *wts_out, int E, int k) {
    t_err[0] = '\0';
    if (!logits || !idx_out || !wts_out || E <= 0 || k <= 0 || k > 64) { set_err("router_topk_dev: bad args"); return 1; }
    router_topk_kernel<<<dim3(1, 1), 256, (size_t)E * 4, g_stream>>>(
        logits, idx_out, wts_out, E, k, 0, 0, 0);
    return launch_async("router_topk_dev");
}

int scoreh_router_topk_nc_dev(const float *logits, int *idx_out, float *wts_out,
                              int E, int k, int C, int ld_l, int ld_i, int ld_w) {
    t_err[0] = '\0';
    if (!logits || !idx_out || !wts_out || E <= 0 || k <= 0 || k > 64 || C <= 0) {
        set_err("router_topk_nc: bad args"); return 1;
    }
    router_topk_kernel<<<dim3((unsigned)C, 1), 256, (size_t)E * 4, g_stream>>>(
        logits, idx_out, wts_out, E, k, ld_l, ld_i, ld_w);
    return launch_async("router_topk_nc");
}

int scoreh_weighted_sum_dev(const float *outs, const float *wts, const float *extra, float *y,
                            int n_exp, int n, int has_extra) {
    t_err[0] = '\0';
    if (!outs || !wts || !y || n_exp <= 0 || n <= 0) { set_err("weighted_sum_dev: bad args"); return 1; }
    if (has_extra && !extra) { set_err("weighted_sum_dev: has_extra but no extra"); return 2; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    weighted_sum_kernel<<<blocks, 256, 0, g_stream>>>(outs, wts, has_extra ? extra : nullptr, y, n_exp, n, has_extra);
    return launch_async("weighted_sum_dev");
}

/* NC (multi-column) f32 GEMV for the wide-N path: one warp per output row,
 * the same lane/K mapping and reduction order as `gemv_f32_kernel`, but each
 * weight element is loaded once and dotted with all `ncols` activation rows.
 * Used by PLE key/value projections: the single-column form re-reads 67 MB of
 * f32 weights for every prompt token; NC reads them once per chunk. Bit-exact
 * per column (same operation order, same warp reduce), ncols <= 64. */
__global__ void gemv_f32_warp_nc_kernel(const float *__restrict__ W,
                                        const float *__restrict__ X,
                                        float *__restrict__ Y, int K, int N,
                                        int ncols, long long x_stride,
                                        long long y_stride) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int n = (int)(blockIdx.x * (blockDim.x >> 5)) + warp;
    if (n >= N) return;
    const float *Wcol = W + (size_t)n * (size_t)K;
    float acc[64];
#pragma unroll
    for (int c = 0; c < 64; ++c) acc[c] = 0.0f;
    const int vlim = (K % 4 == 0) ? (K & ~127) : 0;
    int k = lane * 4;
    for (; k + 3 < vlim; k += 128) {
        const float4 v = *reinterpret_cast<const float4 *>(Wcol + k);
        for (int c = 0; c < ncols; ++c) {
            const float *xc = X + (size_t)c * x_stride;
            acc[c] += xc[k] * v.x;
            acc[c] += xc[k + 1] * v.y;
            acc[c] += xc[k + 2] * v.z;
            acc[c] += xc[k + 3] * v.w;
        }
    }
    for (int kk = vlim + lane; kk < K; kk += 32) {
        const float w = Wcol[kk];
        for (int c = 0; c < ncols; ++c) acc[c] += X[(size_t)c * x_stride + kk] * w;
    }
    for (int c = 0; c < ncols; ++c) {
        float s = acc[c];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) Y[(size_t)c * y_stride + n] = s;
    }
}

int scoreh_gemv_f32_warp_nc_dev(const float *dW, const float *dx, float *dy,
                                long long K, long long N, int ncols,
                                long long x_stride, long long y_stride) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || ncols <= 0 || ncols > 64) {
        set_err("gemv_f32_warp_nc_dev: bad args"); return 1;
    }
    const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    gemv_f32_warp_nc_kernel<<<blocks, GEMV_THREADS, 0, g_stream>>>(
        dW, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
    return launch_async("gemv_f32_warp_nc_dev");
}

int scoreh_gemv_f32_dev(const float *dW, const float *dx, float *dy, long long K, long long N) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0) { set_err("gemv_f32_dev: bad args"); return 1; }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_f32_dev: K too large"); return 2; }
    if (N <= 1024) {
        gemv_f32_block_kernel<<<(unsigned)N, GEMV_THREADS, smem, g_stream>>>(dW, dx, dy, (int)K, (int)N, 1, 0, 0);
    } else {
        const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
        gemv_f32_kernel<<<blocks, GEMV_THREADS, smem, g_stream>>>(dW, dx, dy, (int)K, (int)N);
    }
    return launch_async("gemv_f32_dev");
}

/* Multi-row f32 block NC: R rows per block, 256 threads per row.  One shared
 * activation staging per column serves R rows (the old kernel re-reads the
 * whole x column once per row), while each row keeps the exact 256-thread
 * k-mapping, expression, warp reduce and 8-warp block sum of
 * gemv_f32_block_kernel.  Every output is bit-identical; only x L2 traffic
 * and per-column barriers are amortised over R rows. */
template <int R>
__global__ void gemv_f32_block_nc_rows_kernel(const float *__restrict__ W,
                                               const float *__restrict__ x,
                                               float *__restrict__ y, int K, int N,
                                               int ncols, long long x_stride,
                                               long long y_stride) {
    extern __shared__ float sx[];
    __shared__ float red[R][32];
    const int tid = threadIdx.x;
    const int r = tid >> 8;
    const int lt = tid & 255;
    const int lane = lt & 31, warp = lt >> 5;
    const int n = blockIdx.x * R + r;
    const bool active = (n < N);
    const float *Wcol = W + (size_t)n * (size_t)K;
    const int vlim = (K % 4 == 0) ? (K & ~127) : 0;
    for (int c = 0; c < ncols; ++c) {
        const float *xc = x + (size_t)c * x_stride;
        if ((((uintptr_t)xc) & 15u) == 0) {
            const int n4 = K & ~3;
            int i = tid * 4;
            for (; i < n4; i += blockDim.x * 4)
                *reinterpret_cast<float4 *>(sx + i) =
                    *reinterpret_cast<const float4 *>(xc + i);
            for (int j = n4 + tid; j < K; j += blockDim.x) sx[j] = xc[j];
        } else {
            for (int i = tid; i < K; i += blockDim.x) sx[i] = xc[i];
        }
        __syncthreads();
        if (active) {
            float acc = 0.0f;
            int k = lt * 4;
            for (; k + 3 < vlim; k += 1024) {
                const float4 v = *reinterpret_cast<const float4 *>(Wcol + k);
                acc += sx[k] * v.x + sx[k + 1] * v.y + sx[k + 2] * v.z + sx[k + 3] * v.w;
            }
            for (int kk = vlim + lt; kk < K; kk += 256) acc += sx[kk] * Wcol[kk];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) red[r][warp] = acc;
        }
        __syncthreads();
        if (lt == 0 && active) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += red[r][w];
            y[(size_t)c * y_stride + n] = s;
        }
        __syncthreads();
    }
}

/* NC (multi-column) f32 block gemv — OVERTAKE_ROADMAP P0. One block per output
 * row computes `ncols` activation columns with one weight read (L1-resident
 * across the column loop); each column is bit-identical to a single-column call.
 * x = [ncols][K] with column stride x_stride; y = [ncols][N] with y_stride. */
int scoreh_gemv_f32_block_nc_dev(const float *dW, const float *dx, float *dy,
                                 long long K, long long N, int ncols,
                                 long long x_stride, long long y_stride) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || ncols <= 0) {
        set_err("gemv_f32_block_nc_dev: bad args"); return 1;
    }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_f32_block_nc_dev: K too large"); return 2; }
    if (K == 2048 && N >= 512 && (N % 4) == 0) {
        gemv_f32_block_nc_rows_kernel<4><<<(unsigned)(N / 4), 1024, smem, g_stream>>>(
            dW, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
    } else if (K == 2048 && N >= 256 && (N % 2) == 0) {
        gemv_f32_block_nc_rows_kernel<2><<<(unsigned)(N / 2), 512, smem, g_stream>>>(
            dW, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
    } else if (K == 512 && N >= 512 && (N % 2) == 0) {
        gemv_f32_block_nc_rows_kernel<2><<<(unsigned)(N / 2), 512, smem, g_stream>>>(
            dW, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
    } else {
        gemv_f32_block_kernel<<<(unsigned)N, GEMV_THREADS, smem, g_stream>>>(
            dW, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
    }
    return launch_async("gemv_f32_block_nc_dev");
}

int scoreh_gemv_q_dev(const void *dW, const float *dx, float *dy,
                      long long K, long long N, int qtype) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy) { set_err("gemv_q_dev: null"); return 1; }
    if (K <= 0 || N <= 0 || (K % 256) != 0) { set_err("gemv_q_dev: bad K"); return 2; }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K &&
        qtype != SCOREH_Q6_K) {
        set_err("gemv_q_dev: qtype %d not supported", qtype); return 3;
    }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_q_dev: K too large"); return 4; }
    const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const uint8_t *W = (const uint8_t *)dW;
    switch (qtype) {
        case SCOREH_IQ4_XS:
            gemv_q_kernel<SCOREH_IQ4_XS><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
        case SCOREH_Q4_K:
            gemv_q_kernel<SCOREH_Q4_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
        case SCOREH_Q6_K:
            gemv_q_kernel<SCOREH_Q6_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
        default:
            gemv_q_kernel<SCOREH_Q5_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(W, dx, dy, (int)K, (int)N, 1, 0, 0);
            break;
    }
    return launch_async("gemv_q_dev");
}

/* NC (multi-column) gemv — OVERTAKE_ROADMAP P0. One warp per output row computes
 * `ncols` activation columns with one weight read (L1-resident across the column
 * loop); each column is bit-identical to a single-column call. x/y are
 * [ncols][K] / [ncols][N] with column strides x_stride / y_stride. */
int scoreh_gemv_q_nc_dev(const void *dW, const float *dx, float *dy,
                         long long K, long long N, int qtype, int ncols,
                         long long x_stride, long long y_stride) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || (K % 256) != 0 || ncols <= 0) {
        set_err("gemv_q_nc_dev: bad args"); return 1;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K &&
        qtype != SCOREH_Q6_K) {
        set_err("gemv_q_nc_dev: qtype %d not supported", qtype); return 2;
    }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_q_nc_dev: K too large"); return 3; }
    const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const uint8_t *W = (const uint8_t *)dW;
    switch (qtype) {
        case SCOREH_IQ4_XS:
            gemv_q_kernel<SCOREH_IQ4_XS><<<blocks, GEMV_THREADS, smem, g_stream>>>(
                W, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
            break;
        case SCOREH_Q4_K:
            gemv_q_kernel<SCOREH_Q4_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(
                W, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
            break;
        case SCOREH_Q6_K:
            gemv_q_kernel<SCOREH_Q6_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(
                W, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
            break;
        default:
            gemv_q_kernel<SCOREH_Q5_K><<<blocks, GEMV_THREADS, smem, g_stream>>>(
                W, dx, dy, (int)K, (int)N, ncols, x_stride, y_stride);
            break;
    }
    return launch_async("gemv_q_nc_dev");
}

int scoreh_broadcast_dev(const float *emb, float *streams, int hc, int hidden) {
    t_err[0] = '\0';
    if (!emb || !streams || hc <= 0 || hidden <= 0) { set_err("broadcast_dev: bad args"); return 1; }
    const int total = hc * hidden;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    broadcast_kernel<<<blocks, 256, 0, g_stream>>>(emb, streams, hc, hidden);
    return launch_async("broadcast_dev");
}

int scoreh_broadcast_nc_dev(const float *emb, float *streams, int C, int hc, int hidden) {
    t_err[0] = '\0';
    if (!emb || !streams || C <= 0 || hc <= 0 || hidden <= 0) {
        set_err("broadcast_nc_dev: bad args"); return 1;
    }
    const long long total = (long long)C * hc * hidden;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    broadcast_nc_kernel<<<blocks, 256, 0, g_stream>>>(emb, streams, C, hc, hidden);
    return launch_async("broadcast_nc_dev");
}

int scoreh_kv_append_dev(float *k_cache, const float *k_src, int t, int n_elem) {
    t_err[0] = '\0';
    if (!k_cache || !k_src || t < 0 || n_elem <= 0) { set_err("kv_append_dev: bad args"); return 1; }
    /* g_stream, not 0: inside a capture region the copy must be recorded on the
     * capturing stream (the legacy stream is refused: "operation would make the
     * legacy stream depend on a capturing blocking stream"). Off-capture g_stream
     * IS the legacy stream, so nothing changes for normal work. */
    cudaError_t err = cudaMemcpyAsync(k_cache + (size_t)t * n_elem, k_src,
                                      (size_t)n_elem * sizeof(float), cudaMemcpyDeviceToDevice,
                                      g_stream);
    if (err != cudaSuccess) { set_err("kv_append_dev: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

/* Chunk KV store: C consecutive rows in one launch (see scoreh_kv_append_dev,
 * whose per-call 2 KB cudaMemcpyAsync measured 54 us and dominated host time). */
__global__ void kv_store_nc_kernel(char *__restrict__ dst, const float *__restrict__ src,
                                   int n_elem, int row_bytes, int C, int fmt) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * n_elem) return;
    const int c = (int)(i / n_elem);
    const int e = (int)(i - (long long)c * n_elem);
    char *d = dst + (long long)c * row_bytes;
    const float v = src[i];
    if (fmt == 1) *reinterpret_cast<__half *>(d + (size_t)e * 2) = __float2half(v);
    else *reinterpret_cast<float *>(d + (size_t)e * 4) = v;
}

int scoreh_kv_store_nc_dev(void *dst_row0, const float *src, int n_elem, int row_bytes,
                           int C, int fmt) {
    t_err[0] = '\0';
    if (!dst_row0 || !src || n_elem <= 0 || row_bytes <= 0 || C <= 0 || (fmt != 0 && fmt != 1)) {
        set_err("kv_store_nc: bad args"); return 1;
    }
    const long long total = (long long)C * n_elem;
    kv_store_nc_kernel<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>(
        (char *)dst_row0, src, n_elem, row_bytes, C, fmt);
    return launch_async("kv_store_nc");
}

/* ---- chunk forms of the three per-token GDN pre-ops ----------------------
 * l2norm_nc: row r is (token r/groups, group r%groups); the token stride is `ld`
 * (the conv row width) and the group stride is `cols`.
 * gdn_gates_nc: index i is (token i/NV, head i%NV), contiguous.
 * gdn_out_norm_nc: block (token, head), each with its own reduction over hd.
 */
__global__ void l2norm_nc_kernel(const float *__restrict__ x, float *__restrict__ out,
                                 int rows, int cols, int ld, int groups,
                                 float eps, float scale) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tok = r / groups, g = r - tok * groups;
    const float *xr = x + (size_t)tok * ld + (size_t)g * cols;
    float *orow = out + (size_t)r * cols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) orow[i] = xr[i] * rs * scale;
}

int scoreh_l2norm_nc_dev(const float *x, float *out, int rows, int cols, int ld,
                         int groups, float eps, float scale) {
    t_err[0] = '\0';
    if (!x || !out || rows <= 0 || cols <= 0 || ld < cols || groups <= 0) {
        set_err("l2norm_nc: bad args"); return 1;
    }
    l2norm_nc_kernel<<<(unsigned)rows, 128, 0, g_stream>>>(x, out, rows, cols, ld,
                                                          groups, eps, scale);
    return launch_async("l2norm_nc");
}

__global__ void gdn_gates_nc_kernel(const float *__restrict__ alpha,
                                    const float *__restrict__ beta_raw,
                                    const float *__restrict__ dt_bias,
                                    const float *__restrict__ ssm_a,
                                    float *__restrict__ gexp, float *__restrict__ beta,
                                    int C, int NV) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * NV) return;
    const int tok = (int)(i / NV), h = (int)(i - (long long)tok * NV);
    const float a = alpha[(long long)tok * NV + h] + dt_bias[h];
    const float sp = fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)));
    gexp[(long long)tok * NV + h] = expf(ssm_a[h] * sp);
    beta[(long long)tok * NV + h] = 1.0f / (1.0f + expf(-beta_raw[(long long)tok * NV + h]));
}

int scoreh_gdn_gates_nc_dev(const float *alpha, const float *beta_raw,
                            const float *dt_bias, const float *ssm_a,
                            float *gexp, float *beta, int C, int NV) {
    t_err[0] = '\0';
    if (!alpha || !beta_raw || !dt_bias || !ssm_a || !gexp || !beta || C <= 0 || NV <= 0) {
        set_err("gdn_gates_nc: bad args"); return 1;
    }
    const long long total = (long long)C * NV;
    gdn_gates_nc_kernel<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>(
        alpha, beta_raw, dt_bias, ssm_a, gexp, beta, C, NV);
    return launch_async("gdn_gates_nc");
}

__global__ void gdn_out_norm_nc_kernel(const float *__restrict__ o, const float *__restrict__ z,
                                       const float *__restrict__ norm_w, float *__restrict__ y,
                                       int rows, int hd, float eps) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float *oh = o + (size_t)r * hd;
    const float *zh = z + (size_t)r * hd;
    float *yh = y + (size_t)r * hd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = oh[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float g = zh[i];
        yh[i] = oh[i] * rs * norm_w[i] * (1.0f / (1.0f + expf(-g)));
    }
}

int scoreh_gdn_out_norm_nc_dev(const float *o, const float *z, const float *norm_w,
                               float *y, int rows, int hd, float eps) {
    t_err[0] = '\0';
    if (!o || !z || !norm_w || !y || rows <= 0 || hd <= 0) {
        set_err("gdn_out_norm_nc: bad args"); return 1;
    }
    gdn_out_norm_nc_kernel<<<(unsigned)rows, 128, 0, g_stream>>>(o, z, norm_w, y,
                                                                 rows, hd, eps);
    return launch_async("gdn_out_norm_nc");
}

/* Chunk form of gdn_conv_kernel: `ext` holds the previous taps-1 rows followed by
 * the chunk's C qkv rows, so token i's window is ext[i .. i+taps-1] and no token
 * depends on another. The caller copies the new ring (the tail) back. Issued once
 * per token before this (66,000 calls at 21.8 us for a 2200-token prefill). */
__global__ void gdn_conv_nc_kernel(const float *__restrict__ ext,
                                   const float *__restrict__ w, float *__restrict__ out,
                                   int C, int conv_dim, int taps) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)C * conv_dim) return;
    const int tok = (int)(i / conv_dim), c = (int)(i - (long long)tok * conv_dim);
    const float *wrow = w + (size_t)c * taps;
    float acc = 0.0f;
    for (int j = 0; j < taps - 1; ++j)
        acc += ext[(long long)(tok + j) * conv_dim + c] * wrow[j];
    acc += ext[(long long)(tok + taps - 1) * conv_dim + c] * wrow[taps - 1];
    const float sg = 1.0f / (1.0f + expf(-acc));
    out[i] = acc * sg;
}

int scoreh_gdn_conv_nc_dev(const float *ext, const float *w, float *out,
                           int C, int conv_dim, int taps) {
    t_err[0] = '\0';
    if (!ext || !w || !out || C <= 0 || conv_dim <= 0 || taps < 2) {
        set_err("gdn_conv_nc: bad args"); return 1;
    }
    const long long total = (long long)C * conv_dim;
    gdn_conv_nc_kernel<<<(unsigned)((total + 255) / 256), 256, 0, g_stream>>>(
        ext, w, out, C, conv_dim, taps);
    return launch_async("gdn_conv_nc");
}

/* Chunk form of norm_rope_kernel: row index is (token, head), the cos/sin row is
 * that token's slice of the pre-built block, and the two strides express "head
 * inside a token" (2*hd for q, hd for k) and "token". Same per-element arithmetic.
 */
__global__ void norm_rope_nc_kernel(const float *__restrict__ x, const float *__restrict__ w,
                                    const float *__restrict__ cos_b,
                                    const float *__restrict__ sin_b, float *__restrict__ y,
                                    int rows, int cols, int x_row_stride, int x_tok_stride,
                                    int cos_stride, int rows_per_tok, int rot, float eps,
                                    int plus_one) {
    __shared__ float red[32];
    extern __shared__ float normed[];
    const int rr = blockIdx.x;
    if (rr >= rows) return;
    const int tok = rr / rows_per_tok, r = rr - tok * rows_per_tok;
    const float *xr = x + (size_t)tok * x_tok_stride + (size_t)r * x_row_stride;
    const float *cos_t = cos_b + (size_t)tok * cos_stride;
    const float *sin_t = sin_b + (size_t)tok * cos_stride;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum(ss, red) / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float g = plus_one ? (1.0f + w[i]) : w[i];
        normed[i] = xr[i] * rs * g;
    }
    __syncthreads();
    float *yr = y + (size_t)rr * cols;
    const int half = rot >> 1;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        if (j < rot) {
            const float other = (j < half) ? -normed[j + half] : normed[j - half];
            yr[j] = normed[j] * cos_t[j] + other * sin_t[j];
        } else {
            yr[j] = normed[j];
        }
    }
}

int scoreh_norm_rope_nc_dev(const float *x, const float *w, const float *cos_b,
                            const float *sin_b, float *y, int rows, int cols,
                            int x_row_stride, int x_tok_stride, int cos_stride,
                            int rows_per_tok, int rot, float eps, int plus_one) {
    t_err[0] = '\0';
    if (!x || !w || !cos_b || !sin_b || !y || rows <= 0 || cols <= 0 ||
        x_row_stride < cols || cos_stride < rot || rows_per_tok <= 0) {
        set_err("norm_rope_nc: bad args"); return 1;
    }
    norm_rope_nc_kernel<<<(unsigned)rows, 128, (size_t)cols * 4, g_stream>>>(
        x, w, cos_b, sin_b, y, rows, cols, x_row_stride, x_tok_stride, cos_stride,
        rows_per_tok, rot, eps, plus_one);
    return launch_async("norm_rope_nc");
}

int scoreh_sync() {
    t_err[0] = '\0';
    cudaError_t err = cudaStreamSynchronize(0);
    if (err != cudaSuccess) { set_err("sync: %s", cudaGetErrorString(err)); return 1; }
    err = cudaGetLastError();
    if (err != cudaSuccess) { set_err("sync sticky: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

int scoreh_silu_mul_dev(const float *a, const float *b, float *y, int n) {
    t_err[0] = '\0';
    if (!a || !b || !y || n <= 0) { set_err("silu_mul_dev: bad args"); return 1; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    silu_mul_kernel<<<blocks, 256, 0, g_stream>>>(a, b, y, n);
    return launch_async("silu_mul_dev");
}

int scoreh_gate_scale_dev(const float *a, const float *raw, float *y, int n) {
    t_err[0] = '\0';
    if (!a || !raw || !y || n <= 0) { set_err("gate_scale_dev: bad args"); return 1; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    gate_scale_kernel<<<blocks, 256, 0, g_stream>>>(a, raw, y, n);
    return launch_async("gate_scale_dev");
}

int scoreh_argmax_dev(const float *x, int *idx_out, int n) {
    t_err[0] = '\0';
    if (!x || !idx_out || n <= 0) { set_err("argmax_dev: bad args"); return 1; }
    argmax_kernel<<<1, 256, 0, g_stream>>>(x, idx_out, n);
    return launch_async("argmax_dev");
}

int scoreh_argmax_penalized_dev(const float *x, unsigned char *seen, double rp,
                                int *idx_out, int n) {
    t_err[0] = '\0';
    if (!x || !seen || !idx_out || n <= 0) {
        set_err("argmax_penalized_dev: bad args"); return 1;
    }
    if (!(rp >= 1.0)) { set_err("argmax_penalized_dev: rp must be >= 1"); return 1; }
    argmax_penalized_kernel<<<1, 256, 0, g_stream>>>(x, seen, rp, idx_out, n);
    return launch_async("argmax_penalized_dev");
}

int scoreh_ple_post_dev(const float *key, const float *value, float *streams,
                        const float *w_key, const float *w_query, const float *w_conv,
                        const float *conv_w, float *ring, int *head, float *scratch,
                        float eps, int hidden, int hc, int taps, int dil) {
    t_err[0] = '\0';
    if (!key || !value || !streams || !w_key || !w_query || !w_conv || !conv_w ||
        !ring || !head || !scratch || hidden <= 0 || hc <= 0 || hc > 64 ||
        taps < 2 || dil < 1) { set_err("ple_post_dev: bad args"); return 1; }
    ple_post_kernel<<<1, 256, 0, g_stream>>>(key, value, streams, w_key, w_query, w_conv,
                                             conv_w, ring, head, scratch, eps, hidden, hc, taps, dil);
    return launch_async("ple_post_dev");
}

int scoreh_ple_post_nc_dev(const float *key, const float *value, float *streams,
                           const float *w_key, const float *w_query, const float *w_conv,
                           const float *conv_w, float *ring, int *head, float *scratch,
                           float eps, int hidden, int hc, int taps, int dil,
                           int C, long long t0) {
    t_err[0] = '\0';
    if (!key || !value || !streams || !w_key || !w_query || !w_conv || !conv_w ||
        !ring || !head || !scratch || hidden <= 0 || hc <= 0 || hc > 64 ||
        taps < 2 || dil < 1 || C <= 0 || t0 < 0 ||
        t0 + C > (long long)0x7fffffff) {
        set_err("ple_post_nc_dev: bad args"); return 1;
    }
    ple_post_nc_kernel<<<(unsigned)hc, 256, 0, g_stream>>>(
        key, value, streams, w_key, w_query, w_conv, conv_w, ring, head, scratch,
        eps, hidden, hc, taps, dil, C, t0);
    return launch_async("ple_post_nc_dev");
}

/* ---- M5b: BF16-weight GEMV + batched expert GEMV ---------------------------
 * BF16 trunk (reference-faithful: ~4.5 GB vs 9.1 GB f32) makes full expert
 * residency (17.1 GB) fit a 24 GB card; bf16->f32 is exact (<<16).
 * Batched expert GEMV reads the router idx + a device pointer table, so the
 * host never syncs for expert selection (CUDA-graph prerequisite).
 */
__global__ void gemv_bf16_kernel(const uint16_t *__restrict__ W, const float *__restrict__ x,
                                 float *__restrict__ y, int K, int N) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int n = (blockIdx.x * (blockDim.x >> 5)) + warp;
    if (n >= N) return;
    const uint16_t *Wcol = W + (size_t)n * (size_t)K;
    float acc = 0.0f;
    /* vectorized: 8 bf16 (16B) per lane per step (was 1 bf16 per lane). */
    const int vlim = (K % 8 == 0) ? (K & ~255) : 0;
    int k = lane * 8;
    for (; k + 7 < vlim; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4 *>(Wcol + k);
        acc += sx[k + 0] * __uint_as_float(v.x << 16);
        acc += sx[k + 1] * __uint_as_float(v.x & 0xffff0000u);
        acc += sx[k + 2] * __uint_as_float(v.y << 16);
        acc += sx[k + 3] * __uint_as_float(v.y & 0xffff0000u);
        acc += sx[k + 4] * __uint_as_float(v.z << 16);
        acc += sx[k + 5] * __uint_as_float(v.z & 0xffff0000u);
        acc += sx[k + 6] * __uint_as_float(v.w << 16);
        acc += sx[k + 7] * __uint_as_float(v.w & 0xffff0000u);
    }
    for (int kk = vlim + lane; kk < K; kk += 32)
        acc += sx[kk] * __uint_as_float((uint32_t)Wcol[kk] << 16);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[n] = acc;
}

/* Block-per-output bf16 gemv: all threads split K, deterministic block reduce.
 * Used for small N (e.g. hc_down N=256: 256 blocks instead of 32). */
__global__ void gemv_bf16_block_kernel(const uint16_t *__restrict__ W,
                                       const float *__restrict__ x,
                                       float *__restrict__ y, int K, int N) {
    extern __shared__ float sx[];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int n = blockIdx.x;
    if (n >= N) return;
    const uint16_t *Wcol = W + (size_t)n * (size_t)K;
    float acc = 0.0f;
    const int vlim = (K % 8 == 0) ? (K & ~255) : 0;
    int k = tid * 8;
    for (; k + 7 < vlim; k += blockDim.x * 8) {
        const uint4 v = *reinterpret_cast<const uint4 *>(Wcol + k);
        acc += sx[k + 0] * __uint_as_float(v.x << 16);
        acc += sx[k + 1] * __uint_as_float(v.x & 0xffff0000u);
        acc += sx[k + 2] * __uint_as_float(v.y << 16);
        acc += sx[k + 3] * __uint_as_float(v.y & 0xffff0000u);
        acc += sx[k + 4] * __uint_as_float(v.z << 16);
        acc += sx[k + 5] * __uint_as_float(v.z & 0xffff0000u);
        acc += sx[k + 6] * __uint_as_float(v.w << 16);
        acc += sx[k + 7] * __uint_as_float(v.w & 0xffff0000u);
    }
    for (int kk = vlim + tid; kk < K; kk += blockDim.x)
        acc += sx[kk] * __uint_as_float((uint32_t)Wcol[kk] << 16);
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const int nw = ((int)blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += red[w];
        y[n] = s;
    }
}

/* ---- int8 (dp4a) GEMV: W int8 [N,K] + per-32-group f32 scales; x f32 ---------
 * The bf16 gemv is instruction-bound (per 8 elements: unpack + 8 converts + 8
 * FMA); __dp4a does 4 int8 MACs per instruction with exact int32 accumulation,
 * also halving weight traffic. The activation is quantized per 32-group inside
 * the block (shared), so no extra kernel launch. */
__global__ void gemv_int8_kernel(const int8_t *__restrict__ W,
                                 const float *__restrict__ ws,
                                 const float *__restrict__ x,
                                 float *__restrict__ y, int K, int N) {
    extern __shared__ char sh[];
    float *sx = reinterpret_cast<float *>(sh);
    int8_t *sxi = reinterpret_cast<int8_t *>(sh + (size_t)K * 4);
    float *sxs = reinterpret_cast<float *>(sh + (size_t)K * 4 + (size_t)K);
    /* per-row combined scales cs[row_slot][group] = act_scale[g] * weight_scale[g]
     * (preloaded once per row: the inner loop then reads one shared float instead
     * of a shared + a global load per dp4a). */
    const int NW = blockDim.x >> 5;
    const int NG = K >> 5;
    float *cs = reinterpret_cast<float *>(sh + (size_t)K * 4 + (size_t)K + (size_t)NG * 4);
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    for (int g = tid; g < NG; g += blockDim.x) {
        const float *xg = sx + ((size_t)g << 5);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) m = fmaxf(m, fabsf(xg[j]));
        const float s = (m > 0.0f) ? (m / 127.0f) : 1.0f;
        sxs[g] = s;
        const float inv = 1.0f / s;
#pragma unroll
        for (int j = 0; j < 32; ++j) sxi[((size_t)g << 5) + j] = (int8_t)__float2int_rn(xg[j] * inv);
    }
    __syncthreads();   /* sxs/sxi must be complete before any row reads them */
    const int warp = tid >> 5, lane = tid & 31;
    const int nl = warp;
    const int n = blockIdx.x * NW + nl;
    if (n < N) {
        const float *wsc = ws + (size_t)n * (size_t)NG;
        for (int g = lane; g < NG; g += 32) cs[nl * NG + g] = sxs[g] * wsc[g];
    }
    __syncthreads();
    if (n >= N) return;
    const int8_t *Wrow = W + (size_t)n * (size_t)K;
    const float *csr = cs + nl * NG;
    /* two independent accumulators: the dp4a->cvt->mul->add chains overlap
     * (the single-accumulator version is latency-bound at ~28% of peak BW). */
    float acc0 = 0.0f, acc1 = 0.0f;
    int k = lane * 4;
    for (; k + 128 < K; k += 256) {
        const int32_t wv0 = *reinterpret_cast<const int32_t *>(Wrow + k);
        const int32_t wv1 = *reinterpret_cast<const int32_t *>(Wrow + k + 128);
        const int32_t xv0 = *reinterpret_cast<const int32_t *>(sxi + k);
        const int32_t xv1 = *reinterpret_cast<const int32_t *>(sxi + k + 128);
        acc0 += (float)__dp4a(wv0, xv0, 0) * csr[k >> 5];
        acc1 += (float)__dp4a(wv1, xv1, 0) * csr[(k + 128) >> 5];
    }
    for (; k < K; k += 128) {
        acc0 += (float)__dp4a(*reinterpret_cast<const int32_t *>(Wrow + k),
                              *reinterpret_cast<const int32_t *>(sxi + k), 0) * csr[k >> 5];
    }
    float acc = acc0 + acc1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[n] = acc;
}

/* bf16 gemv (block-per-output) with a fused silu epilogue: y = silu(scale*acc).
 * Used for the HC down projection, whose output always feeds act() -- removes
 * one kernel launch (and its dispatch gap) from every gr_read. */
__global__ void gemv_bf16_silu_block_kernel(const uint16_t *__restrict__ W,
                                            const float *__restrict__ x,
                                            float *__restrict__ y, int K, int N,
                                            float scale) {
    extern __shared__ float sx[];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int n = blockIdx.x;
    if (n >= N) return;
    const uint16_t *Wcol = W + (size_t)n * (size_t)K;
    float acc = 0.0f;
    const int vlim = (K % 8 == 0) ? (K & ~255) : 0;
    int k = tid * 8;
    for (; k + 7 < vlim; k += blockDim.x * 8) {
        const uint4 v = *reinterpret_cast<const uint4 *>(Wcol + k);
        acc += sx[k + 0] * __uint_as_float(v.x << 16);
        acc += sx[k + 1] * __uint_as_float(v.x & 0xffff0000u);
        acc += sx[k + 2] * __uint_as_float(v.y << 16);
        acc += sx[k + 3] * __uint_as_float(v.y & 0xffff0000u);
        acc += sx[k + 4] * __uint_as_float(v.z << 16);
        acc += sx[k + 5] * __uint_as_float(v.z & 0xffff0000u);
        acc += sx[k + 6] * __uint_as_float(v.w << 16);
        acc += sx[k + 7] * __uint_as_float(v.w & 0xffff0000u);
    }
    for (int kk = vlim + tid; kk < K; kk += blockDim.x)
        acc += sx[kk] * __uint_as_float((uint32_t)Wcol[kk] << 16);
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const int nw = ((int)blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += red[w];
        const float v = scale * s;
        y[n] = v * (1.0f / (1.0f + expf(-v)));   /* silu(scale*acc), as act_kernel */
    }
}

/* Batched expert dequant GEMV: block (e, col-chunk); expert e's matrix base
 * = table[toff + idx[e]] (device pointer). y [n_exp, N]. Same warp-per-column
 * dequant body as gemv_q_kernel. */
template <int QT>
__global__ void expert_gemv_kernel(const long long *__restrict__ table,
                                   const int *__restrict__ idx0,
                                   const float *__restrict__ x0, float *__restrict__ y0,
                                   int K, int N, int n_exp, int toff, int per_expert,
                                   int ld_x, int ld_idx, int ld_y) {
    const int tok = blockIdx.y;
    const int *__restrict__ idx = idx0 + (long long)tok * ld_idx;
    const float *__restrict__ x = x0 + (long long)tok * ld_x;
    float *__restrict__ y = y0 + (long long)tok * ld_y;
    extern __shared__ float sx[];
    __shared__ int8_t kb[16];
    if constexpr (QT == SCOREH_IQ4_XS) {
        if (threadIdx.x < 16) kb[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int cpb = blockDim.x >> 5;
    const int nb = (N + cpb - 1) / cpb;
    const int e = blockIdx.x / nb;
    if (e >= n_exp) return;
    // per_expert=1: expert e reads its own input row x[e*K..] (down proj, whose
    // input is the per-expert post-silu hidden [n_exp, K]); =0: all experts share
    // x[0..K] (gate/up, same MoE input).
    const float *xe = x + (per_expert ? (size_t)e * K : 0);
    /* Pure-copy staging (shared by this block's cpb warps): float4 when the base
     * is 16-byte aligned cuts the scalar loads; same smem bytes -> the dequant
     * dot below is bit-identical. */
    if ((((uintptr_t)xe) & 15u) == 0) {
        const int n4 = K & ~3;
        int i = tid * 4;
        for (; i < n4; i += blockDim.x * 4) {
            const float4 v = *reinterpret_cast<const float4 *>(xe + i);
            *reinterpret_cast<float4 *>(sx + i) = v;
        }
        for (int j = n4 + tid; j < K; j += blockDim.x) sx[j] = xe[j];
    } else {
        for (int i = tid; i < K; i += blockDim.x) sx[i] = xe[i];
    }
    __syncthreads();
    const int n = (blockIdx.x - e * nb) * cpb + warp;
    if (n >= N) return;
    const uint8_t *W = (const uint8_t *)(uintptr_t)table[toff + idx[e]];
    const int BB = dev_block_bytes(QT);
    const uint8_t *Wcol = W + (size_t)n * (size_t)(K >> 8) * (size_t)BB;
    const int nblocks = K >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        float w8[8];
        deq8<QT>(Wcol + (size_t)b * BB, lane * 8, w8, kb);
        const int k0 = (b << 8) + (lane << 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc += sx[k0 + j] * w8[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)e * N + n] = acc;
}

/* Fused gate+up+SwiGLU expert GEMV (P1 MoE fusion #1, 2026-12-11): replaces
 * the gate expert_gemv + up expert_gemv + silu_mul with ONE kernel per layer.
 * Per (expert, column n): g = dot(Wg[n], x), u = dot(Wu[n], x), h[n] = silu(g)*u.
 * The dequant/FMA body per matrix is expert_gemv_kernel's verbatim (same lane
 * stride, same warp-reduce offsets) and the silu expression matches
 * silu_mul_kernel, so h is BIT-IDENTICAL to the split path; the g/u
 * intermediates never exist (one fewer buffer round-trip, two fewer launches).
 * gate/up share the MoE input x (per_expert=0); the etable layout is
 * [gates(n_experts)|ups(n_experts)|downs(n_experts)], so up lives at
 * table[up_off + idx[e]] with up_off = n_experts (NOT the top-k count). */
template <int QT>
__global__ void expert_gemv_gate_up_silu_kernel(const long long *__restrict__ table,
                                                const int *__restrict__ idx0,
                                                const float *__restrict__ x0,
                                                float *__restrict__ h0,
                                                int K, int N, int n_exp, int up_off,
                                                int ld_x, int ld_idx, int ld_h) {
    const int tok = blockIdx.y;
    const int *__restrict__ idx = idx0 + (long long)tok * ld_idx;
    const float *__restrict__ x = x0 + (long long)tok * ld_x;
    float *__restrict__ h = h0 + (long long)tok * ld_h;
    extern __shared__ float sx[];
    __shared__ int8_t kb[16];
    if constexpr (QT == SCOREH_IQ4_XS) {
        if (threadIdx.x < 16) kb[threadIdx.x] = c_kvalues_iq4nl[threadIdx.x];
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int cpb = blockDim.x >> 5;
    const int nb = (N + cpb - 1) / cpb;
    const int e = blockIdx.x / nb;
    if (e >= n_exp) return;
    /* Pure-copy staging (shared by this block's cpb warps): float4 when the base
     * is 16-byte aligned cuts the scalar loads; same smem bytes -> the dequant
     * dot below is bit-identical. */
    if ((((uintptr_t)x) & 15u) == 0) {
        const int n4 = K & ~3;
        int i = tid * 4;
        for (; i < n4; i += blockDim.x * 4) {
            const float4 v = *reinterpret_cast<const float4 *>(x + i);
            *reinterpret_cast<float4 *>(sx + i) = v;
        }
        for (int j = n4 + tid; j < K; j += blockDim.x) sx[j] = x[j];
    } else {
        for (int i = tid; i < K; i += blockDim.x) sx[i] = x[i];
    }
    __syncthreads();
    const int n = (blockIdx.x - e * nb) * cpb + warp;
    if (n >= N) return;
    const int ex = idx[e];
    const uint8_t *Wg = (const uint8_t *)(uintptr_t)table[ex];
    const uint8_t *Wu = (const uint8_t *)(uintptr_t)table[up_off + ex];
    const int BB = dev_block_bytes(QT);
    const int nblocks = K >> 8;
    const uint8_t *gcol = Wg + (size_t)n * (size_t)nblocks * (size_t)BB;
    const uint8_t *ucol = Wu + (size_t)n * (size_t)nblocks * (size_t)BB;
    float accg = 0.0f, accu = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        float w8g[8], w8u[8];
        deq8<QT>(gcol + (size_t)b * BB, lane * 8, w8g, kb);
        deq8<QT>(ucol + (size_t)b * BB, lane * 8, w8u, kb);
        const int k0 = (b << 8) + (lane << 3);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            accg += sx[k0 + j] * w8g[j];
            accu += sx[k0 + j] * w8u[j];
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        accg += __shfl_down_sync(0xffffffffu, accg, off);
        accu += __shfl_down_sync(0xffffffffu, accu, off);
    }
    if (lane == 0) {
        const float v = accg;
        h[(size_t)e * N + n] = (v * (1.0f / (1.0f + expf(-v)))) * accu;  /* silu(g)*u */
    }
}

int scoreh_gemv_bf16_dev(const uint16_t *dW, const float *dx, float *dy, long long K, long long N) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0) { set_err("gemv_bf16_dev: bad args"); return 1; }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_bf16_dev: K too large"); return 2; }
    if (N <= 1024) {
        gemv_bf16_block_kernel<<<(unsigned)N, GEMV_THREADS, smem, g_stream>>>(dW, dx, dy, (int)K, (int)N);
    } else {
        const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
        gemv_bf16_kernel<<<blocks, GEMV_THREADS, smem, g_stream>>>(dW, dx, dy, (int)K, (int)N);
    }
    return launch_async("gemv_bf16_dev");
}

int scoreh_gemv_bf16_silu_dev(const uint16_t *dW, const float *dx, float *dy,
                              long long K, long long N, float scale) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0) { set_err("gemv_bf16_silu_dev: bad args"); return 1; }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_bf16_silu_dev: K too large"); return 2; }
    if (N > 1024) { set_err("gemv_bf16_silu_dev: N too large"); return 3; }
    gemv_bf16_silu_block_kernel<<<(unsigned)N, GEMV_THREADS, smem, g_stream>>>(
        dW, dx, dy, (int)K, (int)N, scale);
    return launch_async("gemv_bf16_silu_dev");
}

/* Two rows per block variant of gemv_bf16_silu_block_kernel: the 1-row kernel
 * stages the whole K-float activation into shared memory once PER ROW (256 rows
 * x 32KB = 8MB of staging for a 4MB weight — two thirds of its traffic at the
 * HC down shape). Here 512 threads handle two rows: one staging serves both, and
 * each row's dot keeps the exact 256-thread striding of the 1-row kernel, so the
 * results are bit-identical. Requires N even (grid = N/2).
 *
 * NC (multi-column) extension, 2026-12-11 (OVERTAKE_ROADMAP P0): one block
 * computes `ncols` activation columns (x + c*x_stride, y + c*y_stride); each
 * (row, column) keeps the exact 256-thread striding + reduction + silu of the
 * single-column kernel, so every column is BIT-IDENTICAL to a single-column
 * call (bit-invariance contract). The weight rows are L1-resident across the
 * column loop — one weight read serves all ncols columns (prefill batching).
 * ncols=1 reproduces the original behaviour exactly. */
__global__ void gemv_bf16_silu_block2_kernel(const uint16_t *__restrict__ W,
                                             const float *__restrict__ x,
                                             float *__restrict__ y, int K, int N,
                                             float scale, int ncols,
                                             long long x_stride, long long y_stride) {
    extern __shared__ float sx[];
    __shared__ float red[2][32];
    const int tid = threadIdx.x;
    const int r = tid >> 8;            /* 0 or 1: the row this thread serves */
    const int lt = tid & 255;          /* per-row thread index (matches 1-row) */
    const int n = blockIdx.x * 2 + r;
    const uint16_t *Wcol = W + (size_t)n * (size_t)K;
    const int vlim = (K % 8 == 0) ? (K & ~255) : 0;
    const int lane = lt & 31, warp = lt >> 5;
    for (int c = 0; c < ncols; ++c) {
        const float *xc = x + (size_t)c * x_stride;
        /* Staging is a pure copy: float4 when the base is 16-byte aligned (it is
         * for the contiguous decode path) cuts the 16 scalar loads/thread to 4.
         * Same data in smem -> the dot below is bit-identical. */
        if ((((uintptr_t)xc) & 15u) == 0) {
            const int n4 = K & ~3;
            int i = tid * 4;
            for (; i < n4; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4 *>(xc + i);
                *reinterpret_cast<float4 *>(sx + i) = v;
            }
            for (int j = n4 + tid; j < K; j += blockDim.x) sx[j] = xc[j];
        } else {
            for (int i = tid; i < K; i += blockDim.x) sx[i] = xc[i];
        }
        __syncthreads();
        float acc = 0.0f;
        int k = lt * 8;
        for (; k + 7 < vlim; k += 256 * 8) {
            const uint4 v = *reinterpret_cast<const uint4 *>(Wcol + k);
            acc += sx[k + 0] * __uint_as_float(v.x << 16);
            acc += sx[k + 1] * __uint_as_float(v.x & 0xffff0000u);
            acc += sx[k + 2] * __uint_as_float(v.y << 16);
            acc += sx[k + 3] * __uint_as_float(v.y & 0xffff0000u);
            acc += sx[k + 4] * __uint_as_float(v.z << 16);
            acc += sx[k + 5] * __uint_as_float(v.z & 0xffff0000u);
            acc += sx[k + 6] * __uint_as_float(v.w << 16);
            acc += sx[k + 7] * __uint_as_float(v.w & 0xffff0000u);
        }
        for (int kk = vlim + lt; kk < K; kk += 256)
            acc += sx[kk] * __uint_as_float((uint32_t)Wcol[kk] << 16);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) red[r][warp] = acc;
        __syncthreads();
        if (lt == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += red[r][w];
            const float v = scale * s;
            y[(size_t)c * y_stride + n] = v * (1.0f / (1.0f + expf(-v)));  /* silu(scale*acc) */
        }
        __syncthreads();
    }
}

int scoreh_gemv_bf16_silu2_dev(const uint16_t *dW, const float *dx, float *dy,
                               long long K, long long N, float scale) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || (N % 2) != 0 || N > 2048) {
        set_err("gemv_bf16_silu2_dev: bad args"); return 1;
    }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_bf16_silu2_dev: K too large"); return 2; }
    gemv_bf16_silu_block2_kernel<<<(unsigned)(N / 2), 512, smem, g_stream>>>(
        dW, dx, dy, (int)K, (int)N, scale, 1, 0, 0);
    return launch_async("gemv_bf16_silu2_dev");
}

/* NC (multi-column) bf16 silu gemv — OVERTAKE_ROADMAP P0. One block computes
 * `ncols` activation columns with one weight read (L1-resident across the column
 * loop); each (row, column) is bit-identical to a single-column call. x/y are
 * [ncols][K] / [ncols][N] with column strides x_stride / y_stride. */
int scoreh_gemv_bf16_silu2_nc_dev(const uint16_t *dW, const float *dx, float *dy,
                                  long long K, long long N, float scale, int ncols,
                                  long long x_stride, long long y_stride) {
    t_err[0] = '\0';
    if (!dW || !dx || !dy || K <= 0 || N <= 0 || (N % 2) != 0 || N > 2048 || ncols <= 0) {
        set_err("gemv_bf16_silu2_nc_dev: bad args"); return 1;
    }
    const size_t smem = (size_t)K * sizeof(float);
    if (smem > 48u * 1024u) { set_err("gemv_bf16_silu2_nc_dev: K too large"); return 2; }
    gemv_bf16_silu_block2_kernel<<<(unsigned)(N / 2), 512, smem, g_stream>>>(
        dW, dx, dy, (int)K, (int)N, scale, ncols, x_stride, y_stride);
    return launch_async("gemv_bf16_silu2_nc_dev");
}

int scoreh_gemv_int8_dev(const int8_t *dW, const float *dws, const float *dx,
                         float *dy, long long K, long long N) {
    t_err[0] = '\0';
    if (!dW || !dws || !dx || !dy || K <= 0 || N <= 0 || (K % 32) != 0) {
        set_err("gemv_int8_dev: bad args"); return 1;
    }
    const size_t smem = (size_t)K * 4 + (size_t)K
                      + (size_t)(K >> 5) * 4 * (1 + GEMV_COLS);   /* + per-row combined scales */
    if (smem > 48u * 1024u) { set_err("gemv_int8_dev: K too large"); return 2; }
    const unsigned blocks = (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    gemv_int8_kernel<<<blocks, GEMV_THREADS, smem, g_stream>>>(dW, dws, dx, dy, (int)K, (int)N);
    return launch_async("gemv_int8_dev");
}

int scoreh_act_quant_q8_0_dev(const float *dx, uint8_t *dblocks, float *dscales, long long n) {
    t_err[0] = '\0';
    if (!dx || !dblocks || !dscales || n <= 0 || (n % 32) != 0) {
        set_err("act_quant_q8_0_dev: bad args"); return 1;
    }
    const long long n_blocks = n / 32;
    const int threads = 256;
    const unsigned ngrid = (unsigned)((n_blocks + threads - 1) / threads);
    quantize_q8_0_act_kernel<<<ngrid, threads, 0, g_stream>>>(dx, dblocks, dscales, n_blocks);
    return launch_async("act_quant_q8_0_dev");
}

int scoreh_act_quant_q8_K_dev(const float *dx, uint8_t *dblocks, long long n) {
    t_err[0] = '\0';
    if (!dx || !dblocks || n <= 0 || (n % 256) != 0) {
        set_err("act_quant_q8_K_dev: bad args"); return 1;
    }
    const long long n_blocks = n / 256;
    const int threads = 128;
    const unsigned ngrid = (unsigned)((n_blocks + threads - 1) / threads);
    quantize_q8_K_act_kernel<<<ngrid, threads, 0, g_stream>>>(dx, dblocks, n_blocks);
    return launch_async("act_quant_q8_K_dev");
}

int scoreh_act_quant_q8_1_dev(const float *dx, uint8_t *dblocks, long long n) {
    t_err[0] = '\0';
    if (!dx || !dblocks || n <= 0 || (n % 32) != 0) {
        set_err("act_quant_q8_1_dev: bad args"); return 1;
    }
    const long long n_blocks = n / 32;
    const int threads = 256;   /* 8 warps per block; one warp per q8_1 block */
    const unsigned ngrid = (unsigned)((n_blocks * 32 + threads - 1) / threads);
    quantize_q8_1_act_kernel<<<ngrid, threads, 0, g_stream>>>(dx, dblocks, n_blocks);
    return launch_async("act_quant_q8_1_dev");
}

/* ---- mmvq Q8_0 decode GEMV: Q8_0 weights x Q8_1 activations -----------------
 * llama.cpp/the reference engine mmvq structure: one warp per output row, lane L owns the
 * k = L, L+32, ... stride over nb*ipb (kbx, iqs) pairs, each pair does VDR_Q8_0
 * = 2 dp4a of 4 codes (weight codes x activation codes, exact int32), scaled by
 * the two fp16 block scales; the lane partials reduce by butterfly (warp_sum).
 * Q8_0 (Fmt<8>): qk=32, ipb=4, step=2, iqs = 2*(k%4). w blocks are 34B
 * {fp16 d, int8 qs[32]}; activation blocks 36B {fp16 d, fp16 s, int8 qs[32]}. */
__device__ __forceinline__ float scoreh_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float vec_dot_q8_0_q8_1_dev(const uint8_t *__restrict__ wblk,
                                                        const uint8_t *__restrict__ ablk,
                                                        int iqs) {
    /* Q8_0 codes sit at block offset 2 (2-byte aligned, NOT 4) and rows stride
     * by 34 (2 mod 4), so the weight word is read as a uint16 pair — llama.cpp's
     * get_int_b2. Q8_1 codes sit at offset 4 (4-byte aligned) -> get_int_b4. */
    const uint8_t *wq = wblk + 2;
    const int8_t *aq = (const int8_t *)(ablk + 4);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {   /* VDR_Q8_0 = 2 */
        const int off = (iqs + i) * 4;
        const uint16_t *w16 = reinterpret_cast<const uint16_t *>(wq + off);
        const int wv = (int)w16[0] | ((int)w16[1] << 16);
        const int av = *reinterpret_cast<const int *>(aq + off);
        sumi = __dp4a(wv, av, sumi);
    }
    const float d8_0 = __half2float(*reinterpret_cast<const __half *>(wblk));
    const float d8_1 = __low2float(*reinterpret_cast<const __half2 *>(ablk));
    return d8_0 * d8_1 * (float)sumi;
}

__device__ __forceinline__ float row_dot_q8_0(const uint8_t *__restrict__ wr,
                                              const uint8_t *__restrict__ x, int nb, int lane) {
    float s = 0.0f;
    for (int k = lane; k < nb * 4; k += 32) {
        const int kbx = k >> 2;          /* k / ipb(=4) */
        const int iqs = 2 * (k & 3);     /* step(=2) * (k % 4) */
        s += vec_dot_q8_0_q8_1_dev(wr + (size_t)kbx * 34, x + (size_t)kbx * 36, iqs);
    }
    return scoreh_warp_sum(s);
}

__global__ void __launch_bounds__(128) mmvq_q8_0_kernel(const uint8_t *__restrict__ w,
                                                        size_t row_bytes,
                                                        const uint8_t *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 32;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot_q8_0(wr, x + (size_t)c * nb * 36, nb, lane);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

/* ncols columns share the weight word pair and the weight block scale. Bit-identical
 * to mmvq_q8_0_kernel: same per-column k order, same factors in the same order, same
 * warp reduction. */
#define Q8N_NC_MAX 64

__global__ void __launch_bounds__(128) mmvq_q8_0_nc_kernel(const uint8_t *__restrict__ w,
                                                           size_t row_bytes,
                                                           const uint8_t *__restrict__ x,
                                                           float *__restrict__ y,
                                                           int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 32;
    const int nc = ncols > Q8N_NC_MAX ? Q8N_NC_MAX : ncols;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    float acc[Q8N_NC_MAX];
#pragma unroll 8
    for (int c = 0; c < Q8N_NC_MAX; ++c) acc[c] = 0.0f;
    for (int k = lane; k < nb * 4; k += 32) {
        const int kbx = k >> 2;
        const int iqs = 2 * (k & 3);
        const uint8_t *wblk = wr + (size_t)kbx * 34;
        const float d8_0 = __half2float(*reinterpret_cast<const __half *>(wblk));
        const uint8_t *wq = wblk + 2;
        int wv[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint16_t *w16 = reinterpret_cast<const uint16_t *>(wq + (iqs + i) * 4);
            wv[i] = (int)w16[0] | ((int)w16[1] << 16);
        }
        for (int c = 0; c < nc; ++c) {
            const uint8_t *ablk = x + (size_t)c * nb * 36 + (size_t)kbx * 36;
            const int8_t *aq = (const int8_t *)(ablk + 4);
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int off = (iqs + i) * 4;
                sumi = __dp4a(wv[i], *reinterpret_cast<const int *>(aq + off), sumi);
            }
            const float d8_1 = __low2float(*reinterpret_cast<const __half2 *>(ablk));
            acc[c] += d8_0 * d8_1 * (float)sumi;
        }
    }
    for (int c = 0; c < nc; ++c) {
        const float s = scoreh_warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

int scoreh_mmvq_q8_0_nc_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                            int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || ncols > Q8N_NC_MAX ||
        (n_in % 32) != 0) {
        set_err("mmvq_q8_0_nc: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q8_0_nc_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y,
                                                      n_in, n_out, ncols);
    return launch_async("mmvq_q8_0_nc");
}

int scoreh_mmvq_q8_0_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                         int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % 32) != 0) {
        set_err("mmvq_q8_0_dev: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q8_0_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y, n_in, n_out, ncols);
    return launch_async("mmvq_q8_0_dev");
}

/* PAIR (the reference engine decode_mv pillar 2): gate and up in ONE launch — both row dots
 * share the same Q8_1 activation image, and the silu*up epilogue replaces the
 * separate silu_mul launch. Bit-identical: same row_dot_q8_0 per row and the
 * epilogue expression is silu_mul_kernel's verbatim. */
__global__ void __launch_bounds__(128) mmvq_q8_0_pair_silu_kernel(
        const uint8_t *__restrict__ wg, const uint8_t *__restrict__ wu,
        size_t row_bytes, const uint8_t *__restrict__ x, float *__restrict__ h,
        int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 32;
    const float g = row_dot_q8_0(wg + (size_t)row * row_bytes, x, nb, lane);
    const float u = row_dot_q8_0(wu + (size_t)row * row_bytes, x, nb, lane);
    if (lane == 0) h[row] = (g * (1.0f / (1.0f + expf(-g)))) * u;
}

int scoreh_mmvq_q8_0_pair_silu_dev(const uint8_t *wg, const uint8_t *wu, long long row_bytes,
                                   const uint8_t *x, float *h, int n_in, int n_out) {
    t_err[0] = '\0';
    if (!wg || !wu || !x || !h || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) {
        set_err("mmvq_q8_0_pair_silu_dev: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q8_0_pair_silu_kernel<<<grid, block, 0, g_stream>>>(
        wg, wu, (size_t)row_bytes, x, h, n_in, n_out);
    return launch_async("mmvq_q8_0_pair_silu_dev");
}

/* ---- mmvq Q5_K decode GEMV: Q5_K weights x Q8_1 activations -----------------
 * Clean per-block structure mirroring the numpy reference (scoreh/mmvq.py):
 * one warp per output row, lane L owns weight blocks L, L+32, ... Each 256-value
 * block (8 sub-blocks of 32) is decoded — 5-bit codes from qs/qh, 6-bit
 * scale/min from the 12-byte scales via the quants.c kmask repack — and dotted
 * against its 8 Q8_1 activation blocks with dp4a, then d*sum(d8*sc*dot1) -
 * dmin*sum(d8*m*dot2). the reference engine's exact mmvq (kbx,iqs) lane tiling is NOT
 * reproduced (its bq8_offset/j/jm indexing is bit-packed for its own warp
 * layout); the per-block contribution is identical, so kernel ~= numpy within
 * float order, and bit-exactness vs the reference engine is the end-to-end window step. */
__device__ __forceinline__ void scoreh_unpack_k_scales(const uint8_t *__restrict__ scales,
                                                           uint8_t *sc, uint8_t *mn) {
    uint32_t utmp[4];
    utmp[0] = (uint32_t)scales[0] | ((uint32_t)scales[1] << 8) |
              ((uint32_t)scales[2] << 16) | ((uint32_t)scales[3] << 24);
    utmp[1] = (uint32_t)scales[4] | ((uint32_t)scales[5] << 8) |
              ((uint32_t)scales[6] << 16) | ((uint32_t)scales[7] << 24);
    utmp[2] = (uint32_t)scales[8] | ((uint32_t)scales[9] << 8) |
              ((uint32_t)scales[10] << 16) | ((uint32_t)scales[11] << 24);
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0f) | (((utmp[1] >> 6) & 0x03030303) << 4);
    const uint32_t uaux = utmp[1] & 0x3f3f3f3f;
    utmp[1] = (utmp[2] & 0x0f0f0f0f) | (((utmp[0] >> 6) & 0x03030303) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f3f3f;
    const uint8_t *b = (const uint8_t *)utmp;
#pragma unroll
    for (int i = 0; i < 8; ++i) { sc[i] = b[i]; mn[i] = b[8 + i]; }
}

// 5-bit codes (0..31) for sub-block s: group g=s>>1, half=s&1; qh bit 2g/2g+1.
__device__ __forceinline__ void scoreh_q5_K_subblock_codes(const uint8_t *__restrict__ qs,
                                                            const uint8_t *__restrict__ qh,
                                                            int s, int *codes) {
    const int g = s >> 1;
    const uint32_t bit = (s & 1) ? (1u << (2 * g + 1)) : (1u << (2 * g));
    const uint8_t *q4 = qs + g * 32;
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const int nib = (s & 1) ? (q4[l] >> 4) : (q4[l] & 0xF);
        codes[l] = nib + ((qh[l] & bit) ? 16 : 0);
    }
}

__device__ __forceinline__ float block_contrib_q5_K(const uint8_t *__restrict__ blk,
                                                     const uint8_t *__restrict__ acts) {
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));         // dm.x
    const float dmin = __half2float(*reinterpret_cast<const __half *>(blk + 2));  // dm.y
    uint8_t sc[8], mn[8];
    scoreh_unpack_k_scales(blk + 4, sc, mn);
    const uint8_t *qs = blk + 48, *qh = blk + 16;
    float sumf_d = 0.0f, sumf_m = 0.0f;
    int codes[32];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        scoreh_q5_K_subblock_codes(qs, qh, s, codes);
        const uint8_t *ab = acts + s * 36;                        // one Q8_1 block
        const float d8 = __low2float(*reinterpret_cast<const __half2 *>(ab));
        const int *act = reinterpret_cast<const int *>(ab + 4);   // 8 int32 = 32 int8
        int dot1 = 0, dot2 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int cp = codes[4 * j] | (codes[4 * j + 1] << 8) |
                           (codes[4 * j + 2] << 16) | (codes[4 * j + 3] << 24);
            dot1 = __dp4a(cp, act[j], dot1);
            dot2 = __dp4a(0x01010101, act[j], dot2);
        }
        sumf_d += d8 * (float)((int)sc[s] * dot1);
        sumf_m += d8 * (float)((int)mn[s] * dot2);
    }
    return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float row_dot_q5_K(const uint8_t *__restrict__ wr,
                                              const uint8_t *__restrict__ x, int nb, int lane) {
    float s = 0.0f;
    for (int b = lane; b < nb; b += 32)
        s += block_contrib_q5_K(wr + (size_t)b * 176, x + (size_t)b * 288);
    return scoreh_warp_sum(s);
}

__global__ void __launch_bounds__(128) mmvq_q5_K_kernel(const uint8_t *__restrict__ w,
                                                        size_t row_bytes,
                                                        const uint8_t *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 256;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot_q5_K(wr, x + (size_t)c * nb * 288, nb, lane);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

/* ncols columns share one unpack per block. Bit-identical to the loop above: the
 * per-column block order (lane-strided ascending) and the warp reduction are the same,
 * and the block contribution is collapsed with the same d/dmin factors. */
#define Q5K_NC_MAX 64

__global__ void __launch_bounds__(128) mmvq_q5_K_nc_kernel(const uint8_t *__restrict__ w,
                                                           size_t row_bytes,
                                                           const uint8_t *__restrict__ x,
                                                           float *__restrict__ y,
                                                           int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 256;
    const int nc = ncols > Q5K_NC_MAX ? Q5K_NC_MAX : ncols;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    float acc[Q5K_NC_MAX];
#pragma unroll 8
    for (int c = 0; c < Q5K_NC_MAX; ++c) acc[c] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t *blk = wr + (size_t)b * 176;
        const float d = __half2float(*reinterpret_cast<const __half *>(blk));
        const float dmin = __half2float(*reinterpret_cast<const __half *>(blk + 2));
        uint8_t sc[8], mn[8];
        scoreh_unpack_k_scales(blk + 4, sc, mn);
        const uint8_t *qs = blk + 48, *qh = blk + 16;
        int codes[32];
        for (int c = 0; c < nc; ++c) {
            const uint8_t *acts = x + (size_t)c * nb * 288 + (size_t)b * 288;
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                scoreh_q5_K_subblock_codes(qs, qh, sb, codes);
                const uint8_t *ab = acts + sb * 36;
                const float d8 = __low2float(*reinterpret_cast<const __half2 *>(ab));
                const int *act = reinterpret_cast<const int *>(ab + 4);
                int dot1 = 0, dot2 = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int cp = codes[4 * j] | (codes[4 * j + 1] << 8) |
                                   (codes[4 * j + 2] << 16) | (codes[4 * j + 3] << 24);
                    dot1 = __dp4a(cp, act[j], dot1);
                    dot2 = __dp4a(0x01010101, act[j], dot2);
                }
                sumf_d += d8 * (float)((int)sc[sb] * dot1);
                sumf_m += d8 * (float)((int)mn[sb] * dot2);
            }
            acc[c] += d * sumf_d - dmin * sumf_m;
        }
    }
    for (int c = 0; c < nc; ++c) {
        const float s = scoreh_warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

int scoreh_mmvq_q5_K_nc_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                            int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || ncols > Q5K_NC_MAX ||
        (n_in % 256) != 0) {
        set_err("mmvq_q5_K_nc: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q5_K_nc_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y,
                                                      n_in, n_out, ncols);
    return launch_async("mmvq_q5_K_nc");
}

int scoreh_mmvq_q5_K_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                         int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % 256) != 0) {
        set_err("mmvq_q5_K_dev: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q5_K_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y, n_in, n_out, ncols);
    return launch_async("mmvq_q5_K_dev");
}

/* ---- mmvq Q4_K decode GEMV: Q4_K weights x Q8_1 activations -----------------
 * Q4_K = Q5_K minus the 5th bit: 144 B blocks (dm @0:4, scales[12] @4:16,
 * qs[128] @16:144), 4-bit codes 0..15, the same K-quant scale/min unpack and
 * Q8_1 dot. Same clean per-block dp4a structure as Q5_K. */
__device__ __forceinline__ void scoreh_q4_K_subblock_codes(const uint8_t *__restrict__ qs,
                                                            int s, int *codes) {
    const uint8_t *q4 = qs + (s >> 1) * 32;
#pragma unroll
    for (int l = 0; l < 32; ++l)
        codes[l] = (s & 1) ? (q4[l] >> 4) : (q4[l] & 0xF);
}

__device__ __forceinline__ float block_contrib_q4_K(const uint8_t *__restrict__ blk,
                                                     const uint8_t *__restrict__ acts) {
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));
    const float dmin = __half2float(*reinterpret_cast<const __half *>(blk + 2));
    uint8_t sc[8], mn[8];
    scoreh_unpack_k_scales(blk + 4, sc, mn);
    const uint8_t *qs = blk + 16;
    float sumf_d = 0.0f, sumf_m = 0.0f;
    int codes[32];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        scoreh_q4_K_subblock_codes(qs, s, codes);
        const uint8_t *ab = acts + s * 36;
        const float d8 = __low2float(*reinterpret_cast<const __half2 *>(ab));
        const int *act = reinterpret_cast<const int *>(ab + 4);
        int dot1 = 0, dot2 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int cp = codes[4 * j] | (codes[4 * j + 1] << 8) |
                           (codes[4 * j + 2] << 16) | (codes[4 * j + 3] << 24);
            dot1 = __dp4a(cp, act[j], dot1);
            dot2 = __dp4a(0x01010101, act[j], dot2);
        }
        sumf_d += d8 * (float)((int)sc[s] * dot1);
        sumf_m += d8 * (float)((int)mn[s] * dot2);
    }
    return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float row_dot_q4_K(const uint8_t *__restrict__ wr,
                                              const uint8_t *__restrict__ x, int nb, int lane) {
    float s = 0.0f;
    for (int b = lane; b < nb; b += 32)
        s += block_contrib_q4_K(wr + (size_t)b * 144, x + (size_t)b * 288);
    return scoreh_warp_sum(s);
}

__global__ void __launch_bounds__(128) mmvq_q4_K_kernel(const uint8_t *__restrict__ w,
                                                        size_t row_bytes,
                                                        const uint8_t *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 256;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot_q4_K(wr, x + (size_t)c * nb * 288, nb, lane);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

int scoreh_mmvq_q4_K_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                         int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % 256) != 0) {
        set_err("mmvq_q4_K_dev: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q4_K_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y, n_in, n_out, ncols);
    return launch_async("mmvq_q4_K_dev");
}

/* ---- mmvq Q6_K decode GEMV: Q6_K weights x Q8_1 activations -----------------
 * Q6_K is structurally DISTINCT from Q4_K/Q5_K (no K-quant scale/min packing):
 * 210 B blocks — ql[128] @0, qh[64] @128, scales[16] int8 @192, d half @208.
 * Signed 6-bit codes (-32..31) from ql/qh; 16 sub-blocks of 16 values each an
 * int8 scale; NO dmin (no min term). Q6_K's 16-value sub-blocks pair two-to-one
 * with Q8_1's 32-value blocks (sub-block s uses Q8_1 block s>>1 at offset 16*(s&1)).
 * dot = d * sum_s scale_s * d8_{s>>1} * dot1_s. Codes are signed, so each is
 * masked to uint8 (two's complement) before dp4a packs 4 per word. */
__device__ __forceinline__ void scoreh_q6_K_codes(const uint8_t *__restrict__ ql,
                                                   const uint8_t *__restrict__ qh,
                                                   int *codes) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint8_t *q4 = ql + j * 64;
        const uint8_t *qhl = qh + j * 32;
        const int base = j * 128;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            codes[base + l] = (int)((q4[l] & 0xF) | (((qhl[l] >> 0) & 3) << 4)) - 32;
            codes[base + l + 32] = (int)((q4[l + 32] & 0xF) | (((qhl[l] >> 2) & 3) << 4)) - 32;
            codes[base + l + 64] = (int)((q4[l] >> 4) | (((qhl[l] >> 4) & 3) << 4)) - 32;
            codes[base + l + 96] = (int)((q4[l + 32] >> 4) | (((qhl[l] >> 6) & 3) << 4)) - 32;
        }
    }
}

__device__ __forceinline__ float block_contrib_q6_K(const uint8_t *__restrict__ blk,
                                                     const uint8_t *__restrict__ acts) {
    const float d = __half2float(*reinterpret_cast<const __half *>(blk + 208));
    const int8_t *scales = reinterpret_cast<const int8_t *>(blk + 192);
    int codes[256];
    scoreh_q6_K_codes(blk, blk + 128, codes);
    float sumf = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const uint8_t *ab = acts + (s >> 1) * 36;                 // Q8_1 block s>>1
        const float d8 = __low2float(*reinterpret_cast<const __half2 *>(ab));
        const int *actp = reinterpret_cast<const int *>(ab + 4 + 16 * (s & 1));  // 16 int8
        int dot1 = 0;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t cp = (uint32_t)(uint8_t)codes[16 * s + 4 * m]
                              | ((uint32_t)(uint8_t)codes[16 * s + 4 * m + 1] << 8)
                              | ((uint32_t)(uint8_t)codes[16 * s + 4 * m + 2] << 16)
                              | ((uint32_t)(uint8_t)codes[16 * s + 4 * m + 3] << 24);
            dot1 = __dp4a((int)cp, actp[m], dot1);
        }
        sumf += d8 * (float)((int)scales[s] * dot1);
    }
    return d * sumf;
}

__device__ __forceinline__ float row_dot_q6_K(const uint8_t *__restrict__ wr,
                                              const uint8_t *__restrict__ x, int nb, int lane) {
    float s = 0.0f;
    for (int b = lane; b < nb; b += 32)
        s += block_contrib_q6_K(wr + (size_t)b * 210, x + (size_t)b * 288);
    return scoreh_warp_sum(s);
}

__global__ void __launch_bounds__(128) mmvq_q6_K_kernel(const uint8_t *__restrict__ w,
                                                        size_t row_bytes,
                                                        const uint8_t *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 256;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot_q6_K(wr, x + (size_t)c * nb * 288, nb, lane);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

int scoreh_mmvq_q6_K_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                         int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % 256) != 0) {
        set_err("mmvq_q6_K_dev: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_q6_K_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y, n_in, n_out, ncols);
    return launch_async("mmvq_q6_K_dev");
}

/* ---- mmvq IQ4_XS decode GEMV: IQ4_XS weights x Q8_1 activations -------------
 * block_iq4_xs = 136 B: d half @0, scales_h uint16 @2, scales_l[4] @4, qs[128]
 * @8. 4-bit codes mapped through the IQ4_NL codebook (16 int8 values); 8
 * sub-blocks of 32 values, each a 6-bit signed scale (ls-32) packed as 4 bits in
 * scales_l + 2 bits in scales_h; single d (no min term). Sub-blocks pair 1:1 with
 * Q8_1's 32-value blocks. dot = sum_s d*d8_s*(ls_s-32)*sum_v kvalues[code_v]*act_v.
 * The codebook lookup is not a plain byte op, so dot1 is a scalar lookup-sum
 * (the reference engine/llama.cpp SIMD-gather it; correctness first, gather is a later opt). */
__constant__ int8_t scoreh_k_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ void scoreh_iq4_XS_codes(const uint8_t *__restrict__ qs, int *codes) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint8_t *q16 = qs + s * 16;
#pragma unroll
        for (int v = 0; v < 16; ++v) {
            codes[s * 32 + v] = q16[v] & 0xF;
            codes[s * 32 + 16 + v] = q16[v] >> 4;
        }
    }
}

__device__ __forceinline__ void scoreh_iq4_XS_scales(uint16_t scales_h,
                                                      const uint8_t *__restrict__ scales_l,
                                                      int *scales) {
    unsigned h = scales_h;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        const unsigned sl = scales_l[idx];
        scales[2 * idx] = (int)((sl & 0xF) | ((h << 4) & 0x30));
        scales[2 * idx + 1] = (int)((sl >> 4) | ((h << 2) & 0x30));
        h >>= 4;
    }
}

__device__ __forceinline__ float block_contrib_iq4_XS(const uint8_t *__restrict__ blk,
                                                        const uint8_t *__restrict__ acts) {
    const float d = __half2float(*reinterpret_cast<const __half *>(blk));       // @0:2
    const uint16_t scales_h = *reinterpret_cast<const uint16_t *>(blk + 2);     // @2:4
    int codes[256], scales[8];
    scoreh_iq4_XS_codes(blk + 8, codes);                                         // qs @8:136
    scoreh_iq4_XS_scales(scales_h, blk + 4, scales);                             // scales_l @4:8
    float sumf = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint8_t *ab = acts + s * 36;
        const float d8 = __low2float(*reinterpret_cast<const __half2 *>(ab));
        const int8_t *act = reinterpret_cast<const int8_t *>(ab + 4);           // 32 int8
        int dot1 = 0;
#pragma unroll
        for (int v = 0; v < 32; ++v)
            dot1 += (int)scoreh_k_iq4nl[codes[s * 32 + v]] * (int)act[v];
        sumf += d8 * (float)((scales[s] - 32) * dot1);
    }
    return d * sumf;
}

__device__ __forceinline__ float row_dot_iq4_XS(const uint8_t *__restrict__ wr,
                                                 const uint8_t *__restrict__ x, int nb, int lane) {
    float s = 0.0f;
    for (int b = lane; b < nb; b += 32)
        s += block_contrib_iq4_XS(wr + (size_t)b * 136, x + (size_t)b * 288);
    return scoreh_warp_sum(s);
}

__global__ void __launch_bounds__(128) mmvq_iq4_XS_kernel(const uint8_t *__restrict__ w,
                                                          size_t row_bytes,
                                                          const uint8_t *__restrict__ x,
                                                          float *__restrict__ y,
                                                          int n_in, int n_out, int ncols) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / 256;
    const uint8_t *wr = w + (size_t)row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot_iq4_XS(wr, x + (size_t)c * nb * 288, nb, lane);
        if (lane == 0) y[(size_t)c * n_out + row] = s;
    }
}

int scoreh_mmvq_iq4_XS_dev(const uint8_t *w, long long row_bytes, const uint8_t *x, float *y,
                           int n_in, int n_out, int ncols) {
    t_err[0] = '\0';
    if (!w || !x || !y || n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % 256) != 0) {
        set_err("mmvq_iq4_XS_dev: bad args"); return 1;
    }
    const dim3 block(32, 4);
    const dim3 grid((unsigned)((n_out + 3) / 4));
    mmvq_iq4_XS_kernel<<<grid, block, 0, g_stream>>>(w, (size_t)row_bytes, x, y, n_in, n_out, ncols);
    return launch_async("mmvq_iq4_XS_dev");
}

/* Expert gemv with Q4_K weights kept in place (block-level dp4a). The 4-bit
 * codes (0..15) are used directly as int8 against a Q8 activation, and the
 * per-sub-block scale/min are applied analytically:
 *   sum_j (dd_s*q_j - dm_s) * x_j  =  dd_s * sum(q_j x_j)  -  dm_s * sum(x_j)
 * where sum(q*x) is the dp4a result (rescaled by the activation group scale)
 * and sum(x) is the per-32-group float sum computed once at kernel entry. */
__global__ void expert_gemv_q4k_dp4a_kernel(const long long *__restrict__ table,
                                            const int *__restrict__ idx,
                                            const float *__restrict__ x, float *__restrict__ y,
                                            int K, int N, int n_exp, int toff, int per_expert) {
    extern __shared__ char sh[];
    float *sx = reinterpret_cast<float *>(sh);
    int8_t *sxi = reinterpret_cast<int8_t *>(sh + (size_t)K * 4);
    float *sxs = reinterpret_cast<float *>(sh + (size_t)K * 4 + (size_t)K);
    float *sxsum = reinterpret_cast<float *>(sh + (size_t)K * 4 + (size_t)K + (size_t)(K >> 5) * 4);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int cpb = blockDim.x >> 5;
    const int nb = (N + cpb - 1) / cpb;
    const int e = blockIdx.x / nb;
    if (e >= n_exp) return;
    const float *xe = x + (per_expert ? (size_t)e * K : 0);
    for (int i = tid; i < K; i += blockDim.x) sx[i] = xe[i];
    __syncthreads();
    for (int g = tid; g < (K >> 5); g += blockDim.x) {
        const float *xg = sx + ((size_t)g << 5);
        float m = 0.0f, xsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) { m = fmaxf(m, fabsf(xg[j])); xsum += xg[j]; }
        const float s = (m > 0.0f) ? (m / 127.0f) : 1.0f;
        sxs[g] = s;
        sxsum[g] = xsum;
        const float inv = 1.0f / s;
#pragma unroll
        for (int j = 0; j < 32; ++j) sxi[((size_t)g << 5) + j] = (int8_t)__float2int_rn(xg[j] * inv);
    }
    __syncthreads();
    const int n = (blockIdx.x - e * nb) * cpb + warp;
    if (n >= N) return;
    const uint8_t *W = (const uint8_t *)(uintptr_t)table[toff + idx[e]];
    const int nblocks = K >> 8;
    const uint8_t *Wcol = W + (size_t)n * (size_t)nblocks * 144u;   /* Q4_K block = 144 B */
    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t *bl = Wcol + (size_t)b * 144u;
        const float d = scoreh_h2f(bl), dmin = scoreh_h2f(bl + 2);
        float dd[8], dm[8];
        kq_scale_min(bl + 4, dd, dm, d, dmin);
        const uint8_t *qs = bl + 16;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int s = (half << 2) + (lane >> 3);            /* sub-block 0..7 */
            const int elem = (b << 8) + (s << 5) + ((lane & 7) << 2);
            const uint32_t raw = *reinterpret_cast<const uint32_t *>(
                qs + ((s >> 1) << 5) + ((lane & 7) << 2));
            const uint32_t codes = ((s & 1) == 0) ? (raw & 0x0F0F0F0Fu)
                                                  : ((raw >> 4) & 0x0F0F0F0Fu);
            const int32_t xq = *reinterpret_cast<const int32_t *>(sxi + elem);
            const int g = elem >> 5;
            acc += (float)__dp4a((int)codes, xq, 0) * (dd[s] * sxs[g]);
            if ((lane & 7) == 0) acc -= dm[s] * sxsum[g];
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)e * N + n] = acc;
}

int scoreh_expert_gemv_q4k_dev(const long long *table, const int *idx, const float *x, float *y,
                               int K, int N, int n_exp, int toff, int per_expert) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !y || K <= 0 || N <= 0 || n_exp <= 0 || (K % 256) != 0) {
        set_err("expert_gemv_q4k_dev: bad args"); return 1;
    }
    const size_t smem = (size_t)K * 4 + (size_t)K + (size_t)(K >> 5) * 8;
    if (smem > 48u * 1024u) { set_err("expert_gemv_q4k_dev: K too large"); return 2; }
    const unsigned blocks = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    expert_gemv_q4k_dp4a_kernel<<<blocks, GEMV_THREADS, smem, g_stream>>>(
        table, idx, x, y, K, N, n_exp, toff, per_expert);
    return launch_async("expert_gemv_q4k_dev");
}

/* Expert gemv with IQ4_XS weights kept in place (block-level dot, reference-faithful
 * IQ4_XS quantized dot). The Q8_1 activation blocks are built in shared memory
 * (36 B per 32-value group, the same layout scoreh_act_quant_q8_1_dev emits);
 * each warp computes one output row with row_dot_iq4_XS (the 2c block math). */
__global__ void expert_gemv_iq4xs_kernel(const long long *__restrict__ table,
                                         const int *__restrict__ idx0,
                                         const float *__restrict__ x0, float *__restrict__ y0,
                                         int K, int N, int n_exp, int toff, int per_expert,
                                         int ld_x, int ld_idx, int ld_y) {
    /* blockIdx.y is the token; ld_* = 0 reproduces the single-token call exactly. */
    const int tok = blockIdx.y;
    const int *__restrict__ idx = idx0 + (long long)tok * ld_idx;
    const float *__restrict__ x = x0 + (long long)tok * ld_x;
    float *__restrict__ y = y0 + (long long)tok * ld_y;
    extern __shared__ char sh[];
    float *sx = reinterpret_cast<float *>(sh);
    uint8_t *sa = reinterpret_cast<uint8_t *>(sh + (size_t)K * 4);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int cpb = blockDim.x >> 5;
    const int nb = (N + cpb - 1) / cpb;
    const int e = blockIdx.x / nb;
    if (e >= n_exp) return;
    const float *xe = x + (per_expert ? (size_t)e * K : 0);
    for (int i = tid; i < K; i += blockDim.x) sx[i] = xe[i];
    __syncthreads();
    for (int g = tid; g < (K >> 5); g += blockDim.x) {
        const float *xg = sx + ((size_t)g << 5);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) m = fmaxf(m, fabsf(xg[j]));
        const float s = (m > 0.0f) ? (m / 127.0f) : 1.0f;
        uint8_t *ab = sa + (size_t)g * 36;
        *reinterpret_cast<__half *>(ab) = __float2half(s);
        *reinterpret_cast<__half *>(ab + 2) = __float2half(0.0f);   /* s unused by IQ4_XS dot */
        const float inv = 1.0f / s;
        int8_t *q = reinterpret_cast<int8_t *>(ab + 4);
#pragma unroll
        for (int j = 0; j < 32; ++j) q[j] = (int8_t)__float2int_rn(xg[j] * inv);
    }
    __syncthreads();
    const int n = (blockIdx.x - e * nb) * cpb + warp;
    if (n >= N) return;
    const uint8_t *W = (const uint8_t *)(uintptr_t)table[toff + idx[e]];
    const int nblocks = K >> 8;
    const uint8_t *Wcol = W + (size_t)n * (size_t)nblocks * 136u;   /* IQ4_XS block = 136 B */
    const float acc = row_dot_iq4_XS(Wcol, sa, nblocks, lane);
    if (lane == 0) y[(size_t)e * N + n] = acc;
}

int scoreh_expert_gemv_iq4xs_dev(const long long *table, const int *idx, const float *x, float *y,
                                 int K, int N, int n_exp, int toff, int per_expert) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !y || K <= 0 || N <= 0 || n_exp <= 0 || (K % 256) != 0) {
        set_err("expert_gemv_iq4xs_dev: bad args"); return 1;
    }
    const size_t smem = (size_t)K * 4 + (size_t)(K >> 5) * 36;
    if (smem > 48u * 1024u) { set_err("expert_gemv_iq4xs_dev: K too large"); return 2; }
    const unsigned blocks = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    expert_gemv_iq4xs_kernel<<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
        table, idx, x, y, K, N, n_exp, toff, per_expert, 0, 0, 0);
    return launch_async("expert_gemv_iq4xs_dev");
}

int scoreh_expert_gemv_iq4xs_nc_dev(const long long *table, const int *idx, const float *x,
                                    float *y, int K, int N, int n_exp, int toff, int per_expert,
                                    int C, int ld_x, int ld_idx, int ld_y) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !y || K <= 0 || N <= 0 || n_exp <= 0 || C <= 0 ||
        (K % 256) != 0) {
        set_err("expert_gemv_iq4xs_nc: bad args"); return 1;
    }
    const size_t smem = (size_t)K * 4 + (size_t)(K >> 5) * 36;
    if (smem > 48u * 1024u) { set_err("expert_gemv_iq4xs_nc: K too large"); return 2; }
    const unsigned bx = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    expert_gemv_iq4xs_kernel<<<dim3(bx, (unsigned)C), GEMV_THREADS, smem, g_stream>>>(
        table, idx, x, y, K, N, n_exp, toff, per_expert, ld_x, ld_idx, ld_y);
    return launch_async("expert_gemv_iq4xs_nc");
}

int scoreh_expert_gemv_nc_dev(const long long *table, const int *idx, const float *x,
                              float *y, int K, int N, int n_exp, int toff, int per_expert,
                              int C, int ld_x, int ld_idx, int ld_y, int qtype) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !y || K <= 0 || N <= 0 || n_exp <= 0 || C <= 0 ||
        (K % 256) != 0) {
        set_err("expert_gemv_nc: bad args"); return 1;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K) {
        set_err("expert_gemv_nc: qtype %d not supported", qtype); return 2;
    }
    const unsigned bx = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const size_t smem = (size_t)K * sizeof(float);
    const dim3 grid(bx, (unsigned)C);
    switch (qtype) {
        case SCOREH_IQ4_XS:
            expert_gemv_kernel<SCOREH_IQ4_XS><<<grid, GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, y, K, N, n_exp, toff, per_expert, ld_x, ld_idx, ld_y);
            break;
        case SCOREH_Q4_K:
            expert_gemv_kernel<SCOREH_Q4_K><<<grid, GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, y, K, N, n_exp, toff, per_expert, ld_x, ld_idx, ld_y);
            break;
        default:
            expert_gemv_kernel<SCOREH_Q5_K><<<grid, GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, y, K, N, n_exp, toff, per_expert, ld_x, ld_idx, ld_y);
            break;
    }
    return launch_async("expert_gemv_nc");
}

int scoreh_expert_gate_up_silu_nc_dev(const long long *table, const int *idx, const float *x,
                                      float *h, int K, int N, int n_exp, int up_off,
                                      int C, int ld_x, int ld_idx, int ld_h, int qtype) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !h || K <= 0 || N <= 0 || n_exp <= 0 || C <= 0 ||
        up_off < n_exp || (K % 256) != 0) {
        set_err("expert_gate_up_silu_nc: bad args"); return 1;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K) {
        set_err("expert_gate_up_silu_nc: qtype %d not supported", qtype); return 2;
    }
    const unsigned bx = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const size_t smem = (size_t)K * sizeof(float);
    const dim3 grid(bx, (unsigned)C);
    switch (qtype) {
        case SCOREH_IQ4_XS:
            expert_gemv_gate_up_silu_kernel<SCOREH_IQ4_XS><<<grid, GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, h, K, N, n_exp, up_off, ld_x, ld_idx, ld_h);
            break;
        case SCOREH_Q4_K:
            expert_gemv_gate_up_silu_kernel<SCOREH_Q4_K><<<grid, GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, h, K, N, n_exp, up_off, ld_x, ld_idx, ld_h);
            break;
        default:
            expert_gemv_gate_up_silu_kernel<SCOREH_Q5_K><<<grid, GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, h, K, N, n_exp, up_off, ld_x, ld_idx, ld_h);
            break;
    }
    return launch_async("expert_gate_up_silu_nc");
}

int scoreh_expert_gemv_dev(const long long *table, const int *idx, const float *x, float *y,
                           int K, int N, int n_exp, int toff, int qtype, int per_expert) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !y || K <= 0 || N <= 0 || n_exp <= 0 || (K % 256) != 0) {
        set_err("expert_gemv_dev: bad args"); return 1;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K) {
        set_err("expert_gemv_dev: qtype %d not supported", qtype); return 2;
    }
    const unsigned blocks = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const size_t smem = (size_t)K * sizeof(float);
    switch (qtype) {
        case SCOREH_IQ4_XS:
            expert_gemv_kernel<SCOREH_IQ4_XS><<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, y, K, N, n_exp, toff, per_expert, 0, 0, 0);
            break;
        case SCOREH_Q4_K:
            expert_gemv_kernel<SCOREH_Q4_K><<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, y, K, N, n_exp, toff, per_expert, 0, 0, 0);
            break;
        default:
            expert_gemv_kernel<SCOREH_Q5_K><<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, y, K, N, n_exp, toff, per_expert, 0, 0, 0);
            break;
    }
    return launch_async("expert_gemv_dev");
}

int scoreh_expert_gemv_gate_up_silu_dev(const long long *table, const int *idx, const float *x,
                                        float *h, int K, int N, int n_exp, int up_off,
                                        int qtype) {
    t_err[0] = '\0';
    if (!table || !idx || !x || !h || K <= 0 || N <= 0 || n_exp <= 0 || up_off < n_exp ||
        (K % 256) != 0) {
        set_err("expert_gemv_gate_up_silu_dev: bad args"); return 1;
    }
    if (qtype != SCOREH_IQ4_XS && qtype != SCOREH_Q4_K && qtype != SCOREH_Q5_K) {
        set_err("expert_gemv_gate_up_silu_dev: qtype %d not supported", qtype); return 2;
    }
    const unsigned blocks = (unsigned)n_exp * (unsigned)((N + GEMV_COLS - 1) / GEMV_COLS);
    const size_t smem = (size_t)K * sizeof(float);
    switch (qtype) {
        case SCOREH_IQ4_XS:
            expert_gemv_gate_up_silu_kernel<SCOREH_IQ4_XS><<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, h, K, N, n_exp, up_off, 0, 0, 0);
            break;
        case SCOREH_Q4_K:
            expert_gemv_gate_up_silu_kernel<SCOREH_Q4_K><<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, h, K, N, n_exp, up_off, 0, 0, 0);
            break;
        default:
            expert_gemv_gate_up_silu_kernel<SCOREH_Q5_K><<<dim3(blocks, 1), GEMV_THREADS, smem, g_stream>>>(
                table, idx, x, h, K, N, n_exp, up_off, 0, 0, 0);
            break;
    }
    return launch_async("expert_gemv_gate_up_silu_dev");
}

int scoreh_router_topk(const float *logits, int *idx_out, float *wts_out, int E, int k) {
    t_err[0] = '\0';
    if (!logits || !idx_out || !wts_out || E <= 0 || k <= 0 || k > 64) {
        set_err("scoreh_router_topk: bad args"); return 1;
    }
    float *dl = NULL;
    int *didx = NULL;
    float *dwts = NULL;
    cudaError_t err = sh_malloc((void **)&dl, (size_t)E * 4);
    if (err != cudaSuccess) { set_err("router_topk malloc: %s", cudaGetErrorString(err)); return 2; }
    err = cudaMemcpy(dl, logits, (size_t)E * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&didx, (size_t)k * 4);
    if (err == cudaSuccess) err = sh_malloc((void **)&dwts, (size_t)k * 4);
    if (err != cudaSuccess) { set_err("router_topk copy: %s", cudaGetErrorString(err)); sh_free(dl); sh_free(didx); sh_free(dwts); return 3; }
    router_topk_kernel<<<dim3(1, 1), 256, (size_t)E * 4, g_stream>>>(
        dl, didx, dwts, E, k, 0, 0, 0);
    const int rc = launch_check("router_topk");
    if (rc == 0) {
        err = cudaMemcpy(idx_out, didx, (size_t)k * 4, cudaMemcpyDeviceToHost);
        if (err == cudaSuccess) err = cudaMemcpy(wts_out, dwts, (size_t)k * 4, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("router_topk copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(dl); sh_free(didx); sh_free(dwts);
    return rc;
}

int scoreh_weighted_sum(const float *outs, const float *wts, const float *extra, float *y,
                        int n_exp, int n, int has_extra) {
    t_err[0] = '\0';
    if (!outs || !wts || !y || n_exp <= 0 || n <= 0) { set_err("scoreh_weighted_sum: bad args"); return 1; }
    if (has_extra && !extra) { set_err("scoreh_weighted_sum: has_extra but no extra"); return 2; }
    const size_t nouts = (size_t)n_exp * n * 4;
    float *douts = NULL, *dwts = NULL, *dextra = NULL, *dy = NULL;
    cudaError_t err = sh_malloc((void **)&douts, nouts);
    if (err != cudaSuccess) { set_err("weighted_sum malloc: %s", cudaGetErrorString(err)); return 3; }
    err = cudaMemcpy(douts, outs, nouts, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dwts, (size_t)n_exp * 4);
    if (err == cudaSuccess) err = cudaMemcpy(dwts, wts, (size_t)n_exp * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess && has_extra) err = sh_malloc((void **)&dextra, (size_t)n * 4);
    if (err == cudaSuccess && has_extra) err = cudaMemcpy(dextra, extra, (size_t)n * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = sh_malloc((void **)&dy, (size_t)n * 4);
    if (err != cudaSuccess) { set_err("weighted_sum copy: %s", cudaGetErrorString(err)); sh_free(douts); sh_free(dwts); sh_free(dextra); sh_free(dy); return 4; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    weighted_sum_kernel<<<blocks, 256, 0, g_stream>>>(douts, dwts, has_extra ? dextra : NULL, dy, n_exp, n, has_extra);
    const int rc = launch_check("weighted_sum");
    if (rc == 0) {
        err = cudaMemcpy(y, dy, (size_t)n * 4, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { set_err("weighted_sum copy out: %s", cudaGetErrorString(err)); }
    }
    sh_free(douts); sh_free(dwts); sh_free(dextra); sh_free(dy);
    return rc;
}

/* ---- CUDA graph capture/replay (M5c) ------------------------------------
 * The fast decode path is ~97% launch-overhead bound (profiled: 1517 ctypes
 * dispatches x 11.6us = 17.5ms vs 0.61ms GPU compute). Capturing the kernel
 * sequence once and replaying it per token collapses those dispatches into one
 * graph launch. Capture routes launches through g_stream (a dedicated stream),
 * which the _dev wrappers already use (step 1) and which never sync mid-call
 * (launch_async), so they record cleanly. Replay re-launches the instantiated
 * graph. Per-token values the graph reads must be device-side (pos counter) or
 * written into fixed buffers before each replay (orchestration layer). */
static cudaStream_t   g_cap_stream = NULL;
static cudaGraph_t      g_graph = NULL;
static cudaGraphExec_t g_graph_exec = NULL;
static cudaGraphExec_t g_graph_exec2 = NULL;
static int g_slot = 0;

int scoreh_graph_begin_slot(int slot) { g_slot = (slot == 1) ? 1 : 0; return 0; }

int scoreh_graph_begin_capture(void) {
    t_err[0] = '\0';
    if (!g_cap_stream && cudaStreamCreate(&g_cap_stream) != cudaSuccess) {
        set_err("graph_begin: cudaStreamCreate failed"); return 1;
    }
    g_stream = g_cap_stream;   /* route kernel launches onto the captured stream */
    cudaError_t err = cudaStreamBeginCapture(g_cap_stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        set_err("graph_begin: %s", cudaGetErrorString(err)); g_stream = 0; return 2;
    }
    return 0;
}

int scoreh_graph_end_capture(void) {
    t_err[0] = '\0';
    cudaError_t err = cudaStreamEndCapture(g_cap_stream, &g_graph);
    g_stream = 0;   /* restore the default stream for normal (non-capture) work */
    if (err != cudaSuccess) { set_err("graph_end: %s", cudaGetErrorString(err)); return 1; }
    /* A decode graph can be captured again at any request (the dense and sparse
     * slots never coexist in the current design), so the previous executable for
     * this slot is dropped before the new one is instantiated: overwriting the
     * pointer without destroying the executable leaked one graph per recapture. */
    if (g_slot == 1) {
        if (g_graph_exec2) { cudaGraphExecDestroy(g_graph_exec2); g_graph_exec2 = NULL; }
        err = cudaGraphInstantiate(&g_graph_exec2, g_graph, 0);
    } else {
        if (g_graph_exec) { cudaGraphExecDestroy(g_graph_exec); g_graph_exec = NULL; }
        err = cudaGraphInstantiate(&g_graph_exec, g_graph, 0);
    }
    cudaGraphDestroy(g_graph);
    g_graph = NULL;
    if (err != cudaSuccess) { set_err("graph_instantiate: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

int scoreh_graph_launch(void) {
    t_err[0] = '\0';
    cudaGraphExec_t ex = (g_slot == 1) ? g_graph_exec2 : g_graph_exec;
    if (!ex) { set_err("graph_launch: no instantiated graph"); return 1; }
    cudaError_t err = cudaGraphLaunch(ex, g_cap_stream);
    if (err != cudaSuccess) { set_err("graph_launch: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

int scoreh_graph_free(void) {
    if (g_graph_exec2) { cudaGraphExecDestroy(g_graph_exec2); g_graph_exec2 = NULL; }
    if (g_graph_exec) { cudaGraphExecDestroy(g_graph_exec); g_graph_exec = NULL; }
    if (g_graph) { cudaGraphDestroy(g_graph); g_graph = NULL; }
    if (g_cap_stream) { cudaStreamDestroy(g_cap_stream); g_cap_stream = NULL; }
    return 0;
}

/* ---- device-side position counter (M5c step2) ----------------------------
 * *pos += delta. In graph mode a captured decode step bumps its position on
 * every replay, so KV/attention kernels can derive slot/T from a device-side
 * counter instead of host-computed values that would go stale on replay. */
__global__ void pos_bump_kernel(long long *__restrict__ pos, long long delta) {
    *pos += delta;
}

int scoreh_pos_bump_dev(long long *pos_dev, long long delta) {
    t_err[0] = '\0';
    if (!pos_dev) { set_err("pos_bump: null pos"); return 1; }
    pos_bump_kernel<<<1, 1, 0, g_stream>>>(pos_dev, delta);
    return launch_async("pos_bump");
}

/* kv_append with device-side position (M5c step2b): graph-mode analog of
 * scoreh_kv_append_dev. The existing one is a cudaMemcpyAsync on stream 0 with
 * a host-computed dst pointer — not capturable into a graph. This kernel runs
 * on g_stream and derives dst from the device pos counter (dst_base + pos*n
 * floats), so a captured decode step appends K/V at the correct slot on every
 * replay without a host round-trip. */
__global__ void kv_append_pos_kernel(float *__restrict__ dst_base,
                                     const long long *__restrict__ pos_dev,
                                     const float *__restrict__ src, long long n) {
    const long long pos = *pos_dev;
    float *__restrict__ dst = dst_base + pos * n;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

int scoreh_kv_append_pos_dev(float *dst_base, const long long *pos_dev,
                             const float *src, long long n) {
    t_err[0] = '\0';
    if (!dst_base || !pos_dev || !src || n <= 0) { set_err("kv_append_pos: bad args"); return 1; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    kv_append_pos_kernel<<<blocks, 256, 0, g_stream>>>(dst_base, pos_dev, src, n);
    return launch_async("kv_append_pos");
}

/* attention with device-side sequence length (M5c step2c, dense path).
 * Body is identical to attention_kernel; the ONLY change is T = *pos_dev + 1
 * (device) instead of a host argument, and smem is sized for a caller-guaranteed
 * max_t (launch param) rather than the exact T — so a captured decode step can
 * replay with a growing T without a host round-trip. Caller must ensure the
 * device T <= max_t (dense path: max_t = idx_top_k = 2048). QSA path (T>2048)
 * gathers first and is handled separately. */
__global__ void attention_pos_kernel(const float *__restrict__ q, const float *__restrict__ K,
                                     const float *__restrict__ V, float *__restrict__ out,
                                     const long long *__restrict__ pos_dev,
                                     int n_head, int n_kv, int hd, float scale) {
    extern __shared__ float scores[];
    __shared__ float red[32];
    const int T = (int)(*pos_dev) + 1;
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float *kt = K + ((size_t)t * n_kv + kv) * hd;
        float acc = 0.0f;
        for (int i = 0; i < hd; ++i) acc += qh[i] * kt[i];
        scores[t] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) acc += scores[t] * V[((size_t)t * n_kv + kv) * hd + j];
        out[(size_t)h * hd + j] = acc;
    }
}

int scoreh_attention_pos_dev(const float *q, const float *K, const float *V, float *out,
                             const long long *pos_dev, int n_head, int n_kv, int hd,
                             float scale, int max_t) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || !pos_dev || n_head <= 0 || n_kv <= 0 || hd <= 0 || max_t <= 0) {
        set_err("attention_pos: bad args"); return 1;
    }
    const size_t smem = (size_t)max_t * 4;   /* scores[] sized for the max T, not exact T */
    attention_pos_kernel<<<n_head, 256, smem, g_stream>>>(q, K, V, out, pos_dev, n_head, n_kv, hd, scale);
    return launch_async("attention_pos");
}

/* ---- f16 KV storage (plan C) -------------------------------------------------
 * the reference engine keeps its KV as F16 by default (engine/.../kv_cache.cpp:
 * kv_cache_format_default() returns kKvF16; STRATA_HY4_FLASH_KV can ask for
 * q8_0 or f32). ScoreH stored F32, which is why an 8192-token chat runs out of
 * VRAM on a 24GB card. These variants change ONLY the storage: the arithmetic
 * below is the same float32 math as the f32 kernels, so a half KV costs
 * precision at the store, not in the attention math. */

template <class KV>
__global__ void kv_store_at_kernel(KV *__restrict__ dst, const float *__restrict__ src, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (KV)src[i];
}

template <class KV>
__global__ void kv_store_pos_kernel(KV *__restrict__ dst_base,
                                    const long long *__restrict__ pos_dev,
                                    const float *__restrict__ src, long long n) {
    const long long pos = *pos_dev;
    KV *__restrict__ dst = dst_base + pos * n;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (KV)src[i];
}

template <class KV>
__global__ void qsa_gather_h_kernel(const KV *__restrict__ K, const KV *__restrict__ V,
                                    float *__restrict__ Kg, float *__restrict__ Vg,
                                    const int *__restrict__ sel, int n_sel, int cr,
                                    int tail_start, int G, int nkv_hd) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    if constexpr (std::is_same_v<KV, __half>) {
        /* 8 halves per thread: one 16-byte load each, then two float4 stores */
        const int nv = nkv_hd >> 3;
        const long long total = (long long)G * nv;
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < total; idx += stride) {
            const int g = (int)(idx / nv), v = (int)(idx - (long long)g * nv);
            const int orig = qsa_src_row(g, sel, n_sel, cr, tail_start);
            const __half *ks = K + (size_t)orig * nkv_hd + 8 * v;
            const __half *vs = V + (size_t)orig * nkv_hd + 8 * v;
            float4 k0, k1, v0, v1;
            float *f0 = reinterpret_cast<float *>(&k0);
            float *f1 = reinterpret_cast<float *>(&k1);
            float *g0 = reinterpret_cast<float *>(&v0);
            float *g1 = reinterpret_cast<float *>(&v1);
#pragma unroll
            for (int i = 0; i < 4; ++i) { f0[i] = __half2float(ks[i]); f1[i] = __half2float(ks[i + 4]); }
#pragma unroll
            for (int i = 0; i < 4; ++i) { g0[i] = __half2float(vs[i]); g1[i] = __half2float(vs[i + 4]); }
            float *kd = Kg + (size_t)g * nkv_hd + 8 * v;
            float *vd = Vg + (size_t)g * nkv_hd + 8 * v;
            *reinterpret_cast<float4 *>(kd) = k0;
            *reinterpret_cast<float4 *>(kd + 4) = k1;
            *reinterpret_cast<float4 *>(vd) = v0;
            *reinterpret_cast<float4 *>(vd + 4) = v1;
        }
    } else {
        /* q8_0: packed 34-byte blocks, cannot be widened */
        for (long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x; g < G;
             g += stride) {
            const int orig = qsa_src_row((int)g, sel, n_sel, cr, tail_start);
            const KV *ks = K + (size_t)orig * nkv_hd;
            const KV *vs = V + (size_t)orig * nkv_hd;
            float *kd = Kg + (size_t)g * nkv_hd;
            float *vd = Vg + (size_t)g * nkv_hd;
            for (int i = 0; i < nkv_hd; ++i) {
                kd[i] = kv_load<KV>(ks[i]);
                vd[i] = kv_load<KV>(vs[i]);
            }
        }
    }
}

/* Same body as attention_pos_kernel; only K/V reads go through kv_load. */
template <class KV>
__global__ void attention_pos_h_kernel(const float *__restrict__ q, const KV *__restrict__ K,
                                       const KV *__restrict__ V, float *__restrict__ out,
                                       const long long *__restrict__ pos_dev,
                                       int n_head, int n_kv, int hd, float scale) {
    extern __shared__ float scores[];
    __shared__ float red[32];
    const int T = (int)(*pos_dev) + 1;
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    /* One warp per key row: lane L reads values L, L+32, ... of the SAME row, so each
     * iteration is one coalesced transaction. A thread-per-row shape instead made a warp
     * touch 32 rows n_kv*hd apart -- 33 GB/s, against the 98 GB/s the same coalesced
     * shape reaches in attention_masked. */
    const int alane = threadIdx.x & 31;
    const int awarp = threadIdx.x >> 5;
    const int anwarps = (int)(blockDim.x >> 5);
    for (int t = awarp; t < T; t += anwarps) {
        const KV *kt = K + ((size_t)t * n_kv + kv) * hd;
        float acc = 0.0f;
        for (int i = alane; i < hd; i += 32) acc += qh[i] * kv_load<KV>(kt[i]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (alane == 0) scores[t] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t)
            acc += scores[t] * kv_load<KV>(V[((size_t)t * n_kv + kv) * hd + j]);
        out[(size_t)h * hd + j] = acc;
    }
}

int scoreh_kv_append_h_dev(void *dst_base, const float *src, int t, int n_elem) {
    t_err[0] = '\0';
    if (!dst_base || !src || t < 0 || n_elem <= 0) { set_err("kv_append_h: bad args"); return 1; }
    __half *dst = (__half *)dst_base + (size_t)t * n_elem;
    const unsigned blocks = (unsigned)((n_elem + 255) / 256);
    kv_store_at_kernel<__half><<<blocks, 256, 0, g_stream>>>(dst, src, n_elem);
    return launch_async("kv_append_h");
}

/* Byte-exact D2D copy: the KV grow path needs to duplicate an f16 or f32 cache
 * whose element size the f32 append helper cannot express. */
/* ---- Q8_0 KV storage (plan C+) -----------------------------------------------
 * the reference engine stores KV as 8-bit above 4K tokens (docs/DETAILS.md, "8-bit KV above
 * 4K"). Layout matches ggml's Q8_0: { __half d; int8 qs[32]; } = 34 bytes per
 * 32 values, i.e. ~1.06 bytes/value against f16's 2 -- another 2x on top. */

__device__ __forceinline__ float q8_kv_at(const char *row, int i) {
    const char *p = row + (size_t)(i >> 5) * 34;
    const float d = __half2float(*reinterpret_cast<const __half *>(p));
    return d * (float)reinterpret_cast<const signed char *>(p + 2)[i & 31];
}

__global__ void kv_store_q8_kernel(char *__restrict__ dst, const float *__restrict__ src,
                                   int n_elem) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (n_elem >> 5)) return;
    const float *s = src + (size_t)b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s[i]));
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? 1.0f / d : 0.0f;
    char *p = dst + (size_t)b * 34;
    *reinterpret_cast<__half *>(p) = __float2half(d);
    signed char *qs = reinterpret_cast<signed char *>(p + 2);
    for (int i = 0; i < 32; ++i) {
        const int q = (int)lrintf(s[i] * inv);
        qs[i] = (signed char)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
}

__global__ void qsa_gather_q8_kernel(const char *__restrict__ K, const char *__restrict__ V,
                                     float *__restrict__ Kg, float *__restrict__ Vg,
                                     const int *__restrict__ sel, int n_sel, int cr,
                                     int tail_start, int G, int nkv_hd, int row_bytes) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    int orig;
    if (g < n_sel * cr) {
        const int s = g / cr;
        orig = sel[s] * cr + (g - s * cr);
    } else {
        orig = tail_start + (g - n_sel * cr);
    }
    const char *ks = K + (size_t)orig * row_bytes;
    const char *vs = V + (size_t)orig * row_bytes;
    float *kd = Kg + (size_t)g * nkv_hd;
    float *vd = Vg + (size_t)g * nkv_hd;
    for (int i = 0; i < nkv_hd; ++i) { kd[i] = q8_kv_at(ks, i); vd[i] = q8_kv_at(vs, i); }
}

__global__ void attention_pos_q8_kernel(const float *__restrict__ q, const char *__restrict__ K,
                                        const char *__restrict__ V, float *__restrict__ out,
                                        const long long *__restrict__ pos_dev,
                                        int n_head, int n_kv, int hd, float scale,
                                        int row_bytes) {
    extern __shared__ float scores[];
    __shared__ float red[32];
    const int T = (int)(*pos_dev) + 1;
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const float *qh = q + (size_t)h * hd;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const char *kt = K + (size_t)t * row_bytes;
        float acc = 0.0f;
        for (int i = 0; i < hd; ++i) acc += qh[i] * q8_kv_at(kt, kv * hd + i);
        scores[t] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t)
            acc += scores[t] * q8_kv_at(V + (size_t)t * row_bytes, kv * hd + j);
        out[(size_t)h * hd + j] = acc;
    }
}

/* Q8_0 rows are packed blocks (34 bytes per 32 values), so the row offset has to
 * be expressed in bytes, not elements — but the argument list must match its
 * f32/f16 siblings (dst, src, t, n) or every caller silently shifts its
 * arguments by one. That is exactly what happened: this took (dst, src, n) while
 * the caller passed four, so n arrived as 0 and the store always refused with
 * "n_elem must be a multiple of 32". */
int scoreh_kv_append_q8_dev(void *dst_base, const float *src, int t, int n_elem) {
    t_err[0] = '\0';
    if (!dst_base || !src || t < 0 || n_elem <= 0 || (n_elem & 31)) {
        set_err("kv_append_q8: bad args (t >= 0, n_elem a positive multiple of 32)");
        return 1;
    }
    const long long row_bytes = (long long)(n_elem >> 5) * 34;
    const unsigned blocks = (unsigned)(n_elem >> 5);
    kv_store_q8_kernel<<<blocks, 32, 0, g_stream>>>(
        (char *)dst_base + (long long)t * row_bytes, src, n_elem);
    return launch_async("kv_append_q8");
}

/* rc211: capturable device-pos q8 store. The wrapper used to cudaMemcpyAsync the
 * position to the host and cudaStreamSynchronize(0) before launching at a
 * host-computed address -- illegal while a stream is capturing, which is why a
 * request that captured the decode graph died with "pos read failed" whenever
 * q8_0 KV was selected. Reading *pos_dev on the device removes the host
 * round-trip; the kernel is capturable like the f16 path. */
__global__ void kv_store_q8_pos_kernel(void *__restrict__ dst_base,
                                       const long long *__restrict__ pos_dev,
                                       const float *__restrict__ src, int n_elem) {
    const long long pos = *pos_dev;
    char *dst = (char *)dst_base + (size_t)pos * (size_t)((n_elem >> 5) * 34);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (n_elem >> 5)) return;
    const float *s = src + (size_t)b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s[i]));
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? 1.0f / d : 0.0f;
    char *p = dst + (size_t)b * 34;
    *reinterpret_cast<__half *>(p) = __float2half(d);
    signed char *qs = reinterpret_cast<signed char *>(p + 2);
    for (int i = 0; i < 32; ++i) {
        const int q = (int)lrintf(s[i] * inv);
        qs[i] = (signed char)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
}

int scoreh_kv_append_pos_q8_dev(void *dst_base, const long long *pos_dev,
                                const float *src, int n_elem) {
    t_err[0] = '\0';
    if (!dst_base || !pos_dev || !src || n_elem <= 0 || (n_elem & 31)) {
        set_err("kv_append_pos_q8: bad args (n_elem must be a multiple of 32)");
        return 1;
    }
    const unsigned blocks = (unsigned)(n_elem >> 5);
    kv_store_q8_pos_kernel<<<blocks, 32, 0, g_stream>>>(dst_base, pos_dev, src, n_elem);
    return launch_async("kv_append_pos_q8");
}

int scoreh_attention_pos_q8_dev(const float *q, const void *K, const void *V, float *out,
                                const long long *pos_dev, int n_head, int n_kv, int hd,
                                float scale, int max_t, int row_bytes) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || !pos_dev || n_head <= 0 || n_kv <= 0 || hd <= 0 ||
        max_t <= 0 || row_bytes <= 0) {
        set_err("attention_pos_q8: bad args"); return 1;
    }
    const size_t smem = (size_t)max_t * 4;
    attention_pos_q8_kernel<<<n_head, 256, smem, g_stream>>>(
        q, (const char *)K, (const char *)V, out, pos_dev, n_head, n_kv, hd, scale, row_bytes);
    return launch_async("attention_pos_q8");
}

int scoreh_qsa_gather_padded_q8_dev(const void *K, const void *V, float *Kg, float *Vg,
                                    const int *sel, int n_sel, int cr, int tail_start,
                                    int G, int cap_tok, int nkv_hd, int row_bytes) {
    t_err[0] = '\0';
    if (!K || !V || !Kg || !Vg || !sel || n_sel <= 0 || cr <= 0 || G <= 0 ||
        cap_tok < G || nkv_hd <= 0 || row_bytes <= 0) {
        set_err("qsa_gather_padded_q8: bad args"); return 1;
    }
    const unsigned blocks = (unsigned)((cap_tok + 255) / 256);
    qsa_gather_q8_kernel<<<blocks, 256, 0, g_stream>>>(
        (const char *)K, (const char *)V, Kg, Vg, sel, n_sel, cr, tail_start, G, nkv_hd, row_bytes);
    return launch_async("qsa_gather_padded_q8");
}

int scoreh_copy_bytes_dev(void *dst, const void *src, long long nbytes) {
    t_err[0] = '\0';
    if (!dst || !src || nbytes < 0) { set_err("copy_bytes: bad args"); return 1; }
    cudaError_t err = cudaMemcpyAsync(dst, src, (size_t)nbytes,
                                      cudaMemcpyDeviceToDevice, 0);
    if (err != cudaSuccess) { set_err("copy_bytes: %s", cudaGetErrorString(err)); return 2; }
    return 0;
}

int scoreh_kv_append_pos_h_dev(void *dst_base, const long long *pos_dev,
                               const float *src, long long n) {
    t_err[0] = '\0';
    if (!dst_base || !pos_dev || !src || n <= 0) { set_err("kv_append_pos_h: bad args"); return 1; }
    const unsigned blocks = (unsigned)((n + 255) / 256);
    kv_store_pos_kernel<__half><<<blocks, 256, 0, g_stream>>>(
        (__half *)dst_base, pos_dev, src, n);
    return launch_async("kv_append_pos_h");
}

int scoreh_attention_pos_h_dev(const float *q, const void *K, const void *V, float *out,
                               const long long *pos_dev, int n_head, int n_kv, int hd,
                               float scale, int max_t) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || !pos_dev || n_head <= 0 || n_kv <= 0 || hd <= 0 || max_t <= 0) {
        set_err("attention_pos_h: bad args"); return 1;
    }
    const size_t smem = (size_t)max_t * 4;
    attention_pos_h_kernel<__half><<<n_head, 256, smem, g_stream>>>(
        q, (const __half *)K, (const __half *)V, out, pos_dev, n_head, n_kv, hd, scale);
    return launch_async("attention_pos_h");
}

/* Batched prompt attention: one warp per query, 8 queries per block, causal.
 *
 * q2d is [H][n_head][hd] (the chunk's already-normed queries), K/V are the KV cache
 * rows [T][n_kv][hd], out2d has the same layout as q2d, and query i sits at position
 * t0 + i and attends keys 0 .. t0+i. One block covers 8 queries of one head, so the
 * K/V rows are fetched once for the whole tile (L1 serves the other seven warps) and the
 * grid is n_head x ceil(H/8) instead of n_head.
 */
template <class KV_T>
__global__ void __launch_bounds__(256)
attention_batch_h_kernel(const float *__restrict__ q2d, const KV_T *__restrict__ K,
                         const KV_T *__restrict__ V, float *__restrict__ out2d,
                         int t0, int H, int n_head, int n_kv, int hd, float scale) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    const int h = blockIdx.x;
    const int qbase = blockIdx.y * nwarp;
    const int q = qbase + warp;
    const int nper = hd >> 5;                  /* values per lane */
    if (nper > 8) return;                      /* guarded: acc[8] below */
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    /* Last position any query of this block reads; the tile loop walks to it once. */
    const int qlast = (qbase + nwarp - 1 < H) ? (qbase + nwarp - 1) : (H - 1);
    const int Tmax = t0 + qlast + 1;

    /* 16 rows of K and V, 32 KB: fetched from global once, read by all eight warps. The
     * per-warp version read the same row eight times (from L1) and bought only 4.7%. */
    const int BT = 16;
    extern __shared__ char smem_b[];
    KV_T *sK = reinterpret_cast<KV_T *>(smem_b);
    KV_T *sV = sK + (size_t)BT * hd;

    const float *qh = (q < H) ? (q2d + (size_t)q * n_head * hd + (size_t)h * hd) : q2d;
    const int Tq = t0 + q + 1;                 /* causal bound for THIS query */
    float acc[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) acc[u] = 0.0f;
    float m = -3.4e38f, l = 0.0f;

    for (int tbase = 0; tbase < Tmax; tbase += BT) {
        const int rows = (Tmax - tbase < BT) ? (Tmax - tbase) : BT;
        for (int i = threadIdx.x; i < rows * hd; i += blockDim.x) {
            const int r = i / hd, c = i - r * hd;
            sK[i] = K[((size_t)(tbase + r) * n_kv + kv) * hd + c];
            sV[i] = V[((size_t)(tbase + r) * n_kv + kv) * hd + c];
        }
        __syncthreads();
        if (q < H) {
            for (int r = 0; r < rows; ++r) {
                const int t = tbase + r;
                if (t >= Tq) break;
                const KV_T *kt = sK + (size_t)r * hd;
                float dot = 0.0f;
                for (int i = lane; i < hd; i += 32) dot += qh[i] * kv_load<KV_T>(kt[i]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                dot = __shfl_sync(0xffffffffu, dot, 0) * scale;
                const float mn = fmaxf(m, dot);
                const float corr = expf(m - mn);
                const float p = expf(dot - mn);
                l = l * corr + p;
                const KV_T *vt = sV + (size_t)r * hd;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (u < nper) acc[u] = acc[u] * corr + p * kv_load<KV_T>(vt[lane + u * 32]);
                }
                m = mn;
            }
        }
        __syncthreads();
    }
    if (q >= H) return;
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float *o = out2d + (size_t)q * n_head * hd + (size_t)h * hd;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        if (u < nper) o[lane + u * 32] = acc[u] * inv;
    }
}

int scoreh_attention_batch_h_dev(const float *q2d, const void *K, const void *V,
                                 float *out2d, int t0, int H, int n_head, int n_kv,
                                 int hd, float scale) {
    t_err[0] = '\0';
    if (!q2d || !K || !V || !out2d || t0 < 0 || H <= 0 || n_head <= 0 || n_kv <= 0 ||
        hd <= 0 || hd > 256) {
        set_err("attention_verify_h: bad args"); return 1;
    }
    const int qb = 8;
    const dim3 grid((unsigned)n_head, (unsigned)((H + qb - 1) / qb));
    /* 16 rows of K and V (32 KB) are staged per tile and shared by all eight warps. */
    const size_t smem = 2 * (size_t)16 * (size_t)hd * sizeof(__half);
    attention_batch_h_kernel<__half><<<grid, 32 * qb, smem, g_stream>>>(
        q2d, (const __half *)K, (const __half *)V, out2d, t0, H, n_head, n_kv, hd, scale);
    return launch_async("attention_verify_h");
}

/* f16 -> f16 gather: the selected KV rows copied verbatim (no conversion), 16 bytes per
 * thread. The f32 version above converts on write, so this both halves the traffic and
 * drops the conversion. */
__global__ void qsa_gather_h16_kernel(const __half *__restrict__ K, const __half *__restrict__ V,
                                      __half *__restrict__ Kg, __half *__restrict__ Vg,
                                      const int *__restrict__ sel, int n_sel, int cr,
                                      int tail_start, int G, int nkv_hd,
                                      const int *__restrict__ qp) {
    const int nv = nkv_hd >> 3;                      /* 16-byte chunks per row */
    if (qp) { n_sel = qp[1]; tail_start = qp[2]; G = qp[3]; }
    const long long total = (long long)G * nv;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int g = (int)(idx / nv), v = (int)(idx - (long long)g * nv);
        const int orig = qsa_src_row(g, sel, n_sel, cr, tail_start);
        const int4 ks4 = *reinterpret_cast<const int4 *>(K + (size_t)orig * nkv_hd + 8 * v);
        const int4 vs4 = *reinterpret_cast<const int4 *>(V + (size_t)orig * nkv_hd + 8 * v);
        *reinterpret_cast<int4 *>(Kg + (size_t)g * nkv_hd + 8 * v) = ks4;
        *reinterpret_cast<int4 *>(Vg + (size_t)g * nkv_hd + 8 * v) = vs4;
    }
}

int scoreh_qsa_gather_padded_h16_dev(const void *K, const void *V, void *Kg, void *Vg,
                                     const int *sel, int n_sel, int cr, int tail_start,
                                     int G, int cap_tok, int nkv_hd, const int *qp) {
    t_err[0] = '\0';
    if (!K || !V || !Kg || !Vg || !sel || cr <= 0 || nkv_hd <= 0 ||
        (!qp && (n_sel <= 0 || G <= 0 || cap_tok < G))) {
        set_err("qsa_gather_padded_h16: bad args"); return 1;
    }
    const long long work = (long long)cap_tok * (nkv_hd >> 3);
    unsigned blocks = (unsigned)((work + 255) / 256);
    if (blocks > 65535u) blocks = 65535u;
    qsa_gather_h16_kernel<<<blocks, 256, 0, g_stream>>>(
        (const __half *)K, (const __half *)V, (__half *)Kg, (__half *)Vg, sel, n_sel,
        cr, tail_start, G, nkv_hd, qp);
    return launch_async("qsa_gather_padded_h16");
}

int scoreh_qsa_gather_padded_h_dev(const void *K, const void *V, float *Kg, float *Vg,
                                   const int *sel, int n_sel, int cr, int tail_start,
                                   int G, int cap_tok, int nkv_hd, const int *qp) {
    t_err[0] = '\0';
    if (!K || !V || !Kg || !Vg || !sel || cr <= 0 || nkv_hd <= 0 ||
        (!qp && (n_sel <= 0 || G <= 0 || cap_tok < G))) {
        set_err("qsa_gather_padded_h: bad args"); return 1;
    }
    long long work = (long long)cap_tok * (nkv_hd >> 3);
    unsigned blocks = (unsigned)((work + 255) / 256);
    if (blocks > 65535u) blocks = 65535u;
    qsa_gather_h_kernel<__half><<<blocks, 256, 0, g_stream>>>(
        (const __half *)K, (const __half *)V, Kg, Vg, sel, n_sel, cr, tail_start, G, nkv_hd);
    return launch_async("qsa_gather_padded_h");
}

/* ---- Tiered QSA gather (P1b) ---------------------------------------------
 * Same output layout as the padded gathers above, but each absolute source row
 * comes from one of two tiers: rows >= gpu_start are in a GPU ring of `resident`
 * rows (slot = orig % resident); older rows are read straight from the mapped
 * host mirror at orig. The per-row choice is uniform across the threads of one
 * row, so a selected block costs either PCIe reads (cold) or local VRAM reads
 * (hot). Blocks straddling gpu_start and the tail rows work unchanged. */
__global__ void qsa_gather_tiered_h16_kernel(
        const __half *__restrict__ Kgpu, const __half *__restrict__ Vgpu,
        const __half *__restrict__ Khost, const __half *__restrict__ Vhost,
        __half *__restrict__ Kg, __half *__restrict__ Vg,
        const int *__restrict__ sel, int n_sel, int cr, int tail_start, int G,
        int nkv_hd, int gpu_start, int resident) {
    const int nv = nkv_hd >> 3;
    const long long total = (long long)G * nv;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int g = (int)(idx / nv), v = (int)(idx - (long long)g * nv);
        const int orig = qsa_src_row(g, sel, n_sel, cr, tail_start);
        const __half *ks;
        const __half *vs;
        if (orig >= gpu_start) {
            const int ring = orig % resident;
            ks = Kgpu + (size_t)ring * nkv_hd + 8 * v;
            vs = Vgpu + (size_t)ring * nkv_hd + 8 * v;
        } else {
            ks = Khost + (size_t)orig * nkv_hd + 8 * v;
            vs = Vhost + (size_t)orig * nkv_hd + 8 * v;
        }
        const int4 k4 = *reinterpret_cast<const int4 *>(ks);
        const int4 v4 = *reinterpret_cast<const int4 *>(vs);
        *reinterpret_cast<int4 *>(Kg + (size_t)g * nkv_hd + 8 * v) = k4;
        *reinterpret_cast<int4 *>(Vg + (size_t)g * nkv_hd + 8 * v) = v4;
    }
}

__global__ void qsa_gather_tiered_q8_kernel(
        const char *__restrict__ Kgpu, const char *__restrict__ Vgpu,
        const char *__restrict__ Khost, const char *__restrict__ Vhost,
        float *__restrict__ Kg, float *__restrict__ Vg,
        const int *__restrict__ sel, int n_sel, int cr, int tail_start, int G,
        int nkv_hd, int gpu_start, int resident, int row_bytes) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    const int orig = qsa_src_row(g, sel, n_sel, cr, tail_start);
    const char *ks;
    const char *vs;
    if (orig >= gpu_start) {
        const int ring = orig % resident;
        ks = Kgpu + (size_t)ring * row_bytes;
        vs = Vgpu + (size_t)ring * row_bytes;
    } else {
        ks = Khost + (size_t)orig * row_bytes;
        vs = Vhost + (size_t)orig * row_bytes;
    }
    float *kd = Kg + (size_t)g * nkv_hd;
    float *vd = Vg + (size_t)g * nkv_hd;
    for (int i = 0; i < nkv_hd; ++i) {
        kd[i] = q8_kv_at(ks, i);
        vd[i] = q8_kv_at(vs, i);
    }
}

int scoreh_qsa_gather_tiered_h16_dev(
        const void *Kgpu, const void *Vgpu, const void *Khost, const void *Vhost,
        void *Kg, void *Vg, const int *sel, int n_sel, int cr, int tail_start,
        int G, int cap_tok, int nkv_hd, int gpu_start, int resident) {
    t_err[0] = '\0';
    if (!Kgpu || !Vgpu || !Khost || !Vhost || !Kg || !Vg || !sel || n_sel <= 0 ||
        cr <= 0 || G <= 0 || cap_tok < G || nkv_hd <= 0 || gpu_start < 0 ||
        resident <= 0) {
        set_err("qsa_gather_tiered_h16: bad args"); return 1;
    }
    const long long work = (long long)cap_tok * (nkv_hd >> 3);
    unsigned blocks = (unsigned)((work + 255) / 256);
    if (blocks > 65535u) blocks = 65535u;
    qsa_gather_tiered_h16_kernel<<<blocks, 256, 0, g_stream>>>(
        (const __half *)Kgpu, (const __half *)Vgpu,
        (const __half *)Khost, (const __half *)Vhost,
        (__half *)Kg, (__half *)Vg, sel, n_sel, cr, tail_start, G, nkv_hd,
        gpu_start, resident);
    return launch_async("qsa_gather_tiered_h16");
}

int scoreh_qsa_gather_tiered_q8_dev(
        const void *Kgpu, const void *Vgpu, const void *Khost, const void *Vhost,
        float *Kg, float *Vg, const int *sel, int n_sel, int cr, int tail_start,
        int G, int cap_tok, int nkv_hd, int gpu_start, int resident, int row_bytes) {
    t_err[0] = '\0';
    if (!Kgpu || !Vgpu || !Khost || !Vhost || !Kg || !Vg || !sel || n_sel <= 0 ||
        cr <= 0 || G <= 0 || cap_tok < G || nkv_hd <= 0 || gpu_start < 0 ||
        resident <= 0 || row_bytes <= 0) {
        set_err("qsa_gather_tiered_q8: bad args"); return 1;
    }
    const unsigned blocks = (unsigned)((G + 255) / 256);
    qsa_gather_tiered_q8_kernel<<<blocks, 256, 0, g_stream>>>(
        (const char *)Kgpu, (const char *)Vgpu,
        (const char *)Khost, (const char *)Vhost, Kg, Vg, sel, n_sel, cr,
        tail_start, G, nkv_hd, gpu_start, resident, row_bytes);
    return launch_async("qsa_gather_tiered_q8");
}

/* ---- QSA prompt attention (P1) ---------------------------------------------
 * Sparse full-chunk attention straight from the f16 KV cache, without the
 * Kg/Vg gather. One block per (query, KV head); its eight warps are the eight
 * GQA query heads sharing that KV head, so each K/V row is loaded once into
 * shared memory for all of them. A query walks its own row list -- the n_sel
 * selected complete blocks (in selection order) followed by the partial tail
 * [n_complete*cr, T) -- exactly the order the gather used to lay out, then runs
 * online softmax over K/V rows read by absolute position.
 *
 * Caller contract: KV is f16, n_head/n_kv <= 8, hd <= 256, hd % 8 == 0.
 * TIERED=false: every row the chunk touches still lives in the GPU ring at its
 * absolute index (T = t0 + C <= ring size when the ring is enabled).
 * TIERED=true: the chunk was stored in one batch, so the ring now holds the
 * most recent `ring` rows ending at t0+C: rows >= t0+C-ring are at
 * orig % ring, older rows are read from the mapped host mirror at their
 * absolute index. C <= ring is required.
 */
#define QSA_PA_BT 32

__device__ __forceinline__ int qsa_pa_row(int g, const int *__restrict__ sel_row,
                                          int n_sel_cr, int cr, int tail_start) {
    if (g < n_sel_cr) {
        const int s = g / cr;
        return sel_row[s] * cr + (g - s * cr);
    }
    return tail_start + (g - n_sel_cr);
}

template <bool TIERED, bool STAGED>
__global__ void __launch_bounds__(256)
qsa_prompt_attn_h_kernel(const float *__restrict__ q2d,
                         const __half *__restrict__ K, const __half *__restrict__ V,
                         const __half *__restrict__ Kh, const __half *__restrict__ Vh,
                         const __half *__restrict__ Ks, const __half *__restrict__ Vs,
                         const int *__restrict__ sel, float *__restrict__ out2d,
                         int t0, int C, int n_head, int n_kv, int hd, float scale,
                         int cr, int kmax, int ring) {
    extern __shared__ __half qsa_pa_smem[];           /* K tile, then V tile */
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kv = blockIdx.x;
    const int q = blockIdx.y;
    if (q >= C || kv >= n_kv) return;
    const int n_rep = n_head / n_kv;                  /* <= 8: one warp per q head */
    const int nkv_hd = n_kv * hd;
    const int T = t0 + q + 1;
    const int n_complete = T / cr;
    const int n_sel = (n_complete < kmax) ? n_complete : kmax;
    const int n_sel_cr = n_sel * cr;
    const int tail_start = n_complete * cr;
    const int G = n_sel_cr + (T - tail_start);
    /* The batch store leaves the ring holding [t0+C-ring, t0+C), so every
     * query of this chunk shares one GPU/host boundary. */
    const int gpu_start = t0 + C - ring;
    const int *sel_row = sel + (size_t)q * kmax;
    const int h = kv * n_rep + (warp < n_rep ? warp : 0);
    const float *qh = q2d + ((size_t)q * n_head + h) * hd;
    const int nper = hd >> 5;                         /* values per lane (<= 8) */
    float qreg[8], acc[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        qreg[u] = (warp < n_rep && u < nper) ? qh[lane + u * 32] : 0.0f;
        acc[u] = 0.0f;
    }
    float m = -3.4e38f, l = 0.0f;
    __half *sK = qsa_pa_smem;
    __half *sV = qsa_pa_smem + (size_t)QSA_PA_BT * hd;
    const int nvec = hd >> 3;                         /* 16-byte chunks per row */
    for (int tbase = 0; tbase < G; tbase += QSA_PA_BT) {
        const int rows = (G - tbase < QSA_PA_BT) ? (G - tbase) : QSA_PA_BT;
        for (int idx = threadIdx.x; idx < rows * nvec; idx += blockDim.x) {
            const int r = idx / nvec;
            const int c8 = idx - r * nvec;
            const int orig = qsa_pa_row(tbase + r, sel_row, n_sel_cr, cr, tail_start);
            const __half *ks;
            const __half *vs;
            if constexpr (STAGED) {
                if (orig < gpu_start) {
                    const size_t hoff = (size_t)orig * nkv_hd + (size_t)kv * hd + 8 * c8;
                    ks = Ks + hoff;
                    vs = Vs + hoff;
                } else {
                    const size_t off = (size_t)(orig % ring) * nkv_hd + (size_t)kv * hd + 8 * c8;
                    ks = K + off;
                    vs = V + off;
                }
            } else if (TIERED && orig < gpu_start) {
                const size_t hoff = (size_t)orig * nkv_hd + (size_t)kv * hd + 8 * c8;
                ks = Kh + hoff;
                vs = Vh + hoff;
            } else {
                const int slot = TIERED ? (orig % ring) : orig;
                const size_t off = (size_t)slot * nkv_hd + (size_t)kv * hd + 8 * c8;
                ks = K + off;
                vs = V + off;
            }
            *reinterpret_cast<int4 *>(sK + (size_t)r * hd + 8 * c8) =
                *reinterpret_cast<const int4 *>(ks);
            *reinterpret_cast<int4 *>(sV + (size_t)r * hd + 8 * c8) =
                *reinterpret_cast<const int4 *>(vs);
        }
        __syncthreads();
        if (warp < n_rep) {
            for (int r = 0; r < rows; ++r) {
                const __half *kt = sK + (size_t)r * hd;
                float dot = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    if (u < nper) dot += qreg[u] * __half2float(kt[lane + u * 32]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, off);
                dot = __shfl_sync(0xffffffffu, dot, 0) * scale;
                const float mn = fmaxf(m, dot);
                const float corr = expf(m - mn);
                const float p = expf(dot - mn);
                l = l * corr + p;
                const __half *vt = sV + (size_t)r * hd;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    if (u < nper)
                        acc[u] = acc[u] * corr + p * __half2float(vt[lane + u * 32]);
                m = mn;
            }
        }
        __syncthreads();
    }
    if (warp >= n_rep) return;
    const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float *o = out2d + ((size_t)q * n_head + h) * hd;
#pragma unroll
    for (int u = 0; u < 8; ++u)
        if (u < nper) o[lane + u * 32] = acc[u] * inv;
}

int scoreh_qsa_prompt_attn_h_dev(const float *q2d, const void *K, const void *V,
                                 const int *sel, float *out2d, int t0, int C,
                                 int n_head, int n_kv, int hd, float scale,
                                 int cr, int kmax) {
    t_err[0] = '\0';
    if (!q2d || !K || !V || !sel || !out2d || t0 < 0 || C <= 0 || C > 65535 ||
        n_head <= 0 || n_kv <= 0 || (n_head % n_kv) || n_head / n_kv > 8 ||
        hd <= 0 || hd > 256 || (hd & 7) || cr <= 0 || kmax <= 0) {
        set_err("qsa_prompt_attn_h: bad args"); return 1;
    }
    const size_t smem = 2 * (size_t)QSA_PA_BT * (size_t)hd * sizeof(__half);
    const dim3 grid((unsigned)n_kv, (unsigned)C);
    qsa_prompt_attn_h_kernel<false, false><<<grid, 256, smem, g_stream>>>(
        q2d, (const __half *)K, (const __half *)V, nullptr, nullptr,
        nullptr, nullptr, sel, out2d,
        t0, C, n_head, n_kv, hd, scale, cr, kmax, 0);
    return launch_async("qsa_prompt_attn_h");
}

/* Tiered form for chunks that cross the GPU ring (T > W with host offload).
 * Rows below `gpu_start = t0+C-ring` come from the mapped host mirror; the rest
 * come from the ring at orig % ring. The Python side mirrors [0, gpu_start)
 * before the batch store and only dispatches this when C <= ring. */
int scoreh_qsa_prompt_attn_tiered_h_dev(const float *q2d, const void *Kgpu,
                                        const void *Vgpu, const void *Khost,
                                        const void *Vhost, const int *sel, float *out2d,
                                        int t0, int C, int n_head, int n_kv, int hd,
                                        float scale, int cr, int kmax, int resident) {
    t_err[0] = '\0';
    if (!q2d || !Kgpu || !Vgpu || !Khost || !Vhost || !sel || !out2d || t0 < 0 ||
        C <= 0 || C > 65535 || n_head <= 0 || n_kv <= 0 || (n_head % n_kv) ||
        n_head / n_kv > 8 || hd <= 0 || hd > 256 || (hd & 7) || cr <= 0 ||
        kmax <= 0 || resident <= 0 || C > resident) {
        set_err("qsa_prompt_attn_tiered_h: bad args"); return 1;
    }
    const size_t smem = 2 * (size_t)QSA_PA_BT * (size_t)hd * sizeof(__half);
    const dim3 grid((unsigned)n_kv, (unsigned)C);
    qsa_prompt_attn_h_kernel<true, false><<<grid, 256, smem, g_stream>>>(
        q2d, (const __half *)Kgpu, (const __half *)Vgpu, (const __half *)Khost,
        (const __half *)Vhost, nullptr, nullptr, sel, out2d, t0, C, n_head, n_kv, hd, scale, cr, kmax,
        resident);
    return launch_async("qsa_prompt_attn_tiered_h");
}

/* rc272: tiered P1 with the old rows staged into a contiguous GPU buffer.
 * Rows [0, gpu_start) live at their absolute index in Ks/Vs (a device copy of
 * the host mirror), rows >= gpu_start stay in the GPU ring at orig % ring.
 * The ordering of every block/row and the online-softmax arithmetic are
 * identical to the host-mirror kernel -- only the source pointer changes. */
int scoreh_qsa_prompt_attn_staged_h_dev(const float *q2d, const void *Kgpu,
                                        const void *Vgpu, const void *Kstage,
                                        const void *Vstage, const int *sel, float *out2d,
                                        int t0, int C, int n_head, int n_kv, int hd,
                                        float scale, int cr, int kmax, int resident) {
    t_err[0] = '\0';
    if (!q2d || !Kgpu || !Vgpu || !Kstage || !Vstage || !sel || !out2d || t0 < 0 ||
        C <= 0 || C > 65535 || n_head <= 0 || n_kv <= 0 || (n_head % n_kv) ||
        n_head / n_kv > 8 || hd <= 0 || hd > 256 || (hd & 7) || cr <= 0 ||
        kmax <= 0 || resident <= 0 || C > resident) {
        set_err("qsa_prompt_attn_staged_h: bad args"); return 1;
    }
    const size_t smem = 2 * (size_t)QSA_PA_BT * (size_t)hd * sizeof(__half);
    const dim3 grid((unsigned)n_kv, (unsigned)C);
    qsa_prompt_attn_h_kernel<true, true><<<grid, 256, smem, g_stream>>>(
        q2d, (const __half *)Kgpu, (const __half *)Vgpu, nullptr, nullptr,
        (const __half *)Kstage, (const __half *)Vstage, sel, out2d,
        t0, C, n_head, n_kv, hd, scale, cr, kmax, resident);
    return launch_async("qsa_prompt_attn_staged_h");
}

/* ---- Spec-verify batched causal attention (GPU forward_multi) ----
 * k queries at positions t0..t0+k-1; query i attends keys 0..t0+i (causal),
 * keys past the diagonal are masked to -inf so softmax zeroes them. q is
 * (k, n_head, hd); K/V are (T, n_kv, hd); out is (k, n_head, hd). Grid =
 * n_head*k blocks (one per head x query). Mirrors model_ref.attn_batch. */
__global__ void attention_batch_kernel(const float *__restrict__ q, const float *__restrict__ K,
                                       const float *__restrict__ V, float *__restrict__ out,
                                       int k, int T, int t0, int n_head, int n_kv, int hd,
                                       float scale) {
    extern __shared__ float scores[];          /* [T] */
    __shared__ float red[32];
    const int h = blockIdx.x / k;
    const int i = blockIdx.x - h * k;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const int limit = t0 + i;                  /* query i sees keys 0..limit */
    const float *qh = q + ((size_t)i * n_head + h) * hd;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        if (t > limit) { scores[t] = -3.4e38f; continue; }
        const float *kt = K + ((size_t)t * n_kv + kv) * hd;
        float acc = 0.0f;
        for (int d = 0; d < hd; ++d) acc += qh[d] * kt[d];
        scores[t] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {   /* block max reduce */
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);   /* masked -> exp(-inf) = 0 */
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {   /* block sum reduce */
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t <= limit; ++t) acc += scores[t] * V[((size_t)t * n_kv + kv) * hd + j];
        out[((size_t)i * n_head + h) * hd + j] = acc;
    }
}

/* f16 KV form of attention_batch_kernel: identical logic, values converted on read. */
__global__ void attention_batch_h_kernel(const float *__restrict__ q,
                                         const __half *__restrict__ K,
                                         const __half *__restrict__ V, float *__restrict__ out,
                                         int k, int T, int t0, int n_head, int n_kv, int hd,
                                         float scale) {
    extern __shared__ float scores[];          /* [T] */
    __shared__ float red[32];
    const int h = blockIdx.x / k;
    const int i = blockIdx.x - h * k;
    if (h >= n_head) return;
    const int n_rep = n_head / n_kv;
    const int kv = h / n_rep;
    const int limit = t0 + i;                  /* query i sees keys 0..limit */
    const float *qh = q + ((size_t)i * n_head + h) * hd;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        if (t > limit) { scores[t] = -3.4e38f; continue; }
        const __half *kt = K + ((size_t)t * n_kv + kv) * hd;
        float acc = 0.0f;
        for (int d = 0; d < hd; ++d) acc += qh[d] * __half2float(kt[d]);
        scores[t] = acc * scale;
    }
    __syncthreads();
    float m = -3.4e38f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, scores[t]);
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        const int nw = ((int)blockDim.x + 31) >> 5;
        float tmax = (threadIdx.x < nw) ? red[threadIdx.x] : -3.4e38f;
        if (warp == 0) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_down_sync(0xffffffffu, tmax, off));
            if (lane == 0) red[0] = tmax;
        }
        __syncthreads();
        m = red[0];
    }
    float ssum = 0.0f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        ssum += e;
    }
    __syncthreads();
    {
        const float tot = block_sum(ssum, red);
        const float inv = 1.0f / tot;
        for (int t = threadIdx.x; t < T; t += blockDim.x) scores[t] *= inv;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t <= limit; ++t)
            acc += scores[t] * __half2float(V[((size_t)t * n_kv + kv) * hd + j]);
        out[((size_t)i * n_head + h) * hd + j] = acc;
    }
}

int scoreh_attention_verify_h_dev(const float *q, const void *K, const void *V, float *out,
                                  int k, int T, int t0, int n_head, int n_kv, int hd,
                                  float scale) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || k <= 0 || T <= 0 || t0 < 0 || n_head <= 0 || n_kv <= 0 ||
        hd <= 0 || n_head % n_kv != 0) {
        set_err("attention_verify_h: bad args"); return 1;
    }
    if (T > 12288) { set_err("attention_verify_h: T > 12288 needs flash tiling"); return 2; }
    attention_batch_h_kernel<<<(unsigned)(n_head * k), 256, (size_t)T * 4, g_stream>>>(
        q, (const __half *)K, (const __half *)V, out, k, T, t0, n_head, n_kv, hd, scale);
    return launch_async("attention_verify_h");
}

int scoreh_attention_batch_dev(const float *q, const float *K, const float *V, float *out,
                               int k, int T, int t0, int n_head, int n_kv, int hd, float scale) {
    t_err[0] = '\0';
    if (!q || !K || !V || !out || k <= 0 || T <= 0 || t0 < 0 || n_head <= 0 || n_kv <= 0 || hd <= 0) {
        set_err("attention_batch_dev: bad args"); return 1;
    }
    if (T > 12288) { set_err("attention_batch_dev: T > 12288 needs flash tiling"); return 2; }
    attention_batch_kernel<<<n_head * k, 256, (size_t)T * 4, g_stream>>>(
        q, K, V, out, k, T, t0, n_head, n_kv, hd, scale);
    return launch_async("attention_batch_dev");
}
