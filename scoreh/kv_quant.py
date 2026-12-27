"""int8 KV-cache quantization (alignment step 3).

the reference engine keeps the attention KV cache in int8, cutting attention bandwidth and
memory on long contexts. This module is the quantization scheme itself; the CUDA
attention kernels that would read int8 KV directly (scoreh_attention_dev /
_pos_dev / qsa_gather_dev / kv_append_dev, which read f32 K/V today) are a
separate dedicated-window step.

Granularity-agnostic: quantize_kv_int8 does per-ROW dynamic int8 (one scale per
row = amax/127, codes -127..127). The caller picks the row granularity by how it
views the cache — per-token (rows = tokens, dim = n_head_kv*head_dim) or
per-head-per-token (rows = tokens*n_head_kv, dim = head_dim) — so the same
primitive serves whichever the attention integration wants.
"""
from __future__ import annotations

import numpy as np


def quantize_kv_int8(kv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, d) f32 KV rows -> (q (n, d) int8, scales (n,) f32). Per-row dynamic.

    scale = amax(row)/127 (1.0 for an all-zero row), codes = rint(row/scale) in
    -127..127. Per-value round-trip error is bounded by scale/2 = amax/254.
    """
    kv = np.asarray(kv, dtype=np.float32)
    if kv.ndim != 2:
        raise ValueError(f"kv must be 2-D (rows, dim), got shape {kv.shape}")
    amax = np.abs(kv).max(axis=1)
    scales = np.where(amax > 0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    q = np.rint(kv / scales[:, None]).astype(np.int8)
    return q, scales


def dequant_kv_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """(n, d) int8 codes + (n,) f32 scales -> (n, d) f32 KV rows."""
    q = np.asarray(q)
    scales = np.asarray(scales, dtype=np.float32)
    if q.ndim != 2 or scales.ndim != 1 or q.shape[0] != scales.shape[0]:
        raise ValueError(f"q {q.shape} / scales {scales.shape} mismatch")
    return q.astype(np.float32) * scales[:, None]
