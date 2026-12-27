"""ctypes binding for the vendored prompt GEMM (scoreh/lib/scoreh_pgemm.dll).

The kernel reads GGUF Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS blocks in place and computes
y[nrows][w_rows] = W[w_rows][w_cols] @ x[nrows][w_cols]^T with int8 tensor
cores (activation image: 40 B per 32-value block). It is used for the prefill
dense projections and grouped MoE gate/up/down; Q5_K weights keep the existing NC path.
"""
from __future__ import annotations

import ctypes
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "lib", "scoreh_pgemm.dll")
_TYPE = {"Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23}
_lib = None


def _load():
    global _lib
    if _lib is None:
        if not os.path.isfile(_PATH):
            return None
        lib = ctypes.CDLL(_PATH)
        lib.sh_pgemm_last_error.restype = ctypes.c_char_p
        lib.sh_pgemm_run.restype = ctypes.c_int
        lib.sh_pgemm_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                     ctypes.c_longlong, ctypes.c_longlong,
                                     ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.sh_pgemm_product.restype = ctypes.c_int
        lib.sh_pgemm_product.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong,
            ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_longlong]
        _lib = lib
    return _lib


def available() -> bool:
    return _load() is not None


def supported(qtype: str) -> bool:
    return qtype in _TYPE


def dtype_id(qtype: str) -> int:
    return _TYPE[qtype]


def gemm(wdev: int, qtype: str, w_rows: int, w_cols: int, xdev: int,
         nrows: int, ydev: int) -> int:
    """Enqueue y[nrows][w_rows] = W @ x^T on the default stream.

    `wdev` is the raw GGUF block buffer (`_wdev_raw`), `xdev`/`ydev` are f32
    device pointers with row strides w_cols / w_rows. Returns 0 on success.
    The caller must ensure the stream ordering (ScoreH eager prefill uses the
    default stream, so kernels already execute in order).
    """
    lib = _load()
    if lib is None:
        raise RuntimeError("scoreh_pgemm.dll not found; run scoreh\\cuda\\pgemm\\build_pgemm.ps1")
    t = _TYPE.get(qtype)
    if t is None:
        raise ValueError(f"pgemm: unsupported qtype {qtype!r}")
    rc = lib.sh_pgemm_run(0, wdev, t, w_rows, w_cols, xdev, nrows, ydev)
    if rc != 0:
        msg = lib.sh_pgemm_last_error()
        raise RuntimeError(f"sh_pgemm_run failed (rc={rc}): {msg.decode('utf-8', 'replace') if msg else ''}")
    return rc


def product(wdev: int, qtype: str, w_rows: int, w_cols: int, expert_bytes: int,
            n_experts: int, xdev: int, x_ids, x_rows: int, x_ld: int,
            bounds_dev: int, out_ids, max_rows: int, ydev: int, ld_y: int) -> int:
    """Grouped/expert Product: y[out_ids[r]*ld_y] = W_expert @ x[x_ids[r]].

    x_ids / out_ids are device int32 pointers or None. bounds_dev is device
    int32[n_experts+1]. Does not synchronise.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError("scoreh_pgemm.dll not found; run scoreh\\cuda\\pgemm\\build_pgemm.ps1")
    t = _TYPE.get(qtype)
    if t is None:
        raise ValueError(f"pgemm: unsupported qtype {qtype!r}")
    rc = lib.sh_pgemm_product(0, wdev, t, w_rows, w_cols, expert_bytes, n_experts,
                              xdev, x_ids, x_rows, x_ld, bounds_dev, out_ids,
                              max_rows, ydev, ld_y)
    if rc != 0:
        msg = lib.sh_pgemm_last_error()
        raise RuntimeError(f"sh_pgemm_product failed (rc={rc}): {msg.decode('utf-8', 'replace') if msg else ''}")
    return rc
