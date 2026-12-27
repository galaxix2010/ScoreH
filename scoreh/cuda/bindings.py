"""ctypes bindings for the ScoreH native kernel DLL (scoreh/lib/scoreh.dll).

M1 surface: block dequantization. The DLL manages GPU transfer internally
(synchronous host-pointer API); later milestones add device-pointer kernels
with the same error contract (non-zero rc + scoreh_last_error message).
"""
from __future__ import annotations

import ctypes
import os
from typing import Optional

import numpy as np

from ..quant_tables import BLOCK, NAME_TYPE

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # <proj>/scoreh


class ScoreHError(RuntimeError):
    pass


_lib: Optional[ctypes.CDLL] = None


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = os.path.join(_ROOT, "lib", "scoreh.dll")
    if not os.path.isfile(path):
        raise ScoreHError(f"scoreh.dll not found at {path}; run scoreh\\cuda\\build.ps1 first")
    lib = ctypes.CDLL(path)
    lib.scoreh_dequant.restype = ctypes.c_int
    lib.scoreh_dequant.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int]
    lib.scoreh_block_bytes.restype = ctypes.c_int
    lib.scoreh_block_bytes.argtypes = [ctypes.c_int]
    lib.scoreh_block_elems.restype = ctypes.c_int
    lib.scoreh_block_elems.argtypes = [ctypes.c_int]
    lib.scoreh_last_error.restype = ctypes.c_char_p
    lib.scoreh_build_info.restype = ctypes.c_char_p
    lib.scoreh_gemv_q.restype = ctypes.c_int
    lib.scoreh_gemv_q.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
    lib.scoreh_gemv_f32.restype = ctypes.c_int
    lib.scoreh_gemv_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_longlong, ctypes.c_longlong]
    lib.scoreh_gemv_q_host.restype = ctypes.c_int
    lib.scoreh_gemv_q_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
    lib.scoreh_gemv_f32_host.restype = ctypes.c_int
    lib.scoreh_gemv_f32_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_longlong, ctypes.c_longlong]
    lib.scoreh_hc_norm.restype = ctypes.c_int
    lib.scoreh_hc_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.scoreh_hc_mix.restype = ctypes.c_int
    lib.scoreh_hc_mix.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int]
    lib.scoreh_hc_write.restype = ctypes.c_int
    lib.scoreh_hc_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_int]
    lib.scoreh_act.restype = ctypes.c_int
    lib.scoreh_act.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.scoreh_gdn_out_norm.restype = ctypes.c_int
    lib.scoreh_gdn_out_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.scoreh_gdn_conv.restype = ctypes.c_int
    lib.scoreh_gdn_conv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int]
    lib.scoreh_l2norm.restype = ctypes.c_int
    lib.scoreh_l2norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.scoreh_gdn_step.restype = ctypes.c_int
    lib.scoreh_gdn_step.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
    lib.scoreh_norm_rope.restype = ctypes.c_int
    lib.scoreh_norm_rope.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int]
    lib.scoreh_attention.restype = ctypes.c_int
    lib.scoreh_attention.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_float]
    lib.scoreh_gate_mul.restype = ctypes.c_int
    lib.scoreh_gate_mul.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    lib.scoreh_router_topk.restype = ctypes.c_int
    lib.scoreh_router_topk.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_int, ctypes.c_int]
    lib.scoreh_weighted_sum.restype = ctypes.c_int
    lib.scoreh_weighted_sum.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
    lib.scoreh_vram_info.restype = ctypes.c_int
    lib.scoreh_vram_info.argtypes = [ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong)]
    lib.scoreh_vram_alloc.restype = ctypes.c_longlong
    lib.scoreh_vram_alloc.argtypes = [ctypes.c_longlong]
    lib.scoreh_vram_write.restype = ctypes.c_int
    lib.scoreh_vram_write.argtypes = [ctypes.c_longlong, ctypes.c_void_p, ctypes.c_longlong]
    lib.scoreh_vram_read.restype = ctypes.c_int
    lib.scoreh_vram_read.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_longlong]
    lib.scoreh_vram_free.restype = None
    lib.scoreh_vram_free.argtypes = [ctypes.c_longlong]
    lib.scoreh_vram_trim.restype = ctypes.c_int
    lib.scoreh_vram_trim.argtypes = []
    lib.scoreh_host_alloc.restype = ctypes.c_longlong
    lib.scoreh_host_alloc.argtypes = [ctypes.c_longlong]
    lib.scoreh_host_devptr.restype = ctypes.c_longlong
    lib.scoreh_host_devptr.argtypes = [ctypes.c_longlong]
    lib.scoreh_host_free.restype = ctypes.c_int
    lib.scoreh_host_free.argtypes = [ctypes.c_longlong]
    lib.scoreh_gemv_q_devw.restype = ctypes.c_int
    lib.scoreh_gemv_q_devw.argtypes = [ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
    lib.scoreh_gemv_f32_devw.restype = ctypes.c_int
    lib.scoreh_gemv_f32_devw.argtypes = [ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_longlong, ctypes.c_longlong]
    # M5a device-pointer async wrappers
    _vp = ctypes.c_void_p
    _li = ctypes.c_longlong
    _ii = ctypes.c_int
    _ff = ctypes.c_float
    _fd = ctypes.c_double
    for _name, _at in (
        ("scoreh_hc_norm_dev", [_vp, _vp, _vp, _ii, _ii, _ff]),
        ("scoreh_hc_norm_batch_dev", [_vp, _vp, _vp, _ii, _ii, _ff, _ii]),
        ("scoreh_hc_mix_dev", [_vp, _vp, _vp, _ii, _ii]),
        ("scoreh_hc_mix_inj_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_hc_mix_inj_batch_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii]),
        ("scoreh_hc_write_inj_nc_dev", [_vp, _ii, _vp, _ii, _vp, _ii, _ii, _ii, _ii]),
        ("scoreh_hc_write_inj_dev", [_vp, _vp, _vp, _ii, _ii]),
        ("scoreh_act_dev", [_vp, _vp, _ii, _ii, _ff]),
        ("scoreh_gdn_conv_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii]),
        ("scoreh_l2norm_dev", [_vp, _vp, _ii, _ii, _ff, _ff]),
        ("scoreh_gdn_gates_dev", [_vp, _vp, _vp, _vp, _vp, _vp, _ii]),
        ("scoreh_gdn_step_dev", [_vp] * 7 + [_ii, _ii, _ii]),
        ("scoreh_gdn_step_split_dev", [_vp] * 7 + [_ii, _ii, _ii]),
        ("scoreh_gdn_scan_split_dev", [_vp] * 7 + [_ii, _ii, _ii]),
        ("scoreh_l2norm_nc_dev", [_vp, _vp, _ii, _ii, _ii, _ii, _ff, _ff]),
        ("scoreh_gdn_gates_nc_dev", [_vp, _vp, _vp, _vp, _vp, _vp, _ii, _ii]),
        ("scoreh_gdn_out_norm_nc_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ff]),
        ("scoreh_gdn_out_norm_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ff]),
        ("scoreh_norm_rope_nc_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ff, _ii]),
        ("scoreh_norm_rope_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ff, _ii]),
        ("scoreh_attention_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_attention_h_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_attention_batch_h_dev",
         [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_attention_masked_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ff, _vp]),
        ("scoreh_attention_masked_h_dev",
         [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_attention_masked_split_h_dev",
         [_vp, _vp, _vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ff, _ii, _vp]),
        ("scoreh_qsa_prompt_attn_h_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ff, _ii, _ii]),
        ("scoreh_qsa_prompt_attn_tiered_h_dev",
         [_vp] * 7 + [_ii] * 5 + [_ff] + [_ii] * 3),
        ("scoreh_qsa_prompt_attn_staged_h_dev",
         [_vp] * 7 + [_ii] * 5 + [_ff] + [_ii] * 3),
        ("scoreh_qsa_gather_padded_h16_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _vp]),
        ("scoreh_qsa_gather_tiered_h16_dev",
         [_vp] * 7 + [_ii] * 8),
        ("scoreh_gate_mul_dev", [_vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_gate_mul_nc_dev", [_vp, _vp, _vp, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_pool_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ff, _vp]),
        ("scoreh_qsa_score_dev", [_vp, _vp, _vp, _ii, _ii, _ii, _ff, _vp]),
        ("scoreh_qsa_pool_batch_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_qsa_score_batch_dev",
         [_vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_qsa_idxwin_save_dev", [_vp, _vp, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_topk_dev", [_vp, _vp, _ii, _ii, _vp]),
        ("scoreh_qsa_topk_batch_dev",
         [_vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_topk_batch_long_dev",
         [_vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_topk_force_own_dev",
         [_vp, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_prep_dev", [_vp, _vp, _ii, _ii]),
        ("scoreh_idxwin_store_dev", [_vp, _vp, _vp, _ii, _ii]),
        ("scoreh_qsa_gather_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_gather_padded_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii]),
        # f16 KV storage (plan C): same shapes, half the KV footprint.
        ("scoreh_kv_append_h_dev", [_vp, _vp, _ii, _ii]),
        ("scoreh_kv_append_pos_h_dev", [_vp, _vp, _vp, _li]),
        ("scoreh_attention_pos_h_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ff, _ii]),
        ("scoreh_qsa_gather_padded_h_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _vp]),
        ("scoreh_copy_bytes_dev", [_vp, _vp, _li]),
        # Q8_0 KV storage (plan C+)
        ("scoreh_gemm_q8t_tc_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_gemm_q8_tc_dev", [_vp, _ii, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_gemm_bf16_silu_tc_dev", [_vp, _vp, _vp, _ii, _ii, _ii, _ff]),
        ("scoreh_gemm_tf32_dev", [_vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_kv_append_q8_dev", [_vp, _vp, _ii, _ii]),
        ("scoreh_kv_append_pos_q8_dev", [_vp, _vp, _vp, _ii]),
        ("scoreh_attention_pos_q8_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ff, _ii, _ii]),
        ("scoreh_qsa_gather_padded_q8_dev",
         [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_qsa_gather_tiered_q8_dev",
         [_vp] * 7 + [_ii] * 9),
        ("scoreh_gdn_conv_nc_dev", [_vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_router_topk_nc_dev", [_vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_router_topk_dev", [_vp, _vp, _vp, _ii, _ii]),
        ("scoreh_weighted_sum_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_gemv_f32_dev", [_vp, _vp, _vp, _li, _li]),
        ("scoreh_gemv_f32_block_nc_dev", [_vp, _vp, _vp, _li, _li, _ii, _li, _li]),
        ("scoreh_gemv_f32_warp_nc_dev", [_vp, _vp, _vp, _li, _li, _ii, _li, _li]),
        ("scoreh_gemv_q_dev", [_vp, _vp, _vp, _li, _li, _ii]),
        ("scoreh_gemv_q_nc_dev", [_vp, _vp, _vp, _li, _li, _ii, _ii, _li, _li]),
        ("scoreh_broadcast_dev", [_vp, _vp, _ii, _ii]),
        ("scoreh_broadcast_nc_dev", [_vp, _vp, _ii, _ii, _ii]),
        ("scoreh_kv_store_nc_dev", [_vp, _vp, _ii, _ii, _ii, _ii]),
        ("scoreh_kv_append_dev", [_vp, _vp, _ii, _ii]),
        ("scoreh_sync", []),
        ("scoreh_silu_mul_dev", [_vp, _vp, _vp, _ii]),
        ("scoreh_moe_epilogue_nc_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_gate_scale_dev", [_vp, _vp, _vp, _ii]),
        ("scoreh_argmax_dev", [_vp, _vp, _ii]),
        ("scoreh_argmax_penalized_dev", [_vp, _vp, _fd, _vp, _ii]),
        ("scoreh_ple_post_dev", [_vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp,
                                 _ff, _ii, _ii, _ii, _ii]),
        ("scoreh_ple_post_nc_dev", [_vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp,
                                    _ff, _ii, _ii, _ii, _ii, _ii, _li]),
        ("scoreh_gemv_bf16_dev", [_vp, _vp, _vp, _li, _li]),
        ("scoreh_gemv_bf16_silu_dev", [_vp, _vp, _vp, _li, _li, _ff]),
        ("scoreh_gemv_bf16_silu2_dev", [_vp, _vp, _vp, _li, _li, _ff]),
        ("scoreh_gemv_bf16_silu2_nc_dev", [_vp, _vp, _vp, _li, _li, _ff, _ii, _li, _li]),
        ("scoreh_act_quant_q8_0_dev", [_vp, _vp, _vp, _li]),
        ("scoreh_act_quant_q8_K_dev", [_vp, _vp, _li]),
        ("scoreh_act_quant_q8_1_dev", [_vp, _vp, _li]),
        ("scoreh_mmvq_q8_0_nc_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_mmvq_q8_0_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_mmvq_q8_0_pair_silu_dev", [_vp, _vp, _li, _vp, _vp, _ii, _ii]),
        ("scoreh_mmvq_q5_K_nc_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_mmvq_q5_K_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_mmvq_q4_K_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_mmvq_q6_K_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_mmvq_iq4_XS_dev", [_vp, _li, _vp, _vp, _ii, _ii, _ii]),
        ("scoreh_gemv_int8_dev", [_vp, _vp, _vp, _vp, _li, _li]),
        ("scoreh_expert_gemv_iq4xs_nc_dev",
         [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_expert_gemv_nc_dev",
         [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_expert_gate_up_silu_nc_dev",
         [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_expert_gemv_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_expert_gemv_gate_up_silu_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_expert_gemv_q4k_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_expert_gemv_iq4xs_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii]),
        ("scoreh_graph_begin_slot", [_ii]),
        ("scoreh_graph_begin_capture", []),
        ("scoreh_graph_end_capture", []),
        ("scoreh_graph_launch", []),
        ("scoreh_graph_free", []),
        ("scoreh_pos_bump_dev", [_vp, _li]),
        ("scoreh_kv_append_pos_dev", [_vp, _vp, _vp, _li]),
        ("scoreh_attention_pos_dev", [_vp, _vp, _vp, _vp, _vp, _ii, _ii, _ii, _ff, _ii]),
        ("scoreh_attention_batch_dev", [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ff]),
        ("scoreh_attention_verify_h_dev",
         [_vp, _vp, _vp, _vp, _ii, _ii, _ii, _ii, _ii, _ii, _ff]),
    ):
        getattr(lib, _name).restype = ctypes.c_int
        getattr(lib, _name).argtypes = _at
    _lib = lib
    return lib


def build_info() -> str:
    return _load().scoreh_build_info().decode("ascii")


def block_geometry(qtype: str) -> tuple[int, int]:
    """(block_size elems, type_size bytes) as the DLL sees them."""
    lib = _load()
    t = NAME_TYPE[qtype]
    return lib.scoreh_block_elems(t), lib.scoreh_block_bytes(t)


def dequant(blocks: np.ndarray, qtype: str) -> np.ndarray:
    """(n, type_size) uint8 blocks -> (n, block_size) float32, bit-exact vs dequant_ref."""
    lib = _load()
    bs, ts = BLOCK[qtype]
    a = np.ascontiguousarray(blocks)
    if a.dtype != np.uint8:
        raise TypeError(f"dequant: expected uint8 blocks, got {a.dtype}")
    if a.ndim != 2 or a.shape[1] != ts:
        raise ValueError(f"dequant: expected (n, {ts}) uint8 blocks, got shape {a.shape}")
    n = a.shape[0]
    out = np.empty((n, bs), dtype=np.float32)
    if n == 0:
        return out
    rc = lib.scoreh_dequant(a.ctypes.data_as(ctypes.c_void_p),
                            out.ctypes.data_as(ctypes.c_void_p), n, NAME_TYPE[qtype])
    if rc != 0:
        raise ScoreHError(f"scoreh_dequant failed (rc={rc}): {lib.scoreh_last_error().decode('ascii', 'replace')}")
    return out


def _rc_check(lib, fn: str, rc: int) -> None:
    if rc != 0:
        raise ScoreHError(f"{fn} failed (rc={rc}): {lib.scoreh_last_error().decode('ascii', 'replace')}")


def gemv_q(W_packed: np.ndarray, x: np.ndarray, K: int, N: int, qtype: str) -> np.ndarray:
    """Fused dequant GEMV (host pointers): y[N] = x[K] @ W[K,N], W packed GGUF-flat.

    Tolerance-verified against numpy (accumulation order differs by fp32 rounding).
    """
    lib = _load()
    W = np.ascontiguousarray(W_packed, dtype=np.uint8)
    xs = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty(N, dtype=np.float32)
    rc = lib.scoreh_gemv_q_host(W.ctypes.data_as(ctypes.c_void_p),
                                xs.ctypes.data_as(ctypes.c_void_p),
                                y.ctypes.data_as(ctypes.c_void_p), K, N, NAME_TYPE[qtype])
    _rc_check(lib, "scoreh_gemv_q_host", rc)
    return y


def gemv_f32(W_flat: np.ndarray, x: np.ndarray, K: int, N: int) -> np.ndarray:
    """f32-weight GEMV: W_flat is the dequantized GGUF-flat buffer (k + K*n fastest)."""
    lib = _load()
    W = np.ascontiguousarray(W_flat, dtype=np.float32)
    xs = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty(N, dtype=np.float32)
    rc = lib.scoreh_gemv_f32_host(W.ctypes.data_as(ctypes.c_void_p),
                                  xs.ctypes.data_as(ctypes.c_void_p),
                                  y.ctypes.data_as(ctypes.c_void_p), K, N)
    _rc_check(lib, "scoreh_gemv_f32_host", rc)
    return y


def hc_norm(streams: np.ndarray, gamma: np.ndarray, hc: int, hidden: int, eps: float) -> np.ndarray:
    """Per-stream RMSNorm x gamma -> (hc, hidden) float32."""
    lib = _load()
    s = np.ascontiguousarray(streams, dtype=np.float32)
    g = np.ascontiguousarray(gamma, dtype=np.float32)
    out = np.empty((hc, hidden), dtype=np.float32)
    rc = lib.scoreh_hc_norm(s.ctypes.data_as(ctypes.c_void_p), g.ctypes.data_as(ctypes.c_void_p),
                            out.ctypes.data_as(ctypes.c_void_p), hc, hidden, eps)
    _rc_check(lib, "scoreh_hc_norm", rc)
    return out


def hc_mix(xn: np.ndarray, gate: np.ndarray, hc: int, hidden: int) -> np.ndarray:
    """Gated stream-mean mix -> (hidden,) float32."""
    lib = _load()
    a = np.ascontiguousarray(xn, dtype=np.float32)
    g = np.ascontiguousarray(gate, dtype=np.float32)
    out = np.empty(hidden, dtype=np.float32)
    rc = lib.scoreh_hc_mix(a.ctypes.data_as(ctypes.c_void_p), g.ctypes.data_as(ctypes.c_void_p),
                           out.ctypes.data_as(ctypes.c_void_p), hc, hidden)
    _rc_check(lib, "scoreh_hc_mix", rc)
    return out


def hc_write(streams: np.ndarray, y: np.ndarray, w: np.ndarray, hc: int, hidden: int) -> np.ndarray:
    """In-place gated write; returns the updated (hc, hidden) streams."""
    lib = _load()
    s = np.ascontiguousarray(streams, dtype=np.float32).copy()
    yy = np.ascontiguousarray(y, dtype=np.float32)
    ww = np.ascontiguousarray(w, dtype=np.float32)
    rc = lib.scoreh_hc_write(s.ctypes.data_as(ctypes.c_void_p), yy.ctypes.data_as(ctypes.c_void_p),
                             ww.ctypes.data_as(ctypes.c_void_p), hc, hidden)
    _rc_check(lib, "scoreh_hc_write", rc)
    return s


def act(x: np.ndarray, kind: str) -> np.ndarray:
    """Elementwise silu ('silu') / sigmoid ('sigmoid') -> float32."""
    lib = _load()
    a = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(a)
    rc = lib.scoreh_act(a.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                        a.size, 0 if kind == "silu" else 1)
    _rc_check(lib, "scoreh_act", rc)
    return out


def gdn_out_norm(o: np.ndarray, z: np.ndarray, norm_w: np.ndarray,
                 heads: int, hd: int, eps: float) -> np.ndarray:
    """Per-head rmsnorm(o)*norm_w*sigmoid(z) -> (heads*hd,) float32."""
    lib = _load()
    oo = np.ascontiguousarray(o, dtype=np.float32)
    zz = np.ascontiguousarray(z, dtype=np.float32)
    nw = np.ascontiguousarray(norm_w, dtype=np.float32)
    out = np.empty(heads * hd, dtype=np.float32)
    rc = lib.scoreh_gdn_out_norm(oo.ctypes.data_as(ctypes.c_void_p), zz.ctypes.data_as(ctypes.c_void_p),
                                 nw.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                                 heads, hd, eps)
    _rc_check(lib, "scoreh_gdn_out_norm", rc)
    return out


def gdn_conv(hist: np.ndarray, qkv_new: np.ndarray, w: np.ndarray, taps: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal conv + SiLU. hist [(taps-1), C], qkv_new [C], w [C, taps].
    Returns (out [C], hist_new [(taps-1), C])."""
    lib = _load()
    h = np.ascontiguousarray(hist, dtype=np.float32)
    qn = np.ascontiguousarray(qkv_new, dtype=np.float32)
    ww = np.ascontiguousarray(w, dtype=np.float32)
    C = qn.size
    out = np.empty(C, dtype=np.float32)
    hist_new = np.empty_like(h)
    rc = lib.scoreh_gdn_conv(h.ctypes.data_as(ctypes.c_void_p), qn.ctypes.data_as(ctypes.c_void_p),
                             ww.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                             hist_new.ctypes.data_as(ctypes.c_void_p), C, taps)
    _rc_check(lib, "scoreh_gdn_conv", rc)
    return out, hist_new


def l2norm(x: np.ndarray, eps: float, scale: float = 1.0) -> np.ndarray:
    """Per-row L2 norm x scale; x (rows, cols) -> same shape."""
    lib = _load()
    a = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(a)
    rows, cols = a.shape
    rc = lib.scoreh_l2norm(a.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                           rows, cols, eps, scale)
    _rc_check(lib, "scoreh_l2norm", rc)
    return out


def gdn_step(state: np.ndarray, q: np.ndarray, k: np.ndarray, v: np.ndarray,
             gexp: np.ndarray, beta: np.ndarray, NV: int, NK: int, S: int) -> tuple[np.ndarray, np.ndarray]:
    """Recurrent gated delta step (tiled pairing). state [NV,S,S] updated in place.
    Returns (state, o [NV,S])."""
    lib = _load()
    st = np.ascontiguousarray(state, dtype=np.float32).copy()
    qq = np.ascontiguousarray(q, dtype=np.float32)
    kk = np.ascontiguousarray(k, dtype=np.float32)
    vv = np.ascontiguousarray(v, dtype=np.float32)
    ge = np.ascontiguousarray(gexp, dtype=np.float32)
    bb = np.ascontiguousarray(beta, dtype=np.float32)
    o = np.empty(NV * S, dtype=np.float32)
    rc = lib.scoreh_gdn_step(st.ctypes.data_as(ctypes.c_void_p), qq.ctypes.data_as(ctypes.c_void_p),
                             kk.ctypes.data_as(ctypes.c_void_p), vv.ctypes.data_as(ctypes.c_void_p),
                             ge.ctypes.data_as(ctypes.c_void_p), bb.ctypes.data_as(ctypes.c_void_p),
                             o.ctypes.data_as(ctypes.c_void_p), NV, NK, S)
    _rc_check(lib, "scoreh_gdn_step", rc)
    return st, o.reshape(NV, S)


def norm_rope(x: np.ndarray, w: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray,
              rows: int, cols: int, x_stride: int, rot: int, eps: float,
              plus_one: bool = True) -> np.ndarray:
    """Per-row RMSNorm x (1+w) + partial split-half RoPE -> [rows, cols] f32."""
    lib = _load()
    xx = np.ascontiguousarray(x, dtype=np.float32)
    ww = np.ascontiguousarray(w, dtype=np.float32)
    cc = np.ascontiguousarray(cos_t, dtype=np.float32)
    ss = np.ascontiguousarray(sin_t, dtype=np.float32)
    out = np.empty((rows, cols), dtype=np.float32)
    rc = lib.scoreh_norm_rope(xx.ctypes.data_as(ctypes.c_void_p), ww.ctypes.data_as(ctypes.c_void_p),
                              cc.ctypes.data_as(ctypes.c_void_p), ss.ctypes.data_as(ctypes.c_void_p),
                              out.ctypes.data_as(ctypes.c_void_p), rows, cols, x_stride, rot,
                              eps, 1 if plus_one else 0)
    _rc_check(lib, "scoreh_norm_rope", rc)
    return out


def attention(q: np.ndarray, K: np.ndarray, V: np.ndarray, n_head: int, n_kv: int,
              hd: int, scale: float) -> np.ndarray:
    """softmax(q路K^T*scale)路V, GQA grouped -> [n_head, hd] f32. K/V [T, n_kv, hd]."""
    lib = _load()
    qq = np.ascontiguousarray(q, dtype=np.float32)
    kk = np.ascontiguousarray(K, dtype=np.float32)
    vv = np.ascontiguousarray(V, dtype=np.float32)
    T = kk.shape[0]
    out = np.empty(n_head * hd, dtype=np.float32)
    rc = lib.scoreh_attention(qq.ctypes.data_as(ctypes.c_void_p), kk.ctypes.data_as(ctypes.c_void_p),
                              vv.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p),
                              T, n_head, n_kv, hd, scale)
    _rc_check(lib, "scoreh_attention", rc)
    return out.reshape(n_head, hd)


def gate_mul(attn: np.ndarray, qkv: np.ndarray, n_head: int, hd: int) -> np.ndarray:
    """y = attn * sigmoid(gate); gate read strided from the [q|gate] plane."""
    lib = _load()
    aa = np.ascontiguousarray(attn, dtype=np.float32)
    qq = np.ascontiguousarray(qkv, dtype=np.float32)
    out = np.empty(n_head * hd, dtype=np.float32)
    rc = lib.scoreh_gate_mul(aa.ctypes.data_as(ctypes.c_void_p), qq.ctypes.data_as(ctypes.c_void_p),
                             out.ctypes.data_as(ctypes.c_void_p), n_head, hd, 2 * hd)
    _rc_check(lib, "scoreh_gate_mul", rc)
    return out


def router_topk(logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Softmax-all -> stable descending top-k (ties by index) -> renormalize.
    Returns (idx [k] int32, wts [k] f32)."""
    lib = _load()
    lg = np.ascontiguousarray(logits, dtype=np.float32)
    E = lg.size
    idx = np.empty(k, dtype=np.int32)
    wts = np.empty(k, dtype=np.float32)
    rc = lib.scoreh_router_topk(lg.ctypes.data_as(ctypes.c_void_p),
                                idx.ctypes.data_as(ctypes.c_void_p),
                                wts.ctypes.data_as(ctypes.c_void_p), E, k)
    _rc_check(lib, "scoreh_router_topk", rc)
    return idx, wts


def weighted_sum(outs: np.ndarray, wts: np.ndarray, extra: np.ndarray | None,
                 n: int) -> np.ndarray:
    """y = extra + sum_i wts[i]*outs[i]; outs [n_exp, n]."""
    lib = _load()
    oo = np.ascontiguousarray(outs, dtype=np.float32)
    ww = np.ascontiguousarray(wts, dtype=np.float32)
    has_extra = extra is not None
    ee = np.ascontiguousarray(extra, dtype=np.float32) if has_extra else None
    y = np.empty(n, dtype=np.float32)
    rc = lib.scoreh_weighted_sum(oo.ctypes.data_as(ctypes.c_void_p), ww.ctypes.data_as(ctypes.c_void_p),
                                 ee.ctypes.data_as(ctypes.c_void_p) if has_extra else None,
                                 y.ctypes.data_as(ctypes.c_void_p), oo.shape[0], n,
                                 1 if has_extra else 0)
    _rc_check(lib, "scoreh_weighted_sum", rc)
    return y


def vram_info() -> tuple[int, int]:
    """(free_bytes, total_bytes) currently free/total on the GPU."""
    lib = _load()
    fb = ctypes.c_longlong()
    tb = ctypes.c_longlong()
    rc = lib.scoreh_vram_info(ctypes.byref(fb), ctypes.byref(tb))
    _rc_check(lib, "scoreh_vram_info", rc)
    return fb.value, tb.value


def vram_alloc(nbytes: int) -> int:
    """Allocate nbytes of VRAM; returns opaque device pointer (raises on failure)."""
    lib = _load()
    p = lib.scoreh_vram_alloc(nbytes)
    if p == 0:
        raise ScoreHError(f"scoreh_vram_alloc({nbytes}) failed: {lib.scoreh_last_error().decode('ascii', 'replace')}")
    return p


def vram_write(dev_ptr: int, host: np.ndarray) -> None:
    lib = _load()
    a = np.ascontiguousarray(host)
    rc = lib.scoreh_vram_write(dev_ptr, a.ctypes.data_as(ctypes.c_void_p), a.nbytes)
    _rc_check(lib, "scoreh_vram_write", rc)


def vram_read(host: np.ndarray, dev_ptr: int) -> None:
    lib = _load()
    a = np.ascontiguousarray(host)
    rc = lib.scoreh_vram_read(a.ctypes.data_as(ctypes.c_void_p), dev_ptr, a.nbytes)
    _rc_check(lib, "scoreh_vram_read", rc)


def vram_free(dev_ptr: int) -> None:
    _load().scoreh_vram_free(dev_ptr)


def vram_trim() -> None:
    """Return unused pool memory to the OS (shared-GPU hygiene after frees)."""
    rc = _load().scoreh_vram_trim()
    if rc != 0:
        lib = _load()
        raise ScoreHError(f"scoreh_vram_trim failed (rc={rc}): {lib.scoreh_last_error().decode('ascii', 'replace')}")


def host_alloc(nbytes: int) -> tuple[int, int]:
    """Allocate nbytes of pinned, device-mapped host RAM -> (host_ptr, dev_ptr)."""
    lib = _load()
    h = int(lib.scoreh_host_alloc(int(nbytes)))
    if h == 0:
        raise MemoryError(
            f"host KV allocation of {nbytes / 2**30:.2f} GiB failed: "
            f"{lib.scoreh_last_error().decode('ascii', 'replace')}")
    d = int(lib.scoreh_host_devptr(h))
    if d == 0:
        lib.scoreh_host_free(h)
        raise ScoreHError(
            f"host KV mapping failed: {lib.scoreh_last_error().decode('ascii', 'replace')}")
    return h, d


def host_free(host_ptr: int) -> None:
    """Release a buffer returned by host_alloc (its mapped device pointer dies too)."""
    lib = _load()
    rc = lib.scoreh_host_free(int(host_ptr))
    _rc_check(lib, "scoreh_host_free", rc)


def host_view(host_ptr: int, nbytes: int) -> np.ndarray:
    """Zero-copy uint8 numpy view over pinned mapped host memory."""
    buf = (ctypes.c_uint8 * int(nbytes)).from_address(int(host_ptr))
    return np.frombuffer(buf, dtype=np.uint8)


def gemv_q_devw(dW: int, x: np.ndarray, K: int, N: int, qtype: str) -> np.ndarray:
    """Fused dequant GEMV with W device-resident; x host, y host."""
    lib = _load()
    xs = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty(N, dtype=np.float32)
    rc = lib.scoreh_gemv_q_devw(dW, xs.ctypes.data_as(ctypes.c_void_p),
                                y.ctypes.data_as(ctypes.c_void_p), K, N, NAME_TYPE[qtype])
    _rc_check(lib, "scoreh_gemv_q_devw", rc)
    return y


def gemv_f32_devw(dW: int, x: np.ndarray, K: int, N: int) -> np.ndarray:
    """f32 GEMV with W device-resident; x host, y host."""
    lib = _load()
    xs = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty(N, dtype=np.float32)
    rc = lib.scoreh_gemv_f32_devw(dW, xs.ctypes.data_as(ctypes.c_void_p),
                                  y.ctypes.data_as(ctypes.c_void_p), K, N)
    _rc_check(lib, "scoreh_gemv_f32_devw", rc)
    return y


# ---- M5a device-pointer async wrappers (raw device pointers, no copies) ----

def _p(a) -> int:
    """Device pointer (int) passthrough, or numpy buffer address."""
    return a if isinstance(a, int) else a.ctypes.data


def dev_call(name: str, *args) -> None:
    """Call a *_dev wrapper with device pointers (ints) / small host arrays.

    Eager decode issues ~1430 of these per token and the Python side is a
    measurable part of a ~5 us launch: pass the arguments straight to ctypes
    (its argtypes convert the int/float scalars) and only build a converted
    argument list on the rare ndarray call, where ctypes raises ArgumentError."""
    lib = _load()
    fn = getattr(lib, name)
    try:
        rc = fn(*args)
    except (ctypes.ArgumentError, TypeError):
        ca = []
        for a in args:
            if isinstance(a, np.ndarray):
                ca.append(a.ctypes.data_as(ctypes.c_void_p))
            else:
                ca.append(a)
        rc = fn(*ca)
    if rc != 0:
        raise ScoreHError(f"{name} failed (rc={rc}): {lib.scoreh_last_error().decode('ascii', 'replace')}")


def sync() -> None:
    lib = _load()
    rc = lib.scoreh_sync()
    if rc != 0:
        raise ScoreHError(f"scoreh_sync failed: {lib.scoreh_last_error().decode('ascii', 'replace')}")
