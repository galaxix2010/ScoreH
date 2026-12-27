"""Engine process: model load + GEN/STOP/PING service over the line protocol.

the reference engine P0 discipline lives here: subprocess isolation, cancellation (STOP sets
a flag checked between tokens), empty-result-is-error, and never-silent failures
(any exception -> ERROR line, process stays alive for the next request).

Backend: CPU numpy reference forward (model_ref.Qwen4Forward) — the verified
semantics of analysis/05. The CUDA backend slots in behind the same generate()
interface (M3b/c).
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import threading
import time
from typing import Callable, Iterable

from ..model_ref import Qwen4Forward
from . import protocol
from .device_forward import HostKVError, PROMPT_SNAPSHOT_SCHEMA, QSA_TIERED_PROMPT_MAX
from .sampler import Sampler

# Default repetition penalty for the sampling path. 1.0 = the reference engine-equivalent
# (no penalty unless a request asks for one). The earlier 1.15 was a band-aid
# for degeneration that turned out to be WDDM VRAM-contention artifacts (see
# docs/reference_replication_plan.md), not a model property. Greedy (temp<=0)
# ignores penalties either way, so the gold-exact path is untouched.
REPETITION_PENALTY = 1.0

# Prefill cost model (recalibrated 2026-12-18 against the rc197 benchmark).
# Cold prefill has no cross-request KV cache — a huge agent context (DSH once
# sent ~571K tokens) would take hours to first token, tripping the client's
# 300s stream-idle timeout. The budget stays under that timeout so an oversized
# cold prompt fails fast with an actionable error. Appended messages in an
# ongoing conversation are NOT affected: only the delta is prefilled.
# rc197 replaced the long-prompt per-token graph replay with chunked prefill:
# 2200/4096/14628 measured 441.5/394.1/330.7 tok/s (~2.3-3.0 ms/token). The
# worst cold-start sample was n=200 at 0.80 s (4.0 ms/token). The old 16.0 was
# an rc100 measurement of the removed replay path, not this path's cost.
_PREFILL_MS_PER_TOKEN = {
    "cuda-device-fast": 4.0,        # rc197: 251.6-441.5 tok/s (n=200 cold..2200)
    "cuda-device-lowvram": 125.0,   # expert streaming ~8 tok/s
    "cuda-device": 200.0,           # coexist (f32 trunk + lazy experts), estimate
    "cpu-numpy": 5500.0,            # ~0.18 tok/s
}
# 285s: the client's stream-idle timeout is 300s; leave 15s for the first token
# and network jitter. At 4 ms/token the fast backend admits ~71K tokens; the
# configured 24,576-token KV is the practical ceiling for the DSH route.
_PREFILL_BUDGET_S = 285.0

# Short-prompt exact prefill cutoff. Prompts below idx_top_k (=2048) hand their
# state to the decode graph; their chunked prefill ran every attention tail
# through the per-token `_attn_head` (`exact=True`) only so the result stays
# bit-identical to the old per-token replay. That tail is ~500-600 tok/s: a T1
# ~1.5K prompt spent ~2.5s of its 3.0s TTFT there. Prefill prefixes (the prompt
# minus its final token; for a resume, the appended delta minus its final token)
# longer than this many tokens now take the batched prompt-attention path
# (`exact=False`) that every >=idx_top_k prompt already uses; prompts up to this
# size keep the bit-exact path. `exact` only switches the dense attention tail
# (no QSA selection below idx_top_k). 1024 keeps the rc197 exactness contract and
# tests/test_prefill_hybrid.py's n=800 probe intact while covering T1 (~1.5K).
# Measured A/B and quality gates: docs/experiments/EXP-SHORT-PREFILL.md.
SHORT_EXACT_MAX = 1024


def short_prefill_exact(graph_ok: bool, n_pre: int) -> bool:
    """Whether a short-prompt prefill must keep the bit-exact per-token tail.

    `graph_ok` is the "this prompt keeps the decode graph" condition (prompt
    shorter than idx_top_k); only such prompts ever used exact=True. `n_pre` is
    the number of prefill tokens (prompt minus the final token, which the first
    decode step still consumes through the normal/graphed path).
    """
    return bool(graph_ok and n_pre <= SHORT_EXACT_MAX)


def tiered_p1_allowed(n_tokens: int, mmvq_shared: bool,
                      env: str | None = None) -> bool:
    """Whether this request may use tiered P1 beyond the GPU KV ring.

    rc260: the tiered kernel itself is correct (1e-7 vs old gather), but on the
    fast arm (shared-expert Q8_1) it flipped T3 64K trial 2 to a wrong answer.
    With the quality arm (mmvq_shared off) the SAME 64K tiered run is 2/2
    (87.5s vs 95.5s old gather) -- so T3 quality is a numeric margin, not a
    tiered bug.  Policy: quality arm -> tiered for every prompt length; fast
    arm -> tiered only up to QSA_TIERED_PROMPT_MAX (T4 stays fast, T3 64K keeps
    the old gather + 2/2); SCOREH_QSA_P1_TIERED=1/0 forces for experiments.
    """
    if env == "1":
        return True
    if env == "0":
        return False
    if not mmvq_shared:
        return True
    return n_tokens <= QSA_TIERED_PROMPT_MAX


# rc265/rc270: prompt-length attention precision policy.  On the quality arm
# the T5 numeric sensitivity is localised to attention q/k/v/output Q8_0 prompt
# GEMM (rc264: skipping it gives T5 3/4 vs 0/4; T2/T3/T4 pass).  Skipping it on
# *short* prompts flips one 46q high answer; skipping it above 16K only costs
# ~6-9% on T2/T3/T4 without changing their answers.  So the product policy is
# a 4K..16K band: quality arm + 4096 <= prompt < 16384 -> NC Q8_1 attention
# (T5 3/4); T1/46q/retrieval keep the short path; T2 18K/T3 64K/T4 25-40K keep
# the faster Q8 attention GEMM and their 2/2 / 2/2 / 4/4.  SCOREH_ATTN_Q8_SKIP
# =1/0 still forces either way; -1 disables the upper bound for ablation.
ATTN_Q8_SKIP_MIN_TOKENS = 4096
ATTN_Q8_SKIP_MAX_TOKENS = 16384


def attn_q8_skip_for_prompt(n_tokens: int, mmvq_shared: bool,
                            env: str | None = None) -> bool:
    if env == "1":
        return True
    if env == "0":
        return False
    return (not mmvq_shared) and ATTN_Q8_SKIP_MIN_TOKENS <= n_tokens < ATTN_Q8_SKIP_MAX_TOKENS


# 2026-12-27: short-prompt auto fast arm.  The shared-expert Q8_1 GEMV ("fast
# arm") is 12-19% faster but flips 8K/18K agent answers (T2/T5); the short-chat
# target set is identical on both arms (46q high 46/46 with either arm; fast
# arm low 46/46; T1 4/4; retrieval 3/3).  So a cold prompt shorter than this
# threshold uses the fast arm, and 3K+ prompts keep the quality arm.  Auto-fast
# is GPU-fast-backend only and never overrides an explicit --mmvq-shared /
# SCOREH_MMVQ_SHARED=1; SCOREH_AUTO_FAST=0 disables it.
AUTO_FAST_MAX_TOKENS = 3072


def auto_fast_for_prompt(n_tokens: int, mmvq_shared_base: bool,
                         backend: str) -> bool:
    if mmvq_shared_base or backend != "cuda-device-fast":
        return False
    return n_tokens < AUTO_FAST_MAX_TOKENS


# rc273: HC-down bf16 tensor-core GEMM.  It is ~10% faster on T3/T4 (T3 58.4 ->
# 52.7s) but the bf16-input/f32-TC-accum order flips T2 2/2 -> 1/2 and T5
# 3/4 -> 0/4 at 8K-18K, while long prompts (T3 64K 2/2, T4 40K 4/4) keep their
# answers.  So it is a long-prompt throughput policy: quality arm + prompt >=
# 24K -> TC; shorter prompts keep the scalar bf16 NC path.  SCOREH_HC_DOWN_TC=1
# forces all prompts (A/B only; fails 8K/18K quality), =0 disables.
HC_DOWN_TC_MIN_TOKENS = 24000


def hc_down_tc_for_prompt(n_tokens: int, mmvq_shared: bool,
                          env: str | None = None) -> bool:
    if env == "1":
        return True
    if env == "0":
        return False
    return (not mmvq_shared) and n_tokens >= HC_DOWN_TC_MIN_TOKENS


# rc274: shared-expert tf32 TC GEMM.  ~8.3s faster on T3 64K (52.7 -> 44.4s)
# and T2/T4/T3 answers pass at 64K/40K, but at 8K/18K it flips T2 0/2 and
# T5 0/4 (all 46q requests error).  Same long-prompt policy as HC-down:
# quality arm + prompt >= 24K -> tf32 TC; shorter prompts keep the f32 scalar
# NC path (T1/T2/T5/46q/retrieval parity).  SCOREH_SHEXP_TF32=1/0 forces.
SHEXP_TF32_MIN_TOKENS = 24000


def shexp_tf32_for_prompt(n_tokens: int, mmvq_shared: bool,
                          env: str | None = None) -> bool:
    if env == "1":
        return True
    if env == "0":
        return False
    return (not mmvq_shared) and n_tokens >= SHEXP_TF32_MIN_TOKENS


# rc275: Q6 HC-up pgemm subset.  Base policy keeps layers 20-39 (46q 46/46);
# extending to 10-39 still passes T3 64K (2/2) and T4 (4/4) and saves another
# ~2.4s on T3, but at 8K-18K it flips T2 1/2 and T5 1/4 and 46q stays 45/46.
# So quality arm + prompt >= 24K adds layers 10-19 to the Q6 pgemm set.
Q6_LONG_EXTRA_MIN_TOKENS = 24000


def q6_long_extra_for_prompt(n_tokens: int, mmvq_shared: bool,
                             env: str | None = None) -> bool:
    if env == "1":
        return True
    if env == "0":
        return False
    return (not mmvq_shared) and n_tokens >= Q6_LONG_EXTRA_MIN_TOKENS


# rc276: tf32 TC for f32 GDN alpha/beta + MoE router logits.  T3 41.6 -> 38.7s
# and T4 pass at 64K/40K, but the exact-short-prompt path hits a TC shape bug
# (46q -> illegal memory access) and T2/T5 were not validated; so the same
# long-prompt policy applies: quality arm + prompt >= 32K -> tf32 TC; shorter
# prompts keep the f32 block-NC path.  Env =1/0 forces for A/B.
MISC_TF32_MIN_TOKENS = 32768


def _misc_tf32_for_prompt(n_tokens: int, mmvq_shared: bool,
                          env: str | None = None) -> bool:
    if env == "1":
        return True
    if env == "0":
        return False
    return (not mmvq_shared) and n_tokens >= MISC_TF32_MIN_TOKENS


def gdn_ab_tf32_for_prompt(n_tokens: int, mmvq_shared: bool,
                           env: str | None = None) -> bool:
    return _misc_tf32_for_prompt(n_tokens, mmvq_shared, env)


def router_tf32_for_prompt(n_tokens: int, mmvq_shared: bool,
                           env: str | None = None) -> bool:
    return _misc_tf32_for_prompt(n_tokens, mmvq_shared, env)


# rc277: PLE key/value f32 GEMVs via tf32 TC.  Long prompts only (same 32K
# threshold); shorter prompts keep the bit-identical warp-NC path (T2/T5/46q
# parity).  SCOREH_PLE_TF32=1/0 forces.
PLE_TF32_MIN_TOKENS = 32768


def ple_tf32_for_prompt(n_tokens: int, mmvq_shared: bool,
                        env: str | None = None) -> bool:
    if env == "1":
        return True
    if env == "0":
        return False
    return (not mmvq_shared) and n_tokens >= PLE_TF32_MIN_TOKENS


# KV capacity preallocated for the CUDA-graph (dense-window) decode path, and the
# ceiling for the graph KV base. --max-ctx can be far larger (DSH: 1048576 = 1M
# window, as the reference engine advertises); the KV past this grows on demand on
# the eager path (20 KB/token f16, 10 KB/token q8_0; the 24GB card holds roughly
# 170K f16 tokens beyond the 19.1GB weights). rc210.
GRAPH_KV_PREALLOC = 40960

# P1b host KV tiering (rc226): the GPU keeps the most recent W tokens of KV in a
# ring; every row is also mirrored in pinned, device-mapped host RAM. QSA gathers
# selected rows from whichever tier owns them. W must cover the dense window
# (idx_top_k = 2048) and be a multiple of the QSA block compression ratio (4).
# Measured (f16, 10 attention layers): 34K W=16384 -> 164.6s prefill / 56.3 tok/s
# decode, W=32768 -> 145.8s / 69.1 tok/s (tokens identical). 64K W=32768 -> 395.6s
# / 55.9 tok/s, W=65536 (all-GPU at 64K) -> 360.5s / 62.6 tok/s, same tokens.
# Default W = 32768: the fast prefill combo (prompt GEMMs + chunk 512) was
# validated with this ring, and it leaves the GPU 640MiB for the f16 ring
# instead of 1.25GiB. 34K prompts then keep 2K cold rows in host RAM and 64K
# prompts 32K: long-context prefill/decode is slower than W=65536 (measured
# 64K decode 55.9 vs 62.6 tok/s), so long chats should pass
# --kv-resident 65536 (all-GPU at 64K) when the card has the room. 96K with
# W=65536 has 32K cold rows in host RAM; 20K prompts never touch host.
KV_OFFLOAD_RESIDENT = 32768

# Prompt-prefix KV cache (rc213, P1a): during a COLD prefill, snapshot the model
# state at every PROMPT_CACHE_EVERY tokens from PROMPT_CACHE_MIN on; a later cold
# request whose first K tokens equal a stored checkpoint restores it and prefills
# only the suffix. DSH's system prompt + tools (~15.5K tokens) is identical for
# every session -> a new session's 50-67s cold prefill drops to a restore + delta.
# Each snapshot is ~20KB/token (f16 KV) so the store is bounded by bytes.
PROMPT_CACHE_EVERY = 1024
PROMPT_CACHE_MIN = 2048
# Only the last KEEP boundaries below the prompt end are snapshotted.  Each
# snapshot copies the whole KV (plus PLE/GDN state) and is serialized to disk
# synchronously; 2026-12-27 A/B (fresh cache, 18K agent prompt) measured
# 18.19s with KEEP=3 vs 16.75s with snapshots disabled, so the extra two
# boundaries were pure latency on one-shot cold requests.  The last boundary
# alone still matches every appended-prefix request (T4 multi-turn included),
# so KEEP=1 keeps the prefix-cache benefit at a third of the cost.
PROMPT_CACHE_KEEP = 1
PROMPT_CACHE_MAX = 8
PROMPT_CACHE_BYTES = int(1.2 * 2 ** 30)

# Persistent prompt-prefix cache (rc218): the same checkpoints are also written to
# disk so a server restart does not lose them (DSH's system prompt is identical
# across sessions; a fresh server would otherwise pay the cold prefill again).

# Capacity guard (rc220, P1b prep): when a request's prompt cannot fit the KV that
# the card can still hold, say so BEFORE prefilling (a readable CONTEXT_CAPACITY
# error, state untouched) instead of dying mid-prefill with a bare MemoryError.
# f16 KV is 20KB/token (10 attention layers x 2 x 1024B), q8_0 10.88KB/token.
# rc225: 0.6GiB under-estimated the real growth cost: after a 20K cold prompt + a
# short graph capture (kv cap 40960, free 1.09GiB, weights warm) a 50K prompt passed
# the pre-check, ran 178s of prefill and then died in a KV grow (0.29GiB left) --
# the grow reallocates before freeing + _blk_k / rope table / chunk buffers grow
# too. 1.0GiB covers that: 50K is now rejected up front (avail ~45.5K), 40K still
# passes (measured rc221).
CAPACITY_MARGIN_BYTES = int(1.0 * 2 ** 30)   # scratch + grow transient + aux buffers
# rc222: after only a short warm-up the expert weights a long prompt routes are
# NOT uploaded yet (lazy upload); a 60K prompt then pulled ~2GB of them in, the free
# VRAM estimate (2.35GiB) was optimistic and the KV growth died mid-prefill. Until a
# long prompt has actually run once, reserve this headroom in the pre-check so an
# over-capacity prompt is rejected BEFORE prefilling with a readable message.
CAPACITY_WEIGHT_HEADROOM_BYTES = int(2.5 * 2 ** 30)
CAPACITY_SLACK_TOKENS = 1024                 # room for the first generated token(s)
CAPACITY_HOST_MARGIN_BYTES = int(1.0 * 2 ** 30)   # leave host RAM for the OS / page cache
# rc244: once the offload ring is fully allocated there is no KV growth left to
# reserve scratch for -- only the per-request chunk/block buffers, which an
# earlier long prompt already sized. The old unconditional 1GiB margin rejected
# every following request after a warm 16K prompt left 0.95GiB free at W=32768
# (measured). Mirror the non-offload guard (it returns early when need <= cur)
# and keep a smaller steady-state floor instead.
OFFLOAD_ALLOCATED_MARGIN_BYTES = int(0.25 * 2 ** 30)


def capacity_verdict(cur_tokens: int, free_bytes: int, per_token_bytes: int,
                     need_tokens: int, kv_fmt: str,
                     margin: int = CAPACITY_MARGIN_BYTES) -> str | None:
    """None when `need_tokens` fit, else a readable CONTEXT_CAPACITY message.

    cur_tokens: the KV capacity currently allocated; free_bytes: VRAM free now;
    per_token_bytes: KV bytes per token for the active format.
    """
    if need_tokens <= cur_tokens:
        return None
    avail = cur_tokens + max(0, free_bytes - margin) // max(1, per_token_bytes)
    if need_tokens <= avail:
        return None
    other = "f16 (20KB/token)" if kv_fmt != "f16" else "q8_0 (10.88KB/token, about 2x the tokens, ~2x slower prefill)"
    return (
        f"CONTEXT_CAPACITY: the prompt needs about {need_tokens} tokens of KV, but the current "
        f"{kv_fmt} KV fits only ~{avail} tokens ({free_bytes / 2 ** 30:.2f} GiB free, "
        f"{per_token_bytes / 1024:.0f} KB/token). Nothing was prefilled. Options: switch to "
        f"--kv-fmt {other}; start a new session or shorten the history; or raise the KV budget "
        f"by closing other GPU apps."
    )


def offload_capacity_verdict(free_bytes: int, per_token_bytes: int, need_tokens: int,
                             resident_tokens: int, gpu_tokens: int = 0,
                             host_free_bytes: int | None = None,
                             margin: int = CAPACITY_MARGIN_BYTES,
                             host_margin: int = CAPACITY_HOST_MARGIN_BYTES) -> str | None:
    """None when the host-tier request fits, else a readable CONTEXT_CAPACITY error.

    GPU: the resident ring is bounded, so only the not-yet-allocated part of it
    plus the scratch margin has to fit. Host: the mirror holds every prompt row
    (rows are also kept in VRAM, so a hot row costs both tiers).
    """
    missing = max(0, int(resident_tokens) - max(0, int(gpu_tokens))) * max(1, per_token_bytes)
    # A fully allocated ring needs no KV growth, so the 1GiB grow/scratch margin
    # only applies while the window is still being allocated; the steady state
    # keeps a smaller floor (see OFFLOAD_ALLOCATED_MARGIN_BYTES).
    need_margin = margin if missing > 0 else min(margin, OFFLOAD_ALLOCATED_MARGIN_BYTES)
    if free_bytes < missing + need_margin:
        return (
            f"CONTEXT_CAPACITY: --kv-offload needs {missing / 2 ** 30:.2f} GiB for the "
            f"GPU KV window ({resident_tokens} resident tokens) plus a "
            f"{need_margin / 2 ** 30:.2f} GiB scratch margin, but only "
            f"{free_bytes / 2 ** 30:.2f} GiB is free. Nothing was prefilled. "
            "Options: close other GPU apps, lower --kv-resident, or use --kv-fmt q8_0.")
    if host_free_bytes is not None:
        need_host = need_tokens * max(1, per_token_bytes)
        if host_free_bytes < need_host + host_margin:
            return (
                f"CONTEXT_CAPACITY: --kv-offload needs about {need_host / 2 ** 30:.2f} GiB "
                f"of host RAM for {need_tokens} tokens ({per_token_bytes / 1024:.0f} KB/token), "
                f"but only {host_free_bytes / 2 ** 30:.2f} GiB is available (leaving a "
                f"{host_margin / 2 ** 30:.2f} GiB margin). Nothing was prefilled. Options: "
                "--kv-fmt q8_0 (half the host KV), shorten the history, or close other apps.")
    return None


def host_available_bytes() -> int | None:
    """Available physical host RAM, or None when the probe is unavailable."""
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullAvailPhys)
    except Exception:  # noqa: BLE001 -- optional probe; the allocation itself still guards
        return None
    return None


# P1b policy surface (rc287): align the CLI with the reference engine's
# --kv-streaming on|off|auto.  Chat/API callers keep --kv-offload as the
# explicit alias for "on"; "auto" only pays for the host mirror when the
# admission window is long enough to benefit (>= 64K) and the machine has
# room for the pinned mirror plus snapshots.  The threshold is intentionally
# conservative: below 64K the GPU holds the whole conversation and the host
# copy only costs RAM/catch-up time.
KV_STREAMING_AUTO_MIN_CTX = 65536
KV_STREAMING_AUTO_MIN_HOST_BYTES = int(4 * 2 ** 30)


def kv_streaming_policy(mode: str, *, max_ctx: int, backend: str = "gpu",
                        spec_k: int = 0,
                        host_free_bytes: int | None = None) -> tuple[bool, str]:
    """Resolve --kv-streaming into (offload_enabled, human-readable reason).

    "on" is explicit and leaves backend/spec validation to Engine (so an
    unsupported combination still fails loudly).  "auto" never turns on for
    CPU, speculative decode, a window below 64K, or when the host probe is
    unavailable / below the safety floor.
    """
    chosen = str(mode or "off").strip().lower()
    if chosen not in ("off", "on", "auto"):
        raise ValueError("kv-streaming must be one of: off, on, auto")
    if chosen == "off":
        return False, "off"
    if chosen == "on":
        return True, "on"
    if backend != "gpu":
        return False, "auto: CPU backend keeps KV on the host side without offload"
    if spec_k > 0:
        return False, "auto: --spec is not compatible with host KV offload"
    if max_ctx > 0 and max_ctx < KV_STREAMING_AUTO_MIN_CTX:
        return False, (f"auto: admission window {max_ctx} < "
                       f"{KV_STREAMING_AUTO_MIN_CTX} tokens")
    if host_free_bytes is None:
        return False, "auto: host RAM probe unavailable"
    if host_free_bytes < KV_STREAMING_AUTO_MIN_HOST_BYTES:
        return False, (f"auto: host RAM available {host_free_bytes / 2 ** 30:.2f} GiB "
                       f"< {KV_STREAMING_AUTO_MIN_HOST_BYTES / 2 ** 30:.0f} GiB")
    return True, (f"auto: admission window {max_ctx or 'unlimited'} >= "
                  f"{KV_STREAMING_AUTO_MIN_CTX}, host RAM "
                  f"{host_free_bytes / 2 ** 30:.2f} GiB")


PROMPT_CACHE_DIR_ENV = "SCOREH_PROMPT_CACHE_DIR"
PROMPT_CACHE_DISK_MAX_FILES = 12
PROMPT_CACHE_DISK_BYTES = int(2.5 * 2 ** 30)


def prompt_cache_dir() -> str | None:
    """Directory of the persistent prefix cache (None = disabled/unwritable)."""
    d = os.environ.get(PROMPT_CACHE_DIR_ENV)
    if not d:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "ScoreH", "prompt_cache")
    try:
        os.makedirs(d, exist_ok=True)
        return d
    except OSError:
        return None


def _pc_hash(ids: list[int]) -> str:
    h = hashlib.sha1()
    for t in ids:
        h.update(int(t).to_bytes(4, "little", signed=True))
    return h.hexdigest()



class Engine:
    def __init__(self, gguf_path: str, init_mode: str = "all",
                 backend: str = "cpu", fast: bool = False, lowvram: bool = False,
                 max_ctx: int = 0, ple_gguf: str = "", spec_k: int = 0,
                 mmvq_trunk: bool = False, expert_mmvq: bool = False,
                 gdn_split: bool = True, mmvq_shared: bool = False,
                 # 512: the prompt-GEMM prefill path (now default; Q8_0/Q5_K/Q6_K HC-up
                 # and grouped MoE) amortises the int8 activation image over a larger
                 # chunk. Measured with the best combo, engine-internal: 4K 2.80s
                 # (1443 tok/s), 16K 11.44s (1383 tok/s) vs chunk 64 at 8.05s / 32.20s
                 # on the old scalar path. 0 = per-token prefill; 64 still works and is
                 # the escape hatch for comparisons (the old NC kernels' register limit
                 # only applies when the prompt GEMMs are off).
                 prefill_chunk: int = 1024, kv_fmt: str = "f16",
                 idx_top_k: int = 0, kv_offload: bool = False,
                 kv_resident: int = KV_OFFLOAD_RESIDENT):
        # ple_gguf = shard2 (the PLE/Engram n-gram table). Supplying it turns PLE
        # on (PLE is part of the model); the gold PLE-zero capture path omits it.
        self._ple = bool(ple_gguf)
        # Product default (rc255): shared-expert Q8_1 GEMV is OFF.  In the
        # served T1-T5 gate, shared off + forced current block makes the 18K
        # agent tool call pass 2/2 (T2), while shared on fails 0/2; 46q low is
        # 45/46 (the reference's rc228 score) and high 46/46.  The fast arm
        # (`--mmvq-shared` or SCOREH_MMVQ_SHARED=1) restores the Q8_1 shared
        # GEMV: 46q low 46/46, ~12-19% faster, but T2 0/2.  Quality is the
        # product default; the env override keeps served A/B easy.
        if os.environ.get("SCOREH_MMVQ_SHARED", "") == "0":
            mmvq_shared = False
        elif os.environ.get("SCOREH_MMVQ_SHARED", "") == "1":
            mmvq_shared = True
        if backend == "gpu":
            # M4: the device PLE path (host-side hash/gather/conv + device f32
            # projection GEMVs) lives in DeviceForward; spec+PLE stays rejected
            # below (the rollback checkpoint does not snapshot PLE state).
            from .device_forward import DeviceForward
            self.model = DeviceForward(gguf_path, init_mode=init_mode, fast=fast,
                                       lowvram=lowvram, mmvq_trunk=mmvq_trunk,
                                       expert_mmvq=expert_mmvq, gdn_split=gdn_split,
                                       mmvq_shared=mmvq_shared, ple_gguf=ple_gguf,
                                       kv_fmt=kv_fmt, kv_offload=kv_offload,
                                       kv_resident=kv_resident)
            if idx_top_k > 0:
                self.model.cfg.idx_top_k = int(idx_top_k)
            self._kv_offload = bool(kv_offload)
            self._kv_resident = int(kv_resident)
            if self._kv_offload:
                if self._kv_resident < self.model.cfg.idx_top_k:
                    raise ValueError(
                        f"--kv-resident {self._kv_resident} is smaller than "
                        f"idx_top_k={self.model.cfg.idx_top_k}")
                if self._kv_resident % self.model.cfg.idx_compress_ratio:
                    raise ValueError(
                        f"--kv-resident {self._kv_resident} must be a multiple of "
                        f"idx_compress_ratio={self.model.cfg.idx_compress_ratio}")
            tag = "-fast" if fast else ("-lowvram" if lowvram else "")
            self._backend = f"cuda-device{tag}"
        elif backend == "cpu":
            if kv_offload:
                raise ValueError("--kv-offload requires the GPU backend")
            self.model = Qwen4Forward(gguf_path, init_mode=init_mode,
                                      shard2=ple_gguf or None, ple=self._ple)
            self._backend = "cpu-numpy"
            self._kv_offload = False
            self._kv_resident = int(kv_resident)
        else:
            raise ValueError(f"unknown backend {backend!r} (cpu|gpu)")
        # Speculative decoding (MTP draft + batched verify). The GPU path
        # (spec_gpu.gpu_spec_greedy) snapshots/restores the host-side PLE state
        # (n-gram history + conv ring) around each rejected block, so spec+PLE
        # works there; the CPU reference path has no PLE snapshot and stays
        # rejected. Greedy only for now; sampling falls back to baseline.
        self._spec_k = int(spec_k)
        self.mtp = None
        if self._spec_k > 0:
            if self._kv_offload:
                raise ValueError("--kv-offload is not supported with --spec "
                                 "(the speculative verify path is dense-only)")
            if self._ple and backend == "cpu":
                raise ValueError("--spec requires PLE off on the cpu backend "
                                 "(the rollback checkpoint does not snapshot PLE "
                                 "state); use the gpu backend with --ple-gguf, or "
                                 "drop --ple-gguf")
            if backend == "cpu":
                from ..mtp import MtpDraft
                self.mtp = MtpDraft(self.model)
            # gpu backend: the MTP draft methods live on DeviceForward (spec_gpu)
        self._stop = False
        self._eos = self.model.cfg.eos_token_id
        # Chunked prefill (P1): eager-only (forward_chunk); 0 disables it and
        # restores the per-token prefill loop.
        self._prefill_chunk = max(0, int(prefill_chunk))
        self._kv_fmt = kv_fmt      # rc223: the capacity pre-check reads it (rc220-222
        #                            referenced it without it existing -> AttributeError
        #                            was swallowed, so the pre-check never ran)
        # Test hook: force the host Sampler path (token-equivalence gates A/B the
        # device greedy fast paths against the Sampler on the same graph path).
        self._force_sampler = False
        # prompt-prefix KV cache (rc213): list of {ids, len, snap, bytes}
        self._prompt_cache: list[dict] = []
        # Runtime kill switch for the cold-prompt snapshot/checkpoint system.  Kept
        # as an env (not a CLI flag): it is an A/B and recovery control, not a
        # user-facing performance mode; default stays on.
        self._prompt_cache_on = os.environ.get("SCOREH_PROMPT_CACHE", "1") != "0"
        self._pc_debug = os.environ.get("SCOREH_PROMPT_CACHE_DEBUG", "0") == "1"
        self._weights_warm = False      # rc222: a >=8K-token prompt has run (experts resident)
        self._max_ctx = max(0, int(max_ctx))  # 0 = unlimited (model max)
        # Tokens the current model state has consumed (conversation continuation).
        # Empty = cold state; after a successful generate() it holds exactly the
        # prompt ids, so an appended follow-up request can skip the reset and
        # prefill only its delta (see generate()). Invalidated on reset/stop/
        # error/spec — anything that leaves the state ahead of or desynced from
        # a prompt prefix.
        self._conv_ids: list[int] = []
        # rc298: client session boundary. A different LMHX session must never
        # inherit _conv_ids or decode graphs from the previous request, even if
        # the new prompt happens to share a prefix.
        self._client_session: str = ""
        # Auto fast arm (short prompts only): remember which arm built the current
        # conversation state so a growing chat stays on one arm.  Crossing the
        # threshold promotes the conversation to the quality arm with one cold
        # re-prefill instead of mixing arm numerics mid-state.
        self._mmvq_shared_base = bool(mmvq_shared)
        self._auto_fast = (os.environ.get("SCOREH_AUTO_FAST", "1") != "0"
                           and not self._mmvq_shared_base
                           and self._backend == "cuda-device-fast")
        self._conv_fast_arm = False

    # ---- capabilities ----
    def caps(self) -> dict:
        c = self.model.cfg
        return {
            "model": "qwen4-35b-a3b",
            "layers": c.n_layers,
            "hidden": c.hidden,
            "vocab": c.vocab,
            "init_mode": self.model.init_mode,
            "backend": self._backend,
            "ple": self._ple,
            "spec_k": self._spec_k,
            "kv_fmt": self._kv_fmt,
            "kv_offload": self._kv_offload,
            "kv_resident": self._kv_resident if self._kv_offload else 0,
            "kv_gpu_bytes": (self.model.host_kv_state()[0]
                             * self.model.kv_bytes_per_token()
                             if self._kv_offload and hasattr(self.model, "host_kv_state") else 0),
            "repetition_penalty": REPETITION_PENALTY,
        }

    # ---- prompt-prefix KV cache (rc213) -------------------------------------
    # ---- persistent prompt-prefix cache (rc218) -------------------------------
    def _prompt_cache_disk_put(self, ids: list[int], snap: dict) -> None:
        """Write one checkpoint as <dir>/p<len>_<sha1>.pkl (atomic replace)."""
        d = prompt_cache_dir()
        if not d:
            return
        try:
            name = f"p{len(ids)}_{_pc_hash(ids)}.pkl"
            path = os.path.join(d, name)
            tmp = path + ".tmp"
            with open(tmp, "wb") as fh:
                pickle.dump({"ids": list(ids), "snap": snap}, fh,
                            protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            self._prompt_cache_disk_prune(d)
        except Exception:  # noqa: BLE001 -- the disk cache is best effort
            pass

    def _prompt_cache_disk_prune(self, d: str) -> None:
        try:
            files = []
            for f in os.listdir(d):
                if f.startswith("p") and f.endswith(".pkl"):
                    fp = os.path.join(d, f)
                    files.append((os.path.getmtime(fp), fp, os.path.getsize(fp)))
            files.sort()
            total = sum(sz for _, _, sz in files)
            while files and (len(files) > PROMPT_CACHE_DISK_MAX_FILES
                             or total > PROMPT_CACHE_DISK_BYTES):
                _, fp, sz = files.pop(0)
                os.remove(fp)
                total -= sz
        except OSError:
            pass

    def _prompt_cache_disk_get(self, ids: list[int]) -> dict | None:
        """Longest disk checkpoint whose token prefix equals ids[:len]."""
        d = prompt_cache_dir()
        if not d:
            return None
        try:
            cands = []
            for f in os.listdir(d):
                if not (f.startswith("p") and f.endswith(".pkl")):
                    continue
                try:
                    n = int(f[1:].split("_", 1)[0])
                except ValueError:
                    continue
                if PROMPT_CACHE_MIN <= n <= len(ids):
                    cands.append((n, f))
            cands.sort(reverse=True)
            for n, f in cands:
                if f.split("_", 1)[1][:-4] != _pc_hash(ids[:n]):
                    continue
                with open(os.path.join(d, f), "rb") as fh:
                    rec = pickle.load(fh)
                snap = rec.get("snap") or {}
                if (rec.get("ids") == list(ids[:n]) and snap
                        and int(snap.get("snap_schema") or 0) == PROMPT_SNAPSHOT_SCHEMA
                        and int(snap.get("t") or 0) == int(n)):
                    rec["len"] = n
                    rec["bytes"] = int(snap.get("bytes", 0))
                    return rec
        except Exception:  # noqa: BLE001
            return None
        return None

    def _prompt_cache_match(self, ids: list[int]) -> dict | None:
        """Longest stored checkpoint whose token prefix equals ids[:len]."""
        best = None
        for rec in self._prompt_cache:
            n = rec["len"]
            if n <= len(ids) and ids[:n] == rec["ids"]:
                if best is None or n > best["len"]:
                    best = rec
        if best is None:
            rec = self._prompt_cache_disk_get(ids)
            if rec is not None:
                self._prompt_cache.append(rec)
                best = rec
        return best

    def _pc_log(self, text: str) -> None:
        """Opt-in prompt-cache diagnostics -> <cache_dir>/prompt_debug.log.

        Engine child stdout is the line protocol pipe and stderr is DEVNULL, so
        print() here would be swallowed. A file in the cache dir is observable
        without changing server/protocol behavior.
        """
        if not getattr(self, "_pc_debug", False):
            return
        try:
            d = prompt_cache_dir()
            if not d:
                return
            p = os.path.join(d, "prompt_debug.log")
            with open(p, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {text}\n")
        except Exception:  # noqa: BLE001 -- diagnostics must never break inference
            pass

    def _prompt_cache_store(self, prefix_ids: list[int]) -> None:
        """Snapshot now (state at self.model.t) and keep it within the budget."""
        try:
            snap = self.model.snapshot_state()
        except Exception:  # noqa: BLE001 -- cache failure must never fail the request
            return
        nb = int(snap.get("bytes", 0))
        if nb <= 0 or nb > PROMPT_CACHE_BYTES:
            return
        ids = list(prefix_ids)
        self._prompt_cache = [r for r in self._prompt_cache
                              if not (r["len"] == len(ids) and r["ids"] == ids)]
        self._prompt_cache.append({"ids": ids, "len": len(ids), "snap": snap,
                                   "bytes": nb})
        while self._prompt_cache and (
                len(self._prompt_cache) > PROMPT_CACHE_MAX
                or sum(r["bytes"] for r in self._prompt_cache) > PROMPT_CACHE_BYTES):
            self._prompt_cache.pop(0)
        self._prompt_cache_disk_put(ids, snap)

    def reset(self) -> None:
        self.model.reset()
        self._conv_ids = []
        self._conv_fast_arm = False

    # ---- generation ----
    def generate(self, ids: list[int], max_new: int, emit: Callable[[int], None],
                 temperature: float = 0.0, top_k: int = 20, top_p: float = 0.95,
                 seed: int | None = None, min_p: float = 0.0,
                 repetition_penalty: float | None = None,
                 frequency_penalty: float = 0.0,
                 presence_penalty: float = 0.0,
                 session: str | None = None) -> dict:
        """Prefill + decode; emit each token via emit(). Returns DONE stats.

        Conversation continuation: when ``ids`` starts with the tokens the current
        model state already consumed (an agent loop appending to one conversation),
        the reset is skipped and only the DELTA is prefilled. Re-prefilling a long
        agent context on every turn is what made ScoreH time out as a DSH backend
        (2026-12-11: pi-ai 300s stream-idle TIMEOUT x3 on a ~571K-token context).
        Raises ValueError on an empty prompt; the caller turns any exception
        into an ERROR line (never silent).
        """
        if not ids:
            raise ValueError("empty prompt")
        session_reset = False
        if session and session != self._client_session:
            # New client session: drop any prior continuation AND any captured
            # request graph before this prompt is considered. Prompt-prefix
            # snapshots (exact token prefix, validated schema/config) remain
            # reusable; restore_state() performs its own clean reset.
            self._client_session = str(session)
            self._conv_ids = []
            self.reset()
            session_reset = True
        if max_new <= 0:
            raise ValueError("max_new must be > 0")
        if self._max_ctx > 0:
            if len(ids) >= self._max_ctx:
                raise ValueError(
                    f"context limit reached: this request is {len(ids)} tokens but "
                    f"--max-ctx is {self._max_ctx}. Start a new chat, compact the "
                    f"history, or serve with --max-ctx N (0 = unlimited; the KV still "
                    f"has to fit: ~20 KB/token f16, ~10 KB q8_0 past the 19.1GB "
                    f"weights on a 24GB card)")
            max_new = min(max_new, self._max_ctx - len(ids))
        # Resume only for the baseline loop; the spec path manages state itself.
        resume = (self._spec_k == 0 and bool(self._conv_ids)
                  and len(ids) > len(self._conv_ids)
                  and ids[:len(self._conv_ids)] == self._conv_ids)
        # 2026-12-27: pick the shared-expert arm *before* the request's TC /
        # attention policies are derived from it.  Prompts below 3K use the
        # fast arm; 3K+ keep the quality arm.  A conversation that started on
        # the fast arm and grows past 3K is promoted to the quality arm with a
        # cold re-prefill (no mixed-arm KV state).  Fast-arm requests skip the
        # prompt cache entirely: snapshots are arm-specific.
        auto_fast = (self._auto_fast
                     and auto_fast_for_prompt(len(ids), self._mmvq_shared_base,
                                              self._backend))
        if resume and self._auto_fast:
            if self._conv_fast_arm and len(ids) >= AUTO_FAST_MAX_TOKENS:
                resume = False
                self._conv_ids = []
                auto_fast = False
            else:
                auto_fast = self._conv_fast_arm
        new_arm = True if auto_fast else self._mmvq_shared_base
        prev_arm = bool(getattr(self.model, "_mmvq_shared", new_arm))
        if new_arm != prev_arm and hasattr(self.model, "_drop_graphs"):
            # A captured decode graph freezes the kernel launched for the shared
            # expert; replaying a fast-arm graph for a quality-arm request would
            # silently use Q8_1 shared GEMV (and vice versa).  The server
            # serializes generation, so dropping here is safe: the next request
            # re-warms its lazy arm-specific uploads in eager mode and captures
            # its graph on the arm it actually chose.
            self.model._drop_graphs()
            if hasattr(self.model, "_decode_warm"):
                self.model._decode_warm = False
        self.model._mmvq_shared = new_arm
        cache_on = self._prompt_cache_on and not auto_fast
        hit = None
        # rc213: prompt-prefix KV cache -- a COLD request whose first K tokens
        # match a stored prefill checkpoint restores that state and prefills only
        # the suffix (see PROMPT_CACHE_* above). A bad snapshot must never break
        # the request: drop the cache and fall through to a normal cold prefill.
        if not resume and cache_on:
            hit = self._prompt_cache_match(ids)
            if hit is not None:
                try:
                    self.model.restore_state(hit["snap"])
                    self._conv_ids = list(ids[:hit["len"]])
                    resume = True
                except Exception:  # noqa: BLE001
                    self._prompt_cache = []
                    hit = None
        if self._pc_debug:
            self._pc_log(f"prompt n={len(ids)} resume={bool(resume)} "
                         f"hit_len={int(hit['len']) if hit is not None else 0} "
                         f"conv={len(self._conv_ids)} t={int(getattr(self.model, 't', 0))} "
                         f"cache_on={bool(cache_on)} arm_fast={bool(auto_fast)} "
                         f"session_reset={session_reset}")
        delta = ids[len(self._conv_ids):] if resume else ids
        # Prefill-budget guard: an oversized COLD prompt would outlast the client's
        # stream-idle timeout -- fail fast with an actionable error instead of
        # hanging. Appended deltas are small and pass freely. The guard runs
        # BEFORE the reset, so a rejected cold request leaves the resumed state
        # intact (the next appended request still continues).
        # Every Engine backend has a measured/estimated rate; a missing key is a bug, not a
        # reason to silently fall back to another backend's stale number.
        est_s = len(delta) * _PREFILL_MS_PER_TOKEN[self._backend] / 1000.0
        if est_s > _PREFILL_BUDGET_S:
            raise ValueError(
                f"CONTEXT_BUDGET: prefilling {len(delta)} tokens takes ~{est_s:.0f}s "
                f"(budget {_PREFILL_BUDGET_S:.0f}s; the client stream idle timeout "
                "fires earlier). ScoreH has no cross-request KV cache for cold "
                "contexts: shorten the prompt (fewer tools/skills/history) or "
                "use an engine with prompt caching. Appended messages in an "
                "ongoing conversation are unaffected -- only their delta is "
                "prefilled.")
        # rc220 capacity pre-check (GPU, warm engine only: the weights are already
        # uploaded and _kv exists, so free VRAM + the current KV capacity is the
        # real budget). Prompt-only + a small slack -- max_new must NOT be counted
        # (DSH asks for 65536 but usually stops at EOS).
        try:
            kv_now = getattr(self.model, "_kv", None)
            if kv_now and self._backend != "cpu-numpy" and hasattr(self.model, "_kv_row_bytes"):
                from ..cuda import bindings as _b
                _free, _ = _b.vram_info()
                _c = self.model.cfg
                _rb = self.model._kv_row_bytes(_c.n_head_kv * _c.head_dim)
                # Count full-attention layers, not dict entries (an MTP layer is
                # not part of the trunk KV); at the shipped config this is 10.
                _per = sum(1 for r in _c.recurrent if not r) * 2 * _rb
                _cur = max(e[2] for e in kv_now.values())
                if self._kv_offload:
                    _verdict = offload_capacity_verdict(
                        int(_free), int(_per), len(ids) + CAPACITY_SLACK_TOKENS,
                        self._kv_resident, gpu_tokens=_cur,
                        host_free_bytes=host_available_bytes())
                else:
                    _margin = CAPACITY_MARGIN_BYTES + (
                        0 if self._weights_warm else CAPACITY_WEIGHT_HEADROOM_BYTES)
                    _verdict = capacity_verdict(_cur, int(_free), int(_per),
                                                len(ids) + CAPACITY_SLACK_TOKENS,
                                                self._kv_fmt, margin=_margin)
                if _verdict:
                    raise ValueError(_verdict)
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 -- a probe failure must never block a request
            pass

        if not resume:
            self.reset()
        self._stop = False
        # Greedy speculative decoding (MTP draft + batched verify) when enabled;
        # sampling (temperature > 0) falls through to the baseline loop below.
        if self._spec_k > 0 and temperature <= 0:
            if self.mtp is None:      # gpu backend: MTP draft on DeviceForward
                out = self._generate_spec_gpu(ids, max_new, emit)
            else:
                out = self._generate_spec(ids, max_new, emit)
            self._conv_ids = []       # spec state is not resume-tracked
            if isinstance(out, dict):
                out["session_reset"] = session_reset
            return out
        # The decode loop feeds every token it consumes; the last emitted token is not fed until
        # the next step, so the state ends up holding ids + emitted[:-1] (or ids + all emitted when
        # the loop stops on EOS before max_new). Record exactly that: tracking `ids` alone made the
        # next resume re-feed already-consumed tokens, drifting the position t past the KV/QSA
        # capacity over a multi-turn conversation (illegal memory access at the next vram_write).
        emitted: list[int] = []

        def _emit(t: int) -> None:
            emitted.append(t)
            emit(t)

        try:
            result = self._decode_generate(ids, delta, resume, max_new, _emit,
                                           temperature, top_k, top_p, seed,
                                           repetition_penalty, min_p,
                                           frequency_penalty, presence_penalty,
                                           cache_on=cache_on)
        except HostKVError as exc:
            self._conv_ids = []
            raise ValueError(
                "CONTEXT_CAPACITY: the pinned host KV tier could not grow "
                f"({exc}). The model state was reset and the next request starts clean. "
                "Retry with a shorter prompt / new session, use --kv-fmt q8_0 (half the "
                "host KV), or close other memory-heavy apps."
            ) from exc
        except MemoryError as exc:
            self._conv_ids = []       # state is ahead of / desynced from ids
            raise ValueError(
                "CONTEXT_CAPACITY: ran out of VRAM while growing the KV cache mid-request "
                f"({exc}). The model state was reset and the next request starts clean. "
                "Retry with a shorter prompt / new session, or start the server with "
                "--kv-fmt q8_0 (half the KV size: about 2x the tokens, about 2x slower prefill)."
            ) from exc
        except BaseException:
            self._conv_ids = []       # state may be ahead of / desynced from ids
            raise
        if self._pc_debug and isinstance(result, dict):
            self._pc_log(f"done n={len(ids)} resume={bool(resume)} "
                         f"hit_len={int(hit['len']) if hit is not None else 0} "
                         f"prefill_s={result.get('prefill_s')} out={len(emitted)}")
        if len(ids) >= 8192:
            # rc222: the experts this long prompt routed are now resident -> the
            # capacity pre-check may trust free VRAM again.
            self._weights_warm = True
        if result.get("stopped"):
            self._conv_ids = []       # cancelled mid-decode: state ran past ids
        elif len(emitted) < max_new:
            self._conv_ids = ids + emitted   # EOS stop: all emitted tokens were fed
        else:
            self._conv_ids = ids + emitted[:-1]
        self._conv_fast_arm = auto_fast
        result["session_reset"] = session_reset
        return result

    def _decode_generate(self, ids: list[int], delta: list[int], resume: bool,
                         max_new: int, emit: Callable[[int], None],
                         temperature: float, top_k: int, top_p: float,
                         seed: int | None, repetition_penalty: float | None,
                         min_p: float, frequency_penalty: float,
                         presence_penalty: float, cache_on: bool = True) -> dict:
        """Baseline prefill+decode loop (generate()'s body, resume-aware).

        ``delta`` is what this call processes: ``ids`` when cold, the appended tail
        when resuming (the model state already consumed the prefix -- positions,
        KV, GDN state and PLE history continue from it). The sampler still sees
        the FULL ``ids`` (repetition penalty spans the whole conversation).
        """
        rp = REPETITION_PENALTY if repetition_penalty is None else float(repetition_penalty)
        sampler = Sampler(temperature, top_k, top_p, seed, context_ids=ids,
                          repetition_penalty=rp, min_p=min_p,
                          frequency_penalty=frequency_penalty,
                          presence_penalty=presence_penalty)
        # Greedy with neutral penalties is exactly argmax over the logits (the Sampler's
        # temp<=0 branch). Ask the device for the argmax directly: that drops the 1 MB
        # logits D2H and the host float64 conversion + argmax (~0.44 ms measured) per token.
        greedy_fast = (self._backend != "cpu-numpy" and temperature <= 0.0
                       and rp == 1.0 and frequency_penalty == 0.0
                       and presence_penalty == 0.0 and not self._force_sampler)
        m = self.model
        c = m.cfg
        # Greedy with a repetition penalty != 1.0 (the web chat UI sends 1.05) used
        # to fall back to the host Sampler: float64 copy of the 248k logits + a
        # per-token penalty over the seen set + argmax (~0.35 ms/token; 131 vs 138
        # tok/s at the graph peak, worse at long context). The device penalized
        # argmax does it in one kernel (same double arithmetic and tie rules as the
        # Sampler → identical tokens) and marks the chosen token; only valid when
        # there are no other penalties. rc207.
        penalized_fast = (self._backend != "cpu-numpy" and temperature <= 0.0
                          and rp > 1.0 and frequency_penalty == 0.0
                          and presence_penalty == 0.0 and not self._force_sampler
                          and hasattr(m, "_set_seen_for_penalty"))
        if penalized_fast:
            m._set_seen_for_penalty(ids, rp)
        elif getattr(m, "_rep_penalty", 1.0) != 1.0:
            m._set_seen_for_penalty(None, 1.0)
        # CUDA-graph decode (fast GPU, dense context): one graph launch per token
        # replaces ~1500 ctypes calls (~23% faster, measured). forward_graph freezes
        # KV pointers at capture, so warm the lazy uploads with one plain forward()
        # then reset() before the first (capturing call). PLE-on is graph-supported
        # (the post-op is all-device; the per-token host work adds the n-gram emb).
        # Gated on the START position, not on len(ids)+max_new: the old form refused
        # the graph whenever the request merely ASKED for a long answer (the chat UI
        # asks for 1536 tokens), throwing away the measured 1.41x of graphed decode.
        # The KV is preallocated at max_ctx and step_fwd() hands the token to
        # forward() once the position reaches idx_top_k.
        if hasattr(m, "forward_graph") and self._max_ctx > 0:
            # rc210: --max-ctx is now an ADMISSION window (DSH asks for 1M), far
            # larger than the 24GB card can hold as KV. The CUDA-graph (dense
            # window) path only needs a bounded prealloc; the KV past
            # GRAPH_KV_PREALLOC grows on demand on the eager path. With host
            # offload the graph only ever sees the GPU resident ring (W tokens),
            # so its prealloc is W -- not 40960.
            m._graph_cap = min(
                self._max_ctx,
                self._kv_resident if self._kv_offload else GRAPH_KV_PREALLOC)
        graph_ok = (self._backend == "cuda-device-fast"
                    and len(ids) < c.idx_top_k
                    and hasattr(m, "forward_graph"))
        sparse_capable = (self._backend == "cuda-device-fast"
                          and (greedy_fast or penalized_fast)
                          and getattr(m, "_kv_offload", False)
                          and getattr(m, "_kv_f16", False)
                          and hasattr(m, "forward_graph_sparse"))
        pre = delta[:-1]
        # Chunked prefill is ~2-3x cheaper per token than a graph replay (7.7-8.8 ms).
        # The graph used to do the prefill for len(ids) < idx_top_k too, so short
        # prompts and resume turns paid the decode rate. Prefill with chunks when
        # there are enough tokens, then hand the state to the graph for decode.
        # `exact` makes the chunked attention tail per-token so the result is
        # bit-identical to the per-token prefill (the batched online-softmax tail is
        # not: tiny numeric drift flips expert routes at near ties).
        chunked = (self._prefill_chunk > 0 and hasattr(m, "forward_chunk")
                   and len(pre) >= 8)
        if chunked:
            # Quality arm: tiered for all prompt lengths (T3 64K = 2/2, 87.5s).
            # Fast arm: only <= QSA_TIERED_PROMPT_MAX (64K -> old gather, 2/2).
            # SCOREH_QSA_P1_TIERED=1/0 overrides.
            m._qsa_tiered_allowed = tiered_p1_allowed(
                len(ids), bool(getattr(m, "_mmvq_shared", True)),
                os.environ.get("SCOREH_QSA_P1_TIERED"))
        # rc265: long-prompt attention precision (quality arm, >=4K tokens).
        m._attn_q8_skip = attn_q8_skip_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_ATTN_Q8_SKIP"))
        # rc273: long-prompt HC-down bf16 TC (quality arm, >=32K tokens).
        m._hc_down_tc = hc_down_tc_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_HC_DOWN_TC"))
        m._shexp_tf32 = shexp_tf32_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_SHEXP_TF32"))
        m._q6_long_extra = q6_long_extra_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_Q6_LONG_EXTRA"))
        m._gdn_ab_tf32 = gdn_ab_tf32_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_GDN_AB_TF32"))
        m._router_tf32 = router_tf32_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_ROUTER_TF32"))
        m._ple_tf32 = ple_tf32_for_prompt(
            len(ids), bool(getattr(m, "_mmvq_shared", True)),
            os.environ.get("SCOREH_PLE_TF32"))
        if graph_ok:
            if not resume:
                # cold: warm the lazy uploads once (forward() is illegal after the
                # graph is captured), then restart pos counter + state at 0
                if not getattr(m, "_graph_captured", False):
                    if not getattr(m, "_decode_warm", False):
                        # the warm-up step is an eager forward: graph-mode switches
                        # must be off (they would take the captured-step branches)
                        m._graph_mode = False
                        m._dev_pos = False
                        m.forward(ids[0])
                        m.reset()
                    if chunked:
                        # Capture the decode graph now: it freezes the KV base and
                        # preallocates it at max_ctx before the chunked prefill
                        # writes any row; forward_graph() sets the graph-mode
                        # switches and reset() restarts the position counter.
                        m.forward_graph(ids[0])
                m.reset()
            elif not getattr(m, "_graph_captured", False):
                # A resume request that would be the FIRST forward_graph call must
                # stay eager: forward_graph's one-time KV prealloc pops/re-allocs
                # the KV buffers (correct for a cold reset, but it would DROP the
                # conversation KV). Capture happens on the next cold request.
                graph_ok = False
        elif (not resume and sparse_capable
              and not getattr(m, "_decode_warm", False)):
            # A long first request never ran a single-token forward: warm the
            # per-token buffers / head / PLE uploads once (then reset) so the
            # sparse graph can be captured after the prefill without allocating
            # inside the capture region.
            m._graph_mode = False
            m._dev_pos = False
            m.forward(ids[0])
            m.reset()
        initial_graph_ok = graph_ok
        if graph_ok:
            fwd = m.forward_graph
        else:
            fwd = m.forward
        sparse_on = False
        # Eager calls (chunked prefill, or a long context) need two graph-mode-only
        # switches off (both are set once by the graph setup and never cleared):
        #  * _graph_mode -> _attn would reuse the captured graph's per-token rope
        #    buffers (stale angles; verified wrong tokens before this fix);
        #  * _dev_pos -> _attn would append KV through the fixed-cap position
        #    counter (_kv_slot(l, 0), cap = idx_top_k), overflowing past 2048 for
        #    a long prompt instead of growing the buffer (_kv_slot(l, t)).
        # The captured graph itself is replayed separately (no Python _attn), so
        # clearing them for the eager calls is safe; restore afterwards.
        saved_graph_mode = getattr(m, "_graph_mode", False)
        saved_dev_pos = getattr(m, "_dev_pos", False)
        eager_fix = (not graph_ok and (saved_graph_mode or saved_dev_pos))
        if chunked or eager_fix:
            m._graph_mode = False
            m._dev_pos = False
        try:
            t0 = time.time()
            # Rows written while a CUDA graph was replayed only exist in the GPU
            # ring. Before any eager prefill/decode uses the host mirror, backfill
            # the rows the Python side could not see.
            if (self._kv_offload and m.t > 0
                    and hasattr(m, "_kv_host_sync")):
                m._kv_host_sync(m.t)
            # prefill: everything but the last token this call must process.
            if chunked:
                # rc213: the checkpoints worth keeping sit just below the prompt end
                # (a later prompt that shares the head diverges somewhere after it);
                # snapshotting every 1024-token boundary would copy ~100-300 MB each
                # time (measured ~3 s per snapshot -> tens of seconds per cold prefill).
                ckpts: set[int] = set()
                if not resume and cache_on:
                    lb = (len(pre) // PROMPT_CACHE_EVERY) * PROMPT_CACHE_EVERY
                    bpt = (m.kv_bytes_per_token()
                           if hasattr(m, "kv_bytes_per_token") else 0)
                    for j in range(PROMPT_CACHE_KEEP):
                        v = lb - j * PROMPT_CACHE_EVERY
                        # Do not snapshot state that cannot fit the cache budget:
                        # for a 60K+ prompt that is a multi-GB copy per boundary.
                        if v >= PROMPT_CACHE_MIN and (not bpt or v * bpt <= PROMPT_CACHE_BYTES):
                            ckpts.add(v)
                for s in range(0, len(pre), self._prefill_chunk):
                    if self._stop:
                        return {"stopped": True, "tokens": 0}
                    # exact only for tiny graph-kept prompts (<= SHORT_EXACT_MAX
                    # prefill tokens): the per-token attention tail is bit-exact
                    # but ~500-600 tok/s. Longer short prompts use batched prompt
                    # attention like every long context; the decode graph still
                    # gets the final prompt token via `delta[-1]` below.
                    # Prefill-only: the loop never uses intermediate logits, and
                    # the first decode step gets them from `delta[-1]` below, so
                    # skip the HC output mixer + lm head + logits D2H per chunk.
                    m.forward_chunk(pre[s:s + self._prefill_chunk],
                                    exact=short_prefill_exact(graph_ok, len(pre)),
                                    head=False)
                    if m.t in ckpts:
                        self._prompt_cache_store(ids[:m.t])
            else:
                for tid in pre:
                    if self._stop:
                        return {"stopped": True, "tokens": 0}
                    fwd(tid)
            if chunked and graph_ok:
                # hand the position the eager prefill reached to the graph's
                # device counter, then resume graphed decoding
                m._graph_mode = True
                m._dev_pos = True
                m._pos_ptr(m.t)
            prefill_s = time.time() - t0
            produced = 0
            cur = delta[-1]
            decode_t0 = time.time()
            def step_fwd(tid: int):
                """Replay the graph for this token, switching kind only at boundaries.

                The dense graph caps its attention scores array at idx_top_k and
                freezes the KV base at capture, so it must not be replayed past that
                boundary.  Past it, a greedy request hands the step to the sparse
                graph (captured at the first step beyond the window); requests the
                sparse graph does not cover (sampling, host KV tier, q8_0/f32 KV)
                fall back to eager as before.
                """
                nonlocal fwd, graph_ok, sparse_on
                if graph_ok and m.t >= c.idx_top_k:
                    graph_ok = False
                    if (sparse_capable and hasattr(m, "sparse_graph_eligible")
                            and m.sparse_graph_eligible()):
                        sparse_on = True
                        fwd = m.forward_graph_sparse
                        m._graph_mode = True
                        m._dev_pos = True
                    else:
                        if self._kv_offload and hasattr(m, "_kv_host_sync"):
                            m._kv_host_sync(m.t)
                        m._graph_mode = False
                        m._dev_pos = False
                        fwd = m.forward
                elif (sparse_on and hasattr(m, "sparse_graph_eligible")
                      and not m.sparse_graph_eligible()):
                    # T left the sparse graph's range (GPU ring / top-k cap):
                    # backfill the host KV mirror and continue eagerly.
                    if self._kv_offload and hasattr(m, "_kv_host_sync"):
                        m._kv_host_sync(m.t)
                    m._graph_mode = False
                    m._dev_pos = False
                    sparse_on = False
                    fwd = m.forward
                elif (not graph_ok and not sparse_on and sparse_capable
                      and hasattr(m, "sparse_graph_eligible")
                      and m.sparse_graph_eligible()):
                    sparse_on = True
                    fwd = m.forward_graph_sparse
                    m._graph_mode = True
                    m._dev_pos = True
                if greedy_fast or penalized_fast:
                    return fwd(tid, argmax_only=True)
                return fwd(tid)

            while produced < max_new:
                if self._stop:
                    return {"stopped": True, "tokens": produced}
                logits = step_fwd(cur)
                nt = int(logits) if (greedy_fast or penalized_fast) else sampler(logits)
                if nt == self._eos:
                    break  # eos stop: not emitted, finish_reason=stop upstream
                emit(nt)
                sampler.note(nt)
                produced += 1
                cur = nt
            decode_s = time.time() - decode_t0
            if produced == 0:
                raise RuntimeError("generated zero tokens")  # P0.3: empty is an error
            return {
                "stopped": False,
                "tokens": produced,
                "prefill_s": round(prefill_s, 3),
                "decode_s": round(decode_s, 3),
                "tok_s": round(produced / decode_s, 2) if decode_s > 0 else None,
            }
        finally:
            if penalized_fast:
                m._set_seen_for_penalty(None, 1.0)
            if not initial_graph_ok:
                m._graph_mode = saved_graph_mode
                m._dev_pos = saved_dev_pos

    def _generate_spec(self, ids: list[int], max_new: int, emit: Callable[[int], None]) -> dict:
        """Greedy speculative path: MTP draft + batched trunk verify (scoreh.spec).

        Emits incrementally and stops at EOS / cancellation like the baseline
        loop. Speculation does not separate prefill from decode, so prefill_s is
        the time-to-first-token and tok_s is the honest end-to-end throughput.
        """
        from ..spec import spec_greedy
        produced = 0
        first_s = [0.0]
        t0 = time.time()

        def _emit(tok: int) -> None:
            nonlocal produced
            if produced == 0:
                first_s[0] = time.time() - t0
            emit(tok)
            produced += 1

        spec_greedy(self.model, self.mtp, ids, max_new, k=self._spec_k,
                    emit=_emit, eos_id=self._eos, stop_check=lambda: self._stop)
        total_s = time.time() - t0
        if self._stop:
            return {"stopped": True, "tokens": produced}
        if produced == 0:
            raise RuntimeError("generated zero tokens")  # P0.3: empty is an error
        return {
            "stopped": False,
            "tokens": produced,
            "prefill_s": round(first_s[0], 3),
            "decode_s": round(max(0.0, total_s - first_s[0]), 3),
            "tok_s": round(produced / total_s, 2) if total_s > 0 else None,
        }

    def _generate_spec_gpu(self, ids: list[int], max_new: int, emit: Callable[[int], None]) -> dict:
        """GPU greedy speculative path: DeviceForward MTP draft + forward_multi verify."""
        from ..spec_gpu import gpu_spec_greedy
        produced = 0
        first_s = [0.0]
        t0 = time.time()

        def _emit(tok: int) -> None:
            nonlocal produced
            if produced == 0:
                first_s[0] = time.time() - t0
            emit(tok)
            produced += 1

        gpu_spec_greedy(self.model, ids, max_new, k=self._spec_k,
                        emit=_emit, eos_id=self._eos, stop_check=lambda: self._stop)
        total_s = time.time() - t0
        if self._stop:
            return {"stopped": True, "tokens": produced}
        if produced == 0:
            raise RuntimeError("generated zero tokens")  # P0.3: empty is an error
        return {
            "stopped": False,
            "tokens": produced,
            "prefill_s": round(first_s[0], 3),
            "decode_s": round(max(0.0, total_s - first_s[0]), 3),
            "tok_s": round(produced / total_s, 2) if total_s > 0 else None,
        }

    # ---- service loop ----
    def serve(self, inp: Iterable[str], out) -> None:
        """Command loop. GEN runs on a worker thread so STOP/SHUTDOWN/PING are
        read DURING generation — the old inline loop left STOP stuck in the pipe
        until GEN finished, so cancelling a generation did nothing until it ended.
        """
        out.write(protocol.ready(self.caps()) + "\n")
        out.flush()
        self._out = out
        self._out_lock = threading.Lock()
        worker = None
        while True:
            line = inp.readline()      # readline (not iteration): prompt per-line delivery
            if not line:
                break                  # stdin closed -> exit
            kind, payload = protocol.parse(line)
            try:
                if kind == "GEN":
                    if worker is not None:
                        worker.join()  # server serializes GENs; safety join
                    worker = threading.Thread(target=self._run_gen,
                                              args=(payload,), daemon=True)
                    worker.start()
                elif kind == "STOP":
                    self._stop = True  # generate() checks it between tokens
                elif kind == "PING":
                    self._write_out("PONG")
                elif kind == "SHUTDOWN":
                    self._stop = True  # abort an in-flight GEN promptly
                    if worker is not None:
                        worker.join(timeout=10)
                    break
                else:
                    self._write_out(protocol.error(f"unknown command {kind!r}"))
            except Exception as exc:  # noqa: BLE001 — P0.3: never silent
                self._write_out(protocol.error(f"{type(exc).__name__}: {exc}"))

    def _write_out(self, line: str) -> None:
        with self._out_lock:
            self._out.write(line if line.endswith("\n") else line + "\n")
            self._out.flush()

    def _run_gen(self, payload: dict) -> None:
        try:
            ids = [int(x) for x in payload.get("ids", [])]
            stats = self.generate(
                ids,
                int(payload.get("max_new", 64)),
                lambda t: self._write_out(protocol.tok(t)),
                temperature=float(payload.get("temperature", 0.0)),
                top_k=int(payload.get("top_k", 20)),
                top_p=float(payload.get("top_p", 0.95)),
                seed=payload.get("seed"),
                min_p=float(payload.get("min_p", 0.0)),
                repetition_penalty=payload.get("repetition_penalty"),
                frequency_penalty=float(payload.get("frequency_penalty", 0.0)),
                presence_penalty=float(payload.get("presence_penalty", 0.0)),
                session=payload.get("session"),
            )
            self._write_out(protocol.done(stats))
        except Exception as exc:  # noqa: BLE001 — P0.3: never silent
            self._write_out(protocol.error(f"{type(exc).__name__}: {exc}"))


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scoreh.engine")
    ap.add_argument("--gguf", required=True, help="model GGUF (trunk40 or shard1)")
    ap.add_argument("--init-mode", default="all", choices=("all", "s0"))
    ap.add_argument("--backend", default="cpu", choices=("cpu", "gpu"),
                    help="cpu-numpy reference or native CUDA device forward")
    ap.add_argument("--fast", action="store_true",
                    help="gpu dedicated-GPU speed path (BF16 trunk + all-expert "
                         "residency, ~22GB; requires other GPU engines stopped)")
    ap.add_argument("--lowvram", action="store_true",
                    help="gpu low-VRAM path (BF16 trunk + streamed experts, "
                         "~5.5GB; fits beside another engine)")
    ap.add_argument("--max-ctx", type=int, default=0,
                    help="max total sequence length (prompt+generated); 0 = unlimited")
    ap.add_argument("--ple-gguf", default="",
                    help="PLE/Engram n-gram table shard2 (enables PLE; cpu + gpu backend)")
    ap.add_argument("--spec", type=int, default=0,
                    help="MTP speculative-decoding draft length k (cpu backend, "
                         "greedy; 0 = off)")
    ap.add_argument("--mmvq", action="store_true",
                    help="gpu backend: read the trunk's big weights as raw quant blocks "
                         "(Q8_1 activations); shared-expert mmvq is the opt-in "
                         "--mmvq-shared fast arm, off by default for quality.  "
                         "Legacy note: read the trunk's big weights AND the shared "
                         "expert as raw quant blocks (Q8_1 activations x raw blocks) "
                         "— 1.30x decode at the cost of the q8 activation precision "
                         "class (bf16 stays the precise default)")
    ap.add_argument("--mmvq-shared", action="store_true",
                    help="fast arm (opt-in): also run the shared-expert gate/up GEMV "
                         "through Q8_1 mmvq. ~12-19%% faster and 46q low 46/46, but the "
                         "18K agent tool call T2 fails 0/2; default is the quality arm "
                         "(BF16 shared expert; T2 2/2, 46q low 45/46)")
    ap.add_argument("--expert-mmvq", action="store_true",
                    help="gpu backend: IQ4_XS MoE experts use the reference-faithful "
                         "block-level quantized dot (Q8_1 activations x raw IQ4_XS) "
                         "instead of the dequant path (measured slower + drift: off)")
    ap.add_argument("--no-gdn-split", action="store_true",
                    help="gpu backend: use the one-block-per-head GDN step kernel "
                         "instead of the occupancy-split default (+10%% decode)")
    ap.add_argument("--idx-top-k", type=int, default=0,
                    help="QSA block budget override; 0 = the GGUF's trained value "
                         "(2048). Larger = more blocks attend = stronger long-context "
                         "retrieval, at more time and VRAM")
    ap.add_argument("--kv-fmt", default="f16", choices=("f32", "f16", "q8_0"),
                    help="KV cache storage: f16 (default; half the KV footprint, so it "
                         "frees ~half the context memory at a small precision cost); "
                         "f32 (the original layout); q8_0 (smallest, lossy)")
    ap.add_argument("--kv-offload", action="store_true",
                    help="P1b host KV tiering: keep the most recent --kv-resident "
                         "tokens on the GPU and mirror every KV row in pinned host "
                         "RAM; QSA gathers selected cold blocks over PCIe. f16/q8_0 "
                         "only; lifts the ~40K VRAM ceiling toward 150K+. Alias "
                         "for --kv-streaming on")
    ap.add_argument("--kv-streaming", choices=("off", "on", "auto"), default=None,
                    help="P1b KV tiering policy: off (default), on, or auto "
                         "(enable at >=64K admission window when host RAM has "
                         ">=4 GiB free). --kv-offload is the legacy alias for on")
    ap.add_argument("--kv-resident", type=int, default=KV_OFFLOAD_RESIDENT,
                    help="GPU KV ring size for --kv-offload (tokens; default "
                         f"{KV_OFFLOAD_RESIDENT}; must be >= idx_top_k and a "
                         "multiple of the QSA compression ratio)")
    ap.add_argument("--prefill-chunk", type=int, default=1024,
                    help="gpu backend eager prefill: process tokens in chunks of N "
                         "with the batched HC-read chain (P1 chunked prefill); "
                     "default 1024 (prompt-GEMM prefill); 0 = per-token prefill")
    args = ap.parse_args(argv)
    if args.kv_offload and args.kv_streaming is not None:
        ap.error("--kv-offload and --kv-streaming are mutually exclusive "
                 "(--kv-offload is the alias for --kv-streaming on)")
    streaming_mode = args.kv_streaming if args.kv_streaming is not None else (
        "on" if args.kv_offload else "off")
    kv_offload, stream_reason = kv_streaming_policy(
        streaming_mode, max_ctx=args.max_ctx, backend=args.backend,
        spec_k=args.spec, host_free_bytes=host_available_bytes())
    if streaming_mode == "auto":
        print(f"ScoreH kv-streaming: {stream_reason}", flush=True)
    eng = Engine(args.gguf, init_mode=args.init_mode, backend=args.backend,
                 fast=args.fast, lowvram=args.lowvram, max_ctx=args.max_ctx,
                 ple_gguf=args.ple_gguf, spec_k=args.spec, mmvq_trunk=args.mmvq,
                 expert_mmvq=args.expert_mmvq, gdn_split=not args.no_gdn_split,
                 mmvq_shared=args.mmvq_shared, prefill_chunk=args.prefill_chunk,
                 kv_fmt=args.kv_fmt, idx_top_k=args.idx_top_k,
                 kv_offload=kv_offload, kv_resident=args.kv_resident)
    eng.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
