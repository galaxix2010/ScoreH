"""Device-resident async forward — the M5a speed path.

All weights and state live in VRAM; kernels launch async on the default stream
with zero per-call host traffic. Sync happens only where the host genuinely
needs values: the router top-k indices (to pick expert weight slots) and the
final logits (sampling).

VRAM budget (ONE GPU shared with the reference engine on the dev box):
- trunk weights upload lazily per name, budget-guarded (cudaMemGetInfo);
- experts upload lazily per (layer, which, expert), budget-guarded — a
  short generation touches a bounded expert subset (~1.6 GB for 3 tokens);
  exhaustion raises MemoryError with actionable guidance (M5b adds the
  hot-cache-with-streaming fallback);
- close() frees everything and trims the pool (shared-GPU hygiene).

Mirrors gpu_forward.GpuForward op-for-op (validated per-layer 7.4e-7 vs the
CPU reference); this module trades the host-pointer convenience for speed.
"""
from __future__ import annotations

import os

import numpy as np

from ..cuda import bindings, pgemm
from ..gguf import GGUFFile
from ..model_ref import Config
from ..ple import PleLayer, PleTable
from ..weights import Weights

# QSA block capacity: the in-block top-k sort supports this many completed blocks
# (a 24k context is 6144 of them), and the captured sparse decode graph preallocates
# the block-K / score / block-start RoPE tables to it so capture never allocates.
# It also bounds the sparse graph's replay range: T <= QSA_BLOCK_CAP * cr = 32768.
QSA_BLOCK_CAP = 8192

# Prompt-prefix snapshot format (rc297): bump when any persisted state field's
# meaning/layout changes. Old pkls must be rejected, not restored silently.
PROMPT_SNAPSHOT_SCHEMA = 2


def prompt_snapshot_compatible(snap, *, kv_fmt: str, idx_top_k: int,
                               kv_offload: bool, kv_resident: int,
                               qsa_dense_pool: bool) -> bool:
    """Pure schema/config gate for restoring a persisted prompt snapshot.

    Old pkls (schema 1, missing fields) or snapshots built under another
    kv/offload/QSA-dense config must be rejected and re-prefilled cold instead
    of silently restoring a state whose buffers do not match this engine.
    """
    if not isinstance(snap, dict):
        return False
    try:
        return (
            int(snap.get("snap_schema") or 0) == PROMPT_SNAPSHOT_SCHEMA
            and str(snap.get("kv_fmt") or "") == str(kv_fmt)
            and int(snap.get("cfg_idx_top_k") or -1) == int(idx_top_k)
            and bool(snap.get("cfg_kv_offload")) == bool(kv_offload)
            and int(snap.get("cfg_kv_resident") or 0) == int(kv_resident)
            and str(snap.get("cfg_idx_raw_layout") or "") == "cr+C"
            and bool(snap.get("qsa_dense_pool", False)) == bool(qsa_dense_pool)
        )
    except (TypeError, ValueError):
        return False
# In-block top-k sort capacity in blocks (64 KB shared memory): the sort CHUNK
# size, not the eligibility cap.  Contexts longer than this many blocks use the
# batched chunk-wise merge (`scoreh_qsa_topk_batch_long_dev`).
QSA_TOPK_CAP = 8192
# Largest completed-block count the batched long top-k accepts (32768 blocks =
# 128K tokens at cr=4); past it the per-token path (arbitrary n) stays.
QSA_BATCH_MAX_BLOCKS = 32768
# Caps for the long path's buffers: score rows [C][n_max] and the wrapper's
# candidate union [C][ceil(n_max/8192)*kmax].  Past either limit the per-token
# path is used (it needs none of these).
QSA_BATCH_MAX_SCORE_SLOTS = 1 << 25
QSA_BATCH_MAX_CAND = 1 << 23
# The tiered P1 path is a big speed win (+34% at 36K, 3.65x at 64K) but its
# online-softmax reduction order differs from the old per-token gather path
# and can flip a near-threshold retrieval answer: T3 (64K) trial 2 went from
# PASS to FAIL in the rc252 T1-T5 run.  Keep it for sustained multi-turn
# prompts up to this size (T4 turns reach 40K and stay 4/4, cache speedup
# 4.83x); longer prompts (T3 64K) keep the old path until the numeric margin
# is understood.  SCOREH_QSA_P1_TIERED=1 forces it on for experiments.
QSA_TIERED_PROMPT_MAX = 48000
# Host-mirror eviction catch-up granularity: every N tokens the rows about to
# leave the GPU ring are copied to host in one batch. Copying on every token
# instead cost ~4.5 ms/token in extra PCIe round-trips (20 tiny mapped writes);
# batching amortises both latency and the per-batch sync.
KV_HOST_CATCHUP_ROWS = 256


class HostKVError(MemoryError):
    """The pinned host KV tier could not be allocated or mapped."""


def qsa_batch_eligible(cfg, C: int, t0: int, exact: bool, force_dense: bool) -> bool:
    """Whether `_attn_chunk` can take the P0 batch-top-k fast path for this chunk.

    The whole chunk must be past the dense window (t0 >= idx_top_k), hold at
    least 64 tokens to amortise the chunk score/selection buffers, and fit the
    batched top-k: up to QSA_TOPK_CAP blocks the single-sort kernel runs; past
    it the chunk-wise merge handles up to QSA_BATCH_MAX_BLOCKS blocks.  The
    long path additionally needs its chunk score buffer and candidate union to
    fit (QSA_BATCH_MAX_SCORE_SLOTS / QSA_BATCH_MAX_CAND) and its merge to make
    progress for this kmax.  Anything else keeps the per-token path.
    """
    cr = cfg.idx_compress_ratio
    if exact or force_dense or cr <= 0 or C < 64 or t0 < cfg.idx_top_k:
        return False
    kmax = cfg.idx_top_k // cr
    if kmax <= 0:
        return False
    n_max = (t0 + C) // cr
    if n_max <= QSA_TOPK_CAP:
        return True
    if n_max > QSA_BATCH_MAX_BLOCKS or C * n_max > QSA_BATCH_MAX_SCORE_SLOTS:
        return False
    return qsa_long_merge_ok(n_max, kmax, C)


def qsa_long_merge_ok(n_max: int, kmax: int, nq: int) -> bool:
    """Whether the long batch top-k's chunk merge converges and fits scratch.

    Round 0 takes the top-kmax of each 8192-block chunk (cap = nch*kmax
    candidates per query); each further round takes the top-kmax of every
    8192-candidate slice (cap -> ceil(cap/8192)*kmax) until one sort holds the
    union.  kmax values that do not shrink the union (e.g. kmax >= 8192) and
    scratch beyond QSA_BATCH_MAX_CAND are rejected so the caller keeps the
    per-token path instead of looping.
    """
    cap = ((n_max + QSA_TOPK_CAP - 1) // QSA_TOPK_CAP) * kmax
    if nq * cap > QSA_BATCH_MAX_CAND:
        return False
    while cap > QSA_TOPK_CAP:
        nxt = ((cap + QSA_TOPK_CAP - 1) // QSA_TOPK_CAP) * kmax
        if nxt >= cap:
            return False
        cap = nxt
    return True


def qsa_index_batch_eligible(cfg, C: int, t0: int, exact: bool, force_dense: bool,
                             f16_kv: bool) -> bool:
    """Whether the full-sparse chunk can run the batched QSA indexer.

    Builds on the P0 rule (including its long-context range) and keeps the old
    per-token indexer wherever the batch path was not verified: non-f16 KV (the
    scope here; q8/f32 keep the old loop), idx_head_dim > 128 (the NC norm/RoPE
    kernel's 128-thread block reduction is identical to the 256-thread per-row
    kernel only while every column fits in the first four warps), and cr > C
    (the window save reads the chunk's last cr raw rows).  The batch score and
    pool kernels themselves have no block-count cap, so the long range is the
    same one qsa_batch_eligible admits.  Boundary/small chunks, exact mode and
    force_dense are already excluded by qsa_batch_eligible.
    """
    c = cfg
    return (f16_kv and qsa_batch_eligible(cfg, C, t0, exact, force_dense)
            and c.idx_head_dim <= 128 and c.idx_compress_ratio <= C)


def qsa_prompt_eligible(cfg, C: int, t0: int, exact: bool, force_dense: bool,
                        f16_kv: bool, offload: bool, resident: int) -> bool:
    """Whether `_attn_chunk` can run the P1 sparse prompt attention for this chunk.

    Builds on the P0 batch path and adds the P1 kernel's shape/placement
    constraints: f16 KV (rows are read as half), one 256-thread block covering
    the GQA group (at most 8 query heads per KV head, hd <= 256, hd % 8 == 0),
    and -- when host offload is on -- a chunk no longer than the ring: a chunk
    that fits (t0 + C <= resident) uses the all-GPU kernel; a longer position
    uses the tiered kernel, which reads rows below t0+C-resident from the host
    mirror and the rest from the GPU ring. C > resident would make a batch
    store overwrite rows its own early queries read, so it keeps the per-token
    path. Without offload the KV is linear, so there is no ring bound.
    """
    if not f16_kv or not qsa_batch_eligible(cfg, C, t0, exact, force_dense):
        return False
    if cfg.n_head % cfg.n_head_kv or cfg.n_head // cfg.n_head_kv > 8:
        return False
    hd = cfg.head_dim
    if hd <= 0 or hd > 256 or (hd & 7):
        return False
    if offload and C > resident:
        return False
    return True


def qsa_store_segments(t0: int, C: int, offload: bool,
                       resident: int) -> list[tuple[int, int, int]]:
    """Split a chunk's f16 KV store into (slot offset, source row, rows) runs.

    Non-offload KV is linear, so one run starts at row t0. With host offload the
    KV is a ring of `resident` rows: the chunk writes slots from t0's slot and
    wraps at `resident`. Eligibility requires C <= resident, so at most two
    runs suffice (the second starts at slot 0 from the matching source row).
    """
    if not offload:
        return [(t0, 0, C)]
    slot0 = t0 if t0 < resident else t0 % resident
    first = min(C, resident - slot0)
    segs = [(slot0, 0, first)]
    if first < C:
        segs.append((0, first, C - first))
    return segs


def parse_q6_hc_layers(spec: str, n_layers: int) -> tuple[frozenset, frozenset]:
    """Parse SCOREH_PGEMM_Q6_LAYERS into (attn_layers, ffn_layers).

    Comma-separated clauses ``layers[@attn|@ffn]``; ``layers`` is one layer
    index, an inclusive ``lo-hi`` range, or ``even``/``odd``. A clause without
    ``@kind`` enables both HC-up tensors of those layers. Malformed input
    raises ValueError so a typo can never silently drop the subset.
    """
    attn: set[int] = set()
    ffn: set[int] = set()
    for raw in spec.split(","):
        clause = raw.strip().lower()
        if not clause:
            continue
        kind = ""
        if "@" in clause:
            clause, kind = clause.split("@", 1)
            if kind not in ("attn", "ffn"):
                raise ValueError(f"SCOREH_PGEMM_Q6_LAYERS: bad tensor kind "
                                 f"'@{kind}' in {raw!r} (use attn or ffn)")
        c = clause.strip()
        if c in ("even", "odd"):
            lo, hi, step = (0 if c == "even" else 1), n_layers - 1, 2
        else:
            try:
                if "-" in c:
                    a, b = c.split("-", 1)
                    lo, hi = int(a), int(b)
                else:
                    lo = hi = int(c)
            except ValueError:
                raise ValueError(
                    f"SCOREH_PGEMM_Q6_LAYERS: bad layer spec {raw!r}") from None
            step = 1
        if lo < 0 or hi >= n_layers or lo > hi:
            raise ValueError(f"SCOREH_PGEMM_Q6_LAYERS: range {lo}-{hi} is outside "
                             f"0..{n_layers - 1}")
        for l in range(lo, hi + 1, step):
            if kind != "ffn":
                attn.add(l)
            if kind != "attn":
                ffn.add(l)
    return frozenset(attn), frozenset(ffn)


def resolve_pgemm_switches(available: bool, n_layers: int,
                           env: dict | None = None) -> dict:
    """Resolve the prompt-GEMM switches; defaults are on when the DLL is usable.

    The prompt GEMMs are the production prefill path as of the default switch:
    Q8_0 dense projections, Q5_K dense projections, grouped MoE and the Q6_K
    HC-up read, at chunk 512 / GPU KV ring 32768.  They are a different numeric
    baseline from the scalar NC path (int8 tensor-core activations), so:
      * ``SCOREH_PGEMM=0`` is the master off switch for every prompt GEMM,
        including the grouped MoE (it restores the old scalar route);
      * ``SCOREH_PGEMM_Q8/Q6/Q5/MOE=0`` turns one path off on its own.
    With the Q6 switch on and ``SCOREH_PGEMM_Q6_LAYERS`` unset, only the last
    half of the layers (20-39 for the 40-layer model) route the HC-up tensors
    through pgemm: the full table measured 44/46 on the low thinking setting,
    the last half kept 46/46 + 46/46.  An explicit layer spec is parsed as-is
    (and rejects typos); a missing DLL turns everything off.
    """
    e = os.environ if env is None else env
    use = bool(available) and e.get("SCOREH_PGEMM", "1") != "0"
    q6 = use and e.get("SCOREH_PGEMM_Q6", "1") != "0"
    spec = str(e.get("SCOREH_PGEMM_Q6_LAYERS", "")).strip()
    if spec:
        q6_layers = parse_q6_hc_layers(spec, n_layers) if use else None
    elif q6:
        layers = frozenset(range(n_layers // 2, n_layers))
        q6_layers = (layers, layers)
    else:
        q6_layers = None
    return {
        "use_pgemm": use,
        "use_q8": use and e.get("SCOREH_PGEMM_Q8", "1") != "0",
        "use_q6": q6,
        "use_q5": use and e.get("SCOREH_PGEMM_Q5", "1") != "0",
        "use_moe": use and e.get("SCOREH_PGEMM_MOE", "1") != "0",
        "q6_layers": q6_layers,
    }


class DeviceForward:
    MARGIN = 256 * 1024 * 1024
    # Number of distinct chunk-length scratch sets kept alive (see `_chunk_enter`).
    # 2 = the full-chunk set (e.g. C=512, reused by every prompt's full chunks)
    # + the latest prompt's partial-chunk set; older partial sizes are freed.
    CHUNK_KEEP = 2

    def __init__(self, gguf_path: str, init_mode: str = "all", fast: bool = False,
                 lowvram: bool = False, mmvq_trunk: bool = False, expert_mmvq: bool = False,
                 gdn_split: bool = True, mmvq_shared: bool = False,
                 hc_raw_up: bool = True, ple_gguf: str = "", kv_fmt: str = "f32",
                 tc: bool = False, kv_offload: bool = False,
                 kv_resident: int = 32768):
        # kv_fmt: "f32" (ScoreH's original) or "f16" (half the KV footprint;
        # the reference engine's default is F16 -- engine/.../kv_cache.cpp kv_cache_format_default).
        if kv_fmt not in ("f32", "f16", "q8_0"):
            raise ValueError(f"kv_fmt must be f32, f16 or q8_0, got {kv_fmt!r}")
        self._tc = bool(tc)   # tensor-core GEMM for the chunk's trunk matvecs
        # Prompt-GEMM switches: on by default when scoreh_pgemm.dll is usable,
        # with SCOREH_PGEMM=0 (all) / SCOREH_PGEMM_*=0 (one path) as the escape
        # hatch; see resolve_pgemm_switches.
        # QSA P1 (sparse prompt attention straight from the f16 KV ring): on for
        # eligible chunks; SCOREH_QSA_P1=0 keeps the old gather+masked route for
        # A/B and as a fallback.
        self._qsa_p1 = os.environ.get("SCOREH_QSA_P1", "1") != "0"
        # Whether this request may use the tiered P1 path past the GPU ring.
        # Engine.generate sets it per request from the total prompt length; a
        # direct forward_chunk (tests) defaults to on.
        self._qsa_tiered_allowed = (
            os.environ.get("SCOREH_QSA_P1_TIERED", "auto") != "0")
        # Batched QSA indexer for full-sparse f16 chunks: norm/RoPE + raw store +
        # pool + score in one launch each per layer instead of ~3.25 per token.
        # Same per-element arithmetic and reduction order as `_qsa_index_step`, so
        # the scores/selection/state are bit-identical; SCOREH_QSA_IDX_BATCH=0
        # keeps the per-token loop for A/B and as a fallback.
        self._qsa_idx_batch = os.environ.get("SCOREH_QSA_IDX_BATCH", "1") != "0"
        # Dense-window QSA block keys: the dense path (T <= idx_top_k) used to
        # skip the indexer, so blocks 0..idx_top_k/cr-1 stayed zero and a sparse
        # top-k could only pick blocks from the sparse region. With this on the
        # dense tokens also store their raw idx_k and pool every completed block
        # with the sparse path's kernels/math, so all blocks are eligible.
        # SCOREH_QSA_DENSE_POOL=0 keeps the old selection for A/B.
        self._qsa_dense_pool = os.environ.get("SCOREH_QSA_DENSE_POOL", "1") != "0"
        # rc272: stage the old (host-mirror) KV rows of a tiered prompt-attention
        # chunk into a contiguous GPU buffer once per layer/chunk, so P1 reads
        # all rows from GPU instead of mapping the host mirror randomly (T3 64K
        # profile: tiered P1 was 28.9s of 88s prefill).  Same row order and
        # arithmetic; only the source pointer changes -> bit-identical output.
        self._qsa_stage = os.environ.get("SCOREH_QSA_STAGE", "1") != "0"
        # rc273 ablation: HC-down bf16 TC GEMM (fused scale+SiLU) instead of the
        # 2-row-per-block scalar NC GEMV (T3 64K profile: 10.4s). Off by default
        # until its quality/A-B gate passes; SCOREH_HC_DOWN_TC=1 enables.
        self._hc_down_tc = os.environ.get("SCOREH_HC_DOWN_TC", "0") == "1"
        # rc274 ablation: shared-expert gate/up/down via tf32 tensor cores over
        # the f32 weights (no extra copy; 10-bit mantissa, f32 accumulate).
        # Off by default until the T1-T5/46q/retrieval A/B passes.
        self._shexp_tf32 = os.environ.get("SCOREH_SHEXP_TF32", "0") == "1"
        # rc276 ablation: tf32 TC for the f32 GDN alpha/beta projections and
        # the MoE router logits (both currently f32 block-NC; ~7.3s on T3).
        self._gdn_ab_tf32 = os.environ.get("SCOREH_GDN_AB_TF32", "0") == "1"
        self._router_tf32 = os.environ.get("SCOREH_ROUTER_TF32", "0") == "1"
        # rc277 ablation: PLE key/value f32 GEMVs via tf32 TC (no extra copy).
        self._ple_tf32 = os.environ.get("SCOREH_PLE_TF32", "0") == "1"
        # rc275: for long prompts add layers 10-19 to the Q6 HC-up pgemm set
        # (base set stays 20-39); set per request by Engine.
        self._q6_long_extra = False
        self._q6_extra_layers: frozenset[int] = frozenset()
        # GDN persistent chunk scan: one launch per layer per chunk with the
        # per-thread state slice kept in registers across all C tokens; same
        # per-token math / 4-partial order as the split step, so bit-identical.
        # SCOREH_GDN_SCAN=0 keeps the per-token loop for A/B and as a fallback.
        self._gdn_scan = os.environ.get("SCOREH_GDN_SCAN", "1") != "0"
        self._kv_fmt = kv_fmt
        self._kv_f16 = (kv_fmt == "f16")
        self._kv_q8 = (kv_fmt == "q8_0")
        self._kv_esize = 4 if kv_fmt == "f32" else (2 if self._kv_f16 else 0)
        self.f = GGUFFile(gguf_path)
        self.cfg = Config.from_gguf(self.f)
        self._q6_extra_layers = frozenset(
            range(self.cfg.n_layers // 4, self.cfg.n_layers // 2))
        _pg = resolve_pgemm_switches(pgemm.available(), self.cfg.n_layers)
        self._use_pgemm = _pg["use_pgemm"]
        self._use_pgemm_moe = _pg["use_moe"]
        self._use_pgemm_q8 = _pg["use_q8"]
        # Phase C ablation: skip dense Q8_0 pgemm for selected weight names
        # (comma-separated substrings, e.g. "attn_" or "shexp,ssm_out") to
        # localise the numeric-sensitive projections without turning the whole
        # Q8 prompt GEMM off.  Empty (default) = current behaviour.
        self._pgemm_q8_skip = tuple(
            s.strip() for s in
            os.environ.get("SCOREH_PGEMM_Q8_SKIP", "").split(",") if s.strip())
        # Optional layer filter for the Q8_0 skip ablation (e.g. "0-19" or
        # "0-9,20-29"): only weights of those transformer layers are skipped,
        # so a numeric-sensitive subset can be found without losing the whole
        # attention Q8 prompt GEMM.  Empty = all layers (previous behaviour).
        self._pgemm_q8_skip_layers: frozenset[int] = frozenset()
        self._attn_q8_skip: bool = False
        _sl = os.environ.get("SCOREH_PGEMM_Q8_SKIP_LAYERS", "").strip()
        if _sl:
            _set: set[int] = set()
            for _part in _sl.split(","):
                _part = _part.strip()
                if not _part:
                    continue
                if "-" in _part:
                    _a, _b = _part.split("-", 1)
                    _set.update(range(int(_a), int(_b) + 1))
                else:
                    _set.add(int(_part))
            self._pgemm_q8_skip_layers = frozenset(_set)
        self._use_pgemm_q6 = _pg["use_q6"]
        self._use_pgemm_q5 = _pg["use_q5"]
        self._q6_layers = _pg["q6_layers"]
        self._kv_offload = bool(kv_offload)
        self._kv_resident = int(kv_resident)
        if self._kv_offload:
            if kv_fmt not in ("f16", "q8_0"):
                raise ValueError(
                    "--kv-offload supports f16 and q8_0 KV only (got "
                    f"{kv_fmt!r}); f32 has no tiered gather path")
            if self._kv_resident < self.cfg.idx_top_k:
                raise ValueError(
                    f"--kv-resident {self._kv_resident} is smaller than the QSA "
                    f"dense window idx_top_k={self.cfg.idx_top_k}")
            if self._kv_resident % self.cfg.idx_compress_ratio:
                raise ValueError(
                    f"--kv-resident {self._kv_resident} must be a multiple of "
                    f"idx_compress_ratio={self.cfg.idx_compress_ratio}")
        self.W = Weights(gguf_path, ple_gguf or None)
        self.init_mode = init_mode
        # fast=False: coexistence mode (M5a) — f32 trunk lazy + per-expert lazy
        #   upload with a router-idx sync; ~11 GB for short runs, safe next to
        #   the reference engine on one GPU. ~5 tok/s.
        # fast=True: dedicated-GPU speed path (M5b) — BF16 trunk + eager all-
        #   expert residency + batched sync-free expert GEMV; ~22.2 GB, needs
        #   the reference engine stopped. Prerequisite for CUDA graphs (M5c).
        # lowvram=True: BF16 trunk resident (~4.8 GB) + experts STREAMED through
        #   a persistent scratch buffer (constant ~0.6 GB) + router-idx sync;
        #   ~5.5 GB total — fits the ~8 GB free beside the reference engine so DSH can talk to
        #   ScoreH without stopping the reference engine. ~3-8 tok/s (slower: expert streaming).
        self.fast = fast
        self.lowvram = lowvram
        c = self.cfg
        self._dev_w: dict[str, int] = {}
        self._dev_w_bf16: dict[str, int] = {}
        self._dev_exp: dict[tuple, int] = {}
        # ④-a activation image (the reference engine Rule-E): mmvq quantises its activation once
        # per (buffer, K) and the matvecs that read the SAME activation in this
        # HC-read window reuse the Q8_1 image. The site activation buffer is
        # reused across layers/sites, so _gr_read clears this at its start (the
        # buffer's content changes there); within a window the image is fresh.
        self._act_img: dict[tuple, int] = {}
        self._slab: dict[int, list] = {}      # l -> [slab_ptr, stride, gate_n, up_n]
        self._scratch: int | None = None      # lowvram expert streaming scratch
        self._bufs: dict[str, int] = {}
        self._bufsize: dict[str, int] = {}
        # Chunk-length scratch (C-keyed: `ac_*_{C}`, `moe_*_{C}`, `_cbuf`).
        # A server sees a new partial-chunk length for almost every prompt and
        # one set is ~0.3GB at C=512, so keeping every distinct C ate the VRAM
        # left for KV. Only the CHUNK_KEEP most recent C sets stay allocated;
        # `_chunk_enter` releases the LRU one when a new chunk length starts.
        self._chunk_bufs: dict[int, list[str]] = {}   # C -> buffer names it owns
        self._chunk_lru: list[int] = []               # oldest first
        self._chunk_ptrs: dict[int, int] = {}         # owned ptr -> nbytes
        self._chunk_C: int = 0                        # chunk length in flight (0 = none)
        self._gdn_states: dict[int, int] = {}
        self._conv: dict[int, int] = {}
        self._kv: dict[int, list] = {}       # l -> [k_dev, v_dev, capacity]
        # P1b host tier: GPU holds the most recent `_kv_resident` rows in a ring
        # (slot = pos % resident); `_kv_host` mirrors every row at its absolute
        # position in pinned, device-mapped host RAM. QSA gathers selected rows
        # from whichever tier owns them, so GPU KV is bounded by the window, not
        # by the context length.
        self._kv_host: dict[int, dict] = {}
        self._kv_host_upto: int = 0            # rows [0, upto) are mirrored
        self._kv_prealloc: int = self._kv_resident if self._kv_offload else 0
                                              # >0: pre-alloc KV to this token cap so
                                              # base ptrs stay fixed for graph capture;
                                              # 0 = legacy host-side growth from 64
        self._idx_raw: dict[int, int] = {}   # l -> rolling idx_k window (cr rows)
        self._idx_raw_cap: dict[int, int] = {}  # l -> rows allocated for that window
        self._blk_k: dict[int, list] = {}    # l -> [block_k_dev, capacity blocks]
        self._dense_qp: int = 0              # device {n_complete,...} for the dense graph
        self._qsa_scores: list[int] = [0, 0]  # shared scratch [ptr, capacity floats]
        self._tracked: list[int] = []        # everything to free on close()
        self._inv_freq = (1.0 / (c.rope_base ** (np.arange(0, c.rope_dim, 2, dtype=np.float32)
                                                / c.rope_dim))).astype(np.float32)
        self.t = 0
        self._dev_pos: bool = False           # step2d: device pos counter drives KV
                                              # append + dense attn (graph-capturable)
        self._pos_dev: int = 0                # device long long [current token pos]
        self._rope_blk_key: tuple[int, int] = (-1, -1)   # positions in the rope block
        self._force_dense = False             # capture-time: take the dense branch
        # greedy-with-penalty device argmax (rc207): 1.0 = off (plain argmax)
        self._rep_penalty: float = 1.0
        self._seen_dev: int = 0
        self._rope_blk_tab = 0                # per-block-start rope table
        self._rope_blk_cap: int = 0           # blocks covered by that table (grows)
        self._pos_cache: int = -1             # position currently in _pos_dev
        self._graph_mode: bool = False        # step4: capture/replay the decode step
                                              # as a CUDA graph (rope precomputed
                                              # per-token; sync memcpy stays outside)
        self._graph_captured: bool = False    # forward_graph: device-kernel graph captured?
        # Sparse (QSA) decode graph (slot 0, mutually exclusive with the dense graph):
        # it is captured on the first decode step past idx_top_k, after the prompt's
        # prefill has built the dense-window block keys.  Only one graph exists at a
        # time -- a capture replaces the other kind and clears its flag -- so a buffer
        # grown while a graph is frozen can never be read through it.
        self._graph_sparse_captured: bool = False
        self._decode_warm: bool = False       # a single-token forward() ran: all per-token
                                              # buffers and head weights exist
        # rc297: cold/reset requests must not replay a graph captured for a previous
        # task. Set SCOREH_RESET_ISOLATION=0 only for an A/B of the old behavior.
        self._reset_isolation: bool = os.environ.get("SCOREH_RESET_ISOLATION", "1") != "0"
        self._sparse_qp: int = 0              # device {n_complete,n_sel,tail_start,G,T} (sparse)
        self._qp_active: int = 0              # non-zero only inside a sparse capture
        self._force_sparse: bool = False      # capture-time: take the QSA branch
        self._flat_cache: dict[str, np.ndarray] = {}
        self._eqt: dict[tuple[int, str], str] = {}   # (layer, which) -> actual expert qtype name
        self._dev_i8: dict[str, tuple[int, int]] = {}  # int8 (weights, scales) for dp4a gemvs
        # Q4_K experts via block-level dp4a (Q8 activation). Measured and OFF:
        # the Q8 activation error compounds to ~37% logit drift over 40 layers
        # and the per-lane 6-bit scale unpack is slower than the dequant path.
        self._q4k_dp4a = False
        # mmvq quantized trunk GEMV (Q8_1 activations x raw quant blocks): the BF16
        # set (the big weight matrices) is read as raw GGUF blocks instead of being
        # expanded to bf16 — 2-3x fewer weight bytes for those gemvs. Measured on
        # the real model (prof_mmvq.py, dedicated window, 2026-12-11): coherent on
        # all three probes, 24/24 greedy agreement with the bf16 arm, 78.2 -> 86.4
        # tok/s (1.11x). The Q8_1 activation quantization is a real precision trade
        # (check_precision.py: logits rel vs the f32 CPU reference 0.20 vs 0.037 for
        # bf16), so it stays opt-in (--mmvq). Extending it to the *smaller*
        # quantized tensors (shared experts, HC gate pair) measured no speed gain
        # and a much larger logit distance (0.69, greedy divergence at token 8):
        # those gemvs are launch-bound, not bandwidth-bound.
        self._mmvq_trunk = mmvq_trunk
        self._expert_mmvq = expert_mmvq
        # shared-expert mmvq (opt-in sub-option of the mmvq arm): the shared
        # gate/up/down are Q8_0 in the file but dequantized to f32 today; the
        # kernel-level A/B (tools/prof_shared_expert.py) measures mmvq Q8_0 at
        # 1.43-1.92x of the f32 kernel on those exact shapes (parity 1.1e-07,
        # Q8_1-activation cost 8.5e-03 — the mmvq arm's precision class). The
        # earlier end-to-end null result bundled them with the HC gate pair,
        # whose own mmvq may have offset the gain; this isolates them for the
        # window A/B (prof_mmvq arm "mmvq+shared").
        self._mmvq_shared = mmvq_shared
        # HC up via raw Q6_K blocks x f32 activations (_gemv_w_raw): 1.30x on the
        # gemv, and measured EXACTLY precision-neutral end-to-end (check_precision:
        # bf16+raw 3.672e-02 == bf16 3.672e-02 vs the f32 CPU reference), +4.2%
        # decode (111.1 vs 106.6 tok/s). On by default.
        self._hc_raw_up = hc_raw_up
        # occupancy-split GDN step (NV*4 blocks, register-cached state): same math
        # (state/readout parity 3e-07), 4.8x faster per kernel and +10% end-to-end
        # on top of the mmvq trunk (77.7 -> 94.9 tok/s, tokens unchanged); default on
        self._gdn_split = gdn_split
        self._dev_w_raw: dict[str, int] = {}          # name -> raw quant blocks (device)
        self._mmvq_meta_cache: dict[str, tuple] = {}  # name -> (qtype, block_size, type_size)
        # M4 PLE: layer-1 n-gram hash embedding (shard2 table). Host-side hash/
        # gather/dequant + gate/conv math (scoreh.ple — identical semantics to
        # the CPU reference); the two projections run as device f32 GEMVs; the
        # addend lands on the residual streams in place at the layer head.
        # self.ple is None when off — the engine's graph-mode guard reads it.
        self.ple: PleLayer | None = None
        self._ple_ring_p = 0
        self._ple_head_p = 0
        if ple_gguf:
            if not self.cfg.ple_multipliers:
                raise ValueError("ple_gguf given but the GGUF config has no "
                                 "ple.layer_multipliers")
            self.ple = PleLayer(self.cfg, self.W.tensor,
                                PleTable(self.W, row_dim=self.cfg.ple_row_dim))

    # ---- budget + allocation ----
    def _require_free(self, nbytes: int, what: str) -> None:
        free, _tot = bindings.vram_info()
        if free < nbytes + self.MARGIN:
            raise MemoryError(
                f"VRAM budget: {what} needs {nbytes/2**30:.2f}GB (+{self.MARGIN/2**30:.2f}GB margin), "
                f"only {free/2**30:.2f}GB free — stop the other GPU engine or "
                f"shorten the generation")

    def _alloc(self, nbytes: int, what: str) -> int:
        self._require_free(nbytes, what)
        p = bindings.vram_alloc(nbytes)
        self._tracked.append(p)
        return p

    def _wdev(self, name: str) -> int:
        p = self._dev_w.get(name)
        if p is None:
            flat = self._flat(name)
            p = self._alloc(flat.nbytes, name)
            bindings.vram_write(p, flat)
            self._dev_w[name] = p
        return p

    def _flat(self, name: str) -> np.ndarray:
        if name not in self._flat_cache:
            a = self.W.tensor(name)
            if a.ndim == 1:
                self._flat_cache[name] = np.ascontiguousarray(a, dtype=np.float32)
            else:
                lead = a.reshape(a.shape[0], -1)
                self._flat_cache[name] = np.ascontiguousarray(lead.T).ravel()
        return self._flat_cache[name]

    def _edev(self, l: int, which: str, e: int) -> int:
        key = (l, which, e)
        p = self._dev_exp.get(key)
        if p is None:
            packed = self.expert_packed(l, which, e)[0]
            p = self._alloc(packed.nbytes, f"expert {l}/{which}/{e}")
            bindings.vram_write(p, packed)
            self._dev_exp[key] = p
        return p

    # ---- BF16 trunk weights (halves trunk VRAM vs f32) ----
    def _flat_bf16(self, name: str) -> np.ndarray:
        """f32 flat -> bf16 (uint16) flat, round-to-nearest-even.

        Truncating (>>16) biases every weight toward zero by up to ~0.6% of the
        mean; that systematic bias compounds over the 40 residual layers and
        flips close logits (measured: it turned the correct "9.9" answer into
        "Bigger: 9.11"). RNE keeps the bias at ~1e-6, so the bf16 path tracks
        the f32 reference without the drift.
        """
        f32 = self._flat(name)
        b = f32.view(np.uint32)
        rounded = b + np.uint32(0x7FFF) + ((b >> 16) & np.uint32(1))
        return (rounded >> 16).astype(np.uint16)

    def _wdev_bf16(self, name: str) -> int:
        p = self._dev_w_bf16.get(name)
        if p is None:
            bf = self._flat_bf16(name)
            p = self._alloc(bf.nbytes, f"bf16 {name}")
            bindings.vram_write(p, bf)
            self._dev_w_bf16[name] = p
        return p

    def _gemv_mode(self, name: str) -> str:
        """How a trunk weight's GEMV is issued: "mmvq" (raw quant blocks), "bf16"
        (the BF16 copy) or "f32" (lazy f32 upload).

        Split out of `_gemv_w` so the chunk-batched form (`_gemv_w_nc`) selects
        the same kernel from the same rule instead of duplicating it — a second
        copy of this decision is how a batched path silently drifts from the
        per-token one."""
        if self._mmvq_trunk and _is_bf16(name):
            return "mmvq"
        if self._mmvq_shared and name.endswith(_SHARED_MMVQ_SUFFIXES):
            return "mmvq"
        if (self.fast or self.lowvram) and _is_bf16(name):
            return "bf16"
        return "f32"

    def _gemv_w(self, name: str, x: int, y: int, K: int, N: int) -> None:
        """GEMV for a trunk weight: BF16 set (fast or lowvram) -> gemv_bf16_dev;
        otherwise f32 (lazy upload). The wide lm-head gemv uses the int8 dp4a
        path directly in _head (verified within 0.3% of bf16 there); applying
        int8 to the HC/attention gemvs compounds through the residual stream
        (~5-16% logit drift over 40 layers), so they stay bf16.

        With _mmvq_trunk on, the BF16 set (the big weight matrices: GDN qkv/gate/
        out, attention q/k/v/out) is read as raw quant blocks instead — measured
        1.11x graph-decode on the real model for a 0.20 logit distance from the f32
        CPU reference (bf16: 0.037), hence opt-in. Deliberately NOT the smaller
        quantized tensors (shared experts, HC gate pair): routing those to mmvq
        as well measured no speed gain (their gemvs are launch-bound, not
        bandwidth-bound) and pushed the logit distance to the bf16 arm from 0.21
        to 0.69 with greedy divergence at token 8, so they stay on the
        f32/bf16 path (prof_mmvq.py, 2026-12-11)."""
        mode = self._gemv_mode(name)
        if mode == "mmvq":
            self._gemv_w_mmvq(name, x, y, K, N)
        elif mode == "bf16":
            bindings.dev_call("scoreh_gemv_bf16_dev", self._wdev_bf16(name), x, y, K, N)
        else:
            bindings.dev_call("scoreh_gemv_f32_dev", self._wdev(name), x, y, K, N)

    def _can_nc(self, name: str) -> bool:
        """Whether `_gemv_w_nc` has a batched kernel for this weight (the bf16
        copy has no NC variant; mmvq and f32 both do)."""
        return self._gemv_mode(name) != "bf16"

    def _gemv_w_nc(self, name: str, x: int, y: int, K: int, N: int, ncols: int) -> None:
        """`_gemv_w` for `ncols` contiguous activation columns: the weight matrix
        is read ONCE for all of them.

        This is the prefill lever, not a launch-count tidy-up: a per-token GEMV
        re-reads the whole matrix for every token. `_gemv_w_mmvq_nc` carries the
        bit-invariance contract (each column is bit-identical to a single-column
        call), so batching cannot move gold."""
        mode = self._gemv_mode(name)
        if self._tc and mode == "mmvq" and ncols <= 32 and K % 32 == 0:
            qtype, bs, ts = self._mmvq_meta(name)
            if qtype == "Q8_0":
                # One wmma GEMM for the whole chunk: the weights are read as the
                # Q8_0 blocks they already are, dequantised to fp16 in shared
                # memory. 1.31x the NC mmvq path on the widest trunk matrix, and
                # the arithmetic unit is the tensor core instead of the fp32 FMA.
                bindings.dev_call("scoreh_gemm_q8_tc_dev", self._wdev_raw(name),
                                  (K // bs) * ts, x, y, K, N, ncols)
                return
        if mode == "mmvq":
            self._gemv_w_mmvq_nc(name, x, y, K, N, ncols)
        elif mode == "f32":
            bindings.dev_call("scoreh_gemv_f32_block_nc_dev", self._wdev(name),
                              x, y, K, N, ncols, K, N)
        else:
            raise ValueError(f"_gemv_w_nc: {name!r} is on the bf16 path "
                             f"(no batched kernel); guard with _can_nc")

    def _mmvq_meta(self, name: str) -> tuple[str, int, int]:
        """(qtype, block_size, type_size) for a trunk tensor's mmvq kernel, cached.
        Resolves direct + fused (the source tensor's geometry); 2-D trunk weights."""
        m = self._mmvq_meta_cache.get(name)
        if m is None:
            t = self.W._find(name)
            if t is None:
                for s, parts in self.W.splits.items():
                    if s in self.W._index and any(p[0] == name for p in parts):
                        t = self.W._find(s)
                        break
            if t is None or t.type_name not in _MMVQ_KERNEL or len(t.shape) != 2:
                raise KeyError(f"no mmvq path for {name!r}")
            m = (t.type_name, t.block_size, t.type_size)
            self._mmvq_meta_cache[name] = m
        return m

    def _wdev_raw(self, name: str) -> int:
        """Upload a trunk tensor's raw quant blocks (n_out, row_bytes) to the device."""
        p = self._dev_w_raw.get(name)
        if p is None:
            blocks = self.W.mmvq_blocks(name)
            p = self._alloc(blocks.nbytes, f"raw {name}")
            bindings.vram_write(p, blocks)
            self._dev_w_raw[name] = p
        return p

    def _gemv_w_raw(self, name: str, x: int, y: int, K: int, N: int,
                    allowed: tuple) -> None:
        """Raw quant blocks x f32 activations (in-kernel weight dequant).

        The precision-neutral alternative to mmvq (which quantizes the activation
        to Q8_1): the file's native weights are dequantized per element and dotted
        against the f32 activation, so the numbers match the f32 path to f32 order
        (measured 1.5e-07) while reading 4.7x fewer bytes (hc_up Q6_K 1.7MB vs
        8MB f32). Falls back to _gemv_w for types without a deq8 branch.
        """
        try:
            qtype, bs, _ts = self._mmvq_meta(name)
        except KeyError:
            qtype = ""
        if qtype in allowed and K % 256 == 0:
            bindings.dev_call("scoreh_gemv_q_dev", self._wdev_raw(name), x, y, K, N,
                              bindings.NAME_TYPE[qtype])
        else:
            self._gemv_w(name, x, y, K, N)

    def _gemv_w_mmvq(self, name: str, x: int, y: int, K: int, N: int) -> None:
        """mmvq quantized trunk GEMV: quantize x (device f32) to Q8_1, then the
        type's mmvq kernel against the raw quant blocks. The device path (raw
        blocks + device Q8_1 + kernel) is validated on real GGUF tensors by
        tests/test_mmvq_real_gguf_gpu.py and end-to-end by tools/prof_mmvq.py.

        ④-a activation image: the Q8_1 image is cached per (x, K) within the
        current HC-read window, so matvecs that read the SAME activation (GDN
        qkv+gate, attn q/k/v) quantise it once instead of once per matvec. The
        site activation buffer is reused across layers, so _gr_read clears the
        cache at its start; the image buffer is keyed by (K, x) so distinct
        activations never alias."""
        qtype, bs, ts = self._mmvq_meta(name)
        row_bytes = (K // bs) * ts
        key = (x, K)
        q81 = self._act_img.get(key)
        if q81 is None:
            # When x is the current chunk's scratch the image is chunk-scoped:
            # its name embeds the pointer, so one set per C would otherwise
            # accumulate here too (and be freed with its owner).
            chunk = self._chunk_C > 0 and x in self._chunk_ptrs
            q81 = self._buf(f"act_q81_{K}_{x}", (K // 32) * 36, chunk=chunk)
            bindings.dev_call("scoreh_act_quant_q8_1_dev", x, q81, K)
            self._act_img[key] = q81
        bindings.dev_call(_MMVQ_KERNEL[qtype], self._wdev_raw(name), row_bytes, q81, y, K, N, 1)

    def _gemv_w_mmvq_nc(self, name: str, x: int, y: int, K: int, N: int, ncols: int) -> None:
        """mmvq multi-column (NC): quantize `ncols` contiguous activation columns
        ([ncols][K] f32 — one quantize call, the existing kernel already spans
        them) and run the type's mmvq kernel with ncols columns, so ONE weight
        read serves all columns. Each column is bit-identical to a single-column
        _gemv_w_mmvq call (bit-invariance contract). P1 prefill building block."""
        qtype, bs, ts = self._mmvq_meta(name)
        row_bytes = (K // bs) * ts
        _pg = (self._use_pgemm_q8 and pgemm.supported(qtype)
               and (qtype == "Q8_0" or K % 256 == 0))
        if _pg and self._pgemm_q8_skip and any(
                s in name for s in self._pgemm_q8_skip):
            if self._pgemm_q8_skip_layers:
                _parts = name.split(".")
                _layer_ok = (len(_parts) > 2 and _parts[0] == "blk"
                             and _parts[1].isdigit()
                             and int(_parts[1]) in self._pgemm_q8_skip_layers)
                if _layer_ok:
                    _pg = False
            else:
                _pg = False
        # rc265: long-prompt attention precision policy (set by Engine per
        # request); keep the attention q/k/v/output Q8_0 GEMM on the NC Q8_1
        # path for long quality-arm prompts.
        if _pg and self._attn_q8_skip and "attn_" in name:
            _pg = False
        if qtype == "Q5_K":
            # Q5_K pgemm only pays at large batches / wide output shapes; at
            # chunk 64 the small 260/512-row shapes lose (audit: 0.58-1.0x).
            _pg = (self._use_pgemm_q5 and pgemm.supported(qtype)
                   and K % 256 == 0 and (ncols >= 256 or N >= 1024))
        if _pg:
            # Prompt GEMM (int8 tensor cores): reads the raw GGUF blocks in place.
            # At chunk 64 it is 1.5-4.8x faster than the scalar NC kernel on the
            # Q8_0 attention/SSM/shared shapes and 6.7x on the Q6_K HC-up shape.
            pgemm.gemm(self._wdev_raw(name), qtype, N, K, x, ncols, y)
            return
        # NC scratch is only used by forward_chunk (ncols == C), so it is
        # chunk-scoped and freed with that C's set.
        q81 = self._buf(f"act_q81nc_{K}_{ncols}", (K // 32) * ncols * 36,
                        chunk=self._chunk_C > 0)
        bindings.dev_call("scoreh_act_quant_q8_1_dev", x, q81, ncols * K)
        # The NC kernels hold at most 64 column accumulators. For larger prefill
        # chunks, run 64-column strips: one activation quantise, one weight read per
        # strip (the same total weight traffic as chunk=64, but fewer launches and
        # fewer Python-side per-chunk costs). A real >64-column kernel must reuse
        # the weights across the whole strip if we want the big-batch win; this
        # fallback is only the plumbing that lets chunk 256/512 run.
        col_bytes = (K // 32) * 36
        for s in range(0, ncols, 64):
            nc = min(64, ncols - s)
            kern = (_MMVQ_KERNEL_NC.get(qtype) if nc > 1 else None) or _MMVQ_KERNEL[qtype]
            bindings.dev_call(kern, self._wdev_raw(name), row_bytes,
                              q81 + s * col_bytes, y + s * N * 4, K, N, nc)

    # ---- low-VRAM expert streaming (persistent scratch; constant VRAM) ----
    def _expert_scratch(self) -> int:
        """Persistent device scratch holding the largest single expert matrix.
        Reused across experts — the default stream orders each GEMV before the
        next upload overwrites the scratch, so no race and no per-expert alloc."""
        if self._scratch is None:
            n = max(self.expert_packed(0, w, 0)[0].nbytes
                    for w in ("gate", "up", "down"))
            self._scratch = self._alloc(n + 256, "expert scratch")
        return self._scratch

    def _gemv_expert_scratch(self, l: int, which: str, e: int, x: int, y: int,
                             K: int, N: int, qtype_name: str) -> None:
        packed = self.expert_packed(l, which, e)[0]
        scratch = self._expert_scratch()
        bindings.vram_write(scratch, packed)   # sync H2D, stream-ordered
        bindings.dev_call("scoreh_gemv_q_dev", scratch, x, y, K, N,
                          bindings.NAME_TYPE[qtype_name])

    # ---- expert slab + device pointer table (batched, sync-free) ----
    def _etable(self, l: int) -> int:
        """Per-layer expert slab [256 × (gate|up|down)] + 768-entry pointer
        table. Eagerly uploaded on first use (batched expert GEMV needs every
        routable expert resident; no host sync for selection)."""
        ent = self._slab.get(l)
        if ent is not None:
            return ent[0]
        c = self.cfg
        gate_n = self.expert_packed(l, "gate", 0)[0].nbytes
        up_n = self.expert_packed(l, "up", 0)[0].nbytes
        down_n = self.expert_packed(l, "down", 0)[0].nbytes
        stride = gate_n + up_n + down_n
        slab = self._alloc(stride * c.n_experts, f"expert slab {l}")
        # upload every expert matrix into the slab
        for e in range(c.n_experts):
            base = slab + e * stride
            bindings.vram_write(base, self.expert_packed(l, "gate", e)[0])
            bindings.vram_write(base + gate_n, self.expert_packed(l, "up", e)[0])
            bindings.vram_write(base + gate_n + up_n, self.expert_packed(l, "down", e)[0])
        # pointer table: [gates(256) | ups(256) | downs(256)]
        table = np.empty(3 * c.n_experts, dtype=np.int64)
        for e in range(c.n_experts):
            base = slab + e * stride
            table[e] = base
            table[c.n_experts + e] = base + gate_n
            table[2 * c.n_experts + e] = base + gate_n + up_n
        tdev = self._alloc(table.nbytes, f"expert table {l}")
        bindings.vram_write(tdev, table)
        self._slab[l] = [tdev, stride, gate_n, up_n, slab]
        return tdev

    def expert_packed(self, l: int, which: str, e: int):
        from .gpu_forward import GpuForward  # reuse the slicing logic
        if not hasattr(self, "_gp_slice"):
            self._gp_slice = GpuForward.__new__(GpuForward)
            self._gp_slice.f = self.f
            self._gp_slice.cfg = self.cfg
            self._gp_slice._expert_cache = {}
        return self._gp_slice.expert_packed(l, which, e)

    def _expert_qtype_name(self, l: int, which: str) -> str:
        """Actual expert quant type name per layer (trunk IQ4_XS/Q4_K; MTP blk.40 Q5_K)."""
        key = (l, which)
        if key not in self._eqt:
            self._eqt[key] = self.f.tensor(f"blk.{l}.ffn_{which}_exps.weight").type_name
        return self._eqt[key]

    def _buf(self, name: str, nbytes: int, chunk: bool = False) -> int:
        p = self._bufs.get(name)
        if p is not None and self._bufsize.get(name, 0) >= nbytes:
            return p
        # Grow: the old block must be released, or every chunk shape that is
        # larger than the last leaks its previous capacity (n_tokens-keyed
        # buffers were leaking ~10MB/round in a 300-round chat, 2026-12-12).
        if p is not None:
            bindings.vram_free(p)
            if p in self._tracked:
                self._tracked.remove(p)
            if chunk:
                self._chunk_ptrs.pop(p, None)
        p = self._alloc(nbytes, f"buffer {name}")
        self._bufs[name] = p
        self._bufsize[name] = nbytes
        if chunk:
            owner = self._chunk_C
            if owner <= 0:
                raise RuntimeError(
                    f"chunk-scoped buffer {name!r} allocated outside forward_chunk")
            # Exclusive ownership: a name first seen under another C (e.g. a
            # pointer-keyed Q8_1 image) is moved, never listed twice.
            for other, other_names in self._chunk_bufs.items():
                if other != owner and name in other_names:
                    other_names.remove(name)
            names = self._chunk_bufs.setdefault(owner, [])
            if name not in names:
                names.append(name)
            self._chunk_ptrs[p] = nbytes
        return p

    def _cbuf(self, name: str, nbytes: int) -> int:
        """`_buf` for scratch whose name/size scales with the chunk length C.

        Recorded under the chunk in flight (`_chunk_C`) so `_chunk_enter` can
        free the whole set when that C is evicted from the LRU. Every caller
        must be inside `forward_chunk` (directly or through a helper it calls).
        A helper called standalone outside a chunk (tests / diagnostics) keeps
        the old plain `_buf` behaviour: its set simply is not LRU-managed.
        """
        if self._chunk_C <= 0:
            return self._buf(name, nbytes)
        return self._buf(name, nbytes, chunk=True)

    def _chunk_enter(self, C: int) -> None:
        """Make `C` the chunk length in flight and bound the per-C sets.

        Full chunks keep the same C (the configured prefill chunk), while the
        last chunk of each prompt has a prompt-dependent length; without this
        the per-C dicts grew by one ~200-300MB set per new prompt remainder.
        """
        order = self._chunk_lru
        if C in order:
            order.remove(C)
        order.append(C)
        self._chunk_C = C
        while len(order) > self.CHUNK_KEEP:
            self._chunk_release(order.pop(0))

    def _chunk_release(self, C: int) -> None:
        """Free every chunk-length scratch buffer owned by `C`.

        Safe because chunk-scoped buffers are only live inside `forward_chunk`:
        the CUDA-graph decode path uses the fixed-name buffers (`emb`,
        `streams`, `moe_*`, ...), prefix-cache snapshots are host copies, and
        `vram_free` is stream-ordered (`cudaFreeAsync` on stream 0) after the
        chunk's kernels. `_last_streams` and cached Q8_1 images are dropped if
        they pointed into the freed set so nothing can hand out a stale ptr.
        """
        names = self._chunk_bufs.pop(C, [])
        freed: dict[int, int] = {}
        for name in names:
            n = self._bufsize.pop(name, 0)
            p = self._bufs.pop(name, None)
            if p is None:
                continue
            self._chunk_ptrs.pop(p, None)
            freed[p] = n
            bindings.vram_free(p)
            if p in self._tracked:
                self._tracked.remove(p)
        if not freed:
            return
        last = getattr(self, "_last_streams", 0)
        if last and any(p <= last < p + n for p, n in freed.items()):
            self._last_streams = 0
        self._act_img = {
            k: v for k, v in self._act_img.items()
            if v not in freed and not any(p <= k[0] < p + n for p, n in freed.items())}
        # cudaFreeAsync only returns blocks to the caching pool, which
        # cudaMemGetInfo (and the capacity pre-check) still counts as used.
        # Drain the queued frees and hand the unused pool memory back to the
        # OS: one trim per evicted chunk length, not per chunk.
        bindings.sync()
        bindings.vram_trim()

    def _drop_graphs(self) -> None:
        """A buffer a captured graph holds a frozen pointer to moved or grew.

        Both graphs (dense and sparse) are dropped: each pool table / raw window /
        KV base is referenced directly by captured kernels, and the old block is
        freed when it grows.  Replaying a graph whose pointer was freed reads or
        writes whatever the allocator handed that address to next -- the failure
        mode is silent and depends on allocation history, not on the position.
        """
        self._graph_captured = False
        self._graph_sparse_captured = False

    def _gdn_state(self, l: int) -> int:
        p = self._gdn_states.get(l)
        c = self.cfg
        if p is None:
            n = c.gdn_v_heads * c.gdn_state * c.gdn_state * 4
            p = self._alloc(n, f"gdn state {l}")
            bindings.vram_write(p, np.zeros(n // 4, dtype=np.float32))
            self._gdn_states[l] = p
        return p

    def _conv_hist(self, l: int) -> int:
        p = self._conv.get(l)
        c = self.cfg
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        if p is None:
            n = (c.conv_kernel - 1) * conv_dim * 4
            p = self._alloc(n, f"conv hist {l}")
            bindings.vram_write(p, np.zeros(n // 4, dtype=np.float32))
            self._conv[l] = p
        return p

    def _kv_row_bytes(self, nkv_hd: int) -> int:
        """Bytes of one KV position. Q8_0 packs 32 values into 34 bytes."""
        if self._kv_q8:
            if nkv_hd % 32:
                raise ValueError(f"q8_0 KV needs nkv_hd % 32 == 0, got {nkv_hd}")
            return (nkv_hd // 32) * 34
        return nkv_hd * self._kv_esize

    def host_kv_state(self) -> tuple[int, int]:
        """(GPU resident capacity in tokens, host mirror bytes currently allocated)."""
        gpu_cap = max((int(e[2]) for e in self._kv.values()), default=self._kv_resident)
        c = self.cfg
        rb = self._kv_row_bytes(c.n_head_kv * c.head_dim)
        used = sum(int(e["cap"]) * 2 * rb for e in self._kv_host.values())
        return (gpu_cap if self._kv_offload else 0), used

    def kv_bytes_per_token(self) -> int:
        """Total KV bytes per token across the full-attention layers (both tiers)."""
        c = self.cfg
        rb = self._kv_row_bytes(c.n_head_kv * c.head_dim)
        return sum(1 for r in c.recurrent if not r) * 2 * rb

    def _kv_host_ensure(self, l: int, t: int) -> dict:
        """Return the host mirror of layer l, growing it to cover absolute row t."""
        nkv_hd = self.cfg.n_head_kv * self.cfg.head_dim
        rb = self._kv_row_bytes(nkv_hd)
        ent = self._kv_host.get(l)
        need = t + 1
        if ent is not None and need <= ent["cap"]:
            return ent
        if ent is not None:
            newcap = max(need, ent["cap"] + max(ent["cap"] // 4, 4096))
        else:
            newcap = max(need, self._kv_resident, 4096)
        nbytes = newcap * rb
        k_host = 0
        try:
            k_host, k_dev = bindings.host_alloc(nbytes)
            try:
                v_host, v_dev = bindings.host_alloc(nbytes)
            except BaseException:
                bindings.host_free(k_host)
                raise
        except Exception as exc:  # noqa: BLE001 -- wrap with the KV tier context
            raise HostKVError(
                f"host KV tier: cannot allocate {nbytes / 2**20:.0f} MiB per K/V "
                f"for layer {l} at token {t} ({exc}); close other applications, "
                "use --kv-fmt q8_0, or shorten the prompt") from exc
        k_view = bindings.host_view(k_host, nbytes)
        v_view = bindings.host_view(v_host, nbytes)
        if ent is not None:
            # Queued gather/store kernels may still read the old mapping. Drain
            # them before copying and releasing it.
            bindings.sync()
            old_bytes = ent["cap"] * rb
            k_view[:old_bytes] = ent["k"][:old_bytes]
            v_view[:old_bytes] = ent["v"][:old_bytes]
            bindings.host_free(ent["kh"])
            bindings.host_free(ent["vh"])
        ent = {"k": k_view, "v": v_view, "kh": k_host, "vh": v_host,
               "kd": k_dev, "vd": v_dev, "cap": newcap}
        self._kv_host[l] = ent
        return ent

    def _kv_host_copy_rows(self, start: int, end: int) -> None:
        """Copy GPU-ring rows [start, end) into the host mirror at absolute rows."""
        if end <= start:
            return
        W = self._kv_resident
        if start < end - W:
            raise RuntimeError(
                f"host KV mirror lost rows [{start}, {end - W}) before they were "
                f"copied out of the {W}-token GPU ring")
        bindings.sync()
        nkv_hd = self.cfg.n_head_kv * self.cfg.head_dim
        rb = self._kv_row_bytes(nkv_hd)
        for l, (kg, vg, _cap) in self._kv.items():
            ent = self._kv_host_ensure(l, end - 1)
            row = start
            while row < end:
                slot = row if row < W else row % W
                run = min(end - row, W - slot)
                bindings.vram_read(ent["k"][row * rb:(row + run) * rb], kg + slot * rb)
                bindings.vram_read(ent["v"][row * rb:(row + run) * rb], vg + slot * rb)
                row += run

    def _kv_host_catchup(self, t: int) -> None:
        """Mirror the rows the next stores are about to evict, in batches.

        A store at position t overwrites ring slot t % W, i.e. absolute row
        t - W. Before that overwrite host row t - W must exist. Catch up in
        batches of KV_HOST_CATCHUP_ROWS while those rows are still in the ring.
        """
        if not self._kv_offload:
            return
        W = self._kv_resident
        if t < W:
            return
        needed = t - W + 1
        if self._kv_host_upto >= needed:
            return
        end = min(t, max(needed, self._kv_host_upto + KV_HOST_CATCHUP_ROWS))
        self._kv_host_copy_rows(self._kv_host_upto, end)
        self._kv_host_upto = end

    def _kv_host_mirror_to(self, end: int) -> None:
        """Mirror ring rows [upto, end) into the host tier before a chunk store.

        A chunk's P1 attention writes rows t0..t0+C-1 in one batch, so the
        per-token `_kv_host_catchup` cannot run before each eviction. Every row
        those queries may read from the host tier lies in [0, t0+C-W), and all
        of it is below t0 (C <= W): still in the ring before the store, so copy
        it in catch-up-sized batches here. Rows [end, t0) stay in the ring for
        later chunks, which extends the mirror from here.
        """
        if not self._kv_offload or end <= self._kv_host_upto:
            return
        W = self._kv_resident
        if end - self._kv_host_upto > W:
            raise RuntimeError(
                f"host KV mirror is {end - self._kv_host_upto} rows behind at "
                f"row {end}, older than the {W}-token GPU ring")
        while self._kv_host_upto < end:
            stop = min(end, self._kv_host_upto + KV_HOST_CATCHUP_ROWS)
            self._kv_host_copy_rows(self._kv_host_upto, stop)
            self._kv_host_upto = stop

    def _kv_host_sync(self, t: int) -> None:
        """Backfill host rows [upto, t) from the GPU ring.

        CUDA-graph decode writes KV through a device position counter, so the
        Python side cannot mirror those rows as they are produced. When the
        engine leaves the graph (or resumes eagerly) this copies the missing
        rows out of the ring before any of them can be overwritten. Graph
        replay is confined to t < idx_top_k <= _kv_resident, so the rows are
        always still in the ring.
        """
        if not self._kv_offload or t <= self._kv_host_upto:
            return
        start = max(0, self._kv_host_upto)
        W = self._kv_resident
        if t - start > W:
            raise RuntimeError(
                f"host KV mirror is {t - self._kv_host_upto} rows behind at t={t}, "
                f"older than the {W}-token GPU ring")
        self._kv_host_copy_rows(start, t)
        self._kv_host_upto = t

    def _kv_slot(self, l: int, t: int) -> tuple[int, int]:
        c = self.cfg
        nkv_hd = c.n_head_kv * c.head_dim
        rb = self._kv_row_bytes(nkv_hd)
        ent = self._kv.get(l)
        if ent is None:
            if self._kv_offload:
                cap = self._kv_resident
            else:
                cap = self._kv_prealloc if self._kv_prealloc > 0 else 64
            k = self._alloc(cap * rb, f"kv K {l}")
            v = self._alloc(cap * rb, f"kv V {l}")
            ent = [k, v, cap]
            self._kv[l] = ent
        if self._kv_offload:
            # The GPU tier is a ring of the most recent rows; older rows live in
            # the host mirror and are gathered by the tiered QSA kernel.
            slot = t % ent[2] if t >= ent[2] else t
            return ent[0] + slot * rb, ent[1] + slot * rb
        if t >= ent[2]:
            # rc210: grow by ~25% (at least 4096), not by doubling. On a 24GB card
            # the weights are ~21-22GB, so the old doubling jumped 32768 -> 65536
            # (1.25 GiB of f16 KV across the 10 attention layers) exactly at 34K
            # tokens and left no margin -- 34K needs only 0.65 GiB. A resumed chunk
            # can ask for a far slot in one call, so always cover t + 4096.
            newcap = max(t + 4096, ent[2] + max(ent[2] // 4, 4096))
            nk = self._alloc(newcap * rb, f"kv K {l} grow")
            nv = self._alloc(newcap * rb, f"kv V {l} grow")
            # D2D copy of the old contents. Bytes, not floats: f16 and f32 differ.
            nbytes = ent[2] * rb
            bindings.dev_call("scoreh_copy_bytes_dev", nk, ent[0], nbytes)
            bindings.dev_call("scoreh_copy_bytes_dev", nv, ent[1], nbytes)
            # The old K/V blocks must be freed here, not only on close(): every
            # doubling otherwise leaks the previous capacity. A 245-round chat
            # leaked ~3.27GB across the 11 KV layers and ended in a VRAM
            # MemoryError (measured 2026-12-12).
            for old in (ent[0], ent[1]):
                bindings.vram_free(old)
                if old in self._tracked:
                    self._tracked.remove(old)
            ent[0], ent[1], ent[2] = nk, nv, newcap
            # rc210: the KV base moved, so a captured decode graph holds stale
            # frozen pointers -- drop it; the next cold short request re-captures
            # (forward_graph does when _graph_captured is False).
            self._drop_graphs()
        return ent[0] + t * rb, ent[1] + t * rb

    # ---- rope ----
    def _pos_ptr(self, pos: int) -> int:
        """Device slot holding `pos`, for kernels that only take a device position.

        q8_0 KV is packed in 34-byte blocks, so it has no host-T attention kernel:
        the eager path hands the kernel a device position instead. Memoised on the
        position — every attention layer of one token shares it, so this is one
        small upload per token rather than one per layer.
        """
        if not self._pos_dev:
            self._pos_dev = self._alloc(8, "pos counter")
            bindings.vram_write(self._pos_dev, np.zeros(2, dtype=np.int32))
            self._pos_cache = -1
        if self._pos_cache != pos:
            bindings.vram_write(self._pos_dev, np.array([pos, 0], dtype=np.int32))
            self._pos_cache = pos
        return self._pos_dev

    def _rope_block(self, t0: int, n: int) -> tuple[int, int, int]:
        """cos/sin for positions t0..t0+n-1 in ONE upload per distinct range.

        The eager prefill used to call ``_rope_dev`` for the same position in every
        attention layer: 44,760 synchronous ``cudaMemcpy`` H2D for a 2200-token
        prefill, and because each one drains a deep device queue it cost 1.3ms by
        position ~2000 (4.06s, ~23% of the wall clock —
        tools/prof_prefill_gaps.py). Rope depends only on the position, so a
        chunk's rows go up in two memcpys and each token addresses its own row.

        Returns (cos, sin, stride_bytes); token i uses ``cos + i*stride``.
        """
        c = self.cfg
        step = c.rope_dim * 4
        cd = self._buf("rope_cos_blk", n * step)
        sd = self._buf("rope_sin_blk", n * step)
        if self._rope_blk_key != (t0, n):
            f = (np.arange(t0, t0 + n, dtype=np.float32)[:, None]
                 * self._inv_freq[None, :])
            bindings.vram_write(cd, np.ascontiguousarray(
                np.concatenate([np.cos(f), np.cos(f)], axis=1).astype(np.float32)).ravel())
            bindings.vram_write(sd, np.ascontiguousarray(
                np.concatenate([np.sin(f), np.sin(f)], axis=1).astype(np.float32)).ravel())
            self._rope_blk_key = (t0, n)
        return cd, sd, step

    def _rope_dev(self, pos: int, name: str = "") -> tuple[int, int]:
        c = self.cfg
        f = pos * self._inv_freq
        cos = np.concatenate([np.cos(f), np.cos(f)]).astype(np.float32)
        sin = np.concatenate([np.sin(f), np.sin(f)]).astype(np.float32)
        cd = self._buf("rope_cos" + name, c.rope_dim * 4)
        sd = self._buf("rope_sin" + name, c.rope_dim * 4)
        bindings.vram_write(cd, cos)
        bindings.vram_write(sd, sin)
        return cd, sd

    # ---- QSA indexer caches ----
    def _idx_window(self, l: int) -> int:
        """Rolling window of the last cr raw idx_k rows (pooling input)."""
        p = self._idx_raw.get(l)
        if p is None:
            c = self.cfg
            n = c.idx_compress_ratio * c.idx_head_dim * 4
            p = self._alloc(n, f"idx window {l}")
            bindings.vram_write(p, np.zeros(n // 4, dtype=np.float32))
            self._idx_raw[l] = p
            self._idx_raw_cap[l] = c.idx_compress_ratio
        return p

    def _idx_raw_reserve(self, l: int, C: int) -> int:
        """Raw idx_k buffer with room for the cr-row window plus a C-row chunk.

        Rows [0, cr) stay the rolling window the per-token/captured path and
        snapshots use; a batched chunk writes its C rows into [p0, p0+C)
        (p0 = t0 % cr), i.e. right after the retained window slots, so the blocks
        that complete in it are contiguous.  Grows (copying the cr window rows)
        once per chunk when the chunk is larger than any previous one.
        """
        c = self.cfg
        win = self._idx_window(l)
        cr = c.idx_compress_ratio
        need = cr + C
        cap = self._idx_raw_cap.get(l, cr)
        if need <= cap:
            return win
        idim = c.idx_head_dim
        p = self._alloc(need * idim * 4, f"idx window {l} grow")
        bindings.dev_call("scoreh_kv_append_dev", p, win, 0, cr * idim)
        bindings.vram_free(win)
        if win in self._tracked:
            self._tracked.remove(win)
        self._idx_raw[l] = p
        self._idx_raw_cap[l] = need
        # the raw window is named by the captured decode graphs (dense pool hook
        # and sparse idx store): the old block was just freed
        self._drop_graphs()
        return p

    def _block_k(self, l: int, need: int) -> int:
        """Pooled block keys [capacity, idx_dim]; grows (copying old contents)."""
        c = self.cfg
        idim = c.idx_head_dim
        ent = self._blk_k.get(l)
        if ent is None:
            cap = 64
            p = self._alloc(cap * idim * 4, f"block_k {l}")
            ent = [p, cap]
            self._blk_k[l] = ent
        if need > ent[1]:
            # rc210: incremental (+25%, min 256 blocks) instead of doubling -- the
            # old jump 8192 -> 16384 at n_complete 8500 doubled the pooled-key
            # footprint (8.4 MB x 10 layers) for no reason.
            newcap = max(need, ent[1] + max(ent[1] // 4, 256))
            p = self._alloc(newcap * idim * 4, f"block_k {l} grow")
            bindings.dev_call("scoreh_kv_append_dev", p, ent[0], 0, ent[1] * idim)
            # Free the previous block: without this every growth leaks the old
            # capacity (measured: 5 leaked copies per QSA layer over 245 rounds).
            bindings.vram_free(ent[0])
            if ent[0] in self._tracked:
                self._tracked.remove(ent[0])
            ent[0], ent[1] = p, newcap
            self._drop_graphs()
        return ent[0]

    def _scores_dev(self, need: int) -> int:
        """Shared block-score scratch [capacity floats]; grows on demand."""
        ptr, cap = self._qsa_scores
        if need > cap:
            newcap = max(need, cap * 2, 16384)
            new_ptr = self._alloc(newcap * 4, "qsa scores")
            bindings.vram_free(ptr)
            if ptr in self._tracked:
                self._tracked.remove(ptr)
            self._qsa_scores = [new_ptr, newcap]
            self._drop_graphs()
        return self._qsa_scores[0]

    # ---- GR ----
    def _wint8(self, name: str) -> tuple[int, int]:
        """int8 weights + per-32-group f32 scales (dp4a path) -> (ptr, scale_ptr).

        Halves the weight traffic and uses __dp4a (4 int8 MACs per instruction)
        for the instruction-bound wide gemvs. Quantized once per tensor; slabs
        keep peak host memory bounded.
        """
        key = name + "|i8"
        got = self._dev_i8.get(key)
        if got is None:
            flat = self._flat(name)
            g = flat.reshape(-1, 32)
            ng = g.shape[0]
            q = np.empty(ng * 32, dtype=np.int8)
            s = np.empty(ng, dtype=np.float32)
            step = 1 << 20
            for a in range(0, ng, step):
                b = min(ng, a + step)
                gb = g[a:b]
                m = np.abs(gb).max(axis=1)
                sb = np.where(m > 0, m / np.float32(127.0), np.float32(1.0)).astype(np.float32)
                s[a:b] = sb
                q[a * 32:b * 32] = np.clip(np.rint(gb / sb[:, None]), -127, 127).astype(np.int8).ravel()
            qp = self._alloc(q.nbytes, key + "|q")
            bindings.vram_write(qp, q)
            sp = self._alloc(s.nbytes, key + "|s")
            bindings.vram_write(sp, s)
            got = (qp, sp)
            self._dev_i8[key] = got
        return got

    def _gr_read(self, prefix: str, streams: int, inject: bool = True) -> tuple:
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        # ④-a: the site activation buffer is rewritten here, so any cached Q8_1
        # image of it is stale from this point on (next window re-quantises).
        self._act_img.clear()
        xn = self._buf("xn", HC * HID * 4)
        bindings.dev_call("scoreh_hc_norm_dev", streams, self._wdev(prefix + "norm.weight"),
                          xn, HC, HID, c.rms_eps)
        lo = self._buf("lo", c.hc_low_rank * 4)
        if self.fast:   # fused down gemv + silu epilogue (one launch fewer)
            # 2 rows per block: one activation staging serves two rows (bit-
            # identical per-row arithmetic, 1.11x at the 8192x256 HC down shape)
            kern = ("scoreh_gemv_bf16_silu2_dev"
                    if c.hc_low_rank % 2 == 0 and c.hc_low_rank <= 2048
                    else "scoreh_gemv_bf16_silu_dev")
            bindings.dev_call(kern, self._wdev_bf16(prefix + "down.weight"),
                              xn, lo, HC * HID, c.hc_low_rank, 1.0 / HC)
        else:
            lo_pre = self._buf("lo_pre", c.hc_low_rank * 4)
            self._gemv_w(prefix + "down.weight", xn, lo_pre, HC * HID, c.hc_low_rank)
            bindings.dev_call("scoreh_act_dev", lo_pre, lo, c.hc_low_rank, 0, 1.0 / HC)
        gate_pre = self._buf("gate_pre", HC * HID * 4)
        if self._hc_raw_up:
            # HC up as raw Q6_K blocks x f32 activations (gemv_q_dequant): the
            # file's native weights, no activation quantization — precision-
            # neutral vs the f32 path (kernel parity 1.5e-07) and 1.30x faster
            # at the 256x8192 shape (tools/prof_hc_gemv.py)
            self._gemv_w_raw(prefix + "up.weight", lo, gate_pre, c.hc_low_rank,
                             HC * HID, ("Q6_K",))
        else:
            self._gemv_w(prefix + "up.weight", lo, gate_pre, c.hc_low_rank, HC * HID)
        x = self._buf("x", HID * 4)
        # Fused mix+inject (P1 HC fusion): one block replaces the hc_mix launch
        # and the N=hc inject gemv (four latency-bound blocks). x is bit-identical
        # to the split path; inj differs only in summation order (the consumer is
        # the smooth write weight 2*sigmoid(inj/hc); gold gates cover drift).
        if inject:
            inj = self._buf("inj", HC * 4)
            bindings.dev_call("scoreh_hc_mix_inj_dev", xn, gate_pre,
                              self._wdev(prefix + "inject.weight"), x, inj, HC, HID, 1)
            return x, inj
        bindings.dev_call("scoreh_hc_mix_inj_dev", xn, gate_pre, xn, x, x, HC, HID, 0)
        return x, None

    def _gr_read_batch(self, prefix: str, streams2d: int, n_tokens: int,
                       inject: bool = True) -> tuple:
        """Batched HC read for chunked prefill (P1): `n_tokens` contiguous tokens
        (streams2d is [n_tokens][HC*HID]) in ONE launch per stage instead of
        n_tokens * 4 launches. Stages: batched RMSNorm -> NC down gemv (silu) ->
        NC up gemv (Q6_K raw) -> batched fused mix+inject. Every stage is
        bit-identical to n_tokens sequential _gr_read calls (the NC kernels and
        the batch kernels keep the per-(token, element) arithmetic). Returns
        (x2d [n_tokens*HID], inj2d [n_tokens*HC] or None)."""
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        LR = c.hc_low_rank
        # ④-a: the chunked path reuses the same x2d buffer across chunks (and
        # layers) with the SAME per-token pointers, so the Q8_1 image cache must
        # be invalidated here too — otherwise a later layer/token would reuse a
        # stale image and the chunked prefill would diverge (this is the 2200-token
        # QSA regression the cache introduced before this clear was added).
        self._act_img.clear()
        xn2 = self._cbuf(f"xn2_{n_tokens}", n_tokens * HC * HID * 4)
        bindings.dev_call("scoreh_hc_norm_batch_dev", streams2d,
                          self._wdev(prefix + "norm.weight"), xn2, HC, HID,
                          c.rms_eps, n_tokens)
        lo2 = self._cbuf(f"lo2_{n_tokens}", n_tokens * LR * 4)
        gate2 = self._cbuf(f"gate2_{n_tokens}", n_tokens * HC * HID * 4)
        if (self.fast and LR % 2 == 0 and LR <= 2048
                and self._hc_raw_up and LR % 256 == 0):
            # NC down (silu epilogue) + NC up (Q6_K raw), one launch each
            if self._hc_down_tc and (HC * HID) % 32 == 0 and n_tokens >= 16:
                bindings.dev_call("scoreh_gemm_bf16_silu_tc_dev",
                                  self._wdev_bf16(prefix + "down.weight"), xn2, lo2,
                                  HC * HID, LR, n_tokens, 1.0 / HC)
            else:
                bindings.dev_call("scoreh_gemv_bf16_silu2_nc_dev",
                                  self._wdev_bf16(prefix + "down.weight"), xn2, lo2,
                                  HC * HID, LR, 1.0 / HC, n_tokens, HC * HID, LR)
            if (self._use_pgemm_q6 and pgemm.supported("Q6_K") and LR % 256 == 0
                    and self._q6_layer_on(prefix)):
                pgemm.gemm(self._wdev_raw(prefix + "up.weight"), "Q6_K",
                           HC * HID, LR, lo2, n_tokens, gate2)
            else:
                bindings.dev_call("scoreh_gemv_q_nc_dev",
                                  self._wdev_raw(prefix + "up.weight"), lo2, gate2,
                                  LR, HC * HID, bindings.NAME_TYPE["Q6_K"],
                                  n_tokens, LR, HC * HID)
        else:
            # fallback: per-token sequential norm+down+up into the 2d buffers
            # (mix/inject still batched below); correct, no batching win
            for t in range(n_tokens):
                bindings.dev_call("scoreh_hc_norm_dev",
                                  streams2d + t * HC * HID * 4,
                                  self._wdev(prefix + "norm.weight"),
                                  xn2 + t * HC * HID * 4, HC, HID, c.rms_eps)
                self._gemv_w(prefix + "down.weight", xn2 + t * HC * HID * 4,
                             lo2 + t * LR * 4, HC * HID, LR)
                bindings.dev_call("scoreh_act_dev", lo2 + t * LR * 4,
                                  lo2 + t * LR * 4, LR, 0, 1.0 / HC)
                self._gemv_w(prefix + "up.weight", lo2 + t * LR * 4,
                             gate2 + t * HC * HID * 4, LR, HC * HID)
        x2 = self._cbuf(f"x2_{n_tokens}", n_tokens * HID * 4)
        if inject:
            inj2 = self._cbuf(f"inj2_{n_tokens}", n_tokens * HC * 4)
            bindings.dev_call("scoreh_hc_mix_inj_batch_dev", xn2, gate2,
                              self._wdev(prefix + "inject.weight"), x2, inj2,
                              HC, HID, 1, n_tokens)
            return x2, inj2
        bindings.dev_call("scoreh_hc_mix_inj_batch_dev", xn2, gate2, xn2, x2, x2,
                          HC, HID, 0, n_tokens)
        return x2, None

    def _q6_layer_on(self, prefix: str) -> bool:
        """Whether SCOREH_PGEMM_Q6_LAYERS includes this HC-up tensor's layer/kind."""
        if self._q6_layers is None:
            return True
        parts = prefix.split(".")
        if len(parts) == 3 and parts[0] == "blk":
            attn, ffn = self._q6_layers
            try:
                layer = int(parts[1])
            except ValueError:
                return False
            if parts[2] == "hc_attn_":
                return layer in attn or (self._q6_long_extra
                                         and layer in self._q6_extra_layers)
            if parts[2] == "hc_ffn_":
                return layer in ffn or (self._q6_long_extra
                                        and layer in self._q6_extra_layers)
        return False

    def _gr_write(self, streams: int, y: int, inj: int) -> None:
        c = self.cfg
        bindings.dev_call("scoreh_hc_write_inj_dev", streams, y, inj, c.hc_count, c.hidden)

    def _gr_write_batch(self, streams2d: int, y2d: int, inj2d: int, C: int) -> None:
        """The chunk form: one launch for all C tokens instead of one per token.

        Every token's residual update is independent (it reads its own y row and its
        own hc-long inject vector), so batching changes nothing but the launch
        count: 176,000 calls for a 2200-token prefill become ~8,300.
        """
        c = self.cfg
        bindings.dev_call("scoreh_hc_write_inj_nc_dev", streams2d, c.hc_count * c.hidden,
                          y2d, c.hidden, inj2d, c.hc_count, C, c.hc_count, c.hidden)

    # ---- GDN ----
    def _gdn_proj(self, l: int, x: int) -> tuple:
        """The four input projections of a GDN layer (qkv / gate / ssm alpha /
        ssm beta) for one token. Split out so the chunked-prefill path can batch
        them across tokens (_gdn_proj_nc) while the recurrent core stays
        per-token (_gdn_core)."""
        c = self.cfg
        b = f"blk.{l}."
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        qkv = self._buf("gdn_qkv", conv_dim * 4)
        self._gemv_w(b + "attn_qkv.weight", x, qkv, c.hidden, conv_dim)
        z = self._buf("gdn_z", c.gdn_inner * 4)
        self._gemv_w(b + "attn_gate.weight", x, z, c.hidden, c.gdn_inner)
        alpha = self._buf("gdn_alpha", c.gdn_v_heads * 4)
        bindings.dev_call("scoreh_gemv_f32_dev", self._wdev(b + "ssm_alpha.weight"), x,
                          alpha, c.hidden, c.gdn_v_heads)
        beta_raw = self._buf("gdn_beta_raw", c.gdn_v_heads * 4)
        bindings.dev_call("scoreh_gemv_f32_dev", self._wdev(b + "ssm_beta.weight"), x,
                          beta_raw, c.hidden, c.gdn_v_heads)
        return qkv, z, alpha, beta_raw

    def _gdn_core(self, l: int, qkv: int, z: int, alpha: int, beta_raw: int) -> int:
        """One token's whole GDN core: the recurrent part, then ssm_out."""
        c = self.cfg
        b = f"blk.{l}."
        y = self._gdn_pre(l, qkv, z, alpha, beta_raw)
        branch = self._buf("branch", c.hidden * 4)
        self._gemv_w(b + "ssm_out.weight", y, branch, c.gdn_inner, c.hidden)
        return branch

    def _gdn_pre(self, l: int, qkv: int, z: int, alpha: int, beta_raw: int,
                 out: int | None = None) -> int:
        """The recurrent core of a GDN layer for one token, up to and including the
        out-norm: conv -> l2norm -> gates -> state step -> out-norm. The conv ring
        and recurrent state advance per call, so this must run in token order.
        Split out of `_gdn_core` so the chunked prefill can batch the trailing
        `ssm_out` projection across the chunk: it is one of the ~150 trunk GEMVs a
        prefill token issues, each of which re-reads the whole matrix."""
        c = self.cfg
        b = f"blk.{l}."
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        conv_out = self._buf("conv_out", conv_dim * 4)
        hist = self._conv_hist(l)
        bindings.dev_call("scoreh_gdn_conv_dev", hist, qkv, self._wdev(b + "ssm_conv1d.weight"),
                          conv_out, hist, conv_dim, c.conv_kernel)
        qk = c.gdn_state * c.gdn_groups
        q = self._buf("gdn_q", qk * 4)
        bindings.dev_call("scoreh_l2norm_dev", conv_out, q, c.gdn_groups, c.gdn_state,
                          c.rms_eps, float(1.0 / np.sqrt(c.gdn_state)))
        kk = self._buf("gdn_k", qk * 4)
        bindings.dev_call("scoreh_l2norm_dev", conv_out + qk * 4, kk, c.gdn_groups, c.gdn_state,
                          c.rms_eps, 1.0)
        v_ptr = conv_out + 2 * qk * 4
        gexp = self._buf("gdn_gexp", c.gdn_v_heads * 4)
        beta = self._buf("gdn_beta", c.gdn_v_heads * 4)
        bindings.dev_call("scoreh_gdn_gates_dev", alpha, beta_raw,
                          self._wdev(b + "ssm_dt.bias"), self._wdev(b + "ssm_a"),
                          gexp, beta, c.gdn_v_heads)
        state = self._gdn_state(l)
        o = self._buf("gdn_o", c.gdn_v_heads * c.gdn_state * 4)
        if self._gdn_split and c.gdn_state == 128:
            bindings.dev_call("scoreh_gdn_step_split_dev", state, q, kk, v_ptr, gexp, beta, o,
                              c.gdn_v_heads, c.gdn_groups, c.gdn_state)
        else:
            bindings.dev_call("scoreh_gdn_step_dev", state, q, kk, v_ptr, gexp, beta, o,
                              c.gdn_v_heads, c.gdn_groups, c.gdn_state)
        y = self._buf("gdn_y", c.gdn_inner * 4) if out is None else out
        bindings.dev_call("scoreh_gdn_out_norm_dev", o, z, self._wdev(b + "ssm_norm.weight"),
                          y, c.gdn_v_heads, c.gdn_state, c.rms_eps)
        return y

    def _gdn(self, l: int, x: int) -> int:
        return self._gdn_core(l, *self._gdn_proj(l, x))

    def _gdn_conv_chunk(self, l: int, qkv2d: int, C: int) -> int:
        """The GDN convolution for a whole chunk in one launch.

        The ring is what looked sequential: it is just the last `taps-1` rows, so
        staging them in front of the chunk's qkv makes every token's window a slice
        of one buffer, and the new ring is that buffer's tail. Issued once per token
        before this -- 66,000 calls at 21.8 us for a 2200-token prefill.
        """
        c = self.cfg
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        taps = c.conv_kernel
        keep = taps - 1
        hist = self._conv_hist(l)
        ext = self._cbuf(f"gdn_ext_{C}", (keep + C) * conv_dim * 4)
        bindings.dev_call("scoreh_copy_bytes_dev", ext, hist, keep * conv_dim * 4)
        bindings.dev_call("scoreh_copy_bytes_dev", ext + keep * conv_dim * 4,
                          qkv2d, C * conv_dim * 4)
        out2 = self._cbuf(f"gdn_conv_{C}", C * conv_dim * 4)
        bindings.dev_call("scoreh_gdn_conv_nc_dev", ext,
                          self._wdev(f"blk.{l}.ssm_conv1d.weight"), out2, C,
                          conv_dim, taps)
        bindings.dev_call("scoreh_copy_bytes_dev", hist,
                          ext + C * conv_dim * 4, keep * conv_dim * 4)
        return out2

    def _gdn_core_chunk(self, l: int, qkv2d: int, z2d: int, alpha2d: int,
                        beta2d: int, C: int) -> int:
        """A whole chunk's GDN core, with the per-token-independent ops batched.

        conv and the recurrent step stay per token -- the ring and the state advance
        in token order by construction. q/k l2norm, the gates and the out-norm are
        functions of one token's own row, so each is one launch for the chunk instead
        of one per token (264,000 launches for a 2200-token prefill).

        Returns the [C][gdn_inner] post-norm output; the caller batches ssm_out.
        """
        c = self.cfg
        b = f"blk.{l}."
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        qk = c.gdn_state * c.gdn_groups
        conv2 = self._gdn_conv_chunk(l, qkv2d, C)
        q2 = self._cbuf(f"gdn_q_{C}", C * qk * 4)
        bindings.dev_call("scoreh_l2norm_nc_dev", conv2, q2, C * c.gdn_groups,
                          c.gdn_state, conv_dim, c.gdn_groups, c.rms_eps,
                          float(1.0 / np.sqrt(c.gdn_state)))
        k2 = self._cbuf(f"gdn_k_{C}", C * qk * 4)
        bindings.dev_call("scoreh_l2norm_nc_dev", conv2 + qk * 4, k2,
                          C * c.gdn_groups, c.gdn_state, conv_dim, c.gdn_groups,
                          c.rms_eps, 1.0)
        gexp2 = self._cbuf(f"gdn_gexp_{C}", C * c.gdn_v_heads * 4)
        beta2 = self._cbuf(f"gdn_beta_{C}", C * c.gdn_v_heads * 4)
        bindings.dev_call("scoreh_gdn_gates_nc_dev", alpha2d, beta2d,
                          self._wdev(b + "ssm_dt.bias"), self._wdev(b + "ssm_a"),
                          gexp2, beta2, C, c.gdn_v_heads)
        o2 = self._cbuf(f"gdn_o_{C}", C * c.gdn_v_heads * c.gdn_state * 4)
        state = self._gdn_state(l)
        # One persistent launch for the whole chunk on the split path (S == 128):
        # the per-token loop below re-reads and re-writes the full 2MB state per
        # layer per token, and at 30 layers x 512 tokens that is 15,360 launches
        # and 30GB of state traffic per chunk. The scan keeps each CTA's 32-row
        # slice in registers across the C tokens; q/k/v/gates are staged per token
        # in the same order, and the 4-partial mred/ored reduction is unchanged,
        # so the output is bit-identical. Small chunks and --no-gdn-split keep
        # the per-token loop.
        if self._gdn_scan and self._gdn_split and c.gdn_state == 128 and C >= 64:
            bindings.dev_call("scoreh_gdn_scan_split_dev", state, q2, k2,
                              conv2 + 2 * qk * 4, gexp2, beta2, o2,
                              C, c.gdn_v_heads, c.gdn_groups)
        else:
            for i in range(C):
                if self._gdn_split and c.gdn_state == 128:
                    bindings.dev_call("scoreh_gdn_step_split_dev", state,
                                      q2 + i * qk * 4, k2 + i * qk * 4,
                                      conv2 + i * conv_dim * 4 + 2 * qk * 4,
                                      gexp2 + i * c.gdn_v_heads * 4,
                                      beta2 + i * c.gdn_v_heads * 4,
                                      o2 + i * c.gdn_v_heads * c.gdn_state * 4,
                                      c.gdn_v_heads, c.gdn_groups, c.gdn_state)
                else:
                    bindings.dev_call("scoreh_gdn_step_dev", state,
                                      q2 + i * qk * 4, k2 + i * qk * 4,
                                      conv2 + i * conv_dim * 4 + 2 * qk * 4,
                                      gexp2 + i * c.gdn_v_heads * 4,
                                      beta2 + i * c.gdn_v_heads * 4,
                                      o2 + i * c.gdn_v_heads * c.gdn_state * 4,
                                      c.gdn_v_heads, c.gdn_groups, c.gdn_state)
        y2 = self._cbuf(f"gdn_y_{C}", C * c.gdn_inner * 4)
        bindings.dev_call("scoreh_gdn_out_norm_nc_dev", o2, z2d,
                          self._wdev(b + "ssm_norm.weight"), y2,
                          C * c.gdn_v_heads, c.gdn_state, c.rms_eps)
        return y2

    def _gdn_proj_nc(self, l: int, x2d: int, n_tokens: int) -> tuple:
        """Batched GDN input projections (P1): the four projections for
        `n_tokens` contiguous tokens (x2d is [n_tokens][hidden]) in NC calls —
        one weight read per projection instead of n_tokens. qkv/gate go through
        the mmvq NC kernel when the trunk is on the mmvq path (else per-token
        fallback); alpha/beta use the f32 block NC kernel (N = v_heads, small).
        Returns (qkv2d, z2d, alpha2d, beta2d), each [n_tokens][out]."""
        c = self.cfg
        b = f"blk.{l}."
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        qkv2 = self._cbuf(f"gdn_qkv2_{n_tokens}", n_tokens * conv_dim * 4)
        z2 = self._cbuf(f"gdn_z2_{n_tokens}", n_tokens * c.gdn_inner * 4)
        alpha2 = self._cbuf(f"gdn_alpha2_{n_tokens}", n_tokens * c.gdn_v_heads * 4)
        beta2 = self._cbuf(f"gdn_beta2_{n_tokens}", n_tokens * c.gdn_v_heads * 4)
        if self._mmvq_trunk and _is_bf16(b + "attn_qkv.weight"):
            self._gemv_w_mmvq_nc(b + "attn_qkv.weight", x2d, qkv2,
                                 c.hidden, conv_dim, n_tokens)
            self._gemv_w_mmvq_nc(b + "attn_gate.weight", x2d, z2,
                                 c.hidden, c.gdn_inner, n_tokens)
        else:
            for t in range(n_tokens):
                self._gemv_w(b + "attn_qkv.weight", x2d + t * c.hidden * 4,
                             qkv2 + t * conv_dim * 4, c.hidden, conv_dim)
                self._gemv_w(b + "attn_gate.weight", x2d + t * c.hidden * 4,
                             z2 + t * c.gdn_inner * 4, c.hidden, c.gdn_inner)
        if (self._gdn_ab_tf32 and c.hidden % 32 == 0 and n_tokens >= 16
                and c.gdn_v_heads > 0):
            bindings.dev_call("scoreh_gemm_tf32_dev",
                              self._wdev(b + "ssm_alpha.weight"), x2d, alpha2,
                              c.hidden, c.gdn_v_heads, n_tokens)
            bindings.dev_call("scoreh_gemm_tf32_dev",
                              self._wdev(b + "ssm_beta.weight"), x2d, beta2,
                              c.hidden, c.gdn_v_heads, n_tokens)
        else:
            bindings.dev_call("scoreh_gemv_f32_block_nc_dev", self._wdev(b + "ssm_alpha.weight"),
                              x2d, alpha2, c.hidden, c.gdn_v_heads, n_tokens,
                              c.hidden, c.gdn_v_heads)
            bindings.dev_call("scoreh_gemv_f32_block_nc_dev", self._wdev(b + "ssm_beta.weight"),
                              x2d, beta2, c.hidden, c.gdn_v_heads, n_tokens,
                              c.hidden, c.gdn_v_heads)
        return qkv2, z2, alpha2, beta2


    # ---- attention ----
    def _attn(self, l: int, x: int, rope: tuple[int, int] | None = None) -> int:
        """One token: q/k/v projections, the attention tail, output projection.

        `rope` is this token's (cos, sin); the chunked prefill passes a row of its
        per-chunk block, everything else lets the position pick it."""
        c = self.cfg
        b = f"blk.{l}."
        NH, NKV, HD = c.n_head, c.n_head_kv, c.head_dim
        qkv_gate = self._buf("attn_qkv_gate", NH * 2 * HD * 4)
        self._gemv_w(b + "attn_q.weight", x, qkv_gate, c.hidden, NH * 2 * HD)
        k_out = self._buf("attn_k_out", NKV * HD * 4)
        self._gemv_w(b + "attn_k.weight", x, k_out, c.hidden, NKV * HD)
        v_out = self._buf("attn_v_out", NKV * HD * 4)
        self._gemv_w(b + "attn_v.weight", x, v_out, c.hidden, NKV * HD)
        if self._graph_mode:
            # rope is precomputed per-token by forward_graph (the host write is
            # a sync memcpy -> stays outside the graph); same buffers _rope_dev uses
            cd = self._buf("rope_cos", c.rope_dim * 4)
            sd = self._buf("rope_sin", c.rope_dim * 4)
        elif rope is not None:
            cd, sd = rope
        else:
            cd, sd = self._rope_dev(self.t)
        gated = self._attn_head(l, x, qkv_gate, k_out, v_out, cd, sd)
        branch = self._buf("branch", c.hidden * 4)
        self._gemv_w(b + "attn_output.weight", gated, branch, NH * HD, c.hidden)
        return branch

    def _attn_chunk(self, l: int, x2d: int, C: int, t0: int,
                    rope: tuple[int, int, int], exact: bool = False) -> int:
        """A whole chunk's attention layer with the four projections batched.

        `_attn` runs per token, so it reads each attention weight matrix once PER
        TOKEN; q/k/v/output are 4 of the ~150 trunk GEMVs a prefill token issues
        and the quantized trunk matvecs are the largest single item of prefill GPU
        time (23%, docs/REFERENCE_PIPELINE_PLAN.md). One NC GEMV per projection
        reads each matrix once for the chunk, and `_attn_head` — the part that
        genuinely has to run in token order — is unchanged.

        `exact=True` runs the attention tail through the per-token `_attn_head`
        (single-token norm_rope + attention_h) instead of the batched online-softmax
        kernels.  The batched kernels are NOT bit-identical to the per-token ones
        (online-softmax rescaling / 128-vs-256 thread reduction trees: measured
        ~1e-6 on the hidden state, enough to flip expert routes at near ties); every
        other chunk stage is bit-identical.  The engine's short-prompt chunked
        prefill sets exact=True, so its output equals the per-token prefill exactly.

        Returns the chunk's output-projection rows, `C*hidden` floats.
        """
        c = self.cfg
        b = f"blk.{l}."
        NH, NKV, HD = c.n_head, c.n_head_kv, c.head_dim
        qkv2 = self._cbuf(f"ac_qkv_{C}", C * NH * 2 * HD * 4)
        self._gemv_w_nc(b + "attn_q.weight", x2d, qkv2, c.hidden, NH * 2 * HD, C)
        k2 = self._cbuf(f"ac_k_{C}", C * NKV * HD * 4)
        self._gemv_w_nc(b + "attn_k.weight", x2d, k2, c.hidden, NKV * HD, C)
        v2 = self._cbuf(f"ac_v_{C}", C * NKV * HD * 4)
        self._gemv_w_nc(b + "attn_v.weight", x2d, v2, c.hidden, NKV * HD, C)
        gated2 = self._cbuf(f"ac_gated_{C}", C * NH * HD * 4)
        qn2 = kn2 = 0
        if not exact:
            # q/k RMSNorm+RoPE for the whole chunk in one launch each (45,520 calls for
            # a 2200-token prefill otherwise): the cos/sin block already holds one row
            # per token, so only the strides differ from the per-token call.  Not used
            # in exact mode (which needs the single-token reduction order).
            qn2 = self._cbuf(f"ac_qn_{C}", C * NH * HD * 4)
            bindings.dev_call("scoreh_norm_rope_nc_dev", qkv2,
                              self._wdev(b + "attn_q_norm.weight"), rope[0], rope[1],
                              qn2, C * NH, HD, 2 * HD, NH * 2 * HD, rope[2] // 4, NH,
                              c.rope_dim, c.rms_eps, 1)
            kn2 = self._cbuf(f"ac_kn_{C}", C * NKV * HD * 4)
            bindings.dev_call("scoreh_norm_rope_nc_dev", k2,
                              self._wdev(b + "attn_k_norm.weight"), rope[0], rope[1],
                              kn2, C * NKV, HD, HD, NKV * HD, rope[2] // 4, NKV,
                              c.rope_dim, c.rms_eps, 1)
        # QSA's two indexer projections are per-token matvecs in `_attn_head`.
        # Once the chunk reaches past the dense window, every token would read
        # the same 4 MB + 1 MB f32 weights: batch them across the chunk here
        # (one weight read per chunk) and pass the rows into `_attn_head`.
        pre_iq = pre_ik = 0
        ih, idim = c.idx_heads, c.idx_head_dim
        # Sparse chunks need both indexer projections (q for scoring, k for the
        # block table); dense chunks need only idx_k, so the blocks of the dense
        # window exist when a later sparse chunk scores every complete block.
        sparse_proj = (not exact and not self._force_dense
                       and t0 + C > c.idx_top_k)
        dense_proj = (self._qsa_dense_pool and not self._force_dense
                      and t0 < c.idx_top_k)
        if sparse_proj or dense_proj:
            pre_ik = self._cbuf(f"ac_ik_{C}", C * idim * 4)
            self._gemv_w_nc(b + "indexer.k_proj.weight", x2d, pre_ik,
                            c.hidden, idim, C)
        if sparse_proj:
            pre_iq = self._cbuf(f"ac_iq_{C}", C * ih * idim * 4)
            self._gemv_w_nc(b + "indexer.q_proj.weight", x2d, pre_iq,
                            c.hidden, ih * idim, C)
        dense_gpu_limit = min(c.idx_top_k, self._kv_resident) if self._kv_offload else c.idx_top_k
        cr = c.idx_compress_ratio
        kmax = c.idx_top_k // cr if cr > 0 else 0
        # P0: the whole chunk is past the dense window -> run the indexer for
        # every token (scores into a chunk buffer), select all queries in ONE
        # block-per-query launch (chunk-wise merge past QSA_TOPK_CAP blocks),
        # then run the unchanged per-token attention remainder. Token order,
        # the indexer state and the selection (same sort, same tie-break) are
        # the same as the per-token path, so this is bit-identical.
        qsa_batch = qsa_batch_eligible(c, C, t0, exact, self._force_dense)
        qsa_ibatch = self._qsa_idx_batch and qsa_index_batch_eligible(
            c, C, t0, exact, self._force_dense, self._kv_f16)
        if not exact and self._kv_f16 and t0 + C <= dense_gpu_limit:
            # Batched prompt attention: store the rows first (the kernel reads them), then
            # one kernel scores all C queries against the KV prefix, then the per-token
            # output gate. Replaces C attention calls per layer.
            # One store per matrix per layer: the destination rows are consecutive and the
            # source is the chunk's contiguous [C][nkv_hd] buffer (2 launches, not 2C).
            rb = self._kv_row_bytes(NKV * HD)
            # The batched store writes C consecutive rows starting at t0, so capacity must cover
            # t0 + C - 1 -- a resume starts at an arbitrary t0, not a multiple of the chunk size.
            self._kv_slot(l, t0 + C - 1)
            k0, v0 = self._kv_slot(l, t0)
            bindings.dev_call("scoreh_kv_store_nc_dev", k0, kn2, NKV * HD, rb, C, 1)
            bindings.dev_call("scoreh_kv_store_nc_dev", v0, v2, NKV * HD, rb, C, 1)
            attn2 = self._cbuf(f"ac_attn_{C}", C * NH * HD * 4)
            bindings.dev_call("scoreh_attention_batch_h_dev", qn2, self._kv[l][0],
                              self._kv[l][1], attn2, t0, C, NH, NKV, HD,
                              float(HD) ** -0.5)
            bindings.dev_call("scoreh_gate_mul_nc_dev", attn2, qkv2, gated2, C,
                              NH, HD, 2 * HD)
            if self._qsa_dense_pool and pre_ik:
                self._qsa_dense_batch(l, pre_ik, C, t0)
        elif qsa_batch:
            n_max = (t0 + C) // cr
            # Grow the indexer tables once for the chunk: the indexer then only
            # launches kernels (no allocation / host table write inside it).
            self._block_k(l, n_max)
            cbd, sbd = self._ensure_rope_blk_tab(n_max)
            ac_scores = self._cbuf(f"ac_scores_{C}", C * n_max * 4)
            ac_sel = self._cbuf(f"ac_sel_{C}", C * kmax * 4)
            if qsa_ibatch:
                self._qsa_index_batch(l, pre_iq, pre_ik, cbd, sbd, ac_scores,
                                      C, t0, n_max, rope, cr)
                self.t = t0 + C - 1
            else:
                self._idx_window(l)
                for i in range(C):
                    self.t = t0 + i
                    cd, sd = rope[0] + i * rope[2], rope[1] + i * rope[2]
                    self._qsa_index_step(
                        l, pre_iq + i * ih * idim * 4, pre_ik + i * idim * 4,
                        cd, sd, ac_scores + i * n_max * 4, self.t + 1)
            if n_max <= QSA_TOPK_CAP:
                bindings.dev_call("scoreh_qsa_topk_batch_dev", ac_scores, ac_sel,
                                  C, n_max, kmax, t0 + 1, cr, kmax, n_max)
            else:
                # Long chunk: 8192-block chunk top-k + candidate-union merge,
                # still one persistent launch per round across all queries.
                # The selection contract (same set/order/tie-break as the
                # per-token kernel) is unchanged, so the gather/attention
                # remainder below is untouched.
                bindings.dev_call("scoreh_qsa_topk_batch_long_dev", ac_scores, ac_sel,
                                  C, n_max, kmax, t0 + 1, cr, kmax, n_max)
            # rc253: the reference selection always forces the current token's
            # own block in.  For aligned queries (T % cr == 0) the own block is
            # the last complete block, which pure top-k can drop; the kernel
            # replaces the lowest-ranked selected entry with it (or leaves the
            # row alone when it was already selected).  Misaligned queries
            # already attend their partial own block through the tail cells, so
            # they are unchanged.
            bindings.dev_call("scoreh_qsa_topk_force_own_dev", ac_sel, C, kmax,
                              t0 + 1, cr, kmax, n_max)
            if self._qsa_p1 and qsa_prompt_eligible(
                    c, C, t0, exact, self._force_dense, self._kv_f16,
                    self._kv_offload, self._kv_resident) and (
                    not (self._kv_offload and t0 + C > self._kv_resident)
                    or self._qsa_tiered_allowed):
                # P1: store the chunk's K/V first (every query only reads rows
                # below its own T, so this is causally identical to the old
                # per-token store-then-attend order), then one kernel computes
                # all C queries' selected-block + tail attention directly from
                # the KV: no Kg/Vg materialisation and each K/V row is read once
                # for the 8 GQA query heads. The gate matches the dense chunk
                # path.
                nkv_hd = NKV * HD
                rb = self._kv_row_bytes(nkv_hd)
                W = self._kv_resident
                # Tiered: this batch store pushes the ring past its size, so the
                # ring ends up holding [t0+C-W, t0+C) and earlier rows must come
                # from the host mirror. All host-needed rows are below t0
                # (C <= W), so mirror them before the store overwrites a slot.
                tiered = self._kv_offload and t0 + C > W
                he = None
                if tiered:
                    end = t0 + C - W
                    self._kv_host_mirror_to(end)
                    he = self._kv_host_ensure(l, end - 1)
                self._kv_slot(l, t0 + C - 1)
                # The batch store can wrap inside the chunk when offloaded
                # (crossing W, or t0 off a W boundary); qsa_store_segments splits
                # it into at most two runs, the second at slot 0.
                kbase, vbase = self._kv[l][0], self._kv[l][1]
                for slot, src_row, cnt in qsa_store_segments(t0, C, self._kv_offload, W):
                    bindings.dev_call("scoreh_kv_store_nc_dev", kbase + slot * rb,
                                      kn2 + src_row * nkv_hd * 4, nkv_hd, rb, cnt, 1)
                    bindings.dev_call("scoreh_kv_store_nc_dev", vbase + slot * rb,
                                      v2 + src_row * nkv_hd * 4, nkv_hd, rb, cnt, 1)
                attn2 = self._cbuf(f"ac_attn_{C}", C * NH * HD * 4)
                if tiered and self._qsa_stage:
                    # One linear H2D per layer/chunk of rows [0, end): for 64K
                    # that is <=32K rows (64 MiB K+V) instead of P1's random
                    # host reads of ~1.2 TiB per layer across the chunk.
                    need = end * rb
                    if self._bufsize.get("qsa_stage_k", 0) < need:
                        bindings.sync()
                    sk = self._buf("qsa_stage_k", need)
                    sv = self._buf("qsa_stage_v", need)
                    bindings.vram_write(sk, he["k"][:need])
                    bindings.vram_write(sv, he["v"][:need])
                    bindings.dev_call("scoreh_qsa_prompt_attn_staged_h_dev", qn2,
                                      self._kv[l][0], self._kv[l][1],
                                      sk, sv, ac_sel, attn2, t0, C,
                                      NH, NKV, HD, float(HD) ** -0.5, cr, kmax, W)
                elif tiered:
                    bindings.dev_call("scoreh_qsa_prompt_attn_tiered_h_dev", qn2,
                                      self._kv[l][0], self._kv[l][1],
                                      he["kd"], he["vd"], ac_sel, attn2, t0, C,
                                      NH, NKV, HD, float(HD) ** -0.5, cr, kmax, W)
                else:
                    bindings.dev_call("scoreh_qsa_prompt_attn_h_dev", qn2,
                                      self._kv[l][0], self._kv[l][1], ac_sel, attn2,
                                      t0, C, NH, NKV, HD, float(HD) ** -0.5, cr, kmax)
                bindings.dev_call("scoreh_gate_mul_nc_dev", attn2, qkv2, gated2, C,
                                  NH, HD, 2 * HD)
                self.t = t0 + C - 1
            else:
                for i in range(C):
                    self.t = t0 + i
                    T = self.t + 1
                    n_complete = T // cr
                    cd, sd = rope[0] + i * rope[2], rope[1] + i * rope[2]
                    self._attn_head(l, x2d + i * c.hidden * 4,
                                    qn2 + i * NH * HD * 4, kn2 + i * NKV * HD * 4,
                                    v2 + i * NKV * HD * 4, cd, sd,
                                    gated2 + i * NH * HD * 4, pre_normed=True,
                                    gate_src=qkv2 + i * NH * 2 * HD * 4,
                                    sel_override=(ac_sel + i * kmax * 4,
                                                  min(kmax, n_complete), n_complete))
        else:
            # The store stays per token: token i+1's attention reads the row token i
            # just wrote, so it cannot be deferred to the end of the chunk.
            for i in range(C):
                self.t = t0 + i
                cd, sd = rope[0] + i * rope[2], rope[1] + i * rope[2]
                if exact:
                    self._attn_head(l, x2d + i * c.hidden * 4,
                                    qkv2 + i * NH * 2 * HD * 4,
                                    k2 + i * NKV * HD * 4,
                                    v2 + i * NKV * HD * 4, cd, sd,
                                    gated2 + i * NH * HD * 4,
                                    pre_ik=(pre_ik + i * idim * 4) if pre_ik else None)
                else:
                    self._attn_head(l, x2d + i * c.hidden * 4,
                                    qn2 + i * NH * HD * 4, kn2 + i * NKV * HD * 4,
                                    v2 + i * NKV * HD * 4, cd, sd,
                                    gated2 + i * NH * HD * 4, pre_normed=True,
                                    gate_src=qkv2 + i * NH * 2 * HD * 4,
                                    pre_iq=(pre_iq + i * ih * idim * 4) if pre_iq else None,
                                    pre_ik=(pre_ik + i * idim * 4) if pre_ik else None)
        branch2 = self._cbuf(f"ac_branch_{C}", C * c.hidden * 4)
        self._gemv_w_nc(b + "attn_output.weight", gated2, branch2, NH * HD, c.hidden, C)
        return branch2

    def _qsa_index_step(self, l: int, iq_raw: int, ik_raw: int, cd: int, sd: int,
                        scores: int, T: int, qp: int = 0) -> None:
        """One token's QSA indexer: idx_q norm/RoPE, raw idx_k store, block pool
        when a block completes, and the block-score kernel into `scores`.

        Shared by `_attn_head` and the chunked batch-top-k path so both produce
        identical scores for identical state; the top-k stays with the caller.
        """
        c = self.cfg
        b = f"blk.{l}."
        IH, ID, cr = c.idx_heads, c.idx_head_dim, c.idx_compress_ratio
        # idx_q: RMSNorm(1+w) + partial RoPE at pos t (cd/sd already at t)
        iq_buf = self._buf("qsa_iq", IH * ID * 4)
        bindings.dev_call("scoreh_norm_rope_dev", iq_raw, self._wdev(b + "indexer.q_norm.weight"),
                          cd, sd, iq_buf, IH, ID, ID, c.rope_dim, c.rms_eps, 1)
        # idx_k: stored RAW into the rolling window at slot t % cr
        win = self._idx_window(l)
        if qp:
            # captured: the slot offset (T-1) % cr must come from the device
            bindings.dev_call("scoreh_idxwin_store_dev", win, qp, ik_raw, ID, cr)
        else:
            bindings.dev_call("scoreh_kv_append_dev", win + ((T - 1) % cr) * ID * 4,
                              ik_raw, 0, ID)
        n_complete = T // cr
        # When capturing, the node must ALWAYS be recorded (the kernel returns
        # early by itself when T % cr != 0); a host-side condition would leave the
        # pool out of the captured sequence, so no block would ever be pooled and
        # the block keys would stay whatever they were.
        if qp or T % cr == 0:  # a block of cr keys just completed -> pool it
            blk = self._block_k(l, n_complete)
            # the block-start angle depends only on the block index: one table,
            # no per-block host write (that was 39% of a 4k prefill's wall)
            cbd, sbd = self._ensure_rope_blk_tab(n_complete)
            bindings.dev_call("scoreh_qsa_pool_dev", win,
                              self._wdev(b + "indexer.k_norm.weight"), cbd, sbd,
                              blk, n_complete - 1, ID, cr, c.rope_dim, c.rms_eps, qp)
        blk = self._block_k(l, n_complete)
        bindings.dev_call("scoreh_qsa_score_dev", blk, iq_buf, scores,
                          n_complete, IH, ID, float(ID) ** -0.5, qp)

    def _qsa_index_batch(self, l: int, iq_raw: int, ik_raw: int, cbd: int, sbd: int,
                         scores: int, C: int, t0: int, n_max: int,
                         rope: tuple[int, int, int], cr: int) -> None:
        """Whole-chunk QSA indexer for the full-sparse f16 P0 path, five launches.

        Replaces C calls to `_qsa_index_step`: idx_q RMSNorm+RoPE for all C*IH
        rows (`norm_rope_nc`, same per-row arithmetic), one raw idx_k store for the
        chunk into `_idx_raw`, one pool launch for every block that completes in
        the chunk, one score launch for all C queries, and the save of the last cr
        raw rows as the rolling window.  This is equivalent to the token loop:
        every block completed at or before a query's token is pooled before that
        query is scored, and the score kernel's per-query
        n = min(n_max, (t0 + 1 + q) // cr) keeps blocks completed by later tokens
        out of earlier queries' rows.  The window and pooled-block state afterwards
        are identical to the per-token path.  `cbd` / `sbd` are the block-start
        RoPE tables for blocks 0..n_max-1; `iq_raw` / `ik_raw` are the chunk's
        indexer projections (`pre_iq`, `pre_ik`), rows in token order.
        """
        c = self.cfg
        b = f"blk.{l}."
        IH, ID = c.idx_heads, c.idx_head_dim
        win = self._idx_raw_reserve(l, C)
        p0 = t0 % cr
        n_before = t0 // cr
        iqn = self._cbuf(f"ac_iqn_{C}", C * IH * ID * 4)
        # idx_q: RMSNorm(1+w) + RoPE at each token's position, rows [C][IH].
        bindings.dev_call("scoreh_norm_rope_nc_dev", iq_raw,
                          self._wdev(b + "indexer.q_norm.weight"), rope[0], rope[1],
                          iqn, C * IH, ID, ID, IH * ID, rope[2] // 4, IH,
                          c.rope_dim, c.rms_eps, 1)
        # Raw idx_k rows land after the retained p0 window slots, so the blocks
        # that complete in the chunk are contiguous at rows j*cr.
        bindings.dev_call("scoreh_kv_store_nc_dev", win + p0 * ID * 4, ik_raw,
                          ID, ID * 4, C, 0)
        blk = self._block_k(l, n_max)
        bindings.dev_call("scoreh_qsa_pool_batch_dev", win,
                          self._wdev(b + "indexer.k_norm.weight"), cbd, sbd,
                          blk, n_before, n_max - n_before, ID, cr, c.rope_dim,
                          c.rms_eps)
        bindings.dev_call("scoreh_qsa_score_batch_dev", blk, iqn, scores,
                          t0 + 1, C, n_max, cr, IH, ID, float(ID) ** -0.5)
        bindings.dev_call("scoreh_qsa_idxwin_save_dev", win, ik_raw, C, ID, cr,
                          (p0 + C) % cr)

    def _qsa_dense_step(self, l: int, ik_raw: int, T: int) -> None:
        """Dense-window token: store its RAW idx_k into the rolling window and
        pool the block when it completes.

        This is the indexer state half of `_qsa_index_step` with the same pool
        call (raw window -> mean/RMSNorm/block-start RoPE); the dense path never
        consumes idx_q or block scores, so those are skipped. It makes the
        dense-window blocks real before a later sparse top-k can select them.
        """
        c = self.cfg
        b = f"blk.{l}."
        ID, cr = c.idx_head_dim, c.idx_compress_ratio
        win = self._idx_window(l)
        bindings.dev_call("scoreh_kv_append_dev", win + ((T - 1) % cr) * ID * 4,
                          ik_raw, 0, ID)
        if T % cr == 0:
            n_complete = T // cr
            blk = self._block_k(l, n_complete)
            cbd, sbd = self._ensure_rope_blk_tab(n_complete)
            bindings.dev_call("scoreh_qsa_pool_dev", win,
                              self._wdev(b + "indexer.k_norm.weight"), cbd, sbd,
                              blk, n_complete - 1, ID, cr, c.rope_dim, c.rms_eps, 0)

    def _qsa_dense_step_dev(self, l: int, ik_raw: int) -> None:
        """Captured dense decode: the same store+pool as `_qsa_dense_step`, with
        the slot and block index read from the device `qp` (pos_dev) so the
        recorded graph replays at any dense position. All buffers are prepared
        before capture by `_qsa_dense_prepare`."""
        c = self.cfg
        b = f"blk.{l}."
        ID, cr = c.idx_head_dim, c.idx_compress_ratio
        n_cap = max(1, c.idx_top_k // cr)
        win = self._idx_window(l)
        blk = self._block_k(l, n_cap)
        cbd, sbd = self._ensure_rope_blk_tab(n_cap)
        qp = self._dense_qp
        bindings.dev_call("scoreh_idxwin_store_dev", win, qp, ik_raw, ID, cr)
        bindings.dev_call("scoreh_qsa_pool_dev", win,
                          self._wdev(b + "indexer.k_norm.weight"), cbd, sbd,
                          blk, 0, ID, cr, c.rope_dim, c.rms_eps, qp)

    def _qsa_dense_batch(self, l: int, ik_raw: int, C: int, t0: int) -> None:
        """Dense-only chunk: store the C raw idx_k rows and pool every block that
        completes in it, with the same batch kernels/layout as
        `_qsa_index_batch` (retained window slots [0, p0) followed by the chunk
        rows at [p0, p0+C)). `C < cr` uses the per-token path because the batch
        window save needs C >= cr."""
        c = self.cfg
        b = f"blk.{l}."
        ID, cr = c.idx_head_dim, c.idx_compress_ratio
        if C < cr:
            for i in range(C):
                self._qsa_dense_step(l, ik_raw + i * ID * 4, t0 + i + 1)
            return
        n_before = t0 // cr
        n_after = (t0 + C) // cr
        win = self._idx_raw_reserve(l, C)
        p0 = t0 % cr
        bindings.dev_call("scoreh_kv_store_nc_dev", win + p0 * ID * 4, ik_raw,
                          ID, ID * 4, C, 0)
        if n_after > n_before:
            blk = self._block_k(l, n_after)
            cbd, sbd = self._ensure_rope_blk_tab(n_after)
            bindings.dev_call("scoreh_qsa_pool_batch_dev", win,
                              self._wdev(b + "indexer.k_norm.weight"), cbd, sbd,
                              blk, n_before, n_after - n_before, ID, cr,
                              c.rope_dim, c.rms_eps)
        bindings.dev_call("scoreh_qsa_idxwin_save_dev", win, ik_raw, C, ID, cr,
                          (p0 + C) % cr)

    def _qsa_dense_prepare(self) -> None:
        """Preallocate every buffer the captured dense graph writes for the
        indexer: raw window, pooled block table and block-start RoPE table per
        attention layer, the device `qp`, and the per-token idx_k scratch.
        cudaMalloc is illegal while a stream is capturing, so this must run
        before `_capture` (the one-time dense warm-up already loaded the
        indexer weights)."""
        c = self.cfg
        cr = c.idx_compress_ratio
        n_cap = max(1, c.idx_top_k // cr)
        if self._dense_qp == 0:
            self._dense_qp = self._alloc(5 * 4, "qsa dense qp")
            bindings.vram_write(self._dense_qp, np.zeros(5, dtype=np.int32))
        self._buf("qsa_ik_dense", c.idx_head_dim * 4)
        for l in range(c.n_layers):
            if c.recurrent[l]:
                continue
            self._idx_window(l)
            self._block_k(l, n_cap)
            # the captured pool launch needs k_norm even on the early-return
            # tokens (T % cr != 0); a one-token warm-up forward never pools
            self._wdev(f"blk.{l}.indexer.k_norm.weight")
        self._ensure_rope_blk_tab(n_cap)

    def _qsa_dense_token(self, l: int, x: int, pre_ik: int | None, T: int) -> None:
        """Dense-window token hook for `_attn_head`: compute idx_k (a chunk
        projection row when the caller precomputed one), then store+pool it.
        Dense attention never reads the indexer; this only fills block keys for
        the later sparse path."""
        c = self.cfg
        ID = c.idx_head_dim
        ik_raw = pre_ik if pre_ik is not None else self._buf("qsa_ik_dense", ID * 4)
        if pre_ik is None:
            self._gemv_w(f"blk.{l}.indexer.k_proj.weight", x, ik_raw, c.hidden, ID)
        if self._graph_mode:
            self._qsa_dense_step_dev(l, ik_raw)
        else:
            self._qsa_dense_step(l, ik_raw, T)

    def _attn_head(self, l: int, x: int, qkv_gate: int, k_out: int, v_out: int,
                   cd: int, sd: int, out: int | None = None,
                   store: bool = True, pre_normed: bool = False,
                   gate_src: int | None = None,
                   pre_iq: int | None = None,
                   pre_ik: int | None = None,
                   sel_override: tuple[int, int, int] | None = None) -> int:
        """Everything after one token's q/k/v projections, i.e. the part that must
        stay in token order: q/k RMSNorm+RoPE, the KV store, dense or QSA
        attention, and the output gate. Split out of `_attn` so the chunked
        prefill can batch the projections without a second copy of the tail; `x`
        is only needed by the QSA indexer.

        `sel_override=(sel_row, n_sel, n_complete)` is the chunked batch-top-k
        path's contract: skip the indexer and the per-token top-k, and gather the
        pre-selected block row instead. The rest of the tail is unchanged."""
        c = self.cfg
        b = f"blk.{l}."
        NH, NKV, HD = c.n_head, c.n_head_kv, c.head_dim
        nkv_hd = NKV * HD          # both the QSA gather and the q8 attention need it
        if pre_normed:
            # the chunk already normed+rotated every token's q and k in one launch
            q_buf, k_buf = qkv_gate, k_out
        else:
            q_buf = self._buf("attn_q_buf", NH * HD * 4)
            bindings.dev_call("scoreh_norm_rope_dev", qkv_gate,
                              self._wdev(b + "attn_q_norm.weight"),
                              cd, sd, q_buf, NH, HD, 2 * HD, c.rope_dim, c.rms_eps, 1)
            k_buf = self._buf("attn_k_buf", NKV * HD * 4)
            bindings.dev_call("scoreh_norm_rope_dev", k_out,
                              self._wdev(b + "attn_k_norm.weight"),
                              cd, sd, k_buf, NKV, HD, HD, c.rope_dim, c.rms_eps, 1)
        T = self.t + 1
        qp = self._qp_active   # non-zero only inside the captured sparse decode step;
                               # NULL keeps the eager host-scalar path unchanged
        # Device-position stores are single-base (base + *pos_dev * row_bytes), so
        # under host offload they are only valid inside the GPU ring. Both decode
        # graphs replay only while T <= _kv_resident (dense: t < idx_top_k; sparse:
        # T <= min(W, 32768)); anything else takes the explicit-slot path.
        use_dev_pos = self._dev_pos and (not self._kv_offload
                                         or self.t < self._kv_resident)
        if store and self._kv_offload and not use_dev_pos:
            # Copy rows about to be evicted from the GPU ring before this store
            # overwrites them. Batched; no per-token mapped-host writes.
            self._kv_host_catchup(self.t)
        if not store:
            pass          # the chunk stores all C rows at once (kv_store_nc)
        elif use_dev_pos:
            self._kv_slot(l, 0)   # ensure KV[l] allocated at fixed cap (stable base)
            app_pos = ("scoreh_kv_append_pos_q8_dev" if self._kv_q8
                       else ("scoreh_kv_append_pos_h_dev" if self._kv_f16
                             else "scoreh_kv_append_pos_dev"))
            bindings.dev_call(app_pos, self._kv[l][0], self._pos_dev, k_buf, NKV * HD)
            bindings.dev_call(app_pos, self._kv[l][1], self._pos_dev, v_out, NKV * HD)
        else:
            k_slot, v_slot = self._kv_slot(l, self.t)
            if self._kv_q8:
                bindings.dev_call("scoreh_kv_append_q8_dev", k_slot, k_buf, 0, NKV * HD)
                bindings.dev_call("scoreh_kv_append_q8_dev", v_slot, v_out, 0, NKV * HD)
            else:
                # Same slot, but a kernel instead of a 2 KB cudaMemcpyAsync: that
                # copy measured 54 us a call and 2.47 s of host time for 2200
                # tokens, because a copy this small cannot amortise the copy engine.
                fmt = 1 if self._kv_f16 else 0
                rb = self._kv_row_bytes(NKV * HD)
                bindings.dev_call("scoreh_kv_store_nc_dev", k_slot, k_buf, NKV * HD, rb, 1, fmt)
                bindings.dev_call("scoreh_kv_store_nc_dev", v_slot, v_out, NKV * HD, rb, 1, fmt)
        attn_out = self._buf("attn_out", NH * HD * 4)
        if self._force_sparse or (not self._force_dense and T > c.idx_top_k):
            # ---- QSA block-sparse path (mirrors model_ref.Qwen4Forward.attn) ----
            IH, ID, cr = c.idx_heads, c.idx_head_dim, c.idx_compress_ratio
            nkv_hd = NKV * HD
            n_complete = T // cr
            if sel_override is not None:
                # P0: the chunk already ran the indexer for every token and
                # selected all block ids in one batched top-k; only the
                # attention remainder runs here, in the same token order.
                sel, n_sel, n_complete_ov = sel_override
                if n_complete_ov != n_complete:
                    raise ValueError(f"sel_override n_complete {n_complete_ov} != {n_complete}")
            else:
                # The chunked prefill precomputes both indexer projections for the
                # whole chunk with two NC GEMVs (`_attn_chunk`) — they are read once
                # per chunk instead of once per token. The NC f32 path is bit-
                # identical to the single-column one (both N <= 1024), so passing
                # these pointers changes nothing numerically. Decode/mixed callers
                # leave them None and keep the per-token GEMV.
                iq_raw = pre_iq if pre_iq is not None else self._buf("qsa_iq_raw", IH * ID * 4)
                if pre_iq is None:
                    self._gemv_w(b + "indexer.q_proj.weight", x, iq_raw, c.hidden, IH * ID)
                ik_raw = pre_ik if pre_ik is not None else self._buf("qsa_ik_raw", ID * 4)
                if pre_ik is None:
                    self._gemv_w(b + "indexer.k_proj.weight", x, ik_raw, c.hidden, ID)
                scores = self._scores_dev(n_complete)
                self._qsa_index_step(l, iq_raw, ik_raw, cd, sd, scores, T, qp)
                n_sel = min(c.idx_top_k // cr, n_complete)
                sel = self._buf("qsa_sel", (c.idx_top_k // cr) * 4)
                bindings.dev_call("scoreh_qsa_topk_dev", scores, sel, n_complete, n_sel, qp)
            # gather selected blocks + the partial tail, then dense attention on them
            tail_start = n_complete * cr
            G = n_sel * cr + (T - tail_start)
            cap_tok = (c.idx_top_k // cr) * cr + cr
            # f16 in, f16 out: the gathered rows are only ever read by the masked
            # attention, and the f32 buffer was twice the necessary traffic (14.7% of a
            # 4k prefill). The q8 path keeps f32 (its rows are packed).
            wide = 2 if self._kv_f16 else 4
            Kg = self._buf("qsa_Kg", cap_tok * nkv_hd * wide)
            Vg = self._buf("qsa_Vg", cap_tok * nkv_hd * wide)
            if self._kv_offload and T > self._kv_resident:
                # At least one selected block (or the tail) is older than the GPU
                # ring: gather each row from its owning tier in one kernel.
                # Only rows below T-W are read from host; keeping the mirror at
                # the cold frontier (not T) avoids growth copies mid-decode.
                he = self._kv_host_ensure(l, max(0, T - self._kv_resident - 1))
                gpu_start = T - self._kv_resident
                if self._kv_q8:
                    bindings.dev_call("scoreh_qsa_gather_tiered_q8_dev",
                                      self._kv[l][0], self._kv[l][1], he["kd"], he["vd"],
                                      Kg, Vg, sel, n_sel, cr, tail_start, G, cap_tok,
                                      nkv_hd, gpu_start, self._kv_resident,
                                      self._kv_row_bytes(nkv_hd))
                else:
                    bindings.dev_call("scoreh_qsa_gather_tiered_h16_dev",
                                      self._kv[l][0], self._kv[l][1], he["kd"], he["vd"],
                                      Kg, Vg, sel, n_sel, cr, tail_start, G, cap_tok,
                                      nkv_hd, gpu_start, self._kv_resident)
            elif self._kv_q8:
                bindings.dev_call("scoreh_qsa_gather_padded_q8_dev",
                                  self._kv[l][0], self._kv[l][1], Kg, Vg, sel,
                                  n_sel, cr, tail_start, G, cap_tok, nkv_hd,
                                  self._kv_row_bytes(nkv_hd))
            else:
                if self._kv_f16:
                    # f16 destination: a verbatim 16-byte copy, no conversion
                    bindings.dev_call("scoreh_qsa_gather_padded_h16_dev",
                                      self._kv[l][0], self._kv[l][1], Kg, Vg, sel,
                                      n_sel, cr, tail_start, G, cap_tok, nkv_hd, qp)
                else:
                    bindings.dev_call("scoreh_qsa_gather_padded_dev",
                                      self._kv[l][0], self._kv[l][1], Kg, Vg, sel,
                                      n_sel, cr, tail_start, G, cap_tok, nkv_hd)
            # A2: attend over the constant padded cap (launch shapes independent
            # of the position -> capturable); the mask keeps t < G only.
            if self._kv_f16:
                # Split-KV: grid (n_head, S) instead of n_head, so the t range runs across
                # blocks (16 SMs -> 16*S) with a combine pass; see rc170's measurement.
                # 8 measured best (357.4/359.9 tok/s); 16 and 32 came in at 357.7/356.2,
                # so the t split pays up to the point where the combine pass dominates.
                S = 8
                pv = self._buf("qsa_pv", S * NH * HD * 4)
                ls = self._buf("qsa_l", S * NH * 4)
                ms = self._buf("qsa_m", S * NH * 4)
                bindings.dev_call("scoreh_attention_masked_split_h_dev", q_buf, Kg, Vg,
                                  pv, ls, ms, attn_out, cap_tok, G, NH, NKV, HD,
                                  float(HD) ** -0.5, S, qp)
            else:
                bindings.dev_call("scoreh_attention_masked_dev", q_buf, Kg, Vg, attn_out,
                                  cap_tok, G, NH, NKV, HD, float(HD) ** -0.5, qp)
        else:
            if self._qsa_dense_pool and T <= c.idx_top_k:
                # Dense attention itself is unchanged; the indexer state is fed
                # here so the blocks of the dense window are pooled before a
                # later sparse top-k scores all complete blocks.
                self._qsa_dense_token(l, x, pre_ik, T)
            if self._kv_offload and T > self._kv_resident:
                raise RuntimeError(
                    f"dense attention at T={T} exceeds the GPU KV ring "
                    f"({self._kv_resident}); QSA must own T > idx_top_k")
            if use_dev_pos:
                if self._kv_q8:
                    bindings.dev_call("scoreh_attention_pos_q8_dev", q_buf,
                                      self._kv[l][0], self._kv[l][1], attn_out,
                                      self._pos_dev, NH, NKV, HD,
                                      float(HD) ** -0.5, c.idx_top_k,
                                      self._kv_row_bytes(nkv_hd))
                else:
                    attn = ("scoreh_attention_pos_h_dev" if self._kv_f16
                            else "scoreh_attention_pos_dev")
                    bindings.dev_call(attn, q_buf, self._kv[l][0],
                                      self._kv[l][1], attn_out, self._pos_dev, NH, NKV, HD,
                                      float(HD) ** -0.5, c.idx_top_k)
            else:
                # Host-side T path (no captured graph): the KV format must still
                # be honoured. Running the f32 kernel against an f16 row read
                # four bytes per element, walked past the end of the KV block
                # (compute-sanitizer: 97 out-of-bounds reads) and returned
                # garbage — that was the nonsense first answer of every cold
                # start. q8_0 rows are packed in 34-byte blocks, so they have no
                # host-T kernel at all; they take the device-position one, with
                # this token's position written once by _pos_ptr.
                if self._kv_q8:
                    bindings.dev_call("scoreh_attention_pos_q8_dev", q_buf,
                                      self._kv[l][0], self._kv[l][1], attn_out,
                                      self._pos_ptr(self.t), NH, NKV, HD,
                                      float(HD) ** -0.5, c.idx_top_k,
                                      self._kv_row_bytes(nkv_hd))
                else:
                    attn = ("scoreh_attention_h_dev" if self._kv_f16
                            else "scoreh_attention_dev")
                    bindings.dev_call(attn, q_buf, self._kv[l][0],
                                      self._kv[l][1], attn_out, T, NH, NKV, HD,
                                      float(HD) ** -0.5)
        gated = self._buf("attn_gated", NH * HD * 4) if out is None else out
        # The output gate is the second HD half of the RAW q projection. When the
        # caller pre-normed q, qkv_gate holds only NH*HD floats, so the gate rows
        # have to come from the raw row (gate_src) or this reads past the buffer.
        bindings.dev_call("scoreh_gate_mul_dev", attn_out,
                          qkv_gate if gate_src is None else gate_src, gated, NH, HD, 2 * HD)
        return gated

    # ---- MoE ----
    def _moe_topk(self, logits: int, idx_dev: int | None = None,
                  wts_dev: int | None = None) -> tuple:
        c = self.cfg
        k = c.n_expert_used
        if idx_dev is None:
            idx_dev = self._buf("moe_idx", k * 4)
        if wts_dev is None:
            wts_dev = self._buf("moe_wts", k * 4)
        bindings.dev_call("scoreh_router_topk_dev", logits, idx_dev, wts_dev,
                          c.n_experts, k)
        return idx_dev, wts_dev

    def _moe_router(self, l: int, x: int) -> tuple:
        c = self.cfg
        b = f"blk.{l}."
        logits = self._buf("moe_logits", c.n_experts * 4)
        bindings.dev_call("scoreh_gemv_f32_dev", self._wdev(b + "ffn_gate_inp.weight"), x,
                          logits, c.hidden, c.n_experts)
        return (*self._moe_topk(logits), logits)

    def _moe_router_nc(self, l: int, x2d: int, n_tokens: int) -> int:
        """Batched MoE router (P1): ffn_gate_inp for n_tokens contiguous tokens in
        one NC gemv (one weight read) -> logits2d [n_tokens][n_experts]. The top-k
        stays per token (_moe_topk); the router's input is the batched HC read
        output, so it is batchable (unlike the sequential ssm_out/attn-out)."""
        c = self.cfg
        b = f"blk.{l}."
        logits2 = self._cbuf(f"moe_logits2_{n_tokens}", n_tokens * c.n_experts * 4)
        if (self._router_tf32 and c.hidden % 32 == 0 and n_tokens >= 16):
            bindings.dev_call("scoreh_gemm_tf32_dev",
                              self._wdev(b + "ffn_gate_inp.weight"), x2d, logits2,
                              c.hidden, c.n_experts, n_tokens)
        else:
            bindings.dev_call("scoreh_gemv_f32_block_nc_dev",
                              self._wdev(b + "ffn_gate_inp.weight"), x2d, logits2,
                              c.hidden, c.n_experts, n_tokens, c.hidden, c.n_experts)
        return logits2

    def _moe_experts(self, l: int, x: int, idx_dev: int, wts_dev: int) -> int:
        """One token's whole MoE block: routed experts, then the shared one."""
        outs = self._moe_routed(l, x, idx_dev, wts_dev)
        return self._moe_shared(l, x, outs, wts_dev)

    def _moe_routed(self, l: int, x: int, idx_dev: int, wts_dev: int,
                    out: int | None = None) -> int:
        """The routed top-k experts for one token. Returns the [k][hidden] slab;
        the shared expert and the weighted sum stay in `_moe_shared` so the
        chunked prefill can batch them (same weights for every token)."""
        c = self.cfg
        k = c.n_expert_used
        ffn = c.expert_ffn
        outs = self._buf("moe_outs", k * c.hidden * 4) if out is None else out
        if self.fast:
            # batched expert GEMV — idx stays on device (NO host sync); per-layer
            # actual quant type (trunk IQ4_XS/Q4_K, MTP blk.40 Q5_K) all run the
            # deq8 template path; the block-level dp4a variant for Q4_K is
            # measured-and-OFF (~37% logit drift, slower — see _q4k_dp4a).
            etable = self._etable(l)

            def _eg(qt: str, xin: int, off: int, out: int, kk: int, nn: int, per: int) -> None:
                if self._expert_mmvq and qt == "IQ4_XS":
                    bindings.dev_call("scoreh_expert_gemv_iq4xs_dev", etable, idx_dev, xin, out,
                                      kk, nn, k, off, per)
                elif self._q4k_dp4a and qt == "Q4_K":
                    bindings.dev_call("scoreh_expert_gemv_q4k_dev", etable, idx_dev, xin, out,
                                      kk, nn, k, off, per)
                else:
                    bindings.dev_call("scoreh_expert_gemv_dev", etable, idx_dev, xin, out,
                                      kk, nn, k, off, bindings.NAME_TYPE[qt], per)

            qt_g = self._expert_qtype_name(l, "gate")
            qt_u = self._expert_qtype_name(l, "up")
            h = self._buf("moe_h", k * ffn * 4)
            if qt_g == qt_u and not self._expert_mmvq and not self._q4k_dp4a:
                # Fused gate+up+SwiGLU: one kernel replaces gate eg + up eg +
                # silu_mul; h is bit-identical to the split path (gated by
                # tests/test_expert_gate_up_silu.py). up_off = n_experts (the
                # etable's up-region stride), NOT the top-k count. The dp4a
                # opt-ins keep the split route (their activations differ).
                bindings.dev_call("scoreh_expert_gemv_gate_up_silu_dev", etable, idx_dev, x, h,
                                  c.hidden, ffn, k, c.n_experts, bindings.NAME_TYPE[qt_g])
            else:
                g = self._buf("moe_g", k * ffn * 4)
                u = self._buf("moe_u", k * ffn * 4)
                _eg(qt_g, x, 0, g, c.hidden, ffn, 0)
                _eg(qt_u, x, c.n_experts, u, c.hidden, ffn, 0)
                bindings.dev_call("scoreh_silu_mul_dev", g, u, h, k * ffn)
            _eg(self._expert_qtype_name(l, "down"), h, 2 * c.n_experts, outs, ffn, c.hidden, 1)
        elif self.lowvram:
            # low-VRAM: stream experts through the persistent scratch (constant
            # ~5.5 GB total) — fits the ~8 GB free beside the reference engine
            idx_host = np.empty(k, dtype=np.int32)
            bindings.vram_read(idx_host, idx_dev)
            g = self._buf("moe_g", ffn * 4)
            u = self._buf("moe_u", ffn * 4)
            h = self._buf("moe_h", ffn * 4)
            for i in range(k):
                e = int(idx_host[i])
                self._gemv_expert_scratch(l, "gate", e, x, g, c.hidden, ffn,
                                          self._expert_qtype_name(l, "gate"))
                self._gemv_expert_scratch(l, "up", e, x, u, c.hidden, ffn,
                                          self._expert_qtype_name(l, "up"))
                bindings.dev_call("scoreh_silu_mul_dev", g, u, h, ffn)
                self._gemv_expert_scratch(l, "down", e, h, outs + i * c.hidden * 4,
                                          ffn, c.hidden,
                                          self._expert_qtype_name(l, "down"))
        else:
            # coexistence: sync the router idx, upload the needed experts lazily,
            # then per-expert GEMV (small footprint, safe next to the reference engine)
            idx_host = np.empty(k, dtype=np.int32)
            bindings.vram_read(idx_host, idx_dev)
            g = self._buf("moe_g", ffn * 4)
            u = self._buf("moe_u", ffn * 4)
            h = self._buf("moe_h", ffn * 4)
            for i in range(k):
                e = int(idx_host[i])
                bindings.dev_call("scoreh_gemv_q_dev", self._edev(l, "gate", e), x, g,
                                  c.hidden, ffn,
                                  bindings.NAME_TYPE[self._expert_qtype_name(l, "gate")])
                bindings.dev_call("scoreh_gemv_q_dev", self._edev(l, "up", e), x, u,
                                  c.hidden, ffn,
                                  bindings.NAME_TYPE[self._expert_qtype_name(l, "up")])
                bindings.dev_call("scoreh_silu_mul_dev", g, u, h, ffn)
                bindings.dev_call("scoreh_gemv_q_dev", self._edev(l, "down", e), h,
                                  outs + i * c.hidden * 4, ffn, c.hidden,
                                  bindings.NAME_TYPE[self._expert_qtype_name(l, "down")])
        return outs

    def _moe_routed_chunk(self, l: int, x2d: int, idx2d: int, wts2d: int,
                          outs2d: int, C: int) -> bool:
        """The routed experts for a whole chunk, or False if this layer's quant
        types do not fit a batched shape (the caller then keeps the per-token
        loop). Each token's experts are still its own top-k; what is batched is
        the launch, not the work."""
        if not self.fast:
            return False
        c = self.cfg
        k, ffn = c.n_expert_used, c.expert_ffn
        etable = self._etable(l)
        qt_g = self._expert_qtype_name(l, "gate")
        qt_u = self._expert_qtype_name(l, "up")
        qt_d = self._expert_qtype_name(l, "down")
        if (self._use_pgemm_moe and qt_g == qt_u and qt_d == "Q4_K"
                and not self._expert_mmvq and not self._q4k_dp4a):
            return self._moe_routed_grouped_down(l, x2d, idx2d, outs2d, C, qt_g)
        h2 = self._cbuf(f"moe_h_{C}", C * k * ffn * 4)
        if self._expert_mmvq and qt_g == qt_u == qt_d == "IQ4_XS":
            g2 = self._cbuf(f"moe_g_{C}", C * k * ffn * 4)
            u2 = self._cbuf(f"moe_u_{C}", C * k * ffn * 4)
            bindings.dev_call("scoreh_expert_gemv_iq4xs_nc_dev", etable, idx2d, x2d,
                              g2, c.hidden, ffn, k, 0, 0, C,
                              c.hidden, k, k * ffn)
            bindings.dev_call("scoreh_expert_gemv_iq4xs_nc_dev", etable, idx2d, x2d,
                              u2, c.hidden, ffn, k, c.n_experts, 0, C,
                              c.hidden, k, k * ffn)
            bindings.dev_call("scoreh_silu_mul_dev", g2, u2, h2, C * k * ffn)
        elif qt_g == qt_u and not self._expert_mmvq and not self._q4k_dp4a:
            bindings.dev_call("scoreh_expert_gate_up_silu_nc_dev", etable, idx2d, x2d,
                              h2, c.hidden, ffn, k, c.n_experts, C,
                              c.hidden, k, k * ffn, bindings.NAME_TYPE[qt_g])
        else:
            return False
        if self._expert_mmvq and qt_d == "IQ4_XS":
            bindings.dev_call("scoreh_expert_gemv_iq4xs_nc_dev", etable, idx2d, h2,
                              outs2d, ffn, c.hidden, k, 2 * c.n_experts, 1, C,
                              k * ffn, k, k * c.hidden)
        else:
            bindings.dev_call("scoreh_expert_gemv_nc_dev", etable, idx2d, h2,
                              outs2d, ffn, c.hidden, k, 2 * c.n_experts, 1, C,
                              k * ffn, k, k * c.hidden, bindings.NAME_TYPE[qt_d])
        return True

    def _moe_routed_grouped_down(self, l: int, x2d: int, idx2d: int, outs2d: int,
                                 C: int, qt_g: str) -> bool:
        """Grouped MoE routed expert pass through int8 tensor-core Products.

        The routing maps are built on the host from the tiny idx array (C*k
        ints): `row_entry[r] = entry index` for sorted rows, `tok_entry[r]` is
        that row's token, `bounds` is the cumsum of expert counts. For IQ4_XS
        gate/up, `x_ids=tok_entry` gathers the token activation rows and
        `out_ids=row_entry` writes entry-indexed gate/up buffers; silu gives h2
        in the same entry order, and the Q4_K down Product uses `x_ids=out_ids=
        row_entry` to gather h2 and scatter back to [C][k][hidden]. For other
        gate/up types the old fused NC kernel produces h2 directly.
        """
        c = self.cfg
        k, ffn = c.n_expert_used, c.expert_ffn
        ent = C * k
        idx = np.empty(ent, dtype=np.int32)
        bindings.vram_read(idx, idx2d)
        order = np.argsort(idx, kind="stable").astype(np.int32)
        counts = np.bincount(idx, minlength=c.n_experts)
        bounds = np.empty(c.n_experts + 1, dtype=np.int32)
        bounds[0] = 0
        np.cumsum(counts, out=bounds[1:])
        max_rows = int(counts.max())
        row_entry_dev = self._cbuf(f"moe_row_entry_{C}", ent * 4)
        bounds_dev = self._cbuf(f"moe_bounds_{C}", (c.n_experts + 1) * 4)
        bindings.vram_write(row_entry_dev, order)
        bindings.vram_write(bounds_dev, bounds)
        slab = self._slab[l][4]
        stride = self._slab[l][1]
        gate_n, up_n = self._slab[l][2], self._slab[l][3]
        h2 = self._cbuf(f"moe_h_{C}", ent * ffn * 4)
        if qt_g == "IQ4_XS":
            tok_entry = (order // k).astype(np.int32)
            tok_entry_dev = self._cbuf(f"moe_tok_entry_{C}", ent * 4)
            gate_buf = self._cbuf(f"moe_gate_{C}", ent * ffn * 4)
            up_buf = self._cbuf(f"moe_up_{C}", ent * ffn * 4)
            bindings.vram_write(tok_entry_dev, tok_entry)
            pgemm.product(slab, "IQ4_XS", ffn, c.hidden, stride, c.n_experts,
                          x2d, tok_entry_dev, ent, c.hidden, bounds_dev, row_entry_dev,
                          max_rows, gate_buf, ffn)
            pgemm.product(slab + gate_n, "IQ4_XS", ffn, c.hidden, stride, c.n_experts,
                          x2d, tok_entry_dev, ent, c.hidden, bounds_dev, row_entry_dev,
                          max_rows, up_buf, ffn)
            bindings.dev_call("scoreh_silu_mul_dev", gate_buf, up_buf, h2, ent * ffn)
        else:
            etable = self._etable(l)
            bindings.dev_call("scoreh_expert_gate_up_silu_nc_dev", etable, idx2d, x2d,
                              h2, c.hidden, ffn, k, c.n_experts, C,
                              c.hidden, k, k * ffn, bindings.NAME_TYPE[qt_g])
        down_off = gate_n + up_n
        pgemm.product(slab + down_off, "Q4_K", c.hidden, ffn, stride, c.n_experts,
                      h2, row_entry_dev, ent, ffn, bounds_dev, row_entry_dev,
                      max_rows, outs2d, c.hidden)
        return True

    def _moe_shared(self, l: int, x: int, outs: int, wts_dev: int,
                    out: int | None = None) -> int:
        """The shared expert for one token plus the weighted sum with the routed
        slab. Split from `_moe_routed` because its weights do not depend on the
        token, so a chunk can read them once (`_moe_shared_chunk`)."""
        c = self.cfg
        b = f"blk.{l}."
        k = c.n_expert_used
        shh = self._buf("sh_h", c.shared_ffn * 4)
        if (self._mmvq_shared
                and self._mmvq_meta(b + "ffn_gate_shexp.weight")[0] == "Q8_0"
                and self._mmvq_meta(b + "ffn_up_shexp.weight")[0] == "Q8_0"):
            # PAIR (the reference engine decode_mv pillar 2): gate+up+silu in ONE launch. The
            # gate/up row dots share this step's Q8_1 activation image (④-a) and
            # the silu_mul launch disappears; bit-identical (same row_dot_q8_0
            # per row, silu_mul's exact epilogue).
            key = (x, c.hidden)
            q81 = self._act_img.get(key)
            if q81 is None:
                # Per-token decode passes a fixed buffer; the chunk fallback in
                # forward_chunk passes a chunk-scoped row (x in _chunk_ptrs).
                chunk = self._chunk_C > 0 and x in self._chunk_ptrs
                q81 = self._buf(f"act_q81_{c.hidden}_{x}", (c.hidden // 32) * 36,
                                chunk=chunk)
                bindings.dev_call("scoreh_act_quant_q8_1_dev", x, q81, c.hidden)
                self._act_img[key] = q81
            bindings.dev_call("scoreh_mmvq_q8_0_pair_silu_dev",
                              self._wdev_raw(b + "ffn_gate_shexp.weight"),
                              self._wdev_raw(b + "ffn_up_shexp.weight"),
                              (c.hidden // 32) * 34, q81, shh, c.hidden, c.shared_ffn)
        else:
            shg = self._buf("sh_g", c.shared_ffn * 4)
            self._gemv_w(b + "ffn_gate_shexp.weight", x, shg, c.hidden, c.shared_ffn)
            shu = self._buf("sh_u", c.shared_ffn * 4)
            self._gemv_w(b + "ffn_up_shexp.weight", x, shu, c.hidden, c.shared_ffn)
            bindings.dev_call("scoreh_silu_mul_dev", shg, shu, shh, c.shared_ffn)
        sh_out = self._buf("sh_out", c.hidden * 4)
        self._gemv_w(b + "ffn_down_shexp.weight", shh, sh_out, c.shared_ffn, c.hidden)
        sh_raw = self._buf("sh_raw", 4)
        bindings.dev_call("scoreh_gemv_f32_dev", self._wdev(b + "ffn_gate_inp_shexp.weight"), x,
                          sh_raw, c.hidden, 1)
        extra = self._buf("sh_extra", c.hidden * 4)
        bindings.dev_call("scoreh_gate_scale_dev", sh_out, sh_raw, extra, c.hidden)
        y = self._buf("moe_y", c.hidden * 4) if out is None else out
        bindings.dev_call("scoreh_weighted_sum_dev", outs, wts_dev, extra, y, k, c.hidden, 1)
        return y

    def _moe_shared_chunk(self, l: int, x2d: int, outs2d: int, wts2d: int, C: int) -> int:
        """`_moe_shared` for a whole chunk: gate/up/down and the scalar gate are the
        same weights for every token, so each is read once per chunk instead of
        once per token (4 GEMVs + a silu per token per layer becomes 4 per chunk).
        The gate-scale and the weighted sum stay per token — they mix a token's own
        routed slab."""
        c = self.cfg
        b = f"blk.{l}."
        k = c.n_expert_used
        shg = self._cbuf(f"shc_g_{C}", C * c.shared_ffn * 4)
        shu = self._cbuf(f"shc_u_{C}", C * c.shared_ffn * 4)
        if (self._shexp_tf32 and c.hidden % 32 == 0 and c.shared_ffn % 32 == 0
                and C >= 16):
            bindings.dev_call("scoreh_gemm_tf32_dev",
                              self._wdev(b + "ffn_gate_shexp.weight"), x2d, shg,
                              c.hidden, c.shared_ffn, C)
            bindings.dev_call("scoreh_gemm_tf32_dev",
                              self._wdev(b + "ffn_up_shexp.weight"), x2d, shu,
                              c.hidden, c.shared_ffn, C)
        else:
            self._gemv_w_nc(b + "ffn_gate_shexp.weight", x2d, shg, c.hidden, c.shared_ffn, C)
            self._gemv_w_nc(b + "ffn_up_shexp.weight", x2d, shu, c.hidden, c.shared_ffn, C)
        shh = self._cbuf(f"shc_h_{C}", C * c.shared_ffn * 4)
        bindings.dev_call("scoreh_silu_mul_dev", shg, shu, shh, C * c.shared_ffn)
        sh_out = self._cbuf(f"shc_out_{C}", C * c.hidden * 4)
        if (self._shexp_tf32 and c.hidden % 32 == 0 and c.shared_ffn % 32 == 0
                and C >= 16):
            bindings.dev_call("scoreh_gemm_tf32_dev",
                              self._wdev(b + "ffn_down_shexp.weight"), shh, sh_out,
                              c.shared_ffn, c.hidden, C)
        else:
            self._gemv_w_nc(b + "ffn_down_shexp.weight", shh, sh_out, c.shared_ffn, c.hidden, C)
        sh_raw = self._cbuf(f"shc_raw_{C}", C * 4)
        self._gemv_w_nc(b + "ffn_gate_inp_shexp.weight", x2d, sh_raw, c.hidden, 1, C)
        y2 = self._cbuf(f"moe_y_{C}", C * c.hidden * 4)
        # gate_scale + weighted_sum were two launches per token per layer (88,000
        # each for a 2200-token prefill). Nothing is reduced across tokens, so one
        # chunk-wide kernel does the same arithmetic for all of them.
        bindings.dev_call("scoreh_moe_epilogue_nc_dev", sh_out, sh_raw, outs2d,
                          wts2d, y2, C, k, c.hidden)
        return y2

    def _moe(self, l: int, x: int) -> int:
        idx_dev, wts_dev, _logits = self._moe_router(l, x)
        return self._moe_experts(l, x, idx_dev, wts_dev)

    # ---- layer / forward ----
    # ---- PLE (M4): layer-head n-gram embedding addend ----
    def _ple_conv_w(self) -> int:
        """conv weight k-major flat (kernel, chan). _flat() transposes 2-D
        tensors for the GEMV layout, so the conv weight (consumed as
        conv_w[k*chan+j]) uploads its C-order flat directly."""
        key = "blk.1.ple_conv1d.weight|kmaj"
        if key not in self._dev_w:
            conv = np.ascontiguousarray(self.W.tensor("blk.1.ple_conv1d.weight"),
                                       dtype=np.float32)
            p = self._alloc(conv.nbytes, key)
            bindings.vram_write(p, conv)
            self._dev_w[key] = p
        return self._dev_w[key]

    def _ple_ring(self) -> tuple[int, int]:
        """(ring, head) device buffers for the PLE conv history: a circular ring
        of (kernel-1)*dilation rows + the head counter (zeroed at alloc/reset)."""
        if self._ple_ring_p == 0:
            c = self.cfg
            state_len = (c.ple_conv_kernel - 1) * c.ple_ngram_size
            n = state_len * c.hc_count * c.hidden * 4
            self._ple_ring_p = self._alloc(n, "ple conv ring")
            bindings.vram_write(self._ple_ring_p, np.zeros(n // 4, dtype=np.float32))
            self._ple_head_p = self._alloc(4, "ple conv head")
            bindings.vram_write(self._ple_head_p, np.zeros(1, dtype=np.int32))
        return self._ple_ring_p, self._ple_head_p

    def _ple_post(self, streams: int, emb_dev: int, emb_k: int) -> None:
        """Device PLE post-op: key/value GEMV + scoreh_ple_post_dev (group RMS,
        per-stream gate, dilated conv + silu, in-place streams add). Every
        argument is a fixed device pointer, so the whole step is CUDA-graph
        capturable; the only per-token host work is the emb write."""
        c = self.cfg
        chan = c.hc_count * c.hidden
        key_dev = self._buf("ple_key_out", chan * 4)
        value_dev = self._buf("ple_value_out", c.hidden * 4)
        bindings.dev_call("scoreh_gemv_f32_dev", self._wdev("blk.1.ple_key.weight"),
                          emb_dev, key_dev, emb_k, chan)
        bindings.dev_call("scoreh_gemv_f32_dev", self._wdev("blk.1.ple_value.weight"),
                          emb_dev, value_dev, emb_k, c.hidden)
        ring, head = self._ple_ring()
        scratch = self._buf("ple_scratch", 4 * chan * 4)
        bindings.dev_call("scoreh_ple_post_dev", key_dev, value_dev, streams,
                          self._wdev("blk.1.ple_norm_key.weight"),
                          self._wdev("blk.1.ple_norm_query.weight"),
                          self._wdev("blk.1.ple_norm_conv.weight"),
                          self._ple_conv_w(), ring, head, scratch,
                          c.rms_eps, c.hidden, c.hc_count,
                          c.ple_conv_kernel, c.ple_ngram_size)

    def _ple_post_batch(self, streams2d: int, ple_dev: int, emb_k: int, C: int,
                        t0: int) -> None:
        """Chunk form of `_ple_post`: batch the two PLE GEMVs and the post-op
        across the chunk.

        The key projection is 2048 -> 8192 f32 (67 MB): the per-token path read
        all of it again for every prompt token (4096 tokens = 274 GB just for
        keys). `scoreh_gemv_f32_warp_nc_dev` keeps the single-column lane/K
        order and warp reduction, so every column is bit-identical to the old
        per-token GEMV. The post-op is one launch: hc blocks walk the chunk in
        token order, each owning one stream group and its disjoint scratch
        slice, so every (token, group) keeps the per-token kernel's reduction
        and expression order and the conv ring/head advance in order."""
        c = self.cfg
        chan = c.hc_count * c.hidden
        key2 = self._cbuf(f"ple_key_{C}", C * chan * 4)
        val2 = self._cbuf(f"ple_val_{C}", C * c.hidden * 4)
        wk = self._wdev("blk.1.ple_key.weight")
        wv = self._wdev("blk.1.ple_value.weight")
        if self._ple_tf32 and emb_k % 32 == 0 and C >= 16:
            bindings.dev_call("scoreh_gemm_tf32_dev", wk, ple_dev, key2,
                              emb_k, chan, C)
            bindings.dev_call("scoreh_gemm_tf32_dev", wv, ple_dev, val2,
                              emb_k, c.hidden, C)
        else:
            for s in range(0, C, 64):
                n = min(64, C - s)
                bindings.dev_call("scoreh_gemv_f32_warp_nc_dev", wk,
                                  ple_dev + s * emb_k * 4, key2 + s * chan * 4,
                                  emb_k, chan, n, emb_k, chan)
                bindings.dev_call("scoreh_gemv_f32_warp_nc_dev", wv,
                                  ple_dev + s * emb_k * 4, val2 + s * c.hidden * 4,
                                  emb_k, c.hidden, n, emb_k, c.hidden)
        ring, head = self._ple_ring()
        scratch = self._buf("ple_scratch", 4 * chan * 4)
        bindings.dev_call("scoreh_ple_post_nc_dev",
                          key2, val2, streams2d,
                          self._wdev("blk.1.ple_norm_key.weight"),
                          self._wdev("blk.1.ple_norm_query.weight"),
                          self._wdev("blk.1.ple_norm_conv.weight"),
                          self._ple_conv_w(), ring, head, scratch,
                          c.rms_eps, c.hidden, c.hc_count,
                          c.ple_conv_kernel, c.ple_ngram_size,
                          C, t0)

    def _ple_step(self, token_id: int, streams: int) -> None:
        """PLE addend for one token: n-gram hash -> IQ4_NL row gather (host,
        scoreh.ple — identical semantics to the CPU reference) -> device GEMVs +
        scoreh_ple_post_dev; the result lands on the residual streams IN PLACE.
        The host-side n-gram history advances with embedding()."""
        ple = self.ple
        if ple is None:
            raise RuntimeError("_ple_step called with PLE off")
        emb = ple.emb.embedding(token_id)                    # (E,) host f32
        emb_dev = self._buf("ple_emb", emb.size * 4)
        bindings.vram_write(emb_dev, emb)
        self._ple_post(streams, emb_dev, emb.size)

    def _ple_batch(self, token_ids: list[int]) -> int:
        """Every token's PLE embedding for a chunk, in ONE upload, in token order.

        Returns the device buffer; token i's row starts at ``+ i*E*4``. Same
        numbers as `_ple_step` (the n-gram history advances exactly once per
        token, in order) with one copy instead of one per token.
        """
        ple = self.ple
        e = ple.emb.n_heads * ple.emb.row_dim
        embs = np.empty((len(token_ids), e), dtype=np.float32)
        for i, tid in enumerate(token_ids):
            embs[i] = ple.emb.embedding(tid)     # advances the n-gram history
        dev = self._cbuf(f"ple_emb_{len(token_ids)}", embs.nbytes)
        bindings.vram_write(dev, embs)
        return dev

    def layer(self, l: int, streams: int, rope: tuple[int, int] | None = None) -> int:
        c = self.cfg
        x1, inj1 = self._gr_read(f"blk.{l}.hc_attn_", streams)
        y1 = self._gdn(l, x1) if c.recurrent[l] else self._attn(l, x1, rope)
        self._gr_write(streams, y1, inj1)
        x2, inj2 = self._gr_read(f"blk.{l}.hc_ffn_", streams)
        y2 = self._moe(l, x2)
        self._gr_write(streams, y2, inj2)
        return streams

    def _head(self, streams: int) -> int:
        """HC output mixer -> logits (device pointer); shared by forward/forward_multi."""
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        xn = self._buf("head_xn", HC * HID * 4)
        bindings.dev_call("scoreh_hc_norm_dev", streams, self._wdev("output_hc_norm.weight"),
                          xn, HC, HID, c.rms_eps)
        lo_pre = self._buf("head_lo_pre", c.hc_low_rank * 4)
        self._gemv_w("output_hc_down.weight", xn, lo_pre, HC * HID, c.hc_low_rank)
        lo = self._buf("head_lo", c.hc_low_rank * 4)
        bindings.dev_call("scoreh_act_dev", lo_pre, lo, c.hc_low_rank, 0, 1.0 / HC)
        gate_pre = self._buf("head_gate_pre", HC * HID * 4)
        self._gemv_w("output_hc_up.weight", lo, gate_pre, c.hc_low_rank, HC * HID)
        hx = self._buf("head_x", HID * 4)
        bindings.dev_call("scoreh_hc_mix_dev", xn, gate_pre, hx, HC, HID)
        logits_dev = self._buf("logits", c.vocab * 4)
        if self.fast:   # wide instruction-bound lm head -> int8 dp4a
            wp, ws = self._wint8("output.weight")
            bindings.dev_call("scoreh_gemv_int8_dev", wp, ws, hx, logits_dev, c.hidden, c.vocab)
        else:
            self._gemv_w("output.weight", hx, logits_dev, c.hidden, c.vocab)
        return logits_dev

    def _set_seen_for_penalty(self, ids: list[int] | None, rp: float) -> None:
        """Arm / disarm the greedy-with-repetition-penalty device argmax (rc207).

        `ids` is the full prompt (same set the host Sampler was given): those
        tokens are marked in the device `seen` mask; every token the penalized
        argmax kernel selects is marked in turn. Clear with ids=None, rp=1.0
        (default — plain `_argmax_dev` is used and nothing is allocated)."""
        if ids is None or rp == 1.0:
            self._rep_penalty = 1.0
            return
        c = self.cfg
        seen = np.zeros(c.vocab, dtype=np.uint8)
        seen[np.asarray(ids, dtype=np.int64)] = 1
        if self._seen_dev == 0:
            self._seen_dev = self._alloc(c.vocab, "seen mask")
        bindings.vram_write(self._seen_dev, seen)
        self._rep_penalty = float(rp)

    def _argmax_dev(self, logits_dev: int) -> int:
        """Device-side greedy argmax: one argmax kernel over the logits buffer
        then a 4-byte read — replaces a 600KB logits D2H per step (the spec
        draft/verify only need the token).

        With `_rep_penalty != 1.0` (armed by `_set_seen_for_penalty`) the
        penalized variant applies the Sampler's greedy penalty to the seen
        tokens and marks the chosen token — the rp=1.05 UI request then keeps
        the device-argmax fast path instead of the host Sampler."""
        c = self.cfg
        idx = self._buf("am_idx", 4 * 4)
        if self._rep_penalty != 1.0 and self._seen_dev:
            bindings.dev_call("scoreh_argmax_penalized_dev", logits_dev, self._seen_dev,
                              float(self._rep_penalty), idx, c.vocab)
        else:
            bindings.dev_call("scoreh_argmax_dev", logits_dev, idx, c.vocab)
        out = np.empty(1, dtype=np.int32)
        bindings.vram_read(out, idx)
        return int(out[0])

    def forward(self, token_id: int, argmax_only: bool = False):
        """One token end-to-end.

        Returns logits (f32 vocab array) or, with ``argmax_only``, just the
        greedy token (device-side topk + 4-byte read; the spec draft/verify
        path never needs the full 600KB logits).
        """
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        emb = self.W.tensor("token_embd.weight")[:, token_id].astype(np.float32)
        emb_dev = self._buf("emb", HID * 4)
        bindings.vram_write(emb_dev, emb)
        streams = self._buf("streams", HC * HID * 4)
        if self.init_mode != "all":
            raise NotImplementedError("device forward: only init_mode='all' (broadcast) verified")
        bindings.dev_call("scoreh_broadcast_dev", emb_dev, streams, HC, HID)
        if self._dev_pos and self._pos_dev == 0:
            self._pos_dev = self._alloc(8, "pos counter")
            bindings.vram_write(self._pos_dev, np.zeros(2, dtype=np.int32))
            # The captured graph freezes the KV base, so the buffer must cover the
            # whole context: with the cap at idx_top_k any request whose answer ran
            # past 2048 had to skip the graph (measured 117 -> 83 tok/s).
            _cap = max(c.idx_top_k, int(getattr(self, "_graph_cap", 0) or 0))
            if self._kv_offload:
                _cap = self._kv_resident
            if self._kv_prealloc < _cap:
                self._kv_prealloc = _cap
        # One rope write per token, shared by every attention layer.  `_attn` used to
        # call `_rope_dev(self.t)` itself: 10 attention layers x 2 synchronous H2D
        # copies per token, and each sync drains the queued eager kernels (measured
        # cost: ~20% of the eager long-context decode step; see docs/PREFILL_NUMERICS.md).
        rope = self._rope_dev(self.t)
        for l in range(c.n_layers):
            if self.ple is not None and l in c.ple_layers:
                self._ple_step(token_id, streams)
            self.layer(l, streams, rope)
        self._last_streams = streams   # device hidden for the MTP spec draft
        logits_dev = self._head(streams)
        if argmax_only:
            ret = self._argmax_dev(logits_dev)
        else:
            logits = np.empty(c.vocab, dtype=np.float32)
            bindings.vram_read(logits, logits_dev)   # sync point #2 (per token)
            ret = logits
        self.t += 1
        if self._dev_pos:
            bindings.dev_call("scoreh_pos_bump_dev", self._pos_dev, 1)
        self._decode_warm = True
        return ret

    def forward_chunk(self, token_ids: list[int], argmax_only: bool = False,
                      exact: bool = False, head: bool = True):
        """Chunked prefill (P1): process `len(token_ids)` contiguous tokens with
        the HC-read chain batched across the chunk (one launch per stage instead
        of 4 per token), while the recurrent/attention/MoE cores stay sequential
        per token (GDN state + KV must advance in token order). Eager mode only
        (the CUDA-graph path precomputes rope per token and uses a monotonic
        device position counter — incompatible with the layer-outer order).

        Layer-outer / token-inner order is what makes the batched HC read valid:
        at layer l every token is at layer l's input, so all HC reads batch. The
        per-token cores still run in order 0..C-1 within each layer, so the GDN
        conv rings / recurrent states and the KV cache advance exactly as in the
        sequential forward(). State afterwards (KV, GDN, conv, t) equals C
        sequential forward() calls; the returned logits/argmax predict the token
        AFTER the chunk (from the last token's hidden).

        `head=False` is the prefill-only form: it advances every state (KV, GDN,
        conv, PLE n-gram/ring, t) but skips the HC output mixer, lm head and
        logits D2H, returning None. The chunked prefill loop uses it because the
        next decode step consumes the final prompt token through the normal
        decode path and computes logits there; existing callers keep head=True."""
        if self._graph_mode:
            raise NotImplementedError("forward_chunk: eager mode only (graph precomputes rope)")
        C = len(token_ids)
        if C <= 0:
            return None
        # The C-keyed scratch sets are reused for this chunk and the stale ones
        # are freed LRU across chunk lengths (see `_chunk_enter`).
        self._chunk_enter(C)
        try:
            return self._forward_chunk(token_ids, argmax_only, exact, head)
        finally:
            self._chunk_C = 0

    def _forward_chunk(self, token_ids: list[int], argmax_only: bool,
                       exact: bool, head: bool):
        """Body of `forward_chunk`; runs with `_chunk_C == len(token_ids)`."""
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        C = len(token_ids)
        t0 = self.t
        streams2d = self._cbuf(f"fc_stream_{C}", C * HC * HID * 4)
        # One host gather + one H2D + one kernel for the chunk's initial streams
        # (was C synchronous writes + C broadcasts). Each float is copied
        # unchanged; the [C][HC][HID] layout matches the per-token path.
        emb_w = self.W.tensor("token_embd.weight")
        embs = np.empty((C, HID), dtype=np.float32)
        for i, tid in enumerate(token_ids):
            embs[i] = emb_w[:, tid].astype(np.float32)
        emb_dev = self._cbuf(f"fc_emb_{C}", C * HID * 4)
        bindings.vram_write(emb_dev, embs)
        bindings.dev_call("scoreh_broadcast_nc_dev", emb_dev, streams2d, C, HC, HID)
        rope = self._rope_block(t0, C)     # one upload for the whole chunk
        ple_dev = 0
        if self.ple is not None and c.ple_layers:
            ple_dev = self._ple_batch(token_ids)
            ple_k = self.ple.emb.n_heads * self.ple.emb.row_dim
        for l in range(c.n_layers):
            if ple_dev and l in c.ple_layers:
                # PLE addend in token order at the layer head; the n-gram history
                # already advanced once per token in _ple_batch. The layer test is
                # load-bearing: this model applies PLE at layer 1 only, and running
                # the post-op at every layer measured +84% prefill wall.
                self._ple_post_batch(streams2d, ple_dev, ple_k, C, t0)
            x2d, inj2d = self._gr_read_batch(f"blk.{l}.hc_attn_", streams2d, C)
            if c.recurrent[l]:
                # batch the four GDN input projections across the chunk (one
                # weight read each); the recurrent core stays per-token in order
                conv_dim = (2 * c.gdn_groups * c.gdn_state
                            + c.gdn_v_heads * c.gdn_state)
                qkv2, z2, alpha2, beta2 = self._gdn_proj_nc(l, x2d, C)
                if self._can_nc(f"blk.{l}.ssm_out.weight"):
                    # conv and the recurrent step stay per token; the two l2norms,
                    # the gates and the out-norm are batched over the chunk.
                    self.t = t0 + C - 1
                    y2 = self._gdn_core_chunk(l, qkv2, z2, alpha2, beta2, C)
                    br2 = self._cbuf(f"gc_branch_{C}", C * c.hidden * 4)
                    self._gemv_w_nc(f"blk.{l}.ssm_out.weight", y2, br2,
                                    c.gdn_inner, c.hidden, C)
                    self._gr_write_batch(streams2d, br2, inj2d, C)
                else:
                    for i in range(C):
                        self.t = t0 + i
                        y = self._gdn_core(l, qkv2 + i * conv_dim * 4,
                                           z2 + i * c.gdn_inner * 4,
                                           alpha2 + i * c.gdn_v_heads * 4,
                                           beta2 + i * c.gdn_v_heads * 4)
                        self._gr_write(streams2d + i * HC * HID * 4, y,
                                       inj2d + i * HC * 4)
            else:
                if all(self._can_nc(f"blk.{l}.{w}") for w in
                       ("attn_q.weight", "attn_k.weight",
                        "attn_v.weight", "attn_output.weight")):
                    br2 = self._attn_chunk(l, x2d, C, t0, rope, exact)
                    self._gr_write_batch(streams2d, br2, inj2d, C)
                else:
                    for i in range(C):
                        self.t = t0 + i
                        y = self._attn(l, x2d + i * HID * 4,
                                       (rope[0] + i * rope[2], rope[1] + i * rope[2]))
                        self._gr_write(streams2d + i * HC * HID * 4, y,
                                       inj2d + i * HC * 4)
            x2d, inj2d = self._gr_read_batch(f"blk.{l}.hc_ffn_", streams2d, C)
            # batch the MoE router across the chunk (one NC gemv, one weight
            # read); top-k stays per token, then the per-token expert core
            logits2 = self._moe_router_nc(l, x2d, C)
            # Routed experts stay per token (their weights depend on the token's
            # top-k); the shared expert is one matrix for all of them, so it is
            # read once per chunk and its gate/up/down/silu collapse from
            # ~5 launches per token to 4 per chunk.
            k_exp = c.n_expert_used
            outs2d = self._cbuf(f"moe_outs_{C}", C * k_exp * HID * 4)
            wts2d = self._cbuf(f"moe_wts_{C}", C * k_exp * 4)
            idx2d = self._cbuf(f"moe_idx_{C}", C * k_exp * 4)
            # one launch for the chunk: the kernel was already one block per token,
            # so 88,000 calls for a 2200-token prefill were almost pure launch.
            bindings.dev_call("scoreh_router_topk_nc_dev", logits2, idx2d, wts2d,
                              c.n_experts, k_exp, C, c.n_experts, k_exp, k_exp)
            if not self._moe_routed_chunk(l, x2d, idx2d, wts2d, outs2d, C):
                for i in range(C):
                    self._moe_routed(l, x2d + i * HID * 4,
                                     idx2d + i * k_exp * 4,
                                     wts2d + i * k_exp * 4,
                                     out=outs2d + i * k_exp * HID * 4)
            if all(self._can_nc(f"blk.{l}.{w}") for w in
                   ("ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight")):
                y2 = self._moe_shared_chunk(l, x2d, outs2d, wts2d, C)
                self._gr_write_batch(streams2d, y2, inj2d, C)
            else:
                for i in range(C):
                    self.t = t0 + i
                    y = self._moe_shared(l, x2d + i * HID * 4,
                                         outs2d + i * k_exp * HID * 4,
                                         wts2d + i * k_exp * 4)
                    self._gr_write(streams2d + i * HC * HID * 4, y,
                                   inj2d + i * HC * 4)
        self.t = t0 + C
        last = streams2d + (C - 1) * HC * HID * 4
        self._last_streams = last   # device hidden for the MTP spec draft
        if not head:
            return None
        logits_dev = self._head(last)
        if argmax_only:
            return self._argmax_dev(logits_dev)
        logits = np.empty(c.vocab, dtype=np.float32)
        bindings.vram_read(logits, logits_dev)
        return logits

    def _attn_batch(self, l: int, streams: list[int], t0: int) -> None:
        """Full-attention layer over k tokens at positions t0..t0+k-1 (batched).

        Mirrors model_ref._layer_multi's attn branch: HC read per token, batched
        dense causal attention (scoreh_attention_batch_dev), HC write per token.
        The per-token q/k/v projections read the shared read buffer immediately
        (stream-ordered), so only the inject vectors + the attention buffers need
        per-token slots. GDN layers use the per-token loop in forward_multi.
        """
        c = self.cfg
        b = f"blk.{l}."
        HC = c.hc_count
        NH, NKV, HD = c.n_head, c.n_head_kv, c.head_dim
        k = len(streams)
        sfx = f"_{l}_{k}"   # sizes depend on k; keep buffer names size-distinct
        injs = self._buf(f"ab_inj{sfx}", k * HC * 4)
        qkv_gate = self._buf(f"ab_qkv_gate{sfx}", k * NH * 2 * HD * 4)
        k_out = self._buf(f"ab_k_out{sfx}", k * NKV * HD * 4)
        v_out = self._buf(f"ab_v_out{sfx}", k * NKV * HD * 4)
        q_buf = self._buf(f"ab_q{sfx}", k * NH * HD * 4)
        k_buf = self._buf(f"ab_k{sfx}", k * NKV * HD * 4)
        # One upload for the whole tile: `_rope_dev` would host-write the shared rope buffer
        # inside the loop, and a host copy does not join the stream order, so the queued
        # kernels for token i-1 could read it while the host overwrites it for token i.
        rope = self._rope_block(t0, k)
        for i in range(k):
            x, ij = self._gr_read(f"blk.{l}.hc_attn_", streams[i])
            # keep this token's inject; the shared "inj" buffer is overwritten
            bindings.dev_call("scoreh_kv_append_dev", injs + i * HC * 4, ij, 0, HC)
            self._gemv_w(b + "attn_q.weight", x, qkv_gate + i * NH * 2 * HD * 4,
                         c.hidden, NH * 2 * HD)
            self._gemv_w(b + "attn_k.weight", x, k_out + i * NKV * HD * 4, c.hidden, NKV * HD)
            self._gemv_w(b + "attn_v.weight", x, v_out + i * NKV * HD * 4, c.hidden, NKV * HD)
            if self._qsa_dense_pool:
                # forward_multi is dense-only, but its tokens become the dense
                # window of any later sparse forward: pool their blocks too.
                self._qsa_dense_token(l, x, None, t0 + i + 1)
            cd, sd = rope[0] + i * rope[2], rope[1] + i * rope[2]
            bindings.dev_call("scoreh_norm_rope_dev", qkv_gate + i * NH * 2 * HD * 4,
                              self._wdev(b + "attn_q_norm.weight"), cd, sd,
                              q_buf + i * NH * HD * 4, NH, HD, 2 * HD, c.rope_dim, c.rms_eps, 1)
            bindings.dev_call("scoreh_norm_rope_dev", k_out + i * NKV * HD * 4,
                              self._wdev(b + "attn_k_norm.weight"), cd, sd,
                              k_buf + i * NKV * HD * 4, NKV, HD, HD, c.rope_dim, c.rms_eps, 1)
            ks, vs = self._kv_slot(l, t0 + i)
            # Store through the same kernels the per-token path uses: kv_append_dev is a
            # float->float copy (fine for snapshots) and wrote NKV*HD*4 bytes into an f16 row
            # of NKV*HD*2, spilling into the following rows so attention read garbage.
            if self._kv_q8:
                bindings.dev_call("scoreh_kv_append_pos_q8_dev", ks, self._pos_dev,
                                  k_buf + i * NKV * HD * 4, 0, NKV * HD)
                bindings.dev_call("scoreh_kv_append_pos_q8_dev", vs, self._pos_dev,
                                  v_out + i * NKV * HD * 4, 0, NKV * HD)
            else:
                rb = self._kv_row_bytes(NKV * HD)
                fmt = 1 if self._kv_f16 else 0
                bindings.dev_call("scoreh_kv_store_nc_dev", ks, k_buf + i * NKV * HD * 4,
                                  NKV * HD, rb, 1, fmt)
                bindings.dev_call("scoreh_kv_store_nc_dev", vs, v_out + i * NKV * HD * 4,
                                  NKV * HD, rb, 1, fmt)
        T = t0 + k
        attn_out = self._buf(f"ab_attn_out{sfx}", k * NH * HD * 4)
        # The KV cache is f16 by default; the f32 kernel would read halves as floats (this
        # is why forward_multi returned wrong argmaxes and spec stayed off).
        if self._kv_f16:
            bindings.dev_call("scoreh_attention_verify_h_dev", q_buf, self._kv[l][0],
                              self._kv[l][1], attn_out, k, T, t0, NH, NKV, HD,
                              float(HD) ** -0.5)
        else:
            bindings.dev_call("scoreh_attention_batch_dev", q_buf, self._kv[l][0],
                              self._kv[l][1], attn_out, k, T, t0, NH, NKV, HD,
                              float(HD) ** -0.5)
        gated = self._buf(f"ab_gated{sfx}", k * NH * HD * 4)
        branch = self._buf(f"ab_branch{sfx}", k * c.hidden * 4)
        for i in range(k):
            bindings.dev_call("scoreh_gate_mul_dev", attn_out + i * NH * HD * 4,
                              qkv_gate + i * NH * 2 * HD * 4, gated + i * NH * HD * 4,
                              NH, HD, 2 * HD)
            self._gemv_w(b + "attn_output.weight", gated + i * NH * HD * 4,
                         branch + i * c.hidden * 4, NH * HD, c.hidden)
        for i in range(k):
            self._gr_write(streams[i], branch + i * c.hidden * 4, injs + i * HC * 4)

    def forward_multi(self, token_ids: list[int], argmax_only: bool = False):
        """Batched multi-token forward (spec verify); mirrors model_ref.forward_multi.

        Continues from the current state and leaves the KV/GDN/conv caches + t
        exactly as sequential forward() would. Only full attention is batched;
        GDN (recurrent) / MoE / HC run per token in stream order. Dense regime
        only (T <= idx_top_k). Returns per-token next-position logits, or with
        ``argmax_only`` the per-token greedy argmax (device topk + 4-byte read).
        """
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        k = len(token_ids)
        if k == 0:
            return []

        if self._graph_mode:
            raise NotImplementedError("forward_multi: not supported in CUDA-graph mode")
        t0 = self.t
        if t0 + k > c.idx_top_k:
            raise NotImplementedError(
                f"forward_multi dense regime only (T={t0 + k} > idx_top_k={c.idx_top_k}); "
                "use sequential forward() for long contexts")
        streams: list[int] = []
        for i, tid in enumerate(token_ids):
            emb = self.W.tensor("token_embd.weight")[:, tid].astype(np.float32)
            emb_dev = self._buf(f"fm_emb_{i}", HID * 4)
            bindings.vram_write(emb_dev, emb)
            sp = self._buf(f"fm_streams_{i}", HC * HID * 4)
            bindings.dev_call("scoreh_broadcast_dev", emb_dev, sp, HC, HID)
            streams.append(sp)
        for l in range(c.n_layers):
            if self.ple is not None and l in c.ple_layers:
                # PLE steps per token IN ORDER at the layer head (the sequential
                # forward() semantics). _ple_step advances the host-side n-gram
                # history and conv ring per call, so calling it here for tokens
                # 0..k-1 leaves the state exactly as sequential would.
                for i, tid in enumerate(token_ids):
                    self._ple_step(tid, streams[i])
            if c.recurrent[l]:
                for i in range(k):
                    # The GDN recurrence indexes its conv ring by self.t, so each token of the
                    # tile must advance it; leaving it at t0 made all k tokens share one ring
                    # slot and the verify disagreed with the per-token path.
                    self.t = t0 + i
                    x, ij = self._gr_read(f"blk.{l}.hc_attn_", streams[i])
                    y = self._gdn(l, x)
                    self._gr_write(streams[i], y, ij)
            else:
                self._attn_batch(l, streams, t0)
            for i in range(k):
                x, ij = self._gr_read(f"blk.{l}.hc_ffn_", streams[i])
                y = self._moe(l, x)
                self._gr_write(streams[i], y, ij)
        self._last_streams = streams[-1]   # device hidden for the MTP spec draft
        out: list = []
        for i in range(k):
            if argmax_only:
                out.append(self._argmax_dev(self._head(streams[i])))
            else:
                logits = np.empty(c.vocab, dtype=np.float32)
                bindings.vram_read(logits, self._head(streams[i]))
                out.append(logits)
        self.t = t0 + k
        return out

    # ---- MTP draft block (blk.40) on device -- tuned mechanics (scoreh/mtp.py) ----
    def _wdev_p1(self, name: str) -> int:
        """Device copy of (weight + 1): the reference engine MTP runtime applies norms as (1+w)."""
        key = name + "|p1"
        p = self._dev_w.get(key)
        if p is None:
            flat = self._flat(name) + np.float32(1.0)
            p = self._alloc(flat.nbytes, key)
            bindings.vram_write(p, flat)
            self._dev_w[key] = p
        return p

    def _mtp_fuse(self, hidden: int, token_id: int) -> int:
        """MTP input fusion: per stream, eh_proj @ [rms(e)*(1+enorm) ; rms_all(R)*(1+hnorm)].

        hnorm's RMS spans the WHOLE residual (hc*hidden), not per stream (the reference engine
        core/mtp.hpp). ``hidden`` may alias the returned buffer: h_n is extracted
        before the fused buffer is overwritten (stream-ordered), so it is safe.
        """
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        b = f"blk.{c.n_layers}."
        e = self.W.tensor("token_embd.weight")[:, token_id].astype(np.float32)
        e_dev = self._buf("mtp_e", HID * 4)
        bindings.vram_write(e_dev, e)
        e_n = self._buf("mtp_e_n", HID * 4)
        bindings.dev_call("scoreh_hc_norm_dev", e_dev,
                          self._wdev_p1(b + "nextn.enorm.weight"), e_n, 1, HID, c.rms_eps)
        h_n = self._buf("mtp_h_n", HC * HID * 4)
        bindings.dev_call("scoreh_hc_norm_dev", hidden,
                          self._wdev_p1(b + "nextn.hnorm.weight"), h_n, 1, HC * HID, c.rms_eps)
        fused = self._buf("mtp_fused", HC * HID * 4)
        xc = self._buf("mtp_xc", 2 * HID * 4)
        for i in range(HC):
            bindings.dev_call("scoreh_kv_append_dev", xc, e_n, 0, HID)
            bindings.dev_call("scoreh_kv_append_dev", xc + HID * 4, h_n + i * HID * 4, 0, HID)
            self._gemv_w(b + "nextn.eh_proj.weight", xc, fused + i * HID * 4, 2 * HID, HID)
        return fused

    def _mtp_block(self, streams: int) -> int:
        """One MTP transformer block at blk.40 (attn + MoE); self.t = cell position."""
        c = self.cfg
        l = c.n_layers
        b = f"blk.{l}."
        x1, inj1 = self._gr_read(b + "hc_attn_", streams)
        y1 = self._attn(l, x1)
        self._gr_write(streams, y1, inj1)
        x2, inj2 = self._gr_read(b + "hc_ffn_", streams)
        y2 = self._moe(l, x2)
        self._gr_write(streams, y2, inj2)
        return streams

    def _mtp_head(self, streams: int) -> int:
        """hc_head low-rank read (no inject) -> shared lm_head -> logits (device pointer).

        Mirrors _head's fast-mode choice: the int8 dp4a path (already uploaded
        for the main head) instead of a second bf16 copy of output.weight —
        fast+PLE left no VRAM for a 0.95GB duplicate, and the draft logits only
        need the argmax."""
        c = self.cfg
        x, _ = self._gr_read(f"blk.{c.n_layers}.nextn.hc_head_", streams, inject=False)
        logits_dev = self._buf("mtp_logits", c.vocab * 4)
        if self.fast:
            wp, ws = self._wint8("output.weight")
            bindings.dev_call("scoreh_gemv_int8_dev", wp, ws, x, logits_dev,
                              c.hidden, c.vocab)
        else:
            self._gemv_w("output.weight", x, logits_dev, c.hidden, c.vocab)
        return logits_dev

    def mtp_step(self, hidden: int, token_id: int, pos: int) -> tuple[int, int]:
        """One MTP draft step -> (logits device pointer, updated hidden streams).

        ``pos`` is the cell position: attn(40) ropes q/k and slots its KV at
        ``pos`` against the MTP layer's own KV; the trunk counter is restored
        afterwards. The updated hidden (block output) feeds the next draft step.
        """
        saved = self.t
        self.t = pos
        try:
            out = self._mtp_block(self._mtp_fuse(hidden, token_id))
            logits = self._mtp_head(out)
        finally:
            self.t = saved
        return logits, out

    def mtp_prefill(self, rows: int, n: int, tokens: list[int]) -> None:
        """Build the MTP KV context: cell i = (rows[i], tokens[i]) at rope i, i < n."""
        c = self.cfg
        stride = c.hc_count * c.hidden * 4
        saved = self.t
        try:
            for i in range(n):
                self.t = i
                self._mtp_block(self._mtp_fuse(rows + i * stride, tokens[i]))
        finally:
            self.t = saved

    def forward_graph(self, token_id: int, argmax_only: bool = False):
        """step4 orchestration — replay the captured decode-step CUDA graph.

        Per token: emb/rope host writes + logits read are OUTSIDE the graph
        (scoreh_vram_write/read are sync memcpys -> uncapturable); the graph
        holds only device kernels (broadcast -> layers -> head -> pos_bump).
        Captured once on first call, replayed per token -> one launch replaces
        the ~1517 per-token ctypes calls (the 97% launch-overhead bottleneck).

        Use EXCLUSIVELY for graphed decode (sets _graph_mode/_dev_pos); do not
        interleave with forward(). Prereqs:
          * fast mode (sync-free MoE; ~22GB, the reference engine stopped)
          * _kv_prealloc >= dense seq len (stable KV base for capture)
          * WARM caches — run one plain forward() then reset() before the first
            call: the lazy uploads (_wdev/_etable/_gdn) issue sync vram_write
            that would invalidate capture if it fires inside the captured region
          * DENSE context only (T <= idx_top_k); longer contexts must use
            forward() (the QSA path is data-dependent, not graph-capturable)
          * PLE-on is supported: the post-op is all-device (scoreh_ple_post_dev);
            the per-token host work adds the n-gram emb write (hash/gather on
            the host, like the token emb). Warm the PLE uploads with one eager
            forward() before the first capture, like the trunk weights.
        """
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        if self._kv_offload and self.t >= c.idx_top_k:
            raise RuntimeError(
                f"forward_graph is limited to the dense window t < {c.idx_top_k} "
                f"(got t={self.t}); the host tier uses the eager QSA path")
        self._graph_mode = True        # _attn reads precomputed rope (no host write in-graph)
        self._dev_pos = True           # device-side KV pos + attention T
        if self._pos_dev == 0:         # one-time: device pos counter + fixed KV cap
            self._pos_dev = self._alloc(8, "pos counter")
            bindings.vram_write(self._pos_dev, np.zeros(2, dtype=np.int32))
            # The captured graph freezes the KV base, so the buffer must cover the
            # whole context: with the cap at idx_top_k any request whose answer ran
            # past 2048 had to skip the graph (measured 117 -> 83 tok/s).
            _cap = max(c.idx_top_k, int(getattr(self, "_graph_cap", 0) or 0))
            if self._kv_offload:
                _cap = self._kv_resident
            if self._kv_prealloc < _cap:
                self._kv_prealloc = _cap
            # A prior forward() warm-up allocates the KV at the default 64 slots;
            # the graph freezes KV pointers at capture, so a mid-replay grow would
            # desync it (illegal access past pos 64). Re-allocate the too-small
            # buffers at the fixed cap BEFORE the capture - cudaMalloc is illegal
            # while a stream is capturing, so this must happen outside it. The old
            # buffers stay tracked (freed at close), matching the grow path.
            for _l in list(self._kv):
                if self._kv[_l][2] < self._kv_prealloc:
                    # rc224: free the old K/V blocks before dropping the entry. They
                    # used to "stay tracked (freed at close)" -- i.e. the previous
                    # capacity leaked for the whole session: a 20K cold prompt grows
                    # KV to ~20610, then the next short request's graph prealloc adds
                    # 40960 without freeing it (~0.42GB f16 lost, measured). Nothing
                    # references these blocks any more: this is the cold capture path
                    # right after the warm-up forward() + reset().
                    for _old in (self._kv[_l][0], self._kv[_l][1]):
                        bindings.vram_free(_old)
                        if _old in self._tracked:
                            self._tracked.remove(_old)
                    self._kv.pop(_l)
            for _l in range(c.n_layers):
                if not c.recurrent[_l]:
                    self._kv_slot(_l, 0)    # pre-allocate at fixed cap, outside capture
        # --- per-token setup (host, OUTSIDE the graph) ---
        emb = self.W.tensor("token_embd.weight")[:, token_id].astype(np.float32)
        emb_dev = self._buf("emb", HID * 4)
        bindings.vram_write(emb_dev, emb)
        ple_emb_dev = 0
        ple_emb_k = 0
        if self.ple is not None:
            # n-gram emb (host hash/gather, advances the history) -> fixed buffer
            ple_emb = self.ple.emb.embedding(token_id)
            ple_emb_dev = self._buf("ple_emb", ple_emb.size * 4)
            bindings.vram_write(ple_emb_dev, ple_emb)
            ple_emb_k = ple_emb.size
        self._rope_dev(self.t)         # write cd/sd for position t (host)
        streams = self._buf("streams", HC * HID * 4)
        logits_dev = self._buf("logits", c.vocab * 4)
        # --- capture the device-kernel sequence once, then replay ---
        def _capture(slot: int) -> None:
            """Capture one step into a slot, always closing the capture region.

            A launch that fails inside cudaStreamBeginCapture leaves the stream
            capturing, which poisons every later call (vram_trim refuses, for one), so
            the region is closed on the error path before the original error escapes.
            """
            bindings.dev_call("scoreh_graph_begin_slot", slot)
            try:
                self._capture_body(streams, emb_dev, ple_emb_dev, ple_emb_k, logits_dev)
            except BaseException:
                try:
                    bindings.dev_call("scoreh_graph_end_capture")
                except Exception:  # noqa: BLE001
                    pass
                raise

        if not self._graph_captured:
            if self._qsa_dense_pool:
                # the captured dense step now stores raw idx_k and pools blocks;
                # every pointer it writes must exist before cudaStreamBeginCapture
                self._qsa_dense_prepare()
            # A Q8_1 activation image cached by an earlier eager step must not be
            # reused without its quantize node being recorded: clear the cache so
            # the first mmvq of each HC-read window captures the quantize kernel.
            # The image buffers themselves already exist from the warm-up forward.
            self._act_img.clear()
            _capture(0)
            self._graph_captured = True
            self._graph_sparse_captured = False   # slot 0 now holds the dense sequence
            self._decode_warm = True
        bindings.dev_call("scoreh_graph_launch")
        # --- per-token output (host, OUTSIDE the graph) ---
        if argmax_only:
            # greedy decode only needs the token: device argmax + 4-byte read
            # instead of a 1 MB logits D2H and the host sampler
            tok = self._argmax_dev(logits_dev)
            self.t += 1
            return tok
        logits = np.empty(c.vocab, dtype=np.float32)
        bindings.vram_read(logits, logits_dev)
        self.t += 1
        return logits

    def sparse_graph_min_ctx(self) -> int:
        """Largest context T the sparse decode graph can replay at.

        Bounded by the GPU KV ring (`kv_resident`; rows beyond it live on the host
        tier and would need the tiered gather) and by the in-block top-k sort
        (QSA_BLOCK_CAP blocks x cr tokens).  T beyond either cap stays eager.
        """
        c = self.cfg
        return min(self._kv_resident, QSA_BLOCK_CAP * c.idx_compress_ratio)

    def sparse_graph_eligible(self) -> bool:
        """Whether the current decode step may run through the sparse CUDA graph.

        Scope: f16 KV with host offload, context inside the GPU ring, and only after
        a single-token forward() has warmed the per-token buffers and head weights.
        Sampler eligibility stays with the engine (the graph step is argmax-only, so
        only greedy / greedy+repetition-penalty requests use it).  `SCOREH_SPARSE_GRAPH=0`
        disables it.
        """
        c = self.cfg
        if os.environ.get("SCOREH_SPARSE_GRAPH", "1") == "0":
            return False
        return (self._decode_warm and self._kv_f16 and self._kv_offload
                and not self._kv_q8
                and self.t + 1 > c.idx_top_k
                and self.t + 1 <= self.sparse_graph_min_ctx())

    def _prepare_sparse_capture(self) -> None:
        """Allocate everything the sparse decode step touches, before capture.

        A capture region may not allocate or do a host->device write, and the
        buffers must cover every replay position (up to sparse_graph_min_ctx), not
        just the position the capture happens at: the pooled block table, the
        block-score scratch and the block-start RoPE table are therefore grown to
        the full block cap here.  Growing them frees the old blocks, and the
        helpers drop any captured graph that referenced them (`_drop_graphs`).
        The single-token buffers and head weights come from the warm-up forward()
        (`_decode_warm`); the sparse-only ones are created here.
        """
        c = self.cfg
        cr = c.idx_compress_ratio
        cap_blocks = max(1, self.sparse_graph_min_ctx() // cr)
        if self._sparse_qp == 0:
            self._sparse_qp = self._alloc(5 * 4, "qsa sparse qp")
            bindings.vram_write(self._sparse_qp, np.zeros(5, dtype=np.int32))
        for l in range(c.n_layers):
            if c.recurrent[l]:
                continue
            self._idx_window(l)
            self._block_k(l, cap_blocks)
            # the pool node is recorded on every step (it early-returns on device
            # when T % cr != 0), so k_norm must be resident even at T % cr != 0
            self._wdev(f"blk.{l}.indexer.k_norm.weight")
            # only touched past idx_top_k; the warm-up forward() never ran there
            for w in ("indexer.q_proj.weight", "indexer.k_proj.weight",
                      "indexer.q_norm.weight", "indexer.k_norm.weight"):
                self._wdev(f"blk.{l}.{w}")
        self._scores_dev(cap_blocks)
        self._ensure_rope_blk_tab(cap_blocks)
        IH, ID = c.idx_heads, c.idx_head_dim
        nkv_hd = c.n_head_kv * c.head_dim
        cap_tok = (c.idx_top_k // cr) * cr + cr
        self._buf("qsa_iq_raw", IH * ID * 4)
        self._buf("qsa_ik_raw", ID * 4)
        self._buf("qsa_iq", IH * ID * 4)
        self._buf("qsa_sel", (c.idx_top_k // cr) * 4)
        wide = 2 if self._kv_f16 else 4
        self._buf("qsa_Kg", cap_tok * nkv_hd * wide)
        self._buf("qsa_Vg", cap_tok * nkv_hd * wide)
        # split-KV masked attention (f16 chain) scratch + the attention output
        S = 8
        self._buf("qsa_pv", S * c.n_head * c.head_dim * 4)
        self._buf("qsa_l", S * c.n_head * 4)
        self._buf("qsa_m", S * c.n_head * 4)
        self._buf("attn_out", c.n_head * c.head_dim * 4)

    def forward_graph_sparse(self, token_id: int, argmax_only: bool = False):
        """Step the QSA (sparse-context) decode through a captured CUDA graph.

        The graph is captured on the first call past idx_top_k (after the prompt's
        prefill has built the dense-window block keys) and replayed for every later
        token while T stays inside the GPU KV ring.  Every position-dependent scalar
        (KV row, QSA rolling-window slot, n_complete / n_sel / tail_start / G / T,
        the dense-window pool's block index) is read on the device from `_pos_dev`,
        so the same recording serves any position T in (idx_top_k, min_ctx].

        Only one graph exists at a time: this capture replaces the dense graph in
        slot 0 and clears `_graph_captured`, so a later dense replay can only happen
        after a fresh dense capture (whose frozen pointers are then current).  The
        rope cos/sin buffers are rewritten on the host before every call, like the
        dense graph; the logits argmax / read is outside the graph.
        """
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        if not (self._decode_warm and self._kv_f16 and self._kv_offload
                and not self._kv_q8):
            raise RuntimeError(
                "forward_graph_sparse requires a warm f16-KV offload model")
        if not (c.idx_top_k < self.t + 1 <= self.sparse_graph_min_ctx()):
            raise RuntimeError(
                f"forward_graph_sparse supports {c.idx_top_k} < T <= "
                f"{self.sparse_graph_min_ctx()} (got T={self.t + 1}); use eager")
        self._graph_mode = True
        self._dev_pos = True
        if self._pos_cache != self.t:
            self._pos_ptr(self.t)      # only after a dense replay/eager phase is it stale
        # --- per-token setup (host, OUTSIDE the graph) ---
        emb = self.W.tensor("token_embd.weight")[:, token_id].astype(np.float32)
        emb_dev = self._buf("emb", HID * 4)
        bindings.vram_write(emb_dev, emb)
        ple_emb_dev = 0
        ple_emb_k = 0
        if self.ple is not None:
            ple_emb = self.ple.emb.embedding(token_id)
            ple_emb_dev = self._buf("ple_emb", ple_emb.size * 4)
            bindings.vram_write(ple_emb_dev, ple_emb)
            ple_emb_k = ple_emb.size
        self._rope_dev(self.t)
        streams = self._buf("streams", HC * HID * 4)
        logits_dev = self._buf("logits", c.vocab * 4)

        def _capture_sparse() -> None:
            """Capture the sparse step into slot 0; always close the capture region."""
            bindings.dev_call("scoreh_graph_begin_slot", 0)
            try:
                self._qp_active = self._sparse_qp
                self._capture_body(streams, emb_dev, ple_emb_dev, ple_emb_k, logits_dev)
            except BaseException:
                try:
                    bindings.dev_call("scoreh_graph_end_capture")
                except Exception:  # noqa: BLE001
                    pass
                raise
            finally:
                self._qp_active = 0
                self._force_sparse = False
                self._force_dense = False

        if not self._graph_sparse_captured:
            # slot 0 is about to be replaced: the dense graph (if any) is gone
            self._graph_captured = False
            self._graph_sparse_captured = False
            self._prepare_sparse_capture()
            self._act_img.clear()      # capture each window's quantize node (see forward_graph)
            _capture_sparse()
            self._graph_sparse_captured = True
        bindings.dev_call("scoreh_graph_begin_slot", 0)
        bindings.dev_call("scoreh_graph_launch")
        # --- per-token output (host, OUTSIDE the graph) ---
        if argmax_only:
            tok = self._argmax_dev(logits_dev)
            self.t += 1
            self._pos_cache = self.t     # pos_bump advanced pos_dev to the new t
            return tok
        logits = np.empty(c.vocab, dtype=np.float32)
        bindings.vram_read(logits, logits_dev)
        self.t += 1
        self._pos_cache = self.t
        return logits

    def _ensure_rope_blk_tab(self, need: int = 0) -> tuple[int, int]:
        """cos/sin for every block-start position (grows with n_complete; rc210).

        The pool needs the angle at (b * cr) for block b only, so a table indexed by b
        replaces one synchronous host write per completed block per layer -- measured at
        10,240 writes and 6.5 s of a 4096-token prefill before rc155. The table used
        to be fixed at QSA_BLOCK_CAP = 8192 blocks (32,768 tokens at cr=4); a longer
        prompt indexed past it. It now doubles on demand (need = n_complete).
        """
        c = self.cfg
        cap = self._rope_blk_cap
        if self._rope_blk_tab and need <= cap:
            return (self._rope_blk_tab,
                    self._rope_blk_tab + cap * c.rope_dim * 4)
        newcap = QSA_BLOCK_CAP
        while newcap < need:
            newcap *= 2
        pos = (np.arange(newcap, dtype=np.float32) * c.idx_compress_ratio)[:, None]
        f = pos * self._inv_freq[None, :]
        cos = np.concatenate([np.cos(f), np.cos(f)], axis=1).ravel()
        sin = np.concatenate([np.sin(f), np.sin(f)], axis=1).ravel()
        self._rope_blk_tab = self._buf("rope_blk_tab", newcap * 2 * c.rope_dim * 4)
        self._rope_blk_cap = newcap
        bindings.vram_write(self._rope_blk_tab,
                            np.concatenate([cos, sin]).astype(np.float32))
        self._drop_graphs()   # the table moved; captured pool nodes point at the old one
        return (self._rope_blk_tab,
                self._rope_blk_tab + newcap * c.rope_dim * 4)

    # ---- prompt-prefix KV snapshot / restore (rc213, P1a prefix cache) --------
    def snapshot_state(self) -> dict:
        """Capture the per-position model state at the current boundary `self.t`.

        Engine's prompt-prefix cache stores this after each prefill checkpoint and
        restores it when a later request starts with the same K tokens (the DSH
        system prompt + tools is ~15.5K tokens, identical for every session), so
        only the suffix has to be prefilled. Captures everything that depends on
        the consumed prefix: KV rows, GDN recurrent/conv state, PLE ring + n-gram
        history, QSA indexer window / pooled block keys, the position.
        """
        c = self.cfg
        t = int(self.t)
        # The prefill kernels run on g_stream asynchronously; the snapshot reads
        # below are synchronous copies, so drain the queue first or the last chunks
        # can be caught half-written (a state that is stale by a few tokens).
        bindings.sync()
        nkv_hd = c.n_head_kv * c.head_dim
        rb = self._kv_row_bytes(nkv_hd)
        idim = c.idx_head_dim
        cr = c.idx_compress_ratio
        n_complete = t // cr
        snap: dict = {"snap_schema": PROMPT_SNAPSHOT_SCHEMA, "t": t,
                      "kv_fmt": self._kv_fmt,
                      "cfg_idx_top_k": int(c.idx_top_k),
                      "cfg_kv_offload": bool(self._kv_offload),
                      "cfg_kv_resident": int(self._kv_resident),
                      "cfg_idx_raw_layout": "cr+C",
                      "kv": {}, "gdn": {},
                      "conv": {}, "idx": {}, "blk": {}, "n_complete": n_complete,
                      # Blocks 0..idx_top_k/cr-1 are only populated by the dense
                      # pool path; a snapshot written without it (older builds or
                      # SCOREH_QSA_DENSE_POOL=0) must not be restored into a state
                      # whose sparse top-k now expects real dense block keys.
                      "qsa_dense_pool": bool(self._qsa_dense_pool),
                      "ple_hist": None, "ple_ring": None, "bytes": 0}
        nb = 0
        if t > 0:
            if self._kv_offload:
                # The host mirror is the authoritative full copy; only graph-
                # written rows can be missing, so backfill those before copying.
                if t > self._kv_host_upto:
                    self._kv_host_sync(t)
                for l in self._kv:
                    he = self._kv_host.get(l)
                    if he is None:
                        raise HostKVError(
                            f"snapshot: host KV mirror for layer {l} is missing at t={t}")
                    k = np.array(he["k"][:t * rb], dtype=np.uint8, copy=True)
                    v = np.array(he["v"][:t * rb], dtype=np.uint8, copy=True)
                    snap["kv"][l] = (k, v)
                    nb += k.nbytes + v.nbytes
            else:
                for l, ent in self._kv.items():
                    k = np.empty(t * rb, dtype=np.uint8)
                    v = np.empty(t * rb, dtype=np.uint8)
                    bindings.vram_read(k, ent[0])
                    bindings.vram_read(v, ent[1])
                    snap["kv"][l] = (k, v)
                    nb += k.nbytes + v.nbytes
        gd = c.gdn_v_heads * c.gdn_state * c.gdn_state * 4
        for l in sorted(self._gdn_states):
            a = np.empty(gd, dtype=np.uint8)
            bindings.vram_read(a, self._gdn_states[l])
            snap["gdn"][l] = a
            nb += a.nbytes
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        cd = (c.conv_kernel - 1) * conv_dim * 4
        for l in sorted(self._conv):
            a = np.empty(cd, dtype=np.uint8)
            bindings.vram_read(a, self._conv[l])
            snap["conv"][l] = a
            nb += a.nbytes
        iw = cr * idim * 4
        for l, p_ in sorted(self._idx_raw.items()):
            a = np.empty(iw, dtype=np.uint8)
            bindings.vram_read(a, p_)
            snap["idx"][l] = a
            nb += a.nbytes
        bk = n_complete * idim * 4
        if bk > 0:
            for l in sorted(self._blk_k):
                a = np.empty(bk, dtype=np.uint8)
                bindings.vram_read(a, self._blk_k[l][0])
                snap["blk"][l] = a
                nb += a.nbytes
        if self._ple_ring_p:
            c2 = self.cfg
            state_len = (c2.ple_conv_kernel - 1) * c2.ple_ngram_size
            n = state_len * c2.hc_count * c2.hidden * 4
            ring = np.empty(n, dtype=np.uint8)
            bindings.vram_read(ring, self._ple_ring_p)
            head = np.empty(1, dtype=np.int32)
            bindings.vram_read(head, self._ple_head_p)
            snap["ple_ring"] = (ring, head)
            nb += ring.nbytes + head.nbytes
        if self.ple is not None:
            snap["ple_hist"] = list(self.ple.emb.hist)
            # PleNgramEmbedding.t is the absolute position of the next token: the
            # EOS-segment rule (shifted_tokens) forces the shifted tokens to EOS
            # while t < 1 / t < 2. Restoring hist without t made the first two tokens
            # after a restore look like a sequence start -> wrong n-gram rows.
            snap["ple_t"] = int(self.ple.emb.t)
            cs = getattr(self.ple, "conv_state", None)
            snap["ple_conv_state"] = None if cs is None else np.array(cs, copy=True)
        snap["bytes"] = nb
        return snap

    def restore_state(self, snap: dict) -> None:
        """Restore `snapshot_state()` and continue the prefill at its boundary.

        Buffers are grown ahead of the write when needed (their base may move); the
        captured graph holds frozen KV pointers, so the capture is dropped and the
        next cold short request re-captures it.
        """
        t = int(snap["t"])
        if not prompt_snapshot_compatible(
                snap, kv_fmt=self._kv_fmt, idx_top_k=self.cfg.idx_top_k,
                kv_offload=self._kv_offload, kv_resident=self._kv_resident,
                qsa_dense_pool=self._qsa_dense_pool):
            raise ValueError("prefix snapshot schema/config mismatch "
                             "(old/corrupt cache or different engine config)")
        bindings.sync()   # let any in-flight eager work finish before we overwrite state
        self.reset()
        last = max(t - 1, 0)
        if self._kv_offload:
            W = self._kv_resident
            nkv_hd = self.cfg.n_head_kv * self.cfg.head_dim
            rb = self._kv_row_bytes(nkv_hd)
            for l, (k, v) in snap["kv"].items():
                he = self._kv_host_ensure(l, last)   # full mirror rows 0..t-1
                he["k"][:t * rb] = k
                he["v"][:t * rb] = v
                self._kv_slot(l, 0)                  # allocate the GPU ring
                ent = self._kv[l]
                start = max(0, t - W)                # ring holds [start, t)
                n = t - start
                if start == 0:
                    bindings.vram_write(ent[0], k[:n * rb])
                    bindings.vram_write(ent[1], v[:n * rb])
                else:
                    slot0 = start % W
                    first = min(n, W - slot0)
                    if first > 0:
                        a, b = start * rb, (start + first) * rb
                        bindings.vram_write(ent[0] + slot0 * rb, k[a:b])
                        bindings.vram_write(ent[1] + slot0 * rb, v[a:b])
                    rem = n - first
                    if rem > 0:
                        a, b = (start + first) * rb, t * rb
                        bindings.vram_write(ent[0], k[a:b])
                        bindings.vram_write(ent[1], v[a:b])
            self._kv_host_upto = t
        else:
            for l, (k, v) in snap["kv"].items():
                self._kv_slot(l, last)          # creates / grows the layer's KV to cover t
                bindings.vram_write(self._kv[l][0], k)
                bindings.vram_write(self._kv[l][1], v)
        for l, a in snap["gdn"].items():
            bindings.vram_write(self._gdn_state(l), a)
        for l, a in snap["conv"].items():
            bindings.vram_write(self._conv_hist(l), a)
        for l, a in snap["idx"].items():
            bindings.vram_write(self._idx_window(l), a)
        nc = int(snap["n_complete"])
        for l, a in snap["blk"].items():
            bindings.vram_write(self._block_k(l, nc), a)
        pr = snap.get("ple_ring")
        if pr is not None and self.ple is not None:
            ring, head = self._ple_ring()
            bindings.vram_write(ring, pr[0])
            bindings.vram_write(head, pr[1])
        if snap.get("ple_hist") is not None and self.ple is not None:
            self.ple.emb.hist = list(snap["ple_hist"])
            self.ple.emb.t = int(snap.get("ple_t", 0))
            cs = getattr(self.ple, "conv_state", None)
            if cs is not None and snap.get("ple_conv_state") is not None:
                cs[:] = snap["ple_conv_state"]
        if nc > 0:
            self._ensure_rope_blk_tab(nc)
        self.t = t
        if self._pos_dev:
            bindings.vram_write(self._pos_dev, np.array([t, 0], dtype=np.int32))
            self._pos_cache = t
        self._drop_graphs()

    def _capture_body(self, streams: int, emb_dev: int, ple_emb_dev: int,
                      ple_emb_k: int, logits_dev: int) -> None:
        """Record one decode step into graph slot 0.

        `_qp_active` selects the sparse (QSA) sequence: its first node derives
        n_complete / n_sel / tail_start / G / T from the device position counter, so
        every replay reads the scalars for its own position.  With `_qp_active == 0`
        the dense sequence is recorded (forced even when the capture happens past
        idx_top_k, because the dense graph is only replayed while t < idx_top_k).
        """
        c = self.cfg
        HC, HID = c.hc_count, c.hidden
        bindings.dev_call("scoreh_graph_begin_capture")
        sparse = bool(self._qp_active)
        self._force_sparse = sparse
        self._force_dense = not sparse
        if sparse:
            bindings.dev_call("scoreh_qsa_prep_dev", self._pos_dev, self._qp_active,
                              c.idx_compress_ratio, c.idx_top_k)
        elif self._qsa_dense_pool and self._dense_qp:
            # T for the dense indexer comes from the device pos counter, so the
            # captured raw-store slot and block index follow the replayed token.
            bindings.dev_call("scoreh_qsa_prep_dev", self._pos_dev, self._dense_qp,
                              c.idx_compress_ratio, c.idx_top_k)
        bindings.dev_call("scoreh_broadcast_dev", emb_dev, streams, HC, HID)
        for l in range(c.n_layers):
            if self.ple is not None and l in c.ple_layers:
                self._ple_post(streams, ple_emb_dev, ple_emb_k)
            self.layer(l, streams)
        xn = self._buf("head_xn", HC * HID * 4)
        bindings.dev_call("scoreh_hc_norm_dev", streams,
                          self._wdev("output_hc_norm.weight"), xn, HC, HID, c.rms_eps)
        lo_pre = self._buf("head_lo_pre", c.hc_low_rank * 4)
        self._gemv_w("output_hc_down.weight", xn, lo_pre, HC * HID, c.hc_low_rank)
        lo = self._buf("head_lo", c.hc_low_rank * 4)
        bindings.dev_call("scoreh_act_dev", lo_pre, lo, c.hc_low_rank, 0, 1.0 / HC)
        gate_pre = self._buf("head_gate_pre", HC * HID * 4)
        self._gemv_w("output_hc_up.weight", lo, gate_pre, c.hc_low_rank, HC * HID)
        hx = self._buf("head_x", HID * 4)
        bindings.dev_call("scoreh_hc_mix_dev", xn, gate_pre, hx, HC, HID)
        if self.fast:   # wide instruction-bound lm head -> int8 dp4a
            wp, ws = self._wint8("output.weight")
            bindings.dev_call("scoreh_gemv_int8_dev", wp, ws, hx, logits_dev,
                              c.hidden, c.vocab)
        else:
            self._gemv_w("output.weight", hx, logits_dev, c.hidden, c.vocab)
        bindings.dev_call("scoreh_pos_bump_dev", self._pos_dev, 1)
        bindings.dev_call("scoreh_graph_end_capture")
        self._qp_active = 0
        self._force_dense = False
        self._force_sparse = False

    def reset(self) -> None:
        # rc297: replaying a graph captured for a DIFFERENT request is unsafe even if
        # its device positions adapt: frozen pointers / per-request tables may belong
        # to the previous prompt. Drop both graph flags on every reset; the next
        # request re-captures on demand (only once per request for long prompts).
        if getattr(self, "_reset_isolation", True):
            self._drop_graphs()
            self._graph_mode = False
            self._dev_pos = False
            self._rope_blk_key = (-1, -1)
            self._act_img.clear()
        self.t = 0
        self._kv_host_upto = 0
        # zero GDN states + conv histories (KV beyond t is ignored)
        c = self.cfg
        n_gdn = c.gdn_v_heads * c.gdn_state * c.gdn_state * 4
        zeros_g = np.zeros(n_gdn // 4, dtype=np.float32)
        for p in self._gdn_states.values():
            bindings.vram_write(p, zeros_g)
        conv_dim = 2 * c.gdn_groups * c.gdn_state + c.gdn_v_heads * c.gdn_state
        zeros_c = np.zeros((c.conv_kernel - 1) * conv_dim, dtype=np.float32)
        for p in self._conv.values():
            bindings.vram_write(p, zeros_c)
        if self.ple is not None:   # n-gram history + conv ring restart empty
            self.ple.reset()
            if self._ple_ring_p:
                c2 = self.cfg
                state_len = (c2.ple_conv_kernel - 1) * c2.ple_ngram_size
                n = state_len * c2.hc_count * c2.hidden * 4
                bindings.vram_write(self._ple_ring_p, np.zeros(n // 4, dtype=np.float32))
                bindings.vram_write(self._ple_head_p, np.zeros(1, dtype=np.int32))
        if self._pos_dev:   # device-side pos counter must restart at 0
            bindings.vram_write(self._pos_dev, np.zeros(2, dtype=np.int32))
            self._pos_cache = -1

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

    def close(self) -> None:
        for p in self._tracked:
            bindings.vram_free(p)
        self._tracked.clear()
        self._dev_w.clear()
        self._dev_w_bf16.clear()
        self._dev_i8.clear()
        self._dev_exp.clear()
        self._slab.clear()
        self._bufs.clear()
        self._bufsize.clear()
        self._chunk_bufs.clear()
        self._chunk_lru.clear()
        self._chunk_ptrs.clear()
        self._chunk_C = 0
        self._gdn_states.clear()
        self._conv.clear()
        for he in self._kv_host.values():
            bindings.host_free(he["kh"])
            bindings.host_free(he["vh"])
        self._kv_host.clear()
        self._kv_host_upto = 0
        self._kv.clear()
        bindings.vram_trim()


# BF16 trunk weights: the pre-mmvq fallback for large quantized GEMV matrices
# (the reference engine-faithful bf16 projections). Router (ffn_gate_inp), norms/biases/conv/
# inject stay f32. Not used when the mmvq trunk is on (raw blocks are smaller).
_BF16_SUFFIXES = (
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "output.weight",
)


def _is_bf16(name: str) -> bool:
    return name.endswith(_BF16_SUFFIXES)


# mmvq quantized trunk GEMV: GGUF quant type -> mmvq decode GEMV kernel. The BF16
# set (_BF16_SUFFIXES) carries these types and is what the mmvq trunk reads as raw
# blocks; the small quantized tensors stay on the f32/bf16 path (see _gemv_w).
# The kernels are validated on real GGUF tensors (test_mmvq_real_gguf_gpu.py) and
# end-to-end by tools/prof_mmvq.py.
# Kernels that share one weight unpack across columns (used when ncols > 1).
_MMVQ_KERNEL_NC = {"Q5_K": "scoreh_mmvq_q5_K_nc_dev",
                    "Q8_0": "scoreh_mmvq_q8_0_nc_dev"}

_MMVQ_KERNEL = {
    "Q8_0": "scoreh_mmvq_q8_0_dev",
    "Q4_K": "scoreh_mmvq_q4_K_dev",
    "Q5_K": "scoreh_mmvq_q5_K_dev",
    "Q6_K": "scoreh_mmvq_q6_K_dev",
    "IQ4_XS": "scoreh_mmvq_iq4_XS_dev",
}

# Shared-expert matrices read as raw blocks under the opt-in mmvq_shared
# sub-option (kernel A/B: 1.43-1.92x of the f32 kernel, tools/prof_shared_expert.py).
# ffn_gate_inp_shexp is 1-D and deliberately absent (mmvq is 2-D only).
_SHARED_MMVQ_SUFFIXES = ("ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                         "ffn_down_shexp.weight")
