"""ScoreH weight access: GGUF (the reference engine dialect) -> named float32 tensors.

Reads the published Unsloth shards directly:
  shard1  trunk + experts + dense weights (+ in-file MTP blk.40)
  shard2  the PLE/Engram n-gram table (per_layer_token_embd.weight)

Layout facts (verified against the real files, 2026-12-07):
- GGUF shapes are [in, out, ...extra] with ne0 fastest; quant blocks run along
  ne0. A matmul is y = x @ W (no transpose); an embedding/head is a [hidden, vocab]
  table looked up / multiplied on the right.
- shard1 carries fused tensors; the split rules are exactly tools/qwen4_split_gguf.py
  (slices along the output dim ne1, byte-exact because blocks run along ne0):
    attn_qkv_gate   (ne1=12288) -> attn_qkv [0:8192] | attn_gate [8192:12288]
    ssm_beta_alpha  (ne1=64)    -> ssm_beta [0:32]   | ssm_alpha [32:64]
    hc_*_down_inject(ne1=260)   -> down [0:256]      | inject [256:260]
  attn_qkv itself is [q 0:2048 | k 2048:4096 | v 4096:8192]; the v (and z/gate)
  heads are already in ggml tiled order: v head p uses k/q head p % group_count.
- norm weights are stored as (1 + w): runtime multiplies them directly, no +1.
- GDN ssm_a is stored as -exp(A_log); ssm_dt.bias is dt_bias;
  g_t = ssm_a * softplus(x @ ssm_alpha + ssm_dt.bias).

Dequantization is on demand through dequant_ref (bit-exact with the CUDA kernels);
dequantized tensors are cached per name.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .dequant_ref import dequant_blocks
from .gguf import GGUFFile, GGUFError, TensorInfo

# fused-name split table: source name -> [(logical name, first col, end col)]
# column counts derive from the model config; these are the qwen4-35b-a3b numbers
# (qkv_w = 2*state*group + inner, beta_w = inner/state, lr = hc low_rank, hc = count).
_QKV_W = 2 * 128 * 16 + 4096      # 8192
_BETA_W = 4096 // 128             # 32
_LR = 256
_HC = 4


def fused_splits() -> dict[str, list[tuple[str, int, int]]]:
    out: dict[str, list[tuple[str, int, int]]] = {}
    for l in range(41):  # trunk 40 + MTP blk.40 (its fused tensors split the same way)
        b = f"blk.{l}."
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, _QKV_W),
            (b + "attn_gate.weight", _QKV_W, _QKV_W + 4096),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, _BETA_W),
            (b + "ssm_alpha.weight", _BETA_W, 2 * _BETA_W),
        ]
        for side in ("attn", "ffn"):
            out[b + f"hc_{side}_down_inject.weight"] = [
                (b + f"hc_{side}_down.weight", 0, _LR),
                (b + f"hc_{side}_inject.weight", _LR, _LR + _HC),
            ]
    return out


class Weights:
    """Lazy, cached, float32 logical-tensor access over the GGUF shards."""

    def __init__(self, shard1: str, shard2: Optional[str] = None):
        self.f1 = GGUFFile(shard1)
        self.f2 = GGUFFile(shard2) if shard2 else None
        self.splits = fused_splits()
        self._cache: dict[str, np.ndarray] = {}
        self._raw_cache: dict[str, np.ndarray] = {}
        # name -> (file, tensor) index; shard2 wins on duplicates (it only holds the PLE table)
        self._index: dict[str, tuple[GGUFFile, TensorInfo]] = {}
        for f in (self.f1, self.f2):
            if f is None:
                continue
            for t in f.tensors:
                self._index[t.name] = (f, t)

    # ---- raw bytes ----
    def raw(self, name: str) -> np.ndarray:
        """uint8 block bytes of a tensor (memmap view, no copy)."""
        if name in self._raw_cache:
            return self._raw_cache[name]
        entry = self._index.get(name)
        if entry is None:
            raise KeyError(f"no tensor {name!r}")
        f, t = entry
        v = t.view(f.mm)
        self._raw_cache[name] = v
        return v

    def mmvq_blocks(self, name: str) -> np.ndarray:
        """Raw quantized blocks as (n_out, row_bytes) for the mmvq GEMV kernels.

        Mirrors tensor() (direct + fused-split) but keeps the GGUF raw block bytes
        instead of dequantizing. Quant blocks run along ne0 (in) and each output
        column's blocks are contiguous, so the memmap view reshapes directly to
        (ne1, row_bytes); fused parts slice on the output dim (byte-exact, blocks
        run along ne0). 2-D trunk weights only — the 3-D expert tensors go through
        expert_packed. This is the weight provider the 2c mmvq wiring uploads.
        """
        src, cols = name, None
        if name in self._index:
            src = name
        else:
            found = False
            for s, parts in self.splits.items():
                if s not in self._index:
                    continue
                for p in parts:
                    if p[0] == name:
                        src, cols, found = s, (p[1], p[2]), True
                        break
                if found:
                    break
            if not found:
                raise KeyError(f"no tensor {name!r}")
        t = self._index[src][1]
        if len(t.shape) != 2:
            raise GGUFError(f"mmvq_blocks: {t.name!r} is {len(t.shape)}-D; experts use expert_packed")
        K, N = t.shape
        if K % t.block_size:
            raise GGUFError(f"mmvq_blocks: {t.name!r} K={K} not a multiple of "
                            f"{t.type_name} block {t.block_size}")
        row_bytes = (K // t.block_size) * t.type_size
        blocks = np.ascontiguousarray(self.raw(src)).reshape(N, row_bytes)
        if cols is not None:
            blocks = blocks[cols[0]:cols[1]]
        return np.ascontiguousarray(blocks)

    def _find(self, name: str) -> Optional[TensorInfo]:
        entry = self._index.get(name)
        return entry[1] if entry else None

    # ---- dequantized float32 ----
    def tensor(self, name: str) -> np.ndarray:
        """float32 tensor in logical layout.

        Direct (unfolded) tensors resolve by name; fused tensors of the Qwen4
        dialect split on the fly per fused_splits().
        """
        if name in self._cache:
            return self._cache[name]
        if name in self.splits and name not in self._index:
            raise KeyError(f"{name!r} is fused; ask for its parts")
        if name in self._index:
            a = self._dequant(name)
            self._cache[name] = a
            return a
        for src, parts in self.splits.items():
            if src not in self._index:
                continue
            matched = [p for p in parts if p[0] == name]
            if not matched:
                continue
            src_a = self._dequant(src)
            total = sum(c1 - c0 for _, c0, c1 in parts)
            if total != src_a.shape[-1]:
                raise GGUFError(
                    f"tensor {src!r}: output dim {src_a.shape[-1]} != fused-split total {total} "
                    f"(fused_splits() is for the qwen4-35b-a3b layout)")
            _, c0, c1 = matched[0]
            a = np.ascontiguousarray(src_a[:, c0:c1])
            self._cache[name] = a
            return a
        raise KeyError(f"no tensor {name!r}")

    def _dequant(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        entry = self._index.get(name)
        if entry is None:
            raise KeyError(f"no tensor {name!r}")
        f, t = entry
        if t.type_name is None:
            raise GGUFError(f"tensor {name!r}: type {t.type} not supported by ScoreH yet")
        blocks = t.blocks(f.mm)
        flat = dequant_blocks(np.ascontiguousarray(blocks), t.type_name)
        # GGUF stores ne0 fastest: element (i, j, ...) lives at flat[i + ne0*j + ...].
        # Flatten C-order (block-major = element order), then Fortran-order reshape
        # maps it to the logical (ne0, ne1, ...) array. A C-order reshape would
        # scramble every tensor with ne0 != 1; an F-order reshape of the 2-D
        # (n_blocks, block) array would traverse the source column-major (also wrong).
        out = flat.reshape(-1).reshape(t.shape, order="F")
        self._cache[name] = out
        return out

    def expert(self, layer: int, which: str, expert: int) -> np.ndarray:
        """One expert's matrix as [in, out] float32. which in {gate, up, down}."""
        name = f"blk.{layer}.ffn_{which}_exps.weight"
        a = self.tensor(name)          # [in, out, n_expert]
        return np.ascontiguousarray(a[:, :, expert])