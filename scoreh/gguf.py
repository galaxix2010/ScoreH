"""ScoreH GGUF reader (the reference engine GGUF dialect, v3).

Dialect authority: the reference engine control/tools/gguf_reader.py — the files this engine
family ships are NOT upstream-gguf-py compatible at the metadata layer:
KV value types are remapped (8=string, 9=array, 10=u64, 11=i64, 12=f64,
vs upstream 11=string/12=array/8=u64). Tensor type ids and block geometry
are standard ggml. Layout:
- magic 'GGUF' (0x46554747), version 3; little-endian only.
- KV: key = u64 length + UTF-8 bytes, then u32 type (the reference engine enum), then value.
- tensor info: name, n_dims (u32), dims (u64[n], ggml order — ne0 fastest),
  type (u32), offset (u64 relative to data_offset).
- general.alignment (default 32) pads the header; data_offset = aligned end.
- Tensor data is never copied: `TensorInfo.view(mm)` returns a uint8 memmap
  slice; quantized tensors are raw block bytes for dequant_ref / the DLL.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from .quant_tables import (
    BLOCK,
    KV_ARRAY,
    KV_BOOL,
    KV_FLOAT32,
    KV_FLOAT64,
    KV_INT8,
    KV_INT16,
    KV_INT32,
    KV_INT64,
    KV_STRING,
    KV_UINT8,
    KV_UINT16,
    KV_UINT32,
    KV_UINT64,
    TYPE_NAME,
)

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
MAX_STRING = 1 << 30
MAX_ARRAY = 1 << 30

_SCALAR_DT = {
    KV_UINT8: np.uint8, KV_INT8: np.int8, KV_UINT16: np.uint16, KV_INT16: np.int16,
    KV_UINT32: np.uint32, KV_INT32: np.int32, KV_FLOAT32: np.float32, KV_BOOL: np.bool_,
    KV_UINT64: np.uint64, KV_INT64: np.int64, KV_FLOAT64: np.float64,
}


class GGUFError(Exception):
    pass


class TensorInfo:
    """Static description of one tensor; data stays in the memmap."""

    __slots__ = ("name", "type", "type_name", "shape", "n_elements", "n_bytes",
                 "data_offset", "block_size", "type_size")

    def __init__(self, name: str, ttype: int, shape: tuple[int, ...], data_offset: int):
        self.name = name
        self.type = ttype
        self.type_name = TYPE_NAME.get(ttype)  # None for types ScoreH M1 does not know yet
        self.shape = shape                      # ggml order: ne0 fastest
        self.n_elements = int(np.prod(shape)) if shape else 1
        if self.type_name is not None:
            self.block_size, self.type_size = BLOCK[self.type_name]
            if self.n_elements % self.block_size:
                raise GGUFError(f"tensor {name!r}: {self.n_elements} elems not a multiple of {self.type_name} block {self.block_size}")
            self.n_bytes = self.n_elements * self.type_size // self.block_size
        else:
            # unknown quant type: byte count comes from the file's tensor table when
            # available, else is unknown (callers that need data must resolve the type)
            self.block_size = self.type_size = 0
            self.n_bytes = -1
        self.data_offset = data_offset

    def view(self, mm: np.ndarray) -> np.ndarray:
        """uint8 byte view of the tensor data (no copy)."""
        end = self.data_offset + self.n_bytes
        if end > mm.size:
            raise GGUFError(f"tensor {self.name!r}: data ends at {end} > file {mm.size}")
        return mm[self.data_offset:end]

    def blocks(self, mm: np.ndarray) -> np.ndarray:
        """(n_blocks, type_size) uint8 view for the dequantizers."""
        return self.view(mm).reshape(-1, self.type_size)

    def __repr__(self) -> str:
        return f"<Tensor {self.name} {self.type_name} {self.shape} @0x{self.data_offset:X} ({self.n_bytes} B)>"


class GGUFFile:
    def __init__(self, path: str | os.PathLike, mode: str = "r"):
        self.path = str(path)
        if not os.path.isfile(self.path):
            raise GGUFError(f"not a file: {self.path}")
        self.mm = np.memmap(self.path, dtype=np.uint8, mode=mode)
        if self.mm.size < 18:
            raise GGUFError("file too small for a GGUF header")
        self.fields: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self._index: dict[str, TensorInfo] = {}
        self.alignment = DEFAULT_ALIGNMENT
        self.data_offset = 0
        self._parse()

    # ---- low-level reads (little-endian; host must be little-endian) ----
    def _raw(self, offs: int, dt: np.dtype, count: int = 1) -> np.ndarray:
        return np.frombuffer(self.mm, dtype=dt, count=count, offset=offs)

    def _u(self, offs: int, dt: np.dtype) -> Any:
        v = self._raw(offs, dt, 1)[0]
        return v.item() if hasattr(v, "item") else v

    def _read_str(self, offs: int) -> tuple[str, int]:
        n = self._u(offs, np.uint64)
        if n > MAX_STRING:
            raise GGUFError(f"string length {n} at 0x{offs:X} exceeds maximum")
        end = offs + 8 + n
        if end > self.mm.size:
            raise GGUFError(f"string at 0x{offs:X} runs past EOF")
        return bytes(self.mm[offs + 8:end]).decode("utf-8"), end

    def _read_value(self, offs: int, vtype: int) -> tuple[Any, int]:
        if vtype == KV_ARRAY:
            etype = self._u(offs, np.uint32)
            offs += 4
            if etype == KV_ARRAY:
                raise GGUFError("nested metadata arrays are not supported")
            n = self._u(offs, np.uint64)
            if n > MAX_ARRAY:
                raise GGUFError(f"array length {n} at 0x{offs:X} exceeds maximum")
            offs += 8
            if etype == KV_STRING:
                out = []
                for _ in range(n):
                    s, offs = self._read_str(offs)
                    out.append(s)
                return out, offs
            dt = _SCALAR_DT.get(etype)
            if dt is None:
                raise GGUFError(f"unsupported array element type {etype} at 0x{offs:X}")
            arr = self._raw(offs, dt, n)
            return arr, offs + n * dt().itemsize
        if vtype == KV_STRING:
            return self._read_str(offs)
        dt = _SCALAR_DT.get(vtype)
        if dt is None:
            raise GGUFError(f"unsupported KV type {vtype} at 0x{offs:X}")
        return self._u(offs, dt), offs + dt().itemsize

    # ---- header parse ----
    def _parse(self) -> None:
        if self._u(0, np.uint32) != GGUF_MAGIC:
            raise GGUFError("GGUF magic invalid")
        version = self._u(4, np.uint32)
        if (version & 0xFFFF) == 0:
            raise GGUFError("big-endian GGUF not supported by ScoreH")
        if version != GGUF_VERSION:
            raise GGUFError(f"unsupported GGUF version {version} (ScoreH reads v3)")
        offs = 8
        tensor_count = self._u(offs, np.uint64)
        kv_count = self._u(offs + 8, np.uint64)
        if tensor_count > MAX_ARRAY or kv_count > MAX_ARRAY:
            raise GGUFError("tensor/kv count exceeds maximum")
        offs += 16

        for _ in range(kv_count):
            key, offs = self._read_str(offs)
            vtype = self._u(offs, np.uint32)
            offs += 4
            value, offs = self._read_value(offs, vtype)
            if key in self.fields:
                raise GGUFError(f"duplicate KV key {key!r}")
            self.fields[key] = value

        align = self.fields.get("general.alignment", DEFAULT_ALIGNMENT)
        if not isinstance(align, (int, np.integer)) or align <= 0 or (align & (align - 1)) != 0:
            raise GGUFError(f"invalid general.alignment {align!r}")
        self.alignment = int(align)

        self.tensor_info_start = offs  # header surgery anchor: KV section ends here
        tensor_fields: list[tuple[str, int, tuple[int, ...], int]] = []
        for _ in range(tensor_count):
            name, offs = self._read_str(offs)
            n_dims = self._u(offs, np.uint32)
            offs += 4
            if n_dims > 4:
                raise GGUFError(f"tensor {name!r}: {n_dims} dims > GGML_MAX_DIMS")
            dims = tuple(int(d) for d in self._raw(offs, np.uint64, n_dims))
            offs += 8 * n_dims
            ttype = self._u(offs, np.uint32)
            offs += 4
            rel = self._u(offs, np.uint64)
            offs += 8
            tensor_fields.append((name, ttype, dims, rel))

        pad = offs % self.alignment
        if pad:
            offs += self.alignment - pad
        self.data_offset = offs

        for name, ttype, dims, rel in tensor_fields:
            t = TensorInfo(name, ttype, dims, self.data_offset + rel)
            if name in self._index:
                raise GGUFError(f"duplicate tensor {name!r}")
            self.tensors.append(t)
            self._index[name] = t

    # ---- accessors ----
    def kv(self, key: str, default: Any = None) -> Any:
        return self.fields.get(key, default)

    def tensor(self, name: str) -> TensorInfo:
        t = self._index.get(name)
        if t is None:
            raise KeyError(f"no tensor {name!r} in {self.path}")
        return t

    def __repr__(self) -> str:
        return f"<GGUFFile {os.path.basename(self.path)} arch={self.kv('general.architecture')} tensors={len(self.tensors)}>"