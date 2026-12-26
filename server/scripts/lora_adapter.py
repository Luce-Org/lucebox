#!/usr/bin/env python3
"""Residual projection calibration: build a rank-1 LoRA GGUF adapter for DeepSeek V4.1.

Memory-maps a base GGUF, dequantizes Q8_0, ROCmFP2 (GGML types 106
Q2_1_ROCMFP2_MIX and 107 Q2_0_ROCMFP2), Lucechip LUT-VQ (GGML type 108
GGML_TYPE_LUCE_LUTVQ), and F32/F16/BF16 projection tensors:

    blk.{layer}.attn_output_b.weight
    blk.{layer}.ffn_down_exps.weight
    blk.{layer}.ffn_down_shexp.weight

computes per-tensor rank-1 LoRA weights:

    A = v^T W         (ggml shape [n_in, 1] or [n_in, 1, n_expert])
    B = -lambda * v   (ggml shape [1, n_embd] or [1, n_embd, n_expert])

so that (W + B A) x = (I - lambda * v v^T) W x, and writes a LoRA adapter GGUF
using server/deps/llama.cpp/gguf-py compatible with `luce_server --lora`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import mmap
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Reuse vendored gguf-py for GGUF constants and GGUFWriter/GGUFReader.
_SCRIPT_DIR = Path(__file__).resolve().parent
_GGUF_PY_DIR = _SCRIPT_DIR.parent / "deps" / "llama.cpp" / "gguf-py"
if str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import gguf  # noqa: E402
from gguf.constants import (  # noqa: E402
    GGML_QUANT_SIZES,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFValueType,
)
from residual_direction import load_directions_pt, save_directions_pt  # noqa: E402

# Lucebox custom GGML tensor type IDs (server/deps/llama.cpp/ggml/include/ggml.h).
GGML_TYPE_F32 = int(GGMLQuantizationType.F32)
GGML_TYPE_F16 = int(GGMLQuantizationType.F16)
GGML_TYPE_Q8_0 = int(GGMLQuantizationType.Q8_0)
GGML_TYPE_I8 = int(GGMLQuantizationType.I8)
GGML_TYPE_BF16 = int(GGMLQuantizationType.BF16)
GGML_TYPE_Q4_0_ROCMFP4 = 100
GGML_TYPE_Q4_0_ROCMFP4_FAST = 101
GGML_TYPE_Q6_0_ROCMFPX = 102
GGML_TYPE_Q8_0_ROCMFPX = 103
GGML_TYPE_Q3_0_ROCMFPX = 104
GGML_TYPE_Q3_1_ROCMFP3_MIX = 105
GGML_TYPE_Q2_1_ROCMFP2_MIX = 106
GGML_TYPE_Q2_0_ROCMFP2 = 107
GGML_TYPE_LUCE_LUTVQ = 108

# Lucechip LUT-VQ (GGML_TYPE_LUCE_LUTVQ = 108) binary & math constants.
# Layout source: server/deps/llama.cpp/ggml/include/ggml-luce-lutvq.h and
# server/src/deepseek4/deepseek4_loader.cpp.
QK_LUCE_LUTVQ = 256
LUCE_LUTVQ_CHUNK_WEIGHTS = 128
LUCE_LUTVQ_LUT_SIZE = 1024
LUCE_LUTVQ_NUM_MODES = 9
LUCE_LUTVQ_FLAGS_V1 = 0x03
LUCE_LUTVQ_EXP27_INV = np.float32(1.0 / 256.0)
_LUTVQ_DESC_STRUCT = struct.Struct("<QQIIIHBB")  # 32-byte luce_lutvq_expert_desc


@dataclass(frozen=True)
class LutVqModeSpec:
    d_dim: int                 # weights per trellis step (8, 4, or 2)
    b_step: int                # bits per step (5, 6, 7, or 8)
    d_idx: int                 # 0 -> D=8, 1 -> D=4, 2 -> D=2
    s_mask: int                # (1 << (10 - b_step)) - 1
    sl_per_chunk: int          # 128 // d_dim (16, 32, or 64)
    code_bytes_per_chunk: int  # (128 // d_dim) * b_step // 8 (16..64)
    code_bytes_per_sg: int     # 2 * code_bytes_per_chunk (32..128)


_LUTVQ_MODE_SPECS: tuple[LutVqModeSpec, ...] = (
    LutVqModeSpec(8, 8, 0,  3, 16, 16,  32),  # 0: lvq_10  (1.0625 bpw)
    LutVqModeSpec(4, 5, 1, 31, 32, 20,  40),  # 1: lvq_125 (1.3125 bpw)
    LutVqModeSpec(4, 6, 1, 15, 32, 24,  48),  # 2: lvq_15  (1.5625 bpw)
    LutVqModeSpec(4, 7, 1,  7, 32, 28,  56),  # 3: lvq_175 (1.8125 bpw)
    LutVqModeSpec(4, 8, 1,  3, 32, 32,  64),  # 4: lvq_20  (2.0625 bpw)
    LutVqModeSpec(2, 5, 2, 31, 64, 40,  80),  # 5: lvq_25  (2.5625 bpw)
    LutVqModeSpec(2, 6, 2, 15, 64, 48,  96),  # 6: lvq_30  (3.0625 bpw)
    LutVqModeSpec(2, 7, 2,  7, 64, 56, 112),  # 7: lvq_35  (3.5625 bpw)
    LutVqModeSpec(2, 8, 2,  3, 64, 64, 128),  # 8: lvq_40  (4.0625 bpw)
)


@dataclass(frozen=True)
class LutVqExpertDesc:
    codes_offset: int
    scales_offset: int
    codes_bytes: int
    scales_bytes: int
    lut_id: int
    rotation_id: int
    mode: int
    flags: int


@dataclass
class LutVqCompanions:
    descs: list[LutVqExpertDesc]
    codes_view: memoryview
    luts: dict[int, np.ndarray]  # d_dim (8, 4, or 2) -> int8 view (n_sg, 1024, d_dim)
    q256_signs: np.ndarray       # int8 (256,), values in {-1, +1}
    q256_t: np.ndarray           # float32 (256, 256): H_256 * 0.0625 * signs[None, :]


_FWHT256_SCALED_CACHE: np.ndarray | None = None


def _get_fwht256_scaled_matrix() -> np.ndarray:
    """Return cached 256x256 Sylvester Walsh-Hadamard matrix scaled by 1/16."""
    global _FWHT256_SCALED_CACHE
    if _FWHT256_SCALED_CACHE is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(8):
            h = np.block([[h, h], [h, -h]])
        _FWHT256_SCALED_CACHE = np.ascontiguousarray(h * np.float32(0.0625))
    return _FWHT256_SCALED_CACHE


def _build_q256_t(signs: np.ndarray) -> np.ndarray:
    """Build Q256^T matrix (256, 256) float32 matching dequant_row_unrot_host."""
    if signs.shape != (QK_LUCE_LUTVQ,) or signs.dtype != np.int8:
        raise ValueError(f"q256_signs must be int8 (256,), got {signs.dtype} {signs.shape}")
    if not bool(np.all((signs == 1) | (signs == -1))):
        raise ValueError("q256_signs entries must all be +1 or -1")
    return np.ascontiguousarray(
        _get_fwht256_scaled_matrix() * signs.astype(np.float32)[None, :]
    )

# (block_size, type_size_bytes) table merging standard gguf-py and custom Lucebox types.
QUANT_SIZES: dict[int, tuple[int, int]] = {
    int(k): v for k, v in GGML_QUANT_SIZES.items()
}
QUANT_SIZES.update(
    {
        GGML_TYPE_Q4_0_ROCMFP4: (32, 18),       # block_rocmfp4: 16B qs + 2B e
        GGML_TYPE_Q4_0_ROCMFP4_FAST: (32, 18),  # block_rocmfp4_fast
        GGML_TYPE_Q6_0_ROCMFPX: (32, 26),       # block_rocmfp6: 24B qs + 2B e
        GGML_TYPE_Q8_0_ROCMFPX: (32, 33),       # block_rocmfp8: 32B qs + 1B e
        GGML_TYPE_Q3_0_ROCMFPX: (32, 14),       # block_rocmfp3: 12B qs + 2B e
        GGML_TYPE_Q3_1_ROCMFP3_MIX: (32, 14),   # block_rocmfp3
        GGML_TYPE_Q2_1_ROCMFP2_MIX: (32, 10),   # block_rocmfp2: 8B qs + 2B e
        GGML_TYPE_Q2_0_ROCMFP2: (32, 10),       # block_rocmfp2: 8B qs + 2B e
        GGML_TYPE_LUCE_LUTVQ: (256, 2),         # EXP_BIAS=-27 FP16 supergroup scales
    }
)

# Precomputed UE4M3 scale lookup table matching rocmfpx.c (rocmfpx_scale_ue4m3[0..126],
# with 127 -> 0.0f).
def _build_ue4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for e in range(127):
        exp = e >> 3
        mant = e & 7
        if exp == 0:
            lut[e] = np.float32(mant * (2.0**-10))
        else:
            lut[e] = np.float32((8 + mant) * (2.0 ** (exp - 11)))
    # e == 0x7f (127) and e >= 0x80 are 0.0f for unsigned rocmfpx_ue4m3_to_fp32().
    return lut


_UE4M3_LUT = _build_ue4m3_lut()
_ROCMFP2_KVALUES = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)

# Signed half-scale LUT matching rocmfpx_fp2_half_scale_to_fp32() (bit 7 negates scale).
_FP2_HALF_SCALE_LUT = np.empty(256, dtype=np.float32)
_FP2_HALF_SCALE_LUT[:128] = _UE4M3_LUT[:128]
_FP2_HALF_SCALE_LUT[128:] = -_UE4M3_LUT[:128]

# GGUF scalar value struct formats.
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    int(GGUFValueType.UINT8): ("<B", 1),
    int(GGUFValueType.INT8): ("<b", 1),
    int(GGUFValueType.UINT16): ("<H", 2),
    int(GGUFValueType.INT16): ("<h", 2),
    int(GGUFValueType.UINT32): ("<I", 4),
    int(GGUFValueType.INT32): ("<i", 4),
    int(GGUFValueType.FLOAT32): ("<f", 4),
    int(GGUFValueType.BOOL): ("<?", 1),
    int(GGUFValueType.UINT64): ("<Q", 8),
    int(GGUFValueType.INT64): ("<q", 8),
    int(GGUFValueType.FLOAT64): ("<d", 8),
}


@dataclass(frozen=True)
class MmapTensorInfo:
    name: str
    ggml_type: int
    ne: tuple[int, ...]  # ggml dimension order [ne0, ne1, ...]
    n_elements: int
    n_bytes: int
    data_offset: int     # absolute byte offset into the mmap'd file


class MmapGGUF:
    """Zero-copy mmap GGUF reader supporting both standard gguf-py and Lucebox custom types."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, MmapTensorInfo] = {}
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self._parse()

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if self._fp is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]

    def __enter__(self) -> MmapGGUF:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _read_u32(self, off: int) -> tuple[int, int]:
        return struct.unpack_from("<I", self._mm, off)[0], off + 4

    def _read_u64(self, off: int) -> tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, off)[0], off + 8

    def _read_str(self, off: int) -> tuple[str, int]:
        length, off = self._read_u64(off)
        raw = self._mm[off : off + length]
        return raw.decode("utf-8"), off + length

    def _read_value(self, off: int, vtype: int, keep_large_bytes: bool) -> tuple[Any, int]:
        if vtype == int(GGUFValueType.STRING):
            return self._read_str(off)
        if vtype in _SCALAR_FORMATS:
            fmt, sz = _SCALAR_FORMATS[vtype]
            return struct.unpack_from(fmt, self._mm, off)[0], off + sz
        if vtype == int(GGUFValueType.ARRAY):
            elem_type, off = self._read_u32(off)
            count, off = self._read_u64(off)
            if elem_type == int(GGUFValueType.STRING):
                if keep_large_bytes or count <= 256:
                    vals = []
                    for _ in range(count):
                        s, off = self._read_str(off)
                        vals.append(s)
                    return vals, off
                # Skip large string arrays (e.g. tokenizer vocab) quickly.
                for _ in range(count):
                    slen, off = self._read_u64(off)
                    off += slen
                return None, off
            if elem_type in _SCALAR_FORMATS:
                fmt, sz = _SCALAR_FORMATS[elem_type]
                total = count * sz
                if elem_type == int(GGUFValueType.UINT8) and keep_large_bytes:
                    return bytes(self._mm[off : off + total]), off + total
                if count <= 1024:
                    vals = [struct.unpack_from(fmt, self._mm, off + i * sz)[0] for i in range(count)]
                    return vals, off + total
                return None, off + total
            raise ValueError(f"Unsupported GGUF array element type {elem_type}")
        raise ValueError(f"Unsupported GGUF value type {vtype}")

    def _parse(self) -> None:
        magic, off = self._read_u32(0)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path}: invalid GGUF magic 0x{magic:08x}")
        version, off = self._read_u32(off)
        if version not in (2, GGUF_VERSION):
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        n_tensors, off = self._read_u64(off)
        n_kv, off = self._read_u64(off)

        keep_keys = {
            "general.architecture",
            "general.alignment",
            "deepseek4.gumix.sidecar",
            "deepseek4.dmix.sidecar",
            "deepseek4.p4mix.sidecar",
        }
        for _ in range(n_kv):
            key, off = self._read_str(off)
            vtype, off = self._read_u32(off)
            keep = key in keep_keys or key.endswith(".block_count") or key.endswith(".embedding_length")
            val, off = self._read_value(off, vtype, keep_large_bytes=keep)
            if keep or val is not None:
                self.kv[key] = val

        if "general.alignment" in self.kv and isinstance(self.kv["general.alignment"], int):
            self.alignment = int(self.kv["general.alignment"])

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, off = self._read_str(off)
            n_dims, off = self._read_u32(off)
            dims = []
            for _ in range(n_dims):
                d, off = self._read_u64(off)
                dims.append(int(d))
            ggml_type, off = self._read_u32(off)
            rel_offset, off = self._read_u64(off)
            raw_tensors.append((name, tuple(dims), int(ggml_type), int(rel_offset)))

        rem = off % self.alignment
        self.data_offset = off if rem == 0 else off + (self.alignment - rem)

        for name, ne, ggml_type, rel_offset in raw_tensors:
            n_elements = int(np.prod(ne)) if ne else 0
            if ggml_type in QUANT_SIZES:
                blck_size, type_size = QUANT_SIZES[ggml_type]
                n_bytes = (n_elements // blck_size) * type_size
            else:
                # Unknown tensor type not targeted by this script; record 0 size.
                n_bytes = 0
            self.tensors[name] = MmapTensorInfo(
                name=name,
                ggml_type=ggml_type,
                ne=ne,
                n_elements=n_elements,
                n_bytes=n_bytes,
                data_offset=self.data_offset + rel_offset,
            )

    def tensor_view(self, info: MmapTensorInfo) -> memoryview:
        if info.n_bytes <= 0:
            raise ValueError(f"Tensor {info.name!r} has unknown/zero byte size (type={info.ggml_type})")
        return memoryview(self._mm)[info.data_offset : info.data_offset + info.n_bytes]


# ─── Sidecar decode tables for GGML type 106 (Q2_1_ROCMFP2_MIX) ─────────


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


@dataclass
class MixCodebookEntry:
    modes: np.ndarray      # uint8 (E,) or (1,) for dense
    codebooks: np.ndarray  # float32 (E, 2, 4) or (1, 2, 4) for dense


def _load_sidecar_bytes(reader: MmapGGUF, kv_key: str, file_suffix: str) -> bytes | None:
    embedded = reader.kv.get(kv_key)
    if isinstance(embedded, (bytes, bytearray)) and len(embedded) > 0:
        return bytes(embedded)
    loose_path = Path(str(reader.path) + file_suffix)
    if loose_path.is_file():
        return loose_path.read_bytes()
    return None


def parse_gumix_sidecar(raw: bytes) -> dict[tuple[int, int], MixCodebookEntry]:
    """Parse GUMIXs1 sidecar -> {(layer, surface): MixCodebookEntry}."""
    if len(raw) < 16 or raw[:8] != b"GUMIXs1\x00":
        raise ValueError("Invalid gumix sidecar header (expected GUMIXs1)")
    n_entries, _reserved = struct.unpack_from("<II", raw, 8)
    off = 16
    table: dict[tuple[int, int], MixCodebookEntry] = {}
    for _ in range(n_entries):
        layer, surface, n_exp, _odim, _idim, c_cnt, k_cnt = struct.unpack_from("<7I", raw, off)
        off += 28
        if c_cnt != 2 or k_cnt != 4:
            raise ValueError(f"Unexpected gumix C={c_cnt}, K={k_cnt} at layer {layer}")
        modes = np.frombuffer(raw, dtype=np.uint8, count=n_exp, offset=off).copy()
        off += n_exp
        books_u16 = np.frombuffer(raw, dtype="<u2", count=n_exp * c_cnt * k_cnt, offset=off)
        off += n_exp * c_cnt * k_cnt * 2
        books = _bf16_u16_to_f32(books_u16).reshape((n_exp, 2, 4))
        table[(int(layer), int(surface))] = MixCodebookEntry(modes=modes, codebooks=books)
    return table


def parse_dmix_sidecar(raw: bytes) -> dict[tuple[int, int], MixCodebookEntry]:
    """Parse DMIXs1 sidecar -> {(layer, cls): MixCodebookEntry} for qtype-106 dense tensors."""
    if len(raw) < 16 or raw[:8] != b"DMIXs1\x00\x00":
        raise ValueError("Invalid dmix sidecar header (expected DMIXs1)")
    n_entries, _reserved = struct.unpack_from("<II", raw, 8)
    off = 16
    table: dict[tuple[int, int], MixCodebookEntry] = {}
    for _ in range(n_entries):
        layer, cls, qtype, _nslices, c_cnt, k_cnt, mode = struct.unpack_from("<6IB", raw, off)
        off += 28  # 6*4 + 1 + 3 pad
        books_u16 = np.frombuffer(raw, dtype="<u2", count=c_cnt * k_cnt, offset=off)
        off += c_cnt * k_cnt * 2
        if qtype == GGML_TYPE_Q2_1_ROCMFP2_MIX:
            if c_cnt != 2 or k_cnt != 4:
                raise ValueError(f"Unexpected dmix C={c_cnt}, K={k_cnt} at layer {layer} cls {cls}")
            books = _bf16_u16_to_f32(books_u16).reshape((1, 2, 4))
            modes = np.array([mode], dtype=np.uint8)
            table[(int(layer), int(cls))] = MixCodebookEntry(modes=modes, codebooks=books)
    return table


# ─── Vectorized dequantizers ────────────────────────────────────────────


def dequantize_q8_0(raw: memoryview | bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML Q8_0 (type 8) buffer to float32 of numpy shape `shape`."""
    n_elems = int(np.prod(shape))
    if n_elems % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {n_elems}")
    n_blocks = n_elems // 32
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape((n_blocks, 34))
    scales = buf[:, :2].copy().view("<f2").astype(np.float32)  # (n_blocks, 1)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)           # (n_blocks, 32)
    return (qs * scales).reshape(shape)


def _unpack_rocmfp2_blocks(raw: memoryview | bytes, n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack block_rocmfp2[n_blocks] -> (codes (n_blocks, 32) uint8, meta (n_blocks, 2) uint8)."""
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 10).reshape((n_blocks, 10))
    qs = buf[:, :8]   # (n_blocks, 8)
    meta = buf[:, 8:]  # (n_blocks, 2)
    # 4 codes per byte, LSB first: (qs[i >> 2] >> (2 * (i & 3))) & 3
    codes = np.empty((n_blocks, 32), dtype=np.uint8)
    codes[:, 0::4] = qs & 0x03
    codes[:, 1::4] = (qs >> 2) & 0x03
    codes[:, 2::4] = (qs >> 4) & 0x03
    codes[:, 3::4] = (qs >> 6) & 0x03
    return codes, meta


def dequantize_rocmfp2(
    raw: memoryview | bytes,
    shape: tuple[int, ...],
    *,
    affine: bool = False,
) -> np.ndarray:
    """Dequantize GGML type 107 (Q2_0_ROCMFP2) to float32 of numpy shape `shape`."""
    n_elems = int(np.prod(shape))
    if n_elems % 32 != 0:
        raise ValueError(f"Q2_0_ROCMFP2 requires element count divisible by 32, got {n_elems}")
    n_blocks = n_elems // 32
    codes, meta = _unpack_rocmfp2_blocks(raw, n_blocks)
    if affine:
        scale = _UE4M3_LUT[meta[:, 0:1]]   # (n_blocks, 1)
        offset = _UE4M3_LUT[meta[:, 1:2]]  # (n_blocks, 1)
        out = codes.astype(np.float32) * scale - offset
        return out.reshape(shape)
    # Default non-affine layout: bit 7 of meta[half] negates that half-block's scale.
    scales = np.empty((n_blocks, 32), dtype=np.float32)
    scales[:, :16] = _FP2_HALF_SCALE_LUT[meta[:, 0:1]]
    scales[:, 16:] = _FP2_HALF_SCALE_LUT[meta[:, 1:2]]
    out = _ROCMFP2_KVALUES[codes] * scales
    return out.reshape(shape)


def dequantize_rocmfp2_mix_slice(
    raw: memoryview | bytes,
    shape: tuple[int, ...],
    mode: int,
    codebook: np.ndarray,
) -> np.ndarray:
    """Dequantize one dense matrix or one expert slice of GGML type 106 (Q2_1_ROCMFP2_MIX)."""
    n_elems = int(np.prod(shape))
    if n_elems % 32 != 0:
        raise ValueError(f"Q2_1_ROCMFP2_MIX requires element count divisible by 32, got {n_elems}")
    n_blocks = n_elems // 32
    codes, meta = _unpack_rocmfp2_blocks(raw, n_blocks)
    meta_elem = np.empty((n_blocks, 32), dtype=np.uint8)
    meta_elem[:, :16] = meta[:, 0:1]
    meta_elem[:, 16:] = meta[:, 1:2]
    if mode == 0:
        # Uniform qtype-107 fallback in rocmfp2_mix.cu: mix_ue4m3(meta) * (code - 1).
        scales = _UE4M3_LUT[meta_elem]
        out = _ROCMFP2_KVALUES[codes] * scales
        return out.reshape(shape)
    if mode == 1:
        scales = _UE4M3_LUT[meta_elem & 0x7F]
        book_sel = (meta_elem >> 7).astype(np.uint8)
        lut = codebook.astype(np.float32, copy=False)  # (2, 4)
        vals = lut[book_sel, codes] * scales
        return vals.reshape(shape)
    raise ValueError(f"Unsupported Q2_1_ROCMFP2_MIX mode {mode}")


def _load_lutvq_q256_signs(reader: MmapGGUF) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate global luce.lutvq.q256_signs tensor -> (signs_i8, q256_t_f32)."""
    signs_name = "luce.lutvq.q256_signs"
    if signs_name not in reader.tensors:
        raise ValueError(f"GGML_TYPE_LUCE_LUTVQ requires global tensor {signs_name!r}")
    s_info = reader.tensors[signs_name]
    if s_info.ggml_type != GGML_TYPE_I8 or s_info.n_bytes != QK_LUCE_LUTVQ:
        raise ValueError(
            f"{signs_name}: expected I8 tensor of 256 bytes, "
            f"got type={s_info.ggml_type}, n_bytes={s_info.n_bytes}"
        )
    signs = np.frombuffer(reader.tensor_view(s_info), dtype=np.int8, count=QK_LUCE_LUTVQ).copy()
    return signs, _build_q256_t(signs)


def _load_lutvq_companions(
    reader: MmapGGUF,
    info: MmapTensorInfo,
    *,
    q256_signs: np.ndarray | None = None,
    q256_t: np.ndarray | None = None,
) -> LutVqCompanions:
    """Load and validate LUT-VQ companion tensors for a 2D or 3D GGML_TYPE_LUCE_LUTVQ weight."""
    if len(info.ne) == 2:
        in_f, out_f = info.ne
        n_expert = 1
    elif len(info.ne) == 3:
        in_f, out_f, n_expert = info.ne
    else:
        raise ValueError(f"{info.name}: expected 2D or 3D LUT-VQ tensor, got ne={info.ne}")

    if in_f <= 0 or out_f <= 0 or n_expert <= 0 or (in_f % QK_LUCE_LUTVQ) != 0:
        raise ValueError(
            f"{info.name}: invalid LUT-VQ shape ne={info.ne} (in_f must be positive multiple of 256)"
        )

    n_sg = in_f // QK_LUCE_LUTVQ
    want_scales = out_f * n_sg * 2
    if info.n_bytes != n_expert * want_scales:
        raise ValueError(
            f"{info.name}: scales tensor bytes {info.n_bytes} != expected {n_expert * want_scales}"
        )

    if q256_signs is None or q256_t is None:
        q256_signs, q256_t = _load_lutvq_q256_signs(reader)

    base_name = info.name[:-7] if info.name.endswith(".weight") else info.name

    idx_name = base_name + ".lutvq_index"
    if idx_name not in reader.tensors:
        raise ValueError(f"{info.name}: missing companion tensor {idx_name!r}")
    idx_info = reader.tensors[idx_name]
    want_idx_bytes = n_expert * _LUTVQ_DESC_STRUCT.size
    if idx_info.ggml_type != GGML_TYPE_I8 or idx_info.n_bytes != want_idx_bytes:
        raise ValueError(
            f"{idx_name}: expected I8 tensor of {want_idx_bytes} bytes, "
            f"got type={idx_info.ggml_type}, n_bytes={idx_info.n_bytes}"
        )
    idx_view = reader.tensor_view(idx_info)
    descs: list[LutVqExpertDesc] = [
        LutVqExpertDesc(*_LUTVQ_DESC_STRUCT.unpack_from(idx_view, e * _LUTVQ_DESC_STRUCT.size))
        for e in range(n_expert)
    ]

    codes_name = base_name + ".lutvq_codes"
    if codes_name not in reader.tensors:
        raise ValueError(f"{info.name}: missing companion tensor {codes_name!r}")
    codes_info = reader.tensors[codes_name]
    if codes_info.ggml_type != GGML_TYPE_I8:
        raise ValueError(f"{codes_name}: expected I8 tensor, got type={codes_info.ggml_type}")
    codes_view = reader.tensor_view(codes_info)
    codes_total = len(codes_view)

    luts: dict[int, np.ndarray] = {}
    for d_dim, suffix in ((8, ".lutvq_lut_d8"), (4, ".lutvq_lut_d4"), (2, ".lutvq_lut_d2")):
        lt_name = base_name + suffix
        if lt_name not in reader.tensors:
            continue
        lt_info = reader.tensors[lt_name]
        want_lt_bytes = n_sg * LUCE_LUTVQ_LUT_SIZE * d_dim
        if lt_info.ggml_type != GGML_TYPE_I8 or lt_info.n_bytes != want_lt_bytes:
            raise ValueError(
                f"{lt_name}: expected I8 tensor of {want_lt_bytes} bytes, "
                f"got type={lt_info.ggml_type}, n_bytes={lt_info.n_bytes}"
            )
        luts[d_dim] = np.frombuffer(
            reader.tensor_view(lt_info), dtype=np.int8, count=want_lt_bytes
        ).reshape((n_sg, LUCE_LUTVQ_LUT_SIZE, d_dim))

    for e, d in enumerate(descs):
        if d.mode >= LUCE_LUTVQ_NUM_MODES:
            raise ValueError(f"{info.name}: expert {e} has invalid LUT-VQ mode {d.mode}")
        sp = _LUTVQ_MODE_SPECS[d.mode]
        want_codes = out_f * n_sg * sp.code_bytes_per_sg
        if (
            d.codes_bytes != want_codes
            or d.scales_bytes != want_scales
            or (d.codes_offset % 256) != 0
            or d.codes_offset > codes_total
            or want_codes > codes_total - d.codes_offset
            or d.rotation_id != 0
            or d.flags != LUCE_LUTVQ_FLAGS_V1
        ):
            raise ValueError(f"{info.name}: invalid LUT-VQ descriptor for expert {e}: {d}")
        if sp.d_dim not in luts:
            raise ValueError(
                f"{info.name}: expert {e} (mode={d.mode}) requires missing D={sp.d_dim} LUT"
            )

    return LutVqCompanions(
        descs=descs,
        codes_view=codes_view,
        luts=luts,
        q256_signs=q256_signs,
        q256_t=q256_t,
    )


def _unpack_lutvq_edges(
    codes_raw: memoryview | bytes,
    out_f: int,
    n_sg: int,
    mode: int,
) -> np.ndarray:
    """Unpack 128-weight reset chunks -> 10-bit trellis edge indices (out_f, n_sg, 2, sl)."""
    if mode < 0 or mode >= LUCE_LUTVQ_NUM_MODES:
        raise ValueError(f"Invalid LUT-VQ mode {mode}")
    sp = _LUTVQ_MODE_SPECS[mode]
    b = sp.b_step
    sl = sp.sl_per_chunk
    ch_bytes = sp.code_bytes_per_chunk
    n_ch = out_f * n_sg * 2
    raw = np.frombuffer(codes_raw, dtype=np.uint8, count=n_ch * ch_bytes).reshape((n_ch, ch_bytes))

    if b == 8:
        u = raw.astype(np.uint16)
    else:
        n_grp = sl >> 3
        grp = raw.reshape((n_ch, n_grp, b))
        words = grp[:, :, 0].astype(np.uint64)
        for j in range(1, b):
            words |= grp[:, :, j].astype(np.uint64) << np.uint64(8 * j)
        sym_shifts = np.arange(8, dtype=np.uint64) * np.uint64(b)
        u_mask = np.uint64((1 << b) - 1)
        u = ((words[..., None] >> sym_shifts) & u_mask).astype(np.uint16).reshape((n_ch, sl))

    prev = np.zeros_like(u)
    prev[:, 1:] = u[:, :-1] & np.uint16(sp.s_mask)
    edges = (prev << np.uint16(b)) | u
    return edges.reshape((out_f, n_sg, 2, sl))


def dequantize_lutvq_slice(
    codes_raw: memoryview | bytes,
    scales_raw: memoryview | bytes,
    lut: np.ndarray,
    q256_t: np.ndarray,
    shape: tuple[int, int],
    mode: int,
) -> np.ndarray:
    """Dequantize one 2D matrix or expert slice of GGML_TYPE_LUCE_LUTVQ (108) to float32.

    Matches `luce::lutvq::dequant_row_unrot_host` in ggml-luce-lutvq.h:
      1. Unpack 128-weight reset chunks into 10-bit shift-register trellis edges.
      2. Gather Direct INT8 LUT vectors C[sg, edge, 0:D] -> W_rot_i8 (out_f, n_sg, 256).
      3. Scale by EXP_BIAS=-27 FP16 supergroup scales (fp16(scales) / 256.0).
      4. Apply inverse Q256 rotation W_unrot = W_rot @ Q256^T = (FWHT_256(W_rot) / 16) * signs.
    """
    out_f, in_f = shape
    if in_f <= 0 or out_f <= 0 or (in_f % QK_LUCE_LUTVQ) != 0:
        raise ValueError(f"LUT-VQ requires in_f divisible by 256, got shape={shape}")
    n_sg = in_f // QK_LUCE_LUTVQ
    sp = _LUTVQ_MODE_SPECS[mode]
    if lut.shape != (n_sg, LUCE_LUTVQ_LUT_SIZE, sp.d_dim) or lut.dtype != np.int8:
        raise ValueError(
            f"LUT-VQ lut shape/dtype mismatch: got {lut.dtype} {lut.shape}, "
            f"expected int8 {(n_sg, LUCE_LUTVQ_LUT_SIZE, sp.d_dim)}"
        )

    edges = _unpack_lutvq_edges(codes_raw, out_f, n_sg, mode)  # (out_f, n_sg, 2, sl)
    sg_idx = np.arange(n_sg, dtype=np.intp)[None, :, None, None]
    w_rot_i8 = lut[sg_idx, edges].reshape((out_f, n_sg, QK_LUCE_LUTVQ))

    eff_rs = (
        np.frombuffer(scales_raw, dtype="<f2", count=out_f * n_sg)
        .reshape((out_f, n_sg))
        .astype(np.float32)
        * LUCE_LUTVQ_EXP27_INV
    )
    w_rot = w_rot_i8.astype(np.float32) * eff_rs[:, :, None]
    return (w_rot.reshape((-1, QK_LUCE_LUTVQ)) @ q256_t).reshape((out_f, in_f))


def project_lutvq_slice_left(
    v: np.ndarray,
    codes_raw: memoryview | bytes,
    scales_raw: memoryview | bytes,
    lut: np.ndarray,
    q256_t: np.ndarray,
    shape: tuple[int, int],
    mode: int,
    *,
    lut_f64: np.ndarray | None = None,
    q256_t_f64: np.ndarray | None = None,
) -> np.ndarray:
    """Compute v @ W_unrot for a GGML_TYPE_LUCE_LUTVQ (108) slice without materializing W_unrot.

    Uses linearity of the inverse Q256 rotation:
        v @ (W_rot @ Q256^T) = (v @ W_rot) @ Q256^T
    which reduces the Q256^T matmul from (out_f * n_sg, 256) to (n_sg, 256).
    Returns float32 vector of shape (in_f,).
    """
    out_f, in_f = shape
    if in_f <= 0 or out_f <= 0 or (in_f % QK_LUCE_LUTVQ) != 0:
        raise ValueError(f"LUT-VQ requires in_f divisible by 256, got shape={shape}")
    n_sg = in_f // QK_LUCE_LUTVQ
    sp = _LUTVQ_MODE_SPECS[mode]
    if lut.shape != (n_sg, LUCE_LUTVQ_LUT_SIZE, sp.d_dim) or lut.dtype != np.int8:
        raise ValueError(
            f"LUT-VQ lut shape/dtype mismatch: got {lut.dtype} {lut.shape}, "
            f"expected int8 {(n_sg, LUCE_LUTVQ_LUT_SIZE, sp.d_dim)}"
        )

    edges = _unpack_lutvq_edges(codes_raw, out_f, n_sg, mode)  # (out_f, n_sg, 2, sl)
    eff_rs = (
        np.frombuffer(scales_raw, dtype="<f2", count=out_f * n_sg)
        .reshape((out_f, n_sg))
        .astype(np.float32)
        * LUCE_LUTVQ_EXP27_INV
    )
    row_weights = v.astype(np.float64, copy=False)[:, None] * eff_rs.astype(np.float64)  # (out_f, n_sg)

    lt64 = lut.astype(np.float64) if lut_f64 is None else lut_f64
    q64 = q256_t.astype(np.float64) if q256_t_f64 is None else q256_t_f64

    acc = np.empty((n_sg, QK_LUCE_LUTVQ), dtype=np.float64)
    for sg in range(n_sg):
        # Gather (out_f, 2, sl, d_dim) -> (out_f, 256) and left-multiply by row_weights[:, sg].
        gathered = lt64[sg][edges[:, sg]].reshape((out_f, QK_LUCE_LUTVQ))
        acc[sg] = row_weights[:, sg] @ gathered

    return (acc @ q64).reshape((in_f,)).astype(np.float32)


def dequantize_tensor_2d(
    reader: MmapGGUF,
    info: MmapTensorInfo,
    *,
    dmix_entry: MixCodebookEntry | None = None,
    rocmfp2_affine: bool = False,
    q256_signs: np.ndarray | None = None,
    q256_t: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize a 2D weight tensor -> float32 numpy array (n_out, n_in)."""
    if len(info.ne) != 2:
        raise ValueError(f"{info.name}: expected 2D tensor, got ne={info.ne}")
    np_shape = (info.ne[1], info.ne[0])  # (n_out, n_in)
    view = reader.tensor_view(info)
    t = info.ggml_type
    if t == GGML_TYPE_F32:
        return np.frombuffer(view, dtype="<f4", count=info.n_elements).reshape(np_shape).astype(np.float32, copy=True)
    if t == GGML_TYPE_F16:
        return np.frombuffer(view, dtype="<f2", count=info.n_elements).reshape(np_shape).astype(np.float32)
    if t == GGML_TYPE_BF16:
        u16 = np.frombuffer(view, dtype="<u2", count=info.n_elements).reshape(np_shape)
        return _bf16_u16_to_f32(u16)
    if t == GGML_TYPE_Q8_0:
        return dequantize_q8_0(view, np_shape)
    if t == GGML_TYPE_Q2_0_ROCMFP2:
        return dequantize_rocmfp2(view, np_shape, affine=rocmfp2_affine)
    if t == GGML_TYPE_Q2_1_ROCMFP2_MIX:
        if dmix_entry is None:
            raise ValueError(
                f"{info.name}: type 106 (Q2_1_ROCMFP2_MIX) requires dmix sidecar "
                "(embedded deepseek4.dmix.sidecar or <model>.dmix.bin)"
            )
        return dequantize_rocmfp2_mix_slice(
            view, np_shape, int(dmix_entry.modes[0]), dmix_entry.codebooks[0]
        )
    if t == GGML_TYPE_LUCE_LUTVQ:
        companions = _load_lutvq_companions(
            reader, info, q256_signs=q256_signs, q256_t=q256_t
        )
        d = companions.descs[0]
        sp = _LUTVQ_MODE_SPECS[d.mode]
        c_view = companions.codes_view[d.codes_offset : d.codes_offset + d.codes_bytes]
        return dequantize_lutvq_slice(
            c_view, view, companions.luts[sp.d_dim], companions.q256_t, np_shape, d.mode
        )
    raise ValueError(f"{info.name}: unsupported GGML tensor type {t}")


def compute_rank1_lora_2d(
    weight: np.ndarray,
    direction: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rank-1 LoRA (A, B) for 2D weight (n_embd, n_in).

    Returns:
      A: shape (1, n_in)     -> ggml [n_in, 1]
      B: shape (n_embd, 1)   -> ggml [1, n_embd]
    """
    n_out, n_in = weight.shape
    if direction.shape != (n_out,):
        raise ValueError(f"Direction dim {direction.shape} != weight out_dim ({n_out},)")
    v = direction.astype(np.float64, copy=False)
    v_norm = float(np.linalg.norm(v))
    if not np.isfinite(v_norm):
        raise ValueError("direction is not finite")
    if v_norm > 0.0:
        v = v / v_norm
    a = (v @ weight.astype(np.float64, copy=False)).reshape((1, n_in)).astype(np.float32)
    b = (-float(lam) * v).reshape((n_out, 1)).astype(np.float32)
    return a, b


def compute_rank1_lora_3d_streaming(
    reader: MmapGGUF,
    info: MmapTensorInfo,
    direction: np.ndarray,
    lam: float,
    *,
    gumix_entry: MixCodebookEntry | None = None,
    rocmfp2_affine: bool = False,
    q256_signs: np.ndarray | None = None,
    q256_t: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream-dequantize 3D ffn_down_exps [n_in, n_embd, n_expert] and compute 3D rank-1 LoRA.

    Processes one expert slice at a time from mmap to keep peak RAM tiny even
    for 384 experts x 40 layers.

    Returns:
      A: shape (n_expert, 1, n_in)     -> ggml [n_in, 1, n_expert]
      B: shape (n_expert, n_embd, 1)   -> ggml [1, n_embd, n_expert]
    """
    if len(info.ne) != 3:
        raise ValueError(f"{info.name}: expected 3D tensor, got ne={info.ne}")
    n_in, n_out, n_expert = info.ne
    if direction.shape != (n_out,):
        raise ValueError(f"{info.name}: direction dim {direction.shape} != out_dim ({n_out},)")

    v = direction.astype(np.float64, copy=False)
    v_norm = float(np.linalg.norm(v))
    if not np.isfinite(v_norm):
        raise ValueError("direction is not finite")
    if v_norm > 0.0:
        v = v / v_norm

    t = info.ggml_type
    if t == GGML_TYPE_Q2_1_ROCMFP2_MIX and gumix_entry is None:
        raise ValueError(
            f"{info.name}: type 106 (Q2_1_ROCMFP2_MIX) requires gumix sidecar "
            "(embedded deepseek4.gumix.sidecar or <model>.gumix.bin)"
        )
    if gumix_entry is not None and gumix_entry.modes.shape[0] != n_expert:
        raise ValueError(
            f"{info.name}: gumix expert count {gumix_entry.modes.shape[0]} != tensor n_expert {n_expert}"
        )

    lutvq_comp: LutVqCompanions | None = None
    if t == GGML_TYPE_LUCE_LUTVQ:
        lutvq_comp = _load_lutvq_companions(
            reader, info, q256_signs=q256_signs, q256_t=q256_t
        )

    view = reader.tensor_view(info)
    expert_elems = n_in * n_out
    if info.n_bytes % n_expert != 0:
        raise ValueError(f"{info.name}: total bytes {info.n_bytes} not divisible by n_expert {n_expert}")
    expert_bytes = info.n_bytes // n_expert

    lora_a = np.empty((n_expert, 1, n_in), dtype=np.float32)
    b_vec = (-float(lam) * v).astype(np.float32).reshape((1, n_out, 1))
    lora_b = np.broadcast_to(b_vec, (n_expert, n_out, 1)).copy()

    slice_shape = (n_out, n_in)
    if t == GGML_TYPE_LUCE_LUTVQ:
        assert lutvq_comp is not None
        luts_f64 = {d_dim: lt.astype(np.float64) for d_dim, lt in lutvq_comp.luts.items()}
        q256_t_f64 = lutvq_comp.q256_t.astype(np.float64)

        def _proj_expert(e: int) -> tuple[int, np.ndarray]:
            e_view = view[e * expert_bytes : (e + 1) * expert_bytes]
            d = lutvq_comp.descs[e]
            sp = _LUTVQ_MODE_SPECS[d.mode]
            c_view = lutvq_comp.codes_view[d.codes_offset : d.codes_offset + d.codes_bytes]
            a_e = project_lutvq_slice_left(
                v,
                c_view,
                e_view,
                lutvq_comp.luts[sp.d_dim],
                lutvq_comp.q256_t,
                slice_shape,
                d.mode,
                lut_f64=luts_f64[sp.d_dim],
                q256_t_f64=q256_t_f64,
            )
            return e, a_e

        max_workers = min(8, os.cpu_count() or 1, n_expert)
        if max_workers > 1 and n_expert >= 16:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for e, a_e in pool.map(_proj_expert, range(n_expert)):
                    lora_a[e, 0, :] = a_e
        else:
            for e in range(n_expert):
                _, lora_a[e, 0, :] = _proj_expert(e)
        return lora_a, lora_b

    for e in range(n_expert):
        e_view = view[e * expert_bytes : (e + 1) * expert_bytes]
        if t == GGML_TYPE_F32:
            w_e = np.frombuffer(e_view, dtype="<f4", count=expert_elems).reshape(slice_shape)
        elif t == GGML_TYPE_F16:
            w_e = np.frombuffer(e_view, dtype="<f2", count=expert_elems).reshape(slice_shape).astype(np.float32)
        elif t == GGML_TYPE_BF16:
            w_e = _bf16_u16_to_f32(np.frombuffer(e_view, dtype="<u2", count=expert_elems).reshape(slice_shape))
        elif t == GGML_TYPE_Q8_0:
            w_e = dequantize_q8_0(e_view, slice_shape)
        elif t == GGML_TYPE_Q2_0_ROCMFP2:
            w_e = dequantize_rocmfp2(e_view, slice_shape, affine=rocmfp2_affine)
        elif t == GGML_TYPE_Q2_1_ROCMFP2_MIX:
            assert gumix_entry is not None
            w_e = dequantize_rocmfp2_mix_slice(
                e_view, slice_shape, int(gumix_entry.modes[e]), gumix_entry.codebooks[e]
            )
        else:
            raise ValueError(f"{info.name}: unsupported GGML tensor type {t}")
        lora_a[e, 0, :] = (v @ w_e.astype(np.float64, copy=False)).astype(np.float32)

    return lora_a, lora_b


def build_lora_adapter(
    base_gguf_path: str | Path,
    directions_path: str | Path,
    output_gguf_path: str | Path,
    *,
    lam: float = 1.0,
    layers: list[int] | None = None,
    out_dtype: str = "f32",
    rocmfp2_affine: bool = False,
) -> dict[str, Any]:
    """Build a rank-1 LoRA adapter GGUF from base GGUF + per-layer directions."""
    directions = load_directions_pt(directions_path)
    if directions.ndim != 2:
        raise ValueError(f"Expected 2D directions (n_layers, n_embd), got {directions.shape}")
    n_dir_layers, n_embd = directions.shape

    np_out_dtype = np.float32 if out_dtype == "f32" else np.float16

    with MmapGGUF(base_gguf_path) as reader:
        arch = reader.kv.get("general.architecture", "deepseek41")
        if not isinstance(arch, str) or not arch:
            arch = "deepseek41"

        gumix_bytes = _load_sidecar_bytes(reader, "deepseek4.gumix.sidecar", ".gumix.bin")
        gumix_table = parse_gumix_sidecar(gumix_bytes) if gumix_bytes else {}
        dmix_bytes = _load_sidecar_bytes(reader, "deepseek4.dmix.sidecar", ".dmix.bin")
        dmix_table = parse_dmix_sidecar(dmix_bytes) if dmix_bytes else {}
        q256_signs: np.ndarray | None = None
        q256_t: np.ndarray | None = None
        if "luce.lutvq.q256_signs" in reader.tensors:
            q256_signs, q256_t = _load_lutvq_q256_signs(reader)

        layer_list = list(range(n_dir_layers)) if layers is None else list(layers)
        out_path = Path(output_gguf_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Write adapter GGUF using vendored gguf-py GGUFWriter.
        # Note: luce_server (server/src/common/lora.cpp) requires general.type="adapter"
        # and adapter.type="lora" per standard llama.cpp LoRA GGUF specification.
        writer = gguf.GGUFWriter(str(out_path), arch=arch)
        writer.add_type("adapter")
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", 1.0)

        n_pairs = 0
        tensor_names: list[str] = []

        for layer in layer_list:
            if layer < 0 or layer >= n_dir_layers:
                raise ValueError(f"Layer index {layer} out of range [0, {n_dir_layers})")
            v = directions[layer]
            v_norm = float(np.linalg.norm(v))
            if not np.isfinite(v_norm):
                raise ValueError(f"Layer {layer}: direction is not finite")
            if v_norm == 0.0:
                continue

            prefix = f"blk.{layer}."

            # 1) blk.{layer}.attn_output_b.weight (2D, dmix class 4)
            attn_name = prefix + "attn_output_b.weight"
            if attn_name in reader.tensors:
                info = reader.tensors[attn_name]
                w = dequantize_tensor_2d(
                    reader,
                    info,
                    dmix_entry=dmix_table.get((layer, 4)),
                    rocmfp2_affine=rocmfp2_affine,
                    q256_signs=q256_signs,
                    q256_t=q256_t,
                )
                a, b = compute_rank1_lora_2d(w, v, lam)
                writer.add_tensor(attn_name + ".lora_a", a.astype(np_out_dtype))
                writer.add_tensor(attn_name + ".lora_b", b.astype(np_out_dtype))
                tensor_names.append(attn_name)
                n_pairs += 1

            # 2) blk.{layer}.ffn_down_shexp.weight (2D)
            shexp_name = prefix + "ffn_down_shexp.weight"
            if shexp_name in reader.tensors:
                info = reader.tensors[shexp_name]
                w = dequantize_tensor_2d(
                    reader,
                    info,
                    dmix_entry=None,
                    rocmfp2_affine=rocmfp2_affine,
                    q256_signs=q256_signs,
                    q256_t=q256_t,
                )
                a, b = compute_rank1_lora_2d(w, v, lam)
                writer.add_tensor(shexp_name + ".lora_a", a.astype(np_out_dtype))
                writer.add_tensor(shexp_name + ".lora_b", b.astype(np_out_dtype))
                tensor_names.append(shexp_name)
                n_pairs += 1

            # 3) blk.{layer}.ffn_down_exps.weight (3D, gumix surface 2)
            exps_name = prefix + "ffn_down_exps.weight"
            if exps_name in reader.tensors:
                info = reader.tensors[exps_name]
                a3, b3 = compute_rank1_lora_3d_streaming(
                    reader,
                    info,
                    v,
                    lam,
                    gumix_entry=gumix_table.get((layer, 2)),
                    rocmfp2_affine=rocmfp2_affine,
                    q256_signs=q256_signs,
                    q256_t=q256_t,
                )
                writer.add_tensor(exps_name + ".lora_a", a3.astype(np_out_dtype))
                writer.add_tensor(exps_name + ".lora_b", b3.astype(np_out_dtype))
                tensor_names.append(exps_name)
                n_pairs += 1

        if n_pairs == 0:
            raise ValueError(
                f"No matching target tensors found in {base_gguf_path} for layers {layer_list}"
            )

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    return {
        "architecture": arch,
        "n_layers": len(layer_list),
        "n_embd": n_embd,
        "n_pairs": n_pairs,
        "tensors": tensor_names,
        "output": str(output_gguf_path),
    }


# ─── Synthetic GGUF self-test helpers ───────────────────────────────────


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape((-1, 32))
    n_blocks = flat.shape[0]
    out = bytearray(n_blocks * 34)
    for b in range(n_blocks):
        block = flat[b]
        amax = float(np.max(np.abs(block)))
        d = np.float16(amax / 127.0) if amax > 0.0 else np.float16(0.0)
        d_f32 = float(d)
        if d_f32 > 0.0:
            q = np.clip(np.round(block / d_f32), -127, 127).astype(np.int8)
        else:
            q = np.zeros(32, dtype=np.int8)
        off = b * 34
        out[off : off + 2] = d.tobytes()
        out[off + 2 : off + 34] = q.tobytes()
    return bytes(out)


def _pack_rocmfp2_blocks(codes: np.ndarray, meta: np.ndarray) -> bytes:
    """Pack codes (n_blocks, 32) in 0..3 and meta (n_blocks, 2) uint8 into 10B blocks."""
    n_blocks = codes.shape[0]
    qs = (
        (codes[:, 0::4] & 3)
        | ((codes[:, 1::4] & 3) << 2)
        | ((codes[:, 2::4] & 3) << 4)
        | ((codes[:, 3::4] & 3) << 6)
    ).astype(np.uint8)
    packed = np.concatenate([qs, meta.astype(np.uint8)], axis=1)
    assert packed.shape == (n_blocks, 10)
    return packed.tobytes()


def _f32_to_bf16_u16(vals: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(vals, dtype="<f4").view("<u4")
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")


def _write_raw_gguf(
    path: Path,
    arch: str,
    kv_extras: dict[str, bytes],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """Write a minimal valid GGUF v3 file supporting arbitrary GGML tensor type IDs."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_items: list[tuple[str, int, bytes]] = [
        ("general.architecture", int(GGUFValueType.STRING), pack_str(arch)),
        ("general.alignment", int(GGUFValueType.UINT32), struct.pack("<I", alignment)),
    ]
    for k, blob in kv_extras.items():
        val_bytes = struct.pack("<IQ", int(GGUFValueType.UINT8), len(blob)) + blob
        kv_items.append((k, int(GGUFValueType.ARRAY), val_bytes))

    hdr = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kv_items))
    kv_buf = bytearray()
    for k, vtype, vbytes in kv_items:
        kv_buf += pack_str(k) + struct.pack("<I", vtype) + vbytes

    ti_buf = bytearray()
    data_chunks: list[bytes] = []
    rel_off = 0
    for name, ne, ggml_type, payload in tensors:
        ti_buf += pack_str(name)
        ti_buf += struct.pack("<I", len(ne))
        for d in ne:
            ti_buf += struct.pack("<Q", d)
        ti_buf += struct.pack("<IQ", ggml_type, rel_off)
        pad = (alignment - (len(payload) % alignment)) % alignment
        data_chunks.append(payload + b"\x00" * pad)
        rel_off += len(payload) + pad

    prefix_len = len(hdr) + len(kv_buf) + len(ti_buf)
    pre_pad = (alignment - (prefix_len % alignment)) % alignment
    with path.open("wb") as fp:
        fp.write(hdr)
        fp.write(kv_buf)
        fp.write(ti_buf)
        fp.write(b"\x00" * pre_pad)
        for chunk in data_chunks:
            fp.write(chunk)


def _pack_lutvq_symbols(u: np.ndarray, b_step: int) -> bytes:
    """Pack uint8 symbol array u (..., sl) in [0, 2^b_step - 1] matching ggml-luce-lutvq.h."""
    if b_step == 8:
        return np.ascontiguousarray(u, dtype=np.uint8).tobytes()
    flat = np.ascontiguousarray(u, dtype=np.uint64).reshape((-1, 8))
    n_grp = flat.shape[0]
    mask = np.uint64((1 << b_step) - 1)
    shifts = np.arange(8, dtype=np.uint64) * np.uint64(b_step)
    words = np.zeros(n_grp, dtype=np.uint64)
    for k in range(8):
        words |= (flat[:, k] & mask) << shifts[k]
    out = np.empty((n_grp, b_step), dtype=np.uint8)
    for j in range(b_step):
        out[:, j] = ((words >> np.uint64(8 * j)) & np.uint64(0xFF)).astype(np.uint8)
    return out.tobytes()


def _fwht256_scalar_ref(buf: np.ndarray) -> np.ndarray:
    """Exact scalar port of luce::lutvq::fwht256_inplace for self-test verification."""
    v = buf.astype(np.float32, copy=True)
    length = 1
    while length < 256:
        for i in range(0, 256, length << 1):
            for j in range(length):
                a = np.float32(v[i + j])
                b = np.float32(v[i + j + length])
                v[i + j] = np.float32(a + b)
                v[i + j + length] = np.float32(a - b)
        length <<= 1
    return v


def _dequant_lutvq_row_scalar_ref(
    row_codes: bytes,
    row_scales_f16: np.ndarray,
    lut: np.ndarray,
    signs: np.ndarray,
    mode: int,
    in_f: int,
) -> np.ndarray:
    """Exact scalar port of luce::lutvq::dequant_row_unrot_host (ggml-luce-lutvq.h)."""
    sp = _LUTVQ_MODE_SPECS[mode]
    n_sg = in_f // QK_LUCE_LUTVQ
    d_dim = sp.d_dim
    sl = sp.sl_per_chunk
    b = sp.b_step
    u_mask = (1 << b) - 1
    out = np.empty((in_f,), dtype=np.float32)

    for sg in range(n_sg):
        eff_rs = np.float32(np.float32(row_scales_f16[sg]) * LUCE_LUTVQ_EXP27_INV)
        buf = np.empty((QK_LUCE_LUTVQ,), dtype=np.float32)
        for half in range(2):
            ch_off = (sg * 2 + half) * sp.code_bytes_per_chunk
            ch = row_codes[ch_off : ch_off + sp.code_bytes_per_chunk]
            edges = [0] * sl
            prev = 0
            if b == 8:
                for t in range(sl):
                    u = ch[t]
                    edges[t] = (prev << 8) | u
                    prev = u & sp.s_mask
            else:
                n_grp = sl >> 3
                for g in range(n_grp):
                    word = 0
                    for j in range(b):
                        word |= ch[g * b + j] << (8 * j)
                    for k in range(8):
                        u = (word >> (k * b)) & u_mask
                        edges[(g << 3) + k] = (prev << b) | u
                        prev = u & sp.s_mask
            for t in range(sl):
                c_vec = lut[sg, edges[t]]
                base = half * LUCE_LUTVQ_CHUNK_WEIGHTS + t * d_dim
                for d_i in range(d_dim):
                    buf[base + d_i] = np.float32(np.float32(c_vec[d_i]) * eff_rs)
        fw = _fwht256_scalar_ref(buf)
        out[sg * 256 : (sg + 1) * 256] = fw * np.float32(0.0625) * signs.astype(np.float32)
    return out


def _build_synthetic_lutvq_tensor_payload(
    rng: np.random.Generator,
    base_name: str,
    in_f: int,
    out_f: int,
    modes: list[int],
    q256_signs: np.ndarray,
    *,
    is_3d: bool,
) -> tuple[list[tuple[str, tuple[int, ...], int, bytes]], np.ndarray]:
    """Synthesize a valid GGML_TYPE_LUCE_LUTVQ weight + companion I8 tensors + reference W."""
    n_expert = len(modes)
    assert is_3d or n_expert == 1
    n_sg = in_f // QK_LUCE_LUTVQ
    q256_t = _build_q256_t(q256_signs)

    used_dims = sorted({_LUTVQ_MODE_SPECS[m].d_dim for m in modes})
    luts: dict[int, np.ndarray] = {}
    for d_dim in used_dims:
        luts[d_dim] = rng.integers(-127, 128, size=(n_sg, LUCE_LUTVQ_LUT_SIZE, d_dim), dtype=np.int8)

    scales_chunks: list[bytes] = []
    codes_slab = bytearray()
    descs_buf = bytearray()
    w_ref = np.zeros((n_expert, out_f, in_f), dtype=np.float32)

    want_scales = out_f * n_sg * 2
    for e, mode in enumerate(modes):
        sp = _LUTVQ_MODE_SPECS[mode]
        u = rng.integers(0, 1 << sp.b_step, size=(out_f, n_sg, 2, sp.sl_per_chunk), dtype=np.uint8)
        exp_codes = _pack_lutvq_symbols(u, sp.b_step)
        assert len(exp_codes) == out_f * n_sg * sp.code_bytes_per_sg

        # EXP_BIAS = -27 FP16 scales stored as eff_rs * 256.0f.
        scales_f16 = rng.uniform(0.25, 2.5, size=(out_f, n_sg)).astype("<f2")
        exp_scales = scales_f16.tobytes()
        assert len(exp_scales) == want_scales

        codes_offset = len(codes_slab)
        assert codes_offset % 256 == 0
        codes_slab.extend(exp_codes)
        pad = (256 - (len(codes_slab) % 256)) % 256
        codes_slab.extend(b"\x00" * pad)

        scales_chunks.append(exp_scales)
        descs_buf.extend(
            _LUTVQ_DESC_STRUCT.pack(
                codes_offset,
                e * want_scales,
                len(exp_codes),
                want_scales,
                2 * 3 + sp.d_idx,
                0,
                mode,
                LUCE_LUTVQ_FLAGS_V1,
            )
        )
        w_ref[e] = dequantize_lutvq_slice(
            exp_codes, exp_scales, luts[sp.d_dim], q256_t, (out_f, in_f), mode
        )

    weight_shape = (in_f, out_f, n_expert) if is_3d else (in_f, out_f)
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        (base_name + ".weight", weight_shape, GGML_TYPE_LUCE_LUTVQ, b"".join(scales_chunks)),
        (base_name + ".lutvq_index", (len(descs_buf),), GGML_TYPE_I8, bytes(descs_buf)),
        (base_name + ".lutvq_codes", (len(codes_slab),), GGML_TYPE_I8, bytes(codes_slab)),
    ]
    for d_dim, suffix in ((8, ".lutvq_lut_d8"), (4, ".lutvq_lut_d4"), (2, ".lutvq_lut_d2")):
        if d_dim in luts:
            lt_bytes = luts[d_dim].tobytes()
            tensors.append((base_name + suffix, (len(lt_bytes),), GGML_TYPE_I8, lt_bytes))

    return tensors, (w_ref if is_3d else w_ref[0])


def _self_test_lutvq(rng: np.random.Generator) -> None:
    """Verify GGML_TYPE_LUCE_LUTVQ dequant across all 9 modes and end-to-end LoRA build."""
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=QK_LUCE_LUTVQ)
    q256_t = _build_q256_t(signs)

    # 1. Exact scalar parity against ggml-luce-lutvq.h dequant_row_unrot_host + Q256 orthogonality
    #    for every mode 0..8 across 2 supergroups (in_f=512).
    in_f_unit = 512
    out_f_unit = 3
    n_sg_unit = in_f_unit // QK_LUCE_LUTVQ
    x_unit = rng.normal(size=(in_f_unit,)).astype(np.float32)

    for mode in range(LUCE_LUTVQ_NUM_MODES):
        sp = _LUTVQ_MODE_SPECS[mode]
        lut = rng.integers(-127, 128, size=(n_sg_unit, LUCE_LUTVQ_LUT_SIZE, sp.d_dim), dtype=np.int8)
        u = rng.integers(0, 1 << sp.b_step, size=(out_f_unit, n_sg_unit, 2, sp.sl_per_chunk), dtype=np.uint8)
        codes_bytes = _pack_lutvq_symbols(u, sp.b_step)
        scales_f16 = rng.uniform(0.2, 3.0, size=(out_f_unit, n_sg_unit)).astype("<f2")
        scales_bytes = scales_f16.tobytes()

        w_vec = dequantize_lutvq_slice(
            codes_bytes, scales_bytes, lut, q256_t, (out_f_unit, in_f_unit), mode
        )
        row_code_bytes = n_sg_unit * sp.code_bytes_per_sg
        for r in range(out_f_unit):
            r_codes = codes_bytes[r * row_code_bytes : (r + 1) * row_code_bytes]
            w_scalar = _dequant_lutvq_row_scalar_ref(
                r_codes, scales_f16[r], lut, signs, mode, in_f_unit
            )
            np.testing.assert_allclose(w_vec[r], w_scalar, atol=1e-5, rtol=1e-5)

            # Algebraic identity: dot(x, W_unrot[r]) == dot(x @ Q256, W_rot[r]).
            y_unrot = float(np.dot(x_unit.astype(np.float64), w_vec[r].astype(np.float64)))
            y_rot = 0.0
            edges_r = _unpack_lutvq_edges(r_codes, 1, n_sg_unit, mode)[0]
            for sg in range(n_sg_unit):
                xr = _fwht256_scalar_ref(
                    x_unit[sg * 256 : (sg + 1) * 256] * signs.astype(np.float32)
                ) * np.float32(0.0625)
                eff_rs = float(np.float32(scales_f16[r, sg])) * float(LUCE_LUTVQ_EXP27_INV)
                wr = lut[sg, edges_r[sg]].reshape((256,)).astype(np.float64) * eff_rs
                y_rot += float(np.dot(xr.astype(np.float64), wr))
            assert abs(y_unrot - y_rot) <= 1e-4, (mode, r, y_unrot, y_rot)

    # 2. End-to-end synthetic deepseek41 GGUF with LUT-VQ on attn_output_b (2D),
    #    ffn_down_shexp (2D), and ffn_down_exps (3D across all 9 modes 0..8), plus mixed
    #    Q8_0 and Q2_0_ROCMFP2 on layer 1.
    n_layers = 2
    n_embd = 32
    n_in = 512
    n_expert = LUCE_LUTVQ_NUM_MODES  # 9 experts exercising modes 0..8
    lam = 0.65

    dirs = rng.normal(size=(n_layers, n_embd)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("luce.lutvq.q256_signs", (QK_LUCE_LUTVQ,), GGML_TYPE_I8, signs.tobytes()),
    ]

    t_attn0, w0_attn_ref = _build_synthetic_lutvq_tensor_payload(
        rng, "blk.0.attn_output_b", n_in, n_embd, [2], signs, is_3d=False
    )
    t_shexp0, w0_shexp_ref = _build_synthetic_lutvq_tensor_payload(
        rng, "blk.0.ffn_down_shexp", n_in, n_embd, [5], signs, is_3d=False
    )
    t_exps0, w0_exps_ref = _build_synthetic_lutvq_tensor_payload(
        rng, "blk.0.ffn_down_exps", n_in, n_embd, list(range(LUCE_LUTVQ_NUM_MODES)), signs, is_3d=True
    )
    tensors.extend(t_attn0)
    tensors.extend(t_shexp0)
    tensors.extend(t_exps0)

    # Layer 1: Q8_0 attn_output_b + Q2_0_ROCMFP2 ffn_down_shexp + LUT-VQ ffn_down_exps
    w1_attn_bytes = _quantize_q8_0(rng.normal(scale=0.5, size=(n_embd, n_in)).astype(np.float32))
    w1_attn_ref = dequantize_q8_0(w1_attn_bytes, (n_embd, n_in))

    n_blk_2d = (n_embd * n_in) // 32
    c_shexp1 = rng.integers(0, 4, size=(n_blk_2d, 32), dtype=np.uint8)
    m_shexp1 = rng.integers(15, 75, size=(n_blk_2d, 2), dtype=np.uint8)
    w1_shexp_bytes = _pack_rocmfp2_blocks(c_shexp1, m_shexp1)
    w1_shexp_ref = dequantize_rocmfp2(w1_shexp_bytes, (n_embd, n_in))

    t_exps1, w1_exps_ref = _build_synthetic_lutvq_tensor_payload(
        rng, "blk.1.ffn_down_exps", n_in, n_embd, [0, 1, 4, 8, 3, 6, 7, 2, 5], signs, is_3d=True
    )
    tensors.append(("blk.1.attn_output_b.weight", (n_in, n_embd), GGML_TYPE_Q8_0, w1_attn_bytes))
    tensors.append(("blk.1.ffn_down_shexp.weight", (n_in, n_embd), GGML_TYPE_Q2_0_ROCMFP2, w1_shexp_bytes))
    tensors.extend(t_exps1)

    with tempfile.TemporaryDirectory(prefix="lora_adapter_lutvq_test_") as tmp:
        base_path = Path(tmp) / "base_ds41_lutvq.gguf"
        dir_path = Path(tmp) / "directions.pt"
        adapter_path = Path(tmp) / "adapter_lora_lutvq.gguf"

        _write_raw_gguf(base_path, arch="deepseek41", kv_extras={}, tensors=tensors)
        save_directions_pt(dirs, dir_path)

        summary = build_lora_adapter(
            base_path, dir_path, adapter_path, lam=lam, out_dtype="f32"
        )
        assert summary["n_pairs"] == 6, summary

        out_reader = gguf.GGUFReader(str(adapter_path))
        assert out_reader.get_field("general.architecture").contents() == "deepseek41"
        assert out_reader.get_field("general.type").contents() == "adapter"
        assert out_reader.get_field("adapter.type").contents() == "lora"

        out_tensors = {t.name: t for t in out_reader.tensors}
        assert len(out_tensors) == 12

        x = rng.normal(size=(n_in,)).astype(np.float32)

        def check_2d(name: str, w_ref: np.ndarray, v: np.ndarray) -> None:
            ta = out_tensors[name + ".lora_a"]
            tb = out_tensors[name + ".lora_b"]
            assert tuple(ta.shape.tolist()) == (n_in, 1), (name, ta.shape)
            assert tuple(tb.shape.tolist()) == (1, n_embd), (name, tb.shape)
            a = np.asarray(ta.data, dtype=np.float32)
            b = np.asarray(tb.data, dtype=np.float32)
            y_base = w_ref @ x
            y_lora = y_base + (b @ (a @ x))
            y_expected = y_base - lam * v * float(np.dot(v, y_base))
            np.testing.assert_allclose(y_lora, y_expected, atol=1e-4, rtol=1e-4)

        def check_3d(name: str, w_ref: np.ndarray, v: np.ndarray) -> None:
            ta = out_tensors[name + ".lora_a"]
            tb = out_tensors[name + ".lora_b"]
            assert tuple(ta.shape.tolist()) == (n_in, 1, n_expert), (name, ta.shape)
            assert tuple(tb.shape.tolist()) == (1, n_embd, n_expert), (name, tb.shape)
            a = np.asarray(ta.data, dtype=np.float32)
            b = np.asarray(tb.data, dtype=np.float32)
            for e in range(n_expert):
                y_base = w_ref[e] @ x
                y_lora = y_base + (b[e] @ (a[e] @ x))
                y_expected = y_base - lam * v * float(np.dot(v, y_base))
                np.testing.assert_allclose(y_lora, y_expected, atol=1e-4, rtol=1e-4)

        check_2d("blk.0.attn_output_b.weight", w0_attn_ref, dirs[0])
        check_2d("blk.0.ffn_down_shexp.weight", w0_shexp_ref, dirs[0])
        check_3d("blk.0.ffn_down_exps.weight", w0_exps_ref, dirs[0])
        check_2d("blk.1.attn_output_b.weight", w1_attn_ref, dirs[1])
        check_2d("blk.1.ffn_down_shexp.weight", w1_shexp_ref, dirs[1])
        check_3d("blk.1.ffn_down_exps.weight", w1_exps_ref, dirs[1])


def run_self_test() -> None:
    """End-to-end self-test on synthetic DeepSeek V4.1 GGUFs (Q8_0, 106, 107, 108 LUT-VQ)."""
    rng = np.random.default_rng(2026)
    n_layers = 2
    n_embd = 32
    n_in = 32
    n_expert = 4
    lam = 0.75

    # Unit calibration directions per layer.
    dirs = rng.normal(size=(n_layers, n_embd)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # Layer 0 tensors:
    # - attn_output_b: Q8_0 (type 8)
    w0_attn_src = rng.normal(scale=0.5, size=(n_embd, n_in)).astype(np.float32)
    w0_attn_bytes = _quantize_q8_0(w0_attn_src)
    w0_attn_ref = dequantize_q8_0(w0_attn_bytes, (n_embd, n_in))

    # - ffn_down_shexp: Q2_0_ROCMFP2 (type 107) with both positive and bit-7 negated half-scales
    n_blk_2d = (n_embd * n_in) // 32
    codes_shexp0 = rng.integers(0, 4, size=(n_blk_2d, 32), dtype=np.uint8)
    meta_shexp0 = rng.integers(10, 80, size=(n_blk_2d, 2), dtype=np.uint8)
    meta_shexp0[::2, 1] |= 0x80  # exercise bit-7 sign negation in rocmfpx_fp2_half_scale_to_fp32
    w0_shexp_bytes = _pack_rocmfp2_blocks(codes_shexp0, meta_shexp0)
    w0_shexp_ref = dequantize_rocmfp2(w0_shexp_bytes, (n_embd, n_in))

    # - ffn_down_exps: Q2_1_ROCMFP2_MIX (type 106) with modes [0, 1, 1, 0] and adaptive codebooks
    gumix_modes0 = np.array([0, 1, 1, 0], dtype=np.uint8)
    gumix_books0_f32 = np.zeros((n_expert, 2, 4), dtype=np.float32)
    for e in range(n_expert):
        gumix_books0_f32[e, 0] = np.array([-1.5, -0.3, 0.4, 1.8], dtype=np.float32) + 0.05 * e
        gumix_books0_f32[e, 1] = np.array([-2.0, -0.5, 0.2, 1.2], dtype=np.float32) - 0.03 * e
    gumix_books0_u16 = _f32_to_bf16_u16(gumix_books0_f32)
    gumix_books0_rt = _bf16_u16_to_f32(gumix_books0_u16)

    exps0_chunks = []
    w0_exps_ref = np.zeros((n_expert, n_embd, n_in), dtype=np.float32)
    for e in range(n_expert):
        c_e = rng.integers(0, 4, size=(n_blk_2d, 32), dtype=np.uint8)
        m_e = rng.integers(20, 90, size=(n_blk_2d, 2), dtype=np.uint8)
        if gumix_modes0[e] == 1:
            m_e[:, 1] |= 0x80  # select codebook 1 for second half-block
        b_e = _pack_rocmfp2_blocks(c_e, m_e)
        exps0_chunks.append(b_e)
        w0_exps_ref[e] = dequantize_rocmfp2_mix_slice(
            b_e, (n_embd, n_in), int(gumix_modes0[e]), gumix_books0_rt[e]
        )
    w0_exps_bytes = b"".join(exps0_chunks)

    # Layer 1 tensors:
    # - attn_output_b: Q2_1_ROCMFP2_MIX (type 106) with dmix adaptive codebook
    dmix_books1_f32 = np.array(
        [[-1.25, -0.25, 0.5, 1.5], [-1.75, -0.5, 0.25, 1.0]], dtype=np.float32
    )
    dmix_books1_u16 = _f32_to_bf16_u16(dmix_books1_f32)
    dmix_books1_rt = _bf16_u16_to_f32(dmix_books1_u16)
    c_attn1 = rng.integers(0, 4, size=(n_blk_2d, 32), dtype=np.uint8)
    m_attn1 = rng.integers(15, 75, size=(n_blk_2d, 2), dtype=np.uint8)
    m_attn1[1::2, 0] |= 0x80
    w1_attn_bytes = _pack_rocmfp2_blocks(c_attn1, m_attn1)
    w1_attn_ref = dequantize_rocmfp2_mix_slice(w1_attn_bytes, (n_embd, n_in), 1, dmix_books1_rt)

    # - ffn_down_shexp: Q8_0 (type 8)
    w1_shexp_src = rng.normal(scale=0.5, size=(n_embd, n_in)).astype(np.float32)
    w1_shexp_bytes = _quantize_q8_0(w1_shexp_src)
    w1_shexp_ref = dequantize_q8_0(w1_shexp_bytes, (n_embd, n_in))

    # - ffn_down_exps: Q2_0_ROCMFP2 (type 107)
    n_blk_3d = n_expert * n_blk_2d
    c_exps1 = rng.integers(0, 4, size=(n_blk_3d, 32), dtype=np.uint8)
    m_exps1 = rng.integers(15, 75, size=(n_blk_3d, 2), dtype=np.uint8)
    w1_exps_bytes = _pack_rocmfp2_blocks(c_exps1, m_exps1)
    w1_exps_ref = dequantize_rocmfp2(w1_exps_bytes, (n_expert, n_embd, n_in))

    # Build embedded gumix (layer 0 surface 2) and dmix (layer 1 cls 4) sidecar blobs.
    gumix_blob = (
        b"GUMIXs1\x00"
        + struct.pack("<II", 1, 0)
        + struct.pack("<7I", 0, 2, n_expert, n_embd, n_in, 2, 4)
        + gumix_modes0.tobytes()
        + gumix_books0_u16.tobytes()
    )
    dmix_blob = (
        b"DMIXs1\x00\x00"
        + struct.pack("<II", 1, 0)
        + struct.pack("<6IB3B", 1, 4, GGML_TYPE_Q2_1_ROCMFP2_MIX, 1, 2, 4, 1, 0, 0, 0)
        + dmix_books1_u16.tobytes()
    )

    with tempfile.TemporaryDirectory(prefix="lora_adapter_test_") as tmp:
        base_path = Path(tmp) / "base_ds41.gguf"
        dir_path = Path(tmp) / "directions.pt"
        adapter_path = Path(tmp) / "adapter_lora.gguf"

        _write_raw_gguf(
            base_path,
            arch="deepseek41",
            kv_extras={
                "deepseek4.gumix.sidecar": gumix_blob,
                "deepseek4.dmix.sidecar": dmix_blob,
            },
            tensors=[
                ("blk.0.attn_output_b.weight", (n_in, n_embd), GGML_TYPE_Q8_0, w0_attn_bytes),
                ("blk.0.ffn_down_shexp.weight", (n_in, n_embd), GGML_TYPE_Q2_0_ROCMFP2, w0_shexp_bytes),
                ("blk.0.ffn_down_exps.weight", (n_in, n_embd, n_expert), GGML_TYPE_Q2_1_ROCMFP2_MIX, w0_exps_bytes),
                ("blk.1.attn_output_b.weight", (n_in, n_embd), GGML_TYPE_Q2_1_ROCMFP2_MIX, w1_attn_bytes),
                ("blk.1.ffn_down_shexp.weight", (n_in, n_embd), GGML_TYPE_Q8_0, w1_shexp_bytes),
                ("blk.1.ffn_down_exps.weight", (n_in, n_embd, n_expert), GGML_TYPE_Q2_0_ROCMFP2, w1_exps_bytes),
            ],
        )
        save_directions_pt(dirs, dir_path)

        summary = build_lora_adapter(
            base_path, dir_path, adapter_path, lam=lam, out_dtype="f32"
        )
        assert summary["n_pairs"] == 6, summary

        # Verify output GGUF with vendored gguf.GGUFReader!
        out_reader = gguf.GGUFReader(str(adapter_path))
        assert out_reader.get_field("general.architecture").contents() == "deepseek41"
        assert out_reader.get_field("general.type").contents() == "adapter"
        assert out_reader.get_field("adapter.type").contents() == "lora"
        assert abs(float(out_reader.get_field("adapter.lora.alpha").contents()) - 1.0) < 1e-6

        out_tensors = {t.name: t for t in out_reader.tensors}
        assert len(out_tensors) == 12

        x = rng.normal(size=(n_in,)).astype(np.float32)

        def check_2d(name: str, w_ref: np.ndarray, v: np.ndarray) -> None:
            ta = out_tensors[name + ".lora_a"]
            tb = out_tensors[name + ".lora_b"]
            assert tuple(ta.shape.tolist()) == (n_in, 1), (name, ta.shape)
            assert tuple(tb.shape.tolist()) == (1, n_embd), (name, tb.shape)
            a = np.asarray(ta.data, dtype=np.float32)  # (1, n_in)
            b = np.asarray(tb.data, dtype=np.float32)  # (n_embd, 1)
            y_base = w_ref @ x
            y_lora = y_base + (b @ (a @ x))
            y_expected = y_base - lam * v * float(np.dot(v, y_base))
            np.testing.assert_allclose(y_lora, y_expected, atol=1e-4, rtol=1e-4)

        def check_3d(name: str, w_ref: np.ndarray, v: np.ndarray) -> None:
            ta = out_tensors[name + ".lora_a"]
            tb = out_tensors[name + ".lora_b"]
            assert tuple(ta.shape.tolist()) == (n_in, 1, n_expert), (name, ta.shape)
            assert tuple(tb.shape.tolist()) == (1, n_embd, n_expert), (name, tb.shape)
            a = np.asarray(ta.data, dtype=np.float32)  # (n_expert, 1, n_in)
            b = np.asarray(tb.data, dtype=np.float32)  # (n_expert, n_embd, 1)
            for e in range(n_expert):
                y_base = w_ref[e] @ x
                y_lora = y_base + (b[e] @ (a[e] @ x))
                y_expected = y_base - lam * v * float(np.dot(v, y_base))
                np.testing.assert_allclose(y_lora, y_expected, atol=1e-4, rtol=1e-4)

        check_2d("blk.0.attn_output_b.weight", w0_attn_ref, dirs[0])
        check_2d("blk.0.ffn_down_shexp.weight", w0_shexp_ref, dirs[0])
        check_3d("blk.0.ffn_down_exps.weight", w0_exps_ref, dirs[0])
        check_2d("blk.1.attn_output_b.weight", w1_attn_ref, dirs[1])
        check_2d("blk.1.ffn_down_shexp.weight", w1_shexp_ref, dirs[1])
        check_3d("blk.1.ffn_down_exps.weight", w1_exps_ref, dirs[1])

    _self_test_lutvq(rng)

    print("PASS: lora_adapter.py self-test")


def _parse_layers(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    layers: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            layers.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            layers.append(int(part))
    return sorted(set(layers))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a rank-1 LoRA adapter GGUF from a base GGUF and per-layer direction tensor."
    )
    parser.add_argument(
        "--base-gguf",
        help="Path to the base DeepSeek V4.1 GGUF file (memory-mapped).",
    )
    parser.add_argument(
        "--directions",
        help="Path to directions.pt produced by residual_direction.py.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output LoRA adapter GGUF path.",
    )
    parser.add_argument(
        "--lambda",
        dest="lam",
        type=float,
        default=1.0,
        help="Projection calibration strength lambda (default: 1.0).",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="Optional comma-separated layer indices or ranges (e.g. '8-35' or '10,12,14'). Default: all.",
    )
    parser.add_argument(
        "--dtype",
        choices=("f32", "f16"),
        default="f32",
        help="Output LoRA tensor dtype (default: f32).",
    )
    parser.add_argument(
        "--rocmfp2-affine",
        action="store_true",
        help="Decode type-107 Q2_0_ROCMFP2 blocks using affine code*scale - offset layout.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-test on a tiny synthetic GGUF and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.base_gguf or not args.directions or not args.output:
        parser.error("--base-gguf, --directions, and --output are required unless --self-test is specified.")

    summary = build_lora_adapter(
        args.base_gguf,
        args.directions,
        args.output,
        lam=args.lam,
        layers=_parse_layers(args.layers),
        out_dtype=args.dtype,
        rocmfp2_affine=args.rocmfp2_affine,
    )
    print(
        f"Wrote LoRA adapter {summary['output']} "
        f"(arch={summary['architecture']}, pairs={summary['n_pairs']}, "
        f"lambda={args.lam}, dtype={args.dtype})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
