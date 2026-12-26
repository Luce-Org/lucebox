#!/usr/bin/env python3
"""Residual projection calibration: extract per-layer direction vectors from residual dumps.

Loads two sets of binary residual dumps produced by luce_server with
LUCE_DUMP_RESIDUALS=<path> (prompt set A and prompt set B), applies symmetric
winsorization across samples, computes per-layer

    direction = normalize(mean(B) - mean(A))

with optional orthogonalization against the mean(A) direction, and writes a
(n_layers, n_embd) float32 tensor to directions.pt via torch.
"""

from __future__ import annotations

import argparse
import collections
import glob
import io
import os
import pickle
import struct
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import numpy as np

DUMP_MAGIC = b"LRSD"
DUMP_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sIII")


def read_residual_dump(path: str | Path) -> np.ndarray:
    """Read a single LRSD v1 binary residual dump -> float32 array (n_layers, n_embd)."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"{p}: file too small ({len(raw)} bytes) for residual dump header")
    magic, version, n_layers, n_embd = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != DUMP_MAGIC:
        raise ValueError(f"{p}: invalid magic {magic!r}, expected {DUMP_MAGIC!r}")
    if version != DUMP_VERSION:
        raise ValueError(f"{p}: unsupported version {version}, expected {DUMP_VERSION}")
    if n_layers == 0 or n_embd == 0:
        raise ValueError(f"{p}: invalid dimensions n_layers={n_layers}, n_embd={n_embd}")
    expected_bytes = HEADER_STRUCT.size + n_layers * n_embd * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"{p}: size mismatch (got {len(raw)} bytes, expected {expected_bytes} "
            f"for {n_layers}x{n_embd} float32)"
        )
    arr = np.frombuffer(raw, dtype="<f4", offset=HEADER_STRUCT.size)
    return arr.reshape((n_layers, n_embd)).astype(np.float32, copy=True)


def write_residual_dump(path: str | Path, data: np.ndarray) -> None:
    """Write a (n_layers, n_embd) float32 array in LRSD v1 binary dump format."""
    arr = np.ascontiguousarray(data, dtype="<f4")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array (n_layers, n_embd), got {arr.shape}")
    header = HEADER_STRUCT.pack(DUMP_MAGIC, DUMP_VERSION, arr.shape[0], arr.shape[1])
    Path(path).write_bytes(header + arr.tobytes())


def resolve_dump_paths(specs: list[str]) -> list[Path]:
    """Expand directories, globs, and explicit .bin file paths into a sorted unique list."""
    paths: list[Path] = []
    seen: set[Path] = set()
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            candidates = sorted(p.glob("*.bin"))
        elif any(ch in spec for ch in "*?[]"):
            candidates = [Path(m) for m in sorted(glob.glob(spec))]
        else:
            candidates = [p]
        for c in candidates:
            rc = c.resolve()
            if rc not in seen:
                seen.add(rc)
                paths.append(c)
    if not paths:
        raise ValueError(f"No residual dump .bin files matched: {specs}")
    return paths


def load_dump_set(specs: list[str]) -> np.ndarray:
    """Load a prompt set of .bin dumps -> float64 array (n_samples, n_layers, n_embd)."""
    paths = resolve_dump_paths(specs)
    arrays: list[np.ndarray] = []
    expected_shape: tuple[int, int] | None = None
    for path in paths:
        arr = read_residual_dump(path)
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError(
                f"{path}: shape {arr.shape} does not match expected {expected_shape}"
            )
        arrays.append(arr.astype(np.float64))
    return np.stack(arrays, axis=0)


def symmetric_winsorize(samples: np.ndarray, quantile: float = 0.95) -> np.ndarray:
    """Clip samples symmetrically along axis 0 to [quantile(1 - q), quantile(q)]."""
    if not (0.5 < quantile <= 1.0):
        raise ValueError(f"Winsorization quantile must be in (0.5, 1.0], got {quantile}")
    if quantile >= 1.0 or samples.shape[0] <= 1:
        return samples.copy()
    lo = np.quantile(samples, 1.0 - quantile, axis=0)
    hi = np.quantile(samples, quantile, axis=0)
    return np.clip(samples, lo, hi)


def compute_directions(
    set_a: np.ndarray,
    set_b: np.ndarray,
    *,
    winsorize_quantile: float = 0.95,
    orthogonalize: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute per-layer unit direction = normalize(mean(B) - mean(A)).

    Applies symmetric winsorization at `winsorize_quantile` to prompt set A and
    prompt set B independently before taking means. When `orthogonalize` is True,
    projects out the component along normalize(mean(A)) before final normalization.
    Returns float32 array of shape (n_layers, n_embd).
    """
    if set_a.ndim != 3 or set_b.ndim != 3:
        raise ValueError(f"Expected 3D arrays (N, L, D), got {set_a.shape} and {set_b.shape}")
    if set_a.shape[1:] != set_b.shape[1:]:
        raise ValueError(
            f"Prompt set A shape {set_a.shape[1:]} != prompt set B shape {set_b.shape[1:]}"
        )

    a_win = symmetric_winsorize(set_a.astype(np.float64, copy=False), winsorize_quantile)
    b_win = symmetric_winsorize(set_b.astype(np.float64, copy=False), winsorize_quantile)

    mean_a = a_win.mean(axis=0)  # (L, D)
    mean_b = b_win.mean(axis=0)  # (L, D)
    diff = mean_b - mean_a       # (L, D)

    if orthogonalize:
        a_norms = np.linalg.norm(mean_a, axis=1, keepdims=True)
        valid_a = a_norms[:, 0] > eps
        if np.any(valid_a):
            a_hat = np.zeros_like(mean_a)
            a_hat[valid_a] = mean_a[valid_a] / a_norms[valid_a]
            proj = np.sum(diff * a_hat, axis=1, keepdims=True) * a_hat
            diff = diff - proj

    norms = np.linalg.norm(diff, axis=1, keepdims=True)
    directions = np.zeros_like(diff)
    valid = norms[:, 0] > eps
    directions[valid] = diff[valid] / norms[valid]
    return directions.astype(np.float32)


def _save_tensor_pt_zip_fallback(arr: np.ndarray, path: Path) -> None:
    """Write a PyTorch-compatible ZIP .pt file when torch is not installed."""
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    numel = int(arr_f32.size)
    shape = tuple(int(s) for s in arr_f32.shape)
    strides = tuple(int(s // arr_f32.itemsize) for s in arr_f32.strides)

    # Construct a minimal pickle referencing torch._utils._rebuild_tensor_v2
    # and torch.FloatStorage so torch.load(..., weights_only=True) reads it natively.
    class _FloatStoragePlaceholder:
        __module__ = "torch"
        __qualname__ = "FloatStorage"

    class _StorageRef:
        pass

    class _TensorProxy:
        def __reduce_ex__(self, protocol: int):
            return (
                _rebuild_tensor_v2,
                (_StorageRef(), 0, shape, strides, False, collections.OrderedDict()),
            )

    def _rebuild_tensor_v2(*args):
        raise RuntimeError("placeholder")

    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"

    class _TorchPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, _StorageRef):
                return ("storage", _FloatStoragePlaceholder, "0", "cpu", numel)
            return None

    # Temporarily expose the module globals so pickle resolves the exact qualnames.
    fake_torch = types.ModuleType("torch")
    fake_torch.FloatStorage = _FloatStoragePlaceholder  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("torch._utils")
    fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2  # type: ignore[attr-defined]
    saved_torch = sys.modules.get("torch")
    saved_utils = sys.modules.get("torch._utils")
    sys.modules["torch"] = fake_torch
    sys.modules["torch._utils"] = fake_utils
    try:
        buf = io.BytesIO()
        _TorchPickler(buf, protocol=2).dump(_TensorProxy())
        pkl_bytes = buf.getvalue()
    finally:
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch
        if saved_utils is None:
            sys.modules.pop("torch._utils", None)
        else:
            sys.modules["torch._utils"] = saved_utils

    prefix = path.stem or "archive"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{prefix}/version", b"3\n")
        zf.writestr(f"{prefix}/byteorder", b"little")
        zf.writestr(f"{prefix}/data.pkl", pkl_bytes)
        zf.writestr(f"{prefix}/data/0", arr_f32.tobytes())


def _load_tensor_pt_zip_fallback(path: Path) -> np.ndarray:
    """Read a single float32 tensor from a PyTorch ZIP .pt file without torch."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_name = next((n for n in names if n.endswith("/data.pkl")), None)
        if pkl_name is None:
            raise ValueError(f"{path}: not a PyTorch ZIP archive (missing data.pkl)")
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)

        storage_map: dict[str, bytes] = {}
        for name in names:
            if name.startswith(prefix + "data/"):
                key = name[len(prefix + "data/") :]
                storage_map[key] = zf.read(name)

        class _StorageType:
            def __init__(self, dtype: np.dtype):
                self.dtype = dtype

        dtype_table = {
            "FloatStorage": np.dtype("<f4"),
            "DoubleStorage": np.dtype("<f8"),
            "HalfStorage": np.dtype("<f2"),
        }

        def _rebuild_tensor_v2(storage_arr, storage_offset, size, stride, requires_grad, backward_hooks):
            arr = storage_arr[storage_offset : storage_offset + int(np.prod(size))]
            return arr.reshape(size).astype(np.float32, copy=True)

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in dtype_table:
                    return _StorageType(dtype_table[name])
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f"Unsupported global {module}.{name}")

            def persistent_load(self, pid):
                tag, storage_type, key, _location, numel = pid
                if tag != "storage":
                    raise pickle.UnpicklingError(f"Unsupported persistent id tag {tag!r}")
                raw = storage_map[str(key)]
                arr = np.frombuffer(raw, dtype=storage_type.dtype, count=int(numel))
                return arr

        result = _Unpickler(io.BytesIO(pkl_bytes)).load()
        if not isinstance(result, np.ndarray):
            raise ValueError(f"{path}: expected tensor array, got {type(result)}")
        return result


def save_directions_pt(directions: np.ndarray, output_path: str | Path) -> None:
    """Save (n_layers, n_embd) float32 directions to output_path via torch."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(directions, dtype=np.float32)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        _save_tensor_pt_zip_fallback(arr, out)
        return
    torch.save(torch.from_numpy(arr), str(out))


def load_directions_pt(path: str | Path) -> np.ndarray:
    """Load (n_layers, n_embd) float32 directions from a .pt file."""
    p = Path(path)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return _load_tensor_pt_zip_fallback(p)
    tensor = torch.load(str(p), map_location="cpu", weights_only=True)
    if isinstance(tensor, dict):
        if "directions" in tensor:
            tensor = tensor["directions"]
        else:
            raise ValueError(f"{p}: dict checkpoint missing 'directions' key")
    return np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype=np.float32)


def run_self_test() -> None:
    """Verify binary dump I/O, winsorization, orthogonalization, normalization, and .pt I/O."""
    rng = np.random.default_rng(12345)
    n_layers = 4
    n_embd = 16
    n_samples = 24

    # Ground-truth unit directions per layer.
    true_dirs = rng.normal(size=(n_layers, n_embd))
    true_dirs /= np.linalg.norm(true_dirs, axis=1, keepdims=True)

    # Distinct non-zero prompt set A means per layer.
    base_a = rng.normal(scale=2.0, size=(n_layers, n_embd))

    # Construct samples: set A around base_a, set B around base_a + 3.0 * true_dirs.
    noise_a = rng.normal(scale=0.05, size=(n_samples, n_layers, n_embd))
    noise_b = rng.normal(scale=0.05, size=(n_samples, n_layers, n_embd))
    samples_a = base_a[None, :, :] + noise_a
    samples_b = (base_a + 3.0 * true_dirs)[None, :, :] + noise_b

    # Inject a severe outlier into one sample of prompt set B to verify winsorization.
    outlier = rng.normal(scale=5000.0, size=(n_layers, n_embd))
    samples_b[0] += outlier

    with tempfile.TemporaryDirectory(prefix="residual_dir_test_") as tmp:
        dir_a = Path(tmp) / "set_a"
        dir_b = Path(tmp) / "set_b"
        dir_a.mkdir()
        dir_b.mkdir()
        for idx in range(n_samples):
            write_residual_dump(dir_a / f"sample_{idx:03d}.bin", samples_a[idx])
            write_residual_dump(dir_b / f"sample_{idx:03d}.bin", samples_b[idx])

        loaded_a = load_dump_set([str(dir_a)])
        loaded_b = load_dump_set([str(dir_b)])
        assert loaded_a.shape == (n_samples, n_layers, n_embd)
        assert loaded_b.shape == (n_samples, n_layers, n_embd)

        # 1. Standard winsorized direction extraction.
        dirs = compute_directions(
            loaded_a, loaded_b, winsorize_quantile=0.95, orthogonalize=False
        )
        assert dirs.shape == (n_layers, n_embd)
        assert dirs.dtype == np.float32

        out_pt = Path(tmp) / "directions.pt"
        save_directions_pt(dirs, out_pt)
        reloaded = load_directions_pt(out_pt)
        assert reloaded.shape == (n_layers, n_embd)
        assert reloaded.dtype == np.float32
        np.testing.assert_allclose(reloaded, dirs, atol=1e-7)

        for layer in range(n_layers):
            norm = float(np.linalg.norm(reloaded[layer]))
            assert abs(norm - 1.0) < 1e-5, f"layer {layer} norm={norm}"
            cos = float(np.dot(reloaded[layer], true_dirs[layer]))
            assert cos > 0.995, f"layer {layer} cosine={cos} (winsorization failed)"

        # Confirm without winsorization the outlier would have corrupted the direction.
        unwinsorized = compute_directions(
            loaded_a, loaded_b, winsorize_quantile=1.0, orthogonalize=False
        )
        mean_unwin_cos = float(
            np.mean([np.dot(unwinsorized[l], true_dirs[l]) for l in range(n_layers)])
        )
        assert mean_unwin_cos < 0.8, f"expected outlier to degrade unwinsorized cosine, got {mean_unwin_cos}"

        # 2. Orthogonalization against mean(A) direction.
        dirs_ortho = compute_directions(
            loaded_a, loaded_b, winsorize_quantile=0.95, orthogonalize=True
        )
        mean_a_win = symmetric_winsorize(loaded_a, 0.95).mean(axis=0)
        for layer in range(n_layers):
            norm = float(np.linalg.norm(dirs_ortho[layer]))
            assert abs(norm - 1.0) < 1e-5, f"ortho layer {layer} norm={norm}"
            a_hat = mean_a_win[layer] / np.linalg.norm(mean_a_win[layer])
            dot_a = abs(float(np.dot(dirs_ortho[layer], a_hat)))
            assert dot_a < 1e-5, f"ortho layer {layer} dot(dir, mean_a_hat)={dot_a}"

    print("PASS: residual_direction.py self-test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute per-layer calibration directions from prompt set A and prompt set B residual dumps."
    )
    parser.add_argument(
        "--set-a",
        nargs="+",
        help="Directory, glob, or .bin file paths for prompt set A residual dumps.",
    )
    parser.add_argument(
        "--set-b",
        nargs="+",
        help="Directory, glob, or .bin file paths for prompt set B residual dumps.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="directions.pt",
        help="Output .pt path for (n_layers, n_embd) float32 direction tensor (default: directions.pt).",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.95,
        help="Symmetric winsorization upper quantile in (0.5, 1.0] (default: 0.95).",
    )
    parser.add_argument(
        "--orthogonalize",
        action="store_true",
        help="Orthogonalize each layer's direction against normalize(mean(A)).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-test with synthetic residual dumps and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.set_a or not args.set_b:
        parser.error("--set-a and --set-b are required unless --self-test is specified.")

    set_a = load_dump_set(args.set_a)
    set_b = load_dump_set(args.set_b)
    directions = compute_directions(
        set_a,
        set_b,
        winsorize_quantile=args.quantile,
        orthogonalize=args.orthogonalize,
    )
    save_directions_pt(directions, args.output)
    print(
        f"Saved directions {tuple(directions.shape)} (float32) from "
        f"N_A={set_a.shape[0]}, N_B={set_b.shape[0]}, quantile={args.quantile}, "
        f"orthogonalize={args.orthogonalize} -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
