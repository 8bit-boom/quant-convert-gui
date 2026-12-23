"""GGUF block encoding with llama.cpp's own C code, when a llama.cpp build is around.

The pure-Python encoders (gguf-py for Q4_0..Q8_0, quant_gui/kquants.py for K-quants) produce the
same bytes (on mostly-zero data the legacy Q4/Q5 types can differ in the sign of a zero in a
block header; the decoded weights are identical), but on a 4-core machine ggml's C encoders ran 4-24x faster. This loads `ggml-base` from
the app's llama.cpp folder through ctypes and calls `ggml_quantize_chunk`; anything it cannot do
returns None, and the caller uses the Python encoder as before.

  * The library is COPIED to a cache folder before loading. A loaded DLL is locked on Windows, and
    loading it in place would stop Setup / update.bat from replacing the llama.cpp build.
  * On first load it is checked against the numpy/gguf-py encoders on a small random block of
    every type; if any byte differs it is not used.
  * Input with NaN/inf is left to the Python path (ggml asserts on some such values, which would
    kill the whole app).
  * QUANT_GUI_NATIVE=0 turns it off; GGML_LIB=/path/to/libggml-base points at another build.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
TYPES = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")

_lock = threading.Lock()
_state: dict = {}          # "lib": CDLL or None, "note": why / from where


def _find_library() -> Path | None:
    env = os.environ.get("GGML_LIB")
    if env:
        return Path(env) if Path(env).is_file() else None
    build = APP_DIR / "llama.cpp" / "build" / "bin"
    system = platform.system()
    names = {"Windows": ("ggml-base.dll",), "Darwin": ("libggml-base.dylib",)}.get(system, ("libggml-base.so",))
    for folder in (build / "Release", build):
        for name in names:
            if (folder / name).is_file():
                return folder / name
    return None


def _private_copy(source: Path) -> Path:
    """Copy the library (and an OpenMP runtime next to it) so the original stays replaceable."""
    stat = source.stat()
    folder = APP_DIR / ".ggml_cache" / f"{stat.st_mtime_ns:x}-{stat.st_size:x}"
    target = folder / source.name
    if not target.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        for extra in source.parent.glob("libomp*.dll"):
            shutil.copy2(extra, folder / extra.name)
        partial = folder / (source.name + ".part")
        shutil.copyfile(source, partial)            # follows the .so symlink to the real file
        os.replace(partial, target)
    for old in folder.parent.iterdir():             # earlier builds' copies (skipped while in use)
        if old != folder:
            shutil.rmtree(old, ignore_errors=True)
    return target


def _bind(path: Path):
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(path.parent))
    lib = ctypes.CDLL(str(path))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return lib


def _shape_info(qtype: str, width: int) -> tuple[int, int] | None:
    """(ggml type number, output bytes per row), or None when the row does not fit the block."""
    import gguf

    t = gguf.GGMLQuantizationType[qtype]
    block, size = gguf.GGML_QUANT_SIZES[t]
    return (int(t), width // block * size) if width and width % block == 0 else None


def _encode(lib, x: np.ndarray, qtype: str, threads: int) -> np.ndarray | None:
    width = x.shape[-1]
    info = _shape_info(qtype, width)
    if info is None:
        return None
    type_number, row_bytes = info
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, width)
    rows = flat.shape[0]
    out = np.zeros((rows, row_bytes), dtype=np.uint8)

    def work(start: int, count: int) -> None:
        written = lib.ggml_quantize_chunk(type_number, flat[start:].ctypes.data, out[start:].ctypes.data,
                                          0, count, width, None)
        if written != count * row_bytes:
            raise RuntimeError(f"ggml wrote {written} bytes, expected {count * row_bytes}")

    if rows:
        work(0, 1)                                  # ggml initialises its tables on first use
    threads = max(1, min(threads, rows - 1))
    if rows > 1:
        step = max(1, -(-(rows - 1) // (threads * 4)))
        jobs = [(s, min(step, rows - s)) for s in range(1, rows, step)]
        if threads > 1 and rows * width > 1 << 18:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(lambda j: work(*j), jobs))
        else:
            for job in jobs:
                work(*job)
    return out.reshape(*x.shape[:-1], row_bytes)


def _self_check(lib) -> str | None:
    """None when every type matches the Python encoders byte for byte, else what differed."""
    from gguf import GGMLQuantizationType, quants

    from . import kquants

    rng = np.random.default_rng(12345)
    x = (rng.standard_normal((8, 512)) * 0.05).astype(np.float32)
    x[1] *= 40
    x[2] = 0
    for name in TYPES:
        if name in kquants.SUPPORTED:
            want = kquants.quantize(x, name)
        else:
            want = quants.quantize(x, GGMLQuantizationType[name])
        got = _encode(lib, x, name, 1)
        if got is None or not np.array_equal(got, np.asarray(want).view(np.uint8).reshape(got.shape)):
            return f"{name} differs from the Python encoder"
    return None


def _load():
    with _lock:
        if "lib" not in _state:
            lib, note = None, "no llama.cpp build found"
            if os.environ.get("QUANT_GUI_NATIVE") == "0":
                note = "turned off (QUANT_GUI_NATIVE=0)"
            else:
                try:
                    source = _find_library()
                    if source is not None:
                        candidate = _bind(_private_copy(source))
                        problem = _self_check(candidate)
                        if problem is None:
                            lib, note = candidate, str(source)
                        else:
                            note = f"not used: {problem}"
                except Exception as exc:  # noqa: BLE001 - any failure just means "use Python"
                    note = f"not used: {exc}"
            _state.update(lib=lib, note=note)
        return _state["lib"]


def available() -> bool:
    return _load() is not None


def description() -> str:
    """One line for a log: which encoder will be used."""
    if available():
        return "llama.cpp's C encoders (ggml)"
    return f"the built-in Python encoders ({_state['note']})"


def reset() -> None:
    """Forget the loaded library (after a llama.cpp rebuild, and in tests)."""
    with _lock:
        _state.clear()


def quantize(x: np.ndarray, qtype: str, threads: int | None = None) -> np.ndarray | None:
    """uint8 (..., bytes_per_row) like gguf.quants.quantize, or None if ggml can't be used for
    this input (no library, unsupported type or row width, non-finite values)."""
    if qtype not in TYPES or x.ndim < 1:
        return None
    lib = _load()
    if lib is None or not np.isfinite(x).all():
        return None
    return _encode(lib, x, qtype, threads or os.cpu_count() or 1)
