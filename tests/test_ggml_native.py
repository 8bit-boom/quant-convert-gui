"""The optional C encoder from a llama.cpp build: same output as Python, and never in the way."""
import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

pytest.importorskip("gguf")

from gguf import GGMLQuantizationType as Q
from gguf import quants

from quant_gui import ggml_native as gn
from quant_gui import kquants

REAL = gn._find_library()


def python_encode(x, name):
    out = kquants.quantize(x, name) if name in kquants.SUPPORTED else quants.quantize(x, Q[name])
    return np.asarray(out).view(np.uint8)


class FakeGgml:
    """ggml_quantize_chunk over raw pointers, implemented with the Python encoders."""

    def __init__(self, corrupt=False):
        self.corrupt = corrupt
        self.calls = []

    def ggml_quantize_chunk(self, type_number, src, dst, start, rows, width, imatrix):
        self.calls.append(rows)
        flat = np.ctypeslib.as_array(ctypes.cast(src, ctypes.POINTER(ctypes.c_float)), (rows, width))
        out = python_encode(flat.copy(), Q(type_number).name).reshape(rows, -1).copy()
        if self.corrupt:
            out[0, -1] ^= 1
        ctypes.memmove(dst, out.ctypes.data, out.size)
        return out.size


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(gn, "APP_DIR", tmp_path)
    monkeypatch.delenv("QUANT_GUI_NATIVE", raising=False)
    gn.reset()
    yield
    gn.reset()


def use_fake(monkeypatch, tmp_path, **kw):
    lib = tmp_path / "libggml-base.so"
    lib.write_bytes(b"stand-in")
    fake = FakeGgml(**kw)
    monkeypatch.setattr(gn, "_find_library", lambda: lib)
    monkeypatch.setattr(gn, "_bind", lambda path: fake)
    return fake


@pytest.mark.parametrize("name", ["Q4_K", "Q8_0", "Q5_1"])
@pytest.mark.parametrize("shape", [(1, 512), (7, 512), (300, 1024), (3, 5, 256)])
def test_rows_are_split_and_reassembled(monkeypatch, tmp_path, name, shape):
    use_fake(monkeypatch, tmp_path)
    x = np.random.default_rng(1).standard_normal(shape).astype(np.float32)
    got = gn.quantize(x, name, threads=4)
    assert np.array_equal(got, python_encode(x, name).reshape(got.shape))


def test_library_is_copied_so_the_original_stays_replaceable(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path)
    loaded = []
    monkeypatch.setattr(gn, "_bind", lambda p: loaded.append(p) or FakeGgml())
    assert gn.available()
    assert loaded[0] != tmp_path / "libggml-base.so" and ".ggml_cache" in loaded[0].parts
    assert str(tmp_path / "libggml-base.so") in gn._state["note"]


def test_a_library_that_disagrees_with_python_is_not_used(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path, corrupt=True)
    assert gn.quantize(np.zeros((4, 512), np.float32), "Q4_K") is None
    assert "differs" in gn.description()


def test_inputs_it_cannot_take_go_back_to_python(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path)
    x = np.ones((4, 512), np.float32)
    assert gn.quantize(x, "F16") is None
    assert gn.quantize(np.ones((4, 100), np.float32), "Q4_K") is None
    x[1, 2] = np.nan
    assert gn.quantize(x, "Q4_K") is None


def test_off_switch_and_no_build(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path)
    monkeypatch.setenv("QUANT_GUI_NATIVE", "0")
    assert not gn.available() and "turned off" in gn.description()
    gn.reset()
    monkeypatch.delenv("QUANT_GUI_NATIVE")
    monkeypatch.setattr(gn, "_find_library", lambda: None)
    assert not gn.available() and "Python" in gn.description()


@pytest.mark.skipif(REAL is None, reason="needs a llama.cpp build (or GGML_LIB)")
@pytest.mark.parametrize("name", gn.TYPES)
def test_real_ggml_decodes_to_the_same_weights(monkeypatch, name):
    monkeypatch.setattr(gn, "_find_library", lambda: REAL)
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((200, 1024)) * (rng.random((200, 1024)) < 0.5)).astype(np.float32)
    got = gn.quantize(x, name)
    want = python_encode(x, name).reshape(got.shape)
    assert np.array_equal(quants.dequantize(got, Q[name]), quants.dequantize(want, Q[name]))
    if name in kquants.SUPPORTED or name == "Q8_0":
        assert np.array_equal(got, want)
