"""GPU use for the comfy-kitchen formats: chosen automatically, verified, and never fatal."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

torch = pytest.importorskip("torch")

from quant_gui import int4_backend as ib


@pytest.mark.parametrize("available,capability,want", [
    (True, (8, 6), "cuda"), (True, (7, 0), "cpu"), (False, (8, 6), "cpu"),
])
def test_auto_device(monkeypatch, available, capability, want):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    assert ib.resolve_device("") == ib.resolve_device("auto") == want
    assert ib.resolve_device("cpu") == "cpu" and ib.resolve_device("cuda:1") == "cuda:1"


class FakeTensor:
    """Stands in for a tensor so "moving to the GPU" is observable without one."""

    def __init__(self, where="cpu"):
        self.where = where

    def to(self, device):
        return FakeTensor(device)


def make(monkeypatch, gpu_error=0.1, gpu_raises_on=()):
    calls = []

    def encode(tensor, key, grouped):
        calls.append((key, tensor.where))
        if tensor.where != "cpu" and key in gpu_raises_on:
            raise RuntimeError("CUDA out of memory")
        return {"from": tensor.where}, {}

    monkeypatch.setattr(ib, "_encode_primary", encode)
    monkeypatch.setattr(ib, "_weight_error", lambda t, k, g, o: gpu_error if t["from"] != "cpu" else 0.1)
    return ib._Encoder("cuda", None), calls


def test_good_gpu_is_checked_once_then_trusted(monkeypatch):
    enc, calls = make(monkeypatch)
    assert enc(FakeTensor(), "a")[0] == {"from": "cuda"} and enc(FakeTensor(), "b")[0] == {"from": "cuda"}
    assert calls == [("a", "cuda"), ("a", "cpu"), ("b", "cuda")] and not enc.note


def test_worse_gpu_result_moves_the_whole_run_to_the_cpu(monkeypatch):
    enc, calls = make(monkeypatch, gpu_error=0.5)
    assert enc(FakeTensor(), "a")[0] == {"from": "cpu"} and enc(FakeTensor(), "b")[0] == {"from": "cpu"}
    assert calls[-1] == ("b", "cpu") and "worse" in enc.note


def test_a_layer_the_gpu_cannot_do_is_redone_on_the_cpu(monkeypatch):
    enc, _ = make(monkeypatch, gpu_raises_on=("b",))
    assert enc(FakeTensor(), "a")[0] == {"from": "cuda"}
    assert enc(FakeTensor(), "b")[0] == {"from": "cpu"} and enc.cpu_layers == 1 and "out of memory" in enc.note
    assert enc(FakeTensor(), "c")[0] == {"from": "cuda"}


def test_asking_for_a_missing_gpu_still_converts(tmp_path):
    pytest.importorskip("comfy_kitchen.tensor.w4a8_int8", reason="needs the real comfy-kitchen")
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    from safetensors.torch import load_file, save_file

    src, a, b = (tmp_path / n for n in ("m.safetensors", "gpu.safetensors", "cpu.safetensors"))
    torch.manual_seed(0)
    save_file({"blocks.0.attn.wq.weight": torch.randn(64, 512)}, str(src))
    stats = ib.convert_int4_mixed(str(src), str(a), None, target="w4a8", device="cuda")
    ib.convert_int4_mixed(str(src), str(b), None, target="w4a8", device="cpu")
    assert stats.int4_count == 1 and "done on the CPU" in stats.gpu_note
    x, y = load_file(str(a)), load_file(str(b))
    assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
