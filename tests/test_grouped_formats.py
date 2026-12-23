"""W3A8 / W4A8 / W5A8 through comfy-kitchen: files, fallbacks, sizes, stop/resume."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

torch = pytest.importorskip("torch")
# the real package: test_int4_resume may have put a stand-in "comfy_kitchen" in sys.modules
pytest.importorskip("comfy_kitchen.tensor.w4a8_int8", reason="needs the real comfy-kitchen")

from safetensors import safe_open
from safetensors.torch import save_file

from quant_gui import checkpoints as ckpt
from quant_gui import int4_backend as ib
from quant_gui.run_control import RunCancelled, RunControl
from quant_gui.size_estimate import estimate_int4_mixed, read_header

BITS = {"w3a8": 3, "w4a8": 4, "w5a8": 5}


@pytest.fixture()
def model(tmp_path):
    torch.manual_seed(0)
    w = lambda a, b: (torch.randn(a, b) * 0.02).to(torch.bfloat16)
    src = tmp_path / "m.safetensors"
    save_file({"blocks.0.attn.wq.weight": w(256, 512), "blocks.0.mlp.down.weight": w(256, 768),
               "blocks.0.mid.weight": w(256, 320), "blocks.0.norm.weight": torch.ones(256, dtype=torch.bfloat16),
               "blocks.1.attn.wq.weight": w(256, 512)}, str(src))
    return src


@pytest.mark.parametrize("target", list(BITS))
def test_file_layout_fallback_and_size(tmp_path, model, target):
    out = tmp_path / "o.safetensors"
    stats = ib.convert_int4_mixed(str(model), str(out), None, target=target)
    assert (stats.int4_count, stats.int8_count, stats.kept_count, stats.skipped_shape_count) == (3, 1, 1, 1)
    with safe_open(str(out), "pt") as f:
        base = "blocks.0.attn.wq"
        assert tuple(f.get_tensor(base + ".weight").shape) == (256, 512 * BITS[target] // 8)
        assert tuple(f.get_tensor(base + ".weight_s_rel").shape) == (256, 512 // 16)
        assert tuple(f.get_tensor(base + ".weight_s_channel").shape) == (256,)
        meta = json.loads(bytes(f.get_tensor(base + ".comfy_quant").tolist()).decode())
        assert meta == {"format": ib.GROUPED_FORMATS[target][1], "group_size": 16, "convrot_groupsize": 256}
        assert json.loads(f.metadata()["_quantization_metadata"])["layers"][base] == meta
    estimate = estimate_int4_mixed(read_header(str(model)), None, target=target).estimated_bytes
    assert abs(estimate - out.stat().st_size) / out.stat().st_size < 0.03


def test_error_falls_as_bits_rise(tmp_path, model):
    from comfy_kitchen.tensor.w4a8_int8 import dequantize_w4a8_int8_weight

    with safe_open(str(model), "pt") as f:
        original = f.get_tensor("blocks.0.attn.wq.weight").float()
    errors = []
    for target in ("w3a8", "w4a8", "w5a8"):
        out = tmp_path / f"{target}.safetensors"
        ib.convert_int4_mixed(str(model), str(out), None, target=target)
        with safe_open(str(out), "pt") as f:
            get = lambda s: f.get_tensor("blocks.0.attn.wq." + s)
            codebook = get("weight_codebook") if "blocks.0.attn.wq.weight_codebook" in f.keys() else None
            back = dequantize_w4a8_int8_weight(get("weight"), get("weight_s_rel"), get("weight_s_channel"), codebook,
                                               group_size=16, convrot_groupsize=256, output_dtype=torch.float32)
        errors.append(float((back - original).norm() / original.norm()))
    assert errors[0] > errors[1] > errors[2] and errors[0] < 0.25 and errors[2] < 0.06


def test_stop_and_resume_is_identical(tmp_path, model):
    whole, resumed = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    ib.convert_int4_mixed(str(model), str(whole), None, target="w3a8")
    control = RunControl()
    checkpoint = ckpt.create_checkpoint(tmp_path / "cp", "int4", params={}, output_path=str(resumed))
    with pytest.raises(RunCancelled):
        ib.convert_int4_mixed(str(model), str(resumed), None, target="w3a8", control=control, checkpoint=checkpoint,
                              progress_cb=lambda i, n, k: control.cancel() if i == 3 else None)
    assert not resumed.exists()
    ib.convert_int4_mixed(str(model), str(resumed), None, target="w3a8",
                          checkpoint=ckpt.load_checkpoint(tmp_path / "cp", checkpoint.id))
    with safe_open(str(whole), "pt") as a, safe_open(str(resumed), "pt") as b:
        assert sorted(a.keys()) == sorted(b.keys())
        assert all(torch.equal(a.get_tensor(k), b.get_tensor(k)) for k in a.keys())


def test_too_old_comfy_kitchen_is_explained(monkeypatch, tmp_path, model):
    monkeypatch.setattr(ib, "kitchen_too_old", lambda: "0.2.40")
    with pytest.raises(ib.Int4BackendError, match="too old for W3A8"):
        ib.convert_int4_mixed(str(model), str(tmp_path / "o"), None, target="w3a8")
    ib.convert_int4_mixed(str(model), str(tmp_path / "ok.safetensors"), None, target="w4a8")   # 4-bit is older
