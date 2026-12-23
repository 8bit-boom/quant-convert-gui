import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from quant_gui.cli_builder import ConvertOptions, OptionsError, build_args
from quant_gui.size_estimate import TensorHeader, estimate_output_size


def opts(**kw):
    return ConvertOptions(input_path="m.safetensors", quant_format="w6a8", convrot=False, **kw)


def test_command_uses_the_w6a8_flag_and_no_int8_or_scaling_flags():
    args = build_args(opts(preset="krea2"))
    assert "--w6a8" in args and "--krea2" in args
    for unwanted in ("--int8", "--scaling_mode", "--convrot", "--convrot-group-size"):
        assert unwanted not in args


def test_separate_convrot_option_is_refused():
    with pytest.raises(OptionsError, match="only available for INT8"):
        build_args(ConvertOptions(input_path="m.safetensors", quant_format="w6a8", convrot=True))


def test_only_plain_w6a8_lacks_native_resume():
    assert not opts().supports_native_resume
    assert opts(custom_layers="attn", custom_type="int8").supports_native_resume
    assert opts(fallback="int8").supports_native_resume
    assert ConvertOptions(input_path="m.safetensors").supports_native_resume


def _t(name, rows, cols):
    return TensorHeader(name=name, dtype="BF16", shape=[rows, cols], nbytes=rows * cols * 2)


def test_size_estimate_follows_the_per_width_rule():
    def size(cols):
        e = estimate_output_size([_t("blocks.0.w.weight", 64, cols)], opts())
        return e.estimated_bytes, e.quantized_count, e.kept_count
    assert size(512) == (int(64 * 512 * (0.75 + 1 / 16)) + 4 * 64, 1, 0)      # W6A8
    bytes_320, quantized, _ = size(320)                                        # multiple of 64 only: INT8
    assert quantized == 1 and bytes_320 == int(64 * 320 * 1.01)
    assert size(300) == (64 * 300 * 2, 0, 1)                                   # neither: left alone


def test_app_offers_w6a8():
    pytest.importorskip("gradio")
    pytest.importorskip("gguf")
    import app

    assert "w6a8" in dict((v, k) for k, v in app.FORMAT_CHOICES)
    assert "w6a8" in app.FORMAT_HELP
