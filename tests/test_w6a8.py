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


# --- INT4 through ctq ----------------------------------------------------------------------------

def test_int4_command_and_resume():
    o = ConvertOptions(input_path="m.safetensors", quant_format="int4", convrot=False)
    args = build_args(o)
    assert "--int4" in args and "--int8" not in args and "--scaling_mode" not in args
    assert not o.supports_native_resume
    assert ConvertOptions(input_path="m", quant_format="int4", convrot=False, custom_layers="a",
                          custom_type="int8").supports_native_resume


def test_int4_size_estimate_keeps_odd_widths():
    o = ConvertOptions(input_path="m", quant_format="int4", convrot=False)
    e = estimate_output_size([_t("a.weight", 64, 512), _t("b.weight", 64, 300)], o)
    assert (e.quantized_count, e.kept_count) == (1, 1)
    assert e.estimated_bytes == 64 * 512 // 2 + 4 * 64 + 64 * 300 * 2


def test_older_formats_need_no_probe():
    from quant_gui import runner

    assert runner.ctq_supports_format("int8", "/no/such/python")
    assert not runner.ctq_supports_format("int4", "/no/such/python")
