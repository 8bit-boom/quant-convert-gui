import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from quant_gui import llamacpp_backend as lcpp


@pytest.fixture()
def tool(tmp_path, monkeypatch):
    """A fake built llama.cpp: records the command; --help support is switchable."""
    im = tmp_path / "im.gguf"
    im.write_bytes(b"x")
    state = {"cmd": None, "help": True}
    monkeypatch.setattr(lcpp, "_quantize_binary", lambda d: Path("llama-quantize"))
    monkeypatch.setattr(lcpp, "_help_mentions", lambda b, f: state["help"])

    def fake_run(cmd, result=None, **_):
        state["cmd"] = cmd
        result.returncode = 0
        yield "ok\n"

    monkeypatch.setattr(lcpp, "_run_streamed", fake_run)
    state["im"] = str(im)
    state["dir"] = tmp_path
    return state


def run(tool, **kw):
    out = str(tool["dir"] / "o.gguf")
    kw.setdefault("imatrix_file", tool["im"])
    return "".join(lcpp.stream_quantize_target(tool["dir"], "in.gguf", out, **kw)), out


def test_size_and_bpw_commands_pass_no_quant_type(tool):
    log, out = run(tool, target_size_gib=2.5)
    assert tool["cmd"][1:] == ["--imatrix", tool["im"], "--target-size", "2.5g", "in.gguf", out] and "__OK__" in log
    run(tool, target_bpw=4.5)
    assert tool["cmd"][-4:-2] == ["--target-bpw", "4.5"]


@pytest.mark.parametrize("kw,message", [
    (dict(), "exactly one target"),
    (dict(target_size_gib=1, target_bpw=4), "exactly one target"),
    (dict(target_bpw=4, imatrix_file=""), "needs an importance matrix"),
    (dict(target_bpw=4, imatrix_file="/nope.gguf"), "needs an importance matrix"),
])
def test_refusals_do_not_start_the_tool(tool, kw, message):
    log, _ = run(tool, **kw)
    assert message in log and "__FAIL__" in log and tool["cmd"] is None


def test_old_llama_cpp_is_explained(tool):
    tool["help"] = False
    log, _ = run(tool, target_bpw=4)
    assert "Update llama.cpp" in log and tool["cmd"] is None


def test_app_handler_checks_input_and_target():
    pytest.importorskip("gradio")
    pytest.importorskip("gguf")
    import app

    assert "No input GGUF" in next(app.run_llm_target_quantize("/nope.gguf", "GiB (file size)", 2, "", "", ""))[0]
    assert "above 0" in next(app.run_llm_target_quantize(__file__, "bits per weight", 0, "", "", ""))[0]
