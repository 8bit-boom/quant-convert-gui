"""Updating llama.cpp: binaries older than the source are replaced, and never lost if that fails."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import pytest

from quant_gui import llamacpp_backend as lcpp


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.email=t@t", "-c", "user.name=t", *args],
                   check=True, capture_output=True)


def commit(repo, text):
    (repo / "convert_hf_to_gguf.py").write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", text)


def put_binaries(d, text):
    (d / "build" / "bin").mkdir(parents=True, exist_ok=True)
    for name in ("llama-quantize", "llama-imatrix"):
        (d / "build" / "bin" / name).write_text(text)


def quantize_text(d):
    return (d / "build" / "bin" / "llama-quantize").read_text()


@pytest.fixture()
def checkout(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git(upstream, "init", "-q")
    commit(upstream, "one")
    d = tmp_path / "llama.cpp"
    subprocess.run(["git", "clone", "-q", "--depth", "1", upstream.as_uri(), str(d)], check=True)
    state = {"dir": d, "upstream": upstream, "builds": 0, "result": "__OK__"}

    def fake_obtain(llamacpp_dir, jobs, prefer, was_prebuilt):
        state["builds"] += 1
        state["was_prebuilt"] = was_prebuilt
        if state["result"] == "__OK__":
            put_binaries(llamacpp_dir, "new")
        yield "building\n"
        yield state["result"]

    monkeypatch.setattr(lcpp, "_stream_obtain_binaries", fake_obtain)
    return state


def test_binaries_without_a_marker_are_replaced_then_left_alone(checkout):
    d = checkout["dir"]
    put_binaries(d, "old")
    assert not lcpp.binaries_current(d)
    assert list(lcpp.stream_build_quantize(d))[-1] == "__OK__"
    assert quantize_text(d) == "new" and lcpp.binaries_current(d) and not (d / "build.old").exists()
    assert "already present" in "".join(lcpp.stream_build_quantize(d))
    assert checkout["builds"] == 1


@pytest.mark.parametrize("cmake_cache,prebuilt", [(False, True), (True, False)])
def test_downloaded_and_compiled_binaries_are_told_apart(checkout, cmake_cache, prebuilt):
    d = checkout["dir"]
    put_binaries(d, "old")
    if cmake_cache:
        (d / "build" / "CMakeCache.txt").write_text("x")
    list(lcpp.stream_build_quantize(d))
    assert checkout["was_prebuilt"] is prebuilt


def test_failed_rebuild_keeps_the_old_binaries(checkout):
    d = checkout["dir"]
    put_binaries(d, "old")
    checkout["result"] = "__FAIL__:2"
    log = list(lcpp.stream_build_quantize(d))
    assert log[-1] == "__FAIL__:2" and "Kept the previous binaries.\n" in log
    assert quantize_text(d) == "old" and not (d / "build.old").exists()


def test_interrupted_rebuild_keeps_the_old_binaries(checkout):
    d = checkout["dir"]
    put_binaries(d, "old")
    stream = lcpp.stream_build_quantize(d)
    for line in stream:
        if line == "building\n":
            break
    stream.close()
    assert quantize_text(d) == "old"


def test_update_pulls_and_rebuilds(checkout):
    d = checkout["dir"]
    put_binaries(d, "old")
    list(lcpp.stream_build_quantize(d))
    commit(checkout["upstream"], "two")
    assert list(lcpp.stream_update_llamacpp(d))[-1] == "__OK__"
    assert (d / "convert_hf_to_gguf.py").read_text() == "two"
    assert checkout["builds"] == 2 and lcpp.binaries_current(d)
    assert list(lcpp.stream_update_llamacpp(d))[-1] == "__OK__" and checkout["builds"] == 2    # nothing new


def test_update_adds_nothing_that_was_not_set_up(checkout, tmp_path):
    assert list(lcpp.stream_update_llamacpp(tmp_path / "absent"))[-1] == "__OK__"
    assert list(lcpp.stream_update_llamacpp(checkout["dir"]))[-1] == "__OK__"      # cloned, never built
    assert checkout["builds"] == 0 and not (checkout["dir"] / "build").exists()


def test_update_script_only_upgrades_installed_packages(monkeypatch):
    import update_extras as ue

    calls = []
    monkeypatch.setattr(ue, "installed", lambda n: n == "gguf")
    monkeypatch.setattr(ue.subprocess, "run", lambda cmd, **k: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    assert ue.update_packages()
    assert calls[0][-2:] == ["--upgrade", "gguf"] and "comfy-kitchen" not in calls[0]


# --- CUDA builds ----------------------------------------------------------------------------------

def gpu(monkeypatch, toolkit=True, system="Linux", nvidia=True):
    monkeypatch.setattr(lcpp, "_nvidia_gpu_present", lambda: nvidia)
    monkeypatch.setattr(lcpp, "_cuda_toolkit", lambda: toolkit)
    monkeypatch.setattr(lcpp, "_toolchain_available", lambda: True)
    monkeypatch.setattr(lcpp.platform, "system", lambda: system)


@pytest.fixture()
def builds(monkeypatch, tmp_path):
    """Records which way binaries were obtained; `fail` lists builds that fail."""
    log, fail = [], set()

    def source(d, jobs=None, cuda=False):
        kind = "cuda" if cuda else "cpu"
        log.append(kind)
        if kind not in fail:
            put_binaries(d, kind)
        yield "__FAIL__:2" if kind in fail else "__OK__"

    def download(d, use_cuda=None):
        log.append("download")
        put_binaries(d, "download")
        yield "__OK__"

    monkeypatch.setattr(lcpp, "_stream_build_from_source", source)
    monkeypatch.setattr(lcpp, "_stream_download_prebuilt", download)
    return tmp_path, log, fail


def obtain(d, was_prebuilt=False):
    return list(lcpp._stream_obtain_binaries(d, None, "auto", was_prebuilt))


@pytest.mark.parametrize("kw,want", [
    (dict(), ["cuda"]),
    (dict(toolkit=False), ["cpu"]),
    (dict(nvidia=False), ["cpu"]),
    (dict(system="Windows"), ["cuda"]),
    (dict(system="Windows", toolkit=False), ["download"]),
    (dict(system="Windows", nvidia=False), ["cpu"]),
])
def test_how_the_tools_are_obtained(monkeypatch, builds, kw, want):
    d, log, _ = builds
    gpu(monkeypatch, **kw)
    obtain(d)
    assert log == want


@pytest.mark.parametrize("system,want", [("Linux", ["cuda", "cpu"]), ("Windows", ["cuda", "download"])])
def test_a_failed_cuda_build_falls_back(monkeypatch, builds, system, want):
    d, log, fail = builds
    gpu(monkeypatch, system=system)
    fail.add("cuda")
    events = obtain(d)
    assert log == want and events[-1] == "__OK__" and "__CUDA_FAILED__" in events


def test_cpu_only_build_is_replaced_once_when_cuda_becomes_possible(checkout, monkeypatch):
    d = checkout["dir"]
    gpu(monkeypatch, toolkit=False)
    put_binaries(d, "old")
    (d / "build" / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=OFF\n")
    (d / "build" / lcpp.BUILT_MARKER).write_text(lcpp.source_commit(d))
    assert lcpp.binaries_current(d)                                   # no toolkit: nothing better to do
    gpu(monkeypatch)
    assert not lcpp.binaries_current(d)
    (d / "build" / lcpp.BUILT_MARKER).write_text(lcpp.source_commit(d) + "\n" + lcpp.CUDA_FAILED)
    assert lcpp.binaries_current(d)                                   # already tried and failed
    (d / "build" / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=ON\n")
    (d / "build" / lcpp.BUILT_MARKER).write_text(lcpp.source_commit(d))
    assert lcpp.binaries_current(d)


# --- prebuilt download: which release -------------------------------------------------------------

@pytest.mark.parametrize("use_cuda", [False, True])
def test_download_skips_releases_without_windows_builds(monkeypatch, tmp_path, use_cuda):
    """llama.cpp's "latest" release can carry no binaries at all (v1.2.0 did)."""
    import io
    import json
    import urllib.request

    def asset(name):
        return {"name": name, "browser_download_url": f"https://example.invalid/{name}"}

    releases = [
        {"tag_name": "v1.2.0", "assets": [asset("source.tar.gz")]},
        {"tag_name": "b100", "assets": [asset("llama-b100-bin-win-cpu-x64.zip"),
                                        asset("llama-b100-bin-win-cuda-12.4-x64.zip"),
                                        asset("cudart-llama-bin-win-cuda-12.4-x64.zip")]},
    ]
    asked = []

    def fake_urlopen(url, timeout=0):
        asked.append(url)
        if url.endswith("?per_page=30"):
            return io.BytesIO(json.dumps(releases).encode())
        raise OSError("stop here: the release has been chosen")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(lcpp, "local_build_tag", lambda d: None)
    log = "".join(lcpp._stream_download_prebuilt(tmp_path, use_cuda=use_cuda))
    assert "Release b100" in log and asked[-1].startswith("https://example.invalid/llama-b100-bin-win-")
    assert ("cuda" in asked[-1]) is use_cuda
