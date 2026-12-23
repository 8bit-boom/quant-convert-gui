import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

pytest.importorskip("gradio", reason="app import needs gradio")
pytest.importorskip("gguf")

import app

FNS = {getattr(f.fn, "__name__", ""): f.fn for f in app.demo.fns.values()}


def test_smallest_does_not_hide_the_profile_buttons():
    preset = FNS["krea2_smallest"]()[-1]
    assert app.LABEL_TO_PRESET[preset] == "none"
    assert "visible" not in FNS["krea2_group_visibility"](preset)        # left as it was


@pytest.mark.parametrize("name", ["krea2_balanced", "krea2_compact"])
def test_other_profiles_restore_the_krea2_preset_after_smallest(name):
    assert app.LABEL_TO_PRESET[FNS[name]()[-1]] == "krea2"


def test_buttons_still_follow_the_preset_otherwise():
    vis = FNS["krea2_group_visibility"]
    assert vis(app.PRESET_LABELS["krea2"])["visible"] is True
    other = next(k for k in app.PRESET_LABELS if k not in ("krea2", "none"))
    assert vis(app.PRESET_LABELS[other])["visible"] is False
