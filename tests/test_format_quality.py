import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from quant_gui import format_quality as fq


def test_more_stars_never_means_more_error():
    # typical and outlier error together: INT8 mixed is fine on normal weights but much worse with outliers
    for items in (list(fq.FORMATS.values()), list(fq.GGUF_TYPES)):
        for a in items:
            for b in items:
                if a.stars > b.stars:
                    assert a.typical + a.outliers < b.typical + b.outliers, f"{a.name} is rated above {b.name}"


def test_table_lists_everything_and_says_what_it_does_not_measure():
    text = fq.comparison_markdown()
    for q in list(fq.FORMATS.values()) + list(fq.GGUF_TYPES):
        assert f"| {q.name} |" in text
    assert "weight rounding only" in text and "no image quality comparison" in text


def test_every_format_choice_shows_its_rating():
    pytest.importorskip("gradio")
    pytest.importorskip("gguf")
    import app

    keys = [key for _, key in app.FORMAT_CHOICES]
    assert set(keys) == set(fq.FORMATS) | {"gguf"}
    for label, key in app.FORMAT_CHOICES:
        assert "★" in label and app.FORMAT_LABEL_BY_KEY[key] == label
