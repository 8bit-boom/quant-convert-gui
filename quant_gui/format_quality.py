"""Quality hints for the output formats: one table drives the star ratings and the comparison.

The error figures were measured, not quoted: a 1024x1024 layer was converted to each format,
decoded (ComfyUI's loader; gguf-py for GGUF; the converter's own decoder for NVFP4/MXFP8) and the
layer's output compared with the original's. "typical" is Gaussian weights, "outliers" the same
with a few much larger rows and columns, as real layers have.

It is WEIGHT error only. It leaves out the extra error from quantizing activations at run time
(INT8 math formats a little, INT4 ConvRot the most), uses synthetic weights, and is not an image or
text quality comparison.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Quality:
    name: str
    stars: int            # 1..5
    typical: float        # % output error, normal weights
    outliers: float       # % output error, weights with outliers
    size: int             # % of a BF16 file, for the layers it quantizes


# keys are app.py's FORMAT_CHOICES values
FORMATS = {
    "int8_convrot": Quality("INT8 ConvRot", 5, 1.1, 1.1, 50),
    "int8_plain": Quality("INT8 mixed precision (row scaling)", 4, 1.1, 4.0, 50),
    "w6a8": Quality("W6A8", 5, 2.2, 2.0, 41),
    "mxfp8": Quality("MXFP8", 4, 2.7, 2.6, 52),
    "fp8": Quality("FP8", 4, 3.7, 3.7, 50),
    "w5a8": Quality("W5A8", 4, 4.1, 3.6, 35),
    "w4a8": Quality("W4A8", 3, 7.3, 6.8, 28),
    "nvfp4": Quality("NVFP4", 3, 9.5, 9.0, 28),
    "int4_convrot": Quality("INT4 ConvRot (pick layers), the INT4 layers", 2, 14.2, 12.2, 28),
    "w3a8": Quality("W3A8", 2, 14.9, 13.6, 22),
    "int4_ctq": Quality("INT4 ConvRot (ctq)", 1, 20.3, 19.0, 25),
}

# GGUF depends entirely on the type picked
GGUF_TYPES = (
    Quality("Q8_0", 5, 0.5, 1.2, 53),
    Quality("Q6_K", 4, 1.8, 3.3, 41),
    Quality("Q5_K", 4, 3.6, 5.0, 34),
    Quality("Q5_1", 4, 3.8, 5.2, 38),
    Quality("Q4_K", 3, 7.1, 10.0, 28),
    Quality("Q4_0", 2, 8.6, 15.3, 28),
    Quality("Q3_K", 2, 15.0, 15.5, 21),
    Quality("Q2_K", 1, 29.7, 24.8, 16),
)


def stars(n: int) -> str:
    return "★" * n + "☆" * (5 - n)


def label_hint(key: str) -> str:
    """Short suffix for a format's radio button."""
    if key == "gguf":
        return "★ to ★★★★★ by type"
    q = FORMATS[key]
    return f"{stars(q.stars)} · {q.size}% size"


def comparison_markdown() -> str:
    def rows(items):
        return "\n".join(f"| {q.name} | <span style='white-space:nowrap'>{stars(q.stars)}</span> | {q.typical:.1f}% | {q.outliers:.1f}% | {q.size}% |" for q in items)

    head = "| Format | Quality | Error, typical | Error, with outliers | Size vs BF16 |\n|---|---|---|---|---|\n"
    best_first = sorted(FORMATS.values(), key=lambda q: (q.typical, q.outliers))
    return (
        "**Lower error is better.** Measured on one synthetic layer: how far the layer's output moves "
        "after quantizing its weights.\n\n" + head + rows(best_first)
        + "\n\n**GGUF, by type**\n\n" + head + rows(GGUF_TYPES)
        + "\n\n**Read with care:** this counts weight rounding only. At run time the formats that also "
        "quantize activations lose a bit more, INT4 ConvRot (4-bit activations) most of all. Real models "
        "differ, and no image quality comparison has been made - check a render before you rely on a "
        "small format. Keeping sensitive layers at full precision (model presets) helps every format."
    )
