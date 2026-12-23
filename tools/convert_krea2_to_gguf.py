"""Convert Krea 2 (Raw / Turbo) diffusion transformers to GGUF for ComfyUI.

Krea 2 is a 12.9B text-to-image diffusion transformer (NOT an LLM - the
llama.cpp convert_hf_to_gguf path does not apply). The GGUF produced here
follows the community convention used by molbal/krea2-gguf and
RealRebelAI/KREA-2_GGUFs:

* The GGUF contains ONLY the diffusion transformer. The Qwen3-VL-4B text
  encoder and the Qwen-Image VAE stay as separate safetensors loaded by
  ComfyUI (CLIPLoader type "krea2" / VAELoader).
* Tensor names are stored ComfyUI-native (`blocks.0.attn.wq.weight`, ...)
  and `general.architecture = "krea2"`, which is what gates the GGUF unet
  loader (RealRebelAI/ComfyUI-GGUF_KREA-2 or molbal/ComfyUI-GGUF fork).
* Precision rules (community consensus, see ModelKrea2 in molbal's fork):
    1. 1-D tensors -> F32 (norm scales, modulations, biases)
    2. <= 1024 elements -> F32
    3. key starts with first./last./tproj./tmlp./txtmlp./txtfusion.projector.
       -> F32 (conditioning / output paths)
    4. big BF16 2-D linears -> the requested quant (or BF16 passthrough)
    5. remaining F32 2-D -> F16
* gguf-py can emit F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 directly. K-quants
  (Q2_K, Q3_K_S/M/L, Q4_K_S/M, Q5_K_S/M, Q6_K) have no encoder in gguf-py, so
  they are written by quant_gui/kquants.py (a numpy port of llama.cpp's
  reference quantizers, byte-identical to ggml's encoder on the blocks tested)
  - no patched llama-quantize needed. The S/M/L suffix only changes the file
  type label: llama.cpp's S/M/L mixtures are LLM-specific (attn_v/ffn_down
  get more bits), and the patched tool applies none of that to image
  architectures, so every suffix of a family is the same uniform K type.
  K-quants need rows of 256; other layers use llama.cpp's legacy fallback
  (Q2_K/Q3_K->Q4_0, Q4_K->Q5_0, Q5_K->Q5_1, Q6_K->Q8_0).

Sources:
  * Best: Comfy-Org/Krea-2 `diffusion_models/krea2_{raw,turbo}_bf16.safetensors`
    (single file, ComfyUI-native key names, no renaming needed).
  * Also accepted: HF diffusers shards (krea/Krea-2-*/transformer/...), merged
    and renamed via the diffusers->ComfyUI table below.

Loading (ComfyUI >= v0.25 + a krea2-patched ComfyUI-GGUF fork):
  Unet Loader (GGUF) <- this file
  CLIPLoader <- qwen3vl_4b_fp8_scaled.safetensors, type "krea2"
  VAELoader  <- qwen_image_vae.safetensors
  Turbo: 8 steps, CFG 1.0, euler/simple, shift 1.15.

Usage:
    python tools/convert_krea2_to_gguf.py --src krea2_turbo_bf16.safetensors \
        --dst krea2_turbo_q8_0.gguf --quant q8_0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, for quant_gui.kquants
from quant_gui import kquants  # noqa: E402  (numpy only)
from quant_gui import ggml_native  # noqa: E402
from quant_gui import kquant_plan as kp  # noqa: E402  (numpy + gguf, imported lazily by measure)

# K-quant labels (as listed on Hugging Face) -> the one ggml type they store
KQUANT_LABELS = {
    "q2_k": "Q2_K", "q2_k_l": "Q2_K", "q3_k_s": "Q3_K", "q3_k_m": "Q3_K", "q3_k_l": "Q3_K",
    "q4_k_s": "Q4_K", "q4_k_m": "Q4_K", "q4_k_l": "Q4_K", "q5_k_s": "Q5_K", "q5_k_m": "Q5_K", "q5_k_l": "Q5_K",
    "q6_k": "Q6_K", "q6_k_l": "Q6_K",
}
# llama.cpp tensor_type_fallback for rows that are not a multiple of 256
KQUANT_FALLBACK = {"Q2_K": "Q4_0", "Q3_K": "Q4_0", "Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0"}
QUANT_CHOICES = ["bf16", "f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", *KQUANT_LABELS]

# ---------------------------------------------------------------------------
# minimal safetensors reader (numpy only - no torch dependency)
# ---------------------------------------------------------------------------

_ST_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


class SafetensorsFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            (header_len,) = np.frombuffer(f.read(8), dtype=np.uint64)
            self.header = json.loads(f.read(int(header_len)))
        self.metadata = self.header.get("__metadata__", {})
        # A file shorter than its own header claims is truncated (interrupted download, or an upload
        # copy cut short). numpy would silently hand back short slices and fail later with a
        # confusing reshape error, so say it plainly up front.
        want = 8 + int(header_len) + max(
            (v["data_offsets"][1] for k, v in self.header.items() if k != "__metadata__"), default=0)
        have = self.path.stat().st_size
        if have < want:
            where = str(self.path.resolve())
            temp_copy = "gradio" in where.lower() and "temp" in where.lower()
            raise ValueError(
                f"the file being read is incomplete: {where}\n"
                f"  on disk: {have:,} bytes   its header says: {want:,} bytes   ({(want - have) / 1e6:.1f} MB missing)\n"
                + ("  This path is Gradio's temporary UPLOAD COPY, not your original file: the copy was cut short "
                   "(commonly the temp drive ran out of space). Use the 'Local file path' box with the original "
                   "file's path instead of the upload picker.\n" if temp_copy else
                   "  Compare this size with the original file's size in Explorer. If the original is the full size, "
                   "the converter was given a different, cut-short copy; if it is also this size, the original is "
                   "partial and needs downloading again.\n")
            )
        self._data = np.memmap(self.path, dtype=np.uint8, mode="r")

    def keys(self) -> list[str]:
        return [k for k in self.header if k != "__metadata__"]

    def tensor_info(self, key: str) -> dict:
        return self.header[key]

    def load(self, key: str) -> tuple[np.ndarray, str]:
        """Return (numpy array, source dtype string). BF16 comes back as
        float32 (lossless widening) with source tag 'BF16'."""
        info = self.header[key]
        dt = info["dtype"]
        if dt == "BF16":
            raw = self._slice(info).view(np.uint16)
            return bf16_to_f32(raw).reshape(info["shape"]), "BF16"
        if dt == "F8_E4M3":
            raise ValueError(
                f"{key}: FP8 source is not supported by this converter - use the "
                "BF16 repackaging (Comfy-Org/Krea-2 diffusion_models/*_bf16.safetensors)"
            )
        np_dt = _ST_DTYPES[dt]
        return self._slice(info).view(np_dt).reshape(info["shape"]), dt

    def load_rows(self, key: str, idx: np.ndarray) -> np.ndarray:
        """Float32 rows `idx` of a 2-D BF16/F16/F32 tensor, reading only those rows from disk."""
        info = self.header[key]
        shape = info["shape"]
        if len(shape) != 2:
            raise ValueError(f"{key}: row access needs a 2-D tensor")
        dt = info["dtype"]
        if dt == "BF16":
            raw = self._slice(info).view(np.uint16).reshape(shape)
            return bf16_to_f32(raw[idx])
        if dt in ("F16", "F32"):
            return self._slice(info).view(_ST_DTYPES[dt]).reshape(shape)[idx].astype(np.float32)
        raise ValueError(f"{key}: dtype {dt} is not supported for analysis")

    def _slice(self, info: dict) -> np.ndarray:
        b0, b1 = info["data_offsets"]
        base = 8 + self._header_len
        return self._data[base + b0: base + b1]

    @property
    def _header_len(self) -> int:
        if not hasattr(self, "_hl"):
            with open(self.path, "rb") as f:
                (self._hl,) = np.frombuffer(f.read(8), dtype=np.uint64)
        return int(self._hl)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------
# diffusers (HF) -> ComfyUI key renaming
# ---------------------------------------------------------------------------

_RENAME_EXACT = {
    "img_in.weight": "first.weight",
    "img_in.bias": "first.bias",
    "time_embed.linear_1.weight": "tmlp.0.weight",
    "time_embed.linear_1.bias": "tmlp.0.bias",
    "time_embed.linear_2.weight": "tmlp.2.weight",
    "time_embed.linear_2.bias": "tmlp.2.bias",
    "time_mod_proj.weight": "tproj.1.weight",
    "time_mod_proj.bias": "tproj.1.bias",
    "txt_in.norm.weight": "txtmlp.0.scale",
    "txt_in.linear_1.weight": "txtmlp.1.weight",
    "txt_in.linear_1.bias": "txtmlp.1.bias",
    "txt_in.linear_2.weight": "txtmlp.3.weight",
    "txt_in.linear_2.bias": "txtmlp.3.bias",
    "final_layer.norm.weight": "last.norm.scale",
    "final_layer.linear.weight": "last.linear.weight",
    "final_layer.linear.bias": "last.linear.bias",
}

_RENAME_PATTERNS = [
    (re.compile(r"^text_fusion\."), "txtfusion."),
    (re.compile(r"^transformer_blocks\.(\d+)\."), r"blocks.\1."),
    (re.compile(r"\.norm1\.weight$"), ".prenorm.scale"),
    (re.compile(r"\.norm2\.weight$"), ".postnorm.scale"),
    (re.compile(r"\.attn\.to_q\.weight$"), ".attn.wq.weight"),
    (re.compile(r"\.attn\.to_k\.weight$"), ".attn.wk.weight"),
    (re.compile(r"\.attn\.to_v\.weight$"), ".attn.wv.weight"),
    (re.compile(r"\.attn\.to_gate\.weight$"), ".attn.gate.weight"),
    (re.compile(r"\.attn\.to_out\.0\.weight$"), ".attn.wo.weight"),
    (re.compile(r"\.attn\.norm_q\.weight$"), ".attn.qknorm.qnorm.scale"),
    (re.compile(r"\.attn\.norm_k\.weight$"), ".attn.qknorm.knorm.scale"),
    (re.compile(r"\.ff\."), ".mlp."),
]


def rename_diffusers_key(key: str) -> str:
    if key in _RENAME_EXACT:
        return _RENAME_EXACT[key]
    if key == "final_layer.scale_shift_table":
        return "last.modulation.lin"  # (2, hidden) kept as-is
    m = re.match(r"^transformer_blocks\.(\d+)\.scale_shift_table$", key)
    if m:
        return f"blocks.{m.group(1)}.mod.lin"  # flattened to 1-D downstream
    new = key
    for pat, rep in _RENAME_PATTERNS:
        new = pat.sub(rep, new)
    return new


def looks_like_diffusers(keys: list[str]) -> bool:
    return any(k.startswith(("transformer_blocks.", "img_in.", "time_embed.")) for k in keys)


# ---------------------------------------------------------------------------
# per-tensor GGML type selection (community ModelKrea2 rules)
# ---------------------------------------------------------------------------

HIPREC_PREFIXES = ("first.", "last.", "tproj.", "tmlp.", "txtmlp.", "txtfusion.projector.")
QUANT_THRESHOLD_ELEMS = 1024


def pick_qtype(key: str, shape: tuple[int, ...], src_dtype: str,
               quant: str | None, plan: dict | None = None) -> "object":
    """Return the GGMLQuantizationType for a tensor. `quant` (e.g. 'q8_0')
    is applied to big 2-D BF16 linears only; everything else follows the
    precision rules."""
    from gguf import GGMLQuantizationType as QT

    n_elems = int(np.prod(shape)) if shape else 0
    if len(shape) <= 1:
        return QT.F32
    if n_elems <= QUANT_THRESHOLD_ELEMS:
        return QT.F32
    if key.startswith(HIPREC_PREFIXES):
        return QT.F32
    if plan and key in plan and src_dtype == "BF16" and len(shape) == 2 and n_elems > QUANT_THRESHOLD_ELEMS:
        t = plan[key]                       # per-tensor type chosen by --analyze (only if the shape allows it)
        if (t in kquants.SUPPORTED and shape[-1] % 256 == 0) or (t == "Q8_0" and shape[-1] % 32 == 0):
            return QT[t]
    if quant and src_dtype == "BF16" and len(shape) == 2 and n_elems > QUANT_THRESHOLD_ELEMS:
        if quant in KQUANT_LABELS:
            base = KQUANT_LABELS[quant]
            if shape[-1] % 256 == 0:
                return QT[base]
            if shape[-1] % 32 == 0:
                return QT[KQUANT_FALLBACK[base]]       # what llama-quantize does for such rows
        elif shape[-1] % 32 == 0:
            return QT[quant.upper()]
    if src_dtype == "BF16":
        return QT.BF16
    return QT.F16


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------

def convert(src: Path, dst: Path, quant: str | None, arch: str = "krea2",
            verbose: bool = False, plan: dict | None = None) -> dict:
    import gguf
    from gguf import GGUFWriter

    LlamaFileType = getattr(gguf, "GGMLFileType", None) or gguf.LlamaFileType

    print(f"source: {Path(src).resolve()} ({Path(src).stat().st_size / 1e9:.2f} GB)", flush=True)
    st = SafetensorsFile(src)
    keys = st.keys()
    diffusers = looks_like_diffusers(keys)
    if diffusers:
        print("source looks like HF diffusers naming - applying rename map")
    if not any(k.endswith("attn.wq.weight") or "transformer_blocks.0.attn.to_q" in k
               for k in keys):
        raise SystemExit("not a Krea 2 transformer checkpoint - no attn.wq/to_q keys found")

    name = (quant or "bf16").upper()
    # bartowski-style _L names (Q4_K_L ...) have no enum: label them with the _M type of the family
    file_type = (getattr(LlamaFileType, f"MOSTLY_{name}", None)
                 or getattr(LlamaFileType, f"MOSTLY_{name[:-2]}_M", None)
                 or getattr(LlamaFileType, f"MOSTLY_{KQUANT_LABELS.get(quant, name)}", None))
    if file_type is None:
        raise SystemExit(f"this gguf package has no file type for {quant!r}")
    k_threads = max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"encoding with {ggml_native.description()}", flush=True)
    if plan is not None:
        names = {rename_diffusers_key(k) if diffusers else k for k in keys}
        hit = sum(1 for n in plan if n in names)
        if hit == 0:
            raise SystemExit("the plan file matches no tensor of this model (was it made for a different checkpoint?)")
        print(f"plan: {hit} of {len(plan)} entries match tensors in this file"
              + (f" ({len(plan) - hit} do not and are ignored)" if hit < len(plan) else ""), flush=True)

    writer = GGUFWriter(path=None, arch=arch)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_file_type(file_type)
    cfg = st.metadata.get("config")
    if cfg:
        writer.add_string("config", cfg)

    stats: dict[str, int] = {}
    t0 = time.time()
    for i, key in enumerate(sorted(keys)):
        data, src_dt = st.load(key)
        name = rename_diffusers_key(key) if diffusers else key
        if name.endswith(".mod.lin") and data.ndim == 2:
            data = data.reshape(-1)  # scale_shift_table (6, h) -> [6*h]
        qtype = pick_qtype(name, tuple(data.shape), src_dt, quant, plan)
        tag = qtype.name
        native = None
        if qtype.name in ggml_native.TYPES:           # llama.cpp's C encoder when available, same bytes
            native = ggml_native.quantize(data.astype(np.float32, copy=False), qtype.name, k_threads)
        if native is not None:
            packed = native
        elif qtype.name in kquants.SUPPORTED:
            packed = kquants.quantize(data.astype(np.float32, copy=False), qtype.name, threads=k_threads)
        else:
            packed = gguf.quants.quantize(
                data.astype(np.float32, copy=False)
                if qtype.name not in ("F32", "F16") else data,
                qtype,
            )
        # For quantized targets the writer expects the PACKED byte shape
        # (it converts byte shape -> element shape via raw_dtype). For
        # F32/F16 targets `packed` is the float array itself and the shape
        # passes through unchanged.
        writer.add_tensor(name, packed, raw_dtype=qtype)
        stats[tag] = stats.get(tag, 0) + 1
        if verbose or (i + 1) % 50 == 0 or i == len(keys) - 1:
            print(f"[{time.time() - t0:6.1f}s] {i + 1}/{len(keys)} {name} {src_dt}->{tag}", flush=True)

    writer.write_header_to_file(path=str(dst))
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    print(f"done: {dst} ({dst.stat().st_size / 1e9:.2f} GB, {len(keys)} tensors)")
    print("type histogram:", dict(sorted(stats.items())))
    return stats


_BYTES_PER_ELEM_FIXED = {"F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q4_0": 18 / 32, "Q5_0": 22 / 32, "Q5_1": 24 / 32,
                         "Q8_0": 34 / 32, "Q4_1": 20 / 32}


def analyze(src: Path, out: Path, budget_gb: float | None = None, budget_like: str = "q4_k_m",
            floor: str = "q2_k", ceiling: str = "q8_0", sample_rows: int = 128) -> int:
    """Measure the real K-quant error of every quantizable linear at every level and write a mixed plan
    (see quant_gui/kquant_plan.py for what the numbers do and do not mean). Reads only a row sample of
    each tensor, never converts anything."""
    print(f"source: {Path(src).resolve()} ({Path(src).stat().st_size / 1e9:.2f} GB)", flush=True)
    st = SafetensorsFile(src)
    keys = st.keys()
    diffusers = looks_like_diffusers(keys)
    like = KQUANT_LABELS.get(budget_like.lower(), budget_like.upper())
    entries, fixed_bytes, name_of = [], 0, {}
    for key in sorted(keys):
        info = st.tensor_info(key)
        shape = tuple(info["shape"])
        name = rename_diffusers_key(key) if diffusers else key
        n_elems = int(np.prod(shape)) if shape else 0
        if name.endswith(".mod.lin") and len(shape) == 2:
            shape = (n_elems,)
        # default per-tensor choice when asked for a K-quant: tensors this returns a K type for are plannable
        qt = pick_qtype(name, shape, info["dtype"], "q4_k_m").name
        if qt in kquants.SUPPORTED:
            entries.append(kp.TensorEntry(name, shape[0], shape[1], lambda idx, k=key: st.load_rows(k, idx)))
            name_of[name] = key
        else:
            fixed_bytes += int(n_elems * _BYTES_PER_ELEM_FIXED.get(qt, 4.0))
    if not entries:
        print("error: no quantizable 2-D BF16 linears with a row length that is a multiple of 256 were found "
              "(the analysis needs a BF16 source)", file=sys.stderr)
        return 1
    threads = max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"analyzing {len(entries)} tensors at {', '.join(kp.LADDER)} on {sample_rows} sampled rows each "
          f"({threads} threads) - weights only, no images", flush=True)
    t0 = time.time()

    def progress(i, n, name):
        if i % 20 == 0 or i == n:
            print(f"[{time.time() - t0:6.1f}s] {i}/{n} {name}", flush=True)

    measures, skipped = kp.measure(entries, sample_rows=sample_rows, threads=threads, progress_cb=progress)
    by_name = {e.name: e for e in entries}
    for n in skipped:                                    # non-finite weights: left to the default rule (counted as BF16)
        fixed_bytes += int(by_name[n].rows * by_name[n].cols * 2)
    if skipped:
        print(f"warning: {len(skipped)} tensor(s) contain non-finite values and were left out of the plan", flush=True)
    if budget_gb:
        budget = int(budget_gb * 1e9)
        note = f"{budget_gb:g} GB"
    else:
        ub, _ = kp.uniform(measures, like, fixed_bytes)
        budget, note = ub, f"the size of a uniform {like}"
    plan = kp.allocate(measures, budget, fixed_bytes=fixed_bytes, floor=KQUANT_LABELS.get(floor, floor.upper()),
                       ceiling=KQUANT_LABELS.get(ceiling, ceiling.upper()))
    print()
    print(kp.report(measures, plan, fixed_bytes))
    print(f"\n(budget = {note}; other layers (norms, conditioning, odd shapes) are counted at their default size, "
          f"{fixed_bytes / 1e9:.2f} GB)")
    kp.save_plan(out, plan, {"source": Path(src).name, "budget": note, "sample_rows": sample_rows,
                             "floor": floor, "ceiling": ceiling, "tensors": len(measures)})
    print(f"plan written: {out}\nconvert with:  --plan \"{out}\"  (any --quant works for the layers the plan does not cover)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="source safetensors")
    ap.add_argument("--dst", type=Path, help="output .gguf (not needed with --analyze)")
    ap.add_argument("--quant", default="q8_0", choices=QUANT_CHOICES,
                    help="quant for big BF16 2-D linears (default q8_0; 'bf16' = lossless passthrough; "
                         "q*_k* are K-quants written by quant_gui/kquants.py)")
    ap.add_argument("--arch", default="krea2",
                    help="architecture tag; use 'qwen_image' only if targeting stock city96 nodes")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--analyze", type=Path, metavar="PLAN.json",
                    help="measure every linear at Q2_K..Q8_0 on the real weights and write a mixed plan here "
                         "(no conversion); see quant_gui/kquant_plan.py for what the error means")
    ap.add_argument("--budget-gb", type=float, help="with --analyze: target file size in GB "
                                                      "(default: the size of a uniform --budget-like file)")
    ap.add_argument("--budget-like", default="q4_k_m", choices=list(KQUANT_LABELS),
                    help="with --analyze and no --budget-gb: match the size of this uniform K-quant")
    ap.add_argument("--floor", default="q2_k", choices=["q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0"],
                    help="with --analyze: lowest type a tensor may get")
    ap.add_argument("--ceiling", default="q8_0", choices=["q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0"],
                    help="with --analyze: highest type a tensor may get")
    ap.add_argument("--sample-rows", type=int, default=128, help="with --analyze: rows sampled per tensor")
    ap.add_argument("--plan", type=Path, metavar="PLAN.json",
                    help="convert using a per-tensor plan made by --analyze (other layers follow --quant)")
    args = ap.parse_args(argv)

    if not args.src.is_file():
        print(f"not found: {args.src}", file=sys.stderr)
        return 1
    if args.analyze:
        try:
            args.analyze.parent.mkdir(parents=True, exist_ok=True)
            return analyze(args.src, args.analyze, args.budget_gb, args.budget_like, args.floor, args.ceiling,
                           max(8, args.sample_rows))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.dst is None:
        print("error: --dst is required unless --analyze is given", file=sys.stderr)
        return 1
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        plan = kp.load_plan(args.plan) if args.plan else None
        convert(args.src, args.dst, None if args.quant == "bf16" else args.quant,
                arch=args.arch, verbose=args.verbose, plan=plan)
    except ValueError as exc:       # incomplete source, unsupported dtype: a message, not a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
