"""Real INT4 ConvRot ("W4A4") conversion, built directly on comfy_kitchen.

Written when `convert_to_quant` (ctq) had no INT4. ctq 1.4.0 added one (the app
offers it too); this backend remains for picking the INT4 layers by regex. It
is built on a kernel shipped by the same ComfyUI ecosystem:
`comfy_kitchen.tensor.convrot_w4a4` implements the identical group-256
Hadamard-rotate + signed-INT4-pack recipe real int4-mixed community models
use (confirmed against silveroxides/comfy-kitchen source and cross-checked
with the Starnodes Model Converter's own working int4_convrot code path,
which produces files ComfyUI actually loads).

This module is a small, from-scratch converter around that same primitive -
not a wrapper around ctq or around the Starnodes ComfyUI node (which can't
run outside ComfyUI). It intentionally keeps the recipe simple for a first
cut: a user-supplied regex picks which layers go to real INT4 ConvRot,
everything else quantizable goes to plain INT8 tensorwise (also via
comfy_kitchen, for metadata compatibility with the rest of the ecosystem),
and preset/exclude-matched layers stay BF16.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .checkpoints import Checkpoint, record_tensor, set_total
from .filters import get_model_filters
from .run_control import RunCancelled

CONVROT_GROUPSIZE = 256
INT4_QUANT_GROUPSIZE = 64  # fixed by comfy_kitchen's int4 tensor-core kernel
MIN_QUANTIZABLE_DIM = 8
MIN_SM_VERSION = (7, 5)  # Turing+ - comfy_kitchen's own TensorCoreConvRotW4A4Layout.MIN_SM_VERSION

# "grouped" formats: ConvRot weights with one scale per 16 values, run through INT8 math.
# target -> (weight bits, ComfyUI's comfy_quant format name). ComfyUI loads them with the same
# code as w6a8_int8; the w3/w5 names need ComfyUI 0.47 or newer.
GROUPED_FORMATS = {"w3a8": (3, "w3a8_int8"), "w4a8": (4, "asym_w4a8_int8"), "w5a8": (5, "w5a8_int8")}
GROUP_SIZE = 16
MIN_KITCHEN_VERSION = (0, 2, 42)  # first comfy-kitchen with the 3- and 5-bit widths


class Int4BackendError(RuntimeError):
    pass


def is_available() -> bool:
    return importlib.util.find_spec("comfy_kitchen") is not None


def kitchen_too_old() -> str | None:
    """The installed comfy-kitchen version when it predates the 3/5-bit formats, else None."""
    import importlib.metadata

    try:
        version = importlib.metadata.version("comfy-kitchen")
    except importlib.metadata.PackageNotFoundError:
        return None
    parts = tuple(int(p) for p in re.findall(r"\d+", version)[:3])
    return version if parts < MIN_KITCHEN_VERSION else None


def _quantize_grouped(tensor, key: str, bits: int, format_name: str):
    """(tensors to write under `key`, quant metadata) for one grouped-scale layer."""
    import torch
    from comfy_kitchen.tensor.w4a8_int8 import quantize_w4a8_int8_weight

    qdata, s_rel, s_channel, correction, codebook = quantize_w4a8_int8_weight(
        tensor.float(), group_size=GROUP_SIZE, convrot_groupsize=CONVROT_GROUPSIZE, bits=bits,
    )
    if correction is not None:      # only asymmetric weights have one; we ask for symmetric
        raise Int4BackendError(f"unexpected correction tensor for {key}")
    base = key[: -len(".weight")] if key.endswith(".weight") else key
    config = {"format": format_name, "group_size": GROUP_SIZE, "convrot_groupsize": CONVROT_GROUPSIZE}
    tensors = {
        key: qdata.contiguous().cpu(),
        f"{base}.weight_s_rel": s_rel.contiguous().cpu(),
        f"{base}.weight_s_channel": s_channel.contiguous().cpu(),
        f"{base}.comfy_quant": torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8),
    }
    if codebook is not None:
        tensors[f"{base}.weight_codebook"] = codebook.contiguous().cpu()
    return tensors, config


def resolve_device(device: str | None) -> str:
    """"auto" (or empty) -> "cuda" on a GPU comfy-kitchen's kernels support (Turing or newer), else "cpu"."""
    device = (device or "").strip() or "auto"
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.get_device_capability() >= MIN_SM_VERSION:
            return "cuda"
    except Exception:  # noqa: BLE001 - a broken CUDA setup just means CPU
        pass
    return "cpu"


def _encode_primary(tensor, key: str, grouped):
    """(tensors to write under `key`, quant metadata), computed on `tensor`'s device, returned on the CPU."""
    if grouped:
        return _quantize_grouped(tensor, key, *grouped)
    from comfy_kitchen.tensor.convrot_w4a4 import TensorCoreConvRotW4A4Layout

    qdata, params = TensorCoreConvRotW4A4Layout.quantize(
        tensor.float(), convrot_groupsize=CONVROT_GROUPSIZE, quant_group_size=INT4_QUANT_GROUPSIZE,
    )
    tensors = {key + suffix: t.cpu() for suffix, t in TensorCoreConvRotW4A4Layout.state_dict_tensors(qdata, params).items()}
    entry = {"format": "convrot_w4a4", "convrot_groupsize": CONVROT_GROUPSIZE, "quant_group_size": INT4_QUANT_GROUPSIZE}
    return tensors, entry


def _weight_error(tensors: dict, key: str, grouped, original) -> float:
    """Relative error of what was encoded, decoded on the CPU."""
    base = key[: -len(".weight")] if key.endswith(".weight") else key
    w = original.float().cpu()
    if grouped:
        from comfy_kitchen.tensor.w4a8_int8 import dequantize_w4a8_int8_weight

        back = dequantize_w4a8_int8_weight(
            tensors[key], tensors[f"{base}.weight_s_rel"], tensors[f"{base}.weight_s_channel"],
            tensors.get(f"{base}.weight_codebook"), group_size=GROUP_SIZE, convrot_groupsize=CONVROT_GROUPSIZE,
            output_dtype=w.dtype,
        )
    else:
        from comfy_kitchen.tensor.convrot_w4a4 import dequantize_convrot_w4a4_weight

        scales = next(t for name, t in tensors.items() if name != key and name.endswith("scale"))
        back = dequantize_convrot_w4a4_weight(tensors[key], scales, CONVROT_GROUPSIZE, INT4_QUANT_GROUPSIZE)
    return float((back.float() - w).norm() / w.norm().clamp_min(1e-12))


class _Encoder:
    """Encodes layers on the GPU when asked, without trusting it blindly: the first GPU result is
    compared with the CPU's, and a layer the GPU can't do (e.g. out of memory) is done on the CPU."""

    def __init__(self, device: str, grouped):
        self.device, self.grouped = device, grouped
        self.checked = False
        self.cpu_layers = 0          # layers that had to be redone on the CPU
        self.note = ""

    def __call__(self, tensor, key: str):
        if self.device == "cpu":
            return _encode_primary(tensor, key, self.grouped)
        try:
            result = _encode_primary(tensor.to(self.device), key, self.grouped)
        except Exception as exc:  # noqa: BLE001 - redo this layer on the CPU
            self.cpu_layers += 1
            self.note = self.note or f"{key}: GPU failed ({exc}); done on the CPU"
            return _encode_primary(tensor, key, self.grouped)
        if self.checked:
            return result
        reference = _encode_primary(tensor, key, self.grouped)
        gpu_error = _weight_error(result[0], key, self.grouped, tensor)
        cpu_error = _weight_error(reference[0], key, self.grouped, tensor)
        if gpu_error > cpu_error * 1.25 + 0.01:
            self.note = (f"the GPU result was worse than the CPU's on {key} ({gpu_error:.3f} vs {cpu_error:.3f}); "
                         "used the CPU for the whole run")
            self.device = "cpu"
            return reference
        self.checked = True
        return result


def install_hint() -> str:
    return "pip install comfy-kitchen  # https://github.com/Comfy-Org/comfy-kitchen"


def stream_install(python_executable: str | None = None):
    """Run `pip install comfy-kitchen` via the given (or current) interpreter,
    yielding its stdout/stderr lines as they arrive - mirrors
    quant_gui.runner.stream_conversion's interface/sentinel style.

    The final yielded line is one of:
      "__INT4_INSTALL_OK__"        on success (return code 0)
      "__INT4_INSTALL_FAIL__:<c>"  on non-zero exit or launch failure
    """
    import subprocess
    import sys

    py = python_executable or sys.executable
    cmd = [py, "-m", "pip", "install", "-U", "comfy-kitchen"]
    yield f"$ {' '.join(cmd)}\n"

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    except OSError as exc:
        yield f"Could not launch pip: {exc}\n"
        yield "__INT4_INSTALL_FAIL__:127"
        return

    assert proc.stdout is not None
    for line in proc.stdout:
        yield line
    code = proc.wait()

    if code == 0:
        importlib.invalidate_caches()  # so is_available() sees the just-installed package
        yield "__INT4_INSTALL_OK__"
    else:
        yield f"__INT4_INSTALL_FAIL__:{code}"


@dataclass
class Int4ConvertStats:
    total: int = 0
    int4_count: int = 0
    int8_count: int = 0
    kept_count: int = 0
    skipped_shape_count: int = 0
    device: str = "cpu"
    gpu_note: str = ""
    int4_layer_names: list[str] = field(default_factory=list)


def _preset_lists(preset: str) -> tuple[list[str], list[str]]:
    if not preset or preset == "none":
        return [], []
    info = get_model_filters().get(preset, {})
    return list(info.get("exclude", []) or []), list(info.get("highprec", []) or [])


def _matches_any(name: str, keywords: list[str]) -> bool:
    return any(kw in name for kw in keywords)


def convert_int4_mixed(
    input_path: str,
    output_path: str,
    int4_layers_regex: str | None,
    preset: str = "none",
    exclude_regex: str | None = None,
    fallback_int8: bool = True,
    device: str = "cpu",
    progress_cb=None,
    control=None,
    checkpoint: Checkpoint | None = None,
    target: str = "int4",
) -> Int4ConvertStats:
    """`target` "int4" is described below. "w3a8"/"w4a8"/"w5a8" use the same loop: every
    eligible layer (or only those matching `int4_layers_regex`, if given) with a width divisible
    by 256 gets that grouped format; the stats' int4_count then counts those layers.

    Convert a safetensors model to a mixed INT4 ConvRot / INT8 tensorwise
    / BF16 file, streaming one tensor at a time (never holds the whole model
    in RAM at once).

    `int4_layers_regex` matches against the *source* tensor names (e.g.
    `attn.wq|mlp.gate`). Layers that match get real packed-signed-INT4
    ConvRot weights; everything else 2D/float gets INT8 tensorwise (unless
    `fallback_int8` is False, in which case it stays BF16); anything matched
    by `preset`'s exclusion list or `exclude_regex`, or that isn't a
    quantizable 2D float tensor, stays at its original precision (cast to
    BF16 if it was a wider float type).

    Pause/resume: `control` (a run_control.RunControl) lets the UI pause the
    loop between tensors or stop it entirely. `checkpoint` (a
    checkpoints.Checkpoint) records every finished tensor to disk so a
    stopped/failed/interrupted run can be continued later from exactly the
    next tensor - pass the same checkpoint back in and already-processed
    tensors are replayed from its shards instead of being recomputed.
    """
    if not is_available():
        raise Int4BackendError(
            f"comfy-kitchen isn't installed. Install it with:\n  {install_hint()}"
        )

    import torch
    from .sharded import open_checkpoint
    from safetensors.torch import load_file, save_file

    from comfy_kitchen.tensor import TensorWiseINT8Layout
    from comfy_kitchen.tensor.convrot_w4a4 import TensorCoreConvRotW4A4Layout

    grouped = GROUPED_FORMATS.get(target)
    if grouped is None and target != "int4":
        raise Int4BackendError(f"unknown target {target!r}")
    if grouped and grouped[0] in (3, 5) and kitchen_too_old():
        raise Int4BackendError(
            f"comfy-kitchen {kitchen_too_old()} is too old for {target.upper()}. Run update.bat, or:\n"
            "  pip install --upgrade comfy-kitchen"
        )

    exclude_kw, highprec_kw = _preset_lists(preset)
    int4_re = re.compile(int4_layers_regex) if int4_layers_regex else None
    exclude_re = re.compile(exclude_regex) if exclude_regex else None

    stats = Int4ConvertStats()
    stats.device = resolve_device(device)
    encoder = _Encoder(stats.device, grouped)
    out_tensors: dict[str, "torch.Tensor"] = {}
    quant_map: dict[str, dict] = {"layers": {}}

    # tensors are read into RAM; only the layer being encoded goes to the GPU
    with open_checkpoint(input_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        stats.total = len(keys)
        if checkpoint is not None:
            set_total(checkpoint, stats.total)

        # Resume: replay every tensor the checkpoint already finished,
        # straight from its shard files - no recomputation.
        start = checkpoint.next_index if checkpoint is not None else 0
        if start:
            for i in range(start):
                meta = checkpoint.tensor_meta(i)
                out_tensors.update(load_file(str(checkpoint.shard_path(i, ".safetensors"))))
                kind = meta.get("kind")
                base_key = meta.get("key", "")
                if kind == "int4":
                    stats.int4_count += 1
                    stats.int4_layer_names.append(base_key)
                    if meta.get("quant"):
                        quant_map["layers"][base_key] = meta["quant"]
                elif kind == "int8":
                    stats.int8_count += 1
                    if meta.get("quant"):
                        quant_map["layers"][base_key] = meta["quant"]
                else:
                    stats.kept_count += 1
                if meta.get("skipped_shape"):
                    stats.skipped_shape_count += 1

        for i, key in enumerate(keys):
            if i < start:
                continue

            tensor = f.get_tensor(key)
            if progress_cb:
                progress_cb(i + 1, stats.total, key)

            # Tensor-boundary cooperation point: a started tensor always
            # finishes, so checkpoint state stays consistent.
            if control is not None:
                control.wait_if_paused()
                control.raise_if_cancelled()

            base_key = key[: -len(".weight")] if key.endswith(".weight") else key

            excluded = _matches_any(key, exclude_kw) or _matches_any(key, highprec_kw)
            if exclude_re is not None and exclude_re.search(key):
                excluded = True

            is_quantizable_shape = (
                tensor.dim() == 2
                and min(tensor.shape) >= MIN_QUANTIZABLE_DIM
                and tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
            )
            wants_int4 = (
                not excluded
                and is_quantizable_shape
                and (int4_re.search(key) is not None if int4_re is not None else grouped is not None)
            )
            int4_shape_ok = (
                wants_int4
                and tensor.shape[1] % CONVROT_GROUPSIZE == 0
                and (grouped is not None or tensor.shape[1] % INT4_QUANT_GROUPSIZE == 0)
            )

            skipped_shape = wants_int4 and not int4_shape_ok
            if skipped_shape:
                stats.skipped_shape_count += 1

            key_tensors: dict[str, "torch.Tensor"] = {}
            quant_entry: dict | None = None
            kind = "kept"

            if int4_shape_ok:
                key_tensors, quant_entry = encoder(tensor, key)
                stats.int4_count += 1
                stats.int4_layer_names.append(base_key)
                kind = "int4"
            elif not excluded and is_quantizable_shape and fallback_int8:
                qdata, params = TensorWiseINT8Layout.quantize(tensor.float(), per_channel=True)
                for suffix, t in TensorWiseINT8Layout.state_dict_tensors(qdata, params).items():
                    key_tensors[key + suffix] = t.cpu()
                quant_entry = {"format": "int8_tensorwise"}
                stats.int8_count += 1
                kind = "int8"
            else:
                key_tensors[key] = tensor.to(torch.bfloat16) if tensor.dtype.is_floating_point else tensor.cpu()
                stats.kept_count += 1

            out_tensors.update(key_tensors)
            if quant_entry is not None:
                quant_map["layers"][base_key] = quant_entry

            if checkpoint is not None:
                # Shard first, manifest second: the manifest never references
                # a shard that isn't fully written.
                save_file(key_tensors, str(checkpoint.shard_path(i, ".safetensors")))
                record_tensor(
                    checkpoint, i, base_key, kind=kind,
                    quant=quant_entry, skipped_shape=skipped_shape,
                )

    stats.gpu_note = encoder.note
    if encoder.cpu_layers > 1:
        stats.gpu_note += f" ({encoder.cpu_layers} layers in all)"

    metadata = {"converted_by": f"quant-convert-gui ({'INT4 ConvRot' if target == 'int4' else target.upper()} via comfy_kitchen)"}
    if quant_map["layers"]:
        metadata["_quantization_metadata"] = json.dumps(quant_map)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    # Crash-atomic: write beside the target, then rename into place - a hard
    # kill mid-save leaves a stray .tmp file, never a truncated output.
    tmp_path = str(output_path) + ".tmp"
    save_file(out_tensors, tmp_path, metadata=metadata)
    os.replace(tmp_path, str(output_path))
    return stats


def stream_int4_conversion(
    input_path: str,
    output_path: str,
    int4_layers_regex: str | None,
    preset: str = "none",
    exclude_regex: str | None = None,
    fallback_int8: bool = True,
    device: str = "cpu",
    control=None,
    checkpoint: Checkpoint | None = None,
    target: str = "int4",
):
    """Generator wrapper around convert_int4_mixed for UIs: runs the (blocking)
    conversion in a background thread and yields text/progress events as it
    goes, mirroring quant_gui.runner.stream_conversion's interface.

    Yields ("progress", current, total, key) while running, then exactly one
    of ("ok", stats) / ("cancelled", message) / ("fail", error_message).
    "cancelled" means the user hit Stop & save - checkpoint shards for every
    finished tensor are on disk and the run can be resumed.
    """
    import queue
    import threading

    q: "queue.Queue" = queue.Queue()
    SENTINEL = object()

    def progress_cb(current, total, key):
        q.put(("progress", current, total, key))

    def worker():
        try:
            stats = convert_int4_mixed(
                input_path, output_path, int4_layers_regex,
                preset=preset, exclude_regex=exclude_regex, fallback_int8=fallback_int8,
                device=device, progress_cb=progress_cb, control=control, checkpoint=checkpoint,
                target=target,
            )
            q.put(("ok", stats))
        except RunCancelled:
            q.put(("cancelled", "Stopped by user - progress saved to the checkpoint."))
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI, not swallowed
            q.put(("fail", str(exc)))
        finally:
            q.put(SENTINEL)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while True:
        item = q.get()
        if item is SENTINEL:
            break
        yield item
