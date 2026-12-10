"""Google's executor: transformers' ``QuantizedLinear`` (its ``gemma`` quantizer), for Google's checkpoints and ours.

Every quantized vision encoder is evaluated with the code transformers uses to run Google's on-device Gemma 4
(``transformers/integrations/gemma_quant.py``): ``apply_srq(x, input_activation_scale)`` ->
``F.linear(x, int_weight * weight_scale)`` -> ``apply_srq(out, output_activation_scale)``, in exact fp32
(``onboard_vlm/quant/exact.py``). Students quantized with Brevitas are exported to the same tensors
(``onboard_vlm/quant/brevitas_quant.py``) and loaded here (:func:`to_executor`); Google's own W8A8 vision tower is
loaded from its checkpoint (:func:`load_google_vision_tower`).
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from torch import nn

from onboard_vlm.quant.exact import run_in_exact_fp32
from onboard_vlm.quant.formats import CLIP_BUFFERS, QuantFormat, get_format, quant_targets
from onboard_vlm.utils.logging import get_logger

log = get_logger(__name__)

# Google's mobile (W8A8 vision) checkpoint of each instruction-tuned Gemma 4, pinned (commits of 2026-07-20 / -21).
QAT_MOBILE: dict[str, tuple[str, str]] = {
    "google/gemma-4-E2B-it": ("google/gemma-4-E2B-it-qat-mobile-transformers", "dd693ff40353f057ca5f07e945ad867f4afbf2ec"),
    "google/gemma-4-E4B-it": ("google/gemma-4-E4B-it-qat-mobile-transformers", "8e3ac78f1a4a97c19f5f194ab362a2206f71d961"),
}


def _drop_clip(wrapper: nn.Module) -> None:
    """A quantized ``Gemma4ClippableLinear`` clamps with its int8 grid; its float clip (and its buffers) are not part of
    the deployed model, as in Google's checkpoint (``use_clipped_linears: false``, no clip tensors)."""
    wrapper.use_clipped_linears = False
    for b in CLIP_BUFFERS:
        if b in wrapper._buffers:
            delattr(wrapper, b)


def to_executor(model: nn.Module, fmt: QuantFormat | str) -> list[str]:
    """Replace the linears ``fmt`` quantizes in ``model`` (:func:`~onboard_vlm.quant.formats.quant_targets`) by
    transformers' ``QuantizedLinear`` (uninitialised: load the export with ``load_state_dict``), in place; returns
    their names. The state-dict names stay those of the floating-point model (``...q_proj.linear.weight``) plus
    ``weight_scale`` / ``input_activation_scale`` / ``output_activation_scale``."""
    from transformers.integrations.gemma_quant import QuantizedLinear

    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    done: dict[int, nn.Module] = {}
    names = []
    for name, holder, bits, _, _ in quant_targets(model, fmt):
        attr = "head" if holder is model else "linear"
        lin = getattr(holder, attr)
        if id(lin) not in done:
            if lin.bias is not None:
                raise ValueError(f"{name}: quantized linears have no bias")
            q = QuantizedLinear(lin.in_features, lin.out_features, bias=False, num_bits=bits).to(lin.weight.device)
            q.requires_grad_(False)
            done[id(lin)] = q
        setattr(holder, attr, done[id(lin)])
        if holder is not model and fmt.quantizes_activations:  # weight-only: the float clip stays (its bounds are exported)
            _drop_clip(holder)
        names.append(name)
    return names


def check_executor(model: nn.Module) -> int:
    """Every ``QuantizedLinear`` of ``model`` has finite positive weight scales and finite non-negative activation
    scales (0 = that side is not quantized); returns their number."""
    bad, n = [], 0
    for name, m in model.named_modules():
        if type(m).__name__ != "QuantizedLinear":
            continue
        n += 1
        ok = bool(torch.isfinite(m.weight_scale).all() and (m.weight_scale > 0).all())
        ok &= all(bool(torch.isfinite(t) and t >= 0) for t in (m.input_activation_scale, m.output_activation_scale))
        if not ok:
            bad.append(name)
    if bad:
        raise ValueError(f"{len(bad)} quantized linear(s) with invalid scales, e.g. {bad[:3]}")
    return n


def executor_tensors(model: nn.Module, float_dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """The state of an executor model as exported: ``QuantizedLinear`` tensors as they are (integers, fp32 scales),
    every other floating-point tensor in ``float_dtype`` (exact for a model loaded from an export)."""
    qnames = tuple(f"{n}." for n, m in model.named_modules() if type(m).__name__ == "QuantizedLinear")
    return {k: v.detach().cpu().clone() if k.startswith(qnames) or not v.is_floating_point() else v.detach().to("cpu", float_dtype).clone()
            for k, v in model.state_dict().items()}


def load_google_vision_tower(vision_tower: nn.Module, model_id: str, path: str | None = None) -> dict[str, Any]:
    """Make ``vision_tower`` (a ``Gemma4VisionModel``) Google's W8A8 vision tower, in place, as transformers loads it.

    Every tensor of the tower comes from Google's mobile checkpoint of ``model_id`` (:data:`QAT_MOBILE`, pinned): the
    7 x 16 linears become transformers' ``QuantizedLinear(num_bits=8)`` with Google's int8 weights and scales, and
    the floating-point rest (patch embedder, position table, norms) is Google's bf16 (its q / k norms are rebalanced:
    the product is the bf16 release's). Strict: every tensor of the tower is loaded, none is left over. ``path``: a
    local ``model.safetensors`` in Google's format (tests); default: downloaded from the Hub (2.5 GB, once). The tower
    is then run in exact fp32 by its owner (:func:`onboard_vlm.quant.exact.run_in_exact_fp32`). Returns provenance."""
    from safetensors import safe_open

    if path is None:
        if model_id not in QAT_MOBILE:
            raise ValueError(f"Google publishes a W8A8 vision tower for {sorted(QAT_MOBILE)} (the -it mobile checkpoints), not {model_id!r}")
        from huggingface_hub import hf_hub_download

        repo, rev = QAT_MOBILE[model_id]
        path = hf_hub_download(repo, "model.safetensors", revision=rev)
        source = f"{repo}@{rev}"
    else:
        source = path
    prefix = "model.vision_tower."
    with safe_open(path, framework="pt") as f:
        src = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    if not src:
        raise ValueError(f"no {prefix}* tensors in {path}")
    n = len(to_executor(vision_tower, get_format("w8a8")))
    ints = [k for k, v in src.items() if k.endswith(".linear.weight") and v.dtype == torch.int8]
    if len(ints) != n:
        raise ValueError(f"{path}: {len(ints)} int8 linears for the tower's {n} clipped linears")
    want = vision_tower.state_dict()
    missing, unexpected = sorted(set(want) - set(src)), sorted(set(src) - set(want))
    shapes = sorted(k for k in set(want) & set(src) if tuple(want[k].shape) != tuple(src[k].shape))
    if missing or unexpected or shapes:
        raise ValueError(f"{path} is not this vision tower in Google's format: missing {missing[:5]}, unexpected {unexpected[:5]}, "
                         f"shapes differ for {shapes[:5]}")
    vision_tower.load_state_dict(src, strict=True)
    check_executor(vision_tower)
    log.info("     vision tower: Google's W8A8 (%d int8 linears, static int8 activations, transformers' QuantizedLinear) from %s", n, source)
    return {"source": source, "int8_linears": n}


def restore_mismatched(model: nn.Module, mismatched: Any, get_tensor: Any) -> list[str]:
    """Put the checkpoint's tensors into the parameters transformers re-initialised for a shape mismatch.

    Only ``QuantizedEmbedding.embedding_scale``: transformers creates it ``[num_embeddings, 1]`` (one scale per row)
    but dequantizes block-wise with any ``[num_embeddings, blocks]`` (``embedding_dim // blocks`` per block); Google's
    E2B / E4B store ``embed_tokens_per_layer``'s as ``[vocab, layers]`` (a scale per token and layer), so loading
    fails on the placeholder's shape alone (transformers 5.23 - 5.27). Any other mismatch is an error.
    ``mismatched``: ``loading_info["mismatched_keys"]`` (``(key, checkpoint shape, model shape)``)."""
    fixed = []
    for key, ckpt_shape, _ in sorted(mismatched):
        if not key.endswith(".embedding_scale"):
            raise ValueError(f"{key}: checkpoint {tuple(ckpt_shape)} does not fit the model, and is not a quantized embedding's scale")
        mod_name, attr = key.rsplit(".", 1)
        mod = model.get_submodule(mod_name)
        old = getattr(mod, attr)
        t = get_tensor(key)
        if tuple(t.shape) != tuple(ckpt_shape) or t.shape[0] != old.shape[0] or getattr(mod, "embedding_dim", t.shape[1]) % t.shape[1]:
            raise ValueError(f"{key}: checkpoint {tuple(t.shape)} is not a block-wise scale of {type(mod).__name__} {tuple(old.shape)}")
        setattr(mod, attr, nn.Parameter(t.to(device=old.device, dtype=old.dtype), requires_grad=False))
        fixed.append(key)
    return fixed


def load_google_mobile_vlm(model_id: str, path: str | None = None, model_class: Any = None, **kwargs: Any) -> nn.Module:
    """Google's whole on-device model of ``model_id`` (its ``-qat-mobile-transformers`` checkpoint, :data:`QAT_MOBILE`):
    W8A8 vision tower, its own ``embed_vision`` and its quantized language model, loaded by transformers' own ``gemma``
    quantizer (``QuantizedLinear`` / ``QuantizedEmbedding``). ``path``: a local snapshot of that checkpoint (default:
    the pinned revision from the Hub). ``kwargs`` go to ``from_pretrained`` (dtype, device_map, ...).

    transformers loads every tensor but one as stored: the per-layer embedding's block-wise scale, which it re-creates
    with a placeholder shape; :func:`restore_mismatched` puts Google's tensor back (anything else unexpected: error)."""
    from safetensors import safe_open

    if model_id not in QAT_MOBILE:
        raise ValueError(f"Google publishes on-device checkpoints for {sorted(QAT_MOBILE)}, not {model_id!r}")
    repo, rev = QAT_MOBILE[model_id]
    if path is None:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, revision=rev)
    if model_class is None:
        from transformers import Gemma4ForConditionalGeneration as model_class
    kwargs.pop("ignore_mismatched_sizes", None)
    model, info = model_class.from_pretrained(path, ignore_mismatched_sizes=True, output_loading_info=True, **kwargs)
    if info.get("missing_keys") or info.get("unexpected_keys"):
        raise ValueError(f"{repo}: missing {sorted(info.get('missing_keys') or [])[:5]}, unexpected {sorted(info.get('unexpected_keys') or [])[:5]}")
    index = os.path.join(path, "model.safetensors.index.json")
    files = json.load(open(index))["weight_map"] if os.path.isfile(index) else {}

    def get_tensor(key: str) -> torch.Tensor:
        with safe_open(os.path.join(path, files.get(key, "model.safetensors")), framework="pt") as f:
            return f.get_tensor(key)

    fixed = restore_mismatched(model, info.get("mismatched_keys") or [], get_tensor)
    n = sum(type(m).__name__ == "QuantizedLinear" for m in model.modules())
    if not n:
        raise ValueError(f"transformers loaded {repo} without its quantized layers")
    # the vision tower as every quantized tower here: exact fp32 (the rest runs as transformers runs it)
    run_in_exact_fp32(model.model.vision_tower, next(model.model.embed_vision.parameters()).dtype)
    log.info("     Google's on-device model %s@%s: %d quantized linears (%d in the vision tower)%s", repo, rev[:7], n,
             sum(type(m).__name__ == "QuantizedLinear" for m in model.model.vision_tower.modules()),
             f"; restored the checkpoint's {', '.join(fixed)}" if fixed else "")
    return model.eval()
