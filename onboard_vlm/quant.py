"""W8A8: Google's int8 quantization of the Gemma 4 vision encoder, for the teacher and for students.

How Google quantizes Gemma 4 E2B / E4B (read off the checkpoints, docs/quantization.md):

* the Q4_0 (GGUF, unquantized-QAT) and w4a16 releases quantize the language model only: their vision tower is the
  bf16 one (the w4a16 ``ignore`` list holds every vision module, the GGUF mmproj is BF16);
* the *mobile* release (``google/gemma-4-E{2,4}B-it-qat-mobile-transformers``, the on-device model) quantizes the
  vision tower to **W8A8**: each of the 7 linear layers of every encoder layer (q, k, v, o, gate, up, down) has int8
  weights with one symmetric scale per output channel (``weight_scale``) and *static* symmetric int8 input and
  output activations with one scale per tensor (``input_activation_scale``, ``output_activation_scale``). The patch
  embedder, norms, attention softmax and ``embed_vision`` stay in floating point. The activation scales are Gemma 4's
  own clip bounds: the bf16 checkpoint's ``Gemma4ClippableLinear`` ranges are ``[-128 s, 127 s]`` (``s * 127 / max`` =
  0.997-1.002 over all 224 ranges, ``|min| / max`` ~ 128 / 127: the clipped linears *are* the int8 ranges); the int8 weights are ``round(bf16 weight / weight_scale)`` of the bf16 release, with scales
  learned in QAT (1.5-2x the per-channel max / 127).

Here:

* the **quantized teacher** is Google's W8A8 vision tower itself, tensor for tensor (:func:`load_google_w8a8`),
  followed by the bf16 checkpoint's ``embed_vision``, so its targets live in the input space of the bf16 language
  model every student is evaluated in (the mobile ``embed_vision`` was retrained for its 2 / 4-bit language model);
* a **quantized student** uses Google's format (:func:`quantize_linears`): the same 7 linears per layer in W8A8,
  weights per output channel with scale = max |w| / 127 (the ``memoryless_minmax`` observer of Google's
  compressed-tensors release, recomputed from the current weights at every step), activations with the static
  scales of its own (inherited) clip bounds, ``s = max(|min| / 128, max / 127)`` (Google's scales up to the bf16
  rounding of the stored bounds). QAT trains it with the straight-through estimator; PTQ applies
  it to a trained floating-point student.

:class:`W8A8Linear` computes in the integer domain: ``q_x = clamp(round(x / s_x))``, ``q_w = clamp(round(w / s_w))``,
``acc = q_x @ q_w^T`` (integers <= 128 in magnitude are exact in fp32 / TF32, products and partial sums stay exact
below 2^24, as in an int32 accumulator), ``y = acc * s_x * s_w``, ``out = clamp(round(y / s_y)) * s_y``. Autocast is
off inside, so the result does not depend on the surrounding precision; the output is cast back to the input dtype.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from onboard_vlm.utils.logging import get_logger

log = get_logger(__name__)

QMIN, QMAX = -128, 127
# Google's mobile (W8A8 vision) checkpoint of each instruction-tuned Gemma 4, pinned (commits of 2026-07-20 / -21).
QAT_MOBILE: dict[str, tuple[str, str]] = {
    "google/gemma-4-E2B-it": ("google/gemma-4-E2B-it-qat-mobile-transformers", "dd693ff40353f057ca5f07e945ad867f4afbf2ec"),
    "google/gemma-4-E4B-it": ("google/gemma-4-E4B-it-qat-mobile-transformers", "8e3ac78f1a4a97c19f5f194ab362a2206f71d961"),
}
QUANT_MODES = ("none", "w8a8")


class RoundSTE(torch.autograd.Function):
    """``round`` forward, identity backward (straight-through estimator, Bengio et al. 2013)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return torch.round(x)

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return g


def to_int8_grid(x: torch.Tensor, scale: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    """``clamp(round(x / scale), -128, 127)`` as a float tensor of integers; gradients pass straight through inside the
    range and are zero outside it (the clamp). ``clamp=False`` when ``|x| / scale <= 127`` by construction (min-max
    weight scales): the largest weight of a channel can divide to 127.00001, and a clamp would zero its gradient."""
    return RoundSTE.apply(torch.clamp(x / scale, QMIN, QMAX) if clamp else x / scale)


class W8A8Linear(nn.Module):
    """A bias-free linear layer with int8 weights (per output channel) and static int8 input / output activations.

    Args:
        in_features / out_features: sizes.
        weight_scale: ``minmax`` (``max |w| / 127`` per output channel, from the current weights: QAT and PTQ
            students) or ``fixed`` (a stored ``weight_scale`` buffer: Google's teacher).

    ``weight`` is the float (fp32) weight; the int8 values are ``round(weight / scale)``. ``input_scale`` and
    ``output_scale`` are fp32 scalars. Casting the module (``.to(torch.bfloat16)``, ``.half()``) moves it but keeps
    every tensor in fp32: the scales and the weights on the int8 grid must not be rounded to 8 mantissa bits.
    """

    def __init__(self, in_features: int, out_features: int, weight_scale: str = "minmax"):
        super().__init__()
        if weight_scale not in ("minmax", "fixed"):
            raise ValueError(f"weight_scale must be minmax or fixed, got {weight_scale!r}")
        self.in_features, self.out_features, self.scale_mode = in_features, out_features, weight_scale
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(float("nan")))
        self.register_buffer("output_scale", torch.tensor(float("nan")))
        if weight_scale == "fixed":
            self.register_buffer("weight_scale", torch.full((out_features, 1), float("nan")))

    def current_weight_scale(self) -> torch.Tensor:
        """``[out, 1]`` fp32 scales (detached in ``minmax``: the scale follows the weights, the gradient does not)."""
        if self.scale_mode == "fixed":
            return self.weight_scale
        return (self.weight.detach().abs().amax(dim=1, keepdim=True) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)

    def weight_grid(self) -> torch.Tensor:
        """The weights as integers in [-127, 127] (min-max) or [-128, 127] (fixed), float tensor, straight-through."""
        return to_int8_grid(self.weight.float(), self.current_weight_scale(), clamp=self.scale_mode == "fixed")

    def int_weight(self) -> torch.Tensor:
        """The int8 weights (``torch.int8 [out, in]``)."""
        with torch.no_grad():
            return self.weight_grid().to(torch.int8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            s_x, s_w, s_y = self.input_scale, self.current_weight_scale(), self.output_scale
            q_x = to_int8_grid(x.float(), s_x)
            q_w = self.weight_grid()
            y = F.linear(q_x, q_w) * (s_x * s_w.reshape(-1))
            return (to_int8_grid(y, s_y) * s_y).to(dtype)

    def _apply(self, fn: Any, recurse: bool = True) -> "W8A8Linear":
        probe = fn(torch.zeros((), dtype=torch.float32, device=self.weight.device))
        if isinstance(probe, torch.Tensor) and probe.dtype != torch.float32:  # a dtype cast: move, keep fp32
            device = probe.device
            return super()._apply(lambda t: t.to(device), recurse)
        return super()._apply(fn, recurse)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, weights int8 ({self.scale_mode} per channel), activations int8 (static)"


def activation_scale(lo: float, hi: float) -> float:
    """The symmetric int8 scale whose range ``[-128 s, 127 s]`` covers ``[lo, hi]``: ``max(|lo| / 128, |hi| / 127)``.
    For Gemma 4's clip ranges (``[-128 s, 127 s]`` themselves) this is Google's ``s`` (inf when a bound is)."""
    return max(abs(lo) / -QMIN, abs(hi) / QMAX)


def _scale(wrapper: nn.Module, side: str) -> float:
    """The activation scale of a clipped linear's input or output range (inf when unset or unclipped)."""
    if not getattr(wrapper, "use_clipped_linears", False) or not hasattr(wrapper, f"{side}_max"):
        return math.inf
    return activation_scale(float(getattr(wrapper, f"{side}_min")), float(getattr(wrapper, f"{side}_max")))


def clipped_linears(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """The ``Gemma4ClippableLinear`` modules of a Gemma 4 vision model (shared modules once)."""
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == "Gemma4ClippableLinear"]


def quantize_linears(model: nn.Module, weight_scale: str = "minmax", require_ranges: bool = True) -> int:
    """Replace the ``.linear`` of every ``Gemma4ClippableLinear`` of ``model`` by a :class:`W8A8Linear`, in place.

    Activation scales come from the wrapper's clip bounds (:func:`activation_scale`, Google's rule); the wrapper's own
    clamp is then switched off (the int8 range is the clamp, as in Google's ``use_clipped_linears: False``).
    ``require_ranges=False`` leaves NaN scales where a layer has no finite range, to be filled by ``load_state_dict``
    (re-loading an export); otherwise such a layer is an error. State-dict names are unchanged (``...linear.weight``)
    plus ``...linear.input_scale`` / ``output_scale`` (and ``weight_scale`` when ``fixed``). Returns the number of layers.
    """
    layers = clipped_linears(model)
    if not layers:
        raise ValueError(f"{type(model).__name__} has no Gemma4ClippableLinear to quantize")
    unset = []
    for name, w in layers:
        if isinstance(w.linear, W8A8Linear):
            raise ValueError(f"{name} is already quantized")
        lin = w.linear
        if lin.bias is not None:
            raise ValueError(f"{name}: a W8A8 linear has no bias")
        q = W8A8Linear(lin.in_features, lin.out_features, weight_scale).to(lin.weight.device)
        with torch.no_grad():
            q.weight.copy_(lin.weight.float())
            for side in ("input", "output"):
                sc = _scale(w, side)
                if math.isfinite(sc) and sc > 0:
                    getattr(q, f"{side}_scale").fill_(sc)
                else:
                    unset.append(f"{name}.{side}")
        q.weight.requires_grad_(lin.weight.requires_grad)
        w.linear = q
        w.use_clipped_linears = False
    if unset and require_ranges:
        raise ValueError(f"W8A8 needs a finite activation range for every linear (Gemma 4's clip bounds, inherited with init=teacher); "
                         f"none for {len(unset)} of {2 * len(layers)}, e.g. {unset[:3]}")
    return len(layers)


def is_quantized(model: nn.Module) -> bool:
    return any(isinstance(m, W8A8Linear) for m in model.modules())


def check_scales(model: nn.Module) -> None:
    """Every W8A8 scale is set (finite, positive): after building with ``require_ranges=False`` and loading."""
    bad = [n for n, m in model.named_modules() if isinstance(m, W8A8Linear)
           for t in (m.input_scale, m.output_scale, *( [m.weight_scale] if m.scale_mode == "fixed" else []))
           if not bool(torch.isfinite(t).all() and (t > 0).all())]
    if bad:
        raise ValueError(f"{len(bad)} W8A8 layer(s) have unset scales, e.g. {bad[:3]}")


def deploy_tensors(model: nn.Module, float_dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """The tensors of ``model`` as deployed: W8A8 linears as Google stores them (``weight`` int8 ``[out, in]``,
    ``weight_scale`` fp32 ``[out, 1]``, ``input_activation_scale`` / ``output_activation_scale`` fp32 scalars), every
    other parameter in ``float_dtype``. Non-persistent and clip-range buffers are not deployed (the clamp is the int8
    range). Shared tensors appear once. Exact byte counts: ``sum(t.numel() * t.element_size())``."""
    out: dict[str, torch.Tensor] = {}
    quant = {n: m for n, m in model.named_modules() if isinstance(m, W8A8Linear)}
    for n, m in quant.items():
        out[f"{n}.weight"] = m.int_weight().cpu()
        out[f"{n}.weight_scale"] = m.current_weight_scale().detach().float().cpu().clone()
        out[f"{n}.input_activation_scale"] = m.input_scale.detach().float().cpu().clone()
        out[f"{n}.output_activation_scale"] = m.output_scale.detach().float().cpu().clone()
    for n, p in model.named_parameters():  # remove_duplicate: shared weights once
        if n.rsplit(".", 1)[0] not in quant:
            out[n] = p.detach().to("cpu", float_dtype).clone()
    return out


def w8a8_weight_bytes(model: nn.Module) -> int | None:
    """Bytes of ``model``'s weights in Google's W8A8 format, quantized or not (``None`` without Gemma 4 clipped linears):
    per linear ``out x in`` int8 + ``out`` fp32 weight scales + two fp32 activation scales; every other parameter in
    bf16. Equal to the bytes of :func:`deploy_tensors` of the quantized model (tested). Shared tensors count once."""
    lins = clipped_linears(model)
    if not lins:
        return None
    in_linears = {id(w.linear.weight) for _, w in lins}
    return (sum(w.linear.out_features * (w.linear.in_features + 4) + 8 for _, w in lins)
            + sum(p.numel() * 2 for p in model.parameters() if id(p) not in in_linears))


def load_google_w8a8(vision_tower: nn.Module, model_id: str, path: str | None = None) -> dict[str, Any]:
    """Make ``vision_tower`` (a bf16 / fp32 ``Gemma4VisionModel``) Google's W8A8 vision tower, in place.

    Every tensor of the tower comes from Google's mobile checkpoint of ``model_id`` (:data:`QAT_MOBILE`, pinned): the
    int8 weights and their scales, the activation scales, and the floating-point rest (patch embedder, position table,
    norms: Google's q / k norms are rebalanced, the product is the bf16 one's). ``path``: a local ``model.safetensors``
    in Google's format (tests); default: downloaded from the Hub into the Hugging Face cache (2.5 GB, once).
    Checks that the int8 weights are recovered exactly and that every scale is set. Returns provenance.
    """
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
    n = quantize_linears(vision_tower, weight_scale="fixed", require_ranges=False)
    new: dict[str, torch.Tensor] = {}
    ints: dict[str, torch.Tensor] = {}
    for k, v in src.items():
        if k.endswith(".linear.weight") and v.dtype == torch.int8:
            new[k] = v.float() * src[k[: -len("weight")] + "weight_scale"].float()
            ints[k] = v
        elif k.endswith(".linear.input_activation_scale"):
            new[k[: -len("input_activation_scale")] + "input_scale"] = v.float()
        elif k.endswith(".linear.output_activation_scale"):
            new[k[: -len("output_activation_scale")] + "output_scale"] = v.float()
        else:  # weight_scale, and the floating-point tensors
            new[k] = v
    if len(ints) != n:
        raise ValueError(f"{path}: {len(ints)} int8 linears for the tower's {n} clipped linears")
    res = vision_tower.load_state_dict(new, strict=False)
    missing = [k for k in res.missing_keys if not k.endswith(("input_min", "input_max", "output_min", "output_max"))]
    if missing or res.unexpected_keys:
        raise ValueError(f"Google W8A8 tower does not match: missing {missing[:5]}, unexpected {res.unexpected_keys[:5]}")
    check_scales(vision_tower)
    mods = dict(vision_tower.named_modules())
    for k, v in ints.items():
        if not torch.equal(mods[k[: -len(".weight")]].int_weight().cpu(), v):
            raise ValueError(f"{k}: the int8 weights are not recovered exactly")
    log.info("     vision tower: Google's W8A8 (%d int8 linears, static int8 activations) from %s", n, source)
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
    import json
    import os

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
    log.info("     Google's on-device model %s@%s: %d quantized linears (%d in the vision tower)%s", repo, rev[:7], n,
             sum(type(m).__name__ == "QuantizedLinear" for m in model.model.vision_tower.modules()),
             f"; restored the checkpoint's {', '.join(fixed)}" if fixed else "")
    return model.eval()
