"""Quantization formats and Google's tensor layout (the ``gemma`` quantizer of transformers, ``QuantizedLinear``).

A format is ``w<b>a8`` (``b``-bit weights, static int8 input and output activations) or ``w<b>`` (``b``-bit weights,
floating-point activations), ``b`` in {2, 4, 8}. What it quantizes in a Gemma 4-architecture vision encoder:

* the 7 linear layers of every encoder layer (q, k, v, o, gate, up, down): weights ``b``-bit, one symmetric scale per
  output channel; with ``a8``, the input and the output of each linear on the int8 grid with one static scale per
  tensor. This is Google's W8A8 vision tower for ``w8a8`` (``google/gemma-4-E2B-it-qat-mobile-transformers``);
* a student's output head (``hidden -> 768``, students narrower than the teacher): 8-bit weights (the first / last
  layer at 8 bits, the standard choice below 8 bits), int8 input with ``a8``, floating-point output (it feeds the
  floating-point ``embed_vision``, as Google's tower output does);
* nothing else: the patch embedder, the norms, the attention softmax and its two matrix products stay in floating
  point, as in Google's tower (no attention scales in its checkpoint).

With ``a8`` the int8 grid replaces Gemma 4's float clip of each linear (``use_clipped_linears: false``, as in Google's
checkpoint); a weight-only format keeps the clip (its bounds are exported, bf16), so it differs from the floating-point
model by its weights alone.

Storage, exactly as transformers' ``QuantizedLinear(num_bits=b)`` loads it: ``weight`` int8 ``[out, in]`` (8 bits) or
uint8 ``[out, ceil(in * b / 8)]`` with ``8 / b`` values per byte, the first in the lowest bits, each stored as
``value - min`` (int4 in [-8, 7] as 0..15, int2 in [-2, 1] as 0..3); ``weight_scale`` fp32 ``[out, 1]``;
``input_activation_scale`` / ``output_activation_scale`` fp32 scalars, 0 meaning "not quantized" (``apply_srq`` is
then the identity). Every other tensor in bf16, as in Google's checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

FORMATS = ("w8a8", "w4a8", "w2a8", "w8", "w4", "w2")
ACT_BITS = 8  # Google's executor quantizes activations to int8 (apply_srq's default)
HEAD_BITS = 8
CLIP_BUFFERS = ("input_min", "input_max", "output_min", "output_max")  # Gemma4ClippableLinear's float clip


@dataclass(frozen=True)
class QuantFormat:
    name: str
    weight_bits: int
    act_bits: int | None  # 8: static int8 inputs and outputs of the quantized linears; None: weight-only
    head_bits: int = HEAD_BITS

    @property
    def quantizes_activations(self) -> bool:
        return self.act_bits is not None


def get_format(name: str) -> QuantFormat:
    if name not in FORMATS:
        raise ValueError(f"unknown quantization format {name!r}: one of {FORMATS}")
    bits = int(name[1])
    return QuantFormat(name, bits, ACT_BITS if name.endswith("a8") else None)


def int_range(bits: int) -> tuple[int, int]:
    """The signed ``bits``-bit integers Google stores: [-2^(b-1), 2^(b-1) - 1] (int4 [-8, 7], int2 [-2, 1])."""
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4 or 8, got {bits}")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def pack_weight(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Integer weights ``[out, in]`` -> Google's storage (int8, or uint8 with 2 / 4 values per byte).

    The inverse of transformers' ``_unpack_int4`` / ``_unpack_int2`` (tested): value ``k`` of a byte holds input column
    ``j * per_byte + k`` in bits ``[k * b, (k + 1) * b)``, stored as ``value - min``; a last partial byte is padded with
    ``min`` (dropped by the unpacking's ``original_width``)."""
    lo, hi = int_range(bits)
    if q.ndim != 2:
        raise ValueError(f"expected [out, in] integer weights, got shape {tuple(q.shape)}")
    if q.is_floating_point() and not torch.equal(q, q.round()):
        raise ValueError("weights are not integers")
    qi = q.to(torch.int16)
    if int(qi.min()) < lo or int(qi.max()) > hi:
        raise ValueError(f"{bits}-bit weights must lie in [{lo}, {hi}], got [{int(qi.min())}, {int(qi.max())}]")
    if bits == 8:
        return qi.to(torch.int8).contiguous()
    per = 8 // bits
    u = (qi - lo).to(torch.uint8)
    pad = (-u.shape[1]) % per
    if pad:
        u = torch.nn.functional.pad(u, (0, pad))
    u = u.view(u.shape[0], -1, per).to(torch.int32)
    packed = torch.zeros(u.shape[:2], dtype=torch.int32)
    for k in range(per):
        packed |= u[..., k] << (bits * k)
    return packed.to(torch.uint8).contiguous()


def unpack_weight(stored: torch.Tensor, bits: int, in_features: int) -> torch.Tensor:
    """Google's storage -> int8 ``[out, in]``, with transformers' own unpacking (the executor's)."""
    from transformers.integrations.gemma_quant import _unpack_int2, _unpack_int4

    if bits == 8:
        if stored.dtype != torch.int8:
            raise ValueError(f"8-bit weights are stored as int8, got {stored.dtype}")
        return stored
    if stored.dtype != torch.uint8:
        raise ValueError(f"{bits}-bit weights are stored as packed uint8, got {stored.dtype}")
    return (_unpack_int4 if bits == 4 else _unpack_int2)(stored, in_features)


def linear_bytes(in_features: int, out_features: int, bits: int) -> int:
    """Bytes of one quantized linear in Google's layout: packed weights, fp32 per-channel scales, two fp32 scalars."""
    return out_features * ((in_features * bits + 7) // 8) + 4 * out_features + 8


def clipped_linears(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """The ``Gemma4ClippableLinear`` modules of a Gemma 4 vision model (shared modules once)."""
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == "Gemma4ClippableLinear"]


def quant_targets(model: nn.Module, fmt: QuantFormat) -> list[tuple[str, nn.Module, int, bool, bool]]:
    """What ``fmt`` quantizes in ``model``: ``(name, module holding the linear, weight bits, input quantized, output
    quantized)``. The holder is a ``Gemma4ClippableLinear`` (its ``.linear``) or the model itself (its ``.head``)."""
    lins = clipped_linears(model)
    if not lins:
        raise ValueError(f"{type(model).__name__} has no Gemma4ClippableLinear: quantization formats are defined for "
                         "Gemma 4-architecture vision encoders")
    a = fmt.quantizes_activations
    out = [(f"{n}.linear", w, fmt.weight_bits, a, a) for n, w in lins]
    if isinstance(getattr(model, "head", None), nn.Linear):
        out.append(("head", model, fmt.head_bits, a, False))
    return out


def weight_bytes(model: nn.Module, fmt: QuantFormat | str) -> int | None:
    """Exact bytes of ``model``'s weights deployed in ``fmt`` (``None`` for a model without Gemma 4 clipped linears):
    :func:`linear_bytes` per quantized linear, every other parameter in bf16, and for a weight-only format the clip bounds
    it keeps (bf16); shared tensors once. Equal to the bytes of a quantized export (tested)."""
    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    try:
        targets = quant_targets(model, fmt)
    except ValueError:
        return None
    total, seen = 0, set()
    for _, holder, bits, _, _ in targets:
        lin = holder.head if holder is model else holder.linear
        if id(lin) in seen:
            continue
        seen.add(id(lin))
        total += linear_bytes(lin.in_features, lin.out_features, bits)
    quantized = {id(p) for _, holder, *_ in targets for p in (holder.head if holder is model else holder.linear).parameters()}
    total += sum(p.numel() * 2 for p in model.parameters() if id(p) not in quantized and p.is_floating_point())
    if not fmt.quantizes_activations:  # a weight-only format keeps the float clip: its 4 bounds per linear, in bf16
        total += sum(2 * w._buffers[b].numel() for _, w in clipped_linears(model) if getattr(w, "use_clipped_linears", False)
                     for b in CLIP_BUFFERS if w._buffers.get(b) is not None)
    return total


def logical_parameters(model: nn.Module) -> int:
    """The number of weights of ``model``'s architecture, quantized or not: a quantized linear counts ``in x out``
    (not its packed storage, nor its scales or quantizers); shared tensors once."""
    quantized = [m for m in model.modules() if type(m).__name__ in ("QuantizedLinear", "FakeQuantLinear")]
    inside = {id(p) for m in quantized for p in m.parameters()}
    return sum(m.in_features * m.out_features for m in {id(m): m for m in quantized}.values()) + \
        sum(p.numel() for p in model.parameters() if id(p) not in inside)
