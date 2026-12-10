"""Exact fp32 execution of quantized vision encoders: the reference every quantized model is evaluated with.

A quantized layer's arithmetic is only reproduced if it runs in IEEE fp32: in bf16 (8-bit mantissa) ``x / scale``
already moves values across rounding boundaries, and TF32 (10-bit mantissa) matrix products perturb the int8
accumulations the hardware computes exactly. :func:`exact_fp32` therefore switches off autocast and TF32 and uses
the reference (``math``) attention kernel; quantized towers are kept in fp32 whatever dtype the surrounding model has
(:func:`run_in_exact_fp32`) and hand their outputs over in that model's dtype.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

import torch
from torch import nn


@contextlib.contextmanager
def exact_fp32() -> Iterator[None]:
    """Autocast off, IEEE fp32 matrix products and convolutions (no TF32), the math SDPA kernel; restored on exit."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    mm, conv = torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    try:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False), sdpa_kernel([SDPBackend.MATH]):
            yield
    finally:
        torch.backends.cuda.matmul.fp32_precision = mm
        torch.backends.cudnn.conv.fp32_precision = conv


def _cast(obj: Any, dtype: torch.dtype) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, dict):  # ModelOutput is a dict (and an OrderedDict subclass): cast its fields in place
        for k in list(obj.keys()):
            obj[k] = _cast(obj[k], dtype)
        return obj
    if isinstance(obj, (tuple, list)):
        return type(obj)(_cast(o, dtype) for o in obj)
    return obj


def run_in_exact_fp32(module: nn.Module, out_dtype: torch.dtype) -> nn.Module:
    """Make ``module`` (e.g. a quantized vision tower inside a bf16 VLM) compute in exact fp32, in place: its floating
    point tensors become fp32, its inputs are cast to fp32 and its floating-point outputs to ``out_dtype``. The module
    keeps its class and state-dict names (``forward`` is wrapped on the instance)."""
    module.float()
    inner = module.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        with exact_fp32():
            return _cast(inner(*_cast(args, torch.float32), **_cast(dict(kwargs), torch.float32)), out_dtype)

    module.forward = forward
    module.exact_fp32 = True
    return module
