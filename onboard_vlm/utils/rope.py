"""Rotary-embedding frequency tables stay exact fp32 under dtype casts.

transformers computes a RoPE table at construction in fp32 (``inv_freq`` / ``original_inv_freq``, non-persistent
buffers: never stored in a checkpoint) and ``from_pretrained(dtype=bfloat16)`` keeps it fp32, so Google's bf16 tower
(the teacher, the VLM students are grafted into) rotates with exact frequencies. A ``module.to(bfloat16)`` would round
the table to bf16 (relative error up to 2^-9: up to ~0.1 rad at position 50 for the highest frequency), so a student
trained in fp32 / bf16-mixed would be evaluated with other positions than it was trained with, and a tiny test VLM
would differ from a real one. :func:`keep_rope_fp32` restores the fp32 tables after a cast; the cast still moves them.
"""

from __future__ import annotations

from typing import Callable, TypeVar

import torch
from torch import nn

ROPE_BUFFERS = ("inv_freq", "original_inv_freq")
T = TypeVar("T")


def keep_rope_fp32(module: nn.Module, apply: Callable[[], T]) -> T:
    """Run ``apply()`` (a cast / move of ``module``) and put back the fp32 RoPE tables it changed the dtype of
    (on their new device)."""
    keep = [(m, n, b) for m in module.modules() for n, b in m._buffers.items()
            if n in ROPE_BUFFERS and b is not None and b.dtype == torch.float32]
    out = apply()
    for m, n, b in keep:
        cur = m._buffers.get(n)
        if cur is not None and cur.dtype != torch.float32:
            m._buffers[n] = b.to(cur.device)
    return out


def to_dtype(module: nn.Module, dtype: torch.dtype) -> nn.Module:
    """``module.to(dtype)`` as ``from_pretrained(dtype=...)`` leaves a model: RoPE tables in fp32."""
    return keep_rope_fp32(module, lambda: module.to(dtype))
