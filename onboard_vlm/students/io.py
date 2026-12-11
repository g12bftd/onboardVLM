"""Student checkpoint export / import: ``<dir>/student.safetensors`` + ``<dir>/student_config.json``.

A floating-point student is stored as trained. A quantized ``gemma4_shrink`` student (config ``quant: <format>``,
from PTQ or QAT) is stored in Google's layout (``onboard_vlm/quant/formats.py``: packed integer weights, fp32 scales,
bf16 rest): exactly the deployed tensors, and loaded into Google's executor (transformers' ``QuantizedLinear``, exact
fp32) by :func:`load_student`.

``student_stats.json``: parameters (of the architecture: a quantized linear counts ``in x out``), GMACs per 280-token
frame and the exact bytes of the deployed weights (``weight_bytes``: ``bf16`` = 2 bytes per parameter, and every format
of ``onboard_vlm/quant/formats.py`` for Gemma 4-architecture students: what that format's export stores; a weight-only
format also keeps Gemma 4's float clip bounds). Peak memory: ``onboard_vlm/memory_model.py``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from onboard_vlm.registry import build_student

QAT_KEYS = ("quant_exec", "quant_init", "quant_weight_scale", "qat_from", "quant_calib_images", "load_teacher_weights")  # never part of an export's config


def save_student(directory: str, student: nn.Module, config: dict[str, Any]) -> None:
    """``config`` is the registry config used to build the student (``{"name": ..., **kwargs}``)."""
    from onboard_vlm.quant.formats import FORMATS, logical_parameters, weight_bytes
    from onboard_vlm.quant.google import executor_tensors

    os.makedirs(directory, exist_ok=True)
    fake = any(type(m).__name__ == "FakeQuantLinear" for m in student.modules())  # Brevitas (imported only then)
    executor = any(type(m).__name__ == "QuantizedLinear" for m in student.modules())
    quant = config.get("quant", "none")
    if (fake or executor) != (quant != "none"):
        raise ValueError(f"config quant={quant!r} but the student is {'quantized' if fake or executor else 'floating point'}")
    if fake:  # QAT / PTQ in Brevitas: the deployed tensors
        from onboard_vlm.quant.brevitas_quant import export_tensors

        state = export_tensors(student)
    elif executor:  # an export loaded into Google's executor: as it was loaded
        state = executor_tensors(student)
    else:
        # clone: weight-multiplexed students hold one tensor under several names (safetensors refuses shared memory);
        # loading writes each copy into the same shared parameter
        state = {k: v.detach().cpu().clone().contiguous() for k, v in student.state_dict().items()}
    save_file(state, os.path.join(directory, "student.safetensors"))
    if quant != "none":
        config = {k: v for k, v in config.items() if k not in QAT_KEYS}
    with open(os.path.join(directory, "student_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    n = logical_parameters(student)
    stats: dict[str, Any] = {"parameters": n, "parameters_with_repeats": sum(p.numel() for _, p in student.named_parameters(remove_duplicate=False))}
    if quant != "none":
        stats["quant"] = quant
        stats["deployed_bytes"] = sum(t.numel() * t.element_size() for t in state.values())
    try:  # exact bytes of the deployed weights: bf16, and Google's formats (onboard_vlm/quant/formats.py)
        stats["weight_bytes"] = {"bf16": n * 2, **{f: weight_bytes(student, f) for f in FORMATS}}
    except Exception as e:  # never fail an export over a statistic
        stats["weight_bytes_error"] = repr(e)[:200]
    try:  # compute per image, for accuracy-vs-cost plots (a 4:3 frame at 280 tokens, Gemma 4's default budget)
        from onboard_vlm.utils.profiler import encoder_gmacs

        stats["gmacs_280"] = round(encoder_gmacs(student, 280), 4)
    except Exception as e:  # never fail an export over a statistic
        stats["gmacs_280_error"] = repr(e)[:200]
    with open(os.path.join(directory, "student_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)


def load_student(directory: str, map_location: str | torch.device = "cpu", **overrides: Any) -> tuple[nn.Module, dict[str, Any]]:
    """The student exported to ``directory`` (:func:`save_student`) and its config, on ``map_location``: every parameter
    and buffer, the non-persistent ones its build computes (RoPE tables) included. ``load_state_dict`` copies into the
    built module's tensors without moving them, so the module is moved first."""
    with open(os.path.join(directory, "student_config.json")) as f:
        config = json.load(f)
    config = {**config, **overrides}
    if config.get("name") == "timm_spatial":
        config["pretrained"] = False  # weights come from the checkpoint
    if config.get("name") == "gemma4_truncated":
        config["load_weights"] = False  # weights come from the checkpoint (no teacher download)
    if config.get("name") == "gemma4_shrink":
        config["load_teacher_weights"] = False
        if config.get("quant", "none") != "none":
            config["quant_exec"] = "google"  # every quantized export runs in Google's executor
    student = build_student(config).to(map_location)
    student.load_state_dict(load_file(os.path.join(directory, "student.safetensors"), device=str(map_location)), strict=True)
    if config.get("quant", "none") != "none":
        from onboard_vlm.quant.google import check_executor

        check_executor(student)
    return student, config
