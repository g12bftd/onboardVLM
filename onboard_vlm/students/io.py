"""Student checkpoint export / import: ``<dir>/student.safetensors`` + ``<dir>/student_config.json``.

``student_stats.json``: parameters, GMACs per 280-token frame and the bytes of the deployed weights (``weight_bytes``:
bf16, and Google's W8A8 format for Gemma 4-architecture students). A W8A8 student also gets
``student_w8a8.safetensors``, its weights as deployed (int8 linears with their scales, bf16 rest).
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from onboard_vlm.registry import build_student


def save_student(directory: str, student: nn.Module, config: dict[str, Any]) -> None:
    """``config`` is the registry config used to build the student (``{"name": ..., **kwargs}``)."""
    os.makedirs(directory, exist_ok=True)
    # clone: weight-multiplexed students hold one tensor under several names (safetensors refuses shared memory);
    # loading writes each copy into the same shared parameter
    state = {k: v.detach().cpu().clone().contiguous() for k, v in student.state_dict().items()}
    save_file(state, os.path.join(directory, "student.safetensors"))
    with open(os.path.join(directory, "student_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    unique = sum(p.numel() for p in student.parameters())  # shared weights counted once
    stats: dict[str, Any] = {"parameters": unique, "parameters_with_repeats": sum(p.numel() for _, p in student.named_parameters(remove_duplicate=False))}
    try:  # exact bytes of the deployed weights: bf16, and Google's W8A8 format (onboard_vlm/quant.py)
        from onboard_vlm.quant import deploy_tensors, is_quantized, w8a8_weight_bytes

        stats["weight_bytes"] = {"bf16": unique * 2, "w8a8": w8a8_weight_bytes(student)}
        if is_quantized(student):
            stats["quant"] = "w8a8"
            save_file(deploy_tensors(student), os.path.join(directory, "student_w8a8.safetensors"))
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
    with open(os.path.join(directory, "student_config.json")) as f:
        config = json.load(f)
    config = {**config, **overrides}
    if config.get("name") == "timm_spatial":
        config["pretrained"] = False  # weights come from the checkpoint
    if config.get("name") == "gemma4_truncated":
        config["load_weights"] = False  # weights come from the checkpoint (no teacher download)
    if config.get("name") == "gemma4_shrink":
        config["load_teacher_weights"] = False
    student = build_student(config)
    student.load_state_dict(load_file(os.path.join(directory, "student.safetensors"), device=str(map_location)))
    from onboard_vlm.quant import check_scales, is_quantized

    if is_quantized(student):
        check_scales(student)  # every scale came from the checkpoint
    return student, config
