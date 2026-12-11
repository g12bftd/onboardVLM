"""Quantization-aware distillation from the floating-point student (``student.qat_from: float``, docs/quantization.md
section 7): the run's own distillation recipe, with the student's linears fake-quantized by Brevitas from step 0.

The student is built by its config as usual (``init: teacher``: the same start as the floating-point run), and
:func:`~onboard_vlm.quant.brevitas_quant.init_qat_from_float` makes the format's linears Brevitas QAT layers. Before
training, ``run_distill.py`` calls :func:`prepare_for_training`: the learned activation scales are initialised on
``student.quant_calib_images`` (512) images of the corpus *training* split, the very images ``scripts/ptq.py`` calibrates
on (:func:`onboard_vlm.quant.ptq.calibration_manifest`, seed 0, the run's training budgets, its split definition and
training mixture, ``allow_missing_sources`` included), with the floating-point model and its clip ranges, ``pct`` capped at
Google's clip scale; then the ``a8`` formats' int8 grid replaces the float clip ranges. The images are read outside the
training data stream (their own seeded draw, no data-loader or global RNG state is touched), so the QAT run sees the
same training batches as the floating-point run of the same seed. Resuming from a checkpoint skips the calibration:
the learned scales come with the checkpoint.

The report (images, manifest digest, scales) is written to ``qat_calibration.json`` next to the run's ``metrics.csv``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from torch import nn

from onboard_vlm.utils.logging import get_logger

log = get_logger(__name__)

CALIB_SEED = 0  # scripts/ptq.py's default --calib_seed: the same images as the PTQ exports


def is_qat_from_float(student: nn.Module | None) -> bool:
    return getattr(student, "qat_from", None) == "float"


def calibration_images(cfg: Any, n: int) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """The ``n`` calibration images of the run ``cfg`` (its composed configuration), a description, and the run's data
    module definition: PTQ's calibration manifest (seed 0) for the run's own training mixture
    (:func:`onboard_vlm.quant.ptq.data_config_of`), split definition, training budgets and ``allow_missing_sources``.
    For a run on ``config/data_module/general_vision.yaml``'s mixture these are the images ``scripts/ptq.py`` calibrates
    that run's PTQ exports on (tested)."""
    from onboard_vlm.quant.ptq import calibration_manifest, data_config_of, data_of_config, left_out_components, manifest_sha256, \
        training_mixture

    data, run = data_config_of(cfg), data_of_config(cfg)
    corpus = str(cfg.corpus_root)
    budgets = tuple(int(b) for b in (cfg.get("train_budgets") or (280,)))
    missing = run["allow_missing_sources"]
    manifest = calibration_manifest(corpus, n, CALIB_SEED, budgets, data_config=data, split_def=run["corpus_split"], allow_missing_sources=missing)
    comps, split = training_mixture(data, run["corpus_split"], corpus, missing)
    info = {"images": len(manifest), "seed": CALIB_SEED, "budgets": list(budgets), "split": "train", "corpus_root": os.path.abspath(corpus),
            "split_definition": split, "mixture": {c["name"]: c["weight"] for c in comps}, "allow_missing_sources": missing,
            "left_out": left_out_components(data, corpus) if missing else [], "manifest_sha256": manifest_sha256(manifest)}
    return manifest, info, data


def prepare_for_training(cfg: Any, task: nn.Module, log_dir: str | None = None) -> dict[str, Any] | None:
    """Calibrate the activation scales of a ``qat_from: float`` student before training (module docstring); a no-op
    (``None``) for any other student. Called after the task is built and before the first validation."""
    from onboard_vlm.quant import brevitas_quant as bq
    from onboard_vlm.quant.exact import exact_fp32
    from onboard_vlm.quant.ptq import calibration_batches, run_student

    student = getattr(task, "student", None)
    if not is_qat_from_float(student):
        return None
    report: dict[str, Any] = {"format": student.quant}
    if cfg.get("resume_ckpt"):
        if cfg.get("validate_at_start"):
            raise ValueError("resuming QAT from float: the activation scales come with the checkpoint (loaded at the start of fit), "
                             "so there is nothing to validate before it: validate_at_start=false")
        report.update(bq.prepare_qat_from_float(student, student.quant, None, run_student))
    elif not bq.qat_needs_calibration(student):  # weight-only format: no activation scale
        report.update(bq.prepare_qat_from_float(student, student.quant, None, run_student))
    else:
        manifest, info, data = calibration_images(cfg, student.quant_calib_images)
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        home = next(student.parameters()).device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):  # the training stream's RNG state is left as it was
            batches = calibration_batches(manifest, info["corpus_root"], device, data_config=data, split_def=info["split_definition"])
            student.to(device)
            with exact_fp32():
                report.update(bq.prepare_qat_from_float(student, student.quant, batches, run_student))
            student.to(home)
        del batches
        report["calibration_images"] = info
        report["device"] = str(device)
    log.info("     QAT from float (%s): %d quantized linears, %d activation scales; %s", student.quant, report["quantized_linears"],
             report["activation_scales"], report["calibration"] if isinstance(report.get("calibration"), str) else
             (f"calibrated on {report['calibration_images']['images']} training images (PTQ's, sha256 "
              f"{report['calibration_images']['manifest_sha256'][:12]}), {report['calibration']['capped_at_clip_scale']} capped at the clip scale"
              if report.get("calibration") else "weight-only: no activation scale"))
    if log_dir is not None and not cfg.get("resume_ckpt"):
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "qat_calibration.json"), "w") as f:
            json.dump(report, f, indent=1)
    return report
