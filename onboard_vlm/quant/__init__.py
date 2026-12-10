"""Quantization of Gemma 4-architecture vision encoders (docs/quantization.md).

* :mod:`~onboard_vlm.quant.formats`        formats (``w8a8 w4a8 w2a8 w8 w4 w2``), Google's tensor layout, exact bytes;
* :mod:`~onboard_vlm.quant.brevitas_quant` Brevitas: quantizers, calibration, GPTQ / Qronos, QAT layers, export;
* :mod:`~onboard_vlm.quant.google`         Google's executor (transformers' ``QuantizedLinear``) for exports and for
                                           Google's own checkpoints;
* :mod:`~onboard_vlm.quant.exact`          exact fp32 execution (no autocast, no TF32);
* :mod:`~onboard_vlm.quant.ptq`            post-training quantization of a trained student, with calibration images.
"""

from onboard_vlm.quant.exact import exact_fp32, run_in_exact_fp32
from onboard_vlm.quant.formats import FORMATS, QuantFormat, get_format, weight_bytes
from onboard_vlm.quant.google import QAT_MOBILE, check_executor, load_google_mobile_vlm, load_google_vision_tower, restore_mismatched, to_executor

__all__ = ["FORMATS", "QAT_MOBILE", "QuantFormat", "check_executor", "exact_fp32", "get_format", "load_google_mobile_vlm",
           "load_google_vision_tower", "restore_mismatched", "run_in_exact_fp32", "to_executor", "weight_bytes"]
