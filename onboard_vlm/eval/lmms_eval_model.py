"""lmms-eval bridge for the general-capability benchmarks (E3): Gemma 4 with an optional grafted student.

Subclasses lmms-eval's own ``gemma4`` model (lmms-eval 0.7.4), so chat template, prompts, soft-token
budget, generation settings and scoring are exactly lmms-eval's for Gemma 4. The teacher and every
student run through this same class; the only difference is the vision tower. Results are therefore
comparable with published lmms-eval Gemma 4 numbers. Launch with ``run_lmms_eval.py``.
"""

from __future__ import annotations

import os
from typing import Any

try:
    from lmms_eval.models.simple.gemma4 import Gemma4 as _LmmsGemma4
except ImportError as e:  # pragma: no cover - optional dependency
    raise ImportError("the E3 general-benchmark bridge needs lmms-eval: pip install lmms-eval==0.7.4") from e

from onboard_vlm.utils.logging import get_logger

log = get_logger(__name__)


class OnboardGemma4(_LmmsGemma4):
    """``--model onboard_gemma4 --model_args pretrained=google/gemma-4-E2B-it,student_dir=<export>,max_soft_tokens=280``

    Args:
        pretrained: a supported Gemma 4 checkpoint id (or a local snapshot).
        revision: commit (default: the pinned one in ``SUPPORTED_TEACHERS``).
        student_dir: exported student; ``None`` = the original vision tower (teacher baseline).
        max_aspect: declared input domain of the student; out-of-domain inputs are counted and logged.
        blind: replace every image by a mid-grey image of the same size (same prompt, same number of soft tokens, no
            visual information): what the language model answers without seeing (onboard_vlm/eval/suites.py).
        vision_quant: ``google_w8a8`` = the VLM with Google's own W8A8 vision tower (the quantized teacher:
            :func:`onboard_vlm.quant.load_google_vision_tower`, transformers' ``QuantizedLinear`` in exact fp32,
            docs/quantization.md); everything else unchanged. ``google_mobile`` = Google's whole
            on-device model of ``pretrained`` (its -qat-mobile checkpoint: W8A8 vision tower, its own embed_vision,
            quantized language model, its own processor), loaded by lmms-eval's code path with
            ``onboard_vlm.quant.load_google_mobile_vlm`` in place of ``from_pretrained``. Not with ``student_dir``.
        **kwargs: everything lmms-eval's ``gemma4`` accepts (``max_soft_tokens``, ``batch_size``, ...).
    """

    def __init__(self, pretrained: str = "google/gemma-4-E2B-it", revision: str | None = None, student_dir: str | None = None,
                 max_aspect: float = 4.0, blind: bool | str = False, vision_quant: str | None = None, **kwargs: Any) -> None:
        self.blind = str(blind).lower() in ("1", "true", "yes")
        if vision_quant not in (None, "", "none", "google_w8a8", "google_mobile"):
            raise ValueError(f"vision_quant must be google_w8a8 or google_mobile, got {vision_quant!r}")
        if vision_quant in ("google_w8a8", "google_mobile") and student_dir:
            raise ValueError("vision_quant replaces the VLM's own vision tower; a grafted student replaces it altogether")
        model_id = pretrained
        if vision_quant == "google_mobile":
            from huggingface_hub import snapshot_download

            from onboard_vlm.quant import QAT_MOBILE

            if model_id not in QAT_MOBILE:
                raise ValueError(f"vision_quant=google_mobile: Google publishes on-device checkpoints of {sorted(QAT_MOBILE)}, not {model_id!r}")
            log.info("===> lmms-eval: Google's on-device model %s@%s", *QAT_MOBILE[model_id])
            pretrained = snapshot_download(QAT_MOBILE[model_id][0], revision=QAT_MOBILE[model_id][1])
        elif not os.path.isdir(pretrained):  # pin the revision: lmms-eval's loader takes no revision argument
            from huggingface_hub import snapshot_download

            from onboard_vlm.teachers.gemma4 import resolve_revision

            rev = resolve_revision(pretrained, revision)
            log.info("===> lmms-eval: original Gemma 4 %s@%s", pretrained, rev[:7])
            pretrained = snapshot_download(pretrained, revision=rev)
        # one GPU per process: lmms-eval's default device_map="auto" splits Gemma 4 over every visible GPU, and
        # transformers' Gemma 4 image path then mixes devices (vision features on cuda:1, embed_vision on cuda:0).
        # E2B / E4B fit on one GH200. Several GPUs are used by data parallelism instead (run_lmms_eval.py launches one
        # process per GPU; lmms-eval then places each process on its own device). Pass device_map to override.
        if "device_map" not in kwargs:
            dev = str(kwargs.get("device", "cuda"))
            kwargs["device_map"] = "cuda:0" if dev == "cuda" else dev
        if vision_quant == "google_mobile":  # lmms-eval's own loading, with transformers' load of Google's checkpoint fixed
            import lmms_eval.models.simple.gemma4 as lmms_gemma4

            from onboard_vlm.quant import load_google_mobile_vlm

            auto = lmms_gemma4.AutoModelForImageTextToText

            class _GoogleMobile:
                @staticmethod
                def from_pretrained(path: str, **kw: Any):
                    return load_google_mobile_vlm(model_id, path=path, model_class=auto, **kw)

            lmms_gemma4.AutoModelForImageTextToText = _GoogleMobile
            try:
                super().__init__(pretrained=pretrained, **kwargs)
            finally:
                lmms_gemma4.AutoModelForImageTextToText = auto
        else:
            super().__init__(pretrained=pretrained, **kwargs)
        if vision_quant == "google_w8a8":
            from onboard_vlm.quant import load_google_vision_tower, run_in_exact_fp32

            tower = self.model.model.vision_tower
            load_google_vision_tower(tower, model_id)
            run_in_exact_fp32(tower, next(self.model.model.embed_vision.parameters()).dtype)
        self.student_dir = student_dir
        self.grafted = None
        if student_dir:
            from onboard_vlm.geometry import InputDomain
            from onboard_vlm.students.io import load_student
            from onboard_vlm.vlm.grafted import GraftedVLM

            student, _ = load_student(student_dir)
            ref = next(self.model.parameters())
            self.grafted = GraftedVLM(self.model, student.to(ref.dtype), domain=InputDomain(max_aspect=float(max_aspect)))
            log.info("     grafted student %s into the unchanged VLM", student_dir)

    def _encode_image_data_url(self, image, *args: Any, **kwargs: Any):
        if self.blind:  # the vision-free control: identical structure, no visual content
            from PIL import Image

            image = Image.new("RGB", image.size, (128, 128, 128))
        return super()._encode_image_data_url(image, *args, **kwargs)

    def generate_until(self, requests):
        out = super().generate_until(requests)
        if self.grafted is not None:
            t = self.grafted.student_tower
            log.info("     student inputs: %d images, %d outside the declared input domain", t.images_seen, t.out_of_domain)
        return out
