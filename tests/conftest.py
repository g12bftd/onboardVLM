import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "make_datasets", "lmdb"))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def tiny_cfg():
    from onboard_vlm.utils.tiny import tiny_gemma4_config

    return tiny_gemma4_config(vision_hidden=48, vision_layers=3)


@pytest.fixture(scope="session")
def tiny_teacher(tiny_cfg):
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher

    return Gemma4Teacher(config=tiny_cfg, load="vision", dtype="float32")


@pytest.fixture(scope="session")
def tiny_processor():
    from onboard_vlm.utils.tiny import tiny_gemma4_processor

    return tiny_gemma4_processor()


def write_video(path: str, num_frames: int = 30, fps: int = 10, size: tuple[int, int] = (160, 96)) -> None:
    """Small synthetic MP4 whose frame i has brightness ~ 8*i (lets tests check which frame was read)."""
    import av
    import numpy as np

    with av.open(path, "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = size[0], size[1], "yuv420p"
        for i in range(num_frames):
            arr = np.full((size[1], size[0], 3), min(255, 8 * i), dtype=np.uint8)
            for p in s.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


# The devices a test runs on: the CPU everywhere, the GPU where there is one (skipped elsewhere; on Daint:
# docs/setup_cscs.md runs the suite on a GPU node). PTQ runs on the GPU, where a model left on the CPU fails.
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]


# ---------------------------------------------------------------------------------------------- quantization
# A tiny teacher-initialised gemma4_shrink student: 2 of the tiny teacher's 3 layers, 24 of its 48 channels, a 24 -> 48 head.
QUANT_STUDENT = {"name": "gemma4_shrink", "num_hidden_layers": 2, "hidden_size": 24, "tiny": {}, "init": "teacher", "out_dim": 48}
# run_distill.py in the grid's recipe (config/experiment/lit/base.yaml) offline: the tiny teacher, the CPU trainer,
# 70-token images, 2 steps; everything else is the recipe's (input full280, objective mse, AdamW, activation checkpointing)
LIT_OFFLINE = ["+experiment=lit/base", "teacher=gemma4_tiny", "deploy_vision_dim=48", "trainer=cpu_debug", "input_domain={budgets: [70, 140], max_aspect: 4.0}",
               "train_budgets=[70]", "val_budgets=[70]", "test_budgets=[70]", "tokens_per_batch=280", "num_workers=0", "data_module.samples_per_epoch=16",
               "trainer.max_steps=2"]


def patches(seed: int, h: int = 96, w: int = 144):
    """One unpadded image as the vision encoders receive it: (pixel_values [1, P, 768], positions [1, P, 2])."""
    from onboard_vlm.geometry import build_teacher_patches

    g = torch.Generator().manual_seed(seed)
    return build_teacher_patches([torch.rand(3, h, w, generator=g)])


def set_clip_ranges(tower) -> None:
    """Finite clip ranges on a Gemma 4 vision tower's clipped linears, varied per linear (Gemma 4's real checkpoints
    have them; the tiny random one has infinite ones)."""
    from onboard_vlm.quant.formats import clipped_linears

    for i, (_, w) in enumerate(clipped_linears(tower)):
        if not hasattr(w, "input_min"):  # quantized (Google's tower): the int8 grid clips, no float ranges
            continue
        w.input_min.fill_(-3.0 - i % 2), w.input_max.fill_(3.0), w.output_min.fill_(-6.0), w.output_max.fill_(6.0 + i % 2)


@pytest.fixture
def bounded_teacher(monkeypatch):
    """Every Gemma4Teacher built in the test has finite clip ranges (a teacher-initialised student inherits them)."""
    from onboard_vlm.teachers import gemma4

    orig = gemma4.Gemma4Teacher.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        set_clip_ranges(self.vision_tower)

    monkeypatch.setattr(gemma4.Gemma4Teacher, "__init__", init)
