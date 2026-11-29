"""Activation checkpointing in the shrink student: the same gradients, each layer recomputed; on in every study run."""

import pytest
import torch

from test_configs import _compose
from test_gemma4_vit import SHRINK_TINY, _shrink_batch


def _grads(checkpointing: bool, **kw):
    from onboard_vlm.registry import build_student

    torch.manual_seed(0)
    s = build_student({"name": "gemma4_shrink", "tiny": SHRINK_TINY, "out_dim": 96, "load_teacher_weights": False, "init": "random",
                       "grad_checkpointing": checkpointing, **kw}).train()
    calls = [0]
    s.encoder.encoder.layers[0].mlp.register_forward_hook(lambda *a: calls.__setitem__(0, calls[0] + 1))
    ti = _shrink_batch()
    s(pixel_values=ti.pixel_values, pixel_position_ids=ti.pixel_position_ids).tokens.float().pow(2).mean().backward()
    return {n: p.grad.clone() for n, p in s.named_parameters() if p.grad is not None}, calls[0]


@pytest.mark.parametrize("kw", [{}, {"num_hidden_layers": 2, "hidden_size": 48}, {"share_every": 2, "share_transform": "linear"}])
def test_checkpointing_recomputes_and_keeps_the_gradients(kw):
    g0, n0 = _grads(False, **kw)
    g1, n1 = _grads(True, **kw)
    assert n1 == 2 * n0  # every checkpointed layer runs again in the backward pass
    assert g0.keys() == g1.keys() and g0
    for k in g0:
        torch.testing.assert_close(g1[k], g0[k], rtol=0, atol=0)


@pytest.mark.parametrize("exp", ["lit/base", "shrink/base"])
def test_study_runs_checkpoint(exp):
    assert _compose([f"+experiment={exp}"]).student.grad_checkpointing is True


def test_profile_train_step_runs_on_cpu(tmp_path):
    """scripts/profile_train_step.py (the GPU throughput diagnosis) on the tiny teacher: padded and unpadded steps,
    the same teacher tokens either way."""
    import subprocess
    import sys

    root = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    out = subprocess.run([sys.executable, "scripts/profile_train_step.py", "--device", "cpu", "--experiment", "debug/dryrun_embedding",
                          "--budget", "70", "--sizes", "2x24", "--steps", "1", "--warmup", "0", "--real", "2", "--no-flops", "--",
                          "student=gemma4_shrink", "layer_map=auto", f"output_root={tmp_path}"],
                         cwd=root, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "padded (as trained)" in out.stdout and "no padding" in out.stdout and "cosine 1.000000" in out.stdout
    assert "no padding: q" in out.stdout and "mask None" in out.stdout and "real batches (2)" in out.stdout
