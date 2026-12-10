"""Item 5: memory of the vision encoders (scripts/vision_memory.py, onboard_vlm.utils.profiler._LiveTensorMemory)."""

import json
import os
import subprocess
import sys

import pytest
import torch
from torch import nn

from onboard_vlm.utils.profiler import _LiveTensorMemory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Gemma 4 E2B / E4B vision config (google/gemma-4-E2B-it@4adf157, identical in E4B): the teacher, 16 x 768
E2B_VISION = dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=16, num_attention_heads=12, num_key_value_heads=12, head_dim=64,
                  hidden_activation="gelu_pytorch_tanh", rms_norm_eps=1e-6, patch_size=16, pooling_kernel_size=3, position_embedding_size=10240,
                  use_clipped_linears=True, standardize=False)
# bytes of model.vision_tower.* in Google's checkpoints (safetensors headers):
GOOGLE_W8A8_TOWER = 184_374_144    # gemma-4-E2B-it-qat-mobile-transformers@dd693ff (and E4B@8e3ac78f): int8 + fp32 scales + bf16 rest
GOOGLE_BF16_TOWER = 334_730_112    # gemma-4-E2B-it@4adf157: bf16, incl. 448 bf16 clip bounds (7 linears x 16 layers x 4)


def test_tracker_counts_new_tensors_only():
    """Exact bytes: outputs count until collected; views of the weights (Linear's weight.t()) and of the input do not."""
    lin = nn.Linear(64, 32, bias=False)
    x = torch.randn(10, 64)
    with torch.inference_mode():
        with _LiveTensorMemory() as m:
            y = lin(x)
        assert m.peak == 10 * 32 * 4
        with _LiveTensorMemory() as m:
            v = x.t()           # a view of the input: no new memory
            a = x * 2           # 2560 bytes
            b = a.view(-1)      # a view of a counted tensor: nothing more
            del a, b            # freed
            c = x + 1           # 2560 bytes again: peak stays one tensor
        assert m.peak == 10 * 64 * 4 and m.current == 10 * 64 * 4
        del v, c, y


def test_w8a8_and_bf16_bytes_are_googles():
    """The W8A8 weight bytes of the teacher-size encoder are those of Google's own W8A8 vision tower, exactly; the bf16
    bytes those of Google's bf16 tower without its clip bounds (buffers, not weights). 4 / 2 bits: the int8 weights
    packed two / four per byte, the rest unchanged."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    from onboard_vlm.quant import weight_bytes

    with torch.device("meta"):
        tower = Gemma4VisionModel(Gemma4VisionConfig(**E2B_VISION))
    assert weight_bytes(tower, "w8a8") == GOOGLE_W8A8_TOWER
    assert 2 * sum(p.numel() for p in tower.parameters()) == GOOGLE_BF16_TOWER - 448 * 2
    int8_weights = 16 * (4 * 768 * 768 + 3 * 768 * 3072)
    assert weight_bytes(tower, "w4a8") == GOOGLE_W8A8_TOWER - int8_weights // 2
    assert weight_bytes(tower, "w2a8") == GOOGLE_W8A8_TOWER - 3 * int8_weights // 4
    # the same tensors (activation scales 0) plus the float clip a weight-only format keeps: 448 bounds, bf16, as in
    # Google's bf16 tower
    assert weight_bytes(tower, "w4") == weight_bytes(tower, "w4a8") + 448 * 2


@pytest.fixture(scope="module")
def tiny_memory(tmp_path_factory):
    out = tmp_path_factory.mktemp("mem") / "vision_memory"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "vision_memory.py"), "--tiny", "--depths", "1,3", "--widths", "24,48",
                        "--budgets", "70,280", "--repeats", "2", "--device", "cpu", "--out", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


def test_vision_memory_script(tiny_memory):
    from onboard_vlm.quant import weight_bytes
    from onboard_vlm.students.gemma4_shrink import Gemma4ShrinkStudent

    d = json.load(open(f"{tiny_memory}.json"))
    rows = d["rows"]
    assert len(rows) == 2 * 2 * 2 * 2 and d["environment"]["units"].startswith("bytes")
    for r in rows:  # exact integers, consistent with the models
        m = Gemma4ShrinkStudent(r["layers"], r["width"], init="random", tiny={"vision_hidden": 48, "vision_layers": 3}, out_dim=48)
        assert r["params"] == sum(p.numel() for p in m.parameters()) and r["weight_bytes_bf16"] == 2 * r["params"]
        assert r["weight_bytes_w8a8"] == weight_bytes(m, "w8a8") < r["weight_bytes_bf16"]
        assert r["weight_bytes_w2a8"] == weight_bytes(m, "w2a8") < r["weight_bytes_w4a8"] == weight_bytes(m, "w4a8") < r["weight_bytes_w8a8"]
        assert r["patches"] == r["token_budget"] * 9 and r["input_bytes"] == r["patches"] * (768 * 2 + 2 * 8)
        assert r["activation_peak_tracked_bytes"] > 0 and isinstance(r["activation_peak_tracked_bytes"], int)
        assert r["total_bf16_bytes"] == r["weight_bytes_bf16"] + r["activation_peak_tracked_bytes"]
        assert "activation_peak_bytes" not in r  # no allocator measurement on CPU
    key = {(r["attn"], r["layers"], r["width"], r["token_budget"]): r["activation_peak_tracked_bytes"] for r in rows}
    for (attn, L, D, b), v in key.items():
        if b == 70:
            assert key[(attn, L, D, 280)] > v  # more tokens, more memory
        if attn == "sdpa":
            assert key[("eager", L, D, b)] > v  # eager materialises the attention scores
    md = open(f"{tiny_memory}.md").read()
    assert "MiB = 2^20 bytes" in md and "## attention: eager" in md and "| 3x48 |" in md
    assert open(f"{tiny_memory}.csv").readline().startswith("model,layers,width,attn,token_budget")


def test_memory_study_is_one_job(tmp_path):
    from test_slurm import _launch

    r = _launch(tmp_path, "--study", "memory", "--status")
    assert r.returncode == 0, r.stderr
    sub = [ln for ln in r.stderr.splitlines() if ln.startswith("  submit")]
    assert len(sub) == 1 and "ovlm-memory " in sub[0] and "scripts/vision_memory.py --depths 2,4,8,12,16 --widths 256,384,512,768 " in sub[0]
    assert f"--out {tmp_path}/out/tables/vision_memory" in sub[0]
    t = tmp_path / "out" / "tables"
    t.mkdir(parents=True)
    (t / "vision_memory.json").write_text("{}")
    r = _launch(tmp_path, "--study", "memory", "--status")
    assert r.returncode == 0 and "  done     vision-encoder memory" in r.stderr and "submit" not in r.stderr
