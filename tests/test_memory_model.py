"""The per-operation memory model (onboard_vlm/memory_model.py, docs/memory.md): the method reproduces the DroNet memory
sheet exactly; the ViT graph is the student's forward (same linears and norms in the same order and shapes, same
multiply-accumulates, same parameters, same weight bytes as the exports) and its peak is hand-checkable."""

import dataclasses

import pytest
import torch
from torch import nn

from onboard_vlm.memory_model import (
    Graph,
    Precision,
    VitSpec,
    dronet_graph,
    max_patches,
    precision,
    spec_from_student,
    student_memory,
    vit_graph,
)

KiB = 1


# ---------------------------------------------------------------------------------------------- the DroNet memory sheet
def _dronet_bypass() -> Graph:
    """The sheet's first table: DroNet with its ResBlock bypass branches, 8-bit, the camera's 324 x 244 frame as input."""
    return dronet_graph(bypass=True)


def test_reproduces_dronet_sheet_with_bypass():
    r = _dronet_bypass().analyse("layer")
    # "Input, output, weights size (B)" per layer, the sheet's numbers
    assert [x["allocated_bytes"] for x in r["rows"]] == [399856, 400000, 109216, 129216, 121024, 49248, 78496, 43680, 90816,
                                                         170816, 31552, 18818]
    assert (r["peak_bytes"], r["peak_op"]) == (400000, "pooling")  # "Max 400.0k <- You need this"
    assert r["parameters"] == 319_520 and r["macs"] == 41_103_104  # "Tot 319.5k", "41,103.1k"
    assert r["complete_allocation_bytes"] == 909_842  # "stupid complete allocation 909.8k"
    # the bypass branches: the block input stays allocated across the block (the sheet's 129216 = 20000 + 20000 + 9216 +
    # the pooled 80000 waiting for Conv3)
    row = r["rows"][3]
    assert (row["input_bytes"], row["output_bytes"], row["held_bytes"], row["weight_bytes"]) == (20000, 20000, 80000, 9216)


def test_reproduces_dronet_sheet_dory_allocator():
    """The sheet's second table: the small network without bypass, 200 x 200 input ("Dory Allocator (B)")."""
    g = dronet_graph(bypass=False)
    r = g.analyse()
    assert [x["allocated_bytes"] for x in r["rows"]] == [80100, 50000, 12644, 5144, 4140, 3280, 3288, 3872, 2354]
    assert r["peak_bytes"] == 80100 and r["macs"] == 1_496_928  # "80.1k", "1,497k"
    assert r["complete_allocation_bytes"] == 105_550  # "105.6k"


def test_resident_weights_policy():
    r, res = _dronet_bypass().analyse("layer"), _dronet_bypass().analyse("resident")
    assert res["peak_bytes"] == res["peak_activation_bytes"] + r["weight_bytes"] == 320000 + 80000 + 319_520
    assert res["peak_activation_bytes"] == r["peak_activation_bytes"]


def test_graph_rejects_inconsistent_ops():
    g = Graph()
    g.input("x", (4,), 8)
    with pytest.raises(ValueError, match="not a tensor computed before"):
        g.op("a", "add", ["y"], [("z", (4,), 8)])
    with pytest.raises(ValueError, match="not defined"):
        g.op("a", "linear", ["x"], [("z", (4,), 8)], ["w"])
    g.op("a", "add", ["x"], [("z", (4,), 8)])
    with pytest.raises(ValueError, match="defined twice"):
        g.op("b", "add", ["x"], [("z", (4,), 8)])
    with pytest.raises(ValueError):
        g.analyse("all")


# ------------------------------------------------------------------------------------------------------ the student
def test_precision_names():
    assert precision("fp") == Precision(16, 16) and precision("w16a16").name == "fp"
    assert precision("w8a8") == Precision(8, 8) and precision("w4") == Precision(4, 16) and precision("w4").name == "w4"
    assert precision("w2a4").name == "w2a4" and precision("w16a8").name == "w16a8"
    assert precision("w4").head_bits == 8 and precision("w16a8").head_bits == 16
    for bad in ("w3", "w8a3", "int8", "a8", "w32"):
        with pytest.raises(ValueError):
            precision(bad)


def _student(layers: int, width: int, out_dim: int = 48, **kw):
    from onboard_vlm.students.gemma4_shrink import Gemma4ShrinkStudent

    m = Gemma4ShrinkStudent(layers, width, init="random", tiny={"vision_hidden": 48, "vision_layers": 3}, out_dim=out_dim,
                            attn_implementation="eager", **kw)
    return m.eval()


@pytest.mark.parametrize("width", [24, 48])  # with an output head (24 -> 48) and without (48)
def test_parameters_and_weight_bytes_are_the_students(width):
    from onboard_vlm.quant import FORMATS, weight_bytes

    m = _student(2, width)
    spec = spec_from_student(m)
    n_clip = 7 * spec.layers * 4  # the float clip bounds of Gemma 4's clipped linears (bf16 in a 16-bit model)
    params = sum(p.numel() for p in m.parameters())
    for name in ("fp",) + tuple(FORMATS):
        r = student_memory(spec, name, 54)
        assert r["parameters"] == params
        assert r["weight_bytes"] == (2 * params + 2 * n_clip if name == "fp" else weight_bytes(m, name)), name


def test_spec_from_student_checks_what_it_models():
    m = _student(2, 48)
    assert spec_from_student(m) == VitSpec(layers=2, hidden=48, heads=2, head_dim=24, mlp=96, pos_rows=10240, out_dim=48)
    with pytest.raises(ValueError, match="per-layer transforms"):  # MiniViT's transforms are not modelled
        spec_from_student(_student(2, 48, share_every=2))


SHARED = [dict(layers=4, share_every=2, share_pattern="cycle"), dict(layers=6, share_every=3, share_pattern="cycle"),
          dict(layers=3, share_every=2, share_pattern="consecutive")]


@pytest.mark.parametrize("kw", SHARED, ids=["loop4=2x2", "loop6=2x3", "mux3"])
def test_shared_weights_are_stored_once(kw):
    """Shared attention / MLP weights (a looped student, or weight multiplexing without transforms): the spec names the
    layer each layer computes with; parameters and weight bytes are the student's own (shared tensors once, every
    layer's norms); operations, MACs and the peak with layer-wise weights are those of the unshared student of the same
    depth, and with resident weights its peak is lower by exactly the weights it does not store."""
    from onboard_vlm.quant import FORMATS

    L, D = kw["layers"], 48
    m = _student(L, D, share_every=kw["share_every"], share_pattern=kw["share_pattern"], share_transform="none")
    spec = spec_from_student(m)
    plain = dataclasses.replace(spec, shared=None)  # the unshared student of the same depth (deeper than the tiny teacher: a looped one)
    if L <= 3:
        assert plain == spec_from_student(_student(L, D))
    want = tuple(m._leader(j) for j in range(L))
    assert spec.shared == want and spec.layers == L
    distinct = len(set(want))
    n_clip = 7 * distinct * 4  # the clip bounds live in the shared linears
    params = sum(p.numel() for p in m.parameters())
    N = 54
    for name in ("fp",) + tuple(FORMATS):
        r, u = student_memory(spec, name, N), student_memory(plain, name, N)
        assert r["parameters"] == params < u["parameters"]
        if name == "fp":
            assert r["weight_bytes"] == 2 * params + 2 * n_clip
        assert (r["macs"], r["peak_bytes"], r["peak_activation_op"]) == (u["macs"], u["peak_bytes"], u["peak_activation_op"]), name
        g, gu = vit_graph(spec, name, N), vit_graph(plain, name, N)
        assert [(o.name, o.kind, o.macs) for o in g.ops] == [(o.name, o.kind, o.macs) for o in gu.ops]
        rr, ur = student_memory(spec, name, N, weights="resident"), student_memory(plain, name, N, weights="resident")
        assert ur["peak_bytes"] - rr["peak_bytes"] == u["weight_bytes"] - r["weight_bytes"] > 0, name
    # the weights the graph's linears compute with are the shared modules', by name: every op of layer j reads layer want[j]'s
    g = vit_graph(spec, "fp", N)
    for o in g.ops:
        if o.name.startswith("layers.") and (".self_attn." in o.name or ".mlp." in o.name) and o.weights:
            j = int(o.name.split(".")[1])
            assert all(w.startswith(f"layers.{want[j]}.") for w in o.weights), o


def _patches(h: int = 96, w: int = 144):
    from onboard_vlm.geometry import build_teacher_patches

    g = torch.Generator().manual_seed(0)
    return build_teacher_patches([torch.rand(3, h, w, generator=g)])


@pytest.mark.parametrize("width,share", [(24, None), (48, None), (48, "cycle")])
def test_graph_is_the_forward(width, share):
    """The model's own forward, traced with hooks: every linear and every RMSNorm, in the same order, with the shapes of
    the graph's operations (the graph's names are the module names; tensors are compared by their elements and last
    dimension, since the graph has no views: q_norm reads q_proj's [N, H * hd] output as [N, H, hd])."""
    m = _student(3, width) if share is None else _student(4, width, share_every=2, share_pattern=share, share_transform="none")
    pv, pos = _patches()
    N = pv.shape[1]
    calls = []

    def hook(name):
        return lambda mod, a, o: calls.append((name, a[0].numel(), o.numel(), o.shape[-1]))  # batch 1

    for name, mod in m.named_modules():
        if isinstance(mod, nn.Linear) or type(mod).__name__.endswith("RMSNorm"):
            short = name.removeprefix("encoder.").removeprefix("encoder.").removesuffix(".linear")
            mod.register_forward_hook(hook(short))
    with torch.no_grad():
        m(pixel_values=pv, pixel_position_ids=pos)
    spec = spec_from_student(m)
    g = vit_graph(spec, "fp", N)
    b = g.buffers

    def module(name):  # shared weights: the module that runs is the leader's (named_modules lists a shared module once)
        if spec.shared and name.startswith("layers.") and (".self_attn." in name or ".mlp." in name):
            i = int(name.split(".")[1])
            return name.replace(f"layers.{i}.", f"layers.{spec.weights_of(i)}.", 1)
        return name

    want = [(module(o.name), b[o.inputs[0]].numel, b[o.outputs[0]].numel, b[o.outputs[0]].shape[-1]) for o in g.ops if o.kind in ("linear", "rmsnorm")]
    assert len(want) == 1 + spec.layers * 14 + (width != 48)  # input_proj; per layer 7 linears + 7 norms; the head
    assert calls == want
    for o in g.ops:  # the graph's linears and norms read the weights of the module that runs
        if o.kind in ("linear", "rmsnorm") and o.weights:
            assert o.weights[0] == f"{module(o.name)}.weight", o


@pytest.mark.parametrize("width", [24, 48])
def test_multiply_accumulates_are_the_forward(width):
    """FLOPs PyTorch counts in the eager forward = 2 x (the graph's MACs + the pooler's one-hot matrix product, which
    the graph replaces by a direct average)."""
    from torch.utils.flop_counter import FlopCounterMode

    m = _student(3, width)
    pv, pos = _patches()
    N = pv.shape[1]
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(pixel_values=pv, pixel_position_ids=pos)
    r = student_memory(spec_from_student(m), "fp", N)
    assert fc.get_total_flops() == 2 * (r["macs"] + (N // 9) * N * width)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_eager_peak_is_the_graph_plus_listed_tensors(dtype):
    """The peak of the live tensors of PyTorch's eager forward (transformers' Gemma 4 vision code, out of place) is, to
    the byte, the graph's working set at the same operation plus what eager writes or keeps that the graph does not
    count (docs/memory.md, "Not counted"), minus the inputs (the pixels and positions exist before the measurement):

    * at the input rescale: eager computes 2·(x - 0.5) in two steps, x - 0.5 standing where the graph has the pixels;
      + the padding mask (bool [N]);
    * at the softmax (layer 1 on: layer 0's residual is also the patch embeddings): + the softmax written in fp32 and
      then cast (bf16 only: H·N²·4); + 4 [N, D] tensors kept by Python names (q and k by the attention, the input norm's
      output by the layer, the patch embeddings by ``inputs_embeds`` for its dtype); + 2 bool masks [N].

    Nothing else: the graph has every tensor that makes the peak."""
    from onboard_vlm.utils.profiler import _LiveTensorMemory

    m = _student(3, 48).to(dtype)
    spec = spec_from_student(m)
    f = torch.finfo(dtype).bits // 8
    for hw, op in [((480, 720), "layers.0.self_attn.softmax"), ((192, 288), "patch_embedder.rescale")]:
        pv, pos = _patches(*hw)
        pv = pv.to(dtype)
        N, D, H = pv.shape[1], spec.hidden, spec.heads
        r = student_memory(spec, Precision(16, 16, float_bits=8 * f), N)
        act = {row["op"]: row["activation_bytes"] for row in r["rows"]}
        positions = N * 2 * 8
        at_rescale = act["patch_embedder.rescale"] - positions + N
        at_softmax = act["layers.1.self_attn.softmax"] - positions + (H * N * N * 4 if f < 4 else 0) + 4 * N * D * f + 2 * N
        with torch.inference_mode():
            with _LiveTensorMemory() as t:
                m(pixel_values=pv, pixel_position_ids=pos)
        assert r["peak_activation_op"] == op
        assert act["layers.1.self_attn.softmax"] == act["layers.0.self_attn.softmax"]
        assert t.peak == max(at_rescale, at_softmax), (dtype, hw, t.peak, at_rescale, at_softmax)


def test_peak_by_hand():
    """4 x 256 at 2520 patches (the most at 280 tokens), w8a8. Unfused: the peak is layer 0's softmax, holding the
    scores and the probabilities [H, N, N], the values, the residual stream, the RoPE tables and the positions; fused
    attention: the MLP's gate x up product (GELU(gate), up, their product, the residual, RoPE tables, positions)."""
    spec = VitSpec(layers=4, hidden=256, heads=4, head_dim=64, mlp=1024, pos_rows=10240)
    N = max_patches(280)
    assert N == 2520
    r = student_memory(spec, "w8a8", N)
    tail = 2 * N * 64 * 2 + N * 2 * 8  # cos, sin (bf16), positions (int64)
    assert r["peak_op"] == "layers.0.self_attn.softmax"
    assert r["peak_bytes"] == 2 * 4 * N * N * 2 + N * 256 * 2 * 2 + tail == 104_872_320
    f = student_memory(spec, "w8a8", N, attention="fused")
    assert f["peak_op"] == "layers.0.mlp.gate_x_up" and f["peak_bytes"] == 3 * N * 1024 * 2 + N * 256 * 2 + tail
    ph = student_memory(spec, "w8a8", N, attention="per_head")
    assert f["peak_bytes"] <= ph["peak_bytes"] <= r["peak_bytes"]
    # the weights only add in resident mode; the layer-wise peak is an activation-only operation here
    res = student_memory(spec, "w8a8", N, weights="resident")
    assert res["peak_bytes"] == res["peak_activation_bytes"] + res["weight_bytes"] + res["constant_bytes"]


def test_operation_counts():
    """Per layer: input norm; q and k (clip / quantize in, linear, clip out / dequantize, norm, RoPE); v (no RoPE);
    scores, softmax, context; o (3); post-attention norm; add; pre-MLP norm; gate (3), GELU, up (3), product, down (3);
    post-MLP norm; add = 37. Plus the patch embedder (6), the RoPE tables (2), pooling (3: average, x sqrt(D) in fp32,
    cast back), the head (1 float, 2 with quantized activations)."""
    spec = VitSpec(layers=4, hidden=256, heads=4, head_dim=64, mlp=1024, pos_rows=10240)
    assert vit_graph(spec, "fp", 2520).analyse()["operations"] == 6 + 2 + 4 * 37 + 3 + 1
    assert vit_graph(spec, "w8a8", 2520).analyse()["operations"] == 6 + 2 + 4 * 37 + 3 + 2
    assert vit_graph(spec, "w4", 2520).analyse()["operations"] == 6 + 2 + 4 * 37 + 3 + 1
    no_clip = VitSpec(layers=4, hidden=256, heads=4, head_dim=64, mlp=1024, pos_rows=10240, clip=False)
    assert vit_graph(no_clip, "fp", 2520).analyse()["operations"] == 6 + 2 + 4 * (37 - 14) + 3 + 1
    assert vit_graph(spec, "fp", 2520, "per_head").analyse()["operations"] == 6 + 2 + 4 * (37 - 3 + 3 * 4 + 1) + 3 + 1


def test_quantized_formats_change_weights_and_linear_tensors_only():
    """At a fixed size, the formats differ in the weight bytes and in the tensors around the linears: the activation peak
    (the float attention) is the same in every format of Google's scheme."""
    spec = VitSpec(layers=2, hidden=384, heads=6, head_dim=64, mlp=1536, pos_rows=10240)
    r = {p: student_memory(spec, p, 2520) for p in ("fp", "w8a8", "w4a8", "w2a8", "w8", "w4", "w2")}
    assert r["fp"]["weight_bytes"] > r["w8"]["weight_bytes"] > r["w4"]["weight_bytes"] > r["w2"]["weight_bytes"]
    assert r["w8"]["weight_bytes"] - r["w8a8"]["weight_bytes"] == 7 * 2 * 4 * 2  # the clip bounds weight-only keeps
    assert len({x["peak_bytes"] for x in r.values()}) == 1
    lin = [x for x in r["w8a8"]["rows"] if x["op"] == "layers.0.mlp.up_proj"][0]
    assert lin["input_bytes"] == 2520 * 384 and lin["output_bytes"] == 2520 * 1536  # int8 in, int8 out


def test_teacher_tower_bytes_are_googles():
    """The graph of Gemma 4 E2B's own vision tower (16 x 768): its weights are, byte for byte, Google's bf16 tower (with
    its 448 bf16 clip bounds) and Google's W8A8 tower (safetensors headers of the two checkpoints, tests/test_memory.py)."""
    from test_memory import E2B_VISION, GOOGLE_BF16_TOWER, GOOGLE_W8A8_TOWER
    from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

    from onboard_vlm.memory_model import spec_from_vision_config

    spec = spec_from_vision_config(Gemma4VisionConfig(**E2B_VISION))
    assert spec == VitSpec(layers=16, hidden=768, heads=12, head_dim=64, mlp=3072, pos_rows=10240)
    assert student_memory(spec, "fp", 2520)["weight_bytes"] == GOOGLE_BF16_TOWER
    assert student_memory(spec, "w8a8", 2520)["weight_bytes"] == GOOGLE_W8A8_TOWER


def test_specs_from_config_and_teacher():
    """An export's config gives the built student's architecture; the teacher's config the full-size student's."""
    from onboard_vlm.memory_model import spec_from_config, teacher_spec

    tiny = {"vision_hidden": 48, "vision_layers": 3}
    cfg = {"name": "gemma4_shrink", "num_hidden_layers": 2, "hidden_size": 24, "out_dim": 48, "tiny": tiny, "quant": "w4a8", "init": "teacher"}
    assert spec_from_config(cfg) == spec_from_student(_student(2, 24))
    assert teacher_spec(cfg) == spec_from_student(_student(3, 48))
    with pytest.raises(ValueError, match="gemma4_shrink"):
        spec_from_config({"name": "timm_spatial"})


def test_memory_table_script(tmp_path):
    """scripts/memory_table.py: every size x precision x attention x budget, consistent with the model; the per-operation
    tables sum to the rows."""
    import csv
    import json
    import os
    import subprocess
    import sys

    from onboard_vlm.memory_model import spec_from_config

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "mm"
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "memory_table.py"), "--tiny", "--depths", "1,3", "--widths", "24,48",
                        "--budgets", "70,280", "--precisions", "fp,w8a8,w4,w2a4", "--ops", "--out", str(out)], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    rows = json.load(open(f"{out}.json"))["rows"]
    assert len(rows) == 2 * 2 * 4 * 3 * 2
    tiny = {"vision_hidden": 48, "vision_layers": 3}
    for x in rows:
        spec = spec_from_config({"name": "gemma4_shrink", "num_hidden_layers": x["layers"], "hidden_size": x["width"], "out_dim": 48, "tiny": tiny})
        want = student_memory(spec, x["precision"], max_patches(x["token_budget"]), x["attention"])
        assert (x["peak_bytes"], x["weight_bytes"], x["params"], x["macs"]) == (want["peak_bytes"], want["weight_bytes"], want["parameters"], want["macs"])
        assert x["resident_peak_bytes"] == x["peak_activation_bytes"] + x["weight_bytes"] + x["constant_bytes"]
        ops = list(csv.DictReader(open(out.parent / "mm_ops" / f"{x['layers']}x{x['width']}_{x['precision']}_{x['attention']}_{x['token_budget']}.csv")))
        assert len(ops) == x["operations"] and max(int(o["allocated_bytes"]) for o in ops) == x["peak_bytes"]
        assert all(int(o["allocated_bytes"]) == sum(int(o[k]) for k in ("input_bytes", "output_bytes", "held_bytes", "weight_bytes")) for o in ops)
    md = open(f"{out}.md").read()
    assert "| 3x48 (teacher) |" in md and "## Peak memory allocated (MiB): 280 tokens (2520 patches), attention fused" in md


# ---------------------------------------------------------------------------------- the workbook (memory_workbook.py)
def _workbook_module():
    import os
    import sys

    scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
    sys.path.insert(0, scripts)
    try:
        import memory_workbook
    finally:
        sys.path.remove(scripts)
    return memory_workbook


@pytest.mark.parametrize("attention", ["unfused", "fused"])
@pytest.mark.parametrize("prec", ["fp", "w8a8", "w4", "w2a8"])
def test_workbook_expressions_are_the_graph(prec, attention):
    """Every dimension, bit width, byte count and MAC count of the workbook is an expression of its inputs that gives the
    graph's own value, at the student's sizes and at the probe's (``symbolic`` raises otherwise)."""
    mw = _workbook_module()
    spec = VitSpec(layers=2, hidden=48, heads=2, head_dim=24, mlp=192, pos_rows=10240, out_dim=96)
    g, tensors, ops = mw.symbolic(spec, prec, 54, attention)
    assert [t["name"] for t in tensors] == list(g.buffers) and [o["op"].name for o in ops] == [o.name for o in g.ops]
    assert {t["bits"] for t in tensors} <= {"=" + b for b in mw.PROBE_BITS.values()}
    with pytest.raises(ValueError, match="per_head"):  # its operations depend on the number of heads
        mw.symbolic(spec, prec, 54, "per_head")


def test_workbook_layout(tmp_path):
    """The workbook's sheets list the graph's operations in order, with the memory model's values to check against and
    the DroNet sheet's numbers next to its networks (the values themselves are computed by Excel / LibreOffice)."""
    from openpyxl import Workbook, load_workbook

    mw = _workbook_module()
    spec = VitSpec(layers=2, hidden=48, heads=2, head_dim=24, mlp=192, pos_rows=10240, out_dim=96)
    wb = Workbook()
    g, tensors, ops = mw.symbolic(spec, "w8a8", 54, "unfused")
    sheets = [mw.Sheet(wb.create_sheet(n)) for n in ("q ops", "q tensors", "q op IO")]
    res = mw.write_graph("q", "", g, tensors, ops, *sheets, 1, 1, 1)
    d, dt, dops = mw.literal(dronet_graph(True))
    s = mw.Sheet(wb.create_sheet("DroNet bypass"))
    mw.write_graph("d", "", d, dt, dops, s, s, s, 1, 40, 80, reference=mw.DRONET[True])
    wb.save(tmp_path / "m.xlsx")
    wb = load_workbook(tmp_path / "m.xlsx")
    ws, r0 = wb["q ops"], res["first_op_row"]
    assert [ws.cell(r0 + k, 2).value for k in range(len(g.ops))] == [o.name for o in g.ops]
    rows = g.analyse("layer")["rows"]
    assert [ws.cell(r0 + k, 22).value for k in range(len(rows))] == [x["allocated_bytes"] for x in rows]
    assert ws.cell(r0, 15).value == f"=L{r0}+N{r0}" and ws.cell(r0, 13).value == f"=L{r0}-J{r0}-K{r0}"
    assert sum(len(o.inputs) + len(o.outputs) + len(o.weights) for o in g.ops) == sum(
        1 for r in wb["q op IO"].iter_rows(min_row=4) if r[0].value is not None)
    sheet = mw.DRONET[True]
    assert [x[5] for x in sheet["rows"]] == [x["allocated_bytes"] for x in d.analyse("layer")["rows"]]
    assert [x[5] for x in mw.DRONET[False]["rows"]] == [x["allocated_bytes"] for x in dronet_graph(False).analyse("layer")["rows"]]
    assert sheet["summary"][10] == sum(x[1] for x in sheet["rows"]) and mw.DRONET[False]["summary"][10] == sum(x[1] for x in mw.DRONET[False]["rows"])
