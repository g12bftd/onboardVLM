"""Quantization (onboard_vlm/quant): formats and Google's tensor layout, Brevitas against Google's executor (bit-exact,
layer by layer and whole towers), PTQ methods, exports, QAT from an export, Google's W8A8 teacher, configs.
Calibration data and scripts/ptq.py: tests/test_ptq.py."""

import copy
import json
import os
import subprocess
import sys

import pytest
import torch
from conftest import QUANT_STUDENT as STUDENT
from conftest import DEVICES, patches, set_clip_ranges
from safetensors.torch import load_file, save_file

from onboard_vlm.quant import FORMATS, get_format, weight_bytes
from onboard_vlm.quant import brevitas_quant as bq
from onboard_vlm.quant.exact import exact_fp32, run_in_exact_fp32
from onboard_vlm.quant.formats import clipped_linears, int_range, logical_parameters, pack_weight, unpack_weight
from onboard_vlm.quant.google import CLIP_BUFFERS, check_executor, load_google_vision_tower, restore_mismatched, to_executor
from onboard_vlm.quant.ptq import methods_for, needs_data, parse_method, quantize_student, round_float_rest, student_tokens, verify_export

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tower(tiny_cfg, bounds=True):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    t = Gemma4VisionModel(copy.deepcopy(tiny_cfg.vision_config)).eval()
    if bounds:
        set_clip_ranges(t)
    return t


def _run_tower(m, b):
    return m(pixel_values=b[0], pixel_position_ids=b[1])


# ---------------------------------------------------------------------------------------------- formats, layout
def test_formats_and_methods():
    assert [(get_format(f).weight_bits, get_format(f).quantizes_activations) for f in FORMATS] == \
        [(8, True), (4, True), (2, True), (8, False), (4, False), (2, False)]
    assert all(get_format(f).head_bits == 8 for f in FORMATS)
    for bad in ("w3a8", "w8a4", "int8", "w8a8qat"):
        with pytest.raises(ValueError, match="unknown quantization format"):
            get_format(bad)
    assert int_range(8) == (-128, 127) and int_range(4) == (-8, 7) and int_range(2) == (-2, 1)
    a8, w4 = get_format("w4a8"), get_format("w4")
    assert parse_method("qronos-mse", a8) == ("qronos", "mse") and parse_method("gptq", w4) == ("gptq", None)
    for bad, f in (("gptq", a8), ("gptq-pct", w4), ("awq-pct", a8), ("gptq-p99", a8), ("rtn-pct-x", a8)):
        with pytest.raises(ValueError):
            parse_method(bad, f)
    assert methods_for(w4, ["gptq-pct", "gptq-clip", "rtn-clip"]) == ["gptq", "rtn"]  # weight-only: the weight part, once
    assert methods_for(a8, ["gptq-pct", "rtn-clip", "gptq-pct"]) == ["gptq-pct", "rtn-clip"]
    with pytest.raises(ValueError):
        methods_for(a8, ["gptq"])
    w8a8 = get_format("w8a8")
    assert not needs_data(w8a8, "rtn-clip", has_head=False)  # Gemma 4's clip ranges: no data
    assert needs_data(w8a8, "rtn-clip", has_head=True)  # the head's input has no clip range
    assert needs_data(a8, "rtn-pct", False) and needs_data(w4, "gptq", False) and not needs_data(w4, "mse", True)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("width", [1, 3, 7, 16, 37])
def test_packing_is_transformers_layout(bits, width):
    """Our packing is the inverse of transformers' unpacking (the executor's), at every width (partial last bytes),
    and transformers' QuantizedLinear dequantizes exactly ``integers * scale``."""
    from transformers.integrations.gemma_quant import QuantizedLinear

    lo, hi = int_range(bits)
    q = torch.randint(lo, hi + 1, (5, width), dtype=torch.int8)
    q[0, 0], q[-1, -1] = lo, hi
    stored = pack_weight(q, bits)
    assert stored.dtype == (torch.int8 if bits == 8 else torch.uint8) and stored.shape == (5, (width * bits + 7) // 8)
    assert torch.equal(unpack_weight(stored, bits, width), q)
    assert torch.equal(pack_weight(q.float(), bits), stored)
    lin = QuantizedLinear(width, 5, bias=False, num_bits=bits)
    assert lin.weight.shape == stored.shape and lin.weight.dtype == stored.dtype  # the storage transformers allocates
    s = torch.rand(5, 1) + 0.1
    lin.load_state_dict({"weight": stored, "weight_scale": s, "input_activation_scale": torch.tensor(0.0), "output_activation_scale": torch.tensor(0.0)})
    assert torch.equal(lin._dequantize_weights(), q.float() * s)
    with pytest.raises(ValueError, match="must lie in"):
        pack_weight(torch.full((2, 3), hi + 1), bits)
    with pytest.raises(ValueError, match="not integers"):
        pack_weight(torch.full((2, 3), 0.5), bits)


def test_exact_fp32_context_restores_settings():
    mm, conv = torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with exact_fp32():
            assert not torch.is_autocast_enabled("cpu") and torch.backends.cuda.matmul.fp32_precision == "ieee"
            assert (torch.randn(3, 4) @ torch.randn(4, 2)).dtype == torch.float32
        assert torch.is_autocast_enabled("cpu")
    assert (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision) == (mm, conv)


# ---------------------------------------------------------------------------------------------- Brevitas == Google's executor
CASES = [(f, w, a) for f in FORMATS for w in bq.WEIGHT_SCALES for a in (bq.ACT_CALIBRATIONS if f.endswith("a8") else (None,))]


@pytest.mark.parametrize("fmt,wscale,act", CASES)
def test_brevitas_model_and_googles_executor_are_identical(tiny_cfg, fmt, wscale, act):
    """For every format, weight scale and activation calibration: the tower Brevitas quantizes and the export of it
    loaded into transformers' QuantizedLinear give identical outputs, layer by layer (also with Brevitas under bf16
    autocast, as in bf16-mixed QAT) and for the whole tower, in exact fp32."""
    tower = _tower(tiny_cfg)
    round_float_rest(tower)
    executor = copy.deepcopy(tower)
    clip = {f"{n}.linear": (bq.clip_scale(w, "input"), bq.clip_scale(w, "output")) for n, w in clipped_linears(tower)}
    absmax = {f"{n}.linear": w.linear.weight.detach().abs().amax(1, keepdim=True) for n, w in clipped_linears(tower)}
    batches = [patches(i) for i in range(3)]
    with exact_fp32():
        assert len(bq.quantize_model(tower, fmt, wscale, act or "clip")) == 7 * 3
        bq.init_weight_scales(tower)
        if act == "clip":
            assert bq.set_clip_scales(tower) == 2 * 7 * 3
        elif act is not None:
            rep = bq.calibrate_activations(tower, batches, _run_tower)
            assert rep["batches"] == 3 and rep["activation_scales"] == 2 * 7 * 3
        bq.finalize(tower, fmt)
    if act is None:  # weight-only: the float clip stays, and its bounds are exported (the model differs by its weights alone)
        assert all(w.use_clipped_linears and all(hasattr(w, b) for b in CLIP_BUFFERS) for _, w in clipped_linears(tower))
    else:  # the int8 grid replaces it, as in Google's W8A8 tower
        assert not any(w.use_clipped_linears or hasattr(w, "input_min") for _, w in clipped_linears(tower))
    tensors = bq.export_tensors(tower)
    assert all((f"{n}.{b}" in tensors) == (act is None) for n, _ in clipped_linears(tower) for b in CLIP_BUFFERS)
    bits = get_format(fmt).weight_bits
    for n, (s_in, s_out) in clip.items():
        assert tensors[f"{n}.weight"].dtype == (torch.int8 if bits == 8 else torch.uint8)
        a_in, a_out = float(tensors[f"{n}.input_activation_scale"]), float(tensors[f"{n}.output_activation_scale"])
        if act is None:
            assert a_in == a_out == 0.0  # weight-only: "not quantized" in Google's executor
        elif act == "clip":
            assert (a_in, a_out) == (float(torch.tensor(s_in)), float(torch.tensor(s_out)))  # Google's rule, exactly
        else:
            assert 0 < a_in <= float(torch.tensor(s_in)) and 0 < a_out <= float(torch.tensor(s_out))  # capped at the clip scale
        if wscale == "absmax":  # rtn: max |w| / (2^(b-1) - 1)
            torch.testing.assert_close(tensors[f"{n}.weight_scale"], absmax[n] / int_range(bits)[1], rtol=1e-6, atol=0)
    assert to_executor(executor, fmt) == list(clip)
    executor.load_state_dict(tensors, strict=True)
    assert check_executor(executor) == 7 * 3
    # layer by layer, on inputs that saturate part of the int8 range
    for n, q in bq.fake_quant_linears(tower):
        e = executor.get_submodule(n)
        x = torch.randn(4, 7, q.in_features) * 4
        with torch.no_grad():
            with exact_fp32():
                want = e(x)
            assert torch.equal(q(x), want)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert torch.equal(q(x), want)
    for b in [*batches, patches(7, 144, 96)]:  # whole tower: calibration images and a held-out one
        with torch.no_grad(), exact_fp32():
            assert torch.equal(_run_tower(executor, b).last_hidden_state, _run_tower(tower, b).last_hidden_state)


def test_quantization_needs_clip_ranges_or_data(tiny_cfg):
    t = _tower(tiny_cfg, bounds=False)
    bq.quantize_model(t, "w8a8", "absmax", "clip")
    bq.init_weight_scales(t)
    with pytest.raises(ValueError, match="finite clip range"):
        bq.set_clip_scales(t)
    with pytest.raises(RuntimeError, match="calibrate first"):
        bq.export_tensors(t)


def test_run_in_exact_fp32(tiny_cfg):
    """A tower inside a bf16 model: fp32 tensors, fp32 compute, outputs in the model's dtype."""
    t = _tower(tiny_cfg)
    pv, pos = patches(0)
    r = copy.deepcopy(t)
    run_in_exact_fp32(r, torch.bfloat16)
    assert r.exact_fp32 and {p.dtype for p in r.parameters()} == {torch.float32}
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        got = r(pixel_values=pv.bfloat16(), pixel_position_ids=pos).last_hidden_state
    with torch.no_grad(), exact_fp32():
        want = t(pixel_values=pv.bfloat16().float(), pixel_position_ids=pos).last_hidden_state
    assert got.dtype == torch.bfloat16 and torch.equal(got, want.bfloat16())


# ---------------------------------------------------------------------------------------------- PTQ of a student
PTQ_CASES = [("w8a8", "rtn-clip"), ("w8a8", "mse-mse"), ("w4a8", "gptq-pct"), ("w4a8", "qronos-clip"), ("w2a8", "mse-max"),
             ("w8", "rtn"), ("w4", "gptq"), ("w2", "qronos")]


@pytest.fixture(scope="module")
def float_student():
    from onboard_vlm.registry import build_student
    from onboard_vlm.teachers import gemma4

    orig = gemma4.Gemma4Teacher.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        set_clip_ranges(self.vision_tower)

    gemma4.Gemma4Teacher.__init__ = init
    try:
        torch.manual_seed(0)
        return build_student(STUDENT)
    finally:
        gemma4.Gemma4Teacher.__init__ = orig


@pytest.fixture(scope="module")
def ptq_exports(float_student, tmp_path_factory):
    """Every PTQ case of the float student, exported (the Brevitas model, its export and the float reference)."""
    from onboard_vlm.students.io import save_student

    batches = [patches(i) for i in range(4)]
    ref = copy.deepcopy(float_student)
    round_float_rest(ref)
    out = {}
    for fmt, method in PTQ_CASES:
        s = copy.deepcopy(float_student)
        report = quantize_student(s, fmt, method, batches, "cpu")
        d = tmp_path_factory.mktemp(f"{fmt}-{method}")
        save_student(str(d), s, {**STUDENT, "quant": fmt})
        out[(fmt, method)] = (s, str(d), report)
    return out, ref, batches


@pytest.mark.parametrize("fmt,method", PTQ_CASES)
def test_ptq_export_is_the_quantized_model(ptq_exports, float_student, fmt, method):
    """The export, loaded as evaluation loads it (Google's executor), computes exactly what the Brevitas model computes;
    its bytes are the format's; re-saving it gives the same tensors; casts keep fp32 and set the output dtype."""
    from onboard_vlm.students.io import load_student, save_student

    exports, ref, batches = ptq_exports
    s, d, report = exports[(fmt, method)]
    assert report["format"] == fmt and report["quantized_linears"] == 2 * 7 + 1  # the encoder's linears and the head
    r, cfg = load_student(d)
    assert cfg["quant"] == fmt and cfg["quant_exec"] == "google"
    assert "load_teacher_weights" not in json.load(open(os.path.join(d, "student_config.json")))
    assert sum(type(m).__name__ == "QuantizedLinear" for m in r.modules()) == 15 and not bq.fake_quant_linears(r)
    check = verify_export(s, r, ref, [*batches, patches(9, 48, 192)])
    assert check["ok"] and check["exactly_equal_fraction"] == 1.0 and check["executor_vs_brevitas_relative_mse"] == 0.0
    assert 0 < check["quantized_vs_float_relative_mse_on_these_images"] < float("inf")
    t = load_file(os.path.join(d, "student.safetensors"))
    stats = json.load(open(os.path.join(d, "student_stats.json")))
    assert stats["quant"] == fmt and stats["deployed_bytes"] == sum(v.numel() * v.element_size() for v in t.values()) == weight_bytes(float_student, fmt)
    assert stats["parameters"] == logical_parameters(r) == sum(p.numel() for p in float_student.parameters())
    a8 = get_format(fmt).quantizes_activations
    k = "encoder.encoder.layers.1.mlp.down_proj.linear"
    assert t[f"{k}.weight"].dtype == (torch.int8 if fmt.startswith("w8") else torch.uint8) and t["head.weight"].dtype == torch.int8  # 8-bit head
    assert (float(t[f"{k}.input_activation_scale"]) > 0) == a8 and (float(t["head.input_activation_scale"]) > 0) == a8
    assert float(t["head.output_activation_scale"]) == 0.0  # the head's output feeds the floating-point embed_vision
    # a8: the int8 grid replaces the clip ranges (Google's tower); weight-only: the float clip stays, its bounds exported
    clips = [n for n in t if n.endswith(CLIP_BUFFERS)]
    assert (not clips) if a8 else len(clips) == 4 * 7 * 2 and all(t[n].dtype == torch.bfloat16 for n in clips)
    assert all(w.use_clipped_linears != a8 for _, w in clipped_linears(r))
    qn = tuple(f"{n}." for n, m in r.named_modules() if type(m).__name__ == "QuantizedLinear")
    for n, v in t.items():  # Google's layout: integers and fp32 scales in the quantized linears, bf16 elsewhere
        if n.startswith(qn):
            assert v.dtype in ((torch.int8, torch.uint8) if n.endswith(".weight") else (torch.float32,)), n
        else:
            assert not v.is_floating_point() or v.dtype == torch.bfloat16, n
    save_student(d + "-again", r, {k2: v for k2, v in cfg.items() if k2 not in ("quant_exec", "load_teacher_weights")})
    again = load_file(os.path.join(d + "-again", "student.safetensors"))
    assert again.keys() == t.keys() and all(torch.equal(again[n], t[n]) for n in t)
    pv, pos = batches[0]
    with torch.no_grad():
        y = r(pixel_values=pv, pixel_position_ids=pos).tokens
        b = copy.deepcopy(r).to(torch.bfloat16)  # as grafted into the bf16 VLM
        assert {p.dtype for p in b.parameters() if p.is_floating_point()} == {torch.float32}
        with torch.autocast("cpu", dtype=torch.bfloat16):
            yb = b(pixel_values=pv.bfloat16(), pixel_position_ids=pos).tokens
        y16 = r(pixel_values=pv.bfloat16().float(), pixel_position_ids=pos).tokens
    assert yb.dtype == torch.bfloat16 and torch.equal(yb, y16.bfloat16()) and torch.isfinite(y).all()


@pytest.mark.parametrize("device", DEVICES)
def test_load_student_puts_the_student_on_map_location(ptq_exports, float_student, tmp_path, device):
    """``load_student(d, map_location=device)``: the student on ``device`` (every parameter and buffer, the RoPE tables
    its build computes included), floating point and every quantized export, computing there what it computes on the
    CPU. (``load_state_dict`` alone copies into the module built on the CPU: PTQ's export check then ran the export on
    the CPU with the images on the GPU.)"""
    from onboard_vlm.students.io import load_student, save_student

    exports, _, batches = ptq_exports
    save_student(str(tmp_path / "float"), float_student, STUDENT)
    for d in [str(tmp_path / "float"), *(d for _, d, _ in exports.values())]:
        cpu, _ = load_student(d)
        m, _ = load_student(d, map_location=device)
        assert {t.device.type for t in [*m.parameters(), *m.buffers()]} == {torch.device(device).type}, d
        with torch.no_grad(), exact_fp32():
            for pv, pos in batches[:2]:
                want = student_tokens(cpu, (pv, pos)).float()
                got = student_tokens(m, (pv.to(device), pos.to(device))).float().cpu()
                rel = float(((got - want) ** 2).sum() / (want**2).sum())
                assert rel <= 1e-6, (d, rel)  # verify_export's tolerance: a GPU kernel may round across a level boundary


def test_ptq_methods(ptq_exports, float_student):
    """GPTQ / Qronos keep the MSE scales and change the integers (fewer output errors on their calibration images);
    the reports say what was done."""
    from onboard_vlm.quant.ptq import student_tokens

    exports, ref, batches = ptq_exports
    rtn, mse = exports[("w8a8", "rtn-clip")][2], exports[("w8a8", "mse-mse")][2]
    assert (rtn["weights"], rtn["weight_scale"], rtn["activations"]) == ("rtn", "absmax", "clip") and mse["weight_scale"] == "mse"
    assert rtn["clip_scales"] == 2 * 7 * 2 and rtn["calibration"]["activation_scales"] == 2 * 7 * 2 + 1  # + the head's input (pct)
    # GPTQ / Qronos: per layer, (q, k, v), o, (gate, up), down, and the head
    assert exports[("w4", "gptq")][2]["optimisation"] == {"method": "gptq", "layer_groups": 2 * 4 + 1}
    assert exports[("w2", "qronos")][2]["optimisation"] == {"method": "qronos", "layer_groups": 2 * 4 + 1}
    for fmt, method in (("w4", "gptq"), ("w2", "qronos")):
        plain = copy.deepcopy(float_student)
        quantize_student(plain, fmt, "mse", None, "cpu")
        a, b = bq.export_tensors(plain), load_file(os.path.join(exports[(fmt, method)][1], "student.safetensors"))
        scales = [n for n in a if n.endswith(".weight_scale")]
        assert len(scales) == 15 and all(torch.equal(a[n], b[n]) for n in scales)  # the same (MSE) scales
        assert sum(not torch.equal(a[n[: -len("_scale")]], b[n[: -len("_scale")]]) for n in scales) == 15  # other integers
        with torch.no_grad(), exact_fp32():
            err = [sum(float(((student_tokens(m, x) - student_tokens(ref, x)) ** 2).sum()) for x in batches) for m in (plain, exports[(fmt, method)][0])]
        assert err[1] < err[0]
    with pytest.raises(ValueError, match="needs calibration images"):
        quantize_student(copy.deepcopy(float_student), "w4a8", "gptq-pct", None, "cpu")
    with pytest.raises(ValueError):
        quantize_student(copy.deepcopy(float_student), "w4", "gptq-pct", None, "cpu")


def test_quantized_student_construction_errors(float_student, tmp_path):
    from onboard_vlm.registry import build_student

    with pytest.raises(ValueError, match="quant must be"):
        build_student({**STUDENT, "quant": "w8a8qat"})
    with pytest.raises(ValueError, match="quant_init"):
        build_student({**STUDENT, "quant": "w8a8"})  # QAT starts from a quantized export
    with pytest.raises(ValueError, match="share_every"):
        build_student({**STUDENT, "quant": "w8a8", "share_every": 2})
    from onboard_vlm.students.io import save_student

    with pytest.raises(ValueError, match="floating point"):
        save_student(str(tmp_path / "x"), float_student, {**STUDENT, "quant": "w8a8"})


# ---------------------------------------------------------------------------------------------- QAT from an export
@pytest.mark.parametrize("fmt,method", PTQ_CASES)
def test_qat_starts_from_the_export(ptq_exports, fmt, method):
    """A QAT student initialised from a PTQ export computes exactly what the export computes, and exports it back."""
    from onboard_vlm.registry import build_student
    from onboard_vlm.students.io import load_student

    exports, _, batches = ptq_exports
    _, d, _ = exports[(fmt, method)]
    r, _ = load_student(d)
    q = build_student({**STUDENT, "quant": fmt, "quant_init": d, "quant_weight_scale": "fixed"})
    assert len(bq.fake_quant_linears(q)) == 15 and all(p.requires_grad for n, p in q.named_parameters() if n.endswith("linear.weight"))
    assert not [n for n, p in q.named_parameters() if p.requires_grad and "_quant." in n]  # scales are not trained
    with torch.no_grad(), exact_fp32():
        for b in batches:
            assert torch.equal(q(pixel_values=b[0], pixel_position_ids=b[1]).tokens, r(pixel_values=b[0], pixel_position_ids=b[1]).tokens)
    t, back = load_file(os.path.join(d, "student.safetensors")), bq.export_tensors(q)
    assert back.keys() == t.keys() and all(torch.equal(back[n], t[n]) for n in t)
    with pytest.raises(ValueError, match="export"):
        build_student({**STUDENT, "quant": "w2a8" if fmt != "w2a8" else "w8a8", "quant_init": d})


@pytest.mark.parametrize("precision,scale", [("32-true", "fixed"), ("bf16-mixed", "dynamic")])
def test_qat_trains_with_the_quantized_teacher(ptq_exports, tiny_cfg, tmp_path, precision, scale):
    """W8A8 teacher (Google's format) -> W4A8 student by QAT from its PTQ export: a few steps, then an export in
    Google's layout that loads into the executor."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader

    from onboard_vlm.data.collator import DualViewCollator
    from onboard_vlm.data.datasets import SyntheticVQADataset
    from onboard_vlm.students.io import load_student
    from onboard_vlm.tasks import EmbeddingDistillationTask

    exports, _, _ = ptq_exports
    d = exports[("w4a8", "gptq-pct")][1]
    tiny = {"vision_hidden": 48, "vision_layers": 3}
    _google_file(_tower(tiny_cfg), tmp_path / "g.safetensors")
    hp = {"teacher": {"name": "gemma4", "tiny": tiny, "dtype": "float32", "quant": "google_w8a8", "quant_path": str(tmp_path / "g.safetensors")},
          "student": {**STUDENT, "tiny": tiny, "quant": "w4a8", "quant_init": d, "quant_weight_scale": scale},
          "criterion": [{"name": "token_feature", "metric": "mse", "normalize": "none"}], "layer_map": {}, "cache_root": None}
    task = EmbeddingDistillationTask(hp, optimizer={"lr": 1e-3, "weight_decay": 0.0})
    before = {n: p.clone() for n, p in task.student.named_parameters()}
    dl = DataLoader(SyntheticVQADataset(8), batch_size=4, collate_fn=DualViewCollator([70], train=True))
    pl.Trainer(max_steps=3, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
               num_sanity_val_steps=0, precision=precision).fit(task, dl)
    assert task.teacher.quant == "google_w8a8"
    k = "encoder.encoder.layers.0.self_attn.q_proj.linear.weight"
    after = dict(task.student.named_parameters())
    assert not torch.equal(before[k], after[k]) and torch.isfinite(after[k]).all()  # gradients reach the quantized weights
    task.export(str(tmp_path / "e"))
    s, cfg = load_student(str(tmp_path / "e"))
    assert cfg["quant"] == "w4a8" and "quant_init" not in json.load(open(tmp_path / "e" / "student_config.json"))
    assert load_file(str(tmp_path / "e" / "student.safetensors"))[k].dtype == torch.uint8


# ---------------------------------------------------------------------------------------------- Google's W8A8 teacher
def _google_file(tower, path, scale_div=90.0):
    """``tower`` written in Google's mobile format (int8 linears, fp32 scales from its clip ranges, bf16 rest), as
    model.vision_tower.*."""
    wrappers, out = dict(clipped_linears(tower)), {}
    for k, v in tower.state_dict().items():
        mod, leaf = k.rsplit(".", 1)
        if mod in wrappers and leaf in CLIP_BUFFERS:
            continue
        if leaf == "weight" and mod.endswith(".linear") and mod[: -len(".linear")] in wrappers:
            w = wrappers[mod[: -len(".linear")]]
            s = v.abs().amax(1, keepdim=True) / scale_div
            out[f"model.vision_tower.{k}"] = torch.round(v / s).to(torch.int8)
            out[f"model.vision_tower.{mod}.weight_scale"] = s.float()
            for side in ("input", "output"):
                out[f"model.vision_tower.{mod}.{side}_activation_scale"] = torch.tensor(bq.clip_scale(w, side), dtype=torch.float32)
        else:
            out[f"model.vision_tower.{k}"] = v.to(torch.bfloat16)
    save_file({k: v.contiguous() for k, v in out.items()}, str(path))
    return out


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_google_teacher_is_transformers_quantized_tower(tiny_cfg, tmp_path, dtype):
    """Our W8A8 teacher == the tower with transformers' QuantizedLinear loaded from the same file, in exact fp32
    (handed over in the teacher's dtype)."""
    from transformers.integrations.gemma_quant import QuantizedLinear

    from onboard_vlm.interfaces import TeacherInputs
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher

    src = _tower(tiny_cfg)
    g = _google_file(src, tmp_path / "model.safetensors")
    teacher = Gemma4Teacher(config=copy.deepcopy(tiny_cfg), load="vision", dtype=dtype, quant="google_w8a8", quant_path=str(tmp_path / "model.safetensors"))
    assert teacher.quant == "google_w8a8" and teacher.quant_source == str(tmp_path / "model.safetensors")
    assert {p.dtype for p in teacher.vision_tower.parameters() if p.is_floating_point()} == {torch.float32}
    ref = copy.deepcopy(src)
    for name, w in clipped_linears(ref):
        k = f"model.vision_tower.{name}.linear."
        q = QuantizedLinear(w.linear.in_features, w.linear.out_features, bias=False, num_bits=8)
        q.load_state_dict({a: g[k + a] for a in ("weight", "weight_scale", "input_activation_scale", "output_activation_scale")})
        w.linear, w.use_clipped_linears = q, False
    with torch.no_grad():  # the floating-point tensors from Google's file (bf16)
        for n, p in ref.named_parameters():
            if "linear" not in n:
                p.copy_(g[f"model.vision_tower.{n}"].float())
    for seed in range(2):
        pv, pos = patches(seed)
        got = teacher.encode_vision(TeacherInputs(pv, pos, [pv.shape[1] // 9])).tokens
        with torch.no_grad(), exact_fp32():
            want = ref(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
        assert got.dtype == getattr(torch, dtype) and torch.equal(got, want.to(got.dtype))
    with pytest.raises(ValueError, match="quant_path"):
        Gemma4Teacher(config=copy.deepcopy(tiny_cfg), load="vision", quant="google_w8a8")


def test_google_loader_checks_the_file(tiny_cfg, tmp_path):
    g = _google_file(_tower(tiny_cfg), tmp_path / "a.safetensors")
    del g["model.vision_tower.encoder.layers.0.mlp.up_proj.linear.input_activation_scale"]
    save_file(g, str(tmp_path / "b.safetensors"))
    with pytest.raises(ValueError, match="missing"):
        load_google_vision_tower(_tower(tiny_cfg), "x", path=str(tmp_path / "b.safetensors"))
    g = _google_file(_tower(tiny_cfg), tmp_path / "a.safetensors")
    g["model.vision_tower.encoder.extra"] = torch.zeros(1)
    save_file(g, str(tmp_path / "c.safetensors"))
    with pytest.raises(ValueError, match="unexpected"):
        load_google_vision_tower(_tower(tiny_cfg), "x", path=str(tmp_path / "c.safetensors"))
    with pytest.raises(ValueError, match="mobile checkpoints"):
        load_google_vision_tower(_tower(tiny_cfg), "google/gemma-4-E2B")
    assert load_google_vision_tower(_tower(tiny_cfg), "x", path=str(tmp_path / "a.safetensors"))["int8_linears"] == 21


def test_restore_mismatched_puts_googles_block_scale_back():
    """transformers re-creates a quantized embedding's scale as [rows, 1]; Google's per-layer embedding stores [rows, layers]."""

    class Emb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding_dim = 12
            self.embedding_scale = torch.nn.Parameter(torch.ones(5, 1))

    m = torch.nn.Module()
    m.add_module("per_layer", Emb())
    ckpt = {"per_layer.embedding_scale": torch.arange(15.0).reshape(5, 3)}
    fixed = restore_mismatched(m, {("per_layer.embedding_scale", torch.Size([5, 3]), torch.Size([5, 1]))}, ckpt.__getitem__)
    assert fixed == ["per_layer.embedding_scale"] and torch.equal(m.per_layer.embedding_scale, ckpt["per_layer.embedding_scale"])
    assert not m.per_layer.embedding_scale.requires_grad
    with pytest.raises(ValueError, match="not a quantized embedding"):
        restore_mismatched(m, [("lm_head.weight", torch.Size([2, 2]), torch.Size([2, 3]))], ckpt.__getitem__)
    ckpt["per_layer.embedding_scale"] = torch.ones(5, 5)  # 12 columns are not 5 blocks
    with pytest.raises(ValueError, match="block-wise"):
        restore_mismatched(m, [("per_layer.embedding_scale", torch.Size([5, 5]), torch.Size([5, 1]))], ckpt.__getitem__)


# ---------------------------------------------------------------------------------------------- configs, evaluation
def test_quantized_teacher_evaluation_arguments(tmp_path):
    base = [sys.executable, os.path.join(ROOT, "scripts", "trajectory_eval.py"), "--evals", "e3,lmms", "--lmms_tasks", "pope",
            "--lmms_python", "dry", "--dry_run"]
    t = subprocess.run(base + ["--run_dir", str(tmp_path / "_teacher_e2b_w8a8"), "--teacher", "--teacher_config", "gemma4_e2b_w8a8"],
                       capture_output=True, text=True, check=True).stdout
    assert "pretrained=google/gemma-4-E2B-it,max_soft_tokens=280,vision_quant=google_w8a8" in t and "lmms_blind" not in t
    t = subprocess.run(base + ["--run_dir", str(tmp_path / "_teacher_e2b"), "--teacher", "--teacher_config", "gemma4_e2b"],
                       capture_output=True, text=True, check=True).stdout
    assert "vision_quant" not in t and "lmms_blind" in t
    (tmp_path / "r" / "step_00000000").mkdir(parents=True)
    t = subprocess.run(base + ["--run_dir", str(tmp_path / "r"), "--teacher_config", "gemma4_e2b_w8a8"], capture_output=True, text=True, check=True).stdout
    assert "pretrained=google/gemma-4-E2B-it,max_soft_tokens=280,student_dir=" in t and "vision_quant" not in t


def test_quant_configs_compose():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from onboard_vlm.quant import QAT_MOBILE

    with initialize_config_dir(config_dir=os.path.join(ROOT, "config"), version_base=None):
        cfg = compose("defaults", overrides=["+experiment=lit/base", "teacher=gemma4_e2b_w8a8", "student.quant=w4a8", "student.quant_init=/x"])
        plain = compose("defaults", overrides=["+experiment=lit/base"])
    c = OmegaConf.to_container(cfg, resolve=True)
    assert c["teacher"]["quant"] == "google_w8a8" and c["teacher"]["model_id"] in QAT_MOBILE
    assert (c["student"]["quant"], c["student"]["quant_init"], c["student"]["quant_exec"], c["student"]["quant_weight_scale"]) == ("w4a8", "/x", "fake", "fixed")
    assert c["experiment_name"].startswith("lit_e2b_it_w8a8_full280_") and c["student"]["model_id"] == "google/gemma-4-E2B-it"
    p = OmegaConf.to_container(plain, resolve=True)
    assert p["student"]["quant"] == "none" and p["student"]["quant_init"] is None


def test_float_paths_do_not_import_brevitas():
    """Float training, exports and evaluation never import Brevitas (only PTQ / QAT do)."""
    code = ("import sys, onboard_vlm.students.io, onboard_vlm.quant, onboard_vlm.students.gemma4_shrink, onboard_vlm.teachers.gemma4, "
            "onboard_vlm.vlm.grafted, onboard_vlm.quant.ptq; sys.exit('brevitas' in sys.modules)")  # quant.ptq imports it lazily too
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
