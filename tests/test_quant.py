"""W8A8 quantization (onboard_vlm/quant.py): exact integer arithmetic, Google's format, the quantized teacher, QAT / PTQ
students, and their plumbing (exports, PTQ script, evaluation arguments)."""

import copy
import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from onboard_vlm.quant import (QMAX, W8A8Linear, activation_scale, check_scales, clipped_linears, deploy_tensors, load_google_w8a8,
                               quantize_linears, w8a8_weight_bytes)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _layer(mode="fixed", out=32, inp=64, s_in=3.0, s_out=8.0):
    q = W8A8Linear(inp, out, mode)
    w = torch.randn(out, inp)
    s = w.abs().amax(1, keepdim=True) / 100
    with torch.no_grad():
        q.weight.copy_(torch.round(w / s) * s)
        if mode == "fixed":
            q.weight_scale.copy_(s)
        q.input_scale.fill_(s_in / QMAX)
        q.output_scale.fill_(s_out / QMAX)
    return q


def test_integer_arithmetic_is_exact():
    """out = clamp(round((q_x @ q_w^T) * s_x * s_w / s_y)) * s_y with the integer product computed exactly."""
    q = _layer()
    x = torch.randn(4, 9, 64) * 1.5
    q_x = torch.clamp(torch.round(x / q.input_scale), -128, 127).to(torch.int64)
    acc = q_x @ q.int_weight().to(torch.int64).T  # exact integer accumulation
    want = torch.clamp(torch.round(acc.double() * q.input_scale.double() * q.weight_scale.double().T / q.output_scale.double()), -128, 127)
    got = q(x) / q.output_scale
    assert torch.equal(got.round(), got) and (got.double() - want).abs().max() <= 1  # on the int8 grid; a rounding tie at most
    assert (got.double() == want).float().mean() > 0.999


def test_matches_transformers_quantized_linear():
    """Google's format as transformers implements it (fp32): identical outputs."""
    gq = pytest.importorskip("transformers.integrations.gemma_quant")
    q = _layer()
    ref = gq.QuantizedLinear(64, 32)
    with torch.no_grad():
        ref.weight.data = q.int_weight()
        ref.weight_scale.copy_(q.weight_scale)
        ref.input_activation_scale.copy_(q.input_scale)
        ref.output_activation_scale.copy_(q.output_scale)
    x = torch.randn(3, 5, 64) * 2
    assert torch.equal(q(x), ref(x))


def test_dtype_casts_move_but_keep_fp32():
    q = _layer()
    x = torch.randn(2, 64)
    b = copy.deepcopy(q).to(torch.bfloat16)
    assert {t.dtype for t in [*b.parameters(), *b.buffers()]} == {torch.float32}
    assert b(x.bfloat16()).dtype == torch.bfloat16 and torch.equal(b(x.bfloat16()).float(), q(x.bfloat16().float()).bfloat16().float())
    h = copy.deepcopy(q).half()
    assert h.weight.dtype == torch.float32 and h.output_scale.dtype == torch.float32
    assert copy.deepcopy(q).double().weight.dtype == torch.float32  # every dtype cast keeps fp32


def test_ste_gradients():
    """Straight-through: dL/dW = g^T x_hat (x_hat: the input on the int8 grid), dL/dx = g W_hat inside the ranges."""
    q = _layer("minmax", s_out=1e4)  # no output saturation
    x = (torch.randn(6, 64) * 1.5).requires_grad_()
    q(x).sum().backward()
    x_hat = torch.clamp(torch.round(x.detach() / q.input_scale), -128, 127) * q.input_scale
    torch.testing.assert_close(q.weight.grad, torch.ones(6, 32).T @ x_hat, rtol=1e-5, atol=1e-4)
    inside = ((x.detach() / q.input_scale) >= -128) & ((x.detach() / q.input_scale) <= 127)
    w_hat = q.int_weight().float() * q.current_weight_scale()
    torch.testing.assert_close(x.grad[inside], (torch.ones(6, 32) @ w_hat)[inside], rtol=1e-5, atol=1e-4)
    assert (x.grad[~inside] == 0).all()


def _tower(tiny_cfg, bounds=True):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

    t = Gemma4VisionModel(copy.deepcopy(tiny_cfg.vision_config)).eval()
    if bounds:
        for i, (_, w) in enumerate(clipped_linears(t)):
            w.input_min.fill_(-2.0 - i % 3), w.input_max.fill_(2.0 + i % 3), w.output_min.fill_(-5.0), w.output_max.fill_(4.0)
    return t


def _inputs():
    from onboard_vlm.geometry import build_teacher_patches

    return build_teacher_patches([torch.rand(3, 96, 144)])


def test_google_activation_scale_rule():
    """Gemma 4's clip ranges are [-128 s, 127 s] (e.g. layer 0 down_proj input [-12.25, 12.1875] in bf16, Google's
    s * 127 = 12.1657): the rule gives Google's scale up to the bf16 rounding of the bounds."""
    assert activation_scale(-12.25, 12.1875) * 127 == pytest.approx(12.1657, rel=4e-3)
    assert activation_scale(-128 * 0.1, 127 * 0.1) == pytest.approx(0.1) and activation_scale(-1, 5) == pytest.approx(5 / 127)


def test_quantize_linears_uses_the_clip_bounds(tiny_cfg):
    t = _tower(tiny_cfg)
    names = set(t.state_dict())
    n = quantize_linears(t)
    assert n == 7 * tiny_cfg.vision_config.num_hidden_layers
    w = dict(clipped_linears(t))["encoder.layers.0.self_attn.k_proj"]
    # the int8 range [-128 s, 127 s] covers the clip range: s = max(|min| / 128, max / 127)
    assert not w.use_clipped_linears and float(w.linear.input_scale) == pytest.approx(3.0 / QMAX) and float(w.linear.output_scale) == pytest.approx(5.0 / 128)
    assert names <= set(t.state_dict())  # the same names (".linear.weight"), plus the scales
    t(pixel_values=_inputs()[0], pixel_position_ids=_inputs()[1])
    with pytest.raises(ValueError, match="finite activation range"):
        quantize_linears(_tower(tiny_cfg, bounds=False))
    u = _tower(tiny_cfg, bounds=False)
    quantize_linears(u, require_ranges=False)  # re-loading an export: the scales come from the checkpoint
    with pytest.raises(ValueError, match="unset scales"):
        check_scales(u)


def _google_file(tower, path, scale_div=90.0):
    """``tower`` written in Google's mobile format (int8 linears + scales, bf16 rest), as model.vision_tower.*."""
    sd, out = tower.state_dict(), {}
    lin = {n for n, _ in clipped_linears(tower)}
    for k, v in sd.items():
        mod = k.rsplit(".", 2)[0]
        if mod in lin and k.endswith((".input_min", ".input_max", ".output_min", ".output_max")):
            continue
        if k.endswith(".linear.weight") and k[: -len(".linear.weight")] in lin:
            s = v.abs().amax(1, keepdim=True) / scale_div
            out[f"model.vision_tower.{k}"] = torch.round(v / s).to(torch.int8)
            out[f"model.vision_tower.{k[:-6]}weight_scale"] = s.float()
            w = dict(clipped_linears(tower))[k[: -len(".linear.weight")]]
            for side in ("input", "output"):
                sc = activation_scale(float(getattr(w, f"{side}_min")), float(getattr(w, f"{side}_max")))
                out[f"model.vision_tower.{k[:-6]}{side}_activation_scale"] = torch.tensor(sc)
        elif "rotary_emb" not in k:
            out[f"model.vision_tower.{k}"] = v.to(torch.bfloat16)
    save_file({k: v.contiguous() for k, v in out.items()}, str(path))
    return out


def test_google_teacher_matches_transformers_implementation(tiny_cfg, tmp_path):
    """Our loader + W8A8Linear == transformers' QuantizedLinear loaded with the same file, on the whole tower."""
    gq = pytest.importorskip("transformers.integrations.gemma_quant")
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher

    src = _tower(tiny_cfg)
    g = _google_file(src, tmp_path / "model.safetensors")
    cfg = copy.deepcopy(tiny_cfg)
    teacher = Gemma4Teacher(config=cfg, load="vision", dtype="float32", quant="google_w8a8", quant_path=str(tmp_path / "model.safetensors"))
    assert teacher.quant == "google_w8a8" and teacher.quant_source == str(tmp_path / "model.safetensors")
    ref = copy.deepcopy(src)
    for name, w in clipped_linears(ref):
        k = f"model.vision_tower.{name}.linear."
        q = gq.QuantizedLinear(w.linear.in_features, w.linear.out_features)
        with torch.no_grad():
            q.weight.data = g[k + "weight"]
            q.weight_scale.copy_(g[k + "weight_scale"])
            q.input_activation_scale.copy_(g[k + "input_activation_scale"])
            q.output_activation_scale.copy_(g[k + "output_activation_scale"])
        w.linear, w.use_clipped_linears = q, False
    with torch.no_grad():  # the floating-point tensors from Google's file (bf16)
        for n, p in ref.named_parameters():
            if f"model.vision_tower.{n}" in g and "linear" not in n:
                p.copy_(g[f"model.vision_tower.{n}"].float())
    pv, pos = _inputs()
    from onboard_vlm.interfaces import TeacherInputs

    got = teacher.encode_vision(TeacherInputs(pv, pos, [int((pos >= 0).all(-1).sum()) // 9]))
    want = ref(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
    torch.testing.assert_close(got.tokens, want, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="quant_path"):
        Gemma4Teacher(config=copy.deepcopy(tiny_cfg), load="vision", quant="google_w8a8")


def test_google_loader_checks_the_file(tiny_cfg, tmp_path):
    g = _google_file(_tower(tiny_cfg), tmp_path / "a.safetensors")
    del g["model.vision_tower.encoder.layers.0.mlp.up_proj.linear.input_activation_scale"]
    save_file(g, str(tmp_path / "b.safetensors"))
    with pytest.raises(ValueError):
        load_google_w8a8(_tower(tiny_cfg), "x", path=str(tmp_path / "b.safetensors"))
    with pytest.raises(ValueError, match="mobile checkpoints"):
        load_google_w8a8(_tower(tiny_cfg), "google/gemma-4-E2B")


@pytest.fixture
def bounded_teacher(monkeypatch):
    """The tiny teacher with finite clip bounds (Gemma 4's real checkpoints have them; the tiny random one does not)."""
    from onboard_vlm.teachers import gemma4

    orig = gemma4.Gemma4Teacher.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        for i, (_, w) in enumerate(clipped_linears(self.vision_tower)):
            w.input_min.fill_(-3.0 - i % 2), w.input_max.fill_(3.0), w.output_min.fill_(-6.0), w.output_max.fill_(6.0 + i % 2)

    monkeypatch.setattr(gemma4.Gemma4Teacher, "__init__", init)


STUDENT = {"name": "gemma4_shrink", "num_hidden_layers": 2, "hidden_size": 24, "tiny": {}, "init": "teacher", "out_dim": 48}


def test_w8a8_student_export_and_reload(bounded_teacher, tmp_path):
    from onboard_vlm.registry import build_student
    from onboard_vlm.students.io import load_student, save_student

    torch.manual_seed(0)  # the tiny teacher is random: the same one for both (the real teacher is a checkpoint)
    fp = build_student(STUDENT)
    torch.manual_seed(0)
    q = build_student({**STUDENT, "quant": "w8a8"})
    torch.testing.assert_close({k: v for k, v in q.state_dict().items() if k in fp.state_dict()}, {k: fp.state_dict()[k] for k in q.state_dict() if k in fp.state_dict()})
    pv, pos = _inputs()
    y = q(pixel_values=pv, pixel_position_ids=pos).tokens
    save_student(str(tmp_path / "e"), q, {**STUDENT, "quant": "w8a8"})
    stats = json.load(open(tmp_path / "e" / "student_stats.json"))
    dep = load_file(str(tmp_path / "e" / "student_w8a8.safetensors"))
    assert stats["quant"] == "w8a8" and stats["weight_bytes"]["w8a8"] == sum(t.numel() * t.element_size() for t in dep.values()) == w8a8_weight_bytes(fp)
    assert stats["weight_bytes"]["bf16"] == 2 * stats["parameters"]
    k = "encoder.encoder.layers.1.mlp.down_proj.linear"
    assert dep[f"{k}.weight"].dtype == torch.int8 and torch.equal(dep[f"{k}.weight"], dict(q.named_modules())[k].int_weight())
    r, cfg = load_student(str(tmp_path / "e"))
    assert cfg["quant"] == "w8a8" and torch.equal(r(pixel_values=pv, pixel_position_ids=pos).tokens, y)
    b = r.to(torch.bfloat16)  # as grafted into the bf16 VLM
    assert b(pixel_values=pv, pixel_position_ids=pos).tokens.dtype == torch.bfloat16
    assert dict(b.named_modules())[k].weight.dtype == torch.float32
    with pytest.raises(ValueError, match="finite activation range"):
        build_student({**STUDENT, "init": "random", "quant": "w8a8"})
    assert deploy_tensors(q).keys() == dep.keys()


def test_ptq_script(bounded_teacher, tmp_path):
    from onboard_vlm.registry import build_student
    from onboard_vlm.students.io import load_student, save_student

    run = "lit_e2b_it_full280_mse_mx0.0_lr0.001_L2_D24_x1-none_s0"
    out = tmp_path / "out"
    s = build_student(STUDENT)
    for d in (out / "trajectories" / run / "step_00000000", out / "trajectories" / run / "step_00000010", out / "students" / run):
        save_student(str(d), s, STUDENT)
    json.dump({"step": 10}, open(out / "trajectories" / run / "step_00000010" / "trajectory.json", "w"))
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "ptq_export.py"), "--root", str(out), "--runs", run]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    p = out / "trajectories" / run.replace("_s0", "-w8a8ptq_s0")
    assert sorted(os.listdir(p)) == ["step_00000010"] and (out / "students" / run.replace("_s0", "-w8a8ptq_s0") / "student_w8a8.safetensors").is_file()
    info = json.load(open(p / "step_00000010" / "ptq.json"))
    assert info["source"] == str(out / "trajectories" / run / "step_00000010") and json.load(open(p / "step_00000010" / "trajectory.json")) == {"step": 10}
    got, cfg = load_student(str(p / "step_00000010"))
    want = copy.deepcopy(s)
    quantize_linears(want.encoder)
    pv, pos = _inputs()
    assert cfg["quant"] == "w8a8" and "load_teacher_weights" not in json.load(open(p / "step_00000010" / "student_config.json"))
    assert torch.equal(got(pixel_values=pv, pixel_position_ids=pos).tokens, want(pixel_values=pv, pixel_position_ids=pos).tokens)
    r = subprocess.run(cmd, capture_output=True, text=True)  # again: nothing to do
    assert r.returncode == 0 and "(2 already done)" in r.stdout
    r = subprocess.run([*cmd[:-1], run.replace("_s0", "_s1")], capture_output=True, text=True)
    assert r.returncode != 0 and "no run" in r.stderr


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
        cfg = compose("defaults", overrides=["+experiment=lit/base", "teacher=gemma4_e2b_w8a8", "student.quant=w8a8"])
    c = OmegaConf.to_container(cfg, resolve=True)
    assert c["teacher"]["quant"] == "google_w8a8" and c["teacher"]["model_id"] in QAT_MOBILE and c["student"]["quant"] == "w8a8"
    assert c["experiment_name"].startswith("lit_e2b_it_w8a8_full280_") and c["student"]["model_id"] == "google/gemma-4-E2B-it"


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed"])
def test_qat_from_the_quantized_teacher_trains(bounded_teacher, tiny_cfg, tmp_path, precision):
    """One run of the cartesian product's corner: W8A8 teacher (Google's format) -> W8A8 student (QAT), a few steps."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader

    from onboard_vlm.data.collator import DualViewCollator
    from onboard_vlm.data.datasets import SyntheticVQADataset
    from onboard_vlm.students.io import load_student
    from onboard_vlm.tasks import EmbeddingDistillationTask

    tiny = {"vision_hidden": 48, "vision_layers": 3}
    _google_file(_tower(tiny_cfg), tmp_path / "g.safetensors")
    hp = {"teacher": {"name": "gemma4", "tiny": tiny, "dtype": "float32", "quant": "google_w8a8", "quant_path": str(tmp_path / "g.safetensors")},
          "student": {**STUDENT, "tiny": tiny, "quant": "w8a8"}, "criterion": [{"name": "token_feature", "metric": "mse", "normalize": "none"}],
          "layer_map": {}, "cache_root": None}
    task = EmbeddingDistillationTask(hp, optimizer={"lr": 1e-3, "weight_decay": 0.0})
    before = {n: p.clone() for n, p in task.student.named_parameters()}
    dl = DataLoader(SyntheticVQADataset(8), batch_size=4, collate_fn=DualViewCollator([70], train=True))
    pl.Trainer(max_steps=3, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
               num_sanity_val_steps=0, precision=precision).fit(task, dl)
    assert task.teacher.quant == "google_w8a8"
    k = "encoder.encoder.layers.0.self_attn.q_proj.linear.weight"
    assert not torch.equal(before[k], dict(task.student.named_parameters())[k])  # gradients reach the int8 layers' weights
    task.export(str(tmp_path / "e"))
    s, cfg = load_student(str(tmp_path / "e"))
    assert cfg["quant"] == "w8a8" and (tmp_path / "e" / "student_w8a8.safetensors").is_file()


def test_restore_mismatched_puts_googles_block_scale_back():
    """transformers re-creates a quantized embedding's scale as [rows, 1]; Google's per-layer embedding stores [rows, layers]."""
    from onboard_vlm.quant import restore_mismatched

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
