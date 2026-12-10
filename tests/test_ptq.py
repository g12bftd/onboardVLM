"""PTQ end to end: calibration / selection images from a finalized corpus (onboard_vlm/quant/ptq.py), scripts/ptq.py on
a trained run (exports, provenance, reproducibility, val fidelity, the runs' data definition) and its study checks
(scripts/check_study.py --study ptq_select / ptq)."""

import copy
import json
import os
import shutil
import subprocess
import sys

import pytest
import torch
import yaml
from conftest import QUANT_STUDENT as STUDENT
from conftest import set_clip_ranges
from safetensors.torch import load_file

from onboard_vlm.data.corpus import ImageCorpusDataset
from onboard_vlm.quant.ptq import (calibration_batches, calibration_manifest, data_definition, manifest_sha256, quantize_student,
                                   training_mixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = {"val_fraction": 0.3, "test_fraction": 0.2, "split_seed": 0}
MIX = {"a": 0.75, "b": 0.25}
TINY = {"vision_hidden": 48, "vision_layers": 3}
DATA_YAML = """mixture: {a: 0.75, b: 0.25}
drop_groups: []
train:
  - {name: image_corpus, root: "${corpus_root}/a", group: g, weight: "${data_module.mixture.a}"}
  - {name: image_corpus, root: "${corpus_root}/b", group: g, weight: "${data_module.mixture.b}"}
"""
PREFIX = "lit_e2b_it_full280_mse_mx0.0_lr0.001_"
RUN = PREFIX + "L2_D24_x1-none_s0"
FORMATS, METHODS = "w8a8,w4", "rtn-clip,gptq-pct"
PLAN = [("w8a8", "rtn-clip"), ("w8a8", "gptq-pct"), ("w4", "rtn"), ("w4", "gptq")]
TARGETS = [RUN.replace("_s0", f"-{f}ptq-{m}-c6_s0") for f, m in PLAN]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Two finalized sources (a: 30 images, b: 20 after cross-source deduplication), split 50 / 30 / 20."""
    from test_degrade_and_corpus import _run, _two_source_corpus

    tmp = tmp_path_factory.mktemp("corpus")
    c, spec = _two_source_corpus(tmp)
    _run("finalize_corpus.py", "--corpus_root", str(c), "--sources_yaml", str(spec), "--val_fraction", "0.3", "--test_fraction", "0.2")
    dc = tmp / "data.yaml"
    dc.write_text(DATA_YAML)
    return c, dc


def _ids(c, split):
    ds = ImageCorpusDataset(str(c / "*"), split=split, require_finalized=True, **SPLIT)
    return {ds.record(i).sample_id for i in range(len(ds))}


def test_calibration_and_selection_images(corpus):
    c, dc = corpus
    defaults = yaml.safe_load(open(os.path.join(ROOT, "config", "defaults.yaml")))
    assert data_definition(str(dc)) == {"mixture": MIX, "objects_source": defaults["objects_source"], "drop_groups": [],
                                        "corpus_split": defaults["corpus_split"]}
    comps, split = training_mixture(str(dc), SPLIT)
    assert [(x["name"], x["root"], x["weight"]) for x in comps] == [("a", "a", 0.75), ("b", "b", 0.25)] and split == SPLIT
    m = calibration_manifest(str(c), 8, seed=0, budgets=(70, 280), data_config=str(dc), split_def=SPLIT)
    assert [e["component"] for e in m] == ["a"] * 6 + ["b"] * 2  # in proportion to the mixture weights
    assert [e["budget"] for e in m] == [70, 280] * 4 and {e["split"] for e in m} == {"train"}
    train, val, test = _ids(c, "train"), _ids(c, "val"), _ids(c, "test")
    assert {e["sample_id"] for e in m} <= train and len({e["sample_id"] for e in m}) == 8  # training split only, no repeats
    assert m == calibration_manifest(str(c), 8, seed=0, budgets=(70, 280), data_config=str(dc), split_def=SPLIT)  # deterministic
    other = calibration_manifest(str(c), 8, seed=1, budgets=(70, 280), data_config=str(dc), split_def=SPLIT)
    assert manifest_sha256(other) != manifest_sha256(m) == manifest_sha256(copy.deepcopy(m))
    v = calibration_manifest(str(c), 4, seed=0, data_config=str(dc), split="val", split_def=SPLIT)
    assert {e["sample_id"] for e in v} <= val and not {e["sample_id"] for e in v} & (train | test)
    batches = calibration_batches(m, str(c), "cpu", data_config=str(dc), split_def=SPLIT)
    assert len(batches) == 8
    for (pv, pos), e in zip(batches, m):  # one unpadded image each, at its budget
        assert pv.dtype == torch.float32 and pv.shape[0] == 1 and pv.shape[2] == 768 and pos.shape == (1, pv.shape[1], 2)
        assert pv.shape[1] % 9 == 0 and 0 < pv.shape[1] // 9 <= e["budget"] and (pos >= 0).all()
    with pytest.raises(ValueError, match="never 'test'"):
        calibration_manifest(str(c), 4, data_config=str(dc), split="test", split_def=SPLIT)
    with pytest.raises(ValueError, match="needed"):
        calibration_manifest(str(c), 200, data_config=str(dc), split_def=SPLIT)
    with pytest.raises(ValueError, match="input domain"):  # every image is 4:3
        calibration_manifest(str(c), 4, max_aspect=1.2, data_config=str(dc), split_def=SPLIT)
    bad = copy.deepcopy(m)
    bad[3]["sample_id"] = "a/elsewhere.jpg"
    with pytest.raises(ValueError, match="corpus changed"):
        calibration_batches(bad, str(c), "cpu", data_config=str(dc), split_def=SPLIT)


# ---------------------------------------------------------------------------------------------- scripts/ptq.py
def _hydra(out, run, split=SPLIT, mixture=MIX):
    h = out / "hydra" / "distill" / run / ".hydra"
    h.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"seed": 0, "corpus_split": split, "objects_source": "imagenet1k", "student": dict(STUDENT),
                    "teacher": {"name": "gemma4", "key": "tiny_it", "tiny": TINY, "dtype": "float32"},
                    "data_module": {"mixture": mixture, "drop_groups": []}}, open(h / "config.yaml", "w"))


def _source_run(out, run):
    """A trained floating-point run: two trajectory exports (step 10 = the end of training), its best-val checkpoint
    (students/<run>: other weights, never quantized) and its configuration."""
    from onboard_vlm.registry import build_student
    from onboard_vlm.students.io import save_student
    from onboard_vlm.teachers import gemma4

    orig = gemma4.Gemma4Teacher.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        set_clip_ranges(self.vision_tower)

    gemma4.Gemma4Teacher.__init__ = init
    try:
        torch.manual_seed(0)
        s = build_student(STUDENT)
    finally:
        gemma4.Gemma4Teacher.__init__ = orig
    save_student(str(out / "trajectories" / run / "step_00000000"), s, STUDENT)
    with torch.no_grad():
        for p in s.parameters():
            p.mul_(1.02)  # "trained"
    d = out / "trajectories" / run / "step_00000010"
    save_student(str(d), s, STUDENT)
    json.dump({"step": 10}, open(d / "trajectory.json", "w"))
    with torch.no_grad():
        for p in s.parameters():
            p.mul_(0.99)  # the best validation was earlier than the end of training
    save_student(str(out / "students" / run), s, STUDENT)
    _hydra(out, run)


def _ptq(out, c, dc, *args):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "ptq.py"), "--root", str(out), "--corpus_root", str(c), "--data_config", str(dc),
           "--calib_images", "6", "--val_images", "4", "--calib_budgets", "70", "--device", "cpu", *args]
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.fixture(scope="module")
def ptq_root(corpus, tmp_path_factory):
    c, dc = corpus
    out = tmp_path_factory.mktemp("ptq") / "out"
    _source_run(out, RUN)
    r = _ptq(out, c, dc, "--runs", PREFIX + "L2_D24_*", "--formats", FORMATS, "--methods", METHODS)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    return out, r.stdout


def test_ptq_script_exports(ptq_root, corpus):
    """Four PTQ runs (w8a8 x rtn-clip / gptq-pct, w4 x rtn / gptq): each quantizes the end-of-training export (the last
    trajectory export, what the benchmarks evaluate), not the best-val checkpoint, with provenance, and students/<ptq run>
    is a copy of it; reproducible from ptq.json; finished outputs are skipped and PTQ runs are never sources."""
    from onboard_vlm.students.io import load_student

    out, stdout = ptq_root
    c, dc = corpus
    assert sorted(os.listdir(out / "students")) == sorted([RUN, *TARGETS])
    src = out / "trajectories" / RUN / "step_00000010"  # the end of training
    for t, (fmt, method) in zip(TARGETS, PLAN):
        assert os.listdir(out / "trajectories" / t) == ["step_00000010"]  # --steps last
        assert (out / "students" / t / "student.safetensors").read_bytes() == (out / "trajectories" / t / "step_00000010" / "student.safetensors").read_bytes()
        for d, sd in ((out / "trajectories" / t / "step_00000010", src), (out / "students" / t, src)):
            info = json.load(open(d / "ptq.json"))
            assert info["source"] == str(sd) and (info["format"], info["method"]) == (fmt, method) and json.load(open(d / "trajectory.json")) == {"step": 10}
            # students/<ptq run>: the quantized end of training, copied (not recomputed)
            traj = out / "trajectories" / t / "step_00000010"
            assert info.get("same_weights_as") == (str(traj) if d != traj else None)
            import hashlib

            assert info["source_sha256"] == hashlib.sha256((sd / "student.safetensors").read_bytes()).hexdigest()
            assert info["export_check"]["ok"] and info["export_check"]["exactly_equal_fraction"] == 1.0 and info["export_check"]["images"] == 6
            cal = info["calibration"]
            assert (cal["images"], cal["split"], cal["budgets"], cal["split_definition"]) == (6, "train", [70], SPLIT)
            assert cal["split_definition_source"] == "the runs' saved configurations" and cal["manifest_sha256"] == manifest_sha256(cal["manifest"])
            assert {e["sample_id"] for e in cal["manifest"]} <= _ids(c, "train")
            v = info["val"]
            assert (v["images"], v["split"], v["teacher"]) == (4, "val", "tiny_it") and {e["sample_id"] for e in v["manifest"]} <= _ids(c, "val")
            assert 0 < v["quantized"]["fid_lm_cos"] <= 1 and 0 < v["float_bf16"]["fid_lm_cos"] <= 1
            assert info["versions"]["brevitas"] == "0.13.4" and info["used_calibration_images"] == ((fmt, method) != ("w4", "rtn"))
            m, cfg = load_student(str(d))
            assert cfg["quant"] == fmt and "load_teacher_weights" not in json.load(open(d / "student_config.json"))
    assert "w8a8ptq-rtn-clip-c6-w8a8" not in stdout and stdout.count("(the end of training: copied)") == 4 and "source: copied" not in stdout
    order = [ln.split("[ptq] ", 1)[1].split(":")[0] for ln in stdout.splitlines() if ln.startswith("[ptq] ") and "trajectory export(s) + final" in ln]
    assert order == [TARGETS[i] for i in sorted(range(len(PLAN)), key=lambda i: ("rtn", "mse", "gptq", "qronos").index(PLAN[i][1].split("-")[0]))]
    # reproducible: the same source, method and manifest give the same export
    from onboard_vlm.students.io import load_student as ls

    info = json.load(open(out / "students" / TARGETS[1] / "ptq.json"))
    batches = calibration_batches(info["calibration"]["manifest"], str(c), "cpu", data_config=str(dc), split_def=SPLIT)
    s, _ = ls(str(src))
    quantize_student(s, "w8a8", "gptq-pct", batches, "cpu")
    from onboard_vlm.quant.brevitas_quant import export_tensors

    want, got = export_tensors(s), load_file(str(out / "students" / TARGETS[1] / "student.safetensors"))
    assert want.keys() == got.keys() and all(torch.equal(want[k], got[k]) for k in got)
    # again: nothing to do; the PTQ runs match the glob but are not sources
    r = _ptq(out, c, dc, "--runs", PREFIX + "L2_D24_*", "--formats", FORMATS, "--methods", METHODS)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.count("(2 already done)") == 4 and "1 run(s)" in r.stdout and " -> " not in r.stdout


def test_ptq_steps_and_the_final_copy(ptq_root, corpus, tmp_path):
    """--steps first: the first and the last trajectory exports; students/<ptq run> is remade whenever it is not the copy
    of the quantized end of training (made from another export, or other weights), which check_study.py reports; a wrong
    --steps, and a trained run without trajectory exports, are refused."""
    src_out, _ = ptq_root
    c, dc = corpus
    out = tmp_path / "out"
    shutil.copytree(src_out / "trajectories" / RUN, out / "trajectories" / RUN)
    shutil.copytree(src_out / "students" / RUN, out / "students" / RUN)
    shutil.copytree(src_out / "hydra", out / "hydra")
    t = RUN.replace("_s0", "-w8a8ptq-rtn-clip-c6_s0")
    final, q0, q10 = out / "students" / t, out / "trajectories" / t / "step_00000000", out / "trajectories" / t / "step_00000010"
    r = _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip", "--steps", "first")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert f"{t}: 2 trajectory export(s) + final (0 already done)" in r.stdout and sorted(os.listdir(q0.parent)) == [q0.name, q10.name]
    info = json.load(open(final / "ptq.json"))
    assert info["source"] == str(out / "trajectories" / RUN / "step_00000010") and info["same_weights_as"] == str(q10)
    assert (final / "student.safetensors").read_bytes() == (q10 / "student.safetensors").read_bytes()
    check = [sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--root", str(out), "--study", "ptq_select", "--sizes", "2x24",
             "--seeds", "0", "--formats", "w8a8", "--methods", "rtn-clip", "--calib-images", "6"]
    r = subprocess.run(check, capture_output=True, text=True)
    assert r.returncode == 0 and sum(ln.startswith("PASS  source") for ln in r.stdout.splitlines()) == 2, r.stdout + r.stderr
    shutil.copy(q0 / "student.safetensors", final / "student.safetensors")  # not the quantized end of training
    r = subprocess.run(check, capture_output=True, text=True)
    assert r.returncode == 1 and any(ln.startswith("FAIL  source") and f"NOT the same model as trajectories/{t}/step_00000010" in ln
                                     for ln in r.stdout.splitlines())
    for stale in ("weights", "source"):  # remade: a copy with other weights, or one made from the best-val checkpoint
        if stale == "source":
            json.dump({**info, "source": str(out / "students" / RUN)}, open(final / "ptq.json", "w"))
        r = _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip", "--steps", "first")
        assert r.returncode == 0 and "(the end of training: copied)" in r.stdout and "(2 already done)" in r.stdout, (stale, r.stdout[-2000:])
        assert (final / "student.safetensors").read_bytes() == (q10 / "student.safetensors").read_bytes()
        assert json.load(open(final / "ptq.json"))["source"] == str(out / "trajectories" / RUN / "step_00000010")
    r = _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip", "--steps", "first")  # nothing to do
    assert r.returncode == 0 and "(3 already done)" in r.stdout and " -> " not in r.stdout
    for bad in ("none", "final", "last,none", ""):
        assert _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip", "--steps", bad).returncode == 2, bad
    for d in (out / "trajectories" / RUN).glob("step_*"):
        shutil.rmtree(d)
    r = _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip")
    assert r.returncode == 1 and "no trajectory export" in r.stdout and "without trajectory exports" in r.stderr


def test_ptq_script_follows_the_runs_data(corpus, tmp_path):
    """Calibration uses the runs' split definition and mixture: runs that disagree, or a mixture other than
    --data_config's, are refused before anything is quantized; untrained runs are an error unless skipped."""
    c, dc = corpus
    out = tmp_path / "out"
    (out / "trajectories" / RUN).mkdir(parents=True)
    _hydra(out, RUN)
    other = RUN.replace("_s0", "_s1")
    (out / "trajectories" / other).mkdir(parents=True)
    _hydra(out, other, split={**SPLIT, "split_seed": 1})
    r = _ptq(out, c, dc, "--runs", PREFIX + "*", "--plan", "w8a8:rtn-clip")
    assert r.returncode == 1 and "corpus_split" in r.stderr and "separate calls" in r.stderr
    _hydra(out, other, mixture={"a": 0.5, "b": 0.5})
    r = _ptq(out, c, dc, "--runs", PREFIX + "*", "--plan", "w8a8:rtn-clip")
    assert r.returncode == 1 and "mixture" in r.stderr and "--data_config" in r.stderr
    shutil.rmtree(out / "hydra" / "distill" / other)
    r = _ptq(out, c, dc, "--runs", PREFIX + "*", "--plan", "w8a8:rtn-clip")
    assert r.returncode == 1 and "no saved configuration" in r.stderr
    shutil.rmtree(out / "trajectories" / other)
    r = _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip", "--val_images", "0")
    assert r.returncode == 1 and "not trained yet" in r.stdout + r.stderr
    r = _ptq(out, c, dc, "--runs", RUN, "--plan", "w8a8:rtn-clip", "--val_images", "0", "--skip_untrained")
    assert r.returncode == 0, r.stderr[-3000:]
    for bad in (["--plan", "w8a8:gptq"], ["--formats", "w8a8"], ["--plan", "w3:rtn"]):
        r = _ptq(out, c, dc, "--runs", RUN, *bad)
        assert r.returncode == 2, bad


def _check(out, study, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--root", str(out), "--study", study, "--sizes", "2x24",
                           "--seeds", "0", "--formats", FORMATS, "--methods", METHODS, "--calib-images", "6", *extra], capture_output=True, text=True)


def test_check_study_ptq(ptq_root):
    out, _ = ptq_root
    r = _check(out, "ptq_select")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert sum(ln.startswith("PASS  source") for ln in lines) == 8 and sum(ln.startswith("PASS  export") for ln in lines) == 8
    assert sum(ln.startswith("PASS  calibration") for ln in lines) == 2  # one calibration set, one val set
    assert any(ln.startswith("INFO  val") and "2x24 floating point (bf16): val fid_lm_cos" in ln for ln in lines)
    for fmt, methods in (("w8a8", ("rtn-clip", "gptq-pct")), ("w4", ("rtn", "gptq"))):
        ln = next(ln for ln in lines if ln.startswith(f"INFO  val") and f"2x24 {fmt}: " in ln)
        assert "best on val: " in ln and all(m in ln for m in methods) and "NOT ALL" not in ln
    assert any("4 of 4 PTQ runs quantized" in ln for ln in lines)
    assert any(ln.startswith("INFO  weights") and "w4 " in ln and "w8a8 " in ln and "bf16 " in ln for ln in lines)
    r = _check(out, "ptq")  # also evaluated: not yet
    assert r.returncode == 1 and any(ln.startswith("FAIL  complete") and "0 of 4 PTQ runs quantized and evaluated" in ln for ln in r.stdout.splitlines())
    r = _check(out, "ptq_select", "--calib-images", "512")  # another calibration set: not done
    assert r.returncode == 1 and "0 of 4 PTQ runs quantized" in r.stdout
    from onboard_vlm.students.io import load_student, save_student

    def change(d):
        s, cfg = load_student(str(d))
        with torch.no_grad():
            next(s.parameters()).add_(1.0)
        save_student(str(d), s, {k: v for k, v in cfg.items() if k != "load_teacher_weights"})

    change(out / "students" / RUN)  # the best-val checkpoint: not what PTQ quantizes
    assert _check(out, "ptq_select").returncode == 0
    change(out / "trajectories" / RUN / "step_00000010")  # the end of training changed after its PTQ: the exports are stale
    r = _check(out, "ptq_select")
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
    assert r.returncode == 1 and len(fails) == 8 and all(f"NOT from trajectories/{RUN}/step_00000010" in ln for ln in fails)
