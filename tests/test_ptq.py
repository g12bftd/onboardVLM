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
from conftest import DEVICES, LIT_OFFLINE, set_clip_ranges
from safetensors.torch import load_file

from onboard_vlm.data.corpus import ImageCorpusDataset
from onboard_vlm.quant.ptq import (calibration_batches, calibration_manifest, data_definition, left_out_components, manifest_sha256,
                                   quantize_student, training_mixture)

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
# the mixture with a third component not on disk: what a preliminary run (allow_missing_sources=true) leaves out
MIX_Z = {"a": 0.6, "b": 0.2, "z": 0.2}
DATA_YAML_Z = DATA_YAML.replace("mixture: {a: 0.75, b: 0.25}", "mixture: {a: 0.6, b: 0.2, z: 0.2}") + \
    """  - {name: image_corpus, root: "${corpus_root}/z", group: g, weight: "${data_module.mixture.z}"}\n"""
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



def test_calibration_follows_a_preliminary_runs_mixture(corpus, tmp_path):
    """allow_missing_sources (preliminary runs): the mixture the runs trained on, without the component not on disk and
    renormalised, as their data module did (DistillDataModule._leave_out_missing): here the a / b mixture, so the very
    same images. Without it, a component not on disk is an error, as in training."""
    c, _ = corpus
    dz = tmp_path / "data_z.yaml"
    dz.write_text(DATA_YAML_Z)
    gone = left_out_components(str(dz), str(c))
    assert [(x["name"], x["root"]) for x in gone] == [("z", "z")] and "no corpus shards" in gone[0]["note"]
    comps, _ = training_mixture(str(dz), SPLIT, str(c), allow_missing_sources=True)
    assert [x["name"] for x in comps] == ["a", "b"] and [x["weight"] for x in comps] == pytest.approx([0.75, 0.25])
    comps, _ = training_mixture(str(dz), SPLIT)
    assert [(x["name"], round(x["weight"], 6)) for x in comps] == [("a", 0.6), ("b", 0.2), ("z", 0.2)]
    _, dc = corpus
    for split, n in (("train", 8), ("val", 4)):
        assert (calibration_manifest(str(c), n, seed=0, data_config=str(dz), split=split, split_def=SPLIT, allow_missing_sources=True)
                == calibration_manifest(str(c), n, seed=0, data_config=str(dc), split=split, split_def=SPLIT))
    with pytest.raises(FileNotFoundError, match="no shard_"):
        calibration_manifest(str(c), 8, seed=0, data_config=str(dz), split_def=SPLIT)
    with pytest.raises(ValueError, match="corpus root"):
        training_mixture(str(dz), SPLIT, None, allow_missing_sources=True)


# ---------------------------------------------------------------------------------------------- scripts/ptq.py
def _hydra(out, run, split=SPLIT, mixture=MIX, allow_missing=False):
    h = out / "hydra" / "distill" / run / ".hydra"
    h.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"seed": 0, "corpus_split": split, "objects_source": "imagenet1k", "student": dict(STUDENT), "allow_missing_sources": allow_missing,
                    "teacher": {"name": "gemma4", "key": "tiny_it", "tiny": TINY, "dtype": "float32"},
                    "data_module": {"mixture": mixture, "drop_groups": [], "allow_missing_sources": "${allow_missing_sources}"}},
                   open(h / "config.yaml", "w"))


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


def _ptq(out, c, dc, *args, device="cpu"):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "ptq.py"), "--root", str(out), "--corpus_root", str(c), "--data_config", str(dc),
           "--calib_images", "6", "--val_images", "4", "--calib_budgets", "70", "--device", device, *args]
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
            assert (info["device"], info["device_name"]) == ("cpu", None)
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


EVERY_METHOD = "rtn-clip,rtn-pct,mse-pct,gptq-pct,qronos-pct"


@pytest.mark.parametrize("device", DEVICES)
def test_ptq_script_every_method_on_the_device(ptq_root, corpus, tmp_path, device):
    """scripts/ptq.py --device <device>, as the PTQ jobs run it (on the GPU), with every method (RTN, MSE, GPTQ, Qronos;
    clip / pct activations) of a W8A8, a W4A8 and a weight-only format: the source, the export reloaded for its check
    (load_student), the teacher and the images all on the device. Every export checks against the Brevitas model,
    records the device it was made on, and loads and runs there."""
    from onboard_vlm.quant.ptq import calibration_batches, student_tokens
    from onboard_vlm.students.io import load_student

    src_out, _ = ptq_root
    c, dc = corpus
    out = tmp_path / "out"
    for sub in ("trajectories", "students"):
        shutil.copytree(src_out / sub / RUN, out / sub / RUN)
    shutil.copytree(src_out / "hydra", out / "hydra")
    r = _ptq(out, c, dc, "--runs", RUN, "--formats", "w8a8,w4a8,w4", "--methods", EVERY_METHOD, device=device)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    want = [RUN.replace("_s0", f"-{f}ptq-{m}-c6_s0") for f in ("w8a8", "w4a8") for m in EVERY_METHOD.split(",")]
    want += [RUN.replace("_s0", f"-w4ptq-{m}-c6_s0") for m in ("rtn", "mse", "gptq", "qronos")]
    assert sorted(os.listdir(out / "students")) == sorted([RUN, *want])
    for t in want:
        info = json.load(open(out / "students" / t / "ptq.json"))
        assert info["export_check"]["ok"] and info["device"] == device, (t, info["export_check"], info["device"])
        assert (info["device_name"] is None) == (device == "cpu") and 0 < info["val"]["quantized"]["fid_lm_cos"] <= 1
        m, _ = load_student(str(out / "students" / t), map_location=device)
        pv, pos = calibration_batches(info["calibration"]["manifest"][:1], str(c), device, data_config=str(dc), split_def=SPLIT)[0]
        with torch.no_grad():
            y = student_tokens(m, (pv, pos))
        assert y.device.type == device and y.shape == (pv.shape[1] // 9, STUDENT["out_dim"]) and torch.isfinite(y).all()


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



def test_ptq_script_preliminary_runs(corpus, tmp_path):
    """Runs trained with allow_missing_sources=true: calibration and val images follow the mixture they trained on (the
    component not on disk left out, recorded in ptq.json), only on the corpus they read (provenance digest); runs that
    disagree on allow_missing_sources are refused."""
    c, _ = corpus
    dz = tmp_path / "data_z.yaml"
    dz.write_text(DATA_YAML_Z)
    out = tmp_path / "out"
    _source_run(out, RUN)
    _hydra(out, RUN, mixture=MIX_Z, allow_missing=True)
    digest = json.load(open(c / "corpus_manifest.json"))["kept_sha1_digest"]
    prov = out / "students" / RUN / "provenance.json"
    prov.write_text(json.dumps({"data": {"corpus": {"root": str(c), "kept_sha1_digest": digest}}}))
    r = _ptq(out, c, dz, "--runs", RUN, "--plan", "w8a8:rtn-clip")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    assert "without z (not on disk; renormalised over the rest)" in r.stdout
    info = json.load(open(out / "students" / RUN.replace("_s0", "-w8a8ptq-rtn-clip-c6_s0") / "ptq.json"))
    cal, val = info["calibration"], info["val"]
    assert cal["allow_missing_sources"] is True and [x["name"] for x in cal["left_out"]] == ["z"]
    assert cal["mixture"] == val["mixture"] == pytest.approx({"a": 0.75, "b": 0.25}) and val["allow_missing_sources"] is True
    assert {e["component"] for e in cal["manifest"]} <= {"a", "b"} and {e["component"] for e in val["manifest"]} <= {"a", "b"}
    # the corpus is not the one the run read (or that cannot be told): refused
    prov.write_text(json.dumps({"data": {"corpus": {"root": str(c), "kept_sha1_digest": "0" * 64}}}))
    r = _ptq(out, c, dz, "--runs", RUN, "--plan", "w8a8:rtn-pct")
    assert r.returncode == 1 and "the corpus is now" in r.stderr
    prov.unlink()
    r = _ptq(out, c, dz, "--runs", RUN, "--plan", "w8a8:rtn-pct")
    assert r.returncode == 1 and "records no corpus digest" in r.stderr
    # runs trained with and without allow_missing_sources: separate calls
    other = RUN.replace("_s0", "_s1")
    (out / "trajectories" / other).mkdir(parents=True)
    _hydra(out, other, mixture=MIX_Z)
    r = _ptq(out, c, dz, "--runs", PREFIX + "*", "--plan", "w8a8:rtn-pct")
    assert r.returncode == 1 and "allow_missing_sources" in r.stderr and "separate calls" in r.stderr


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


# ---------------------------------------------------------------------------------------------- QAT from float: PTQ's images
def _run_cfg(c, data_yaml=DATA_YAML, allow_missing=False):
    """The parts of a run's composed configuration that QAT's calibration reads (corpus, split, data module, budgets)."""
    from omegaconf import OmegaConf

    return OmegaConf.create({"corpus_root": str(c), "corpus_split": SPLIT, "objects_source": "imagenet1k", "allow_missing_sources": allow_missing,
                             "train_budgets": [70], "data_module": {**yaml.safe_load(data_yaml), "allow_missing_sources": "${allow_missing_sources}"}})


def _qat_student(quant="w8a8"):
    from onboard_vlm.registry import build_student

    torch.manual_seed(0)
    return build_student({**STUDENT, "quant": quant, "qat_from": "float", "quant_calib_images": 6})


def test_qat_from_float_calibrates_on_ptqs_images(ptq_root, corpus, tmp_path):
    """QAT from the floating-point student (onboard_vlm/quant/qat.py, which run_distill.py calls before training): the
    activation scales are calibrated on the images scripts/ptq.py calibrates the same run's PTQ exports on (seed 0, the
    run's training budgets, split definition and mixture, read from the run's own configuration; here the ptq.json of
    the 6-image PTQ exports), as those batches give them; the training stream's RNG state is left as it was; the report
    is written next to metrics.csv; resuming skips calibration (the scales come with the checkpoint). check_study.py
    --study qat finds the same images and the floating-point recipe."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from onboard_vlm.quant import brevitas_quant as bq
    from onboard_vlm.quant.exact import exact_fp32
    from onboard_vlm.quant.ptq import run_student
    from onboard_vlm.quant.qat import calibration_images, prepare_for_training

    out, _ = ptq_root
    c, dc = corpus
    want = {json.load(open(out / "students" / t / "ptq.json"))["calibration"]["manifest_sha256"] for t in TARGETS}
    assert len(want) == 1
    cfg = _run_cfg(c)
    manifest, info, _ = calibration_images(cfg, 6)
    assert {info["manifest_sha256"]} == want and (info["images"], info["seed"], info["split"], info["budgets"]) == (6, 0, "train", [70])
    assert manifest == calibration_manifest(str(c), 6, 0, (70,), data_config=str(dc), split_def=SPLIT)
    m_z, info_z, _ = calibration_images(_run_cfg(c, DATA_YAML_Z, allow_missing=True), 6)  # a preliminary run: z not on disk, left out
    dz = tmp_path / "data_z.yaml"
    dz.write_text(DATA_YAML_Z)
    assert m_z == calibration_manifest(str(c), 6, 0, (70,), data_config=str(dz), split_def=SPLIT, allow_missing_sources=True)
    assert [x["name"] for x in info_z["left_out"]] == ["z"] and info_z["allow_missing_sources"] is True
    run = PREFIX + "L2_D24_x1-none-w8a8qat_s0"
    log_dir = out / "logs" / "onboard_vlm" / run  # Lightning's CSVLogger directory: <output_root>/logs/<tag>/<run_id>
    student = _qat_student()
    torch.manual_seed(123)
    rng = torch.get_rng_state()
    report = prepare_for_training(cfg, SimpleNamespace(student=student), str(log_dir))
    assert torch.equal(torch.get_rng_state(), rng)
    assert json.load(open(log_dir / "qat_calibration.json")) == json.loads(json.dumps(report))
    assert report["calibration_images"]["manifest_sha256"] in want and report["calibration"]["batches"] == 6
    assert not bq.qat_needs_calibration(student) and next(student.parameters()).device.type == "cpu"
    ref = _qat_student()
    with exact_fp32():
        direct = bq.prepare_qat_from_float(ref, "w8a8", calibration_batches(manifest, str(c), "cpu", data_config=str(dc), split_def=SPLIT), run_student)
    assert report["scales"] == direct["scales"]
    resume = OmegaConf.merge(cfg, {"resume_ckpt": "/x/last.ckpt"})
    with pytest.raises(ValueError, match="validate_at_start=false"):
        prepare_for_training(OmegaConf.merge(resume, {"validate_at_start": True}), SimpleNamespace(student=_qat_student()), str(tmp_path / "r"))
    r = prepare_for_training(resume, SimpleNamespace(student=_qat_student()), str(tmp_path / "r"))
    assert r["calibration"].startswith("none") and not (tmp_path / "r").exists()
    w = prepare_for_training(cfg, SimpleNamespace(student=_qat_student("w4")), str(tmp_path / "w"))  # weight-only: nothing to calibrate
    assert w["activation_scales"] == 0 and "calibration_images" not in w
    from onboard_vlm.registry import build_student

    assert prepare_for_training(cfg, SimpleNamespace(student=build_student(STUDENT)), str(tmp_path / "f")) is None  # floating point
    # check_study.py --study qat: the run's recipe is its floating-point run's, its images PTQ's
    h = out / "hydra" / "distill" / run / ".hydra"
    h.mkdir(parents=True)
    base = yaml.safe_load(open(out / "hydra" / "distill" / RUN / ".hydra" / "config.yaml"))
    base["student"].update(quant="w8a8", qat_from="float")
    yaml.safe_dump(base, open(h / "config.yaml", "w"))
    r = _check(out, "qat", "--formats", "w8a8")
    lines = r.stdout.splitlines()
    assert any(ln.startswith("PASS  recipe") and f"{run}: w8a8 QAT from float, otherwise the floating-point recipe" in ln for ln in lines), r.stdout
    assert any(ln.startswith("PASS  calibration") and f"{run}: the images its size's PTQ exports were calibrated on (6 images" in ln for ln in lines)
    assert any(ln.startswith("PASS  calibration") and "1 QAT run(s): 6 train images (seed 0" in ln for ln in lines)
    assert r.returncode == 1 and any(ln.startswith("FAIL  complete") and "0 of 1 runs trained" in ln for ln in lines)  # not trained here
    base["corpus_split"]["split_seed"] = 1
    yaml.safe_dump(base, open(h / "config.yaml", "w"))
    rep = json.load(open(log_dir / "qat_calibration.json"))
    rep["calibration_images"]["manifest_sha256"] = "0" * 64
    json.dump(rep, open(log_dir / "qat_calibration.json", "w"))
    fails = [ln for ln in _check(out, "qat", "--formats", "w8a8").stdout.splitlines() if ln.startswith("FAIL")]
    assert any(f"{run}: corpus_split.split_seed: 0 -> 1" in ln for ln in fails)
    assert any(f"{run}: NOT the images its size's PTQ exports were calibrated on" in ln for ln in fails)


def _data_module_ab(conf):
    """config/data_module/general_vision.yaml with this corpus's two sources as its mixture (and val / test entries):
    the training data definition of ``DATA_YAML``, in a data module run_distill.py composes."""
    dm = yaml.safe_load(open(os.path.join(ROOT, "config", "data_module", "general_vision.yaml")))
    roots = ["${corpus_root}/a", "${corpus_root}/b"]
    dm.update(yaml.safe_load(DATA_YAML))
    dm["val"] = [{"name": "image_corpus", "split": "val", "limit": 4, "group": "g", "root": roots}]
    dm["test"] = [{"name": "image_corpus", "split": "test", "limit": 4, "group": "g", "root": roots}]
    (conf / "data_module").mkdir(parents=True)
    yaml.safe_dump(dm, open(conf / "data_module" / "ab.yaml", "w"))


def test_run_distill_trains_qat_from_float_on_a_corpus(corpus, tmp_path):
    """run_distill.py end to end with ``student.quant=w4a8 student.qat_from=float`` on a finalized corpus, in the grid's
    recipe (``+experiment=lit/base``; tiny teacher, CPU, 70 tokens: LIT_OFFLINE): before the
    validation at step 0, the 29 activation scales are calibrated on PTQ's calibration images of the run's own data
    definition (qat_calibration.json next to metrics.csv); the run trains with the fake-quantized student and exports
    it in Google's int layout (loads as a quantized student, no QAT keys in its config)."""
    import csv as _csv

    from onboard_vlm.students.io import load_student

    c, dc = corpus
    conf = tmp_path / "conf"
    _data_module_ab(conf)
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    cmd = [sys.executable, os.path.join(ROOT, "run_distill.py"), *LIT_OFFLINE, f"hydra.searchpath=[file://{conf}]", "data_module=ab",
           "student.num_hidden_layers=2", "student.hidden_size=24", "student.quant=w4a8", "student.qat_from=float", "student.quant_calib_images=6",
           "experiment_name=lit_qat-w4a8", f"corpus_root={c}", "corpus_split.val_fraction=0.3", "corpus_split.test_fraction=0.2", f"output_root={out}"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    assert "QAT from float: calibrating the activation scales" in r.stdout + r.stderr
    metrics = next(out.glob("logs/onboard_vlm/*/metrics.csv"))
    report = json.load(open(metrics.parent / "qat_calibration.json"))
    want = calibration_manifest(str(c), 6, 0, (70,), data_config=str(dc), split_def=SPLIT)
    info = report["calibration_images"]
    assert info["manifest_sha256"] == manifest_sha256(want) and (info["images"], info["budgets"], info["split_definition"]) == (6, [70], SPLIT)
    assert (report["format"], report["quantized_linears"], report["activation_scales"], report["calibration"]["batches"]) == ("w4a8", 15, 29, 6)
    assert info["mixture"] == MIX and info["corpus_root"] == os.path.abspath(str(c))
    rows = list(_csv.DictReader(open(metrics)))
    assert [x for x in rows if x["step"] == "0" and x.get("val/fid_lm_mse")] and [x for x in rows if x.get("train/total")]
    exp = next(out.glob("students/*/student_config.json")).parent
    cfg = json.load(open(exp / "student_config.json"))
    assert cfg["quant"] == "w4a8" and not {"qat_from", "quant_calib_images", "quant_exec"} & set(cfg)
    from safetensors.torch import load_file

    assert any(t.dtype == torch.uint8 for t in load_file(str(exp / "student.safetensors")).values())  # packed int4 weights
    traj = next(out.glob("trajectories/*/step_00000000"))  # the step-0 export: the calibrated student, quantized
    assert json.load(open(traj / "student_config.json"))["quant"] == "w4a8"
    assert any(t.dtype == torch.uint8 for t in load_file(str(traj / "student.safetensors")).values())
    student, _ = load_student(str(exp))
    from conftest import patches

    from onboard_vlm.quant.ptq import student_tokens

    assert getattr(student, "quant", None) == "w4a8"
    with torch.no_grad():
        assert torch.isfinite(student_tokens(student, patches(0))).all()
    # resumed as run_pack.sbatch resumes a run: the scales come with the checkpoint, the report is the first run's
    ckpt = next(out.glob("checkpoints/*/last.ckpt"))
    first = (metrics.parent / "qat_calibration.json").read_text()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]

    def scales(state):
        return {k: v for k, v in state.items() if ("input_quant." in k or "output_quant." in k) and k.endswith(".scaling_impl.value")}

    assert len(scales(sd)) == 29
    r = subprocess.run([*cmd, "trainer.max_steps=4", f"resume_ckpt='{ckpt}'", "validate_at_start=false"], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    assert "none: the activation scales are loaded with the checkpoint" in r.stdout + r.stderr
    assert (metrics.parent / "qat_calibration.json").read_text() == first
    assert max(int(x["step"]) for x in _csv.DictReader(open(metrics)) if x.get("train/total")) > 2
    sd4 = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    assert sd4.keys() == sd.keys() and any(not torch.equal(v, sd[k]) for k, v in scales(sd4).items())  # still learned
