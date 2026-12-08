"""Size-study tools on a miniature output tree: the raw score table, the checks behind it, and trajectory_eval's
trained-only mode and named task sets."""

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIX = {"textvqa_val": "exact_match", "chartqa": "relaxed_overall", "pope": "pope_f1_score", "cv_bench_2d": "cv_bench_acc",
       "cv_bench_3d": "cv_bench_acc", "vizwiz_vqa_val": "exact_match"}
P = "lit_e2b_it_full280_mse_mx0.0_lr0.001_"


def lmms(d, value=0.5, n=4, answers="a", limit=None, tasks=SIX):
    """An lmms-eval output dir: results (headline metric, question counts, dataset path) and per-question logs."""
    os.makedirs(os.path.join(d, "model"), exist_ok=True)
    res = {"results": {t: {f"{m},none": value} for t, m in tasks.items()},
           "n-samples": {t: {"original": n, "effective": limit or n} for t in tasks},
           "configs": {t: {"dataset_path": f"org/{t}"} for t in tasks}}
    json.dump(res, open(os.path.join(d, "model", "20260101_results.json"), "w"))
    for t in tasks:
        a = answers(t) if callable(answers) else answers
        with open(os.path.join(d, "model", f"20260101_samples_{t}.jsonl"), "w") as f:
            for i in range(limit or n):
                f.write(json.dumps({"doc_id": i, "filtered_resps": [a]}) + "\n")


def study(tmp):
    """Teacher references, checks, and 16 x 768 with seeds 0, 1 in both initialisations, trained and evaluated."""
    out = tmp / "out"
    t = out / "trajectories" / "_teacher_e2b" / "eval"
    lmms(t / "lmms", 0.8)
    lmms(t / "lmms_blind", 0.3)
    lmms(out / "lmms_eval" / "control_full" / "gemma4", 0.8)
    lmms(out / "lmms_eval" / "dummy" / "yes", 0.2, tasks={"pope": "pope_f1_score"})
    for init in ("teacher", "random"):
        for s in (0, 1):
            run = f"{P}L16_D768_x1-none{'-random' if init == 'random' else ''}_s{s}"
            tr = out / "trajectories" / run
            for st in ("step_00000000", "step_00000010"):
                (tr / st).mkdir(parents=True)
                (tr / st / "student.safetensors").write_bytes(b"teacher" if init == "teacher" or st != "step_00000000" else b"random%d" % s)
                json.dump({"parameters": 167_000_000}, open(tr / st / "student_stats.json", "w"))
            if init == "random" or s == 0:
                lmms(tr / "step_00000000" / "eval" / "lmms", 0.8 if init == "teacher" else 0.1)
            lmms(tr / "step_00000010" / "eval" / "lmms", 0.7 if init == "teacher" else 0.6)
            (out / "students" / run).mkdir(parents=True)
            (out / "students" / run / "student.safetensors").write_bytes(b"x")
            h = out / "hydra" / "distill" / run / ".hydra"
            h.mkdir(parents=True)
            name = "${...}" if init == "teacher" else run[:-3]
            (h / "config.yaml").write_text(f"seed: {s}\nexperiment_name: '{name}'\nstudent:\n  init: {init}\n  hidden_size: 768\n"
                                           "task:\n  optimizer:\n    lr: 0.001\n")
            (h / "overrides.yaml").write_text(f"- seed={s}\n" + ("- resume_ckpt=/x/last.ckpt\n" if init == "random" and s == 1 else ""))
    return out


def check(out, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--root", str(out), "--depths", "16",
                           "--widths", "768", "--seeds", "0,1", *extra], capture_output=True, text=True)


def test_check_study_passes_on_a_consistent_study(tmp_path):
    r = check(study(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert sum(ln.startswith("PASS  harness") for ln in lines) == 6 and sum(ln.startswith("PASS  identity") for ln in lines) == 6
    assert any("16x768 teacher init: seeds [0, 1] identical" in ln for ln in lines)
    assert any("16x768 random init: seeds [0, 1] all different, different from the teacher" in ln for ln in lines)
    assert sum(ln.startswith("PASS  recipe") for ln in lines) == 3  # s1 teacher, s0 and s1 random against s0 teacher
    assert any("4 of 4 runs trained and evaluated" in ln for ln in lines)
    assert any(ln.startswith("INFO  resumed") and "_x1-none-random_s1" in ln for ln in lines)
    assert any("textvqa_val: org/textvqa_val @ ?" in ln for ln in lines)


def test_check_study_fails_on_each_inconsistency(tmp_path):
    out = study(tmp_path)
    lmms(out / "lmms_eval" / "control_full" / "gemma4", 0.8, answers=lambda t: "b" if t == "pope" else "a")  # one task answers differently
    (out / "trajectories" / f"{P}L16_D768_x1-none_s1" / "step_00000000" / "student.safetensors").write_bytes(b"other")
    cfg = out / "hydra" / "distill" / f"{P}L16_D768_x1-none-random_s1" / ".hydra" / "config.yaml"
    cfg.write_text(cfg.read_text().replace("lr: 0.001", "lr: 0.01"))
    lmms(out / "trajectories" / f"{P}L16_D768_x1-none-random_s0" / "step_00000010" / "eval" / "lmms", 0.6, limit=2)  # a --limit run
    r = check(out)
    assert r.returncode == 1
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
    assert any("harness   pope: 0/4 identical answers" in ln for ln in fails)
    assert any("16x768 teacher init: seeds [0, 1] DIFFER" in ln for ln in fails)
    assert any("random_s1: differs from seed 0 in task.optimizer.lr: 0.001 -> 0.01" in ln for ln in fails)
    assert any("random_s0/step_00000010: textvqa_val (2 of 4 questions)" in ln for ln in fails)


def test_raw_scores_table(tmp_path):
    out = study(tmp_path)
    lmms(out / "trajectories" / f"{P}L16_D768_x1-none_s1" / "step_00000010" / "eval" / "lmms", 0.9, limit=2)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out)], capture_output=True, text=True,
                       check=True)
    import csv

    rows = list(csv.DictReader(open(out / "tables" / "raw_scores.csv")))
    got = {(r["model"], r["init"], r["snapshot"], r["seed"]): r for r in rows}
    assert [r["model"] for r in rows[:4]] == ["teacher", "teacher (lmms-eval gemma4)", "blind (grey images)", "always 'yes'"]
    assert float(got["teacher", "", "", ""]["pope"]) == 80.0 and got["always 'yes'", "", "", ""]["chartqa"] == ""
    assert float(got["16x768", "teacher", "step 0", "0"]["textvqa_val"]) == 80.0 and ("16x768", "teacher", "step 0", "1") not in got
    assert float(got["16x768", "random", "step 0", "1"]["cv_bench_3d"]) == 10.0
    assert float(got["16x768", "teacher", "final", "1"]["textvqa_val"]) == 90.0 and got["16x768", "teacher", "final", "1"]["textvqa_val_questions"] == "2"
    assert all(r["params"] == "167000000" for r in rows[4:])
    text = r.stdout
    assert "90.0~" in text and "mean ± sd" in text and "167.0M" in text  # the --limit marker, the seed summary, exact params


def test_trajectory_eval_trained_only_and_task_sets(tmp_path):
    out = study(tmp_path)
    untrained = out / "trajectories" / f"{P}L8_D384_x1-none_s0"
    (untrained / "step_00000000").mkdir(parents=True)
    done = out / "trajectories" / f"{P}L16_D768_x1-none_s1"
    base = [sys.executable, os.path.join(ROOT, "scripts", "trajectory_eval.py"), "--evals", "lmms", "--lmms_steps", "first,last",
            "--lmms_python", "dry", "--dry_run"]
    r = subprocess.run(base + ["--run_dir", str(untrained), str(done), "--lmms_tasks", "six", "--require_trained"], capture_output=True, text=True)
    assert f"{untrained}: not trained yet" in r.stdout
    assert f"{done}: 6 evaluations to run" in r.stdout  # step 0 of seed 1: the six benchmarks; its final export is done
    r = subprocess.run(base + ["--run_dir", str(untrained), "--lmms_tasks", "pope,six"], capture_output=True, text=True)
    assert f"{untrained}: 6 evaluations to run" in r.stdout  # without --require_trained it is evaluated; sets expand without repeats
    r = subprocess.run(base + ["--run_dir", str(untrained), "--require_trained"], capture_output=True, text=True)
    assert r.returncode != 0 and "not trained yet" in r.stdout + r.stderr


def test_scripts_find_the_output_root_without_sourcing_paths(tmp_path):
    out = study(tmp_path)
    (tmp_path / "outputs").symlink_to(out)  # paths.sh: $ONBOARD_VLM_ROOT/outputs
    env = {k: v for k, v in os.environ.items() if k not in ("ONBOARD_VLM_OUT", "HF_HOME")} | {"ONBOARD_VLM_ROOT": str(tmp_path)}
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert f"-> {tmp_path}/outputs/tables/raw_scores.csv" in r.stdout
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--depths", "16", "--widths", "768", "--seeds", "0,1"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"@ ? (not in {tmp_path}/cache/huggingface/hub)" in r.stdout  # paths.sh's HF_HOME
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(tmp_path / "missing")], capture_output=True,
                       text=True)
    assert r.returncode == 2 and "no output root" in r.stderr


Q = P.replace("_e2b_it_", "_e2b_it_w8a8_")
COND = {("fp", "fp"): "", ("fp", "qat"): "-w8a8qat", ("w8a8", "fp"): "", ("w8a8", "qat"): "-w8a8qat", ("fp", "ptq"): "-w8a8ptq",
        ("w8a8", "ptq"): "-w8a8ptq"}


def quant_study(tmp):
    """The quantization study at 8 x 384, seeds 0, 1: six conditions trained / quantized and evaluated, both teachers' references."""
    import torch
    from safetensors.torch import save_file

    out = tmp / "out"
    lmms(out / "trajectories" / "_teacher_e2b" / "eval" / "lmms", 0.8)
    lmms(out / "trajectories" / "_teacher_e2b_w8a8" / "eval" / "lmms", 0.78)
    lmms(out / "lmms_eval" / "control_full" / "gemma4_mobile_e2b", 0.7)  # Google's mobile model: lmms-eval's --output_path itself
    (out / "checks").mkdir(parents=True)
    json.dump({"images": 4000, "image_source": "corpus val split", "checks": {
        "scales": {"ok": True, "worst_relative_difference": 1e-3}, "int8": {"ok": True, "mismatched": 0},
        "layers": {"ok": True, "layers": 112, "one_level_apart": 2, "max_difference_in_levels": 1.0},
        "end2end": {"ok": None, "info": True, "ours_vs_transformers": {"lm_cosine_mean": 0.97}},
        "distance": {"ok": None, "info": True, "lm_cosine_mean": 0.9, "per_source": {"cc12m": {"lm_cosine_mean": 0.9}}}},
        "int8_zero_input_fraction": {"mean_over_layers": 0.3, "max": 0.84}}, open(out / "checks" / "quant_teacher_e2b.json", "w"))
    w = torch.arange(6.0).reshape(2, 3)
    for (t, sq), sfx in COND.items():
        for s in (0, 1):
            run = f"{P if t == 'fp' else Q}L8_D384_x1-none{sfx}_s{s}"
            tr = out / "trajectories" / run
            for st in ([] if sq == "ptq" else ["step_00000000"]) + ["step_00000010"]:
                (tr / st).mkdir(parents=True)
                tensors = {"w": w if st == "step_00000000" else w + s + (t == "w8a8")}
                if sq != "fp":
                    tensors["w_scale"] = torch.ones(2, 1)
                save_file(tensors, str(tr / st / "student.safetensors"))
                json.dump({"parameters": 30_000_000, "weight_bytes": {"bf16": 60_000_000, "w8a8": 32_000_000}}, open(tr / st / "student_stats.json", "w"))
            if sq == "ptq":
                import hashlib

                src = out / "trajectories" / f"{P if t == 'fp' else Q}L8_D384_x1-none_s{s}" / "step_00000010"
                json.dump({"source": str(src), "source_sha256": hashlib.sha256((src / "student.safetensors").read_bytes()).hexdigest()},
                          open(tr / "step_00000010" / "ptq.json", "w"))
            lmms(tr / "step_00000010" / "eval" / "lmms", {"fp": 0.6, "qat": 0.55, "ptq": 0.4}[sq])
            if (t, sq, s) == ("fp", "qat", 0):
                lmms(tr / "step_00000000" / "eval" / "lmms", 0.3)
            (out / "students" / run).mkdir(parents=True)
            (out / "students" / run / "student.safetensors").write_bytes(b"x")
            if sq != "ptq":
                h = out / "hydra" / "distill" / run / ".hydra"
                h.mkdir(parents=True)
                (h / "config.yaml").write_text(f"seed: {s}\nexperiment_name: '{run[:-3] if sq == 'qat' else '${{...}}'}'\nteacher:\n  key: {'e2b_it' if t == 'fp' else 'e2b_it_w8a8'}\n"
                                               + ("  quant: google_w8a8\n" if t == "w8a8" else "") + "student:\n  init: teacher\n"
                                               + (f"  quant: {'w8a8' if sq == 'qat' else 'none'}\n" if (t, sq) != ("fp", "fp") else "")
                                               + "task:\n  optimizer:\n    lr: 0.001\n")
                (h / "overrides.yaml").write_text(f"- seed={s}\n")
    return out


def qcheck(out, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--root", str(out), "--study", "quant", "--sizes", "8x384",
                           "--seeds", "0,1", *extra], capture_output=True, text=True)


def test_check_study_quant(tmp_path):
    out = quant_study(tmp_path)
    r = qcheck(out)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert any(ln.startswith("PASS  teacher") and "Google's W8A8 teacher" in ln for ln in lines)
    assert any(ln.startswith("PASS  teacher") and "Google's on-device model" in ln for ln in lines)
    assert sum(ln.startswith("PASS  teacher") for ln in lines) == 5  # both references; scales, int8, layers
    assert all(any(ln.startswith(f"INFO  teacher   {k}") for ln in lines) for k in ("distance", "end2end", "checked on 4000 images", "int8 input"))
    assert any("8x384 qat student: step 0 identical with either teacher for seeds [0, 1]" in ln for ln in lines)
    assert any("8x384: the W8A8 student starts from the floating-point student's weights (1 shared tensors equal" in ln for ln in lines)
    assert sum(ln.startswith("PASS  ptq") for ln in lines) == 4 and sum(ln.startswith("PASS  recipe") for ln in lines) == 7
    assert any("12 of 12 runs done and evaluated" in ln for ln in lines)
    assert any(ln.startswith("INFO  weights") and "w8a8 30.52 MiB" in ln for ln in lines)
    # break it: a teacher-dependent step 0, a PTQ of an older export, another learning rate, a missing evaluation
    from safetensors.torch import save_file
    import torch

    save_file({"w": torch.zeros(2, 3), "w_scale": torch.ones(2, 1)}, str(out / "trajectories" / f"{Q}L8_D384_x1-none-w8a8qat_s1" / "step_00000000" / "student.safetensors"))
    save_file({"w": torch.zeros(2, 3)}, str(out / "trajectories" / f"{P}L8_D384_x1-none_s0" / "step_00000010" / "student.safetensors"))
    cfg = out / "hydra" / "distill" / f"{Q}L8_D384_x1-none_s1" / ".hydra" / "config.yaml"
    cfg.write_text(cfg.read_text().replace("lr: 0.001", "lr: 0.01"))
    import shutil

    shutil.rmtree(out / "trajectories" / f"{P}L8_D384_x1-none-w8a8qat_s0" / "step_00000000" / "eval")
    time.sleep(0.01)  # a later, partial result of one task (the latest result of a task counts)
    lmms(out / "lmms_eval" / "control_full" / "gemma4_mobile_e2b" / "later", 0.7, limit=2, tasks={"pope": SIX["pope"]})
    qc = out / "checks" / "quant_teacher_e2b.json"
    q = json.load(open(qc))
    del q["image_source"], q["checks"]["layers"]  # an earlier version of the check
    json.dump(q, open(qc, "w"))
    r = qcheck(out)
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
    assert r.returncode == 1
    assert any("Google's on-device model" in ln and ln.endswith("missing pope (2 of 4 questions)") for ln in fails)
    assert any("from an earlier version of scripts/check_quant_teacher.py" in ln for ln in fails)
    assert any(ln.startswith("FAIL  teacher   layers: not in") for ln in fails)
    assert any("8x384 qat student: step 0 identical with either teacher for seeds [0]; DIFFERS for [1]" in ln for ln in fails)
    assert any(f"{P}L8_D384_x1-none-w8a8ptq_s0: source" in ln for ln in fails)
    assert any(f"{Q}L8_D384_x1-none_s1: differs from the floating-point seed-0 run in task.optimizer.lr: 0.001 -> 0.01" in ln for ln in fails)
    assert any(f"{P}L8_D384_x1-none-w8a8qat_s0/step_00000000: textvqa_val" in ln for ln in fails)


def test_raw_scores_quant(tmp_path):
    import csv

    out = quant_study(tmp_path)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out)], capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(open(out / "tables" / "raw_scores.csv")))
    assert rows[1]["model"] == "teacher W8A8 (Google)" and float(rows[1]["pope"]) == 78.0
    got = {(r["teacher_precision"], r["student_precision"], r["snapshot"], r["seed"]): r for r in rows if r["model"] == "8x384"}
    assert set(got) == {(t, s, "final", str(i)) for t in ("fp", "w8a8") for s in ("fp", "qat", "ptq") for i in (0, 1)} | {("fp", "qat", "step 0", "0")}
    assert float(got["w8a8", "ptq", "final", "1"]["chartqa"]) == 40.0 and float(got["fp", "qat", "step 0", "0"]["pope"]) == 30.0
    assert got["fp", "fp", "final", "0"]["weight_bytes"] == "60000000" and got["w8a8", "qat", "final", "0"]["weight_bytes"] == "32000000"
    assert "30.5" in r.stdout and "mean ± sd" in r.stdout  # W8A8 weights in MiB; a seed summary per condition
