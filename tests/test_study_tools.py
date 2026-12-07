"""Size-study tools on a miniature output tree: the raw score table, the checks behind it, and trajectory_eval's
trained-only mode and named task sets."""

import json
import os
import subprocess
import sys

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
