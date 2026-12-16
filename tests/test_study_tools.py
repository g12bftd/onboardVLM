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
PTQ_RUNS = (("w8a8", "rtn-pct"), ("w4", "gptq"))
WEIGHT_BYTES = {"bf16": 60_000_000, "w8a8": 32_000_000, "w4a8": 18_000_000, "w2a8": 11_000_000, "w8": 32_001_000, "w4": 18_001_000,
                "w2": 11_001_000}


def quant_study(tmp):
    """At 8 x 384, seeds 0, 1: the student of either teacher (bf16 / Google's W8A8), trained and evaluated; PTQ runs of
    the floating-point teacher's students (--study ptq); both teachers' references, the W8A8 teacher's check (v2) and
    Google's whole on-device model."""
    import torch
    from safetensors.torch import save_file

    out = tmp / "out"
    lmms(out / "trajectories" / "_teacher_e2b" / "eval" / "lmms", 0.8)
    lmms(out / "trajectories" / "_teacher_e2b_w8a8" / "eval" / "lmms", 0.78)
    lmms(out / "lmms_eval" / "control_full" / "gemma4_mobile_e2b", 0.7)  # Google's mobile model: lmms-eval's --output_path itself
    (out / "checks").mkdir(parents=True)
    json.dump({"version": 2, "images": 4000, "image_source": "corpus val split", "checks": {
        "scales": {"ok": True, "worst_relative_difference": 1e-3}, "int8": {"ok": True, "mismatched": 0},
        "tower": {"ok": True, "what": "ours vs transformers' mobile tower", "max_abs_difference": 0.0, "identical_fraction": 1.0},
        "distance": {"ok": None, "info": True, "lm_cosine_mean": 0.9, "per_source": {"cc12m": {"lm_cosine_mean": 0.9}}}},
        "int8_zero_input_fraction": {"mean_over_layers": 0.3, "max": 0.84}}, open(out / "checks" / "quant_teacher_e2b.json", "w"))
    w = torch.arange(6.0).reshape(2, 3)
    for t in ("fp", "w8a8"):
        for s in (0, 1):
            run = f"{P if t == 'fp' else Q}L8_D384_x1-none_s{s}"
            tr = out / "trajectories" / run
            for st in ("step_00000000", "step_00000010"):
                (tr / st).mkdir(parents=True)
                save_file({"w": w if st == "step_00000000" else w + s + (t == "w8a8")}, str(tr / st / "student.safetensors"))
                json.dump({"parameters": 30_000_000, "weight_bytes": WEIGHT_BYTES}, open(tr / st / "student_stats.json", "w"))
            lmms(tr / "step_00000010" / "eval" / "lmms", 0.6 if t == "fp" else 0.58)
            (out / "students" / run).mkdir(parents=True)
            (out / "students" / run / "student.safetensors").write_bytes(b"x")
            h = out / "hydra" / "distill" / run / ".hydra"
            h.mkdir(parents=True)
            (h / "config.yaml").write_text(f"seed: {s}\nexperiment_name: '${{...}}'\nteacher:\n  key: {'e2b_it' if t == 'fp' else 'e2b_it_w8a8'}\n"
                                           + ("  quant: google_w8a8\n" if t == "w8a8" else "") + "student:\n  init: teacher\n  quant: none\n"
                                           + "task:\n  optimizer:\n    lr: 0.001\n")
            (h / "overrides.yaml").write_text(f"- seed={s}\n")
    for fmt, m in PTQ_RUNS:
        for s in (0, 1):
            run = f"{P}L8_D384_x1-none-{fmt}ptq-{m}_s{s}"
            d = out / "trajectories" / run / "step_00000010"
            d.mkdir(parents=True)
            save_file({"w": w}, str(d / "student.safetensors"))
            json.dump({"parameters": 30_000_000, "quant": fmt, "deployed_bytes": WEIGHT_BYTES[fmt if fmt.endswith("a8") else fmt + "a8"],
                       "weight_bytes": WEIGHT_BYTES}, open(d / "student_stats.json", "w"))
            lmms(d / "eval" / "lmms", {"w8a8": 0.55, "w4": 0.4}[fmt])
            (out / "students" / run).mkdir(parents=True)
            (out / "students" / run / "student.safetensors").write_bytes(b"x")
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
    assert sum(ln.startswith("PASS  teacher") for ln in lines) == 5  # both references; scales, int8, tower
    assert any(ln.startswith("PASS  teacher   tower: ours vs transformers' mobile tower") for ln in lines)
    assert all(any(ln.startswith(f"INFO  teacher   {k}") for ln in lines) for k in ("distance", "checked on 4000 images", "int8 input"))
    assert any("8x384: step 0 identical with either teacher for seeds [0, 1]" in ln for ln in lines)
    assert sum(ln.startswith("PASS  recipe") for ln in lines) == 3  # fp s1, w8a8 s0, w8a8 s1 against fp s0
    assert any("4 of 4 runs trained and evaluated" in ln for ln in lines)
    # break it: a teacher-dependent step 0, another learning rate, a missing evaluation, an older or failed teacher check
    import shutil

    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(2, 3)}, str(out / "trajectories" / f"{Q}L8_D384_x1-none_s1" / "step_00000000" / "student.safetensors"))
    cfg = out / "hydra" / "distill" / f"{Q}L8_D384_x1-none_s1" / ".hydra" / "config.yaml"
    cfg.write_text(cfg.read_text().replace("lr: 0.001", "lr: 0.01"))
    shutil.rmtree(out / "trajectories" / f"{P}L8_D384_x1-none_s1" / "step_00000010" / "eval")
    time.sleep(0.01)  # a later, partial result of one task (the latest result of a task counts)
    lmms(out / "lmms_eval" / "control_full" / "gemma4_mobile_e2b" / "later", 0.7, limit=2, tasks={"pope": SIX["pope"]})
    qc = out / "checks" / "quant_teacher_e2b.json"
    q = json.load(open(qc))
    q["checks"]["tower"]["ok"] = False
    json.dump(q, open(qc, "w"))
    r = qcheck(out)
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
    assert r.returncode == 1
    assert any("Google's on-device model" in ln and ln.endswith("missing pope (2 of 4 questions)") for ln in fails)
    assert any(ln.startswith("FAIL  teacher   tower:") for ln in fails)
    assert any("8x384: step 0 identical with either teacher for seeds [0]; DIFFERS for [1]" in ln for ln in fails)
    assert any(f"{Q}L8_D384_x1-none_s1: differs from the floating-point teacher's seed-0 run in task.optimizer.lr: 0.001 -> 0.01" in ln for ln in fails)
    assert any(f"{P}L8_D384_x1-none_s1/step_00000010: textvqa_val" in ln for ln in fails)
    q["version"] = 1
    del q["checks"]["tower"]
    json.dump(q, open(qc, "w"))
    fails = [ln for ln in qcheck(out).stdout.splitlines() if ln.startswith("FAIL")]
    assert any("from an earlier version of scripts/check_quant_teacher.py" in ln for ln in fails)
    assert any(ln.startswith("FAIL  teacher   tower: not in") for ln in fails)


def test_raw_scores_quant(tmp_path):
    import csv

    out = quant_study(tmp_path)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out)], capture_output=True, text=True, check=True)
    rows = list(csv.DictReader(open(out / "tables" / "raw_scores.csv")))
    assert rows[1]["model"] == "teacher W8A8 (Google)" and float(rows[1]["pope"]) == 78.0
    got = {(r["teacher_precision"], r["student_precision"], r["ptq_method"], r["seed"]): r for r in rows if r["model"] == "8x384"}
    assert set(got) == {(t, "fp", "", str(i)) for t in ("fp", "w8a8") for i in (0, 1)} | {("fp", f, m, str(i)) for f, m in PTQ_RUNS for i in (0, 1)}
    assert all(x["snapshot"] == "final" for x in got.values())
    assert float(got["w8a8", "fp", "", "1"]["chartqa"]) == 58.0 and float(got["fp", "w4", "gptq", "0"]["pope"]) == 40.0
    assert got["fp", "fp", "", "0"]["weight_bytes"] == "60000000" and got["fp", "w8a8", "rtn-pct", "0"]["weight_bytes"] == "32000000"
    assert got["fp", "w4", "gptq", "1"]["weight_bytes"] == "18001000"  # weight-only: its own bytes (the a8 tensors + the float clip)
    assert got["fp", "w4", "gptq", "1"]["peak_bytes"] == ""  # no export config here: no memory model (test_raw_scores_memory)
    assert "17.2" in r.stdout and "mean ± sd" in r.stdout  # W4 weights in MiB; a seed summary per condition


def test_raw_scores_memory(tmp_path):
    """The memory columns: the memory model of each row's architecture (from its export's student_config.json) in the
    row's precision, at the worst-case image of the memory budget (layer-wise and resident weights; the attention of
    --memory_attention); the teacher rows: the teacher's tower in bf16 and Google's W8A8."""
    import csv

    from onboard_vlm.memory_model import max_patches, spec_from_config, student_memory, teacher_spec

    out = tmp_path / "out"
    lmms(out / "trajectories" / "_teacher_e2b" / "eval" / "lmms", 0.8)
    lmms(out / "trajectories" / "_teacher_e2b_w8a8" / "eval" / "lmms", 0.78)
    tiny = {"vision_hidden": 48, "vision_layers": 3}
    for L, D, suffix in ((2, 24, ""), (2, 24, "-w4a8ptq-gptq-pct"), (3, 48, "")):
        st = out / "trajectories" / f"{P}L{L}_D{D}_x1-none{suffix}_s0" / "step_00000010"
        st.mkdir(parents=True)
        cfg = {"name": "gemma4_shrink", "num_hidden_layers": L, "hidden_size": D, "init": "teacher", "out_dim": 48, "tiny": tiny}
        json.dump(cfg if not suffix else {**cfg, "quant": "w4a8"}, open(st / "student_config.json", "w"))
        lmms(st / "eval" / "lmms", 0.5)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out), "--memory_budget", "140",
                        "--memory_attention", "fused"], capture_output=True, text=True, check=True)
    rows = {(x["model"], x["student_precision"]): x for x in csv.DictReader(open(out / "tables" / "raw_scores.csv"))}
    N = max_patches(140)
    for (L, D), prec in (((2, 24), "fp"), ((2, 24), "w4a8"), ((3, 48), "fp")):
        spec = spec_from_config({"name": "gemma4_shrink", "num_hidden_layers": L, "hidden_size": D, "out_dim": 48, "tiny": tiny})
        want, res = student_memory(spec, prec, N, attention="fused"), student_memory(spec, prec, N, attention="fused", weights="resident")
        row = rows[f"{L}x{D}", prec]
        assert int(row["peak_bytes"]) == want["peak_bytes"] and int(row["resident_peak_bytes"]) == res["peak_bytes"] > want["peak_bytes"]
        assert int(row["weight_bytes"]) == want["weight_bytes"]
    assert int(rows["2x24", "w4a8"]["weight_bytes"]) < int(rows["2x24", "fp"]["weight_bytes"])
    t = teacher_spec({"tiny": tiny})
    for name, prec in (("teacher", "fp"), ("teacher W8A8 (Google)", "w8a8")):
        want = student_memory(t, prec, N, attention="fused")
        assert (int(rows[name, ""]["peak_bytes"]), int(rows[name, ""]["weight_bytes"]), int(rows[name, ""]["params"])) == \
            (want["peak_bytes"], want["weight_bytes"], want["parameters"])
    assert f"worst-case image of 140 tokens ({N} patches), attention fused" in r.stdout


LOOP_TINY = {"vision_hidden": 48, "vision_layers": 4}
LOOP = f"{P}L4_D24_x2-none-loop"  # a block of 2 layers looped twice


def loop_study(tmp):
    """--study loop at 4 x 24 with a block of 2 (seeds 0, 1): the looped runs and the untied 2- and 4-layer runs, each
    with real exports of the tiny teacher's students (step 0, the end of training, the best checkpoint), its saved
    config and its final evaluation."""
    import torch

    from onboard_vlm.registry import build_student
    from onboard_vlm.students.io import save_student

    out = tmp / "out"
    base = {"name": "gemma4_shrink", "tiny": LOOP_TINY, "out_dim": 48, "hidden_size": 24, "init": "teacher", "share_transform": "none"}
    runs = {f"{P}L2_D24_x1-none": {**base, "num_hidden_layers": 2}, f"{P}L4_D24_x1-none": {**base, "num_hidden_layers": 4},
            LOOP: {**base, "num_hidden_layers": 4, "share_every": 2, "share_pattern": "cycle"}}
    for name, cfg in runs.items():
        for s in (0, 1):
            run = f"{name}_s{s}"
            torch.manual_seed(0)  # the same tiny teacher every time
            m = build_student(cfg)
            tr = out / "trajectories" / run
            save_student(str(tr / "step_00000000"), m, cfg)
            with torch.no_grad():
                for p in m.parameters():
                    p.mul_(1.0 + 0.01 * (s + 1))
            save_student(str(tr / "step_00000010"), m, cfg)
            save_student(str(out / "students" / run), m, cfg)
            lmms(tr / "step_00000010" / "eval" / "lmms", 0.5 + 0.01 * s)
            h = out / "hydra" / "distill" / run / ".hydra"
            h.mkdir(parents=True)
            (h / "config.yaml").write_text(json.dumps({"seed": s, "experiment_name": name, "student": cfg, "task": {"optimizer": {"lr": 0.001}}}))
            (h / "overrides.yaml").write_text(f"- seed={s}\n")
    return out


def lcheck(out, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_study.py"), "--root", str(out), "--study", "loop", "--sizes", "4x24",
                           "--loop-blocks", "2", "--seeds", "0,1", *extra], capture_output=True, text=True)


def test_check_study_loop(tmp_path):
    """check_study.py --study loop: step 0 is the same for every seed and is the untied 2-layer student's export, layer j
    as its layer j mod 2 (the saved tensors themselves); the recipe is the untied 4-layer run's but for the sharing;
    every run trained and evaluated. Each check fails when it should."""
    import torch
    from safetensors.torch import load_file, save_file

    out = loop_study(tmp_path)
    r = lcheck(out)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert any(ln.startswith("PASS  step 0") and "4x24 looped 2 x 2: seeds [0, 1] identical" in ln for ln in lines)
    assert any(ln.startswith("PASS  step 0") and f"{LOOP}_s0: all" in ln and f"tensors are {P}L2_D24_x1-none_s0's at step 0, layer j as its layer j mod 2"
               in ln for ln in lines)
    assert sum(ln.startswith("PASS  recipe") and "a block of 2 layers looped 2 times, otherwise the recipe of" in ln for ln in lines) == 2
    assert any(ln.startswith("INFO  params") and "L4_D24_x2-none-loop_s0" in ln for ln in lines)
    assert any(ln.startswith("PASS  complete") and "6 of 6 runs trained and evaluated" in ln for ln in lines)
    f = out / "trajectories" / f"{LOOP}_s1" / "step_00000000" / "student.safetensors"
    t = load_file(str(f))
    k = next(n for n in t if n.startswith("encoder.encoder.layers.3.") and "layernorm" in n)  # a norm of the second pass
    save_file({**t, k: t[k] + 1.0}, str(f))
    t0 = out / "trajectories" / f"{LOOP}_s0" / "step_00000000" / "student.safetensors"
    save_file({**t, k: t[k] + 1.0}, str(t0))
    cfg = out / "hydra" / "distill" / f"{LOOP}_s1" / ".hydra" / "config.yaml"
    c = json.loads(cfg.read_text())
    c["student"]["share_transform"], c["task"]["optimizer"]["lr"] = "linear", 0.01
    cfg.write_text(json.dumps(c))
    import shutil

    shutil.rmtree(out / "trajectories" / f"{P}L2_D24_x1-none_s1" / "step_00000010" / "eval")
    r = lcheck(out)
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAIL")]
    assert r.returncode == 1
    assert any(f"{LOOP}_s0: 1 of" in ln and f"tensors are not {P}L2_D24_x1-none_s0's" in ln and k in ln for ln in fails), fails
    assert any(f"{LOOP}_s1: sharing cycle x2 linear instead of cycle x2 none" in ln and "task.optimizer.lr: 0.001 -> 0.01" in ln for ln in fails)
    assert any(ln.startswith("FAIL  complete") and "5 of 6 runs" in ln and f"{P}L2_D24_x1-none_s1/step_00000010" in ln for ln in fails)
    assert torch.equal(load_file(str(f))[k], load_file(str(t0))[k])


def test_raw_scores_loop(tmp_path):
    """raw_scores.py: a looped student is its own row, <L>x<D> loop<k>; its parameters and weight bytes are its own
    (the block's tensors once, every layer's norms), its peaks the untied student's of the same depth (the memory
    model of its export's config)."""
    import csv

    out = loop_study(tmp_path)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out)], capture_output=True, text=True, check=True)
    rows = {}
    for x in csv.DictReader(open(out / "tables" / "raw_scores.csv")):
        if x["snapshot"] == "final":
            rows.setdefault(x["model"], []).append(x)
    assert set(rows) == {"2x24", "4x24", "4x24 loop2"} and all(len(v) == 2 for v in rows.values())
    stats = {n: json.load(open(out / "students" / f"{r}_s0" / "student_stats.json"))["parameters"]
             for n, r in (("2x24", f"{P}L2_D24_x1-none"), ("4x24", f"{P}L4_D24_x1-none"), ("4x24 loop2", LOOP))}
    assert all(int(rows[n][0]["params"]) == stats[n] for n in rows)
    assert stats["2x24"] < stats["4x24 loop2"] == stats["2x24"] + 2 * 4 * 24 < stats["4x24"]  # + the norms of the second pass
    one = {n: rows[n][0] for n in rows}
    assert int(one["2x24"]["weight_bytes"]) < int(one["4x24 loop2"]["weight_bytes"]) < int(one["4x24"]["weight_bytes"])
    assert one["4x24 loop2"]["peak_bytes"] == one["4x24"]["peak_bytes"] != ""
    assert int(one["4x24"]["resident_peak_bytes"]) - int(one["4x24 loop2"]["resident_peak_bytes"]) == \
        int(one["4x24"]["weight_bytes"]) - int(one["4x24 loop2"]["weight_bytes"])


def test_raw_scores_and_plots_name_qat_and_loop_runs(tmp_path):
    """QAT runs (-<fmt>qat) are rows of their student precision with Q = QAT; looped runs rows of their own; the plot
    script parses both names."""
    import csv

    out = tmp_path / "out"
    for run in (f"{P}L12_D384_x1-none-w4a8qat_s0", f"{P}L12_D384_x1-none-w8qat_s0", f"{P}L12_D384_x6-none-loop_s2", f"{P}L12_D384_x6-none_s0"):
        lmms(out / "trajectories" / run / "step_00000010" / "eval" / "lmms", 0.5)
        (out / "students" / run).mkdir(parents=True)
        (out / "students" / run / "student.safetensors").write_bytes(b"x")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out)], capture_output=True, text=True, check=True)
    rows = [(x["model"], x["student_precision"], x["ptq_method"], x["seed"]) for x in csv.DictReader(open(out / "tables" / "raw_scores.csv"))
            if x["snapshot"] == "final"]
    assert sorted(rows) == sorted([("12x384", "w4a8", "QAT", "0"), ("12x384", "w8", "QAT", "0"), ("12x384 loop2", "fp", "", "2")])  # MiniViT x6: not a study row
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        import plot_study as ps
    finally:
        sys.path.remove(os.path.join(ROOT, "scripts"))
    q, lp, fp = (ps.name_fields(f"{P}L12_D384_{x}") for x in ("x1-none-w4a8qat", "x6-none-loop", "x1-none"))
    assert q["sprec"] == "w4a8 QAT" and (q["L"], q["D"]) == (fp["L"], fp["D"]) == (lp["L"], lp["D"])
    assert lp["block"] == 2 and fp["block"] == 12 and "looped: 2 layers x 6" in lp["loop"] and fp["loop"] == "" and lp["sprec"] == fp["sprec"]


def test_raw_scores_selections(tmp_path):
    """--models / --init / --final select student rows (references always shown); an unknown model name is reported."""
    import csv

    out = study(tmp_path)

    def table(*args):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "raw_scores.py"), "--root", str(out), *args], capture_output=True,
                           text=True, check=True)
        return r, [(x["model"], x["init"], x["snapshot"], x["seed"]) for x in csv.DictReader(open(out / "tables" / "raw_scores.csv"))]

    refs = [("teacher", "", "", ""), ("teacher (lmms-eval gemma4)", "", "", ""), ("blind (grey images)", "", "", ""), ("always 'yes'", "", "", "")]
    _, rows = table()
    assert len(rows) == 4 + 7  # teacher init: step 0 (seed 0) + final x 2; random: (step 0 + final) x 2
    _, rows = table("--models", "16x768", "--init", "teacher", "--final")
    assert rows == refs + [("16x768", "teacher", "final", "0"), ("16x768", "teacher", "final", "1")]
    _, rows = table("--init", "random")
    assert rows[4:] == [("16x768", "random", s, x) for s in ("step 0", "final") for x in ("0", "1")]
    r, rows = table("--models", "12x384,16x768", "--final")
    assert len(rows) == 4 + 4 and "--models: no evaluated student named ['12x384']" in r.stderr
