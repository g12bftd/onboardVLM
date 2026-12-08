"""Study launcher and node packing: four one-GPU training runs per node job, longest runs together."""

import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(tmp_path):
    return {**os.environ, "ONBOARD_VLM_ROOT": str(tmp_path), "ONBOARD_VLM_OUT": str(tmp_path / "out"),
            "SLURM_LOG_DIR": str(tmp_path / "logs"), "CONDA_BASE": "/nonexistent", "PATH": "/usr/bin:/bin"}


def test_grid_is_packed_four_runs_per_node_longest_first(tmp_path):
    out = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), "--account", "x", "--study", "grid",
                          "--seeds", "0", "--dry-run", "--", "allow_missing_sources=true"],
                         capture_output=True, text=True, env=_env(tmp_path), check=True).stderr
    packs = [ln.split(": ", 1)[1].split() for ln in out.splitlines() if "submit   ovlm-pack-" in ln]
    assert len(packs) == 5 and all(len(p) == 4 for p in packs)
    cost = [[int(a) * int(b) for a, b in (re.search(r"_L(\d+)_D(\d+)_", r).groups() for r in p)] for p in packs]
    flat = [c for p in cost for c in p]
    assert flat == sorted(flat, reverse=True) and packs[0][0].startswith("lit_e2b_it_full280_mse_mx0.0_lr0.001_L16_D768")
    evals = [ln for ln in out.splitlines() if "submit   ovlm-eval-grid" in ln]  # one evaluation job per node job, after it
    pack_names = [ln.split()[1] for ln in out.splitlines() if "submit   ovlm-pack-" in ln]
    assert sorted(ln.split(" after <")[1].split(">")[0] for ln in evals) == sorted(pack_names)
    assert all("--require_trained" in ln for ln in evals)
    assert not (tmp_path / "logs" / "packs").exists()  # a dry run writes nothing


def test_pack_job_runs_one_process_per_gpu_and_fails_if_any_fails(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text('#!/bin/bash\n[ "$1" = "-L" ] && { for i in 0 1 2 3; do echo "GPU $i"; done; exit 0; }\necho 00000009:01:00.0\n')
    (bin_ / "nvidia-smi").chmod(0o755)
    conda = tmp_path / "conda" / "etc" / "profile.d"
    conda.mkdir(parents=True)
    (conda / "conda.sh").write_text("conda() { :; }\n")
    probe = tmp_path / "probe.py"
    probe.write_text("import os, sys\nprint('GPU', os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:])\nsys.exit(3 if 'fail' in sys.argv else 0)\n")
    spec = tmp_path / "spec.txt"
    spec.write_text(f"runA {probe} seed=0 a=1\nrunB {probe} seed=1\nrunC {probe} fail\n")
    env = {**_env(tmp_path), "PATH": f"{bin_}:{os.environ['PATH']}", "CONDA_BASE": str(tmp_path / "conda"), "ONBOARD_VLM_CODE": ROOT,
           "SLURM_JOB_ID": "42"}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "run_pack.sbatch"), str(spec)], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "FAILED runC (exit 3)" in r.stdout and "done   runA" in r.stdout
    logs = {p.name: p.read_text().strip() for p in (tmp_path / "logs" / "slurm").glob("*-42.out")}
    assert logs == {"runA-42.out": "GPU 0 ['seed=0', 'a=1']", "runB-42.out": "GPU 1 ['seed=1']", "runC-42.out": "GPU 2 ['fail']"}


P = "lit_e2b_it_full280_mse_mx0.0_lr0.001_"
SEED0 = ["+experiment=lit/base", "teacher=gemma4_e2b", "input=full280", "objective=mse", "data_module.collator.mixup_alpha=0.0",
         "task.optimizer.lr=0.001", "student.num_hidden_layers=8", "student.hidden_size=384", "student.share_every=1",
         "student.share_transform=none", "seed=0", "allow_missing_sources=true"]


def _fake_slurm(tmp_path):
    """sbatch / squeue stand-ins: sbatch records '<id> <job name> <dependency> <args>'; squeue lists every job as queued."""
    bin_ = tmp_path / "fakebin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "submitted"
    (bin_ / "sbatch").write_text(f"""#!/bin/bash
n=$(( $(wc -l < {log} 2>/dev/null || echo 0) + 101 )); name=""; dep="-"; rest=()
for a in "$@"; do case "$a" in --job-name=*) name="${{a#*=}}" ;; --dependency=*) dep="${{a#*=}}" ;; --[a-z]*=*) ;; *) rest+=("$a") ;; esac; done
echo "$n $name $dep ${{rest[*]}}" >> {log}; echo "$n;cluster"
""")
    (bin_ / "squeue").write_text(f"#!/bin/bash\n[ -f {log} ] && awk '{{print $1, $2}}' {log}; exit 0\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    return bin_, log


def _launch(tmp_path, *args, bin_=None):
    env = {**_env(tmp_path), "ONBOARD_VLM_OUT": str(tmp_path / "out")}
    if bin_:
        env["PATH"] = f"{bin_}:{env['PATH']}"
    return subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), *args], capture_output=True, text=True, env=env)


def _seed0_run(tmp_path, overrides=SEED0):
    """A trained, evaluated seed-0 run of 8 x 384 (teacher init) with its saved overrides; the teacher references."""
    out = tmp_path / "out"
    run = f"{P}L8_D384_x1-none_s0"
    for st in ("step_00000000", "step_00000010"):
        d = out / "trajectories" / run / st / "eval" / "lmms" / "m"
        d.mkdir(parents=True)
        (d / "r_results.json").write_text(json.dumps({"results": {t: {} for t in ("textvqa_val", "chartqa", "pope", "cv_bench_2d",
                                                                                      "cv_bench_3d", "vizwiz_vqa_val")}}))
    (out / "students" / run).mkdir(parents=True)
    (out / "students" / run / "student.safetensors").write_bytes(b"x")
    h = out / "hydra" / "distill" / run / ".hydra"
    h.mkdir(parents=True)
    (h / "overrides.yaml").write_text("".join(f"- {o}\n" for o in overrides))
    for sub in ("lmms", "lmms_blind"):
        d = out / "trajectories" / "_teacher_e2b" / "eval" / sub / "m"
        d.mkdir(parents=True)
        (d / "r_results.json").write_text((out / "trajectories" / run / "step_00000000" / "eval" / "lmms" / "m" / "r_results.json").read_text())


STUDY = ["--account", "x", "--study", "grid", "--depths", "8", "--widths", "384", "--seeds", "0,1,2", "--evals", "lmms",
         "--lmms-steps", "first,last", "--lmms-tasks", "six"]


def test_new_runs_must_have_the_seed0_recipe(tmp_path):
    """Seeds 1, 2 and random-init runs take seed 0's overrides; one left out (here allow_missing_sources) stops everything."""
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    r = _launch(tmp_path, *STUDY, bin_=bin_)
    assert r.returncode == 3 and not log.exists()
    assert "RECIPE   " + P + "L8_D384_x1-none_s1 differs from " + P + "L8_D384_x1-none_s0: allow_missing_sources: true -> <unset>" in r.stderr
    r = _launch(tmp_path, *STUDY, "--init", "random", "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 0 and "RECIPE" not in r.stderr, r.stderr  # random init: only student.init and the name differ
    assert "train    " + P + "L8_D384_x1-none-random_s0 (new)" in r.stderr


def test_jobs_are_chains_of_attempts_and_evaluations_wait_for_training(tmp_path):
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    r = _launch(tmp_path, *STUDY, "--first-seeds", "0", "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 0, r.stderr
    jobs = [ln.split(" ", 3) for ln in log.read_text().splitlines()]
    pack = [j for j in jobs if j[1].startswith("ovlm-pack-")]
    ev = [j for j in jobs if j[1].startswith("ovlm-eval-grid")]
    # attempt k waits for attempts 1 .. k-1 to fail; the evaluation waits for every training attempt to end
    assert [j[2] for j in pack] == ["-", "afternotok:101", "afternotok:101:102"]
    assert [j[2] for j in ev] == ["afterany:101:102:103", "afternotok:104", "afternotok:104:105"]
    spec = (tmp_path / "logs" / "packs" / f"{pack[0][1]}.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in spec] == [f"{P}L8_D384_x1-none_s1", f"{P}L8_D384_x1-none_s2"]
    assert spec[0].split()[1:] == ["run_distill.py", *SEED0[:-2], "seed=1", "allow_missing_sources=true"]
    # seeds 1 and 2: the final export only (--first-seeds 0); seed 0's two snapshots are already evaluated
    assert "--lmms_steps last" in ev[0][3] and "--require_trained" in ev[0][3] and "--lmms_tasks six" in ev[0][3]
    assert "done     evaluation of " + P + "L8_D384_x1-none_s0" in r.stderr
    # again while everything is queued: nothing new
    r = _launch(tmp_path, *STUDY, "--first-seeds", "0", "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 0 and len(log.read_text().splitlines()) == len(jobs)
    assert "training: 1 trained, 2 queued, 0 submitted" in r.stderr and "evaluation (run x VLM): 1 done, 2 queued, 0 submitted" in r.stderr


def test_launcher_loads_the_paths_itself_and_needs_a_usable_python(tmp_path):
    env = {k: v for k, v in _env(tmp_path).items() if k not in ("ONBOARD_VLM_OUT", "SLURM_LOG_DIR")}  # paths.sh not sourced
    cmd = ["bash", os.path.join(ROOT, "scripts", "slurm", "submit_shrink_study.sh"), "--study", "checks", "--status"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert f"{tmp_path}/outputs/lmms_eval/dummy/yes" in r.stderr  # paths.sh: $ONBOARD_VLM_ROOT/outputs
    py = tmp_path / "oldpy"
    py.mkdir()
    (py / "python3").write_text("#!/bin/bash\nexit 1\n")  # e.g. the system python3 of a login node, too old for the code
    (py / "python3").chmod(0o755)
    r = subprocess.run(cmd, capture_output=True, text=True, env={**env, "PATH": f"{py}:/usr/bin:/bin"})
    assert r.returncode == 2 and "no usable Python" in r.stderr


def test_checks_study_submits_what_is_missing(tmp_path):
    d = tmp_path / "out" / "lmms_eval" / "dummy" / "yes" / "m"
    d.mkdir(parents=True)
    (d / "r_results.json").write_text(json.dumps({"results": {"pope": {}, "chartqa": {}}}))
    r = _launch(tmp_path, "--study", "checks", "--status")
    assert r.returncode == 0, r.stderr
    sub = {ln.split()[1]: ln for ln in r.stderr.splitlines() if ln.startswith("  submit")}
    assert set(sub) == {f"ovlm-dummy-{x}" for x in ("yes", "no", "unanswerable", "A", "B", "C", "D")} | {"ovlm-control-gemma4"}
    assert "--tasks vizwiz_vqa_val,textvqa_val " in sub["ovlm-dummy-yes"]  # pope and chartqa are done
    assert "--model gemma4 " in sub["ovlm-control-gemma4"] and "--tasks textvqa_val,chartqa,pope,cv_bench_2d,cv_bench_3d,vizwiz_vqa_val " in sub[
        "ovlm-control-gemma4"]


def test_pack_job_resumes_and_skips_runs(tmp_path):
    """run_pack.sbatch: a trained run is skipped, so is one a running job holds; an interrupted run resumes from its newest
    checkpoint (quoted for Hydra), a new one starts."""
    code = tmp_path / "code"
    (code / "scripts").mkdir(parents=True)
    (code / "scripts" / "paths.sh").write_text(open(os.path.join(ROOT, "scripts", "paths.sh")).read())
    (code / "run_distill.py").write_text("import os, sys\nprint('GPU', os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:])\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "nvidia-smi").write_text('#!/bin/bash\n[ "$1" = "-L" ] && { for i in 0 1 2 3; do echo "GPU $i"; done; exit 0; }\necho 00000009:01:00.0\n')
    (bin_ / "squeue").write_text('#!/bin/bash\n[[ " $* " == *" 555 "* ]] && echo "555 R"; exit 0\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    conda = tmp_path / "conda" / "etc" / "profile.d"
    conda.mkdir(parents=True)
    (conda / "conda.sh").write_text("conda() { :; }\n")
    out = tmp_path / "outputs"  # paths.sh: $ONBOARD_VLM_ROOT/outputs
    (out / "students" / "done").mkdir(parents=True)
    (out / "students" / "done" / "student.safetensors").write_bytes(b"x")
    (out / "locks").mkdir()
    (out / "locks" / "held").write_text("555")
    (out / "locks" / "stale").write_text("444")
    ck = out / "checkpoints" / "stale"
    ck.mkdir(parents=True)
    (ck / "stale-epoch=03-step=1500.ckpt").write_bytes(b"x")
    spec = tmp_path / "spec.txt"
    spec.write_text("".join(f"{r} run_distill.py seed=0\n" for r in ("done", "held", "stale", "new")))
    env = {**_env(tmp_path), "PATH": f"{bin_}:{os.environ['PATH']}", "CONDA_BASE": str(tmp_path / "conda"), "ONBOARD_VLM_CODE": str(code),
           "SLURM_JOB_ID": "42"}
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "run_pack.sbatch"), str(spec)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "trained done: skipped" in r.stdout and "busy    held: running job 555" in r.stdout and "resume  stale from" in r.stdout
    logs = {p.name: p.read_text().strip() for p in (tmp_path / "logs" / "slurm").glob("*-42.out")}
    assert logs == {"stale-42.out": f"GPU 0 ['seed=0', \"resume_ckpt='{ck}/stale-epoch=03-step=1500.ckpt'\", 'validate_at_start=false']",
                    "new-42.out": "GPU 1 ['seed=0']"}
    assert (out / "locks" / "stale").read_text().strip() == "42" and (out / "locks" / "held").read_text().strip() == "555"


def test_quant_study_is_the_cartesian_product_plus_ptq(tmp_path):
    r = _launch(tmp_path, "--study", "quant", "--sizes", "8x384", "--list")
    assert r.returncode == 0, r.stderr
    got = dict(ln.split("|", 1) for ln in r.stdout.splitlines())
    Q = P.replace("_e2b_it_", "_e2b_it_w8a8_")
    assert list(got) == [f"{P}L8_D384_x1-none", f"{P}L8_D384_x1-none-w8a8qat", f"{Q}L8_D384_x1-none", f"{Q}L8_D384_x1-none-w8a8qat",
                         f"{P}L8_D384_x1-none-w8a8ptq", f"{Q}L8_D384_x1-none-w8a8ptq"]
    assert got[f"{P}L8_D384_x1-none"] == " ".join(SEED0[:-2])  # the grid's own run
    assert got[f"{P}L8_D384_x1-none-w8a8qat"].endswith(f"student.quant=w8a8 experiment_name={P}L8_D384_x1-none-w8a8qat")
    assert "teacher=gemma4_e2b_w8a8 " in got[f"{Q}L8_D384_x1-none"] and "experiment_name" not in got[f"{Q}L8_D384_x1-none"]
    assert got[f"{Q}L8_D384_x1-none-w8a8ptq"] == f"ptq:{Q}L8_D384_x1-none teacher=gemma4_e2b_w8a8"
    assert _launch(tmp_path, "--study", "grid", "--init", "random", "--quant", "w8a8", "--list").returncode == 2
    assert _launch(tmp_path, "--study", "quant", "--quant", "w8a8", "--list").returncode == 2


def test_quant_study_jobs(tmp_path):
    """PTQ waits for its sources' training; QAT runs are held to the floating-point seed-0 recipe; step 0 is evaluated
    once (the W8A8 student of the floating-point teacher); the W8A8 teacher gets its own reference."""
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    args = ["--account", "x", "--study", "quant", "--sizes", "8x384", "--seeds", "0,1", "--evals", "lmms", "--lmms-steps", "first,last",
            "--lmms-tasks", "six", "--first-seeds", "0"]
    r = _launch(tmp_path, *args, bin_=bin_)
    assert r.returncode == 3 and "RECIPE   " + P + "L8_D384_x1-none-w8a8qat_s0 differs from " + P + "L8_D384_x1-none_s0: allow_missing_sources" in r.stderr
    r = _launch(tmp_path, *args, "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 0 and "RECIPE" not in r.stderr, r.stderr
    jobs, attempts = {}, {}  # job name -> its first attempt; name -> every attempt's id
    for j in (ln.split(" ", 3) for ln in log.read_text().splitlines()):
        jobs.setdefault(j[1], j)
        attempts.setdefault(j[1], []).append(int(j[0]))
    ptq = [j for n, j in jobs.items() if n.startswith("ovlm-ptq-quant")]
    packs = {i for n, ids in attempts.items() if n.startswith("ovlm-pack-quant") for i in ids}
    assert len(ptq) == 1 and ptq[0][2].startswith("afterany:") and set(map(int, ptq[0][2][9:].split(":"))) == packs
    assert f"--runs {P}L8_D384_x1-none_s0 {P}L8_D384_x1-none_s1" in ptq[0][3] and "--steps last" in ptq[0][3]
    assert "teacher=gemma4_e2b_w8a8" not in jobs["ovlm-eval-teacher-e2b_w8a8"][3] and "--teacher_config gemma4_e2b_w8a8" in jobs["ovlm-eval-teacher-e2b_w8a8"][3]
    evals = [j[3] for n, j in jobs.items() if n.startswith("ovlm-eval-quant")]
    first = [e for e in evals if "--lmms_steps first,last" in e]
    assert len(first) == 1 and f"{P}L8_D384_x1-none-w8a8qat_s0 " in first[0] + " " and "_it_w8a8_" not in first[0]
    assert not any("eval_vlm" in e or "--vlm_id" in e for e in evals)  # one VLM: no cross-VLM evaluations between teacher precisions
