"""Study launcher and node packing: four one-GPU training runs per node job, longest runs together."""

import json
import os
import re
import shutil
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
    """sbatch / squeue stand-ins: sbatch records '<id> <job name> <dependency> <args>' (and '<id> <every argument>' in
    <log>.args); squeue lists every job as queued ('<id> <name>', or '<id> <partition>' when asked for %P), or none
    with FAKE_SQUEUE_EMPTY set (they have all finished)."""
    bin_ = tmp_path / "fakebin"
    bin_.mkdir(exist_ok=True)
    log = tmp_path / "submitted"
    (bin_ / "sbatch").write_text(f"""#!/bin/bash
n=$(( $(wc -l < {log} 2>/dev/null || echo 0) + 101 )); name=""; dep="-"; rest=()
for a in "$@"; do case "$a" in --job-name=*) name="${{a#*=}}" ;; --dependency=*) dep="${{a#*=}}" ;; --[a-z]*=*) ;; *) rest+=("$a") ;; esac; done
echo "$n $name $dep ${{rest[*]}}" >> {log}; echo "$n $*" >> {log}.args; echo "$n;cluster"
""")
    (bin_ / "squeue").write_text(f"""#!/bin/bash
[ -z "${{FAKE_SQUEUE_EMPTY:-}}" ] || exit 0  # every job already finished
if [[ "$*" == *%P* ]]; then [ -f {log}.args ] && sed -E 's/^([0-9]+) .*--partition=([^ ]+).*/\\1 \\2/; t; s/^([0-9]+) .*/\\1 normal/' {log}.args; exit 0; fi
[ -f {log} ] && awk '{{print $1, $2}}' {log}; exit 0
""")
    for f in bin_.iterdir():
        f.chmod(0o755)
    return bin_, log


def _launch(tmp_path, *args, bin_=None, env_extra=None):
    env = {**_env(tmp_path), "ONBOARD_VLM_OUT": str(tmp_path / "out"), **(env_extra or {})}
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


def test_qat_and_loop_runs_must_have_the_float_runs_recipe(tmp_path):
    """QAT runs (--study qat) and looped runs (--study loop) take the recipe of the seed-0 floating-point untied run of
    their depth and width, but for student.quant / student.qat_from and student.share_every / student.share_pattern."""
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    ev = ["--evals", "lmms", "--lmms-steps", "first,last", "--lmms-tasks", "six", "--seeds", "0,1"]
    for args, run in ((["--study", "qat", "--sizes", "8x384", "--formats", "w4a8"], f"{P}L8_D384_x1-none-w4a8qat_s0"),
                      (["--study", "loop", "--sizes", "8x384", "--loop-blocks", "2"], f"{P}L8_D384_x4-none-loop_s1")):
        r = _launch(tmp_path, "--account", "x", *args, *ev, bin_=bin_)
        assert r.returncode == 3, r.stderr
        assert f"RECIPE   {run} differs from {P}L8_D384_x1-none_s0: allow_missing_sources: true -> <unset>" in r.stderr
        r = _launch(tmp_path, "--account", "x", *args, *ev, "--", "allow_missing_sources=true", bin_=bin_)
        assert r.returncode == 0 and "RECIPE" not in r.stderr, r.stderr
        assert f"train    {run} (new)" in r.stderr
    trained = [ln.split(" ", 3)[3] for ln in log.read_text().splitlines() if ln.split()[1].startswith("ovlm-pack-")]
    specs = "".join(open(p).read() for p in (tmp_path / "logs" / "packs").glob("*.txt"))
    assert trained and "student.quant=w4a8 student.qat_from=float" in specs
    assert "student.share_every=4 student.share_transform=none student.share_pattern=cycle" in specs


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


def test_quant_study_is_teacher_precision_only(tmp_path):
    """--study quant: the same student from Google's bf16 and W8A8 teachers (no quantized students: --study ptq)."""
    r = _launch(tmp_path, "--study", "quant", "--sizes", "8x384", "--list")
    assert r.returncode == 0, r.stderr
    got = dict(ln.split("|", 1) for ln in r.stdout.splitlines())
    Q = P.replace("_e2b_it_", "_e2b_it_w8a8_")
    assert list(got) == [f"{P}L8_D384_x1-none", f"{Q}L8_D384_x1-none"]
    assert got[f"{P}L8_D384_x1-none"] == " ".join(SEED0[:-2])  # the grid's own run
    assert got[f"{Q}L8_D384_x1-none"] == " ".join(SEED0[:-2]).replace("teacher=gemma4_e2b ", "teacher=gemma4_e2b_w8a8 ")
    for bad in (["--study", "quant", "--quant", "w8a8"], ["--study", "grid", "--init", "random", "--quant", "w8a8"]):
        assert _launch(tmp_path, *bad, "--list").returncode == 2  # --quant (QAT runs) is gone


def test_ptq_study_runs(tmp_path):
    """ptq_select: every format x default method (weight-only formats take the weight part); ptq: the given ones; the
    calibration set is in the name when it is not the default."""
    r = _launch(tmp_path, "--study", "ptq_select", "--sizes", "8x384", "--list")
    assert r.returncode == 0, r.stderr
    got = dict(ln.split("|", 1) for ln in r.stdout.splitlines())
    src = f"{P}L8_D384_x1-none"
    a8 = [f"{f}ptq-{m}" for f in ("w8a8", "w4a8", "w2a8") for m in ("rtn-clip", "rtn-pct", "mse-pct", "gptq-pct", "qronos-pct")]
    wo = [f"{f}ptq-{m}" for f in ("w8", "w4", "w2") for m in ("rtn", "mse", "gptq", "qronos")]
    assert list(got) == [src] + [f"{src}-{t}" for t in a8 + wo]
    assert got[f"{src}-w4a8ptq-gptq-pct"] == f"ptq:{src} teacher=gemma4_e2b fmt=w4a8 method=gptq-pct"
    assert got[f"{src}-w2ptq-qronos"] == f"ptq:{src} teacher=gemma4_e2b fmt=w2 method=qronos"
    r = _launch(tmp_path, "--study", "ptq", "--sizes", "8x384,4x256", "--formats", "w4a8,w4", "--methods", "gptq-pct,gptq-clip",
                "--calib-images", "128", "--calib-seed", "1", "--list")
    assert r.returncode == 0, r.stderr
    names = [ln.split("|")[0] for ln in r.stdout.splitlines()]
    assert [n for n in names if "ptq-" in n] == [f"{P}L{L}_D{D}_x1-none-{t}-c128-cs1" for L, D in ((8, 384), (4, 256))
                                                for t in ("w4a8ptq-gptq-pct", "w4a8ptq-gptq-clip", "w4ptq-gptq")]
    for bad in (["--study", "ptq"], ["--study", "ptq", "--formats", "w4"], ["--study", "ptq", "--formats", "w3", "--methods", "rtn"],
                ["--study", "ptq", "--formats", "w4a8", "--methods", "gptq"]):
        r = _launch(tmp_path, *bad, "--sizes", "8x384", "--list")
        assert r.returncode == 2, (bad, r.stdout, r.stderr)


def _jobs(log):
    jobs, attempts = {}, {}  # job name -> its first attempt; name -> every attempt's id
    for j in (ln.split(" ", 3) for ln in log.read_text().splitlines()):
        jobs.setdefault(j[1], j)
        attempts.setdefault(j[1], []).append(int(j[0]))
    return jobs, attempts


def test_quant_study_jobs(tmp_path):
    """Both teachers' references, the W8A8 teacher's check, Google's whole on-device model, and the students of either
    teacher evaluated in the one VLM (bf16 E2B), held to the floating-point seed-0 recipe."""
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    args = ["--account", "x", "--study", "quant", "--sizes", "8x384", "--seeds", "0,1", "--evals", "lmms", "--lmms-tasks", "six"]
    r = _launch(tmp_path, *args, bin_=bin_)
    Q = P.replace("_e2b_it_", "_e2b_it_w8a8_")
    assert r.returncode == 3 and f"RECIPE   {Q}L8_D384_x1-none_s0 differs from {P}L8_D384_x1-none_s0: allow_missing_sources" in r.stderr
    r = _launch(tmp_path, *args, "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 0 and "RECIPE" not in r.stderr, r.stderr
    jobs, _ = _jobs(log)
    assert "--teacher_config gemma4_e2b_w8a8" in jobs["ovlm-eval-teacher-e2b_w8a8"][3]
    assert "scripts/check_quant_teacher.py --model_id google/gemma-4-E2B-it --out " in jobs["ovlm-check-quant-e2b"][3]
    assert "vision_quant=google_mobile" in jobs["ovlm-control-mobile-e2b"][3]
    assert not any(n.startswith("ovlm-ptq") for n in jobs)
    evals = [j[3] for n, j in jobs.items() if n.startswith("ovlm-eval-quant")]
    assert any(f"{Q}L8_D384_x1-none_s0" in e and "--teacher_config gemma4_e2b_w8a8" in e for e in evals)
    assert not any("eval_vlm" in e or "--vlm_id" in e for e in evals)  # one VLM: no cross-VLM evaluations between teacher precisions
    (tmp_path / "out" / "checks").mkdir(parents=True)
    (tmp_path / "out" / "checks" / "quant_teacher_e2b.json").write_text('{"version": 1}')  # an earlier check is redone
    log.unlink()
    _launch(tmp_path, *args, "--", "allow_missing_sources=true", bin_=bin_)
    assert "ovlm-check-quant-e2b" in _jobs(log)[0]
    (tmp_path / "out" / "checks" / "quant_teacher_e2b.json").write_text('{"version": 2}')
    log.unlink()
    _launch(tmp_path, *args, "--", "allow_missing_sources=true", bin_=bin_)
    assert "ovlm-check-quant-e2b" not in _jobs(log)[0]


def _spec(tmp_path, job):
    return (tmp_path / "logs" / "packs" / f"{job}.txt").read_text().splitlines()


def test_ptq_study_jobs(tmp_path):
    """PTQ after the sources' training (afterany: a finished source is quantized even if a sibling failed; scripts/ptq.py
    refuses untrained ones): one GPU process per GPTQ / Qronos export, one per source for its RTN and one for its MSE
    exports, longest first, 4 per node job, a trained source's never waiting for another's training; each job's time
    limit from its longest process, attempt k k times that. ptq_select is never evaluated, ptq is, after its PTQ job."""
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    base = ["--account", "x", "--sizes", "8x384", "--seeds", "0,1", "--evals", "lmms", "--lmms-tasks", "six", "--", "allow_missing_sources=true"]
    r = _launch(tmp_path, "--study", "ptq_select", *base, bin_=bin_)
    assert r.returncode == 0, r.stderr
    jobs, attempts = _jobs(log)
    args = {int(ln.split(" ", 1)[0]): ln.split(" ", 1)[1] for ln in (tmp_path / "submitted.args").read_text().splitlines()}
    train = {i for n, ids in attempts.items() if n.startswith("ovlm-pack-ptq_select") for i in ids}
    ptq = sorted((n for n in jobs if n.startswith("ovlm-ptq-ptq_select")), key=lambda n: int(n.rsplit("-", 1)[1]))
    assert not any(n.startswith("ovlm-eval") for n in jobs)  # selection uses ptq.json's val fidelity only
    src = {s: f"{P}L8_D384_x1-none_s{s}" for s in (0, 1)}
    a8 = [f"{f}:{m}" for f in ("w8a8", "w4a8", "w2a8") for m in ("rtn-clip", "rtn-pct", "mse-pct", "gptq-pct", "qronos-pct")]
    wo = [f"{f}:{m}" for f in ("w8", "w4", "w2") for m in ("rtn", "mse", "gptq", "qronos")]
    seen = {0: [], 1: []}
    for n in ptq:
        spec, runs = _spec(tmp_path, n), (tmp_path / "logs" / "packs" / f"{n}.runs").read_text().split()
        assert 1 <= len(spec) <= 4
        seeds = {int(ln.split(" --runs ")[1].split()[0][-1]) for ln in spec}
        assert len(seeds) == 1  # the trained seed 0 never waits for seed 1's training
        s = seeds.pop()
        dep = jobs[n][2]
        assert (dep == "-") if s == 0 else (dep.startswith("afterany:") and set(map(int, dep[9:].split(":"))) == train)
        for ln in spec:
            name, entry, *rest = ln.split()
            assert entry == "scripts/ptq.py" and rest[:2] == ["--runs", src[s]] and rest[-4:] == ["--calib_images", "512", "--calib_seed", "0"]
            plan = rest[3].split(",")
            assert rest[2] == "--plan" and (name == f"ptq-{src[s]}-{plan[0].split(':')[1].split('-')[0]}" if len(plan) > 1 else
                                            name == f"ptq-{src[s][:-3]}-{plan[0].replace(':', 'ptq-')}_s{s}")
            seen[s] += plan
        assert sorted(runs) == sorted(f"{src[s][:-3]}-{fm.replace(':', 'ptq-')}_s{s}" for ln in spec for fm in ln.split()[5].split(","))
    for s in (0, 1):
        assert sorted(seen[s]) == sorted(a8 + wo)  # every export once, in 14 processes: rtn, mse, 6 GPTQ, 6 Qronos
    first = [n for n in ptq if jobs[n][2] == "-"]
    assert len(first) == 4 and [len(_spec(tmp_path, n)) for n in first] == [4, 4, 4, 2]
    longest = [ln.split()[0] for ln in _spec(tmp_path, first[0])]  # the 8-layer Qronos W*A8 exports, then the RTN ones
    assert longest == [f"ptq-{src[0][:-3]}-{f}ptq-qronos-pct_s0" for f in ("w8a8", "w4a8", "w2a8")] + [f"ptq-{src[0]}-rtn"]
    # 1.5 x (5 min + 56.8 s x 8^2), rounded up to 15 minutes: 1:45; attempt k: k x 1:45
    assert [re.search(r"--time=(\S+)", args[i]).group(1) for i in attempts[first[0]]] == ["01:45:00", "03:30:00", "05:15:00"]
    assert [re.search(r"--time=(\S+)", args[i]).group(1) for i in attempts[first[-1]]] == ["00:30:00", "01:00:00", "01:30:00"]
    log.unlink()
    r = _launch(tmp_path, "--study", "ptq", "--formats", "w4a8", "--methods", "gptq-pct", "--calib-images", "128", *base, bin_=bin_)
    assert r.returncode == 0, r.stderr
    jobs, attempts = _jobs(log)
    ptq = [n for n in jobs if n.startswith("ovlm-ptq-ptq")]
    assert len(ptq) == 2  # seed 0 now, seed 1 after its training
    for n in ptq:
        (ln,) = _spec(tmp_path, n)
        assert "--plan w4a8:gptq-pct --calib_images 128 --calib_seed 0" in ln
        run = ln.split()[0][len("ptq-"):]
        assert run.endswith("-w4a8ptq-gptq-pct-c128_s" + ln.split(" --runs ")[1].split()[0][-1])
        ev = [j for e, j in jobs.items() if e.startswith("ovlm-eval-ptq") and run in j[3]]
        assert len(ev) == 1 and ev[0][2] == "afterany:" + ":".join(map(str, attempts[n])) and "--teacher_config gemma4_e2b " in ev[0][3]


def test_ptq_cost_model_and_packs():
    """scripts/slurm/ptq_packs.py: its estimates reproduce the measured exports, the time limit has its margin, and the
    processes and node jobs are formed as documented."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("ptq_packs", os.path.join(ROOT, "scripts", "slurm", "ptq_packs.py"))
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    measured = [(12, "w2", "gptq", 1171), (16, "w4", "gptq", 2156), (16, "w4a8", "gptq-pct", 4486), (4, "w4", "qronos", 351),
                (4, "w2", "qronos", 352), (8, "w8", "qronos", 1413), (12, "w8a8", "qronos-pct", 8179)]
    for layers, fmt, method, sec in measured:
        assert abs(pp.export_seconds(layers, fmt, method) / sec - 1) < 0.05, (layers, fmt, method)
    assert pp.layers_of(f"{P}L12_D512_x1-none_s0") == 12 and pp.layers_of("other_run") == 16
    assert pp.time_limit(0) == 30 * 60 and pp.time_limit(10**6) == 24 * 3600
    assert pp.time_limit(14541) == 6 * 3600 + 15 * 60  # 16-layer Qronos W8A8: 1.5 x (5 min + 4:02) -> 6:15
    assert pp.hms(22500) == "06:15:00"
    rows = [("a", f"{P}L16_D512_x1-none_s0", "w8a8:qronos-pct", ""), ("b", f"{P}L16_D512_x1-none_s0", "w8a8:rtn-clip", ""),
            ("c", f"{P}L16_D512_x1-none_s0", "w4:rtn", ""), ("d", f"{P}L16_D512_x1-none_s0", "w4:mse", ""),
            ("e", f"{P}L4_D512_x1-none_s1", "w4:gptq", "7:8")]
    procs = pp.processes(rows)
    assert [(p["name"], p["plan"], p["runs"]) for p in procs] == [
        ("ptq-a", ["w8a8:qronos-pct"], ["a"]), (f"ptq-{P}L16_D512_x1-none_s0-rtn", ["w8a8:rtn-clip", "w4:rtn"], ["b", "c"]),
        (f"ptq-{P}L16_D512_x1-none_s0-mse", ["w4:mse"], ["d"]), ("ptq-e", ["w4:gptq"], ["e"])]
    assert [[p["name"] for p in k] for k in pp.packs(procs, 2)] == [["ptq-a", f"ptq-{P}L16_D512_x1-none_s0-rtn"],
                                                                    [f"ptq-{P}L16_D512_x1-none_s0-mse"], ["ptq-e"]]


def test_debug_partition(tmp_path):
    """--partition debug: PTQ (and training) jobs on debug, at most 30 minutes, 2 attempts each by default; at most 2 jobs
    per user there (CSCS' debug QOS), with those already queued: a submission needing more submits nothing.
    --eval-partition: the evaluations elsewhere with their own time limit. A width's students: one RTN process each, one
    per GPU, 4 per node job."""
    _seed0_run(tmp_path)
    bin_, log = _fake_slurm(tmp_path)
    sizes = "2x256,4x256,8x256,12x256,16x256"
    ptq = ("--account", "x", "--study", "ptq", "--seeds", "0", "--formats", "w8a8", "--methods", "rtn-clip", "--partition", "debug",
           "--eval-partition", "normal", "--evals", "lmms", "--lmms-tasks", "six")
    # 5 untrained sizes: 2 training and 2 PTQ jobs x 2 attempts on debug, more than its 2 jobs: nothing submitted
    r = _launch(tmp_path, *ptq, "--sizes", sizes, "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 4 and "nothing submitted: the debug partition takes at most 2 jobs per user" in r.stderr and "needs 8" in r.stderr
    assert not log.exists()
    # the trained 8 x 384: 1 PTQ job x 2 attempts: submitted; then another one does not fit next to them
    r = _launch(tmp_path, *ptq, "--sizes", "8x384", "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 0, r.stderr
    jobs, attempts = _jobs(log)
    assert [len(ids) for n, ids in attempts.items() if n.startswith(("ovlm-ptq", "ovlm-pack"))] == [2]
    r = _launch(tmp_path, *ptq[:9], "mse-pct", *ptq[10:], "--sizes", "8x384", "--", "allow_missing_sources=true", bin_=bin_)
    assert r.returncode == 4 and "needs 2" in r.stderr and "2 already there" in r.stderr, r.stderr
    log.unlink()
    (tmp_path / "submitted.args").unlink()
    many = {"ONBOARD_VLM_DEBUG_MAX_JOBS": "1000"}  # the chains themselves, without the QOS limit
    r = _launch(tmp_path, *ptq, "--sizes", sizes, "--retries", "12", "--", "allow_missing_sources=true", bin_=bin_, env_extra=many)
    assert r.returncode == 0, r.stderr
    jobs, attempts = _jobs(log)
    args = {int(ln.split(" ", 1)[0]): ln.split(" ", 1)[1] for ln in (tmp_path / "submitted.args").read_text().splitlines()}
    ptq = sorted(n for n in jobs if n.startswith("ovlm-ptq-ptq"))
    assert len(ptq) == 2  # 5 source runs: 4 + 1 GPUs
    specs = [(tmp_path / "logs" / "packs" / f"{n}.txt").read_text().splitlines() for n in ptq]
    assert sorted(len(x) for x in specs) == [1, 4] and {ln.split()[0] for x in specs for ln in x} == {
        f"ptq-{P}L{z.split('x')[0]}_D256_x1-none_s0-rtn" for z in sizes.split(",")}
    for n, ids in attempts.items():
        part = "debug" if n.startswith(("ovlm-ptq", "ovlm-pack")) else "normal"
        t = "00:30:00" if part == "debug" else ("24:00:00" if n.startswith("ovlm-eval") else None)
        assert len(ids) == 12, n
        for i in ids:
            assert f"--partition={part} " in args[i] and (t is None or f"--time={t} " in args[i]), (n, args[i])
    assert any(n.startswith("ovlm-eval-ptq") for n in attempts)
    assert not any("--lmms_dp" in a for a in args.values())  # normal nodes: one benchmark per GPU
    # evaluations on debug: each suite benchmark over all 4 GPUs (to fit 30 minutes); --per-node 1: one student per job
    log.unlink()
    (tmp_path / "submitted.args").unlink()
    r = _launch(tmp_path, "--account", "x", "--study", "ptq", "--sizes", sizes, "--seeds", "0", "--formats", "w8a8", "--methods", "rtn-clip",
                "--partition", "debug", "--per-node", "1", "--evals", "lmms", "--lmms-tasks", "six", "--", "allow_missing_sources=true",
                bin_=bin_, env_extra=many)
    assert r.returncode == 0, r.stderr
    jobs, attempts = _jobs(log)
    args = {int(ln.split(" ", 1)[0]): ln.split(" ", 1)[1] for ln in (tmp_path / "submitted.args").read_text().splitlines()}
    evals = sorted(n for n in attempts if n.startswith("ovlm-eval-ptq"))
    assert len(evals) == 10  # one per student: the 5 PTQ runs and their 5 sources (no benchmark results yet here)
    for n in evals:
        for i in attempts[n]:
            assert "--partition=debug " in args[i] and "--time=00:30:00 " in args[i] and " --lmms_dp " in f"{args[i]} ", args[i]
            assert sum(f"{P}L" in w for w in args[i].split()) == 1, args[i]
    # every job on debug: the times are capped at 30 minutes, also the fixed ones (Google's W8A8 teacher check: 1 hour)
    log.unlink()
    (tmp_path / "submitted.args").unlink()
    r = _launch(tmp_path, "--account", "x", "--study", "quant", "--sizes", "8x384", "--seeds", "0", "--partition", "debug", "--retries", "2",
                "--evals", "lmms", "--lmms-tasks", "six", "--", "allow_missing_sources=true", bin_=bin_, env_extra=many)
    assert r.returncode == 0, r.stderr
    lines = (tmp_path / "submitted.args").read_text().splitlines()
    assert lines and all("--partition=debug " in ln and "--time=00:30:00 " in ln for ln in lines)
    jobs, attempts = _jobs(log)
    assert all(len(ids) == 2 for ids in attempts.values()) and any(n.startswith("ovlm-check-quant") for n in attempts)
    r = _launch(tmp_path, "--study", "ptq_select", "--sizes", "4x256", "--partition", "debug", "--status")
    assert r.returncode == 0 and "(00:30:00 on debug, 2 attempts, 4 GPU process(es), longest ~00:27:00)" in r.stderr


def test_debug_evals_feeder(tmp_path):
    """scripts/slurm/debug_evals.sh: evaluations on debug at most 2 jobs at a time (CSCS' debug QOS), one student per
    30-minute job with each benchmark over the node's GPUs (--lmms_dp); the next students once those have left the queue;
    a student still not evaluated is submitted again (its finished benchmarks are kept), at most --tries times; it stops
    when every evaluation is done (exit 0), or when the rest is given up (exit 1)."""
    _seed0_run(tmp_path)
    out = tmp_path / "out"
    runs = [f"{P}L8_D384_x1-none-{f}ptq-rtn-clip_s0" for f in ("w8a8", "w4a8", "w2a8")]
    for r in runs:
        (out / "students" / r).mkdir(parents=True)
        (out / "students" / r / "student.safetensors").write_bytes(b"x")
        (out / "trajectories" / r / "step_00000010").mkdir(parents=True)
    bin_, log = _fake_slurm(tmp_path)
    env = {**_env(tmp_path), "PATH": f"{bin_}:{_env(tmp_path)['PATH']}"}

    def feed(*extra):
        return subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "debug_evals.sh"), "--account", "x", "--study", "ptq",
                               "--sizes", "8x384", "--seeds", "0", "--formats", "w8a8,w4a8,w2a8", "--methods", "rtn-clip", "--evals", "lmms",
                               "--lmms-tasks", "six", "--poll", "0", *extra, "--", "allow_missing_sources=true"],
                              capture_output=True, text=True, env=env)

    def evaluated(r):
        d = out / "trajectories" / r / "step_00000010" / "eval" / "lmms" / "m"
        d.mkdir(parents=True)
        (d / "r_results.json").write_text(json.dumps({"results": {t: {} for t in ("textvqa_val", "chartqa", "pope", "cv_bench_2d",
                                                                                      "cv_bench_3d", "vizwiz_vqa_val")}}))

    def submitted():
        jobs, attempts = _jobs(log)
        args = {int(ln.split(" ", 1)[0]): ln.split(" ", 1)[1] for ln in (tmp_path / "submitted.args").read_text().splitlines()}
        got = []
        for n, ids in attempts.items():
            assert n.startswith("ovlm-eval-ptq") and len(ids) == 1, (n, ids)  # one attempt: the feeder retries
            a = args[ids[0]]
            assert "--partition=debug " in a and "--time=00:30:00 " in a and " --lmms_dp " in f"{a} ", a
            got += [r for r in runs if f"/trajectories/{r} " in f"{a} "]
            assert sum(f"/trajectories/{r} " in f"{a} " for r in runs) == 1, a  # one student per job
        return got

    r = feed("--rounds", "2")  # round 2: both still in the queue: nothing more
    assert r.returncode == 0, r.stdout + r.stderr
    assert submitted() == runs[:2] and "2 of your jobs on debug" in r.stdout
    evaluated(runs[0])  # its job finished; runs[1]'s ran out of time
    log.unlink()
    (tmp_path / "submitted.args").unlink()
    r = feed("--rounds", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(submitted()) == sorted(runs[1:]) and f"submitted {runs[1]} (job 1 of at most 4)" in r.stdout
    for x in runs[1:]:
        evaluated(x)
    log.unlink()
    (tmp_path / "submitted.args").unlink()
    r = feed()
    assert r.returncode == 0 and "every evaluation is done" in r.stdout and not log.exists(), r.stdout + r.stderr
    # --tries 1: students whose one job ended without their results are given up (the jobs finish at once here)
    for x in runs[1:]:
        shutil.rmtree(out / "trajectories" / x / "step_00000010" / "eval")
    env["FAKE_SQUEUE_EMPTY"] = "1"
    r = feed("--tries", "1")
    assert r.returncode == 1 and sorted(submitted()) == sorted(runs[1:]), r.stdout + r.stderr
    assert all(f"given up: {x} " in r.stdout for x in runs[1:]) and "every evaluation is done" not in r.stdout


def test_eval_status(tmp_path):
    """scripts/slurm/eval_status.sh: per evaluation job its state, run time, students and per-benchmark result lines (and,
    for a job that did not complete, the end of its log); per student, the benchmarks with a result and those started
    without one, with the end of their own log. --only / --last / --study select jobs."""
    out, logs = tmp_path / "out", tmp_path / "logs"
    (logs / "packs").mkdir(parents=True)
    a, b, c = (f"{P}L12_D384_x1-none-{f}_s0" for f in ("w8a8ptq-gptq-pct", "w4a8ptq-gptq-pct", "w2a8ptq-gptq-pct"))
    jobs = [("201", "ovlm-eval-ptq-1-0", "COMPLETED", "0:0", "00:21:40", a), ("202", "ovlm-eval-ptq-1-1", "TIMEOUT", "0:0", "00:30:07", b),
            ("203", "ovlm-eval-ptq-2-0", "FAILED", "1:0", "00:00:31", c), ("204", "ovlm-eval-ptq-2-1", "PENDING", "0:0", "00:00:00", c),
            ("205", "ovlm-eval-grid-1-0", "COMPLETED", "0:0", "00:20:00", f"{P}L8_D384_x1-none_s0")]
    for jid, name, state, code, el, run in jobs:
        (logs / "packs" / f"{name}.txt").write_text(f"{run} gemma4_e2b\n")
    six = ("textvqa_val", "chartqa", "pope", "cv_bench_2d", "cv_bench_3d", "vizwiz_vqa_val")

    def student(run, done, started):
        ev = out / "trajectories" / run / "step_00000010" / "eval"
        (ev / "lmms" / "m").mkdir(parents=True)
        if done:
            (ev / "lmms" / "m" / "r_results.json").write_text(json.dumps({"results": {t: {} for t in done}}))
        for t in (*done, *started):
            (ev / f"lmms_{t}.log").write_text(f"loading\nrunning {t}\n" + ("" if t in done else f"error in {t}\n"))

    student(a, six, ())
    student(b, six[:4], ("cv_bench_3d",))  # cut off on cv_bench_3d; vizwiz_vqa_val never started
    student(c, (), ("textvqa_val",))
    te = "[trajectory_eval]"
    (logs / "ovlm-eval-ptq-1-0-201.out").write_text(f"job 201\n{te} 6 evaluations to run, 0 already done, on 4 GPU(s)\n"
                                                    + "".join(f"{te} step_00000010 lmms/{t}: ok (3.1 min on GPU 0,1,2,3)\n" for t in six))
    (logs / "ovlm-eval-ptq-1-1-202.out").write_text(f"{te} step_00000010 lmms/pope: ok (7.0 min on GPU 0,1,2,3)\n"
                                                    "slurmstepd: error: *** JOB 202 ON nid001 CANCELLED AT 2026-12-15T10:30:07 DUE TO TIME LIMIT ***\n")
    (logs / "ovlm-eval-ptq-2-0-203.out").write_text(f"{te} step_00000010 lmms/textvqa_val: FAILED (exit 1, see x.log) (0.2 min on GPU 0,1,2,3)\n"
                                                    f"{te} 1 evaluation(s) failed\n")
    bin_ = tmp_path / "fakebin"
    bin_.mkdir()
    (bin_ / "sacct").write_text("#!/bin/bash\nj=''; while [ $# -gt 0 ]; do [ \"$1\" = -j ] && j=\"$2\"; shift; done\n"  # -j <id>: that job
                                "awk -F'|' -v j=\"$j\" 'j == \"\" || $1 == j' <<'X'\n" + "".join(f"{j}|{n}|debug|{s}|{e}|{el}|00:30:00\n" for j, n, s, e, el, _ in jobs)
                                + "199|ovlm-pack-grid-1-0|normal|COMPLETED|0:0|01:00:00|02:00:00\nX\n")
    (bin_ / "sacct").chmod(0o755)
    env = {**_env(tmp_path), "PATH": f"{bin_}:{_env(tmp_path)['PATH']}"}

    def status(*args):
        r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "eval_status.sh"), *args], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    s = status("--study", "ptq")
    assert "== job 201 ovlm-eval-ptq-1-0: COMPLETED (exit 0:0), ran 00:21:40 of 00:30:00 on debug" in s
    assert f"   students: {a}\n" in s and f"   {te} step_00000010 lmms/chartqa: ok (3.1 min on GPU 0,1,2,3)" in s
    assert "ovlm-eval-grid" not in s and "ovlm-pack" not in s
    assert "== job 202 ovlm-eval-ptq-1-1: TIMEOUT (exit 0:0), ran 00:30:07 of 00:30:00 on debug" in s and "   | slurmstepd: error: *** JOB 202" in s
    assert "   | job 201" not in s  # a completed job: its result lines only
    assert f"{te} 1 evaluation(s) failed" in s and "== job 204 ovlm-eval-ptq-2-1: PENDING" in s
    now = s.split("== these students now")[1]
    assert f"   {a} (step_00000010):\n     eval/lmms: results for 6: " in now and f"{a} (step_00000010):\n     eval/lmms: results for 6: chartqa, cv_bench_2d, cv_bench_3d, pope, textvqa_val, vizwiz_vqa_val\n   {b}" in now
    assert "eval/lmms: results for 4: chartqa, cv_bench_2d, pope, textvqa_val" in now
    assert "eval/lmms/cv_bench_3d: started, NO RESULT (failed, or cut off by the time limit)" in now and "       | error in cv_bench_3d" in now
    assert "vizwiz_vqa_val: started" not in now  # never started: no log
    assert f"   {c} (step_00000010):\n     no benchmark result yet\n     eval/lmms/textvqa_val: started, NO RESULT (a job evaluating it is queued or running)" in now
    s = status("--study", "ptq", "--only", "w4a8ptq")
    assert "== job 202 " in s and "== job 201 " not in s and "== job 203 " not in s and a not in s and c not in s
    s = status("--last", "1")
    assert "== job 205 ovlm-eval-grid-1-0" in s and s.count("== job ") == 1 and f"{P}L8_D384_x1-none_s0: no export" in s
    assert "no ovlm-eval-qat-* jobs in the last 2 day(s)" in status("--study", "qat")
    s = status("--job", "204", "--lines", "1")  # one job (e.g. a running one, under watch): the last line of the benchmark it is on
    assert s.count("== job ") == 1 and "== job 204 ovlm-eval-ptq-2-1: PENDING" in s and b not in s
    assert "eval/lmms/textvqa_val: started, NO RESULT (a job evaluating it is queued or running)" in s
    assert "       | error in textvqa_val\n" in s and "running textvqa_val" not in s
    assert "no ovlm-eval-* jobs in the last 2 day(s) with id 999" in status("--job", "999")


def test_ptq_status(tmp_path):
    """scripts/slurm/ptq_status.sh: per PTQ job (every attempt) its state, run time and GPU processes with the lines
    scripts/ptq.py wrote (one per export); for a running job how long ago each log was written and a last line that is
    not one of them; for a job that did not complete the end of its log and of its processes' logs; then each PTQ run
    of the jobs: complete (students/<run>) or not, with its exports so far."""
    out, logs = tmp_path / "out", tmp_path / "logs"
    (logs / "packs").mkdir(parents=True)
    src = f"{P}L16_D384_x1-none_s0"
    w2a8, w4 = f"{P}L16_D384_x1-none-w2a8ptq-gptq-pct_s0", f"{P}L16_D384_x1-none-w4ptq-gptq_s0"
    name = "ovlm-ptq-ptq-261216-1-0"
    (logs / "packs" / f"{name}.txt").write_text(
        f"p-w2a8 scripts/ptq.py --runs {src} --plan w2a8:gptq-pct --calib_images 512 --calib_seed 0\n"
        f"p-w4 scripts/ptq.py --runs {src} --plan w4:gptq --calib_images 512 --calib_seed 0\n")
    (logs / "packs" / f"{name}.runs").write_text(f"{w2a8}\n{w4}\n")
    for run, done in ((w2a8, False), (w4, True)):
        (out / "trajectories" / run / "step_00000010").mkdir(parents=True)
        if done:
            (out / "trajectories" / run / "step_00000010" / "student.safetensors").write_bytes(b"x")
            (out / "students" / run).mkdir(parents=True)
            (out / "students" / run / "student.safetensors").write_bytes(b"x")
    ptq = "[ptq] calibration: 512 training images (abc), budgets [280], on cuda; 1 run(s) x "
    (logs / f"p-w2a8-301.out").write_text(f"{ptq}w2a8 gptq-pct\nslurmstepd: error: *** STEP CANCELLED DUE TO TIME LIMIT ***\n")
    (logs / f"p-w4-301.out").write_text(f"{ptq}w4 gptq\n[ptq] trajectories/{src}/step_00000010 -> trajectories/{w4}/step_00000010 "
                                        "(2150 s; export check: relative MSE 1.0e-08, 99.90% identical)\n")
    (logs / f"{name}-301.out").write_text("  GPU 0: p-w2a8\n  GPU 1: p-w4\n  done   p-w4\n"
                                          "slurmstepd: error: *** JOB 301 ON nid001 CANCELLED AT 2026-12-16T16:32:02 DUE TO TIME LIMIT ***\n")
    (logs / f"p-w2a8-302.out").write_text(f"{ptq}w2a8 gptq-pct\nTraceback (most recent call last): CUDA out of memory\n")
    (logs / f"p-w4-302.out").write_text(f"{ptq}w4 gptq\n[ptq] {w4}: 1 trajectory export(s) + final (1 already done)\n")
    (logs / f"{name}-302.out").write_text("  GPU 0: p-w2a8\n")
    jobs = [("301", name, "TIMEOUT", "0:0", "02:00:07", "02:00:00"), ("302", name, "RUNNING", "0:0", "00:10:00", "04:00:00"),
            ("303", name, "PENDING", "0:0", "00:00:00", "06:00:00"), ("304", "ovlm-eval-ptq-1-0", "COMPLETED", "0:0", "00:20:00", "00:30:00")]
    bin_ = tmp_path / "fakebin"
    bin_.mkdir()
    (bin_ / "sacct").write_text("#!/bin/bash\nj=''; while [ $# -gt 0 ]; do [ \"$1\" = -j ] && j=\"$2\"; shift; done\n"
                                "awk -F'|' -v j=\"$j\" 'j == \"\" || $1 == j' <<'X'\n"
                                + "".join(f"{j}|{n}|normal|{s}|{e}|{el}|{tl}\n" for j, n, s, e, el, tl in jobs) + "X\n")
    (bin_ / "sacct").chmod(0o755)
    env = {**_env(tmp_path), "PATH": f"{bin_}:{_env(tmp_path)['PATH']}"}

    def status(*args):
        r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "slurm", "ptq_status.sh"), *args], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    s = status()
    assert "ovlm-eval" not in s and s.count("== job ") == 3
    assert f"== job 301 {name}: TIMEOUT (exit 0:0), ran 02:00:07 of 02:00:00 on normal" in s
    assert f"   process p-w2a8: {src} -> w2a8:gptq-pct\n     {ptq}w2a8 gptq-pct\n     end of {logs}/p-w2a8-301.out:" in s
    assert f"     [ptq] trajectories/{src}/step_00000010 -> trajectories/{w4}/step_00000010 (2150 s;" in s
    assert "   | slurmstepd: error: *** JOB 301 ON nid001 CANCELLED" in s and "     | slurmstepd: error: *** STEP CANCELLED" in s
    running = s.split(f"== job 302 {name}: RUNNING (exit 0:0), ran 00:10:00 of 04:00:00 on normal")[1].split("== job 303")[0]
    assert "     (log last written 0 min ago)\n     last line: Traceback (most recent call last): CUDA out of memory" in running
    assert f"     [ptq] {w4}: 1 trajectory export(s) + final (1 already done)\n     (log last written 0 min ago)\n" in running
    assert "end of" not in running  # a running job: no log tails
    assert f"== job 303 {name}: PENDING" in s and "it never started" not in s
    assert f"   not complete  {w2a8} (0 export(s) so far)" in s and f"   complete      {w4} (1 export(s))" in s
    s = status("--job", "302")
    assert s.count("== job ") == 1 and "== job 302 " in s and "TIME LIMIT" not in s
    assert s.count("== job ") == 1 == status("--last", "1").count("== job 303 ")
    assert "no ovlm-ptq-qat-* jobs in the last 2 day(s)" in status("--study", "qat")
    assert "no ovlm-ptq-* jobs in the last 2 day(s) with id 999" in status("--job", "999")
