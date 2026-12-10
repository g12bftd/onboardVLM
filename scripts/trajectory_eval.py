"""Evaluate every student export of a run's trajectory (``TrajectoryCallback``), for curves over training.

For each ``<run_dir>/step_<n>/`` (in step order), on fixed subsets so every point is measured on the same items:

* E1: fidelity on every held-out / corpus / target set (``max_images_per_set`` images each, a few budgets);
* E2: ImageNet-1k k-NN and linear probes (``train_per_class`` per class, ``val_images`` val) and NYUv2 depth;
* E3: downstream with the student grafted into Gemma 4, through lmms-eval (Gemma 4's own lmms-eval model: prompts,
  generation and scoring), on a fixed subset: the first ``--e3_items`` questions (``--limit``) of ``--e3`` (default
  TextVQA val and VizWiz-VQA val), the same questions for every model and export. 0 = every question;
* apps (opt-in): application sets lmms-eval has no task for, with the in-house harness (``run_eval.py``, every item,
  rule-based only): ``--apps`` (default WearVQA, whose deterministic "answer contained" proxy is all it reports
  without an LLM judge). Kept apart from E3 and the suite;
* lmms (opt-in, ``--evals ...,lmms``): the full general suite (``onboard_vlm/eval/suites.py``, Cambrian-1 protocol,
  lmms-eval, every item) on the exports of ``--lmms_steps`` (default: the first and the last, i.e. before and after
  training), one job per benchmark (a failing benchmark does not take others with it; long ones spread over the GPUs);
  with ``--teacher`` also the *blind* control (grey images).

Outputs go to ``<run_dir>/step_<n>/eval/{e1,e2,e3/<task>,apps/<benchmark>,lmms/<task>}``; finished evaluations are
skipped (an lmms-eval task counts as done when any results file under ``eval/e3`` or ``eval/lmms`` has it, also from the
earlier one-job-per-category layout), so the script can be re-run. Jobs run in parallel, one per GPU, over every ``--run_dir`` given.
``--steps`` picks exports: ``first``, ``last`` (the latest so far, for a run still training), step numbers, or all.
``--require_trained``: a run whose training has not finished (no ``<output root>/students/<run_id>`` export) is not
evaluated and counts as a failure, so ``last`` is always the end of training (the study launcher's evaluation jobs; the
final export ``students/<run_id>`` is the best-val checkpoint: the same weights when the best validation was the last).
``--teacher`` evaluates the original encoder once (E2, E3) into ``<run_dir>`` as the reference line of the plots; with a
quantized teacher (``--teacher_config gemma4_e2b_w8a8``: Google's W8A8 vision tower) the VLM runs with that tower, and
the blind control is not repeated (it never sees the tower: the floating-point teacher's reference has it).

    python scripts/trajectory_eval.py --run_dir $ONBOARD_VLM_OUT/trajectories/<run_id> --gpus 4
    python scripts/trajectory_eval.py --run_dir $ONBOARD_VLM_OUT/trajectories/lit_* --steps last --evals e1,e3 --gpus 4
    python scripts/trajectory_eval.py --run_dir $ONBOARD_VLM_OUT/trajectories/_teacher_e2b --teacher --gpus 4
"""

from __future__ import annotations

import argparse
import glob
import os
import queue
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# open-ended short answers, where the in-house harness is checked (step 0 of the identity student = the teacher). Multiple-
# choice benchmarks (CV-Bench, ...) come from lmms-eval's suite: Gemma 4 often reasons before the letter, which lmms-eval's
# protocol handles (teacher CV-Bench 56 / 63) and the in-house one did not (first line only, short answers: ~32)
E3_TASKS = ("textvqa_val", "vizwiz_vqa_val")  # lmms-eval tasks
APPS = ("wearvqa",)  # in-house harness


def jobs_for(target: str, student_dir: str | None, a) -> list[tuple[str, list[str], str]]:
    """``(name, command, done_file)`` for one export (``student_dir``) or the teacher (``None``)."""
    out = os.path.join(target, "eval" + (f"_{a.eval_tag}" if a.eval_tag else ""))
    tag = os.path.basename(os.path.normpath(target))
    run = os.path.basename(os.path.dirname(os.path.normpath(target))) if student_dir else tag
    common = [f"teacher={a.teacher_config}", *a.extra]
    jobs = []
    if "e1" in a.evals and student_dir:
        d = os.path.join(out, "e1")
        jobs.append(("e1", [sys.executable, "-u", "run_fidelity.py", f"run_name={run}/{tag}", f"student_dir={student_dir}",
                            f"output_dir={d}", f"hydra.run.dir={d}/hydra", "allow_missing_sources=true",
                            f"max_images_per_set={a.e1_images}", f"budgets=[{a.budgets}]", f"bootstrap.n={a.bootstrap}", *common],
                     os.path.join(d, "summary.json")))
    if "e2" in a.evals:
        d = os.path.join(out, "e2")
        enc = [f"encoder.student_dir={student_dir}"] if student_dir else ["encoder.teacher=true"]
        jobs.append(("e2", [sys.executable, "-u", "run_probe.py", f"run_name={run}/{tag}", *enc, f"tasks=[{a.probes}]",
                            f"imagenet.train_per_class={a.train_per_class}", f"imagenet.val_limit={a.val_images}",
                            f"output_dir={d}", f"hydra.run.dir={d}/hydra", f"bootstrap.n_boot={a.bootstrap}", *common],
                     os.path.join(d, "results.json")))
    model_args = f"pretrained={a.vlm_id},max_soft_tokens={a.lmms_budget}" + (f",student_dir={student_dir}" if student_dir else "")
    if student_dir is None and a.teacher_quant:  # the quantized teacher's reference: the VLM with that vision tower
        model_args += f",vision_quant={a.teacher_quant}"
    if "e3" in a.evals:  # lmms-eval on the first --e3_items questions: the same subset for every model and export
        limit = ["--limit", str(a.e3_items)] if a.e3_items > 0 else []
        for t in a.e3.split(","):
            jobs.append((f"e3/{t}", [a.lmms_python, "-u", "run_lmms_eval.py", "--model", "onboard_gemma4", "--model_args", model_args,
                                     "--tasks", t, *limit, "--batch_size", "1", "--log_samples", "--output_path", os.path.join(out, "e3", t)],
                         ("task", os.path.join(out, "e3"), t)))
    if "apps" in a.evals:  # in-house harness, every item, rule-based only
        for b in a.apps.split(","):
            d = os.path.join(out, "apps", b)
            stu = [f"student_dir={student_dir}"] if student_dir else []
            jobs.append((f"apps/{b}", [sys.executable, "-u", "run_eval.py", f"benchmark={b}", f"run_name={run}/{tag}", *stu,
                                       f"output_dir={d}", f"hydra.run.dir={d}/hydra", "use_judge=false", f"vlm_id={a.vlm_id}", *a.extra],
                         os.path.join(d, "metrics.json")))
    if "lmms" in a.evals and (student_dir is None or tag in a.lmms_tags):
        sys.path.insert(0, ROOT)
        from onboard_vlm.eval.suites import CATEGORIES, EXTRA, JUDGED

        tasks = [t for ts in {**CATEGORIES, **EXTRA}.values() for t in ts if (a.judged or t not in JUDGED) and t in a.lmms_tasks]
        for blind in ([False, True] if student_dir is None and not a.teacher_quant else [False]):
            sub = "lmms_blind" if blind else "lmms"
            for t in tasks:  # one job per benchmark
                jobs.append((f"{sub}/{t}",
                             [a.lmms_python, "-u", "run_lmms_eval.py", "--model", "onboard_gemma4",
                              "--model_args", model_args + (",blind=True" if blind else ""), "--tasks", t,
                              "--batch_size", "1", "--log_samples", "--output_path", os.path.join(out, sub, t)],
                             ("task", os.path.join(out, sub), t)))
    return jobs


def teacher_yaml(name: str) -> dict:
    """``config/teacher/<name>.yaml`` (empty when there is none)."""
    import yaml

    path = os.path.join(ROOT, "config", "teacher", f"{name}.yaml")
    return (yaml.safe_load(open(path)) or {}) if os.path.isfile(path) else {}


def teacher_quant(name: str) -> str | None:
    """The quantization of a teacher config's vision tower (``google_w8a8``), or ``None``."""
    q = teacher_yaml(name).get("quant")
    return None if q in (None, "none") else str(q)


def lmms_python(explicit: str | None) -> str:
    """The Python of the environment that has lmms-eval: --lmms_python, $ONBOARD_VLM_LMMS_PYTHON, the conda env
    $ONBOARD_VLM_LMMS_ENV (default ``onboardvlm-lmms``, docs/setup_cscs.md; found by name wherever it lives), or this
    one if it has lmms-eval."""
    import importlib.util

    if explicit or os.environ.get("ONBOARD_VLM_LMMS_PYTHON"):
        return explicit or os.environ["ONBOARD_VLM_LMMS_PYTHON"]
    sys.path.insert(0, ROOT)
    from onboard_vlm.utils.envs import conda_env_python

    py = conda_env_python(os.environ.get("ONBOARD_VLM_LMMS_ENV", "onboardvlm-lmms"))
    if py:
        return py
    if importlib.util.find_spec("lmms_eval") is not None:
        return sys.executable
    return ""


def lmms_tasks_done(root: str) -> set[str]:
    """Benchmarks with an lmms-eval result anywhere under ``root`` (one job per benchmark or per category)."""
    import json

    have: set[str] = set()
    for path in glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True):
        try:
            with open(path) as f:
                have.update(json.load(f).get("results", {}))
        except (OSError, ValueError):
            continue
    return have


def done(marker) -> bool:
    if isinstance(marker, tuple):  # ("task", lmms root, benchmark)
        return marker[2] in lmms_tasks_done(marker[1])
    return bool(glob.glob(marker, recursive=True)) if "*" in marker else os.path.isfile(marker)


def select_steps(steps: list[str], spec: str | None) -> list[str]:
    """``--steps``: ``first``, ``last`` (the latest export so far), step numbers, comma-separated; ``None`` = all."""
    if not spec:
        return steps
    out: set[str] = set()
    for w in (x.strip() for x in spec.split(",")):
        if w == "first" and steps:
            out.add(steps[0])
        elif w == "last" and steps:
            out.add(steps[-1])
        elif w.isdigit():
            out.update(s for s in steps if int(os.path.basename(s)[5:]) == int(w))
        elif w not in ("first", "last"):
            sys.exit(f"--steps: unknown entry {w!r} (first | last | step numbers)")
    return sorted(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, nargs="+",
                   help="<output_root>/trajectories/<run_id> (several: their jobs share the GPUs; one new directory with --teacher)")
    p.add_argument("--teacher", dest="teacher_mode", action="store_true", help="evaluate the original Gemma 4 encoder once (reference lines)")
    p.add_argument("--evals", default="e1,e2,e3")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--teacher_config", default="gemma4_e2b", help="config/teacher/<name>.yaml of the run (gemma4_e2b | gemma4_e4b)")
    p.add_argument("--vlm_id", default=None, help="deployment VLM for E3 (default: the teacher's)")
    p.add_argument("--eval_tag", default="", help="write to eval_<tag>/ instead of eval/ (e.g. vlm_e4b_it: E3 in the other VLM)")
    p.add_argument("--budgets", default="70,280,1120")
    p.add_argument("--e1_images", type=int, default=500)
    p.add_argument("--probes", default="imagenet,nyuv2")
    p.add_argument("--train_per_class", type=int, default=10)
    p.add_argument("--val_images", type=int, default=10000)
    p.add_argument("--e3", default=",".join(E3_TASKS), help="lmms-eval tasks of E3")
    p.add_argument("--e3_items", type=int, default=500, help="E3 on the first N questions of each task (lmms-eval --limit); 0 = all")
    p.add_argument("--apps", default=",".join(APPS), help="in-house application benchmarks (--evals ...,apps)")
    p.add_argument("--lmms_steps", default="first,last", help="exports that get the full general suite: first,last | all | step numbers")
    p.add_argument("--lmms_budget", type=int, default=280)
    p.add_argument("--lmms_python", default=None, help="python of the lmms-eval environment (default: the onboardvlm-lmms conda env)")
    p.add_argument("--judged", action="store_true", help="also the GPT-judged benchmarks of the suite (needs OPENAI_API_KEY)")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--steps", default=None, help="only these exports: first, last (latest so far), step numbers; comma-separated")
    p.add_argument("--lmms_tasks", default=None, help="only these suite benchmarks: lmms-eval task names or named sets "
                   "(onboard_vlm/eval/suites.py TASK_SETS, e.g. six), comma-separated")
    p.add_argument("--require_trained", action="store_true",
                   help="skip (and fail on) runs without a final export in <output root>/students/<run_id>")
    p.add_argument("--lmms_dp", action="store_true",
                   help="run each suite benchmark over all --gpus (data parallel), one benchmark at a time, after the other "
                        "evaluations: ~--gpus x faster per benchmark (short partitions); default: one GPU per benchmark")
    p.add_argument("--extra", nargs="*", default=[], help="Hydra overrides appended to every command (e.g. device=cpu)")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    if "lmms" in a.evals or "e3" in a.evals:
        a.lmms_python = lmms_python(a.lmms_python)
        if not a.lmms_python and not a.dry_run:
            sys.exit("[trajectory_eval] lmms-eval not found: create the onboardvlm-lmms env (docs/setup_cscs.md), "
                     "set ONBOARD_VLM_LMMS_PYTHON, or drop e3 / lmms from --evals")
        a.lmms_python = a.lmms_python or "<lmms-eval python>"
    a.vlm_id = a.vlm_id or {"gemma4_e2b": "google/gemma-4-E2B-it", "gemma4_e4b": "google/gemma-4-E4B-it"}.get(a.teacher_config, "google/gemma-4-E2B-it")
    a.teacher_quant = teacher_quant(a.teacher_config)
    if a.teacher_quant:  # the deployment VLM is the bf16 checkpoint of the quantized teacher's model
        a.vlm_id = teacher_yaml(a.teacher_config).get("model_id", a.vlm_id)

    sys.path.insert(0, ROOT)
    from onboard_vlm.eval.suites import CATEGORIES, EXTRA, task_list

    all_tasks = [t for ts in {**CATEGORIES, **EXTRA}.values() for t in ts]
    a.lmms_tasks = set(task_list(a.lmms_tasks)) if a.lmms_tasks else set(all_tasks)
    if a.lmms_tasks - set(all_tasks):
        sys.exit(f"--lmms_tasks: unknown {sorted(a.lmms_tasks - set(all_tasks))}; known: {all_tasks}")
    untrained: list[str] = []
    if a.teacher_mode:
        if len(a.run_dir) != 1:
            sys.exit("--teacher takes one --run_dir")
        os.makedirs(a.run_dir[0], exist_ok=True)
        a.evals = ",".join(e for e in a.evals.split(",") if e != "e1")  # E1 of the teacher is 1 by definition
        runs = [(a.run_dir[0], [(a.run_dir[0], None)])]
    else:
        runs = []
        for rd in a.run_dir:
            export = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(rd))), "students", os.path.basename(os.path.normpath(rd)))
            if a.require_trained and not os.path.isfile(os.path.join(export, "student.safetensors")):
                print(f"[trajectory_eval] {rd}: not trained yet (no {export}/student.safetensors); skipped", flush=True)
                untrained.append(rd)
                continue
            steps = select_steps(sorted(glob.glob(os.path.join(rd, "step_*"))), a.steps)
            if steps:
                runs.append((rd, [(s, s) for s in steps]))
            else:
                print(f"[trajectory_eval] {rd}: no step_* exports{' matching --steps ' + a.steps if a.steps else ''}; skipped", flush=True)
        if not runs:
            sys.exit(f"[trajectory_eval] {len(untrained)} run(s) not trained yet" if untrained else "no step_* exports under any --run_dir (TrajectoryCallback)")
    todo, n_done = [], 0
    for rd, targets in runs:
        names = [os.path.basename(os.path.normpath(t)) for t, _ in targets]
        if a.lmms_steps == "all":
            a.lmms_tags = set(names)
        else:
            want = set(a.lmms_steps.split(","))
            a.lmms_tags = {n for i, n in enumerate(names) if (i == 0 and "first" in want) or (i == len(names) - 1 and "last" in want)
                           or n[5:].lstrip("0") in {w.lstrip("0") for w in want}}
        n_todo = len(todo)
        for target, student in targets:
            for name, cmd, marker in jobs_for(target, student, a):
                if done(marker):
                    n_done += 1
                else:
                    todo.append((target, name, cmd, marker))
        print(f"[trajectory_eval] {rd}: {len(todo) - n_todo} evaluations to run ({', '.join(names)})", flush=True)
    print(f"[trajectory_eval] {len(todo)} evaluations to run, {n_done} already done, on {a.gpus} GPU(s)", flush=True)
    if a.dry_run:
        for target, name, cmd, _ in todo:
            print(f"  {os.path.basename(os.path.dirname(os.path.normpath(target)))}/{os.path.basename(target)} {name}: {' '.join(cmd[2:])}")
        return

    gpus: queue.Queue[int] = queue.Queue()
    for g in range(a.gpus):
        gpus.put(g)
    failures: list[str] = []

    def run(target: str, name: str, cmd: list[str], marker, devices: str) -> None:
        tag = f"{a.eval_tag}_" if a.eval_tag else ""  # cross-VLM evaluations keep their own logs
        logf = os.path.join(target, "eval", f"{tag}{name.replace('/', '_')}.log")
        os.makedirs(os.path.dirname(logf), exist_ok=True)
        t0 = time.time()
        with open(logf, "w") as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices}).returncode
        if rc == 0 and not done(marker):  # exit 0 is not enough: the evaluation must have written its result
            rc = -1
        msg = "ok" if rc == 0 else (f"FAILED (exit 0 but no result {marker}; see {logf})" if rc == -1 else f"FAILED (exit {rc}, see {logf})")
        print(f"[trajectory_eval] {os.path.basename(target)} {name}: {msg} ({(time.time() - t0) / 60:.1f} min on GPU {devices})", flush=True)
        if rc:
            failures.append(f"{target} {name}")

    def work(target: str, name: str, cmd: list[str], marker) -> None:
        g = gpus.get()
        try:
            run(target, name, cmd, marker, str(g))
        finally:
            gpus.put(g)

    # --lmms_dp: suite benchmarks one at a time over all GPUs (run_lmms_eval.py runs one process per GPU), after the rest
    dp = [j for j in todo if j[1].startswith("lmms")] if a.lmms_dp and a.gpus > 1 else []
    threads = [threading.Thread(target=work, args=job) for job in todo if job not in dp]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for target, name, cmd, marker in dp:
        run(target, name, cmd, marker, ",".join(str(g) for g in range(a.gpus)))
    if failures or untrained:
        sys.exit(f"[trajectory_eval] {len(failures)} evaluation(s) failed: {failures}; {len(untrained)} run(s) not trained yet: {untrained}")


if __name__ == "__main__":
    main()
