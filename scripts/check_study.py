"""Checks behind the size study's numbers (login node, no GPU): prints PASS / FAIL / INFO per check, exits 1 on a FAIL.

* harness     lmms-eval's own Gemma 4 (``--study checks``) and our wrapper without a student (the teacher reference)
              give the same answer to every question and the same scores, on every task of --tasks;
* identity    the 16 x 768 student at step 0 (the teacher's own weights) answers exactly like the teacher;
* step 0      a teacher-initialised student is the same for every seed at step 0 (identical export files), so its
              step 0 is evaluated on one seed; random-initialised students differ between seeds and from the
              teacher-initialised one (the seed and student.init=random took effect);
* recipe      every run was trained with the configuration of its size's seed-0, teacher-initialised run, but for
              seed, student.init and experiment_name (saved Hydra configs, ``<root>/hydra/distill/<run>/.hydra``);
* complete    every run of the design is trained and every required snapshot has every task on the full split
              (final export of every run; step 0 of seed 0 with teacher init, of every seed with random init);
* resumed     runs that were resumed from a checkpoint after a time limit or failure (INFO);
* datasets    the Hugging Face dataset and cached revision of every task (INFO, for the paper).

``--study quant`` checks the teacher-precision study instead (``submit_shrink_study.sh --study quant``), at ``--sizes``:

* teacher     Google's W8A8 teacher reference (trajectories/_teacher_<key>_w8a8) and Google's whole on-device model
              (lmms_eval/control_full/gemma4_mobile_<key>) have every task on the full split; the checks of
              scripts/check_quant_teacher.py on the real checkpoints and corpus val images (<root>/checks/quant_teacher_<key>.json):
              our W8A8 teacher tower = transformers' own load of Google's mobile tower (bit-identical, both exact fp32),
              Google's activation-scale rule max(|lo|/128, hi/127) on the bf16 clip ranges = Google's stored scales,
              Google's int8 = round(bf16 / scale); the W8A8 tower's distance to the bf16 one (INFO); a file of an earlier
              version of the check, or one without scales / int8 / tower, FAILs;
* step 0      the teacher's precision does not change the initialisation: a student's step-0 export is the same file
              with either teacher, for every seed;
* recipe      every run was trained with the configuration of the student of the floating-point teacher (seed 0, same
              size), but for seed, name and the teacher;
* complete    every run of both teachers trained and its final export evaluated.

``--study ptq_select`` / ``--study ptq`` check the post-training quantization (``submit_shrink_study.sh --study ptq_select
| ptq``; scripts/ptq.py) of the floating-point students at ``--sizes`` (or ``grid``), for ``--formats`` x ``--methods``
(weight-only formats take the weight part) and the calibration set of ``--calib-images`` / ``--calib-seed``:

* source      every PTQ run was made from its source run's end-of-training export (the last trajectory export, which
              the benchmarks evaluate) as it is now (sha256 in ptq.json), and its students/ export (on whose val
              fidelity a method is chosen) is the same quantized model as its last trajectory export;
* export      every export reloads as evaluation loads it (Google's executor) and computes what the Brevitas model it was
              written from computes (ptq.json's export check), with the format and method of its name;
* calibration every PTQ run of a calibration set used the same images (manifest sha256), drawn from the training split;
              the val images, from the val split, are the same for every run; the versions of Brevitas / transformers /
              torch (INFO: one set expected);
* val         (INFO) the val fidelity (``fid_lm_cos`` of E1, against the teacher, on corpus val images) of every format
              and method, mean over seeds, next to the floating-point student's, per size; per format, the method with the
              highest val fid_lm_cos at each size: the one to choose for --study ptq (val, never test or benchmarks);
* complete    every PTQ run quantized (``--study ptq``: and its last export evaluated on every task);
* weights     the bytes of the deployed weights per size and format (INFO, student_stats.json).

``--study zo`` checks the study without backpropagation (``submit_shrink_study.sh --study zo``), at ``--sizes``, for
backpropagation (the grid's runs), MeZO (``-mezo``, ``--zo-lr``), MeZO on norms + head (``-mezonh``, ``--zo-lr-nh``,
default ``--zo-lr``) and the closed-form ridge head (``-ridge``):

* lr          the MeZO learning rates are the best ones of ``--study zo_lr`` on the validation split (scripts/val_summary.py's
              rule, end-of-training ``val/fid_lm_cos``, seed 0), at every size of that study found;
* step 0      every method starts from the same student: each run's step-0 export is the backpropagation run's (seed 0);
* recipe      every run was trained with its size's backpropagation configuration (seed 0) but for seed, name, the method
              and its optimizer, learning rate, clipping and validation / export schedule; the method is the one in the name;
* ridge       the ridge head's regularisation was chosen inside its grid (not at an end) on two non-empty halves of the
              stream; its LM-space error before / after the fit (INFO, ridge_head.json of the final export);
* complete    every run trained and its final export evaluated on every task.

``--study qat`` checks quantization-aware distillation from the floating-point student (``submit_shrink_study.sh --study
qat``; onboard_vlm/quant/qat.py), at ``--sizes`` (default 12x384,16x384,12x512,16x512) x ``--formats``:

* recipe      every QAT run was trained with the configuration of the floating-point run of its size (seed 0) but for
              seed, name and the student's precision, which is the one in its name, from the floating-point student;
* calibration every QAT run's activation scales were initialised on the same images (``qat_calibration.json``: one
              manifest, from the training split), and these are the images PTQ calibrated on (the ``ptq.json`` of the
              source runs' PTQ exports calibrated on as many images, with the same seed and budgets, where there are
              any); how many scales were capped (INFO);
* complete    every QAT run trained and its final export evaluated on every task.

``--study loop`` checks the looped students (``submit_shrink_study.sh --study loop``; docs/looped.md) at effective sizes
``--sizes`` (default 12x384,16x384,12x512,16x512) with blocks of ``--loop-blocks`` (default 2,4) distinct layers:

* step 0      a looped student is the same for every seed at step 0, and it is the untied student of its block's depth
              (k layers, seed 0) looped: every tensor of layer j is that student's layer j mod k (norms included), every
              other tensor is the same;
* recipe      every looped run was trained with the configuration of the untied run of its depth and width (seed 0) but
              for seed, name and the sharing (share_every, share_pattern);
* params      the parameters of the looped student, the untied one of the same depth (same compute) and of its block's
              depth (same weights) (INFO);
* complete    every looped run and its baselines trained and their final exports evaluated on every task.

    python scripts/check_study.py                 # $ONBOARD_VLM_OUT (scripts/paths.sh, sourced or not); the 20-size grid, seeds 0-2, both inits
    python scripts/check_study.py --depths 8 --widths 384 --seeds 0,1,2 --inits teacher
    python scripts/check_study.py --study quant --sizes 16x768,12x512,8x384,4x256
    python scripts/check_study.py --study ptq_select --sizes 16x768,12x512,8x384,4x256 --seeds 0
    python scripts/check_study.py --study ptq --sizes 8x384 --formats w4a8 --methods gptq-pct
    python scripts/check_study.py --study zo --sizes 12x512,8x384,4x256 --zo-lr 0.0001
    python scripts/check_study.py --study qat --sizes 12x384,16x384,12x512,16x512 --seeds 0
    python scripts/check_study.py --study loop --sizes 12x384,16x384,12x512,16x512 --loop-blocks 2,4
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare_lmms_runs import compare, runs  # noqa: E402

from onboard_vlm.eval.suites import task_list  # noqa: E402
from onboard_vlm.utils.paths import project_env  # noqa: E402

IGNORED = {"seed", "student.init", "experiment_name", "resume_ckpt", "validate_at_start"}
QUANT_IGNORED = {"teacher.key", "teacher.quant"}  # what the teacher-precision condition changes
ZO_IGNORED = {"task.optimizer.method", "task.optimizer.name", "task.optimizer.zo_params", "task.optimizer.lr", "trainer.gradient_clip_val",
              "trainer.check_val_every_n_epoch", "trainer.val_check_interval", "callbacks.trajectory.fractions"}  # what a method changes
ZO_METHODS = {"": ("backprop", None), "-mezo": ("mezo", "all"), "-mezonh": ("mezo", "norms_head"), "-ridge": ("ridge_head", None)}
DEFAULTS = {"student.quant": "none", "student.share_pattern": "consecutive", "student.qat_from": "export",
            "student.quant_calib_images": 512}  # keys added after earlier runs were trained: their value then
QAT_IGNORED = {"student.quant", "student.qat_from"}  # what QAT from float changes
LOOP_IGNORED = {"student.share_every", "student.share_pattern"}  # what looping changes
TEACHERS = ("fp", "w8a8")  # the teacher precisions of --study quant
PTQ_FORMATS, PTQ_METHODS = "w8a8,w4a8,w2a8,w8,w4,w2", "rtn-clip,rtn-pct,mse-pct,gptq-pct,qronos-pct"  # submit_shrink_study.sh's ptq_select defaults
RESULTS: list[str] = []


def report(status: str, check: str, msg: str) -> None:
    RESULTS.append(status)
    print(f"{status:<5} {check:<9} {msg}", flush=True)


def tasks_done(root: str) -> dict[str, tuple[int | None, int | None]]:
    """``{task: (questions scored, questions in the split)}`` of the latest lmms-eval result of each task under root."""
    got: dict[str, tuple[int | None, int | None]] = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True), key=os.path.getmtime):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        for t in d.get("results", {}):
            n = d.get("n-samples", {}).get(t, {})
            got[t] = (n.get("effective"), n.get("original"))
    return got


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def flat(d, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def recipe_diff(ref: str, path: str, ignored: set[str]) -> list[str]:
    """Differences between two saved Hydra configs, but for ``ignored`` keys (absent keys take :data:`DEFAULTS`)."""
    import yaml

    base, cfg = flat(yaml.safe_load(open(ref))), flat(yaml.safe_load(open(path)))
    get = lambda d, k: d.get(k, DEFAULTS.get(k, "<unset>"))  # noqa: E731
    return [f"{k}: {get(base, k)} -> {get(cfg, k)}" for k in sorted(set(base) | set(cfg)) if k not in ignored and get(base, k) != get(cfg, k)]


QUANT_TEACHER_CHECKS = ("scales", "int8", "tower")  # the pass / fail checks of scripts/check_quant_teacher.py (the others are INFO)
QUANT_TEACHER_VERSION = 2  # of scripts/check_quant_teacher.py's checks


def missing_in(lmms_dir: str, tasks: list[str]) -> list[str]:
    """The tasks without a full-split result in an lmms-eval output directory (``--output_path``)."""
    have = tasks_done(lmms_dir)
    return [t for t in tasks if t not in have] + [f"{t} ({have[t][0]} of {have[t][1]} questions)" for t in tasks if t in have and have[t][0] != have[t][1]]


def missing_tasks(step_dir: str, tasks: list[str]) -> list[str]:
    """The same for a trajectory snapshot or reference, whose lmms-eval results are in ``<step_dir>/eval/lmms``."""
    return missing_in(os.path.join(step_dir, "eval", "lmms"), tasks)


def same_start(a: str, b: str) -> tuple[bool, str]:
    """Do two exports hold the same values in every tensor they share (a W8A8 student adds its scales)?"""
    from safetensors import safe_open

    with safe_open(a, "pt") as fa, safe_open(b, "pt") as fb:
        common = sorted(set(fa.keys()) & set(fb.keys()))
        if not common:
            return False, "no tensor in common"
        diff = [k for k in common if not fa.get_tensor(k).float().equal(fb.get_tensor(k).float())]
        extra = sorted(set(fa.keys()) ^ set(fb.keys()))
    return not diff, (f"{len(common)} shared tensors equal" if not diff else f"{len(diff)} of {len(common)} shared tensors differ, e.g. {diff[:2]}") \
        + f"; {len(extra)} only in one (scales)"


def check_runs(name: str, a: str, b: str, tasks: list[str], what: str) -> None:
    if not glob.glob(os.path.join(a, "**", "*_results.json"), recursive=True):
        report("FAIL", name, f"no results in {a} ({what})")
        return
    rows = [r for r in compare(runs(a), runs(b)) if r[0] in tasks]
    missing = [t for t in tasks if t not in {r[0] for r in rows}]
    for t, ok, msg in rows:
        report("PASS" if ok else "FAIL", name, f"{t}: {msg}")
    if missing:
        report("FAIL", name, f"not in both {a} and {b} with per-question logs: {', '.join(missing)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="output root (default: $ONBOARD_VLM_OUT of scripts/paths.sh)")
    p.add_argument("--tasks", default="six")
    p.add_argument("--prefix", default="lit_e2b_it_full280_mse_mx0.0_lr0.001_")
    p.add_argument("--depths", default="2,4,8,12,16")
    p.add_argument("--widths", default="256,384,512,768")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--inits", default="teacher,random")
    p.add_argument("--teacher", default="e2b")
    p.add_argument("--study", default="grid", choices=["grid", "quant", "ptq_select", "ptq", "zo", "qat", "loop"])
    p.add_argument("--sizes", default=None, help="--study quant / ptq / zo / qat / loop: <layers>x<width>, comma-separated, or grid (--depths x "
                   "--widths) (default 16x768,12x512,8x384,4x256; zo 12x512,8x384,4x256; qat / loop 12x384,16x384,12x512,16x512)")
    p.add_argument("--formats", default=None, help=f"--study ptq / ptq_select / qat: formats (ptq_select / qat default {PTQ_FORMATS})")
    p.add_argument("--loop-blocks", default="2,4", help="--study loop: distinct layers of the looped blocks, as given to the launcher")
    p.add_argument("--methods", default=None, help=f"--study ptq / ptq_select: PTQ methods (ptq_select default {PTQ_METHODS})")
    p.add_argument("--calib-images", type=int, default=512, help="--study ptq / ptq_select: as given to the launcher")
    p.add_argument("--calib-seed", type=int, default=0, help="--study ptq / ptq_select: as given to the launcher")
    p.add_argument("--zo-lr", default=None, help="--study zo: MeZO's learning rate (all parameters), as given to the launcher")
    p.add_argument("--zo-lr-nh", default=None, help="--study zo: MeZO's learning rate for norms + head (default --zo-lr)")
    p.add_argument("--tag", default="onboard_vlm", help="logger name (config tag): <root>/logs/<tag>/<run>/metrics.csv")
    a = p.parse_args()
    a.sizes = a.sizes or {"zo": "12x512,8x384,4x256", "qat": "12x384,16x384,12x512,16x512", "loop": "12x384,16x384,12x512,16x512"}.get(
        a.study, "16x768,12x512,8x384,4x256")
    if a.sizes == "grid":
        a.sizes = ",".join(f"{L}x{D}" for D in a.widths.split(",") for L in a.depths.split(","))
    if a.study == "ptq" and not (a.formats and a.methods):
        p.error("--study ptq needs the --formats and --methods the study was submitted with")
    a.formats, a.methods = a.formats or PTQ_FORMATS, a.methods or PTQ_METHODS
    if a.study == "zo" and not a.zo_lr:
        p.error("--study zo needs --zo-lr (the MeZO learning rate the study was submitted with)")
    env = dict(os.environ) if a.root else project_env()
    out, tasks = a.root or env["ONBOARD_VLM_OUT"], task_list(a.tasks)
    if not os.path.isdir(out):
        p.error(f"no output root {out} (--root)")
    seeds = [int(s) for s in a.seeds.split(",")]
    sizes = [(int(L), int(D)) for L in a.depths.split(",") for D in a.widths.split(",")]
    teacher = os.path.join(out, "trajectories", f"_teacher_{a.teacher}", "eval", "lmms")
    if a.study in ("quant", "ptq_select", "ptq", "zo", "qat", "loop"):
        {"quant": quant_checks, "ptq_select": ptq_checks, "ptq": ptq_checks, "zo": zo_checks, "qat": qat_checks, "loop": loop_checks}[a.study](
            a, out, tasks, seeds)
        n_fail = RESULTS.count("FAIL")
        print(f"\n{RESULTS.count('PASS')} passed, {n_fail} failed")
        sys.exit(1 if n_fail else 0)

    def run(L: int, D: int, init: str, s: int) -> str:
        return f"{a.prefix}L{L}_D{D}_x1-none{'-random' if init == 'random' else ''}_s{s}"

    def export(r: str, step: str = "step_00000000") -> str:
        return os.path.join(out, "trajectories", r, step, "student.safetensors")

    # harness and identity
    check_runs("harness", os.path.join(out, "lmms_eval", "control_full", "gemma4"), teacher, tasks, "submit_shrink_study.sh --study checks")
    if (16, 768) in sizes:
        check_runs("identity", os.path.join(out, "trajectories", run(16, 768, "teacher", min(seeds)), "step_00000000", "eval", "lmms"), teacher,
                   tasks, "the 16 x 768 student's step 0")

    # step 0 across seeds and initialisations
    inits = a.inits.split(",")
    for L, D in sizes:
        h = {(i, s): sha256(export(run(L, D, i, s))) for i in inits for s in seeds if os.path.isfile(export(run(L, D, i, s)))}
        tea = [s for s in seeds if ("teacher", s) in h]
        if len(tea) > 1:
            same = len({h["teacher", s] for s in tea}) == 1
            report("PASS" if same else "FAIL", "step 0", f"{L}x{D} teacher init: seeds {tea} {'identical' if same else 'DIFFER'}")
        rnd = [s for s in seeds if ("random", s) in h]
        if rnd:
            distinct = len({h["random", s] for s in rnd}) == len(rnd)
            apart = not ({h["random", s] for s in rnd} & {h["teacher", s] for s in tea})
            report("PASS" if distinct and apart else "FAIL", "step 0",
                   f"{L}x{D} random init: seeds {rnd} {'all different' if distinct else 'NOT all different'}"
                   + ("" if not tea else f", {'different from' if apart else 'SAME AS'} the teacher-initialised student"))

    # recipe: saved configs against the seed-0 teacher-initialised run of the size
    for L, D in sizes:
        ref = os.path.join(out, "hydra", "distill", run(L, D, "teacher", 0), ".hydra", "config.yaml")
        if not os.path.isfile(ref):
            continue
        for i in inits:
            for s in seeds:
                r = run(L, D, i, s)
                f = os.path.join(out, "hydra", "distill", r, ".hydra", "config.yaml")
                if r == run(L, D, "teacher", 0) or not os.path.isfile(f):
                    continue
                diff = recipe_diff(ref, f, IGNORED)
                report("PASS" if not diff else "FAIL", "recipe", f"{r}: " + ("same configuration as seed 0 but for seed / init / name" if not diff else
                       "differs from seed 0 in " + "; ".join(diff)))

    # complete: training finished, required snapshots evaluated on full splits
    todo, steps, resumed = [], {}, []
    for L, D in sizes:
        for i in inits:
            for s in seeds:
                r = run(L, D, i, s)
                if not os.path.isfile(os.path.join(out, "students", r, "student.safetensors")):
                    todo.append(f"{r}: not trained")
                    continue
                exports = sorted(glob.glob(os.path.join(out, "trajectories", r, "step_*")))
                steps.setdefault(os.path.basename(exports[-1]) if exports else "none", []).append(r)
                need = [exports[-1]] if exports else []
                if exports and (i == "random" or s == min(seeds)):
                    need.insert(0, exports[0])
                for st in need:
                    have = tasks_done(os.path.join(st, "eval", "lmms"))
                    bad = [t for t in tasks if t not in have] + [f"{t} ({have[t][0]} of {have[t][1]} questions)" for t in tasks
                                                                 if t in have and have[t][0] != have[t][1]]
                    if bad:
                        todo.append(f"{r}/{os.path.basename(st)}: {', '.join(bad)}")
                ov = os.path.join(out, "hydra", "distill", r, ".hydra", "overrides.yaml")
                if os.path.isfile(ov) and "resume_ckpt=" in open(ov).read():
                    resumed.append(r)
    n = len(sizes) * len(inits) * len(seeds)
    report("PASS" if not todo else "FAIL", "complete", f"{n - len({t.split(':')[0].split('/')[0] for t in todo})} of {n} runs trained and evaluated"
           + ("" if not todo else ": missing " + "; ".join(todo[:12]) + (f"; ... ({len(todo)} in all)" if len(todo) > 12 else "")))
    report("INFO", "complete", "final export: " + "; ".join(f"{k} ({len(v)} runs)" for k, v in sorted(steps.items())))
    report("INFO", "resumed", f"{len(resumed)} run(s) resumed from a checkpoint" + (f": {', '.join(resumed)}" if resumed else ""))

    # datasets: what lmms-eval loaded, and the revision in the Hugging Face cache
    hub = os.path.join(env.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    seen = {}
    for f in glob.glob(os.path.join(teacher, "**", "*_results.json"), recursive=True):
        try:
            cfgs = json.load(open(f)).get("configs", {})
        except (OSError, ValueError):
            continue
        for t in tasks:
            path = (cfgs.get(t) or {}).get("dataset_path")
            if path and t not in seen:
                ref = os.path.join(hub, "datasets--" + path.replace("/", "--"), "refs", "main")
                seen[t] = f"{path} @ {open(ref).read().strip() if os.path.isfile(ref) else '? (not in ' + hub + ')'}"
    for t in tasks:
        report("INFO", "datasets", f"{t}: {seen.get(t, '? (no results config)')}")

    n_fail = RESULTS.count("FAIL")
    print(f"\n{RESULTS.count('PASS')} passed, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


def quant_checks(a, out: str, tasks: list[str], seeds: list[int]) -> None:
    """The teacher-precision study's checks (module docstring)."""
    key = a.prefix.split("_")[1] + "_it"  # lit_e2b_it_... -> e2b_it
    sizes = [tuple(int(x) for x in z.split("x")) for z in a.sizes.split(",")]

    def run(L: int, D: int, tq: str, s: int) -> str:
        pre = a.prefix if tq == "fp" else a.prefix.replace(f"_{key}_", f"_{key}_w8a8_", 1)
        return f"{pre}L{L}_D{D}_x1-none_s{s}"

    def steps(r: str) -> list[str]:
        return sorted(glob.glob(os.path.join(out, "trajectories", r, "step_*")))

    # teacher: Google's W8A8 teacher reference
    tq = os.path.join(out, "trajectories", f"_teacher_{a.teacher}_w8a8")
    bad = missing_tasks(tq, tasks)
    report("PASS" if not bad else "FAIL", "teacher", f"Google's W8A8 teacher ({tq}): " + ("every task on the full split" if not bad else "missing " + ", ".join(bad)))
    qc = os.path.join(out, "checks", f"quant_teacher_{a.teacher}.json")
    if not os.path.isfile(qc):
        report("FAIL", "teacher", f"no {qc} (scripts/check_quant_teacher.py; submit_shrink_study.sh --study quant submits it)")
    else:
        qres = json.load(open(qc))
        if qres.get("version") != QUANT_TEACHER_VERSION:
            report("FAIL", "teacher", f"{qc} is from an earlier version of scripts/check_quant_teacher.py: run submit_shrink_study.sh --study quant "
                   "again (it submits the current check)")
        else:
            report("INFO", "teacher", f"checked on {qres.get('images', '?')} images: {qres['image_source']}")
        for name in QUANT_TEACHER_CHECKS:
            if name not in qres.get("checks", {}):
                report("FAIL", "teacher", f"{name}: not in {qc}")
        for name, c in qres["checks"].items():
            detail = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in flat(c).items()
                               if k not in ("ok", "what", "info") and not k.startswith("per_source."))
            report("INFO" if c.get("info") or name == "distance" else "FAIL" if c.get("ok") is None else "PASS" if c["ok"] else "FAIL", "teacher",
                   f"{name}: {c.get('what', '')} ({detail})")
        if "int8_zero_input_fraction" in qres:
            z = qres["int8_zero_input_fraction"]
            report("INFO", "teacher", f"int8 input activations rounded to 0: {z['mean_over_layers']:.3f} on average over the layers, up to {z['max']:.3f}")
    mob = os.path.join(out, "lmms_eval", "control_full", f"gemma4_mobile_{a.teacher}")
    bad = missing_in(mob, tasks) if os.path.isdir(mob) else tasks  # lmms-eval's --output_path itself (no eval/lmms below it)
    report("PASS" if not bad else "FAIL", "teacher", f"Google's on-device model (its -qat-mobile checkpoint through lmms-eval's Gemma 4 code path, {mob}): "
           + ("every task on the full split" if not bad else "missing " + ", ".join(bad)))

    for L, D in sizes:
        # step 0: the same initialisation for either teacher
        pairs = [(s, run(L, D, "fp", s), run(L, D, "w8a8", s)) for s in seeds]
        pairs = [(s, x, y) for s, x, y in pairs if steps(x) and steps(y) and os.path.basename(steps(x)[0]) == "step_00000000" == os.path.basename(steps(y)[0])]
        if pairs:
            same = [s for s, x, y in pairs if sha256(os.path.join(steps(x)[0], "student.safetensors")) == sha256(os.path.join(steps(y)[0], "student.safetensors"))]
            report("PASS" if len(same) == len(pairs) else "FAIL", "step 0", f"{L}x{D}: step 0 identical with either teacher for seeds "
                   f"{same}" + ("" if len(same) == len(pairs) else f"; DIFFERS for {[s for s, _, _ in pairs if s not in same]}"))
        # recipe: every run against the student of the floating-point teacher, seed 0
        ref = os.path.join(out, "hydra", "distill", run(L, D, "fp", 0), ".hydra", "config.yaml")
        if os.path.isfile(ref):
            for t in TEACHERS:
                for s in seeds:
                    r = run(L, D, t, s)
                    f = os.path.join(out, "hydra", "distill", r, ".hydra", "config.yaml")
                    if (t, s) == ("fp", 0) or not os.path.isfile(f):
                        continue
                    diff = recipe_diff(ref, f, IGNORED | QUANT_IGNORED)
                    report("PASS" if not diff else "FAIL", "recipe", f"{r}: " + ("same configuration but for seed / name / teacher" if not diff
                           else "differs from the floating-point teacher's seed-0 run in " + "; ".join(diff)))
        else:
            report("INFO", "recipe", f"{L}x{D}: no saved configuration of {run(L, D, 'fp', 0)} to compare with")

    # complete: trained and evaluated
    todo, resumed, n = [], [], 0
    for L, D in sizes:
        for t in TEACHERS:
            for s in seeds:
                r, n = run(L, D, t, s), n + 1
                if not os.path.isfile(os.path.join(out, "students", r, "student.safetensors")):
                    todo.append(f"{r}: not trained")
                    continue
                for d in steps(r)[-1:]:
                    bad = missing_tasks(d, tasks)
                    if bad:
                        todo.append(f"{r}/{os.path.basename(d)}: {', '.join(bad)}")
                ov = os.path.join(out, "hydra", "distill", r, ".hydra", "overrides.yaml")
                if os.path.isfile(ov) and "resume_ckpt=" in open(ov).read():
                    resumed.append(r)
    report("PASS" if not todo else "FAIL", "complete", f"{n - len({x.split(':')[0].split('/')[0] for x in todo})} of {n} runs trained and evaluated"
           + ("" if not todo else ": missing " + "; ".join(todo[:12]) + (f"; ... ({len(todo)} in all)" if len(todo) > 12 else "")))
    report("INFO", "resumed", f"{len(resumed)} run(s) resumed from a checkpoint" + (f": {', '.join(resumed)}" if resumed else ""))


def ptq_checks(a, out: str, tasks: list[str], seeds: list[int]) -> None:
    """The post-training quantization study's checks (module docstring)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from ptq import ptq_name

    from onboard_vlm.quant import get_format
    from onboard_vlm.quant.ptq import methods_for

    sizes = [tuple(int(x) for x in z.split("x")) for z in a.sizes.split(",")]
    plan = [(f, m) for f in a.formats.split(",") for m in methods_for(get_format(f), a.methods.split(","))]

    def src(L: int, D: int, s: int) -> str:
        return f"{a.prefix}L{L}_D{D}_x1-none_s{s}"

    def steps(r: str) -> list[str]:
        return sorted(glob.glob(os.path.join(out, "trajectories", r, "step_*")))

    calib, val, versions, todo, n = {}, {}, {}, [], 0
    fid: dict[tuple[int, int, str, str], list[float]] = {}  # (L, D, format, method) -> val fid_lm_cos of the final exports, per seed
    fid_fp: dict[tuple[int, int, int], float] = {}  # (L, D, seed) -> the source's (floating point, bf16)
    wbytes: dict[tuple[int, int], dict[str, int]] = {}
    for L, D in sizes:
        for s in seeds:
            source = src(L, D, s)
            for fmt, method in plan:
                r, n = ptq_name(source, fmt, method, a.calib_images, a.calib_seed), n + 1
                final = os.path.join(out, "students", r)
                if not os.path.isfile(os.path.join(final, "student.safetensors")):
                    todo.append(f"{r}: not quantized")
                    continue
                end = (steps(source)[-1:] or [None])[0]  # the source's end of training: what is quantized and evaluated
                end_q = (steps(r)[-1:] or [None])[0]  # its quantization; students/<r> is a copy of it
                for d, sd in ((end_q, end), (final, end)) if end_q else ((None, end),):
                    if d is None or sd is None:
                        report("FAIL", "source", f"{r}: no trajectory export of the PTQ run or of its source {source}")
                        continue
                    try:
                        info = json.load(open(os.path.join(d, "ptq.json")))
                    except (OSError, ValueError):
                        report("FAIL", "source", f"{d}: no ptq.json")
                        continue
                    cur = os.path.join(sd, "student.safetensors")
                    ok = os.path.isfile(cur) and info["source"] == os.path.abspath(sd) and sha256(cur) == info["source_sha256"]
                    copy = d != final or (end_q is not None and sha256(os.path.join(d, "student.safetensors")) == sha256(os.path.join(end_q, "student.safetensors")))
                    report("PASS" if ok and copy else "FAIL", "source", f"{os.path.relpath(d, out)}: " + ("quantized from " if ok else "NOT from ")
                           + f"{os.path.relpath(sd, out)} (the end of training) as it is now" + ("" if ok else f" (ptq.json: {info['source']})")
                           + ("" if d != final else ("; the same model as " if copy else "; NOT the same model as ") + os.path.relpath(end_q, out)))
                    c = info.get("export_check", {})
                    okx = bool(c.get("ok")) and (info.get("format"), info.get("method")) == (fmt, method)
                    report("PASS" if okx else "FAIL", "export", f"{os.path.relpath(d, out)}: {info.get('format')} {info.get('method')}, executor vs Brevitas "
                           f"relative MSE {c.get('executor_vs_brevitas_relative_mse', float('nan')):.1e} on {c.get('images', '?')} images, "
                           f"{100 * c.get('exactly_equal_fraction', 0):.2f}% identical")
                    cal = info.get("calibration", {})
                    calib.setdefault((cal.get("manifest_sha256"), cal.get("split"), cal.get("images"), cal.get("seed")), []).append(r)
                    v = info.get("val")
                    if v:
                        val.setdefault((v.get("manifest_sha256"), v.get("split"), v.get("teacher")), []).append(r)
                        if d == final:
                            fid.setdefault((L, D, fmt, method), []).append(v["quantized"]["fid_lm_cos"])
                            fid_fp[(L, D, s)] = v["float_bf16"]["fid_lm_cos"]
                    else:
                        report("FAIL", "val", f"{os.path.relpath(d, out)}: no val fidelity in ptq.json (scripts/ptq.py --val_images > 0)")
                    versions.setdefault(json.dumps(info.get("versions", {}), sort_keys=True), []).append(r)
                    try:
                        st = json.load(open(os.path.join(d, "student_stats.json")))
                        wbytes.setdefault((L, D), {})[fmt] = int(st["deployed_bytes"])
                        wbytes[(L, D)].setdefault("bf16", int(st["weight_bytes"]["bf16"]))
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                if a.study == "ptq":
                    for d in steps(r)[-1:]:
                        bad = missing_tasks(d, tasks)
                        if bad:
                            todo.append(f"{r}/{os.path.basename(d)}: {', '.join(bad)}")
    for (sha, split, k, seed), rs in calib.items():
        report("PASS" if split == "train" and len(calib) == 1 else "FAIL", "calibration",
               f"{len(rs)} export(s): {k} {split} images (seed {seed}, manifest {str(sha)[:12]})" + ("" if len(calib) == 1 else "; MORE THAN ONE CALIBRATION SET"))
    for (sha, split, teacher), rs in val.items():
        report("PASS" if split == "val" and len(val) == 1 else "FAIL", "calibration",
               f"val fidelity of {len(rs)} export(s): {split} images (manifest {str(sha)[:12]}), teacher {teacher}" + ("" if len(val) == 1 else "; MORE THAN ONE VAL SET"))
    for v, rs in versions.items():
        report("INFO", "calibration", f"{len(rs)} export(s) made with {v}")
    for L, D in sizes:  # val: per format, the methods by val fidelity (mean over seeds)
        fp = [fid_fp[(L, D, s)] for s in seeds if (L, D, s) in fid_fp]
        if fp:
            report("INFO", "val", f"{L}x{D} floating point (bf16): val fid_lm_cos {statistics.mean(fp):.4f} ({len(fp)} seed(s))")
        for fmt in a.formats.split(","):
            got = {m: fid[(L, D, f, m)] for f, m in plan if f == fmt and (L, D, f, m) in fid}
            if not got:
                continue
            best = max(got, key=lambda m: statistics.mean(got[m]))
            report("INFO", "val", f"{L}x{D} {fmt}: " + ", ".join(f"{m} {statistics.mean(v):.4f}" + (f" ± {statistics.stdev(v):.4f}" if len(v) > 1 else "")
                                                                 for m, v in sorted(got.items(), key=lambda x: -statistics.mean(x[1])))
                   + f" -> best on val: {best}" + ("" if len(got) == len([1 for f, _ in plan if f == fmt]) else " (NOT ALL METHODS DONE)"))
    report("PASS" if not todo else "FAIL", "complete", f"{n - len({x.split(':')[0].split('/')[0] for x in todo})} of {n} PTQ runs quantized"
           + (" and evaluated" if a.study == "ptq" else "") + ("" if not todo else ": missing " + "; ".join(todo[:12]) + (f"; ... ({len(todo)} in all)" if len(todo) > 12 else "")))
    for (L, D), b in sorted(wbytes.items()):
        report("INFO", "weights", f"{L}x{D}: " + ", ".join(f"{k} {v / 2**20:.2f} MiB ({v} bytes)" for k, v in sorted(b.items())))


def zo_checks(a, out: str, tasks: list[str], seeds: list[int]) -> None:
    """The checks of the study without backpropagation (module docstring)."""
    from val_summary import validation_curves

    sizes = [tuple(int(x) for x in z.split("x")) for z in a.sizes.split(",")]
    lrs = {"": None, "-mezo": a.zo_lr, "-mezonh": a.zo_lr_nh or a.zo_lr, "-ridge": None}
    lr_rx = re.compile(r"_lr[0-9.]+(?:e-?\d+)?_")

    def run(L: int, D: int, var: str, s: int) -> str:
        pre = a.prefix if lrs[var] is None else lr_rx.sub(f"_lr{lrs[var]}_", a.prefix, count=1)
        return f"{pre}L{L}_D{D}_x1-none{var}_s{s}"

    def steps(r: str) -> list[str]:
        return sorted(glob.glob(os.path.join(out, "trajectories", r, "step_*")))

    # lr: the given MeZO learning rates are the validation-best of the zo_lr study (seed 0, end of training)
    logs = os.path.join(out, "logs", a.tag)
    for var, given in (("-mezo", a.zo_lr), ("-mezonh", a.zo_lr_nh or a.zo_lr)):
        found = {}
        for d in glob.glob(os.path.join(logs, lr_rx.sub("_lr*_", a.prefix, count=1) + f"L*_D*_x1-none{var}_s0")):
            name = os.path.basename(d)
            m = re.search(r"_lr(?P<lr>[0-9.]+(?:e-?\d+)?)_L(?P<L>\d+)_D(?P<D>\d+)_", name)
            mc = os.path.join(d, "metrics.csv")
            if not m or not os.path.isfile(mc):
                continue
            c = validation_curves(mc, ["val/fid_lm_cos"])[0]["val/fid_lm_cos"]
            if c:
                v = c[max(c)]
                found.setdefault((int(m["L"]), int(m["D"])), {})[m["lr"]] = v if v == v else -float("inf")
        if not found:
            report("INFO", "lr", f"{var[1:]}: no runs of --study zo_lr under {logs} to check --zo-lr{'-nh' if var == '-mezonh' else ''} {given} against")
        for (L, D), by in sorted(found.items()):
            best = max(by, key=by.get)
            ok = float(best) == float(given)
            report("PASS" if ok else "FAIL", "lr", f"{var[1:]} {L}x{D}: validation-best learning rate of {len(by)} ({', '.join(sorted(by, key=float))}) is "
                   f"{best}" + ("" if ok else f", not the {given} the study was run with") + ("; AT THE EDGE OF THE GRID" if best in (min(by, key=float), max(by, key=float)) and len(by) > 1 else ""))

    import yaml

    for L, D in sizes:
        ref_run = run(L, D, "", min(seeds))
        # step 0: every method starts from the backpropagation run's student
        if steps(ref_run) and os.path.basename(steps(ref_run)[0]) == "step_00000000":
            h0 = sha256(os.path.join(steps(ref_run)[0], "student.safetensors"))
            for var in ("-mezo", "-mezonh", "-ridge", ""):
                for s in seeds:
                    r = run(L, D, var, s)
                    if r == ref_run or not steps(r) or os.path.basename(steps(r)[0]) != "step_00000000":
                        continue
                    same = sha256(os.path.join(steps(r)[0], "student.safetensors")) == h0
                    report("PASS" if same else "FAIL", "step 0", f"{r}: step 0 {'identical to' if same else 'DIFFERS from'} {ref_run}'s")
        # recipe and method
        ref = os.path.join(out, "hydra", "distill", run(L, D, "", 0), ".hydra", "config.yaml")
        for var, (method, params) in ZO_METHODS.items():
            for s in seeds:
                r = run(L, D, var, s)
                f = os.path.join(out, "hydra", "distill", r, ".hydra", "config.yaml")
                if not os.path.isfile(f):
                    continue
                opt = (yaml.safe_load(open(f)).get("task") or {}).get("optimizer") or {}
                got = (opt.get("method", "backprop"), opt.get("zo_params", "all") if opt.get("method") == "mezo" else None)
                diff = recipe_diff(ref, f, IGNORED | ZO_IGNORED) if os.path.isfile(ref) and r != run(L, D, "", 0) else []
                if got != (method, params):
                    diff.insert(0, f"method {got} instead of {(method, params)}")
                if lrs[var] is not None and float(opt.get("lr", "nan")) != float(lrs[var]):
                    diff.append(f"task.optimizer.lr {opt.get('lr')} instead of {lrs[var]}")
                if r == run(L, D, "", 0) and not diff:
                    continue
                report("PASS" if not diff else "FAIL", "recipe", f"{r}: " + (f"{method}{'' if not params else ' (' + params + ')'}, otherwise the backpropagation recipe"
                       + ("" if os.path.isfile(ref) else " (no seed-0 backpropagation config to compare with)") if not diff else "; ".join(diff)))
        # ridge: the regularisation inside its grid
        for s in seeds:
            r = run(L, D, "-ridge", s)
            st = steps(r)
            if not st:
                continue
            j = os.path.join(st[-1], "ridge_head.json")
            if not os.path.isfile(j):
                report("FAIL", "ridge", f"{r}: no ridge_head.json in its final export {st[-1]} (the head was not fitted before it)")
                continue
            rep = json.load(open(j))
            ok = not rep["alpha_at_grid_edge"] and min(rep["tokens_per_half"]) > 0
            report("PASS" if ok else "FAIL", "ridge", f"{r}: alpha {rep['alpha']:.0e} " + ("inside" if not rep["alpha_at_grid_edge"] else "AT AN END OF")
                   + f" the grid {rep['alphas'][0]:.0e}..{rep['alphas'][-1]:.0e}; tokens per half {rep['tokens_per_half']}")
            report("INFO", "ridge", f"{r}: LM-space MSE of the head {rep.get('init_lm_mse', float('nan')):.4g} (teacher-derived) -> {rep['fit_lm_mse']:.4g} (fitted)")

    # complete: trained and the final export evaluated
    todo, resumed, n = [], [], 0
    for L, D in sizes:
        for var in ZO_METHODS:
            for s in seeds:
                r, n = run(L, D, var, s), n + 1
                if not os.path.isfile(os.path.join(out, "students", r, "student.safetensors")):
                    todo.append(f"{r}: not trained")
                    continue
                for d in steps(r)[-1:]:
                    bad = missing_tasks(d, tasks)
                    if bad:
                        todo.append(f"{r}/{os.path.basename(d)}: {', '.join(bad)}")
                ov = os.path.join(out, "hydra", "distill", r, ".hydra", "overrides.yaml")
                if os.path.isfile(ov) and "resume_ckpt=" in open(ov).read():
                    resumed.append(r)
    report("PASS" if not todo else "FAIL", "complete", f"{n - len({x.split(':')[0].split('/')[0] for x in todo})} of {n} runs trained and evaluated"
           + ("" if not todo else ": missing " + "; ".join(todo[:12]) + (f"; ... ({len(todo)} in all)" if len(todo) > 12 else "")))
    report("INFO", "resumed", f"{len(resumed)} run(s) resumed from a checkpoint" + (f": {', '.join(resumed)}" if resumed else ""))



def _complete(out: str, runs: list[str], tasks: list[str]) -> None:
    """``complete`` and ``resumed``: every run of ``runs`` trained and its final export evaluated on every task."""
    todo, resumed = [], []
    for r in runs:
        if not os.path.isfile(os.path.join(out, "students", r, "student.safetensors")):
            todo.append(f"{r}: not trained")
            continue
        for d in sorted(glob.glob(os.path.join(out, "trajectories", r, "step_*")))[-1:]:
            bad = missing_tasks(d, tasks)
            if bad:
                todo.append(f"{r}/{os.path.basename(d)}: {', '.join(bad)}")
        ov = os.path.join(out, "hydra", "distill", r, ".hydra", "overrides.yaml")
        if os.path.isfile(ov) and "resume_ckpt=" in open(ov).read():
            resumed.append(r)
    n = len(runs)
    report("PASS" if not todo else "FAIL", "complete", f"{n - len({x.split(':')[0].split('/')[0] for x in todo})} of {n} runs trained and evaluated"
           + ("" if not todo else ": missing " + "; ".join(todo[:12]) + (f"; ... ({len(todo)} in all)" if len(todo) > 12 else "")))
    report("INFO", "resumed", f"{len(resumed)} run(s) resumed from a checkpoint" + (f": {', '.join(resumed)}" if resumed else ""))


def qat_checks(a, out: str, tasks: list[str], seeds: list[int]) -> None:
    """The checks of quantization-aware distillation from the floating-point student (module docstring)."""
    import yaml

    sizes = [tuple(int(x) for x in z.split("x")) for z in a.sizes.split(",")]
    fmts = a.formats.split(",")
    logs = os.path.join(out, "logs", a.tag)

    def src(L: int, D: int, s: int) -> str:
        return f"{a.prefix}L{L}_D{D}_x1-none_s{s}"

    def run(L: int, D: int, fmt: str, s: int) -> str:
        return f"{a.prefix}L{L}_D{D}_x1-none-{fmt}qat_s{s}"

    sets: dict[tuple, list[str]] = {}
    runs = []
    for L, D in sizes:
        ref = os.path.join(out, "hydra", "distill", src(L, D, 0), ".hydra", "config.yaml")
        ptq_sha: dict[tuple, set[str]] = {}  # the PTQ exports of this size's sources: (images, seed, budgets) -> calibration manifests
        for s in seeds:
            for j in glob.glob(os.path.join(out, "students", src(L, D, s)[: -len(f"_s{s}")] + "-w*ptq-*_s" + str(s), "ptq.json")):
                try:
                    cal = json.load(open(j))["calibration"]
                    ptq_sha.setdefault((cal["images"], cal["seed"], tuple(cal["budgets"])), set()).add(cal["manifest_sha256"])
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        for fmt in fmts:
            for s in seeds:
                r = run(L, D, fmt, s)
                runs.append(r)
                f = os.path.join(out, "hydra", "distill", r, ".hydra", "config.yaml")
                if os.path.isfile(f):
                    st = (yaml.safe_load(open(f)).get("student") or {})
                    diff = recipe_diff(ref, f, IGNORED | QAT_IGNORED) if os.path.isfile(ref) else []
                    if (st.get("quant"), st.get("qat_from")) != (fmt, "float"):
                        diff.insert(0, f"student {st.get('quant')} from {st.get('qat_from')} instead of {fmt} from float")
                    report("PASS" if not diff else "FAIL", "recipe", f"{r}: " + (f"{fmt} QAT from float, otherwise the floating-point recipe"
                           + ("" if os.path.isfile(ref) else f" (no config of {src(L, D, 0)} to compare with)") if not diff else "; ".join(diff)))
                c = os.path.join(logs, r, "qat_calibration.json")
                if not os.path.isfile(c):
                    if os.path.isfile(f):
                        report("FAIL", "calibration", f"{r}: no {os.path.relpath(c, out)} (written when its training started)")
                    continue
                rep = json.load(open(c))
                ci = rep.get("calibration_images") or {}
                key = (ci.get("manifest_sha256"), ci.get("split"), ci.get("images"), ci.get("seed"))
                if rep.get("activation_scales"):
                    sets.setdefault(key, []).append(r)
                    ptq = ptq_sha.get((ci.get("images"), ci.get("seed"), tuple(ci.get("budgets") or ())))
                    if ptq:  # PTQ exports of its size calibrated on as many images, with the same seed and budgets
                        same = ptq == {key[0]}
                        report("PASS" if same else "FAIL", "calibration", f"{r}: " + ("the images" if same else "NOT the images")
                               + f" its size's PTQ exports were calibrated on ({ci.get('images')} images, manifest {str(key[0])[:12]})")
                    else:
                        report("INFO", "calibration", f"{r}: no PTQ export of {L}x{D} calibrated on {ci.get('images')} images (seed "
                               f"{ci.get('seed')}, budgets {ci.get('budgets')}) to compare the images with")
                    cal = rep.get("calibration") or {}
                    report("INFO", "calibration", f"{r}: {cal.get('activation_scales')} activation scales from {cal.get('batches')} images, "
                           f"{cal.get('capped_at_clip_scale')} capped at the clip scale")
    for (sha, split, k, seed), rs in sets.items():
        report("PASS" if split == "train" and len(sets) == 1 else "FAIL", "calibration",
               f"{len(rs)} QAT run(s): {k} {split} images (seed {seed}, manifest {str(sha)[:12]})" + ("" if len(sets) == 1 else "; MORE THAN ONE SET"))
    _complete(out, runs, tasks)


def loop_checks(a, out: str, tasks: list[str], seeds: list[int]) -> None:
    """The checks of the looped students (module docstring)."""
    from safetensors import safe_open

    sizes = [tuple(int(x) for x in z.split("x")) for z in a.sizes.split(",")]
    blocks = [int(k) for k in a.loop_blocks.split(",")]

    def untied(L: int, D: int, s: int) -> str:
        return f"{a.prefix}L{L}_D{D}_x1-none_s{s}"

    def loop(L: int, D: int, k: int, s: int) -> str:
        return f"{a.prefix}L{L}_D{D}_x{L // k}-none-loop_s{s}"

    def step0(r: str) -> str:
        return os.path.join(out, "trajectories", r, "step_00000000", "student.safetensors")

    def params(r: str) -> int | None:
        try:
            return int(json.load(open(os.path.join(out, "students", r, "student_stats.json")))["parameters"])
        except (OSError, ValueError, KeyError):
            return None

    runs = []
    rx = re.compile(r"^(encoder\.encoder\.layers\.)(\d+)(\..*)$")
    for L, D in sizes:
        ref = os.path.join(out, "hydra", "distill", untied(L, D, 0), ".hydra", "config.yaml")
        for s in seeds:
            if untied(L, D, s) not in runs:
                runs.append(untied(L, D, s))
        for k in blocks:
            if k >= L or L % k:
                continue
            for s in seeds:
                for r in (untied(k, D, s),):
                    if r not in runs:
                        runs.append(r)
                runs.append(loop(L, D, k, s))
            # step 0: the same for every seed, and the untied k-layer student looped
            have = [s for s in seeds if os.path.isfile(step0(loop(L, D, k, s)))]
            if len(have) > 1:
                same = len({sha256(step0(loop(L, D, k, s))) for s in have}) == 1
                report("PASS" if same else "FAIL", "step 0", f"{L}x{D} looped {k} x {L // k}: seeds {have} {'identical' if same else 'DIFFER'}")
            base = step0(untied(k, D, 0))
            if have and os.path.isfile(base):
                with safe_open(step0(loop(L, D, k, have[0])), "pt") as fl, safe_open(base, "pt") as fb:
                    bad, n = [], 0
                    for name in fl.keys():
                        m = rx.match(name)
                        other = f"{m.group(1)}{int(m.group(2)) % k}{m.group(3)}" if m else name
                        n += 1
                        if other not in fb.keys() or not fl.get_tensor(name).equal(fb.get_tensor(other)):
                            bad.append(name)
                report("PASS" if not bad else "FAIL", "step 0", f"{loop(L, D, k, have[0])}: " + (f"all {n} tensors are {untied(k, D, 0)}'s at step 0, "
                       f"layer j as its layer j mod {k}" if not bad else f"{len(bad)} of {n} tensors are not {untied(k, D, 0)}'s, e.g. {bad[:3]}"))
            # recipe: the untied run of the same depth and width, but for the sharing
            for s in seeds:
                r = loop(L, D, k, s)
                f = os.path.join(out, "hydra", "distill", r, ".hydra", "config.yaml")
                if not os.path.isfile(f):
                    continue
                import yaml

                st = yaml.safe_load(open(f)).get("student") or {}
                diff = recipe_diff(ref, f, IGNORED | LOOP_IGNORED) if os.path.isfile(ref) else []
                if (st.get("share_pattern"), int(st.get("share_every", 1)), st.get("share_transform")) != ("cycle", L // k, "none"):
                    diff.insert(0, f"sharing {st.get('share_pattern')} x{st.get('share_every')} {st.get('share_transform')} instead of cycle x{L // k} none")
                report("PASS" if not diff else "FAIL", "recipe", f"{r}: " + (f"a block of {k} layers looped {L // k} times, otherwise the recipe of "
                       f"{untied(L, D, 0)}" + ("" if os.path.isfile(ref) else " (no config to compare with)") if not diff else "; ".join(diff)))
            p = {n: params(n) for n in (loop(L, D, k, 0), untied(L, D, 0), untied(k, D, 0))}
            report("INFO", "params", f"{L}x{D} looped {k} x {L // k}: " + ", ".join(f"{n.removeprefix(a.prefix)} {v / 1e6:.2f}M" if v else
                                                                               f"{n.removeprefix(a.prefix)} ?" for n, v in p.items()))
    _complete(out, runs, tasks)


if __name__ == "__main__":
    main()
