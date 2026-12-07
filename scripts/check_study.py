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

    python scripts/check_study.py                 # $ONBOARD_VLM_OUT (scripts/paths.sh, sourced or not); the 20-size grid, seeds 0-2, both inits
    python scripts/check_study.py --depths 8 --widths 384 --seeds 0,1,2 --inits teacher
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare_lmms_runs import compare, runs  # noqa: E402

from onboard_vlm.eval.suites import task_list  # noqa: E402
from onboard_vlm.utils.paths import project_env  # noqa: E402

IGNORED = {"seed", "student.init", "experiment_name", "resume_ckpt", "validate_at_start"}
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
    a = p.parse_args()
    env = dict(os.environ) if a.root else project_env()
    out, tasks = a.root or env["ONBOARD_VLM_OUT"], task_list(a.tasks)
    if not os.path.isdir(out):
        p.error(f"no output root {out} (--root)")
    seeds = [int(s) for s in a.seeds.split(",")]
    sizes = [(int(L), int(D)) for L in a.depths.split(",") for D in a.widths.split(",")]
    teacher = os.path.join(out, "trajectories", f"_teacher_{a.teacher}", "eval", "lmms")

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
        import yaml

        base = flat(yaml.safe_load(open(ref)))
        for i in inits:
            for s in seeds:
                r = run(L, D, i, s)
                f = os.path.join(out, "hydra", "distill", r, ".hydra", "config.yaml")
                if r == run(L, D, "teacher", 0) or not os.path.isfile(f):
                    continue
                cfg = flat(yaml.safe_load(open(f)))
                diff = sorted(k for k in set(base) | set(cfg) if k not in IGNORED and base.get(k) != cfg.get(k))
                report("PASS" if not diff else "FAIL", "recipe", f"{r}: " + ("same configuration as seed 0 but for seed / init / name" if not diff else
                       "differs from seed 0 in " + "; ".join(f"{k}: {base.get(k, '<unset>')} -> {cfg.get(k, '<unset>')}" for k in diff)))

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


if __name__ == "__main__":
    main()
