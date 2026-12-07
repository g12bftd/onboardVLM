"""Raw lmms-eval scores (0-100) of the size study: every evaluated snapshot of every run, next to the references.

Rows: the teacher (our wrapper), lmms-eval's own Gemma 4 (``--study checks``), the blind control (grey images), the
constant answers (``--study checks``), then one row per student size, initialisation (teacher / random), snapshot
(step 0 = before training, final = the last export of a finished run, step <n> otherwise) and seed, with a plain
mean +- sd over seeds after each group of more than one seed. No statistics beyond that (``scripts/lmms_stats.py``).
Each score is lmms-eval's own headline metric of the task (``onboard_vlm/eval/suites.py``), read from its results
file. ``~`` after a score: fewer questions than the full split (an ``--limit`` run); ``-``: not evaluated. ``params``:
vision-encoder parameters of the export (``student_stats.json``; ``~`` = estimated from the size when missing).

    python scripts/raw_scores.py                  # $ONBOARD_VLM_OUT (scripts/paths.sh, sourced or not); writes <root>/tables/raw_scores.csv
    python scripts/raw_scores.py --tasks six --prefix lit_e2b_it_full280_mse_mx0.0_
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onboard_vlm.eval.suites import HEADLINE, task_list, to_100  # noqa: E402
from onboard_vlm.utils.paths import project_env  # noqa: E402

SHORT = {"textvqa_val": "TextVQA", "chartqa": "ChartQA", "pope": "POPE", "cv_bench_2d": "CVB-2D", "cv_bench_3d": "CVB-3D",
         "vizwiz_vqa_val": "VizWiz"}


def scores(root: str, tasks: list[str]) -> dict[str, tuple[float, int | None, int | None]]:
    """``{task: (score 0-100, questions scored, questions in the split)}`` from the latest lmms-eval result of each task."""
    got: dict[str, tuple[float, int | None, int | None]] = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True), key=os.path.getmtime):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        for t in tasks:
            r = d.get("results", {}).get(t)
            key = HEADLINE.get(t, (None,))[0]
            v = None if r is None or key is None else r.get(f"{key},none", r.get(key))
            if isinstance(v, (int, float)):
                n = d.get("n-samples", {}).get(t, {})
                got[t] = (to_100(t, v), n.get("effective"), n.get("original"))
    return got


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="output root (default: $ONBOARD_VLM_OUT of scripts/paths.sh)")
    p.add_argument("--tasks", default="six", help="lmms-eval tasks or sets of suites.TASK_SETS, comma-separated")
    p.add_argument("--prefix", default="lit_e2b_it_full280_mse_mx0.0_", help="runs: <prefix>lr<lr>_L<n>_D<n>_x1-none[-random]_s<seed>")
    p.add_argument("--teacher", default="e2b", help="trajectories/_teacher_<key> holds the teacher and blind references")
    p.add_argument("--csv", default=None, help="default: <root>/tables/raw_scores.csv")
    a = p.parse_args()
    tasks = task_list(a.tasks)
    out_root = a.root or project_env()["ONBOARD_VLM_OUT"]
    if not os.path.isdir(out_root):
        p.error(f"no output root {out_root} (--root)")
    T = os.path.join(out_root, "trajectories", f"_teacher_{a.teacher}", "eval")

    rows = []  # (group, model, init, snapshot, seed, scores)
    for name, d in (("teacher", os.path.join(T, "lmms")), ("teacher (lmms-eval gemma4)", os.path.join(out_root, "lmms_eval", "control_full", "gemma4")),
                    ("blind (grey images)", os.path.join(T, "lmms_blind"))):
        rows.append((0, name, "", "", "", scores(d, tasks)))
    for d in sorted(glob.glob(os.path.join(out_root, "lmms_eval", "dummy", "*"))):
        if os.path.isdir(d):
            rows.append((1, f"always '{os.path.basename(d)}'", "", "", "", scores(d, tasks)))
    exact: dict[tuple[int, int], int] = {}  # (layers, width) -> parameters of the export
    pat = re.compile(re.escape(a.prefix) + r"lr([\d.]+)_L(\d+)_D(\d+)_x1-none(-random)?_s(\d+)")
    for run in sorted(glob.glob(os.path.join(out_root, "trajectories", a.prefix + "*"))):
        m = pat.fullmatch(os.path.basename(run))
        if not m:
            continue
        lr, L, D, rand, seed = m.groups()
        steps = sorted(glob.glob(os.path.join(run, "step_*")))
        trained = os.path.isfile(os.path.join(out_root, "students", os.path.basename(run), "student.safetensors"))
        for i, st in enumerate(steps):
            try:  # the same for every initialisation, seed and step of a size (shared weights counted once)
                exact.setdefault((int(L), int(D)), int(json.load(open(os.path.join(st, "student_stats.json")))["parameters"]))
            except (OSError, ValueError, KeyError):
                pass
            sc = scores(os.path.join(st, "eval", "lmms"), tasks)
            if sc:
                step = int(os.path.basename(st)[5:])
                snap = "step 0" if step == 0 else ("final" if i == len(steps) - 1 and trained else f"step {step}")
                rows.append((2, f"{L}x{D}" + ("" if float(lr) == 0.001 else f" lr{lr}"), "random" if rand else "teacher", snap, seed, sc))

    def size(model: str) -> tuple[int, int]:
        L, D = model.split()[0].split("x")
        return int(L), int(D)

    def params(model: str) -> int:
        L, D = size(model)
        return exact.get((L, D), 16 * L * D * D + 2 * 10240 * D + 768 * D)  # estimate: blocks + position table + patch embedding

    order = {"step 0": 0, "final": 2}
    rows.sort(key=lambda r: (0,) if r[0] == 0 else (1, r[1]) if r[0] == 1 else
              (2, -params(r[1]), r[1], r[2], order.get(r[3], 1), int(r[3].split()[-1]) if r[3].startswith("step ") else 0, int(r[4])))
    head = f"{'model':<27}{'params':>8}  {'init':<8}{'snapshot':<12}{'seed':>4} " + "".join(f"{SHORT.get(t, t)[:9]:>10}" for t in tasks)
    print("raw lmms-eval scores (0-100); '-' = not evaluated, '~' after a score = fewer questions than the full split")
    print(head)
    out = []
    for i, (g, model, init, snap, seed, sc) in enumerate(rows):
        if i == 0 or g != rows[i - 1][0]:
            print("-" * len(head))
        p_ = f"{'' if size(model) in exact else '~'}{params(model) / 1e6:.1f}M" if g == 2 else ""
        cells = "".join(f"{'-':>10}" if t not in sc else f"{sc[t][0]:>9.1f}" + ("~" if sc[t][1] and sc[t][2] and sc[t][1] < sc[t][2] else " ")
                        for t in tasks)
        print(f"{model:<27}{p_:>8}  {init:<8}{snap:<12}{seed:>4} {cells}")
        out.append({"model": model, "params": params(model) if g == 2 else "", "init": init, "snapshot": snap, "seed": seed,
                    **{t: round(sc[t][0], 2) if t in sc else "" for t in tasks},
                    **{f"{t}_questions": sc[t][1] if t in sc else "" for t in tasks}})
        key = (g, model, init, snap)
        if g == 2 and (i == len(rows) - 1 or rows[i + 1][:4] != key):  # after the last seed of a group: mean +- sd
            reps = [r[5] for r in rows if r[:4] == key]
            if len(reps) > 1:
                cells = "".join((f"{statistics.mean(r[t][0] for r in reps):.1f}±{statistics.stdev(r[t][0] for r in reps):.1f}".rjust(9) + " ")
                                if all(t in r for r in reps) else f"{'-':>10}" for t in tasks)
                print(f"{'':<27}{'':>8}  {'':<8}{'mean ± sd':<12}{len(reps):>4} {cells}")
    path = a.csv or os.path.join(out_root, "tables", "raw_scores.csv")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["model"])
        w.writeheader()
        w.writerows(out)
    print(f"\n{len(out)} rows -> {path}")


if __name__ == "__main__":
    main()
