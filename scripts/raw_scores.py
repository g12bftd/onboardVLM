"""Raw lmms-eval scores (0-100) of the size study: every evaluated snapshot of every run, next to the references.

Rows: the teacher (our wrapper), Google's W8A8 teacher (the bf16 VLM with Google's W8A8 vision tower, ``--study quant``),
Google's whole on-device model (its -qat-mobile checkpoint through lmms-eval's Gemma 4, ``--study quant``), lmms-eval's
own Gemma 4 (``--study checks``), the blind control (grey images), the constant answers (``--study checks``), then one
row per student size, initialisation (teacher / random), teacher precision (``T``: fp, or w8a8 = distilled from
Google's W8A8 teacher), student precision (``S``: fp, or the format of its post-training quantization, ``--study ptq``:
w8a8, w4a8, w2a8, w8, w4, w2), PTQ method (``Q``: <weights>-<activations>, -c<n> / -cs<seed> for another calibration
set; scripts/ptq.py), training method (``M``: bp = backpropagation, mezo / mezo-nh = MeZO on every parameter / on norms
+ head, ridge = closed-form head; ``--study zo``), snapshot (step 0 = before training, final = the last export of a
finished run, step <n> otherwise) and seed, with a
plain mean +- sd over seeds after each group of more than one seed. No statistics beyond that (``scripts/lmms_stats.py``).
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

METHODS = {None: "bp", "-mezo": "mezo", "-mezonh": "mezo-nh", "-ridge": "ridge"}  # run-name suffix -> training method
PTQ = r"(?:-(w[248](?:a8)?)ptq-((?:rtn|mse|gptq|qronos)(?:-(?:clip|pct|mse|max))?(?:-c\d+)?(?:-cs\d+)?))?"  # scripts/ptq.py's names
FORMATS = ("w8a8", "w4a8", "w2a8", "w8", "w4", "w2")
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
    p.add_argument("--teacher", default="e2b", help="trajectories/_teacher_<key> holds the teacher and blind references "
                   "(and _teacher_<key>_w8a8 Google's W8A8 teacher's)")
    p.add_argument("--csv", default=None, help="default: <root>/tables/raw_scores.csv")
    a = p.parse_args()
    tasks = task_list(a.tasks)
    out_root = a.root or project_env()["ONBOARD_VLM_OUT"]
    if not os.path.isdir(out_root):
        p.error(f"no output root {out_root} (--root)")
    T = os.path.join(out_root, "trajectories", f"_teacher_{a.teacher}", "eval")

    def row(g: int, model: str, sc: dict, init: str = "", tq: str = "", sq: str = "", snap: str = "", seed: str = "", method: str = "",
            ptq: str = "") -> dict:
        return {"g": g, "model": model, "init": init, "T": tq, "S": sq, "Q": ptq, "M": method, "snap": snap, "seed": seed, "sc": sc}

    rows = []
    TQ = os.path.join(out_root, "trajectories", f"_teacher_{a.teacher}_w8a8", "eval", "lmms")
    MOBILE = os.path.join(out_root, "lmms_eval", "control_full", f"gemma4_mobile_{a.teacher}")
    for name, d in (("teacher", os.path.join(T, "lmms")), ("teacher W8A8 (Google)", TQ), ("Google on-device (mobile)", MOBILE),
                    ("teacher (lmms-eval gemma4)", os.path.join(out_root, "lmms_eval", "control_full", "gemma4")),
                    ("blind (grey images)", os.path.join(T, "lmms_blind"))):
        if d not in (TQ, MOBILE) or os.path.isdir(d):
            rows.append(row(0, name, scores(d, tasks)))
    for d in sorted(glob.glob(os.path.join(out_root, "lmms_eval", "dummy", "*"))):
        if os.path.isdir(d):
            rows.append(row(1, f"always '{os.path.basename(d)}'", scores(d, tasks)))
    exact: dict[tuple[int, int], int] = {}  # (layers, width) -> parameters of the export
    wbytes: dict[tuple[int, int, str], int] = {}  # (layers, width, bf16 | w8a8 | w4a8 | w2a8) -> bytes of the deployed weights
    # runs of either teacher precision: the W8A8 teacher's key is the teacher's + "_w8a8" (lit_e2b_it_w8a8_...)
    key = re.match(r"lit_([a-z0-9]+_it)_", a.prefix)
    prefixes = [a.prefix] + ([a.prefix.replace(key.group(1), key.group(1) + "_w8a8", 1)] if key else [])
    pat = re.compile("(" + "|".join(map(re.escape, prefixes)) + r")lr([\d.]+)_L(\d+)_D(\d+)_x1-none(-random)?" + PTQ + r"(-mezo|-mezonh|-ridge)?_s(\d+)")
    for run in sorted(glob.glob(os.path.join(out_root, "trajectories", "lit_*"))):
        m = pat.fullmatch(os.path.basename(run))
        if not m:
            continue
        pre, lr, L, D, rand, fmt, pm, zo, seed = m.groups()
        tq, sq = "fp" if pre == a.prefix else "w8a8", fmt or "fp"
        steps = sorted(glob.glob(os.path.join(run, "step_*")))
        trained = os.path.isfile(os.path.join(out_root, "students", os.path.basename(run), "student.safetensors"))
        for i, st in enumerate(steps):
            try:  # the same for every initialisation, seed and step of a size (shared weights counted once)
                stats = json.load(open(os.path.join(st, "student_stats.json")))
                exact.setdefault((int(L), int(D)), int(stats["parameters"]))
                for fmt, b in (stats.get("weight_bytes") or {}).items():
                    if b:
                        wbytes.setdefault((int(L), int(D), fmt), int(b))
            except (OSError, ValueError, KeyError, TypeError):
                pass
            sc = scores(os.path.join(st, "eval", "lmms"), tasks)
            if sc:
                step = int(os.path.basename(st)[5:])
                snap = "step 0" if step == 0 else ("final" if i == len(steps) - 1 and trained else f"step {step}")
                rows.append(row(2, f"{L}x{D}" + ("" if float(lr) == 0.001 or zo == "-ridge" else f" lr{lr}"), sc, "random" if rand else "teacher",
                                tq, sq, snap, seed, METHODS[zo], pm or ""))

    def size(model: str) -> tuple[int, int]:
        L, D = model.split()[0].split("x")
        return int(L), int(D)

    def params(model: str) -> int:
        L, D = size(model)
        return exact.get((L, D), 16 * L * D * D + 2 * 10240 * D + 768 * D)  # estimate: blocks + position table + patch embedding

    def weights(r: dict) -> int | None:
        """Bytes of the deployed weights: bf16 (2 bytes per parameter) or the quantized format (student_stats.json; a
        weight-only format stores what its a8 counterpart does, with zero activation scales)."""
        if r["S"] == "fp":
            return wbytes.get((*size(r["model"]), "bf16"), 2 * params(r["model"]) if size(r["model"]) in exact else None)
        return wbytes.get((*size(r["model"]), r["S"] if r["S"].endswith("a8") else r["S"] + "a8"))

    order = {"step 0": 0, "final": 2}
    prec = {"fp": 0, **{f: i + 1 for i, f in enumerate(FORMATS)}}
    meth = {v: i for i, v in enumerate(METHODS.values())}
    rows.sort(key=lambda r: (0,) if r["g"] == 0 else (1, r["model"]) if r["g"] == 1 else
              (2, -params(r["model"]), meth[r["M"]], r["model"], r["init"], prec[r["T"]], prec[r["S"]], r["Q"], order.get(r["snap"], 1),
               int(r["snap"].split()[-1]) if r["snap"].startswith("step ") else 0, int(r["seed"])))
    head = (f"{'model':<27}{'params':>8}{'weights':>10}  {'init':<8}{'T':<5}{'S':<5}{'Q':<16}{'M':<8} {'snapshot':<12}{'seed':>4} "
            + "".join(f"{SHORT.get(t, t)[:9]:>10}" for t in tasks))
    print("raw lmms-eval scores (0-100); '-' = not evaluated, '~' after a score = fewer questions than the full split")
    print("T: teacher precision (fp; w8a8 = Google's W8A8 teacher); S / Q: student precision (fp, or the format of its PTQ) / "
          "PTQ method (scripts/ptq.py);")
    print("M: training method (bp = backpropagation, mezo, mezo-nh = MeZO on norms + head, ridge = closed-form head); "
          "weights: deployed bytes in MiB (bf16, or the quantized format)")
    print(head)
    out = []
    for i, r in enumerate(rows):
        g, sc = r["g"], r["sc"]
        if i == 0 or g != rows[i - 1]["g"]:
            print("-" * len(head))
        p_ = f"{'' if size(r['model']) in exact else '~'}{params(r['model']) / 1e6:.1f}M" if g == 2 else ""
        wb = weights(r) if g == 2 else None
        cells = "".join(f"{'-':>10}" if t not in sc else f"{sc[t][0]:>9.1f}" + ("~" if sc[t][1] and sc[t][2] and sc[t][1] < sc[t][2] else " ")
                        for t in tasks)
        w_ = f"{wb / 2**20:.1f}" if wb else ("?" if g == 2 else "")
        print(f"{r['model']:<27}{p_:>8}{w_:>10}  {r['init']:<8}{r['T']:<5}{r['S']:<5}{r['Q']:<16}{r['M']:<8} {r['snap']:<12}{r['seed']:>4} {cells}")
        out.append({"model": r["model"], "params": params(r["model"]) if g == 2 else "", "weight_bytes": wb or "", "init": r["init"],
                    "teacher_precision": r["T"], "student_precision": r["S"], "ptq_method": r["Q"], "method": r["M"], "snapshot": r["snap"],
                    "seed": r["seed"],
                    **{t: round(sc[t][0], 2) if t in sc else "" for t in tasks},
                    **{f"{t}_questions": sc[t][1] if t in sc else "" for t in tasks}})
        group = lambda x: (x["g"], x["model"], x["init"], x["T"], x["S"], x["Q"], x["M"], x["snap"])  # noqa: E731
        if g == 2 and (i == len(rows) - 1 or group(rows[i + 1]) != group(r)):  # after the last seed of a group: mean +- sd
            reps = [x["sc"] for x in rows if group(x) == group(r)]
            if len(reps) > 1:
                cells = "".join((f"{statistics.mean(x[t][0] for x in reps):.1f}±{statistics.stdev(x[t][0] for x in reps):.1f}".rjust(9) + " ")
                                if all(t in x for x in reps) else f"{'-':>10}" for t in tasks)
                print(f"{'':<27}{'':>8}{'':>10}  {'':<8}{'':<5}{'':<5}{'':<16}{'':<8} {'mean ± sd':<12}{len(reps):>4} {cells}")
    path = a.csv or os.path.join(out_root, "tables", "raw_scores.csv")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["model"])
        w.writeheader()
        w.writerows(out)
    print(f"\n{len(out)} rows -> {path}")


if __name__ == "__main__":
    main()
