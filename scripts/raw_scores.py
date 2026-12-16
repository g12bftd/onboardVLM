"""Raw lmms-eval scores (0-100) of the size study: every evaluated snapshot of every run, next to the references.

Rows: the teacher (our wrapper), Google's W8A8 teacher (the bf16 VLM with Google's W8A8 vision tower, ``--study quant``),
Google's whole on-device model (its -qat-mobile checkpoint through lmms-eval's Gemma 4, ``--study quant``), lmms-eval's
own Gemma 4 (``--study checks``), the blind control (grey images), the constant answers (``--study checks``), then one
row per student size, initialisation (teacher / random), teacher precision (``T``: fp, or w8a8 = distilled from
Google's W8A8 teacher), student precision (``S``: fp, or the format of its post-training quantization, ``--study ptq``:
w8a8, w4a8, w2a8, w8, w4, w2, or of its quantization-aware distillation, ``--study qat``), PTQ method (``Q``:
<weights>-<activations>, -c<n> / -cs<seed> for another calibration set; scripts/ptq.py; ``QAT`` for quantization-aware
distillation from the floating-point student), training method (``M``: bp = backpropagation, mezo / mezo-nh = MeZO on every parameter / on norms
+ head, ridge = closed-form head; ``--study zo``), snapshot (step 0 = before training, final = the last export of a
finished run, step <n> otherwise) and seed, with a looped student (``--study loop``) named ``<L>x<D> loop<k>`` (a block
of k distinct layers applied L / k times), with a
plain mean +- sd over seeds after each group of more than one seed. No statistics beyond that (``scripts/lmms_stats.py``).
Each score is lmms-eval's own headline metric of the task (``onboard_vlm/eval/suites.py``), read from its results
file. ``~`` after a score: fewer questions than the full split (an ``--limit`` run); ``-``: not evaluated. ``params``:
vision-encoder parameters of the export (``student_stats.json``, else the memory model of its ``student_config.json``;
``~`` = estimated from the size when neither is there).

Memory of the vision encoder in the row's precision (``S``; the teacher rows: bf16, Google's W8A8 tower), from the
per-operation memory model (``onboard_vlm/memory_model.py``, ``docs/memory.md``; the architecture is read from the
export's ``student_config.json``): ``weights`` = bytes of every stored tensor (bf16, or the format's packed integers,
scales and, weight-only, Gemma 4's float clip bounds); ``peak`` = the peak memory allocated over the encoder's operations
on the worst-case image of ``--memory_budget`` tokens (DroNet / DORY: each operation's inputs, outputs and weights and
every tensor held across it; the weights of the other operations are not in memory); ``resident`` = every weight in
memory + the activation peak (a runtime that loads the whole encoder). ``--memory_attention``: ``unfused`` (attention as
the model writes it, the scores [H, N, N] materialised; default) or ``fused`` (flash attention). MiB = 2^20 bytes on
screen, bytes in the CSV.

    python scripts/raw_scores.py                  # $ONBOARD_VLM_OUT (scripts/paths.sh, sourced or not); writes <root>/tables/raw_scores.csv
    python scripts/raw_scores.py --tasks six --prefix lit_e2b_it_full280_mse_mx0.0_
    python scripts/raw_scores.py --models 12x384,16x384,12x512,16x512 --init teacher --final   # those students' final rows, every precision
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
QAT = r"(?:-(w[248](?:a8)?)qat)?"  # quantization-aware distillation from the floating-point student (onboard_vlm/quant/qat.py)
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
    p.add_argument("--prefix", default="lit_e2b_it_full280_mse_mx0.0_", help="runs: <prefix>lr<lr>_L<n>_D<n>_x1-none[-random]_s<seed> "
                   "(and the PTQ, QAT, looped and MeZO / ridge variants)")
    p.add_argument("--teacher", default="e2b", help="trajectories/_teacher_<key> holds the teacher and blind references "
                   "(and _teacher_<key>_w8a8 Google's W8A8 teacher's)")
    p.add_argument("--csv", default=None, help="default: <root>/tables/raw_scores.csv")
    p.add_argument("--memory_budget", type=int, default=280, help="token budget of the peak-memory columns (worst-case image)")
    p.add_argument("--memory_attention", default="unfused", choices=("unfused", "per_head", "fused"), help="attention of the memory columns")
    p.add_argument("--models", default=None, help="only these students, comma-separated, as the model column names them (e.g. "
                   "12x384,16x512 or '16x512 loop4'; every precision and seed of each); the reference rows are always shown")
    p.add_argument("--init", default="all", choices=("all", "teacher", "random"), help="only the students of this initialisation")
    p.add_argument("--final", action="store_true", help="only each student's final snapshot: the end of its training, or of its "
                   "PTQ / QAT (no step 0, no intermediate step)")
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
    TOWER = {"teacher": "fp", "teacher W8A8 (Google)": "w8a8", "Google on-device (mobile)": "w8a8", "teacher (lmms-eval gemma4)": "fp"}
    for name, d in (("teacher", os.path.join(T, "lmms")), ("teacher W8A8 (Google)", TQ), ("Google on-device (mobile)", MOBILE),
                    ("teacher (lmms-eval gemma4)", os.path.join(out_root, "lmms_eval", "control_full", "gemma4")),
                    ("blind (grey images)", os.path.join(T, "lmms_blind"))):
        if d not in (TQ, MOBILE) or os.path.isdir(d):
            rows.append(row(0, name, scores(d, tasks)))
    for d in sorted(glob.glob(os.path.join(out_root, "lmms_eval", "dummy", "*"))):
        if os.path.isdir(d):
            rows.append(row(1, f"always '{os.path.basename(d)}'", scores(d, tasks)))
    # an architecture: (layers, width, distinct layers): a looped student (-loop, x<k>) has layers / k distinct layers
    exact: dict[tuple[int, int, int], int] = {}  # architecture -> parameters of the export
    configs: dict[tuple[int, int, int], dict] = {}  # architecture -> student_config.json of an export
    wbytes: dict[tuple[int, int, int, str], int] = {}  # (architecture, bf16 | w8a8 | ...) -> bytes of the deployed weights
    # runs of either teacher precision: the W8A8 teacher's key is the teacher's + "_w8a8" (lit_e2b_it_w8a8_...)
    key = re.match(r"lit_([a-z0-9]+_it)_", a.prefix)
    prefixes = [a.prefix] + ([a.prefix.replace(key.group(1), key.group(1) + "_w8a8", 1)] if key else [])
    pat = re.compile("(" + "|".join(map(re.escape, prefixes)) + r")lr([\d.]+)_L(\d+)_D(\d+)_x(\d+)-none(-random)?(-loop)?" + PTQ + QAT
                     + r"(-mezo|-mezonh|-ridge)?_s(\d+)")
    for run in sorted(glob.glob(os.path.join(out_root, "trajectories", "lit_*"))):
        m = pat.fullmatch(os.path.basename(run))
        if not m or (m.group(5) != "1") != bool(m.group(7)):  # shared weights: the looped students only
            continue
        pre, lr, L, D, k, rand, loop, fmt, pm, qfmt, zo, seed = m.groups()
        tq, sq = "fp" if pre == a.prefix else "w8a8", fmt or qfmt or "fp"
        pm = "QAT" if qfmt else pm
        arch = (int(L), int(D), int(L) // int(k))
        steps = sorted(glob.glob(os.path.join(run, "step_*")))
        trained = os.path.isfile(os.path.join(out_root, "students", os.path.basename(run), "student.safetensors"))
        for i, st in enumerate(steps):
            try:
                configs.setdefault(arch, json.load(open(os.path.join(st, "student_config.json"))))
            except (OSError, ValueError):
                pass
            try:  # the same for every initialisation, seed and step of an architecture (shared weights counted once)
                stats = json.load(open(os.path.join(st, "student_stats.json")))
                exact.setdefault(arch, int(stats["parameters"]))
                for fmt, b in (stats.get("weight_bytes") or {}).items():
                    if b:
                        wbytes.setdefault((*arch, fmt), int(b))
            except (OSError, ValueError, KeyError, TypeError):
                pass
            sc = scores(os.path.join(st, "eval", "lmms"), tasks)
            if sc:
                step = int(os.path.basename(st)[5:])
                snap = "step 0" if step == 0 else ("final" if i == len(steps) - 1 and trained else f"step {step}")
                rows.append(row(2, f"{L}x{D}" + (f" loop{arch[2]}" if loop else "") + ("" if float(lr) == 0.001 or zo == "-ridge" else f" lr{lr}"), sc,
                                "random" if rand else "teacher",
                                tq, sq, snap, seed, METHODS[zo], pm or ""))

    if a.models:  # the selections apply to the student rows (group 2) only
        want = [m.strip() for m in a.models.split(",") if m.strip()]
        absent = [m for m in want if not any(r["g"] == 2 and r["model"] == m for r in rows)]
        if absent:
            print(f"[raw_scores] --models: no evaluated student named {absent} (the model column's names, e.g. 12x384)", file=sys.stderr)
        rows = [r for r in rows if r["g"] != 2 or r["model"] in want]
    if a.init != "all":
        rows = [r for r in rows if r["g"] != 2 or r["init"] == a.init]
    if a.final:
        rows = [r for r in rows if r["g"] != 2 or r["snap"] == "final"]

    def size(model: str) -> tuple[int, int, int]:
        """The architecture of a row: (layers, width, distinct layers)."""
        parts = model.split()
        L, D = (int(x) for x in parts[0].split("x"))
        return L, D, next((int(t[4:]) for t in parts[1:] if t.startswith("loop")), L)

    def params(model: str) -> int:
        """student_stats.json's, else the memory model's (exact, from an export's config), else an estimate."""
        key = size(model)
        if key in exact:
            return exact[key]
        m = memory(key, "fp")
        _, D, b = key
        return m["params"] if m else 16 * b * D * D + 2 * 10240 * D + 768 * D  # estimate: blocks + position table + patch embedding

    def params_known(model: str) -> bool:
        return size(model) in exact or spec(size(model)) is not None

    from onboard_vlm import memory_model as mm

    n_patches = mm.max_patches(a.memory_budget)
    specs: dict = {}

    def spec(key):
        """The architecture of a size (``(layers, width, distinct layers)``) or of the teacher (``"teacher"``), from an export's config;
        ``None`` when no export of it has one (or its teacher's config is not available)."""
        if key not in specs:
            specs[key] = None
            cfg = configs.get(key) if key != "teacher" else next(iter(configs.values()), None)
            try:
                if cfg is not None:
                    specs[key] = mm.teacher_spec(cfg) if key == "teacher" else mm.spec_from_config(cfg)
            except Exception as e:  # never fail the table over a statistic: the memory columns stay empty
                print(f"[raw_scores] no memory model for {key}: {e!r}"[:300], file=sys.stderr)
        return specs[key]

    memo: dict = {}

    def memory(key, prec: str) -> dict | None:
        """Weights, peak (layer-wise) and resident peak (bytes), and the parameters, of an encoder in a precision."""
        sp = spec(key)
        if sp is None:
            return None
        if (key, prec) not in memo:
            g = mm.vit_graph(sp, prec, n_patches, a.memory_attention)
            u, res = g.analyse("layer"), g.analyse("resident")
            memo[key, prec] = {"weights": u["weight_bytes"], "peak": u["peak_bytes"], "resident": res["peak_bytes"], "params": u["parameters"]}
        return memo[key, prec]

    def weights(r: dict) -> int | None:
        """Bytes of the deployed weights in the row's precision (the memory model; without an export's config:
        student_stats.json's ``weight_bytes``, 2 bytes per parameter for bf16)."""
        m = memory(size(r["model"]), r["S"])
        if m is not None:
            return m["weights"]
        return wbytes.get((*size(r["model"]), "bf16" if r["S"] == "fp" else r["S"]))

    order = {"step 0": 0, "final": 2}
    prec = {"fp": 0, **{f: i + 1 for i, f in enumerate(FORMATS)}}
    meth = {v: i for i, v in enumerate(METHODS.values())}
    rows.sort(key=lambda r: (0,) if r["g"] == 0 else (1, r["model"]) if r["g"] == 1 else
              (2, -params(r["model"]), meth[r["M"]], r["model"], r["init"], prec[r["T"]], prec[r["S"]], r["Q"], order.get(r["snap"], 1),
               int(r["snap"].split()[-1]) if r["snap"].startswith("step ") else 0, int(r["seed"])))
    head = (f"{'model':<27}{'params':>8}{'weights':>10}{'peak':>9}{'resident':>9}  {'init':<8}{'T':<5}{'S':<5}{'Q':<16}{'M':<8} {'snapshot':<12}{'seed':>4} "
            + "".join(f"{SHORT.get(t, t)[:9]:>10}" for t in tasks))
    print("raw lmms-eval scores (0-100); '-' = not evaluated, '~' after a score = fewer questions than the full split")
    print("T: teacher precision (fp; w8a8 = Google's W8A8 teacher); S / Q: student precision (fp, or the format of its PTQ / QAT) / "
          "PTQ method (scripts/ptq.py) or QAT (quantization-aware distillation); <L>x<D> loop<k>: a block of k layers looped L / k times;")
    print("M: training method (bp = backpropagation, mezo, mezo-nh = MeZO on norms + head, ridge = closed-form head); "
          "weights: deployed bytes in MiB (bf16, or the quantized format)")
    print(f"peak: peak memory allocated by the vision encoder in MiB (every live tensor + the running operation's weights: DroNet / DORY; "
          f"docs/memory.md); resident: all weights + the activation peak; worst-case image of {a.memory_budget} tokens ({n_patches} patches), "
          f"attention {a.memory_attention}")
    print(head)
    out = []
    for i, r in enumerate(rows):
        g, sc = r["g"], r["sc"]
        if i == 0 or g != rows[i - 1]["g"]:
            print("-" * len(head))
        mem = memory(size(r["model"]), r["S"]) if g == 2 else memory("teacher", TOWER[r["model"]]) if r["model"] in TOWER else None
        p_ = f"{'' if params_known(r['model']) else '~'}{params(r['model']) / 1e6:.1f}M" if g == 2 else f"{mem['params'] / 1e6:.1f}M" if mem else ""
        wb = weights(r) if g == 2 else mem["weights"] if mem else None
        cells = "".join(f"{'-':>10}" if t not in sc else f"{sc[t][0]:>9.1f}" + ("~" if sc[t][1] and sc[t][2] and sc[t][1] < sc[t][2] else " ")
                        for t in tasks)
        w_ = f"{wb / 2**20:.1f}" if wb else ("?" if g == 2 else "")
        pk = [f"{mem[k] / 2**20:.1f}" if mem else ("?" if g == 2 else "") for k in ("peak", "resident")]
        print(f"{r['model']:<27}{p_:>8}{w_:>10}{pk[0]:>9}{pk[1]:>9}  {r['init']:<8}{r['T']:<5}{r['S']:<5}{r['Q']:<16}{r['M']:<8} {r['snap']:<12}{r['seed']:>4} {cells}")
        out.append({"model": r["model"], "params": params(r["model"]) if g == 2 else mem["params"] if mem else "", "weight_bytes": wb or "",
                    "peak_bytes": mem["peak"] if mem else "", "resident_peak_bytes": mem["resident"] if mem else "", "init": r["init"],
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
                print(f"{'':<27}{'':>8}{'':>10}{'':>9}{'':>9}  {'':<8}{'':<5}{'':<5}{'':<16}{'':<8} {'mean ± sd':<12}{len(reps):>4} {cells}")
    path = a.csv or os.path.join(out_root, "tables", "raw_scores.csv")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["model"])
        w.writeheader()
        w.writerows(out)
    print(f"\n{len(out)} rows -> {path}")


if __name__ == "__main__":
    main()
