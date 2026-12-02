"""Statistics of the general suite computed with lmms-eval's own scoring: run in the lmms-eval environment.

    conda run -n onboardvlm-lmms python scripts/lmms_stats.py \\
        --model teacher=$T/eval/lmms --model blind=$T/eval/lmms_blind --model identity=$S/eval/lmms \\
        --reference teacher --blind blind --out $ONBOARD_VLM_OUT/tables/identity_suite

Nothing is re-scored here. For every benchmark, the headline metric (onboard_vlm.eval.suites.HEADLINE) is computed by
the aggregation function lmms-eval itself uses for it (the task's own YAML: ``mean``, POPE's F1, MME's acc + acc+, MMVP's
pair accuracy, OCRBench's score, ...) from the per-question values lmms-eval logged (``--log_samples``):

* check: applied to all logged questions, it must reproduce the score lmms-eval reported (``*_results.json``) to 1e-6,
  else the benchmark is reported INVALID and the script exits non-zero (an incomplete or mismatched log);
* 95% CI: percentile bootstrap over the benchmark's scoring units, aggregated with that same function. The unit is the
  question, except where the metric scores groups: MME's image (two questions; acc+ needs both), MMVP's pair. Drawn
  units get fresh ids, so a unit drawn twice counts twice instead of merging;
* paired difference vs ``--reference``: the same resampled units for both models (they must have logged the same
  questions), two-sided bootstrap p-value, Holm-corrected over the benchmarks of each model;
* categories / overall / retention / visual retention from the validated headline scores (onboard_vlm.eval.suites).

Module-level state some aggregations keep (OCRBench accumulates into a global dict) is restored before every call, and
files they write go to a temporary directory.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import inspect
import io
import json
import os
import random
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# metrics that score groups of questions: (fields that identify a group in the per-question value)
GROUP_FIELDS: dict[str, tuple[str, ...]] = {"mme": ("category", "question_id"), "mmvp": ("pair_index",)}
# the field that the aggregation groups by, rewritten per drawn copy so duplicates stay separate groups
RELABEL_FIELD: dict[str, str] = {"mme": "question_id", "mmvp": "pair_index"}


class Aggregator:
    """lmms-eval's aggregation for one (task, metric), callable repeatedly with identical results."""

    def __init__(self, task: str, metric: str, yaml_path: str):
        from lmms_eval.api.registry import get_aggregation
        from lmms_eval.utils import load_yaml_config

        cfg = load_yaml_config(yaml_path, mode="full")
        spec = {m["metric"]: m for m in cfg.get("metric_list", [])}
        if metric not in spec:
            raise KeyError(f"{task}: metric {metric!r} not in its lmms-eval config ({sorted(spec)})")
        agg = spec[metric].get("aggregation", "mean")
        self.name = agg if isinstance(agg, str) else f"{agg.__module__}.{agg.__name__}"
        self.fn: Callable = get_aggregation(agg) if isinstance(agg, str) else agg
        self.is_mean = isinstance(agg, str) and agg == "mean"
        self.tmp = tempfile.mkdtemp(prefix="lmms_stats_")
        params = list(inspect.signature(self.fn).parameters)
        self.takes_args = len(params) >= 2 and params[1] == "args"
        # snapshot of the mutable globals (dicts / lists) the function itself sees (lmms-eval loads task code under its own
        # module names, so its __globals__, not sys.modules), restored before every call
        self.globals = getattr(self.fn, "__globals__", None)
        self.state = {}
        for k, v in (self.globals or {}).items():
            if isinstance(v, (dict, list)) and not k.startswith("__"):
                try:
                    self.state[k] = copy.deepcopy(v)
                except Exception:  # noqa: BLE001 - not copyable: not plain accumulator state
                    pass

    def __call__(self, values: list) -> float:
        for k, v in self.state.items():
            self.globals[k] = copy.deepcopy(v)
        with contextlib.redirect_stdout(io.StringIO()):  # some print their tables on every call (MMMU)
            if self.takes_args:
                out = self.fn(values, SimpleNamespace(output_path=self.tmp, log_samples=False))
            else:
                out = self.fn(values)
        return float(out)


def find_task_files(root: str) -> dict[str, tuple[str, str, str]]:
    """``{task: (results json, samples jsonl, date_id)}``, the latest run of each task under ``root``."""
    out: dict[str, tuple[str, str, str]] = {}
    for res in sorted(glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True), key=os.path.getmtime):
        date_id = os.path.basename(res)[: -len("_results.json")]
        try:
            tasks = json.load(open(res)).get("results", {})
        except (OSError, ValueError):
            continue
        for t in tasks:
            samples = os.path.join(os.path.dirname(res), f"{date_id}_samples_{t}.jsonl")
            if os.path.isfile(samples):
                out[t] = (res, samples, date_id)
    return out


def load_task(res: str, samples: str, task: str, metric: str) -> tuple[float, dict[Any, Any]]:
    """lmms-eval's reported score and ``{doc_id: per-question value of metric}``."""
    r = json.load(open(res))["results"][task]
    reported = r.get(f"{metric},none", r.get(metric))
    values = {}
    with open(samples) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if metric in rec:  # a question scored under another metric of the task (MME: cognition) is not in this one
                    values[rec["doc_id"]] = rec[metric]
    if not values:
        raise KeyError(f"{task}: no logged question has a value for {metric!r} in {samples}")
    return float(reported), values


def units(task: str, values: dict[Any, Any]) -> dict[Any, list[Any]]:
    """``{unit key: [doc_id, ...]}``: questions, or the groups the metric scores together."""
    fields = GROUP_FIELDS.get(task)
    groups: dict[Any, list[Any]] = {}
    for doc_id, v in values.items():
        key = tuple(v[f] for f in fields) if fields and isinstance(v, dict) else doc_id
        groups.setdefault(key, []).append(doc_id)
    return groups


def resample_values(task: str, values: dict[Any, Any], groups: dict[Any, list[Any]], draw: list[Any]) -> list[Any]:
    field = RELABEL_FIELD.get(task)
    out = []
    for j, key in enumerate(draw):
        for doc_id in groups[key]:
            v = values[doc_id]
            if field and isinstance(v, dict):
                v = {**v, field: f"{v[field]}#{j}"}
            out.append(v)
    return out


def score(agg: Aggregator, task: str, values: dict[Any, Any], groups: dict[Any, list[Any]], draw: list[Any]) -> float:
    if agg.is_mean and task not in GROUP_FIELDS:  # lmms-eval's "mean" of numbers: the same arithmetic, without copies
        vals = [float(values[k]) for key in draw for k in groups[key]]
        return sum(vals) / len(vals)
    return agg(resample_values(task, values, groups, draw))


def holm(p: dict[str, float]) -> dict[str, float]:
    order = sorted(p, key=p.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p[k]))
        out[k] = running
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, help="name=<lmms-eval output dir> (repeatable)")
    p.add_argument("--reference", default=None, help="model the others are compared with (paired)")
    p.add_argument("--blind", default=None, help="the blind run (grey images): visual retention")
    p.add_argument("--out", required=True)
    p.add_argument("--n_boot", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="ERROR")  # lmms-eval's aggregations log on every call
    from lmms_eval.tasks import TaskManager

    from onboard_vlm.eval.suites import CATEGORIES, EXTRA, HEADLINE, summarize, to_100

    models = dict(m.split("=", 1) for m in a.model)
    files = {name: find_task_files(d) for name, d in models.items()}
    tasks = [t for ts in {**CATEGORIES, **EXTRA}.values() for t in ts if any(t in f for f in files.values())]
    tm = TaskManager()
    os.makedirs(a.out, exist_ok=True)

    rows, invalid, heads = [], [], {name: {} for name in models}
    pvals: dict[str, dict[str, float]] = {name: {} for name in models}
    for t in tasks:
        metric = HEADLINE[t][0]
        agg = Aggregator(t, metric, tm.task_index[t]["yaml_path"])
        data = {}
        for name, f in files.items():
            if t not in f:
                continue
            reported, values = load_task(f[t][0], f[t][1], t, metric)
            groups = units(t, values)
            full = score(agg, t, values, groups, list(groups))
            exact = agg(resample_values(t, values, groups, list(groups)))  # lmms-eval's function itself, once
            ok = abs(exact - reported) <= 1e-6 and abs(full - exact) <= 1e-9
            if not ok:
                invalid.append(f"{t} [{name}]: lmms-eval reported {reported:.6f}, its aggregation over the logged questions gives {exact:.6f}")
            data[name] = (values, groups, exact, ok)
            if ok:
                heads[name][t] = to_100(t, exact)
        # bootstrap over units: the same draws for every model (paired), so the models must have logged the same units
        valid = {name: d for name, d in data.items() if d[3]}
        ref = a.reference if a.reference in valid else None
        base = ref or next(iter(valid), None)
        boot: dict[str, list[float]] = {}
        if base is not None:
            keys = sorted(valid[base][1])
            rng = random.Random(f"{a.seed}:{t}")
            draws = [[keys[rng.randrange(len(keys))] for _ in keys] for _ in range(a.n_boot)]
            for name, (values, groups, exact, ok) in valid.items():
                if sorted(groups) != keys:
                    invalid.append(f"{t} [{name}]: not the same questions as {base} ({len(groups)} vs {len(keys)} units): no CI / paired test")
                    continue
                boot[name] = [score(agg, t, values, groups, d) for d in draws]
        for name, (values, groups, exact, ok) in data.items():
            row = {"benchmark": t, "metric": metric, "aggregation": agg.name, "model": name, "questions": len(values),
                   "units": len(groups), "valid": ok}
            if name in boot:
                b = sorted(boot[name])
                row.update(score=to_100(t, exact), ci=[to_100(t, b[int(0.025 * len(b))]), to_100(t, b[int(0.975 * len(b)) - 1])])
                if ref and name != ref and ref in boot and data[ref][3]:
                    diffs = [x - y for x, y in zip(boot[name], boot[ref])]
                    d_obs = exact - data[ref][2]
                    mean_d = sum(diffs) / len(diffs)
                    pv = (1 + sum(abs(d - mean_d) >= abs(d_obs) for d in diffs)) / (len(diffs) + 1)
                    ds = sorted(diffs)
                    row.update(retention=exact / data[ref][2] if data[ref][2] else None,
                               diff=to_100(t, d_obs), diff_ci=[to_100(t, ds[int(0.025 * len(ds))]), to_100(t, ds[int(0.975 * len(ds)) - 1])], p=pv)
                    pvals[name][t] = pv
            rows.append(row)
        print(f"[lmms_stats] {t}: " + ", ".join(f"{r['model']} {r.get('score', float('nan')):.1f}" + ("" if r["valid"] else " INVALID")
                                               for r in rows if r["benchmark"] == t), flush=True)
    for name, pv in pvals.items():
        for t, ph in holm(pv).items():
            for r in rows:
                if r["benchmark"] == t and r["model"] == name:
                    r["p_holm"] = ph

    # categories / overall / retention / visual retention, from the validated headline scores
    summ = {name: summarize(h) for name, h in heads.items()}
    cats = [*CATEGORIES, *EXTRA, "overall"]
    lines = ["# General suite (lmms-eval scoring; 0-100)", "",
             f"Headline metrics computed by lmms-eval's own aggregation from its per-question logs and checked against its "
             f"reported scores; 95% bootstrap CIs over questions (MME: images, MMVP: pairs), {a.n_boot} resamples; paired "
             f"differences vs `{a.reference}` with Holm-corrected bootstrap p-values.", "",
             "| model | " + " | ".join(cats) + " | retention | visual retention |", "|---|" + "---|" * (len(cats) + 2)]
    t_ov = summ.get(a.reference, {}).get("overall") if a.reference else None
    b_ov = summ.get(a.blind, {}).get("overall") if a.blind else None
    for name, s in summ.items():
        ov = s.get("overall")
        ret = f"{ov / t_ov:.3f}" if ov is not None and t_ov else "-"
        vis = f"{(ov - b_ov) / (t_ov - b_ov):.3f}" if ov is not None and t_ov is not None and b_ov is not None and t_ov != b_ov else "-"
        lines.append(f"| {name} | " + " | ".join(f"{s[c]:.1f}" if c in s else "-" for c in cats) + f" | {ret} | {vis} |")
    missing = {name: [t for ts in CATEGORIES.values() for t in ts if t not in heads[name] and t in HEADLINE and not t.startswith(("mmbench", "mathvista"))]
               for name in models}
    lines += ["", "A category or the overall is shown only when all its benchmarks are present. Missing: "
              + "; ".join(f"{n}: {', '.join(m) if m else 'none'}" for n, m in missing.items()), "",
              "## Benchmarks", "", "| benchmark | metric (lmms-eval aggregation) | model | questions | score [95% CI] | retention | diff vs ref [95% CI] | p (Holm) |",
              "|---|---|---|---:|---|---:|---|---:|"]
    for r in rows:
        sc = f"{r['score']:.1f} [{r['ci'][0]:.1f}, {r['ci'][1]:.1f}]" if "score" in r else ("INVALID" if not r["valid"] else "-")
        ret = f"{r['retention']:.3f}" if r.get("retention") is not None else "-"
        dif = f"{r['diff']:+.1f} [{r['diff_ci'][0]:+.1f}, {r['diff_ci'][1]:+.1f}]" if "diff" in r else "-"
        ph = f"{r['p_holm']:.3g}" if "p_holm" in r else "-"
        lines.append(f"| {r['benchmark']} | {r['metric']} ({r['aggregation'].rsplit('.', 1)[-1]}) | {r['model']} | {r['questions']:,} | {sc} | {ret} | {dif} | {ph} |")
    if invalid:
        lines += ["", "## INVALID (not reported above)", "", *[f"* {x}" for x in invalid]]
    with open(os.path.join(a.out, "suite.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "suite.json"), "w") as f:
        json.dump({"rows": rows, "categories": summ, "invalid": invalid, "n_boot": a.n_boot}, f, indent=1)
    print("\n".join(lines))
    if invalid:
        sys.exit(f"[lmms_stats] {len(invalid)} benchmark(s) INVALID: see {a.out}/suite.md")


if __name__ == "__main__":
    main()
