"""Validation-split summary of training runs (login node, no GPU): the learning-rate choice of ``--study zo_lr``.

For every run whose name (without ``_s<seed>``) matches one of ``--runs``, reads the validation metrics logged during
training (``<root>/logs/<tag>/<run>/metrics.csv``: the corpus val split, never a benchmark) and prints, per metric, the
value before training (step 0), at the end of training (the weights of the final trajectory export, the one evaluated
on the benchmarks) and the best one. Runs that differ only in their learning rate form a variant (e.g. ``...-mezo``);
within each variant the learning rates are ranked by the end-of-training ``--metric`` (mean over seeds), and the best
is marked ``*``. A best value at an end of the learning-rate grid is flagged: the grid should then be extended.

Reading ``metrics.csv`` (Lightning's CSVLogger, appended to when a run resumes): per step, the last value logged during
training wins (a resumed run re-validates the steps after its checkpoint); the final validation of the best checkpoint
after training, logged at the last step again, is not a training-time value and is left out.

    python scripts/val_summary.py --runs '*-mezo' '*-mezonh'
    python scripts/val_summary.py --runs 'lit_e2b_it_full280_mse_mx0.0_lr*_L8_D384_x1-none' --metric val/total
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import glob
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onboard_vlm.utils.paths import project_env  # noqa: E402

SEED = re.compile(r"_(?P<tag>s\d+(?:_i\d+_d\d+)?)$")
LR = re.compile(r"_lr(?P<lr>[0-9.]+(?:e-?\d+)?)_")
HIGHER_IS_BETTER = ("cos", "cka", "acc", "top1")


def higher_is_better(metric: str) -> bool:
    return any(k in metric.rsplit("/", 1)[-1] for k in HIGHER_IS_BETTER)


def validation_curves(path: str, metrics: list[str]) -> tuple[dict[str, dict[int, float]], int]:
    """``{metric: {step: value}}`` of the training-time validations (rule above) and the last training step logged."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    last_step = max((int(r["step"]) for r in rows if r.get("step")), default=0)
    out = {}
    for m in metrics:
        pts = [(int(r["step"]), float(r[m])) for r in rows if r.get(m) not in (None, "") and r.get("step")]
        if len(pts) > 1 and any(s == pts[-1][0] for s, _ in pts[:-1]):
            pts = pts[:-1]  # the final validation of the best checkpoint, at the last step again
        out[m] = dict(pts)  # the last value per step
    return out, last_step


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run-name patterns without _s<seed> (fnmatch), e.g. '*-mezo'")
    p.add_argument("--root", default=None, help="output root (default: $ONBOARD_VLM_OUT of scripts/paths.sh)")
    p.add_argument("--tag", default="onboard_vlm", help="logger name (config tag)")
    p.add_argument("--metric", default="val/fid_lm_cos", help="ranks the learning rates (the selection metric of every run)")
    p.add_argument("--also", default="val/total", help="further metrics to print, comma-separated")
    p.add_argument("--json", default=None, help="also write the summary here")
    a = p.parse_args()
    out = a.root or project_env()["ONBOARD_VLM_OUT"]
    metrics = [a.metric] + [m for m in a.also.split(",") if m and m != a.metric]
    hib = higher_is_better(a.metric)

    rows = []
    for d in sorted(glob.glob(os.path.join(out, "logs", a.tag, "*"))):
        run = os.path.basename(d)
        m = SEED.search(run)
        cfg = run[: m.start()] if m else run
        if not m or not any(fnmatch.fnmatch(cfg, pat) for pat in a.runs):
            continue
        mc = os.path.join(d, "metrics.csv")
        if not os.path.isfile(mc):
            continue
        curves, last_step = validation_curves(mc, metrics)
        lr = LR.search(cfg)
        r = {"run": run, "variant": LR.sub("_lr*_", cfg, count=1), "lr": float(lr.group("lr")) if lr else None, "lr_text": lr.group("lr") if lr else "?",
             "last_train_step": last_step, "trained": os.path.isfile(os.path.join(out, "students", run, "student.safetensors"))}
        for k in metrics:
            c = curves[k]
            if not c:
                r[k] = None
                continue
            steps = sorted(c)
            vals = [c[s] for s in steps]
            finite = [(s, v) for s, v in zip(steps, vals) if math.isfinite(v)]
            best = (max if higher_is_better(k) else min)(finite, key=lambda t: t[1]) if finite else (None, float("nan"))
            r[k] = {"step0": c.get(0), "final": vals[-1], "final_step": steps[-1], "best": best[1], "best_step": best[0],
                    "finite": len(finite) == len(vals), "points": len(vals)}
        rows.append(r)
    if not rows:
        sys.exit(f"no metrics.csv under {out}/logs/{a.tag} for runs matching {a.runs}")

    def fmt(v):
        return "-" if v is None else f"{v:.5g}"

    summary = {}
    for var in sorted({r["variant"] for r in rows}):
        rs = sorted((r for r in rows if r["variant"] == var), key=lambda r: (r["lr"] is None, r["lr"] or 0, r["run"]))
        by_lr: dict[str, list[float]] = {}
        for r in rs:
            v = r[a.metric]["final"] if r.get(a.metric) else None
            by_lr.setdefault(r["lr_text"], []).append(v if v is not None and math.isfinite(v) else (-math.inf if hib else math.inf))
        mean = {k: sum(v) / len(v) for k, v in by_lr.items()}
        lrs = sorted(by_lr, key=lambda t: float(t) if t != "?" else math.inf)
        best = (max if hib else min)(lrs, key=lambda t: mean[t])
        edge = len(lrs) > 1 and best in (lrs[0], lrs[-1])
        print(f"\n{var}   ({a.metric}: {'higher' if hib else 'lower'} is better; end of training = the evaluated export)")
        print(f"  {'run':<70s} {'steps':>7s}  " + "  ".join(f"{k + ' step0 / end / best@step':>44s}" for k in metrics))
        for r in rs:
            cells = []
            for k in metrics:
                c = r.get(k)
                cells.append("-" if not c else f"{fmt(c['step0'])} / {fmt(c['final'])} / {fmt(c['best'])}@{c['best_step']}"
                             + ("" if c["finite"] else " NON-FINITE"))
            mark = "*" if r["lr_text"] == best else " "
            print(f"{mark} {r['run']:<70s} {r['last_train_step']:>7d}  " + "  ".join(f"{c:>44s}" for c in cells)
                  + ("" if r["trained"] else "   (not finished)"))
        print(f"  best learning rate: {best}" + (f" (mean over {len(by_lr[best])} seeds)" if len(by_lr[best]) > 1 else "")
              + ("   AT THE EDGE OF THE GRID: extend it before choosing" if edge else ""))
        summary[var] = {"best_lr": best, "at_grid_edge": edge, "runs": rs}
    zo: dict[str, list[str]] = {}
    for k, v in summary.items():
        if k.endswith(("-mezo", "-mezonh")):
            zo.setdefault(k.rsplit("-", 1)[-1], []).append(v["best_lr"])
    zo = {k: v[0] for k, v in zo.items() if len(v) == 1}  # one size per variant: a single learning rate to pass on
    if "mezo" in zo:
        print(f"\nMeZO learning rates for --study zo: --zo-lr {zo['mezo']}" + (f" --zo-lr-nh {zo['mezonh']}" if "mezonh" in zo else ""))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
