"""One table of what has been evaluated so far, per run and export, next to the teacher.

    python scripts/eval_status.py $ONBOARD_VLM_OUT/trajectories/lit_e2b_it_*_s0 --teacher_dir $ONBOARD_VLM_OUT/trajectories/_teacher_e2b
    python scripts/eval_status.py <run dirs> --steps all        # every export (default: the latest evaluated one)

Columns: images seen; E1 fidelity (token cosine in the LM-input space, mean over the held-out sets, per budget; the
lowest held-out set at 280); E3 through lmms-eval (TextVQA val, VizWiz-VQA val: lmms-eval's scores on the first n
questions, n in brackets: compare rows with the same n); WearVQA*: in-house "answer contained" proxy, no judge; the
general suite (lmms-eval) where it exists;
the general suite (lmms-eval, 0-100) where it exists. The teacher row is the reference (its E1 is 1 by definition).
A run whose identity student (16 x 768) falls visibly below the teacher row points at the pipeline, not at size.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# E3: lmms-eval tasks on their fixed first-N subset (trajectory_eval.py --e3_items); apps: in-house WearVQA (rule-based
# "answer contained" proxy; its official metric needs an LLM judge)
E3 = [("textvqa_val", "TextVQA"), ("vizwiz_vqa_val", "VizWiz")]
APPS = [("wearvqa", "proxy_contains", "WearVQA*")]


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def evals(d: str) -> dict:
    out: dict = {}
    p = os.path.join(d, "eval", "e1", "summary.json")
    if os.path.isfile(p):
        sets = json.load(open(p))["sets"]
        for b in sorted({e["budget"] for e in sets}):
            vals = [e["lm_cos"]["mean"] for e in sets if e["budget"] == b and e.get("group") == "ood" and isinstance(e.get("lm_cos"), dict)]
            out[f"e1/b{b}"] = _mean(vals)
        low = [(e["lm_cos"]["mean"], e["set"]) for e in sets if e["budget"] == 280 and isinstance(e.get("lm_cos"), dict)]
        if low:
            out["e1/min280"] = min(low)
    e3 = os.path.join(d, "eval", "e3")
    if os.path.isdir(e3):
        from onboard_vlm.eval.suites import headlines

        for t, v in headlines(e3).items():
            out[f"e3/{t}"] = v
            n = _n_questions(e3, t)
            if n:
                out[f"e3n/{t}"] = n
    for b, key, _ in APPS:
        p = os.path.join(d, "eval", "apps", b, "metrics.json")
        if os.path.isfile(p):
            v = json.load(open(p)).get(key)
            out[f"apps/{b}"] = 100 * v if isinstance(v, (int, float)) and v <= 1 else v
    lm = os.path.join(d, "eval", "lmms")
    if os.path.isdir(lm):
        from onboard_vlm.eval.suites import headlines, summarize

        heads = headlines(lm)
        if heads:
            s = summarize(heads)
            out["lmms"] = (len(heads), s.get("overall"))
    return out


def _n_questions(root: str, task: str) -> int | None:
    for path in sorted(glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True)):
        n = json.load(open(path)).get("n-samples", {}).get(task, {}).get("effective")
        if isinstance(n, int):
            return n
    return None


def fmt(v, w: int = 7, p: int = 4) -> str:
    return f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"


def row(label: str, imgs, ev: dict) -> str:
    low = ev.get("e1/min280")
    lm = ev.get("lmms")
    e3 = " ".join(fmt(ev.get(f"e3/{t}"), 9, 1) + f" {('(' + str(ev[f'e3n/{t}']) + ')') if f'e3n/{t}' in ev else '':<6}" for t, _ in E3)
    return (f"{label:<34} {imgs:>9} {fmt(ev.get('e1/b70'))} {fmt(ev.get('e1/b280'))} {fmt(ev.get('e1/b1120'))} "
            f"{(f'{low[0]:.4f} {low[1]}' if low else '-'):<26} {e3} " + " ".join(fmt(ev.get(f"apps/{b}"), 9, 1) for b, _, _ in APPS) + " "
            f"{(f'{lm[1]:.1f} ({lm[0]} tasks)' if lm and lm[1] is not None else (f'{lm[0]} tasks' if lm else '-')):>16}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--teacher_dir", default=None)
    p.add_argument("--steps", default="last", help="last (latest evaluated export) | all")
    a = p.parse_args()
    print(f"{'run / export':<34} {'images':>9} {'E1 b70':>7} {'E1 b280':>7} {'E1 1120':>7} {'E1 lowest set at 280':<26} "
          + " ".join(f"{c + ' (n)':>16}" for _, c in E3) + " " + " ".join(f"{c:>9}" for _, _, c in APPS) + f" {'suite overall':>16}")
    if a.teacher_dir:
        print(row("teacher (reference)", "", {**evals(a.teacher_dir), "e1/b70": 1.0, "e1/b280": 1.0, "e1/b1120": 1.0}))
    for rd in a.run_dirs:
        name = os.path.basename(os.path.normpath(rd)).replace("lit_e2b_it_full280_mse_mx0.0_", "").replace("_x1-none", "")
        steps = sorted(glob.glob(os.path.join(rd, "step_*")))
        rows = [(s, evals(s)) for s in steps]
        rows = [(s, ev) for s, ev in rows if ev]
        if not rows:
            print(f"{name:<34} (nothing evaluated yet; {len(steps)} exports)")
            continue
        if a.steps == "last":
            rows = rows[-1:]
        for s, ev in rows:
            meta = os.path.join(s, "trajectory.json")
            imgs = json.load(open(meta)).get("images_seen") if os.path.isfile(meta) else None
            label = f"{name} @{int(os.path.basename(s)[5:])}"
            print(row(label[:34], f"{imgs / 1e6:.2f}M" if isinstance(imgs, (int, float)) else "?", ev))


if __name__ == "__main__":
    main()
