"""What did an lmms-eval run actually evaluate? Per benchmark: questions evaluated / benchmark size, headline score
(0-100), the blind score next to it, and the errors in the job logs.

    python scripts/lmms_summary.py $ONBOARD_VLM_OUT/trajectories/_teacher_e2b
    python scripts/lmms_summary.py <export dir or any directory holding lmms-eval output>

Looks under ``<dir>/eval/lmms`` and ``<dir>/eval/lmms_blind`` (trajectory_eval.py), else under ``<dir>`` itself.
A benchmark is flagged when fewer questions were evaluated than it has (a --limit, or a partial run), when it has no
result at all, or when its job log holds a traceback. Exits non-zero if anything is flagged.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def results(root: str) -> dict[str, dict]:
    """``{task: {"score", "n", "n_total", "file"}}`` from every ``*_results.json`` under ``root`` (later files win)."""
    from onboard_vlm.eval.suites import HEADLINE, to_100

    out: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True)):
        with open(path) as f:
            r = json.load(f)
        ns = r.get("n-samples", {})
        for task, metrics in r.get("results", {}).items():
            key = HEADLINE.get(task, (None,))[0]
            val = metrics.get(f"{key},none", metrics.get(key)) if key else None
            n = ns.get(task, {})
            samples = glob.glob(os.path.join(os.path.dirname(path), f"*samples_{task}*.jsonl"))
            lines = sum(1 for p in samples for _ in open(p)) if samples else None
            out[task] = {"score": to_100(task, val) if isinstance(val, (int, float)) else None,
                         "n": n.get("effective", lines), "n_total": n.get("original"), "file": path}
    return out


def log_errors(eval_dir: str) -> dict[str, str]:
    """``{log name: last error line}`` for job logs (eval/*.log) that contain a traceback or an error."""
    bad = {}
    for log in sorted(glob.glob(os.path.join(eval_dir, "lmms*.log"))):
        text = open(log, errors="replace").read().splitlines()
        hits = [ln for ln in text if "Traceback" in ln or ln.startswith(("ERROR", "Error")) or " ERROR " in ln]
        if hits:
            last = next((ln for ln in reversed(text) if ln.strip() and not ln.startswith(" ")), hits[-1])
            bad[os.path.basename(log)] = last.strip()[:200]
    return bad


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir")
    a = p.parse_args()
    from onboard_vlm.eval.suites import CATEGORIES, EXTRA, JUDGED, summarize

    ev = os.path.join(a.dir, "eval")
    seen = os.path.join(ev, "lmms") if os.path.isdir(os.path.join(ev, "lmms")) else a.dir
    blind_dir = os.path.join(ev, "lmms_blind")
    res, blind = results(seen), (results(blind_dir) if os.path.isdir(blind_dir) else {})
    flags = []
    print(f"[lmms_summary] {seen}" + (f"  (blind: {blind_dir})" if blind else ""))
    print(f"  {'category':<34} {'benchmark':<16} {'evaluated':>16} {'score':>7} {'blind':>7}")
    for cat, tasks in {**CATEGORIES, **EXTRA}.items():
        for t in tasks:
            if t in JUDGED and t not in res:
                continue  # GPT-judged, left out by default
            r, b = res.get(t), blind.get(t)
            if r is None:
                flags.append(f"{t}: no result")
                print(f"  {cat:<34} {t:<16} {'MISSING':>16}")
                continue
            n, tot = r["n"], r["n_total"]
            ev_s = f"{n:,}/{tot:,}" if isinstance(n, int) and isinstance(tot, int) else str(n)
            if isinstance(n, int) and isinstance(tot, int) and n < tot:
                flags.append(f"{t}: only {n:,} of {tot:,} questions evaluated")
            sc = f"{r['score']:.1f}" if r["score"] is not None else "-"
            bs = f"{b['score']:.1f}" if b and b["score"] is not None else "-"
            print(f"  {cat:<34} {t:<16} {ev_s:>16} {sc:>7} {bs:>7}")
    s = summarize({t: r["score"] for t, r in res.items() if r["score"] is not None})
    sb = summarize({t: r["score"] for t, r in blind.items() if r["score"] is not None}) if blind else {}
    for c in [*CATEGORIES, *EXTRA, "overall"]:
        if c in s:
            print(f"  {'= ' + c:<51} {s[c]:>7.1f} {sb.get(c, float('nan')):>7.1f}")
    for name, err in {**log_errors(ev)}.items():
        flags.append(f"{name}: {err}")
    print("\n" + ("\n".join(f"FLAG: {x}" for x in flags) if flags else "every benchmark evaluated in full, no errors in the logs"))
    sys.exit(1 if flags else 0)


if __name__ == "__main__":
    main()
