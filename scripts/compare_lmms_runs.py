"""Do two lmms-eval runs give the same answers? Per task: questions in both, identical answers, and the two reported
scores. For the harness check: our wrapper without a student (``--model onboard_gemma4``) against lmms-eval's own Gemma 4
model (``--model gemma4``) must answer every question identically.

    python scripts/compare_lmms_runs.py <lmms-eval output dir A> <lmms-eval output dir B>

Exits non-zero if any shared task has a different answer or a different score.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def runs(root: str) -> dict[str, tuple[dict, dict]]:
    """``{task: (results entry, {doc_id: answer})}`` for the latest run of each task under ``root``."""
    out: dict[str, tuple[dict, dict]] = {}
    for res in sorted(glob.glob(os.path.join(root, "**", "*_results.json"), recursive=True), key=os.path.getmtime):
        date_id = os.path.basename(res)[: -len("_results.json")]
        for task, entry in json.load(open(res)).get("results", {}).items():
            path = os.path.join(os.path.dirname(res), f"{date_id}_samples_{task}.jsonl")
            if os.path.isfile(path):
                answers = {}
                for line in open(path):
                    if line.strip():
                        r = json.loads(line)
                        answers[r["doc_id"]] = r.get("filtered_resps")
                out[task] = (entry, answers)
    return out


def compare(ra: dict, rb: dict) -> list[tuple[str, bool, str]]:
    """``(task, identical, description)`` for every task of both ``runs()`` results."""
    out = []
    for t in sorted(set(ra) & set(rb)):
        (ea, qa), (eb, qb) = ra[t], rb[t]
        common = sorted(set(qa) & set(qb), key=str)
        same = sum(qa[d] == qb[d] for d in common)
        keys = sorted(k for k in ea if k.endswith(",none") and isinstance(ea[k], (int, float)) and isinstance(eb.get(k), (int, float)))
        diff = [f"{k.split(',')[0]} {ea[k]:.4f} vs {eb[k]:.4f}" for k in keys if abs(ea[k] - eb[k]) > 1e-9]
        ok = same == len(common) and not diff and len(common) == len(qa) == len(qb)
        out.append((t, ok, f"{same}/{len(common)} identical answers ({len(qa)} vs {len(qb)} questions)"
                    + (f"; scores differ: {', '.join(diff)}" if diff else "; same scores")))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    a = p.parse_args()
    rows = compare(runs(a.a), runs(a.b))
    if not rows:
        sys.exit("no task with per-question logs in both directories")
    for t, ok, msg in rows:
        print(f"{'OK  ' if ok else 'DIFF'} {t}: {msg}")
    sys.exit(0 if all(ok for _, ok, _ in rows) else 1)


if __name__ == "__main__":
    main()
