"""Score stored run_eval.py predictions again (after a scoring fix), without generating: CPU only, seconds.

    python scripts/rescore_e3.py $T/eval/e3 $I/step_*/eval/e3            # every benchmark under these e3/ folders
    python scripts/rescore_e3.py $I/step_00029900/eval/e3/cvbench          # one benchmark

For each ``<benchmark>/predictions.jsonl`` it rewrites ``metrics.json`` and ``scored.jsonl`` and prints the headline
score before -> after, the multiple-choice answers it could not read, and a few of them (raw model output), so a
truncated or unexpected answer format shows up.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

HEADLINE = {"textvqa": "vqa_accuracy", "cvbench": "cv_bench_overall", "vizwiz_vqa": "vqa_accuracy", "wearvqa": "proxy_contains",
            "egoschema_subset": "accuracy", "egoschema_full": "accuracy"}


def bench_dirs(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isfile(os.path.join(p, "predictions.jsonl")):
            out.append(p)
        else:
            out += sorted(os.path.dirname(f) for f in glob.glob(os.path.join(p, "*", "predictions.jsonl")))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="eval/e3 folders or single benchmark folders")
    p.add_argument("--examples", type=int, default=4, help="unreadable multiple-choice answers to show per benchmark")
    a = p.parse_args()
    from onboard_vlm.eval.runner import rescore

    dirs = bench_dirs(a.paths)
    if not dirs:
        sys.exit("no <benchmark>/predictions.jsonl under the given paths")
    for d in dirs:
        old_p = os.path.join(d, "metrics.json")
        old = json.load(open(old_p)) if os.path.isfile(old_p) else {}
        bench = old.get("benchmark") or os.path.basename(d)
        new = rescore(d, bench)
        key = HEADLINE.get(bench)
        fmt = lambda m: f"{100 * m[key]:.1f}" if key and isinstance(m.get(key), (int, float)) else "-"  # noqa: E731
        line = f"{d}: {bench} {key} {fmt(old)} -> {fmt(new)}"
        if "num_unparsed" in new:
            line += f" | unreadable answers {old.get('num_unparsed', '?')} -> {new['num_unparsed']} of {new.get('num_predictions')}"
        print(line)
        if new.get("num_unparsed"):
            shown = 0
            for r in map(json.loads, open(os.path.join(d, "scored.jsonl"))):
                if r.get("pred_index", 0) < 0 and shown < a.examples:
                    print(f"    unreadable: {r.get('raw_prediction')!r}  (options {r.get('choices')})")
                    shown += 1


if __name__ == "__main__":
    main()
