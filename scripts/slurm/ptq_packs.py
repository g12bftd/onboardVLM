"""PTQ node jobs for scripts/slurm/submit_shrink_study.sh: every GPTQ / Qronos export in a GPU process of its own, a
source run's RTN exports in one and its MSE exports in another, packed longest first, ``--per-node`` processes (one per
GPU) per node job, and each job's time limit sized to its longest process.

Why: an export takes from minutes (RTN) to hours (Qronos on 16 layers, quantized activations), and a node job lasts as
long as its longest process. One process per source run (all its exports in turn on one GPU) made a 16-layer source a
~20-hour job with the node's other GPUs idle once their shorter sources finished, which needs 12-hour (or longer) jobs
that wait days in a busy queue. Spreading the exports over the GPUs gives jobs of a few hours that fit the scheduler's
gaps, and uses fewer node-hours. Each export is computed as before (scripts/ptq.py, one export at a time from the
source's files): only where it runs changes.

Cost model (seconds of one export, ``info["seconds"]`` of ptq.json: quantization, export check and val fidelity),
measured on GH200 GPUs with brevitas 0.13.4 in exact fp32:

    method (weights)      quantized activations   seconds / L^2   measured on (L x width: seconds)
    gptq                  no                        8.4           12x384 w2: 1171;  16x512 w4: 2156
    gptq                  yes (a8)                 17.5           16x384 w4a8: 4486
    qronos                no                       22.1           4x384 w4: 351, w2: 352;  8x384 w8: 1413
    qronos                yes (a8)                 56.8           12x512 w8a8: 8179

GPTQ and Qronos (Brevitas' gptq_mode / gpfq_mode) optimise the 4 L + 1 layer groups in turn, each after a pass of the
calibration images through the model up to that group (Brevitas stops the forward there), so the time grows as L^2;
the width hardly matters (12x384 and 16x512 GPTQ: 8.1 and 8.4 s / L^2): the passes are bound by per-operation overhead,
not by arithmetic. RTN / MSE exports make a fixed number of passes: ~ L (45 s per layer, an upper bound from the 1-hour
attempts that made 9 RTN or 6 MSE exports of a 12-layer student). A process also loads the calibration and val images
and the teacher's val tokens once (STARTUP_SECONDS).

A job's time limit: 1.5 x (start-up + its longest process), rounded up to 15 minutes, at least 30 minutes, at most 24
hours; the launcher gives attempt k of a job k times that (capped at 24 hours), so an export the model underestimated
does not time out again on every retry.

stdin: one line per PTQ run to make, ``<ptq run>|<source run>|<format>:<method>|<group>``, where ``<group>`` is the
job ids the source run waits for ("" when trained): runs of different groups never share a node job.
stdout: one line per GPU process, tab-separated: ``<job index> <time limit HH:MM:SS> <estimated seconds> <its longest
export's estimated seconds> <process name> <source run> <plan: format:method,...> <ptq runs, comma-separated> <group>``;
jobs are numbered from 0. Each export is written atomically: a process that runs out of time loses only the export in
progress, and the next attempt continues with it; one export longer than the limit never finishes (the launcher warns).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict

SECONDS_PER_L2 = {("gptq", False): 8.4, ("gptq", True): 17.5, ("qronos", False): 22.1, ("qronos", True): 56.8}
CHEAP_SECONDS_PER_LAYER = 45.0  # rtn, mse: per export
STARTUP_SECONDS = 300.0
MARGIN = 1.5
MIN_LIMIT, MAX_LIMIT, ROUND = 30 * 60, 24 * 3600, 15 * 60
LAYERS = re.compile(r"_L(\d+)_D\d+_")


def layers_of(source_run: str) -> int:
    """The student's depth from its run name (``..._L<layers>_D<width>_...``); 16 (Gemma 4's depth) if not given."""
    m = LAYERS.search(source_run)
    return int(m.group(1)) if m else 16


def export_seconds(layers: int, fmt: str, method: str) -> float:
    """Estimated seconds of one export (see the module docstring)."""
    weights = method.split("-")[0]
    if weights in ("gptq", "qronos"):
        return SECONDS_PER_L2[(weights, fmt.endswith("a8"))] * layers**2
    if weights in ("rtn", "mse"):
        return CHEAP_SECONDS_PER_LAYER * layers
    raise ValueError(f"unknown weight method in {method!r}")


def time_limit(seconds: float) -> int:
    """A node job's time limit (seconds) for a longest process of ``seconds`` (estimated, without start-up)."""
    t = math.ceil(MARGIN * (STARTUP_SECONDS + seconds) / ROUND) * ROUND
    return int(min(max(t, MIN_LIMIT), MAX_LIMIT))


def hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def processes(rows: list[tuple[str, str, str, str]]) -> list[dict]:
    """GPU processes from ``(ptq run, source run, "format:method", group)`` rows: one per GPTQ / Qronos export, one per
    (source run, rtn | mse) for the cheap ones, in input order within each."""
    procs: list[dict] = []
    cheap: dict[tuple[str, str, str], dict] = {}
    for run, src, fm, group in rows:
        fmt, method = fm.split(":", 1)
        weights = method.split("-")[0]
        sec = export_seconds(layers_of(src), fmt, method)
        if weights in ("gptq", "qronos"):
            procs.append({"name": f"ptq-{run}", "source": src, "plan": [fm], "runs": [run], "seconds": sec, "longest": sec, "group": group})
            continue
        key = (src, weights, group)
        if key not in cheap:
            cheap[key] = {"name": f"ptq-{src}-{weights}", "source": src, "plan": [], "runs": [], "seconds": 0.0, "longest": 0.0, "group": group}
            procs.append(cheap[key])
        p = cheap[key]
        p["plan"].append(fm)
        p["runs"].append(run)
        p["seconds"] += sec
        p["longest"] = max(p["longest"], sec)
    return procs


def packs(procs: list[dict], per_node: int) -> list[list[dict]]:
    """Node jobs of at most ``per_node`` processes: within each group (first-seen order), longest first, consecutive
    ones together (similar lengths share a job, so few GPUs wait idle for a long one)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in procs:
        groups[p["group"]].append(p)
    out = []
    for g in groups.values():
        g = sorted(g, key=lambda p: -p["seconds"])  # stable: equal estimates keep their input order
        out += [g[i:i + per_node] for i in range(0, len(g), per_node)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-node", type=int, default=4, help="GPU processes per node job (one per GPU)")
    a = ap.parse_args()
    rows = []
    for ln in sys.stdin.read().splitlines():
        if ln.strip():
            run, src, fm, group = (ln.split("|") + [""])[:4]
            rows.append((run, src, fm, group))
    for k, pack in enumerate(packs(processes(rows), a.per_node)):
        limit = hms(time_limit(max(p["seconds"] for p in pack)))
        for p in pack:
            print("\t".join([str(k), limit, f"{p['seconds']:.0f}", f"{p['longest']:.0f}", p["name"], p["source"], ",".join(p["plan"]),
                             ",".join(p["runs"]), p["group"]]))


if __name__ == "__main__":
    main()
