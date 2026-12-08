"""Post-training quantization (PTQ) of trained students to Google's W8A8 format: eval-only baselines for QAT.

For every run given (a trained floating-point ``gemma4_shrink`` run), the exports of ``--steps`` of its trajectory
(default: the last) and its final export are quantized exactly like a QAT student (``onboard_vlm/quant.py``: int8 weights per output channel at
max |w| / 127, static int8 activations at the student's clip bounds / 127) and written as the run ``<run>-w8a8ptq``:

    <root>/trajectories/<run>-w8a8ptq/step_<n>/   student.safetensors (+ config with quant: w8a8, stats, int8 weights),
                                                  trajectory.json (copied) and ptq.json (source and its sha256)
    <root>/students/<run>-w8a8ptq/                PTQ of <root>/students/<run> (marks the PTQ run as done)

so ``scripts/trajectory_eval.py`` evaluates it like any run. Run names end in ``_s<seed>``; the suffix goes before it
(``..._x1-none_s0`` -> ``..._x1-none-w8a8ptq_s0``). Finished outputs are skipped; a run that is not trained yet is an
error (exit 1) unless ``--skip_untrained``.

    python scripts/ptq_export.py --runs lit_e2b_it_full280_mse_mx0.0_lr0.001_L8_D384_x1-none_s0      # $ONBOARD_VLM_OUT
    python scripts/ptq_export.py --runs '<glob>' --steps first,last
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SUFFIX = "-w8a8ptq"


def ptq_name(run: str) -> str:
    m = re.fullmatch(r"(.+)(_s\d+)", run)
    if not m:
        raise ValueError(f"run name {run!r} does not end in _s<seed>")
    return m.group(1) + SUFFIX + m.group(2)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def quantize_export(src: str, dst: str) -> None:
    """``src`` (a floating-point export) -> ``dst`` (its W8A8 PTQ), written to ``dst.tmp`` and renamed."""
    from onboard_vlm.quant import quantize_linears
    from onboard_vlm.students.io import load_student, save_student

    student, cfg = load_student(src)
    if cfg.get("quant", "none") != "none":
        raise ValueError(f"{src} is already quantized ({cfg['quant']})")
    if cfg.get("name") != "gemma4_shrink":
        raise ValueError(f"{src}: PTQ is defined for gemma4_shrink students (Gemma 4's clipped linears), not {cfg.get('name')}")
    quantize_linears(student.encoder, weight_scale="minmax", require_ranges=True)
    tmp = dst.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    cfg = {k: v for k, v in cfg.items() if k != "load_teacher_weights"}  # set by load_student; not part of the run's config
    save_student(tmp, student.eval(), {**cfg, "quant": "w8a8"})
    if os.path.isfile(os.path.join(src, "trajectory.json")):
        shutil.copy(os.path.join(src, "trajectory.json"), os.path.join(tmp, "trajectory.json"))
    with open(os.path.join(tmp, "ptq.json"), "w") as f:
        json.dump({"source": os.path.abspath(src), "source_sha256": sha256(os.path.join(src, "student.safetensors")),
                   "method": "W8A8 PTQ: int8 weights per output channel (max|w|/127), static int8 activations (clip bounds/127)"}, f, indent=1)
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run names (or globs) under <root>/trajectories")
    p.add_argument("--steps", default="last", help="trajectory exports to quantize: first, last (comma-separated), all")
    p.add_argument("--root", default=None, help="output root (default: $ONBOARD_VLM_OUT of scripts/paths.sh)")
    p.add_argument("--skip_untrained", action="store_true", help="skip runs whose training has not finished (default: error)")
    a = p.parse_args()
    from onboard_vlm.utils.paths import project_env

    out = a.root or project_env()["ONBOARD_VLM_OUT"]
    if not os.path.isdir(out):
        p.error(f"no output root {out} (--root)")
    names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(out, "trajectories", "*")))
    runs = []
    for pat in a.runs:
        hit = [n for n in names if fnmatch.fnmatchcase(n, os.path.basename(pat.rstrip("/"))) and not n.startswith("_") and SUFFIX not in n]
        if not hit:
            sys.exit(f"[ptq] no run under {out}/trajectories matches {pat!r}")
        runs += [h for h in hit if h not in runs]
    bad = []
    for run in runs:
        target = ptq_name(run)
        final_src, final_dst = os.path.join(out, "students", run), os.path.join(out, "students", target)
        if not os.path.isfile(os.path.join(final_src, "student.safetensors")):
            print(f"[ptq] {run}: not trained yet (no {final_src}/student.safetensors)", flush=True)
            if not a.skip_untrained:
                bad.append(run)
            continue
        steps = sorted(glob.glob(os.path.join(out, "trajectories", run, "step_*")))
        if a.steps == "all":
            want = steps
        else:
            want = sorted({steps[0] if w == "first" else steps[-1] for w in a.steps.split(",") if steps and w in ("first", "last")})
        done = 0
        for src in want + [final_src]:
            dst = final_dst if src == final_src else os.path.join(out, "trajectories", target, os.path.basename(src))
            if os.path.isfile(os.path.join(dst, "student.safetensors")):
                done += 1
                continue
            # the final export last: students/<target> marks the PTQ run as complete
            quantize_export(src, dst)
            print(f"[ptq] {run}: {os.path.relpath(src, out)} -> {os.path.relpath(dst, out)}", flush=True)
        print(f"[ptq] {target}: {len(want)} trajectory export(s) + final ({done} already done)", flush=True)
    if bad:
        sys.exit(f"[ptq] {len(bad)} run(s) not trained yet: {bad}")


if __name__ == "__main__":
    main()
