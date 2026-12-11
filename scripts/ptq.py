"""Post-training quantization (PTQ) of trained students with Brevitas, exported in Google's format (docs/quantization.md).

For every run given (a trained floating-point ``gemma4_shrink`` run), every ``--formats`` x ``--methods``, its end-of-training
export (the last trajectory export: the model every benchmark evaluation of the run uses), and the other trajectory
exports of ``--steps`` (first, all), are quantized (``onboard_vlm/quant/ptq.py``) and written as the run
``<run>-<format>ptq-<method>``. The run's best-val checkpoint (``students/<run>``) is not quantized: it only shows that the
training finished.

    <root>/trajectories/<ptq run>/step_<n>/   student.safetensors (Google's layout: packed integer weights, fp32 scales,
                                              bf16 rest), student_config.json (quant: <format>), student_stats.json,
                                              trajectory.json (copied), ptq.json (source + sha256, method, calibration
                                              manifest, Brevitas' report, export check, val fidelity, versions)
    <root>/students/<ptq run>/                the quantized end of training: a copy of the last one above (ptq.json:
                                              same_weights_as), written last; it marks the PTQ run as done

so ``scripts/trajectory_eval.py`` evaluates it like any run (Google's executor, exact fp32). Run names end in
``_s<seed>``; the suffix goes before it: ``..._x1-none_s0`` -> ``..._x1-none-w4a8ptq-gptq-pct_s0`` (``-c<n>`` /
``-cs<seed>`` follow when the calibration set is not the default one).

* calibration: ``--calib_images`` (512) images of the corpus *training* split, per training-mixture component in
  proportion to its weight, seeded (``--calib_seed``), at ``--calib_budgets`` (280): the same images for every student.
  The split definition is the runs' own (``corpus_split`` of their saved configurations, which must agree), and their
  mixture must be ``--data_config``'s (checked: exit 1 otherwise). Runs trained with ``allow_missing_sources=true``
  (all or none of one call) trained without the components not on disk: calibration leaves the same ones out
  (renormalised; recorded in ptq.json), on the corpus they read only (the corpus manifest's digest in their
  ``students/<run>/provenance.json``: exit 1 otherwise);
* export check: every export is reloaded as evaluation loads it (Google's executor) and compared with the Brevitas
  model it was written from, on 32 calibration images (exit 1 if they differ);
* val fidelity: ``--val_images`` (256; 0 = off) images of the corpus *val* split, drawn the same way: E1's fidelity
  metrics (``fid_lm_cos``, ...) against the source run's teacher (its saved Hydra config), of the floating-point source
  in bf16 and of the quantized export: the held-out numbers to choose a PTQ method on (scripts/check_study.py --study ptq).

Methods: ``<weights>-<activations>`` (a8 formats) with weights rtn | mse | gptq | qronos and activations clip | pct |
mse | max; weight-only formats (w8, w4, w2) take the weight part of each (``gptq-pct`` -> ``gptq``). Finished outputs
are skipped (each is written atomically: an interrupted job loses at most the export in progress); a run that is not
trained yet is an error (exit 1) unless ``--skip_untrained``. An export whose weights are byte-identical (sha256) to one
already quantized with the same format and method is that quantized model: copied, not recomputed (``ptq.json``:
``same_weights_as``). A ``students/<ptq run>`` that is not the copy of the quantized end of training as it is now is
made again.

    python scripts/ptq.py --runs 'lit_e2b_it_full280_mse_mx0.0_lr0.001_L8_D384_x1-none_s*' --formats w8a8,w4a8 \\
        --methods rtn-clip,gptq-pct
    python scripts/ptq.py --runs <run> --formats w4,w2 --methods rtn,gptq          # weight-only
    python scripts/ptq.py --runs <run> --plan w8a8:rtn-clip,w4a8:gptq-pct          # given pairs
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PTQ_TAG = re.compile(r"-w[248](?:a8)?ptq-")
VERIFY_IMAGES = 32
TEACHER_ARGS = ("model_id", "revision", "dtype", "attn_implementation", "key", "quant", "quant_path", "tiny", "config")


def ptq_name(run: str, fmt: str, method: str, calib_images: int, calib_seed: int) -> str:
    from onboard_vlm.quant.ptq import DEFAULT_CALIB_IMAGES

    m = re.fullmatch(r"(.+)(_s\d+)", run)
    if not m:
        raise ValueError(f"run name {run!r} does not end in _s<seed>")
    tag = f"-{fmt}ptq-{method}" + (f"-c{calib_images}" if calib_images != DEFAULT_CALIB_IMAGES else "") + (f"-cs{calib_seed}" if calib_seed else "")
    return m.group(1) + tag + m.group(2)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def run_config_path(out: str, run: str) -> str:
    return os.path.join(out, "hydra", "distill", run, ".hydra", "config.yaml")


def teacher_config(out: str, run: str) -> dict[str, Any]:
    """The teacher of a run, from its saved Hydra configuration (``<root>/hydra/distill/<run>/.hydra/config.yaml``)."""
    from omegaconf import OmegaConf

    f = run_config_path(out, run)
    if not os.path.isfile(f):
        raise FileNotFoundError(f"{f}: the val fidelity needs the source run's teacher (its saved configuration); --val_images 0 skips it")
    t = OmegaConf.to_container(OmegaConf.load(f).teacher, resolve=True)
    return {k: t[k] for k in TEACHER_ARGS if t.get(k) is not None}


def run_data(out: str, run: str) -> dict[str, Any] | None:
    """The training data of a run (its saved configuration): mixture weights, objects source, dropped groups and split
    definition, as :func:`onboard_vlm.quant.ptq.data_definition` gives them; ``None`` without a saved configuration."""
    from omegaconf import OmegaConf

    f = run_config_path(out, run)
    if not os.path.isfile(f):
        return None
    cfg = OmegaConf.load(f)
    dm = cfg.get("data_module")
    if dm is None or dm.get("mixture") is None:
        raise ValueError(f"{run}: not trained on the general-vision corpus mixture ({f} has no data_module.mixture): PTQ "
                         "calibrates on the training mixture's images")
    drop = dm.get("drop_groups")
    missing = dm.get("allow_missing_sources", cfg.get("allow_missing_sources", False))
    return {"mixture": {k: float(v) for k, v in OmegaConf.to_container(dm.mixture, resolve=True).items()},
            "objects_source": cfg.get("objects_source", "imagenet1k"),
            "drop_groups": list(OmegaConf.to_container(drop, resolve=True)) if drop is not None else [],
            "corpus_split": OmegaConf.to_container(cfg.corpus_split, resolve=True),
            "allow_missing_sources": bool(missing)}


def split_of_runs(out: str, runs: list[str], data_config: str | None) -> tuple[dict[str, Any] | None, list[str], bool]:
    """The runs' common split definition (``None``: no run has a saved configuration), the runs without one, and their
    common ``allow_missing_sources`` (preliminary runs: trained without the components not on disk). Every run's
    mixture must be the calibration's (``data_config``), and all must share one split and one
    ``allow_missing_sources``: otherwise a calibration image could be in a run's val / test split, or follow another
    mixture than a run trained on (error)."""
    from onboard_vlm.quant.ptq import data_definition

    want = data_definition(data_config)
    split, missing, unknown, bad = None, None, [], []
    for run in runs:
        d = run_data(out, run)
        if d is None:
            unknown.append(run)
            continue
        diff = [k for k in ("mixture", "objects_source", "drop_groups") if d[k] != want[k]]
        if diff:
            bad.append(f"{run}: {', '.join(f'{k} {d[k]} (calibration: {want[k]})' for k in diff)}")
        if split is None:
            split, missing = d["corpus_split"], d["allow_missing_sources"]
        else:
            if d["corpus_split"] != split:
                bad.append(f"{run}: corpus_split {d['corpus_split']}, another run {split}: quantize them in separate calls")
            if d["allow_missing_sources"] != missing:
                bad.append(f"{run}: allow_missing_sources {d['allow_missing_sources']}, another run {missing}: quantize them in separate calls")
    if bad:
        raise ValueError("calibration must follow the runs' training data (--data_config):\n  " + "\n  ".join(bad))
    return split, unknown, bool(missing)


def corpus_of_runs(out: str, runs: list[str], corpus: str) -> list[str]:
    """Problems (empty: none) with the corpus being the one each trained run of ``runs`` read: its
    ``students/<run>/provenance.json`` (written when training ended) records the corpus manifest's digest of the kept
    images, to equal ``<corpus>/corpus_manifest.json``'s. For runs trained with ``allow_missing_sources``: the same
    corpus has the same components on disk, so the ones left out now are the ones their training left out."""
    try:
        now = json.load(open(os.path.join(corpus, "corpus_manifest.json")))["kept_sha1_digest"]
    except (OSError, ValueError, KeyError) as e:
        return [f"{corpus}/corpus_manifest.json: no kept_sha1_digest ({e})"]
    bad = []
    for run in runs:
        d = os.path.join(out, "students", run)
        if not os.path.isfile(os.path.join(d, "student.safetensors")):
            continue  # not trained: refused or skipped later
        try:
            then = json.load(open(os.path.join(d, "provenance.json")))["data"]["corpus"]["kept_sha1_digest"]
        except (OSError, ValueError, KeyError, TypeError):
            bad.append(f"{run}: {d}/provenance.json records no corpus digest: which components its training left out cannot be checked")
            continue
        if then != now:
            bad.append(f"{run}: trained on corpus {str(then)[:12]}, the corpus is now {now[:12]}: the components on disk may not be "
                       "the ones its training read")
    return bad


class ValCheck:
    """Val fidelity (module docstring): the teacher's targets once per teacher, the source's numbers once per export."""

    def __init__(self, manifest: list[dict[str, Any]], info: dict[str, Any], corpus: str, device: str, data_config: str | None,
                 split_def: dict[str, Any] | None):
        from onboard_vlm.quant.ptq import calibration_batches

        self.info = info
        self.batches = calibration_batches(manifest, corpus, device, data_config=data_config, split_def=split_def)
        self.device = device
        self.teacher_key: str | None = None
        self.teacher: Any = None
        self.targets: Any = None
        self.float_cache: dict[str, dict[str, float]] = {}

    def use_teacher(self, cfg: dict[str, Any]) -> str:
        import torch

        from onboard_vlm.quant.ptq import teacher_targets
        from onboard_vlm.teachers.gemma4 import Gemma4Teacher

        key = json.dumps(cfg, sort_keys=True)
        if key != self.teacher_key:
            self.teacher = self.targets = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.teacher = Gemma4Teacher(load="vision", **cfg).to(self.device).eval()
            self.targets = teacher_targets(self.teacher, self.batches)
            self.teacher_key = key
        return str(cfg.get("key") or cfg.get("model_id", "?"))

    def measure(self, model: Any) -> dict[str, float]:
        from onboard_vlm.quant.ptq import val_fidelity

        return val_fidelity(model, self.teacher, self.batches, self.targets)

    def float_source(self, src: str) -> dict[str, float]:
        import torch

        from onboard_vlm.students.io import load_student

        if src not in self.float_cache:
            student, _ = load_student(src)
            self.float_cache[src] = self.measure(student.to(self.device, torch.bfloat16).eval())  # E1: the deployment precision
        return self.float_cache[src]


def quantize_export(src: str, dst: str, fmt: str, method: str, batches: list[Any], calib: dict[str, Any], device: str,
                    val: ValCheck | None = None, teacher: dict[str, Any] | None = None) -> dict[str, Any]:
    """``src`` (a floating-point export) -> ``dst`` (its PTQ in ``fmt`` with ``method``), via ``dst.tmp``."""
    import brevitas
    import torch
    import transformers

    from onboard_vlm.quant import get_format
    from onboard_vlm.quant.ptq import needs_data, quantize_student, round_float_rest, verify_export
    from onboard_vlm.students.io import load_student, save_student

    student, cfg = load_student(src)
    if cfg.get("quant", "none") != "none":
        raise ValueError(f"{src} is already quantized ({cfg['quant']})")
    if cfg.get("name") != "gemma4_shrink":
        raise ValueError(f"{src}: PTQ is defined for gemma4_shrink students (Gemma 4's architecture), not {cfg.get('name')}")
    float_ref = copy.deepcopy(student)
    round_float_rest(float_ref)
    t0 = time.time()
    data = needs_data(get_format(fmt), method, isinstance(getattr(student, "head", None), torch.nn.Linear))
    report = quantize_student(student, fmt, method, batches if data else None, device)
    tmp = dst.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    cfg = {k: v for k, v in cfg.items() if k != "load_teacher_weights"}  # set by load_student; not part of the run's config
    save_student(tmp, student, {**cfg, "quant": fmt})
    executor, _ = load_student(tmp, map_location=device)
    check = verify_export(student, executor, float_ref.to(device), batches[:VERIFY_IMAGES])
    if not check["ok"]:
        raise RuntimeError(f"{dst}: the export does not compute what the quantized model computes: {check}")
    info: dict[str, Any] = {"source": os.path.abspath(src), "source_sha256": sha256(os.path.join(src, "student.safetensors")), "format": fmt,
                            "method": method, "used_calibration_images": data, "calibration": calib, "report": report, "export_check": check,
                            "device": str(device),  # GPTQ / Qronos / the calibration's sums round per device
                            "device_name": torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == "cuda" else None}
    if val is not None:
        if teacher is None:
            raise ValueError("the val fidelity needs the source run's teacher")
        key = val.use_teacher(teacher)
        info["val"] = {**val.info, "teacher": key, "float_bf16": val.float_source(src), "quantized": val.measure(executor.to(torch.bfloat16))}
    info["seconds"] = round(time.time() - t0, 1)
    info["versions"] = {"brevitas": brevitas.__version__, "transformers": transformers.__version__, "torch": torch.__version__}
    if os.path.isfile(os.path.join(src, "trajectory.json")):
        shutil.copy(os.path.join(src, "trajectory.json"), os.path.join(tmp, "trajectory.json"))
    with open(os.path.join(tmp, "ptq.json"), "w") as f:
        json.dump(info, f, indent=1)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    os.replace(tmp, dst)
    return info


def reuse_export(prev: str, src: str, dst: str) -> dict[str, Any]:
    """``src`` has the weights of the source of ``prev`` (an export of this format x method): ``dst`` is ``prev``'s
    quantized model, with ``ptq.json`` naming ``src`` as its source (and ``prev`` as where it was computed)."""
    info = json.load(open(os.path.join(prev, "ptq.json")))
    h = sha256(os.path.join(src, "student.safetensors"))
    if h != info["source_sha256"]:
        raise ValueError(f"{src} does not have the weights {prev} was quantized from")
    tmp = dst.rstrip("/") + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for f in ("student.safetensors", "student_config.json", "student_stats.json"):
        shutil.copy(os.path.join(prev, f), os.path.join(tmp, f))
    if os.path.isfile(os.path.join(src, "trajectory.json")):
        shutil.copy(os.path.join(src, "trajectory.json"), os.path.join(tmp, "trajectory.json"))
    info.update({"source": os.path.abspath(src), "same_weights_as": os.path.abspath(prev), "seconds": 0.0})
    with open(os.path.join(tmp, "ptq.json"), "w") as f:
        json.dump(info, f, indent=1)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    os.replace(tmp, dst)
    return info


def final_is(final: str, end: str, end_q: str) -> bool:
    """``final`` (``students/<ptq run>``) is the quantized end of training as it is now: the copy of ``end_q``, made from
    ``end`` (the source's last trajectory export) with its current weights. Otherwise it is (re)made: a missing or
    interrupted copy, or one made from another export."""
    try:
        info = json.load(open(os.path.join(final, "ptq.json")))
        return (info["source"] == os.path.abspath(end) and info["source_sha256"] == sha256(os.path.join(end, "student.safetensors"))
                and sha256(os.path.join(final, "student.safetensors")) == sha256(os.path.join(end_q, "student.safetensors")))
    except (OSError, ValueError, KeyError):
        return False


def main() -> None:
    from onboard_vlm.quant import FORMATS
    from onboard_vlm.quant.ptq import DEFAULT_BUDGETS, DEFAULT_CALIB_IMAGES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run names (or globs) under <root>/trajectories")
    p.add_argument("--formats", default=None, help=f"comma-separated, of {','.join(FORMATS)} (with --methods: every pair)")
    p.add_argument("--methods", default=None, help="comma-separated <weights>-<activations>: weights rtn | mse | gptq | qronos, activations "
                   "clip | pct | mse | max (weight-only formats take the weight part)")
    p.add_argument("--plan", default=None, help="instead of --formats x --methods: comma-separated <format>:<method> pairs")
    p.add_argument("--steps", default="last", help="trajectory exports to quantize: first, last (comma-separated) or all; the "
                   "last (the end of training) always: it is the PTQ run's model")
    p.add_argument("--calib_images", type=int, default=DEFAULT_CALIB_IMAGES)
    p.add_argument("--calib_seed", type=int, default=0)
    p.add_argument("--calib_budgets", default=",".join(map(str, DEFAULT_BUDGETS)), help="token budgets of the calibration images, in turn")
    p.add_argument("--val_images", type=int, default=256, help="corpus val images of the val fidelity (0: none)")
    p.add_argument("--data_config", default=None, help="data module whose training mixture the images follow "
                   "(default: config/data_module/general_vision.yaml, the students' training mixture)")
    p.add_argument("--root", default=None, help="output root (default: $ONBOARD_VLM_OUT of scripts/paths.sh)")
    p.add_argument("--corpus_root", default=None, help="default: $ONBOARD_VLM_CORPUS (scripts/paths.sh)")
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--skip_untrained", action="store_true", help="skip runs whose training has not finished (default: error)")
    a = p.parse_args()
    import torch

    from onboard_vlm.quant import get_format
    from onboard_vlm.quant.ptq import (WEIGHT_PART, calibration_batches, calibration_manifest, left_out_components, manifest_sha256, methods_for,
                                       training_mixture)
    from onboard_vlm.utils.paths import project_env

    env = dict(os.environ) if a.root and a.corpus_root else project_env()
    out = a.root or env["ONBOARD_VLM_OUT"]
    corpus = a.corpus_root or env.get("ONBOARD_VLM_CORPUS")
    if not os.path.isdir(out):
        p.error(f"no output root {out} (--root)")
    if not corpus or not os.path.isdir(corpus):
        p.error(f"no corpus at {corpus!r} (--corpus_root, $ONBOARD_VLM_CORPUS): calibration and export checks use its training split")
    if a.steps != "all" and not set(a.steps.split(",")) <= {"first", "last"}:
        p.error(f"--steps {a.steps}: first, last (comma-separated) or all")
    if bool(a.plan) == bool(a.formats or a.methods) or (not a.plan and not (a.formats and a.methods)):
        p.error("give --formats and --methods, or --plan")
    pairs = [tuple(x.split(":", 1)) for x in a.plan.split(",")] if a.plan else [(f, m) for f in a.formats.split(",") for m in a.methods.split(",")]
    plan: list[tuple[str, str]] = []
    for f, m in pairs:
        try:
            plan += [(f, x) for x in methods_for(get_format(f), [m]) if (f, x) not in plan]
        except ValueError as e:
            p.error(str(e))
    # cheapest first (rtn, mse, gptq, qronos; then by format): a job with a time limit (e.g. 30-minute debug nodes; its
    # retries continue from the finished exports) does every cheaper export before one that may not fit in an attempt
    plan.sort(key=lambda fm: WEIGHT_PART.index(fm[1].split("-")[0]))
    budgets = tuple(int(b) for b in a.calib_budgets.split(","))
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(out, "trajectories", "*")))
    runs: list[str] = []
    for pat in a.runs:
        hit = [n for n in names if fnmatch.fnmatchcase(n, os.path.basename(pat.rstrip("/"))) and not n.startswith("_") and not PTQ_TAG.search(n)]
        if not hit:
            sys.exit(f"[ptq] no run under {out}/trajectories matches {pat!r}")
        runs += [h for h in hit if h not in runs]
    data_config = os.path.abspath(a.data_config) if a.data_config else None
    try:
        split_def, unknown, missing = split_of_runs(out, runs, data_config)
    except ValueError as e:
        sys.exit(f"[ptq] {e}")
    if missing:
        bad_corpus = corpus_of_runs(out, runs, corpus)
        if bad_corpus:
            sys.exit("[ptq] the runs were trained with allow_missing_sources=true: calibration follows the mixture they trained "
                     "on, which needs the corpus they read:\n  " + "\n  ".join(bad_corpus))
        gone = left_out_components(data_config, corpus)
        print("[ptq] the runs were trained with allow_missing_sources=true: calibration follows their mixture" +
              (f", without {', '.join(c['name'] for c in gone)} (not on disk; renormalised over the rest)" if gone else " (every component on disk)"),
              flush=True)
    if unknown and a.val_images:
        sys.exit(f"[ptq] no saved configuration ({run_config_path(out, unknown[0])}) for {unknown}: the val fidelity needs the "
                 "runs' teacher and calibration their training split; --val_images 0 skips the first, not the second")
    if split_def is None:
        print("[ptq] note: no run has a saved configuration; the split definition is config/defaults.yaml's", flush=True)
    elif unknown:
        sys.exit(f"[ptq] no saved configuration for {unknown}: their training split cannot be checked; quantize them separately")
    manifest = calibration_manifest(corpus, a.calib_images, a.calib_seed, budgets, data_config=data_config, split_def=split_def,
                                    allow_missing_sources=missing)
    comps, split_used = training_mixture(data_config, split_def, corpus, missing)
    calib = {"images": len(manifest), "seed": a.calib_seed, "budgets": list(budgets), "split": "train", "corpus_root": os.path.abspath(corpus),
             "data_config": data_config or "config/data_module/general_vision.yaml", "split_definition": split_used,
             "split_definition_source": "the runs' saved configurations" if split_def is not None else "config/defaults.yaml",
             "mixture": {c["name"]: c["weight"] for c in comps}, "allow_missing_sources": missing,
             "left_out": left_out_components(data_config, corpus) if missing else [],
             "manifest_sha256": manifest_sha256(manifest), "manifest": manifest}
    print(f"[ptq] calibration: {len(manifest)} training images ({calib['manifest_sha256'][:12]}), budgets {list(budgets)}, on {device}; "
          f"{len(runs)} run(s) x {', '.join(f'{f} {m}' for f, m in plan)}", flush=True)
    batches = calibration_batches(manifest, corpus, device, data_config=data_config, split_def=split_def)
    val = None
    if a.val_images:
        vman = calibration_manifest(corpus, a.val_images, a.calib_seed, budgets, data_config=data_config, split="val", split_def=split_def,
                                    allow_missing_sources=missing)
        vinfo = {"images": len(vman), "split": "val", "seed": a.calib_seed, "budgets": list(budgets), "split_definition": split_used,
                 "mixture": calib["mixture"], "allow_missing_sources": missing,
                 "manifest_sha256": manifest_sha256(vman), "manifest": vman}
        val = ValCheck(vman, vinfo, corpus, device, data_config, split_def)
        print(f"[ptq] val fidelity: {len(vman)} val images ({vinfo['manifest_sha256'][:12]})", flush=True)
    bad = []
    for run in runs:
        if not os.path.isfile(os.path.join(out, "students", run, "student.safetensors")):  # training not finished
            print(f"[ptq] {run}: not trained yet (no {out}/students/{run}/student.safetensors)", flush=True)
            if not a.skip_untrained:
                bad.append(run)
            continue
        steps = sorted(glob.glob(os.path.join(out, "trajectories", run, "step_*")))
        if not steps:
            print(f"[ptq] {run}: no trajectory export (trajectories/{run}/step_*): nothing to quantize", flush=True)
            bad.append(run)
            continue
        end = steps[-1]  # the end of training: the model the benchmarks evaluate, and the PTQ run's model
        want = steps if a.steps == "all" else sorted({steps[0] if w == "first" else end for w in a.steps.split(",")} | {end})
        teacher = teacher_config(out, run) if val is not None else None
        for fmt, method in plan:
            target = ptq_name(run, fmt, method, a.calib_images, a.calib_seed)
            todo = [(src, os.path.join(out, "trajectories", target, os.path.basename(src)), sha256(os.path.join(src, "student.safetensors")))
                    for src in want]
            made = {h: dst for src, dst, h in todo if os.path.isfile(os.path.join(dst, "student.safetensors"))}  # sha256 of the
            done = sum(os.path.isfile(os.path.join(dst, "student.safetensors")) for _, dst, _ in todo)  # weights -> quantized export
            for src, dst, h in todo:
                if os.path.isfile(os.path.join(dst, "student.safetensors")):
                    continue
                if h in made:  # the same weights as an export of this PTQ run (made now or before): the same quantized model
                    reuse_export(made[h], src, dst)
                    print(f"[ptq] {os.path.relpath(src, out)} -> {os.path.relpath(dst, out)} (the weights of {os.path.relpath(made[h], out)}'s "
                          "source: copied)", flush=True)
                    continue
                info = quantize_export(src, dst, fmt, method, batches, calib, device, val, teacher)
                made[h] = dst
                c, v = info["export_check"], info.get("val")
                print(f"[ptq] {os.path.relpath(src, out)} -> {os.path.relpath(dst, out)} ({info['seconds']:.0f} s; export check: relative MSE "
                      f"{c['executor_vs_brevitas_relative_mse']:.1e}, {100 * c['exactly_equal_fraction']:.2f}% identical"
                      + (f"; val fid_lm_cos {v['float_bf16']['fid_lm_cos']:.4f} -> {v['quantized']['fid_lm_cos']:.4f}" if v else "") + ")", flush=True)
            # students/<target>: the quantized end of training, a copy (written last: it marks the PTQ run as complete)
            final, end_q = os.path.join(out, "students", target), os.path.join(out, "trajectories", target, os.path.basename(end))
            if final_is(final, end, end_q):
                done += 1
            else:
                reuse_export(end_q, end, final)
                print(f"[ptq] {os.path.relpath(end_q, out)} -> {os.path.relpath(final, out)} (the end of training: copied)", flush=True)
            print(f"[ptq] {target}: {len(want)} trajectory export(s) + final ({done} already done)", flush=True)
    if bad:
        sys.exit(f"[ptq] {len(bad)} run(s) not trained yet or without trajectory exports: {bad}")


if __name__ == "__main__":
    main()
