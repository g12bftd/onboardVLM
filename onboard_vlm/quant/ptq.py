"""Post-training quantization (PTQ) of a trained ``gemma4_shrink`` student (docs/quantization.md).

A method is ``<weights>-<activations>`` (``<weights>`` alone for weight-only formats):

* weights   ``rtn``     absmax scales (``max |w| / (2^(b-1) - 1)``), round to nearest: no data;
            ``mse``     MSE-optimal scales per output channel, round to nearest;
            ``gptq``    MSE scales, then GPTQ (act-order, quantized upstream activations) on the calibration images;
            ``qronos``  MSE scales, then Qronos (corrects the error of the quantized inputs as well);
* activations (``a8`` formats)  ``clip`` | ``pct`` | ``mse`` | ``max`` (``onboard_vlm/quant/brevitas_quant.py``); ``clip``
            needs no data for the encoder's linears (Gemma 4's clip ranges) and calibrates the head's input, which
            has none, with ``pct``.

The deployed model keeps every non-quantized tensor in bf16, so PTQ quantizes the student whose floating-point rest is
already rounded to bf16; the export (Google's tensors) is then loaded into Google's executor and checked against the
Brevitas model on the calibration images (:func:`verify_export`).

Calibration images (:func:`calibration_manifest`): the corpus **training** split only (never val / test, which select
and report; never benchmark images), drawn per training-mixture component in proportion to its weight
(``config/data_module/general_vision.yaml``), uniformly at random within a component with a fixed seed, inside the
student's input domain (aspect ratio <= 4), at the deployment token budget(s) (default 280, the budget the students are
trained and evaluated at). One image per forward pass: no padding enters the statistics. The split is the runs' own:
``scripts/ptq.py`` takes ``corpus_split`` from their saved configurations and checks that their mixture is the one
followed (:func:`data_definition`), so no calibration image is in a run's val or test split. Runs trained with
``allow_missing_sources=true`` (preliminary runs on a partly built corpus) trained on the mixture without the components
not on disk, renormalised: calibration follows that mixture (:func:`training_mixture`); ``scripts/ptq.py`` checks that
the corpus is the one they trained on, so the components missing now are the ones missing then.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from onboard_vlm.quant import brevitas_quant as bq
from onboard_vlm.quant.exact import exact_fp32
from onboard_vlm.quant.formats import QuantFormat, get_format
from onboard_vlm.utils.logging import get_logger

log = get_logger(__name__)

WEIGHT_PART = ("rtn", "mse", "gptq", "qronos")
DEFAULT_CALIB_IMAGES = 512
DEFAULT_BUDGETS = (280,)
MAX_ASPECT = 4.0
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_method(method: str, fmt: QuantFormat) -> tuple[str, str | None]:
    """``"gptq-pct"`` -> ``("gptq", "pct")``; weight-only formats take the weight part alone."""
    parts = method.split("-")
    w, a = parts[0], parts[1] if len(parts) == 2 else None
    if len(parts) > 2 or w not in WEIGHT_PART:
        raise ValueError(f"method must be <weights>[-<activations>], weights in {WEIGHT_PART}; got {method!r}")
    if fmt.quantizes_activations and a not in bq.ACT_CALIBRATIONS:
        raise ValueError(f"{fmt.name} quantizes activations: method <weights>-<activations>, activations in {bq.ACT_CALIBRATIONS}; got {method!r}")
    if not fmt.quantizes_activations and a is not None:
        raise ValueError(f"{fmt.name} is weight-only: method <weights> alone, got {method!r}")
    return w, a


def methods_for(fmt: QuantFormat, methods: list[str]) -> list[str]:
    """The methods of ``methods`` for ``fmt``: a weight-only format takes their weight part (``gptq-pct`` -> ``gptq``),
    once each; every method is checked (:func:`parse_method`)."""
    out = []
    for m in methods:
        m = m if fmt.quantizes_activations else m.split("-")[0]
        parse_method(m, fmt)
        if m not in out:
            out.append(m)
    return out


def needs_data(fmt: QuantFormat, method: str, has_head: bool) -> bool:
    w, a = parse_method(method, fmt)
    return w in ("gptq", "qronos") or (a is not None and (a != "clip" or has_head))


# ---------------------------------------------------------------------------------------------- calibration images
def _data_yamls(config: str | dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The data module definition: a yaml file (default ``config/data_module/general_vision.yaml``) or a run's own
    (:func:`data_config_of`: ``mixture``, ``train`` entries as written, ``drop_groups``, ``objects_source``), and
    ``config/defaults.yaml``."""
    import yaml

    if isinstance(config, dict):
        dm = config
    else:
        dm = yaml.safe_load(open(config or os.path.join(REPO, "config", "data_module", "general_vision.yaml")))
    return dm, yaml.safe_load(open(os.path.join(REPO, "config", "defaults.yaml")))


def data_config_of(cfg: Any) -> dict[str, Any]:
    """A run's data module definition from its (composed or saved) configuration ``cfg``, in the form
    ``config/data_module/*.yaml`` has (training entries as written, their interpolations unresolved), with its
    mixture weights and objects source resolved: what :func:`calibration_manifest` takes as ``data_config``, so a
    run's own configuration gives the images a ``data_config`` file with the same mixture gives."""
    from omegaconf import OmegaConf

    dm = cfg.data_module
    if dm.get("mixture") is None or dm.get("train") is None:
        raise ValueError("calibration draws from a training mixture: the run's data module has no mixture / train entries")
    drop = dm.get("drop_groups")
    return {"mixture": {k: float(v) for k, v in OmegaConf.to_container(dm.mixture, resolve=True).items()},
            "train": OmegaConf.to_container(dm.train, resolve=False),
            "drop_groups": list(OmegaConf.to_container(drop, resolve=True)) if drop is not None else [],
            "objects_source": str(cfg.get("objects_source", "imagenet1k"))}


def data_definition(config: str | dict[str, Any] | None = None) -> dict[str, Any]:
    """What calibration assumes of the runs it serves (``scripts/ptq.py`` checks every run's saved configuration
    against it): the mixture weights, objects source and dropped groups of ``config`` (default
    ``config/data_module/general_vision.yaml``), and the default split definition (``config/defaults.yaml``)."""
    dm, defaults = _data_yamls(config)
    return {"mixture": {k: float(v) for k, v in dm["mixture"].items()},
            "objects_source": dm.get("objects_source") or defaults.get("objects_source", "imagenet1k"),
            "drop_groups": list(dm.get("drop_groups") or []), "corpus_split": dict(defaults["corpus_split"])}


def data_of_config(cfg: Any, where: str = "the run") -> dict[str, Any]:
    """The training data of a run's (composed or saved) configuration ``cfg`` (an OmegaConf ``DictConfig``): mixture
    weights, objects source, dropped groups and split definition, as :func:`data_definition` gives them, and its
    ``allow_missing_sources``."""
    from omegaconf import OmegaConf

    dm = cfg.get("data_module")
    if dm is None or dm.get("mixture") is None:
        raise ValueError(f"{where}: not trained on the general-vision corpus mixture (no data_module.mixture): calibration "
                         "draws the training mixture's images")
    drop = dm.get("drop_groups")
    missing = dm.get("allow_missing_sources", cfg.get("allow_missing_sources", False))
    return {"mixture": {k: float(v) for k, v in OmegaConf.to_container(dm.mixture, resolve=True).items()},
            "objects_source": cfg.get("objects_source", "imagenet1k"),
            "drop_groups": list(OmegaConf.to_container(drop, resolve=True)) if drop is not None else [],
            "corpus_split": OmegaConf.to_container(cfg.corpus_split, resolve=True),
            "allow_missing_sources": bool(missing)}


def left_out_components(config: str | dict[str, Any] | None, corpus_root: str) -> list[dict[str, Any]]:
    """The training components (:func:`training_mixture`) whose data is not under ``corpus_root``: what a run trained
    with ``allow_missing_sources=true`` leaves out (``DistillDataModule._leave_out_missing``, with the same test:
    ``onboard_vlm/data/availability.py``), as ``{name, root, note}``."""
    from onboard_vlm.data.availability import available

    out = []
    for c in _components(config):
        entry = {"name": "image_corpus", "root": os.path.join(corpus_root, c["root"])}
        kept, note = available(entry)
        if kept is None:
            out.append({"name": c["name"], "root": c["root"], "note": note})
        elif kept != entry:  # a root list partly on disk: the run read only part of a component
            raise ValueError(f"{c['root']}: partly on disk ({note}); calibration follows whole components only")
    return out


def _components(config: str | dict[str, Any] | None) -> list[dict[str, Any]]:
    """The training entries of ``config`` with weight > 0, as ``{name, root (relative to the corpus root), weight}``
    (weights as configured, not normalised)."""
    dm, defaults = _data_yamls(config)
    where = config if isinstance(config, str) else "the data module"
    if dm.get("drop_groups"):
        raise ValueError(f"{where}: drop_groups is not supported for calibration (give a mixture without the dropped components)")
    objects = dm.get("objects_source") or defaults.get("objects_source", "imagenet1k")
    comps = []
    for e in dm["train"]:
        w, r = str(e["weight"]), str(e["root"])
        if not (w.startswith("${data_module.mixture.") and w.endswith("}") and r.startswith("${corpus_root}/")):
            raise ValueError(f"{where}: training entry {e}: calibration reads entries of the form root: ${{corpus_root}}/<source>, "
                             "weight: ${data_module.mixture.<name>}")
        name = w.removeprefix("${data_module.mixture.").removesuffix("}")
        root = r.replace("${corpus_root}/", "").replace("${objects_source}", objects)
        comps.append({"name": name, "root": root, "weight": float(dm["mixture"][name])})
    return [c for c in comps if c["weight"] > 0]


def training_mixture(config: str | dict[str, Any] | None = None, split_def: dict[str, Any] | None = None, corpus_root: str | None = None,
                     allow_missing_sources: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The training components of the general-vision corpus (``config/data_module/general_vision.yaml``) as
    ``{name, root (relative to the corpus root), weight}``, weights normalised, and the split definition: ``split_def``
    (the runs' ``corpus_split``), default ``config/defaults.yaml``'s. ``allow_missing_sources`` (the runs' setting:
    preliminary runs on a partly built corpus): the mixture they trained on, without the components not under
    ``corpus_root`` (:func:`left_out_components`), renormalised over the rest, as their data module did."""
    _, defaults = _data_yamls(config)
    comps = _components(config)
    if allow_missing_sources:
        if corpus_root is None:
            raise ValueError("allow_missing_sources: the corpus root is needed to tell which components are on disk")
        gone = {c["name"] for c in left_out_components(config, corpus_root)}
        comps = [c for c in comps if c["name"] not in gone]
        if not comps:
            raise FileNotFoundError(f"allow_missing_sources: none of the training components is under {corpus_root}")
    total = sum(c["weight"] for c in comps)
    for c in comps:
        c["weight"] /= total
    split = dict(split_def) if split_def is not None else dict(defaults["corpus_split"])
    if set(split) != {"val_fraction", "test_fraction", "split_seed"}:
        raise ValueError(f"split definition {split}: expected val_fraction, test_fraction, split_seed")
    return comps, split


def _allocate(n: int, weights: list[float]) -> list[int]:
    """``n`` split by ``weights`` (largest remainder; deterministic)."""
    raw = [n * w for w in weights]
    out = [int(np.floor(r)) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: (out[i] - raw[i], i))[: n - sum(out)]:
        out[i] += 1
    return out


def calibration_manifest(corpus_root: str, n: int = DEFAULT_CALIB_IMAGES, seed: int = 0, budgets: tuple[int, ...] = DEFAULT_BUDGETS,
                         max_aspect: float = MAX_ASPECT, data_config: str | dict[str, Any] | None = None, split: str = "train",
                         split_def: dict[str, Any] | None = None, allow_missing_sources: bool = False) -> list[dict[str, Any]]:
    """``n`` calibration images of the training split (module docstring): ``{component, root, split, index, sample_id,
    h, w, budget}``, budgets assigned in turn. Deterministic in (corpus, n, seed, budgets, ``data_config``: the data
    module whose training mixture is followed, default ``config/data_module/general_vision.yaml``, ``split_def``: the
    runs' ``corpus_split``, default ``config/defaults.yaml``'s, ``allow_missing_sources``: the runs' setting,
    :func:`training_mixture`). ``split="val"`` draws the same way from the validation split (:func:`val_fidelity`:
    choosing a PTQ method on held-out images)."""
    if split not in ("train", "val"):
        raise ValueError(f"calibration / selection images come from the train or val split, never {split!r}")
    from onboard_vlm.data.corpus import ImageCorpusDataset

    comps, split_def = training_mixture(data_config, split_def, corpus_root, allow_missing_sources)
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for c, k in zip(comps, _allocate(n, [c["weight"] for c in comps])):
        if not k:
            continue
        ds = ImageCorpusDataset(os.path.join(corpus_root, c["root"]), split=split, require_finalized=True, **split_def)
        hw = ds.sizes.astype(np.float64)
        ok = np.flatnonzero(hw.max(1) <= max_aspect * hw.min(1))
        if len(ok) < k:
            raise ValueError(f"{c['root']}: {len(ok)} {split} images in the input domain, {k} needed")
        for i in np.sort(rng.choice(ok, size=k, replace=False)):
            out.append({"component": c["name"], "root": c["root"], "split": split, "index": int(i), "sample_id": ds.record(int(i)).sample_id,
                        "h": int(ds.sizes[i][0]), "w": int(ds.sizes[i][1])})
    for j, e in enumerate(out):
        e["budget"] = int(budgets[j % len(budgets)])
    return out


def manifest_sha256(manifest: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def calibration_batches(manifest: list[dict[str, Any]], corpus_root: str, device: str | torch.device,
                        data_config: str | dict[str, Any] | None = None, split_def: dict[str, Any] | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The manifest's images as the student receives them: Gemma 4's processor geometry at each image's budget
    (``scripts/check_quant_teacher.py``'s ``processor_view``), one unpadded image per batch, fp32 on ``device``."""
    from onboard_vlm.data.corpus import ImageCorpusDataset
    from onboard_vlm.geometry import apply_transform, build_teacher_patches, target_size, to_unit_float
    from onboard_vlm.interfaces import TransformParams

    _, split_def = training_mixture(data_config, split_def)
    datasets: dict[tuple[str, str], Any] = {}
    out = []
    for e in manifest:
        key = (e["root"], e["split"])
        if key not in datasets:
            datasets[key] = ImageCorpusDataset(os.path.join(corpus_root, e["root"]), split=e["split"], require_finalized=True, **split_def)
        item = datasets[key][e["index"]]
        if item["sample_id"] != e["sample_id"]:
            raise ValueError(f"image {e['root']}:{e['split']}[{e['index']}] is {item['sample_id']}, the manifest says {e['sample_id']} (corpus changed)")
        img = item["image"]
        hw = tuple(img.shape[-2:])
        p = TransformParams(src_hw=hw, crop_box=None, hflip=False, target_hw=target_size(*hw, e["budget"]), token_budget=e["budget"], degradations=())
        pv, pos = build_teacher_patches([to_unit_float(apply_transform(img, p))])
        out.append((pv.float().to(device), pos.to(device)))
    return out


def run_student(model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> Any:
    """One forward pass, the pixels in the student's parameter dtype (calibration / GPTQ: the output is not used;
    Brevitas' GPTQ mode returns ``None``)."""
    pv, pos = batch
    return model(pixel_values=pv.to(next(model.parameters()).dtype), pixel_position_ids=pos)


def student_tokens(model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return run_student(model, batch).tokens


@torch.no_grad()
def teacher_targets(teacher: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, list[int]]:
    """The teacher's soft tokens ``[N, 768]`` (fp32) on ``batches`` (one unpadded image each), and tokens per image."""
    from onboard_vlm.interfaces import POOLING_KERNEL, TeacherInputs

    toks, lengths = [], []
    for pv, pos in batches:
        n = pv.shape[1] // POOLING_KERNEL**2
        toks.append(teacher.encode_vision(TeacherInputs(pv, pos, [n])).tokens.float())
        lengths.append(n)
    return torch.cat(toks), lengths


@torch.no_grad()
def val_fidelity(student: nn.Module, teacher: nn.Module, batches: list[Any], targets: tuple[torch.Tensor, list[int]]) -> dict[str, float]:
    """E1's fidelity metrics (``onboard_vlm/distill/fidelity.py``: ``fid_lm_cos`` etc., through the teacher's
    ``embed_vision``) of ``student`` against the teacher's ``targets`` on ``batches``: images of the corpus *val* split
    (:func:`calibration_manifest` ``split="val"``), the split training selects on. Choosing a PTQ method on them keeps
    the test split and the benchmarks for reporting."""
    from onboard_vlm.distill.fidelity import fidelity_metrics

    s = torch.cat([student_tokens(student, b).float() for b in batches])
    t, lengths = targets
    if s.shape != t.shape:
        raise RuntimeError(f"student tokens {tuple(s.shape)} vs teacher tokens {tuple(t.shape)}")
    m = fidelity_metrics(s, t, lengths, project=lambda x: teacher.project_to_lm(x).float())
    return {k: float(v) for k, v in m.items()}


# ---------------------------------------------------------------------------------------------- PTQ
def round_float_rest(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
    """Round every floating-point tensor of the state dict (parameters, persistent buffers) to ``dtype``, kept in fp32:
    the deployed precision of the tensors PTQ does not quantize. Non-persistent buffers (RoPE frequencies) are
    recomputed when a model is built, never stored, and stay as they are. The quantized linears' weights are rounded
    later (to their integer grid)."""
    with torch.no_grad():
        for t in model.state_dict(keep_vars=True).values():
            if t.is_floating_point():
                t.data.copy_(t.data.to(dtype).float())


def quantize_student(student: nn.Module, fmt: QuantFormat | str, method: str, batches: list[Any] | None,
                     device: str | torch.device, run: Callable[[nn.Module, Any], Any] = run_student) -> dict[str, Any]:
    """PTQ of ``student`` (a floating-point ``gemma4_shrink``), in place, into a Brevitas fake-quantized model whose
    clip ranges are replaced by the int8 grid (:func:`~onboard_vlm.quant.brevitas_quant.finalize`). ``batches``:
    calibration batches (:func:`calibration_batches`), needed when :func:`needs_data`. Returns a report."""
    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    w, a = parse_method(method, fmt)
    has_head = isinstance(getattr(student, "head", None), nn.Linear)
    if needs_data(fmt, method, has_head) and not batches:
        raise ValueError(f"{fmt.name} {method} needs calibration images")
    report: dict[str, Any] = {"format": fmt.name, "method": method, "weights": w, "activations": a,
                              "weight_scale": "absmax" if w == "rtn" else "mse"}
    student.float().to(device).eval()
    with exact_fp32():
        round_float_rest(student)
        report["quantized_linears"] = len(bq.quantize_model(student, fmt, report["weight_scale"], a or "clip"))
        bq.init_weight_scales(student)
        if a == "clip":
            if has_head:  # the head's input has no clip range: the pct rule on the calibration images (then clip elsewhere)
                report["calibration"] = bq.calibrate_activations(student, batches, run)
            report["clip_scales"] = bq.set_clip_scales(student, skip_unclipped=has_head)
        elif a is not None:
            report["calibration"] = bq.calibrate_activations(student, batches, run)
        if w in ("gptq", "qronos"):
            report["optimisation"] = bq.optimise_weights(student, batches, run, w, device)
        bq.finalize(student, fmt)
    return report


def verify_export(quantized: nn.Module, executor: nn.Module, float_model: nn.Module, batches: list[Any],
                  run: Callable[[nn.Module, Any], torch.Tensor] = student_tokens, tol: float = 1e-6) -> dict[str, Any]:
    """Compare the export as evaluation loads it (``executor``: ``load_student`` of the written export, Google's
    executor) with the Brevitas model it was written from, on ``batches``, both in exact fp32. They compute the same
    integer arithmetic; on GPU a different matmul kernel can round a value on a rounding boundary to the neighbouring
    level, so the check is the relative MSE (``tol``, far below any quantization error), with the fraction of exactly
    equal outputs. Also reports the quantized model's distance to the floating-point one on these images (a diagnostic:
    on the calibration images GPTQ / Qronos fit, it is optimistic; quality is measured on val and the benchmarks)."""
    num = den = q_err = 0.0
    equal = total = 0
    executor.eval()
    with torch.no_grad(), exact_fp32():
        for b in batches:
            a, e, f = run(quantized, b).float(), run(executor, b).float(), run(float_model, b).float()
            num += float(((a - e) ** 2).sum())
            den += float((e**2).sum())
            q_err += float(((e - f) ** 2).sum())
            equal += int((a == e).sum())
            total += a.numel()
    rel = num / max(den, 1e-30)
    return {"ok": rel <= tol, "images": len(batches), "executor_vs_brevitas_relative_mse": rel, "exactly_equal_fraction": equal / max(total, 1),
            "quantized_vs_float_relative_mse_on_these_images": q_err / max(den, 1e-30)}
