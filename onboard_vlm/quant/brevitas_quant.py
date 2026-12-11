"""Quantization with Brevitas (Xilinx / AMD, ``brevitas==0.13.4``): quantizers, calibration, GPTQ / Qronos, QAT layers,
and the export of the result to Google's tensors (``onboard_vlm/quant/formats.py``).

Brevitas produces the integer weights and the scales; Google's executor (transformers' ``QuantizedLinear``,
``onboard_vlm/quant/google.py``) runs them. Both compute the same function (tested layer by layer, and checked on every
PTQ export): Brevitas' ``IntQuant`` is ``clamp(round(x / s), min, max) * s`` like Google's ``apply_srq``, with
round-half-to-even in both, and a quantized linear is ``F.linear`` of the dequantized input and weights in both.

Quantizers (one per role; all symmetric, zero point 0, signed integers on Google's grid):

* weights, one scale per output channel, ``b`` bits:
  ``absmax``  ``s = max |w| / (2^(b-1) - 1)`` (``Int8WeightPerChannelFloat``: narrow range, nothing clipped; the
              ``memoryless_minmax`` observer of Google's compressed-tensors release of the language model; the mobile
              vision tower's scales are 1.5-2x larger, from Google's QAT); the integers use [-(2^(b-1) - 1), 2^(b-1) - 1];
  ``mse``     ``s`` minimising ``||w - Q(w)||^2`` per channel over 100 candidate ranges (``Int8WeightPerChannelFloatMSE``,
              full range [-2^(b-1), 2^(b-1) - 1]: all 16 / 4 levels of int4 / int2). The standard choice below 8 bits.
  ``dynamic=True`` recomputes ``absmax`` from the current weights at every forward (QAT: the scale follows the weights);
  otherwise the scale is computed once, from the weights it first sees (PTQ: GPTQ / Qronos update the weights with
  fixed scales, as in the reference GPTQ).
* activations, one static scale per tensor, int8 [-128, 127] (``Int8ActPerTensorFloat``; ``s = range / 128``):
  ``clip``    Google's rule from the Gemma 4 clip range ``[lo, hi]`` a teacher-initialised student inherits:
              ``s = max(|lo| / 128, hi / 127)``; Google's stored scales are exactly these (``scripts/check_quant_teacher.py``);
  ``pct``     the 99.999th percentile of ``|x|`` per calibration image, averaged (Brevitas' default PTQ calibration);
  ``mse``     the range minimising the quantization MSE per calibration image, averaged;
  ``max``     the maximum of ``|x|`` per calibration image, averaged.
  Calibrated scales are capped at the ``clip`` scale where the student has a finite clip range: the quantized model
  never passes values its floating-point original clips.

QAT from the floating-point student (:func:`init_qat_from_float`; Brevitas' own QAT quantizers): weights ``absmax``
recomputed at every forward (``dynamic``), activations one *learned* scale per tensor, stored as ``log2`` of the range
(``RestrictValueType.LOG_FP``, as in Brevitas' QAT examples: a step of the optimiser changes the scale by a factor,
whatever its magnitude), initialised by ``pct`` calibration capped at the clip scale, then trained with the weights
(the straight-through estimator gives LSQ's gradient, Esser et al., ICLR 2020).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import torch
from torch import nn

from onboard_vlm.quant.formats import QuantFormat, clipped_linears, get_format, int_range, pack_weight, quant_targets
from onboard_vlm.utils.logging import get_logger

log = get_logger(__name__)

WEIGHT_SCALES = ("absmax", "mse")
ACT_CALIBRATIONS = ("clip", "pct", "mse", "max")
WEIGHT_METHODS = ("rtn", "gptq", "qronos")  # rtn = round to nearest (no data)
MSE_CANDIDATES = 100
ACT_QMIN, ACT_QMAX = int_range(8)


def _weight_quant(bits: int, scale: str, dynamic: bool) -> Any:
    from brevitas.inject.enum import ScalingImplType
    from brevitas.quant.base import MSESymmetricScaleSubInjector
    from brevitas.quant.scaled_int import Int8WeightPerChannelFloat, Int8WeightPerChannelFloatMSE

    if scale == "absmax":
        return Int8WeightPerChannelFloat.let(
            bit_width=bits, scaling_impl_type=ScalingImplType.STATS if dynamic else ScalingImplType.PARAMETER_FROM_STATS)
    if scale == "mse":
        if dynamic:
            raise ValueError("mse weight scales are computed once (PTQ); QAT recomputes absmax scales")
        return Int8WeightPerChannelFloatMSE.let(bit_width=bits, narrow_range=False,
                                                mse_scale=MSESymmetricScaleSubInjector.let(mse_iters=MSE_CANDIDATES))
    raise ValueError(f"weight scale must be one of {WEIGHT_SCALES}, got {scale!r}")


def _act_quant(calib: str, learned: bool = False) -> Any:
    from brevitas.inject.enum import RestrictValueType, StatsOp
    from brevitas.quant.scaled_int import Int8ActPerTensorFloat, Int8ActPerTensorFloatMSE

    if learned:  # QAT from float: pct-initialised, then trained in the log2 domain
        if calib != "pct":
            raise ValueError(f"learned activation scales are initialised by pct calibration, got {calib!r}")
        return Int8ActPerTensorFloat.let(restrict_scaling_type=RestrictValueType.LOG_FP)
    if calib in ("clip", "pct"):  # clip: the same quantizer, its scale set from the clip range
        return Int8ActPerTensorFloat
    if calib == "mse":
        return Int8ActPerTensorFloatMSE
    if calib == "max":
        return Int8ActPerTensorFloat.let(scaling_stats_op=StatsOp.MAX)
    raise ValueError(f"activation calibration must be one of {ACT_CALIBRATIONS}, got {calib!r}")


def _quant_linear_class() -> type:
    import brevitas.nn as qnn

    class FakeQuantLinear(qnn.QuantLinear):
        """Brevitas' ``QuantLinear`` computed in fp32 with autocast off (inside a bf16-autocast student, the
        quantization grid must not be evaluated in bf16), output cast back to the input dtype."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
            dtype = x.dtype
            with torch.autocast(device_type=x.device.type, enabled=False):
                return super().forward(x.float()).to(dtype)

    return FakeQuantLinear


def fake_quant_linears(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == "FakeQuantLinear"]


def quantize_model(model: nn.Module, fmt: QuantFormat | str, weight_scale: str = "absmax", act_calib: str = "clip",
                   dynamic_weight_scale: bool = False, learned_act_scale: bool = False) -> list[str]:
    """Replace the linears ``fmt`` quantizes in ``model`` by Brevitas fake-quantized ones (weights copied, fp32), in
    place; returns their names. The clip ranges of the ``Gemma4ClippableLinear`` wrappers stay active (the
    floating-point model is what calibration observes) until :func:`finalize` removes them. Activation scales are
    unset (``set_clip_scales`` / ``calibrate_activations``). They are fixed, unless ``learned_act_scale`` (QAT from
    float: trained, log2 domain); weight-scale parameters are never trained."""
    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    cls = _quant_linear_class()
    names, done = [], {}
    for name, holder, bits, q_in, q_out in quant_targets(model, fmt):
        attr = "head" if holder is model else "linear"
        lin = getattr(holder, attr)
        if id(lin) not in done:
            if lin.bias is not None:
                raise ValueError(f"{name}: quantized linears have no bias")
            q = cls(lin.in_features, lin.out_features, bias=False,
                    weight_quant=_weight_quant(bits, weight_scale, dynamic_weight_scale),
                    input_quant=_act_quant(act_calib, learned_act_scale) if q_in else None,
                    output_quant=_act_quant(act_calib, learned_act_scale) if q_out else None,
                    return_quant_tensor=False).to(lin.weight.device)
            with torch.no_grad():
                q.weight.copy_(lin.weight.float())
            q.weight.requires_grad_(lin.weight.requires_grad)
            q.quant_bits = bits
            done[id(lin)] = q
        setattr(holder, attr, done[id(lin)])
        names.append(name)
    for q in done.values():  # quantizer parameters are not trained (fixed scales), but learned activation scales
        for n, p in q.named_parameters():
            if n != "weight":
                p.requires_grad_(learned_act_scale and _is_act_scale(n))
    return names


def _is_act_scale(param_name: str) -> bool:
    """The parameter of an activation quantizer's scale (``input_quant`` / ``output_quant``), by its name in a linear."""
    return param_name.startswith(("input_quant.", "output_quant.")) and param_name.endswith(".scaling_impl.value")


def act_scale_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The activation-scale parameters of ``model``'s fake-quantized linears (learned in QAT from float), by name."""
    return [(f"{n}.{k}", p) for n, q in fake_quant_linears(model) for k, p in q.named_parameters() if _is_act_scale(k)]


def init_weight_scales(model: nn.Module) -> None:
    """Compute every weight scale once from the current weights (``PARAMETER_FROM_STATS`` quantizers; no-op for
    ``dynamic`` ones): before calibration and GPTQ, so that they see the scales the export will have."""
    with torch.no_grad():
        for _, q in fake_quant_linears(model):
            q.quant_weight()


def _scaling_impl(proxy: nn.Module) -> nn.Module:
    return proxy.fused_activation_quant_proxy.tensor_quant.scaling_impl


def _int_scaling(proxy: nn.Module) -> float:
    tq = proxy.fused_activation_quant_proxy.tensor_quant
    return float(tq.int_scaling_impl(tq.msb_clamp_bit_width_impl()))


def act_scale_set(proxy: nn.Module) -> bool:
    """Whether an activation quantizer's scale is set (calibrated, set, or loaded with a state dict)."""
    impl = _scaling_impl(proxy)
    return impl.counter > impl.collect_stats_steps


def act_scale(proxy: nn.Module | None) -> float:
    """The static scale of an activation quantizer (0.0 when the side is not quantized: Google's convention)."""
    if proxy is None or not proxy.is_quant_enabled:
        return 0.0
    if not act_scale_set(proxy):
        raise RuntimeError("activation scale not set (calibrate first)")
    with torch.no_grad():
        return float(proxy.scale())


def _log_domain(impl: nn.Module) -> bool:
    return type(impl.restrict_scaling_pre).__name__ == "LogTwo"


def set_act_scale(proxy: nn.Module, scale: float) -> None:
    """Set an activation scale (``scale * 128`` is the stored range). Exactly for a fixed scale (powers of two are
    exact); a learned one is stored as ``log2`` of the range and reads back within 2 ulp (``2^log2(r)`` rounds)."""
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"activation scale must be finite and positive, got {scale}")
    impl = _scaling_impl(proxy)
    rng = scale * _int_scaling(proxy)
    with torch.no_grad():
        impl.value.fill_(math.log2(rng) if _log_domain(impl) else rng)
    impl.counter = impl.collect_stats_steps + 1
    got, want = act_scale(proxy), float(torch.tensor(scale, dtype=torch.float32))
    if (abs(got - want) > 2 * 2.0**-23 * want) if _log_domain(impl) else got != want:
        raise RuntimeError(f"activation scale {scale} stored as {got}")


def clip_scale(wrapper: nn.Module, side: str) -> float | None:
    """Google's int8 scale of a ``Gemma4ClippableLinear``'s clip range on ``side`` (``input`` / ``output``):
    ``max(|lo| / 128, hi / 127)``; ``None`` without a finite range."""
    if not getattr(wrapper, "use_clipped_linears", False) or not hasattr(wrapper, f"{side}_max"):
        return None
    lo, hi = float(getattr(wrapper, f"{side}_min")), float(getattr(wrapper, f"{side}_max"))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return max(abs(lo) / -ACT_QMIN, abs(hi) / ACT_QMAX)


def _act_sides(model: nn.Module) -> Iterable[tuple[str, nn.Module | None, nn.Module, str]]:
    """``(name, wrapper or None, quantized linear, side)`` for every quantized activation of ``model``."""
    wrappers = {id(w.linear): (n, w) for n, w in clipped_linears(model)}
    for name, q in fake_quant_linears(model):
        n, w = wrappers.get(id(q), (name, None))
        for side in ("input", "output"):
            proxy = getattr(q, f"{side}_quant")
            if proxy.is_quant_enabled:
                yield n, w, q, side


def set_clip_scales(model: nn.Module, skip_unclipped: bool = False) -> int:
    """``clip`` calibration: every activation scale from its clip range (no data); returns how many were set. A
    quantized activation without a finite clip range (randomly initialised student, the head's input) is an error,
    unless ``skip_unclipped`` (it was calibrated on data before: :func:`calibrate_activations`)."""
    missing, n = [], 0
    for name, w, q, side in _act_sides(model):
        s = clip_scale(w, side) if w is not None else None
        if s is None:
            if skip_unclipped:
                act_scale(getattr(q, f"{side}_quant"))  # raises if it was not calibrated
            else:
                missing.append(f"{name}.{side}")
            continue
        set_act_scale(getattr(q, f"{side}_quant"), s)
        n += 1
    if missing:
        raise ValueError(f"clip calibration needs a finite clip range for every quantized activation (Gemma 4's, inherited with "
                         f"init=teacher); none for {len(missing)}, e.g. {missing[:3]}: calibrate on data (pct | mse | max)")
    return n


def calibrate_activations(model: nn.Module, batches: Iterable[Any], run: Callable[[nn.Module, Any], Any]) -> dict[str, int]:
    """Activation scales from calibration data (Brevitas' ``calibration_mode``: the floating-point model runs, with its
    clip ranges, and each activation quantizer averages its statistic over the batches), then capped at the clip scale
    (:func:`clip_scale`) where there is one. ``run(model, batch)`` runs one forward pass. Fixed scales for PTQ; the
    initial values of learned ones for QAT from float."""
    from brevitas.graph.calibrate import calibration_mode

    with torch.no_grad(), calibration_mode(model):
        n = 0
        for b in batches:
            run(model, b)
            n += 1
    if not n:
        raise ValueError("no calibration batches")
    capped = total = 0
    for _, w, q, side in _act_sides(model):
        proxy = getattr(q, f"{side}_quant")
        s, cap = act_scale(proxy), clip_scale(w, side) if w is not None else None
        total += 1
        if not (math.isfinite(s) and s > 0):
            raise RuntimeError(f"calibration gave the activation scale {s}")
        if cap is not None and s > cap:
            set_act_scale(proxy, cap)
            capped += 1
    return {"batches": n, "activation_scales": total, "capped_at_clip_scale": capped}


def parallel_groups(model: nn.Module) -> list[list[str]]:
    """Linears that read the same input, optimised together by GPTQ / Qronos: (q, k, v) and (gate, up) of each layer."""
    names = {n for n, _ in fake_quant_linears(model)}
    groups = []
    for n in sorted(names):
        for a, rest in ((".self_attn.q_proj.linear", (".self_attn.k_proj.linear", ".self_attn.v_proj.linear")),
                        (".mlp.gate_proj.linear", (".mlp.up_proj.linear",))):
            if n.endswith(a):
                g = [n] + [n[: -len(a)] + r for r in rest]
                if all(x in names for x in g):
                    groups.append(g)
    return groups


def optimise_weights(model: nn.Module, batches: list[Any], run: Callable[[nn.Module, Any], Any], method: str,
                     device: str | torch.device) -> dict[str, Any]:
    """GPTQ (Frantar et al., ICLR 2023) or Qronos (Zhang et al., 2025) with Brevitas, layer by layer in forward order,
    with quantized activations upstream (each layer corrects the error it actually receives), act-order, fixed scales.
    ``batches`` is iterated once per layer group."""
    from brevitas.graph.gpfq import gpfq_mode
    from brevitas.graph.gptq import gptq_mode
    from brevitas.graph.qronos import Qronos

    if method == "gptq":
        ctx = gptq_mode(model, group_of_parallel_layers=parallel_groups(model), use_quant_activations=True, act_order=True,
                        create_weight_orig=False, num_blocks=100, device=device, dtype=torch.float32)
    elif method == "qronos":
        ctx = gpfq_mode(model, group_of_parallel_layers=parallel_groups(model), use_quant_activations=True, act_order=True,
                        create_weight_orig=True, algorithm_impl=Qronos, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"weight optimisation must be gptq or qronos, got {method!r}")
    with torch.no_grad(), ctx as g:
        steps = g.num_layers
        for _ in range(steps):
            for b in batches:
                run(g.model, b)
            g.update()
    for _, q in fake_quant_linears(model):
        if "weight_orig" in q._buffers:
            del q.weight_orig
    return {"method": method, "layer_groups": steps}


def finalize(model: nn.Module, fmt: QuantFormat | str) -> None:
    """After calibration / weight optimisation. With quantized activations (``a8``) the int8 grid replaces the wrappers'
    clip ranges (Google's ``use_clipped_linears: false``). A weight-only format keeps them: nothing replaces the float
    clip, so the model differs from the floating-point one by its weights alone (the clip bounds are exported). Either
    way the model computes what its export computes."""
    from onboard_vlm.quant.google import _drop_clip

    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    if not fmt.quantizes_activations:
        return
    for _, w in clipped_linears(model):
        if type(w.linear).__name__ == "FakeQuantLinear":
            _drop_clip(w)


def export_tensors(model: nn.Module, float_dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """``model``'s tensors in Google's layout (``onboard_vlm/quant/formats.py``): each fake-quantized linear as its
    packed integer weights, ``weight_scale [out, 1]``, ``input_activation_scale`` / ``output_activation_scale`` (0 for
    a side that is not quantized), every other parameter and persistent buffer in ``float_dtype``. Shared modules once.
    Loads strictly into the model's executor (:func:`onboard_vlm.quant.google.to_executor`)."""
    quant = dict(fake_quant_linears(model))
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for n, q in quant.items():
            qw = q.quant_weight()
            ints, scale = qw.int(), qw.scale.detach().float()
            if scale.shape != (q.out_features, 1):
                raise RuntimeError(f"{n}: weight scale of shape {tuple(scale.shape)}, expected per output channel")
            lo, hi = int_range(q.quant_bits)
            if int(ints.min()) < lo or int(ints.max()) > hi:
                raise RuntimeError(f"{n}: integers outside [{lo}, {hi}]")
            if not torch.equal(ints.float() * scale, qw.value.float()):
                raise RuntimeError(f"{n}: Brevitas' quantized weights are not integers x scale")
            out[f"{n}.weight"] = pack_weight(ints.cpu(), q.quant_bits)
            out[f"{n}.weight_scale"] = scale.cpu().clone()
            for side in ("input", "output"):
                out[f"{n}.{side}_activation_scale"] = torch.tensor(act_scale(getattr(q, f"{side}_quant")), dtype=torch.float32)
    inside = tuple(f"{n}." for n in quant)
    for n, t in model.state_dict().items():
        if not n.startswith(inside) and n not in out:
            out[n] = t.detach().to("cpu", float_dtype if t.is_floating_point() else t.dtype).clone()
    return out


def _weight_int_scaling(q: nn.Module) -> torch.Tensor:
    tq = q.weight_quant.tensor_quant
    return tq.int_scaling_impl(tq.msb_clamp_bit_width_impl())


def set_weight_scale(q: nn.Module, scale: torch.Tensor) -> None:
    """Set a fixed per-channel weight scale exactly (full-range quantizers: the stored range is ``scale * 2^(b-1)``)."""
    impl = q.weight_quant.tensor_quant.scaling_impl
    if not hasattr(impl, "init_done"):
        raise ValueError(f"{type(impl).__name__}: not a fixed (parameter) weight scale")
    with torch.no_grad():
        impl.value.copy_((scale.float().to(impl.value.device) * _weight_int_scaling(q)).view_as(impl.value))
    impl.init_done = True
    with torch.no_grad():
        got = q.quant_weight().scale
    if not torch.equal(got.float().cpu(), scale.float().cpu().view_as(got)):
        raise RuntimeError("weight scale not stored exactly")


def init_qat_from_float(model: nn.Module, fmt: QuantFormat | str) -> list[str]:
    """QAT from the floating-point student (``qat_from: float``), in place: ``fmt``'s linears become Brevitas
    fake-quantized ones with absmax weight scales recomputed at every forward and learned activation scales (module
    docstring), the weights the floating-point ones. The activation scales are unset and the float clip ranges still
    active: :func:`prepare_qat_from_float` calibrates them on training images (with the clip ranges, as PTQ does),
    then drops the clips (:func:`finalize`). Returns the quantized linears' names."""
    return quantize_model(model, fmt, "absmax", "pct", dynamic_weight_scale=True, learned_act_scale=True)


def qat_needs_calibration(model: nn.Module) -> bool:
    """Whether an activation scale of ``model`` is unset (not calibrated, nor loaded with a state dict)."""
    return any(not act_scale_set(getattr(q, f"{side}_quant")) for _, _, q, side in _act_sides(model))


def prepare_qat_from_float(model: nn.Module, fmt: QuantFormat | str, batches: list[Any] | None,
                           run: Callable[[nn.Module, Any], Any]) -> dict[str, Any]:
    """Before training a student of :func:`init_qat_from_float`: calibrate its activation scales on ``batches``
    (:func:`calibrate_activations`: the floating-point model with its clip ranges, ``pct``, capped at the clip scale), in
    eval mode, then :func:`finalize` (an ``a8`` format's int8 grid replaces the float clip ranges), so training and every
    validation compute the deployed function. ``batches=None`` (resuming from a Lightning checkpoint): finalize only,
    the scales come with the checkpoint's state dict. A weight-only format has no activation scale: nothing to
    calibrate. Returns a report."""
    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    report: dict[str, Any] = {"format": fmt.name, "quantized_linears": len(fake_quant_linears(model)),
                              "activation_scales": sum(1 for _ in _act_sides(model))}
    if report["activation_scales"] and batches is not None:
        training = model.training
        model.eval()
        report["calibration"] = calibrate_activations(model, batches, run)
        model.train(training)
        report["scales"] = {f"{n}.{side}": act_scale(getattr(q, f"{side}_quant")) for n, _, q, side in _act_sides(model)}
    elif report["activation_scales"]:
        report["calibration"] = "none: the activation scales are loaded with the checkpoint"
    finalize(model, fmt)
    return report


def init_qat(model: nn.Module, fmt: QuantFormat | str, export_dir: str | None, weight_scale: str = "fixed") -> None:
    """QAT student from a quantized export (Google's layout, e.g. a PTQ export), in place: the floating-point tensors
    and the quantized linears' weights (``int * scale``, on the grid) from the export, then Brevitas fake-quantized
    linears with the export's activation scales (fixed) and its weight scales (``fixed``) or absmax scales of the
    current weights recomputed at every forward (``dynamic``). With ``fixed`` the model computes exactly what the
    export computes (tested). ``export_dir=None``: structure only, every scale is loaded with a state dict later."""
    import json
    import os

    from safetensors.torch import load_file

    from onboard_vlm.quant.formats import unpack_weight
    from onboard_vlm.quant.google import CLIP_BUFFERS

    fmt = get_format(fmt) if isinstance(fmt, str) else fmt
    if weight_scale not in ("fixed", "dynamic"):
        raise ValueError(f"weight_scale must be fixed or dynamic, got {weight_scale!r}")
    tensors = None
    if export_dir is not None:
        cfg = json.load(open(os.path.join(export_dir, "student_config.json")))
        if cfg.get("quant") != fmt.name:
            raise ValueError(f"{export_dir} is a {cfg.get('quant', 'none')} export, not {fmt.name}")
        tensors = load_file(os.path.join(export_dir, "student.safetensors"))
        targets = {name: (holder, bits) for name, holder, bits, _, _ in quant_targets(model, fmt)}
        state = {}
        for k, v in tensors.items():
            mod, leaf = k.rsplit(".", 1)
            if mod in targets:
                if leaf == "weight":
                    holder, bits = targets[mod]
                    lin = holder.head if holder is model else holder.linear
                    state[k] = unpack_weight(v, bits, lin.in_features).float() * tensors[f"{mod}.weight_scale"].float()
                continue
            state[k] = v.float() if v.is_floating_point() else v
        res = model.load_state_dict(state, strict=False)
        missing = [k for k in res.missing_keys if not k.endswith(CLIP_BUFFERS)]
        if missing or res.unexpected_keys:
            raise ValueError(f"{export_dir} does not fit this student: missing {missing[:5]}, unexpected {res.unexpected_keys[:5]}")
    quantize_model(model, fmt, "absmax" if weight_scale == "dynamic" else "mse", "clip", dynamic_weight_scale=weight_scale == "dynamic")
    if tensors is not None:
        for name, q in fake_quant_linears(model):
            if weight_scale == "fixed":
                set_weight_scale(q, tensors[f"{name}.weight_scale"])
                with torch.no_grad():
                    if not torch.equal(q.quant_weight().int().cpu(), unpack_weight(tensors[f"{name}.weight"], q.quant_bits, q.in_features).cpu()):
                        raise RuntimeError(f"{name}: the export's integer weights are not recovered")
            for side in ("input", "output"):
                s, proxy = float(tensors[f"{name}.{side}_activation_scale"]), getattr(q, f"{side}_quant")
                if proxy.is_quant_enabled:
                    set_act_scale(proxy, s)
                elif s != 0.0:
                    raise ValueError(f"{name}: the export quantizes the {side} ({s}), {fmt.name} does not")
    finalize(model, fmt)
