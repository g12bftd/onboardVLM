"""Memory of a vision student, operation by operation: the DroNet / DORY method applied to every operation of the student.

The method (``Graph.analyse``), as in the DroNet memory sheet: the network is a list of operations in execution order.
Each operation reads its input tensors and its weights and writes its output tensors, out of place. A tensor is
allocated from the operation that writes it (graph inputs: from the start) to the last operation that reads it (graph
outputs: to the end). The memory an operation needs is

    allocated(op) = its inputs + its outputs + every other tensor alive across it (held: residual streams, the RoPE
                    tables, values waiting for the attention, ...) + its weights,

and the peak is the maximum over the operations. ``weights="resident"`` keeps every weight in memory instead (all
weights + the largest activation working set); ``complete allocation`` gives every tensor its own buffer, no reuse.
Reproduces the DroNet sheet exactly (``tests/test_memory_model.py``).

The student (``vit_graph``): a ``gemma4_shrink`` student (Gemma 4's vision tower at ``L x D``, then its output head)
on one unpadded image of ``N`` patches, as transformers' Gemma 4 vision code computes it, operation by operation
(``docs/memory.md`` lists every one). Rules:

* every operation that computes values is counted: each linear, each clamp of Gemma 4's clipped linears, each RMSNorm
  (also the per-head q / k / v norms), the RoPE tables and each RoPE application, the attention scores, softmax and
  context, each residual add, GELU, the gate x up product, the position lookups and adds, the input rescale, pooling, its
  sqrt(D) scaling (fp32, as transformers writes it) and the cast back to the working dtype, the head; with quantized activations also each quantize (float -> int) and dequantize (int ->
  float), one per quantized linear input and output, as a mixed float / integer runtime executes Google's format;
* not counted, because they compute nothing for one unpadded image or are layout only: views, reshapes, transposes and
  ``contiguous`` copies (a runtime writes the layout the next operation reads), casts to the dtype a tensor already has,
  the padding handling (``padding_positions``, ``where`` / ``masked_fill`` on padding, ``clamp(min=0)`` of the
  positions, the strip of padded tokens; transformers builds no attention mask for an unpadded image) and ``* 1.0``
  (Gemma 4's attention scaling);
* one operation each, their intermediates not counted (a kernel keeps them in registers and writes the result): the
  input rescale ``2 * (x - 0.5)``; RMSNorm (computed in fp32, written in the working dtype); the RoPE tables (computed in
  fp32, written in the working dtype); each RoPE application (``x * cos + rotate_half(x) * sin`` on each axis' half, in
  the working dtype); the softmax (accumulated in fp32, written in the working dtype: eager PyTorch writes it in fp32
  and then casts it, H x N x N x 4 bytes more in bf16); the pooler's average (``_avg_pool_by_positions`` multiplies by
  a dense one-hot ``[N, T]`` matrix in fp32; a runtime averages directly);
* a tensor lives until its last reader. Eager PyTorch also keeps tensors that Python names still reference: q and k
  until the attention returns, the probabilities until ``o_proj`` has run, the input norm's output across the
  attention, the patch embeddings for the whole forward (``inputs_embeds``, read for its dtype);
  ``tests/test_memory_model.py`` checks that eager PyTorch's peak is the graph's plus exactly what these lists name, to
  the byte, in fp32 and bf16;
* attention: ``unfused`` (the default: scores ``[H, N, N]``, softmax, context, every head at once, as transformers'
  eager attention writes them), ``per_head`` (one head at a time, then the heads are concatenated) or ``fused`` (one
  operation, no score matrix: flash attention).

Shared weights (``VitSpec.shared``: a looped student, ``share_pattern: cycle``, or weight multiplexing without
transforms): every layer runs its own operations, as above; the attention and MLP weights it computes with (q / k / v
norms included) are the tensors of the layer it shares them with, one tensor each, and its four residual-stream norms
are its own.

Scope: the vision tower (``Gemma4VisionModel``: patch embedder, encoder, pooler) and a student's head; the multimodal
embedder that projects the tokens into the LM is not counted. Gemma 4 E2B and E4B have the same vision configuration
(16 x 768, 12 heads of 64, MLP 3072, 10240 position rows, clipped linears), so their towers' numbers are the same.

Precision (``precision``): ``w<b>a<c>`` with ``b, c`` in {2, 4, 8, 16}. Weights of the 7 encoder linears: ``b``-bit in
Google's layout (packed, fp32 scale per output channel, two fp32 activation scales; the head 8-bit) or bf16 (16).
Activations: ``c < 16`` quantizes each linear's input and output (static, per tensor) and the int8 grid replaces
Gemma 4's float clip, as in Google's W8A8 tower; ``c = 16`` keeps them floating point and keeps the clip. Every other
tensor and weight is bf16 (Google's float precision). ``fp`` = ``w16a16``; our formats: ``w8a8 = w8a8``, ``w8 = w8a16``,
... Transformers' executor (Google's) quantizes activations to 8 bits only: ``a2`` / ``a4`` are memory arithmetic, not
a format we can run. Units: bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable

BITS = (2, 4, 8, 16)
ATTENTION = ("unfused", "per_head", "fused")
MATMULS = ("linear", "matmul", "attention")


# --------------------------------------------------------------------------------------------------------- the method
@dataclass(frozen=True)
class Buffer:
    """A tensor: an activation, a graph input, a weight or a constant. ``nbytes``: its bytes (packed weights: given)."""

    name: str
    kind: str  # input | act | weight | const
    shape: tuple[int, ...]
    bits: int
    nbytes: int
    parameter: bool = False  # a model parameter (counted in the parameters; not scales, clip bounds or constants)

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


@dataclass
class Op:
    name: str
    kind: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    weights: tuple[str, ...] = ()
    macs: int = 0  # multiply-accumulates of matrix products (linears, attention); 0 for the rest, as in the DroNet sheet


@dataclass
class Graph:
    buffers: dict[str, Buffer] = field(default_factory=dict)
    ops: list[Op] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)

    def _add(self, b: Buffer) -> str:
        if b.name in self.buffers:
            raise ValueError(f"tensor {b.name!r} defined twice")
        self.buffers[b.name] = b
        return b.name

    def input(self, name: str, shape: tuple[int, ...], bits: int) -> str:
        return self._add(Buffer(name, "input", tuple(shape), bits, _nbytes(shape, bits)))

    def weight(self, name: str, shape: tuple[int, ...], bits: int, nbytes: int | None = None, parameter: bool = True,
               kind: str = "weight") -> str:
        if name in self.buffers:  # a weight read by several operations (e.g. an activation scale): one tensor
            return name
        return self._add(Buffer(name, kind, tuple(shape), bits, _nbytes(shape, bits) if nbytes is None else nbytes, parameter))

    def op(self, name: str, kind: str, inputs: Iterable[str], outputs: Iterable[tuple[str, tuple[int, ...], int]],
           weights: Iterable[str] = (), macs: int = 0) -> list[str]:
        inputs = tuple(inputs)
        for t in inputs:
            if t not in self.buffers or self.buffers[t].kind not in ("input", "act"):
                raise ValueError(f"{name}: input {t!r} is not a tensor computed before it")
        weights = tuple(weights)
        for w in weights:
            if w not in self.buffers or self.buffers[w].kind not in ("weight", "const"):
                raise ValueError(f"{name}: weight {w!r} is not defined")
        outs = [self._add(Buffer(o, "act", tuple(s), b, _nbytes(s, b))) for o, s, b in outputs]
        self.ops.append(Op(name, kind, inputs, tuple(outs), weights, int(macs)))
        return outs

    # -------------------------------------------------------------------------------------------------- liveness
    def analyse(self, weights: str = "layer") -> dict[str, Any]:
        """Per-operation memory (``rows``) and the summary. ``weights``: ``layer`` (an operation holds its own weights:
        DroNet's / DORY's layer-wise allocation) or ``resident`` (every weight always in memory)."""
        if weights not in ("layer", "resident"):
            raise ValueError(f"weights must be layer or resident, got {weights!r}")
        n = len(self.ops)
        first = {k: -1 for k, b in self.buffers.items() if b.kind == "input"}
        last: dict[str, int] = {}
        for i, o in enumerate(self.ops):
            for t in o.outputs:
                first[t] = i
            for t in o.inputs:
                last[t] = i
        for t in self.outputs:
            last[t] = n - 1
        for t in first:  # computed and never read: alive while it is written
            last.setdefault(t, max(first[t], 0))
        nb = {k: b.nbytes for k, b in self.buffers.items()}
        all_weights = sum(b.nbytes for b in self.buffers.values() if b.kind in ("weight", "const"))
        live, rows = 0, []
        starts: dict[int, list[str]] = {}
        ends: dict[int, list[str]] = {}
        for t, i in first.items():
            starts.setdefault(i, []).append(t)
            ends.setdefault(last[t], []).append(t)
        live = sum(nb[t] for t in starts.get(-1, []))
        for i, o in enumerate(self.ops):
            live += sum(nb[t] for t in starts.get(i, []))
            ins = sum(nb[t] for t in dict.fromkeys(o.inputs))
            outs = sum(nb[t] for t in o.outputs)
            w = sum(nb[t] for t in dict.fromkeys(o.weights)) if weights == "layer" else all_weights
            rows.append({"op": o.name, "kind": o.kind, "macs": o.macs, "weight_bytes": w, "input_bytes": ins, "output_bytes": outs,
                         "held_bytes": live - ins - outs, "activation_bytes": live, "allocated_bytes": live + w,
                         "output_shape": "+".join("x".join(map(str, self.buffers[t].shape)) for t in o.outputs)})
            live -= sum(nb[t] for t in ends.get(i, []))
        k = max(range(n), key=lambda j: rows[j]["allocated_bytes"])
        ka = max(range(n), key=lambda j: rows[j]["activation_bytes"])
        return {"rows": rows, "weights_policy": weights,
                "peak_bytes": rows[k]["allocated_bytes"], "peak_op": rows[k]["op"],
                "peak_activation_bytes": rows[ka]["activation_bytes"], "peak_activation_op": rows[ka]["op"],
                "weight_bytes": sum(b.nbytes for b in self.buffers.values() if b.kind == "weight"),
                "constant_bytes": sum(b.nbytes for b in self.buffers.values() if b.kind == "const"),
                "parameters": sum(b.numel for b in self.buffers.values() if b.parameter),
                "complete_allocation_bytes": sum(nb.values()),
                "macs": sum(o.macs for o in self.ops), "operations": n}


def dronet_graph(bypass: bool = True) -> Graph:
    """The networks of the DroNet memory sheet, the method's reference (``tests/test_memory_model.py`` checks every
    number of the sheet; ``scripts/memory_workbook.py`` lays them out next to the students). 8-bit, so a weight's bytes
    are its parameters. ``bypass``: the sheet's first table, DroNet with its ResBlock bypass branches, the camera's
    324 x 244 frame as input; each ResBlock's 1 x 1 bypass conv (Conv3 / 6 / 9) also reads the block's second conv
    output (the sum of the two branches is written by it, as in the sheet, which lists no separate add). Else the
    sheet's second table ("Dory Allocator"): the small network without bypass, 200 x 200 input."""

    def conv(g: Graph, name: str, inputs: list[str], hw: int, ch: int, params: int, macs: int) -> str:
        w = [g.weight(f"{name}.weight", (params,), 8)] if params else []
        return g.op(name, "conv", inputs, [(f"{name}.out", (hw, hw, ch), 8)], w, macs=macs)[0]

    g = Graph()
    if bypass:
        x = g.input("frame", (244, 324), 8)
        c1 = conv(g, "conv1", [x], 100, 32, 800, 8_000_000)
        p = g.op("pooling", "maxpool", [c1], [("pool.out", (50, 50, 32), 8)])[0]
        a = conv(g, "rb1.conv1", [p], 25, 32, 9216, 5_760_000)
        b = conv(g, "rb1.conv2", [a], 25, 32, 9216, 5_760_000)
        r1 = conv(g, "rb1.conv3", [p, b], 25, 32, 1024, 640_000)
        a = conv(g, "rb2.conv4", [r1], 13, 64, 18432, 3_115_008)
        b = conv(g, "rb2.conv5", [a], 13, 64, 36864, 6_230_016)
        r2 = conv(g, "rb2.conv6", [r1, b], 13, 64, 2048, 346_112)
        a = conv(g, "rb3.conv7", [r2], 7, 128, 73728, 3_612_672)
        b = conv(g, "rb3.conv8", [a], 7, 128, 147456, 7_225_344)
        x = conv(g, "rb3.conv9", [r2, b], 7, 128, 8192, 401_408)
        fc = 12544
    else:
        x = g.input("image", (200, 200), 8)
        x = conv(g, "conv1", [x], 100, 4, 100, 1_000_000)
        x = g.op("pooling", "maxpool", [x], [("pool.out", (50, 50, 4), 8)])[0]
        for name, hw, ch, params, macs in [("conv1b", 25, 4, 144, 90_000), ("conv2", 25, 4, 144, 90_000), ("conv4", 13, 8, 288, 48_672),
                                           ("conv5", 13, 8, 576, 97_344), ("conv7", 7, 16, 1152, 56_448), ("conv8", 7, 16, 2304, 112_896)]:
            x = conv(g, name, [x], hw, ch, params, macs)
        fc = 1568
    w = g.weight("fc.weight", (fc,), 8)
    g.outputs = g.op("fc", "linear", [x], [("fc.out", (2,), 8)], [w], macs=fc)
    return g


def _nbytes(shape: Iterable[int], bits: int) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return (n * bits + 7) // 8


# ------------------------------------------------------------------------------------------------------- the student
@dataclass(frozen=True)
class Precision:
    weight_bits: int  # the encoder's 7 linears per layer: 2 / 4 / 8 (Google's packed layout) or 16 (bf16)
    act_bits: int  # their inputs and outputs: 2 / 4 / 8 (static, per tensor) or 16 (floating point, float clip kept)
    float_bits: int = 16  # every other tensor and weight: bf16

    @property
    def name(self) -> str:
        return "fp" if (self.weight_bits, self.act_bits) == (16, 16) else f"w{self.weight_bits}" + ("" if self.act_bits == 16 else f"a{self.act_bits}")

    @property
    def head_bits(self) -> int:  # the student's output head: 8-bit weights in every quantized format (formats.HEAD_BITS)
        return 8 if self.weight_bits < 16 else 16

    @property
    def quantizes_activations(self) -> bool:
        return self.act_bits < 16


def precision(name: str) -> Precision:
    """``fp`` | ``w<b>`` (weight-only: activations 16) | ``w<b>a<c>``, ``b, c`` in {2, 4, 8, 16}."""
    if name == "fp":
        return Precision(16, 16)
    import re

    m = re.fullmatch(r"w(\d+)(?:a(\d+))?", name)
    if not m or int(m.group(1)) not in BITS or (m.group(2) and int(m.group(2)) not in BITS):
        raise ValueError(f"precision must be fp, w<b> or w<b>a<c> with b, c in {BITS}, got {name!r}")
    return Precision(int(m.group(1)), int(m.group(2) or 16))


@dataclass(frozen=True)
class VitSpec:
    """The architecture of a ``gemma4_shrink`` student (read from a built student: :func:`spec_from_student`)."""

    layers: int
    hidden: int
    heads: int
    head_dim: int
    mlp: int
    pos_rows: int  # rows of each of the 2 position tables (x, y)
    patch_dim: int = 768  # 3 x 16 x 16 pixel values per patch
    out_dim: int = 768  # tokens handed to the LM (a head D -> out_dim when D differs)
    pool: int = 3  # pooling kernel: k x k patches per token
    clip: bool = True  # Gemma 4's clipped linears (float clamps around each encoder linear)
    # weight sharing (gemma4_shrink share_every > 1 with share_transform none: weight multiplexing without transforms, or a
    # looped student): layer i computes with the attention / MLP weights of layer shared[i] (stored once); its four
    # residual-stream RMSNorms are its own. None: every layer has its own weights.
    shared: tuple[int, ...] | None = None

    @property
    def has_head(self) -> bool:
        return self.hidden != self.out_dim

    def weights_of(self, i: int) -> int:
        """The layer whose attention / MLP weights layer ``i`` computes with."""
        return i if self.shared is None else self.shared[i]


def spec_from_vision_config(cfg: Any, out_dim: int | None = None) -> VitSpec:
    """The :class:`VitSpec` of a Gemma 4 vision config (a teacher's tower: ``out_dim`` = its width, no head)."""
    if getattr(cfg, "standardize", False):
        raise ValueError("Gemma 4 vision with standardize=True is not modelled (the study's towers have standardize=False)")
    if cfg.num_key_value_heads != cfg.num_attention_heads:
        raise ValueError("grouped key / value heads are not modelled (Gemma 4's vision tower has none)")
    return VitSpec(layers=cfg.num_hidden_layers, hidden=cfg.hidden_size, heads=cfg.num_attention_heads, head_dim=cfg.head_dim,
                   mlp=cfg.intermediate_size, pos_rows=cfg.position_embedding_size, patch_dim=3 * cfg.patch_size**2,
                   out_dim=cfg.hidden_size if out_dim is None else int(out_dim), pool=cfg.pooling_kernel_size, clip=bool(cfg.use_clipped_linears))


def spec_from_student(student: Any) -> VitSpec:
    """The :class:`VitSpec` of a built ``gemma4_shrink`` student (floating point or quantized), read from its modules;
    checks what the graph assumes (shared weights without per-layer transforms, no standardisation, as many key /
    value heads as query heads). Shared attention / MLP weights are read from the modules themselves."""
    cfg = student.config
    shared = None
    if getattr(student, "share_every", 1) != 1:
        if getattr(student, "share_transform", "none") != "none":
            raise ValueError("the memory model has no per-layer transforms of shared layers (share_transform: none)")
        layers = student.encoder.encoder.layers
        first = {}
        shared = tuple(first.setdefault((id(m.self_attn), id(m.mlp)), i) for i, m in enumerate(layers))
        if any(layers[i].self_attn is not layers[j].self_attn or layers[i].mlp is not layers[j].mlp for i, j in enumerate(shared)):
            raise ValueError("attention and MLP are shared together in the modelled students")
    pe = student.encoder.patch_embedder
    table = pe.position_embedding_table
    if tuple(table.shape) != (2, table.shape[1], cfg.hidden_size):
        raise ValueError(f"unexpected position table {tuple(table.shape)}")
    head = getattr(student, "head", None)
    out_dim = head.out_features if head is not None and hasattr(head, "out_features") else cfg.hidden_size
    spec = spec_from_vision_config(cfg, out_dim)
    if (spec.pos_rows, spec.patch_dim) != (int(table.shape[1]), pe.input_proj.in_features):
        raise ValueError("the student's patch embedder does not match its config")
    if shared is not None and shared != tuple(range(spec.layers)):
        spec = replace(spec, shared=shared)
    return spec


def spec_from_config(config: dict[str, Any]) -> VitSpec:
    """The :class:`VitSpec` of an export's ``student_config.json`` (a ``gemma4_shrink`` student): the student built on
    the meta device (its architecture; no weights, nothing downloaded but the teacher's config)."""
    import logging

    import torch

    from onboard_vlm.registry import build_student

    if config.get("name") != "gemma4_shrink":
        raise ValueError(f"the memory model is defined for gemma4_shrink students, got {config.get('name')!r}")
    cfg = {**config, "quant": "none", "init": "random", "load_teacher_weights": False, "grad_checkpointing": False}
    level = logging.root.manager.disable
    logging.disable(logging.INFO)  # an architecture, not a student being used: no log line
    try:
        with torch.device("meta"):
            return spec_from_student(build_student(cfg))
    finally:
        logging.disable(level)


def teacher_spec(config: dict[str, Any]) -> VitSpec:
    """The :class:`VitSpec` of the teacher's vision tower of a ``gemma4_shrink`` student's config."""
    from onboard_vlm.students.gemma4_shrink import teacher_vision_config

    return spec_from_vision_config(teacher_vision_config(config.get("model_id", "google/gemma-4-E2B-it"), config.get("revision"),
                                                         config.get("tiny")))


def _linear(g: Graph, name: str, x: str, rows: int, fin: int, fout: int, bits: int, p: Precision, clip: bool,
            quant_out: bool = True, wname: str | None = None) -> str:
    """One linear of the student and the operations around it; returns the tensor the next operation reads.
    Weights as stored: ``b < 16``: Google's layout (packed integers, fp32 scale per output channel, fp32 input and
    output activation scales, 0 when not quantized); 16: bf16. ``clip`` (a Gemma 4 clipped linear): its float clamps,
    kept when activations are floating point (4 bf16 bounds). ``wname``: the module whose weights it computes with
    (shared weights: another layer's; default ``name``)."""
    f, a = p.float_bits, p.act_bits
    wn = wname or name
    W = [g.weight(f"{wn}.weight", (fout, fin), bits, nbytes=fout * ((fin * bits + 7) // 8))]
    s_in = s_out = None
    if bits < 16:
        W.append(g.weight(f"{wn}.weight_scale", (fout, 1), 32, parameter=False))
    if bits < 16 or p.quantizes_activations:  # Google's layout stores both activation scales (0 = not quantized)
        s_in = g.weight(f"{wn}.input_activation_scale", (), 32, parameter=False)
        s_out = g.weight(f"{wn}.output_activation_scale", (), 32, parameter=False)
        W += [s_in, s_out]
    cur = x
    if p.quantizes_activations:
        (cur,) = g.op(f"{name}.quantize_in", "quantize", [x], [(f"{name}.in_q", (rows, fin), a)], [s_in])
    elif clip:
        bounds = [g.weight(f"{wn}.input_min", (), f, parameter=False), g.weight(f"{wn}.input_max", (), f, parameter=False)]
        (cur,) = g.op(f"{name}.clip_in", "clamp", [x], [(f"{name}.in_clipped", (rows, fin), f)], bounds)
    q_out = p.quantizes_activations and quant_out
    (y,) = g.op(name, "linear", [cur], [(f"{name}.out", (rows, fout), a if q_out else f)], W, macs=rows * fin * fout)
    if q_out:
        (y,) = g.op(f"{name}.dequantize_out", "dequantize", [y], [(f"{name}.out_f", (rows, fout), f)], [s_out])
    elif clip and not p.quantizes_activations:
        bounds = [g.weight(f"{wn}.output_min", (), f, parameter=False), g.weight(f"{wn}.output_max", (), f, parameter=False)]
        (y,) = g.op(f"{name}.clip_out", "clamp", [y], [(f"{name}.out_clipped", (rows, fout), f)], bounds)
    return y


def _rmsnorm(g: Graph, name: str, x: str, shape: tuple[int, ...], dim: int, scale: bool, f: int, wname: str | None = None) -> str:
    w = [g.weight(f"{wname or name}.weight", (dim,), f)] if scale else []
    return g.op(name, "rmsnorm", [x], [(f"{name}.out", shape, f)], w)[0]


def vit_graph(spec: VitSpec, prec: Precision | str, n_patches: int, attention: str = "unfused") -> Graph:
    """Every operation of the student on one unpadded image of ``n_patches`` patches, in the order transformers' Gemma 4
    vision code runs them (module docstring; ``docs/memory.md``)."""
    p = precision(prec) if isinstance(prec, str) else prec
    if attention not in ATTENTION:
        raise ValueError(f"attention must be one of {ATTENTION}, got {attention!r}")
    N, D, H, hd, F = n_patches, spec.hidden, spec.heads, spec.head_dim, spec.mlp
    k2 = spec.pool**2
    if N % k2:
        raise ValueError(f"{N} patches do not pool by {spec.pool} x {spec.pool}")
    T, f, P = N // k2, p.float_bits, spec.pos_rows
    if H * hd != D:
        raise ValueError(f"heads {H} x head_dim {hd} != hidden {D}")
    g = Graph()
    # inputs: the patches as the student receives them (16-bit floats, 3 x 16 x 16 values each) and their (x, y)
    # positions (int64, Gemma 4's processor); read by the position lookups, the RoPE tables and the pooling
    g.input("pixels", (N, spec.patch_dim), f)
    g.input("positions", (N, 2), 64)
    # patch embedder: 2 x - 1, the patch projection (floating point in Google's format), the two position lookups
    (x,) = g.op("patch_embedder.rescale", "elementwise", ["pixels"], [("pixels_rescaled", (N, spec.patch_dim), f)])
    w = g.weight("patch_embedder.input_proj.weight", (D, spec.patch_dim), f)
    (e,) = g.op("patch_embedder.input_proj", "linear", [x], [("patch_embeddings", (N, D), f)], [w], macs=N * spec.patch_dim * D)
    tx = g.weight("patch_embedder.position_embedding_table[x]", (P, D), f)
    ty = g.weight("patch_embedder.position_embedding_table[y]", (P, D), f)
    (px,) = g.op("patch_embedder.position_x", "gather", ["positions"], [("position_x", (N, D), f)], [tx])
    (py,) = g.op("patch_embedder.position_y", "gather", ["positions"], [("position_y", (N, D), f)], [ty])
    (pe,) = g.op("patch_embedder.position_add", "add", [px, py], [("position_embeddings", (N, D), f)])
    (h,) = g.op("patch_embedder.add", "add", [e, pe], [("hidden.0", (N, D), f)])
    # RoPE tables, once for all layers (encoder.rotary_emb): cos and sin [N, head_dim], alive until the last layer
    inv = g.weight("rotary_emb.inv_freq", (hd // 4,), 32, parameter=False, kind="const")
    (cos,) = g.op("rotary_emb.cos", "rope_table", ["positions"], [("rope_cos", (N, hd), f)], [inv])
    (sin,) = g.op("rotary_emb.sin", "rope_table", ["positions"], [("rope_sin", (N, hd), f)], [inv])
    clip = spec.clip
    for i in range(spec.layers):
        L = f"layers.{i}"
        S = f"layers.{spec.weights_of(i)}"  # attention (q / k / v norms included) and MLP weights: shared ones once
        residual = h
        n1 = _rmsnorm(g, f"{L}.input_layernorm", h, (N, D), D, True, f)
        heads = {}
        for t in ("q", "k", "v"):  # transformers' order: q (proj, norm, RoPE), then k, then v
            y = _linear(g, f"{L}.self_attn.{t}_proj", n1, N, D, H * hd, p.weight_bits, p, clip, wname=f"{S}.self_attn.{t}_proj")
            y = _rmsnorm(g, f"{L}.self_attn.{t}_norm", y, (N, H, hd), hd, t != "v", f, wname=f"{S}.self_attn.{t}_norm")  # v_norm: no scale
            if t != "v":
                (y,) = g.op(f"{L}.self_attn.{t}_rope", "rope", [y, cos, sin], [(f"{L}.self_attn.{t}_rotated", (N, H, hd), f)])
            heads[t] = y
        q, kk, v = heads["q"], heads["k"], heads["v"]
        if attention == "unfused":
            (s,) = g.op(f"{L}.self_attn.scores", "matmul", [q, kk], [(f"{L}.self_attn.scores", (H, N, N), f)], macs=H * N * N * hd)
            (pr,) = g.op(f"{L}.self_attn.softmax", "softmax", [s], [(f"{L}.self_attn.probs", (H, N, N), f)])
            (c,) = g.op(f"{L}.self_attn.context", "matmul", [pr, v], [(f"{L}.self_attn.context", (N, H * hd), f)], macs=H * N * N * hd)
        elif attention == "per_head":
            parts = []
            for j in range(H):
                (s,) = g.op(f"{L}.self_attn.scores.h{j}", "matmul", [q, kk], [(f"{L}.self_attn.scores.h{j}", (N, N), f)], macs=N * N * hd)
                (pr,) = g.op(f"{L}.self_attn.softmax.h{j}", "softmax", [s], [(f"{L}.self_attn.probs.h{j}", (N, N), f)])
                parts += g.op(f"{L}.self_attn.context.h{j}", "matmul", [pr, v], [(f"{L}.self_attn.context.h{j}", (N, hd), f)], macs=N * N * hd)
            (c,) = g.op(f"{L}.self_attn.concat_heads", "concat", parts, [(f"{L}.self_attn.context", (N, H * hd), f)])
        else:
            (c,) = g.op(f"{L}.self_attn.attention", "attention", [q, kk, v], [(f"{L}.self_attn.context", (N, H * hd), f)], macs=2 * H * N * N * hd)
        o = _linear(g, f"{L}.self_attn.o_proj", c, N, H * hd, D, p.weight_bits, p, clip, wname=f"{S}.self_attn.o_proj")
        o = _rmsnorm(g, f"{L}.post_attention_layernorm", o, (N, D), D, True, f)
        (h,) = g.op(f"{L}.attention_residual_add", "add", [residual, o], [(f"{L}.hidden_mid", (N, D), f)])
        residual = h
        n2 = _rmsnorm(g, f"{L}.pre_feedforward_layernorm", h, (N, D), D, True, f)
        gate = _linear(g, f"{L}.mlp.gate_proj", n2, N, D, F, p.weight_bits, p, clip, wname=f"{S}.mlp.gate_proj")
        (act,) = g.op(f"{L}.mlp.gelu", "elementwise", [gate], [(f"{L}.mlp.gelu", (N, F), f)])
        up = _linear(g, f"{L}.mlp.up_proj", n2, N, D, F, p.weight_bits, p, clip, wname=f"{S}.mlp.up_proj")
        (m,) = g.op(f"{L}.mlp.gate_x_up", "elementwise", [act, up], [(f"{L}.mlp.product", (N, F), f)])
        d = _linear(g, f"{L}.mlp.down_proj", m, N, F, D, p.weight_bits, p, clip, wname=f"{S}.mlp.down_proj")
        d = _rmsnorm(g, f"{L}.post_feedforward_layernorm", d, (N, D), D, True, f)
        (h,) = g.op(f"{L}.mlp_residual_add", "add", [residual, d], [(f"hidden.{i + 1}", (N, D), f)])
    # pooler: average of k x k patches by position (written in the working dtype), then x sqrt(D) in fp32 (transformers
    # scales and returns fp32), cast back to the working dtype by Gemma4VisionModel
    (pooled,) = g.op("pooler.average", "avgpool", [h, "positions"], [("pooled", (T, D), f)])
    (out,) = g.op("pooler.scale", "elementwise", [pooled], [("pooled_scaled", (T, D), 32)])
    if f != 32:
        (out,) = g.op("pooler.cast", "cast", [out], [("vision_tokens", (T, D), f)])
    if spec.has_head:  # the student's head D -> out_dim (8-bit weights when quantized; its output stays floating point)
        out = _linear(g, "head", out, T, D, spec.out_dim, p.head_bits, p, clip=False, quant_out=False)
    g.outputs = [out]
    return g


def student_memory(spec: VitSpec, prec: Precision | str, n_patches: int, attention: str = "unfused", weights: str = "layer") -> dict[str, Any]:
    """:meth:`Graph.analyse` of :func:`vit_graph`, with what was modelled."""
    p = precision(prec) if isinstance(prec, str) else prec
    r = vit_graph(spec, p, n_patches, attention).analyse(weights)
    r.update({"precision": p.name, "weight_bits": p.weight_bits, "act_bits": p.act_bits, "attention": attention, "patches": n_patches,
              "tokens": n_patches // spec.pool**2, "spec": spec.__dict__})
    return r


def max_patches(budget: int, max_aspect: float = 4.0) -> int:
    """The most patches an image of the input domain has at ``budget`` tokens (the worst case of the peak)."""
    from onboard_vlm.geometry import PATCH_SIZE, InputDomain

    return max(h * w // PATCH_SIZE**2 for h, w in InputDomain(budgets=(budget,), max_aspect=max_aspect).shapes())
