"""The peak-memory calculation of one student as an Excel workbook: every operation, tensor and weight of the memory
model's graph (``onboard_vlm/memory_model.py``, ``docs/memory.md``), unquantized (BF16) and in a quantized format, with
the DroNet sheet's networks computed by the same formulas.

Every number the method uses is an Excel formula of the inputs on the README sheet (patches, width, head_dim, bits, ...):
a tensor's bytes from its dimensions and bits, when it is alive from the operations that write and read it, and each
operation's inputs, outputs, held tensors, weights and allocated bytes from those. The list of operations is the
student's forward at its depth (``--layers``) and attention (``--attention``: unfused, as the model writes it, or fused):
change the width, the patches or the bits on the README and every sheet recomputes; another depth or attention needs a
new workbook. Next to each computed value, greyed: the memory model's own (Python), and whether they match.

    python scripts/memory_workbook.py                                     # 16 x 384, BF16 and W8A8, 280 tokens -> $ONBOARD_VLM_OUT/tables/memory_16x384_w8a8.xlsx
    python scripts/memory_workbook.py --layers 12 --width 512 --precision w4a8 --out /tmp/m.xlsx

The workbook is written without computed values (openpyxl): Excel computes them when it opens the file; LibreOffice
when told to recalculate (Data > Calculate > Recalculate Hard).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from openpyxl import Workbook  # noqa: E402
from openpyxl.formatting.rule import FormulaRule  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from openpyxl.workbook.defined_name import DefinedName  # noqa: E402

MIB = 2**20
FONT = "Arial"
BLUE, GREEN, GREY = "0000FF", "008000", "808080"
HEAD_FILL = PatternFill("solid", fgColor="D9D9D9")
SECTION_FILL = PatternFill("solid", fgColor="DDEBF7")
BAD_FILL = PatternFill("solid", fgColor="F4CCCC")

# The probe: the graph built again with sizes that are all different, so that each dimension of each tensor names the
# input it is (patches, width, ...). Distinct from each other, from 1 and 2 (literal dimensions) and from each other's
# quarters; head_dim divisible by 4 (RoPE).
PROBE = {"tokens": 101, "width": 364, "heads": 7, "head_dim": 52, "mlp_width": 1009, "pos_rows": 10007, "patch_dim": 771, "out_dim": 773}
PROBE_BITS = {2: "quant_act_bits", 4: "quant_weight_bits", 8: "quant_head_bits", 16: "float_bits", 32: "float32_bits", 64: "index_bits"}


def flag_false(ws, rng: str) -> None:
    """Fills red the cells of ``rng`` that hold FALSE (a failed check; blanks stay white)."""
    top = rng.split(":")[0]
    ws.conditional_formatting.add(rng, FormulaRule(formula=[f"AND(ISLOGICAL({top}),{top}=FALSE)"], fill=BAD_FILL))


def font(color: str | None = None, bold: bool = False, italic: bool = False, size: int = 10) -> Font:
    return Font(name=FONT, size=size, bold=bold, italic=italic, color=color)


# ------------------------------------------------------------------------------------------------- the graph's cells
def symbolic(spec, prec, n_patches: int, attention: str):
    """The graph and, for every tensor and operation, its dimensions, bits and multiply-accumulates as Excel
    expressions of the README's names, checked against the graph at the probe sizes and at the real ones."""
    from onboard_vlm import memory_model as mm

    p = mm.precision(prec) if isinstance(prec, str) else prec
    if attention not in ("unfused", "fused"):
        raise ValueError(f"attention {attention!r}: the workbook has unfused or fused attention (per_head's operations depend on the "
                         "number of heads)")
    g = mm.vit_graph(spec, p, n_patches, attention)
    pool2 = spec.pool**2
    probe_spec = replace(spec, hidden=PROBE["width"], heads=PROBE["heads"], head_dim=PROBE["head_dim"], mlp=PROBE["mlp_width"],
                         pos_rows=PROBE["pos_rows"], patch_dim=PROBE["patch_dim"],
                         out_dim=PROBE["out_dim"] if spec.has_head else PROBE["width"])
    probe_prec = mm.Precision(4 if p.weight_bits < 16 else 16, 2 if p.act_bits < 16 else 16)
    pg = mm.vit_graph(probe_spec, probe_prec, PROBE["tokens"] * pool2, attention)
    if list(pg.buffers) != list(g.buffers) or [o.name for o in pg.ops] != [o.name for o in g.ops]:
        raise AssertionError("the probe graph differs from the student's")
    dims = {PROBE["tokens"] * pool2: "patches", PROBE["head_dim"] // 4: "head_dim/4", 1: 1, 2: 2}
    dims.update({v: k for k, v in PROBE.items()})
    if len(dims) != len(PROBE) + 4:
        raise AssertionError("probe sizes collide")
    real = {"patches": n_patches, "pool": spec.pool, "tokens": n_patches // pool2, "width": spec.hidden, "heads": spec.heads,
            "head_dim": spec.head_dim, "mlp_width": spec.mlp, "pos_rows": spec.pos_rows, "patch_dim": spec.patch_dim, "out_dim": spec.out_dim,
            "quant_weight_bits": p.weight_bits, "quant_act_bits": p.act_bits, "quant_head_bits": p.head_bits, "float_bits": p.float_bits,
            "float32_bits": 32, "index_bits": 64}
    probe = {**real, "patches": PROBE["tokens"] * pool2, "tokens": PROBE["tokens"], **{k: v for k, v in PROBE.items() if k != "tokens"},
             "out_dim": probe_spec.out_dim, "quant_weight_bits": 4, "quant_act_bits": 2, "quant_head_bits": 8}

    def value(expr, env):
        return expr if isinstance(expr, int) else eval(expr.replace("^", "**"), {}, dict(env))  # names and + - * / only

    packed = {o.weights[0] for o in g.ops if o.kind == "linear" and o.name != "patch_embedder.input_proj"}  # memory_model._linear
    tensors = []
    for name, b in g.buffers.items():
        pb = pg.buffers[name]
        try:
            d = [dims[x] for x in pb.shape]
            bits = PROBE_BITS[pb.bits]
        except KeyError as e:
            raise AssertionError(f"{name}: no input has the probe size {e}") from None
        by_row = name in packed
        for env, buf in ((real, b), (probe, pb)):
            shape = [value(x, env) for x in d]
            n = 1
            for x in shape:
                n *= x
            nb = shape[0] * ((shape[1] * env[bits] + 7) // 8) if by_row else (n * env[bits] + 7) // 8
            if tuple(shape) != buf.shape or env[bits] != buf.bits or nb != buf.nbytes:
                raise AssertionError(f"{name}: the expressions give {shape}, {env[bits]} bits, {nb} B; the graph {buf}")
        tensors.append({"name": name, "kind": b.kind, "dims": [x if isinstance(x, int) else "=" + x for x in d], "bits": "=" + bits,
                        "by_row": by_row, "parameter": b.parameter, "output": name in g.outputs, "nbytes": b.nbytes})
    ops = []
    for o, po in zip(g.ops, pg.ops):
        if o.kind == "linear":
            (rows, fin), fout = pg.buffers[po.inputs[0]].shape, pg.buffers[po.weights[0]].shape[0]
            macs = f"{dims[rows]}*{dims[fin]}*{dims[fout]}"
        elif o.kind in ("matmul", "attention"):
            macs = {"unfused": "heads*patches*patches*head_dim", "fused": "2*heads*patches*patches*head_dim"}[attention]
        else:
            macs = 0
        if value(macs, real) != o.macs or value(macs, probe) != po.macs:
            raise AssertionError(f"{o.name}: MACs {macs} != {o.macs}")
        ops.append({"op": o, "macs": macs if isinstance(macs, int) else "=" + macs})
    return g, tensors, ops


def literal(g):
    """A graph whose sizes are its own (the DroNet sheet's networks): literal dimensions, 8-bit."""
    tensors = [{"name": k, "kind": b.kind, "dims": list(b.shape), "bits": "=dronet_bits", "by_row": False, "parameter": b.parameter,
                "output": k in g.outputs, "nbytes": b.nbytes} for k, b in g.buffers.items()]
    if any(b.bits != 8 for b in g.buffers.values()):
        raise AssertionError("the DroNet networks are 8-bit")
    return g, tensors, [{"op": o, "macs": o.macs} for o in g.ops]


def block(op_name: str) -> str:
    if op_name.startswith("layers."):
        return "layer " + op_name.split(".")[1]
    for prefix, label in (("patch_embedder", "patch embedder"), ("rotary_emb", "RoPE tables"), ("pooler", "pooler"), ("head", "head"),
                          ("rb1", "ResBlock1"), ("rb2", "ResBlock2"), ("rb3", "ResBlock3")):
        if op_name.startswith(prefix):
            return label
    return ""


# ------------------------------------------------------------------------------------------------------- the writer
class Sheet:
    """A worksheet with column widths that grow to what its blocks need."""

    def __init__(self, ws):
        self.ws, self.widths = ws, {}

    def width(self, col: int, w: float) -> None:
        self.widths[col] = max(self.widths.get(col, 0), w)
        self.ws.column_dimensions[get_column_letter(col)].width = self.widths[col]

    def put(self, row: int, col: int, v, fmt: str | None = None, f: Font | None = None, fill=None, wrap: bool = False):
        c = self.ws.cell(row=row, column=col, value=v)
        c.font = f or font()
        if fmt:
            c.number_format = fmt
        if fill:
            c.fill = fill
        if wrap:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        return c

    def header(self, row: int, col: int, labels: list[str]) -> None:
        for j, h in enumerate(labels):
            self.put(row, col + j, h, f=font(bold=True), fill=HEAD_FILL, wrap=True)
        self.ws.row_dimensions[row].height = 42


def ref(sheet: Sheet, col: int, r0: int, r1: int) -> str:
    c = get_column_letter(col)
    return f"'{sheet.ws.title}'!${c}${r0}:${c}${r1}"


def cell(sheet: Sheet, row: int, col: int) -> str:
    return f"'{sheet.ws.title}'!${get_column_letter(col)}${row}"


INT, MIBF = "#,##0", "#,##0.00"
T_COLS = ["Tensor", "Kind", "Shape", "Dim 1", "Dim 2", "Dim 3", "Elements", "Bits", "Stored", "Bytes", "Parameter", "Graph output",
          "Written by op #", "Readers", "Last read by op #", "Bytes alive at the peak op", "memory_model.py bytes", "Match"]
IO_COLS = ["Op #", "Op", "Role", "Tensor", "Bytes"]
OP_COLS = ["#", "Op", "Kind", "Block", "Reads", "Writes", "Weights read", "Output shape", "MACs", "Inputs (B)", "Outputs (B)",
           "Live activations (B)", "Held (B)", "Weights (B)", "Allocated (B)", "Allocated (MiB)", "Allocated, resident weights (B)",
           "memory_model.py inputs", "memory_model.py outputs", "memory_model.py held", "memory_model.py weights", "memory_model.py allocated", "Match"]
SUMMARY_ROWS = ["Operations", "Peak allocated (B): DroNet / DORY, layer-wise weights", "  at op", "  op #",
                "Peak activations (B): inputs + outputs + held", "  at op", "Weights (B): parameters, scales, clip bounds",
                "Constants (B): the students' RoPE inverse frequencies", "All weights + constants (B)", "Resident peak (B): all weights + peak activations",
                "Parameters", "MACs", "Complete allocation (B): every tensor and weight its own buffer",
                "Check: tensors alive at the peak op + its weights = peak (B)", "Operations matching memory_model.py",
                "Tensors matching memory_model.py"]


def write_graph(title: str, subtitle: str, g, tensors, ops, op_sheet: Sheet, t_sheet: Sheet, io_sheet: Sheet, op_top: int, t_top: int,
                io_top: int, reference: dict | None = None) -> dict:
    """Writes one graph: its operations (with a summary), its tensors and the tensors each operation reads and writes.
    ``reference``: the DroNet sheet's own numbers (labels, per-layer values and totals). Returns the summary cells."""
    S = op_sheet
    lay, res = g.analyse("layer"), g.analyse("resident")
    n_ops, n_t = len(ops), len(tensors)
    io_rows = [(i + 1, o["op"].name, role, t) for i, o in enumerate(ops)
               for role, ts in (("in", o["op"].inputs), ("out", o["op"].outputs), ("weight", o["op"].weights)) for t in ts]
    for o in ops:
        if len(set(o["op"].inputs)) != len(o["op"].inputs) or len(set(o["op"].weights)) != len(o["op"].weights) or len(o["op"].outputs) != 1:
            raise AssertionError(f"{o['op'].name}: a tensor read twice or several outputs (the sheet sums each once)")
    # row ranges
    s0 = op_top + 3  # summary rows start (title, subtitle, header)
    h_op = s0 + len(SUMMARY_ROWS) + 2
    o0, o1 = h_op + 1, h_op + n_ops
    h_t = t_top + 2
    t0, t1 = h_t + 1, h_t + n_t
    h_io = io_top + 2
    i0, i1 = h_io + 1, h_io + len(io_rows)
    T = lambda c: ref(t_sheet, c, t0, t1)  # noqa: E731
    IO = lambda c: ref(io_sheet, c, i0, i1)  # noqa: E731
    OP = lambda c: f"${get_column_letter(c)}${o0}:${get_column_letter(c)}${o1}"  # noqa: E731
    sc = lambda k: f"$C${s0 + k}"  # noqa: E731  summary value cell (same sheet)

    # ---- tensors
    t_sheet.put(t_top, 1, f"{title}: tensors and weights", f=font(bold=True, size=12))
    t_sheet.put(t_top + 1, 1, "One row per tensor (kind act: written by an operation; input: the graph's inputs) and per weight (weight, const). "
                "Bytes = ceil(elements x bits / 8); a packed linear weight row by row: rows x ceil(columns x bits / 8). Alive from "
                "'Written by op #' (inputs: 0) to 'Last read by op #' (the graph output: the last op; never read: while written).", f=font(italic=True))
    t_sheet.header(h_t, 1, T_COLS)
    for j, w in enumerate([52, 7, 20, 9, 9, 9, 13, 9, 9, 13, 10, 9, 10, 8, 10, 14, 14, 7]):
        t_sheet.width(j + 1, w)
    peak_no = cell(S, s0 + 3, 3)
    for k, t in enumerate(tensors):
        r = t0 + k
        put = lambda c, v, r=r, **kw: t_sheet.put(r, c, v, **kw)  # noqa: E731
        put(1, t["name"])
        put(2, t["kind"])
        put(3, f'=IF(D{r}="","scalar",D{r}&IF(E{r}="",""," x "&E{r})&IF(F{r}="",""," x "&F{r}))')
        for j, d in enumerate(t["dims"]):
            put(4 + j, d, fmt=INT, f=font(BLUE) if isinstance(d, int) else None)
        put(7, f"=IF(COUNT(D{r}:F{r})=0,1,PRODUCT(D{r}:F{r}))", fmt=INT)
        put(8, t["bits"])
        put(9, "by row" if t["by_row"] else "")
        put(10, f'=IF(I{r}="by row",D{r}*INT((E{r}*H{r}+7)/8),INT((G{r}*H{r}+7)/8))', fmt=INT)
        put(11, "yes" if t["parameter"] else "")
        put(12, "yes" if t["output"] else "")
        put(13, f'=IF(B{r}="input",0,IF(B{r}="act",_xlfn.MINIFS({IO(1)},{IO(4)},A{r},{IO(3)},"out"),""))')
        put(14, f'=COUNTIFS({IO(4)},A{r},{IO(3)},IF(OR(B{r}="weight",B{r}="const"),"weight","in"))')
        put(15, f'=IF(M{r}="","",IF(L{r}="yes",{cell(S, s0, 3)},IF(N{r}=0,MAX(M{r},1),_xlfn.MAXIFS({IO(1)},{IO(4)},A{r},{IO(3)},"in"))))')
        put(16, f'=IF(M{r}="",0,IF(AND(M{r}<={peak_no},O{r}>={peak_no}),J{r},0))', fmt=INT)
        put(17, t["nbytes"], fmt=INT, f=font(GREY, italic=True))
        put(18, f"=J{r}=Q{r}")
    flag_false(t_sheet.ws, f"R{t0}:R{t1}")
    t_sheet.ws.freeze_panes = t_sheet.ws.cell(row=t0, column=2)

    # ---- op IO
    io_sheet.put(io_top, 1, f"{title}: what each operation reads and writes", f=font(bold=True, size=12))
    io_sheet.put(io_top + 1, 1, "One row per (operation, tensor): role in = an input it reads, out = the tensor it writes, weight = a weight "
                 "it reads. Bytes: the tensor's, from the tensors sheet.", f=font(italic=True))
    io_sheet.header(h_io, 1, IO_COLS)
    for j, w in enumerate([7, 44, 8, 52, 13]):
        io_sheet.width(j + 1, w)
    for k, (i, op, role, t) in enumerate(io_rows):
        r = i0 + k
        io_sheet.put(r, 1, i)
        io_sheet.put(r, 2, op)
        io_sheet.put(r, 3, role)
        io_sheet.put(r, 4, t)
        io_sheet.put(r, 5, f"=INDEX({T(10)},MATCH(D{r},{T(1)},0))", fmt=INT)
    io_sheet.ws.freeze_panes = io_sheet.ws.cell(row=i0, column=1)

    # ---- operations
    S.put(op_top, 1, title, f=font(bold=True, size=12))
    S.put(op_top + 1, 1, subtitle, f=font(italic=True))
    S.header(s0 - 1, 2, ["Quantity", "Value", "MiB", "memory_model.py", "Match"] + (["DroNet sheet", "Match"] if reference else []))
    S.ws.row_dimensions[s0 - 1].height = 15
    w_all = f"{sc(8)}"
    peak, peak_act = sc(1), sc(4)
    formulas = [f"=COUNT({OP(1)})", f"=MAX({OP(15)})", f"=INDEX({OP(2)},MATCH({peak},{OP(15)},0))", f"=INDEX({OP(1)},MATCH({peak},{OP(15)},0))",
                f"=MAX({OP(12)})", f"=INDEX({OP(2)},MATCH({peak_act},{OP(12)},0))", f'=SUMIFS({T(10)},{T(2)},"weight")',
                f'=SUMIFS({T(10)},{T(2)},"const")', f"={sc(6)}+{sc(7)}", f"=MAX({OP(17)})", f'=SUMIFS({T(7)},{T(11)},"yes")', f"=SUM({OP(9)})",
                f"=SUM({T(10)})", f"=SUM({T(16)})+INDEX({OP(14)},{sc(3)})", f"=COUNTIF({OP(23)},TRUE)", f"=COUNTIF({T(18)},TRUE)"]
    code = [n_ops, lay["peak_bytes"], lay["peak_op"], [o.name for o in g.ops].index(lay["peak_op"]) + 1, lay["peak_activation_bytes"],
            lay["peak_activation_op"], lay["weight_bytes"], lay["constant_bytes"], lay["weight_bytes"] + lay["constant_bytes"], res["peak_bytes"],
            lay["parameters"], lay["macs"], lay["complete_allocation_bytes"], lay["peak_bytes"], n_ops, n_t]
    mib_rows = {1, 4, 6, 7, 8, 9, 12, 13}
    for k, (label, f, c) in enumerate(zip(SUMMARY_ROWS, formulas, code)):
        r = s0 + k
        S.put(r, 2, label)
        S.put(r, 3, f, fmt=None if isinstance(c, str) else INT)
        if k in mib_rows:
            S.put(r, 4, f"=C{r}/2^20", fmt=MIBF)
        S.put(r, 5, c, fmt=None if isinstance(c, str) else INT, f=font(GREY, italic=True))
        S.put(r, 6, f"=C{r}=E{r}")
        if reference and k in reference["summary"]:
            S.put(r, 7, reference["summary"][k], fmt=INT, f=font(GREY, italic=True))
            S.put(r, 8, f"=C{r}=G{r}")
    flag_false(S.ws, f"F{s0}:F{s0 + len(SUMMARY_ROWS) - 1}")
    if reference:
        flag_false(S.ws, f"H{s0}:H{s0 + len(SUMMARY_ROWS) - 1}")
    cols = OP_COLS + (["DroNet sheet column", "Sheet: N. Params", "Sheet: MAC", "Sheet: Input Memory (B)", "Sheet: Output Memory (B)",
                       "Sheet: Input, output, weights size (B)", "Match"] if reference else [])
    S.header(h_op, 1, cols)
    for j, w in enumerate([6, 44, 11, 15, 40, 34, 40, 18, 16, 13, 13, 13, 13, 13, 13, 11, 14, 13, 13, 13, 13, 13, 7, 18, 11, 12, 13, 13, 15, 7]):
        if j < len(cols):
            S.width(j + 1, w)
    for k, o in enumerate(ops):
        op, row = o["op"], lay["rows"][k]
        r = o0 + k
        put = lambda c, v, r=r, **kw: S.put(r, c, v, **kw)  # noqa: E731
        put(1, k + 1)
        put(2, op.name)
        put(3, op.kind)
        put(4, block(op.name))
        put(5, ", ".join(op.inputs))
        put(6, ", ".join(op.outputs))
        put(7, ", ".join(op.weights))
        put(8, f'=INDEX({T(3)},MATCH("{op.outputs[0]}",{T(1)},0))')
        put(9, o["macs"], fmt=INT, f=font(BLUE) if isinstance(o["macs"], int) and o["macs"] else None)
        put(10, f'=SUMIFS({IO(5)},{IO(1)},A{r},{IO(3)},"in")', fmt=INT)
        put(11, f'=SUMIFS({IO(5)},{IO(1)},A{r},{IO(3)},"out")', fmt=INT)
        put(12, f'=SUMIFS({T(10)},{T(13)},"<="&A{r},{T(15)},">="&A{r})', fmt=INT)
        put(13, f"=L{r}-J{r}-K{r}", fmt=INT)
        put(14, f'=SUMIFS({IO(5)},{IO(1)},A{r},{IO(3)},"weight")', fmt=INT)
        put(15, f"=L{r}+N{r}", fmt=INT)
        put(16, f"=O{r}/2^20", fmt=MIBF)
        put(17, f"=L{r}+{w_all}", fmt=INT)
        for j, key in enumerate(("input_bytes", "output_bytes", "held_bytes", "weight_bytes", "allocated_bytes")):
            put(18 + j, row[key], fmt=INT, f=font(GREY, italic=True))
        put(23, f"=AND(J{r}=R{r},K{r}=S{r},M{r}=T{r},N{r}=U{r},O{r}=V{r})")
        if reference:
            ref_row = reference["rows"][k]
            put(24, ref_row[0])
            for j, v in enumerate(ref_row[1:]):
                put(25 + j, v, fmt=INT, f=font(GREY, italic=True))
            put(30, f"=O{r}=AC{r}")
    flag_false(S.ws, f"W{o0}:W{o1}")
    if reference:
        flag_false(S.ws, f"AD{o0}:AD{o1}")
    return {"sheet": S, "summary": {lab: cell(S, s0 + k, 3) for k, lab in enumerate(SUMMARY_ROWS)}, "code": dict(zip(SUMMARY_ROWS, code)),
            "first_op_row": o0, "header_row": h_op, "t_sheet": t_sheet, "t_rows": (t0, t1), "analysis": lay}


# ------------------------------------------------------------------------------------------------------------ DroNet
DRONET = {  # the DroNet memory sheet's numbers, per layer: column label, N. Params, MAC, Input Memory, Output Memory, total
    True: {"rows": [("Conv1", 800, 8000000, 79056, 320000, 399856), ("pooling", 0, 0, 320000, 80000, 400000),
                    ("ResBlock1 Conv1", 9216, 5760000, 80000, 20000, 109216), ("ResBlock1 Conv2", 9216, 5760000, 20000, 20000, 129216),
                    ("ResBlock1 Conv3", 1024, 640000, 80000, 20000, 121024), ("ResBlock2 Conv4", 18432, 3115008, 20000, 10816, 49248),
                    ("ResBlock2 Conv5", 36864, 6230016, 10816, 10816, 78496), ("ResBlock2 Conv6", 2048, 346112, 20000, 10816, 43680),
                    ("ResBlock3 Conv7", 73728, 3612672, 10816, 6272, 90816), ("ResBlock3 Conv8", 147456, 7225344, 6272, 6272, 170816),
                    ("ResBlock3 Conv9", 8192, 401408, 10816, 6272, 31552), ("FC", 12544, 12544, 6272, 2, 18818)],
           # summary row -> the sheet's total: Max 400.0k, Tot 319.5k, 41,103.1k, stupid complete allocation 909.8k (exact sums)
           "summary": {1: 400000, 10: 319520, 11: 41103104, 12: 909842}},
    False: {"rows": [("Conv1", 100, 1000000, 40000, 40000, 80100), ("pooling", 0, 0, 40000, 10000, 50000),
                     ("ResBlock1 Conv1", 144, 90000, 10000, 2500, 12644), ("ResBlock1 Conv2", 144, 90000, 2500, 2500, 5144),
                     ("ResBlock2 Conv4", 288, 48672, 2500, 1352, 4140), ("ResBlock2 Conv5", 576, 97344, 1352, 1352, 3280),
                     ("ResBlock3 Conv7", 1152, 56448, 1352, 784, 3288), ("ResBlock3 Conv8", 2304, 112896, 784, 784, 3872),
                     ("FC", 1568, 1568, 784, 2, 2354)],
            "summary": {1: 80100, 10: 6276, 11: 1496928, 12: 105550}},
}


# ------------------------------------------------------------------------------------------------------------ README
def readme(ws: Sheet, args, spec, prec, n_patches: int, results: dict, dronet: dict, notes: dict) -> None:
    from onboard_vlm import memory_model as mm

    p = mm.precision(prec)
    Q = p.name.upper()
    r = [1]

    def line(text="", col=2, f=None, fill=None, height=None):
        c = ws.put(r[0], col, text, f=f, fill=fill)
        if height:
            ws.ws.row_dimensions[r[0]].height = height
        r[0] += 1
        return c

    def section(text):
        r[0] += 1
        for c in range(2, 9):
            ws.put(r[0], c, None, fill=SECTION_FILL)
        line(text, f=font(bold=True, size=11), fill=SECTION_FILL)

    for c, w in zip(range(1, 10), [2, 50, 18, 18, 18, 18, 18, 18, 70]):
        ws.width(c, w)
    line(f"Peak memory of the {spec.layers} x {spec.hidden} student: BF16 and {Q}", f=font(bold=True, size=14))
    line(f"Every operation of the vision encoder (patch embedder, {spec.layers} layers, pooler, head {spec.hidden} -> {spec.out_dim}) on the "
         f"worst-case image of {args.budget} tokens, attention {args.attention}, as onboard_vlm/memory_model.py computes it (DroNet / DORY "
         "method, docs/memory.md). Every number is a formula of the inputs below; grey italics are memory_model.py's own values, for checking.",
         f=font(italic=True))

    section("1. Inputs (blue: edit; each is an Excel name used by the formulas)")
    ws.header(r[0], 2, ["Input", "Value", "Excel name", "", "", "", "", "Where it comes from"])
    ws.ws.row_dimensions[r[0]].height = 15
    r[0] += 1
    teacher_w, teacher_mlp = notes["teacher"]
    inputs = [
        ("Layers (the list of operations: fixed in this workbook)", spec.layers, None,
         "Regenerate for another depth: python scripts/memory_workbook.py --layers L --width D"),
        ("Patches N (worst-case image)", n_patches, "patches",
         f"memory_model.max_patches({args.budget}): the most patches of an image of the input domain at {args.budget} tokens "
         f"(e.g. 1344 x 480 pixels = 84 x 30 patches of 16 x 16 at 280 tokens)"),
        ("Pooling kernel k (k x k patches per token)", spec.pool, "pool", "Gemma 4 vision config pooling_kernel_size"),
        ("Tokens T = N / k^2", "=patches/pool^2", "tokens", "Gemma 4's pooler: one token per k x k patches"),
        ("Width D", spec.hidden, "width", "The student's hidden size"),
        ("Head dim", spec.head_dim, "head_dim", "The teacher's head_dim (gemma4_shrink keeps it)"),
        ("Heads H = D / head dim", "=width/head_dim", "heads", "gemma4_shrink.py: heads = width // head_dim"),
        ("Teacher width", teacher_w, "teacher_width", "Gemma 4 E2B vision hidden_size"),
        ("Teacher MLP width", teacher_mlp, "teacher_mlp", "Gemma 4 E2B vision intermediate_size"),
        ("MLP width F", notes["mlp"], "mlp_width", "gemma4_shrink.py: intermediate_size x width / teacher width (the teacher's 4x)"),
        ("Position table rows per axis", spec.pos_rows, "pos_rows", "Gemma 4 position_embedding_size (two tables: x and y)"),
        ("Values per patch", spec.patch_dim, "patch_dim", "3 x 16 x 16 RGB values"),
        ("Output width (head D -> out)", spec.out_dim, "out_dim", "The LM's vision embedding width; the head maps D to it"),
        ("Float bits", 16, "float_bits", "BF16: every float tensor and weight (Google's float precision; our float students run in bf16)"),
        ("FP32 bits", 32, "float32_bits", "fp32: weight and activation scales, the pooler's x sqrt(D) product, RoPE inverse frequencies"),
        ("Index bits", 64, "index_bits", "int64 patch positions (Gemma 4's processor)"),
        (f"{Q}: weight bits of the 7 linears per layer", p.weight_bits, "quant_weight_bits",
         "2, 4 or 8 (same operations: 4 gives W4A8, 2 gives W2A8)"),
        (f"{Q}: activation bits of their inputs and outputs", p.act_bits, "quant_act_bits", "static int8, one scale per tensor (2 or 4: memory arithmetic only)"),
        (f"{Q}: head weight bits", p.head_bits, "quant_head_bits", "8 in every quantized format (onboard_vlm/quant/formats.py HEAD_BITS)"),
        ("DroNet sheets: bits", 8, "dronet_bits", "The DroNet sheet is 8-bit: a weight's bytes are its parameters"),
    ]
    for label, v, name, note in inputs:
        ws.put(r[0], 2, label)
        c = ws.put(r[0], 3, v, fmt=INT, f=font(BLUE) if not (isinstance(v, str) and v.startswith("=")) else None)
        if name:
            ws.put(r[0], 4, name, f=font(GREY))
            ws.ws.parent.defined_names[name] = DefinedName(name, attr_text=f"'{ws.ws.title}'!${c.column_letter}${c.row}")
        ws.put(r[0], 9, note, f=font(italic=True))
        r[0] += 1

    section("2. Results (MiB = 2^20 bytes)")
    ws.header(r[0], 2, ["Quantity", "BF16", Q, f"{Q} / BF16", "memory_model.py BF16", f"memory_model.py {Q}", "Match", "What it is"])
    r[0] += 1
    fp, q = results["fp"], results["q"]
    rows = [("Operations", "Operations", 1, INT, "Operations counted (docs/memory.md lists them)"),
            ("Parameters", "Parameters", 1, INT, "Model parameters (not scales, clip bounds or constants)"),
            ("MACs", "MACs", 1, INT, "Multiply-accumulates of the linears and the attention matmuls"),
            ("Weights (MiB)", "Weights (B): parameters, scales, clip bounds", MIB, MIBF,
             "Every stored weight in the format: raw_scores.py's 'weights' column"),
            ("Peak allocated (MiB)", "Peak allocated (B): DroNet / DORY, layer-wise weights", MIB, MIBF,
             "max over the operations of inputs + outputs + held + the operation's weights: raw_scores.py's 'peak'"),
            ("  at op", "  at op", None, None, "The first operation that reaches the peak"),
            ("Peak activations (MiB)", "Peak activations (B): inputs + outputs + held", MIB, MIBF, "The same without weights"),
            ("Resident peak (MiB)", "Resident peak (B): all weights + peak activations", MIB, MIBF,
             "Every weight in memory all the time (a runtime that loads the whole encoder): raw_scores.py's 'resident'"),
            ("Complete allocation (MiB)", "Complete allocation (B): every tensor and weight its own buffer", MIB, MIBF,
             "No buffer reuse: the DroNet sheet's 'complete allocation'")]
    for label, key, div, fmt, what in rows:
        ws.put(r[0], 2, label)
        for col, res in ((3, fp), (4, q)):
            ws.put(r[0], col, f"={res['summary'][key]}" + ("/2^20" if div == MIB else ""), fmt=fmt, f=font(GREEN))
        if div:
            ws.put(r[0], 5, f"=D{r[0]}/C{r[0]}", fmt="0.00x")
        for col, res in ((6, fp), (7, q)):
            v = res["code"][key]
            ws.put(r[0], col, v / MIB if div == MIB else v, fmt=fmt, f=font(GREY, italic=True))
        ws.put(r[0], 8, f"=AND(C{r[0]}=F{r[0]},D{r[0]}=G{r[0]})" if not div == MIB else
               f"=AND(ABS(C{r[0]}-F{r[0]})<1E-9,ABS(D{r[0]}-G{r[0]})<1E-9)")
        ws.put(r[0], 9, what, f=font(italic=True))
        r[0] += 1
    for label, key in (("Operations matching memory_model.py", "Operations matching memory_model.py"),
                       ("Tensors and weights matching memory_model.py", "Tensors matching memory_model.py")):
        ws.put(r[0], 2, label)
        ws.put(r[0], 3, f"={fp['summary'][key]}", fmt=INT, f=font(GREEN))
        ws.put(r[0], 4, f"={q['summary'][key]}", fmt=INT, f=font(GREEN))
        ws.put(r[0], 6, fp["code"][key], fmt=INT, f=font(GREY, italic=True))
        ws.put(r[0], 7, q["code"][key], fmt=INT, f=font(GREY, italic=True))
        ws.put(r[0], 8, f"=AND(C{r[0]}=F{r[0]},D{r[0]}=G{r[0]})")
        ws.put(r[0], 9, "Every row of the ops / tensors sheets: inputs, outputs, held, weights, allocated (ops); bytes (tensors)", f=font(italic=True))
        r[0] += 1
    first = r[0] - 2 - len(rows)
    flag_false(ws.ws, f"H{first}:H{r[0]}")
    line(f"Other attentions (memory_model.py, not in this workbook): {notes['other_attention']}", f=font(italic=True))

    section("3. How one operation's memory is computed (memory_model.Graph.analyse; the DroNet sheet's columns)")
    for text in [
        "Bytes of a tensor = ceil(elements x bits / 8). A quantized linear's weight is packed row by row: rows x ceil(columns x bits / 8).",
        "A tensor is alive from the operation that writes it (graph inputs: from the start) to the last operation that reads it (the graph's "
        "output: to the end).",
        "Inputs (B) = the tensors the operation reads                                    <-> DroNet 'Input Memory (B)'",
        "Outputs (B) = the tensor it writes                                               <-> DroNet 'Output Memory (B)'",
        "Held (B) = every other tensor alive across it (residual stream, RoPE tables, v, positions, ...)   <-> DroNet: the bypass branch "
        "waiting for Conv3 / 6 / 9",
        "Weights (B) = the weights it reads (layer-wise, as DORY loads them)            <-> DroNet 'N. Params' (8-bit: 1 byte each)",
        "Allocated (B) = Inputs + Outputs + Held + Weights                               <-> DroNet 'Input, output, weights size (B)'",
        "Peak = max over the operations of Allocated                                       <-> DroNet 'Max ... <- You need this'",
        "Resident peak = all weights + max over the operations of (Inputs + Outputs + Held)",
        "Complete allocation = every tensor and every weight with its own buffer          <-> DroNet 'stupid complete allocation'",
        "In the ops sheets: Live activations = SUMIFS(tensor bytes, written by <= op #, last read by >= op #) = Inputs + Outputs + Held.",
    ]:
        line(text)

    section("4. Where the peak is: the tensors alive at the peak operation (at the inputs above as generated)")
    for key, res in (("BF16", fp), (Q, q)):
        lay = res["analysis"]
        ws.header(r[0], 2, [f"{key}: at {lay['peak_op']}", "Bytes", "MiB", "Role", "", "", "", "Tensor"])
        ws.ws.row_dimensions[r[0]].height = 15
        r[0] += 1
        start = r[0]
        for name, role, what in notes["breakdown"][key]:
            t_sheet, (t0, t1) = res["t_sheet"], res["t_rows"]
            ws.put(r[0], 2, name)
            ws.put(r[0], 3, f"=INDEX({ref(t_sheet, 10, t0, t1)},MATCH(\"{name}\",{ref(t_sheet, 1, t0, t1)},0))", fmt=INT, f=font(GREEN))
            ws.put(r[0], 4, f"=C{r[0]}/2^20", fmt=MIBF)
            ws.put(r[0], 5, role)
            ws.put(r[0], 9, what, f=font(italic=True))
            r[0] += 1
        ws.put(r[0], 2, "Total = peak allocated", f=font(bold=True))
        ws.put(r[0], 3, f"=SUM(C{start}:C{r[0] - 1})", fmt=INT, f=font(bold=True))
        ws.put(r[0], 4, f"=C{r[0]}/2^20", fmt=MIBF, f=font(bold=True))
        ws.put(r[0], 5, f"=C{r[0]}={res['summary']['Peak allocated (B): DroNet / DORY, layer-wise weights']}")
        ws.put(r[0], 9, "Match with the ops sheet's peak", f=font(italic=True))
        r[0] += 2

    section(f"5. BF16 vs {Q}: what changes")
    ws.header(r[0], 2, ["Component", "BF16", Q, "", "", "", "", "Note"])
    ws.ws.row_dimensions[r[0]].height = 15
    r[0] += 1
    for comp, a, b, note in notes["diff"]:
        ws.put(r[0], 2, comp)
        ws.put(r[0], 3, a)
        ws.put(r[0], 4, b)
        ws.put(r[0], 9, note, f=font(italic=True))
        r[0] += 1

    section("6. The DroNet sheet, computed by the same formulas")
    ws.header(r[0], 2, ["Table", "Peak (B)", "Sheet: Max", "Complete alloc. (B)", "Sheet: complete", "Every layer matches", "", "Sheet"])
    ws.ws.row_dimensions[r[0]].height = 28
    r[0] += 1
    for label, d in dronet.items():
        s = d["summary"]
        ws.put(r[0], 2, label)
        ws.put(r[0], 3, f"={s['Peak allocated (B): DroNet / DORY, layer-wise weights']}", fmt=INT, f=font(GREEN))
        ws.put(r[0], 4, d["sheet_peak"], fmt=INT, f=font(GREY, italic=True))
        ws.put(r[0], 5, f"={s['Complete allocation (B): every tensor and weight its own buffer']}", fmt=INT, f=font(GREEN))
        ws.put(r[0], 6, d["sheet_complete"], fmt=INT, f=font(GREY, italic=True))
        ws.put(r[0], 7, f"=COUNTIF({d['match_range']},TRUE)={d['n']}")
        ws.put(r[0], 9, d["note"], f=font(italic=True))
        r[0] += 1
    line("The sheet's third table (162 x 122 input) is not reproduced: from Conv4 on it reuses the 200 x 200 table's sizes "
         "(e.g. Conv4 input 20000 B, Conv2 output 14112 B = 21 x 21 x 32 for a 21 x 16 map).", f=font(italic=True))

    section("7. Sheets and colours")
    for text in [
        "<precision> ops: one row per operation in execution order, with the summary on top. <precision> tensors: every tensor and weight. "
        "<precision> op IO: which tensors each operation reads (in), writes (out) and which weights it reads (weight).",
        "DroNet bypass / DroNet Dory: the sheet's two tables, as one sheet each (operations, then tensors, then op IO).",
        "Blue: inputs. Black: formulas. Green: values taken from another sheet. Grey italics: values copied from memory_model.py or "
        "from the DroNet sheet, for checking. Match columns turn red when a computed value differs.",
        "Scope: the vision encoder (patch embedder, encoder, pooler) and the student's head; the multimodal embedder into the LM is not "
        "counted. Views, reshapes, transposes and padding handling are not operations (docs/memory.md lists every rule).",
    ]:
        line(text)


def build(args) -> str:
    from onboard_vlm import memory_model as mm

    config = {"name": "gemma4_shrink", "model_id": args.model_id, "out_dim": args.out_dim, "num_hidden_layers": args.layers,
              "hidden_size": args.width}
    spec = mm.spec_from_config(config)
    teacher = mm.teacher_spec(config)
    n_patches = mm.max_patches(args.budget)
    q = mm.precision(args.precision)
    if q.name == "fp" or q.weight_bits == 16:
        raise SystemExit("--precision: a quantized format (w<b> or w<b>a<c> with b < 16); BF16 is always included")
    Q = q.name.upper()

    wb = Workbook()
    readme_ws = Sheet(wb.active)
    readme_ws.ws.title = "README"
    sheets = {}
    for key in ("BF16", Q):
        sheets[key] = [Sheet(wb.create_sheet(f"{key} {s}")) for s in ("ops", "tensors", "op IO")]
    results = {}
    for key, prec, label in (("fp", "fp", "BF16"), ("q", q.name, Q)):
        g, tensors, ops = symbolic(spec, prec, n_patches, args.attention)
        s_ops, s_t, s_io = sheets[label]
        desc = (f"{spec.layers} x {spec.hidden} student, {label} ({'unquantized: bf16 weights and activations' if prec == 'fp' else Q + ' in Google' + chr(39) + 's format'}), "
                f"N = {n_patches} patches, {n_patches // spec.pool**2} tokens, attention {args.attention}. One row per operation in execution order.")
        results[key] = write_graph(f"{label}: every operation of the {spec.layers} x {spec.hidden} student", desc, g, tensors, ops,
                                   s_ops, s_t, s_io, 1, 1, 1)
    dronet = {}
    for bypass, title, sheet_name, note in ((True, "DroNet with bypass branches (8-bit, 324 x 244 frame)", "DroNet bypass",
                                             "First table: 'Dronet ResBlocks con bypass branches'"),
                                            (False, "DroNet without bypass (Dory Allocator, 200 x 200)", "DroNet Dory",
                                             "Second table: 'Dronet ResBlocks senza bypass branches', row 'Dory Allocator (B)'")):
        g, tensors, ops = literal(mm.dronet_graph(bypass))
        s = Sheet(wb.create_sheet(sheet_name))
        n_t = len(tensors)
        op_top = 1
        t_top = op_top + 3 + len(SUMMARY_ROWS) + 2 + len(ops) + 3
        io_top = t_top + 3 + n_t + 3
        ref_data = DRONET[bypass]
        res = write_graph(title, "The DroNet memory sheet's network, computed by the same formulas as the students (sizes and MACs: "
                          "the sheet's). The sheet's own numbers are on the right.", g, tensors, ops, s, s, s, op_top, t_top, io_top,
                          reference=ref_data)
        o0 = res["first_op_row"]
        dronet[title] = {"summary": res["summary"], "sheet_peak": ref_data["summary"][1], "sheet_complete": ref_data["summary"][12],
                         "match_range": f"'{sheet_name}'!$AD${o0}:$AD${o0 + len(ops) - 1}", "n": len(ops), "note": note}
    # README notes: the peak's tensors, what changes, the other attentions
    breakdown = {}
    for key, label in (("fp", "BF16"), ("q", Q)):
        lay = results[key]["analysis"]
        g = mm.vit_graph(spec, "fp" if key == "fp" else q, n_patches, args.attention)
        i = [o.name for o in g.ops].index(lay["peak_op"])
        op = g.ops[i]
        first = {k: -1 for k, b in g.buffers.items() if b.kind == "input"}
        last = {}
        for j, o in enumerate(g.ops):
            for t in o.outputs:
                first[t] = j
            for t in o.inputs:
                last[t] = j
        for t in g.outputs:
            last[t] = len(g.ops) - 1
        alive = [t for t in first if first[t] <= i <= last.get(t, max(first[t], 0))]
        rows = [(t, "input" if t in op.inputs else "output" if t in op.outputs else "held",
                 f"{g.buffers[t].kind}, {' x '.join(map(str, g.buffers[t].shape))}, {g.buffers[t].bits} bits") for t in alive]
        rows += [(w, "weight", f"weight of {op.name}") for w in op.weights]
        if sum(g.buffers[t].nbytes for t, _, _ in rows) != lay["peak_bytes"]:
            raise AssertionError("the peak's tensors do not add up to the peak")
        breakdown[label] = rows
    other = []
    for att in ("unfused", "per_head", "fused"):
        if att != args.attention:
            v = [mm.vit_graph(spec, pr, n_patches, att).analyse("layer")["peak_bytes"] / MIB for pr in ("fp", q)]
            other.append(f"{att}: peak {v[0]:.1f} MiB (BF16), {v[1]:.1f} MiB ({Q})")
    wq = "int" + str(q.weight_bits)
    act = f"int{q.act_bits}" if q.act_bits < 16 else "bf16"
    diff = [
        ("q, k, v, o, gate, up, down weights", "bf16", f"{wq}, packed by row", "+ one fp32 scale per row of W, + fp32 input and output activation scales"),
        ("Their inputs and outputs", "bf16, clamped (bf16 clip bounds)", act if q.act_bits < 16 else "bf16, clamped",
         "W8A8: quantize before each linear and dequantize after it (+2 operations per linear, no clamps)"
         if q.act_bits < 16 else "Weight-only: the float clamps are kept"),
        ("Head D -> 768 weight", "bf16", "int8, packed by row", "+ fp32 scale per row; input quantized (A8), output float"),
        ("Patch projection, position tables, norms, RoPE, attention scores / softmax / context, residuals, GELU, gate x up, pooler",
         "bf16", "bf16", "Google's W8A8 format keeps them floating point: the peak tensors (scores, probabilities) are bf16 in both"),
        ("Pooler x sqrt(D)", "fp32", "fp32", "transformers scales in fp32, then casts back"),
        ("Patch positions", "int64", "int64", "Gemma 4's processor"),
    ]
    readme(readme_ws, args, spec, q.name, n_patches, results, dronet,
           {"teacher": (teacher.hidden, teacher.mlp),
            "mlp": "=teacher_mlp*width/teacher_width" if spec.mlp * teacher.hidden == teacher.mlp * spec.hidden else spec.mlp,
            "breakdown": breakdown, "other_attention": "; ".join(other), "diff": diff})
    for ws in wb.worksheets:
        ws.sheet_view.zoomScale = 90
    out = args.out or os.path.join(os.environ.get("ONBOARD_VLM_OUT", os.path.join(ROOT, "outputs")), "tables",
                                   f"memory_{spec.layers}x{spec.hidden}_{q.name}.xlsx")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    wb.save(out)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--precision", default="w8a8", help="the quantized format next to BF16 (w8a8, w4a8, w2a8, w8, w4, w2)")
    p.add_argument("--budget", type=int, default=280, help="token budget: the worst-case image of the input domain")
    p.add_argument("--attention", default="unfused", choices=("unfused", "fused"), help="unfused: the scores [H, N, N] as the model "
                   "writes them (raw_scores.py's default); fused: flash attention")
    p.add_argument("--model_id", default="google/gemma-4-E2B-it")
    p.add_argument("--out_dim", type=int, default=768)
    p.add_argument("--out", default=None, help="the .xlsx (default: $ONBOARD_VLM_OUT/tables/memory_<L>x<D>_<precision>.xlsx)")
    a = p.parse_args(argv)
    print(build(a))


if __name__ == "__main__":
    main()
