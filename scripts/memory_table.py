"""Peak memory allocated by every student, operation by operation (``onboard_vlm/memory_model.py``; ``docs/memory.md``
explains every operation and how it is counted). No GPU, no weights: the architecture of each size is built on the meta
device from the teacher's config, then every operation of its forward is listed with the tensors it reads, writes and
holds, as in the DroNet memory sheet.

For every size (``--depths`` x ``--widths``), precision (``--precisions``: ``w<b>a<c>``, b, c in {2, 4, 8, 16}; ``all``
= the 16 combinations), attention (``--attention``: ``unfused`` as the model writes it, ``per_head``, ``fused``) and
token budget (``--budgets``; the worst-case image of the input domain: the most patches) one row:

* ``params``, ``macs``, ``operations``             parameters, multiply-accumulates, operations counted;
* ``weight_bytes``                                 every stored weight tensor in that precision (exact: equal to the
                                                   exports' bytes and to Google's towers, tests/test_memory_model.py);
* ``peak_bytes`` / ``peak_op``                     the peak memory allocated: max over the operations of (inputs +
                                                   outputs + tensors held across the operation + the operation's
                                                   weights), DroNet / DORY's layer-wise allocation;
* ``peak_activation_bytes`` / ``peak_activation_op``  the same without weights;
* ``resident_peak_bytes``                          every weight resident (a runtime that loads the whole model):
                                                   all weights + the activation peak;
* ``complete_allocation_bytes``                    every tensor its own buffer, no reuse (the sheet's "complete
                                                   allocation").

``--ops``: also the per-operation table of each row (``<out>_ops/<L>x<D>_<precision>_<attention>_<budget>.csv`` and
``.md``): what the DroNet sheet lists per layer. Units: bytes (CSV / JSON), MiB = 2^20 bytes (markdown).

    python scripts/memory_table.py                                  # every size, the 16 precisions -> $ONBOARD_VLM_OUT/tables/memory_model.*
    python scripts/memory_table.py --depths 4 --widths 256 --precisions w8a8 --attention unfused --ops --out /tmp/m
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MIB = 2**20
OP_COLUMNS = ("index", "op", "kind", "output_shape", "macs", "input_bytes", "output_bytes", "held_bytes", "weight_bytes", "allocated_bytes")


def precisions(arg: str) -> list[str]:
    from onboard_vlm.memory_model import BITS, Precision, precision

    if arg == "all":
        return [Precision(w, a).name for w in sorted(BITS, reverse=True) for a in sorted(BITS, reverse=True)]
    return [precision(x).name for x in arg.split(",")]


def write_ops(path: str, title: str, r: dict) -> None:
    rows = [{"index": i, **{k: x[k] for k in OP_COLUMNS if k != "index"}} for i, x in enumerate(r["rows"])]
    with open(path + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(OP_COLUMNS))
        w.writeheader()
        w.writerows(rows)
    with open(path + ".md", "w") as f:
        f.write(f"# {title}\n\nPeak: **{r['peak_bytes']:,} bytes** ({r['peak_bytes'] / MIB:.2f} MiB) at `{r['peak_op']}`; weights {r['weight_bytes']:,} "
                f"bytes; complete allocation {r['complete_allocation_bytes']:,} bytes; {r['macs']:,} MACs; {r['parameters']:,} parameters.\n\n"
                "allocated = input + output + held (tensors alive across the operation) + weight (the operation's own). Bytes.\n\n"
                "| # | operation | kind | output shape | MACs | input | output | held | weight | allocated |\n|" + "---|" * 10 + "\n")
        for x in rows:
            mark = " **<- peak**" if x["op"] == r["peak_op"] else ""
            f.write(f"| {x['index']} | `{x['op']}` | {x['kind']} | {x['output_shape']} | {x['macs']:,} | {x['input_bytes']:,} | {x['output_bytes']:,} | "
                    f"{x['held_bytes']:,} | {x['weight_bytes']:,} | {x['allocated_bytes']:,}{mark} |\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depths", default="2,4,8,12,16")
    p.add_argument("--widths", default="256,384,512,768")
    p.add_argument("--precisions", default="all", help="all | comma-separated fp, w<b>, w<b>a<c> (b, c in 2, 4, 8, 16)")
    p.add_argument("--attention", default="unfused,per_head,fused")
    p.add_argument("--budgets", default="280", help="token budgets (worst-case image of the input domain at each)")
    p.add_argument("--model_id", default="google/gemma-4-E2B-it", help="whose vision config the sizes change")
    p.add_argument("--tiny", action="store_true", help="the tiny random Gemma 4 config (tests)")
    p.add_argument("--ops", action="store_true", help="also write the per-operation table of every row")
    p.add_argument("--out", default=None, help="writes <out>.json, .csv, .md (default: $ONBOARD_VLM_OUT/tables/memory_model)")
    a = p.parse_args()
    from onboard_vlm import memory_model as mm

    out = a.out
    if out is None:
        from onboard_vlm.utils.paths import project_env

        out = os.path.join(project_env()["ONBOARD_VLM_OUT"], "tables", "memory_model")
    depths, widths = [int(x) for x in a.depths.split(",")], [int(x) for x in a.widths.split(",")]
    precs, attns, budgets = precisions(a.precisions), a.attention.split(","), [int(x) for x in a.budgets.split(",")]
    tiny = {"vision_hidden": 48, "vision_layers": 3} if a.tiny else None
    base = {"name": "gemma4_shrink", "model_id": a.model_id, "out_dim": 48 if tiny else 768, **({"tiny": tiny} if tiny else {})}
    teacher = mm.teacher_spec(base)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if a.ops:
        os.makedirs(out + "_ops", exist_ok=True)
    rows, t0 = [], time.time()
    for L in depths:
        for D in widths:
            spec = mm.spec_from_config({**base, "num_hidden_layers": L, "hidden_size": D})
            model = f"{L}x{D}" + (" (teacher)" if (L, D) == (teacher.layers, teacher.hidden) else "")
            for b in budgets:
                N = mm.max_patches(b)
                for attn in attns:
                    for prec in precs:
                        g = mm.vit_graph(spec, prec, N, attn)
                        r, res = g.analyse("layer"), g.analyse("resident")
                        rows.append({"model": model, "layers": L, "width": D, "heads": spec.heads, "mlp": spec.mlp, "precision": prec,
                                     "weight_bits": mm.precision(prec).weight_bits, "act_bits": mm.precision(prec).act_bits, "attention": attn,
                                     "token_budget": b, "patches": N, "tokens": N // spec.pool**2, "params": r["parameters"], "macs": r["macs"],
                                     "operations": r["operations"], "weight_bytes": r["weight_bytes"], "constant_bytes": r["constant_bytes"],
                                     "peak_bytes": r["peak_bytes"], "peak_op": r["peak_op"], "peak_activation_bytes": r["peak_activation_bytes"],
                                     "peak_activation_op": r["peak_activation_op"], "resident_peak_bytes": res["peak_bytes"],
                                     "complete_allocation_bytes": r["complete_allocation_bytes"]})
                        if a.ops:
                            write_ops(os.path.join(out + "_ops", f"{L}x{D}_{prec}_{attn}_{b}"),
                                      f"{model}, {prec}, attention {attn}, {b} tokens ({N} patches): every operation", r)
                    fp = next(x for x in rows[::-1] if x["precision"] == precs[0])
                    print(f"[memory_model] {L:>2}x{D:<4} {b:>4} tokens {attn:8s}: peak " + " / ".join(
                        f"{x['precision']} {x['peak_bytes'] / MIB:.1f}" for x in rows if (x["layers"], x["width"], x["token_budget"], x["attention"]) == (L, D, b, attn))
                          + f" MiB ({fp['operations']} operations)", flush=True)
    env = {"model_id": a.model_id, "tiny": bool(tiny), "seconds": round(time.time() - t0, 1), "units": "bytes (MiB = 2^20 bytes in the markdown)",
           "method": "onboard_vlm/memory_model.py (docs/memory.md)"}
    json.dump({"environment": env, "rows": rows}, open(out + ".json", "w"), indent=1)
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out + ".md", "w") as f:
        f.write("# Memory of the vision students, every operation counted (MiB = 2^20 bytes)\n\n"
                "Method: docs/memory.md (onboard_vlm/memory_model.py). Peak = max over the operations of inputs + outputs + tensors held across "
                "the operation + its weights (DroNet / DORY layer-wise allocation). Resident = every weight in memory + the activation peak. "
                "Precision w<b>a<c>: the encoder's linears in b-bit weights (Google's layout; the head 8-bit), their inputs / outputs in c-bit "
                "(16 = floating point, Gemma 4's float clip kept); everything else bf16. Worst-case image of each budget.\n")
        sizes = list(dict.fromkeys((x["layers"], x["width"], x["model"]) for x in rows))
        cell = {(x["layers"], x["width"], x["precision"], x["attention"], x["token_budget"]): x for x in rows}
        hdr = "| encoder | params (M) | " + " | ".join(precs) + " |\n|" + "---|" * (2 + len(precs)) + "\n"
        b0, a0 = budgets[0], attns[0]
        f.write("\n## Weights (MiB)\n\n" + hdr)
        for L, D, m in sizes:
            f.write(f"| {m} | {cell[L, D, precs[0], a0, b0]['params'] / 1e6:.2f} | " + " | ".join(f"{cell[L, D, q, a0, b0]['weight_bytes'] / MIB:.2f}" for q in precs) + " |\n")
        for b in budgets:
            for attn in attns:
                for key, what in (("peak_bytes", "Peak memory allocated"), ("resident_peak_bytes", "Weights resident + activation peak")):
                    N = cell[sizes[0][0], sizes[0][1], precs[0], attn, b]["patches"]
                    f.write(f"\n## {what} (MiB): {b} tokens ({N} patches), attention {attn}\n\n| encoder | params (M) | " + " | ".join(precs)
                            + f" | {'peak' if key == 'peak_bytes' else 'activation peak'} at ({precs[0]}) |\n|" + "---|" * (3 + len(precs)) + "\n")
                    for L, D, m in sizes:
                        f.write(f"| {m} | {cell[L, D, precs[0], attn, b]['params'] / 1e6:.2f} | "
                                + " | ".join(f"{cell[L, D, q, attn, b][key] / MIB:.1f}" for q in precs)
                                + f" | `{cell[L, D, precs[0], attn, b]['peak_op' if key == 'peak_bytes' else 'peak_activation_op']}` |\n")
    print(f"[memory_model] {len(rows)} rows -> {out}.json / .csv / .md" + (f", per-operation tables in {out}_ops/" if a.ops else "")
          + f" ({env['seconds']} s)")


if __name__ == "__main__":
    main()
