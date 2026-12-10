"""Memory of every vision encoder of the study on hardware: deployed weights and peak activation memory, batch 1.

For every size (``--depths`` x ``--widths``; 16 x 768 is Gemma 4's own vision encoder, the teacher) and every token
budget (``--budgets``, a ``--frame`` camera frame resized exactly like Gemma 4's processor):

* ``params``                    vision-encoder parameters (the tower + the student's output head; shared weights once;
                                Gemma 4's ``embed_vision`` projection into the LM is part of the LM, not counted);
* ``weight_bytes_bf16``         the weights in bf16 (2 bytes / parameter);
* ``weight_bytes_w8a8``         the weights in Google's W8A8 format (``onboard_vlm/quant``): int8 linears, fp32
                                per-channel weight scales and activation scales, bf16 rest. Exact: for 16 x 768 it is
                                184,374,144 bytes, the bytes of Google's own W8A8 vision tower (E2B and E4B, tested);
* ``weight_bytes_w4a8`` / ``_w2a8``  the same with the encoder's linears at 4 / 2 bits (packed two / four per byte in
                                Google's layout; the student's output head stays 8-bit): the bytes of a W4 / W2 export
                                (``scripts/ptq.py``), activations quantized or not;
* ``resident_bytes``            what the bf16 model occupies on the GPU (allocator): weights + buffers;
* ``input_bytes``               the patch sequence (``pixel_values`` bf16 + positions int64, padded to the budget's
                                ``budget x 9`` patches as Gemma 4's processor does);
* ``activation_peak_bytes``     GPU: peak of the CUDA caching allocator during one forward pass minus its value just
                                before (inference mode, after two warm-up passes; the maximum over ``--repeats`` passes,
                                ``activation_peak_spread_bytes`` = maximum - minimum, 0 when reproducible): every tensor
                                the forward pass allocates, kernel workspaces included, in 512-byte allocator blocks;
* ``activation_peak_tracked_bytes``  the same peak counted from the tensors themselves (``TorchDispatchMode``: every
                                storage an op creates, from its creation to its collection; views of weights or of the
                                input are not new memory): device- and allocator-independent, no workspaces. The only
                                measurement on CPU;
* ``peak_bytes``                GPU: ``max_memory_allocated`` during the forward pass minus its value before the model was
                                loaded: weights + buffers + input + activations, what the device must hold;
* ``total_bf16_bytes``          ``weight_bytes_bf16 + activation_peak_bytes`` (tracked on CPU);
* ``total_w8a8_weights_bytes``  ``weight_bytes_w8a8 + activation_peak_bytes``: W8A8 weights with the bf16 encoder's
                                activations. The activation memory of an int8 runtime is a property of the runtime (int8
                                tensors between the linears halve those; float ops may run in fp32), not measured here.

Two attention implementations: ``sdpa`` (PyTorch's fused attention, no score matrix) and ``eager`` (scores and their
fp32 softmax materialised: what a runtime without fused attention needs). Both are transformers' Gemma 4 vision code,
unchanged; the padding mask it builds is counted.

The memory of an encoder does not depend on its weight values: every size is built from its architecture (the
teacher's config with the sizes changed, random weights; nothing downloaded but the config). Batch 1. Units: bytes in
the JSON / CSV (exact integers), MiB = 2^20 bytes in the markdown table.

    python scripts/vision_memory.py --out $ONBOARD_VLM_OUT/tables/vision_memory           # one GPU (submit_shrink_study.sh --study memory)
    python scripts/vision_memory.py --depths 16 --widths 768 --budgets 280 --device cpu    # tracker only
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MIB = 2**20


def build(L: int, D: int, attn: str, model_id: str, tiny: dict | None = None):
    """The ``gemma4_shrink`` student of ``L`` layers x ``D`` wide (architecture only, random weights), in eval mode."""
    from onboard_vlm.students.gemma4_shrink import Gemma4ShrinkStudent

    cfg = {} if tiny is None else {"tiny": tiny}
    return Gemma4ShrinkStudent(num_hidden_layers=L, hidden_size=D, init="random", out_dim=768 if tiny is None else tiny.get("vision_hidden", 48),
                               model_id=model_id, attn_implementation=attn, **cfg).eval()


def measure(model, pv: torch.Tensor, pos: torch.Tensor, repeats: int) -> dict[str, int]:
    """Activation peaks of ``model(pixel_values=pv, pixel_position_ids=pos)`` on ``pv``'s device (inference mode)."""
    from onboard_vlm.utils.profiler import _LiveTensorMemory

    dev = pv.device
    run = lambda: model(pixel_values=pv, pixel_position_ids=pos)  # noqa: E731
    out: dict[str, int] = {}
    with torch.inference_mode():
        for _ in range(2):  # warm-up: lazy initialisation, kernel selection, workspaces
            run()
        if dev.type == "cuda":
            peaks = []
            for _ in range(repeats):
                torch.cuda.synchronize(dev)
                gc.collect()
                before = torch.cuda.memory_allocated(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                y = run()
                torch.cuda.synchronize(dev)
                peaks.append((torch.cuda.max_memory_allocated(dev) - before, torch.cuda.max_memory_allocated(dev)))
                del y
            acts = {p for p, _ in peaks}
            out["activation_peak_bytes"] = max(acts)
            out["activation_peak_spread_bytes"] = max(acts) - min(acts)  # 0: the allocator's peak is deterministic
            out["peak_allocated_bytes"] = max(t for _, t in peaks)
        mem = _LiveTensorMemory()
        with mem:
            y = run()
        del y
        out["activation_peak_tracked_bytes"] = int(mem.peak)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depths", default="2,4,8,12,16")
    p.add_argument("--widths", default="256,384,512,768")
    p.add_argument("--budgets", default="70,140,280,560,1120")
    p.add_argument("--attn", default="sdpa,eager")
    p.add_argument("--frame", default="1080x1440", help="camera frame <height>x<width> (4:3 by default)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--model_id", default="google/gemma-4-E2B-it", help="whose vision config the sizes change")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tiny", action="store_true", help="the tiny random Gemma 4 config (tests)")
    p.add_argument("--out", required=True, help="writes <out>.json, <out>.csv and <out>.md")
    a = p.parse_args()
    from onboard_vlm.geometry import build_teacher_patches, target_size
    from onboard_vlm.interfaces import POOLING_KERNEL
    from onboard_vlm.quant import weight_bytes

    dev = torch.device(a.device)
    H, W = (int(x) for x in a.frame.split("x"))
    depths, widths = [int(x) for x in a.depths.split(",")], [int(x) for x in a.widths.split(",")]
    tiny = {"vision_hidden": 48, "vision_layers": 3} if a.tiny else None
    rows, t0 = [], time.time()
    for attn in a.attn.split(","):
        for L in depths:
            for D in widths:
                if dev.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated(dev)
                with torch.random.fork_rng(devices=[]):
                    m = build(L, D, attn, a.model_id, tiny)
                info = {"params": sum(q.numel() for q in m.parameters()), **{f"weight_bytes_{f}": weight_bytes(m, f) for f in ("w8a8", "w4a8", "w2a8")}}
                info["weight_bytes_bf16"] = 2 * info["params"]
                m = m.to(dev, torch.bfloat16)
                if dev.type == "cuda":
                    info["resident_bytes"] = torch.cuda.memory_allocated(dev) - base
                for b in (int(x) for x in a.budgets.split(",")):
                    hw = target_size(H, W, b)
                    pv, pos = build_teacher_patches([torch.rand(3, *hw)], max_patches=b * POOLING_KERNEL**2)
                    pv, pos = pv.to(dev, torch.bfloat16), pos.to(dev)
                    r = {"model": f"{L}x{D}" + (" (teacher)" if (L, D) == (16, 768) and not a.tiny else ""), "layers": L, "width": D,
                         "attn": attn, "token_budget": b, "image_hw": f"{hw[0]}x{hw[1]}", "patches": int(pv.shape[1]),
                         "soft_tokens": (hw[0] // 48) * (hw[1] // 48), **info,
                         "input_bytes": pv.numel() * pv.element_size() + pos.numel() * pos.element_size(), **measure(m, pv, pos, a.repeats)}
                    if dev.type == "cuda":
                        r["peak_bytes"] = r.pop("peak_allocated_bytes") - base
                    act = r.get("activation_peak_bytes", r["activation_peak_tracked_bytes"])
                    r["total_bf16_bytes"], r["total_w8a8_weights_bytes"] = r["weight_bytes_bf16"] + act, r["weight_bytes_w8a8"] + act
                    rows.append(r)
                    del pv, pos
                    print(f"[memory] {attn:5s} {L:>2}x{D:<4} {b:>4} tokens: weights {info['weight_bytes_bf16'] / MIB:7.1f} MiB bf16 / "
                          f"{info['weight_bytes_w8a8'] / MIB:6.1f} W8 / {info['weight_bytes_w4a8'] / MIB:6.1f} W4 / {info['weight_bytes_w2a8'] / MIB:6.1f} W2, "
                          f"activations {act / MIB:8.1f} MiB "
                          f"(tracked {r['activation_peak_tracked_bytes'] / MIB:8.1f})", flush=True)
                del m
    env = {"device": str(dev), "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or platform.machine(),
           "torch": torch.__version__, "frame": a.frame, "repeats": a.repeats, "model_id": a.model_id, "seconds": round(time.time() - t0, 1),
           "units": "bytes (MiB = 2^20 bytes in the markdown table)", "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")}
    import transformers

    env["transformers"] = transformers.__version__
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"environment": env, "rows": rows}, open(a.out + ".json", "w"), indent=1)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    with open(a.out + ".md", "w") as f:
        f.write(f"# Vision-encoder memory, batch 1 ({env['gpu']}, torch {env['torch']}; {a.frame} frame; MiB = 2^20 bytes)\n\n")
        f.write("Weights: bytes in bf16 / in Google's format with 8-, 4-, 2-bit linears. Activations: peak memory of one forward pass of the bf16 encoder "
                f"({'CUDA allocator' if dev.type == 'cuda' else 'live tensors'}), by token budget. Total @280: weights + activations "
                "(W8A8: W8A8 weights + the bf16 activations).\n")
        budgets = sorted({r["token_budget"] for r in rows})
        for attn in a.attn.split(","):
            f.write(f"\n## attention: {attn}\n\n| encoder | params (M) | weights bf16 | weights W8 | weights W4 | weights W2 | "
                    + " | ".join(f"activations @{b}" for b in budgets) + " | total bf16 @280 | total W8A8 weights @280 |\n")
            f.write("|" + "---|" * (8 + len(budgets)) + "\n")
            for L in depths:
                for D in widths:
                    rs = {r["token_budget"]: r for r in rows if r["attn"] == attn and (r["layers"], r["width"]) == (L, D)}
                    r0 = next(iter(rs.values()))
                    act = lambda r: r.get("activation_peak_bytes", r["activation_peak_tracked_bytes"])  # noqa: E731
                    t280 = rs.get(280)
                    f.write(f"| {r0['model']} | {r0['params'] / 1e6:.1f} | {r0['weight_bytes_bf16'] / MIB:.1f} | {r0['weight_bytes_w8a8'] / MIB:.1f} | "
                            f"{r0['weight_bytes_w4a8'] / MIB:.1f} | {r0['weight_bytes_w2a8'] / MIB:.1f} | "
                            + " | ".join(f"{act(rs[b]) / MIB:.1f}" for b in budgets) + " | "
                            + (f"{t280['total_bf16_bytes'] / MIB:.1f} | {t280['total_w8a8_weights_bytes'] / MIB:.1f} |" if t280 else "- | - |") + "\n")
    print(f"[memory] {len(rows)} rows -> {a.out}.json / .csv / .md ({env['seconds']} s)")


if __name__ == "__main__":
    main()
