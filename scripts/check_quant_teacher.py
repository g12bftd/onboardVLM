"""Checks of the W8A8 teacher on the real checkpoints and real images (one GPU, ~10 GB downloaded once): writes a JSON
that ``scripts/check_study.py --study quant`` reports.

* scales     the activation scales of the student rule (``activation_scale`` of the bf16 checkpoint's clip bounds)
             against Google's stored ones: the rule students follow;
* int8       Google's int8 weights are ``round(bf16 weight / weight_scale)`` of the bf16 release;
* layers     every one of the 112 W8A8 linears of our teacher (Google's tensors in ``onboard_vlm.quant.W8A8Linear``)
             gives the output of Google's mobile model loaded by transformers itself (its ``gemma`` quantizer,
             ``QuantizedLinear``; ``onboard_vlm.quant.load_google_mobile_vlm``) on that layer's input inside
             transformers' tower, on real images: equal up to one
             output quantization step, in at most 1e-3 of the outputs (fp32 sums in another order can round a value
             that lies on a rounding boundary to the neighbouring int8 level);
* end2end    our tower vs transformers' end to end, and both vs the bf16 tower (INFO): the tower amplifies those
             one-step ties through 16 layers of static int8 activations, so the two implementations agree end to end
             only as closely as the format allows;
* distance   Google's W8A8 tower vs the bf16 tower in the LM-input space, per image source, through the bf16
             ``embed_vision`` (the evaluation VLM's) and through Google's mobile ``embed_vision`` (INFO); and how many
             int8 input activations are 0 (INFO: per-tensor static int8 over the clip ranges of the bf16 checkpoint).

Images: the corpus val split (``--per_source`` evenly spaced images of each val source of the general-vision corpus,
``$ONBOARD_VLM_CORPUS``), or the image files of ``--image_dir``; at the processor's geometry (bicubic, antialiased,
uint8) and ``--budget`` soft tokens.

    python scripts/check_quant_teacher.py --out $ONBOARD_VLM_OUT/checks/quant_teacher_e2b.json
    python scripts/check_quant_teacher.py --image_dir photos/ --out /tmp/quant_teacher_e2b.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

VAL_SOURCES = ("cc12m", "imagenet1k", "openimages", "sa1b", "text_rich/pixmo_docs")  # config/data_module/general_vision.yaml
TIE_FRACTION = 1e-3  # outputs allowed one int8 level apart (rounding ties)


def corpus_images(root: str, per_source: int, split: str = "val") -> list[tuple[str, torch.Tensor]]:
    """``(source, uint8 [3, H, W])``: ``per_source`` evenly spaced images of each val source (the corpus's own split)."""
    from onboard_vlm.data.corpus import ImageCorpusDataset

    out = []
    for src in VAL_SOURCES:
        ds = ImageCorpusDataset(os.path.join(root, src), split=split, limit=per_source)
        out += [(src, ds[i]["image"]) for i in range(len(ds))]
    return out


def folder_images(d: str) -> list[tuple[str, torch.Tensor]]:
    import numpy as np
    from PIL import Image

    files = sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    return [(os.path.basename(d.rstrip("/")), torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1).contiguous())
            for f in files]


def processor_view(img: torch.Tensor, budget: int) -> torch.Tensor:
    """The Gemma 4 processor's view of a uint8 image: resized to the budget's size (bicubic, antialias), in [0, 1]."""
    from onboard_vlm.geometry import apply_transform, target_size, to_unit_float
    from onboard_vlm.interfaces import TransformParams

    hw = tuple(img.shape[-2:])
    p = TransformParams(src_hw=hw, crop_box=None, hflip=False, target_hw=target_size(*hw, budget), token_budget=budget, degradations=())
    return to_unit_float(apply_transform(img, p))


def lm_distance(a: torch.Tensor, b: torch.Tensor) -> dict:
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return {"lm_cosine_mean": float(cos.mean()), "lm_cosine_min": float(cos.min()), "lm_relative_mse": float(((a - b) ** 2).mean() / (b**2).mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_id", default="google/gemma-4-E2B-it")
    p.add_argument("--corpus_root", default=None, help="default: $ONBOARD_VLM_CORPUS (scripts/paths.sh)")
    p.add_argument("--per_source", type=int, default=4, help="images per val source of the corpus")
    p.add_argument("--image_dir", default=None, help="image files instead of the corpus val split")
    p.add_argument("--budget", type=int, default=280)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    from onboard_vlm.geometry import build_teacher_patches
    from onboard_vlm.interfaces import POOLING_KERNEL
    from onboard_vlm.quant import QAT_MOBILE, W8A8Linear, activation_scale, clipped_linears, to_int8_grid
    from onboard_vlm.teachers.gemma4 import Gemma4Teacher, resolve_revision
    from onboard_vlm.utils.paths import project_env

    if a.image_dir:
        imgs, source = folder_images(a.image_dir), f"image files of {os.path.abspath(a.image_dir)}"
    else:
        root = a.corpus_root or project_env().get("ONBOARD_VLM_CORPUS")
        if not root or not os.path.isdir(root):
            p.error(f"no corpus at {root!r}: --corpus_root, $ONBOARD_VLM_CORPUS, or --image_dir")
        imgs, source = corpus_images(root, a.per_source), f"corpus val split ({root}), {a.per_source} per source"
    if not imgs:
        p.error("no images")
    res: dict = {"model_id": a.model_id, "mobile": "@".join(QAT_MOBILE[a.model_id]), "bf16_revision": resolve_revision(a.model_id),
                 "images": len(imgs), "image_source": source, "budget": a.budget, "checks": {}}
    dev = torch.device(a.device)
    fp = Gemma4Teacher(a.model_id, load="vision", dtype="float32").to(dev).eval()
    q = Gemma4Teacher(a.model_id, load="vision", dtype="float32", quant="google_w8a8").to(dev).eval()
    path = hf_hub_download(QAT_MOBILE[a.model_id][0], "model.safetensors", revision=QAT_MOBILE[a.model_id][1])

    # scales: the student rule on the bf16 clip bounds vs Google's stored activation scales
    worst, n = 0.0, 0
    ours = {k.removesuffix(".linear"): m for k, m in q.vision_tower.named_modules() if isinstance(m, W8A8Linear)}
    for name, w in clipped_linears(fp.vision_tower):
        for side in ("input", "output"):
            rule = activation_scale(float(getattr(w, f"{side}_min")), float(getattr(w, f"{side}_max")))
            worst, n = max(worst, abs(rule / float(getattr(ours[name], f"{side}_scale")) - 1)), n + 1
    res["checks"]["scales"] = {"ok": worst < 5e-3, "ranges": n, "worst_relative_difference": worst,
                               "what": "activation scales from the bf16 clip bounds vs Google's stored scales (bf16 rounding of the bounds: < 0.5%)"}

    # int8: Google's int8 weights are round(bf16 weight / weight_scale)
    bad, total = 0, 0
    bf = dict(fp.vision_tower.named_parameters())
    with safe_open(path, "pt") as f:
        for k in f.keys():
            if k.startswith("model.vision_tower.") and k.endswith(".linear.weight"):
                qi, s = f.get_tensor(k), f.get_tensor(k[:-6] + "weight_scale")
                w = bf[k[len("model.vision_tower."):]].detach().cpu().to(torch.bfloat16).float()
                bad += int((torch.round(w / s).clamp(-128, 127).to(torch.int8) != qi).sum())
                total += qi.numel()
    res["checks"]["int8"] = {"ok": bad == 0, "mismatched": bad, "weights": total,
                             "what": "Google's int8 weights == round(bf16 weight / weight_scale) of the bf16 release"}

    # transformers' own loading of Google's mobile model: its vision tower and embed_vision
    hf_tower = mobile_embed = None
    try:
        from onboard_vlm.quant import load_google_mobile_vlm

        hf = load_google_mobile_vlm(a.model_id, dtype=torch.float32)
        hf_tower, mobile_embed = hf.model.vision_tower.to(dev).eval(), hf.model.embed_vision.to(dev).eval()
        del hf
    except Exception as e:  # noqa: BLE001
        import transformers

        res["checks"]["layers"] = {"ok": False, "error": f"transformers {transformers.__version__} cannot load {'@'.join(QAT_MOBILE[a.model_id])}: "
                                   f"{type(e).__name__}: {str(e)[:300]}", "what": "needs a transformers with the 'gemma' quantizer (5.23 has it)"}
    theirs = {}
    if hf_tower is not None:
        theirs = {k.removesuffix(".linear"): m for k, m in hf_tower.named_modules() if type(m).__name__ == "QuantizedLinear"}
        if set(theirs) != set(ours):
            res["checks"]["layers"] = {"ok": False, "error": f"{len(theirs)} QuantizedLinear in transformers' tower vs {len(ours)} W8A8 linears in ours; "
                                       f"only in one: {sorted(set(theirs) ^ set(ours))[:6]}", "what": "the two towers' quantized layers line up"}
            theirs = {}

    # layers: our layer on transformers' layer input, inside transformers' tower; int8 activation use of every input
    stats = defaultdict(lambda: [0, 0, 0.0, 0, 0])  # layer -> [outputs, one-level differences, max difference in levels, inputs, zero inputs]

    def hook(name: str):
        def f(mod, inputs, output):
            x, m = inputs[0], ours[name]
            with torch.no_grad():
                d = ((m(x.float()) - output.float()).abs() / m.output_scale).flatten()
                z = to_int8_grid(x.float(), m.input_scale) == 0
            s = stats[name]
            s[0] += d.numel()
            s[1] += int((d > 0.5).sum())
            s[2] = max(s[2], float(d.max()))
            s[3] += z.numel()
            s[4] += int(z.sum())
        return f

    handles = [m.register_forward_hook(hook(k)) for k, m in theirs.items()]
    toks = {"bf16": [], "ours": [], "transformers": []}
    groups = []
    with torch.no_grad():
        for src, img in imgs:
            pv, pos = build_teacher_patches([processor_view(img, a.budget)], max_patches=a.budget * POOLING_KERNEL**2)
            pv, pos = pv.to(dev), pos.to(dev)
            toks["bf16"].append(fp.vision_tower(pixel_values=pv, pixel_position_ids=pos).last_hidden_state.float())
            toks["ours"].append(q.vision_tower(pixel_values=pv, pixel_position_ids=pos).last_hidden_state.float())
            if hf_tower is not None:
                toks["transformers"].append(hf_tower(pixel_values=pv, pixel_position_ids=pos).last_hidden_state.float())
            groups += [src] * toks["bf16"][-1].shape[0]
        for h in handles:
            h.remove()
        T = {k: torch.cat(v) for k, v in toks.items() if v}
        L = {k: fp.project_to_lm(v).float() for k, v in T.items()}  # the bf16 embed_vision: the evaluation VLM's
        M = {k: mobile_embed(v.to(mobile_embed.embedding_projection.weight.dtype)).float() for k, v in T.items()} if mobile_embed is not None else {}

    if stats:
        outs, ties, worst = sum(s[0] for s in stats.values()), sum(s[1] for s in stats.values()), max(s[2] for s in stats.values())
        ok = len(stats) == len(ours) and worst <= 1.0 + 1e-3 and ties <= TIE_FRACTION * outs
        res["checks"]["layers"] = {"ok": ok, "layers": len(stats), "outputs": outs, "one_level_apart": ties, "fraction_apart": ties / outs,
                                   "max_difference_in_levels": worst, "what": "our W8A8 linear vs transformers' QuantizedLinear on the same input, "
                                   f"every layer: at most one int8 output level apart, in at most {TIE_FRACTION:g} of the outputs"}
        zf = {k: s[4] / s[3] for k, s in stats.items()}
        top = sorted(zf, key=zf.get, reverse=True)[:5]
        res["int8_zero_input_fraction"] = {"mean_over_layers": sum(zf.values()) / len(zf), "max": zf[top[0]], "highest": {k: zf[k] for k in top}}
    if "transformers" in T:
        res["checks"]["end2end"] = {"ok": None, "info": True, "ours_vs_transformers": lm_distance(L["ours"], L["transformers"]),
                                    "transformers_vs_bf16": lm_distance(L["transformers"], L["bf16"]), "ours_vs_bf16": lm_distance(L["ours"], L["bf16"]),
                                    "what": "LM-input space (bf16 embed_vision): our tower vs transformers', both vs the bf16 tower"}
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    res["checks"]["distance"] = {"ok": None, "info": True, "tokens": int(T["bf16"].shape[0]), **lm_distance(L["ours"], L["bf16"]),
                                 "per_source": {g: lm_distance(L["ours"][ix], L["bf16"][ix]) for g, ix in by.items()},
                                 "what": "Google's W8A8 tower vs the bf16 tower, after the bf16 embed_vision (the evaluation VLM's)"}
    if M:
        res["checks"]["distance"]["mobile_embed_vision"] = lm_distance(M["ours"], M["bf16"])
        res["checks"]["distance"]["mobile_vs_bf16_embed_vision_on_bf16_tower"] = lm_distance(M["bf16"], L["bf16"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["checks"].items():
        tag = "INFO" if v.get("info") else "PASS" if v["ok"] else "FAIL"
        print(f"{tag:<5} {k:<9} {json.dumps({x: y for x, y in v.items() if x not in ('ok', 'what', 'info', 'per_source')})}")
    if "int8_zero_input_fraction" in res:
        print(f"INFO  int8      inputs rounded to 0: {json.dumps(res['int8_zero_input_fraction'])}")
    print(f"-> {a.out}")
    sys.exit(1 if any(v.get("ok") is False for v in res["checks"].values()) else 0)


if __name__ == "__main__":
    main()
