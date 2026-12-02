"""Synthetic lmms-eval output dirs (results json + per-question samples, lmms-eval's format) for teacher / blind /
identity, with reported scores from lmms-eval's own aggregations; identity's GQA report is deliberately wrong.

    python tests/lmms_fixture.py <out dir>        (in an environment with lmms-eval)
"""
import json, os, random, sys
from lmms_eval.tasks.mme import utils as mme
from lmms_eval.tasks.mmvp import utils as mmvp
from lmms_eval.tasks.pope import utils as pope
from lmms_eval.tasks.mmmu import utils as mmmu
from lmms_eval.tasks.seedbench import utils as seed
from lmms_eval.tasks.mmstar import utils as mmstar
from lmms_eval.tasks.cv_bench import utils as cvb

out, seed_ = sys.argv[1], 0
def per_question(task, i, p, rng):
    ok = rng.random() < p
    if task == "mme":  # 2 questions per image; perception category for the first 40 images, then cognition
        img, cat = i // 2, ("existence" if i < 80 else "code_reasoning")
        key = "mme_perception_score" if i < 80 else "mme_cognition_score"
        return {key: {"question_id": f"img{img}.jpg", "category": cat, "score": float(ok)}}
    if task == "mmvp":
        r = {"index": i, "pair_index": i // 2, "pred": "x", "pred_letter": "a", "gt": "a", "is_correct": ok}
        return {"mmvp_accuracy": r, "mmvp_pair_accuracy": r}
    if task == "pope":
        gt = "yes" if i % 2 else "no"
        return {"pope_f1_score": {"question_id": i, "prediction": gt if ok else ("no" if gt == "yes" else "yes"), "ground_truth": gt}}
    if task == "mmmu_val":
        return {"mmmu_acc": {"id": f"validation_Art_{i}", "subdomain": "Art", "question_type": "multiple-choice", "answer": "A", "parsed_pred": "A" if ok else "B"}}
    if task == "seedbench":
        return {"seed_image": {"question_id": i, "pred": "A" if ok else "B", "answer": "A"}}
    if task == "mmstar":
        return {"average": {"question_id": i, "l2_category": "x", "score": float(ok)}}
    if task == "cv_bench_2d":
        return {"cv_bench_acc": {"is_correct": ok}}
    if task == "ocrbench":
        return {"ocrbench_accuracy": {"question_type": "Regular Text Recognition", "score": int(ok)}}
    return {{"gqa": "exact_match", "docvqa_val": "anls"}[task]: float(ok) if task == "gqa" else (0.9 if ok else 0.1)}

def reported(task, recs, metric):
    vals = [r[metric] for r in recs if metric in r]
    f = {"mme": mme.mme_aggregate_results, "mmvp": mmvp.mmvp_aggregate_pair_results, "pope": pope.pope_aggregate_f1_score,
         "mmmu_val": mmmu.mmmu_aggregate_results, "seedbench": seed.seed_aggregation_result, "mmstar": mmstar.mmstar_aggregate_results,
         "cv_bench_2d": cvb.cv_bench_aggregate_results}.get(task)
    if task == "ocrbench":
        return sum(v["score"] for v in vals) / 1000
    return f(vals) if f else sum(vals) / len(vals)

HEAD = {"mme": "mme_perception_score", "mmvp": "mmvp_pair_accuracy", "pope": "pope_f1_score", "mmmu_val": "mmmu_acc", "seedbench": "seed_image",
        "mmstar": "average", "cv_bench_2d": "cv_bench_acc", "ocrbench": "ocrbench_accuracy", "gqa": "exact_match", "docvqa_val": "anls"}
for model, p in (("teacher", 0.8), ("identity", 0.75), ("blind", 0.3)):
    d = os.path.join(out, model, "eval", "lmms", "gemma4")
    os.makedirs(d, exist_ok=True)
    rng = random.Random(model)
    results = {}
    for task, metric in HEAD.items():
        n = 120 if task != "ocrbench" else 200
        recs = [{"doc_id": i, "target": "", "resps": ["x"], "filtered_resps": "x", **per_question(task, i, p, rng)} for i in range(n)]
        with open(os.path.join(d, f"20261202_samples_{task}.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")
        val = reported(task, recs, metric)
        if model == "identity" and task == "gqa":
            val += 0.05  # a mismatched report: must come out INVALID
        results[task] = {f"{metric},none": val}
    json.dump({"results": results}, open(os.path.join(d, "20261202_results.json"), "w"))
print("fixture in", out)
