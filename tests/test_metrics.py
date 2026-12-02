"""Official metric implementations."""

import math

import pytest

from onboard_vlm.eval.benchmarks import score_cvbench, score_egoschema, strip_answer_prefix
from onboard_vlm.eval.metrics import llm_judge as J
from onboard_vlm.eval.metrics.text import anls, average_precision, parse_choice
from onboard_vlm.eval.metrics.vqa import evalai_normalize, vqa_soft_accuracy


def test_vqa_accuracy_leave_one_out():
    assert vqa_soft_accuracy("cup", ["cup"] * 3 + ["mug"] * 7) == pytest.approx(1.0 * 3 / 10 * (2 / 3) / (2 / 3) * (2 / 3) + 7 / 10)
    # 2 matching annotators: 2 subsets see 1 match (1/3), 8 subsets see 2 matches (2/3) -> 0.6
    assert vqa_soft_accuracy("cup", ["cup"] * 2 + ["mug"] * 8) == pytest.approx(0.6)
    assert vqa_soft_accuracy("cup", ["cup"] * 10) == 1.0
    assert vqa_soft_accuracy("plate", ["cup"] * 10) == 0.0


def test_vqa_normalisation():
    assert evalai_normalize("Two dogs.") == "2 dogs"
    assert evalai_normalize("The Cup!") == "cup"
    assert evalai_normalize("dont know") == "don't know"
    assert vqa_soft_accuracy("Two.", ["2"] * 5 + ["two"] * 5) == 1.0
    assert vqa_soft_accuracy("Unanswerable", ["unanswerable"] * 10) == 1.0


def test_anls():
    assert anls("barclays center", ["Barclays Center"]) == 1.0
    assert anls("barclay center", ["barclays center"]) == pytest.approx(1 - 1 / 15)
    assert anls("something else", ["barclays center"]) == 0.0
    assert strip_answer_prefix("Answer: Barclays Center.") == "Barclays Center"


def test_parse_choice():
    assert parse_choice("B") == 1
    assert parse_choice("(C) the third one") == 2
    assert parse_choice("The answer is D.") == 3
    assert parse_choice("2", num_choices=5) == 2
    assert parse_choice("a blue car", choices=["a red car", "a blue car"]) == 1
    assert parse_choice("no idea", choices=["x", "y"]) == -1


def test_average_precision_matches_sklearn():
    scores = [0.9, 0.8, 0.8, 0.4, 0.3, 0.1]
    labels = [1, 0, 1, 1, 0, 0]
    sk = pytest.importorskip("sklearn.metrics")
    assert average_precision(scores, labels) == pytest.approx(sk.average_precision_score(labels, scores))
    assert math.isnan(average_precision([0.1], [0]))


def test_cvbench_official_overall():
    recs = []
    for src, n_correct, n in [("ADE20K", 3, 4), ("COCO", 1, 2), ("Omni3D", 2, 2)]:
        for i in range(n):
            recs.append({"prediction": "A" if i < n_correct else "B", "choices": ["x", "y"], "answer_index": 0, "category": "Count", "meta": {"source": src}})
    m = score_cvbench(recs)
    assert m["accuracy_2d"] == pytest.approx((0.75 + 0.5) / 2)
    assert m["accuracy_3d"] == 1.0
    assert m["cv_bench_overall"] == pytest.approx(((0.75 + 0.5) / 2 + 1.0) / 2)


def test_egoschema_only_scores_public_answers():
    recs = [
        {"prediction": "A", "choices": list("abcde"), "answer_index": 0},
        {"prediction": "B", "choices": list("abcde"), "answer_index": -1},
    ]
    m = score_egoschema(recs)
    assert m["num_scored"] == 1 and m["accuracy"] == 1.0


def test_judge_prompts_and_official_aggregations():
    qid, sys_p, user = J.egoblind_prompts("q1", "Where?", ["Left.", "", "On the left", None], "left")
    assert "Correct Answer1: nan" in user and "{'pred': 'yes', 'score': 4}" in user and "four standard answers" in sys_p
    _, _, user2 = J.egotextvqa_prompts("q2", "Which?", "Barclays\nCenter", "BARCLAYS")
    assert "Correct Answer: barclayscenter" in user2 and "Predicted Answer: barclays" in user2
    assert J.parse_judgement("{'pred': 'yes', 'score': 4}") == {"pred": "yes", "score": 4.0}
    assert J.parse_judgement("Sure! pred: no, score: 2")["pred"] == "no"
    j = {"a": {"pred": "yes", "score": 5}, "b": {"pred": "no", "score": 1}, "c": {"pred": "yes", "score": 3}}
    eb = J.egoblind_metrics(j, {"a": "Navigation.", "b": "navigation", "c": "safety warnings"})
    assert eb["navigation"]["accuracy"] == 0.5 and eb["overall"]["accuracy"] == pytest.approx(2 / 3)
    assert eb["overall"]["average_score"] == pytest.approx(3.0)
    et = J.egotextvqa_metrics(j, {"a": "location", "b": "location", "c": "others"})
    assert et["location"]["accuracy"] == 0.5 and et["overall"]["average_score"] == pytest.approx(3.0)


def test_cached_judge_resumes(tmp_path):
    calls = []

    def backend(system, user):
        calls.append(user)
        return "{'pred': 'yes', 'score': 5}"

    path = str(tmp_path / "cache.jsonl")
    items = [J.wearvqa_prompts("q1", "What?", "x", "x")]
    assert J.CachedJudge(backend, path).judge(items)["q1"]["pred"] == "yes"
    J.CachedJudge(backend, path).judge(items)
    assert len(calls) == 1


def test_parse_choice_numeric_options_are_matched_by_text():
    """CV-Bench Count options are numbers: an answer "3" is the option "3", not option index 3."""
    from onboard_vlm.eval.metrics.text import parse_choice

    opts = ["2", "3", "4", "5"]
    assert parse_choice("3", opts) == 1 and parse_choice("(B) 3", opts) == 1 and parse_choice("B", opts) == 1
    assert parse_choice("0", ["0", "1", "2"]) == 0 and parse_choice("7", opts) == -1
    assert parse_choice("2", ["left", "right", "up"]) == 2  # a digit is still an option number for text options
    assert parse_choice("right", ["left", "right"]) == 1


def test_rescore_rewrites_metrics_from_stored_predictions(tmp_path):
    import json

    from onboard_vlm.eval.runner import rescore

    d = tmp_path / "cvbench"
    d.mkdir()
    recs = [{"sample_id": str(i), "prediction": p, "raw_prediction": p, "choices": ["2", "3", "4", "5"], "answer_index": 1,
             "category": "Count", "meta": {"source": s}} for i, (p, s) in enumerate([("3", "ADE20K"), ("3", "COCO"), ("(B)", "Omni3D")])]
    (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (d / "metrics.json").write_text(json.dumps({"benchmark": "cvbench", "image_token_budget": 280, "cv_bench_overall": 0.0}))
    m = rescore(str(d))
    assert m["cv_bench_overall"] == 1.0 and m["num_unparsed"] == 0 and m["image_token_budget"] == 280
    assert len((d / "scored.jsonl").read_text().splitlines()) == 3


def test_parse_choice_reads_the_conclusion_of_a_reasoned_answer():
    from onboard_vlm.eval.metrics.text import parse_choice

    opts = ["2", "3", "4", "5"]
    assert parse_choice("Based on the image, there are three cars, so (A) is wrong. The answer is (B).", opts) == 1
    assert parse_choice("B. Three cars.", opts) == 1  # a letter at the start still wins
    assert parse_choice("Based on the image provided, I will", opts) == -1  # cut off before the answer: unreadable
