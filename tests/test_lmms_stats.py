"""scripts/lmms_stats.py: suite statistics with lmms-eval's own aggregations. The fixture test needs lmms-eval; in its
environment (onboardvlm-lmms) run: python -m pytest -p no:hydra_pytest tests/test_lmms_stats.py (hydra's pytest plugin
imports omegaconf, which lmms-eval's antlr4 4.13 breaks)."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("lmms_stats", os.path.join(ROOT, "scripts", "lmms_stats.py"))
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)


def test_units_are_mme_images_and_mmvp_pairs():
    mme = {i: {"question_id": f"img{i // 2}", "category": "count", "score": 1.0} for i in range(6)}
    assert sorted(len(v) for v in ls.units("mme", mme).values()) == [2, 2, 2]
    mmvp = {i: {"pair_index": i // 2, "is_correct": True} for i in range(4)}
    assert len(ls.units("mmvp", mmvp)) == 2
    assert len(ls.units("gqa", {i: 1.0 for i in range(5)})) == 5


def test_resampled_units_get_fresh_ids():
    vals = {i: {"pair_index": i // 2, "is_correct": True} for i in range(4)}
    groups = ls.units("mmvp", vals)
    keys = sorted(groups)
    out = ls.resample_values("mmvp", vals, groups, [keys[0], keys[0], keys[1]])  # pair 0 drawn twice
    ids = [v["pair_index"] for v in out]
    assert len(out) == 6 and len(set(ids)) == 3 and all(ids.count(i) == 2 for i in set(ids))


def test_holm():
    assert ls.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_against_lmms_eval_aggregations(tmp_path):
    pytest.importorskip("lmms_eval")
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "lmms_fixture.py"), str(tmp_path / "fx")], check=True, cwd=tmp_path)
    m = [f"--model={n}={tmp_path / 'fx' / n / 'eval' / 'lmms'}" for n in ("teacher", "blind", "identity")]
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "lmms_stats.py"), *m, "--reference", "teacher", "--blind", "blind",
                        "--out", str(tmp_path / "out"), "--n_boot", "200"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0  # the deliberately wrong GQA report
    res = json.load(open(tmp_path / "out" / "suite.json"))
    assert res["invalid"] == [x for x in res["invalid"] if x.startswith("gqa [identity]")] and len(res["invalid"]) == 1
    rows = {(x["benchmark"], x["model"]): x for x in res["rows"]}
    assert rows[("ocrbench", "teacher")]["valid"] and rows[("ocrbench", "blind")]["valid"]  # state reset between calls
    assert rows[("mme", "identity")]["valid"] and "diff" in rows[("mme", "identity")] and "diff" in rows[("mmvp", "identity")]
