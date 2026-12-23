import json
import math

import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from textbookqa.evaluation.dataset import DatasetError, load_dataset
from textbookqa.evaluation.metrics import (abstention_prf, bootstrap_ci, hit_at_k, key_point_recall, latency_stats,
                                           mean_ignore_nan, paired_bootstrap_diff, precision_at_k, recall_at_k_pages, reciprocal_rank, token_f1)
from textbookqa.evaluation.report import df_to_markdown


def test_precision_recall_mrr_hand_computed():
    rel = [False, True, True, False, False]
    assert precision_at_k(rel, 1) == 0.0 and precision_at_k(rel, 2) == 0.5 and precision_at_k(rel, 5) == 0.4
    assert precision_at_k([True], 5) == 0.2                          # fewer results than K still divides by K
    assert reciprocal_rank(rel) == 0.5 and reciprocal_rank([False, False]) == 0.0 and reciprocal_rank([True]) == 1.0
    assert hit_at_k(rel, 1) == 0.0 and hit_at_k(rel, 2) == 1.0
    pages = [[3], [5, 6], [9]]
    assert recall_at_k_pages(pages, [5, 6, 7], 2) == pytest.approx(2 / 3)    # pages 5,6 covered; 7 not
    assert recall_at_k_pages(pages, [3], 1) == 1.0 and recall_at_k_pages(pages, [9], 2) == 0.0
    assert math.isnan(recall_at_k_pages(pages, [], 3))
    with pytest.raises(ValueError):
        precision_at_k(rel, 0)


def test_abstention_metrics_match_manual_counts_and_sklearn():
    should = [True, True, True, False, False, False, False, True]
    did = [True, False, True, True, False, False, False, True]
    r = abstention_prf(should, did)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (3, 1, 1, 3)
    assert r["precision"] == pytest.approx(3 / 4) and r["recall"] == pytest.approx(3 / 4) and r["f1"] == pytest.approx(0.75)
    assert r["precision"] == pytest.approx(precision_score(should, did)) and r["recall"] == pytest.approx(recall_score(should, did)) and r["f1"] == pytest.approx(f1_score(should, did))


def test_abstention_degenerate_cases_do_not_crash():
    assert abstention_prf([False, False], [False, False])["f1"] == 0.0     # nothing to abstain on
    r = abstention_prf([True, True], [False, False])
    assert r["recall"] == 0.0 and r["precision"] == 0.0 and r["fn"] == 2


def test_token_f1_and_key_point_recall():
    assert token_f1("Cloud computing provides elastic resources", "Cloud computing provides elastic resources") == 1.0
    assert token_f1("totally unrelated words here", "Cloud computing provides elastic resources") == 0.0
    assert 0 < token_f1("cloud computing provides resources", "cloud computing provides elastic scalable resources") < 1
    ans = "Rehost, replatform, repurchase and refactor are four of them. A hypervisor allocates CPU time and memory."
    assert key_point_recall(ans, ["rehost", "replatform", "retire", "retain"]) == 0.5
    assert key_point_recall(ans, ["allocates CPU time, memory"]) == 1.0
    assert key_point_recall("An availability of 99.99 percent allows 52.6 minutes", ["52.6 minutes"]) == 1.0
    assert key_point_recall("allows 8 hours", ["52.6 minutes"]) == 0.0
    assert math.isnan(key_point_recall("x", []))


def test_latency_stats_bootstrap_and_nan_handling():
    s = latency_stats([10, 20, 30, 40, 100])
    assert s["mean_ms"] == 40 and s["p50_ms"] == 30 and s["p95_ms"] == pytest.approx(88.0)
    assert math.isnan(latency_stats([])["mean_ms"]) and math.isnan(mean_ignore_nan([float("nan")]))
    vals = [0, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    lo, hi = bootstrap_ci(vals, seed=1)
    assert bootstrap_ci(vals, seed=1) == (lo, hi) and lo <= 0.7 <= hi and 0 <= lo < hi <= 1
    assert bootstrap_ci([0.5]) == (0.5, 0.5) and math.isnan(bootstrap_ci([])[0])


def test_markdown_table_helper():
    import pandas as pd
    md = df_to_markdown(pd.DataFrame({"a": ["x|y"], "b": [0.12345], "c": [float("nan")]}))
    assert "x\\|y" in md and "0.123" in md and "n/a" in md and df_to_markdown(pd.DataFrame()) == "_(no data)_"


# ------------------------------------------------------------------ dataset loading / validation
def write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return p


def test_sample_dataset_is_valid_and_balanced():
    from pathlib import Path
    ds = load_dataset(Path(__file__).resolve().parents[2] / "data" / "sample" / "eval_dataset_sample.json")
    assert ds.dataset_type == "synthetic_sample" and len(ds.questions) == 52 and ds.n_answerable == 39 and ds.n_unanswerable == 13
    assert {q.language for q in ds.questions} == {"en", "te"} and not ds.warnings
    assert all(q.gold_pages for q in ds.questions if q.answerable) and not any(q.gold_pages for q in ds.questions if not q.answerable)


def test_sample_gold_pages_actually_contain_the_key_points(extracted):
    """Guards the annotations: every key point must be findable on its gold pages of the real PDF."""
    from pathlib import Path
    from textbookqa.textutils import content_terms
    ds = load_dataset(Path(__file__).resolve().parents[2] / "data" / "sample" / "eval_dataset_sample.json")
    for q in ds.questions:
        if not q.answerable:
            continue
        terms = set()
        for p in q.gold_pages:
            terms |= set(content_terms(extracted.page(p).text))
        for kp in q.key_points:
            kt = set(content_terms(kp))
            assert len(kt & terms) / len(kt) >= 0.8, (q.id, kp)


def test_json_and_csv_loading(tmp_path):
    p = write(tmp_path, "d.json", {"dataset_name": "mine", "dataset_type": "real_annotated", "questions": [
        {"id": "a", "question": "What is X?", "answerable": True, "key_points": ["x is y"], "gold_pages": [4, 5]},
        {"id": "b", "question": "క్లౌడ్ అంటే ఏమిటి?", "answerable": False}]})
    ds = load_dataset(p)
    assert ds.name == "mine" and ds.dataset_type == "real_annotated" and ds.questions[0].gold_pages == [4, 5] and ds.questions[1].language == "te" and ds.questions[1].answerable is False
    csv_path = tmp_path / "d.csv"
    rows = ["id,question,language,answerable,reference_answer,key_points,gold_pages,category",
            '1,What is X?,en,yes,X is Y,x is y|y is z,"4; 5",def',
            "2,Who?,en,no,,,,"]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    c = load_dataset(csv_path)
    assert c.questions[0].key_points == ["x is y", "y is z"] and c.questions[0].gold_pages == [4, 5] and c.questions[1].answerable is False
    assert load_dataset(write(tmp_path, "bare.json", [{"id": "z", "question": "Q?", "answerable": True, "gold_pages": [1], "key_points": ["k"]}])).questions[0].id == "z"


@pytest.mark.parametrize("obj,msg", [
    ({"questions": []}, "no questions"),
    ({"questions": [{"id": "a", "question": "Q"}, {"id": "a", "question": "R"}]}, "Duplicate"),
    ({"questions": [{"id": "a", "question": "  "}]}, "empty text"),
    ({"questions": [{"id": "", "question": "Q"}]}, "non-empty"),
    ({"questions": [{"id": "a", "question": "Q", "gold_pages": ["x"]}]}, "integers"),
    ({"dataset_type": "bogus", "questions": [{"id": "a", "question": "Q"}]}, "dataset_type"),
])
def test_invalid_datasets_raise_clear_errors(tmp_path, obj, msg):
    with pytest.raises(DatasetError, match=msg):
        load_dataset(write(tmp_path, "bad.json", obj))


def test_dataset_warnings_and_file_errors(tmp_path):
    ds = load_dataset(write(tmp_path, "w.json", {"questions": [{"id": "a", "question": "Q?", "answerable": True}]}))
    assert any("gold_pages" in w for w in ds.warnings) and any("No unanswerable" in w for w in ds.warnings)
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.json")
    (tmp_path / "x.txt").write_text("hi")
    with pytest.raises(DatasetError, match="Unsupported"):
        load_dataset(tmp_path / "x.txt")
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(DatasetError, match="parse"):
        load_dataset(tmp_path / "broken.json")


def test_paired_bootstrap_detects_real_difference_and_not_noise():
    better = [1.0] * 30 + [0.0] * 10
    worse = [0.0] * 20 + [1.0] * 10 + [0.0] * 10          # system A wins on 20 questions, never loses
    r = paired_bootstrap_diff(better, worse, seed=3)
    assert r["n"] == 40 and r["mean_diff"] == pytest.approx(0.5) and r["ci_low"] > 0 and r["p_two_sided"] < 0.01
    same = paired_bootstrap_diff([1, 0, 1, 0] * 10, [0, 1, 0, 1] * 10, seed=3)       # symmetric swaps: mean difference 0
    assert same["mean_diff"] == 0 and same["ci_low"] < 0 < same["ci_high"] and same["p_two_sided"] > 0.5
    nan_safe = paired_bootstrap_diff([1.0, float("nan"), 0.0], [0.0, 1.0, 0.0])
    assert nan_safe["n"] == 2 and paired_bootstrap_diff([], [])["n"] == 0
    assert paired_bootstrap_diff([0.3, 0.5], [0.1, 0.2], seed=1) == paired_bootstrap_diff([0.3, 0.5], [0.1, 0.2], seed=1)   # deterministic
