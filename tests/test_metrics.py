"""Hand-calculated metric tests and edge cases (roadmap 3.4)."""

import math

import pandas as pd
import pytest

from adaptive_stair.eval.metrics import (
    candidate_recall, dedup_ranking, hit_at_k, ndcg_at_k, query_metrics, recall_at_k, reciprocal_rank,
    score_predictions, summarize,
)

VALID = {"d/1", "d/2", "d/3", "d/4", "d/5"}


def test_dedup_keeps_first_occurrence():
    assert dedup_ranking(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    assert dedup_ranking(None) == []


@pytest.mark.parametrize("k, hit, rr", [(1, 0.0, 0.0), (2, 0.0, 0.0), (3, 1.0, 1 / 3), (5, 1.0, 1 / 3)])
def test_single_gold_at_rank_three(k, hit, rr):
    ranking = ["d/1", "d/2", "d/3", "d/4"]
    assert hit_at_k(ranking, "d/3", k) == hit
    assert recall_at_k(ranking, "d/3", k) == hit
    assert reciprocal_rank(ranking, "d/3", k) == pytest.approx(rr)


def test_ndcg_single_gold():
    # gold at rank 3: DCG = 1/log2(4) = 0.5, ideal = 1
    assert ndcg_at_k(["d/1", "d/2", "d/3"], "d/3", 3) == pytest.approx(0.5)
    assert ndcg_at_k(["d/3"], "d/3", 3) == 1.0
    assert ndcg_at_k(["d/1", "d/2", "d/3"], "d/3", 2) == 0.0


def test_multiple_relevant_sections():
    ranking = ["d/1", "d/2", "d/3", "d/4"]
    gold = {"d/2", "d/4", "d/5"}
    assert hit_at_k(ranking, gold, 1) == 0.0
    assert hit_at_k(ranking, gold, 2) == 1.0
    assert recall_at_k(ranking, gold, 4) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranking, gold) == pytest.approx(0.5)
    # DCG@4 = 1/log2(3) + 1/log2(5); ideal@4 with 3 relevant = 1 + 1/log2(3) + 1/log2(4)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3) + 0.5
    assert ndcg_at_k(ranking, gold, 4) == pytest.approx(dcg / ideal)


def test_missing_prediction_is_a_miss():
    m = query_metrics(None, "d/1", VALID)
    assert m["hit@1"] == m["hit@10"] == m["mrr@10"] == m["ndcg@3"] == 0.0
    assert m["missing"] == 1.0 and m["n_returned"] == 0.0
    assert query_metrics([], "d/1", VALID)["missing"] == 1.0


def test_invalid_ids_keep_their_rank():
    # the invalid ID at rank 1 is not removed, so the gold stays at rank 2
    m = query_metrics(["INVALID::foo", "d/1"], "d/1", VALID)
    assert m["hit@1"] == 0.0 and m["hit@3"] == 1.0
    assert m["mrr@10"] == pytest.approx(0.5)
    assert m["invalid_top1"] == 1.0 and m["n_invalid"] == 1.0


def test_section_from_another_domain_is_invalid():
    m = query_metrics(["other/1", "d/1"], "d/1", VALID)
    assert m["invalid_top1"] == 1.0


def test_duplicates_do_not_score_twice_and_short_rankings_are_not_padded():
    m = query_metrics(["d/2", "d/2", "d/1"], "d/1", VALID)
    assert m["mrr@10"] == pytest.approx(0.5)            # dedup moves d/1 to rank 2
    assert m["n_returned"] == 2.0
    assert query_metrics(["d/2"], "d/1", VALID)["hit@10"] == 0.0


def test_depth_cuts_the_ranking():
    ranking = [f"d/{i}" for i in range(20)]
    m = query_metrics(ranking, "d/15", {*ranking}, depth=10)
    assert m["hit@10"] == 0.0 and m["mrr@10"] == 0.0


def test_empty_gold_raises():
    with pytest.raises(ValueError):
        hit_at_k(["d/1"], set(), 1)


@pytest.fixture
def two_domain_predictions():
    docs = pd.DataFrame({"domain": ["a", "a", "b", "b"], "section_id": ["a/1", "a/2", "b/1", "b/2"]})
    preds = pd.DataFrame({
        "query_uid": ["q1", "q2", "q3", "q4"],
        "domain": ["a", "a", "a", "b"],
        "gold_section_id": ["a/1", "a/2", "a/1", "b/2"],
        "ranked_ids": [["a/1", "a/2"], ["a/1", "a/2"], ["a/2", "a/1"], ["b/1", "b/2"]],
    })
    return docs, preds


def test_macro_is_mean_of_domain_means(two_domain_predictions):
    docs, preds = two_domain_predictions
    per_query = score_predictions(preds, docs)
    s = summarize(per_query, latencies_ms=[1.0, 2.0, 3.0, 4.0])
    # domain a: hits@1 = 1,0,0 -> 1/3 ; domain b: 0 -> macro = 1/6, micro = 1/4
    assert s["micro"]["hit@1"] == pytest.approx(0.25)
    assert s["macro"]["hit@1"] == pytest.approx(1 / 6)
    assert s["counts"] == {"a": 3, "b": 1}
    # MRR: a = (1 + .5 + .5)/3, b = .5
    assert s["macro"]["mrr@10"] == pytest.approx(((2 / 3) + 0.5) / 2)
    assert s["latency_ms"]["median"] == pytest.approx(2.5)
    assert s["micro"]["invalid_rate@1"] == 0.0


def test_candidate_recall(two_domain_predictions):
    _, preds = two_domain_predictions
    assert candidate_recall(preds, 1) == pytest.approx(0.25)
    assert candidate_recall(preds, 2) == 1.0
