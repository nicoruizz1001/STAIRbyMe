"""Retriever interface, chunking, baselines and generative-output parsing (roadmap 3.1, 3.4-3.10)."""

import numpy as np
import pandas as pd
import pytest

from adaptive_stair.eval.runner import evaluate, save_predictions
from adaptive_stair.llm.prompts import build_messages
from adaptive_stair.llm.toc_text import OutputParser, build_domain_tocs, invalid_id
from adaptive_stair.retrievers.base import Ranking, aggregate_max, rank_by_score
from adaptive_stair.retrievers.chunking import _starts, token_windows, word_windows
from adaptive_stair.retrievers.lexical import BM25Retriever, tokenize
from adaptive_stair.retrievers.random_baseline import RandomRetriever
from adaptive_stair.retrievers.registry import build_retriever

DOCS = pd.DataFrame({
    "section_id": ["soil/1.1", "soil/1.2", "soil/2.1", "acct/1.1", "acct/1.2"],
    "domain": ["soil", "soil", "soil", "acct", "acct"],
    "title": ["1.1 Soil texture", "1.2 Soil horizons", "2.1 Soil water", "1.1 The ledger", "1.2 Trial balance"],
    "text": ["Sand silt and clay particles define the texture of a soil sample.",
             "Horizons are layers: the O horizon, the A horizon and the B horizon.",
             "Water moves through pores by capillary action and gravity drainage.",
             "A ledger records every account and its debit and credit entries.",
             "A trial balance lists debit and credit totals to check they are equal."],
})
QUERIES = pd.DataFrame({
    "query_uid": ["soil/dev/0", "soil/dev/1", "acct/dev/0"],
    "domain": ["soil", "soil", "acct"],
    "query": ["what are soil horizons layers", "how does water drain through pores", "check debit credit totals"],
    "gold_section_id": ["soil/1.2", "soil/2.1", "acct/1.2"],
})
TOC = pd.DataFrame([
    {"node_id": "soil", "heading_text": "Intro to Soil", "domain": "soil", "number": None, "depth": 0, "parent_id": None,
     "title": "Intro to Soil", "in_corpus": False, "children": ["soil/1", "soil/2"]},
    {"node_id": "soil/1", "heading_text": None, "domain": "soil", "number": "1", "depth": 1, "parent_id": "soil",
     "title": None, "in_corpus": False, "children": ["soil/1.1", "soil/1.2"]},
    {"node_id": "soil/1.1", "heading_text": "Soil texture", "domain": "soil", "number": "1.1", "depth": 2, "parent_id": "soil/1",
     "title": "1.1 Soil texture", "in_corpus": True, "children": []},
    {"node_id": "soil/1.2", "heading_text": "Soil horizons", "domain": "soil", "number": "1.2", "depth": 2, "parent_id": "soil/1",
     "title": "1.2 Soil horizons", "in_corpus": True, "children": []},
    {"node_id": "soil/2", "heading_text": None, "domain": "soil", "number": "2", "depth": 1, "parent_id": "soil",
     "title": None, "in_corpus": False, "children": ["soil/2.1"]},
    {"node_id": "soil/2.1", "heading_text": "Soil water", "domain": "soil", "number": "2.1", "depth": 2, "parent_id": "soil/2",
     "title": "2.1 Soil water", "in_corpus": True, "children": []},
])


# ------------------------------------------------------------------ interface helpers

def test_rank_by_score_breaks_ties_by_id():
    r = rank_by_score(["b", "a", "c"], np.array([1.0, 1.0, 2.0]), 3)
    assert r.section_ids == ["c", "a", "b"]
    assert r.scores == [2.0, 1.0, 1.0]


def test_aggregate_max_takes_best_chunk():
    sids, scores = aggregate_max(np.array(["x", "y", "x"], dtype=object), np.array([0.1, 0.5, 0.9]))
    assert dict(zip(sids, scores)) == {"x": 0.9, "y": 0.5}


def test_ranking_lengths_must_match():
    with pytest.raises(ValueError):
        Ranking(["a"], [])


# ------------------------------------------------------------------ chunking

def test_window_starts_cover_the_text():
    assert _starts(5, 10, 5) == [0]
    assert _starts(10, 4, 2) == [0, 2, 4, 6]
    assert _starts(11, 4, 4) == [0, 4, 7]          # last window ends at the end
    with pytest.raises(ValueError):
        _starts(10, 4, 5)


def test_word_windows_cover_every_word():
    text = " ".join(f"w{i}" for i in range(11))
    windows = word_windows(text, 4, 4)
    assert windows[0] == "w0 w1 w2 w3" and windows[-1] == "w7 w8 w9 w10"
    assert {w for win in windows for w in win.split()} == set(text.split())


class _CharTokenizer:
    """Fake tokenizer: one token per non-space character run of length <= 3."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        import re
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S{1,3}", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


def test_token_windows_respect_size_and_cover_text():
    text = "abcdef ghi jk lmnopq"
    tok = _CharTokenizer()          # tokens: abc def ghi jk lmn opq
    windows = token_windows(text, tok, size=4, stride=2)
    assert windows == ["abcdef ghi jk", "ghi jk lmnopq"]
    assert all(len(tok(w)["input_ids"]) <= 4 for w in windows)


# ------------------------------------------------------------------ baselines

def test_tokenize_drops_stop_words_and_case():
    assert tokenize("The Soil, and its WATER!") == ["soil", "water"]


@pytest.mark.parametrize("unit", ["section", "chunk"])
def test_bm25_finds_lexical_match_and_stays_in_domain(unit):
    retriever = BM25Retriever(unit=unit, chunk_words=5, chunk_stride=3).fit(DOCS)
    ranking = retriever.retrieve("capillary pores water", "soil", k=10)
    assert ranking.section_ids[0] == "soil/2.1"
    assert set(ranking.section_ids) == {"soil/1.1", "soil/1.2", "soil/2.1"}   # all of soil, nothing else
    assert len(set(ranking.section_ids)) == len(ranking.section_ids)          # one entry per section
    assert ranking.scores == sorted(ranking.scores, reverse=True)


def test_registry_sets_half_stride_for_chunks():
    r = build_retriever("bm25", {"unit": "chunk", "chunk_words": 100})
    assert r.chunk_stride == 50


def test_random_baseline_is_reproducible_and_complete():
    r = RandomRetriever(seed=1).fit(DOCS)
    a, b = r.retrieve("q", "soil", 10), r.retrieve("q", "soil", 10)
    assert a.section_ids == b.section_ids
    assert sorted(a.section_ids) == ["soil/1.1", "soil/1.2", "soil/2.1"]
    assert RandomRetriever(seed=2).fit(DOCS).retrieve("q", "acct", 1).section_ids[0].startswith("acct/")


def test_random_baseline_expected_recall():
    docs = pd.DataFrame({"section_id": [f"d/{i}" for i in range(20)], "domain": "d", "title": "t", "text": "x"})
    r = RandomRetriever().fit(docs)
    hits = [("d/0" in r.retrieve(f"query {i}", "d", 5).section_ids) for i in range(4000)]
    assert np.mean(hits) == pytest.approx(5 / 20, abs=0.03)


def test_runner_records_predictions_metrics_and_latency(tmp_path):
    retriever = BM25Retriever(unit="section").fit(DOCS)
    preds, per_query, summary = evaluate(retriever, QUERIES, DOCS, warmup=1)
    assert list(preds["query_uid"]) == list(QUERIES["query_uid"])
    assert (preds["latency_ms"] > 0).all()
    assert summary["micro"]["hit@1"] == 1.0
    assert summary["counts"] == {"acct": 1, "soil": 2}
    assert summary["run"]["index"]["n_units"] == 5
    save_predictions(preds, per_query, tmp_path / "p.parquet")
    back = pd.read_parquet(tmp_path / "p.parquet")
    assert {"ranked_ids", "scores", "hit@1", "latency_ms"} <= set(back.columns)


# ------------------------------------------------------------------ ToC text and generative-output parsing

def test_hierarchical_toc_marks_leaves_and_does_not_invent_titles():
    toc = build_domain_tocs(TOC)["soil"]
    assert toc.book_title == "Intro to Soil"
    assert toc.render("hierarchical").splitlines() == [
        "chapter 1", "  leaf 1.1 Soil texture", "  leaf 1.2 Soil horizons", "chapter 2", "  leaf 2.1 Soil water"]
    assert toc.render("flat").splitlines() == ["1.1 Soil texture", "1.2 Soil horizons", "2.1 Soil water"]
    assert toc.leaf_ids == ["soil/1.1", "soil/1.2", "soil/2.1"]


@pytest.mark.parametrize("text, sid, match", [
    ("1.2 Soil horizons", "soil/1.2", "title"),
    ("leaf 1.2 soil   HORIZONS\nbecause ...", "soil/1.2", "title"),
    ('"2.1 Soil water"', "soil/2.1", "title"),
    ("1.1 Soil textures", "soil/1.1", "number"),     # misspelt title, right leaf number
    ("1 Soil", None, "invalid"),                    # a chapter, not a leaf
    ("3.4 Rocks", None, "invalid"),                 # unknown number
    ("Soil horizons", None, "invalid"),             # no number, title not exact
    ("", None, "invalid"),
])
def test_output_parser(text, sid, match):
    parsed = OutputParser(build_domain_tocs(TOC)["soil"]).parse(text)
    assert (parsed.section_id, parsed.match) == (sid, match)


def test_invalid_placeholder_never_matches_a_section():
    assert invalid_id("3.4 Rocks").startswith("INVALID::")


def test_prompts_expose_only_the_intended_structure():
    toc = build_domain_tocs(TOC)["soil"]
    hier = build_messages("toc_hierarchical", toc.book_title, "q?", toc.render("hierarchical"))
    flat = build_messages("toc_flat", toc.book_title, "q?", toc.render("flat"))
    none = build_messages("no_toc", toc.book_title, "q?")
    assert "chapter 1" in hier[1]["content"] and "leaf" in hier[1]["content"]
    assert "chapter" not in flat[1]["content"] and "1.2 Soil horizons" in flat[1]["content"]
    assert "Soil water" not in none[1]["content"]
    with pytest.raises(ValueError):
        build_messages("toc_flat", "b", "q")
