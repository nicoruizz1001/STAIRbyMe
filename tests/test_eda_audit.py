"""Tests for answer-twin detection, heading positions, label-audit helpers and EDA statistics."""

import pandas as pd
import pytest

from adaptive_stair.data import eda
from adaptive_stair.data.label_audit import answer_support, draw_sample, evidence, evidence_offset, summarize
from adaptive_stair.data.leakage import add_answer_groups
from adaptive_stair.data.toc import heading_position


def test_heading_position_tolerates_line_breaks_and_case():
    text = "end of the last section.\n2.9\nLitigation Alternatives\nArbitration is..."
    assert heading_position((2, 9), "Litigation Alternatives", text) == text.index("2.9")
    wrapped = "intro text\nPROTONOTATION/\nSHORTHAND: RHYTHM\nAND METER\nbody"
    assert heading_position((10, 4), "Protonotation/Shorthand: Rhythm and Meter", wrapped) == wrapped.index("PROTO")
    assert heading_position((1, 1), "Missing Heading", "nothing here") is None


def test_heading_position_does_not_match_inside_longer_number():
    text = "see 12.1 Soil water for details.\n2.1 Soil water\nbody"
    assert heading_position((2, 1), "Soil water", text) == text.index("\n2.1") + 1


def _queries(rows):
    return pd.DataFrame(rows, columns=["query_uid", "domain", "split", "answer", "gold_section_id"])


def test_answer_twins_found_across_splits():
    queries = _queries([
        ("d/train/0", "d", "train", "Sand, silt and clay.", "d/1.1"),
        ("d/test/0", "d", "test", "sand silt and clay", "d/1.1"),          # twin after normalization
        ("d/dev/0", "d", "dev", "Horizons are layers.", "d/1.2"),
        ("d/test/1", "d", "test", "Something new.", "d/1.3"),
        ("d/train/1", "d", "train", "No answer", "d/1.1"),
        ("d/test/2", "d", "test", "No answer", "d/1.2"),                  # "No answer" is never a twin
        ("e/test/0", "e", "test", "Sand, silt and clay.", "e/1.1"),       # other domain: not a twin
    ])
    out = add_answer_groups(queries).set_index("query_uid")
    assert out.loc["d/train/0", "answer_group"] == out.loc["d/test/0", "answer_group"]
    assert out.loc["d/test/0", "twin_in_train"] and not out.loc["d/test/0", "test_twin_free"]
    assert out.loc["d/test/1", "test_twin_free"]
    assert out.loc["d/test/2", "is_no_answer"] and out.loc["d/test/2", "test_twin_free"]
    assert out.loc["d/test/2", "answer_group_size"] == 1
    assert out.loc["e/test/0", "test_twin_free"]
    assert out.loc["d/dev/0", "dev_twin_free"]


def test_evidence_and_support():
    text = "Soil has layers. Sand drains quickly because pores are large. Clay holds water tightly."
    assert evidence("Why does sand drain?", "Large pores.", text, k=1) == "Sand drains quickly because pores are large."
    assert evidence_offset("Why does sand drain?", "Large pores.", text) == text.index("Sand")
    assert answer_support("large pores drains sand", text) == 1.0
    assert answer_support("large pores drain sand", text) == 0.75   # exact words, no stemming
    assert answer_support("the of", text) == 0.0


def test_draw_sample_is_stratified_and_reproducible():
    rows = [{"query_uid": f"d{d}/{s}/{i}", "domain": f"d{d}", "split": s, "query_id": i, "use_for_development": True}
            for d in range(2) for s in ("train", "dev", "test") for i in range(10)]
    queries = pd.DataFrame(rows)
    a = draw_sample(queries, {"train": 3, "dev": 1}, seed=1)
    assert a.groupby(["domain", "split"]).size().to_dict() == {("d0", "dev"): 1, ("d0", "train"): 3,
                                                               ("d1", "dev"): 1, ("d1", "train"): 3}
    assert a.equals(draw_sample(queries, {"train": 3, "dev": 1}, seed=1))


def test_summarize_requires_complete_valid_labels():
    sheet = pd.DataFrame({"domain": ["a", "a", "b"], "label": ["correct", "ambiguous", "correct"],
                          "underspecified": [True, False, False], "title_mismatch": [False, False, True],
                          "reviewer": "r"})
    summary = summarize(sheet)
    assert summary["overall"]["correct"]["count"] == 2
    assert summary["by_domain"]["b"]["title_mismatch"]["count"] == 1
    low, high = summary["overall"]["wrong"]["ci95"]
    assert low == 0.0 and 0 < high < 1
    with pytest.raises(ValueError, match="not annotated"):
        summarize(sheet.assign(label=["correct", "", "correct"]))
    with pytest.raises(ValueError, match="unknown labels"):
        summarize(sheet.assign(label=["correct", "maybe", "correct"]))


def test_eda_tables():
    documents = pd.DataFrame({
        "section_id": ["d/1.1", "d/1.2", "d/2.1"], "domain": "d", "depth": 2, "n_words": [100, 300, 50],
        "heading_text": ["Soil texture", "Soil water", "Nitrogen"], "text": ["Page | 1\nx", "y", "z"],
        "n_train_queries": [2, 0, 1], "n_test_queries": [3, 1, 1],
    })
    queries = pd.DataFrame({"query_uid": ["q1", "q2", "q3"], "domain": "d", "split": ["train", "test", "dev"],
                            "query": ["What is soil texture?", "How does it rain?", "Define nitrogen"],
                            "gold_section_id": ["d/1.1", "d/1.2", "d/2.1"]})
    coverage = eda.coverage_table(documents).loc["d"]
    assert coverage["sections_without_train"] == 1 and coverage["test_queries_on_uncovered"] == 1
    assert eda.page_furniture(documents).loc["d", "page_marker_lines"] == 1
    overlap = eda.query_overlap_with_title(queries, documents).loc["d"]
    assert overlap["train"] == 1.0 and overlap["test"] == 0.0 and overlap["dev"] == 1.0
