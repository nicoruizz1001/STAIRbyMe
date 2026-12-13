import pytest

from adaptive_stair.data.text import match_key, normalize_text
from adaptive_stair.data.toc import build_toc, parse_heading


@pytest.mark.parametrize("title, number, text", [
    ("1.3.1 The Journal", (1, 3, 1), "The Journal"),
    ("7. Let it Be Known! Sharing your Results", (7,), "Let it Be Known! Sharing your Results"),
    ("10.10 Tuning in to, and Notating, Inner Voices", (10, 10), "Tuning in to, and Notating, Inner Voices"),
    ("Preface", None, "Preface"),
])
def test_parse_heading(title, number, text):
    heading = parse_heading(title)
    assert (heading.number, heading.text) == (number, text)


def test_inferred_ancestors_are_flagged_not_named():
    toc = build_toc("finance", ["1.1 Intro", "1.3.1 The Journal"], "Accounting")

    assert toc.id_by_title == {"1.1 Intro": "finance/1.1", "1.3.1 The Journal": "finance/1.3.1"}
    chapter, sub = toc.nodes["finance/1"], toc.nodes["finance/1.3"]
    for node in (chapter, sub):
        assert node.title is None and not node.in_corpus
        assert {"inferred_from_numbering", "title_unknown"} <= set(node.flags)
    assert toc.nodes["finance/1.3.1"].parent_id == "finance/1.3"
    assert toc.path_str("finance/1.3.1") == "Accounting > 1 > 1.3 > 1.3.1 The Journal"
    assert "preceding_sibling_missing" in sub.flags          # 1.2 is absent
    assert "parent_inferred" in toc.nodes["finance/1.3.1"].flags
    assert chapter.children == ["finance/1.1", "finance/1.3"]


def test_numeric_order_not_string_order():
    toc = build_toc("law", ["2.10 Trolls", "2.9 Alternatives", "2.1 Rights"])
    assert [n.node_id for n in toc.nodes.values()] == ["law", "law/2", "law/2.1", "law/2.9", "law/2.10"]
    assert [n.title for n in toc.sections()] == ["2.10 Trolls", "2.9 Alternatives", "2.1 Rights"]  # source order
    assert "out_of_order" in toc.nodes["law/2.9"].flags


def test_chapter_level_titles_have_depth_one():
    toc = build_toc("education", ["1. What is Action Research?", "2. Process"], "Action Research")
    node = toc.nodes["education/2"]
    assert (node.depth, node.parent_id, node.heading_text) == (1, "education", "Process")
    assert "parent_inferred" not in node.flags


def test_inferred_node_upgraded_when_its_row_appears_later():
    toc = build_toc("d", ["1.1.1 Leaf", "1.1 Parent"])
    node = toc.nodes["d/1.1"]
    assert node.in_corpus and node.title == "1.1 Parent"
    assert "title_unknown" not in node.flags
    assert "has_children_and_content" in node.flags


def test_duplicate_numbers_and_titles_rejected():
    with pytest.raises(ValueError, match="section number 1.1"):
        build_toc("d", ["1.1 A", "1.1 B"])
    with pytest.raises(ValueError, match="duplicate corpus title"):
        build_toc("d", ["1.1 A", "1.1 A"])


def test_unnumbered_heading_gets_fallback_id():
    toc = build_toc("d", ["1.1 A", "Glossary"])
    assert toc.id_by_title["Glossary"] == "d/u1"
    assert toc.nodes["d/u1"].flags == ["unnumbered_heading"]


def test_heading_flags():
    toc = build_toc("d", ["1.1 Closing Entries", "1.2 Closing Entries for Merchandising", "1.3 Summary",
                          "2.1 Short-Term Note", "2.2 Short-Term Notes", "3.1 Soil"])
    flags = {node_id: set(node.flags) for node_id, node in toc.nodes.items()}
    assert "prefix_heading" in flags["d/1.1"] and "prefix_heading" in flags["d/1.2"]
    assert "generic_heading" in flags["d/1.3"]
    assert "confusable_heading" in flags["d/2.1"]
    assert flags["d/3.1"] == {"parent_inferred"}


def test_normalize_text():
    raw = "Stockholders’ Equity — “quoted”\r\n\r\n\r\n\tNext  line \n"
    assert normalize_text(raw) == "Stockholders' Equity - \"quoted\"\n\nNext line"
    assert match_key("What is Maslow’s  Hierarchy?") == match_key("what is maslow's hierarchy")
