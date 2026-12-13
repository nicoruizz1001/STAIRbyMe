import json

import pytest

from adaptive_stair.data.searchtome import QUERY_SPLITS, load_searchtome_domain


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def snapshot(tmp_path):
    domain_dir = tmp_path / "natural_sciences"
    domain_dir.mkdir()
    _write_rows(domain_dir / "corpus.jsonl", [{"title": "1.1 Soil texture", "content": "Soil is classified by particle size."}])
    for split in QUERY_SPLITS:
        _write_rows(domain_dir / f"{split}.jsonl", [{
            "query_id": 0,
            "query": f"What is soil texture? ({split})",
            "gold_doc_title": "1.1 Soil texture",
            "answer": "It reflects the proportions of different particle sizes.",
        }])
    return tmp_path


def test_load_preserves_split_local_ids_and_exact_gold_titles(snapshot):
    dataset = load_searchtome_domain(snapshot, "natural_sciences")

    assert tuple(dataset.queries_by_split) == QUERY_SPLITS
    for split, rows in dataset.queries_by_split.items():
        query, = rows
        assert (query.domain, query.split, query.query_id) == ("natural_sciences", split, 0)
        assert query.query.endswith(f"({split})")
        section = dataset.sections_by_title[query.gold_doc_title]
        assert section.title == "1.1 Soil texture"


def test_load_rejects_duplicate_corpus_title(snapshot):
    path = snapshot / "natural_sciences" / "corpus.jsonl"
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"title": "1.1 Soil texture", "content": "Duplicate title."}) + "\n")

    with pytest.raises(ValueError, match=r"corpus\.jsonl:2: duplicate corpus title"):
        load_searchtome_domain(snapshot, "natural_sciences")


def test_load_rejects_unmatched_gold_title(snapshot):
    path = snapshot / "natural_sciences" / "dev.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row["gold_doc_title"] = "1.1 soil texture"
    _write_rows(path, [row])

    with pytest.raises(ValueError, match=r"dev\.jsonl:1: unknown gold_doc_title"):
        load_searchtome_domain(snapshot, "natural_sciences")
