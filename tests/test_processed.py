"""Unit tests for the processed tables and leakage audit, plus data tests on the real build (roadmap 2.13)."""

import json

import pandas as pd
import pytest

from adaptive_stair.data.leakage import add_answer_groups, annotate_queries, find_duplicate_pairs
from adaptive_stair.data.processed import (
    QUERY_SELECTIONS, add_section_coverage, build_documents, build_queries, build_toc_table, describe_selections,
    load_queries, load_selection, selection_fingerprint, selection_mask, validate,
)
from adaptive_stair.data.text import match_key
from adaptive_stair.data.searchtome import QUERY_SPLITS, load_searchtome_domain
from adaptive_stair.data.toc import build_toc
from adaptive_stair.utils.config import REPO_ROOT, load_yaml

SECTIONS = {"1.1 Soil texture": "Sand, silt and clay.  Texture  matters.",
            "1.2 Soil horizons": "Horizons are layers.",
            "2.1 Soil water": "Water moves through pores."}
QUERIES = {
    "train": [("What are the three soil particle sizes?", "1.1 Soil texture"),
              ("What is a soil horizon?", "1.2 Soil horizons")],
    "dev": [("How does water move in soil?", "2.1 Soil water")],
    "test": [("What are the three soil particle sizes?", "1.1 Soil texture"),   # exact duplicate of train/0
             ("Which layers form soil horizons?", "1.2 Soil horizons")],
}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def tables(tmp_path):
    domain_dir = tmp_path / "natural_sciences"
    domain_dir.mkdir()
    _write(domain_dir / "corpus.jsonl", [{"title": t, "content": c} for t, c in SECTIONS.items()])
    for split, rows in QUERIES.items():
        _write(domain_dir / f"{split}.jsonl", [{"query_id": i, "query": q, "gold_doc_title": g, "answer": "a"}
                                                for i, (q, g) in enumerate(rows)])
    dataset = load_searchtome_domain(tmp_path, "natural_sciences")
    toc = build_toc("natural_sciences", list(dataset.sections_by_title), "Soil Science")
    queries = build_queries(dataset, toc)
    documents = add_section_coverage(build_documents(dataset, toc), queries)
    pairs = find_duplicate_pairs(queries, threshold=0.85)
    return documents, annotate_queries(queries, pairs, True), build_toc_table(toc), pairs, tmp_path


def test_documents_and_queries_use_canonical_ids(tables):
    documents, queries, toc, _, _ = tables
    assert documents["section_id"].tolist() == ["natural_sciences/1.1", "natural_sciences/1.2", "natural_sciences/2.1"]
    assert documents.loc[0, "text"] == "Sand, silt and clay. Texture matters."
    assert documents.loc[0, "path"] == "Soil Science > 1 > 1.1 Soil texture"
    assert queries.loc[0, "query_uid"] == "natural_sciences/train/0"
    assert queries.loc[0, "gold_section_id"] == "natural_sciences/1.1"
    assert documents["n_train_queries"].tolist() == [1, 1, 0]
    assert set(toc["node_id"]) == {"natural_sciences", "natural_sciences/1", "natural_sciences/2", *documents["section_id"]}


def test_leakage_flags(tables):
    _, queries, _, pairs, _ = tables
    flags = queries.set_index("query_uid")
    assert len(pairs) == 1 and pairs.loc[0, "exact"] and pairs.loc[0, "same_gold"]
    assert flags.loc["natural_sciences/test/0", "overlaps_train_dev"]
    assert not flags.loc["natural_sciences/test/0", "test_clean"]
    assert flags.loc["natural_sciences/test/1", "test_clean"]
    assert flags.loc["natural_sciences/train/0", "near_dup_of_test"]
    assert not flags.loc["natural_sciences/train/0", "use_for_development"]
    assert flags.loc["natural_sciences/train/1", "use_for_development"]
    assert not flags.loc[flags["split"] == "test", "use_for_development"].any()


def test_near_duplicates_distinguish_numbers():
    queries = pd.DataFrame({
        "domain": "d", "query_uid": ["d/train/0", "d/test/0"], "split": ["train", "test"],
        "query": ["What is the instruction for step 1 of the activity?", "What is the instruction for step 2 of the activity?"],
        "query_key": ["a", "b"], "gold_section_id": "d/1.1",
    })
    assert find_duplicate_pairs(queries, threshold=0.95).empty


def test_validate_passes_and_catches_bad_gold(tables):
    documents, queries, toc, _, _ = tables
    expected = {"natural_sciences": {"corpus": 3, "train": 2, "dev": 1, "test": 2}}
    errors, warnings = validate(documents, queries, toc, expected, min_section_words=5)
    assert errors == []
    assert [s["section_id"] for s in warnings["short_sections"]] == ["natural_sciences/1.2", "natural_sciences/2.1"]
    assert warnings["sections_without_train_queries"] == ["natural_sciences/2.1"]

    broken = queries.copy()
    broken.loc[0, "gold_section_id"] = "natural_sciences/9.9"
    errors, _ = validate(documents, broken, toc, expected, min_section_words=5)
    assert any("gold_section_id not in documents" in e for e in errors)


def test_load_queries_guards_test_split(tables, tmp_path):
    _, queries, _, _, _ = tables
    queries.to_parquet(tmp_path / "queries.parquet", index=False)
    with pytest.raises(PermissionError):
        load_queries(tmp_path, ["train", "test"])
    development = load_queries(tmp_path)
    assert set(development["split"]) == {"train", "dev"}
    assert "natural_sciences/train/0" not in set(development["query_uid"])   # near-duplicate of a test query
    assert len(load_queries(tmp_path, ["test"], allow_test=True)) == 2


# ------------------------------------------------- evaluation-policy selections (protocol §4)

SELECTION_ROWS = [   # (uid, query, answer); every row in domain "d" with gold section d/1.1
    ("d/train/0", "What are the three soil particle sizes?", "sand silt clay"),
    ("d/train/1", "What is a soil horizon?", "a distinct layer"),
    ("d/train/2", "Why do roots need oxygen?", "respiration"),
    # dev/0: no twin or near-duplicate in train (dev_twin_free) but a duplicate of test/3 -> not use_for_development
    ("d/dev/0", "Which minerals hold phosphorus tightly in acid soils?", "iron oxides"),
    ("d/dev/1", "Where does leached nitrate end up?", "groundwater"),
    ("d/test/0", "What are the three soil particle sizes?", "particles"),             # wording detector only
    ("d/test/1", "Which layers form soil horizons?", "a distinct layer"),            # answer-twin detector only
    ("d/test/2", "How fast does water drain through sand?", "quickly"),              # no detected overlap
    ("d/test/3", "Which minerals hold phosphorus tightly in acid soils?", "iron oxides"),  # both detectors
]


@pytest.fixture
def selection_queries(tmp_path):
    queries = pd.DataFrame([{"query_uid": uid, "domain": "d", "split": uid.split("/")[1], "query": q,
                             "query_key": match_key(q), "gold_section_id": "d/1.1", "answer": a}
                            for uid, q, a in SELECTION_ROWS])
    pairs = find_duplicate_pairs(queries, threshold=0.85)
    queries = add_answer_groups(annotate_queries(queries, pairs, True))
    queries.to_parquet(tmp_path / "queries.parquet", index=False)
    return queries, tmp_path


def _uids(frame):
    return set(frame["query_uid"])


def test_selections_follow_policy(selection_queries):
    queries, path = selection_queries
    flags = queries.set_index("query_uid")
    assert flags.loc["d/test/0", "overlaps_train_dev"] and not flags.loc["d/test/0", "twin_in_train"]
    assert flags.loc["d/test/1", "twin_in_train"] and not flags.loc["d/test/1", "overlaps_train_dev"]

    assert _uids(load_selection(path, "train_eligible")) == {"d/train/1", "d/train/2"}   # train/0 duplicates test/0
    assert _uids(load_selection(path, "test_primary", allow_test=True)) == {"d/test/2"}
    assert _uids(load_selection(path, "test_official", allow_test=True)) == {f"d/test/{i}" for i in range(4)}


def test_dev_selection_requires_development_eligibility(selection_queries):
    queries, path = selection_queries
    dev0 = queries.set_index("query_uid").loc["d/dev/0"]
    assert dev0["dev_twin_free"] and not dev0["use_for_development"]
    assert _uids(load_selection(path, "dev_selection")) == {"d/dev/1"}


def test_test_clean_is_not_the_primary_subset(selection_queries):
    queries, _ = selection_queries
    clean = _uids(queries[queries["test_clean"]])
    assert clean == {"d/test/1", "d/test/2"}                     # wording check alone keeps the answer twin
    assert _uids(queries[selection_mask(queries, "test_primary")]) == {"d/test/2"}


def test_test_selections_are_guarded(selection_queries):
    _, path = selection_queries
    for name in ("test_primary", "test_official"):
        with pytest.raises(PermissionError):
            load_selection(path, name)
    with pytest.raises(ValueError):
        load_selection(path, "test")


def test_selection_fingerprint_is_order_free(selection_queries):
    queries, _ = selection_queries
    assert selection_fingerprint(["b", "a"]) == selection_fingerprint(["a", "b"]) != selection_fingerprint(["a"])
    described = describe_selections(queries)
    assert set(described) == set(QUERY_SELECTIONS)
    assert described["test_official"]["count"] == 4 and described["test_official"]["by_domain"] == {"d": 4}
    assert described["dev_selection"]["predicate"] == "split == 'dev' and dev_twin_free and use_for_development"


# ------------------------------------------------- data tests on the real processed build

PROCESSED = REPO_ROOT / "data" / "processed"
real_data = pytest.mark.skipif(not (PROCESSED / "queries.parquet").exists(),
                               reason="run scripts/build_processed.py first")


@real_data
def test_real_build_matches_manifest_and_config():
    from adaptive_stair.data.download import sha256_file
    manifest = json.loads((PROCESSED / "MANIFEST.json").read_text(encoding="utf-8"))
    source = load_yaml("configs/data.yaml")["searchtome"]
    assert manifest["source"]["revision"] == source["revision"]
    for entry in manifest["files"]:
        assert sha256_file(PROCESSED / entry["path"]) == entry["sha256"], entry["path"]


@real_data
def test_real_build_is_consistent():
    documents = pd.read_parquet(PROCESSED / "documents.parquet")
    queries = pd.read_parquet(PROCESSED / "queries.parquet")
    toc = pd.read_parquet(PROCESSED / "toc.parquet")
    data_cfg = load_yaml("configs/data.yaml")
    errors, _ = validate(documents, queries, toc, data_cfg["searchtome"]["expected_counts"],
                         data_cfg["processing"]["min_section_words"])
    assert errors == []
    assert len(documents) == 413 and len(queries) == 11466
    assert queries.groupby("split").size().to_dict() == {"dev": 1056, "test": 6005, "train": 4405}
    assert documents["section_id"].is_unique
    # Official splits are untouched: every raw query appears once with its original split and ID.
    for split in QUERY_SPLITS:
        ids = queries.loc[queries["split"] == split].groupby("domain")["query_id"]
        assert (ids.min() == 0).all() and (ids.max() + 1 == ids.size()).all()
    assert not queries.loc[queries["split"] == "test", "use_for_development"].any()


@real_data
def test_real_build_records_known_data_issues():
    """Pin the Phase 2 findings so a pipeline change that alters them is noticed."""
    documents = pd.read_parquet(PROCESSED / "documents.parquet")
    queries = pd.read_parquet(PROCESSED / "queries.parquet")
    assert documents["heading_found"].all()
    misaligned = documents[documents["boundary_misaligned"]].groupby("domain").size().to_dict()
    assert misaligned == {"finance": 43, "law": 13}
    test = queries[queries["split"] == "test"]
    assert int((test["twin_in_train"] | test["twin_in_dev"]).sum()) == 3924
    assert int(test["test_twin_free"].sum()) == 2031
    assert int(queries["is_no_answer"].sum()) == 22
    twins = queries[queries["answer_group_size"] == 2]
    assert (twins.groupby("answer_group")["gold_section_id"].nunique() == 1).all()


@real_data
def test_real_build_selection_counts_and_fingerprints():
    queries = pd.read_parquet(PROCESSED / "queries.parquet")
    counts = {name: int(selection_mask(queries, name).sum()) for name in QUERY_SELECTIONS}
    assert counts == {"train_eligible": 4350, "dev_selection": 482, "test_primary": 2031, "test_official": 6005}
    dev = queries[queries["split"] == "dev"]
    assert int(dev["dev_twin_free"].sum()) == 494                          # before the eligibility filter

    test = queries[queries["split"] == "test"]
    twin, wording = test["twin_in_train"] | test["twin_in_dev"], test["overlaps_train_dev"]
    assert (int(twin.sum()), int(wording.sum()), int((twin & wording).sum())) == (3924, 71, 21)
    primary = set(queries.loc[selection_mask(queries, "test_primary"), "query_uid"])
    assert primary == set(test.loc[~(twin | wording), "query_uid"])
    assert primary < set(queries.loc[selection_mask(queries, "test_official"), "query_uid"])
    assert int(test["test_clean"].sum()) == 5934

    manifest = json.loads((PROCESSED / "MANIFEST.json").read_text(encoding="utf-8"))["evaluation_selections"]
    assert manifest["dataset_revision"] == load_yaml("configs/data.yaml")["searchtome"]["revision"]
    assert manifest["selections"] == describe_selections(queries)
