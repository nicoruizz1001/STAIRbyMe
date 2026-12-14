"""Processed SearchTome tables (roadmap 2.5-2.10).

``documents.parquet``  one row per corpus section (the retrievable unit), keyed by ``section_id``.
``queries.parquet``    one row per query, with ``gold_section_id`` and leakage columns.
``toc.parquet``        every ToC node, including the book root and inferred ancestors.

Use :func:`load_selection` to read the four named query selections of the evaluation policy
(protocol §4): ``train_eligible``, ``dev_selection``, ``test_primary`` and ``test_official``.
:func:`load_queries` reads whole splits. Both refuse the official test split unless asked
explicitly, so test queries cannot slip into development code by accident.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .searchtome import QUERY_SPLITS, SearchTomeDomain
from .text import match_key, normalize_text, word_count
from .toc import Toc, heading_position, number_str

DEV_SPLITS = ("train", "dev")
DOCUMENTS_FILE, QUERIES_FILE, TOC_FILE = "documents.parquet", "queries.parquet", "toc.parquet"
PAIRS_FILE = "query_duplicate_pairs.parquet"


def build_documents(dataset: SearchTomeDomain, toc: Toc, misaligned_share: float = 0.2) -> pd.DataFrame:
    """One row per corpus section.

    ``pre_heading_share`` is the share of the text that comes *before* the section's own heading. In
    finance and law the release cut sections at page boundaries, so a row can start with the end of the
    previous section. Rows above ``misaligned_share`` get ``boundary_misaligned``. The text is kept as is:
    the gold labels refer to these rows.
    """
    rows = []
    for node in toc.sections():
        section = dataset.sections_by_title[node.title]
        text = normalize_text(section.content)
        path = toc.path(node.node_id)
        position = heading_position(node.number, node.heading_text, text)
        pre_share = round(position / len(text), 3) if position is not None else None
        rows.append({
            "section_id": node.node_id,
            "doc_id": toc.domain,
            "domain": toc.domain,
            "number": number_str(node.number) if node.number else None,
            "depth": node.depth,
            "parent_id": node.parent_id,
            "parent_in_corpus": toc.nodes[node.parent_id].in_corpus,
            "path_ids": [n.node_id for n in path],
            "path": toc.path_str(node.node_id),
            "title": node.title,
            "heading_text": node.heading_text,
            "title_norm": normalize_text(node.title),
            "content": section.content,
            "text": text,
            "n_chars": len(text),
            "n_words": word_count(text),
            "content_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
            "heading_found": position is not None,
            "pre_heading_share": pre_share,
            "boundary_misaligned": pre_share is not None and pre_share > misaligned_share,
            "corpus_order": node.corpus_order,
            "toc_flags": list(node.flags),
        })
    return pd.DataFrame(rows)


def build_toc_table(toc: Toc) -> pd.DataFrame:
    return pd.DataFrame([{
        "node_id": n.node_id,
        "domain": n.domain,
        "number": number_str(n.number) if n.number else None,
        "depth": n.depth,
        "parent_id": n.parent_id,
        "title": n.title,
        "heading_text": n.heading_text,
        "in_corpus": n.in_corpus,
        "corpus_order": n.corpus_order,
        "children": list(n.children),
        "path": toc.path_str(n.node_id),
        "toc_flags": list(n.flags),
    } for n in toc.nodes.values()])


def build_queries(dataset: SearchTomeDomain, toc: Toc) -> pd.DataFrame:
    rows = []
    for split in QUERY_SPLITS:
        for q in dataset.queries_by_split[split]:
            rows.append({
                "query_uid": f"{q.domain}/{split}/{q.query_id}",
                "domain": q.domain,
                "split": split,
                "query_id": q.query_id,
                "query": normalize_text(q.query),
                "query_raw": q.query,
                "query_key": match_key(q.query),
                "gold_section_id": toc.id_by_title[q.gold_doc_title],
                "gold_doc_title": q.gold_doc_title,
                "answer": q.answer,
                "query_words": word_count(q.query),
            })
    return pd.DataFrame(rows)


def add_section_coverage(documents: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """Number of queries per section and split (training coverage, roadmap 2.11)."""
    counts = queries.pivot_table(index="gold_section_id", columns="split", values="query_uid", aggfunc="count")
    out = documents.copy()
    for split in QUERY_SPLITS:
        column = counts[split] if split in counts else pd.Series(dtype=float)
        out[f"n_{split}_queries"] = out["section_id"].map(column).fillna(0).astype(int)
    return out


def validate(documents: pd.DataFrame, queries: pd.DataFrame, toc: pd.DataFrame,
             expected_counts: dict[str, dict[str, int]], min_section_words: int) -> tuple[list[str], dict[str, Any]]:
    """Roadmap 2.8. Returns ``(errors, warnings)``. Any error must stop the pipeline."""
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    for name, frame, key in (("documents", documents, "section_id"), ("queries", queries, "query_uid"),
                             ("toc", toc, "node_id")):
        dupes = frame[key][frame[key].duplicated()].tolist()
        check(not dupes, f"{name}: duplicate {key} {dupes[:5]}")
    for column in ("section_id", "doc_id", "domain", "depth", "parent_id", "title", "text", "content_sha1"):
        check(documents[column].notna().all(), f"documents: missing values in {column}")
    for column in ("query_uid", "domain", "split", "query", "gold_section_id", "answer"):
        check(queries[column].notna().all(), f"queries: missing values in {column}")
    check((documents["n_words"] > 0).all(), "documents: empty section text after normalization")
    check((queries["query"].str.len() > 0).all(), "queries: empty query after normalization")
    check((queries["answer"].str.strip().str.len() > 0).all(), "queries: empty answer")

    unknown_gold = sorted(set(queries["gold_section_id"]) - set(documents["section_id"]))
    check(not unknown_gold, f"queries: gold_section_id not in documents {unknown_gold[:5]}")
    cross_domain = queries["gold_section_id"].str.split("/").str[0] != queries["domain"]
    check(not cross_domain.any(), "queries: gold section from another domain")
    unknown_parents = sorted(set(toc["parent_id"].dropna()) - set(toc["node_id"]))
    check(not unknown_parents, f"toc: unknown parent_id {unknown_parents[:5]}")
    in_corpus = set(toc.loc[toc["in_corpus"], "node_id"])
    check(in_corpus == set(documents["section_id"]), "toc: in_corpus nodes differ from documents")
    bad_paths = [sid for sid, domain, path in zip(documents["section_id"], documents["domain"], documents["path_ids"])
                 if path[0] != domain or path[-1] != sid]
    check(not bad_paths, f"documents: path_ids must run from the book root to the section {bad_paths[:5]}")

    for domain, expected in expected_counts.items():
        got = {"corpus": int((documents["domain"] == domain).sum())}
        got.update({s: int(((queries["domain"] == domain) & (queries["split"] == s)).sum()) for s in QUERY_SPLITS})
        check(got == expected, f"{domain}: counts {got} != expected {expected}")

    if {"test_twin_free", "dev_twin_free", "use_for_development"} <= set(queries.columns):
        split = queries["split"]
        expanded = {
            "use_for_development": split.isin(["train", "dev"]) & ~queries["near_dup_of_test"],
            "dev_twin_free": (split == "dev") & ~queries["twin_in_train"] & ~queries["dev_overlaps_train"],
            "test_twin_free": (split == "test") & ~queries["twin_in_train"] & ~queries["twin_in_dev"]
                              & ~queries["overlaps_train_dev"],
        }
        for column, mask in expanded.items():
            check(bool((queries[column] == mask).all()), f"queries: {column} differs from {FLAG_DEFINITIONS[column]}")

    duplicate_content = documents[documents.duplicated(["domain", "content_sha1"], keep=False)]
    check(duplicate_content.empty, f"documents: identical text in {duplicate_content['section_id'].tolist()}")

    short = documents.loc[documents["n_words"] < min_section_words, ["section_id", "n_words"]]
    same_record = queries.duplicated(["domain", "split", "query_key", "gold_section_id"], keep=False)
    warnings = {
        "short_sections": short.to_dict("records"),
        "duplicate_query_records_within_split": int(same_record.sum()),
        "sections_without_train_queries": documents.loc[documents["n_train_queries"] == 0, "section_id"].tolist(),
        "test_queries_on_sections_without_train_queries": int(queries.loc[queries["split"] == "test", "gold_section_id"]
                                                             .isin(documents.loc[documents["n_train_queries"] == 0,
                                                                                 "section_id"]).sum()),
    }
    return errors, warnings


# ---------------------------------------------------------------- loading


def load_documents(processed_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(processed_dir) / DOCUMENTS_FILE)


def load_toc(processed_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(processed_dir) / TOC_FILE)


@dataclass(frozen=True)
class QuerySelection:
    """A named, fixed set of query rows for one role in the SearchTome evaluation policy (protocol §4).

    A row is selected when ``split == self.split`` and every column in ``require`` is true.
    """

    name: str
    split: str
    require: tuple[str, ...]
    use: str

    @property
    def predicate(self) -> str:
        return " and ".join([f"split == '{self.split}'", *self.require])


# How the composite flags used in ``require`` are defined (leakage.annotate_queries, leakage.add_answer_groups).
FLAG_DEFINITIONS = {
    "use_for_development": "split in ('train', 'dev') and not near_dup_of_test",
    "dev_twin_free": "split == 'dev' and not twin_in_train and not dev_overlaps_train",
    "test_twin_free": "split == 'test' and not twin_in_train and not twin_in_dev and not overlaps_train_dev",
    "test_clean": "split == 'test' and not overlaps_train_dev   (wording check only; NOT the primary test subset)",
}

QUERY_SELECTIONS: dict[str, QuerySelection] = {s.name: s for s in (
    QuerySelection("train_eligible", "train", ("use_for_development",),
                   "fine-tuning and ranker/classifier training: all train rows not near-duplicating a test query"),
    QuerySelection("dev_selection", "dev", ("dev_twin_free", "use_for_development"),
                   "early stopping, hyper-parameters, RRF tuning, choosing the H3a comparator: eligible dev rows "
                   "with no detected overlap with train"),
    QuerySelection("test_primary", "test", ("test_twin_free",),
                   "primary SearchTome comparisons for H1, H2, H3a, H3b (final frozen run): test rows with no "
                   "detected overlap with train/dev under either detector"),
    QuerySelection("test_official", "test", (),
                   "secondary, paper-comparable report (final frozen run): the full official test split"),
)}


def selection_mask(queries: pd.DataFrame, name: str) -> pd.Series:
    """Boolean mask of the rows of ``queries`` that belong to selection ``name``."""
    if name not in QUERY_SELECTIONS:
        raise ValueError(f"unknown selection {name!r}; choose from {sorted(QUERY_SELECTIONS)}")
    selection = QUERY_SELECTIONS[name]
    mask = queries["split"] == selection.split
    for column in selection.require:
        mask &= queries[column].astype(bool)
    return mask


def selection_fingerprint(query_uids: Iterable[str]) -> str:
    """SHA-256 of the sorted ``query_uid`` values joined by newlines (UTF-8, trailing newline)."""
    return hashlib.sha256(("\n".join(sorted(query_uids)) + "\n").encode("utf-8")).hexdigest()


def describe_selections(queries: pd.DataFrame) -> dict[str, Any]:
    """Predicates, counts per domain and fingerprints of every selection, for MANIFEST.json."""
    out: dict[str, Any] = {}
    for name, selection in QUERY_SELECTIONS.items():
        rows = queries[selection_mask(queries, name)]
        out[name] = {
            "split": selection.split,
            "predicate": selection.predicate,
            "use": selection.use,
            "count": len(rows),
            "by_domain": {d: int(c) for d, c in rows.groupby("domain").size().sort_index().items()},
            "query_uid_sha256": selection_fingerprint(rows["query_uid"]),
        }
    return out


def load_selection(processed_dir: Path, name: str, *, allow_test: bool = False) -> pd.DataFrame:
    """Load one named selection from ``QUERY_SELECTIONS`` (protocol §4 evaluation policy).

    ``train_eligible`` and ``dev_selection`` are for development. ``test_primary`` and ``test_official`` are for
    the final frozen evaluation only and, like :func:`load_queries`, raise unless ``allow_test=True``.
    """
    if name not in QUERY_SELECTIONS:
        raise ValueError(f"unknown selection {name!r}; choose from {sorted(QUERY_SELECTIONS)}")
    if QUERY_SELECTIONS[name].split == "test" and not allow_test:
        raise PermissionError("The test split is held out for final evaluation; pass allow_test=True only there.")
    # read only the selection's split, so held-out rows are never loaded into a development process
    queries = pd.read_parquet(Path(processed_dir) / QUERIES_FILE, filters=[("split", "==", QUERY_SELECTIONS[name].split)])
    return queries[selection_mask(queries, name)].reset_index(drop=True)


def load_queries(processed_dir: Path, splits: Iterable[str] = DEV_SPLITS, *, allow_test: bool = False,
                 development_only: bool = True) -> pd.DataFrame:
    """Load queries for the given splits.

    The official test split is reserved for the frozen final evaluation (roadmap 2.10, 9.2).
    Asking for it raises unless ``allow_test=True``. With ``development_only`` (the default),
    train/dev rows flagged as near-duplicates of test queries are dropped.

    For SearchTome model selection use ``load_selection(processed_dir, "dev_selection")``: this function's
    dev rows still include queries with a paraphrase twin in train.
    """
    splits = tuple(splits)
    unknown = set(splits) - set(QUERY_SPLITS)
    if unknown:
        raise ValueError(f"unknown splits {sorted(unknown)}")
    if "test" in splits and not allow_test:
        raise PermissionError("The test split is held out for final evaluation; pass allow_test=True only there.")
    queries = pd.read_parquet(Path(processed_dir) / QUERIES_FILE, filters=[("split", "in", list(splits))])
    queries = queries[queries["split"].isin(splits)]
    if development_only:
        queries = queries[(queries["split"] == "test") | queries["use_for_development"]]
    return queries.reset_index(drop=True)
