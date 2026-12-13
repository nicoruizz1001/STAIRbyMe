"""Processed SearchTome tables (roadmap 2.5-2.10).

``documents.parquet``  one row per corpus section (the retrievable unit), keyed by ``section_id``.
``queries.parquet``    one row per query, with ``gold_section_id`` and leakage columns.
``toc.parquet``        every ToC node, including the book root and inferred ancestors.

Use :func:`load_queries` to read queries. It refuses the official test split unless asked
explicitly, so test queries cannot slip into development code by accident.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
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


def load_queries(processed_dir: Path, splits: Iterable[str] = DEV_SPLITS, *, allow_test: bool = False,
                 development_only: bool = True) -> pd.DataFrame:
    """Load queries for the given splits.

    The official test split is reserved for the frozen final evaluation (roadmap 2.10, 9.2).
    Asking for it raises unless ``allow_test=True``. With ``development_only`` (the default),
    train/dev rows flagged as near-duplicates of test queries are dropped.
    """
    splits = tuple(splits)
    unknown = set(splits) - set(QUERY_SPLITS)
    if unknown:
        raise ValueError(f"unknown splits {sorted(unknown)}")
    if "test" in splits and not allow_test:
        raise PermissionError("The test split is held out for final evaluation; pass allow_test=True only there.")
    queries = pd.read_parquet(Path(processed_dir) / QUERIES_FILE)
    queries = queries[queries["split"].isin(splits)]
    if development_only:
        queries = queries[(queries["split"] == "test") | queries["use_for_development"]]
    return queries.reset_index(drop=True)
