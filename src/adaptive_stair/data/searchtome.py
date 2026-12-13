"""Load the published SearchTome corpus and its original relevance labels."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

QUERY_SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class CorpusSection:
    domain: str
    title: str
    content: str


@dataclass(frozen=True)
class SearchTomeQuery:
    domain: str
    split: str
    query_id: int
    query: str
    gold_doc_title: str
    answer: str


@dataclass
class SearchTomeDomain:
    sections_by_title: dict[str, CorpusSection]
    queries_by_split: dict[str, list[SearchTomeQuery]]


def _read_rows(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON ({error.msg})") from error
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            yield location, row


def _text(row: dict[str, Any], field: str, location: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: {field} must be a non-empty string")
    return value


def load_searchtome_domain(snapshot_dir: Path, domain: str) -> SearchTomeDomain:
    """Validate one domain, keeping source titles, split names, and row order."""
    domain_dir = snapshot_dir / domain
    sections: dict[str, CorpusSection] = {}
    for location, row in _read_rows(domain_dir / "corpus.jsonl"):
        title = _text(row, "title", location)
        if title in sections:
            raise ValueError(f"{location}: duplicate corpus title {title!r}")
        sections[title] = CorpusSection(domain, title, _text(row, "content", location))

    queries_by_split: dict[str, list[SearchTomeQuery]] = {}
    for split in QUERY_SPLITS:
        queries: list[SearchTomeQuery] = []
        for location, row in _read_rows(domain_dir / f"{split}.jsonl"):
            query_id = row.get("query_id")
            if type(query_id) is not int or query_id != len(queries):
                raise ValueError(f"{location}: expected query_id {len(queries)}, got {query_id!r}")
            title = _text(row, "gold_doc_title", location)
            if title not in sections:
                raise ValueError(f"{location}: unknown gold_doc_title {title!r}")
            queries.append(SearchTomeQuery(
                domain, split, query_id, _text(row, "query", location), title,
                _text(row, "answer", location),
            ))
        queries_by_split[split] = queries

    return SearchTomeDomain(sections, queries_by_split)
