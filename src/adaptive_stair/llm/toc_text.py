"""Text forms of the Table of Contents for LLM prompts and targets, and parsing of generated section names.

Shared by the zero-shot LLM baseline (M5, roadmap 3.10) and the fine-tuned generative retrievers (M6-M8,
Phase 4), so that all LLM models see the same ToC string and map outputs to section IDs the same way.

ToC styles (the root is the book title, given separately in the prompt):

* ``hierarchical`` (STAIR, paper §4): depth-first, two spaces of indent per level. Leaves are marked
  ``leaf <title>``. Ancestors that have no corpus row have no known title (protocol §7) and are shown by
  number only, e.g. ``chapter 1`` or ``section 1.3``. Nothing is invented.
* ``flat``: the leaf titles only, in ToC order, without indentation or ancestor lines (M7, roadmap 4.8).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?(?=\s|$)")
_LEAF_PREFIX = re.compile(r"^\s*(?:leaf|section)\s*[:\-]?\s+", re.IGNORECASE)


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class DomainToc:
    domain: str
    book_title: str
    lines_hierarchical: list[str]
    leaf_ids: list[str]            # in ToC (depth-first) order
    leaf_titles: list[str]         # numbered titles, e.g. "1.3.4 Ledger"
    leaf_headings: list[str]       # titles without the section number, e.g. "Ledger"

    def render(self, style: str = "hierarchical", names: list[str] | None = None) -> str:
        """``hierarchical``: the indented ToC. ``flat``: one leaf name per line, in ToC order; ``names`` replaces
        the numbered titles (M7 uses the headings without numbers, so no hierarchy leaks through the numbering)."""
        if style == "hierarchical":
            return "\n".join(self.lines_hierarchical)
        if style == "flat":
            return "\n".join(names if names is not None else self.leaf_titles)
        raise ValueError(f"unknown ToC style {style!r}")

    @property
    def title_by_id(self) -> dict[str, str]:
        return dict(zip(self.leaf_ids, self.leaf_titles))


def build_domain_tocs(toc: pd.DataFrame) -> dict[str, DomainToc]:
    """One :class:`DomainToc` per domain from ``toc.parquet``. Leaves are the corpus sections."""
    nodes = {r.node_id: r for r in toc.itertuples(index=False)}
    out = {}
    for root in toc[toc["depth"] == 0].itertuples(index=False):
        lines, leaf_ids, leaf_titles, leaf_headings = [], [], [], []

        def walk(node_id: str) -> None:
            node = nodes[node_id]
            indent = "  " * (node.depth - 1)
            if node.in_corpus:
                lines.append(f"{indent}leaf {node.title}")
                leaf_ids.append(node.node_id)
                leaf_titles.append(node.title)
                leaf_headings.append(node.heading_text or node.title)
            else:
                label = node.title or ("chapter " if node.depth == 1 else "section ") + node.number
                lines.append(f"{indent}{label}")
            for child in node.children:
                walk(child)

        for child in root.children:
            walk(child)
        out[root.domain] = DomainToc(root.domain, root.title, lines, leaf_ids, leaf_titles, leaf_headings)
    return out


@dataclass(frozen=True)
class ParsedOutput:
    text: str
    section_id: str | None       # None = invalid (no such leaf in this domain)
    match: str                   # "title", "number" or "invalid"


class OutputParser:
    """Map generated text to a leaf section ID of one domain.

    1. ``title``: the first line, with an optional ``leaf``/``section`` prefix removed, equals a leaf title
       (case and whitespace ignored).
    2. ``number``: otherwise, the line starts with a section number that is a leaf of this domain
       (e.g. ``1.3.4 Ledgr`` -> ``finance/1.3.4``). This tolerates a misspelt title but not a wrong number.
    3. ``invalid``: anything else, including numbers of non-leaf ToC nodes (chapters) and unknown numbers.
    """

    def __init__(self, domain_toc: DomainToc) -> None:
        self.domain = domain_toc.domain
        self.by_title = {_key(t): s for s, t in zip(domain_toc.leaf_ids, domain_toc.leaf_titles)}
        self.leaf_set = set(domain_toc.leaf_ids)

    def parse(self, text: str) -> ParsedOutput:
        first = text.strip().splitlines()[0] if text.strip() else ""
        candidate = _LEAF_PREFIX.sub("", first).strip().strip("\"'`*").strip()
        if _key(candidate) in self.by_title:
            return ParsedOutput(text, self.by_title[_key(candidate)], "title")
        m = _NUMBER.match(candidate)
        if m and f"{self.domain}/{m.group(1)}" in self.leaf_set:
            return ParsedOutput(text, f"{self.domain}/{m.group(1)}", "number")
        return ParsedOutput(text, None, "invalid")


INVALID_PREFIX = "INVALID::"


def invalid_id(text: str) -> str:
    """Placeholder ID for an invalid output. It keeps its rank but never matches a section (protocol §3)."""
    return INVALID_PREFIX + text.strip()[:80]
