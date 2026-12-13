"""Canonical section IDs and table-of-contents reconstruction (roadmap 2.5, 2.6).

SearchTome has one book per domain and gives only numbered headings such as ``1.3.1 The Journal``.
The hierarchy is read from that numbering. Ancestors that have no corpus row (for example chapter
``1`` or finance ``1.3``) become *inferred* nodes with an unknown title. Nothing is invented: they
carry ``title=None`` and the flags ``inferred_from_numbering`` and ``title_unknown``.

ID scheme (stable, readable, unique across the benchmark):
    book root    ``<domain>``                 e.g. ``finance``
    section      ``<domain>/<number>``        e.g. ``finance/1.3.1``, ``education/7``
    unnumbered   ``<domain>/u<corpus_order>`` (fallback only, flagged ``unnumbered_heading``)
"""

from __future__ import annotations

import difflib
import itertools
import re
from dataclasses import dataclass, field

from .text import match_key

HEADING_RE = re.compile(r"^(?P<number>\d+(?:\.\d+)*)\.?\s+(?P<text>\S.*)$", re.DOTALL)
PATH_SEP = " > "


@dataclass(frozen=True)
class Heading:
    number: tuple[int, ...] | None
    text: str


def parse_heading(title: str) -> Heading:
    """Split ``"1.3.1 The Journal"`` into ``((1, 3, 1), "The Journal")``. Unnumbered titles keep their text."""
    match = HEADING_RE.match(title.strip())
    if not match:
        return Heading(None, title.strip())
    return Heading(tuple(int(part) for part in match["number"].split(".")), match["text"].strip())


def number_str(number: tuple[int, ...]) -> str:
    return ".".join(map(str, number))


def section_id(domain: str, number: tuple[int, ...]) -> str:
    return f"{domain}/{number_str(number)}"


def heading_position(number: tuple[int, ...] | None, heading_text: str, text: str) -> int | None:
    """Character offset of a section's own heading inside its text, or None if not found.

    Words may be split by any punctuation, case or line breaks (e.g. ``PROTONOTATION/\\nSHORTHAND``).
    ``number + heading`` is preferred. If that is absent, the first occurrence of the heading alone is used.
    """
    words = re.findall(r"\w+", heading_text)[:8]
    if not words:
        return None
    heading = r"\W+".join(map(re.escape, words))
    patterns = [rf"(?<![\d.]){re.escape(number_str(number))}\.?\W*{heading}"] if number else []
    for pattern in [*patterns, heading]:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.start()
    return None


@dataclass
class TocNode:
    node_id: str
    domain: str
    number: tuple[int, ...] | None   # None for the book root and unnumbered headings
    depth: int                        # 0 = book root, 1 = chapter, ...
    parent_id: str | None
    title: str | None                 # exact source title; None when unknown
    heading_text: str | None          # title without its number
    in_corpus: bool
    corpus_order: int | None = None
    children: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class Toc:
    domain: str
    nodes: dict[str, TocNode]         # root first, then canonical (numeric) order
    id_by_title: dict[str, str]       # exact corpus title -> section ID

    def path(self, node_id: str) -> list[TocNode]:
        out = []
        node: TocNode | None = self.nodes[node_id]
        while node is not None:
            out.append(node)
            node = self.nodes[node.parent_id] if node.parent_id else None
        return out[::-1]

    def path_str(self, node_id: str) -> str:
        """Readable path. Unknown titles show only their number, e.g. ``Book > 1 > 1.3 > 1.3.1 The Journal``."""
        return PATH_SEP.join(_label(node) for node in self.path(node_id))

    def sections(self) -> list[TocNode]:
        """Corpus sections in source order."""
        return sorted((n for n in self.nodes.values() if n.in_corpus), key=lambda n: n.corpus_order)


def _label(node: TocNode) -> str:
    if node.title is not None:
        return node.title
    return number_str(node.number) if node.number else node.node_id


def _add_flag(node: TocNode, flag: str) -> None:
    if flag not in node.flags:
        node.flags.append(flag)


def build_toc(
    domain: str,
    titles: list[str],
    book_title: str | None = None,
    *,
    generic_headings: tuple[str, ...] = ("introduction", "summary", "wrap up", "overview", "conclusion", "review"),
    confusable_ratio: float = 0.9,
) -> Toc:
    """Rebuild one book's ToC from its corpus titles (in source order)."""
    root = TocNode(domain, domain, None, 0, None, book_title, book_title, in_corpus=False)
    if book_title is None:
        _add_flag(root, "title_unknown")
    nodes: dict[str, TocNode] = {domain: root}
    id_by_title: dict[str, str] = {}
    max_seen: tuple[int, ...] | None = None

    for order, title in enumerate(titles):
        if title in id_by_title:
            raise ValueError(f"{domain}: duplicate corpus title {title!r}")
        heading = parse_heading(title)

        if heading.number is None:
            node_id = f"{domain}/u{order}"
            nodes[node_id] = TocNode(node_id, domain, None, 1, domain, title, heading.text, True, order,
                                     flags=["unnumbered_heading"])
            id_by_title[title] = node_id
            continue

        number = heading.number
        node_id = section_id(domain, number)
        existing = nodes.get(node_id)
        if existing is not None and existing.in_corpus:
            raise ValueError(f"{domain}: section number {number_str(number)} used by {existing.title!r} and {title!r}")

        # Create inferred ancestors that have no corpus row.
        parent_id = domain
        for k in range(1, len(number)):
            ancestor = number[:k]
            ancestor_id = section_id(domain, ancestor)
            if ancestor_id not in nodes:
                nodes[ancestor_id] = TocNode(ancestor_id, domain, ancestor, k, parent_id, None, None, False,
                                             flags=["inferred_from_numbering", "title_unknown"])
            parent_id = ancestor_id

        if existing is not None:  # an inferred node now has its own row: upgrade it
            existing.title, existing.heading_text = title, heading.text
            existing.in_corpus, existing.corpus_order = True, order
            existing.flags = [f for f in existing.flags if f not in ("inferred_from_numbering", "title_unknown")]
        else:
            nodes[node_id] = TocNode(node_id, domain, number, len(number), parent_id, title, heading.text, True, order)
        id_by_title[title] = node_id

        if max_seen is not None and number < max_seen:
            _add_flag(nodes[node_id], "out_of_order")
        max_seen = number if max_seen is None else max(max_seen, number)

    ordered = _canonical_order(nodes, domain)
    for node in ordered.values():
        if node.parent_id:
            ordered[node.parent_id].children.append(node.node_id)
    _flag_structure(ordered)
    _flag_headings([n for n in ordered.values() if n.in_corpus], generic_headings, confusable_ratio)
    return Toc(domain, ordered, id_by_title)


def _canonical_order(nodes: dict[str, TocNode], domain: str) -> dict[str, TocNode]:
    def key(node: TocNode):
        if node.node_id == domain:
            return (0, (), 0)
        if node.number is None:  # unnumbered headings go after numbered ones, in source order
            return (2, (), node.corpus_order)
        return (1, node.number, 0)
    return {n.node_id: n for n in sorted(nodes.values(), key=key)}


def _flag_structure(nodes: dict[str, TocNode]) -> None:
    numbers = {n.number for n in nodes.values() if n.number}
    for node in nodes.values():
        if not node.number:
            continue
        # A missing previous sibling (1.3.3 without 1.3.2, or 2.2.2 without 2.2.1) means the release skips content.
        if node.number[-1] > 1 and node.number[:-1] + (node.number[-1] - 1,) not in numbers:
            _add_flag(node, "preceding_sibling_missing")
        if node.in_corpus and node.children:
            _add_flag(node, "has_children_and_content")
        if node.in_corpus and node.depth > 1 and not nodes[node.parent_id].in_corpus:
            _add_flag(node, "parent_inferred")


def _flag_headings(sections: list[TocNode], generic: tuple[str, ...], confusable_ratio: float) -> None:
    keys = {n.node_id: match_key(n.heading_text) for n in sections}
    for node in sections:
        if keys[node.node_id] in generic:
            _add_flag(node, "generic_heading")
    for a, b in itertools.combinations(sections, 2):
        ka, kb = keys[a.node_id], keys[b.node_id]
        if ka == kb:
            flag = "duplicate_heading"
        elif ka.startswith(kb + " ") or kb.startswith(ka + " "):
            flag = "prefix_heading"
        elif difflib.SequenceMatcher(None, ka, kb).ratio() >= confusable_ratio:
            flag = "confusable_heading"
        else:
            continue
        _add_flag(a, flag)
        _add_flag(b, flag)
