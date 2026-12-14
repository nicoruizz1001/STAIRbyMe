"""Section identifiers that the generative models are trained to output (roadmap 4.6, 4.8, 4.10).

The three fine-tuned models differ only in the identifier they generate and the corpus structure in the prompt:

| Model | scheme   | identifier example | prompt              |
|-------|----------|--------------------|---------------------|
| M6    | ``dsi``      | ``417``            | ``no_toc``          |
| M7    | ``heading``  | ``Ledger``         | ``toc_flat``        |
| M8    | ``title``    | ``1.3.4 Ledger``   | ``toc_hierarchical``|

* ``dsi``: arbitrary identifiers, a random 3-digit code per section, unique within the domain and fixed by a seed.
  The code carries no meaning and no structure (DSI "arbitrary string identifiers").
* ``heading``: the section heading **without its number**, so the identifier is meaningful but carries no
  hierarchy. If two headings in a domain are equal (case-insensitive), later ones get `` (2)``, `` (3)`` in ToC
  order, so addressing stays unique. (At the pinned revision no domain has duplicate headings.)
* ``title``: the full numbered ToC title, as in the paper. The number encodes the path in the hierarchy.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from .toc_text import DomainToc, OutputParser, ParsedOutput

SCHEMES = ("dsi", "heading", "title")


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def dsi_codes(domain_toc: DomainToc, seed: int) -> list[str]:
    digest = hashlib.sha256(f"{seed}|{domain_toc.domain}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    n = len(domain_toc.leaf_ids)
    if n > 900:
        raise ValueError("more than 900 sections: use longer DSI codes")
    return [str(c) for c in rng.choice(np.arange(100, 1000), size=n, replace=False)]


def unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for name in names:
        k = _key(name)
        seen[k] = seen.get(k, 0) + 1
        out.append(name if seen[k] == 1 else f"{name} ({seen[k]})")
    return out


@dataclass
class TargetScheme:
    """Identifier strings for every leaf of every domain, and the inverse mapping used to parse outputs."""

    name: str
    names: dict[str, dict[str, str]]          # domain -> section_id -> identifier string

    def target(self, section_id: str) -> str:
        return self.names[section_id.split("/", 1)[0]][section_id]

    def leaf_names(self, domain_toc: DomainToc) -> list[str]:
        """Identifiers of one domain in ToC order (used for the flat ToC)."""
        return [self.names[domain_toc.domain][s] for s in domain_toc.leaf_ids]

    def parser(self, domain_toc: DomainToc):
        if self.name == "title":
            return OutputParser(domain_toc)        # exact title, or a leaf number (see OutputParser)
        return ExactParser(domain_toc.domain, self.names[domain_toc.domain])


def build_scheme(name: str, tocs: dict[str, DomainToc], seed: int = 42) -> TargetScheme:
    if name not in SCHEMES:
        raise ValueError(f"unknown target scheme {name!r}; choose from {SCHEMES}")
    names = {}
    for domain, toc in tocs.items():
        if name == "dsi":
            values = dsi_codes(toc, seed)
        elif name == "heading":
            values = unique_names(toc.leaf_headings)
        else:
            values = toc.leaf_titles
        if len({_key(v) for v in values}) != len(values):
            raise ValueError(f"{domain}: identifiers of scheme {name!r} are not unique")
        names[domain] = dict(zip(toc.leaf_ids, values))
    return TargetScheme(name, names)


class ExactParser:
    """The first output line must equal an identifier (case and whitespace ignored), else it is invalid."""

    def __init__(self, domain: str, names: dict[str, str]) -> None:
        self.domain = domain
        self.by_key = {_key(v): k for k, v in names.items()}

    def parse(self, text: str) -> ParsedOutput:
        first = text.strip().splitlines()[0].strip().strip("\"'`*").strip() if text.strip() else ""
        section_id = self.by_key.get(_key(first))
        return ParsedOutput(text, section_id, "exact" if section_id else "invalid")
