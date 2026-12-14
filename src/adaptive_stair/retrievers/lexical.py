"""BM25 baselines (roadmap 3.6, 3.7): Model 1 BM25-Chunk and Model 2 BM25-Section.

One Okapi BM25 index (``rank_bm25.BM25Okapi``) per domain. Tokens are lowercase alphanumeric runs with
scikit-learn's English stop words removed; no stemming. Every unit of the domain is scored, so the
chunk-to-section mapping is exact: a section's score is its best chunk's score.
"""

from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .base import Ranking, Retriever, aggregate_max, rank_by_score
from .chunking import chunk_documents, section_unit_text, word_windows

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


class _BM25Index:
    def __init__(self, texts: list[str], unit_section_ids: list[str], k1: float, b: float) -> None:
        tokenized = [tokenize(t) or ["<empty>"] for t in texts]
        self.bm25 = BM25Okapi(tokenized, k1=k1, b=b)
        self.section_ids = np.asarray(unit_section_ids, dtype=object)
        self.n_tokens = sum(len(t) for t in tokenized)

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query))

    def nbytes(self) -> int:
        """Approximate in-memory size of the postings (term-frequency dicts and IDF table)."""
        size = sum(sys.getsizeof(d) for d in self.bm25.doc_freqs) + sys.getsizeof(self.bm25.idf)
        return int(size + self.section_ids.nbytes)


class BM25Retriever(Retriever):
    """``unit='section'`` indexes whole sections (M2); ``unit='chunk'`` indexes word windows (M1)."""

    def __init__(self, unit: str = "section", k1: float = 1.2, b: float = 0.75, chunk_words: int = 200,
                 chunk_stride: int = 100, title_prefix: bool = True) -> None:
        super().__init__()
        if unit not in {"section", "chunk"}:
            raise ValueError("unit must be 'section' or 'chunk'")
        self.unit, self.k1, self.b = unit, k1, b
        self.chunk_words, self.chunk_stride, self.title_prefix = chunk_words, chunk_stride, title_prefix
        self.name = f"bm25_{unit}"
        self.indexes: dict[str, _BM25Index] = {}

    def params(self) -> dict:
        p = {"unit": self.unit, "k1": self.k1, "b": self.b, "title_prefix": self.title_prefix}
        if self.unit == "chunk":
            p.update(chunk_words=self.chunk_words, chunk_stride=self.chunk_stride)
        return p

    def _fit(self, documents: pd.DataFrame) -> None:
        n_units = 0
        for domain, docs in documents.groupby("domain", sort=True):
            if self.unit == "section":
                texts = [section_unit_text(r, self.title_prefix) for r in docs.itertuples(index=False)]
                sids = docs["section_id"].tolist()
            else:
                chunks = chunk_documents(docs, lambda t: word_windows(t, self.chunk_words, self.chunk_stride),
                                         self.title_prefix)
                texts, sids = [c.text for c in chunks], [c.section_id for c in chunks]
            self.indexes[domain] = _BM25Index(texts, sids, self.k1, self.b)
            n_units += len(texts)
        self.stats.n_units = n_units
        self.stats.index_bytes = sum(i.nbytes() for i in self.indexes.values())
        self.stats.details = {"indexed_tokens": sum(i.n_tokens for i in self.indexes.values())}

    def retrieve(self, query: str, domain: str, k: int = 10) -> Ranking:
        index = self.indexes[domain]
        scores = index.scores(query)
        if self.unit == "chunk":
            sids, scores = aggregate_max(index.section_ids, scores)
        else:
            sids = index.section_ids
        return rank_by_score(sids, scores, k)
