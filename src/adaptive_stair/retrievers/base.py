"""Shared retriever interface (roadmap 3.1).

Every retriever is built once over the full processed corpus with :meth:`Retriever.fit` and then answers one
query at a time with :meth:`Retriever.retrieve`. The **query scope is the query's own domain** (one book): a
retriever only ever ranks sections of that domain (protocol §3).

``retrieve`` returns a :class:`Ranking` of canonical section IDs (``<domain>/<number>``), best first, with one
score per ID. Latency is measured by the evaluation runner around the ``retrieve`` call, so every model is timed
the same way (warm, batch size 1, wall clock).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Ranking:
    section_ids: list[str]
    scores: list[float]
    extra: dict[str, Any] = field(default_factory=dict)   # model-specific diagnostics (e.g. raw LLM output)

    def __post_init__(self) -> None:
        if len(self.section_ids) != len(self.scores):
            raise ValueError("section_ids and scores must have the same length")


@dataclass
class IndexStats:
    build_seconds: float = 0.0
    index_bytes: int = 0
    n_units: int = 0                     # indexed units (chunks or sections)
    details: dict[str, Any] = field(default_factory=dict)


class Retriever(ABC):
    """Base class. Subclasses implement :meth:`_fit` and :meth:`retrieve`."""

    name: str = "retriever"

    def __init__(self) -> None:
        self.stats = IndexStats()
        self.section_ids_by_domain: dict[str, list[str]] = {}

    def fit(self, documents: pd.DataFrame) -> "Retriever":
        """Index ``documents`` (the processed ``documents.parquet``) and record the indexing cost."""
        self.section_ids_by_domain = {d: sorted(f["section_id"]) for d, f in documents.groupby("domain")}
        start = time.perf_counter()
        self._fit(documents)
        self.stats.build_seconds = time.perf_counter() - start
        return self

    @abstractmethod
    def _fit(self, documents: pd.DataFrame) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, domain: str, k: int = 10) -> Ranking: ...

    def params(self) -> dict[str, Any]:
        """Hyper-parameters that define this configuration (logged with every run)."""
        return {}

    def reset_diagnostics(self) -> None:
        """Clear counters collected during ``retrieve`` (the runner calls this after the untimed warm-up)."""


def rank_by_score(ids: list[str] | np.ndarray, scores: np.ndarray, k: int) -> Ranking:
    """Top ``k`` IDs by descending score; ties broken by ascending canonical ID (protocol §3)."""
    ids = np.asarray(ids, dtype=object)
    scores = np.asarray(scores, dtype=float)
    order = np.lexsort((ids.astype(str), -scores))[:k]
    return Ranking([str(i) for i in ids[order]], [float(s) for s in scores[order]])


def aggregate_max(unit_section_ids: np.ndarray, unit_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse unit (chunk) scores to section scores by taking each section's best unit (roadmap 3.6)."""
    frame = pd.DataFrame({"sid": unit_section_ids, "score": unit_scores})
    best = frame.groupby("sid", sort=True)["score"].max()
    return best.index.to_numpy(dtype=object), best.to_numpy()
