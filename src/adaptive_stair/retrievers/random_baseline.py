"""Random sanity-check baseline (roadmap 3.5). Not one of the 10 models.

Returns a uniformly random permutation of the domain's sections. The permutation is seeded from the global seed
and the query text, so a run is reproducible and does not depend on query order. Expected Recall@k is
``k / n_sections`` per domain, which the tests check.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .base import Ranking, Retriever


class RandomRetriever(Retriever):
    name = "random"

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        self.seed = seed

    def params(self) -> dict:
        return {"seed": self.seed}

    def _fit(self, documents: pd.DataFrame) -> None:
        self.stats.n_units = len(documents)

    def retrieve(self, query: str, domain: str, k: int = 10) -> Ranking:
        digest = hashlib.sha256(f"{self.seed}|{domain}|{query}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        ids = self.section_ids_by_domain[domain]
        order = rng.permutation(len(ids))[:k]
        return Ranking([ids[i] for i in order], [float(-r) for r in range(len(order))])
