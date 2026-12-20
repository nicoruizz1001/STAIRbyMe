"""Load the saved two-retriever pilot for new queries without consuming any labels."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .hybrid import candidates, features, ranking, rrf
from .retrievers.base import Ranking, Retriever
from .retrievers.registry import build_retriever


class ChunkRanker(Retriever):
    """Replay RRF, logistic or XGBoost with the source settings used during training."""

    def __init__(self, directory: Path, name: str = "chunk_xgb"):
        super().__init__()
        if name not in ("chunk_xgb", "chunk_logistic", "chunk_pair"):
            raise ValueError("Unknown chunk ranking method")
        self.name = name
        data = json.loads((directory / "manifest.json").read_text())
        self.cfg = data["config"]
        self.specs = data["train"]["inputs"]["sources"]
        self.sources = self.cfg["pools"][self.cfg["pilot_pool"]]
        if name == "chunk_xgb":
            from xgboost import XGBRanker
            self.model = XGBRanker(n_jobs=1)
            self.model.load_model(directory / "chunk_xgb.json")
        elif name == "chunk_logistic":
            self.params_linear = json.loads((directory / "chunk_logistic.json").read_text())

    def params(self):
        return {"method": self.name, "sources": self.specs, "depth": self.cfg["depth"],
                "rrf_constant": self.cfg["rrf_constant"]}

    def _fit(self, documents):
        self.headings = {r.section_id: (r.heading_text, r.depth) for r in documents.itertuples()}
        self.models = {}
        for name in self.sources:
            spec = self.specs[name]
            self.models[name] = build_retriever(spec["kind"], spec["params"]).fit(documents)
        self.stats.n_units = sum(m.stats.n_units for m in self.models.values())
        self.stats.index_bytes = sum(m.stats.index_bytes for m in self.models.values())

    def score_pool(self, query, pool):
        if not pool or self.name == "chunk_pair":
            return rrf(pool, self.cfg["rrf_constant"])
        x = pd.DataFrame.from_dict(features(query, pool, self.headings, self.sources), orient="index")
        if self.name == "chunk_xgb":
            values = self.model.predict(x[self.model.get_booster().feature_names])
        else:
            p = self.params_linear
            scaled = (x[p["columns"]].to_numpy() - p["mean"]) / p["scale"]
            values = scaled @ p["coef"] + p["intercept"]
        return dict(zip(x.index, values.tolist()))

    def retrieve(self, query, domain, k=10):
        depth = self.cfg["depth"]
        inputs = {}
        for name, model in self.models.items():
            result = model.retrieve(query, domain, depth)
            inputs[name] = result.section_ids, result.scores
        pool = candidates(inputs, depth)
        ids, scores = ranking(self.score_pool(query, pool), k)
        return Ranking(ids, scores, {"pool_size": len(pool)})
