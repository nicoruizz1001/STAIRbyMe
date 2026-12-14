"""Build a retriever from a config entry (``configs/baselines.yaml``)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .base import Retriever


def build_retriever(kind: str, params: dict[str, Any], toc: pd.DataFrame | None = None) -> Retriever:
    if kind == "random":
        from .random_baseline import RandomRetriever
        return RandomRetriever(**params)
    if kind == "bm25":
        from .lexical import BM25Retriever
        params = dict(params)
        if params.get("unit") == "chunk" and "chunk_stride" not in params:
            params["chunk_stride"] = max(1, params.get("chunk_words", 200) // 2)
        return BM25Retriever(**params)
    if kind == "dense":
        from .dense import DenseRetriever
        return DenseRetriever(**params)
    if kind == "generative":
        from .generative import GenerativeRetriever
        return GenerativeRetriever(toc=toc, **params)
    raise ValueError(f"unknown retriever kind {kind!r}")
