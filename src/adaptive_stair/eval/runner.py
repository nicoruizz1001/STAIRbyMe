"""Run a retriever over a query selection and record predictions, latency and memory (roadmap 3.1, 3.3, 3.12).

Timing methodology (protocol §3), identical for every model:

* wall clock (``time.perf_counter``) around one ``retrieve`` call: batch size 1, query encoding included;
* warm: ``warmup`` untimed queries per domain run first (model loading, CUDA kernels, caches);
* the same machine and process for every model of one comparison.

Memory: process resident set size (RSS) after indexing, the retriever's own index size estimate, and the
CUDA peak allocated memory during the run when a GPU is used.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..retrievers.base import Retriever
from .metrics import score_predictions, summarize, validity_summary


def _rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return None


def _cuda_reset() -> bool:
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return True


def _cuda_peak_mb() -> float | None:
    import torch
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20


def run_retriever(retriever: Retriever, queries: pd.DataFrame, depth: int = 10, warmup: int = 2,
                  progress: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Retrieve for every query (in order) and return ``(predictions, run_info)``.

    ``predictions`` has one row per query: ``query_uid``, ``domain``, ``gold_section_id``, ``ranked_ids``,
    ``scores``, ``latency_ms`` and ``extra`` (model diagnostics, JSON-able).
    """
    cuda = _cuda_reset()
    for domain, frame in queries.groupby("domain", sort=True):
        for query in frame["query"].head(warmup):
            retriever.retrieve(query, domain, depth)
    retriever.reset_diagnostics()          # warm-up outputs must not enter the output counters
    rows = []
    iterator = queries.itertuples(index=False)
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, total=len(queries), desc=retriever.name)
    for row in iterator:
        start = time.perf_counter()
        ranking = retriever.retrieve(row.query, row.domain, depth)
        if cuda:
            import torch
            torch.cuda.synchronize()
        latency = (time.perf_counter() - start) * 1000
        rows.append({"query_uid": row.query_uid, "domain": row.domain, "gold_section_id": row.gold_section_id,
                     "ranked_ids": ranking.section_ids[:depth], "scores": ranking.scores[:depth],
                     "latency_ms": latency, "extra": ranking.extra or None})
    predictions = pd.DataFrame(rows)
    info = {"model": retriever.name, "params": retriever.params(), "index": asdict(retriever.stats),
            "rss_mb": _rss_mb(), "cuda_peak_mb": _cuda_peak_mb() if cuda else None,
            "n_queries": len(predictions), "warmup_per_domain": warmup, "depth": depth}
    return predictions, info


def evaluate(retriever: Retriever, queries: pd.DataFrame, documents: pd.DataFrame, ks=(1, 3, 5, 10),
             depth: int = 10, warmup: int = 2, progress: bool = False):
    """``run_retriever`` + per-query metrics + summary. Returns ``(predictions, per_query, summary)``."""
    predictions, info = run_retriever(retriever, queries, depth, warmup, progress)
    per_query = score_predictions(predictions, documents, ks, depth)
    summary = summarize(per_query, predictions["latency_ms"].to_numpy())
    validity = validity_summary(predictions)
    if validity:
        summary["validity"] = validity
    summary["run"] = info
    return predictions, per_query, summary


def save_predictions(predictions: pd.DataFrame, per_query: pd.DataFrame, path: Path) -> None:
    """One parquet with predictions and per-query metrics side by side (roadmap 3.12, 9.5)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = predictions.merge(per_query.drop(columns=["domain"]), on="query_uid", validate="one_to_one")
    frame = frame.copy()
    frame["extra"] = frame["extra"].map(lambda e: None if e is None else _jsonable(e))
    frame.to_parquet(path, index=False)


def _jsonable(value):
    import json
    return json.dumps(value, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
