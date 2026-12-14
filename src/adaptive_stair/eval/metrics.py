"""Ranking metrics for section retrieval (roadmap 3.2-3.3, protocol §3).

Conventions (protocol §3):

* A ranking is a list of canonical section IDs, best first. It is **deduplicated** by ID before scoring
  (first occurrence kept), so a retriever cannot score twice with the same section.
* **Invalid** IDs (not a section of the query's domain corpus) keep their rank position but never count as a
  hit. They are not removed, because removing them would promote the predictions below them.
* A **missing** prediction (``None`` or an empty ranking) is a miss at every rank.
* A ranking shorter than ``k`` is not padded: it simply has no further hits.
* Relevance is binary. ``gold`` is a set, so the functions also handle several relevant sections:

  - ``hit@k``    1 if any relevant section is in the top k.
  - ``recall@k`` share of the relevant sections found in the top k (= hit@k with one gold section, as in SearchTome).
  - ``mrr@k``    1 / rank of the first relevant section in the top k, else 0.
  - ``ndcg@k``   binary-gain DCG with ``1 / log2(rank + 1)``, divided by the ideal DCG of ``min(|gold|, k)`` hits.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_KS = (1, 3, 5, 10)


def dedup_ranking(ranking: Iterable[str] | None) -> list[str]:
    """Drop repeated IDs, keeping the first occurrence. ``None`` becomes an empty ranking."""
    if ranking is None:
        return []
    seen: set[str] = set()
    out = []
    for section_id in ranking:
        if section_id not in seen:
            seen.add(section_id)
            out.append(section_id)
    return out


def _as_set(gold: str | Collection[str]) -> frozenset[str]:
    gold_set = frozenset([gold]) if isinstance(gold, str) else frozenset(gold)
    if not gold_set:
        raise ValueError("a query needs at least one relevant section")
    return gold_set


def hit_at_k(ranking: Sequence[str], gold: str | Collection[str], k: int) -> float:
    gold_set = _as_set(gold)
    return float(any(s in gold_set for s in ranking[:k]))


def recall_at_k(ranking: Sequence[str], gold: str | Collection[str], k: int) -> float:
    gold_set = _as_set(gold)
    return len(gold_set.intersection(ranking[:k])) / len(gold_set)


def reciprocal_rank(ranking: Sequence[str], gold: str | Collection[str], k: int = 10) -> float:
    gold_set = _as_set(gold)
    for rank, section_id in enumerate(ranking[:k], start=1):
        if section_id in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: Sequence[str], gold: str | Collection[str], k: int) -> float:
    gold_set = _as_set(gold)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, s in enumerate(ranking[:k], start=1) if s in gold_set)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold_set), k) + 1))
    return dcg / ideal


def query_metrics(ranking: Iterable[str] | None, gold: str | Collection[str], valid_ids: Collection[str],
                  ks: Sequence[int] = DEFAULT_KS, depth: int = 10) -> dict[str, float]:
    """Every metric for one query. ``valid_ids`` are the sections of the query's domain corpus."""
    ranked = dedup_ranking(ranking)[:depth]
    gold_set = _as_set(gold)
    out: dict[str, float] = {}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(ranked, gold_set, k)
        out[f"recall@{k}"] = recall_at_k(ranked, gold_set, k)
    out[f"mrr@{depth}"] = reciprocal_rank(ranked, gold_set, depth)
    for k in sorted({3, depth}):
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, gold_set, k)
    invalid = [s not in valid_ids for s in ranked]
    out["n_returned"] = float(len(ranked))
    out["missing"] = float(len(ranked) == 0)
    out["invalid_top1"] = float(bool(invalid) and invalid[0])
    out["n_invalid"] = float(sum(invalid))
    return out


def score_predictions(predictions: pd.DataFrame, documents: pd.DataFrame, ks: Sequence[int] = DEFAULT_KS,
                      depth: int = 10) -> pd.DataFrame:
    """Per-query metrics for a predictions table.

    ``predictions`` needs ``query_uid``, ``domain``, ``gold_section_id`` and ``ranked_ids`` (list or ``None``).
    The valid IDs of a query are the sections of its own domain (protocol §3: same per-domain corpus scope).
    """
    valid_by_domain = documents.groupby("domain")["section_id"].agg(frozenset).to_dict()
    rows = []
    for row in predictions.itertuples(index=False):
        ranked = row.ranked_ids
        ranked = None if ranked is None else list(ranked)
        metrics = query_metrics(ranked, row.gold_section_id, valid_by_domain.get(row.domain, frozenset()), ks, depth)
        rows.append({"query_uid": row.query_uid, "domain": row.domain, **metrics})
    return pd.DataFrame(rows)


METRIC_PREFIXES = ("hit@", "recall@", "mrr@", "ndcg@")


def metric_columns(per_query: pd.DataFrame) -> list[str]:
    return [c for c in per_query.columns if c.startswith(METRIC_PREFIXES)]


def summarize(per_query: pd.DataFrame, latencies_ms: Sequence[float] | None = None) -> dict:
    """Micro (all queries), macro (mean of domain means, the protocol headline) and per-domain metrics.

    Every aggregate carries its query counts (protocol §4.1 rule 4). Validity is summarised as
    ``invalid_rate@1`` (share of queries whose top prediction is not a valid section) and
    ``invalid_frac`` (share of all returned positions that are invalid).
    """
    columns = metric_columns(per_query)

    def block(frame: pd.DataFrame) -> dict[str, float]:
        out = {c: float(frame[c].mean()) for c in columns}
        returned = frame["n_returned"].sum()
        out["invalid_rate@1"] = float(frame["invalid_top1"].mean())
        out["invalid_frac"] = float(frame["n_invalid"].sum() / returned) if returned else 0.0
        out["missing_rate"] = float(frame["missing"].mean())
        out["n_queries"] = int(len(frame))
        return out

    per_domain = {d: block(f) for d, f in per_query.groupby("domain", sort=True)}
    macro = {c: float(np.mean([v[c] for v in per_domain.values()]))
             for c in [*columns, "invalid_rate@1", "invalid_frac", "missing_rate"]}
    macro["n_domains"] = len(per_domain)
    summary = {"micro": block(per_query), "macro": macro, "per_domain": per_domain,
               "counts": {d: v["n_queries"] for d, v in per_domain.items()}}
    if latencies_ms is not None and len(latencies_ms):
        lat = np.asarray(latencies_ms, dtype=float)
        summary["latency_ms"] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)),
                                 "mean": float(lat.mean()), "n": int(lat.size)}
    return summary


STRICT_MATCHES = ("title", "exact")


def validity_summary(predictions: pd.DataFrame) -> dict | None:
    """Strict vs lenient validity of the top output, for generative models whose ``extra`` holds a ``match`` label
    per beam (``title``/``exact``: the output is exactly an identifier; ``number``: M5/M8's parser accepted a correct
    leaf number with a different title; ``invalid``: no section).

    ``strict_invalid_rate@1`` counts ``number`` matches as invalid, so it uses the same acceptance rule as the exact
    parsers of M6/M7. ``invalid_rate@1`` in :func:`summarize` is the lenient (number-tolerant) rate. Macro = mean of
    domain rates. Returns ``None`` when no prediction carries match labels.
    """
    if "extra" not in predictions:
        return None
    rows = []
    for domain, extra in zip(predictions["domain"], predictions["extra"]):
        if isinstance(extra, str):
            extra = json.loads(extra)
        if not extra or "match" not in extra:
            continue
        top = extra["match"][0] if extra["match"] else "invalid"
        rows.append({"domain": domain, "strict_invalid": top not in STRICT_MATCHES, "number_match": top == "number",
                     "lenient_invalid": top == "invalid"})
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    by_domain = frame.groupby("domain").mean()
    out = {}
    for column, name in (("strict_invalid", "strict_invalid_rate@1"), ("lenient_invalid", "lenient_invalid_rate@1"),
                         ("number_match", "number_match_rate@1")):
        out[name] = {"micro": float(frame[column].mean()), "macro": float(by_domain[column].mean()),
                     "per_domain": {d: float(v) for d, v in by_domain[column].items()}}
    return out


def candidate_recall(predictions: pd.DataFrame, depth: int) -> float:
    """Share of queries whose gold section is anywhere in the top ``depth`` (upper bound for reranking)."""
    hits = [row.gold_section_id in dedup_ranking(row.ranked_ids)[:depth] for row in predictions.itertuples()]
    return float(np.mean(hits)) if hits else 0.0
