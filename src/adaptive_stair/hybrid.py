"""Rank fusion and candidate features. These functions take no relevance labels."""
from __future__ import annotations

import math

import pandas as pd

from .retrievers.lexical import tokenize


def align(queries, predictions, valid_ids):
    """Verify the complete evaluation cohort before combining predictions by UID."""
    if (not queries.query_uid.is_unique or not predictions.query_uid.is_unique
            or set(queries.query_uid) != set(predictions.query_uid)):
        raise ValueError("missing, duplicate or unexpected query IDs")
    p = predictions.set_index("query_uid").loc[queries.query_uid].reset_index()
    for col in ("domain", "gold_section_id"):
        if p[col].tolist() != queries[col].tolist():
            raise ValueError(f"mismatched {col}")
    for row in p.itertuples():
        if len(row.ranked_ids) != len(row.scores) or not all(map(math.isfinite, row.scores)):
            raise ValueError(f"invalid scores for {row.query_uid}")
        for sid in [row.gold_section_id, *row.ranked_ids]:
            if sid not in valid_ids or not sid.startswith(row.domain + "/"):
                raise ValueError(f"invalid section {sid} for {row.query_uid}")
    return p


def candidates(sources, depth):
    """Full union of the first depth distinct IDs per source. Preserve first scores."""
    if depth < 1:
        raise ValueError("candidate depth must be positive")
    pool = {}
    for name, (ids, scores) in sources.items():
        seen = set()
        for sid, score in zip(ids, scores, strict=True):
            if sid in seen:
                continue
            seen.add(sid)
            pool.setdefault(sid, {})[name] = (len(seen), float(score))
            if len(seen) == depth:
                break
    return pool


def rrf(pool, constant):
    if constant < 0 or not math.isfinite(constant):
        raise ValueError("RRF constant must be finite and nonnegative")
    return {sid: math.fsum(1 / (constant + rank) for rank, _ in votes.values())
            for sid, votes in pool.items()}


def ranking(scores, depth):
    ids = sorted(scores, key=lambda sid: (-scores[sid], sid))[:depth]
    return ids, [scores[sid] for sid in ids]


def features(query, pool, headings, sources):
    """Candidate-local features only. Missing scores have an explicit indicator."""
    terms = set(tokenize(query))
    best = {source: score for votes in pool.values() for source, (rank, score) in votes.items() if rank == 1}
    result = {}
    for sid, votes in pool.items():
        heading, depth = headings[sid]
        overlap = len(terms.intersection(tokenize(heading))) / max(1, len(terms))
        row = {"agreement": len(votes), "title_overlap": overlap, "depth": depth}
        for source in sources:
            rank, score = votes.get(source, (0, 0.0))
            row.update({source + "_present": int(rank > 0), source + "_score": score,
                        source + "_rank": rank, source + "_rr": 1 / rank if rank else 0.,
                        source + "_gap": best[source] - score if rank else 0.})
        result[sid] = row
    return result
