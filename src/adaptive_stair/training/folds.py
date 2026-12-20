"""Deterministic, within-book out-of-fold assignments for Phase 6."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import DisjointSet

from ..data.leakage import find_duplicate_pairs


def _join(groups, rows, column):
    for _, frame in rows.groupby(["domain", column]):
        uids = frame.query_uid.tolist()
        for uid in uids[1:]:
            groups.merge(uids[0], uid)


def _assign(groups, rows, n, seed):
    """Greedy largest-component-first assignment, balancing query counts in each book."""
    rng = np.random.default_rng(seed)
    assignment = {}
    for domain, frame in rows.groupby("domain"):
        components = list(frame.groupby(frame.query_uid.map(groups.__getitem__)).groups.values())
        if len(components) < n:
            raise ValueError(f"{domain} needs at least {n} independent groups")
        rng.shuffle(components)
        sizes = np.zeros(n, dtype=int)
        for idx in sorted(components, key=len, reverse=True):
            fold = int(rng.choice(np.flatnonzero(sizes == sizes.min())))
            sizes[fold] += len(idx)
            assignment.update(dict.fromkeys(idx, fold))
    return pd.Series(assignment).reindex(rows.index)


def build_folds(train: pd.DataFrame, n: int, seed: int, threshold: float,
                known_pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each column gives the held-out fold per query. Support counts exclude that entire fold."""
    if (n < 2 or train.empty or not train.query_uid.is_unique or not train.split.eq("train").all()
            or not train.use_for_development.eq(True).all() or train.answer_group.isna().any()):
        raise ValueError("folds require unique eligible training queries and at least two folds")
    train = train.sort_values("query_uid").reset_index(drop=True)
    groups = DisjointSet(train.query_uid)
    _join(groups, train, "answer_group")
    _join(groups, train, "query_key")
    pairs = find_duplicate_pairs(train, threshold)
    for pair in pairs.itertuples():
        groups.merge(pair.uid_a, pair.uid_b)
    # Refitting IDF on eligible train alone can move pairs across the threshold.
    if known_pairs is not None:
        for pair in known_pairs.itertuples():
            if pair.uid_a in groups and pair.uid_b in groups:
                groups.merge(pair.uid_a, pair.uid_b)
    out = train[["query_uid", "domain", "gold_section_id"]].copy()
    out["family_id"] = train.query_uid.map(groups.__getitem__)
    out["family"] = _assign(groups, train, n, seed)
    # Merge entire sections as well. Families spanning two sections stay intact in both designs.
    _join(groups, train, "gold_section_id")
    out["section"] = _assign(groups, train, n, seed)
    total = out.groupby("gold_section_id").query_uid.transform("size")
    for name in ("section", "family"):
        held = out.groupby(["gold_section_id", name]).query_uid.transform("size")
        out[name + "_support"] = total - held
        if out.groupby("family_id")[name].nunique().max() != 1:
            raise RuntimeError(f"query family split across {name} folds")
    if out.section_support.any():
        raise RuntimeError("section held out only partially")
    return out
