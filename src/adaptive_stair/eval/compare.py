"""Paired comparisons of two models on the same queries (protocol §5).

Everything works on a per-query difference table, one row per query with ``domain``, ``gold_section_id`` and ``diff``
(model A minus model B). With several shared training seeds the differences are averaged per query first; the
intervals then cover query sampling, not seed-to-seed variation, which is reported separately as mean and sd.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_differences(a: list[pd.DataFrame], b: list[pd.DataFrame], metric: str = "recall@1") -> pd.DataFrame:
    """Per-query ``A - B``, averaged over runs paired by position (same seed). All runs must cover the same queries."""
    if not a or len(a) != len(b):
        raise ValueError("need the same, non-zero number of runs for both models")
    base = a[0][["query_uid", "domain", "gold_section_id"]].sort_values("query_uid").reset_index(drop=True)
    diffs = []
    for frame_a, frame_b in zip(a, b):
        values = []
        for frame in (frame_a, frame_b):
            frame = frame.sort_values("query_uid").reset_index(drop=True)
            if not frame["query_uid"].equals(base["query_uid"]):
                raise ValueError("the runs were not evaluated on the same queries")
            values.append(frame[metric].to_numpy(dtype=float))
        diffs.append(values[0] - values[1])
    return base.assign(diff=np.mean(diffs, axis=0))


def macro_mean(frame: pd.DataFrame, column: str) -> float:
    return float(frame.groupby("domain")[column].mean().mean())


def bootstrap_macro(diff: pd.DataFrame, n_resamples: int = 10_000, seed: int = 42, cluster: bool = False,
                    chunk: int = 1000) -> np.ndarray:
    """Bootstrap distribution of the macro-averaged difference, resampling within each domain.

    ``cluster=False`` resamples queries. ``cluster=True`` resamples gold sections with all their queries.
    """
    rng = np.random.default_rng(seed)
    total = np.zeros(n_resamples)
    domains = sorted(diff["domain"].unique())
    for domain in domains:
        frame = diff[diff["domain"] == domain]
        if cluster:
            groups = frame.groupby("gold_section_id")["diff"]
            sums, counts = groups.sum().to_numpy(), groups.size().to_numpy().astype(float)
        else:
            sums = frame["diff"].to_numpy()
            counts = np.ones(len(frame))
        n = len(sums)
        for start in range(0, n_resamples, chunk):
            size = min(chunk, n_resamples - start)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
            total[start:start + size] += (weights @ sums) / (weights @ counts)
    return total / len(domains)


def mcnemar_exact(a: pd.Series, b: pd.Series) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes."""
    from scipy.stats import binomtest

    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"only_a": only_a, "only_b": only_b,
            "p": float(binomtest(only_a, n, 0.5).pvalue) if n else 1.0}


def compare(a: list[pd.DataFrame], b: list[pd.DataFrame], metric: str = "recall@1",
            domains: list[str] | None = None, n_resamples: int = 10_000, seed: int = 42) -> dict:
    """Macro difference with 95 % percentile intervals (query and section-cluster bootstrap)."""
    if domains is not None:
        a, b = ([f[f["domain"].isin(domains)] for f in runs] for runs in (a, b))
    diff = paired_differences(a, b, metric)
    out = {"n_queries": len(diff), "n_seeds": len(a),
           "a": float(np.mean([macro_mean(f, metric) for f in a])),
           "b": float(np.mean([macro_mean(f, metric) for f in b])), "diff": macro_mean(diff, "diff")}
    for name, cluster in (("ci", False), ("cluster_ci", True)):
        low, high = np.percentile(bootstrap_macro(diff, n_resamples, seed, cluster), [2.5, 97.5])
        out[f"{name}_low"], out[f"{name}_high"] = float(low), float(high)
    return out
