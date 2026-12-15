"""Phase 5 variants: configuration, nested training subsets and the shuffled-hierarchy control (roadmap 5.3-5.8).

A variant is a Phase 4 training run with one factor changed. All changes are made to the *inputs* of
:func:`adaptive_stair.training.trainer.train` (config, training questions, ToC table), so ablations and Phase 4 models
share the same training and evaluation code.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

VARIANT_KEYS = {"prompt_style", "target_scheme", "include_passages", "shuffle_hierarchy", "question_fraction"}


def variant_config(base: dict, ablations: dict, name: str) -> dict[str, Any]:
    """The Phase 4 config with ``models[name]`` and the variant's training overrides filled in."""
    if name not in ablations["variants"]:
        raise ValueError(f"unknown variant {name!r}; choose from {sorted(ablations['variants'])}")
    variant = ablations["variants"][name]
    unknown = set(variant) - VARIANT_KEYS
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(unknown)}")
    cfg = copy.deepcopy(base)
    cfg["models"] = {name: {"prompt_style": variant["prompt_style"], "target_scheme": variant["target_scheme"]}}
    cfg["train"]["include_passages"] = variant.get("include_passages", base["train"]["include_passages"])
    return cfg


def nested_order(queries: pd.DataFrame, seed: int) -> pd.Series:
    """Rank (0, 1, ...) of every question within its domain; the first ``n`` ranks form the subset of size ``n``.

    Subsets are nested by construction. The first question of every section comes first (sections in random order), so
    a subset covers as many sections as its size allows. The remaining questions follow in an order that keeps each
    section's share close to its share of the full set. The result does not depend on the row order of ``queries``.
    """
    ranks = {}
    for i, (_, frame) in enumerate(sorted(queries.groupby("domain"), key=lambda kv: kv[0])):
        rng = np.random.default_rng([seed, i])
        frame = frame.sort_values("query_uid")
        frame = frame.iloc[rng.permutation(len(frame))]
        position = frame.groupby("gold_section_id").cumcount().to_numpy()
        size = frame.groupby("gold_section_id")["query_uid"].transform("size").to_numpy()
        key = np.where(position == 0, -1.0, (position + rng.random(len(frame))) / size)
        order = np.lexsort((rng.random(len(frame)), key))
        for rank, j in enumerate(order):
            ranks[frame["query_uid"].iloc[j]] = rank
    return queries["query_uid"].map(ranks)


def question_subset(queries: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """The nested subset with ``round(fraction * n)`` questions of every domain (at least one), in original order."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    sizes = queries.groupby("domain")["query_uid"].transform("size")
    quota = np.maximum(1, np.floor(fraction * sizes + 0.5))
    return queries[nested_order(queries, seed) < quota].reset_index(drop=True)


def shuffle_hierarchy(toc: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Randomly reassign the sections of each book to the leaf slots of its ToC.

    The tree, the numbers, the ancestors and the set of headings stay the same; only which heading sits at which
    number (and so in which chapter) changes. ``node_id`` still names the real section, so gold labels, passages and
    scoring are untouched: ``finance/1.3.4`` may now be titled ``5.2 Ledger`` and be listed under chapter 5.

    Use it with constrained decoding or exact titles only: the number fallback of ``OutputParser`` assumes real numbers.
    """
    out = toc.copy()
    out["children"] = [list(c) for c in toc["children"]]
    by_id = toc.set_index("node_id")
    new_child: dict[str, str] = {}             # slot (original node ID) -> section now placed there
    updates: dict[str, dict] = {}
    for i, domain in enumerate(sorted(toc["domain"].unique())):
        slots = sorted(toc.loc[(toc["domain"] == domain) & toc["in_corpus"], "node_id"])
        if any(len(by_id.at[s, "children"]) for s in slots):
            raise ValueError(f"{domain}: a corpus section has children; only leaves can be shuffled")
        order = np.random.default_rng([seed, i]).permutation(len(slots))
        for slot, j in zip(slots, order):
            section = slots[j]
            new_child[slot] = section
            number, heading = by_id.at[slot, "number"], by_id.at[section, "heading_text"]
            # keep the slot's own number format ("1." in education, "1.1" elsewhere)
            shown = by_id.at[slot, "title"].split(maxsplit=1)[0]
            updates[section] = {"number": number, "title": f"{shown} {heading}", "depth": by_id.at[slot, "depth"],
                                "parent_id": by_id.at[slot, "parent_id"]}
    out["children"] = [[new_child.get(c, c) for c in children] for children in out["children"]]
    for column in ("number", "title", "depth", "parent_id"):
        out[column] = [updates[n][column] if n in updates else v for n, v in zip(out["node_id"], out[column])]
    return out.drop(columns=["path"], errors="ignore")


def prepare_inputs(variant: dict, ablations: dict, toc: pd.DataFrame, train_queries: pd.DataFrame):
    """``(toc, train_queries)`` for one variant."""
    if variant.get("shuffle_hierarchy"):
        toc = shuffle_hierarchy(toc, ablations["shuffle_seed"])
    fraction = variant.get("question_fraction", 1.0)
    if fraction < 1.0:
        train_queries = question_subset(train_queries, fraction, ablations["subset_seed"])
    return toc, train_queries
