"""Exact and near-duplicate query audit within each domain (roadmap 2.9).

Near-duplicates are pairs whose TF-IDF cosine (word 1-2 grams, sublinear TF, single-character tokens
kept so ``step 1`` and ``step 2`` differ) is at least ``threshold``. Exact duplicates share
``text.match_key``. Pairs are compared only within a domain, because every split is domain-local.
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import match_key

PAIR_COLUMNS = ["domain", "uid_a", "split_a", "uid_b", "split_b", "cosine", "exact", "same_gold", "query_a", "query_b"]


def find_duplicate_pairs(queries: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return every within-domain query pair that is an exact or near duplicate.

    ``queries`` needs ``domain, query_uid, split, query, query_key, gold_section_id``.
    """
    frames = []
    for domain, group in queries.groupby("domain", sort=True):
        group = group.reset_index(drop=True)
        matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b") \
            .fit_transform(group["query"])
        sims = (matrix @ matrix.T).tocoo()
        upper = sims.row < sims.col
        rows, cols, cos = sims.row[upper], sims.col[upper], sims.data[upper]
        keys = group["query_key"].to_numpy()
        exact = keys[rows] == keys[cols]
        keep = (cos >= threshold - 1e-9) | exact
        rows, cols, cos, exact = rows[keep], cols[keep], cos[keep], exact[keep]
        a, b = group.iloc[rows].reset_index(drop=True), group.iloc[cols].reset_index(drop=True)
        frames.append(pd.DataFrame({
            "domain": domain,
            "uid_a": a["query_uid"], "split_a": a["split"],
            "uid_b": b["query_uid"], "split_b": b["split"],
            "cosine": cos.round(4), "exact": exact,
            "same_gold": (a["gold_section_id"] == b["gold_section_id"]).to_numpy(),
            "query_a": a["query"], "query_b": b["query"],
        }))
    if not frames:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    return pd.concat(frames, ignore_index=True)[PAIR_COLUMNS].sort_values(["domain", "uid_a", "uid_b"], ignore_index=True)


def annotate_queries(queries: pd.DataFrame, pairs: pd.DataFrame, exclude_test_near_dups: bool) -> pd.DataFrame:
    """Add leakage columns. Official splits are never changed (roadmap 2.10).

    - ``overlaps_train_dev``: test query with a near/exact duplicate in train or dev.
    - ``near_dup_of_test``: train/dev query with a near/exact duplicate in test.
    - ``dev_overlaps_train``: dev query with a duplicate in train.
    - ``within_split_dup``: has a duplicate in its own split.
    - ``conflicting_label_dup``: an *exact* duplicate somewhere has a different gold section.
    - ``use_for_development``: train/dev rows usable for training, tuning and selection.
    - ``test_clean``: test rows with no wording near-duplicate in train/dev. A wording-only audit flag; it is NOT
      the primary test subset, which also removes answer twins (``test_twin_free``, protocol section 4.1).
    """
    out = queries.copy()
    both = pd.concat([
        pairs.rename(columns={"uid_a": "uid", "split_a": "split", "uid_b": "other_uid", "split_b": "other_split"}),
        pairs.rename(columns={"uid_b": "uid", "split_b": "split", "uid_a": "other_uid", "split_a": "other_split"}),
    ], ignore_index=True)

    def uids(mask) -> set:
        return set(both.loc[mask, "uid"])

    is_test, other_test = both["split"] == "test", both["other_split"] == "test"
    overlaps = uids(is_test & ~other_test)
    near_test = uids(~is_test & other_test)
    dev_train = uids((both["split"] == "dev") & (both["other_split"] == "train"))
    within = uids(both["split"] == both["other_split"])
    conflicting = uids(both["exact"] & ~both["same_gold"])

    uid = out["query_uid"]
    out["overlaps_train_dev"] = uid.isin(overlaps)
    out["near_dup_of_test"] = uid.isin(near_test)
    out["dev_overlaps_train"] = uid.isin(dev_train)
    out["within_split_dup"] = uid.isin(within)
    out["conflicting_label_dup"] = uid.isin(conflicting)
    development = out["split"].isin(["train", "dev"])
    if exclude_test_near_dups:
        development &= ~out["near_dup_of_test"]
    out["use_for_development"] = development
    out["test_clean"] = (out["split"] == "test") & ~out["overlaps_train_dev"]
    return out


NO_ANSWER_KEYS = frozenset({"no answer"})


def add_answer_groups(queries: pd.DataFrame) -> pd.DataFrame:
    """Group queries that share an identical answer within a domain (roadmap 2.9, paraphrase twins).

    SearchTome was built as question/paraphrase pairs that share one synthetic answer, and the two members
    of a pair often sit in different splits. Query-text similarity misses most of them, so they are found
    through the answer.

    - ``answer_group``: ``<domain>/a<n>``, shared by queries with the same normalized answer.
      ``No answer`` rows are not grouped (each gets its own group).
    - ``answer_group_size``: members in the group.
    - ``is_no_answer``: the synthetic answer is literally "No answer".
    - ``twin_in_train`` / ``twin_in_dev``: another member of the group is in that split.
    - ``test_twin_free``: test query with no twin in train/dev and no near-duplicate in train/dev.
    - ``dev_twin_free``: dev query with no twin in train and no near-duplicate in train.
    """
    out = queries.copy()
    keys = out["answer"].map(match_key)
    out["is_no_answer"] = keys.isin(NO_ANSWER_KEYS)
    keys = keys.where(~out["is_no_answer"], "\x00" + out["query_uid"])   # never group "No answer" rows
    codes = pd.Series(pd.factorize(out["domain"] + "\x01" + keys)[0], index=out.index)
    out["answer_group"] = out["domain"] + "/a" + codes.astype(str)
    group = out.groupby("answer_group")
    out["answer_group_size"] = group["query_uid"].transform("count")
    for split in ("train", "dev"):
        in_split = (out["split"] == split).astype(int)
        others = in_split.groupby(out["answer_group"]).transform("sum") - in_split
        out[f"twin_in_{split}"] = others > 0
    is_test, is_dev = out["split"] == "test", out["split"] == "dev"
    near = out.get("overlaps_train_dev", pd.Series(False, index=out.index))
    dev_near = out.get("dev_overlaps_train", pd.Series(False, index=out.index))
    out["test_twin_free"] = is_test & ~out["twin_in_train"] & ~out["twin_in_dev"] & ~near
    out["dev_twin_free"] = is_dev & ~out["twin_in_train"] & ~dev_near
    return out
