"""Residual train/dev overlap: supplementary sensitivity analysis (recorded 2026-12-14, protocol §9).

The pre-registered selections are NOT changed. The Phase 2 detector fitted TF-IDF on each domain's full query
population (all splits). Refitting it on the eligible development population only (train_eligible + dev_selection)
changes the IDF weights, and a few dev queries then cross the 0.85 threshold against a training query
(e.g. finance/dev/101 vs finance/train/252, cosine 0.858). This script:

1. refits the same detector (``leakage.find_duplicate_pairs``: word 1-2 gram TF-IDF cosine or identical match key,
   within domain) on train_eligible + dev_selection, at the protocol threshold 0.85 and a stricter 0.80;
2. flags dev_selection queries with a training-side partner (any gold, and same gold);
3. re-scores every saved dev prediction file with and without the flagged queries.

Outputs: results/data_audit/dev_residual_overlap.json, results/data_audit/dev_residual_overlap_pairs.csv,
results/dev_overlap_sensitivity.csv. Dev only; the test split is never loaded.

Usage:
    python scripts/dev_overlap_sensitivity.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from adaptive_stair.data.leakage import find_duplicate_pairs
from adaptive_stair.data.processed import load_selection
from adaptive_stair.utils.config import REPO_ROOT, load_config

THRESHOLDS = (0.85, 0.80)


def flagged_dev(pairs: pd.DataFrame, same_gold_only: bool) -> set[str]:
    cross = pairs[(pairs["split_a"] != pairs["split_b"])]
    if same_gold_only:
        cross = cross[cross["same_gold"]]
    uids = set(cross.loc[cross["split_a"] == "dev", "uid_a"]) | set(cross.loc[cross["split_b"] == "dev", "uid_b"])
    return uids


def prediction_files(results: Path) -> dict[str, Path]:
    files = {p.parent.name: p for p in sorted((results / "phase3").glob("*/dev_predictions.parquet"))}
    for p in sorted((results / "phase4" / "eval").glob("*/seed*/dev_predictions.parquet")):
        files[f"{p.parent.parent.name} {p.parent.name}"] = p
    return files


def macro(frame: pd.DataFrame, column: str) -> float:
    return float(frame.groupby("domain")[column].mean().mean())


def main() -> None:
    cfg = load_config()
    processed = REPO_ROOT / cfg["paths"]["data_processed"]
    train, dev = load_selection(processed, "train_eligible"), load_selection(processed, "dev_selection")
    population = pd.concat([train, dev], ignore_index=True)
    audit_dir, results = REPO_ROOT / "results" / "data_audit", REPO_ROOT / "results"

    report, flags, all_pairs = {"population": {"train_eligible": len(train), "dev_selection": len(dev)},
                                "thresholds": {}}, {}, []
    for threshold in THRESHOLDS:
        pairs = find_duplicate_pairs(population, threshold)
        cross = pairs[pairs["split_a"] != pairs["split_b"]].assign(threshold=threshold)
        all_pairs.append(cross)
        for same_gold in (False, True):
            uids = flagged_dev(pairs, same_gold)
            flags[(threshold, same_gold)] = uids
            key = f"{threshold:.2f}" + ("_same_gold" if same_gold else "_any_gold")
            report["thresholds"][key] = {
                "n_dev_flagged": len(uids),
                "share_of_dev_selection": round(len(uids) / len(dev), 4),
                "by_domain": dev[dev["query_uid"].isin(uids)].groupby("domain").size().astype(int).to_dict(),
                "dev_query_uids": sorted(uids),
            }
    pairs_frame = pd.concat(all_pairs, ignore_index=True)
    pairs_frame.to_csv(audit_dir / "dev_residual_overlap_pairs.csv", index=False)
    (audit_dir / "dev_residual_overlap.json").write_text(json.dumps(report, indent=2))

    rows = []
    for name, path in prediction_files(results).items():
        frame = pd.read_parquet(path, columns=["query_uid", "domain", "recall@1", "mrr@10"])
        row = {"model": name, "n_all": len(frame), "macro_recall@1_all": macro(frame, "recall@1"),
               "macro_mrr@10_all": macro(frame, "mrr@10")}
        for (threshold, same_gold), uids in flags.items():
            if not same_gold:
                continue
            kept = frame[~frame["query_uid"].isin(uids)]
            tag = f"excl{threshold:.2f}"
            row[f"n_{tag}"] = len(kept)
            row[f"macro_recall@1_{tag}"] = macro(kept, "recall@1")
            row[f"delta_recall@1_{tag}"] = row[f"macro_recall@1_{tag}"] - row["macro_recall@1_all"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results / "dev_overlap_sensitivity.csv", index=False)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "dev_query_uids"}
                      for k, v in report["thresholds"].items()}, indent=2))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
