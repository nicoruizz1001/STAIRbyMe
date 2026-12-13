"""Build the processed SearchTome tables, validate them and audit query leakage (roadmap 2.5-2.10).

Outputs (data/processed/, git-ignored except MANIFEST.json):
    documents.parquet, queries.parquet, toc.parquet, query_duplicate_pairs.parquet, MANIFEST.json
Reports (results/data_audit/, tracked):
    validation_report.json, toc_summary.json, leakage_summary.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from adaptive_stair.data.download import sha256_file
from adaptive_stair.data.leakage import annotate_queries, find_duplicate_pairs
from adaptive_stair.data.processed import (
    DOCUMENTS_FILE, PAIRS_FILE, QUERIES_FILE, TOC_FILE,
    add_section_coverage, build_documents, build_queries, build_toc_table, validate,
)
from adaptive_stair.data.searchtome import load_searchtome_domain
from adaptive_stair.data.toc import build_toc
from adaptive_stair.utils.config import REPO_ROOT, load_yaml


def _git_state() -> dict[str, object]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain", "--", "src", "scripts", "configs"))}


def _toc_summary(toc_table: pd.DataFrame, documents: pd.DataFrame) -> dict[str, object]:
    summary = {}
    for domain, nodes in toc_table.groupby("domain", sort=True):
        docs = documents[documents["domain"] == domain]
        flags = Counter(flag for node_flags in nodes["toc_flags"] for flag in node_flags)
        summary[domain] = {
            "corpus_sections": len(docs),
            "inferred_nodes": int((~nodes["in_corpus"] & (nodes["depth"] > 0)).sum()),
            "section_depths": {int(k): int(v) for k, v in docs["depth"].value_counts().sort_index().items()},
            "max_depth": int(docs["depth"].max()),
            "flag_counts": dict(sorted(flags.items())),
            "flagged_nodes": {flag: nodes.loc[nodes["toc_flags"].map(lambda f, flag=flag: flag in f), "node_id"].tolist()
                              for flag in sorted(flags) if flag not in ("inferred_from_numbering", "title_unknown",
                                                                        "parent_inferred")},
        }
    return summary


def _leakage_summary(queries: pd.DataFrame, pairs: pd.DataFrame, threshold: float) -> dict[str, object]:
    def per_domain(mask: pd.Series) -> dict[str, int]:
        counts = queries[mask].groupby("domain").size()
        return {"total": int(mask.sum()), **{d: int(c) for d, c in counts.items()}}

    test = queries["split"] == "test"
    return {
        "near_dup_threshold": threshold,
        "pairs": {
            "total": len(pairs),
            "exact": int(pairs["exact"].sum()),
            "test_vs_train_dev": int(((pairs["split_a"] == "test") ^ (pairs["split_b"] == "test")).sum()),
            "dev_vs_train": int((pairs[["split_a", "split_b"]].apply(set, axis=1) == {"train", "dev"}).sum()),
            "within_split": int((pairs["split_a"] == pairs["split_b"]).sum()),
            "different_gold": int((~pairs["same_gold"]).sum()),
        },
        "test_queries_overlapping_train_dev": per_domain(test & queries["overlaps_train_dev"]),
        "train_dev_queries_near_dup_of_test": per_domain(queries["near_dup_of_test"]),
        "dev_queries_overlapping_train": per_domain(queries["dev_overlaps_train"]),
        "conflicting_label_exact_dups": per_domain(queries["conflicting_label_dup"]),
        "excluded_from_development": per_domain(queries["split"].isin(["train", "dev"]) & ~queries["use_for_development"]),
        "clean_test_queries": per_domain(queries["test_clean"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    data_cfg = load_yaml("configs/data.yaml")
    source, cfg = data_cfg["searchtome"], data_cfg["processing"]
    snapshot_dir = REPO_ROOT / source["local_dir"]
    out_dir, report_dir = REPO_ROOT / cfg["processed_dir"], REPO_ROOT / cfg["report_dir"]

    documents, queries, tocs = [], [], []
    for domain in source["domains"]:
        dataset = load_searchtome_domain(snapshot_dir, domain)
        toc = build_toc(domain, list(dataset.sections_by_title), source["book_titles"].get(domain),
                        generic_headings=tuple(cfg["generic_headings"]),
                        confusable_ratio=cfg["confusable_heading_ratio"])
        documents.append(build_documents(dataset, toc))
        queries.append(build_queries(dataset, toc))
        tocs.append(build_toc_table(toc))
    documents, queries, toc_table = (pd.concat(f, ignore_index=True) for f in (documents, queries, tocs))

    documents = add_section_coverage(documents, queries)
    pairs = find_duplicate_pairs(queries, cfg["near_dup_threshold"])
    queries = annotate_queries(queries, pairs, cfg["exclude_test_near_dups_from_training"])

    errors, warnings = validate(documents, queries, toc_table, source["expected_counts"], cfg["min_section_words"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "validation_report.json").write_text(
        json.dumps({"errors": errors, "warnings": warnings}, indent=2) + "\n", encoding="utf-8")
    if errors:
        parser.exit(1, "Validation failed:\n" + "\n".join(errors) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {DOCUMENTS_FILE: documents, QUERIES_FILE: queries, TOC_FILE: toc_table, PAIRS_FILE: pairs}
    for name, frame in outputs.items():
        frame.to_parquet(out_dir / name, index=False)

    toc_summary = _toc_summary(toc_table, documents)
    leakage = _leakage_summary(queries, pairs, cfg["near_dup_threshold"])
    (report_dir / "toc_summary.json").write_text(json.dumps(toc_summary, indent=2) + "\n", encoding="utf-8")
    (report_dir / "leakage_summary.json").write_text(json.dumps(leakage, indent=2) + "\n", encoding="utf-8")

    raw_manifest = snapshot_dir.parent / "MANIFEST.json"
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"dataset": source["repo_id"], "revision": source["revision"],
                   "raw_manifest_sha256": sha256_file(raw_manifest)},
        "code": _git_state(),
        "processing_config": cfg,
        "files": [{"path": name, "rows": len(frame), "sha256": sha256_file(out_dir / name)}
                  for name, frame in outputs.items()],
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "documents": len(documents), "queries": len(queries), "toc_nodes": len(toc_table),
        "duplicate_pairs": len(pairs), "warnings": {k: (v if isinstance(v, int) else len(v)) for k, v in warnings.items()},
        "test_overlapping_train_dev": leakage["test_queries_overlapping_train_dev"]["total"],
        "excluded_from_development": leakage["excluded_from_development"]["total"],
    }, indent=2))


if __name__ == "__main__":
    main()
