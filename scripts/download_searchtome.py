"""Roadmap 2.1 — download meghanadh/SearchTome at the pinned revision.

Usage:  python scripts/download_searchtome.py [--force]
"""

from __future__ import annotations

import argparse
import json

from adaptive_stair.data.download import compare_with_expected, download_searchtome
from adaptive_stair.utils.config import load_yaml
from adaptive_stair.utils.logging_utils import get_logger

log = get_logger("download_searchtome")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()

    cfg = load_yaml("configs/data.yaml")
    st = cfg["searchtome"]
    log.info("Downloading %s @ %s", st["repo_id"], st["revision"])
    manifest_path = download_searchtome(cfg, force=args.force)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    log.info("Wrote %s (%d files)", manifest_path, len(manifest["files"]))

    problems = compare_with_expected(manifest, st["expected_counts"])
    total = sum(f.get("records", 0) for f in manifest["files"] if not f["path"].endswith("corpus.jsonl"))
    log.info("Total query records across splits: %d", total)
    if problems:
        for p in problems:
            log.warning("Count mismatch: %s", p)
    else:
        log.info("All per-domain corpus/split record counts match configs/data.yaml")


if __name__ == "__main__":
    main()
