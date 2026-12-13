"""Verify the pinned SearchTome files, counts, schema, and label references."""

from __future__ import annotations

import argparse
import json

from adaptive_stair.data.download import compare_with_expected, sha256_file
from adaptive_stair.data.searchtome import QUERY_SPLITS, load_searchtome_domain
from adaptive_stair.utils.config import REPO_ROOT, load_yaml


def main() -> None:
    config = load_yaml("configs/data.yaml")["searchtome"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=[*config["domains"], "all"], default=config["dev_domain"])
    args = parser.parse_args()
    domains = config["domains"] if args.domain == "all" else [args.domain]
    snapshot_dir = REPO_ROOT / config["local_dir"]

    try:
        manifest = json.loads((snapshot_dir.parent / "MANIFEST.json").read_text(encoding="utf-8"))
        for field, expected in (
            ("dataset", config["repo_id"]),
            ("resolved_revision", config["revision"]),
            ("license", config["license"]),
        ):
            if manifest[field] != expected:
                raise ValueError(f"Manifest {field} must be {expected!r}")

        hashes = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        files = ["README.md", "LICENSE", "stats.json"]
        files.extend(f"{domain}/{split}.jsonl" for domain in domains for split in ("corpus", *QUERY_SPLITS))
        for relative_path in files:
            if sha256_file(snapshot_dir / relative_path) != hashes.get(relative_path):
                raise ValueError(f"Snapshot hash mismatch for {relative_path}")

        counts = {"files": []}
        summary = {}
        for domain in domains:
            dataset = load_searchtome_domain(snapshot_dir, domain)
            domain_counts = {"corpus": len(dataset.sections_by_title)}
            domain_counts.update({split: len(rows) for split, rows in dataset.queries_by_split.items()})
            summary[domain] = domain_counts
            counts["files"].extend(
                {"path": f"{domain}/{split}.jsonl", "records": count}
                for split, count in domain_counts.items()
            )

        problems = compare_with_expected(counts, {domain: config["expected_counts"][domain] for domain in domains})
        if problems:
            raise ValueError("\n".join(problems))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"SearchTome audit failed: {error}\n")

    print(json.dumps({"revision": config["revision"], "license": config["license"], "domains": summary}, indent=2))


if __name__ == "__main__":
    main()
