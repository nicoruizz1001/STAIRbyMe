"""Label audit (roadmap 2.12): draw the stratified sample, or summarize the annotations.

    python scripts/label_audit.py sample      -> results/label_audit/sample.csv
    python scripts/label_audit.py summarize   -> results/label_audit/summary.json (from annotations.csv)
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from adaptive_stair.data.label_audit import build_audit_sheet, draw_sample, summarize
from adaptive_stair.data.processed import load_documents, load_queries
from adaptive_stair.utils.config import REPO_ROOT, load_config

PER_DOMAIN = {"train": 15, "dev": 5}
OUT_DIR = REPO_ROOT / "results" / "label_audit"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sample", "summarize"])
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    processed = REPO_ROOT / "data" / "processed"

    if args.command == "sample":
        queries = load_queries(processed, ["train", "dev"])
        sample = draw_sample(queries, PER_DOMAIN, seed=load_config()["seed"])
        sheet = build_audit_sheet(sample, load_documents(processed))
        sheet.to_csv(OUT_DIR / "sample.csv", index=False, encoding="utf-8")
        print(f"wrote {len(sheet)} rows to {(OUT_DIR / 'sample.csv').relative_to(REPO_ROOT)}")
    else:
        sheet = pd.read_csv(OUT_DIR / "annotations.csv", keep_default_na=False, encoding="utf-8")
        summary = summarize(sheet)
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
