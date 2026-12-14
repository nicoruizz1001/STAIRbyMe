"""Recompute output diagnostics of a saved generative run from its predictions, without re-running the model.

Before 2026-12-14 the runner counted warm-up beams in ``run.output_match_counts`` (M5: 4,940 beams counted for
4,820 measured ones) and did not report strict validity. This rewrites both fields of ``summary.json`` from the saved
per-query ``extra`` labels; retrieval metrics are not touched.

Usage:
    python scripts/refresh_generative_diagnostics.py results/phase3/zero_shot_llm
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from adaptive_stair.eval.metrics import validity_summary
from adaptive_stair.eval.report import write_phase3_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        predictions = pd.read_parquet(run_dir / "dev_predictions.parquet")
        counts = Counter(m for e in predictions["extra"] if e for m in json.loads(e)["match"])
        summary = json.loads((run_dir / "summary.json").read_text())
        old = summary["run"].get("output_match_counts")
        summary["run"]["output_match_counts"] = dict(counts)
        summary["validity"] = validity_summary(predictions)
        summary.setdefault("notes", []).append(
            f"diagnostics recomputed from saved predictions (scripts/refresh_generative_diagnostics.py); "
            f"previous output_match_counts {old} included warm-up beams")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(run_dir, dict(counts), {k: round(v["macro"], 4) for k, v in summary["validity"].items()})
        write_phase3_report(run_dir.parent)


if __name__ == "__main__":
    main()
