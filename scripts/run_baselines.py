"""Tune and evaluate the Phase 3 baselines on dev_selection (roadmap 3.5-3.12).

For each model in configs/baselines.yaml:
  1. run every grid point on dev_selection and write results/phase3/tuning/<model>.csv;
  2. pick the configuration with the best macro Recall@1 (ties: macro MRR@10, then grid order);
  3. re-run that configuration in a fresh process state for clean timing, and save
     results/phase3/<model>/dev_predictions.parquet and summary.json, and log it to MLflow;
  4. record the choice in results/phase3/selected_params.json.
Then results/phase3/dev_summary.{csv,md} and figures are rebuilt from every saved summary.

The test split is never loaded here.

Usage:
    python scripts/run_baselines.py                       # all models
    python scripts/run_baselines.py --models bm25_section dense_section
    python scripts/run_baselines.py --models zero_shot_llm --limit 20   # smoke run, not saved as a result
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import time
from pathlib import Path

import pandas as pd

from adaptive_stair.data.processed import load_documents, load_selection, load_toc
from adaptive_stair.eval.report import write_phase3_report
from adaptive_stair.eval.runner import evaluate, save_predictions
from adaptive_stair.retrievers.registry import build_retriever
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.logging_utils import get_logger
from adaptive_stair.utils.seed import set_seed
from adaptive_stair.utils.tracking import start_run


def grid_points(spec: dict) -> list[dict]:
    grid = spec.get("grid") or {}
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))] or [{}]


def metric(summary: dict, path: list[str]) -> float:
    return summary[path[0]][path[1]]


def release(retriever) -> None:
    del retriever
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--models", nargs="*", help="subset of models (default: all in the config)")
    parser.add_argument("--limit", type=int, help="first N queries per domain only (smoke test; nothing is saved)")
    parser.add_argument("--no-tune", action="store_true", help="skip the grid, use the saved or first grid point")
    parser.add_argument("--report-only", action="store_true", help="only rebuild the summary table and figures")
    args = parser.parse_args()

    cfg = load_config()
    spec = load_yaml(args.config)
    p3 = spec["phase3"]
    out_dir = REPO_ROOT / p3["output_dir"]
    log = get_logger("phase3", cfg["logging"]["level"], REPO_ROOT / cfg["logging"]["dir"])
    if args.report_only:
        write_phase3_report(out_dir)
        return

    set_seed(cfg["seed"], cfg["deterministic"])
    processed = REPO_ROOT / cfg["paths"]["data_processed"]
    documents, toc = load_documents(processed), load_toc(processed)
    queries = load_selection(processed, p3["selection"])
    smoke = args.limit is not None
    if smoke:
        queries = queries.groupby("domain", sort=True).head(args.limit).reset_index(drop=True)
    log.info("selection %s: %d queries %s", p3["selection"], len(queries), queries.groupby("domain").size().to_dict())

    selected_path = out_dir / "selected_params.json"
    selected = json.loads(selected_path.read_text()) if selected_path.exists() else {}
    depth, warmup, ks = p3["depth"], p3["warmup"], cfg["eval"]["ks"]

    for name in args.models or list(spec["models"]):
        model_spec = spec["models"][name]
        kind, fixed = model_spec["kind"], model_spec.get("fixed", {})
        points = grid_points(model_spec)
        if args.no_tune and len(points) > 1:
            points = [selected[name]["grid_point"]] if name in selected else points[:1]

        rows, best = [], None
        if len(points) > 1:
            log.info("%s: tuning %d grid points", name, len(points))
            for i, point in enumerate(points):
                retriever = build_retriever(kind, {**fixed, **point}, toc).fit(documents)
                _, _, summary = evaluate(retriever, queries, documents, ks, depth, warmup=0)
                row = {**point, "macro_recall@1": summary["macro"]["recall@1"],
                       "macro_mrr@10": summary["macro"]["mrr@10"], "macro_ndcg@3": summary["macro"]["ndcg@3"],
                       "micro_recall@1": summary["micro"]["recall@1"], "build_seconds": retriever.stats.build_seconds,
                       "n_units": retriever.stats.n_units}
                rows.append(row)
                key = (metric(summary, p3["selection_metric"]), metric(summary, p3["tie_metric"]), -i)
                if best is None or key > best[0]:
                    best = (key, point)
                log.info("  [%d/%d] %s -> macro R@1 %.4f", i + 1, len(points), point, row["macro_recall@1"])
                release(retriever)
            chosen = best[1]
            if not smoke:
                tuning_dir = out_dir / "tuning"
                tuning_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(tuning_dir / f"{name}.csv", index=False)
        else:
            chosen = points[0]

        params = {**fixed, **chosen}
        log.info("%s: final run with %s", name, params)
        retriever = build_retriever(kind, params, toc).fit(documents)
        start = time.perf_counter()
        predictions, per_query, summary = evaluate(retriever, queries, documents, ks, depth, warmup,
                                                   progress=kind == "generative")
        summary["run"]["wall_seconds"] = time.perf_counter() - start
        summary["selection"] = p3["selection"]
        summary["grid_point"] = chosen
        summary["n_grid_points"] = len(points)
        if hasattr(retriever, "match_counts"):
            summary["run"]["output_match_counts"] = dict(retriever.match_counts)
        log.info("%s: macro R@1 %.4f  MRR@10 %.4f  nDCG@3 %.4f  median latency %.1f ms", name,
                 summary["macro"]["recall@1"], summary["macro"]["mrr@10"], summary["macro"]["ndcg@3"],
                 summary["latency_ms"]["median"])
        if smoke:
            release(retriever)
            continue

        model_dir = out_dir / name
        save_predictions(predictions, per_query, model_dir / "dev_predictions.parquet")
        (model_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        selected[name] = {"kind": kind, "params": params, "grid_point": chosen, "selected_on": p3["selection"],
                          "selection_metric": p3["selection_metric"]}
        selected_path.write_text(json.dumps(selected, indent=2))
        run_cfg = {**cfg, "phase3": {"model": name, "kind": kind, "params": params, "selection": p3["selection"]}}
        with start_run(run_cfg, run_name=f"phase3-{name}", tags={"phase": "3", "model": name}):
            import mlflow
            mlflow.log_metrics({f"macro_{k.replace('@', '_at_')}": v for k, v in summary["macro"].items()
                                if isinstance(v, float)})
            mlflow.log_metrics({"latency_median_ms": summary["latency_ms"]["median"],
                                "latency_p95_ms": summary["latency_ms"]["p95"],
                                "build_seconds": summary["run"]["index"]["build_seconds"]})
            mlflow.log_artifact(str(model_dir / "summary.json"))
        release(retriever)

    if not smoke:
        write_phase3_report(out_dir)


if __name__ == "__main__":
    main()
