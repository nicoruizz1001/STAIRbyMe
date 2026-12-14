"""Evaluate a fine-tuned generative retriever on dev_selection with the shared runner (roadmap 4.7, 4.9, 4.14, 4.15).

Loads the best adapter of a training run and writes, in the same format as the Phase 3 baselines:
    results/phase4/eval/<model>[_unconstrained]/seed<seed>/dev_predictions.parquet, summary.json
Then rebuilds the combined dev comparison table results/dev_comparison.{csv,md} over Phase 3 and Phase 4.

Constrained decoding is the default. ``--unconstrained`` evaluates the same checkpoint without the trie, which
separates "valid identifier" from "relevant section" (4.13) and feeds the H5 comparison (Phase 5.2).

Usage:
    python scripts/eval_generative.py --model m8_stair
    python scripts/eval_generative.py --model m8_stair --unconstrained
"""

from __future__ import annotations

import argparse
import json
import time

from adaptive_stair.data.processed import load_documents, load_selection, load_toc
from adaptive_stair.eval.report import write_comparison
from adaptive_stair.eval.runner import evaluate, save_predictions
from adaptive_stair.retrievers.generative import GenerativeRetriever
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.seed import set_seed
from adaptive_stair.utils.tracking import start_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["m6_dsi", "m7_flat", "m8_stair"])
    parser.add_argument("--config", default="configs/generative.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--unconstrained", action="store_true")
    parser.add_argument("--adapter", help="adapter directory (default: the run's best_adapter)")
    args = parser.parse_args()

    base, cfg = load_config(), load_yaml(args.config)
    seed = args.seed if args.seed is not None else base["seed"]
    set_seed(seed, base["deterministic"])
    model_cfg, eval_cfg = cfg["models"][args.model], cfg["eval"]
    adapter = args.adapter or str(REPO_ROOT / cfg["output_dir"] / args.model / f"seed{seed}" / "best_adapter")
    processed = REPO_ROOT / base["paths"]["data_processed"]
    documents, toc = load_documents(processed), load_toc(processed)
    queries = load_selection(processed, eval_cfg["selection"])

    key = args.model + ("_unconstrained" if args.unconstrained else "")
    retriever = GenerativeRetriever(name=key, backbone=cfg["backbone"], prompt_style=model_cfg["prompt_style"],
                                    target_scheme=model_cfg["target_scheme"], constrained=not args.unconstrained,
                                    num_beams=eval_cfg["num_beams"], max_new_tokens=eval_cfg["max_new_tokens"],
                                    adapter_path=adapter, toc=toc, scheme_seed=seed).fit(documents)
    start = time.perf_counter()
    predictions, per_query, summary = evaluate(retriever, queries, documents, depth=eval_cfg["depth"],
                                               warmup=eval_cfg["warmup"], progress=True)
    summary["run"]["wall_seconds"] = time.perf_counter() - start
    summary["run"]["output_match_counts"] = dict(retriever.match_counts)
    summary["selection"] = eval_cfg["selection"]
    summary["adapter"] = adapter
    summary["seed"] = seed
    out = REPO_ROOT / cfg["results_dir"] / "eval" / key / f"seed{seed}"     # one directory per seed: never overwritten
    save_predictions(predictions, per_query, out / "dev_predictions.parquet")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    with start_run({**base, "phase4_eval": {"model": key, **retriever.params()}}, run_name=f"phase4-eval-{key}-seed{seed}",
                   tags={"phase": "4", "model": key}):
        import mlflow
        mlflow.log_metrics({f"macro_{k.replace('@', '_at_')}": v for k, v in summary["macro"].items()
                            if isinstance(v, float)})
        mlflow.log_artifact(str(out / "summary.json"))
    print(json.dumps({"model": key, "macro": summary["macro"], "latency_ms": summary["latency_ms"]}, indent=2))
    write_comparison(REPO_ROOT / "results")


if __name__ == "__main__":
    main()
