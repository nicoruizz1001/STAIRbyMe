"""Fine-tune a generative retriever (M6 DSI, M7 STAIR-flat, M8 full STAIR) with LoRA (roadmap 4.7, 4.9, 4.14).

Trains on train_eligible (+ corpus passages), early-stops on dev_selection, and writes:
    experiments/phase4/<model>/seed<seed>/best_adapter, last/           (weights, git-ignored)
    results/phase4/<model>/seed<seed>/train_log.csv, epochs.csv,
        training_summary.json, dev_predictions_best_epoch.parquet       (tracked)

Usage:
    python scripts/train_generative.py --model m8_stair
    python scripts/train_generative.py --model m6_dsi --resume
    python scripts/train_generative.py --model m8_stair --debug          # 0.5B backbone, 1 epoch, 20 steps
"""

from __future__ import annotations

import argparse
import json

from adaptive_stair.data.processed import load_documents, load_selection, load_toc
from adaptive_stair.training.trainer import RunPaths, train
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.logging_utils import get_logger
from adaptive_stair.utils.seed import set_seed
from adaptive_stair.utils.tracking import start_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["m6_dsi", "m7_flat", "m8_stair"])
    parser.add_argument("--config", default="configs/generative.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug", action="store_true", help="0.5B backbone, 1 epoch of 20 steps, 30 dev queries")
    parser.add_argument("--max-epochs", type=int)
    args = parser.parse_args()

    base = load_config()
    cfg = load_yaml(args.config)
    seed = args.seed if args.seed is not None else base["seed"]
    set_seed(seed, base["deterministic"])
    log = get_logger(f"phase4.{args.model}", base["logging"]["level"], REPO_ROOT / base["logging"]["dir"])

    processed = REPO_ROOT / base["paths"]["data_processed"]
    documents, toc = load_documents(processed), load_toc(processed)
    train_queries = load_selection(processed, cfg["train"]["selection"])
    dev_queries = load_selection(processed, cfg["eval"]["selection"])
    tag = f"seed{seed}"
    backbone, max_epochs, max_steps = None, args.max_epochs, None
    if args.debug:
        backbone, max_epochs, max_steps, tag = cfg["debug_backbone"], 1, 20, f"debug_seed{seed}"
        dev_queries = dev_queries.groupby("domain").head(5).reset_index(drop=True)
    paths = RunPaths(REPO_ROOT / cfg["output_dir"] / args.model / tag, REPO_ROOT / cfg["results_dir"] / args.model / tag)

    run_cfg = {**base, "seed": seed, "phase4": {"model": args.model, **cfg, "models": cfg["models"][args.model]}}
    with start_run(run_cfg, run_name=f"phase4-{args.model}-{tag}", tags={"phase": "4", "model": args.model}) as run:
        result = train(args.model, cfg, documents, toc, train_queries, dev_queries, paths, seed, backbone=backbone,
                       max_epochs=max_epochs, max_steps_per_epoch=max_steps, resume=args.resume,
                       log=log.info, mlflow_run=run)
    log.info("done: best epoch %s, dev macro R@1 %.4f", result["best_epoch"], result["best"]["dev_macro_recall@1"])
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
