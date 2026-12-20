"""Fine-tune a generative retriever (M6 DSI, M7 STAIR-flat, M8 full STAIR) with LoRA (roadmap 4.7, 4.9, 4.14).

Trains on train_eligible (+ corpus passages), early-stops on dev_selection, and writes:
    experiments/phase4/<model>/seed<seed>/best_adapter, last/           (weights, git-ignored)
    results/phase4/<model>/seed<seed>/train_log.csv, epochs.csv,
        training_summary.json, dev_predictions_best_epoch.parquet       (tracked)

Usage:
    python scripts/train_generative.py --model m8_stair
    python scripts/train_generative.py --model m6_dsi --resume
    python scripts/train_generative.py --model m8_stair --debug          # 0.5B backbone, 1 epoch, 20 steps
    python scripts/train_generative.py --model m8_stair --fold 0 --resume  # Phase 6 out-of-fold M8 (configs/hybrid.yaml)

With ``--fold k`` M8 is trained on train_eligible minus fold k of the split in configs/hybrid.yaml ``oof`` for a fixed
number of epochs (no dev scoring), then scores the held-out questions with constrained decoding:
    experiments/phase6/oof/m8_oof_fold<k>/seed<seed>/best_adapter
    results/phase6/oof/m8_oof_fold<k>/seed<seed>/oof_predictions.parquet, oof_summary.json (written last)
"""

from __future__ import annotations

import argparse
import gc
import json

import pandas as pd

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
    parser.add_argument("--fold", type=int, help="Phase 6: train without this fold and score it (M8 only)")
    args = parser.parse_args()
    if args.fold is not None and (args.model != "m8_stair" or args.debug):
        parser.error("--fold is for the full M8 run only")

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
    stop_after, held = None, None
    if args.fold is not None:
        oof = load_yaml("configs/hybrid.yaml")["oof"]
        train_queries, held = split_fold(train_queries, oof, args.fold)
        dev_queries, stop_after = None, oof["epochs"]
        name = f"m8_oof_fold{args.fold}"
        paths = RunPaths(REPO_ROOT / oof["output_dir"] / name / tag, REPO_ROOT / oof["results_dir"] / name / tag)
        log.info("fold %d (%s): training on %d questions, scoring %d", args.fold, oof["design"],
                 len(train_queries), len(held))

    run_cfg = {**base, "seed": seed, "phase4": {"model": args.model, **cfg, "models": cfg["models"][args.model]}}
    with start_run(run_cfg, run_name=f"phase4-{args.model}-{tag}", tags={"phase": "4", "model": args.model}) as run:
        result = train(args.model, cfg, documents, toc, train_queries, dev_queries, paths, seed, backbone=backbone,
                       max_epochs=max_epochs, max_steps_per_epoch=max_steps, resume=args.resume,
                       log=log.info, mlflow_run=run, stop_after=stop_after)
    if held is not None:
        gc.collect()
        score_held_out(cfg, args.model, documents, toc, held, paths, seed)
        return
    log.info("done: best epoch %s, dev macro R@1 %.4f", result["best_epoch"], result["best"]["dev_macro_recall@1"])
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


def split_fold(train_queries: pd.DataFrame, oof: dict, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training questions, held-out questions) for one fold. The fold file must cover exactly train_eligible."""
    folds = pd.read_csv(REPO_ROOT / oof["folds_file"])
    if set(folds["query_uid"]) != set(train_queries["query_uid"]) or not folds["query_uid"].is_unique:
        raise ValueError("folds file does not match train_eligible; rebuild it with scripts/run_hybrid.py")
    if fold not in set(folds[oof["design"]]):
        raise ValueError(f"no fold {fold} in design {oof['design']!r}")
    held_uids = set(folds.loc[folds[oof["design"]] == fold, "query_uid"])
    held = train_queries[train_queries["query_uid"].isin(held_uids)].reset_index(drop=True)
    return train_queries[~train_queries["query_uid"].isin(held_uids)].reset_index(drop=True), held


def score_held_out(cfg: dict, model: str, documents, toc, held: pd.DataFrame, paths: RunPaths, seed: int) -> None:
    """Rank the held-out questions with the fold adapter, exactly as the full M8 ranks dev (constrained beams)."""
    import torch

    from adaptive_stair.eval.runner import evaluate, save_predictions
    from adaptive_stair.retrievers.generative import GenerativeRetriever

    torch.cuda.empty_cache()
    model_cfg, eval_cfg = cfg["models"][model], cfg["eval"]
    retriever = GenerativeRetriever(name=model, backbone=cfg["backbone"], prompt_style=model_cfg["prompt_style"],
                                    target_scheme=model_cfg["target_scheme"], constrained=True,
                                    num_beams=eval_cfg["num_beams"], max_new_tokens=eval_cfg["max_new_tokens"],
                                    adapter_path=str(paths.best), toc=toc, scheme_seed=seed).fit(documents)
    predictions, per_query, summary = evaluate(retriever, held, documents, depth=eval_cfg["depth"], warmup=0,
                                               progress=True)
    summary.update({"selection": "train_eligible held-out fold", "adapter": str(paths.best), "seed": seed,
                    "n_held_out": len(held)})
    save_predictions(predictions, per_query, paths.results_dir / "oof_predictions.parquet")
    (paths.results_dir / "oof_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({"held_out": len(held), "macro": summary["macro"]}, indent=2))


if __name__ == "__main__":
    main()
