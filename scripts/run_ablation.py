"""Train and evaluate one Phase 5 variant (roadmap 5.3-5.8). Variants: configs/ablations.yaml.

Uses the Phase 4 trainer unchanged: train_eligible (+ corpus passages), early stopping on dev_selection with the final
constrained decoding. The best epoch's dev predictions are the variant's result. Writes
    experiments/phase5/<variant>/seed<seed>/        adapters and training state (git-ignored weights)
    results/phase5/runs/<variant>/seed<seed>/       curves, dev predictions, training_summary.json, variant.json

Usage:
    python scripts/run_ablation.py --list                                # queue with done/missing status
    python scripts/run_ablation.py --variant m8_shuffled --resume
    python scripts/run_ablation.py --variant m8_stair --seed 43 --resume
    python scripts/run_ablation.py --variant m8_shuffled --debug         # 0.5B backbone, 20 steps, 30 dev queries
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

from adaptive_stair.data.processed import load_documents, load_selection, load_toc
from adaptive_stair.training.ablation import prepare_inputs, variant_config
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.logging_utils import get_logger
from adaptive_stair.utils.seed import set_seed


def queue(ablations: dict) -> list[tuple[str, int]]:
    return [(v, block["seed"]) for block in ablations["queue"] for v in block["variants"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant")
    parser.add_argument("--config", default="configs/ablations.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug", action="store_true", help="0.5B backbone, 1 epoch of 20 steps, 30 dev queries")
    parser.add_argument("--list", action="store_true", help="print '<variant> <seed> <done|missing>' in queue order")
    args = parser.parse_args()

    ablations = load_yaml(args.config)
    results_root = REPO_ROOT / ablations["results_dir"]
    if args.list:
        sys.stdout.reconfigure(newline="\n")          # read by bash: no carriage returns on Windows
        for variant, seed in queue(ablations):
            done = (results_root / variant / f"seed{seed}" / "training_summary.json").exists()
            print(variant, seed, "done" if done else "missing")
        return
    if not args.variant:
        parser.error("--variant is required (or use --list)")

    from adaptive_stair.training.trainer import RunPaths, train
    from adaptive_stair.utils.tracking import start_run

    base = load_config()
    cfg = variant_config(load_yaml(ablations["base_config"]), ablations, args.variant)
    variant = ablations["variants"][args.variant]
    seed = args.seed if args.seed is not None else base["seed"]
    if args.variant in ("m6_dsi", "m7_flat", "m8_stair") and seed == base["seed"] and not args.debug:
        parser.error(f"{args.variant} seed {seed} is the Phase 4 run; it is not retrained here")
    set_seed(seed, base["deterministic"])
    log = get_logger(f"phase5.{args.variant}", base["logging"]["level"], REPO_ROOT / base["logging"]["dir"])

    processed = REPO_ROOT / base["paths"]["data_processed"]
    documents, toc = load_documents(processed), load_toc(processed)
    toc, train_queries = prepare_inputs(variant, ablations, toc, load_selection(processed, cfg["train"]["selection"]))
    dev_queries = load_selection(processed, cfg["eval"]["selection"])
    tag, backbone, max_epochs, max_steps = f"seed{seed}", None, None, None
    if args.debug:
        backbone, max_epochs, max_steps, tag = cfg["debug_backbone"], 1, 20, f"debug_seed{seed}"
        dev_queries = dev_queries.groupby("domain").head(5).reset_index(drop=True)
        results_root = REPO_ROOT / ablations["output_dir"] / "debug_results"       # never mixed with real results
    paths = RunPaths(REPO_ROOT / ablations["output_dir"] / args.variant / tag, results_root / args.variant / tag)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    uids = "\n".join(sorted(train_queries["query_uid"]))
    (paths.results_dir / "variant.json").write_text(json.dumps({
        "variant": args.variant, "seed": seed, **variant, "n_train_questions": len(train_queries),
        "n_sections_with_questions": int(train_queries["gold_section_id"].nunique()),
        "train_questions_by_domain": train_queries.groupby("domain").size().to_dict(),
        "train_uid_sha256": hashlib.sha256(uids.encode()).hexdigest(),
        "subset_seed": ablations["subset_seed"], "shuffle_seed": ablations["shuffle_seed"]}, indent=2),
        encoding="utf-8")

    run_cfg = {**base, "seed": seed, "phase5": {"variant": args.variant, **variant, "train": cfg["train"]}}
    with start_run(run_cfg, run_name=f"phase5-{args.variant}-{tag}", tags={"phase": "5", "model": args.variant}) as run:
        result = train(args.variant, cfg, documents, toc, train_queries, dev_queries, paths, seed, backbone=backbone,
                       max_epochs=max_epochs, max_steps_per_epoch=max_steps, resume=args.resume, log=log.info,
                       mlflow_run=run)
    log.info("done: best epoch %s, dev macro R@1 %.4f", result["best_epoch"], result["best"]["dev_macro_recall@1"])


if __name__ == "__main__":
    main()
