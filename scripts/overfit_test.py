"""Tiny overfit test (roadmap 4.5): verify that the loss falls and that decoding returns the trained identifiers.

Fine-tunes a fresh LoRA adapter on a handful of training questions from one domain for a fixed number of steps,
then decodes the same questions with constrained and unconstrained beam search. A working pipeline drives the loss
close to zero and reproduces (nearly) every trained identifier. It also measures training throughput, which is
used to re-estimate the compute budget (protocol §6).

Writes results/phase4/overfit_test_<model>.json.

Usage:
    python scripts/overfit_test.py                      # 0.5B debug backbone, M8 format
    python scripts/overfit_test.py --model m6_dsi --backbone Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from adaptive_stair.data.processed import load_documents, load_selection, load_toc
from adaptive_stair.eval.metrics import score_predictions, summarize
from adaptive_stair.llm.prompts import PromptBuilder
from adaptive_stair.llm.targets import build_scheme
from adaptive_stair.llm.toc_text import build_domain_tocs
from adaptive_stair.retrievers.generative import GenerativeRetriever
from adaptive_stair.training.sft import build_examples, pack, pack_batches, packed_loss
from adaptive_stair.training.trainer import build_model
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="m8_stair", choices=["m6_dsi", "m7_flat", "m8_stair"])
    parser.add_argument("--backbone")
    parser.add_argument("--domain", default="natural_sciences")
    parser.add_argument("--n", type=int, default=48, help="training questions")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-adapter", help="directory to save the overfit adapter (for debugging)")
    args = parser.parse_args()

    import torch

    base, cfg = load_config(), load_yaml("configs/generative.yaml")
    set_seed(base["seed"], base["deterministic"])
    backbone = args.backbone or cfg["debug_backbone"]
    model_cfg = cfg["models"][args.model]
    processed = REPO_ROOT / base["paths"]["data_processed"]
    documents, toc = load_documents(processed), load_toc(processed)
    queries = load_selection(processed, "train_eligible")
    # one question per section first (so the model must learn many distinct identifiers), then fill up to --n
    queries = queries[queries["domain"] == args.domain].sample(frac=1.0, random_state=base["seed"])
    first = queries.drop_duplicates("gold_section_id")
    queries = pd.concat([first, queries.drop(first.index)]).head(args.n).reset_index(drop=True)

    model, tokenizer = build_model(backbone, cfg["lora"], "bfloat16", True)
    tocs = build_domain_tocs(toc)
    scheme = build_scheme(model_cfg["target_scheme"], tocs, base["seed"])
    builder = PromptBuilder(tokenizer, model_cfg["prompt_style"], tocs, scheme)
    examples = build_examples(builder, queries)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    losses, tokens = [], 0
    model.train()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(args.steps):
        for batch in pack_batches(examples, cfg["train"]["suffixes_per_batch"], step):
            packed = pack(builder.prefix_ids(args.domain), batch)
            loss = packed_loss(model, packed)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            tokens += len(packed)
    seconds = time.perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated() / 2**20

    if args.save_adapter:
        model.save_pretrained(args.save_adapter)
    model.eval()
    model.config.use_cache = True
    results = {}
    for constrained in (True, False):
        retriever = GenerativeRetriever(name="overfit", backbone=backbone, prompt_style=model_cfg["prompt_style"],
                                        target_scheme=model_cfg["target_scheme"], constrained=constrained,
                                        num_beams=5, toc=toc, scheme_seed=base["seed"], model=model,
                                        tokenizer=tokenizer).fit(documents)
        rows = []
        for row in queries.itertuples(index=False):
            ranking = retriever.retrieve(row.query, row.domain, 10)
            rows.append({"query_uid": row.query_uid, "domain": row.domain, "gold_section_id": row.gold_section_id,
                         "ranked_ids": ranking.section_ids, "top_output": ranking.extra["raw_outputs"][0],
                         "top_score": ranking.scores[0], "outputs": ranking.extra["raw_outputs"][:3],
                         "scores": [round(x, 4) for x in ranking.scores[:3]]})
        preds = pd.DataFrame(rows)
        summary = summarize(score_predictions(preds, documents))
        results["constrained" if constrained else "unconstrained"] = {
            "train_recall@1": summary["micro"]["recall@1"], "invalid_rate@1": summary["micro"]["invalid_rate@1"],
            "examples": preds.head(3)[["gold_section_id", "top_output"]].to_dict("records"),
            "misses": preds[[r[0] != g if len(r) else True for r, g in zip(preds["ranked_ids"], preds["gold_section_id"])]]
            [["query_uid", "gold_section_id", "outputs", "scores"]].to_dict("records")}

    first, last = float(np.mean(losses[:2])), float(np.mean(losses[-2:]))
    report = {"backbone": backbone, "model": args.model, "domain": args.domain, "n_questions": len(examples),
              "n_distinct_sections": int(queries["gold_section_id"].nunique()),
              "optimizer_steps": len(losses), "lr": args.lr, "loss_first": first, "loss_last": last,
              "loss_ratio": last / first, "prefix_tokens": len(builder.prefix_ids(args.domain)),
              "train_tokens": tokens, "train_seconds": seconds, "tokens_per_second": tokens / seconds,
              "seconds_per_step": seconds / len(losses), "cuda_peak_mb": peak_mb, "decoding": results,
              "passed": bool(last < 0.1 * first and results["constrained"]["train_recall@1"] >= 0.9)}
    out = REPO_ROOT / cfg["results_dir"] / f"overfit_test_{args.model}_{backbone.split('/')[-1]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
