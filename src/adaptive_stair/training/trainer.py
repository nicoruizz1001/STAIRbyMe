"""LoRA fine-tuning loop for the generative retrievers (roadmap 4.4, 4.7, 4.9, 4.14, 4.15).

* LoRA adapters on every attention and MLP projection of a bf16 backbone, gradient checkpointing, AdamW with linear
  warm-up and linear decay, gradient clipping.
* One optimizer step = one packed batch (``sft.pack``): ``suffixes_per_batch`` examples of one domain after their
  shared prompt prefix. Loss = mean cross-entropy over the batch's target tokens.
* After every epoch the adapter is evaluated on ``dev_selection`` with the same constrained beam search used for
  final inference. The best epoch by macro Recall@1 (ties: macro MRR@10) is kept; training stops after ``patience``
  epochs without improvement or at ``max_epochs``.
* Checkpoints: ``best_adapter/`` and ``last/`` (adapter, optimizer, scheduler and RNG state) under the run directory,
  so an interrupted run resumes from the last finished epoch with ``resume=True``. Each is written to a ``.tmp``
  directory and swapped in whole, so an interruption never leaves a mix of two epochs. On resume, the step log rows
  of the interrupted epoch are dropped.
* Curves: ``train_log.csv`` (per step) and ``epochs.csv`` (per epoch) in the results directory, mirrored to MLflow.
* Fixed-length mode (Phase 6 out-of-fold M8): ``dev_queries=None`` skips dev scoring and keeps every epoch's adapter
  as ``best_adapter``; ``stop_after`` ends training after that epoch while the learning-rate schedule still spans
  ``max_epochs``, so the adapter matches the state of a full run at the same epoch.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..eval.runner import evaluate, save_predictions
from ..llm.prompts import PromptBuilder
from ..llm.targets import build_scheme
from ..llm.toc_text import build_domain_tocs
from ..retrievers.generative import GenerativeRetriever
from .sft import build_examples, pack, pack_batches, packed_loss, passages_before_heading


@dataclass
class RunPaths:
    run_dir: Path
    results_dir: Path

    @property
    def best(self) -> Path:
        return self.run_dir / "best_adapter"

    @property
    def last(self) -> Path:
        return self.run_dir / "last"


def build_model(backbone: str, lora_cfg: dict, dtype: str, gradient_checkpointing: bool, adapter: Path | None = None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForCausalLM.from_pretrained(backbone, torch_dtype=getattr(torch, dtype),
                                                 attn_implementation="sdpa").cuda()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"],
                                                 lora_dropout=lora_cfg["dropout"],
                                                 target_modules=list(lora_cfg["target_modules"]),
                                                 task_type="CAUSAL_LM"))
    return model, tokenizer


def _replace_dir(tmp: Path, final: Path) -> None:
    """Swap a fully written ``tmp`` directory into place. An interruption leaves either the old or the new
    directory complete (plus a stray ``.old``/``.tmp`` that the next save removes), never a mix of both."""
    import shutil

    old = final.with_name(final.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


def _fresh_tmp(final: Path) -> Path:
    import shutil

    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def _recover_dir(final: Path) -> None:
    """After a crash between the two renames of :func:`_replace_dir`, only ``.old`` holds the last complete copy."""
    old = final.with_name(final.name + ".old")
    if not final.exists() and old.exists():
        old.rename(final)


def trim_step_log(step_log: Path, last_finished_epoch: int) -> None:
    """Drop step rows of epochs after the last finished one (an interrupted epoch is re-run from its start)."""
    done = pd.read_csv(step_log)
    done[done["epoch"] <= last_finished_epoch].to_csv(step_log, index=False)


def _lr_lambda(total_steps: int, warmup_steps: int):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return f


def _rng_state() -> dict[str, Any]:
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def _set_rng_state(state: dict[str, Any]) -> None:
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def dev_evaluate(model, tokenizer, model_cfg: dict, eval_cfg: dict, documents, toc, queries, backbone: str,
                 seed: int):
    """Score the current adapter on the dev queries with the final decoding setup.

    ``model.eval()`` must come before ``fit``: fitting encodes each domain's prompt prefix into a KV cache, and in
    training mode LoRA dropout would make that cache (and every dev score built on it) random.
    """
    model.eval()
    model.config.use_cache = True
    try:
        retriever = GenerativeRetriever(name="dev_eval", backbone=backbone, prompt_style=model_cfg["prompt_style"],
                                        target_scheme=model_cfg["target_scheme"], constrained=eval_cfg["constrained"],
                                        num_beams=eval_cfg["num_beams"], max_new_tokens=eval_cfg["max_new_tokens"],
                                        toc=toc, scheme_seed=seed, model=model, tokenizer=tokenizer).fit(documents)
        return evaluate(retriever, queries, documents, depth=eval_cfg["depth"], warmup=0)
    finally:
        model.config.use_cache = False


def train(name: str, cfg: dict, documents: pd.DataFrame, toc: pd.DataFrame, train_queries: pd.DataFrame,
          dev_queries: pd.DataFrame, paths: RunPaths, seed: int, backbone: str | None = None,
          max_epochs: int | None = None, max_steps_per_epoch: int | None = None, resume: bool = False,
          log=print, mlflow_run=None, stop_after: int | None = None) -> dict[str, Any]:
    import torch

    model_cfg, train_cfg, eval_cfg = cfg["models"][name], cfg["train"], cfg["eval"]
    backbone = backbone or cfg["backbone"]
    max_epochs = max_epochs or train_cfg["max_epochs"]
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.results_dir.mkdir(parents=True, exist_ok=True)

    resume_state = None
    _recover_dir(paths.last)
    _recover_dir(paths.best)
    if resume and (paths.last / "trainer_state.json").exists():
        resume_state = json.loads((paths.last / "trainer_state.json").read_text())
        log(f"resuming {name} after epoch {resume_state['epoch']}")
    model, tokenizer = build_model(backbone, cfg["lora"], train_cfg["dtype"], train_cfg["gradient_checkpointing"],
                                   adapter=paths.last / "adapter" if resume_state else None)
    tocs = build_domain_tocs(toc)
    scheme = build_scheme(model_cfg["target_scheme"], tocs, seed)
    builder = PromptBuilder(tokenizer, model_cfg["prompt_style"], tocs, scheme)
    examples = build_examples(builder, train_queries,
                              documents if train_cfg["include_passages"] else None, train_cfg["passage_words"])
    leaked = set(e.uid for e in examples) & set(() if dev_queries is None else dev_queries["query_uid"])
    if leaked:
        raise RuntimeError(f"dev queries in the training set: {sorted(leaked)[:5]}")
    n_batches = len(pack_batches(examples, train_cfg["suffixes_per_batch"], seed))
    steps_per_epoch = min(n_batches, max_steps_per_epoch or n_batches)
    total_steps = steps_per_epoch * max_epochs
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda(total_steps, int(math.ceil(train_cfg["warmup_ratio"] * total_steps))))
    prefix_tokens = {d: len(builder.prefix_ids(d)) for d in tocs}
    info = {"model": name, "backbone": backbone, "seed": seed, "n_examples": len(examples),
            "n_question_examples": sum(e.kind == "question" for e in examples),
            "n_passage_examples": sum(e.kind == "passage" for e in examples),
            "steps_per_epoch": steps_per_epoch, "max_epochs": max_epochs, "prefix_tokens_by_domain": prefix_tokens,
            "trainable_parameters": int(sum(p.numel() for p in trainable)),
            "total_parameters": int(sum(p.numel() for p in model.parameters())),
            "max_identifier_tokens": max(len(e.target_ids) for e in examples),
            "passages_before_own_heading": passages_before_heading(documents, train_cfg["passage_words"])
            if train_cfg["include_passages"] else {}}
    log(json.dumps(info))

    history, best, start_epoch, bad_epochs = [], None, 1, 0
    if resume_state:
        optimizer.load_state_dict(torch.load(paths.last / "optimizer.pt", weights_only=False))
        scheduler.load_state_dict(torch.load(paths.last / "scheduler.pt", weights_only=False))
        _set_rng_state(torch.load(paths.last / "rng.pt", weights_only=False))
        history, best = resume_state["history"], resume_state["best"]
        start_epoch, bad_epochs = resume_state["epoch"] + 1, resume_state["bad_epochs"]

    step_log = paths.results_dir / "train_log.csv"
    new_log = not (resume_state and step_log.exists())
    if not new_log:
        trim_step_log(step_log, resume_state["epoch"])
    with open(step_log, "w" if new_log else "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_log:
            writer.writerow(["epoch", "step", "global_step", "loss", "lr", "tokens", "targets", "seconds"])
        for epoch in range(start_epoch, max_epochs + 1):
            if bad_epochs >= train_cfg["patience"] or (stop_after is not None and epoch > stop_after):
                break
            model.train()
            model.config.use_cache = False
            batches = pack_batches(examples, train_cfg["suffixes_per_batch"], seed * 1000 + epoch)[:steps_per_epoch]
            epoch_start, losses, tokens = time.perf_counter(), [], 0
            torch.cuda.reset_peak_memory_stats()
            for step, batch in enumerate(batches, start=1):
                t0 = time.perf_counter()
                packed = pack(builder.prefix_ids(batch[0].domain), batch)
                loss = packed_loss(model, packed)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, train_cfg["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                losses.append(loss.item())
                tokens += len(packed)
                global_step = (epoch - 1) * steps_per_epoch + step
                writer.writerow([epoch, step, global_step, f"{losses[-1]:.5f}", f"{scheduler.get_last_lr()[0]:.3e}",
                                 len(packed), packed.n_targets, f"{time.perf_counter() - t0:.3f}"])
                if step % 25 == 0 or step == len(batches):
                    fh.flush()
                    log(f"{name} epoch {epoch} step {step}/{len(batches)} loss {np.mean(losses[-25:]):.4f} "
                        f"tok/s {tokens / (time.perf_counter() - epoch_start):.0f}")
                    if mlflow_run is not None:
                        import mlflow
                        mlflow.log_metric("train_loss", float(np.mean(losses[-25:])), step=global_step)
            train_seconds = time.perf_counter() - epoch_start
            peak_mb = torch.cuda.max_memory_allocated() / 2**20

            record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_seconds": train_seconds,
                      "train_tokens": tokens, "tokens_per_second": tokens / train_seconds, "cuda_peak_mb": peak_mb}
            predictions = None
            if dev_queries is not None:
                eval_start = time.perf_counter()
                predictions, per_query, summary = dev_evaluate(model, tokenizer, model_cfg, eval_cfg, documents, toc,
                                                               dev_queries, backbone, seed)
                record.update({"dev_macro_recall@1": summary["macro"]["recall@1"],
                               "dev_macro_mrr@10": summary["macro"]["mrr@10"],
                               "dev_macro_ndcg@3": summary["macro"]["ndcg@3"],
                               "dev_micro_recall@1": summary["micro"]["recall@1"],
                               "dev_invalid_rate@1": summary["macro"]["invalid_rate@1"],
                               "eval_seconds": time.perf_counter() - eval_start})
            history.append(record)
            log(json.dumps(record))
            if mlflow_run is not None:
                import mlflow
                mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in record.items() if k != "epoch"}, step=epoch)
            if predictions is None:                   # fixed length: the latest epoch is the one kept
                improved = True
            else:
                key = (record["dev_macro_recall@1"], record["dev_macro_mrr@10"])
                improved = best is None or key > (best["dev_macro_recall@1"], best["dev_macro_mrr@10"])
            if improved:
                best, bad_epochs = record, 0
                tmp = _fresh_tmp(paths.best)
                model.save_pretrained(str(tmp))
                _replace_dir(tmp, paths.best)
                if predictions is not None:
                    save_predictions(predictions, per_query, paths.results_dir / "dev_predictions_best_epoch.parquet")
                    (paths.results_dir / "dev_summary_best_epoch.json").write_text(
                        json.dumps(summary, indent=2, default=str))
            else:
                bad_epochs += 1
            # adapter, optimizer, scheduler, RNG and trainer state are written together and swapped in at once
            tmp = _fresh_tmp(paths.last)
            model.save_pretrained(str(tmp / "adapter"))
            torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
            torch.save(scheduler.state_dict(), tmp / "scheduler.pt")
            torch.save(_rng_state(), tmp / "rng.pt")
            (tmp / "trainer_state.json").write_text(json.dumps(
                {"epoch": epoch, "best": best, "bad_epochs": bad_epochs, "history": history}, indent=2))
            _replace_dir(tmp, paths.last)
            pd.DataFrame(history).to_csv(paths.results_dir / "epochs.csv", index=False)

    result = {**info, "best_epoch": best["epoch"], "best": best, "epochs_run": len(history),
              "stopped_early": len(history) < max_epochs, "history": history,
              "best_adapter": str(paths.best)}
    (paths.results_dir / "training_summary.json").write_text(json.dumps(result, indent=2))
    return result
