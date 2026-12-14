# Retrieval models and evaluation harness (Roadmap Phases 3–4)

Written 2026-12-14, before any test-set evaluation. Every number referenced here is a **`dev_selection`** result
(482 queries) or a measurement of cost. None comes from the test split.

## 1. Evaluation harness (3.1–3.4)

| Piece | Code | Notes |
|---|---|---|
| Retriever interface | `retrievers/base.py` | `fit(documents)` once, then `retrieve(query, domain, k) -> Ranking(section_ids, scores)`. Query scope = the query's own domain (book). Ties are broken by canonical section ID. |
| Metrics | `eval/metrics.py` | hit@k, recall@k, MRR@10, nDCG@3/10. Rankings are deduplicated, with the first occurrence kept. Invalid IDs keep their rank and never hit. Missing predictions are misses. Multiple gold sections are supported (recall = share found; nDCG ideal = `min(|gold|, k)`). |
| Validity | `eval/metrics.py` | `invalid_rate@1` = share of queries whose top output is not a section of the domain. `invalid_frac` = share of all returned positions that are invalid. |
| Aggregation | `eval/metrics.py::summarize` | Micro, **macro (mean of domain means, the headline)**, and per domain, always with query counts. |
| Runner | `eval/runner.py` | Wall-clock latency around each `retrieve` call: warm (2 untimed queries per domain), batch size 1, CUDA synchronised. Records RSS, CUDA peak memory, index size and build time. |
| Tests | `tests/test_metrics.py`, `tests/test_retrievers.py` | Hand-calculated rankings, multiple relevant sections, invalid and missing predictions, dedup, depth cut, macro vs micro, plus a random baseline at its expected recall. |

## 2. Baselines (3.5–3.11)

All tuning used `dev_selection` only. The grids in `configs/baselines.yaml` were fixed before the first run. The
selection rule was best macro Recall@1, with ties broken by macro MRR@10. The chosen configurations are in
`results/phase3/selected_params.json`, and every grid point is in `results/phase3/tuning/`.

| Model | Design |
|---|---|
| Random (sanity) | Seeded permutation of the domain's sections. |
| **M1 BM25-Chunk** | Okapi BM25 (`rank_bm25`) per domain over word windows (stride = size/2). Lowercase alphanumeric tokens, sklearn English stop words removed, no stemming. A section scores as its best chunk (exact: every chunk is scored). Optional title prefix on each chunk. |
| **M2 BM25-Section** | Same BM25 over whole sections (title + text optional). |
| **M3 Dense-Chunk** | `all-MiniLM-L6-v2`, L2-normalised vectors, exact FAISS `IndexFlatIP` per domain. Windows are cut in the encoder's own word pieces to at most 254 tokens, title included, so **no window is ever truncated** (checked: `windows_over_max_length = 0`). A section scores as its best window. |
| **M4 Dense-Section** | Same encoder. One vector per section = the re-normalised **mean of all its window vectors**, so long sections are covered fully instead of being truncated to their first 254 tokens. |
| **M5 Zero-shot LLM** | Qwen2.5-1.5B-Instruct with the hierarchical ToC prompt (§3). Unconstrained beam search (10 beams), as in the paper's zero-shot baseline. Outputs map to sections by exact title, or else by a leaf section number (`OutputParser`). Anything else is an `INVALID::` placeholder, so the invalid rate is measured. Not tuned. |

Selected settings at the **edge of their grid** (BM25-Chunk 100 words, BM25-Section k1 = 2.0, Dense-Chunk 64-token
windows) are recorded as a limitation. The grids were not widened after seeing dev results.

## 3. Generative retrievers (Phase 4)

### 3.1 What differs between M6, M7 and M8 (RQ1)

| Model | Prompt (`llm/prompts.py`) | Generated identifier (`llm/targets.py`) |
|---|---|---|
| M6 DSI | book title only (`no_toc`) | arbitrary 3-digit code per section (seeded, unique per domain) |
| M7 STAIR-flat | book title + flat list of identifiers, no numbers, no ancestors (`toc_flat`) | section heading **without its number** (e.g. `Ledger`), made unique if needed |
| M8 Full STAIR | book title + indented ToC, leaves marked `leaf`, untitled ancestors shown by number only (`toc_hierarchical`) | numbered ToC title (e.g. `1.3.4 Ledger`) |

The backbone, LoRA configuration, optimiser, training examples, batch composition, number of optimizer steps, epoch
cap, early-stopping rule and decoding are identical across the three models (`configs/generative.yaml`).

### 3.2 Training (4.2–4.4, 4.7, 4.9, 4.14)

- **Examples** (`training/sft.py`): 4,350 `train_eligible` questions and 2,904 corpus passages (128-word,
  non-overlapping windows of each section, giving passage → identifier ingestion as in DSI and the paper's corpus
  ingestion). Total 7,254 per epoch. Dev and test questions are never used. The trainer refuses any overlap with the
  dev query IDs.
- **Label masking:** loss only on the identifier tokens and the end-of-turn token.
- **Shared-prefix packing:** one optimizer step = 16 examples of one domain packed after their shared prompt prefix
  with a block attention mask (prefix causal; each example sees only the prefix and itself; positions restart after
  the prefix). This is mathematically the same as 16 separate sequences (`test_packed_loss_equals_separate_examples`
  checks this to 1e-4 in fp32) and computes the 0.2–1.9k-token ToC once per step instead of 16 times. Tokens per
  epoch: M6 0.69M, M7 0.99M, M8 1.30M (unpacked M8 would be about 9.4M).
- **Optimisation:** LoRA r = 16, α = 32, dropout 0.05 on q/k/v/o/gate/up/down projections; bf16 backbone; gradient
  checkpointing; AdamW lr 2e-4, 3 % warm-up then linear decay; clip 1.0; ≤ 10 epochs; early stopping with patience 2
  on dev macro Recall@1 (ties: MRR@10), evaluated after every epoch with the final decoding setup.
- **Checkpoints:** `experiments/phase4/<model>/seed42/best_adapter` and `last/` (adapter, optimizer, scheduler and RNG
  state; `--resume` continues). Curves: `results/phase4/<model>/seed42/train_log.csv` and `epochs.csv`.

### 3.3 Decoding (4.11–4.13)

- **Trie** (`llm/trie.py`): token sequences of every identifier in the domain, each ending with `<|im_end|>`, tokenised
  exactly as in training. `prefix_allowed_tokens_fn` returns the children of the current node. The end-of-turn token
  is allowed only where a complete identifier ends, so shared prefixes such as `1.1`/`1.10` and `Soil`/`Soil water`
  are handled. Off-trie or finished prefixes get only the end-of-turn token. Empty or malformed candidate sets raise
  an error. Beam width is capped at the domain's number of sections, and beams with non-finite scores are dropped.
- **Beam search:** 10 beams, `early_stopping="never"`, no repetition penalty (the backbone's default of 1.1 is
  disabled), so the scores are length-normalised log-probabilities. **`early_stopping=True` was a bug found in the
  overfit test (4.5):** under the trie, short low-probability identifiers finish first and end the search before a
  longer near-certain identifier completes. M7 dropped from 1.00 to 0.94 train Recall@1 because of it.
- **Prefix KV cache:** the domain's prompt prefix is encoded once at `fit` and reused for every query. Outputs match
  uncached decoding (fp32 test); in bf16, near-tied beams of an untrained model can swap. Per-query latency therefore
  covers the question and decoding, not re-reading the ToC.
- **Validity vs relevance:** constrained outputs are always valid sections. Whether they are the right section is
  measured by Recall@k. Every checkpoint is also evaluated **without** the trie (`--unconstrained`) to measure the
  invalid-ID rate on its own (input to H5, Phase 5.2).

### 3.4 Overfit test (4.5)

`scripts/overfit_test.py` trains a fresh adapter on 48 natural-sciences questions covering all 34 sections and decodes
them (`results/phase4/overfit_test_*.json`).

| Backbone | Model | Loss first → last | Train R@1 constrained / unconstrained |
|---|---|---|---|
| 0.5B | M6 | 4.36 → 7e-5 | 1.00 / 1.00 |
| 0.5B | M7 | 1.06 → 6e-5 | 1.00 / 1.00 |
| 0.5B | M8 | 1.73 → 8e-5 | 1.00 / 1.00 |
| 1.5B | M8 (medicine, 64 sections, 1,857-token prefix) | 0.97 → 0.007 | 0.98 / 0.98 |

**Budget re-estimate (protocol §6):** 1.5B trains at about 1,180 tokens/s with a 4.0 GB CUDA peak, so one M8 epoch
takes about 18 min. Constrained dev evaluation takes about 1.6 s per medicine query, about 10 min per epoch. Worst case
(10 epochs each) is about 4.7 h for M8, 3.8 h for M7 and 3 h for M6, with one seed. This is inside the protocol's
2–4 GPU-h per adapter estimate except for M8 in the worst case.

## 4. Deviations from the protocol and the paper (recorded in protocol §9)

| Item | Planned | Done | Why |
|---|---|---|---|
| Fine-tuning precision | QLoRA 4-bit NF4 | LoRA on a bf16 backbone | With packing the 1.5B model peaks at 4.0 GB, so quantisation (slower, adds error) is unnecessary. |
| "Same token budget" for M6–M8 | same token budget | same examples, batches and optimizer steps | M8's prompt is longer by design (it contains the ToC). Equal tokens would give M6 many more examples. |
| Seeds | 3 if compute allows | 1 (seed 42) for now | Compute. Further seeds are Phase 5.8. |
| Paper STAIR targets | leaf title, Mistral-7B, 14k context, 200 epochs | numbered leaf title, Qwen2.5-1.5B, ≤ 2k-token ToC, ≤ 10 epochs | 8 GB GPU (protocol §6) |
