# Experiment Protocol (Roadmap tasks 1.3, 1.4, 1.8, 1.10)

Status: **pre-registered draft v0.1, written 2026-12-01, before any experiments.**
Later changes must be added to the change log (§9) with a date and reason. Changes must not be
made after looking at test-set results.

---

## 1. Research questions

| ID | Question |
|---|---|
| **RQ1** | Does exposing document **hierarchy** (ToC structure) to a generative retriever improve section retrieval over flat titles and arbitrary identifiers? |
| **RQ2** | Does a **learned hybrid** (learning-to-rank over BM25, dense and STAIR candidates) outperform each of its components and unsupervised fusion (RRF)? |
| **RQ3** | Can a **confidence classifier** let the retriever **abstain** reliably on unanswerable queries or likely-wrong retrievals, with a better risk–coverage trade-off than simple score thresholds? |
| RQ4 (stretch) | How do generative and index-based retrievers degrade or recover under **corpus updates** (add / modify / rename / delete sections)? |

## 2. Hypotheses (directional, fixed before experiments)

| ID | Hypothesis | Comparison | Primary metric |
|---|---|---|---|
| **H1** | Full STAIR (M8) > STAIR-flat (M7) | M8 vs M7 | Recall@1 |
| **H2** | Full STAIR (M8) > DSI (M6) | M8 vs M6 | Recall@1 |
| **H3a** | Adaptive STAIR (M10) > best single component among M2, M4, M8 (chosen **on validation**) | M10 vs best-of | Recall@1 |
| **H3b** | Adaptive STAIR (M10) > RRF (M9) | M10 vs M9 | Recall@1 |
| **H4** | Learned abstention (M11) has lower AURC than a max-score threshold and than always-retrieve | M11 vs threshold | AURC |
| H5 (secondary) | Trie-constrained decoding gives invalid-ID rate < 1 % with no loss in R@1 compared to unconstrained decoding (same checkpoint) | M8±trie | invalid-ID rate, R@1 |
| H6 (exploratory) | The STAIR–DSI gap is larger at low data (10 %, 25 % subsets) | M8 vs M6 by subset | Recall@1 |

H1–H4 make up the **confirmatory family** and get Holm correction (α = 0.05, family size 5).
H5–H6 are reported as exploratory, with effect sizes and CIs only.

**Null results are reported.** If a hypothesis is not supported, we say so.

## 3. Metrics

**Primary:** Recall@1 (= Hit@1). SearchTome has exactly **one gold section per query**
(`gold_doc_title`, to be verified in task 2.2), so Recall@k = Hit@k.

**Secondary (ranking):** Recall@3, Recall@5, MRR@10, nDCG@3 (paper-comparable), nDCG@10.

**Reliability and validity:** invalid-ID rate (outputs that are not valid section identifiers),
candidate recall@k for hybrid pools.

**Efficiency:** median and p95 query latency (warm, batch size 1, same hardware), indexing or training time,
peak GPU/CPU memory, index size.

**Abstention (Phase 7):** AURC (primary), AUROC, AUPRC, F1 at the chosen threshold, Brier score,
ECE (15 equal-mass bins), risk–coverage curves, selective accuracy at 80 % / 90 % coverage.

**Conventions**
- Missing or invalid predictions count as **misses** at every rank. Rankings are deduplicated by section ID
  (first occurrence kept) and padded with nothing, so a ranking shorter than k just has no further hits.
- Ties in scores are broken by canonical section ID (deterministic).
- All retrievers return rankings of **canonical section IDs** at depth 10, over the **same per-domain corpus scope**.

## 4. Data splits and leakage rules

- **Official test split (6,005 queries) is held out.** It is not used for tuning, threshold selection,
  feature engineering or error-analysis-driven changes. It is evaluated once, in Phase 9, after freezing.
- **Train (4,405)** is used for fine-tuning. **Dev (1,056)** is used for early stopping, hyper-parameter, RRF and threshold selection.
- Ranker (M10) training uses **out-of-fold** base-retriever scores on train (k = 5, grouped by gold section)
  so that fine-tuned retrievers are never scored on their own training queries.
- Near-duplicate queries across splits are audited in task 2.9 before any modelling.
- Custom datasets (Unanswerable, Dynamic) must not overlap with the official test queries.

## 5. Statistical analysis plan

- **CIs:** paired bootstrap over queries, 10,000 resamples, 95 % percentile CIs on metric *differences*.
  Where queries share a gold section, we also run a cluster bootstrap by section as a robustness check.
- **Tests:** McNemar's exact test on paired top-1 correctness. Paired randomization test (10,000 permutations)
  on MRR/nDCG. Holm correction across the confirmatory family.
- **Seeds:** key fine-tuned models (M6, M7, M8) are trained with 3 seeds if compute allows, and we report mean ± sd.
  If only one seed fits the budget, this is stated as a threat to validity.
- Per-domain results are reported. The main headline is the **macro-average across the 6 domains**
  (matching the paper), with micro-average as secondary.

## 6. Compute budget (task 1.8)

Measured by `scripts/check_env.py`, recorded in `results/env_report.json`.

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop, **8 GB** VRAM |
| Driver / CUDA | driver 616.56 (CUDA 13.4 UMD), PyTorch wheels built for CUDA 12.4 |
| OS / Python | Windows 11, Python 3.11 |

**Implications and planned deviations from the paper**
- Mistral-7B with a 14k-token context does not fit. We will use **Qwen2.5-1.5B-Instruct + QLoRA (4-bit NF4)**,
  with gradient checkpointing and batch size 1 plus gradient accumulation. **Qwen2.5-0.5B** is the debugging model.
- The paper trains for up to 200 epochs. Our target is **≤ 10 epochs per adapter with early stopping (patience 2) on dev R@1**,
  and the same token budget for M6, M7 and M8.
- Budget estimate: about 2–4 GPU-hours per adapter per seed, so the 3 adapters × 3 seeds core run is about 20–35 GPU-hours.
  This will be re-estimated after the Phase 4.5 overfit test.
- Dense baselines use `all-MiniLM-L6-v2` (not NV-Embed-v2), another documented deviation.

## 7. Known dataset deviations (pre-EDA, from the HF card at the pinned revision)

- The public release has **6 books (one per domain), 413 corpus documents and 11,466 queries**, vs 18 books in the paper.
- Corpus records are `{title, content}` with **no explicit hierarchy fields**. Hierarchy has to be
  reconstructed (task 2.6) from title numbering or source textbooks, **without fabricating structure**.
  **Contingency:** if reliable hierarchy cannot be reconstructed for a domain, RQ1/H1 is evaluated only on the
  domains where it can be, and the restriction is reported.
- Document granularity (chapter vs leaf section) must be checked in 2.2. For example, education has only 8 documents.
- First look after download (2.1): titles carry section numbering (e.g. natural_sciences `1.1 Soil texture`), so
  parent paths may be recoverable from the numbers. Education titles are chapter-level only (`1. …` to `8. …`, depth 1),
  which means **no within-book hierarchy for that domain** unless we go back to the source textbook.

## 8. Reproducibility rules (task 1.10)

- Global seed **42** (`configs/base.yaml`), set for Python, NumPy and PyTorch (+CUDA), with deterministic cuDNN where it is cheap.
- Every run logs to **MLflow** (local `./mlruns`): config snapshot, git commit, dataset revision, seed, metrics and artifacts.
- The dataset is pinned to an exact HF commit SHA (`configs/data.yaml`), and file hashes are kept in `data/raw/MANIFEST.json`.
- Dependencies are pinned in `requirements.txt`.

## 9. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-01 | v0.1 created | Initial protocol |
