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
- **Train** (`train_eligible`, 4,350 of 4,405) is used for fine-tuning. **Dev** (`dev_selection`, 482 of 1,056) is
  used for SearchTome early stopping, hyper-parameter, RRF and threshold selection. See the evaluation policy below.
- Ranker (M10) training uses **out-of-fold** base-retriever scores on train (k = 5, grouped by gold section)
  so that fine-tuned retrievers are never scored on their own training queries.
- Near-duplicate queries across splits are audited in task 2.9 before any modelling.
  **Result (2026-12-13, `results/data_audit/leakage_summary.json`):** a pair is a duplicate when TF-IDF cosine
  (word 1–2 grams, single-character tokens kept) is ≥ 0.85, or when the queries match after lowercasing and
  removing punctuation. The threshold was set by reading sampled pairs before any modelling: from 0.85 up, pairs
  are paraphrases with the same answer. Below about 0.83 they are different questions from the same template.
  71 test queries (1.2 %) have a duplicate in train/dev, and 69 train/dev queries have a duplicate in test.
  **Decisions:**
  1. The official splits are not changed and are not regrouped.
  2. The 69 train/dev queries that duplicate a test query are excluded from all development use (fine-tuning,
     tuning, selection, ranker and classifier training) through `use_for_development`. This is the default of
     `load_queries` (config `exclude_test_near_dups_from_training`).
  3. ~~The primary test metric uses the full official test split; a secondary "clean test" on the 5,934
     `test_clean` queries.~~ **Superseded 2026-12-13** by the evaluation policy below. `test_clean` is kept as a
     wording-only audit flag. It is *not* the primary test subset: it still contains the answer twins.
  4. The 15 dev queries that duplicate train queries stay in dev and are flagged (`dev_overlaps_train`).
     They mirror the train–test overlap left in the official test split.
- **Paraphrase twins (found in 2.12, recorded 2026-12-13):** queries come in question/paraphrase pairs that share one
  synthetic answer and one gold section, and the pairs straddle splits. 3,924 test queries (65 %) and 550 dev
  queries (52 %) have a twin on the training side. Query-text similarity (above) found only 71 of these.
  Twin-free subsets: `test_twin_free` (2,031) and `dev_twin_free` (494 before the development-eligibility filter,
  482 after). **Evaluation policy: decided 2026-12-13, before any Phase 3 tuning (see below and §9).**

- **Label audit (2.12):** first pass on 120 development queries: 87.5 % correct (95 % CI 80–92 %), 12.5 % ambiguous,
  0 wrong. Reported as an approximate ceiling note next to Recall@1. Never used for tuning.
- Each section ID in `queries.parquet` (`gold_section_id`) is canonical (`<domain>/<number>`). Every retriever
  must output these IDs.
- Custom datasets (Unanswerable, Dynamic) must not overlap with the official test queries.

### 4.1 SearchTome evaluation policy (decided 2026-12-13)

The policy is enforced by four named query selections. Load them with
`adaptive_stair.data.processed.load_selection(processed_dir, name)`. The test selections raise unless
`allow_test=True`. Predicates, counts per domain and a SHA-256 fingerprint of each sorted `query_uid` set are
recorded in `data/processed/MANIFEST.json` → `evaluation_selections`, at dataset revision
`48d3b3545950b3857dc3657fb22e4b79b8ed8df5`.

| Selection | Predicate | Rows | Use |
|---|---|---|---|
| `train_eligible` | `split == 'train' and use_for_development` | 4,350 | All SearchTome training: fine-tuning (M6–M8), out-of-fold ranker features and ranker training (M10) |
| `dev_selection` | `split == 'dev' and dev_twin_free and use_for_development` | 482 | Early stopping, hyper-parameters, RRF tuning, thresholds, and choosing the H3a single-component comparator |
| `test_primary` | `split == 'test' and test_twin_free` | 2,031 | **Primary** SearchTome comparisons for H1, H2, H3a, H3b |
| `test_official` | `split == 'test'` | 6,005 | **Secondary**, paper-comparable report |

Flag definitions:
- `use_for_development` = train/dev and not `near_dup_of_test`.
- `dev_twin_free` = dev and not `twin_in_train` and not `dev_overlaps_train`.
- `test_twin_free` = test and not `twin_in_train`, not `twin_in_dev` and not `overlaps_train_dev`.

`test_primary` removes the union of both overlap detectors from the official test split:
- 3,924 test queries have an answer twin in train or dev.
- 71 have a wording near-duplicate there.
- 21 have both.
- The union is 3,974, which leaves 2,031.

Twelve dev rows are `dev_twin_free` but fail `use_for_development` because they duplicate a test query. They are
excluded from `dev_selection`.

**Rules**
1. Both test selections are evaluated **once**, in Phase 9, after every model, setting, threshold and the H3a
   comparator are frozen on `dev_selection`. `test_official` is never used to pick between models.
2. Within a comparison, every model is scored on **the same eligible query IDs** and retrieves from **the same
   retrieval corpus** (the full per-domain section set, §3). A model that fails on a query scores a miss. The query is
   never dropped.
3. The H1 hierarchy eligibility rules (§7: H1 only on domains with recoverable hierarchy; education reported
   separately) and the macro-over-domains headline (§5) apply unchanged, inside `test_primary`.
4. Every aggregate score is reported with its **per-domain query counts**. The domain mix of `test_primary` differs
   from the official split:

   | Domain | Share of `test_primary` | Share of `test_official` |
   |---|---|---|
   | finance | 17.3 % | 20.2 % |
   | social sciences | 18.9 % | 16.0 % |
   | education | 8.3 % | 7.3 % |

   Its smaller size widens CIs. Both are recorded as limitations (§5).
5. Training uses all of `train_eligible`. Training rows are never dropped because a twin exists in dev or test.
6. "Overlap" means the rules of §4 above: TF-IDF word 1–2 gram cosine ≥ 0.85 or an identical match key, or an
   identical normalized answer within the domain (answer group). The primary subset has **no detected overlap
   under these rules**. That is not a guarantee of independence:
   - Answer groups can join unrelated questions with a short generic answer. Two finance groups ("Cash",
     "Interest Expense") span more than one gold section.
   - Paraphrases whose answers differ are missed.

   The conservative flags are kept as they are for this decision.

**H4 (comparison, primary metric and Holm plan unchanged).** H4 stays a confirmatory test on the separate held-out
answerability benchmark (Phase 7). It keeps the §2 comparison and AURC, and stays in the Holm family. When that
benchmark is built:
- Its train, validation and test partitions must keep related query families together (paraphrases, variants
  generated from one seed question or one section).
- It must be checked for overlap, with the detectors above, against upstream training data (`train_eligible`,
  `dev_selection`) and the official SearchTome test split.

## 5. Statistical analysis plan

- **CIs:** paired bootstrap over queries, 10,000 resamples, 95 % percentile CIs on metric *differences*.
  Where queries share a gold section, we also run a cluster bootstrap by section as a robustness check.
- **Tests:** McNemar's exact test on paired top-1 correctness. Paired randomization test (10,000 permutations)
  on MRR/nDCG. Holm correction across the confirmatory family.
- **Seeds:** key fine-tuned models (M6, M7, M8) are trained with 3 seeds if compute allows, and we report mean ± sd.
  If only one seed fits the budget, this is stated as a threat to validity.
- Per-domain results are reported. The main headline is the **macro-average across the 6 domains**
  (matching the paper), with micro-average as secondary.
- Confirmatory tests for H1–H3b run on `test_primary` (§4.1). The same analyses on `test_official` are secondary
  and never replace a primary result. Every aggregate (macro and micro) is shown next to its per-domain query counts.
- **Limitations of the primary SearchTome test (recorded 2026-12-13):**
  - It has 2,031 queries instead of 6,005, so CIs are wider and small per-domain cells are noisy (education 169,
    natural sciences 183).
  - Its domain mix differs from the official split, so the primary and full-split scores are not directly
    comparable, and neither is directly comparable with the paper.
  - It keeps only queries whose answer has no training-side twin. These can differ systematically from the full
    split. For example, their synthetic answers are longer (median 37 vs 28 words), while query length is the same
    (median 15 words). "No answer" rows are never grouped, so all 9 test ones are in `test_primary`.
  - "No detected overlap" depends on the two lexical detectors in §4.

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
- **ToC reconstruction (2.6, `results/data_audit/toc_summary.json`):** hierarchy comes from heading numbers only.
  No corpus row is a chapter, so every chapter, and finance's intermediate levels such as `1.3`, is an inferred
  node with an unknown title (68 inferred nodes in total). Section depth is 1 for education, 2 for law, medicine,
  natural sciences and social sciences, and 2–3 for finance. Finance has 10 numbering gaps (e.g. `1.3.2` and `4.6`
  are absent from the release). Natural sciences lists `4.2` before `4.1`. Hierarchy is therefore shallow in most
  domains: the "hierarchy" signal for M8 is mainly chapter membership plus the book title. Education contributes
  no hierarchy beyond the book root and is reported separately for RQ1.
- **Section boundaries:** finance (43 rows) and law (13 rows) were cut at page boundaries, so a row can start
  with the previous section's tail (`boundary_misaligned`). 1,098 queries point to such rows.
  **Policy (2026-12-13):**
  - The published corpus text, section IDs and gold labels are kept. Flagged queries stay in `test_primary` (and in
    every selection) whenever they meet its eligibility rule.
  - A **sensitivity breakdown** is reported within finance and law, split by whether the gold section is flagged. It
    gives query counts and metrics for each group, computed from the same frozen predictions over the same
    candidate corpus as the main result.
  - `test_primary` counts:
    - finance: 138 flagged, 214 unflagged
    - law: 51 flagged, 242 unflagged
  - `test_official` counts:
    - finance: 413 flagged, 801 unflagged
    - law: 161 flagged, 659 unflagged
  - The breakdown describes an **association** only: flagged sections also differ in topic and length. It does not
    estimate the effect of the misalignment.
  - Repairing boundaries would need a separately versioned corpus and a review of the affected gold labels. It is
    not part of this study.
- Finance text contains PDF running headers (`Page | N`, `PRINCIPLES OF FINANCIAL ACCOUNTING`). They are kept in
  `text`. Whether to strip them is an EDA (2.11) item.
- One section (`medicine/11.5`, 40 words) is under 50 words. 31 sections have no train queries, and 23 test
  queries point to them.

## 8. Reproducibility rules (task 1.10)

- Global seed **42** (`configs/base.yaml`), set for Python, NumPy and PyTorch (+CUDA), with deterministic cuDNN where it is cheap.
- Every run logs to **MLflow** (local `./mlruns`): config snapshot, git commit, dataset revision, seed, metrics and artifacts.
- The dataset is pinned to an exact HF commit SHA (`configs/data.yaml`), and file hashes are kept in `data/raw/MANIFEST.json`.
- Dependencies are pinned in `requirements.txt`.

## 9. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-01 | v0.1 created | Initial protocol |
| 2026-12-13 | §4: leakage audit result and decisions (exclude 69 train/dev near-duplicates of test from development; report full and clean test) | Task 2.9, decided before any modelling |
| 2026-12-13 | §7: ToC reconstruction rule: hierarchy from heading numbers only; missing ancestors are inferred nodes with `title=None` | Task 2.6, no invented structure |
| 2026-12-13 | §4/§7: paraphrase-twin finding, boundary misalignment, label-audit result; twin evaluation policy left open | Tasks 2.11–2.12, before any modelling |
| 2026-12-13 | §4.1: SearchTome evaluation policy. The primary test for H1, H2, H3a and H3b changes from the full official split to `test_primary` (2,031, no detected overlap). The full split (6,005) becomes secondary and paper-comparable. Model selection moves to `dev_selection` (482). Training uses `train_eligible` (4,350). Selections are fingerprinted in the processed manifest. §4 decision 3 is superseded. §7 adds the boundary sensitivity breakdown. §4.1 adds overlap requirements for the H4 benchmark. The H4 comparison, metric and Holm plan are unchanged | 65 % of test and 52 % of dev queries have a paraphrase twin on the training side (2.12). Fine-tuned models would mostly be scored on rewordings of training questions, which inflates them against untrained baselines and biases dev selection toward memorisation. Decided before any Phase 3 tuning and before any model was run |
| 2026-12-14 | Phases 3–4 implementation choices, fixed before any test evaluation (details in `docs/retrieval_methods.md`): baseline grids and the dev macro-R@1 selection rule; Dense-Section = mean of untruncated window vectors; M5 unconstrained with title-or-number output mapping; M6/M7/M8 differ only in prompt (`no_toc`/`toc_flat`/`toc_hierarchical`) and identifier (random 3-digit code / heading without number / numbered title); 7,254 training examples per epoch (4,350 questions + 2,904 128-word corpus passages); shared-prefix packing (16 examples per step, exact); **LoRA on a bf16 backbone instead of QLoRA** (4.0 GB peak); matched budget = same examples, batches and optimizer steps (not tokens); beam search with `early_stopping="never"` and no repetition penalty; per-domain prefix KV cache at inference; one seed (42) for now. §6 budget re-estimated after the 4.5 overfit test: ~1,180 train tokens/s, M8 ~18 min per epoch + ~10 min dev evaluation | QLoRA is unnecessary at 4.0 GB and slower; equal tokens would give the no-ToC model far more examples; `early_stopping=True` lost long identifiers under the trie (found in 4.5) |
| 2026-12-14 | Review fixes before any Phase 4 result was used: dev-evaluation prefix caches built in eval mode (dropout made checkpoint selection random); corpus passages made strictly non-overlapping (old last windows repeated 25,545 words, 7.4 %); atomic checkpoints, resume-safe step logs, per-seed evaluation paths, warm-up excluded from output counters, strict (exact-identifier) validity reported next to the number-tolerant rate, selection loading reads only the needed split. The first M8 run was discarded and M8/M7/M6 were restarted from scratch. Supplementary, dev-only residual overlap analysis (detector refit on train_eligible + dev_selection: 1 dev query at 0.85, 9 at 0.80); selections unchanged. 88 passages (finance 55, law 33) precede their own heading; kept and logged, covered by the §7 boundary breakdown | Independent code review of the running M8 job; all three models must share data and selection |
| 2026-12-15 | Phase 5 design fixed in `docs/ablation_design.md`: four ablations of M8 (no ToC, flat numbered ToC, no passages, shuffled hierarchy), nested 10/25/50 % question subsets for M6 and M8 with all passages kept, seeds 43 and 44 for M6–M8, and eight planned dev comparisons with predictions. Exploratory, dev only; H1–H4 and the Holm family are unchanged | Written before any Phase 5 run and before M6 or M7 was trained; only M8 epochs 1–2 had been seen |
| 2026-12-15 | Training moved from the laptop (RTX 4060) to Google Colab. M8 is retrained from scratch there, followed by M7, M6 and the Phase 5 queue, with the same code, data, seed and settings. The unfinished laptop M8 run (stopped while scoring epoch 5; dev macro R@1 0.529, 0.639, 0.705, 0.701 for epochs 1–4) is kept but not used. Query latency is still measured on the laptop | Training time. Starting M8 again keeps all runs on one platform instead of mixing two GPUs inside one run. The choice does not depend on the score: the Colab run is used whatever it gives |
| 2026-12-19 | Phase 6 dev pilot and split audit in [hybrid_design.md](hybrid_design.md). Retain the registered M2/M4/M8 fusion and section-grouped folds. Add exploratory chunk fusion, logistic and XGBoost pilots using frozen M1/M3, and a connected-family split for sensitivity analysis. C8 now includes the separate laptop evaluations and both scopes. | Dev review showed strong chunk baselines and different question coverage under section holdout. The additional comparisons follow that review. No change to the confirmatory hypotheses, selections or test plan. |
| 2026-12-19 | M10 out-of-fold M8 (lean plan): five fold adapters on the **family** split only, each trained for a fixed **5 epochs** (the full M8's best epoch) with the full 10-epoch learning-rate schedule and no per-epoch dev scoring; each scores its held-out questions with constrained beam search (`train_generative.py --fold k`, Colab queue `m8_oof_fold0-4`). M10 = the pilot XGBoost settings on the chunk + M8 pool (`configs/hybrid.yaml`). The registered section-split folds are not trained | Cost: the full plan (both designs, early stopping) needs about 40 h of GPU time. The section split withholds every question of a section, so its M8 scores would not resemble dev, where 98 % of gold sections have training questions; the family split does. Decided before any fold was trained |
