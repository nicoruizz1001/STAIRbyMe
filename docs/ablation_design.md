# Phase 5: ablations and data efficiency (design)

Written 2026-12-15, **before any Phase 5 run and before M6 or M7 was trained**. Already seen at that point: the Phase 3
baselines and the dev scores of M8 epochs 1–2 (macro R@1 0.529 and 0.639). Everything here uses `dev_selection` only; the
test split is not touched. The confirmatory tests of H1 and H2 remain the Phase 9 tests on `test_primary`.

Config: `configs/ablations.yaml`. Code: `training/ablation.py`, `eval/compare.py`, `scripts/run_ablation.py`,
`scripts/analyze_ablations.py`. Results: `results/phase5/summary.md`.

## 1. Variants (5.1–5.5)

Each variant is a Phase 4 run with one factor changed. The Phase 4 trainer runs unmodified.

| Variant | ToC in prompt | Identifier | Passages | Steps/epoch | Tokens/epoch |
|---|---|---|---|---|---|
| M6 DSI | none | random code | yes | 456 | 0.65M |
| M7 STAIR-flat | headings, one per line | heading | yes | 456 | 0.96M |
| **M8 full STAIR** | indented tree, numbered titles | numbered title | yes | 456 | 1.27M |
| `title_no_toc` | none | numbered title | yes | 456 | 0.69M |
| `flat_numbered` | numbered titles, one per line | numbered title | yes | 456 | 1.12M |
| `m8_no_passages` | as M8 | numbered title | **no** | 274 | 0.50M |
| `m8_shuffled` | as M8, headings shuffled over the leaf slots | shuffled numbered title | yes | 456 | 1.27M |

`m8_shuffled` keeps every book's tree, numbers, ancestors and headings, and randomly reassigns which heading sits at
which number. Outside education (no chapters), 3–23 % of sections stay in their own chapter by chance. The gold section
of a question does not change.

## 2. Planned comparisons and predictions

Metric: macro Recall@1, A minus B.

| ID | Task | A − B | Isolates | Prediction |
|---|---|---|---|---|
| C1 | 5.1 | M8 − M7 | tree and numbers together (H1 on dev) | > 0 |
| C2 | 5.1 | M8 − M6 | full STAIR vs DSI (H2 on dev) | > 0 |
| C3 | 5.3 | M8 − `title_no_toc` | ToC conditioning | > 0 |
| C4 | 5.3 | M8 − `flat_numbered` | explicit tree layout, beyond the numbers | about 0: the numbers already encode the tree |
| C5 | 5.3 | `title_no_toc` − M6 | meaningful vs arbitrary identifiers | > 0 |
| C6 | 5.4 | M8 − `m8_no_passages` | corpus ingestion | > 0 |
| C7 | 5.5 | M8 − `m8_shuffled` | correct vs meaningless hierarchy | > 0 if hierarchy carries information |
| C8 | 5.2 | trie − no trie, same checkpoint (M6, M7, M8) | constrained decoding (H5) | invalid rate < 1 %, no R@1 loss |

- **Intervals:** paired bootstrap within domains, 10,000 resamples, 95 % percentile, over queries and over gold sections.
  McNemar's exact test on top-1 correctness.
- **No multiplicity correction.** These comparisons are exploratory. Every planned comparison is reported, whatever
  its sign.
- **Education** has no hierarchy below the book root, so every comparison is also given without it.
- **C7 number-free check:** it is also given on natural and social sciences alone (see §4).

## 3. Data efficiency (5.7) and seeds (5.8)

- **Subsets:** 10 %, 25 %, 50 % and 100 % of `train_eligible`, for M6 and M8.
  - They are nested, with the same questions for both models and the same share of every domain.
  - Each subset covers as many sections as it can first. Of the 382 sections that have training questions, the 435
    questions at 10 % cover 348, and 25 % and above cover all 382.
- **All 2,904 passages are kept at every fraction.** The corpus is available when a section index is built; labelled
  questions are the scarce resource. "10 %" therefore means 10 % of the questions, not of the training examples.
- **H6** is tested as gap(10 %) − gap(100 %), where gap = M8 − M6.
- **Seeds:** M6, M7 and M8 are repeated with seeds 43 and 44. The seed also redraws M6's random codes. The ablations
  and subsets have seed 42 only unless compute allows more.

## 4. Known confounders (5.6)

| Confounder | Affects | Handling |
|---|---|---|
| Fewer optimizer steps per epoch without passages or with fewer questions (212–320 vs 456) | C6, learning curves | Same epoch cap and early stopping. Steps and tokens are reported per run. |
| Prompt length differs between styles | C1–C5 | Same examples and optimizer steps; tokens are reported. |
| M7 and M8 differ in both the prompt and the identifier | C1 | C4 changes the prompt layout only. |
| In education and medicine every section's text contains its real number, as do about half of law's and a third of finance's. This contradicts the shuffled numbers | C7 | Separate row for natural and social sciences, whose passages never contain the number. |
| The best epoch is chosen on the same dev queries that are compared | all | Same rule for every model, so scores are slightly optimistic for all of them. No claim rests on dev alone. |
| Runs may be split between the laptop (RTX 4060) and Colab (A100 or L4). Results can differ slightly between GPUs even with the same seed | comparisons across machines | Same pinned packages and a checked dataset fingerprint. `machine.jsonl` records the GPU of every Colab run. Query latency is measured on the laptop only. |
| One seed per ablation | C3–C7, learning curves | Seed spread of M6–M8 is reported as a yardstick for how large a difference must be to matter. |

## 5. Running it

```bash
bash scripts/run_phase5.sh                    # waits for Phase 4, then runs the queue; resumable
python scripts/run_ablation.py --list         # queue with done/missing status
python scripts/analyze_ablations.py           # rebuild tables and figures from the finished runs
```

Queue order: the four ablations, the six low-data runs (10 % first), then the extra seeds.
