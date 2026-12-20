# STAIR retrieval review
19 December 2026 · SearchTome development set only · 482 questions in six books

**Keep BM25-Chunk as the practical benchmark.** Its 82.58% macro Recall@1 is the highest measured single-model score. Full STAIR has value as a second source of candidates. The development results do not establish a benefit from exposing the hierarchy.

## What I checked

I recomputed Recall@1, 3, 5 and 10, MRR@10 and nDCG@3 and 10 from the ranked section IDs, retaining invalid predictions as misses and keeping the first occurrence of each ID. All 31 prediction files matched the same 482 query IDs, domains and gold labels. The saved ranking metrics agreed with the recomputation. All 19 training histories selected the best recorded epoch by macro Recall@1 then MRR@10, had finite losses and consecutive step numbers. The 16 Phase 5 variant fingerprints matched the reconstructed training selections.

The training and dev selections matched their manifest fingerprints. They share no normalized question keys or answer groups. The corrected passage partitioner produced 2,904 passages with 345,998 words, exactly the original corpus total. The trainer enters evaluation mode before building the prefix cache. The superseded laptop training run is excluded. I did not load test questions, change the selections, retrain models or modify existing results.

All headline percentages below average the six domain scores equally unless a subset or pooling rule is specified. Dev contains 43 education, 85 finance, 67 law, 151 medicine, 43 natural sciences and 93 social sciences questions. Baselines were tuned on dev, and the generative models used dev for early stopping. Intervals are descriptive and exclude uncertainty from training seeds and model selection.

## 1. Model quality and cost

| Model | Macro R@1 | Macro R@3 | MRR@10 | Laptop median, ms |
|---|---:|---:|---:|---:|
| M1 BM25-Chunk | 82.58% | 95.4% | 0.889 | 2.06 |
| M3 Dense-Chunk | 78.78% | 95.1% | 0.869 | 8.43 |
| M2 BM25-Section | 76.86% | 91.1% | 0.848 | 0.19 |
| M6 DSI | 76.03% | 88.7% | 0.829 | 461 |
| M7 STAIR-flat | 74.33% | 88.6% | 0.822 | 1,203 |
| M8 Full STAIR | 72.53% | 87.7% | 0.809 | 1,386 |
| M4 Dense-Section | 59.58% | 85.8% | 0.735 | 6.63 |

M6–M8 quality scores average best-epoch predictions from Colab seeds 42, 43 and 44. Latency comes from the separate seed-42 laptop evaluations. All other rows use the laptop baseline results. The approximate M1 advantage over M8 was **10.05 percentage points**, with a 95% paired section-cluster bootstrap interval of **5.29 to 15.76 points**. For this check I averaged each question's correctness across seeds, resampled gold sections within each domain 10,000 times, and used percentile endpoints. M1 led M8 in every book. The largest difference was in law, 94.0% versus 72.6%.

On the laptop M8 cost roughly 670 times M1's median query latency. The zero in the generative index-size column excludes model weights, adapter and prefix cache. Each saved Phase 4 adapter alone is about 70.5 MiB. Report model storage, adapter storage, cache memory and indexing costs separately.

## 2. How much evidence is there for hierarchy?

| Contrast | Macro R@1 difference in points | 95% paired query interval | Interpretation |
|---|---:|---:|---|
| M8 minus M7, five eligible books | −1.23 | −3.36 to +0.91 | H1 has no demonstrated benefit |
| M8 minus M6, all books | −3.50 | −6.31 to −0.82 | The observed direction opposes H2 |
| M8 minus flat numbered, five eligible books | +0.30 | −3.28 to +3.89 | Little evidence that the tree layout adds value |
| M8 minus shuffled, five eligible books | +3.1 | −0.9 to +7.3 | The effect of correct grouping remains uncertain |
| M8 minus no ToC, all books | −2.2 | −6.3 to +2.0 | The no-ToC version also changes the system instruction |
| M8 minus no passages, all books | +3.5 | −0.5 to +7.6 | Suggestive, with a different number of steps per epoch |

The first two rows use three seeds. The remaining rows use seed 42. Intervals come from the [planned comparisons](../results/phase5/comparisons.csv). Education has no within-book hierarchy. The eligible H1 comparison covers 439 questions. The M8–M7 difference there was −1.24, −4.94 and +2.49 points across seeds. H1 changes both the prompt and the output identifier. The flat-numbered control provides the closer test of layout.

**Where M8 goes wrong.** Across the five eligible books, the mean top-1 chapter accuracy was 87.4% for M8, 87.7% for M7 and 88.0% for M6, using the first numeric path component. Of 360 M8 errors across the three runs, 193 picked another section in the right chapter. Improving discrimination between nearby sections is a plausible target for reranking.

**Budget sensitivity.** All full-data runs had 456 steps per epoch. The selected M6 checkpoints were at epochs 6, 10 and 8, versus 5, 5 and 7 for M8. At a common epoch 3, M8 led M6 by 3.2 points. At epoch 5, M6 led by 1.8 points. Keep the prespecified early-stopping comparison and distinguish it from performance at a fixed number of updates. M6 also redraws its codebook with every training seed.

**Low-data result.** The change in the M8–M6 gap from 100% to 10% questions was −1.0 point with a query interval of −6.9 to +4.7. The 10% run still included all 2,904 passages and questions from 348 of 382 train-covered sections. The M6 drop from 63.4% at 10% to 58.5% at 25% coincided with 2,120 versus 1,016 updates to the selected checkpoint. One seed and this budget difference limit any claim about the effect of more labels.

## 3. Data risks that affect interpretation

**Section coverage is the largest design risk for Phase 6.** The protocol groups all training questions for one gold section in a single fold. Each out-of-fold M8 prediction would therefore be for a section with zero training questions in that fold, although its passages remain available. Only **8 of 482** dev questions match that condition. The other 474 have training questions pointing to their section.

| Question coverage | Dev questions | M8 top-1 | M1 top-1 |
|---|---:|---:|---:|
| Full training, section has questions | 474 | 73.2% | 82.5% |
| Full training, section has none | 8 | 29.2% | 75.0% |
| 10% training, section has questions | 448 | 63.6% | 83.3% |
| 10% training, section has none | 34 | 38.2% | 70.6% |

These are pooled per-query rates, averaged over three seeds for full M8 and seed 42 for the 10% run. The eight questions cover only five sections. Section difficulty and training exposure vary together, so this gives a warning about the distribution the ranker will learn from, not a causal effect size. Keep the registered section-grouped evaluation. Before the test freeze, document an additional comparison grouping training questions by connected answer twins and wording duplicates, with all members of a group held out together. Compare out-of-fold M8 accuracy, margins and ranker reliance on M8 against dev.

**Only 174 of 413 sections occur as dev gold labels.** Giving each represented section equal weight within its book moves M8 from 72.53% to 69.50% and M1 from 82.58% to 81.39%. Dev performance cannot establish uniform coverage of the whole corpus.

**Lexical overlap matters.** For each question, I removed stop words with the project's BM25 tokenizer and found the highest fraction of distinct query terms in any 100-word, stride-50 body window of its gold section. Titles were omitted from this diagnostic. These are pooled top-1 rates. This uses the gold label for analysis and must stay out of ranking features.

| Best body overlap | Questions | M1 | M3 | M8, three seeds |
|---|---:|---:|---:|---:|
| Below 50% | 74 | 67.6% | 73.0% | 67.1% |
| 50% to below 75% | 204 | 77.9% | 73.5% | 74.7% |
| 75% to below 100% | 140 | 91.4% | 82.9% | 74.8% |
| 100% | 64 | 93.8% | 84.4% | 66.7% |

This helps explain M1's strength on this dataset. It also gives a reason to include Dense-Chunk on paraphrase-heavy queries. The overlap groups are exploratory and may differ in difficulty.

**Boundary noise is real but does not explain the overall ranking.** In finance the three-seed M8 rate was 58.3% on 36 flagged questions versus 66.7% on 49 others. In law it was 64.6% on 16 flagged versus 75.2% on 51 others. The 88 passages before their section heading remain a source of possible label noise. Omitting the 52 flagged questions in a diagnostic changes M8 to 73.54% and M1 to 83.60%. The official labels and selections should stay fixed. Only 10 of the provisional 120 audited labels are in this exact dev selection, including two marked ambiguous. The original audit rate cannot be projected directly onto these 482 questions.

**Residual wording overlap has a small measured effect.** Refit within-book word unigram/bigram TF-IDF on eligible train plus dev and omit the nine dev rows with maximum train cosine at least 0.80. M8 changes from 72.53% to 72.08%, M6 from 76.03% to 75.63%, M7 from 74.33% to 73.78% and M1 from 82.58% to 82.39%. The ordering holds. This sensitivity check cannot rule out paraphrases missed by both detectors.

## 4. Decoding and reporting defects

The saved [Phase 5 summary](../results/phase5/summary.md) lists all 19 training runs but predates the completed laptop evaluations. Both the summary and comparisons CSV omit C8. The analysis script reads available results when run. The Phase 4 chain ends with the overlap analysis and does not refresh Phase 5. These are the missing same-checkpoint comparisons from the laptop, seed 42.

| Model | R@1 both ways | R@10 free → trie | Extra questions with a hit in top 10 | Mean distinct valid IDs free → trie | Median seconds free → trie |
|---|---:|---:|---:|---:|---:|
| M6 | 73.58% | 79.49% → 95.33% | 75 | 1.37 → 9.82 | 4.01 → 0.46 |
| M7 | 74.71% | 85.09% → 95.42% | 47 | 1.87 → 9.82 | 3.91 → 1.20 |
| M8 | 72.54% | 87.16% → 96.09% | 41 | 2.53 → 9.82 | 3.94 → 1.39 |

Every question had the same top-1 correctness with and without the trie. The constrained runs introduced zero invalid outputs, and no query lost a top-10 hit. M8's gain was 8.93 points with a paired query interval of 6.24 to 11.73. Education has only eight candidates, so 9.82 is the average maximum possible at depth 10. In education the constrained beam count is also reduced to eight. Excluding education leaves top-1 differences at zero for every model.

**Validity has two meanings.** The parsers accept the first line of each generation. For unconstrained M8, 4,474 of 4,820 beams passed the title check, but only 1,216 matched the full literal identifier. Many beams repeat a valid first line and continue with extra text. Every M8 top answer was an exact full title. Requiring whole-output matches for hits left top-10 recall unchanged in this check. Report raw format compliance, parsed validity and distinct candidate counts separately. The existing invalid fraction is computed after deduplication and cannot describe raw beam compliance.

**Reporting fixes before publication**

- Regenerate the Phase 5 tables after importing final evaluations. Include C8 without education as well. The current script generates its C8 row only for all domains.
- Label the prediction source and seed on both tables. Compared with Colab, the laptop changed 6, 4 and 5 top IDs for M6, M7 and M8 respectively. M8 moved from 73.02% to 72.54%. These differences are consistent with platform sensitivity, but the files alone cannot establish the cause.
- Seed 42 ran on an L4 and the full-data repeats on A100s. Within-seed comparisons share hardware. Between-seed variation also includes hardware and, for M6, code assignment. M8's 0.59-point standard deviation hides 148 queries where the three seeds disagreed on the top ID.
- Separate McNemar results from the multi-seed intervals. For M8 versus M6, seed 42 had 46 wins and 45 losses, producing p = 1.0. The −3.50-point macro difference averages three seeds and weights domains equally. A single-seed, query-count test answers a different question.
- In [trainer.py](../src/adaptive_stair/training/trainer.py#L231), the logged learning rate comes after the scheduler advances. It describes the next update. The first full-run update used roughly 1.46 × 10⁻⁶ while the CSV shows 2.92 × 10⁻⁶. Log the rate before stepping. This is a trace issue and does not change the actual update.

## 5. How to evaluate the hybrid

**Keep the registered M2 + M4 + M8 comparison and add a chunk-based reference.** Otherwise the hybrid can meet H3a on dev while remaining behind a simpler system. The registered comparator is the best of M2, M4 and M8. M2 leads those three at 76.86%, which is 5.72 points below M1.

For a diagnostic, I fused the saved laptop rankings at depth 10 with equal weights, summing 1/(60 + rank) for every returned section, starting at rank 1. Absent sections contribute zero. Ties go to the ascending canonical section ID. I chose a fixed constant of 60 without a parameter search. These exploratory results use seed 42 for M8.

| Candidate sources | Gold in any top 10, count | Candidate recall, macro | Fused R@1, macro |
|---|---:|---:|---:|
| M2 + M4 | 474/482 | 98.64% | 71.53% |
| M2 + M4 + M8 | 481/482 | 99.89% | 79.25% |
| M1 + M3 | 477/482 | 99.17% | 84.72% |
| M1 + M3 + M8 | 481/482 | 99.89% | 84.33% |

The planned three-model pool included the right section for 481 questions. Fusion ranked it first for 381. Of the 101 misses, **100 were ranking errors and one was a candidate miss**. M8 recovered seven labels beyond the section pair and four beyond the chunk pair. Its top choice was right on 40 questions that M1 missed, while M1 was right on 89 that M8 missed.

The chunk pair beat M1 by 2.14 points on dev with a section-cluster interval of −0.67 to +5.43. It tied for first on 30 queries before canonical tie breaking. The three-way chunk result varied from 84.14% to 84.97% when substituting each Colab M8 seed. The small difference between two- and three-model fusion is therefore inconclusive. This diagnostic supports a cheap fusion baseline and attention to reranking quality. It does not establish the performance of a learned ranker.

### Recommended order

1. Resolve the out-of-fold distribution issue before expensive fold training. Specify the section-grouped and family-grouped checks before reading any held-out results.
2. Keep constrained generation for candidate retrieval. Compare a learned reranker against both registered section-based fusion and the stronger chunk pair. Include end-to-end latency and the incremental contribution of M8.
3. Freeze the report definitions, hardware source, seed aggregation and C8 tables. Preserve single-label scoring and add the planned boundary and overlap breakdowns. Reserve conclusions about H1–H4 for the held-out evaluation.

### Evidence

[Dev comparison](../results/dev_comparison.md) · [Phase 5 runs](../results/phase5/runs.csv) · [Protocol](../docs/experiment_protocol.md) · [Ablation design](../docs/ablation_design.md) · [Overlap sensitivity](../results/dev_overlap_sensitivity.csv) · [Output parsers](../src/adaptive_stair/llm/toc_text.py) · [Evaluation code](../src/adaptive_stair/eval/metrics.py)
