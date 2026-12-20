# Phase 6 development design and pilot

19 December 2026. The earlier [review](../reports/dev_results_review.md) examined fixed RRF on dev.
This follow-up is exploratory. The H3a comparator still comes from M2, M4 and M8, and H3b still compares
the registered learned hybrid M10 to M9. The two trained chunk pilots are additional benchmarks.
All runs use train_eligible and dev_selection. The test selections stay reserved for Phase 9.

## Reproduction

Run these commands from the repository root in the project Python environment with the processed data,
the selected Phase 3 parameters, completed Phase 3 dev rankings and constrained laptop M8 seed 42 results.

```bash
python scripts/prepare_hybrid_train.py
python scripts/run_hybrid.py
python scripts/query_hybrid.py natural_sciences "How does the amount of clay affect water retention?"
```

The first command builds train rankings under `experiments/phase6/train` from the frozen M1 and M3 retrievers.
Repeat it if the cache manifest fails validation. The second command rebuilds the [dev report](../results/phase6/summary.md),
models, predictions, features and folds. The last command rebuilds the corpus indexes and ranks new questions.
It defaults to `chunk_xgb` and also supports `--model chunk_logistic` and `--model chunk_pair`.

## Fusion, features and evaluation

Use the first ten distinct canonical IDs from each source and take their union. Equal-weight reciprocal rank
fusion sums 1/(60 + rank) across sources returning a candidate, starting at rank one. Ties break by ascending
canonical ID. Candidate recall measures gold presence in the full union before ranking. R@10 measures hits
after truncation to ten. All reported quality scores include misses, including queries with no gold in the pool.

M9 uses M2, M4 and constrained M8. Additional pools use M2 + M4, M1 + M3, and M1 + M3 + M8.
All use saved dev predictions joined by query UID, with domain, label, coverage and candidate checks.
The pilot rankers use M1 and M3 alone. They need no M8 fold predictions because neither source was fitted to
training questions. Their retrieval parameters were selected on dev in Phase 3, so dev is a development
comparison only. Replay of saved rankings does not measure end-to-end latency.

For each candidate use source presence, rank, reciprocal rank, raw score and difference from the source's highest
score. Use zero for missing values alongside the presence bit. Additional features are source count, candidate
depth and the fraction of distinct BM25 query terms found in the unnumbered heading. Candidate features are
computed before adding the relevance label. Neither gold IDs nor query IDs are predictive inputs. No missing
gold is inserted. The logistic pilot standardizes features using train data only. XGBoost uses one ranking group
per query and the rank:ndcg objective. A group with no relevant item provides no positive pair for the ranker.
The [settings](../configs/hybrid.yaml) were fixed before the first pilot fit. There was no search over pilot
hyperparameters. Bootstrap intervals resample gold sections within book 10,000 times with seed 42 and hold
the fitted rankers fixed. They exclude training variability and selection effects.

## Folds for the planned M8 runs

Use [folds.csv](../results/phase6/folds.csv) as two independent five-fold designs. For a given design and fold
number, the matching UIDs are held out and all other eligible training UIDs are available for fitting.
Form connected components of identical answer groups, identical normalized wording and detected near-duplicates.
Use both the original train-to-train duplicate edges and a fresh within-book train-only TF-IDF check at 0.85.
Only edges with both endpoints in eligible train participate. This retains one original pair whose similarity
dropped below threshold on refitting IDF. The family design keeps these components together. The registered
section design also merges every component with the same gold section. Assign the largest components first
within each book to the smallest fold, with seeded tie breaking. The support columns describe the number of
questions for each held-out gold section in the remaining folds. Exclude these columns from all model inputs.

The section design simulates no training questions for the target section. The family design is closer to dev
on this specific measure. Neither split estimates the effect on M8 accuracy until fold adapters have been trained.
Preserve the registered section split for M10 and use the family split as a sensitivity analysis. Each fold
requires a fresh adapter trained only on the complement plus the corpus. Never score the training questions
with the existing full M8 adapter to train M10. Verify one out-of-fold record per eligible UID before fitting.

## M10 with out-of-fold M8 (lean plan, 19 December 2026)

Only the family design is trained. Each fold adapter is M8 trained on the other four folds plus the corpus for a fixed
5 epochs (the full M8's best epoch), keeping the 10-epoch learning-rate schedule, with no dev scoring. It then ranks
its held-out questions with the same constrained beam search as the dev evaluation:

```bash
python scripts/train_generative.py --model m8_stair --fold 0 --resume      # on Colab: colab_queue.py runs folds 0-4
python scripts/run_hybrid.py                                               # adds m10_xgb once all five folds exist
```

M10 uses the `chunk_with_stair` pool (M1, M3, M8) and the pilot's XGBoost settings, with no tuning. It is trained on the
out-of-fold M8 rankings and applied to the full M8's dev rankings. The report compares out-of-fold and dev M8 quality,
because the ranker is only useful if the two look alike. The section-design folds were not trained; see the
protocol change log for the reason.
