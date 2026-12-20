# Phase 6 development results

All 482 dev_selection queries are included (education 43, finance 85, law 67, medicine 151, natural_sciences 43, social_sciences 93). Training used 4350 train_eligible questions. No test scores are used.

## Ranking quality

Macro metrics give each book equal weight. The last three columns compare macro Recall@1 with M1 (0.8258) using paired 95% section-cluster bootstrap intervals within books, conditional on these fitted models and this dev selection.

| model | recall@1 | recall@3 | recall@10 | mrr@10 | ndcg@3 | micro R@1 | delta vs M1 | low | high |
|---|---|---|---|---|---|---|---|---|---|
| section_pair | 0.7153 | 0.9338 | 0.9852 | 0.8262 | 0.8468 | 0.7261 | -0.1105 | -0.1573 | -0.0597 |
| m9 | 0.7925 | 0.9338 | 0.9896 | 0.8684 | 0.8767 | 0.7905 | -0.0333 | -0.0890 | 0.0131 |
| chunk_pair | 0.8472 | 0.9804 | 0.9899 | 0.9111 | 0.9276 | 0.8402 | 0.0214 | -0.0067 | 0.0543 |
| chunk_with_stair | 0.8433 | 0.9716 | 0.9935 | 0.9066 | 0.9198 | 0.8320 | 0.0175 | -0.0212 | 0.0546 |
| chunk_logistic | 0.8662 | 0.9822 | 0.9899 | 0.9207 | 0.9355 | 0.8610 | 0.0404 | 0.0115 | 0.0687 |
| chunk_xgb | 0.8696 | 0.9783 | 0.9888 | 0.9221 | 0.9350 | 0.8631 | 0.0438 | 0.0149 | 0.0725 |

M9 fuses BM25-Section, Dense-Section and constrained M8 (seed 42). The pairs use BM25 and dense retrieval at the indicated granularity. The other three-source pool adds M8 to the chunk pair. RRF uses equal weights and constant 60. The two learned pilots use only frozen chunk sources. M10 still requires out-of-fold M8 scores.

## Candidate coverage

Union@k is macro gold coverage before reranking, taking k from each source. Gold present counts individual questions at depth 10. The full union may exceed ten candidates.

| pool | mean size | union@1 | union@3 | union@5 | union@10 | gold present |
|---|---|---|---|---|---|---|
| section_pair | 14.6473 | 0.8452 | 0.9644 | 0.9813 | 0.9864 | 474 |
| m9 | 18.8485 | 0.9004 | 0.9865 | 0.9916 | 0.9989 | 481 |
| chunk_pair | 14.3050 | 0.9072 | 0.9858 | 0.9899 | 0.9917 | 477 |
| chunk_with_stair | 18.5768 | 0.9340 | 0.9935 | 0.9935 | 0.9989 | 481 |

The training chunk pool covered 4325 of 4350 questions. Missing gold sections were never inserted.

## Five-fold assignment audit

Each training query is held out once per design. Support counts training questions for its gold section outside that fold. The dev reference uses all eligible training questions.

| scheme | held | no train question for gold | share |
|---|---|---|---|
| family | 4350 | 19 | 0.0044 |
| section | 4350 | 4350 | 1.0000 |
| dev | 482 | 8 | 0.0166 |

The registered design holds out entire sections. The family sensitivity split holds out connected answer and wording groups. These are exposure checks only. No M8 fold accuracy is inferred. See [the method](../../docs/hybrid_design.md) for limitations.

## Feature importance (XGBoost gain share)

Descriptive only: gain is shared among correlated features and does not show causal effect.

| feature | chunk_xgb |
|---|---|
| bm25_chunk_rr | 0.6377 |
| dense_chunk_rr | 0.2527 |
| bm25_chunk_gap | 0.0299 |
| agreement | 0.0253 |
| dense_chunk_score | 0.0159 |
| dense_chunk_gap | 0.0118 |
| dense_chunk_rank | 0.0114 |
| bm25_chunk_rank | 0.0077 |
| bm25_chunk_score | 0.0043 |
| title_overlap | 0.0022 |
| depth | 0.0010 |
