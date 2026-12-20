# Phase 5: ablations and data efficiency (`dev_selection`; development only, not test results)

Finished runs: 19 of 19. All planned runs are finished.

Each run is scored at its best epoch, which was chosen on these same dev queries, so absolute scores are slightly optimistic for every model. Intervals are 95 % percentile bootstrap intervals over queries; they do not cover training-seed variation. Comparisons are exploratory and not corrected for multiplicity. Design: `docs/ablation_design.md`.

## Models (mean over finished seeds; sd needs at least two)

| model | seeds | macro recall@1 mean | macro recall@1 std | macro mrr@10 mean | macro recall@1 excl. education mean |
|---|---|---|---|---|---|
| M6 DSI | 3 | 0.760 | 0.025 | 0.829 | 0.763 |
| M7 STAIR-flat | 3 | 0.743 | 0.023 | 0.822 | 0.742 |
| M8 Full STAIR | 3 | 0.725 | 0.006 | 0.809 | 0.729 |
| M8 with flat numbered ToC | 1 | 0.739 |  | 0.816 | 0.734 |
| M6 DSI, 10% questions | 1 | 0.634 |  | 0.723 | 0.631 |
| M6 DSI, 25% questions | 1 | 0.585 |  | 0.689 | 0.572 |
| M6 DSI, 50% questions | 1 | 0.701 |  | 0.780 | 0.702 |
| M8 without passages | 1 | 0.695 |  | 0.783 | 0.718 |
| M8 with shuffled hierarchy | 1 | 0.716 |  | 0.799 | 0.705 |
| M8 Full STAIR, 10% questions | 1 | 0.620 |  | 0.712 | 0.614 |
| M8 Full STAIR, 25% questions | 1 | 0.620 |  | 0.717 | 0.614 |
| M8 Full STAIR, 50% questions | 1 | 0.704 |  | 0.787 | 0.701 |
| M8 without ToC | 1 | 0.752 |  | 0.824 | 0.763 |

## Runs

| model | seed | macro recall@1 | macro recall@3 | macro mrr@10 | macro ndcg@3 | macro recall@1 excl. education | best epoch | epochs run | steps per epoch | questions | passages | train tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M6 DSI | 42 | 0.734 | 0.881 | 0.812 | 0.820 | 0.741 | 6 | 8 | 456 | 4350 | 2904 | 5206880 |
| M6 DSI | 43 | 0.783 | 0.891 | 0.842 | 0.846 | 0.782 | 10 | 10 | 456 | 4350 | 2904 | 6508600 |
| M6 DSI | 44 | 0.764 | 0.888 | 0.833 | 0.837 | 0.768 | 8 | 10 | 456 | 4350 | 2904 | 6508600 |
| M7 STAIR-flat | 42 | 0.752 | 0.881 | 0.824 | 0.828 | 0.749 | 5 | 7 | 456 | 4350 | 2904 | 6692532 |
| M7 STAIR-flat | 43 | 0.760 | 0.895 | 0.833 | 0.840 | 0.773 | 5 | 7 | 456 | 4350 | 2904 | 6692532 |
| M7 STAIR-flat | 44 | 0.717 | 0.883 | 0.807 | 0.817 | 0.703 | 3 | 5 | 456 | 4350 | 2904 | 4780380 |
| M8 Full STAIR | 42 | 0.730 | 0.883 | 0.814 | 0.821 | 0.737 | 5 | 7 | 456 | 4350 | 2904 | 8873095 |
| M8 Full STAIR | 43 | 0.727 | 0.873 | 0.808 | 0.813 | 0.723 | 5 | 7 | 456 | 4350 | 2904 | 8873095 |
| M8 Full STAIR | 44 | 0.719 | 0.874 | 0.805 | 0.811 | 0.728 | 7 | 9 | 456 | 4350 | 2904 | 11408265 |
| M8 with flat numbered ToC | 42 | 0.739 | 0.878 | 0.816 | 0.822 | 0.734 | 8 | 10 | 456 | 4350 | 2904 | 11177450 |
| M6 DSI, 10% questions | 42 | 0.634 | 0.797 | 0.723 | 0.727 | 0.631 | 10 | 10 | 212 | 435 | 2904 | 5373660 |
| M6 DSI, 25% questions | 42 | 0.585 | 0.770 | 0.689 | 0.694 | 0.572 | 4 | 6 | 254 | 1088 | 2904 | 3337674 |
| M6 DSI, 50% questions | 42 | 0.701 | 0.838 | 0.780 | 0.782 | 0.702 | 8 | 10 | 320 | 2176 | 2904 | 5877720 |
| M8 without passages | 42 | 0.695 | 0.857 | 0.783 | 0.792 | 0.718 | 8 | 10 | 274 | 4350 | 0 | 4966490 |
| M8 with shuffled hierarchy | 42 | 0.716 | 0.875 | 0.799 | 0.811 | 0.705 | 4 | 6 | 456 | 4350 | 2904 | 7608576 |
| M8 Full STAIR, 10% questions | 42 | 0.620 | 0.783 | 0.712 | 0.716 | 0.614 | 7 | 9 | 212 | 435 | 2904 | 7415154 |
| M8 Full STAIR, 25% questions | 42 | 0.620 | 0.781 | 0.717 | 0.716 | 0.614 | 4 | 6 | 254 | 1088 | 2904 | 5395014 |
| M8 Full STAIR, 50% questions | 42 | 0.704 | 0.851 | 0.787 | 0.791 | 0.701 | 9 | 10 | 320 | 2176 | 2904 | 10203360 |
| M8 without ToC | 42 | 0.752 | 0.874 | 0.824 | 0.825 | 0.763 | 6 | 8 | 456 | 4350 | 2904 | 5557968 |

## Planned comparisons (macro Recall@1, A minus B)

C1–C7 average over shared training seeds. C8 uses the separate seed 42 laptop evaluations. McNemar uses query counts at the lowest shared seed only. Its p-value tests a different quantity from the multi-seed macro interval.

| id | A | B | measures | scope | n_seeds | a | b | diff | ci_low | ci_high | cluster_ci_low | cluster_ci_high | mcnemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | M8 Full STAIR | M7 STAIR-flat | hierarchy and numbers vs flat headings (H1 on dev) | all domains | 3 | 0.725 | 0.743 | -0.018 | -0.039 | 0.003 | -0.043 | 0.001 | 0.396 |
| C1 | M8 Full STAIR | M7 STAIR-flat | hierarchy and numbers vs flat headings (H1 on dev) | excl. education | 3 | 0.729 | 0.742 | -0.012 | -0.034 | 0.009 | -0.037 | 0.010 | 0.609 |
| C2 | M8 Full STAIR | M6 DSI | full STAIR vs arbitrary identifiers (H2 on dev) | all domains | 3 | 0.725 | 0.760 | -0.035 | -0.063 | -0.008 | -0.066 | -0.009 | 1.000 |
| C2 | M8 Full STAIR | M6 DSI | full STAIR vs arbitrary identifiers (H2 on dev) | excl. education | 3 | 0.729 | 0.763 | -0.034 | -0.064 | -0.005 | -0.068 | -0.006 | 1.000 |
| C3 | M8 Full STAIR | M8 without ToC | ToC in the prompt | all domains | 1 | 0.730 | 0.752 | -0.022 | -0.063 | 0.020 | -0.075 | 0.027 | 0.391 |
| C3 | M8 Full STAIR | M8 without ToC | ToC in the prompt | excl. education | 1 | 0.737 | 0.763 | -0.026 | -0.065 | 0.013 | -0.069 | 0.014 | 0.356 |
| C4 | M8 Full STAIR | M8 with flat numbered ToC | explicit tree layout, numbers kept | all domains | 1 | 0.730 | 0.739 | -0.009 | -0.045 | 0.027 | -0.043 | 0.026 | 1.000 |
| C4 | M8 Full STAIR | M8 with flat numbered ToC | explicit tree layout, numbers kept | excl. education | 1 | 0.737 | 0.734 | 0.003 | -0.033 | 0.039 | -0.030 | 0.037 | 0.890 |
| C5 | M8 without ToC | M6 DSI | meaningful vs arbitrary identifiers, no ToC | all domains | 1 | 0.752 | 0.734 | 0.018 | -0.025 | 0.061 | -0.022 | 0.067 | 0.343 |
| C5 | M8 without ToC | M6 DSI | meaningful vs arbitrary identifiers, no ToC | excl. education | 1 | 0.763 | 0.741 | 0.022 | -0.021 | 0.064 | -0.022 | 0.066 | 0.314 |
| C6 | M8 Full STAIR | M8 without passages | passage ingestion | all domains | 1 | 0.730 | 0.695 | 0.035 | -0.005 | 0.076 | -0.005 | 0.076 | 0.314 |
| C6 | M8 Full STAIR | M8 without passages | passage ingestion | excl. education | 1 | 0.737 | 0.718 | 0.019 | -0.020 | 0.058 | -0.021 | 0.060 | 0.630 |
| C7 | M8 Full STAIR | M8 with shuffled hierarchy | real vs shuffled hierarchy | all domains | 1 | 0.730 | 0.716 | 0.015 | -0.028 | 0.058 | -0.034 | 0.062 | 0.744 |
| C7 | M8 Full STAIR | M8 with shuffled hierarchy | real vs shuffled hierarchy | excl. education | 1 | 0.737 | 0.705 | 0.031 | -0.009 | 0.073 | -0.016 | 0.078 | 0.483 |
| C7 | M8 Full STAIR | M8 with shuffled hierarchy | real vs shuffled hierarchy | no numbers in text | 1 | 0.759 | 0.713 | 0.046 | -0.017 | 0.111 | -0.026 | 0.115 | 0.359 |
| C8 | M8 Full STAIR, trie | M8 Full STAIR, no trie | constrained decoding (H5) | all domains | 1 | 0.725 | 0.725 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| C8 | M8 Full STAIR, trie | M8 Full STAIR, no trie | constrained decoding (H5) | excl. education | 1 | 0.731 | 0.731 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| C8 | M7 STAIR-flat, trie | M7 STAIR-flat, no trie | constrained decoding (H5) | all domains | 1 | 0.747 | 0.747 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| C8 | M7 STAIR-flat, trie | M7 STAIR-flat, no trie | constrained decoding (H5) | excl. education | 1 | 0.743 | 0.743 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| C8 | M6 DSI, trie | M6 DSI, no trie | constrained decoding (H5) | all domains | 1 | 0.736 | 0.736 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| C8 | M6 DSI, trie | M6 DSI, no trie | constrained decoding (H5) | excl. education | 1 | 0.743 | 0.743 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

![differences](figures/ablation_differences.png)

## Data efficiency (seed 42)

| model | fraction | questions | macro recall@1 |
|---|---|---|---|
| M8 Full STAIR | 0.100 | 435 | 0.620 |
| M8 Full STAIR | 0.250 | 1088 | 0.620 |
| M8 Full STAIR | 0.500 | 2176 | 0.704 |
| M8 Full STAIR | 1.000 | 4350 | 0.730 |
| M6 DSI | 0.100 | 435 | 0.634 |
| M6 DSI | 0.250 | 1088 | 0.585 |
| M6 DSI | 0.500 | 2176 | 0.701 |
| M6 DSI | 1.000 | 4350 | 0.734 |

| fraction | M8 | M6 | gap | ci_low | ci_high |
|---|---|---|---|---|---|
| 0.100 | 0.620 | 0.634 | -0.014 | -0.058 | 0.031 |
| 0.250 | 0.620 | 0.585 | 0.035 | -0.009 | 0.080 |
| 0.500 | 0.704 | 0.701 | 0.004 | -0.037 | 0.044 |
| 1.000 | 0.730 | 0.734 | -0.004 | -0.048 | 0.040 |
| gap(10%) - gap(100%) |  |  | -0.010 | -0.069 | 0.047 |

![learning curve](figures/learning_curve.png)

## Trie constraint (same checkpoint, seed 42)

Strict validity checks the parsed first line. The invalid share uses deduplicated rankings. Neither metric measures whole-generation format compliance.

| model | decoding | macro recall@1 | strict invalid rate@1 | invalid share after deduplication | latency median ms |
|---|---|---|---|---|---|
| M8 Full STAIR | trie | 0.725 | 0.000 | 0.000 | 1386.205 |
| M8 Full STAIR | no trie | 0.725 | 0.000 | 0.013 | 3937.597 |
| M7 STAIR-flat | trie | 0.747 | 0.000 | 0.000 | 1202.869 |
| M7 STAIR-flat | no trie | 0.747 | 0.002 | 0.222 | 3912.490 |
| M6 DSI | trie | 0.736 | 0.000 | 0.000 | 461.053 |
| M6 DSI | no trie | 0.736 | 0.009 | 0.111 | 4012.727 |
