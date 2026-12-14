# Phase 3 baselines on `dev_selection` (development only, not test results)

Macro = mean of the six domain means (protocol headline); latency is warm, batch size 1, wall clock.

| model | macro recall@1 | macro recall@3 | macro recall@5 | macro recall@10 | macro mrr@10 | macro ndcg@3 | macro ndcg@10 | micro recall@1 | invalid rate@1 | strict invalid rate@1 | latency median ms | latency p95 ms | index build s | index MB | units | cuda peak MB | n queries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random (sanity) | 0.029 | 0.081 | 0.159 | 0.278 | 0.083 | 0.057 | 0.128 | 0.021 | 0.000 | 0.000 | 0.030 | 0.043 | 0.000 | 0.000 | 413 | 0.000 | 482 |
| M1 BM25-Chunk | 0.826 | 0.954 | 0.977 | 0.985 | 0.889 | 0.901 | 0.913 | 0.824 | 0.000 | 0.000 | 2.061 | 4.338 | 0.320 | 9.412 | 6706 | 0.000 | 482 |
| M2 BM25-Section | 0.769 | 0.911 | 0.958 | 0.982 | 0.848 | 0.853 | 0.881 | 0.766 | 0.000 | 0.000 | 0.190 | 0.367 | 0.146 | 3.215 | 413 | 0.000 | 482 |
| M3 Dense-Chunk | 0.788 | 0.951 | 0.979 | 0.989 | 0.869 | 0.884 | 0.899 | 0.776 | 0.000 | 0.000 | 8.433 | 10.792 | 9.246 | 20.716 | 14142 | 206.903 | 482 |
| M4 Dense-Section | 0.596 | 0.858 | 0.928 | 0.964 | 0.735 | 0.751 | 0.792 | 0.600 | 0.000 | 0.000 | 6.631 | 7.729 | 8.696 | 0.605 | 413 | 206.903 | 482 |
| M5 Zero-shot LLM | 0.114 | 0.272 | 0.330 | 0.357 | 0.202 | 0.207 | 0.240 | 0.110 | 0.160 | 0.374 | 2675.492 | 3123.168 | 8.905 | 0.000 | 413 | 4074.387 | 482 |

## Recall@1 per domain

| model | education (n=43) | finance (n=85) | law (n=67) | medicine (n=151) | natural_sciences (n=43) | social_sciences (n=93) |
|---|---|---|---|---|---|---|
| Random (sanity) | 0.023 | 0.035 | 0.045 | 0.000 | 0.070 | 0.000 |
| M1 BM25-Chunk | 0.744 | 0.694 | 0.940 | 0.881 | 0.953 | 0.742 |
| M2 BM25-Section | 0.628 | 0.600 | 0.910 | 0.801 | 0.930 | 0.742 |
| M3 Dense-Chunk | 0.767 | 0.588 | 0.896 | 0.795 | 0.907 | 0.774 |
| M4 Dense-Section | 0.419 | 0.447 | 0.776 | 0.642 | 0.721 | 0.570 |
| M5 Zero-shot LLM | 0.047 | 0.141 | 0.149 | 0.086 | 0.163 | 0.097 |
