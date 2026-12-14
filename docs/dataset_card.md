# Dataset card: processed SearchTome (Adaptive-STAIR)

Derived from [`meghanadh/SearchTome`](https://huggingface.co/datasets/meghanadh/SearchTome) at commit
`48d3b3545950b3857dc3657fb22e4b79b8ed8df5` (2026-10-11). The derived tables are produced by
`scripts/build_processed.py`. `data/processed/MANIFEST.json` records the input revision, the code commit,
the processing config, the pipeline steps and the SHA-256 of every output.

## Summary

| | |
|---|---|
| Task | Section retrieval: given a question, return the corpus section (canonical ID) that answers it |
| Domains | 6, one open textbook each: education, finance, law, medicine, natural sciences, social sciences |
| Sections | 413 (retrievable units), plus 74 ToC nodes (6 book roots, 68 inferred ancestors) |
| Queries | 11,466 synthetic questions with synthetic answers: 4,405 train, 1,056 dev, 6,005 test (official splits, unchanged) |
| Labels | one gold section per query |
| License | CC BY-SA 4.0 (inherited). Attribution: see the source card. Derived files must be shared under the same license |
| Language | English |

## Intended use

Benchmarking lexical, dense, generative (STAIR/DSI) and hybrid section retrievers in this project. The official
**test split is reserved** for the frozen final evaluation (protocol §4).

### Evaluation selections (protocol §4.1)

Load with `adaptive_stair.data.processed.load_selection(processed_dir, name)`. Test selections raise unless
`allow_test=True`. Predicates, per-domain counts and a SHA-256 fingerprint of each sorted `query_uid` set are in
`data/processed/MANIFEST.json` → `evaluation_selections`.

| Selection | Predicate | Rows | Use |
|---|---|---|---|
| `train_eligible` | `split == 'train' and use_for_development` | 4,350 | all SearchTome training |
| `dev_selection` | `split == 'dev' and dev_twin_free and use_for_development` | 482 | early stopping, hyper-parameters, RRF tuning, thresholds, H3a comparator choice |
| `test_primary` | `split == 'test' and test_twin_free` | 2,031 | primary H1, H2, H3a and H3b comparisons (final frozen run only) |
| `test_official` | `split == 'test'` | 6,005 | secondary, paper-comparable report (final frozen run only) |

| Domain | train_eligible | dev_selection | test_primary | test_official |
|---|---|---|---|---|
| education | 304 | 43 | 169 | 437 |
| finance | 931 | 85 | 352 | 1,214 |
| law | 586 | 67 | 293 | 820 |
| medicine | 1,449 | 151 | 650 | 1,996 |
| natural sciences | 432 | 43 | 183 | 579 |
| social sciences | 648 | 93 | 384 | 959 |

- `test_primary` has **no detected overlap** with train/dev under either detector. Of the 6,005 test queries:
  - 3,924 have an answer twin;
  - 71 have a wording near-duplicate;
  - 21 have both;
  - the union of 3,974 is removed.
- `test_clean` (5,934) is the older **wording-only** audit flag. It is *not* the primary subset, because it still
  contains the answer twins.
- `dev_twin_free` marks 494 dev rows. 12 of them are near-duplicates of test queries, so they fail
  `use_for_development` and are left out of `dev_selection`.
- `load_queries` still returns whole splits for existing code. Its dev rows include twins, so it must not be used
  for SearchTome model selection.

**Not suitable for:** measuring generalisation to new questions on the full official split (see Known issues),
training answer generators (answers are synthetic), or claims about deep document hierarchies (see Hierarchy).

## Files (`data/processed/`, git-ignored and rebuilt deterministically)

### `documents.parquet` (one row per section)

| Column | Meaning |
|---|---|
| `section_id` | canonical ID `<domain>/<number>`, e.g. `finance/1.3.1`, `education/7`. **Every retriever outputs these.** |
| `doc_id`, `domain` | the book (one per domain) |
| `number`, `depth` | heading number and its depth (1 = chapter) |
| `parent_id`, `parent_in_corpus` | parent ToC node, and whether it has its own row (never true in this release) |
| `path_ids`, `path` | root-to-section node IDs, and a readable path. Unknown titles show only their number |
| `title`, `heading_text`, `title_norm` | exact source title, title without number, normalized title |
| `content`, `text` | raw source text, and normalized text (NFKC, ASCII quotes/dashes, collapsed whitespace) |
| `n_chars`, `n_words`, `content_sha1` | size of `text`, and its hash |
| `heading_found`, `pre_heading_share`, `boundary_misaligned` | where the section's own heading occurs in its text. Misaligned means more than 20 % of the text precedes it |
| `corpus_order`, `toc_flags` | source row order. ToC flags (below) |
| `n_train_queries`, `n_dev_queries`, `n_test_queries` | gold queries per split |

### `queries.parquet` (one row per query)

| Column | Meaning |
|---|---|
| `query_uid` | `<domain>/<split>/<query_id>`. `query_id` is the source's 0-based index within the file |
| `query`, `query_raw`, `query_key` | normalized query, raw query, aggressive match key (lowercase, no punctuation) |
| `gold_section_id`, `gold_doc_title` | canonical gold ID, and the source's exact gold title |
| `answer`, `is_no_answer` | synthetic answer. 22 answers are literally "No answer" |
| `query_words` | length in words |
| `overlaps_train_dev`, `near_dup_of_test`, `dev_overlaps_train`, `within_split_dup`, `conflicting_label_dup` | near-duplicate flags (TF-IDF cosine ≥ 0.85 or identical key) |
| `use_for_development` | train/dev rows usable for training and tuning (excludes 69 near-duplicates of test) |
| `test_clean` | test rows with no near-duplicate in train/dev (5,934). Wording-only audit flag, **not** the primary test subset |
| `answer_group`, `answer_group_size`, `twin_in_train`, `twin_in_dev` | paraphrase twins: queries with an identical normalized answer in the same domain |
| `test_twin_free`, `dev_twin_free` | test (2,031) / dev (494) rows with no twin or near-duplicate in the training-side splits. Basis of `test_primary` and, with `use_for_development`, of `dev_selection` (482) |

### `toc.parquet` (every ToC node)

`node_id`, `domain`, `number`, `depth`, `parent_id`, `title` (None when unknown), `heading_text`,
`in_corpus`, `corpus_order`, `children`, `path`, `toc_flags`.

### `query_duplicate_pairs.parquet`

Every within-domain query pair that is an exact or near duplicate (136): `uid_a/b`, `split_a/b`, `cosine`,
`exact`, `same_gold`, and both query texts.

### ToC flags

`inferred_from_numbering`, `title_unknown` (ancestor with no row) · `parent_inferred` · `preceding_sibling_missing`
(numbering gap, e.g. finance `1.3.2`) · `out_of_order` (natural sciences `4.1` after `4.2`) ·
`has_children_and_content` · `duplicate_heading`, `prefix_heading`, `confusable_heading`, `generic_heading`
(possible title confusion for generative retrieval) · `unnumbered_heading` (fallback ID, unused here).

## Preprocessing

The steps are listed verbatim in `MANIFEST.json` → `steps`:

1. **Load and validate** the pinned JSONL files (`scripts/audit_searchtome.py` also checks file hashes).
2. **ToC reconstruction** from heading numbers only. Ancestors without rows are *inferred* with unknown
   titles. Nothing is invented.
3. **Normalization** for retrieval and prompts. Raw text is always kept.
4. **Boundary check:** where each section's own heading falls in its text.
5. **Coverage** counts per section.
6. **Near-duplicate audit** of query text, and **answer-twin grouping**.
7. **Validation:** unique IDs, every gold ID resolves, paths valid, counts equal the release, no duplicate
   content. Any error stops the build. Warnings go to `results/data_audit/validation_report.json`.

Nothing is removed or relabelled. All issues are recorded as columns or flags.

## Statistics (details in `notebooks/01_searchtome_eda.ipynb` and `results/data_audit/eda_summary.json`)

| Domain | Sections | Queries | Section words (median) | Depth | Misaligned rows | Test with twin |
|---|---|---|---|---|---|---|
| education | 8 | 831 | 3,633 | 1 | 0 | 60.6 % |
| finance | 86 | 2,334 | 415 | 2–3 | 43 | 70.6 % |
| law | 47 | 1,563 | 681 | 2 | 13 | 63.5 % |
| medicine | 121 | 3,815 | 484 | 2 | 0 | 66.6 % |
| natural sciences | 34 | 1,108 | 653 | 2 | 0 | 67.5 % |
| social sciences | 117 | 1,815 | 518 | 2 | 0 | 58.4 % |

Queries are short and uniform (median 13–15 words). 82 % of sections exceed 256 words. Train queries per section
track section length (Spearman 0.50–0.96). 31 sections have no train queries.

## Known issues and limitations

1. **Paraphrase twins across splits (major).** Questions were generated as pairs sharing one answer, and 3,796
   pairs straddle train/test. 65 % of test queries (3,924) and 52 % of dev queries have a twin with the same
   answer and gold section on the training side. Fine-tuned retrievers are therefore largely tested on rewordings
   of training questions. The evaluation policy therefore uses `test_primary` and `dev_selection` (above).
   Answer groups use identical normalized answers within a domain. Short generic answers ("Cash", "Interest
   Expense") group unrelated questions: 2 finance groups span more than one gold section. Paraphrases with
   different answers are missed. "Twin-free" therefore means no detected overlap under these rules.
   `test_primary` is smaller, has a different domain mix (finance 17 % vs 20 %) and longer answers (median 37 vs
   28 words) than the full split. Report per-domain counts with every aggregate.
2. **Page-cut section boundaries.** In finance (43 rows) and law (13 rows) a row starts with the tail of the
   previous section, so some questions carry a gold title about a different topic (law `2.9 Litigation
   Alternatives` holds the Appeals text). 1,098 queries point to such rows.
   - Text, IDs and labels are kept as published, and flagged queries stay in every selection.
   - Results are broken down by `boundary_misaligned` of the gold section within finance and law, using the same
     frozen predictions and candidate corpus. In `test_primary`:
     - finance: 138 flagged, 214 unflagged
     - law: 51 flagged, 242 unflagged
   - The breakdown shows an association, not an effect. Fixing boundaries would need a separately versioned
     corpus and a label review.
3. **Shallow, partial hierarchy.** No chapter rows exist, so all chapter titles are unknown. Depth is 2 for most
   books, 1 for education, 2–3 for finance. Finance has 10 numbering gaps.
4. **Ambiguous labels.** In a first-pass audit of 120 development queries, 87.5 % of gold labels were the single
   correct section and 12.5 % were ambiguous (another section also answers). Finance had 40 % ambiguous, because
   its worked examples repeat. No wrong or unsupported labels were found. The audit is provisional until
   human-verified (`results/label_audit/`).
5. **Synthetic queries and answers.** Some answers are template residue ("$XXX,XXX + $10,000") or "No answer"
   (22). About 9 % of sampled queries are underspecified ("the educator", "this activity").
6. **Boilerplate.** Finance keeps PDF page markers (`Page | N`) and running headers in all 86 rows. Law repeats
   an OpenStax footer.
7. **Leakage detection limits.** Near-duplicates are lexical (TF-IDF ≥ 0.85). Answer twins catch paraphrases
   with identical answers only. Paraphrases with different answers would be missed.

## Reproduction

```bash
python scripts/download_searchtome.py
python scripts/audit_searchtome.py --domain all
python scripts/build_processed.py
python scripts/label_audit.py sample        # then annotate -> results/label_audit/annotations.csv
python scripts/label_audit.py summarize
jupyter nbconvert --to notebook --execute --inplace notebooks/01_searchtome_eda.ipynb
pytest                                      # includes data tests on the built tables
```
