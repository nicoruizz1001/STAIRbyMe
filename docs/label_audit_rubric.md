# Label audit rubric (roadmap 2.12)

**Goal:** estimate how often SearchTome's single gold section (`gold_section_id`) is the right, and the
only right, answer. This bounds the best achievable Recall@1 and tells us how to read errors.

## Sample

- Scope: development queries only (`train` and `dev` with `use_for_development`). The official test split is
  never inspected (protocol §4).
- Stratified by domain × split: **15 train + 5 dev per domain = 120 queries**, seed 42
  (`scripts/label_audit.py sample`).
- Each row shows the query, the synthetic answer, the gold section's two best-matching sentences, and the
  strongest *competing* section (top TF-IDF match over query + answer, excluding gold) with its best sentences.
  `*_answer_support` is the share of the answer's content words found in that section. It is a hint only,
  never the label.

## Labels (exactly one per row)

| Label | Definition | Decision rule |
|---|---|---|
| `correct` | The gold section supports the answer, and no other section supports it equally well. | The gold evidence states or directly implies the answer. |
| `ambiguous` | The gold section supports the answer, **and** another section also fully supports it. | Put that section in `alt_section_id`. Partial or background mentions elsewhere do **not** count. |
| `wrong` | The gold section does not support the answer, and another section does. | Put the right section in `alt_section_id`. |
| `unsupported` | No section visibly supports the answer: hallucinated, or the needed content is missing from the release. | Check the gold section text beyond the snippet before using this label. |

**Secondary flag `underspecified`** (true/false, independent of the label): the query depends on context it
does not state, e.g. "the company", "step 2 of the activity", "the example above". Such queries may have a
correct gold section but cannot be answered from the query alone.

**Secondary flag `title_mismatch`** (true/false): the evidence is in the gold *row*, but before that row's
own heading, so it belongs to the previous section's topic. This happens because finance and law rows were
cut at page boundaries (`boundary_misaligned` in `documents.parquet`). The label is still judged against the
row, because the gold labels refer to rows, but a title-based retriever (STAIR) is asked to map the question
to a heading about a different topic. The sheet's `evidence_before_heading` column proposes this flag
automatically. The reviewer confirms it.

**`note`:** one short reason for every label other than `correct` and for every `underspecified=true`.

**`reviewer`:** who assigned the label. The first pass is `claude-first-pass`, an LLM review of the
evidence snippets and, where needed, the full section text. A human should confirm or override each row and
set `reviewer` to their name. `summary.json` lists every reviewer present, so an unverified first pass
stays visible as one.

## Procedure

1. `python scripts/label_audit.py sample` writes `results/label_audit/sample.csv` (annotation columns empty).
2. Fill `label`, `alt_section_id`, `underspecified`, `note`, `reviewer` and save the file as
   `results/label_audit/annotations.csv`.
3. `python scripts/label_audit.py summarize` checks the labels and writes `results/label_audit/summary.json`
   (rates with Wilson 95 % CIs, overall and per domain).

## How results are used

- The share of `correct` labels is an approximate ceiling on single-label Recall@1. It is reported next to
  the final results, never used to tune models.
- `ambiguous` and `wrong` rows feed the error-analysis categories in 9.10–9.11 ("model right, label wrong").
- No labels are changed in the benchmark. The official gold labels stay the evaluation target.
