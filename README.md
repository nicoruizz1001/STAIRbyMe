# Adaptive-STAIR

**Structure-aware retrieval & reliability benchmark.** This project reimplements the core
[STAIR](https://arxiv.org/html/2609.03874v1) method (a generative retriever that outputs ToC section
titles), compares it with lexical, dense, zero-shot and DSI baselines, and extends it with a
**learned hybrid ranker** and a **calibrated abstention** model.

> Status: **Phases 1–2 complete** (data pipeline, EDA, label audit, dataset card). One open decision before Phase 3: the evaluation policy for paraphrase twins (protocol §4).
> All numbers in `docs/` are either from the original paper or planned targets.

## Research questions
1. Does hierarchy (ToC structure) improve generative section retrieval?
2. Does a learned hybrid (LTR over BM25 + dense + STAIR) beat its components and RRF?
3. Can a confidence classifier abstain reliably on unanswerable or likely-wrong queries?

Hypotheses, metrics, statistics and compute budget are pre-registered in
[`docs/experiment_protocol.md`](docs/experiment_protocol.md). The paper summary is in
[`docs/paper_summary.md`](docs/paper_summary.md).

## Model registry
| # | Model | Training |
|---|---|---|
| 01 | BM25-Chunk | none |
| 02 | BM25-Section | none |
| 03 | Dense-Chunk (MiniLM + FAISS) | pretrained |
| 04 | Dense-Section | pretrained |
| 05 | Zero-shot LLM ToC retrieval | pretrained |
| 06 | DSI | LoRA fine-tune |
| 07 | STAIR without hierarchy | LoRA fine-tune |
| 08 | Full STAIR | LoRA fine-tune |
| 09 | RRF hybrid | none |
| 10 | Adaptive STAIR (LightGBM/XGBoost LTR) | supervised LTR |
| 11 | Confidence classifier | logistic regression |

## Repository layout
```
src/adaptive_stair/   library code (data, retrievers, eval, training, utils)
configs/              YAML configs (base.yaml, data.yaml, per-experiment)
data/raw|processed/   downloaded / derived data (git-ignored; MANIFEST.json tracked)
scripts/              CLI entry points
tests/                pytest suite
notebooks/            EDA and analysis
experiments/          per-run outputs and checkpoints (git-ignored weights)
results/              metrics tables, figures, env report
reports/              written report
app/                  Streamlit demo (Phase 10)
docs/                 paper summary, experiment protocol
```

## Setup (Windows / Linux, Python 3.11)
```bash
py -3.11 -m venv .venv            # Linux: python3.11 -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt   # pulls torch 2.6.0 + CUDA 12.4 wheels
pip install -e .
python scripts/check_env.py       # GPU / seed / MLflow check -> results/env_report.json
pytest                            # minimal test suite
```

## Data
```bash
python scripts/download_searchtome.py
python scripts/audit_searchtome.py               # natural sciences development domain
python scripts/audit_searchtome.py --domain all  # verify the complete release
python scripts/build_processed.py                # IDs, ToC, parquet tables, validation, leakage audit
```
This downloads [`meghanadh/SearchTome`](https://huggingface.co/datasets/meghanadh/SearchTome) at the commit
pinned in `configs/data.yaml` and writes `data/raw/MANIFEST.json` with SHA-256 hashes and record counts.

The audit checks local file hashes against the manifest and validates required fields, corpus title
uniqueness, exact gold-title matches within each domain, and split-local query IDs. At the pinned
revision, all six domains passed with 413 corpus records and 11,466 queries (4,405 train, 1,056 dev,
6,005 test). Natural sciences has 34 corpus records and 435 train, 94 dev, and 579 test queries.

Each domain comes from one textbook. Corpus rows carry `title` and `content`. Query rows carry
`query_id`, `query`, `gold_doc_title`, and a synthetic `answer`. The release provides numbered
headings but has no explicit parent IDs or complete table of contents. For example, the natural
sciences corpus includes `1.1 Soil texture` without a chapter 1 row.

`build_processed.py` writes to `data/processed/`:

| File | Rows | Content |
|---|---|---|
| `documents.parquet` | 413 | one row per section: `section_id` (`<domain>/<number>`, e.g. `finance/1.3.1`), parent, path, raw `content` and normalized `text`, query coverage, ToC flags |
| `queries.parquet` | 11,466 | `query_uid` (`<domain>/<split>/<id>`), `gold_section_id`, official split, leakage flags |
| `toc.parquet` | 487 | every ToC node, including book roots and the 68 inferred ancestors (`title=None`) |
| `query_duplicate_pairs.parquet` | 136 | exact and near-duplicate query pairs within each domain |

The hierarchy comes only from heading numbers. Ancestors with no corpus row are flagged as inferred, and
their titles are left unknown rather than invented. Validation, ToC and leakage reports are in
`results/data_audit/`, and `data/processed/MANIFEST.json` records the input revision and output hashes.

Load queries with `adaptive_stair.data.processed.load_queries`. It returns `train` and `dev` by default,
drops the 69 train/dev queries that duplicate a test query, and raises unless `allow_test=True` is
passed for the final evaluation. See `docs/experiment_protocol.md` §4 for the leakage decisions.

**Read [`docs/dataset_card.md`](docs/dataset_card.md) before using the data.** The main known issue is that
65 % of test queries have a paraphrase twin (same answer, same gold section) in train or dev. EDA:
`notebooks/01_searchtome_eda.ipynb` (figures in `results/figures/eda/`). Label audit: rubric
`docs/label_audit_rubric.md`, results in `results/label_audit/`. The first pass was done by an LLM and awaits
human verification.

## Experiment tracking
Runs are logged to a local MLflow store (`./mlruns`). To browse them: `mlflow ui --backend-store-uri mlruns`.

## Attribution and licenses
- Code: MIT (see `LICENSE`).
- SearchTome: CC BY-SA 4.0. Its corpora come from open textbooks; see the dataset card for per-book attribution.
- STAIR method: Kumar et al., *STAIR: STructure Aware Information Retriever* (2026).
