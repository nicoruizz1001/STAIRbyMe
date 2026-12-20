# Adaptive-STAIR

**Structure-aware retrieval & reliability benchmark.** This project reimplements the core
[STAIR](https://arxiv.org/html/2609.03874v1) method (a generative retriever that outputs ToC section
titles), compares it with lexical, dense, zero-shot and DSI baselines, and extends it with a
**learned hybrid ranker** and a **calibrated abstention** model.

> Status: **Phases 1–3 complete**: data pipeline, evaluation harness, and five tuned baselines on dev. **Phase 4 code
> complete and tested**: DSI, STAIR-flat and full STAIR fine-tuning with trie-constrained decoding. Its training runs are in
> progress (`scripts/run_phase4.sh`).
> **Phase 5 code complete and tested**: ablations and low-data runs are queued behind Phase 4 (`scripts/run_phase5.sh`).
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
src/adaptive_stair/   library code: data/, retrievers/, eval/, llm/ (prompts, ToC text, trie), training/, utils/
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

Load queries with `adaptive_stair.data.processed.load_selection(processed_dir, name)`, using one of the four
selections of the evaluation policy (`docs/experiment_protocol.md` §4.1):

| Selection | Rows | Use |
|---|---|---|
| `train_eligible` | 4,350 | all SearchTome training (train minus the 55 near-duplicates of test queries) |
| `dev_selection` | 482 | early stopping, hyper-parameters, RRF tuning, thresholds, H3a comparator choice |
| `test_primary` | 2,031 | primary H1–H3b results: test queries with no detected overlap with train/dev |
| `test_official` | 6,005 | secondary, paper-comparable results on the full official test split |

Both test selections raise unless `allow_test=True`, and are run once on the frozen models. `test_primary` is not
`test_clean`: the latter is a wording-only audit flag that still contains paraphrase twins. Predicates, per-domain
counts and query-ID fingerprints are in `data/processed/MANIFEST.json`. `load_queries` still returns whole
splits.

**Read [`docs/dataset_card.md`](docs/dataset_card.md) before using the data.** The main known issue is that
65 % of test queries have a paraphrase twin (same answer, same gold section) in train or dev, hence the
`test_primary` / `test_official` split above. EDA:
`notebooks/01_searchtome_eda.ipynb` (figures in `results/figures/eda/`). Label audit: rubric
`docs/label_audit_rubric.md`, results in `results/label_audit/`. The first pass was done by an LLM and awaits
human verification.

## Retrieval baselines (Phase 3)
```bash
python scripts/run_baselines.py                          # tune on dev_selection, evaluate, write results/phase3/
python scripts/run_baselines.py --models bm25_section    # one model
python scripts/run_baselines.py --models zero_shot_llm --limit 5   # smoke run, nothing saved
```
Every retriever implements one interface (`adaptive_stair.retrievers.base.Retriever`) and returns canonical section
IDs for the query's own domain. Metrics and conventions are in `adaptive_stair.eval.metrics`, and timing and memory in
`adaptive_stair.eval.runner`. Outputs: `results/phase3/dev_summary.md` (table), `tuning/` (every grid point),
`selected_params.json`, `<model>/dev_predictions.parquet` (per query) and `figures/`. These are **dev** results.
Method details: [`docs/retrieval_methods.md`](docs/retrieval_methods.md).

## Generative retrievers (Phase 4)
```bash
python scripts/overfit_test.py --model m8_stair                 # 4.5 sanity check (0.5B, ~2 min)
python scripts/train_generative.py --model m8_stair [--resume]  # LoRA fine-tune, early stopping on dev
python scripts/eval_generative.py --model m8_stair [--unconstrained]
bash scripts/run_phase4.sh                                      # M5 + train/eval M8, M7, M6 (hours; resumable)
```
M6 (DSI), M7 (STAIR without hierarchy) and M8 (full STAIR) share everything except the prompt's corpus structure and
the identifier they generate (`configs/generative.yaml`). Adapters are written to `experiments/phase4/` (git-ignored).
Curves and dev predictions go to `results/phase4/`, and the combined dev table to `results/dev_comparison.md`.

## Ablations and data efficiency (Phase 5)
```bash
bash scripts/run_phase5.sh                                      # waits for Phase 4, then 16 runs (days; resumable)
python scripts/run_ablation.py --list                           # queue status
python scripts/analyze_ablations.py                             # tables and figures from the finished runs
```
Variants are in `configs/ablations.yaml`; the design, predictions and confounders, fixed before any run, are in
[`docs/ablation_design.md`](docs/ablation_design.md). Results go to `results/phase5/summary.md` (dev only).

**On Google Colab** (A100 or L4): open
[`notebooks/02_phase5_colab.ipynb`](https://colab.research.google.com/github/nicoruizz1001/STAIRbyMe/blob/phase3-4-retrieval/notebooks/02_phase5_colab.ipynb).
It trains the Phase 4 models and then the same queue, keeps checkpoints on Google Drive and continues after a disconnect (`scripts/colab_queue.py`).

**While training on the laptop:** `progress.bat` shows progress and time left, and
`python scripts/gpu_throttle.py --target 70` limits average GPU use.

## Phase 6 development pilot

The [methods and commands](docs/hybrid_design.md) cover M9 rank fusion, candidate pools, two five-fold
designs and exploratory logistic and XGBoost chunk rankers. See the [dev results](results/phase6/summary.md).
The registered M10 ranker still needs out-of-fold M8 predictions.

## Experiment tracking
Runs are logged to a local MLflow store (`./mlruns`). To browse them: `mlflow ui --backend-store-uri mlruns`.

## Attribution and licenses
- Code: MIT (see `LICENSE`).
- SearchTome: CC BY-SA 4.0. Its corpora come from open textbooks; see the dataset card for per-book attribution.
- STAIR method: Kumar et al., *STAIR: STructure Aware Information Retriever* (2026).
