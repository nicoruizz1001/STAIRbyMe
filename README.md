# Adaptive-STAIR

**Structure-aware retrieval & reliability benchmark.** This project reimplements the core
[STAIR](https://arxiv.org/html/2609.03874v1) method (a generative retriever that outputs ToC section
titles), compares it with lexical, dense, zero-shot and DSI baselines, and extends it with a
**learned hybrid ranker** and a **calibrated abstention** model.

> Status: **Phase 1 complete (setup and protocol); Phase 2 started (data pinned).** No results yet.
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
```
This downloads [`meghanadh/SearchTome`](https://huggingface.co/datasets/meghanadh/SearchTome) at the commit
pinned in `configs/data.yaml` and writes `data/raw/MANIFEST.json` with SHA-256 hashes and record counts.

## Experiment tracking
Runs are logged to a local MLflow store (`./mlruns`). To browse them: `mlflow ui --backend-store-uri mlruns`.

## Attribution and licenses
- Code: MIT (see `LICENSE`).
- SearchTome: CC BY-SA 4.0. Its corpora come from open textbooks; see the dataset card for per-book attribution.
- STAIR method: Kumar et al., *STAIR: STructure Aware Information Retriever* (2026).
