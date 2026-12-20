"""Build train-only rankings for the frozen chunk retrievers, without loading an M8 adapter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from adaptive_stair.data.processed import load_documents, load_selection, selection_fingerprint
from adaptive_stair.eval.runner import run_retriever
from adaptive_stair.retrievers.registry import build_retriever
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.tracking import start_run


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_inputs(processed, queries, depth):
    selected = json.loads((REPO_ROOT / "results/phase3/selected_params.json").read_text())
    sources = {m: selected[m] for m in ("bm25_chunk", "dense_chunk")}
    code = REPO_ROOT / "src/adaptive_stair/retrievers"
    return {"depth": depth, "sources": sources, "uids": selection_fingerprint(queries.query_uid),
            "text": hashlib.sha256(queries[["query_uid", "domain", "query", "gold_section_id"]]
                                   .sort_values("query_uid").to_json(orient="records").encode()).hexdigest(),
            "documents": digest(processed / "documents.parquet"),
            "code": {p.name: digest(p) for p in sorted(code.glob("*.py"))}}


def main():
    cfg = load_config()
    processed = REPO_ROOT / cfg["paths"]["data_processed"]
    output = REPO_ROOT / "experiments/phase6/train"
    output.mkdir(parents=True, exist_ok=True)
    docs = load_documents(processed)
    queries = load_selection(processed, "train_eligible")
    depth = load_yaml("configs/hybrid.yaml")["depth"]
    inputs = train_inputs(processed, queries, depth)
    manifest = {"inputs": inputs, "files": {}}
    with start_run({**cfg, "train_retrieval": inputs}, "phase6-train-rankings", {"phase": "6"}):
        for name, spec in inputs["sources"].items():
            print(f"Building {name}", flush=True)
            retriever = build_retriever(spec["kind"], spec["params"]).fit(docs)
            if retriever.name != name or retriever.stats.details.get("windows_over_max_length", 0):
                raise ValueError(f"Unexpected retriever or truncated input for {name}")
            predictions, _ = run_retriever(retriever, queries, depth=depth, warmup=0)
            path = output / f"{name}.parquet"
            predictions.drop(columns=["latency_ms", "extra"]).to_parquet(path, index=False)
            manifest["files"][name] = digest(path)
            print(f"Saved {len(predictions)} rankings for {name}", flush=True)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
