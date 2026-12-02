"""Thin MLflow wrapper so every run records config, git commit, seed and data revision."""

from __future__ import annotations

import subprocess
from contextlib import contextmanager
from typing import Any, Iterator

from .config import REPO_ROOT


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


@contextmanager
def start_run(cfg: dict[str, Any], run_name: str, tags: dict[str, str] | None = None) -> Iterator[Any]:
    """Context manager around ``mlflow.start_run`` that logs the flattened config and provenance."""
    import mlflow

    uri = cfg["tracking"]["tracking_uri"]
    if "://" not in uri:
        uri = (REPO_ROOT / uri).resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["tracking"]["experiment_name"])
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"git_commit": git_commit(), "seed": str(cfg.get("seed")), **(tags or {})})
        params = {k: str(v)[:500] for k, v in _flatten(cfg).items()}
        mlflow.log_params(params)
        mlflow.log_dict(cfg, "config.json")
        yield run
