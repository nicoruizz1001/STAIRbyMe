"""Download SearchTome at a pinned Hugging Face revision and write a hash manifest (roadmap 2.1)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..utils.config import REPO_ROOT


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_jsonl_records(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def download_searchtome(data_cfg: dict[str, Any], force: bool = False) -> Path:
    """Fetch the pinned snapshot into ``local_dir`` and write ``data/raw/MANIFEST.json``.

    Returns the path of the manifest.
    """
    from huggingface_hub import HfApi, snapshot_download

    st = data_cfg["searchtome"]
    revision = st["revision"]
    if len(revision) != 40:
        raise ValueError(f"revision must be a full 40-char commit SHA for reproducibility, got {revision!r}")

    local_dir = REPO_ROOT / st["local_dir"]
    snapshot_download(
        repo_id=st["repo_id"],
        repo_type=st["repo_type"],
        revision=revision,
        local_dir=local_dir,
        force_download=force,
    )

    info = HfApi().dataset_info(st["repo_id"], revision=revision)
    files = []
    for p in sorted(local_dir.rglob("*")):
        if not p.is_file() or ".cache" in p.parts:
            continue
        rel = p.relative_to(local_dir).as_posix()
        entry: dict[str, Any] = {"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        if p.suffix == ".jsonl":
            entry["records"] = count_jsonl_records(p)
        files.append(entry)

    manifest = {
        "dataset": st["repo_id"],
        "requested_revision": revision,
        "resolved_revision": info.sha,
        "last_modified": info.last_modified.isoformat() if info.last_modified else None,
        "license": st.get("license"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "local_dir": st["local_dir"],
        "files": files,
    }
    if manifest["resolved_revision"] != revision:
        raise RuntimeError(f"Resolved revision {info.sha} != pinned {revision}")

    manifest_path = REPO_ROOT / "data" / "raw" / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def compare_with_expected(manifest: dict[str, Any], expected: dict[str, dict[str, int]]) -> list[str]:
    """Return human-readable mismatches between manifest record counts and expected counts."""
    counts = {f["path"]: f.get("records") for f in manifest["files"]}
    problems = []
    for domain, exp in expected.items():
        for split, n in exp.items():
            path = f"{domain}/{split}.jsonl"
            got = counts.get(path)
            if got != n:
                problems.append(f"{path}: expected {n}, got {got}")
    return problems
