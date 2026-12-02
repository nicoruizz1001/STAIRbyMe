"""Minimal environment / scaffolding tests (roadmap 1.10)."""

import numpy as np
import pytest

from adaptive_stair.data.download import compare_with_expected
from adaptive_stair.utils.config import REPO_ROOT, deep_merge, load_config, load_yaml
from adaptive_stair.utils.seed import set_seed


def test_base_config_loads():
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["tracking"]["backend"] == "mlflow"


def test_deep_merge_does_not_mutate():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    out = deep_merge(base, {"a": {"b": 10}})
    assert out == {"a": {"b": 10, "c": 2}, "d": 3}
    assert base["a"]["b"] == 1


def test_data_config_pins_full_sha():
    st = load_yaml("configs/data.yaml")["searchtome"]
    assert len(st["revision"]) == 40
    assert set(st["expected_counts"]) == set(st["domains"])
    total_queries = sum(v["train"] + v["dev"] + v["test"] for v in st["expected_counts"].values())
    assert total_queries == 11466


def test_seed_reproducible_numpy_torch():
    torch = pytest.importorskip("torch")
    set_seed(123)
    a = (np.random.rand(5), torch.rand(5))
    set_seed(123)
    b = (np.random.rand(5), torch.rand(5))
    assert np.allclose(a[0], b[0]) and torch.equal(a[1], b[1])


def test_required_directories_exist():
    for d in ["src", "configs", "data", "tests", "notebooks", "experiments", "results", "reports", "app"]:
        assert (REPO_ROOT / d).is_dir(), d


def test_compare_with_expected_flags_mismatch():
    manifest = {"files": [{"path": "law/train.jsonl", "records": 5}, {"path": "law/test.jsonl", "records": 7}]}
    assert compare_with_expected(manifest, {"law": {"train": 5, "test": 7}}) == []
    assert compare_with_expected(manifest, {"law": {"train": 6}}) == ["law/train.jsonl: expected 6, got 5"]


@pytest.mark.gpu
def test_cuda_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x = torch.ones(2, device="cuda")
    assert x.sum().item() == 2
