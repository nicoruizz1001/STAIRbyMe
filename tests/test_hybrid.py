"""Phase 6 data boundaries, rank fusion and supervised feature checks."""
import pandas as pd
import pytest

from adaptive_stair.hybrid import align, candidates, features, ranking, rrf
from adaptive_stair.training.folds import build_folds


def questions():
    return pd.DataFrame([
        {"query_uid": f"soil/train/{i}", "query": f"term{i} content", "domain": "soil",
         "gold_section_id": f"soil/{i // 2}", "query_key": f"key{i}", "answer_group": f"g{i}",
         "use_for_development": True, "split": "train"} for i in range(20)])


def test_families_are_transitive_and_order_independent():
    q = questions()
    q.loc[1, "answer_group"] = q.loc[0, "answer_group"]
    q.loc[2, "query_key"] = q.loc[1, "query_key"]
    f = build_folds(q, 5, 42, .85)
    pd.testing.assert_frame_equal(f, build_folds(q.sample(frac=1, random_state=8), 5, 42, .85))
    for kind in ("section", "family"):
        assert set(f[kind]) == set(range(5))
        assert f.loc[f.query_uid.isin(q.query_uid[:3]), kind].nunique() == 1
    assert f.groupby("gold_section_id").section.nunique().max() == 1
    assert (f.section_support == 0).all()
    assert f.family_support.gt(0).any()


@pytest.mark.parametrize("col,value", [("split", "dev"), ("use_for_development", False),
                                       ("query_uid", "soil/train/1")])
def test_folds_refuse_noneligible_or_duplicate_queries(col, value):
    q = questions()
    q.loc[0, col] = value
    with pytest.raises(ValueError):
        build_folds(q, 5, 42, .85)


def test_alignment_rejects_wrong_gold_missing_duplicate_and_foreign_sections():
    q = questions().iloc[:2]
    p = q[["query_uid", "domain", "gold_section_id"]].assign(ranked_ids=[["soil/0"], ["soil/1"]],
                                                           scores=[[.5], [.6]])
    ids = {"soil/0", "soil/1", "other/1"}
    assert align(q, p.iloc[::-1], ids).query_uid.tolist() == q.query_uid.tolist()
    for bad in [p.assign(gold_section_id="soil/1"), p.iloc[:1], pd.concat([p, p]),
                p.assign(ranked_ids=[["other/1"], ["soil/1"]]),
                p.assign(scores=[[float("nan")], [.6]])]:
        with pytest.raises(ValueError):
            align(q, bad, ids)


def test_fusion_counts_a_candidate_once_per_source_and_keeps_ties_deterministic():
    pool = candidates({"a": (["s/2", "s/2", "s/1"], [8, 7, 6]),
                       "b": (["s/1", "s/2"], [2, 1])}, depth=2)
    ids, scores = ranking(rrf(pool, 60), 10)
    assert ids == ["s/1", "s/2"]
    assert scores == pytest.approx([1/61 + 1/62] * 2)
    assert ranking(rrf({}, 60), 10) == ([], [])
    assert ranking({"s/1": .2, "s/2": .3}, 1) == (["s/2"], [.3])


def test_features_exclude_gold_and_keep_missing_sources_distinct():
    pool = candidates({"a": (["s/1", "s/2"], [3, 1]), "b": (["s/1"], [0])}, depth=10)
    x = features("soil horizons", pool, {"s/1": ("Soil", 2), "s/2": ("Water", 2)}, ["a", "b"])
    assert x["s/1"]["b_present"] == 1 and x["s/2"]["b_present"] == 0
    assert x["s/1"]["agreement"] == 2
    assert x["s/2"]["a_gap"] == 2
    assert x["s/1"]["title_overlap"] == .5
    assert all("gold" not in k and "label" not in k for k in x["s/1"])


def test_preserve_previously_detected_train_pairs_even_when_idf_changes():
    q = questions()
    pairs = pd.DataFrame({"uid_a": ["soil/train/0", "unselected"],
                          "uid_b": ["soil/train/8", "soil/train/5"]})
    out = build_folds(q, 5, 42, .85, pairs).set_index("query_uid")
    assert len(out) == len(q)
    for column in ("family_id", "section", "family"):
        assert out.at["soil/train/0", column] == out.at["soil/train/8", column]


def test_supervised_pilots_replay_and_never_force_in_the_gold(tmp_path, monkeypatch):
    import json
    import numpy as np
    from adaptive_stair.chunk_ranker import ChunkRanker
    from adaptive_stair.utils.config import REPO_ROOT, load_yaml
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import run_hybrid as script

    cfg = load_yaml("configs/hybrid.yaml")
    names = cfg["pools"]["chunk_pair"]
    q = questions()
    q.loc[0, "gold_section_id"] = "soil/99"
    frames = {k: q.assign(ranked_ids=[["soil/0", "soil/1"]] * len(q),
                          scores=[[.9, .6]] * len(q)) for k in names}
    headings = {"soil/0": ("soil", 2), "soil/1": ("water", 2)}
    ordered, x = script.build_pool(q, frames, names, cfg, headings)
    assert ordered.iloc[0]["pool_hit@10"] == 0 and len(ordered) == len(q)
    assert "soil/99" not in set(x.section_id)
    monkeypatch.setattr(script, "OUT", tmp_path)
    dev = x.assign(query_uid="dev/" + x.query_uid)
    with pytest.raises(ValueError, match="overlap"):
        script.fit_pilots(x, x, cfg, 42)
    scores = script.fit_pilots(x, dev, cfg, 42)
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"config": cfg, "train": {"inputs": {"sources": {}}}}))
    pool = candidates({name: (["soil/0", "soil/1"], [.9, .6]) for name in names}, 10)
    for name, predicted in scores.items():
        loaded = ChunkRanker(tmp_path, name)
        loaded.headings = headings
        result = loaded.score_pool(q.iloc[0]["query"], pool)
        np.testing.assert_allclose([result[k] for k in pool], predicted[:2], atol=1e-6)


def test_c8_includes_both_domains_and_hierarchy_only(tmp_path, monkeypatch):
    from adaptive_stair.utils.config import REPO_ROOT
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import analyze_ablations

    for suffix in ("", "_unconstrained"):
        out = tmp_path / "phase4/eval" / ("m8_stair" + suffix) / "seed42"
        out.mkdir(parents=True)
        pd.DataFrame({"query_uid": ["a", "b"], "gold_section_id": ["education/1", "law/1.2"],
                      "domain": ["education", "law"], "recall@1": [1., 0.]}).to_parquet(
                          out / "dev_predictions.parquet")
    rows = analyze_ablations.comparison_table({}, tmp_path, ["education", "law"])
    assert rows.id.tolist() == ["C8", "C8"] and rows.n_queries.tolist() == [2, 1]
