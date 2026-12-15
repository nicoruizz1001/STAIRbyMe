"""Phase 5: variant configs, nested subsets, shuffled hierarchy and paired comparisons (roadmap 5.3-5.9)."""

import sys

import numpy as np
import pandas as pd
import pytest

from adaptive_stair.data.processed import load_selection, load_toc
from adaptive_stair.eval.compare import bootstrap_macro, compare, mcnemar_exact, paired_differences
from adaptive_stair.llm.targets import build_scheme
from adaptive_stair.llm.toc_text import build_domain_tocs
from adaptive_stair.training.ablation import (nested_order, prepare_inputs, question_subset, shuffle_hierarchy,
                                              variant_config)
from adaptive_stair.utils.config import REPO_ROOT, load_yaml

PROCESSED = REPO_ROOT / "data" / "processed"
needs_data = pytest.mark.skipif(not (PROCESSED / "toc.parquet").exists(), reason="processed data not built")


def _questions(sizes: dict[str, int]) -> pd.DataFrame:
    rows = [(f"{s}#{i}", s.split("/")[0], s) for s, n in sizes.items() for i in range(n)]
    return pd.DataFrame(rows, columns=["query_uid", "domain", "gold_section_id"])


def test_variant_config_changes_only_the_listed_factor():
    base, ablations = load_yaml("configs/generative.yaml"), load_yaml("configs/ablations.yaml")
    cfg = variant_config(base, ablations, "m8_no_passages")
    assert cfg["train"] == {**base["train"], "include_passages": False}
    assert cfg["models"] == {"m8_no_passages": base["models"]["m8_stair"]}
    assert {k: v for k, v in cfg.items() if k not in ("train", "models")} == \
           {k: v for k, v in base.items() if k not in ("train", "models")}
    assert base["train"]["include_passages"] is True                       # the base config is not mutated
    for name in ("m6_dsi", "m7_flat", "m8_stair"):                         # extra seeds repeat Phase 4 exactly
        repeated = variant_config(base, ablations, name)
        assert repeated["models"][name] == base["models"][name] and repeated["train"] == base["train"]
    with pytest.raises(ValueError):
        variant_config(base, {"variants": {"x": {"prompt_style": "no_toc", "target_scheme": "dsi", "typo": 1}}}, "x")


def test_queue_names_known_variants_once():
    ablations = load_yaml("configs/ablations.yaml")
    queue = [(v, b["seed"]) for b in ablations["queue"] for v in b["variants"]]
    assert len(queue) == len(set(queue)) and {v for v, _ in queue} == set(ablations["variants"])


def test_subsets_are_nested_cover_sections_first_and_ignore_row_order():
    queries = _questions({"a/1": 30, "a/2": 8, "a/3": 2, "b/1": 10, "b/2": 10})
    subsets = {f: set(question_subset(queries, f, 1)["query_uid"]) for f in (0.1, 0.25, 0.5, 1.0)}
    assert subsets[0.1] < subsets[0.25] < subsets[0.5] < subsets[1.0] == set(queries["query_uid"])
    ten = question_subset(queries, 0.1, 1)
    assert ten.groupby("domain").size().to_dict() == {"a": 4, "b": 2}      # domain shares are kept
    assert ten["gold_section_id"].nunique() == 5                           # every section fits, so every one is covered
    shuffled = queries.sample(frac=1, random_state=0)
    assert set(question_subset(shuffled, 0.25, 1)["query_uid"]) == subsets[0.25]
    assert subsets[0.25] != set(question_subset(queries, 0.25, 2)["query_uid"])
    assert sorted(nested_order(queries, 1)[queries["domain"] == "a"]) == list(range(40))


@needs_data
def test_real_subsets_are_nested_and_train_only():
    train = load_selection(PROCESSED, "train_eligible")
    previous: set = set()
    for fraction in (0.1, 0.25, 0.5):
        subset = question_subset(train, fraction, 42)
        uids = set(subset["query_uid"])
        assert previous < uids and set(subset["split"]) == {"train"}
        assert abs(len(subset) - fraction * len(train)) <= 3
        previous = uids


@needs_data
def test_shuffled_hierarchy_keeps_tree_numbers_and_headings():
    toc = load_toc(PROCESSED)
    before = toc.copy(deep=True)
    shuffled = shuffle_hierarchy(toc, 42)
    assert [list(c) for c in toc["children"]] == [list(c) for c in before["children"]]         # input untouched
    real, fake = build_domain_tocs(toc), build_domain_tocs(shuffled)
    for domain, r in real.items():
        f = fake[domain]
        def numbers(t):
            return [x.split(maxsplit=1)[0] for x in t.leaf_titles]
        assert numbers(f) == numbers(r)                                    # same slots in the same order
        assert sorted(f.leaf_ids) == sorted(r.leaf_ids) and f.leaf_ids != r.leaf_ids
        assert dict(zip(f.leaf_ids, f.leaf_headings)) == dict(zip(r.leaf_ids, r.leaf_headings))   # ID keeps its heading
        strip = [line for line in r.lines_hierarchical if "leaf " not in line]
        assert [line for line in f.lines_hierarchical if "leaf " not in line] == strip            # same ancestors
        indent = [len(x) - len(x.lstrip()) for x in r.lines_hierarchical]
        assert [len(x) - len(x.lstrip()) for x in f.lines_hierarchical] == indent
    # every identifier is parsed back to the section whose heading it carries
    scheme = build_scheme("title", fake)
    for domain, f in fake.items():
        parser = scheme.parser(f)
        for section in f.leaf_ids:
            parsed = parser.parse(scheme.target(section))
            assert (parsed.section_id, parsed.match) == (section, "title")


@needs_data
def test_prepare_inputs_is_a_no_op_for_plain_variants():
    ablations = load_yaml("configs/ablations.yaml")
    toc, train = load_toc(PROCESSED), load_selection(PROCESSED, "train_eligible")
    same_toc, same_train = prepare_inputs(ablations["variants"]["m8_stair"], ablations, toc, train)
    assert same_toc is toc and same_train is train


def _run(values: dict[str, list[float]]) -> pd.DataFrame:
    rows = [(f"{d}{i}", d, f"{d}/{i // 2}", v) for d, vs in values.items() for i, v in enumerate(vs)]
    return pd.DataFrame(rows, columns=["query_uid", "domain", "gold_section_id", "recall@1"])


def test_compare_is_macro_and_pairs_by_query():
    a, b = _run({"x": [1, 1, 1, 1], "y": [1, 0]}), _run({"x": [0, 1, 1, 0], "y": [1, 0]})
    out = compare([a.sample(frac=1, random_state=3)], [b], n_resamples=2000)
    assert out["a"] == 0.75 and out["b"] == 0.5 and out["diff"] == 0.25    # macro, not 2/6
    assert out["ci_low"] <= 0.25 <= out["ci_high"]
    assert compare([a, b], [b, b], n_resamples=100)["diff"] == 0.125       # averaged over paired seeds
    with pytest.raises(ValueError):
        paired_differences([a], [b.assign(query_uid=b["query_uid"] + "z")])


def test_bootstrap_matches_the_normal_approximation_and_clusters_widen_it():
    rng = np.random.default_rng(0)
    values = np.repeat(rng.integers(0, 2, 200), 2).astype(float)           # two identical queries per section
    diff = _run({"x": list(values)}).rename(columns={"recall@1": "diff"})
    plain, cluster = bootstrap_macro(diff, 4000), bootstrap_macro(diff, 4000, cluster=True)
    assert plain.std() == pytest.approx(values.std() / np.sqrt(400), rel=0.06)
    assert cluster.std() == pytest.approx(plain.std() * np.sqrt(2), rel=0.08)


def test_mcnemar_exact():
    a, b = pd.Series([1] * 6 + [0] * 4), pd.Series([0] * 6 + [0] * 4)
    assert mcnemar_exact(a, b) == {"only_a": 6, "only_b": 0, "p": pytest.approx(2 * 0.5 ** 6)}
    assert mcnemar_exact(a, a)["p"] == 1.0


def test_analysis_runs_on_partial_and_complete_results(tmp_path, monkeypatch):
    import json
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import analyze_ablations as script

    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    script.main()                                                          # nothing finished yet
    assert "Finished runs: 0 of 19" in (tmp_path / "results/phase5/summary.md").read_text(encoding="utf-8")
    rng = np.random.default_rng(0)
    domains = ["education", "finance", "law", "medicine", "natural_sciences", "social_sciences"]
    for variant, seed in script.expected_runs(load_yaml("configs/ablations.yaml")):
        core = seed == 42 and variant in ("m6_dsi", "m7_flat", "m8_stair")
        out = tmp_path / "results" / ("phase4" if core else "phase5/runs") / variant / f"seed{seed}"
        out.mkdir(parents=True)
        frame = _run({d: list(rng.integers(0, 2, 20).astype(float)) for d in domains})
        frame.assign(**{m: frame["recall@1"] for m in ("recall@3", "mrr@10", "ndcg@3")}).to_parquet(
            out / "dev_predictions_best_epoch.parquet")
        (out / "training_summary.json").write_text(json.dumps(
            {"best_epoch": 2, "epochs_run": 4, "steps_per_epoch": 10, "n_question_examples": 100,
             "n_passage_examples": 50, "history": [{"train_tokens": 5}]}))
    (tmp_path / "results/phase5/runs/m8_shuffled/seed42/training_summary.json").unlink()      # still training
    script.main()
    text = (tmp_path / "results/phase5/summary.md").read_text(encoding="utf-8")
    table = pd.read_csv(tmp_path / "results/phase5/comparisons.csv")
    assert "Finished runs: 18 of 19" in text and "Pending: m8_shuffled seed42" in text
    assert set(table["id"]) == {"C1", "C2", "C3", "C4", "C5", "C6"}        # C7 waits for its run
    assert table.loc[table["id"] == "C1", "n_seeds"].tolist() == [3, 3]
    assert "gap(10%) - gap(100%)" in text
    assert (tmp_path / "results/phase5/figures/learning_curve.png").exists()
