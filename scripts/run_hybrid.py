"""Dev fusion, ranker training split audit and exploratory frozen-retriever baselines."""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRanker

from adaptive_stair.data.processed import load_documents, load_selection, selection_fingerprint
from adaptive_stair.eval.compare import bootstrap_macro
from adaptive_stair.eval.metrics import score_predictions, summarize
from adaptive_stair.eval.report import to_markdown
from adaptive_stair.hybrid import align, candidates, features, ranking, rrf
from adaptive_stair.training.folds import build_folds
from adaptive_stair.utils.config import REPO_ROOT, load_config, load_yaml
from adaptive_stair.utils.tracking import start_run
from prepare_hybrid_train import digest, train_inputs

RESULTS = REPO_ROOT / "results"
TRAIN = REPO_ROOT / "experiments/phase6/train"
OUT = RESULTS / "phase6"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources(cfg, processed, train, dev, ids):
    cache = read_json(TRAIN / "manifest.json")
    if cache["inputs"] != train_inputs(processed, train, cfg["depth"]):
        raise ValueError("Train inputs changed. Run prepare_hybrid_train.py again.")
    pilot = cfg["pools"][cfg["pilot_pool"]]
    if set(pilot) != {"bm25_chunk", "dense_chunk"}:
        raise ValueError("The pilot can use only frozen chunk sources")
    training, validation, hashes = {}, {}, {}
    for name in sorted({m for pool in cfg["pools"].values() for m in pool}):
        directory = (RESULTS / "phase4/eval/m8_stair/seed42" if name == "m8_stair"
                     else RESULTS / "phase3" / name)
        metadata = read_json(directory / "summary.json")
        if (metadata["selection"] != "dev_selection" or metadata["run"]["model"] != name
                or metadata["run"]["depth"] != cfg["depth"]):
            raise ValueError(f"Wrong dev source for {name}")
        if name == "m8_stair" and (not metadata["run"]["params"]["constrained"] or metadata["seed"] != 42):
            raise ValueError("Expected constrained seed 42 M8")
        path = directory / "dev_predictions.parquet"
        hashes[name] = digest(path)
        validation[name] = align(dev, pd.read_parquet(path), ids)
        if name in pilot:
            path = TRAIN / f"{name}.parquet"
            params = dict(cache["inputs"]["sources"][name]["params"])
            if name == "bm25_chunk":
                params.setdefault("chunk_stride", params["chunk_words"] // 2)
            if digest(path) != cache["files"][name] or params != metadata["run"]["params"]:
                raise ValueError(f"Train/dev source mismatch for {name}")
            training[name] = align(train, pd.read_parquet(path), ids)
    return training, validation, {"train": cache, "dev_sha256": hashes}


def load_oof(cfg, train, ids):
    """Out-of-fold M8 rankings of every training question, or None until all folds are finished."""
    oof = cfg["oof"]
    files = [REPO_ROOT / oof["results_dir"] / f"m8_oof_fold{k}" / "seed42" / "oof_predictions.parquet"
             for k in range(cfg["folds"])]
    if not all(f.with_name("oof_summary.json").exists() for f in files):
        return None, {}
    folds = pd.read_csv(REPO_ROOT / oof["folds_file"])
    parts, hashes = [], {}
    for k, path in enumerate(files):
        meta = read_json(path.with_name("oof_summary.json"))
        if not meta["run"]["params"]["constrained"] or meta["seed"] != 42 or meta["run"]["depth"] != cfg["depth"]:
            raise ValueError(f"fold {k}: expected constrained seed 42 M8 at depth {cfg['depth']}")
        frame = pd.read_parquet(path, columns=["query_uid", "domain", "gold_section_id", "ranked_ids", "scores"])
        if set(frame.query_uid) != set(folds.loc[folds[oof["design"]] == k, "query_uid"]):
            raise ValueError(f"fold {k}: predictions do not match the held-out questions in {oof['folds_file']}")
        parts.append(frame)
        hashes[f"m8_oof_fold{k}"] = digest(path)
    return align(train, pd.concat(parts, ignore_index=True), ids), hashes


def fit_m10(train, dev, cfg, seed):
    """M10: the XGBoost pilot's settings on the pool with M8, trained on out-of-fold M8 features."""
    if set(train.query_uid) & set(dev.query_uid):
        raise ValueError("train and dev queries overlap")
    train = train.sort_values(["query_uid", "section_id"]).reset_index(drop=True)
    columns = train.columns.drop(["query_uid", "section_id", "label"]).tolist()
    model = XGBRanker(random_state=seed, **cfg["xgb"])
    model.fit(train[columns], train.label, group=train.groupby("query_uid", sort=False).size().to_numpy())
    model.save_model(OUT / "m10_xgb.json")
    return model.predict(dev[columns])


def importance(path):
    """Gain per feature of a saved XGBoost ranker (descriptive only, not causal)."""
    model = XGBRanker()
    model.load_model(path)
    gain = model.get_booster().get_score(importance_type="gain")
    total = sum(gain.values())
    return {name: value / total for name, value in gain.items()}


def build_pool(queries, frames, names, cfg, headings):
    """Create features before attaching labels. Keep queries whose pool misses the gold."""
    predictions, rows = [], []
    streams = [frames[name].itertuples(index=False) for name in names]
    for query, *inputs in zip(queries.itertuples(index=False), *streams, strict=True):
        sources = {name: (p.ranked_ids, p.scores) for name, p in zip(names, inputs)}
        pool = candidates(sources, cfg["depth"])
        x = features(query.query, pool, headings, names)
        scores = rrf(pool, cfg["rrf_constant"])
        ranked, values = ranking(scores, cfg["depth"])
        pred = {"query_uid": query.query_uid, "domain": query.domain, "gold_section_id": query.gold_section_id,
                "ranked_ids": ranked, "scores": values, "pool_size": len(pool)}
        for k in (1, 3, 5, 10):
            pred[f"pool_hit@{k}"] = int(any(rank <= k for rank, _ in pool.get(query.gold_section_id, {}).values()))
        predictions.append(pred)
        for sid, vector in x.items():
            rows.append({"query_uid": query.query_uid, "section_id": sid,
                         "label": int(sid == query.gold_section_id), **vector})
    return pd.DataFrame(predictions), pd.DataFrame(rows)


def fit_pilots(train, dev, cfg, seed):
    """Fit two fixed baselines on train only. Each query is one contiguous XGBoost group."""
    if set(train.query_uid) & set(dev.query_uid):
        raise ValueError("train and dev queries overlap")
    train = train.sort_values(["query_uid", "section_id"]).reset_index(drop=True)
    columns = train.columns.drop(["query_uid", "section_id", "label"]).tolist()
    if {"gold_section_id", "query", "domain", "answer", "split"} & set(columns):
        raise ValueError("Unexpected metadata in training features")
    x, y = train[columns], train.label
    scaler = StandardScaler().fit(x)
    logit = LogisticRegression(C=cfg["logistic_c"], max_iter=1000).fit(scaler.transform(x), y)
    model = XGBRanker(random_state=seed, **cfg["xgb"])
    model.fit(x, y, group=train.groupby("query_uid", sort=False).size().to_numpy())
    model.save_model(OUT / "chunk_xgb.json")
    params = {"columns": columns, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
              "coef": logit.coef_[0].tolist(), "intercept": float(logit.intercept_[0])}
    (OUT / "chunk_logistic.json").write_text(json.dumps(params, indent=2))
    return {"chunk_logistic": logit.decision_function(scaler.transform(dev[columns])),
            "chunk_xgb": model.predict(dev[columns])}


def rerank(baseline, rows, scores, depth):
    out = baseline.copy()
    by_uid = {}
    for uid, frame in rows.assign(value=scores).groupby("query_uid"):
        by_uid[uid] = ranking(dict(zip(frame.section_id, frame.value)), depth)
    ranked = [by_uid.get(uid, ([], [])) for uid in out.query_uid]
    out["ranked_ids"] = [ids for ids, _ in ranked]
    out["scores"] = [values for _, values in ranked]
    return out


def audit_folds(train, dev, cfg, seed, pair_file):
    known = pd.read_parquet(pair_file, filters=[("split_a", "==", "train"), ("split_b", "==", "train")],
                            columns=["uid_a", "uid_b"])
    assignments = build_folds(train, cfg["folds"], seed, cfg["near_duplicate_cosine"], known)
    assignments.to_csv(OUT / "folds.csv", index=False)
    rows = []
    for mode in ("section", "family"):
        for fold, held in assignments.groupby(mode):
            rows.append({"scheme": mode, "fold": fold, "held": len(held),
                         "no train question for gold": int(held[f"{mode}_support"].eq(0).sum()),
                         **held.domain.value_counts().to_dict()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "fold_counts.csv", index=False)
    counts = table.groupby("scheme")[["held", "no train question for gold"]].sum()
    counts.loc["dev"] = [len(dev), (~dev.gold_section_id.isin(train.gold_section_id)).sum()]
    counts["share"] = counts["no train question for gold"] / counts.held
    return counts.reset_index()


def evaluate_run(name, frame, docs, reference):
    metrics = score_predictions(frame, docs)
    joined = frame.merge(metrics.drop(columns="domain"), on="query_uid", validate="one_to_one")
    joined.to_parquet(OUT / f"{name}.parquet", index=False)
    summary = summarize(metrics)
    macro = summary["macro"]
    diff = joined[["query_uid", "domain", "gold_section_id", "recall@1"]].copy()
    diff["diff"] = diff["recall@1"] - diff.query_uid.map(reference)
    bounds = np.percentile(bootstrap_macro(diff, cluster=True), [2.5, 97.5])
    row = {"model": name, **{m: macro[m] for m in ("recall@1", "recall@3", "recall@10", "mrr@10", "ndcg@3")},
           "micro R@1": summary["micro"]["recall@1"], "delta vs M1": diff.groupby("domain")["diff"].mean().mean(),
           "low": bounds[0], "high": bounds[1]}
    mlflow.log_metric(name + "_macro_recall_at_1", macro["recall@1"])
    return row, summary["per_domain"]


def main():
    base = load_config()
    cfg = load_yaml("configs/hybrid.yaml")
    processed = REPO_ROOT / base["paths"]["data_processed"]
    manifest = read_json(processed / "MANIFEST.json")
    train, dev = [load_selection(processed, role) for role in ("train_eligible", "dev_selection")]
    for frame, name in ((train, "train_eligible"), (dev, "dev_selection")):
        expected = manifest["evaluation_selections"]["selections"][name]
        if selection_fingerprint(frame.query_uid) != expected["query_uid_sha256"]:
            raise ValueError(f"Selection fingerprint mismatch for {name}")
    if set(train.query_uid) & set(dev.query_uid) or set(train.answer_group) & set(dev.answer_group):
        raise ValueError("Train/dev query or answer-family overlap")
    docs = load_documents(processed)
    headings = {r.section_id: (r.heading_text, r.depth) for r in docs.itertuples()}
    training, validation, hashes = load_sources(cfg, processed, train, dev, set(headings))
    OUT.mkdir(parents=True, exist_ok=True)
    with start_run({**base, "hybrid": cfg, "revision": manifest["source"]["revision"]},
                   "phase6-dev-fusion", {"phase": "6"}):
        folds = audit_folds(train, dev, cfg, base["seed"], processed / "query_duplicate_pairs.parquet")
        predictions, pools, dev_rows = {}, [], {}
        for name, sources in cfg["pools"].items():
            frame, rows = build_pool(dev, validation, sources, cfg, headings)
            predictions[name] = frame
            dev_rows[name] = rows
            if name == cfg["pilot_pool"]:
                pilot_rows = rows
            if name in (cfg["pilot_pool"], "m9"):
                rows.to_parquet(OUT / f"{name}_dev_features.parquet", index=False)
            pools.append({"pool": name, "mean size": frame.pool_size.mean(),
                          **{f"union@{k}": frame.groupby("domain")[f"pool_hit@{k}"].mean().mean()
                             for k in (1, 3, 5, 10)}, "gold present": int(frame["pool_hit@10"].sum())})
        pool_table = pd.DataFrame(pools)
        pool_table.to_csv(OUT / "pools.csv", index=False)
        pilot = cfg["pilot_pool"]
        train_pred, x = build_pool(train, training, cfg["pools"][pilot], cfg, headings)
        x.to_parquet(TRAIN / "chunk_features.parquet", index=False)
        for name, scores in fit_pilots(x, pilot_rows, cfg, base["seed"]).items():
            predictions[name] = rerank(predictions[pilot], pilot_rows, scores, cfg["depth"])
        oof_m8, oof_hashes = load_oof(cfg, train, set(headings))
        oof_rows = []
        if oof_m8 is not None:
            m10_pool = cfg["m10_pool"]
            m10_train, x10 = build_pool(train, {**training, "m8_stair": oof_m8}, cfg["pools"][m10_pool], cfg,
                                        headings)
            x10.to_parquet(TRAIN / "m10_features.parquet", index=False)
            scores = fit_m10(x10, dev_rows[m10_pool], cfg, base["seed"])
            predictions["m10_xgb"] = rerank(predictions[m10_pool], dev_rows[m10_pool], scores, cfg["depth"])
            oof_metrics = summarize(score_predictions(oof_m8, docs))
            oof_rows = [{"M8 rankings": "out-of-fold, train_eligible", "questions": len(oof_m8),
                         "macro R@1": oof_metrics["macro"]["recall@1"], "macro R@10": oof_metrics["macro"]["recall@10"],
                         "pool gold present": int(m10_train["pool_hit@10"].sum())},
                        {"M8 rankings": "full M8, dev_selection", "questions": len(dev),
                         "macro R@1": summarize(score_predictions(validation["m8_stair"], docs))["macro"]["recall@1"],
                         "macro R@10": summarize(score_predictions(validation["m8_stair"], docs))["macro"]["recall@10"],
                         "pool gold present": int(predictions[m10_pool]["pool_hit@10"].sum())}]
        gains = {name: importance(OUT / f"{name}.json") for name in ("chunk_xgb", "m10_xgb")
                 if name in predictions}
        gain_table = pd.DataFrame(gains).fillna(0.0).rename_axis("feature").reset_index()
        if not gain_table.empty:
            gain_table = gain_table.sort_values(gain_table.columns[-1], ascending=False)
            gain_table.to_csv(OUT / "feature_importance.csv", index=False)
        ref = validation["bm25_chunk"].set_index("query_uid")
        reference = ref.ranked_ids.str[0].eq(ref.gold_section_id).astype(float)
        metrics, details = [], []
        for name, frame in predictions.items():
            row, domains = evaluate_run(name, frame, docs, reference)
            metrics.append(row)
            details.extend({"model": name, "domain": d, **scores} for d, scores in domains.items())
        table = pd.DataFrame(metrics)
        table.to_csv(OUT / "metrics.csv", index=False)
        pd.DataFrame(details).to_csv(OUT / "by_domain.csv", index=False)
        hashes.update({"oof_sha256": oof_hashes, "config": cfg, "seed": base["seed"], "revision": manifest["source"]["revision"],
                       "folds_sha256": digest(OUT / "folds.csv"), "dev_uids": selection_fingerprint(dev.query_uid)})
        (OUT / "manifest.json").write_text(json.dumps(hashes, indent=2))
        counts = ", ".join(f"{k} {v}" for k, v in dev.groupby("domain").size().items())
        body = ["# Phase 6 development results", "",
                f"All {len(dev)} dev_selection queries are included ({counts}). "
                f"Training used {len(train)} train_eligible questions. No test scores are used.", "",
                "## Ranking quality", "",
                "Macro metrics give each book equal weight. The last three columns compare macro Recall@1 "
                f"with M1 ({reference.groupby(ref.domain).mean().mean():.4f}) using paired 95% section-cluster "
                "bootstrap intervals within books, conditional on these fitted models and this dev selection.", "",
                to_markdown(table, digits=4), "",
                "M9 fuses BM25-Section, Dense-Section and constrained M8 (seed 42). "
                "The pairs use BM25 and dense retrieval at the indicated granularity. "
                "The other three-source pool adds M8 to the chunk pair. "
                f"RRF uses equal weights and constant {cfg['rrf_constant']}. "
                "The two learned pilots use only frozen chunk sources. "
                + ("M10 (m10_xgb) reranks the chunk + M8 pool with the pilot's XGBoost settings, trained on "
                   "out-of-fold M8 rankings of the training questions (see below)." if oof_rows else
                   "M10 still requires out-of-fold M8 scores."), "",
                "## Candidate coverage", "",
                "Union@k is macro gold coverage before reranking, taking k from each source. "
                "Gold present counts individual questions at depth 10. The full union may exceed ten candidates.", "",
                to_markdown(pool_table, digits=4), "",
                f"The training chunk pool covered {int(train_pred['pool_hit@10'].sum())} of {len(train)} questions. "
                "Missing gold sections were never inserted.", "",
                "## Five-fold assignment audit", "",
                "Each training query is held out once per design. Support counts training questions "
                "for its gold section outside that fold. The dev reference uses all eligible training questions.", "",
                to_markdown(folds, digits=4), "",
                "The registered design holds out entire sections. The family sensitivity split holds out "
                "connected answer and wording groups. These are exposure checks only. No M8 fold accuracy "
                "is inferred. See [the method](../../docs/hybrid_design.md) for limitations.", ""]
        if oof_rows:
            body += ["## Out-of-fold M8 (M10 training input)", "",
                     f"Five M8 adapters, each trained without one fold of the {cfg['oof']['design']} split for "
                     f"{cfg['oof']['epochs']} epochs, rank their held-out questions. M10 is trained on these "
                     "rankings and applied to the full M8's dev rankings. Similar quality on both rows means "
                     "the ranker sees M8 scores like those it meets on dev.", "",
                     to_markdown(pd.DataFrame(oof_rows), digits=4), ""]
        if not gain_table.empty:
            body += ["## Feature importance (XGBoost gain share)", "",
                     "Descriptive only: gain is shared among correlated features and does not show causal effect.", "",
                     to_markdown(gain_table.head(15), digits=4), ""]
        (OUT / "summary.md").write_text("\n".join(body), encoding="utf-8")
        for file in ("manifest.json", "summary.md", "metrics.csv", "fold_counts.csv", "by_domain.csv",
                     "chunk_xgb.json", "chunk_logistic.json", "m10_xgb.json", "feature_importance.csv"):
            if (OUT / file).exists():
                mlflow.log_artifact(str(OUT / file))
        print("\n".join(body))


if __name__ == "__main__":
    main()
