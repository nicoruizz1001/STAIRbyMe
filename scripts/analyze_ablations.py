"""Phase 5 analysis: ablation differences, seed spread and learning curves (roadmap 5.1-5.9). Dev only.

Reads the best-epoch dev predictions of every *finished* run (Phase 4 seed 42 and Phase 5) plus the Phase 4
evaluations with and without the trie, and writes to results/phase5/:
    runs.csv             one row per run            models.csv            mean and sd over seeds
    comparisons.csv      the planned comparisons   learning_curve.csv    Recall@1 by training fraction
    summary.md           all tables                figures/*.png
Runs that have not finished are listed as pending, never scored. Re-run at any time (CPU, a few seconds).

Usage:
    python scripts/analyze_ablations.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from adaptive_stair.eval.compare import compare, macro_mean, mcnemar_exact
from adaptive_stair.eval.report import to_markdown
from adaptive_stair.utils.config import REPO_ROOT, load_yaml

LABELS = {"m6_dsi": "M6 DSI", "m7_flat": "M7 STAIR-flat", "m8_stair": "M8 Full STAIR",
          "title_no_toc": "M8 without ToC", "flat_numbered": "M8 with flat numbered ToC",
          "m8_no_passages": "M8 without passages", "m8_shuffled": "M8 with shuffled hierarchy"}
# (id, roadmap task, model A, model B, what A - B measures). Fixed in docs/ablation_design.md before any result.
COMPARISONS = [
    ("C1", "5.1", "m8_stair", "m7_flat", "hierarchy and numbers vs flat headings (H1 on dev)"),
    ("C2", "5.1", "m8_stair", "m6_dsi", "full STAIR vs arbitrary identifiers (H2 on dev)"),
    ("C3", "5.3", "m8_stair", "title_no_toc", "ToC in the prompt"),
    ("C4", "5.3", "m8_stair", "flat_numbered", "explicit tree layout, numbers kept"),
    ("C5", "5.3", "title_no_toc", "m6_dsi", "meaningful vs arbitrary identifiers, no ToC"),
    ("C6", "5.4", "m8_stair", "m8_no_passages", "passage ingestion"),
    ("C7", "5.5", "m8_stair", "m8_shuffled", "real vs shuffled hierarchy"),
]
NO_HIERARCHY = "education"                              # protocol §7: no hierarchy below the book root
NUMBER_FREE = ["natural_sciences", "social_sciences"]   # passages never contain the section's own number
FRACTIONS = {"_q10": 0.10, "_q25": 0.25, "_q50": 0.50, "": 1.0}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def label(name: str) -> str:
    for suffix, fraction in FRACTIONS.items():
        if suffix and name.endswith(suffix):
            return f"{LABELS[name.removesuffix(suffix)]}, {fraction:.0%} questions"
    return LABELS.get(name, name)


def load_runs(results: Path) -> dict[str, dict[int, dict]]:
    """``{variant: {seed: {"frame", "info"}}}`` for finished runs (training_summary.json is written last)."""
    runs: dict[str, dict[int, dict]] = {}
    paths = [results / "phase4" / m / "seed42" / "training_summary.json" for m in ("m6_dsi", "m7_flat", "m8_stair")]
    paths += sorted((results / "phase5" / "runs").glob("*/seed*/training_summary.json"))
    for path in paths:
        if path.exists():
            seed = int(path.parent.name.removeprefix("seed"))
            runs.setdefault(path.parent.parent.name, {})[seed] = {
                "info": json.loads(path.read_text(encoding="utf-8")),
                "frame": pd.read_parquet(path.parent / "dev_predictions_best_epoch.parquet")}
    return runs


def expected_runs(ablations: dict) -> list[tuple[str, int]]:
    return [(m, 42) for m in ("m8_stair", "m7_flat", "m6_dsi")] + \
           [(v, block["seed"]) for block in ablations["queue"] for v in block["variants"]]


def run_rows(runs: dict) -> pd.DataFrame:
    rows = []
    for name, seeds in runs.items():
        for seed, run in sorted(seeds.items()):
            frame, info = run["frame"], run["info"]
            rest = frame[frame["domain"] != NO_HIERARCHY]
            rows.append({"variant": name, "model": label(name), "seed": seed,
                         **{f"macro {m}": macro_mean(frame, m) for m in ("recall@1", "recall@3", "mrr@10", "ndcg@3")},
                         "macro recall@1 excl. education": macro_mean(rest, "recall@1"),
                         "best epoch": info["best_epoch"], "epochs run": info["epochs_run"],
                         "steps per epoch": info["steps_per_epoch"], "questions": info["n_question_examples"],
                         "passages": info["n_passage_examples"],
                         "train tokens": sum(h["train_tokens"] for h in info["history"])})
    return pd.DataFrame(rows)


def comparison_row(cid, task, name_a, name_b, what, scope, a, b, domains=None) -> dict:
    row = {"id": cid, "task": task, "A": name_a, "B": name_b, "measures": what, "scope": scope,
           **compare(list(a.values()), list(b.values()), domains=domains)}
    # McNemar on one run per model (the lowest shared seed), never on pooled seeds
    frames = []
    for runs in (a, b):
        frame = runs[min(runs)].sort_values("query_uid")
        frames.append(frame if domains is None else frame[frame["domain"].isin(domains)])
    test = mcnemar_exact(frames[0]["recall@1"], frames[1]["recall@1"])
    return {**row, "only A right": test["only_a"], "only B right": test["only_b"], "mcnemar p": test["p"]}


def shared(runs: dict, a: str, b: str):
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    return ({s: runs[a][s]["frame"] for s in seeds}, {s: runs[b][s]["frame"] for s in seeds}) if seeds else None


def comparison_table(runs: dict, results: Path, all_domains: list[str]) -> pd.DataFrame:
    with_hierarchy = [d for d in all_domains if d != NO_HIERARCHY]
    rows = []
    for cid, task, a, b, what in COMPARISONS:
        pair = shared(runs, a, b)
        if pair is None:
            continue
        rows.append(comparison_row(cid, task, label(a), label(b), what, "all domains", *pair))
        rows.append(comparison_row(cid, task, label(a), label(b), what, "excl. education", *pair,
                                   domains=with_hierarchy))
        if cid == "C7":
            rows.append(comparison_row(cid, task, label(a), label(b), what, "no numbers in text", *pair,
                                       domains=NUMBER_FREE))
    for model in ("m8_stair", "m7_flat", "m6_dsi"):          # 5.2: same checkpoint, with and without the trie
        files = [results / "phase4" / "eval" / f"{model}{s}" / "seed42" / "dev_predictions.parquet"
                 for s in ("", "_unconstrained")]
        if all(f.exists() for f in files):
            a, b = ({42: pd.read_parquet(f)} for f in files)
            for scope, domains in (("all domains", None), ("excl. education", with_hierarchy)):
                rows.append(comparison_row("C8", "5.2", f"{label(model)}, trie", f"{label(model)}, no trie",
                                           "constrained decoding (H5)", scope, a, b, domains=domains))
    return pd.DataFrame(rows)


def validity_table(results: Path) -> pd.DataFrame:
    rows = []
    for model in ("m8_stair", "m7_flat", "m6_dsi"):
        for suffix, decoding in (("", "trie"), ("_unconstrained", "no trie")):
            path = results / "phase4" / "eval" / f"{model}{suffix}" / "seed42" / "summary.json"
            if path.exists():
                s = json.loads(path.read_text(encoding="utf-8"))
                rows.append({"model": label(model), "decoding": decoding, "macro recall@1": s["macro"]["recall@1"],
                             "strict invalid rate@1": s["validity"]["strict_invalid_rate@1"]["macro"],
                             "invalid share after deduplication": s["macro"]["invalid_frac"],
                             "latency median ms": s["latency_ms"]["median"]})
    return pd.DataFrame(rows)


def learning_curve(runs: dict) -> pd.DataFrame:
    rows = []
    for model in ("m8_stair", "m6_dsi"):
        for suffix, fraction in FRACTIONS.items():
            run = runs.get(model + suffix, {}).get(42)        # subsets were trained with seed 42 only
            if run:
                rows.append({"model": label(model), "variant": model, "fraction": fraction,
                             "questions": run["info"]["n_question_examples"],
                             "macro recall@1": macro_mean(run["frame"], "recall@1")})
    return pd.DataFrame(rows, columns=["model", "variant", "fraction", "questions", "macro recall@1"])


def gap_rows(runs: dict) -> pd.DataFrame:
    """H6 (exploratory): the M8 - M6 gap at each training fraction, seed 42."""
    rows = []
    for suffix, fraction in FRACTIONS.items():
        a, b = runs.get("m8_stair" + suffix, {}).get(42), runs.get("m6_dsi" + suffix, {}).get(42)
        if a and b:
            c = compare([a["frame"]], [b["frame"]])
            rows.append({"fraction": fraction, "M8": c["a"], "M6": c["b"], "gap": c["diff"],
                         "ci_low": c["ci_low"], "ci_high": c["ci_high"]})
    full, low = runs.get("m8_stair", {}).get(42), runs.get("m8_stair_q10", {}).get(42)
    full6, low6 = runs.get("m6_dsi", {}).get(42), runs.get("m6_dsi_q10", {}).get(42)
    if full and low and full6 and low6:                       # difference of the two gaps on the same queries
        def gap(x, y):
            x, y = (f["frame"].sort_values("query_uid").reset_index(drop=True) for f in (x, y))
            return x[["query_uid", "domain", "gold_section_id"]].assign(
                **{"recall@1": x["recall@1"] - y["recall@1"]})
        c = compare([gap(low, low6)], [gap(full, full6)])
        rows.append({"fraction": "gap(10%) - gap(100%)", "M8": None, "M6": None, "gap": c["diff"],
                     "ci_low": c["ci_low"], "ci_high": c["ci_high"]})
    return pd.DataFrame(rows)


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def plot_learning_curve(curve: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for variant, color, marker in (("m8_stair", BLUE, "o"), ("m6_dsi", ORANGE, "s")):
        part = curve[curve["variant"] == variant].sort_values("fraction")
        if part.empty:
            continue
        ax.plot(part["fraction"] * 100, part["macro recall@1"], color=color, lw=2, marker=marker, ms=8,
                markeredgecolor="white", markeredgewidth=1.5, label=label(variant))
        last = part.iloc[-1]
        ax.annotate(f"{last['macro recall@1']:.2f}", (last["fraction"] * 100, last["macro recall@1"]),
                    xytext=(9, 0), textcoords="offset points", va="center", color=INK)
    ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
    ax.set_xlim(5, 108)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlabel("share of training questions (all passages kept)", color=MUTED)
    ax.set_ylabel("macro Recall@1, dev", color=MUTED)
    ax.set_title("Recall@1 by amount of training questions (seed 42)", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    _style(ax)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_differences(table: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    rows = table[table["scope"] == "all domains"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(rows) + 1.4))
    ax.axvline(0, color=MUTED, lw=1)
    ax.hlines(rows.index, rows["ci_low"], rows["ci_high"], color=BLUE, lw=2)
    ax.plot(rows["diff"], rows.index, "o", color=BLUE, ms=9, markeredgecolor="white", markeredgewidth=1.5)
    for i, row in rows.iterrows():
        ax.annotate(f"{row['diff']:+.3f}", (row["diff"], i), xytext=(0, 8), textcoords="offset points", ha="center",
                    color=INK, fontsize=8)
    ax.set_yticks(rows.index, [f"{r['A']}\nminus {r['B']}" for _, r in rows.iterrows()], fontsize=8, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("difference in macro Recall@1 on dev (95% bootstrap interval over queries)", color=MUTED)
    ax.set_title("What each STAIR component adds", loc="left", color=INK)
    _style(ax)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")

    results = REPO_ROOT / "results"
    ablations = load_yaml("configs/ablations.yaml")
    out = results / "phase5"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    runs = load_runs(results)
    expected = expected_runs(ablations)
    pending = [f"{v} seed{s}" for v, s in expected if s not in runs.get(v, {})]
    md = ["# Phase 5: ablations and data efficiency (`dev_selection`; development only, not test results)", "",
          f"Finished runs: {len(expected) - len(pending)} of {len(expected)}. "
          + (f"Pending: {', '.join(pending)}." if pending else "All planned runs are finished."), "",
          "Each run is scored at its best epoch, which was chosen on these same dev queries, so absolute scores are "
          "slightly optimistic for every model. Intervals are 95 % percentile bootstrap intervals over queries; they do "
          "not cover training-seed variation. Comparisons are exploratory and not corrected for multiplicity. Design: "
          "`docs/ablation_design.md`.", ""]
    if runs:
        frames = [r["frame"] for seeds in runs.values() for r in seeds.values()]
        domains = sorted(frames[0]["domain"].unique())
        rows = run_rows(runs)
        rows.to_csv(out / "runs.csv", index=False)
        metrics = [c for c in rows.columns if c.startswith("macro ")]
        models = rows.groupby(["variant", "model"], sort=False)[metrics].agg(["mean", "std"])
        models.columns = [f"{m} {s}" for m, s in models.columns]
        models.insert(0, "seeds", rows.groupby(["variant", "model"], sort=False).size())
        models = models.reset_index()
        models.to_csv(out / "models.csv", index=False)
        md += ["## Models (mean over finished seeds; sd needs at least two)", "",
               to_markdown(models[["model", "seeds", "macro recall@1 mean", "macro recall@1 std", "macro mrr@10 mean",
                                   "macro recall@1 excl. education mean"]]), "",
               "## Runs", "", to_markdown(rows.drop(columns="variant")), ""]
        table = comparison_table(runs, results, domains)
        if not table.empty:
            table.to_csv(out / "comparisons.csv", index=False)
            plot_differences(table, out / "figures" / "ablation_differences.png")
            md += ["## Planned comparisons (macro Recall@1, A minus B)", "",
                   "C1–C7 average over shared training seeds. C8 uses the separate seed 42 laptop evaluations. "
                   "McNemar uses query counts at the lowest shared seed only. Its p-value tests a different "
                   "quantity from the multi-seed macro interval.", "",
                   to_markdown(table[["id", "A", "B", "measures", "scope", "n_seeds", "a", "b", "diff", "ci_low",
                                      "ci_high", "cluster_ci_low", "cluster_ci_high", "mcnemar p"]]), "",
                   "![differences](figures/ablation_differences.png)", ""]
        curve = learning_curve(runs)
        if (curve["fraction"] < 1).any():
            curve.to_csv(out / "learning_curve.csv", index=False)
            plot_learning_curve(curve, out / "figures" / "learning_curve.png")
            md += ["## Data efficiency (seed 42)", "", to_markdown(curve.drop(columns="variant")), "",
                   to_markdown(gap_rows(runs)), "", "![learning curve](figures/learning_curve.png)", ""]
    validity = validity_table(results)
    if not validity.empty:
        md += ["## Trie constraint (same checkpoint, seed 42)", "",
               "Strict validity checks the parsed first line. The invalid share uses deduplicated rankings. "
               "Neither metric measures whole-generation format compliance.", "", to_markdown(validity), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{len(expected) - len(pending)}/{len(expected)} runs finished; wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
