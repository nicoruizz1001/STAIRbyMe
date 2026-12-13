"""Exploratory data analysis of the processed SearchTome tables (roadmap 2.11).

Statistics are plain functions over ``documents.parquet`` / ``queries.parquet`` so they can be tested
and reused in the report. Figures follow one fixed style: thin marks, hairline grid, domains on an
axis (never colour-coded), colour only for the three splits.

The test split is used here only for *descriptive counts and lengths*, which are needed to check
coverage and balance. No test labels inform any modelling decision.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "dev", "test")
SPLIT_COLORS = {"train": "#257de0", "dev": "#f47230", "test": "#00b894"}   # validated categorical slots 1-3
MAIN, HIGHLIGHT = "#257de0", "#ec4647"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

# Lines that are PDF page furniture rather than content, e.g. "Page | 4" or a repeated running header.
PAGE_MARKER_RE = re.compile(r"^\s*(page\s*\|\s*\d+|\d+\s*\|\s*page)\s*$", re.IGNORECASE)


def describe(values: pd.Series) -> dict[str, float]:
    q = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(values.size), "mean": round(float(values.mean()), 1), "min": int(values.min()),
            "p05": float(q[0.05]), "p25": float(q[0.25]), "median": float(q[0.5]), "p75": float(q[0.75]),
            "p95": float(q[0.95]), "max": int(values.max())}


def domain_balance(queries: pd.DataFrame, documents: pd.DataFrame) -> pd.DataFrame:
    table = queries.pivot_table(index="domain", columns="split", values="query_uid", aggfunc="count")[list(SPLITS)]
    table["queries"] = table.sum(axis=1)
    table["sections"] = documents.groupby("domain").size()
    table["share_of_queries"] = (table["queries"] / table["queries"].sum()).round(3)
    table["queries_per_section"] = (table["queries"] / table["sections"]).round(1)
    table["test_to_train"] = (table["test"] / table["train"]).round(2)
    return table


def length_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return pd.DataFrame({domain: describe(group[column]) for domain, group in frame.groupby("domain")}).T


def hierarchy_table(documents: pd.DataFrame, toc: pd.DataFrame) -> pd.DataFrame:
    depth = documents.pivot_table(index="domain", columns="depth", values="section_id", aggfunc="count", fill_value=0)
    depth.columns = [f"depth_{c}" for c in depth.columns]
    chapters = toc[toc["depth"] == 1].groupby("domain").size()
    inferred = toc[~toc["in_corpus"] & (toc["depth"] > 0)].groupby("domain").size()
    depth["chapters"] = chapters
    depth["inferred_nodes"] = inferred.reindex(depth.index, fill_value=0)
    depth["sections_per_chapter"] = (documents.groupby("domain").size() / chapters).round(1)
    return depth


def coverage_table(documents: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for domain, docs in documents.groupby("domain"):
        no_train = docs["n_train_queries"] == 0
        rows[domain] = {
            "sections": len(docs),
            "train_queries_per_section_median": float(docs["n_train_queries"].median()),
            "train_queries_per_section_max": int(docs["n_train_queries"].max()),
            "sections_without_train": int(no_train.sum()),
            "sections_with_1_2_train": int(docs["n_train_queries"].between(1, 2).sum()),
            "test_queries_on_uncovered": int(docs.loc[no_train, "n_test_queries"].sum()),
            "spearman_train_vs_test": round(float(docs["n_train_queries"].corr(docs["n_test_queries"],
                                                                                method="spearman")), 2),
            "spearman_words_vs_train": round(float(docs["n_words"].corr(docs["n_train_queries"],
                                                                         method="spearman")), 2),
        }
    return pd.DataFrame(rows).T


def page_furniture(documents: pd.DataFrame) -> pd.DataFrame:
    """Count page markers and repeated short header lines per domain (candidate boilerplate)."""
    rows = {}
    for domain, docs in documents.groupby("domain"):
        lines = [line.strip() for text in docs["text"] for line in text.split("\n") if line.strip()]
        markers = sum(bool(PAGE_MARKER_RE.match(line)) for line in lines)
        counts = pd.Series(lines).value_counts()
        repeated = counts[(counts >= 5) & (counts.index.str.len() <= 60)]
        rows[domain] = {
            "lines": len(lines),
            "page_marker_lines": markers,
            "sections_with_page_markers": int(docs["text"].map(
                lambda t: any(PAGE_MARKER_RE.match(x) for x in t.split("\n"))).sum()),
            "repeated_short_lines": int(repeated.sum()),
            "top_repeated": "; ".join(f"{k!r}x{v}" for k, v in repeated.head(3).items()),
        }
    return pd.DataFrame(rows).T


def query_overlap_with_title(queries: pd.DataFrame, documents: pd.DataFrame) -> pd.DataFrame:
    """Share of queries whose words include any content word of the gold heading (title shortcut risk)."""
    stop = {"the", "a", "an", "of", "and", "or", "in", "on", "for", "to", "with", "is", "are", "what", "how",
            "your", "its", "at", "by", "from", "as", "into", "using", "use"}
    heading = documents.set_index("section_id")["heading_text"].str.lower().str.findall(r"[a-z]+")
    heading = heading.map(lambda ws: {w for w in ws if w not in stop and len(w) > 2})
    words = queries["query"].str.lower().str.findall(r"[a-z]+").map(set)
    gold = queries["gold_section_id"].map(heading)
    hit = [bool(h & w) for h, w in zip(gold, words)]
    out = queries.assign(title_word_in_query=hit)
    return out.pivot_table(index="domain", columns="split", values="title_word_in_query", aggfunc="mean").round(3)


# ------------------------------------------------------------------ figures


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.labelcolor": INK_2, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "text.color": INK,
    })


def _domain_order(frame: pd.DataFrame) -> list[str]:
    return sorted(frame["domain"].unique())


def fig_domain_balance(balance: pd.DataFrame):
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    order = balance.sort_values("queries").index
    left = np.zeros(len(order))
    for split in SPLITS:
        values = balance.loc[order, split].to_numpy()
        ax.barh(order, values, left=left, height=0.55, color=SPLIT_COLORS[split], label=split,
                edgecolor="white", linewidth=1.5)
        left += values
    for y, total in enumerate(left):
        ax.text(total + 40, y, f"{int(total):,}", va="center", color=INK, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("queries")
    ax.set_xlim(0, left.max() * 1.1)
    ax.set_title("Queries per domain and split")
    ax.legend(ncols=3, loc="lower right", bbox_to_anchor=(1, 1.0), handlelength=1, fontsize=8)
    return fig


def _strip(ax, frame: pd.DataFrame, column: str, order: list[str], highlight=None, log=False, seed=0):
    rng = np.random.default_rng(seed)
    for y, domain in enumerate(order):
        part = frame[frame["domain"] == domain]
        values = part[column].to_numpy()
        jitter = rng.uniform(-0.18, 0.18, len(values))
        colors = np.where(highlight(part), HIGHLIGHT, MAIN) if highlight is not None else MAIN
        ax.scatter(values, y + jitter, s=12, color=colors, alpha=0.55, linewidths=0)
        ax.plot([np.median(values)] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=2, solid_capstyle="round")
    ax.set_yticks(range(len(order)), order)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")


def fig_section_length(documents: pd.DataFrame):
    import matplotlib.pyplot as plt
    _style()
    order = _domain_order(documents)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    _strip(ax, documents, "n_words", order, log=True)
    ax.axvline(256, color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.text(256, -0.75, " 256 words", color=INK_2, fontsize=7.5, va="bottom")
    ax.set_ylim(-0.8, len(order) - 0.5)
    ax.set_xlabel("words per section (log scale); black tick = median")
    ax.set_title("Section length varies about 170x across the benchmark")
    return fig


def fig_query_length(queries: pd.DataFrame):
    import matplotlib.pyplot as plt
    _style()
    order = _domain_order(queries)
    fig, axes = plt.subplots(1, len(order), figsize=(9, 2.4), sharex=True, sharey=True)
    bins = np.arange(0, queries["query_words"].max() + 3, 2)
    for ax, domain in zip(axes, order):
        values = queries.loc[queries["domain"] == domain, "query_words"]
        ax.hist(values, bins=bins, color=MAIN, edgecolor="white", linewidth=1)
        ax.axvline(values.median(), color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
        ax.set_title(domain.replace("_", " "), fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("queries")
    fig.supxlabel("words per query (dashed = median)", fontsize=8.5, color=INK_2)
    fig.suptitle("Query length by domain (all splits)", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_queries_per_section(documents: pd.DataFrame):
    import matplotlib.pyplot as plt
    _style()
    order = _domain_order(documents)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    _strip(ax, documents, "n_train_queries", order, highlight=lambda d: d["n_train_queries"] == 0)
    ax.set_xlabel("train queries per section; black tick = median, red = no train queries")
    ax.set_title("Training coverage per section")
    return fig


def fig_coverage_scatter(documents: pd.DataFrame):
    import matplotlib.pyplot as plt
    _style()
    order = _domain_order(documents)
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    for ax, domain in zip(axes.flat, order):
        docs = documents[documents["domain"] == domain]
        uncovered = docs["n_train_queries"] == 0
        ax.scatter(docs.loc[~uncovered, "n_train_queries"], docs.loc[~uncovered, "n_test_queries"], s=16,
                   color=MAIN, alpha=0.7, linewidths=0.8, edgecolors="white", label="has train queries")
        ax.scatter(docs.loc[uncovered, "n_train_queries"], docs.loc[uncovered, "n_test_queries"], s=22,
                   color=HIGHLIGHT, linewidths=0.8, edgecolors="white", marker="D", label="no train queries")
        ax.set_title(domain.replace("_", " "), fontsize=8.5)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.supxlabel("train queries per section", fontsize=8.5, color=INK_2)
    fig.supylabel("test queries per section", fontsize=8.5, color=INK_2)
    fig.suptitle("Train vs test queries per section", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def boundary_table(documents: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    """Per domain: sections whose text starts before their own heading, and the queries pointing to them."""
    misaligned = queries["gold_section_id"].map(documents.set_index("section_id")["boundary_misaligned"])
    out = documents.groupby("domain").agg(
        sections=("section_id", "size"),
        misaligned_sections=("boundary_misaligned", "sum"),
        mean_pre_heading_share=("pre_heading_share", "mean"),
        max_pre_heading_share=("pre_heading_share", "max"),
    )
    out["queries_on_misaligned"] = queries[misaligned].groupby("domain").size().reindex(out.index, fill_value=0)
    return out.round(3)


def twin_table(queries: pd.DataFrame) -> pd.DataFrame:
    """Per domain and split: share of queries with a paraphrase twin (identical answer) in train or dev."""
    has_twin = queries["twin_in_train"] | queries["twin_in_dev"]
    table = queries.assign(has_twin=has_twin).pivot_table(index="domain", columns="split", values="has_twin",
                                                          aggfunc="mean")[list(SPLITS)].round(3)
    table["test_twin_free"] = queries.groupby("domain")["test_twin_free"].sum()
    table["dev_twin_free"] = queries.groupby("domain")["dev_twin_free"].sum()
    return table
