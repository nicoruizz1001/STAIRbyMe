"""Summary tables and figures for dev results: Phase 3 baselines (roadmap 3.12) and the combined comparison with
the Phase 4 generative models (``write_comparison``)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

MODEL_ORDER = ["random", "bm25_chunk", "bm25_section", "dense_chunk", "dense_section", "zero_shot_llm",
               "m6_dsi", "m7_flat", "m8_stair", "m6_dsi_unconstrained", "m7_flat_unconstrained",
               "m8_stair_unconstrained"]
LABELS = {"random": "Random (sanity)", "bm25_chunk": "M1 BM25-Chunk", "bm25_section": "M2 BM25-Section",
          "dense_chunk": "M3 Dense-Chunk", "dense_section": "M4 Dense-Section", "zero_shot_llm": "M5 Zero-shot LLM",
          "m6_dsi": "M6 DSI", "m7_flat": "M7 STAIR-flat", "m8_stair": "M8 Full STAIR",
          "m6_dsi_unconstrained": "M6 DSI (no trie)", "m7_flat_unconstrained": "M7 STAIR-flat (no trie)",
          "m8_stair_unconstrained": "M8 Full STAIR (no trie)"}
HEADLINE = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr@10", "ndcg@3", "ndcg@10"]


def to_markdown(frame: pd.DataFrame, index: bool = False, digits: int = 3) -> str:
    """Pipe table without the optional ``tabulate`` dependency."""
    frame = frame.reset_index() if index else frame

    def fmt(v) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * frame.shape[1]]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def load_summaries(*dirs: Path) -> dict[str, dict]:
    summaries = {}
    for out_dir in dirs:
        for path in sorted(Path(out_dir).glob("*/summary.json")):
            summaries[path.parent.name] = json.loads(path.read_text())
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    return dict(sorted(summaries.items(), key=lambda kv: order.get(kv[0], 99)))


def summary_table(summaries: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, s in summaries.items():
        run = s["run"]
        row = {"model": LABELS.get(name, name)}
        row.update({f"macro {m}": s["macro"][m] for m in HEADLINE})
        row["micro recall@1"] = s["micro"]["recall@1"]
        row["invalid rate@1"] = s["macro"]["invalid_rate@1"]
        row["strict invalid rate@1"] = (s.get("validity") or {}).get("strict_invalid_rate@1", {}).get("macro",
                                                                                                    row["invalid rate@1"])
        row["latency median ms"] = s["latency_ms"]["median"]
        row["latency p95 ms"] = s["latency_ms"]["p95"]
        row["index build s"] = run["index"]["build_seconds"]
        row["index MB"] = run["index"]["index_bytes"] / 2**20
        row["units"] = run["index"]["n_units"]
        row["cuda peak MB"] = run.get("cuda_peak_mb")
        row["n queries"] = s["micro"]["n_queries"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_domain_table(summaries: dict[str, dict], metric: str = "recall@1") -> pd.DataFrame:
    frame = pd.DataFrame({LABELS.get(n, n): {d: v[metric] for d, v in s["per_domain"].items()}
                          for n, s in summaries.items()}).T
    counts = next(iter(summaries.values()))["counts"]
    frame.columns = [f"{d} (n={counts[d]})" for d in frame.columns]
    return frame


def write_phase3_report(out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    summaries = load_summaries(out_dir)
    if not summaries:
        return
    table = summary_table(summaries)
    domains = per_domain_table(summaries)
    table.to_csv(out_dir / "dev_summary.csv", index=False)
    domains.to_csv(out_dir / "dev_per_domain_recall@1.csv")
    selection = next(iter(summaries.values())).get("selection", "dev_selection")
    md = [f"# Phase 3 baselines on `{selection}` (development only, not test results)", "",
          "Macro = mean of the six domain means (protocol headline); latency is warm, batch size 1, wall clock.", "",
          to_markdown(table), "", "## Recall@1 per domain", "",
          to_markdown(domains.rename_axis("model"), index=True), ""]
    (out_dir / "dev_summary.md").write_text("\n".join(md), encoding="utf-8")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = ["recall@1", "recall@3", "recall@10", "mrr@10", "ndcg@3"]
    plot = pd.DataFrame({LABELS.get(n, n): {m: s["macro"][m] for m in metrics} for n, s in summaries.items()}).T
    ax = plot.plot.bar(figsize=(10, 4.5), width=0.8, colormap="viridis")
    ax.set_ylabel("macro average over domains")
    ax.set_ylim(0, 1)
    ax.set_title(f"Phase 3 baselines, {selection}")
    ax.legend(ncol=len(metrics), fontsize=8, loc="upper left")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "macro_metrics.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(domains.to_numpy(dtype=float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(domains.shape[1]), domains.columns, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(domains.shape[0]), domains.index)
    for (i, j), v in pd.DataFrame(domains.to_numpy(dtype=float)).stack().items():
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Recall@1")
    ax.set_title("Recall@1 per domain")
    plt.tight_layout()
    plt.savefig(fig_dir / "recall1_per_domain.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    for model, latency, recall in zip(table["model"], table["latency median ms"], table["macro recall@1"]):
        ax.scatter(latency, recall, s=40)
        ax.annotate(model, (latency, recall), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("median latency per query (ms, log scale)")
    ax.set_ylabel("macro Recall@1")
    ax.set_title("Accuracy vs latency")
    plt.tight_layout()
    plt.savefig(fig_dir / "accuracy_vs_latency.png", dpi=150)
    plt.close()


def load_seed_summaries(eval_dir: Path) -> dict[str, dict]:
    """``<eval_dir>/<model>/seed<N>/summary.json``. Seed 42 (the protocol seed) keeps the plain model name; other
    seeds are listed as ``<model> seed<N>``."""
    out = {}
    for path in sorted(Path(eval_dir).glob("*/seed*/summary.json")):
        model, seed = path.parent.parent.name, path.parent.name
        out[model if seed == "seed42" else f"{model} {seed}"] = json.loads(path.read_text())
    return out


def write_comparison(results_dir: Path) -> None:
    """Dev comparison of every evaluated model (Phase 3 baselines + Phase 4 generative), dev_selection only."""
    results_dir = Path(results_dir)
    summaries = {**load_summaries(results_dir / "phase3"), **load_seed_summaries(results_dir / "phase4" / "eval")}
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    summaries = dict(sorted(summaries.items(), key=lambda kv: (order.get(kv[0].split(" ")[0], 99), kv[0])))
    if not summaries:
        return
    table, domains = summary_table(summaries), per_domain_table(summaries)
    table.to_csv(results_dir / "dev_comparison.csv", index=False)
    md = ["# Dev comparison (`dev_selection`; development only, not test results)", "",
          "Macro = mean of the six domain means. Generative models (M6-M8) use trie-constrained beam search unless "
          "marked \"no trie\". Latency: warm, batch size 1, wall clock, RTX 4060 Laptop.", "",
          to_markdown(table), "", "## Recall@1 per domain", "",
          to_markdown(domains.rename_axis("model"), index=True), ""]
    (results_dir / "dev_comparison.md").write_text("\n".join(md), encoding="utf-8")
