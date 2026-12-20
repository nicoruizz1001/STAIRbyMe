"""Retrieve sections with the Phase 6 chunk pilot using only the book corpus and a question."""
import argparse

from adaptive_stair.chunk_ranker import ChunkRanker
from adaptive_stair.data.processed import load_documents
from adaptive_stair.utils.config import REPO_ROOT, load_config


def main():
    docs = load_documents(REPO_ROOT / load_config()["paths"]["data_processed"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=sorted(docs.domain.unique()))
    parser.add_argument("question")
    parser.add_argument("--model", default="chunk_xgb", choices=["chunk_xgb", "chunk_logistic", "chunk_pair"])
    args = parser.parse_args()
    retriever = ChunkRanker(REPO_ROOT / "results/phase6", args.model).fit(docs)
    result = retriever.retrieve(args.question, args.domain)
    titles = docs.set_index("section_id").title
    for sid, score in zip(result.section_ids, result.scores):
        print(f"{sid}  {score: .4f}  {titles[sid]}")


if __name__ == "__main__":
    main()
