"""Dense baselines (roadmap 3.8, 3.9): Model 3 Dense-Chunk and Model 4 Dense-Section.

Both use the same pretrained bi-encoder (default ``sentence-transformers/all-MiniLM-L6-v2``, no fine-tuning) and
exact inner-product search in a FAISS ``IndexFlatIP`` per domain over L2-normalised vectors (cosine similarity).

Long sections are never truncated. Each section is split into windows measured in the encoder's own tokens
(:func:`chunking.token_windows`) that fit its maximum input length, including the title prefix when used:

* **Dense-Chunk (M3):** one vector per window; a section scores as its best window (max-sim).
* **Dense-Section (M4):** one vector per section, the re-normalised **mean of its window vectors**, so every part
  of the section contributes to the single section vector.

The window counts and the number of inputs that would have been truncated (always 0 by construction, checked) are
recorded in :attr:`IndexStats.details`.
"""

from __future__ import annotations

import faiss
import numpy as np
import pandas as pd

from .base import Ranking, Retriever, aggregate_max, rank_by_score
from .chunking import token_windows


class DenseRetriever(Retriever):
    def __init__(self, unit: str = "chunk", model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 window_tokens: int | None = None, overlap: float = 0.25, title_prefix: bool = True,
                 batch_size: int = 64, device: str | None = None) -> None:
        super().__init__()
        if unit not in {"section", "chunk"}:
            raise ValueError("unit must be 'section' or 'chunk'")
        if not 0 <= overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        self.unit, self.model_name, self.window_tokens = unit, model_name, window_tokens
        self.overlap, self.title_prefix, self.batch_size, self.device = overlap, title_prefix, batch_size, device
        self.name = f"dense_{unit}"
        self.model = None
        self.indexes: dict[str, tuple[faiss.Index, np.ndarray]] = {}

    def params(self) -> dict:
        return {"unit": self.unit, "model_name": self.model_name, "window_tokens": self.window_tokens,
                "overlap": self.overlap, "title_prefix": self.title_prefix}

    def _load_model(self):
        if self.model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = SentenceTransformer(self.model_name, device=device)
        return self.model

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._load_model().encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                                            normalize_embeddings=True, show_progress_bar=False)
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def _section_windows(self, row, tokenizer, max_tokens: int) -> list[str]:
        title = row.title if self.title_prefix else ""
        budget = max_tokens - (len(tokenizer(title, add_special_tokens=False)["input_ids"]) + 1 if title else 0)
        size = min(self.window_tokens or budget, budget)
        stride = max(1, int(round(size * (1 - self.overlap))))
        pieces = token_windows(row.text, tokenizer, size, stride)
        return [f"{title}\n{p}" if title else p for p in pieces]

    def _fit(self, documents: pd.DataFrame) -> None:
        model = self._load_model()
        tokenizer = model.tokenizer
        max_tokens = model.get_max_seq_length() - 2          # [CLS] and [SEP]
        n_units = n_windows = n_too_long = 0
        for domain, docs in documents.groupby("domain", sort=True):
            texts, owners = [], []
            for row in docs.itertuples(index=False):
                windows = self._section_windows(row, tokenizer, max_tokens)
                texts += windows
                owners += [row.section_id] * len(windows)
            n_too_long += sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) > max_tokens for t in texts)
            vectors = self.encode(texts)
            owners_arr = np.asarray(owners, dtype=object)
            n_windows += len(texts)
            if self.unit == "section":
                sids = np.asarray(sorted(set(owners)), dtype=object)
                pooled = np.stack([vectors[owners_arr == s].mean(axis=0) for s in sids])
                vectors = np.ascontiguousarray(pooled / np.linalg.norm(pooled, axis=1, keepdims=True), dtype=np.float32)
                owners_arr = sids
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.indexes[domain] = (index, owners_arr)
            n_units += index.ntotal
        self.stats.n_units = n_units
        self.stats.index_bytes = sum(i.ntotal * i.d * 4 for i, _ in self.indexes.values())
        self.stats.details = {"windows": n_windows, "windows_over_max_length": int(n_too_long),
                              "encoder_max_tokens": max_tokens, "device": str(model.device)}

    def retrieve(self, query: str, domain: str, k: int = 10) -> Ranking:
        index, owners = self.indexes[domain]
        scores, rows = index.search(self.encode([query]), index.ntotal)
        scores, rows = scores[0], rows[0]
        if self.unit == "chunk":
            sids, best = aggregate_max(owners[rows], scores)
            return rank_by_score(sids, best, k)
        return rank_by_score(owners[rows], scores, k)
