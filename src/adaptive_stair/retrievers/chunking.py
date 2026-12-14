"""Splitting sections into retrieval chunks (roadmap 3.6, 3.8, 3.9).

Two chunkers:

* :func:`word_windows` for BM25: fixed windows of whitespace words with a stride. The last window is moved back
  to full length, so it can repeat words of the previous one (harmless for retrieval, where chunks overlap anyway).
* :func:`word_partitions` for training passages: non-overlapping, every word exactly once.
* :func:`token_windows` for dense encoders: windows measured in the encoder's own word-piece tokens, cut at
  character offsets, so no window is longer than the encoder's maximum input and nothing is silently truncated.

Every window covers part of exactly one section, and together the windows cover the whole section text.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Chunk:
    section_id: str
    domain: str
    position: int          # 0-based index of the chunk inside its section
    text: str


def _starts(n: int, size: int, stride: int) -> list[int]:
    if size <= 0 or stride <= 0 or stride > size:
        raise ValueError("need 0 < stride <= size")
    if n <= size:
        return [0]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:          # last window ends exactly at the end of the text
        starts.append(n - size)
    return starts


def word_windows(text: str, size: int, stride: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[s:s + size]) for s in _starts(len(words), size, stride)]


def word_partitions(text: str, size: int) -> list[str]:
    """Consecutive, non-overlapping windows of ``size`` words; the last one may be shorter.

    Unlike :func:`word_windows`, the last window is not moved back to full length, so every word appears in exactly
    one window (used for corpus-ingestion training passages, where repeated words would get extra exposure).
    """
    if size <= 0:
        raise ValueError("size must be positive")
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def token_windows(text: str, tokenizer, size: int, stride: int) -> list[str]:
    """Windows of at most ``size`` tokenizer tokens (special tokens excluded), as substrings of ``text``."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offsets = encoded["offset_mapping"]
    if not offsets:
        return []
    windows = []
    for s in _starts(len(offsets), size, stride):
        last = min(s + size, len(offsets)) - 1
        windows.append(text[offsets[s][0]:offsets[last][1]].strip())
    return windows


def section_unit_text(row, title_prefix: bool) -> str:
    """Text of a whole section, optionally starting with its ToC title (titles are part of the unit's identity)."""
    return f"{row.title}\n{row.text}" if title_prefix else row.text


def chunk_documents(documents: pd.DataFrame, splitter, title_prefix: bool) -> list[Chunk]:
    """Apply ``splitter(text) -> list[str]`` to every section. With ``title_prefix`` each chunk starts with
    the section title, so a chunk from the middle of a section still knows what section it belongs to."""
    chunks = []
    for row in documents.itertuples(index=False):
        for position, piece in enumerate(splitter(row.text)):
            text = f"{row.title}\n{piece}" if title_prefix else piece
            chunks.append(Chunk(row.section_id, row.domain, position, text))
    return chunks
