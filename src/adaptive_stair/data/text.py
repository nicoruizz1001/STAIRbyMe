"""Text normalization (roadmap 2.7). Raw text is always kept next to the normalized version."""

from __future__ import annotations

import re
import unicodedata

# Typographic punctuation -> ASCII. NFKC leaves these alone.
_PUNCT = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})


def normalize_text(text: str) -> str:
    """NFKC, ASCII quotes/dashes, unified newlines, collapsed spaces and blank lines.

    Case, bullets and paragraph breaks are kept, so retrievers and LLM prompts see readable text.
    """
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def match_key(text: str) -> str:
    """Aggressive key for exact-duplicate checks: lowercase, punctuation removed, single spaces."""
    return re.sub(r"[\W_]+", " ", normalize_text(text).lower()).strip()


def word_count(text: str) -> int:
    return len(text.split())
