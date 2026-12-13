"""Stratified label-audit sample with evidence (roadmap 2.12). The rubric is in docs/label_audit_rubric.md.

The sample is drawn only from development queries (train/dev with ``use_for_development``), stratified
by domain and split. Each item carries the best-matching evidence sentences from its gold section and
from the strongest *competing* section (TF-IDF over query + answer), so a reviewer can judge
``correct / ambiguous / wrong / unsupported`` without reading whole chapters.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

LABELS = ("correct", "ambiguous", "wrong", "unsupported")
ANNOTATION_COLUMNS = ["label", "alt_section_id", "underspecified", "title_mismatch", "note", "reviewer"]
FLAGS = ("underspecified", "title_mismatch")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of and or in on for to with is are was were be by as at from that this it its what how "
            "which who when why does do can should would could their there these those into about your you".split())


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 2}


def answer_support(answer: str, text: str) -> float:
    """Share of the answer's content words that occur in ``text`` (a rough support signal, not a label)."""
    words = _content_words(answer)
    return round(len(words & _content_words(text)) / len(words), 2) if words else 0.0


def _best_sentences(query: str, answer: str, text: str, k: int) -> list[str]:
    target = _content_words(query + " " + answer)
    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if len(s.strip()) > 20]
    if not sentences:
        return []
    scores = [len(target & _content_words(s)) for s in sentences]
    return [sentences[i] for i in sorted(np.argsort(scores, kind="stable")[::-1][:k])]


def evidence(query: str, answer: str, text: str, k: int = 2, max_chars: int = 420) -> str:
    """The ``k`` sentences sharing most content words with query + answer, in document order."""
    return " ... ".join(_best_sentences(query, answer, text, k))[:max_chars]


def evidence_offset(query: str, answer: str, text: str) -> int | None:
    """Character offset of the single best-matching sentence."""
    best = _best_sentences(query, answer, text, 1)
    return text.find(best[0]) if best else None


def draw_sample(queries: pd.DataFrame, per_domain: dict[str, int], seed: int) -> pd.DataFrame:
    """Stratified sample: for each domain, ``per_domain[split]`` queries per development split."""
    pool = queries[queries["split"].isin(per_domain) & queries["use_for_development"]]
    parts = [group.sample(n=min(per_domain[split], len(group)), random_state=seed)
             for (_, split), group in pool.groupby(["domain", "split"], sort=True)]
    return pd.concat(parts).sort_values(["domain", "split", "query_id"], ignore_index=True)


def _before_heading(item, gold) -> bool:
    """True when the best evidence sits before the gold row's own heading, i.e. under another section's title."""
    offset = evidence_offset(item.query, item.answer, gold["text"])
    if offset is None or gold["pre_heading_share"] is None or pd.isna(gold["pre_heading_share"]):
        return False
    return offset < gold["pre_heading_share"] * len(gold["text"])


def build_audit_sheet(sample: pd.DataFrame, documents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    docs_by_domain = {d: g.reset_index(drop=True) for d, g in documents.groupby("domain")}
    for domain, items in sample.groupby("domain", sort=True):
        docs = docs_by_domain[domain]
        vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(docs["text"])
        doc_matrix = vectorizer.transform(docs["text"])
        for item in items.itertuples():
            scores = (vectorizer.transform([item.query + " " + item.answer]) @ doc_matrix.T).toarray()[0]
            ranked = docs["section_id"].to_numpy()[np.argsort(-scores)]
            gold = docs[docs["section_id"] == item.gold_section_id].iloc[0]
            competitor_id = next(s for s in ranked if s != item.gold_section_id)
            competitor = docs[docs["section_id"] == competitor_id].iloc[0]
            rows.append({
                "query_uid": item.query_uid, "domain": domain, "split": item.split,
                "query": item.query, "answer": item.answer,
                "gold_section_id": item.gold_section_id, "gold_title": gold["title"],
                "gold_tfidf_rank": int(np.where(ranked == item.gold_section_id)[0][0]) + 1,
                "gold_answer_support": answer_support(item.answer, gold["text"]),
                "gold_evidence": evidence(item.query, item.answer, gold["text"]),
                "gold_boundary_misaligned": bool(gold["boundary_misaligned"]),
                "evidence_before_heading": _before_heading(item, gold),
                "competitor_section_id": competitor_id, "competitor_title": competitor["title"],
                "competitor_answer_support": answer_support(item.answer, competitor["text"]),
                "competitor_evidence": evidence(item.query, item.answer, competitor["text"]),
            })
    sheet = pd.DataFrame(rows)
    for column in ANNOTATION_COLUMNS:
        sheet[column] = ""
    return sheet


def summarize(sheet: pd.DataFrame, z: float = 1.96) -> dict[str, object]:
    """Label rates with Wilson 95 % intervals, overall and per domain. Rows without a label are refused."""
    missing = sheet["label"].isna() | (sheet["label"] == "")
    if missing.any():
        raise ValueError(f"{int(missing.sum())} rows are not annotated")
    bad = set(sheet["label"]) - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels {sorted(bad)}")

    def wilson(k: int, n: int) -> list[float]:
        p, denom = k / n, 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]

    def rates(frame: pd.DataFrame) -> dict[str, object]:
        n = len(frame)
        out: dict[str, object] = {"n": n}
        for label in LABELS:
            k = int((frame["label"] == label).sum())
            out[label] = {"count": k, "rate": round(k / n, 3), "ci95": wilson(k, n)}
        for flag in FLAGS:
            k = int(frame[flag].astype(str).str.lower().isin(["true", "1", "yes"]).sum())
            out[flag] = {"count": k, "rate": round(k / n, 3), "ci95": wilson(k, n)}
        return out

    return {
        "reviewers": sorted(sheet["reviewer"].unique().tolist()),
        "overall": rates(sheet),
        "by_domain": {d: rates(g) for d, g in sheet.groupby("domain", sort=True)},
    }
