"""Prompt templates for every LLM retriever (M5 zero-shot, M6-M8 fine-tuned).

The prompts differ only in what corpus structure they expose, which is the variable RQ1 studies:

* ``toc_hierarchical``  book title + indented ToC with leaf markers (M5 zero-shot, M8 full STAIR)
* ``toc_flat``          book title + one leaf identifier per line, no numbers or ancestors (M7)
* ``no_toc``            book title only; the model must recall an identifier from its weights (M6 DSI, paper §6)

Every prompt is rendered with the backbone's chat template and split into two token sequences:

* the **prefix**: everything up to the input field, identical for all inputs of one domain (system prompt,
  book title, ToC). Training packs many suffixes after one shared prefix (``training/sft.py``).
* the **suffix**: ``Question: <query>`` (or ``Passage: <text>`` for corpus ingestion), the end of the user turn
  and the assistant header. The model then generates the identifier and the end-of-turn token.

Training and inference both build ``prefix + suffix`` through :class:`PromptBuilder`, so the model is evaluated on
exactly the token sequences it was trained on.
"""

from __future__ import annotations

from functools import lru_cache

SYSTEM = ("You are a search engine for one book. Given a question, reply with the one leaf section of the book "
          "that best answers it. Reply with the section exactly as it is named, and nothing else.")

SYSTEM_NO_TOC = ("You are a search engine for one book. Given a question, reply with the identifier of the one "
                 "section of the book that best answers it, and nothing else.")

PROMPT_STYLES = ("toc_hierarchical", "toc_flat", "no_toc")
INPUT_LABELS = {"question": "Question", "passage": "Passage"}
_SENTINEL = "⁣INPUT⁣"          # invisible marker used only to split the rendered template


def build_messages(style: str, book_title: str, query: str, toc_text: str | None = None) -> list[dict[str, str]]:
    if style not in PROMPT_STYLES:
        raise ValueError(f"unknown prompt style {style!r}; choose from {PROMPT_STYLES}")
    if style == "no_toc":
        return [{"role": "system", "content": SYSTEM_NO_TOC},
                {"role": "user", "content": f"Book: {book_title}\n\n{query}"}]
    if not toc_text:
        raise ValueError(f"style {style!r} needs the ToC text")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Book: {book_title}\n\nTable of contents:\n{toc_text}\n\n{query}"}]


def toc_style_for(prompt_style: str) -> str | None:
    return {"toc_hierarchical": "hierarchical", "toc_flat": "flat", "no_toc": None}[prompt_style]


class PromptBuilder:
    """Token IDs of prompts and targets for one prompt style, ToC set and target scheme."""

    def __init__(self, tokenizer, prompt_style: str, tocs: dict, scheme=None) -> None:
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"unknown prompt style {prompt_style!r}")
        self.tokenizer, self.prompt_style, self.tocs, self.scheme = tokenizer, prompt_style, tocs, scheme
        self.eos_text = "<|im_end|>"
        self.eos_id = tokenizer.convert_tokens_to_ids(self.eos_text)
        self._prefix: dict[str, list[int]] = {}
        self._tail: str | None = None

    def toc_text(self, domain: str) -> str | None:
        toc = self.tocs[domain]
        style = toc_style_for(self.prompt_style)
        if style is None:
            return None
        names = self.scheme.leaf_names(toc) if (style == "flat" and self.scheme is not None) else None
        return toc.render(style, names)

    def _split(self, domain: str) -> tuple[str, str]:
        messages = build_messages(self.prompt_style, self.tocs[domain].book_title, _SENTINEL, self.toc_text(domain))
        rendered = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prefix, tail = rendered.split(_SENTINEL)
        return prefix, tail

    def prefix_ids(self, domain: str) -> list[int]:
        if domain not in self._prefix:
            prefix, tail = self._split(domain)
            self._prefix[domain] = self._encode(prefix)
            self._tail = tail
        return self._prefix[domain]

    def suffix_ids(self, domain: str, text: str, kind: str = "question") -> list[int]:
        self.prefix_ids(domain)
        return self._encode(f"{INPUT_LABELS[kind]}: {text.strip()}{self._tail}")

    def prompt_ids(self, domain: str, text: str, kind: str = "question") -> list[int]:
        return self.prefix_ids(domain) + self.suffix_ids(domain, text, kind)

    def target_ids(self, section_id: str) -> list[int]:
        """Identifier tokens followed by the end-of-turn token (the generation stop)."""
        return self._encode(self.scheme.target(section_id)) + [self.eos_id]

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]
