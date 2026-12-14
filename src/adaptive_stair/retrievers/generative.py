"""Generative ToC retrieval: Model 5 (zero-shot LLM, roadmap 3.10) and inference for the fine-tuned M6-M8
(roadmap 4.6-4.14).

The LLM sees a prompt from :class:`adaptive_stair.llm.prompts.PromptBuilder` and generates section identifiers
with beam search. Each beam is mapped to a section ID with the target scheme's parser. Unmapped beams become
``INVALID::...`` placeholders that keep their rank and never count as a hit (protocol §3), so the invalid-ID rate is
measured rather than hidden. Duplicate IDs are dropped later by the evaluator (first occurrence kept).

* M5 zero-shot is **unconstrained**, as in the paper's zero-shot baseline (``constrained=False``).
* With ``cache_prefix`` (default) the domain's prompt prefix is encoded once at ``fit`` and its KV cache reused,
  so per-query latency covers the question, not re-reading the ToC (same outputs; tested).
* With ``constrained=True`` decoding follows the domain's :class:`TokenTrie`. The beam width is then capped at the
  number of sections of the domain, since there are no more distinct valid outputs; beams with a non-finite score
  (forced through masked tokens) are dropped.
"""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd

from ..llm.backbone import DEFAULT_BACKBONE, beam_generate, load_backbone, prefix_cache
from ..llm.prompts import PromptBuilder
from ..llm.targets import build_scheme
from ..llm.toc_text import DomainToc, build_domain_tocs, invalid_id
from ..llm.trie import build_domain_trie
from .base import Ranking, Retriever


class GenerativeRetriever(Retriever):
    def __init__(self, name: str = "zero_shot_llm", backbone: str = DEFAULT_BACKBONE,
                 prompt_style: str = "toc_hierarchical", target_scheme: str = "title", constrained: bool = False,
                 num_beams: int = 10, max_new_tokens: int = 48, adapter_path: str | None = None,
                 toc: pd.DataFrame | None = None, quantize_4bit: bool = False, scheme_seed: int = 42,
                 model=None, tokenizer=None, cache_prefix: bool = True) -> None:
        super().__init__()
        self.name, self.backbone, self.prompt_style = name, backbone, prompt_style
        self.target_scheme, self.constrained, self.scheme_seed = target_scheme, constrained, scheme_seed
        self.num_beams, self.max_new_tokens, self.adapter_path = num_beams, max_new_tokens, adapter_path
        self.quantize_4bit, self.cache_prefix = quantize_4bit, cache_prefix
        self.prefix_caches: dict = {}
        self.toc_table = toc
        self.model, self.tokenizer = model, tokenizer          # pass a loaded model to reuse it (training eval)
        self.tocs: dict[str, DomainToc] = {}
        self.builder: PromptBuilder | None = None
        self.parsers: dict = {}
        self.tries: dict = {}
        self.match_counts: Counter = Counter()

    def params(self) -> dict:
        return {"backbone": self.backbone, "prompt_style": self.prompt_style, "target_scheme": self.target_scheme,
                "constrained": self.constrained, "num_beams": self.num_beams, "max_new_tokens": self.max_new_tokens,
                "adapter_path": self.adapter_path, "quantize_4bit": self.quantize_4bit}

    def _fit(self, documents: pd.DataFrame) -> None:
        if self.toc_table is None:
            raise ValueError("GenerativeRetriever needs the ToC table (toc.parquet)")
        import torch
        self.tocs = build_domain_tocs(self.toc_table)
        scheme = build_scheme(self.target_scheme, self.tocs, self.scheme_seed)
        self.parsers = {d: scheme.parser(t) for d, t in self.tocs.items()}
        if self.model is None:
            self.model, self.tokenizer = load_backbone(self.backbone, adapter_path=self.adapter_path,
                                                       quantize_4bit=self.quantize_4bit)
        self.builder = PromptBuilder(self.tokenizer, self.prompt_style, self.tocs, scheme)
        if self.constrained:
            self.tries = {d: build_domain_trie(self.builder, t) for d, t in self.tocs.items()}
            longest = max(t.max_length for t in self.tries.values())
            if longest > self.max_new_tokens:
                raise ValueError(f"max_new_tokens={self.max_new_tokens} would truncate identifiers of "
                                 f"{longest} tokens")
        if self.cache_prefix:
            # the per-domain prompt prefix (ToC) is encoded once here, like building an index, and reused per query
            self.prefix_caches = {d: prefix_cache(self.model, self.builder.prefix_ids(d)) for d in self.tocs}
        self.stats.n_units = len(documents)
        self.stats.index_bytes = 0          # model-based index: the corpus lives in the weights / prompt
        self.stats.details = {
            "prompt_prefix_tokens_by_domain": {d: len(self.builder.prefix_ids(d)) for d in self.tocs},
            "model_parameters": int(sum(p.numel() for p in self.model.parameters())),
            "device": str(self.model.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "longest_identifier_tokens": max((t.max_length for t in self.tries.values()), default=None),
        }

    def reset_diagnostics(self) -> None:
        self.match_counts = Counter()

    def retrieve(self, query: str, domain: str, k: int = 10) -> Ranking:
        trie = self.tries.get(domain)
        beams = self.num_beams
        if trie is not None:
            beams = min(beams, trie.n_sequences)
        generated = beam_generate(self.model, self.tokenizer, self.builder.prompt_ids(domain, query),
                                  num_beams=max(beams, 1), max_new_tokens=self.max_new_tokens,
                                  prefix_allowed_tokens_fn=trie, eos_token_id=self.builder.eos_id,
                                  cached_prefix=self.prefix_caches.get(domain))
        parser = self.parsers[domain]
        ids, scores, raw, matches = [], [], [], []
        for beam in generated:
            if not math.isfinite(beam.score):
                continue
            parsed = parser.parse(beam.text)
            self.match_counts[parsed.match] += 1
            ids.append(parsed.section_id or invalid_id(beam.text))
            scores.append(beam.score)
            raw.append(beam.text)
            matches.append(parsed.match)
        return Ranking(ids[:k], scores[:k], extra={"raw_outputs": raw[:k], "match": matches[:k]})
