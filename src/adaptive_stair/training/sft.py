"""Supervised fine-tuning data for the generative retrievers (roadmap 4.2-4.3).

**Examples.** Two kinds, both mapped to the gold section's identifier (``targets.py``):

* ``question``: a SearchTome training question (``train_eligible`` only; dev and test questions are never used).
* ``passage``: a window of a section's own text (corpus ingestion, the DSI "indexing" task and the paper's
  corpus-knowledge ingestion). Windows are consecutive runs of ``passage_words`` whitespace words
  (:func:`word_partitions`); the last window of a section is shorter, so every word of the corpus appears in exactly
  one passage (tested). The corpus is the retrieval index, not held-out data.

  In finance and law some rows start with the tail of the previous section (``boundary_misaligned``, protocol §7).
  Passages that end before the row's own heading therefore teach text of the previous section under this section's
  identifier. The published rows are kept as they are; :func:`passages_before_heading` counts these passages for the
  training log, and the boundary sensitivity breakdown reports the association.

**Label masking.** Only the identifier tokens and the end-of-turn token carry loss; the prompt never does.

**Shared-prefix packing.** All examples of one domain share the same prompt prefix (system prompt, book title and,
for M7/M8, the whole ToC: up to ~2k tokens). A packed batch is one sequence::

    [prefix][suffix_1 target_1][suffix_2 target_2] ... [suffix_B target_B]

with a block attention mask: the prefix is causal; segment *i* attends to the prefix and causally to itself, never to
other segments. Position IDs restart after the prefix for every segment. Each segment therefore sees exactly the
tokens and positions it would see as a separate sequence, so the loss and gradients equal those of B separate
examples (tested in ``tests/test_generative.py``), while the long prefix is computed once instead of B times.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd

from ..retrievers.chunking import word_partitions

IGNORE = -100


@dataclass(frozen=True)
class Example:
    uid: str
    domain: str
    kind: str                # "question" or "passage"
    section_id: str
    suffix_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


def build_examples(builder, queries: pd.DataFrame, documents: pd.DataFrame | None = None,
                   passage_words: int = 128) -> list[Example]:
    """Question examples from ``queries`` (must be training queries) and, if ``documents`` is given, passages."""
    if not queries.empty and set(queries["split"]) != {"train"}:
        raise ValueError("training examples may only come from the train split")
    examples = []
    for row in queries.itertuples(index=False):
        examples.append(Example(row.query_uid, row.domain, "question", row.gold_section_id,
                                tuple(builder.suffix_ids(row.domain, row.query, "question")),
                                tuple(builder.target_ids(row.gold_section_id))))
    if documents is not None:
        for row in documents.itertuples(index=False):
            for i, passage in enumerate(word_partitions(row.text, passage_words)):
                examples.append(Example(f"{row.section_id}#p{i}", row.domain, "passage", row.section_id,
                                        tuple(builder.suffix_ids(row.domain, passage, "passage")),
                                        tuple(builder.target_ids(row.section_id))))
    return examples


def passages_before_heading(documents: pd.DataFrame, passage_words: int) -> dict[str, int]:
    """Per domain, the number of passages whose text ends before their section's own heading."""
    counts: dict[str, int] = {}
    for row in documents.itertuples(index=False):
        share = row.pre_heading_share
        if share is None or pd.isna(share) or share <= 0:
            continue
        heading_char = share * len(row.text)
        end = 0
        for passage in word_partitions(row.text, passage_words):
            end += len(passage) + 1
            if end - 1 <= heading_char:
                counts[row.domain] = counts.get(row.domain, 0) + 1
    return dict(sorted(counts.items()))


def pack_batches(examples: list[Example], per_batch: int, seed: int) -> list[list[Example]]:
    """Group by domain, shuffle within domain, cut into batches of ``per_batch`` segments, shuffle batch order.

    The number of batches depends only on the examples and ``per_batch``, not on the prompt style, so M6, M7 and M8
    take the same number of optimizer steps on the same examples (matched training budget, roadmap 4.14).
    """
    rng = random.Random(seed)
    by_domain: dict[str, list[Example]] = {}
    for example in examples:
        by_domain.setdefault(example.domain, []).append(example)
    batches = []
    for domain in sorted(by_domain):
        items = by_domain[domain][:]
        rng.shuffle(items)
        batches += [items[i:i + per_batch] for i in range(0, len(items), per_batch)]
    rng.shuffle(batches)
    return batches


@dataclass
class PackedBatch:
    input_ids: list[int]
    position_ids: list[int]
    segment_ids: list[int]           # -1 for the prefix, i for segment i
    target_positions: list[int]      # positions whose token carries loss
    n_targets: int

    def __len__(self) -> int:
        return len(self.input_ids)


def pack(prefix_ids: list[int], batch: list[Example]) -> PackedBatch:
    input_ids, positions, segments, targets = list(prefix_ids), list(range(len(prefix_ids))), [-1] * len(prefix_ids), []
    for i, example in enumerate(batch):
        start = len(input_ids)
        seq = list(example.suffix_ids) + list(example.target_ids)
        input_ids += seq
        positions += range(len(prefix_ids), len(prefix_ids) + len(seq))
        segments += [i] * len(seq)
        targets += range(start + len(example.suffix_ids), start + len(seq))
    return PackedBatch(input_ids, positions, segments, targets, len(targets))


def block_mask(segment_ids, dtype, device):
    """Additive 4D mask ``(1, 1, L, L)``: 0 where attention is allowed, the dtype minimum elsewhere."""
    import torch

    seg = torch.tensor(segment_ids, device=device)
    n = seg.numel()
    causal = torch.ones(n, n, dtype=torch.bool, device=device).tril()
    same_or_prefix = (seg[None, :] == -1) | (seg[None, :] == seg[:, None])
    allowed = causal & same_or_prefix
    mask = torch.zeros(n, n, dtype=dtype, device=device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


def packed_loss(model, packed: PackedBatch, reduction: str = "mean"):
    """Cross-entropy over the target tokens of a packed batch. ``model`` is a causal LM (optionally PEFT-wrapped).

    Logits are computed only at the positions that predict a target token, which avoids materialising the
    ``L x vocab`` logit matrix for the long prompt.
    """
    import torch
    import torch.nn.functional as F

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = next(model.parameters()).device
    dtype = next(p for p in base.parameters() if p.is_floating_point()).dtype
    input_ids = torch.tensor([packed.input_ids], device=device)
    position_ids = torch.tensor([packed.position_ids], device=device)
    mask = block_mask(packed.segment_ids, dtype if dtype in (torch.float16, torch.bfloat16, torch.float32)
                      else torch.bfloat16, device)
    hidden = base.model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                        use_cache=False).last_hidden_state[0]
    targets = torch.tensor(packed.target_positions, device=device)
    logits = base.lm_head(hidden[targets - 1]).float()
    return F.cross_entropy(logits, input_ids[0, targets], reduction=reduction)
