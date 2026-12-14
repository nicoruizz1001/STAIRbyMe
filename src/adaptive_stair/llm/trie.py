"""Constrained decoding over valid section identifiers (roadmap 4.11-4.13).

A :class:`TokenTrie` holds the token sequences of every identifier of one domain, each ending with the
end-of-turn token. During beam search ``prefix_allowed_tokens_fn`` returns the children of the trie node reached
by the tokens generated so far, so every finished beam is exactly one valid identifier:

* shared prefixes (``1.1 …`` and ``1.10 …``, or ``Soil`` and ``Soil water``) branch inside the trie;
* the end-of-turn token is allowed only where a complete identifier ends;
* identifiers are tokenised exactly as in training (:meth:`PromptBuilder.target_ids`), so the trie paths are the
  sequences the model learned;
* a generated prefix that is not in the trie (which constrained decoding never produces) gets only the
  end-of-turn token, so the beam stops and the parser marks it invalid instead of crashing.

Validity is not relevance: a constrained output is always *a* section of the book, and whether it is the right one
is measured separately by Recall@k.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


class TokenTrie:
    def __init__(self, sequences: Iterable[Sequence[int]], eos_id: int) -> None:
        self.eos_id = eos_id
        self.root: dict[int, dict] = {}
        self.n_sequences = 0
        self.max_length = 0
        for seq in sequences:
            seq = list(seq)
            if not seq or seq[-1] != eos_id:
                raise ValueError("every identifier sequence must end with the end-of-turn token")
            if eos_id in seq[:-1]:
                raise ValueError("the end-of-turn token may only appear at the end")
            node = self.root
            for token in seq:
                node = node.setdefault(token, {})
            self.n_sequences += 1
            self.max_length = max(self.max_length, len(seq))
        if self.n_sequences == 0:
            raise ValueError("empty candidate set")

    def allowed(self, prefix: Sequence[int]) -> list[int]:
        node = self.root
        for token in prefix:
            if token == self.eos_id:
                return [self.eos_id]        # finished: keep padding with end-of-turn
            node = node.get(token)
            if node is None:
                return [self.eos_id]        # off-trie (cannot happen when constrained): stop
        return sorted(node) or [self.eos_id]

    def contains(self, seq: Sequence[int]) -> bool:
        node = self.root
        for token in seq:
            node = node.get(token)
            if node is None:
                return False
        return not node                     # a complete sequence ends in an empty node (after eos)

    def __call__(self, prefix: Sequence[int]) -> list[int]:
        return self.allowed(prefix)


def build_domain_trie(builder, domain_toc) -> TokenTrie:
    """Trie of every leaf identifier of one domain, tokenised by ``builder`` (a :class:`PromptBuilder`)."""
    return TokenTrie((builder.target_ids(s) for s in domain_toc.leaf_ids), builder.eos_id)
