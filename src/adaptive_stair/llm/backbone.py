"""Loading the shared LLM backbone and beam-search generation (M5 now; M6-M8 in Phase 4)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_BACKBONE = "Qwen/Qwen2.5-1.5B-Instruct"
DEBUG_BACKBONE = "Qwen/Qwen2.5-0.5B-Instruct"


def load_backbone(name: str = DEFAULT_BACKBONE, dtype: str = "bfloat16", device: str | None = None,
                  quantize_4bit: bool = False, adapter_path: str | None = None):
    """Return ``(model, tokenizer)`` in eval mode. ``adapter_path`` loads a PEFT/LoRA adapter on top."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = getattr(torch, dtype)
    kwargs = {"torch_dtype": torch_dtype, "attn_implementation": "sdpa"}
    if quantize_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch_dtype,
                                                           bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = {"": 0}
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if not quantize_4bit:
        model.to(device)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


@dataclass
class Beam:
    text: str
    score: float           # length-normalised log-probability from beam search (HF ``sequences_scores``)


def chat_prompt_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)


def prefix_cache(model, prefix_ids: list[int]):
    """KV cache of a prompt prefix (batch 1), computed once and reused by :func:`beam_generate`.

    Every query of a domain starts with the same prefix (system prompt, book title, ToC). Without a cache, beam
    search copies the whole prompt to every beam and encodes it ``num_beams`` times per query. The prefix never
    attends to later tokens, so reusing its keys and values gives the same result. The cache must be rebuilt
    whenever the weights change.
    """
    import torch
    from transformers import DynamicCache

    with torch.inference_mode():
        cache = DynamicCache()
        model(input_ids=torch.tensor([prefix_ids], device=model.device), past_key_values=cache, use_cache=True)
    return {"ids": list(prefix_ids), "cache": cache}


def beam_generate(model, tokenizer, prompt_ids: list[int], num_beams: int = 10, max_new_tokens: int = 48,
                  prefix_allowed_tokens_fn: Callable | None = None, length_penalty: float = 1.0,
                  eos_token_id: int | list[int] | None = None, cached_prefix: dict | None = None) -> list[Beam]:
    """Return ``num_beams`` beams, best first. With ``prefix_allowed_tokens_fn`` decoding is constrained
    (Phase 4 trie); the function receives only the generated suffix's token IDs. ``cached_prefix`` (from
    :func:`prefix_cache`) must be a strict prefix of ``prompt_ids``; only the rest of the prompt is encoded."""
    import copy

    import torch

    input_ids = torch.tensor([prompt_ids], device=model.device)
    extra = {}
    if cached_prefix is not None:
        n_cached = len(cached_prefix["ids"])
        if n_cached >= len(prompt_ids) or prompt_ids[:n_cached] != cached_prefix["ids"]:
            raise ValueError("cached prefix does not match the prompt")
        cache = copy.deepcopy(cached_prefix["cache"])
        cache.batch_repeat_interleave(num_beams)
        extra["past_key_values"] = cache
    n_prompt = len(prompt_ids)
    constraint = None
    if prefix_allowed_tokens_fn is not None:
        def constraint(_batch_id, ids):
            return prefix_allowed_tokens_fn(ids[n_prompt:].tolist())
    with torch.inference_mode():
        out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                             num_beams=num_beams, num_return_sequences=num_beams, max_new_tokens=max_new_tokens,
                             # "never": stop only when no running beam can beat the finished ones. With True, the
                             # search ends as soon as num_beams hypotheses finish; under a trie, short low-probability
                             # identifiers finish first and a longer, near-certain identifier is lost (found in 4.5).
                             # repetition_penalty=None disables the backbone's default 1.1, so scores are log-probs.
                             do_sample=False, early_stopping="never", length_penalty=length_penalty,
                             output_scores=True, return_dict_in_generate=True,
                             prefix_allowed_tokens_fn=constraint, eos_token_id=eos_token_id,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                             temperature=None, top_p=None, top_k=None, repetition_penalty=None, **extra)
    texts = tokenizer.batch_decode(out.sequences[:, n_prompt:], skip_special_tokens=True)
    scores = out.sequences_scores.float().cpu().tolist()
    return [Beam(t.strip(), s) for t, s in zip(texts, scores)]
