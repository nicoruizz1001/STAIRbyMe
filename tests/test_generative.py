"""Phase 4: target schemes, prompt/target tokenisation, label masking, packing and constrained decoding
(roadmap 4.2, 4.3, 4.11-4.13)."""

import pandas as pd
import pytest

from adaptive_stair.llm.prompts import PromptBuilder
from adaptive_stair.llm.targets import ExactParser, build_scheme, unique_names
from adaptive_stair.llm.toc_text import build_domain_tocs
from adaptive_stair.llm.trie import TokenTrie, build_domain_trie
from adaptive_stair.training.sft import Example, block_mask, build_examples, pack, pack_batches

from test_retrievers import TOC

EOS = 99


# ------------------------------------------------------------------ trie (4.11-4.13)

def test_trie_shared_prefixes_and_eos_only_at_identifier_end():
    # "1.1" = [1, 2]; "1.10" = [1, 2, 3] share a prefix
    trie = TokenTrie([[1, 2, EOS], [1, 2, 3, EOS], [4, EOS]], EOS)
    assert trie.allowed([]) == [1, 4]
    assert trie.allowed([1]) == [2]
    assert trie.allowed([1, 2]) == [3, EOS]            # may stop ("1.1") or continue ("1.10")
    assert trie.allowed([1, 2, 3]) == [EOS]
    assert trie.max_length == 4 and trie.n_sequences == 3


def test_trie_finished_and_off_trie_prefixes_only_allow_eos():
    trie = TokenTrie([[1, 2, EOS]], EOS)
    assert trie.allowed([1, 2, EOS]) == [EOS]
    assert trie.allowed([7]) == [EOS]


def test_trie_contains_only_complete_identifiers():
    trie = TokenTrie([[1, 2, EOS], [1, 2, 3, EOS]], EOS)
    assert trie.contains([1, 2, EOS]) and trie.contains([1, 2, 3, EOS])
    assert not trie.contains([1, 2]) and not trie.contains([1, 3, EOS])


@pytest.mark.parametrize("seqs", [[], [[1, 2]], [[1, EOS, 2, EOS]]])
def test_trie_rejects_empty_or_malformed_candidates(seqs):
    with pytest.raises(ValueError):
        TokenTrie(seqs, EOS)


# ------------------------------------------------------------------ target schemes

def test_schemes_are_unique_and_deterministic():
    tocs = build_domain_tocs(TOC)
    dsi = build_scheme("dsi", tocs, seed=1)
    assert dsi.names == build_scheme("dsi", tocs, seed=1).names
    assert dsi.names != build_scheme("dsi", tocs, seed=2).names
    codes = list(dsi.names["soil"].values())
    assert len(set(codes)) == 3 and all(c.isdigit() and len(c) == 3 for c in codes)
    assert build_scheme("heading", tocs).target("soil/1.2") == "Soil horizons"
    assert build_scheme("title", tocs).target("soil/1.2") == "1.2 Soil horizons"


def test_duplicate_headings_get_unique_names():
    assert unique_names(["Summary", "Intro", "summary", "Summary"]) == ["Summary", "Intro", "summary (2)", "Summary (3)"]


def test_exact_parser():
    parser = ExactParser("soil", {"soil/1.1": "417", "soil/1.2": "Soil horizons"})
    assert parser.parse(" soil  HORIZONS \nmore").section_id == "soil/1.2"
    assert parser.parse("417").section_id == "soil/1.1"
    assert parser.parse("418").section_id is None
    assert parser.parse("").match == "invalid"


# ------------------------------------------------------------------ packing and masks

def _ex(i, domain, n_suffix, n_target):
    return Example(f"q{i}", domain, "question", f"{domain}/1", tuple(range(10, 10 + n_suffix)),
                   tuple(range(50, 50 + n_target - 1)) + (EOS,))


def test_pack_positions_segments_and_targets():
    packed = pack([1, 2, 3], [_ex(0, "a", 2, 2), _ex(1, "a", 1, 3)])
    assert packed.input_ids == [1, 2, 3, 10, 11, 50, EOS, 10, 50, 51, EOS]
    assert packed.position_ids == [0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6]          # restart after the prefix
    assert packed.segment_ids == [-1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1]
    assert packed.target_positions == [5, 6, 8, 9, 10]                        # prompt tokens carry no loss
    assert packed.n_targets == 5


def test_block_mask_isolates_segments():
    import torch
    mask = block_mask([-1, -1, 0, 0, 1], torch.float32, "cpu")[0, 0]
    allowed = (mask == 0).int().tolist()
    assert allowed == [[1, 0, 0, 0, 0],
                       [1, 1, 0, 0, 0],
                       [1, 1, 1, 0, 0],
                       [1, 1, 1, 1, 0],
                       [1, 1, 0, 0, 1]]      # segment 1 sees the prefix and itself, not segment 0


def test_pack_batches_same_domain_and_deterministic():
    examples = [_ex(i, d, 2, 2) for i, d in enumerate(["a"] * 5 + ["b"] * 3)]
    batches = pack_batches(examples, per_batch=2, seed=0)
    assert all(len({e.domain for e in b}) == 1 for b in batches)
    assert sorted(len(b) for b in batches) == [1, 1, 2, 2, 2]
    assert [[e.uid for e in b] for b in batches] == [[e.uid for e in b] for b in pack_batches(examples, 2, 0)]


def test_build_examples_refuses_non_training_queries():
    class _B:
        def suffix_ids(self, *a): return [1]
        def target_ids(self, s): return [2, EOS]
    dev = pd.DataFrame({"query_uid": ["x"], "domain": ["soil"], "split": ["dev"], "query": ["q"],
                        "gold_section_id": ["soil/1.1"]})
    with pytest.raises(ValueError):
        build_examples(_B(), dev)


# ------------------------------------------------------------------ real tokenizer (needs the cached Qwen tokenizer)

@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not cached")


@pytest.mark.parametrize("style, scheme", [("toc_hierarchical", "title"), ("toc_flat", "heading"), ("no_toc", "dsi")])
def test_split_prompt_tokenises_like_the_full_conversation(tokenizer, style, scheme):
    tocs = build_domain_tocs(TOC)
    s = build_scheme(scheme, tocs)
    builder = PromptBuilder(tokenizer, style, tocs, s)
    query = "What are the layers of soil called?"
    ids = builder.prompt_ids("soil", query) + builder.target_ids("soil/1.2")
    # the same conversation rendered in one piece by the chat template
    from adaptive_stair.llm.prompts import build_messages
    messages = build_messages(style, "Intro to Soil", f"Question: {query}", builder.toc_text("soil"))
    messages.append({"role": "assistant", "content": s.target("soil/1.2")})
    full = tokenizer.apply_chat_template(messages, tokenize=True)
    assert ids == full[:len(ids)]
    assert full[len(ids):] == tokenizer("\n", add_special_tokens=False)["input_ids"]
    if style == "toc_flat":
        assert "1.2" not in tokenizer.decode(builder.prefix_ids("soil"))     # no numbering leaks into M7
    if style == "no_toc":
        assert "Soil horizons" not in tokenizer.decode(builder.prefix_ids("soil"))


def test_real_trie_accepts_exactly_the_targets(tokenizer):
    tocs = build_domain_tocs(TOC)
    builder = PromptBuilder(tokenizer, "toc_hierarchical", tocs, build_scheme("title", tocs))
    trie = build_domain_trie(builder, tocs["soil"])
    assert trie.n_sequences == 3
    for sid in tocs["soil"].leaf_ids:
        assert trie.contains(builder.target_ids(sid))
    assert not trie.contains(builder._encode("1.3 Soil air") + [builder.eos_id])


# ------------------------------------------------------------------ packed loss == separate losses (GPU)

@pytest.mark.gpu
def test_packed_loss_equals_separate_examples(tokenizer):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from transformers import AutoModelForCausalLM
    from adaptive_stair.training.sft import packed_loss
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32,
                                                 attn_implementation="sdpa", local_files_only=True).cuda().eval()
    tocs = build_domain_tocs(TOC)
    builder = PromptBuilder(tokenizer, "toc_hierarchical", tocs, build_scheme("title", tocs))
    queries = pd.DataFrame({"query_uid": ["a", "b", "c"], "domain": "soil", "split": "train",
                            "query": ["What is texture?", "Name the soil horizons.", "How does water drain?"],
                            "gold_section_id": ["soil/1.1", "soil/1.2", "soil/2.1"]})
    examples = build_examples(builder, queries)
    prefix = builder.prefix_ids("soil")
    with torch.no_grad():
        packed = packed_loss(model, pack(prefix, examples), reduction="sum").item()
        separate, n = 0.0, 0
        for e in examples:
            ids = torch.tensor([prefix + list(e.suffix_ids) + list(e.target_ids)], device="cuda")
            labels = ids.clone()
            labels[0, :len(prefix) + len(e.suffix_ids)] = -100
            out = model(input_ids=ids, labels=labels)
            separate += out.loss.item() * len(e.target_ids)
            n += len(e.target_ids)
    assert packed == pytest.approx(separate, rel=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("constrained", [True, False])
def test_prefix_cache_gives_the_same_beams(tokenizer, constrained):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from transformers import AutoModelForCausalLM
    from adaptive_stair.llm.backbone import beam_generate, prefix_cache
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32,
                                                 attn_implementation="sdpa", local_files_only=True).cuda().eval()
    tocs = build_domain_tocs(TOC)
    builder = PromptBuilder(tokenizer, "toc_hierarchical", tocs, build_scheme("title", tocs))
    trie = build_domain_trie(builder, tocs["soil"]) if constrained else None
    ids = builder.prompt_ids("soil", "Which layers make up a soil profile?")
    kwargs = dict(num_beams=3, max_new_tokens=16, prefix_allowed_tokens_fn=trie, eos_token_id=builder.eos_id)
    plain = beam_generate(model, tokenizer, ids, **kwargs)
    cache = prefix_cache(model, builder.prefix_ids("soil"))
    cached = beam_generate(model, tokenizer, ids, cached_prefix=cache, **kwargs)
    again = beam_generate(model, tokenizer, ids, cached_prefix=cache, **kwargs)     # cache is not mutated
    assert [b.text for b in cached] == [b.text for b in plain] == [b.text for b in again]
    assert [b.score for b in cached] == pytest.approx([b.score for b in plain], abs=1e-3)
    with pytest.raises(ValueError):
        beam_generate(model, tokenizer, [1, 2, 3], cached_prefix=cache, **kwargs)


# ------------------------------------------------------------------ fixes from the 2026-12-14 review

def test_word_partitions_use_every_word_exactly_once():
    from adaptive_stair.retrievers.chunking import word_partitions
    text = " ".join(f"w{i}" for i in range(385))
    parts = word_partitions(text, 128)
    assert [len(p.split()) for p in parts] == [128, 128, 128, 1]      # last one shorter, not moved back
    assert " ".join(parts).split() == text.split()
    assert word_partitions("", 128) == []


def test_passages_do_not_overlap_and_cover_each_section():
    class _B:
        def suffix_ids(self, domain, text, kind): return [len(text)]
        def target_ids(self, s): return [2, EOS]
    docs = pd.DataFrame({"section_id": ["soil/1.1"], "domain": ["soil"],
                         "text": [" ".join(f"w{i}" for i in range(300))]})
    empty = pd.DataFrame(columns=["query_uid", "domain", "split", "query", "gold_section_id"])
    examples = build_examples(_B(), empty, docs, passage_words=128)
    assert [e.kind for e in examples] == ["passage"] * 3
    from adaptive_stair.retrievers.chunking import word_partitions
    assert sum(len(p.split()) for p in word_partitions(docs.text[0], 128)) == 300


def test_passages_before_heading_counts_previous_section_tails():
    from adaptive_stair.training.sft import passages_before_heading
    tail = " ".join(["tail"] * 10)               # 10 words of the previous section, then this section's heading
    text = f"{tail} 1.2 Heading " + " ".join(["body"] * 20)
    docs = pd.DataFrame({"section_id": ["law/1.2", "law/1.3"], "domain": ["law", "law"], "text": [text, "x y z"],
                         "pre_heading_share": [len(tail) / len(text), 0.0]})
    assert passages_before_heading(docs, 5) == {"law": 2}     # two 5-word passages lie entirely in the tail


def test_replace_dir_swaps_whole_checkpoints_and_recovers(tmp_path):
    from adaptive_stair.training.trainer import _fresh_tmp, _recover_dir, _replace_dir
    final = tmp_path / "last"
    for epoch in (1, 2):
        tmp = _fresh_tmp(final)
        (tmp / "adapter").write_text(f"a{epoch}")
        (tmp / "optimizer.pt").write_text(f"o{epoch}")
        _replace_dir(tmp, final)
        assert {p.name: p.read_text() for p in final.iterdir()} == {"adapter": f"a{epoch}", "optimizer.pt": f"o{epoch}"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["last"]
    final.rename(tmp_path / "last.old")           # crash between the two renames
    _recover_dir(final)
    assert (final / "adapter").read_text() == "a2"


def test_trim_step_log_drops_the_interrupted_epoch(tmp_path):
    from adaptive_stair.training.trainer import trim_step_log
    log = tmp_path / "train_log.csv"
    pd.DataFrame({"epoch": [1, 1, 2, 2, 3], "step": [1, 2, 1, 2, 1]}).to_csv(log, index=False)
    trim_step_log(log, last_finished_epoch=2)
    assert pd.read_csv(log)["epoch"].tolist() == [1, 1, 2, 2]


def test_dev_evaluate_puts_the_model_in_eval_mode_before_caching(monkeypatch):
    import adaptive_stair.training.trainer as trainer

    class _Model:
        training = True
        config = type("C", (), {"use_cache": False})()
        def eval(self): self.training = False

    seen = {}

    class _Retriever:
        def __init__(self, model, **kwargs): self.model = model
        def fit(self, documents):
            seen["training_during_fit"] = self.model.training
            seen["use_cache_during_fit"] = self.model.config.use_cache
            return self

    monkeypatch.setattr(trainer, "GenerativeRetriever", _Retriever)
    monkeypatch.setattr(trainer, "evaluate", lambda *a, **k: "scored")
    model = _Model()
    cfg = {"prompt_style": "toc_hierarchical", "target_scheme": "title"}
    ecfg = {"constrained": True, "num_beams": 2, "max_new_tokens": 8, "depth": 10}
    assert trainer.dev_evaluate(model, None, cfg, ecfg, None, None, None, "b", 42) == "scored"
    assert seen == {"training_during_fit": False, "use_cache_during_fit": True}
    assert model.config.use_cache is False


def test_runner_ignores_warmup_in_diagnostics():
    from adaptive_stair.eval.runner import run_retriever
    from adaptive_stair.retrievers.base import Ranking, Retriever

    class _Counting(Retriever):
        name = "counting"
        def _fit(self, documents): pass
        def reset_diagnostics(self): self.calls = 0
        def retrieve(self, query, domain, k=10):
            self.calls = getattr(self, "calls", 0) + 1
            return Ranking([f"{domain}/1"], [0.0], extra={"match": ["title"]})

    docs = pd.DataFrame({"section_id": ["d/1"], "domain": ["d"], "title": ["t"], "text": ["x"]})
    queries = pd.DataFrame({"query_uid": ["a", "b", "c"], "domain": "d", "query": ["q1", "q2", "q3"],
                            "gold_section_id": "d/1"})
    retriever = _Counting().fit(docs)
    run_retriever(retriever, queries, warmup=2)
    assert retriever.calls == 3


def test_strict_validity_counts_number_matches_as_invalid():
    from adaptive_stair.eval.metrics import validity_summary
    preds = pd.DataFrame({"domain": ["a", "a", "b", "b"],
                          "extra": [{"match": ["title", "invalid"]}, {"match": ["number"]},
                                    '{"match": ["invalid"]}', {"match": ["exact"]}]})
    v = validity_summary(preds)
    assert v["strict_invalid_rate@1"]["micro"] == 0.5          # number + invalid
    assert v["lenient_invalid_rate@1"]["micro"] == 0.25        # invalid only
    assert v["number_match_rate@1"]["per_domain"] == {"a": 0.5, "b": 0.0}
    assert v["strict_invalid_rate@1"]["macro"] == 0.5
    assert validity_summary(pd.DataFrame({"domain": ["a"], "extra": [None]})) is None


def test_seed_summaries_are_kept_apart(tmp_path):
    import json as _json
    from adaptive_stair.eval.report import load_seed_summaries
    for model, seed in (("m8_stair", 42), ("m8_stair", 7)):
        d = tmp_path / model / f"seed{seed}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(_json.dumps({"seed": seed}))
    loaded = load_seed_summaries(tmp_path)
    assert loaded == {"m8_stair": {"seed": 42}, "m8_stair seed7": {"seed": 7}}
