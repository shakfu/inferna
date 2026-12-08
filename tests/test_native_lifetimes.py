"""Wrappers that borrow a native pointer keep its owner alive."""

import gc
import sys

import pytest

import inferna.llama.llama_cpp as cy

GRAMMAR = 'root ::= "yes" | "no"'


def test_vocab_keeps_model_alive(model_path):
    model = cy.LlamaModel(model_path, verbose=False)
    before = sys.getrefcount(model)
    vocab = model.get_vocab()
    assert sys.getrefcount(model) == before + 1
    n_vocab = vocab.n_vocab
    del model
    gc.collect()
    # before the fix the model was freed here and these read freed memory
    assert vocab.n_vocab == n_vocab
    assert vocab.tokenize("hello", add_special=False, parse_special=False)
    del vocab
    gc.collect()


def test_vocab_from_temporary_model(model_path):
    vocab = cy.LlamaModel(model_path, verbose=False).get_vocab()
    gc.collect()
    assert vocab.n_vocab > 0
    del vocab
    gc.collect()


def test_sampler_links_keep_vocab_alive(model_path):
    model = cy.LlamaModel(model_path, verbose=False)
    vocab = model.get_vocab()
    before = sys.getrefcount(vocab)
    sampler = cy.LlamaSampler()
    sampler.add_grammar(vocab, GRAMMAR, "root")
    sampler.add_dry(vocab, 0.8, 1.75, 2, 64, ["\n"])
    sampler.add_infill(vocab)
    assert sys.getrefcount(vocab) == before + 3
    # clones and detached links hold the vocab too
    clone = sampler.clone()
    link = sampler.chain_remove(0)
    assert sys.getrefcount(vocab) == before + 9
    del sampler, clone, link
    gc.collect()
    assert sys.getrefcount(vocab) == before
    del vocab, model
    gc.collect()


def test_chain_remove_refused_while_view_alive():
    """A chain_get() view holds the raw link pointer; removing the link would
    let its new owner free memory the view still reads."""
    sampler = cy.LlamaSampler()
    sampler.add_top_k(40)
    sampler.add_greedy()
    view = sampler.chain_get(0)
    with pytest.raises(RuntimeError, match="chain_get"):
        sampler.chain_remove(0)
    assert view.name() == "top-k"
    del view
    gc.collect()
    link = sampler.chain_remove(0)
    assert link.name() == "top-k"
    assert len(sampler) == 1


def test_grammar_sampler_outlives_its_model_reference(model_path):
    sampler = cy.LlamaSampler()
    sampler.add_grammar(cy.LlamaModel(model_path, verbose=False).get_vocab(), GRAMMAR, "root")
    sampler.add_greedy()
    gc.collect()
    # the grammar link reads the vocab on sample; build a context from a separate model
    model = cy.LlamaModel(model_path, verbose=False)
    params = cy.LlamaContextParams()
    params.n_ctx = 128
    ctx = cy.LlamaContext(model, params)
    vocab = model.get_vocab()
    ctx.decode(cy.llama_batch_get_one(vocab.tokenize("Answer yes or no:", add_special=True, parse_special=False)))
    token = sampler.sample(ctx, -1)
    assert vocab.token_to_piece(token, 0, False) in ("yes", "no", " yes", " no", "y", "n")
    ctx.close()
    del sampler, ctx, model, vocab
    gc.collect()


class TestNoneAndUnboundArguments:
    """Typed arguments must reject None instead of reading a C field from it."""

    def test_vocab_arguments_reject_none(self):
        s = cy.LlamaSampler()
        for call in (
            lambda: s.add_grammar(None, GRAMMAR, "root"),
            lambda: s.add_dry(None, 0.8, 1.75, 2, 64, []),
        ):
            with pytest.raises(TypeError):
                call()

    def test_sample_rejects_none_context(self):
        s = cy.LlamaSampler()
        s.add_greedy()
        with pytest.raises(TypeError):
            s.sample(None, -1)

    def test_attach_threadpool_rejects_none(self, model_path):
        model = cy.LlamaModel(model_path, verbose=False)
        ctx = cy.LlamaContext(model)
        with pytest.raises(TypeError):
            cy.llama_attach_threadpool(ctx, None, None)
        del ctx, model
        gc.collect()


def test_attached_threadpool_kept_alive(model_path):
    # the module-level attach held no reference, so the pools could be freed under the context
    model = cy.LlamaModel(model_path, verbose=False)
    ctx = cy.LlamaContext(model)
    tp = cy.GgmlThreadPool(cy.GgmlThreadPoolParams(2))
    before = sys.getrefcount(tp)
    cy.llama_attach_threadpool(ctx, tp, tp)
    assert sys.getrefcount(tp) > before
    del ctx, model, tp
    gc.collect()
