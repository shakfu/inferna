"""inferna.core: Model, Session.generate, the sampler builder."""

import gc
import threading

import pytest

import inferna.llama.llama_cpp as cy
from inferna import core

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def model(model_path):
    cy.disable_logging()
    return core.Model(model_path)


@pytest.fixture
def session(model):
    s = core.Session(model, n_ctx=512)
    yield s
    s.close()


def greedy():
    o = core.SamplerOptions()
    o.temperature = 0.0
    return o


def reference_greedy(model_path, prompt, n):
    """The same generation through the low-level bindings."""
    m = cy.LlamaModel(model_path, verbose=False)
    p = cy.LlamaContextParams()
    p.n_ctx = 512
    ctx = cy.LlamaContext(m, p)
    vocab = m.get_vocab()
    toks = vocab.tokenize(prompt, add_special=True, parse_special=True)
    chain = cy.LlamaSampler()
    chain.add_greedy()
    ctx.decode(cy.llama_batch_get_one(toks, 0))
    out = []
    for i in range(n):
        t = chain.sample(ctx, -1)
        if vocab.is_eog(t):
            break
        out.append(t)
        ctx.decode(cy.llama_batch_get_one([t], len(toks) + i))
    return out


@pytest.mark.cpu_exact
def test_greedy_matches_low_level_loop(model, model_path, session):
    r = session.generate(PROMPT, greedy(), max_tokens=16)
    assert r.tokens == reference_greedy(model_path, PROMPT, 16)
    assert r.finish_reason == "length"
    assert r.n_prompt == len(model.tokenize(PROMPT, True, True))


def test_on_token_pieces_concatenate_to_text(session):
    pieces = []
    r = session.generate(PROMPT, greedy(), max_tokens=16, on_token=pieces.append)
    assert "".join(pieces) == r.text
    assert r.text.startswith(" Paris")


def test_text_is_detokenized_tokens(model, session):
    r = session.generate("Write hello in Japanese and Chinese:", greedy(), max_tokens=24)
    assert r.text == model.detokenize(r.tokens, special=True)


def test_stop_string_is_excluded(session):
    r = session.generate(PROMPT, greedy(), max_tokens=24, stop=["."])
    assert r.text == " Paris"
    assert r.finish_reason == "stop"


def test_stop_string_across_pieces(session):
    full = session.generate(PROMPT, greedy(), max_tokens=24).text
    cut = full.index("Eiffel")
    pieces = []
    r = session.generate(PROMPT, greedy(), max_tokens=24, stop=["Eiffel Tower"], on_token=pieces.append)
    assert r.text == full[:cut]
    assert "".join(pieces) == r.text


def test_earliest_of_several_stop_strings_wins(session):
    full = session.generate(PROMPT, greedy(), max_tokens=24).text
    r = session.generate(PROMPT, greedy(), max_tokens=24, stop=["Tower", "Eiffel"])
    assert r.text == full[: full.index("Eiffel")]
    assert r.finish_reason == "stop"


def test_eog_finishes_with_stop(model, session):
    eot = next(t for t in range(model.n_vocab) if model.is_eog(t))
    o = greedy()
    o.logit_bias = [(eot, 100.0)]
    r = session.generate(PROMPT, o, max_tokens=8)
    assert (r.text, r.tokens, r.finish_reason) == ("", [], "stop")


def test_prompt_cache_reuses_prefix(model, session):
    a = session.generate(PROMPT, greedy(), max_tokens=8)
    b = session.generate(PROMPT + a.text + " It", greedy(), max_tokens=8)
    assert b.n_cached >= a.n_prompt
    fresh = core.Session(model, n_ctx=512).generate(PROMPT + a.text + " It", greedy(), max_tokens=8)
    assert b.tokens == fresh.tokens
    session.reset()
    assert session.generate(PROMPT, greedy(), max_tokens=1).n_cached == 0


def test_seeded_sampling_is_reproducible(model):
    o = core.SamplerOptions()
    o.seed = 1234
    runs = [core.Session(model, n_ctx=512).generate(PROMPT, o, max_tokens=12).tokens for _ in range(2)]
    assert runs[0] == runs[1]


def test_logprobs(session):
    r = session.generate(PROMPT, greedy(), max_tokens=4, top_logprobs=3)
    assert len(r.logprobs) == len(r.tokens)
    for tok, (lp_tok, piece, lp, top) in zip(r.tokens, r.logprobs):
        assert lp_tok == tok and lp <= 0.0 and isinstance(piece, str)
        assert [t[0] for t in top][0] == tok  # greedy picks the top token
        assert [t[2] for t in top] == sorted((t[2] for t in top), reverse=True)
    assert session.generate(PROMPT, greedy(), max_tokens=2).logprobs is None


def test_grammar(session):
    o = greedy()
    o.grammar = 'root ::= "yes" | "no"'
    r = session.generate("Is the sky blue? Answer:", o, max_tokens=8)
    assert r.text in ("yes", "no")


@pytest.mark.parametrize(
    "field, value",
    [("grammar", "root ::= ["), ("logit_bias", [(10**9, 1.0)]), ("mirostat", 3)],
)
def test_invalid_sampler_options_raise(session, field, value):
    o = greedy()
    setattr(o, field, value)
    with pytest.raises(ValueError):
        session.generate(PROMPT, o, max_tokens=1)


# llama.cpp rounds a small n_ctx up, so size against session.n_ctx.
def test_prompt_too_long_raises(model):
    s = core.Session(model, n_ctx=64)
    with pytest.raises(ValueError, match="does not fit"):
        s.generate("word " * (s.n_ctx + 8), greedy(), max_tokens=1)


def test_context_full_finishes_with_length(model):
    s = core.Session(model, n_ctx=64)
    r = s.generate("word " * (s.n_ctx - 8), greedy(), max_tokens=64)
    assert r.finish_reason == "length"
    # the last token is sampled from the last position's logits but not decoded
    assert r.n_prompt + len(r.tokens) == s.n_ctx + 1
    assert len(s.cached_tokens) == s.n_ctx


def test_callback_exception_propagates(session):
    def boom(piece):
        raise KeyError("stop here")

    with pytest.raises(KeyError, match="stop here"):
        session.generate(PROMPT, greedy(), max_tokens=8, on_token=boom)
    assert session.generate(PROMPT, greedy(), max_tokens=2).finish_reason == "length"


def test_callback_reentry_raises(session):
    with pytest.raises(RuntimeError, match="Session is in use"):
        session.generate(PROMPT, greedy(), max_tokens=4, on_token=lambda p: session.n_ctx)


def test_cancel_from_callback_and_thread(session):
    r = session.generate(PROMPT, greedy(), max_tokens=64, on_token=lambda p: session.cancel())
    assert r.finish_reason == "cancelled" and len(r.tokens) == 1

    started = threading.Event()
    t = threading.Thread(target=lambda: (started.wait(), session.cancel()))
    t.start()
    r = session.generate(PROMPT, greedy(), max_tokens=10_000, on_token=lambda p: started.set())
    t.join()
    assert r.finish_reason in ("cancelled", "length")
    # a cancel before generate() does not carry over
    session.cancel()
    assert session.generate(PROMPT, greedy(), max_tokens=2).finish_reason == "length"


def test_close(model):
    s = core.Session(model, n_ctx=64)
    s.close()
    s.close()
    assert not s.is_valid
    with pytest.raises(RuntimeError, match="closed"):
        s.generate(PROMPT, max_tokens=1)


def test_session_keeps_model_alive(model_path):
    m = core.Model(model_path)
    s = core.Session(m, n_ctx=64)
    del m
    gc.collect()
    assert s.generate(PROMPT, greedy(), max_tokens=2).tokens


def test_threads_validated(model):
    with pytest.raises(ValueError, match="thread counts"):
        core.Session(model, n_ctx=64, n_threads=0)
