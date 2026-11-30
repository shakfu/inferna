"""inferna.core: Session.generate_batch and Embedder."""

import math
import threading

import pytest

import inferna.llama.llama_cpp as cy
from inferna import core

PROMPTS = ["The capital of France is", "Water boils at", "A haiku about autumn:", "1, 2, 3,"]
EMBED_MODEL = "models/bge-small-en-v1.5-q8_0.gguf"


@pytest.fixture(scope="module")
def model(model_path):
    cy.disable_logging()
    return core.Model(model_path)


@pytest.fixture
def session(model):
    s = core.Session(model, n_ctx=1024, n_seq_max=4)
    yield s
    s.close()


def greedy():
    o = core.SamplerOptions()
    o.temperature = 0.0
    return o


# --- generate_batch -------------------------------------------------------


def test_batch_matches_sequential(session):
    single = [session.generate(p, greedy(), max_tokens=16) for p in PROMPTS]
    batch = session.generate_batch(PROMPTS, greedy(), max_tokens=16)
    for b, s in zip(batch, single):
        assert (b.tokens, b.text, b.finish_reason, b.n_prompt) == (s.tokens, s.text, s.finish_reason, s.n_prompt)


@pytest.mark.cpu_exact
def test_batch_stop_strings_per_sequence(session):
    stop = ["."]
    single = [session.generate(p, greedy(), max_tokens=24, stop=stop) for p in PROMPTS]
    batch = session.generate_batch(PROMPTS, greedy(), max_tokens=24, stop=stop)
    assert [(b.text, b.finish_reason) for b in batch] == [(s.text, s.finish_reason) for s in single]
    assert batch[0].text == " Paris" and batch[0].finish_reason == "stop"


def test_batch_prefill_spans_chunks(model):
    """Prompts longer than n_batch together: each sequence samples after the chunk with its last token."""
    long = ["word " * 40 + p for p in PROMPTS]
    ref = core.Session(model, n_ctx=1024)
    single = [ref.generate(p, greedy(), max_tokens=8).tokens for p in long]
    s = core.Session(model, n_ctx=1024, n_batch=32, n_ubatch=32, n_seq_max=4)
    assert [r.tokens for r in s.generate_batch(long, greedy(), max_tokens=8)] == single


@pytest.mark.cpu_exact
def test_batch_samplers_are_independent(session):
    """A repeat penalty sees only its own sequence's tokens."""
    o = greedy()
    o.repeat_penalty = 1.5
    alone = session.generate(PROMPTS[0], o, max_tokens=16).tokens
    together = session.generate_batch([PROMPTS[0], PROMPTS[0], PROMPTS[3]], o, max_tokens=16)
    assert together[0].tokens == together[1].tokens == alone


def test_batch_logprobs_and_zero_tokens(session):
    r = session.generate_batch(PROMPTS[:2], greedy(), max_tokens=3, top_logprobs=2)
    for x in r:
        assert len(x.logprobs) == len(x.tokens) == 3
        assert all(lp[0] == lp[3][0][0] for lp in x.logprobs)  # greedy picks the top token
    r = session.generate_batch(PROMPTS[:2], greedy(), max_tokens=0)
    assert [(x.tokens, x.finish_reason) for x in r] == [([], "length")] * 2


def test_batch_then_generate_starts_fresh(session):
    session.generate(PROMPTS[0], greedy(), max_tokens=4)
    session.generate_batch(PROMPTS, greedy(), max_tokens=4)
    assert session.cached_tokens == []
    r = session.generate(PROMPTS[0], greedy(), max_tokens=4)
    assert r.n_cached == 0 and r.tokens == session.generate_batch([PROMPTS[0]], greedy(), max_tokens=4)[0].tokens


def test_batch_validation(session, model):
    with pytest.raises(ValueError, match="n_seq_max"):
        session.generate_batch(PROMPTS + ["x"], greedy(), max_tokens=1)
    with pytest.raises(ValueError, match="do not fit"):
        session.generate_batch(["word " * 400] * 3, greedy(), max_tokens=1)
    with pytest.raises(ValueError, match="n_seq_max must be"):
        core.Session(model, n_ctx=64, n_seq_max=0)
    with pytest.raises(ValueError, match="n_seq_max must not exceed n_batch"):  # llama.cpp would abort
        core.Session(model, n_ctx=64, n_batch=4, n_ubatch=4, n_seq_max=8)
    assert session.generate_batch([], greedy()) == []


def test_batch_cancel_from_thread(session):
    t = threading.Timer(0.2, session.cancel)
    t.start()
    r = session.generate_batch(PROMPTS, greedy(), max_tokens=100_000)
    t.join()
    assert {x.finish_reason for x in r} <= {"cancelled", "stop"} and "cancelled" in {x.finish_reason for x in r}


# --- Embedder -------------------------------------------------------------


@pytest.fixture(scope="module")
def embed_model():
    import os

    if not os.path.exists(EMBED_MODEL):
        pytest.skip(f"{EMBED_MODEL} not found")
    cy.disable_logging()
    return core.Model(EMBED_MODEL)


def _reference(model_path, text, pooling):
    """Per-token outputs from the low-level bindings, pooled and L2-normalized here."""
    m = cy.LlamaModel(model_path, verbose=False)
    p = cy.LlamaContextParams()
    p.n_ctx = p.n_batch = p.n_ubatch = 512
    p.pooling_type = 0
    p.embeddings = True
    ctx = cy.LlamaContext(m, p)
    toks = m.get_vocab().tokenize(text, add_special=True, parse_special=False)
    b = cy.LlamaBatch(n_tokens=len(toks), embd=0, n_seq_max=1)
    for i, t in enumerate(toks):
        b.add(t, i, [0], True)
    ctx.decode(b)
    rows = [ctx.get_embeddings_ith(i) for i in range(len(toks))]
    if pooling == "mean":
        v = [sum(c) / len(rows) for c in zip(*rows)]
    else:
        v = list(rows[0] if pooling == "cls" else rows[-1])
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


@pytest.mark.cpu_exact
@pytest.mark.parametrize("pooling", ["mean", "cls", "last"])
def test_embed_matches_reference(embed_model, pooling):
    texts = ["Hello world", "The quick brown fox jumps over the lazy dog", "x"]
    e = core.Embedder(embed_model, pooling=pooling)
    got = e.embed(texts)  # one decode, three sequences
    for text, vec in zip(texts, got):
        ref = _reference(EMBED_MODEL, text, pooling)
        assert len(vec) == e.n_embd
        assert max(abs(a - b) for a, b in zip(vec, ref)) < 1e-5


@pytest.mark.cpu_exact
def test_embed_batches_split_by_n_batch(embed_model):
    texts = [f"sentence number {i} about something" for i in range(40)]
    alone = core.Embedder(embed_model)
    ref = [alone.embed([t])[0] for t in texts]
    small = core.Embedder(embed_model, n_batch=32).embed(texts)  # 3 texts per decode
    assert max(abs(a - b) for u, v in zip(small, ref) for a, b in zip(u, v)) < 1e-6
    # one decode of 40 texts: ggml's larger matmuls round differently (measured 1 - cos ~ 1e-4)
    big = alone.embed(texts)
    assert min(sum(a * b for a, b in zip(u, v)) for u, v in zip(big, ref)) > 0.9995


def test_embed_truncates_and_counts(embed_model):
    e = core.Embedder(embed_model, n_ctx=512, n_batch=64)
    assert e.max_tokens == 64
    [(vec, n)] = e.embed(["word " * 500], return_counts=True)
    assert n == 64 and abs(math.sqrt(sum(x * x for x in vec)) - 1) < 1e-5
    raw = core.Embedder(embed_model, normalize=False).embed(["hello"])[0]
    assert abs(math.sqrt(sum(x * x for x in raw)) - 1) > 1e-3


def test_embedder_validation_and_close(embed_model):
    with pytest.raises(ValueError, match="pooling"):
        core.Embedder(embed_model, pooling="max")
    e = core.Embedder(embed_model)
    assert e.embed([]) == []
    e.close()
    e.close()
    assert not e.is_valid
    with pytest.raises(RuntimeError, match="closed"):
        e.embed(["x"])
