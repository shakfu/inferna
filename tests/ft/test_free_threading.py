"""Free-threading: no GIL after import, and parallel contexts on one model.

The parallel tests also run on a GIL build, where decode releases the GIL.
"""

import sys
import sysconfig
import threading

import pytest

import inferna.llama.llama_cpp as cy

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
N_THREADS = 4
N_TOKENS = 16
PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "The largest planet in the solar system is",
    "A haiku about autumn:",
]


@pytest.mark.skipif(not FREE_THREADED, reason="needs a free-threaded interpreter")
def test_gil_stays_disabled():
    import inferna  # noqa: F401
    import inferna.sd.stable_diffusion  # noqa: F401
    import inferna.whisper.whisper_cpp  # noqa: F401

    assert not sys._is_gil_enabled()


@pytest.fixture(scope="module")
def model(model_path):
    cy.llama_backend_init()
    return cy.LlamaModel(model_path, verbose=False)


def _greedy(model, prompt):
    p = cy.LlamaContextParams()
    p.n_ctx = 256
    p.n_threads = p.n_threads_batch = 2
    ctx = cy.LlamaContext(model, p)
    vocab = model.get_vocab()
    toks = vocab.tokenize(prompt, add_special=True, parse_special=False)
    chain = cy.LlamaSampler()
    chain.add_greedy()
    ctx.decode(cy.llama_batch_get_one(toks, 0))
    out = []
    for i in range(N_TOKENS):
        t = chain.sample(ctx, -1)
        out.append(t)
        ctx.decode(cy.llama_batch_get_one([t], len(toks) + i))
    ctx.close()
    return out


def _run_parallel(fn, n):
    barrier = threading.Barrier(n)
    results: list = [None] * n
    errors: list = []

    def run(i):
        barrier.wait()
        try:
            results[i] = fn(i)
        except BaseException as e:  # reported below; a thread swallows it otherwise
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    return results


def test_parallel_contexts_match_serial(model):
    serial = [_greedy(model, p) for p in PROMPTS]
    parallel = _run_parallel(lambda i: _greedy(model, PROMPTS[i]), N_THREADS)
    assert parallel == serial


def test_shared_context_never_crashes(model):
    """Threads sharing one context get results or RuntimeError, never a crash."""
    p = cy.LlamaContextParams()
    p.n_ctx = 256
    ctx = cy.LlamaContext(model, p)
    toks = model.get_vocab().tokenize(PROMPTS[0], add_special=True, parse_special=False)
    batch = cy.llama_batch_get_one(toks, 0)

    def hammer(i):
        outcomes = {"ok": 0, "busy": 0, "closed": 0}
        for _ in range(20):
            try:
                if i == 0 and _ == 10:
                    ctx.close()
                else:
                    ctx.kv_cache_clear()
                    ctx.decode(batch)
                    ctx.n_ctx
                outcomes["ok"] += 1
            except RuntimeError as e:
                outcomes["closed" if "closed" in str(e) else "busy"] += 1
                assert "closed" in str(e) or "in use" in str(e), e
        return outcomes

    results = _run_parallel(hammer, N_THREADS)
    assert sum(r["ok"] for r in results) > 0


def test_parallel_core_sessions_match_serial(model_path):
    from inferna import core

    m = core.Model(model_path)
    o = core.SamplerOptions()
    o.temperature = 0.0

    def run(i):
        s = core.Session(m, n_ctx=256, n_threads=2, n_threads_batch=2)
        return s.generate(PROMPTS[i], o, max_tokens=N_TOKENS).tokens

    serial = [run(i) for i in range(N_THREADS)]
    assert _run_parallel(run, N_THREADS) == serial


def test_parallel_core_streams_match_serial(model_path):
    from inferna import core

    m = core.Model(model_path)
    o = core.SamplerOptions()
    o.temperature = 0.0

    def run(i):
        s = core.Session(m, n_ctx=256, n_threads=2, n_threads_batch=2)
        return "".join(s.stream(PROMPTS[i], o, max_tokens=N_TOKENS))

    serial = [run(i) for i in range(N_THREADS)]
    assert _run_parallel(run, N_THREADS) == serial


def test_parallel_core_batches_match_serial(model_path):
    from inferna import core

    m = core.Model(model_path)
    o = core.SamplerOptions()
    o.temperature = 0.0

    def run(i):
        s = core.Session(m, n_ctx=512, n_threads=2, n_threads_batch=2, n_seq_max=2)
        return [r.tokens for r in s.generate_batch([PROMPTS[i], PROMPTS[-1 - i]], o, max_tokens=N_TOKENS)]

    serial = [run(i) for i in range(N_THREADS)]
    assert _run_parallel(run, N_THREADS) == serial


def test_parallel_embedders_match_serial(model_path):
    from inferna import core

    m = core.Model(model_path)

    def run(i):
        return core.Embedder(m, n_threads=2).embed([PROMPTS[i]])

    serial = [run(i) for i in range(N_THREADS)]
    assert _run_parallel(run, N_THREADS) == serial


def test_parallel_transcribers_match_serial():
    import array
    import os
    import wave

    from inferna import core

    if not (os.path.exists("models/ggml-base.en.bin") and os.path.exists("tests/samples/jfk.wav")):
        pytest.skip("needs ggml-base.en.bin and jfk.wav")
    with wave.open("tests/samples/jfk.wav", "rb") as w:
        audio = array.array("f", (s / 32768.0 for s in array.array("h", w.readframes(-1))))
    trs = [core.Transcriber("models/ggml-base.en.bin", use_gpu=False) for _ in range(2)]

    def run(i):
        return trs[i].transcribe(audio, n_threads=2).segments

    serial = [run(i) for i in range(2)]
    assert _run_parallel(run, 2) == serial
    for t in trs:
        t.close()
