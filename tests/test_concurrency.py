"""Per-object guards in the llama bindings: a second concurrent call raises.

The guards hold across gil_scoped_release, so they apply on GIL and
free-threaded builds alike. See docs/dev/runtime-guard.md.
"""

import threading

import pytest

import inferna.llama.llama_cpp as cy

PROMPT = "The quick brown fox jumps over the lazy dog. " * 8


@pytest.fixture(scope="module")
def model(model_path):
    cy.llama_backend_init()
    return cy.LlamaModel(model_path, verbose=False)


@pytest.fixture(scope="module")
def tokens(model):
    return model.get_vocab().tokenize(PROMPT, add_special=True, parse_special=False)


def _ctx(model, n_ctx=512):
    p = cy.LlamaContextParams()
    p.n_ctx = n_ctx
    p.n_batch = n_ctx
    return cy.LlamaContext(model, p)


class _Reenter:
    """Custom sampler whose apply() calls back into an object under the call."""

    def __init__(self, fn):
        self.fn = fn

    def apply(self, ids, logits, probs):
        self.fn()


def test_context_rejects_reentry(model, tokens):
    ctx = _ctx(model)
    ctx.decode(cy.llama_batch_get_one(tokens, 0))
    chain = cy.LlamaSampler()
    chain.add_custom(_Reenter(lambda: ctx.n_ctx))
    chain.add_greedy()
    with pytest.raises(RuntimeError, match="LlamaContext is in use"):
        chain.sample(ctx, -1)
    assert ctx.n_ctx == 512  # the flag is released after the error


@pytest.mark.parametrize("via_view", [False, True])
def test_sampler_rejects_reentry(model, tokens, via_view):
    ctx = _ctx(model)
    ctx.decode(cy.llama_batch_get_one(tokens, 0))
    chain = cy.LlamaSampler()
    target = []
    chain.add_custom(_Reenter(lambda: target[0].reset()))
    chain.add_greedy()
    # a chain_get() view shares its root chain's flag
    target.append(chain.chain_get(1) if via_view else chain)
    with pytest.raises(RuntimeError, match="LlamaSampler is in use"):
        chain.sample(ctx, -1)
    target[0].reset()  # the flag is released after the error
    target.clear()  # break the chain -> sampler -> target cycle, which the GC cannot see


def test_close_races_decode(model, tokens):
    """close() from another thread either runs between decodes or raises."""
    ctx = _ctx(model)
    batch = cy.llama_batch_get_one(tokens, 0)
    errors: list[BaseException] = []

    def worker():
        for _ in range(10):
            try:
                ctx.kv_cache_clear()
                ctx.decode(batch)
            except RuntimeError as e:
                if "closed" in str(e):
                    return
                if "in use" not in str(e):
                    errors.append(e)
                    return

    t = threading.Thread(target=worker)
    t.start()
    while ctx.is_valid:
        try:
            ctx.close()
        except RuntimeError as e:
            assert "in use" in str(e)
    t.join()
    assert not errors, errors
    with pytest.raises(RuntimeError, match="closed"):
        ctx.decode(batch)


def test_cancel_from_another_thread(model, tokens):
    ctx = _ctx(model)
    ctx.install_cancel_callback()
    batch = cy.llama_batch_get_one(tokens, 0)
    started = threading.Event()

    def cancel():
        started.wait()
        ctx.cancel = True

    rcs = []
    for _ in range(50):
        ctx.cancel = False
        ctx.kv_cache_clear()
        t = threading.Thread(target=cancel)
        t.start()
        started.set()
        rcs.append(ctx.decode(batch))
        t.join()
        started.clear()
        if 2 in rcs:
            break
    # 2: llama_decode aborted by the abort callback
    assert 2 in rcs, rcs
