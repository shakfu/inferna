"""Array returns (plan 6.5): owning float32/uint8 memoryviews, numpy-free.

Each call copies out of the upstream buffer, which the next decode reuses.
"""

import gc

import pytest

import inferna.llama.llama_cpp as cy
from inferna import core


@pytest.fixture(scope="module")
def ctx(model_path):
    model = cy.LlamaModel(model_path, verbose=False)
    params = cy.LlamaContextParams()
    params.n_ctx = 128
    params.embeddings = True
    c = cy.LlamaContext(model, params)
    vocab = model.get_vocab()
    c.decode(cy.llama_batch_get_one(vocab.tokenize("Hello world", add_special=True, parse_special=False)))
    yield c, model, vocab
    c.close()
    del c, model
    gc.collect()


def test_logits_are_a_float32_memoryview(ctx):
    c, _, vocab = ctx
    logits = c.get_logits_ith(-1)
    assert isinstance(logits, memoryview)
    assert (logits.format, logits.itemsize, logits.shape) == ("f", 4, (vocab.n_vocab,))
    assert logits.readonly is False
    assert max(range(len(logits)), key=logits.__getitem__) >= 0  # indexes like a list


def test_embeddings_are_a_float32_memoryview(ctx):
    c, model, _ = ctx
    e = c.get_embeddings_ith(-1)
    assert isinstance(e, memoryview)
    assert (e.format, e.shape) == ("f", (model.n_embd,))


def test_returned_copy_survives_the_next_decode(ctx):
    c, _, vocab = ctx
    before = c.get_logits_ith(-1)
    saved = before.tolist()
    n = len(vocab.tokenize("Hello world", add_special=True, parse_special=False))
    c.decode(cy.llama_batch_get_one([vocab.tokenize(" again", add_special=False, parse_special=False)[0]], n))
    assert before.tolist() == saved
    assert c.get_logits_ith(-1).tolist() != saved


def test_numpy_views_without_copying(ctx):
    np = pytest.importorskip("numpy")
    c, _, _ = ctx
    view = c.get_logits_ith(-1)
    arr = np.asarray(view)
    assert arr.dtype == np.float32
    view[0] = 123.0
    assert arr[0] == 123.0  # same memory


def test_core_embedder_returns_memoryviews(model_path):
    m = core.Model(model_path)
    emb = core.Embedder(m, n_ctx=64, n_batch=64)
    (v,) = emb.embed(["hello"])
    assert isinstance(v, memoryview) and v.format == "f" and len(v) == emb.n_embd
    emb.close()


def test_sd_image_data_needs_no_numpy():
    sd = pytest.importorskip("inferna.sd")
    np = pytest.importorskip("numpy")
    pixels = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    data = sd.SDImage.from_numpy(pixels)._native.data
    assert isinstance(data, memoryview)
    assert (data.format, data.shape) == ("B", (2, 3, 3))
    assert data.tolist() == pixels.tolist()
