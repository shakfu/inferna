"""Multi-byte UTF-8 characters that span several tokens.

Byte-level BPE vocabularies split some characters across tokens:
Llama-3.2 encodes U+1F4D0 (a 4-byte emoji) as three tokens, none of
which is valid UTF-8 on its own. Decoding each token separately turns
every fragment into U+FFFD.
"""

import gc

import pytest

import inferna.llama.llama_cpp as cy
from inferna import GenerationConfig, api
from inferna._internal.structured import CompiledResponseFormat
from inferna.llama.token_decoder import TokenDecoder

EMOJI = "\U0001f4d0"
REPLACEMENT = "�"


class _ByteVocab:
    """Vocab whose token ``i`` is ``pieces[i]``."""

    def __init__(self, pieces):
        self._pieces = pieces

    def token_to_piece_bytes(self, token, lstrip=0, special=False):
        return self._pieces[token]


# U+1F4D0 split into three fragments, then a plain ASCII token.
_SPLIT = [b"\xf0\x9f", b"\x93", b"\x90", b" ok"]


def test_token_decoder_holds_fragments_until_complete():
    decoder = TokenDecoder(_ByteVocab(_SPLIT))
    assert [decoder.decode(t) for t in range(4)] == ["", "", EMOJI, " ok"]
    assert decoder.flush() == ""


def test_token_decoder_flush_emits_replacement_for_unfinished_character():
    decoder = TokenDecoder(_ByteVocab(_SPLIT))
    assert decoder.decode(0) + decoder.decode(1) == ""
    assert decoder.flush() == REPLACEMENT
    # flush() resets, so the next token decodes cleanly.
    assert decoder.decode(3) == " ok"


def test_token_decoder_reset_discards_held_bytes():
    decoder = TokenDecoder(_ByteVocab(_SPLIT))
    decoder.decode(0)
    decoder.reset()
    assert decoder.decode(3) == " ok"
    assert decoder.flush() == ""


@pytest.fixture(scope="module")
def vocab(model_path):
    model = cy.LlamaModel(model_path, verbose=False)
    yield model.get_vocab()
    del model
    gc.collect()


@pytest.fixture(scope="module")
def llm(model_path):
    from inferna import LLM

    with LLM(model_path) as instance:
        yield instance
    del instance
    gc.collect()


@pytest.fixture
def force(monkeypatch):
    """Make the next LLM call emit exactly ``text``, via a grammar."""

    def _force(text):
        fmt = CompiledResponseFormat(grammar=f'root ::= "{text}"', grammar_root="root", validator=str)
        monkeypatch.setattr(api, "compile_response_format", lambda _: fmt)

    return _force


GREEDY = GenerationConfig(max_tokens=16, temperature=0.0)


def test_emoji_spans_several_tokens(vocab):
    # Precondition for the tests below: the fragments are not valid UTF-8.
    ids = vocab.tokenize(EMOJI, add_special=False, parse_special=False)
    assert len(ids) > 1
    assert all(REPLACEMENT in vocab.token_to_piece(t) for t in ids)


def test_token_to_piece_bytes_returns_the_raw_fragments(vocab):
    ids = vocab.tokenize(EMOJI, add_special=False, parse_special=False)
    raw = b"".join(vocab.token_to_piece_bytes(t) for t in ids)
    assert raw == EMOJI.encode("utf-8")


def test_non_stream_reassembles_a_split_character(llm, force):
    text = f" {EMOJI} ok"
    force(text)
    r = llm("x", config=GREEDY, response_format="forced", logprobs=True)
    assert r.text == text
    # the model emitted the emoji as fragments that are not UTF-8 alone
    assert any(REPLACEMENT in lp.token for lp in r.logprobs)


def test_stream_reassembles_a_split_character(llm, force):
    text = f" {EMOJI} ok"
    force(text)
    chunks = list(llm("x", config=GREEDY, response_format="forced", stream=True))
    assert "".join(chunks) == text
    assert "" not in chunks
    assert not any(REPLACEMENT in c for c in chunks)


def test_stream_with_stop_sequence_reassembles_a_split_character(llm, force):
    force(f" {EMOJI} ok STOP tail")
    config = GenerationConfig(max_tokens=16, temperature=0.0, stop_sequences=["STOP"])
    assert "".join(llm("x", config=config, response_format="forced", stream=True)) == f" {EMOJI} ok "


def test_character_cut_off_by_max_tokens_flushes_as_replacement(llm, vocab, force):
    force(f" {EMOJI}")
    ids = [lp.token_id for lp in llm("x", config=GREEDY, response_format="forced", logprobs=True).logprobs]
    pieces = [vocab.token_to_piece_bytes(t) for t in ids]
    # the longest prefix that ends inside the emoji
    k = next(k for k in range(len(ids) - 1, 0, -1) if REPLACEMENT in b"".join(pieces[:k]).decode("utf-8", "replace"))
    cut = b"".join(pieces[:k]).decode("utf-8", errors="replace")
    config = GenerationConfig(max_tokens=k, temperature=0.0)
    text = "".join(llm("x", config=config, response_format="forced", stream=True))
    assert text == cut
    assert text.endswith(REPLACEMENT)


def test_grammar_constrained_output_reassembles_a_split_character(llm, force):
    chunks = []
    force(f"{EMOJI} ok")
    r = llm("Say it.", GREEDY, on_token=chunks.append, response_format="forced")
    assert r.text == f"{EMOJI} ok"
    assert r.parsed == r.text
    assert "".join(chunks) == r.text
    assert not any(REPLACEMENT in c for c in chunks)
