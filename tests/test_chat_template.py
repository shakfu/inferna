"""Chat and task templates through llama.cpp's common library (inferna.core)."""

from __future__ import annotations

from pathlib import Path

import pytest

import inferna.llama.llama_cpp as cy
from inferna import core
from inferna._internal.chat_template import apply_template

MODELS = Path(__file__).resolve().parent.parent / "models"
GEMMA4 = MODELS / "gemma-4-E4B-it-Q5_K_M.gguf"
LFM25 = MODELS / "LFM2.5-2.6B-Q8_0.gguf"
QWEN3 = MODELS / "Qwen3-0.6B-Q8_0.gguf"

MSGS = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi."}]


def _load(path):
    if not path.exists():
        pytest.skip(f"{path.name} not found")
    cy.disable_logging()
    return cy.LlamaModel(str(path), verbose=False)


@pytest.fixture(scope="module")
def llama(model_path):
    cy.disable_logging()
    return cy.LlamaModel(model_path, verbose=False)


# --- the engine -----------------------------------------------------------


@pytest.mark.parametrize(
    "src, variables, out",
    [
        ("[{{ undefined_var }}]", {}, "[]"),
        ("{%- if not x is defined %}{%- set x = 'd' %}{%- endif %}[{{ x }}]", {}, "[d]"),
        ("{%- for i in range(10) %}{{ i }}{%- if i == 2 %}{%- break %}{%- endif %}{%- endfor %}", {}, "012"),
        ("{% if true %}\nx{% endif %}\n|", {}, "x|"),  # trim_blocks, as HF renders
        # decision templates rely on these tojson defaults: key order kept, no ASCII escaping
        ("{{ v | tojson }}", {"v": {"b": 1, "a": "é"}}, '{"b": 1, "a": "é"}'),
    ],
)
def test_render_template(src, variables, out):
    assert core.render_template(src, variables) == out


def test_render_template_errors():
    with pytest.raises(core.TemplateError, match="boom"):
        core.render_template("{{ raise_exception('boom') }}", {})
    with pytest.raises(core.TemplateError):
        core.render_template("{% if %}", {})
    assert issubclass(core.TemplateError, RuntimeError)
    with pytest.raises(TypeError):
        core.render_template("{{ x }}", {"x": object()})


# --- the model's template -------------------------------------------------


def test_llama3_chat_format(llama):
    prompt = apply_template(llama, MSGS)
    assert "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date" in prompt
    assert "You are helpful.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi.<|eot_id|>" in prompt
    assert "Today Date:" in prompt  # strftime_now
    assert prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    no_gen = apply_template(llama, MSGS, add_generation_prompt=False)
    assert no_gen.endswith("Hi.<|eot_id|>")


def test_bos_not_doubled(llama):
    """The template emits BOS and tokenizing adds it; common strips the template's copy."""
    vocab = llama.get_vocab()
    toks = vocab.tokenize(apply_template(llama, MSGS), add_special=True, parse_special=True)
    assert toks[0] == vocab.token_bos() and toks[1] != vocab.token_bos()


def test_core_model_matches_llama_model(llama, model_path):
    m = core.Model(model_path, vocab_only=True)
    assert m.apply_chat_template(MSGS) == llama.apply_chat_template(MSGS)


def test_invalid_messages(llama):
    with pytest.raises(ValueError, match="missing 'content'"):
        apply_template(llama, [{"role": "user"}])
    with pytest.raises(ValueError, match="missing or invalid 'role'"):
        apply_template(llama, [{"content": "no role"}])
    with pytest.raises(TypeError):
        apply_template(llama, ["not a dict"])
    with pytest.raises(ValueError, match="messages"):
        llama.apply_chat_template([{"role": "user", "content": 3}])


def test_builtin_name_uses_fixed_format(llama):
    prompt = apply_template(llama, [{"role": "user", "content": "Hello."}], template="chatml")
    assert prompt == "<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n"
    assert "<|start_header_id|>user" in apply_template(llama, MSGS, template="llama3")


def test_raising_template_falls_back_to_builtin_format(llama):
    # the source names <|im_start|>, so llama.cpp's heuristic picks chatml
    src = "{{ raise_exception('unsupported') }}<|im_start|>"
    prompt = apply_template(llama, [{"role": "user", "content": "Hello."}], template=src)
    assert prompt == "<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n"


def test_chat_template_kwargs():
    m = _load(QWEN3)
    on = apply_template(m, [{"role": "user", "content": "Hi"}])
    off = m.apply_chat_template([{"role": "user", "content": "Hi"}], chat_template_kwargs={"enable_thinking": False})
    assert "<think>\n\n</think>" not in on and off.endswith("<think>\n\n</think>\n\n")
    assert m.apply_chat_template([{"role": "user", "content": "Hi"}], enable_thinking=False) == off


THINK_SRC = "{% if enable_thinking %}on{% else %}off{% endif %}"


def test_enable_thinking_reaches_template(llama):
    msgs = [{"role": "user", "content": "Hi"}]
    assert apply_template(llama, msgs, template=THINK_SRC) == "on"
    assert apply_template(llama, msgs, template=THINK_SRC, enable_thinking=False) == "off"


def test_api_apply_chat_template_enable_thinking(model_path):
    from inferna.api import apply_chat_template

    msgs = [{"role": "user", "content": "Hi"}]
    assert apply_chat_template(msgs, model_path, template=THINK_SRC, enable_thinking=False) == "off"


def test_chat_and_chat_async_forward_enable_thinking(monkeypatch):
    import asyncio

    import inferna.api as api

    seen = []
    monkeypatch.setattr(api, "apply_chat_template", lambda *a, **kw: seen.append(kw["enable_thinking"]) or "p")
    monkeypatch.setattr(api, "complete", lambda *a, **kw: "r")
    api.chat([{"role": "user", "content": "Hi"}], "m.gguf", enable_thinking=False)
    asyncio.run(api.chat_async([{"role": "user", "content": "Hi"}], "m.gguf", enable_thinking=False))
    assert seen == [False, False]


def test_gemma4_template():
    """llama.cpp's legacy heuristic does not know Gemma 4's <|turn> markers."""
    prompt = apply_template(_load(GEMMA4), MSGS)
    assert "<|turn>user\nHi.<turn|>" in prompt and prompt.endswith("<|turn>model\n")


def test_lfm25_template():
    """LFM2.5 uses a {% generation %} block, which the vendored jinja2 could not parse."""
    prompt = apply_template(_load(LFM25), MSGS)
    # BOS stripped (tokenizing adds it); enable_thinking defaults to on, as in llama-server
    assert prompt == (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def test_tts_prompt_none_without_template(llama):
    assert llama.tts_prompt("hello") is None
