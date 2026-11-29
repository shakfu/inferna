"""inferna._native: one extension holding the llama, whisper and sd bindings."""

import importlib.machinery
import sys
from pathlib import Path

import pytest

import inferna._native as native
import inferna.llama.llama_cpp as cy
from inferna._internal import backend_dl

# The installed package; under pytest, inferna.__file__ is the source tree.
PKG = Path(native.__file__).parent
SUBMODULES = [n for n in ("llama", "whisper", "sd") if hasattr(native, n)]


def test_one_extension_module():
    found = {p for s in importlib.machinery.EXTENSION_SUFFIXES for p in PKG.rglob("*" + s)}
    assert [p.relative_to(PKG).as_posix().split(".")[0] for p in found] == ["_native"], found


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_is_importable(name):
    mod = getattr(native, name)
    assert mod.__name__ == f"inferna._native.{name}"
    assert sys.modules[mod.__name__] is mod


def test_facade_reexports_native_classes():
    assert cy.LlamaModel.__module__ == "inferna._native.llama"


@pytest.mark.parametrize("name", [n for n in SUBMODULES if n != "llama"])
def test_one_ggml(name, monkeypatch):
    """A ggml error raised through whisper or sd reaches llama's ggml log callback.

    llama_log_set installs the callback into ggml's logger. With a ggml copy per
    extension, the other copy would log to stderr instead.
    """
    missing = "/nonexistent/libggml-inferna-test.so"
    monkeypatch.setattr(backend_dl, "libs_to_load", lambda site: [missing])
    seen: list[str] = []
    prev = cy.get_log_callback()
    cy.set_log_callback(lambda level, text: seen.append(text))
    try:
        getattr(native, name).ggml_backend_load_all()
    finally:
        cy.set_log_callback(prev)
    assert any(missing in t for t in seen), seen
