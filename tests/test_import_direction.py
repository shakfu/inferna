"""Layering rules for ``src/inferna``, checked from the AST.

Every import counts, including ones inside functions and ``TYPE_CHECKING`` blocks.
"""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "src" / "inferna"

# One binding package never imports another.
BINDINGS = ("inferna.llama", "inferna.whisper", "inferna.sd")
# The high-level layer. Bindings and shared helpers never import it.
HIGH_LEVEL = ("inferna.api", "inferna.batching", "inferna.embedder", "inferna.__main__")
LOW_LEVEL = (*BINDINGS, "inferna._internal", "inferna.utils", "inferna.defaults")


def _module_name(path: Path) -> str:
    parts = path.relative_to(PKG.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(path: Path) -> set[str]:
    """Absolute names of every module ``path`` imports."""
    mod = _module_name(path)
    package = mod if path.name == "__init__.py" else mod.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                prefix = ".".join(base + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            found.add(prefix)
            # `from . import x` may name a submodule
            found.update(f"{prefix}.{a.name}" for a in node.names)
    return {n for n in found if n == "inferna" or n.startswith("inferna.")}


def _under(name: str, roots: tuple[str, ...]) -> str | None:
    return next((r for r in roots if name == r or name.startswith(r + ".")), None)


SOURCES = sorted(p for p in PKG.rglob("*.py") if "_vendor" not in p.parts)


def _violations() -> list[str]:
    out = []
    for path in SOURCES:
        mod = _module_name(path)
        own = _under(mod, BINDINGS)
        low = _under(mod, LOW_LEVEL)
        for name in sorted(_imports(path)):
            other = _under(name, BINDINGS)
            if own and other and other != own:
                out.append(f"{mod} imports {name}: bindings must not import each other")
            if low and _under(name, HIGH_LEVEL):
                out.append(f"{mod} imports {name}: low-level code must not import the high-level layer")
    return out


def test_sources_found():
    assert len(SOURCES) > 20


def test_import_direction():
    assert not _violations(), "\n".join(_violations())


@pytest.mark.parametrize(
    ("mod", "code", "expected"),
    [
        ("inferna/llama/x.py", "from ..whisper import whisper_cpp", "bindings must not import each other"),
        ("inferna/sd/x.py", "import inferna.llama.llama_cpp", "bindings must not import each other"),
        ("inferna/llama/x.py", "def f():\n    from ..api import LLM", "must not import the high-level layer"),
        ("inferna/utils/x.py", "from inferna.embedder import Embedder", "must not import the high-level layer"),
    ],
)
def test_checker_catches(tmp_path, monkeypatch, mod, code, expected):
    path = tmp_path / mod
    path.parent.mkdir(parents=True)
    path.write_text(code)
    monkeypatch.setitem(globals(), "PKG", tmp_path / "inferna")
    monkeypatch.setitem(globals(), "SOURCES", [path])
    assert any(expected in v for v in _violations())
