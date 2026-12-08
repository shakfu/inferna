"""The semver-stable names: ``inferna.__all__``, ``inferna.core`` and ``inferna.embedder``."""

import inferna


def test_all_names_resolve():
    for name in inferna.__all__:
        assert getattr(inferna, name) is not None, name


def test_star_import_is_the_stable_api():
    ns: dict = {}
    exec("from inferna import *", ns)
    exported = {k for k in ns if not k.startswith("__")}
    assert exported == set(inferna.__all__) - {"__version__"}


def test_demo_and_defaults_not_exported():
    assert "simple" not in inferna.__all__
    assert not any(n.startswith("DEFAULT_") for n in inferna.__all__)
