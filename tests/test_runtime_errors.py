"""`inferna._internal.runtime_errors` turns a missing unvendored runtime into an actionable ImportError."""

import pytest

from inferna._internal import runtime_errors
from test_audit_wheel import manage


@pytest.fixture
def enable(monkeypatch):
    """Enable one backend, with the host_runtimes manage.py would write for it."""

    def _enable(name):
        monkeypatch.setattr(runtime_errors._bc, "backend_enabled", lambda n: n == name)
        monkeypatch.setattr(
            runtime_errors._bc, "host_runtimes", lambda n: manage._host_runtimes(n) if n == name else []
        )

    return _enable


@pytest.mark.parametrize("name", sorted(runtime_errors._REMEDIATION))
def test_every_remediated_backend_has_host_runtimes(name):
    assert manage._host_runtimes(name), f"WHEEL_REPAIR_EXCLUDES_LINUX[{name!r}] yields no host runtimes"


def test_rocm6_host_gets_rocm_message(enable):
    enable("hip")
    exc = OSError("libamdhip64.so.7: cannot open shared object file: No such file or directory")
    with pytest.raises(ImportError, match="ROCm 7.2 or later") as info:
        runtime_errors.translate(exc)
    assert info.value.__cause__ is exc
    assert "libamdhip64.so.7" in str(info.value)


def test_sycl_glob_soname_matches(enable):
    enable("sycl")
    with pytest.raises(ImportError, match="oneAPI"):
        runtime_errors.translate(OSError("libmkl_core.so.2: cannot open shared object file"))


def test_unrelated_error_passes_through(enable):
    enable("hip")
    assert runtime_errors.translate(OSError("libfoo.so.1: cannot open shared object file")) is None


def test_system_soname_is_not_blamed_on_rocm(enable):
    enable("hip")
    assert runtime_errors.translate(OSError("libgomp.so.1: cannot open shared object file")) is None


def test_disabled_backend_is_ignored(monkeypatch):
    monkeypatch.setattr(runtime_errors._bc, "backend_enabled", lambda n: False)
    assert runtime_errors.translate(OSError("libamdhip64.so.7: cannot open shared object file")) is None


def test_build_config_reads_host_runtimes(monkeypatch):
    monkeypatch.setattr(
        runtime_errors._bc, "get", lambda: {"backend": {"hip": {"enabled": True, "host_runtimes": ["libx.so.1"]}}}
    )
    assert runtime_errors._bc.host_runtimes("hip") == ["libx.so.1"]
    assert runtime_errors._bc.host_runtimes("cuda") == []
