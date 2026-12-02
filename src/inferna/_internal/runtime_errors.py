"""Turn a missing unvendored runtime into an actionable ImportError.

The ROCm and SYCL wheels do not vendor their userspace runtimes. Without
them, ``import inferna`` fails with a bare loader message such as
``libamdhip64.so.7: cannot open shared object file``. The sonames to match
come from ``build_config.json``, which ``manage.py`` derives from the
wheel-repair exclude lists. Only the remediation text lives here.
"""

from __future__ import annotations

from . import build_config as _bc

_REMEDIATION: dict[str, str] = {
    "sycl": (
        "inferna-sycl could not load a required Intel oneAPI runtime library:\n"
        "    {msg}\n\n"
        "The SYCL wheel does not vendor the oneAPI 2025.3 runtimes (libsycl, "
        "MKL, oneDNN, TBB, libiomp5, the Intel compiler runtimes). Install them "
        "and put them on the loader path before importing inferna. On "
        "Debian/Ubuntu, after adding the Intel oneAPI APT repo:\n\n"
        "    sudo apt install \\\n"
        "        intel-oneapi-compiler-dpcpp-cpp-runtime-2025.3 \\\n"
        "        intel-oneapi-openmp-2025.3 \\\n"
        "        intel-oneapi-mkl-core-2025.3 \\\n"
        "        intel-oneapi-mkl-sycl-blas-2025.3 \\\n"
        "        intel-oneapi-dnnl-2025.3\n"
        "    source /opt/intel/oneapi/setvars.sh\n\n"
        "See docs/build_backends.md#sycl-intel-gpus."
    ),
    "hip": (
        "inferna-rocm could not load a required ROCm runtime library:\n"
        "    {msg}\n\n"
        "The ROCm wheel does not vendor the ROCm runtime. It needs ROCm 7.2 "
        "or later on the loader path. ROCm 6.x ships older sonames (for "
        "example libamdhip64.so.6), so it cannot satisfy this wheel. Install "
        "ROCm 7.2+ (https://rocm.docs.amd.com/), or pin an older "
        "inferna-rocm built for your ROCm version.\n\n"
        "See docs/build_backends.md#hiprocm-amd-gpus."
    ),
}


def _soname_in_message(soname: str, msg: str) -> bool:
    """Match a soname, or the literal stem of a glob such as ``libmkl_*.so*``."""
    stem = soname.split("*", 1)[0]
    return bool(stem) and stem in msg


def translate(exc: BaseException) -> None:
    """Raise an ImportError with install steps if *exc* names a host runtime.

    Returns normally otherwise, so the caller re-raises *exc*.
    """
    msg = str(exc)
    for name, remediation in _REMEDIATION.items():
        if not _bc.backend_enabled(name):
            continue
        if any(_soname_in_message(so, msg) for so in _bc.host_runtimes(name)):
            raise ImportError(remediation.format(msg=msg)) from exc
