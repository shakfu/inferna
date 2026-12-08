from .defaults import (  # noqa: F401
    LLAMA_DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    DEFAULT_MIN_P,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_PENALTY_LAST_N,
    DEFAULT_PENALTY_FREQ,
    DEFAULT_PENALTY_PRESENT,
    DEFAULT_MIROSTAT,
    DEFAULT_MIROSTAT_TAU,
    DEFAULT_MIROSTAT_ETA,
    DEFAULT_MIROSTAT_M,
    DEFAULT_TYPICAL_P,
    DEFAULT_TYPICAL_MIN_KEEP,
    DEFAULT_XTC_PROBABILITY,
    DEFAULT_XTC_THRESHOLD,
    DEFAULT_DYNATEMP_RANGE,
    DEFAULT_DYNATEMP_EXPONENT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_GPU_LAYERS,
    DEFAULT_N_BATCH,
    DEFAULT_MAIN_GPU,
    DEFAULT_SPLIT_MODE,
)

# High-level API. This is the first import that loads the native extension;
# a missing ROCm or oneAPI runtime is rewritten into install steps.
try:
    from .api import (
        LLM,
        complete,
        chat,
        GenerationConfig,
        GenerationStats,
        Response,
        # Async API
        AsyncLLM,
        complete_async,
        chat_async,
    )
except (ImportError, OSError) as _exc:
    from ._internal.runtime_errors import translate as _translate_import_error

    _translate_import_error(_exc)
    raise

# Batching
from .batching import batch_generate, BatchGenerator, BatchRequest, BatchResponse

# Memory utilities
from .memory import estimate_gpu_layers, estimate_memory_usage

__version__ = "1.0.0"

# The semver-stable API, with inferna.core and inferna.embedder. See "API stability" in README.md.
__all__ = [
    "LLM",
    "AsyncLLM",
    "complete",
    "chat",
    "complete_async",
    "chat_async",
    "GenerationConfig",
    "GenerationStats",
    "Response",
    "batch_generate",
    "BatchGenerator",
    "BatchRequest",
    "BatchResponse",
    "estimate_gpu_layers",
    "estimate_memory_usage",
    "__version__",
]
