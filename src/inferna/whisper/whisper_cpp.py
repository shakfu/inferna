"""Public surface of the whisper.cpp wrapper.

After the Cython → nanobind migration this is a pure-Python facade that
re-exports the native bindings (``inferna._native.whisper``). External callers
continue to ``from inferna.whisper.whisper_cpp import ...`` the same names
they used before.
"""

from inferna import _native as _ext

if not hasattr(_ext, "whisper"):
    raise ImportError("inferna was built without whisper.cpp; rebuild with WITH_WHISPER=1")

from inferna._native.whisper import *  # noqa: E402,F401,F403

# Explicit re-exports of the star import above
from inferna._native.whisper import (  # noqa: E402
    WhisperContext as WhisperContext,
    WhisperContextParams as WhisperContextParams,
    WhisperFullParams as WhisperFullParams,
    WhisperVadParams as WhisperVadParams,
    WhisperTokenData as WhisperTokenData,
    WhisperState as WhisperState,
    WhisperVadContext as WhisperVadContext,
    WhisperVadContextParams as WhisperVadContextParams,
    WHISPER as WHISPER,
    WhisperSamplingStrategy as WhisperSamplingStrategy,
    WhisperAheadsPreset as WhisperAheadsPreset,
    WhisperGretype as WhisperGretype,
    ggml_backend_load_all as ggml_backend_load_all,
    disable_logging as disable_logging,
    version as version,
    print_system_info as print_system_info,
    lang_max_id as lang_max_id,
    lang_id as lang_id,
    lang_str as lang_str,
    lang_str_full as lang_str_full,
)

# Streaming API (rolling-window real-time transcription).
from .streaming import StreamSegment, WhisperStreamer, transcribe_stream  # noqa: E402, F401
