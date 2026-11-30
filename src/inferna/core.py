"""High-level Model and Session, implemented in C++ (``inferna._native.core``).

A ``Model`` is immutable after load and may be shared by any number of
``Session`` objects on any threads. A ``Session`` owns one context and its KV
cache, and runs ``generate`` without the GIL. ``Session.stream`` runs it on a
worker thread and returns a ``TokenStream``. ``AsyncSession`` adapts both to
asyncio through the default executor. ``Model.apply_chat_template`` and
``render_template`` use llama.cpp's jinja engine (common/chat.h).
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from inferna._native.core import (
    Embedder,
    GenerateResult,
    LoraAdapter,
    Model,
    SamplerOptions,
    Session,
    TemplateError,
    TokenStream,
    render_template,
)

__all__ = [
    "AsyncSession",
    "AsyncTokenStream",
    "Embedder",
    "GenerateResult",
    "LoraAdapter",
    "Model",
    "SamplerOptions",
    "Session",
    "TemplateError",
    "Segment",
    "TokenStream",
    "Transcriber",
    "Transcription",
    "render_template",
]


@dataclass(frozen=True)
class Segment:
    """One transcribed segment. Times are in seconds."""

    start: float
    end: float
    text: str
    no_speech_prob: float = 0.0
    speaker_turn_next: bool = False
    # (token_id, text, p, start, end) per text token, with token_timestamps=True
    tokens: List[Tuple[int, str, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class Transcription:
    """The result of ``Transcriber.transcribe``."""

    segments: List[Segment]
    language: str
    cancelled: bool = False

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)


try:
    from inferna._native.core import Transcriber
except ImportError:  # built without whisper

    class Transcriber:  # type: ignore[no-redef]
        """Unavailable: inferna was built with WITH_WHISPER=0."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("inferna.core.Transcriber needs a build with WITH_WHISPER=1")


_END = object()


class AsyncTokenStream:
    """Async iterator over a TokenStream. Each piece is awaited in the default executor.

    Cancelling the awaiting task, aclose(), or dropping the iterator closes the stream.
    """

    def __init__(self, ts: TokenStream) -> None:
        self._ts = ts

    def __aiter__(self) -> "AsyncTokenStream":
        return self

    async def __anext__(self) -> str:
        loop = asyncio.get_running_loop()
        try:
            piece = await loop.run_in_executor(None, next, self._ts, _END)
        except asyncio.CancelledError:
            await self.aclose()
            raise
        if not isinstance(piece, str):  # _END
            raise StopAsyncIteration
        return piece

    async def aclose(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self._ts.close)

    async def __aenter__(self) -> "AsyncTokenStream":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    @property
    def result(self) -> Optional[GenerateResult]:
        """TokenStream.result."""
        return self._ts.result


class AsyncSession:
    """asyncio front end for a Session, with its rules: a concurrent call raises "in use"."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def stream(self, prompt: str, sampling: Optional[SamplerOptions] = None, **kwargs: Any) -> AsyncTokenStream:
        """Session.stream as an async iterator."""
        return AsyncTokenStream(self.session.stream(prompt, sampling, **kwargs))

    async def generate(
        self, prompt: str, sampling: Optional[SamplerOptions] = None, *, on_token: Any = None, **kwargs: Any
    ) -> GenerateResult:
        """Session.generate without blocking the loop. on_token runs on the loop thread.

        Cancelling the awaiting task cancels generation and waits for the worker.
        """
        async with self.stream(prompt, sampling, **kwargs) as pieces:
            async for piece in pieces:
                if on_token is not None:
                    on_token(piece)
        r = pieces.result
        if r is None:  # an error is raised by the iteration instead
            raise RuntimeError("generation ended without a result")
        return r
