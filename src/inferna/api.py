"""
High-Level API for inferna

This module provides the primary user-facing API for inferna, including
both synchronous and asynchronous interfaces.

Example:
    >>> from inferna import complete, LLM
    >>>
    >>> # Simple completion
    >>> response = complete("What is 2+2?", model_path="models/llama.gguf")
    >>> print(response)
    >>>
    >>> # Streaming completion
    >>> for chunk in complete("Tell me a story", model_path="models/llama.gguf", stream=True):
    >>>     print(chunk, end="", flush=True)
    >>>
    >>> # Using the LLM class
    >>> llm = LLM("models/llama.gguf")
    >>> response = llm("What is Python?")

Async Example:
    >>> import asyncio
    >>> from inferna import complete_async, AsyncLLM
    >>>
    >>> async def main():
    >>>     # Simple async completion
    >>>     response = await complete_async("What is 2+2?", model_path="model.gguf")
    >>>     print(response)
    >>>
    >>>     # Using AsyncLLM class
    >>>     async with AsyncLLM("model.gguf") as llm:
    >>>         response = await llm("What is Python?")
    >>>         print(response)
    >>>
    >>>         # Async streaming
    >>>         async for chunk in llm.stream("Tell me a story"):
    >>>             print(chunk, end="", flush=True)
    >>>
    >>> asyncio.run(main())
"""

import asyncio
import signal
import threading
from types import FrameType
from typing import (
    AsyncIterator,
    Iterator,
    Optional,
    Dict,
    Any,
    List,
    Callable,
    Union,
    Tuple,
    cast,
)

from dataclasses import dataclass, field
import logging
import time

logger = logging.getLogger(__name__)

from .utils.platform import resolve_n_threads
from .defaults import (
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
    DEFAULT_TYPICAL_P,
    DEFAULT_TYPICAL_MIN_KEEP,
    DEFAULT_XTC_PROBABILITY,
    DEFAULT_XTC_THRESHOLD,
    DEFAULT_DYNATEMP_RANGE,
    DEFAULT_DYNATEMP_EXPONENT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_GPU_LAYERS,
    DEFAULT_N_BATCH,
    DEFAULT_N_THREADS,
    DEFAULT_N_THREADS_BATCH,
    DEFAULT_MAIN_GPU,
    DEFAULT_SPLIT_MODE,
)

from ._internal.chat_template import (
    apply_template as _apply_chat_template,
)
from ._internal.chat_template import (
    get_template as _get_chat_template,
)
from ._internal.structured import CompiledResponseFormat, compile_response_format
from . import core
from .core import LoraAdapter
from .llama.llama_cpp import (
    LlamaChatMessage,  # noqa: F401  -- re-exported for backwards compat
    disable_logging,
)


@dataclass
class GenerationConfig:
    """
    Configuration for text generation.

    Attributes:
        max_tokens: Maximum number of tokens to generate (see defaults.py)
        temperature: Sampling temperature, 0.0 = greedy (see defaults.py)
        top_k: Top-k sampling parameter (see defaults.py)
        top_p: Top-p (nucleus) sampling parameter (see defaults.py)
        min_p: Minimum probability threshold (see defaults.py)
        repeat_penalty: Penalty for repeating tokens (see defaults.py).
            1.0 = disabled.
        frequency_penalty: OpenAI-style frequency penalty applied to the
            most recent ``penalty_last_n`` tokens (see defaults.py).
            0.0 = disabled.
        presence_penalty: OpenAI-style presence penalty applied to the
            most recent ``penalty_last_n`` tokens (see defaults.py).
            0.0 = disabled.
        penalty_last_n: Number of recent tokens considered by the
            penalty samplers. 0 = disabled, -1 = use full context window
            (see defaults.py).
        mirostat: Mirostat sampling mode. 0 = off (use top-k/top-p/min-p),
            1 = mirostat v1, 2 = mirostat v2. When non-zero, the
            top-k/top-p/min-p/dist tail of the chain is replaced with
            ``temp`` -> ``mirostat[_v2]``.
        mirostat_tau: Mirostat target entropy (see defaults.py).
        mirostat_eta: Mirostat learning rate (see defaults.py).
        typical_p: Locally-typical sampling threshold (see defaults.py).
            1.0 = disabled.
        typical_min_keep: Minimum tokens kept after typical truncation
            (see defaults.py).
        xtc_probability: Probability of applying XTC ("Exclude Top
            Choices") truncation (see defaults.py). 0.0 = disabled.
        xtc_threshold: Probability cutoff above which top tokens become
            candidates for XTC removal (see defaults.py).
        dynatemp_range: Dynamic temperature range (see defaults.py).
            0.0 = use plain ``temperature``; > 0 enables ``temp_ext``.
        dynatemp_exponent: Dynamic temperature exponent (see defaults.py).
        logit_bias: Optional ``{token_id: bias}`` map applied to the raw
            logits before any sampler stage. None = no bias. Matches the
            OpenAI ``logit_bias`` shape.
        n_gpu_layers: Number of layers to offload to GPU (see defaults.py).
            This and ``main_gpu``, ``split_mode`` and ``tensor_split`` take
            effect when ``LLM`` loads the model; a per-call config that
            changes them raises ``ValueError``.
        main_gpu: Primary GPU device index for inference (see defaults.py)
        split_mode: How to split model across GPUs (see defaults.py)
            0 = NONE: Use single GPU only (main_gpu)
            1 = LAYER: Split layers and KV cache across GPUs
            2 = ROW: Split with tensor parallelism (if supported)
        tensor_split: Proportion of work per GPU (default: None = auto)
            List of floats, one per GPU. Values are normalized by llama.cpp.
            Example: [1, 2] assigns 1/3 to GPU 0 and 2/3 to GPU 1.
        n_ctx: Context window size, None = auto (default: None)
        n_batch: Batch size for processing (see defaults.py)
        n_threads: Threads for generation, -1 = physical cores (see defaults.py)
        n_threads_batch: Threads for prompt processing, -1 = physical cores (see defaults.py)
        seed: Random seed for reproducibility (see defaults.py)
        stop_sequences: List of strings that stop generation (default: [])
        add_bos: Add beginning-of-sequence token (default: True)
        parse_special: Parse special tokens in prompt (default: True)

    Raises:
        ValueError: If any parameter is outside its valid range.

    Example:
        >>> # Use GPU 1 as primary device
        >>> config = GenerationConfig(main_gpu=1)
        >>>
        >>> # Multi-GPU with layer splitting
        >>> config = GenerationConfig(split_mode=1, n_gpu_layers=99)
        >>>
        >>> # Multi-GPU with tensor parallelism (row splitting)
        >>> config = GenerationConfig(split_mode=2, n_gpu_layers=99)
        >>>
        >>> # Custom tensor split: 30% GPU 0, 70% GPU 1
        >>> config = GenerationConfig(tensor_split=[0.3, 0.7])
    """

    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int = DEFAULT_TOP_K
    top_p: float = DEFAULT_TOP_P
    min_p: float = DEFAULT_MIN_P
    repeat_penalty: float = DEFAULT_REPEAT_PENALTY
    frequency_penalty: float = DEFAULT_PENALTY_FREQ
    presence_penalty: float = DEFAULT_PENALTY_PRESENT
    penalty_last_n: int = DEFAULT_PENALTY_LAST_N
    mirostat: int = DEFAULT_MIROSTAT
    mirostat_tau: float = DEFAULT_MIROSTAT_TAU
    mirostat_eta: float = DEFAULT_MIROSTAT_ETA
    typical_p: float = DEFAULT_TYPICAL_P
    typical_min_keep: int = DEFAULT_TYPICAL_MIN_KEEP
    xtc_probability: float = DEFAULT_XTC_PROBABILITY
    xtc_threshold: float = DEFAULT_XTC_THRESHOLD
    dynatemp_range: float = DEFAULT_DYNATEMP_RANGE
    dynatemp_exponent: float = DEFAULT_DYNATEMP_EXPONENT
    logit_bias: Optional[Dict[int, float]] = None
    n_gpu_layers: int = DEFAULT_N_GPU_LAYERS
    main_gpu: int = DEFAULT_MAIN_GPU
    split_mode: int = DEFAULT_SPLIT_MODE
    tensor_split: Optional[List[float]] = None
    n_ctx: Optional[int] = None
    n_batch: int = DEFAULT_N_BATCH
    n_threads: int = DEFAULT_N_THREADS
    n_threads_batch: int = DEFAULT_N_THREADS_BATCH
    seed: int = LLAMA_DEFAULT_SEED
    stop_sequences: List[str] = field(default_factory=list)
    add_bos: bool = True
    parse_special: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to a dictionary, copying mutable values."""
        return {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "penalty_last_n": self.penalty_last_n,
            "mirostat": self.mirostat,
            "mirostat_tau": self.mirostat_tau,
            "mirostat_eta": self.mirostat_eta,
            "typical_p": self.typical_p,
            "typical_min_keep": self.typical_min_keep,
            "xtc_probability": self.xtc_probability,
            "xtc_threshold": self.xtc_threshold,
            "dynatemp_range": self.dynatemp_range,
            "dynatemp_exponent": self.dynatemp_exponent,
            "logit_bias": dict(self.logit_bias) if self.logit_bias else None,
            "n_gpu_layers": self.n_gpu_layers,
            "main_gpu": self.main_gpu,
            "split_mode": self.split_mode,
            "tensor_split": self.tensor_split.copy() if self.tensor_split else None,
            "n_ctx": self.n_ctx,
            "n_batch": self.n_batch,
            "n_threads": self.n_threads,
            "n_threads_batch": self.n_threads_batch,
            "seed": self.seed,
            "stop_sequences": self.stop_sequences.copy(),
            "add_bos": self.add_bos,
            "parse_special": self.parse_special,
        }

    def __post_init__(self) -> None:
        """Validate parameters after initialization."""
        errors = []

        if self.max_tokens < 0:
            errors.append(f"max_tokens must be >= 0, got {self.max_tokens}")

        if self.temperature < 0.0:
            errors.append(f"temperature must be >= 0.0, got {self.temperature}")

        if self.top_k < 0:
            errors.append(f"top_k must be >= 0, got {self.top_k}")

        if not 0.0 <= self.top_p <= 1.0:
            errors.append(f"top_p must be between 0.0 and 1.0, got {self.top_p}")

        if not 0.0 <= self.min_p <= 1.0:
            errors.append(f"min_p must be between 0.0 and 1.0, got {self.min_p}")

        if self.repeat_penalty < 0.0:
            errors.append(f"repeat_penalty must be >= 0.0, got {self.repeat_penalty}")

        if self.penalty_last_n < -1:
            errors.append(f"penalty_last_n must be >= -1 (-1 = full context, 0 = disabled), got {self.penalty_last_n}")

        if self.mirostat not in (0, 1, 2):
            errors.append(f"mirostat must be 0, 1, or 2, got {self.mirostat}")

        if self.mirostat_tau <= 0.0:
            errors.append(f"mirostat_tau must be > 0.0, got {self.mirostat_tau}")

        if self.mirostat_eta <= 0.0:
            errors.append(f"mirostat_eta must be > 0.0, got {self.mirostat_eta}")

        if not 0.0 <= self.typical_p <= 1.0:
            errors.append(f"typical_p must be between 0.0 and 1.0, got {self.typical_p}")

        if self.typical_min_keep < 0:
            errors.append(f"typical_min_keep must be >= 0, got {self.typical_min_keep}")

        if not 0.0 <= self.xtc_probability <= 1.0:
            errors.append(f"xtc_probability must be between 0.0 and 1.0, got {self.xtc_probability}")

        if not 0.0 <= self.xtc_threshold <= 1.0:
            errors.append(f"xtc_threshold must be between 0.0 and 1.0, got {self.xtc_threshold}")

        if self.dynatemp_range < 0.0:
            errors.append(f"dynatemp_range must be >= 0.0, got {self.dynatemp_range}")

        if self.dynatemp_exponent <= 0.0:
            errors.append(f"dynatemp_exponent must be > 0.0, got {self.dynatemp_exponent}")

        if self.logit_bias is not None:
            if not isinstance(self.logit_bias, dict):
                errors.append(f"logit_bias must be a dict[int, float] or None, got {type(self.logit_bias).__name__}")
            else:
                for k, v in self.logit_bias.items():
                    if not isinstance(k, int) or isinstance(k, bool):
                        errors.append(f"logit_bias keys must be int token ids, got {type(k).__name__}")
                        break
                    if not isinstance(v, (int, float)) or isinstance(v, bool):
                        errors.append(f"logit_bias values must be numeric, got {type(v).__name__}")
                        break

        if self.n_gpu_layers < -1:
            errors.append(f"n_gpu_layers must be >= -1 (-1 = offload all), got {self.n_gpu_layers}")

        if self.main_gpu < 0:
            errors.append(f"main_gpu must be >= 0, got {self.main_gpu}")

        if self.split_mode not in (0, 1, 2):
            errors.append(f"split_mode must be 0, 1, or 2, got {self.split_mode}")

        if self.tensor_split is not None:
            if not isinstance(self.tensor_split, list):
                errors.append(f"tensor_split must be a list or None, got {type(self.tensor_split)}")
            elif any(not isinstance(v, (int, float)) or v < 0 for v in self.tensor_split):
                errors.append("tensor_split values must be non-negative numbers")

        if self.n_ctx is not None and self.n_ctx < 1:
            errors.append(f"n_ctx must be >= 1 or None, got {self.n_ctx}")

        if self.n_batch < 1:
            errors.append(f"n_batch must be >= 1, got {self.n_batch}")

        for name in ("n_threads", "n_threads_batch"):
            value = getattr(self, name)
            if value == 0 or value < -1:
                errors.append(f"{name} must be >= 1 or -1 (physical cores), got {value}")

        if self.seed == -1:
            # -1 is the common "random" spelling; the sampler takes a uint32, where random is 0xFFFFFFFF.
            self.seed = LLAMA_DEFAULT_SEED
        elif not 0 <= self.seed <= LLAMA_DEFAULT_SEED:
            errors.append(f"seed must be -1 or in [0, {LLAMA_DEFAULT_SEED}], got {self.seed}")

        if errors:
            raise ValueError("Invalid GenerationConfig: " + "; ".join(errors))


# GenerationConfig fields read only when the model loads.
_LOAD_FIELDS = ("n_gpu_layers", "main_gpu", "split_mode", "tensor_split")


def _merge_config(config: Optional[GenerationConfig], overrides: Dict[str, Any]) -> GenerationConfig:
    """A validated copy of ``config`` with ``overrides``; unknown names raise ``TypeError``."""
    if config is None:
        return GenerationConfig(**overrides)
    return GenerationConfig(**{**config.to_dict(), **overrides}) if overrides else config


def _sampler_options(config: "GenerationConfig") -> Any:
    """``config``'s sampling fields as a ``core.SamplerOptions``."""
    from .core import SamplerOptions

    o = SamplerOptions()
    for name in (
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "typical_p",
        "typical_min_keep",
        "repeat_penalty",
        "frequency_penalty",
        "presence_penalty",
        "penalty_last_n",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
        "xtc_probability",
        "xtc_threshold",
        "dynatemp_range",
        "dynatemp_exponent",
    ):
        setattr(o, name, getattr(config, name))
    o.seed = config.seed if config.seed >= 0 else LLAMA_DEFAULT_SEED  # -1: random, as LLAMA_DEFAULT_SEED
    if config.logit_bias:
        o.logit_bias = [(int(t), float(b)) for t, b in config.logit_bias.items()]
    return o


@dataclass
class GenerationStats:
    """Statistics from a generation run."""

    prompt_tokens: int
    generated_tokens: int
    total_time: float
    tokens_per_second: float
    prompt_time: float = 0.0
    generation_time: float = 0.0


@dataclass(frozen=True)
class TopLogprob:
    """One entry in a per-token ``top_logprobs`` list.

    Mirrors OpenAI's chat-completion logprobs schema (sans ``bytes``,
    which is encoder-specific and not currently surfaced).
    """

    token: str
    token_id: int
    logprob: float


@dataclass(frozen=True)
class TokenLogprob:
    """Logprob record for a single generated token.

    ``logprob`` is the log-softmax of the raw model logits at the
    sampling step -- i.e. ``log p(token | context)`` under the
    untransformed model distribution. Sampler-side transforms
    (temperature, top-k, top-p, grammar masking, penalties) reshape the
    *sampling* distribution but not the reported logprob, matching
    OpenAI's contract: a token sampled under heavy temperature scaling
    can land on a low-logprob outcome.
    """

    token: str
    token_id: int
    logprob: float
    # Optional top-K alternatives at this step, in descending logprob
    # order. Empty when the caller didn't request ``top_logprobs``.
    top_logprobs: List[TopLogprob] = field(default_factory=list)


@dataclass
class Response:
    """
    Response from text generation.

    This class wraps generated text with optional metadata and provides
    convenient conversion methods. It implements __str__ for backward
    compatibility, so it can be used anywhere a string is expected.

    Attributes:
        text: The generated text content
        stats: Optional generation statistics (tokens, timing, etc.)
        finish_reason: Why generation stopped ("stop", "length", "error")
        model: Model identifier/path used for generation

    Example:
        >>> response = complete("Hello", model_path="model.gguf")
        >>> print(response)  # Works like a string
        >>> print(response.text)  # Explicit text access
        >>> print(response.to_json())  # JSON output
        >>> data = response.to_dict()  # Dictionary for serialization
    """

    text: str
    stats: Optional[GenerationStats] = None
    finish_reason: str = "stop"
    model: str = ""
    # Populated when the call passed ``response_format=``: the validator
    # output (``json.loads(text)`` for dict schemas / ``json_object``,
    # a populated pydantic model instance for ``BaseModel`` schemas).
    # ``None`` for plain (unconstrained) generation.
    parsed: Optional[Any] = None
    # Populated when the call passed ``logprobs=True``: one entry per
    # generated token, in order. Each entry carries the sampled
    # token's raw-logit logprob plus (when ``top_logprobs > 0``) the
    # top-K alternative tokens at that step. ``None`` when logprobs
    # were not requested. Streaming generations leave this ``None``
    # because the caller assembles chunks externally.
    logprobs: Optional[List[TokenLogprob]] = None

    def __str__(self) -> str:
        """Return the text content. Enables backward-compatible string usage."""
        return self.text

    def __repr__(self) -> str:
        """Return a detailed representation."""
        text_preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return f"Response(text={text_preview!r}, finish_reason={self.finish_reason!r})"

    def __eq__(self, other: object) -> bool:
        """Compare with strings or other Response objects."""
        if isinstance(other, str):
            return self.text == other
        if isinstance(other, Response):
            return self.text == other.text
        return NotImplemented

    def __hash__(self) -> int:
        """Hash based on text content."""
        return hash(self.text)

    def __len__(self) -> int:
        """Return length of text content."""
        return len(self.text)

    def __iter__(self) -> Iterator[str]:
        """Iterate over characters in text."""
        return iter(self.text)

    def __contains__(self, item: str) -> bool:
        """Check if substring is in text."""
        return item in self.text

    def __add__(self, other: object) -> str:
        """Concatenate with strings."""
        if isinstance(other, str):
            return self.text + other
        if isinstance(other, Response):
            return self.text + other.text
        return NotImplemented

    def __radd__(self, other: object) -> str:
        """Support string + Response."""
        if isinstance(other, str):
            return other + self.text
        return NotImplemented

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert response to dictionary.

        Returns:
            Dictionary containing all response data.

        Example:
            >>> response = complete("Hello", model_path="model.gguf")
            >>> data = response.to_dict()
            >>> print(data["text"])
        """
        result: Dict[str, Any] = {
            "text": self.text,
            "finish_reason": self.finish_reason,
            "model": self.model,
        }
        if self.stats is not None:
            result["stats"] = {
                "prompt_tokens": self.stats.prompt_tokens,
                "generated_tokens": self.stats.generated_tokens,
                "total_time": self.stats.total_time,
                "tokens_per_second": self.stats.tokens_per_second,
                "prompt_time": self.stats.prompt_time,
                "generation_time": self.stats.generation_time,
            }
        return result

    def to_json(self, indent: Optional[int] = None) -> str:
        """
        Convert response to JSON string.

        Args:
            indent: JSON indentation level (None for compact)

        Returns:
            JSON string representation.

        Example:
            >>> response = complete("Hello", model_path="model.gguf")
            >>> print(response.to_json(indent=2))
        """
        import json

        return json.dumps(self.to_dict(), indent=indent)


class _SigintHandle:
    """Restorer returned by ``LLM.install_sigint_handler()``.

    Acts as a context manager (``__exit__`` restores the prior handler) and
    as an imperative handle (call ``.restore()`` directly). Idempotent --
    a second restore is a no-op.

    Standard last-installed-first-restored caveat applies: if multiple
    handlers are stacked, restore them in reverse order.
    """

    __slots__ = ("_previous", "_restored")

    def __init__(self, previous: Callable[[int, Optional[FrameType]], Any] | int | None) -> None:
        self._previous = previous
        self._restored = False

    def restore(self) -> None:
        if self._restored:
            return
        try:
            signal.signal(signal.SIGINT, self._previous)
        except (ValueError, TypeError):
            # Off-main-thread or unrestorable handler; best-effort.
            pass
        self._restored = True

    def __enter__(self) -> "_SigintHandle":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.restore()


class LLM:
    """
    High-level LLM interface over ``inferna.core``.

    Holds one ``core.Model`` and creates a ``core.Session`` on demand, sized
    to ``config.n_ctx`` or, when that is None, to prompt plus ``max_tokens``.
    The session is reused while it is large enough, so a follow-up prompt
    sharing a prefix with the previous turn reuses its KV.

    One caller at a time: a concurrent call from another thread raises
    RuntimeError. Use one LLM per thread, or share one ``core.Model``
    between per-thread ``core.Session`` objects.

    Example:
        >>> with LLM("models/llama.gguf", temperature=0.9, max_tokens=100) as llm:
        >>>     print(llm("What is Python?"))
        >>>     for chunk in llm("Tell me a joke", stream=True):
        >>>         print(chunk, end="")
    """

    def __init__(
        self,
        model_path: str,
        config: Optional[GenerationConfig] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Load a model.

        Args:
            model_path: Path to GGUF model file
            config: Generation configuration (uses defaults if None)
            verbose: Print detailed information and keep llama.cpp logging
            **kwargs: Per-field overrides on a copy of ``config``. Unknown
                names raise ``TypeError`` from the dataclass constructor.

        Example:
            >>> llm = LLM("model.gguf", temperature=0.9, max_tokens=100)
            >>> llm = LLM("model.gguf", config=GenerationConfig(temperature=0.9), temperature=0.5)
        """
        self.model_path = model_path
        self.verbose = verbose
        self._closed = False
        self._last_stream_stats: Optional[GenerationStats] = None
        # Non-blocking contention check, not a thread-id check: sequential
        # hand-off between threads (asyncio.to_thread) keeps working.
        self._busy_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._session: Optional[Any] = None
        self._ctx_size = 0
        self._n_batch = 0
        self._loras: List[Tuple[LoraAdapter, float]] = []
        self._embedder: Optional[Any] = None
        self._embed_key: Optional[Tuple[str, bool]] = None
        self._embed_n_ctx = 0

        self.config = _merge_config(config, kwargs)

        if not verbose:
            disable_logging()
        cfg = self.config
        if verbose:
            print(f"Loading model: {model_path}")
        self.model = core.Model(
            model_path,
            n_gpu_layers=cfg.n_gpu_layers,
            main_gpu=cfg.main_gpu,
            split_mode=cfg.split_mode,
            tensor_split=[float(v) for v in cfg.tensor_split or []],
        )
        if verbose:
            print(f"Model loaded: {self.model.n_params} parameters, vocabulary {self.model.n_vocab}")

    def __enter__(self) -> "LLM":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            try:
                self.close()
            except Exception:
                pass

    def close(self) -> None:
        """Free the session, the embedder and the LoRA apply-list. The model stays loaded.

        The instance stays usable: the next call creates a new session.
        """
        if getattr(self, "_closed", True):
            return
        self._drop_session()
        self._drop_embedder()
        self._loras = []
        self._closed = True

    def _drop_session(self) -> None:
        session, self._session, self._ctx_size = getattr(self, "_session", None), None, 0
        if session is not None:
            try:
                session.close()
            except RuntimeError:
                pass  # a live stream holds it; it is freed when the stream is

    def _drop_embedder(self) -> None:
        emb, self._embedder, self._embed_key, self._embed_n_ctx = getattr(self, "_embedder", None), None, None, 0
        if emb is not None:
            try:
                emb.close()
            except RuntimeError:
                pass

    def cancel(self) -> None:
        """Stop an in-flight generation from any thread, mid-decode included.

        The call returns what was produced, with ``finish_reason`` "cancelled".
        The request is cleared when the next generation starts.
        """
        self._cancel_event.set()
        session = self._session
        if session is not None:
            session.cancel()

    @property
    def cancel_requested(self) -> bool:
        """Whether ``cancel()`` has been called and not yet cleared."""
        return self._cancel_event.is_set()

    def install_sigint_handler(self) -> _SigintHandle:
        """Install a SIGINT handler that calls ``self.cancel()``; main thread only.

        Returns:
            A handle that restores the previous handler on ``__exit__`` or ``.restore()``.

        Example::

            with llm.install_sigint_handler():
                for chunk in llm("Long prompt", stream=True):
                    print(chunk, end="", flush=True)
        """
        previous = signal.signal(signal.SIGINT, lambda *_: self.cancel())
        return _SigintHandle(previous)

    def _try_acquire_busy(self) -> None:
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError(
                "LLM is currently being used by another thread. llama.cpp "
                "contexts are not thread-safe — create one LLM per thread "
                "instead of sharing a single instance across threads."
            )

    def reset_context(self) -> None:
        """Drop the session, so the next generation starts with an empty KV cache."""
        self._try_acquire_busy()
        try:
            self._drop_session()
        finally:
            self._busy_lock.release()

    @property
    def _kv_seq_tokens(self) -> List[int]:
        """Tokens whose KV the next generation can reuse."""
        return list(self._session.cached_tokens) if self._session is not None else []

    # ------------------------------------------------------------------
    # LoRA adapters
    # ------------------------------------------------------------------

    def load_lora(self, path: str, scale: float = 1.0) -> LoraAdapter:
        """Load a LoRA adapter and apply it with ``scale``.

        The apply-list survives ``reset_context()`` and session resizes.

        Raises:
            FileNotFoundError: ``path`` does not exist.
            ValueError: the adapter fails to load, e.g. for another base model.
        """
        adapter = self.model.load_lora(path)
        self._loras.append((adapter, scale))
        self._apply_loras()
        return adapter

    def unload_lora(self, adapter: LoraAdapter) -> None:
        """Remove an adapter returned by :meth:`load_lora`.

        Raises:
            ValueError: ``adapter`` is not applied.
        """
        kept = [(a, s) for (a, s) in self._loras if a is not adapter]
        if len(kept) == len(self._loras):
            raise ValueError("unload_lora: adapter is not currently applied")
        self._loras = kept
        self._apply_loras()

    def clear_loras(self) -> None:
        """Remove every LoRA adapter."""
        self._loras = []
        self._apply_loras()

    def list_loras(self) -> List[Tuple[LoraAdapter, float]]:
        """A copy of the applied (adapter, scale) list."""
        return list(self._loras)

    def _apply_loras(self) -> None:
        if self._session is not None:
            self._session.set_loras(self._loras)

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed(
        self,
        text: Union[str, List[str]],
        pooling: str = "mean",
        normalize: bool = True,
    ) -> Union[List[float], List[List[float]]]:
        """Embed one string or a list of strings with a ``core.Embedder``.

        Args:
            text: A string or a list of strings.
            pooling: ``"mean"``, ``"cls"`` (first token) or ``"last"`` (last token).
            normalize: L2-normalize each vector.

        Returns:
            One ``list[float]`` for a string, else one per string. Texts that
            tokenize to nothing give zero vectors; texts longer than the
            model's training context are truncated.

        Raises:
            ValueError: an unknown ``pooling``.
        """
        if pooling not in ("mean", "cls", "last"):
            raise ValueError(f"Invalid pooling type: {pooling!r}. Must be one of: 'mean', 'cls', 'last'")
        single = isinstance(text, str)
        texts = [text] if isinstance(text, str) else list(text)
        if not texts:
            return []
        self._try_acquire_busy()
        try:
            lengths = [len(self.model.tokenize(t, add_special=True, parse_special=False)) for t in texts]
            emb = self._ensure_embedder(min(max(lengths), self.model.n_ctx_train), pooling, normalize)
            idx = [i for i, n in enumerate(lengths) if n > 0]
            zero = [0.0] * self.model.n_embd
            out: List[List[float]] = [zero] * len(texts)
            for i, vec in zip(idx, emb.embed([texts[i] for i in idx])):
                out[i] = vec.tolist()
        finally:
            self._busy_lock.release()
        return out[0] if single else out

    def _ensure_embedder(self, n_tokens: int, pooling: str, normalize: bool) -> Any:
        self._closed = False
        key = (pooling, normalize)
        if self._embedder is not None and self._embed_key == key and self._embed_n_ctx >= n_tokens:
            return self._embedder
        n_ctx = max(n_tokens, self._embed_n_ctx if self._embed_key == key else 0, 32)
        self._drop_embedder()
        self._embedder = core.Embedder(
            self.model,
            n_ctx=n_ctx,
            n_batch=n_ctx,
            n_threads=self.config.n_threads,
            pooling=pooling,
            normalize=normalize,
        )
        self._embed_key, self._embed_n_ctx = key, n_ctx
        return self._embedder

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _ensure_session(self, prompt: str, config: GenerationConfig) -> Any:
        """The live session, created or grown to fit ``prompt`` plus ``max_tokens``."""
        self._closed = False
        if config.n_ctx is not None:
            required = config.n_ctx
        else:
            n_prompt = len(self.model.tokenize(prompt, add_special=config.add_bos, parse_special=config.parse_special))
            required = n_prompt + config.max_tokens
        if self._session is not None and self._ctx_size >= required and self._n_batch == config.n_batch:
            self._session.set_threads(config.n_threads, config.n_threads_batch)
            return self._session
        if self.verbose:
            print(f"Creating context: {self._ctx_size} -> {required} tokens")
        self._drop_session()
        session = core.Session(
            self.model,
            n_ctx=max(required, 1),
            n_batch=config.n_batch,
            n_threads=config.n_threads,
            n_threads_batch=config.n_threads_batch,
        )
        if self._loras:
            session.set_loras(self._loras)
        self._session, self._ctx_size, self._n_batch = session, max(required, 1), config.n_batch
        return session

    def _check_load_fields(self, config: GenerationConfig) -> None:
        """Raise if ``config`` asks for a different model placement than the one loaded."""
        for name in _LOAD_FIELDS:
            want, have = getattr(config, name), getattr(self.config, name)
            if want != have:
                raise ValueError(
                    f"{name}={want!r} differs from the loaded model's {name}={have!r}; "
                    "it is fixed at load time, so create a new LLM to change it"
                )

    def _start(
        self, prompt: str, config: Optional[GenerationConfig], response_format: Optional[Any]
    ) -> Tuple[GenerationConfig, Any, Dict[str, Any], Optional[CompiledResponseFormat]]:
        """Resolve config, sampler and session for one generation."""
        config = config or self.config
        self._check_load_fields(config)
        compiled = compile_response_format(response_format)
        sampling = _sampler_options(config)
        if compiled is not None:
            sampling.grammar = compiled.grammar
            sampling.grammar_root = compiled.grammar_root
        self._cancel_event.clear()
        session = self._ensure_session(prompt, config)
        kwargs = dict(
            max_tokens=config.max_tokens,
            stop=[s for s in config.stop_sequences if s],  # "" would match everywhere
            add_special=config.add_bos,
            parse_special=config.parse_special,
        )
        return config, session, {"sampling": sampling, **kwargs}, compiled

    def __call__(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        stream: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
        response_format: Optional[Any] = None,
        logprobs: bool = False,
        top_logprobs: int = 0,
    ) -> Union[Response, Iterator[str]]:
        """
        Generate text from a prompt.

        Args:
            prompt: Input text prompt
            config: Generation configuration (uses instance config if None)
            stream: If True, return an iterator of text chunks
            on_token: Called with each chunk
            response_format: ``{"type": "json_object"}``,
                ``{"type": "json_schema", "schema": <dict | BaseModel>}`` or a
                pydantic ``BaseModel`` subclass. Generation is grammar-constrained
                and the text is parsed onto ``Response.parsed``.
            logprobs: Attach one ``TokenLogprob`` per generated token: the
                log-softmax of the raw logits, before any sampler transform.
            top_logprobs: When ``> 0``, also attach the top-K alternatives.
                Implies ``logprobs=True``.

        Returns:
            Response (stream=False) or an iterator of text chunks (stream=True).
            Dropping the iterator early stops generation.
        """
        if top_logprobs < 0:
            raise ValueError(f"top_logprobs must be >= 0, got {top_logprobs}")
        if top_logprobs > 0:
            logprobs = True
        if logprobs and stream:
            raise NotImplementedError("stream=True with logprobs=True is not supported yet")
        self._try_acquire_busy()
        if stream:
            try:
                return self._stream(prompt, config, on_token, response_format)
            except BaseException:
                self._busy_lock.release()
                raise
        try:
            return self._generate(prompt, config, on_token, response_format, logprobs, top_logprobs)
        finally:
            self._busy_lock.release()

    def _generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        on_token: Optional[Callable[[str], None]] = None,
        response_format: Optional[Any] = None,
        logprobs: bool = False,
        top_logprobs: int = 0,
    ) -> Response:
        config, session, kwargs, compiled = self._start(prompt, config, response_format)
        t0 = time.time()
        r = session.generate(prompt, logprobs=logprobs, top_logprobs=top_logprobs, on_token=on_token, **kwargs)
        parsed: Optional[Any] = None
        if compiled is not None:
            try:
                parsed = compiled.validator(r.text)
            except ValueError:
                parsed = None  # max_tokens can cut the structure off
        return Response(
            text=r.text,
            stats=_stats(r, time.time() - t0),
            finish_reason=r.finish_reason,
            model=self.model_path,
            parsed=parsed,
            logprobs=[_token_logprob(lp) for lp in r.logprobs or []] if logprobs else None,
        )

    def _stream(
        self,
        prompt: str,
        config: Optional[GenerationConfig],
        on_token: Optional[Callable[[str], None]],
        response_format: Optional[Any],
    ) -> "_LLMStream":
        """Start a TokenStream now, so argument errors raise at the call; the busy lock goes with it."""
        _, session, kwargs, _ = self._start(prompt, config, response_format)
        return _LLMStream(self, session.stream(prompt, **kwargs), on_token)

    def _complete(self, prompt: str, config: Optional[GenerationConfig] = None) -> Response:
        """Non-streaming ``__call__`` with a ``Response`` return type; ``AsyncLLM`` runs it in a thread."""
        self._try_acquire_busy()
        try:
            return self._generate(prompt, config)
        finally:
            self._busy_lock.release()

    def chat(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        stream: bool = False,
        template: Optional[str] = None,
        enable_thinking: bool = True,
    ) -> Union[Response, Iterator[str]]:
        """
        Generate a reply to chat messages, rendered with the model's chat template.

        Args:
            messages: ``[{"role": ..., "content": ...}, ...]``
            config: Generation configuration (uses instance config if None)
            stream: If True, return an iterator of text chunks
            template: A template name ("llama3", "chatml", ...) or Jinja source.
                None uses the model's default.
            enable_thinking: False turns reasoning off in templates that read
                the variable (Qwen3, ...).
        """
        prompt = self._apply_template(messages, template, enable_thinking=enable_thinking)
        return self(prompt, config=config, stream=stream)

    def _apply_template(
        self,
        messages: List[Dict[str, str]],
        template: Optional[str] = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        """See :func:`inferna._internal.chat_template.apply_template`."""
        return _apply_chat_template(self.model, messages, template, add_generation_prompt, enable_thinking)

    def get_chat_template(self, template_name: Optional[str] = None) -> str:
        """Return the chat template string for ``template_name`` (or the model's default)."""
        return _get_chat_template(self.model, template_name)


class _LLMStream:
    """Iterator over an LLM's TokenStream. Holds the LLM's busy lock until it ends.

    ``close()``, the end of iteration, or garbage collection stops generation,
    joins the worker and releases the lock, even when iteration never started.
    """

    def __init__(self, llm: LLM, ts: Any, on_token: Optional[Callable[[str], None]]) -> None:
        self._llm = llm
        self._ts = ts
        self._on_token = on_token
        self._t0 = time.time()
        self._closed = False

    def __iter__(self) -> "_LLMStream":
        return self

    def __next__(self) -> str:
        if self._closed:
            raise StopIteration
        try:
            piece = cast(str, next(self._ts))
            if self._on_token is not None:
                self._on_token(piece)
        except BaseException:
            self.close()
            raise
        return piece

    def close(self) -> None:
        """Stop generation if it is running. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            self._ts.close()
            r = self._ts.result
            if r is not None:
                self._llm._last_stream_stats = _stats(r, time.time() - self._t0)
        finally:
            self._llm._busy_lock.release()

    def __enter__(self) -> "_LLMStream":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            self.close()


def _stats(r: Any, total_time: float) -> GenerationStats:
    n = len(r.tokens)
    return GenerationStats(
        prompt_tokens=r.n_prompt,
        generated_tokens=n,
        total_time=total_time,
        tokens_per_second=n / total_time if total_time > 0 else 0.0,
        prompt_time=r.prompt_ms / 1000.0,
        generation_time=r.generate_ms / 1000.0,
    )


def _token_logprob(lp: Tuple[int, str, float, List[Tuple[int, str, float]]]) -> TokenLogprob:
    token_id, piece, logprob, top = lp
    return TokenLogprob(
        token=piece,
        token_id=token_id,
        logprob=logprob,
        top_logprobs=[TopLogprob(token=p, token_id=t, logprob=v) for t, p, v in top],
    )


# Convenience functions


def complete(
    prompt: str,
    model_path: str,
    config: Optional[GenerationConfig] = None,
    stream: bool = False,
    verbose: bool = False,
    **kwargs: Any,
) -> Union[Response, Iterator[str]]:
    """
    Convenience function for one-off text completion.

    For repeated completions, use the LLM class for better performance.

    Args:
        prompt: Input text prompt
        model_path: Path to GGUF model file
        config: Generation configuration
        stream: If True, return iterator of text chunks
        verbose: Enable detailed logging from llama.cpp
        **kwargs: Additional config parameters (override config values)

    Returns:
        Response object (if stream=False) or iterator of text chunks (if stream=True).
        The Response can be used as a string: print(response), str(response), etc.

    Example:
        >>> response = complete("Hello", model_path="models/llama.gguf")
        >>> print(response)  # Works like a string
        >>> print(response.text)  # Explicit text access
        >>> print(response.stats.tokens_per_second)  # Access stats
        >>> print(response.to_json())  # JSON output
        >>>
        >>> # With custom parameters
        >>> response = complete(
        >>>     "Tell me a joke",
        >>>     model_path="models/llama.gguf",
        >>>     temperature=0.9,
        >>>     max_tokens=100
        >>> )
    """
    with LLM(model_path, config=config, verbose=verbose, **kwargs) as llm:
        return llm(prompt, stream=stream)


def chat(
    messages: List[Dict[str, str]],
    model_path: str,
    config: Optional[GenerationConfig] = None,
    stream: bool = False,
    verbose: bool = False,
    template: Optional[str] = None,
    enable_thinking: bool = True,
    **kwargs: Any,
) -> Union[Response, Iterator[str]]:
    """
    Convenience function for chat-style generation.

    Uses the model's built-in chat template if available, otherwise falls back
    to a simple format. You can also specify a custom template.

    Args:
        messages: List of message dicts with 'role' and 'content' keys
        model_path: Path to GGUF model file
        config: Generation configuration
        stream: If True, return iterator of text chunks
        verbose: Enable detailed logging from llama.cpp
        template: Custom chat template name (e.g., "llama3", "chatml", "mistral").
                  If None, uses the model's default template.
                  See llama.cpp wiki for supported templates.
        enable_thinking: False turns reasoning off in templates that read
            the variable (Qwen3, ...).
        **kwargs: Additional config parameters

    Returns:
        Response object (if stream=False) or iterator of text chunks (if stream=True)

    Example:
        >>> messages = [
        >>>     {"role": "system", "content": "You are a helpful assistant."},
        >>>     {"role": "user", "content": "What is Python?"}
        >>> ]
        >>> response = chat(messages, model_path="models/llama.gguf")
        >>> print(response)  # Works like a string
        >>> print(response.stats)  # Access statistics
        >>>
        >>> # With explicit template
        >>> response = chat(messages, model_path="models/llama.gguf", template="chatml")
    """
    prompt = apply_chat_template(messages, model_path, template, verbose=verbose, enable_thinking=enable_thinking)
    return complete(prompt, model_path, config, stream, verbose=verbose, **kwargs)


def apply_chat_template(
    messages: List[Dict[str, str]],
    model_path: str,
    template: Optional[str] = None,
    add_generation_prompt: bool = True,
    verbose: bool = False,
    enable_thinking: bool = True,
) -> str:
    """
    Apply a chat template to format messages into a prompt string.

    Uses the model's built-in chat template from its GGUF metadata. If no template
    is found, falls back to a simple User/Assistant format.

    Supported templates (built into llama.cpp):
        - llama2, llama3
        - chatml (used by many models including Qwen, Yi, etc.)
        - mistral, mistral-v1, mistral-v3, mistral-v3-tekken, mistral-v7
        - phi3, phi4
        - falcon3
        - deepseek, deepseek2, deepseek3
        - command-r
        - vicuna, vicuna-orca
        - zephyr
        - gemma, gemma2
        - orion
        - openchat
        - monarch
        - exaone3
        - granite
        - gigachat
        - megrez

    See: https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template

    Args:
        messages: List of message dicts with 'role' and 'content' keys.
                  Supported roles: 'system', 'user', 'assistant'
        model_path: Path to GGUF model file
        template: Optional template name to use instead of model's default.
                  If None, uses the model's built-in template.
        add_generation_prompt: If True, adds the assistant prompt prefix
        verbose: Enable detailed logging
        enable_thinking: False turns reasoning off in templates that read
            the variable (Qwen3, ...).

    Returns:
        Formatted prompt string ready for generation

    Example:
        >>> messages = [
        >>>     {"role": "system", "content": "You are helpful."},
        >>>     {"role": "user", "content": "Hello!"}
        >>> ]
        >>> prompt = apply_chat_template(messages, "model.gguf")
        >>> print(prompt)
        <|im_start|>system
        You are helpful.<|im_end|>
        <|im_start|>user
        Hello!<|im_end|>
        <|im_start|>assistant
    """
    if not verbose:
        disable_logging()
    model = core.Model(model_path, n_gpu_layers=0, vocab_only=True)  # the template is metadata
    return _apply_chat_template(model, messages, template, add_generation_prompt, enable_thinking)


def get_chat_template(model_path: str, template_name: Optional[str] = None) -> str:
    """
    Get the chat template string from a model.

    Args:
        model_path: Path to GGUF model file
        template_name: Optional specific template name to retrieve

    Returns:
        Template string, or empty string if not found

    Example:
        >>> template = get_chat_template("models/llama.gguf")
        >>> print(template)  # Shows the Jinja-style template
    """
    disable_logging()
    model = core.Model(model_path, n_gpu_layers=0, vocab_only=True)
    return _get_chat_template(model, template_name)


def simple(
    model_path: str,
    prompt: str,
    n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
    n_predict: int = 32,
    n_ctx: Optional[int] = None,
    verbose: bool = False,
) -> bool:
    """
    Simple, educational example showing raw llama.cpp usage.

    This function demonstrates how to use llama.cpp primitives directly
    without the abstractions provided by LLM or complete().

    Args:
        model_path: Path to GGUF model file
        prompt: Input text prompt
        n_gpu_layers: Number of GPU layers; -1 offloads all (default: -1)
        n_predict: Number of tokens to generate (default: 32)
        n_ctx: Context size (default: auto-calculated)
        verbose: Enable llama.cpp logging (default: False)

    Returns:
        True if successful
    """
    from .llama import llama_cpp as cy

    # load dynamic backends

    if not verbose:
        cy.disable_logging()

    cy.ggml_backend_load_all()

    # initialize the model

    model_params = cy.LlamaModelParams()
    model_params.n_gpu_layers = n_gpu_layers

    model = cy.LlamaModel(model_path, model_params)
    vocab = model.get_vocab()

    # tokenize the prompt
    print(f"vocab.n_vocab = {vocab.n_vocab}")

    # find the number of tokens in the prompt
    prompt_tokens = vocab.tokenize(prompt, add_special=True, parse_special=True)
    n_prompt = len(prompt_tokens)
    print(f"n_prompt: {n_prompt}")

    # initialize the context

    ctx_params = cy.LlamaContextParams()
    # n_ctx is the context size
    if n_ctx is not None:
        ctx_params.n_ctx = n_ctx
    else:
        ctx_params.n_ctx = n_prompt + n_predict - 1
    # n_batch is the maximum number of tokens that can be processed in a single call to llama_decode
    ctx_params.n_batch = n_prompt
    # threads: llama.cpp defaults to 4; physical cores are faster for both prompt and generation
    ctx_params.n_threads = ctx_params.n_threads_batch = resolve_n_threads()
    # enable performance counters
    ctx_params.no_perf = False

    ctx = cy.LlamaContext(model, ctx_params)

    # initialize the sampler

    sparams = cy.LlamaSamplerChainParams()
    sparams.no_perf = False

    smplr = cy.LlamaSampler(sparams)
    smplr.add_suppress_tokens(vocab)
    smplr.add_greedy()

    # print the prompt token-by-token
    print()
    prompt_bytes = b"".join(vocab.token_to_piece_bytes(i, lstrip=0, special=False) for i in prompt_tokens)
    print(prompt_bytes.decode("utf-8", errors="replace"))

    # prepare a batch for the prompt
    batch = cy.llama_batch_get_one(prompt_tokens)

    # main loop
    t_main_start: int = cy.ggml_time_us()
    n_decode = 0

    n_pos = n_prompt
    # Bytes, decoded once at the end: a multi-byte character can span tokens.
    response = b""
    for i in range(n_predict):
        ctx.decode(batch)

        # sample the next token
        new_token_id = smplr.sample(ctx, -1)

        # is it an end of generation?
        if vocab.is_eog(new_token_id):
            break

        response += vocab.token_to_piece_bytes(new_token_id, special=True)

        # prepare the next batch with the sampled token
        batch = cy.llama_batch_get_one([new_token_id], n_pos)
        n_pos += 1

        n_decode += 1

    print()
    print(f"response: {response.decode('utf-8', errors='replace')}")
    print()

    t_main_end: int = cy.ggml_time_us()

    print(
        "decoded %d tokens in %.2f s, speed: %.2f t/s"
        % (n_decode, (t_main_end - t_main_start) / 1000000.0, n_decode / ((t_main_end - t_main_start) / 1000000.0))
    )
    print()

    smplr.print_perf_data()
    ctx.print_perf_data()

    return True


# =============================================================================
# Async API
# =============================================================================


class AsyncLLM:
    """
    asyncio front end for :class:`LLM`. Generation runs in the default executor.

    Calls on one instance are serialized by an ``asyncio.Lock``. For parallel
    requests use several instances.

    Example:
        >>> async with AsyncLLM("model.gguf", temperature=0.9) as llm:
        >>>     print(await llm("What is Python?"))
        >>>     async for chunk in llm.stream("Tell me a joke"):
        >>>         print(chunk, end="", flush=True)
    """

    def __init__(
        self,
        model_path: str,
        config: Optional[GenerationConfig] = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        """Load a model; the arguments are as for :class:`LLM`."""
        self._llm = LLM(model_path, config=config, verbose=verbose, **kwargs)
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> "AsyncLLM":
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Release the session and embedder."""
        await asyncio.to_thread(self._llm.close)

    async def reset_context(self) -> None:
        """Drop the session, so the next generation starts with an empty KV cache."""
        await asyncio.to_thread(self._llm.reset_context)

    @property
    def config(self) -> GenerationConfig:
        return self._llm.config

    @property
    def model_path(self) -> str:
        return self._llm.model_path

    async def __call__(self, prompt: str, config: Optional[GenerationConfig] = None, **kwargs: Any) -> Response:
        """
        Generate text from a prompt. ``kwargs`` override fields of ``config``.

        Cancelling the awaiting task cancels generation.
        """
        effective = self._build_config(config, kwargs) if kwargs else config
        async with self._lock:
            return await self._run(self._llm._complete, prompt, effective)

    def stream(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> "_AsyncLLMStream":
        """
        Yield text chunks as they are generated.

        Leaving the loop early, cancelling the task, or a ``timeout`` (seconds
        per chunk) stops generation and frees the instance.

        Raises:
            asyncio.TimeoutError: no chunk arrived within ``timeout``.
        """
        effective = self._build_config(config, kwargs) if kwargs else config
        return _AsyncLLMStream(self, prompt, effective, timeout)

    async def _run(self, fn: Callable[..., Response], *args: Any) -> Response:
        """Run ``fn`` in a thread; on task cancellation, cancel generation and wait for it."""
        fut = asyncio.ensure_future(asyncio.to_thread(fn, *args))
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            self._llm.cancel()
            try:
                await fut
            except Exception:
                pass
            raise

    async def chat(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        template: Optional[str] = None,
        enable_thinking: bool = True,
    ) -> Response:
        """Generate a reply to chat messages; see :meth:`LLM.chat`."""
        prompt = self._llm._apply_template(messages, template, enable_thinking=enable_thinking)
        async with self._lock:
            return await self._run(self._llm._complete, prompt, config)

    def get_chat_template(self, template_name: Optional[str] = None) -> str:
        """Return the chat template string for ``template_name`` (or the model's default)."""
        return self._llm.get_chat_template(template_name)

    def _build_config(self, base_config: Optional[GenerationConfig], overrides: Dict[str, Any]) -> GenerationConfig:
        return _merge_config(base_config or self._llm.config, overrides)


class _AsyncLLMStream:
    """Async iterator for :meth:`AsyncLLM.stream`.

    A class, not an async generator: dropping it after ``break`` closes it at
    once, where an async generator would hold the lock until finalized.
    """

    def __init__(self, owner: AsyncLLM, prompt: str, config: Optional[GenerationConfig], timeout: Optional[float]):
        self._owner = owner
        self._prompt = prompt
        self._config = config
        self._timeout = timeout
        self._it: Optional[Iterator[str]] = None
        self._pending: Optional["asyncio.Future[Any]"] = None
        self._locked = False
        self._done = False

    def __aiter__(self) -> "_AsyncLLMStream":
        return self

    async def __anext__(self) -> str:
        if self._done:
            raise StopAsyncIteration
        loop = asyncio.get_running_loop()
        try:
            if self._it is None:
                await self._owner._lock.acquire()
                self._locked = True
                llm = self._owner._llm
                self._it = await asyncio.to_thread(
                    lambda: cast(Iterator[str], llm(self._prompt, self._config, stream=True))
                )
            self._pending = loop.run_in_executor(None, next, self._it, None)
            piece = await asyncio.wait_for(asyncio.shield(self._pending), self._timeout)
            self._pending = None
        except BaseException:
            await self.aclose()
            raise
        if piece is None:
            await self.aclose()
            raise StopAsyncIteration
        return cast(str, piece)

    async def aclose(self) -> None:
        """Stop generation and free the instance. Idempotent."""
        if self._done:
            return
        self._done = True
        try:
            if self._pending is not None:
                self._owner._llm.cancel()  # unblocks next() in the worker
                try:
                    await self._pending
                except Exception:
                    pass
                self._pending = None
            close = getattr(self._it, "close", None)
            if close is not None:
                await asyncio.to_thread(close)
        finally:
            self._release()

    def _release(self) -> None:
        if self._locked:
            self._locked = False
            self._owner._lock.release()

    async def __aenter__(self) -> "_AsyncLLMStream":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __del__(self) -> None:
        if getattr(self, "_done", True):
            return
        self._done = True
        if self._pending is None:
            close = getattr(self._it, "close", None)
            if close is not None:
                close()  # cancels and joins the worker; brief
        else:
            self._owner._llm.cancel()  # the LLM stream frees itself when collected
        self._release()


async def complete_async(
    prompt: str, model_path: str, config: Optional[GenerationConfig] = None, verbose: bool = False, **kwargs: Any
) -> Response:
    """
    Async convenience function for one-off text completion.

    For repeated completions, use the AsyncLLM class for better performance
    (avoids reloading the model each time).

    Args:
        prompt: Input text prompt
        model_path: Path to GGUF model file
        config: Generation configuration
        verbose: Enable detailed logging
        **kwargs: Additional config parameters (temperature, max_tokens, etc.)

    Returns:
        Response object with text and statistics

    Example:
        >>> response = await complete_async(
        >>>     "What is Python?",
        >>>     model_path="model.gguf",
        >>>     temperature=0.7
        >>> )
        >>> print(response)  # Works like a string
        >>> print(response.stats)  # Access statistics
    """
    return cast(
        Response,
        await asyncio.to_thread(
            complete,
            prompt,
            model_path,
            config,
            False,  # stream=False
            verbose,
            **kwargs,
        ),
    )


async def chat_async(
    messages: List[Dict[str, str]],
    model_path: str,
    config: Optional[GenerationConfig] = None,
    verbose: bool = False,
    enable_thinking: bool = True,
    **kwargs: Any,
) -> Response:
    """
    Async convenience function for chat-style generation.

    Args:
        messages: List of message dicts with 'role' and 'content' keys
        model_path: Path to GGUF model file
        config: Generation configuration
        verbose: Enable detailed logging
        enable_thinking: See :func:`chat`.
        **kwargs: Additional config parameters

    Returns:
        Response object with text and statistics

    Example:
        >>> messages = [
        >>>     {"role": "system", "content": "You are a helpful assistant."},
        >>>     {"role": "user", "content": "What is Python?"}
        >>> ]
        >>> response = await chat_async(messages, model_path="model.gguf")
        >>> print(response)  # Works like a string
    """
    return cast(
        Response,
        await asyncio.to_thread(
            chat,
            messages,
            model_path,
            config,
            False,  # stream=False
            verbose,
            enable_thinking=enable_thinking,
            **kwargs,
        ),
    )


async def stream_complete_async(
    prompt: str, model_path: str, config: Optional[GenerationConfig] = None, verbose: bool = False, **kwargs: Any
) -> AsyncIterator[str]:
    """
    Async streaming completion for one-off use.

    For repeated completions, use AsyncLLM.stream() for better performance.

    Args:
        prompt: Input text prompt
        model_path: Path to GGUF model file
        config: Generation configuration
        verbose: Enable detailed logging
        **kwargs: Additional config parameters

    Yields:
        Text chunks as they are generated

    Example:
        >>> async for chunk in stream_complete_async("Tell me a story", "model.gguf"):
        >>>     print(chunk, end="", flush=True)
    """
    async with AsyncLLM(model_path, config=config, verbose=verbose, **kwargs) as llm:
        async for chunk in llm.stream(prompt):
            yield chunk
