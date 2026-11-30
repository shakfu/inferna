"""
Batching Utilities for Efficient Inference

This module provides utilities for batching multiple requests together
for efficient parallel processing.

Example:
    >>> from inferna.batching import BatchGenerator
    >>>
    >>> batch_gen = BatchGenerator("models/llama.gguf", batch_size=4)
    >>>
    >>> prompts = [
    >>>     "What is 2+2?",
    >>>     "What is 3+3?",
    >>>     "What is 4+4?",
    >>>     "What is 5+5?"
    >>> ]
    >>>
    >>> results = batch_gen.generate_batch(prompts)
    >>> for prompt, response in zip(prompts, results):
    >>>     print(f"{prompt} -> {response}")
"""

from typing import Any, List, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

from . import core
from .defaults import DEFAULT_N_GPU_LAYERS
from .utils.platform import resolve_n_threads
from .llama.llama_cpp import disable_logging
from .api import GenerationConfig, Response, GenerationStats, _sampler_options


@dataclass
class BatchRequest:
    """Single request in a batch."""

    id: int
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7


@dataclass
class BatchResponse:
    """Response for a single request in a batch."""

    id: int
    prompt: str
    response: str
    tokens_generated: int
    time_taken: float


class BatchGenerator:
    """
    Batch generator for efficient parallel inference.

    This class processes multiple prompts in parallel using llama.cpp's
    batching capabilities for improved throughput.

    Supports context manager protocol for automatic resource cleanup:
        >>> with BatchGenerator("models/llama.gguf", batch_size=8) as batch_gen:
        >>>     responses = batch_gen.generate_batch([
        >>>         "What is Python?",
        >>>         "What is Rust?",
        >>>         "What is Go?"
        >>>     ])

    Or explicit cleanup:
        >>> batch_gen = BatchGenerator("models/llama.gguf", batch_size=8)
        >>> try:
        >>>     responses = batch_gen.generate_batch(["What is Python?"])
        >>> finally:
        >>>     batch_gen.close()
    """

    def __init__(
        self,
        model_path: str,
        batch_size: int = 512,
        n_ctx: int = 2048,
        n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
        n_seq_max: int = 8,
        verbose: bool = False,
        use_pooling: bool = False,
    ):
        """
        Initialize batch generator.

        Args:
            model_path: Path to GGUF model file
            batch_size: Maximum tokens per decode (n_batch)
            n_ctx: Context window size, shared by all sequences
            n_gpu_layers: Number of layers to offload to GPU
            n_seq_max: Maximum number of parallel sequences (default: 8)
            verbose: Print detailed information
            use_pooling: Ignored; kept for compatibility. inferna.core manages its own batch.
        """
        self.model_path = model_path
        self.batch_size = batch_size
        self.n_ctx = n_ctx
        self.n_seq_max = n_seq_max
        self.verbose = verbose
        self.use_pooling = use_pooling

        if not verbose:
            disable_logging()

        if self.verbose:
            print(f"Loading model: {model_path}")

        self.model: Optional[core.Model] = core.Model(model_path, n_gpu_layers=n_gpu_layers)
        threads = resolve_n_threads()
        self.session: Optional[core.Session] = core.Session(
            self.model,
            n_ctx=n_ctx,
            n_batch=batch_size,
            n_seq_max=n_seq_max,
            n_threads=threads,
            n_threads_batch=threads,
        )
        self._closed = False

        if self.verbose:
            print(f"Model loaded with context size {n_ctx}, batch size {batch_size}")

    def close(self) -> None:
        """
        Release resources held by this BatchGenerator.

        This method releases the model and context resources. After calling close(),
        the BatchGenerator cannot be used for further generation.

        It's safe to call close() multiple times.
        """
        if self._closed:
            return

        self._closed = True

        if getattr(self, "session", None) is not None:
            self.session.close()  # type: ignore[union-attr]
        self.session = None
        self.model = None

        if self.verbose:
            print("BatchGenerator resources released")

    def __del__(self) -> None:
        """Destructor to ensure resources are cleaned up."""
        try:
            self.close()
        except Exception:
            # Suppress exceptions during garbage collection
            pass

    def __enter__(self) -> "BatchGenerator":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Context manager exit - ensures cleanup."""
        self.close()

    @property
    def is_closed(self) -> bool:
        """Check if the BatchGenerator has been closed."""
        return self._closed

    def _check_closed(self) -> None:
        """Raise an error if the generator has been closed."""
        if self._closed:
            raise RuntimeError(
                "BatchGenerator has been closed and cannot be used for generation. "
                "Create a new BatchGenerator instance to continue."
            )

    def generate_batch(self, prompts: List[str], config: Optional[GenerationConfig] = None) -> List[Response]:
        """
        Generate responses for a batch of prompts.

        Args:
            prompts: List of input prompts
            config: Generation configuration (uses defaults if None)

        Returns:
            List of Response objects (same order as inputs).
            Each Response can be used as a string due to __str__.

        Example:
            >>> prompts = ["Hello", "Hi", "Hey"]
            >>> responses = batch_gen.generate_batch(prompts)
            >>> for r in responses:
            >>>     print(r)  # Works like a string
            >>>     print(r.stats)  # Access statistics

        Raises:
            RuntimeError: If the BatchGenerator has been closed
            ValueError: If too many prompts for configured n_seq_max
            TypeError: If prompts is not a list
        """
        self._check_closed()

        if prompts is None:
            raise TypeError("prompts cannot be None, expected a list of strings")

        if not isinstance(prompts, list):
            raise TypeError(
                f"prompts must be a list of strings, got {type(prompts).__name__}. "
                f"For a single prompt, use: generate_batch([prompt])"
            )

        if not prompts:
            return []

        # Validate all prompts are strings
        for i, prompt in enumerate(prompts):
            if not isinstance(prompt, str):
                raise TypeError(
                    f"All prompts must be strings, but prompt at index {i} is {type(prompt).__name__}. "
                    f"Value: {repr(prompt)[:50]}{'...' if len(repr(prompt)) > 50 else ''}"
                )

        if len(prompts) > self.n_seq_max:
            raise ValueError(
                f"Too many prompts ({len(prompts)}) for configured n_seq_max ({self.n_seq_max}). "
                f"Either reduce the number of prompts, increase n_seq_max when creating BatchGenerator, "
                f"or process prompts in batches of {self.n_seq_max} or fewer."
            )

        config = config or GenerationConfig()
        assert self.session is not None
        results = self.session.generate_batch(
            prompts,
            _sampler_options(config),
            max_tokens=config.max_tokens,
            stop=[s for s in config.stop_sequences if s],  # "" would match everywhere
            add_special=config.add_bos,
            parse_special=config.parse_special,
        )

        responses = []
        for r in results:
            prompt_time = r.prompt_ms / 1000.0
            generation_time = r.generate_ms / 1000.0
            stats = GenerationStats(
                prompt_tokens=r.n_prompt,
                generated_tokens=len(r.tokens),
                total_time=prompt_time + generation_time,
                tokens_per_second=len(r.tokens) / generation_time if generation_time > 0 else 0.0,
                prompt_time=prompt_time,
                generation_time=generation_time,
            )
            responses.append(Response(text=r.text, stats=stats, finish_reason=r.finish_reason, model=self.model_path))

        if self.verbose:
            print(f"Generated {len(prompts)} responses")
            for i, response in enumerate(responses):
                print(f"  Response {i}: {len(response.text)} characters")

        return responses

    def generate_batch_detailed(
        self, requests: List[BatchRequest], config: Optional[GenerationConfig] = None
    ) -> List[BatchResponse]:
        """
        Generate responses with detailed statistics.

        Args:
            requests: List of BatchRequest objects
            config: Base generation configuration

        Returns:
            List of BatchResponse objects with statistics

        Raises:
            RuntimeError: If the BatchGenerator has been closed
            TypeError: If requests is not a list of BatchRequest objects
            ValueError: If requests list is empty
        """
        self._check_closed()

        if requests is None:
            raise TypeError("requests cannot be None, expected a list of BatchRequest objects")

        if not isinstance(requests, list):
            raise TypeError(f"requests must be a list of BatchRequest objects, got {type(requests).__name__}")

        if not requests:
            raise ValueError("requests list cannot be empty. Provide at least one BatchRequest.")

        # Validate all requests are BatchRequest objects
        for i, req in enumerate(requests):
            if not isinstance(req, BatchRequest):
                raise TypeError(
                    f"All requests must be BatchRequest objects, but request at index {i} is {type(req).__name__}"
                )

        prompts = [req.prompt for req in requests]
        responses = self.generate_batch(prompts, config)

        # Create detailed responses from Response objects
        results = []
        for req, response in zip(requests, responses):
            result = BatchResponse(
                id=req.id,
                prompt=req.prompt,
                response=response.text,
                tokens_generated=response.stats.generated_tokens if response.stats else 0,
                time_taken=response.stats.total_time if response.stats else 0.0,
            )
            results.append(result)

        return results


def batch_generate(
    prompts: List[str],
    model_path: str,
    batch_size: int = 512,
    n_seq_max: int = 8,
    config: Optional[GenerationConfig] = None,
    **kwargs: Any,
) -> List[Response]:
    """
    Convenience function for batch generation.

    Args:
        prompts: List of input prompts
        model_path: Path to GGUF model file
        batch_size: Maximum batch size
        n_seq_max: Maximum number of parallel sequences (default: 8)
        config: Generation configuration
        **kwargs: Additional config parameters

    Returns:
        List of Response objects. Each Response can be used as a string.

    Example:
        >>> prompts = ["Hello", "Hi", "Hey"]
        >>> responses = batch_generate(prompts, "models/llama.gguf")
        >>> for r in responses:
        >>>     print(r)  # Works like a string
        >>>     print(r.stats)  # Access statistics
    """
    # Merge config with kwargs
    if config is None:
        config = GenerationConfig(**kwargs)
    else:
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)

    with BatchGenerator(model_path, batch_size=batch_size, n_seq_max=n_seq_max) as generator:
        return generator.generate_batch(prompts, config)
