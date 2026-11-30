"""Embedder: text embeddings over :class:`inferna.core.Embedder`, with an optional LRU cache."""

from __future__ import annotations

import threading
from collections import OrderedDict
from enum import IntEnum
from dataclasses import dataclass
from typing import Any, Iterator, NamedTuple

from . import core
from .llama.llama_cpp import disable_logging


@dataclass
class EmbeddingResult:
    """Result from embedding generation."""

    embedding: list[float]
    text: str
    token_count: int


class CacheInfo(NamedTuple):
    """Cache statistics for Embedder."""

    hits: int
    misses: int
    maxsize: int
    currsize: int
    memory_bytes: int = 0


# Estimated overhead per cache entry: 8 bytes per float + ~56 bytes tuple overhead
# + ~50 bytes key string overhead.  Only the float payload is significant at typical
# embedding dimensions (384-4096), so we track ``len(value) * 8`` as the entry size.
_BYTES_PER_FLOAT = 8


class _LRUCache:
    """Memory-aware LRU cache for embeddings.

    Evicts entries when *either* the entry count exceeds ``maxsize`` *or* the
    estimated memory footprint exceeds ``max_memory_bytes`` (if set).

    Uses OrderedDict to maintain insertion order and evict oldest entries.
    Thread-safe for single-threaded use (typical for embedding workloads).
    """

    def __init__(self, maxsize: int, max_memory_bytes: int = 0):
        self.maxsize = maxsize
        self.max_memory_bytes = max_memory_bytes
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._memory_bytes = 0

    @staticmethod
    def _entry_bytes(value: tuple[float, ...]) -> int:
        return len(value) * _BYTES_PER_FLOAT

    def get(self, key: str) -> tuple[float, ...] | None:
        """Get item from cache, moving it to end (most recently used)."""
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self._misses += 1
        return None

    def _evict_one(self) -> None:
        """Evict the least-recently-used entry."""
        _, old_val = self._cache.popitem(last=False)
        self._memory_bytes -= self._entry_bytes(old_val)

    def put(self, key: str, value: tuple[float, ...]) -> None:
        """Add item to cache, evicting oldest if at capacity."""
        if key in self._cache:
            self._cache.move_to_end(key)
            return

        entry_size = self._entry_bytes(value)

        # Evict until within count limit
        while len(self._cache) >= self.maxsize:
            self._evict_one()

        # Evict until within memory limit (if configured)
        if self.max_memory_bytes > 0:
            while self._memory_bytes + entry_size > self.max_memory_bytes and self._cache:
                self._evict_one()

        self._cache[key] = value
        self._memory_bytes += entry_size

    def clear(self) -> None:
        """Clear the cache and reset statistics."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
        self._memory_bytes = 0

    def info(self) -> CacheInfo:
        """Return cache statistics."""
        return CacheInfo(
            hits=self._hits,
            misses=self._misses,
            maxsize=self.maxsize,
            currsize=len(self._cache),
            memory_bytes=self._memory_bytes,
        )


class PoolingType(IntEnum):
    """Pooling types for embedding generation."""

    NONE = 0
    MEAN = 1
    CLS = 2
    LAST = 3


class Embedder:
    """Generate embeddings using llama.cpp embedding models.

    The Embedder class wraps a llama.cpp model to generate vector embeddings
    from text. It supports various pooling strategies and optional L2 normalization.

    Example:
        >>> embedder = Embedder("models/bge-small-en-v1.5-q8_0.gguf")
        >>> embedding = embedder.embed("Hello, world!")
        >>> print(len(embedding))  # e.g., 384 for BGE-small
        384

        >>> # Batch embedding
        >>> texts = ["First text", "Second text", "Third text"]
        >>> embeddings = embedder.embed_batch(texts)
        >>> print(len(embeddings))
        3
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 512,
        n_batch: int = 512,
        n_gpu_layers: int = -1,
        pooling: str | PoolingType = "mean",
        normalize: bool = True,
        verbose: bool = False,
        cache_size: int = 0,
        cache_max_memory_bytes: int = 0,
    ):
        """Initialize embedder with an embedding model.

        Args:
            model_path: Path to GGUF embedding model (BGE, Snowflake, etc.)
            n_ctx: Context size (should match model's training)
            n_batch: Batch size for processing
            n_gpu_layers: GPU layers (-1 = all, 0 = CPU only)
            pooling: Pooling strategy: "mean", "cls", "last", "none", or a PoolingType
            normalize: Whether to L2-normalize output vectors
            verbose: Whether to print model loading info
            cache_size: Max number of embeddings to cache (0 = disabled)
            cache_max_memory_bytes: Max memory for cache in bytes (0 = no memory limit,
                count-based eviction only).  For example, 100_000_000 limits the cache
                to ~100 MB regardless of ``cache_size``.
        """
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self._normalize = normalize
        self._verbose = verbose

        if not verbose:
            disable_logging()

        # Parse pooling type
        pooling_map = {
            "none": PoolingType.NONE,
            "mean": PoolingType.MEAN,
            "cls": PoolingType.CLS,
            "last": PoolingType.LAST,
        }
        if isinstance(pooling, PoolingType):
            self._pooling_type = pooling
        elif isinstance(pooling, str) and pooling.lower() in pooling_map:
            self._pooling_type = pooling_map[pooling.lower()]
        else:
            raise ValueError(
                f"Invalid pooling type: {pooling!r}. Must be a PoolingType or one of: {list(pooling_map.keys())}"
            )

        # NONE pools by mean, as before
        pooling_name = {PoolingType.NONE: "mean", PoolingType.MEAN: "mean", PoolingType.CLS: "cls"}.get(
            self._pooling_type, "last"
        )
        self._model = core.Model(model_path, n_gpu_layers=n_gpu_layers)
        self._emb = core.Embedder(self._model, n_ctx=n_ctx, n_batch=n_batch, pooling=pooling_name, normalize=normalize)
        self._n_embd = self._emb.n_embd

        # Initialize embedding cache if requested
        self._cache: _LRUCache | None = None
        if cache_size > 0:
            self._cache = _LRUCache(cache_size, max_memory_bytes=cache_max_memory_bytes)

        # Concurrent-use guard, which also covers the cache. Non-blocking: it
        # catches contention, so sequential hand-off between threads works.
        # See docs/dev/runtime-guard.md.
        self._busy_lock = threading.Lock()
        self._closed = False

    @property
    def dimension(self) -> int:
        """Return embedding dimension (n_embd)."""
        return int(self._n_embd)

    @property
    def pooling(self) -> str:
        """Return current pooling strategy name."""
        pooling_names = {
            PoolingType.NONE: "none",
            PoolingType.MEAN: "mean",
            PoolingType.CLS: "cls",
            PoolingType.LAST: "last",
        }
        return pooling_names[self._pooling_type]

    @property
    def normalize(self) -> bool:
        """Whether L2 normalization is enabled."""
        return self._normalize

    @property
    def cache_enabled(self) -> bool:
        """Whether embedding cache is enabled."""
        return self._cache is not None

    def cache_info(self) -> CacheInfo | None:
        """Return cache statistics, or None if caching is disabled.

        Returns:
            CacheInfo with hits, misses, maxsize, currsize, or None

        Example:
            >>> embedder = Embedder("model.gguf", cache_size=1000)
            >>> embedder.embed("hello")
            >>> embedder.embed("hello")  # Cache hit
            >>> info = embedder.cache_info()
            >>> print(f"Hits: {info.hits}, Misses: {info.misses}")
            Hits: 1, Misses: 1
        """
        if self._cache is None:
            return None
        return self._cache.info()

    def cache_clear(self) -> None:
        """Clear the embedding cache and reset statistics.

        Does nothing if caching is disabled.
        """
        if self._cache is not None:
            self._cache.clear()

    def _try_acquire_busy(self) -> None:
        """Acquire the busy-lock or raise on contention.

        Non-blocking: if another thread is currently inside a guarded
        method, we raise immediately rather than serialize behind it.
        Mirrors the LLM/WhisperContext/SDContext pattern. See
        ``docs/dev/runtime-guard.md`` for the rationale.
        """
        if self._closed:
            raise RuntimeError("Embedder is closed")
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError(
                "Embedder is currently being used by another thread. llama.cpp "
                "contexts are not thread-safe — create one Embedder per thread "
                "instead of sharing a single instance across threads."
            )

    def embed(self, text: str) -> list[float]:
        """Embed a single text string.

        If caching is enabled (cache_size > 0), repeated calls with the same
        text will return cached results without recomputation.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as a list of floats
        """
        self._try_acquire_busy()
        try:
            # Check cache first if enabled. We check inside the busy lock
            # for the same reason LLM does: a cache hit during another
            # thread's in-flight call should still raise rather than
            # silently smuggling a result through. The user's contract
            # is "one in-flight call per Embedder instance" regardless of
            # whether that call hits cache or native code.
            if self._cache is not None:
                cached = self._cache.get(text)
                if cached is not None:
                    return list(cached)

            # Compute embedding
            result = self._embed_single(text)

            # Store in cache if enabled
            if self._cache is not None:
                self._cache.put(text, tuple(result.embedding))

            return result.embedding
        finally:
            self._busy_lock.release()

    def embed_with_info(self, text: str) -> EmbeddingResult:
        """Embed a single text string and return detailed result.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult with embedding, text, and token count
        """
        self._try_acquire_busy()
        try:
            return self._embed_single(text)
        finally:
            self._busy_lock.release()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts, several per decode.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        self._try_acquire_busy()
        try:
            out: list[list[float] | None] = [None] * len(texts)
            todo = []
            for i, text in enumerate(texts):
                hit = self._cache.get(text) if self._cache is not None else None
                if hit is not None:
                    out[i] = list(hit)
                else:
                    todo.append(i)
            if todo:
                for i, view in zip(todo, self._emb.embed([texts[i] for i in todo])):
                    out[i] = vec = view.tolist()
                    if self._cache is not None:
                        self._cache.put(texts[i], tuple(vec))
            return [v for v in out if v is not None]
        finally:
            self._busy_lock.release()

    def embed_documents(
        self,
        documents: list[str],
        show_progress: bool = False,
    ) -> list[list[float]]:
        """Embed documents with optional progress tracking.

        Args:
            documents: List of document texts
            show_progress: Whether to show progress (prints to stdout)

        Returns:
            List of embedding vectors
        """
        embeddings: list[list[float]] = []
        total = len(documents)
        for start in range(0, total, 10):
            embeddings.extend(self.embed_batch(documents[start : start + 10]))
            if show_progress and len(embeddings) % 10 == 0:
                print(f"Embedded {len(embeddings)}/{total} documents")
        return embeddings

    def embed_iter(self, texts: list[str]) -> Iterator[list[float]]:
        """Embed texts and yield embeddings one at a time.

        Useful for processing large collections without storing all
        embeddings in memory at once.

        Args:
            texts: List of texts to embed

        Yields:
            Embedding vectors one at a time
        """
        for text in texts:
            yield self.embed(text)

    def _embed_single(self, text: str) -> EmbeddingResult:
        [(embedding, n_tokens)] = self._emb.embed([text], return_counts=True)
        return EmbeddingResult(embedding=embedding.tolist(), text=text, token_count=n_tokens)

    def close(self) -> None:
        """Release the native context and model. Idempotent.

        Leaving these to their destructors keeps GPU memory alive until a
        nondeterministic collection runs. Blocks until an in-flight embed
        on another thread finishes.
        """
        with self._busy_lock:
            if self._closed:
                return
            self._closed = True
            if self._cache is not None:
                self._cache.clear()
            self._emb.close()
            del self._emb, self._model

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        parts = [
            f"Embedder(model_path={self.model_path!r}",
            f"dimension={self.dimension}",
            f"pooling={self.pooling!r}",
            f"normalize={self.normalize}",
        ]
        if self._cache is not None:
            info = self._cache.info()
            parts.append(f"cache_size={info.maxsize}")
        return ", ".join(parts) + ")"
