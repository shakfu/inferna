# Embedder

`inferna.embedder.Embedder` generates vector embeddings from text with a GGUF embedding model. It runs on `core.Embedder`, which puts several texts in one decode and pools in C++. It adds an optional LRU cache and returns `list[float]`.

For direct access to `core.Embedder`, see [Low-level: `core.Embedder`](#low-level-coreembedder). `LLM.embed()` embeds with a generation model's weights.

## Basic Usage

```python
from inferna.embedder import Embedder

# Initialize with an embedding model
embedder = Embedder("models/bge-small-en-v1.5-q8_0.gguf")

# Embed a single text
embedding = embedder.embed("What is machine learning?")
print(f"Dimension: {len(embedding)}")  # e.g., 384

# Embed multiple texts efficiently
texts = [
    "Python is a programming language.",
    "Machine learning uses neural networks.",
    "Data science involves statistics."
]
embeddings = embedder.embed_batch(texts)
print(f"Generated {len(embeddings)} embeddings")

# Clean up
embedder.close()
```

## Constructor Options

```python
embedder = Embedder(
    model_path="models/bge-small.gguf",
    n_ctx=512,           # Context size (match model training)
    n_batch=512,         # Batch size for processing
    n_gpu_layers=-1,     # GPU layers (-1 = all)
    pooling="mean",      # Pooling strategy
    normalize=True,      # L2 normalize embeddings
    verbose=False,       # Keep llama.cpp logging
    cache_size=0,        # Max cached embeddings (0 = no cache)
    cache_max_memory_bytes=0,  # Cache memory cap (0 = count limit only)
)
```

### Pooling Strategies

| Strategy | Description |
|----------|-------------|
| `mean` | Average all token embeddings (default) |
| `cls` | Use first token embedding (CLS token) |
| `last` | Use last token embedding |
| `none` | Same as `mean`; kept for compatibility |

```python
from inferna.embedder import Embedder, PoolingType

# Using enum
embedder = Embedder(
    "model.gguf",
    pooling=PoolingType.CLS
)

# Or string
embedder = Embedder(
    "model.gguf",
    pooling="cls"
)
```

## Methods

### embed()

Embed a single text string:

```python
embedding = embedder.embed("Your text here")
# Returns: list[float] of dimension n_embd
```

### embed_batch()

Embed multiple texts, several per decode:

```python
embeddings = embedder.embed_batch([
    "First document",
    "Second document",
    "Third document"
])
# Returns: list[list[float]]
```

A text's vector varies slightly with the texts that share its decode. ggml's larger matrix multiplies round differently. The measured difference is about 1e-4 in `1 - cos`.

### embed_documents()

Embed documents in groups of 10, with optional progress output:

```python
embeddings = embedder.embed_documents(
    ["doc1", "doc2", "doc3"],
    show_progress=True  # prints "Embedded N/total documents"
)
```

### embed_with_info()

Get embedding with additional metadata:

```python
result = embedder.embed_with_info("Your text here")
print(f"Embedding: {result.embedding[:5]}...")
print(f"Token count: {result.token_count}")
```

### embed_iter()

Generator that yields one embedding at a time. It calls `embed()` per text, so it does not batch:

```python
for embedding in embedder.embed_iter(large_text_list):
    process(embedding)
```

## Properties

```python
# Get embedding dimension
print(f"Dimension: {embedder.dimension}")  # e.g., 384

# Check if normalized
print(f"Normalized: {embedder.normalize}")

# Pooling name: "mean", "cls", "last" or "none"
print(f"Pooling: {embedder.pooling}")
```

## Cache

`cache_size > 0` enables an LRU cache keyed by text. `embed()` and `embed_batch()` read and fill it.

```python
embedder = Embedder("model.gguf", cache_size=1000, cache_max_memory_bytes=100_000_000)
embedder.embed("hello")
embedder.embed("hello")  # cache hit
info = embedder.cache_info()  # CacheInfo(hits, misses, maxsize, currsize, memory_bytes)
print(info.hits, info.misses)  # 1 1
embedder.cache_clear()
```

- `cache_enabled` is `True` when the cache exists.

- `cache_info()` returns `None` when the cache is off.

- `cache_max_memory_bytes` caps the estimated payload at 8 bytes per float.

## Threads

One `Embedder` serves one caller at a time. A concurrent call from another thread raises `RuntimeError`. Create one `Embedder` per thread. See [threading.md](threading.md).

## Context Manager

Use context manager for automatic cleanup:

```python
from inferna.embedder import Embedder

with Embedder("models/bge-small.gguf") as embedder:
    embeddings = embedder.embed_batch(texts)
# Resources automatically released
```

## Normalization

By default, embeddings are L2-normalized (unit vectors). This is important for cosine similarity:

```python
import math

embedder = Embedder("model.gguf", normalize=True)
embedding = embedder.embed("test")

# Verify normalization
norm = math.sqrt(sum(x*x for x in embedding))
print(f"Norm: {norm}")  # Should be ~1.0
```

To disable normalization:

```python
embedder = Embedder("model.gguf", normalize=False)
```

## Example: Semantic Search

```python
from inferna.embedder import Embedder

documents = [
    "Python is a versatile programming language.",
    "JavaScript runs in web browsers.",
    "Rust provides memory safety without garbage collection.",
    "Go was designed for concurrent programming.",
]

with Embedder("models/bge-small.gguf") as embedder:
    doc_vecs = embedder.embed_batch(documents)
    query_vec = embedder.embed("Which language is good for web development?")

# Embeddings are L2-normalized, so the dot product is cosine similarity.
scores = [sum(q * d for q, d in zip(query_vec, vec)) for vec in doc_vecs]
for score, text in sorted(zip(scores, documents), reverse=True)[:2]:
    print(f"[{score:.3f}] {text}")
```

## Performance Tips

1. **Batch Processing**: Use `embed_batch()` instead of multiple `embed()` calls. It decodes several texts at once

2. **GPU Acceleration**: Set `n_gpu_layers=-1` to use all GPU layers

3. **Context Size**: Match `n_ctx` to your model's training context

4. **Large datasets**: Call `embed_batch()` on slices to bound memory. `embed_iter()` bounds memory but embeds one text per decode

## Low-level: `core.Embedder`

`core.Embedder` takes a loaded `core.Model`, so several embedders and sessions can share one copy of the weights. `embed()` takes a list of texts and runs without the GIL.

```python
from inferna import core

model = core.Model("models/bge-small-en-v1.5-q8_0.gguf")
emb = core.Embedder(model, n_ctx=512, n_batch=512, pooling="mean", normalize=True)

views = emb.embed(["first text", "second text"])  # one float32 memoryview per text
vec = views[0].tolist()                             # or numpy.asarray(views[0])

pairs = emb.embed(["first text"], return_counts=True)  # [(memoryview, n_tokens)]
print(emb.n_embd, emb.max_tokens)
emb.close()
```

`pooling` is `"mean"`, `"cls"` or `"last"`.

A text longer than `min(n_ctx, n_batch)` tokens is truncated. `max_tokens` reports that limit. `Embedder` has the same limit.
