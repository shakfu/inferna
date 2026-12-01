# Threading and concurrency in inferna

> **The rule:** use one context per thread. Do not share a context across threads.
>
> A context is any object that owns a llama.cpp, whisper.cpp or stable-diffusion.cpp context: `LLM`, `core.Session`, `core.Embedder`, `core.Transcriber`, `Embedder`, `WhisperContext`, `SDContext`, and the low-level objects listed below. A concurrent call into one raises `RuntimeError`. Model weights (`core.Model`, `LlamaModel`) are safe to share.

This page covers:

- What is safe to share between threads

- Patterns that work, with examples

- Patterns that raise, and how to fix them

- Async use (`AsyncLLM`, `core.AsyncSession`, `asyncio.to_thread`)

- Free-threaded Python

## What is safe to share

| Type | Share across threads? | Notes |
|---|---|---|
| `core.Model` | **Yes** | Immutable after load. Any number of `Session`s and `Embedder`s on any threads may use one `Model`. |
| `core.Session` | **No**, one per thread | Owns one context and its KV cache. A concurrent call raises `RuntimeError`. `cancel()` is safe from any thread. |
| `core.Embedder`, `core.Transcriber` | **No**, one per thread | Same guard as `Session`. `Transcriber.cancel()` is safe from any thread. |
| `LLM` | **No**, one per thread | Holds a `core.Session`. A concurrent call raises `RuntimeError`. `cancel()` is safe from any thread. |
| `Embedder` | **No**, one per thread | Holds a `core.Embedder`. Its busy lock also covers its LRU cache. |
| `WhisperContext`, `SDContext` | **No**, one per thread | Concurrent calls raise `RuntimeError`. `SDContext.cancel()` is safe from any thread. |
| `AsyncLLM` | One per `LLM`; share across coroutines | Wraps an `LLM` and an `asyncio.Lock`. Concurrent `await llm(...)` calls run one after another. |
| `core.AsyncSession` | One per `Session` | A concurrent call raises "in use". It does not queue. |
| `GenerationConfig`, `SamplerOptions` | **Yes** if not mutated | Plain parameter objects. |
| `LlamaModel` | **Yes** | Contexts created from one `LlamaModel` may decode in parallel on separate threads. |

The low-level llama bindings also raise `RuntimeError` on concurrent use:

- `LlamaContext`

- `LlamaSampler`

- `LlamaBatch`, `LlamaBatchExt`

- the `Mtmd*` objects

- sd's `Upscaler`

The guard also covers re-entry from a callback, such as a custom sampler's `apply()` calling back into the same object.

## What raises and how to fix it

When two threads use the same `LLM` at once, the second raises:

```text
RuntimeError: LLM is currently being used by another thread. llama.cpp
contexts are not thread-safe -- create one LLM per thread instead of
sharing a single instance across threads.
```

The fix is one context per thread. Three common causes follow.

### Mistake: module-global LLM shared across handlers

```python
# Wrong: workers race on one LLM
from inferna import LLM

llm = LLM("model.gguf")

@app.route("/generate")
def handler(request):
    return llm(request.text).text
```

Flask, Django sync views and FastAPI sync routes run handlers in a thread pool. Two simultaneous requests make the second raise.

**Fix:** share one `core.Model` and give each worker thread its own `core.Session`. See [Pattern 1](#pattern-1-shared-coremodel-one-coresession-per-thread).

### Mistake: ThreadPoolExecutor with one shared LLM

```python
# Wrong: the second worker raises
from concurrent.futures import ThreadPoolExecutor
from inferna import LLM

llm = LLM("model.gguf")
with ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(llm, prompts))
```

**Fix:** one `Session` per worker, as in Pattern 1.

### Mistake: streaming and non-streaming on the same LLM

```python
# Wrong: the second call raises while the stream is open
llm = LLM("model.gguf")

def consume_stream():
    for chunk in llm("tell a long story", stream=True):
        time.sleep(0.1)
        print(chunk, end="")

threading.Thread(target=consume_stream).start()
result = llm("quick question")  # raises
```

An `LLM` stream holds the `LLM` until it is exhausted, closed, or garbage-collected. Any other call raises meanwhile. The context is mid-decode, so this is the intended behaviour.

**Fix:** use a second `Session` (or `LLM`) for the second caller.

## Patterns that work

### Pattern 1: shared `core.Model`, one `core.Session` per thread

Load the weights once. Each thread creates its own `Session`. `Session.generate` runs without the GIL, so sessions decode in parallel.

```python
import threading
from concurrent.futures import ThreadPoolExecutor
from inferna import core
from inferna.utils.platform import resolve_n_threads

MAX_WORKERS = 4
model = core.Model("model.gguf")
threads = resolve_n_threads(share=MAX_WORKERS)
_local = threading.local()

def get_session() -> core.Session:
    if not hasattr(_local, "session"):
        _local.session = core.Session(model, n_ctx=4096, n_threads=threads, n_threads_batch=threads)
    return _local.session

def worker(prompt: str) -> str:
    return get_session().generate(prompt, max_tokens=128).text

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
    results = list(ex.map(worker, prompts))
```

Memory cost: one copy of the weights, plus one KV cache per thread.

On CPU, sessions share cores and memory bandwidth. Each defaults to all physical cores, so N sessions decoding at once run N times too many threads. Pass `n_threads=resolve_n_threads(share=N)`. On a 16-core machine, two contexts with 16 threads each decoded 28% slower in total than two with 8.

To keep the `LLM` API, create one `LLM` per thread with `threading.local()` instead. Each `LLM` loads its own copy of the weights.

### Pattern 2: `AsyncLLM` for async servers

`AsyncLLM` wraps one `LLM` and an `asyncio.Lock`. Concurrent `await llm(...)` calls run one after another; they do not raise.

```python
from fastapi import FastAPI
from inferna import AsyncLLM

app = FastAPI()
llm = AsyncLLM("model.gguf")

@app.get("/generate")
async def generate(prompt: str):
    response = await llm(prompt)
    return {"text": response.text}

@app.on_event("shutdown")
async def shutdown():
    await llm.close()
```

- One `LLM` serves all request coroutines.

- Throughput equals one `LLM`. For parallel requests, use several `AsyncLLM` instances.

- Generation runs in the default executor, so the event loop stays responsive.

- Cancelling the awaiting task cancels generation.

`core.AsyncSession` wraps a `core.Session` the same way, without the lock. A second concurrent call raises "in use". Use one `AsyncSession` per concurrent request, all on one `core.Model`.

### Pattern 3: `asyncio.to_thread` with sequential hand-off

```python
import asyncio
from inferna import LLM

llm = LLM("model.gguf")

async def handler():
    return await asyncio.to_thread(llm, "hello")
```

The call runs on a worker thread that did not create the `LLM`. This works. The guard detects concurrent use, not thread identity.

**Caveat:** `asyncio.to_thread` does not serialize calls. Two coroutines calling at once race, and the second raises. Wrap the call in an `asyncio.Lock`, or use `AsyncLLM`.

### Pattern 4: process-level parallelism

Each process loads its own model:

```python
from multiprocessing import Pool
from inferna import LLM

_llm = None

def init():
    global _llm
    _llm = LLM("model.gguf")

def worker(prompt):
    return _llm(prompt).text

if __name__ == "__main__":
    with Pool(processes=4, initializer=init) as p:
        results = p.map(worker, prompts)
```

Trade-offs against Pattern 1:

- Each process holds its own weights. `mmap` shares the file pages on CPU.

- Startup is slower.

- A crash in one process does not take down the others.

## Free-threaded Python

inferna ships `cp314t` and `cp315t` wheels for CPU, and `cp314t` wheels for CUDA. The extension declares `Py_MOD_GIL_NOT_USED`, so importing inferna keeps the GIL disabled.

- The one-context-per-thread rule is unchanged.

- Python code in different threads also runs in parallel. Pattern 1 then scales without GIL contention between token callbacks.

- Other GPU backends ship GIL-only wheels. A backend gets free-threaded wheels after `tests/ft` passes on its hardware.

## Backend caveats

Thread safety across *separate* contexts varies by backend, per the llama.cpp maintainers. Maintainers support one context per thread, not one context shared across threads ([llama.cpp#499](https://github.com/ggml-org/llama.cpp/issues/499), [#3960](https://github.com/ggml-org/llama.cpp/issues/3960)). The CUDA fix for separate contexts says it "should" be thread-safe ([#6170](https://github.com/ggml-org/llama.cpp/pull/6170)).

- **CPU, Metal, CUDA**: safe across separate contexts.

- **Vulkan, SYCL, HIP, OpenCL**: "probably not" safe, even across separate contexts. Use process-level isolation (Pattern 4) for parallel inference. The runtime guard catches a shared context. It does not catch separate contexts on a backend that cannot run them in parallel.
