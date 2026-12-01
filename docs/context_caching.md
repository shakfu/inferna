# Context Caching and Resource Management

This page covers how `LLM` and `core.Session` keep a context and its KV cache between calls, and how to release them.

## Overview

`LLM` loads one `core.Model` and creates a `core.Session` on the first generation. A `Session` owns one `llama_context` and its KV cache. `LLM` reuses the `Session` across calls while it is large enough.

## Context lifecycle

### Session sizing

`LLM` sizes the `Session` to `config.n_ctx`. When `n_ctx` is `None`, it uses prompt tokens plus `max_tokens`.

`LLM` creates a new `Session` when:

1. No `Session` exists yet (first generation, or after `close()` / `reset_context()`).

2. The required size exceeds the current `Session`'s `n_ctx`.

A `Session` never shrinks. A smaller request reuses the larger `Session`.

### Prompt (KV prefix) cache

Each `generate()` keeps the KV of the longest token prefix shared with the previous call. Only the remaining tokens are decoded. A multi-turn chat that resends its history therefore decodes only the new turn.

```python
from inferna import LLM, GenerationConfig

llm = LLM("models/llama.gguf")
config = GenerationConfig(max_tokens=100)

r1 = llm("You are a poet.\n\nWrite about rain.", config=config)
# Shares the prefix "You are a poet.\n\n": its KV is reused.
r2 = llm("You are a poet.\n\nWrite about snow.", config=config)
```

Rules:

- The last prompt token is always decoded, so the sampler gets fresh logits.

- Tokens after the shared prefix are removed from the KV cache. Earlier calls cannot leak into a new prompt.

- Recurrent models cannot remove a KV suffix. The cache resets to empty for them.

- A cancel that aborts a decode, a decode error, `Session.set_loras()` and `Session.generate_batch()` clear the cache.

With `core.Session` directly, `GenerateResult.n_cached` reports how many prompt tokens were reused. `Session.cached_tokens` lists the tokens the next call can reuse.

```python
from inferna import core

model = core.Model("models/llama.gguf")
session = core.Session(model, n_ctx=4096)
session.generate("System prompt.\n\nQuestion 1", max_tokens=32)
r = session.generate("System prompt.\n\nQuestion 2", max_tokens=32)
print(r.n_prompt, r.n_cached)
```

## Resource management

### Context manager (recommended)

```python
from inferna import LLM, GenerationConfig

with LLM("models/llama.gguf") as llm:
    response = llm("What is Python?", config=GenerationConfig(max_tokens=50))
    print(response)
# The Session and the embedder are freed here.
```

### Explicit cleanup

```python
llm = LLM("models/llama.gguf")
try:
    print(llm("Hello"))
finally:
    llm.close()
```

`LLM.__del__` also calls `close()`. Garbage collection timing is not deterministic, so call `close()` when timing matters.

## API reference

### `LLM.close()`

Frees the `Session`, the embedder, and the LoRA apply-list.

- Safe to call more than once.

- The model stays loaded.

- The instance stays usable. The next call creates a new `Session`.

- LoRA adapters are no longer applied. Call `load_lora()` again to restore them.

### `LLM.reset_context()`

Frees the `Session`, so the next generation starts with an empty KV cache. LoRA adapters stay applied.

```python
llm.reset_context()
llm("New conversation")  # new Session, empty cache
```

Raises `RuntimeError` while the `LLM` is in use, including while a stream from `llm(..., stream=True)` is open. Close or exhaust the stream first.

Prefix reuse already isolates unrelated prompts. Use `reset_context()` to free KV memory, or to measure uncached prefill time.

### `core.Session.reset()`

Clears the KV cache and the prompt cache. The `Session` stays allocated.

## Low-level: `LlamaContext.kv_cache_clear`

Code that drives `LlamaContext` directly manages its own KV cache. `LLM` does not use this method.

```python
from inferna.llama.llama_cpp import LlamaContext, LlamaModel, LlamaModelParams, LlamaContextParams

model = LlamaModel("model.gguf", LlamaModelParams())
ctx = LlamaContext(model, LlamaContextParams())
# ... decode ...
ctx.kv_cache_clear()  # clear the KV cache, keep the context
```

`clear_data` (default `True`) also clears the data buffers. `False` clears only the metadata.

## Memory tips

1. Use the context manager, or call `close()`, in long-running applications.

2. Set `n_ctx` in `GenerationConfig` to cap the `Session` size.

3. Check GPU memory with `nvidia-smi` or Activity Monitor.

## Example: long-running service

```python
from inferna import LLM, GenerationConfig

def serve_requests(model_path: str):
    with LLM(model_path) as llm:
        config = GenerationConfig(max_tokens=200)
        while True:
            prompt = get_next_request()  # your request handling
            if prompt is None:
                break
            send_response(llm(prompt, config=config).text)
```

## Troubleshooting

### Memory not released

Call `llm.close()`, or use `with LLM(...) as llm:`.

### Context size errors

A prompt longer than the `Session`'s `n_ctx` raises `ValueError`. Set a fixed size:

```python
config = GenerationConfig(max_tokens=100, n_ctx=4096)
```
