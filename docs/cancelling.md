# Cancelling generation

Every long-running native call in inferna can be stopped from another thread. A cancelled call returns normally. The object stays usable.

| Object | How to cancel | Result |
|---|---|---|
| `LLM` | `llm.cancel()` | `Response.finish_reason == "cancelled"` |
| `core.Session` | `session.cancel()` | `GenerateResult.finish_reason == "cancelled"` |
| `core.TokenStream`, `LLM` stream | `close()`, leave a `with` block, or drop it | Generation stops; the worker is joined |
| `AsyncLLM`, `core.AsyncSession` | Cancel the awaiting task | Generation stops; `CancelledError` propagates |
| `core.Transcriber` | `transcriber.cancel()` | `Transcription.cancelled is True` |
| `SDContext` | `ctx.cancel(mode)` | See [Stable Diffusion](#stable-diffusion) |

## How it works

A `core.Session` holds one `std::atomic<bool>` cancel flag. `Session.cancel()` sets it. The flag is read in two places:

- **Between tokens.** The C++ generation loop checks it once per token.

- **Mid-decode.** An abort callback installed on the `llama_context` reads it during `llama_process`. ggml then stops scheduling the graph and `llama_process` returns early. This makes cancellation fast during a long prompt prefill.

The process is not killed. Tokens produced before the cancel are returned. Only the in-progress batch is discarded. A cancel that aborts a decode also clears the prompt cache.

`generate()` clears the flag when it starts, so a stale `cancel()` does not affect the next call.

`LLM.cancel()` sets a Python-side flag and calls `Session.cancel()` on the live session.

## API

- `LLM.cancel()`: request cancellation. Safe from any thread.

- `LLM.cancel_requested`: read-only `bool`. True until the next generation starts.

- `LLM.install_sigint_handler()`: opt-in Ctrl-C handler. Returns a handle with `.restore()` that is also a context manager.

- `core.Session.cancel()`: stop a running `generate()`, `stream()` or `generate_batch()`.

- `core.TokenStream.close()`: cancel, wait for the worker, and free the `Session`. Idempotent.

- `core.Transcriber.cancel()`: stop a running `transcribe()`.

- `SDContext.cancel(mode=CancelMode.ALL)`: stop image or video generation.

## Examples

### 1. Cancel an LLM from another thread

```python
import threading
from inferna import LLM, GenerationConfig

llm = LLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf")
config = GenerationConfig(max_tokens=512, temperature=0.0)

threading.Timer(0.1, llm.cancel).start()
r = llm("Write a long essay about cats.", config=config)
print(r.finish_reason, len(r.text))  # cancelled ...

# The LLM is still usable.
print(llm("Say hi.", config=GenerationConfig(max_tokens=10)))
```

### 2. Ctrl-C handler

```python
from inferna import LLM, GenerationConfig

llm = LLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf")
huge_prompt = "..." * 10_000  # forces a long prefill

with llm.install_sigint_handler():
    for chunk in llm(huge_prompt, config=GenerationConfig(max_tokens=200), stream=True):
        print(chunk, end="", flush=True)

# The previous SIGINT handler is restored.
print(llm("ok?", config=GenerationConfig(max_tokens=5)))
```

`install_sigint_handler()` is opt-in. inferna installs no signal handler otherwise. It saves the previous handler and restores it on `.restore()` or `__exit__`. Call it from the main thread; `signal.signal` requires this.

### 3. Close a stream early

Closing a stream cancels generation and waits for the worker thread. The `LLM` or `Session` is free again when `close()` returns.

```python
from inferna import core

model = core.Model("models/Llama-3.2-1B-Instruct-Q8_0.gguf")
session = core.Session(model, n_ctx=4096)

with session.stream("Count to 1000:", max_tokens=2048) as ts:
    for i, piece in enumerate(ts):
        print(piece, end="")
        if i == 20:
            break  # leaving the block closes the stream

print(ts.result.finish_reason)  # cancelled
```

Breaking out of an `LLM(..., stream=True)` loop and dropping the iterator has the same effect. Call `.close()` on it to release the `LLM` without waiting for garbage collection.

### 4. Cancel on client disconnect (FastAPI / SSE)

`AsyncLLM.stream` cancels generation when the loop exits early, on a `timeout`, or when the task is cancelled.

```python
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from inferna import AsyncLLM, GenerationConfig

app = FastAPI()
llm = AsyncLLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf")

@app.get("/stream")
async def stream(request: Request, prompt: str):
    async def gen():
        async with llm.stream(prompt, GenerationConfig(max_tokens=2048)) as chunks:
            async for chunk in chunks:
                if await request.is_disconnected():
                    break  # aclose() cancels generation
                yield f"data: {chunk}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
```

Cancelling a task that awaits `await llm(prompt)` also cancels its generation.

### 5. Cancel a transcription

```python
import threading
from inferna import core

t = core.Transcriber("models/ggml-base.en.bin")
threading.Timer(2.0, t.cancel).start()
r = t.transcribe(samples, language="en")  # 16 kHz mono float32
print(r.cancelled, len(r.segments))
```

## Stable Diffusion

`SDContext.cancel(mode)` stops a generation running on another thread. `mode` is a `CancelMode` from `inferna.sd`:

| Mode | Effect |
|---|---|
| `CancelMode.ALL` (default) | Stop the current generation as soon as possible |
| `CancelMode.NEW_LATENTS` | Finish the current sample, skip the remaining batch latents, return what is done |
| `CancelMode.RESET` | Clear a pending cancel request |

```python
import threading
from inferna.sd import SDContext, SDContextParams, CancelMode

params = SDContextParams()
params.model_path = "models/sd_xl_turbo_1.0.q8_0.gguf"
with SDContext(params) as ctx:
    threading.Timer(5.0, ctx.cancel, args=(CancelMode.NEW_LATENTS,)).start()
    images = ctx.generate(prompt="a lighthouse", batch_count=4, sample_steps=4, cfg_scale=1.0)
```

## Low-level: `LlamaContext.cancel`

Code that uses `LlamaContext` directly, without `LLM` or `core`, has its own atomic flag. `LlamaContext.cancel` reads and writes it from any thread. `install_cancel_callback()` makes `decode` honour it.

```python
ctx.install_cancel_callback()  # once per context
ctx.cancel = True              # from another thread: abort the running decode
ctx.cancel = False             # clear before the next decode
```

`LlamaContext.set_abort_callback()` with a Python callable replaces this callback. To combine both, read `ctx.cancel` inside your callback.
