# Inferna API Reference

**Version**: 1.0.0a0 **Date**: 2026-12-08

Complete API reference for inferna, a high-performance Python library for LLM inference built on llama.cpp.

**Stability.** Semantic versioning covers the names in `inferna.__all__`, `inferna.core` and `inferna.embedder`. `inferna.llama`, `inferna.whisper` and `inferna.sd` follow the pinned llama.cpp, whisper.cpp and stable-diffusion.cpp revisions, and may change in any release that bumps a pin. See [API stability](../README.md#api-stability).

## Table of Contents

1. [High-Level Generation API](#high-level-generation-api)

2. [Async API](#async-api)

3. [Embeddings and Batching](#embeddings-and-batching)

4. [Model and Session API (`inferna.core`)](#model-and-session-api-infernacore)

5. [Memory Utilities](#memory-utilities)

6. [Core llama.cpp API](#core-llamacpp-api)

7. [Advanced Features](#advanced-features)

8. [llama-server and Decision Models](#llama-server-and-decision-models)

9. [Multimodal Support](#multimodal-support)

10. [Whisper Integration](#whisper-integration)

11. [Stable Diffusion Integration](#stable-diffusion-integration)

12. [Package Layout and Threading](#package-layout-and-threading)

13. [Error Handling](#error-handling)

---

## High-Level Generation API

The high-level API provides simple, Pythonic functions and classes for text generation.

### `complete()`

One-shot text generation function.

```python
def complete(
    prompt: str,
    model_path: str,
    config: Optional[GenerationConfig] = None,
    stream: bool = False,
    verbose: bool = False,
    **kwargs
) -> Response | Iterator[str]
```

**Parameters:**

- `prompt` (str): Input text prompt

- `model_path` (str): Path to GGUF model file

- `config` (GenerationConfig, optional): Generation configuration object

- `stream` (bool): If True, return iterator of text chunks

- `verbose` (bool): Keep llama.cpp logging

- `**kwargs`: Override config parameters (temperature, max_tokens, etc.)

**Returns:**

- `Response`: Response object with text and stats (if stream=False)

- `Iterator[str]`: Iterator of text chunks (if stream=True)

**Example:**

```python
from inferna import complete

response = complete(
    "What is Python?",
    model_path="models/llama.gguf",
    temperature=0.7,
    max_tokens=200
)

# Streaming
for chunk in complete("Tell me a story", model_path="models/llama.gguf", stream=True):
    print(chunk, end="", flush=True)
```

---

### `chat()`

Chat-style generation with message history. Automatically applies the model's built-in chat template.

```python
def chat(
    messages: List[Dict[str, str]],
    model_path: str,
    config: Optional[GenerationConfig] = None,
    stream: bool = False,
    verbose: bool = False,
    template: Optional[str] = None,
    enable_thinking: bool = True,
    **kwargs
) -> Response | Iterator[str]
```

**Parameters:**

- `messages` (List[Dict]): List of message dicts with 'role' and 'content' keys

- `model_path` (str): Path to GGUF model file

- `config` (GenerationConfig, optional): Generation configuration

- `stream` (bool): Enable streaming output

- `verbose` (bool): Keep llama.cpp logging

- `template` (str, optional): Chat template name or Jinja source. If None, uses model's default.

- `enable_thinking` (bool): False turns reasoning off in templates that read the variable (Qwen3, ...). Default True, as in `llama-server`.

- `**kwargs`: Override config parameters

**Returns:**

- `Response`: Response object with text and stats (if stream=False)

- `Iterator[str]`: Iterator of text chunks (if stream=True)

**Example:**

```python
from inferna import chat

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is machine learning?"}
]

response = chat(messages, model_path="models/llama.gguf")

# With explicit template
response = chat(messages, model_path="models/llama.gguf", template="chatml")
```

---

### `apply_chat_template()`

Apply a chat template to format messages into a prompt string.

```python
def apply_chat_template(
    messages: List[Dict[str, str]],
    model_path: str,
    template: Optional[str] = None,
    add_generation_prompt: bool = True,
    verbose: bool = False,
    enable_thinking: bool = True,
) -> str
```

The template renders with llama.cpp's `common` library, the renderer `llama-server` uses. The model loads with `vocab_only`, so no weights are read.

**Parameters:**

- `messages` (List[Dict]): List of message dicts with 'role' and 'content' keys

- `model_path` (str): Path to GGUF model file

- `template` (str, optional): Template name or string. If None, uses model's default.

- `add_generation_prompt` (bool): Add assistant prompt prefix (default: True)

- `verbose` (bool): Enable detailed logging

- `enable_thinking` (bool): False turns reasoning off in templates that read the variable (default: True)

**Returns:**

- `str`: Formatted prompt string. The template's leading BOS is dropped, because tokenizing adds one.

**Supported Templates:**

- llama2, llama3, llama4

- chatml (Qwen, Yi, etc.)

- mistral-v1, mistral-v3, mistral-v7

- phi3, phi4

- deepseek, deepseek2, deepseek3

- gemma, falcon3, command-r, vicuna, zephyr, and more

**Example:**

```python
from inferna.api import apply_chat_template

messages = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"}
]

prompt = apply_chat_template(messages, "models/llama.gguf")
print(prompt)
# <|start_header_id|>system<|end_header_id|>
# You are helpful.<|eot_id|><|start_header_id|>user<|end_header_id|>
# Hello!<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

---

### `get_chat_template()`

Get the chat template string from a model.

```python
def get_chat_template(
    model_path: str,
    template_name: Optional[str] = None
) -> str
```

**Parameters:**

- `model_path` (str): Path to GGUF model file

- `template_name` (str, optional): Specific template name to retrieve

**Returns:**

- `str`: Template string (Jinja-style), or empty string if not found

**Example:**

```python
from inferna.api import get_chat_template

template = get_chat_template("models/llama.gguf")
print(template)  # Shows the Jinja-style template
```

---

### `Response` Class

Structured response object returned by generation functions.

```python
@dataclass
class Response:
    text: str                           # Generated text content
    stats: Optional[GenerationStats]    # Generation statistics
    finish_reason: str = "stop"         # Why generation stopped
    model: str = ""                     # Model path used
    parsed: Optional[Any] = None        # Set when called with response_format=
    logprobs: Optional[list] = None     # Set when called with logprobs=True
```

**Attributes:**

- `text` (str): The generated text content

- `stats` (GenerationStats, optional): Statistics including timing and token counts

- `finish_reason` (str): `"stop"`, `"length"` or `"cancelled"`

- `model` (str): Path to the model used

- `parsed`: Validator output when the call passed `response_format=`; None if the text does not parse

- `logprobs` (List[TokenLogprob], optional): One entry per generated token when the call passed `logprobs=True`

**String Compatibility:**

`Response` implements the string protocol for backward compatibility:

- `str(response)` returns `response.text`

- `response == "string"` compares with text

- `len(response)` returns text length

- `for char in response:` iterates over text characters

- `"substring" in response` checks text containment

- `response + " more"` concatenates text

**Methods:**

#### `to_dict()`

Convert response to dictionary.

```python
def to_dict(self) -> Dict[str, Any]
```

#### `to_json()`

Convert response to JSON string.

```python
def to_json(self, indent: Optional[int] = None) -> str
```

**Example:**

```python
from inferna import complete

response = complete("What is Python?", model_path="model.gguf")

# Use as string (backward compatible)
print(response)  # Prints text
if "programming" in response:
    print("Mentioned programming!")

# Access structured data
print(f"Finish reason: {response.finish_reason}")
if response.stats:
    print(f"Tokens/sec: {response.stats.tokens_per_second:.1f}")

# Serialize
data = response.to_dict()
json_str = response.to_json(indent=2)
```

---

### `LLM` Class

Reusable generator. It holds one `core.Model` and creates a `core.Session` on demand. The session is sized to `config.n_ctx`, or to prompt plus `max_tokens` when that is None. A follow-up prompt that shares a prefix with the previous one reuses its KV cache.

```python
class LLM:
    def __init__(
        self,
        model_path: str,
        config: Optional[GenerationConfig] = None,
        verbose: bool = False,
        **kwargs
    )
```

**Parameters:**

- `model_path` (str): Path to GGUF model file

- `config` (GenerationConfig, optional): Default generation configuration

- `verbose` (bool): Print detailed information and keep llama.cpp logging

- `**kwargs`: Field overrides on a copy of `config`, e.g. `LLM(path, temperature=0.9)`. Unknown names raise `TypeError`.

**Attributes:**

- `model` (`core.Model`): The loaded model. There is no `LLM.vocab`; use `llm.model.tokenize` and `llm.model.detokenize`.

- `config` (GenerationConfig), `model_path` (str)

**Threading:** one caller at a time. A concurrent call from another thread raises `RuntimeError`. Use one `LLM` per thread, or share one `core.Model` between per-thread `core.Session` objects.

**Methods:**

#### `__call__()`

Generate text from a prompt.

```python
def __call__(
    self,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    stream: bool = False,
    on_token: Optional[Callable[[str], None]] = None,
    response_format: Optional[Any] = None,
    logprobs: bool = False,
    top_logprobs: int = 0,
) -> Response | Iterator[str]
```

**Parameters:**

- `prompt` (str): Input text

- `config` (GenerationConfig, optional): Override instance config

- `stream` (bool): Enable streaming

- `on_token` (Callable, optional): Callback for each chunk

- `response_format`: `{"type": "json_object"}`, `{"type": "json_schema", "schema": <dict | BaseModel>}` or a pydantic `BaseModel` subclass. Generation is grammar-constrained; the parsed value goes to `Response.parsed`.

- `logprobs` (bool): Attach one `TokenLogprob` per generated token. The value is the log-softmax of the raw logits, before any sampler transform.

- `top_logprobs` (int): When > 0, also attach the top-K alternatives. Implies `logprobs=True`.

**Returns:**

- `Response`: Response object with text and stats (if stream=False)

- `Iterator[str]`: Iterator of text chunks (if stream=True). Dropping it early stops generation.

**Raises:** `NotImplementedError` for `stream=True` with `logprobs` or `top_logprobs`; `ValueError` for `top_logprobs < 0`.

A per-call `config` may not change `n_gpu_layers`, `main_gpu`, `split_mode` or `tensor_split`; those apply when the model loads, so a different value raises `ValueError`.

#### `chat()`

Generate a response from chat messages using the model's chat template.

```python
def chat(
    self,
    messages: List[Dict[str, str]],
    config: Optional[GenerationConfig] = None,
    stream: bool = False,
    template: Optional[str] = None,
    enable_thinking: bool = True,
) -> Response | Iterator[str]
```

**Parameters:**

- `messages` (List[Dict]): List of message dicts with 'role' and 'content' keys

- `config` (GenerationConfig, optional): Override instance config

- `stream` (bool): Enable streaming

- `template` (str, optional): Chat template name ("llama3", "chatml", ...) or Jinja source

- `enable_thinking` (bool): False turns reasoning off in templates that read the variable (default: True)

#### `get_chat_template()`

Get the chat template string from the loaded model.

```python
def get_chat_template(
    self,
    template_name: Optional[str] = None
) -> str
```

#### Other methods

| Method | Description |
|--------|-------------|
| `embed(text, pooling="mean", normalize=True)` | Embed a string or a list of strings with a `core.Embedder`. Returns `list[float]` per text. `pooling` is `"mean"`, `"cls"` or `"last"` |
| `load_lora(path, scale=1.0)` | Load and apply a LoRA adapter; returns a `core.LoraAdapter`. Raises `FileNotFoundError` or `ValueError` |
| `unload_lora(adapter)` | Remove an adapter; `ValueError` if it is not applied |
| `clear_loras()`, `list_loras()` | Remove all adapters; copy of the `(adapter, scale)` list |
| `cancel()` | Stop a generation from any thread. It returns with `finish_reason="cancelled"` |
| `cancel_requested` | Property: `cancel()` was called and not yet cleared |
| `install_sigint_handler()` | Main thread only. SIGINT calls `cancel()`; the returned handle restores the old handler on `__exit__` or `restore()` |
| `reset_context()` | Drop the session; the next generation starts with an empty KV cache |
| `close()` | Free the session, embedder and LoRA list. The model stays loaded; the next call creates a new session |

`LLM` is a context manager; `__exit__` calls `close()`. The LoRA list survives `reset_context()`.

**Example:**

```python
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")

# Simple generation
response = gen("What is Python?")

# With custom config
config = GenerationConfig(temperature=0.9, max_tokens=100)
response = gen("Tell me a joke", config=config)

# With statistics
r = gen("Question?")
print(f"Generated {r.stats.generated_tokens} tokens in {r.stats.total_time:.2f}s")
print(f"Speed: {r.stats.tokens_per_second:.2f} tokens/sec")

# Chat with template
messages = [{"role": "user", "content": "Hello!"}]
response = gen.chat(messages)

# Get template
template = gen.get_chat_template()
```

---

### `GenerationConfig` Dataclass

Configuration for text generation.

```python
@dataclass
class GenerationConfig:
    max_tokens: int = 512
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    penalty_last_n: int = 64
    mirostat: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    typical_p: float = 1.0
    typical_min_keep: int = 1
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    dynatemp_range: float = 0.0
    dynatemp_exponent: float = 1.0
    logit_bias: Optional[Dict[int, float]] = None
    n_gpu_layers: int = -1
    main_gpu: int = 0
    split_mode: int = 1
    tensor_split: Optional[List[float]] = None
    n_ctx: Optional[int] = None
    n_batch: int = 2048
    n_threads: int = -1
    n_threads_batch: int = -1
    seed: int = 0xFFFFFFFF
    stop_sequences: List[str] = field(default_factory=list)
    add_bos: bool = True
    parse_special: bool = True
```

**Attributes:**

- `max_tokens`: Maximum tokens to generate (default: 512)

- `temperature`: Sampling temperature, 0.0 = greedy (default: 0.8)

- `top_k`: Top-k sampling parameter (default: 40)

- `top_p`: Top-p (nucleus) sampling (default: 0.95)

- `min_p`: Minimum probability threshold (default: 0.05)

- `repeat_penalty`: Penalty for repeating tokens (default: 1.0, disabled)

- `frequency_penalty`: OpenAI-style frequency penalty applied to the most recent `penalty_last_n` tokens (default: 0.0, disabled)

- `presence_penalty`: OpenAI-style presence penalty applied to the most recent `penalty_last_n` tokens (default: 0.0, disabled)

- `penalty_last_n`: Number of recent tokens considered by the penalty samplers. `0` = disabled, `-1` = full context window (default: 64)

- `mirostat`: Mirostat sampling mode. `0` = off, `1` = v1, `2` = v2. When non-zero, the top-k/top-p/min-p/dist tail of the chain is replaced with `temp` -> `mirostat[_v2]` (default: 0)

- `mirostat_tau`: Mirostat target entropy (default: 5.0)

- `mirostat_eta`: Mirostat learning rate (default: 0.1)

- `typical_p`: Locally-typical sampling threshold. `1.0` = disabled (default: 1.0)

- `typical_min_keep`: Minimum tokens kept after typical truncation (default: 1)

- `xtc_probability`: Probability of applying XTC ("Exclude Top Choices") truncation. `0.0` = disabled (default: 0.0)

- `xtc_threshold`: Probability cutoff above which top tokens become candidates for XTC removal (default: 0.1)

- `dynatemp_range`: Dynamic temperature range. `0.0` = use plain `temperature`; `> 0` swaps `add_temp` for `add_temp_ext` (default: 0.0)

- `dynatemp_exponent`: Dynamic temperature exponent (default: 1.0)

- `logit_bias`: Optional `{token_id: bias}` map applied to the raw logits before any sampler stage. `None` = no bias. Matches the OpenAI `logit_bias` shape (default: None)

- `n_gpu_layers`: GPU layers to offload (default: -1 = all)

- `main_gpu`: GPU index used with `split_mode=0` (default: 0)

- `split_mode`: Multi-GPU split: 0 = single GPU, 1 = by layer, 2 = by row (default: 1)

- `tensor_split`: Share of the model per GPU, e.g. `[0.3, 0.7]` (default: None = auto)

- `n_ctx`: Context window size, None = auto (default: None)

- `n_batch`: Batch size for processing (default: 2048)

- `n_threads`: CPU threads for generation; -1 = physical cores (default: -1). Logical cores (SMT) slow generation, which is memory-bound.

- `n_threads_batch`: CPU threads for prompt processing; -1 = physical cores (default: -1). Prompt processing is compute-bound, so logical cores can help when nothing else is decoding.

- `seed`: Random seed (default: `0xFFFFFFFF` sentinel = let llama.cpp pick a random seed). `-1` is accepted and normalized to the sentinel.

- `stop_sequences`: Strings that stop generation (default: [])

- `add_bos`: Add beginning-of-sequence token (default: True)

- `parse_special`: Parse special tokens in prompt (default: True)

---

### `GenerationStats` Dataclass

Statistics from a generation run.

```python
@dataclass
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    total_time: float
    tokens_per_second: float
    prompt_time: float = 0.0
    generation_time: float = 0.0
```

`generated_tokens` counts sampled tokens.

---

## Async API

The async API provides non-blocking generation for use in async applications (FastAPI, aiohttp, etc.).

### `AsyncLLM` Class

asyncio front end for `LLM`. Generation runs in the default executor. An `asyncio.Lock` serializes calls on one instance; use several instances for parallel requests.

```python
class AsyncLLM:
    def __init__(
        self,
        model_path: str,
        config: Optional[GenerationConfig] = None,
        verbose: bool = False,
        **kwargs
    )
```

**Parameters:** as for `LLM`. `**kwargs` override `config` fields.

**Properties:** `config` (GenerationConfig), `model_path` (str).

**Methods:**

#### `__call__()`

Generate text asynchronously. `kwargs` override fields of `config`. Cancelling the awaiting task cancels generation.

```python
async def __call__(
    self,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    **kwargs
) -> Response
```

#### `stream()`

Stream generated text chunks. `stream` is a plain `def`; it returns an async iterator that also supports `async with` and `aclose()`.

```python
def stream(
    self,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    timeout: Optional[float] = None,
    **kwargs
) -> AsyncIterator[str]
```

`timeout` is seconds per chunk; on expiry it raises `asyncio.TimeoutError`. Leaving the loop, cancelling the task or a timeout stops generation and frees the instance.

#### `chat()`

```python
async def chat(
    self,
    messages: List[Dict[str, str]],
    config: Optional[GenerationConfig] = None,
    template: Optional[str] = None,
    enable_thinking: bool = True,
) -> Response
```

See `LLM.chat()`. There is no streaming variant.

#### Other methods

| Method | Description |
|--------|-------------|
| `get_chat_template(template_name=None)` | Synchronous; as `LLM.get_chat_template()` |
| `await reset_context()` | Drop the session and its KV cache |
| `await close()` | Release the session and embedder; `async with` calls it |

**Example:**

```python
import asyncio
from inferna import AsyncLLM

async def main():
    # Context manager ensures cleanup
    async with AsyncLLM("model.gguf", temperature=0.7) as llm:
        # Simple generation
        response = await llm("What is Python?")
        print(response)

        # Streaming
        async for chunk in llm.stream("Tell me a story"):
            print(chunk, end="", flush=True)

        # With stats
        r = await llm("Question?")
        print(f"Generated {r.stats.generated_tokens} tokens")

asyncio.run(main())
```

---

### `complete_async()`

Async convenience function for one-off text completion.

```python
async def complete_async(
    prompt: str,
    model_path: str,
    config: Optional[GenerationConfig] = None,
    verbose: bool = False,
    **kwargs
) -> Response
```

**Example:**

```python
response = await complete_async(
    "What is Python?",
    model_path="model.gguf",
    temperature=0.7
)
```

---

### `chat_async()`

Async convenience function for chat-style generation.

```python
async def chat_async(
    messages: List[Dict[str, str]],
    model_path: str,
    config: Optional[GenerationConfig] = None,
    verbose: bool = False,
    enable_thinking: bool = True,
    **kwargs
) -> Response
```

It takes no `template` argument; it uses the model's default template.

**Example:**

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Python?"}
]

response = await chat_async(messages, model_path="model.gguf")
```

---

### `stream_complete_async()`

Async streaming completion for one-off use. It is not exported from `inferna`: `from inferna.api import stream_complete_async`.

```python
async def stream_complete_async(
    prompt: str,
    model_path: str,
    config: Optional[GenerationConfig] = None,
    verbose: bool = False,
    **kwargs
) -> AsyncIterator[str]
```

**Example:**

```python
async for chunk in stream_complete_async("Tell me a story", "model.gguf"):
    print(chunk, end="", flush=True)
```

---

## Embeddings and Batching

### `inferna.embedder.Embedder`

`inferna.embedder` holds `Embedder`, `EmbeddingResult`, `CacheInfo` and `PoolingType`. `Embedder` runs on `core.Embedder`, which puts several texts in one decode and pools in C++.

```python
from inferna.embedder import Embedder

class Embedder:
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 512,
        n_batch: int = 512,
        n_gpu_layers: int = -1,
        pooling: str | PoolingType = "mean",   # "mean", "cls", "last", "none"
        normalize: bool = True,                 # L2
        verbose: bool = False,
        cache_size: int = 0,                    # 0 = no cache
        cache_max_memory_bytes: int = 0,        # 0 = count-based eviction only
    )
```

| Member | Description |
|--------|-------------|
| `embed(text)` | One `list[float]`; uses the cache when enabled |
| `embed_with_info(text)` | `EmbeddingResult(embedding, text, token_count)` |
| `embed_batch(texts)` | One vector per text, several texts per decode |
| `embed_documents(documents, show_progress=False)` | `embed_batch` in groups of 10 |
| `embed_iter(texts)` | Yield one vector at a time |
| `cache_info()`, `cache_clear()` | `CacheInfo(hits, misses, maxsize, currsize, memory_bytes)`, or None without a cache |
| `dimension`, `pooling`, `normalize`, `cache_enabled` | Properties |
| `close()`, context manager | Free the model and context |

`PoolingType` is an `IntEnum`: `NONE`, `MEAN`, `CLS`, `LAST`. `NONE` pools by mean. A text's vector varies slightly with the texts that share its decode (1 - cos about 1e-4), because ggml rounds larger matmuls differently.

### `batch_generate()` and `BatchGenerator`

Decode several prompts together on one `core.Session` with `generate_batch`.

```python
def batch_generate(
    prompts: List[str],
    model_path: str,
    n_seq_max: int = 8,
    config: Optional[GenerationConfig] = None,
    **kwargs                                   # GenerationConfig overrides
) -> List[Response]

class BatchGenerator:
    def __init__(
        self,
        model_path: str,
        n_batch: int = 512,                    # tokens per decode
        n_ctx: int = 2048,                     # shared by all sequences
        n_gpu_layers: int = -1,
        n_seq_max: int = 8,
        verbose: bool = False,
    )

    def generate_batch(self, prompts: List[str], config: Optional[GenerationConfig] = None) -> List[Response]
    def generate_batch_detailed(self, requests: List[BatchRequest], config=None) -> List[BatchResponse]
```

- Each sequence gets its own sampler, so penalty, grammar and mirostat state stay per prompt.

- `stop_sequences` apply per sequence.

- `finish_reason` is `stop`, `length` or `cancelled` per sequence.

- More prompts than `n_seq_max` raise `ValueError`. So does `n_seq_max` above `n_batch`.

- `batch_generate` sizes its generator from `config`: `n_ctx` (default 2048), `n_batch` and `n_gpu_layers`. `kwargs` override a copy of `config`.

- `BatchGenerator` is a context manager; `close()` frees the model.

`BatchRequest(id, prompt)` and `BatchResponse(id, prompt, response, tokens_generated, time_taken)` are dataclasses. Sampling settings come from `config`.

```python
from inferna import BatchGenerator, GenerationConfig

with BatchGenerator("model.gguf", n_seq_max=4) as gen:
    for r in gen.generate_batch(["2+2?", "3+3?"], GenerationConfig(max_tokens=32)):
        print(r.text, r.finish_reason)
```

---

## Model and Session API (`inferna.core`)

`inferna.core` implements the generation loop in C++. `LLM`, `AsyncLLM`, `BatchGenerator` and `Embedder` run on it. `Session.generate` runs without the GIL. It covers prompt-cache reuse, chunked prefill, sampling, stop strings, UTF-8-complete pieces and logprobs. It takes the GIL only to call `on_token`.

```python
from inferna import core

model = core.Model("model.gguf")
session = core.Session(model, n_ctx=4096)
r = session.generate("Hello", max_tokens=64, on_token=print)
r.text, r.finish_reason
```

**Threading:**

- A `Model` is immutable after load. Any number of `Session`s on any threads may share it.

- A `Session`, `Embedder` or `Transcriber` serves one caller at a time. A concurrent call raises `RuntimeError` ("in use").

- `cancel()` may be called from any thread.

### `Model`

```python
Model(path, *, n_gpu_layers=-1, main_gpu=0, split_mode=1, tensor_split=[],
      use_mmap=True, use_mlock=False, vocab_only=False)
```

| Member | Description |
|--------|-------------|
| `path`, `n_vocab`, `n_ctx_train`, `n_embd`, `n_params`, `size`, `desc` | Properties; `size` is total tensor bytes |
| `tokenize(text, add_special=True, parse_special=False)` | Token ids |
| `detokenize(tokens, special=False)` | Text |
| `is_eog(token)` | End-of-generation check |
| `chat_template` | Embedded template, or None |
| `get_default_chat_template()`, `get_default_chat_template_by_name(name)` | Template source, or `''` |
| `apply_chat_template(messages, *, add_generation_prompt=True, template=None, use_jinja=True, enable_thinking=True, chat_template_kwargs=None)` | Render OpenAI-style messages with llama.cpp's `common` library. `template` is Jinja source or a built-in name. `use_jinja=False` selects `llama_chat_apply_template`'s built-in formats. Raises `ValueError` for malformed messages, `TemplateError` when rendering fails |
| `tts_prompt(text, language='', voice='')` | The model's "tts" template rendered for `text`, or None |
| `load_lora(path)` | `LoraAdapter`; apply it with `Session.set_loras` |

### `Session`

```python
Session(model, *, n_ctx=0, n_batch=2048, n_ubatch=512, n_threads=-1,
        n_threads_batch=-1, n_seq_max=1)
```

`n_ctx=0` uses the model's training context. `n_seq_max` bounds `generate_batch`. `n_seq_max` above `n_batch` raises `ValueError`.

| Member | Description |
|--------|-------------|
| `generate(prompt, sampling=None, *, max_tokens=512, stop=[], add_special=True, parse_special=True, logprobs=False, top_logprobs=0, on_token=None)` | `GenerateResult`. Reuses the KV of the longest prefix shared with the last call. An exception from `on_token` stops generation and is re-raised |
| `generate_batch(prompts, sampling=None, *, ...)` | Up to `n_seq_max` prompts, one sequence and one sampler each. Returns one `GenerateResult` per prompt. Clears the prompt cache |
| `stream(prompt, sampling=None, *, ...)` | Run `generate` on a C++ worker thread; returns a `TokenStream` |
| `cancel()` | Stop a running call; it returns with `finish_reason="cancelled"` |
| `reset()` | Clear the KV cache and the prompt cache |
| `set_loras([(adapter, scale), ...])` | Apply exactly these adapters; `[]` removes all. Clears the prompt cache |
| `set_threads(n_threads, n_threads_batch)` | Change thread counts |
| `cached_tokens` | Tokens whose KV the next `generate` can reuse |
| `model`, `n_ctx`, `n_batch`, `n_threads`, `n_threads_batch`, `is_valid` | Properties |
| `close()` | Free the context |

### `TokenStream`

Iterator over the pieces of a running `generate`. The `Session` stays in use until the stream ends or closes.

- `close()`, leaving a `with` block or dropping it cancels generation and joins the worker. `close()` is idempotent.

- `result` is the `GenerateResult` once the stream has ended or closed; None before that or after an error.

```python
with session.stream("Tell me a story", max_tokens=200) as ts:
    for piece in ts:
        print(piece, end="")
print(ts.result.finish_reason)
```

### `GenerateResult`

| Field | Description |
|-------|-------------|
| `text` | Generated text |
| `finish_reason` | `"stop"`, `"length"` or `"cancelled"` |
| `tokens` | Generated token ids, end-of-generation excluded |
| `n_prompt`, `n_cached` | Prompt tokens; those reused from the KV cache |
| `prompt_ms`, `generate_ms` | Timings |
| `logprobs` | `(token, piece, logprob, [(token, piece, logprob), ...])` per token, or None unless requested |

### `SamplerOptions`

Mutable sampling settings passed as `sampling=`. Fields: `temperature`, `top_k`, `top_p`, `min_p`, `typical_p`, `typical_min_keep`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `penalty_last_n`, `mirostat`, `mirostat_tau`, `mirostat_eta`, `xtc_probability`, `xtc_threshold`, `dynatemp_range`, `dynatemp_exponent`, `seed`, `logit_bias` (list of `(token, bias)`), `grammar` (GBNF or None), `grammar_root`. `temperature=0` is greedy. `mirostat` 1 or 2 replaces top-k/top-p/min-p.

### `LoraAdapter`

Returned by `Model.load_lora`. Properties: `path`, `model`. The model frees it.

### `core.Embedder`

```python
core.Embedder(model, *, n_ctx=512, n_batch=512, n_threads=-1, pooling="mean", normalize=True)
```

- `embed(texts, *, return_counts=False)` returns one float32 `memoryview` per text. With `return_counts`, it returns `(vector, n_tokens)` pairs. It runs without the GIL.

- A text longer than `max_tokens` (`min(n_ctx, n_batch)`) is truncated.

- `pooling` is `"mean"`, `"cls"` or `"last"`. Properties: `model`, `n_embd`, `max_tokens`, `is_valid`.

### `Transcriber`

Whisper transcription in one call without the GIL. Needs a build with `WITH_WHISPER=1`.

```python
from inferna import core

with core.Transcriber("ggml-base.en.bin") as t:
    r = t.transcribe(samples, language="en", on_segment=print)
r.text, r.segments[0].start
```

- `Transcriber(path, *, use_gpu=True, flash_attn=True, gpu_device=0)`

- `transcribe(audio, *, language="en", translate=False, n_threads=-1, beam_size=0, best_of=5, temperature=0.0, fallback=True, prompt=None, no_timestamps=False, token_timestamps=False, max_len=0, split_on_word=False, offset=0.0, duration=None, no_speech_threshold=0.6, suppress_nst=False, on_segment=None)`. `audio` is any 1-D float32 buffer at 16 kHz. `language="auto"` detects it. `beam_size > 1` selects beam search. `offset` and `duration` are seconds and cut the audio before decoding.

- `cancel()` stops a run from another thread; the result has `cancelled=True`.

- `Transcription`: `segments`, `language`, `cancelled`, `text` (joined segments).

- `Segment`: `start`, `end` (seconds), `text`, `no_speech_prob`, `speaker_turn_next`, `tokens` (`(token_id, text, p, start, end)` with `token_timestamps=True`).

### `AsyncSession` and `AsyncTokenStream`

`AsyncSession(session)` adapts a `Session` to asyncio. A concurrent call raises "in use", as `Session` does.

- `stream(prompt, sampling=None, **kwargs)` returns an `AsyncTokenStream`. Each piece is awaited in the default executor. It supports `async for`, `async with`, `aclose()` and `result`.

- `await generate(prompt, sampling=None, *, on_token=None, **kwargs)` returns a `GenerateResult`. `on_token` runs on the loop thread. Cancelling the awaiting task cancels generation.

### `render_template` and `TemplateError`

`render_template(source, variables)` renders a Jinja template with llama.cpp's engine. It raises `TemplateError`, a `RuntimeError` subclass, when rendering fails.

---

## Memory Utilities

Tools for estimating and optimizing GPU memory usage.

### `estimate_gpu_layers()`

Estimate the `n_gpu_layers` value that fits the given GPU memory.

```python
def estimate_gpu_layers(
    model_path: str | Path,
    gpu_memory_mb: int | list[int],
    n_ctx: int = 2048,
    n_batch: int = 2048,
    n_parallel: int = 1,
    kv_cache_type: str = "f16",
    use_mmap: bool = True,
    verbose: bool = False,
    n_ubatch: int = 512,
    flash_attn: bool | None = None,
) -> MemoryEstimate
```

**Parameters:**

- `model_path`: Path to GGUF model file

- `gpu_memory_mb`: Available GPU memory in MiB; a list gives one value per GPU and fills `tensor_split`

- `n_ctx`: Context size

- `n_batch`, `n_ubatch`: llama.cpp `n_batch` and `n_ubatch`; they size the compute graph, not the KV cache

- `n_parallel`: Number of parallel sequences; they share `n_ctx`, as in llama.cpp

- `kv_cache_type`: KV cache precision, `"f16"` or `"f32"`

- `flash_attn`: size the graph for flash attention. `None` (auto) assumes it is on, as llama.cpp's auto enables it when the backend supports it. `False` gives the larger estimate

Weights come from the GGUF tensor table. As in llama.cpp, `layers` counts the output layer, which is offloaded first, so full offload is `n_layer + 1`.

**Returns:**

- `MemoryEstimate`. Invalid input logs an error and returns an estimate with every field 0.

**Example:**

```python
from inferna import estimate_gpu_layers

estimate = estimate_gpu_layers("models/llama.gguf", gpu_memory_mb=8000, n_ctx=4096)

print(f"GPU layers: {estimate.layers}")
print(f"KV cache: {estimate.vram_kv / 1024**2:.0f} MB")
```

---

### `estimate_memory_usage()`

Estimate memory needs without a GPU budget.

```python
def estimate_memory_usage(
    model_path: str | Path,
    n_ctx: int = 2048,
    n_batch: int = 2048,
    verbose: bool = False,
    n_ubatch: int = 512,
    flash_attn: bool | None = None,
) -> dict[str, Any]
```

**Returns:** a dict. Invalid input returns `{"error": "..."}`. For Llama-3.2-1B-Instruct-Q8_0 at `n_ctx=2048`:

```python
{
    "model_size_mb": {"f32": 4714, "f16": 2357, "q4_0": 662, "q8_0": 1252, "file": 1252},
    "kv_cache_mb": {"f16": 64, "f32": 128},
    "graph_mb": 276,
    "parameters": {"n_embd": 2048, "n_layer": 16, "n_ff": 8192, "n_vocab": 128256, "total_params": 1235814432},
}
```

`model_size_mb["file"]` is the weight size in this GGUF; the other keys scale the parameter count to each precision.

---

### `MemoryEstimate` Dataclass

Result of `estimate_gpu_layers()`.

```python
@dataclass
class MemoryEstimate:
    layers: int                                 # n_gpu_layers value, output layer included
    graph_size: int                             # compute buffer per GPU (bytes)
    vram: int                                   # estimated GPU memory in use (bytes)
    vram_kv: int                                # KV cache for the offloaded layers (bytes)
    total_size: int                             # all model weights (bytes)
    tensor_split: Optional[List[int]] = None    # layers per GPU, multi-GPU only
```

---

## Core llama.cpp API

Low-level nanobind wrappers for direct llama.cpp access.

### Core Classes

#### `LlamaModel`

Represents a loaded GGUF model.

```python
from inferna.llama.llama_cpp import LlamaModel, LlamaModelParams

params = LlamaModelParams()
params.n_gpu_layers = -1
params.use_mmap = True
params.use_mlock = False

# Equivalently, set the underlying enum directly. llama.cpp models model
# loading as a single mode rather than independent flags; use_mmap,
# use_mlock and use_direct_io are a boolean view over it.
params.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK

# override metadata at load: bool, int, float or str values
params.kv_overrides = {"llama.context_length": 4096}

model = LlamaModel("models/llama.gguf", params)

# Properties
print(model.n_params)      # Total parameters
print(model.n_layer)       # Number of layers
print(model.n_embd)        # Embedding dimension
print(model.n_embd_out)    # Output embedding dimension
print(model.n_vocab)       # Vocabulary size
print(model.n_ctx_train)   # Training context length
print(model.desc)          # Short description, e.g. "llama 1B Q8_0"

# Methods
vocab = model.get_vocab()                    # Get vocabulary
arch = model.meta_val_str("general.architecture")
adapter = model.lora_adapter_init("adapter.gguf")
del model                                    # Freed when the last reference goes
```

`LlamaModel.from_fileobj(fileobj, offset=None, params=None)` loads from an open binary file or an int fd. The GGUF may be embedded in a larger file at `offset` (default: the current position). With mmap, the GGUF data section must sit at a 32-byte aligned file offset; use `LLAMA_LOAD_MODE_NONE` otherwise. The caller's file position is unchanged.

```python
with open("bundle.bin", "rb") as f:
    model = LlamaModel.from_fileobj(f, offset=4096)
```

Other constructors and model queries:

| API | Description |
|-----|-------------|
| `LlamaModel.from_splits(paths, params=None)` | Load a model split across files, given in order |
| `LlamaModel.from_metadata(gguf, init_tensor, params=None)` | Build a model from GGUF metadata without a weights file; `init_tensor(name, shape)` returns float32 values (any buffer), `shape` in ggml order |
| `model.save_to_file(path)` | Write the model, including trained weights, as GGUF |
| `model.ftype`, `llama_ftype_name(ftype)` | Weight type, e.g. `"Q8_0"` |
| `model.n_swa`, `model.is_diffusion` | Sliding-window size (0 without SWA); diffusion model flag |
| `model.n_cls_out`, `model.cls_label(i)` | Classifier outputs and their labels (`None` if unlabelled) |
| `adapter.alora_invocation_tokens` | Tokens that activate an aLoRA adapter; empty for a plain LoRA |
| `model.apply_chat_template(messages, *, add_generation_prompt=True, template=None, use_jinja=True, enable_thinking=True, chat_template_kwargs=None)` | As `core.Model.apply_chat_template` |
| `model.tts_prompt(text, language='', voice='')` | The model's "tts" template rendered for `text`, or None |
| `chat_builtin_templates()` | Module function: built-in chat-template names known to llama.cpp |

---

#### `LlamaContext`

Inference context for model.

```python
from inferna.llama.llama_cpp import LlamaContext, LlamaContextParams

ctx_params = LlamaContextParams()
ctx_params.n_ctx = 2048
ctx_params.n_batch = 512
# The C default is 4 threads. The high-level API uses physical cores:
from inferna.utils.platform import resolve_n_threads
ctx_params.n_threads = ctx_params.n_threads_batch = resolve_n_threads()

ctx = LlamaContext(model, ctx_params)

# Decode batch
from inferna.llama.llama_cpp import llama_batch_get_one
batch = llama_batch_get_one(tokens)
ctx.decode(batch)

# KV cache management
ctx.kv_cache_clear()
ctx.memory_seq_rm(seq_id, p0, p1)          # p1 = -1: to the end
ctx.memory_seq_add(seq_id, p0, p1, delta)  # shift positions
ctx.memory_seq_cp(src, dst, p0, p1)
ctx.memory_seq_pos_max(seq_id)             # -1 if empty

# Outputs: owning float32 memoryviews
logits = ctx.get_logits_ith(-1)
emb = ctx.get_embeddings_ith(-1)
arr = numpy.asarray(logits)                # no copy

# LoRA: replaces the whole set; empty lists clear it
ctx.set_adapters_lora([adapter], [1.0])

ctx.close()                                # Idempotent

# Performance
ctx.print_perf_data()
```

**State save/restore.** Whole-context state covers logits, embeddings and the KV cache; per-sequence state covers one sequence's KV cache. Each loader raises on failure. Token lists default to `n_ctx` capacity on load.

```python
state = ctx.get_state_data()               # bytes
ctx.set_state_data(state)

ctx.save_state_file("session.bin", tokens)
tokens = ctx.load_state_file("session.bin")

data = ctx.get_state_seq_data(0)           # optional flags: LLAMA_STATE_SEQ_FLAGS_*
ctx.set_state_seq_data(data, dest_seq_id=1)
ctx.save_state_seq_file("seq.bin", 0, tokens)
tokens = ctx.load_state_seq_file("seq.bin", dest_seq_id=1)
```

`get_logits()`, `get_logits_ith(i)`, `get_embeddings()` and `get_embeddings_ith(i)` return float32 `memoryview`s. They index like lists and pass to `numpy.asarray` or `torch.frombuffer` without a copy.

`decode` and `encode` raise `ValueError` for a batch over `n_batch`, or over `n_ubatch` when attention is non-causal or the call is an encode. llama.cpp aborts on both.

`get_embeddings_seq(seq_id)` returns a pooled embedding (`n_embd_out` floats), the `n_cls_out` scores with `LLAMA_POOLING_TYPE_RANK`, or `None` without pooling.

Other context methods:

| Method | Description |
|--------|-------------|
| `memory_seq_div(seq_id, p0, p1, d)` | Integer-divide positions in `[p0, p1)` by `d` (self-extend) |
| `memory_can_shift()` | Whether `memory_seq_add` / `memory_seq_div` are supported |
| `set_adapter_cvec(data, n_embd, il_start, il_end)` | Apply a control vector (`n_embd` floats per layer, from layer 1); `data=None` clears it |

Every `memory_seq_*` method raises `IndexError` for a `seq_id` outside `[0, n_seq_max)`.

**Backend sampling [EXPERIMENTAL upstream].** A chain attached to a context runs inside the decode graph. `sample()` then returns the backend token, or finishes on the CPU from the first link that cannot be offloaded.

```python
chain = LlamaSampler()
chain.add_top_k(40)
chain.add_temp(0.7)
chain.add_dist(seed)

ctx = LlamaContext(model, ctx_params, samplers={0: chain})  # or ctx.set_sampler(0, chain)
ctx.decode(batch)
token_id = chain.sample(ctx, -1)

ctx.sampled_token_ith(-1)        # backend token, or None
ctx.sampled_probs_ith(-1)        # aligned with sampled_candidates_ith(-1), or None
ctx.set_sampler(0, None)         # detach
```

Attaching binds the chain to that context for life: llama.cpp never resets the chain's backend state. A bound chain cannot be attached again, sampled with another context, or modified. Each case raises instead of aborting or sampling wrong. `chain.clone()` returns an unbound copy.

On CUDA, a backend chain with `top_k` before `dist` does not reproduce a seed: the same seed and prompt can sample different tokens in different contexts. CUDA `top_k` returns candidates in no fixed order. See `docs/dev/issues/llama.cpp-backend-dist-seed-cuda.md`.

**Training.** llama.cpp supports finetuning F32 models only; a quantized model overflows the backward graph and aborts, so `opt_init` rejects it. The KV cache must be F32 as well.

```python
ctx_params.type_k = ctx_params.type_v = GGML_TYPE_F32
ctx = LlamaContext(model, ctx_params)
ctx.opt_init(learning_rate=1e-5, optimizer="adamw")   # or "sgd"; param_filter=lambda name: ...
for epoch in range(2):
    stats = ctx.opt_epoch(tokens, val_split=0.05)
    print(stats["train"]["loss"], stats["eval"]["loss"])
model.save_to_file("finetuned.gguf")
```

`opt_epoch` trains on windows of `n_ctx` tokens taken every `stride` tokens (default `n_ctx / 2`). `opt_init` sets the model's `n_ctx_train` to the context size.

---

#### `LlamaSampler`

Sampling strategies for token generation.

```python
from inferna.llama.llama_cpp import LlamaSampler, LlamaSamplerChainParams

sampler_params = LlamaSamplerChainParams()
sampler = LlamaSampler(sampler_params)

# Add sampling methods
sampler.add_top_k(40)
sampler.add_top_p(0.95, 1)
sampler.add_temp(0.7)
sampler.add_dist(seed)

# Sample and accept a token. Raises ValueError where llama_sampler_sample
# would abort: idx has no logits, or the chain selects no token.
token_id = sampler.sample(ctx, idx)

# Reset state
sampler.reset()

# Chain editing
len(sampler)                       # number of links
sampler.chain_get(0).name()        # link view, owned by the chain
link = sampler.chain_remove(1)     # detached link, now owned by the caller
fresh = sampler.clone()            # copy with state; never bound to a context
fresh.copy_state_from(sampler)     # copy RNG / history between same-shaped chains
```

A Python object can act as a chain link. `apply` receives stdlib arrays of the candidate ids, logits and probabilities. Edits to `logits` and `probs` are copied back. Returning an index selects that candidate.

```python
class BanToken:
    def __init__(self, token):
        self.token = token

    def apply(self, ids, logits, probs):   # also optional: name, accept, reset, clone
        for i, t in enumerate(ids):
            if t == self.token:
                logits[i] = float("-inf")

sampler.add_custom(BanToken(13))
```

`add_grammar_lazy_patterns(vocab, grammar, root, trigger_patterns=[], trigger_tokens=[])` adds a grammar that applies from the first trigger match.

`add_suppress_tokens(vocab)` biases the model's `tokenizer.ggml.suppress_tokens` to `-inf`, as upstream `common_sampler` does; it adds no link when the model declares none. Every high-level sampler chain calls it.

---

#### `LlamaVocab`

Vocabulary and tokenization.

```python
vocab = model.get_vocab()

# Tokenization
tokens = vocab.tokenize("Hello world", add_special=True, parse_special=True)

# Detokenization
text = vocab.detokenize(tokens)
piece = vocab.token_to_piece(token_id, special=True)
raw = vocab.token_to_piece_bytes(token_id, 0, True)  # may be a partial UTF-8 character

# Streaming detokenization: holds a split character until complete
from inferna.llama.token_decoder import TokenDecoder
decoder = TokenDecoder(vocab)
text = "".join(decoder.decode(t) for t in token_ids) + decoder.flush()

# Special tokens
print(vocab.token_bos())   # Begin-of-sequence token
print(vocab.token_eos())   # End-of-sequence token
print(vocab.token_eot())   # End-of-turn token
print(vocab.token_mask())  # Mask token (LLAMA_TOKEN_NULL if none)
print(vocab.get_suppress_tokens())  # Model-specific suppress tokens
print(vocab.n_vocab)       # Vocabulary size

# Check token types
is_eog = vocab.is_eog(token_id)
is_control = vocab.is_control(token_id)
```

Accessors, `token_to_piece` and `detokenize` raise `IndexError` for a token id outside the vocabulary. `detokenize` keeps leading whitespace.

---

#### `LlamaBatch`

Efficient batch processing.

```python
from inferna.llama.llama_cpp import LlamaBatch

# Create batch
batch = LlamaBatch(n_tokens=512, embd=0, n_seq_max=1)

# Add token
batch.add(token_id, pos, seq_ids=[0], logits=True)

# Fill with one sequence from position n_past
batch.set_batch(tokens, 0, False)  # tokens, n_past, logits_all

# Clear batch
batch.clear()

# Convenience function: only the last token's logits are enabled
from inferna.llama.llama_cpp import llama_batch_get_one
batch = llama_batch_get_one(tokens, n_past=0)
```

- `embd` must be 0; any other value raises `ValueError`. Use `LlamaBatchExt.add_embd(seq_id, embd)` for embedding input.

- Negative sizes, `n_seq_max < 1` and use after `close()` raise.

- `LlamaContext.decode` and `encode` copy the batch into a `llama_batch_ext` and call `llama_process`. An invalid token id, a seq_id outside `[0, n_seq_max)` or a token with no seq_id raises `ValueError` before decoding.

---

### Quantization

`llama_model_quantize` writes a quantized copy of a GGUF model, as `llama-quantize` does.

```python
from inferna.llama.llama_cpp import LlamaModelQuantizeParams, llama_model_quantize

params = LlamaModelQuantizeParams()
params.ftype = 15                      # LLAMA_FTYPE_MOSTLY_Q4_K_M
params.load_imatrix("imatrix.gguf")    # llama-imatrix output, GGUF or legacy .dat
params.target_bpw = 4.5                # optional; or target_size in bytes; both need an imatrix
params.kv_overrides = {"general.name": "my-model-q4"}  # metadata written to the output
params.abort_callback = lambda: False  # return True to cancel
llama_model_quantize("model-f16.gguf", "model-q4.gguf", params)
```

- `load_imatrix` sets `imatrix`, `activations`, `statistics` and `stats_schema`, and records the `quantize.imatrix.*` keys that `llama-quantize` writes. Each field is also settable as a dict of tensor name to floats.
- `inferna.llama.imatrix.load_imatrix(path)` returns the normalized data, to inspect or filter before setting it.
- `kv_overrides` values are bool, int, float or str; keys and strings are limited to 127 bytes. Upstream writes ints as uint32.
- `llama_model_quantize` raises `InterruptedError` on abort and `RuntimeError` on failure.
- `make llama-quantize` builds upstream `llama-imatrix` and `llama-quantize` from the same llama.cpp tree, then checks that `llama_model_quantize` writes a byte-identical file.

---

### Backend Management

Linux and Windows dynamic builds, including the GPU wheels, start with no backend registered. `LLM` and the other high-level APIs call `ggml_backend_load_all()` for you. Code that uses `LlamaModel` directly must call it first, or the load fails with `no backends are loaded`. Static builds and macOS register their backends at build time.

```python
from inferna.llama.llama_cpp import (
    ggml_backend_load_all,
    ggml_backend_dev_info,
    llama_supports_gpu_offload,
    llama_version,
)

# Load all available backends (Metal, CUDA, etc.)
ggml_backend_load_all()

# Check GPU support
if llama_supports_gpu_offload():
    print("GPU offload supported")

# Per-device dicts: name, description, type, memory_free, memory_total (bytes)
for dev in ggml_backend_dev_info():
    print(dev["name"], dev["type"], dev["description"], dev["memory_free"])

print(llama_version())  # llama.cpp version compiled into the library
```

`python -m inferna info` prints the same information.

| Function | Description |
|----------|-------------|
| `llama_print_system_info()` | CPU and backend feature summary |
| `llama_max_parallel_sequences()`, `llama_max_tensor_buft_overrides()` | Library limits |
| `llama_load_mode_name(mode)`, `llama_load_mode_from_str(name)` | Convert `LLAMA_LOAD_MODE_*` values |
| `llama_model_meta_key_str(key)` | GGUF key for a `LLAMA_MODEL_META_KEY_*` value |
| `llama_split_path(prefix, split_no, count)`, `llama_split_prefix(path, split_no, count)` | Split file names; `split_no` is 0-based |
| `set_log_callback(fn)`, `get_log_callback()`, `disable_logging()` | Route or silence llama.cpp logging |

---

## Advanced Features

### GGUF File Manipulation

Inspect and modify GGUF model files.

#### `GGUFContext` Class

```python
from inferna.llama.llama_cpp import GGUFContext

# Read existing file
ctx = GGUFContext.from_file("model.gguf")

# From an open binary file or fd, optionally embedded at an offset.
# data_offset is then relative to the start of the containing file.
with open("bundle.bin", "rb") as f:
    ctx = GGUFContext.from_fileobj(f, offset=4096)

# Get metadata
metadata = ctx.get_all_metadata()
print(metadata['general.architecture'])
print(metadata['general.name'])

value = ctx.get_value("general.architecture")

# Create new file
ctx = GGUFContext.empty()
ctx.set_val_str("custom.key", "value")
ctx.set_val_u32("custom.number", 42)
ctx.set_arr_str("custom.tokens", ["a", "b"])
ctx.write_to_file("custom.gguf", only_meta=True)

# Modify existing
ctx = GGUFContext.from_file("model.gguf")
ctx.set_val_str("custom.metadata", "updated")
ctx.write_to_file("modified.gguf")
```

`ctx.close()` frees the context. Accessors raise on a closed context and on out-of-range key or tensor ids.

`ctx.get_kv_type(key_id)` returns a `GGUF_TYPE_*` constant (`GGUF_TYPE_UINT32`, `GGUF_TYPE_STRING`, ...); `gguf_type_name()` names it (`"u32"`, `"str"`) and returns `None` for an unknown value.

---

### JSON Schema to Grammar

Convert JSON schemas to llama.cpp grammar format for structured output. This is implemented in pure Python (vendored from llama.cpp) with no C++ dependency.

```python
from inferna.llama.llama_cpp import json_schema_to_grammar

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "email": {"type": "string"}
    },
    "required": ["name", "age"]
}

grammar = json_schema_to_grammar(schema)

# Use with generation
from inferna.llama.llama_cpp import LlamaSampler
sampler = LlamaSampler()
sampler.add_grammar(model.get_vocab(), grammar, "root")   # vocab, grammar, root rule
```

`add_grammar` raises and names the cause when the grammar is invalid or lacks the root rule.

---

### Model Download

Download models from HuggingFace with Ollama-style tags.

```python
from inferna.llama.llama_cpp import download_model, list_cached_models

# Download from HuggingFace
# Saved under ~/.cache/llama.cpp unless model_path is given
download_model(hf_repo="bartowski/Llama-3.2-1B-Instruct-GGUF:q4")

# List cached models
models = list_cached_models()
for model in models:
    print(f"{model['user']}/{model['model']}:{model['tag']}")
    print(f"  Manifest: {model['manifest_path']}")

# Direct URL download
download_model(
    url="https://example.com/model.gguf",
    model_path="models/custom.gguf"
)
```

`list_cached_models()` returns dicts with keys `manifest_path`, `user`, `model`, `tag` and `size`. `size` is always 0.

File names from a remote manifest cannot leave `~/.cache/llama.cpp`. `LLAMA_CACHE_MODEL_ENDPOINT` must be http(s).

---

### N-gram Cache

Reuses n-gram matches from earlier tokens as draft tokens. It helps on repetitive text.

```python
from inferna.llama.llama_cpp import NgramCache

# Create cache
cache = NgramCache()

# Learn patterns from token sequences
tokens = [1, 2, 3, 4, 5, 6, 7, 8]
cache.update(tokens, ngram_min=2, ngram_max=4)

# Predict likely continuations
input_tokens = [1, 2, 3]
draft_tokens = cache.draft(input_tokens, n_draft=16)

# Save/load cache
cache.save("patterns.bin")
loaded_cache = NgramCache.load("patterns.bin")   # static method

# Add another cache's counts
cache.merge(loaded_cache)
```

---

### Speculative Decoding

A small draft model proposes tokens; the target verifies them in one batch.

```python
from inferna.llama.llama_cpp import (
    LlamaModel, LlamaContext, LlamaContextParams,
    Speculative, SpeculativeParams
)

model_target = LlamaModel("models/large.gguf")
model_draft = LlamaModel("models/small.gguf")

ctx_params = LlamaContextParams()
ctx_params.n_ctx = 2048
ctx_target = LlamaContext(model_target, ctx_params)
ctx_draft = LlamaContext(model_draft, ctx_params)

params = SpeculativeParams(n_max=16, n_min=0, p_min=0.75)
spec = Speculative(params, ctx_target, ctx_draft)  # raises if ctx_target is incompatible

prompt_tokens = [1, 2, 3]   # tokens the target has processed
spec.begin(prompt_tokens)

# Draft continuations of the target's newest sampled token,
# which is not yet in prompt_tokens
last_token = 4
draft_tokens = spec.draft(params, prompt_tokens, last_token)

spec.accept(n_accepted)     # n_accepted from target verification
spec.print_stats()
```

**Parameters** (`n_min` and `p_min` are keyword-only):

- `n_max`: Maximum number of tokens to draft (default: 16)

- `n_min`: A shorter draft is discarded (default: 0)

- `p_min`: Drafting stops when the top candidate's probability, a softmax over the draft model's top 10 logits, falls below this (default: 0.75)

**Methods:**

| Method | Description |
|--------|-------------|
| `Speculative.is_compat(ctx_target)` | Static: check that the target supports partial KV removal. Needs an empty sequence to probe |
| `begin(prompt_tokens)` | Begin a speculative decoding round |
| `draft(params, prompt_tokens, last_token_id)` | Draft greedy continuations of `last_token_id`, the target's newest token, which follows `prompt_tokens` |
| `accept(n_accepted)` | Record the number of verified draft tokens |
| `print_stats()` | Print speculative decoding statistics |

`tests/examples/speculative_example.py` shows the full draft/verify loop, with `--bench` to compare against plain greedy decoding.

---

## llama-server and Decision Models

inferna has no built-in server. Run upstream `llama-server` directly or through `LlamaServer`.

### LlamaServer (subprocess wrapper)

Manages an external `llama-server` binary as a child process. `api_key` is passed to `llama-server` in the `LLAMA_API_KEY` environment variable, not on the command line. See [Server Usage](server_usage_examples.md).

```python
from inferna.llama.server import LlamaServer, ServerConfig

config = ServerConfig(
    model_path="models/llama.gguf",
    host="127.0.0.1",
    port=8080,
)
server = LlamaServer(config, server_binary="bin/llama-server")
server.start()
if server.is_running():
    print("running")
server.stop()
```

---

### Decision Models

A decision model answers typed questions about a `state` in one forward pass, without generating text. `DecisionModel` takes the request body of llama.cpp's `/v1/systemone` endpoint (TypeSafe System One API) and returns the same answers. Question types: `choice` (pick an option), `score` (expected level of 2 to 10), `noul` (probability of true).

```python
from inferna.llama.decision import DecisionModel, get_decision_type

dm = DecisionModel("models/Laya-Q8_0.gguf", n_ctx=2048)
result = dm.answer({
    "state": "Customer message: I was charged twice for my order last week and nobody has replied.",
    "questions": {
        "route": {"type": "choice", "instructions": "Which team should handle this?",
                  "criteria": {"technical": None, "billing": None, "shipping": None}},
        "angry": {"type": "noul", "instructions": "Is the customer angry?"},
        "urgency": {"type": "score", "instructions": "How urgent is this?",
                    "criteria": ["can wait", "this week", "today", "right now"]},
    },
})
result["answers"]["route"]["choice"]   # "billing"
result["answers"]["angry"]["noul"]     # 0.79
```

- Supported types: `laya` (including Julia-1), `lev`, `kev`, `pplx-decider`, `vllm-d3`, `lfm2-d1` and `lfm2-d1-omni`. `get_decision_type(model)` reads the `<arch>.decision.type` metadata and returns `None` for other models.

- `<arch>.decision.score_bias.<n_levels>.<level>` metadata adds an offset to that level's score before the softmax, for score questions with `n_levels` levels.

- Not supported yet: `openjev` and `nimble`, which raise `NotImplementedError`. `clef` and `vllm-decision2` need a batch API that is not in `llama.h`; use `LlamaServer` (an upstream `llama-server` process) for them.

- Text only. A request with images or audio (`files`, `images`, or `image_url`/`input_audio` parts in chat-message state) raises `NotImplementedError`.

- `make llama-server` builds upstream `llama-server` from the same llama.cpp tree, then checks that `DecisionModel` answers match it for every decision model present in `models/`, and for synthetic `pplx-decider`, `vllm-d3` and `lfm2-d1` models. `make download-test-models` fetches Laya, lev and Kev-4B.

- The whole prompt of a question is evaluated in one batch, so it must fit in `n_ctx`. An invalid request raises `ValueError`.

- `cache_prompt=True` (default) follows `llama-server`: a causal model keeps the KV cache of the prefix shared with the previous prompt, across requests too. Answers then depend on earlier questions by float rounding. `cache_prompt=False` evaluates every prompt from the start, so the same request always gets the same answer.

---

## Multimodal Support

Vision and audio input through llama.cpp's mtmd library: a model plus its multimodal projector (mmproj).

```python
import inferna.llama.llama_cpp as cy
from inferna.llama.mtmd import MtmdBitmap, MtmdContext, MtmdContextParams

model = cy.LlamaModel("models/gemma-4-E4B-it-Q4_K_M.gguf")
ctx = cy.LlamaContext(model)
mtmd = MtmdContext("models/mmproj-gemma-4-E4B-it-BF16.gguf", model, MtmdContextParams(n_threads=4))

image = MtmdBitmap.from_file(mtmd, "photo.jpg")
chunks = mtmd.tokenize(f"Describe this image: {mtmd.media_marker}", [image])
n_past = mtmd.eval_chunks(ctx, chunks)   # decodes text and image; sample from ctx next
```

### `MtmdContext`

| Member | Description |
|--------|-------------|
| `MtmdContext(mmproj_path, model, params=None)` | Load a projector for `model` |
| `tokenize(text, bitmaps)` | Split `text` at each `media_marker` and pair the pieces with `bitmaps`; returns `MtmdInputChunks` |
| `eval_chunks(llama_ctx, chunks, n_past=0, seq_id=0, n_batch=None, logits_last=True)` | Decode the chunks; returns the new `n_past`. `n_batch` defaults to the context's `n_batch` |
| `encode_chunk(chunk)`, `get_output_embeddings(n_tokens, n_embd)` | Run the projector on one chunk and read its embeddings |
| `media_marker` | Marker that `tokenize` replaces, from `MtmdContextParams.media_marker` |
| `supports_vision`, `supports_audio`, `audio_sample_rate` | Capabilities of the projector |
| `uses_non_causal`, `uses_mrope` | Attention and position scheme of media tokens |
| `model_can_chat(llama_ctx)` | False for a TTS-only model (audio output, no chat template) |
| `capabilities` | Dict of bools: `chat`, `vision`, `audio`, `video`, `audio_stream`, `audio_duplex` (speaks while it listens), `text_gen`, `audio_gen`, `audio_gen_spk_ref` |
| `batch()` | `MtmdBatch` that encodes several media chunks in one projector pass |
| `open_video(path, fps_target=0.0, ffmpeg_bin_dir=None, timestamp_interval_ms=0, no_soundtrack=False)` | `MtmdVideo` over a file, decoded by ffmpeg; iterate it for `("image", MtmdBitmap)` and `("text", str)` items |
| `open_video_buffer(data, ...)` | As `open_video`, from bytes |
| `gen_audio_info` | Dict: `type` (`MtmdGenAudioType`), `sample_rate`, `n_channels` (gen-audio PCM can be interleaved stereo), `model_variant`, `n_voices` |
| `gen_audio_g2p(word)` | Phonemes of `word` from the mmproj's letter-to-sound model, space-separated; `None` if there is none |
| `gen_audio_voices()`, `gen_audio_voice(name)` | Predefined TTS voice names; one voice as a bitmap to pass as `speaker` |
| `close()`, `is_valid` | Free the projector; open flag |

For models with non-causal attention on media (gemma3, and gemma4 apart from E2B/E4B), a media chunk must fit in one batch. `eval_chunks` raises `ValueError` when it exceeds `n_batch` or the context's `n_ubatch`.

`MtmdBitmap` loads media with `from_file(ctx, path)` or `from_buffer(ctx, data)`, or builds it from pixels or samples with `create_image` / `create_audio`. `set_transcript(text)` attaches the transcript of a speaker-reference clip.

`get_mmproj_caps(path)` reads an mmproj's `vision`, `audio` and `gen_audio` flags without loading a context.

`get_media_meta(data)` reads an image, audio or video buffer's `type` (`MtmdMediaType`), `width`, `height`, `sample_rate`, `duration` and `n_frames` from its headers, or returns `None` for an unknown format. Video and webp need an `MTMD_VIDEO` build with ffprobe on `PATH`.

`MtmdBatch.get_output_embd(chunk, n_embd)` returns flat row-major embeddings as a float32 `memoryview`, as `get_output_embeddings` does. Both check `n_embd` against the model's input embedding width.

`MtmdAudioGenerator(llama_ctx, mtmd)` drives TTS one frame at a time: `set_input`, `step_prompt` until 0, then `step_gen(token)` per sampled backbone token, then `get_output`. For LFM3-Audio, `set_input(n_past=..., out_mode=...)` continues a sequence; when `next_is_text()` is true, sample a text token with `get_logit_bias()` applied and pass it to `step_gen`. `set_input` also takes `speaker_text` (transcript of `speaker`) and the delivery settings `speed`, `loudness`, `cfg_scale` and `flow_steps`; a model that does not support one, or a value out of range, raises `ValueError`. `max_frames` is the model's frame limit, 0 if `step_gen` stops by itself. `inferna.llama.tts.MtmdTTSGenerator` wraps that loop, with `generate(text)` and `stream(text)`; `inferna tts -mm` uses it.

`inferna.llama.mtmd.multimodal` adds higher-level wrappers: `MultimodalProcessor`, `ImageAnalyzer`, `VisionLanguageChat` and `AudioProcessor`. See `tests/examples/multimodal_example.py`.

---

## Whisper Integration

Speech-to-text transcription using whisper.cpp. See [Whisper.cpp Integration](whisper.md) for complete documentation. For one-call transcription without the GIL, use [`core.Transcriber`](#transcriber). Build with `WITH_WHISPER=1`; otherwise `import inferna.whisper` raises `ImportError` naming the flag.

### Quick Start

```python
from inferna.whisper import WhisperContext, WhisperFullParams
import numpy as np

# Load model
ctx = WhisperContext("models/ggml-base.en.bin")

# Audio must be 16kHz mono float32
samples = load_audio_as_float32("audio.wav")  # Your audio loading function

# Transcribe
params = WhisperFullParams()
params.language = "en"
ctx.full(samples, params)

# Get results
for i in range(ctx.full_n_segments()):
    t0 = ctx.full_get_segment_t0(i) / 100.0  # centiseconds to seconds
    t1 = ctx.full_get_segment_t1(i) / 100.0
    text = ctx.full_get_segment_text(i)
    print(f"[{t0:.2f}s - {t1:.2f}s] {text}")
```

### Key Classes

| Class | Description |
|-------|-------------|
| `WhisperContext` | Main context for model loading and inference |
| `WhisperContextParams` | Configuration for context creation |
| `WhisperFullParams` | Configuration for transcription |
| `WhisperVadParams` | Voice activity detection parameters |

### WhisperContext Methods

| Method | Description |
|--------|-------------|
| `full(samples, params)` | Run transcription on float32 audio samples |
| `full_n_segments()` | Get number of transcribed segments |
| `full_get_segment_text(i)` | Get text of segment i |
| `full_get_segment_t0(i)` | Get start time (centiseconds) |
| `full_get_segment_t1(i)` | Get end time (centiseconds) |
| `full_lang_id()` | Get detected language ID |
| `full_n_vad_segments()`, `full_get_vad_segment_t0/t1(i)` | VAD speech segments (centiseconds) |
| `get_timings()` | Mean ms per sample/encode/decode/batchd/prompt call |
| `is_multilingual()` | Check if model supports multiple languages |
| `get_logits()`, `lang_auto_detect(offset_ms=0, n_threads=1)` | Last-token logits as a float32 `memoryview`; `(lang_id, probs)` with `probs` a `memoryview` |

`WhisperVadContext.probs()` also returns a float32 `memoryview`. None of these need numpy.

`inferna.whisper.disable_logging()` silences ggml output from llama as well, because both libraries share one ggml log callback.

### Audio Requirements

- **Sample rate**: 16000 Hz

- **Channels**: Mono

- **Format**: Float32 normalized to [-1.0, 1.0]

---

## Stable Diffusion Integration

Image generation using stable-diffusion.cpp. Supports SD 1.x/2.x, SDXL, SD3, FLUX, video generation (Wan/CogVideoX), and ESRGAN upscaling.

**Note**: Build with `WITH_STABLEDIFFUSION=1` to enable this module. Otherwise `import inferna.sd` raises `ImportError` naming the flag.

stable-diffusion.cpp always links llama.cpp's ggml. As a result:

- INT8 ConvRot model files are rejected.

- FP8 safetensors load as F16.

- SageAttention is unavailable.

The module is exposed as `inferna.sd` (CLI: `python -m inferna.sd`). For broader narrative documentation, see [`docs/stable_diffusion.md`](stable_diffusion.md); this section is the API reference.

### Quick Start

```python
from inferna.sd import text_to_image

# Simple text-to-image generation
image = text_to_image(
    model_path="models/sd_xl_turbo_1.0.q8_0.gguf",
    prompt="a photo of a cute cat",
    width=512,
    height=512,
    sample_steps=4,
    cfg_scale=1.0
)

# text_to_image returns a single SDImage; text_to_images returns a List[SDImage]
image.save("output.png")
```

### `text_to_image()`

Convenience function that creates a context, generates one image, and tears the context down. Returns a single `SDImage`. For batches use `text_to_images()`.

```python
def text_to_image(
    model_path: str,
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    taesd_path: Optional[str] = None,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    control_net_path: Optional[str] = None,
    clip_skip: int = -1,
    eta: float = float('inf'),
    slg_scale: float = 0.0,
    vae_tiling: bool = False,
    hires_fix: bool = False,
    hires_scale: float = 2.0,
    offload_to_cpu: bool = False,
    keep_clip_on_cpu: bool = False,
    keep_vae_on_cpu: bool = False,
    diffusion_flash_attn: bool = False
) -> SDImage
```

`SampleMethod.COUNT` and `Scheduler.COUNT` are auto-detect sentinels; the C library picks based on the loaded model. `eta=float('inf')` resolves to a method-specific default. `hires_fix=True` enables hires-fix two-pass generation with default latent upscale; for finer control use `SDImageGenParams.set_hires_fix(...)`.

### `text_to_images()`

Same as `text_to_image()` but returns `List[SDImage]` and accepts `batch_count: int = 1`. Each image in the batch uses an incremented seed, producing variants of the same prompt.

### `image_to_image()`

Img2img convenience function.

```python
def image_to_image(
    model_path: str,
    init_image: Union[SDImage, str],
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.75,
    seed: int = -1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    clip_skip: int = -1
) -> List[SDImage]
```

`init_image` accepts either an `SDImage` or a filesystem path; output dimensions are taken from the init image.

### `SDContext`

Persistent generation context. Load the model once, generate many times.

```python
from inferna.sd import SDContext, SDContextParams, SampleMethod, Scheduler

params = SDContextParams()
params.model_path = "models/sd_xl_turbo_1.0.q8_0.gguf"
params.n_threads = 4

with SDContext(params) as ctx:
    images = ctx.generate(
        prompt="a beautiful landscape",
        negative_prompt="blurry, ugly",
        width=512, height=512,
        sample_steps=4, cfg_scale=1.0,
        sample_method=SampleMethod.EULER,  # or COUNT for auto-detect
        scheduler=Scheduler.DISCRETE,
        hires_fix=False,
    )
```

```python
def generate(
    self,
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    batch_count: int = 1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: Optional[SampleMethod] = None,   # None = auto-detect
    scheduler: Optional[Scheduler] = None,          # None = auto-detect
    init_image: Optional[SDImage] = None,
    mask_image: Optional[SDImage] = None,
    control_image: Optional[SDImage] = None,
    control_strength: float = 1.0,
    strength: float = 0.75,
    clip_skip: int = -1,
    eta: float = float("inf"),
    slg_scale: float = 0.0,
    flow_shift: float = float("inf"),
    vae_tiling: bool = False,
    vae_tile_size: Optional[Tuple[int, int]] = None,   # (width, height) px; None = 256
    vae_tile_overlap: Optional[float] = None,          # None = 0.5
    hires_fix: bool = False,
    hires_scale: float = 2.0,
) -> List[SDImage]
```

`generate` takes no model-path or offload arguments; those belong to `SDContextParams`.

**Properties:**

- `is_valid` (bool): Context loaded successfully.

- `supports_image_generation` (bool): Model can run `generate()` (false for video-only models).

- `supports_video_generation` (bool): Model can run `generate_video()`.

**Methods:**

- `generate(**kwargs) -> List[SDImage]`: Text/img2img/inpaint/ControlNet generation.

- `generate_with_params(params: SDImageGenParams) -> List[SDImage]`: Low-level entry point taking a fully populated params object. Needed for advanced features (LoRAs, reference images, Photo Maker, hires-fix model upscalers, full cache configuration).

- `generate_video(**kwargs) -> List[SDImage]`: Video frame generation (requires video-capable model). Kwargs: `prompt`, `negative_prompt`, `width`, `height`, `seed`, `video_frames=16`, `sample_steps`, `cfg_scale`, `sample_method`, `scheduler`, `init_image`, `end_image`, `strength`, `clip_skip`, `eta`, `moe_boundary=0.875`, `vace_strength=1.0`, `fps=-1`, `loras`, `flow_shift`.

- `get_default_sample_method() -> SampleMethod`: Model's preferred sampler.

- `get_default_scheduler(sample_method=None) -> Scheduler`: Model's preferred scheduler.

- `cancel(mode=CancelMode.ALL)`: Stop a generation; see `CancelMode`.

- `set_progress_callback(cb)`, `set_log_callback(cb)`: Per-context versions of the module-level callbacks. They receive events only for generations on this context. None clears them.

- `set_generation_progress_callback(cb)`: Per-context; `cb` receives `SDGenerationProgress(stage, detail, unit, sample_pass, completed, total)`. It reports the stage (sampling, hires, VAE decode). `total == 0` means unknown.

`SDContext` raises `RuntimeError` when a second thread calls it during a native call.

### `SDContextParams`

Configuration for model loading.

```python
params = SDContextParams()
params.model_path = "model.gguf"          # Main model
params.vae_path = "vae.safetensors"       # Optional VAE
params.taesd_path = "taesd.safetensors"   # Optional TAESD (fast previews)
params.clip_l_path = "clip_l.safetensors" # Optional CLIP-L (SDXL/SD3)
params.clip_g_path = "clip_g.safetensors" # Optional CLIP-G (SDXL/SD3)
params.t5xxl_path = "t5xxl.safetensors"   # Optional T5-XXL (SD3/FLUX)
params.control_net_path = "cn.safetensors" # Optional ControlNet
params.n_threads = 4
params.diffusion_flash_attn = False
params.apply_cpu_offload(offload_params=True, clip_on_cpu=True, vae_on_cpu=True)  # Low-VRAM mode
params.wtype = SDType.COUNT               # COUNT = auto-detect
params.rng_type = RngType.CUDA
```

### `SDImage`

Image wrapper with numpy and PIL integration.

```python
from inferna.sd import SDImage
import numpy as np

arr = np.zeros((512, 512, 3), dtype=np.uint8)
img = SDImage.from_numpy(arr)

print(img.width, img.height, img.channels)

arr = img.to_numpy()       # (H, W, C) uint8
buf = img.data             # copy as a uint8 memoryview, shape (H, W, C); no numpy needed
pil_img = img.to_pil()     # requires Pillow

img.save("output.png")
img = SDImage.load("input.png")
```

`SDImage.from_numpy` accepts 2-D or 3-D uint8-range integer arrays. It rejects float arrays and out-of-range values.

### `SDImageGenParams`

Full generation parameters; pass to `SDContext.generate_with_params()`. The `text_to_image()` convenience function only exposes a subset; use this class for LoRAs, reference images, Photo Maker, full cache control, hires-fix model upscalers, etc.

```python
from inferna.sd import SDImageGenParams, SDImage, HiresUpscaler

params = SDImageGenParams()
params.prompt = "a cute cat"
params.negative_prompt = "ugly, blurry"
params.width = 512
params.height = 512
params.seed = 42
params.batch_count = 1
params.strength = 0.75           # For img2img
params.clip_skip = -1

# VAE tiling
params.vae_tiling_enabled = True
params.vae_tile_size = (512, 512)  # pixels; 0 uses 256
params.vae_tile_overlap = 0.5

# Cache acceleration (legacy easycache_* aliases also available)
params.cache_mode = 1            # 0=disabled, 1=easycache, 2=ucache, 3=dbcache, 4=taylorseer, 5=cache_dit
params.cache_threshold = 0.1
params.cache_range = (0.0, 1.0)

# Hires-fix two-pass generation
params.set_hires_fix(
    enabled=True,
    upscaler=HiresUpscaler.LATENT,   # or LANCZOS, NEAREST, MODEL, ...
    scale=2.0,
    denoising_strength=0.7,
)
# ...individual setters also work:
# params.hires_enabled = True
# params.hires_target_size = (1024, 1024)
# params.hires_model_path = "/path/to/upscaler.gguf"  # required for HiresUpscaler.MODEL

# img2img / inpaint / ControlNet
params.set_init_image(SDImage.load("input.png"))
params.set_mask_image(SDImage.load("mask.png"))
params.set_control_image(control_img, strength=0.8)

# LoRAs and reference images
params.set_loras([{"path": "lora.safetensors", "multiplier": 0.8}])
params.set_ref_images([ref_img1, ref_img2])

# Sample params (delegated to nested SDSampleParams)
sample = params.sample_params
sample.sample_steps = 20
sample.cfg_scale = 7.0
sample.sample_method = SampleMethod.COUNT
sample.scheduler = Scheduler.COUNT
```

See `docs/stable_diffusion.md` for the full property catalog (Photo Maker, ControlNet refs, full cache configuration, all hires-fix fields).

### `SDSampleParams`

Sampling configuration. Usually accessed as `gen_params.sample_params` rather than instantiated directly.

```python
from inferna.sd import SDSampleParams, SampleMethod, Scheduler

params = SDSampleParams()
params.sample_method = SampleMethod.COUNT
params.scheduler = Scheduler.COUNT
params.sample_steps = 20
params.cfg_scale = 7.0
params.eta = float('inf')        # inf = method-specific default
params.slg_scale = 0.0           # Skip layer guidance
params.flow_shift = float('inf') # Flow shift (SD3.x / Wan)
```

### `Upscaler`

ESRGAN-based image upscaling.

```python
from inferna.sd import Upscaler, SDImage

upscaler = Upscaler(
    "models/esrgan-x4.bin",
    n_threads=4,
    offload_to_cpu=False,
    direct=False,         # direct convolution
    tile_size=0,          # 0 = default
)

print(f"Factor: {upscaler.upscale_factor}x")

img = SDImage.load("input.png")
upscaled = upscaler.upscale(img)               # use model's native factor
upscaled = upscaler.upscale(img, factor=2)     # or override
upscaled.save("upscaled.png")
```

`Upscaler` is also usable as a context manager (`with Upscaler(...) as up:`). Construction and `upscale` release the GIL. A concurrent call from a second thread raises `RuntimeError`.

### `convert_model()`

Convert models between formats / quantize.

```python
from inferna.sd import convert_model, SDType

convert_model(
    input_path="sd-v1-5.safetensors",
    output_path="sd-v1-5-q4_0.gguf",
    output_type=SDType.Q4_0,
    vae_path="vae-ft-mse.safetensors",   # optional
    tensor_type_rules=None,              # optional per-tensor type rules
    convert_name=False,                  # convert tensor names
)
```

Raises `FileNotFoundError` if an input is missing, `RuntimeError` on conversion failure. Keyword-only `clip_l_path`, `clip_g_path`, `t5xxl_path`, `diffusion_model_path` and `n_threads` merge separate component files; see [stable_diffusion.md](stable_diffusion.md#model-conversion), which also covers the imatrix functions.

### `canny_preprocess()`

Canny edge detection for ControlNet conditioning. Modifies the image in place.

```python
from inferna.sd import SDImage, canny_preprocess

img = SDImage.load("photo.png")
success = canny_preprocess(
    img,
    high_threshold=0.8,
    low_threshold=0.1,
    weak=0.5,
    strong=1.0,
    inverse=False,
)
```

### Callbacks

```python
from inferna.sd import (
    set_log_callback,
    set_progress_callback,
    set_preview_callback,
    PreviewMode,
)

# Logging: callback receives (LogLevel, str)
def log_cb(level, text):
    print(f'[{level.name}] {text}', end='')
set_log_callback(log_cb)

# Progress: callback receives (step, total_steps, time_seconds)
def progress_cb(step, steps, time_s):
    pct = (step / steps) * 100 if steps > 0 else 0
    print(f'Step {step}/{steps} ({pct:.1f}%) - {time_s:.2f}s')
set_progress_callback(progress_cb)

# Preview: callback receives (step, frames: List[SDImage], is_noisy: bool)
def preview_cb(step, frames, is_noisy):
    for i, frame in enumerate(frames):
        frame.save(f"preview_{step}_{i}.png")
set_preview_callback(
    preview_cb,
    mode=PreviewMode.TAE,
    interval=5,
    denoised=True,
    noisy=False,
)

# Pass None to clear any of them.
set_log_callback(None)
set_progress_callback(None)
set_preview_callback(None)
```

sd's progress and log hooks are process-wide. Each event goes to the context generating on the calling thread (`SDContext.set_progress_callback` / `set_log_callback`), else to the module-level callback. A hook is installed only while some callback is set; an installed hook replaces sd's console progress bar and log output.

### Enums

**`SampleMethod`**

- `EULER`, `EULER_A`, `HEUN`, `DPM2`, `DPMPP2S_A`, `DPMPP2M`, `DPMPP2Mv2`

- `IPNDM`, `IPNDM_V`, `LCM`, `DDIM_TRAILING`, `TCD`

- `RES_MULTISTEP`, `RES_2S`, `ER_SDE`, `EULER_CFG_PP`, `EULER_A_CFG_PP`, `EULER_GE`, `DPMPP2M_SDE`, `DPMPP2M_SDE_BT`, `LMS`

- `COUNT` (auto-detect sentinel)

**`Scheduler`**

- `DISCRETE`, `KARRAS`, `EXPONENTIAL`, `AYS`, `GITS`

- `SGM_UNIFORM`, `SIMPLE`, `SMOOTHSTEP`, `KL_OPTIMAL`, `LCM`, `BONG_TANGENT`, `LTX2`, `LOGIT_NORMAL`, `FLUX2`, `FLUX`, `BETA`, `LLADA_IMAGE`

- `COUNT` (auto-detect sentinel)

**`Prediction`**

- `EPS`, `V`, `EDM_V`, `FLOW` (SD3), `FLUX_FLOW`, `SEFI_FLOW`, `MINIT2I_FLOW`, `SENSENOVA_U1_FLOW`, `FLUX3_FLOW`, `H3_AV_FLOW`, `MING_IMAGE_FLOW`

- `COUNT` (auto-detect sentinel)

**`SDType`**: Data types for model weights / quantization

- `F64`, `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`

- `I8`, `I16`, `I32`, `I64`

- `Q1_0`, `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`

- `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`

- `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`

- `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`

- `COUNT` (keep the weights' stored types)

**`RngType`**: `STD_DEFAULT`, `CUDA`, `CPU`

**`LogLevel`**: `DEBUG`, `VERBOSE`, `INFO`, `WARN`, `ERROR`

**`PreviewMode`**: `NONE`, `PROJ`, `TAE`, `VAE`

**`LoraApplyMode`**: `AUTO`, `IMMEDIATELY`, `AT_RUNTIME`

**`VaeFormat`**: `AUTO`, `FLUX`, `SD3`, `FLUX2`, `WAN`, `COUNT`; for `SDContextParams.vae_format`

**`CancelMode`**: for `SDContext.cancel(mode)`

- `ALL`: stop as soon as possible

- `NEW_LATENTS`: finish the current sample, skip the remaining batch latents, return what is done

- `RESET`: clear a pending cancellation request

**`HiresUpscaler`**: hires-fix upscaler modes

- `NONE`

- `LATENT`, `LATENT_NEAREST`, `LATENT_NEAREST_EXACT`, `LATENT_ANTIALIASED`, `LATENT_BICUBIC`, `LATENT_BICUBIC_ANTIALIASED`

- `LANCZOS`, `NEAREST`

- `MODEL` (external upscaler model; set `hires_model_path`)

### Utility Functions

```python
from inferna.sd import (
    get_num_cores,
    get_system_info,
    type_name,
    sample_method_name,
    scheduler_name,
    ggml_backend_load_all,
)

ggml_backend_load_all()  # call before get_system_info() so GPU backends register
print(f"CPU cores: {get_num_cores()}")
print(get_system_info())

print(type_name(SDType.Q4_0))                  # "q4_0"
print(sample_method_name(SampleMethod.EULER))  # "euler"
print(scheduler_name(Scheduler.KARRAS))        # "karras"
```

Each enum also has `<enum>_from_str()`, the inverse of `<enum>_name()`; see [stable_diffusion.md](stable_diffusion.md#utility-functions).

### CLI Tool

```bash
# txt2img (alias: generate)
python -m inferna.sd txt2img \
    --model models/sd_xl_turbo_1.0.q8_0.gguf \
    --prompt "a beautiful sunset" \
    --output sunset.png \
    --steps 4 --cfg-scale 1.0

# img2img / inpaint / ControlNet / video
python -m inferna.sd img2img --model M --init-img INPUT --prompt "..." --output OUT
python -m inferna.sd inpaint --model M --init-img INPUT --mask MASK --prompt "..." --output OUT
python -m inferna.sd controlnet --model M --control-net CN --control-image C --prompt "..." --output OUT
python -m inferna.sd video --model M --prompt "..." --init-img START --end-img END --output frames/

# Upscale image
python -m inferna.sd upscale \
    --model models/esrgan-x4.bin \
    --input image.png \
    --output image_4x.png

# Convert model
python -m inferna.sd convert \
    --input sd-v1-5.safetensors \
    --output sd-v1-5-q4_0.gguf \
    --type q4_0

# Show system info
python -m inferna.sd info
```

### Supported Models

- **SD 1.x/2.x**: Standard Stable Diffusion models

- **SDXL/SDXL Turbo**: Stable Diffusion XL (use cfg_scale=1.0, steps=1-4 for Turbo)

- **SD3/SD3.5**: Stable Diffusion 3.x

- **FLUX**: FLUX.1 models (dev, schnell)

- **Wan/CogVideoX**: Video generation models (use `generate_video()`)

- **LoRA**: Low-rank adaptation files

- **ControlNet**: Conditional generation with control images

- **ESRGAN**: Image upscaling models

---

## Package Layout and Threading

**One extension.** `inferna._native` holds the `llama`, `whisper`, `sd` and `core` submodules. Import from the public modules instead: `inferna.llama.llama_cpp`, `inferna.whisper`, `inferna.sd`, `inferna.core`.

- ggml is linked once, so llama, whisper and sd share one backend registry and one log state.

- `llama_log_set` and `whisper_log_set` both set ggml's single log callback.

- A build with `WITH_WHISPER=0` or `WITH_STABLEDIFFUSION=0` raises `ImportError` naming the flag on import of that module.

**Typing.** The package ships `.pyi` stubs for `inferna._native`, generated by nanobind's stubgen, and `py.typed`.

**Free-threaded CPython.** 3.14t and 3.15t are supported. Importing inferna keeps the GIL disabled. Contexts on one `LlamaModel` decode in parallel on separate threads. Use each whisper and sd object from one thread at a time: their `close()` and scalar getters are not yet guarded against a call running on another thread.

**Concurrent use raises.** These objects raise `RuntimeError` when a second thread, or a callback such as a custom sampler's `apply()`, calls one during a native call:

- `LlamaContext`, `LlamaSampler`, `LlamaBatch`, `LlamaBatchExt`

- the `Mtmd*` objects

- sd's `SDContext` and `Upscaler`

- `core.Session`, `core.Embedder`, `core.Transcriber`, `LLM`, `inferna.embedder.Embedder`

Share a model across threads; give each thread its own context or session.

---

## Error Handling

All inferna functions raise appropriate Python exceptions:

```python
from inferna import complete, LLM

try:
    response = complete("Hello", model_path="nonexistent.gguf")
except FileNotFoundError:
    print("Model file not found")
except RuntimeError as e:
    print(f"Runtime error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")

# LLM with error handling
try:
    gen = LLM("models/llama.gguf")
    response = gen("What is Python?")
except Exception as e:
    print(f"Generation failed: {e}")
```

Specific exceptions:

- `inferna.core.TemplateError` (a `RuntimeError` subclass): a chat template failed to render. `apply_chat_template` raises `ValueError` for malformed messages.

- `RuntimeError` ("in use"): a second thread called an object during a native call. See [Package Layout and Threading](#package-layout-and-threading).

- `ValueError` / `IndexError`: low-level calls raise where llama.cpp would abort. Examples: a batch over `n_batch`, a token id outside the vocabulary, a `seq_id` outside `[0, n_seq_max)`.

- `NotImplementedError`: `LLM.__call__` with `stream=True` and `logprobs`.

---

## Type Hints

All functions include type hints. The native modules ship `.pyi` stubs and the package ships `py.typed`, so mypy reads them.

```python
from typing import List, Dict, Optional, Iterator, Callable, Tuple
from inferna import (
    complete,          # Response | Iterator[str]
    chat,              # Response | Iterator[str]
    LLM,               # class
    GenerationConfig,  # @dataclass
)
```

---

## Performance Tips

### 1. Model Reuse

```python
# BAD: Reloads model each time (slow)
for prompt in prompts:
    response = complete(prompt, model_path="model.gguf")

# GOOD: Reuses loaded model (fast)
gen = LLM("model.gguf")
for prompt in prompts:
    response = gen(prompt)
```

### 2. Batch Processing

```python
from inferna import batch_generate, GenerationConfig

# BAD: Sequential processing
responses = [complete(p, model_path="model.gguf") for p in prompts]

# GOOD: one decode for all prompts
prompts = ["What is 2+2?", "What is 3+3?", "What is 4+4?"]
responses = batch_generate(
    prompts,
    model_path="model.gguf",
    n_seq_max=8,  # Max parallel sequences
    config=GenerationConfig(max_tokens=50, temperature=0.7)
)
```

### 3. GPU Offloading

```python
# Estimate optimal layers
from inferna import estimate_gpu_layers

estimate = estimate_gpu_layers("model.gguf", gpu_memory_mb=8000)

# Use recommended settings
config = GenerationConfig(n_gpu_layers=estimate.layers)
gen = LLM("model.gguf", config=config)
```

### 4. Context Sizing

```python
# Auto-size context (recommended)
config = GenerationConfig(n_ctx=None, max_tokens=200)

# Manual sizing (for control)
config = GenerationConfig(n_ctx=2048, max_tokens=200)
```

### 5. Streaming for Long Outputs

```python
# Non-streaming: waits for complete response
response = complete("Write a long essay", model_path="model.gguf", max_tokens=2000)

# Streaming: see output as it generates
for chunk in complete("Write a long essay", model_path="model.gguf",
                     max_tokens=2000, stream=True):
    print(chunk, end="", flush=True)
```

---

## Version Compatibility

- **Python**: >=3.12

- **llama.cpp**: b12977

- **Platform**: macOS, Linux, Windows

---

## See Also

- [User Guide](user_guide.md) - Comprehensive usage guide

- [Cookbook](cookbook.md) - Practical recipes and patterns

- [Changelog](https://github.com/shakfu/inferna/blob/main/CHANGELOG.md) - Release history

- [llama.cpp Documentation](https://github.com/ggml-org/llama.cpp)

---

**Last Updated**: 2026-12-01 **Inferna Version**: 1.0.0a0
