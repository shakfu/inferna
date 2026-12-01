# Quickstart

Get started with inferna in under 5 minutes.

## Installation

```bash
# Clone and build
git clone https://github.com/shakfu/inferna.git
cd inferna
make

# Download a test model
make download
```

## Command Line

The fastest way to try inferna is from the command line:

```bash
# Generate text
inferna gen -m models/Llama-3.2-1B-Instruct-Q8_0.gguf -p "What is Python?" --stream

# Interactive chat
inferna chat -m models/Llama-3.2-1B-Instruct-Q8_0.gguf

# See all commands
inferna --help
```

## Your First Generation

```python
from inferna import complete

response = complete(
    "What is Python?",
    model_path="models/Llama-3.2-1B-Instruct-Q8_0.gguf"
)
print(response)
```

## Streaming Output

See tokens as they're generated:

```python
from inferna import complete

for chunk in complete(
    "Tell me a short story",
    model_path="models/Llama-3.2-1B-Instruct-Q8_0.gguf",
    stream=True
):
    print(chunk, end="", flush=True)
```

## Chat Conversations

Multi-turn chat with message history:

```python
from inferna import chat

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is machine learning?"}
]

response = chat(messages, model_path="models/Llama-3.2-1B-Instruct-Q8_0.gguf")
print(response)
```

## Reusable LLM Instance

For multiple generations, keep the model loaded:

```python
from inferna import LLM

llm = LLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf")

# Model stays loaded between calls
response1 = llm("What is 2+2?")
response2 = llm("What is the capital of France?")
response3 = llm("Explain gravity in one sentence.")
```

## Async Generation

Non-blocking generation for async applications:

```python
import asyncio
from inferna import AsyncLLM

async def main():
    async with AsyncLLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf") as llm:
        response = await llm("What is Python?")
        print(response)

        # Async streaming
        async for chunk in llm.stream("Tell me a joke"):
            print(chunk, end="", flush=True)

asyncio.run(main())
```

## Configuration Options

Customize generation behavior:

```python
from inferna import LLM, GenerationConfig

config = GenerationConfig(
    max_tokens=200,      # Maximum tokens to generate
    temperature=0.7,     # Randomness (0.0 = deterministic)
    top_p=0.95,          # Nucleus sampling
    top_k=40,            # Top-k sampling
    repeat_penalty=1.1,  # Penalize repetition
)

llm = LLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf", config=config)
response = llm("Write a haiku about programming")
```

Or pass parameters directly:

```python
from inferna import LLM

llm = LLM("models/Llama-3.2-1B-Instruct-Q8_0.gguf", temperature=0.9, max_tokens=100)
response = llm("Be creative!")
```

## Batch Processing

Process multiple prompts efficiently:

```python
from inferna import batch_generate

prompts = [
    "What is 2+2?",
    "What is 3+3?",
    "What is 4+4?"
]

responses = batch_generate(
    prompts,
    model_path="models/Llama-3.2-1B-Instruct-Q8_0.gguf"
)

for prompt, response in zip(prompts, responses):
    print(f"Q: {prompt}\nA: {response}\n")
```

## Image Generation

Generate images with Stable Diffusion:

```python
from inferna.sd import text_to_image

image = text_to_image(
    model_path="models/sd_xl_turbo_1.0.q8_0.gguf",
    prompt="a photo of a cute cat",
    width=512,
    height=512,
    sample_steps=4,
    cfg_scale=1.0
)

image.save("cat.png")
```

## Speech-to-Text

Transcribe audio with Whisper in one call. `samples` is 16 kHz mono float32 audio, in any 1-D buffer:

```python
from inferna import core

r = core.Transcriber("models/ggml-base.en.bin").transcribe(samples, language="en")
print(r.text)
for seg in r.segments:
    print(f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text}")
```

The lower-level `WhisperContext` API exposes every `whisper_full` parameter:

```python
from inferna.whisper import WhisperContext, WhisperFullParams

ctx = WhisperContext("models/ggml-base.en.bin")
params = WhisperFullParams()
params.language = "en"

# samples must be 16kHz mono float32
ctx.full(samples, params)

for i in range(ctx.full_n_segments()):
    text = ctx.full_get_segment_text(i)
    print(text)
```

## Core API

`inferna.core` exposes the C++ layer under `LLM`. One `Model` can serve several `Session`s on separate threads:

```python
from inferna import core

model = core.Model("models/Llama-3.2-1B-Instruct-Q8_0.gguf")
session = core.Session(model, n_ctx=4096)
r = session.generate("Hello", max_tokens=64, on_token=print)
print(r.text, r.finish_reason)  # finish_reason: "stop", "length" or "cancelled"
```

See [Threading](threading.md) and [Cancelling](cancelling.md).

## Next Steps

- [User Guide](user_guide.md) - Comprehensive feature documentation

- [API Reference](api_reference.md) - Complete API documentation

- [Cookbook](cookbook.md) - Practical recipes and patterns
