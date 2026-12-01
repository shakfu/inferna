# Practical Examples

Complete, runnable examples for common use cases. All examples assume you have a model at `models/Llama-3.2-1B-Instruct-Q8_0.gguf` (run `make download` to get it).

## Text Generation

### Simple Question Answering

```python
#!/usr/bin/env python3
"""Simple Q&A with inferna."""

from inferna import complete

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

def ask(question: str) -> str:
    return complete(
        f"Question: {question}\nAnswer:",
        model_path=MODEL,
        temperature=0.3,
        max_tokens=200
    )

if __name__ == "__main__":
    print(ask("What is the capital of France?"))
    # Expected: Paris is the capital of France...
```

### Streaming Output

```python
#!/usr/bin/env python3
"""Streaming text generation."""

from inferna import LLM, GenerationConfig

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

def stream_response(prompt: str):
    llm = LLM(MODEL)
    config = GenerationConfig(temperature=0.7, max_tokens=200)

    print("Response: ", end="", flush=True)
    for chunk in llm(prompt, config=config, stream=True):
        print(chunk, end="", flush=True)
    print()

if __name__ == "__main__":
    stream_response("Write a haiku about programming:")
```

### Batch Processing

```python
#!/usr/bin/env python3
"""Process multiple prompts efficiently."""

from inferna import batch_generate, GenerationConfig

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

def batch_qa(questions: list) -> list:
    prompts = [f"Q: {q}\nA:" for q in questions]
    config = GenerationConfig(temperature=0.3, max_tokens=50)

    return batch_generate(
        prompts,
        model_path=MODEL,
        config=config,
        n_seq_max=4  # Process 4 in parallel
    )

if __name__ == "__main__":
    questions = [
        "What is 2+2?",
        "What color is the sky?",
        "Who wrote Hamlet?",
        "What is H2O?"
    ]

    answers = batch_qa(questions)
    for q, a in zip(questions, answers):
        print(f"Q: {q}")
        print(f"A: {a.text.strip()}\n")
```

## Chat Applications

### Simple Chatbot

```python
#!/usr/bin/env python3
"""Interactive chatbot."""

from inferna import LLM, GenerationConfig

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

class Chatbot:
    def __init__(self, system_prompt: str = "You are a helpful assistant."):
        self.llm = LLM(MODEL)
        self.config = GenerationConfig(temperature=0.7, max_tokens=200)
        self.history = [{"role": "system", "content": system_prompt}]

    def chat(self, message: str) -> str:
        self.history.append({"role": "user", "content": message})
        # LLM.chat renders the model's chat template.
        response = self.llm.chat(self.history, config=self.config).text
        self.history.append({"role": "assistant", "content": response})
        return response

if __name__ == "__main__":
    bot = Chatbot("You are a Python expert. Give concise answers.")

    print("Chatbot ready. Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break
        response = bot.chat(user_input)
        print(f"Bot: {response}\n")
```

## Server Examples

### FastAPI Server

```python
#!/usr/bin/env python3
"""FastAPI server for text generation."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from inferna import AsyncLLM, GenerationConfig

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

app = FastAPI(title="Inferna API")
llm = AsyncLLM(MODEL)  # runs generation off the event loop; serializes requests

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 200
    temperature: float = 0.7

class GenerateResponse(BaseModel):
    text: str

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    try:
        config = GenerationConfig(
            max_tokens=request.max_tokens,
            temperature=request.temperature
        )
        result = await llm(request.prompt, config=config)
        return GenerateResponse(text=result.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run with: uvicorn example_server:app --reload
```

### Client for API

```python
#!/usr/bin/env python3
"""Client for the FastAPI server."""

import requests

def generate(prompt: str, max_tokens: int = 200) -> str:
    response = requests.post(
        "http://localhost:8000/generate",
        json={"prompt": prompt, "max_tokens": max_tokens}
    )
    response.raise_for_status()
    return response.json()["text"]

if __name__ == "__main__":
    result = generate("What is machine learning?")
    print(result)
```

## Whisper Examples

### Transcribe Audio File

```python
#!/usr/bin/env python3
"""Transcribe an audio file with timestamps."""

from inferna import core
import numpy as np

def load_audio(path: str) -> np.ndarray:
    """Load audio file as 16kHz mono float32."""
    from scipy.io import wavfile
    from scipy import signal

    rate, data = wavfile.read(path)

    # Convert to mono
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    # Convert to float32
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0

    # Resample to 16kHz
    if rate != 16000:
        num_samples = int(len(data) * 16000 / rate)
        data = signal.resample(data, num_samples)

    return data.astype(np.float32)

def transcribe(audio_path: str, model_path: str) -> list:
    with core.Transcriber(model_path) as t:
        return t.transcribe(load_audio(audio_path), language="en").segments

if __name__ == "__main__":
    for seg in transcribe("audio.wav", "models/ggml-base.en.bin"):
        print(f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text.strip()}")
```

`inferna.whisper.WhisperContext` gives full control over `whisper_full` parameters. Its segment times (`full_get_segment_t0`/`t1`) are in units of 10 ms.

## Stable Diffusion Examples

### Text-to-Image

```python
#!/usr/bin/env python3
"""Generate an image from text prompt."""

from inferna.sd import text_to_image

MODEL = "models/sd_xl_turbo_1.0.q8_0.gguf"

if __name__ == "__main__":
    image = text_to_image(
        model_path=MODEL,
        prompt="a photo of a cat wearing a hat",
        negative_prompt="blurry, ugly",
        width=512,
        height=512,
        sample_steps=4,
        cfg_scale=1.0,
        seed=42
    )

    image.save("cat_with_hat.png")
    print("Saved: cat_with_hat.png")
```

### Batch Image Generation

```python
#!/usr/bin/env python3
"""Generate multiple images with model reuse."""

from inferna.sd import SDContext, SDContextParams

MODEL = "models/sd_xl_turbo_1.0.q8_0.gguf"

PROMPTS = [
    "a sunset over mountains",
    "a futuristic city at night",
    "a peaceful forest stream",
]

if __name__ == "__main__":
    params = SDContextParams()
    params.model_path = MODEL

    with SDContext(params) as ctx:
        for i, prompt in enumerate(PROMPTS):
            images = ctx.generate(
                prompt=prompt,
                sample_steps=4,
                cfg_scale=1.0
            )
            filename = f"image_{i}.png"
            images[0].save(filename)
            print(f"Saved: {filename}")
```

## Utility Examples

### Memory Estimation

```python
#!/usr/bin/env python3
"""Estimate memory requirements before loading a model."""

from inferna import estimate_gpu_layers

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

if __name__ == "__main__":
    # Estimate for 8 GB VRAM
    estimate = estimate_gpu_layers(
        model_path=MODEL,
        gpu_memory_mb=8000,
        ctx_size=2048
    )

    print(f"Model: {MODEL}")
    print(f"Recommended GPU layers: {estimate.layers}")
    print(f"Estimated VRAM: {estimate.vram / 1024 / 1024:.0f} MB")
```

### Model Information

```python
#!/usr/bin/env python3
"""Display model metadata."""

from inferna.llama.llama_cpp import LlamaModel, LlamaModelParams

MODEL = "models/Llama-3.2-1B-Instruct-Q8_0.gguf"

if __name__ == "__main__":
    params = LlamaModelParams()
    model = LlamaModel(MODEL, params)

    print(f"Model: {MODEL}")
    print(f"Parameters: {model.n_params / 1e9:.2f}B")
    print(f"Layers: {model.n_layer}")
    print(f"Embedding dim: {model.n_embd}")
    print(f"Vocabulary size: {model.n_vocab}")
```

## More Examples

Runnable scripts in [`tests/examples/`](https://github.com/shakfu/inferna/tree/main/tests/examples):

- `json_schema_example.py`: JSON-schema-constrained output

- `speculative_example.py`: speculative decoding

- `multimodal_example.py`: image input with mtmd

- `ngram_cache_example.py`: n-gram cache

- `gguf_example.py`: GGUF metadata

- `download_example.py`: model download

- `progress_callback_example.py`: model-load progress callback

- `sd_example.py`, `sd_advanced_example.py`: Stable Diffusion

- `server_example.py`, `server_simple.py`: `LlamaServer` launcher for upstream `llama-server`

## Running the Examples

Save any example to a file and run:

```bash
python example.py
```

For server examples:

```bash
# Install dependencies
pip install fastapi uvicorn

# Run server
uvicorn example_server:app --reload

# In another terminal, run client
python example_client.py
```
