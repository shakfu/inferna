# Inferna Cookbook

Common patterns and recipes for using inferna.

## Table of Contents

1. [Text Generation Patterns](#text-generation-patterns)

2. [Chat Applications](#chat-applications)

3. [Structured Output](#structured-output)

4. [Performance Patterns](#performance-patterns)

5. [Integration Patterns](#integration-patterns)

6. [Error Handling](#error-handling)

`LLM` calls return a `Response`. It prints like a string. Use `.text` for the `str`.

## Text Generation Patterns

### Simple Question Answering

```python
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")
config = GenerationConfig(
    temperature=0.3,  # Low for factual responses
    max_tokens=200
)

def ask_question(question: str) -> str:
    prompt = f"Question: {question}\nAnswer:"
    return gen(prompt, config=config).text

print(ask_question("What is Python?"))
print(ask_question("Who invented the telephone?"))
```

### Creative Writing

```python
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")
config = GenerationConfig(
    temperature=0.9,  # High for creativity
    top_p=0.95,
    max_tokens=500
)

def write_story(theme: str) -> str:
    prompt = f"Write a short story about {theme}:"
    return gen(prompt, config=config).text

print(write_story("a robot learning to paint"))
```

### Code Generation

````python
from inferna import LLM, GenerationConfig

gen = LLM("models/codellama.gguf")  # Use a code model
config = GenerationConfig(
    temperature=0.2,  # Low for correct syntax
    max_tokens=300,
    stop_sequences=["```"]  # Stop at the closing code fence
)

def generate_code(task: str, language: str = "python") -> str:
    prompt = f"Write a {language} function to {task}:\n\n```{language}\n"
    return gen(prompt, config=config).text

print(generate_code("calculate fibonacci numbers", "python"))
````

### Summarization

```python
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")
config = GenerationConfig(temperature=0.3, max_tokens=150)

def summarize(text: str, max_words: int = 50) -> str:
    prompt = f"Summarize the following text in {max_words} words or less:\n\n{text}\n\nSummary:"
    return gen(prompt, config=config).text

long_text = """[Your long text here...]"""
print(summarize(long_text))
```

## Chat Applications

### Simple Chatbot

`LLM.chat` renders the model's chat template from the message list.

```python
from inferna import LLM, GenerationConfig

class SimpleChatbot:
    def __init__(self, model_path: str, system_prompt: str = "You are a helpful assistant."):
        self.gen = LLM(model_path)
        self.config = GenerationConfig(temperature=0.7, max_tokens=200)
        self.history = [{"role": "system", "content": system_prompt}]

    def chat(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})
        reply = self.gen.chat(self.history, config=self.config).text
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def clear_history(self):
        self.history = self.history[:1]  # keep the system prompt

bot = SimpleChatbot("models/llama.gguf", system_prompt="You are a Python expert.")
print(bot.chat("What is a decorator?"))
print(bot.chat("Can you show an example?"))
```

Each turn resends the history. The prompt cache reuses the KV of the shared prefix, so only the new turn is decoded. See [Context Caching](context_caching.md).

For templates with a thinking mode (Qwen3, for example), pass `enable_thinking=False` to `chat()` to suppress reasoning output.

### Streaming Chatbot

```python
from inferna import LLM, GenerationConfig

class StreamingChatbot:
    def __init__(self, model_path: str):
        self.gen = LLM(model_path)
        self.config = GenerationConfig(temperature=0.7, max_tokens=300)

    def chat_stream(self, message: str):
        """Yield response chunks as they are generated."""
        messages = [{"role": "user", "content": message}]
        yield from self.gen.chat(messages, config=self.config, stream=True)

bot = StreamingChatbot("models/llama.gguf")

print("User: Tell me about Python")
print("Bot: ", end="")
for chunk in bot.chat_stream("Tell me about Python"):
    print(chunk, end="", flush=True)
print()
```

## Structured Output

### JSON Generation

`response_format={"type": "json_object"}` constrains the output to valid JSON. `Response.parsed` holds the parsed value, or `None` if `max_tokens` cut it off.

```python
import json
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")
config = GenerationConfig(temperature=0.3, max_tokens=200)

def generate_json(prompt: str):
    r = gen(f"{prompt}\nRespond with JSON only.", config=config,
            response_format={"type": "json_object"})
    return r.parsed

result = generate_json("Create a person with name, age, and occupation")
print(json.dumps(result, indent=2))
```

### Constrained Generation with JSON Schema

```python
from inferna import LLM, GenerationConfig

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "email": {"type": "string"},
    },
    "required": ["name", "age", "email"],
}

gen = LLM("models/llama.gguf")
r = gen(
    "Invent a user profile.",
    config=GenerationConfig(max_tokens=200),
    response_format={"type": "json_schema", "schema": schema},
)
print(r.parsed)  # {"name": ..., "age": ..., "email": ...}
```

`response_format` also accepts a pydantic `BaseModel` subclass. To get the GBNF grammar itself, use `inferna.llama.llama_cpp.json_schema_to_grammar(schema)`.

### List Generation

```python
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")
config = GenerationConfig(temperature=0.5, max_tokens=200)

def generate_list(topic: str, count: int = 5) -> list:
    prompt = f"List {count} {topic} (one per line):\n\n1."
    text = "1." + gen(prompt, config=config).text

    items = []
    for line in text.split("\n"):
        line = line.strip()
        if line and line[0].isdigit() and "." in line:
            items.append(line.split(".", 1)[1].strip())
    return items[:count]

print(generate_list("major cities in Europe", 5))
```

## Performance Patterns

### Batch Processing with Progress

```python
from tqdm import tqdm
from inferna import batch_generate, GenerationConfig

def process_batch_with_progress(prompts: list, model_path: str) -> list:
    config = GenerationConfig(max_tokens=50, temperature=0.7)
    chunk_size = 10
    chunks = [prompts[i:i + chunk_size] for i in range(0, len(prompts), chunk_size)]

    results = []
    for chunk in tqdm(chunks, desc="Processing batches"):
        results.extend(r.text for r in batch_generate(chunk, model_path=model_path, config=config))
    return results

prompts = [f"What is {i}+{i}?" for i in range(100)]
results = process_batch_with_progress(prompts, "models/llama.gguf")
```

`batch_generate` loads the model on each call. For repeated batches, create one `BatchGenerator` and reuse it.

### Parallel Generation with Threading

Load the model once. Give each thread its own `core.Session`. See [Threading](threading.md).

```python
import concurrent.futures
import threading
from inferna import core
from inferna.utils.platform import resolve_n_threads

def generate_parallel(prompts: list, model_path: str, max_workers: int = 4) -> list:
    model = core.Model(model_path)
    n_threads = resolve_n_threads(share=max_workers)
    local = threading.local()

    def process_prompt(prompt: str) -> str:
        if not hasattr(local, "session"):
            local.session = core.Session(model, n_ctx=2048, n_threads=n_threads, n_threads_batch=n_threads)
        return local.session.generate(prompt, max_tokens=100).text

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(process_prompt, prompts))

prompts = ["Question 1", "Question 2", "Question 3", "Question 4"]
results = generate_parallel(prompts, "models/llama.gguf", max_workers=2)
```

### Memory-Efficient Generation

```python
from inferna import LLM, GenerationConfig, estimate_gpu_layers

def create_memory_efficient_generator(model_path: str, gpu_memory_mb: int) -> LLM:
    """Offload as many layers as fit in gpu_memory_mb."""
    n_ctx = 2048
    estimate = estimate_gpu_layers(model_path, gpu_memory_mb=gpu_memory_mb, ctx_size=n_ctx)
    if estimate.layers == 0:
        n_ctx = 1024  # CPU only: use a smaller context

    config = GenerationConfig(n_ctx=n_ctx, n_batch=512, n_gpu_layers=estimate.layers)
    return LLM(model_path, config=config)
```

## Integration Patterns

### FastAPI Server

`AsyncLLM` runs generation off the event loop and serializes concurrent requests.

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from inferna import AsyncLLM, GenerationConfig

app = FastAPI()
generator = AsyncLLM("models/llama.gguf")

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 200
    temperature: float = 0.7

class GenerateResponse(BaseModel):
    text: str

@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    try:
        config = GenerationConfig(max_tokens=request.max_tokens, temperature=request.temperature)
        result = await generator(request.prompt, config=config)
        return GenerateResponse(text=result.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run with: uvicorn server:app --reload
```

### Flask Streaming Server

Flask serves requests on several threads. Each thread needs its own `Session`; one `core.Model` holds the weights.

```python
import json
import threading
from flask import Flask, request, Response, stream_with_context
from inferna import core

app = Flask(__name__)
model = core.Model("models/llama.gguf")
_local = threading.local()

def get_session() -> core.Session:
    if not hasattr(_local, "session"):
        _local.session = core.Session(model, n_ctx=4096)
    return _local.session

@app.route("/generate-stream", methods=["POST"])
def generate_stream():
    data = request.json
    prompt = data.get("prompt", "")
    opts = core.SamplerOptions()
    opts.temperature = data.get("temperature", 0.7)
    max_tokens = data.get("max_tokens", 200)

    def generate():
        with get_session().stream(prompt, opts, max_tokens=max_tokens) as ts:
            for chunk in ts:
                yield f"data: {json.dumps({'text': chunk})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

# Run with: flask run
```

Closing the stream, for example on client disconnect, cancels generation.

### Gradio Interface

```python
import gradio as gr
from inferna import LLM, GenerationConfig

generator = LLM("models/llama.gguf")

def generate_response(prompt, temperature, max_tokens):
    config = GenerationConfig(temperature=temperature, max_tokens=int(max_tokens))
    return generator(prompt, config=config).text

interface = gr.Interface(
    fn=generate_response,
    inputs=[
        gr.Textbox(label="Prompt", lines=5),
        gr.Slider(0, 1, value=0.7, label="Temperature"),
        gr.Slider(50, 500, value=200, step=50, label="Max Tokens"),
    ],
    outputs=gr.Textbox(label="Response", lines=10),
    title="Inferna Text Generator",
)

interface.launch()
```

Gradio runs one call per event at a time by default (`concurrency_limit=1`; see [Gradio queuing](https://gradio.app/guides/queuing)). Raising it requires one `Session` per worker, as in the Flask recipe.

## Error Handling

### Robust Generation with Retries

```python
import time
from inferna import LLM, GenerationConfig

def generate_with_retry(gen: LLM, prompt: str, config: GenerationConfig, max_retries: int = 3) -> str:
    """Generate with exponential backoff retry."""
    for attempt in range(max_retries):
        try:
            return gen(prompt, config=config).text
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait_time = 2 ** attempt
            print(f"Error: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)

gen = LLM("models/llama.gguf")
config = GenerationConfig(max_tokens=100)

try:
    print(generate_with_retry(gen, "Test prompt", config))
except Exception as e:
    print(f"Failed after retries: {e}")
```

### Timeout Handling

`llm.cancel()` is safe from any thread. A timer thread enforces the deadline. The call returns the text produced so far, with `finish_reason == "cancelled"`.

```python
import threading
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")

def generate_with_timeout(prompt: str, timeout_seconds: float = 30) -> str:
    timer = threading.Timer(timeout_seconds, gen.cancel)
    timer.start()
    try:
        r = gen(prompt, config=GenerationConfig(max_tokens=200))
    finally:
        timer.cancel()
    if r.finish_reason == "cancelled":
        return r.text + " [timed out]"
    return r.text

print(generate_with_timeout("Generate a very long essay", timeout_seconds=10))
```

A `signal.alarm` handler does not work here. Generation runs in C++ without the GIL, so the handler runs only after the call returns. See [Cancelling](cancelling.md).

### Validation and Sanitization

```python
import re
from inferna import LLM, GenerationConfig

gen = LLM("models/llama.gguf")

def safe_generate(prompt: str) -> str:
    """Generate with input validation and output sanitization."""
    if not prompt or len(prompt) < 3:
        raise ValueError("Prompt too short")
    if len(prompt) > 1000:
        raise ValueError("Prompt too long")

    prompt = re.sub(r"\s+", " ", prompt.strip())  # Normalize whitespace

    config = GenerationConfig(max_tokens=200, temperature=0.7)
    response = gen(prompt, config=config).text

    response = response.strip()
    return re.sub(r"\n{3,}", "\n\n", response)  # At most 2 newlines

try:
    print(safe_generate("What is AI?"))
except ValueError as e:
    print(f"Invalid input: {e}")
```

## Tips and Tricks

### Prompt Engineering

```python
# Be specific
prompt = "Write a Python function that takes a list of integers and returns the sum"

# Use examples (few-shot)
prompt = """Q: What is 2+2?
A: 4

Q: What is 3+3?
A: 6

Q: What is 5+5?
A:"""

# Set context
prompt = "You are an expert Python programmer. Explain list comprehensions in simple terms:"
```

### Response Post-Processing

```python
def clean_response(response: str) -> str:
    """Clean up generated response."""
    response = response.strip()
    response = response.replace("</s>", "")
    response = response.replace("<|endoftext|>", "")

    # Drop a trailing incomplete sentence
    sentences = response.split(".")
    if sentences[-1] and not sentences[-1].endswith("?"):
        sentences = sentences[:-1]

    return ".".join(sentences) + "."
```

## See Also

- [User Guide](user_guide.md) - Complete API documentation

- [API Reference](api_reference.md) - Detailed API docs

- [Threading](threading.md) and [Cancelling](cancelling.md)
