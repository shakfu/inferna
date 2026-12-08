# Inferna - a multimodal Python inference library

Inferna runs local text, speech, and image models from Python. It wraps three C++ inference engines behind one high-level API:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** - text generation, chat, embeddings, and text-to-speech

- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** - speech-to-text transcription and translation

- **[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** - image and video generation

The bindings use [nanobind](https://github.com/wjakob/nanobind) and build as one extension, `inferna._native`. Generation, transcription and embedding run in C++ without the GIL, and the package supports free-threaded CPython 3.14t and 3.15t. It has no required Python dependencies.

Agents, RAG, framework integrations, and the Python and embedded servers are in [cyllama](https://github.com/shakfu/cyllama).

**[Documentation](https://shakfu.github.io/inferna/)** | **[PyPI](https://pypi.org/project/inferna/)** | **[Changelog](CHANGELOG.md)**

## Relation to cyllama

Inferna started as a nanobind rewrite of sibling project [cyllama](https://github.com/shakfu/cyllama), a [Cython](https://cython.org/) wrapper of the same `.cpp` stack. Both projects are maintained. Both track llama.cpp: they pin the same llama.cpp, whisper.cpp and stable-diffusion.cpp revisions, and their version numbers follow llama.cpp's. Both share their build scaffolding and publish `cp312-abi3` wheels.

After `1.0.0a0`, inferna became the lean and modular binding and cyllama stays the batteries-included one. Previously, inferna had copied cyllama's Python layers, and each cyllama fix there had to be ported by hand. inferna now drops those layers and moves generation, sampling, chat templating and embedding into C++. A generation loop in C++ holds no shared state in Python objects, which keeps it correct under free-threading.

| | inferna | cyllama |
|---|---|---|
| **Binding layer** | nanobind | Cython |
| **High-level layer** | C++ (`inferna.core`) with a thin Python API | Python |
| **Modules** | one extension, one ggml; import rules checked by a test | one extension per wrapped library |
| **Agents, RAG, servers, integrations** | removed; use cyllama | included |
| **macOS Intel** | not supported | `cyllama`, `cyllama-vulkan` |

A release may not include every variant. Check [PyPI](https://pypi.org/project/inferna/#files) for the CPU and Metal wheels and the [GitHub releases](https://github.com/shakfu/inferna/releases) for the rest.

## Modular design

The 1.0 redesign made modularity a goal: use one engine without carrying the others.

- **Independent bindings.** `inferna.llama` wraps llama.cpp, `inferna.whisper` wraps whisper.cpp, and `inferna.sd` wraps stable-diffusion.cpp. None imports another.

- **One-way layering.** The high-level layer (`inferna.api`, `inferna.batching`, `inferna.embedder`) imports the bindings. Bindings and shared helpers never import it. `tests/test_import_direction.py` checks both rules from the AST, including imports inside functions.

- **Build-time selection.** `WITH_WHISPER=0` or `WITH_STABLEDIFFUSION=0` leaves a module out of the build. Importing it then raises `ImportError` naming the flag. A build without whisper also lacks `core.Transcriber`.

- **Load what you use.** `import inferna` imports the llama packages only, not `inferna.whisper` or `inferna.sd`.

- **One ggml.** Earlier releases built one extension per wrapped library. All three now link one copy of ggml in `inferna._native`, so they share one backend registry.

The agent, RAG, server and framework-adapter code was removed. cyllama has its own versions.

## Features

- High-level API -- `complete()`, `chat()`, and the `LLM` class

- Native core -- `inferna.core` runs generation, sampling, chat templating, embedding and transcription in C++ without the GIL

- Free-threading -- `cp314t` and `cp315t` wheels; one model shared by sessions on several threads

- Zero-copy arrays -- logits, embeddings and images return `memoryview`s that numpy and torch read without a copy

- Typed -- generated `.pyi` stubs for the extension, checked in CI

- Streaming -- token-by-token output with callbacks, iterators, or asyncio

- Batch processing -- multiple prompts in one decode, one sampler per sequence

- GPU acceleration -- Metal (macOS), CUDA (NVIDIA), ROCm (AMD), Vulkan (cross-platform), SYCL (Intel)

- Speculative decoding -- draft-model-accelerated generation

- Speech recognition -- whisper.cpp transcription and translation

- Image and video generation -- stable-diffusion.cpp image, image-edit, and video models

## Installation

### From PyPI

```sh
pip install inferna
```

This installs the CPU backend on Linux and Windows, and the Metal backend on macOS (Apple Silicon).

### GPU variants

GPU wheels are not on PyPI. Each [GitHub release](https://github.com/shakfu/inferna/releases) carries them as separate distributions, dynamically linked:

| Distribution | Backend | Platforms |
|---|---|---|
| `inferna-cuda12` | NVIDIA, CUDA 12.4 | Linux x86_64, Windows x86_64 |
| `inferna-rocm` | AMD, ROCm 7.2 (glibc >= 2.35) | Linux x86_64 |
| `inferna-sycl` | Intel, oneAPI SYCL 2025.3 | Linux x86_64 |
| `inferna-vulkan` | Vulkan | Linux x86_64, Windows x86_64 |

Download the wheel for your platform from the release and install the file:

```sh
pip install ./inferna_cuda12-<version>-cp312-abi3-<platform>.whl
```

Every variant installs the same `inferna` Python package; only the compiled backend differs. Install one at a time, since each replaces the others. Each requires the matching driver or runtime on the host.

Check the active backend:

```sh
inferna info
```

Or at runtime:

```python
from inferna._internal import build_config

print(build_config.backend_enabled("cuda"))   # True if built with CUDA
print(build_config.backend_enabled("metal"))  # True if built with Metal
print(build_config.backend())                 # full per-backend config dict
```

### Python version and wheels

For the standard (GIL) interpreter, inferna publishes only **abi3** wheels, built against the CPython stable ABI. Each wheel is tagged `cp312-abi3-<platform>` and imports on Python 3.12, 3.13, 3.14, 3.15, and later. One wheel per platform replaces one per Python version.

Free-threaded interpreters cannot load abi3 wheels. Release builds also produce `cp314t` and `cp315t` wheels for the CPU/Metal build, and `cp314t` wheels for CUDA on Linux. GitHub runners have no GPU, so a GPU backend gets free-threaded wheels only after `tests/ft` passes five times on its hardware. CUDA passed on an RTX 4060 under 3.14t; its `cp315t` wheel waits for the same run under 3.15t. Vulkan, SYCL and ROCm wheels are GIL-only until they pass.

On a free-threaded build, the llama and `inferna.core` objects raise on concurrent use. Use each whisper and stable-diffusion object from one thread at a time: their `close()` and scalar getters are not yet guarded against a call running on another thread.

Python 3.10 and 3.11 are not supported. cyllama moved to the same format in `0.3.0`; its `0.2.18` release is the last with per-version wheels for 3.10-3.14.

### Build from source with a specific backend

A source install has two phases. The sdist excludes the prebuilt `llama.cpp`, `whisper.cpp`, and `stable-diffusion.cpp` libraries (`sdist.exclude` in `pyproject.toml`), so build them first, then build the extension against them:

```sh
# 1. Clone and build the third-party deps in place.
git clone https://github.com/shakfu/inferna && cd inferna
GGML_CUDA=1 python scripts/manage.py build --all --deps-only --no-sd-examples

# 2. Build and install against the prebuilt deps.
GGML_CUDA=1 pip install . --no-build-isolation
```

`pip install inferna --no-binary inferna` does **not** work: an sdist-only install has no step that builds the deps. CI runs the same `manage.py build --deps-only` step in cibuildwheel's `before-all` hook.

A plain source build produces a version-specific extension. See [Building from source](#building-from-source) for the abi3 wheel target.

## Command-line interface

```bash
# Text generation
inferna gen -m models/llama.gguf -p "What is Python?" --stream
inferna gen -m models/llama.gguf -p "Write a haiku" --temperature 0.9 --json

# Chat (single-turn or interactive)
inferna chat -m models/llama.gguf -p "Explain gravity" -s "You are a physicist"
inferna chat -m models/llama.gguf                      # interactive mode
inferna chat -m models/llama.gguf -n 1024              # interactive, up to 1024 tokens per response
inferna chat -m models/llama.gguf --stats              # show session stats on exit

# Embeddings
inferna embed -m models/bge-small.gguf -t "hello world" -t "another text"
inferna embed -m models/bge-small.gguf --dim                        # print dimensions
inferna embed -m models/bge-small.gguf --similarity "cats" -f corpus.txt --threshold 0.5

# Speech, image, diagnostics
inferna transcribe -m models/ggml-base.en.bin -f audio.wav
inferna tts -m models/tts.gguf -mv models/vocoder.gguf -p "Hello world"
inferna sd txt2img --model models/sd.gguf --prompt "a sunset"
inferna info                          # build and backend information
inferna memory models/llama.gguf      # GPU memory estimation
```

Run `inferna --help` or `inferna <command> --help` for usage. The [CLI Cheatsheet](docs/cli-cheatsheet.md) is the full reference.

## Quick start

```python
from inferna import complete

response = complete(
    "Explain quantum computing in simple terms",
    model_path="models/llama.gguf",
    temperature=0.7,
    max_tokens=200,
)
print(response)
```

## Usage

The package has three layers:

| Module | Contents |
|---|---|
| `inferna` | `LLM`, `complete()`, `chat()`, batching, memory estimation |
| `inferna.core` | `Model`, `Session`, `Embedder`, `Transcriber` in C++ |
| `inferna.llama.llama_cpp`, `inferna.whisper`, `inferna.sd` | low-level bindings to `llama.h`, `whisper.h`, `stable-diffusion.h` |

All three use the one extension `inferna._native`. Import the public modules, not `_native`.

### API stability

Semantic versioning covers:

- the names in `inferna.__all__` (`LLM`, `AsyncLLM`, `complete`, `chat`, `GenerationConfig`, batching, memory estimation, ...);

- `inferna.core`;

- `inferna.embedder`.

`inferna.llama`, `inferna.whisper` and `inferna.sd` follow the pinned llama.cpp, whisper.cpp and stable-diffusion.cpp revisions. Any release that bumps a pin may change them, as upstream changes its C API. Names that start with `_` are private everywhere.

### High-level API

```python
from inferna import complete, chat, LLM

# One-shot completion
response = complete("What is Python?", model_path="model.gguf")

# Multi-turn chat
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is machine learning?"},
]
response = chat(messages, model_path="model.gguf")

# Reusable instance: the model stays loaded between calls
llm = LLM("model.gguf")
response1 = llm("Question 1")
response2 = llm("Question 2")
```

**Streaming**:

```python
for chunk in complete("Tell me a story", model_path="model.gguf", stream=True):
    print(chunk, end="", flush=True)
```

### Native core

`inferna.core` holds the C++ layer under `LLM`. A `Model` is immutable after load, and any number of `Session`s on any threads can share it. A `Session` owns one context and its KV cache. One caller at a time may use it; a second concurrent call raises `RuntimeError`.

```python
from inferna import core

model = core.Model("model.gguf")
session = core.Session(model, n_ctx=4096)

# The generation loop runs without the GIL; on_token takes it per piece.
r = session.generate("Hello", max_tokens=64, on_token=print)
print(r.text, r.finish_reason)  # finish_reason: stop, length or cancelled

# Iterator form. Closing the stream cancels generation.
with session.stream("Tell me a story", max_tokens=200) as pieces:
    for piece in pieces:
        print(piece, end="", flush=True)

# Several prompts in one decode, one sampler per sequence.
batch = core.Session(model, n_ctx=4096, n_seq_max=4)
results = batch.generate_batch(["2+2?", "3+3?"], max_tokens=16)

# Chat templates render with llama.cpp's own engine.
prompt = model.apply_chat_template([{"role": "user", "content": "Hi"}])
```

`AsyncSession` wraps a `Session` for asyncio. `Session.cancel()` stops generation from another thread. Sampling settings go in `core.SamplerOptions`. See [Threading](docs/threading.md).

### Performance

**Batch processing**:

```python
from inferna import batch_generate

prompts = ["What is 2+2?", "What is 3+3?", "What is 4+4?"]
responses = batch_generate(prompts, model_path="model.gguf")
```

**Speculative decoding** with a draft model:

```python
from inferna.llama.llama_cpp import Speculative, SpeculativeParams

params = SpeculativeParams(n_max=16, p_min=0.75)
spec = Speculative(params, ctx_target, ctx_draft)
draft_tokens = spec.draft(params, prompt_tokens, last_token)
```

**GPU layer estimation**:

```python
from inferna import estimate_gpu_layers

estimate = estimate_gpu_layers(model_path="model.gguf", gpu_memory_mb=8000)
print(f"Recommended GPU layers: {estimate.layers}")
```

**N-gram cache** -- reuse n-gram matches as draft tokens for repetitive text:

```python
from inferna.llama.llama_cpp import NgramCache

cache = NgramCache()
cache.update(tokens, ngram_min=2, ngram_max=4)
draft = cache.draft(input_tokens, n_draft=16)
```

### Speech recognition

`core.Transcriber` transcribes in one call without the GIL:

```python
from inferna import core

samples = load_audio_as_16khz_float32("audio.wav")  # any 1-D float32 buffer

r = core.Transcriber("models/ggml-base.en.bin").transcribe(samples, language="en")
for seg in r.segments:
    print(f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text}")
```

It also accepts `on_segment=` for streaming, `offset=` and `duration=` in seconds, and `cancel()` from another thread.

The low-level binding:

```python
from inferna.whisper import WhisperContext, WhisperFullParams

ctx = WhisperContext("models/ggml-base.en.bin")
samples = load_audio_as_16khz_float32("audio.wav")  # your audio loader

params = WhisperFullParams()
ctx.full(samples, params)

for i in range(ctx.full_n_segments()):
    start = ctx.full_get_segment_t0(i) / 100.0
    end = ctx.full_get_segment_t1(i) / 100.0
    text = ctx.full_get_segment_text(i)
    print(f"[{start:.2f}s - {end:.2f}s] {text}")
```

See [Whisper docs](docs/whisper.md).

### Stable Diffusion

**Text to image**:

```python
from inferna.sd import text_to_image

image = text_to_image(
    model_path="models/sd_xl_turbo_1.0.q8_0.gguf",
    prompt="a photo of a cute cat",
    width=512,
    height=512,
    sample_steps=4,
    cfg_scale=1.0,
)
image.save("output.png")
```

**SDContext** for full control:

```python
from inferna.sd import SDContext, SDContextParams

params = SDContextParams()
params.model_path = "models/sd_xl_turbo_1.0.q8_0.gguf"
params.n_threads = 4

ctx = SDContext(params)
# sample_method, scheduler, eta, and wtype default to the SD library's
# auto-resolved values; pass them only to override.
images = ctx.generate(
    prompt="a beautiful mountain landscape",
    negative_prompt="blurry, ugly",
    width=512,
    height=512,
)
```

**CLI**:

```bash
inferna sd txt2img \
    --model models/sd_xl_turbo_1.0.q8_0.gguf \
    --prompt "a beautiful sunset" \
    --output sunset.png

inferna sd img2img \
    --model models/sd-v1-5.gguf \
    --init-img input.png \
    --prompt "oil painting style" \
    --strength 0.7

inferna sd info
```

Supports SD 1.x/2.x, SDXL, SD3, FLUX, FLUX2, Z-Image, video (Wan, CogVideoX), LoRA, ControlNet, inpainting, and ESRGAN upscaling. See [Stable Diffusion docs](docs/stable_diffusion.md).

### Embeddings

**Embedding cache** (LRU):

```python
from inferna.embedder import Embedder

embedder = Embedder("models/bge-small-en-v1.5-q8_0.gguf", cache_size=1000)

embedder.embed("hello")  # miss
embedder.embed("hello")  # hit

info = embedder.cache_info()
print(f"Hits: {info.hits}, Misses: {info.misses}")
```

`Embedder` runs on `core.Embedder`, which embeds several texts in one decode and pools in C++. See [Embedder](docs/embedder.md).

### Utilities

**GGUF inspection and editing**:

```python
from inferna.llama.llama_cpp import GGUFContext

ctx = GGUFContext.from_file("model.gguf")
metadata = ctx.get_all_metadata()
print(f"Model: {metadata['general.name']}")
```

**JSON schema to grammar** (pure Python):

```python
from inferna.llama.llama_cpp import json_schema_to_grammar

schema = {"type": "object", "properties": {"name": {"type": "string"}}}
grammar = json_schema_to_grammar(schema)
```

**Hugging Face downloads**:

```python
from inferna.llama.llama_cpp import download_model, list_cached_models, get_hf_file

# Saves to ~/.cache/llama.cpp/
download_model("bartowski/Llama-3.2-1B-Instruct-GGUF:latest")

# A specific file to a custom path
download_model(
    hf_repo="bartowski/Llama-3.2-1B-Instruct-GGUF",
    hf_file="Llama-3.2-1B-Instruct-Q8_0.gguf",
    model_path="./models/my_model.gguf",
)

# File info without downloading
info = get_hf_file("bartowski/Llama-3.2-1B-Instruct-GGUF:latest")
print(info)  # {'repo': '...', 'gguf_file': '...', 'mmproj_file': '...'}

models = list_cached_models()
```

### Multi-GPU

```python
from inferna import LLM, GenerationConfig

llm = LLM("model.gguf", main_gpu=1)                       # use GPU 1
llm = LLM("model.gguf", split_mode=1, n_gpu_layers=-1)    # layer split (default)
llm = LLM("model.gguf", split_mode=2, n_gpu_layers=-1)    # row split (tensor parallel)
llm = LLM("model.gguf", tensor_split=[0.3, 0.7])          # 30% GPU 0, 70% GPU 1

config = GenerationConfig(
    main_gpu=0,
    split_mode=1,          # 0=NONE, 1=LAYER, 2=ROW
    tensor_split=[1, 2],   # 1/3 GPU 0, 2/3 GPU 1
    n_gpu_layers=-1,
)
llm = LLM("model.gguf", config=config)
```

Split modes:

- `0` (NONE): one GPU, selected by `main_gpu`

- `1` (LAYER): layers and KV cache split across GPUs (default)

- `2` (ROW): layers split row-wise across GPUs

## Platforms

`pyproject.toml` holds the `inferna` version. [scripts/manage.py](scripts/manage.py) pins the `llama.cpp`, `whisper.cpp`, and `stable-diffusion.cpp` versions. The build uses scikit-build-core and CMake.

### Prebuilt wheels

PyPI carries the `inferna` distribution only, as `cp312-abi3` wheels:

| Package | Backend | Platform | Arch | Linking |
|---|---|---|---|---|
| `inferna` | CPU | Linux | x86_64 | static |
| `inferna` | CPU | Windows | x86_64 | static |
| `inferna` | Metal | macOS | arm64 | static |

The GitHub release for each tag also carries:

- The GPU distributions in [GPU variants](#gpu-variants), dynamically linked.

- Free-threaded `cp314t` and `cp315t` wheels for CPU (Linux, Windows) and Metal (macOS arm64), and `cp314t` wheels for CUDA 12.4 (Linux).

macOS Intel is not supported. Planned platforms are tracked in [TODO.md](TODO.md).

### Source builds

| Backend | macOS | Linux | Windows |
|---|---|---|---|
| CPU | `make build-cpu` | `make build-cpu` | `make build-cpu` |
| Metal | `make build-metal` (default) | -- | -- |
| CUDA | -- | `make build-cuda` | `make build-cuda` |
| ROCm (HIP) | -- | `make build-hip` | -- |
| Vulkan | `make build-vulkan` | `make build-vulkan` | `make build-vulkan` |
| SYCL | -- | `make build-sycl` | -- |
| OpenCL | `make build-opencl` | `make build-opencl` | `make build-opencl` |

Each backend also has a dynamic variant, `make build-<backend>-dynamic`.

## Building from source

Requirements: Python 3.12+, a C++ toolchain, CMake, and [uv](https://github.com/astral-sh/uv).

```sh
git clone https://github.com/shakfu/inferna.git
cd inferna
uv sync
make
```

`make` downloads and builds `llama.cpp`, `whisper.cpp`, and `stable-diffusion.cpp` into `thirdparty/`, then builds an editable `inferna` install.

### Build commands

```sh
# Build
make                  # deps + editable install (static linking)
make build-dynamic    # deps as shared libs

# Wheels
make wheel            # version-specific wheel in dist/
make wheel-abi3       # cp312-abi3 wheel in dist/, the format published to PyPI
make dist             # sdist + wheel in dist/
make wheel-cuda                # backend-specific, static
make wheel-cuda-dynamic        # backend-specific, shared libs bundled
make wheel-cuda-dynamic-abi3   # backend-specific, shared libs bundled, abi3

# Backend-specific builds (static)
make build-cpu
make build-metal      # default on macOS
make build-cuda
make build-vulkan
make build-hip
make build-sycl
make build-opencl

# Multiple backends
GGML_CUDA=1 GGML_VULKAN=1 make build

# Leave out a module; importing it then raises ImportError naming the flag
WITH_WHISPER=0 make build
WITH_STABLEDIFFUSION=0 make build

# Type stubs for inferna._native
make stubs            # regenerate from the installed build
make check-stubs      # fail if the checked-in stubs differ

# Clean
make clean            # build artifacts + dynamic libs
make reset            # also thirdparty/ and .venv
make remake           # clean rebuild, then tests

# Code quality
make lint             # ruff, auto-fix
make format           # ruff format
make typecheck        # mypy
make qa               # lint + typecheck + format

# Leak check
make leaks            # RSS growth over 10 cycles, 20% threshold

# Publishing
make check            # validate wheels with twine
make publish          # upload to PyPI (CPU and Metal abi3 wheels only)
make publish-test     # upload to TestPyPI
```

See [Build Backends](docs/build_backends.md) for per-backend instructions.

## Testing

The tests expect `models/Llama-3.2-1B-Instruct-Q8_0.gguf` ([Hugging Face](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf)). Download it into `models/`:

```sh
make download
```

Run the suite:

```sh
make test
make test-ft          # on free-threaded CPython 3.14t
```

The `tests/` directory doubles as a set of usage examples.

## Documentation

Full documentation: [shakfu.github.io/inferna](https://shakfu.github.io/inferna/) (MkDocs). Serve locally with `make docs-serve`.

- **[User Guide](docs/user_guide.md)** - all features

- **[CLI Cheatsheet](docs/cli-cheatsheet.md)** - every CLI command

- **[API Reference](docs/api_reference.md)**

- **[Threading](docs/threading.md)** - what to share across threads

- **[Cookbook](docs/cookbook.md)** - recipes and patterns

- **[Changelog](CHANGELOG.md)** - release history

- **Examples** - `tests/examples/`

## Contributing

Contributions are welcome. See the [User Guide](docs/user_guide.md) for development guidelines.

## License

MIT. The wrapped projects, [llama.cpp](https://github.com/ggml-org/llama.cpp), [whisper.cpp](https://github.com/ggml-org/whisper.cpp), and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), are also MIT-licensed.

Wheels carry the license of every third-party component compiled into them, under `inferna-<version>.dist-info/licenses/`.
