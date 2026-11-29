# inferna overview

[inferna](https://github.com/shakfu/inferna) is a zero-dependency Python library for local LLM inference which uses [nanobind](https://github.com/wjakob/nanobind) to wrap the following high-performance inference engines:

- llama.cpp: text-to-text, text-to-speech and multimodel

- whisper.cpp: automatic speech recognition

- stable-diffusion.cpp: text-to-image and text-to-video

## Core Features

- **High-level API** - `complete()`, `chat()`, `LLM` class for quick prototyping

- **Low-level API** - Direct access to llama.cpp, whisper.cpp, and stable-diffusion.cpp internals

- **Streaming** - Token-by-token output with callbacks

- **Batch processing** - Process multiple prompts 3-10x faster

- **GPU acceleration** - Metal (macOS), CUDA (NVIDIA), ROCm (AMD), Vulkan (cross-platform) backends

- **Memory tools** - Estimate GPU layers and VRAM usage

## Additional Capabilities

- **Speculative decoding** - 2-3x speedup with draft models

- **GGUF utilities** - Read/write model metadata

- **JSON schema grammars** - Structured output generation

## Architecture

Inferna is structured as a layered stack. At the bottom, three C/C++ inference engines handle the heavy computation. nanobind bindings (one extension, `inferna._native`) expose these engines to Python with minimal overhead, fronted by thin Python facade modules (`llama_cpp.py`, `whisper_cpp.py`, `stable_diffusion.py`) that callers import. On top of the bindings, a high-level API provides simple functions like `complete()` and `chat()`.

![Architecture Diagram](assets/architecture.svg)

### Layer Breakdown

| Layer | Components | Role |
|-------|-----------|------|
| **High-Level API** | `api.py`, `batching.py`, `memory.py`, `embedder.py`, `llama/server/launcher.py` | Simple Python interface for generation, batch processing, memory estimation, embeddings, and `llama-server` process management |
| **Native Bindings** | `inferna._native`: `src/inferna/_native/{llama,whisper,sd}/` | One nanobind extension with `llama`, `whisper` and `sd` submodules, linked against one ggml; includes multimodal, TTS, and enum constants |
| **Python Facades** | `llama_cpp.py`, `whisper_cpp.py`, `stable_diffusion.py` | Re-export native classes + integer enum constants + pure-Python helpers (downloads, n-gram cache, speculative decoder) under stable import paths |
| **C/C++ Engines** | llama.cpp, whisper.cpp, stable-diffusion.cpp | Core inference: text generation, speech recognition, image generation |
| **Hardware Backends** | Metal, CUDA, Vulkan, CPU | GPU/CPU acceleration selected at build time |

### Data Flow

1. User calls a high-level function (e.g., `complete("prompt", model_path="model.gguf")`)

2. The API layer loads the model via the nanobind bindings, which allocate C++ context objects

3. Tokens are sampled in C++ and streamed back through nanobind to Python callbacks

### Key Design Decisions

- **nanobind over Cython/ctypes/pybind11**: nanobind reads the upstream C/C++ headers directly (no parallel `.pxd` declarations to keep in sync with llama.cpp/whisper.cpp/sd.cpp bumps), gives idiomatic C++ ergonomics (`std::vector`, `std::optional`, lambdas, RAII), and produces ~6% smaller wheels than the prior Cython build. Each upstream is bound in `src/inferna/_native/<name>/`, plus companion TUs for multimodal, TTS and enum constants. All three link into one extension, `inferna._native`, with one ggml. See `NANOBIND.md` for the migration post-mortem.

- **Zero Python dependencies**: The core library has no runtime dependencies beyond Python itself.

## Quick Example

```python
from inferna import complete

response = complete(
    "Explain quantum computing in simple terms",
    model_path="models/llama.gguf",
    temperature=0.7
)
print(response)
```

## Requirements

- Python 3.12+

- macOS, Linux, or Windows

- GGUF model files (download from HuggingFace)

repo: <https://github.com/shakfu/inferna>
