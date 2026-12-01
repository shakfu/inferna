# inferna overview

[inferna](https://github.com/shakfu/inferna) is a zero-dependency Python library for local LLM inference which uses [nanobind](https://github.com/wjakob/nanobind) to wrap the following high-performance inference engines:

- llama.cpp: text-to-text, text-to-speech and multimodal

- whisper.cpp: automatic speech recognition

- stable-diffusion.cpp: text-to-image and text-to-video

## Core Features

- **High-level API** - `complete()`, `chat()`, `LLM` class for quick prototyping

- **`inferna.core`** - `Model`, `Session`, `Embedder` and `Transcriber` run their loops in C++ without the GIL

- **Low-level API** - Direct access to llama.cpp, whisper.cpp, and stable-diffusion.cpp internals

- **Streaming** - Token-by-token output with callbacks

- **Batch processing** - Decode several prompts in one batch

- **Free-threading** - Supports CPython 3.13t and 3.14t; one `Model` serves sessions on several threads

- **GPU acceleration** - Metal (macOS), CUDA (NVIDIA), ROCm (AMD), Vulkan (cross-platform), SYCL (Intel) and OpenCL backends

- **Memory tools** - Estimate GPU layers and VRAM usage

## Additional Capabilities

- **Speculative decoding** - Draft-model-accelerated generation

- **GGUF utilities** - Read/write model metadata

- **JSON schema grammars** - Structured output generation

## Architecture

Inferna is structured as a layered stack. At the bottom, three C/C++ inference engines handle the heavy computation. nanobind bindings (one extension, `inferna._native`) expose these engines to Python with minimal overhead, fronted by thin Python facade modules (`llama_cpp.py`, `whisper_cpp.py`, `stable_diffusion.py`) that callers import. The `core` submodule holds C++ handles (`Model`, `Session`, `Embedder`, `Transcriber`) exposed as `inferna.core`. The high-level API (`LLM`, `complete()`, `chat()`) runs on `inferna.core`.

![Architecture Diagram](assets/architecture.svg)

### Layer Breakdown

| Layer | Components | Role |
|-------|-----------|------|
| **High-Level API** | `api.py`, `batching.py`, `memory.py`, `embedder.py`, `llama/server/launcher.py` | Simple Python interface for generation, batch processing, memory estimation, embeddings, and `llama-server` process management |
| **Core** | `inferna.core` (`src/inferna/_native/core/`) | `Model`, `Session`, `Embedder`, `Transcriber`: generation, embedding and transcription loops in C++ without the GIL |
| **Native Bindings** | `inferna._native`: `src/inferna/_native/{llama,whisper,sd,core}/` | One nanobind extension with `llama`, `whisper`, `sd` and `core` submodules, linked against one ggml; includes multimodal, TTS, and enum constants |
| **Python Facades** | `llama_cpp.py`, `whisper_cpp.py`, `stable_diffusion.py` | Re-export native classes + integer enum constants + pure-Python helpers (downloads, n-gram cache, speculative decoder) under stable import paths |
| **C/C++ Engines** | llama.cpp, whisper.cpp, stable-diffusion.cpp | Core inference: text generation, speech recognition, image generation |
| **Hardware Backends** | Metal, CUDA, Vulkan, HIP, SYCL, OpenCL, CPU | GPU/CPU acceleration selected at build time |

### Data Flow

1. User calls a high-level function (e.g., `complete("prompt", model_path="model.gguf")`)

2. The API layer loads a `core.Model` and runs a `core.Session` on it

3. `Session.generate` runs the decode and sampling loop in C++ without the GIL. It takes the GIL only to call `on_token`

### Key Design Decisions

- **nanobind over Cython/ctypes/pybind11**: nanobind reads the upstream C/C++ headers directly (no parallel `.pxd` declarations to keep in sync with llama.cpp/whisper.cpp/sd.cpp bumps), and binds C++ types directly (`std::vector`, `std::optional`, lambdas, RAII). Each upstream is bound in `src/inferna/_native/<name>/`, plus companion TUs for multimodal, TTS and enum constants. All three link into one extension, `inferna._native`, with one ggml. See [docs/dev/nanobind.md](dev/nanobind.md) for the migration post-mortem.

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
