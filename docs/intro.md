# Introduction

inferna is a zero-dependency Python library for local AI inference. It provides high-performance nanobind-based bindings to three powerful C++ inference engines:

- **llama.cpp** - Large language model inference for text generation, chat, and embeddings

- **whisper.cpp** - Automatic speech recognition (ASR) supporting 100+ languages

- **stable-diffusion.cpp** - Image and video generation from text prompts

## Why inferna?

### Zero Dependencies

inferna compiles directly against the C++ libraries. It needs no PyTorch, TensorFlow or other Python package at runtime. You supply the model files: GGUF for llama.cpp, ggml `.bin` for whisper.cpp, GGUF or safetensors for stable-diffusion.cpp.

### High Performance

By wrapping optimized C++ code with nanobind (a low-overhead binding generator that reads upstream C/C++ headers directly), inferna achieves near-native performance:

- GPU acceleration via Metal (macOS), CUDA (NVIDIA), ROCm (AMD), Vulkan (cross-platform) and SYCL (Intel)

- Generation, embedding and transcription loops in C++ without the GIL (`inferna.core`)

- Free-threaded CPython 3.13t and 3.14t support

- KV prefix caching, batch processing and speculative decoding

### Pythonic API

Despite the low-level foundations, inferna provides a clean, Pythonic interface:

```python
from inferna import complete

response = complete(
    "Explain quantum computing in simple terms",
    model_path="models/llama.gguf",
    temperature=0.7
)
print(response)
```

## What's Covered

This documentation is organized into several parts:

**Llama.cpp** - Text generation with large language models, including the high-level API, streaming, batch processing, the `llama-server` launcher, and advanced features like speculative decoding and context caching.

**Whisper.cpp** - Speech-to-text transcription with support for timestamps, translation, and voice activity detection.

**Stable-Diffusion.cpp** - Image generation from text prompts, supporting SD 1.x/2.x, SDXL, SD3, FLUX, and video generation models.

## Getting Started

inferna uses [uv](https://github.com/astral-sh/uv) for fast, reliable Python package management. uv is a modern Python package manager written in Rust that provides:

- **Speed**: 10-100x faster than pip for dependency resolution and installation

- **Reliability**: Deterministic builds with lockfile support

- **Simplicity**: Single tool for virtual environments, packages, and Python version management

### Quick Start

```bash
# Install uv (if you don't have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and build
git clone https://github.com/shakfu/inferna.git
cd inferna

# Build the C++ dependencies, then install inferna (uv creates the virtual environment)
make

# Download a test model
make download

# Try it out in a python terminal
uv run python
```

```python
>>> from inferna import complete
>>> response = complete('Hello!', model_path='models/Llama-3.2-1B-Instruct-Q8_0.gguf')
>>> print(response)
```

### Running Tests

```bash
# Run the full test suite
make test

# Or use uv directly
uv run pytest tests/
```

### Using uv Commands

Common uv commands for development:

```bash
uv sync              # Install/sync dependencies (after `make` has built thirdparty/)
uv add package       # Add a new dependency
uv run python ...    # Run Python in the virtual environment
uv run pytest ...    # Run pytest
uv pip list          # List installed packages
```

For detailed installation instructions, see the [Installation Guide](installation.md).
