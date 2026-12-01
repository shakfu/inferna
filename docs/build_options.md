# Advanced Build Options

This guide covers advanced build configuration for inferna. For basic backend setup (CUDA, Metal, Vulkan, etc.), see [Building with Different Backends](build_backends.md).

## How the Build Works

Inferna uses a two-phase build:

1. **Phase 1 -- Build dependencies**: `scripts/manage.py build --all --deps-only` clones and builds llama.cpp, whisper.cpp and stable-diffusion.cpp. It writes static libraries (shared with `--dynamic`) to `thirdparty/`.

2. **Phase 2 -- Build inferna**: `uv sync` (or `uv pip install .`) runs scikit-build-core. It links the libraries into one nanobind extension, `inferna._native`.

Most options in this guide affect Phase 1. Backend flags (`GGML_CUDA`, etc.) affect both phases.

## Static vs Dynamic Linking

By default, inferna links statically -- all llama.cpp code is compiled into the extension. This produces a self-contained install with no runtime dependencies on shared libraries.

Dynamic linking is available via the `build-*-dynamic` Makefile targets or the `--dynamic` flag:

```bash
# Using Makefile targets (recommended)
make build-cpu-dynamic      # CPU-only, shared libs
make build-cuda-dynamic     # CUDA, shared libs
make build-vulkan-dynamic   # Vulkan, shared libs

# Using manage.py directly
python3 scripts/manage.py build --all --dynamic
```

Dynamic mode always builds llama.cpp from source with `BUILD_SHARED_LIBS=ON`. stable-diffusion.cpp shares llama.cpp's ggml and needs `GGML_MAX_NAME=160`. Upstream release binaries use 64.

Wheel builds also have dynamic variants:

```bash
make wheel-cuda           # Static wheel (self-contained)
make wheel-cuda-dynamic   # Dynamic wheel (shared libs bundled)
```

## CUDA Options

### Architecture Targeting

Control which GPU architectures to compile for:

```bash
# Target specific architectures (SASS -- native code, fastest but arch-specific)
CMAKE_CUDA_ARCHITECTURES="86-real;89-real" GGML_CUDA=1 make build

# Portable: SASS for Turing, PTX for Ampere and newer (the release wheel setting)
CMAKE_CUDA_ARCHITECTURES="75-real;80-virtual" GGML_CUDA=1 make build

# Let llama.cpp auto-detect your GPU (default when GGML_NATIVE is ON)
GGML_CUDA=1 make build
```

The suffix selects the code CMake emits for each architecture:

- `86-real`: SASS (native GPU code) only.

- `80-virtual`: PTX only. The driver JIT-compiles it on first use, for that architecture or newer.

- `75` (no suffix): both SASS and PTX.

Common compute capabilities:

| Architecture | Compute Capability | Example GPUs |
|-------------|-------------------|-------------|
| Turing | 75 | RTX 2080, T4 |
| Ampere | 80, 86 | A100, RTX 3090 |
| Ada Lovelace | 89 | RTX 4090, L40 |
| Hopper | 90 | H100 |

### Custom CUDA Compiler

If you have multiple CUDA toolkit installations, specify which `nvcc` to use:

```bash
CMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc GGML_CUDA=1 make build
```

### Performance Tuning Flags

These compile-time flags affect CUDA kernel selection. Set them as environment variables before building:

```bash
# Force custom quantized matrix multiplication kernels
GGML_CUDA_FORCE_MMQ=ON GGML_CUDA=1 make build

# Force cuBLAS with FP16 instead of custom kernels
GGML_CUDA_FORCE_CUBLAS=ON GGML_CUDA=1 make build

# Compile flash attention for all KV cache quantization types
# (increases binary size but supports all quant formats)
GGML_CUDA_FA_ALL_QUANTS=ON GGML_CUDA=1 make build

# Set max batch size for peer GPU access in multi-GPU setups (default: 128)
GGML_CUDA_PEER_MAX_BATCH_SIZE=256 GGML_CUDA=1 make build
```

These flags are forwarded to CMake for all three components (llama.cpp, whisper.cpp, stable-diffusion.cpp).

## HIP/ROCm Options

### Architecture Targeting

```bash
# Target specific AMD GPU architectures
CMAKE_HIP_ARCHITECTURES="gfx90a;gfx1100" GGML_HIP=1 make build
```

### rocWMMA Flash Attention

Enable rocWMMA-accelerated flash attention for supported AMD GPUs:

```bash
GGML_HIP_ROCWMMA_FATTN=1 GGML_HIP=1 make build
```

## BLAS Backend

Enable explicit BLAS acceleration for CPU-based matrix operations. On macOS with Metal, Apple Accelerate is used automatically. On Linux/Windows, you can select a BLAS vendor:

```bash
# Using manage.py CLI flag
python3 scripts/manage.py build --all --blas

# With a specific vendor (OpenBLAS, Intel MKL, etc.)
GGML_BLAS_VENDOR=OpenBLAS python3 scripts/manage.py build --all --blas

# Intel MKL
GGML_BLAS_VENDOR=Intel10_64lp python3 scripts/manage.py build --all --blas
```

Or using environment variables directly:

```bash
GGML_BLAS=1 GGML_BLAS_VENDOR=OpenBLAS make build
```

## OpenMP

OpenMP is enabled by default in llama.cpp for CPU parallelism. Disable it for Arm or embedded builds where OpenMP is unavailable or undesirable:

```bash
# Using manage.py CLI flag
python3 scripts/manage.py build --all --no-openmp

# Using environment variable
GGML_OPENMP=0 make build
```

## Portability: Native vs Cross-Platform Builds

By default, llama.cpp builds with `GGML_NATIVE=ON`, which optimizes for the CPU instruction set of the build machine (e.g., AVX2 on modern x86). This produces the fastest binaries for your machine but may crash (`SIGILL`) on machines with older CPUs.

For portable binaries (e.g., distributing to others):

```bash
GGML_NATIVE=OFF GGML_CUDA=1 make build
```

The CI wheel builds always set `GGML_NATIVE=OFF` for this reason.

## Windows Builds

On Windows, use PowerShell to set environment variables:

```powershell
# Build from source with CUDA
$env:GGML_CUDA = "1"
python scripts/manage.py build --all --deps-only --cuda
uv pip install . --force-reinstall --no-binary inferna

# With specific CUDA architectures
$env:CMAKE_CUDA_ARCHITECTURES = "86;89"
$env:GGML_CUDA = "1"
python scripts/manage.py build --all --deps-only --cuda
uv pip install . --force-reinstall --no-binary inferna

# Custom CUDA compiler path
$env:CMAKE_CUDA_COMPILER = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe"
$env:GGML_CUDA = "1"
python scripts/manage.py build --all --deps-only --cuda
```

Make sure `CUDA_PATH` or your `PATH` points to the correct CUDA toolkit installation so CMake can find it.

### Runtime DLL Discovery

On Windows, CUDA-linked extensions depend on toolkit DLLs (e.g. `cublas64_13.dll`). When inferna is built with `GGML_CUDA=1`, it automatically registers CUDA DLL search paths via `os.add_dll_directory()` before loading native extensions. The discovery checks, in order:

1. `CUDA_PATH` / `CUDA_HOME` environment variables

2. `nvcc` on `PATH`

3. Standard install location (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\`)

This is a no-op on non-Windows platforms and non-CUDA builds. The check reads `build_config.json`, which `manage.py` writes at build time (`src/inferna/utils/platform.py`).

## Complete Environment Variable Reference

### Backend Selection

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_METAL` | `1` on macOS, `0` otherwise | Apple Metal backend |
| `GGML_CUDA` | `0` | NVIDIA CUDA backend |
| `GGML_VULKAN` | `0` | Vulkan backend |
| `GGML_SYCL` | `0` | Intel SYCL backend |
| `GGML_HIP` | `0` | AMD HIP/ROCm backend |
| `GGML_OPENCL` | `0` | OpenCL backend |
| `GGML_BLAS` | `0` | BLAS backend (CPU matrix ops) |

### Module and Linking Selection

| Variable | Default | Description |
|----------|---------|-------------|
| `WITH_WHISPER` | `1` | Build the `whisper` submodule; `0` leaves it out |
| `WITH_STABLEDIFFUSION` | `1` | Build the `sd` submodule; `0` leaves it out |
| `WITH_DYLIB` | `0` | Link shared libraries (set by the `*-dynamic` targets) |
| `INFERNA_ABI3` | `OFF` | CMake option: build against the stable ABI (`make wheel-abi3`) |

CMake rejects `SD_USE_VENDORED_GGML`. See [Stable Diffusion ggml selection](build_backends.md#stable-diffusion-ggml-selection).

### Build Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_NATIVE` | `ON` | Optimize for build machine CPU |
| `GGML_OPENMP` | `ON` | Enable OpenMP parallelism |
| `GGML_BLAS_VENDOR` | (auto) | BLAS vendor: `OpenBLAS`, `Intel10_64lp`, `Generic`, etc. |
| `CMAKE_CUDA_ARCHITECTURES` | (auto) | CUDA compute capabilities, e.g. `"75;86"` |
| `CMAKE_CUDA_COMPILER` | (auto) | Path to `nvcc` |
| `CMAKE_HIP_ARCHITECTURES` | (auto) | HIP GPU targets, e.g. `"gfx90a;gfx1100"` |
| `GGML_CPU_ALL_VARIANTS` | `0` | Build ggml-cpu for several x86 ISAs, chosen at runtime (needs `--dynamic`) |
| `LLAMACPP_VERSION` | `scripts/versions.toml` | Override the llama.cpp tag |
| `WHISPERCPP_VERSION` | `scripts/versions.toml` | Override the whisper.cpp tag |
| `SDCPP_VERSION` | `scripts/versions.toml` | Override the stable-diffusion.cpp tag |

### CUDA Tuning (compile-time)

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_CUDA_FORCE_MMQ` | `OFF` | Force custom quantized matrix kernels |
| `GGML_CUDA_FORCE_CUBLAS` | `OFF` | Force cuBLAS FP16 instead of custom kernels |
| `GGML_CUDA_FA_ALL_QUANTS` | `OFF` | Compile all KV cache quantization types for flash attention |
| `GGML_CUDA_PEER_MAX_BATCH_SIZE` | `128` | Max batch size for multi-GPU peer access |

### HIP Tuning (compile-time)

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_HIP_ROCWMMA_FATTN` | `OFF` | Enable rocWMMA flash attention |

## Upstream Pins and Hardening

- `scripts/versions.toml` pins each upstream tag and the commit it must resolve to.

- `manage.py` fails when a tag resolves to another commit. `python3 scripts/manage.py check_vendor` runs the same check.

- Linux extensions build with `-fstack-protector-strong`, `_FORTIFY_SOURCE=2` and full RELRO.

## See Also

- [Building with Different Backends](build_backends.md) -- basic backend setup and troubleshooting

- [llama.cpp Build Documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) -- upstream build reference
