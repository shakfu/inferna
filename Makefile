# inferna Makefile

# Source of truth: matches pyproject.toml [tool.cibuildwheel.macos]
# environment.MACOSX_DEPLOYMENT_TARGET. Use ?= so developers can override
# with intent for local experimentation.
export MACOSX_DEPLOYMENT_TARGET ?= 11.0

# Find system Python (python3 or python) - manage.py only uses stdlib.
# Windows ships `python` (no `python3`), and `command -v` isn't available
# in the default shell, so branch on OS before probing.
ifeq ($(OS),Windows_NT)
    SYSTEM_PYTHON := python
else
    SYSTEM_PYTHON := $(shell command -v python3 2>/dev/null || command -v python 2>/dev/null)
endif

# Backend flags (can be overridden via environment variables)
# Default: Metal enabled on macOS only, all others disabled
ifeq ($(shell uname -s),Darwin)
    GGML_METAL ?= 1
    IS_MACOS := 1
else
    GGML_METAL ?= 0
    IS_MACOS := 0
endif
GGML_CUDA ?= 0
GGML_VULKAN ?= 0
GGML_SYCL ?= 0
GGML_HIP ?= 0
GGML_OPENCL ?= 0

# Export backend flags for manage.py and setup.py
export GGML_METAL GGML_CUDA GGML_VULKAN GGML_SYCL GGML_HIP GGML_OPENCL

# Paths
THIRDPARTY := $(PWD)/thirdparty
LLAMACPP := $(THIRDPARTY)/llama.cpp
WHISPERCPP := $(THIRDPARTY)/whisper.cpp

# Models
MODEL := models/Llama-3.2-1B-Instruct-Q8_0.gguf
MODEL_RAG := models/all-MiniLM-L6-v2-Q5_K_S.gguf
MODEL_LLAVA := models/llava-llama-3-8b-v1_1-int4.gguf

# Library detection. Pick the platform-appropriate shared-lib extension
# so file-target rules work on Linux / Windows in addition to macOS.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHLIB_EXT := dylib
else ifeq ($(UNAME_S),Linux)
    SHLIB_EXT := so
else
    SHLIB_EXT := dll
endif

WITH_DYLIB ?= 0
ifeq ($(WITH_DYLIB),1)
    LIBLAMMA := $(LLAMACPP)/dynamic/libllama.$(SHLIB_EXT)
else
    LIBLAMMA := $(LLAMACPP)/lib/libllama.a
endif

# =============================================================================
# Primary targets
# =============================================================================
.PHONY: all build build-dynamic xcframework setup sync dev dev-abi3 lean reset remake

all: build

$(LIBLAMMA):
	@$(SYSTEM_PYTHON) scripts/manage.py build --all --deps-only

setup: reset
	@$(SYSTEM_PYTHON) scripts/manage.py build --all --deps-only

sync: $(LIBLAMMA)
	@uv sync --only-dev

dev: sync
	@uv pip install -e .

dev-abi3: sync
	@uv pip install -e . \
		--config-settings=cmake.define.INFERNA_ABI3=ON \
		--config-settings=wheel.py-api=cp312

build: $(LIBLAMMA)
	@uv sync --reinstall-package inferna

build-dynamic:
	@$(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

# Build four macOS xcframeworks (Ggml, LlamaCpp, Whisper, StableDiffusion)
# from the prebuilt dynamic libs under thirdparty/*/lib. Requires the
# dylib build to have run first (e.g. `make build` on macOS arm64).
xcframework:
	@$(SYSTEM_PYTHON) scripts/make_xcframework.py

remake: reset build test

# =============================================================================
# Wheel and distribution
# =============================================================================
.PHONY: stubs check-stubs
.PHONY: wheel wheel-abi3 wheel-check dist build-wheel publish publish-test check

wheel: $(LIBLAMMA)
	@uv build --wheel

wheel-abi3: $(LIBLAMMA)
	@uv build --wheel \
		--config-setting=cmake.define.INFERNA_ABI3=ON \
		--config-setting=wheel.py-api=cp312

wheel-dynamic: $(LLAMACPP)/dynamic/libllama.$(SHLIB_EXT)
	@WITH_DYLIB=1 uv build --wheel

$(LLAMACPP)/dynamic/libllama.$(SHLIB_EXT):
	@$(SYSTEM_PYTHON) scripts/manage.py build --llama-cpp --dynamic --deps-only

dist: $(LIBLAMMA)
	@uv build

build-wheel: $(LIBLAMMA)
	@uv build --wheel
	@uv pip install dist/*.whl --force-reinstall

check:
	@uv run twine check dist/*.whl
	@for whl in dist/*.whl; do \
		case "$$whl" in \
			*-macosx_11_0_*|*-manylinux*|*-win_*) ;; \
			*) echo "ERROR: $$whl is not a repaired CI wheel (expected macosx_11_0, manylinux or win)"; \
			   echo "A local build targets this machine's macOS and is not delocated; publish the CI artifacts."; \
			   exit 1 ;; \
		esac; \
	done
	@echo "OK: all wheels in dist/ are repaired CI wheels"

# abi3 and free-threaded wheels of inferna and inferna_<backend>; local
# version-specific builds (cp313-cp313) are excluded.
PYPI_WHEELS = $(wildcard dist/inferna*-cp312-abi3-*.whl dist/inferna*-cp3[0-9][0-9]t-*.whl)

publish: check
	@test -n "$(PYPI_WHEELS)" || { echo "ERROR: no release wheels in dist/"; exit 1; }
	@uv run twine upload $(PYPI_WHEELS)

publish-test: check
	@test -n "$(PYPI_WHEELS)" || { echo "ERROR: no release wheels in dist/"; exit 1; }
	@uv run twine upload --repository testpypi $(PYPI_WHEELS)

# =============================================================================
# Testing
# =============================================================================
.PHONY: test test-ft test-durations test-fast test-slow test-verbose coverage memray leaks

# Full suite — every test
test:
	@uv run pytest

# Full suite on free-threaded CPython 3.14t, in .venv-ft. A regular (not
# editable) install: pythonpath=tests keeps src/inferna/_native, the C++
# sources, from shadowing the built extension.
FT_ENV := UV_PROJECT_ENVIRONMENT=.venv-ft
test-ft:
	@$(FT_ENV) uv sync --python 3.14t --no-editable --reinstall-package inferna
	@$(FT_ENV) uv run --python 3.14t --no-sync pytest -o pythonpath=tests

# Type stubs for inferna._native, from the installed build (scripts/gen_stubs.py).
stubs:
	@uv run python scripts/gen_stubs.py

check-stubs:
	@uv run python scripts/gen_stubs.py --check

test-durations:
	@uv run pytest --durations=50 --durations-min=1.0

# Skip integration suites and tests marked @pytest.mark.slow (memory
# leak loops, very-large generations, etc.). Targets the inner loop
# during development; trades full coverage for ~2× faster turnaround.
test-fast:
	@uv run pytest -m "not slow and not integration" --durations=20 --durations-min=1.0

# Inverse of test-fast — runs only the slow / integration tests so a
# CI shard can split the workload across two parallel jobs.
test-slow:
	@uv run pytest -m "slow or integration" --durations=20 --durations-min=1.0

# Same as `test` but with `-s` so native library logs and `print()`s
# stream live. Use when debugging a hang or watching progress on a
# long run; otherwise prefer `test`.
test-verbose:
	@uv run pytest -s --durations=50 --durations-min=1.0

coverage:
	@uv run pytest --cov=inferna --cov-report html

memray:
	@uv run pytest --memray --native tests

leaks: $(MODEL)
	@uv run python scripts/leak_check.py --cycles 10 --threshold 20

# =============================================================================
# Code quality
# =============================================================================
.PHONY: lint format typecheck qa

lint:
	@uv run ruff check --fix src/ tests/ scripts/
	@uv run ruff format --check src/ tests/ scripts/

format:
	@uv run ruff format src/ tests/ scripts/

typecheck:
	@uv run mypy src/ scripts/
	@uvx ty@1.0.0 check src/

qa: lint typecheck format

# =============================================================================
# Development tools (via manage.py)
# =============================================================================
.PHONY: info bench profile bump

info:
	@$(SYSTEM_PYTHON) scripts/manage.py info

bench:
	@uv run python scripts/manage.py bench -m $(MODEL)

profile:
	@uv run python scripts/manage.py profile -m $(MODEL)

bump:
	@uv run python scripts/manage.py bump

# =============================================================================
# Cleaning
# =============================================================================
.PHONY: clean reset

clean:
	@$(SYSTEM_PYTHON) scripts/manage.py clean

reset:
	@$(SYSTEM_PYTHON) scripts/manage.py clean --reset

# Upstream llama-server, built from the llama.cpp tree inferna compiles, then
# used as the reference for the decision-model parity tests. Both run only when
# the binary is (re)built; a llama.cpp upgrade rebuilds $(LIBLAMMA) and so this.
LLAMA_SERVER := build/llama-server/bin/llama-server
UPSTREAM_CONFIGURE := cmake -S build/llama.cpp -B build/llama-server -DCMAKE_BUILD_TYPE=Release \
	-DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF \
	-DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF

.PHONY: llama-server

llama-server: $(LLAMA_SERVER)

$(LLAMA_SERVER): $(LIBLAMMA)
	@$(UPSTREAM_CONFIGURE)
	@cmake --build build/llama-server --target llama-server -j
	@INFERNA_UPSTREAM_SERVER=$@ uv run pytest tests/test_decision.py -k parity -v || { rm -f $@; exit 1; }
	@touch $@

# Upstream llama-imatrix and llama-quantize, from the same tree, as the reference
# for the imatrix quantization parity test.
LLAMA_QUANTIZE := build/llama-server/bin/llama-quantize

.PHONY: llama-quantize

llama-quantize: $(LLAMA_QUANTIZE)

$(LLAMA_QUANTIZE): $(LIBLAMMA)
	@$(UPSTREAM_CONFIGURE)
	@cmake --build build/llama-server --target llama-imatrix llama-quantize -j
	@INFERNA_UPSTREAM_BIN=$(@D) uv run pytest tests/test_imatrix.py -k llama_quantize -v || { rm -f $@; exit 1; }
	@touch $@

# =============================================================================
# Model downloads
# =============================================================================
.PHONY: download download-all

$(MODEL):
	@mkdir -p models && cd models && \
		wget https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf

$(MODEL_RAG):
	@mkdir -p models && cd models && \
		wget https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q5_K_S.gguf

$(MODEL_LLAVA):
	@mkdir -p models && cd models && \
		wget https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-gguf/resolve/main/llava-llama-3-8b-v1_1-int4.gguf && \
		wget https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-gguf/resolve/main/llava-llama-3-8b-v1_1-mmproj-f16.gguf

download: $(MODEL)
	@echo "Model downloaded: $(MODEL)"

download-all: $(MODEL) $(MODEL_RAG) $(MODEL_LLAVA)
	@echo "All models downloaded"

# Models the tests use beyond $(MODEL); each test skips when its model is absent.
HF := https://huggingface.co
MODEL_WHISPER    := models/ggml-base.en.bin
MODEL_VAD        := models/ggml-silero-v5.1.2.bin
MODEL_SDXL       := models/sd_xl_turbo_1.0.q8_0.gguf
MODEL_FLUX_VAE   := models/ae.safetensors
MODEL_SD15       := models/v1-5-pruned-emaonly.q8_0.gguf
MODEL_LAYA       := models/Laya-Q8_0.gguf
MODEL_LEV        := models/lev-Q8_0.gguf
MODEL_KEV        := models/Kev-4B-Q8_0.gguf
MODEL_WHISPER_ML := models/ggml-tiny.bin
MODEL_CONTROLNET := models/control_v11p_sd15_canny_fp16.safetensors
MODEL_VLM        := models/gemma-4-E4B-it-Q4_K_M.gguf
MODEL_VLM_MMPROJ := models/mmproj-gemma-4-E4B-it-BF16.gguf
MODEL_TTS        := models/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf
MODEL_TTS_MMPROJ := models/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf
TEST_MODELS := $(MODEL_WHISPER) $(MODEL_VAD) $(MODEL_SDXL) $(MODEL_FLUX_VAE) $(MODEL_SD15) $(MODEL_WHISPER_ML) $(MODEL_CONTROLNET) $(MODEL_VLM) $(MODEL_VLM_MMPROJ) $(MODEL_TTS) $(MODEL_TTS_MMPROJ) \
	$(MODEL_LAYA) $(MODEL_LEV) $(MODEL_KEV)

# Download to .part first so an interrupted download does not satisfy the target.
fetch = @mkdir -p models && wget -O $@.part $(1) && mv $@.part $@

$(MODEL_WHISPER):
	$(call fetch,$(HF)/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin)
$(MODEL_VAD):
	$(call fetch,$(HF)/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin)
$(MODEL_SDXL):
	$(call fetch,$(HF)/OlegSkutte/sdxl-turbo-GGUF/resolve/main/sd_xl_turbo_1.0.q8_0.gguf)
$(MODEL_FLUX_VAE):
	$(call fetch,$(HF)/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors)
# No published Q8_0 GGUF matches; convert the original checkpoint, then drop it.
# The source is not a prerequisite: it is deleted afterwards and would re-trigger the download.
SD15_SRC := models/v1-5-pruned-emaonly.safetensors
$(MODEL_SD15):
	@mkdir -p models && [ -f $(SD15_SRC) ] || { wget -O $(SD15_SRC).part \
		$(HF)/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors \
		&& mv $(SD15_SRC).part $(SD15_SRC); }
	@uv run python -c "from inferna.sd import SDType, convert_model; \
		convert_model('$(SD15_SRC)', output_path='$@.part', output_type=SDType.Q8_0)"
	@mv $@.part $@ && rm $(SD15_SRC)
$(MODEL_LAYA):
	$(call fetch,$(HF)/ggml-org/Laya-GGUF/resolve/main/Laya-Q8_0.gguf)
$(MODEL_LEV):
	$(call fetch,$(HF)/ggml-org/lev-GGUF/resolve/main/lev-Q8_0.gguf)
$(MODEL_KEV):
	$(call fetch,$(HF)/ggml-org/Kev-4B-GGUF/resolve/main/Kev-4B-Q8_0.gguf)
$(MODEL_WHISPER_ML):
	$(call fetch,$(HF)/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin)
$(MODEL_CONTROLNET):
	$(call fetch,$(HF)/comfyanonymous/ControlNet-v1-1_fp16_safetensors/resolve/main/control_v11p_sd15_canny_fp16.safetensors)
$(MODEL_VLM):
	$(call fetch,$(HF)/lmstudio-community/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf)
$(MODEL_VLM_MMPROJ):
	$(call fetch,$(HF)/lmstudio-community/gemma-4-E4B-it-GGUF/resolve/main/mmproj-gemma-4-E4B-it-BF16.gguf)
$(MODEL_TTS):
	$(call fetch,$(HF)/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf)
$(MODEL_TTS_MMPROJ):
	$(call fetch,$(HF)/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf)

.PHONY: download-test-models
download-test-models: $(TEST_MODELS)
	@echo "Test models downloaded (about 27 GB; the SD 1.5 conversion needs 4.3 GB more while it runs)"

# =============================================================================
# Backend-specific builds
# =============================================================================
.PHONY: show-backends
.PHONY: build-cpu build-cpu-dynamic build-metal build-metal-dynamic
.PHONY: build-cuda build-cuda-dynamic build-vulkan build-vulkan-dynamic
.PHONY: build-sycl build-sycl-dynamic build-hip build-hip-dynamic
.PHONY: build-opencl build-opencl-dynamic
.PHONY: wheel-cpu wheel-metal wheel-cuda wheel-vulkan wheel-sycl wheel-hip wheel-opencl
.PHONY: wheel-cpu-dynamic wheel-metal-dynamic wheel-cuda-dynamic wheel-vulkan-dynamic
.PHONY: wheel-sycl-dynamic wheel-hip-dynamic wheel-opencl-dynamic
.PHONY: wheel-metal-dynamic-abi3 wheel-cuda-dynamic-abi3 wheel-vulkan-dynamic-abi3
.PHONY: wheel-sycl-dynamic-abi3 wheel-hip-dynamic-abi3 wheel-opencl-dynamic-abi3
.PHONY: wheel-repair

show-backends:
	@echo "Current backend configuration:"
	@echo "  GGML_METAL:   $(GGML_METAL)"
	@echo "  GGML_CUDA:    $(GGML_CUDA)"
	@echo "  GGML_VULKAN:  $(GGML_VULKAN)"
	@echo "  GGML_SYCL:    $(GGML_SYCL)"
	@echo "  GGML_HIP:     $(GGML_HIP)"
	@echo "  GGML_OPENCL:  $(GGML_OPENCL)"

# Env vars to disable all GPU backends
_CPU_ONLY := GGML_METAL=0 GGML_CUDA=0 GGML_VULKAN=0 GGML_HIP=0 GGML_SYCL=0 GGML_OPENCL=0

# Static backend builds (clean, build deps as static libs, install)
build-cpu: clean
	@$(_CPU_ONLY) $(SYSTEM_PYTHON) scripts/manage.py build --all

build-metal: clean
	@GGML_METAL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-cuda: clean
	@GGML_CUDA=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-vulkan: clean
	@GGML_VULKAN=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-sycl: clean
	@GGML_SYCL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-hip: clean
	@GGML_HIP=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-opencl: clean
	@GGML_OPENCL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

# Dynamic backend builds (clean, build deps as shared libs, install)
build-cpu-dynamic: clean
	@$(_CPU_ONLY) $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-metal-dynamic: clean
	@GGML_METAL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-cuda-dynamic: clean
	@GGML_CUDA=1 CMAKE_CUDA_ARCHITECTURES=$${CMAKE_CUDA_ARCHITECTURES:-native} $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-vulkan-dynamic: clean
	@GGML_VULKAN=1 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-sycl-dynamic: clean
	@GGML_SYCL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-hip-dynamic: clean
	@GGML_HIP=1 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-opencl-dynamic: clean
	@GGML_OPENCL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

# Per-backend wheel targets. Thin wrappers around `manage.py wheel_build`,
# which owns the env-var contract (GGML_*, WITH_DYLIB,
# CMAKE_CUDA_ARCHITECTURES) and the deps-build / uv-build / wheel-repair
# pipeline. Windows users without `make` can invoke manage.py directly:
#     python scripts/manage.py wheel_build --backend cuda --dynamic --abi3
wheel-cpu:    ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend cpu
wheel-metal:  ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend metal
wheel-cuda:   ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend cuda
wheel-vulkan: ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend vulkan
wheel-sycl:   ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend sycl
wheel-hip:    ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend hip
wheel-opencl: ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend opencl

wheel-cpu-dynamic:    ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend cpu    --dynamic
wheel-metal-dynamic:  ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend metal  --dynamic
wheel-cuda-dynamic:   ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend cuda   --dynamic
wheel-vulkan-dynamic: ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend vulkan --dynamic
wheel-sycl-dynamic:   ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend sycl   --dynamic
wheel-hip-dynamic:    ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend hip    --dynamic
wheel-opencl-dynamic: ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend opencl --dynamic

wheel-metal-dynamic-abi3:  ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend metal  --dynamic --abi3
wheel-cuda-dynamic-abi3:   ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend cuda   --dynamic --abi3
wheel-vulkan-dynamic-abi3: ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend vulkan --dynamic --abi3
wheel-sycl-dynamic-abi3:   ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend sycl   --dynamic --abi3
wheel-hip-dynamic-abi3:    ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend hip    --dynamic --abi3
wheel-opencl-dynamic-abi3: ; @$(SYSTEM_PYTHON) scripts/manage.py wheel_build --backend opencl --dynamic --abi3

# =============================================================================
# Wheel repair
# =============================================================================
#
# Thin wrapper around `manage.py wheel_repair`. All per-platform / per-backend
# logic (auditwheel/delocate/delvewheel selection, exclude lists, dynamic-lib
# search paths) lives in scripts/manage.py so Windows users without `make`
# can invoke it directly: `python scripts/manage.py wheel_repair --backend cuda`.
BACKEND ?=
wheel-repair:
	@$(SYSTEM_PYTHON) scripts/manage.py wheel_repair --backend "$(BACKEND)"

# =============================================================================
# CLI tests
# =============================================================================
.PHONY: cli test-cli test-chat test-tts test-whisper

cli:
	@$(LLAMACPP)/bin/llama-cli -n 32 -no-cnv -lv 0 \
		-m $(MODEL) \
		-p "When did the french revolution begin?" \
		--no-display-prompt 2> /dev/null

test-cli:
	@uv run python -m inferna generate -m $(MODEL) \
		-c 32 \
		-p "When did the French Revolution start?"

test-chat:
	@uv run python -m inferna chat -m $(MODEL) -c 32 -ngl 99

test-tts:
	@uv run python -m inferna tts \
		-m models/tts.gguf \
		-mv models/WavTokenizer-Large-75-F16.gguf \
		-p "Hello World"

test-whisper:
	@$(WHISPERCPP)/bin/whisper-cli -m models/ggml-base.en.bin -f tests/samples/jfk.wav

# =============================================================================
# macOS-only targets
# =============================================================================
ifeq ($(IS_MACOS),1)

.PHONY: test-llama-tts test-model test-llava test-lora

test-llama-tts:
	@$(LLAMACPP)/bin/llama-tts -m models/tts.gguf \
		-mv models/WavTokenizer-Large-75-F16.gguf \
		-p "Hello World"

test-model: $(MODEL)
	@$(LLAMACPP)/bin/llama-simple -m $(MODEL) -n 128 "Number of planets in our solar system"

test-llava: $(MODEL_LLAVA)
	@$(LLAMACPP)/bin/llama-llava-cli -m models/llava-llama-3-8b-v1_1-int4.gguf \
		--mmproj models/llava-llama-3-8b-v1_1-mmproj-f16.gguf \
		--image tests/media/dice.jpg -c 4096 -e \
		-p "<|start_header_id|>user<|end_header_id|>\n\n<image>\nDescribe this image<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

test-lora:
	@$(LLAMACPP)/bin/llama-cli -c 2048 -n 64 \
		-p "What are your constraints?" \
		-m models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
		--lora models/Llama-3-Instruct-abliteration-LoRA-8B-f16.gguf

endif

# =============================================================================
# Documentation
# =============================================================================
.PHONY: docs docs-serve docs-build docs-deploy docs-clean docs-diagrams diff

docs: docs-serve

docs-serve:
	@uv run mkdocs serve

docs-build:
	@uv run mkdocs build

docs-deploy:
	@uv run mkdocs gh-deploy --force

docs-diagrams:
	@for f in docs/assets/*.d2; do \
		d2 "$$f" "$${f%.d2}.svg"; \
	done

docs-clean:
	@rm -rf site

diff:
	@git diff thirdparty/llama.cpp/include > changes.diff
