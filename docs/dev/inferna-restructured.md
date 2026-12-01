# inferna restructured: lean bindings with a native LLM layer

- Date: 2026-11-29

- Status: proposal, not started

- Base: inferna `1.0.0a0` (`0ba1d0e`), llama.cpp `b12359`, whisper.cpp `v1.9.5`, stable-diffusion.cpp `master-1094-3bad892`

## 1. Context

Three sibling projects wrap the same upstream pins.

| Project | Binding | Role |
|-|-|-|
| cyllama | Cython | Batteries included: LLM, agents, RAG, servers, integrations |
| chimera | nanobind over `chimera.hpp` | C++ application and library; Python bindings are host-only (`docs/dev/combine_archives.md` S1) |
| inferna | nanobind | This document |

inferna currently copies cyllama's design. Its Python above the bindings has drifted: `api.py` differs from cyllama's by about 1700 lines. cyllama `1.0.0a1` carries about 50 Fixed/Security entries. About 35 of them are in layers inferna duplicates (agents, servers, RAG, `api`). Each has to be re-derived by hand.

cyllama already serves the batteries-included user. inferna does not need to.

## 2. Decision

inferna becomes a lean, typed, free-threading binding for llama.cpp, whisper.cpp and stable-diffusion.cpp. It has a high-level layer written in C++ (option 2), modelled on the shape of `chimera.hpp`. No code is shared with chimera.

Option 2 was chosen over the alternatives for these reasons:

- **Over linking libchimera (option 1a).** libchimera is static-only. It also compiles the SQLite and sqlite-vec amalgamations, the vector store, RAG serving and chat persistence (`src/chimera/CMakeLists.txt:41-100`), which inferna would ship unused.

- **Over splitting libchimera first (option 1b).** That needs a refactor in another repo, of unknown size, before inferna can start.

- **Over a slimmed Python layer (option 3).** A generation loop in Python keeps shared state in Python objects. That is the hardest state to make correct under free-threading.

The cost of option 2 is that chimera and inferna will drift. `chimera.hpp` is 658 lines, so the duplicated part is small. Revisit 1b if chimera splits its library on its own.

## 3. Goals

1. **Free-threading** on CPython 3.13t and 3.14t, where upstream allows it.

2. **A native LLM layer.** Generation, sampling, chat templating and embedding run in C++ without the GIL.

3. **Zero-copy arrays** for logits, embeddings, audio and images, with no numpy dependency.

4. **Choose your modules.** llama, whisper and sd stay separable at build time, with no import cost for an unused module.

5. **Complete typing.** Generated `.pyi` stubs, checked in CI.

6. **A small codebase.** About 21k lines leave the package (section 8).

Non-goals:

- API compatibility with cyllama or with inferna `1.0.0a0`.

- Agents, RAG, vector stores, MCP, ACP, LangChain and OpenAI adapters. Users needing these go to cyllama.

- Separate PyPI distributions per backend (section 5.3).

## 4. Target architecture

```text
inferna._native            one nanobind extension, FREE_THREADED
  .llama                   low-level llama.h / mtmd.h bindings
  .whisper                 low-level whisper.h bindings      (WITH_WHISPER)
  .sd                      low-level stable-diffusion.h      (WITH_STABLEDIFFUSION)
  .core                    C++ high-level handles (section 6)
inferna                    thin Python: re-exports, iterators, async adapters, typing
inferna.cli                CLI entry points (generate, transcribe, sd)
```

Dependency rule: Python modules import `_native`, never the reverse. `inferna.llama`, `inferna.whisper` and `inferna.sd` never import each other. A test enforces both rules from the AST.

### 4.1 Source layout

```text
src/inferna/
  _native/
    module.cpp             NB_MODULE(_native); registers enabled submodules
    llama/*.cpp            from llama/_llama_native*.cpp
    whisper/*.cpp          from whisper/_whisper_native.cpp
    sd/*.cpp               from sd/_sd_native.cpp
    core/
      model.hpp/.cpp       Model, ModelOptions
      session.hpp/.cpp     Session: context, KV cache, generate
      sampler.hpp/.cpp     SamplerOptions -> llama_sampler chain (one builder)
      chat.hpp/.cpp        chat template rendering
      embedder.hpp/.cpp
      transcriber.hpp/.cpp
      image_gen.hpp/.cpp
      bind.cpp             nanobind bindings for core
  __init__.py
  llama.py whisper.py sd.py  thin Python facades
  _stream.py               TokenStream iterator, async adapter
  cli/
```

## 5. Native build

### 5.1 One extension, one ggml

inferna builds four extensions today. `_llama_native` and `_whisper_native` both link `--whole-archive ${_GGML_LIBS}` on Linux static builds (`CMakeLists.txt:676`, `:803`). A process that imports both holds two copies of ggml, each with its own backend registry. This has not been tested for a fault. It is still the wrong base for free-threading and for shared GPU state.

The new build links ggml once into `_native`. llama, whisper and sd become nanobind submodules (`m.def_submodule`). `_httplib` is removed with the Python servers (section 8). stable-diffusion.cpp can no longer link its vendored ggml fork (`SD_USE_VENDORED_GGML`), so static GPU builds lose its fork-only features: INT8 ConvRot, native FP8 and SageAttention.

### 5.2 Choosing modules

- `WITH_WHISPER` and `WITH_STABLEDIFFUSION` stay as CMake options and env vars. They already exist (`CMakeLists.txt:8-9`).

- A disabled module is absent from `_native`. Its Python facade raises `ImportError` naming the build flag.

- `inferna.whisper` and `inferna.sd` initialise their upstream state on first use, not at `import inferna`.

### 5.3 Why not one wheel per backend

Separate `inferna-llama`, `inferna-whisper` and `inferna-sd` wheels need either one ggml copy per wheel, the fault in 5.1, or a shared `inferna-ggml` wheel. That wheel needs exact version pins, run-path work on 3 OSes and about 3x the GPU CI legs. Revisit when a user needs a GPU install without whisper or sd.

### 5.4 Wheel matrix

| Wheel | Python | Notes |
|-|-|-|
| `cp312-abi3` | 3.12+ (GIL builds) | `INFERNA_ABI3=ON`, already supported |
| `cp313t`, `cp314t` | free-threaded builds | The limited API is not available on free-threaded builds before a stable ABI for them (proposed in PEP 803; check status before relying on it) |

The free-threaded wheels ship CPU and one GPU backend first, CUDA by default. The other GPU backends follow once the stress tests in 7.4 pass on them.

## 6. The C++ high-level layer

### 6.1 Objects

| Class | Owns | Thread rule |
|-|-|-|
| `Model` | `llama_model`, vocab, chat template | Immutable after load. Shared by any number of threads |
| `Session` | one `llama_context`, KV cache, sampler | One caller at a time, enforced by `nb::lock_self()` |
| `Embedder` | `Model` + embedding context | Same as `Session` |
| `Transcriber` | `whisper_context` | Same as `Session` |
| `ImageGenerator` | `sd_ctx_t` | Same as `Session`; see 7.3 for process-wide callbacks |

`chimera::Llama` puts the model and the context in one object. inferna separates them because llama.cpp supports one model with several contexts. N threads then share one copy of the weights, each thread using its own `Session`.

### 6.2 Generation

`Session::generate(prompt, GenerateOptions)` runs fully in C++:

1. Tokenize, then find the longest prefix shared with the cached tokens. Drop the KV entries after it. Recurrent models clear the cache.

2. Decode the remainder in `n_batch` chunks. Validate `n_batch` and `n_ubatch` before calling `llama_decode`, which `GGML_ASSERT`s on oversize batches.

3. Sample with the chain from `sampler.cpp`. That builder is the only one. cyllama found six separate builders and fixed bugs in each (cyllama `1.0.0a1`, `build_sampler`).

4. Stop on EOG, stop strings or `max_tokens`. Report `finish_reason` as `stop` or `length`.

5. Check a `std::atomic<bool>` cancel flag between tokens. `Session::cancel()` sets it from any thread without the lock.

The loop holds no GIL. It takes Python's thread state only to call a Python token callback.

### 6.3 Streaming

- **Callback form.** `generate(..., on_token=fn)` calls `fn(piece)` with UTF-8-complete pieces. The callback is called with the thread state attached and may raise. A raise cancels generation and re-raises from `generate`.

- **Iterator form.** `Session.stream(...)` returns a `TokenStream`. A C++ worker produces pieces into a bounded queue. `__next__` waits on that queue with the GIL released. Closing the stream early, or garbage-collecting it, sets the cancel flag and joins the worker. That is the fix cyllama `1.0.0a1` made for `AsyncLLM.stream`, built in here.

- **Async.** `AsyncSession` wraps `TokenStream` in an executor in about 50 lines of Python. No event loop code is in C++.

### 6.4 Chat templates

Today inferna renders templates with vendored jinja2 (`src/inferna/_vendor/`, `_internal/chat_template.py`). In C++ there are two choices:

- Link llama.cpp's `common` library and use its chat-template engine. This is the same renderer as `llama-server`, and drops the vendored jinja2. It adds `llama-common`, which inferna does not link today.

- Keep jinja2 rendering in Python and pass the rendered prompt to `generate`. This adds no new link dependency, but the GIL is held during rendering.

Recommendation: `common`. Compile once per template text, which is cyllama's fix (`Chat templates compile once`).

### 6.5 Return types

| Data | Type |
|-|-|
| Logits, embeddings | `nb::ndarray<float, nb::ndim<1 or 2>>`, no framework. It supports the buffer protocol and DLPack, so numpy, torch and jax take it without a copy. `test_no_numpy.py` stays valid |
| Audio input | accepts any 1-D float32 buffer |
| SD images | `nb::ndarray<uint8_t, nb::shape<-1,-1,-1>>` shaped (h, w, c) |
| Text | `str`; detokenize keeps leading whitespace |

Ownership: each array holds a capsule owning a heap copy. Pointers into llama.cpp's internal buffers are invalid after the next decode, so they are never exported.

## 7. Free-threading

### 7.1 Rules

1. Build `_native` with `nanobind_add_module(... FREE_THREADED)`. The module declares `Py_MOD_GIL_NOT_USED`.

2. Every method that touches an upstream context takes `nb::lock_self()`.

3. `Model` is immutable after construction. Mutations on it (LoRA load, control vectors) take an `nb::ft_mutex`.

4. Global upstream state is initialised once with `std::call_once`. That state is `llama_backend_init`, `ggml_backend_load_all`, the log callback and the sd progress callbacks.

5. Every upstream call that can run longer than about 1 ms releases the GIL: load, decode, encode, sample, transcribe, generate image.

6. Close order is enforced in C++. A `Session` holds a `std::shared_ptr` to its `Model`, so a model cannot be freed under a live context. This is cyllama's close-order fix, enforced by construction.

Phase 4 departs from rules 2-4 for the low-level bindings:

- Rule 2 uses a per-object C++ flag (`inferna::Busy`), not `nb::lock_self()`. A free-threaded critical section is suspended while the thread is detached, so it does not cover a call under `gil_scoped_release`. A second caller raises, as the whisper and sd locks already did.

- Rule 3: control vectors are per context, so they take the context flag. LoRA loading takes the model's `nb::ft_mutex`.

- Rule 4 uses `nb::ft_mutex`, not `std::call_once`. `ggml_backend_load_all` must stay callable after plugins are installed, and `llama_backend_free` can follow `llama_backend_init`.

- Rule 6 already held: every child wrapper keeps a reference to its `LlamaModel`, which has no `close()`.

### 7.2 Input guards

Under free-threading a bad input or a race is a segfault, not an exception. cyllama `1.0.0a1` added these guards. They are ported into the low-level bindings and `core`:

- `decode`/`encode` over `n_batch`, or over `n_ubatch` for non-causal attention.

- An invalid grammar or a missing root rule.

- Token ids outside the vocabulary.

- Closed or unbound handles, and `None` arguments.

- `GGUFContext` ids out of range.

- `LlamaBatch` with negative sizes.

- SD list setters keep the old value when they raise.

- mtmd output buffer dimensions.

### 7.3 Upstream limits

- `whisper_context`: independent per instance. `whisper_full` is not re-entrant on one context.

- stable-diffusion.cpp: `sd_set_progress_callback` and `sd_set_log_callback` are process-wide. inferna already offers a per-context progress callback. Under free-threading the process-wide hooks dispatch to the context running on the current thread, using a thread-local. Two `ImageGenerator`s on two threads then each see only their own events.

- ggml backends: CUDA and Vulkan contexts per device are created by ggml. inferna has not verified concurrent `llama_context` use on one GPU. The stress test (7.4) must run on each GPU backend before its free-threaded wheel ships.

### 7.4 Tests

- `tests/ft/` runs only on a free-threaded interpreter.
  - N threads, one `Model`, N `Session`s, fixed seeds. Outputs must equal the single-threaded outputs.

  - Concurrent `close()` and `generate()` on one `Session`: either completes or raises, never crashes.

  - `cancel()` from another thread during `generate()` and `stream()`.

- A ThreadSanitizer build of `_native` runs `tests/ft/` in CI on Linux CPU.

- `sys._is_gil_enabled()` is asserted `False` after `import inferna`. That catches a submodule that re-enables the GIL.

## 8. What leaves the package

| Removed | Lines | Where users go |
|-|-|-|
| `agents/` (incl. ACP, MCP, JSON-RPC, workflow) | 12,729 | cyllama |
| `rag/` | 6,323 | cyllama |
| `integrations/` (LangChain, OpenAI adapters) | 1,213 | cyllama |
| `llama/server/python.py`, `embedded.py`, `_httplib.cpp` | 1,792 | `launcher.py` (upstream `llama-server`) |
| `_internal/mcp_facade.py`, `function_calling.py`, `response_cache.py` | 634 | cyllama |
| `_vendor/jinja2`, `_vendor/markupsafe` | vendored | replaced by `common` (6.4) |

Kept and moved:

- `api.py` (2,979 lines): replaced by `core` plus a thin facade. `GenerationConfig`, `Response` and logprobs keep their meaning under new types.

- `batching.py`: becomes `Session.generate_batch` over one context with several sequences.

- `memory.py` (GPU-layer estimation), `llama/decision.py`, `llama/tts.py`, `llama/_speculative.py`: kept. Each moves to C++ only when a profile shows Python time in its loop.

- `llama/server/launcher.py`: kept. It manages an upstream `llama-server` process and has no generation code. Passing the key as `LLAMA_API_KEY` is the cyllama fix to port here.

inferna `1.0.0a0` is a pre-release, so the removal ships without a deprecation cycle. The CHANGELOG lists each removed module and its cyllama equivalent.

## 9. Fixes from cyllama 1.0.0a1 still in scope

| Area | Fixes |
|-|-|
| Bindings | Section 7.2, plus GIL release on model load, context creation and mtmd init/encode |
| CLIs | `transcribe` applies its flags, uses physical cores, downmixes stereo; `sd` passes video flags and defaults img2img size to the input |
| Build and release | `[commits]` pins in `versions.toml`; pinned build and repair tools; `-fstack-protector-strong`, `_FORTIFY_SOURCE=2`, full RELRO; `audit_wheel.py` on every leg; `GGML_NATIVE=OFF` forwarded to whisper and sd; `manage.py bump` PEP 440 and refusal outside the repo; macOS target 11.0 |
| Downloads | Paths confined to the cache, safe repo names, `Authorization` dropped on cross-host redirect, `If-Range` on resume, Docker blob digest check (`llama/_python_helpers.py`) |

Fixes to removed modules are not ported. Fixes to `api.py` and the servers are covered by the redesign: one sampler builder, prefix reuse, chunked decode, stream cancellation, `finish_reason`.

## 10. Phases

Each phase ends with `make test` green.

1. **Port the in-scope fixes (section 9)** to the current code. This hardens the base before restructuring and does not depend on the rest of the plan.

2. **Remove the section 8 modules.** Delete their tests. Add the import-direction test.

3. **One extension.** Merge the native modules into `_native` with submodules and one ggml. Keep the Python API unchanged in this phase. Exit: an import of llama plus whisper shows one ggml backend registry.

4. **Free-threading for the low-level bindings.** Apply 7.1 rules 1-6 and the 7.4 tests. Ship `cp313t` and `cp314t` CPU wheels.

5. **The `core` layer.** Build `Model`, `Session`, sampler, chat, streaming and embedder. Replace `api.py` with the thin facade.

6. **Transcriber and ImageGenerator in `core`.** Wire in the sd thread-local callback dispatch.

7. **Zero-copy returns and stubs.** Add `nb::ndarray` returns, generate `stubgen` output, and check the stubs in CI.

8. **GPU free-threaded wheels**, one backend at a time, each gated on 7.4.

Phases 4 and 5 can overlap once phase 3 lands.

## 11. Risks

- **The project's identity depends on goals 1-3.** Without free-threading, the native layer and zero-copy, inferna is one more binding next to llama-cpp-python's low-level module, pywhispercpp and stable-diffusion-cpp-python.

- **Upstream thread safety is unproven** for concurrent contexts on one GPU (7.3). A backend that fails 7.4 ships GIL-only.

- **cyllama fixes stop applying as patches.** Each becomes an idea to re-check against `core`. Mitigation: read cyllama's CHANGELOG at each pin bump. `tests/test_llama_api_coverage.py` keeps llama.h coverage honest.

- **Linking `common` adds code** that changes with every llama.cpp pin. It is the same dependency `llama-server` uses, so the breakage shows up upstream first.

- **chimera and inferna drift** in their high-level shape. The shared part is small (section 2). It is not tracked.

## 12. Open questions

1. Are the low-level `inferna.llama`, `inferna.whisper` and `inferna.sd` bindings public API with a stability promise, or `_native` internals?

2. Should `launcher.py` stay in inferna, or move to cyllama with the other servers?

3. `common` or vendored jinja2 for chat templates (6.4)?

4. Which GPU backend gets the first free-threaded wheel?
