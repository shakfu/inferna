# TODO

## Critical

## High

- [ ] **Ctrl-C does not interrupt `inferna.sd` generation** ([#8](https://github.com/shakfu/inferna/issues/8)) -- `generate_image()` is a single blocking C call with no abort path; the LLM cancellation work in `0.2.14` does not transfer (separate compute graph). Fix is gated on upstream PR [leejet/stable-diffusion.cpp#1124](https://github.com/leejet/stable-diffusion.cpp/pull/1124) which adds `sd_cancel_generation(sd_ctx, sd_cancel_mode_t)`. Once that merges and `--sd-version` bumps to a release containing it: extend `stable_diffusion.pxd` with the enum + extern, add `SDContext.cancel(mode)` and `SDContext.install_sigint_handler()` mirroring the LLM helpers (`src/inferna/api.py` `_SigintHandle`), wire into the inferna-desktop sidecar's `asyncio.CancelledError` path. Tests in `tests/test_sd_cancel.py` modeled on `tests/test_cancel.py`. #bugs

- [ ] **Make `WhisperContext.close` idempotent.** `_native/whisper/whisper.cpp` calls `s.ensure_valid()` before the null check, so a second close raises `RuntimeError` instead of being a no-op. Drop the `ensure_valid()` and gate cleanup on `s.ctx != nullptr`; keep the busy guard and the open-`WhisperState` check that follow it. #hardening-small-bugs-ergonomic-gaps

- [ ] **Expose KV-cache control on `LLM`.** Half-day. Native bindings exist (`memory_seq_rm`, `memory_seq_pos_max`, `memory_seq_cp`, `memory_seq_keep`, `memory_seq_add`); `LLM` only uses them internally for the prompt-cache layer. Public surface (`LLM.kv.drop`, `LLM.kv.copy`, `LLM.kv.pos_max`) unblocks user-built prompt caches and multi-conversation slot reuse. #p1-high-impact

## Medium

- [ ] **File the upstream issue drafts.** 13 drafts in `docs/dev/issues/` (index: `README.md`), each checked against the upstream default branch on 2026-10-06. Search for duplicates first; file `whisper-decode-unchecked-n-tokens` (heap overflow) and `sd-convert-null-tensor-type-rules` (segfault) first. inferna guards every one in its bindings except the imatrix `exit(1)`. #upstream

- [ ] **Untested success paths.** Two bindings have never run against a real model. (1) `ADetailer.detail()`: needs a YOLOv8 detector converted with stable-diffusion.cpp's `scripts/convert_yolov8_to_safetensors.py` (requires `ultralytics` and `torch` once); the test skips without `models/face_yolov8n.safetensors`. (2) The non-causal media-chunk check in `MtmdContext.eval_chunks`: needs gemma3, or gemma4 other than E2B/E4B (E4B is causal on images). #testing

- [ ] **imatrix collection can `exit(1)` the process.** stable-diffusion.cpp calls `exit(1)` when collected activation sizes disagree with stored ones (collecting for SD 1.5 after SDXL in one process, or after loading another model's imatrix); the binding cannot intercept it. Documented in `docs/stable_diffusion.md`; upstream draft `docs/dev/issues/sd-imatrix-exit-in-library.md`. If upstream declines, add `collect_imatrix(model_path, prompts, out_path)` that collects in a subprocess. #hardening-small-bugs-ergonomic-gaps

- [ ] **Unbound mtmd and gguf API.** `tests/test_llama_api_coverage.py` lists each with a reason: 42 mtmd functions in five groups (batch encoding, audio generation, video input, chunk copy/serialization, image-token introspection), 12 gguf functions (raw-pointer access, tensor writing). Each group needs its own API design; audio generation is the largest. #coverage-bindings-worth-filling-in

- [ ] **Unbound llama params fields.** `KNOWN_UNBOUND_FIELDS` in `tests/test_llama_api_coverage.py`: `llama_context_params.ctx_other` (second context for MTP drafting; needs a lifetime design), `llama_model_params.devices`, `llama_model_quantize_params.tt_overrides` / `prune_layers`, and the `cb_eval` graph callbacks. #coverage-bindings-worth-filling-in

- [ ] Performance regression detection -- CI-integrated baseline capture/comparison to catch speed or memory regressions across commits #medium-priority

- [ ] Structured logging system (JSON output option) #medium-priority


- [ ] **Composite actions for repeated toolchain setup** -- llama.cpp factors into `.github/actions/{windows-setup-cuda,linux-setup-vulkan,windows-setup-rocm,unarchive-tar,get-tag-name}/action.yml` and reuses them across `build-vulkan.yml`, `release.yml`, `build-cache.yml`. inferna duplicates the Vulkan-SDK pwsh install (~15 lines) and a version-reading Python snippet (`build-cibw.yml:234-239`, `build-gpu-wheels.yml:664-670`). Extract `.github/actions/setup-vulkan-windows` and `.github/actions/get-version` #ci-workflows

- [ ] **Reusable `workflow_call` smoke-test** -- inferna's wheel-find + venv + import + inference block is duplicated across all three workflow files with minor variations. Wrap `scripts/rwt.py` in `.github/workflows/_smoke-test.yml` with `on: workflow_call` (inputs: `artifact-name`, `runs-on`, `run-inference`) and delete ~200 lines of duplication #ci-workflows

- [ ] **Use `manage.py wheel_repair` in `CIBW_REPAIR_WHEEL_COMMAND_*`** -- the per-backend `--exclude` / `--include` / `--no-dll` lists are now duplicated between `scripts/manage.py do_wheel_repair` and the workflow YAMLs (`_gpu-build-{cuda,rocm,sycl,vulkan-linux,cuda-windows,vulkan-windows}.yml`). Replace each `CIBW_REPAIR_WHEEL_COMMAND_<PLAT>` block with `python {project}/scripts/manage.py wheel_repair --backend <b> --dest-dir {dest_dir} {wheel}` so manage.py is the single source of truth and exclude-list drift is impossible. Prerequisite: add `--dest-dir` arg to `do_wheel_repair` (currently writes to `dist/` only). Leave `CIBW_BEFORE_BUILD` and the cibuildwheel orchestration untouched -- cibuildwheel still owns the Python matrix, manylinux containers, and macOS arch handling. #ci-workflows

- [ ] **Windows SYCL (Intel Arc + Xe)** -- Linux SYCL is shipped (`build_sycl` in `build-gpu-wheels-abi3.yml:319`, wheel name `inferna-sycl`). Windows SYCL still pending: follows the same pattern as windows-cuda/vulkan -- download prebuilt, synthesize `.lib` via existing `_generate_import_libs()`, `delvewheel --include ggml-sycl.dll` with `--no-dll` for `sycl[78].dll`, `pi_level_zero.dll`, `pi_opencl.dll`, `svml_dispmd.dll`, `libmmd.dll`, `libiomp5md.dll` (user-installed Intel oneAPI runtime). Build-time dep: Intel oneAPI DPC++ on the Windows runner -- use `oneapi-src/setup-oneapi` or similar. Needs `_release_asset_name()` + `_dylib_names` extended to recognize Windows SYCL assets #wheel-coverage-additional-backend-variants

- [ ] **Windows HIP Radeon (AMD GPUs)** -- upstream ships `llama-b8893-bin-win-hip-radeon-x64.zip`. Same download+synthesize+delvewheel pattern; `--include ggml-hip.dll`, `--no-dll` for `amdhip64_6.dll`, `hipblas.dll`, `rocblas.dll`, `amd_comgr_*.dll` (user-installed AMD HIP SDK / Adrenalin runtime). Main obstacle: AMD HIP SDK Windows install on CI has no compact GitHub Action -- needs manual `Invoke-WebRequest` of AMD's installer (~2-3 GB) plus silent-install args, or a `choco install` package if one exists. Highest effort of the three Windows GPU gaps #wheel-coverage-additional-backend-variants

- [ ] **Linux ROCm 7.2 prebuilt** -- upstream now ships `llama-b8893-bin-ubuntu-rocm-7.2-x64.tar.gz`. Current `build_rocm` job compiles ROCm 6.3 from source (20-40 min); switching to the prebuilt would cut CI time dramatically. Tradeoff: constrained to upstream's arch list (we currently target `gfx90a;gfx942;gfx1100` explicitly). Evaluate whether upstream's default architectures are acceptable before committing #wheel-coverage-additional-backend-variants

- [ ] **ARM64 variants** -- growing relevance (Copilot+ PCs, Ampere/Graviton clouds, Apple Silicon KleidiAI). No CI job builds `ubuntu-24.04-arm` or `windows-11-arm` wheels; upstream ships `ubuntu-arm64`, `ubuntu-vulkan-arm64`, `win-cpu-arm64`, `macos-arm64-kleidiai`. Needs its own wheel variant names and separate investigation of build-time toolchain availability on ARM runners #wheel-coverage-additional-backend-variants

- [ ] **Return `None` for failed slots in `generate_with_params`.** `_native/sd/sd.cpp` wraps null-data results as stub `SDImage` objects mixed in with valid ones; only signal is a `warnings.warn`. Returning `None` for invalid slots makes `len(images) != batch` mean what it should. #hardening-small-bugs-ergonomic-gaps

- [ ] **Bind whisper callbacks.** `whisper_full_params` exposes `new_segment_callback`, `progress_callback`, `encoder_begin_callback`, `abort_callback` — none are bound. SD module already has the analogous pattern; mirror it. #coverage-bindings-worth-filling-in

- [ ] **Decide composition-vs-subclass for SD wrappers.** `SDImage` uses composition citing nanobind dealloc constraints (`stable_diffusion.py:156-158`); `SDContext`, `SDContextParams`, `SDSampleParams`, `SDImageGenParams` subclass the native types. Either the SDImage rationale applies to all of them or none. Pick one and apply uniformly. #refactor-convention-drift

- [ ] **Migrate enum exports to `nb::enum_` (or document why flat ints are required).** Currently every llama enum lives in three places — `llama.h`, `_native/llama/enums.cpp` flat exports, and `llama_cpp.py` re-aliases — so each new upstream enum needs three coordinated edits. The MTMD TU's `nb::enum_<MtmdInputChunkType>().value(...).export_values()` is the cleaner reference. #refactor-convention-drift

- [ ] **Add `tests/test_llama_native.py`.** Direct-surface coverage for symbols the integration tests skip: `LlamaModelKvOverride`/`TensorBuftOverride`, `GgmlBackend*` info, threadpool `attach`/`detach`, `chat_builtin_templates`, TTS helpers, `set_log_callback`. #refactor-convention-drift

- [ ] **Validate ggml header consistency across translation units.** `_native/whisper/whisper.cpp` and `_native/sd/sd.cpp` forward-declare ggml backend APIs while `_native/llama/llama.cpp` includes the full ggml headers. Currently consistent, but check for cross-TU ABI drift on each upstream ggml header bump. #pre-existing-tu-consolidation

- [ ] **Rebuild `cli.py` sampler chain.** `src/inferna/llama/cli.py` registers ~50 llama.cpp-compatible sampling flags (`--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--mirostat`/`--mirostat-ent`/`--mirostat-lr`, `--logit-bias`, `--temp`, `--seed`, …) and then ignores all of them at line 398 in favour of a hardcoded `self.sampler.add_greedy()` (the comment "start with greedy for simplicity" makes the gap explicit). Right fix: extract a shared `_internal/sampler_build.py::build_sampler(config, vocab)` helper that both `LLM._create_sampler` and the CLI consume, then replace the CLI's hardcoded greedy with a `build_sampler()` call driven from the parsed flags. Also decide `--logit-bias`'s string format (currently `type=str, default=""` and unparsed) — `id+bias,id+bias,...` per llama.cpp upstream, or JSON for OpenAI parity. Add CLI integration test per flag. Half-to-full day. #p2-useful-features-half-day-each

- [ ] **Speculative decoding ergonomics.** `_speculative.py` exists and is functional but users have to hand-wire it. Add `LLM.enable_speculative(draft_model_path, n_draft=8)` convenience. Optional sibling-finder helper that resolves a smaller HF variant for a given main model. Print acceptance-rate stats on close so users can tune `n_draft`. #p2-useful-features-half-day-each

- [ ] **Whisper VAD convenience.** `WhisperVadContext` (standalone Silero VAD) is bound but no Python helper for "transcribe-with-VAD-segmentation". Build `transcribe_with_vad(audio, ...)` that pre-segments via VAD and stitches segment outputs. Sits next to `WhisperStreamer` in `whisper/streaming.py` (or sibling `vad.py`). #p2-useful-features-half-day-each

- [ ] **RoPE / YaRN scaling exposure.** `LlamaContextParams` carries the fields natively; expose on `GenerationConfig` (`rope_freq_base`, `rope_freq_scale`, `yarn_*`). Required for users running NTK-aware long-context configs. #p2-useful-features-half-day-each

- [ ] Async embedding generation (`Embedder.embed_batch_async()`) #medium-priority

## Low

- [ ] stable-diffusion.cpp uses compile-time `#ifdef SD_USE_CUDA` for backend selection instead of dynamic `ggml_backend_load_all()` like llama.cpp and whisper.cpp -- propose dynamic backend discovery upstream or patch locally for consistency #wheel-packaging

- [ ] **Linux OpenVINO (Intel CPU accelerator)** -- upstream ships `llama-b8893-bin-ubuntu-openvino-2026.0-x64.tar.gz` as a new backend. Would require inferna-side integration work (build flags, runtime loader, backend detection in `build_config.json`) on top of the wheel packaging. Lower priority until there's user demand #wheel-coverage-additional-backend-variants

- [ ] **Separate SDK caches from `thirdparty/` build-artifact caches** -- llama.cpp's `build-cache.yml` caches SDK install dirs (`C:\Program Files\AMD\ROCm`, `./vulkan_sdk`, `./openvino_toolkit`) under keys scoped to `HIPSDK_INSTALLER_VERSION`, separate from compile caches. inferna's single `deps-<backend>-<linkmode>` key mixes SDK install with built artifacts, so a `manage.py` edit invalidates cached SDK binaries too. For `build-gpu-wheels.yml`: consider `--manylinux-image` with pre-built CUDA/ROCm image, or a container-volume trick to cache `/usr/local/cuda` #ci-workflows

- [ ] **Monotonic `b<commit-count>` build-tag scheme** -- llama.cpp's `get-tag-name/action.yml` uses `fetch-depth: 0` + `git rev-list --count HEAD` to produce `b${BUILD_NUMBER}` on `master`, `${branch}-b${count}-${sha7}` on branches. Lets every CI-built wheel be distinguishable without bumping `pyproject.toml` version on every pre-release. Apply in `build-cibw.yml` / `build-gpu-wheels.yml` upload steps #ci-workflows

- [ ] **Replace per-token `LlamaBatch` alloc in `Speculative.draft`.** `_speculative.py` `_decode_draft` constructs a fresh native batch each loop iteration; the project ships `BatchMemoryPool` in `_python_helpers.py` for exactly this. Pure perf, not correctness. #hardening-small-bugs-ergonomic-gaps

- [ ] **Better `from_numpy` error for non-2D/3D inputs.** `_native/sd/sd.cpp` falls through to a bare nanobind cast error on 4D+ arrays. Add an explicit `if ndim not in (2, 3): raise ValueError(...)`. #hardening-small-bugs-ergonomic-gaps

- [ ] **Tidy `chat_apply_template` second-call buffer size.** `_native/llama/llama.cpp` passes `required` (not `(int) buf.size()`) as the buffer size. Cosmetic — current behaviour is fine because the result is constructed with explicit length — but worth fixing. #hardening-small-bugs-ergonomic-gaps

- [ ] **Consolidate `LlamaBatch.set_batch` / `add_sequence` fill loops** in `src/inferna/_native/llama/llama.cpp`. Both methods duplicate the per-token `pos` / `seq_id` / `n_seq_id` / `logits` / `token` assignment; factor the inner loop into a single helper parameterized by starting offset and `seq_id`. #pre-existing-tu-consolidation

- [ ] **`__all__` everywhere.** Public modules (`inferna/__init__.py`, `api.py`, `llama/llama_cpp.py`, `whisper/whisper_cpp.py`, `sd/stable_diffusion.py`) lack `__all__`. Add it so the public/private boundary is explicit and `from inferna import *` is well-defined. #p3-polish-cleanup

- [ ] **`@overload` on `LLM.__call__`.** Returns `Response | Iterator[str]` depending on `stream=`; static checkers can't narrow without overloads. Add `@overload` for `stream=True` → `Iterator[str]` and `stream=False` → `Response`. #p3-polish-cleanup

- [ ] **Centralize defaults.** Same numeric default appears in 3-4 places (`DEFAULT_MAX_TOKENS=512` in `defaults.py` vs `n_predict=32` in `simple()` etc.). Single source in `defaults.py`; CLI/api modules import constants. #p3-polish-cleanup

- [ ] **Common exception base.** `ValueError` / `RuntimeError` with no shared base. Add `InfernaError` so users can write a single `except` that catches "library errors only". #p3-polish-cleanup

- [ ] **Generator return-type annotations.** Several `Iterator[str]` that are actually `Generator[str, None, None]`. Mostly cosmetic. #p3-polish-cleanup

- [ ] **Frozen dataclasses.** `GenerationStats`, `Response` (immutable in practice) could be `frozen=True`. Surfaces accidental mutation. (`TokenLogprob`, `TopLogprob`, `StreamSegment` already frozen.) #p3-polish-cleanup

- [ ] **Context manager on `WhisperContext`.** It lacks `__enter__`/`__exit__`; `SDContext` has them. Native cleanup works either way; explicit is better. #p3-polish-cleanup

- [ ] **Centralize sampler log routing.** `Sampler.print_perf_data()` goes to stdout. Pipe through `logging` so deployments capture them. #p3-polish-cleanup

- [ ] **Naming: `ngl` vs `n_gpu_layers`.** `simple()` uses `ngl`; everything else uses `n_gpu_layers`. Pick one form per layer (long names in code, short flags only in CLI) and document. #p3-polish-cleanup

- [ ] **Whisper wildcard import.** `whisper/whisper_cpp.py` does `from inferna._native.whisper import *` while `llama/llama_cpp.py` enumerates explicitly. Standardize on enumeration + `__all__`. #p3-polish-cleanup

- [ ] **Thread-safety docs.** `WhisperContext` / `SDContext` say nothing about thread safety; one-line "not thread-safe; one context per thread" docstring matches what `LLM._busy_lock` documents. #p3-polish-cleanup

- [ ] **Model registry / `inferna.list_models()`.** Cache parsed GGUF metadata under `~/.cache/inferna/`. Quality-of-life. #p4-nice-to-have

- [ ] **Observability / OpenTelemetry.** Span generation around `_generate_stream`, structured server logs, sampler perf via logger. Cheap but not structural. #p4-nice-to-have

- [ ] **Stable-diffusion gaps.** ControlNet (high-level wrappers); async `convert_model`; inpainting mask helpers. #p4-nice-to-have

- [ ] **Whisper language-detection confidence.** `WhisperContext.full_lang_id()` returns the id; pair with the score so callers can threshold. #p4-nice-to-have

- [ ] **Tighten GBNF whitespace rule.** The grammar's `space ::= | " " | "\n"{1,2} [ \t]{0,20}` allows up to 22 whitespace chars per separator. Sampling can drown in pretty-print whitespace, occasionally truncating mid-structure under `max_tokens`. Tighten upstream in `inferna.utils.json_schema_to_grammar` and confirm no regression in the structured-output tests. #p4-nice-to-have

