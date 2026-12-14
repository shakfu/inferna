# Patches

Local fixes to the vendored C++ dependencies, applied to the cloned source tree
before every build by `Builder._apply_source_patches()` in
`scripts/manage.py`.

Two globs are applied, in this order:

- `ggml-*.patch` — fixes to upstream ggml, applied to llama.cpp's and
  whisper.cpp's trees. Not applied to stable-diffusion.cpp, which compiles
  llama.cpp's already-patched tree.
- `<project>-*.patch` — fixes specific to one upstream, matched on the builder
  name (`llama.cpp-*`, `whisper.cpp-*`, `stable-diffusion.cpp-*`).

Each patch is applied with `git apply -p1`. An already-applied patch is
skipped. A patch that no longer applies fails the build with git's reason:
rebase it, or delete it if upstream merged an equivalent fix. `make reset` / `make remake` wipe the trees, so these run on every build.

The `.patch` files are the single source of truth and double as the upstream PR
payload; each carries its own rationale in a header above the diff.

## Applied

| Patch | Trees | What it fixes |
|-|-|-|
| `ggml-metal-pin-msl-version-set-lang.patch` | llama.cpp (v0.4.0+), whisper.cpp (v1.9.4+) | Metal shader compilation depending on the host process's SDK rather than the running OS |
| `llama.cpp-metal-norm-fusion-reused-intermediate.patch` | llama.cpp (`b12977`) | blank Metal renders: a fused NORM/MUL/ADD kernel read a norm output it never writes |
| `llama.cpp-cuda-mmq-force-tiling-hip-only.patch` | llama.cpp (`b12977`), CUDA builds | 880 unused `mul_mat_q` kernel variants, about 14 MB of each CUDA wheel |
| `stable-diffusion.cpp-diag-mask-inf-removed.patch` | sd.cpp (`master-1094-3bad892`, shared ggml at `b12359`) | compile failure: the MiniMax H3 audio VAE calls `ggml_diag_mask_inf`, which `b12359` removed |
| `stable-diffusion.cpp-graph-view-unexported.patch` | sd.cpp (`master-1094-3bad892`, shared ggml) | LNK2019 in dynamic Windows builds: the compat layer calls `ggml_graph_view`, which `ggml-base.dll` does not export |

sd.cpp compiles llama.cpp's ggml tree in place (`SD_GGML_SOURCE_DIR`), so it
gets that tree's MSL pin.

`ggml-metal-pin-msl-version-set-lang` was rebased for llama.cpp `b12977`, which
inserted `MTLGPUFamilyApple10_GGML` next to `MTLLanguageVersion4_0_GGML`
(ggml-org/llama.cpp#33272). The hunk that marked that constant unused is gone;
a `(void)` reference replaces it. A context-only rebase would have broken the
patch on whisper.cpp `v1.9.5`, which lacks the new line.

`cuda-mmq-force-tiling-hip-only` targets `ggml/src/ggml-cuda/mmq.cuh`.
[#30022](https://github.com/ggml-org/llama.cpp/pull/30022) added a
`force_tiling` template parameter to `mul_mat_q`, doubling its instantiations.
The host sets it only on AMD GCN/CDNA (`multi_block_cu`), at run time, so CUDA
builds compile every `force_tiling=true` variant. With `75-real;80-virtual`
that is 880 unused variants: 30.8 MB of fatbin, 14.4 MB compressed. The patch
adds `force_tiling` to the device-side `NO_DEVICE_CODE` guard for non-HIP
builds, as upstream does for `has_fusion` and, in
[#32921](https://github.com/ggml-org/llama.cpp/pull/32921), `iter_order`. Each
variant becomes a stub of at most 640 B.

It is safe only while the host selects `force_tiling` on AMD alone. Open PR
[#33351](https://github.com/ggml-org/llama.cpp/pull/33351) enables it on
NVIDIA for MoE, which would launch the stubs. The patch also comments the
host's `force_tiling` line, so any upstream change there fails the build. If
#33351 has merged, drop the patch. Upstream PR draft:
`docs/dev/issues/llama.cpp-mmq-force-tiling-hip-only.md`.

`metal-norm-fusion-reused-intermediate` targets
`ggml/src/ggml-metal/ggml-metal-fusion.cpp`.
[#32300](https://github.com/ggml-org/llama.cpp/pull/32300) let the norm output
be either operand of a fused MUL/ADD, but did not check that the other operand
is independent of the chain. The fused kernel writes only the last node.
Z-Image's final layer is `add(norm(x), mul(norm(x), scale))`: the ADD's other
operand is the norm output, which is never written. On Metal every
`z_image_turbo` render beyond 256x256 at 2 steps came out uniform white
(`rwt.py` sd 1-3, 1.1.1). Diffusion on CPU, or `GGML_METAL_FUSION_DISABLE=1`,
rendered correctly. The patch backports
[#34108](https://github.com/ggml-org/llama.cpp/pull/34108) (`a420321aa`, first
in `b13104`): each elided intermediate must have exactly one use. It is a
`llama.cpp-*` patch, not `ggml-*`, because whisper.cpp `v1.9.5`'s bundled ggml
predates #32300; whisper and sd.cpp compile llama.cpp's ggml anyway. Drop it
once llama.cpp vendors #34108.

`diag-mask-inf-removed` builds the causal mask as
`ggml_tri(ggml_fill(zeros, -inf), UPPER)`. Both forms write -inf where
`i0 > i1` and 0 elsewhere. The CPU and Metal `tri` kernels select rather than
multiply, so there is no `-inf * 0` NaN. Both ggml trees have `ggml_tri` and
`ggml_fill`, so the patch is unconditional. No test exercises this VAE.

`graph-view-unexported` builds the graph view in place from the public
`ggml_cgraph` fields, setting the same fields `ggml_graph_view` sets. Its only
caller, `sd_backend_graph_compute_with_eval_callback`, has no callers at this
pin, so the change affects linking only. Static builds and ELF/Mach-O shared
builds resolve the internal symbol.

`stable-diffusion.cpp-msvc-bigobj.patch` was dropped at `master-1094-3bad892`:
upstream adds `/bigobj` to the SD library target.

Two stable-diffusion.cpp patches were dropped at `master-898-2bb7294`, both
fixed upstream:

- `graph-cut-budget-clamp`: the budgeted plan it clamped is gone. Segmentation
  is now decided per run against live free VRAM
  ([#1905](https://github.com/leejet/stable-diffusion.cpp/pull/1905),
  [#1940](https://github.com/leejet/stable-diffusion.cpp/pull/1940)).
- `conditioner-compute-failure`: the LLM conditioner logs and returns an empty
  condition instead of asserting, and the pipeline turns it into a failed
  generation ([#1958](https://github.com/leejet/stable-diffusion.cpp/pull/1958),
  [#1973](https://github.com/leejet/stable-diffusion.cpp/pull/1973),
  [#2020](https://github.com/leejet/stable-diffusion.cpp/pull/2020)).

A patch that stopped matching used to be skipped silently, which is how the
v0.4.0 bump removed the MSL pin from the llama.cpp tree without failing a build
or a test. It now fails the build.

## Handled in the wrapper instead

**`alloc_params_buffer()` discards its return value** —
<https://github.com/leejet/stable-diffusion.cpp/issues/1367>. It returns `bool`
in `GGMLRunner` (`ggml_extend.hpp`), but the overrides in `DiffusionModel`,
`Conditioner`, `T5Embedder` and `LLM` declare `void`, and the call sites in
`stable-diffusion.cpp` never check. An allocation failure (e.g. CUDA OOM)
continues with unallocated tensors and produces garbage. `src/inferna/_native/sd/sd.cpp` and
`stable_diffusion.py` validate `SDImage.is_valid` per image and raise
`RuntimeError` when every image is invalid.
