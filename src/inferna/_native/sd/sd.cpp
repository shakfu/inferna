// nanobind bindings for stable-diffusion.cpp: the `inferna._native.sd`
// submodule; the public Python surface lives in `inferna.sd.stable_diffusion`,
// which wraps these raw bindings and adds:
//   - IntEnum classes for the enum types
//   - SDImage helper methods (PPM/BMP I/O, PIL/numpy conversion)
//   - SDContext.generate(...) convenience method
//   - text_to_image / text_to_images / image_to_image helpers
//
// Names exported here correspond to the Python wrapper's `_n.<name>`.
// Renaming is fine but the wrapper module must be updated in lock-step.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <algorithm>  // stb_image_write uses std::min in C++ mode
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "stable-diffusion.h"
#include "common/arrays.hpp"
#include "common/typing.hpp"

// stb as static functions: libmtmd.a defines the same stbi_* symbols globally.
#define STB_IMAGE_STATIC
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
// Paths are passed as UTF-8; on Windows stb otherwise opens them as ANSI.
#define STBI_WINDOWS_UTF8
#define STBIW_WINDOWS_UTF8
// Refuse images over 32768 px per side before allocating (stb's default is 2^24).
#define STBI_MAX_DIMENSIONS (1 << 15)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb_image.h"
#include "stb_image_write.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "common/busy_lock.hpp"

// Forward-declare ggml-backend to avoid header conflicts (same workaround
// used in the whisper module).
extern "C" {
    struct ggml_backend_reg;
    typedef ggml_backend_reg* ggml_backend_reg_t;
    ggml_backend_reg_t ggml_backend_load(const char* path);
    void ggml_backend_load_all(void);
    void ggml_backend_load_all_from_path(const char* dir_path);
}

// Pulled in after the extern "C" forward decls so the inline helper sees
// `ggml_backend_load*` declarations.
#include "common/backend_loader.hpp"
#include "common/callback_slot.hpp"
#include "module.hpp"

namespace nb = nanobind;
using namespace nb::literals;

// Internal linkage: one extension holds all three bindings.
namespace {

// =============================================================================
// Upstream API compatibility
// =============================================================================
//
// sd.cpp master-800 replaced the `auto_resize_ref_image` / `increase_ref_index`
// booleans in sd_img_gen_params_t with a single key=value string,
// `ref_image_args`. The default pin (master-898) is on the new side, but
// SDCPP_VERSION is overridable for vendored-ggml builds, so both forms stay
// reachable (see SDCPP_VERSION in scripts/manage.py).
//
// Rather than pin the binding to one side, detect which form the header
// provides and set whichever exists. The Python API is identical either way.
template <typename T, typename = void>
struct sd_has_ref_image_args : std::false_type {};

template <typename T>
struct sd_has_ref_image_args<T, std::void_t<decltype(std::declval<T&>().ref_image_args)>>
    : std::true_type {};

// True when the pinned sd.cpp takes arbitrary key=value reference-image args.
// When false, only the two legacy booleans can be forwarded; any other key a
// caller puts in `ref_image_args` round-trips through Python but has no upstream
// field to land in. Exported as `SUPPORTS_REF_IMAGE_ARGS` so callers can tell.
inline constexpr bool SD_SUPPORTS_REF_IMAGE_ARGS =
    sd_has_ref_image_args<sd_img_gen_params_t>::value;

// P is a template parameter so the discarded `if constexpr` branch is never
// instantiated -- referring to a field the header lacks would be a hard error
// in a non-template context.
template <typename P>
inline void sd_apply_ref_image_args(P& p,
                                    const std::string& args,
                                    bool auto_resize_ref_image,
                                    bool increase_ref_index) {
    if constexpr (sd_has_ref_image_args<P>::value) {
        p.ref_image_args = args.c_str();
    } else {
        p.auto_resize_ref_image = auto_resize_ref_image;
        p.increase_ref_index    = increase_ref_index;
    }
}

// =============================================================================
// SDImage
// =============================================================================

struct SDImageW {
    sd_image_t img{};
    bool owns = false;
    // sdcpp.generation/v1 JSON copied from an upstream result; unset for Python-built images
    std::optional<std::string> generation_info;

    SDImageW() = default;
    SDImageW(const SDImageW&) = delete;
    SDImageW& operator=(const SDImageW&) = delete;
    SDImageW(SDImageW&& other) noexcept
        : img(other.img), owns(other.owns), generation_info(std::move(other.generation_info)) {
        other.img = sd_image_t{};
        other.owns = false;
    }
    ~SDImageW() {
        if (owns && img.data) {
            std::free(img.data);
            img.data = nullptr;
        }
    }
};

// stable-diffusion.cpp GGML_ABORTs on a 1- or 2-channel init/ref image. Gray becomes
// RGB and gray+alpha RGBA, as sd-cli loads inputs. Returns `img` itself otherwise.
static nb::object promote_gray(nb::handle img) {
    SDImageW& in = nb::cast<SDImageW&>(img);
    const uint32_t c = in.img.channel;
    if (!in.img.data || (c != 1 && c != 2)) return nb::borrow(img);
    const uint32_t oc = c == 1 ? 3 : 4;
    const size_t n = (size_t) in.img.width * in.img.height;
    auto* out = new SDImageW{};
    out->img.width = in.img.width;
    out->img.height = in.img.height;
    out->img.channel = oc;
    out->img.data = (uint8_t*) std::malloc(n * oc);
    if (!out->img.data) { delete out; throw std::bad_alloc(); }
    out->owns = true;
    for (size_t i = 0; i < n; ++i) {
        uint8_t v = in.img.data[i * c];
        out->img.data[i * oc] = out->img.data[i * oc + 1] = out->img.data[i * oc + 2] = v;
        if (c == 2) out->img.data[i * oc + 3] = in.img.data[i * c + 1];
    }
    return inferna::own(out);
}

// =============================================================================
// SDContextParams
// =============================================================================

struct SDContextParamsW {
    sd_ctx_params_t p{};
    // Owning storage for char* fields. Must outlive any new_sd_ctx() call.
    std::optional<std::string> model_path_s;
    std::optional<std::string> clip_l_path_s;
    std::optional<std::string> clip_g_path_s;
    std::optional<std::string> clip_vision_path_s;
    std::optional<std::string> t5xxl_path_s;
    std::optional<std::string> llm_path_s;
    std::optional<std::string> llm_vision_path_s;
    std::optional<std::string> diffusion_model_path_s;
    std::optional<std::string> high_noise_diffusion_model_path_s;
    std::optional<std::string> uncond_diffusion_model_path_s;
    std::optional<std::string> embeddings_connectors_path_s;
    std::optional<std::string> vae_path_s;
    std::optional<std::string> audio_vae_path_s;
    std::optional<std::string> taesd_path_s;
    std::optional<std::string> control_net_path_s;
    std::optional<std::string> photo_maker_path_s;
    std::optional<std::string> pulid_weights_path_s;
    std::optional<std::string> tensor_type_rules_s;
    std::optional<std::string> max_vram_s;
    std::optional<std::string> backend_s;
    std::optional<std::string> params_backend_s;
    std::optional<std::string> rpc_servers_s;
    std::optional<std::string> tokenizer_s;

    // Owning storage for the embeddings array. Strings must outlive new_sd_ctx().
    std::vector<std::pair<std::string, std::string>> embeddings_owned;  // (name, path)
    std::vector<sd_embedding_t> embeddings_buf;

    SDContextParamsW() {
        sd_ctx_params_init(&p);
    }

    void sync_embeddings() {
        embeddings_buf.clear();
        embeddings_buf.reserve(embeddings_owned.size());
        for (auto& kv : embeddings_owned) {
            embeddings_buf.push_back(sd_embedding_t{kv.first.c_str(), kv.second.c_str()});
        }
        p.embeddings = embeddings_buf.empty() ? nullptr : embeddings_buf.data();
        p.embedding_count = (uint32_t) embeddings_buf.size();
    }
};

// Macro for the optional<string>-backed path properties — saves ~250 lines of
// boilerplate. Example: SD_PARAM_PATH(SDContextParamsW, p.model_path, model_path_s, "model_path")
#define SD_PARAM_PATH(WrapperT, FIELD, OWNED_FIELD, NAME)                          \
    .def_prop_rw(NAME,                                                             \
        [](WrapperT& s) -> inferna::OptTyped<std::string> {                        \
            if (!s.FIELD) return nb::none();                                       \
            return nb::cast(std::string(s.FIELD));                                 \
        },                                                                         \
        [](WrapperT& s, std::optional<std::string> v) {                            \
            if (!v || v->empty()) { s.FIELD = nullptr; s.OWNED_FIELD.reset(); }    \
            else { s.OWNED_FIELD = std::move(*v); s.FIELD = s.OWNED_FIELD->c_str(); } \
        })

// Macro for plain primitive struct fields (POD types — int, float, bool, enums-as-int).
#define SD_PARAM_VAL(WrapperT, T, FIELD, NAME)                          \
    .def_prop_rw(NAME,                                                  \
        [](WrapperT& s) { return (T) s.FIELD; },                        \
        [](WrapperT& s, T v) { s.FIELD = (decltype(s.FIELD)) v; })

// =============================================================================
// SDSampleParams
// =============================================================================

struct SDSampleParamsW {
    sd_sample_params_t p{};
    std::vector<int> slg_layers_owned;
    std::vector<float> custom_sigmas_owned;
    std::optional<std::string> extra_sample_args_s;

    SDSampleParamsW() {
        sd_sample_params_init(&p);
    }
};

// =============================================================================
// SDImageGenParams
// =============================================================================

struct SDImageGenParamsW {
    sd_img_gen_params_t p{};
    SDSampleParamsW sample;  // mirror of sample params; synced on demand
    std::optional<std::string> prompt_s;
    std::optional<std::string> negative_prompt_s;
    std::optional<std::string> pm_id_embed_path_s;
    std::optional<std::string> pulid_id_embedding_path_s;
    std::optional<std::string> scm_mask_s;
    std::optional<std::string> hires_model_path_s;

    // Reference-image handling. Upstream sd.cpp (master-800+) replaced the
    // `auto_resize_ref_image` / `increase_ref_index` booleans with a single
    // key=value string, `ref_image_args`. We keep the booleans as a
    // compatibility view and compose the effective string the same way the
    // upstream CLI does, appending them after whatever the caller set. On a
    // pre-master-800 header the composition still runs (so the Python API is
    // unchanged) but the booleans go to their own fields -- see
    // sd_apply_ref_image_args.
    bool auto_resize_ref_image = true;
    bool increase_ref_index    = false;
    std::string ref_image_args_user;
    std::string ref_image_args_effective;

    void rebuild_ref_image_args() {
        ref_image_args_effective = ref_image_args_user;
        auto append = [this](const char* kv) {
            if (!ref_image_args_effective.empty()) ref_image_args_effective += ",";
            ref_image_args_effective += kv;
        };
        if (!auto_resize_ref_image) append("resize_before_vae=0");
        if (increase_ref_index)     append("ref_index_mode=increase");
        sd_apply_ref_image_args(p, ref_image_args_effective,
                                auto_resize_ref_image, increase_ref_index);
    }

    // Owning storage for arrays referenced by the C struct.
    std::vector<sd_image_t> ref_images_buf;
    std::vector<sd_image_t> pm_id_images_buf;
    std::vector<sd_lora_t>  loras_buf;
    std::vector<std::string> lora_paths_owned;  // backs sd_lora_t::path

    // Keep refs to SDImage instances alive (so their data buffers persist).
    nb::object init_image_ref;
    nb::object mask_image_ref;
    nb::object control_image_ref;
    nb::object ref_images_pyref;
    nb::object pm_id_images_pyref;

    SDImageGenParamsW() {
        sd_img_gen_params_init(&p);
        // sd_img_gen_params_init() doesn't touch the hires substruct — it
        // leaves upscaler=NONE, but callers expect LATENT as the documented
        // default (also asserted by tests/test_sd.py::test_hires_defaults).
        // sd_hires_params_init() exists in the header but isn't exported by
        // libstable-diffusion.a, so set the documented defaults inline.
        p.hires.upscaler          = SD_HIRES_UPSCALER_LATENT;
        p.hires.scale             = 2.0f;
        p.hires.denoising_strength = 0.7f;
        p.hires.upscale_tile_size = 128;
        // Inherit the default sample params we just constructed.
        p.sample_params = sample.p;
        // Point p.ref_image_args at our own storage instead of the string
        // literal sd_img_gen_params_init() installs (a no-op on a header that
        // still uses the two booleans, which init already defaulted).
        rebuild_ref_image_args();
    }

    void sync_sample() {
        // Caller must invoke before any native call that reads p.sample_params.
        p.sample_params = sample.p;
    }
};

// =============================================================================
// SDContext
// =============================================================================

// sd's progress and log hooks are process-wide. They dispatch to the context
// generating on the calling thread, else to the module-level callable.
struct SDContextW;
static thread_local SDContextW* t_running = nullptr;
static void adjust_ctx_hooks(int d_progress, int d_log);

struct RunningOn {
    SDContextW* prev;
    explicit RunningOn(SDContextW* c) : prev(t_running) { t_running = c; }
    ~RunningOn() { t_running = prev; }
};

struct SDContextW {
    sd_ctx_t* ctx = nullptr;
    nb::object busy_lock;
    nb::object gen_progress_cb;  // keeps the callable passed as C `data` alive
    nb::object progress_cb, log_cb;  // this context's sd_set_progress/log_callback targets

    explicit SDContextW(SDContextParamsW& params) {
        // Validation lives Python-side (inferna.utils.validation) for a
        // consistent typed-error matrix across the project.
        nb::module_ validation = nb::module_::import_("inferna.utils.validation");
        struct PathSpec { const char* attr; const char* label; };
        PathSpec specs[] = {
            {"model_path", "Stable Diffusion model"},
            {"diffusion_model_path", "diffusion model"},
            {"vae_path", "VAE"},
            {"clip_l_path", "CLIP-L"},
            {"clip_g_path", "CLIP-G"},
            {"t5xxl_path", "T5-XXL"},
            {"control_net_path", "ControlNet"},
            {"taesd_path", "TAESD"},
            {"photo_maker_path", "PhotoMaker"},
            {"clip_vision_path", "CLIP vision"},
            {"llm_path", "LLM text encoder"},
            {"llm_vision_path", "LLM vision encoder"},
            {"high_noise_diffusion_model_path", "high-noise diffusion model"},
            {"uncond_diffusion_model_path", "unconditional diffusion model"},
        };
        const std::optional<std::string>* values[] = {
            &params.model_path_s, &params.diffusion_model_path_s, &params.vae_path_s,
            &params.clip_l_path_s, &params.clip_g_path_s, &params.t5xxl_path_s,
            &params.control_net_path_s, &params.taesd_path_s, &params.photo_maker_path_s,
            &params.clip_vision_path_s, &params.llm_path_s, &params.llm_vision_path_s,
            &params.high_noise_diffusion_model_path_s, &params.uncond_diffusion_model_path_s
        };
        static_assert(sizeof(specs) / sizeof(specs[0]) == sizeof(values) / sizeof(values[0]),
                      "one label per path");
        for (size_t i = 0; i < sizeof(specs)/sizeof(specs[0]); ++i) {
            if (values[i]->has_value()) {
                validation.attr("validate_model_file")(
                    **values[i], "kind"_a = specs[i].label);
            }
        }

        // Ensure ggml backends are registered before new_sd_ctx, which
        // asserts on an empty backend registry. Idempotent: a process-wide
        // guard in inferna._internal.backend_dl skips repeat scans, and
        // ggml_backend_load_all_from_path itself dedupes registrations.
        inferna::load_all_backends();

        params.sync_embeddings();
        {
            nb::gil_scoped_release nogil;  // the load takes seconds
            ctx = new_sd_ctx(&params.p);
        }
        if (!ctx) {
            throw std::runtime_error(
                "Failed to create Stable Diffusion context. "
                "All configured paths exist and are readable, but stable-diffusion.cpp "
                "could not initialize. Possible causes: unsupported model format or "
                "version, mismatched companion files (VAE/CLIP/T5), insufficient memory, "
                "or invalid weight type. Check stderr for details from stable-diffusion.cpp.");
        }
        nb::module_ threading = nb::module_::import_("threading");
        busy_lock = threading.attr("Lock")();
    }

    ~SDContextW() {
        if (ctx) { free_sd_ctx(ctx); ctx = nullptr; }
        adjust_ctx_hooks(is_set(progress_cb) ? -1 : 0, is_set(log_cb) ? -1 : 0);
    }
    static bool is_set(const nb::object& o) { return o.is_valid() && !o.is_none(); }
    SDContextW(const SDContextW&) = delete;
    SDContextW& operator=(const SDContextW&) = delete;

    static constexpr const char* kBusyMsg =
        "SDContext is currently being used by another thread. "
        "stable-diffusion.cpp contexts are not thread-safe -- "
        "create one SDContext per thread instead of sharing a "
        "single instance across threads.";

    void try_acquire_busy() {
        nb::object acquired = busy_lock.attr("acquire")("blocking"_a = false);
        if (!nb::cast<bool>(acquired)) {
            throw std::runtime_error(kBusyMsg);
        }
    }
    void release_busy() { busy_lock.attr("release")(); }
};

// =============================================================================
// Upscaler
// =============================================================================

// A YOLOv8 detector that finds regions (e.g. faces) for adetail_image() to
// re-inpaint with an SDContext.
struct ADetailerW {
    adetailer_ctx_t* ctx = nullptr;
    nb::object busy_lock;

    static constexpr const char* kBusyMsg =
        "ADetailer is currently being used by another thread. "
        "Create one ADetailer per thread.";

    ADetailerW(const std::string& path, int n_threads,
               std::optional<std::string> backend, std::optional<std::string> params_backend) {
        nb::module_::import_("inferna.utils.validation").attr("validate_model_file")(
            path, "kind"_a = "ADetailer detector");
        if (n_threads < 0) n_threads = sd_get_num_physical_cores();
        auto c = [](const std::optional<std::string>& v){ return v && !v->empty() ? v->c_str() : nullptr; };
        ctx = new_adetailer_ctx(path.c_str(), n_threads, c(backend), c(params_backend));
        if (!ctx) throw std::runtime_error("Failed to load ADetailer detector: " + path);
        busy_lock = nb::module_::import_("threading").attr("Lock")();
    }
    ~ADetailerW() { free_adetailer_ctx(ctx); }
    ADetailerW(const ADetailerW&) = delete;
    ADetailerW& operator=(const ADetailerW&) = delete;
};

struct UpscalerW {
    upscaler_ctx_t* ctx = nullptr;
    inferna::Busy busy;
    UpscalerW(const std::string& model_path, bool direct,
              int n_threads, int tile_size,
              std::optional<std::string> backend,
              std::optional<std::string> params_backend) {
        if (n_threads < 0) n_threads = sd_get_num_physical_cores();
        const char* backend_c = (backend && !backend->empty()) ? backend->c_str() : nullptr;
        const char* params_backend_c =
            (params_backend && !params_backend->empty()) ? params_backend->c_str() : nullptr;
        {
            nb::gil_scoped_release nogil;
            ctx = new_upscaler_ctx(model_path.c_str(), direct,
                                   n_threads, tile_size,
                                   backend_c, params_backend_c);
        }
        if (!ctx) {
            throw std::runtime_error("Failed to load upscaler model: " + model_path);
        }
    }
    ~UpscalerW() { if (ctx) { free_upscaler_ctx(ctx); ctx = nullptr; } }
    UpscalerW(const UpscalerW&) = delete;
    UpscalerW& operator=(const UpscalerW&) = delete;
};

// =============================================================================
// Module-level callback storage. Held as nb::object to keep the GC root.
// =============================================================================

static inferna::CallbackSlot g_log_cb;
static inferna::CallbackSlot g_progress_cb;
static inferna::CallbackSlot g_preview_cb;

// The calling thread's context callable, else the module-level one. Needs the GIL.
static nb::object pick_cb(nb::object SDContextW::*member, inferna::CallbackSlot& global) {
    if (t_running && SDContextW::is_set(t_running->*member)) return t_running->*member;
    return global.get();
}

static std::mutex g_hook_mu;
static int g_ctx_progress_n = 0, g_ctx_log_n = 0;
static bool g_hooks_shutdown = false;

extern "C" void _c_log_cb(sd_log_level_t level, const char* text, void* /*data*/);
extern "C" void _c_progress_cb(int step, int steps, float time, void* /*data*/);

// Installs a hook only while some callable can receive it: an installed hook
// replaces sd's own console progress bar and log output.
static void sync_hooks_locked() {
    if (g_hooks_shutdown) return;
    bool p = g_ctx_progress_n > 0 || SDContextW::is_set(g_progress_cb.get());
    bool l = g_ctx_log_n > 0 || SDContextW::is_set(g_log_cb.get());
    sd_set_progress_callback(p ? _c_progress_cb : nullptr, nullptr);
    sd_set_log_callback(l ? _c_log_cb : nullptr, nullptr);
}

static void sync_hooks() {
    std::lock_guard<std::mutex> lk(g_hook_mu);
    sync_hooks_locked();
}

static void adjust_ctx_hooks(int d_progress, int d_log) {
    if (!d_progress && !d_log) return;
    std::lock_guard<std::mutex> lk(g_hook_mu);
    g_ctx_progress_n += d_progress;
    g_ctx_log_n += d_log;
    sync_hooks_locked();
}

extern "C" void _c_log_cb(sd_log_level_t level, const char* text, void* /*data*/) {
    nb::gil_scoped_acquire gil;
    nb::object cb = pick_cb(&SDContextW::log_cb, g_log_cb);
    if (!cb.is_valid() || cb.is_none()) return;
    try {
        cb((int)level, text ? std::string(text) : std::string());
    } catch (...) {
        // Swallow exceptions in the C log callback — never let them
        // propagate back into native code from a Python handler.
    }
}
extern "C" void _c_progress_cb(int step, int steps, float time, void* /*data*/) {
    nb::gil_scoped_acquire gil;
    nb::object cb = pick_cb(&SDContextW::progress_cb, g_progress_cb);
    if (!cb.is_valid() || cb.is_none()) return;
    try { cb(step, steps, time); }
    catch (...) {}
}
extern "C" void _c_preview_cb(int step, int frame_count, sd_image_t* frames,
                              bool is_noisy, void* /*data*/) {
    nb::gil_scoped_acquire gil;
    nb::object cb = g_preview_cb.get();
    if (!cb.is_valid() || cb.is_none()) return;
    try {
        nb::list py_frames;
        for (int i = 0; i < frame_count; ++i) {
            // Deep-copy each frame's pixel data into a wrapper-owned buffer.
            // sd.cpp owns `frames[i].data` and reuses/frees it on the next
            // sampling step, so the wrapper cannot borrow it across the
            // callback's return — Python may stash these frames for later.
            auto* img = new SDImageW{};
            img->img.width   = frames[i].width;
            img->img.height  = frames[i].height;
            img->img.channel = frames[i].channel;
            size_t sz = (size_t)frames[i].width * frames[i].height
                      * frames[i].channel;
            if (sz > 0 && frames[i].data) {
                img->img.data = (uint8_t*) std::malloc(sz);
                if (!img->img.data) { delete img; throw std::bad_alloc(); }
                std::memcpy(img->img.data, frames[i].data, sz);
                img->owns = true;
            } else {
                img->img.data = nullptr;
                img->owns = false;
            }
            py_frames.append(nb::cast(img, nb::rv_policy::take_ownership));
        }
        cb(step, py_frames, is_noisy);
    } catch (...) {}
}

// Forward a context-local progress event to the Python callable in `data`.
// Exceptions are printed, not propagated: upstream requires callbacks not to throw.
extern "C" void _c_generation_progress_cb(const sd_generation_progress_t* p, void* data) {
    nb::gil_scoped_acquire gil;
    auto str = [](const char* v) -> nb::object { return v ? nb::cast(std::string(v)) : nb::none(); };
    try {
        nb::handle((PyObject*) data)(str(p->stage), str(p->detail), str(p->unit),
                                     p->sample_pass, p->completed, p->total);
    } catch (nb::python_error& e) {
        e.restore();
        PyErr_PrintEx(0);
    } catch (...) {}
}

static std::optional<std::string> opt_str(const char* v) {
    return v ? std::optional<std::string>(v) : std::nullopt;
}

// Move each result image into an owning SDImage, then free the result. Moved
// pixels are NULLed in `res` so the upstream free skips them.
static nb::list take_image_result(sd_image_generation_result_t* res) {
    nb::list out;
    try {
        for (int i = 0; i < res->count; ++i) {
            auto* w = new SDImageW{};
            w->img = res->items[i].image;
            w->owns = true;
            res->items[i].image.data = nullptr;
            w->generation_info = opt_str(res->items[i].generation_info);
            out.append(nb::cast(w, nb::rv_policy::take_ownership));
        }
    } catch (...) {
        free_sd_image_generation_result(res);
        throw;
    }
    free_sd_image_generation_result(res);
    return out;
}

// Move each frame into an owning SDImage, then free the result (audio included).
static nb::list take_video_result(sd_video_generation_result_t* res) {
    nb::list out;
    try {
        for (int i = 0; i < res->frame_count; ++i) {
            auto* w = new SDImageW{};
            w->img = res->frames[i];
            w->owns = true;
            res->frames[i].data = nullptr;
            out.append(nb::cast(w, nb::rv_policy::take_ownership));
        }
    } catch (...) {
        free_sd_video_generation_result(res);
        throw;
    }
    free_sd_video_generation_result(res);
    return out;
}

// =============================================================================
// Helpers for module-init (enum int constants). Placed here for visibility.
// =============================================================================

static nb::dict make_enum_dict() {
    // Returned dict is read by the Python module at import time to populate
    // its IntEnum classes. Single source of truth for enum values keeps
    // Python and C++ from drifting if upstream stable-diffusion.h ever
    // re-orders an enum.
    nb::dict d;
    auto add = [&](const char* name, int val) { d[name] = val; };
    add("STD_DEFAULT_RNG", STD_DEFAULT_RNG);
    add("CUDA_RNG", CUDA_RNG);
    add("CPU_RNG", CPU_RNG);
    add("RNG_TYPE_COUNT", RNG_TYPE_COUNT);

    add("EULER_SAMPLE_METHOD", EULER_SAMPLE_METHOD);
    add("EULER_A_SAMPLE_METHOD", EULER_A_SAMPLE_METHOD);
    add("HEUN_SAMPLE_METHOD", HEUN_SAMPLE_METHOD);
    add("DPM2_SAMPLE_METHOD", DPM2_SAMPLE_METHOD);
    add("DPMPP2S_A_SAMPLE_METHOD", DPMPP2S_A_SAMPLE_METHOD);
    add("DPMPP2M_SAMPLE_METHOD", DPMPP2M_SAMPLE_METHOD);
    add("DPMPP2Mv2_SAMPLE_METHOD", DPMPP2Mv2_SAMPLE_METHOD);
    add("IPNDM_SAMPLE_METHOD", IPNDM_SAMPLE_METHOD);
    add("IPNDM_V_SAMPLE_METHOD", IPNDM_V_SAMPLE_METHOD);
    add("LCM_SAMPLE_METHOD", LCM_SAMPLE_METHOD);
    add("DDIM_TRAILING_SAMPLE_METHOD", DDIM_TRAILING_SAMPLE_METHOD);
    add("TCD_SAMPLE_METHOD", TCD_SAMPLE_METHOD);
    add("RES_MULTISTEP_SAMPLE_METHOD", RES_MULTISTEP_SAMPLE_METHOD);
    add("RES_2S_SAMPLE_METHOD", RES_2S_SAMPLE_METHOD);
    add("ER_SDE_SAMPLE_METHOD", ER_SDE_SAMPLE_METHOD);
    add("EULER_CFG_PP_SAMPLE_METHOD", EULER_CFG_PP_SAMPLE_METHOD);
    add("EULER_A_CFG_PP_SAMPLE_METHOD", EULER_A_CFG_PP_SAMPLE_METHOD);
    add("EULER_GE_SAMPLE_METHOD", EULER_GE_SAMPLE_METHOD);
    add("DPMPP2M_SDE_SAMPLE_METHOD", DPMPP2M_SDE_SAMPLE_METHOD);
    add("DPMPP2M_SDE_BT_SAMPLE_METHOD", DPMPP2M_SDE_BT_SAMPLE_METHOD);
    add("LMS_SAMPLE_METHOD", LMS_SAMPLE_METHOD);
    add("SAMPLE_METHOD_COUNT", SAMPLE_METHOD_COUNT);

    add("DISCRETE_SCHEDULER", DISCRETE_SCHEDULER);
    add("KARRAS_SCHEDULER", KARRAS_SCHEDULER);
    add("EXPONENTIAL_SCHEDULER", EXPONENTIAL_SCHEDULER);
    add("AYS_SCHEDULER", AYS_SCHEDULER);
    add("GITS_SCHEDULER", GITS_SCHEDULER);
    add("SGM_UNIFORM_SCHEDULER", SGM_UNIFORM_SCHEDULER);
    add("SIMPLE_SCHEDULER", SIMPLE_SCHEDULER);
    add("SMOOTHSTEP_SCHEDULER", SMOOTHSTEP_SCHEDULER);
    add("KL_OPTIMAL_SCHEDULER", KL_OPTIMAL_SCHEDULER);
    add("LCM_SCHEDULER", LCM_SCHEDULER);
    add("BONG_TANGENT_SCHEDULER", BONG_TANGENT_SCHEDULER);
    add("LTX2_SCHEDULER", LTX2_SCHEDULER);
    add("LOGIT_NORMAL_SCHEDULER", LOGIT_NORMAL_SCHEDULER);
    add("FLUX2_SCHEDULER", FLUX2_SCHEDULER);
    add("FLUX_SCHEDULER", FLUX_SCHEDULER);
    add("BETA_SCHEDULER", BETA_SCHEDULER);
    add("LLADA_IMAGE_SCHEDULER", LLADA_IMAGE_SCHEDULER);
    add("SCHEDULER_COUNT", SCHEDULER_COUNT);

    add("EPS_PRED", EPS_PRED);
    add("V_PRED", V_PRED);
    add("EDM_V_PRED", EDM_V_PRED);
    add("FLOW_PRED", FLOW_PRED);
    add("FLUX_FLOW_PRED", FLUX_FLOW_PRED);
    add("SEFI_FLOW_PRED", SEFI_FLOW_PRED);
    add("MINIT2I_FLOW_PRED", MINIT2I_FLOW_PRED);
    add("SENSENOVA_U1_FLOW_PRED", SENSENOVA_U1_FLOW_PRED);
    add("FLUX3_FLOW_PRED", FLUX3_FLOW_PRED);
    add("H3_AV_FLOW_PRED", H3_AV_FLOW_PRED);
    add("MING_IMAGE_FLOW_PRED", MING_IMAGE_FLOW_PRED);
    add("PREDICTION_COUNT", PREDICTION_COUNT);

    add("SD_TYPE_F32", SD_TYPE_F32);
    add("SD_TYPE_F16", SD_TYPE_F16);
    add("SD_TYPE_Q4_0", SD_TYPE_Q4_0);
    add("SD_TYPE_Q4_1", SD_TYPE_Q4_1);
    add("SD_TYPE_Q5_0", SD_TYPE_Q5_0);
    add("SD_TYPE_Q5_1", SD_TYPE_Q5_1);
    add("SD_TYPE_Q8_0", SD_TYPE_Q8_0);
    add("SD_TYPE_Q8_1", SD_TYPE_Q8_1);
    add("SD_TYPE_Q2_K", SD_TYPE_Q2_K);
    add("SD_TYPE_Q3_K", SD_TYPE_Q3_K);
    add("SD_TYPE_Q4_K", SD_TYPE_Q4_K);
    add("SD_TYPE_Q5_K", SD_TYPE_Q5_K);
    add("SD_TYPE_Q6_K", SD_TYPE_Q6_K);
    add("SD_TYPE_Q8_K", SD_TYPE_Q8_K);
    add("SD_TYPE_IQ2_XXS", SD_TYPE_IQ2_XXS);
    add("SD_TYPE_IQ2_XS", SD_TYPE_IQ2_XS);
    add("SD_TYPE_IQ3_XXS", SD_TYPE_IQ3_XXS);
    add("SD_TYPE_IQ1_S", SD_TYPE_IQ1_S);
    add("SD_TYPE_IQ4_NL", SD_TYPE_IQ4_NL);
    add("SD_TYPE_IQ3_S", SD_TYPE_IQ3_S);
    add("SD_TYPE_IQ2_S", SD_TYPE_IQ2_S);
    add("SD_TYPE_IQ4_XS", SD_TYPE_IQ4_XS);
    add("SD_TYPE_I8", SD_TYPE_I8);
    add("SD_TYPE_I16", SD_TYPE_I16);
    add("SD_TYPE_I32", SD_TYPE_I32);
    add("SD_TYPE_I64", SD_TYPE_I64);
    add("SD_TYPE_F64", SD_TYPE_F64);
    add("SD_TYPE_IQ1_M", SD_TYPE_IQ1_M);
    add("SD_TYPE_BF16", SD_TYPE_BF16);
    add("SD_TYPE_TQ1_0", SD_TYPE_TQ1_0);
    add("SD_TYPE_TQ2_0", SD_TYPE_TQ2_0);
    add("SD_TYPE_MXFP4", SD_TYPE_MXFP4);
    add("SD_TYPE_NVFP4", SD_TYPE_NVFP4);
    add("SD_TYPE_Q1_0", SD_TYPE_Q1_0);
    add("SD_TYPE_Q2_0", SD_TYPE_Q2_0);
    add("SD_TYPE_F8_E4M3", SD_TYPE_F8_E4M3);
    add("SD_TYPE_F8_E5M2", SD_TYPE_F8_E5M2);
    add("SD_TYPE_COUNT", SD_TYPE_COUNT);
    add("SD_VAE_FORMAT_AUTO", SD_VAE_FORMAT_AUTO);
    add("SD_VAE_FORMAT_FLUX", SD_VAE_FORMAT_FLUX);
    add("SD_VAE_FORMAT_SD3", SD_VAE_FORMAT_SD3);
    add("SD_VAE_FORMAT_FLUX2", SD_VAE_FORMAT_FLUX2);
    add("SD_VAE_FORMAT_WAN", SD_VAE_FORMAT_WAN);
    add("SD_VAE_FORMAT_COUNT", SD_VAE_FORMAT_COUNT);
    add("SD_CANCEL_ALL", SD_CANCEL_ALL);
    add("SD_CANCEL_NEW_LATENTS", SD_CANCEL_NEW_LATENTS);
    add("SD_CANCEL_RESET", SD_CANCEL_RESET);

    add("SD_LOG_DEBUG", SD_LOG_DEBUG);
    add("SD_LOG_VERBOSE", SD_LOG_VERBOSE);
    add("SD_LOG_INFO", SD_LOG_INFO);
    add("SD_LOG_WARN", SD_LOG_WARN);
    add("SD_LOG_ERROR", SD_LOG_ERROR);

    add("PREVIEW_NONE", PREVIEW_NONE);
    add("PREVIEW_PROJ", PREVIEW_PROJ);
    add("PREVIEW_TAE", PREVIEW_TAE);
    add("PREVIEW_VAE", PREVIEW_VAE);
    add("PREVIEW_COUNT", PREVIEW_COUNT);

    add("LORA_APPLY_AUTO", LORA_APPLY_AUTO);
    add("LORA_APPLY_IMMEDIATELY", LORA_APPLY_IMMEDIATELY);
    add("LORA_APPLY_AT_RUNTIME", LORA_APPLY_AT_RUNTIME);
    add("LORA_APPLY_MODE_COUNT", LORA_APPLY_MODE_COUNT);

    // Exported for parity with the header; control_type itself is not bound yet.
    add("SD_CONTROL_TYPE_NONE", SD_CONTROL_TYPE_NONE);
    add("SD_CONTROL_TYPE_OPENPOSE", SD_CONTROL_TYPE_OPENPOSE);
    add("SD_CONTROL_TYPE_DEPTH", SD_CONTROL_TYPE_DEPTH);
    add("SD_CONTROL_TYPE_SCRIBBLE", SD_CONTROL_TYPE_SCRIBBLE);
    add("SD_CONTROL_TYPE_CANNY", SD_CONTROL_TYPE_CANNY);
    add("SD_CONTROL_TYPE_NORMAL", SD_CONTROL_TYPE_NORMAL);
    add("SD_CONTROL_TYPE_SEGMENT", SD_CONTROL_TYPE_SEGMENT);
    add("SD_CONTROL_TYPE_TILE", SD_CONTROL_TYPE_TILE);
    add("SD_CONTROL_TYPE_REPAINT", SD_CONTROL_TYPE_REPAINT);
    add("SD_CONTROL_TYPE_COUNT", SD_CONTROL_TYPE_COUNT);

    add("SD_HIRES_UPSCALER_NONE", SD_HIRES_UPSCALER_NONE);
    add("SD_HIRES_UPSCALER_LATENT", SD_HIRES_UPSCALER_LATENT);
    add("SD_HIRES_UPSCALER_LATENT_NEAREST", SD_HIRES_UPSCALER_LATENT_NEAREST);
    add("SD_HIRES_UPSCALER_LATENT_NEAREST_EXACT", SD_HIRES_UPSCALER_LATENT_NEAREST_EXACT);
    add("SD_HIRES_UPSCALER_LATENT_ANTIALIASED", SD_HIRES_UPSCALER_LATENT_ANTIALIASED);
    add("SD_HIRES_UPSCALER_LATENT_BICUBIC", SD_HIRES_UPSCALER_LATENT_BICUBIC);
    add("SD_HIRES_UPSCALER_LATENT_BICUBIC_ANTIALIASED", SD_HIRES_UPSCALER_LATENT_BICUBIC_ANTIALIASED);
    add("SD_HIRES_UPSCALER_LANCZOS", SD_HIRES_UPSCALER_LANCZOS);
    add("SD_HIRES_UPSCALER_NEAREST", SD_HIRES_UPSCALER_NEAREST);
    add("SD_HIRES_UPSCALER_MODEL", SD_HIRES_UPSCALER_MODEL);
    add("SD_HIRES_UPSCALER_COUNT", SD_HIRES_UPSCALER_COUNT);

    add("SD_CACHE_DISABLED", SD_CACHE_DISABLED);
    add("SD_CACHE_EASYCACHE", SD_CACHE_EASYCACHE);
    add("SD_CACHE_UCACHE", SD_CACHE_UCACHE);
    add("SD_CACHE_DBCACHE", SD_CACHE_DBCACHE);
    add("SD_CACHE_TAYLORSEER", SD_CACHE_TAYLORSEER);
    add("SD_CACHE_CACHE_DIT", SD_CACHE_CACHE_DIT);
    add("SD_CACHE_SPECTRUM", SD_CACHE_SPECTRUM);

    return d;
}

// =============================================================================
// init_sd: fills the inferna._native.sd submodule
// =============================================================================

}  // namespace

void inferna::init_sd(nb::module_& m) {
    m.attr("ENUMS") = make_enum_dict();

    // False on a pre-master-800 sd.cpp, where SDImageGenParams.ref_image_args
    // still round-trips but only the resize_before_vae / ref_index_mode keys
    // (i.e. the two legacy booleans) reach the generator.
    m.attr("SUPPORTS_REF_IMAGE_ARGS") = SD_SUPPORTS_REF_IMAGE_ARGS;

    // -------------------------------------------------------------------------
    // SDImage
    // -------------------------------------------------------------------------
    nb::class_<SDImageW>(m, "SDImage")
        .def(nb::init<>())
        .def_prop_ro("width",    [](SDImageW& s){ return s.img.width; })
        .def_prop_ro("height",   [](SDImageW& s){ return s.img.height; })
        .def_prop_ro("channels", [](SDImageW& s){ return s.img.channel; })
        .def_prop_ro("generation_info", [](SDImageW& s){ return s.generation_info; },
            "Generation metadata as JSON (``sdcpp.generation/v1``), or None for images not "
            "produced by stable-diffusion.cpp.")
        .def_prop_ro("is_valid", [](SDImageW& s){
            return s.img.data != nullptr && s.img.width > 0 && s.img.height > 0;
        })
        .def_prop_ro("data", [](SDImageW& s) -> nb::memoryview {
            if (!s.img.data || s.img.width == 0 || s.img.height == 0)
                throw std::runtime_error("Image has no valid data");
            return inferna::owned_memview(s.img.data, {(size_t) s.img.height, (size_t) s.img.width,
                                                       (size_t) s.img.channel});
        }, "A copy of the pixels as a uint8 memoryview shaped (height, width, channels); needs no numpy.")
        .def("to_numpy", [](SDImageW& s) -> inferna::Typed<nb::any> {
            if (!s.img.data || s.img.width == 0 || s.img.height == 0)
                throw std::runtime_error("Image has no valid data");
            // Produce a (H, W, C) uint8 ndarray that owns its own copy.
            size_t sz = (size_t)s.img.width * s.img.height * s.img.channel;
            uint8_t* buf = new uint8_t[sz];
            std::memcpy(buf, s.img.data, sz);
            size_t shape[3] = {s.img.height, s.img.width, s.img.channel};
            // The owner capsule deletes buf when the ndarray is gc'd.
            nb::capsule deleter(buf, [](void* p) noexcept { delete[] (uint8_t*)p; });
            return nb::cast(nb::ndarray<uint8_t, nb::numpy, nb::ndim<3>, nb::c_contig>(
                buf, 3, shape, deleter));
        })
        .def_static("from_numpy", [](nb::ndarray<> arr_any) {
            // Accept (H,W,C) or (H,W) uint8 arrays. We make a contiguous copy
            // since SDImage takes ownership of its own malloc'd buffer.
            nb::module_ np = nb::module_::import_("numpy");
            nb::object arr_obj = np.attr("ascontiguousarray")(
                nb::cast(arr_any), "dtype"_a = np.attr("uint8"));
            if (nb::cast<int>(arr_obj.attr("ndim")) == 2) {
                arr_obj = arr_obj.attr("__getitem__")(
                    nb::make_tuple(nb::slice(nb::none(), nb::none(), nb::none()),
                                   nb::slice(nb::none(), nb::none(), nb::none()),
                                   np.attr("newaxis")));
                arr_obj = np.attr("ascontiguousarray")(arr_obj);
            }
            auto arr = nb::cast<nb::ndarray<uint8_t, nb::ndim<3>, nb::c_contig>>(arr_obj);
            size_t h = arr.shape(0), w = arr.shape(1), c = arr.shape(2);
            if (h && w > (SIZE_MAX / h))
                throw std::overflow_error("Image dimensions too large");
            if (h * w && c > (SIZE_MAX / (h * w)))
                throw std::overflow_error("Image dimensions too large");
            size_t sz = h * w * c;
            auto* w_obj = new SDImageW{};
            w_obj->img.height  = (uint32_t)h;
            w_obj->img.width   = (uint32_t)w;
            w_obj->img.channel = (uint32_t)c;
            w_obj->img.data    = (uint8_t*)std::malloc(sz);
            if (!w_obj->img.data) {
                delete w_obj;
                throw std::bad_alloc();
            }
            std::memcpy(w_obj->img.data, arr.data(), sz);
            w_obj->owns = true;
            return inferna::own(w_obj);
        })
        .def("save_png", [](SDImageW& s, const std::string& path) {
            if (!s.img.data) throw std::runtime_error("Image has no valid data");
            int rc = stbi_write_png(path.c_str(), (int)s.img.width, (int)s.img.height,
                                    (int)s.img.channel, s.img.data,
                                    (int)(s.img.width * s.img.channel));
            if (rc == 0) throw std::runtime_error("Failed to write PNG file: " + path);
        })
        .def("save_jpg", [](SDImageW& s, const std::string& path, int quality) {
            if (!s.img.data) throw std::runtime_error("Image has no valid data");
            int rc = stbi_write_jpg(path.c_str(), (int)s.img.width, (int)s.img.height,
                                    (int)s.img.channel, s.img.data, quality);
            if (rc == 0) throw std::runtime_error("Failed to write JPEG file: " + path);
        }, "path"_a, "quality"_a = 90)
        .def_static("load_stb", [](const std::string& path, int desired_channels) {
            int w, h, c;
            unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, desired_channels);
            if (!data) throw std::runtime_error("Failed to load image: " + path);
            int actual_c = desired_channels > 0 ? desired_channels : c;
            size_t sz = (size_t)w * h * actual_c;
            auto* w_obj = new SDImageW{};
            w_obj->img.width   = (uint32_t)w;
            w_obj->img.height  = (uint32_t)h;
            w_obj->img.channel = (uint32_t)actual_c;
            w_obj->img.data    = (uint8_t*)std::malloc(sz);
            if (!w_obj->img.data) {
                stbi_image_free(data);
                delete w_obj;
                throw std::bad_alloc();
            }
            std::memcpy(w_obj->img.data, data, sz);
            stbi_image_free(data);
            w_obj->owns = true;
            return inferna::own(w_obj);
        }, "path"_a, "channels"_a = 0)
        // Used by the Python wrapper's set_init_image / set_mask_image / etc.
        // — opaque pointer tag the wrapper passes back to the C struct setters.
        .def("_c_image_addr", [](SDImageW& s){
            return (uintptr_t) (void*) &s.img;
        });

    // -------------------------------------------------------------------------
    // SDContextParams (sd_ctx_params_t)
    // -------------------------------------------------------------------------
    nb::class_<SDContextParamsW>(m, "SDContextParams")
        .def(nb::init<>())
        SD_PARAM_PATH(SDContextParamsW, p.model_path,                       model_path_s,                       "model_path")
        SD_PARAM_PATH(SDContextParamsW, p.clip_l_path,                      clip_l_path_s,                      "clip_l_path")
        SD_PARAM_PATH(SDContextParamsW, p.clip_g_path,                      clip_g_path_s,                      "clip_g_path")
        SD_PARAM_PATH(SDContextParamsW, p.clip_vision_path,                 clip_vision_path_s,                 "clip_vision_path")
        SD_PARAM_PATH(SDContextParamsW, p.t5xxl_path,                       t5xxl_path_s,                       "t5xxl_path")
        SD_PARAM_PATH(SDContextParamsW, p.llm_path,                         llm_path_s,                         "llm_path")
        SD_PARAM_PATH(SDContextParamsW, p.llm_vision_path,                  llm_vision_path_s,                  "llm_vision_path")
        SD_PARAM_PATH(SDContextParamsW, p.diffusion_model_path,             diffusion_model_path_s,             "diffusion_model_path")
        SD_PARAM_PATH(SDContextParamsW, p.high_noise_diffusion_model_path,  high_noise_diffusion_model_path_s,  "high_noise_diffusion_model_path")
        SD_PARAM_PATH(SDContextParamsW, p.uncond_diffusion_model_path,      uncond_diffusion_model_path_s,      "uncond_diffusion_model_path")
        SD_PARAM_PATH(SDContextParamsW, p.embeddings_connectors_path,       embeddings_connectors_path_s,       "embeddings_connectors_path")
        SD_PARAM_PATH(SDContextParamsW, p.vae_path,                         vae_path_s,                         "vae_path")
        SD_PARAM_PATH(SDContextParamsW, p.audio_vae_path,                   audio_vae_path_s,                   "audio_vae_path")
        SD_PARAM_PATH(SDContextParamsW, p.taesd_path,                       taesd_path_s,                       "taesd_path")
        SD_PARAM_PATH(SDContextParamsW, p.control_net_path,                 control_net_path_s,                 "control_net_path")
        SD_PARAM_PATH(SDContextParamsW, p.photo_maker_path,                 photo_maker_path_s,                 "photo_maker_path")
        SD_PARAM_PATH(SDContextParamsW, p.pulid_weights_path,               pulid_weights_path_s,               "pulid_weights_path")
        SD_PARAM_PATH(SDContextParamsW, p.tensor_type_rules,                tensor_type_rules_s,                "tensor_type_rules")
        SD_PARAM_VAL(SDContextParamsW, int, p.n_threads, "n_threads")
        SD_PARAM_VAL(SDContextParamsW, int, p.wtype, "wtype")
        SD_PARAM_VAL(SDContextParamsW, int, p.rng_type, "rng_type")
        SD_PARAM_VAL(SDContextParamsW, int, p.sampler_rng_type, "sampler_rng_type")
        SD_PARAM_VAL(SDContextParamsW, int, p.prediction, "prediction")
        SD_PARAM_VAL(SDContextParamsW, int, p.lora_apply_mode, "lora_apply_mode")
        SD_PARAM_VAL(SDContextParamsW, bool, p.enable_mmap, "enable_mmap")
        SD_PARAM_VAL(SDContextParamsW, bool, p.flash_attn, "flash_attn")
        SD_PARAM_VAL(SDContextParamsW, bool, p.diffusion_flash_attn, "diffusion_flash_attn")
        SD_PARAM_VAL(SDContextParamsW, bool, p.tae_preview_only, "tae_preview_only")
        SD_PARAM_VAL(SDContextParamsW, bool, p.diffusion_conv_direct, "diffusion_conv_direct")
        SD_PARAM_VAL(SDContextParamsW, bool, p.vae_conv_direct, "vae_conv_direct")
        SD_PARAM_VAL(SDContextParamsW, bool, p.force_sdxl_vae_conv_scale, "force_sdxl_vae_conv_scale")
        SD_PARAM_VAL(SDContextParamsW, int,  p.vae_format, "vae_format")
        SD_PARAM_PATH(SDContextParamsW, p.max_vram,        max_vram_s,        "max_vram")
        SD_PARAM_VAL(SDContextParamsW, bool, p.disable_prefetch, "disable_prefetch")
        SD_PARAM_VAL(SDContextParamsW, bool, p.disable_segmented_compute, "disable_segmented_compute")
        SD_PARAM_VAL(SDContextParamsW, bool, p.batched_cfg, "batched_cfg")
        .def_prop_rw("conditioning_cache_size",
            [](SDContextParamsW& s){ return s.p.conditioning_cache_size; },
            [](SDContextParamsW& s, int v){
                if (v < 0) throw std::invalid_argument(
                    "conditioning_cache_size must be >= 0, got " + std::to_string(v));
                s.p.conditioning_cache_size = v;
            }, "Maximum cached conditioning entries per context; 0 disables (default 4).")
        SD_PARAM_VAL(SDContextParamsW, bool, p.eager_load, "eager_load")
        SD_PARAM_VAL(SDContextParamsW, bool, p.auto_fit, "auto_fit")
        SD_PARAM_VAL(SDContextParamsW, float, p.linear_scale, "linear_scale")
        SD_PARAM_VAL(SDContextParamsW, float, p.attn_scale, "attn_scale")
        SD_PARAM_PATH(SDContextParamsW, p.backend,         backend_s,         "backend")
        SD_PARAM_PATH(SDContextParamsW, p.params_backend,  params_backend_s,  "params_backend")
        SD_PARAM_PATH(SDContextParamsW, p.rpc_servers,     rpc_servers_s,     "rpc_servers")
        SD_PARAM_PATH(SDContextParamsW, p.tokenizer,       tokenizer_s,       "tokenizer")
        .def_prop_rw("embeddings",
            [](SDContextParamsW& s) {
                nb::list out;
                for (auto& kv : s.embeddings_owned) {
                    out.append(nb::make_tuple(kv.first, kv.second));
                }
                return out;
            },
            [](SDContextParamsW& s, nb::iterable v) {
                s.embeddings_owned.clear();
                for (nb::handle item : v) {
                    auto seq = nb::cast<nb::sequence>(nb::borrow(item));
                    if (nb::len(seq) != 2) {
                        throw std::runtime_error("embeddings entries must be (name, path) pairs");
                    }
                    auto name = nb::cast<std::string>(seq[0]);
                    auto path = nb::cast<std::string>(seq[1]);
                    s.embeddings_owned.emplace_back(std::move(name), std::move(path));
                }
                s.sync_embeddings();
            })
        .def("__str__", [](SDContextParamsW& s){
            char* str = sd_ctx_params_to_str(&s.p);
            std::string out = str ? std::string(str) : std::string("SDContextParams()");
            if (str) std::free(str);
            return out;
        });

    // -------------------------------------------------------------------------
    // SDSampleParams (sd_sample_params_t — note the embedded guidance struct)
    // -------------------------------------------------------------------------
    nb::class_<SDSampleParamsW>(m, "SDSampleParams")
        .def(nb::init<>())
        SD_PARAM_VAL(SDSampleParamsW, int,   p.sample_method, "sample_method")
        SD_PARAM_VAL(SDSampleParamsW, int,   p.scheduler, "scheduler")
        SD_PARAM_VAL(SDSampleParamsW, int,   p.sample_steps, "sample_steps")
        SD_PARAM_VAL(SDSampleParamsW, float, p.eta, "eta")
        SD_PARAM_VAL(SDSampleParamsW, int,   p.shifted_timestep, "shifted_timestep")
        SD_PARAM_VAL(SDSampleParamsW, float, p.flow_shift, "flow_shift")
        SD_PARAM_PATH(SDSampleParamsW, p.extra_sample_args, extra_sample_args_s, "extra_sample_args")
        SD_PARAM_VAL(SDSampleParamsW, float, p.guidance.txt_cfg, "cfg_scale")
        SD_PARAM_VAL(SDSampleParamsW, float, p.guidance.img_cfg, "img_cfg_scale")
        SD_PARAM_VAL(SDSampleParamsW, float, p.guidance.distilled_guidance, "distilled_guidance")
        SD_PARAM_VAL(SDSampleParamsW, float, p.guidance.slg.scale, "slg_scale")
        SD_PARAM_VAL(SDSampleParamsW, float, p.guidance.slg.layer_start, "slg_layer_start")
        SD_PARAM_VAL(SDSampleParamsW, float, p.guidance.slg.layer_end, "slg_layer_end")
        .def_prop_rw("slg_layers",
            [](SDSampleParamsW& s) {
                std::vector<int> out;
                for (size_t i = 0; i < s.p.guidance.slg.layer_count; ++i)
                    out.push_back(s.p.guidance.slg.layers[i]);
                return out;
            },
            [](SDSampleParamsW& s, const std::vector<int>& v) {
                s.slg_layers_owned = v;
                if (s.slg_layers_owned.empty()) {
                    s.p.guidance.slg.layers = nullptr;
                    s.p.guidance.slg.layer_count = 0;
                } else {
                    s.p.guidance.slg.layers = s.slg_layers_owned.data();
                    s.p.guidance.slg.layer_count = s.slg_layers_owned.size();
                }
            })
        .def_prop_rw("custom_sigmas",
            [](SDSampleParamsW& s) {
                std::vector<float> out;
                for (int i = 0; i < s.p.custom_sigmas_count; ++i)
                    out.push_back(s.p.custom_sigmas[i]);
                return out;
            },
            [](SDSampleParamsW& s, const std::vector<float>& v) {
                s.custom_sigmas_owned = v;
                if (s.custom_sigmas_owned.empty()) {
                    s.p.custom_sigmas = nullptr;
                    s.p.custom_sigmas_count = 0;
                } else {
                    s.p.custom_sigmas = s.custom_sigmas_owned.data();
                    s.p.custom_sigmas_count = (int)s.custom_sigmas_owned.size();
                }
            })
        .def("__str__", [](SDSampleParamsW& s) {
            char* str = sd_sample_params_to_str(&s.p);
            std::string out = str ? std::string(str) : std::string("SDSampleParams()");
            if (str) std::free(str);
            return out;
        });

    // -------------------------------------------------------------------------
    // SDImageGenParams (sd_img_gen_params_t)
    // -------------------------------------------------------------------------
    nb::class_<SDImageGenParamsW>(m, "SDImageGenParams")
        .def(nb::init<>())
        SD_PARAM_PATH(SDImageGenParamsW, p.prompt,            prompt_s,            "prompt")
        SD_PARAM_PATH(SDImageGenParamsW, p.negative_prompt,   negative_prompt_s,   "negative_prompt")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.clip_skip, "clip_skip")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.width, "width")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.height, "height")
        SD_PARAM_VAL(SDImageGenParamsW, int64_t, p.seed, "seed")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.batch_count, "batch_count")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.strength, "strength")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.control_strength, "control_strength")
        // Reference-image processing. `ref_image_args` is the upstream
        // key=value passthrough; the two booleans are the legacy view that
        // upstream now expresses as resize_before_vae / ref_index_mode.
        .def_prop_rw("ref_image_args",
            [](SDImageGenParamsW& s) { return s.ref_image_args_user; },
            [](SDImageGenParamsW& s, const std::string& v) {
                s.ref_image_args_user = v;
                s.rebuild_ref_image_args();
            })
        .def_prop_rw("auto_resize_ref_image",
            [](SDImageGenParamsW& s) { return s.auto_resize_ref_image; },
            [](SDImageGenParamsW& s, bool v) {
                s.auto_resize_ref_image = v;
                s.rebuild_ref_image_args();
            })
        .def_prop_rw("increase_ref_index",
            [](SDImageGenParamsW& s) { return s.increase_ref_index; },
            [](SDImageGenParamsW& s, bool v) {
                s.increase_ref_index = v;
                s.rebuild_ref_image_args();
            })
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.qwen_image_layers, "qwen_image_layers")
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.circular_x, "circular_x")
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.circular_y, "circular_y")
        // VAE tiling
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.vae_tiling_params.enabled, "vae_tiling_enabled")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.vae_tiling_params.tile_size_w, "vae_tile_size_x")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.vae_tiling_params.tile_size_h, "vae_tile_size_y")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.vae_tiling_params.target_overlap, "vae_tile_overlap")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.vae_tiling_params.rel_size_w, "vae_tile_rel_size_x")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.vae_tiling_params.rel_size_h, "vae_tile_rel_size_y")
        // Cache params
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.mode, "cache_mode")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.reuse_threshold, "cache_threshold")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.start_percent, "cache_start_percent")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.end_percent, "cache_end_percent")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.error_decay_rate, "cache_error_decay_rate")
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.cache.use_relative_threshold, "cache_use_relative_threshold")
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.cache.reset_error_on_compute, "cache_reset_error_on_compute")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.Fn_compute_blocks, "cache_fn_compute_blocks")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.Bn_compute_blocks, "cache_bn_compute_blocks")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.residual_diff_threshold, "cache_residual_diff_threshold")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.max_warmup_steps, "cache_max_warmup_steps")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.max_cached_steps, "cache_max_cached_steps")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.max_continuous_cached_steps, "cache_max_continuous_cached_steps")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.taylorseer_n_derivatives, "cache_taylorseer_n_derivatives")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.taylorseer_skip_interval, "cache_taylorseer_skip_interval")
        SD_PARAM_PATH(SDImageGenParamsW, p.cache.scm_mask, scm_mask_s, "cache_scm_mask")
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.cache.scm_policy_dynamic, "cache_scm_policy_dynamic")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.spectrum_w, "cache_spectrum_w")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.spectrum_m, "cache_spectrum_m")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.spectrum_lam, "cache_spectrum_lam")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.spectrum_window_size, "cache_spectrum_window_size")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.spectrum_flex_window, "cache_spectrum_flex_window")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.cache.spectrum_warmup_steps, "cache_spectrum_warmup_steps")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.cache.spectrum_stop_percent, "cache_spectrum_stop_percent")
        // Hires-fix
        SD_PARAM_VAL(SDImageGenParamsW, bool,   p.hires.enabled, "hires_enabled")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.hires.upscaler, "hires_upscaler")
        SD_PARAM_PATH(SDImageGenParamsW, p.hires.model_path, hires_model_path_s, "hires_model_path")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.hires.scale, "hires_scale")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.hires.target_width,  "hires_target_width")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.hires.target_height, "hires_target_height")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.hires.steps, "hires_steps")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.hires.denoising_strength, "hires_denoising_strength")
        SD_PARAM_VAL(SDImageGenParamsW, int,    p.hires.upscale_tile_size, "hires_tile_size")
        // Photo maker
        SD_PARAM_PATH(SDImageGenParamsW, p.pm_params.id_embed_path, pm_id_embed_path_s, "pm_id_embed_path")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.pm_params.style_strength, "pm_style_strength")
        // PuLID (identity conditioning; pairs with SDContextParams.pulid_weights_path)
        SD_PARAM_PATH(SDImageGenParamsW, p.pulid_params.id_embedding_path, pulid_id_embedding_path_s, "pulid_id_embedding_path")
        SD_PARAM_VAL(SDImageGenParamsW, float,  p.pulid_params.id_weight, "pulid_id_weight")
        // sample_params is the SDSampleParams handle. Setting it copies; getting
        // returns a reference that the caller can mutate (write-through).
        .def_prop_rw("sample_params",
            [](SDImageGenParamsW& s) -> SDSampleParamsW& { return s.sample; },
            [](SDImageGenParamsW& s, SDSampleParamsW& v) {
                s.sample = SDSampleParamsW();  // re-init owning vectors
                s.sample.p = v.p;
                s.sample.slg_layers_owned = v.slg_layers_owned;
                s.sample.custom_sigmas_owned = v.custom_sigmas_owned;
                s.sample.extra_sample_args_s = v.extra_sample_args_s;
                if (!s.sample.slg_layers_owned.empty())
                    s.sample.p.guidance.slg.layers = s.sample.slg_layers_owned.data();
                if (!s.sample.custom_sigmas_owned.empty())
                    s.sample.p.custom_sigmas = s.sample.custom_sigmas_owned.data();
                s.sample.p.extra_sample_args =
                    s.sample.extra_sample_args_s ? s.sample.extra_sample_args_s->c_str() : nullptr;
                s.sync_sample();
            },
            nb::rv_policy::reference_internal)
        .def("set_init_image", [](SDImageGenParamsW& s, nb::handle img, nb::object pyref){
            nb::object used = promote_gray(img);
            s.p.init_image = nb::cast<SDImageW&>(used).img;
            s.init_image_ref = nb::make_tuple(pyref, used);
        })
        .def("set_mask_image", [](SDImageGenParamsW& s, SDImageW& img, nb::object pyref){
            s.p.mask_image = img.img;
            s.mask_image_ref = pyref;
        })
        .def("set_control_image", [](SDImageGenParamsW& s, nb::handle img, nb::object pyref){
            nb::object used = promote_gray(img);
            s.p.control_image = nb::cast<SDImageW&>(used).img;
            s.control_image_ref = nb::make_tuple(pyref, used);
        })
        .def("set_ref_images", [](SDImageGenParamsW& s, nb::list images){
            s.ref_images_buf.clear();
            if (images.size() == 0) {
                s.p.ref_images = nullptr;
                s.p.ref_images_count = 0;
                s.ref_images_pyref = nb::object();
                return;
            }
            nb::list used;
            for (auto h : images) used.append(promote_gray(h));
            for (auto h : used) s.ref_images_buf.push_back(nb::cast<SDImageW&>(h).img);
            s.p.ref_images = s.ref_images_buf.data();
            s.p.ref_images_count = (int)s.ref_images_buf.size();
            s.ref_images_pyref = nb::make_tuple(images, used);  // keep all SDImage refs alive
        })
        .def("set_pm_id_images", [](SDImageGenParamsW& s, nb::list images){
            s.pm_id_images_buf.clear();
            if (images.size() == 0) {
                s.p.pm_params.id_images = nullptr;
                s.p.pm_params.id_images_count = 0;
                s.pm_id_images_pyref = nb::object();
                return;
            }
            nb::list used;
            for (auto h : images) used.append(promote_gray(h));
            for (auto h : used) s.pm_id_images_buf.push_back(nb::cast<SDImageW&>(h).img);
            s.p.pm_params.id_images = s.pm_id_images_buf.data();
            s.p.pm_params.id_images_count = (int)s.pm_id_images_buf.size();
            s.pm_id_images_pyref = nb::make_tuple(images, used);
        })
        .def("set_loras", [](SDImageGenParamsW& s, nb::list loras){
            // Build into locals first: a bad entry must leave the old LoRAs in place.
            // Clearing first left p.loras pointing at destroyed path strings.
            std::vector<std::string> paths;
            std::vector<sd_lora_t> buf;
            paths.reserve(loras.size());  // no reallocation: entries keep c_str() pointers
            buf.reserve(loras.size());
            size_t i = 0;
            for (auto h : loras) {
                nb::dict d = nb::cast<nb::dict>(h);
                if (!d.contains("path"))
                    throw nb::key_error(("loras[" + std::to_string(i) + "] has no 'path'").c_str());
                paths.push_back(nb::cast<std::string>(d["path"]));
                sd_lora_t entry{};
                entry.path = paths.back().c_str();
                entry.multiplier = d.contains("multiplier")
                    ? nb::cast<float>(d["multiplier"]) : 1.0f;
                entry.is_high_noise = d.contains("is_high_noise")
                    ? nb::cast<bool>(d["is_high_noise"]) : false;
                buf.push_back(entry);
                ++i;
            }
            s.lora_paths_owned.swap(paths);
            s.loras_buf.swap(buf);
            s.p.loras = s.loras_buf.empty() ? nullptr : s.loras_buf.data();
            s.p.lora_count = (uint32_t)s.loras_buf.size();
        })
        .def("__str__", [](SDImageGenParamsW& s) {
            s.sync_sample();
            char* str = sd_img_gen_params_to_str(&s.p);
            std::string out = str ? std::string(str) : std::string("SDImageGenParams()");
            if (str) std::free(str);
            return out;
        });

    // -------------------------------------------------------------------------
    // SDContext
    // -------------------------------------------------------------------------
    nb::class_<SDContextW>(m, "SDContext")
        .def(nb::init<SDContextParamsW&>(), "params"_a)
        .def_prop_ro("_busy_lock", [](SDContextW& s){ return s.busy_lock; })
        .def("_try_acquire_busy", &SDContextW::try_acquire_busy)
        .def("close", [](SDContextW& s){
            // a running generate_* holds the lock
            inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
            if (s.ctx) { free_sd_ctx(s.ctx); s.ctx = nullptr; }
        })
        .def("cancel", [](SDContextW& s, int mode){
            // Request cancellation of an in-progress generation. Meant to be
            // called from another thread while generate_* runs with the GIL
            // released; mode is an SD_CANCEL_* value.
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            sd_cancel_generation(s.ctx, (sd_cancel_mode_t) mode);
        }, "mode"_a = (int) SD_CANCEL_ALL)
        .def_prop_ro("is_valid", [](SDContextW& s){ return s.ctx != nullptr; })
        .def_prop_ro("supports_image_generation", [](SDContextW& s){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            return (bool) sd_ctx_supports_image_generation(s.ctx);
        })
        .def_prop_ro("supports_video_generation", [](SDContextW& s){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            return (bool) sd_ctx_supports_video_generation(s.ctx);
        })
        .def("load_control_net", [](SDContextW& s, const std::string& path){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            nb::module_::import_("inferna.utils.validation").attr("validate_model_file")(
                path, "kind"_a = "ControlNet model");
            bool ok;
            {
                inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
                nb::gil_scoped_release rel;
                ok = sd_ctx_load_control_net(s.ctx, path.c_str());
            }
            if (!ok) throw std::runtime_error("Failed to load ControlNet from " + path);
        }, "path"_a, "Load or replace the ControlNet without reloading the model.")
        .def("unload_control_net", [](SDContextW& s){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            bool ok;
            {
                inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
                nb::gil_scoped_release rel;
                ok = sd_ctx_unload_control_net(s.ctx);
            }
            if (!ok) throw std::runtime_error("Failed to unload ControlNet");
        })
        .def_prop_ro("has_control_net", [](SDContextW& s){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            return sd_ctx_has_control_net(s.ctx);
        })
        .def("get_model_version_name", [](SDContextW& s){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            return std::string(sd_get_model_version_name(s.ctx));
        })
        .def("get_default_sample_method", [](SDContextW& s){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            return (int) sd_get_default_sample_method(s.ctx);
        })
        .def("get_default_scheduler", [](SDContextW& s, std::optional<int> sm){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            sample_method_t method = sm ? (sample_method_t)*sm
                                        : sd_get_default_sample_method(s.ctx);
            return (int) sd_get_default_scheduler(s.ctx, method);
        }, "sample_method"_a = nb::none())
        .def("set_generation_progress_callback", [](SDContextW& s, inferna::Callback cb){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            // upstream: register or clear only while the context is idle
            inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
            if (cb.is_none()) sd_set_generation_progress_callback(s.ctx, nullptr, nullptr);
            else sd_set_generation_progress_callback(s.ctx, _c_generation_progress_cb, cb.ptr());
            s.gen_progress_cb = cb;
        }, "callback"_a.none(),
           "Set this context's progress callback, or clear it with None. It receives "
           "(stage, detail, unit, sample_pass, completed, total); total == 0 means unknown.")
        .def("set_progress_callback", [](SDContextW& s, inferna::Callback cb){
            inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
            int d = (int) SDContextW::is_set(cb) - (int) SDContextW::is_set(s.progress_cb);
            s.progress_cb = cb;
            adjust_ctx_hooks(d, 0);
        }, "callback"_a.none(),
           "Receive sd's step progress, (step, steps, seconds_per_step), for generations on "
           "this context only; None clears it. Takes precedence over the module-level "
           "set_progress_callback on the generating thread.")
        .def("set_log_callback", [](SDContextW& s, inferna::Callback cb){
            inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
            int d = (int) SDContextW::is_set(cb) - (int) SDContextW::is_set(s.log_cb);
            s.log_cb = cb;
            adjust_ctx_hooks(0, d);
        }, "callback"_a.none(),
           "Receive sd's log lines, (level, text), emitted while this context generates; "
           "None clears it. Takes precedence over the module-level set_log_callback.")
        .def("generate_with_params", [](SDContextW& s, SDImageGenParamsW& params){
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            params.sync_sample();
            sd_image_generation_result_t* result = nullptr;
            bool ok = false;

            {
                inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
                RunningOn running(&s);
                nb::gil_scoped_release rel;
                ok = generate_image(s.ctx, &params.p, &result);
            }

            if (!result) throw std::runtime_error("Image generation failed");
            nb::list out = take_image_result(result);
            int batch = (int) out.size();
            if (!ok || batch == 0) throw std::runtime_error("Image generation failed");

            int n_invalid = 0;
            for (auto h : out) {
                const sd_image_t& img = nb::cast<SDImageW&>(h).img;
                if (!img.data || img.width == 0 || img.height == 0) n_invalid++;
            }

            if (n_invalid == batch) {
                throw std::runtime_error(
                    "Image generation failed: all images have invalid data. "
                    "This usually means GPU memory allocation failed (out of memory). "
                    "Try a smaller model quantization (e.g. Q4_K_M), reduced dimensions, "
                    "or --offload-to-cpu (note: offloading may not work for all model "
                    "architectures, e.g. z-image).");
            }
            if (n_invalid > 0) {
                nb::module_ warnings = nb::module_::import_("warnings");
                std::string msg = std::to_string(n_invalid) + "/"
                    + std::to_string(batch) + " images failed to generate "
                    "(likely GPU memory allocation failure)";
                warnings.attr("warn")(msg);
            }
            return out;
        })
        .def("generate_video_raw", [](SDContextW& s,
                const std::string& prompt,
                const std::string& negative_prompt,
                int width, int height, int video_frames,
                int sample_method, int scheduler,
                int sample_steps, float cfg_scale,
                int64_t seed, int clip_skip, float strength,
                float eta, float moe_boundary, float vace_strength,
                nb::object init_image,
                nb::object end_image,
                int fps, nb::list loras, float flow_shift) {
            if (!s.ctx) throw std::runtime_error("Context not initialized");
            sd_vid_gen_params_t vid_params;
            sd_vid_gen_params_init(&vid_params);
            vid_params.prompt = prompt.c_str();
            vid_params.negative_prompt = negative_prompt.c_str();
            vid_params.width = width;
            vid_params.height = height;
            vid_params.video_frames = video_frames;
            vid_params.clip_skip = clip_skip;
            vid_params.strength = strength;
            vid_params.seed = seed;
            vid_params.sample_params.sample_method = (sample_method_t) sample_method;
            vid_params.sample_params.scheduler = (scheduler_t) scheduler;
            vid_params.sample_params.sample_steps = sample_steps;
            vid_params.sample_params.guidance.txt_cfg = cfg_scale;
            vid_params.sample_params.eta = eta;
            vid_params.moe_boundary = moe_boundary;
            vid_params.vace_strength = vace_strength;
            if (fps > 0) vid_params.fps = fps;
            vid_params.sample_params.flow_shift = flow_shift;
            // the locals keep promoted copies alive through the call
            nb::object init_used = init_image.is_none() ? init_image : promote_gray(init_image);
            nb::object end_used  = end_image.is_none() ? end_image : promote_gray(end_image);
            if (!init_used.is_none()) vid_params.init_image = nb::cast<SDImageW&>(init_used).img;
            if (!end_used.is_none())  vid_params.end_image  = nb::cast<SDImageW&>(end_used).img;

            // Optional LoRAs (list of {path, multiplier?, is_high_noise?}). The
            // backing storage only needs to outlive the generate_video call below.
            std::vector<std::string> lora_paths;
            std::vector<sd_lora_t> lora_buf;
            if (loras.size() > 0) {
                lora_paths.reserve(loras.size());
                lora_buf.reserve(loras.size());
                for (auto h : loras) {
                    nb::dict d = nb::cast<nb::dict>(h);
                    lora_paths.push_back(nb::cast<std::string>(d["path"]));
                    sd_lora_t entry{};
                    entry.path = lora_paths.back().c_str();
                    entry.multiplier = d.contains("multiplier")
                        ? nb::cast<float>(d["multiplier"]) : 1.0f;
                    entry.is_high_noise = d.contains("is_high_noise")
                        ? nb::cast<bool>(d["is_high_noise"]) : false;
                    lora_buf.push_back(entry);
                }
                vid_params.loras = lora_buf.data();
                vid_params.lora_count = (uint32_t) lora_buf.size();
            }

            sd_video_generation_result_t* result = nullptr;
            bool ok = false;
            {
                inferna::BusyGuard guard(s.busy_lock, SDContextW::kBusyMsg);
                RunningOn running(&s);
                nb::gil_scoped_release rel;
                ok = generate_video(s.ctx, &vid_params, &result);
            }

            if (!result) throw std::runtime_error("Video generation failed");
            // Generated audio is not exposed; the result free releases it.
            nb::list out = take_video_result(result);
            if (!ok) throw std::runtime_error("Video generation failed");

            int num_frames_out = (int) out.size();
            int n_invalid = 0;
            for (auto h : out)
                if (!nb::cast<SDImageW&>(h).img.data) n_invalid++;
            if (num_frames_out > 0 && n_invalid == num_frames_out)
                throw std::runtime_error(
                    "Video generation failed: all frames have invalid data. "
                    "This usually means GPU memory allocation failed (out of memory).");
            if (n_invalid > 0) {
                nb::module_ warnings = nb::module_::import_("warnings");
                std::string msg = std::to_string(n_invalid) + "/"
                    + std::to_string(num_frames_out) + " video frames failed to generate";
                warnings.attr("warn")(msg);
            }
            return out;
        });

    // -------------------------------------------------------------------------
    // Upscaler
    // -------------------------------------------------------------------------
    nb::class_<ADetailerW>(m, "ADetailer")
        .def(nb::init<const std::string&, int, std::optional<std::string>, std::optional<std::string>>(),
             "detector_path"_a, "n_threads"_a = -1, "backend"_a = nb::none(), "params_backend"_a = nb::none())
        .def_prop_ro("is_valid", [](ADetailerW& s){ return s.ctx != nullptr; })
        .def_prop_ro("_busy_lock", [](ADetailerW& s){ return s.busy_lock; })
        .def("close", [](ADetailerW& s){
            inferna::BusyGuard guard(s.busy_lock, ADetailerW::kBusyMsg);
            free_adetailer_ctx(s.ctx);
            s.ctx = nullptr;
        })
        .def("detail", [](ADetailerW& s, SDContextW& sd, SDImageW& image, SDImageGenParamsW& params,
                          std::optional<std::string> prompt, std::optional<std::string> negative_prompt,
                          std::optional<std::string> extra_args) -> inferna::Typed<SDImageW> {
            if (!s.ctx) throw std::runtime_error("ADetailer has been closed");
            if (!sd.ctx) throw std::runtime_error("Context not initialized");
            if (!image.img.data) throw std::invalid_argument("image has no data");
            params.sync_sample();
            auto c = [](const std::optional<std::string>& v){ return v ? v->c_str() : nullptr; };
            sd_adetailer_params_t ad{c(prompt), c(negative_prompt), c(extra_args)};
            sd_image_generation_result_t* result = nullptr;
            bool ok;
            {
                // adetail_image runs generate_image on `sd`
                inferna::BusyGuard guard(s.busy_lock, ADetailerW::kBusyMsg);
                inferna::BusyGuard sd_guard(sd.busy_lock, SDContextW::kBusyMsg);
                nb::gil_scoped_release rel;
                ok = adetail_image(s.ctx, sd.ctx, image.img, &ad, &params.p, &result);
            }
            nb::list out = result ? take_image_result(result) : nb::list();
            if (!ok || out.size() != 1)
                throw std::runtime_error("ADetailer failed; see the stable-diffusion.cpp log");
            return nb::object(out[0]);
        }, "sd_ctx"_a, "image"_a, "params"_a, "prompt"_a = nb::none(), "negative_prompt"_a = nb::none(),
           "extra_args"_a = nb::none(),
           "Detect regions in image and re-inpaint each with sd_ctx; returns the composited image.");

    nb::class_<UpscalerW>(m, "Upscaler")
        .def(nb::init<const std::string&, bool, int, int,
                      std::optional<std::string>, std::optional<std::string>>(),
             "model_path"_a, "direct"_a = false,
             "n_threads"_a = -1, "tile_size"_a = 0,
             "backend"_a = nb::none(), "params_backend"_a = nb::none())
        .def_prop_ro("is_valid", [](UpscalerW& s){ return s.ctx != nullptr; })
        .def_prop_ro("upscale_factor", [](UpscalerW& s){
            return s.ctx ? get_upscale_factor(s.ctx) : 0;
        })
        .def("upscale", [](UpscalerW& s, SDImageW& image, int factor) -> inferna::Typed<SDImageW> {
            inferna::BusyScope busy(s.busy, "Upscaler is in use by another thread; create one per thread");
            if (!s.ctx) throw std::runtime_error("Upscaler not initialized");
            if (factor == 0) factor = get_upscale_factor(s.ctx);
            sd_image_generation_result_t* result = nullptr;
            bool ok;
            {
                nb::gil_scoped_release rel;
                ok = ::upscale(s.ctx, image.img, (uint32_t)factor, &result);
            }
            if (!result) throw std::runtime_error("Upscaling failed");
            nb::list out = take_image_result(result);
            if (!ok || out.size() == 0 || !nb::cast<SDImageW&>(out[0]).img.data)
                throw std::runtime_error("Upscaling failed");
            return nb::object(out[0]);
        }, "image"_a, "factor"_a = 0);

    // -------------------------------------------------------------------------
    // Module-level functions
    // -------------------------------------------------------------------------
    m.def("get_num_cores", [](){ return sd_get_num_physical_cores(); });
    m.def("get_system_info", [](){
        const char* info = sd_get_system_info();
        return info ? std::string(info) : std::string();
    });
    // sd.cpp checks only `v < COUNT`, so a negative value would index before
    // its name table; its str_to_* return COUNT for an unknown name.
#define SD_ENUM_STR(py, ctype, count, name_fn, parse_fn)                                  \
    m.def(py "_name", [](int v){                                                          \
        if (v < 0 || v >= (int) count)                                                    \
            throw std::invalid_argument("unknown " py " " + std::to_string(v));          \
        return std::string(name_fn((ctype) v));                                           \
    }, "value"_a);                                                                        \
    m.def(py "_from_str", [](const std::string& s){                                       \
        int v = (int) parse_fn(s.c_str());                                                \
        if (v == (int) count) throw std::invalid_argument("unknown " py " '" + s + "'"); \
        return v;                                                                         \
    }, "name"_a);
    SD_ENUM_STR("type",            sd_type_t,           SD_TYPE_COUNT,           sd_type_name,            str_to_sd_type)
    SD_ENUM_STR("rng_type",        rng_type_t,          RNG_TYPE_COUNT,          sd_rng_type_name,        str_to_rng_type)
    SD_ENUM_STR("sample_method",   sample_method_t,     SAMPLE_METHOD_COUNT,     sd_sample_method_name,   str_to_sample_method)
    SD_ENUM_STR("scheduler",       scheduler_t,         SCHEDULER_COUNT,         sd_scheduler_name,       str_to_scheduler)
    SD_ENUM_STR("prediction",      prediction_t,        PREDICTION_COUNT,        sd_prediction_name,      str_to_prediction)
    SD_ENUM_STR("preview",         preview_t,           PREVIEW_COUNT,           sd_preview_name,         str_to_preview)
    SD_ENUM_STR("lora_apply_mode", lora_apply_mode_t,   LORA_APPLY_MODE_COUNT,   sd_lora_apply_mode_name, str_to_lora_apply_mode)
    SD_ENUM_STR("hires_upscaler",  sd_hires_upscaler_t, SD_HIRES_UPSCALER_COUNT, sd_hires_upscaler_name,  str_to_sd_hires_upscaler)
#undef SD_ENUM_STR
    m.def("version", [](){ return std::string(sd_version()); });
    m.def("commit",  [](){ return std::string(sd_commit()); });
    m.def("list_devices", [](){
        // load backends from inferna's path first; sd.cpp's fallback loader
        // searches next to the executable
        inferna::load_all_backends();
        std::string out(sd_list_devices(nullptr, 0), '\0');
        sd_list_devices(out.data(), out.size() + 1);
        return out;
    }, "Tab-separated 'name\\tdescription' lines, one per ggml backend device.");

    m.def("convert_native", [](std::optional<std::string> model_path,
                               std::optional<std::string> clip_l_path,
                               std::optional<std::string> clip_g_path,
                               std::optional<std::string> t5xxl_path,
                               std::optional<std::string> diffusion_model_path,
                               std::optional<std::string> vae_path,
                               const std::string& output_path,
                               int output_type,
                               std::optional<std::string> tensor_type_rules,
                               bool convert_name,
                               int n_threads) {
        auto c = [](const std::optional<std::string>& v){ return v ? v->c_str() : nullptr; };
        nb::gil_scoped_release rel;
        return (bool) convert_with_components(c(model_path), c(clip_l_path), c(clip_g_path), c(t5xxl_path),
                                              c(diffusion_model_path), c(vae_path), output_path.c_str(),
                                              (sd_type_t)output_type,
                                              // sd.cpp builds a std::string from it; null crashes
                                              tensor_type_rules ? tensor_type_rules->c_str() : "", convert_name,
                                              n_threads, /*loras=*/nullptr, /*lora_count=*/0);
    });

    // The imatrix is process-wide: collection accumulates over every
    // generation, and convert() uses whatever is loaded or collected.
    m.def("enable_imatrix_collection",  [](){ enable_imatrix_collection(); });
    m.def("disable_imatrix_collection", [](){ disable_imatrix_collection(); });
    m.def("load_imatrix", [](const std::string& path){
        nb::module_::import_("inferna.utils.validation").attr("validate_imatrix_file")(path);
        if (!load_imatrix(path.c_str())) throw std::runtime_error("Failed to load imatrix from " + path);
    }, "path"_a);
    m.def("save_imatrix", [](const std::string& path){ save_imatrix(path.c_str()); }, "path"_a);

    m.def("preprocess_canny", [](SDImageW& img, float high_threshold, float low_threshold,
                                  float weak, float strong, bool inverse) {
        return (bool) preprocess_canny(img.img, high_threshold, low_threshold,
                                       weak, strong, inverse);
    });

    // A callback left installed at exit would be released by this module's
    // static destructors after interpreter shutdown, which segfaults.
    nb::module_::import_("atexit").attr("register")(nb::cpp_function([](){
        {
            std::lock_guard<std::mutex> lk(g_hook_mu);
            g_hooks_shutdown = true;
        }
        sd_set_log_callback(nullptr, nullptr);
        sd_set_progress_callback(nullptr, nullptr);
        sd_set_preview_callback(nullptr, PREVIEW_NONE, 1, false, false, nullptr);
        g_log_cb.set(nb::object());
        g_progress_cb.set(nb::object());
        g_preview_cb.set(nb::object());
    }));
    m.def("set_log_callback", [](inferna::Callback cb){
        g_log_cb.set(cb);
        sync_hooks();
    }, "cb"_a.none());
    m.def("set_progress_callback", [](inferna::Callback cb){
        g_progress_cb.set(cb);
        sync_hooks();
    }, "cb"_a.none());
    m.def("set_preview_callback", [](inferna::Callback cb, int mode, int interval,
                                      bool denoised, bool noisy){
        g_preview_cb.set(cb);
        if (cb.is_none())
            sd_set_preview_callback(nullptr, PREVIEW_NONE, 1, false, false, nullptr);
        else
            sd_set_preview_callback(_c_preview_cb, (preview_t)mode, interval,
                                    denoised, noisy, nullptr);
    }, "cb"_a.none(), "mode"_a, "interval"_a, "denoised"_a, "noisy"_a);

    m.def("ggml_backend_load_all", [](){
        inferna::load_all_backends();
    });

    // Test hook: invokes the registered preview callback with a single
    // synthetic frame whose pixel buffer is overwritten and freed *before*
    // this function returns. Lets the test suite assert that frames retained
    // by the Python callback past its return contain the original pixel data
    // (i.e. were copied on the C++ side rather than borrowing the sd.cpp-
    // owned buffer that gets reused on the next sampling step). Not part of
    // the public API; test-only.
    m.def("_test_invoke_preview_cb", [](uint32_t width, uint32_t height,
                                         uint32_t channels, uint8_t fill_byte){
        size_t sz = (size_t)width * height * channels;
        uint8_t* buf = (uint8_t*) std::malloc(sz);
        if (!buf) throw std::bad_alloc();
        std::memset(buf, fill_byte, sz);
        sd_image_t img{};
        img.width = width;
        img.height = height;
        img.channel = channels;
        img.data = buf;
        _c_preview_cb(/*step=*/999, /*frame_count=*/1, &img,
                      /*is_noisy=*/false, /*data=*/nullptr);
        // Simulate sd.cpp reusing the buffer on the next sampling step:
        // overwrite, then free. A wrapper that borrowed `buf` will now read
        // poisoned/freed memory; a wrapper that deep-copied will be fine.
        std::memset(buf, (uint8_t)~fill_byte, sz);
        std::free(buf);
    }, "width"_a, "height"_a, "channels"_a, "fill_byte"_a);
}
