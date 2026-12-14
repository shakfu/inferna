// nanobind bindings for llama.cpp: the `inferna._native.llama` submodule. The
// public Python API is `inferna.llama.llama_cpp`, which re-exports it and adds
// pure-Python helpers.
//
// Companion TUs: mtmd.cpp (multimodal), tts.cpp (TTS helpers), enums.cpp
// (integer enum constants). Cross-TU pointer access goes through llama.hpp.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "llama.h"
#include "common/arrays.hpp"
#include "common/typing.hpp"
#include "ggml-backend.h"  // ok here — this TU only sees llama.cpp's vendored copy
#include "ggml-cpu.h"
#include "gguf.h"
#include "ggml-opt.h"

#include "llama.hpp"
#include "module.hpp"
#include "common/backend_loader.hpp"
#include "common/callback_slot.hpp"
#include "core/chat_py.hpp"
#include "core/core.hpp"

#ifdef _WIN32
#include <io.h>
#define INFERNA_DUP    _dup
#define INFERNA_CLOSE  _close
#define INFERNA_FDOPEN _fdopen
#define INFERNA_LSEEK  _lseeki64
#else
#include <unistd.h>
#define INFERNA_DUP    dup
#define INFERNA_CLOSE  close
#define INFERNA_FDOPEN fdopen
#define INFERNA_LSEEK  lseek
#endif

namespace nb = nanobind;
using namespace nb::literals;

// Runs fn(FILE*) on a dup of fileobj's fd, positioned at the GGUF by
// validation.seek_gguf_fd. The dup shares the fd's OS offset, so the saved
// offset is restored after fclose. Python cannot hand C a FILE*.
template <class Fn>
static auto with_gguf_file(nb::handle fileobj, nb::handle offset, const char* kind,
                           bool check_header, Fn&& fn) -> decltype(fn((FILE*) nullptr)) {
    nb::module_ validation = nb::module_::import_("inferna.utils.validation");
    nb::tuple r = nb::cast<nb::tuple>(
        validation.attr("seek_gguf_fd")(fileobj, offset, kind, check_header));
    struct Guard {
        int fd; long long saved; FILE* fp = nullptr;
        ~Guard() { if (fp) fclose(fp); INFERNA_LSEEK(fd, saved, SEEK_SET); }
    } g{nb::cast<int>(r[0]), nb::cast<long long>(r[1])};
    int dup_fd = INFERNA_DUP(g.fd);
    if (dup_fd < 0) throw std::runtime_error(std::string("dup failed for ") + kind + " fd");
    g.fp = INFERNA_FDOPEN(dup_fd, "rb");
    if (!g.fp) {
        INFERNA_CLOSE(dup_fd);
        throw std::runtime_error(std::string("fdopen failed for ") + kind + " fd");
    }
    return fn(g.fp);
}

// =============================================================================
// Macros to reduce boilerplate. Reused across the parameter wrappers.
//
//   PARAM_VAL : trivially-bindable POD field (int, float, bool, enum-as-int).
//   PARAM_PATH: const char* field backed by an owning std::optional<std::string>.
// =============================================================================

#define PARAM_VAL(WrapperT, T, FIELD, NAME)                            \
    .def_prop_rw(NAME,                                                 \
        [](WrapperT& s) { return (T) s.p.FIELD; },                     \
        [](WrapperT& s, T v) { s.p.FIELD = (decltype(s.p.FIELD)) v; })

#define PARAM_PATH(WrapperT, FIELD, OWNED, NAME)                                    \
    .def_prop_rw(NAME,                                                              \
        [](WrapperT& s) -> inferna::OptTyped<std::string> {                         \
            if (!s.p.FIELD) return nb::none();                                      \
            return nb::cast(std::string(s.p.FIELD));                                \
        },                                                                          \
        [](WrapperT& s, std::optional<std::string> v) {                             \
            if (!v || v->empty()) { s.p.FIELD = nullptr; s.OWNED.reset(); }         \
            else { s.OWNED = std::move(*v); s.p.FIELD = s.OWNED->c_str(); }         \
        })

// =============================================================================
// Progress-callback bridge (used by LlamaModelParams)
// =============================================================================

// Cross-FFI: llama.cpp invokes this from native code (with the GIL released
// during model loading), passing back the Python callable we stashed in
// progress_callback_user_data.
extern "C" bool _llama_progress_cb(float progress, void* user_data) {
    if (!user_data) return true;
    nb::gil_scoped_acquire gil;
    try {
        nb::object cb = nb::borrow(reinterpret_cast<PyObject*>(user_data));
        nb::object result = cb(progress);
        // Only False aborts: a callback that only reports returns None.
        return !result.is(nb::bool_(false));
    } catch (...) {
        // llama.cpp's progress-callback contract: return false to abort the
        // load. A handler exception (incl. KeyboardInterrupt) signals the
        // user wants out, so propagate that as an abort rather than silently
        // continuing.
        return false;
    }
}

// Empty-key-terminated llama_model_kv_override array built from a dict of key to bool, int, float or str.
struct KvOverrideDict {
    nb::object values = nb::none();  // copy of the dict, for the getter
    std::vector<llama_model_kv_override> arr;

    const llama_model_kv_override* assign(nb::handle v) {
        if (v.is_none()) {
            values = nb::none();
            arr.clear();
            return nullptr;
        }
        if (!nb::isinstance<nb::dict>(v))
            throw nb::type_error(("kv_overrides must be a dict of metadata key to value, got " +
                                  nb::cast<std::string>(nb::type_name(v.type()))).c_str());
        std::vector<llama_model_kv_override> next;
        for (auto [k, val] : nb::borrow<nb::dict>(v)) {
            std::string key_repr = nb::cast<std::string>(nb::repr(k));
            if (!nb::isinstance<nb::str>(k) || nb::len(k) == 0)
                throw nb::type_error(("kv_overrides keys must be non-empty strings, got " + key_repr).c_str());
            std::string key = nb::cast<std::string>(k);
            llama_model_kv_override o{};
            if (key.size() >= sizeof(o.key))
                throw std::invalid_argument("kv_overrides key longer than 127 bytes: " + key_repr);
            memcpy(o.key, key.data(), key.size());
            if (nb::isinstance<nb::bool_>(val)) {  // before int: bool is an int subclass
                o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
                o.val_bool = nb::cast<bool>(val);
            } else if (nb::isinstance<nb::int_>(val)) {
                o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
                o.val_i64 = PyLong_AsLongLong(val.ptr());
                if (PyErr_Occurred()) throw nb::python_error();  // OverflowError
            } else if (nb::isinstance<nb::float_>(val)) {
                o.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
                o.val_f64 = nb::cast<double>(val);
            } else if (nb::isinstance<nb::str>(val)) {
                std::string sv = nb::cast<std::string>(val);
                if (sv.size() >= sizeof(o.val_str))
                    throw std::invalid_argument("kv_overrides value for " + key_repr + " longer than 127 bytes");
                o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                memcpy(o.val_str, sv.data(), sv.size());
            } else {
                throw nb::type_error(("kv_overrides value for " + key_repr + " must be bool, int, float or str, got " +
                                      nb::cast<std::string>(nb::type_name(val.type()))).c_str());
            }
            next.push_back(o);
        }
        next.push_back(llama_model_kv_override{});  // key[0] == 0 terminates
        arr = std::move(next);
        values = nb::steal(PyDict_Copy(v.ptr()));
        return arr.data();
    }
};

// =============================================================================
// LlamaModelParams
// =============================================================================

struct LlamaModelParamsW {
    llama_model_params p;
    nb::object progress_callback_obj;     // owns the Python callable lifetime
    std::vector<float> tensor_split_owned;
    // Owning backing for the two NULL/empty-terminated override arrays.
    KvOverrideDict kv_overrides;  // p.kv_overrides points into this
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides_owned;
    std::vector<std::string> tensor_buft_patterns_owned;  // keeps pattern c_strs alive

    LlamaModelParamsW() : p(llama_model_default_params()) {}
};

// As of llama.cpp b10000+ the three independent booleans use_mmap / use_mlock /
// use_direct_io were collapsed into a single `enum llama_load_mode load_mode`.
// The helpers below project that enum back onto the boolean view so the Python
// API (and llama.cpp's own deprecated CLI flags) keeps working. The getters
// mirror llama_model_loader / llama_model_load exactly: AUTO implies mmap, and
// only the two MLOCK variants imply mlock.

static bool load_mode_has_mmap(llama_load_mode m) {
    return m == LLAMA_LOAD_MODE_MMAP || m == LLAMA_LOAD_MODE_MMAP_MLOCK || m == LLAMA_LOAD_MODE_AUTO;
}

static bool load_mode_has_mlock(llama_load_mode m) {
    return m == LLAMA_LOAD_MODE_MLOCK || m == LLAMA_LOAD_MODE_MMAP_MLOCK;
}

static llama_load_mode load_mode_from_flags(bool mmap, bool mlock) {
    if (mmap && mlock) return LLAMA_LOAD_MODE_MMAP_MLOCK;
    if (mmap)          return LLAMA_LOAD_MODE_MMAP;
    if (mlock)         return LLAMA_LOAD_MODE_MLOCK;
    return LLAMA_LOAD_MODE_NONE;
}

// =============================================================================
// LlamaContextParams
// =============================================================================

struct LlamaContextParamsW {
    llama_context_params p;
    LlamaContextParamsW() : p(llama_context_default_params()) {}
};

// =============================================================================
// LlamaModelQuantizeParams
// =============================================================================

// Name-terminated llama_model_imatrix_data array built from a dict of tensor name to floats.
struct ImatrixArray {
    bool set = false;
    std::vector<std::string> names;
    std::vector<std::vector<float>> data;
    std::vector<llama_model_imatrix_data> arr;

    // Returns the array for the params struct, or nullptr for None.
    const llama_model_imatrix_data* assign(nb::handle v, const char* what) {
        ImatrixArray next;
        if (!v.is_none()) {
            if (!nb::isinstance<nb::dict>(v))
                throw nb::type_error((std::string(what) + " must be a dict of tensor name to floats, got " +
                                      nb::cast<std::string>(nb::type_name(v.type()))).c_str());
            for (auto [k, d] : nb::borrow<nb::dict>(v)) {
                if (!nb::isinstance<nb::str>(k) || nb::len(k) == 0)
                    throw nb::type_error((std::string(what) + " keys must be non-empty tensor names, got " +
                                          nb::cast<std::string>(nb::repr(k))).c_str());
                next.names.push_back(nb::cast<std::string>(k));
                next.data.push_back(nb::cast<std::vector<float>>(d));
            }
            for (size_t i = 0; i < next.names.size(); ++i)
                next.arr.push_back({next.names[i].c_str(), next.data[i].data(), next.data[i].size()});
            next.arr.push_back({nullptr, nullptr, 0});
            next.set = true;
        }
        *this = std::move(next);  // vector moves keep element addresses, so arr stays valid
        return set ? arr.data() : nullptr;
    }
    nb::object get() const {
        if (!set) return nb::none();
        nb::dict out;
        for (size_t i = 0; i < names.size(); ++i) out[names[i].c_str()] = nb::cast(data[i]);
        return out;
    }
};

struct LlamaModelQuantizeParamsW {
    llama_model_quantize_params p;
    // p.imatrix / activations / statistics / stats_schema / kv_overrides point into these
    ImatrixArray imatrix, activations, statistics;
    std::vector<std::string> schema;
    std::vector<const char*> schema_ptrs;
    bool schema_set = false;
    KvOverrideDict kv_overrides;
    nb::object abort_callback = nb::none();  // installed by llama_model_quantize
    LlamaModelQuantizeParamsW() : p(llama_model_quantize_default_params()) {}
};

// Python abort_callback for llama_model_quantize; an exception also aborts, and is re-raised.
struct QuantizeAbort {
    nb::object fn;
    bool aborted = false;
    std::optional<nb::python_error> error;
};

extern "C" bool _quantize_abort_cb(void* data) {
    auto* a = static_cast<QuantizeAbort*>(data);
    nb::gil_scoped_acquire gil;
    if (a->aborted) return true;
    try {
        a->aborted = nb::cast<bool>(a->fn());
    } catch (nb::python_error& e) {
        a->error.emplace(std::move(e));
        a->aborted = true;
    } catch (...) {
        a->aborted = true;
    }
    return a->aborted;
}

// =============================================================================
// LlamaSamplerChainParams
// =============================================================================

struct LlamaSamplerChainParamsW {
    llama_sampler_chain_params p;
    LlamaSamplerChainParamsW() : p(llama_sampler_chain_default_params()) {}
};

// =============================================================================
// LlamaChatMessage  (role/content are const char*, must own their backing)
// =============================================================================

struct LlamaChatMessageW {
    llama_chat_message p{};
    std::string role_s;
    std::string content_s;

    LlamaChatMessageW(const std::string& role, const std::string& content)
        : role_s(role), content_s(content)
    {
        p.role = role_s.c_str();
        p.content = content_s.c_str();
    }
};

// =============================================================================
// LlamaTokenData (POD)
// =============================================================================

struct LlamaTokenDataW {
    llama_token_data p{};
};

// =============================================================================
// LlamaLogitBias (POD)
// =============================================================================

struct LlamaLogitBiasW {
    llama_logit_bias p{};
};

// =============================================================================
// LlamaModelKvOverride (flattened tagged union — accessed as tag + 4 vals)
// =============================================================================

struct LlamaModelKvOverrideW {
    llama_model_kv_override p{};
};

// =============================================================================
// LlamaModelTensorBuftOverride
// =============================================================================

struct LlamaModelTensorBuftOverrideW {
    llama_model_tensor_buft_override p{};
    std::optional<std::string> pattern_s;
    std::optional<std::string> buft_name_s;  // resolved buffer-type name (for read-back)
};

// Resolve a ggml buffer type by its name (e.g. "CPU", "Metal"), mirroring
// llama.cpp's --override-tensor parsing. Throws with the available names listed
// if the requested type is unknown.
static ggml_backend_buffer_type_t resolve_buft_by_name(const std::string& name) {
    {
        nb::ft_lock_guard g(inferna::registry_mutex());
        ggml_backend_load_all();  // ensure all backends are registered (idempotent)
    }
    std::string available;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (!buft) continue;
        const char* bn = ggml_backend_buft_name(buft);
        if (name == bn) return buft;
        if (!available.empty()) available += ", ";
        available += bn;
    }
    throw std::invalid_argument(
        "unknown buffer type '" + name + "'; available: " + available);
}

// =============================================================================
// LlamaVocab — non-owning view of a llama_vocab*
// (vocab pointer is owned by the parent LlamaModel.)
// =============================================================================

struct LlamaVocabW {
    const llama_vocab* ptr = nullptr;
    nb::object parent;  // keep parent LlamaModel alive
};

// =============================================================================
// LlamaAdapterLora — non-owning by default (model owns); set owner=true for
// explicit free().
// =============================================================================

struct LlamaAdapterLoraW {
    llama_adapter_lora* ptr = nullptr;
    bool owner = false;
    // The model's destructor frees every adapter registered to it.
    nb::object model_obj;
    ~LlamaAdapterLoraW() {
        if (owner && ptr) { llama_adapter_lora_free(ptr); ptr = nullptr; }
    }
    LlamaAdapterLoraW() = default;
    LlamaAdapterLoraW(const LlamaAdapterLoraW&) = delete;
    LlamaAdapterLoraW& operator=(const LlamaAdapterLoraW&) = delete;
};

// =============================================================================
// LlamaModel — owns llama_model*
// =============================================================================

struct LlamaModelW {
    llama_model* ptr = nullptr;
    bool owner = true;
    std::string path_model;
    bool verbose = true;

    // Cached metadata (populated on init).
    int      cached_n_embd      = -1;
    int      cached_n_embd_inp  = -1;
    int      cached_n_layer     = -1;
    int      cached_n_layer_nextn = -1;
    int      cached_n_head      = -1;
    int      cached_n_head_kv   = -1;
    int      cached_n_ctx_train = -1;
    uint64_t cached_n_params    = 0;
    uint64_t cached_size        = 0;
    bool     cache_initialized  = false;
    // LoRA loading adds to the model's adapter set; the model is otherwise read-only.
    nb::ft_mutex lora_mu;

    LlamaModelW(const std::string& path, std::optional<LlamaModelParamsW*> p_opt, bool verbose_)
        : path_model(path), verbose(verbose_)
    {
        // Surface clear typed errors before handing the path to llama.cpp.
        nb::module_ validation = nb::module_::import_("inferna.utils.validation");
        validation.attr("validate_gguf_file")(path, "kind"_a = "GGUF model");

        LlamaModelParamsW default_params;
        LlamaModelParamsW* lp = p_opt && *p_opt ? *p_opt : &default_params;

        {
            nb::gil_scoped_release nogil;  // the load takes seconds; the progress callback re-acquires
            ptr = llama_model_load_from_file(path.c_str(), lp->p);
        }
        if (!ptr) {
            throw std::invalid_argument(
                "Failed to load model from file: " + path + ". "
                "The file passed format checks but llama.cpp could not load it. "
                "Possible causes: unsupported GGUF version or quantization, "
                "insufficient memory, an aborted progress callback, or a corrupt "
                "tensor section. Run with verbose=True to see detailed errors "
                "from llama.cpp.");
        }
        initialize_cache();
    }
    LlamaModelW() = default;  // for from_fileobj

    ~LlamaModelW() {
        if (ptr && owner) { llama_model_free(ptr); ptr = nullptr; }
    }
    LlamaModelW(const LlamaModelW&) = delete;
    LlamaModelW& operator=(const LlamaModelW&) = delete;

    void initialize_cache() {
        if (!ptr || cache_initialized) return;
        cached_n_embd      = llama_model_n_embd(ptr);
        cached_n_embd_inp  = llama_model_n_embd_inp(ptr);
        cached_n_layer     = llama_model_n_layer(ptr);
        cached_n_layer_nextn = llama_model_n_layer_nextn(ptr);
        // the head counts are per-layer; upstream aborts on a model with no layers (vocab_only)
        cached_n_head      = cached_n_layer > 0 ? llama_model_n_head(ptr) : 0;
        cached_n_head_kv   = cached_n_layer > 0 ? llama_model_n_head_kv(ptr) : 0;
        cached_n_ctx_train = llama_model_n_ctx_train(ptr);
        cached_n_params    = llama_model_n_params(ptr);
        cached_size        = llama_model_size(ptr);
        cache_initialized  = true;
    }
};

// =============================================================================
// LlamaBatch — owns its token arrays; LlamaContext copies them into a
// llama_batch_ext for llama_process (llama_batch / llama_decode are deprecated).
// =============================================================================

struct LlamaBatchW {
    std::vector<llama_token> token;
    std::vector<llama_pos> pos;
    std::vector<int32_t> n_seq_id;
    std::vector<llama_seq_id> seq_id;  // n_seq_max slots per entry, row-major
    std::vector<int8_t> logits;
    int count = 0;  // entries in use
    int n_tokens_capacity = 0;
    int embd = 0;
    int n_seq_max = 1;
    bool closed = false;

    LlamaBatchW(int n_tokens_, int embd_, int n_seq_max_)
        : n_tokens_capacity(n_tokens_), embd(embd_), n_seq_max(n_seq_max_)
    {
        if (n_tokens_ < 0) throw std::invalid_argument("n_tokens must be >= 0");
        if (n_seq_max_ < 1) throw std::invalid_argument("n_seq_max must be >= 1");
        // The embedding mode had no token array and no way to fill its embedding array.
        if (embd_ != 0)
            throw std::invalid_argument("LlamaBatch holds tokens only (embd=0); use LlamaBatchExt.add_embd for embeddings");
        token.resize(n_tokens_);
        pos.resize(n_tokens_);
        n_seq_id.resize(n_tokens_);
        seq_id.resize((size_t) n_tokens_ * n_seq_max_);
        logits.resize(n_tokens_);
    }
    // Writes and decodes after close() would use freed arrays.
    void check_open() const {
        if (closed) throw std::runtime_error("LlamaBatch is closed");
    }
    void release() {
        token = {}; pos = {}; n_seq_id = {}; seq_id = {}; logits = {};
        count = 0;
        closed = true;
    }
    // Copy the entries into ext. Returns 0, or -1 full, -2 bad token, -3 bad seq_id, -4 no seq_id.
    int32_t fill_ext(llama_batch_ext* ext) const {
        llama_batch_ext_clear(ext);
        for (int i = 0; i < count; ++i) {
            if (n_seq_id[i] < 1) return -4;
            const llama_seq_id* sids = &seq_id[(size_t) i * n_seq_max];
            int32_t idx = llama_batch_ext_add_token(ext, sids[0], token[i]);
            if (idx < 0) return idx;
            // add_seq must precede the set_* calls
            for (int j = 1; j < n_seq_id[i]; ++j)
                if (!llama_batch_ext_add_seq(ext, idx, sids[j])) return -3;
            llama_batch_ext_set_pos(ext, idx, &pos[i]);
            llama_batch_ext_set_output_logits(ext, idx, logits[i] != 0);
        }
        return 0;
    }
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "LlamaBatch is in use by another call (another thread, or a callback re-entering it)";
    LlamaBatchW(const LlamaBatchW&) = delete;
    LlamaBatchW& operator=(const LlamaBatchW&) = delete;
};

// llama_process GGML_ASSERTs these limits, which aborts the process.
static void check_n_tokens(llama_context* ctx, int n, bool encoder) {
    const uint32_t n_batch = llama_n_batch(ctx);
    const uint32_t n_ubatch = llama_n_ubatch(ctx);
    // a context without memory (e.g. BERT) runs decode as encode, in one ubatch
    if (llama_get_memory(ctx) == nullptr) encoder = true;
    if (n < 0) throw std::invalid_argument("batch has a negative token count (" + std::to_string(n) + ")");
    if (!encoder && (uint32_t) n > n_batch)
        throw std::invalid_argument("batch of " + std::to_string(n) + " tokens exceeds the context's n_batch="
                                    + std::to_string(n_batch) + "; split it, or create the context with a larger n_batch");
    if ((encoder || !llama_get_causal_attn(ctx)) && (uint32_t) n > n_ubatch)
        throw std::invalid_argument("batch of " + std::to_string(n) + " tokens exceeds the context's n_ubatch="
                                    + std::to_string(n_ubatch) + "; encoding and non-causal attention process a batch in one ubatch");
}

// =============================================================================
// LlamaBatchExt — owns llama_batch_ext* (sized from its context)
// =============================================================================

struct LlamaBatchExtW {
    llama_batch_ext* ptr = nullptr;
    nb::object ctx_obj;  // limits and memory come from this context
    int32_t n_vocab = 0;
    int n_pos_per_embd = 1;  // positions per embedding entry: 4 under M-RoPE
    bool rejected = false;   // a failed add left an empty entry in the batch

    ~LlamaBatchExtW() { llama_batch_ext_free(ptr); }
    LlamaBatchExtW() = default;
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "LlamaBatchExt is in use by another call (another thread, or a callback re-entering it)";
    LlamaBatchExtW(const LlamaBatchExtW&) = delete;
    LlamaBatchExtW& operator=(const LlamaBatchExtW&) = delete;
};

// Embedding rows for llama_batch_ext; llama.cpp copies the data.
static llama_embd to_llama_embd(const nb::ndarray<const float, nb::c_contig, nb::device::cpu>& a) {
    if (a.ndim() != 1 && a.ndim() != 2)
        throw std::invalid_argument("embd must be 1-D (n_embd) or 2-D (n_rows, n_embd)");
    llama_embd e{};
    e.data   = a.data();
    e.n_rows = a.ndim() == 2 ? a.shape(0) : 1;
    e.n_embd = a.ndim() == 2 ? a.shape(1) : a.shape(0);
    return e;
}

// =============================================================================
// LlamaContext — owns llama_context*
// =============================================================================

// Polled by ggml during decode/encode; aborts the in-flight op when the
// underlying flag is set. See LlamaContext.install_cancel_callback().
extern "C" bool _cancel_flag_callback(void* user_data) {
    return user_data && static_cast<std::atomic<bool>*>(user_data)->load();
}

// Module-level logging callback bridge. The log callback fires from any
// ggml worker thread.
static inferna::CallbackSlot g_log_cb;
extern "C" void _llama_log_cb(ggml_log_level level, const char* text, void* /*user_data*/) {
    nb::gil_scoped_acquire gil;
    nb::object cb = g_log_cb.get();
    if (!cb.is_valid() || cb.is_none()) return;
    try {
        cb((int)level, text ? std::string(text) : std::string());
    } catch (...) {}
}
extern "C" void _llama_no_log_cb(ggml_log_level, const char*, void*) {}

// LlamaContext concurrency policy
// --------------------------------
// Unlike WhisperContextW and SDContextW, this struct does NOT carry a
// `busy_lock` (Python-level non-blocking thread-safety guard). The reason
// is asymmetric upstream contracts:
//
//   * llama.cpp's main hot paths (`llama_encode` / `llama_decode`) are
//     designed for one-thread-per-context use, but the wrappers here
//     release the GIL around them and rely on application-level discipline
//     for ordering. Higher-level Python code (`api.LLM`, `batching.*`)
//     already serializes per-context use.
//   * whisper.cpp / stable-diffusion.cpp expose a wider surface where
//     concurrent native calls into a single context produce undefined
//     behavior or crashes; the per-context Python lock there is a defense
//     against that, not a perf optimization.
//
// If you ever need to add a busy-lock-style guard here, mirror the
// `WhisperContextW::kBusyMsg` / `inferna::BusyGuard` pattern used in
// `_native/whisper/whisper.cpp` and `_native/sd/sd.cpp`.
// Learning rate and weight decay read by llama.cpp before each optimizer step.
struct OptState {
    float lr = 1e-5f;
    float wd = 0.0f;
};

static ggml_opt_optimizer_params opt_pars_cb(void* ud) {
    auto* o = static_cast<OptState*>(ud);
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = p.sgd.alpha = o->lr;
    p.adamw.wd = p.sgd.wd = o->wd;
    return p;
}

// Identifies a context for backend-sampler binding. Unlike an address, a
// serial is never reused by a later context.
static std::atomic<uint64_t> g_ctx_serial{0};

struct LlamaContextW {
    llama_context* ptr = nullptr;
    bool owner = true;
    nb::object model_obj;   // keep parent model alive
    bool verbose = true;
    int  n_tokens = 0;
    std::atomic<bool> cancel_flag{false};  // set from any thread to abort a decode
    uint64_t serial = 0;
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "LlamaContext is in use by another call (another thread, or a callback "
        "re-entering it); use one context per thread";
    int type_k = GGML_TYPE_F16;
    int type_v = GGML_TYPE_F16;
    // seq_id -> LlamaSampler attached for backend sampling. llama.cpp keeps
    // only the raw chain pointer, so the wrappers must outlive ptr.
    nb::dict backend_samplers;
    // 0: opt_init not called, 1: ready, 2: failed part-way (unusable)
    int opt_status = 0;
    OptState opt;
    // Reused by decode()/encode() for LlamaBatch input; freed before ptr.
    llama_batch_ext* batch_ext = nullptr;

    // Throw a normal Python exception if the context has been closed,
    // instead of letting llama.cpp dereference a null pointer.
    void ensure_valid() const {
        if (!ptr) throw std::runtime_error(
            "LlamaContext has been closed and is no longer usable");
    }

    LlamaContextW(nb::object model_o, std::optional<LlamaContextParamsW*> p_opt, bool verbose_,
                  uint64_t serial_ = 0, const std::vector<llama_sampler_seq_config>& samplers = {})
        : model_obj(std::move(model_o)), verbose(verbose_), serial(serial_ ? serial_ : ++g_ctx_serial)
    {
        LlamaModelW* model = nullptr;
        try { model = nb::cast<LlamaModelW*>(model_obj); }
        catch (...) {
            throw std::invalid_argument(
                "model must be LlamaModel, got an incompatible type");
        }
        if (!model->ptr) {
            throw std::invalid_argument(
                "model has been freed or is invalid (NULL pointer)");
        }

        LlamaContextParamsW default_params;
        LlamaContextParamsW* cp = p_opt && *p_opt ? *p_opt : &default_params;

        // Mirror the upstream Python sanity check: refuse pathological n_ctx
        // values that would crash the allocator instead of returning NULL.
        // Computed in uint64_t with overflow detection so the check is
        // portable to MSVC (which lacks __int128).
        long long n_ctx_eff = cp->p.n_ctx ? cp->p.n_ctx : model->cached_n_ctx_train;
        if (n_ctx_eff > 0) {
            auto mul_ov = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
#if defined(__GNUC__) || defined(__clang__)
                return __builtin_mul_overflow(a, b, &out);
#else
                out = a * b;
                return a != 0 && out / a != b;
#endif
            };
            uint64_t est = 4;
            uint64_t tmp = 0;
            bool overflow = false;
            overflow |= mul_ov(est, (uint64_t) model->cached_n_layer, tmp); est = tmp;
            overflow |= mul_ov(est, (uint64_t) n_ctx_eff,             tmp); est = tmp;
            overflow |= mul_ov(est, (uint64_t) model->cached_n_embd,  tmp); est = tmp;
            const uint64_t cap = 100ULL << 40;  // 100 TiB
            if (overflow || est > cap) {
                std::string size_str = overflow
                    ? std::string("more than 16 EiB")
                    : (std::to_string(est >> 30) + " GiB");
                throw std::runtime_error(
                    "Refusing to create llama_context: requested n_ctx=" +
                    std::to_string(n_ctx_eff) + " would need an estimated ~" +
                    size_str + " of KV cache "
                    "(model n_layer=" + std::to_string(model->cached_n_layer) +
                    ", n_embd=" + std::to_string(model->cached_n_embd) + "), "
                    "which exceeds the 100 TiB sanity cap. Lower n_ctx or use "
                    "a smaller model. (This check exists because llama.cpp's "
                    "allocator can segfault rather than return NULL on "
                    "extreme OOM.)");
            }
        }

        type_k = cp->p.type_k;
        type_v = cp->p.type_v;
        llama_context_params cparams = cp->p;
        cparams.samplers = samplers.empty() ? nullptr : const_cast<llama_sampler_seq_config*>(samplers.data());
        cparams.n_samplers = samplers.size();
        {
            nb::gil_scoped_release nogil;  // allocates the KV cache and compute buffers
            ptr = llama_init_from_model(model->ptr, cparams);
        }
        if (!ptr) {
            throw std::runtime_error(
                "Failed to create llama_context (model=" + model->path_model +
                ", requested n_ctx=" + std::to_string(cp->p.n_ctx) +
                ", model n_ctx_train=" + std::to_string(model->cached_n_ctx_train) +
                "). Common causes: requested context size too large for "
                "available memory (OOM), n_ctx exceeds what the model "
                "supports, or invalid context parameters. Try lowering "
                "n_ctx or n_batch.");
        }
    }

    ~LlamaContextW() { free_ctx(); }
    void free_ctx();  // defined after LlamaSamplerW
    // Throw if seq_id is outside [0, n_seq_max); llama.cpp asserts instead.
    void check_seq(int seq_id, bool allow_all = false) const {
        ensure_valid();
        if (allow_all && seq_id == -1) return;
        uint32_t n = llama_n_seq_max(ptr);
        if (seq_id < 0 || (uint32_t) seq_id >= n)
            throw std::out_of_range("seq_id " + std::to_string(seq_id) +
                                    " is outside [0, n_seq_max=" + std::to_string(n) + ")");
    }
    LlamaContextW(const LlamaContextW&) = delete;
    LlamaContextW& operator=(const LlamaContextW&) = delete;
};

// =============================================================================
// LlamaSampler — owns llama_sampler*
// =============================================================================

struct LlamaSamplerW {
    llama_sampler* ptr = nullptr;
    bool owner = true;
    std::vector<llama_token_data> cur;  // candidate buffer reused across sample()
    nb::object parent;       // owning chain, for a chain_get() view
    std::atomic<int> n_views{0};  // live chain_get() views; chain_remove() refuses while > 0
    // Serial of the context this chain was attached to for backend sampling.
    // llama.cpp initialises the chain for that context's graph and never
    // resets it, so the binding lasts for the chain's life.
    uint64_t bound_ctx = 0;
    bool attached = false;   // a context holds this chain's pointer
    // vocabs whose raw pointer a link holds (grammar, dry, infill)
    std::vector<nb::object> keepalive;

    bool is_chain() const { return ptr && llama_sampler_chain_get(ptr, -1) != nullptr; }
    inferna::Busy busy;  // a chain_get() view uses its root chain's flag
    static constexpr const char* kBusyMsg =
        "LlamaSampler is in use by another call (another thread, or a callback "
        "re-entering it); use one sampler per thread";

    explicit LlamaSamplerW(std::optional<LlamaSamplerChainParamsW*> p_opt) {
        LlamaSamplerChainParamsW default_params;
        LlamaSamplerChainParamsW* cp = p_opt && *p_opt ? *p_opt : &default_params;
        ptr = llama_sampler_chain_init(cp->p);
        if (!ptr) throw std::runtime_error("Failed to init Sampler");
    }
    LlamaSamplerW() = default;  // used by clone()
    ~LlamaSamplerW() {
        if (parent.is_valid()) nb::cast<LlamaSamplerW&>(parent).n_views--;
        if (ptr && owner) { llama_sampler_free(ptr); ptr = nullptr; }
    }
    LlamaSamplerW(const LlamaSamplerW&) = delete;
    LlamaSamplerW& operator=(const LlamaSamplerW&) = delete;
};

static inferna::Busy& sampler_busy(LlamaSamplerW& s) {
    return s.parent.is_valid() ? sampler_busy(nb::cast<LlamaSamplerW&>(s.parent)) : s.busy;
}

// Inner-init helpers (e.g. llama_sampler_init_grammar on a malformed
// grammar) can return NULL; passing that to llama_sampler_chain_add
// silently no-ops the chain entry. Wrap every add_* through this guard
// so callers get a clear error at the boundary instead of a baffling
// sampler that quietly skips the rule they configured.
static void check_modifiable_chain(const LlamaSamplerW& s) {
    if (!s.is_chain()) throw std::invalid_argument(
        "sampler is not a chain; build links on a LlamaSampler()");
    if (s.bound_ctx) throw std::runtime_error(
        "chain is bound to a context for backend sampling and cannot be "
        "modified; build a new chain instead");
}

static inline void chain_add_checked(LlamaSamplerW& s, llama_sampler* inner,
                                       const char* init_name) {
    if (!inner) throw std::invalid_argument(
        std::string("llama_sampler_init_") + init_name +
        " returned NULL (likely invalid arguments)");
    try { check_modifiable_chain(s); }
    catch (...) { llama_sampler_free(inner); throw; }
    llama_sampler_chain_add(s.ptr, inner);
}

static LlamaSamplerW& check_backend_sampler(nb::handle obj, int seq_id, uint32_t n_seq_max) {
    if (!nb::isinstance<LlamaSamplerW>(obj)) throw nb::type_error(
        ("backend sampler must be a LlamaSampler, got " +
         nb::cast<std::string>(nb::type_name(obj.type()))).c_str());
    auto& smpl = nb::cast<LlamaSamplerW&>(obj);
    if (!smpl.ptr) throw std::invalid_argument("backend sampler has been freed");
    if (!smpl.is_chain()) throw nb::type_error(
        "backend sampler must be a chain (LlamaSampler()), not a chain link");
    if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) throw std::invalid_argument(
        "seq_id " + std::to_string(seq_id) + " is outside [0, n_seq_max=" +
        std::to_string(n_seq_max) + ")");
    if (smpl.bound_ctx) throw std::invalid_argument(
        "this chain was already attached for backend sampling, which binds it "
        "to that context for life; attach sampler.clone() instead");
    return smpl;
}

// llama.cpp asserts that seq_add / seq_div positions are one-dimensional.
static void check_positions_shiftable(LlamaContextW& s) {
    auto rt = llama_model_rope_type(llama_get_model(s.ptr));
    if (rt == LLAMA_ROPE_TYPE_MROPE || rt == LLAMA_ROPE_TYPE_IMROPE || rt == LLAMA_ROPE_TYPE_VISION)
        throw std::invalid_argument(
            "position shifting is not supported for multi-dimensional (M-RoPE) positions");
}

struct OptParamFilter {
    nb::object fn;
    ggml_opt_optimizer_type type;
    std::string error;                    // first reason this model cannot train
    const ggml_tensor* first = nullptr;   // first trained weight, for the AdamW device check
    ggml_backend_dev_t first_dev = nullptr;
};

static bool is_cpu_device(ggml_backend_dev_t dev) {
    auto type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static bool gpu_registered() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) return true;
    }
    return false;
}

// ggml_opt allocates AdamW's m/v on the scheduler's first backend: the model's
// first GPU when it has one. A step on another device writes to copies of m/v,
// so momentum is silently dropped. Needs one device for all trained weights,
// and not the CPU while a GPU is present. dev is the device that runs t's step.
static std::string adamw_placement_error(OptParamFilter& f, const ggml_tensor* t, ggml_backend_dev_t dev) {
    if (!f.first) {
        f.first = t;
        f.first_dev = dev;
        if (is_cpu_device(dev) && gpu_registered())
            return std::string("'") + t->name + "' (" + ggml_backend_buffer_name(t->buffer) +
                ") is stepped on the CPU while a GPU is present";
        return {};
    }
    if (dev != f.first_dev)
        return std::string("'") + t->name + "' (" + ggml_backend_buffer_name(t->buffer) + ") and '" +
            f.first->name + "' (" + ggml_backend_buffer_name(f.first->buffer) + ") are on different devices";
    return {};
}

#define HIDE_GPU "hide the GPU (e.g. GGML_METAL_DEVICES=0) before importing inferna"

// Mirrors ggml_backend_sched_backend_from_buffer: the optimizer step updates the
// weight in place, so some device must support both its buffer and the op.
// Returns the first such device in registry order (GPUs first, as the scheduler
// ranks them), or nullptr, where the scheduler aborts in opt_epoch (e.g. Metal
// without simdgroup reduction). Not the buffer type's device: CUDA_Host names
// CUDA0, yet a discrete GPU cannot step it in place.
static ggml_backend_dev_t opt_step_device(const ggml_tensor* t, ggml_opt_optimizer_type type) {
    ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(ip), ggml_free);
    auto* a = const_cast<ggml_tensor*>(t);
    ggml_tensor* node = ggml_view_tensor(ctx.get(), a);
    node->src[0] = a;
    node->src[1] = ggml_dup_tensor(ctx.get(), a);
    if (type == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
        node->op = GGML_OP_OPT_STEP_ADAMW;
        node->src[2] = ggml_dup_tensor(ctx.get(), a);
        node->src[3] = ggml_dup_tensor(ctx.get(), a);
        node->src[4] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 7);
    } else {
        node->op = GGML_OP_OPT_STEP_SGD;
        node->src[2] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_supports_buft(dev, buft) && ggml_backend_dev_supports_op(dev, node))
            return dev;
    }
    return nullptr;
}

// Python param_filter for llama_opt_init; llama.cpp offers it only F32 tensors.
static bool param_filter_cb(const ggml_tensor* t, void* ud) {
    auto& f = *static_cast<OptParamFilter*>(ud);
    if (PyErr_Occurred() || !f.error.empty()) return false;
    bool keep;
    if (f.fn.is_none()) keep = llama_opt_param_filter_all(t, nullptr);
    else {
        try { keep = nb::cast<bool>(f.fn(std::string(t->name))); }
        catch (nb::python_error& e) { e.restore(); return false; }
    }
    // llama_set_param skips these after asking the filter; they are never trained
    if (!keep || !t->buffer || !strcmp(t->name, "token_embd.weight") || !strcmp(t->name, "rope_freqs.weight"))
        return keep;
    const bool adamw = f.type == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    ggml_backend_dev_t dev = opt_step_device(t, f.type);
    if (!dev) {
        f.error = std::string("cannot train '") + t->name + "': no device can run " +
            (adamw ? "OPT_STEP_ADAMW" : "OPT_STEP_SGD") + " on its " + ggml_backend_buffer_name(t->buffer) +
            " buffer; " + (adamw ? "use optimizer='sgd' with n_gpu_layers=0, or " HIDE_GPU
                                 : "load the model with n_gpu_layers=0 to train on CPU");
        return false;
    }
    if (adamw) {
        std::string why = adamw_placement_error(f, t, dev);
        if (!why.empty()) {
            f.error = "AdamW needs every trained weight on the model's first device, but " + why +
                "; offload all layers, use optimizer='sgd', or " HIDE_GPU;
            return false;
        }
    }
    return keep;
}

void LlamaContextW::free_ctx() {
    llama_batch_ext_free(batch_ext);
    batch_ext = nullptr;
    if (ptr && owner) {
        llama_free(ptr);
        ptr = nullptr;
        // the dict may already be cleared if the GC broke a cycle through self
        for (auto item : backend_samplers)
            nb::cast<LlamaSamplerW&>(item.second).attached = false;
        backend_samplers.clear();
    }
}

// Copy batch into the context's reused llama_batch_ext and run llama_process.
static int process_batch(LlamaContextW& s, const LlamaBatchW& batch, llama_process_type type) {
    if (!s.batch_ext) {
        s.batch_ext = llama_batch_ext_init(s.ptr);
        if (!s.batch_ext) throw std::bad_alloc();
    }
    switch (batch.fill_ext(s.batch_ext)) {
        case 0: break;
        case -1: throw std::invalid_argument("batch of " + std::to_string(batch.count) + " tokens exceeds the context's n_batch");
        case -2: throw std::invalid_argument("batch holds an invalid token id");
        case -3: throw std::invalid_argument("batch holds a seq_id outside [0, " + std::to_string(llama_n_seq_max(s.ptr)) + ")");
        default: throw std::invalid_argument("batch holds a token with no seq_id");
    }
    llama_context* ctx = s.ptr;
    llama_batch_ext* ext = s.batch_ext;
    nb::gil_scoped_release rel;
    return llama_process(ctx, type, ext);
}

// Tensor initialiser for llama_model_init_from_user. The callback runs with
// the GIL held; after a Python error the rest are skipped and the load fails.
static void init_tensor_cb(ggml_tensor* t, void* ud) {
    auto& fn = *static_cast<nb::object*>(ud);
    if (PyErr_Occurred()) return;
    try {
        nb::list shape;
        for (int i = 0; i < ggml_n_dims(t); ++i) shape.append(t->ne[i]);
        nb::object data = fn(std::string(t->name), nb::tuple(shape));
        Py_buffer view;
        if (PyObject_GetBuffer(data.ptr(), &view, PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
        struct Release { Py_buffer* v; ~Release() { PyBuffer_Release(v); } } rel{&view};
        const int64_t n = ggml_nelements(t);
        if (view.len != n * (Py_ssize_t) sizeof(float)) throw std::invalid_argument(
            std::string("init_tensor returned ") + std::to_string(view.len) + " bytes for " + t->name +
            "; expected " + std::to_string(n) + " float32 values");
        const float* src = static_cast<const float*>(view.buf);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, src, 0, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(n);
            ggml_fp32_to_fp16_row(src, half.data(), n);
            ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
        } else {
            throw std::invalid_argument(std::string("tensor ") + t->name + " has type " +
                                        ggml_type_name(t->type) + "; only F32 and F16 can be initialised");
        }
    } catch (nb::python_error& e) {
        e.restore();
    } catch (std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    }
}

using inferna::core::SAMPLE_OK;
using inferna::core::SAMPLE_NO_LOGITS;
using inferna::core::SAMPLE_NONE_SELECTED;
static int sampler_sample_checked(llama_sampler* smpl, llama_context* ctx, int32_t idx,
                                  std::vector<llama_token_data>& cur, llama_token& out) {
    return inferna::core::sample_checked(smpl, ctx, idx, cur, out);
}

// -----------------------------------------------------------------------------
// Python-defined sampler (llama_sampler_init). Callbacks may run with the GIL
// released by sample(), so each acquires it. A Python exception is left set
// and the remaining callbacks become no-ops; the binding that called into
// llama.cpp raises it on return.
// -----------------------------------------------------------------------------

struct PySamplerCtx {
    nb::object obj;
    std::string name;
};

static llama_sampler* make_py_sampler(nb::object obj);
static llama_sampler* new_py_sampler(PySamplerCtx* c);

static const char* pys_name(const llama_sampler* smpl) {
    return static_cast<PySamplerCtx*>(smpl->ctx)->name.c_str();
}

static void pys_call(llama_sampler* smpl, const char* method, nb::handle arg = nb::handle()) {
    nb::gil_scoped_acquire gil;
    if (PyErr_Occurred()) return;
    nb::object& obj = static_cast<PySamplerCtx*>(smpl->ctx)->obj;
    try {
        if (!nb::hasattr(obj, method)) return;
        if (arg.is_valid()) obj.attr(method)(arg); else obj.attr(method)();
    } catch (nb::python_error& e) { e.restore(); }
}

static void pys_accept(llama_sampler* smpl, llama_token token) {
    nb::gil_scoped_acquire gil;
    pys_call(smpl, "accept", nb::int_(token));
}

static void pys_reset(llama_sampler* smpl) { pys_call(smpl, "reset"); }

// Copies a strided llama_token_data field into a stdlib array and back.
template <class T>
static nb::object field_to_array(const char* code, const llama_token_data_array* cur, size_t offset) {
    std::vector<T> tmp(cur->size);
    for (size_t i = 0; i < cur->size; ++i)
        std::memcpy(&tmp[i], reinterpret_cast<const char*>(&cur->data[i]) + offset, sizeof(T));
    nb::object arr = nb::module_::import_("array").attr("array")(code);
    arr.attr("frombytes")(nb::bytes(reinterpret_cast<const char*>(tmp.data()), tmp.size() * sizeof(T)));
    return arr;
}

static void array_to_field(nb::handle arr, llama_token_data_array* cur, size_t offset) {
    Py_buffer view;
    if (PyObject_GetBuffer(arr.ptr(), &view, PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
    struct Release { Py_buffer* v; ~Release() { PyBuffer_Release(v); } } rel{&view};
    if ((size_t) view.len != cur->size * sizeof(float))
        throw std::invalid_argument("apply() must not resize the logits or probs arrays");
    for (size_t i = 0; i < cur->size; ++i)
        std::memcpy(reinterpret_cast<char*>(&cur->data[i]) + offset,
                    static_cast<const char*>(view.buf) + i * sizeof(float), sizeof(float));
}

static void pys_apply(llama_sampler* smpl, llama_token_data_array* cur) {
    nb::gil_scoped_acquire gil;
    if (PyErr_Occurred()) return;
    nb::object& obj = static_cast<PySamplerCtx*>(smpl->ctx)->obj;
    try {
        nb::object ids = field_to_array<int32_t>("i", cur, offsetof(llama_token_data, id));
        nb::object logits = field_to_array<float>("f", cur, offsetof(llama_token_data, logit));
        nb::object probs = field_to_array<float>("f", cur, offsetof(llama_token_data, p));
        nb::object sel = obj.attr("apply")(ids, logits, probs);
        array_to_field(logits, cur, offsetof(llama_token_data, logit));
        array_to_field(probs, cur, offsetof(llama_token_data, p));
        cur->sorted = false;
        if (!sel.is_none()) {
            int64_t i = nb::cast<int64_t>(sel);
            if (i < 0 || i >= (int64_t) cur->size) throw std::out_of_range(
                "apply() returned index " + std::to_string(i) + " outside the " +
                std::to_string(cur->size) + " candidates");
            cur->selected = i;
        }
    } catch (nb::python_error& e) {
        e.restore();
    } catch (std::exception& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    }
}

static llama_sampler* pys_clone(const llama_sampler* smpl) {
    nb::gil_scoped_acquire gil;
    nb::object& obj = static_cast<PySamplerCtx*>(smpl->ctx)->obj;
    try {
        nb::object copy = nb::hasattr(obj, "clone") ? obj.attr("clone")()
                                                   : nb::module_::import_("copy").attr("deepcopy")(obj);
        return make_py_sampler(copy);
    } catch (nb::python_error& e) {
        // never return NULL: a chain clone would add it as a link. Share the
        // object instead; the clone() binding raises and frees the result.
        e.restore();
        return new_py_sampler(new PySamplerCtx{obj, pys_name(smpl)});
    }
}

static void pys_free(llama_sampler* smpl) {
    nb::gil_scoped_acquire gil;
    delete static_cast<PySamplerCtx*>(smpl->ctx);
}

static llama_sampler_i g_py_sampler_iface = [] {
    llama_sampler_i i{};
    i.name = pys_name;
    i.accept = pys_accept;
    i.apply = pys_apply;
    i.reset = pys_reset;
    i.clone = pys_clone;
    i.free = pys_free;
    return i;
}();

static llama_sampler* make_py_sampler(nb::object obj) {
    if (!nb::hasattr(obj, "apply")) throw nb::type_error("custom sampler must define apply(ids, logits, probs)");
    nb::object name = nb::getattr(obj, "name", nb::none());
    std::string n = nb::cast<std::string>(nb::str(name.is_none() ? obj.type().attr("__name__") : name));
    return new_py_sampler(new PySamplerCtx{std::move(obj), std::move(n)});
}

static llama_sampler* new_py_sampler(PySamplerCtx* c) { return llama_sampler_init(&g_py_sampler_iface, c); }

// llama_sampler_copy asserts that both samplers have the same type, and for
// chains the same links.
static bool same_sampler_shape(llama_sampler* a, llama_sampler* b) {
    if (a->iface != b->iface) return false;
    if (!llama_sampler_chain_get(a, -1)) return true;
    int n = llama_sampler_chain_n(a);
    if (n != llama_sampler_chain_n(b)) return false;
    for (int i = 0; i < n; ++i)
        if (!same_sampler_shape(llama_sampler_chain_get(a, i), llama_sampler_chain_get(b, i))) return false;
    return true;
}

// =============================================================================
// GGUFContext
// =============================================================================

struct GGUFContextW {
    gguf_context* ptr = nullptr;
    bool owner = false;
    GGUFContextW() = default;
    ~GGUFContextW() {
        if (ptr && owner) { gguf_free(ptr); ptr = nullptr; }
    }
    GGUFContextW(const GGUFContextW&) = delete;
    GGUFContextW& operator=(const GGUFContextW&) = delete;
};

// gguf asserts (GGML_ASSERT) on out-of-range key and tensor ids, which aborts the process.
static gguf_context* gguf_open(GGUFContextW& s) {
    if (!s.ptr) throw std::runtime_error("GGUFContext is closed");
    return s.ptr;
}
static void gguf_check_key(GGUFContextW& s, int64_t key_id) {
    int64_t n = gguf_get_n_kv(gguf_open(s));
    if (key_id < 0 || key_id >= n)
        throw nb::index_error(("key id " + std::to_string(key_id) + " out of range (n_kv=" + std::to_string(n) + ")").c_str());
}
static void gguf_check_tensor(GGUFContextW& s, int64_t tensor_id) {
    int64_t n = gguf_get_n_tensors(gguf_open(s));
    if (tensor_id < 0 || tensor_id >= n)
        throw nb::index_error(("tensor id " + std::to_string(tensor_id) + " out of range (n_tensors=" + std::to_string(n) + ")").c_str());
}

// =============================================================================
// Ggml* wrappers
// =============================================================================

struct GgmlBackendDeviceW {
    ggml_backend_dev_t ptr = nullptr;
    // Devices are owned by the registry; never freed by us.
};

struct GgmlBackendW {
    ggml_backend_t ptr = nullptr;
    bool owner = false;
    ~GgmlBackendW() {
        if (ptr && owner) { ggml_backend_free(ptr); ptr = nullptr; }
    }
    GgmlBackendW() = default;
    GgmlBackendW(const GgmlBackendW&) = delete;
    GgmlBackendW& operator=(const GgmlBackendW&) = delete;
};

struct GgmlTensorW {
    ggml_tensor* ptr = nullptr;
    // Non-owning view; tensor lifetime is owned by its parent ggml_context.
};

struct GgmlThreadPoolParamsW {
    ggml_threadpool_params p{};
    explicit GgmlThreadPoolParamsW(int n_threads)
        : p(ggml_threadpool_params_default(n_threads)) {}
    GgmlThreadPoolParamsW() = default;
};

struct GgmlThreadPoolW {
    ggml_threadpool* ptr = nullptr;
    bool owner = false;
    GgmlThreadPoolW() = default;
    explicit GgmlThreadPoolW(GgmlThreadPoolParamsW& params) {
        ptr = ggml_threadpool_new(&params.p);
        if (!ptr) throw std::bad_alloc();
        owner = true;
    }
    ~GgmlThreadPoolW() {
        if (ptr && owner) { ggml_threadpool_free(ptr); ptr = nullptr; }
    }
    GgmlThreadPoolW(const GgmlThreadPoolW&) = delete;
    GgmlThreadPoolW& operator=(const GgmlThreadPoolW&) = delete;
};

// =============================================================================
// Cross-TU pointer unwrap (declared in llama.hpp)
// =============================================================================

namespace inferna {
    llama_model* unwrap_model(nb::handle h) {
        LlamaModelW* m = nb::cast<LlamaModelW*>(h);
        if (!m || !m->ptr)
            throw std::invalid_argument("LlamaModel is null or freed");
        return m->ptr;
    }
    llama_context* unwrap_ctx(nb::handle h) {
        LlamaContextW* c = nb::cast<LlamaContextW*>(h);
        if (!c || !c->ptr)
            throw std::invalid_argument("LlamaContext is null or freed");
        return c->ptr;
    }
    CtxUse::CtxUse(nb::handle h)
        : scope_(nb::cast<LlamaContextW&>(h).busy, LlamaContextW::kBusyMsg), ptr(unwrap_ctx(h)) {}
}

// =============================================================================
// Token piece
// =============================================================================

// llama_token_to_piece returns the negative required size when the buffer is
// too small. 128 bytes covers every piece in practice; a vocab with a longer
// added token would otherwise fail, so retry once at the size it asks for.
// llama.cpp reads its token tables with .at(); std::out_of_range then crosses
// the C ABI. Some accessors (is_control) index without a check and read past the table.
static void check_token(const llama_vocab* vocab, int token) {
    const int n = llama_vocab_n_tokens(vocab);
    if (token < 0 || token >= n)
        throw nb::index_error(("token id " + std::to_string(token) + " is outside the vocabulary (0.."
                               + std::to_string(n - 1) + ")").c_str());
}

static std::string token_piece_bytes(const llama_vocab* vocab, int token,
                                     int lstrip, bool special) {
    char stackbuf[128];
    int len = llama_token_to_piece(vocab, token, stackbuf, sizeof(stackbuf), lstrip, special);
    if (len >= 0) return std::string(stackbuf, (size_t) len);

    std::string heapbuf((size_t) -len, '\0');
    len = llama_token_to_piece(vocab, token, heapbuf.data(), (int) heapbuf.size(), lstrip, special);
    if (len < 0) throw std::invalid_argument(
        "Failed to convert token " + std::to_string(token) + " to piece after retry");
    heapbuf.resize((size_t) len);
    return heapbuf;
}

// =============================================================================
// Sub-module registrars (defined in companion TUs)
// =============================================================================

void register_tts(nb::module_& m);
void register_mtmd(nb::module_& m);
void register_enums(nb::module_& m);

// =============================================================================
// init_llama: fills the inferna._native.llama submodule
// =============================================================================

void inferna::init_llama(nb::module_& m) {
    m.doc() = "nanobind native bindings for llama.cpp (inferna).";

    // -------------------------------------------------------------------------
    // LlamaModelParams
    // -------------------------------------------------------------------------
    nb::class_<LlamaModelParamsW>(m, "LlamaModelParams",
        "Parameters that control llama_model loading: GPU offloading, mmap/mlock, "
        "tensor splits across devices, optional progress callback.")
        .def(nb::init<>())
        PARAM_VAL(LlamaModelParamsW, int,  n_gpu_layers, "n_gpu_layers")
        PARAM_VAL(LlamaModelParamsW, int,  split_mode,   "split_mode")
        PARAM_VAL(LlamaModelParamsW, int,  main_gpu,     "main_gpu")
        PARAM_VAL(LlamaModelParamsW, bool, vocab_only,    "vocab_only")
        PARAM_VAL(LlamaModelParamsW, bool, load_mtp,      "load_mtp")
        .def_prop_rw("load_mode",
            [](LlamaModelParamsW& s) { return (int) s.p.load_mode; },
            [](LlamaModelParamsW& s, int v) {
                // llama.cpp aborts on a value outside the enum
                if (v < LLAMA_LOAD_MODE_AUTO || v > LLAMA_LOAD_MODE_DIRECT_IO)
                    throw std::invalid_argument("unknown load mode " + std::to_string(v));
                s.p.load_mode = (llama_load_mode) v;
            })
        PARAM_VAL(LlamaModelParamsW, int,  lazy_mode,    "lazy_mode")
        // use_mmap / use_mlock / use_direct_io are a compatibility view over
        // load_mode; setting one preserves the other two where the enum can
        // express the combination (mmap+mlock is the only pairing it encodes).
        .def_prop_rw("use_mmap",
            [](LlamaModelParamsW& s) { return load_mode_has_mmap(s.p.load_mode); },
            [](LlamaModelParamsW& s, bool v) {
                s.p.load_mode = load_mode_from_flags(v, load_mode_has_mlock(s.p.load_mode));
            })
        .def_prop_rw("use_mlock",
            [](LlamaModelParamsW& s) { return load_mode_has_mlock(s.p.load_mode); },
            [](LlamaModelParamsW& s, bool v) {
                s.p.load_mode = load_mode_from_flags(load_mode_has_mmap(s.p.load_mode), v);
            })
        .def_prop_rw("use_direct_io",
            [](LlamaModelParamsW& s) { return s.p.load_mode == LLAMA_LOAD_MODE_DIRECT_IO; },
            [](LlamaModelParamsW& s, bool v) {
                // Direct I/O is mutually exclusive with mmap/mlock in the enum,
                // so clearing it can only fall back to "no special mode".
                if (v) {
                    s.p.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
                } else if (s.p.load_mode == LLAMA_LOAD_MODE_DIRECT_IO) {
                    s.p.load_mode = LLAMA_LOAD_MODE_NONE;
                }
            })
        PARAM_VAL(LlamaModelParamsW, bool, check_tensors, "check_tensors")
        PARAM_VAL(LlamaModelParamsW, bool, use_extra_bufts, "use_extra_bufts")
        PARAM_VAL(LlamaModelParamsW, bool, no_host,       "no_host")
        PARAM_VAL(LlamaModelParamsW, bool, no_alloc,      "no_alloc")
        // tensor_split: list[float]; we own a vector backing the C pointer.
        .def_prop_rw("tensor_split",
            [](LlamaModelParamsW& s) -> std::vector<float> {
                std::vector<float> out;
                if (!s.p.tensor_split) return out;
                size_t n = llama_max_devices();
                out.assign(s.p.tensor_split, s.p.tensor_split + n);
                return out;
            },
            [](LlamaModelParamsW& s, std::optional<std::vector<float>> values) {
                size_t max_devices = llama_max_devices();
                if (!values || values->empty()) {
                    s.tensor_split_owned.clear();
                    s.p.tensor_split = nullptr;
                    return;
                }
                if (values->size() > max_devices) {
                    throw std::invalid_argument(
                        "tensor_split has " + std::to_string(values->size()) +
                        " elements but max devices is " + std::to_string(max_devices));
                }
                s.tensor_split_owned.assign(max_devices, 0.0f);
                for (size_t i = 0; i < values->size(); ++i)
                    s.tensor_split_owned[i] = (*values)[i];
                s.p.tensor_split = s.tensor_split_owned.data();
            })
        .def_prop_rw("progress_callback",
            [](LlamaModelParamsW& s) -> inferna::OptTyped<nb::callable> {
                if (!s.progress_callback_obj || s.progress_callback_obj.is_none())
                    return nb::none();
                return s.progress_callback_obj;
            },
            [](LlamaModelParamsW& s, nb::object cb) {
                if (cb.is_none()) {
                    s.progress_callback_obj = nb::object();
                    s.p.progress_callback = nullptr;
                    s.p.progress_callback_user_data = nullptr;
                } else {
                    s.progress_callback_obj = cb;
                    s.p.progress_callback = _llama_progress_cb;
                    // We pass the Python-object pointer directly — nb::object
                    // above keeps the refcount alive for the params lifetime.
                    s.p.progress_callback_user_data = cb.ptr();
                }
            }, nb::arg("cb").none())
        .def_prop_rw("kv_overrides",
            [](LlamaModelParamsW& s) -> nb::object {
                if (s.kv_overrides.values.is_none()) return nb::none();
                return nb::steal(PyDict_Copy(s.kv_overrides.values.ptr()));
            },
            [](LlamaModelParamsW& s, nb::object v) {
                // deprecated list[LlamaModelKvOverride] form; an empty list cleared the overrides
                if (nb::isinstance<nb::list>(v) || nb::isinstance<nb::tuple>(v)) {
                    if (PyErr_WarnEx(PyExc_DeprecationWarning,
                            "kv_overrides as a list of LlamaModelKvOverride is deprecated; "
                            "pass a dict of key to bool, int, float or str", 1) < 0)
                        throw nb::python_error();
                    nb::dict d;
                    for (nb::handle item : v) {
                        const llama_model_kv_override& o = nb::cast<LlamaModelKvOverrideW&>(item).p;
                        if (o.key[0] == 0) throw std::invalid_argument("kv_override key must not be empty");
                        nb::str key(o.key);
                        switch (o.tag) {
                            case LLAMA_KV_OVERRIDE_TYPE_BOOL:  d[key] = nb::bool_(o.val_bool); break;
                            case LLAMA_KV_OVERRIDE_TYPE_INT:   d[key] = nb::int_(o.val_i64); break;
                            case LLAMA_KV_OVERRIDE_TYPE_FLOAT: d[key] = nb::float_(o.val_f64); break;
                            case LLAMA_KV_OVERRIDE_TYPE_STR:   d[key] = nb::str(o.val_str); break;
                            default: throw std::invalid_argument("unknown kv_override tag " + std::to_string((int) o.tag));
                        }
                    }
                    v = nb::len(d) ? nb::object(d) : nb::none();
                }
                s.p.kv_overrides = s.kv_overrides.assign(v);
            }, nb::arg("value").none(),
            "Model metadata overrides applied at load: dict of key to bool, int, float or str, or None. "
            "Keys and string values are limited to 127 bytes. A list of LlamaModelKvOverride is "
            "accepted but deprecated.")
        // tensor_buft_overrides: list[LlamaModelTensorBuftOverride], terminated
        // by a {nullptr, nullptr} entry. Patterns are copied into owned storage.
        .def_prop_rw("tensor_buft_overrides",
            [](LlamaModelParamsW& s) {
                nb::list out;
                for (auto& o : s.tensor_buft_overrides_owned) {
                    if (o.pattern == nullptr) break;  // skip the terminator
                    auto* w = new LlamaModelTensorBuftOverrideW();
                    w->pattern_s = std::string(o.pattern);
                    w->p.pattern = w->pattern_s->c_str();
                    w->p.buft = o.buft;
                    if (o.buft) w->buft_name_s = std::string(ggml_backend_buft_name(o.buft));
                    out.append(nb::cast(w, nb::rv_policy::take_ownership));
                }
                return out;
            },
            [](LlamaModelParamsW& s, nb::iterable v) {
                std::vector<std::string> pats;
                std::vector<ggml_backend_buffer_type_t> bufts;
                for (nb::handle item : v) {
                    auto& w = nb::cast<LlamaModelTensorBuftOverrideW&>(item);
                    if (!w.p.pattern || !w.p.buft)
                        throw std::invalid_argument(
                            "tensor_buft_override requires both pattern and buft");
                    pats.emplace_back(w.p.pattern);
                    bufts.push_back(w.p.buft);
                }
                s.tensor_buft_patterns_owned = std::move(pats);
                s.tensor_buft_overrides_owned.clear();
                if (s.tensor_buft_patterns_owned.empty()) {
                    s.p.tensor_buft_overrides = nullptr;
                    return;
                }
                for (size_t i = 0; i < s.tensor_buft_patterns_owned.size(); ++i)
                    s.tensor_buft_overrides_owned.push_back(
                        { s.tensor_buft_patterns_owned[i].c_str(), bufts[i] });
                s.tensor_buft_overrides_owned.push_back({ nullptr, nullptr });
                s.p.tensor_buft_overrides = s.tensor_buft_overrides_owned.data();
            });

    // -------------------------------------------------------------------------
    // LlamaContextParams
    // -------------------------------------------------------------------------
    nb::class_<LlamaContextParamsW>(m, "LlamaContextParams",
        "Parameters for creating a llama_context: context length, batch sizes, "
        "thread counts, RoPE/YARN scaling, attention/pooling/flash-attn modes, "
        "KV cache dtypes.")
        .def(nb::init<>())
        // n_ctx setter rejects negative values up-front (they would silently
        // become a huge unsigned via the C cast otherwise).
        .def_prop_rw("n_ctx",
            [](LlamaContextParamsW& s){ return s.p.n_ctx; },
            [](LlamaContextParamsW& s, int64_t v){
                if (v < 0)
                    throw std::invalid_argument(
                        "n_ctx must be >= 0 (use 0 to inherit the model's training "
                        "context length), got " + std::to_string(v));
                if (v > (int64_t) UINT32_MAX) {
                    PyErr_SetString(PyExc_OverflowError,
                        "n_ctx exceeds uint32_t maximum");
                    throw nb::python_error();
                }
                s.p.n_ctx = (uint32_t) v;
            })
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_batch,         "n_batch")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_ubatch,        "n_ubatch")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_seq_max,       "n_seq_max")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_rs_seq,        "n_rs_seq")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_outputs_max,   "n_outputs_max")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_outputs_max_per_seq, "n_outputs_max_per_seq")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_threads,       "n_threads")
        PARAM_VAL(LlamaContextParamsW, uint32_t, n_threads_batch, "n_threads_batch")
        PARAM_VAL(LlamaContextParamsW, int,  ctx_type,          "ctx_type")
        PARAM_VAL(LlamaContextParamsW, int,  rope_scaling_type, "rope_scaling_type")
        PARAM_VAL(LlamaContextParamsW, int,  pooling_type,      "pooling_type")
        PARAM_VAL(LlamaContextParamsW, int,  attention_type,    "attention_type")
        PARAM_VAL(LlamaContextParamsW, int,  flash_attn_type,   "flash_attn_type")
        PARAM_VAL(LlamaContextParamsW, float, rope_freq_base,   "rope_freq_base")
        PARAM_VAL(LlamaContextParamsW, float, rope_freq_scale,  "rope_freq_scale")
        PARAM_VAL(LlamaContextParamsW, float, yarn_ext_factor,  "yarn_ext_factor")
        PARAM_VAL(LlamaContextParamsW, float, yarn_attn_factor, "yarn_attn_factor")
        PARAM_VAL(LlamaContextParamsW, float, yarn_beta_fast,   "yarn_beta_fast")
        PARAM_VAL(LlamaContextParamsW, float, yarn_beta_slow,   "yarn_beta_slow")
        PARAM_VAL(LlamaContextParamsW, uint32_t, yarn_orig_ctx, "yarn_orig_ctx")
        PARAM_VAL(LlamaContextParamsW, int,  type_k,            "type_k")
        PARAM_VAL(LlamaContextParamsW, int,  type_v,            "type_v")
        PARAM_VAL(LlamaContextParamsW, size_t, moe_cache_size,  "moe_cache_size")
        PARAM_VAL(LlamaContextParamsW, float, moe_cache_cpu_share, "moe_cache_cpu_share")
        PARAM_VAL(LlamaContextParamsW, bool, embeddings,        "embeddings")
        PARAM_VAL(LlamaContextParamsW, bool, offload_kqv,       "offload_kqv")
        PARAM_VAL(LlamaContextParamsW, bool, no_perf,           "no_perf")
        PARAM_VAL(LlamaContextParamsW, bool, op_offload,        "op_offload")
        PARAM_VAL(LlamaContextParamsW, bool, swa_full,          "swa_full")
        PARAM_VAL(LlamaContextParamsW, bool, kv_unified,        "kv_unified");

    // -------------------------------------------------------------------------
    // LlamaModelQuantizeParams
    // -------------------------------------------------------------------------
    nb::class_<LlamaModelQuantizeParamsW>(m, "LlamaModelQuantizeParams",
        "Parameters controlling model quantization (target ftype, output tensor "
        "type, requantize/copy/pure flags, dry-run).")
        .def(nb::init<>())
        PARAM_VAL(LlamaModelQuantizeParamsW, int,  nthread, "nthread")
        PARAM_VAL(LlamaModelQuantizeParamsW, int,  ftype,   "ftype")
        PARAM_VAL(LlamaModelQuantizeParamsW, int,  output_tensor_type,    "output_tensor_type")
        PARAM_VAL(LlamaModelQuantizeParamsW, int,  token_embedding_type,  "token_embedding_type")
        PARAM_VAL(LlamaModelQuantizeParamsW, bool, allow_requantize,        "allow_requantize")
        PARAM_VAL(LlamaModelQuantizeParamsW, bool, quantize_output_tensor,  "quantize_output_tensor")
        PARAM_VAL(LlamaModelQuantizeParamsW, bool, only_copy, "only_copy")
        PARAM_VAL(LlamaModelQuantizeParamsW, bool, pure,      "pure")
        PARAM_VAL(LlamaModelQuantizeParamsW, bool, keep_split, "keep_split")
        PARAM_VAL(LlamaModelQuantizeParamsW, bool, dry_run,    "dry_run")
        PARAM_VAL(LlamaModelQuantizeParamsW, size_t, max_buf_size, "max_buf_size")
        PARAM_VAL(LlamaModelQuantizeParamsW, float, target_bpw, "target_bpw")
        PARAM_VAL(LlamaModelQuantizeParamsW, int64_t, target_size, "target_size")
        .def_prop_rw("imatrix",
            [](LlamaModelQuantizeParamsW& s) { return s.imatrix.get(); },
            [](LlamaModelQuantizeParamsW& s, nb::object v) { s.p.imatrix = s.imatrix.assign(v, "imatrix"); },
            nb::arg("value").none(),
            "Importance matrix: dict of tensor name to its per-column values, or None. Required by "
            "target_bpw and target_size. The values are copied; upstream rejects non-finite ones. "
            "load_imatrix() fills it from llama-imatrix output.")
        .def_prop_rw("activations",
            [](LlamaModelQuantizeParamsW& s) { return s.activations.get(); },
            [](LlamaModelQuantizeParamsW& s, nb::object v) { s.p.activations = s.activations.assign(v, "activations"); },
            nb::arg("value").none(),
            "Mean activations per tensor (dict of name to floats), or None; used by the target-bpw search.")
        .def_prop_rw("statistics",
            [](LlamaModelQuantizeParamsW& s) { return s.statistics.get(); },
            [](LlamaModelQuantizeParamsW& s, nb::object v) { s.p.statistics = s.statistics.assign(v, "statistics"); },
            nb::arg("value").none(),
            "Per-tensor statistics (dict of name to floats, laid out by stats_schema), or None.")
        .def_prop_rw("stats_schema",
            [](LlamaModelQuantizeParamsW& s) -> nb::object {
                if (!s.schema_set) return nb::none();
                return nb::cast(s.schema);
            },
            [](LlamaModelQuantizeParamsW& s, nb::object v) {
                s.schema.clear();
                s.schema_ptrs.clear();
                s.schema_set = !v.is_none();
                if (!s.schema_set) { s.p.stats_schema = nullptr; return; }
                for (nb::handle h : v) s.schema.push_back(nb::cast<std::string>(nb::str(h)));
                for (auto& n : s.schema) s.schema_ptrs.push_back(n.c_str());
                s.schema_ptrs.push_back(nullptr);
                s.p.stats_schema = s.schema_ptrs.data();
            }, nb::arg("value").none(), "Names of the columns of each statistics entry, or None.")
        .def_prop_rw("kv_overrides",
            [](LlamaModelQuantizeParamsW& s) -> nb::object {
                if (s.kv_overrides.values.is_none()) return nb::none();
                return nb::steal(PyDict_Copy(s.kv_overrides.values.ptr()));
            },
            [](LlamaModelQuantizeParamsW& s, nb::object v) { s.p.kv_overrides = s.kv_overrides.assign(v); },
            nb::arg("value").none(),
            "Metadata written to the output: dict of key to bool, int, float or str, or None. "
            "Keys and string values are limited to 127 bytes. Upstream writes ints as uint32.")
        .def_prop_rw("abort_callback",
            [](LlamaModelQuantizeParamsW& s) { return s.abort_callback; },
            [](LlamaModelQuantizeParamsW& s, nb::object v) {
                if (!v.is_none() && !PyCallable_Check(v.ptr()))
                    throw nb::type_error(("abort_callback must be callable or None, got " +
                                          nb::cast<std::string>(nb::type_name(v.type()))).c_str());
                s.abort_callback = v;
            }, nb::arg("value").none(),
            "Callable polled before each tensor; returning True stops llama_model_quantize, which then "
            "raises InterruptedError. None disables it.")
        .def("load_imatrix", [](nb::object self, nb::object path) {
            return nb::module_::import_("inferna.llama.imatrix").attr("_load_into_params")(self, path);
        }, "path"_a,
           "Load llama-imatrix output (GGUF or legacy) into imatrix, activations, statistics and "
           "stats_schema, and record the file's quantize.imatrix.* keys in kv_overrides, as "
           "llama-quantize does. Returns the inferna.llama.imatrix.Imatrix.");

    // -------------------------------------------------------------------------
    // LlamaSamplerChainParams
    // -------------------------------------------------------------------------
    nb::class_<LlamaSamplerChainParamsW>(m, "LlamaSamplerChainParams",
        "Parameters for a LlamaSampler chain (currently: no_perf timing flag).")
        .def(nb::init<>())
        PARAM_VAL(LlamaSamplerChainParamsW, bool, no_perf, "no_perf");

    // -------------------------------------------------------------------------
    // LlamaChatMessage
    // -------------------------------------------------------------------------
    nb::class_<LlamaChatMessageW>(m, "LlamaChatMessage",
        "A single chat message: a (role, content) string pair fed to chat templates.")
        .def(nb::init<const std::string&, const std::string&>(),
             "role"_a, "content"_a)
        .def_prop_ro("role",    [](LlamaChatMessageW& s){ return s.role_s; })
        .def_prop_ro("content", [](LlamaChatMessageW& s){ return s.content_s; });

    // -------------------------------------------------------------------------
    // LlamaTokenData
    // -------------------------------------------------------------------------
    nb::class_<LlamaTokenDataW>(m, "LlamaTokenData",
        "Per-token data used by samplers: token id, raw logit, post-softmax probability.")
        .def(nb::init<>())
        PARAM_VAL(LlamaTokenDataW, int,   id,    "id")
        PARAM_VAL(LlamaTokenDataW, float, logit, "logit")
        PARAM_VAL(LlamaTokenDataW, float, p,     "p");

    // -------------------------------------------------------------------------
    // LlamaLogitBias
    // -------------------------------------------------------------------------
    nb::class_<LlamaLogitBiasW>(m, "LlamaLogitBias",
        "A (token, bias) pair added to a token's logit before sampling.")
        .def(nb::init<>())
        PARAM_VAL(LlamaLogitBiasW, int,   token, "token")
        PARAM_VAL(LlamaLogitBiasW, float, bias,  "bias");

    // -------------------------------------------------------------------------
    // LlamaModelKvOverride — fields exposed as a flat tag+value surface.
    // -------------------------------------------------------------------------
    nb::class_<LlamaModelKvOverrideW>(m, "LlamaModelKvOverride",
        "Override for a single model metadata key/value pair, applied at load time. "
        "Use the val_* field that matches the tag (int/float/bool/str).")
        .def(nb::init<>())
        PARAM_VAL(LlamaModelKvOverrideW, int,    tag,      "tag")
        PARAM_VAL(LlamaModelKvOverrideW, int64_t, val_i64, "val_i64")
        PARAM_VAL(LlamaModelKvOverrideW, double, val_f64,  "val_f64")
        PARAM_VAL(LlamaModelKvOverrideW, bool,   val_bool, "val_bool")
        .def_prop_rw("key",
            [](LlamaModelKvOverrideW& s){ return std::string(s.p.key); },
            [](LlamaModelKvOverrideW& s, const std::string& v){
                // The underlying llama_model_kv_override.key is a fixed-size
                // char buffer. Silently truncating a too-long key would
                // surface later as a confusing "key not found" failure;
                // raise here instead so the caller learns immediately.
                if (v.size() >= sizeof(s.p.key))
                    throw std::invalid_argument(
                        "key is " + std::to_string(v.size()) +
                        " bytes; max is " + std::to_string(sizeof(s.p.key) - 1));
                std::memcpy(s.p.key, v.c_str(), v.size());
                s.p.key[v.size()] = '\0';
            })
        .def_prop_rw("val_str",
            [](LlamaModelKvOverrideW& s){ return std::string(s.p.val_str); },
            [](LlamaModelKvOverrideW& s, const std::string& v){
                if (v.size() >= sizeof(s.p.val_str))
                    throw std::invalid_argument(
                        "val_str is " + std::to_string(v.size()) +
                        " bytes; max is " + std::to_string(sizeof(s.p.val_str) - 1));
                std::memcpy(s.p.val_str, v.c_str(), v.size());
                s.p.val_str[v.size()] = '\0';
            });

    // -------------------------------------------------------------------------
    // LlamaModelTensorBuftOverride
    // -------------------------------------------------------------------------
    nb::class_<LlamaModelTensorBuftOverrideW>(m, "LlamaModelTensorBuftOverride",
        "Override that pins tensors matching a regex pattern to a specific buffer type. "
        "Set buft to a buffer-type name (e.g. \"CPU\"); it is resolved against the "
        "registered ggml backends at assignment time.")
        .def(nb::init<>())
        PARAM_PATH(LlamaModelTensorBuftOverrideW, pattern, pattern_s, "pattern")
        .def_prop_rw("buft",
            [](LlamaModelTensorBuftOverrideW& s) -> inferna::OptTyped<std::string> {
                if (!s.buft_name_s) return nb::none();
                return nb::cast(*s.buft_name_s);
            },
            [](LlamaModelTensorBuftOverrideW& s, std::optional<std::string> v) {
                if (!v || v->empty()) { s.p.buft = nullptr; s.buft_name_s.reset(); }
                else { s.p.buft = resolve_buft_by_name(*v); s.buft_name_s = std::move(*v); }
            });

    // -------------------------------------------------------------------------
    // LlamaVocab — non-owning view; constructor not exposed (use LlamaModel.get_vocab).
    // -------------------------------------------------------------------------
    nb::class_<LlamaVocabW>(m, "LlamaVocab",
        "Read-only view of the model's vocabulary: tokenization, detokenization, "
        "special-token ids (BOS/EOS/PAD/SEP/EOT, FIM markers), token attributes. "
        "Obtain via LlamaModel.get_vocab().")
        .def_prop_ro("vocab_type", [](LlamaVocabW& s){
            return (int) llama_vocab_type(s.ptr);
        })
        .def_prop_ro("n_vocab", [](LlamaVocabW& s){
            return llama_vocab_n_tokens(s.ptr);
        })
        .def("get_text",  [](LlamaVocabW& s, int t){
            check_token(s.ptr, t);
            return std::string(llama_vocab_get_text(s.ptr, t));
        })
        .def("get_score", [](LlamaVocabW& s, int t){ check_token(s.ptr, t); return llama_vocab_get_score(s.ptr, t); })
        .def("get_attr",  [](LlamaVocabW& s, int t){ check_token(s.ptr, t); return (int) llama_vocab_get_attr(s.ptr, t); })
        .def("is_eog",     [](LlamaVocabW& s, int t){ check_token(s.ptr, t); return (bool) llama_vocab_is_eog(s.ptr, t); })
        .def("is_control", [](LlamaVocabW& s, int t){ check_token(s.ptr, t); return (bool) llama_vocab_is_control(s.ptr, t); })
        .def("token_bos", [](LlamaVocabW& s){ return llama_vocab_bos(s.ptr); })
        .def("token_eos", [](LlamaVocabW& s){ return llama_vocab_eos(s.ptr); })
        .def("token_eot", [](LlamaVocabW& s){ return llama_vocab_eot(s.ptr); })
        .def("token_sep", [](LlamaVocabW& s){ return llama_vocab_sep(s.ptr); })
        .def("token_nl",  [](LlamaVocabW& s){ return llama_vocab_nl(s.ptr); })
        .def("token_pad", [](LlamaVocabW& s){ return llama_vocab_pad(s.ptr); })
        .def("token_mask", [](LlamaVocabW& s){ return llama_vocab_mask(s.ptr); })
        .def("get_suppress_tokens", [](LlamaVocabW& s){
            int32_t n = 0;
            const llama_token* t = llama_vocab_get_suppress_tokens(s.ptr, &n);
            return t ? std::vector<llama_token>(t, t + n) : std::vector<llama_token>{};
        }, "Model-specific suppress tokens (gguf key tokenizer.ggml.suppress_tokens).")
        .def("get_add_bos", [](LlamaVocabW& s){ return (bool) llama_vocab_get_add_bos(s.ptr); })
        .def("get_add_eos", [](LlamaVocabW& s){ return (bool) llama_vocab_get_add_eos(s.ptr); })
        .def("get_add_sep", [](LlamaVocabW& s){ return (bool) llama_vocab_get_add_sep(s.ptr); })
        // Note: the public method names (fim_prefix/middle/suffix) intentionally
        // map onto llama.cpp's fim_pre/suf/mid in a shuffled order. Don't
        // "fix" — this is the contract callers depend on.
        .def("fim_prefix", [](LlamaVocabW& s){ return llama_vocab_fim_pre(s.ptr); })
        .def("fim_middle", [](LlamaVocabW& s){ return llama_vocab_fim_suf(s.ptr); })
        .def("fim_suffix", [](LlamaVocabW& s){ return llama_vocab_fim_mid(s.ptr); })
        .def("fim_pad", [](LlamaVocabW& s){ return llama_vocab_fim_pad(s.ptr); })
        .def("fim_rep", [](LlamaVocabW& s){ return llama_vocab_fim_rep(s.ptr); })
        .def("fim_sep", [](LlamaVocabW& s){ return llama_vocab_fim_sep(s.ptr); })
        .def("tokenize", [](LlamaVocabW& s, const std::string& text,
                              bool add_special, bool parse_special) {
            // llama_tokenize returns the negative required size when the
            // buffer is too small; honor that contract by retrying once
            // with the exact capacity it asked for.
            int cap = (int) text.size() + 16;
            std::vector<llama_token> tokens(cap);
            int n = llama_tokenize(s.ptr, text.c_str(), (int)text.size(),
                                    tokens.data(), cap, add_special, parse_special);
            if (n < 0) {
                cap = -n;
                tokens.resize(cap);
                n = llama_tokenize(s.ptr, text.c_str(), (int)text.size(),
                                    tokens.data(), cap, add_special, parse_special);
                if (n < 0) {
                    throw std::runtime_error(
                        "Failed to tokenize after retry: rc=" + std::to_string(n));
                }
            }
            return std::vector<int>(tokens.begin(), tokens.begin() + n);
        }, "text"_a, "add_special"_a, "parse_special"_a)
        .def("token_to_piece", [](LlamaVocabW& s, int token, int lstrip, bool special) -> inferna::Typed<nb::str> {
            // Byte-level BPE pieces can be partial UTF-8 sequences (lone
            // continuation bytes etc.). Decode with errors="replace" so a
            // single bad piece does not raise UnicodeDecodeError out of the
            // hot generation loop. Streaming callers that need byte-accurate
            // output should use ``token_to_piece_bytes`` and feed the result
            // through an incremental UTF-8 decoder.
            check_token(s.ptr, token);
            std::string piece = token_piece_bytes(s.ptr, token, lstrip, special);
            PyObject* str = PyUnicode_DecodeUTF8(piece.data(), (Py_ssize_t) piece.size(), "replace");
            if (!str) throw nb::python_error();
            return nb::steal(str);
        }, "token"_a, "lstrip"_a = 0, "special"_a = false)
        .def("token_to_piece_bytes", [](LlamaVocabW& s, int token, int lstrip, bool special) -> nb::bytes {
            // Raw bytes; caller is responsible for incremental UTF-8 decoding.
            // This is what streaming generation should use so that codepoints
            // split across token boundaries (common with byte-level BPE) are
            // joined cleanly rather than emitted as U+FFFD replacements.
            check_token(s.ptr, token);
            std::string piece = token_piece_bytes(s.ptr, token, lstrip, special);
            return nb::bytes(piece.data(), piece.size());
        }, "token"_a, "lstrip"_a = 0, "special"_a = false)
        .def("detokenize", [](LlamaVocabW& s, const std::vector<int>& tokens,
                                int text_len_max, bool remove_special, bool unparse_special) {
            for (int t : tokens) check_token(s.ptr, t);
            std::vector<llama_token> vec(tokens.begin(), tokens.end());
            std::vector<char> buf(std::max(text_len_max, 1));
            int rc = llama_detokenize(s.ptr, vec.data(), (int) vec.size(),
                                       buf.data(), (int32_t) buf.size(),
                                       remove_special, unparse_special);
            if (rc < 0) {
                // -rc is the size needed; text_len_max is the initial guess only.
                buf.resize((size_t) -rc);
                rc = llama_detokenize(s.ptr, vec.data(), (int) vec.size(),
                                      buf.data(), (int32_t) buf.size(),
                                      remove_special, unparse_special);
            }
            if (rc < 0) throw std::runtime_error(
                "Failed to detokenize: rc=" + std::to_string(rc) +
                " n_tokens=" + std::to_string(vec.size()));
            // Leading whitespace is kept: it is part of the text.
            return std::string(buf.data(), rc);
        }, "tokens"_a, "text_len_max"_a = 1024,
           "remove_special"_a = false, "unparse_special"_a = false);

    // -------------------------------------------------------------------------
    // LlamaAdapterLora — meta_* lookups; constructed via LlamaModel.lora_adapter_init
    // -------------------------------------------------------------------------
    nb::class_<LlamaAdapterLoraW>(m, "LlamaAdapterLora",
        "A loaded LoRA adapter handle. Construct via LlamaModel.lora_adapter_init.")
        .def_prop_ro("model", [](LlamaAdapterLoraW& s) -> inferna::Typed<LlamaModelW> { return s.model_obj; })
        .def_prop_ro("n_alora_invocation_tokens", [](LlamaAdapterLoraW& s){
            return llama_adapter_get_alora_n_invocation_tokens(s.ptr);
        })
        .def_prop_ro("alora_invocation_tokens", [](LlamaAdapterLoraW& s){
            const llama_token* t = llama_adapter_get_alora_invocation_tokens(s.ptr);
            uint64_t n = llama_adapter_get_alora_n_invocation_tokens(s.ptr);
            return t ? std::vector<llama_token>(t, t + n) : std::vector<llama_token>{};
        }, "Token sequence that activates an activated LoRA (aLoRA); empty for a plain LoRA.")
        .def("meta_val_str", [](LlamaAdapterLoraW& s, const std::string& key){
            if (key.empty()) throw std::invalid_argument("key must not be an empty string");
            std::vector<char> buf(512);
            int rc = llama_adapter_meta_val_str(s.ptr, key.c_str(), buf.data(), (int) buf.size());
            if (rc == -1) throw std::invalid_argument("failed to retrieve metadata value");
            if (rc >= (int) buf.size()) {
                buf.resize(rc + 1);
                rc = llama_adapter_meta_val_str(s.ptr, key.c_str(), buf.data(), (int) buf.size());
                if (rc == -1) throw std::invalid_argument("failed to retrieve metadata value");
            }
            return std::string(buf.data(), rc);
        })
        .def("meta_count", [](LlamaAdapterLoraW& s){
            return llama_adapter_meta_count(s.ptr);
        })
        .def("meta_key_by_index", [](LlamaAdapterLoraW& s, int idx){
            std::vector<char> buf(512);
            int rc = llama_adapter_meta_key_by_index(s.ptr, idx, buf.data(), (int) buf.size());
            if (rc == -1) throw std::invalid_argument("failed to retrieve metadata key");
            if (rc >= (int) buf.size()) {
                buf.resize(rc + 1);
                rc = llama_adapter_meta_key_by_index(s.ptr, idx, buf.data(), (int) buf.size());
                if (rc == -1) throw std::invalid_argument("failed to retrieve metadata key");
            }
            return std::string(buf.data(), rc);
        }, "idx"_a = 0)
        .def("meta_val_str_by_index", [](LlamaAdapterLoraW& s, int idx){
            std::vector<char> buf(512);
            int rc = llama_adapter_meta_val_str_by_index(s.ptr, idx, buf.data(), (int) buf.size());
            if (rc == -1) throw std::invalid_argument("failed to retrieve metadata value");
            if (rc >= (int) buf.size()) {
                buf.resize(rc + 1);
                rc = llama_adapter_meta_val_str_by_index(s.ptr, idx, buf.data(), (int) buf.size());
                if (rc == -1) throw std::invalid_argument("failed to retrieve metadata value");
            }
            return std::string(buf.data(), rc);
        }, "idx"_a = 0);

    // -------------------------------------------------------------------------
    // LlamaModel
    // -------------------------------------------------------------------------
    auto llama_model_cls = nb::class_<LlamaModelW>(m, "LlamaModel",
        "A loaded llama.cpp model. Owns the underlying llama_model* and exposes "
        "architecture metadata (n_embd, n_layer, n_head, n_ctx_train, ...), the "
        "vocabulary, chat-template helpers, and LoRA adapter loading.")
        .def("__init__",
             [](LlamaModelW* self, const std::string& path,
                std::optional<LlamaModelParamsW*> params, bool verbose) {
                 new (self) LlamaModelW(path, params, verbose);
             },
             "path_model"_a, "params"_a = nb::none(), "verbose"_a = true)
        .def_static("from_fileobj",
             [](nb::object fileobj, nb::object offset,
                std::optional<LlamaModelParamsW*> p_opt, bool verbose) {
                 LlamaModelParamsW default_params;
                 LlamaModelParamsW* lp = p_opt && *p_opt ? *p_opt : &default_params;
                 llama_model* ptr = with_gguf_file(fileobj, offset, "GGUF model", true,
                     [&](FILE* f){ nb::gil_scoped_release nogil; return llama_model_load_from_file_ptr(f, lp->p); });
                 if (!ptr) throw std::invalid_argument(
                     "Failed to load model from file object. The header passed "
                     "format checks but llama.cpp could not load it. With mmap, the "
                     "GGUF data section must sit at a 32-byte aligned file offset. "
                     "Run with verbose=True to see detailed errors from llama.cpp.");
                 auto* w = new LlamaModelW();
                 w->ptr = ptr;
                 w->verbose = verbose;
                 nb::object name = nb::getattr(fileobj, "name", nb::none());
                 if (nb::isinstance<nb::str>(name)) w->path_model = nb::cast<std::string>(name);
                 w->initialize_cache();
                 return inferna::own(w);
             },
             "fileobj"_a, "offset"_a = nb::none(), "params"_a = nb::none(), "verbose"_a = true,
             "Load a model from an open binary file or int fd, optionally at a byte "
             "offset (default: current position). The caller's file position is "
             "unchanged on return. With mmap, the GGUF data section must be 32-byte "
             "aligned in the file.")
        .def_static("from_splits",
             [](const std::vector<std::string>& paths, std::optional<LlamaModelParamsW*> p_opt, bool verbose) {
                 if (paths.empty()) throw std::invalid_argument("paths must not be empty");
                 nb::module_ validation = nb::module_::import_("inferna.utils.validation");
                 validation.attr("validate_gguf_file")(paths[0], "kind"_a = "GGUF model");
                 std::vector<const char*> c;
                 for (auto& x : paths) c.push_back(x.c_str());
                 LlamaModelParamsW default_params;
                 LlamaModelParamsW* lp = p_opt && *p_opt ? *p_opt : &default_params;
                 llama_model* ptr;
                 {
                     nb::gil_scoped_release nogil;
                     ptr = llama_model_load_from_splits(c.data(), c.size(), lp->p);
                 }
                 if (!ptr) throw std::invalid_argument("Failed to load model from splits starting at " + paths[0]);
                 auto* w = new LlamaModelW();
                 w->ptr = ptr;
                 w->verbose = verbose;
                 w->path_model = paths[0];
                 w->initialize_cache();
                 return inferna::own(w);
             }, "paths"_a, "params"_a = nb::none(), "verbose"_a = true,
             "Load a model split across files, given in order. For names that follow "
             "the -00001-of-0000N.gguf pattern, the constructor finds the rest itself.")
        .def_static("from_metadata",
             [](GGUFContextW& metadata, nb::object init_tensor,
                std::optional<LlamaModelParamsW*> p_opt, bool verbose) {
                 LlamaModelParamsW default_params;
                 LlamaModelParamsW* lp = p_opt && *p_opt ? *p_opt : &default_params;
                 llama_model* ptr = llama_model_init_from_user(metadata.ptr, init_tensor_cb, &init_tensor, lp->p);
                 if (PyErr_Occurred()) {
                     if (ptr) llama_model_free(ptr);
                     throw nb::python_error();
                 }
                 if (!ptr) throw std::invalid_argument(
                     "llama_model_init_from_user failed; run with logging enabled for details");
                 auto* w = new LlamaModelW();
                 w->ptr = ptr;
                 w->verbose = verbose;
                 w->initialize_cache();
                 return inferna::own(w);
             }, "metadata"_a, "init_tensor"_a, "params"_a = nb::none(), "verbose"_a = true,
             "Create a model from GGUF metadata (architecture hyperparameters and "
             "tokenizer), without a weights file. init_tensor(name, shape) is called "
             "for each tensor and returns its values as float32 in any buffer (array('f'), "
             "numpy). shape is in ggml order: ne0 first. Tensors are F32 unless the "
             "metadata declares a tensor of the same name with another type.")
        .def("save_to_file", [](LlamaModelW& s, const std::string& path){
            nb::gil_scoped_release rel;
            llama_model_save_to_file(s.ptr, path.c_str());
        }, "path"_a, "Write the model, including any trained weights, as GGUF.")
        .def_prop_ro("ftype", [](LlamaModelW& s){ return (int) llama_model_ftype(s.ptr); },
                     "LLAMA_FTYPE_* value; see llama_ftype_name().")
        .def_prop_ro("n_swa", [](LlamaModelW& s){ return llama_model_n_swa(s.ptr); },
                     "Sliding-window attention size; 0 without SWA.")
        .def_prop_ro("is_diffusion", [](LlamaModelW& s){ return (bool) llama_model_is_diffusion(s.ptr); })
        .def("cls_label", [](LlamaModelW& s, uint32_t i) -> inferna::OptTyped<std::string> {
            if (i >= llama_model_n_cls_out(s.ptr)) throw nb::index_error("classifier output index out of range");
            const char* l = llama_model_cls_label(s.ptr, i);
            if (!l) return nb::none();
            return nb::str(l);
        }, "i"_a, "Label of classifier output i, or None if the model has no labels.")
        .def_prop_ro("path_model", [](LlamaModelW& s) -> inferna::OptTyped<std::string> {
            if (s.path_model.empty()) return nb::none();
            return nb::cast(s.path_model);
        })
        .def_ro("verbose", &LlamaModelW::verbose)
        .def_prop_ro("rope_type", [](LlamaModelW& s){
            return (int) llama_model_rope_type(s.ptr);
        })
        .def_prop_ro("n_ctx_train", [](LlamaModelW& s){ return s.cached_n_ctx_train; })
        .def_prop_ro("n_embd",      [](LlamaModelW& s){ return s.cached_n_embd; })
        .def_prop_ro("n_embd_inp",  [](LlamaModelW& s){ return s.cached_n_embd_inp; })
        .def_prop_ro("n_embd_out",  [](LlamaModelW& s){ return llama_model_n_embd_out(s.ptr); })
        .def_prop_ro("n_cls_out",   [](LlamaModelW& s){ return llama_model_n_cls_out(s.ptr); })
        .def_prop_ro("n_layer",     [](LlamaModelW& s){ return s.cached_n_layer; })
        .def_prop_ro("n_layer_nextn", [](LlamaModelW& s){ return s.cached_n_layer_nextn; })
        .def_prop_ro("dflash_variant", [](LlamaModelW& s){ return (int) llama_model_dflash_variant(s.ptr); },
            "DFlash head of a draft model (LLAMA_DFLASH_VARIANT_*); LLAMA_DFLASH_VARIANT_NONE otherwise.")
        .def_prop_ro("n_head",      [](LlamaModelW& s){ return s.cached_n_head; })
        .def_prop_ro("n_head_kv",   [](LlamaModelW& s){ return s.cached_n_head_kv; })
        .def_prop_ro("n_params",    [](LlamaModelW& s){ return s.cached_n_params; })
        .def_prop_ro("size",        [](LlamaModelW& s){ return s.cached_size; })
        .def_prop_ro("rope_freq_scale_train", [](LlamaModelW& s){
            return llama_model_rope_freq_scale_train(s.ptr);
        })
        .def_prop_ro("desc", [](LlamaModelW& s){
            char buf[1024];
            llama_model_desc(s.ptr, buf, sizeof(buf));
            return std::string(buf);
        })
        // Convenience: tests/code commonly access n_vocab via the model.
        .def_prop_ro("n_vocab", [](LlamaModelW& s){
            return llama_vocab_n_tokens(llama_model_get_vocab(s.ptr));
        })
        .def("get_vocab", [](nb::object self_obj){
            LlamaModelW& s = nb::cast<LlamaModelW&>(self_obj);
            auto* v = new LlamaVocabW{};
            v->ptr = llama_model_get_vocab(s.ptr);
            v->parent = self_obj;  // keep model alive while vocab view exists
            return inferna::own(v);
        })
        .def("lora_adapter_init", [](nb::object self_obj, const std::string& path_lora){
            LlamaModelW& s = nb::cast<LlamaModelW&>(self_obj);
            nb::module_ os = nb::module_::import_("os");
            if (!nb::cast<bool>(os.attr("path").attr("exists")(path_lora))) {
                std::string msg = "LoRA adapter file not found: " + path_lora;
                PyErr_SetString(PyExc_FileNotFoundError, msg.c_str());
                throw nb::python_error();
            }
            llama_adapter_lora* a;
            {
                nb::ft_lock_guard g(s.lora_mu);
                a = llama_adapter_lora_init(s.ptr, path_lora.c_str());
            }
            if (!a) throw std::invalid_argument(
                "Failed to load LoRA adapter from: " + path_lora);
            auto* w = new LlamaAdapterLoraW{};
            w->ptr = a;
            // The model owns the adapter (frees on dtor); don't double-free.
            w->owner = false;
            w->model_obj = self_obj;
            return inferna::own(w);
        })
        .def("lora_adapter_init_from_fileobj", [](nb::object self_obj, nb::object fileobj, nb::object offset){
            LlamaModelW& s = nb::cast<LlamaModelW&>(self_obj);
            llama_adapter_lora* a = with_gguf_file(fileobj, offset, "LoRA adapter", true,
                [&](FILE* f){
                    nb::ft_lock_guard g(s.lora_mu);
                    return llama_adapter_lora_init_from_file_ptr(s.ptr, f);
                });
            if (!a) throw std::invalid_argument("Failed to load LoRA adapter from file object");
            auto* w = new LlamaAdapterLoraW{};
            w->ptr = a;
            w->owner = false;
            w->model_obj = self_obj;
            return inferna::own(w);
        }, "fileobj"_a, "offset"_a = nb::none(),
           "Load a LoRA adapter from an open binary file or int fd, optionally at "
           "a byte offset. Ownership is as for lora_adapter_init.")
        .def("meta_val_str", [](LlamaModelW& s, const std::string& key){
            std::vector<char> buf(512);
            int rc = llama_model_meta_val_str(s.ptr, key.c_str(), buf.data(), (int) buf.size());
            if (rc == -1) throw std::invalid_argument(
                "could not get metadata value from " + key);
            if (rc >= (int) buf.size()) {
                buf.resize(rc + 1);
                rc = llama_model_meta_val_str(s.ptr, key.c_str(), buf.data(), (int) buf.size());
                if (rc == -1) throw std::invalid_argument(
                    "could not get metadata value from " + key);
            }
            return std::string(buf.data(), rc);
        })
        .def("meta_count", [](LlamaModelW& s){ return llama_model_meta_count(s.ptr); })
        .def("meta_arr_str", [](LlamaModelW& s, const std::string& key) -> inferna::OptTyped<std::vector<std::string>> {
            int32_t n = llama_model_meta_arr_n(s.ptr, key.c_str());
            if (n < 0) return nb::none();
            std::vector<std::string> out;
            for (int32_t i = 0; i < n; ++i) {
                const char* v = llama_model_meta_arr_str(s.ptr, key.c_str(), i);
                out.emplace_back(v ? v : "");
            }
            return nb::cast(out);
        }, "key"_a, "String-array metadata ``key`` as a list, or None if the model has no such array. "
                    "Upstream supports only ``tokenizer.tts_dicts`` and ``tokenizer.tts_dict.*``.")
        .def("meta_key_by_index", [](LlamaModelW& s, int index){
            std::vector<char> buf(512);
            int rc = llama_model_meta_key_by_index(s.ptr, index, buf.data(), (int) buf.size());
            if (rc == -1) throw std::invalid_argument(
                "could not get metadata key at index " + std::to_string(index));
            if (rc >= (int) buf.size()) {
                buf.resize(rc + 1);
                rc = llama_model_meta_key_by_index(s.ptr, index, buf.data(), (int) buf.size());
                if (rc == -1) throw std::invalid_argument(
                    "could not get metadata key at index " + std::to_string(index));
            }
            return std::string(buf.data(), rc);
        })
        .def("meta_val_str_by_index", [](LlamaModelW& s, int index){
            std::vector<char> buf(512);
            int rc = llama_model_meta_val_str_by_index(s.ptr, index, buf.data(), (int) buf.size());
            if (rc == -1) throw std::invalid_argument(
                "could not get metadata value at index " + std::to_string(index));
            if (rc >= (int) buf.size()) {
                buf.resize(rc + 1);
                rc = llama_model_meta_val_str_by_index(s.ptr, index, buf.data(), (int) buf.size());
                if (rc == -1) throw std::invalid_argument(
                    "could not get metadata value at index " + std::to_string(index));
            }
            return std::string(buf.data(), rc);
        })
        .def("has_encoder", [](LlamaModelW& s){ return (bool) llama_model_has_encoder(s.ptr); })
        .def("has_decoder", [](LlamaModelW& s){ return (bool) llama_model_has_decoder(s.ptr); })
        .def("decoder_start_token", [](LlamaModelW& s){
            return llama_model_decoder_start_token(s.ptr);
        })
        .def("is_recurrent", [](LlamaModelW& s){ return (bool) llama_model_is_recurrent(s.ptr); })
        .def("is_hybrid",    [](LlamaModelW& s){ return (bool) llama_model_is_hybrid(s.ptr); })
        .def("get_default_chat_template", [](LlamaModelW& s){
            const char* r = llama_model_chat_template(s.ptr, nullptr);
            return r ? std::string(r) : std::string();
        })
        .def("get_default_chat_template_by_name", [](LlamaModelW& s, const std::string& name){
            const char* r = llama_model_chat_template(s.ptr, name.c_str());
            return r ? std::string(r) : std::string();
        })
        .def("chat_apply_template", [](LlamaModelW& s, std::optional<std::string> tmpl,
                                        nb::list msgs, bool add_assistant_msg) {
            std::vector<llama_chat_message> vec;
            vec.reserve(msgs.size());
            for (auto h : msgs) {
                LlamaChatMessageW& m = nb::cast<LlamaChatMessageW&>(h);
                vec.push_back(m.p);
            }
            const char* tmpl_ptr = tmpl ? tmpl->c_str() : nullptr;
            int required = llama_chat_apply_template(
                tmpl_ptr, vec.data(), vec.size(), add_assistant_msg, nullptr, 0);
            if (required < 0) throw std::runtime_error("Failed to apply chat template");
            std::vector<char> buf(required + 1);
            int actual = llama_chat_apply_template(
                tmpl_ptr, vec.data(), vec.size(), add_assistant_msg,
                buf.data(), required);
            if (actual < 0) throw std::runtime_error("Failed to apply chat template");
            return std::string(buf.data(), actual);
        }, "tmpl"_a.none(), "msgs"_a, "add_assistant_msg"_a)
        .def("metadata", [](LlamaModelW& s){
            nb::dict out;
            int n = llama_model_meta_count(s.ptr);
            std::vector<char> buf(1024);
            for (int i = 0; i < n; ++i) {
                int sz = llama_model_meta_key_by_index(s.ptr, i, buf.data(), (int) buf.size());
                if (sz > (int) buf.size()) {
                    buf.resize(sz + 1);
                    llama_model_meta_key_by_index(s.ptr, i, buf.data(), (int) buf.size());
                }
                std::string key(buf.data());
                sz = llama_model_meta_val_str_by_index(s.ptr, i, buf.data(), (int) buf.size());
                if (sz > (int) buf.size()) {
                    buf.resize(sz + 1);
                    llama_model_meta_val_str_by_index(s.ptr, i, buf.data(), (int) buf.size());
                }
                out[nb::cast(key)] = nb::cast(std::string(buf.data()));
            }
            return out;
        })
        .def_static("default_params", [](){ return new LlamaModelParamsW(); },
                    nb::rv_policy::take_ownership);
    inferna::core::py::bind_chat_methods<LlamaModelW>(llama_model_cls, [](LlamaModelW& w) {
        if (!w.ptr) throw std::runtime_error("LlamaModel has been freed");
        return (const llama_model*) w.ptr;
    });

    // -------------------------------------------------------------------------
    // LlamaBatch
    // -------------------------------------------------------------------------
    nb::class_<LlamaBatchW>(m, "LlamaBatch",
        "A pre-allocated batch of tokens staged for encode/decode. Each entry has a token id, "
        "a position, up to n_seq_max sequence ids and an output flag. Capacity is fixed at "
        "construction; use add() / set_batch() / add_sequence() to fill, then pass to "
        "LlamaContext.decode(), which copies it into a llama_batch_ext.")
        .def("__init__",
             [](LlamaBatchW* self, int n_tokens, int embd, int n_seq_max, bool /*verbose*/) {
                 new (self) LlamaBatchW(n_tokens, embd, n_seq_max);
             },
             nb::kw_only(),
             "n_tokens"_a, "embd"_a = 0, "n_seq_max"_a, "verbose"_a = true)
        .def_prop_ro("n_tokens", [](LlamaBatchW& s){ inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg); return s.count; })
        // Expose the construction-time capacity under both names. `_n_tokens`
        // is the canonical key the BatchMemoryPool keys on.
        .def_ro("_n_tokens", &LlamaBatchW::n_tokens_capacity)
        .def_ro("n_tokens_capacity", &LlamaBatchW::n_tokens_capacity)
        .def_ro("embd", &LlamaBatchW::embd)
        .def_ro("n_seq_max", &LlamaBatchW::n_seq_max)
        .def_ro("_closed", &LlamaBatchW::closed)
        .def("close", [](LlamaBatchW& s){
            inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg);
            s.release();
        }, "Release the arrays now. Idempotent.")
        .def("reset", [](LlamaBatchW& s){ inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg); s.check_open(); s.count = 0; })
        .def("clear", [](LlamaBatchW& s){ inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg); s.check_open(); s.count = 0; })
        .def("add", [](LlamaBatchW& s, int id, int pos, std::vector<int> seq_ids, bool logits){
            inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg);
            s.check_open();
            int n = s.count;
            if (n >= s.n_tokens_capacity)
                throw std::out_of_range("Batch is full (capacity=" + std::to_string(s.n_tokens_capacity) + ")");
            if ((int) seq_ids.size() > s.n_seq_max)
                throw std::invalid_argument(
                    "seq_ids length (" + std::to_string(seq_ids.size()) +
                    ") exceeds n_seq_max (" + std::to_string(s.n_seq_max) + ")");
            s.token[n] = id;
            s.pos[n]   = pos;
            s.n_seq_id[n] = (int32_t) seq_ids.size();
            for (size_t i = 0; i < seq_ids.size(); ++i)
                s.seq_id[(size_t) n * s.n_seq_max + i] = (llama_seq_id) seq_ids[i];
            s.logits[n] = logits;
            s.count += 1;
        }, "id"_a, "pos"_a, "seq_ids"_a, "logits"_a)
        .def("set_batch", [](LlamaBatchW& s, std::vector<int> batch, int n_past, bool logits_all){
            inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg);
            s.check_open();
            int n = (int) batch.size();
            if (n > s.n_tokens_capacity)
                throw std::out_of_range(
                    "batch length (" + std::to_string(n) +
                    ") exceeds capacity (" + std::to_string(s.n_tokens_capacity) + ")");
            s.count = n;
            for (int i = 0; i < n; ++i) {
                s.pos[i] = n_past + i;
                s.seq_id[(size_t) i * s.n_seq_max] = 0;
                s.n_seq_id[i] = 1;
                s.logits[i] = logits_all;
                s.token[i] = batch[i];
            }
            if (n > 0) s.logits[n - 1] = true;
        })
        .def("add_sequence", [](LlamaBatchW& s, std::vector<int> batch, int seq_id, bool logits_all){
            inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg);
            s.check_open();
            int n = (int) batch.size();
            int n0 = s.count;
            if (n0 + n > s.n_tokens_capacity)
                throw std::out_of_range(
                    "add_sequence would exceed capacity (n_tokens=" + std::to_string(n0) +
                    " + " + std::to_string(n) + " > " + std::to_string(s.n_tokens_capacity) + ")");
            s.count += n;
            for (int i = 0; i < n; ++i) {
                int j = n0 + i;
                s.pos[j] = i;
                s.seq_id[(size_t) j * s.n_seq_max] = seq_id;
                s.n_seq_id[j] = 1;
                s.logits[j] = logits_all;
                s.token[j] = batch[i];
            }
            if (n > 0) s.logits[n0 + n - 1] = true;
        })
        .def("set_last_logits_to_true", [](LlamaBatchW& s){
            inferna::BusyScope busy(s.busy, LlamaBatchW::kBusyMsg);
            if (s.count > 0) s.logits[s.count - 1] = true;
        });

    // -------------------------------------------------------------------------
    // LlamaBatchExt
    // -------------------------------------------------------------------------
    using EmbdArray = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
    auto ext_ptr = [](LlamaBatchExtW& s) {
        if (!s.ptr) throw std::runtime_error("LlamaBatchExt has been closed");
        if (s.rejected) throw std::invalid_argument("LlamaBatchExt holds a rejected entry; call clear()");
        return s.ptr;
    };
    // add_* return an index >= 0 or a negative code; raise instead so a bad
    // index never reaches the setters.
    auto ext_idx = [](LlamaBatchExtW& s, int32_t idx) {
        if (idx == -1) throw std::out_of_range("LlamaBatchExt is full (n_batch reached)");
        if (idx == -2) {
            // llama.cpp keeps the entry it rejected; only add_embd can reach this
            s.rejected = true;
            throw std::invalid_argument("invalid embedding; the batch is unusable until clear()");
        }
        if (idx == -3) throw std::invalid_argument("invalid seq_id");
        return idx;
    };
    nb::class_<LlamaBatchExtW>(m, "LlamaBatchExt",
        "Extended batch for LlamaContext.process(). Capacity, n_seq_max and embedding "
        "width come from the context. add_* return the entry index and raise on error; "
        "set_* return False on a bad index or value, as in llama.h.")
        .def("__init__", [](LlamaBatchExtW* self, nb::object ctx) {
            auto& c = nb::cast<LlamaContextW&>(ctx);
            inferna::Use use(c);
            new (self) LlamaBatchExtW();
            self->ptr = llama_batch_ext_init(c.ptr);
            self->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(c.ptr)));
            // llama.cpp's hparams.n_pos_per_embd(), which llama.h does not expose
            llama_rope_type rope = llama_model_rope_type(llama_get_model(c.ptr));
            self->n_pos_per_embd =
                (rope == LLAMA_ROPE_TYPE_MROPE || rope == LLAMA_ROPE_TYPE_IMROPE) ? 4 : 1;
            self->ctx_obj = std::move(ctx);
        }, "ctx"_a)
        .def("close", [](LlamaBatchExtW& s) { inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg); llama_batch_ext_free(s.ptr); s.ptr = nullptr; })
        .def("clear", [](LlamaBatchExtW& s) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            if (!s.ptr) throw std::runtime_error("LlamaBatchExt has been closed");
            llama_batch_ext_clear(s.ptr);
            s.rejected = false;
        })
        .def_ro("n_pos_per_embd", &LlamaBatchExtW::n_pos_per_embd,
                "Positions an embedding entry takes in set_pos(): 4 for M-RoPE models, else 1.")
        .def("add", [ext_ptr, ext_idx](LlamaBatchExtW& s, int seq_id) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return ext_idx(s, llama_batch_ext_add(ext_ptr(s), seq_id));
        }, "seq_id"_a, "Add an entry with no token or embedding; set its position with set_pos().")
        .def("add_token", [ext_ptr, ext_idx](LlamaBatchExtW& s, int seq_id, int token) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            // llama.cpp appends the entry before it rejects a bad id
            if (token < 0 || token >= s.n_vocab)
                throw std::invalid_argument("invalid token id " + std::to_string(token));
            return ext_idx(s, llama_batch_ext_add_token(ext_ptr(s), seq_id, token));
        }, "seq_id"_a, "token"_a)
        .def("add_embd", [ext_ptr, ext_idx](LlamaBatchExtW& s, int seq_id, EmbdArray embd) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return ext_idx(s, llama_batch_ext_add_embd(ext_ptr(s), seq_id, to_llama_embd(embd)));
        }, "seq_id"_a, "embd"_a, "Add an embedding entry; embd is float32 (n_embd,) or (n_rows, n_embd).")
        .def("add_seq", [ext_ptr](LlamaBatchExtW& s, int idx, int seq_id) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return llama_batch_ext_add_seq(ext_ptr(s), idx, seq_id);
        }, "idx"_a, "seq_id"_a, "Add entry idx to another sequence. Call before the set_* methods.")
        .def("set_pos", [ext_ptr](LlamaBatchExtW& s, int idx, const std::vector<llama_pos>& pos) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            // llama.cpp reads 1 position for a token entry and n_pos_per_embd for an
            // embedding entry; the full local array keeps either read in bounds
            std::array<llama_pos, 4> p{};
            if (pos.size() != 1 && pos.size() != (size_t) s.n_pos_per_embd)
                throw std::invalid_argument("pos must hold 1 or n_pos_per_embd=" +
                                            std::to_string(s.n_pos_per_embd) + " positions");
            std::copy(pos.begin(), pos.end(), p.begin());
            return llama_batch_ext_set_pos(ext_ptr(s), idx, p.data());
        }, "idx"_a, "pos"_a, "Set the position(s) of entry idx: 1 for a token, n_pos_per_embd for M-RoPE embeddings.")
        .def("set_embd_token", [ext_ptr](LlamaBatchExtW& s, int idx, EmbdArray embd) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return llama_batch_ext_set_embd_token(ext_ptr(s), idx, to_llama_embd(embd));
        }, "idx"_a, "embd"_a)
        .def("set_embd_state", [ext_ptr](LlamaBatchExtW& s, int idx, EmbdArray embd) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return llama_batch_ext_set_embd_state(ext_ptr(s), idx, to_llama_embd(embd));
        }, "idx"_a, "embd"_a, "Attach extra hidden state (MTP, deepstack) to entry idx. False for a bad index, a size "
           "mismatch, state already set, or a context that takes no state embeddings.")
        .def("set_output_embd", [ext_ptr](LlamaBatchExtW& s, int idx, bool value) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return llama_batch_ext_set_output_embd(ext_ptr(s), idx, value);
        }, "idx"_a, "value"_a = true)
        .def("set_output_logits", [ext_ptr](LlamaBatchExtW& s, int idx, bool value) {
            inferna::BusyScope busy(s.busy, LlamaBatchExtW::kBusyMsg);
            return llama_batch_ext_set_output_logits(ext_ptr(s), idx, value);
        }, "idx"_a, "value"_a = true);

    // -------------------------------------------------------------------------
    // LlamaContext
    // -------------------------------------------------------------------------
    nb::class_<LlamaContextW>(m, "LlamaContext",
        "Inference context bound to a LlamaModel. Holds the KV cache and runs "
        "encode/decode; exposes logits, embeddings, KV-cache memory operations, "
        "and per-context perf counters. Single-threaded per instance.")
        .def("__init__",
             [](LlamaContextW* self, nb::object model,
                std::optional<LlamaContextParamsW*> params, bool verbose, nb::object samplers) {
                 if (samplers.is_none()) { new (self) LlamaContextW(model, params, verbose); return; }
                 uint32_t n_seq_max = params && *params ? (*params)->p.n_seq_max
                                                        : llama_context_default_params().n_seq_max;
                 uint64_t serial = ++g_ctx_serial;
                 std::vector<llama_sampler_seq_config> configs;
                 std::vector<std::pair<int, nb::object>> entries;
                 for (auto item : nb::borrow<nb::dict>(nb::handle((PyObject*) &PyDict_Type)(samplers))) {
                     int seq_id = nb::cast<int>(item.first);
                     check_backend_sampler(item.second, seq_id, n_seq_max);
                     for (auto& e : entries)
                         if (e.second.is(item.second)) throw std::invalid_argument(
                             "the same sampler was given for more than one seq_id");
                     entries.emplace_back(seq_id, nb::borrow(item.second));
                 }
                 for (auto& e : entries) {
                     auto& smpl = nb::cast<LlamaSamplerW&>(e.second);
                     configs.push_back({e.first, smpl.ptr});
                     // bind before the call: the constructor may initialise
                     // the chain and still fail later; llama.cpp skips empty chains
                     if (llama_sampler_chain_n(smpl.ptr) > 0) smpl.bound_ctx = serial;
                 }
                 new (self) LlamaContextW(model, params, verbose, serial, configs);
                 for (auto& e : entries) {
                     auto& smpl = nb::cast<LlamaSamplerW&>(e.second);
                     if (llama_sampler_chain_n(smpl.ptr) > 0) {
                         smpl.attached = true;
                         self->backend_samplers[nb::int_(e.first)] = e.second;
                     }
                 }
             },
             "model"_a, "params"_a = nb::none(), "verbose"_a = true, "samplers"_a = nb::none(),
             "Create a context. samplers: optional {seq_id: LlamaSampler} chains for "
             "backend sampling [EXPERIMENTAL]; see set_sampler().")
        .def_ro("verbose", &LlamaContextW::verbose)
        .def_rw("n_tokens", &LlamaContextW::n_tokens)
        .def_prop_ro("model", [](LlamaContextW& s) -> inferna::Typed<LlamaModelW> { return s.model_obj; })
        .def("close", [](LlamaContextW& s){
            inferna::BusyScope busy(s.busy, LlamaContextW::kBusyMsg);
            s.free_ctx();
        })
        .def_prop_ro("is_valid", [](LlamaContextW& s){ return s.ptr != nullptr; })
        .def_prop_ro("n_ctx",      [](LlamaContextW& s){ inferna::Use use(s); return llama_n_ctx(s.ptr); })
        .def_prop_ro("n_ctx_seq",  [](LlamaContextW& s){ inferna::Use use(s); return llama_n_ctx_seq(s.ptr); })
        .def_prop_ro("n_batch",    [](LlamaContextW& s){ inferna::Use use(s); return llama_n_batch(s.ptr); })
        .def_prop_ro("n_ubatch",   [](LlamaContextW& s){ inferna::Use use(s); return llama_n_ubatch(s.ptr); })
        .def_prop_ro("n_seq_max",  [](LlamaContextW& s){ inferna::Use use(s); return llama_n_seq_max(s.ptr); })
        .def_prop_ro("n_rs_seq",   [](LlamaContextW& s){ inferna::Use use(s); return llama_n_rs_seq(s.ptr); })
        .def_prop_ro("pooling_type", [](LlamaContextW& s){
            inferna::Use use(s);
            return (int) llama_pooling_type(s.ptr);
        })
        .def("encode", [](LlamaContextW& s, LlamaBatchW& batch){
            inferna::Use use(s);
            inferna::BusyScope batch_busy(batch.busy, LlamaBatchW::kBusyMsg);
            batch.check_open();
            check_n_tokens(s.ptr, batch.count, true);
            int rc = process_batch(s, batch, LLAMA_PROCESS_TYPE_ENCODE);
            // A positive code is a failure too: 2 means the compute was aborted,
            // and the output buffer then holds whatever it held before.
            if (rc == 2) {
                PyErr_SetString(PyExc_InterruptedError, "encode aborted by abort_callback");
                throw nb::python_error();
            }
            if (rc != 0) throw std::runtime_error("encode failed with code " + std::to_string(rc));
        }, "batch"_a, "Run the encoder on a LlamaBatch. Raises ValueError for a batch larger than n_ubatch, "
           "or one with an invalid token id or seq_id.")
        .def("decode", [](LlamaContextW& s, LlamaBatchW& batch){
            inferna::Use use(s);
            inferna::BusyScope batch_busy(batch.busy, LlamaBatchW::kBusyMsg);
            batch.check_open();
            check_n_tokens(s.ptr, batch.count, false);
            int rc = process_batch(s, batch, LLAMA_PROCESS_TYPE_DECODE);
            s.n_tokens = batch.count;
            if (rc == 1) throw std::invalid_argument(
                "could not find a KV slot for the batch (try reducing the size "
                "of the batch or increase the context)");
            if (rc < 0) throw std::runtime_error("decode failed with code " + std::to_string(rc));
            return rc;
        }, "batch"_a, "Decode a LlamaBatch through llama_process. Raises ValueError, before decoding, for a "
           "batch larger than n_batch, an invalid token id, or a seq_id outside [0, n_seq_max).")
        .def("set_n_threads", [](LlamaContextW& s, int n, int nb){
            inferna::Use use(s);
            llama_set_n_threads(s.ptr, n, nb);
        })
        .def("n_threads", [](LlamaContextW& s){ inferna::Use use(s); return llama_n_threads(s.ptr); })
        .def("n_threads_batch", [](LlamaContextW& s){ inferna::Use use(s); return llama_n_threads_batch(s.ptr); })
        .def("set_embeddings_mode", [](LlamaContextW& s, bool e){
            inferna::Use use(s);
            llama_set_embeddings(s.ptr, e);
        })
        .def("process", [](LlamaContextW& s, int type, LlamaBatchExtW& batch){
            inferna::Use use(s);
            inferna::BusyScope batch_busy(batch.busy, LlamaBatchExtW::kBusyMsg);
            if (!batch.ptr) throw std::runtime_error("LlamaBatchExt has been closed");
            if (batch.rejected) throw std::invalid_argument("LlamaBatchExt holds a rejected entry; call clear()");
            // the batch is sized from, and reads the memory of, its own context
            if (nb::cast<LlamaContextW*>(batch.ctx_obj) != &s)
                throw std::invalid_argument("LlamaBatchExt belongs to a different LlamaContext");
            if (type != LLAMA_PROCESS_TYPE_ENCODE && type != LLAMA_PROCESS_TYPE_DECODE)
                throw std::invalid_argument("unknown process type " + std::to_string(type));
            llama_context* ctx = s.ptr;
            int rc;
            {
                nb::gil_scoped_release rel;
                rc = llama_process(ctx, (llama_process_type) type, batch.ptr);
            }
            if (rc == 1) throw std::invalid_argument(
                "could not find a KV slot for the batch (try reducing the size "
                "of the batch or increase the context)");
            if (rc == 2) {
                PyErr_SetString(PyExc_InterruptedError, "llama_process aborted by abort_callback");
                throw nb::python_error();
            }
            if (rc != 0) throw std::runtime_error("llama_process failed with code " + std::to_string(rc));
        }, "type"_a, "batch"_a, "Encode or decode a LlamaBatchExt (LLAMA_PROCESS_TYPE_*).")
        .def("set_causal_attn", [](LlamaContextW& s, bool c){
            inferna::Use use(s);
            llama_set_causal_attn(s.ptr, c);
        })
        .def("get_causal_attn", [](LlamaContextW& s){
            inferna::Use use(s);
            return llama_get_causal_attn(s.ptr);
        })
        .def("set_adapters_lora", [](LlamaContextW& s,
                                      const std::vector<LlamaAdapterLoraW*>& adapters,
                                      const std::vector<float>& scales){
            inferna::Use use(s);
            // Replaces the full set of LoRA adapters currently active on this
            // context. Pass empty lists to clear. The model owns each
            // adapter's lifetime (constructed via LlamaModel.lora_adapter_init);
            // the context only borrows references for as long as they remain
            // applied. Scales follow llama.cpp's convention (1.0 = full weight,
            // 0.0 = no contribution, negative = subtract).
            if (adapters.size() != scales.size()) {
                throw std::invalid_argument(
                    "set_adapters_lora: adapters and scales must be the same length");
            }
            std::vector<llama_adapter_lora*> ptrs;
            ptrs.reserve(adapters.size());
            for (auto* w : adapters) {
                if (w == nullptr || w->ptr == nullptr) {
                    throw std::invalid_argument(
                        "set_adapters_lora: adapter handle is null or freed");
                }
                // llama.cpp keeps the raw pointer; another model frees it on destruction.
                if (!w->model_obj.is(s.model_obj)) {
                    throw std::invalid_argument(
                        "set_adapters_lora: adapter was loaded for another model");
                }
                ptrs.push_back(w->ptr);
            }
            std::vector<float> scales_copy(scales);
            int rc = llama_set_adapters_lora(
                s.ptr,
                ptrs.empty() ? nullptr : ptrs.data(),
                ptrs.size(),
                scales_copy.empty() ? nullptr : scales_copy.data());
            if (rc != 0) {
                throw std::runtime_error(
                    "llama_set_adapters_lora failed: rc=" + std::to_string(rc));
            }
        }, "adapters"_a, "scales"_a,
           "Apply LoRA adapters to this context. Pass parallel lists of "
           "adapter handles and scales (typically 1.0). Replaces any "
           "previously applied set; pass empty lists to clear. Adapters "
           "must be constructed via LlamaModel.lora_adapter_init on the "
           "same model.")
        .def("install_cancel_callback", [](LlamaContextW& s){
            inferna::Use use(s);
            llama_set_abort_callback(s.ptr, _cancel_flag_callback, &s.cancel_flag);
        })
        .def_prop_rw("cancel",
            [](LlamaContextW& s){ return s.cancel_flag.load(); },
            [](LlamaContextW& s, bool v){ s.cancel_flag = v; })
        .def("synchronize", [](LlamaContextW& s){ inferna::Use use(s); llama_synchronize(s.ptr); })
        .def("get_state_size", [](LlamaContextW& s){ inferna::Use use(s); return llama_state_get_size(s.ptr); })
        .def("get_state_data", [](LlamaContextW& s){
            inferna::Use use(s);
            std::vector<uint8_t> buf(llama_state_get_size(s.ptr));
            size_t n;
            {
                nb::gil_scoped_release rel;
                n = llama_state_get_data(s.ptr, buf.data(), buf.size());
            }
            return nb::bytes(reinterpret_cast<const char*>(buf.data()), n);
        }, "Serialize the full context state (logits, embeddings, KV cache).")
        .def("set_state_data", [](LlamaContextW& s, nb::bytes data){
            inferna::Use use(s);
            size_t n;
            {
                nb::gil_scoped_release rel;
                n = llama_state_set_data(s.ptr, reinterpret_cast<const uint8_t*>(data.c_str()), data.size());
            }
            if (n == 0) throw std::invalid_argument("Failed to load state data");
            return n;
        }, "data"_a, "Restore state from get_state_data(). Returns the bytes read.")
        .def("save_state_file", [](LlamaContextW& s, const std::string& path, const std::vector<llama_token>& tokens){
            inferna::Use use(s);
            bool ok;
            {
                nb::gil_scoped_release rel;
                ok = llama_state_save_file(s.ptr, path.c_str(), tokens.data(), tokens.size());
            }
            if (!ok) throw std::runtime_error("llama_state_save_file failed for " + path);
        }, "path"_a, "tokens"_a,
           "Save the full state and the tokens that produced it to a session file.")
        .def("load_state_file", [](LlamaContextW& s, const std::string& path, std::optional<size_t> max_n_tokens){
            inferna::Use use(s);
            std::vector<llama_token> tokens(max_n_tokens ? *max_n_tokens : llama_n_ctx(s.ptr));
            size_t n = 0;
            bool ok;
            {
                nb::gil_scoped_release rel;
                ok = llama_state_load_file(s.ptr, path.c_str(), tokens.data(), tokens.size(), &n);
            }
            if (!ok) throw std::runtime_error("llama_state_load_file failed for " + path);
            tokens.resize(n);
            return tokens;
        }, "path"_a, "max_n_tokens"_a = nb::none(),
           "Load a session file; returns its tokens. max_n_tokens defaults to n_ctx.")
        .def("get_state_seq_size", [](LlamaContextW& s, int seq_id, uint32_t flags){
            inferna::Use use(s);
            s.check_seq(seq_id, true);
            return llama_state_seq_get_size_ext(s.ptr, seq_id, flags);
        }, "seq_id"_a, "flags"_a = 0)
        .def("get_state_seq_data", [](LlamaContextW& s, int seq_id, uint32_t flags){
            inferna::Use use(s);
            s.check_seq(seq_id, true);
            std::vector<uint8_t> buf(llama_state_seq_get_size_ext(s.ptr, seq_id, flags));
            size_t n;
            {
                nb::gil_scoped_release rel;
                n = llama_state_seq_get_data_ext(s.ptr, buf.data(), buf.size(), seq_id, flags);
            }
            return nb::bytes(reinterpret_cast<const char*>(buf.data()), n);
        }, "seq_id"_a, "flags"_a = 0,
           "Serialize one sequence's KV cache. flags: LLAMA_STATE_SEQ_FLAGS_*.")
        .def("set_state_seq_data", [](LlamaContextW& s, nb::bytes data, int dest_seq_id, uint32_t flags){
            inferna::Use use(s);
            s.check_seq(dest_seq_id, true);
            size_t n;
            {
                nb::gil_scoped_release rel;
                n = llama_state_seq_set_data_ext(s.ptr, reinterpret_cast<const uint8_t*>(data.c_str()),
                                                 data.size(), dest_seq_id, flags);
            }
            if (n == 0) throw std::invalid_argument("Failed to load sequence state data");
            return n;
        }, "data"_a, "dest_seq_id"_a, "flags"_a = 0,
           "Restore get_state_seq_data() into dest_seq_id. Returns the bytes read.")
        .def("save_state_seq_file", [](LlamaContextW& s, const std::string& path, int seq_id,
                                       const std::vector<llama_token>& tokens){
            inferna::Use use(s);
            s.check_seq(seq_id, true);
            size_t n;
            {
                nb::gil_scoped_release rel;
                n = llama_state_seq_save_file(s.ptr, path.c_str(), seq_id, tokens.data(), tokens.size());
            }
            if (n == 0) throw std::runtime_error("llama_state_seq_save_file failed for " + path);
            return n;
        }, "path"_a, "seq_id"_a, "tokens"_a,
           "Save one sequence's state and tokens to a file. Returns the bytes written.")
        .def("load_state_seq_file", [](LlamaContextW& s, const std::string& path, int dest_seq_id,
                                       std::optional<size_t> max_n_tokens){
            inferna::Use use(s);
            s.check_seq(dest_seq_id, true);
            std::vector<llama_token> tokens(max_n_tokens ? *max_n_tokens : llama_n_ctx(s.ptr));
            size_t n = 0, read;
            {
                nb::gil_scoped_release rel;
                read = llama_state_seq_load_file(s.ptr, path.c_str(), dest_seq_id,
                                                 tokens.data(), tokens.size(), &n);
            }
            if (read == 0) throw std::runtime_error("llama_state_seq_load_file failed for " + path);
            tokens.resize(n);
            return tokens;
        }, "path"_a, "dest_seq_id"_a, "max_n_tokens"_a = nb::none(),
           "Load a sequence file into dest_seq_id; returns its tokens.")
        .def("kv_cache_clear", [](LlamaContextW& s, bool clear_data){
            inferna::Use use(s);
            llama_memory_t mem = llama_get_memory(s.ptr);
            if (mem) llama_memory_clear(mem, clear_data);
        }, "clear_data"_a = true)
        .def("memory_seq_rm", [](LlamaContextW& s, int seq_id, int p0, int p1){
            inferna::Use use(s);
            s.check_seq(seq_id, true);
            llama_memory_t mem = llama_get_memory(s.ptr);
            return mem ? (bool) llama_memory_seq_rm(mem, seq_id, p0, p1) : false;
        })
        .def("memory_seq_cp", [](LlamaContextW& s, int src, int dst, int p0, int p1){
            inferna::Use use(s);
            s.check_seq(src);
            s.check_seq(dst);
            llama_memory_t mem = llama_get_memory(s.ptr);
            if (mem) llama_memory_seq_cp(mem, src, dst, p0, p1);
        })
        .def("memory_seq_keep", [](LlamaContextW& s, int seq_id){
            inferna::Use use(s);
            s.check_seq(seq_id);
            llama_memory_t mem = llama_get_memory(s.ptr);
            if (mem) llama_memory_seq_keep(mem, seq_id);
        })
        .def("memory_seq_add", [](LlamaContextW& s, int seq_id, int p0, int p1, int delta){
            inferna::Use use(s);
            s.check_seq(seq_id);
            check_positions_shiftable(s);
            llama_memory_t mem = llama_get_memory(s.ptr);
            if (mem) llama_memory_seq_add(mem, seq_id, p0, p1, delta);
        })
        .def("memory_seq_pos_min", [](LlamaContextW& s, int seq_id){
            inferna::Use use(s);
            s.check_seq(seq_id);
            llama_memory_t mem = llama_get_memory(s.ptr);
            return mem ? llama_memory_seq_pos_min(mem, seq_id) : -1;
        })
        .def("memory_seq_pos_max", [](LlamaContextW& s, int seq_id){
            inferna::Use use(s);
            s.check_seq(seq_id);
            llama_memory_t mem = llama_get_memory(s.ptr);
            return mem ? llama_memory_seq_pos_max(mem, seq_id) : -1;
        })
        .def("memory_seq_div", [](LlamaContextW& s, int seq_id, int p0, int p1, int d){
            inferna::Use use(s);
            s.check_seq(seq_id);
            check_positions_shiftable(s);
            if (d < 1) throw std::invalid_argument("d must be >= 1");
            llama_memory_t mem = llama_get_memory(s.ptr);
            if (mem) llama_memory_seq_div(mem, seq_id, p0, p1, d);
        }, "seq_id"_a, "p0"_a, "p1"_a, "d"_a,
           "Integer-divide the positions of seq_id in [p0, p1) by d (self-extend).")
        .def("memory_can_shift", [](LlamaContextW& s){
            inferna::Use use(s);
            llama_memory_t mem = llama_get_memory(s.ptr);
            return mem ? llama_memory_can_shift(mem) : false;
        }, "Whether the memory supports position shifting (memory_seq_add / _div).")
        .def("set_adapter_cvec", [](LlamaContextW& s, std::optional<std::vector<float>> data,
                                    int n_embd, int il_start, int il_end){
            inferna::Use use(s);
            int rc = data
                ? llama_set_adapter_cvec(s.ptr, data->data(), data->size(), n_embd, il_start, il_end)
                : llama_set_adapter_cvec(s.ptr, nullptr, 0, n_embd, il_start, il_end);
            if (rc != 0) throw std::invalid_argument(
                "llama_set_adapter_cvec failed (rc=" + std::to_string(rc) +
                "); data must hold n_embd floats per layer, starting at layer 1");
        }, "data"_a.none(), "n_embd"_a, "il_start"_a, "il_end"_a,
           "Apply a control vector to layers [il_start, il_end], or clear it with data=None. "
           "data is n_embd x n_layer floats starting at layer 1.")
        .def("set_sampler", [](nb::object self_obj, int seq_id, nb::object sampler){
            LlamaContextW& s = nb::cast<LlamaContextW&>(self_obj);
            inferna::Use use(s);
            nb::object key = nb::int_(seq_id);
            if (!sampler.is_none() && s.backend_samplers.contains(key) &&
                s.backend_samplers[key].is(sampler)) return true;
            bool ok;
            LlamaSamplerW* smpl = nullptr;
            if (!sampler.is_none()) {
                smpl = &check_backend_sampler(sampler, seq_id, llama_n_seq_max(s.ptr));
                if (llama_sampler_chain_n(smpl->ptr) > 0) smpl->bound_ctx = s.serial;
                ok = llama_set_sampler(s.ptr, seq_id, smpl->ptr);
            } else {
                ok = llama_set_sampler(s.ptr, seq_id, nullptr);
            }
            // llama.cpp replaces or drops the previous chain for seq_id either way
            if (s.backend_samplers.contains(key)) {
                nb::cast<LlamaSamplerW&>(s.backend_samplers[key]).attached = false;
                PyDict_DelItem(s.backend_samplers.ptr(), key.ptr());
            }
            if (smpl && ok) {
                smpl->attached = true;
                s.backend_samplers[key] = sampler;
            }
            return ok;
        }, "seq_id"_a, "sampler"_a.none(),
           "Attach a sampler chain to seq_id for backend sampling [EXPERIMENTAL], or "
           "detach with None. Attaching binds the chain to this context for life: it "
           "cannot be attached again, used with another context, or modified. Use "
           "sampler.clone() for a fresh chain. Returns False if llama.cpp could not "
           "offload the chain.")
        .def_prop_ro("backend_samplers", [](LlamaContextW& s){
            inferna::BusyScope busy(s.busy, LlamaContextW::kBusyMsg);
            return nb::steal<nb::dict>(PyDict_Copy(s.backend_samplers.ptr()));
        },
           "Chains attached for backend sampling, keyed by seq_id.")
        .def("sampled_token_ith", [](LlamaContextW& s, int i) -> inferna::OptTyped<int> {
            inferna::Use use(s);
            llama_token t = llama_get_sampled_token_ith(s.ptr, i);
            if (t == LLAMA_TOKEN_NULL) return nb::none();
            return nb::int_(t);
        }, "Backend-sampled token for output i, or None.")
        .def("sampled_probs_ith", [](LlamaContextW& s, int i) -> inferna::OptTyped<std::vector<float>> {
            inferna::Use use(s);
            const float* d = llama_get_sampled_probs_ith(s.ptr, i);
            uint32_t n = llama_get_sampled_probs_count_ith(s.ptr, i);
            if (!d || !n) return nb::none();
            return nb::cast(std::vector<float>(d, d + n));
        }, "Backend probabilities for output i, aligned with sampled_candidates_ith().")
        .def("sampled_logits_ith", [](LlamaContextW& s, int i) -> inferna::OptTyped<std::vector<float>> {
            inferna::Use use(s);
            const float* d = llama_get_sampled_logits_ith(s.ptr, i);
            uint32_t n = llama_get_sampled_logits_count_ith(s.ptr, i);
            if (!d || !n) return nb::none();
            return nb::cast(std::vector<float>(d, d + n));
        }, "Backend logits for output i, aligned with sampled_candidates_ith().")
        .def("sampled_candidates_ith", [](LlamaContextW& s, int i) -> inferna::OptTyped<std::vector<int>> {
            inferna::Use use(s);
            const llama_token* d = llama_get_sampled_candidates_ith(s.ptr, i);
            uint32_t n = llama_get_sampled_candidates_count_ith(s.ptr, i);
            if (!d || !n) return nb::none();
            return nb::cast(std::vector<llama_token>(d, d + n));
        }, "Vocab token ids indexing sampled_probs_ith() / sampled_logits_ith().")
        .def("opt_init", [](LlamaContextW& s, float learning_rate, float weight_decay,
                            const std::string& optimizer, uint32_t n_ctx_train, nb::object param_filter){
            inferna::Use use(s);
            if (s.opt_status) throw std::runtime_error("opt_init was already called on this context");
            // quantized weights overflow the backward graph (GGML_ASSERT in
            // ggml_graph_add_node); upstream supports finetuning F32 models only
            int ftype = llama_model_ftype(llama_get_model(s.ptr)) & ~LLAMA_FTYPE_GUESSED;
            if (ftype != LLAMA_FTYPE_ALL_F32) throw std::invalid_argument(
                std::string("training needs an F32 model; this one is ") +
                llama_ftype_name((llama_ftype) ftype));
            if (s.type_k != GGML_TYPE_F32 || s.type_v != GGML_TYPE_F32) throw std::invalid_argument(
                "training needs an F32 KV cache: set type_k = type_v = GGML_TYPE_F32");
            ggml_opt_optimizer_type type;
            if (optimizer == "adamw") type = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
            else if (optimizer == "sgd") type = GGML_OPT_OPTIMIZER_TYPE_SGD;
            else throw std::invalid_argument("optimizer must be 'adamw' or 'sgd'");
            uint32_t n_train = n_ctx_train ? n_ctx_train : llama_n_ctx(s.ptr);
            uint32_t n_batch = std::min(llama_n_batch(s.ptr), n_train);
            uint32_t n_ubatch = std::min(llama_n_ubatch(s.ptr), n_batch);
            if (n_train % n_batch || n_batch % n_ubatch) throw std::invalid_argument(
                "n_ctx_train (" + std::to_string(n_train) + ") must be a multiple of n_batch (" +
                std::to_string(n_batch) + "), and n_batch of n_ubatch (" + std::to_string(n_ubatch) + ")");
            s.opt.lr = learning_rate;
            s.opt.wd = weight_decay;
            OptParamFilter filter{param_filter, type, {}};
            llama_opt_params lp{};
            lp.n_ctx_train = n_ctx_train;
            lp.param_filter = param_filter_cb;
            lp.param_filter_ud = &filter;
            lp.get_opt_pars = opt_pars_cb;
            lp.get_opt_pars_ud = &s.opt;
            lp.optimizer_type = type;
            s.opt_status = 2;
            llama_opt_init(s.ptr, const_cast<llama_model*>(llama_get_model(s.ptr)), lp);
            if (PyErr_Occurred()) throw nb::python_error();
            if (!filter.error.empty()) throw std::invalid_argument(filter.error);
            s.opt_status = 1;
        }, "learning_rate"_a = 1e-5f, "weight_decay"_a = 0.0f, "optimizer"_a = "adamw",
           "n_ctx_train"_a = 0, "param_filter"_a = nb::none(),
           "Prepare this context for training. param_filter(name) -> bool selects "
           "trainable tensors among the F32 ones (default: all). Needs an F32 model and "
           "an F32 KV cache, and a device that can run the optimizer step on the weights; "
           "AdamW also needs every trained weight on the model's first device. "
           "Sets the model's n_ctx_train to n_ctx_train, or to n_ctx when 0.")
        .def("opt_epoch", [](LlamaContextW& s, const std::vector<llama_token>& tokens, float val_split,
                             std::optional<int64_t> stride, std::optional<float> learning_rate){
            inferna::Use use(s);
            if (s.opt_status == 0) throw std::runtime_error("call opt_init first");
            if (s.opt_status == 2) throw std::runtime_error("opt_init failed; this context cannot train");
            if (!(val_split >= 0.0f && val_split < 1.0f)) throw std::invalid_argument("val_split must be in [0, 1)");
            const int64_t n_ctx = llama_n_ctx(s.ptr);
            const int64_t step = stride ? *stride : std::max<int64_t>(n_ctx / 2, 1);
            if (step < 1) throw std::invalid_argument("stride must be >= 1");
            const int64_t n_tok = (int64_t) tokens.size();
            const int64_t ndata = n_tok > n_ctx ? (n_tok - n_ctx - 1) / step : 0;
            if (ndata < 1) throw std::invalid_argument(
                "need at least n_ctx + stride + 1 = " + std::to_string(n_ctx + step + 1) + " tokens");
            int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(s.ptr)));
            for (llama_token t : tokens)
                if (t < 0 || t >= n_vocab) throw std::invalid_argument(
                    "token " + std::to_string(t) + " is outside the vocabulary");
            if (learning_rate) s.opt.lr = *learning_rate;

            struct Owned {
                ggml_opt_dataset_t data; ggml_opt_result_t train, eval;
                ~Owned() { ggml_opt_result_free(eval); ggml_opt_result_free(train); ggml_opt_dataset_free(data); }
            } o{ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, n_ctx, n_ctx, ndata, 1),
                ggml_opt_result_init(), ggml_opt_result_init()};
            // same layout as llama.cpp's common_opt_dataset_init: labels are inputs shifted by one
            auto* in = (llama_token*) ggml_opt_dataset_data(o.data)->data;
            auto* lab = (llama_token*) ggml_opt_dataset_labels(o.data)->data;
            for (int64_t i = 0; i < ndata; ++i) {
                std::memcpy(in + i * n_ctx, tokens.data() + i * step, n_ctx * sizeof(llama_token));
                std::memcpy(lab + i * n_ctx, tokens.data() + i * step + 1, n_ctx * sizeof(llama_token));
            }
            const int64_t split = (int64_t) (ndata * (1.0f - val_split));
            if (split < 1) throw std::invalid_argument(
                std::to_string(ndata) + " window(s) of n_ctx=" + std::to_string(n_ctx) +
                " tokens leave none for training at val_split=" + std::to_string(val_split) +
                "; pass more tokens or a smaller val_split");
            {
                nb::gil_scoped_release rel;
                llama_opt_epoch(s.ptr, o.data, o.train, o.eval, split, nullptr, nullptr);
            }
            auto summary = [](ggml_opt_result_t r) -> nb::object {
                int64_t n = 0;
                ggml_opt_result_ndata(r, &n);
                nb::dict d;
                d["n_tokens"] = n;
                double loss = 0, unc = 0, acc = 0;
                ggml_opt_result_loss(r, &loss, &unc);
                d["loss"] = n ? nb::cast(loss) : nb::none();
                ggml_opt_result_accuracy(r, &acc, &unc);
                d["accuracy"] = n ? nb::cast(acc) : nb::none();
                return d;
            };
            nb::dict out;
            out["train"] = summary(o.train);
            out["eval"] = summary(o.eval);
            return out;
        }, "tokens"_a, "val_split"_a = 0.05f, "stride"_a = nb::none(), "learning_rate"_a = nb::none(),
           "Run one training epoch over windows of n_ctx tokens taken every stride tokens "
           "(default n_ctx / 2); the last val_split of windows are evaluated only. Returns "
           "{'train': {...}, 'eval': {...}}, each with n_tokens (predictions scored), loss and accuracy.")
        .def("get_logits", [](LlamaContextW& s){
            inferna::Use use(s);
            LlamaModelW& model = nb::cast<LlamaModelW&>(s.model_obj);
            int n = llama_vocab_n_tokens(llama_model_get_vocab(model.ptr));
            float* logits = llama_get_logits(s.ptr);
            if (!logits) throw std::invalid_argument("no logits available");
            return inferna::owned_memview(logits, {(size_t) n});
        })
        .def("get_logits_ith", [](LlamaContextW& s, int i){
            inferna::Use use(s);
            LlamaModelW& model = nb::cast<LlamaModelW&>(s.model_obj);
            int n = llama_vocab_n_tokens(llama_model_get_vocab(model.ptr));
            float* logits = llama_get_logits_ith(s.ptr, i);
            if (!logits) throw std::invalid_argument(std::to_string(i) + " is an invalid id");
            return inferna::owned_memview(logits, {(size_t) n});
        })
        .def("get_embeddings", [](LlamaContextW& s){
            inferna::Use use(s);
            LlamaModelW& model = nb::cast<LlamaModelW&>(s.model_obj);
            int n_embd = llama_model_n_embd_out(model.ptr);
            float* e = llama_get_embeddings(s.ptr);
            if (!e) throw std::invalid_argument("no embeddings available");
            return inferna::owned_memview(e, {(size_t) n_embd});
        })
        .def("get_embeddings_ith", [](LlamaContextW& s, int i){
            inferna::Use use(s);
            LlamaModelW& model = nb::cast<LlamaModelW&>(s.model_obj);
            int n_embd = llama_model_n_embd_out(model.ptr);
            float* e = llama_get_embeddings_ith(s.ptr, i);
            if (!e) throw std::invalid_argument(std::to_string(i) + " is an invalid id");
            return inferna::owned_memview(e, {(size_t) n_embd});
        })
        .def("get_embeddings_seq", [](LlamaContextW& s, int seq_id) -> inferna::OptTyped<nb::memoryview> {
            inferna::Use use(s);
            float* e = llama_get_embeddings_seq(s.ptr, seq_id);
            if (!e) return nb::none();
            LlamaModelW& model = nb::cast<LlamaModelW&>(s.model_obj);
            // the effective pooling type: params may say UNSPECIFIED (model default)
            int n = llama_pooling_type(s.ptr) == LLAMA_POOLING_TYPE_RANK
                ? (int) llama_model_n_cls_out(model.ptr) : llama_model_n_embd_out(model.ptr);
            return inferna::owned_memview(e, {(size_t) n});
        }, "seq_id"_a,
           "Pooled embedding for seq_id, or None when pooling_type is NONE. With "
           "RANK pooling, returns the n_cls_out classifier scores.")
        .def("get_perf_data", [](LlamaContextW& s){
            inferna::Use use(s);
            llama_perf_context_data d = llama_perf_context(s.ptr);
            nb::dict out;
            out["t_start_ms"]  = d.t_start_ms;
            out["t_load_ms"]   = d.t_load_ms;
            out["t_p_eval_ms"] = d.t_p_eval_ms;
            out["t_eval_ms"]   = d.t_eval_ms;
            out["n_p_eval"]    = d.n_p_eval;
            out["n_eval"]      = d.n_eval;
            out["n_reused"]    = d.n_reused;
            out["n_reallocs_same"] = d.n_reallocs_same;
            out["n_reallocs_diff"] = d.n_reallocs_diff;
            return out;
        })
        .def("print_perf_data", [](LlamaContextW& s){ inferna::Use use(s); llama_perf_context_print(s.ptr); })
        .def("reset_perf_data", [](LlamaContextW& s){ inferna::Use use(s); llama_perf_context_reset(s.ptr); });

    // -------------------------------------------------------------------------
    // LlamaSampler
    // -------------------------------------------------------------------------
    nb::class_<LlamaSamplerW>(m, "LlamaSampler",
        "A chained sampler: build with add_top_k / add_top_p / add_temp / add_dist "
        "/ etc., then sample(ctx, idx) to draw a token from a context's logits.")
        .def("__init__",
             [](LlamaSamplerW* self, std::optional<LlamaSamplerChainParamsW*> params) {
                 new (self) LlamaSamplerW(params);
             },
             "params"_a = nb::none())
        .def("name", [](LlamaSamplerW& s){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            return std::string(llama_sampler_name(s.ptr));
        })
        .def("accept", [](LlamaSamplerW& s, int t){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            llama_sampler_accept(s.ptr, t);
            if (PyErr_Occurred()) throw nb::python_error();
        })
        .def("reset",  [](LlamaSamplerW& s){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            llama_sampler_reset(s.ptr);
            if (PyErr_Occurred()) throw nb::python_error();
        })
        .def("__len__", [](LlamaSamplerW& s){ inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg); return s.is_chain() ? llama_sampler_chain_n(s.ptr) : 0; },
             "Number of chain links.")
        .def("chain_get", [](nb::object self_obj, int i){
            LlamaSamplerW& s = nb::cast<LlamaSamplerW&>(self_obj);
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            if (!s.is_chain()) throw std::invalid_argument("sampler is not a chain");
            int n = llama_sampler_chain_n(s.ptr);
            if (i < 0) i += n;
            if (i < 0 || i >= n) throw nb::index_error(
                ("chain index out of range (chain has " + std::to_string(n) + " links)").c_str());
            auto* w = new LlamaSamplerW{};
            w->ptr = llama_sampler_chain_get(s.ptr, i);
            w->owner = false;  // the chain frees it
            w->parent = self_obj;
            s.n_views++;
            return inferna::own(w);
        }, "i"_a, "Link i as a view owned by this chain.")
        .def("chain_remove", [](LlamaSamplerW& s, int i){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            check_modifiable_chain(s);
            // A view holds a raw link pointer that the removed link's new owner may free.
            if (s.n_views > 0) throw std::runtime_error(
                "chain_remove: delete the views returned by chain_get() first");
            int n = llama_sampler_chain_n(s.ptr);
            if (i < 0) i += n;
            if (i < 0 || i >= n) throw nb::index_error(
                ("chain index out of range (chain has " + std::to_string(n) + " links)").c_str());
            auto* w = new LlamaSamplerW{};
            w->ptr = llama_sampler_chain_remove(s.ptr, i);
            w->owner = true;  // ownership moves out of the chain
            w->keepalive = s.keepalive;
            return inferna::own(w);
        }, "i"_a, "Detach link i and return it; the caller now owns it.")
        .def("copy_state_from", [](LlamaSamplerW& s, LlamaSamplerW& src){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            inferna::BusyScope src_busy(sampler_busy(src), LlamaSamplerW::kBusyMsg);
            if (!s.ptr || !src.ptr) throw std::invalid_argument("sampler has been freed");
            if (!same_sampler_shape(src.ptr, s.ptr)) throw std::invalid_argument(
                "samplers differ in type or chain links; copy_state_from needs a clone of the same chain");
            llama_sampler_copy(src.ptr, s.ptr);
            if (PyErr_Occurred()) throw nb::python_error();
        }, "src"_a, "Copy src's state (RNG, penalty history, ...) into this sampler.")
        .def("add_custom", [](LlamaSamplerW& s, nb::object obj){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, make_py_sampler(obj), "custom");
        }, "sampler"_a,
           "Add a Python sampler: an object with apply(ids, logits, probs) -> index | None "
           "and optional name, accept(token), reset(), clone(). The three arguments are "
           "stdlib arrays ('i', 'f', 'f') copied from the candidates; changes to logits "
           "and probs are copied back. Returning an index selects that candidate.")
        .def("add_grammar_lazy_patterns", [](LlamaSamplerW& s, nb::object vocab_obj,
                const std::string& grammar_str, const std::string& grammar_root,
                const std::vector<std::string>& trigger_patterns,
                const std::vector<llama_token>& trigger_tokens){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            LlamaVocabW& vocab = nb::cast<LlamaVocabW&>(vocab_obj);
            std::vector<const char*> pats;
            for (auto& t : trigger_patterns) pats.push_back(t.c_str());
            chain_add_checked(s, llama_sampler_init_grammar_lazy_patterns(
                vocab.ptr, grammar_str.c_str(), grammar_root.c_str(),
                pats.data(), pats.size(), trigger_tokens.data(), trigger_tokens.size()),
                "grammar_lazy_patterns");
            s.keepalive.push_back(vocab_obj);
        }, "vocab"_a, "grammar_str"_a, "grammar_root"_a,
           "trigger_patterns"_a = std::vector<std::string>{}, "trigger_tokens"_a = std::vector<llama_token>{},
           "Grammar that activates on the first match of a trigger pattern or token.")
        .def("clone",  [](LlamaSamplerW& s){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            auto* w = new LlamaSamplerW{};
            w->ptr = llama_sampler_clone(s.ptr);
            w->owner = true;
            w->keepalive = s.keepalive;
            if (PyErr_Occurred()) { delete w; throw nb::python_error(); }
            return inferna::own(w);
        }, "Copy of this sampler with its state. A clone is never bound to a context.")
        .def("get_seed", [](LlamaSamplerW& s){ inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg); return llama_sampler_get_seed(s.ptr); })
        .def("add_greedy", [](LlamaSamplerW& s){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_greedy(), "greedy");
        })
        .def("add_dist", [](LlamaSamplerW& s, uint32_t seed){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_dist(seed), "dist");
        })
        .def("add_top_k", [](LlamaSamplerW& s, int32_t k){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_top_k(k), "top_k");
        })
        .def("add_top_p", [](LlamaSamplerW& s, float p, size_t mk){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_top_p(p, mk), "top_p");
        })
        .def("add_min_p", [](LlamaSamplerW& s, float p, size_t mk){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_min_p(p, mk), "min_p");
        })
        .def("add_typical", [](LlamaSamplerW& s, float p, size_t mk){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_typical(p, mk), "typical");
        })
        .def("add_temp", [](LlamaSamplerW& s, float t){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_temp(t), "temp");
        })
        .def("add_temp_ext", [](LlamaSamplerW& s, float t, float d, float e){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_temp_ext(t, d, e), "temp_ext");
        })
        .def("add_xtc", [](LlamaSamplerW& s, float p, float t, size_t mk, uint32_t seed){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_xtc(p, t, mk, seed), "xtc");
        })
        .def("add_mirostat", [](LlamaSamplerW& s, int n_vocab, uint32_t seed,
                                  float tau, float eta, int m){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_mirostat(n_vocab, seed, tau, eta, m), "mirostat");
        })
        .def("add_mirostat_v2", [](LlamaSamplerW& s, uint32_t seed, float tau, float eta){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_mirostat_v2(seed, tau, eta), "mirostat_v2");
        })
        .def("add_grammar", [](LlamaSamplerW& s, nb::object vocab_obj,
                                 const std::string& grammar_str, const std::string& grammar_root){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            LlamaVocabW& vocab = nb::cast<LlamaVocabW&>(vocab_obj);
            llama_sampler* g = llama_sampler_init_grammar(vocab.ptr, grammar_str.c_str(), grammar_root.c_str());
            if (!g) throw std::invalid_argument("invalid grammar, or no rule named '" + grammar_root + "'");
            chain_add_checked(s, g, "grammar");
            s.keepalive.push_back(vocab_obj);
        })
        // n_vocab is only consulted by the GPU-offloaded sampling path, but it
        // must still be the real vocabulary size there, so it is required
        // rather than defaulted (matching add_mirostat / add_logit_bias).
        .def("add_penalties", [](LlamaSamplerW& s, int n_vocab, int last_n, float repeat,
                                  float freq, float present){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s,
                llama_sampler_init_penalties(n_vocab, last_n, repeat, freq, present),
                "penalties");
        }, "n_vocab"_a, "penalty_last_n"_a, "penalty_repeat"_a, "penalty_freq"_a, "penalty_present"_a)
        .def("add_logit_bias", [](LlamaSamplerW& s, int n_vocab, nb::list biases){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            std::vector<llama_logit_bias> arr;
            arr.reserve(biases.size());
            for (auto h : biases) {
                nb::tuple t = nb::cast<nb::tuple>(h);
                llama_logit_bias b{};
                b.token = nb::cast<int>(t[0]);
                b.bias  = nb::cast<float>(t[1]);
                arr.push_back(b);
            }
            chain_add_checked(s,
                llama_sampler_init_logit_bias(n_vocab, (int) arr.size(),
                                                arr.empty() ? nullptr : arr.data()),
                "logit_bias");
        })
        .def("add_infill", [](LlamaSamplerW& s, nb::object vocab_obj){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_infill(nb::cast<LlamaVocabW&>(vocab_obj).ptr), "infill");
            s.keepalive.push_back(vocab_obj);
        })
        .def("add_suppress_tokens", [](LlamaSamplerW& s, LlamaVocabW& vocab){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            int32_t n = 0;
            const llama_token* toks = llama_vocab_get_suppress_tokens(vocab.ptr, &n);
            if (!toks || n <= 0) return;
            std::vector<llama_logit_bias> bias((size_t) n);
            for (int32_t i = 0; i < n; ++i) bias[i] = { toks[i], -INFINITY };
            chain_add_checked(s,
                llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab.ptr), n, bias.data()),
                "suppress_tokens");
        }, "vocab"_a,
           "Bias the model's suppress tokens (tokenizer.ggml.suppress_tokens) to -inf, as upstream "
           "common_sampler does. Adds no link when the model declares none.")
        .def("add_top_n_sigma", [](LlamaSamplerW& s, float n){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_top_n_sigma(n), "top_n_sigma");
        }, "n"_a)
        .def("add_dry", [](LlamaSamplerW& s, nb::object vocab_obj,
                           float dry_multiplier, float dry_base, int32_t dry_allowed_length,
                           int32_t dry_penalty_last_n, nb::list seq_breakers){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            // init_dry copies the breaker strings internally, so the temporaries
            // below only need to outlive the call.
            LlamaVocabW& vocab = nb::cast<LlamaVocabW&>(vocab_obj);
            std::vector<std::string> breakers_owned;
            breakers_owned.reserve(seq_breakers.size());
            for (auto h : seq_breakers) breakers_owned.push_back(nb::cast<std::string>(h));
            std::vector<const char*> breakers_c;
            breakers_c.reserve(breakers_owned.size());
            for (auto& b : breakers_owned) breakers_c.push_back(b.c_str());
            chain_add_checked(s,
                llama_sampler_init_dry(vocab.ptr, dry_multiplier, dry_base,
                                       dry_allowed_length, dry_penalty_last_n,
                                       breakers_c.empty() ? nullptr : breakers_c.data(),
                                       breakers_c.size()),
                "dry");
            s.keepalive.push_back(vocab_obj);
        }, "vocab"_a, "dry_multiplier"_a, "dry_base"_a,
           "dry_allowed_length"_a, "dry_penalty_last_n"_a, "seq_breakers"_a)
        .def("add_adaptive_p", [](LlamaSamplerW& s, float target, float decay, uint32_t seed){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            chain_add_checked(s, llama_sampler_init_adaptive_p(target, decay, seed), "adaptive_p");
        }, "target"_a, "decay"_a, "seed"_a)
        .def("sample", [](LlamaSamplerW& s, LlamaContextW& ctx, int idx){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            if (!s.ptr) throw std::runtime_error("Sampler is closed");
            inferna::Use use(ctx);
            // a bound chain skips its backend links on the CPU, so it would
            // silently sample wrong on any other context
            if (s.bound_ctx && s.bound_ctx != ctx.serial) throw std::invalid_argument(
                "chain is bound to another context for backend sampling; "
                "use sampler.clone() with this context");
            llama_token tok = LLAMA_TOKEN_NULL;
            int rc;
            {
                nb::gil_scoped_release rel;
                rc = sampler_sample_checked(s.ptr, ctx.ptr, idx, s.cur, tok);
            }
            if (PyErr_Occurred()) throw nb::python_error();
            if (rc == SAMPLE_NO_LOGITS) throw std::invalid_argument(
                "no logits for output " + std::to_string(idx) +
                ": index out of range, or its batch.logits flag was not set");
            if (rc == SAMPLE_NONE_SELECTED) throw std::invalid_argument(
                "sampler chain selected no token: end it with a selecting sampler "
                "(greedy, dist, mirostat, mirostat_v2 or adaptive_p) and add no "
                "filters after it");
            return tok;
        }, "ctx"_a, "idx"_a,
           "Sample and accept a token from the idx-th output of the last decode. "
           "Equivalent to llama_sampler_sample, which aborts the process where "
           "this raises ValueError.")
        .def("_sample_upstream", [](LlamaSamplerW& s, LlamaContextW& ctx, int idx){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            // Test use only: the reference sample() must match. Aborts where sample() raises.
            inferna::Use use(ctx);
            nb::gil_scoped_release rel;
            return llama_sampler_sample(s.ptr, ctx.ptr, idx);
        })
        .def("get_perf_data", [](LlamaSamplerW& s){
            inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg);
            llama_perf_sampler_data d = llama_perf_sampler(s.ptr);
            nb::dict out;
            out["t_sample_ms"] = d.t_sample_ms;
            out["n_sample"]    = d.n_sample;
            return out;
        })
        .def("print_perf_data", [](LlamaSamplerW& s){ inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg); llama_perf_sampler_print(s.ptr); })
        .def("reset_perf_data", [](LlamaSamplerW& s){ inferna::BusyScope busy(sampler_busy(s), LlamaSamplerW::kBusyMsg); llama_perf_sampler_reset(s.ptr); });

    // -------------------------------------------------------------------------
    // Module-level functions
    // -------------------------------------------------------------------------
    m.def("disable_logging", [](){
        llama_log_set(_llama_no_log_cb, nullptr);
        g_log_cb.set(nb::object());
    }, "Silence all llama.cpp / ggml log output by installing a no-op callback.");
    // A callback left installed at exit would keep everything its globals
    // reference alive past interpreter shutdown.
    nb::module_::import_("atexit").attr("register")(nb::cpp_function([](){
        if (g_log_cb.get().is_valid()) llama_log_set(nullptr, nullptr);
        g_log_cb.set(nb::object());
    }));
    m.def("get_log_callback", []() -> inferna::OptTyped<nb::callable> {
        ggml_log_callback cb = nullptr;
        void* ud = nullptr;
        llama_log_get(&cb, &ud);
        nb::object py = g_log_cb.get();
        if (cb == _llama_log_cb && py.is_valid()) return py;
        return nb::none();
    }, "The callable installed by set_log_callback, or None when llama.cpp logs to "
       "stderr or logging is disabled.");
    m.def("set_log_callback", [](nb::object cb){
        g_log_cb.set(cb);
        if (cb.is_none()) llama_log_set(nullptr, nullptr);
        else              llama_log_set(_llama_log_cb, nullptr);
    }, "cb"_a.none(),
       "Install a Python log callback (level: int, text: str) -> None. "
       "Pass None to restore the default stderr logger.");

    m.def("chat_builtin_templates", [](){
        int32_t n = llama_chat_builtin_templates(nullptr, 0);
        std::vector<const char*> tmpls(n);
        llama_chat_builtin_templates(tmpls.data(), tmpls.size());
        std::vector<std::string> out;
        out.reserve(n);
        for (const char* t : tmpls) out.emplace_back(t);
        return out;
    }, "Return the list of built-in chat-template names recognized by llama.cpp.");

    m.def("ggml_version", [](){ return std::string(ggml_version()); },
          "ggml version string of the linked library.");
    m.def("ggml_commit",  [](){ return std::string(ggml_commit()); },
          "ggml git commit hash of the linked library.");
    m.def("ggml_time_us", [](){ return ggml_time_us(); },
          "Monotonic time in microseconds (ggml's clock).");

    m.def("ggml_backend_load_all", [](){
        inferna::load_all_backends();
    }, "Load all available ggml backends (Metal, CUDA, Vulkan, BLAS, ...) into the registry.");

    m.def("ggml_backend_unload", [](const std::string& name){
        nb::ft_lock_guard g(inferna::registry_mutex());
        size_t n = ggml_backend_reg_count();
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_reg_t reg = ggml_backend_reg_get(i);
            if (name == ggml_backend_reg_name(reg)) {
                ggml_backend_unload(reg);
                return;
            }
        }
        throw std::invalid_argument("backend '" + name + "' not found in registry");
    }, "Unload a registered ggml backend by name. Raises if the name is unknown.");

    m.def("ggml_backend_reg_count", [](){ return ggml_backend_reg_count(); },
          "Number of ggml backends currently registered.");
    m.def("ggml_backend_reg_names", [](){
        size_t n = ggml_backend_reg_count();
        std::vector<std::string> out;
        for (size_t i = 0; i < n; ++i)
            out.emplace_back(ggml_backend_reg_name(ggml_backend_reg_get(i)));
        return out;
    }, "List the names of all registered ggml backends.");
    m.def("ggml_backend_dev_count", [](){ return ggml_backend_dev_count(); },
          "Number of ggml compute devices (across all loaded backends).");
    m.def("ggml_backend_dev_info", [](){
        size_t n = ggml_backend_dev_count();
        nb::list out;
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            nb::dict info;
            info["name"]        = std::string(ggml_backend_dev_name(d));
            info["description"] = std::string(ggml_backend_dev_description(d));
            // Type name `ggml_backend_dev_type` collides with the same-named
            // function on this version of ggml.h — use auto to disambiguate.
            auto t = ggml_backend_dev_type(d);
            const char* tname = "unknown";
            switch (t) {
                case GGML_BACKEND_DEVICE_TYPE_CPU:   tname = "CPU"; break;
                case GGML_BACKEND_DEVICE_TYPE_GPU:   tname = "GPU"; break;
                case GGML_BACKEND_DEVICE_TYPE_IGPU:  tname = "iGPU"; break;
                case GGML_BACKEND_DEVICE_TYPE_ACCEL: tname = "ACCEL"; break;
                default: break;
            }
            info["type"] = std::string(tname);
            size_t free_mem = 0, total_mem = 0;
            ggml_backend_dev_memory(d, &free_mem, &total_mem);
            info["memory_free"]  = free_mem;
            info["memory_total"] = total_mem;
            out.append(info);
        }
        return out;
    }, "List per-device dicts {name, description, type, memory_free, memory_total} for every registered ggml device; memory is in bytes, as the backend reports it.");

    m.def("llama_backend_init", [](){
        nb::ft_lock_guard g(inferna::registry_mutex());
        llama_backend_init();
    },
          "Initialize the llama.cpp global backend state. Idempotent.");
    m.def("llama_backend_free", [](){
        nb::ft_lock_guard g(inferna::registry_mutex());
        llama_backend_free();
    },
          "Release llama.cpp global backend state. Call at process shutdown.");
    m.def("llama_numa_init", [](int strategy){
        nb::ft_lock_guard g(inferna::registry_mutex());
        llama_numa_init((ggml_numa_strategy) strategy);
    }, "Initialize NUMA support with the given GGML_NUMA_STRATEGY_* value.");
    m.def("llama_time_us", [](){ return llama_time_us(); },
          "Monotonic time in microseconds (llama.cpp's clock).");
    m.def("llama_max_devices", [](){ return llama_max_devices(); },
          "Maximum number of compute devices supported by this build.");
    m.def("llama_supports_mmap",        [](){ return (bool) llama_supports_mmap(); },
          "True if model files can be loaded via mmap on this build/platform.");
    m.def("llama_supports_mlock",       [](){ return (bool) llama_supports_mlock(); },
          "True if mlock-pinning model memory is supported.");
    m.def("llama_supports_gpu_offload", [](){ return (bool) llama_supports_gpu_offload(); },
          "True if any GPU backend is available for layer offloading.");
    m.def("_draft_top_p", [](LlamaContextW& ctx, int idx, int k){
        // Softmax probability of the top token over the k largest logits of output idx.
        inferna::Use use(ctx);
        const float* logits = llama_get_logits_ith(ctx.ptr, idx);
        if (!logits) throw std::invalid_argument("no logits for output " + std::to_string(idx));
        int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx.ptr)));
        k = std::max(1, std::min(k, n_vocab));
        std::vector<float> top(logits, logits + n_vocab);
        std::partial_sort(top.begin(), top.begin() + k, top.end(), std::greater<float>());
        double total = 0.0;
        for (int j = 0; j < k; ++j) total += std::exp((double) top[j] - top[0]);
        return 1.0 / total;
    }, "ctx"_a, "idx"_a, "k"_a = 10);
    m.def("llama_print_system_info", [](){ return std::string(llama_print_system_info()); },
          "Backend and CPU feature summary.");
    m.def("llama_max_parallel_sequences", [](){ return llama_max_parallel_sequences(); });
    m.def("llama_max_tensor_buft_overrides", [](){ return llama_max_tensor_buft_overrides(); });
    m.def("llama_ftype_name", [](int ftype){ return std::string(llama_ftype_name((llama_ftype) ftype)); },
          "ftype"_a, "Name of a LLAMA_FTYPE_* value, e.g. 'Q8_0'.");
    m.def("llama_load_mode_name", [](int mode){
        // llama.cpp aborts on a value outside the enum
        if (mode < LLAMA_LOAD_MODE_AUTO || mode > LLAMA_LOAD_MODE_DIRECT_IO)
            throw std::invalid_argument("unknown load mode " + std::to_string(mode));
        return std::string(llama_load_mode_name((llama_load_mode) mode));
    },
          "mode"_a, "Name of a LLAMA_LOAD_MODE_* value.");
    m.def("llama_load_mode_from_str", [](const std::string& name){
        // llama.cpp aborts on an unknown name
        for (int m = LLAMA_LOAD_MODE_AUTO; m <= LLAMA_LOAD_MODE_DIRECT_IO; ++m)
            if (name == llama_load_mode_name((llama_load_mode) m)) return m;
        throw std::invalid_argument("unknown load mode '" + name + "'");
    }, "name"_a, "LLAMA_LOAD_MODE_* value for a name from llama_load_mode_name().");
    m.def("gguf_type_name", [](int type) -> inferna::OptTyped<std::string> {
        const char* n = gguf_type_name((gguf_type) type);
        if (!n) return nb::none();
        return nb::str(n);
    }, "type"_a, "Name of a GGUF_TYPE_* value, e.g. 'u32', or None.");
    m.def("llama_model_meta_key_str", [](int key) -> inferna::OptTyped<std::string> {
        const char* k = llama_model_meta_key_str((llama_model_meta_key) key);
        if (!k) return nb::none();
        return nb::str(k);
    }, "key"_a, "GGUF key name for a LLAMA_MODEL_META_KEY_* value, or None.");
    m.def("llama_split_path", [](const std::string& prefix, int split_no, int split_count){
        std::vector<char> buf(prefix.size() + 64);
        int n = llama_split_path(buf.data(), buf.size(), prefix.c_str(), split_no, split_count);
        if (n <= 0) throw std::invalid_argument("llama_split_path failed");
        return std::string(buf.data(), n);
    }, "path_prefix"_a, "split_no"_a, "split_count"_a,
       "Split file name for 0-based split_no: ('/m/model', 1, 4) -> '/m/model-00002-of-00004.gguf'.");
    m.def("llama_split_prefix", [](const std::string& path, int split_no, int split_count) -> inferna::OptTyped<std::string> {
        std::vector<char> buf(path.size() + 1);
        int n = llama_split_prefix(buf.data(), buf.size(), path.c_str(), split_no, split_count);
        if (n <= 0) return nb::none();
        return nb::str(buf.data(), n);
    }, "split_path"_a, "split_no"_a, "split_count"_a,
       "Path prefix of a split file name, or None if the 0-based split_no or split_count do not match.");
    m.def("llama_version", [](){ return std::string(llama_version()); },
          "llama.cpp version compiled into the loaded library.");
    m.def("llama_supports_rpc",         [](){ return (bool) llama_supports_rpc(); },
          "True if the RPC backend is compiled in.");

    m.def("llama_model_quantize",
        [](const std::string& fname_inp, const std::string& fname_out,
           LlamaModelQuantizeParamsW& params) {
            llama_model_quantize_params c = params.p;
            QuantizeAbort abort{params.abort_callback};
            if (!abort.fn.is_none()) {
                c.abort_callback = _quantize_abort_cb;
                c.abort_callback_data = &abort;
            }
            uint32_t rc;
            {
                nb::gil_scoped_release release;  // quantization is long and pure-native
                rc = llama_model_quantize(fname_inp.c_str(), fname_out.c_str(), &c);
            }
            if (abort.error) throw std::move(*abort.error);
            if (abort.aborted) {
                PyErr_SetString(PyExc_InterruptedError,
                    ("llama_model_quantize aborted by abort_callback (output='" + fname_out + "')").c_str());
                throw nb::python_error();
            }
            if (rc != 0)
                throw std::runtime_error(
                    "llama_model_quantize failed (code " + std::to_string(rc) + ")");
        },
        "fname_inp"_a, "fname_out"_a, "params"_a,
        "Quantize a GGUF model from fname_inp to fname_out using the given "
        "LlamaModelQuantizeParams. Raises RuntimeError on failure.");

    m.def("llama_batch_get_one", [](std::vector<int> tokens, int n_past){
        int n = (int) tokens.size();
        auto* w = new LlamaBatchW(n, 0, 1);
        w->count = n;
        for (int i = 0; i < n; ++i) {
            w->pos[i]      = n_past + i;
            w->seq_id[i]   = 0;
            w->n_seq_id[i] = 1;
            w->logits[i]   = false;
            w->token[i]    = tokens[i];
        }
        if (n > 0) w->logits[n - 1] = true;
        return inferna::own(w);
    }, "tokens"_a, "n_past"_a = 0,
       "Build a single-sequence LlamaBatch from a token list, with positions "
       "starting at n_past and only the last token's logits enabled.");

    m.def("llama_attach_threadpool", [](LlamaContextW& ctx,
                                          GgmlThreadPoolW& tp,
                                          GgmlThreadPoolW& tp_batch){
        inferna::Use use(ctx);
        if (!tp.ptr || !tp_batch.ptr) throw std::runtime_error("GgmlThreadPool is not initialized");
        llama_attach_threadpool(ctx.ptr, tp.ptr, tp_batch.ptr);
    }, nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),  // the context uses the pools until it is freed
       "Attach two threadpools (single-token and batched) to a LlamaContext.");
    m.def("llama_detach_threadpool", [](LlamaContextW& ctx){
        inferna::Use use(ctx);
        llama_detach_threadpool(ctx.ptr);
    }, "Detach any attached threadpools from a LlamaContext.");

    m.def("llama_flash_attn_type_name", [](int t){
        return std::string(llama_flash_attn_type_name((llama_flash_attn_type) t));
    }, "Human-readable name for a LLAMA_FLASH_ATTN_TYPE_* integer.");

    // -------------------------------------------------------------------------
    // GgmlBackendDevice — non-owning view into the global registry.
    // -------------------------------------------------------------------------
    nb::class_<GgmlBackendDeviceW>(m, "GgmlBackendDevice",
        "Non-owning view of a ggml backend device (CPU/GPU/iGPU/accelerator) "
        "from the global registry.")
        .def_prop_ro("name", [](GgmlBackendDeviceW& s){
            return std::string(ggml_backend_dev_name(s.ptr));
        })
        .def_prop_ro("description", [](GgmlBackendDeviceW& s){
            return std::string(ggml_backend_dev_description(s.ptr));
        })
        .def_prop_ro("type", [](GgmlBackendDeviceW& s){
            return (int) ggml_backend_dev_type(s.ptr);
        });

    // -------------------------------------------------------------------------
    // GgmlBackend — created from a device + params string.
    // -------------------------------------------------------------------------
    nb::class_<GgmlBackendW>(m, "GgmlBackend",
        "An initialized ggml backend instance constructed from a GgmlBackendDevice "
        "and a backend-specific params string.")
        .def("__init__",
             [](GgmlBackendW* self, GgmlBackendDeviceW& dev, const std::string& params){
                 new (self) GgmlBackendW();
                 self->ptr = ggml_backend_dev_init(dev.ptr, params.c_str());
                 if (!self->ptr) throw std::runtime_error("ggml_backend_dev_init failed");
                 self->owner = true;
             },
             "dev"_a, "params"_a)
        .def_prop_ro("name", [](GgmlBackendW& s){
            return std::string(ggml_backend_name(s.ptr));
        });

    // -------------------------------------------------------------------------
    // GgmlTensor — non-owning view; constructor not exposed.
    // -------------------------------------------------------------------------
    nb::class_<GgmlTensorW>(m, "GgmlTensor",
        "Opaque non-owning handle to a ggml_tensor. Constructor not exposed.");

    // -------------------------------------------------------------------------
    // GgmlThreadPoolParams
    // -------------------------------------------------------------------------
    nb::class_<GgmlThreadPoolParamsW>(m, "GgmlThreadPoolParams",
        "Parameters for a GgmlThreadPool: thread count, scheduling priority, "
        "polling interval, CPU affinity mask, paused flag.")
        .def(nb::init<int>(), "n_threads"_a)
        .def("match", [](GgmlThreadPoolParamsW& s, GgmlThreadPoolParamsW& other){
            return (bool) ggml_threadpool_params_match(&s.p, &other.p);
        })
        .def_prop_rw("n_threads",
            [](GgmlThreadPoolParamsW& s){ return s.p.n_threads; },
            [](GgmlThreadPoolParamsW& s, int v){ s.p.n_threads = v; })
        .def_prop_rw("prio",
            [](GgmlThreadPoolParamsW& s){ return (int) s.p.prio; },
            [](GgmlThreadPoolParamsW& s, int v){ s.p.prio = (ggml_sched_priority) v; })
        .def_prop_rw("poll",
            [](GgmlThreadPoolParamsW& s){ return s.p.poll; },
            [](GgmlThreadPoolParamsW& s, uint32_t v){ s.p.poll = v; })
        .def_prop_rw("strict_cpu",
            [](GgmlThreadPoolParamsW& s){ return (bool) s.p.strict_cpu; },
            [](GgmlThreadPoolParamsW& s, bool v){ s.p.strict_cpu = v; })
        .def_prop_rw("paused",
            [](GgmlThreadPoolParamsW& s){ return (bool) s.p.paused; },
            [](GgmlThreadPoolParamsW& s, bool v){ s.p.paused = v; })
        .def_prop_rw("cpumask",
            [](GgmlThreadPoolParamsW& s){
                std::vector<bool> out;
                out.reserve(GGML_MAX_N_THREADS);
                for (int i = 0; i < GGML_MAX_N_THREADS; ++i)
                    out.push_back((bool) s.p.cpumask[i]);
                return out;
            },
            [](GgmlThreadPoolParamsW& s, std::vector<bool> values){
                if ((int) values.size() != GGML_MAX_N_THREADS)
                    throw std::invalid_argument(
                        "cpumask must have exactly " + std::to_string(GGML_MAX_N_THREADS) +
                        " elements, got " + std::to_string(values.size()));
                for (int i = 0; i < GGML_MAX_N_THREADS; ++i)
                    s.p.cpumask[i] = values[i];
            });

    // -------------------------------------------------------------------------
    // GgmlThreadPool
    // -------------------------------------------------------------------------
    nb::class_<GgmlThreadPoolW>(m, "GgmlThreadPool",
        "An owned ggml threadpool. Attach to a LlamaContext via "
        "llama_attach_threadpool to drive its CPU compute.")
        .def(nb::init<GgmlThreadPoolParamsW&>(), "params"_a)
        .def("pause",  [](GgmlThreadPoolW& s){ ggml_threadpool_pause(s.ptr); })
        .def("resume", [](GgmlThreadPoolW& s){ ggml_threadpool_resume(s.ptr); });

    // -------------------------------------------------------------------------
    // GGUFContext
    // -------------------------------------------------------------------------
    auto gguf_get_array_value = [](gguf_context* ctx, int64_t key_id) -> nb::object {
        int arr_type = (int) gguf_get_arr_type(ctx, key_id);
        size_t n = gguf_get_arr_n(ctx, key_id);
        if (arr_type == GGUF_TYPE_STRING) {
            nb::list out;
            for (size_t i = 0; i < n; ++i) {
                const char* s = gguf_get_arr_str(ctx, key_id, i);
                if (s) out.append(nb::cast(std::string(s)));
                else   out.append(nb::none());
            }
            return out;
        } else {
            nb::dict d;
            d["type"]   = arr_type;
            d["length"] = n;
            return d;
        }
    };

    nb::class_<GGUFContextW> gguf_cls(m, "GGUFContext",
        "Read/write access to a GGUF file's metadata KV pairs and tensor table. "
        "Construct via GGUFContext.empty() or GGUFContext.from_file(path).");
    gguf_cls
        .def_static("empty", [](){
            auto* w = new GGUFContextW();
            w->ptr = gguf_init_empty();
            if (!w->ptr) { delete w; throw std::bad_alloc(); }
            w->owner = true;
            return inferna::own(w);
        })
        .def_static("from_file", [](const std::string& filename, bool no_alloc){
            auto* w = new GGUFContextW();
            gguf_init_params params{};
            params.no_alloc = no_alloc;
            params.ctx = nullptr;
            w->ptr = gguf_init_from_file(filename.c_str(), params);
            if (!w->ptr) {
                delete w;
                throw std::runtime_error("Failed to load GGUF file: " + filename);
            }
            w->owner = true;
            return inferna::own(w);
        }, "filename"_a, "no_alloc"_a = true)
        .def_static("from_fileobj", [](nb::object fileobj, nb::object offset, bool no_alloc){
            gguf_init_params params{};
            params.no_alloc = no_alloc;
            params.ctx = nullptr;
            // gguf's parser rejects malformed input itself, as for from_file()
            gguf_context* ptr = with_gguf_file(fileobj, offset, "GGUF", false,
                [&](FILE* f){ return gguf_init_from_file_ptr(f, params); });
            if (!ptr) throw std::runtime_error("Failed to load GGUF from file object");
            auto* w = new GGUFContextW();
            w->ptr = ptr;
            w->owner = true;
            return inferna::own(w);
        }, "fileobj"_a, "offset"_a = nb::none(), "no_alloc"_a = true,
           "Load GGUF metadata from an open binary file or int fd, optionally at a "
           "byte offset. data_offset is relative to the start of that file. The "
           "caller's file position is unchanged on return.")
        .def_prop_ro("version",   [](GGUFContextW& s){ return gguf_get_version(gguf_open(s)); })
        .def_prop_ro("alignment", [](GGUFContextW& s){ return gguf_get_alignment(gguf_open(s)); })
        .def_prop_ro("data_offset", [](GGUFContextW& s){ return gguf_get_data_offset(gguf_open(s)); })
        .def_prop_ro("n_kv",      [](GGUFContextW& s){ return gguf_get_n_kv(gguf_open(s)); })
        .def_prop_ro("n_tensors", [](GGUFContextW& s){ return gguf_get_n_tensors(gguf_open(s)); })
        .def("find_key", [](GGUFContextW& s, const std::string& key){
            return gguf_find_key(gguf_open(s), key.c_str());
        })
        .def("close", [](GGUFContextW& s){
            if (s.ptr && s.owner) gguf_free(s.ptr);
            s.ptr = nullptr;
        }, "Free the native context. Idempotent.")
        .def("__enter__", [](nb::object self){ return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](GGUFContextW& s, nb::args){
            if (s.ptr && s.owner) gguf_free(s.ptr);
            s.ptr = nullptr;
            return false;
        })
        .def("get_key", [](GGUFContextW& s, int key_id){
            gguf_check_key(s, key_id);
            const char* k = gguf_get_key(gguf_open(s), key_id);
            if (!k) throw std::invalid_argument("Invalid key ID: " + std::to_string(key_id));
            return std::string(k);
        })
        .def("get_kv_type", [](GGUFContextW& s, int key_id){
            gguf_check_key(s, key_id);
            return (int) gguf_get_kv_type(gguf_open(s), key_id);
        })
        .def("get_value", [gguf_get_array_value](GGUFContextW& s, const std::string& key) -> inferna::Typed<nb::any> {
            int64_t key_id = gguf_find_key(gguf_open(s), key.c_str());
            if (key_id < 0) throw nb::key_error(("Key not found: " + key).c_str());
            int vtype = (int) gguf_get_kv_type(gguf_open(s), key_id);
            switch (vtype) {
                case GGUF_TYPE_UINT8:   return nb::cast(gguf_get_val_u8(gguf_open(s), key_id));
                case GGUF_TYPE_INT8:    return nb::cast(gguf_get_val_i8(gguf_open(s), key_id));
                case GGUF_TYPE_UINT16:  return nb::cast(gguf_get_val_u16(gguf_open(s), key_id));
                case GGUF_TYPE_INT16:   return nb::cast(gguf_get_val_i16(gguf_open(s), key_id));
                case GGUF_TYPE_UINT32:  return nb::cast(gguf_get_val_u32(gguf_open(s), key_id));
                case GGUF_TYPE_INT32:   return nb::cast(gguf_get_val_i32(gguf_open(s), key_id));
                case GGUF_TYPE_FLOAT32: return nb::cast(gguf_get_val_f32(gguf_open(s), key_id));
                case GGUF_TYPE_UINT64:  return nb::cast(gguf_get_val_u64(gguf_open(s), key_id));
                case GGUF_TYPE_INT64:   return nb::cast(gguf_get_val_i64(gguf_open(s), key_id));
                case GGUF_TYPE_FLOAT64: return nb::cast(gguf_get_val_f64(gguf_open(s), key_id));
                case GGUF_TYPE_BOOL:    return nb::cast((bool) gguf_get_val_bool(gguf_open(s), key_id));
                case GGUF_TYPE_STRING: {
                    const char* str = gguf_get_val_str(gguf_open(s), key_id);
                    return str ? nb::cast(std::string(str)) : nb::none();
                }
                case GGUF_TYPE_ARRAY:   return gguf_get_array_value(gguf_open(s), key_id);
                default:
                    throw std::runtime_error("Unknown GGUF type: " + std::to_string(vtype));
            }
        })
        .def("get_all_metadata", [gguf_get_array_value](GGUFContextW& s){
            nb::dict out;
            int64_t n = gguf_get_n_kv(gguf_open(s));
            for (int64_t i = 0; i < n; ++i) {
                const char* k = gguf_get_key(gguf_open(s), i);
                if (!k) continue;
                std::string key(k);
                try {
                    int vtype = (int) gguf_get_kv_type(gguf_open(s), i);
                    nb::object val;
                    switch (vtype) {
                        case GGUF_TYPE_UINT8:   val = nb::cast(gguf_get_val_u8(gguf_open(s), i)); break;
                        case GGUF_TYPE_INT8:    val = nb::cast(gguf_get_val_i8(gguf_open(s), i)); break;
                        case GGUF_TYPE_UINT16:  val = nb::cast(gguf_get_val_u16(gguf_open(s), i)); break;
                        case GGUF_TYPE_INT16:   val = nb::cast(gguf_get_val_i16(gguf_open(s), i)); break;
                        case GGUF_TYPE_UINT32:  val = nb::cast(gguf_get_val_u32(gguf_open(s), i)); break;
                        case GGUF_TYPE_INT32:   val = nb::cast(gguf_get_val_i32(gguf_open(s), i)); break;
                        case GGUF_TYPE_FLOAT32: val = nb::cast(gguf_get_val_f32(gguf_open(s), i)); break;
                        case GGUF_TYPE_UINT64:  val = nb::cast(gguf_get_val_u64(gguf_open(s), i)); break;
                        case GGUF_TYPE_INT64:   val = nb::cast(gguf_get_val_i64(gguf_open(s), i)); break;
                        case GGUF_TYPE_FLOAT64: val = nb::cast(gguf_get_val_f64(gguf_open(s), i)); break;
                        case GGUF_TYPE_BOOL:    val = nb::cast((bool) gguf_get_val_bool(gguf_open(s), i)); break;
                        case GGUF_TYPE_STRING: {
                            const char* str = gguf_get_val_str(gguf_open(s), i);
                            val = str ? nb::cast(std::string(str)) : nb::none();
                            break;
                        }
                        case GGUF_TYPE_ARRAY:   val = gguf_get_array_value(gguf_open(s), i); break;
                        default:
                            val = nb::cast(std::string("<error: unknown type>"));
                    }
                    out[nb::cast(key)] = val;
                } catch (const std::exception& e) {
                    out[nb::cast(key)] = nb::cast(std::string("<error: ") + e.what() + ">");
                }
            }
            return out;
        })
        .def("set_val_str",  [](GGUFContextW& s, const std::string& k, const std::string& v){
            gguf_set_val_str(gguf_open(s), k.c_str(), v.c_str());
        })
        .def("set_arr_str", [](GGUFContextW& s, const std::string& k, const std::vector<std::string>& v){
            std::vector<const char*> ptrs;
            for (auto& x : v) ptrs.push_back(x.c_str());
            gguf_set_arr_str(gguf_open(s), k.c_str(), ptrs.data(), ptrs.size());
        }, "key"_a, "values"_a)
        .def("set_val_bool", [](GGUFContextW& s, const std::string& k, bool v){
            gguf_set_val_bool(gguf_open(s), k.c_str(), v);
        })
        .def("set_val_u8",   [](GGUFContextW& s, const std::string& k, int v){ gguf_set_val_u8 (gguf_open(s), k.c_str(), (uint8_t) v); })
        .def("set_val_i8",   [](GGUFContextW& s, const std::string& k, int v){ gguf_set_val_i8 (gguf_open(s), k.c_str(), (int8_t)  v); })
        .def("set_val_u16",  [](GGUFContextW& s, const std::string& k, int v){ gguf_set_val_u16(gguf_open(s), k.c_str(), (uint16_t) v); })
        .def("set_val_i16",  [](GGUFContextW& s, const std::string& k, int v){ gguf_set_val_i16(gguf_open(s), k.c_str(), (int16_t)  v); })
        .def("set_val_u32",  [](GGUFContextW& s, const std::string& k, uint32_t v){ gguf_set_val_u32(gguf_open(s), k.c_str(), v); })
        .def("set_val_i32",  [](GGUFContextW& s, const std::string& k, int32_t v){  gguf_set_val_i32(gguf_open(s), k.c_str(), v); })
        .def("set_val_f32",  [](GGUFContextW& s, const std::string& k, float v){    gguf_set_val_f32(gguf_open(s), k.c_str(), v); })
        .def("set_val_u64",  [](GGUFContextW& s, const std::string& k, uint64_t v){ gguf_set_val_u64(gguf_open(s), k.c_str(), v); })
        .def("set_val_i64",  [](GGUFContextW& s, const std::string& k, int64_t v){  gguf_set_val_i64(gguf_open(s), k.c_str(), v); })
        .def("set_val_f64",  [](GGUFContextW& s, const std::string& k, double v){   gguf_set_val_f64(gguf_open(s), k.c_str(), v); })
        .def("remove_key", [](GGUFContextW& s, const std::string& key){
            return gguf_remove_key(gguf_open(s), key.c_str());
        })
        .def("find_tensor", [](GGUFContextW& s, const std::string& name){
            return gguf_find_tensor(gguf_open(s), name.c_str());
        })
        .def("get_tensor_name", [](GGUFContextW& s, int tensor_id){
            gguf_check_tensor(s, tensor_id);
            const char* n = gguf_get_tensor_name(gguf_open(s), tensor_id);
            if (!n) throw std::invalid_argument("Invalid tensor ID: " + std::to_string(tensor_id));
            return std::string(n);
        })
        .def("get_tensor_type",   [](GGUFContextW& s, int tensor_id){
            gguf_check_tensor(s, tensor_id);
            return (int) gguf_get_tensor_type(gguf_open(s), tensor_id);
        })
        .def("get_tensor_offset", [](GGUFContextW& s, int tensor_id){
            gguf_check_tensor(s, tensor_id);
            return gguf_get_tensor_offset(gguf_open(s), tensor_id);
        })
        .def("get_tensor_size",   [](GGUFContextW& s, int tensor_id){
            gguf_check_tensor(s, tensor_id);
            return gguf_get_tensor_size(gguf_open(s), tensor_id);
        })
        .def("get_all_tensor_info", [](GGUFContextW& s){
            nb::list out;
            int64_t n = gguf_get_n_tensors(gguf_open(s));
            for (int64_t i = 0; i < n; ++i) {
                nb::dict d;
                d["id"]     = i;
                const char* nm = gguf_get_tensor_name(gguf_open(s), i);
                d["name"]   = nm ? std::string(nm) : std::string();
                d["type"]   = (int) gguf_get_tensor_type(gguf_open(s), i);
                d["offset"] = gguf_get_tensor_offset(gguf_open(s), i);
                d["size"]   = gguf_get_tensor_size(gguf_open(s), i);
                out.append(d);
            }
            return out;
        })
        .def("write_to_file", [](GGUFContextW& s, const std::string& filename, bool only_meta){
            return (bool) gguf_write_to_file(gguf_open(s), filename.c_str(), only_meta);
        }, "filename"_a, "only_meta"_a = false)
        .def("get_meta_size", [](GGUFContextW& s){ return gguf_get_meta_size(gguf_open(s)); })
        .def("__repr__", [](GGUFContextW& s){
            if (!s.ptr) return std::string("<GGUFContext: closed>");
            return std::string("<GGUFContext: version=") + std::to_string(gguf_get_version(gguf_open(s))) +
                   ", tensors=" + std::to_string(gguf_get_n_tensors(gguf_open(s))) +
                   ", kv_pairs=" + std::to_string(gguf_get_n_kv(gguf_open(s))) + ">";
        });

    // -------------------------------------------------------------------------
    // Sub-modules (companion TUs)
    // -------------------------------------------------------------------------
    register_tts(m);
    register_mtmd(m);
    register_enums(m);
}
