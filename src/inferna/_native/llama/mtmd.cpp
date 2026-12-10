// Multimodal (vision + audio) bindings for libmtmd. Registered into the
// inferna._native.llama module via register_mtmd(). Underlying llama_model* /
// llama_context* are recovered from Python handles via the cross-TU
// helpers in llama.hpp.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "llama.h"
#include "common/arrays.hpp"
#include "common/typing.hpp"
#include "mtmd.h"
#include "mtmd-helper.h"

#include "llama.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// ---------------------------------------------------------------------------
// Wrappers
// ---------------------------------------------------------------------------

struct MtmdContextParamsW {
    mtmd_context_params p;
    std::optional<std::string> media_marker_owned;
    MtmdContextParamsW() : p(mtmd_context_params_default()) {}
};

struct MtmdBitmapW {
    mtmd_bitmap* ptr = nullptr;
    bool owner = false;
    ~MtmdBitmapW() {
        if (ptr && owner) { mtmd_bitmap_free(ptr); ptr = nullptr; }
    }
    MtmdBitmapW() = default;
    MtmdBitmapW(const MtmdBitmapW&) = delete;
    MtmdBitmapW& operator=(const MtmdBitmapW&) = delete;
};

struct MtmdInputChunkW {
    const mtmd_input_chunk* ptr = nullptr;
    bool owner = false;
    nb::object parent;  // keep parent MtmdInputChunks alive when non-owning
    ~MtmdInputChunkW() {
        if (ptr && owner) {
            mtmd_input_chunk_free(const_cast<mtmd_input_chunk*>(ptr));
            ptr = nullptr;
        }
    }
    MtmdInputChunkW() = default;
    MtmdInputChunkW(const MtmdInputChunkW&) = delete;
    MtmdInputChunkW& operator=(const MtmdInputChunkW&) = delete;
};

struct MtmdInputChunksW {
    mtmd_input_chunks* ptr = nullptr;
    bool owner = false;
    MtmdInputChunksW() {
        ptr = mtmd_input_chunks_init();
        if (!ptr) throw std::runtime_error("Failed to initialize input chunks");
        owner = true;
    }
    ~MtmdInputChunksW() {
        if (ptr && owner) { mtmd_input_chunks_free(ptr); ptr = nullptr; }
    }
    MtmdInputChunksW(const MtmdInputChunksW&) = delete;
    MtmdInputChunksW& operator=(const MtmdInputChunksW&) = delete;
};

struct MtmdContextW {
    mtmd_context* ptr = nullptr;
    nb::object model_obj;  // hold parent LlamaModel alive
    size_t encoded_tokens = 0;  // tokens of the chunk the last encode_chunk produced
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "MtmdContext is in use by another call (another thread, or a callback re-entering it)";
    ~MtmdContextW() {
        if (ptr) { mtmd_free(ptr); ptr = nullptr; }
    }
    MtmdContextW() = default;
    MtmdContextW(const MtmdContextW&) = delete;
    MtmdContextW& operator=(const MtmdContextW&) = delete;

    // Throw a normal Python exception if the context has been closed,
    // instead of letting mtmd dereference a null pointer.
    void ensure_valid() const {
        if (!ptr) throw std::runtime_error(
            "MtmdContext has been closed and is no longer usable");
    }
};

// unwrap_ctx raises ValueError for a closed context; a closed parent is a state error here.
::llama_context* checked_llama_ctx(nb::handle h) {
    try {
        return inferna::unwrap_ctx(h);
    } catch (const std::invalid_argument&) {
        throw std::runtime_error("LlamaContext is closed");
    }
}

// Batch of media chunks encoded in one projector pass. mtmd borrows the
// chunk pointers, so `chunk_refs` keeps each chunk's owner alive.
// The output buffer holds rows of the text model's n_embd_inp floats.
static void check_n_embd_inp(MtmdContextW& s, int n_embd) {
    const int n_embd_inp = llama_model_n_embd_inp(inferna::unwrap_model(s.model_obj));
    if (n_embd != n_embd_inp)
        throw std::invalid_argument("n_embd must be the text model's n_embd_inp (" + std::to_string(n_embd_inp)
                                    + "), got " + std::to_string(n_embd));
}

struct MtmdBatchW {
    mtmd_batch* ptr = nullptr;
    nb::object ctx_ref;
    std::vector<nb::object> chunk_refs;
    ~MtmdBatchW() { if (ptr) mtmd_batch_free(ptr); }
    MtmdBatchW() = default;
    inferna::Busy busy;
    MtmdBatchW(const MtmdBatchW&) = delete;
    MtmdBatchW& operator=(const MtmdBatchW&) = delete;
    void ensure_open() const {
        if (!ptr) throw std::runtime_error("Batch is closed");
        nb::cast<MtmdContextW&>(ctx_ref).ensure_valid();
    }
    void close() {
        if (ptr) { mtmd_batch_free(ptr); ptr = nullptr; }
        chunk_refs.clear();
        ctx_ref = nb::object();
    }
};

struct MtmdVideoW {
    mtmd_helper_video* ptr = nullptr;
    nb::object ctx_ref;
    ~MtmdVideoW() { if (ptr) mtmd_helper_video_free(ptr); }
    MtmdVideoW() = default;
    inferna::Busy busy;
    MtmdVideoW(const MtmdVideoW&) = delete;
    MtmdVideoW& operator=(const MtmdVideoW&) = delete;
    void ensure_open() const {
        if (!ptr) throw std::runtime_error("Video is closed");
        nb::cast<MtmdContextW&>(ctx_ref).ensure_valid();
    }
    void close() {
        if (ptr) { mtmd_helper_video_free(ptr); ptr = nullptr; }
        ctx_ref = nb::object();
    }
};

struct MtmdResamplerW {
    mtmd_helper_resampler* ptr = nullptr;
    int32_t rate_in = 0;
    int32_t rate_out = 0;
    ~MtmdResamplerW() { close(); }
    MtmdResamplerW() = default;
    inferna::Busy busy;
    MtmdResamplerW(const MtmdResamplerW&) = delete;
    MtmdResamplerW& operator=(const MtmdResamplerW&) = delete;
    void close() {
        if (ptr) { mtmd_helper_resampler_free(ptr); ptr = nullptr; }
    }
};

struct MtmdAudioGeneratorW {
    mtmd_helper_gen_audio* ptr = nullptr;
    ::llama_context* lctx = nullptr;
    const float* h_state = nullptr;  // backbone hidden state fed to the next step_gen()
    bool prompt_done = false;
    nb::object llama_ctx_ref;
    nb::object mtmd_ctx_ref;
    ~MtmdAudioGeneratorW() { if (ptr) mtmd_helper_gen_audio_free(ptr); }
    MtmdAudioGeneratorW() = default;
    inferna::Busy busy;
    MtmdAudioGeneratorW(const MtmdAudioGeneratorW&) = delete;
    MtmdAudioGeneratorW& operator=(const MtmdAudioGeneratorW&) = delete;
    // the parents' close() frees their native contexts whatever references remain
    void ensure_open() const {
        if (!ptr) throw std::runtime_error("Audio generator is closed");
        nb::cast<MtmdContextW&>(mtmd_ctx_ref).ensure_valid();
        checked_llama_ctx(llama_ctx_ref);
    }
    void close() {
        if (ptr) { mtmd_helper_gen_audio_free(ptr); ptr = nullptr; }
        h_state = nullptr;
        lctx = nullptr;
        llama_ctx_ref = nb::object();
        mtmd_ctx_ref = nb::object();
    }
};

constexpr const char* kChildBusyMsg =
    "mtmd object is in use by another call (another thread, or a callback re-entering it)";

// Holds a child's flag and its MtmdContext's flag (and the LlamaContext's,
// for the audio generator), so a parent close() cannot run under the call.
template <class W>
class ChildUse {
    inferna::BusyScope own_;
    std::optional<inferna::BusyScope> mtmd_;
    std::optional<inferna::CtxUse> llama_;
public:
    explicit ChildUse(W& w) : own_(w.busy, kChildBusyMsg) {
        if constexpr (std::is_same_v<W, MtmdAudioGeneratorW>) {
            if (w.ptr) {
                mtmd_.emplace(nb::cast<MtmdContextW&>(w.mtmd_ctx_ref).busy, MtmdContextW::kBusyMsg);
                try { llama_.emplace(w.llama_ctx_ref); }
                catch (const std::invalid_argument&) { throw std::runtime_error("LlamaContext is closed"); }
            }
        } else {
            if (w.ptr) mtmd_.emplace(nb::cast<MtmdContextW&>(w.ctx_ref).busy, MtmdContextW::kBusyMsg);
        }
        w.ensure_open();
    }
};

mtmd_helper_video_init_params video_params(float fps_target, const std::optional<std::string>& ffmpeg_bin_dir,
                                           int64_t timestamp_interval_ms, bool no_soundtrack) {
    mtmd_helper_video_init_params params = mtmd_helper_video_init_params_default();
    if (fps_target > 0) params.fps_target = fps_target;
    if (timestamp_interval_ms > 0) params.timestamp_interval_ms = timestamp_interval_ms;
    if (ffmpeg_bin_dir) params.ffmpeg_bin_dir = ffmpeg_bin_dir->c_str();
    params.no_soundtrack = no_soundtrack;
    return params;
}

inferna::Typed<MtmdVideoW> wrap_video(mtmd_helper_video* vid, nb::object ctx_obj, const std::string& what) {
    if (!vid) throw std::runtime_error(
        "Failed to open video" + what + ". Check that the data is a readable video and that "
        "ffmpeg/ffprobe are installed and on PATH (or pass ffmpeg_bin_dir).");
    auto* w = new MtmdVideoW();
    w->ptr = vid;
    w->ctx_ref = ctx_obj;
    return inferna::own(w);
}

inferna::Typed<MtmdBitmapW> own_bitmap(mtmd_bitmap* bmp) {
    auto* w = new MtmdBitmapW();
    w->ptr = bmp;
    w->owner = true;
    return inferna::own(w);
}

std::vector<std::string> voice_names(const mtmd_context* ctx) {
    std::vector<std::string> names;
    for (int32_t i = 0;; ++i) {
        const char* n = mtmd_gen_audio_voice_name(ctx, i);
        if (!n) break;
        names.emplace_back(n);
    }
    return names;
}

}  // namespace

void register_mtmd(nb::module_& m) {
    // -------------------------------------------------------------------------
    // Enum: MtmdInputChunkType
    // -------------------------------------------------------------------------
    nb::enum_<mtmd_input_chunk_type>(m, "MtmdInputChunkType")
        .value("TEXT",  MTMD_INPUT_CHUNK_TYPE_TEXT)
        .value("IMAGE", MTMD_INPUT_CHUNK_TYPE_IMAGE)
        .value("AUDIO", MTMD_INPUT_CHUNK_TYPE_AUDIO)
        .export_values();

    nb::enum_<mtmd_gen_audio_type>(m, "MtmdGenAudioType",
        "Audio generation pipeline exposed by an mmproj.")
        .value("NONE",       MTMD_GEN_AUDIO_TYPE_NONE)
        .value("QWEN3TTS",   MTMD_GEN_AUDIO_TYPE_QWEN3TTS)
        .value("POCKETTTS",  MTMD_GEN_AUDIO_TYPE_POCKETTTS)
        .value("SOPRANO",    MTMD_GEN_AUDIO_TYPE_SOPRANO)
        .value("LFM3A",      MTMD_GEN_AUDIO_TYPE_LFM3A)
        .value("CHATTERBOX", MTMD_GEN_AUDIO_TYPE_CHATTERBOX)
        .value("DRAMA3",     MTMD_GEN_AUDIO_TYPE_DRAMA3)
        .value("ZONOS3",     MTMD_GEN_AUDIO_TYPE_ZONOS3)
        .value("YUE2",       MTMD_GEN_AUDIO_TYPE_YUE2)
        .value("MINIMAX_MUSIC3", MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3)
        .value("FISH_S2",    MTMD_GEN_AUDIO_TYPE_FISH_S2)
        .value("MOSHI",      MTMD_GEN_AUDIO_TYPE_MOSHI)
        .value("KOKORO",     MTMD_GEN_AUDIO_TYPE_KOKORO)
        .value("TINY_VOCA",  MTMD_GEN_AUDIO_TYPE_TINY_VOCA)
        .value("VOXCPM2",    MTMD_GEN_AUDIO_TYPE_VOXCPM2);

    nb::enum_<mtmd_helper_media_type>(m, "MtmdMediaType", "Media kind reported by get_media_meta().")
        .value("UNKNOWN", MTMD_HELPER_MEDIA_TYPE_UNKNOWN)
        .value("IMAGE",   MTMD_HELPER_MEDIA_TYPE_IMAGE)
        .value("AUDIO",   MTMD_HELPER_MEDIA_TYPE_AUDIO)
        .value("VIDEO",   MTMD_HELPER_MEDIA_TYPE_VIDEO);

    nb::enum_<mtmd_helper_gen_audio_out_mode>(m, "MtmdGenAudioOutMode",
        "What a response that continues a sequence (set_input n_past > 0) outputs.")
        .value("AUTO",  MTMD_HELPER_GEN_AUDIO_OUT_AUTO)
        .value("TEXT",  MTMD_HELPER_GEN_AUDIO_OUT_TEXT)
        .value("AUDIO", MTMD_HELPER_GEN_AUDIO_OUT_AUDIO)
        .value("MIXED", MTMD_HELPER_GEN_AUDIO_OUT_MIXED);

    // -------------------------------------------------------------------------
    // MtmdContextParams
    // -------------------------------------------------------------------------
    nb::class_<MtmdContextParamsW>(m, "MtmdContextParams",
        "Parameters for an MtmdContext: GPU use, thread count, media marker, "
        "flash-attn type, image token budgets, warmup.")
        .def("__init__",
             [](MtmdContextParamsW* self, bool use_gpu, bool print_timings,
                int n_threads, std::optional<std::string> media_marker,
                int flash_attn_type, int image_min_tokens, int image_max_tokens,
                bool warmup, std::optional<int> batch_max_tokens) {
                 new (self) MtmdContextParamsW();
                 self->p.use_gpu          = use_gpu;
                 self->p.print_timings    = print_timings;
                 self->p.n_threads        = n_threads;
                 self->p.flash_attn_type  = (llama_flash_attn_type) flash_attn_type;
                 self->p.image_min_tokens = image_min_tokens;
                 self->p.image_max_tokens = image_max_tokens;
                 self->p.warmup           = warmup;
                 if (batch_max_tokens) self->p.batch_max_tokens = *batch_max_tokens;
                 if (media_marker) {
                     self->media_marker_owned = std::move(*media_marker);
                     self->p.media_marker = self->media_marker_owned->c_str();
                 }
             },
             "use_gpu"_a = true, "print_timings"_a = false, "n_threads"_a = 1,
             "media_marker"_a.none() = nb::none(),
             "flash_attn_type"_a = 0, "image_min_tokens"_a = -1,
             "image_max_tokens"_a = -1, "warmup"_a = true,
             "batch_max_tokens"_a.none() = nb::none())
        .def_prop_rw("use_gpu",
            [](MtmdContextParamsW& s){ return (bool) s.p.use_gpu; },
            [](MtmdContextParamsW& s, bool v){ s.p.use_gpu = v; })
        .def_prop_rw("print_timings",
            [](MtmdContextParamsW& s){ return (bool) s.p.print_timings; },
            [](MtmdContextParamsW& s, bool v){ s.p.print_timings = v; })
        .def_prop_rw("n_threads",
            [](MtmdContextParamsW& s){ return s.p.n_threads; },
            [](MtmdContextParamsW& s, int v){ s.p.n_threads = v; })
        .def_prop_rw("flash_attn_type",
            [](MtmdContextParamsW& s){ return (int) s.p.flash_attn_type; },
            [](MtmdContextParamsW& s, int v){ s.p.flash_attn_type = (llama_flash_attn_type) v; })
        .def_prop_rw("image_min_tokens",
            [](MtmdContextParamsW& s){ return s.p.image_min_tokens; },
            [](MtmdContextParamsW& s, int v){ s.p.image_min_tokens = v; })
        .def_prop_rw("image_max_tokens",
            [](MtmdContextParamsW& s){ return s.p.image_max_tokens; },
            [](MtmdContextParamsW& s, int v){ s.p.image_max_tokens = v; })
        .def_prop_rw("warmup",
            [](MtmdContextParamsW& s){ return (bool) s.p.warmup; },
            [](MtmdContextParamsW& s, bool v){ s.p.warmup = v; })
        .def_prop_rw("batch_max_tokens",
            [](MtmdContextParamsW& s){ return s.p.batch_max_tokens; },
            [](MtmdContextParamsW& s, int v){ s.p.batch_max_tokens = v; },
            "Soft cap on output tokens per MtmdBatch encode; the first chunk is always added.");

    // -------------------------------------------------------------------------
    // MtmdBitmap
    // -------------------------------------------------------------------------
    nb::class_<MtmdBitmapW> bitmap_cls(m, "MtmdBitmap",
        "Decoded image (HxWxRGB) or audio (1D float samples) buffer fed to MtmdContext.tokenize. "
        "Construct via create_image / create_audio / from_file / from_buffer.");
    bitmap_cls
        .def(nb::init<>())
        .def_static("create_image",
            [](int width, int height, nb::bytes data){
                if (width < 0 || height < 0) {
                    PyErr_SetString(PyExc_OverflowError,
                        "image width and height must be non-negative");
                    throw nb::python_error();
                }
                size_t expected = (size_t) width * height * 3;
                if (data.size() != expected)
                    throw std::invalid_argument(
                        "RGB image data must be width*height*3 bytes; got " +
                        std::to_string(data.size()) + " (expected " +
                        std::to_string(expected) + ")");
                auto* w = new MtmdBitmapW();
                w->ptr = mtmd_bitmap_init((uint32_t) width, (uint32_t) height,
                                          (const unsigned char*) data.c_str());
                if (!w->ptr) {
                    delete w;
                    throw std::runtime_error("Failed to create image bitmap");
                }
                w->owner = true;
                return inferna::own(w);
            }, "width"_a, "height"_a, "data"_a)
        .def_static("create_audio",
            [](std::vector<float> samples){
                auto* w = new MtmdBitmapW();
                w->ptr = mtmd_bitmap_init_from_audio(samples.size(), samples.data());
                if (!w->ptr) {
                    delete w;
                    throw std::runtime_error("Failed to create audio bitmap");
                }
                w->owner = true;
                return inferna::own(w);
            }, "samples"_a)
        .def_static("from_file",
            [](nb::object ctx_obj, const std::string& file_path){
                // File-existence check runs first so callers passing None or
                // a real ctx both get FileNotFoundError when the path is
                // missing, before the ctx-required code path.
                nb::module_ os = nb::module_::import_("os");
                if (!nb::cast<bool>(os.attr("path").attr("exists")(file_path))) {
                    PyErr_SetString(PyExc_FileNotFoundError,
                        ("File not found: " + file_path).c_str());
                    throw nb::python_error();
                }
                if (ctx_obj.is_none())
                    throw std::invalid_argument(
                        "mtmd_ctx must be an MtmdContext instance, got None");
                if (!nb::isinstance<MtmdContextW>(ctx_obj)) {
                    PyErr_SetString(PyExc_TypeError, "mtmd_ctx must be an MtmdContext");
                    throw nb::python_error();
                }
                MtmdContextW& ctx = nb::cast<MtmdContextW&>(ctx_obj);
                ctx.ensure_valid();
                auto* w = new MtmdBitmapW();
                w->ptr = mtmd_helper_bitmap_init_from_file(
                    ctx.ptr, file_path.c_str(), /*placeholder=*/false,
                    mtmd_helper_init_opt_default()).bitmap;
                if (!w->ptr) {
                    delete w;
                    throw std::runtime_error("Failed to load bitmap from file: " + file_path);
                }
                w->owner = true;
                return inferna::own(w);
            }, "mtmd_ctx"_a.none(), "file_path"_a)
        .def_static("from_buffer",
            [](MtmdContextW& ctx, nb::bytes data){
                ctx.ensure_valid();
                auto* w = new MtmdBitmapW();
                w->ptr = mtmd_helper_bitmap_init_from_buf(ctx.ptr,
                            (const unsigned char*) data.c_str(), data.size(),
                            /*placeholder=*/false,
                            mtmd_helper_init_opt_default()).bitmap;
                if (!w->ptr) {
                    delete w;
                    throw std::runtime_error("Failed to load bitmap from buffer");
                }
                w->owner = true;
                return inferna::own(w);
            }, "mtmd_ctx"_a, "data"_a)
        .def_prop_ro("width", [](MtmdBitmapW& s){
            if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
            return mtmd_bitmap_get_nx(s.ptr);
        })
        .def_prop_ro("height", [](MtmdBitmapW& s){
            if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
            return mtmd_bitmap_get_ny(s.ptr);
        })
        .def_prop_ro("data", [](MtmdBitmapW& s){
            if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
            const unsigned char* d = mtmd_bitmap_get_data(s.ptr);
            size_t n = mtmd_bitmap_get_n_bytes(s.ptr);
            return nb::bytes((const char*) d, n);
        })
        .def_prop_ro("is_audio", [](MtmdBitmapW& s){
            if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
            return (bool) mtmd_bitmap_is_audio(s.ptr);
        })
        .def_prop_ro("is_voice", [](MtmdBitmapW& s){
            if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
            return (bool) mtmd_bitmap_is_voice(s.ptr);
        }, "True for a predefined-voice bitmap from MtmdContext.gen_audio_voice.")
        .def_prop_rw("id",
            [](MtmdBitmapW& s) -> inferna::OptTyped<std::string> {
                if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
                const char* id = mtmd_bitmap_get_id(s.ptr);
                return id ? nb::cast(std::string(id)) : nb::none();
            },
            [](MtmdBitmapW& s, const std::string& v){
                if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
                mtmd_bitmap_set_id(s.ptr, v.c_str());
            })
        .def("set_transcript", [](MtmdBitmapW& s, std::optional<std::string> text){
            if (!s.ptr) throw std::runtime_error("Bitmap not initialized");
            mtmd_bitmap_set_transcript(s.ptr, text ? text->c_str() : nullptr);
        }, "text"_a.none(),
           "Set the transcript of an audio bitmap; None clears it. Some TTS models use it to clone "
           "a speaker reference more closely. Upstream has no getter.");

    // -------------------------------------------------------------------------
    // MtmdInputChunk — non-owning; tied to MtmdInputChunks lifetime.
    // -------------------------------------------------------------------------
    nb::class_<MtmdInputChunkW>(m, "MtmdInputChunk",
        "Single chunk produced by MtmdContext.tokenize: text, image, or audio segment "
        "with token/position counts. Non-owning view tied to its parent MtmdInputChunks.")
        .def(nb::init<>())
        .def_prop_ro("type", [](MtmdInputChunkW& s){
            if (!s.ptr) throw std::runtime_error("Chunk not initialized");
            return (mtmd_input_chunk_type) mtmd_input_chunk_get_type(s.ptr);
        })
        .def_prop_ro("n_tokens", [](MtmdInputChunkW& s){
            if (!s.ptr) throw std::runtime_error("Chunk not initialized");
            return mtmd_input_chunk_get_n_tokens(s.ptr);
        })
        .def_prop_ro("n_pos", [](MtmdInputChunkW& s){
            if (!s.ptr) throw std::runtime_error("Chunk not initialized");
            return mtmd_input_chunk_get_n_pos(s.ptr);
        })
        .def_prop_ro("id", [](MtmdInputChunkW& s) -> inferna::OptTyped<std::string> {
            if (!s.ptr) throw std::runtime_error("Chunk not initialized");
            const char* id = mtmd_input_chunk_get_id(s.ptr);
            return id ? nb::cast(std::string(id)) : nb::none();
        })
        .def("get_text_tokens", [](MtmdInputChunkW& s){
            if (!s.ptr) throw std::runtime_error("Chunk not initialized");
            if (mtmd_input_chunk_get_type(s.ptr) != MTMD_INPUT_CHUNK_TYPE_TEXT)
                throw std::invalid_argument("This is not a text chunk");
            size_t n = 0;
            const llama_token* toks = mtmd_input_chunk_get_tokens_text(s.ptr, &n);
            std::vector<int> out;
            out.reserve(n);
            if (toks) for (size_t i = 0; i < n; ++i) out.push_back(toks[i]);
            return out;
        });

    // -------------------------------------------------------------------------
    // MtmdInputChunks — owning container, indexable.
    // -------------------------------------------------------------------------
    nb::class_<MtmdInputChunksW>(m, "MtmdInputChunks",
        "Owning, indexable container of MtmdInputChunk produced by MtmdContext.tokenize. "
        "Pass to MtmdContext.eval_chunks for evaluation against a LlamaContext.")
        .def(nb::init<>())
        .def("__len__", [](MtmdInputChunksW& s){
            return s.ptr ? mtmd_input_chunks_size(s.ptr) : (size_t) 0;
        })
        .def("__getitem__",
            [](nb::object self_obj, int64_t idx){
                MtmdInputChunksW& s = nb::cast<MtmdInputChunksW&>(self_obj);
                if (!s.ptr) throw std::runtime_error("Chunks not initialized");
                int64_t size = (int64_t) mtmd_input_chunks_size(s.ptr);
                if (idx < 0) idx += size;
                if (idx < 0 || idx >= size)
                    throw nb::index_error(("Index out of range: " +
                                            std::to_string(idx)).c_str());
                auto* w = new MtmdInputChunkW();
                w->ptr = mtmd_input_chunks_get(s.ptr, (size_t) idx);
                w->owner = false;
                w->parent = self_obj;
                return inferna::own(w);
            })
        .def_prop_ro("total_tokens", [](MtmdInputChunksW& s){
            return s.ptr ? mtmd_helper_get_n_tokens(s.ptr) : (size_t) 0;
        })
        .def_prop_ro("total_positions", [](MtmdInputChunksW& s){
            return s.ptr ? mtmd_helper_get_n_pos(s.ptr) : (llama_pos) 0;
        });

    // -------------------------------------------------------------------------
    // MtmdContext
    // -------------------------------------------------------------------------
    nb::class_<MtmdContextW>(m, "MtmdContext",
        "Multimodal projector context: tokenizes text + bitmaps into chunks and "
        "evaluates them into a LlamaContext. Construct from a .mmproj file plus a LlamaModel.")
        .def("__init__",
             [](MtmdContextW* self, const std::string& mmproj_path,
                nb::object llama_model, std::optional<MtmdContextParamsW*> params) {
                 nb::module_ os = nb::module_::import_("os");
                 if (!nb::cast<bool>(os.attr("path").attr("exists")(mmproj_path)))
                     throw std::invalid_argument(
                         "Multimodal projector file not found: " + mmproj_path);
                 new (self) MtmdContextW();
                 self->model_obj = llama_model;
                 ::llama_model* model_ptr = inferna::unwrap_model(llama_model);

                 MtmdContextParamsW default_params;
                 MtmdContextParamsW* p = params && *params ? *params : &default_params;
                 mtmd_context_params cp = p->p;
                 {
                     nb::gil_scoped_release nogil;  // projector load and warmup take seconds
                     self->ptr = mtmd_init_from_file(mmproj_path.c_str(), model_ptr, cp);
                 }
                 if (!self->ptr)
                     throw std::runtime_error(
                         "Failed to initialize mtmd context from: " + mmproj_path);
             },
             "mmproj_path"_a, "llama_model"_a, "params"_a = nb::none())
        .def("close", [](MtmdContextW& s){
            inferna::BusyScope busy(s.busy, MtmdContextW::kBusyMsg);
            if (s.ptr) { mtmd_free(s.ptr); s.ptr = nullptr; }
        })
        .def_prop_ro("is_valid", [](MtmdContextW& s){ return s.ptr != nullptr; })
        .def_prop_ro("supports_vision", [](MtmdContextW& s){
            inferna::Use use(s);
            return (bool) mtmd_support_vision(s.ptr);
        })
        .def_prop_ro("supports_audio", [](MtmdContextW& s){
            inferna::Use use(s);
            return (bool) mtmd_support_audio(s.ptr);
        })
        .def_prop_ro("audio_sample_rate", [](MtmdContextW& s){
            inferna::Use use(s);
            return mtmd_get_audio_sample_rate(s.ptr);
        })
        .def_prop_ro("uses_non_causal", [](MtmdContextW& s){
            inferna::Use use(s);
            return (bool) mtmd_decode_use_non_causal(s.ptr, nullptr);
        })
        .def_prop_ro("uses_mrope", [](MtmdContextW& s){
            inferna::Use use(s);
            return (bool) mtmd_decode_use_mrope(s.ptr);
        })
        .def_prop_ro("media_marker", [](MtmdContextW& s){
            inferna::Use use(s);
            return std::string(mtmd_get_marker(s.ptr));
        }, "Marker that tokenize() replaces with each bitmap, as set in MtmdContextParams.")
        .def_prop_ro("capabilities", [](MtmdContextW& s){
            inferna::Use use(s);
            mtmd_helper_cap c = mtmd_helper_get_capabilities(inferna::unwrap_model(s.model_obj), s.ptr);
            nb::dict d;
            d["chat"] = c.chat; d["vision"] = c.vision; d["audio"] = c.audio; d["video"] = c.video;
            d["audio_stream"] = c.audio_stream; d["audio_duplex"] = c.audio_duplex; d["text_gen"] = c.text_gen;
            d["audio_gen"] = c.audio_gen; d["audio_gen_spk_ref"] = c.audio_gen_spk_ref;
            return d;
        }, "Model/mmproj capabilities as a dict of bools. ``video`` is also False when "
           "the build lacks MTMD_VIDEO; ``audio_duplex`` means the model speaks while it listens "
           "(e.g. Hibiki); ``audio_gen_spk_ref`` means voice cloning from a speaker reference.")
        .def("model_can_chat", [](MtmdContextW& s, nb::object llama_ctx){
            inferna::Use use(s);
            inferna::CtxUse lctx(llama_ctx);
            return mtmd_helper_get_capabilities(llama_get_model(lctx.ptr), s.ptr).chat;
        }, "llama_ctx"_a, "False for a TTS-only model: one that generates audio and has no chat template.")
        .def_prop_ro("gen_audio_info", [](MtmdContextW& s){
            inferna::Use use(s);
            mtmd_gen_audio_info inf = mtmd_gen_audio_get_info(s.ptr);
            nb::dict d;
            d["type"] = inf.type;
            d["sample_rate"] = inf.sample_rate;
            d["n_channels"] = inf.n_channels;
            d["model_variant"] = inf.model_variant ? nb::cast(std::string(inf.model_variant)) : nb::none();
            d["n_voices"] = inf.n_voices;
            return d;
        }, "Audio generation pipeline: ``type`` (MtmdGenAudioType), ``sample_rate``, "
           "``n_channels`` (gen-audio PCM can be interleaved stereo), ``model_variant``, ``n_voices``.")
        .def("gen_audio_g2p", [](MtmdContextW& s, const std::string& word) -> inferna::OptTyped<std::string> {
            inferna::Use use(s);
            // -1: buffer too small; upstream gives no size hint
            for (size_t cap = 256; cap <= (1u << 20); cap *= 4) {
                std::vector<char> buf(cap);
                int32_t n = mtmd_gen_audio_g2p(s.ptr, word.c_str(), buf.data(), buf.size());
                if (n == 0) return nb::none();
                if (n > 0) return nb::cast(std::string(buf.data(), n));
            }
            throw std::runtime_error("g2p output for '" + word + "' exceeds 1 MiB");
        }, "word"_a,
           "Pronunciation of ``word`` from the mmproj's letter-to-sound model, phonemes separated by "
           "spaces. None if the model has no letter-to-sound model or no pronunciation for ``word``.")
        .def("gen_audio_voices", [](MtmdContextW& s){
            inferna::Use use(s);
            return voice_names(s.ptr);
        }, "Names of the predefined voices of the audio generation pipeline; empty if none.")
        .def("gen_audio_voice", [](MtmdContextW& s, const std::string& name){
            inferna::Use use(s);
            mtmd_bitmap* bmp = mtmd_gen_audio_get_voice(s.ptr, name.c_str());
            if (!bmp) {
                std::string avail;
                for (const auto& n : voice_names(s.ptr)) avail += (avail.empty() ? "'" : ", '") + n + "'";
                throw std::invalid_argument("unknown voice '" + name + "'; available: [" + avail + "]");
            }
            return own_bitmap(bmp);
        }, "name"_a,
           "Predefined voice as a bitmap, to pass as ``speaker`` to MtmdAudioGenerator.set_input. "
           "Names match case-insensitively. Raises ValueError for an unknown name.")
        .def("batch", [](nb::object self_obj){
            MtmdContextW& s = nb::cast<MtmdContextW&>(self_obj);
            inferna::Use use(s);
            auto* w = new MtmdBatchW();
            w->ptr = mtmd_batch_init(s.ptr);
            if (!w->ptr) { delete w; throw std::runtime_error("Failed to create mtmd batch"); }
            w->ctx_ref = self_obj;
            return inferna::own(w);
        }, "Create an MtmdBatch for encoding several media chunks in one pass.")
        .def("open_video",
            [](nb::object self_obj, const std::string& path, float fps_target,
               std::optional<std::string> ffmpeg_bin_dir, int64_t timestamp_interval_ms, bool no_soundtrack){
                MtmdContextW& s = nb::cast<MtmdContextW&>(self_obj);
                inferna::Use use(s);
                nb::module_ os = nb::module_::import_("os");
                if (!nb::cast<bool>(os.attr("path").attr("exists")(path))) {
                    PyErr_SetString(PyExc_FileNotFoundError, ("Video file not found: " + path).c_str());
                    throw nb::python_error();
                }
                auto params = video_params(fps_target, ffmpeg_bin_dir, timestamp_interval_ms, no_soundtrack);
                mtmd_helper_video* vid;
                {
                    nb::gil_scoped_release nogil;
                    vid = mtmd_helper_video_init(s.ptr, path.c_str(), params);
                }
                return wrap_video(vid, self_obj, ": " + path);
            },
            "path"_a, "fps_target"_a = 0.0f, "ffmpeg_bin_dir"_a.none() = nb::none(),
            "timestamp_interval_ms"_a = 0, "no_soundtrack"_a = false,
            "Open a video file as an MtmdVideo stream of frames and timestamp text. Needs ffmpeg "
            "and ffprobe. fps_target <= 0 uses the helper default (4 fps); timestamp_interval_ms "
            "<= 0 uses the helper default (5000 ms). no_soundtrack drops the audio that models such "
            "as LFM3-Omni otherwise receive after each frame group.")
        .def("open_video_buffer",
            [](nb::object self_obj, nb::bytes data, float fps_target,
               std::optional<std::string> ffmpeg_bin_dir, int64_t timestamp_interval_ms, bool no_soundtrack){
                MtmdContextW& s = nb::cast<MtmdContextW&>(self_obj);
                inferna::Use use(s);
                if (data.size() == 0) throw std::invalid_argument("video data is empty");
                auto params = video_params(fps_target, ffmpeg_bin_dir, timestamp_interval_ms, no_soundtrack);
                mtmd_helper_video* vid;
                {
                    nb::gil_scoped_release nogil;  // mtmd copies the buffer; bytes are immutable
                    vid = mtmd_helper_video_init_from_buf(
                        s.ptr, (const unsigned char*) data.c_str(), data.size(), params);
                }
                return wrap_video(vid, self_obj, " from buffer");
            },
            "data"_a, "fps_target"_a = 0.0f, "ffmpeg_bin_dir"_a.none() = nb::none(),
            "timestamp_interval_ms"_a = 0, "no_soundtrack"_a = false,
            "As open_video, from in-memory video bytes. ffmpeg reads them from a pipe, so seeking "
            "decodes and discards frames.")
        .def("tokenize",
            [](MtmdContextW& s, const std::string& text,
               std::vector<MtmdBitmapW*> bitmaps,
               bool add_special, bool parse_special){
                inferna::Use use(s);

                mtmd_input_text input_text{};
                input_text.text          = text.c_str();
                input_text.text_len      = text.size();
                input_text.add_special   = add_special;
                input_text.parse_special = parse_special;

                std::vector<const mtmd_bitmap*> ptrs;
                ptrs.reserve(bitmaps.size());
                for (MtmdBitmapW* b : bitmaps) {
                    if (!b || !b->ptr)
                        throw std::invalid_argument("Bitmap is null or freed");
                    ptrs.push_back(b->ptr);
                }

                auto* chunks = new MtmdInputChunksW();
                int32_t rc;
                {
                    nb::gil_scoped_release nogil;  // image preprocessing
                    rc = mtmd_tokenize(s.ptr, chunks->ptr, &input_text,
                                       ptrs.empty() ? nullptr : ptrs.data(),
                                       ptrs.size());
                }
                if (rc != 0) {
                    delete chunks;
                    if (rc == 1)
                        throw std::invalid_argument(
                            "Number of bitmaps does not match number of markers in text");
                    if (rc == 2)
                        throw std::runtime_error("Image preprocessing error");
                    throw std::runtime_error(
                        "Tokenization failed with error code: " + std::to_string(rc));
                }
                return inferna::own(chunks);
            },
            "text"_a, "bitmaps"_a, "add_special"_a = true, "parse_special"_a = true)
        .def("encode_chunk", [](MtmdContextW& s, MtmdInputChunkW& chunk){
            inferna::Use use(s);
            if (!chunk.ptr) throw std::invalid_argument("chunk is not initialized");
            int32_t rc;
            {
                nb::gil_scoped_release nogil;  // runs the vision/audio encoder
                rc = mtmd_encode_chunk(s.ptr, chunk.ptr);
            }
            s.encoded_tokens = rc == 0 ? mtmd_input_chunk_get_n_tokens(chunk.ptr) : 0;
            return rc;
        })
        .def("get_output_embeddings",
            [](MtmdContextW& s, int n_tokens, int n_embd){
                inferna::Use use(s);
                // Flat row-major (n_tokens * n_embd) matches LlamaContext.get_logits.
                // Returning nb::list[nb::list[float]] would allocate one PyFloat per
                // element — 2.4M allocations for a typical CLIP projector.
                s.ensure_valid();
                // The buffer holds the last encoded chunk: n_tokens rows of the text
                // model's n_embd_inp floats. Larger values read past it.
                check_n_embd_inp(s, n_embd);
                if (n_tokens < 0 || (size_t) n_tokens > s.encoded_tokens)
                    throw std::invalid_argument("n_tokens must be in [0, " + std::to_string(s.encoded_tokens)
                                                + "] (the last encoded chunk), got " + std::to_string(n_tokens));
                float* embd = mtmd_get_output_embd(s.ptr);
                if (!embd) throw std::runtime_error("No embeddings available");
                return inferna::owned_memview(embd, {(size_t) n_tokens * (size_t) n_embd});
            }, "n_tokens"_a, "n_embd"_a,
            "Output embeddings of the last encoded chunk, flat row-major. n_embd is the "
            "text model's input embedding width, LlamaModel.n_embd_inp.")
        .def("eval_chunks",
            [](MtmdContextW& s, nb::object llama_ctx,
               MtmdInputChunksW& chunks, int n_past, int seq_id,
               std::optional<int32_t> n_batch_opt, bool logits_last){
                inferna::Use use(s);
                inferna::CtxUse lctx(llama_ctx);
                ::llama_context* ctx_ptr = lctx.ptr;
                int32_t n_batch = n_batch_opt ? *n_batch_opt : (int32_t) llama_n_batch(ctx_ptr);
                if (n_batch <= 0) throw std::invalid_argument("n_batch must be positive");
                // the helper decodes text in batches of n_batch; llama_decode asserts the context's n_batch
                if ((uint32_t) n_batch > llama_n_batch(ctx_ptr))
                    throw std::invalid_argument("n_batch=" + std::to_string(n_batch) + " exceeds the context's n_batch="
                                                + std::to_string(llama_n_batch(ctx_ptr)));
                // A non-causal media chunk (gemma3) must be decoded in one ubatch:
                // split, its tokens cannot attend to each other; over n_ubatch
                // llama.cpp aborts the process.
                size_t limit = std::min<size_t>((size_t) n_batch, llama_n_ubatch(ctx_ptr));
                for (size_t i = 0; i < mtmd_input_chunks_size(chunks.ptr); ++i) {
                    const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks.ptr, i);
                    if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
                    if (!mtmd_decode_use_non_causal(s.ptr, c)) continue;
                    size_t n = mtmd_input_chunk_get_n_tokens(c);
                    if (n > limit) throw std::invalid_argument(
                        "chunk " + std::to_string(i) + " needs " + std::to_string(n) +
                        " tokens in one batch because this model uses non-causal attention on "
                        "media (n_batch=" + std::to_string(n_batch) + ", n_ubatch=" +
                        std::to_string(llama_n_ubatch(ctx_ptr)) + "); raise both to at least " +
                        std::to_string(n) + ", or lower MtmdContextParams.image_max_tokens");
                }
                llama_pos new_n_past = 0;
                int32_t rc;
                {
                    nb::gil_scoped_release nogil;  // encoder plus llama_decode for every chunk
                    rc = mtmd_helper_eval_chunks(
                        s.ptr, ctx_ptr, chunks.ptr, (llama_pos) n_past,
                        (llama_seq_id) seq_id, n_batch, logits_last, &new_n_past);
                }
                if (rc != 0)
                    throw std::runtime_error(
                        "Chunk evaluation failed with error code: " + std::to_string(rc));
                return new_n_past;
            },
            "llama_ctx"_a, "chunks"_a, "n_past"_a = 0, "seq_id"_a = 0,
            "n_batch"_a = nb::none(), "logits_last"_a = true,
            "Decode chunks into llama_ctx; n_batch defaults to the context's n_batch.");

    // -------------------------------------------------------------------------
    // MtmdBatch
    // -------------------------------------------------------------------------
    nb::class_<MtmdBatchW>(m, "MtmdBatch",
        "Encodes several media chunks in one mmproj pass. Create via MtmdContext.batch(). "
        "Keeps each added chunk's MtmdInputChunks alive until close().")
        .def("add_chunk", [](MtmdBatchW& s, nb::object chunk_obj){
            ChildUse use(s);
            MtmdInputChunkW& chunk = nb::cast<MtmdInputChunkW&>(chunk_obj);
            if (!chunk.ptr) throw std::runtime_error("Chunk not initialized");
            int32_t rc = mtmd_batch_add_chunk(s.ptr, chunk.ptr);
            if (rc == 0) { s.chunk_refs.push_back(chunk_obj); return; }
            if (rc == 2) throw std::invalid_argument(
                "Chunk does not fit in the batch; encode the batch and start a new one");
            if (rc == 3) throw std::invalid_argument(
                "Chunk cannot be batched with the chunks already added "
                "(incompatible media type or geometry); use a separate batch");
            throw std::invalid_argument("Failed to add chunk to batch (error " + std::to_string(rc) +
                                        "); note that text chunks are not accepted");
        }, "chunk"_a, "Add a media chunk. Raises ValueError for a text chunk or one that does not fit.")
        .def("encode", [](MtmdBatchW& s){
            ChildUse use(s);
            int32_t rc;
            {
                nb::gil_scoped_release nogil;
                rc = mtmd_batch_encode(s.ptr);
            }
            if (rc != 0) throw std::runtime_error("Batch encoding failed with error code: " + std::to_string(rc));
        }, "Run the projector over every chunk added so far.")
        .def("get_output_embd", [](MtmdBatchW& s, MtmdInputChunkW& chunk, int n_embd){
            ChildUse use(s);
            if (!chunk.ptr) throw std::runtime_error("Chunk not initialized");
            check_n_embd_inp(nb::cast<MtmdContextW&>(s.ctx_ref), n_embd);
            const float* embd = mtmd_batch_get_output_embd(s.ptr, chunk.ptr);
            if (!embd) throw std::runtime_error(
                "No output embeddings for this chunk; was it added to the batch and was encode() called?");
            return inferna::owned_memview(embd, {mtmd_input_chunk_get_n_tokens(chunk.ptr) * (size_t) n_embd});
        }, "chunk"_a, "n_embd"_a,
           "Embeddings of ``chunk`` from the last encode(), flat row-major (n_tokens * n_embd), "
           "as MtmdContext.get_output_embeddings. n_embd is LlamaModel.n_embd_inp.")
        .def("close", [](MtmdBatchW& s){ inferna::BusyScope busy(s.busy, kChildBusyMsg); s.close(); }, "Release the native batch. Idempotent.")
        .def("__enter__", [](nb::object self){ return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](MtmdBatchW& s, nb::args){
            inferna::BusyScope busy(s.busy, kChildBusyMsg);
            s.close();
            return false;
        });

    // -------------------------------------------------------------------------
    // MtmdVideo
    // -------------------------------------------------------------------------
    nb::class_<MtmdVideoW>(m, "MtmdVideo",
        "Video file decoded via ffmpeg into image bitmaps plus timestamp text. Create via "
        "MtmdContext.open_video(). Iterating yields ('image' or 'audio', MtmdBitmap) or ('text', str).")
        .def_prop_ro("info", [](MtmdVideoW& s){
            ChildUse use(s);
            mtmd_helper_video_info inf = mtmd_helper_video_get_info(s.ptr);
            nb::dict d;
            d["width"] = inf.width; d["height"] = inf.height;
            d["fps"] = inf.fps; d["n_frames"] = inf.n_frames;
            return d;
        }, "``width``, ``height``, effective ``fps``, and estimated ``n_frames`` (-1 if unknown).")
        .def("read_next", [](MtmdVideoW& s) -> inferna::OptTyped<nb::typed<nb::tuple, nb::str, nb::any>> {
            ChildUse use(s);
            mtmd_bitmap* bmp = nullptr;
            char* text = nullptr;
            int32_t rc;
            {
                nb::gil_scoped_release nogil;
                rc = mtmd_helper_video_read_next(s.ptr, &bmp, &text);
            }
            if (rc == -1) return nb::none();
            if (rc != 0) throw std::runtime_error("Video read failed with error code: " + std::to_string(rc));
            // LFM3-Omni gets each frame group's soundtrack as an audio bitmap
            if (bmp) return nb::make_tuple(mtmd_bitmap_is_audio(bmp) ? "audio" : "image", own_bitmap(bmp));
            if (text) {
                std::string t(text);
                free(text);  // allocated by strdup/malloc
                return nb::make_tuple("text", t);
            }
            return nb::none();
        }, "Next ``(kind, value)`` item, or None at end of stream.")
        .def("__iter__", [](nb::object self){ return self; }, nb::sig("def __iter__(self) -> typing.Self"))
        .def("__next__", [](nb::object self) -> inferna::Typed<nb::typed<nb::tuple, nb::str, nb::any>> {
            nb::object item = self.attr("read_next")();
            if (item.is_none()) throw nb::stop_iteration();
            return item;
        })
        .def("close", [](MtmdVideoW& s){ inferna::BusyScope busy(s.busy, kChildBusyMsg); s.close(); }, "Release the native video reader. Idempotent.")
        .def("__enter__", [](nb::object self){ return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](MtmdVideoW& s, nb::args){
            inferna::BusyScope busy(s.busy, kChildBusyMsg);
            s.close();
            return false;
        });

    // -------------------------------------------------------------------------
    // MtmdResampler
    // -------------------------------------------------------------------------
    nb::class_<MtmdResamplerW>(m, "MtmdResampler",
        "Streaming resampler for raw mono float32 PCM. Filter state carries across process() "
        "calls, so use one instance per stream, e.g. to convert capture-rate audio to "
        "MtmdContext.audio_sample_rate.")
        .def("__init__", [](MtmdResamplerW* self, int32_t rate_in, int32_t rate_out){
            if (rate_in <= 0 || rate_out <= 0)
                throw std::invalid_argument("sample rates must be > 0, got " + std::to_string(rate_in) +
                                            " -> " + std::to_string(rate_out));
            new (self) MtmdResamplerW();
            self->ptr = mtmd_helper_resampler_init(rate_in, rate_out);
            if (!self->ptr)
                throw std::runtime_error("Failed to initialize resampler " + std::to_string(rate_in) +
                                         " -> " + std::to_string(rate_out));
            self->rate_in = rate_in;
            self->rate_out = rate_out;
        }, "rate_in"_a, "rate_out"_a)
        .def_ro("rate_in", &MtmdResamplerW::rate_in)
        .def_ro("rate_out", &MtmdResamplerW::rate_out)
        .def("process", [](MtmdResamplerW& s, std::vector<float> samples) -> inferna::Typed<inferna::ArrayFloatName> {
            inferna::BusyScope busy(s.busy, kChildBusyMsg);
            if (!s.ptr) throw std::runtime_error("Resampler is closed");
            const float* out = nullptr;
            int64_t n_out = mtmd_helper_resampler_process(
                s.ptr, samples.empty() ? nullptr : samples.data(), samples.size(), &out);
            if (n_out < 0)
                throw std::runtime_error("Resampling failed with error code: " + std::to_string(n_out));
            // out may alias the input (equal rates) or an internal buffer reused next call
            nb::bytes raw(n_out > 0 ? (const char*) out : "", (size_t) n_out * sizeof(float));
            return nb::module_::import_("array").attr("array")("f", raw);
        }, "samples"_a,
           "Resample one chunk of float32 samples (any float sequence, e.g. array('f')). Returns "
           "array('f'), which may be empty while the filter fills.")
        .def("close", [](MtmdResamplerW& s){ inferna::BusyScope busy(s.busy, kChildBusyMsg); s.close(); }, "Release the native resampler. Idempotent.")
        .def("__enter__", [](nb::object self){ return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](MtmdResamplerW& s, nb::args){
            inferna::BusyScope busy(s.busy, kChildBusyMsg);
            s.close();
            return false;
        });

    // -------------------------------------------------------------------------
    // MtmdAudioGenerator
    // -------------------------------------------------------------------------
    nb::class_<MtmdAudioGeneratorW>(m, "MtmdAudioGenerator",
        "Audio generation (TTS) from a backbone LlamaContext and an mmproj. EXPERIMENTAL upstream. "
        "The caller samples a backbone token per frame and passes it to step_gen(). The "
        "LlamaContext must output embeddings (set_embeddings_mode(True)).")
        .def("__init__", [](MtmdAudioGeneratorW* self, nb::object llama_ctx, nb::object mtmd_ctx){
            MtmdContextW& m_ctx = nb::cast<MtmdContextW&>(mtmd_ctx);
            inferna::BusyScope m_busy(m_ctx.busy, MtmdContextW::kBusyMsg);
            if (!m_ctx.ptr) throw std::runtime_error("MtmdContext is closed");
            if (mtmd_gen_audio_get_info(m_ctx.ptr).type == MTMD_GEN_AUDIO_TYPE_NONE)
                throw std::invalid_argument("mmproj does not support audio generation");
            std::optional<inferna::CtxUse> l_use;
            try { l_use.emplace(llama_ctx); }
            catch (const std::invalid_argument&) { throw std::runtime_error("LlamaContext is closed"); }
            ::llama_context* lctx = l_use->ptr;
            new (self) MtmdAudioGeneratorW();
            self->ptr = mtmd_helper_gen_audio_init(lctx, m_ctx.ptr);
            if (!self->ptr) throw std::runtime_error("Failed to initialize audio generator");
            self->lctx = lctx;
            self->llama_ctx_ref = llama_ctx;
            self->mtmd_ctx_ref = mtmd_ctx;
        }, "llama_ctx"_a, "mtmd_ctx"_a)
        .def("set_input",
            [](MtmdAudioGeneratorW& s, const std::string& prompt, nb::object speaker_obj,
               std::optional<std::string> lang, int top_k, float top_p, float temp, uint32_t seed,
               bool wav, bool stream, int32_t n_past, mtmd_helper_gen_audio_out_mode out_mode,
               std::optional<std::string> speaker_text, std::optional<float> speed, std::optional<float> loudness,
               std::optional<float> cfg_scale, std::optional<int32_t> flow_steps){
                if (n_past < 0) throw std::invalid_argument("n_past must be >= 0");
                // upstream reads out_mode only when continuing a sequence
                if (n_past == 0 && out_mode != MTMD_HELPER_GEN_AUDIO_OUT_AUTO)
                    throw std::invalid_argument("out_mode requires n_past > 0");
                ChildUse use(s);
                MtmdBitmapW* speaker = speaker_obj.is_none() ? nullptr : &nb::cast<MtmdBitmapW&>(speaker_obj);
                if (speaker && !speaker->ptr) throw std::invalid_argument("speaker bitmap is freed");
                // start from upstream defaults so fields added upstream are initialized
                mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
                inp.seq_id = 0;
                inp.prompt = prompt.c_str();
                inp.prompt_len = prompt.size();
                inp.speaker_ref = speaker ? speaker->ptr : nullptr;
                inp.lang = (lang && !lang->empty()) ? lang->c_str() : nullptr;
                inp.top_k = top_k;
                inp.top_p = top_p;
                inp.temp = temp;
                inp.seed = seed;
                inp.out_type = wav ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV : MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
                inp.stream = stream;
                inp.n_past = n_past;
                inp.out_mode = out_mode;
                // upstream reads speaker_ref_text only inside set_input
                if (speaker_text && !speaker_text->empty()) inp.speaker_ref_text = speaker_text->c_str();
                if (speed) inp.speed = *speed;
                if (loudness) inp.loudness = *loudness;
                if (cfg_scale) inp.cfg_scale = *cfg_scale;
                if (flow_steps) inp.flow_steps = *flow_steps;
                s.h_state = nullptr;
                s.prompt_done = false;
                int32_t rc;
                {
                    nb::gil_scoped_release nogil;
                    rc = mtmd_helper_gen_audio_set_input(s.ptr, &inp);
                }
                if (rc == 2) throw std::invalid_argument(
                    "Audio generator rejected the delivery settings (speed, loudness, cfg_scale or flow_steps): "
                    "out of range, or not supported by this model");
                if (rc != 0) throw std::runtime_error(
                    "Audio generator set_input failed with error code: " + std::to_string(rc) +
                    (n_past > 0 ? " (only LFM3-Audio can continue a sequence)" : ""));
            },
            "prompt"_a, "speaker"_a.none() = nb::none(), "lang"_a.none() = nb::none(),
            "top_k"_a = 0, "top_p"_a = 0.0f, "temp"_a = -1.0f, "seed"_a = 0xFFFFFFFFu, "wav"_a = true, "stream"_a = false,
            "n_past"_a = 0, "out_mode"_a = MTMD_HELPER_GEN_AUDIO_OUT_AUTO,
            "speaker_text"_a.none() = nb::none(), "speed"_a.none() = nb::none(), "loudness"_a.none() = nb::none(),
            "cfg_scale"_a.none() = nb::none(), "flow_steps"_a.none() = nb::none(),
            "Start a new utterance; discards any previous state. ``speaker`` is reference audio for "
            "voice cloning or a voice bitmap from MtmdContext.gen_audio_voice. top_k/top_p of 0 use "
            "the pipeline default; temp < 0 uses the model default and 0 is greedy, if the model supports it; "
            "seed 0xFFFFFFFF is random. ``wav`` selects 16-bit WAV over float32 "
            "PCM. With ``stream``, each get_output() returns only new audio; call flush() after the "
            "last step_gen(). n_past > 0 continues a sequence of that many positions with ``prompt`` as raw "
            "text, and out_mode picks what the response outputs (LFM3-Audio only). ``speaker_text`` is the "
            "transcript of ``speaker`` (Fish S2, Qwen3-TTS). ``speed`` (> 0), ``loudness`` (LUFS, < 0), "
            "``cfg_scale`` (> 0) and ``flow_steps`` ([1, 1024]) apply only to models that support them; None "
            "keeps the model default. Raises ValueError if upstream rejects a delivery setting.")
        .def_prop_ro("max_frames", [](MtmdAudioGeneratorW& s){
            ChildUse use(s);
            return mtmd_helper_gen_audio_max_frames(s.ptr);
        }, "Frame limit of the model, for a caller with none of its own; 0 means step_gen() stops by itself.")
        .def("step_prompt", [](MtmdAudioGeneratorW& s, int32_t n_batch){
            ChildUse use(s);
            if (n_batch <= 0) throw std::invalid_argument("n_batch must be positive");
            // the prompt is decoded n_batch tokens at a time; llama.cpp asserts the context's n_batch
            if ((uint32_t) n_batch > llama_n_batch(s.lctx))
                throw std::invalid_argument("n_batch=" + std::to_string(n_batch) + " exceeds the context's n_batch="
                                            + std::to_string(llama_n_batch(s.lctx)));
            int32_t rc;
            {
                nb::gil_scoped_release nogil;
                rc = mtmd_helper_gen_audio_step_prompt(s.ptr, n_batch);
            }
            if (rc < 0) throw std::runtime_error(
                "Audio generator prompt processing failed with error code: " + std::to_string(rc));
            if (rc == 0) s.prompt_done = true;
            return rc;
        }, "n_batch"_a, "Decode up to n_batch prompt tokens. Returns the number remaining.")
        .def("step_gen", [](MtmdAudioGeneratorW& s, int sampled){
            ChildUse use(s);
            if (!s.prompt_done) throw std::runtime_error("step_prompt() must return 0 before step_gen()");
            if (!s.h_state) {
                s.h_state = llama_get_embeddings_ith(s.lctx, -1);
                if (!s.h_state) throw std::runtime_error(
                    "No backbone embeddings; enable embeddings on the LlamaContext");
            }
            const float* h_next = nullptr;
            bool stop = false;
            int32_t rc;
            {
                nb::gil_scoped_release nogil;
                rc = mtmd_helper_gen_audio_step_gen(s.ptr, (llama_token) sampled, s.h_state, &h_next, &stop);
            }
            if (rc != 0) throw std::runtime_error(
                "Audio generator step_gen failed with error code: " + std::to_string(rc));
            s.h_state = h_next;
            return !stop && h_next != nullptr;
        }, "sampled"_a, "Generate one frame from a backbone token. Returns False when generation ends.")
        .def("next_is_text", [](MtmdAudioGeneratorW& s){
            ChildUse use(s);
            return (bool) mtmd_helper_gen_audio_next_is_text(s.ptr);
        }, "True if the next step_gen() takes a text token: sample it from the logits, then pass it. "
           "False if the step generates an audio frame (LFM3-Audio continuation).")
        .def("get_logit_bias", [](MtmdAudioGeneratorW& s){
            ChildUse use(s);
            size_t n = 0;
            const llama_logit_bias* b = mtmd_helper_gen_audio_get_logit_bias(s.ptr, &n);
            nb::list out;
            for (size_t i = 0; i < n; ++i) out.append(nb::make_tuple(b[i].token, b[i].bias));
            return out;
        }, "``(token, bias)`` pairs to apply when sampling text tokens, in the format of "
           "LlamaSampler.add_logit_bias; set by set_input.")
        .def("get_output", [](MtmdAudioGeneratorW& s){
            ChildUse use(s);
            int32_t sample_rate = 0;
            const char* data = nullptr;
            size_t len = 0;
            int32_t rc;
            {
                nb::gil_scoped_release nogil;
                rc = mtmd_helper_gen_audio_get_output(s.ptr, &sample_rate, &data, &len, nullptr);
            }
            if (rc != 0) throw std::runtime_error(
                "Audio generator get_output failed with error code: " + std::to_string(rc));
            return nb::bytes(len > 0 ? data : "", len);
        }, "Vocode the generated frames into WAV or float32 PCM bytes, per set_input(). "
           "In stream mode, returns only new audio.")
        .def("flush", [](MtmdAudioGeneratorW& s){
            ChildUse use(s);
            int32_t rc;
            {
                nb::gil_scoped_release nogil;
                rc = mtmd_helper_gen_audio_flush(s.ptr);
            }
            if (rc != 0) throw std::runtime_error(
                "Audio generator flush failed with error code: " + std::to_string(rc));
        }, "Vocode buffered frames now. In stream mode, call before the last get_output().")
        .def("reset", [](MtmdAudioGeneratorW& s){
            ChildUse use(s);
            mtmd_helper_gen_audio_reset(s.ptr);
            s.h_state = nullptr;
            s.prompt_done = false;
        }, "Discard the current utterance.")
        .def("close", [](MtmdAudioGeneratorW& s){ inferna::BusyScope busy(s.busy, kChildBusyMsg); s.close(); }, "Release the native generator. Idempotent.")
        .def("__enter__", [](nb::object self){ return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](MtmdAudioGeneratorW& s, nb::args){
            inferna::BusyScope busy(s.busy, kChildBusyMsg);
            s.close();
            return false;
        });

    // -------------------------------------------------------------------------
    // Module-level
    // -------------------------------------------------------------------------
    m.def("get_default_media_marker", [](){
        return std::string(mtmd_default_marker());
    }, "The default placeholder string (e.g. '<__media__>') marking media positions in input text.");

    m.def("get_media_meta", [](nb::bytes data) -> nb::object {
        mtmd_helper_media_meta meta{};
        int32_t rc;
        {
            nb::gil_scoped_release nogil;  // bytes are immutable; ffprobe may run for video
            rc = mtmd_helper_get_media_meta((const unsigned char*) data.c_str(), data.size(),
                                            mtmd_helper_init_opt_default(), &meta);
        }
        if (rc != 0) return nb::none();
        nb::dict d;
        d["type"] = meta.type;
        d["width"] = meta.width;
        d["height"] = meta.height;
        d["sample_rate"] = meta.sample_rate;
        d["duration"] = meta.duration;
        d["n_frames"] = meta.n_frames;
        return d;
    }, "data"_a,
       "Metadata of an image, audio or video file held in ``data``, without decoding it: ``type`` "
       "(MtmdMediaType), ``width``, ``height`` (image, video frame), ``sample_rate`` (audio, source "
       "rate), ``duration`` (audio, video; seconds, -1 if unknown) and ``n_frames`` (video; -1 if "
       "unknown). None if the format is not recognized. Video and webp need an MTMD_VIDEO build with "
       "ffprobe on PATH.");

    m.def("get_mmproj_caps", [](const std::string& mmproj_path){
        nb::module_ os = nb::module_::import_("os");
        if (!nb::cast<bool>(os.attr("path").attr("exists")(mmproj_path))) {
            PyErr_SetString(PyExc_FileNotFoundError,
                ("Multimodal projector file not found: " + mmproj_path).c_str());
            throw nb::python_error();
        }
        mtmd_caps c = mtmd_get_cap_from_file(mmproj_path.c_str());
        nb::dict d;
        d["vision"] = c.inp_vision; d["audio"] = c.inp_audio; d["gen_audio"] = c.gen_audio;
        return d;
    }, "mmproj_path"_a,
       "An mmproj file's ``vision`` and ``audio`` inputs and ``gen_audio`` (TTS) output, "
       "without loading a context.");
}
