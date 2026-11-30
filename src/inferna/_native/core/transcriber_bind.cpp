// nanobind bindings for core.Transcriber. A separate translation unit from
// bind.cpp: it sees whisper.cpp's headers, which conflict with llama.cpp's.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <memory>
#include <optional>

#include "common/busy_lock.hpp"
#include "common/typing.hpp"
#include "core/transcriber.hpp"
#include "module.hpp"

namespace nb = nanobind;
using namespace nb::literals;
namespace core = inferna::core;

namespace {

using Audio = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::str to_str(const std::string& s) {
    PyObject* o = PyUnicode_DecodeUTF8(s.data(), (Py_ssize_t) s.size(), "replace");
    if (!o) throw nb::python_error();
    return nb::steal<nb::str>(o);
}

struct TranscriberW {
    std::unique_ptr<core::Transcriber> t;
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "Transcriber is in use by another call; use one Transcriber per thread";
    void ensure_valid() const {
        if (!t) throw std::runtime_error("Transcriber has been closed");
    }
};

nb::object segment_obj(const core::Segment& s) {
    nb::object Segment = nb::module_::import_("inferna.core").attr("Segment");
    nb::list tokens;
    for (const auto& t : s.tokens)
        tokens.append(nb::make_tuple(t.id, to_str(t.text), t.p, t.t0_ms / 1000.0, t.t1_ms / 1000.0));
    return Segment(s.t0_ms / 1000.0, s.t1_ms / 1000.0, to_str(s.text), s.no_speech_prob, s.speaker_turn_next,
                   tokens);
}

}  // namespace

void inferna::init_core_transcriber(nb::module_& m) {
    nb::class_<TranscriberW>(m, "Transcriber",
        "Speech to text with a whisper.cpp model. One caller at a time: a concurrent call "
        "raises RuntimeError. cancel() may be called from any thread.")
        .def("__init__",
             [](TranscriberW* self, const std::string& path, bool use_gpu, bool flash_attn, int gpu_device) {
                 nb::module_::import_("inferna.utils.validation")
                     .attr("validate_whisper_file")(path, "kind"_a = "whisper model");
                 core::TranscriberOptions o;
                 o.use_gpu = use_gpu;
                 o.flash_attn = flash_attn;
                 o.gpu_device = gpu_device;
                 std::unique_ptr<core::Transcriber> t;
                 {
                     nb::gil_scoped_release nogil;
                     t = std::make_unique<core::Transcriber>(path, o);
                 }
                 new (self) TranscriberW();
                 self->t = std::move(t);
             },
             "path"_a, nb::kw_only(), "use_gpu"_a = true, "flash_attn"_a = true, "gpu_device"_a = 0)
        .def_prop_ro("is_multilingual", [](TranscriberW& w) { inferna::Use use(w); return w.t->is_multilingual(); })
        .def("transcribe",
             [](TranscriberW& w, Audio audio, const std::string& language, bool translate, int n_threads,
                int beam_size, int best_of, float temperature, bool fallback, std::optional<std::string> prompt,
                bool no_timestamps, bool token_timestamps, int max_len, bool split_on_word, float offset,
                std::optional<float> duration, float no_speech_threshold, bool suppress_nst,
                nb::object on_segment) -> inferna::Typed<inferna::TranscriptionName> {
                 inferna::Use use(w);
                 core::TranscribeOptions o;
                 o.language = language;
                 o.translate = translate;
                 if (n_threads == -1)
                     n_threads = nb::cast<int>(
                         nb::module_::import_("inferna.utils.platform").attr("physical_cores")());
                 o.n_threads = n_threads;
                 o.beam_size = beam_size;
                 o.best_of = best_of;
                 o.temperature = temperature;
                 o.temperature_inc = fallback ? 0.2f : 0.0f;
                 if (prompt) o.initial_prompt = *prompt;
                 o.no_timestamps = no_timestamps;
                 o.token_timestamps = token_timestamps;
                 o.max_len = max_len;
                 o.split_on_word = split_on_word;
                 if (offset < 0 || (duration && *duration < 0))
                     throw std::invalid_argument("offset and duration must be >= 0");
                 o.offset_ms = (int) (offset * 1000);
                 o.duration_ms = duration ? (int) (*duration * 1000) : 0;
                 o.no_speech_thold = no_speech_threshold;
                 o.suppress_nst = suppress_nst;

                 std::optional<nb::python_error> err;
                 core::SegmentSink sink;
                 if (!on_segment.is_none()) {
                     sink = [&](const core::Segment& s) {
                         nb::gil_scoped_acquire gil;
                         try {
                             on_segment(segment_obj(s));
                             return true;
                         } catch (nb::python_error& e) {
                             err.emplace(std::move(e));
                             return false;
                         }
                     };
                 }
                 core::TranscribeResult r;
                 {
                     nb::gil_scoped_release nogil;
                     r = w.t->transcribe(audio.data(), audio.shape(0), o, sink);
                 }
                 if (err) throw std::move(*err);
                 nb::list segs;
                 for (const auto& s : r.segments) segs.append(segment_obj(s));
                 return nb::module_::import_("inferna.core")
                     .attr("Transcription")(segs, r.language, r.cancelled);
             },
             "audio"_a, nb::kw_only(), "language"_a = "en", "translate"_a = false, "n_threads"_a = -1,
             "beam_size"_a = 0, "best_of"_a = 5, "temperature"_a = 0.0f, "fallback"_a = true,
             "prompt"_a = nb::none(), "no_timestamps"_a = false, "token_timestamps"_a = false, "max_len"_a = 0,
             "split_on_word"_a = false, "offset"_a = 0.0f, "duration"_a = nb::none(),
             "no_speech_threshold"_a = 0.6f, "suppress_nst"_a = false, "on_segment"_a = nb::none(),
             "Transcribe 16 kHz mono float32 audio (any 1-D buffer). language 'auto' detects it. "
             "beam_size > 1 selects beam search. offset and duration are in seconds. "
             "on_segment(segment) receives each segment as it is decoded; an exception it raises "
             "stops the run and is re-raised. Runs without the GIL.")
        .def("cancel", [](TranscriberW& w) {
            if (w.t) w.t->cancel();
        }, "Stop a running transcribe() from any thread; it returns with cancelled=True.")
        .def("close", [](TranscriberW& w) {
            inferna::BusyScope busy(w.busy, TranscriberW::kBusyMsg);
            w.t.reset();
        })
        .def_prop_ro("is_valid", [](TranscriberW& w) { return w.t != nullptr; })
        .def("__enter__", [](nb::object self) { return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](TranscriberW& w, nb::args) {
            inferna::BusyScope busy(w.busy, TranscriberW::kBusyMsg);
            w.t.reset();
        });
}
