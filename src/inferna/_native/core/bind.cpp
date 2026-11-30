// nanobind bindings for the inferna core (inferna._native.core).

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <chrono>
#include <memory>
#include <optional>

#include "ggml-backend.h"
#include "common/backend_loader.hpp"
#include "common/arrays.hpp"
#include "common/typing.hpp"
#include "common/busy_lock.hpp"
#include "core/chat_py.hpp"
#include "core/core.hpp"
#include "core/embedder.hpp"
#include "module.hpp"

namespace nb = nanobind;
using namespace nb::literals;
namespace core = inferna::core;

namespace {

using inferna::core::py::to_str;

int resolve_threads(int n) {
    if (n > 0) return n;
    if (n != -1) throw std::invalid_argument("thread counts must be > 0, or -1 for the physical core count");
    return nb::cast<int>(nb::module_::import_("inferna.utils.platform").attr("physical_cores")());
}

struct ModelW {
    std::shared_ptr<core::Model> m;
};

// The model frees the adapter; model_obj keeps it alive.
struct LoraAdapterW {
    llama_adapter_lora* ptr = nullptr;
    nb::object model_obj;
    std::string path;
};

struct SessionW {
    std::unique_ptr<core::Session> s;
    nb::object model_obj;
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "Session is in use by another call (another thread, or a callback re-entering it); "
        "use one Session per thread";
    void ensure_valid() const {
        if (!s) throw std::runtime_error("Session has been closed");
    }
};

struct EmbedderW {
    std::unique_ptr<core::Embedder> e;
    nb::object model_obj;
    inferna::Busy busy;
    static constexpr const char* kBusyMsg =
        "Embedder is in use by another call; use one Embedder per thread";
    void ensure_valid() const {
        if (!e) throw std::runtime_error("Embedder has been closed");
    }
};

// Owns a core::TokenStream and the Session's busy flag until the worker is joined.
struct TokenStreamW {
    std::unique_ptr<core::TokenStream> ts;
    nb::object session_obj;
    SessionW* session = nullptr;
    std::atomic<bool> holds_busy{false};
    std::atomic<bool> error_raised{false};

    void close() {
        ts->close();  // the worker never takes the GIL, so joining with it held cannot deadlock
        if (holds_busy.exchange(false)) session->busy.held.store(false, std::memory_order_release);
    }
    ~TokenStreamW() {
        if (ts) close();
    }
};

core::GenerateOptions make_options(std::optional<core::SamplerOptions>& sampling, int max_tokens,
                                   std::vector<std::string>& stop, bool add_special, bool parse_special,
                                   bool logprobs, int top_logprobs) {
    if (top_logprobs < 0) throw std::invalid_argument("top_logprobs must be >= 0");
    core::GenerateOptions o;
    if (sampling) o.sampling = *sampling;
    o.max_tokens = max_tokens;
    o.stop = std::move(stop);
    o.add_special = add_special;
    o.parse_special = parse_special;
    o.top_logprobs = (logprobs || top_logprobs > 0) ? top_logprobs : -1;
    return o;
}

nb::object logprob_obj(const core::TokenLogprob& lp) {
    nb::list top;
    for (const auto& t : lp.top) top.append(nb::make_tuple(t.token, to_str(t.piece), t.logprob));
    return nb::make_tuple(lp.token, to_str(lp.piece), lp.logprob, top);
}

}  // namespace

void inferna::init_core(nb::module_& m) {
    nb::exception<core::TemplateError>(m, "TemplateError", PyExc_RuntimeError);
    m.def("render_template",
          [](const std::string& source, nb::dict variables) {
              std::string vars = core::py::dumps(variables);
              std::string out;
              {
                  nb::gil_scoped_release nogil;
                  out = core::render_template(source, vars);
              }
              return to_str(out);
          },
          "source"_a, "variables"_a,
          "Render a Jinja template with llama.cpp's engine. Raises TemplateError when it fails.");

    auto model_cls = nb::class_<ModelW>(m, "Model",
        "A loaded model, immutable after load. Share one Model between any number of "
        "Sessions on any threads.")
        .def("__init__",
             [](ModelW* self, const std::string& path, int n_gpu_layers, int main_gpu, int split_mode,
                std::vector<float> tensor_split, bool use_mmap, bool use_mlock, bool vocab_only) {
                 nb::module_::import_("inferna.utils.validation")
                     .attr("validate_gguf_file")(path, "kind"_a = "GGUF model");
                 inferna::load_all_backends();
                 core::ModelOptions o;
                 o.n_gpu_layers = n_gpu_layers;
                 o.main_gpu = main_gpu;
                 o.split_mode = split_mode;
                 o.tensor_split = std::move(tensor_split);
                 o.use_mmap = use_mmap;
                 o.use_mlock = use_mlock;
                 o.vocab_only = vocab_only;
                 std::shared_ptr<core::Model> model;
                 {
                     nb::gil_scoped_release nogil;
                     model = std::make_shared<core::Model>(path, o);
                 }
                 new (self) ModelW{std::move(model)};
             },
             "path"_a, nb::kw_only(), "n_gpu_layers"_a = -1, "main_gpu"_a = 0, "split_mode"_a = 1,
             "tensor_split"_a = std::vector<float>{}, "use_mmap"_a = true, "use_mlock"_a = false,
             "vocab_only"_a = false)
        .def_prop_ro("path", [](ModelW& s) { return s.m->path(); })
        .def_prop_ro("n_vocab", [](ModelW& s) { return s.m->n_vocab(); })
        .def_prop_ro("n_ctx_train", [](ModelW& s) { return s.m->n_ctx_train(); })
        .def_prop_ro("n_embd", [](ModelW& s) { return s.m->n_embd(); })
        .def_prop_ro("n_params", [](ModelW& s) { return s.m->n_params(); })
        .def_prop_ro("size", [](ModelW& s) { return s.m->size(); }, "Total tensor size in bytes.")
        .def_prop_ro("desc", [](ModelW& s) { return to_str(s.m->desc()); })
        .def_prop_ro("chat_template", [](ModelW& s) -> inferna::OptTyped<nb::str> {
            std::string t = s.m->chat_template();
            return t.empty() ? nb::none() : nb::object(to_str(t));
        }, "The model's embedded chat template, or None.")
        .def("get_default_chat_template", [](ModelW& s) { return to_str(s.m->chat_template()); },
             "The model's embedded chat template, or ''.")
        .def("get_default_chat_template_by_name", [](ModelW& s, const std::string& name) {
            return to_str(s.m->chat_template(name.c_str()));
        }, "name"_a, "The chat template stored under name, or ''.")
        .def("load_lora", [](nb::object self, const std::string& path) {
            auto& s = nb::cast<ModelW&>(self);
            if (!nb::cast<bool>(nb::module_::import_("os").attr("path").attr("isfile")(path))) {
                PyErr_SetString(PyExc_FileNotFoundError, ("LoRA adapter file not found: " + path).c_str());
                throw nb::python_error();
            }
            llama_adapter_lora* a;
            {
                nb::gil_scoped_release nogil;
                a = s.m->load_lora(path);
            }
            return new LoraAdapterW{a, std::move(self), path};
        }, "path"_a, nb::rv_policy::take_ownership,
           "Load a GGUF LoRA adapter for this model. Apply it with Session.set_loras. "
           "The model frees it.")
        .def("tokenize", [](ModelW& s, const std::string& text, bool add_special, bool parse_special) {
            return s.m->tokenize(text, add_special, parse_special);
        }, "text"_a, "add_special"_a = true, "parse_special"_a = false)
        .def("detokenize", [](ModelW& s, const std::vector<llama_token>& tokens, bool special) {
            for (llama_token t : tokens)
                if (t < 0 || t >= s.m->n_vocab()) throw nb::index_error("token id outside the vocabulary");
            return to_str(s.m->detokenize(tokens, special));
        }, "tokens"_a, "special"_a = false)
        .def("is_eog", [](ModelW& s, llama_token t) { return s.m->is_eog(t); }, "token"_a);
    core::py::bind_chat_methods<ModelW>(model_cls, [](ModelW& w) { return w.m->get(); });

    nb::class_<LoraAdapterW>(m, "LoraAdapter", "A LoRA adapter from Model.load_lora.")
        .def_ro("path", &LoraAdapterW::path)
        .def_prop_ro("model", [](LoraAdapterW& a) -> inferna::Typed<ModelW> { return a.model_obj; })
        .def("__repr__", [](LoraAdapterW& a) { return "LoraAdapter(" + nb::cast<std::string>(nb::repr(nb::str(a.path.c_str()))) + ")"; });

    nb::class_<core::SamplerOptions>(m, "SamplerOptions",
        "Sampling settings. temperature 0 is greedy; mirostat 1 or 2 replaces top-k/top-p/min-p.")
        .def(nb::init<>())
        .def_rw("temperature", &core::SamplerOptions::temperature)
        .def_rw("top_k", &core::SamplerOptions::top_k)
        .def_rw("top_p", &core::SamplerOptions::top_p)
        .def_rw("min_p", &core::SamplerOptions::min_p)
        .def_rw("typical_p", &core::SamplerOptions::typical_p)
        .def_rw("typical_min_keep", &core::SamplerOptions::typical_min_keep)
        .def_rw("repeat_penalty", &core::SamplerOptions::repeat_penalty)
        .def_rw("frequency_penalty", &core::SamplerOptions::frequency_penalty)
        .def_rw("presence_penalty", &core::SamplerOptions::presence_penalty)
        .def_rw("penalty_last_n", &core::SamplerOptions::penalty_last_n)
        .def_rw("mirostat", &core::SamplerOptions::mirostat)
        .def_rw("mirostat_tau", &core::SamplerOptions::mirostat_tau)
        .def_rw("mirostat_eta", &core::SamplerOptions::mirostat_eta)
        .def_rw("xtc_probability", &core::SamplerOptions::xtc_probability)
        .def_rw("xtc_threshold", &core::SamplerOptions::xtc_threshold)
        .def_rw("dynatemp_range", &core::SamplerOptions::dynatemp_range)
        .def_rw("dynatemp_exponent", &core::SamplerOptions::dynatemp_exponent)
        .def_rw("seed", &core::SamplerOptions::seed)
        .def_rw("logit_bias", &core::SamplerOptions::logit_bias, "List of (token, bias) pairs.")
        .def_rw("grammar", &core::SamplerOptions::grammar, "GBNF grammar, or None.")
        .def_rw("grammar_root", &core::SamplerOptions::grammar_root);

    nb::class_<core::GenerateResult>(m, "GenerateResult")
        .def_prop_ro("text", [](core::GenerateResult& r) { return to_str(r.text); })
        .def_ro("finish_reason", &core::GenerateResult::finish_reason, "'stop', 'length' or 'cancelled'.")
        .def_ro("tokens", &core::GenerateResult::tokens, "Generated token ids, end-of-generation excluded.")
        .def_ro("n_prompt", &core::GenerateResult::n_prompt)
        .def_ro("n_cached", &core::GenerateResult::n_cached, "Prompt tokens reused from the KV cache.")
        .def_ro("prompt_ms", &core::GenerateResult::prompt_ms)
        .def_ro("generate_ms", &core::GenerateResult::generate_ms)
        .def_prop_ro("logprobs", [](core::GenerateResult& r) -> inferna::OptTyped<nb::typed<nb::list, nb::typed<nb::tuple, int, nb::str, float, nb::typed<nb::list, nb::typed<nb::tuple, int, nb::str, float>>>>> {
            if (r.logprobs.empty()) return nb::none();
            nb::list out;
            for (const auto& lp : r.logprobs) out.append(logprob_obj(lp));
            return out;
        }, "One (token, piece, logprob, [(token, piece, logprob), ...]) per generated token, "
           "or None unless requested.");

    nb::class_<SessionW>(m, "Session",
        "One inference context on a Model, with its KV cache. One caller at a time: a "
        "concurrent call raises RuntimeError. cancel() may be called from any thread.")
        .def("__init__",
             [](SessionW* self, nb::object model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch,
                int n_threads, int n_threads_batch, uint32_t n_seq_max) {
                 auto& mw = nb::cast<ModelW&>(model);
                 core::SessionOptions o;
                 o.n_ctx = n_ctx;
                 o.n_batch = n_batch;
                 o.n_ubatch = n_ubatch;
                 o.n_threads = resolve_threads(n_threads);
                 o.n_threads_batch = resolve_threads(n_threads_batch);
                 o.n_seq_max = n_seq_max;
                 std::unique_ptr<core::Session> s;
                 {
                     nb::gil_scoped_release nogil;  // allocates the KV cache
                     s = std::make_unique<core::Session>(mw.m, o);
                 }
                 new (self) SessionW();
                 self->s = std::move(s);
                 self->model_obj = std::move(model);
             },
             "model"_a, nb::kw_only(), "n_ctx"_a = 0, "n_batch"_a = 2048, "n_ubatch"_a = 512,
             "n_threads"_a = -1, "n_threads_batch"_a = -1, "n_seq_max"_a = 1,
             "n_ctx 0 uses the model's training context. n_seq_max bounds generate_batch().")
        .def_prop_ro("model", [](SessionW& s) -> inferna::Typed<ModelW> { return s.model_obj; })
        .def_prop_ro("n_ctx", [](SessionW& s) { inferna::Use use(s); return s.s->n_ctx(); })
        .def_prop_ro("n_batch", [](SessionW& s) { inferna::Use use(s); return s.s->n_batch(); })
        .def_prop_ro("cached_tokens", [](SessionW& s) { inferna::Use use(s); return s.s->cached_tokens(); },
                     "Tokens whose KV the next generate() can reuse.")
        .def_prop_ro("n_threads", [](SessionW& s) { inferna::Use use(s); return s.s->n_threads(); })
        .def_prop_ro("n_threads_batch", [](SessionW& s) { inferna::Use use(s); return s.s->n_threads_batch(); })
        .def("set_loras", [](SessionW& s, std::vector<std::pair<LoraAdapterW*, float>> loras) {
            inferna::Use use(s);
            auto* own = nb::cast<ModelW&>(s.model_obj).m.get();
            std::vector<std::pair<llama_adapter_lora*, float>> v;
            for (auto& [a, scale] : loras) {
                if (!a) throw std::invalid_argument("adapter must not be None");
                if (nb::cast<ModelW&>(a->model_obj).m.get() != own)
                    throw std::invalid_argument("LoRA adapter " + a->path + " was loaded for another Model");
                v.emplace_back(a->ptr, scale);
            }
            s.s->set_loras(v);
        }, "loras"_a, "Apply exactly these (adapter, scale) pairs; [] removes all. Clears the prompt cache.")
        .def("set_threads", [](SessionW& s, int n_threads, int n_threads_batch) {
            inferna::Use use(s);
            s.s->set_threads(resolve_threads(n_threads), resolve_threads(n_threads_batch));
        }, "n_threads"_a, "n_threads_batch"_a)
        .def("reset", [](SessionW& s) { inferna::Use use(s); s.s->reset(); },
             "Clear the KV cache and the prompt cache.")
        .def("cancel", [](SessionW& s) {
            // no busy flag: it must reach a running generate()
            if (s.s) s.s->cancel();
        }, "Stop a running generate() from any thread. It returns with finish_reason 'cancelled'.")
        .def("close", [](SessionW& s) {
            inferna::BusyScope busy(s.busy, SessionW::kBusyMsg);
            s.s.reset();
        })
        .def_prop_ro("is_valid", [](SessionW& s) { return s.s != nullptr; })
        .def("generate",
             [](SessionW& s, const std::string& prompt, std::optional<core::SamplerOptions> sampling,
                int max_tokens, std::vector<std::string> stop, bool add_special, bool parse_special,
                bool logprobs, int top_logprobs, nb::object on_token) {
                 inferna::Use use(s);
                 core::GenerateOptions o =
                     make_options(sampling, max_tokens, stop, add_special, parse_special, logprobs, top_logprobs);

                 std::optional<nb::python_error> err;
                 core::TokenSink sink;
                 if (!on_token.is_none()) {
                     sink = [&](const std::string& piece) {
                         nb::gil_scoped_acquire gil;
                         try {
                             on_token(to_str(piece));
                             return true;
                         } catch (nb::python_error& e) {
                             err.emplace(std::move(e));
                             return false;
                         }
                     };
                 }
                 core::GenerateResult r;
                 {
                     nb::gil_scoped_release nogil;
                     r = s.s->generate(prompt, o, sink);
                 }
                 if (err) throw std::move(*err);
                 return r;
             },
             "prompt"_a, "sampling"_a = nb::none(), nb::kw_only(), "max_tokens"_a = 512,
             "stop"_a = std::vector<std::string>{}, "add_special"_a = true, "parse_special"_a = true,
             "logprobs"_a = false, "top_logprobs"_a = 0, "on_token"_a = nb::none(),
             "Generate from prompt, reusing the KV of the longest prefix shared with the last call. "
             "on_token(piece) receives UTF-8-complete text; an exception it raises stops generation "
             "and is re-raised here. Runs without the GIL.")
        .def("generate_batch",
             [](SessionW& s, std::vector<std::string> prompts, std::optional<core::SamplerOptions> sampling,
                int max_tokens, std::vector<std::string> stop, bool add_special, bool parse_special,
                bool logprobs, int top_logprobs) {
                 inferna::Use use(s);
                 core::GenerateOptions o =
                     make_options(sampling, max_tokens, stop, add_special, parse_special, logprobs, top_logprobs);
                 nb::gil_scoped_release nogil;
                 return s.s->generate_batch(prompts, o);
             },
             "prompts"_a, "sampling"_a = nb::none(), nb::kw_only(), "max_tokens"_a = 512,
             "stop"_a = std::vector<std::string>{}, "add_special"_a = true, "parse_special"_a = true,
             "logprobs"_a = false, "top_logprobs"_a = 0,
             "Generate from up to n_seq_max prompts at once, one sequence and one sampler each, "
             "decoded together. Returns one GenerateResult per prompt. Clears the prompt cache. "
             "cancel() stops every sequence. Runs without the GIL.")
        .def("stream",
             [](nb::object self, const std::string& prompt, std::optional<core::SamplerOptions> sampling,
                int max_tokens, std::vector<std::string> stop, bool add_special, bool parse_special,
                bool logprobs, int top_logprobs) {
                 auto& s = nb::cast<SessionW&>(self);
                 core::GenerateOptions o =
                     make_options(sampling, max_tokens, stop, add_special, parse_special, logprobs, top_logprobs);
                 if (s.busy.held.exchange(true, std::memory_order_acquire))
                     throw std::runtime_error(SessionW::kBusyMsg);
                 auto w = std::make_unique<TokenStreamW>();
                 try {
                     s.ensure_valid();
                     w->ts = std::make_unique<core::TokenStream>(*s.s, prompt, std::move(o));
                 } catch (...) {
                     s.busy.held.store(false, std::memory_order_release);
                     throw;
                 }
                 w->session = &s;
                 w->session_obj = std::move(self);
                 w->holds_busy.store(true);
                 return w.release();
             },
             "prompt"_a, "sampling"_a = nb::none(), nb::kw_only(), "max_tokens"_a = 512,
             "stop"_a = std::vector<std::string>{}, "add_special"_a = true, "parse_special"_a = true,
             "logprobs"_a = false, "top_logprobs"_a = 0, nb::rv_policy::take_ownership,
             "Start generate() on a worker thread and return a TokenStream of its pieces. The "
             "Session stays in use until the stream ends or is closed.");

    nb::class_<EmbedderW>(m, "Embedder",
        "Text embeddings on a Model: per-token outputs pooled per text, several texts per decode. "
        "One caller at a time: a concurrent call raises RuntimeError.")
        .def("__init__",
             [](EmbedderW* self, nb::object model, uint32_t n_ctx, uint32_t n_batch, int n_threads,
                const std::string& pooling, bool normalize) {
                 auto& mw = nb::cast<ModelW&>(model);
                 core::EmbedderOptions o;
                 o.n_ctx = n_ctx;
                 o.n_batch = n_batch;
                 o.n_threads = resolve_threads(n_threads);
                 if (pooling == "mean") o.pooling = core::Pooling::MEAN;
                 else if (pooling == "cls") o.pooling = core::Pooling::CLS;
                 else if (pooling == "last") o.pooling = core::Pooling::LAST;
                 else throw std::invalid_argument("pooling must be 'mean', 'cls' or 'last'");
                 o.normalize = normalize;
                 std::unique_ptr<core::Embedder> e;
                 {
                     nb::gil_scoped_release nogil;
                     e = std::make_unique<core::Embedder>(mw.m, o);
                 }
                 new (self) EmbedderW();
                 self->e = std::move(e);
                 self->model_obj = std::move(model);
             },
             "model"_a, nb::kw_only(), "n_ctx"_a = 512, "n_batch"_a = 512, "n_threads"_a = -1,
             "pooling"_a = "mean", "normalize"_a = true,
             "A text longer than min(n_ctx, n_batch) tokens is truncated. normalize is L2.")
        .def_prop_ro("model", [](EmbedderW& w) -> inferna::Typed<ModelW> { return w.model_obj; })
        .def_prop_ro("n_embd", [](EmbedderW& w) { inferna::Use use(w); return w.e->n_embd(); })
        .def_prop_ro("max_tokens", [](EmbedderW& w) { inferna::Use use(w); return w.e->max_tokens(); },
                     "Tokens per text; longer texts are truncated.")
        .def("embed", [](EmbedderW& w, std::vector<std::string> texts, bool return_counts) -> inferna::Typed<nb::typed<nb::list, nb::any>> {
            inferna::Use use(w);
            std::vector<core::Embedding> out;
            {
                nb::gil_scoped_release nogil;
                out = w.e->embed(texts);
            }
            nb::list res;
            for (auto& e : out) {
                nb::object v = inferna::owned_memview(e.vector.data(), {e.vector.size()});
                if (return_counts) res.append(nb::make_tuple(v, e.n_tokens));
                else res.append(v);
            }
            return res;
        }, "texts"_a, nb::kw_only(), "return_counts"_a = false,
           "One float32 memoryview per text, or (vector, n_tokens) pairs with return_counts. "
           "Runs without the GIL.")
        .def("close", [](EmbedderW& w) {
            inferna::BusyScope busy(w.busy, EmbedderW::kBusyMsg);
            w.e.reset();
        })
        .def_prop_ro("is_valid", [](EmbedderW& w) { return w.e != nullptr; });

    nb::class_<TokenStreamW>(m, "TokenStream",
        "Iterator over the pieces of a running generate(). close(), or garbage collection, "
        "cancels and joins the worker.")
        .def("__iter__", [](nb::object self) { return self; }, nb::sig("def __iter__(self) -> typing.Self"))
        .def("__next__", [](TokenStreamW& w) -> nb::str {
            std::string piece;
            core::TokenStream::Status st;
            for (;;) {
                {
                    nb::gil_scoped_release nogil;
                    st = w.ts->next(piece, std::chrono::milliseconds(50));
                }
                if (st != core::TokenStream::TIMEOUT) break;
                if (PyErr_CheckSignals() != 0) throw nb::python_error();  // Ctrl-C
            }
            if (st == core::TokenStream::PIECE) return to_str(piece);
            {
                nb::gil_scoped_release nogil;
                w.close();
            }
            if (w.ts->error() && !w.error_raised.exchange(true)) std::rethrow_exception(w.ts->error());
            throw nb::stop_iteration();
        })
        .def("close", [](TokenStreamW& w) {
            nb::gil_scoped_release nogil;
            w.close();
        }, "Cancel generation if it is running and wait for the worker. Idempotent.")
        .def("__enter__", [](nb::object self) { return self; }, nb::sig("def __enter__(self) -> typing.Self"))
        .def("__exit__", [](TokenStreamW& w, nb::args) {
            nb::gil_scoped_release nogil;
            w.close();
        })
        .def_prop_ro("result", [](TokenStreamW& w) -> inferna::OptTyped<core::GenerateResult> {
            if (w.holds_busy.load() || w.ts->error()) return nb::none();
            return nb::cast(w.ts->result());
        }, "The GenerateResult once the stream has ended or been closed; None before that or after an error.");
}
