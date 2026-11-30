// Python-side helpers for the chat-template bindings, shared by core.Model
// and the low-level LlamaModel.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <optional>
#include <string>

#include "core/chat.hpp"

namespace inferna::core::py {

namespace nb = nanobind;

// Text from llama.cpp may hold invalid UTF-8; decode as Python's errors="replace".
inline nb::str to_str(const std::string& bytes) {
    PyObject* s = PyUnicode_DecodeUTF8(bytes.data(), (Py_ssize_t) bytes.size(), "replace");
    if (!s) throw nb::python_error();
    return nb::steal<nb::str>(s);
}

inline std::string dumps(nb::handle obj) {
    using namespace nb::literals;
    return nb::cast<std::string>(nb::module_::import_("json").attr("dumps")(obj, "ensure_ascii"_a = false));
}

inline nb::str apply_chat_template(const llama_model* model, nb::handle messages, bool add_generation_prompt,
                                   std::optional<std::string> tmpl, bool use_jinja, bool enable_thinking,
                                   std::optional<nb::dict> kwargs) {
    ChatOptions o;
    if (tmpl) o.template_src = *tmpl;
    o.use_jinja = use_jinja;
    o.add_generation_prompt = add_generation_prompt;
    o.enable_thinking = enable_thinking;
    if (kwargs)
        for (auto [k, v] : *kwargs) o.kwargs[nb::cast<std::string>(k)] = dumps(v);
    std::string msgs = dumps(messages);
    std::string out;
    {
        nb::gil_scoped_release nogil;
        out = core::apply_chat_template(model, msgs, o);
    }
    return to_str(out);
}

inline nb::typed<nb::object, std::optional<nb::str>> tts_prompt(const llama_model* model, const std::string& text, const std::string& language,
                             const std::string& voice) {
    std::string out = core::tts_prompt(model, text, language, voice);
    return out.empty() ? nb::none() : nb::object(to_str(out));
}

// Adds apply_chat_template and tts_prompt to cls; get(w) yields the llama_model*.
template <class W, class Cls, class Get>
void bind_chat_methods(Cls& cls, Get get) {
    using namespace nb::literals;
    cls.def("apply_chat_template",
            [get](W& w, nb::handle messages, bool add_generation_prompt, std::optional<std::string> tmpl,
                  bool use_jinja, bool enable_thinking, std::optional<nb::dict> kwargs) {
                return apply_chat_template(get(w), messages, add_generation_prompt, tmpl, use_jinja,
                                           enable_thinking, kwargs);
            },
            "messages"_a, nb::kw_only(), "add_generation_prompt"_a = true, "template"_a = nb::none(),
            "use_jinja"_a = true, "enable_thinking"_a = true, "chat_template_kwargs"_a = nb::none(),
            "Render OpenAI-style messages with the model's chat template, or template (Jinja source or "
            "a built-in name such as 'chatml'), through llama.cpp's common library. use_jinja=False "
            "selects llama_chat_apply_template's built-in formats. chat_template_kwargs adds template "
            "variables. Raises ValueError for malformed messages and TemplateError when the template fails.")
        .def("tts_prompt",
             [get](W& w, const std::string& text, const std::string& language, const std::string& voice) {
                 return tts_prompt(get(w), text, language, voice);
             },
             "text"_a, "language"_a = "", "voice"_a = "",
             "The model's 'tts' template rendered for text, or None if it has none.");
}

}  // namespace inferna::core::py
