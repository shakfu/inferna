// Chat and task templates through llama.cpp's common library (common/chat.h
// and its jinja engine), the renderer llama-server uses.

#pragma once

#include <map>
#include <stdexcept>
#include <string>

#include "llama.h"

namespace inferna::core {

// A template failed to parse or render, including its own raise_exception().
struct TemplateError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ChatOptions {
    std::string template_src;  // Jinja source or a built-in name; empty: the model's template
    bool use_jinja = true;     // false: llama_chat_apply_template's built-in formats
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    std::map<std::string, std::string> kwargs;  // extra template variables, values as JSON
};

// messages_json: an OpenAI-style message array. Throws std::invalid_argument
// on malformed messages and TemplateError when the template fails.
std::string apply_chat_template(const llama_model* model, const std::string& messages_json, const ChatOptions& opts);

// The model's "tts" template rendered for text; empty when the model has none.
std::string tts_prompt(const llama_model* model, const std::string& text, const std::string& language,
                       const std::string& voice);

// Render a Jinja template with vars_json (a JSON object) as its variables.
std::string render_template(const std::string& source, const std::string& vars_json);

}  // namespace inferna::core
