// Chat and task templates. See chat.hpp.

#include "chat.hpp"

#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "chat.h"
#include "jinja/runtime.h"
#include "json.h"

namespace inferna::core {

namespace {

common_json parse_json(const std::string& text, const char* what) {
    try {
        return common_json::parse(text);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string(what) + ": " + e.what());
    }
}

// Parsing and analysing a template takes milliseconds, so templates compile
// once. The key is every model input common_chat_templates_init reads, so a
// new model at a freed model's address cannot hit a stale entry.
using TemplatesPtr = std::shared_ptr<common_chat_templates>;

std::string template_key(const llama_model* model, const std::string& override_src) {
    auto add = [](std::string& k, const char* s) { k += s ? s : ""; k += '\0'; };
    std::string k = override_src + '\0';
    if (override_src.empty()) {
        add(k, llama_model_chat_template(model, nullptr));
        add(k, llama_model_chat_template(model, "tool_use"));
    }
    add(k, llama_model_chat_template(model, "tts"));
    const llama_vocab* vocab = llama_model_get_vocab(model);
    for (llama_token t : {llama_vocab_bos(vocab), llama_vocab_eos(vocab)}) {
        char buf[256];
        int n = t == LLAMA_TOKEN_NULL ? 0 : llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
        k.append(buf, n > 0 ? n : 0);
        k += '\0';
    }
    k += llama_vocab_get_add_bos(vocab) ? '1' : '0';
    k += llama_vocab_get_add_eos(vocab) ? '1' : '0';
    return k;
}

std::mutex cache_mu;  // also serialises rendering: common does not document templates as thread-safe
std::list<std::pair<std::string, TemplatesPtr>> cache;  // most recent first
constexpr size_t kCacheSize = 8;

// Call with cache_mu held.
const TemplatesPtr& templates_for(const llama_model* model, const std::string& override_src) {
    std::string key = template_key(model, override_src);
    for (auto it = cache.begin(); it != cache.end(); ++it)
        if (it->first == key) {
            cache.splice(cache.begin(), cache, it);
            return cache.front().second;
        }
    TemplatesPtr t(common_chat_templates_init(model, override_src).release(), common_chat_templates_free);
    cache.emplace_front(std::move(key), std::move(t));
    if (cache.size() > kCacheSize) cache.pop_back();
    return cache.front().second;
}

}  // namespace

std::string apply_chat_template(const llama_model* model, const std::string& messages_json, const ChatOptions& opts) {
    common_chat_templates_inputs in;
    try {
        in.messages = common_chat_msgs_parse_oaicompat(parse_json(messages_json, "messages"));
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("messages: ") + e.what());
    }
    in.use_jinja = opts.use_jinja;
    in.add_generation_prompt = opts.add_generation_prompt;
    in.enable_thinking = opts.enable_thinking;
    in.chat_template_kwargs = opts.kwargs;
    try {
        std::lock_guard<std::mutex> lk(cache_mu);
        return common_chat_templates_apply(templates_for(model, opts.template_src).get(), in).prompt.str();
    } catch (const std::exception& e) {
        throw TemplateError(e.what());
    }
}

std::string tts_prompt(const llama_model* model, const std::string& text, const std::string& language,
                       const std::string& voice) {
    if (!llama_model_chat_template(model, "tts")) return "";
    try {
        std::lock_guard<std::mutex> lk(cache_mu);
        return common_chat_get_tts_prompt(templates_for(model, "").get(), text, language, voice);
    } catch (const std::exception& e) {
        throw TemplateError(e.what());
    }
}

std::string render_template(const std::string& source, const std::string& vars_json) {
    common_json vars = parse_json(vars_json, "variables");
    try {
        common_chat_template tmpl(source, "", "");
        jinja::context ctx(tmpl.source());
        jinja::global_from_json(ctx, vars, false);
        jinja::runtime runtime(ctx);
        return jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))->as_string().str();
    } catch (const std::exception& e) {
        throw TemplateError(e.what());
    }
}

}  // namespace inferna::core
