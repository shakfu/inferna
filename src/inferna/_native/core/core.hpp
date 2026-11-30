// inferna core: Model, Session and the sampler builder. Plain C++ over
// llama.h with no Python dependency, so generation runs without the GIL.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "llama.h"

namespace inferna::core {

struct ModelOptions {
    int n_gpu_layers = -1;
    int main_gpu = 0;
    int split_mode = LLAMA_SPLIT_MODE_LAYER;
    std::vector<float> tensor_split;
    bool use_mmap = true;
    bool use_mlock = false;
    bool vocab_only = false;
};

// A loaded model. Immutable after load, so any number of Sessions on any
// threads may share it.
class Model {
public:
    Model(const std::string& path, const ModelOptions& opts);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    llama_model* get() const { return model_; }
    const llama_vocab* vocab() const { return vocab_; }
    const std::string& path() const { return path_; }
    int n_vocab() const;
    int n_ctx_train() const;
    int n_embd() const;
    uint64_t n_params() const;
    uint64_t size() const;
    std::string desc() const;
    // The default template, or the one stored under name; empty when absent.
    std::string chat_template(const char* name = nullptr) const;
    // The model frees its adapters. Throws std::invalid_argument when loading fails.
    llama_adapter_lora* load_lora(const std::string& path) const;

    std::vector<llama_token> tokenize(const std::string& text, bool add_special, bool parse_special) const;
    std::string token_bytes(llama_token token, bool special) const;
    std::string detokenize(const std::vector<llama_token>& tokens, bool special) const;
    bool is_eog(llama_token token) const;

private:
    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    std::string path_;
    mutable std::mutex lora_mu_;  // loading registers the adapter with the model
};

struct SamplerOptions {
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float typical_p = 1.0f;
    int typical_min_keep = 1;
    float repeat_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int penalty_last_n = 64;  // -1: the whole context
    int mirostat = 0;         // 0 off, 1 or 2
    float mirostat_tau = 5.0f;
    float mirostat_eta = 0.1f;
    float xtc_probability = 0.0f;
    float xtc_threshold = 0.1f;
    float dynatemp_range = 0.0f;
    float dynatemp_exponent = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
    std::vector<std::pair<llama_token, float>> logit_bias;
    std::optional<std::string> grammar;  // GBNF
    std::string grammar_root = "root";
};

// The one sampler-chain builder. n_ctx resolves penalty_last_n = -1.
// Throws std::invalid_argument on an invalid option or grammar.
llama_sampler* build_sampler(const Model& model, const SamplerOptions& opts, int n_ctx);

// llama_sampler_sample() with an error code where upstream GGML_ASSERTs.
// cur is a reusable candidate buffer.
enum { SAMPLE_OK = 0, SAMPLE_NO_LOGITS = 1, SAMPLE_NONE_SELECTED = 2 };
int sample_checked(llama_sampler* smpl, llama_context* ctx, int32_t idx, std::vector<llama_token_data>& cur,
                   llama_token& out);

struct SessionOptions {
    uint32_t n_ctx = 0;  // 0: the model's training context
    uint32_t n_batch = 2048;
    uint32_t n_ubatch = 512;
    int n_threads = 4;  // the binding resolves -1 to the physical core count
    int n_threads_batch = 4;
    uint32_t n_seq_max = 1;  // sequences generate_batch() may run at once
};

struct GenerateOptions {
    SamplerOptions sampling;
    int max_tokens = 512;
    std::vector<std::string> stop;
    bool add_special = true;
    bool parse_special = true;
    int top_logprobs = -1;  // -1: no logprobs; >= 0: logprobs plus this many alternatives
};

struct TopLogprob {
    llama_token token;
    std::string piece;  // raw bytes, may be partial UTF-8
    float logprob;
};

struct TokenLogprob {
    llama_token token;
    std::string piece;
    float logprob;
    std::vector<TopLogprob> top;
};

struct GenerateResult {
    std::string text;
    std::string finish_reason;  // "stop", "length" or "cancelled"
    std::vector<llama_token> tokens;  // generated tokens, EOG excluded
    int n_prompt = 0;
    int n_cached = 0;  // prompt tokens reused from the KV cache
    double prompt_ms = 0;
    double generate_ms = 0;
    std::vector<TokenLogprob> logprobs;
};

// Receives each UTF-8-complete piece. Returning false cancels generation.
using TokenSink = std::function<bool(const std::string&)>;

// One llama_context and its KV cache. One caller at a time; cancel() is the
// exception and may be called from any thread.
class Session {
public:
    Session(std::shared_ptr<const Model> model, const SessionOptions& opts);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // keep_cancel: honour a cancel() made before the call (TokenStream uses it).
    GenerateResult generate(const std::string& prompt, const GenerateOptions& opts, const TokenSink& sink,
                            bool keep_cancel = false);
    // One sampler and one sequence per prompt, decoded together; the prompt cache is cleared.
    std::vector<GenerateResult> generate_batch(const std::vector<std::string>& prompts, const GenerateOptions& opts);
    void cancel() { cancel_.store(true); }
    void clear_cancel() { cancel_.store(false); }
    void reset();  // clear the KV cache and the prompt cache

    const Model& model() const { return *model_; }
    std::shared_ptr<const Model> model_ptr() const { return model_; }
    llama_context* get() const { return ctx_; }
    uint32_t n_ctx() const;
    uint32_t n_batch() const;
    void set_threads(int n_threads, int n_threads_batch);
    int n_threads() const;
    int n_threads_batch() const;
    // Replaces the applied adapter set and clears the prompt cache: the KV was computed without it.
    void set_loras(const std::vector<std::pair<llama_adapter_lora*, float>>& loras);
    const std::vector<llama_token>& cached_tokens() const { return cached_; }

private:
    void decode_tokens(const llama_token* tokens, int n);  // in n_batch chunks
    TokenLogprob logprob_of(llama_token token, int top, int32_t idx) const;

    std::shared_ptr<const Model> model_;
    llama_context* ctx_ = nullptr;
    std::vector<llama_token> cached_;  // tokens whose KV sits in sequence 0
    std::atomic<bool> cancel_{false};
};

// Runs Session::generate on a worker thread and queues its pieces. A full
// queue pauses generation. close() cancels and joins; the destructor calls it.
// The caller keeps the Session alive and unused until close() returns.
class TokenStream {
public:
    enum Status { PIECE, END, TIMEOUT };

    TokenStream(Session& session, std::string prompt, GenerateOptions opts, size_t capacity = 64);
    ~TokenStream();
    TokenStream(const TokenStream&) = delete;
    TokenStream& operator=(const TokenStream&) = delete;

    // Waits up to timeout for a piece. END once generation finished or close() ran.
    Status next(std::string& piece, std::chrono::milliseconds timeout);
    void close();
    // Valid after END: the result, or the exception generate() threw.
    const GenerateResult& result() const { return result_; }
    std::exception_ptr error() const { return error_; }

private:
    Session& session_;
    size_t capacity_;
    std::mutex mu_;
    std::condition_variable data_cv_, space_cv_;
    std::deque<std::string> queue_;
    bool finished_ = false, closed_ = false;
    GenerateResult result_;
    std::exception_ptr error_;
    std::mutex join_mu_;
    std::thread worker_;
};

}  // namespace inferna::core
