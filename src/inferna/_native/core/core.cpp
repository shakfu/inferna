// inferna core: Model, Session and the sampler builder. See core.hpp.

#include "core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace inferna::core {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool abort_on_flag(void* data) {
    return static_cast<std::atomic<bool>*>(data)->load(std::memory_order_relaxed);
}

// Length of a UTF-8 sequence from its lead byte; 0 for a byte that cannot lead.
int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) return 2;
    if (c >= 0xE0 && c <= 0xEF) return 3;
    if (c >= 0xF0 && c <= 0xF4) return 4;
    return 0;
}

// Whether byte i (1-based) after lead byte c is a valid continuation. Encodes
// the Unicode table of well-formed sequences, so overlong forms and
// surrogates count as invalid, as in Python's decoder.
bool utf8_cont_ok(unsigned char c, int i, unsigned char b) {
    if ((b & 0xC0) != 0x80) return false;
    if (i != 1) return true;
    if (c == 0xE0) return b >= 0xA0;
    if (c == 0xED) return b <= 0x9F;
    if (c == 0xF0) return b >= 0x90;
    if (c == 0xF4) return b <= 0x8F;
    return true;
}

// Thrown by decode_tokens when the abort callback stopped llama_process.
struct Cancelled {};

using ExtPtr = std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext*)>;

ExtPtr new_ext(llama_context* ctx) {
    ExtPtr b(llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!b) throw std::bad_alloc();
    return b;
}

// Adds one token entry; llama_batch_ext_add_token returns a negative code on error.
void add_entry(llama_batch_ext* b, llama_token t, llama_pos pos, llama_seq_id seq, bool logits) {
    int32_t idx = llama_batch_ext_add_token(b, seq, t);
    if (idx < 0) throw std::invalid_argument("cannot add token " + std::to_string(t) + " to the batch (code " +
                                             std::to_string(idx) + ")");
    llama_batch_ext_set_pos(b, idx, &pos);
    llama_batch_ext_set_output_logits(b, idx, logits);
}

// Decodes tokens[0..k) on sequence 0 after its last position; only the last outputs logits.
int decode_seq0(llama_context* ctx, llama_batch_ext* b, const llama_token* tokens, int k) {
    llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    llama_batch_ext_clear(b);
    for (int j = 0; j < k; ++j) add_entry(b, tokens[j], pos + j, 0, j == k - 1);
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
}

const char kReplacement[] = "\xEF\xBF\xBD";  // U+FFFD

// Incremental UTF-8 decoder with errors="replace" semantics: each maximal
// invalid subpart becomes one U+FFFD, and an incomplete tail is held.
class Utf8Decoder {
public:
    std::string decode(const std::string& bytes) {
        held_ += bytes;
        std::string out;
        size_t i = 0;
        while (i < held_.size()) {
            unsigned char c = held_[i];
            int n = utf8_len(c);
            if (n == 0) { out += kReplacement; ++i; continue; }
            int k = 1;
            while (k < n && i + k < held_.size() && utf8_cont_ok(c, k, held_[i + k])) ++k;
            if (k == n) { out.append(held_, i, n); i += n; continue; }
            if (i + k == held_.size()) break;  // incomplete: wait for more bytes
            out += kReplacement;  // invalid continuation at k
            i += k;
        }
        held_.erase(0, i);
        return out;
    }
    std::string flush() {
        std::string out = held_.empty() ? std::string() : std::string(kReplacement);
        held_.clear();
        return out;
    }
    void reset() { held_.clear(); }

private:
    std::string held_;
};

// Largest n <= limit such that s[0, n) ends on a UTF-8 character boundary.
size_t utf8_floor(const std::string& s, size_t limit) {
    size_t n = std::min(limit, s.size());
    while (n > 0 && n < s.size() && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
    return n;
}

void validate(const GenerateOptions& opts) {
    if (opts.max_tokens < 0) throw std::invalid_argument("max_tokens must be >= 0");
    for (const auto& s : opts.stop)
        if (s.empty()) throw std::invalid_argument("stop strings must not be empty");
}

using SamplerPtr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

// One sequence's output: EOG, logprobs, UTF-8 assembly and stop strings.
// finish_reason starts as "length"; accept() sets "stop".
class SeqGen {
public:
    SeqGen(const Model& model, const GenerateOptions& opts, GenerateResult& r, const TokenSink* sink)
        : model_(model), opts_(opts), r_(r), sink_(sink) {
        for (const auto& s : opts.stop) max_stop_ = std::max(max_stop_, s.size());
        r_.finish_reason = "length";
    }

    // Handles a sampled token. Returns whether to decode it; false ends the sequence.
    template <class LogprobFn>
    bool accept(llama_token tok, LogprobFn logprob) {
        if (model_.is_eog(tok)) {
            r_.finish_reason = "stop";
            return false;
        }
        if (opts_.top_logprobs >= 0) r_.logprobs.push_back(logprob());
        r_.tokens.push_back(tok);
        std::string piece = utf8_.decode(model_.token_bytes(tok, true));
        if (opts_.stop.empty() || piece.empty()) {
            emit(piece);
            return true;
        }
        pending_ += piece;
        size_t at = std::string::npos;
        for (const auto& s : opts_.stop) at = std::min(at, pending_.find(s));
        if (at != std::string::npos) {
            emit(pending_.substr(0, at));
            pending_.clear();
            utf8_.reset();  // held bytes belong to text the caller never sees
            r_.finish_reason = "stop";
            return false;  // the stop token is not decoded, so the KV ends before it
        }
        if (pending_.size() >= max_stop_) {
            size_t safe = utf8_floor(pending_, pending_.size() - (max_stop_ - 1));
            emit(pending_.substr(0, safe));
            pending_.erase(0, safe);
        }
        return true;
    }

    bool sink_ok() const { return sink_ok_; }

    void finish() {
        std::string tail = utf8_.flush();
        if (!opts_.stop.empty()) pending_ += tail; else emit(tail);
        emit(pending_);
        pending_.clear();
    }

private:
    void emit(const std::string& piece) {
        if (piece.empty()) return;
        r_.text += piece;
        if (sink_ && *sink_ && sink_ok_ && !(*sink_)(piece)) sink_ok_ = false;
    }

    const Model& model_;
    const GenerateOptions& opts_;
    GenerateResult& r_;
    const TokenSink* sink_;
    size_t max_stop_ = 0;
    Utf8Decoder utf8_;
    std::string pending_;  // text held back because it may start a stop string
    bool sink_ok_ = true;
};

}  // namespace

// -----------------------------------------------------------------------------
// Model
// -----------------------------------------------------------------------------

Model::Model(const std::string& path, const ModelOptions& opts) : path_(path) {
    llama_model_params p = llama_model_default_params();
    p.n_gpu_layers = opts.n_gpu_layers;
    p.main_gpu = opts.main_gpu;
    p.split_mode = static_cast<llama_split_mode>(opts.split_mode);
    // (mmap, no mlock) keeps the default AUTO mode, which mmaps where it can
    if (!opts.use_mmap || opts.use_mlock)
        p.load_mode = opts.use_mlock ? (opts.use_mmap ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MLOCK)
                                     : LLAMA_LOAD_MODE_NONE;
    p.vocab_only = opts.vocab_only;
    std::vector<float> split = opts.tensor_split;
    if (!split.empty()) {
        if (split.size() > llama_max_devices())
            throw std::invalid_argument("tensor_split has more entries than llama_max_devices()");
        split.resize(llama_max_devices(), 0.0f);
        p.tensor_split = split.data();
    }
    model_ = llama_model_load_from_file(path.c_str(), p);
    if (!model_) throw std::invalid_argument("Failed to load model from file: " + path);
    vocab_ = llama_model_get_vocab(model_);
}

Model::~Model() { llama_model_free(model_); }

int Model::n_vocab() const { return llama_vocab_n_tokens(vocab_); }
int Model::n_ctx_train() const { return llama_model_n_ctx_train(model_); }

int Model::n_embd() const { return llama_model_n_embd(model_); }
uint64_t Model::n_params() const { return llama_model_n_params(model_); }
uint64_t Model::size() const { return llama_model_size(model_); }

std::string Model::desc() const {
    char buf[256];
    int n = llama_model_desc(model_, buf, sizeof(buf));
    return n > 0 ? std::string(buf, std::min((size_t) n, sizeof(buf) - 1)) : std::string();
}

std::string Model::chat_template(const char* name) const {
    const char* t = llama_model_chat_template(model_, name);
    return t ? std::string(t) : std::string();
}

llama_adapter_lora* Model::load_lora(const std::string& path) const {
    llama_adapter_lora* a;
    {
        std::lock_guard<std::mutex> lk(lora_mu_);
        a = llama_adapter_lora_init(model_, path.c_str());
    }
    if (!a) throw std::invalid_argument("Failed to load LoRA adapter from: " + path);
    return a;
}

std::vector<llama_token> Model::tokenize(const std::string& text, bool add_special, bool parse_special) const {
    int n = -llama_tokenize(vocab_, text.data(), (int32_t) text.size(), nullptr, 0, add_special, parse_special);
    if (n < 0) throw std::runtime_error("tokenization failed");
    std::vector<llama_token> out((size_t) n);
    if (n > 0 && llama_tokenize(vocab_, text.data(), (int32_t) text.size(), out.data(), n, add_special,
                                parse_special) != n)
        throw std::runtime_error("tokenization failed");
    return out;
}

std::string Model::token_bytes(llama_token token, bool special) const {
    char buf[128];
    int n = llama_token_to_piece(vocab_, token, buf, sizeof(buf), 0, special);
    if (n >= 0) return std::string(buf, (size_t) n);
    std::string big((size_t) -n, '\0');
    n = llama_token_to_piece(vocab_, token, big.data(), (int32_t) big.size(), 0, special);
    if (n < 0) throw std::runtime_error("token_to_piece failed for token " + std::to_string(token));
    big.resize((size_t) n);
    return big;
}

std::string Model::detokenize(const std::vector<llama_token>& tokens, bool special) const {
    std::string out(tokens.size() * 4 + 16, '\0');
    int n = llama_detokenize(vocab_, tokens.data(), (int32_t) tokens.size(), out.data(), (int32_t) out.size(),
                             false, special);
    if (n < 0) {
        out.resize((size_t) -n);
        n = llama_detokenize(vocab_, tokens.data(), (int32_t) tokens.size(), out.data(), (int32_t) out.size(),
                             false, special);
        if (n < 0) throw std::runtime_error("detokenize failed");
    }
    out.resize((size_t) n);
    return out;
}

bool Model::is_eog(llama_token token) const { return llama_vocab_is_eog(vocab_, token); }

// -----------------------------------------------------------------------------
// Sampler
// -----------------------------------------------------------------------------

llama_sampler* build_sampler(const Model& model, const SamplerOptions& o, int n_ctx) {
    if (o.mirostat < 0 || o.mirostat > 2) throw std::invalid_argument("mirostat must be 0, 1 or 2");
    const int n_vocab = model.n_vocab();
    llama_sampler_chain_params cp = llama_sampler_chain_default_params();
    cp.no_perf = true;
    llama_sampler* chain = llama_sampler_chain_init(cp);
    auto add = [&](llama_sampler* s, const char* what) {
        if (!s) {
            llama_sampler_free(chain);
            throw std::invalid_argument(std::string("invalid ") + what);
        }
        llama_sampler_chain_add(chain, s);
    };

    // the model's tokenizer.ggml.suppress_tokens, as upstream common_sampler does
    int32_t n_suppress = 0;
    const llama_token* suppress = llama_vocab_get_suppress_tokens(model.vocab(), &n_suppress);
    if (suppress && n_suppress > 0) {
        std::vector<llama_logit_bias> bias((size_t) n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) bias[i] = {suppress[i], -INFINITY};
        add(llama_sampler_init_logit_bias(n_vocab, n_suppress, bias.data()), "suppress tokens");
    }
    // grammar first: the later stages work on the grammar-valid set
    if (o.grammar)
        add(llama_sampler_init_grammar(model.vocab(), o.grammar->c_str(), o.grammar_root.c_str()), "grammar");
    if (!o.logit_bias.empty()) {
        std::vector<llama_logit_bias> bias;
        for (const auto& [tok, b] : o.logit_bias) {
            if (tok < 0 || tok >= n_vocab) {
                llama_sampler_free(chain);
                throw std::invalid_argument("logit_bias token " + std::to_string(tok) + " is outside the vocabulary");
            }
            bias.push_back({tok, b});
        }
        add(llama_sampler_init_logit_bias(n_vocab, (int32_t) bias.size(), bias.data()), "logit_bias");
    }
    // llama.cpp clamps a negative window to 0, its disabled value; upstream
    // resolves -1 in common/sampling.cpp
    if ((o.repeat_penalty != 1.0f || o.frequency_penalty != 0.0f || o.presence_penalty != 0.0f) &&
        o.penalty_last_n != 0) {
        int last_n = o.penalty_last_n < 0 ? n_ctx : o.penalty_last_n;
        add(llama_sampler_init_penalties(n_vocab, last_n, o.repeat_penalty, o.frequency_penalty, o.presence_penalty),
            "penalties");
    }
    if (o.temperature == 0.0f) {
        add(llama_sampler_init_greedy(), "greedy");
    } else if (o.mirostat != 0) {
        add(llama_sampler_init_temp(o.temperature), "temperature");
        if (o.mirostat == 1)
            add(llama_sampler_init_mirostat(n_vocab, o.seed, o.mirostat_tau, o.mirostat_eta, 100), "mirostat");
        else
            add(llama_sampler_init_mirostat_v2(o.seed, o.mirostat_tau, o.mirostat_eta), "mirostat_v2");
    } else {
        add(llama_sampler_init_min_p(o.min_p, 1), "min_p");
        add(llama_sampler_init_top_k(o.top_k), "top_k");
        if (o.typical_p < 1.0f) add(llama_sampler_init_typical(o.typical_p, (size_t) o.typical_min_keep), "typical_p");
        add(llama_sampler_init_top_p(o.top_p, 1), "top_p");
        if (o.xtc_probability > 0.0f)
            add(llama_sampler_init_xtc(o.xtc_probability, o.xtc_threshold, 1, o.seed), "xtc");
        if (o.dynatemp_range > 0.0f)
            add(llama_sampler_init_temp_ext(o.temperature, o.dynatemp_range, o.dynatemp_exponent), "dynatemp");
        else
            add(llama_sampler_init_temp(o.temperature), "temperature");
        add(llama_sampler_init_dist(o.seed), "dist");
    }
    return chain;
}

int sample_checked(llama_sampler* smpl, llama_context* ctx, int32_t idx, std::vector<llama_token_data>& cur,
                   llama_token& out) {
    llama_token token = llama_get_sampled_token_ith(ctx, idx);
    if (token != LLAMA_TOKEN_NULL) {
        llama_sampler_accept(smpl, token);
        out = token;
        return SAMPLE_OK;
    }
    const float* probs = llama_get_sampled_probs_ith(ctx, idx);
    const float* logits = llama_get_sampled_logits_ith(ctx, idx);
    const llama_token* ids = llama_get_sampled_candidates_ith(ctx, idx);

    if (probs) {
        uint32_t n = llama_get_sampled_probs_count_ith(ctx, idx);
        cur.resize(n);
        for (uint32_t i = 0; i < n; ++i) cur[i] = llama_token_data{ids[i], logits[i], probs[i]};
    } else if (logits) {
        uint32_t n = llama_get_sampled_logits_count_ith(ctx, idx);
        cur.resize(n);
        for (uint32_t i = 0; i < n; ++i) cur[i] = llama_token_data{ids[i], logits[i], 0.0f};
    } else {
        logits = llama_get_logits_ith(ctx, idx);
        if (!logits) return SAMPLE_NO_LOGITS;
        int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        cur.resize(n_vocab);
        for (llama_token i = 0; i < n_vocab; ++i) cur[i] = llama_token_data{i, logits[i], 0.0f};
    }

    llama_token_data_array cur_p = {cur.data(), cur.size(), -1, false};
    llama_sampler_apply(smpl, &cur_p);
    // cur_p.data may now point at a sampler-owned buffer
    if (cur_p.selected < 0 || cur_p.selected >= (int64_t) cur_p.size) return SAMPLE_NONE_SELECTED;

    token = cur_p.data[cur_p.selected].id;
    llama_sampler_accept(smpl, token);
    out = token;
    return SAMPLE_OK;
}

// -----------------------------------------------------------------------------
// Session
// -----------------------------------------------------------------------------

Session::Session(std::shared_ptr<const Model> model, const SessionOptions& opts) : model_(std::move(model)) {
    if (opts.n_batch == 0 || opts.n_ubatch == 0) throw std::invalid_argument("n_batch and n_ubatch must be > 0");
    llama_context_params p = llama_context_default_params();
    p.n_ctx = opts.n_ctx ? opts.n_ctx : (uint32_t) model_->n_ctx_train();
    p.n_batch = opts.n_batch;
    p.n_ubatch = std::min(opts.n_ubatch, opts.n_batch);
    if (opts.n_seq_max == 0 || opts.n_seq_max > llama_max_parallel_sequences())
        throw std::invalid_argument("n_seq_max must be in [1, " + std::to_string(llama_max_parallel_sequences()) + "]");
    if (opts.n_seq_max > opts.n_batch)  // llama.cpp asserts: it reserves one output per sequence
        throw std::invalid_argument("n_seq_max must not exceed n_batch");
    p.n_seq_max = opts.n_seq_max;
    p.kv_unified = true;  // every sequence may use the whole context
    p.n_threads = opts.n_threads;
    p.n_threads_batch = opts.n_threads_batch;
    p.no_perf = true;
    ctx_ = llama_init_from_model(model_->get(), p);
    if (!ctx_)
        throw std::runtime_error("Failed to create llama_context (n_ctx=" + std::to_string(p.n_ctx) +
                                 "); try a smaller n_ctx or n_batch");
    llama_set_abort_callback(ctx_, abort_on_flag, &cancel_);
}

Session::~Session() { llama_free(ctx_); }

uint32_t Session::n_ctx() const { return llama_n_ctx(ctx_); }
uint32_t Session::n_batch() const { return llama_n_batch(ctx_); }

void Session::set_threads(int n_threads, int n_threads_batch) { llama_set_n_threads(ctx_, n_threads, n_threads_batch); }
int Session::n_threads() const { return llama_n_threads(ctx_); }
int Session::n_threads_batch() const { return llama_n_threads_batch(ctx_); }

void Session::set_loras(const std::vector<std::pair<llama_adapter_lora*, float>>& loras) {
    std::vector<llama_adapter_lora*> adapters;
    std::vector<float> scales;
    for (const auto& [a, s] : loras) {
        adapters.push_back(a);
        scales.push_back(s);
    }
    if (llama_set_adapters_lora(ctx_, adapters.data(), adapters.size(), scales.data()) != 0)
        throw std::runtime_error("llama_set_adapters_lora failed");
    cached_.clear();
}

void Session::reset() {
    if (llama_memory_t mem = llama_get_memory(ctx_)) llama_memory_clear(mem, true);
    cached_.clear();
}

void Session::decode_tokens(const llama_token* tokens, int n) {
    const int n_batch = (int) llama_n_batch(ctx_);
    ExtPtr b = new_ext(ctx_);
    for (int i = 0; i < n; i += n_batch) {
        const int k = std::min(n_batch, n - i);
        int rc = decode_seq0(ctx_, b.get(), tokens + i, k);
        if (rc == 2) throw Cancelled{};
        if (rc == 1) throw std::runtime_error("no KV slot for the batch; the context is full");
        if (rc != 0) throw std::runtime_error("llama_process failed with code " + std::to_string(rc));
    }
}

TokenLogprob Session::logprob_of(llama_token token, int top, int32_t idx) const {
    const float* logits = llama_get_logits_ith(ctx_, idx);
    const int n = model_->n_vocab();
    float mx = *std::max_element(logits, logits + n);
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += std::exp((double) logits[i] - mx);
    const float log_z = mx + (float) std::log(sum);
    TokenLogprob lp{token, model_->token_bytes(token, true), logits[token] - log_z, {}};
    if (top > 0) {
        std::vector<llama_token> ids((size_t) n);
        for (int i = 0; i < n; ++i) ids[i] = i;
        const int k = std::min(top, n);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                          [&](llama_token a, llama_token b) { return logits[a] > logits[b]; });
        for (int i = 0; i < k; ++i)
            lp.top.push_back({ids[i], model_->token_bytes(ids[i], true), logits[ids[i]] - log_z});
    }
    return lp;
}

GenerateResult Session::generate(const std::string& prompt, const GenerateOptions& opts, const TokenSink& sink,
                                 bool keep_cancel) {
    validate(opts);
    if (!keep_cancel) cancel_.store(false);
    GenerateResult r;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<llama_token> prompt_tokens = model_->tokenize(prompt, opts.add_special, opts.parse_special);
    r.n_prompt = (int) prompt_tokens.size();
    if (prompt_tokens.empty()) throw std::invalid_argument("the prompt tokenized to no tokens");
    if (prompt_tokens.size() > n_ctx())
        throw std::invalid_argument("the prompt (" + std::to_string(prompt_tokens.size()) +
                                    " tokens) does not fit the context (n_ctx=" + std::to_string(n_ctx()) + ")");

    SamplerPtr smpl(build_sampler(*model_, opts.sampling, (int) n_ctx()), llama_sampler_free);

    // Prompt cache: keep the longest prefix shared with sequence 0's KV, but
    // decode at least the last prompt token so the sampler has fresh logits.
    size_t keep = 0;
    while (keep < cached_.size() && keep < prompt_tokens.size() && cached_[keep] == prompt_tokens[keep]) ++keep;
    if (keep >= prompt_tokens.size()) keep = prompt_tokens.size() - 1;
    llama_memory_t mem = llama_get_memory(ctx_);
    // a recurrent model cannot drop a suffix; start over
    if (keep == 0 || !llama_memory_seq_rm(mem, 0, (llama_pos) keep, -1)) {
        llama_memory_clear(mem, true);
        keep = 0;
    }
    cached_.resize(keep);
    r.n_cached = (int) keep;

    try {
        decode_tokens(prompt_tokens.data() + keep, (int) (prompt_tokens.size() - keep));
    } catch (const Cancelled&) {
        cached_.clear();  // a partial prefill leaves the KV inconsistent with cached_
        r.finish_reason = "cancelled";
        r.prompt_ms = ms_since(t0);
        return r;
    } catch (...) {
        cached_.clear();
        throw;
    }
    cached_ = prompt_tokens;
    r.prompt_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();

    SeqGen gen(*model_, opts, r, &sink);
    ExtPtr ext = new_ext(ctx_);
    std::vector<llama_token_data> cur;
    for (int i = 0; i < opts.max_tokens; ++i) {
        if (cancel_.load() || !gen.sink_ok()) { r.finish_reason = "cancelled"; break; }
        llama_token tok;
        int rc = sample_checked(smpl.get(), ctx_, -1, cur, tok);
        if (rc == SAMPLE_NONE_SELECTED)
            throw std::runtime_error("the sampler selected no token (a grammar may reject every token)");
        if (rc != SAMPLE_OK) throw std::runtime_error("no logits to sample from");
        if (!gen.accept(tok, [&] { return logprob_of(tok, opts.top_logprobs, -1); })) break;

        int drc = decode_seq0(ctx_, ext.get(), &tok, 1);
        if (drc == 2) { r.finish_reason = "cancelled"; cached_.clear(); break; }
        if (drc == 1) { r.finish_reason = "length"; break; }  // the context is full; the KV is unchanged
        if (drc != 0) {
            cached_.clear();
            throw std::runtime_error("llama_process failed with code " + std::to_string(drc));
        }
        cached_.push_back(tok);
    }
    gen.finish();
    r.generate_ms = ms_since(t1);
    return r;
}

std::vector<GenerateResult> Session::generate_batch(const std::vector<std::string>& prompts,
                                                    const GenerateOptions& opts) {
    validate(opts);
    const size_t n = prompts.size();
    if (n == 0) return {};
    if (n > llama_n_seq_max(ctx_))
        throw std::invalid_argument(std::to_string(n) + " prompts exceed the session's n_seq_max (" +
                                    std::to_string(llama_n_seq_max(ctx_)) + ")");
    cancel_.store(false);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::vector<llama_token>> toks(n);
    size_t total = 0;
    for (size_t s = 0; s < n; ++s) {
        toks[s] = model_->tokenize(prompts[s], opts.add_special, opts.parse_special);
        if (toks[s].empty()) throw std::invalid_argument("prompt " + std::to_string(s) + " tokenized to no tokens");
        total += toks[s].size();
    }
    if (total > n_ctx())
        throw std::invalid_argument("the prompts (" + std::to_string(total) +
                                    " tokens) do not fit the context (n_ctx=" + std::to_string(n_ctx()) + ")");

    std::vector<SamplerPtr> smpl;
    for (size_t s = 0; s < n; ++s)
        smpl.emplace_back(build_sampler(*model_, opts.sampling, (int) n_ctx()), llama_sampler_free);

    reset();  // the sequences overwrite the prompt cache
    std::vector<GenerateResult> r(n);
    std::vector<SeqGen> gen;
    gen.reserve(n);
    for (size_t s = 0; s < n; ++s) {
        r[s].n_prompt = (int) toks[s].size();
        gen.emplace_back(*model_, opts, r[s], nullptr);
    }

    const int32_t n_batch = (int32_t) llama_n_batch(ctx_);
    ExtPtr batch = new_ext(ctx_);
    int32_t n_tokens = 0;  // entries in batch
    auto clear = [&]() {
        llama_batch_ext_clear(batch.get());
        n_tokens = 0;
    };
    auto add = [&](llama_token t, llama_pos pos, llama_seq_id seq, bool logits) {
        add_entry(batch.get(), t, pos, seq, logits);
        ++n_tokens;
    };
    // 0 ok, 1 full, 2 cancelled
    auto decode = [&]() {
        int rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0 && rc != 1 && rc != 2) {
            reset();
            throw std::runtime_error("llama_process failed with code " + std::to_string(rc));
        }
        return rc;
    };
    auto end_all = [&](const char* why, std::vector<bool>& active) {
        for (size_t s = 0; s < n; ++s)
            if (active[s]) { r[s].finish_reason = why; active[s] = false; }
    };

    std::vector<bool> active(n, opts.max_tokens > 0);
    std::vector<int> n_sampled(n, 0);
    std::vector<llama_token> next(n);
    std::vector<llama_pos> pos(n, 0);
    std::vector<llama_token_data> cur;
    // Samples sequence s from batch row idx; on success next[s] holds the token to decode.
    auto sample = [&](size_t s, int32_t idx) {
        llama_token tok;
        int rc = sample_checked(smpl[s].get(), ctx_, idx, cur, tok);
        if (rc == SAMPLE_NONE_SELECTED)
            throw std::runtime_error("the sampler selected no token (a grammar may reject every token)");
        if (rc != SAMPLE_OK) throw std::runtime_error("no logits to sample from");
        ++n_sampled[s];
        if (gen[s].accept(tok, [&] { return logprob_of(tok, opts.top_logprobs, idx); })) next[s] = tok;
        else active[s] = false;
    };

    // Prefill in n_batch chunks; a sequence samples once the chunk holding its last token is decoded.
    bool stopped = false;
    {
        std::vector<std::pair<size_t, int32_t>> ready;  // (sequence, row) whose last token is in this chunk
        size_t s = 0, i = 0;
        while (s < n && !stopped) {
            clear();
            ready.clear();
            while (s < n && n_tokens < n_batch) {
                bool last = i + 1 == toks[s].size();
                if (last) ready.push_back({s, n_tokens});
                add(toks[s][i], (llama_pos) i, (llama_seq_id) s, last);
                if (++i == toks[s].size()) { pos[s] = (llama_pos) i; ++s; i = 0; }
            }
            int rc = decode();
            if (rc != 0) {
                reset();
                end_all(rc == 2 ? "cancelled" : "length", active);
                stopped = true;
                break;
            }
            for (auto [seq, row] : ready)
                if (active[seq]) sample(seq, row);
        }
    }
    const double prompt_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();

    while (!stopped) {
        if (cancel_.load()) { end_all("cancelled", active); break; }
        clear();
        std::vector<size_t> rows;
        for (size_t s = 0; s < n; ++s) {
            if (!active[s]) continue;
            if (n_sampled[s] == opts.max_tokens) { active[s] = false; continue; }  // "length"
            rows.push_back(s);
            add(next[s], pos[s], (llama_seq_id) s, true);
        }
        if (rows.empty()) break;
        int rc = decode();
        if (rc == 2) { end_all("cancelled", active); break; }
        if (rc == 1) { end_all("length", active); break; }  // the context is full
        for (size_t k = 0; k < rows.size(); ++k) {
            ++pos[rows[k]];
            sample(rows[k], (int32_t) k);
        }
    }
    reset();  // the KV no longer matches a prompt cache
    const double generate_ms = ms_since(t1);
    for (size_t s = 0; s < n; ++s) {
        gen[s].finish();
        r[s].prompt_ms = prompt_ms;
        r[s].generate_ms = generate_ms;
    }
    return r;
}

TokenStream::TokenStream(Session& session, std::string prompt, GenerateOptions opts, size_t capacity)
    : session_(session), capacity_(capacity) {
    session_.clear_cancel();  // a close() before the worker starts must still count
    worker_ = std::thread([this, prompt = std::move(prompt), opts = std::move(opts)] {
        auto sink = [this](const std::string& piece) {
            std::unique_lock<std::mutex> lk(mu_);
            space_cv_.wait(lk, [&] { return queue_.size() < capacity_ || closed_; });
            if (closed_) return false;
            queue_.push_back(piece);
            data_cv_.notify_one();
            return true;
        };
        GenerateResult r;
        std::exception_ptr err;
        try {
            r = session_.generate(prompt, opts, sink, /*keep_cancel=*/true);
        } catch (...) {
            err = std::current_exception();
        }
        std::lock_guard<std::mutex> lk(mu_);
        result_ = std::move(r);
        error_ = err;
        finished_ = true;
        data_cv_.notify_all();
    });
}

TokenStream::~TokenStream() { close(); }

TokenStream::Status TokenStream::next(std::string& piece, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!data_cv_.wait_for(lk, timeout, [&] { return !queue_.empty() || finished_ || closed_; }))
        return TIMEOUT;
    if (closed_ || queue_.empty()) return END;
    piece = std::move(queue_.front());
    queue_.pop_front();
    space_cv_.notify_one();
    return PIECE;
}

void TokenStream::close() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        if (!finished_) session_.cancel();
    }
    space_cv_.notify_all();
    data_cv_.notify_all();
    std::lock_guard<std::mutex> lk(join_mu_);
    if (worker_.joinable()) worker_.join();
}

}  // namespace inferna::core
