// Text embeddings. See embedder.hpp.

#include "embedder.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace inferna::core {

Embedder::Embedder(std::shared_ptr<const Model> model, const EmbedderOptions& opts)
    : model_(std::move(model)), opts_(opts) {
    if (opts.n_batch == 0) throw std::invalid_argument("n_batch must be > 0");
    llama_context_params p = llama_context_default_params();
    p.n_ctx = opts.n_ctx ? opts.n_ctx : (uint32_t) model_->n_ctx_train();
    // as llama.cpp's embedding example: a non-causal model needs each sequence in one ubatch
    p.n_batch = p.n_ubatch = opts.n_batch;
    // llama.cpp asserts n_seq_max <= n_batch (it reserves one output per sequence)
    p.n_seq_max = (uint32_t) std::min<size_t>(llama_max_parallel_sequences(), opts.n_batch);
    p.kv_unified = true;
    p.n_threads = p.n_threads_batch = opts.n_threads;
    p.embeddings = true;
    // per-token outputs pooled here: llama.cpp's pooling is per model type, and CLS/LAST
    // must also work on generative models
    p.pooling_type = LLAMA_POOLING_TYPE_NONE;
    p.no_perf = true;
    ctx_ = llama_init_from_model(model_->get(), p);
    if (!ctx_) throw std::runtime_error("Failed to create the embedding context; try a smaller n_ctx or n_batch");
}

Embedder::~Embedder() { llama_free(ctx_); }

int Embedder::n_embd() const { return llama_model_n_embd_out(model_->get()); }

uint32_t Embedder::max_tokens() const { return std::min(llama_n_ctx(ctx_), llama_n_batch(ctx_)); }

std::vector<Embedding> Embedder::embed(const std::vector<std::string>& texts) {
    const size_t limit = max_tokens();
    std::vector<std::vector<llama_token>> toks(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
        toks[i] = model_->tokenize(texts[i], true, false);
        if (toks[i].size() > limit) toks[i].resize(limit);
        if (toks[i].empty()) throw std::invalid_argument("text " + std::to_string(i) + " tokenized to no tokens");
    }
    std::vector<Embedding> out(texts.size());
    const size_t n_seq = llama_n_seq_max(ctx_);
    size_t first = 0, n_tok = 0;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > first && (n_tok + toks[i].size() > llama_n_batch(ctx_) || i - first == n_seq)) {
            run(toks, first, i - first, out);
            first = i;
            n_tok = 0;
        }
        n_tok += toks[i].size();
    }
    if (first < toks.size()) run(toks, first, toks.size() - first, out);
    return out;
}

void Embedder::run(const std::vector<std::vector<llama_token>>& toks, size_t first, size_t count,
                   std::vector<Embedding>& out) {
    std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext*)> b(llama_batch_ext_init(ctx_), llama_batch_ext_free);
    if (!b) throw std::bad_alloc();
    for (size_t s = 0; s < count; ++s)
        for (size_t i = 0; i < toks[first + s].size(); ++i) {
            int32_t idx = llama_batch_ext_add_token(b.get(), (llama_seq_id) s, toks[first + s][i]);
            if (idx < 0) throw std::runtime_error("cannot add a token to the batch (code " + std::to_string(idx) + ")");
            llama_pos pos = (llama_pos) i;
            llama_batch_ext_set_pos(b.get(), idx, &pos);
            llama_batch_ext_set_output_embd(b.get(), idx, true);
        }
    if (llama_memory_t mem = llama_get_memory(ctx_)) llama_memory_clear(mem, true);
    int rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, b.get());
    if (rc != 0) throw std::runtime_error("llama_process failed with code " + std::to_string(rc));

    const int d = n_embd();
    int32_t row = 0;
    for (size_t s = 0; s < count; ++s) {
        const int32_t len = (int32_t) toks[first + s].size();
        Embedding& e = out[first + s];
        e.n_tokens = len;
        e.vector.assign((size_t) d, 0.0f);
        auto at = [&](int32_t r) {
            const float* v = llama_get_embeddings_ith(ctx_, r);
            if (!v) throw std::runtime_error("no embedding for batch row " + std::to_string(r));
            return v;
        };
        if (opts_.pooling == Pooling::MEAN) {
            std::vector<double> acc((size_t) d, 0.0);
            for (int32_t k = 0; k < len; ++k) {
                const float* v = at(row + k);
                for (int j = 0; j < d; ++j) acc[j] += v[j];
            }
            for (int j = 0; j < d; ++j) e.vector[j] = (float) (acc[j] / len);
        } else {
            const float* v = at(opts_.pooling == Pooling::CLS ? row : row + len - 1);
            std::copy(v, v + d, e.vector.begin());
        }
        if (opts_.normalize) {
            double norm = 0;
            for (float x : e.vector) norm += (double) x * x;
            norm = std::sqrt(norm);
            if (norm > 0)
                for (float& x : e.vector) x = (float) (x / norm);
        }
        row += len;
    }
}

}  // namespace inferna::core
