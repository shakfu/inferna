// Text embeddings: per-token outputs pooled per sequence, several texts per decode.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/core.hpp"

namespace inferna::core {

enum class Pooling { MEAN, CLS, LAST };

struct EmbedderOptions {
    uint32_t n_ctx = 512;    // 0: the model's training context
    uint32_t n_batch = 512;  // tokens per decode; a text longer than min(n_ctx, n_batch) is truncated
    int n_threads = 4;
    Pooling pooling = Pooling::MEAN;
    bool normalize = true;  // L2
};

struct Embedding {
    std::vector<float> vector;
    int n_tokens = 0;  // after truncation
};

// One embedding context on a Model. One caller at a time.
class Embedder {
public:
    Embedder(std::shared_ptr<const Model> model, const EmbedderOptions& opts);
    ~Embedder();
    Embedder(const Embedder&) = delete;
    Embedder& operator=(const Embedder&) = delete;

    std::vector<Embedding> embed(const std::vector<std::string>& texts);
    int n_embd() const;
    uint32_t max_tokens() const;  // per text

private:
    void run(const std::vector<std::vector<llama_token>>& toks, size_t first, size_t count,
             std::vector<Embedding>& out);

    std::shared_ptr<const Model> model_;
    EmbedderOptions opts_;
    llama_context* ctx_ = nullptr;
};

}  // namespace inferna::core
