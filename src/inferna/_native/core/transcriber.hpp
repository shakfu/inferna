// inferna core: Transcriber, one whisper_context and a whisper_full call
// that returns segments. Plain C++ over whisper.h. Compiled with whisper.cpp's
// headers only: its ggml headers conflict with llama.cpp's.

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "whisper.h"

namespace inferna::core {

struct TranscriberOptions {
    bool use_gpu = true;
    bool flash_attn = true;
    int gpu_device = 0;
};

struct TranscribeOptions {
    std::string language = "en";  // "auto" detects it
    bool translate = false;
    int n_threads = 4;
    int beam_size = 0;  // 0: greedy with best_of candidates; > 1: beam search
    int best_of = 5;
    float temperature = 0.0f;
    float temperature_inc = 0.2f;  // fallback step on a failed decode; 0 turns fallback off
    std::string initial_prompt;
    bool no_timestamps = false;
    bool token_timestamps = false;
    int max_len = 0;  // max segment length in characters; 0: no limit
    bool split_on_word = false;
    // The span transcribed; whisper_full's own offset_ms/duration_ms keep decoding
    // the whole first 30 s window.
    int offset_ms = 0;
    int duration_ms = 0;  // 0: to the end
    float no_speech_thold = 0.6f;
    bool suppress_nst = false;
};

struct TranscribedToken {
    int id;
    std::string text;
    float p;
    int64_t t0_ms, t1_ms;
};

struct Segment {
    int64_t t0_ms = 0, t1_ms = 0;
    std::string text;
    float no_speech_prob = 0;
    bool speaker_turn_next = false;
    std::vector<TranscribedToken> tokens;  // filled with token_timestamps
};

struct TranscribeResult {
    std::vector<Segment> segments;
    std::string language;
    bool cancelled = false;
};

// Receives each new segment. Returning false cancels the transcription.
using SegmentSink = std::function<bool(const Segment&)>;

// One whisper_context. One caller at a time; cancel() may be called from any thread.
class Transcriber {
public:
    Transcriber(const std::string& path, const TranscriberOptions& opts);
    ~Transcriber();
    Transcriber(const Transcriber&) = delete;
    Transcriber& operator=(const Transcriber&) = delete;

    // 16 kHz mono float samples. Throws std::invalid_argument on bad options.
    TranscribeResult transcribe(const float* samples, size_t n, const TranscribeOptions& opts,
                                const SegmentSink& sink);
    void cancel() { cancel_.store(true); }

    bool is_multilingual() const;
    whisper_context* get() const { return ctx_; }

private:
    Segment segment(int i, bool with_tokens, int64_t shift_ms) const;

    whisper_context* ctx_ = nullptr;
    std::atomic<bool> cancel_{false};
};

}  // namespace inferna::core
