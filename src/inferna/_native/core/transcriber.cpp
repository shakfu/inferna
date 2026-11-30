// inferna core: Transcriber. See transcriber.hpp.

#include "transcriber.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace inferna::core {

namespace {

constexpr int64_t kSamplesPerMs = WHISPER_SAMPLE_RATE / 1000;

struct Run {
    Transcriber* self;
    const SegmentSink* sink;
    std::atomic<bool>* cancel;
    bool with_tokens;
    int64_t shift_ms;
    std::vector<Segment>* out;
    Segment (*make)(Transcriber*, int, bool, int64_t);
};

}  // namespace

Transcriber::Transcriber(const std::string& path, const TranscriberOptions& opts) {
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = opts.use_gpu;
    cp.flash_attn = opts.flash_attn;
    cp.gpu_device = opts.gpu_device;
    ctx_ = whisper_init_from_file_with_params(path.c_str(), cp);
    if (!ctx_) throw std::invalid_argument("Failed to load whisper model from " + path);
}

Transcriber::~Transcriber() { whisper_free(ctx_); }

bool Transcriber::is_multilingual() const { return whisper_is_multilingual(ctx_) != 0; }

Segment Transcriber::segment(int i, bool with_tokens, int64_t shift_ms) const {
    Segment s;
    s.t0_ms = whisper_full_get_segment_t0(ctx_, i) * 10 + shift_ms;  // whisper counts in 10 ms units
    s.t1_ms = whisper_full_get_segment_t1(ctx_, i) * 10 + shift_ms;
    const char* text = whisper_full_get_segment_text(ctx_, i);
    s.text = text ? text : "";
    s.no_speech_prob = whisper_full_get_segment_no_speech_prob(ctx_, i);
    s.speaker_turn_next = whisper_full_get_segment_speaker_turn_next(ctx_, i);
    if (with_tokens) {
        const whisper_token eot = whisper_token_eot(ctx_);
        for (int j = 0, n = whisper_full_n_tokens(ctx_, i); j < n; ++j) {
            whisper_token_data d = whisper_full_get_token_data(ctx_, i, j);
            if (d.id >= eot) continue;  // timestamp and control tokens
            const char* t = whisper_full_get_token_text(ctx_, i, j);
            s.tokens.push_back({d.id, t ? t : "", d.p, d.t0 * 10 + shift_ms, d.t1 * 10 + shift_ms});
        }
    }
    return s;
}

TranscribeResult Transcriber::transcribe(const float* samples, size_t n, const TranscribeOptions& o,
                                         const SegmentSink& sink) {
    if (n == 0) throw std::invalid_argument("the audio is empty");
    if (n > (size_t) std::numeric_limits<int>::max()) throw std::invalid_argument("the audio is too long");
    if (o.n_threads < 1) throw std::invalid_argument("n_threads must be >= 1");
    if (o.beam_size < 0 || o.best_of < 1) throw std::invalid_argument("beam_size must be >= 0 and best_of >= 1");
    if (o.offset_ms < 0 || o.duration_ms < 0) throw std::invalid_argument("offset_ms and duration_ms must be >= 0");
    const size_t begin = (size_t) o.offset_ms * kSamplesPerMs;
    if (begin >= n) throw std::invalid_argument("offset is past the end of the audio");
    const size_t end = o.duration_ms ? std::min(n, begin + (size_t) o.duration_ms * kSamplesPerMs) : n;
    if (o.language != "auto" && whisper_lang_id(o.language.c_str()) < 0)
        throw std::invalid_argument("unknown language: " + o.language);
    if (!is_multilingual() && (o.translate || (o.language != "en" && o.language != "auto")))
        throw std::invalid_argument("this model is English-only; use language='en' without translate");

    const bool beam = o.beam_size > 1;
    whisper_full_params p = whisper_full_default_params(beam ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    p.n_threads = o.n_threads;
    p.language = o.language.c_str();
    p.translate = o.translate;
    p.detect_language = false;
    p.no_timestamps = o.no_timestamps;
    p.token_timestamps = o.token_timestamps || o.max_len > 0;
    p.max_len = o.max_len;
    p.split_on_word = o.split_on_word;
    p.temperature = o.temperature;
    p.temperature_inc = o.temperature_inc;
    p.no_speech_thold = o.no_speech_thold;
    p.suppress_nst = o.suppress_nst;
    p.greedy.best_of = o.best_of;
    if (beam) p.beam_search.beam_size = o.beam_size;
    if (!o.initial_prompt.empty()) p.initial_prompt = o.initial_prompt.c_str();
    p.print_progress = false;
    p.print_realtime = false;
    p.print_timestamps = false;
    p.print_special = false;

    cancel_.store(false);
    TranscribeResult r;
    Run run{this, &sink, &cancel_, o.token_timestamps, o.offset_ms, &r.segments,
            [](Transcriber* t, int i, bool tok, int64_t shift) { return t->segment(i, tok, shift); }};
    p.abort_callback = [](void* data) { return static_cast<std::atomic<bool>*>(data)->load(); };
    p.abort_callback_user_data = &cancel_;
    p.encoder_begin_callback = [](whisper_context*, whisper_state*, void* data) {
        return !static_cast<std::atomic<bool>*>(data)->load();
    };
    p.encoder_begin_callback_user_data = &cancel_;
    p.new_segment_callback = [](whisper_context* ctx, whisper_state*, int n_new, void* data) {
        auto* run = static_cast<Run*>(data);
        const int n = whisper_full_n_segments(ctx);
        for (int i = n - n_new; i < n; ++i) {
            run->out->push_back(run->make(run->self, i, run->with_tokens, run->shift_ms));
            if (*run->sink && !(*run->sink)(run->out->back())) run->cancel->store(true);
        }
    };
    p.new_segment_callback_user_data = &run;

    const int rc = whisper_full(ctx_, p, samples + begin, (int) (end - begin));
    r.cancelled = cancel_.load();
    if (rc != 0 && !r.cancelled) throw std::runtime_error("whisper_full failed with code " + std::to_string(rc));
    const char* lang = whisper_lang_str(whisper_full_lang_id(ctx_));
    r.language = lang ? lang : o.language;
    return r;
}

}  // namespace inferna::core
