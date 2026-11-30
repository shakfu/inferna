"""whisper.cpp bindings."""

from collections.abc import Buffer, Sequence



class WHISPER:
    SAMPLE_RATE: int = 16000

    N_FFT: int = 400

    HOP_LENGTH: int = 160

    CHUNK_SIZE: int = 30

class WhisperSamplingStrategy:
    GREEDY: int = 0

    BEAM_SEARCH: int = 1

class WhisperAheadsPreset:
    NONE: int = 0

    N_TOP_MOST: int = 1

    CUSTOM: int = 2

    TINY_EN: int = 3

    TINY: int = 4

    BASE_EN: int = 5

    BASE: int = 6

    SMALL_EN: int = 7

    SMALL: int = 8

    MEDIUM_EN: int = 9

    MEDIUM: int = 10

    LARGE_V1: int = 11

    LARGE_V2: int = 12

    LARGE_V3: int = 13

    LARGE_V3_TURBO: int = 14

class WhisperGretype:
    END: int = 0

    ALT: int = 1

    RULE_REF: int = 2

    CHAR: int = 3

    CHAR_NOT: int = 4

    CHAR_RNG_UPPER: int = 5

    CHAR_ALT: int = 6

class WhisperContextParams:
    """
    Parameters for loading a WhisperContext: GPU use, flash attention, GPU device index, optional DTW token-timestamp alignment.
    """

    def __init__(self) -> None: ...

    @property
    def use_gpu(self) -> bool: ...

    @use_gpu.setter
    def use_gpu(self, arg: bool, /) -> None: ...

    @property
    def flash_attn(self) -> bool: ...

    @flash_attn.setter
    def flash_attn(self, arg: bool, /) -> None: ...

    @property
    def gpu_device(self) -> int: ...

    @gpu_device.setter
    def gpu_device(self, arg: int, /) -> None: ...

    @property
    def dtw_token_timestamps(self) -> bool: ...

    @dtw_token_timestamps.setter
    def dtw_token_timestamps(self, arg: bool, /) -> None: ...

    @property
    def dtw_aheads_preset(self) -> int: ...

    @dtw_aheads_preset.setter
    def dtw_aheads_preset(self, arg: int, /) -> None: ...

    @property
    def dtw_n_top(self) -> int: ...

    @dtw_n_top.setter
    def dtw_n_top(self, arg: int, /) -> None: ...

    @property
    def dtw_mem_size(self) -> int: ...

    @dtw_mem_size.setter
    def dtw_mem_size(self, arg: int, /) -> None: ...

class WhisperVadParams:
    """
    Voice-activity detection parameters: speech/silence thresholds and min/max durations applied to chunk audio before transcription.
    """

    def __init__(self) -> None: ...

    @property
    def threshold(self) -> float: ...

    @threshold.setter
    def threshold(self, arg: float, /) -> None: ...

    @property
    def min_speech_duration_ms(self) -> int: ...

    @min_speech_duration_ms.setter
    def min_speech_duration_ms(self, arg: int, /) -> None: ...

    @property
    def min_silence_duration_ms(self) -> int: ...

    @min_silence_duration_ms.setter
    def min_silence_duration_ms(self, arg: int, /) -> None: ...

    @property
    def max_speech_duration_s(self) -> float: ...

    @max_speech_duration_s.setter
    def max_speech_duration_s(self, arg: float, /) -> None: ...

    @property
    def speech_pad_ms(self) -> int: ...

    @speech_pad_ms.setter
    def speech_pad_ms(self, arg: int, /) -> None: ...

    @property
    def samples_overlap(self) -> float: ...

    @samples_overlap.setter
    def samples_overlap(self, arg: float, /) -> None: ...

class WhisperFullParams:
    """
    Parameters for whisper_full: sampling strategy, language, thread/segment controls, prompt tokens, timestamp options, VAD config.
    """

    def __init__(self, strategy: int = 0) -> None: ...

    @property
    def strategy(self) -> int: ...

    @strategy.setter
    def strategy(self, arg: int, /) -> None: ...

    @property
    def n_threads(self) -> int: ...

    @n_threads.setter
    def n_threads(self, arg: int, /) -> None: ...

    @property
    def n_max_text_ctx(self) -> int: ...

    @n_max_text_ctx.setter
    def n_max_text_ctx(self, arg: int, /) -> None: ...

    @property
    def offset_ms(self) -> int: ...

    @offset_ms.setter
    def offset_ms(self, arg: int, /) -> None: ...

    @property
    def duration_ms(self) -> int: ...

    @duration_ms.setter
    def duration_ms(self, arg: int, /) -> None: ...

    @property
    def translate(self) -> bool: ...

    @translate.setter
    def translate(self, arg: bool, /) -> None: ...

    @property
    def no_context(self) -> bool: ...

    @no_context.setter
    def no_context(self, arg: bool, /) -> None: ...

    @property
    def no_timestamps(self) -> bool: ...

    @no_timestamps.setter
    def no_timestamps(self, arg: bool, /) -> None: ...

    @property
    def single_segment(self) -> bool: ...

    @single_segment.setter
    def single_segment(self, arg: bool, /) -> None: ...

    @property
    def print_special(self) -> bool: ...

    @print_special.setter
    def print_special(self, arg: bool, /) -> None: ...

    @property
    def print_progress(self) -> bool: ...

    @print_progress.setter
    def print_progress(self, arg: bool, /) -> None: ...

    @property
    def print_realtime(self) -> bool: ...

    @print_realtime.setter
    def print_realtime(self, arg: bool, /) -> None: ...

    @property
    def print_timestamps(self) -> bool: ...

    @print_timestamps.setter
    def print_timestamps(self, arg: bool, /) -> None: ...

    @property
    def token_timestamps(self) -> bool: ...

    @token_timestamps.setter
    def token_timestamps(self, arg: bool, /) -> None: ...

    @property
    def temperature(self) -> float: ...

    @temperature.setter
    def temperature(self, arg: float, /) -> None: ...

    @property
    def language(self) -> str | None: ...

    @language.setter
    def language(self, arg: str | None) -> None: ...

    @property
    def thold_pt(self) -> float: ...

    @thold_pt.setter
    def thold_pt(self, arg: float, /) -> None: ...

    @property
    def thold_ptsum(self) -> float: ...

    @thold_ptsum.setter
    def thold_ptsum(self, arg: float, /) -> None: ...

    @property
    def max_len(self) -> int: ...

    @max_len.setter
    def max_len(self, arg: int, /) -> None: ...

    @property
    def split_on_word(self) -> bool: ...

    @split_on_word.setter
    def split_on_word(self, arg: bool, /) -> None: ...

    @property
    def max_tokens(self) -> int: ...

    @max_tokens.setter
    def max_tokens(self, arg: int, /) -> None: ...

    @property
    def debug_mode(self) -> bool: ...

    @debug_mode.setter
    def debug_mode(self, arg: bool, /) -> None: ...

    @property
    def audio_ctx(self) -> int: ...

    @audio_ctx.setter
    def audio_ctx(self, arg: int, /) -> None: ...

    @property
    def tdrz_enable(self) -> bool: ...

    @tdrz_enable.setter
    def tdrz_enable(self, arg: bool, /) -> None: ...

    @property
    def suppress_regex(self) -> str | None: ...

    @suppress_regex.setter
    def suppress_regex(self, arg: str | None) -> None: ...

    @property
    def initial_prompt(self) -> str | None: ...

    @initial_prompt.setter
    def initial_prompt(self, arg: str | None) -> None: ...

    @property
    def carry_initial_prompt(self) -> bool: ...

    @carry_initial_prompt.setter
    def carry_initial_prompt(self, arg: bool, /) -> None: ...

    @property
    def detect_language(self) -> bool: ...

    @detect_language.setter
    def detect_language(self, arg: bool, /) -> None: ...

    @property
    def suppress_blank(self) -> bool: ...

    @suppress_blank.setter
    def suppress_blank(self, arg: bool, /) -> None: ...

    @property
    def suppress_nst(self) -> bool: ...

    @suppress_nst.setter
    def suppress_nst(self, arg: bool, /) -> None: ...

    @property
    def max_initial_ts(self) -> float: ...

    @max_initial_ts.setter
    def max_initial_ts(self, arg: float, /) -> None: ...

    @property
    def length_penalty(self) -> float: ...

    @length_penalty.setter
    def length_penalty(self, arg: float, /) -> None: ...

    @property
    def temperature_inc(self) -> float: ...

    @temperature_inc.setter
    def temperature_inc(self, arg: float, /) -> None: ...

    @property
    def entropy_thold(self) -> float: ...

    @entropy_thold.setter
    def entropy_thold(self, arg: float, /) -> None: ...

    @property
    def logprob_thold(self) -> float: ...

    @logprob_thold.setter
    def logprob_thold(self, arg: float, /) -> None: ...

    @property
    def no_speech_thold(self) -> float: ...

    @no_speech_thold.setter
    def no_speech_thold(self, arg: float, /) -> None: ...

    @property
    def greedy_best_of(self) -> int: ...

    @greedy_best_of.setter
    def greedy_best_of(self, arg: int, /) -> None: ...

    @property
    def beam_size(self) -> int: ...

    @beam_size.setter
    def beam_size(self, arg: int, /) -> None: ...

    @property
    def beam_patience(self) -> float: ...

    @beam_patience.setter
    def beam_patience(self, arg: float, /) -> None: ...

    @property
    def grammar_penalty(self) -> float: ...

    @grammar_penalty.setter
    def grammar_penalty(self, arg: float, /) -> None: ...

    @property
    def vad(self) -> bool: ...

    @vad.setter
    def vad(self, arg: bool, /) -> None: ...

    @property
    def vad_model_path(self) -> str | None: ...

    @vad_model_path.setter
    def vad_model_path(self, arg: str | None) -> None: ...

    @property
    def vad_params(self) -> WhisperVadParams: ...

    @vad_params.setter
    def vad_params(self, arg: WhisperVadParams, /) -> None: ...

class WhisperTokenData:
    """
    Per-token result from whisper inference: id, text-token id, log-probabilities, voice-print, and start/end timestamps.
    """

    def __init__(self) -> None: ...

    @property
    def id(self) -> int: ...

    @property
    def tid(self) -> int: ...

    @property
    def p(self) -> float: ...

    @property
    def plog(self) -> float: ...

    @property
    def pt(self) -> float: ...

    @property
    def ptsum(self) -> float: ...

    @property
    def t0(self) -> int: ...

    @property
    def t1(self) -> int: ...

    @property
    def t_dtw(self) -> int: ...

    @property
    def vlen(self) -> float: ...

class WhisperContext:
    """
    A loaded whisper.cpp model + inference state. Run transcription via full(samples, params); read results via the n_segments / segment_text APIs.
    """

    def __init__(self, model_path: str, params: WhisperContextParams | None = None) -> None: ...

    @property
    def _busy_lock(self) -> object: ...

    def _try_acquire_busy(self) -> None: ...

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

    def version(self) -> str: ...

    def system_info(self) -> str: ...

    def n_vocab(self) -> int: ...

    def n_text_ctx(self) -> int: ...

    def n_audio_ctx(self) -> int: ...

    def is_multilingual(self) -> bool: ...

    def model_n_vocab(self) -> int: ...

    def model_n_audio_ctx(self) -> int: ...

    def model_n_audio_state(self) -> int: ...

    def model_n_audio_head(self) -> int: ...

    def model_n_audio_layer(self) -> int: ...

    def model_n_text_ctx(self) -> int: ...

    def model_n_text_state(self) -> int: ...

    def model_n_text_head(self) -> int: ...

    def model_n_text_layer(self) -> int: ...

    def model_n_mels(self) -> int: ...

    def model_ftype(self) -> int: ...

    def model_type(self) -> int: ...

    def model_type_readable(self) -> str: ...

    def token_to_str(self, arg: int, /) -> str: ...

    def token_eot(self) -> int: ...

    def token_sot(self) -> int: ...

    def token_solm(self) -> int: ...

    def token_prev(self) -> int: ...

    def token_nosp(self) -> int: ...

    def token_not(self) -> int: ...

    def token_beg(self) -> int: ...

    def token_lang(self, arg: int, /) -> int: ...

    def token_translate(self) -> int: ...

    def token_transcribe(self) -> int: ...

    def tokenize(self, text: str, max_tokens: int = 512) -> list[int]: ...

    def token_count(self, arg: str, /) -> int: ...

    def lang_max_id(self) -> int: ...

    def lang_id(self, arg: str, /) -> int: ...

    def lang_str(self, arg: int, /) -> str | None: ...

    def lang_str_full(self, arg: int, /) -> str | None: ...

    def full(self, samples: Buffer, params: WhisperFullParams | None = None) -> int: ...

    def full_parallel(self, samples: Buffer, params: WhisperFullParams | None = None, n_processors: int = 2) -> None:
        """
        Split the audio into n_processors chunks run on parallel states; results are merged into this context. Words at chunk boundaries can be lost.
        """

    def get_timings(self) -> dict[str, float] | None:
        """
        Mean ms per sample/encode/decode/batchd/prompt call on the default state.
        """

    def print_timings(self) -> None: ...

    def reset_timings(self) -> None: ...

    def full_n_segments(self) -> int: ...

    def full_lang_id(self) -> int: ...

    def full_get_segment_t0(self, i: int) -> int: ...

    def full_get_segment_t1(self, i: int) -> int: ...

    def full_get_segment_speaker_turn_next(self, i: int) -> bool:
        """
        True if the next segment is predicted as a speaker turn (needs tdrz_enable).
        """

    def full_get_segment_text(self, i: int) -> str: ...

    def full_get_segment_no_speech_prob(self, i: int) -> float: ...

    def full_n_tokens(self, i: int) -> int: ...

    def full_get_token_text(self, i: int, j: int) -> str: ...

    def full_get_token_id(self, i: int, j: int) -> int: ...

    def full_get_token_data(self, i: int, j: int) -> WhisperTokenData: ...

    def full_get_token_p(self, i: int, j: int) -> float: ...

    def full_get_token_t0(self, i: int, j: int) -> int:
        """
        Token start in centiseconds on the original audio timeline (VAD-mapped).
        """

    def full_get_token_t1(self, i: int, j: int) -> int:
        """Token end in centiseconds on the original audio timeline (VAD-mapped)."""

    def full_n_vad_segments(self) -> int:
        """Speech segments found by VAD in the last full() call; 0 without VAD."""

    def full_get_vad_segment_t0(self, i: int) -> int:
        """VAD segment start in centiseconds on the original audio timeline."""

    def full_get_vad_segment_t1(self, i: int) -> int:
        """VAD segment end in centiseconds on the original audio timeline."""

    def pcm_to_mel(self, samples: Buffer, n_threads: int = 1) -> None:
        """Compute the log mel spectrogram of 16 kHz mono samples."""

    def set_mel(self, mel: Buffer) -> None:
        """
        Set a log mel spectrogram of shape (n_mels, n_len) instead of pcm_to_mel().
        """

    def n_len(self) -> int:
        """Mel length in frames (10 ms each)."""

    def encode(self, offset: int = 0, n_threads: int = 1) -> None:
        """Run the encoder on the mel from frame `offset`."""

    def decode(self, tokens: Sequence[int], n_past: int = 0, n_threads: int = 1) -> None:
        """Decode tokens after the first n_past cached ones; call encode() first."""

    def get_logits(self) -> memoryview:
        """Logits of the last token of the last decode(), shape (n_vocab,)."""

    def lang_auto_detect(self, offset_ms: int = 0, n_threads: int = 1) -> tuple:
        """
        Detect the language from the mel at offset_ms: (lang_id, probs indexed by lang id).
        """

class WhisperState:
    """
    An inference state on a shared WhisperContext. Each state holds its own buffers and results, so states can run full() concurrently on separate threads; read results with the same full_* getters as WhisperContext.
    """

    def __init__(self, ctx: object) -> None: ...

    def close(self) -> None:
        """Free the state's buffers; it is unusable afterwards."""

    @property
    def is_valid(self) -> bool: ...

    @property
    def ctx(self) -> WhisperContext: ...

    @property
    def _busy_lock(self) -> object: ...

    def full(self, samples: Buffer, params: WhisperFullParams | None = None) -> None: ...

    def full_n_segments(self) -> int: ...

    def full_lang_id(self) -> int: ...

    def full_get_segment_t0(self, i: int) -> int: ...

    def full_get_segment_t1(self, i: int) -> int: ...

    def full_get_segment_speaker_turn_next(self, i: int) -> bool:
        """
        True if the next segment is predicted as a speaker turn (needs tdrz_enable).
        """

    def full_get_segment_text(self, i: int) -> str: ...

    def full_get_segment_no_speech_prob(self, i: int) -> float: ...

    def full_n_tokens(self, i: int) -> int: ...

    def full_get_token_text(self, i: int, j: int) -> str: ...

    def full_get_token_id(self, i: int, j: int) -> int: ...

    def full_get_token_data(self, i: int, j: int) -> WhisperTokenData: ...

    def full_get_token_p(self, i: int, j: int) -> float: ...

    def full_get_token_t0(self, i: int, j: int) -> int:
        """
        Token start in centiseconds on the original audio timeline (VAD-mapped).
        """

    def full_get_token_t1(self, i: int, j: int) -> int:
        """Token end in centiseconds on the original audio timeline (VAD-mapped)."""

    def full_n_vad_segments(self) -> int:
        """Speech segments found by VAD in the last full() call; 0 without VAD."""

    def full_get_vad_segment_t0(self, i: int) -> int:
        """VAD segment start in centiseconds on the original audio timeline."""

    def full_get_vad_segment_t1(self, i: int) -> int:
        """VAD segment end in centiseconds on the original audio timeline."""

    def pcm_to_mel(self, samples: Buffer, n_threads: int = 1) -> None:
        """Compute the log mel spectrogram of 16 kHz mono samples."""

    def set_mel(self, mel: Buffer) -> None:
        """
        Set a log mel spectrogram of shape (n_mels, n_len) instead of pcm_to_mel().
        """

    def n_len(self) -> int:
        """Mel length in frames (10 ms each)."""

    def encode(self, offset: int = 0, n_threads: int = 1) -> None:
        """Run the encoder on the mel from frame `offset`."""

    def decode(self, tokens: Sequence[int], n_past: int = 0, n_threads: int = 1) -> None:
        """Decode tokens after the first n_past cached ones; call encode() first."""

    def get_logits(self) -> memoryview:
        """Logits of the last token of the last decode(), shape (n_vocab,)."""

    def lang_auto_detect(self, offset_ms: int = 0, n_threads: int = 1) -> tuple:
        """
        Detect the language from the mel at offset_ms: (lang_id, probs indexed by lang id).
        """

class WhisperVadContextParams:
    def __init__(self) -> None: ...

    @property
    def n_threads(self) -> int: ...

    @n_threads.setter
    def n_threads(self, arg: int, /) -> None: ...

    @property
    def use_gpu(self) -> bool: ...

    @use_gpu.setter
    def use_gpu(self, arg: bool, /) -> None: ...

    @property
    def gpu_device(self) -> int: ...

    @gpu_device.setter
    def gpu_device(self, arg: int, /) -> None: ...

class WhisperVadContext:
    """
    Silero voice activity detection on 16 kHz mono samples, without a whisper model. detect_speech() computes one speech probability per window; segments_* turn probabilities into (t0, t1) speech segments in centiseconds.
    """

    def __init__(self, model_path: str, params: WhisperVadContextParams | None = None) -> None: ...

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

    @property
    def _busy_lock(self) -> object: ...

    def detect_speech(self, samples: Buffer, reset: bool = True) -> None:
        """
        Compute speech probabilities. reset=False keeps the LSTM state from the previous call, for streaming; call reset_state() between utterances.
        """

    def reset_state(self) -> None: ...

    def probs(self) -> memoryview:
        """Speech probability per window from the last detect_speech()."""

    def segments_from_probs(self, params: WhisperVadParams | None = None) -> list:
        """
        Speech segments [(t0, t1)] in centiseconds from the last detect_speech().
        """

    def segments_from_samples(self, samples: Buffer, params: WhisperVadParams | None = None) -> list:
        """detect_speech() then segments_from_probs()."""

def ggml_backend_load_all() -> None:
    """Load all available ggml backends (CUDA, Metal, Vulkan, etc.)."""

def disable_logging() -> None:
    """Suppress all C-level log output from whisper.cpp and ggml."""

def version() -> str:
    """whisper.cpp version string of the linked library."""

def print_system_info() -> str:
    """Multi-line system / build / SIMD capability summary string."""

def lang_max_id() -> int:
    """Largest valid integer language id known to whisper."""

def lang_id(lang: str) -> int:
    """
    Map an ISO-639 short language code (e.g. 'en') to its integer language id, or -1 if unknown.
    """

def lang_str(id: int) -> str | None: ...

def lang_str_full(id: int) -> str | None: ...
