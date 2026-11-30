"""High-level Model and Session, implemented in C++."""

from collections.abc import Buffer, Sequence
from typing import Any, Self

import inferna.core


class TemplateError(RuntimeError):
    pass

def render_template(source: str, variables: dict) -> str:
    """
    Render a Jinja template with llama.cpp's engine. Raises TemplateError when it fails.
    """

class Model:
    """
    A loaded model, immutable after load. Share one Model between any number of Sessions on any threads.
    """

    def __init__(self, path: str, *, n_gpu_layers: int = -1, main_gpu: int = 0, split_mode: int = 1, tensor_split: Sequence[float] = [], use_mmap: bool = True, use_mlock: bool = False, vocab_only: bool = False) -> None: ...

    @property
    def path(self) -> str: ...

    @property
    def n_vocab(self) -> int: ...

    @property
    def n_ctx_train(self) -> int: ...

    @property
    def n_embd(self) -> int: ...

    @property
    def n_params(self) -> int: ...

    @property
    def size(self) -> int:
        """Total tensor size in bytes."""

    @property
    def desc(self) -> str: ...

    @property
    def chat_template(self) -> str | None:
        """The model's embedded chat template, or None."""

    def get_default_chat_template(self) -> str:
        r"""The model's embedded chat template, or \'\'."""

    def get_default_chat_template_by_name(self, name: str) -> str:
        r"""The chat template stored under name, or \'\'."""

    def load_lora(self, path: str) -> LoraAdapter:
        """
        Load a GGUF LoRA adapter for this model. Apply it with Session.set_loras. The model frees it.
        """

    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = False) -> list[int]: ...

    def detokenize(self, tokens: Sequence[int], special: bool = False) -> str: ...

    def is_eog(self, token: int) -> bool: ...

    def apply_chat_template(self, messages: object, *, add_generation_prompt: bool = True, template: str | None = None, use_jinja: bool = True, enable_thinking: bool = True, chat_template_kwargs: dict | None = None) -> str:
        """
        Render OpenAI-style messages with the model's chat template, or template (Jinja source or a built-in name such as 'chatml'), through llama.cpp's common library. use_jinja=False selects llama_chat_apply_template's built-in formats. chat_template_kwargs adds template variables. Raises ValueError for malformed messages and TemplateError when the template fails.
        """

    def tts_prompt(self, text: str, language: str = '', voice: str = '') -> str | None:
        """The model's 'tts' template rendered for text, or None if it has none."""

class LoraAdapter:
    """A LoRA adapter from Model.load_lora."""

    @property
    def path(self) -> str: ...

    @property
    def model(self) -> Model: ...

    def __repr__(self) -> str: ...

class SamplerOptions:
    """
    Sampling settings. temperature 0 is greedy; mirostat 1 or 2 replaces top-k/top-p/min-p.
    """

    def __init__(self) -> None: ...

    @property
    def temperature(self) -> float: ...

    @temperature.setter
    def temperature(self, arg: float, /) -> None: ...

    @property
    def top_k(self) -> int: ...

    @top_k.setter
    def top_k(self, arg: int, /) -> None: ...

    @property
    def top_p(self) -> float: ...

    @top_p.setter
    def top_p(self, arg: float, /) -> None: ...

    @property
    def min_p(self) -> float: ...

    @min_p.setter
    def min_p(self, arg: float, /) -> None: ...

    @property
    def typical_p(self) -> float: ...

    @typical_p.setter
    def typical_p(self, arg: float, /) -> None: ...

    @property
    def typical_min_keep(self) -> int: ...

    @typical_min_keep.setter
    def typical_min_keep(self, arg: int, /) -> None: ...

    @property
    def repeat_penalty(self) -> float: ...

    @repeat_penalty.setter
    def repeat_penalty(self, arg: float, /) -> None: ...

    @property
    def frequency_penalty(self) -> float: ...

    @frequency_penalty.setter
    def frequency_penalty(self, arg: float, /) -> None: ...

    @property
    def presence_penalty(self) -> float: ...

    @presence_penalty.setter
    def presence_penalty(self, arg: float, /) -> None: ...

    @property
    def penalty_last_n(self) -> int: ...

    @penalty_last_n.setter
    def penalty_last_n(self, arg: int, /) -> None: ...

    @property
    def mirostat(self) -> int: ...

    @mirostat.setter
    def mirostat(self, arg: int, /) -> None: ...

    @property
    def mirostat_tau(self) -> float: ...

    @mirostat_tau.setter
    def mirostat_tau(self, arg: float, /) -> None: ...

    @property
    def mirostat_eta(self) -> float: ...

    @mirostat_eta.setter
    def mirostat_eta(self, arg: float, /) -> None: ...

    @property
    def xtc_probability(self) -> float: ...

    @xtc_probability.setter
    def xtc_probability(self, arg: float, /) -> None: ...

    @property
    def xtc_threshold(self) -> float: ...

    @xtc_threshold.setter
    def xtc_threshold(self, arg: float, /) -> None: ...

    @property
    def dynatemp_range(self) -> float: ...

    @dynatemp_range.setter
    def dynatemp_range(self, arg: float, /) -> None: ...

    @property
    def dynatemp_exponent(self) -> float: ...

    @dynatemp_exponent.setter
    def dynatemp_exponent(self, arg: float, /) -> None: ...

    @property
    def seed(self) -> int: ...

    @seed.setter
    def seed(self, arg: int, /) -> None: ...

    @property
    def logit_bias(self) -> list[tuple[int, float]]:
        """List of (token, bias) pairs."""

    @logit_bias.setter
    def logit_bias(self, arg: Sequence[tuple[int, float]], /) -> None: ...

    @property
    def grammar(self) -> str | None:
        """GBNF grammar, or None."""

    @grammar.setter
    def grammar(self, arg: str | None) -> None: ...

    @property
    def grammar_root(self) -> str: ...

    @grammar_root.setter
    def grammar_root(self, arg: str, /) -> None: ...

class GenerateResult:
    @property
    def text(self) -> str: ...

    @property
    def finish_reason(self) -> str:
        """'stop', 'length' or 'cancelled'."""

    @property
    def tokens(self) -> list[int]:
        """Generated token ids, end-of-generation excluded."""

    @property
    def n_prompt(self) -> int: ...

    @property
    def n_cached(self) -> int:
        """Prompt tokens reused from the KV cache."""

    @property
    def prompt_ms(self) -> float: ...

    @property
    def generate_ms(self) -> float: ...

    @property
    def logprobs(self) -> list[tuple[int, str, float, list[tuple[int, str, float]]]] | None:
        """
        One (token, piece, logprob, [(token, piece, logprob), ...]) per generated token, or None unless requested.
        """

class Session:
    """
    One inference context on a Model, with its KV cache. One caller at a time: a concurrent call raises RuntimeError. cancel() may be called from any thread.
    """

    def __init__(self, model: object, *, n_ctx: int = 0, n_batch: int = 2048, n_ubatch: int = 512, n_threads: int = -1, n_threads_batch: int = -1, n_seq_max: int = 1) -> None:
        """
        n_ctx 0 uses the model's training context. n_seq_max bounds generate_batch().
        """

    @property
    def model(self) -> Model: ...

    @property
    def n_ctx(self) -> int: ...

    @property
    def n_batch(self) -> int: ...

    @property
    def cached_tokens(self) -> list[int]:
        """Tokens whose KV the next generate() can reuse."""

    @property
    def n_threads(self) -> int: ...

    @property
    def n_threads_batch(self) -> int: ...

    def set_loras(self, loras: Sequence[tuple[LoraAdapter, float]]) -> None:
        """
        Apply exactly these (adapter, scale) pairs; [] removes all. Clears the prompt cache.
        """

    def set_threads(self, n_threads: int, n_threads_batch: int) -> None: ...

    def reset(self) -> None:
        """Clear the KV cache and the prompt cache."""

    def cancel(self) -> None:
        """
        Stop a running generate() from any thread. It returns with finish_reason 'cancelled'.
        """

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

    def generate(self, prompt: str, sampling: SamplerOptions | None = None, *, max_tokens: int = 512, stop: Sequence[str] = [], add_special: bool = True, parse_special: bool = True, logprobs: bool = False, top_logprobs: int = 0, on_token: object | None = None) -> GenerateResult:
        """
        Generate from prompt, reusing the KV of the longest prefix shared with the last call. on_token(piece) receives UTF-8-complete text; an exception it raises stops generation and is re-raised here. Runs without the GIL.
        """

    def generate_batch(self, prompts: Sequence[str], sampling: SamplerOptions | None = None, *, max_tokens: int = 512, stop: Sequence[str] = [], add_special: bool = True, parse_special: bool = True, logprobs: bool = False, top_logprobs: int = 0) -> list[GenerateResult]:
        """
        Generate from up to n_seq_max prompts at once, one sequence and one sampler each, decoded together. Returns one GenerateResult per prompt. Clears the prompt cache. cancel() stops every sequence. Runs without the GIL.
        """

    def stream(self, prompt: str, sampling: SamplerOptions | None = None, *, max_tokens: int = 512, stop: Sequence[str] = [], add_special: bool = True, parse_special: bool = True, logprobs: bool = False, top_logprobs: int = 0) -> TokenStream:
        """
        Start generate() on a worker thread and return a TokenStream of its pieces. The Session stays in use until the stream ends or is closed.
        """

class Embedder:
    """
    Text embeddings on a Model: per-token outputs pooled per text, several texts per decode. One caller at a time: a concurrent call raises RuntimeError.
    """

    def __init__(self, model: object, *, n_ctx: int = 512, n_batch: int = 512, n_threads: int = -1, pooling: str = 'mean', normalize: bool = True) -> None:
        """
        A text longer than min(n_ctx, n_batch) tokens is truncated. normalize is L2.
        """

    @property
    def model(self) -> Model: ...

    @property
    def n_embd(self) -> int: ...

    @property
    def max_tokens(self) -> int:
        """Tokens per text; longer texts are truncated."""

    def embed(self, texts: Sequence[str], *, return_counts: bool = False) -> list[Any]:
        """
        One float32 memoryview per text, or (vector, n_tokens) pairs with return_counts. Runs without the GIL.
        """

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

class TokenStream:
    """
    Iterator over the pieces of a running generate(). close(), or garbage collection, cancels and joins the worker.
    """

    def __iter__(self) -> Self: ...

    def __next__(self) -> str: ...

    def close(self) -> None:
        """
        Cancel generation if it is running and wait for the worker. Idempotent.
        """

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> None: ...

    @property
    def result(self) -> GenerateResult | None:
        """
        The GenerateResult once the stream has ended or been closed; None before that or after an error.
        """

class Transcriber:
    """
    Speech to text with a whisper.cpp model. One caller at a time: a concurrent call raises RuntimeError. cancel() may be called from any thread.
    """

    def __init__(self, path: str, *, use_gpu: bool = True, flash_attn: bool = True, gpu_device: int = 0) -> None: ...

    @property
    def is_multilingual(self) -> bool: ...

    def transcribe(self, audio: Buffer, *, language: str = 'en', translate: bool = False, n_threads: int = -1, beam_size: int = 0, best_of: int = 5, temperature: float = 0.0, fallback: bool = True, prompt: str | None = None, no_timestamps: bool = False, token_timestamps: bool = False, max_len: int = 0, split_on_word: bool = False, offset: float = 0.0, duration: float | None = None, no_speech_threshold: float = 0.6000000238418579, suppress_nst: bool = False, on_segment: object | None = None) -> inferna.core.Transcription:
        """
        Transcribe 16 kHz mono float32 audio (any 1-D buffer). language 'auto' detects it. beam_size > 1 selects beam search. offset and duration are in seconds. on_segment(segment) receives each segment as it is decoded; an exception it raises stops the run and is re-raised. Runs without the GIL.
        """

    def cancel(self) -> None:
        """
        Stop a running transcribe() from any thread; it returns with cancelled=True.
        """

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> None: ...
