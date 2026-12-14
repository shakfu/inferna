"""nanobind native bindings for llama.cpp (inferna)."""

import array
from collections.abc import Buffer, Callable, Iterable, Sequence
import enum
from typing import Any, Self



class LlamaModelParams:
    """
    Parameters that control llama_model loading: GPU offloading, mmap/mlock, tensor splits across devices, optional progress callback.
    """

    def __init__(self) -> None: ...

    @property
    def n_gpu_layers(self) -> int: ...

    @n_gpu_layers.setter
    def n_gpu_layers(self, arg: int, /) -> None: ...

    @property
    def split_mode(self) -> int: ...

    @split_mode.setter
    def split_mode(self, arg: int, /) -> None: ...

    @property
    def main_gpu(self) -> int: ...

    @main_gpu.setter
    def main_gpu(self, arg: int, /) -> None: ...

    @property
    def vocab_only(self) -> bool: ...

    @vocab_only.setter
    def vocab_only(self, arg: bool, /) -> None: ...

    @property
    def load_mtp(self) -> bool: ...

    @load_mtp.setter
    def load_mtp(self, arg: bool, /) -> None: ...

    @property
    def load_mode(self) -> int: ...

    @load_mode.setter
    def load_mode(self, arg: int, /) -> None: ...

    @property
    def lazy_mode(self) -> int: ...

    @lazy_mode.setter
    def lazy_mode(self, arg: int, /) -> None: ...

    @property
    def use_mmap(self) -> bool: ...

    @use_mmap.setter
    def use_mmap(self, arg: bool, /) -> None: ...

    @property
    def use_mlock(self) -> bool: ...

    @use_mlock.setter
    def use_mlock(self, arg: bool, /) -> None: ...

    @property
    def use_direct_io(self) -> bool: ...

    @use_direct_io.setter
    def use_direct_io(self, arg: bool, /) -> None: ...

    @property
    def check_tensors(self) -> bool: ...

    @check_tensors.setter
    def check_tensors(self, arg: bool, /) -> None: ...

    @property
    def use_extra_bufts(self) -> bool: ...

    @use_extra_bufts.setter
    def use_extra_bufts(self, arg: bool, /) -> None: ...

    @property
    def no_host(self) -> bool: ...

    @no_host.setter
    def no_host(self, arg: bool, /) -> None: ...

    @property
    def no_alloc(self) -> bool: ...

    @no_alloc.setter
    def no_alloc(self, arg: bool, /) -> None: ...

    @property
    def tensor_split(self) -> list[float]: ...

    @tensor_split.setter
    def tensor_split(self, arg: Sequence[float] | None) -> None: ...

    @property
    def progress_callback(self) -> Callable | None: ...

    @progress_callback.setter
    def progress_callback(self, cb: object | None) -> None: ...

    @property
    def kv_overrides(self) -> object:
        """
        Model metadata overrides applied at load: dict of key to bool, int, float or str, or None. Keys and string values are limited to 127 bytes. A list of LlamaModelKvOverride is accepted but deprecated.
        """

    @kv_overrides.setter
    def kv_overrides(self, value: object | None) -> None: ...

    @property
    def tensor_buft_overrides(self) -> list: ...

    @tensor_buft_overrides.setter
    def tensor_buft_overrides(self, arg: Iterable, /) -> None: ...

class LlamaContextParams:
    """
    Parameters for creating a llama_context: context length, batch sizes, thread counts, RoPE/YARN scaling, attention/pooling/flash-attn modes, KV cache dtypes.
    """

    def __init__(self) -> None: ...

    @property
    def n_ctx(self) -> int: ...

    @n_ctx.setter
    def n_ctx(self, arg: int, /) -> None: ...

    @property
    def n_batch(self) -> int: ...

    @n_batch.setter
    def n_batch(self, arg: int, /) -> None: ...

    @property
    def n_ubatch(self) -> int: ...

    @n_ubatch.setter
    def n_ubatch(self, arg: int, /) -> None: ...

    @property
    def n_seq_max(self) -> int: ...

    @n_seq_max.setter
    def n_seq_max(self, arg: int, /) -> None: ...

    @property
    def n_rs_seq(self) -> int: ...

    @n_rs_seq.setter
    def n_rs_seq(self, arg: int, /) -> None: ...

    @property
    def n_outputs_max(self) -> int: ...

    @n_outputs_max.setter
    def n_outputs_max(self, arg: int, /) -> None: ...

    @property
    def n_outputs_max_per_seq(self) -> int: ...

    @n_outputs_max_per_seq.setter
    def n_outputs_max_per_seq(self, arg: int, /) -> None: ...

    @property
    def n_threads(self) -> int: ...

    @n_threads.setter
    def n_threads(self, arg: int, /) -> None: ...

    @property
    def n_threads_batch(self) -> int: ...

    @n_threads_batch.setter
    def n_threads_batch(self, arg: int, /) -> None: ...

    @property
    def ctx_type(self) -> int: ...

    @ctx_type.setter
    def ctx_type(self, arg: int, /) -> None: ...

    @property
    def rope_scaling_type(self) -> int: ...

    @rope_scaling_type.setter
    def rope_scaling_type(self, arg: int, /) -> None: ...

    @property
    def pooling_type(self) -> int: ...

    @pooling_type.setter
    def pooling_type(self, arg: int, /) -> None: ...

    @property
    def attention_type(self) -> int: ...

    @attention_type.setter
    def attention_type(self, arg: int, /) -> None: ...

    @property
    def flash_attn_type(self) -> int: ...

    @flash_attn_type.setter
    def flash_attn_type(self, arg: int, /) -> None: ...

    @property
    def rope_freq_base(self) -> float: ...

    @rope_freq_base.setter
    def rope_freq_base(self, arg: float, /) -> None: ...

    @property
    def rope_freq_scale(self) -> float: ...

    @rope_freq_scale.setter
    def rope_freq_scale(self, arg: float, /) -> None: ...

    @property
    def yarn_ext_factor(self) -> float: ...

    @yarn_ext_factor.setter
    def yarn_ext_factor(self, arg: float, /) -> None: ...

    @property
    def yarn_attn_factor(self) -> float: ...

    @yarn_attn_factor.setter
    def yarn_attn_factor(self, arg: float, /) -> None: ...

    @property
    def yarn_beta_fast(self) -> float: ...

    @yarn_beta_fast.setter
    def yarn_beta_fast(self, arg: float, /) -> None: ...

    @property
    def yarn_beta_slow(self) -> float: ...

    @yarn_beta_slow.setter
    def yarn_beta_slow(self, arg: float, /) -> None: ...

    @property
    def yarn_orig_ctx(self) -> int: ...

    @yarn_orig_ctx.setter
    def yarn_orig_ctx(self, arg: int, /) -> None: ...

    @property
    def type_k(self) -> int: ...

    @type_k.setter
    def type_k(self, arg: int, /) -> None: ...

    @property
    def type_v(self) -> int: ...

    @type_v.setter
    def type_v(self, arg: int, /) -> None: ...

    @property
    def moe_cache_size(self) -> int: ...

    @moe_cache_size.setter
    def moe_cache_size(self, arg: int, /) -> None: ...

    @property
    def moe_cache_cpu_share(self) -> float: ...

    @moe_cache_cpu_share.setter
    def moe_cache_cpu_share(self, arg: float, /) -> None: ...

    @property
    def embeddings(self) -> bool: ...

    @embeddings.setter
    def embeddings(self, arg: bool, /) -> None: ...

    @property
    def offload_kqv(self) -> bool: ...

    @offload_kqv.setter
    def offload_kqv(self, arg: bool, /) -> None: ...

    @property
    def no_perf(self) -> bool: ...

    @no_perf.setter
    def no_perf(self, arg: bool, /) -> None: ...

    @property
    def op_offload(self) -> bool: ...

    @op_offload.setter
    def op_offload(self, arg: bool, /) -> None: ...

    @property
    def swa_full(self) -> bool: ...

    @swa_full.setter
    def swa_full(self, arg: bool, /) -> None: ...

    @property
    def kv_unified(self) -> bool: ...

    @kv_unified.setter
    def kv_unified(self, arg: bool, /) -> None: ...

class LlamaModelQuantizeParams:
    """
    Parameters controlling model quantization (target ftype, output tensor type, requantize/copy/pure flags, dry-run).
    """

    def __init__(self) -> None: ...

    @property
    def nthread(self) -> int: ...

    @nthread.setter
    def nthread(self, arg: int, /) -> None: ...

    @property
    def ftype(self) -> int: ...

    @ftype.setter
    def ftype(self, arg: int, /) -> None: ...

    @property
    def output_tensor_type(self) -> int: ...

    @output_tensor_type.setter
    def output_tensor_type(self, arg: int, /) -> None: ...

    @property
    def token_embedding_type(self) -> int: ...

    @token_embedding_type.setter
    def token_embedding_type(self, arg: int, /) -> None: ...

    @property
    def allow_requantize(self) -> bool: ...

    @allow_requantize.setter
    def allow_requantize(self, arg: bool, /) -> None: ...

    @property
    def quantize_output_tensor(self) -> bool: ...

    @quantize_output_tensor.setter
    def quantize_output_tensor(self, arg: bool, /) -> None: ...

    @property
    def only_copy(self) -> bool: ...

    @only_copy.setter
    def only_copy(self, arg: bool, /) -> None: ...

    @property
    def pure(self) -> bool: ...

    @pure.setter
    def pure(self, arg: bool, /) -> None: ...

    @property
    def keep_split(self) -> bool: ...

    @keep_split.setter
    def keep_split(self, arg: bool, /) -> None: ...

    @property
    def dry_run(self) -> bool: ...

    @dry_run.setter
    def dry_run(self, arg: bool, /) -> None: ...

    @property
    def max_buf_size(self) -> int: ...

    @max_buf_size.setter
    def max_buf_size(self, arg: int, /) -> None: ...

    @property
    def target_bpw(self) -> float: ...

    @target_bpw.setter
    def target_bpw(self, arg: float, /) -> None: ...

    @property
    def target_size(self) -> int: ...

    @target_size.setter
    def target_size(self, arg: int, /) -> None: ...

    @property
    def imatrix(self) -> object:
        """
        Importance matrix: dict of tensor name to its per-column values, or None. Required by target_bpw and target_size. The values are copied; upstream rejects non-finite ones. load_imatrix() fills it from llama-imatrix output.
        """

    @imatrix.setter
    def imatrix(self, value: object | None) -> None: ...

    @property
    def activations(self) -> object:
        """
        Mean activations per tensor (dict of name to floats), or None; used by the target-bpw search.
        """

    @activations.setter
    def activations(self, value: object | None) -> None: ...

    @property
    def statistics(self) -> object:
        """
        Per-tensor statistics (dict of name to floats, laid out by stats_schema), or None.
        """

    @statistics.setter
    def statistics(self, value: object | None) -> None: ...

    @property
    def stats_schema(self) -> object:
        """Names of the columns of each statistics entry, or None."""

    @stats_schema.setter
    def stats_schema(self, value: object | None) -> None: ...

    @property
    def kv_overrides(self) -> object:
        """
        Metadata written to the output: dict of key to bool, int, float or str, or None. Keys and string values are limited to 127 bytes. Upstream writes ints as uint32.
        """

    @kv_overrides.setter
    def kv_overrides(self, value: object | None) -> None: ...

    @property
    def abort_callback(self) -> object:
        """
        Callable polled before each tensor; returning True stops llama_model_quantize, which then raises InterruptedError. None disables it.
        """

    @abort_callback.setter
    def abort_callback(self, value: object | None) -> None: ...

    def load_imatrix(self, path: object) -> object:
        """
        Load llama-imatrix output (GGUF or legacy) into imatrix, activations, statistics and stats_schema, and record the file's quantize.imatrix.* keys in kv_overrides, as llama-quantize does. Returns the inferna.llama.imatrix.Imatrix.
        """

class LlamaSamplerChainParams:
    """Parameters for a LlamaSampler chain (currently: no_perf timing flag)."""

    def __init__(self) -> None: ...

    @property
    def no_perf(self) -> bool: ...

    @no_perf.setter
    def no_perf(self, arg: bool, /) -> None: ...

class LlamaChatMessage:
    """
    A single chat message: a (role, content) string pair fed to chat templates.
    """

    def __init__(self, role: str, content: str) -> None: ...

    @property
    def role(self) -> str: ...

    @property
    def content(self) -> str: ...

class LlamaTokenData:
    """
    Per-token data used by samplers: token id, raw logit, post-softmax probability.
    """

    def __init__(self) -> None: ...

    @property
    def id(self) -> int: ...

    @id.setter
    def id(self, arg: int, /) -> None: ...

    @property
    def logit(self) -> float: ...

    @logit.setter
    def logit(self, arg: float, /) -> None: ...

    @property
    def p(self) -> float: ...

    @p.setter
    def p(self, arg: float, /) -> None: ...

class LlamaLogitBias:
    """A (token, bias) pair added to a token's logit before sampling."""

    def __init__(self) -> None: ...

    @property
    def token(self) -> int: ...

    @token.setter
    def token(self, arg: int, /) -> None: ...

    @property
    def bias(self) -> float: ...

    @bias.setter
    def bias(self, arg: float, /) -> None: ...

class LlamaModelKvOverride:
    """
    Override for a single model metadata key/value pair, applied at load time. Use the val_* field that matches the tag (int/float/bool/str).
    """

    def __init__(self) -> None: ...

    @property
    def tag(self) -> int: ...

    @tag.setter
    def tag(self, arg: int, /) -> None: ...

    @property
    def val_i64(self) -> int: ...

    @val_i64.setter
    def val_i64(self, arg: int, /) -> None: ...

    @property
    def val_f64(self) -> float: ...

    @val_f64.setter
    def val_f64(self, arg: float, /) -> None: ...

    @property
    def val_bool(self) -> bool: ...

    @val_bool.setter
    def val_bool(self, arg: bool, /) -> None: ...

    @property
    def key(self) -> str: ...

    @key.setter
    def key(self, arg: str, /) -> None: ...

    @property
    def val_str(self) -> str: ...

    @val_str.setter
    def val_str(self, arg: str, /) -> None: ...

class LlamaModelTensorBuftOverride:
    """
    Override that pins tensors matching a regex pattern to a specific buffer type. Set buft to a buffer-type name (e.g. "CPU"); it is resolved against the registered ggml backends at assignment time.
    """

    def __init__(self) -> None: ...

    @property
    def pattern(self) -> str | None: ...

    @pattern.setter
    def pattern(self, arg: str | None) -> None: ...

    @property
    def buft(self) -> str | None: ...

    @buft.setter
    def buft(self, arg: str | None) -> None: ...

class LlamaVocab:
    """
    Read-only view of the model's vocabulary: tokenization, detokenization, special-token ids (BOS/EOS/PAD/SEP/EOT, FIM markers), token attributes. Obtain via LlamaModel.get_vocab().
    """

    @property
    def vocab_type(self) -> int: ...

    @property
    def n_vocab(self) -> int: ...

    def get_text(self, arg: int, /) -> str: ...

    def get_score(self, arg: int, /) -> float: ...

    def get_attr(self, arg: int, /) -> int: ...

    def is_eog(self, arg: int, /) -> bool: ...

    def is_control(self, arg: int, /) -> bool: ...

    def token_bos(self) -> int: ...

    def token_eos(self) -> int: ...

    def token_eot(self) -> int: ...

    def token_sep(self) -> int: ...

    def token_nl(self) -> int: ...

    def token_pad(self) -> int: ...

    def token_mask(self) -> int: ...

    def get_suppress_tokens(self) -> list[int]:
        """
        Model-specific suppress tokens (gguf key tokenizer.ggml.suppress_tokens).
        """

    def get_add_bos(self) -> bool: ...

    def get_add_eos(self) -> bool: ...

    def get_add_sep(self) -> bool: ...

    def fim_prefix(self) -> int: ...

    def fim_middle(self) -> int: ...

    def fim_suffix(self) -> int: ...

    def fim_pad(self) -> int: ...

    def fim_rep(self) -> int: ...

    def fim_sep(self) -> int: ...

    def tokenize(self, text: str, add_special: bool, parse_special: bool) -> list[int]: ...

    def token_to_piece(self, token: int, lstrip: int = 0, special: bool = False) -> str: ...

    def token_to_piece_bytes(self, token: int, lstrip: int = 0, special: bool = False) -> bytes: ...

    def detokenize(self, tokens: Sequence[int], text_len_max: int = 1024, remove_special: bool = False, unparse_special: bool = False) -> str: ...

class LlamaAdapterLora:
    """
    A loaded LoRA adapter handle. Construct via LlamaModel.lora_adapter_init.
    """

    @property
    def model(self) -> LlamaModel: ...

    @property
    def n_alora_invocation_tokens(self) -> int: ...

    @property
    def alora_invocation_tokens(self) -> list[int]:
        """
        Token sequence that activates an activated LoRA (aLoRA); empty for a plain LoRA.
        """

    def meta_val_str(self, arg: str, /) -> str: ...

    def meta_count(self) -> int: ...

    def meta_key_by_index(self, idx: int = 0) -> str: ...

    def meta_val_str_by_index(self, idx: int = 0) -> str: ...

class LlamaModel:
    """
    A loaded llama.cpp model. Owns the underlying llama_model* and exposes architecture metadata (n_embd, n_layer, n_head, n_ctx_train, ...), the vocabulary, chat-template helpers, and LoRA adapter loading.
    """

    def __init__(self, path_model: str, params: LlamaModelParams | None = None, verbose: bool = True) -> None: ...

    @staticmethod
    def from_fileobj(fileobj: object, offset: object | None = None, params: LlamaModelParams | None = None, verbose: bool = True) -> LlamaModel:
        """
        Load a model from an open binary file or int fd, optionally at a byte offset (default: current position). The caller's file position is unchanged on return. With mmap, the GGUF data section must be 32-byte aligned in the file.
        """

    @staticmethod
    def from_splits(paths: Sequence[str], params: LlamaModelParams | None = None, verbose: bool = True) -> LlamaModel:
        """
        Load a model split across files, given in order. For names that follow the -00001-of-0000N.gguf pattern, the constructor finds the rest itself.
        """

    @staticmethod
    def from_metadata(metadata: GGUFContext, init_tensor: object, params: LlamaModelParams | None = None, verbose: bool = True) -> LlamaModel:
        """
        Create a model from GGUF metadata (architecture hyperparameters and tokenizer), without a weights file. init_tensor(name, shape) is called for each tensor and returns its values as float32 in any buffer (array('f'), numpy). shape is in ggml order: ne0 first. Tensors are F32 unless the metadata declares a tensor of the same name with another type.
        """

    def save_to_file(self, path: str) -> None:
        """Write the model, including any trained weights, as GGUF."""

    @property
    def ftype(self) -> int:
        """LLAMA_FTYPE_* value; see llama_ftype_name()."""

    @property
    def n_swa(self) -> int:
        """Sliding-window attention size; 0 without SWA."""

    @property
    def is_diffusion(self) -> bool: ...

    def cls_label(self, i: int) -> str | None:
        """Label of classifier output i, or None if the model has no labels."""

    @property
    def path_model(self) -> str | None: ...

    @property
    def verbose(self) -> bool: ...

    @property
    def rope_type(self) -> int: ...

    @property
    def n_ctx_train(self) -> int: ...

    @property
    def n_embd(self) -> int: ...

    @property
    def n_embd_inp(self) -> int: ...

    @property
    def n_embd_out(self) -> int: ...

    @property
    def n_cls_out(self) -> int: ...

    @property
    def n_layer(self) -> int: ...

    @property
    def n_layer_nextn(self) -> int: ...

    @property
    def dflash_variant(self) -> int:
        """
        DFlash head of a draft model (LLAMA_DFLASH_VARIANT_*); LLAMA_DFLASH_VARIANT_NONE otherwise.
        """

    @property
    def n_head(self) -> int: ...

    @property
    def n_head_kv(self) -> int: ...

    @property
    def n_params(self) -> int: ...

    @property
    def size(self) -> int: ...

    @property
    def rope_freq_scale_train(self) -> float: ...

    @property
    def desc(self) -> str: ...

    @property
    def n_vocab(self) -> int: ...

    def get_vocab(self) -> LlamaVocab: ...

    def lora_adapter_init(self, arg: str, /) -> LlamaAdapterLora: ...

    def lora_adapter_init_from_fileobj(self, fileobj: object, offset: object | None = None) -> LlamaAdapterLora:
        """
        Load a LoRA adapter from an open binary file or int fd, optionally at a byte offset. Ownership is as for lora_adapter_init.
        """

    def meta_val_str(self, arg: str, /) -> str: ...

    def meta_count(self) -> int: ...

    def meta_arr_str(self, key: str) -> list[str] | None:
        """
        String-array metadata ``key`` as a list, or None if the model has no such array. Upstream supports only ``tokenizer.tts_dicts`` and ``tokenizer.tts_dict.*``.
        """

    def meta_key_by_index(self, arg: int, /) -> str: ...

    def meta_val_str_by_index(self, arg: int, /) -> str: ...

    def has_encoder(self) -> bool: ...

    def has_decoder(self) -> bool: ...

    def decoder_start_token(self) -> int: ...

    def is_recurrent(self) -> bool: ...

    def is_hybrid(self) -> bool: ...

    def get_default_chat_template(self) -> str: ...

    def get_default_chat_template_by_name(self, arg: str, /) -> str: ...

    def chat_apply_template(self, tmpl: str | None, msgs: list, add_assistant_msg: bool) -> str: ...

    def metadata(self) -> dict: ...

    @staticmethod
    def default_params() -> LlamaModelParams: ...

    def apply_chat_template(self, messages: object, *, add_generation_prompt: bool = True, template: str | None = None, use_jinja: bool = True, enable_thinking: bool = True, chat_template_kwargs: dict | None = None) -> str:
        """
        Render OpenAI-style messages with the model's chat template, or template (Jinja source or a built-in name such as 'chatml'), through llama.cpp's common library. use_jinja=False selects llama_chat_apply_template's built-in formats. chat_template_kwargs adds template variables. Raises ValueError for malformed messages and TemplateError when the template fails.
        """

    def tts_prompt(self, text: str, language: str = '', voice: str = '') -> str | None:
        """The model's 'tts' template rendered for text, or None if it has none."""

class LlamaBatch:
    """
    A pre-allocated batch of tokens staged for encode/decode. Each entry has a token id, a position, up to n_seq_max sequence ids and an output flag. Capacity is fixed at construction; use add() / set_batch() / add_sequence() to fill, then pass to LlamaContext.decode(), which copies it into a llama_batch_ext.
    """

    def __init__(self, *, n_tokens: int, embd: int = 0, n_seq_max: int, verbose: bool = True) -> None: ...

    @property
    def n_tokens(self) -> int: ...

    @property
    def _n_tokens(self) -> int: ...

    @property
    def n_tokens_capacity(self) -> int: ...

    @property
    def embd(self) -> int: ...

    @property
    def n_seq_max(self) -> int: ...

    @property
    def _closed(self) -> bool: ...

    def close(self) -> None:
        """Release the arrays now. Idempotent."""

    def reset(self) -> None: ...

    def clear(self) -> None: ...

    def add(self, id: int, pos: int, seq_ids: Sequence[int], logits: bool) -> None: ...

    def set_batch(self, arg0: Sequence[int], arg1: int, arg2: bool, /) -> None: ...

    def add_sequence(self, arg0: Sequence[int], arg1: int, arg2: bool, /) -> None: ...

    def set_last_logits_to_true(self) -> None: ...

class LlamaBatchExt:
    """
    Extended batch for LlamaContext.process(). Capacity, n_seq_max and embedding width come from the context. add_* return the entry index and raise on error; set_* return False on a bad index or value, as in llama.h.
    """

    def __init__(self, ctx: object) -> None: ...

    def close(self) -> None: ...

    def clear(self) -> None: ...

    @property
    def n_pos_per_embd(self) -> int:
        """
        Positions an embedding entry takes in set_pos(): 4 for M-RoPE models, else 1.
        """

    def add(self, seq_id: int) -> int:
        """
        Add an entry with no token or embedding; set its position with set_pos().
        """

    def add_token(self, seq_id: int, token: int) -> int: ...

    def add_embd(self, seq_id: int, embd: Buffer) -> int:
        """Add an embedding entry; embd is float32 (n_embd,) or (n_rows, n_embd)."""

    def add_seq(self, idx: int, seq_id: int) -> bool:
        """Add entry idx to another sequence. Call before the set_* methods."""

    def set_pos(self, idx: int, pos: Sequence[int]) -> bool:
        """
        Set the position(s) of entry idx: 1 for a token, n_pos_per_embd for M-RoPE embeddings.
        """

    def set_embd_token(self, idx: int, embd: Buffer) -> bool: ...

    def set_embd_state(self, idx: int, embd: Buffer) -> bool:
        """
        Attach extra hidden state (MTP, deepstack) to entry idx. False for a bad index, a size mismatch, state already set, or a context that takes no state embeddings.
        """

    def set_output_embd(self, idx: int, value: bool = True) -> bool: ...

    def set_output_logits(self, idx: int, value: bool = True) -> bool: ...

class LlamaContext:
    """
    Inference context bound to a LlamaModel. Holds the KV cache and runs encode/decode; exposes logits, embeddings, KV-cache memory operations, and per-context perf counters. Single-threaded per instance.
    """

    def __init__(self, model: object, params: LlamaContextParams | None = None, verbose: bool = True, samplers: object | None = None) -> None:
        """
        Create a context. samplers: optional {seq_id: LlamaSampler} chains for backend sampling [EXPERIMENTAL]; see set_sampler().
        """

    @property
    def verbose(self) -> bool: ...

    @property
    def n_tokens(self) -> int: ...

    @n_tokens.setter
    def n_tokens(self, arg: int, /) -> None: ...

    @property
    def model(self) -> LlamaModel: ...

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

    @property
    def n_ctx(self) -> int: ...

    @property
    def n_ctx_seq(self) -> int: ...

    @property
    def n_batch(self) -> int: ...

    @property
    def n_ubatch(self) -> int: ...

    @property
    def n_seq_max(self) -> int: ...

    @property
    def n_rs_seq(self) -> int: ...

    @property
    def pooling_type(self) -> int: ...

    def encode(self, batch: LlamaBatch) -> None:
        """
        Run the encoder on a LlamaBatch. Raises ValueError for a batch larger than n_ubatch, or one with an invalid token id or seq_id.
        """

    def decode(self, batch: LlamaBatch) -> int:
        """
        Decode a LlamaBatch through llama_process. Raises ValueError, before decoding, for a batch larger than n_batch, an invalid token id, or a seq_id outside [0, n_seq_max).
        """

    def set_n_threads(self, arg0: int, arg1: int, /) -> None: ...

    def n_threads(self) -> int: ...

    def n_threads_batch(self) -> int: ...

    def set_embeddings_mode(self, arg: bool, /) -> None: ...

    def process(self, type: int, batch: LlamaBatchExt) -> None:
        """Encode or decode a LlamaBatchExt (LLAMA_PROCESS_TYPE_*)."""

    def set_causal_attn(self, arg: bool, /) -> None: ...

    def get_causal_attn(self) -> bool: ...

    def set_adapters_lora(self, adapters: Sequence[LlamaAdapterLora], scales: Sequence[float]) -> None:
        """
        Apply LoRA adapters to this context. Pass parallel lists of adapter handles and scales (typically 1.0). Replaces any previously applied set; pass empty lists to clear. Adapters must be constructed via LlamaModel.lora_adapter_init on the same model.
        """

    def install_cancel_callback(self) -> None: ...

    @property
    def cancel(self) -> bool: ...

    @cancel.setter
    def cancel(self, arg: bool, /) -> None: ...

    def synchronize(self) -> None: ...

    def get_state_size(self) -> int: ...

    def get_state_data(self) -> bytes:
        """Serialize the full context state (logits, embeddings, KV cache)."""

    def set_state_data(self, data: bytes) -> int:
        """Restore state from get_state_data(). Returns the bytes read."""

    def save_state_file(self, path: str, tokens: Sequence[int]) -> None:
        """Save the full state and the tokens that produced it to a session file."""

    def load_state_file(self, path: str, max_n_tokens: int | None = None) -> list[int]:
        """
        Load a session file; returns its tokens. max_n_tokens defaults to n_ctx.
        """

    def get_state_seq_size(self, seq_id: int, flags: int = 0) -> int: ...

    def get_state_seq_data(self, seq_id: int, flags: int = 0) -> bytes:
        """Serialize one sequence's KV cache. flags: LLAMA_STATE_SEQ_FLAGS_*."""

    def set_state_seq_data(self, data: bytes, dest_seq_id: int, flags: int = 0) -> int:
        """Restore get_state_seq_data() into dest_seq_id. Returns the bytes read."""

    def save_state_seq_file(self, path: str, seq_id: int, tokens: Sequence[int]) -> int:
        """
        Save one sequence's state and tokens to a file. Returns the bytes written.
        """

    def load_state_seq_file(self, path: str, dest_seq_id: int, max_n_tokens: int | None = None) -> list[int]:
        """Load a sequence file into dest_seq_id; returns its tokens."""

    def kv_cache_clear(self, clear_data: bool = True) -> None: ...

    def memory_seq_rm(self, arg0: int, arg1: int, arg2: int, /) -> bool: ...

    def memory_seq_cp(self, arg0: int, arg1: int, arg2: int, arg3: int, /) -> None: ...

    def memory_seq_keep(self, arg: int, /) -> None: ...

    def memory_seq_add(self, arg0: int, arg1: int, arg2: int, arg3: int, /) -> None: ...

    def memory_seq_pos_min(self, arg: int, /) -> int: ...

    def memory_seq_pos_max(self, arg: int, /) -> int: ...

    def memory_seq_div(self, seq_id: int, p0: int, p1: int, d: int) -> None:
        """Integer-divide the positions of seq_id in [p0, p1) by d (self-extend)."""

    def memory_can_shift(self) -> bool:
        """Whether the memory supports position shifting (memory_seq_add / _div)."""

    def set_adapter_cvec(self, data: Sequence[float] | None, n_embd: int, il_start: int, il_end: int) -> None:
        """
        Apply a control vector to layers [il_start, il_end], or clear it with data=None. data is n_embd x n_layer floats starting at layer 1.
        """

    def set_sampler(self, seq_id: int, sampler: object | None) -> bool:
        """
        Attach a sampler chain to seq_id for backend sampling [EXPERIMENTAL], or detach with None. Attaching binds the chain to this context for life: it cannot be attached again, used with another context, or modified. Use sampler.clone() for a fresh chain. Returns False if llama.cpp could not offload the chain.
        """

    @property
    def backend_samplers(self) -> dict:
        """Chains attached for backend sampling, keyed by seq_id."""

    def sampled_token_ith(self, arg: int, /) -> int | None:
        """Backend-sampled token for output i, or None."""

    def sampled_probs_ith(self, arg: int, /) -> list[float] | None:
        """
        Backend probabilities for output i, aligned with sampled_candidates_ith().
        """

    def sampled_logits_ith(self, arg: int, /) -> list[float] | None:
        """Backend logits for output i, aligned with sampled_candidates_ith()."""

    def sampled_candidates_ith(self, arg: int, /) -> list[int] | None:
        """Vocab token ids indexing sampled_probs_ith() / sampled_logits_ith()."""

    def opt_init(self, learning_rate: float = 9.999999747378752e-06, weight_decay: float = 0.0, optimizer: str = 'adamw', n_ctx_train: int = 0, param_filter: object | None = None) -> None:
        """
        Prepare this context for training. param_filter(name) -> bool selects trainable tensors among the F32 ones (default: all). Needs an F32 model and an F32 KV cache, and a device that can run the optimizer step on the weights; AdamW also needs every trained weight on the model's first device. Sets the model's n_ctx_train to n_ctx_train, or to n_ctx when 0.
        """

    def opt_epoch(self, tokens: Sequence[int], val_split: float = 0.05000000074505806, stride: int | None = None, learning_rate: float | None = None) -> dict:
        """
        Run one training epoch over windows of n_ctx tokens taken every stride tokens (default n_ctx / 2); the last val_split of windows are evaluated only. Returns {'train': {...}, 'eval': {...}}, each with n_tokens (predictions scored), loss and accuracy.
        """

    def get_logits(self) -> memoryview: ...

    def get_logits_ith(self, arg: int, /) -> memoryview: ...

    def get_embeddings(self) -> memoryview: ...

    def get_embeddings_ith(self, arg: int, /) -> memoryview: ...

    def get_embeddings_seq(self, seq_id: int) -> memoryview | None:
        """
        Pooled embedding for seq_id, or None when pooling_type is NONE. With RANK pooling, returns the n_cls_out classifier scores.
        """

    def get_perf_data(self) -> dict: ...

    def print_perf_data(self) -> None: ...

    def reset_perf_data(self) -> None: ...

class LlamaSampler:
    """
    A chained sampler: build with add_top_k / add_top_p / add_temp / add_dist / etc., then sample(ctx, idx) to draw a token from a context's logits.
    """

    def __init__(self, params: LlamaSamplerChainParams | None = None) -> None: ...

    def name(self) -> str: ...

    def accept(self, arg: int, /) -> None: ...

    def reset(self) -> None: ...

    def __len__(self) -> int:
        """Number of chain links."""

    def chain_get(self, i: int) -> LlamaSampler:
        """Link i as a view owned by this chain."""

    def chain_remove(self, i: int) -> LlamaSampler:
        """Detach link i and return it; the caller now owns it."""

    def copy_state_from(self, src: LlamaSampler) -> None:
        """Copy src's state (RNG, penalty history, ...) into this sampler."""

    def add_custom(self, sampler: object) -> None:
        """
        Add a Python sampler: an object with apply(ids, logits, probs) -> index | None and optional name, accept(token), reset(), clone(). The three arguments are stdlib arrays ('i', 'f', 'f') copied from the candidates; changes to logits and probs are copied back. Returning an index selects that candidate.
        """

    def add_grammar_lazy_patterns(self, vocab: object, grammar_str: str, grammar_root: str, trigger_patterns: Sequence[str] = [], trigger_tokens: Sequence[int] = []) -> None:
        """
        Grammar that activates on the first match of a trigger pattern or token.
        """

    def clone(self) -> LlamaSampler:
        """
        Copy of this sampler with its state. A clone is never bound to a context.
        """

    def get_seed(self) -> int: ...

    def add_greedy(self) -> None: ...

    def add_dist(self, arg: int, /) -> None: ...

    def add_top_k(self, arg: int, /) -> None: ...

    def add_top_p(self, arg0: float, arg1: int, /) -> None: ...

    def add_min_p(self, arg0: float, arg1: int, /) -> None: ...

    def add_typical(self, arg0: float, arg1: int, /) -> None: ...

    def add_temp(self, arg: float, /) -> None: ...

    def add_temp_ext(self, arg0: float, arg1: float, arg2: float, /) -> None: ...

    def add_xtc(self, arg0: float, arg1: float, arg2: int, arg3: int, /) -> None: ...

    def add_mirostat(self, arg0: int, arg1: int, arg2: float, arg3: float, arg4: int, /) -> None: ...

    def add_mirostat_v2(self, arg0: int, arg1: float, arg2: float, /) -> None: ...

    def add_grammar(self, arg0: object, arg1: str, arg2: str, /) -> None: ...

    def add_penalties(self, n_vocab: int, penalty_last_n: int, penalty_repeat: float, penalty_freq: float, penalty_present: float) -> None: ...

    def add_logit_bias(self, arg0: int, arg1: list, /) -> None: ...

    def add_infill(self, arg: object, /) -> None: ...

    def add_suppress_tokens(self, vocab: LlamaVocab) -> None:
        """
        Bias the model's suppress tokens (tokenizer.ggml.suppress_tokens) to -inf, as upstream common_sampler does. Adds no link when the model declares none.
        """

    def add_top_n_sigma(self, n: float) -> None: ...

    def add_dry(self, vocab: object, dry_multiplier: float, dry_base: float, dry_allowed_length: int, dry_penalty_last_n: int, seq_breakers: list) -> None: ...

    def add_adaptive_p(self, target: float, decay: float, seed: int) -> None: ...

    def sample(self, ctx: LlamaContext, idx: int) -> int:
        """
        Sample and accept a token from the idx-th output of the last decode. Equivalent to llama_sampler_sample, which aborts the process where this raises ValueError.
        """

    def _sample_upstream(self, arg0: LlamaContext, arg1: int, /) -> int: ...

    def get_perf_data(self) -> dict: ...

    def print_perf_data(self) -> None: ...

    def reset_perf_data(self) -> None: ...

def disable_logging() -> None:
    """
    Silence all llama.cpp / ggml log output by installing a no-op callback.
    """

def get_log_callback() -> Callable | None:
    """
    The callable installed by set_log_callback, or None when llama.cpp logs to stderr or logging is disabled.
    """

def set_log_callback(cb: object | None) -> None:
    """
    Install a Python log callback (level: int, text: str) -> None. Pass None to restore the default stderr logger.
    """

def chat_builtin_templates() -> list[str]:
    """
    Return the list of built-in chat-template names recognized by llama.cpp.
    """

def ggml_version() -> str:
    """ggml version string of the linked library."""

def ggml_commit() -> str:
    """ggml git commit hash of the linked library."""

def ggml_time_us() -> int:
    """Monotonic time in microseconds (ggml's clock)."""

def ggml_backend_load_all() -> None:
    """
    Load all available ggml backends (Metal, CUDA, Vulkan, BLAS, ...) into the registry.
    """

def ggml_backend_unload(arg: str, /) -> None:
    """
    Unload a registered ggml backend by name. Raises if the name is unknown.
    """

def ggml_backend_reg_count() -> int:
    """Number of ggml backends currently registered."""

def ggml_backend_reg_names() -> list[str]:
    """List the names of all registered ggml backends."""

def ggml_backend_dev_count() -> int:
    """Number of ggml compute devices (across all loaded backends)."""

def ggml_backend_dev_info() -> list:
    """
    List per-device dicts {name, description, type, memory_free, memory_total} for every registered ggml device; memory is in bytes, as the backend reports it.
    """

def llama_backend_init() -> None:
    """Initialize the llama.cpp global backend state. Idempotent."""

def llama_backend_free() -> None:
    """Release llama.cpp global backend state. Call at process shutdown."""

def llama_numa_init(arg: int, /) -> None:
    """Initialize NUMA support with the given GGML_NUMA_STRATEGY_* value."""

def llama_time_us() -> int:
    """Monotonic time in microseconds (llama.cpp's clock)."""

def llama_max_devices() -> int:
    """Maximum number of compute devices supported by this build."""

def llama_supports_mmap() -> bool:
    """True if model files can be loaded via mmap on this build/platform."""

def llama_supports_mlock() -> bool:
    """True if mlock-pinning model memory is supported."""

def llama_supports_gpu_offload() -> bool:
    """True if any GPU backend is available for layer offloading."""

def _draft_top_p(ctx: LlamaContext, idx: int, k: int = 10) -> float: ...

def llama_print_system_info() -> str:
    """Backend and CPU feature summary."""

def llama_max_parallel_sequences() -> int: ...

def llama_max_tensor_buft_overrides() -> int: ...

def llama_ftype_name(ftype: int) -> str:
    """Name of a LLAMA_FTYPE_* value, e.g. 'Q8_0'."""

def llama_load_mode_name(mode: int) -> str:
    """Name of a LLAMA_LOAD_MODE_* value."""

def llama_load_mode_from_str(name: str) -> int:
    """LLAMA_LOAD_MODE_* value for a name from llama_load_mode_name()."""

def gguf_type_name(type: int) -> str | None:
    """Name of a GGUF_TYPE_* value, e.g. 'u32', or None."""

def llama_model_meta_key_str(key: int) -> str | None:
    """GGUF key name for a LLAMA_MODEL_META_KEY_* value, or None."""

def llama_split_path(path_prefix: str, split_no: int, split_count: int) -> str:
    """
    Split file name for 0-based split_no: ('/m/model', 1, 4) -> '/m/model-00002-of-00004.gguf'.
    """

def llama_split_prefix(split_path: str, split_no: int, split_count: int) -> str | None:
    """
    Path prefix of a split file name, or None if the 0-based split_no or split_count do not match.
    """

def llama_version() -> str:
    """llama.cpp version compiled into the loaded library."""

def llama_supports_rpc() -> bool:
    """True if the RPC backend is compiled in."""

def llama_model_quantize(fname_inp: str, fname_out: str, params: LlamaModelQuantizeParams) -> None:
    """
    Quantize a GGUF model from fname_inp to fname_out using the given LlamaModelQuantizeParams. Raises RuntimeError on failure.
    """

def llama_batch_get_one(tokens: Sequence[int], n_past: int = 0) -> LlamaBatch:
    """
    Build a single-sequence LlamaBatch from a token list, with positions starting at n_past and only the last token's logits enabled.
    """

def llama_attach_threadpool(arg0: LlamaContext, arg1: GgmlThreadPool, arg2: GgmlThreadPool, /) -> None:
    """Attach two threadpools (single-token and batched) to a LlamaContext."""

def llama_detach_threadpool(arg: LlamaContext, /) -> None:
    """Detach any attached threadpools from a LlamaContext."""

def llama_flash_attn_type_name(arg: int, /) -> str:
    """Human-readable name for a LLAMA_FLASH_ATTN_TYPE_* integer."""

class GgmlBackendDevice:
    """
    Non-owning view of a ggml backend device (CPU/GPU/iGPU/accelerator) from the global registry.
    """

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def type(self) -> int: ...

class GgmlBackend:
    """
    An initialized ggml backend instance constructed from a GgmlBackendDevice and a backend-specific params string.
    """

    def __init__(self, dev: GgmlBackendDevice, params: str) -> None: ...

    @property
    def name(self) -> str: ...

class GgmlTensor:
    """Opaque non-owning handle to a ggml_tensor. Constructor not exposed."""

class GgmlThreadPoolParams:
    """
    Parameters for a GgmlThreadPool: thread count, scheduling priority, polling interval, CPU affinity mask, paused flag.
    """

    def __init__(self, n_threads: int) -> None: ...

    def match(self, arg: GgmlThreadPoolParams, /) -> bool: ...

    @property
    def n_threads(self) -> int: ...

    @n_threads.setter
    def n_threads(self, arg: int, /) -> None: ...

    @property
    def prio(self) -> int: ...

    @prio.setter
    def prio(self, arg: int, /) -> None: ...

    @property
    def poll(self) -> int: ...

    @poll.setter
    def poll(self, arg: int, /) -> None: ...

    @property
    def strict_cpu(self) -> bool: ...

    @strict_cpu.setter
    def strict_cpu(self, arg: bool, /) -> None: ...

    @property
    def paused(self) -> bool: ...

    @paused.setter
    def paused(self, arg: bool, /) -> None: ...

    @property
    def cpumask(self) -> list[bool]: ...

    @cpumask.setter
    def cpumask(self, arg: Sequence[bool], /) -> None: ...

class GgmlThreadPool:
    """
    An owned ggml threadpool. Attach to a LlamaContext via llama_attach_threadpool to drive its CPU compute.
    """

    def __init__(self, params: GgmlThreadPoolParams) -> None: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...

class GGUFContext:
    """
    Read/write access to a GGUF file's metadata KV pairs and tensor table. Construct via GGUFContext.empty() or GGUFContext.from_file(path).
    """

    @staticmethod
    def empty() -> GGUFContext: ...

    @staticmethod
    def from_file(filename: str, no_alloc: bool = True) -> GGUFContext: ...

    @staticmethod
    def from_fileobj(fileobj: object, offset: object | None = None, no_alloc: bool = True) -> GGUFContext:
        """
        Load GGUF metadata from an open binary file or int fd, optionally at a byte offset. data_offset is relative to the start of that file. The caller's file position is unchanged on return.
        """

    @property
    def version(self) -> int: ...

    @property
    def alignment(self) -> int: ...

    @property
    def data_offset(self) -> int: ...

    @property
    def n_kv(self) -> int: ...

    @property
    def n_tensors(self) -> int: ...

    def find_key(self, arg: str, /) -> int: ...

    def close(self) -> None:
        """Free the native context. Idempotent."""

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> bool: ...

    def get_key(self, arg: int, /) -> str: ...

    def get_kv_type(self, arg: int, /) -> int: ...

    def get_value(self, arg: str, /) -> Any: ...

    def get_all_metadata(self) -> dict: ...

    def set_val_str(self, arg0: str, arg1: str, /) -> None: ...

    def set_arr_str(self, key: str, values: Sequence[str]) -> None: ...

    def set_val_bool(self, arg0: str, arg1: bool, /) -> None: ...

    def set_val_u8(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_i8(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_u16(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_i16(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_u32(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_i32(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_f32(self, arg0: str, arg1: float, /) -> None: ...

    def set_val_u64(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_i64(self, arg0: str, arg1: int, /) -> None: ...

    def set_val_f64(self, arg0: str, arg1: float, /) -> None: ...

    def remove_key(self, arg: str, /) -> int: ...

    def find_tensor(self, arg: str, /) -> int: ...

    def get_tensor_name(self, arg: int, /) -> str: ...

    def get_tensor_type(self, arg: int, /) -> int: ...

    def get_tensor_offset(self, arg: int, /) -> int: ...

    def get_tensor_size(self, arg: int, /) -> int: ...

    def get_all_tensor_info(self) -> list: ...

    def write_to_file(self, filename: str, only_meta: bool = False) -> bool: ...

    def get_meta_size(self) -> int: ...

    def __repr__(self) -> str: ...

def rgb2xterm256(r: int, g: int, b: int) -> int: ...

def set_xterm256_foreground(r: int, g: int, b: int) -> str: ...

def save_wav16(fname: str, data: Sequence[float], sample_rate: int) -> bool: ...

def save_wav16_from_list(fname: str, data: Sequence[float], sample_rate: int) -> bool: ...

def fill_hann_window(length: int, periodic: bool) -> list[float]: ...

def twiddle_factors(real: float, imag: float, k: int, N: int) -> tuple: ...

def irfft(inp_cplx: Sequence[float], n: int) -> list[float]: ...

def fold(data: Sequence[float], n_out: int, n_win: int, n_hop: int, n_pad: int) -> list[float]: ...

def convert_less_than_thousand(num: int) -> str: ...

def number_to_words(number_str: str) -> str: ...

def replace_numbers_with_words(input_text: str) -> str: ...

def process_text(text: str, tts_version: int) -> str: ...

class MtmdInputChunkType(enum.Enum):
    TEXT = 0

    IMAGE = 1

    AUDIO = 2

TEXT: MtmdInputChunkType = MtmdInputChunkType.TEXT

IMAGE: MtmdInputChunkType = MtmdInputChunkType.IMAGE

AUDIO: MtmdInputChunkType = MtmdInputChunkType.AUDIO

class MtmdGenAudioType(enum.Enum):
    """Audio generation pipeline exposed by an mmproj."""

    NONE = 0

    QWEN3TTS = 1

    POCKETTTS = 2

    SOPRANO = 3

    LFM3A = 4

    CHATTERBOX = 5

    DRAMA3 = 6

    ZONOS3 = 7

    YUE2 = 8

    MINIMAX_MUSIC3 = 9

    FISH_S2 = 10

    MOSHI = 11

    KOKORO = 12

    TINY_VOCA = 13

    VOXCPM2 = 14

class MtmdMediaType(enum.Enum):
    """Media kind reported by get_media_meta()."""

    UNKNOWN = 0

    IMAGE = 1

    AUDIO = 2

    VIDEO = 3

class MtmdGenAudioOutMode(enum.Enum):
    """
    What a response that continues a sequence (set_input n_past > 0) outputs.
    """

    AUTO = 0

    TEXT = 1

    AUDIO = 2

    MIXED = 3

class MtmdContextParams:
    """
    Parameters for an MtmdContext: GPU use, thread count, media marker, flash-attn type, image token budgets, warmup.
    """

    def __init__(self, use_gpu: bool = True, print_timings: bool = False, n_threads: int = 1, media_marker: str | None = None, flash_attn_type: int = 0, image_min_tokens: int = -1, image_max_tokens: int = -1, warmup: bool = True, batch_max_tokens: int | None = None) -> None: ...

    @property
    def use_gpu(self) -> bool: ...

    @use_gpu.setter
    def use_gpu(self, arg: bool, /) -> None: ...

    @property
    def print_timings(self) -> bool: ...

    @print_timings.setter
    def print_timings(self, arg: bool, /) -> None: ...

    @property
    def n_threads(self) -> int: ...

    @n_threads.setter
    def n_threads(self, arg: int, /) -> None: ...

    @property
    def flash_attn_type(self) -> int: ...

    @flash_attn_type.setter
    def flash_attn_type(self, arg: int, /) -> None: ...

    @property
    def image_min_tokens(self) -> int: ...

    @image_min_tokens.setter
    def image_min_tokens(self, arg: int, /) -> None: ...

    @property
    def image_max_tokens(self) -> int: ...

    @image_max_tokens.setter
    def image_max_tokens(self, arg: int, /) -> None: ...

    @property
    def warmup(self) -> bool: ...

    @warmup.setter
    def warmup(self, arg: bool, /) -> None: ...

    @property
    def batch_max_tokens(self) -> int:
        """
        Soft cap on output tokens per MtmdBatch encode; the first chunk is always added.
        """

    @batch_max_tokens.setter
    def batch_max_tokens(self, arg: int, /) -> None: ...

class MtmdBitmap:
    """
    Decoded image (HxWxRGB) or audio (1D float samples) buffer fed to MtmdContext.tokenize. Construct via create_image / create_audio / from_file / from_buffer.
    """

    def __init__(self) -> None: ...

    @staticmethod
    def create_image(width: int, height: int, data: bytes) -> MtmdBitmap: ...

    @staticmethod
    def create_audio(samples: Sequence[float]) -> MtmdBitmap: ...

    @staticmethod
    def from_file(mtmd_ctx: object | None, file_path: str) -> MtmdBitmap: ...

    @staticmethod
    def from_buffer(mtmd_ctx: MtmdContext, data: bytes) -> MtmdBitmap: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def data(self) -> bytes: ...

    @property
    def is_audio(self) -> bool: ...

    @property
    def is_voice(self) -> bool:
        """True for a predefined-voice bitmap from MtmdContext.gen_audio_voice."""

    @property
    def id(self) -> str | None: ...

    @id.setter
    def id(self, arg: str, /) -> None: ...

    def set_transcript(self, text: str | None) -> None:
        """
        Set the transcript of an audio bitmap; None clears it. Some TTS models use it to clone a speaker reference more closely. Upstream has no getter.
        """

class MtmdInputChunk:
    """
    Single chunk produced by MtmdContext.tokenize: text, image, or audio segment with token/position counts. Non-owning view tied to its parent MtmdInputChunks.
    """

    def __init__(self) -> None: ...

    @property
    def type(self) -> MtmdInputChunkType: ...

    @property
    def n_tokens(self) -> int: ...

    @property
    def n_pos(self) -> int: ...

    @property
    def id(self) -> str | None: ...

    def get_text_tokens(self) -> list[int]: ...

class MtmdInputChunks:
    """
    Owning, indexable container of MtmdInputChunk produced by MtmdContext.tokenize. Pass to MtmdContext.eval_chunks for evaluation against a LlamaContext.
    """

    def __init__(self) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, arg: int, /) -> MtmdInputChunk: ...

    @property
    def total_tokens(self) -> int: ...

    @property
    def total_positions(self) -> int: ...

class MtmdContext:
    """
    Multimodal projector context: tokenizes text + bitmaps into chunks and evaluates them into a LlamaContext. Construct from a .mmproj file plus a LlamaModel.
    """

    def __init__(self, mmproj_path: str, llama_model: object, params: MtmdContextParams | None = None) -> None: ...

    def close(self) -> None: ...

    @property
    def is_valid(self) -> bool: ...

    @property
    def supports_vision(self) -> bool: ...

    @property
    def supports_audio(self) -> bool: ...

    @property
    def audio_sample_rate(self) -> int: ...

    @property
    def uses_non_causal(self) -> bool: ...

    @property
    def uses_mrope(self) -> bool: ...

    @property
    def media_marker(self) -> str:
        """
        Marker that tokenize() replaces with each bitmap, as set in MtmdContextParams.
        """

    @property
    def capabilities(self) -> dict:
        """
        Model/mmproj capabilities as a dict of bools. ``video`` is also False when the build lacks MTMD_VIDEO; ``audio_duplex`` means the model speaks while it listens (e.g. Hibiki); ``audio_gen_spk_ref`` means voice cloning from a speaker reference.
        """

    def model_can_chat(self, llama_ctx: object) -> bool:
        """
        False for a TTS-only model: one that generates audio and has no chat template.
        """

    @property
    def gen_audio_info(self) -> dict:
        """
        Audio generation pipeline: ``type`` (MtmdGenAudioType), ``sample_rate``, ``n_channels`` (gen-audio PCM can be interleaved stereo), ``model_variant``, ``n_voices``.
        """

    def gen_audio_g2p(self, word: str) -> str | None:
        """
        Pronunciation of ``word`` from the mmproj's letter-to-sound model, phonemes separated by spaces. None if the model has no letter-to-sound model or no pronunciation for ``word``.
        """

    def gen_audio_voices(self) -> list[str]:
        """
        Names of the predefined voices of the audio generation pipeline; empty if none.
        """

    def gen_audio_voice(self, name: str) -> MtmdBitmap:
        """
        Predefined voice as a bitmap, to pass as ``speaker`` to MtmdAudioGenerator.set_input. Names match case-insensitively. Raises ValueError for an unknown name.
        """

    def batch(self) -> MtmdBatch:
        """Create an MtmdBatch for encoding several media chunks in one pass."""

    def open_video(self, path: str, fps_target: float = 0.0, ffmpeg_bin_dir: str | None = None, timestamp_interval_ms: int = 0, no_soundtrack: bool = False) -> MtmdVideo:
        """
        Open a video file as an MtmdVideo stream of frames and timestamp text. Needs ffmpeg and ffprobe. fps_target <= 0 uses the helper default (4 fps); timestamp_interval_ms <= 0 uses the helper default (5000 ms). no_soundtrack drops the audio that models such as LFM3-Omni otherwise receive after each frame group.
        """

    def open_video_buffer(self, data: bytes, fps_target: float = 0.0, ffmpeg_bin_dir: str | None = None, timestamp_interval_ms: int = 0, no_soundtrack: bool = False) -> MtmdVideo:
        """
        As open_video, from in-memory video bytes. ffmpeg reads them from a pipe, so seeking decodes and discards frames.
        """

    def tokenize(self, text: str, bitmaps: Sequence[MtmdBitmap], add_special: bool = True, parse_special: bool = True) -> MtmdInputChunks: ...

    def encode_chunk(self, arg: MtmdInputChunk, /) -> int: ...

    def get_output_embeddings(self, n_tokens: int, n_embd: int) -> memoryview:
        """
        Output embeddings of the last encoded chunk, flat row-major. n_embd is the text model's input embedding width, LlamaModel.n_embd_inp.
        """

    def eval_chunks(self, llama_ctx: object, chunks: MtmdInputChunks, n_past: int = 0, seq_id: int = 0, n_batch: int | None = None, logits_last: bool = True) -> int:
        """
        Decode chunks into llama_ctx; n_batch defaults to the context's n_batch.
        """

class MtmdBatch:
    """
    Encodes several media chunks in one mmproj pass. Create via MtmdContext.batch(). Keeps each added chunk's MtmdInputChunks alive until close().
    """

    def add_chunk(self, chunk: object) -> None:
        """
        Add a media chunk. Raises ValueError for a text chunk or one that does not fit.
        """

    def encode(self) -> None:
        """Run the projector over every chunk added so far."""

    def get_output_embd(self, chunk: MtmdInputChunk, n_embd: int) -> memoryview:
        """
        Embeddings of ``chunk`` from the last encode(), flat row-major (n_tokens * n_embd), as MtmdContext.get_output_embeddings. n_embd is LlamaModel.n_embd_inp.
        """

    def close(self) -> None:
        """Release the native batch. Idempotent."""

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> bool: ...

class MtmdVideo:
    """
    Video file decoded via ffmpeg into image bitmaps plus timestamp text. Create via MtmdContext.open_video(). Iterating yields ('image' or 'audio', MtmdBitmap) or ('text', str).
    """

    @property
    def info(self) -> dict:
        """
        ``width``, ``height``, effective ``fps``, and estimated ``n_frames`` (-1 if unknown).
        """

    def read_next(self) -> tuple[str, Any] | None:
        """Next ``(kind, value)`` item, or None at end of stream."""

    def __iter__(self) -> Self: ...

    def __next__(self) -> tuple[str, Any]: ...

    def close(self) -> None:
        """Release the native video reader. Idempotent."""

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> bool: ...

class MtmdResampler:
    """
    Streaming resampler for raw mono float32 PCM. Filter state carries across process() calls, so use one instance per stream, e.g. to convert capture-rate audio to MtmdContext.audio_sample_rate.
    """

    def __init__(self, rate_in: int, rate_out: int) -> None: ...

    @property
    def rate_in(self) -> int: ...

    @property
    def rate_out(self) -> int: ...

    def process(self, samples: Sequence[float]) -> array.array[float]:
        """
        Resample one chunk of float32 samples (any float sequence, e.g. array('f')). Returns array('f'), which may be empty while the filter fills.
        """

    def close(self) -> None:
        """Release the native resampler. Idempotent."""

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> bool: ...

class MtmdAudioGenerator:
    """
    Audio generation (TTS) from a backbone LlamaContext and an mmproj. EXPERIMENTAL upstream. The caller samples a backbone token per frame and passes it to step_gen(). The LlamaContext must output embeddings (set_embeddings_mode(True)).
    """

    def __init__(self, llama_ctx: object, mtmd_ctx: object) -> None: ...

    def set_input(self, prompt: str, speaker: object | None = None, lang: str | None = None, top_k: int = 0, top_p: float = 0.0, temp: float = -1.0, seed: int = 4294967295, wav: bool = True, stream: bool = False, n_past: int = 0, out_mode: MtmdGenAudioOutMode = MtmdGenAudioOutMode.AUTO, speaker_text: str | None = None, speed: float | None = None, loudness: float | None = None, cfg_scale: float | None = None, flow_steps: int | None = None) -> None:
        """
        Start a new utterance; discards any previous state. ``speaker`` is reference audio for voice cloning or a voice bitmap from MtmdContext.gen_audio_voice. top_k/top_p of 0 use the pipeline default; temp < 0 uses the model default and 0 is greedy, if the model supports it; seed 0xFFFFFFFF is random. ``wav`` selects 16-bit WAV over float32 PCM. With ``stream``, each get_output() returns only new audio; call flush() after the last step_gen(). n_past > 0 continues a sequence of that many positions with ``prompt`` as raw text, and out_mode picks what the response outputs (LFM3-Audio only). ``speaker_text`` is the transcript of ``speaker`` (Fish S2, Qwen3-TTS). ``speed`` (> 0), ``loudness`` (LUFS, < 0), ``cfg_scale`` (> 0) and ``flow_steps`` ([1, 1024]) apply only to models that support them; None keeps the model default. Raises ValueError if upstream rejects a delivery setting.
        """

    @property
    def max_frames(self) -> int:
        """
        Frame limit of the model, for a caller with none of its own; 0 means step_gen() stops by itself.
        """

    def step_prompt(self, n_batch: int) -> int:
        """Decode up to n_batch prompt tokens. Returns the number remaining."""

    def step_gen(self, sampled: int) -> bool:
        """
        Generate one frame from a backbone token. Returns False when generation ends.
        """

    def next_is_text(self) -> bool:
        """
        True if the next step_gen() takes a text token: sample it from the logits, then pass it. False if the step generates an audio frame (LFM3-Audio continuation).
        """

    def get_logit_bias(self) -> list:
        """
        ``(token, bias)`` pairs to apply when sampling text tokens, in the format of LlamaSampler.add_logit_bias; set by set_input.
        """

    def get_output(self) -> bytes:
        """
        Vocode the generated frames into WAV or float32 PCM bytes, per set_input(). In stream mode, returns only new audio.
        """

    def flush(self) -> None:
        """
        Vocode buffered frames now. In stream mode, call before the last get_output().
        """

    def reset(self) -> None:
        """Discard the current utterance."""

    def close(self) -> None:
        """Release the native generator. Idempotent."""

    def __enter__(self) -> Self: ...

    def __exit__(self, *args) -> bool: ...

def get_default_media_marker() -> str:
    """
    The default placeholder string (e.g. '<__media__>') marking media positions in input text.
    """

def get_media_meta(data: bytes) -> object:
    """
    Metadata of an image, audio or video file held in ``data``, without decoding it: ``type`` (MtmdMediaType), ``width``, ``height`` (image, video frame), ``sample_rate`` (audio, source rate), ``duration`` (audio, video; seconds, -1 if unknown) and ``n_frames`` (video; -1 if unknown). None if the format is not recognized. Video and webp need an MTMD_VIDEO build with ffprobe on PATH.
    """

def get_mmproj_caps(mmproj_path: str) -> dict:
    """
    An mmproj file's ``vision`` and ``audio`` inputs and ``gen_audio`` (TTS) output, without loading a context.
    """

GGML_DEFAULT_N_THREADS: int = 4

GGML_MAX_DIMS: int = 4

GGML_MAX_N_THREADS: int = 512

GGML_MAX_NAME: int = 160

GGML_MAX_OP_PARAMS: int = 64

GGML_MAX_SRC: int = 10

GGML_ROPE_TYPE_NEOX: int = 2

GGML_ROPE_TYPE_MROPE: int = 8

GGML_ROPE_TYPE_VISION: int = 24

GGML_ROPE_TYPE_IMROPE: int = 40

GGML_NUMA_STRATEGY_DISABLED: int = 0

GGML_NUMA_STRATEGY_DISTRIBUTE: int = 1

GGML_NUMA_STRATEGY_ISOLATE: int = 2

GGML_NUMA_STRATEGY_NUMACTL: int = 3

GGML_NUMA_STRATEGY_MIRROR: int = 4

GGML_LOG_LEVEL_NONE: int = 0

GGML_LOG_LEVEL_INFO: int = 2

GGML_LOG_LEVEL_WARN: int = 3

GGML_LOG_LEVEL_ERROR: int = 4

GGML_LOG_LEVEL_DEBUG: int = 1

GGML_LOG_LEVEL_CONT: int = 5

GGML_STATUS_ALLOC_FAILED: int = -2

GGML_STATUS_FAILED: int = -1

GGML_STATUS_SUCCESS: int = 0

GGML_STATUS_ABORTED: int = 1

GGML_TYPE_F32: int = 0

GGML_TYPE_F16: int = 1

GGML_TYPE_Q4_0: int = 2

GGML_TYPE_Q4_1: int = 3

GGML_TYPE_Q5_0: int = 6

GGML_TYPE_Q5_1: int = 7

GGML_TYPE_Q8_0: int = 8

GGML_TYPE_Q8_1: int = 9

GGML_TYPE_Q2_K: int = 10

GGML_TYPE_Q3_K: int = 11

GGML_TYPE_Q4_K: int = 12

GGML_TYPE_Q5_K: int = 13

GGML_TYPE_Q6_K: int = 14

GGML_TYPE_Q8_K: int = 15

GGML_TYPE_IQ2_XXS: int = 16

GGML_TYPE_IQ2_XS: int = 17

GGML_TYPE_IQ3_XXS: int = 18

GGML_TYPE_IQ1_S: int = 19

GGML_TYPE_IQ4_NL: int = 20

GGML_TYPE_IQ3_S: int = 21

GGML_TYPE_IQ2_S: int = 22

GGML_TYPE_IQ4_XS: int = 23

GGML_TYPE_I8: int = 24

GGML_TYPE_I16: int = 25

GGML_TYPE_I32: int = 26

GGML_TYPE_I64: int = 27

GGML_TYPE_F64: int = 28

GGML_TYPE_IQ1_M: int = 29

GGML_TYPE_BF16: int = 30

GGML_TYPE_TQ1_0: int = 34

GGML_TYPE_TQ2_0: int = 35

GGML_TYPE_MXFP4: int = 39

GGML_TYPE_NVFP4: int = 40

GGML_TYPE_Q1_0: int = 41

GGML_TYPE_Q2_0: int = 42

GGML_TYPE_F8_E4M3: int = 43

GGML_TYPE_COUNT: int = 44

GGML_PREC_UNDEFINED: int = 0

GGML_PREC_F32: int = 10

GGML_PREC_BF16: int = 15

GGML_PREC_F16: int = 20

GGML_PREC_Q8: int = 30

GGML_PREC_Q4: int = 40

GGML_OP_NONE: int = 0

GGML_TRI_TYPE_UPPER_DIAG: int = 0

GGML_TRI_TYPE_UPPER: int = 1

GGML_TRI_TYPE_LOWER_DIAG: int = 2

GGML_TRI_TYPE_LOWER: int = 3

GGML_SCALE_MODE_NEAREST: int = 0

GGML_SCALE_MODE_BILINEAR: int = 1

GGML_SCALE_MODE_BICUBIC: int = 2

GGML_OPT_BUILD_TYPE_FORWARD: int = 10

GGML_OPT_BUILD_TYPE_GRAD: int = 20

GGML_OPT_BUILD_TYPE_OPT: int = 30

GGML_BACKEND_DEVICE_TYPE_CPU: int = 0

GGML_BACKEND_DEVICE_TYPE_GPU: int = 1

GGML_BACKEND_DEVICE_TYPE_IGPU: int = 2

GGML_BACKEND_DEVICE_TYPE_ACCEL: int = 3

GGML_BACKEND_DEVICE_TYPE_META: int = 4

GGUF_TYPE_UINT8: int = 0

GGUF_TYPE_INT8: int = 1

GGUF_TYPE_UINT16: int = 2

GGUF_TYPE_INT16: int = 3

GGUF_TYPE_UINT32: int = 4

GGUF_TYPE_INT32: int = 5

GGUF_TYPE_FLOAT32: int = 6

GGUF_TYPE_BOOL: int = 7

GGUF_TYPE_STRING: int = 8

GGUF_TYPE_ARRAY: int = 9

GGUF_TYPE_UINT64: int = 10

GGUF_TYPE_INT64: int = 11

GGUF_TYPE_FLOAT64: int = 12

GGUF_TYPE_COUNT: int = 13

LLAMA_VOCAB_TYPE_NONE: int = 0

LLAMA_VOCAB_TYPE_SPM: int = 1

LLAMA_VOCAB_TYPE_BPE: int = 2

LLAMA_VOCAB_TYPE_WPM: int = 3

LLAMA_VOCAB_TYPE_UGM: int = 4

LLAMA_VOCAB_TYPE_RWKV: int = 5

LLAMA_VOCAB_TYPE_PLAMO2: int = 6

LLAMA_VOCAB_TYPE_TEST: int = 7

LLAMA_VOCAB_TYPE_PLAMO3: int = 8

LLAMA_ROPE_TYPE_NONE: int = -1

LLAMA_ROPE_TYPE_NORM: int = 0

LLAMA_ROPE_TYPE_NEOX: int = 2

LLAMA_ROPE_TYPE_MROPE: int = 8

LLAMA_ROPE_TYPE_VISION: int = 24

LLAMA_ROPE_TYPE_IMROPE: int = 40

LLAMA_TOKEN_TYPE_UNDEFINED: int = 0

LLAMA_TOKEN_TYPE_NORMAL: int = 1

LLAMA_TOKEN_TYPE_UNKNOWN: int = 2

LLAMA_TOKEN_TYPE_CONTROL: int = 3

LLAMA_TOKEN_TYPE_USER_DEFINED: int = 4

LLAMA_TOKEN_TYPE_UNUSED: int = 5

LLAMA_TOKEN_TYPE_BYTE: int = 6

LLAMA_TOKEN_ATTR_UNDEFINED: int = 0

LLAMA_TOKEN_ATTR_UNKNOWN: int = 1

LLAMA_TOKEN_ATTR_UNUSED: int = 2

LLAMA_TOKEN_ATTR_NORMAL: int = 4

LLAMA_TOKEN_ATTR_CONTROL: int = 8

LLAMA_TOKEN_ATTR_USER_DEFINED: int = 16

LLAMA_TOKEN_ATTR_BYTE: int = 32

LLAMA_TOKEN_ATTR_NORMALIZED: int = 64

LLAMA_TOKEN_ATTR_LSTRIP: int = 128

LLAMA_TOKEN_ATTR_RSTRIP: int = 256

LLAMA_TOKEN_ATTR_SINGLE_WORD: int = 512

LLAMA_FTYPE_ALL_F32: int = 0

LLAMA_FTYPE_MOSTLY_F16: int = 1

LLAMA_FTYPE_MOSTLY_Q4_0: int = 2

LLAMA_FTYPE_MOSTLY_Q4_1: int = 3

LLAMA_FTYPE_MOSTLY_Q8_0: int = 7

LLAMA_FTYPE_MOSTLY_Q5_0: int = 8

LLAMA_FTYPE_MOSTLY_Q5_1: int = 9

LLAMA_FTYPE_MOSTLY_Q2_K: int = 10

LLAMA_FTYPE_MOSTLY_Q3_K_S: int = 11

LLAMA_FTYPE_MOSTLY_Q3_K_M: int = 12

LLAMA_FTYPE_MOSTLY_Q3_K_L: int = 13

LLAMA_FTYPE_MOSTLY_Q4_K_S: int = 14

LLAMA_FTYPE_MOSTLY_Q4_K_M: int = 15

LLAMA_FTYPE_MOSTLY_Q5_K_S: int = 16

LLAMA_FTYPE_MOSTLY_Q5_K_M: int = 17

LLAMA_FTYPE_MOSTLY_Q6_K: int = 18

LLAMA_FTYPE_MOSTLY_IQ2_XXS: int = 19

LLAMA_FTYPE_MOSTLY_IQ2_XS: int = 20

LLAMA_FTYPE_MOSTLY_Q2_K_S: int = 21

LLAMA_FTYPE_MOSTLY_IQ3_XS: int = 22

LLAMA_FTYPE_MOSTLY_IQ3_XXS: int = 23

LLAMA_FTYPE_MOSTLY_IQ1_S: int = 24

LLAMA_FTYPE_MOSTLY_IQ4_NL: int = 25

LLAMA_FTYPE_MOSTLY_IQ3_S: int = 26

LLAMA_FTYPE_MOSTLY_IQ3_M: int = 27

LLAMA_FTYPE_MOSTLY_IQ2_S: int = 28

LLAMA_FTYPE_MOSTLY_IQ2_M: int = 29

LLAMA_FTYPE_MOSTLY_IQ4_XS: int = 30

LLAMA_FTYPE_MOSTLY_IQ1_M: int = 31

LLAMA_FTYPE_MOSTLY_BF16: int = 32

LLAMA_FTYPE_MOSTLY_TQ1_0: int = 36

LLAMA_FTYPE_MOSTLY_TQ2_0: int = 37

LLAMA_FTYPE_MOSTLY_MXFP4_MOE: int = 38

LLAMA_FTYPE_MOSTLY_NVFP4: int = 39

LLAMA_FTYPE_MOSTLY_Q1_0: int = 40

LLAMA_FTYPE_MOSTLY_Q2_0: int = 41

LLAMA_FTYPE_MOSTLY_F8_E4M3: int = 42

LLAMA_FTYPE_GUESSED: int = 1024

LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED: int = -1

LLAMA_ROPE_SCALING_TYPE_NONE: int = 0

LLAMA_ROPE_SCALING_TYPE_LINEAR: int = 1

LLAMA_ROPE_SCALING_TYPE_YARN: int = 2

LLAMA_ROPE_SCALING_TYPE_LONGROPE: int = 3

LLAMA_ROPE_SCALING_TYPE_MAX_VALUE: int = 3

LLAMA_POOLING_TYPE_UNSPECIFIED: int = -1

LLAMA_POOLING_TYPE_NONE: int = 0

LLAMA_POOLING_TYPE_MEAN: int = 1

LLAMA_POOLING_TYPE_CLS: int = 2

LLAMA_POOLING_TYPE_LAST: int = 3

LLAMA_POOLING_TYPE_RANK: int = 4

LLAMA_ATTENTION_TYPE_UNSPECIFIED: int = -1

LLAMA_ATTENTION_TYPE_CAUSAL: int = 0

LLAMA_ATTENTION_TYPE_NON_CAUSAL: int = 1

LLAMA_PROCESS_TYPE_ENCODE: int = 0

LLAMA_PROCESS_TYPE_DECODE: int = 1

LLAMA_DFLASH_VARIANT_NONE: int = -1

LLAMA_DFLASH_VARIANT_DFLASH: int = 0

LLAMA_DFLASH_VARIANT_DFLASH2: int = 1

LLAMA_DFLASH_VARIANT_DSPARK: int = 2

LLAMA_DFLASH_VARIANT_LILICORR: int = 3

LLAMA_FLASH_ATTN_TYPE_AUTO: int = -1

LLAMA_FLASH_ATTN_TYPE_DISABLED: int = 0

LLAMA_FLASH_ATTN_TYPE_ENABLED: int = 1

LLAMA_SPLIT_MODE_NONE: int = 0

LLAMA_SPLIT_MODE_LAYER: int = 1

LLAMA_SPLIT_MODE_ROW: int = 2

LLAMA_SPLIT_MODE_TENSOR: int = 3

LLAMA_LOAD_MODE_AUTO: int = -1

LLAMA_LOAD_MODE_NONE: int = 0

LLAMA_LOAD_MODE_MMAP: int = 1

LLAMA_LOAD_MODE_MLOCK: int = 2

LLAMA_LOAD_MODE_MMAP_MLOCK: int = 3

LLAMA_LOAD_MODE_DIRECT_IO: int = 4

LLAMA_LAZY_MODE_OFF: int = 0

LLAMA_LAZY_MODE_AUTO: int = 1

LLAMA_LAZY_MODE_ON: int = 2

LLAMA_CONTEXT_TYPE_DEFAULT: int = 0

LLAMA_CONTEXT_TYPE_MTP: int = 1

LLAMA_KV_OVERRIDE_TYPE_INT: int = 0

LLAMA_KV_OVERRIDE_TYPE_FLOAT: int = 1

LLAMA_KV_OVERRIDE_TYPE_BOOL: int = 2

LLAMA_KV_OVERRIDE_TYPE_STR: int = 3

LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE: int = 0

LLAMA_MODEL_META_KEY_SAMPLING_TOP_K: int = 1

LLAMA_MODEL_META_KEY_SAMPLING_TOP_P: int = 2

LLAMA_MODEL_META_KEY_SAMPLING_MIN_P: int = 3

LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: int = 4

LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD: int = 5

LLAMA_MODEL_META_KEY_SAMPLING_TEMP: int = 6

LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N: int = 7

LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT: int = 8

LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT: int = 9

LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU: int = 10

LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA: int = 11

LLAMA_TOKEN_NULL: int = -1

LLAMA_STATE_SEQ_FLAGS_NONE: int = 0

LLAMA_STATE_SEQ_FLAGS_SWA_ONLY: int = 1

LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY: int = 1

LLAMA_STATE_SEQ_FLAGS_ON_DEVICE: int = 2
