import pytest
# pytest.skip(allow_module_level=True)

import gc
import platform

from pytest import approx

PLATFORM = platform.system()
# ARCH = platform.machine()

import inferna.llama.llama_cpp as cy


def test_default_model_params():
    params = cy.LlamaModelParams()
    # n_gpu_layers defaults to -1 (auto-detect: use all available GPU layers)
    assert params.n_gpu_layers == -1
    assert params.split_mode == 1  # LLAMA_SPLIT_MODE_LAYER = 1
    assert params.main_gpu == 0
    assert params.vocab_only == False
    assert params.load_mode == cy.LLAMA_LOAD_MODE_AUTO
    assert params.lazy_mode == cy.LLAMA_LAZY_MODE_AUTO
    assert params.use_mmap == True
    assert params.use_mlock == False
    assert params.use_direct_io == False
    assert params.check_tensors == False
    assert params.progress_callback is None
    assert params.tensor_split == []  # Default is empty (no custom split)


def test_model_params_load_mode_boolean_view():
    """use_mmap/use_mlock/use_direct_io are a view over the load_mode enum.

    Upstream llama.cpp collapsed the three booleans into one enum, so the
    booleans must still compose to the right enum value in both directions.
    """
    params = cy.LlamaModelParams()

    # Turning mmap off from the AUTO default leaves no special mode.
    params.use_mmap = False
    assert params.load_mode == cy.LLAMA_LOAD_MODE_NONE
    assert params.use_mmap is False

    # mlock alone, then mmap+mlock: the only pairing the enum can express.
    params.use_mlock = True
    assert params.load_mode == cy.LLAMA_LOAD_MODE_MLOCK
    params.use_mmap = True
    assert params.load_mode == cy.LLAMA_LOAD_MODE_MMAP_MLOCK
    assert params.use_mmap is True and params.use_mlock is True

    # Direct I/O is exclusive; clearing it falls back to "no special mode".
    params.use_direct_io = True
    assert params.load_mode == cy.LLAMA_LOAD_MODE_DIRECT_IO
    assert params.use_mmap is False and params.use_mlock is False
    params.use_direct_io = False
    assert params.load_mode == cy.LLAMA_LOAD_MODE_NONE

    # Clearing direct I/O when it was never set must not disturb load_mode.
    params.load_mode = cy.LLAMA_LOAD_MODE_MMAP
    params.use_direct_io = False
    assert params.load_mode == cy.LLAMA_LOAD_MODE_MMAP


def test_model_params_lazy_mode():
    """lazy_mode is independent of load_mode; both round-trip."""
    params = cy.LlamaModelParams()

    # Pin the wire values: they are what a persisted config stores, so an
    # upstream renumbering must fail here rather than silently change meaning.
    assert cy.LLAMA_LAZY_MODE_OFF == 0
    assert cy.LLAMA_LAZY_MODE_AUTO == 1
    assert cy.LLAMA_LAZY_MODE_ON == 2

    for mode in (cy.LLAMA_LAZY_MODE_OFF, cy.LLAMA_LAZY_MODE_ON, cy.LLAMA_LAZY_MODE_AUTO):
        params.lazy_mode = mode
        assert params.lazy_mode == mode
    params.load_mode = cy.LLAMA_LOAD_MODE_DIRECT_IO
    assert params.lazy_mode == cy.LLAMA_LAZY_MODE_AUTO


def test_model_params_load_mode_direct_assignment():
    """load_mode can also be set directly, and the booleans follow."""
    params = cy.LlamaModelParams()

    # Pin the wire values, as for lazy_mode above: MMAP_MLOCK == 3 is the
    # pairing the boolean view relies on, and AUTO is negative, so a
    # renumbering would not even keep the enum's sign.
    assert cy.LLAMA_LOAD_MODE_AUTO == -1
    assert cy.LLAMA_LOAD_MODE_NONE == 0
    assert cy.LLAMA_LOAD_MODE_MMAP == 1
    assert cy.LLAMA_LOAD_MODE_MLOCK == 2
    assert cy.LLAMA_LOAD_MODE_MMAP_MLOCK == 3
    assert cy.LLAMA_LOAD_MODE_DIRECT_IO == 4

    params.load_mode = cy.LLAMA_LOAD_MODE_MMAP_MLOCK
    assert params.use_mmap is True
    assert params.use_mlock is True
    assert params.use_direct_io is False


def test_model_params_tensor_split():
    """Test that tensor_split can be set and retrieved."""
    params = cy.LlamaModelParams()

    # Initially empty
    assert params.tensor_split == []

    # Set tensor_split
    params.tensor_split = [0.5, 0.5]
    result = params.tensor_split
    assert len(result) == cy.llama_max_devices()
    assert result[0] == approx(0.5, rel=1e-5)
    assert result[1] == approx(0.5, rel=1e-5)
    # Remaining should be zero-filled
    assert all(v == 0.0 for v in result[2:])

    # Set different values
    params.tensor_split = [1.0, 2.0, 1.0]
    result = params.tensor_split
    assert result[0] == approx(1.0, rel=1e-5)
    assert result[1] == approx(2.0, rel=1e-5)
    assert result[2] == approx(1.0, rel=1e-5)

    # Clear with None
    params.tensor_split = None
    assert params.tensor_split == []

    # Set again after clearing
    params.tensor_split = [0.3, 0.7]
    result = params.tensor_split
    assert result[0] == approx(0.3, rel=1e-5)
    assert result[1] == approx(0.7, rel=1e-5)

    # Clear with empty list
    params.tensor_split = []
    assert params.tensor_split == []


def test_model_params_tensor_split_validation():
    """Test tensor_split validation."""
    params = cy.LlamaModelParams()

    # Should raise if too many elements
    max_devices = cy.llama_max_devices()
    with pytest.raises(ValueError):
        params.tensor_split = [0.5] * (max_devices + 1)


def test_model_params_kv_overrides_list_deprecated():
    """The pre-1.1 list[LlamaModelKvOverride] form still works, converted to the dict form."""
    params = cy.LlamaModelParams()
    o_bool = cy.LlamaModelKvOverride()
    o_bool.tag = cy.LLAMA_KV_OVERRIDE_TYPE_BOOL
    o_bool.key = "general.some_flag"
    o_bool.val_bool = True
    o_int = cy.LlamaModelKvOverride()
    o_int.tag = cy.LLAMA_KV_OVERRIDE_TYPE_INT
    o_int.key = "general.some_int"
    o_int.val_i64 = 42
    o_str = cy.LlamaModelKvOverride()
    o_str.tag = cy.LLAMA_KV_OVERRIDE_TYPE_STR
    o_str.key = "general.some_str"
    o_str.val_str = "hello"
    with pytest.warns(DeprecationWarning, match="dict"):
        params.kv_overrides = [o_bool, o_int, o_str]
    assert params.kv_overrides == {"general.some_flag": True, "general.some_int": 42, "general.some_str": "hello"}
    with pytest.warns(DeprecationWarning):
        params.kv_overrides = []  # an empty list clears, as before
    assert params.kv_overrides is None

    bad = cy.LlamaModelKvOverride()  # key defaults to empty
    bad.tag = cy.LLAMA_KV_OVERRIDE_TYPE_INT
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="empty"):
        params.kv_overrides = [bad]


def test_model_params_tensor_buft_overrides():
    """tensor_buft_overrides round-trips; buft resolves by backend name.

    CPU is always a registered buffer type, so this is platform-independent.
    """
    params = cy.LlamaModelParams()
    assert params.tensor_buft_overrides == []

    t = cy.LlamaModelTensorBuftOverride()
    t.pattern = "attn.*"
    t.buft = "CPU"
    assert t.buft == "CPU"  # resolved + readable

    params.tensor_buft_overrides = [t]
    got = params.tensor_buft_overrides
    assert len(got) == 1  # {nullptr,nullptr} terminator not surfaced
    assert got[0].pattern == "attn.*"
    assert got[0].buft == "CPU"

    params.tensor_buft_overrides = []
    assert params.tensor_buft_overrides == []


def test_tensor_buft_override_unknown_buft_rejected():
    t = cy.LlamaModelTensorBuftOverride()
    with pytest.raises(ValueError):
        t.buft = "NoSuchBackend"


def test_tensor_buft_override_requires_pattern_and_buft():
    """Wiring an override with only a pattern (no buft) is rejected."""
    params = cy.LlamaModelParams()
    t = cy.LlamaModelTensorBuftOverride()
    t.pattern = "attn.*"  # no buft set
    with pytest.raises(ValueError):
        params.tensor_buft_overrides = [t]


def test_model_params_progress_callback():
    """Test that progress callback can be set and retrieved."""
    params = cy.LlamaModelParams()

    # Initially None
    assert params.progress_callback is None

    # Set a callback
    progress_values = []

    def on_progress(progress: float) -> bool:
        progress_values.append(progress)
        return True  # continue loading

    params.progress_callback = on_progress
    assert params.progress_callback is on_progress

    # Set to None to disable
    params.progress_callback = None
    assert params.progress_callback is None


def test_model_params_progress_callback_with_model(model_path):
    """Test that progress callback is actually called during model loading."""
    progress_values = []

    def on_progress(progress: float) -> bool:
        progress_values.append(progress)
        return True  # continue loading

    params = cy.LlamaModelParams()
    params.progress_callback = on_progress

    # Load model - this should trigger progress callbacks
    model = cy.LlamaModel(model_path, params)

    # Verify callback was called with progress values
    assert len(progress_values) > 0, "Progress callback should have been called"
    assert all(0.0 <= p <= 1.0 for p in progress_values), "Progress values should be between 0 and 1"
    # The final progress should be 1.0 (complete)
    assert progress_values[-1] == 1.0, "Final progress should be 1.0"


def test_model_params_progress_callback_abort(model_path):
    """Test that returning False from progress callback aborts loading."""
    progress_values = []

    def on_progress(progress: float) -> bool:
        progress_values.append(progress)
        # Abort after first callback
        return False

    params = cy.LlamaModelParams()
    params.progress_callback = on_progress

    # Loading should fail due to abort
    with pytest.raises(Exception):
        model = cy.LlamaModel(model_path, params)

    # Callback should have been called at least once
    assert len(progress_values) >= 1, "Progress callback should have been called before abort"


def test_default_context_params():
    params = cy.LlamaContextParams()
    assert params.n_ctx == 512
    assert params.n_batch == 2048
    assert params.n_ubatch == 512
    assert params.n_seq_max == 1
    assert params.n_threads == cy.GGML_DEFAULT_N_THREADS
    assert params.n_threads_batch == cy.GGML_DEFAULT_N_THREADS
    assert params.rope_scaling_type == -1  # LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1
    assert params.pooling_type == -1  # LLAMA_POOLING_TYPE_UNSPECIFIED = -1
    assert params.attention_type == -1  # LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1
    assert params.rope_freq_base == 0.0
    assert params.rope_freq_scale == 0.0
    assert params.yarn_ext_factor == -1.0
    assert params.yarn_attn_factor == approx(-1.0)
    assert params.yarn_beta_fast == -1.0
    assert params.yarn_beta_slow == -1.0
    assert params.yarn_orig_ctx == 0
    assert params.type_k == 1  # GGML_TYPE_F16 = 1
    assert params.type_v == 1  # GGML_TYPE_F16 = 1
    assert params.moe_cache_size == 0  # disabled
    assert params.moe_cache_cpu_share == 0.0  # all misses uploaded
    assert params.offload_kqv == True
    assert params.no_perf == True


def test_default_model_quantize_params():
    params = cy.LlamaModelQuantizeParams()
    assert params.nthread == 0
    assert params.ftype == 7  # LLAMA_FTYPE_MOSTLY_Q8_0 = 7
    assert params.output_tensor_type == 44  # GGML_TYPE_COUNT = 44
    assert params.token_embedding_type == 44  # GGML_TYPE_COUNT = 44
    assert params.allow_requantize == False
    assert params.quantize_output_tensor == True
    assert params.only_copy == False
    assert params.pure == False
    assert params.keep_split == False
    assert params.max_buf_size == 8 * 1024 * 1024 * 1024  # 8 GiB default
    assert params.abort_callback is None
    with pytest.raises(TypeError, match="callable"):
        params.abort_callback = 1


def test_model_quantize_abort(model_path, tmp_path):
    params = cy.LlamaModelQuantizeParams()
    params.ftype = 2  # LLAMA_FTYPE_MOSTLY_Q4_0
    params.allow_requantize = True
    calls = []
    params.abort_callback = lambda: calls.append(1) or True
    with pytest.raises(InterruptedError, match="abort_callback"):
        cy.llama_model_quantize(model_path, str(tmp_path / "out.gguf"), params)
    assert calls == [1]  # polled before the first tensor


def test_quantize_imatrix_and_targets():
    params = cy.LlamaModelQuantizeParams()
    assert params.target_bpw == -1.0 and params.target_size == -1
    params.imatrix = {"blk.0.attn_q.weight": [1.0, 2.0], "empty": []}
    assert params.imatrix == {"blk.0.attn_q.weight": [1.0, 2.0], "empty": []}
    params.target_bpw = 4.5
    params.target_size = 1 << 30
    assert params.target_bpw == 4.5 and params.target_size == 1 << 30
    with pytest.raises(TypeError, match="dict"):
        params.imatrix = [1.0]
    with pytest.raises(TypeError, match="tensor names"):
        params.imatrix = {"": [1.0]}


def test_model_quantize_receives_imatrix(model_path, tmp_path):
    # upstream rejects a non-finite imatrix before it polls abort_callback,
    # so the error type shows whether the imatrix reached llama_model_quantize
    params = cy.LlamaModelQuantizeParams()
    params.ftype = 2  # LLAMA_FTYPE_MOSTLY_Q4_0
    params.abort_callback = lambda: True
    params.imatrix = {"blk.0.attn_q.weight": [float("nan")]}
    with pytest.raises(RuntimeError, match="llama_model_quantize failed"):
        cy.llama_model_quantize(model_path, str(tmp_path / "out.gguf"), params)


@pytest.mark.parametrize("cls", [cy.LlamaModelParams, cy.LlamaModelQuantizeParams])
def test_kv_overrides_setter(cls):
    params = cls()
    assert params.kv_overrides is None
    kv = {"a.b": True, "a.i": -3, "a.f": 0.5, "a.s": "x" * 127}
    params.kv_overrides = kv
    assert params.kv_overrides == kv
    params.kv_overrides = None
    assert params.kv_overrides is None
    with pytest.raises(TypeError, match="dict"):
        params.kv_overrides = "a=1"
    with pytest.raises(TypeError, match="non-empty"):
        params.kv_overrides = {"": 1}
    with pytest.raises(TypeError, match="bool, int, float or str"):
        params.kv_overrides = {"a": [1]}
    with pytest.raises(ValueError, match="127 bytes"):
        params.kv_overrides = {"k" * 128: 1}
    with pytest.raises(ValueError, match="127 bytes"):
        params.kv_overrides = {"a": "x" * 128}
    with pytest.raises(OverflowError):
        params.kv_overrides = {"a": 1 << 63}


def test_model_kv_overrides_apply_at_load(model_path):
    params = cy.LlamaModelParams()
    params.n_gpu_layers = 0
    params.kv_overrides = {"llama.context_length": 4096}
    model = cy.LlamaModel(model_path, params)
    assert model.n_ctx_train == 4096
    del model
    gc.collect()


def test_model_quantize_writes_kv_overrides(model_path, tmp_path):
    params = cy.LlamaModelQuantizeParams()
    params.only_copy = True
    kv = {"x.s": "hi", "x.i": 7, "x.f": 0.5, "x.b": True}
    params.kv_overrides = kv
    out = tmp_path / "out.gguf"
    cy.llama_model_quantize(model_path, str(out), params)
    ctx = cy.GGUFContext.from_file(str(out))
    assert {k: ctx.get_value(k) for k in kv} == kv
    ctx.close()


def test_quantize_params_max_buf_size_roundtrip():
    """max_buf_size caps the tensor rows held in memory; 0 means the default."""
    params = cy.LlamaModelQuantizeParams()
    params.max_buf_size = 1 << 30
    assert params.max_buf_size == 1 << 30
    params.max_buf_size = 0
    assert params.max_buf_size == 0


def test_quantize_params_imatrix_roundtrip():
    """Importance-matrix data round-trips through the owned, name-terminated array."""
    params = cy.LlamaModelQuantizeParams()
    assert params.imatrix is None

    params.imatrix = {
        "blk.0.attn_q.weight": [0.5, 0.25, 0.125],
        "blk.0.ffn_down.weight": [1.0, 2.0],
    }
    got = params.imatrix
    assert set(got.keys()) == {"blk.0.attn_q.weight", "blk.0.ffn_down.weight"}
    assert list(got["blk.0.ffn_down.weight"]) == [1.0, 2.0]
    assert [approx(x) for x in got["blk.0.attn_q.weight"]] == [0.5, 0.25, 0.125]

    params.imatrix = None
    assert params.imatrix is None


def test_quantize_function_is_exposed():
    """The quantize entry point must exist (and validate inputs)."""
    assert callable(cy.llama_model_quantize)
    with pytest.raises(Exception):
        # nonexistent input file -> native failure surfaced as an exception
        cy.llama_model_quantize("/nonexistent/in.gguf", "/tmp/out.gguf", cy.LlamaModelQuantizeParams())


def test_default_ggml_threadpool_params():
    params = cy.GgmlThreadPoolParams(n_threads=10)
    assert params.n_threads == 10
    assert params.prio == 0
    assert params.poll == 50
    assert params.strict_cpu == False
    assert params.paused == False
    assert params.cpumask == [False] * cy.GGML_MAX_N_THREADS


def test_ggml_prec_values():
    # values from ggml.h enum ggml_prec
    assert cy.GGML_PREC_UNDEFINED == 0
    assert not hasattr(cy, "GGML_PREC_DEFAULT")  # removed upstream in b12359
    assert cy.GGML_PREC_F32 == 10
    assert cy.GGML_PREC_BF16 == 15
    assert cy.GGML_PREC_F16 == 20
    assert cy.GGML_PREC_Q8 == 30
    assert cy.GGML_PREC_Q4 == 40


def test_b11429_params_fields():
    mp = cy.LlamaModelParams()
    assert mp.load_mtp is False
    mp.load_mtp = True
    assert mp.load_mtp is True
    cp = cy.LlamaContextParams()
    assert (cp.n_outputs_max, cp.n_outputs_max_per_seq) == (0, 1)  # llama_context_default_params
    cp.n_outputs_max, cp.n_outputs_max_per_seq = 64, 8
    assert (cp.n_outputs_max, cp.n_outputs_max_per_seq) == (64, 8)
