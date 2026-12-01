"""Tests for the stable diffusion module."""

import gc
import glob
import os
import tempfile
import pytest
import numpy as np

# Skip all tests if stable diffusion module not available
pytest.importorskip("inferna.sd")

from inferna.sd import (
    SDContext,
    SDContextParams,
    SDImage,
    SDImageGenParams,
    SDSampleParams,
    Upscaler,
    RngType,
    SampleMethod,
    Scheduler,
    Prediction,
    SDType,
    VaeFormat,
    CancelMode,
    LogLevel,
    PreviewMode,
    LoraApplyMode,
    HiresUpscaler,
    text_to_image,
    text_to_images,
    image_to_image,
    convert_model,
    canny_preprocess,
    get_num_cores,
    get_system_info,
    type_name,
    sample_method_name,
    scheduler_name,
    rng_type_name,
    prediction_name,
    preview_name,
    lora_apply_mode_name,
    hires_upscaler_name,
    type_from_str,
    rng_type_from_str,
    sample_method_from_str,
    scheduler_from_str,
    prediction_from_str,
    preview_from_str,
    lora_apply_mode_from_str,
    hires_upscaler_from_str,
    version,
    commit,
    list_devices,
    enable_imatrix_collection,
    disable_imatrix_collection,
    load_imatrix,
    save_imatrix,
    set_log_callback,
    set_progress_callback,
    set_preview_callback,
)


# Model path for integration tests
SD15_PATH = "models/v1-5-pruned-emaonly.q8_0.gguf"
# Optional models; tests that need them skip when absent.
CONTROLNET_PATH = next(iter(sorted(glob.glob("models/control_v11p_sd15_canny*"))), None)
DETECTOR_PATH = "models/face_yolov8n.safetensors"
MODEL_PATH = "models/sd_xl_turbo_1.0.q8_0.gguf"


class TestEnums:
    """Test enum types."""

    def test_rng_type(self):
        assert len(list(RngType)) >= 3
        assert RngType.STD_DEFAULT.value == 0
        assert RngType.CUDA.value == 1
        assert RngType.CPU.value == 2

    def test_sample_method(self):
        assert len(list(SampleMethod)) >= 10
        assert SampleMethod.EULER.value == 0
        assert SampleMethod.EULER_A.value == 1

    def test_scheduler(self):
        assert len(list(Scheduler)) >= 8
        assert Scheduler.DISCRETE.value == 0
        assert Scheduler.KARRAS.value == 1

    def test_sd_type(self):
        assert len(list(SDType)) >= 10
        assert SDType.F32.value == 0
        assert SDType.F16.value == 1

    def test_sd_type_extended_members(self):
        # Newer quant/int types added upstream must be exposed.
        assert SDType.IQ4_XS.value == 23
        assert SDType.F64.value == 28
        assert SDType.TQ1_0.value == 34
        assert SDType.MXFP4.value == 39
        assert SDType.NVFP4.value == 40
        assert SDType.Q1_0.value == 41
        assert SDType.Q2_0.value == 42
        assert SDType.F8_E4M3.value == 43
        assert SDType.F8_E5M2.value == 44

    def test_vae_format(self):
        assert VaeFormat.AUTO.value == -1
        assert VaeFormat.FLUX.value == 0
        assert VaeFormat.SD3.value == 1
        assert VaeFormat.FLUX2.value == 2
        # round-trips through the SDContextParams field
        params = SDContextParams()
        params.vae_format = int(VaeFormat.SD3)
        assert params.vae_format == VaeFormat.SD3.value

    def test_cancel_mode(self):
        assert CancelMode.ALL.value == 0
        assert CancelMode.NEW_LATENTS.value == 1
        assert CancelMode.RESET.value == 2

    def test_pulid_params(self):
        # PuLID identity conditioning fields on SDImageGenParams.
        g = SDImageGenParams()
        g.pulid_id_embedding_path = "/path/to/id_embed.bin"
        assert g.pulid_id_embedding_path == "/path/to/id_embed.bin"
        g.pulid_id_weight = 0.85
        assert abs(g.pulid_id_weight - 0.85) < 1e-6


class TestUtilityFunctions:
    """Test utility functions."""

    def test_get_num_cores(self):
        cores = get_num_cores()
        assert cores > 0

    def test_get_system_info(self):
        info = get_system_info()
        assert isinstance(info, str)
        assert len(info) > 0

    def test_type_name(self):
        assert type_name(SDType.F16) == "f16"
        assert type_name(SDType.F32) == "f32"
        assert type_name(SDType.Q4_0) == "q4_0"

    def test_sample_method_name(self):
        assert sample_method_name(SampleMethod.EULER) == "euler"
        assert sample_method_name(SampleMethod.EULER_A) == "euler_a"

    def test_scheduler_name(self):
        assert scheduler_name(Scheduler.DISCRETE) == "discrete"
        assert scheduler_name(Scheduler.KARRAS) == "karras"

    @pytest.mark.parametrize(
        "enum,name_fn,from_str",
        [
            (RngType, rng_type_name, rng_type_from_str),
            (SampleMethod, sample_method_name, sample_method_from_str),
            (Scheduler, scheduler_name, scheduler_from_str),
            (Prediction, prediction_name, prediction_from_str),
            (PreviewMode, preview_name, preview_from_str),
            (LoraApplyMode, lora_apply_mode_name, lora_apply_mode_from_str),
            (HiresUpscaler, hires_upscaler_name, hires_upscaler_from_str),
        ],
    )
    def test_name_round_trip(self, enum, name_fn, from_str):
        members = [m for m in enum if m.name != "COUNT"]
        for m in members:
            assert from_str(name_fn(m)) is m
        with pytest.raises(ValueError, match="unknown"):
            from_str("bogus")
        # sd.cpp checks only the upper bound and indexes its table with the value
        with pytest.raises(ValueError, match="unknown"):
            name_fn(-1)
        with pytest.raises(ValueError, match="unknown"):
            name_fn(len(members))

    def test_type_round_trip(self):
        for t in (SDType.F32, SDType.F16, SDType.Q8_0, SDType.BF16, SDType.F8_E4M3):
            assert type_from_str(type_name(t)) is t
        with pytest.raises(ValueError, match="unknown"):
            type_from_str("bogus")
        with pytest.raises(ValueError, match="unknown"):
            type_name(SDType.COUNT)

    def test_new_upstream_enum_members(self):
        assert sample_method_name(SampleMethod.LMS) == "lms"
        assert sample_method_from_str("dpm++2m_sde") is SampleMethod.DPMPP2M_SDE
        assert scheduler_name(Scheduler.BETA) == "beta"
        assert VaeFormat.WAN > VaeFormat.FLUX2

    def test_version_and_commit(self):
        assert version()
        assert commit()

    def test_list_devices(self):
        devices = list_devices()
        assert devices
        assert all(len(d) == 2 and d[0] for d in devices)
        assert any(name == "CPU" for name, _ in devices)


class TestSDImage:
    """Test SDImage class."""

    def test_from_numpy(self):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:20, 10:20] = [255, 0, 0]  # Red square

        img = SDImage.from_numpy(arr)
        assert img.width == 64
        assert img.height == 64
        assert img.channels == 3

    def test_data_is_uint8_memoryview(self):
        arr = np.zeros((4, 6, 3), dtype=np.uint8)
        arr[1, 2] = [255, 128, 64]
        data = SDImage.from_numpy(arr).data
        assert isinstance(data, memoryview)
        assert data.format == "B" and data.shape == (4, 6, 3)
        assert np.array_equal(np.asarray(data), arr)

    def test_to_numpy(self):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:20, 10:20] = [255, 128, 64]

        img = SDImage.from_numpy(arr)
        arr2 = img.to_numpy()

        assert arr2.shape == (64, 64, 3)
        assert arr2.dtype == np.uint8
        assert np.all(arr2[10:20, 10:20] == [255, 128, 64])

    def test_roundtrip(self):
        """Test numpy -> SDImage -> numpy preserves data."""
        arr = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)

        img = SDImage.from_numpy(arr)
        arr2 = img.to_numpy()

        assert np.array_equal(arr, arr2)

    def test_save_ppm(self):
        """Test saving image as PPM format (no PIL required)."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:20, 10:20] = [255, 0, 0]  # Red square
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as f:
            ppm_path = f.name

        try:
            img.save_ppm(ppm_path)
            assert os.path.exists(ppm_path)
            assert os.path.getsize(ppm_path) > 0

            # Verify PPM header
            with open(ppm_path, "rb") as f:
                header = f.read(20)
                assert header.startswith(b"P6\n")
        finally:
            os.unlink(ppm_path)

    def test_save_bmp(self):
        """Test saving image as BMP format (no PIL required)."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:20, 10:20] = [0, 255, 0]  # Green square
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
            bmp_path = f.name

        try:
            img.save_bmp(bmp_path)
            assert os.path.exists(bmp_path)
            assert os.path.getsize(bmp_path) > 0

            # Verify BMP header
            with open(bmp_path, "rb") as f:
                header = f.read(2)
                assert header == b"BM"
        finally:
            os.unlink(bmp_path)

    def test_ppm_roundtrip(self):
        """Test save/load PPM preserves image data."""
        arr = np.random.randint(0, 256, (32, 48, 3), dtype=np.uint8)
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as f:
            ppm_path = f.name

        try:
            img.save_ppm(ppm_path)
            img2 = SDImage.load_ppm(ppm_path)

            arr2 = img2.to_numpy()
            assert arr2.shape == arr.shape
            assert np.array_equal(arr, arr2)
        finally:
            os.unlink(ppm_path)

    def test_bmp_roundtrip(self):
        """Test save/load BMP preserves image data."""
        arr = np.random.randint(0, 256, (32, 48, 3), dtype=np.uint8)
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
            bmp_path = f.name

        try:
            img.save_bmp(bmp_path)
            img2 = SDImage.load_bmp(bmp_path)

            arr2 = img2.to_numpy()
            assert arr2.shape == arr.shape
            assert np.array_equal(arr, arr2)
        finally:
            os.unlink(bmp_path)

    def test_save_auto_format(self):
        """Test save() auto-detects format from extension."""
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:] = [128, 64, 32]
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as f:
            ppm_path = f.name
        with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f:
            bmp_path = f.name

        try:
            # save() should use built-in writers for ppm/bmp
            img.save(ppm_path)
            img.save(bmp_path)

            assert os.path.exists(ppm_path)
            assert os.path.exists(bmp_path)

            # Verify formats
            with open(ppm_path, "rb") as f:
                assert f.read(2) == b"P6"
            with open(bmp_path, "rb") as f:
                assert f.read(2) == b"BM"
        finally:
            os.unlink(ppm_path)
            os.unlink(bmp_path)

    def test_grayscale_to_ppm(self):
        """Test grayscale image saves to PPM correctly."""
        arr = np.zeros((32, 32, 1), dtype=np.uint8)
        arr[10:20, 10:20] = 200
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as f:
            ppm_path = f.name

        try:
            img.save_ppm(ppm_path)
            assert os.path.exists(ppm_path)

            # Load and verify grayscale was expanded to RGB
            img2 = SDImage.load_ppm(ppm_path)
            arr2 = img2.to_numpy()
            assert arr2.shape == (32, 32, 3)
            # Grayscale values should be replicated to RGB
            assert arr2[15, 15, 0] == 200
            assert arr2[15, 15, 1] == 200
            assert arr2[15, 15, 2] == 200
        finally:
            os.unlink(ppm_path)

    def test_save_png(self):
        """Test saving image as PNG format (stb_image_write, no PIL required)."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:20, 10:20] = [255, 0, 0]  # Red square
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            png_path = f.name

        try:
            img.save_png(png_path)
            assert os.path.exists(png_path)
            assert os.path.getsize(png_path) > 0

            # Verify PNG header (magic bytes)
            with open(png_path, "rb") as f:
                header = f.read(8)
                assert header[:4] == b"\x89PNG"
        finally:
            os.unlink(png_path)

    def test_save_jpg(self):
        """Test saving image as JPEG format (stb_image_write, no PIL required)."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:20, 10:20] = [0, 255, 0]  # Green square
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            jpg_path = f.name

        try:
            img.save_jpg(jpg_path, quality=85)
            assert os.path.exists(jpg_path)
            assert os.path.getsize(jpg_path) > 0

            # Verify JPEG header (magic bytes)
            with open(jpg_path, "rb") as f:
                header = f.read(2)
                assert header == b"\xff\xd8"  # JPEG SOI marker
        finally:
            os.unlink(jpg_path)

    def test_png_roundtrip(self):
        """Test save/load PNG preserves image data (via stb)."""
        arr = np.random.randint(0, 256, (32, 48, 3), dtype=np.uint8)
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            png_path = f.name

        try:
            img.save_png(png_path)
            img2 = SDImage.load(png_path)

            arr2 = img2.to_numpy()
            assert arr2.shape == arr.shape
            # PNG is lossless, so should be exact
            assert np.array_equal(arr, arr2)
        finally:
            os.unlink(png_path)

    def test_jpg_roundtrip(self):
        """Test save/load JPEG (via stb). Note: JPEG is lossy."""
        # Use a simple solid color to minimize compression artifacts
        arr = np.full((32, 48, 3), [128, 128, 128], dtype=np.uint8)
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            jpg_path = f.name

        try:
            img.save_jpg(jpg_path, quality=100)  # Max quality
            img2 = SDImage.load(jpg_path)

            arr2 = img2.to_numpy()
            assert arr2.shape == arr.shape
            # JPEG is lossy, so check values are close (within 5)
            assert np.allclose(arr, arr2, atol=5)
        finally:
            os.unlink(jpg_path)

    def test_load_with_channel_conversion(self):
        """Test loading image with channel conversion (stb feature)."""
        # Create and save an RGB image
        arr = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
        img = SDImage.from_numpy(arr)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            png_path = f.name

        try:
            img.save_png(png_path)

            # Load as RGBA (4 channels)
            img2 = SDImage.load(png_path, channels=4)
            arr2 = img2.to_numpy()
            assert arr2.shape == (32, 32, 4)

            # Load as grayscale (1 channel)
            img3 = SDImage.load(png_path, channels=1)
            arr3 = img3.to_numpy()
            assert arr3.shape == (32, 32, 1)
        finally:
            os.unlink(png_path)


class TestSDContextParams:
    """Test SDContextParams class."""

    def test_default_init(self):
        params = SDContextParams()
        assert params.n_threads > 0 or params.n_threads == -1

    def test_model_path(self):
        params = SDContextParams()
        params.model_path = "/path/to/model.safetensors"
        assert params.model_path == "/path/to/model.safetensors"

    def test_n_threads(self):
        params = SDContextParams()
        params.n_threads = 8
        assert params.n_threads == 8

    def test_wtype(self):
        params = SDContextParams()
        params.wtype = SDType.F32
        assert params.wtype == SDType.F32


class TestSDSampleParams:
    """Test SDSampleParams class."""

    def test_default_init(self):
        params = SDSampleParams()
        assert params.sample_steps > 0

    def test_sample_method(self):
        params = SDSampleParams()
        params.sample_method = SampleMethod.EULER_A
        assert params.sample_method == SampleMethod.EULER_A

    def test_scheduler(self):
        params = SDSampleParams()
        params.scheduler = Scheduler.KARRAS
        assert params.scheduler == Scheduler.KARRAS

    def test_cfg_scale(self):
        params = SDSampleParams()
        params.cfg_scale = 7.5
        assert abs(params.cfg_scale - 7.5) < 0.01


class TestSDImageGenParams:
    """Test SDImageGenParams class."""

    def test_default_init(self):
        params = SDImageGenParams()
        assert params.width == 512
        assert params.height == 512

    def test_prompt(self):
        params = SDImageGenParams()
        params.prompt = "a photo of a cat"
        assert params.prompt == "a photo of a cat"

    def test_dimensions(self):
        params = SDImageGenParams()
        params.width = 768
        params.height = 1024
        assert params.width == 768
        assert params.height == 1024

    def test_seed(self):
        params = SDImageGenParams()
        params.seed = 42
        assert params.seed == 42

    def test_constructor_kwargs(self):
        params = SDImageGenParams(prompt="test prompt", width=256, height=256, seed=123, sample_steps=10, cfg_scale=5.0)
        assert params.prompt == "test prompt"
        assert params.width == 256
        assert params.height == 256
        assert params.seed == 123


class TestCallbacks:
    """Test callback functions."""

    @pytest.mark.parametrize(
        "setter",
        [
            "set_log_callback(lambda level, text: None)",
            "set_progress_callback(lambda step, steps, time: None)",
            "set_preview_callback(lambda step, frames, noisy: None)",
        ],
    )
    def test_callback_left_installed_at_exit(self, setter):
        # the static holding the callback was released after interpreter shutdown: SIGSEGV
        import subprocess
        import sys

        code = f"from inferna.sd import *; {setter}"
        assert subprocess.run([sys.executable, "-c", code], timeout=120).returncode == 0

    def test_set_log_callback(self):
        logs = []

        def callback(level, text):
            logs.append((level, text))

        # Idempotency: multiple register/unregister cycles should not raise
        # or leak native state. If the setter mishandled re-registration the
        # second iteration would crash.
        for _ in range(3):
            set_log_callback(callback)
            set_log_callback(None)
        # No SD operations ran, so no log events should have fired into the
        # callback -- catches accidental synchronous invocation during setup.
        assert logs == []

    def test_set_progress_callback(self):
        progress = []

        def callback(step, steps, time):
            progress.append((step, steps, time))

        for _ in range(3):
            set_progress_callback(callback)
            set_progress_callback(None)
        assert progress == []


# Integration tests that require a real model
@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason=f"Model not found at {MODEL_PATH}")
class TestSDContextIntegration:
    """Integration tests requiring a real model."""

    def test_context_creation(self, sd_ctx_factory):
        params = SDContextParams()
        params.model_path = MODEL_PATH
        params.n_threads = 4

        ctx = sd_ctx_factory(params)
        assert ctx.is_valid
        assert ctx.model_version == "SDXL"

    def test_generate_image(self, sd_ctx_factory):
        params = SDContextParams()
        params.model_path = MODEL_PATH
        params.n_threads = 4

        ctx = sd_ctx_factory(params)

        # SDXL Turbo specific settings
        images = ctx.generate(
            prompt="a simple test image",
            width=256,  # Smaller for faster testing
            height=256,
            seed=42,
            sample_steps=1,  # Minimum steps for speed
            cfg_scale=1.0,
        )

        assert len(images) == 1
        img = images[0]
        assert img.width == 256
        assert img.height == 256
        assert img.channels == 3

        # Verify we got actual image data
        arr = img.to_numpy()
        assert arr.shape == (256, 256, 3)
        assert arr.min() >= 0
        assert arr.max() <= 255
        # Image should have some variation (not all black or white)
        assert arr.std() > 5

    def test_deterministic_seed(self):
        """Test that same seed produces same image."""
        params = SDContextParams()
        params.model_path = MODEL_PATH
        params.n_threads = 4

        ctx = SDContext(params)

        # Generate twice with same seed
        images1 = ctx.generate(
            prompt="test",
            width=128,
            height=128,
            seed=42,
            sample_steps=1,
            cfg_scale=1.0,
        )

        images2 = ctx.generate(
            prompt="test",
            width=128,
            height=128,
            seed=42,
            sample_steps=1,
            cfg_scale=1.0,
        )

        arr1 = images1[0].to_numpy()
        arr2 = images2[0].to_numpy()

        # Should be identical with same seed
        assert np.array_equal(arr1, arr2)
        del ctx
        gc.collect()


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason=f"Model not found at {MODEL_PATH}")
class TestRuntimeControlNet:
    def test_failed_load_leaves_context_usable(self, sd_ctx_factory, tmp_path):
        params = SDContextParams()
        params.model_path = MODEL_PATH
        ctx = sd_ctx_factory(params)
        assert not ctx.has_control_net
        ctx.unload_control_net()  # no-op without one
        with pytest.raises(FileNotFoundError):
            ctx.load_control_net(str(tmp_path / "missing.safetensors"))
        not_controlnet = tmp_path / "x.safetensors"
        not_controlnet.write_bytes(b"\0" * 64)
        with pytest.raises(RuntimeError, match="Failed to load ControlNet"):
            ctx.load_control_net(str(not_controlnet))
        assert not ctx.has_control_net
        images = ctx.generate(prompt="a red square", width=256, height=256, seed=1, sample_steps=1, cfg_scale=1.0)
        assert images[0].width == 256

    @pytest.mark.skipif(
        not (CONTROLNET_PATH and os.path.exists(SD15_PATH)),
        reason=f"needs {SD15_PATH} and models/control_v11p_sd15_canny*",
    )
    def test_load_generate_unload(self, sd_ctx_factory):
        params = SDContextParams()
        params.model_path = SD15_PATH
        ctx = sd_ctx_factory(params)
        edges = np.zeros((256, 256, 3), dtype=np.uint8)
        edges[64:192, 64] = edges[64:192, 191] = edges[64, 64:192] = edges[191, 64:192] = 255
        control = SDImage.from_numpy(edges)

        def generate():
            image = ctx.generate(prompt="a box", width=256, height=256, seed=1, sample_steps=2, control_image=control)
            return image[0].to_numpy().astype(float)

        plain = generate()
        ctx.load_control_net(CONTROLNET_PATH)
        assert ctx.has_control_net
        guided = generate()
        # same seed: any difference comes from the ControlNet (measured mean 41/255)
        assert np.abs(guided - plain).mean() > 5
        ctx.load_control_net(CONTROLNET_PATH)  # replacing is allowed
        ctx.unload_control_net()
        assert not ctx.has_control_net
        # exact on Metal; other backends need not be bit-for-bit deterministic
        assert np.abs(generate() - plain).mean() < 1

    def test_busy_guard(self, sd_ctx_factory):
        params = SDContextParams()
        params.model_path = MODEL_PATH
        ctx = sd_ctx_factory(params)
        assert ctx._busy_lock.acquire(blocking=False)
        try:
            with pytest.raises(RuntimeError, match="another thread"):
                ctx.unload_control_net()
        finally:
            ctx._busy_lock.release()


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason=f"Model not found at {MODEL_PATH}")
class TestSDContextConcurrencyGuard:
    """Tests for the concurrent-use guard on SDContext.

    sd_ctx_t is not thread-safe under concurrent native calls. The
    guard catches actual contention via a non-blocking lock acquired
    around each native-touching public method (`generate`,
    `generate_with_params`, `generate_video`). A second concurrent
    caller hits the guard and raises a clear RuntimeError before any
    native code runs — so the test is safe even though
    multi-generation on the same context is a known segfault
    (TestSDContextIntegration::test_deterministic_seed is
    skipped for that reason).

    The test pattern: hold the busy-lock from the test thread to
    simulate "another thread is currently inside generate()", then
    invoke the real public method on a worker thread and assert it
    raises RuntimeError. The worker never reaches native code because
    `_try_acquire_busy()` rejects it first.
    """

    def _make_ctx(self, sd_ctx_factory) -> SDContext:
        params = SDContextParams()
        params.model_path = MODEL_PATH
        params.n_threads = 4
        return sd_ctx_factory(params)

    def test_concurrent_generate_raises(self, sd_ctx_factory):
        """A worker thread calling generate() while the busy-lock is
        already held must raise RuntimeError without entering native
        code."""
        import threading

        ctx = self._make_ctx(sd_ctx_factory)
        # Simulate "thread A is currently inside generate()" by holding
        # the lock from the test thread.
        assert ctx._busy_lock.acquire(blocking=False) is True
        try:
            errors: list[Exception] = []

            def worker():
                try:
                    ctx.generate(
                        prompt="x",
                        width=64,
                        height=64,
                        seed=0,
                        sample_steps=1,
                        cfg_scale=1.0,
                    )
                except RuntimeError as e:
                    errors.append(e)

            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=10)

            assert not t.is_alive(), "worker did not return — guard may be missing"
            assert len(errors) == 1, f"Expected concurrent generate() to raise, got: {errors}"
            msg = str(errors[0])
            assert "another thread" in msg
            assert "not thread-safe" in msg
        finally:
            ctx._busy_lock.release()

    def test_concurrent_generate_with_params_raises(self, sd_ctx_factory):
        """Same as above but exercises the lower-level
        generate_with_params() entry point directly."""
        import threading

        ctx = self._make_ctx(sd_ctx_factory)
        gen_params = SDImageGenParams(
            prompt="x",
            negative_prompt="",
            width=64,
            height=64,
            seed=0,
            batch_count=1,
            sample_steps=1,
            cfg_scale=1.0,
            sample_method=ctx.get_default_sample_method(),
            scheduler=ctx.get_default_scheduler(),
        )

        assert ctx._busy_lock.acquire(blocking=False) is True
        try:
            errors: list[Exception] = []

            def worker():
                try:
                    ctx.generate_with_params(gen_params)
                except RuntimeError as e:
                    errors.append(e)

            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=10)

            assert not t.is_alive(), "worker did not return — guard may be missing"
            assert len(errors) == 1, f"Expected concurrent generate_with_params() to raise, got: {errors}"
            assert "another thread" in str(errors[0])
        finally:
            ctx._busy_lock.release()

    def test_close_raises_while_busy(self, sd_ctx_factory):
        # close() during generate() on another thread would free the model under it
        ctx = self._make_ctx(sd_ctx_factory)
        assert ctx._busy_lock.acquire(blocking=False)
        try:
            with pytest.raises(RuntimeError, match="another thread"):
                ctx.close()
            assert ctx.is_valid
        finally:
            ctx._busy_lock.release()
        ctx.close()
        assert not ctx.is_valid

    def test_lock_release_allows_subsequent_acquire(self, sd_ctx_factory):
        """Sanity check: after releasing the busy-lock,
        `_try_acquire_busy()` succeeds again so a normal call would
        proceed. We don't actually call generate() to avoid the
        unrelated multi-generation segfault."""
        ctx = self._make_ctx(sd_ctx_factory)

        assert ctx._busy_lock.acquire(blocking=False) is True
        ctx._busy_lock.release()

        # Should not raise
        ctx._try_acquire_busy()
        ctx._busy_lock.release()


class TestSDImageExtended:
    """Extended SDImage tests."""

    def test_grayscale_image(self):
        """Test creating a grayscale (1 channel) image."""
        arr = np.zeros((64, 64, 1), dtype=np.uint8)
        arr[10:20, 10:20] = 128

        img = SDImage.from_numpy(arr)
        assert img.width == 64
        assert img.height == 64
        assert img.channels == 1

        arr2 = img.to_numpy()
        assert arr2.shape == (64, 64, 1)
        assert arr2[15, 15, 0] == 128

    def test_rgba_image(self):
        """Test creating an RGBA (4 channel) image."""
        arr = np.zeros((64, 64, 4), dtype=np.uint8)
        arr[10:20, 10:20] = [255, 128, 64, 255]

        img = SDImage.from_numpy(arr)
        assert img.width == 64
        assert img.height == 64
        assert img.channels == 4

        arr2 = img.to_numpy()
        assert arr2.shape == (64, 64, 4)
        assert np.all(arr2[15, 15] == [255, 128, 64, 255])

    def test_large_image(self):
        """Test creating a larger image."""
        arr = np.random.randint(0, 256, (1024, 1024, 3), dtype=np.uint8)

        img = SDImage.from_numpy(arr)
        assert img.width == 1024
        assert img.height == 1024
        assert img.channels == 3

        arr2 = img.to_numpy()
        assert np.array_equal(arr, arr2)

    def test_non_square_image(self):
        """Test creating non-square images."""
        arr = np.random.randint(0, 256, (256, 512, 3), dtype=np.uint8)

        img = SDImage.from_numpy(arr)
        assert img.width == 512
        assert img.height == 256

        arr2 = img.to_numpy()
        assert arr2.shape == (256, 512, 3)


class TestSDContextParamsExtended:
    """Extended SDContextParams tests."""

    def test_vae_path(self):
        params = SDContextParams()
        params.vae_path = "/path/to/vae.safetensors"
        assert params.vae_path == "/path/to/vae.safetensors"

    def test_clip_l_path(self):
        params = SDContextParams()
        params.clip_l_path = "/path/to/clip_l.safetensors"
        assert params.clip_l_path == "/path/to/clip_l.safetensors"

    def test_clip_g_path(self):
        params = SDContextParams()
        params.clip_g_path = "/path/to/clip_g.safetensors"
        assert params.clip_g_path == "/path/to/clip_g.safetensors"

    def test_t5xxl_path(self):
        params = SDContextParams()
        params.t5xxl_path = "/path/to/t5xxl.safetensors"
        assert params.t5xxl_path == "/path/to/t5xxl.safetensors"

    def test_max_vram_is_string_spec(self):
        # Upstream changed max_vram from a float GiB budget to a string spec.
        params = SDContextParams()
        params.max_vram = "8"
        assert params.max_vram == "8"

    def test_disable_prefetch(self):
        params = SDContextParams()
        assert params.disable_prefetch is False
        params.disable_prefetch = True
        assert params.disable_prefetch is True

    def test_disable_segmented_compute(self):
        params = SDContextParams()
        assert params.disable_segmented_compute is False
        params.disable_segmented_compute = True
        assert params.disable_segmented_compute is True

    def test_auto_fit_defaults_on(self):
        params = SDContextParams()
        assert params.auto_fit is True  # upstream default since master-845 (#1942)
        params.auto_fit = False
        assert params.auto_fit is False

    def test_scale_overrides_default_to_model(self):
        params = SDContextParams()
        assert params.linear_scale == 0.0
        assert params.attn_scale == 0.0
        params.linear_scale = 0.5
        params.attn_scale = 2.0
        assert params.linear_scale == 0.5
        assert params.attn_scale == 2.0

    def test_tokenizer(self):
        params = SDContextParams()
        assert params.tokenizer is None
        params.tokenizer = "main=tok.json,clip-l=clip.json"
        assert params.tokenizer == "main=tok.json,clip-l=clip.json"
        params.tokenizer = None
        assert params.tokenizer is None

    def test_diffusion_flash_attn(self):
        params = SDContextParams()
        params.diffusion_flash_attn = True
        assert params.diffusion_flash_attn is True

    def test_rng_type(self):
        params = SDContextParams()
        params.rng_type = RngType.CUDA
        assert params.rng_type == RngType.CUDA

    def test_diffusion_model_path(self):
        params = SDContextParams()
        params.diffusion_model_path = "/path/to/diffusion.safetensors"
        assert params.diffusion_model_path == "/path/to/diffusion.safetensors"

    def test_apply_cpu_offload_translates_to_backend_specs(self):
        # The dedicated offload fields were removed upstream; offloading is now
        # expressed via backend-assignment strings.
        params = SDContextParams()
        params.apply_cpu_offload(
            offload_params=True,
            clip_on_cpu=True,
            vae_on_cpu=True,
            control_net_on_cpu=True,
        )
        assert params.params_backend == "*=cpu"
        backend_parts = set(params.backend.split(","))
        assert backend_parts == {"te=cpu", "vae=cpu", "controlnet=cpu"}

    def test_apply_cpu_offload_noop_when_all_false(self):
        params = SDContextParams()
        params.apply_cpu_offload()
        assert params.backend is None
        assert params.params_backend is None

    def test_clip_vision_path(self):
        params = SDContextParams()
        params.clip_vision_path = "/path/to/clip_vision.safetensors"
        assert params.clip_vision_path == "/path/to/clip_vision.safetensors"

    def test_llm_path(self):
        params = SDContextParams()
        params.llm_path = "/path/to/qwen.gguf"
        assert params.llm_path == "/path/to/qwen.gguf"

    def test_llm_vision_path(self):
        params = SDContextParams()
        params.llm_vision_path = "/path/to/qwen_vision.gguf"
        assert params.llm_vision_path == "/path/to/qwen_vision.gguf"

    def test_taesd_path(self):
        params = SDContextParams()
        params.taesd_path = "/path/to/taesd.safetensors"
        assert params.taesd_path == "/path/to/taesd.safetensors"

    def test_control_net_path(self):
        params = SDContextParams()
        params.control_net_path = "/path/to/controlnet.gguf"
        assert params.control_net_path == "/path/to/controlnet.gguf"

    def test_photo_maker_path(self):
        params = SDContextParams()
        params.photo_maker_path = "/path/to/photomaker.bin"
        assert params.photo_maker_path == "/path/to/photomaker.bin"

    def test_tensor_type_rules(self):
        params = SDContextParams()
        params.tensor_type_rules = "^vae\\.=f16,model\\.=q8_0"
        assert params.tensor_type_rules == "^vae\\.=f16,model\\.=q8_0"

    def test_sampler_rng_type(self):
        params = SDContextParams()
        params.sampler_rng_type = RngType.CPU
        assert params.sampler_rng_type == RngType.CPU

    def test_prediction(self):
        params = SDContextParams()
        params.prediction = Prediction.V
        assert params.prediction == Prediction.V

    def test_lora_apply_mode(self):
        params = SDContextParams()
        params.lora_apply_mode = LoraApplyMode.IMMEDIATELY
        assert params.lora_apply_mode == LoraApplyMode.IMMEDIATELY

    def test_apply_cpu_offload_clip_only(self):
        params = SDContextParams()
        params.apply_cpu_offload(clip_on_cpu=True)
        assert params.backend == "te=cpu"
        assert params.params_backend is None

    def test_diffusion_conv_direct(self):
        params = SDContextParams()
        params.diffusion_conv_direct = True
        assert params.diffusion_conv_direct is True

    def test_vae_conv_direct(self):
        params = SDContextParams()
        params.vae_conv_direct = True
        assert params.vae_conv_direct is True

    def test_tae_preview_only(self):
        params = SDContextParams()
        params.tae_preview_only = True
        assert params.tae_preview_only is True

    def test_flow_shift(self):
        params = SDSampleParams()
        params.flow_shift = 1.5
        assert abs(params.flow_shift - 1.5) < 0.001

    def test_circular_x(self):
        # circular_x/circular_y moved from the context params into the
        # image-generation params upstream (stable-diffusion.cpp master-775).
        params = SDImageGenParams()
        params.circular_x = True
        assert params.circular_x is True

    def test_circular_y(self):
        params = SDImageGenParams()
        params.circular_y = True
        assert params.circular_y is True

    def test_qwen_image_layers(self):
        params = SDImageGenParams()
        params.qwen_image_layers = 4
        assert params.qwen_image_layers == 4


class TestSDSampleParamsExtended:
    """Extended SDSampleParams tests."""

    def test_sample_steps(self):
        params = SDSampleParams()
        params.sample_steps = 25
        assert params.sample_steps == 25

    def test_eta(self):
        params = SDSampleParams()
        params.eta = 0.5
        assert abs(params.eta - 0.5) < 0.001

    def test_cfg_scale_range(self):
        """Test various CFG scale values."""
        params = SDSampleParams()
        # Low CFG
        params.cfg_scale = 1.0
        assert abs(params.cfg_scale - 1.0) < 0.001
        # High CFG
        params.cfg_scale = 15.0
        assert abs(params.cfg_scale - 15.0) < 0.001

    def test_sample_method_all(self):
        """Test setting different sample methods."""
        params = SDSampleParams()
        for method in [SampleMethod.EULER, SampleMethod.EULER_A, SampleMethod.DPM2]:
            params.sample_method = method
            assert params.sample_method == method

    def test_scheduler_all(self):
        """Test setting different schedulers."""
        params = SDSampleParams()
        for sched in [Scheduler.DISCRETE, Scheduler.KARRAS, Scheduler.EXPONENTIAL]:
            params.scheduler = sched
            assert params.scheduler == sched

    def test_slg_scale(self):
        params = SDSampleParams()
        params.slg_scale = 2.5
        assert abs(params.slg_scale - 2.5) < 0.001

    def test_slg_layer_start(self):
        params = SDSampleParams()
        params.slg_layer_start = 0.01
        assert abs(params.slg_layer_start - 0.01) < 0.001

    def test_slg_layer_end(self):
        params = SDSampleParams()
        params.slg_layer_end = 0.2
        assert abs(params.slg_layer_end - 0.2) < 0.001

    def test_img_cfg_scale(self):
        params = SDSampleParams()
        params.img_cfg_scale = 1.5
        assert abs(params.img_cfg_scale - 1.5) < 0.001

    def test_distilled_guidance(self):
        params = SDSampleParams()
        params.distilled_guidance = 3.5
        assert abs(params.distilled_guidance - 3.5) < 0.001

    def test_shifted_timestep(self):
        params = SDSampleParams()
        params.shifted_timestep = 100
        assert params.shifted_timestep == 100


class TestSDImageGenParamsExtended:
    """Extended SDImageGenParams tests."""

    def test_negative_prompt(self):
        params = SDImageGenParams()
        params.negative_prompt = "blurry, ugly"
        assert params.negative_prompt == "blurry, ugly"

    def test_batch_count(self):
        params = SDImageGenParams()
        params.batch_count = 4
        assert params.batch_count == 4

    def test_strength(self):
        params = SDImageGenParams()
        params.strength = 0.75
        assert abs(params.strength - 0.75) < 0.001

    def test_clip_skip(self):
        params = SDImageGenParams()
        params.clip_skip = 2
        assert params.clip_skip == 2

    def test_set_init_image(self):
        """Test setting init image."""
        params = SDImageGenParams()
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        img = SDImage.from_numpy(arr)
        params.set_init_image(img)
        # Re-setting should replace, not leak or corrupt the struct.
        params.set_init_image(img)
        # The params object should still be readable after the setter ran;
        # a corrupted Cython struct would crash on attribute access.
        assert params.sample_params is not None

    def test_set_control_image(self):
        """Test setting control image."""
        params = SDImageGenParams()
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        img = SDImage.from_numpy(arr)
        params.set_control_image(img, strength=0.8)
        # set_control_image also stores the strength, which is readable.
        assert abs(params.control_strength - 0.8) < 1e-6

    def test_sample_params(self):
        """Test accessing sample_params."""
        params = SDImageGenParams()
        sample_params = params.sample_params
        assert sample_params is not None
        # Verify we can modify sample params through gen params
        sample_params.sample_steps = 30
        assert params.sample_params.sample_steps == 30

    def test_control_strength(self):
        params = SDImageGenParams()
        params.control_strength = 0.9
        assert abs(params.control_strength - 0.9) < 0.001

    def test_vae_tiling_enabled(self):
        params = SDImageGenParams()
        params.vae_tiling_enabled = True
        assert params.vae_tiling_enabled is True

    def test_vae_tile_size(self):
        params = SDImageGenParams()
        params.vae_tile_size = (256, 256)
        assert params.vae_tile_size == (256, 256)

    def test_vae_tile_overlap(self):
        params = SDImageGenParams()
        params.vae_tile_overlap = 0.25
        assert abs(params.vae_tile_overlap - 0.25) < 0.001

    def test_easycache_enabled(self):
        params = SDImageGenParams()
        params.easycache_enabled = True
        assert params.easycache_enabled is True

    def test_easycache_threshold(self):
        params = SDImageGenParams()
        params.easycache_threshold = 0.15
        assert abs(params.easycache_threshold - 0.15) < 0.001

    def test_easycache_range(self):
        params = SDImageGenParams()
        params.easycache_range = (0.1, 0.9)
        start, end = params.easycache_range
        assert abs(start - 0.1) < 0.001
        assert abs(end - 0.9) < 0.001

    def test_auto_resize_ref_image(self):
        params = SDImageGenParams()
        params.auto_resize_ref_image = True
        assert params.auto_resize_ref_image is True

    def test_ref_image_args_defaults(self):
        params = SDImageGenParams()
        assert params.ref_image_args == ""
        assert params.auto_resize_ref_image is True
        assert params.increase_ref_index is False

    def test_ref_image_args_passthrough(self):
        params = SDImageGenParams()
        params.ref_image_args = "preset=flux_kontext,vlm_max_size=512"
        assert params.ref_image_args == "preset=flux_kontext,vlm_max_size=512"

    def test_supports_ref_image_args_flag(self):
        """The binding compiles against either shape of the upstream struct.

        sd.cpp master-800 replaced the two booleans with the ref_image_args
        string. The pin has to straddle that boundary (see stable_diffusion_cpp in
        scripts/versions.toml), so the binding detects which the header provides
        and reports it here. The Python API is the same either way; on an older
        pin, keys other than the two booleans round-trip but are not forwarded.
        """
        from inferna.sd import SUPPORTS_REF_IMAGE_ARGS

        assert isinstance(SUPPORTS_REF_IMAGE_ARGS, bool)

        # Whichever branch was compiled, all three properties must work.
        params = SDImageGenParams()
        params.ref_image_args = "preset=qwen"
        params.auto_resize_ref_image = False
        params.increase_ref_index = True
        assert params.ref_image_args == "preset=qwen"
        assert params.auto_resize_ref_image is False
        assert params.increase_ref_index is True

    def test_ref_image_bool_flags_are_independent(self):
        """The legacy booleans compose into ref_image_args without clobbering it.

        Upstream sd.cpp replaced auto_resize_ref_image/increase_ref_index with
        the ref_image_args key=value string, so the booleans must survive
        round-tripping and must not overwrite caller-supplied args.
        """
        params = SDImageGenParams()
        params.ref_image_args = "preset=qwen"

        params.auto_resize_ref_image = False
        params.increase_ref_index = True
        assert params.ref_image_args == "preset=qwen"
        assert params.auto_resize_ref_image is False
        assert params.increase_ref_index is True

        params.auto_resize_ref_image = True
        params.increase_ref_index = False
        assert params.ref_image_args == "preset=qwen"
        assert params.auto_resize_ref_image is True
        assert params.increase_ref_index is False

    def test_hires_defaults(self):
        params = SDImageGenParams()
        assert params.hires_enabled is False
        assert params.hires_upscaler == HiresUpscaler.LATENT
        assert abs(params.hires_scale - 2.0) < 1e-6
        assert params.hires_target_size == (0, 0)
        assert params.hires_steps == 0
        assert abs(params.hires_denoising_strength - 0.7) < 1e-6
        assert params.hires_tile_size == 128
        assert params.hires_model_path is None

    def test_hires_setters(self):
        params = SDImageGenParams()
        params.hires_enabled = True
        params.hires_upscaler = HiresUpscaler.LANCZOS
        params.hires_scale = 1.5
        params.hires_target_size = (1024, 768)
        params.hires_steps = 15
        params.hires_denoising_strength = 0.55
        params.hires_tile_size = 256
        params.hires_model_path = "/tmp/upscaler.gguf"
        assert params.hires_enabled is True
        assert params.hires_upscaler == HiresUpscaler.LANCZOS
        assert abs(params.hires_scale - 1.5) < 1e-6
        assert params.hires_target_size == (1024, 768)
        assert params.hires_steps == 15
        assert abs(params.hires_denoising_strength - 0.55) < 1e-6
        assert params.hires_tile_size == 256
        assert params.hires_model_path == "/tmp/upscaler.gguf"
        # clearing the path
        params.hires_model_path = None
        assert params.hires_model_path is None

    def test_hires_set_hires_fix(self):
        params = SDImageGenParams()
        params.set_hires_fix(
            enabled=True,
            upscaler=HiresUpscaler.LATENT_BICUBIC,
            scale=1.75,
            target_width=512,
            target_height=512,
            steps=10,
            denoising_strength=0.6,
            tile_size=192,
        )
        assert params.hires_enabled is True
        assert params.hires_upscaler == HiresUpscaler.LATENT_BICUBIC
        assert abs(params.hires_scale - 1.75) < 1e-6
        assert params.hires_target_size == (512, 512)
        assert params.hires_steps == 10
        assert abs(params.hires_denoising_strength - 0.6) < 1e-6
        assert params.hires_tile_size == 192

    def test_hires_upscaler_enum_values(self):
        # The enum must mirror the C-side ordering exactly: NONE first, then
        # LATENT, ..., MODEL last. Drift here means the C struct field will
        # be set to the wrong upscaler.
        assert HiresUpscaler.NONE == 0
        assert HiresUpscaler.LATENT == 1
        assert HiresUpscaler.MODEL == 9

    def test_set_mask_image(self):
        """Test setting mask image for inpainting."""
        params = SDImageGenParams()
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[20:40, 20:40] = 255  # White area = inpaint region
        mask = SDImage.from_numpy(arr)
        params.set_mask_image(mask)
        # Re-setting should replace, not leak or corrupt the struct.
        params.set_mask_image(mask)
        # The params object should still be readable after the setter ran.
        assert params.sample_params is not None


class TestCannyPreprocess:
    """Test Canny edge detection preprocessing."""

    def test_canny_basic(self):
        """Test basic Canny preprocessing on an image."""
        # Create a simple image with edges
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[10:30, 10:30] = 255  # White square on black background

        img = SDImage.from_numpy(arr)

        # Apply Canny preprocessing (modifies in place)
        result = canny_preprocess(img)
        assert result is True

        # The image should now contain edge data
        arr2 = img.to_numpy()
        assert arr2.shape == (64, 64, 3)

    def test_canny_thresholds(self):
        """Test Canny with custom thresholds."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[20:40, 20:40] = 128

        img = SDImage.from_numpy(arr)

        result = canny_preprocess(img, high_threshold=0.9, low_threshold=0.2, weak=0.3, strong=1.0)
        assert result is True

    def test_canny_inverse(self):
        """Test Canny with inverse option."""
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)

        img = SDImage.from_numpy(arr)
        result = canny_preprocess(img, inverse=True)
        assert result is True


class TestPreviewCallback:
    """Test preview callback functionality."""

    def test_set_preview_callback(self):
        """Test setting a preview callback."""
        previews = []

        def callback(step, frames, is_noisy):
            previews.append({"step": step, "frame_count": len(frames), "is_noisy": is_noisy})

        # Idempotent register/unregister cycles should not raise.
        for _ in range(3):
            set_preview_callback(callback)
            set_preview_callback(None)
        # No SD operations ran, so no preview events should have fired.
        assert previews == []

    def test_preview_callback_frame_data_survives_callback_return(self):
        """Frames retained by a preview callback must keep their original pixel
        data after the native callback returns.

        Regression: the C trampoline previously wrapped each sd_image_t with
        owns=false, retaining a raw pointer into the sd.cpp-owned buffer that
        gets reused on the next sampling step. Any frame the Python callback
        stashed past the callback's return read freed/poisoned memory.
        """
        from inferna._native import sd as _n

        FILL = 0x5A
        W, H, C = 4, 4, 3
        stashed: list = []

        def cb(step, frames, is_noisy):
            # Stash the wrappers — the bug surfaces when these are accessed
            # *after* the callback returns and the underlying buffer has been
            # reused or freed.
            stashed.extend(frames)

        try:
            set_preview_callback(cb)
            _n._test_invoke_preview_cb(W, H, C, FILL)
        finally:
            set_preview_callback(None)

        assert len(stashed) == 1
        arr = stashed[0].to_numpy()
        assert arr.shape == (H, W, C)
        # Every pixel should equal FILL. On the buggy code the underlying
        # buffer has been overwritten with ~FILL and freed, so this read is
        # UB — typically yielding ~FILL or arbitrary garbage.
        assert (arr == FILL).all(), (
            f"preview frame data was clobbered after callback return: "
            f"expected all bytes == {FILL:#x}, got {arr.flatten()[:8]!r}"
        )

    def test_clear_preview_callback(self):
        """Test clearing the preview callback."""
        # Clearing with None is valid even without a prior set.
        set_preview_callback(None)
        # Repeatable clear is a no-op; should not raise.
        set_preview_callback(None)
        # Establish the followup set/clear cycle still works after the
        # idempotent clear.
        set_preview_callback(lambda *a, **kw: None)
        set_preview_callback(None)
        # The setter should still be callable after all those cycles.
        assert callable(set_preview_callback)


class TestEnumsExtended:
    """Extended enum tests."""

    def test_prediction_enum(self):
        """Test Prediction enum values."""
        assert Prediction.EPS.value == 0
        assert len(list(Prediction)) >= 6  # Includes SEFI_FLOW / MINIT2I_FLOW
        # Verify key prediction types exist
        assert hasattr(Prediction, "EPS")
        assert hasattr(Prediction, "V")
        assert hasattr(Prediction, "FLUX_FLOW")
        assert hasattr(Prediction, "SEFI_FLOW")
        assert hasattr(Prediction, "MINIT2I_FLOW")
        assert hasattr(Prediction, "SENSENOVA_U1_FLOW")

    def test_log_level_enum(self):
        """Test LogLevel enum values."""
        assert LogLevel.DEBUG.value == 0
        assert LogLevel.VERBOSE.value == 1
        assert LogLevel.INFO.value == 2
        assert LogLevel.WARN.value == 3
        assert LogLevel.ERROR.value == 4

    def test_preview_mode_enum(self):
        """Test PreviewMode enum values."""
        assert PreviewMode.NONE.value == 0
        assert len(list(PreviewMode)) >= 3

    def test_lora_apply_mode_enum(self):
        """Test LoraApplyMode enum values."""
        assert LoraApplyMode.AUTO.value == 0
        assert len(list(LoraApplyMode)) >= 2

    def test_all_sample_methods(self):
        """Test all sample method names."""
        methods = [
            SampleMethod.EULER,
            SampleMethod.EULER_A,
            SampleMethod.HEUN,
            SampleMethod.DPM2,
            SampleMethod.DPMPP2S_A,
            SampleMethod.DPMPP2M,
            SampleMethod.DPMPP2Mv2,
            SampleMethod.IPNDM,
            SampleMethod.IPNDM_V,
            SampleMethod.LCM,
            SampleMethod.DDIM_TRAILING,
            SampleMethod.TCD,
        ]
        for m in methods:
            name = sample_method_name(m)
            assert isinstance(name, str)
            assert len(name) > 0

    def test_all_schedulers(self):
        """Test all scheduler names."""
        schedulers = [
            Scheduler.DISCRETE,
            Scheduler.KARRAS,
            Scheduler.EXPONENTIAL,
            Scheduler.AYS,
            Scheduler.GITS,
            Scheduler.SGM_UNIFORM,
            Scheduler.SIMPLE,
            Scheduler.SMOOTHSTEP,
            Scheduler.LCM,
        ]
        for s in schedulers:
            name = scheduler_name(s)
            assert isinstance(name, str)
            assert len(name) > 0

    def test_all_sd_types(self):
        """Test all SDType names."""
        types = [
            SDType.F32,
            SDType.F16,
            SDType.Q4_0,
            SDType.Q4_1,
            SDType.Q5_0,
            SDType.Q5_1,
            SDType.Q8_0,
            SDType.Q8_1,
            SDType.Q2_K,
            SDType.Q3_K,
            SDType.Q4_K,
            SDType.Q5_K,
            SDType.Q6_K,
            SDType.Q8_K,
            SDType.BF16,
        ]
        for t in types:
            name = type_name(t)
            assert isinstance(name, str)
            assert len(name) > 0


class TestUpscaler:
    """Test Upscaler class (unit tests without model)."""

    def test_upscaler_import(self):
        """Test that Upscaler can be imported."""
        assert Upscaler is not None

    def test_upscaler_invalid_model(self):
        """Test that Upscaler raises error for invalid model path."""
        with pytest.raises(FileNotFoundError):
            Upscaler("/nonexistent/model.bin")


class TestConvertModel:
    """Test model conversion function (unit tests)."""

    def test_convert_model_import(self):
        """Test that convert_model can be imported."""
        assert convert_model is not None

    def test_convert_model_invalid_input(self):
        """Test that convert_model raises error for invalid input."""
        with pytest.raises(Exception):
            convert_model(
                input_path="/nonexistent/model.safetensors", output_path="/tmp/output.gguf", output_type=SDType.F16
            )


VAE_PATH = "models/ae.safetensors"


class TestConvertComponents:
    def test_needs_an_input(self, tmp_path):
        with pytest.raises(ValueError, match="at least one input"):
            convert_model(output_path=str(tmp_path / "o.gguf"))

    def test_missing_component_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            convert_model(vae_path=str(tmp_path / "missing.safetensors"), output_path=str(tmp_path / "o.gguf"))

    @pytest.mark.skipif(not os.path.exists(VAE_PATH), reason=f"VAE not found at {VAE_PATH}")
    @pytest.mark.parametrize("kw", ["input_path", "vae_path"])
    def test_convert_without_rules(self, tmp_path, kw):
        # tensor_type_rules=None used to reach sd.cpp as a null C string and segfault
        out = tmp_path / "o.gguf"
        convert_model(**{kw: VAE_PATH}, output_path=str(out), output_type=SDType.Q8_0, n_threads=4)
        assert out.read_bytes()[:4] == b"GGUF"


def _imatrix_bytes(entries, n_entries=None):
    import struct

    out = struct.pack("<i", len(entries) if n_entries is None else n_entries)
    for name, name_len, nval, values in entries:
        out += (
            struct.pack("<i", name_len) + name + struct.pack("<ii", 1, nval) + struct.pack(f"<{len(values)}f", *values)
        )
    return out + struct.pack("<i", 1)


class TestCliSamplerParsing:
    @pytest.mark.parametrize(
        "sampler,scheduler,expected",
        [
            ("euler_a", "karras", (SampleMethod.EULER_A, Scheduler.KARRAS)),
            ("DPMPP2M", "SGM_UNIFORM", (SampleMethod.DPMPP2M, Scheduler.SGM_UNIFORM)),
            ("dpm++2m", "sgm_uniform", (SampleMethod.DPMPP2M, Scheduler.SGM_UNIFORM)),
            ("dpm++2m_sde", "beta", (SampleMethod.DPMPP2M_SDE, Scheduler.BETA)),
            (None, None, (None, None)),
        ],
    )
    def test_member_and_upstream_names(self, sampler, scheduler, expected):
        import argparse

        from inferna.sd.__main__ import parse_sampler_scheduler

        assert parse_sampler_scheduler(argparse.Namespace(sampler=sampler, scheduler=scheduler)) == expected

    def test_unknown_exits_and_lists_upstream_names(self, capsys):
        import argparse

        from inferna.sd.__main__ import parse_sampler_scheduler

        with pytest.raises(SystemExit):
            parse_sampler_scheduler(argparse.Namespace(sampler="bogus", scheduler=None))
        out = capsys.readouterr()
        assert "Unknown sampler: bogus" in out.err
        assert "dpm++2m" in out.out


class TestADetailer:
    def test_missing_detector_raises(self, tmp_path):
        from inferna.sd import ADetailer

        with pytest.raises(FileNotFoundError):
            ADetailer(str(tmp_path / "face_yolov8n.safetensors"))

    @pytest.mark.skipif(not os.path.exists(VAE_PATH), reason=f"{VAE_PATH} not found")
    def test_non_detector_raises(self):
        from inferna.sd import ADetailer

        with pytest.raises(RuntimeError, match="Failed to load ADetailer detector"):
            ADetailer(VAE_PATH)

    @pytest.mark.skipif(
        not (os.path.exists(DETECTOR_PATH) and os.path.exists(MODEL_PATH)),
        reason=f"needs {DETECTOR_PATH} and {MODEL_PATH}",
    )
    def test_detail(self, sd_ctx_factory):
        from inferna.sd import ADetailer

        params = SDContextParams()
        params.model_path = MODEL_PATH
        ctx = sd_ctx_factory(params)
        portrait = ctx.generate(
            prompt="close-up photo of a person's face", width=512, height=512, seed=3, sample_steps=1, cfg_scale=1.0
        )[0]
        gen = SDImageGenParams()
        gen.prompt = "detailed face"
        with ADetailer(DETECTOR_PATH) as ad:
            out = ad.detail(
                ctx,
                portrait,
                gen,
                extra_args={"steps": 1, "cfg_scale": 1.0, "inpaint_width": 512, "inpaint_height": 512},
            )
        assert (out.width, out.height) == (portrait.width, portrait.height)

    def test_extra_args_formatting(self):
        from inferna.sd.stable_diffusion import _ad_args

        assert _ad_args(None) is None
        assert _ad_args("confidence=0.3") == "confidence=0.3"
        assert _ad_args({"confidence": 0.3, "merge_masks": True, "sort_by": "area"}) == (
            "confidence=0.3,merge_masks=true,sort_by=area"
        )


class TestImatrixFile:
    @pytest.mark.parametrize(
        "data,why",
        [
            (_imatrix_bytes([], n_entries=0), "n_entries"),
            (_imatrix_bytes([(b"w", -1, 1, [1.0])]), "name length"),
            (_imatrix_bytes([(b"w", 1, 1 << 30, [1.0])]), "values"),
            (_imatrix_bytes([(b"w", 1, 1, [1.0])], n_entries=2), "truncated"),
        ],
    )
    def test_malformed_file_raises(self, tmp_path, data, why):
        path = tmp_path / "im.dat"
        path.write_bytes(data)
        with pytest.raises(ValueError, match=why):
            load_imatrix(str(path))

    def test_save_to_unwritable_path_raises(self, tmp_path):
        with pytest.raises(OSError):
            save_imatrix(str(tmp_path / "missing-dir" / "im.dat"))


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason=f"Model not found at {MODEL_PATH}")
class TestImatrixCollection:
    def test_collect_save_load(self, sd_ctx_factory, tmp_path):
        params = SDContextParams()
        params.model_path = MODEL_PATH
        ctx = sd_ctx_factory(params)
        enable_imatrix_collection()
        try:
            ctx.generate(prompt="a red square", width=256, height=256, seed=1, sample_steps=1, cfg_scale=1.0)
        finally:
            disable_imatrix_collection()
        path = tmp_path / "im.dat"
        save_imatrix(str(path))
        assert path.stat().st_size > 1000
        load_imatrix(str(path))


class TestConvenienceFunctions:
    """Test convenience functions (unit tests without model)."""

    def test_text_to_image_import(self):
        """Test that text_to_image can be imported."""
        assert text_to_image is not None

    def test_text_to_images_import(self):
        """Test that text_to_images can be imported."""
        assert text_to_images is not None

    def test_image_to_image_import(self):
        """Test that image_to_image can be imported."""
        assert image_to_image is not None

    def test_text_to_image_invalid_model(self):
        """Test that text_to_image raises error for invalid model."""
        with pytest.raises(FileNotFoundError):
            text_to_image(model_path="/nonexistent/model.safetensors", prompt="test")

    def test_text_to_images_invalid_model(self):
        """Test that text_to_images raises error for invalid model."""
        with pytest.raises(FileNotFoundError):
            text_to_images(model_path="/nonexistent/model.safetensors", prompt="test")

    def test_image_to_image_invalid_model(self):
        """Test that image_to_image raises error for invalid model."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        init_img = SDImage.from_numpy(arr)

        with pytest.raises(FileNotFoundError):
            image_to_image(model_path="/nonexistent/model.safetensors", init_image=init_img, prompt="test")


# Integration tests for convenience functions
@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason=f"Model not found at {MODEL_PATH}")
class TestConvenienceFunctionsIntegration:
    """Integration tests for convenience functions."""

    def test_text_to_image(self):
        """Test text_to_image returns a single SDImage."""
        image = text_to_image(
            model_path=MODEL_PATH,
            prompt="a simple test",
            width=256,
            height=256,
            seed=42,
            sample_steps=1,
            cfg_scale=1.0,
            n_threads=4,
        )

        assert isinstance(image, SDImage)
        assert image.width == 256
        assert image.height == 256

    def test_text_to_images(self):
        """Test text_to_images returns a list of SDImage variants."""
        images = text_to_images(
            model_path=MODEL_PATH,
            prompt="a simple test",
            width=256,
            height=256,
            seed=42,
            batch_count=2,
            sample_steps=1,
            cfg_scale=1.0,
            n_threads=4,
        )

        assert isinstance(images, list)
        assert len(images) == 2
        assert all(isinstance(img, SDImage) for img in images)
        assert all(img.width == 256 and img.height == 256 for img in images)

    @pytest.mark.skip(reason="image_to_image after text_to_image in same session causes segfault - needs investigation")
    def test_image_to_image(self):
        """Test image_to_image convenience function."""
        # Create an init image
        arr = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        init_img = SDImage.from_numpy(arr)

        images = image_to_image(
            model_path=MODEL_PATH,
            init_image=init_img,
            prompt="a simple test",
            strength=0.5,
            seed=42,
            sample_steps=1,
            cfg_scale=1.0,
            n_threads=4,
        )

        assert len(images) == 1
        assert images[0].width == 256
        assert images[0].height == 256
