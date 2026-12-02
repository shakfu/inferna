"""
Python-side wrapper around the nanobind ``inferna._native.sd`` bindings.

The native module exposes raw bindings only. This module adds:
  - IntEnum classes for the C enum types
  - SDImage helpers: PPM/BMP I/O, PIL/numpy round-tripping, ``save()`` dispatcher
  - ``SDContext.generate(...)`` convenience method (the verbose kwargs version)
  - ``text_to_image`` / ``text_to_images`` / ``image_to_image`` helpers
  - ``convert_model`` Python wrapper (validates input, raises FileNotFoundError)
  - ``set_init_image`` / ``set_mask_image`` / ``set_control_image`` /
    ``set_ref_images`` / ``set_pm_id_images`` on SDImageGenParams that keep
    SDImage references alive on the Python side

The split keeps the C++ TU small (~700 lines vs the prior ~3300-line .pyx) while
preserving the ``inferna.sd`` public surface that callers and tests rely on.
"""

from __future__ import annotations

import os
import struct
import logging
from collections import namedtuple
from enum import IntEnum
from typing import Any, Callable, List, Optional, Tuple, Union

from inferna import _native as _ext

if not hasattr(_ext, "sd"):
    raise ImportError("inferna was built without stable-diffusion.cpp; rebuild with WITH_STABLEDIFFUSION=1")

from inferna._native import sd as _n  # noqa: E402

_logger = logging.getLogger(__name__)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from PIL import Image as PILImage

    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# =============================================================================
# Upstream capability flags
# =============================================================================

# Whether the pinned stable-diffusion.cpp accepts arbitrary key=value
# reference-image arguments. On an older pin it only understands the
# auto_resize_ref_image / increase_ref_index booleans, so any other key set on
# SDImageGenParams.ref_image_args round-trips through Python but does not reach
# the generator. See the compatibility note in _native/sd/sd.cpp.
SUPPORTS_REF_IMAGE_ARGS: bool = _n.SUPPORTS_REF_IMAGE_ARGS


# =============================================================================
# Enums (sourced from the native module's ENUMS dict — single source of truth)
# =============================================================================

_E = _n.ENUMS


class RngType(IntEnum):
    STD_DEFAULT = _E["STD_DEFAULT_RNG"]
    CUDA = _E["CUDA_RNG"]
    CPU = _E["CPU_RNG"]
    COUNT = _E["RNG_TYPE_COUNT"]  # sampler_rng_type default: same as rng_type


class SampleMethod(IntEnum):
    EULER = _E["EULER_SAMPLE_METHOD"]
    EULER_A = _E["EULER_A_SAMPLE_METHOD"]
    HEUN = _E["HEUN_SAMPLE_METHOD"]
    DPM2 = _E["DPM2_SAMPLE_METHOD"]
    DPMPP2S_A = _E["DPMPP2S_A_SAMPLE_METHOD"]
    DPMPP2M = _E["DPMPP2M_SAMPLE_METHOD"]
    DPMPP2Mv2 = _E["DPMPP2Mv2_SAMPLE_METHOD"]
    IPNDM = _E["IPNDM_SAMPLE_METHOD"]
    IPNDM_V = _E["IPNDM_V_SAMPLE_METHOD"]
    LCM = _E["LCM_SAMPLE_METHOD"]
    DDIM_TRAILING = _E["DDIM_TRAILING_SAMPLE_METHOD"]
    TCD = _E["TCD_SAMPLE_METHOD"]
    RES_MULTISTEP = _E["RES_MULTISTEP_SAMPLE_METHOD"]
    RES_2S = _E["RES_2S_SAMPLE_METHOD"]
    ER_SDE = _E["ER_SDE_SAMPLE_METHOD"]
    EULER_CFG_PP = _E["EULER_CFG_PP_SAMPLE_METHOD"]
    EULER_A_CFG_PP = _E["EULER_A_CFG_PP_SAMPLE_METHOD"]
    EULER_GE = _E["EULER_GE_SAMPLE_METHOD"]
    DPMPP2M_SDE = _E["DPMPP2M_SDE_SAMPLE_METHOD"]
    DPMPP2M_SDE_BT = _E["DPMPP2M_SDE_BT_SAMPLE_METHOD"]
    LMS = _E["LMS_SAMPLE_METHOD"]
    COUNT = _E["SAMPLE_METHOD_COUNT"]


class Scheduler(IntEnum):
    DISCRETE = _E["DISCRETE_SCHEDULER"]
    KARRAS = _E["KARRAS_SCHEDULER"]
    EXPONENTIAL = _E["EXPONENTIAL_SCHEDULER"]
    AYS = _E["AYS_SCHEDULER"]
    GITS = _E["GITS_SCHEDULER"]
    SGM_UNIFORM = _E["SGM_UNIFORM_SCHEDULER"]
    SIMPLE = _E["SIMPLE_SCHEDULER"]
    SMOOTHSTEP = _E["SMOOTHSTEP_SCHEDULER"]
    KL_OPTIMAL = _E["KL_OPTIMAL_SCHEDULER"]
    LCM = _E["LCM_SCHEDULER"]
    BONG_TANGENT = _E["BONG_TANGENT_SCHEDULER"]
    LTX2 = _E["LTX2_SCHEDULER"]
    LOGIT_NORMAL = _E["LOGIT_NORMAL_SCHEDULER"]
    FLUX2 = _E["FLUX2_SCHEDULER"]
    FLUX = _E["FLUX_SCHEDULER"]
    BETA = _E["BETA_SCHEDULER"]
    LLADA_IMAGE = _E["LLADA_IMAGE_SCHEDULER"]
    COUNT = _E["SCHEDULER_COUNT"]


class Prediction(IntEnum):
    EPS = _E["EPS_PRED"]
    V = _E["V_PRED"]
    EDM_V = _E["EDM_V_PRED"]
    FLOW = _E["FLOW_PRED"]
    FLUX_FLOW = _E["FLUX_FLOW_PRED"]
    SEFI_FLOW = _E["SEFI_FLOW_PRED"]
    MINIT2I_FLOW = _E["MINIT2I_FLOW_PRED"]
    SENSENOVA_U1_FLOW = _E["SENSENOVA_U1_FLOW_PRED"]
    FLUX3_FLOW = _E["FLUX3_FLOW_PRED"]
    H3_AV_FLOW = _E["H3_AV_FLOW_PRED"]
    MING_IMAGE_FLOW = _E["MING_IMAGE_FLOW_PRED"]
    COUNT = _E["PREDICTION_COUNT"]


class SDType(IntEnum):
    F32 = _E["SD_TYPE_F32"]
    F16 = _E["SD_TYPE_F16"]
    Q4_0 = _E["SD_TYPE_Q4_0"]
    Q4_1 = _E["SD_TYPE_Q4_1"]
    Q5_0 = _E["SD_TYPE_Q5_0"]
    Q5_1 = _E["SD_TYPE_Q5_1"]
    Q8_0 = _E["SD_TYPE_Q8_0"]
    Q8_1 = _E["SD_TYPE_Q8_1"]
    Q2_K = _E["SD_TYPE_Q2_K"]
    Q3_K = _E["SD_TYPE_Q3_K"]
    Q4_K = _E["SD_TYPE_Q4_K"]
    Q5_K = _E["SD_TYPE_Q5_K"]
    Q6_K = _E["SD_TYPE_Q6_K"]
    Q8_K = _E["SD_TYPE_Q8_K"]
    IQ2_XXS = _E["SD_TYPE_IQ2_XXS"]
    IQ2_XS = _E["SD_TYPE_IQ2_XS"]
    IQ3_XXS = _E["SD_TYPE_IQ3_XXS"]
    IQ1_S = _E["SD_TYPE_IQ1_S"]
    IQ4_NL = _E["SD_TYPE_IQ4_NL"]
    IQ3_S = _E["SD_TYPE_IQ3_S"]
    IQ2_S = _E["SD_TYPE_IQ2_S"]
    IQ4_XS = _E["SD_TYPE_IQ4_XS"]
    I8 = _E["SD_TYPE_I8"]
    I16 = _E["SD_TYPE_I16"]
    I32 = _E["SD_TYPE_I32"]
    I64 = _E["SD_TYPE_I64"]
    F64 = _E["SD_TYPE_F64"]
    IQ1_M = _E["SD_TYPE_IQ1_M"]
    BF16 = _E["SD_TYPE_BF16"]
    TQ1_0 = _E["SD_TYPE_TQ1_0"]
    TQ2_0 = _E["SD_TYPE_TQ2_0"]
    MXFP4 = _E["SD_TYPE_MXFP4"]
    NVFP4 = _E["SD_TYPE_NVFP4"]
    Q1_0 = _E["SD_TYPE_Q1_0"]
    Q2_0 = _E["SD_TYPE_Q2_0"]
    F8_E4M3 = _E["SD_TYPE_F8_E4M3"]
    F8_E5M2 = _E["SD_TYPE_F8_E5M2"]
    COUNT = _E["SD_TYPE_COUNT"]


class VaeFormat(IntEnum):
    AUTO = _E["SD_VAE_FORMAT_AUTO"]
    FLUX = _E["SD_VAE_FORMAT_FLUX"]
    SD3 = _E["SD_VAE_FORMAT_SD3"]
    FLUX2 = _E["SD_VAE_FORMAT_FLUX2"]
    WAN = _E["SD_VAE_FORMAT_WAN"]
    COUNT = _E["SD_VAE_FORMAT_COUNT"]


class CancelMode(IntEnum):
    # Stop the current generation as soon as possible.
    ALL = _E["SD_CANCEL_ALL"]
    # Finish the current sample, skip remaining batch latents, return what's done.
    NEW_LATENTS = _E["SD_CANCEL_NEW_LATENTS"]
    # Clear a pending cancellation request.
    RESET = _E["SD_CANCEL_RESET"]


class LogLevel(IntEnum):
    DEBUG = _E["SD_LOG_DEBUG"]
    VERBOSE = _E["SD_LOG_VERBOSE"]
    INFO = _E["SD_LOG_INFO"]
    WARN = _E["SD_LOG_WARN"]
    ERROR = _E["SD_LOG_ERROR"]


class PreviewMode(IntEnum):
    NONE = _E["PREVIEW_NONE"]
    PROJ = _E["PREVIEW_PROJ"]
    TAE = _E["PREVIEW_TAE"]
    VAE = _E["PREVIEW_VAE"]


class LoraApplyMode(IntEnum):
    AUTO = _E["LORA_APPLY_AUTO"]
    IMMEDIATELY = _E["LORA_APPLY_IMMEDIATELY"]
    AT_RUNTIME = _E["LORA_APPLY_AT_RUNTIME"]


class HiresUpscaler(IntEnum):
    NONE = _E["SD_HIRES_UPSCALER_NONE"]
    LATENT = _E["SD_HIRES_UPSCALER_LATENT"]
    LATENT_NEAREST = _E["SD_HIRES_UPSCALER_LATENT_NEAREST"]
    LATENT_NEAREST_EXACT = _E["SD_HIRES_UPSCALER_LATENT_NEAREST_EXACT"]
    LATENT_ANTIALIASED = _E["SD_HIRES_UPSCALER_LATENT_ANTIALIASED"]
    LATENT_BICUBIC = _E["SD_HIRES_UPSCALER_LATENT_BICUBIC"]
    LATENT_BICUBIC_ANTIALIASED = _E["SD_HIRES_UPSCALER_LATENT_BICUBIC_ANTIALIASED"]
    LANCZOS = _E["SD_HIRES_UPSCALER_LANCZOS"]
    NEAREST = _E["SD_HIRES_UPSCALER_NEAREST"]
    MODEL = _E["SD_HIRES_UPSCALER_MODEL"]


# =============================================================================
# SDImage — composition wrapper around the native handle.
# We don't subclass _n.SDImage because nanobind enforces matching deallocators
# (Python subclasses get a different tp_dealloc, blocking __class__ reassign).
# =============================================================================


class SDImage:
    """Pillow/numpy-friendly wrapper around the stb-backed native SDImage."""

    __slots__ = ("_native",)

    def __init__(self, _native: Optional[Any] = None) -> None:
        self._native = _native if _native is not None else _n.SDImage()

    # ---- core attribute proxies ----------------------------------------------

    @property
    def width(self) -> int:
        return self._native.width

    @property
    def height(self) -> int:
        return self._native.height

    @property
    def channels(self) -> int:
        return self._native.channels

    @property
    def is_valid(self) -> bool:
        return self._native.is_valid

    @property
    def generation_info(self) -> Optional[str]:
        """Generation metadata as JSON (``sdcpp.generation/v1``), or None.

        Set on images returned by generation, upscaling and adetailing; None
        for images built in Python.
        """
        return self._native.generation_info

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, self.channels)

    @property
    def data(self) -> memoryview:
        """A copy of the pixels as a uint8 memoryview shaped (height, width, channels)."""
        return self._native.data

    @property
    def size(self) -> int:
        return self.width * self.height * self.channels

    # ---- numpy / PIL ----------------------------------------------------------

    def to_numpy(self) -> Any:
        if not HAS_NUMPY:
            raise ImportError("numpy is required for to_numpy()")
        return self._native.to_numpy()

    def to_pil(self) -> Any:
        if not HAS_PIL:
            raise ImportError("PIL/Pillow is required for to_pil()")
        arr = self.to_numpy()
        c = self.channels
        if c == 3:
            return PILImage.fromarray(arr, mode="RGB")
        if c == 4:
            return PILImage.fromarray(arr, mode="RGBA")
        if c == 1:
            return PILImage.fromarray(arr[:, :, 0], mode="L")
        return PILImage.fromarray(arr)

    @classmethod
    def from_numpy(cls, arr: Any) -> "SDImage":
        if not HAS_NUMPY:
            raise ImportError("numpy is required for from_numpy()")
        arr = np.asarray(arr)
        # A [0, 1] float image cast to uint8 became all 0s and 1s.
        if arr.dtype.kind not in "uib":
            raise TypeError(f"from_numpy needs integer pixels in [0, 255], got dtype {arr.dtype}")
        if arr.ndim not in (2, 3):
            raise ValueError(f"from_numpy needs shape (H, W) or (H, W, C), got {arr.shape}")
        if arr.dtype != np.uint8 and arr.size and (arr.min() < 0 or arr.max() > 255):
            raise ValueError("from_numpy needs pixel values in [0, 255]")
        return cls(_n.SDImage.from_numpy(arr))

    @classmethod
    def from_pil(cls, pil_image: Any) -> "SDImage":
        if not HAS_PIL:
            raise ImportError("PIL/Pillow is required for from_pil()")
        if not HAS_NUMPY:
            raise ImportError("numpy is required for from_pil()")
        if pil_image.mode not in ("RGB", "RGBA", "L"):
            pil_image = pil_image.convert("RGB")
        arr = np.array(pil_image)
        return cls.from_numpy(arr)

    # ---- stb-backed save (delegated to native) -------------------------------

    def save_png(self, path: str) -> None:
        self._native.save_png(path)

    def save_jpg(self, path: str, quality: int = 90) -> None:
        self._native.save_jpg(path, quality)

    # ---- PPM / BMP I/O (pure-python; no stb dependency) ----------------------

    def save_ppm(self, path: str) -> None:
        if not self.is_valid:
            raise ValueError("Image has no valid data")
        w, h, c = self.width, self.height, self.channels
        arr = self.to_numpy()
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
            if c == 3:
                f.write(arr.tobytes())
            elif c == 4:
                f.write(arr[:, :, :3].tobytes())
            elif c == 1:
                rgb = np.repeat(arr, 3, axis=2)
                f.write(rgb.tobytes())
            else:
                raise ValueError(f"Unsupported channel count: {c}")

    def save_bmp(self, path: str) -> None:
        if not self.is_valid:
            raise ValueError("Image has no valid data")
        w, h, c = self.width, self.height, self.channels
        arr = self.to_numpy()
        # 24-bit BMP writer; rows padded to 4-byte alignment, BGR pixel order,
        # bottom-up scanline order.
        row_bytes = w * 3
        padding = (4 - (row_bytes % 4)) % 4
        padded_row = row_bytes + padding
        pixel_data_size = padded_row * h
        file_size = 54 + pixel_data_size
        with open(path, "wb") as f:
            f.write(b"BM")
            f.write(struct.pack("<I", file_size))
            f.write(struct.pack("<HH", 0, 0))
            f.write(struct.pack("<I", 54))
            f.write(struct.pack("<I", 40))
            f.write(struct.pack("<i", w))
            f.write(struct.pack("<i", h))
            f.write(struct.pack("<HH", 1, 24))
            f.write(struct.pack("<I", 0))
            f.write(struct.pack("<I", pixel_data_size))
            f.write(struct.pack("<i", 2835))
            f.write(struct.pack("<i", 2835))
            f.write(struct.pack("<I", 0))
            f.write(struct.pack("<I", 0))
            pad_bytes = b"\x00" * padding
            for y in range(h - 1, -1, -1):
                row = arr[y]
                if c >= 3:
                    bgr = row[:, [2, 1, 0]].tobytes()
                else:
                    bgr = np.repeat(row, 3, axis=1).tobytes()
                f.write(bgr)
                if padding:
                    f.write(pad_bytes)

    @classmethod
    def load_ppm(cls, path: str) -> "SDImage":
        with open(path, "rb") as f:
            magic = f.readline().strip()
            if magic != b"P6":
                raise ValueError(f"Unsupported PPM format: {magic!r}. Only P6 (binary RGB) supported.")
            line = f.readline()
            while line.startswith(b"#"):
                line = f.readline()
            parts = line.strip().split()
            if len(parts) == 2:
                w, h = int(parts[0]), int(parts[1])
            else:
                w = int(parts[0])
                h = int(f.readline().strip())
            max_val = int(f.readline().strip())
            if max_val != 255:
                raise ValueError(f"Unsupported max value: {max_val}. Only 255 supported.")
            data = f.read(w * h * 3)
        if len(data) != w * h * 3:
            raise ValueError(f"Truncated PPM: expected {w * h * 3} bytes of pixel data, got {len(data)}")
        if not HAS_NUMPY:
            raise ImportError("numpy is required for load_ppm()")
        arr = np.frombuffer(data, dtype=np.uint8).reshape((h, w, 3)).copy()
        return cls.from_numpy(arr)

    @classmethod
    def load_bmp(cls, path: str) -> "SDImage":
        with open(path, "rb") as f:
            sig = f.read(2)
            if sig != b"BM":
                raise ValueError(f"Not a BMP file: {sig!r}")
            f.read(4)  # file size
            f.read(4)  # reserved
            pixel_offset = struct.unpack("<I", f.read(4))[0]
            f.read(4)  # header size
            w = struct.unpack("<i", f.read(4))[0]
            h_signed = struct.unpack("<i", f.read(4))[0]
            top_down = h_signed < 0
            h = abs(h_signed)
            struct.unpack("<H", f.read(2))[0]  # planes
            bpp = struct.unpack("<H", f.read(2))[0]
            compression = struct.unpack("<I", f.read(4))[0]
            if bpp != 24:
                raise ValueError(f"Unsupported BMP bit depth: {bpp}. Only 24-bit supported.")
            if compression != 0:
                raise ValueError("Compressed BMP not supported.")
            f.seek(pixel_offset)
            row_bytes = w * 3
            padding = (4 - (row_bytes % 4)) % 4
            padded_row = row_bytes + padding
            if not HAS_NUMPY:
                raise ImportError("numpy is required for load_bmp()")
            out = np.empty((h, w, 3), dtype=np.uint8)
            for y in range(h):
                target_y = y if top_down else (h - 1 - y)
                row = f.read(padded_row)[:row_bytes]
                row_arr = np.frombuffer(row, dtype=np.uint8).reshape((w, 3))
                # Stored as BGR; flip to RGB.
                out[target_y] = row_arr[:, [2, 1, 0]]
        return cls.from_numpy(out)

    @classmethod
    def load(cls, path: str, channels: int = 0) -> "SDImage":
        ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
        if ext == "ppm":
            return cls.load_ppm(path)
        return cls(_n.SDImage.load_stb(path, channels))

    def save(self, path: str, quality: int = 90) -> None:
        ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
        if ext == "png":
            self.save_png(path)
            return
        if ext in ("jpg", "jpeg"):
            self.save_jpg(path, quality)
            return
        if ext == "bmp":
            self.save_bmp(path)
            return
        if ext == "ppm":
            self.save_ppm(path)
            return
        if HAS_PIL:
            self.to_pil().save(path)
            return
        # Unknown extension and no PIL — fall back to PNG.
        if ext in ("gif", "tiff", "webp"):
            png_path = path.rsplit(".", 1)[0] + ".png"
            self.save_png(png_path)
            raise ImportError(f"PIL/Pillow required for {ext.upper()} format. Image saved as PNG instead: {png_path}")
        self.save_png(path)


# =============================================================================
# SDContextParams — re-export with kwargs constructor sugar
# =============================================================================


class SDContextParams(_n.SDContextParams):
    """Constructor kwargs are a convenience over the native default-init + setters."""

    # Native properties; typed here because the nanobind base is Any to mypy.
    backend: Optional[str]
    params_backend: Optional[str]
    tokenizer: Optional[str]

    def __init__(
        self,
        model_path: Optional[str] = None,
        vae_path: Optional[str] = None,
        clip_l_path: Optional[str] = None,
        clip_g_path: Optional[str] = None,
        t5xxl_path: Optional[str] = None,
        diffusion_model_path: Optional[str] = None,
        n_threads: int = -1,
        wtype: SDType = SDType.COUNT,
    ):
        super().__init__()
        if model_path:
            self.model_path = model_path
        if vae_path:
            self.vae_path = vae_path
        if clip_l_path:
            self.clip_l_path = clip_l_path
        if clip_g_path:
            self.clip_g_path = clip_g_path
        if t5xxl_path:
            self.t5xxl_path = t5xxl_path
        if diffusion_model_path:
            self.diffusion_model_path = diffusion_model_path
        if n_threads > 0:
            self.n_threads = n_threads
        self.wtype = int(wtype)

    def apply_cpu_offload(
        self,
        *,
        offload_params: bool = False,
        clip_on_cpu: bool = False,
        vae_on_cpu: bool = False,
        control_net_on_cpu: bool = False,
    ) -> None:
        """Translate CPU-offload toggles into backend-assignment strings.

        Upstream stable-diffusion.cpp dropped the dedicated offload struct
        fields (offload_params_to_cpu / keep_*_on_cpu) in favour of backend
        assignment specs. This mirrors its CLI: prepend ``te=cpu`` / ``vae=cpu``
        / ``controlnet=cpu`` to ``backend`` and ``*=cpu`` to ``params_backend``.
        """

        def _prepend(spec: Optional[str], assignment: str) -> str:
            return assignment if not spec else f"{assignment},{spec}"

        backend = self.backend or ""
        params_backend = self.params_backend or ""
        if offload_params:
            params_backend = _prepend(params_backend, "*=cpu")
        if clip_on_cpu:
            backend = _prepend(backend, "te=cpu")
        if vae_on_cpu:
            backend = _prepend(backend, "vae=cpu")
        if control_net_on_cpu:
            backend = _prepend(backend, "controlnet=cpu")
        if backend:
            self.backend = backend
        if params_backend:
            self.params_backend = params_backend


# =============================================================================
# SDSampleParams — kwargs sugar + ctor wiring (eta default = +inf)
# =============================================================================


class SDSampleParams(_n.SDSampleParams):
    def __init__(
        self,
        sample_method: SampleMethod = SampleMethod.COUNT,
        scheduler: Scheduler = Scheduler.COUNT,
        sample_steps: int = 20,
        cfg_scale: float = 7.0,
        eta: float = float("inf"),
    ):
        super().__init__()
        self.sample_method = int(sample_method)
        self.scheduler = int(scheduler)
        self.sample_steps = sample_steps
        self.cfg_scale = cfg_scale
        self.eta = eta


# =============================================================================
# SDImageGenParams — kwargs sugar + Python-side image-set helpers that retain
# refs to SDImage instances on the wrapper (so their data buffers persist).
# =============================================================================


def _native_images(images: list[SDImage]) -> list[Any]:
    out = []
    for i, img in enumerate(images):
        if not isinstance(img, SDImage):
            raise TypeError(f"images[{i}] must be an SDImage, got {type(img).__name__}")
        out.append(img._native)
    return out


class SDImageGenParams(_n.SDImageGenParams):
    def __init__(
        self,
        prompt: str = "",
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        seed: int = -1,
        batch_count: int = 1,
        sample_steps: int = 20,
        cfg_scale: float = 7.0,
        sample_method: SampleMethod = SampleMethod.COUNT,
        scheduler: Scheduler = Scheduler.COUNT,
        strength: float = 0.75,
        clip_skip: int = -1,
    ):
        super().__init__()
        self._init_image_ref: Optional[SDImage] = None
        self._mask_image_ref: Optional[SDImage] = None
        self._control_image_ref: Optional[SDImage] = None
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.width = width
        self.height = height
        self.seed = seed
        self.batch_count = batch_count
        self.strength = strength
        self.clip_skip = clip_skip
        sp = self.sample_params  # reference into the embedded sample struct
        sp.sample_method = int(sample_method)
        sp.scheduler = int(scheduler)
        sp.sample_steps = sample_steps
        sp.cfg_scale = cfg_scale

    # ---- image setters --------------------------------------------------------

    # The native setters take (native image, keep-alive owner); these take an SDImage.
    def set_init_image(self, image: SDImage) -> None:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self._init_image_ref = image
        super().set_init_image(image._native, image)

    def set_mask_image(self, image: SDImage) -> None:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self._mask_image_ref = image
        super().set_mask_image(image._native, image)

    def set_control_image(self, image: SDImage, strength: float = 1.0) -> None:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self._control_image_ref = image
        super().set_control_image(image._native, image)
        self.control_strength = strength

    def set_ref_images(self, images: list[SDImage]) -> None:
        natives = _native_images(images)  # before any state changes, so a bad element keeps the old images
        self._ref_images_pyref = list(images)
        super().set_ref_images(natives)

    def set_pm_id_images(self, images: list[SDImage]) -> None:
        natives = _native_images(images)
        self._pm_id_images_pyref = list(images)
        super().set_pm_id_images(natives)

    # ---- VAE tiling tuple shims (kept for API compatibility) ------------------

    @property
    def vae_tile_size(self) -> tuple[int, int]:
        """VAE tile size (width, height) in image pixels; 0 uses 256."""
        return (self.vae_tile_size_x, self.vae_tile_size_y)

    @vae_tile_size.setter
    def vae_tile_size(self, value: tuple[int, int]) -> None:
        self.vae_tile_size_x, self.vae_tile_size_y = value

    @property
    def vae_tile_rel_size(self) -> tuple[float, float]:
        """VAE relative tile size (width, height); > 0 overrides vae_tile_size.

        <= 1 is a fraction of the dimension, > 1 a target tile count.
        """
        return (self.vae_tile_rel_size_x, self.vae_tile_rel_size_y)

    @vae_tile_rel_size.setter
    def vae_tile_rel_size(self, value: tuple[float, float]) -> None:
        self.vae_tile_rel_size_x, self.vae_tile_rel_size_y = value

    @property
    def hires_target_size(self) -> tuple[int, int]:
        return (self.hires_target_width, self.hires_target_height)

    @hires_target_size.setter
    def hires_target_size(self, value: tuple[int, int]) -> None:
        self.hires_target_width, self.hires_target_height = value

    # ---- cache_range / easycache_* aliases ------------------------------------

    @property
    def cache_range(self) -> tuple[float, float]:
        return (self.cache_start_percent, self.cache_end_percent)

    @cache_range.setter
    def cache_range(self, value: tuple[float, float]) -> None:
        self.cache_start_percent, self.cache_end_percent = value

    @property
    def easycache_enabled(self) -> bool:
        return self.cache_mode == _E["SD_CACHE_EASYCACHE"]

    @easycache_enabled.setter
    def easycache_enabled(self, value: bool) -> None:
        self.cache_mode = _E["SD_CACHE_EASYCACHE"] if value else _E["SD_CACHE_DISABLED"]

    @property
    def easycache_threshold(self) -> float:
        return self.cache_threshold

    @easycache_threshold.setter
    def easycache_threshold(self, value: float) -> None:
        self.cache_threshold = value

    @property
    def easycache_range(self) -> tuple[float, float]:
        return self.cache_range

    @easycache_range.setter
    def easycache_range(self, value: tuple[float, float]) -> None:
        self.cache_range = value

    # ---- hires-fix one-shot setter -------------------------------------------

    def set_hires_fix(
        self,
        enabled: bool = True,
        upscaler: Optional[int] = None,
        scale: float = 2.0,
        model_path: Optional[str] = None,
        target_width: int = 0,
        target_height: int = 0,
        steps: int = 0,
        denoising_strength: float = 0.7,
        tile_size: int = 128,
    ) -> None:
        self.hires_enabled = enabled
        self.hires_upscaler = int(upscaler) if upscaler is not None else _E["SD_HIRES_UPSCALER_LATENT"]
        self.hires_scale = scale
        self.hires_model_path = model_path
        self.hires_target_size = (target_width, target_height)
        self.hires_steps = steps
        self.hires_denoising_strength = denoising_strength
        self.hires_tile_size = tile_size


# =============================================================================
# SDContext — adds the kwargs-style generate() that builds an SDImageGenParams
# =============================================================================


class SDContext(_n.SDContext):
    def __enter__(self) -> "SDContext":
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        # Deterministic teardown — release the native context as soon as
        # the with-block exits. Without this, the ctx (and its GPU buffers)
        # would linger until GC ran, which on macOS Metal accumulates
        # working-set pressure across consecutive contexts.
        self.close()

    @property
    def model_version(self) -> str:
        """Detected model family, e.g. 'SD 1.x' or 'Flux'."""
        return str(super().get_model_version_name())

    def get_default_sample_method(self) -> SampleMethod:
        return SampleMethod(super().get_default_sample_method())

    def get_default_scheduler(self, sample_method: Optional[int] = None) -> Scheduler:
        sm = int(sample_method) if sample_method is not None else None
        return Scheduler(super().get_default_scheduler(sm))

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        seed: int = -1,
        batch_count: int = 1,
        sample_steps: int = 20,
        cfg_scale: float = 7.0,
        sample_method: Optional[SampleMethod] = None,
        scheduler: Optional[Scheduler] = None,
        init_image: Optional[SDImage] = None,
        mask_image: Optional[SDImage] = None,
        control_image: Optional[SDImage] = None,
        control_strength: float = 1.0,
        strength: float = 0.75,
        clip_skip: int = -1,
        eta: float = float("inf"),
        slg_scale: float = 0.0,
        flow_shift: float = float("inf"),
        vae_tiling: bool = False,
        vae_tile_size: Optional[Tuple[int, int]] = None,
        vae_tile_overlap: Optional[float] = None,
        hires_fix: bool = False,
        hires_scale: float = 2.0,
    ) -> List[SDImage]:
        """Generate images; ``vae_tile_size`` is (width, height) in pixels.

        ``vae_tile_size`` / ``vae_tile_overlap`` of None keep the defaults (256 px, 0.5).
        """
        if sample_method is None:
            sample_method = SampleMethod.COUNT
        if scheduler is None:
            scheduler = Scheduler.COUNT
        params = SDImageGenParams(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
            batch_count=batch_count,
            sample_steps=sample_steps,
            cfg_scale=cfg_scale,
            sample_method=sample_method,
            scheduler=scheduler,
            strength=strength,
            clip_skip=clip_skip,
        )
        sp = params.sample_params
        sp.eta = eta
        sp.slg_scale = slg_scale
        sp.flow_shift = flow_shift
        params.vae_tiling_enabled = vae_tiling
        if vae_tile_size is not None:
            params.vae_tile_size = vae_tile_size
        if vae_tile_overlap is not None:
            params.vae_tile_overlap = vae_tile_overlap
        if hires_fix:
            params.set_hires_fix(enabled=True, scale=hires_scale)
        if init_image is not None:
            params.set_init_image(init_image)
        if mask_image is not None:
            params.set_mask_image(mask_image)
        if control_image is not None:
            params.set_control_image(control_image, control_strength)
        return self.generate_with_params(params)

    def set_generation_progress_callback(self, callback: Optional[Callable[["SDGenerationProgress"], None]]) -> None:
        """Set this context's progress callback, or clear it with None.

        Unlike the process-wide :func:`set_progress_callback`, it applies only
        to this context and reports the stage (sampling, hires, VAE decode).
        Exceptions raised by ``callback`` are printed, not propagated.

        Raises:
            RuntimeError: The context is closed or in use by another thread.
        """
        if callback is None:
            super().set_generation_progress_callback(None)
            return

        def _wrap(*fields: Any) -> None:
            callback(SDGenerationProgress(*fields))

        super().set_generation_progress_callback(_wrap)

    def set_progress_callback(self, callback: Optional[Callable[[int, int, float], None]]) -> None:
        """Receive ``(step, steps, seconds_per_step)`` for generations on this context only.

        sd's progress hook is process-wide; it dispatches to the context
        generating on the calling thread, else to the module-level
        :func:`set_progress_callback`. None clears it. Exceptions are logged.

        Raises:
            RuntimeError: The context is in use by another thread.
        """
        super().set_progress_callback(None if callback is None else _logged(callback, "progress"))

    def set_log_callback(self, callback: Optional[Callable[[LogLevel, str], None]]) -> None:
        """Receive sd's ``(level, text)`` log lines emitted while this context generates.

        Dispatch is as for :meth:`set_progress_callback`. None clears it.
        """
        if callback is None:
            super().set_log_callback(None)
            return
        cb = _logged(callback, "log")
        super().set_log_callback(lambda level, text: cb(LogLevel(level), text))

    def generate_with_params(self, params: _n.SDImageGenParams) -> List[SDImage]:
        out = super().generate_with_params(params)
        return [SDImage(native) for native in out]

    def generate_video(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        seed: int = -1,
        video_frames: int = 16,
        sample_steps: int = 20,
        cfg_scale: float = 7.0,
        sample_method: Optional[SampleMethod] = None,
        scheduler: Optional[Scheduler] = None,
        init_image: Optional[SDImage] = None,
        end_image: Optional[SDImage] = None,
        strength: float = 0.75,
        clip_skip: int = -1,
        eta: float = float("inf"),
        moe_boundary: float = 0.875,
        vace_strength: float = 1.0,
        fps: int = -1,
        loras: Optional[List[dict[str, Any]]] = None,
        flow_shift: float = float("inf"),
    ) -> List[SDImage]:
        sm = int(sample_method) if sample_method is not None else int(SampleMethod.COUNT)
        sc = int(scheduler) if scheduler is not None else int(Scheduler.COUNT)
        out = self.generate_video_raw(
            prompt,
            negative_prompt,
            width,
            height,
            video_frames,
            sm,
            sc,
            sample_steps,
            cfg_scale,
            seed,
            clip_skip,
            strength,
            eta,
            moe_boundary,
            vace_strength,
            init_image._native if init_image is not None else None,
            end_image._native if end_image is not None else None,
            fps,
            loras if loras is not None else [],
            flow_shift,
        )
        return [SDImage(native) for native in out]


# =============================================================================
# Re-exports / convenience wrappers
# =============================================================================


class Upscaler:
    """Upscaler wrapper that hands back SDImage instances (not raw native)."""

    def __init__(
        self,
        model_path: str,
        n_threads: int = -1,
        offload_to_cpu: bool = False,
        direct: bool = False,
        tile_size: int = 0,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        # Upstream dropped the offload_to_cpu arg; offloading is now a
        # params_backend assignment spec ("*=cpu").
        params_backend = "*=cpu" if offload_to_cpu else None
        self._native = _n.Upscaler(model_path, direct, n_threads, tile_size, None, params_backend)

    @property
    def is_valid(self) -> bool:
        return self._native.is_valid

    @property
    def upscale_factor(self) -> int:
        return self._native.upscale_factor

    def upscale(self, image: SDImage, factor: int = 0) -> SDImage:
        return SDImage(self._native.upscale(image._native, factor))

    def __enter__(self) -> "Upscaler":
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        return None


def _ad_args(extra: Optional[Union[str, dict[str, Any]]]) -> Optional[str]:
    """``{"confidence": 0.3, "merge_masks": True}`` -> ``"confidence=0.3,merge_masks=true"``."""
    if not isinstance(extra, dict):
        return extra
    return ",".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in extra.items())


class ADetailer:
    """YOLOv8 detector that re-inpaints each detected region (e.g. faces) with an SDContext.

    ``extra_args`` tunes detection and inpainting, as a dict or a
    ``"key=value,..."`` string: ``confidence``, ``max_detections``,
    ``mask_blur``, ``inpaint_padding``, ``denoising_strength``, ``steps``,
    ``sort_by``, ... (see stable-diffusion.cpp's ``--extra-ad-args``).
    ``prompt`` defaults to ``params.prompt``; ``[SEP]`` separates per-region
    prompts, ``[PROMPT]`` inserts ``params.prompt`` and ``[SKIP]`` skips a region.
    """

    def __init__(
        self,
        detector_path: str,
        n_threads: int = -1,
        backend: Optional[str] = None,
        params_backend: Optional[str] = None,
    ):
        self._native = _n.ADetailer(detector_path, n_threads, backend, params_backend)

    @property
    def is_valid(self) -> bool:
        return bool(self._native.is_valid)

    def close(self) -> None:
        self._native.close()

    def detail(
        self,
        ctx: "SDContext",
        image: SDImage,
        params: Optional[SDImageGenParams] = None,
        *,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
        extra_args: Optional[Union[str, dict[str, Any]]] = None,
    ) -> SDImage:
        """Return ``image`` with every detected region re-inpainted by ``ctx``."""
        params = params if params is not None else SDImageGenParams()
        args = _ad_args(extra_args)
        return SDImage(self._native.detail(ctx, image._native, params, prompt, negative_prompt, args))

    def __enter__(self) -> "ADetailer":
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        self.close()


def get_num_cores() -> int:
    return _n.get_num_cores()


def get_system_info() -> str:
    return _n.get_system_info()


def type_name(t: SDType) -> str:
    return _n.type_name(int(t))


def sample_method_name(m: SampleMethod) -> str:
    return _n.sample_method_name(int(m))


def scheduler_name(s: Scheduler) -> str:
    return _n.scheduler_name(int(s))


def rng_type_name(t: RngType) -> str:
    return _n.rng_type_name(int(t))


def prediction_name(p: Prediction) -> str:
    return _n.prediction_name(int(p))


def preview_name(p: PreviewMode) -> str:
    return _n.preview_name(int(p))


def lora_apply_mode_name(m: LoraApplyMode) -> str:
    return _n.lora_apply_mode_name(int(m))


def hires_upscaler_name(u: HiresUpscaler) -> str:
    return _n.hires_upscaler_name(int(u))


# Inverse of the *_name functions; raise ValueError on an unknown name.
def type_from_str(name: str) -> SDType:
    return SDType(_n.type_from_str(name))


def rng_type_from_str(name: str) -> RngType:
    return RngType(_n.rng_type_from_str(name))


def sample_method_from_str(name: str) -> SampleMethod:
    return SampleMethod(_n.sample_method_from_str(name))


def scheduler_from_str(name: str) -> Scheduler:
    return Scheduler(_n.scheduler_from_str(name))


def prediction_from_str(name: str) -> Prediction:
    return Prediction(_n.prediction_from_str(name))


def preview_from_str(name: str) -> PreviewMode:
    return PreviewMode(_n.preview_from_str(name))


def lora_apply_mode_from_str(name: str) -> LoraApplyMode:
    return LoraApplyMode(_n.lora_apply_mode_from_str(name))


def hires_upscaler_from_str(name: str) -> HiresUpscaler:
    return HiresUpscaler(_n.hires_upscaler_from_str(name))


def version() -> str:
    """stable-diffusion.cpp version string of the linked library."""
    return _n.version()


def commit() -> str:
    """stable-diffusion.cpp build commit of the linked library."""
    return _n.commit()


def list_devices() -> list[tuple[str, str]]:
    """(name, description) of each ggml backend device."""
    devices = []
    for line in _n.list_devices().splitlines():
        name, _, desc = line.partition("\t")
        devices.append((name, desc))
    return devices


def ggml_backend_load_all() -> None:
    _n.ggml_backend_load_all()


def canny_preprocess(
    image: SDImage,
    high_threshold: float = 0.8,
    low_threshold: float = 0.1,
    weak: float = 0.5,
    strong: float = 1.0,
    inverse: bool = False,
) -> bool:
    return _n.preprocess_canny(image._native, high_threshold, low_threshold, weak, strong, inverse)


def convert_model(
    input_path: Optional[str] = None,
    output_path: str = "",
    output_type: SDType = SDType.F16,
    vae_path: Optional[str] = None,
    tensor_type_rules: Optional[str] = None,
    convert_name: bool = False,
    *,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    diffusion_model_path: Optional[str] = None,
    n_threads: int = 0,
) -> bool:
    """Convert a model, or separate component files merged into one, to GGUF.

    Quantized output uses the imatrix loaded with ``load_imatrix()`` or
    collected since ``enable_imatrix_collection()``. ``n_threads=0`` lets
    stable-diffusion.cpp choose.
    """
    from ..utils.validation import validate_model_file

    paths = {
        "model": input_path,
        "CLIP-L": clip_l_path,
        "CLIP-G": clip_g_path,
        "T5-XXL": t5xxl_path,
        "diffusion model": diffusion_model_path,
        "VAE": vae_path,
    }
    if all(path is None for path in paths.values()):
        raise ValueError("convert_model needs at least one input path")
    if not output_path:
        raise ValueError("convert_model needs output_path")
    for kind, path in paths.items():
        if path is not None:
            validate_model_file(path, kind=kind)
    success = _n.convert_native(
        input_path,
        clip_l_path,
        clip_g_path,
        t5xxl_path,
        diffusion_model_path,
        vae_path,
        output_path,
        int(output_type),
        tensor_type_rules,
        convert_name,
        n_threads,
    )
    if not success:
        given = ", ".join(path for path in paths.values() if path)
        raise RuntimeError(f"Model conversion failed: {given} -> {output_path}")
    return True


# ---- imatrix ------------------------------------------------------------------
# One process-wide importance matrix. stable-diffusion.cpp calls exit(1) when
# collected activations disagree in size with stored ones, so collect for one
# model per process and do not mix in an imatrix from another model.


def enable_imatrix_collection() -> None:
    """Accumulate activation statistics over every following generation."""
    _n.enable_imatrix_collection()


def disable_imatrix_collection() -> None:
    _n.disable_imatrix_collection()


def load_imatrix(path: str) -> None:
    """Add the statistics in ``path`` to the process-wide imatrix."""
    _n.load_imatrix(path)


def save_imatrix(path: str) -> None:
    """Write the process-wide imatrix; entries with incomplete data are skipped."""
    # sd.cpp ignores write errors; opening first surfaces them
    with open(path, "ab"):
        pass
    _n.save_imatrix(path)


# ---- callbacks --------------------------------------------------------------


def _logged(callback: Callable[..., None], what: str) -> Callable[..., None]:
    def _wrap(*args: Any) -> None:
        try:
            callback(*args)
        except Exception as e:
            _logger.warning("Exception in sd %s callback: %s", what, e)

    return _wrap


def set_log_callback(callback: Optional[Callable[[LogLevel, str], None]]) -> None:
    if callback is None:
        _n.set_log_callback(None)
        return

    def _wrap(level_int: int, text: str) -> None:
        try:
            callback(LogLevel(level_int), text)
        except Exception as e:
            _logger.warning("Exception in sd log callback: %s", e)

    _n.set_log_callback(_wrap)


SDGenerationProgress = namedtuple(
    "SDGenerationProgress", ["stage", "detail", "unit", "sample_pass", "completed", "total"]
)
SDGenerationProgress.__doc__ = """One event from SDContext.set_generation_progress_callback.

``total == 0`` means unknown. ``sample_pass`` counts from 1 since registration.
String fields are ``None`` when upstream leaves them unset.
"""


def set_progress_callback(callback: Optional[Callable[[int, int, float], None]]) -> None:
    if callback is None:
        _n.set_progress_callback(None)
        return

    def _wrap(step: int, steps: int, time: float) -> None:
        try:
            callback(step, steps, time)
        except Exception as e:
            _logger.warning("Exception in sd progress callback: %s", e)

    _n.set_progress_callback(_wrap)


def set_preview_callback(
    callback: Optional[Callable[[int, List[SDImage], bool], None]],
    mode: PreviewMode = PreviewMode.NONE,
    interval: int = 1,
    denoised: bool = True,
    noisy: bool = False,
) -> None:
    if callback is None:
        _n.set_preview_callback(None, int(PreviewMode.NONE), 1, False, False)
        return

    def _wrap(step: int, frames: list[Any], is_noisy: bool) -> None:
        try:
            wrapped = [SDImage(native) for native in frames]
            callback(step, wrapped, is_noisy)
        except Exception as e:
            _logger.warning("Exception in sd preview callback: %s", e)

    _n.set_preview_callback(_wrap, int(mode), interval, denoised, noisy)


# =============================================================================
# Convenience top-level functions
# =============================================================================


def text_to_images(
    model_path: str,
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    batch_count: int = 1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    taesd_path: Optional[str] = None,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    control_net_path: Optional[str] = None,
    clip_skip: int = -1,
    eta: float = float("inf"),
    slg_scale: float = 0.0,
    vae_tiling: bool = False,
    hires_fix: bool = False,
    hires_scale: float = 2.0,
    offload_to_cpu: bool = False,
    keep_clip_on_cpu: bool = False,
    keep_vae_on_cpu: bool = False,
    diffusion_flash_attn: bool = False,
) -> List[SDImage]:
    params = SDContextParams(
        model_path=model_path,
        vae_path=vae_path,
        clip_l_path=clip_l_path,
        clip_g_path=clip_g_path,
        t5xxl_path=t5xxl_path,
        n_threads=n_threads,
    )
    if taesd_path:
        params.taesd_path = taesd_path
    if control_net_path:
        params.control_net_path = control_net_path
    params.apply_cpu_offload(
        offload_params=offload_to_cpu,
        clip_on_cpu=keep_clip_on_cpu,
        vae_on_cpu=keep_vae_on_cpu,
    )
    params.diffusion_flash_attn = diffusion_flash_attn

    with SDContext(params) as ctx:
        return ctx.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
            batch_count=batch_count,
            sample_steps=sample_steps,
            cfg_scale=cfg_scale,
            sample_method=sample_method,
            scheduler=scheduler,
            eta=eta,
            slg_scale=slg_scale,
            vae_tiling=vae_tiling,
            hires_fix=hires_fix,
            hires_scale=hires_scale,
            clip_skip=clip_skip,
        )


def text_to_image(
    model_path: str,
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    taesd_path: Optional[str] = None,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    control_net_path: Optional[str] = None,
    clip_skip: int = -1,
    eta: float = float("inf"),
    slg_scale: float = 0.0,
    vae_tiling: bool = False,
    hires_fix: bool = False,
    hires_scale: float = 2.0,
    offload_to_cpu: bool = False,
    keep_clip_on_cpu: bool = False,
    keep_vae_on_cpu: bool = False,
    diffusion_flash_attn: bool = False,
) -> SDImage:
    return text_to_images(
        model_path=model_path,
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        seed=seed,
        batch_count=1,
        sample_steps=sample_steps,
        cfg_scale=cfg_scale,
        sample_method=sample_method,
        scheduler=scheduler,
        n_threads=n_threads,
        vae_path=vae_path,
        taesd_path=taesd_path,
        clip_l_path=clip_l_path,
        clip_g_path=clip_g_path,
        t5xxl_path=t5xxl_path,
        control_net_path=control_net_path,
        clip_skip=clip_skip,
        eta=eta,
        slg_scale=slg_scale,
        vae_tiling=vae_tiling,
        hires_fix=hires_fix,
        hires_scale=hires_scale,
        offload_to_cpu=offload_to_cpu,
        keep_clip_on_cpu=keep_clip_on_cpu,
        keep_vae_on_cpu=keep_vae_on_cpu,
        diffusion_flash_attn=diffusion_flash_attn,
    )[0]


def image_to_image(
    model_path: str,
    init_image: Union[SDImage, str],
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.75,
    seed: int = -1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    clip_skip: int = -1,
) -> List[SDImage]:
    if isinstance(init_image, str):
        init_image = SDImage.load(init_image)
    # Upstream now always loads the full VAE, so img2img needs no decode-only toggle.
    params = SDContextParams(
        model_path=model_path,
        vae_path=vae_path,
        n_threads=n_threads,
    )
    with SDContext(params) as ctx:
        return ctx.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=init_image.width,
            height=init_image.height,
            seed=seed,
            sample_steps=sample_steps,
            cfg_scale=cfg_scale,
            sample_method=sample_method,
            scheduler=scheduler,
            init_image=init_image,
            strength=strength,
            clip_skip=clip_skip,
        )
