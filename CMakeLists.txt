cmake_minimum_required(VERSION 3.26...3.30)
project(inferna LANGUAGES C CXX)

# -----------------------------------------------------------------------------
# Options
# -----------------------------------------------------------------------------

option(WITH_WHISPER "Build whisper.cpp wrapper" ON)
option(WITH_STABLEDIFFUSION "Build stable-diffusion.cpp wrapper" ON)
option(WITH_DYLIB "Use dynamic libraries instead of static" OFF)
option(INFERNA_ABI3 "Build extensions against the CPython stable ABI (abi3, >= 3.12)" OFF)

# When WITH_DYLIB=ON, point this to a directory containing pre-built dylibs
# (e.g., from a llama.cpp release tarball). Defaults to thirdparty/llama.cpp/lib.
set(LLAMACPP_DYLIB_DIR "" CACHE PATH "Path to pre-built llama.cpp shared libraries")

# Backend options - set defaults based on platform
if(APPLE)
    set(_default_metal ON)
else()
    set(_default_metal OFF)
endif()

option(GGML_METAL "Enable Metal backend (macOS)" ${_default_metal})
option(GGML_CUDA "Enable CUDA backend" OFF)
option(GGML_VULKAN "Enable Vulkan backend" OFF)
option(GGML_SYCL "Enable SYCL backend" OFF)
option(GGML_HIP "Enable HIP/ROCm backend" OFF)
option(GGML_OPENCL "Enable OpenCL backend" OFF)

# Read from environment - override defaults
if(DEFINED ENV{WITH_WHISPER})
    if("$ENV{WITH_WHISPER}" STREQUAL "0")
        set(WITH_WHISPER OFF)
    endif()
endif()

if(DEFINED ENV{WITH_STABLEDIFFUSION})
    if("$ENV{WITH_STABLEDIFFUSION}" STREQUAL "0")
        set(WITH_STABLEDIFFUSION OFF)
    endif()
endif()

if(DEFINED ENV{GGML_METAL})
    if("$ENV{GGML_METAL}" STREQUAL "1")
        set(GGML_METAL ON CACHE BOOL "Enable Metal backend (macOS)" FORCE)
    elseif("$ENV{GGML_METAL}" STREQUAL "0")
        set(GGML_METAL OFF CACHE BOOL "Enable Metal backend (macOS)" FORCE)
    endif()
endif()

if(DEFINED ENV{GGML_CUDA})
    if("$ENV{GGML_CUDA}" STREQUAL "1")
        set(GGML_CUDA ON CACHE BOOL "Enable CUDA backend" FORCE)
    elseif("$ENV{GGML_CUDA}" STREQUAL "0")
        set(GGML_CUDA OFF CACHE BOOL "Enable CUDA backend" FORCE)
    endif()
endif()

if(DEFINED ENV{GGML_VULKAN})
    if("$ENV{GGML_VULKAN}" STREQUAL "1")
        set(GGML_VULKAN ON CACHE BOOL "Enable Vulkan backend" FORCE)
    elseif("$ENV{GGML_VULKAN}" STREQUAL "0")
        set(GGML_VULKAN OFF CACHE BOOL "Enable Vulkan backend" FORCE)
    endif()
endif()

if(DEFINED ENV{GGML_HIP})
    if("$ENV{GGML_HIP}" STREQUAL "1")
        set(GGML_HIP ON CACHE BOOL "Enable HIP/ROCm backend" FORCE)
    elseif("$ENV{GGML_HIP}" STREQUAL "0")
        set(GGML_HIP OFF CACHE BOOL "Enable HIP/ROCm backend" FORCE)
    endif()
endif()

if(DEFINED ENV{GGML_SYCL})
    if("$ENV{GGML_SYCL}" STREQUAL "1")
        set(GGML_SYCL ON CACHE BOOL "Enable SYCL backend" FORCE)
    elseif("$ENV{GGML_SYCL}" STREQUAL "0")
        set(GGML_SYCL OFF CACHE BOOL "Enable SYCL backend" FORCE)
    endif()
endif()

if(DEFINED ENV{GGML_OPENCL})
    if("$ENV{GGML_OPENCL}" STREQUAL "1")
        set(GGML_OPENCL ON CACHE BOOL "Enable OpenCL backend" FORCE)
    elseif("$ENV{GGML_OPENCL}" STREQUAL "0")
        set(GGML_OPENCL OFF CACHE BOOL "Enable OpenCL backend" FORCE)
    endif()
endif()

if(DEFINED ENV{WITH_DYLIB})
    if("$ENV{WITH_DYLIB}" STREQUAL "1")
        set(WITH_DYLIB ON CACHE BOOL "Use dynamic libraries instead of static" FORCE)
    endif()
endif()

# llama, whisper and sd link into one extension with one ggml, so sd cannot
# link its own vendored ggml.
if(SD_USE_VENDORED_GGML OR (DEFINED ENV{SD_USE_VENDORED_GGML} AND NOT "$ENV{SD_USE_VENDORED_GGML}" STREQUAL "0"))
    message(FATAL_ERROR "SD_USE_VENDORED_GGML is not supported: inferna._native links one ggml for llama, whisper and sd.")
endif()

# stable-diffusion.cpp raises GGML_MAX_NAME for its long tensor names. When SD
# shares llama.cpp's ggml, every translation unit that sees a ggml_tensor must
# use the same value: `name` is an inline char[GGML_MAX_NAME] inside the struct,
# so a mismatch moves `extra` (the field right after it, and the last one) past
# the end of the real struct -- writes to it land on the following ggml_object
# header and corrupt the arena, with no compile or link error to warn you.
# Keep this in step with StableDiffusionCppBuilder.GGML_MAX_NAME in
# scripts/manage.py, which propagates the same value to the llama.cpp and
# whisper.cpp builds and verifies it against upstream's CMakeLists.txt on every
# build.
add_definitions(-DGGML_MAX_NAME=160)

if(DEFINED ENV{LLAMACPP_DYLIB_DIR})
    set(LLAMACPP_DYLIB_DIR "$ENV{LLAMACPP_DYLIB_DIR}" CACHE PATH "Path to pre-built llama.cpp shared libraries" FORCE)
endif()

# -----------------------------------------------------------------------------
# Find dependencies
# -----------------------------------------------------------------------------

# use ccache if available (skip if a compiler launcher is already configured,
# e.g. via CMAKE_C_COMPILER_LAUNCHER in CI — otherwise ccache gets invoked
# recursively: `ccache ccache gcc`).
if(NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(CCACHE_PROGRAM ccache)
    if(CCACHE_PROGRAM)
        message(STATUS "Found ccache in ${CCACHE_PROGRAM}")
        set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
    endif()
endif()

if(INFERNA_ABI3)
    find_package(Python COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
    message(STATUS "INFERNA_ABI3: ON (targeting CPython stable ABI >= 3.12)")
else()
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
endif()

# nanobind: locate via the package shipped in the build environment
# (nanobind ships its own nanobind-config.cmake under <site>/nanobind/cmake).
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "import nanobind, sys; sys.stdout.write(nanobind.cmake_dir())"
    OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_RC
)
if(NOT NB_RC EQUAL 0)
    message(FATAL_ERROR "nanobind not found in build environment (python -c 'import nanobind' failed). Add nanobind to [build-system].requires.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)
message(STATUS "nanobind: ${NB_DIR}")

# -----------------------------------------------------------------------------
# Platform detection
# -----------------------------------------------------------------------------

if(APPLE)
    set(IS_MACOS TRUE)
    set(STATIC_LIB_PREFIX "lib")
    set(STATIC_LIB_SUFFIX ".a")
elseif(WIN32)
    set(IS_WINDOWS TRUE)
    set(STATIC_LIB_PREFIX "")
    set(STATIC_LIB_SUFFIX ".lib")
else()
    set(IS_LINUX TRUE)
    set(STATIC_LIB_PREFIX "lib")
    set(STATIC_LIB_SUFFIX ".a")
endif()

# Print configuration
message(STATUS "Platform: ${CMAKE_SYSTEM_NAME}")
message(STATUS "WITH_WHISPER: ${WITH_WHISPER}")
message(STATUS "WITH_STABLEDIFFUSION: ${WITH_STABLEDIFFUSION}")
message(STATUS "GGML_METAL: ${GGML_METAL}")
message(STATUS "GGML_CUDA: ${GGML_CUDA}")
message(STATUS "GGML_VULKAN: ${GGML_VULKAN}")
message(STATUS "GGML_HIP: ${GGML_HIP}")
message(STATUS "GGML_SYCL: ${GGML_SYCL}")
message(STATUS "GGML_OPENCL: ${GGML_OPENCL}")

# -----------------------------------------------------------------------------
# Library paths
# -----------------------------------------------------------------------------

set(LLAMACPP_DIR "${CMAKE_SOURCE_DIR}/thirdparty/llama.cpp")
set(LLAMACPP_INCLUDE "${LLAMACPP_DIR}/include")
set(LLAMACPP_LIB "${LLAMACPP_DIR}/lib")

set(WHISPERCPP_DIR "${CMAKE_SOURCE_DIR}/thirdparty/whisper.cpp")
set(WHISPERCPP_INCLUDE "${WHISPERCPP_DIR}/include")
set(WHISPERCPP_LIB "${WHISPERCPP_DIR}/lib")

set(SDCPP_DIR "${CMAKE_SOURCE_DIR}/thirdparty/stable-diffusion.cpp")
set(SDCPP_INCLUDE "${SDCPP_DIR}/include")
set(SDCPP_LIB "${SDCPP_DIR}/lib")

# Helper function to get static library path
function(static_lib result lib_dir name)
    set(${result} "${lib_dir}/${STATIC_LIB_PREFIX}${name}${STATIC_LIB_SUFFIX}" PARENT_SCOPE)
endfunction()

# -----------------------------------------------------------------------------
# Common settings
# -----------------------------------------------------------------------------

set(NATIVE_DIR "${CMAKE_SOURCE_DIR}/src/inferna/_native")

set(COMMON_LINK_DIRS
    "${LLAMACPP_LIB}"
)

if(WITH_WHISPER)
    list(APPEND COMMON_LINK_DIRS "${WHISPERCPP_LIB}")
endif()

if(WITH_STABLEDIFFUSION)
    list(APPEND COMMON_LINK_DIRS "${SDCPP_LIB}")
endif()

# =============================================================================
# Library collection (static or dynamic)
# =============================================================================

set(STATIC_LIBS "")
set(DYLIBS "")       # shared libraries to link (WITH_DYLIB mode)
set(DYLIB_FILES "")  # shared library files to copy alongside extensions

if(WITH_DYLIB)
    # -------------------------------------------------------------------------
    # Dynamic linking: link against pre-built shared libraries
    # -------------------------------------------------------------------------
    if(NOT LLAMACPP_DYLIB_DIR)
        set(LLAMACPP_DYLIB_DIR "${LLAMACPP_DIR}/dynamic")
    endif()
    if(NOT EXISTS "${LLAMACPP_DYLIB_DIR}")
        message(FATAL_ERROR
            "WITH_DYLIB=ON but LLAMACPP_DYLIB_DIR does not exist: ${LLAMACPP_DYLIB_DIR}\n"
            "Either build shared libs first (make build-shared) or set LLAMACPP_DYLIB_DIR "
            "to a directory containing pre-built llama.cpp shared libraries.")
    endif()
    file(GLOB _dylib_contents "${LLAMACPP_DYLIB_DIR}/*")
    if(NOT _dylib_contents)
        message(FATAL_ERROR
            "WITH_DYLIB=ON but LLAMACPP_DYLIB_DIR is empty: ${LLAMACPP_DYLIB_DIR}\n"
            "The directory exists but contains no files. Build shared libs first or "
            "provide a directory with pre-built llama.cpp shared libraries.")
    endif()
    message(STATUS "WITH_DYLIB: ON (dylib dir: ${LLAMACPP_DYLIB_DIR})")

    # Find shared libraries in the dylib directory
    # macOS: libfoo.dylib, Linux: libfoo.so, Windows: foo.dll (+ foo.lib import)
    if(APPLE)
        set(_dylib_ext "dylib")
        set(_dylib_prefix "lib")
    elseif(WIN32)
        set(_dylib_ext "dll")
        set(_dylib_prefix "")
    else()
        set(_dylib_ext "so")
        set(_dylib_prefix "lib")
    endif()

    # Core llama.cpp shared libraries (available in release tarballs)
    set(_DYLIB_NAMES llama llama-common ggml ggml-base mtmd)
    # Optional core libraries (not always present in release tarballs or self-builds)
    set(_OPTIONAL_DYLIB_NAMES ggml-rpc)
    # On macOS, GGML auto-links Accelerate and emits libggml-blas regardless
    # of the primary backend, so libllama/libggml/libmtmd carry a runtime
    # dep on @rpath/libggml-blas.0.dylib. It must ship in the wheel even on
    # non-Metal backends (e.g. Vulkan). Accelerate itself is system-provided.
    # Skip when GGML_METAL is ON — it's already listed as a required
    # backend dylib below.
    if(APPLE AND NOT GGML_METAL)
        list(APPEND _OPTIONAL_DYLIB_NAMES ggml-blas)
    endif()

    # ggml-cpu: with GGML_BACKEND_DL=ON and GGML_NATIVE=OFF, llama.cpp
    # may produce arch-specific variants (e.g. libggml-cpu-haswell.so,
    # libggml-cpu-x64.dylib) instead of a base libggml-cpu. This happens
    # on both Linux (release tarballs) and macOS (Vulkan/non-Metal builds).
    # All variants are installed for ggml's runtime dispatch, but we must
    # link against the most portable one for symbol resolution.
    file(GLOB _cpu_variants "${LLAMACPP_DYLIB_DIR}/${_dylib_prefix}ggml-cpu-*.${_dylib_ext}")
    if(_cpu_variants)
        # Install all CPU variants for runtime dispatch
        list(APPEND DYLIB_FILES ${_cpu_variants})
        # Link against the most portable variant for symbol resolution.
        # Preference order: base ggml-cpu > x64 > sse42 > first available.
        set(_cpu_link_lib "")
        find_library(_cpu_base ggml-cpu PATHS "${LLAMACPP_DYLIB_DIR}" NO_DEFAULT_PATH)
        if(_cpu_base)
            set(_cpu_link_lib "${_cpu_base}")
        else()
            foreach(_candidate x64 sse42)
                find_library(_cpu_portable ggml-cpu-${_candidate}
                    PATHS "${LLAMACPP_DYLIB_DIR}" NO_DEFAULT_PATH)
                if(_cpu_portable)
                    set(_cpu_link_lib "${_cpu_portable}")
                    break()
                endif()
                unset(_cpu_portable CACHE)
            endforeach()
        endif()
        if(NOT _cpu_link_lib)
            # Last resort: pick the first variant (may crash on incompatible CPUs)
            list(GET _cpu_variants 0 _cpu_link_lib)
            message(WARNING "No portable CPU variant (x64/sse42) found, linking against ${_cpu_link_lib}")
        endif()
        list(APPEND DYLIBS "${_cpu_link_lib}")
        list(APPEND DYLIB_FILES "${_cpu_link_lib}")
        get_filename_component(_link_name "${_cpu_link_lib}" NAME)
        message(STATUS "  CPU link variant: ${_link_name}")
        foreach(_v ${_cpu_variants})
            get_filename_component(_vn ${_v} NAME)
            message(STATUS "  Found CPU variant: ${_vn}")
        endforeach()
    else()
        # Fallback: try the base name (self-built with GGML_NATIVE=ON
        # or Metal-default builds typically produce libggml-cpu directly)
        list(APPEND _DYLIB_NAMES ggml-cpu)
    endif()

    # Backend-specific shared libraries (required when their backend is enabled)
    set(_BACKEND_DYLIB_NAMES "")
    if(GGML_METAL)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-blas ggml-metal)
    endif()
    if(GGML_CUDA)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-cuda)
    endif()
    if(GGML_VULKAN)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-vulkan)
    endif()
    if(GGML_SYCL)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-sycl)
    endif()
    if(GGML_HIP)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-hip)
    endif()
    if(GGML_OPENCL)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-opencl)
    endif()

    # Helper macro: find a shared lib, append to DYLIBS/DYLIB_FILES, or handle missing
    macro(_find_dylib _name _is_required)
        find_library(_found_${_name}
            NAMES ${_name}
            PATHS "${LLAMACPP_DYLIB_DIR}"
            NO_DEFAULT_PATH
        )
        if(_found_${_name})
            list(APPEND DYLIBS "${_found_${_name}}")
            # Install the soname file -- that's what @rpath / $ORIGIN references at runtime
            # macOS soname format: libllama.0.dylib
            # Linux soname format: libllama.so.0
            # Windows: no soname scheme -- DLLs aren't versioned this way
            set(_soname "")
            if(APPLE)
                file(GLOB _soname "${LLAMACPP_DYLIB_DIR}/lib${_name}.[0-9].${_dylib_ext}")
            elseif(NOT WIN32)
                file(GLOB _soname "${LLAMACPP_DYLIB_DIR}/lib${_name}.${_dylib_ext}.[0-9]")
            endif()
            if(_soname)
                list(APPEND DYLIB_FILES ${_soname})
            else()
                list(APPEND DYLIB_FILES "${_found_${_name}}")
            endif()
            message(STATUS "  Found shared lib: ${_found_${_name}}")
        else()
            if(${_is_required})
                message(FATAL_ERROR "  Required shared lib not found: ${_dylib_prefix}${_name}.${_dylib_ext} in ${LLAMACPP_DYLIB_DIR}")
            else()
                message(WARNING "  Optional shared lib not found: ${_dylib_prefix}${_name}.${_dylib_ext} in ${LLAMACPP_DYLIB_DIR}")
            endif()
        endif()
    endmacro()

    # Find core libraries (FATAL_ERROR if missing)
    foreach(_name ${_DYLIB_NAMES})
        _find_dylib(${_name} TRUE)
    endforeach()

    # Find optional core libraries (WARNING if missing)
    foreach(_name ${_OPTIONAL_DYLIB_NAMES})
        _find_dylib(${_name} FALSE)
    endforeach()

    # Find backend libraries (FATAL_ERROR if missing — they were explicitly enabled)
    foreach(_name ${_BACKEND_DYLIB_NAMES})
        _find_dylib(${_name} TRUE)
    endforeach()

    # Add dylib directory to link search path
    list(APPEND COMMON_LINK_DIRS "${LLAMACPP_DYLIB_DIR}")

else()
    # -------------------------------------------------------------------------
    # Static linking: original behavior
    # -------------------------------------------------------------------------
    message(STATUS "WITH_DYLIB: OFF (static linking)")

    static_lib(LIB_LLAMA "${LLAMACPP_LIB}" "llama")
    static_lib(LIB_GGML "${LLAMACPP_LIB}" "ggml")
    static_lib(LIB_GGML_BASE "${LLAMACPP_LIB}" "ggml-base")
    static_lib(LIB_GGML_CPU "${LLAMACPP_LIB}" "ggml-cpu")
    static_lib(LIB_MTMD "${LLAMACPP_LIB}" "mtmd")
    # chat templates for inferna.core
    static_lib(LIB_LLAMA_COMMON "${LLAMACPP_LIB}" "llama-common")
    static_lib(LIB_LLAMA_COMMON_BASE "${LLAMACPP_LIB}" "llama-common-base")

    list(APPEND STATIC_LIBS
        "${LIB_LLAMA_COMMON}"
        "${LIB_LLAMA_COMMON_BASE}"
        "${LIB_LLAMA}"
        "${LIB_GGML}"
        "${LIB_GGML_BASE}"
        "${LIB_GGML_CPU}"
        "${LIB_MTMD}"
    )

    # vendor-hash: mtmd calls hash_sha256_hex() from it as of llama.cpp v0.3.0.
    # Optional so older pins, which have no vendor/hash target, still link.
    set(MTMD_EXTRA_LIBS "")
    static_lib(LIB_VENDOR_HASH "${LLAMACPP_LIB}" "vendor-hash")
    if(EXISTS "${LIB_VENDOR_HASH}")
        list(APPEND STATIC_LIBS "${LIB_VENDOR_HASH}")
        list(APPEND MTMD_EXTRA_LIBS "${LIB_VENDOR_HASH}")
        message(STATUS "  Static lib (mtmd hashing): ${LIB_VENDOR_HASH}")
    endif()

    # Backend-specific static libraries
    if(GGML_METAL)
        static_lib(LIB_GGML_BLAS "${LLAMACPP_LIB}" "ggml-blas")
        static_lib(LIB_GGML_METAL "${LLAMACPP_LIB}" "ggml-metal")
        list(APPEND STATIC_LIBS "${LIB_GGML_BLAS}" "${LIB_GGML_METAL}")
    endif()

    if(GGML_CUDA)
        static_lib(LIB_GGML_CUDA "${LLAMACPP_LIB}" "ggml-cuda")
        list(APPEND STATIC_LIBS "${LIB_GGML_CUDA}")
    endif()

    if(GGML_VULKAN)
        static_lib(LIB_GGML_VULKAN "${LLAMACPP_LIB}" "ggml-vulkan")
        list(APPEND STATIC_LIBS "${LIB_GGML_VULKAN}")
    endif()

    if(GGML_SYCL)
        static_lib(LIB_GGML_SYCL "${LLAMACPP_LIB}" "ggml-sycl")
        list(APPEND STATIC_LIBS "${LIB_GGML_SYCL}")
    endif()

    if(GGML_HIP)
        static_lib(LIB_GGML_HIP "${LLAMACPP_LIB}" "ggml-hip")
        list(APPEND STATIC_LIBS "${LIB_GGML_HIP}")
    endif()

    if(GGML_OPENCL)
        static_lib(LIB_GGML_OPENCL "${LLAMACPP_LIB}" "ggml-opencl")
        list(APPEND STATIC_LIBS "${LIB_GGML_OPENCL}")
    endif()

    # ggml-only subset of STATIC_LIBS (no llama / mtmd): the archives the
    # Linux static link whole-archives for their backend registrations.
    set(_GGML_LIBS ${LIB_GGML} ${LIB_GGML_BASE} ${LIB_GGML_CPU})
    if(GGML_METAL)
        list(APPEND _GGML_LIBS ${LIB_GGML_BLAS} ${LIB_GGML_METAL})
    endif()
    if(GGML_CUDA)
        list(APPEND _GGML_LIBS ${LIB_GGML_CUDA})
    endif()
    if(GGML_VULKAN)
        list(APPEND _GGML_LIBS ${LIB_GGML_VULKAN})
    endif()
    if(GGML_SYCL)
        list(APPEND _GGML_LIBS ${LIB_GGML_SYCL})
    endif()
    if(GGML_HIP)
        list(APPEND _GGML_LIBS ${LIB_GGML_HIP})
    endif()
    if(GGML_OPENCL)
        list(APPEND _GGML_LIBS ${LIB_GGML_OPENCL})
    endif()
endif()

# whisper.cpp and stable-diffusion.cpp link llama.cpp's ggml, the one ggml
# in the extension. Both are compiled against that ggml's source tree
# (WhisperCppBuilder._ggml_options and StableDiffusionCppBuilder in
# scripts/manage.py), so headers and libs agree.
if(WITH_WHISPER)
    static_lib(LIB_WHISPER "${WHISPERCPP_LIB}" "whisper")
endif()

if(WITH_STABLEDIFFUSION)
    static_lib(LIB_SD "${SDCPP_LIB}" "stable-diffusion")
endif()

# System libraries
set(SYSTEM_LIBS "")

if(NOT WIN32)
    list(APPEND SYSTEM_LIBS pthread)
endif()

if(WIN32)
    list(APPEND SYSTEM_LIBS kernel32 user32 advapi32)
endif()

if(GGML_METAL)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(METALKIT_FRAMEWORK MetalKit REQUIRED)
    list(APPEND SYSTEM_LIBS
        ${ACCELERATE_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
        ${METAL_FRAMEWORK}
        ${METALKIT_FRAMEWORK}
    )
endif()

# In WITH_DYLIB mode each backend's runtime is already linked into the
# pre-built ggml-* dylib that ships in the wheel; the extension itself
# does not reference Vulkan / CUDA / HIP / SYCL / OpenCL symbols
# (exception: sd links CUDA::cuda_driver itself). Skip
# `find_package(REQUIRED)` so dev machines don't need the full SDK
# installed just to build the wrapper.
if(GGML_CUDA AND NOT WITH_DYLIB)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND SYSTEM_LIBS CUDA::cudart CUDA::cublas CUDA::cuda_driver)
endif()

if(GGML_VULKAN AND NOT WITH_DYLIB)
    find_package(Vulkan REQUIRED)
    list(APPEND SYSTEM_LIBS Vulkan::Vulkan)
endif()

if(GGML_HIP AND NOT WITH_DYLIB)
    # HIP/ROCm backend requires hip, hipblas, and rocblas
    # Note: Only link hip::host (runtime), NOT hip::device (which adds HIP compiler flags)
    # The actual HIP kernels are in libggml-hip.a which was compiled with hipcc
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(rocblas REQUIRED)
    # hip::host provides the HIP runtime without requiring HIP compilation
    # amdhip64 is the actual runtime library
    list(APPEND SYSTEM_LIBS hip::host roc::rocblas roc::hipblas)
endif()

if(GGML_SYCL AND NOT WITH_DYLIB)
    # SYCL backend - add -fsycl to link flags only (not compile flags).
    # Using IntelSYCL::SYCL_CXX adds -fsycl globally which forces C files
    # to be compiled as C++.
    # Instead, we add -fsycl only at link time to preserve SYCL device code
    # from libggml-sycl.a, and link libsycl.so for the runtime.
    find_library(_sycl_lib NAMES sycl
        PATHS "$ENV{CMPLR_ROOT}/lib" "/opt/intel/oneapi/compiler/latest/lib")
    if(_sycl_lib)
        list(APPEND SYSTEM_LIBS "${_sycl_lib}")
    endif()
    add_link_options(-fsycl)
    message(STATUS "SYCL backend: linking with -fsycl and ${_sycl_lib}")
endif()

if(GGML_OPENCL AND NOT WITH_DYLIB)
    # OpenCL backend
    find_package(OpenCL REQUIRED)
    list(APPEND SYSTEM_LIBS ${OpenCL_LIBRARIES})
endif()

if(IS_LINUX)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        list(APPEND SYSTEM_LIBS OpenMP::OpenMP_CXX)
    endif()
endif()

# -----------------------------------------------------------------------------
# Compile options
# -----------------------------------------------------------------------------

if(WIN32)
    set(CXX_COMPILE_OPTIONS /std:c++17 /EHsc /MD)
else()
    set(CXX_COMPILE_OPTIONS -std=c++17 -fvisibility=hidden -fvisibility-inlines-hidden)
endif()

# Linux hardening: the extension parses model, image and audio files.
# macOS and MSVC enable comparable defaults themselves.
set(HARDENING_LINK_OPTIONS "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND CXX_COMPILE_OPTIONS -fstack-protector-strong -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2)
    set(HARDENING_LINK_OPTIONS -Wl,-z,relro,-z,now)
endif()

# -----------------------------------------------------------------------------
# Build the extension
# -----------------------------------------------------------------------------

# One extension, inferna._native, with llama, whisper and sd submodules. It
# links one copy of ggml, so all three share one backend registry.
if(INFERNA_ABI3)
    set(_NB_SABI_ARGS STABLE_ABI)
else()
    set(_NB_SABI_ARGS "")
endif()

set(_NATIVE_SOURCES
    "${NATIVE_DIR}/module.cpp"
    "${NATIVE_DIR}/llama/llama.cpp"
    "${NATIVE_DIR}/llama/tts.cpp"
    "${NATIVE_DIR}/llama/mtmd.cpp"
    "${NATIVE_DIR}/llama/enums.cpp"
    "${NATIVE_DIR}/llama/helpers/tts.cpp"
    "${NATIVE_DIR}/core/core.cpp"
    "${NATIVE_DIR}/core/chat.cpp"
    "${NATIVE_DIR}/core/embedder.cpp"
    "${NATIVE_DIR}/core/bind.cpp"
)
if(WITH_WHISPER)
    list(APPEND _NATIVE_SOURCES "${NATIVE_DIR}/whisper/whisper.cpp"
        "${NATIVE_DIR}/core/transcriber.cpp" "${NATIVE_DIR}/core/transcriber_bind.cpp")
endif()
if(WITH_STABLEDIFFUSION)
    list(APPEND _NATIVE_SOURCES "${NATIVE_DIR}/sd/sd.cpp")
endif()

# FREE_THREADED declares Py_MOD_GIL_NOT_USED on a free-threaded interpreter
# and is ignored on a GIL build.
nanobind_add_module(_native NB_STATIC FREE_THREADED ${_NB_SABI_ARGS} ${_NATIVE_SOURCES})
target_include_directories(_native PRIVATE "${NATIVE_DIR}" "${LLAMACPP_INCLUDE}")
# whisper.cpp and stable-diffusion.cpp ship their own ggml headers, which
# conflict with llama.cpp's (#pragma once is path-based). Each sees only its own.
if(WITH_WHISPER)
    set_source_files_properties("${NATIVE_DIR}/whisper/whisper.cpp"
        "${NATIVE_DIR}/core/transcriber.cpp" "${NATIVE_DIR}/core/transcriber_bind.cpp"
        PROPERTIES INCLUDE_DIRECTORIES "${WHISPERCPP_INCLUDE}")
    target_compile_definitions(_native PRIVATE INFERNA_WITH_WHISPER)
endif()
if(WITH_STABLEDIFFUSION)
    set_source_files_properties("${NATIVE_DIR}/sd/sd.cpp"
        PROPERTIES INCLUDE_DIRECTORIES "${SDCPP_INCLUDE}")
    target_compile_definitions(_native PRIVATE INFERNA_WITH_SD)
endif()
target_link_directories(_native PRIVATE ${COMMON_LINK_DIRS})
target_compile_options(_native PRIVATE ${CXX_COMPILE_OPTIONS})
set_target_properties(_native PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# Whisper and sd host libraries: static in every mode.
set(_NATIVE_HOST_LIBS "")
if(WITH_WHISPER)
    list(APPEND _NATIVE_HOST_LIBS "${LIB_WHISPER}")
endif()
if(WITH_STABLEDIFFUSION)
    list(APPEND _NATIVE_HOST_LIBS "${LIB_SD}")
endif()

if(WITH_DYLIB)
    # BUILD_RPATH and INSTALL_RPATH point at the build-tree lib dirs, so
    # delocate (macOS) and auditwheel (Linux) can resolve @rpath/libllama.*
    # during wheel repair. They copy the libs into the wheel, rewrite the
    # load commands and strip these absolute paths. Static builds need no
    # rpath: repair tools leave a static wheel's binaries untouched, so
    # build-tree paths would ship in it.
    set(_NATIVE_RPATH "${LLAMACPP_LIB};${WHISPERCPP_LIB};${SDCPP_LIB}")
    if(LLAMACPP_DYLIB_DIR)
        set(_NATIVE_RPATH "${LLAMACPP_DYLIB_DIR};${_NATIVE_RPATH}")
    endif()
    set_target_properties(_native PROPERTIES
        BUILD_RPATH "${_NATIVE_RPATH}"
        INSTALL_RPATH "${_NATIVE_RPATH}"
    )
    # sd.cpp calls the CUDA driver API (cuInit etc.) and declares
    # CUDA::cuda_driver PUBLIC; linking the bare .a/.lib drops that edge.
    if(WITH_STABLEDIFFUSION AND GGML_CUDA)
        find_package(CUDAToolkit REQUIRED)
        list(APPEND _NATIVE_HOST_LIBS CUDA::cuda_driver)
    endif()
    if(UNIX AND NOT APPLE)
        # --no-as-needed keeps the backend libs (ggml-cuda, ggml-vulkan, ...)
        # as NEEDED entries although no symbol from them is referenced (ggml
        # dlopens backends). Ubuntu's default --as-needed strips them, and
        # auditwheel then has nothing to bundle.
        target_link_libraries(_native PRIVATE
            ${_NATIVE_HOST_LIBS}
            -Wl,--no-as-needed ${DYLIBS} -Wl,--as-needed
            ${SYSTEM_LIBS})
    else()
        target_link_libraries(_native PRIVATE ${_NATIVE_HOST_LIBS} ${DYLIBS} ${SYSTEM_LIBS})
    endif()
elseif(UNIX AND NOT APPLE)
    # Whole-archive keeps ggml's backend-registration static initializers.
    target_link_libraries(_native PRIVATE
        -Wl,--whole-archive ${_GGML_LIBS} -Wl,--no-whole-archive
        ${_NATIVE_HOST_LIBS}
        ${LIB_LLAMA_COMMON} ${LIB_LLAMA_COMMON_BASE}
        ${LIB_LLAMA} ${LIB_MTMD} ${MTMD_EXTRA_LIBS}
        ${SYSTEM_LIBS}
    )
else()
    # ld64 and MSVC keep the backend registrations without whole-archive.
    target_link_libraries(_native PRIVATE ${_NATIVE_HOST_LIBS} ${STATIC_LIBS} ${SYSTEM_LIBS})
endif()
if(HARDENING_LINK_OPTIONS)
    target_link_options(_native PRIVATE ${HARDENING_LINK_OPTIONS})
endif()
install(TARGETS _native DESTINATION "inferna")

# -----------------------------------------------------------------------------
# Install build_config.json
# -----------------------------------------------------------------------------

# Written by scripts/manage.py at build time. Listed in .gitignore, so
# scikit-build-core's wheel.packages collector (which filters with gitignore)
# skips it. Install via CMake so it lands in the wheel regardless.
install(
    FILES "${CMAKE_SOURCE_DIR}/src/inferna/build_config.json"
    DESTINATION "inferna"
    OPTIONAL
)

# -----------------------------------------------------------------------------
# Install Python files
# -----------------------------------------------------------------------------

# The wheel.packages setting in pyproject.toml handles the Python files
