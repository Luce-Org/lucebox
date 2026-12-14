cmake_minimum_required(VERSION 3.21)  # 3.21 adds first-class HIP language support (project(LANGUAGES ... HIP))
# The options were called DFLASH27B_* (DFLASH_GPU_SAMPLER) before the luce
# rename. A build directory configured under the old names (or an old -D
# command line) would otherwise fall back to the defaults without a word: CUDA
# instead of HIP, gfx1151 instead of the configured GPU. Adopt each old value
# once, when the new option is unset, empty, or still at its declared default
# below, then drop the old entry. Keep these defaults in sync with the
# declarations.
foreach(_luce_entry
        "DFLASH27B_GPU_BACKEND=cuda" "DFLASH27B_ENABLE_MIXED_CUDA_HIP=OFF"
        "DFLASH27B_CUDA_ARCHITECTURES=86" "DFLASH27B_HIP_ARCHITECTURES="
        "DFLASH27B_COVERAGE=OFF" "DFLASH27B_FA_ALL_QUANTS=ON"
        "DFLASH27B_ROCMFP2_AFFINE=OFF" "DFLASH27B_HIP_SM80_EQUIV=OFF"
        "DFLASH27B_USE_BLACKWELL_CONSUMER_FIX=OFF" "DFLASH_GPU_SAMPLER=ON"
        "DFLASH27B_TESTS=ON" "DFLASH27B_SERVER=ON")
    string(REGEX MATCH "^(DFLASH27B_|DFLASH_)([^=]+)=(.*)$" _luce_match
        "${_luce_entry}")
    set(_luce_old "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
    set(_luce_new "LUCE_${CMAKE_MATCH_2}")
    set(_luce_default "${CMAKE_MATCH_3}")
    if(DEFINED CACHE{${_luce_old}})
        if(NOT DEFINED CACHE{${_luce_new}}
           OR "$CACHE{${_luce_new}}" STREQUAL ""
           OR "$CACHE{${_luce_new}}" STREQUAL "${_luce_default}")
            if(NOT "$CACHE{${_luce_old}}" STREQUAL "$CACHE{${_luce_new}}")
                if(DEFINED CACHE{${_luce_new}})
                    get_property(_luce_type CACHE ${_luce_new} PROPERTY TYPE)
                else()
                    get_property(_luce_type CACHE ${_luce_old} PROPERTY TYPE)
                endif()
                if(_luce_type STREQUAL "UNINITIALIZED")
                    if(_luce_default MATCHES "^(ON|OFF)$")
                        set(_luce_type BOOL)
                    else()
                        set(_luce_type STRING)
                    endif()
                endif()
                set(${_luce_new} "$CACHE{${_luce_old}}" CACHE ${_luce_type} "" FORCE)
                message(WARNING
                    "${_luce_old} is renamed ${_luce_new}; using "
                    "${_luce_new}=$CACHE{${_luce_old}}")
            endif()
        elseif(NOT "$CACHE{${_luce_old}}" STREQUAL "$CACHE{${_luce_new}}")
            message(WARNING
                "${_luce_old}=$CACHE{${_luce_old}} is ignored: "
                "${_luce_new}=$CACHE{${_luce_new}} is already set")
        endif()
        unset(${_luce_old} CACHE)
    endif()
endforeach()
unset(_luce_entry)
unset(_luce_match)
unset(_luce_old)
unset(_luce_new)
unset(_luce_default)
unset(_luce_type)
set(LUCE_GPU_BACKEND "cuda" CACHE STRING "GPU backend to build: cuda or hip")
set_property(CACHE LUCE_GPU_BACKEND PROPERTY STRINGS cuda hip)
option(LUCE_ENABLE_MIXED_CUDA_HIP
    "Primary GPU runtime plus an isolated in-process CUDA/HIP peer (Linux only)"
    OFF)
# Expert-parallel cluster (after maikzz32/lucebox-halo-cluster): one
# luce_server rank per box, routed experts split across the ranks, one RCCL
# all-reduce per MoE layer over RoCE. The GPU-free cluster sources (config,
# protocol, control channel, placement, decisions) are always compiled; ON
# adds the RCCL communicator.
option(LUCE_CLUSTER "Multi-box RCCL expert-parallel cluster (HIP only)" OFF)
string(TOLOWER "${LUCE_GPU_BACKEND}" LUCE_GPU_BACKEND)
if(LUCE_ENABLE_MIXED_CUDA_HIP)
    # Reject unsupported targets before project() tries to discover both GPU
    # toolchains. Toolchain files define CMAKE_SYSTEM_NAME for cross builds;
    # otherwise the host system is the native target.
    if(CMAKE_SYSTEM_NAME)
        set(_luce_mixed_target_system "${CMAKE_SYSTEM_NAME}")
    else()
        set(_luce_mixed_target_system "${CMAKE_HOST_SYSTEM_NAME}")
    endif()
    if(NOT _luce_mixed_target_system STREQUAL "Linux")
        message(FATAL_ERROR
            "The in-process CUDA+HIP runtime is currently supported on Linux only")
    endif()
    unset(_luce_mixed_target_system)
endif()
# These are internal build-shape switches rather than user-selectable backend
# policy. Reset both on every configure so reusing a build directory after
# changing the primary backend cannot leave the old peer as a module.
set(GGML_CUDA_MODULE OFF CACHE BOOL "Build CUDA as a runtime-loadable module" FORCE)
set(GGML_HIP_MODULE OFF CACHE BOOL "Build HIP as a runtime-loadable module" FORCE)

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    set(LUCE_USER_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    project(luce LANGUAGES C CXX CUDA)
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(LUCE_CUDA_ARCHITECTURES "86" CACHE STRING
            "Secondary CUDA GPU targets, e.g. 86 for RTX 3090")
        set(CMAKE_CUDA_ARCHITECTURES "${LUCE_CUDA_ARCHITECTURES}"
            CACHE STRING "" FORCE)
        project(luce LANGUAGES C CXX HIP CUDA)
    else()
        project(luce LANGUAGES C CXX HIP)
    endif()
else()
    message(FATAL_ERROR "LUCE_GPU_BACKEND must be 'cuda' or 'hip', got '${LUCE_GPU_BACKEND}'")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LUCE_COVERAGE
    "Instrument C and C++ host code for LLVM source-based coverage" OFF)
if(LUCE_COVERAGE)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang" OR
       NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR
            "LUCE_COVERAGE requires Clang for both C and C++ "
            "(configure with -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++)")
    endif()

    file(GLOB _luce_llvm_tool_dirs
        "/usr/lib/llvm-*/bin"
        "/usr/local/opt/llvm*/bin")
    find_program(LUCE_LLVM_COV_EXECUTABLE
        NAMES llvm-cov
        HINTS ${_luce_llvm_tool_dirs}
        REQUIRED)
    find_program(LUCE_LLVM_PROFDATA_EXECUTABLE
        NAMES llvm-profdata
        HINTS ${_luce_llvm_tool_dirs}
        REQUIRED)
    unset(_luce_llvm_tool_dirs)

    # CUDA/HIP device compilation is intentionally excluded: LLVM's
    # source-based coverage records host-side C and C++ execution only.
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-instr-generate>
        $<$<COMPILE_LANGUAGE:C,CXX>:-fcoverage-mapping>)
    add_link_options(
        $<$<LINK_LANGUAGE:C>:-fprofile-instr-generate>
        $<$<LINK_LANGUAGE:CXX>:-fprofile-instr-generate>)
endif()

# MSVC: treat source files as UTF-8 (the codebase contains UTF-8 string
# literals such as  tags). Without this, MSVC defaults to the system
# code page and emits C4819 warnings or garbles multi-byte literals.
# Use a generator expression so /utf-8 is NOT passed to nvcc (which would
# misinterpret the leading slash as a file path).
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
endif()

# ── nlohmann/json (header-only, prefer system install, fallback to download) ──
find_package(nlohmann_json CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    set(_luce_json_fetch_args
        URL https://codeload.github.com/nlohmann/json/tar.gz/9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03 # v3.11.3
        URL_HASH SHA256=0dbc5e40a01ff142e7e68c03e85247a4dcede2f592d12d3677dee3664d17975a
    )
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        list(APPEND _luce_json_fetch_args DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    endif()
    FetchContent_Declare(json ${_luce_json_fetch_args})
    unset(_luce_json_fetch_args)
    FetchContent_MakeAvailable(json)
endif()

# If we do not set this, ggml will output to bin and DLLs will not load
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# ROCm root for HIP and mixed CUDA+HIP builds (rpath + header discovery).
if(LUCE_GPU_BACKEND STREQUAL "hip" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    if(DEFINED ROCM_PATH)
        set(_luce_rocm_root "${ROCM_PATH}")
    elseif(DEFINED ENV{ROCM_PATH})
        set(_luce_rocm_root "$ENV{ROCM_PATH}")
    elseif(EXISTS "/opt/rocm")
        set(_luce_rocm_root "/opt/rocm")
    else()
        set(_luce_rocm_root "")
    endif()
endif()
# Bake portable rpath into all executables so bundled ggml backend libs / libggml-base
# are found regardless of LD_LIBRARY_PATH or stale /usr/local/lib (closes #31).
set(CMAKE_INSTALL_RPATH "$ORIGIN/deps/llama.cpp/ggml/src;$ORIGIN/deps/llama.cpp/ggml/src/ggml-cuda;$ORIGIN/deps/llama.cpp/ggml/src/ggml-hip;$ORIGIN/../deps/llama.cpp/ggml/src;$ORIGIN/../deps/llama.cpp/ggml/src/ggml-cuda;$ORIGIN/../deps/llama.cpp/ggml/src/ggml-hip")
if((LUCE_GPU_BACKEND STREQUAL "hip" OR
    LUCE_ENABLE_MIXED_CUDA_HIP) AND _luce_rocm_root)
    list(APPEND CMAKE_BUILD_RPATH "${_luce_rocm_root}/lib" "${_luce_rocm_root}/lib64")
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_RPATH};${_luce_rocm_root}/lib;${_luce_rocm_root}/lib64")
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ─── ggml (vendored from llama.cpp) ──────────────────────────────────
#
# We use only ggml from the vendored llama.cpp snapshot. The PFlash drafter
# is loaded via our own custom Qwen3.5-0.8B forward
# (src/pflash/qwen35_loader.cpp + src/qwen35/qwen35_target_graph.cpp)
# rather than libllama, so libllama is not built.
#
# No BLAS, no Metal, no Vulkan, no examples/tests/tools.

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    if(LUCE_CLUSTER)
        message(FATAL_ERROR "LUCE_CLUSTER requires LUCE_GPU_BACKEND=hip (RCCL)")
    endif()
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(GGML_HIP ON CACHE BOOL "" FORCE)
        set(GGML_HIP_RCCL OFF CACHE BOOL "" FORCE)
        # Keep CUDA/CPU linked normally so every existing code path is
        # unchanged. Build only HIP as an RTLD_LOCAL module: both GPU
        # implementations use the historical ggml_backend_cuda_* symbol
        # family and therefore cannot safely share the global symbol scope.
        set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
        set(GGML_HIP_MODULE ON CACHE BOOL
            "Build HIP as an isolated runtime-loadable backend" FORCE)
        # The peer module must link to a shared ggml core. Keep this as a
        # scoped build requirement; do not overwrite the user's cached
        # BUILD_SHARED_LIBS choice for later non-mixed reconfiguration.
        set(LUCE_MIXED_GGML_SHARED ON)
        set(LUCE_GGML_BACKEND_TARGET ggml-cuda)
        set(LUCE_HIP_ARCHITECTURES "" CACHE STRING
            "Secondary HIP GPU targets, e.g. gfx1151")
    else()
        set(GGML_HIP OFF CACHE BOOL "" FORCE)
        set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
        set(LUCE_GGML_BACKEND_TARGET ggml-cuda)
    endif()
    set(GGML_CUDA_GRAPHS ON CACHE BOOL "Enable CUDA graphs for AR-decode replay (lucebox)" FORCE)
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
        set(GGML_CUDA_MODULE ON CACHE BOOL
            "Build CUDA as an isolated runtime-loadable backend" FORCE)
        set(LUCE_MIXED_GGML_SHARED ON)
    else()
        set(GGML_CUDA OFF CACHE BOOL "" FORCE)
        set(GGML_CUDA_MODULE OFF CACHE BOOL "" FORCE)
    endif()
    set(GGML_HIP  ON  CACHE BOOL "" FORCE)
    if(LUCE_CLUSTER)
        set(GGML_HIP_RCCL ON CACHE BOOL "" FORCE)
    else()
        set(GGML_HIP_RCCL OFF CACHE BOOL "" FORCE)
    endif()
    set(GGML_HIP_GRAPHS OFF CACHE BOOL "Enable HIP graph replay (held off: first-capture quality variance, see experiment log E30/T12)")
    set(LUCE_GGML_BACKEND_TARGET ggml-hip)
    set(LUCE_HIP_ARCHITECTURES "" CACHE STRING "HIP GPU targets, e.g. gfx906;gfx1100")
    set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
    if(LUCE_HIP_ARCHITECTURES AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "${LUCE_HIP_ARCHITECTURES}" CACHE STRING "" FORCE)
    endif()
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        set(GGML_CUDA_GRAPHS ON CACHE BOOL
            "Enable CUDA graphs in the secondary CUDA backend" FORCE)
    endif()
endif()
set(GGML_METAL        OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN       OFF CACHE BOOL "" FORCE)
set(GGML_BLAS         OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL       OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/CMakeLists.txt")
    message(FATAL_ERROR
        "Vendored ggml sources missing at deps/llama.cpp/ggml. "
        "Restore them from the repository checkout.")
endif()
# Asymmetric KV-quant (Q4_0 K with Q8_0 V etc) needs all fattn quant pairs.
# Build time grows ~3x. Set LUCE_FA_ALL_QUANTS=OFF if you only run
# the spec_prefill demo (target_gen path uses standard quant pairs).
option(LUCE_FA_ALL_QUANTS "Compile ggml-cuda fattn kernels for all KV-quant pairs" ON)
set(GGML_CUDA_FA_ALL_QUANTS ${LUCE_FA_ALL_QUANTS} CACHE BOOL "" FORCE)

# rocWMMA fattn kernel on HIP builds (RDNA3/RDNA4, requires rocWMMA >= 2.0
# for RDNA4). Off by default: keeps the existing dispatch surface unchanged.
option(GGML_HIP_ROCWMMA_FATTN "Build the rocWMMA flash-attention kernel for HIP" OFF)

# Some third-party qtype-107 GGUFs encode one affine (scale, offset) pair per
# 32-weight block instead of the original two-scale layout. This is a wire
# format choice, so keep it explicit and build-wide.
option(LUCE_ROCMFP2_AFFINE
    "Interpret qtype-107 ROCmFP2 blocks as affine code*scale-offset weights"
    OFF)
if(LUCE_ROCMFP2_AFFINE)
    add_compile_definitions(ROCMFP2_AFFINE=1)
endif()

# Ranks exchange this build identity in the control-channel Hello and refuse
# to form a cluster from different binaries.
if(LUCE_CLUSTER)
    add_compile_definitions(LUCE_CLUSTER=1 LUCE_CLUSTER_RCCL=1)
    find_package(Git QUIET)
    set(_luce_build_sha "unknown")
    if(GIT_FOUND)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} describe --always --dirty --tags
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            OUTPUT_VARIABLE _luce_build_sha_out
            RESULT_VARIABLE _luce_build_sha_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_luce_build_sha_rc EQUAL 0 AND _luce_build_sha_out)
            set(_luce_build_sha "${_luce_build_sha_out}")
        endif()
        unset(_luce_build_sha_out)
        unset(_luce_build_sha_rc)
    endif()
    add_compile_definitions(LUCE_BUILD_SHA="${_luce_build_sha}")
    message(STATUS "luce cluster: LUCE_CLUSTER=ON (build sha ${_luce_build_sha})")
    unset(_luce_build_sha)
endif()

# HIP Phase 2 — opt-in rocWMMA flashprefill kernels (Strix Halo / gfx1151).
# Default OFF (Phase 1 = ggml q8 fallback). Set ON for the 1.7-2.7× compress
# speedup at 8K-32K context. Requires rocwmma headers installed under
# ${ROCM_PATH}/include (e.g. `sudo apt install rocwmma`).
option(LUCE_HIP_SM80_EQUIV
    "HIP: build the rocWMMA flashprefill kernels (Phase 2). Requires rocwmma."
    OFF)

# Resolve the CUDA architecture list up-front so downstream logic (notably
# the consumer-Blackwell ggml workaround below) can inspect the actual arches
# nvcc will compile for. HIP builds resolve their own GPU architecture list
# (defaulting to gfx1151 / Strix Halo) and pass it through to the HIP
# toolchain and ggml backend.
if(LUCE_GPU_BACKEND STREQUAL "cuda")
    # Pascal (60–62) lacks tensor-core WMMA support and is excluded by default.
    # Volta/Turing (70/75) support F16 WMMA (m16n8k16); Ampere (86)+ supports
    # BF16 WMMA (m16n16k16). Add Pascal via -DLUCE_USER_CUDA_ARCHITECTURES
    # if needed (scalar fallback kernels compile for sm_60–69).
    # Blackwell consumer (120) and Thor
    # (110 on CUDA 13+) added when nvcc supports them. DGX Spark /
    # GB10 is compute capability 12.1 (121), added at CUDA 12.9+.
    if(LUCE_USER_CUDA_ARCHITECTURES)
        set(_luce_archs "${LUCE_USER_CUDA_ARCHITECTURES}")
    else()
        # WMMA (warp matrix multiply) requires sm_70+. Pascal (60–62) lacks
        # tensor cores and is excluded from the default arch list. Volta/Turing
        # (70/75) support F16 WMMA; Ampere (86)+ supports BF16 WMMA.
        set(_luce_archs "70;75;86")
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
            list(APPEND _luce_archs "120")
        endif()
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
            list(APPEND _luce_archs "110")
        endif()
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
            list(APPEND _luce_archs "121")
        endif()
    endif()
    # Keep the vendored ggml-cuda build aligned with the resolved dflash arch list.
    # Otherwise ggml may inherit CMake's compiler-default arch (for example sm_52),
    # which triggers massive first-request PTX JIT on newer GPUs even though
    # luce_common itself is compiled for the intended arch set.
    set(CMAKE_CUDA_ARCHITECTURES "${_luce_archs}" CACHE STRING "" FORCE)
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        if(LUCE_HIP_ARCHITECTURES)
            set(_luce_mixed_hip_archs "${LUCE_HIP_ARCHITECTURES}")
        elseif(AMDGPU_TARGETS)
            set(_luce_mixed_hip_archs "${AMDGPU_TARGETS}")
        else()
            set(_luce_mixed_hip_archs "gfx1151")
        endif()
        set(CMAKE_HIP_ARCHITECTURES "${_luce_mixed_hip_archs}" CACHE STRING "" FORCE)
    endif()
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    # User override precedence: -DLUCE_HIP_ARCHITECTURES → -DAMDGPU_TARGETS
    # → gfx1151 default (Strix Halo).
    if(LUCE_HIP_ARCHITECTURES)
        set(_luce_archs "${LUCE_HIP_ARCHITECTURES}")
    elseif(AMDGPU_TARGETS)
        set(_luce_archs "${AMDGPU_TARGETS}")
    else()
        set(_luce_archs "gfx1151")
    endif()
    # Make sure the HIP language picks up the resolved arch list.
    set(CMAKE_HIP_ARCHITECTURES "${_luce_archs}" CACHE STRING "" FORCE)
else()
    set(_luce_archs "")
endif()

# Consumer Blackwell workaround: skip sm_120→sm_120a replacement and FP4
# mmq kernels that can trigger illegal-instruction faults on consumer chips.
# Auto-enable only for SM 12.0. GB10 is SM 12.1 and must retain its native FP4
# path. Set LUCE_USE_BLACKWELL_CONSUMER_FIX=ON to force this behavior for
# a custom consumer architecture list.
option(LUCE_USE_BLACKWELL_CONSUMER_FIX
    "Enable ggml consumer-Blackwell workaround (skip sm_120→sm_120a, exclude FP4 mmq kernels)" OFF)
if(LUCE_USE_BLACKWELL_CONSUMER_FIX)
    set(_luce_is_consumer_blackwell ON)
endif()

if(LUCE_GPU_BACKEND STREQUAL "cuda" AND NOT DEFINED _luce_is_consumer_blackwell)
    set(_luce_is_consumer_blackwell OFF)
    # Iterate the resolved luce_common arch list, not raw CMAKE_CUDA_ARCHITECTURES,
    # which is empty on the default path (the project supplies its own list above).
    foreach(_arch IN LISTS _luce_archs)
        string(REGEX REPLACE "[^0-9]" "" _luce_arch_num "${_arch}")
        if(_luce_arch_num STREQUAL "120")
            set(_luce_is_consumer_blackwell ON)
            break()
        endif()
    endforeach()
endif()

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    # Keep auto-detection out of the cache so it is recomputed when a persistent
    # build directory changes architecture. Remove values auto-cached by older
    # dflash versions, while preserving ggml's own operator-facing cache option.
    if(DEFINED CACHE{GGML_CUDA_BLACKWELL_CONSUMER})
        get_property(_luce_blackwell_cache_help CACHE
            GGML_CUDA_BLACKWELL_CONSUMER PROPERTY HELPSTRING)
        if(_luce_blackwell_cache_help STREQUAL
               "Skip sm_12X→sm_12Xa for consumer Blackwell (no FP4)" OR
           _luce_blackwell_cache_help STREQUAL
               "Skip sm_120→sm_120a for consumer Blackwell (no FP4)")
            unset(GGML_CUDA_BLACKWELL_CONSUMER CACHE)
        endif()
        unset(_luce_blackwell_cache_help)
    endif()

    # The public dflash override takes precedence when enabled. Otherwise an
    # operator-provided ggml value is honored, and only an undefined value is
    # filled from architecture auto-detection.
    if(LUCE_USE_BLACKWELL_CONSUMER_FIX OR
       NOT DEFINED GGML_CUDA_BLACKWELL_CONSUMER)
        set(GGML_CUDA_BLACKWELL_CONSUMER ${_luce_is_consumer_blackwell})
    endif()
    # Record the resolved state for CI without changing ggml's operator-facing
    # cache option.
    set(LUCE_EFFECTIVE_BLACKWELL_CONSUMER
        ${GGML_CUDA_BLACKWELL_CONSUMER} CACHE INTERNAL
        "Resolved consumer-Blackwell workaround state" FORCE)
endif()

if(WIN32)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Static ggml on Windows (internal CUDA symbols not dllexported)" FORCE)
endif()

if(WIN32 AND NOT CMAKE_ASM_COMPILER)
    set(CMAKE_ASM_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "" FORCE)
endif()

# Resolve GPU runtime packages before creating the ggml targets so their build
# rpaths include non-system toolkit installations. This matters when a peer
# module is loaded with dlopen and cannot inherit link-time search paths from
# the primary executable.
if(LUCE_GPU_BACKEND STREQUAL "cuda" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    find_package(CUDAToolkit REQUIRED)
    if(UNIX AND CUDAToolkit_LIBRARY_DIR)
        list(APPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
        list(APPEND CMAKE_INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    endif()
endif()
# Use only the ggml subtree of llama.cpp (skip libllama). Mixed builds need a
# shared ggml core for the isolated peer module, but that requirement belongs
# only to this sub-build. Restoring the previous value prevents a reused build
# directory from silently changing ordinary builds after mixed mode is turned
# off.
if(LUCE_MIXED_GGML_SHARED)
    set(_luce_build_shared_libs_was_defined OFF)
    if(DEFINED BUILD_SHARED_LIBS)
        set(_luce_build_shared_libs_was_defined ON)
        set(_luce_saved_build_shared_libs "${BUILD_SHARED_LIBS}")
    endif()
    set(BUILD_SHARED_LIBS ON)
endif()
add_subdirectory(deps/llama.cpp/ggml EXCLUDE_FROM_ALL)

option(LUCE_DS4_MIX_CONVERTER
    "Build the CPU-only DeepSeek-V4 safetensors to MIX GGUF converter" ON)
# The Docker build contexts do not copy server/tools.
if(LUCE_DS4_MIX_CONVERTER AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ds4_mix_converter/ds4_mix_converter.cpp")
    add_executable(ds4_mix_converter
        tools/ds4_mix_converter/ds4_mix_converter.cpp)
    target_include_directories(ds4_mix_converter PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfp4)
    target_link_libraries(ds4_mix_converter PRIVATE
        ggml-base nlohmann_json::nlohmann_json)
    if(UNIX)
        target_link_libraries(ds4_mix_converter PRIVATE m)
    endif()
endif()

if(LUCE_MIXED_GGML_SHARED)
    if(_luce_build_shared_libs_was_defined)
        set(BUILD_SHARED_LIBS "${_luce_saved_build_shared_libs}")
    else()
        unset(BUILD_SHARED_LIBS)
    endif()
    unset(_luce_saved_build_shared_libs)
    unset(_luce_build_shared_libs_was_defined)
endif()

if(LUCE_GPU_BACKEND STREQUAL "hip" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    # The vendored ggml HIP shim still uses a few CUDA spellings that are not
    # mapped in this upstream snapshot. Keep the compatibility layer in this
    # repo so the build stays reproducible from a clean checkout.
    target_compile_definitions(ggml-hip PRIVATE
        cublasSgemmStridedBatched=hipblasSgemmStridedBatched
        cudaStreamCaptureStatus=hipStreamCaptureStatus
        cudaStreamCaptureStatusNone=hipStreamCaptureStatusNone
        cudaStreamIsCapturing=hipStreamIsCapturing
    )
    target_include_directories(ggml-hip BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/hip_compat)
    # HIP's clang driver otherwise finds Ubuntu's older libamdhip64 before the
    # configured ROCm runtime when it expands --hip-link.
    get_filename_component(_luce_hip_runtime_dir "${hip_DIR}/../.." ABSOLUTE)
    add_link_options("-L${_luce_hip_runtime_dir}")

    if(GGML_HIP_ROCWMMA_FATTN)
        # rocWMMA >= 2.0 makes the RDNA4 WMMA operand layouts usable through
        # the library API. Off by default: the flag switches every fattn
        # dispatch below head 256 on RDNA3/RDNA4, so it is a build-level
        # numerical surface change, not a runtime toggle.
        find_path(GGML_HIP_ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp
            HINTS "${_luce_rocm_root}/include" /opt/rocm/include
            NO_DEFAULT_PATH)
        if(NOT GGML_HIP_ROCWMMA_INCLUDE_DIR)
            message(FATAL_ERROR
                "GGML_HIP_ROCWMMA_FATTN=ON but rocwmma/rocwmma.hpp not found. "
                "Install rocwmma (e.g. `sudo apt install rocwmma` on Debian/Ubuntu).")
        endif()
        target_compile_definitions(ggml-hip PRIVATE GGML_HIP_ROCWMMA_FATTN)
        target_include_directories(ggml-hip PRIVATE ${GGML_HIP_ROCWMMA_INCLUDE_DIR})
    endif()
endif()

if(LUCE_ENABLE_MIXED_CUDA_HIP)
    # CUDA and HIP are compiled from the same ggml-cuda implementation and
    # therefore share C++ typeinfo, vtable, template, and data-symbol names.
    # Bind every definition in the secondary module locally: limiting this to
    # functions still permits the primary runtime's pool/vtable state to
    # interpose and hand an allocation to the wrong vendor kernel.
    if(LUCE_GPU_BACKEND STREQUAL "cuda")
        target_link_options(ggml-hip PRIVATE "LINKER:-Bsymbolic")
    else()
        target_link_options(ggml-cuda PRIVATE "LINKER:-Bsymbolic")
    endif()
endif()

if(LUCE_GPU_BACKEND STREQUAL "hip" OR
   LUCE_ENABLE_MIXED_CUDA_HIP)
    # The ggml HIP subdirectory establishes ROCm's package search roots.
    find_package(hip REQUIRED)
endif()

# ─── luce_common static library ──────────────────────────────────────

set(LUCE_SRC_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/draft
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35moe
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bailingmoe3
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen4exp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/laguna
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen3
    ${CMAKE_CURRENT_SOURCE_DIR}/src/pflash
    ${CMAKE_CURRENT_SOURCE_DIR}/src/gemma4
    ${CMAKE_CURRENT_SOURCE_DIR}/src/deepseek4
    ${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2
    ${CMAKE_CURRENT_SOURCE_DIR}/src/server
)

add_library(luce_common STATIC
    src/errors.cpp
    src/qwen35/gguf_target_loader.cpp
    src/qwen35/qwen35_target_graph.cpp
    src/qwen35/qwen35_roctx.cpp
    src/bailingmoe3/bailingmoe3_loader.cpp
    src/bailingmoe3/bailingmoe3_graph.cpp
    src/bailingmoe3/bailingmoe3_backend.cpp
    src/qwen4exp/qwen4exp_loader.cpp
    src/qwen4exp/qwen4exp_cache.cpp
    src/qwen4exp/qwen4exp_graph.cpp
    src/qwen4exp/qwen4exp_batch_engine.cpp
    src/qwen4exp/qwen4exp_backend.cpp
    src/qwen4exp/qwen4exp_backend_images.cpp
    src/qwen4exp/qwen4exp_hot.cpp
    src/inkling2/inkling2_loader.cpp
    src/inkling2/inkling2_cache.cpp
    src/inkling2/inkling2_kvflash.cpp
    src/inkling2/inkling2_slot_state.cpp
    src/inkling2/inkling2_graph.cpp
    src/inkling2/inkling2_2dsd_draft.cpp
    src/inkling2/inkling2_2dsd_graph.cpp
    src/inkling2/inkling2_2dsd_executor.cpp
    src/inkling2/inkling2_seq_engine.cpp
    src/inkling2/inkling2_backend.cpp
    src/common/parallel_upload.cpp
    src/draft/draft_gguf_loader.cpp
    src/draft/draft_safetensors_loader.cpp
    src/draft/draft_graph.cpp
    src/pflash/pflash_selection.cpp
    src/pflash/pflash_request_probe.cpp
    src/pflash/pflash_query_candidates.cpp
    src/pflash/pflash_scoring_resume.cpp
    src/pflash/pflash_session_offload.cpp
    src/pflash/pflash_drafter.cpp
    src/pflash/pflash_compress.cpp
    src/pflash/pflash_seg_kcos.cpp
    src/pflash/pflash_seg_reranker.cpp
    src/pflash/pflash_window.cpp
    src/pflash/qwen35_drafter.cpp
    src/pflash/qwen35_loader.cpp
    src/pflash/kvflash_drafter_scorer.cpp
    src/qwen3/qwen3_loader.cpp
    src/qwen3/qwen3_backend.cpp
    src/qwen3/qwen3_daemon.cpp
    src/gemma4/gemma4_loader.cpp
    src/gemma4/gemma4_graph.cpp
    src/gemma4/gemma4_backend.cpp
    src/gemma4/gemma4_daemon.cpp
    src/gemma4/gemma4_dflash_target.cpp
    src/gemma4/gemma4_layer_split_adapter.cpp
    # DeepSeek V4 Flash target arch (and V4.1 Flash)
    src/deepseek4/deepseek4_loader.cpp
    src/deepseek4/deepseek4_graph.cpp
    src/deepseek4/deepseek4_candidates.cpp
    src/deepseek4/deepseek4_engram.cpp
    src/deepseek4/deepseek4_engram_apply.cpp
    src/deepseek4/deepseek4_snapshot.cpp
    src/deepseek4/deepseek4_roctx.cpp
    src/deepseek4/deepseek4_paged_cache.cpp
    src/deepseek4/deepseek4_batch_engine.cpp
    src/deepseek4/deepseek4_backend.cpp
    src/deepseek4/deepseek4_daemon.cpp
    src/deepseek4/deepseek4_layer_split_adapter.cpp
    src/deepseek4/deepseek4_target_shard_ipc_daemon.cpp
    src/deepseek4/deepseek4_dspark.cpp
    src/deepseek4/deepseek4_dspark_spec.cpp
    src/deepseek4/deepseek4_cluster.cpp
    src/deepseek4/deepseek4_vision.cpp
    src/common/gpu_page_pool.cpp
    src/common/host_stream_flag.cpp
    src/common/vision/image_decode.cpp
    src/common/vision/image_resize.cpp
    src/common/vision/mmproj_file.cpp
    src/deepseek4/deepseek4_vision_preprocess.cpp
    src/deepseek4/deepseek4_image_prompt.cpp
    src/deepseek4/deepseek4_image_assembly.cpp
    src/deepseek4/deepseek4_image_admission.cpp
    src/deepseek4/deepseek4_image_policy.cpp
    src/server/image_input.cpp
    src/flashprefill_q8.cpp
    src/kv_quant.cpp
    src/delta_net_chunked.cpp
    src/delta_net_specla.cpp
    # Laguna-XS.2 (Poolside) target arch
    src/laguna/laguna_target_loader.cpp
    src/laguna/laguna_target_graph.cpp
    src/laguna/laguna_daemon.cpp
    src/laguna/laguna_backend.cpp
    src/laguna/laguna_layer_split_adapter.cpp
    src/laguna/laguna_dflash_target.cpp
    src/common/backend_ipc.cpp
    src/common/dynamic_backend.cpp
    src/common/domino_head.cpp
    src/common/dspark_head.cpp
    src/common/dflash/dflash2_head.cpp
    src/common/dflash/dflash2_batch.cpp
    src/common/target_shard_ipc.cpp
    src/common/target_shard_ipc_daemon.cpp
    src/common/dflash/dflash_feature_ring.cpp
    src/common/dflash/dflash_capture.cpp
    src/common/dflash/dflash_draft_ipc.cpp
    src/common/dflash/dflash_draft_ipc_daemon.cpp
    src/common/pflash_drafter_ipc.cpp
    src/common/dflash/dflash_draft_graph.cpp
    src/common/dflash/dflash_draft_kv.cpp
    src/common/draft_swa.cpp
    src/common/dflash/dflash_spec_decode.cpp
    src/common/batching/paged_kv_pool.cpp
    src/common/batching/batch_slot_manager.cpp
    src/common/batching/paged_kv_offload.cpp
    src/common/batching/kv_slot_residency.cpp
    src/common/layer_split_backend.cpp
    src/common/layer_split_runtime.cpp
    src/qwen35/graph_builders.cpp
    src/qwen35moe/qwen35moe_ffn.cpp
    src/qwen35moe/qwen35moe_backend.cpp
    src/qwen35moe/qwen35moe_daemon.cpp
    src/qwen35moe/qwen35moe_pipelined_decode.cpp
    # ── Common MoE hybrid infrastructure ──
    src/common/moe_hybrid_placement.cpp
    src/common/moe_hybrid_routing_stats.cpp
    src/common/moe_hybrid_storage.cpp
    src/common/spark_corpus.cpp
    src/common/moe_hybrid_ffn_eval.cpp
    src/common/moe_hybrid_expert_cache.cpp
    src/common/platform_io.cpp
    src/common/tensor_file_reader.cpp
    src/common/moe_hybrid_stream.cpp
    src/common/moe_expert_compute.cpp
    src/common/moe_expert_compute_cpu.cpp
    src/common/moe_expert_compute_ipc.cpp
    src/common/moe_hybrid_swap_manager.cpp
    src/common/moe_routing_collector.cpp
    src/qwen35/layer_split_forward.cpp
    src/qwen35/qwen35_target_shard_ipc.cpp
    src/qwen35/qwen35_target_shard_ipc_daemon.cpp
    src/qwen35/layer_split_daemon.cpp
    src/qwen35/qwen35_backend.cpp
    src/qwen35/qwen35_backend_images.cpp
    src/qwen35/qwen35_image_prompt.cpp
    src/qwen35/qwen35_vision.cpp
    src/qwen35/qwen35_tensor_parallel.cpp
    src/qwen35/batching/qwen35_batch_engine.cpp
    src/qwen35/qwen35_layer_split_adapter.cpp
    src/qwen35/qwen35_dflash_target.cpp
    src/qwen35/qwen35_layer_split_dflash_target.cpp
    src/qwen35/layer_split_daemon_loop.cpp
    src/qwen35/qwen35_daemon.cpp
    src/common/sampler.cpp
    src/common/gbnf.cpp
    src/common/output_constraint.cpp
    src/common/backend_precision.cpp
    src/common/daemon_loop.cpp
    src/common/gguf_inspect.cpp
    src/common/lora.cpp
    src/common/backend_plan.cpp
    src/common/backend_factory.cpp
    src/common/feature_gate.cpp
    src/placement/placement_config.cpp
    src/placement/device_select.cpp
    # Expert-parallel cluster runtime. GPU-free parts are always compiled;
    # cluster_comm.cpp's RCCL half and fast_reduce.cpp's RDMA half are under
    # LUCE_CLUSTER.
    src/cluster/cluster_config.cpp
    src/cluster/cluster_protocol.cpp
    src/cluster/cluster_control.cpp
    src/cluster/cluster_comm.cpp
    src/cluster/fast_reduce.cpp
    src/cluster/cluster_expert_placement.cpp
    src/cluster/cluster_decision_hooks.cpp
    src/cluster/cluster_head_backend.cpp
    src/cluster/cluster_worker_main.cpp
    src/common/layer_split_utils.cpp
    src/common/ddtree.cpp
    src/common/peer_access.cpp
    src/engine/luce_engine.cpp
    # ── Server components (tokenizer, chat template) ──
    src/server/tokenizer.cpp
    src/server/chat_template.cpp
    src/server/chat_codec.cpp
    src/server/tool_parser.cpp
    src/server/json_schema_grammar.cpp
    src/server/tool_hint.cpp
    src/server/tool_memory.cpp
    src/server/tool_checks.cpp
    src/server/pflash_unified.cpp
    src/server/response_error.cpp
    src/server/sse_emitter.cpp
    src/common/kv/chat_boundaries.cpp
    src/common/kv/checkpoint_store.cpp
    src/common/kv/cuts.cpp
    src/common/kv/kv_cache.cpp
    src/common/kv/shared_prefixes.cpp
    src/common/kv/prefix_pins.cpp
    src/common/kv/prefix_hash.cpp
    src/common/kv/prefix_cache.cpp
    src/server/pin_friendly_prompt.cpp
    src/common/kv/disk_prefix_cache.cpp
    src/common/kv/disk_store.cpp
    # ── Jinja chat-template engine (vendored under deps/llama.cpp/common/) ──
    # Used by render_chat_template_jinja() to support --chat-template-file
    # in luce_server. Mirrors llama.cpp's common_chat_template plumbing.
    # unicode.cpp supplies common_parse_utf8_codepoint() used by jinja's
    # value.cpp tojson() and is otherwise self-contained.
    deps/llama.cpp/common/jinja/lexer.cpp
    deps/llama.cpp/common/jinja/parser.cpp
    deps/llama.cpp/common/jinja/runtime.cpp
    deps/llama.cpp/common/jinja/value.cpp
    deps/llama.cpp/common/jinja/string.cpp
    deps/llama.cpp/common/jinja/caps.cpp
    deps/llama.cpp/common/unicode.cpp
)
# BSA (Block-Sparse Attention) backs the speculative-prefill drafter scoring
# path. Default ON so prefill is fast out of the box. Turn OFF if you don't
# run the spec-prefill stack or are building without CUDA BF16 WMMA support
# (cutlass BSA kernels need sm_80+; the auto-detect below also disables BSA on
# legacy CUDA arches).
if(NOT DEFINED LUCE_ENABLE_BSA)
    set(LUCE_ENABLE_BSA ON)
endif()
if(LUCE_GPU_BACKEND STREQUAL "hip" AND LUCE_ENABLE_BSA AND NOT LUCE_HIP_SM80_EQUIV)
    message(STATUS
        "BSA on HIP is backed by the rocWMMA sparse-FA kernel (Phase 2). "
        "Build with -DLUCE_HIP_SM80_EQUIV=ON to enable; disabling BSA for this Phase 1 HIP build.")
    set(LUCE_ENABLE_BSA OFF)
endif()

# Apply the arch list to local sources. HIP builds pass CMAKE_HIP_ARCHITECTURES
# through to the HIP toolchain/ggml backend and optionally build rocWMMA kernels.
if(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_sources(luce_common PRIVATE
        src/cuda_cross_device_copy.cpp
        src/deepseek4/deepseek4_hc_cuda.cu)
    set_target_properties(luce_common PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
    list(GET _luce_archs 0 _luce_cuda_min_sm)
    # Strip any trailing 'a' suffix (e.g. "121a" -> "121")
    string(REGEX REPLACE "[^0-9]" "" _luce_cuda_min_sm "${_luce_cuda_min_sm}")
    target_compile_definitions(luce_common PRIVATE
        LUCE_BACKEND_CUDA=1
        LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm}
        LUCE_MIN_SM=${_luce_cuda_min_sm})
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        target_compile_definitions(luce_common PRIVATE
            LUCE_BACKEND_MIXED=1)
    endif()
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    target_sources(luce_common PRIVATE src/deepseek4/deepseek4_hc_cuda.cu)
    set_source_files_properties(src/deepseek4/deepseek4_hc_cuda.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(luce_common PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
    target_compile_definitions(luce_common PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
    if(WIN32)
        target_compile_definitions(luce_common PRIVATE NOMINMAX)
    endif()
    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        target_compile_definitions(luce_common PRIVATE
            LUCE_BACKEND_MIXED=1)
    endif()
    # hip_compat shim is needed by ALL luce_common sources (peer_access.cpp,
    # dflash_feature_ring.cpp, flashprefill.cpp), not just the SM80_EQUIV path.
    target_include_directories(luce_common PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
    if(LUCE_CLUSTER)
        # RCCL communicator plus the f32<->bf16 kernels behind
        # allreduce_sum_bf16_compressed.
        find_package(rccl REQUIRED)
        target_sources(luce_common PRIVATE src/cluster/cluster_comm_kernels.cu)
        set_source_files_properties(src/cluster/cluster_comm_kernels.cu PROPERTIES LANGUAGE HIP)
        target_link_libraries(luce_common PUBLIC roc::rccl)
        # Lean decode all-reduce over raw RDMA (stream wait/write flags, no RCCL kernel).
        find_library(LUCE_IBVERBS_LIB ibverbs REQUIRED)
        target_sources(luce_common PRIVATE src/cluster/fast_reduce_kernels.cu)
        set_source_files_properties(src/cluster/fast_reduce_kernels.cu PROPERTIES LANGUAGE HIP)
        target_link_libraries(luce_common PUBLIC ${LUCE_IBVERBS_LIB})
    endif()
endif()

if(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_link_libraries(luce_common PUBLIC CUDA::cudart)
elseif(LUCE_GPU_BACKEND STREQUAL "hip")
    target_link_libraries(luce_common PUBLIC hip::host)
endif()

# FlashPrefill custom kernels.
#   - CUDA sm_80+: BF16 WMMA (m16n16k16) + cp.async — flashprefill_kernels.cu
#   - CUDA sm_70–sm_79 (Volta/Turing): F16 WMMA (m16n8k16), cooperative loads — flashprefill_f16.cu
#   - CUDA sm_60–sm_69 (Pascal): scalar F16, no tensor cores — flashprefill_scalar.cu
#   - HIP Phase 1 (default): ggml q8 fallback, no custom kernels.
#   - HIP Phase 2 (LUCE_HIP_SM80_EQUIV=ON): rocWMMA-native kernels.
# The dispatch in flashprefill.h checks buffer type at runtime:
#   BF16 buffers → bf16 WMMA kernel; F16 buffers → f16 WMMA kernel; else → ggml FA.
if(LUCE_GPU_BACKEND STREQUAL "hip")
    # rms_norm_hip.cu is needed by the HIP chunk-B graph path regardless of SM80_EQUIV.
    target_sources(luce_common PRIVATE src/rms_norm_hip.cu)
    set_source_files_properties(src/rms_norm_hip.cu PROPERTIES LANGUAGE HIP)
    # GPU draft top-K + log-prob kernel (DFlash). The shared body in
    # geometric_draft_topk_cuda.cu compiles unchanged for HIP through the
    # hip_compat <cuda_runtime.h> shim, so it is added directly with LANGUAGE HIP
    # (same shared-.cu pattern as deepseek4_hc_cuda.cu above — no separate HIP
    # translation unit). This makes LUCE_GPU_DRAFT_TOPK a real path on ROCm
    # instead of a no-op, so AMD stops paying the per-step vocab x n_tokens D2H +
    # CPU heap extract. The hip_compat include dir is already on luce_common.
    target_sources(luce_common PRIVATE src/common/geometric_draft_topk_cuda.cu)
    set_source_files_properties(src/common/geometric_draft_topk_cuda.cu
        PROPERTIES LANGUAGE HIP)
    # Fused SpecLA accepted-state commit (one launch for all delta layers).
    target_sources(luce_common PRIVATE src/common/specla_commit_cuda.cu)
    set_source_files_properties(src/common/specla_commit_cuda.cu
        PROPERTIES LANGUAGE HIP)
    # Fused exact chunk-mass kernel for the KVFlash GPU scorer (Amendment 10); same shared-.cu pattern.
    target_sources(luce_common PRIVATE
        src/common/kvflash_fused_mass_cuda.cu
        src/common/kvflash_paged_transfer_cuda.cu)
    set_source_files_properties(
        src/common/kvflash_fused_mass_cuda.cu
        src/common/kvflash_paged_transfer_cuda.cu
        PROPERTIES LANGUAGE HIP)
    # Segment mean-key and adjacent-cosine kernel for the PFlash segment reranker.
    target_sources(luce_common PRIVATE src/pflash/pflash_seg_kcos_cuda.cu)
    set_source_files_properties(src/pflash/pflash_seg_kcos_cuda.cu PROPERTIES LANGUAGE HIP)
    # PUBLIC so test consumers (test_dflash / test_draft_topk_cuda) also take the
    # GPU draft top-K path instead of the CPU fallback.
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_DRAFT_TOPK=1)
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_KVFLASH_FUSED_MASS=1)
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_PFLASH_SEG_KCOS=1)
    if(LUCE_HIP_SM80_EQUIV)
        find_path(LUCE_ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp
            HINTS "${_luce_rocm_root}/include" /opt/rocm/include
            NO_DEFAULT_PATH)
        if(NOT LUCE_ROCWMMA_INCLUDE_DIR)
            message(FATAL_ERROR
                "LUCE_HIP_SM80_EQUIV=ON but rocwmma/rocwmma.hpp not found. "
                "Install rocwmma (e.g. `sudo apt install rocwmma` on Debian/Ubuntu, "
                "or fetch headers from https://github.com/ROCm/rocWMMA), or rebuild "
                "with -DLUCE_HIP_SM80_EQUIV=OFF (uses the slower q8 fallback).")
        endif()
        target_sources(luce_common PRIVATE
            src/flashprefill_kernels.hip.cu
            src/flashprefill_select.cpp
            src/flashprefill.cpp)
        set_source_files_properties(src/flashprefill_kernels.hip.cu
            PROPERTIES LANGUAGE HIP)
        target_include_directories(luce_common PRIVATE
            ${LUCE_ROCWMMA_INCLUDE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_FLASHPREFILL=1
            LUCE_CUDA_MIN_SM=80)
        message(STATUS "luce: HIP Phase 2 - rocWMMA flashprefill kernels enabled")
    else()
        message(STATUS "luce: HIP Phase 1 - ggml q8 fallback for flashprefill")
    endif()
elseif(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_sources(luce_common PRIVATE
        src/flashprefill_select.cpp
        src/flashprefill.cpp
        src/common/geometric_draft_topk_cuda.cu
        src/common/specla_commit_cuda.cu
        src/common/kvflash_fused_mass_cuda.cu
        src/common/kvflash_paged_transfer_cuda.cu
        src/pflash/pflash_seg_kcos_cuda.cu)
    # PUBLIC so consumers (e.g. the test_dflash executable) also see the macro
    # and take the GPU draft top-K path instead of the CPU fallback. Same macro
    # name as the HIP branch above (backend-neutral).
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_DRAFT_TOPK=1)
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_KVFLASH_FUSED_MASS=1)
    target_compile_definitions(luce_common PUBLIC LUCE_HAVE_PFLASH_SEG_KCOS=1)
    # GPU port of the sample_logits chain. Compiled in by default; the path is
    # then opted into at runtime via the LUCE_GPU_SAMPLE env var. Turn the
    # whole thing off at configure time with -DLUCE_GPU_SAMPLER=OFF.
    option(LUCE_GPU_SAMPLER "Build the CUDA sample_logits path" ON)
    if(LUCE_GPU_SAMPLER)
        target_sources(luce_common PRIVATE src/common/geometric_sampler_cuda.cu)
        # PUBLIC so the backends and test executables that call sample_logits()
        # also compile their GPU dispatch branch.
        target_compile_definitions(luce_common PUBLIC LUCE_HAVE_GPU_SAMPLER=1)
    endif()
    # Multi-arch: scan all resolved arches and compile every applicable
    # flashprefill kernel variant.  This lets a single binary run on mixed
    # GPUs (e.g. Volta sm_70 + Pascal sm_61) without "no kernel image" errors.
    set(_luce_has_sm80 OFF)
    set(_luce_has_sm70 OFF)
    set(_luce_has_sm60 OFF)
    foreach(_arch IN LISTS _luce_archs)
        string(REGEX REPLACE "[^0-9]" "" _arch_num "${_arch}")
        if(_arch_num GREATER_EQUAL 80)
            set(_luce_has_sm80 ON)
        endif()
        if(_arch_num GREATER_EQUAL 70 AND _arch_num LESS 80)
            set(_luce_has_sm70 ON)
        endif()
        if(_arch_num GREATER_EQUAL 60 AND _arch_num LESS 70)
            set(_luce_has_sm60 ON)
        endif()
    endforeach()
    # Also honour the single-arch path (min_sm) so non-multi builds keep
    # their existing behaviour when only one tier matches.
    if(_luce_cuda_min_sm GREATER_EQUAL 80)
        set(_luce_has_sm80 ON)
    elseif(_luce_cuda_min_sm GREATER_EQUAL 70)
        set(_luce_has_sm70 ON)
    elseif(_luce_cuda_min_sm GREATER_EQUAL 60)
        set(_luce_has_sm60 ON)
    endif()

    if(_luce_has_sm80)
        target_sources(luce_common PRIVATE
            src/flashprefill_kernels.cu)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_CUDA_WMMA_FLASHPREFILL=1
            LUCE_HAVE_SM80_FLASHPREFILL=1)
        # BF16 WMMA kernels require sm_80+.  Restrict compilation to those
        # arches so nvcc never instantiates m16n16k16 BF16 WMMA on Volta/Pascal.
        set_source_files_properties(src/flashprefill_kernels.cu PROPERTIES
            CUDA_ARCHITECTURES "80;86;90;100;110;120;121")
    endif()
    if(_luce_has_sm70)
        target_sources(luce_common PRIVATE src/flashprefill_f16.cu)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_CUDA_WMMA_FLASHPREFILL=1
            LUCE_HAVE_VOLTA_FLASHPREFILL=1)
        # F16 WMMA kernels require sm_70+.  Restrict compilation to Volta/Turing
        # so nvcuda::wmma is never instantiated for Pascal (sm_60-69).
        set_source_files_properties(src/flashprefill_f16.cu PROPERTIES
            CUDA_ARCHITECTURES "70;75")
    endif()
    if(_luce_has_sm60)
        target_sources(luce_common PRIVATE src/flashprefill_scalar.cu)
        target_compile_definitions(luce_common PRIVATE
            LUCE_HAVE_CUDA_SCALAR_FLASHPREFILL=1
            LUCE_HAVE_PASCAL_FLASHPREFILL=1)
        # Best-effort narrowing for CMake versions/toolchains that honor
        # per-source CUDA_ARCHITECTURES; flashprefill_scalar.cu also keeps
        # its kernels visible in newer arch passes so default fatbinary builds
        # do not end up with host launchers but missing device symbols.
        set_source_files_properties(src/flashprefill_scalar.cu PROPERTIES
            CUDA_ARCHITECTURES "60;61;62")
    endif()
endif()

# BSA needs sm_80+ (FA-2 derived kernel uses BF16 tensor cores). Auto-disable
# on legacy arches with a clear message instead of failing the link.
if(LUCE_GPU_BACKEND STREQUAL "hip" AND LUCE_ENABLE_BSA AND NOT LUCE_HIP_SM80_EQUIV)
    message(WARNING
        "LUCE_ENABLE_BSA=ON requested with LUCE_GPU_BACKEND=hip; "
        "disabling BSA because the bundled implementation is CUDA/CUTLASS-only. "
        "Build with -DLUCE_HIP_SM80_EQUIV=ON to enable the rocWMMA HIP BSA path.")
    set(LUCE_ENABLE_BSA OFF)
endif()
if(LUCE_ENABLE_BSA)
    foreach(_arch IN LISTS _luce_archs)
        if(_arch LESS 80)
            message(WARNING
                "LUCE_ENABLE_BSA=ON requested but CUDA_ARCHITECTURES contains '${_arch}' (<80); "
                "disabling BSA (the spec-prefill path will fall back to the WMMA kernel).")
            set(LUCE_ENABLE_BSA OFF)
            break()
        endif()
    endforeach()
endif()
# BSA on CUDA also requires the Block-Sparse-Attention submodule (with bundled cutlass).
# Existing users who `git pull` without `--recurse-submodules` would otherwise
# hit a missing-header compile error — auto-disable here with a clear message.
if(LUCE_ENABLE_BSA AND LUCE_GPU_BACKEND STREQUAL "cuda" AND NOT EXISTS
   "${CMAKE_CURRENT_SOURCE_DIR}/deps/Block-Sparse-Attention/csrc/cutlass/include/cutlass/numeric_types.h")
    message(WARNING
        "LUCE_ENABLE_BSA=ON requested but the Block-Sparse-Attention submodule "
        "is missing or its bundled cutlass is not initialized. Run "
        "`git submodule update --init --recursive` to enable the BSA spec-prefill "
        "path. Disabling BSA for this build.")
    set(LUCE_ENABLE_BSA OFF)
endif()
if(LUCE_ENABLE_BSA)
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        # HIP BSA: backed by our rocWMMA sparse-FA kernel; no CUTLASS needed.
        target_sources(luce_common PRIVATE src/bsa_launcher_hip.cu)
        set_source_files_properties(src/bsa_launcher_hip.cu PROPERTIES LANGUAGE HIP)
    else()
        target_sources(luce_common PRIVATE src/bsa_fwd_inst.cu src/bsa_launcher.cu)
    endif()
endif()

target_include_directories(luce_common
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${LUCE_SRC_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
        # Jinja chat-template engine (lexer/parser/runtime/value/string/caps)
        # vendored under llama.cpp/common for --chat-template-file support.
        # nlohmann_json is already linked PUBLIC (used by jinja/value.cpp).
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/common
)
if(LUCE_GPU_BACKEND STREQUAL "cuda")
    target_include_directories(luce_common PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
if(LUCE_ENABLE_BSA)
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        # HIP path: bsa_launcher_hip.cu only needs LUCE_HAVE_BSA + the
        # hip_compat shim (which the Phase 2 block above already adds).
        target_compile_definitions(luce_common PRIVATE LUCE_HAVE_BSA=1)
    else()
        target_include_directories(luce_common PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/bsa_stubs
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/Block-Sparse-Attention/csrc/cutlass/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/Block-Sparse-Attention/csrc/block_sparse_attn/src)
        target_compile_options(luce_common PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        target_compile_definitions(luce_common PRIVATE FLASHATTENTION_DISABLE_DROPOUT FLASH_NAMESPACE=flash LUCE_HAVE_BSA=1)
        # MSVC's <cmath> hides POSIX M_* macros (M_LOG2E etc.) unless _USE_MATH_DEFINES
        # is set before any cmath include. BSA's softmax.h relies on M_LOG2E; define
        # globally on the target so it precedes every TU's first <cmath> include.
        if(WIN32)
            target_compile_definitions(luce_common PRIVATE _USE_MATH_DEFINES)
        endif()
    endif()
endif()

# JPEG and PNG decoders for image input (common/vision/image_decode). They are
# downloaded at build time; an offline or text-only build can turn them off and
# image requests are then refused.
option(LUCE_IMAGE_CODECS "Download and build the JPEG/PNG decoders for image input" ON)
if(LUCE_IMAGE_CODECS)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImageCodecs.cmake")
    install(FILES cmake/ImageCodecs.NOTICES.md
        DESTINATION share/licenses/image-codecs
        RENAME THIRD_PARTY_NOTICES.md)
    install(FILES "${IMAGE_CODEC_JPEG_SOURCE_DIR}/LICENSE.md"
                  "${IMAGE_CODEC_JPEG_SOURCE_DIR}/README.ijg"
        DESTINATION share/licenses/image-codecs/libjpeg-turbo
        OPTIONAL)
    set(_luce_image_codec_libs image_codec_jpeg image_codec_png)
else()
    set(_luce_image_codec_libs)
    target_compile_definitions(luce_common PRIVATE LUCE_NO_IMAGE_CODECS)
endif()

target_link_libraries(luce_common
    PUBLIC
        ggml
        ${LUCE_GGML_BACKEND_TARGET}
        ggml-base
        nlohmann_json::nlohmann_json
    PRIVATE
        ${_luce_image_codec_libs}
        ${CMAKE_DL_LIBS}
)
# OpenMP for parallel MoE expert compute kernel (saturate memory bandwidth).
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(luce_common PRIVATE OpenMP::OpenMP_CXX)
endif()

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
     target_compile_options(luce_common PRIVATE
         $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -Wno-unused-function>
     )
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
     target_compile_options(luce_common PRIVATE
         $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive->
     )
endif()

# PFlash phase-split harness

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/pflash/pflash_daemon.cpp")
    add_executable(pflash_daemon test/pflash/pflash_daemon.cpp)
    target_include_directories(pflash_daemon PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_link_libraries(pflash_daemon PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    if(LUCE_GPU_BACKEND STREQUAL "cuda")
        target_link_libraries(pflash_daemon PRIVATE CUDA::cudart)
    else()
        target_link_libraries(pflash_daemon PRIVATE hip::host)
    endif()
endif()

# ─── Tests (numerics vs oracle) ────────────────────────────────────

option(LUCE_TESTS "Build numerics tests" ON)
option(LUCE_SERVER "Build luce_server + backend_ipc_daemon" ON)
if(LUCE_TESTS)
    function(luce_add_ggml_gpu_executable target source)
        add_executable(${target} ${source})
        target_link_libraries(${target} PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            target_link_libraries(${target} PRIVATE CUDA::cudart)
        else()
            target_link_libraries(${target} PRIVATE hip::host)
        endif()
        target_include_directories(${target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
    endfunction()

    set(_raw_unit_test_targets)
    enable_testing()

    # Test sources live under test/{unit,smoke,bench,pflash}/ while the shared
    # helpers (CppUnitTestFramework.hpp, host_check.h, ...) stay at test/.
    # Put the helper dir on every test target's include path.
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/test)

    # ─── CPU-safe subset ─────────────────────────────────────────────
    # Tests that build and pass on a GPU-less hosted runner carry the ctest
    # label `cpu`; `make check-cpu` builds exactly their binaries and runs
    # `ctest -L cpu`, which is what the hosted CI job does. To add a test to
    # that subset, list it here: its ctest name for a plain test, or its
    # target for a CppUnit binary (every discovered case is labeled). Tests
    # registered by hand (test_server_unit, batched_gdn_cpu, the server_unit_*
    # script tests) set the label at their add_test site.
    set(_luce_cpu_ctest_names
        deepseek4_unit
        test_batch_slot_manager
        test_batch_engine_contract
        test_batch_plan
        test_batching_templates
        test_client_send_buffer
        test_ds4_mix_fitter
        test_ds4v_image_assembly
        test_ds4v_image_integration
        test_ds4v_image_policy
        test_ds4v_image_prompt
        test_ds41v_image
        test_ds41v_vision
        test_ds4_mix_converter
        test_deepseek4_roctx
        test_qwen35_roctx
        test_qwen35_image)
    set(_luce_cpu_cppunit_targets
        test_feature_gate
        test_cluster_unit
        test_platform_compat
        test_paged_kv_pool
        test_batching_dst
        test_blocking_row_pool
        test_rope_tail
        test_kernel_qualification_core
        test_cuda_copy_batch
        test_uma_budget
        test_mmq_tile_twin_gate
        test_gdn_single_commit
        test_glue_fusions
        test_ds4_engram
        test_ds4_dmix_entry_validation
        test_recurrent_snapshot
        test_qwen35_split_tree_guard)

    # Standalone check of the DS4 MIX histogram fitter: reuses the converter
    # source with its main() renamed away, so it needs the converter's
    # include dirs and link deps.
    if(TARGET ds4_mix_converter AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_mix_fitter.cpp")
        add_executable(test_ds4_mix_fitter test/unit/test_ds4_mix_fitter.cpp)
        target_include_directories(test_ds4_mix_fitter PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfp4)
        target_link_libraries(test_ds4_mix_fitter PRIVATE
            ggml-base nlohmann_json::nlohmann_json)
        if(UNIX)
            target_link_libraries(test_ds4_mix_fitter PRIVATE m)
        endif()
        list(APPEND _raw_unit_test_targets test_ds4_mix_fitter)
    endif()

    add_executable(
        test_kernel_qualification_core
        test/unit/test_kernel_qualification_core.cpp)

    # Header-only RAM check for managed allocations on integrated GPUs
    # (ggml-cuda/uma-budget.h); it needs no GPU toolkit to build or run.
    add_executable(test_uma_budget test/unit/test_uma_budget.cpp)

    # RDNA4 MMQ tile-twin gate (ggml-cuda/mmq-tile-twin-gate.h): header-only,
    # no GPU.
    add_executable(test_mmq_tile_twin_gate test/unit/test_mmq_tile_twin_gate.cpp)
    target_include_directories(test_mmq_tile_twin_gate PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)

    # GDN single commit bookkeeping (qwen35/gdn_single_commit.h):
    # header-only, no GPU (ggml.h only for the ggml_tensor layout).
    add_executable(test_gdn_single_commit test/unit/test_gdn_single_commit.cpp)
    target_include_directories(test_gdn_single_commit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)

    # Glue fusions host logic (ggml-cuda/glue-q8-memo.h, qwen35/glue_fusions.h):
    # no GPU; ggml-base
    # for the tensor helpers the graph scan calls.
    add_executable(test_glue_fusions test/unit/test_glue_fusions.cpp)
    target_include_directories(test_glue_fusions PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
    target_link_libraries(test_glue_fusions PRIVATE ggml-base)

    # Header-only platform shims must remain independently buildable and
    # runnable on hosted Windows workers without a GPU.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_platform_compat.cpp")
        add_executable(test_platform_compat test/unit/test_platform_compat.cpp)
        target_include_directories(test_platform_compat PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        if(WIN32)
            target_link_libraries(test_platform_compat PRIVATE ws2_32)
        endif()
    endif()

    if((LUCE_GPU_BACKEND STREQUAL "hip" OR
        LUCE_GPU_BACKEND STREQUAL "cuda")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_cuda_pool_shutdown.cpp")
        add_executable(test_cuda_pool_shutdown
            test/unit/test_unit_main.cpp
            test/unit/test_cuda_pool_shutdown.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_cuda_pool_shutdown.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_cuda_pool_shutdown PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        endif()
        target_include_directories(test_cuda_pool_shutdown PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_cuda_pool_shutdown PRIVATE
            ${LUCE_GGML_BACKEND_TARGET} ggml ggml-base)
        list(APPEND _raw_unit_test_targets test_cuda_pool_shutdown)
    endif()

    # Guards the warp exchanges, packed Q8_0 dequantization and transposed V
    # staging of the paged attention kernels (ggml-cuda/paged-attn-common.cuh):
    # bit-identical to the plain shuffles, the float dequantization and the
    # row-major staging. SKIP (77) without a GPU.
    if((LUCE_GPU_BACKEND STREQUAL "hip" OR
        LUCE_GPU_BACKEND STREQUAL "cuda")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_paged_attn_lanes.cu")
        add_executable(test_paged_attn_lanes test/unit/test_paged_attn_lanes.cu)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_paged_attn_lanes.cu PROPERTIES LANGUAGE HIP)
            set_target_properties(test_paged_attn_lanes PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
            target_compile_definitions(test_paged_attn_lanes PRIVATE GGML_USE_HIP)
            target_link_libraries(test_paged_attn_lanes PRIVATE hip::host)
        else()
            find_package(CUDAToolkit REQUIRED)
            set_target_properties(test_paged_attn_lanes PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
            target_link_libraries(test_paged_attn_lanes PRIVATE CUDA::cudart)
        endif()
        target_include_directories(test_paged_attn_lanes PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda)
        list(APPEND _raw_unit_test_targets test_paged_attn_lanes)
    endif()

    if(LUCE_GPU_BACKEND STREQUAL "cuda"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_kvflash_page.cpp")
        add_executable(bench_kvflash_page test/bench/bench_kvflash_page.cpp)
        target_compile_definitions(bench_kvflash_page PRIVATE LUCE_BACKEND_CUDA=1)
        target_include_directories(bench_kvflash_page PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(bench_kvflash_page PRIVATE
            ${LUCE_GGML_BACKEND_TARGET} ggml ggml-base CUDA::cudart)
    endif()

    if(LUCE_GPU_BACKEND STREQUAL "cuda"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_cuda_comm_api.cpp")
        add_executable(test_cuda_comm_api test/unit/test_cuda_comm_api.cpp)
        target_include_directories(test_cuda_comm_api PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_cuda_comm_api PRIVATE
            ggml-cuda ggml ggml-base)
    endif()

    if(LUCE_ENABLE_MIXED_CUDA_HIP)
        add_executable(test_mixed_cuda_hip test/unit/test_mixed_cuda_hip.cpp)
        target_include_directories(test_mixed_cuda_hip PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_mixed_cuda_hip PRIVATE luce_common)
        add_test(NAME mixed_cuda_hip COMMAND test_mixed_cuda_hip)
    endif()

    # Host-only lifetime/concurrency regression; no model or accelerator needed.
    # Keep the hook-enabled class out of test_server_unit: that target links
    # luce_common's production (hook-free) definition, which has a different
    # layout. Mixing both in one binary violates the one-definition rule.
    find_package(Threads REQUIRED)
    add_executable(test_blocking_row_pool test/unit/test_blocking_row_pool.cpp)
    target_include_directories(test_blocking_row_pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(test_blocking_row_pool PRIVATE LUCE_BLOCKING_ROW_POOL_TEST_HOOKS=1)
    target_link_libraries(test_blocking_row_pool PRIVATE Threads::Threads)

    add_executable(test_rocmfp4 deps/llama.cpp/ggml/rocmfp4/test_rocmfp4.c)
    target_link_libraries(test_rocmfp4 PRIVATE ggml-base)
    if(UNIX)
        target_link_libraries(test_rocmfp4 PRIVATE m)
    endif()
    list(APPEND _raw_unit_test_targets test_rocmfp4)

    add_executable(test_rocmfpx deps/llama.cpp/ggml/rocmfpx/test_rocmfpx.c)
    target_link_libraries(test_rocmfpx PRIVATE ggml-base)
    if(UNIX)
        target_link_libraries(test_rocmfpx PRIVATE m)
    endif()
    list(APPEND _raw_unit_test_targets test_rocmfpx)

    add_executable(test_ds4_mix_converter test/unit/test_ds4v_mix_converter.cpp test/unit/test_unit_main.cpp)
    target_include_directories(test_ds4_mix_converter PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx)
    target_link_libraries(test_ds4_mix_converter PRIVATE ggml-base)
    if(UNIX)
        target_link_libraries(test_ds4_mix_converter PRIVATE m)
    endif()
    list(APPEND _raw_unit_test_targets test_ds4_mix_converter)

    if(LUCE_GPU_BACKEND STREQUAL "hip")
        add_executable(test_rocmfp4_hip_tail test/unit/test_rocmfp4_hip_tail.cpp)
        set_source_files_properties(test/unit/test_rocmfp4_hip_tail.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_rocmfp4_hip_tail PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_rocmfp4_hip_tail PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfp4)
        target_link_libraries(test_rocmfp4_hip_tail PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_rocmfp4_hip_tail)

        add_executable(test_rocmfpx_mmq test/unit/test_rocmfpx_mmq.cpp)
        set_source_files_properties(test/unit/test_rocmfpx_mmq.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_rocmfpx_mmq PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_rocmfpx_mmq PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfp4
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx)
        target_link_libraries(test_rocmfpx_mmq PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_rocmfpx_mmq)

        add_executable(test_gfx1151_width4_dispatch test/unit/test_gfx1151_width4_dispatch.cpp)
        set_source_files_properties(test/unit/test_gfx1151_width4_dispatch.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_gfx1151_width4_dispatch PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_gfx1151_width4_dispatch PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_gfx1151_width4_dispatch PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_gfx1151_width4_dispatch)

        # Guards the mul_mat_id routing helper: negative (masked owner) ids must
        # not reserve holes in the compact routing arrays. Drives the helper for
        # the fast (<=256 experts) and classic paths with ten experts per token.
        add_executable(test_mmid_regression test/unit/test_mmid_regression.cpp)
        set_source_files_properties(test/unit/test_mmid_regression.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_mmid_regression PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_mmid_regression PRIVATE GGML_USE_HIP)
        target_include_directories(test_mmid_regression PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_mmid_regression PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_mmid_regression)

        # Guards the row-split GDN prefill recurrence (default for T>1 on
        # RDNA3.5) against the legacy tiled kernel: same attention output and
        # final state within float32 reassociation noise at T in {1,5,33,512,4096}.
        add_executable(test_gdn_rowsplit_parity test/unit/test_gdn_rowsplit_parity.cpp)
        set_source_files_properties(test/unit/test_gdn_rowsplit_parity.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_gdn_rowsplit_parity PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_gdn_rowsplit_parity PRIVATE GGML_USE_HIP)
        target_include_directories(test_gdn_rowsplit_parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_gdn_rowsplit_parity PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_gdn_rowsplit_parity)

        add_executable(test_qwen35_gdn_verify_fusion test/unit/test_qwen35_gdn_verify_fusion.cpp)
        set_source_files_properties(test/unit/test_qwen35_gdn_verify_fusion.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_qwen35_gdn_verify_fusion PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_qwen35_gdn_verify_fusion PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_qwen35_gdn_verify_fusion PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_qwen35_gdn_verify_fusion)


        add_executable(test_softmax_sink_col test/unit/test_softmax_sink_col.cpp)
        set_source_files_properties(test/unit/test_softmax_sink_col.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_softmax_sink_col PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_link_libraries(test_softmax_sink_col PRIVATE ggml ggml-base ggml-cpu ${LUCE_GGML_BACKEND_TARGET} hip::host)
        list(APPEND _raw_unit_test_targets test_softmax_sink_col)

        luce_add_ggml_gpu_executable(test_mul_mat_host_input test/unit/test_mul_mat_host_input.cpp)
        list(APPEND _raw_unit_test_targets test_mul_mat_host_input)
        luce_add_ggml_gpu_executable(test_rms_norm_scale test/unit/test_rms_norm_scale.cpp)
        list(APPEND _raw_unit_test_targets test_rms_norm_scale)
        # Guards the weight rows per wave on the batch-invariant Q8_0 multi-column MMVQ launch (mmvq.cu
        # c_invariant_rpb, the MTP verify rows): every column byte-identical to its own one-column product at
        # 1 / 2 / 4 rows per wave on the qwen4exp dense shapes.
        luce_add_ggml_gpu_executable(test_mmvq_invariant_rows_parity test/unit/test_mmvq_invariant_rows_parity.cpp)
        list(APPEND _raw_unit_test_targets test_mmvq_invariant_rows_parity)
        # Guards the fused RMS_NORM -> MUL -> ROPE [-> PERMUTE -> CONT] kernel (rope.cu): the qwen4exp Q/K/indexer
        # chains must match (LUCE_NORM_ROPE_DEBUG=1 lines) and hash-equal the separate kernels (LUCE_ATTN_FUSE_LEGACY=1).
        luce_add_ggml_gpu_executable(test_norm_rope_fusion test/unit/test_norm_rope_fusion.cpp)
        list(APPEND _raw_unit_test_targets test_norm_rope_fusion)
        # Guards the qsa3 attention store with the sigmoid gate folded in (qsa.cu): byte-identical F16 to the plain
        # store + gate kernel. gfx1151 only.
        add_executable(test_qsa3_gate_parity test/unit/test_qsa3_gate_parity.cpp)
        set_source_files_properties(test/unit/test_qsa3_gate_parity.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_qsa3_gate_parity PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_qsa3_gate_parity PRIVATE GGML_USE_HIP)
        target_include_directories(test_qsa3_gate_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_qsa3_gate_parity PRIVATE ggml ggml-base ${LUCE_GGML_BACKEND_TARGET} hip::host)
        list(APPEND _raw_unit_test_targets test_qsa3_gate_parity)
        # Guards the wave-per-row gated norm kernels (GDN tail ncols=128 with gamma,
        # attention gate ncols=256 without) against the block-per-row kernels they
        # replace: byte-identical F16 rows at T in {1,7,333,4096}.
        add_executable(test_gated_norm_wave_parity test/unit/test_gated_norm_wave_parity.cpp)
        set_source_files_properties(test/unit/test_gated_norm_wave_parity.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_gated_norm_wave_parity PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_gated_norm_wave_parity PRIVATE GGML_USE_HIP)
        target_include_directories(test_gated_norm_wave_parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_gated_norm_wave_parity PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_gated_norm_wave_parity)
        # Guards the GDN q/k L2 norm folded into the gfx1151 conv epilogue against
        # the plain conv + rms_norm_scale chain: bit-identical q/k and v channels
        # at T in {256,333,4096} for the qwen4exp 10240-channel layout.
        add_executable(test_gdn_conv_qknorm_parity test/unit/test_gdn_conv_qknorm_parity.cpp)
        set_source_files_properties(test/unit/test_gdn_conv_qknorm_parity.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_gdn_conv_qknorm_parity PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_gdn_conv_qknorm_parity PRIVATE GGML_USE_HIP)
        target_include_directories(test_gdn_conv_qknorm_parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_gdn_conv_qknorm_parity PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_gdn_conv_qknorm_parity)
        # Guards the QSA3 prefill union builder (qsa.cu): the bitmap kernel
        # (default), the compacting rows kernel + merge (LUCE_ATTN_PREFILL_LEGACY=1)
        # and the legacy rank-sort rows kernel must all
        # match a CPU set union on qsa_decode_ids-style rows with holes, shuffled
        # rows and out-of-range keys.
        add_executable(test_qsa3_union_parity test/unit/test_qsa3_union_parity.cpp)
        set_source_files_properties(test/unit/test_qsa3_union_parity.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_qsa3_union_parity PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_qsa3_union_parity PRIVATE GGML_USE_HIP)
        target_include_directories(test_qsa3_union_parity PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_qsa3_union_parity PRIVATE
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET}
            hip::host)
        list(APPEND _raw_unit_test_targets test_qsa3_union_parity)
        # Guards the per-forward M-RoPE cos/sin table (rope.cu): bit-identical to the inline FP64 angle
        # code (child process under LUCE_ATTN_PREFILL_LEGACY=1) across two computes that reuse the positions tensor.
        luce_add_ggml_gpu_executable(test_rope_table_parity test/unit/test_rope_table_parity.cpp)
        list(APPEND _raw_unit_test_targets test_rope_table_parity)
        # Guards the 16-byte strided same-type CPY (cpy.cu cpy_vec16, the qwen4exp K/V cache append): byte-identical
        # to a host reference on the vector-eligible shapes and on the shapes that fall back to the scalar kernel.
        luce_add_ggml_gpu_executable(test_cpy_vec_parity test/unit/test_cpy_vec_parity.cpp)
        list(APPEND _raw_unit_test_targets test_cpy_vec_parity)
        # Guards the MMQ tile twins (ggml-cuda/mmq_tile_twins.h): each arm (twins off, one, both) runs in a child
        # process and must hash-equal the parent tiles on every case, and launch a twin exactly where
        # mmq-tile-twin-gate.h says. SKIP (77) without a GPU or on a GPU that is not RDNA4.
        luce_add_ggml_gpu_executable(test_mmq_tile_twins test/unit/test_mmq_tile_twins.cpp)
        list(APPEND _raw_unit_test_targets test_mmq_tile_twins)
        # Guards the fused PLE conv matcher (ple-conv.cu): the qwen4exp subgraph must match (no LUCE_PLE_DEBUG
        # "no match" lines) and hash-equal the unfused nodes (child process under LUCE_PLE_FUSE_LEGACY=1).
        luce_add_ggml_gpu_executable(test_ple_conv_fusion test/unit/test_ple_conv_fusion.cpp)
        list(APPEND _raw_unit_test_targets test_ple_conv_fusion)
        # Guards the PLE grouped norm node order: with the gamma view expanded first RMS_NORM and MUL are adjacent (the
        # backend fuses them) and the output hash equals the unfused order.
        luce_add_ggml_gpu_executable(test_ple_norm_mul_fusion test/unit/test_ple_norm_mul_fusion.cpp)
        list(APPEND _raw_unit_test_targets test_ple_norm_mul_fusion)
        luce_add_ggml_gpu_executable(test_qwen4exp_indexer_score test/unit/test_qwen4exp_indexer_score.cpp)
        target_link_libraries(test_qwen4exp_indexer_score PRIVATE ggml-cpu)
        list(APPEND _raw_unit_test_targets test_qwen4exp_indexer_score)
        luce_add_ggml_gpu_executable(test_qwen4exp_qsa_ids test/unit/test_qwen4exp_qsa_ids.cpp)
        target_link_libraries(test_qwen4exp_qsa_ids PRIVATE ggml-cpu)
        list(APPEND _raw_unit_test_targets test_qwen4exp_qsa_ids)
        luce_add_ggml_gpu_executable(test_qwen4exp_qsa_attn test/unit/test_qwen4exp_qsa_attn.cpp)
        list(APPEND _raw_unit_test_targets test_qwen4exp_qsa_attn)

        luce_add_ggml_gpu_executable(test_fattn_mma256 test/unit/test_fattn_mma256.cpp)
        target_compile_definitions(test_fattn_mma256 PRIVATE GGML_USE_HIP)
        target_link_libraries(test_fattn_mma256 PRIVATE ggml-cpu)
        list(APPEND _raw_unit_test_targets test_fattn_mma256)

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_fattn_rdna_maskless_causal.cpp")
            luce_add_ggml_gpu_executable(test_fattn_rdna_maskless_causal test/unit/test_fattn_rdna_maskless_causal.cpp)
            target_compile_definitions(test_fattn_rdna_maskless_causal PRIVATE GGML_USE_HIP)
            list(APPEND _raw_unit_test_targets test_fattn_rdna_maskless_causal)
        endif()

        # Sparse-mask flash attention (ggml_flash_attn_ext_set_sparse_mask): skipping the KV tiles every query masks
        # out is bit-identical over the DFlash drafter's ring layouts.
        luce_add_ggml_gpu_executable(test_fattn_sparse_mask_gpu test/unit/test_fattn_sparse_mask_gpu.cpp)
        list(APPEND _raw_unit_test_targets test_fattn_sparse_mask_gpu)

        # Standalone mmb-vs-library-GEMM differential on one quantized MUL_MAT,
        # against a CPU dequant reference. See the file header.
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_mmb_cublas_diff.cpp")
            luce_add_ggml_gpu_executable(test_mmb_cublas_diff test/unit/test_mmb_cublas_diff.cpp)
            target_compile_definitions(test_mmb_cublas_diff PRIVATE GGML_USE_HIP)
            target_link_libraries(test_mmb_cublas_diff PRIVATE ggml-cpu)
            list(APPEND _raw_unit_test_targets test_mmb_cublas_diff)
        endif()

        # qwen4exp MoE MUL_MAT_ID across the MMVQ/MMQ/MMB batch cutovers vs an exact CPU reference (gfx1151).
        luce_add_ggml_gpu_executable(test_mmb_mmid test/unit/test_mmb_mmid.cpp)
        target_compile_definitions(test_mmb_mmid PRIVATE GGML_USE_HIP)
        list(APPEND _raw_unit_test_targets test_mmb_mmid)

        # Vectorized bf16<->f32 cast vs the scalar fallback, bit-exact.
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_convert_vec.cpp")
            add_executable(test_convert_vec test/unit/test_convert_vec.cpp)
            set_source_files_properties(test/unit/test_convert_vec.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_convert_vec PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
            target_compile_definitions(test_convert_vec PRIVATE GGML_USE_HIP)
            target_include_directories(test_convert_vec PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
            target_link_libraries(test_convert_vec PRIVATE
                ggml ggml-base ${LUCE_GGML_BACKEND_TARGET} hip::host)
            list(APPEND _raw_unit_test_targets test_convert_vec)
        endif()

        # ne00==1 scalar get_rows gather vs a reference gather.
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_getrows_scalar.cpp")
            luce_add_ggml_gpu_executable(test_getrows_scalar test/unit/test_getrows_scalar.cpp)
            target_compile_definitions(test_getrows_scalar PRIVATE GGML_USE_HIP)
            target_link_libraries(test_getrows_scalar PRIVATE ggml-cpu)
            list(APPEND _raw_unit_test_targets test_getrows_scalar)
        endif()

        # Benchmark, not a test: built with the tests but deliberately NOT added
        # to _raw_unit_test_targets. A/B's the fattn kernel routes at
        # chunked-prefill shapes.
        luce_add_ggml_gpu_executable(bench_fattn_mma256 test/bench/bench_fattn_mma256.cpp)
        target_compile_definitions(bench_fattn_mma256 PRIVATE GGML_USE_HIP)

        # Two-mode differential test for the stage-1 WMMA paged-attention
        # kernel (RDNA4): runs the op through the WMMA route and the V_DOT2
        # decode route, then test/bench/compare_paged_attn.py compares the dumps.
        add_executable(test_paged_attn_wmma test/unit/test_paged_attn_wmma.cpp)
        set_source_files_properties(test/unit/test_paged_attn_wmma.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_paged_attn_wmma PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(test_paged_attn_wmma PRIVATE GGML_USE_HIP)
        target_include_directories(test_paged_attn_wmma PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_paged_attn_wmma PRIVATE ggml ggml-base ggml-cpu ${LUCE_GGML_BACKEND_TARGET} hip::host)
        list(APPEND _raw_unit_test_targets test_paged_attn_wmma)

        # Benchmark, not a test: isolates the paged-attention op at
        # chunked-prefill shapes and A/B's the V_DOT2 / WMMA routes.
        add_executable(bench_paged_attn_wmma test/bench/bench_paged_attn_wmma.cpp)
        set_source_files_properties(test/bench/bench_paged_attn_wmma.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(bench_paged_attn_wmma PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_compile_definitions(bench_paged_attn_wmma PRIVATE GGML_USE_HIP)
        target_include_directories(bench_paged_attn_wmma PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(bench_paged_attn_wmma PRIVATE ggml ggml-base ${LUCE_GGML_BACKEND_TARGET} hip::host)

        # Benchmark, not a test: built with the tests but deliberately NOT added to
        # _raw_unit_test_targets, so ctest stays deterministic. Measures the launch-count
        # claim the fusion rests on.
        add_executable(bench_rocmfp_mix_gateup_glu test/bench/bench_rocmfp_mix_gateup_glu.cpp)
        set_source_files_properties(test/bench/bench_rocmfp_mix_gateup_glu.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(bench_rocmfp_mix_gateup_glu PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(bench_rocmfp_mix_gateup_glu PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(bench_rocmfp_mix_gateup_glu PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET} hip::host)

        # Benchmark, not a test: compares the generic segmented full sort with
        # the exact two-stage block-radix TOP_K used by the DS4 long-context
        # indexer. Correctness across tile counts lives in test_deepseek4_unit.
        add_executable(bench_ds4_topk test/bench/bench_ds4_topk.cpp)
        set_source_files_properties(test/bench/bench_ds4_topk.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(bench_ds4_topk PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(bench_ds4_topk PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(bench_ds4_topk PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET} hip::host)
    endif()
    # Glue fusions on the GPU (Q8 memo, strided gates, gate|up stack): each arm
    # runs in a child process and must hash-equal the all-off arm on every output, on
    # ggml graphs and on a synthetic two-layer qwen35 target driven through
    # Qwen35DFlashTarget; the q8_1 memo must hit exactly where glue-q8-memo.h
    # allows. SKIP (77) without a GPU; labelled gpu below. POSIX only: the arms
    # run through posix_spawn and /proc/self/exe.
    if(UNIX)
        add_executable(test_glue_fusions_gpu test/unit/test_glue_fusions_gpu.cpp)
        target_include_directories(test_glue_fusions_gpu PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_glue_fusions_gpu PRIVATE luce_common ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_glue_fusions_gpu)
    endif()
    add_executable(test_qwen35_tensor_parallel test/unit/test_qwen35_tensor_parallel.cpp)
    target_include_directories(test_qwen35_tensor_parallel PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_link_libraries(test_qwen35_tensor_parallel PRIVATE luce_common)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_ds41_q8_mmvq.cpp")
        # Benchmark, not a test: DS4.1 dense Q8_0 projections through the ggml
        # mul_mat dispatch at 1-4 columns, with the column-identity check.
        add_executable(bench_ds41_q8_mmvq test/bench/bench_ds41_q8_mmvq.cpp)
        target_link_libraries(bench_ds41_q8_mmvq PRIVATE ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
    endif()
    add_executable(test_rope_tail test/unit/test_rope_tail.cpp)
    target_compile_definitions(test_rope_tail PRIVATE LUCE_ROPE_TEST_GPU=1)
    target_link_libraries(test_rope_tail PRIVATE ggml ggml-base ggml-cpu ${LUCE_GGML_BACKEND_TARGET})

    if(LUCE_GPU_BACKEND STREQUAL "cuda" AND _luce_cuda_min_sm GREATER_EQUAL 80 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_flashprefill_kernels.cpp")
        add_executable(test_flashprefill_kernels test/unit/test_flashprefill_kernels.cpp)
        set_target_properties(test_flashprefill_kernels PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_flashprefill_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(test_flashprefill_kernels PRIVATE luce_common CUDA::cudart)
    elseif(LUCE_GPU_BACKEND STREQUAL "hip" AND LUCE_HIP_SM80_EQUIV AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_flashprefill_kernels.cpp")
        # HIP build of the rocWMMA flashprefill numerics test. The test source is
        # written in CUDA spellings; the hip_compat/ shim maps cuda_runtime.h /
        # cuda_bf16.h and the cuda* APIs onto HIP, exactly as the kernel sources
        # do. Only meaningful when Phase 2 (rocWMMA) is enabled, since that is
        # what provides the launch_*_bf16 symbols in luce_common. Lets the
        # rocWMMA path be validated on AMD (gfx1100 / gfx1151 / gfx12xx incl.
        # the R9700) instead of CUDA-only.
        add_executable(test_flashprefill_kernels test/unit/test_flashprefill_kernels.cpp)
        set_source_files_properties(test/unit/test_flashprefill_kernels.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_flashprefill_kernels PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_flashprefill_kernels PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
        target_link_libraries(test_flashprefill_kernels PRIVATE luce_common ${LUCE_GGML_BACKEND_TARGET})
    endif()
    # RMSNorm HIP kernel vs CPU reference. HIP only, and on ANY HIP build:
    # rms_norm_hip.cu is compiled into luce_common regardless of SM80_EQUIV
    # (it feeds the HIP chunk-B graph path). Validates the wavefront-generalized
    # reduction against the device's actual wave width.
    if(LUCE_GPU_BACKEND STREQUAL "hip" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_rms_norm_hip.cpp")
        add_executable(test_rms_norm_hip test/unit/test_rms_norm_hip.cpp)
        set_source_files_properties(test/unit/test_rms_norm_hip.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_rms_norm_hip PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_rms_norm_hip PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
        target_link_libraries(test_rms_norm_hip PRIVATE luce_common ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_rms_norm_hip)
    endif()
    # Helper copies must not break another thread's graph capture (several
    # models served by one process).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_capture_safe_copies.cpp")
        add_executable(test_capture_safe_copies test/unit/test_capture_safe_copies.cpp)
        target_include_directories(test_capture_safe_copies PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_capture_safe_copies PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
            target_link_libraries(test_capture_safe_copies PRIVATE hip::host)
        else()
            target_compile_definitions(test_capture_safe_copies PRIVATE LUCE_BACKEND_CUDA=1)
            target_link_libraries(test_capture_safe_copies PRIVATE CUDA::cudart)
        endif()
        target_link_libraries(test_capture_safe_copies PRIVATE luce_common Threads::Threads)
        # Registered through the CppUnit list below.
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_deepseek4_mmid_grouped_cuda.cpp")
        add_executable(test_deepseek4_mmid_grouped_cuda test/unit/test_deepseek4_mmid_grouped_cuda.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_deepseek4_mmid_grouped_cuda.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_deepseek4_mmid_grouped_cuda PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
            target_include_directories(test_deepseek4_mmid_grouped_cuda PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
            target_link_libraries(test_deepseek4_mmid_grouped_cuda PRIVATE hip::host)
        else()
            target_link_libraries(test_deepseek4_mmid_grouped_cuda PRIVATE CUDA::cudart)
        endif()
        # The grouped test includes the ROCm quantizers; expose them to both
        # backends (previously only HIP resolved it, so the default CUDA build
        # could not compile this target).
        target_include_directories(test_deepseek4_mmid_grouped_cuda PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfp4
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx)
        target_link_libraries(test_deepseek4_mmid_grouped_cuda PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_deepseek4_mmid_grouped_cuda)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            add_test(NAME q5_mmid_grouped_cuda
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_EXECUTABLE=$<TARGET_FILE:test_deepseek4_mmid_grouped_cuda>
                    -DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/q5_mmid_grouped
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/test/test_q5_mmid_grouped.cmake)
            set_tests_properties(q5_mmid_grouped_cuda PROPERTIES
                SKIP_REGULAR_EXPRESSION "q5-mmid-grouped SKIP")
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_qn_split_fusions.cpp")
        # Host-only (GGML C API): the Qwen3.8 split fusions against their
        # unfused graphs, and the argmax tie rule, on every GPU.
        add_executable(test_qn_split_fusions test/unit/test_qn_split_fusions.cpp)
        target_include_directories(test_qn_split_fusions PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_qn_split_fusions PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        # Registered through the CppUnit list below.
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_hc_boundary.cpp")
        # GGML_OP_HC_BOUNDARY (qwen4exp K1/K2) CPU + CUDA/HIP gate: F64 accuracy,
        # T=1..8 width invariance, and S2 pre-quantized Q8_1 MMVQ parity.
        add_executable(test_hc_boundary test/unit/test_hc_boundary.cpp)
        target_include_directories(test_hc_boundary PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_hc_boundary PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base ggml-cpu)
        list(APPEND _raw_unit_test_targets test_hc_boundary)
    endif()
    if(LUCE_GPU_BACKEND STREQUAL "hip" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_moe_combine_cuda.cpp")
        add_executable(test_ds4_moe_combine_cuda test/unit/test_ds4_moe_combine_cuda.cpp)
        set_source_files_properties(test/unit/test_ds4_moe_combine_cuda.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_ds4_moe_combine_cuda PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_ds4_moe_combine_cuda PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_ds4_moe_combine_cuda PRIVATE
            ggml-cpu ggml ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_ds4_moe_combine_cuda)
    endif()
    # The fused DS4 router and HC collapse ops against the unfused op chains,
    # bit for bit.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_fused_ops_cuda.cpp")
        add_executable(test_ds4_fused_ops_cuda test/unit/test_ds4_fused_ops_cuda.cpp)
        target_link_libraries(test_ds4_fused_ops_cuda PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_ds4_fused_ops_cuda)
    endif()
    # Host-only test of the ggml-cuda batched copy: plain C++ on both the CUDA
    # and HIP builds. Registered through the CppUnit list below.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_cuda_copy_batch.cpp")
        add_executable(test_cuda_copy_batch test/unit/test_cuda_copy_batch.cpp)
        target_include_directories(test_cuda_copy_batch PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_cuda_copy_batch PRIVATE ggml ${LUCE_GGML_BACKEND_TARGET})
        # Same cases with graph copy batching switched off.
        add_test(NAME test_cuda_copy_batch_disabled COMMAND test_cuda_copy_batch)
        set_tests_properties(test_cuda_copy_batch_disabled PROPERTIES
            SKIP_RETURN_CODE 77
            ENVIRONMENT "GGML_CUDA_DISABLE_COPY_BATCH=1")
        # Hop copies kept off the peer copy kernel by the environment, also
        # for the Qwen3.8 graphs that take it by default.
        add_test(NAME test_cuda_copy_batch_peer_kernel_off COMMAND test_cuda_copy_batch)
        set_tests_properties(test_cuda_copy_batch_peer_kernel_off PROPERTIES
            SKIP_RETURN_CODE 77
            ENVIRONMENT "GGML_CUDA_PEER_COPY_KERNEL=0")
        add_test(NAME test_cuda_copy_batch_peer_batch_off COMMAND test_cuda_copy_batch)
        set_tests_properties(test_cuda_copy_batch_peer_batch_off PROPERTIES
            SKIP_RETURN_CODE 77
            ENVIRONMENT "GGML_BATCH_PEER_COPIES=0")
    endif()
    # GPU F32 copy into a strided view (the PFlash scorer's chunked logits
    # copy; a one-key-wide last chunk used to take the dense transpose
    # kernel). CUDA and HIP; exits 77 without a device.
    luce_add_ggml_gpu_executable(test_cpy_strided_dst test/unit/test_cpy_strided_dst.cpp)
    target_link_libraries(test_cpy_strided_dst PRIVATE ggml-cpu)
    list(APPEND _raw_unit_test_targets test_cpy_strided_dst)
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        add_executable(test_ggml_host_mailbox_cuda test/unit/test_ggml_host_mailbox_cuda.cpp)
        set_source_files_properties(test/unit/test_ggml_host_mailbox_cuda.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_ggml_host_mailbox_cuda PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_ggml_host_mailbox_cuda PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_ggml_host_mailbox_cuda PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET} hip::host)
    endif()
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        add_executable(test_ds4_maskless_prefill test/unit/test_ds4_maskless_prefill.cpp)
        set_source_files_properties(test/unit/test_ds4_maskless_prefill.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_ds4_maskless_prefill PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_link_libraries(test_ds4_maskless_prefill PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET} hip::host)
        list(APPEND _raw_unit_test_targets test_ds4_maskless_prefill)
        foreach(_maskless_mode IN ITEMS defaults disabled f32 short)
            add_test(NAME ds4_maskless_prefill_${_maskless_mode}
                COMMAND test_ds4_maskless_prefill --${_maskless_mode})
            set_tests_properties(ds4_maskless_prefill_${_maskless_mode}
                PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
        foreach(_maskless_mode IN ITEMS defaults disabled short)
            add_test(NAME ds4_maskless_prefill_${_maskless_mode}_f32
                COMMAND test_ds4_maskless_prefill --${_maskless_mode} --f32)
            set_tests_properties(ds4_maskless_prefill_${_maskless_mode}_f32
                PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
        unset(_maskless_mode)
    endif()
    # HIP-only standalone build; CUDA backend is covered by aggregated test_server_unit.
    if(LUCE_GPU_BACKEND STREQUAL "hip" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_draft_topk_cuda.cpp")
        # HIP build of the same GPU-vs-CPU parity test. The test source uses CUDA
        # spellings (<cuda_runtime.h> + cudaMalloc/cudaMemcpy/...); the hip_compat
        # shim maps them onto HIP, exactly as the kernel TU does. Lets the draft
        # top-K port be validated on AMD (gfx1100 / gfx1151 / gfx12xx).
        add_executable(test_draft_topk_cuda
            test/unit/test_unit_main.cpp
            test/unit/test_draft_topk_cuda.cpp)
        set_source_files_properties(test/unit/test_draft_topk_cuda.cpp PROPERTIES LANGUAGE HIP)
        set_target_properties(test_draft_topk_cuda PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_draft_topk_cuda PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/hip_compat)
        target_link_libraries(test_draft_topk_cuda PRIVATE luce_common ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_draft_topk_cuda)
    endif()
    # Focused CUDA-vs-CPU oracle for the IQ4_XS MMQ stream-k scheduler. These
    # shapes cover the no-fixup, partial-row, fixup, two-wave, and deeper-K
    # transitions validated for the llama.cpp #22298 backport on sm_86.
    if(LUCE_GPU_BACKEND STREQUAL "cuda" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_mmq_streamk_iq4_xs.cpp")
        add_executable(test_mmq_streamk_iq4_xs test/unit/test_mmq_streamk_iq4_xs.cpp)
        target_link_libraries(test_mmq_streamk_iq4_xs PRIVATE
            ggml
            ggml-cpu
            ggml-cuda
            ggml-base)
        list(APPEND _raw_unit_test_targets test_mmq_streamk_iq4_xs)
    endif()
    if(LUCE_GPU_BACKEND STREQUAL "cuda" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_turbo_wht_warp.cu")
        find_package(CUDAToolkit REQUIRED)
        add_executable(test_turbo_wht_warp test/unit/test_turbo_wht_warp.cu)
        set_target_properties(test_turbo_wht_warp PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
        target_include_directories(test_turbo_wht_warp PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda)
        target_link_libraries(test_turbo_wht_warp PRIVATE CUDA::cudart)
        list(APPEND _raw_unit_test_targets test_turbo_wht_warp)
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" AND GGML_CUDA_GRAPHS) OR
       (LUCE_GPU_BACKEND STREQUAL "hip" AND GGML_HIP_GRAPHS))
        add_executable(test_direct_zero_uid_graph_aba test/unit/test_direct_zero_uid_graph_aba.cpp)
        # This host-only test calls the GGML C API; the linked backend owns the
        # device code and runtime dependencies. No HIP language or shim is needed.
        target_include_directories(test_direct_zero_uid_graph_aba PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        target_link_libraries(test_direct_zero_uid_graph_aba PRIVATE
            ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        target_compile_definitions(test_direct_zero_uid_graph_aba PRIVATE GGML_TEST_GRAPHS_ENABLED=1)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_direct_zero_uid_graph_aba PRIVATE GGML_USE_HIP=1)
        else()
            target_compile_definitions(test_direct_zero_uid_graph_aba PRIVATE GGML_USE_CUDA=1)
        endif()
        list(APPEND _raw_unit_test_targets test_direct_zero_uid_graph_aba)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_deepseek4_unit.cpp")
        add_executable(test_deepseek4_unit test/unit/test_deepseek4_unit.cpp)
        target_include_directories(test_deepseek4_unit PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_deepseek4_unit PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_deepseek4_unit PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
        endif()
        target_link_libraries(test_deepseek4_unit PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_deepseek4_unit PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_deepseek4_unit PRIVATE hip::host)
        endif()
        list(APPEND _raw_unit_test_targets test_deepseek4_unit)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds41v_vision.cpp")
        # DeepSeek V4.1 vision encoder: blocked attention, projector metadata.
        add_executable(test_ds41v_vision test/unit/test_ds41v_vision.cpp)
        target_include_directories(test_ds41v_vision PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(test_ds41v_vision PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ds41v_vision PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_ds41v_vision PRIVATE hip::host)
        endif()
        list(APPEND _raw_unit_test_targets test_ds41v_vision)
        # The same image path on a real projector, dumped for the reference
        # comparison (scripts/ds41v_reference_check.py); a tool, not a ctest.
        add_executable(test_ds41v_encoder_dump test/unit/test_ds41v_encoder_dump.cpp)
        target_include_directories(test_ds41v_encoder_dump PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(test_ds41v_encoder_dump PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            target_link_libraries(test_ds41v_encoder_dump PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_ds41v_encoder_dump PRIVATE hip::host)
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_deepseek4_roctx.cpp")
        add_executable(test_deepseek4_roctx
            test/unit/test_deepseek4_roctx.cpp
            src/deepseek4/deepseek4_roctx.cpp
            src/common/target_shard_ipc_daemon.cpp)
        target_include_directories(test_deepseek4_roctx PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_deepseek4_roctx PRIVATE
                LUCE_BACKEND_HIP=1)
        endif()
        if(NOT WIN32)
            set_target_properties(test_deepseek4_roctx PROPERTIES ENABLE_EXPORTS ON)
        endif()
        target_link_libraries(test_deepseek4_roctx PRIVATE ${CMAKE_DL_LIBS})
        list(APPEND _raw_unit_test_targets test_deepseek4_roctx)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_qwen35_roctx.cpp")
        add_executable(test_qwen35_roctx
            test/unit/test_qwen35_roctx.cpp
            src/qwen35/qwen35_roctx.cpp)
        target_include_directories(test_qwen35_roctx PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_qwen35_roctx PRIVATE
                LUCE_BACKEND_HIP=1)
        endif()
        target_link_libraries(test_qwen35_roctx PRIVATE ${CMAKE_DL_LIBS})
        list(APPEND _raw_unit_test_targets test_qwen35_roctx)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ggml_rmsnorm_batch.cpp")
        add_executable(test_ggml_rmsnorm_batch test/unit/test_ggml_rmsnorm_batch.cpp)
        target_include_directories(test_ggml_rmsnorm_batch PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_ggml_rmsnorm_batch PRIVATE ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_ggml_rmsnorm_batch PRIVATE GGML_USE_HIP)
            target_link_libraries(test_ggml_rmsnorm_batch PRIVATE hip::host)
        else()
            target_compile_definitions(test_ggml_rmsnorm_batch PRIVATE GGML_USE_CUDA)
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ggml_rmsnorm_batch PRIVATE CUDA::cudart)
        endif()
    endif()
    # Cluster unit tests (maikzz32/lucebox-halo-cluster): protocol
    # round-trips, placement invariants, decision hooks over a socketpair,
    # control-channel handshake. GPU-free at run time.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_cluster_unit.cpp")
        add_executable(test_cluster_unit test/unit/test_cluster_unit.cpp)
        target_include_directories(test_cluster_unit PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_cluster_unit PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(NOT WIN32)
            target_link_libraries(test_cluster_unit PRIVATE pthread)
        else()
            target_link_libraries(test_cluster_unit PRIVATE ws2_32)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_cluster_unit PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
            target_link_libraries(test_cluster_unit PRIVATE hip::host)
        else()
            target_compile_definitions(test_cluster_unit PRIVATE LUCE_BACKEND_CUDA=1)
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_cluster_unit PRIVATE CUDA::cudart)
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ggml_cluster_allreduce.cpp")
        add_executable(test_ggml_cluster_allreduce test/unit/test_ggml_cluster_allreduce.cpp)
        target_include_directories(test_ggml_cluster_allreduce PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_ggml_cluster_allreduce PRIVATE ggml ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_ggml_cluster_allreduce PRIVATE GGML_USE_HIP)
            target_link_libraries(test_ggml_cluster_allreduce PRIVATE hip::host)
        else()
            target_compile_definitions(test_ggml_cluster_allreduce PRIVATE GGML_USE_CUDA)
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ggml_cluster_allreduce PRIVATE CUDA::cudart)
        endif()
    endif()
    # POSIX-only fixture: it builds its temp model/sidecar stand-ins with symlink()/getpid()
    # under /tmp and probes them with access(R_OK). Porting that to Win32 would mean
    # CreateSymbolicLinkW (which needs privilege or developer mode) for a test that is already
    # gated on DS4_TEST_MODEL and skips without it -- disproportionate. Excluded on Windows so
    # a tests-enabled MSVC build compiles; the portable coverage lives in
    # test_ds4_mix_registry_teardown and test_ds4_dmix_entry_validation, which need no model.
    if(NOT WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_load_transactional.cpp")
        add_executable(test_ds4_load_transactional test/unit/test_ds4_load_transactional.cpp)
        target_include_directories(test_ds4_load_transactional PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_ds4_load_transactional PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_ds4_load_transactional PRIVATE LUCE_BACKEND_CUDA=1 GGML_USE_CUDA)
        endif()
        target_link_libraries(test_ds4_load_transactional PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ds4_load_transactional PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_ds4_load_transactional PRIVATE hip::host)
        endif()
        # Skips (77) unless DS4_TEST_MODEL points at a qtype-105 model.
        add_test(NAME ds4_load_transactional COMMAND test_ds4_load_transactional)
        set_tests_properties(ds4_load_transactional PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_executable(test_ds41_mxfp8 test/unit/test_ds41_mxfp8.cpp)
    target_link_libraries(test_ds41_mxfp8 PRIVATE ggml ggml-base ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
    add_test(NAME test_ds41_mxfp8_cpu COMMAND test_ds41_mxfp8 cpu)
    add_test(NAME test_ds41_mxfp8_gpu COMMAND test_ds41_mxfp8 gpu)
    set_tests_properties(test_ds41_mxfp8_gpu PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_ds41_mmid_width_invariance test/unit/test_ds41_mmid_width_invariance.cpp)
    target_link_libraries(test_ds41_mmid_width_invariance PRIVATE ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
    if(LUCE_GPU_BACKEND STREQUAL "hip")
        # The device's gfx name: RDNA3 / RDNA4 must take the grouped kernel for ROCmFP2.
        target_compile_definitions(test_ds41_mmid_width_invariance PRIVATE GGML_USE_HIP)
        target_link_libraries(test_ds41_mmid_width_invariance PRIVATE hip::host)
    endif()
    # Five tokens: the DSpark verify width (q=5) of the DS4.1 profiles.
    add_test(NAME test_ds41_mmid_width_invariance COMMAND test_ds41_mmid_width_invariance 5 64)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_rocmfp3_mix_registry.cpp")
        # Backend-general: the kernels declare cudaStream_t and ggml's vendors/hip.h maps the
        # cuda* spellings onto hip*, so the same source builds for both. These were hip-only,
        # which left the qtype-105/106 numerics verified on gfx1151 alone.
        add_executable(test_rocmfp3_mix_registry test/unit/test_rocmfp3_mix_registry.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_rocmfp3_mix_registry.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_rocmfp3_mix_registry PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
            target_compile_definitions(test_rocmfp3_mix_registry PRIVATE GGML_USE_HIP)
        else()
            set_source_files_properties(test/unit/test_rocmfp3_mix_registry.cpp PROPERTIES LANGUAGE CUDA)
            set_target_properties(test_rocmfp3_mix_registry PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
        endif()
        target_include_directories(test_rocmfp3_mix_registry PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda)
        target_link_libraries(test_rocmfp3_mix_registry PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_rocmfp3_mix_registry PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_rocmfp3_mix_registry PRIVATE hip::host)
        endif()
        list(APPEND _raw_unit_test_targets test_rocmfp3_mix_registry)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_rocmfp_mix_slice_matvec.cpp")
        # Backend-general: the kernels declare cudaStream_t and ggml's vendors/hip.h maps the
        # cuda* spellings onto hip*, so the same source builds for both. These were hip-only,
        # which left the qtype-105/106 numerics verified on gfx1151 alone.
        add_executable(test_rocmfp_mix_slice_matvec test/unit/test_rocmfp_mix_slice_matvec.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_rocmfp_mix_slice_matvec.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_rocmfp_mix_slice_matvec PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
            target_compile_definitions(test_rocmfp_mix_slice_matvec PRIVATE GGML_USE_HIP)
        else()
            set_source_files_properties(test/unit/test_rocmfp_mix_slice_matvec.cpp PROPERTIES LANGUAGE CUDA)
            set_target_properties(test_rocmfp_mix_slice_matvec PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
        endif()
        target_include_directories(test_rocmfp_mix_slice_matvec PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda)
        target_link_libraries(test_rocmfp_mix_slice_matvec PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_rocmfp_mix_slice_matvec PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_rocmfp_mix_slice_matvec PRIVATE hip::host)
        endif()
        list(APPEND _raw_unit_test_targets test_rocmfp_mix_slice_matvec)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_rocmfp_mix_gateup_glu.cpp")
        # Backend-general: the kernels declare cudaStream_t and ggml's vendors/hip.h maps the
        # cuda* spellings onto hip*, so the same source builds for both. These were hip-only,
        # which left the qtype-105/106 numerics verified on gfx1151 alone.
        add_executable(test_rocmfp_mix_gateup_glu test/unit/test_rocmfp_mix_gateup_glu.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_rocmfp_mix_gateup_glu.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_rocmfp_mix_gateup_glu PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
            target_compile_definitions(test_rocmfp_mix_gateup_glu PRIVATE GGML_USE_HIP)
        else()
            set_source_files_properties(test/unit/test_rocmfp_mix_gateup_glu.cpp PROPERTIES LANGUAGE CUDA)
            set_target_properties(test_rocmfp_mix_gateup_glu PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
        endif()
        target_include_directories(test_rocmfp_mix_gateup_glu PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda)
        target_link_libraries(test_rocmfp_mix_gateup_glu PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_rocmfp_mix_gateup_glu PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_rocmfp_mix_gateup_glu PRIVATE hip::host)
        endif()
        list(APPEND _raw_unit_test_targets test_rocmfp_mix_gateup_glu)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_rocmfp_mix_glu_fusable.cpp")
        # Pure admission logic on tensor metadata -- no device work, no kernels. Deliberately
        # OUTSIDE the hip-only block: the predicate it checks lives in ggml-cuda.cu and is
        # compiled for both backends, so the negative cases are worth exercising under CUDA
        # too. Source language follows the backend.
        add_executable(test_rocmfp_mix_glu_fusable test/unit/test_rocmfp_mix_glu_fusable.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(test/unit/test_rocmfp_mix_glu_fusable.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(test_rocmfp_mix_glu_fusable PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        else()
            set_source_files_properties(test/unit/test_rocmfp_mix_glu_fusable.cpp PROPERTIES LANGUAGE CUDA)
            set_target_properties(test_rocmfp_mix_glu_fusable PROPERTIES CUDA_ARCHITECTURES "${_luce_archs}")
        endif()
        target_include_directories(test_rocmfp_mix_glu_fusable PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_rocmfp_mix_glu_fusable PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_rocmfp_mix_glu_fusable PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_rocmfp_mix_glu_fusable PRIVATE hip::host)
        endif()
        list(APPEND _raw_unit_test_targets test_rocmfp_mix_glu_fusable)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_mix_registry_teardown.cpp")
        # Synthetic fixture: exercises free_deepseek4_weights' registry teardown with a
        # hand-built weights object, so it needs no model and cannot pass vacuously.
        add_executable(test_ds4_mix_registry_teardown test/unit/test_ds4_mix_registry_teardown.cpp)
        target_include_directories(test_ds4_mix_registry_teardown PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_ds4_mix_registry_teardown PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_ds4_mix_registry_teardown PRIVATE LUCE_BACKEND_CUDA=1 GGML_USE_CUDA)
        endif()
        target_link_libraries(test_ds4_mix_registry_teardown PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ds4_mix_registry_teardown PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_ds4_mix_registry_teardown PRIVATE hip::host)
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_thinking_budget.cpp")
        # Thinking-budget force-close rule (common/thinking_budget.h). Header-only logic, so
        # this needs no backend, no ggml and no CUDA/HIP link at all.
        add_executable(test_thinking_budget test/unit/test_thinking_budget.cpp test/unit/test_unit_main.cpp)
        target_include_directories(test_thinking_budget PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        add_test(NAME thinking_budget COMMAND test_thinking_budget)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_dmix_entry_validation.cpp")
        # Pure validation logic against the loader's shared rule function: no model, no GPU.
        add_executable(test_ds4_dmix_entry_validation test/unit/test_ds4_dmix_entry_validation.cpp)
        target_include_directories(test_ds4_dmix_entry_validation PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_ds4_dmix_entry_validation PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_ds4_dmix_entry_validation PRIVATE LUCE_BACKEND_CUDA=1 GGML_USE_CUDA)
        endif()
        target_link_libraries(test_ds4_dmix_entry_validation PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ds4_dmix_entry_validation PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_ds4_dmix_entry_validation PRIVATE hip::host)
        endif()
    endif()
    # Optional Strix Halo regression; reuse the tokenizer in luce_common.
    if(LUCE_GPU_BACKEND STREQUAL "hip" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_paged_prefill_model.cpp")
        add_executable(test_ds4_paged_prefill_model test/unit/test_ds4_paged_prefill_model.cpp)
        target_include_directories(test_ds4_paged_prefill_model PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(test_ds4_paged_prefill_model PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        target_link_libraries(test_ds4_paged_prefill_model PRIVATE
            luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base hip::host)
    endif()
    # Optional full-model regression for paged DeepSeek V4.1 on the
    # ds41-r9700-gorgon profile: a sequence's tokens do not depend on the
    # sequences beside it. Needs the model and the box's expert placement.
    if(LUCE_GPU_BACKEND STREQUAL "hip" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_paged_exact_model.cpp")
        add_executable(test_ds4_paged_exact_model test/unit/test_ds4_paged_exact_model.cpp)
        target_include_directories(test_ds4_paged_exact_model PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(test_ds4_paged_exact_model PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP
            LUCE_MODEL_CARDS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../share/model_cards"
            LUCE_SERVER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test_ds4_paged_exact_model PRIVATE
            luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base hip::host)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_dspark_load.cpp")
        add_executable(test_ds4_dspark_load test/unit/test_ds4_dspark_load.cpp)
        target_include_directories(test_ds4_dspark_load PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/include)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_ds4_dspark_load PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_ds4_dspark_load PRIVATE LUCE_BACKEND_CUDA=1 GGML_USE_CUDA)
        endif()
        target_link_libraries(test_ds4_dspark_load PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET} ggml-base)
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_ds4_dspark_load PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_ds4_dspark_load PRIVATE hip::host)
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_draft_graph.cpp")
        add_executable(smoke_draft_graph test/smoke/smoke_draft_graph.cpp)
        target_include_directories(smoke_draft_graph PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(smoke_draft_graph PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_qwen3_forward.cpp")
        add_executable(smoke_qwen3_forward test/smoke/smoke_qwen3_forward.cpp)
        target_include_directories(smoke_qwen3_forward PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(smoke_qwen3_forward PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    # Pure speculative-prefix/rollback checks: no model, backend or GPU link. The ggml include dir is
    # needed for qwen4exp_internal.h's struct declarations (ggml_tensor*), not for linking ggml.
    add_executable(test_qwen4exp_mtp test/unit/test_qwen4exp_mtp.cpp)
    target_include_directories(test_qwen4exp_mtp PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
    add_test(NAME qwen4exp_mtp COMMAND test_qwen4exp_mtp)
    set_tests_properties(qwen4exp_mtp PROPERTIES LABELS cpu)
    list(APPEND _luce_cpu_test_targets test_qwen4exp_mtp)

    # Exercise synthetic gfx1151 MMID admission without initializing a GPU.
    add_executable(test_qwen4exp_mtp_dispatch test/unit/test_qwen4exp_mtp_dispatch.cpp)
    target_link_libraries(test_qwen4exp_mtp_dispatch PRIVATE ggml ${LUCE_GGML_BACKEND_TARGET})
    add_test(NAME qwen4exp_mtp_dispatch COMMAND test_qwen4exp_mtp_dispatch)
    set_tests_properties(qwen4exp_mtp_dispatch PROPERTIES LABELS cpu)
    list(APPEND _luce_cpu_test_targets test_qwen4exp_mtp_dispatch)
    add_executable(test_qwen4exp_chunk test/unit/test_qwen4exp_chunk.cpp)
    target_include_directories(test_qwen4exp_chunk PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_link_libraries(test_qwen4exp_chunk PRIVATE ggml)
    target_compile_options(test_qwen4exp_chunk PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-UNDEBUG>)
    add_test(NAME test_qwen4exp_chunk COMMAND test_qwen4exp_chunk)
    set_tests_properties(test_qwen4exp_chunk PROPERTIES LABELS cpu)
    list(APPEND _luce_cpu_test_targets test_qwen4exp_chunk)
    add_executable(test_qwen4exp_recall test/unit/test_qwen4exp_recall.cpp)
    target_include_directories(test_qwen4exp_recall PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_compile_options(test_qwen4exp_recall PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-UNDEBUG>)
    add_test(NAME test_qwen4exp_recall COMMAND test_qwen4exp_recall)
    set_tests_properties(test_qwen4exp_recall PROPERTIES LABELS cpu)
    list(APPEND _luce_cpu_test_targets test_qwen4exp_recall)
    add_executable(test_qwen4exp_carve test/unit/test_qwen4exp_carve.cpp)
    target_include_directories(test_qwen4exp_carve PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_compile_options(test_qwen4exp_carve PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-UNDEBUG>)
    add_test(NAME test_qwen4exp_carve COMMAND test_qwen4exp_carve)
    set_tests_properties(test_qwen4exp_carve PROPERTIES LABELS cpu)
    list(APPEND _luce_cpu_test_targets test_qwen4exp_carve)
    add_executable(test_qwen4exp_mrope test/unit/test_qwen4exp_mrope.cpp
        src/qwen35/qwen35_image_prompt.cpp)
    target_include_directories(test_qwen4exp_mrope PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_compile_options(test_qwen4exp_mrope PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-UNDEBUG>)
    add_test(NAME test_qwen4exp_mrope COMMAND test_qwen4exp_mrope)
    set_tests_properties(test_qwen4exp_mrope PROPERTIES LABELS cpu)
    list(APPEND _luce_cpu_test_targets test_qwen4exp_mrope)

    add_executable(test_qwen4exp_prefix_cache test/unit/test_qwen4exp_prefix_cache.cpp)
    target_include_directories(test_qwen4exp_prefix_cache PRIVATE ${LUCE_SRC_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
    target_link_libraries(test_qwen4exp_prefix_cache PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
    if(LUCE_GPU_BACKEND STREQUAL "cuda")
        # KvFlashPager's layout keys on LUCE_BACKEND_CUDA, which luce_common sets PRIVATE (HIP builds match through
        # ggml's GGML_USE_HIP). Without it this test's pager has no DMA members and luce_common reads past them.
        target_compile_definitions(test_qwen4exp_prefix_cache PRIVATE LUCE_BACKEND_CUDA=1)
    endif()
    # Not `cpu`: on a CUDA build its KVFlash pager records CUDA events, which the
    # hosted runner's driver stub refuses.
    add_test(NAME qwen4exp_prefix_cache COMMAND test_qwen4exp_prefix_cache)
    # Guards the batched verify's QSA rows: one synthetic full-attention layer (no model file), each slot's rows
    # against consecutive T=1 decode steps, bit for bit. Compiles qwen4exp_graph.cpp into the test for its builders.
    add_executable(test_qwen4exp_batched_verify_qsa test/unit/test_qwen4exp_batched_verify_qsa.cpp)
    target_include_directories(test_qwen4exp_batched_verify_qsa PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_link_libraries(test_qwen4exp_batched_verify_qsa PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
    add_test(NAME qwen4exp_batched_verify_qsa COMMAND test_qwen4exp_batched_verify_qsa)
    set_tests_properties(qwen4exp_batched_verify_qsa PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    # LUCE_Q4_INDEXER_RECALL on one synthetic layer: position-indexed raw keys under a pool, query capture, pooling and picks.
    add_executable(test_qwen4exp_indexer_recall test/unit/test_qwen4exp_indexer_recall.cpp)
    target_include_directories(test_qwen4exp_indexer_recall PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
    target_link_libraries(test_qwen4exp_indexer_recall PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
    add_test(NAME qwen4exp_indexer_recall COMMAND test_qwen4exp_indexer_recall)
    set_tests_properties(qwen4exp_indexer_recall PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_qwen4exp_forward.cpp")
        add_executable(smoke_qwen4exp_forward test/smoke/smoke_qwen4exp_forward.cpp)
        target_include_directories(smoke_qwen4exp_forward PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(smoke_qwen4exp_forward PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_inkling2_ops.cpp")
        add_executable(test_inkling2_ops test/unit/test_inkling2_ops.cpp)
        target_include_directories(test_inkling2_ops PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_inkling2_ops PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
        add_test(NAME inkling2_ops COMMAND test_inkling2_ops)
        set_tests_properties(inkling2_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_inkling2_kvflash.cpp")
        add_executable(test_inkling2_kvflash test/unit/test_inkling2_kvflash.cpp)
        target_include_directories(test_inkling2_kvflash PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_inkling2_kvflash PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
        add_test(NAME inkling2_kvflash COMMAND test_inkling2_kvflash)
        set_tests_properties(inkling2_kvflash PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_inkling2_seq_engine.cpp")
        add_executable(test_inkling2_seq_engine test/unit/test_inkling2_seq_engine.cpp)
        target_include_directories(test_inkling2_seq_engine PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/test)
        target_link_libraries(test_inkling2_seq_engine PRIVATE luce_common ggml ggml-cpu ${LUCE_GGML_BACKEND_TARGET})
        add_test(NAME inkling2_seq_engine COMMAND test_inkling2_seq_engine)
        set_tests_properties(inkling2_seq_engine PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_inkling2_forward.cpp")
        add_executable(smoke_inkling2_forward test/smoke/smoke_inkling2_forward.cpp)
        target_include_directories(smoke_inkling2_forward PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/test)
        target_link_libraries(smoke_inkling2_forward PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_qwen4exp_batched.cpp")
        add_executable(smoke_qwen4exp_batched test/smoke/smoke_qwen4exp_batched.cpp)
        target_include_directories(smoke_qwen4exp_batched PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/test)
        target_link_libraries(smoke_qwen4exp_batched PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_qwen4exp_batch_engine.cpp")
        add_executable(test_qwen4exp_batch_engine test/unit/test_qwen4exp_batch_engine.cpp)
        target_include_directories(test_qwen4exp_batch_engine PRIVATE ${LUCE_SRC_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/test)
        target_link_libraries(test_qwen4exp_batch_engine PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_vs_oracle.cpp")
        add_executable(test_vs_oracle test/unit/test_vs_oracle.cpp)
        target_include_directories(test_vs_oracle PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_vs_oracle PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_laguna_ttft.cpp")
        add_executable(bench_laguna_ttft test/bench/bench_laguna_ttft.cpp)
        target_include_directories(bench_laguna_ttft PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(bench_laguna_ttft PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_laguna_pflash.cpp")
        add_executable(bench_laguna_pflash test/bench/bench_laguna_pflash.cpp)
        target_include_directories(bench_laguna_pflash PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(bench_laguna_pflash PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_laguna_generate.cpp")
        add_executable(bench_laguna_generate test/bench/bench_laguna_generate.cpp)
        target_include_directories(bench_laguna_generate PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(bench_laguna_generate PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_laguna_spark.cpp")
        add_executable(bench_laguna_spark test/bench/bench_laguna_spark.cpp)
        target_include_directories(bench_laguna_spark PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(bench_laguna_spark PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    # Streams synthetic experts (a few hundred KiB) through a real CUDA device.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_moe_stream.cpp"
       AND LUCE_GPU_BACKEND STREQUAL "cuda")
        add_executable(test_moe_stream
            test/unit/test_unit_main.cpp
            test/unit/test_moe_stream.cpp)
        target_include_directories(test_moe_stream PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS}
            ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(test_moe_stream PRIVATE
            luce_common ggml ${LUCE_GGML_BACKEND_TARGET} CUDA::cudart)
        list(APPEND _raw_unit_test_targets test_moe_stream)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_laguna_daemon.cpp")
        add_executable(test_laguna_daemon test/unit/test_laguna_daemon.cpp)
        target_include_directories(test_laguna_daemon PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_laguna_daemon PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_generate.cpp")
        add_executable(test_generate test/unit/test_generate.cpp)
        target_include_directories(test_generate PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_generate PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_kvflash.cpp")
        add_executable(test_kvflash test/unit/test_kvflash.cpp)
        target_include_directories(test_kvflash PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        # Default --qkbench filler: a bundled real-token stream, tiled to the
        # requested length. Keeps the qk gate valid out of the box (uniform-
        # random filler has no Q/K contrast and collapses qk recall to ~LRU).
        target_compile_definitions(test_kvflash PRIVATE
            QKBENCH_FILLER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures/qkbench_filler.i32")
        target_link_libraries(test_kvflash PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            target_link_libraries(test_kvflash PRIVATE CUDA::cudart)
            target_compile_definitions(test_kvflash PRIVATE LUCE_BACKEND_CUDA=1)   # luce_common's KvFlashPager layout
        endif()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_paged_kv_pool.cpp")
        # Pure host-side allocator test: no model, ggml, or GPU is required.
        add_executable(test_paged_kv_pool
            test/unit/test_paged_kv_pool.cpp
            test/unit/test_deepseek4_page_layout.cpp
            test/unit/test_deepseek4_paged_cache.cpp
            src/deepseek4/deepseek4_paged_cache.cpp
            src/common/batching/paged_kv_pool.cpp)
        target_compile_definitions(test_paged_kv_pool PRIVATE LUCE_DS4_PLAN_ONLY=1)
        target_include_directories(test_paged_kv_pool PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_paged_kv_pool)
    endif()
    if(UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ds4_engram.cpp")
        # DeepSeek V4.1 Engram addressing and row decode: host only, no ggml or
        # GPU. The fixture writes its tables with POSIX file calls.
        add_executable(test_ds4_engram
            test/unit/test_ds4_engram.cpp
            src/deepseek4/deepseek4_engram.cpp
            src/common/platform_io.cpp)
        target_include_directories(test_ds4_engram PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        find_package(Threads REQUIRED)
        target_link_libraries(test_ds4_engram PRIVATE Threads::Threads)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_batch_slot_manager.cpp")
        # Host-side slot bookkeeping test (concurrent serving): no GPU.
        add_executable(test_batch_slot_manager
            test/unit/test_batch_slot_manager.cpp
            src/common/batching/batch_slot_manager.cpp
            src/common/batching/paged_kv_pool.cpp)
        target_include_directories(test_batch_slot_manager PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_batch_slot_manager)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_batching_dst.cpp")
        # Tier 0 deterministic simulation test over PagedKvPool, BatchSlotManager,
        # plan_prefill_slices_in_place, StagedAppends, and BasicPrefixCaptureTxn: pure CPU.
        add_executable(test_batching_dst
            test/unit/test_batching_dst.cpp
            src/common/batching/batch_slot_manager.cpp
            src/common/batching/paged_kv_pool.cpp)
        target_include_directories(test_batching_dst PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_batch_engine_contract.cpp")
        # BatchEngine conformance checker + the fakes that prove it bites: no GPU.
        add_executable(test_batch_engine_contract test/unit/test_batch_engine_contract.cpp)
        target_include_directories(test_batch_engine_contract PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_batch_engine_contract)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_batching_templates.cpp")
        # Centralized MoE vs Dense batching policy, validation, and contract tests: CPU only.
        add_executable(test_batching_templates
            test/unit/test_batching_templates.cpp
            src/common/batching/batch_slot_manager.cpp
            src/common/batching/paged_kv_pool.cpp)
        target_include_directories(test_batching_templates PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/test
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        target_link_libraries(test_batching_templates PRIVATE ggml)
        list(APPEND _raw_unit_test_targets test_batching_templates)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_parallel_prefix_txn.cpp")
        # Host-only ownership tests for the scheduler/cache capture ticket.
        add_executable(test_parallel_prefix_txn
            test/unit/test_parallel_prefix_txn.cpp)
        target_include_directories(test_parallel_prefix_txn PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_parallel_prefix_txn)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ddtree_path.cpp")
        # Pure host-side accepted-path/pending-token contract tests.
        add_executable(test_ddtree_path
            test/unit/test_ddtree_path.cpp
            src/common/ddtree.cpp)
        target_include_directories(test_ddtree_path PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_ddtree_path)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_chain_spec_shapes.cpp")
        # Pure host-side fixed-chain prefix, bucket, and EOS contracts.
        add_executable(test_chain_spec_shapes
            test/unit/test_chain_spec_shapes.cpp)
        target_include_directories(test_chain_spec_shapes PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_chain_spec_shapes)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_dflash2_selector_validation.cpp")
        # Pure host-side selector metadata/layout validation: no GPU.
        add_executable(test_dflash2_selector_validation
            test/unit/test_dflash2_selector_validation.cpp)
        target_include_directories(test_dflash2_selector_validation PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_dflash2_selector_validation)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_draft_swa.cpp")
        # Pure host-side draft SWA metadata/override policy tests.
        add_executable(test_draft_swa test/unit/test_draft_swa.cpp)
        target_include_directories(test_draft_swa PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(test_draft_swa PRIVATE luce_common)
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip") AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_draft_swa_multilane.cpp")
        # Opt-in real-model proof for post-window lane masks and packed draft parity.
        add_executable(test_draft_swa_multilane test/unit/test_draft_swa_multilane.cpp)
        target_include_directories(test_draft_swa_multilane PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_draft_swa_multilane PRIVATE
            luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_draft_swa_multilane)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_batch_plan.cpp")
        # Pure-host tests for model-neutral token-budget/FIFO planning.
        add_executable(test_batch_plan test/unit/test_batch_plan.cpp)
        target_include_directories(test_batch_plan PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_batch_plan)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_tool_checks.cpp")
        # Tool-use check decisions on OpenAI chat JSON: no model, no GPU.
        add_executable(test_tool_checks
            test/unit/test_tool_checks.cpp
            src/server/tool_checks.cpp)
        target_include_directories(test_tool_checks PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/test)
        target_link_libraries(test_tool_checks PRIVATE nlohmann_json::nlohmann_json)
        list(APPEND _raw_unit_test_targets test_tool_checks)
    endif()
    if(UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_client_send_buffer.cpp")
        # Buffered non-blocking client writer test (socketpair): no GPU.
        add_executable(test_client_send_buffer test/unit/test_client_send_buffer.cpp)
        target_include_directories(test_client_send_buffer PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        list(APPEND _raw_unit_test_targets test_client_send_buffer)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_dflash.cpp")
        add_executable(test_dflash test/unit/test_dflash.cpp)
        target_include_directories(test_dflash PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_dflash PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_dflash PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
        endif()
        target_link_libraries(test_dflash PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        # test_dflash uses cuda*/hip* runtime calls directly for fast rollback,
        # peer access, and target-layer split copies. Link the selected runtime.
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_dflash PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_dflash PRIVATE hip::host)
        endif()
        # OpenMP for parallel CPU top-K extraction in the ddtree path.
        find_package(OpenMP)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(test_dflash PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endif()

    # Tokenizer test harness (no GPU needed — links static lib for tokenizer + GGUF reader)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_tokenizer_harness.cpp")
        add_executable(test_tokenizer_harness test/unit/test_tokenizer_harness.cpp)
        target_include_directories(test_tokenizer_harness PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_tokenizer_harness PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_tokenizer_harness PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
        endif()
        target_link_libraries(test_tokenizer_harness PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_tokenizer_harness PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_tokenizer_harness PRIVATE hip::host)
        endif()
    endif()

    # ─── Unit tests (no GPU, no model files) ────────────────────────────
    # Shared image input: request transport and JPEG/PNG decoding.
    add_executable(test_image_input test/unit/test_image_input.cpp src/server/image_input.cpp)
    target_include_directories(test_image_input PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_image_input PRIVATE nlohmann_json::nlohmann_json)
    if(LUCE_IMAGE_CODECS)
        add_executable(test_image_decode test/unit/test_image_decode.cpp src/common/vision/image_decode.cpp)
        target_include_directories(test_image_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(test_image_decode PRIVATE image_codec_jpeg image_codec_png)
        list(APPEND _raw_unit_test_targets test_image_decode)
    endif()
    add_executable(test_image_resize test/unit/test_image_resize.cpp src/common/vision/image_resize.cpp)
    target_include_directories(test_image_resize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_executable(test_gpu_page_pool test/unit/test_gpu_page_pool.cpp src/common/gpu_page_pool.cpp)
    target_include_directories(test_gpu_page_pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_executable(test_qwen35_image test/unit/test_qwen35_image.cpp
        src/qwen35/qwen35_image_prompt.cpp src/qwen35/qwen35_vision.cpp
        src/common/vision/mmproj_file.cpp src/common/vision/image_resize.cpp)
    target_include_directories(test_qwen35_image PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_qwen35_image PRIVATE ggml ggml-base)
    list(APPEND _raw_unit_test_targets test_image_input test_image_resize test_gpu_page_pool
        test_qwen35_image)

    # DS4V image units: each test builds only the unit it covers.
    foreach(_ds4v_unit assembly integration policy prompt)
        add_executable(test_ds4v_image_${_ds4v_unit} test/unit/test_ds4v_image_${_ds4v_unit}.cpp)
        target_include_directories(test_ds4v_image_${_ds4v_unit} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/deepseek4)
        list(APPEND _raw_unit_test_targets test_ds4v_image_${_ds4v_unit})
    endforeach()
    target_sources(test_ds4v_image_assembly PRIVATE src/deepseek4/deepseek4_image_assembly.cpp)
    target_sources(test_ds4v_image_policy PRIVATE src/deepseek4/deepseek4_image_policy.cpp)
    target_sources(test_ds4v_image_prompt PRIVATE
        src/deepseek4/deepseek4_image_prompt.cpp
        src/deepseek4/deepseek4_vision_preprocess.cpp
        src/common/vision/image_resize.cpp)
    # DeepSeek V4.1 image input (plans checked against image_processor.py).
    add_executable(test_ds41v_image test/unit/test_ds41v_image.cpp
        src/deepseek4/deepseek4_image_prompt.cpp
        src/deepseek4/deepseek4_vision_preprocess.cpp
        src/deepseek4/deepseek4_image_assembly.cpp
        src/deepseek4/deepseek4_image_policy.cpp
        src/common/vision/image_resize.cpp)
    target_include_directories(test_ds41v_image PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/deepseek4)
    list(APPEND _raw_unit_test_targets test_ds41v_image)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_moe_source_page_range.cpp")
        add_executable(test_moe_source_page_range test/unit/test_moe_source_page_range.cpp)
        list(APPEND _raw_unit_test_targets test_moe_source_page_range)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_moe_input_ready.cpp")
        add_executable(test_moe_input_ready test/unit/test_moe_input_ready.cpp)
        target_include_directories(test_moe_input_ready PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        if(UNIX)
            target_link_libraries(test_moe_input_ready PRIVATE pthread)
        endif()
        list(APPEND _raw_unit_test_targets test_moe_input_ready)
    endif()

    # The production CUDA and ROCm images share this entrypoint. The test
    # drives it against a fake luce_server: native defaults stay with the
    # server, operator flags pass through and win, and device, context and
    # draft choices follow the probed hardware and model architecture.
    if(UNIX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_entrypoint.sh")
        add_test(
            NAME server_unit_entrypoint
            COMMAND bash
                "${CMAKE_CURRENT_SOURCE_DIR}/test/test_entrypoint.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/entrypoint.sh")
        set_tests_properties(server_unit_entrypoint PROPERTIES LABELS cpu)
    endif()

    add_executable(test_ggml_meta_split_layout test/unit/test_ggml_meta_split_layout.cpp)
    target_include_directories(test_ggml_meta_split_layout PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
        ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
    list(APPEND _raw_unit_test_targets test_ggml_meta_split_layout)

    # CPU-only contract test for the fail-closed layer-split tree boundary.
    add_executable(test_qwen35_split_tree_guard
        test/unit/test_qwen35_split_tree_guard.cpp)
    target_include_directories(test_qwen35_split_tree_guard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35)
    list(APPEND _raw_unit_test_targets test_qwen35_split_tree_guard)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_recurrent_snapshot.cpp")
        add_executable(test_recurrent_snapshot test/unit/test_recurrent_snapshot.cpp)
        target_include_directories(test_recurrent_snapshot PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_recurrent_snapshot PRIVATE
            luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_recurrent_snapshot)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_delta_net_specla.cpp")
        # GPU parity test: SpecLA topology-masked verify + factor-based state
        # reconstruction vs the fused sequential gated-delta-net kernel.
        # Exits 77 (ctest SKIP) when no GPU is present.
        add_executable(test_delta_net_specla test/unit/test_delta_net_specla.cpp)
        target_include_directories(test_delta_net_specla PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_delta_net_specla PRIVATE
            luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        list(APPEND _raw_unit_test_targets test_delta_net_specla)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_gdn_single_commit_gpu.cpp")
        # GDN single commit GPU checks (qwen35/gdn_single_commit.h): GDN final
        # state == last F32 checkpoint, and Qwen35DFlashTarget's committed state
        # with each set of parts on, each run checked against the off run's
        # digest. Exits 77 (ctest SKIP) when no GPU is present.
        add_executable(test_gdn_single_commit_gpu test/unit/test_gdn_single_commit_gpu.cpp)
        target_include_directories(test_gdn_single_commit_gpu PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_gdn_single_commit_gpu PRIVATE
            luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        set(_gdn_commit_digest "${CMAKE_CURRENT_BINARY_DIR}/gdn_single_commit_gpu.digest")
        add_test(NAME gdn_single_commit_gpu_off
            COMMAND test_gdn_single_commit_gpu --parts off --digest-out ${_gdn_commit_digest})
        set_tests_properties(gdn_single_commit_gpu_off PROPERTIES
            LABELS gpu SKIP_RETURN_CODE 77
            FIXTURES_SETUP gdn_single_commit_gpu_digest)
        foreach(_gdn_parts k ks kr ksr)
            add_test(NAME gdn_single_commit_gpu_${_gdn_parts}
                COMMAND test_gdn_single_commit_gpu --parts ${_gdn_parts}
                        --digest-expect ${_gdn_commit_digest})
            set_tests_properties(gdn_single_commit_gpu_${_gdn_parts} PROPERTIES
                LABELS gpu SKIP_RETURN_CODE 77
                FIXTURES_REQUIRED gdn_single_commit_gpu_digest)
        endforeach()
        foreach(_gdn_parts kr ksr)
            add_test(NAME gdn_single_commit_gpu_${_gdn_parts}_nographs
                COMMAND test_gdn_single_commit_gpu --parts ${_gdn_parts}
                        --digest-expect ${_gdn_commit_digest})
            set_tests_properties(gdn_single_commit_gpu_${_gdn_parts}_nographs PROPERTIES
                LABELS gpu SKIP_RETURN_CODE 77
                ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1"
                FIXTURES_REQUIRED gdn_single_commit_gpu_digest)
        endforeach()
        unset(_gdn_parts)
        unset(_gdn_commit_digest)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_gdn_single_replay_gpu.cpp")
        # SINGLE_REPLAY GPU check and microbench
        # (ggml-cuda-gdn-chain.h) on the production shape (48 v-heads, S_v 128,
        # 16 tokens): the mapped verify's attention output == the checkpoint
        # verify's, the replay commit == intermediate[commit_n - 1] bit for bit
        # for commit_n 1..16 (in place and out of place, 1 and 48 layers),
        # then the commit time per layer, reported (the 40 us budget gates
        # only with --budget). Exits 77 (ctest SKIP) without a GPU.
        add_executable(test_gdn_single_replay_gpu test/unit/test_gdn_single_replay_gpu.cpp)
        target_include_directories(test_gdn_single_replay_gpu PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS})
        target_link_libraries(test_gdn_single_replay_gpu PRIVATE
            luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        add_test(NAME gdn_single_replay_gpu COMMAND test_gdn_single_replay_gpu)
        set_tests_properties(gdn_single_replay_gpu PROPERTIES
            LABELS gpu SKIP_RETURN_CODE 77)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_server_unit.cpp")
        set(_server_unit_sources
            test/unit/test_unit_main.cpp
            test/unit/test_server_unit.cpp
            test/unit/test_model_routing.cpp
            test/unit/test_luce_engine.cpp
            test/unit/test_paged_kv_offload.cpp
            test/unit/test_kv_slot_residency.cpp
            test/unit/test_anchor_params.cpp
            test/unit/test_derived_scalars.cpp
            test/unit/test_adaptive_spec_width.cpp
            test/unit/test_prompt_lookup.cpp
            test/unit/test_immutable_graph_input_pool.cpp
            test/unit/test_mmq_tile_selection.cpp
            test/unit/test_mixed_mmq_policy.cpp
            test/unit/test_spec_acceptance.cpp
            test/unit/test_output_constraint.cpp
            test/unit/test_tool_call_tags.cpp
            test/unit/test_gbnf.cpp
            test/unit/test_ds4_spec_sampling.cpp
            test/unit/test_inkling2_top_cands.cpp
            test/unit/test_penalty_history.cpp
            test/unit/test_chain_sampled_verify.cpp
            test/unit/test_ds4_env.cpp
            test/unit/test_kvflash_ubatch.cpp
            test/unit/test_kvflash_state_ladder.cpp
            test/unit/test_kvflash_restore_plan.cpp
            test/unit/test_kvflash_live_restore.cpp
            test/unit/test_kvflash_resume.cpp
            test/unit/test_dflash_window.cpp
            test/unit/test_qwen35_mask_upload.cpp
            test/unit/test_adaptive_keep_ratio.cpp
            test/unit/test_skip_park_guard.cpp
            test/unit/test_admission.cpp
            test/unit/test_engine_load.cpp
            test/unit/test_restore_delta.cpp
            test/unit/test_restore_bounds.cpp
            test/unit/test_chain_rollback_policy.cpp
            test/unit/test_qwen35_ar_input_order.cpp
            test/unit/test_qwen35_keep_base_graph.cpp
            test/unit/test_qwen35_swap_snapshot_cache.cpp
            test/unit/test_qwen35_single_replay_graph.cpp
            test/unit/test_sampled_verify.cpp
            test/unit/test_ddtree_tau.cpp
            test/pflash/test_pflash_drafter_ipc.cpp
            test/pflash/test_pflash_selection.cpp
            test/pflash/test_pflash_unified.cpp
            test/pflash/test_pflash_request_probe.cpp
            test/pflash/test_pflash_query_candidates.cpp
            test/pflash/test_pflash_scoring_resume.cpp
            test/pflash/test_pflash_session_offload.cpp
            test/unit/test_qwen35_causal_mask.cpp
            test/unit/test_gguf_mmap.cpp
            test/unit/test_kv_quant.cpp
            test/unit/test_kvflash_pager_serde.cpp
            test/unit/test_kvflash_pager_truncate.cpp
            test/unit/test_pooled_snapshot_blob.cpp
            test/unit/test_kvflash_placement.cpp
            test/unit/test_kvflash_pool_sizing.cpp
            test/unit/test_kvflash_pflash_map.cpp
            test/unit/test_kvflash_fused_mass.cpp
            test/unit/test_kvflash_pager_recall.cpp
            test/unit/test_kvflash_pager_reselect_fence.cpp
            test/unit/test_kvflash_pager_clean_evict.cpp
            test/unit/test_kvflash_prefill_reselect.cpp
            test/unit/test_kvflash_think_rewind.cpp
            test/unit/test_kvflash_pin_preamble.cpp
            test/unit/test_qwen35moe_routing_stats.cpp
            test/unit/test_qwen35moe_expert_placement.cpp
            test/unit/test_qwen35moe_swap_manager.cpp
            test/unit/test_mmq_streamk_schedule.cpp
            test/unit/test_moe_hybrid_storage.cpp
            test/unit/test_meta_buffer_oom.cpp
            test/unit/test_tensor_file_reader.cpp
            test/unit/test_lora.cpp
            test/unit/test_context_prune.cpp)
        # Swap groups are POSIX only (flock, kill, sockets).
        if(NOT WIN32)
            list(APPEND _server_unit_sources test/unit/test_swap_group.cpp)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            list(APPEND _server_unit_sources
                test/unit/test_gpu_sampler_cuda.cpp
                test/unit/test_kvflash_pager_cuda_race.cpp
                test/unit/test_draft_topk_cuda.cpp)
        endif()
        add_executable(test_server_unit ${_server_unit_sources})
        target_sources(test_server_unit PRIVATE
            src/server/http_server.cpp
            src/server/residency.cpp
            src/server/swap_group.cpp
            src/server/api_adapters.cpp
            src/server/scheduler.cpp
            src/server/model_card.cpp
            src/server/prompt_normalize.cpp)
        target_include_directories(test_server_unit PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda
            ${CMAKE_CURRENT_SOURCE_DIR}/src/common)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_server_unit PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_server_unit PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
        endif()
        if(CURL_FOUND)
            target_compile_definitions(test_server_unit PRIVATE LUCE_HAS_CURL=1)
        endif()
        # The chat golden corpus (test/chat_golden), read at run time.
        target_compile_definitions(test_server_unit PRIVATE
            LUCE_CHAT_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/chat_golden")
        if(CURL_FOUND)
            target_link_libraries(test_server_unit PRIVATE CURL::libcurl)
        endif()
        target_link_libraries(test_server_unit PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET})
        if(WIN32)
            target_link_libraries(test_server_unit PRIVATE ws2_32)
        endif()
        if(UNIX)
            target_link_libraries(test_server_unit PRIVATE pthread)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_server_unit PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_server_unit PRIVATE hip::host)
        endif()
        if(CMAKE_CROSSCOMPILING)
            # Runtime discovery cannot execute a target binary on the build
            # host. Register one aggregate test instead; CMake prepends the
            # target's CROSSCOMPILING_EMULATOR when one is configured.
            add_test(NAME server_unit COMMAND test_server_unit)
            set_tests_properties(server_unit PROPERTIES LABELS cpu)
        else()
            set(_server_unit_ctest_generated
                "${CMAKE_CURRENT_BINARY_DIR}/test_server_unit_discovered_tests.cmake")
            set(_server_unit_ctest_include
                "${CMAKE_CURRENT_BINARY_DIR}/test_server_unit_discovered_tests_include.cmake")
            file(GENERATE OUTPUT "${_server_unit_ctest_include}"
                CONTENT "include([==[${_server_unit_ctest_generated}]==] OPTIONAL)\n")
            set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
                "${_server_unit_ctest_include}")
            add_custom_command(TARGET test_server_unit POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_EXECUTABLE=$<TARGET_FILE:test_server_unit>
                    -DTEST_WORKING_DIR=${CMAKE_CURRENT_BINARY_DIR}
                    -DCTEST_FILE=${_server_unit_ctest_generated}
                    -DTEST_PREFIX=test_server_unit.
                    -DTEST_LABELS=cpu
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/DiscoverCppUnitTests.cmake
                VERBATIM
                COMMENT "Discovering CppUnitTestFramework tests for test_server_unit")
            unset(_server_unit_ctest_generated)
            unset(_server_unit_ctest_include)
        endif()
        # The Qwen35 mask upload cases again with the full-width kill switch
        # (read once per process, so it needs its own run).
        add_test(NAME server_unit_qwen35_mask_full_width
            COMMAND test_server_unit Qwen35MaskUploadFixture)
        set_tests_properties(server_unit_qwen35_mask_full_width PROPERTIES
            ENVIRONMENT "LUCE_QWEN35_MASK_FULL_WIDTH=1" LABELS cpu)
        unset(_server_unit_sources)
        list(APPEND _raw_unit_test_targets test_server_unit)
        list(APPEND _luce_cpu_test_targets test_server_unit)
    endif()

    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_load_draft.cpp"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_load_target.cpp"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/smoke/smoke_load_target_laguna.cpp"
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_paged_attention.cpp")
        add_executable(test_model_smoke
            test/unit/test_unit_main.cpp
            test/smoke/smoke_load_draft.cpp
            test/smoke/smoke_load_target.cpp
            test/smoke/smoke_load_target_laguna.cpp
            test/unit/test_paged_attention.cpp
            test/unit/test_decode_kv_offload_gpu.cpp)
        target_include_directories(test_model_smoke PRIVATE
            ${LUCE_SRC_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_model_smoke PRIVATE
                LUCE_BACKEND_HIP=1
                GGML_USE_HIP)
        else()
            target_compile_definitions(test_model_smoke PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
        endif()
        target_link_libraries(test_model_smoke PRIVATE
            luce_common
            ggml
            ggml-base
            ${LUCE_GGML_BACKEND_TARGET})
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(test_model_smoke PRIVATE CUDA::cudart)
        else()
            target_link_libraries(test_model_smoke PRIVATE hip::host)
        endif()
        if(CMAKE_CROSSCOMPILING)
            add_test(NAME model_smoke COMMAND test_model_smoke)
            set_tests_properties(model_smoke PROPERTIES SKIP_RETURN_CODE 77)
        else()
            set(_model_smoke_ctest_generated
                "${CMAKE_CURRENT_BINARY_DIR}/test_model_smoke_discovered_tests.cmake")
            set(_model_smoke_ctest_include
                "${CMAKE_CURRENT_BINARY_DIR}/test_model_smoke_discovered_tests_include.cmake")
            file(GENERATE OUTPUT "${_model_smoke_ctest_include}"
                CONTENT "include([==[${_model_smoke_ctest_generated}]==] OPTIONAL)\n")
            set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
                "${_model_smoke_ctest_include}")
            add_custom_command(TARGET test_model_smoke POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_EXECUTABLE=$<TARGET_FILE:test_model_smoke>
                    -DTEST_WORKING_DIR=${CMAKE_CURRENT_BINARY_DIR}
                    -DCTEST_FILE=${_model_smoke_ctest_generated}
                    -DTEST_PREFIX=test_model_smoke.
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/DiscoverCppUnitTests.cmake
                VERBATIM
                COMMENT "Discovering CppUnitTestFramework tests for test_model_smoke")
            unset(_model_smoke_ctest_generated)
            unset(_model_smoke_ctest_include)
        endif()
        list(APPEND _raw_unit_test_targets test_model_smoke)
    endif()

    # Backend planning and feature/architecture gate tests. The plan builder,
    # check_feature_compatibility(), collect_feature_warnings(), and the
    # capability table are pure policy, so this target compiles only their
    # sources and placement_config.cpp. It needs no luce_common, ggml, or GPU
    # toolkit. This keeps policy rules testable in seconds instead of behind a
    # full backend build, which is why these tests do not live in
    # test_server_unit.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_feature_gate.cpp")
        add_executable(test_feature_gate test/unit/test_feature_gate.cpp)
        target_sources(test_feature_gate PRIVATE
            test/unit/test_backend_plan.cpp
            test/unit/test_launch_policy.cpp
            test/unit/test_kfd_topology.cpp
            src/common/backend_plan.cpp
            src/common/feature_gate.cpp
            src/kv_quant.cpp
            src/placement/placement_config.cpp)
        target_include_directories(test_feature_gate PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/src/common
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include)
        # The launch profiles are the repository's model cards.
        target_link_libraries(test_feature_gate PRIVATE nlohmann_json::nlohmann_json)
        target_compile_definitions(test_feature_gate PRIVATE
            LUCE_MODEL_CARDS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../share/model_cards"
            LUCE_SERVER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        # compiled_placement_backend() is decided by these defines, so the
        # gate must be tested with the same ones the server is built with.
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(test_feature_gate PRIVATE
                LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        else()
            target_compile_definitions(test_feature_gate PRIVATE
                LUCE_BACKEND_CUDA=1)
        endif()
    endif()

    # luce_discover_cppunit_tests(<target> [<label>...]) — the labels are
    # set on every discovered case (or on the aggregate test when
    # cross-compiling).
    function(luce_discover_cppunit_tests target)
        set(_test_labels ${ARGN})
        if(CMAKE_CROSSCOMPILING)
            add_test(NAME "${target}" COMMAND ${target})
            set_tests_properties("${target}" PROPERTIES
                SKIP_RETURN_CODE 77 LABELS "${_test_labels}")
            return()
        endif()

        set(_ctest_generated
            "${CMAKE_CURRENT_BINARY_DIR}/${target}_discovered_tests.cmake")
        set(_ctest_include
            "${CMAKE_CURRENT_BINARY_DIR}/${target}_discovered_tests_include.cmake")
        file(GENERATE OUTPUT "${_ctest_include}"
            CONTENT "include([==[${_ctest_generated}]==] OPTIONAL)\n")
        set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
            "${_ctest_include}")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                -DTEST_EXECUTABLE=$<TARGET_FILE:${target}>
                -DTEST_WORKING_DIR=${CMAKE_CURRENT_BINARY_DIR}
                -DCTEST_FILE=${_ctest_generated}
                -DTEST_PREFIX=${target}.
                "-DTEST_LABELS=${_test_labels}"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/DiscoverCppUnitTests.cmake
            VERBATIM
            COMMENT "Discovering CppUnitTestFramework tests for ${target}")
    endfunction()

    set(_cppunit_test_targets
        test_server_unit
        test_model_smoke)
    set(_new_cppunit_test_targets
        test_blocking_row_pool
        test_kernel_qualification_core
        test_platform_compat
        test_draft_swa
        test_feature_gate
        test_qwen35_split_tree_guard
        test_recurrent_snapshot
        test_ds4_mix_registry_teardown
        test_ds4_dmix_entry_validation
        test_ggml_rmsnorm_batch
        test_ggml_cluster_allreduce
        test_cluster_unit
        test_qwen35_tensor_parallel
        test_capture_safe_copies
        test_flashprefill_kernels
        test_cuda_comm_api
        test_mmq_streamk_iq4_xs
        test_rms_norm_hip
        test_rope_tail
        test_paged_kv_pool
        test_batching_dst
        test_ds4_engram
        test_ggml_host_mailbox_cuda
        test_rocmfp3_mix_registry
        test_rocmfp_mix_slice_matvec
        test_rocmfp_mix_gateup_glu
        test_rocmfp_mix_glu_fusable
        test_cuda_copy_batch
        test_qn_split_fusions
        test_uma_budget
        test_mmq_tile_twin_gate
        test_gdn_single_commit
        test_glue_fusions)
    foreach(_cppunit_target IN LISTS _new_cppunit_test_targets)
        if(TARGET ${_cppunit_target})
            target_sources(${_cppunit_target} PRIVATE test/unit/test_unit_main.cpp)
            if(_cppunit_target IN_LIST _luce_cpu_cppunit_targets)
                luce_discover_cppunit_tests(${_cppunit_target} cpu)
                list(APPEND _luce_cpu_test_targets ${_cppunit_target})
            else()
                luce_discover_cppunit_tests(${_cppunit_target})
            endif()
            list(APPEND _cppunit_test_targets ${_cppunit_target})
            list(APPEND _raw_unit_test_targets ${_cppunit_target})
        endif()
    endforeach()
    unset(_new_cppunit_test_targets)

    if(_raw_unit_test_targets)
        foreach(_unit_target IN LISTS _raw_unit_test_targets)
            list(FIND _cppunit_test_targets "${_unit_target}" _cppunit_target_index)
            if(_cppunit_target_index EQUAL -1)
                # Preserve the established CTest names used by CI filters and
                # downstream scripts even though dependency tracking uses the
                # executable target names.
                set(_unit_ctest_name "${_unit_target}")
                if(_unit_target STREQUAL "test_cuda_pool_shutdown")
                    set(_unit_ctest_name cuda_pool_shutdown)
                elseif(_unit_target STREQUAL "test_rocmfp4")
                    set(_unit_ctest_name rocmfp4_reference)
                elseif(_unit_target STREQUAL "test_rocmfpx")
                    set(_unit_ctest_name rocmfpx_reference)
                elseif(_unit_target STREQUAL "test_rms_norm_hip")
                    set(_unit_ctest_name rms_norm_hip)
                elseif(_unit_target STREQUAL "test_deepseek4_mmid_grouped_cuda")
                    set(_unit_ctest_name deepseek4_mmid_grouped_cuda)
                elseif(_unit_target STREQUAL "test_draft_topk_cuda")
                    set(_unit_ctest_name draft_topk_cuda)
                elseif(_unit_target STREQUAL "test_deepseek4_unit")
                    set(_unit_ctest_name deepseek4_unit)
                elseif(_unit_target STREQUAL "test_qwen35_split_tree_guard")
                    set(_unit_ctest_name qwen35_split_tree_guard)
                elseif(_unit_target STREQUAL "test_recurrent_snapshot")
                    set(_unit_ctest_name recurrent_snapshot)
                elseif(_unit_target STREQUAL "test_paged_kv_pool")
                    set(_unit_ctest_name paged_kv_pool)
                endif()
                add_test(NAME "${_unit_ctest_name}" COMMAND ${_unit_target})
                set_tests_properties("${_unit_ctest_name}" PROPERTIES SKIP_RETURN_CODE 77)
                if(_unit_ctest_name IN_LIST _luce_cpu_ctest_names)
                    set_tests_properties("${_unit_ctest_name}" PROPERTIES LABELS cpu)
                    list(APPEND _luce_cpu_test_targets ${_unit_target})
                endif()
                if(_unit_target STREQUAL "test_direct_zero_uid_graph_aba")
                    set_tests_properties("${_unit_ctest_name}" PROPERTIES TIMEOUT 60)
                endif()
                if(_unit_target STREQUAL "test_rocmfp3_mix_registry")
                    # Its leak assertion reads GLOBAL free VRAM (cudaMemGetInfo) before and
                    # after 4000 register/unregister cycles, so any other test allocating on
                    # the device concurrently is charged to it as a leak. Observed exactly
                    # that: passes alone, and under `ctest -j 3` reported a 591 MB "leak" that
                    # belonged to a neighbour. Serialise it rather than loosen the threshold --
                    # a tolerance wide enough to absorb another test's allocation would be wide
                    # enough to hide the leak this test exists to catch.
                    set_tests_properties("${_unit_ctest_name}" PROPERTIES RUN_SERIAL TRUE)
                endif()
            endif()
        endforeach()
        if(TARGET test_glue_fusions_gpu)
            set_tests_properties(test_glue_fusions_gpu PROPERTIES LABELS gpu)
        endif()
        # test_paged_attn_wmma runs one route per process (the env selects it
        # and the launch counter pins it), so the auto-registered case above
        # only ever exercises the default WMMA route. Register the V_DOT2 pass
        # as a second case; the test fails on a route mismatch, so CI gates
        # both routes and each writes its own dump.
        if(TARGET test_paged_attn_wmma)
            add_test(NAME paged_attn_vdot2_route COMMAND test_paged_attn_wmma)
            set_tests_properties(paged_attn_vdot2_route PROPERTIES
                SKIP_RETURN_CODE 77
                ENVIRONMENT "LUCE_PAGED_WMMA=0")
        endif()
        unset(_unit_ctest_name)
        unset(_cppunit_target_index)
    endif()
    unset(_cppunit_test_targets)

    # 'make check' — build every registered unit-test target, including the
    # lightweight feature gate added on main, then run the complete CTest set.
    set(_check_deps ${_raw_unit_test_targets})
    if(TARGET test_platform_compat)
        list(APPEND _check_deps test_platform_compat)
    endif()
    if(TARGET test_feature_gate)
        list(APPEND _check_deps test_feature_gate)
    endif()
    if(_check_deps)
        add_custom_target(check
            COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
            DEPENDS ${_check_deps}
            COMMENT "Building and running unit tests"
        )
    else()
        add_custom_target(check
            COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
            COMMENT "No unit-test binaries are enabled in this configuration"
        )
    endif()

    if(LUCE_COVERAGE)
        set(_coverage_report_dir "${CMAKE_CURRENT_BINARY_DIR}/coverage")
        set(_coverage_profile_dir "${_coverage_report_dir}/raw")
        set(_coverage_object_list "${CMAKE_CURRENT_BINARY_DIR}/coverage_objects.txt")
        set(_coverage_objects)
        set(_coverage_deps)
        set(_coverage_ctest_exclude)
        foreach(_coverage_target IN LISTS _check_deps)
            if(TARGET ${_coverage_target})
                get_target_property(_coverage_sources ${_coverage_target} SOURCES)
                set(_coverage_has_device_source FALSE)
                foreach(_coverage_source IN LISTS _coverage_sources)
                    get_source_file_property(_coverage_source_language
                        "${_coverage_source}" LANGUAGE)
                    if(_coverage_source MATCHES "\\.cu$" OR
                       _coverage_source_language STREQUAL "CUDA" OR
                       _coverage_source_language STREQUAL "HIP")
                        set(_coverage_has_device_source TRUE)
                        break()
                    endif()
                endforeach()
                unset(_coverage_source)
                unset(_coverage_source_language)

                if(_coverage_has_device_source)
                    # Host-side LLVM coverage cannot instrument CUDA sources.
                    # Skip their standalone CTest entry and do not build them.
                    list(APPEND _coverage_ctest_exclude "^${_coverage_target}$")
                else()
                    list(APPEND _coverage_deps ${_coverage_target})
                    list(APPEND _coverage_objects "$<TARGET_FILE:${_coverage_target}>")
                endif()
                unset(_coverage_has_device_source)
                unset(_coverage_sources)
            endif()
        endforeach()

        if(NOT _coverage_objects)
            message(FATAL_ERROR
                "LUCE_COVERAGE requires at least one registered test target")
        endif()

        file(GENERATE
            OUTPUT "${_coverage_object_list}"
            CONTENT "$<JOIN:${_coverage_objects},\n>\n")

        if(_coverage_ctest_exclude)
            list(JOIN _coverage_ctest_exclude "|" _coverage_ctest_exclude_regex)
        else()
            set(_coverage_ctest_exclude_regex "")
        endif()

        # This target intentionally depends on the test binaries rather than
        # `check`: CTest must run with LLVM_PROFILE_FILE set to capture data.
        add_custom_target(coverage
            COMMAND ${CMAKE_COMMAND} -E rm -rf "${_coverage_report_dir}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_coverage_profile_dir}"
            COMMAND ${CMAKE_COMMAND}
                "-DCTEST_EXECUTABLE=${CMAKE_CTEST_COMMAND}"
                "-DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                "-DCTEST_EXCLUDE_REGEX=${_coverage_ctest_exclude_regex}"
                "-DLLVM_COV=${LUCE_LLVM_COV_EXECUTABLE}"
                "-DLLVM_PROFDATA=${LUCE_LLVM_PROFDATA_EXECUTABLE}"
                "-DPROFILE_DIR=${_coverage_profile_dir}"
                "-DPROFILE_DATA=${_coverage_report_dir}/coverage.profdata"
                "-DOBJECT_LIST_FILE=${_coverage_object_list}"
                "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/src"
                "-DHTML_DIR=${_coverage_report_dir}/html"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunCoverageTests.cmake"
            DEPENDS ${_coverage_deps}
            USES_TERMINAL
            VERBATIM
            COMMENT "Running CTest and generating LLVM coverage reports")

        unset(_coverage_report_dir)
        unset(_coverage_profile_dir)
        unset(_coverage_object_list)
        unset(_coverage_objects)
        unset(_coverage_deps)
        unset(_coverage_ctest_exclude)
        unset(_coverage_ctest_exclude_regex)
        unset(_coverage_target)
    endif()

    unset(_check_deps)
    unset(_raw_unit_test_targets)

    if(LUCE_GPU_BACKEND STREQUAL "cuda")
    # internal.h includes <cuda_runtime.h> when GGML_USE_CUDA is set; link
    # CUDA::cudart so the toolkit headers are on the compile line (same as
    # test_dflash historically had alone).
    set(_luce_internal_h_cuda_tests
        smoke_draft_graph
        test_vs_oracle
        bench_laguna_ttft
        bench_laguna_pflash
        bench_laguna_generate
        test_generate
        test_dflash
        test_model_smoke
    )
    foreach(_t IN LISTS _luce_internal_h_cuda_tests)
        if(TARGET ${_t})
            target_link_libraries(${_t} PRIVATE CUDA::cudart)
        endif()
    endforeach()
    endif()

    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS
           "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_kernel_qualification_gdn.cpp")
        luce_add_ggml_gpu_executable(
            test_kernel_qualification_gdn
            test/unit/test_kernel_qualification_gdn.cpp)
        add_test(
            NAME kernel_qualification_gdn
            COMMAND test_kernel_qualification_gdn)
        set_tests_properties(
            kernel_qualification_gdn PROPERTIES SKIP_RETURN_CODE 77)
        if(TARGET check)
            add_dependencies(check test_kernel_qualification_gdn)
        endif()
    endif()

    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS
           "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_kernel_qualification_moe_ds4.cpp")
        add_executable(
            test_kernel_qualification_moe_ds4
            test/unit/test_kernel_qualification_moe_ds4.cpp)
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            set_source_files_properties(
                test/unit/test_kernel_qualification_moe_ds4.cpp PROPERTIES LANGUAGE HIP)
            set_target_properties(
                test_kernel_qualification_moe_ds4 PROPERTIES
                HIP_ARCHITECTURES "${_luce_archs}")
            target_compile_definitions(
                test_kernel_qualification_moe_ds4 PRIVATE GGML_USE_HIP)
            target_link_libraries(
                test_kernel_qualification_moe_ds4 PRIVATE hip::host)
        else()
            set_source_files_properties(
                test/unit/test_kernel_qualification_moe_ds4.cpp PROPERTIES LANGUAGE CUDA)
            set_target_properties(
                test_kernel_qualification_moe_ds4 PROPERTIES
                CUDA_ARCHITECTURES "${_luce_archs}")
            target_link_libraries(
                test_kernel_qualification_moe_ds4 PRIVATE CUDA::cudart)
        endif()
        target_include_directories(
            test_kernel_qualification_moe_ds4 PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/include
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/src/ggml-cuda
            ${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp/ggml/rocmfpx)
        target_link_libraries(
            test_kernel_qualification_moe_ds4 PRIVATE
            ggml ggml-base ${LUCE_GGML_BACKEND_TARGET})
        add_test(
            NAME kernel_qualification_moe_ds4
            COMMAND test_kernel_qualification_moe_ds4)
        set_tests_properties(
            kernel_qualification_moe_ds4 PROPERTIES SKIP_RETURN_CODE 77)
        if(TARGET check)
            add_dependencies(check test_kernel_qualification_moe_ds4)
        endif()
    endif()

    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_batched_gdn.cpp")
        luce_add_ggml_gpu_executable(
            test_batched_gdn test/unit/test_batched_gdn.cpp)
        add_test(NAME batched_gdn COMMAND test_batched_gdn)
        add_test(NAME batched_gdn_cpu COMMAND test_batched_gdn --cpu)
        set_tests_properties(batched_gdn_cpu PROPERTIES LABELS cpu)
        list(APPEND _luce_cpu_test_targets test_batched_gdn)
        if(TARGET check)
            add_dependencies(check test_batched_gdn)
        endif()
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_ssm_conv_step_tiled.cpp")
        luce_add_ggml_gpu_executable(
            test_ssm_conv_step_tiled test/unit/test_ssm_conv_step_tiled.cpp)
        add_test(NAME ssm_conv_step_tiled COMMAND test_ssm_conv_step_tiled)
        if(TARGET check)
            add_dependencies(check test_ssm_conv_step_tiled)
        endif()
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_gdn_replay_log.cpp")
        luce_add_ggml_gpu_executable(
            test_gdn_replay_log
            test/unit/test_gdn_replay_log.cpp)
        add_test(NAME gdn_replay_log COMMAND test_gdn_replay_log)
        add_test(
            NAME gdn_replay_log_gallocr
            COMMAND test_gdn_replay_log --gallocr-only)
        add_test(
            NAME gdn_replay_log_preflight
            COMMAND test_gdn_replay_log --preflight-only)
        if(TARGET check)
            add_dependencies(check test_gdn_replay_log)
        endif()
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_gdn_scalar_replay_bits.cpp")
        luce_add_ggml_gpu_executable(
            test_gdn_scalar_replay_bits
            test/unit/test_gdn_scalar_replay_bits.cpp)
        add_test(NAME gdn_scalar_replay_bits COMMAND test_gdn_scalar_replay_bits)
        if(TARGET check)
            add_dependencies(check test_gdn_scalar_replay_bits)
        endif()
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/unit/test_concat_transpose.cpp")
        luce_add_ggml_gpu_executable(
            test_concat_transpose test/unit/test_concat_transpose.cpp)
        add_test(NAME concat_transpose COMMAND test_concat_transpose)
        if(TARGET check)
            add_dependencies(check test_concat_transpose)
        endif()
    endif()
    if((LUCE_GPU_BACKEND STREQUAL "cuda" OR
        LUCE_GPU_BACKEND STREQUAL "hip")
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/bench/bench_paged_attention.cpp")
        luce_add_ggml_gpu_executable(
            bench_paged_attention test/bench/bench_paged_attention.cpp)
    endif()
endif()

# ─── MOSS-Image: text-to-image engine inside luce_server ────────────
# luce_server runs it when the model GGUF's architecture is moss-image. The
# kernels are RDNA4 (gfx12) WMMA; on other GPUs the engine refuses to load.
# Like the DS4V vision ops it needs the hipBLASLt development package, and
# builds without it (or without zlib) leave the engine out.
option(LUCE_MOSS_IMAGE "Build the MOSS-Image text-to-image engine into luce_server (HIP)" ON)
if(LUCE_SERVER AND LUCE_MOSS_IMAGE AND LUCE_GPU_BACKEND STREQUAL "hip")
    find_package(hipblaslt QUIET)
    find_package(ZLIB QUIET)
    if(NOT hipblaslt_FOUND OR NOT ZLIB_FOUND)
        message(STATUS "hipBLASLt or zlib not found: luce_server without MOSS-Image")
    else()
        set(_luce_moss_image_kernels
            src/moss_image/dit_kernels.cu
            src/moss_image/sampler_kernels.cu
            src/moss_image/vae_kernels.cu)
        add_library(luce_moss_image STATIC
            src/moss_image/blas.cpp
            src/moss_image/image_server.cpp
            src/moss_image/pipeline.cpp
            src/moss_image/png.cpp
            src/moss_image/text_encoder.cpp
            src/moss_image/weights.cpp
            ${_luce_moss_image_kernels})
        set_source_files_properties(${_luce_moss_image_kernels} PROPERTIES LANGUAGE HIP)
        set_target_properties(luce_moss_image PROPERTIES HIP_ARCHITECTURES "${_luce_archs}")
        target_include_directories(luce_moss_image PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        target_compile_definitions(luce_moss_image PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
        target_link_libraries(luce_moss_image
            PUBLIC luce_common
            PRIVATE roc::hipblaslt ZLIB::ZLIB)
    endif()
endif()

if(LUCE_SERVER)

    # ─── luce_server: native C++ HTTP server ─────────────────────────
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/server/server_main.cpp")
        find_package(CURL QUIET)
        if(NOT CURL_FOUND)
            message(WARNING "CURL not found — building luce_server without passthrough proxy")
        endif()
        add_executable(luce_server
            src/server/server_main.cpp
            src/server/http_server.cpp
            src/server/residency.cpp
            src/server/swap_group.cpp
            src/server/api_adapters.cpp
            src/server/scheduler.cpp
            src/server/model_card.cpp
            src/server/prompt_normalize.cpp
        )
        target_include_directories(luce_server PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        # This script executes the server directly on the build host.
        if(LUCE_TESTS AND NOT CMAKE_CROSSCOMPILING)
            add_dependencies(check luce_server)
            if(TARGET coverage)
                add_dependencies(coverage luce_server)
            endif()
            add_test(NAME server_cli_model_names
                COMMAND ${CMAKE_COMMAND}
                    -DSERVER=$<TARGET_FILE:luce_server>
                    -DBACKEND=${LUCE_GPU_BACKEND}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/test/test_model_names.cmake)
            # No GPU or model needed: the hosted cpu job runs it.
            set_tests_properties(server_cli_model_names PROPERTIES LABELS cpu)
            list(APPEND _luce_cpu_test_targets luce_server)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(luce_server PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
            if(LUCE_ENABLE_MIXED_CUDA_HIP)
                target_compile_definitions(luce_server PRIVATE
                    LUCE_BACKEND_MIXED=1)
            endif()
        else()
            target_compile_definitions(luce_server PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
            if(LUCE_ENABLE_MIXED_CUDA_HIP)
                target_compile_definitions(luce_server PRIVATE
                    LUCE_BACKEND_MIXED=1)
            endif()
        endif()
        if(NOT WIN32)
            target_link_libraries(luce_server PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} pthread)
        else()
            target_link_libraries(luce_server PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} ws2_32)
        endif()
        if(CURL_FOUND)
            target_compile_definitions(luce_server PRIVATE LUCE_HAS_CURL=1)
            target_link_libraries(luce_server PRIVATE CURL::libcurl)
        endif()
        if(TARGET luce_moss_image)
            target_compile_definitions(luce_server PRIVATE LUCE_MOSS_IMAGE=1)
            target_link_libraries(luce_server PRIVATE luce_moss_image)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(luce_server PRIVATE CUDA::cudart)
        else()
            target_link_libraries(luce_server PRIVATE hip::host)
        endif()

        # Copy share/status.html next to the binary so it can be found at runtime.
        if(TARGET luce_server)
            add_custom_command(TARGET luce_server POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory
                    "$<TARGET_FILE_DIR:luce_server>/share"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${CMAKE_CURRENT_SOURCE_DIR}/share/status.html"
                    "$<TARGET_FILE_DIR:luce_server>/share/status.html"
                COMMENT "Copying status.html to build/share/"
            )
            install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/share/status.html"
                    DESTINATION share)
            # The ds41-halo profile's data files, found next to the binary
            # (build/share, <prefix>/share) like status.html.
            add_custom_command(TARGET luce_server POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_CURRENT_SOURCE_DIR}/share/deepseek41"
                    "$<TARGET_FILE_DIR:luce_server>/share/deepseek41"
                COMMENT "Copying share/deepseek41 to build/share/")
            install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/share/deepseek41"
                    DESTINATION share)
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/backend_ipc_main.cpp")
        add_executable(backend_ipc_daemon
            src/ipc/backend_ipc_main.cpp
            src/common/pflash_drafter_ipc_daemon.cpp
        )
        target_include_directories(backend_ipc_daemon PRIVATE ${LUCE_SRC_INCLUDE_DIRS})
        if(LUCE_GPU_BACKEND STREQUAL "hip")
            target_compile_definitions(backend_ipc_daemon PRIVATE LUCE_BACKEND_HIP=1 GGML_USE_HIP)
            if(LUCE_ENABLE_MIXED_CUDA_HIP)
                target_compile_definitions(backend_ipc_daemon PRIVATE
                    LUCE_BACKEND_MIXED=1)
            endif()
        else()
            target_compile_definitions(backend_ipc_daemon PRIVATE
                LUCE_BACKEND_CUDA=1
                LUCE_CUDA_MIN_SM=${_luce_cuda_min_sm})
            if(LUCE_ENABLE_MIXED_CUDA_HIP)
                target_compile_definitions(backend_ipc_daemon PRIVATE
                    LUCE_BACKEND_MIXED=1)
            endif()
        endif()
        if(NOT WIN32)
            target_link_libraries(backend_ipc_daemon PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} pthread)
        else()
            target_link_libraries(backend_ipc_daemon PRIVATE luce_common ggml ${LUCE_GGML_BACKEND_TARGET} ws2_32)
        endif()
        if(LUCE_GPU_BACKEND STREQUAL "cuda")
            find_package(CUDAToolkit REQUIRED)
            target_link_libraries(backend_ipc_daemon PRIVATE CUDA::cudart)
        else()
            target_link_libraries(backend_ipc_daemon PRIVATE hip::host)
        endif()
    endif()
endif()

if(LUCE_TESTS)
    # `make check-cpu` — build only the CPU-safe test binaries, then run
    # `ctest -L cpu` across available cores. The hosted CI job runs this target.
    if(_luce_cpu_test_targets)
        include(ProcessorCount)
        ProcessorCount(_luce_cpu_test_jobs)
        if(NOT _luce_cpu_test_jobs OR _luce_cpu_test_jobs LESS 1)
            set(_luce_cpu_test_jobs 4)
        endif()
        set(_luce_check_cpu_script "${CMAKE_CURRENT_BINARY_DIR}/run_check_cpu.cmake")
        file(WRITE "${_luce_check_cpu_script}"
            "if(DEFINED ENV{CTEST_PARALLEL_LEVEL} AND NOT \"\$ENV{CTEST_PARALLEL_LEVEL}\" STREQUAL \"\")\n"
            "    set(_parallel_args \"\")\n"
            "else()\n"
            "    set(_parallel_args --parallel \"${_luce_cpu_test_jobs}\")\n"
            "endif()\n"
            "execute_process(\n"
            "    COMMAND \"${CMAKE_CTEST_COMMAND}\" --output-on-failure \${_parallel_args} -L cpu --no-tests=error\n"
            "    WORKING_DIRECTORY \"${CMAKE_CURRENT_BINARY_DIR}\"\n"
            "    RESULT_VARIABLE _rc\n"
            ")\n"
            "if(NOT _rc EQUAL 0)\n"
            "    message(FATAL_ERROR \"ctest failed with exit code \${_rc}\")\n"
            "endif()\n"
        )
        add_custom_target(check-cpu
            COMMAND ${CMAKE_COMMAND} -P "${_luce_check_cpu_script}"
            COMMENT "Building and running the CPU-only unit subset"
            USES_TERMINAL)
        add_dependencies(check-cpu ${_luce_cpu_test_targets})
        unset(_luce_check_cpu_script)
        unset(_luce_cpu_test_jobs)
    endif()
    unset(_luce_cpu_test_targets)
    unset(_luce_cpu_ctest_names)
    unset(_luce_cpu_cppunit_targets)
endif()
