#pragma once
// Force-included only for this target's pflash_window.cpp. Never define the
// real CUDA/HIP symbol: even accidental mixed linkage must not mask its trim.
#if !defined(LUCE_VULKAN_ISOLATED) || defined(GGML_USE_CUDA) || defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(__HIPCC__)
#error "Vulkan PFlash shim requires an isolated non-CUDA/HIP target"
#endif
#include "ggml-backend.h"
#include <cstddef>
extern "C" size_t luce_vulkan_unavailable_drafter_trim_pool(ggml_backend_t backend);
#define ggml_backend_cuda_trim_pool luce_vulkan_unavailable_drafter_trim_pool
