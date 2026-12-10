#pragma once
// Force-included into src/pflash/pflash_window.cpp only (see CMakeLists.txt).
// That file trims the drafter's CUDA/HIP memory pool through
// ggml_backend_cuda_trim_pool(), which exists only in the vendored CUDA/HIP
// ggml tree. The pinned upstream ggml used by this Vulkan build does not
// declare it.
#include "ggml-backend.h"
#include <cstddef>
extern "C" size_t ggml_backend_cuda_trim_pool(ggml_backend_t backend);
