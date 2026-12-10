#include "pflash_pool_shim.h"
// The Vulkan launcher never loads a PFlash drafter, and Vulkan has no CUDA-style
// operator pool to trim, so there is never anything to release.
extern "C" size_t luce_vulkan_unavailable_drafter_trim_pool(ggml_backend_t) { return 0; }
