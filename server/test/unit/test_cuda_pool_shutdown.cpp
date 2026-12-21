#include "CppUnitTestFramework.hpp"
#include "scoped_env.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml.h"
#if defined(__HIPCC__)
// Compiled as HIP here; the CUDA build compiles this file as plain C++.
#include "ggml-cuda/common.cuh"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
struct CudaPoolShutdownFixture : CppUnitTestFramework::CommonFixture {
    using CppUnitTestFramework::CommonFixture::CommonFixture;

    void exercise_pool_trim(
        ggml_backend_t backend,
        ggml_backend_t expected_pool_backend = nullptr);
};

ggml_backend_meta_split_state mirrored_split_state(
        const ggml_tensor *, void *) {
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, 1, {1}};
}

void CudaPoolShutdownFixture::exercise_pool_trim(
        ggml_backend_t backend,
        ggml_backend_t expected_pool_backend) {
    REQUIRE(backend != nullptr);

    ggml_init_params params{};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    constexpr int64_t k = 256;
    constexpr int64_t n = 256;
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n);
    ggml_tensor * input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * output  = ggml_mul_mat(ctx, weights, input);
    ggml_set_input(input);
    ggml_set_output(output);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    // Distinct values, so an evaluation that reads a stale temporary shows
    // in the output.
    std::vector<float> weights_f32((size_t) (k * n));
    for (size_t i = 0; i < weights_f32.size(); ++i) {
        weights_f32[i] = (float) ((int) (i % 17) - 8) / 8.0f;
    }
    std::vector<uint8_t> weights_data(ggml_nbytes(weights));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, weights_f32.data(), weights_data.data(), 0, n, k, nullptr);
    std::vector<float> input_data((size_t) k);
    for (int64_t i = 0; i < k; ++i) input_data[(size_t) i] = (float) (i % 7) / 7.0f - 0.5f;
    ggml_backend_tensor_set(weights, weights_data.data(), 0, weights_data.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));

    auto compute = [&]() {
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        ggml_backend_synchronize(backend);
        return status;
    };
    auto read_output = [&]() {
        std::vector<float> values((size_t) n);
        ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
        return values;
    };

    // Two stable evaluations warm and capture graph replay when enabled.
    REQUIRE(compute() == GGML_STATUS_SUCCESS);
    REQUIRE(compute() == GGML_STATUS_SUCCESS);
    const std::vector<float> before = read_output();
    bool nonzero = false;
    for (float v : before) nonzero = nonzero || v != 0.0f;
    REQUIRE(nonzero);

    // LUCE_Q8_MEMO intentionally retains a pool allocation after compute.
    // Trimming must first release that memo, then return its cached block to
    // the driver rather than retaining VRAM indefinitely.
    const bool expected_has_legacy_pool = ggml_backend_cuda_has_legacy_pool(
        expected_pool_backend ? expected_pool_backend : backend);
    const bool has_legacy_pool = ggml_backend_cuda_has_legacy_pool(backend);
    REQUIRE(has_legacy_pool == expected_has_legacy_pool);
    const size_t trimmed = ggml_backend_cuda_trim_pool(backend);
    if (expected_has_legacy_pool) {
        REQUIRE(trimmed > 0);
    } else {
        REQUIRE(trimmed == 0);
    }

    // A legacy trim must retire graph executables that captured the released
    // memo address. Recomputing the same graph must recapture rather than
    // replaying a stale pointer, and give the same result. VMM pools safely
    // keep the existing replay.
    REQUIRE(compute() == GGML_STATUS_SUCCESS);
    REQUIRE(read_output() == before);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
}

TEST_CASE(CudaPoolShutdownFixture, backend_pool_shutdown) {
    const luce_test::ScopedEnvVar q8_memo("LUCE_Q8_MEMO", "1");

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "skip: no CUDA/HIP backend available\n");
        return;
    }

    exercise_pool_trim(backend);
    ggml_backend_free(backend);
    REQUIRE_TRUE(true);
}

TEST_CASE(CudaPoolShutdownFixture, meta_backend_pool_shutdown) {
    const luce_test::ScopedEnvVar q8_memo("LUCE_Q8_MEMO", "1");

    ggml_backend_reg_t cuda_reg = ggml_backend_cuda_reg();
    if (!cuda_reg || ggml_backend_reg_dev_count(cuda_reg) == 0) {
        std::fprintf(stderr, "skip: no CUDA/HIP device available\n");
        return;
    }

    ggml_backend_dev_t device = ggml_backend_reg_dev_get(cuda_reg, 0);
    ggml_backend_dev_t meta_device = ggml_backend_meta_device(
        &device, 1, mirrored_split_state, nullptr);
    ggml_backend_t backend = meta_device
        ? ggml_backend_dev_init(meta_device, nullptr)
        : nullptr;
    if (!backend) {
        std::fprintf(stderr, "skip: no CUDA/HIP meta backend available\n");
        return;
    }

    ggml_backend_t rank_backend = ggml_backend_meta_simple_backend(backend, 0);
    REQUIRE(rank_backend != nullptr);
    exercise_pool_trim(backend, rank_backend);
    ggml_backend_free(backend);
    REQUIRE_TRUE(true);
}

#if defined(__HIPCC__)
// The legacy pool (non-VMM devices, the HIP builds) reuses a cached buffer only
// when it is at most twice the request plus 1 MiB: a small request that stays
// allocated must not hold a large buffer.
TEST_CASE(CudaPoolShutdownFixture, legacy_pool_reuses_only_near_sizes) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "skip: no CUDA/HIP backend available\n");
        return;
    }
    ggml_cuda_pool & pool = static_cast<ggml_backend_cuda_context *>(backend->context)->pool();
    if (!pool.is_legacy()) {
        std::fprintf(stderr, "skip: the device uses the VMM pool\n");
        ggml_backend_free(backend);
        return;
    }
    constexpr size_t MiB = 1024 * 1024;
    size_t big_size = 0;
    void * big = pool.alloc(64 * MiB, &big_size);
    REQUIRE(big != nullptr);
    pool.free(big, big_size);
    size_t small_size = 0;
    void * small = pool.alloc(8 * MiB, &small_size);
    CHECK(small != big);   // far smaller: a buffer of its own
    pool.free(small, small_size);
    const size_t near_request = (big_size - MiB + 1) / 2;   // the smallest request the big buffer serves
    size_t near_size = 0;
    void * near = pool.alloc(near_request, &near_size);
    CHECK(near == big && near_size == big_size);
    pool.free(near, near_size);
    ggml_backend_cuda_trim_pool(backend);
    ggml_backend_free(backend);
}
#endif

// Regression: destroying a backend whose legacy pool has >= MAX_BUFFERS (8192)
// cached blocks while retaining LUCE_Q8_MEMO allocations triggers pool::free()
// -> ggml_cuda_capture_quiesce_enter(). Memo release must run outside
// ggml_cuda_lock so teardown completes without self-deadlocking.
TEST_CASE(CudaPoolShutdownFixture, saturated_legacy_pool_shutdown_with_q8_memo) {
    const luce_test::ScopedEnvVar q8_memo("LUCE_Q8_MEMO", "1");

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "skip: no CUDA/HIP backend available\n");
        return;
    }

    // Populate a retained LUCE_Q8_MEMO allocation (and lazily instantiate the pool).
    ggml_init_params params{};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    constexpr int64_t k = 256, n = 256;
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n);
    ggml_tensor * input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * output  = ggml_mul_mat(ctx, weights, input);
    ggml_set_input(input);
    ggml_set_output(output);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    std::vector<uint8_t> zeros_w(ggml_nbytes(weights), 0);
    std::vector<float> zeros_x((size_t) k, 0.0f);
    ggml_backend_tensor_set(weights, zeros_w.data(), 0, zeros_w.size());
    ggml_backend_tensor_set(input, zeros_x.data(), 0, zeros_x.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    if (!ggml_backend_cuda_has_legacy_pool(backend)) {
        std::fprintf(stderr, "skip: the device uses the VMM pool\n");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return;
    }

    // Saturate the exact legacy pool owning the retained Q8 memo entry to
    // MAX_BUFFERS (8192) inside the backend library (avoiding struct-layout
    // divergence across GGML_HIP_GRAPHS / GGML_HIP_DS4V_VISION).
    REQUIRE(ggml_backend_cuda_saturate_legacy_pool_for_test(backend));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    REQUIRE_TRUE(true);
}
