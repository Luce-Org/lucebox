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

#include <cmath>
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
}

TEST_CASE(CudaPoolShutdownFixture, backend_release_device_and_recompute) {
    const luce_test::ScopedEnvVar q8_memo("LUCE_Q8_MEMO", "1");

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "skip: no CUDA/HIP backend available\n");
        return;
    }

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

    std::vector<float> weights_f32((size_t) (k * n));
    for (size_t i = 0; i < weights_f32.size(); ++i) {
        weights_f32[i] = (float) ((int) (i % 17) - 8) / 8.0f;
    }
    std::vector<uint8_t> weights_data(ggml_nbytes(weights));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, weights_f32.data(), weights_data.data(), 0, n, k, nullptr);
    std::vector<float> base_input((size_t) k);
    for (int64_t i = 0; i < k; ++i) base_input[(size_t) i] = (float) (i % 7) / 7.0f - 0.5f;
    ggml_backend_tensor_set(weights, weights_data.data(), 0, weights_data.size());

    const std::vector<float> poison((size_t) n, -999.0f);
    auto run_scaled = [&](float scale) {
        std::vector<float> scaled_in((size_t) k);
        for (size_t i = 0; i < (size_t) k; ++i) scaled_in[i] = base_input[i] * scale;
        ggml_backend_tensor_set(input, scaled_in.data(), 0, scaled_in.size() * sizeof(float));
        // Poison output before every submission so stale device memory cannot pass.
        ggml_backend_tensor_set(output, poison.data(), 0, poison.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<float> values((size_t) n);
        ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
        return values;
    };

    auto check_scaled = [&](const std::vector<float> & got, const std::vector<float> & ref, float scale) {
        REQUIRE(got.size() == ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
            const float want = ref[i] * scale;
            REQUIRE(std::fabs(got[i] - want) <= 1e-3f * (1.0f + std::fabs(want)));
        }
    };

    // Three submissions: eager warmup (no launch), capture, and graph replay.
    // Exact power-of-two scales shift only IEEE-754 exponents, avoiding Q8_1
    // FP16 scale rounding drift while proving fresh computation on every submit.
    const size_t launches_0 = ggml_backend_cuda_get_graph_launch_count();
    const std::vector<float> base_out = run_scaled(1.0f);
    bool nonzero = false;
    for (float v : base_out) nonzero = nonzero || v != 0.0f;
    REQUIRE(nonzero);
    REQUIRE(ggml_backend_cuda_get_graph_launch_count() == launches_0);
    check_scaled(run_scaled(2.0f), base_out, 2.0f);
    check_scaled(run_scaled(-0.5f), base_out, -0.5f);
    const size_t launches_pre = ggml_backend_cuda_get_graph_launch_count();
    const bool graphs_active = launches_pre > launches_0;

    // Two consecutive release_device -> recompute cycles must actually tear
    // down runtime resources and then cleanly recreate + recapture them.
    const float cycle_scales[2][3] = {
        { 4.0f, -2.0f, 0.5f },
        { -4.0f, 2.0f, -0.5f },
    };
    for (int cycle = 0; cycle < 2; ++cycle) {
        const size_t freed = ggml_backend_cuda_release_device(backend);
        REQUIRE(freed > 0);
        // Second idempotent release on an already-released backend returns 0.
        REQUIRE(ggml_backend_cuda_release_device(backend) == 0);

        const size_t l0 = ggml_backend_cuda_get_graph_launch_count();
        // First submission after release must run eagerly (proving graphs were retired).
        check_scaled(run_scaled(cycle_scales[cycle][0]), base_out, cycle_scales[cycle][0]);
        REQUIRE(ggml_backend_cuda_get_graph_launch_count() == l0);
        // Next two submissions re-capture and replay the graph cleanly.
        check_scaled(run_scaled(cycle_scales[cycle][1]), base_out, cycle_scales[cycle][1]);
        check_scaled(run_scaled(cycle_scales[cycle][2]), base_out, cycle_scales[cycle][2]);
        const size_t l1 = ggml_backend_cuda_get_graph_launch_count();
        if (graphs_active) {
            REQUIRE(l1 - l0 == launches_pre - launches_0);
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST_CASE(CudaPoolShutdownFixture, release_device_preserves_sibling_context_on_same_gpu) {
    ggml_backend_t backend_a = ggml_backend_cuda_init(0);
    if (!backend_a) {
        std::fprintf(stderr, "skip: no CUDA/HIP backend available\n");
        return;
    }
    ggml_backend_t backend_b = ggml_backend_cuda_init(0);
    REQUIRE(backend_b != nullptr);

    constexpr int64_t k = 256;
    constexpr int64_t n = 256;
    std::vector<float> weights_f32((size_t) (k * n));
    for (size_t i = 0; i < weights_f32.size(); ++i) {
        weights_f32[i] = (float) ((int) (i % 13) - 6) / 6.0f;
    }
    std::vector<float> base_input((size_t) k);
    for (int64_t i = 0; i < k; ++i) base_input[(size_t) i] = (float) (i % 5) / 5.0f - 0.4f;
    const std::vector<float> poison((size_t) n, -777.0f);

    struct GraphHolder {
        ggml_context * ctx = nullptr;
        ggml_tensor * weights = nullptr;
        ggml_tensor * input = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
    };
    auto build = [&](ggml_backend_t b) {
        GraphHolder h;
        ggml_init_params p{};
        p.mem_size = 1024 * 1024;
        p.no_alloc = true;
        h.ctx = ggml_init(p);
        REQUIRE(h.ctx != nullptr);
        h.weights = ggml_new_tensor_2d(h.ctx, GGML_TYPE_Q4_0, k, n);
        h.input   = ggml_new_tensor_2d(h.ctx, GGML_TYPE_F32, k, 1);
        h.output  = ggml_mul_mat(h.ctx, h.weights, h.input);
        ggml_set_input(h.input);
        ggml_set_output(h.output);
        h.graph = ggml_new_graph(h.ctx);
        ggml_build_forward_expand(h.graph, h.output);
        h.buffer = ggml_backend_alloc_ctx_tensors(h.ctx, b);
        REQUIRE(h.buffer != nullptr);
        std::vector<uint8_t> q(ggml_nbytes(h.weights));
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights_f32.data(), q.data(), 0, n, k, nullptr);
        ggml_backend_tensor_set(h.weights, q.data(), 0, q.size());
        return h;
    };
    auto run = [&](ggml_backend_t b, GraphHolder & h, float scale) {
        std::vector<float> in((size_t) k);
        for (size_t i = 0; i < (size_t) k; ++i) in[i] = base_input[i] * scale;
        ggml_backend_tensor_set(h.input, in.data(), 0, in.size() * sizeof(float));
        ggml_backend_tensor_set(h.output, poison.data(), 0, poison.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(b, h.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(b);
        std::vector<float> out((size_t) n);
        ggml_backend_tensor_get(h.output, out.data(), 0, out.size() * sizeof(float));
        return out;
    };

    GraphHolder ha = build(backend_a);
    GraphHolder hb = build(backend_b);
    const std::vector<float> ref_a = run(backend_a, ha, 1.0f);
    (void) run(backend_a, ha, 1.0f);
    (void) run(backend_a, ha, 1.0f);
    const size_t b_warm_0 = ggml_backend_cuda_get_graph_launch_count();
    const std::vector<float> ref_b = run(backend_b, hb, 1.0f);
    (void) run(backend_b, hb, 1.0f);
    (void) run(backend_b, hb, 1.0f);
    const bool graphs_active_b = ggml_backend_cuda_get_graph_launch_count() > b_warm_0;

    // Releasing backend_a while backend_b stays active must leave backend_b's
    // captured graphs and streams working cleanly (immediate replay on next run).
    ggml_backend_cuda_release_device(backend_a);
    const size_t b_l0 = ggml_backend_cuda_get_graph_launch_count();
    const std::vector<float> got_b = run(backend_b, hb, 2.0f);
    if (graphs_active_b) {
        REQUIRE(ggml_backend_cuda_get_graph_launch_count() > b_l0);
    }
    for (size_t i = 0; i < ref_b.size(); ++i) {
        const float want = ref_b[i] * 2.0f;
        REQUIRE(std::fabs(got_b[i] - want) <= 1e-3f * (1.0f + std::fabs(want)));
    }

    // Releasing backend_b afterward completes full device release, and both
    // backends recompute cleanly afterward.
    ggml_backend_cuda_release_device(backend_b);
    const std::vector<float> got_a = run(backend_a, ha, -2.0f);
    for (size_t i = 0; i < ref_a.size(); ++i) {
        const float want = ref_a[i] * -2.0f;
        REQUIRE(std::fabs(got_a[i] - want) <= 1e-3f * (1.0f + std::fabs(want)));
    }
    const std::vector<float> got_b2 = run(backend_b, hb, -0.5f);
    for (size_t i = 0; i < ref_b.size(); ++i) {
        const float want = ref_b[i] * -0.5f;
        REQUIRE(std::fabs(got_b2[i] - want) <= 1e-3f * (1.0f + std::fabs(want)));
    }

    ggml_backend_buffer_free(hb.buffer);
    ggml_free(hb.ctx);
    ggml_backend_buffer_free(ha.buffer);
    ggml_free(ha.ctx);
    ggml_backend_free(backend_b);
    ggml_backend_free(backend_a);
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
}

#if defined(__HIPCC__)
// Regression (Feedback #16): trimming or overflowing the legacy pool while
// asynchronous kernels on the device's stream are still reading recently
// returned pool buffers must drain active device streams before calling
// cudaFree/hipFree, avoiding GPU read page faults and corrupt outputs.
TEST_CASE(CudaPoolShutdownFixture, legacy_pool_trim_drains_in_flight_compute) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "skip: no CUDA/HIP backend available\n");
        return;
    }
    if (!ggml_backend_cuda_has_legacy_pool(backend)) {
        std::fprintf(stderr, "skip: the device uses the VMM pool\n");
        ggml_backend_free(backend);
        return;
    }

    ggml_init_params params{};
    params.mem_size = 2 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    constexpr int64_t k = 512, n = 512, b = 16;
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n);
    ggml_tensor * input   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, b);
    ggml_tensor * output  = ggml_mul_mat(ctx, weights, input);
    ggml_set_input(input);
    ggml_set_output(output);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    std::vector<float> weights_f32((size_t) (k * n));
    for (size_t i = 0; i < weights_f32.size(); ++i) {
        weights_f32[i] = (float) ((int) (i % 13) - 6) / 8.0f;
    }
    std::vector<uint8_t> weights_data(ggml_nbytes(weights));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, weights_f32.data(), weights_data.data(), 0, n, k, nullptr);
    std::vector<float> host_in((size_t) (k * b));
    for (size_t i = 0; i < host_in.size(); ++i) {
        host_in[i] = (float) ((int) (i % 11) - 5) / 10.0f;
    }
    ggml_backend_tensor_set(weights, weights_data.data(), 0, weights_data.size());
    ggml_backend_tensor_set(input, host_in.data(), 0, host_in.size() * sizeof(float));

    // Capture golden output.
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> golden((size_t) (n * b));
    ggml_backend_tensor_get(output, golden.data(), 0, golden.size() * sizeof(float));

    // Queue asynchronous compute (which allocates and returns temporary pool
    // blocks before the kernel finishes) and immediately invoke pool.trim()
    // without an intervening ggml_backend_synchronize().
    ggml_cuda_pool & pool = static_cast<ggml_backend_cuda_context *>(backend->context)->pool();
    for (int iter = 0; iter < 8; ++iter) {
        REQUIRE(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        (void) pool.trim();
        std::vector<float> got((size_t) (n * b));
        ggml_backend_tensor_get(output, got.data(), 0, got.size() * sizeof(float));
        for (size_t i = 0; i < golden.size(); ++i) {
            REQUIRE(std::fabs(got[i] - golden[i]) <= 1e-4f * (1.0f + std::fabs(golden[i])));
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
#endif
