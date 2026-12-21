// GPU unit & numerical parity test for GGML_TYPE_LUCE_LUTVQ (108):
//   - Exercises ALL 9 LUT-VQ modes (lvq_10..lvq_40) inside a single mixed-mode MoE tensor
//   - Proves separate unfused MUL_MAT_ID vs fused Gate+Up+SwiGLU_DS4 dispatch via launch counters
//   - Tests decode (T=1), verify (T=5), and prefill (T=24) with masked (-1) slots
//   - Tests real DeepSeek-V4.1-Flash shapes: gate/up [5120 -> 2304] and 6-slot down [2304 -> 5120]
//   - Verifies stream-sync-free dequantize_lutvq_to_fp16_cuda against host reference
//   - Verifies clean unregister + re-register lifecycle with updated weights
//   - Verifies failure injection (bad device, undersized LUT, bad signs, bad flags, mismatched GLU signs)

#include "ds4_test_gpu_runtime.h"
#include "CppUnitTestFramework.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-luce-lutvq.h"
#include "ds4-env.cuh"
#include "lutvq.cuh"
using CppUnitTestFramework::CommonFixture;

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <random>
#include <thread>
#include <vector>

static bool gpu_tests_required_by_env() {
    const char * ci = std::getenv("CI");
    const char * req = std::getenv("LUCE_REQUIRE_GPU_TESTS");
    return (ci && *ci && std::strcmp(ci, "0") != 0) ||
           (req && *req && std::strcmp(req, "0") != 0);
}

static cudaError_t lutvq_event_query(cudaEvent_t ev) {
#if defined(GGML_USE_HIP)
    return hipEventQuery(ev);
#else
    return cudaEventQuery(ev);
#endif
}

// Ensures background test threads are always stopped & joined even if a REQUIRE throws.
struct ScopedThreadJoiner {
    std::atomic<bool> * stop_flag = nullptr;
    std::thread * thr = nullptr;
    ~ScopedThreadJoiner() {
        if (stop_flag) stop_flag->store(true, std::memory_order_relaxed);
        if (thr && thr->joinable()) thr->join();
    }
};

static bool device_expects_lutvq_wmma(int dev) {
#if defined(GGML_USE_HIP)
    const char * env = std::getenv("LUCE_LUTVQ_WMMA_PREFILL");
    if (env && std::strcmp(env, "0") == 0) {
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        return false;
    }
    const char * arch = prop.gcnArchName;
    if (!arch) return false;
    return std::strncmp(arch, "gfx11", 5) == 0 || std::strncmp(arch, "gfx12", 5) == 0;
#else
    (void) dev;
    return false;
#endif
}

static bool test_expects_gpu_graphs(int dev = 0) {
#ifdef GGML_TEST_GRAPHS_ENABLED
    const char * dis = std::getenv("GGML_CUDA_DISABLE_GRAPHS");
    if (dis != nullptr) return false;
    const char * cursor = std::getenv("GGML_CUDA_DISABLE_GRAPHS_DEVICES");
    uint64_t disabled_mask = 0;
    while (cursor && *cursor) {
        char * end = nullptr;
        const long id = std::strtol(cursor, &end, 10);
        if (end == cursor) {
            ++cursor;
            continue;
        }
        if (id >= 0 && id < 64) {
            disabled_mask |= uint64_t{1} << id;
        }
        cursor = end;
    }
    if (dev >= 0 && dev < 64 && (disabled_mask & (uint64_t{1} << dev)) != 0) {
        return false;
    }
#if !defined(GGML_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    if (prop.major * 100 + prop.minor * 10 < 800) return false;
#endif
    return true;
#else
    (void) dev;
    return false;
#endif
}

static void pack_symbols(const std::vector<uint8_t> & u, int b_step, std::vector<uint8_t> & dst) {
    if (b_step == 8) {
        dst.insert(dst.end(), u.begin(), u.end());
        return;
    }
    const size_t n_grp = u.size() / 8;
    const uint64_t mask = (1ull << b_step) - 1ull;
    for (size_t g = 0; g < n_grp; ++g) {
        uint64_t word = 0;
        for (int k = 0; k < 8; ++k) {
            word |= ((uint64_t) u[g * 8 + k] & mask) << (k * b_step);
        }
        for (int j = 0; j < b_step; ++j) {
            dst.push_back((uint8_t) ((word >> (8 * j)) & 0xFFu));
        }
    }
}

struct SyntheticLutVqTensor {
    int n_experts = 9;
    int out = 64;
    int in = 512;  // 2 supergroups
    std::vector<uint16_t> scales_f16;
    std::vector<uint8_t> codes_slab;
    std::vector<luce_lutvq_expert_desc> descs;
    std::vector<int8_t> lut_d8, lut_d4, lut_d2;
    int8_t signs[256];

    void build(uint32_t seed, int mode_shift, uint32_t signs_seed = 2026) {
        std::mt19937 rng(seed);
        const int n_sg = in / 256;
        std::mt19937 srng(signs_seed);
        for (int i = 0; i < 256; ++i) signs[i] = (srng() & 1u) ? 1 : -1;

        lut_d8.resize((size_t) n_sg * 1024u * 8u);
        lut_d4.resize((size_t) n_sg * 1024u * 4u);
        lut_d2.resize((size_t) n_sg * 1024u * 2u);
        for (auto & v : lut_d8) v = (int8_t) ((int) (rng() % 255) - 127);
        for (auto & v : lut_d4) v = (int8_t) ((int) (rng() % 255) - 127);
        for (auto & v : lut_d2) v = (int8_t) ((int) (rng() % 255) - 127);

        scales_f16.resize((size_t) n_experts * (size_t) out * (size_t) n_sg);
        descs.resize((size_t) n_experts);
        codes_slab.clear();

        std::uniform_real_distribution<float> sdist(0.002f, 0.012f);
        for (int e = 0; e < n_experts; ++e) {
            const uint8_t mode = (uint8_t) ((e + mode_shift) % LUCE_LUTVQ_NUM_MODES);
            const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(mode);
            const uint32_t u_mask = (1u << sp.b_step) - 1u;

            const size_t c_off = codes_slab.size();
            for (int r = 0; r < out; ++r) {
                for (int sg = 0; sg < n_sg; ++sg) {
                    scales_f16[((size_t) e * (size_t) out + (size_t) r) * (size_t) n_sg + (size_t) sg] =
                        luce::lutvq::f32_to_fp16_bits(sdist(rng) * 256.0f);
                    for (int half = 0; half < 2; ++half) {
                        std::vector<uint8_t> u((size_t) sp.sl_per_chunk);
                        for (auto & sym : u) sym = (uint8_t) (rng() & u_mask);
                        pack_symbols(u, (int) sp.b_step, codes_slab);
                    }
                }
            }
            const size_t c_len = codes_slab.size() - c_off;
            while ((codes_slab.size() & 255u) != 0) codes_slab.push_back(0);

            luce_lutvq_expert_desc d{};
            d.codes_offset  = c_off;
            d.scales_offset = (uint64_t) e * (uint64_t) out * (uint64_t) n_sg * 2u;
            d.codes_bytes   = (uint32_t) c_len;
            d.scales_bytes  = (uint32_t) (out * n_sg * 2);
            d.lut_id        = sp.d_idx;
            d.rotation_id   = 0;
            d.mode          = mode;
            d.flags         = LUCE_LUTVQ_FLAGS_V1;
            descs[(size_t) e] = d;
        }
    }

    bool register_on(int device, ggml_tensor * t) const {
        return ggml_cuda_lutvq_register_host(
                device, t->data, t->nb[2], n_experts, out, in,
                codes_slab.data(), codes_slab.size(), descs.data(),
                lut_d8.data(), lut_d8.size(),
                lut_d4.data(), lut_d4.size(),
                lut_d2.data(), lut_d2.size(),
                signs, sizeof(signs));
    }

    float eval_row_ref(int eid, int row, const int8_t * x_q8, const float * ax_s) const {
        const auto & d = descs[(size_t) eid];
        const auto sp = luce_lutvq_get_mode_spec(d.mode);
        const int n_sg = in / 256;
        const size_t row_code_bytes = (size_t) n_sg * (size_t) sp.code_bytes_per_sg;
        const int8_t * lut = (sp.D == 8) ? lut_d8.data() : (sp.D == 4 ? lut_d4.data() : lut_d2.data());
        return luce::lutvq::matvec_row_tw8_host(
                codes_slab.data() + d.codes_offset + (size_t) row * row_code_bytes,
                scales_f16.data() + ((size_t) eid * (size_t) out + (size_t) row) * (size_t) n_sg,
                lut, d.mode, in, x_q8, ax_s);
    }
};

static float swiglu_ds4_ref(float g, float u, float lim) {
    g = std::min(g, lim);
    u = std::max(std::min(u, lim), -lim);
    const float silu = g / (1.0f + std::exp(-g));
    return silu * u;
}

struct LuceLutVqGpuFixture : CommonFixture {
    using CommonFixture::CommonFixture;

    ggml_backend_t acquire_gpu_backend_or_skip(int dev = 0) {
        ggml_backend_t backend = ggml_backend_cuda_init(dev);
        if (!backend) {
            if (gpu_tests_required_by_env()) {
                REQUIRE(backend != nullptr);
            }
            std::fprintf(stderr, "SKIP: no CUDA/HIP device %d available\n", dev);
        }
        return backend;
    }
};

TEST_CASE(LuceLutVqGpuFixture, all_9_modes_unfused_and_fused_glu_with_counters) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    SyntheticLutVqTensor w_up, w_gate;
    w_up.build(101, 0);
    w_gate.build(202, 3);  // deliberately different mode per expert vs w_up!

    const int E = w_up.n_experts;
    const int out = w_up.out;
    const int in = w_up.in;
    const int n_sg = in / 256;

    ggml_init_params gp{ /*mem_size=*/ 16 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_tensor_set(t_up,   w_up.scales_f16.data(),   0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_gate, w_gate.scales_f16.data(), 0, ggml_nbytes(t_gate));

    int dev = -1;
    REQUIRE(ggml_backend_cuda_buffer_inspect(wbuf, &dev, nullptr));
    REQUIRE(dev == 0);
    REQUIRE(w_up.register_on(dev, t_up));
    REQUIRE(w_gate.register_on(dev, t_gate));

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);

    for (int n_tokens : {1, 5, 24}) {
        const int k_used = 4;
        std::vector<float> h_x((size_t) n_tokens * (size_t) in);
        for (auto & v : h_x) v = xdist(rng);

        std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < k_used; ++s) {
                h_ids[(size_t) t * (size_t) k_used + (size_t) s] =
                    (t == n_tokens - 1 && s == k_used - 1) ? -1 : ((t * k_used + s) % E);
            }
        }

        // 1a. Unfused MUL_MAT_ID graph (must take lutvq_mul_mat_id, NOT fused GLU)
        std::vector<float> gpu_up((size_t) out * (size_t) k_used * (size_t) n_tokens);
        {
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
            ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
            ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, up_o);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            ggml_backend_tensor_set(x_t,   h_x.data(),   0, ggml_nbytes(x_t));
            ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

            const size_t mmid_before = ggml_backend_cuda_get_lutvq_mmid_launch_count();
            const size_t glu_before  = ggml_backend_cuda_get_lutvq_glu_launch_count();
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            REQUIRE(ggml_backend_cuda_get_lutvq_mmid_launch_count() == mmid_before + 1);
            REQUIRE(ggml_backend_cuda_get_lutvq_glu_launch_count()  == glu_before);

            ggml_backend_tensor_get(up_o, gpu_up.data(), 0, ggml_nbytes(up_o));
            ggml_backend_buffer_free(cbuf);
            ggml_free(gctx);
        }

        // 1b. Fused-only Gate + Up + SwiGLU_DS4 graph (expand ONLY glu_o so ggml fuses!)
        std::vector<float> gpu_glu((size_t) out * (size_t) k_used * (size_t) n_tokens);
        {
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
            ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
            ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
            ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
            ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, glu_o);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            ggml_backend_tensor_set(x_t,   h_x.data(),   0, ggml_nbytes(x_t));
            ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

            const size_t mmid_before = ggml_backend_cuda_get_lutvq_mmid_launch_count();
            const size_t glu_before  = ggml_backend_cuda_get_lutvq_glu_launch_count();
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            REQUIRE(ggml_backend_cuda_get_lutvq_glu_launch_count()  == glu_before + 1);
            REQUIRE(ggml_backend_cuda_get_lutvq_mmid_launch_count() == mmid_before);

            ggml_backend_tensor_get(glu_o, gpu_glu.data(), 0, ggml_nbytes(glu_o));
            ggml_backend_buffer_free(cbuf);
            ggml_free(gctx);
        }

        float max_up_err = 0.0f, max_glu_err = 0.0f;
        std::vector<int8_t> x_q8((size_t) in);
        std::vector<float> ax_s((size_t) n_sg);
        for (int t = 0; t < n_tokens; ++t) {
            luce::lutvq::rot_q8_quantize_host(
                    h_x.data() + (size_t) t * (size_t) in, w_up.signs, n_sg, x_q8.data(), ax_s.data());
            for (int s = 0; s < k_used; ++s) {
                const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                for (int r = 0; r < out; ++r) {
                    const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * (size_t) out + (size_t) r;
                    REQUIRE(std::isfinite(gpu_up[oidx]));
                    REQUIRE(std::isfinite(gpu_glu[oidx]));
                    if (eid < 0) {
                        REQUIRE(gpu_up[oidx]  == 0.0f);
                        REQUIRE(gpu_glu[oidx] == 0.0f);
                        continue;
                    }
                    const float ref_u = w_up.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    const float ref_g = w_gate.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    const float ref_glu = swiglu_ds4_ref(ref_g, ref_u, 10.0f);
                    max_up_err  = std::max(max_up_err,  std::fabs(gpu_up[oidx]  - ref_u));
                    max_glu_err = std::max(max_glu_err, std::fabs(gpu_glu[oidx] - ref_glu));
                }
            }
        }
        std::printf("  [T=%2d] max_up_err=%.6g  max_glu_err=%.6g (fused GLU verified)\n",
                    n_tokens, max_up_err, max_glu_err);
        REQUIRE(max_up_err  <= 1e-5f);
        REQUIRE(max_glu_err <= 1e-4f);
    }

    // 2. Test stream-sync-free dequantize_lutvq_to_fp16_cuda on all 9 experts
    half * d_fp16 = nullptr;
    REQUIRE(cudaMalloc(&d_fp16, (size_t) out * (size_t) in * sizeof(half)) == cudaSuccess);
    std::vector<uint16_t> h_fp16((size_t) out * (size_t) in);
    std::vector<float> ref_row((size_t) in);
    float max_deq_err = 0.0f;
    for (int e = 0; e < E; ++e) {
        const void * slice = (const uint8_t *) t_up->data + (size_t) e * t_up->nb[2];
        dequantize_lutvq_to_fp16_cuda(slice, d_fp16, (int64_t) out * (int64_t) in, 0);
        REQUIRE(cudaMemcpy(h_fp16.data(), d_fp16, h_fp16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        const auto & d = w_up.descs[(size_t) e];
        const auto sp = luce_lutvq_get_mode_spec(d.mode);
        const int8_t * lut = (sp.D == 8) ? w_up.lut_d8.data()
                           : (sp.D == 4) ? w_up.lut_d4.data() : w_up.lut_d2.data();
        for (int r = 0; r < out; ++r) {
            luce::lutvq::dequant_row_unrot_host(
                    w_up.codes_slab.data() + d.codes_offset + (size_t) r * (size_t) n_sg * (size_t) sp.code_bytes_per_sg,
                    w_up.scales_f16.data() + ((size_t) e * (size_t) out + (size_t) r) * (size_t) n_sg,
                    lut, w_up.signs, d.mode, in, ref_row.data());
            for (int c = 0; c < in; ++c) {
                const float g = luce::lutvq::fp16_bits_to_f32(h_fp16[(size_t) r * (size_t) in + (size_t) c]);
                REQUIRE(std::isfinite(g));
                max_deq_err = std::max(max_deq_err, std::fabs(g - ref_row[(size_t) c]));
            }
        }
    }
    REQUIRE(cudaFree(d_fp16) == cudaSuccess);
    std::printf("  [Dequant FP16 9 modes] max_abs_err=%.6g\n", max_deq_err);
    REQUIRE(max_deq_err <= 5e-3f);

    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_gate->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
}

TEST_CASE(LuceLutVqGpuFixture, real_ds41_shapes_5120_2304_6slot_and_reregister) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    // Production DeepSeek-V4.1-Flash shapes:
    //   - Gate/Up: in=5120 (n_sg=20), out=2304, k_used=6, ne11=1
    //   - Down:    in=2304 (n_sg=9, non-multiple of 4!), out=5120, k_used=6, ne11=6
    SyntheticLutVqTensor w_up, w_gate, w_down, w_down_v2;
    w_up.n_experts   = 9; w_up.in   = 5120; w_up.out   = 2304; w_up.build(1111, 0);
    w_gate.n_experts = 9; w_gate.in = 5120; w_gate.out = 2304; w_gate.build(2222, 4);
    w_down.n_experts = 9; w_down.in = 2304; w_down.out = 5120; w_down.build(3333, 2);
    w_down_v2.n_experts = 9; w_down_v2.in = 2304; w_down_v2.out = 5120; w_down_v2.build(4444, 5);

    ggml_init_params gp{ /*mem_size=*/ 16 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, 5120, 2304, 9);
    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, 5120, 2304, 9);
    ggml_tensor * t_down = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, 2304, 5120, 9);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_tensor_set(t_up,   w_up.scales_f16.data(),   0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_gate, w_gate.scales_f16.data(), 0, ggml_nbytes(t_gate));
    ggml_backend_tensor_set(t_down, w_down.scales_f16.data(), 0, ggml_nbytes(t_down));

    REQUIRE(w_up.register_on(0, t_up));
    REQUIRE(w_gate.register_on(0, t_gate));
    REQUIRE(w_down.register_on(0, t_down));

    const int n_tokens = 3;
    const int k_used = 6;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) n_tokens * 5120u);
    for (auto & v : h_x) v = xdist(rng);
    std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < k_used; ++s) {
            h_ids[(size_t) t * (size_t) k_used + (size_t) s] = (t * 5 + s) % 9;
        }
    }

    // 1. Standalone 6-slot down_proj [2304 -> 5120, n_sg=9, ne11=6] exact numerical check
    {
        std::vector<float> h_mid((size_t) n_tokens * (size_t) k_used * 2304u);
        for (auto & v : h_mid) v = xdist(rng);

        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * mid_t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 2304, k_used, n_tokens);
        ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
        ggml_tensor * dn_o  = ggml_mul_mat_id(gctx, t_down, mid_t, ids_t);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, dn_o);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        ggml_backend_tensor_set(mid_t, h_mid.data(), 0, ggml_nbytes(mid_t));
        ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

        const size_t mmid_before = ggml_backend_cuda_get_lutvq_mmid_launch_count();
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_cuda_get_lutvq_mmid_launch_count() == mmid_before + 1);

        std::vector<float> gpu_dn((size_t) 5120 * (size_t) k_used * (size_t) n_tokens);
        ggml_backend_tensor_get(dn_o, gpu_dn.data(), 0, ggml_nbytes(dn_o));

        std::vector<int8_t> h_q8(2304);
        std::vector<float> h_axs(9);
        float max_down_err = 0.0f;
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < k_used; ++s) {
                const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                const float * mid_row = h_mid.data() + ((size_t) t * (size_t) k_used + (size_t) s) * 2304u;
                luce::lutvq::rot_q8_quantize_host(mid_row, w_down.signs, 9, h_q8.data(), h_axs.data());
                for (int r = 0; r < 5120; r += 67) {
                    const float ref_d = w_down.eval_row_ref(eid, r, h_q8.data(), h_axs.data());
                    const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * 5120u + (size_t) r;
                    REQUIRE(std::isfinite(gpu_dn[oidx]));
                    max_down_err = std::max(max_down_err, std::fabs(gpu_dn[oidx] - ref_d));
                }
            }
        }
        std::printf("  [DS4.1 6-slot down_proj 2304->5120 (n_sg=9, ne11=6)] max_err=%.6g\n", max_down_err);
        REQUIRE(max_down_err <= 1e-4f);
        ggml_backend_buffer_free(cbuf);
        ggml_free(gctx);
    }

    // 2. Full FFN chain: fused Gate+Up+SwiGLU_DS4 [5120->2304] -> Down [2304->5120] + re-register
    auto run_ffn_chain = [&](const SyntheticLutVqTensor & cur_down) {
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 5120, 1, n_tokens);
        ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
        ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
        ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
        ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
        ggml_tensor * dn_o  = ggml_mul_mat_id(gctx, t_down, glu_o, ids_t);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, dn_o);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        ggml_backend_tensor_set(x_t,   h_x.data(),   0, ggml_nbytes(x_t));
        ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

        const size_t glu_before  = ggml_backend_cuda_get_lutvq_glu_launch_count();
        const size_t mmid_before = ggml_backend_cuda_get_lutvq_mmid_launch_count();
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_cuda_get_lutvq_glu_launch_count()  == glu_before + 1);
        REQUIRE(ggml_backend_cuda_get_lutvq_mmid_launch_count() == mmid_before + 1);

        std::vector<float> gpu_glu((size_t) 2304 * (size_t) k_used * (size_t) n_tokens);
        std::vector<float> gpu_dn((size_t) 5120 * (size_t) k_used * (size_t) n_tokens);
        ggml_backend_tensor_get(glu_o, gpu_glu.data(), 0, ggml_nbytes(glu_o));
        ggml_backend_tensor_get(dn_o,  gpu_dn.data(),  0, ggml_nbytes(dn_o));

        std::vector<int8_t> x_q8(5120), h_q8(2304);
        std::vector<float> x_axs(20), h_axs(9);
        float max_glu_err = 0.0f, max_dn_err = 0.0f;
        for (int t = 0; t < n_tokens; ++t) {
            luce::lutvq::rot_q8_quantize_host(
                    h_x.data() + (size_t) t * 5120u, w_up.signs, 20, x_q8.data(), x_axs.data());
            for (int s = 0; s < k_used; ++s) {
                const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                const float * gpu_glu_row = gpu_glu.data() + ((size_t) t * (size_t) k_used + (size_t) s) * 2304u;
                for (int r = 0; r < 2304; r += 31) {
                    const float gu = w_up.eval_row_ref(eid, r, x_q8.data(), x_axs.data());
                    const float gg = w_gate.eval_row_ref(eid, r, x_q8.data(), x_axs.data());
                    const float ref_g = swiglu_ds4_ref(gg, gu, 10.0f);
                    REQUIRE(std::isfinite(gpu_glu_row[r]));
                    max_glu_err = std::max(max_glu_err, std::fabs(gpu_glu_row[r] - ref_g));
                }
                // Feed exact GPU glu_o row into host down_proj ref so 1-ULP expf in SwiGLU
                // does not mask any real down_proj error (down_proj must match bit-for-bit!).
                luce::lutvq::rot_q8_quantize_host(
                        gpu_glu_row, cur_down.signs, 9, h_q8.data(), h_axs.data());
                for (int r = 0; r < 5120; r += 257) {
                    const float ref_d = cur_down.eval_row_ref(eid, r, h_q8.data(), h_axs.data());
                    const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * 5120u + (size_t) r;
                    REQUIRE(std::isfinite(gpu_dn[oidx]));
                    max_dn_err = std::max(max_dn_err, std::fabs(gpu_dn[oidx] - ref_d));
                }
            }
        }
        ggml_backend_buffer_free(cbuf);
        ggml_free(gctx);
        REQUIRE(max_glu_err <= 1e-4f);
        return max_dn_err;
    };

    const float err_v1 = run_ffn_chain(w_down);
    std::printf("  [DS4.1 5120/2304 6-slot chain v1] max_down_err=%.6g\n", err_v1);
    REQUIRE(err_v1 <= 1e-4f);

    // Unregister and re-register `t_down` with completely different weights at the SAME base address!
    ggml_cuda_lutvq_unregister(t_down->data);
    ggml_backend_tensor_set(t_down, w_down_v2.scales_f16.data(), 0, ggml_nbytes(t_down));
    REQUIRE(w_down_v2.register_on(0, t_down));

    const float err_v2 = run_ffn_chain(w_down_v2);
    std::printf("  [DS4.1 5120/2304 6-slot chain v2 after re-register] max_down_err=%.6g\n", err_v2);
    REQUIRE(err_v2 <= 1e-4f);

    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_gate->data);
    ggml_cuda_lutvq_unregister(t_down->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
}

TEST_CASE(LuceLutVqGpuFixture, validation_failure_injection_and_mismatched_signs_fallback) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    SyntheticLutVqTensor w_up, w_gate_alt;
    w_up.build(505, 0, /*signs_seed=*/2026);
    w_gate_alt.build(606, 2, /*signs_seed=*/9999);  // DIFFERENT Q256 signs!

    ggml_init_params gp{ /*mem_size=*/ 16 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, w_up.in, w_up.out, w_up.n_experts);
    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, w_up.in, w_up.out, w_up.n_experts);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_tensor_set(t_up,   w_up.scales_f16.data(),       0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_gate, w_gate_alt.scales_f16.data(), 0, ggml_nbytes(t_gate));

    // 1. Failure injection on registration validation:
    // Bad device index
    REQUIRE(!w_up.register_on(-1, t_up));
    REQUIRE(!w_up.register_on(999, t_up));
    // Undersized LUT
    REQUIRE(!ggml_cuda_lutvq_register_host(
            0, t_up->data, t_up->nb[2], w_up.n_experts, w_up.out, w_up.in,
            w_up.codes_slab.data(), w_up.codes_slab.size(), w_up.descs.data(),
            w_up.lut_d8.data(), w_up.lut_d8.size() - 8u,
            w_up.lut_d4.data(), w_up.lut_d4.size(),
            w_up.lut_d2.data(), w_up.lut_d2.size(),
            w_up.signs, sizeof(w_up.signs)));
    // Invalid sign value (0 instead of +/-1)
    {
        int8_t bad_signs[256];
        std::memcpy(bad_signs, w_up.signs, 256);
        bad_signs[7] = 0;
        REQUIRE(!ggml_cuda_lutvq_register_host(
                0, t_up->data, t_up->nb[2], w_up.n_experts, w_up.out, w_up.in,
                w_up.codes_slab.data(), w_up.codes_slab.size(), w_up.descs.data(),
                w_up.lut_d8.data(), w_up.lut_d8.size(),
                w_up.lut_d4.data(), w_up.lut_d4.size(),
                w_up.lut_d2.data(), w_up.lut_d2.size(),
                bad_signs, sizeof(bad_signs)));
    }
    // Invalid descriptor flags
    {
        auto bad_descs = w_up.descs;
        bad_descs[0].flags = 0x01;
        REQUIRE(!ggml_cuda_lutvq_register_host(
                0, t_up->data, t_up->nb[2], w_up.n_experts, w_up.out, w_up.in,
                w_up.codes_slab.data(), w_up.codes_slab.size(), bad_descs.data(),
                w_up.lut_d8.data(), w_up.lut_d8.size(),
                w_up.lut_d4.data(), w_up.lut_d4.size(),
                w_up.lut_d2.data(), w_up.lut_d2.size(),
                w_up.signs, sizeof(w_up.signs)));
    }
    // Invalid descriptor mode
    {
        auto bad_descs = w_up.descs;
        bad_descs[0].mode = 9;
        REQUIRE(!ggml_cuda_lutvq_register_host(
                0, t_up->data, t_up->nb[2], w_up.n_experts, w_up.out, w_up.in,
                w_up.codes_slab.data(), w_up.codes_slab.size(), bad_descs.data(),
                w_up.lut_d8.data(), w_up.lut_d8.size(),
                w_up.lut_d4.data(), w_up.lut_d4.size(),
                w_up.lut_d2.data(), w_up.lut_d2.size(),
                w_up.signs, sizeof(w_up.signs)));
    }
    // Non-256B-aligned codes_offset
    {
        std::vector<uint8_t> shifted_codes(w_up.codes_slab.size() + 64u, 0);
        std::memcpy(shifted_codes.data() + 64u, w_up.codes_slab.data(), w_up.codes_slab.size());
        auto bad_descs = w_up.descs;
        bad_descs[0].codes_offset += 64u;
        REQUIRE(!ggml_cuda_lutvq_register_host(
                0, t_up->data, t_up->nb[2], w_up.n_experts, w_up.out, w_up.in,
                shifted_codes.data(), shifted_codes.size(), bad_descs.data(),
                w_up.lut_d8.data(), w_up.lut_d8.size(),
                w_up.lut_d4.data(), w_up.lut_d4.size(),
                w_up.lut_d2.data(), w_up.lut_d2.size(),
                w_up.signs, sizeof(w_up.signs)));
    }

    // 2. Mismatched Q256 signs between gate & up must refuse fused GLU and fall back cleanly to 2x unfused MUL_MAT_ID!
    REQUIRE(w_up.register_on(0, t_up));
    REQUIRE(w_gate_alt.register_on(0, t_gate));

    std::mt19937 rng(321);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    const int n_tokens = 2, k_used = 3;
    std::vector<float> h_x((size_t) n_tokens * (size_t) w_up.in);
    for (auto & v : h_x) v = xdist(rng);
    std::vector<int32_t> h_ids = {0, 4, 8, 1, 5, 7};

    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, w_up.in, 1, n_tokens);
    ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
    ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
    ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
    ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, glu_o);
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
    ggml_backend_tensor_set(x_t,   h_x.data(),   0, ggml_nbytes(x_t));
    ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

    const size_t glu_before  = ggml_backend_cuda_get_lutvq_glu_launch_count();
    const size_t mmid_before = ggml_backend_cuda_get_lutvq_mmid_launch_count();
    REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    // Must NOT fuse when signs differ; must execute 2 separate unfused MUL_MAT_ID launches!
    REQUIRE(ggml_backend_cuda_get_lutvq_glu_launch_count()  == glu_before);
    REQUIRE(ggml_backend_cuda_get_lutvq_mmid_launch_count() == mmid_before + 2);

    std::vector<float> gpu_glu((size_t) w_up.out * (size_t) k_used * (size_t) n_tokens);
    ggml_backend_tensor_get(glu_o, gpu_glu.data(), 0, ggml_nbytes(glu_o));

    std::vector<int8_t> xq_u((size_t) w_up.in), xq_g((size_t) w_up.in);
    std::vector<float> axs_u((size_t) (w_up.in / 256)), axs_g((size_t) (w_up.in / 256));
    float max_err = 0.0f;
    for (int t = 0; t < n_tokens; ++t) {
        luce::lutvq::rot_q8_quantize_host(
                h_x.data() + (size_t) t * (size_t) w_up.in, w_up.signs, w_up.in / 256, xq_u.data(), axs_u.data());
        luce::lutvq::rot_q8_quantize_host(
                h_x.data() + (size_t) t * (size_t) w_up.in, w_gate_alt.signs, w_up.in / 256, xq_g.data(), axs_g.data());
        for (int s = 0; s < k_used; ++s) {
            const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
            for (int r = 0; r < w_up.out; ++r) {
                const float ref_u = w_up.eval_row_ref(eid, r, xq_u.data(), axs_u.data());
                const float ref_g = w_gate_alt.eval_row_ref(eid, r, xq_g.data(), axs_g.data());
                const float ref_glu = swiglu_ds4_ref(ref_g, ref_u, 10.0f);
                const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * (size_t) w_up.out + (size_t) r;
                REQUIRE(std::isfinite(gpu_glu[oidx]));
                max_err = std::max(max_err, std::fabs(gpu_glu[oidx] - ref_glu));
            }
        }
    }
    std::printf("  [Mismatched Q256 signs unfused fallback] max_err=%.6g\n", max_err);
    REQUIRE(max_err <= 1e-4f);

    // 3. Backend supports_op eligibility checks (reject unsupported slices, permuted activations, F32 prec, unregistered tensors)
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        REQUIRE(dev != nullptr);

        ggml_context * sctx = ggml_init(gp);
        ggml_tensor * sx   = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, w_up.in, 1, 2);
        ggml_tensor * sids = ggml_new_tensor_2d(sctx, GGML_TYPE_I32, 3, 2);

        // 3a. Valid base MUL_MAT_ID -> supported
        ggml_tensor * op_valid = ggml_mul_mat_id(sctx, t_up, sx, sids);
        REQUIRE(ggml_backend_dev_supports_op(dev, op_valid));

        // 3b. MUL_MAT_ID with non-default precision (GGML_PREC_F32) -> rejected
        ggml_tensor * op_f32_prec = ggml_mul_mat_id(sctx, t_up, sx, sids);
        op_f32_prec->op_params[0] = GGML_PREC_F32;
        REQUIRE(!ggml_backend_dev_supports_op(dev, op_f32_prec));

        // 3c. Single-expert view starting at expert 1 in MUL_MAT_ID -> MUST BE REJECTED
        ggml_tensor * t_exp1_3d = ggml_view_3d(
                sctx, t_up, w_up.in, w_up.out, 1, t_up->nb[1], t_up->nb[2], t_up->nb[2]);
        ggml_tensor * op_slice_mmid = ggml_mul_mat_id(sctx, t_exp1_3d, sx, sids);
        REQUIRE(!ggml_backend_dev_supports_op(dev, op_slice_mmid));

        // 3d. Sub-range view starting at expert 0 with fewer experts in MUL_MAT_ID -> MUST BE REJECTED
        ggml_tensor * t_sub_3d = ggml_view_3d(
                sctx, t_up, w_up.in, w_up.out, 2, t_up->nb[1], t_up->nb[2], 0);
        ggml_tensor * op_sub_mmid = ggml_mul_mat_id(sctx, t_sub_3d, sx, sids);
        REQUIRE(!ggml_backend_dev_supports_op(dev, op_sub_mmid));

        // 3e. Permuted F32 activation (innermost nb[0] != sizeof(float)) -> MUST BE REJECTED
        ggml_tensor * sx_raw  = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, 2, w_up.in, 1);
        ggml_tensor * sx_perm = ggml_permute(sctx, sx_raw, 2, 0, 1, 3);  // shape [in, 1, 2], nb[0] = 2*sizeof(float)
        REQUIRE(sx_perm->ne[0] == w_up.in && sx_perm->ne[1] == 1 && sx_perm->ne[2] == 2);
        REQUIRE(sx_perm->nb[0] != sizeof(float));
        ggml_tensor * op_perm_mmid = ggml_mul_mat_id(sctx, t_up, sx_perm, sids);
        REQUIRE(!ggml_backend_dev_supports_op(dev, op_perm_mmid));

        // 3f. Single-expert 2D view starting at expert 1 in MUL_MAT: default prec OK, F32 prec rejected
        ggml_tensor * t_exp1_2d = ggml_view_2d(
                sctx, t_up, w_up.in, w_up.out, t_up->nb[1], t_up->nb[2]);
        ggml_tensor * sx_2d = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, w_up.in, 2);
        ggml_tensor * op_mm_ok = ggml_mul_mat(sctx, t_exp1_2d, sx_2d);
        REQUIRE(ggml_backend_dev_supports_op(dev, op_mm_ok));
        ggml_tensor * op_mm_f32 = ggml_mul_mat(sctx, t_exp1_2d, sx_2d);
        ggml_mul_mat_set_prec(op_mm_f32, GGML_PREC_F32);
        REQUIRE(!ggml_backend_dev_supports_op(dev, op_mm_f32));

        // 3g. Unregistered allocated tensor -> rejected
        ggml_tensor * t_unreg = ggml_new_tensor_3d(sctx, GGML_TYPE_LUCE_LUTVQ, w_up.in, w_up.out, w_up.n_experts);
        ggml_backend_buffer_t ubuf = ggml_backend_alloc_ctx_tensors(sctx, backend);
        ggml_tensor * op_unreg = ggml_mul_mat_id(sctx, t_unreg, sx, sids);
        REQUIRE(!ggml_backend_dev_supports_op(dev, op_unreg));

        ggml_backend_buffer_free(ubuf);
        ggml_free(sctx);
        std::printf("  [supports_op eligibility + non-256B alignment rejection] PASS\n");
    }

    ggml_backend_buffer_free(cbuf);
    ggml_free(gctx);
    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_gate->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
}

TEST_CASE(LuceLutVqGpuFixture, concurrent_replace_and_teardown_stress) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    // Two distinct LUT-VQ payloads sharing identical FP16 scales so the backing
    // scales tensor stays constant while codes/descs/LUTs are replaced live.
    SyntheticLutVqTensor w_up_v1, w_up_v2, w_gate, w_aux;
    w_up_v1.build(801, 0, /*signs_seed=*/2026);
    w_up_v2.build(802, 4, /*signs_seed=*/2026);
    w_up_v2.scales_f16 = w_up_v1.scales_f16;
    w_gate.build(803, 2, /*signs_seed=*/2026);
    w_aux.build(804, 1, /*signs_seed=*/2026);

    const int E = w_up_v1.n_experts;
    const int out = w_up_v1.out;
    const int in = w_up_v1.in;
    const int n_sg = in / 256;

    ggml_init_params gp{ /*mem_size=*/ 16 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_aux  = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_tensor_set(t_up,   w_up_v1.scales_f16.data(), 0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_gate, w_gate.scales_f16.data(),  0, ggml_nbytes(t_gate));
    ggml_backend_tensor_set(t_aux,  w_aux.scales_f16.data(),   0, ggml_nbytes(t_aux));

    REQUIRE(w_up_v1.register_on(0, t_up));
    REQUIRE(w_gate.register_on(0, t_gate));
    REQUIRE(w_aux.register_on(0, t_aux));

    const int n_tokens = 4, k_used = 4;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) n_tokens * (size_t) in);
    for (auto & v : h_x) v = xdist(rng);
    std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < k_used; ++s) {
            h_ids[(size_t) t * (size_t) k_used + (size_t) s] = (t * k_used + s) % E;
        }
    }

    // Precompute exact host reference outputs for v1 and v2 (both unfused & fused GLU).
    const size_t n_out = (size_t) out * (size_t) k_used * (size_t) n_tokens;
    std::vector<float> ref_up_v1(n_out), ref_up_v2(n_out), ref_glu_v1(n_out), ref_glu_v2(n_out);
    {
        std::vector<int8_t> x_q8((size_t) in);
        std::vector<float> ax_s((size_t) n_sg);
        for (int t = 0; t < n_tokens; ++t) {
            luce::lutvq::rot_q8_quantize_host(
                    h_x.data() + (size_t) t * (size_t) in, w_up_v1.signs, n_sg, x_q8.data(), ax_s.data());
            for (int s = 0; s < k_used; ++s) {
                const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                for (int r = 0; r < out; ++r) {
                    const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * (size_t) out + (size_t) r;
                    const float u1 = w_up_v1.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    const float u2 = w_up_v2.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    const float g  = w_gate.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    ref_up_v1[oidx]  = u1;
                    ref_up_v2[oidx]  = u2;
                    ref_glu_v1[oidx] = swiglu_ds4_ref(g, u1, 10.0f);
                    ref_glu_v2[oidx] = swiglu_ds4_ref(g, u2, 10.0f);
                }
            }
        }
    }

    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
    ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
    ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
    ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
    ggml_tensor * up_o2 = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
    ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o2, 10.0f);
    ggml_cgraph * gf_mmid = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf_mmid, up_o);
    ggml_cgraph * gf_glu = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf_glu, glu_o);
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
    ggml_backend_tensor_set(x_t,   h_x.data(),   0, ggml_nbytes(x_t));
    ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

    // Precompute exact unrotated dequant references for v1 and v2 (all experts)
    // so concurrent dequantization output is numerically verified too.
    const size_t n_deq = (size_t) out * (size_t) in;
    std::vector<std::vector<float>> ref_deq_v1((size_t) E, std::vector<float>(n_deq));
    std::vector<std::vector<float>> ref_deq_v2((size_t) E, std::vector<float>(n_deq));
    auto fill_deq_ref = [&](const SyntheticLutVqTensor & w, std::vector<std::vector<float>> & dst) {
        for (int e = 0; e < E; ++e) {
            const auto & d = w.descs[(size_t) e];
            const auto sp = luce_lutvq_get_mode_spec(d.mode);
            const int8_t * lut = (sp.D == 8) ? w.lut_d8.data()
                               : (sp.D == 4) ? w.lut_d4.data() : w.lut_d2.data();
            for (int r = 0; r < out; ++r) {
                luce::lutvq::dequant_row_unrot_host(
                        w.codes_slab.data() + d.codes_offset + (size_t) r * (size_t) n_sg * (size_t) sp.code_bytes_per_sg,
                        w.scales_f16.data() + ((size_t) e * (size_t) out + (size_t) r) * (size_t) n_sg,
                        lut, w.signs, d.mode, in,
                        dst[(size_t) e].data() + (size_t) r * (size_t) in);
            }
        }
    };
    fill_deq_ref(w_up_v1, ref_deq_v1);
    fill_deq_ref(w_up_v2, ref_deq_v2);

    half * d_fp16 = nullptr;
    REQUIRE(cudaMalloc(&d_fp16, n_deq * sizeof(half)) == cudaSuccess);
    std::vector<uint16_t> h_fp16(n_deq);
    std::vector<float> gpu_deq(n_deq);

    std::atomic<bool> stop{false};
    std::atomic<bool> writer_ok{true};
    std::atomic<int>  replacements{0};

    // Background thread hammers live replacement on `t_up` (which syncs & frees old
    // device slabs under the registry mutex) and unregister/re-register teardown on `t_aux`.
    std::thread writer([&]() {
        int iter = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const SyntheticLutVqTensor & cur = (iter & 1) ? w_up_v2 : w_up_v1;
            if (!cur.register_on(0, t_up)) {
                writer_ok.store(false, std::memory_order_relaxed);
                break;
            }
            ggml_cuda_lutvq_unregister(t_aux->data);
            if (!w_aux.register_on(0, t_aux)) {
                writer_ok.store(false, std::memory_order_relaxed);
                break;
            }
            replacements.fetch_add(1, std::memory_order_relaxed);
            ++iter;
        }
    });
    ScopedThreadJoiner writer_guard{ &stop, &writer };

    std::vector<float> gpu_out(n_out);
    auto max_diff = [&](const std::vector<float> & a, const std::vector<float> & b) {
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<float>::infinity();
            }
            m = std::max(m, std::fabs(a[i] - b[i]));
        }
        return m;
    };

    float worst_err = 0.0f, worst_deq_err = 0.0f;
    for (int it = 0; it < 60; ++it) {
        // 1. Unfused MUL_MAT_ID submission concurrent with live replacement
        REQUIRE(ggml_backend_graph_compute(backend, gf_mmid) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(up_o, gpu_out.data(), 0, ggml_nbytes(up_o));
        const float d_mmid = std::min(max_diff(gpu_out, ref_up_v1), max_diff(gpu_out, ref_up_v2));
        worst_err = std::max(worst_err, d_mmid);
        REQUIRE(d_mmid <= 1e-4f);

        // 2. Fused Gate+Up+SwiGLU_DS4 submission concurrent with live replacement
        REQUIRE(ggml_backend_graph_compute(backend, gf_glu) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(glu_o, gpu_out.data(), 0, ggml_nbytes(glu_o));
        const float d_glu = std::min(max_diff(gpu_out, ref_glu_v1), max_diff(gpu_out, ref_glu_v2));
        worst_err = std::max(worst_err, d_glu);
        REQUIRE(d_glu <= 1e-4f);

        // 3. Direct dequantize_lutvq_to_fp16_cuda submission concurrent with live replacement + parity check
        const int e_cur = it % E;
        const void * slice = (const uint8_t *) t_up->data + (size_t) e_cur * t_up->nb[2];
        dequantize_lutvq_to_fp16_cuda(slice, d_fp16, (int64_t) n_deq, 0);
        REQUIRE(cudaMemcpy(h_fp16.data(), d_fp16, n_deq * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < n_deq; ++i) gpu_deq[i] = luce::lutvq::fp16_bits_to_f32(h_fp16[i]);
        const float d_deq = std::min(max_diff(gpu_deq, ref_deq_v1[(size_t) e_cur]),
                                     max_diff(gpu_deq, ref_deq_v2[(size_t) e_cur]));
        worst_deq_err = std::max(worst_deq_err, d_deq);
        REQUIRE(d_deq <= 5e-3f);
    }

    stop.store(true, std::memory_order_relaxed);
    writer.join();
    REQUIRE(writer_ok.load());
    REQUIRE(replacements.load() > 0);
    std::printf("  [Concurrent replace/teardown stress: %d replacements, 60x3 submits] worst_err=%.6g worst_deq_err=%.6g\n",
                replacements.load(), worst_err, worst_deq_err);

    REQUIRE(cudaFree(d_fp16) == cudaSuccess);
    ggml_backend_buffer_free(cbuf);
    ggml_free(gctx);
    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_gate->data);
    ggml_cuda_lutvq_unregister(t_aux->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
}

TEST_CASE(LuceLutVqGpuFixture, graph_capture_invalidation_batch_invariance_and_wmma_prefill) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    // Use out=256 (multiple of kWmmaBM=128) and in=512 so BOTH LDS decode/verify
    // AND RDNA3/4 WMMA prefill (T>=32) + rotated-X MUL_MAT are exercised.
    SyntheticLutVqTensor w_up_v1, w_up_v2, w_gate;
    w_up_v1.n_experts = 9; w_up_v1.out = 256; w_up_v1.in = 512; w_up_v1.build(901, 0, 2026);
    w_up_v2.n_experts = 9; w_up_v2.out = 256; w_up_v2.in = 512; w_up_v2.build(902, 4, 2026);
    w_gate.n_experts  = 9; w_gate.out  = 256; w_gate.in  = 512; w_gate.build(903, 2, 2026);

    const int E = w_up_v1.n_experts;
    const int out = w_up_v1.out;
    const int in = w_up_v1.in;
    const int n_sg = in / 256;

    ggml_init_params gp{ /*mem_size=*/ 32 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_tensor_set(t_up,   w_up_v1.scales_f16.data(), 0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_gate, w_gate.scales_f16.data(),  0, ggml_nbytes(t_gate));
    REQUIRE(w_up_v1.register_on(0, t_up));
    REQUIRE(w_gate.register_on(0, t_gate));

    std::mt19937 rng(202612);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    // 1. Exact bit-for-bit batch invariance: T=1 direct LDS vs T=5 grouped verify LDS
    //    (with heavy expert overlap across tokens) must produce bit-identical floats!
    {
        const int k_used = 4;
        std::vector<float> h_x5(5u * (size_t) in);
        for (auto & v : h_x5) v = xdist(rng);
        // Tokens 0..4 heavily overlap on experts 0, 1, 2, 5 (and one masked -1 slot)
        std::vector<int32_t> h_ids5 = {
            0, 1, 2, 5,
            1, 2, 5, 0,
            2, 5, 0, 1,
            5, 0, 1, 2,
            0, 1, 5, -1,
        };

        // Run T=5 grouped verify
        std::vector<float> out_t5((size_t) out * (size_t) k_used * 5u);
        {
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, 5);
            ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, 5);
            ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
            ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
            ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, glu_o);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            ggml_backend_tensor_set(x_t, h_x5.data(), 0, ggml_nbytes(x_t));
            ggml_backend_tensor_set(ids_t, h_ids5.data(), 0, ggml_nbytes(ids_t));
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(glu_o, out_t5.data(), 0, ggml_nbytes(glu_o));
            ggml_backend_buffer_free(cbuf);
            ggml_free(gctx);
        }

        // Run T=1 direct decode for each token independently and verify 0.0f bit-identical output
        float max_invar_diff = 0.0f;
        for (int tok = 0; tok < 5; ++tok) {
            std::vector<float> out_t1((size_t) out * (size_t) k_used);
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, 1);
            ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, 1);
            ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
            ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
            ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, glu_o);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            ggml_backend_tensor_set(x_t, h_x5.data() + (size_t) tok * (size_t) in, 0, ggml_nbytes(x_t));
            ggml_backend_tensor_set(ids_t, h_ids5.data() + (size_t) tok * (size_t) k_used, 0, ggml_nbytes(ids_t));
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(glu_o, out_t1.data(), 0, ggml_nbytes(glu_o));
            ggml_backend_buffer_free(cbuf);
            ggml_free(gctx);

            for (size_t i = 0; i < out_t1.size(); ++i) {
                const float v5 = out_t5[(size_t) tok * out_t1.size() + i];
                REQUIRE(std::isfinite(v5));
                REQUIRE(std::isfinite(out_t1[i]));
                if (h_ids5[(size_t) tok * (size_t) k_used + (i / (size_t) out)] < 0) {
                    REQUIRE(v5 == 0.0f);
                    REQUIRE(out_t1[i] == 0.0f);
                }
                max_invar_diff = std::max(max_invar_diff, std::fabs(v5 - out_t1[i]));
                REQUIRE(std::memcmp(&v5, &out_t1[i], sizeof(float)) == 0);
            }
        }
        std::printf("  [T=1 vs T=5 grouped verify batch-invariance] max_diff=%.6g (bit-identical)\n", max_invar_diff);
    }

    // 2. CUDA/HIP graph capture, replay, AND registry-generation invalidation on re-register:
    //    Run the SAME cgraph 5 times (warmup + capture + replays), verify graph replays cleanly,
    //    then re-register t_up with w_up_v2 at the SAME pointer and verify output immediately updates!
    {
        const int n_tokens = 4, k_used = 4;
        std::vector<float> h_x((size_t) n_tokens * (size_t) in);
        for (auto & v : h_x) v = xdist(rng);
        std::vector<int32_t> h_ids = {0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 0, 2, 4, -1};

        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
        ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
        ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, up_o);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
        ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

        std::vector<float> ref_v1((size_t) out * (size_t) k_used * (size_t) n_tokens);
        std::vector<float> ref_v2(ref_v1.size());
        std::vector<int8_t> x_q8((size_t) in);
        std::vector<float> ax_s((size_t) n_sg);
        for (int t = 0; t < n_tokens; ++t) {
            luce::lutvq::rot_q8_quantize_host(
                    h_x.data() + (size_t) t * (size_t) in, w_up_v1.signs, n_sg, x_q8.data(), ax_s.data());
            for (int s = 0; s < k_used; ++s) {
                const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                for (int r = 0; r < out; ++r) {
                    const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * (size_t) out + (size_t) r;
                    ref_v1[oidx] = (eid < 0) ? 0.0f : w_up_v1.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    ref_v2[oidx] = (eid < 0) ? 0.0f : w_up_v2.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                }
            }
        }

        const size_t launches_start = ggml_backend_cuda_get_lutvq_mmid_launch_count();
        std::vector<float> gpu_out(ref_v1.size());
        for (int step = 0; step < 5; ++step) {
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(up_o, gpu_out.data(), 0, ggml_nbytes(up_o));
            float err = 0.0f;
            for (size_t i = 0; i < gpu_out.size(); ++i) {
                REQUIRE(std::isfinite(gpu_out[i]));
                if (h_ids[i / (size_t) out] < 0) REQUIRE(gpu_out[i] == 0.0f);
                err = std::max(err, std::fabs(gpu_out[i] - ref_v1[i]));
            }
            REQUIRE(err <= 1e-5f);
        }
        const size_t launches_after_5 = ggml_backend_cuda_get_lutvq_mmid_launch_count();
        // If CUDA/HIP graphs are active, warmup (1 eager) + capture (1) = 2 CPU launches for 5 runs!
        const bool graph_replayed = (launches_after_5 - launches_start) < 5;
        if (test_expects_gpu_graphs(0)) {
            REQUIRE(graph_replayed);
        }

        // 2b. Deterministic legacy-pool reclamation invalidation: physically reclaim
        //     cached legacy pool blocks WITHOUT clearing cuda_graphs, then prove the
        //     cached graph is invalidated (not replayed with freed temp pointers) and
        //     cleanly recaptures without triggering churn-disable!
        const size_t trimmed_bytes = ggml_backend_cuda_test_trim_pool_preserve_graphs(backend);
        if (trimmed_bytes > 0 && test_expects_gpu_graphs(0)) {
            const size_t launches_pre_reclaim = ggml_backend_cuda_get_lutvq_mmid_launch_count();
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            const size_t launches_post_reclaim = ggml_backend_cuda_get_lutvq_mmid_launch_count();
            REQUIRE(launches_post_reclaim == launches_pre_reclaim + 1);
            ggml_backend_tensor_get(up_o, gpu_out.data(), 0, ggml_nbytes(up_o));
            float err = 0.0f;
            for (size_t i = 0; i < gpu_out.size(); ++i) {
                REQUIRE(std::isfinite(gpu_out[i]));
                if (h_ids[i / (size_t) out] < 0) REQUIRE(gpu_out[i] == 0.0f);
                err = std::max(err, std::fabs(gpu_out[i] - ref_v1[i]));
            }
            REQUIRE(err <= 1e-5f);
            // Subsequent 4 calls must recapture and replay cleanly (no churn-disable).
            const size_t launches_recap_start = ggml_backend_cuda_get_lutvq_mmid_launch_count();
            for (int step = 0; step < 4; ++step) {
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            }
            const size_t launches_recap = ggml_backend_cuda_get_lutvq_mmid_launch_count() - launches_recap_start;
            REQUIRE(launches_recap < 4);
            std::printf("  [Legacy pool reclaim invalidation (%zu B freed)] eager_after_trim=1 recap_4steps=%zu PASS\n",
                        trimmed_bytes, launches_recap);
        }

        // Now re-register t_up with w_up_v2 at the SAME pointer (invalidating cached graph!)
        ggml_backend_tensor_set(t_up, w_up_v2.scales_f16.data(), 0, ggml_nbytes(t_up));
        REQUIRE(w_up_v2.register_on(0, t_up));

        for (int step = 0; step < 4; ++step) {
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(up_o, gpu_out.data(), 0, ggml_nbytes(up_o));
            float err = 0.0f;
            for (size_t i = 0; i < gpu_out.size(); ++i) {
                REQUIRE(std::isfinite(gpu_out[i]));
                if (h_ids[i / (size_t) out] < 0) REQUIRE(gpu_out[i] == 0.0f);
                err = std::max(err, std::fabs(gpu_out[i] - ref_v2[i]));
            }
            REQUIRE(err <= 1e-5f);
        }
        std::printf("  [Graph capture/replay + registry_gen invalidation] graph_replayed=%d launches_5steps=%zu PASS\n",
                    (int) graph_replayed, launches_after_5 - launches_start);

        // Restore w_up_v1 for remaining checks
        ggml_backend_tensor_set(t_up, w_up_v1.scales_f16.data(), 0, ggml_nbytes(t_up));
        REQUIRE(w_up_v1.register_on(0, t_up));
        ggml_backend_buffer_free(cbuf);
        ggml_free(gctx);
    }

    // 3. Prefill T=32 (BN=16: mean_routes=14 < 20), T=64 (BN=32: mean_routes=28 < 48),
    //    AND T=128 (BN=64: mean_routes=56 >= 48).
    //    Verifies exact BN specialization counters, 0-ULP parity with ROT Q8 + TW=8 on BOTH
    //    RDNA3/4 INT8 WMMA and fallback, exact masked +0.0f zeros, and independent FP32 weight quality.
    {
        const bool expect_wmma = device_expects_lutvq_wmma(0);

        // Build exact unrotated FP32 weight matrices once for independent quality & rotated-X MUL_MAT checks.
        auto dequant_all = [&](const SyntheticLutVqTensor & w) {
            std::vector<float> mat((size_t) E * (size_t) out * (size_t) in);
            for (int e = 0; e < E; ++e) {
                const auto & d = w.descs[(size_t) e];
                const auto sp = luce_lutvq_get_mode_spec(d.mode);
                const int8_t * lut = (sp.D == 8) ? w.lut_d8.data() : (sp.D == 4 ? w.lut_d4.data() : w.lut_d2.data());
                for (int r = 0; r < out; ++r) {
                    luce::lutvq::dequant_row_unrot_host(
                            w.codes_slab.data() + d.codes_offset + (size_t) r * (size_t) n_sg * (size_t) sp.code_bytes_per_sg,
                            w.scales_f16.data() + ((size_t) e * (size_t) out + (size_t) r) * (size_t) n_sg,
                            lut, w.signs, d.mode, in,
                            mat.data() + ((size_t) e * (size_t) out + (size_t) r) * (size_t) in);
                }
            }
            return mat;
        };
        const auto w_up_f32 = dequant_all(w_up_v1);
        const auto w_gate_f32 = dequant_all(w_gate);

        std::vector<float> h_x_last;
        for (int n_tokens : {32, 64, 128}) {
            const int k_used = 4;
            std::vector<float> h_x((size_t) n_tokens * (size_t) in);
            for (auto & v : h_x) v = xdist(rng);
            if (n_tokens == 64) h_x_last = h_x;

            std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
            for (int t = 0; t < n_tokens; ++t) {
                for (int s = 0; s < k_used; ++s) {
                    h_ids[(size_t) t * (size_t) k_used + (size_t) s] =
                        (t == n_tokens - 1 && s == k_used - 1) ? -1 : ((t * 3 + s) % E);
                }
            }

            std::vector<float> gpu_up((size_t) out * (size_t) k_used * (size_t) n_tokens);
            std::vector<float> gpu_glu(gpu_up.size());
            const size_t wmma_before      = ggml_backend_cuda_get_lutvq_wmma_launch_count();
            const size_t wmma_bn16_before = ggml_backend_cuda_get_lutvq_wmma_bn16_launch_count();
            const size_t wmma_bn32_before = ggml_backend_cuda_get_lutvq_wmma_bn32_launch_count();
            const size_t wmma_bn64_before = ggml_backend_cuda_get_lutvq_wmma_bn64_launch_count();

            // 3a. Plain MUL_MAT_ID
            {
                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
                ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
                ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, up_o);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
                ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(up_o, gpu_up.data(), 0, ggml_nbytes(up_o));
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }

            // 3b. Fused Gate+Up+SwiGLU_DS4
            {
                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
                ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
                ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
                ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
                ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, glu_o);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
                ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(glu_o, gpu_glu.data(), 0, ggml_nbytes(glu_o));
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }
            const size_t wmma_launches      = ggml_backend_cuda_get_lutvq_wmma_launch_count() - wmma_before;
            const size_t wmma_bn16_launches = ggml_backend_cuda_get_lutvq_wmma_bn16_launch_count() - wmma_bn16_before;
            const size_t wmma_bn32_launches = ggml_backend_cuda_get_lutvq_wmma_bn32_launch_count() - wmma_bn32_before;
            const size_t wmma_bn64_launches = ggml_backend_cuda_get_lutvq_wmma_bn64_launch_count() - wmma_bn64_before;
            const int mean_r = (n_tokens * k_used) / E;
            const int expect_bn = (mean_r < 20) ? 16 : ((mean_r < 48) ? 32 : 64);
            if (expect_wmma) {
                REQUIRE(wmma_launches == 2);
                REQUIRE(wmma_bn16_launches == (expect_bn == 16 ? 2u : 0u));
                REQUIRE(wmma_bn32_launches == (expect_bn == 32 ? 2u : 0u));
                REQUIRE(wmma_bn64_launches == (expect_bn == 64 ? 2u : 0u));
            } else {
                REQUIRE(wmma_launches == 0);
                REQUIRE(wmma_bn16_launches == 0);
                REQUIRE(wmma_bn32_launches == 0);
                REQUIRE(wmma_bn64_launches == 0);
            }

            // Both RDNA3/4 INT8 WMMA and the ROT Q8 fallback are 0-ULP exact to ROT Q8 + TW=8,
            // AND we also validate EVERY output element (both up-projection and fused GLU)
            // against the full independent unrotated FP32 weight reference (dequant_row_unrot_host).
            std::vector<int8_t> x_q8((size_t) in);
            std::vector<float> ax_s((size_t) n_sg);
            float max_up_err = 0.0f, max_glu_err = 0.0f;
            float max_up_fp32_err = 0.0f, max_glu_fp32_err = 0.0f;
            float max_up_fp32_ref = 1e-6f, max_glu_fp32_ref = 1e-6f;
            double fp32_sq_err = 0.0, fp32_sq_ref = 0.0;
            double glu_fp32_sq_err = 0.0, glu_fp32_sq_ref = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                const float * xrow = h_x.data() + (size_t) t * (size_t) in;
                luce::lutvq::rot_q8_quantize_host(xrow, w_up_v1.signs, n_sg, x_q8.data(), ax_s.data());
                for (int s = 0; s < k_used; ++s) {
                    const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                    for (int r = 0; r < out; ++r) {
                        const size_t oidx = ((size_t) t * (size_t) k_used + (size_t) s) * (size_t) out + (size_t) r;
                        REQUIRE(std::isfinite(gpu_up[oidx]));
                        REQUIRE(std::isfinite(gpu_glu[oidx]));
                        if (eid < 0) {
                            REQUIRE(gpu_up[oidx]  == 0.0f && !std::signbit(gpu_up[oidx]));
                            REQUIRE(gpu_glu[oidx] == 0.0f && !std::signbit(gpu_glu[oidx]));
                            continue;
                        }
                        const float ref_u = w_up_v1.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                        const float ref_g = w_gate.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                        const float ref_glu = swiglu_ds4_ref(ref_g, ref_u, 10.0f);
                        REQUIRE(std::isfinite(ref_u));
                        REQUIRE(std::isfinite(ref_g));
                        REQUIRE(std::isfinite(ref_glu));
                        max_up_err  = std::max(max_up_err,  std::fabs(gpu_up[oidx]  - ref_u));
                        max_glu_err = std::max(max_glu_err, std::fabs(gpu_glu[oidx] - ref_glu));

                        const float * wu = w_up_f32.data() + ((size_t) eid * (size_t) out + (size_t) r) * (size_t) in;
                        const float * wg = w_gate_f32.data() + ((size_t) eid * (size_t) out + (size_t) r) * (size_t) in;
                        double ref_u_f32 = 0.0, ref_g_f32 = 0.0;
                        for (int c = 0; c < in; ++c) {
                            ref_u_f32 += (double) xrow[c] * (double) wu[c];
                            ref_g_f32 += (double) xrow[c] * (double) wg[c];
                        }
                        const float ref_glu_f32 = swiglu_ds4_ref((float) ref_g_f32, (float) ref_u_f32, 10.0f);
                        const double du = (double) gpu_up[oidx] - ref_u_f32;
                        const double dg = (double) gpu_glu[oidx] - (double) ref_glu_f32;
                        fp32_sq_err += du * du;
                        fp32_sq_ref += ref_u_f32 * ref_u_f32;
                        glu_fp32_sq_err += dg * dg;
                        glu_fp32_sq_ref += (double) ref_glu_f32 * (double) ref_glu_f32;
                        max_up_fp32_err  = std::max(max_up_fp32_err,  (float) std::fabs(du));
                        max_glu_fp32_err = std::max(max_glu_fp32_err, (float) std::fabs(dg));
                        max_up_fp32_ref  = std::max(max_up_fp32_ref,  (float) std::fabs(ref_u_f32));
                        max_glu_fp32_ref = std::max(max_glu_fp32_ref, std::fabs(ref_glu_f32));
                    }
                }
            }
            const double rel_fp32     = std::sqrt(fp32_sq_err / (fp32_sq_ref + 1e-12));
            const double rel_glu_fp32 = std::sqrt(glu_fp32_sq_err / (glu_fp32_sq_ref + 1e-12));
            const float norm_up_max   = max_up_fp32_err / max_up_fp32_ref;
            const float norm_glu_max  = max_glu_fp32_err / max_glu_fp32_ref;
            REQUIRE(rel_fp32 <= 2e-2);
            REQUIRE(rel_glu_fp32 <= 3e-2);
            REQUIRE(norm_up_max <= 3e-2f);
            REQUIRE(norm_glu_max <= 5e-2f);
            if (wmma_launches > 0) {
                std::printf("  [Prefill T=%3d INT8 WMMA (BN=%d)] launches=%zu max_up_err=%.6g max_glu_err=%.6g rel_f32=%.4g rel_glu_f32=%.4g\n",
                            n_tokens, expect_bn, wmma_launches, max_up_err, max_glu_err, rel_fp32, rel_glu_fp32);
                REQUIRE(max_up_err  == 0.0f);
                REQUIRE(max_glu_err <= 1e-4f);
            } else {
                std::printf("  [Prefill T=%3d ROT-Q8 fallback] wmma_launches=0 max_up_err=%.6g max_glu_err=%.6g rel_f32=%.4g rel_glu_f32=%.4g\n",
                            n_tokens, max_up_err, max_glu_err, rel_fp32, rel_glu_fp32);
                REQUIRE(max_up_err  == 0.0f);
                REQUIRE(max_glu_err <= 1e-4f);
            }
        }

        // 4. Direct rotated-X GGML_OP_MUL_MAT across all 9 expert slices (with dispatch counter assertion)
        float max_mm_err = 0.0f;
        const int n_cols = 8;
        const size_t mm_before = ggml_backend_cuda_get_lutvq_mm_launch_count();
        for (int e = 0; e < E; ++e) {
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * slice = ggml_view_2d(gctx, t_up, in, out, t_up->nb[1], (size_t) e * t_up->nb[2]);
            ggml_tensor * sx    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, in, n_cols);
            ggml_tensor * mm_o  = ggml_mul_mat(gctx, slice, sx);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, mm_o);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            ggml_backend_tensor_set(sx, h_x_last.data(), 0, ggml_nbytes(sx));
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> gpu_mm((size_t) out * (size_t) n_cols);
            ggml_backend_tensor_get(mm_o, gpu_mm.data(), 0, ggml_nbytes(mm_o));
            for (int col = 0; col < n_cols; ++col) {
                const float * xrow = h_x_last.data() + (size_t) col * (size_t) in;
                for (int r = 0; r < out; ++r) {
                    const float val = gpu_mm[(size_t) col * (size_t) out + (size_t) r];
                    REQUIRE(std::isfinite(val));
                    const float * wu = w_up_f32.data() + ((size_t) e * (size_t) out + (size_t) r) * (size_t) in;
                    float ref = 0.0f;
                    for (int c = 0; c < in; ++c) ref += xrow[c] * wu[c];
                    max_mm_err = std::max(max_mm_err, std::fabs(val - ref));
                }
            }
            ggml_backend_buffer_free(cbuf);
            ggml_free(gctx);
        }
        const size_t mm_launches = ggml_backend_cuda_get_lutvq_mm_launch_count() - mm_before;
        std::printf("  [Direct rotated-X MUL_MAT all 9 modes] launches=%zu max_err=%.6g\n", mm_launches, max_mm_err);
        REQUIRE(mm_launches == (size_t) E);
        REQUIRE(max_mm_err <= 2e-2f);
    }

    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_gate->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
}

// Regression tests for:
//   - P0 #2 & #3: mixed dense (Q8_0 MMVQ populating luce_q8_memo) + LUT-VQ graph
//     under concurrent capture/replacement invalidation (ensures clean eager restart
//     with full memo reset and zero capture/quiesce races).
//   - P1 #8: adversarial finite F32 input `x[i] = 4096 * signs[i]` whose exact Q256
//     rotated coordinate is 65536 (exceeding binary16 max 65504) with zero weights
//     must produce exact 0.0f and zero NaNs on both rotated-X MUL_MAT and WMMA prefill.
TEST_CASE(LuceLutVqGpuFixture, mixed_q8_memo_invalidation_and_fp16_rotation_clamp) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    const int E = 9, out = 256, in = 512, n_sg = in / 256;
    SyntheticLutVqTensor w_up_v1, w_up_v2, w_zero;
    w_up_v1.n_experts = E; w_up_v1.out = out; w_up_v1.in = in; w_up_v1.build(1401, 0, 2026);
    w_up_v2.n_experts = E; w_up_v2.out = out; w_up_v2.in = in; w_up_v2.build(1402, 5, 2026);
    w_up_v2.scales_f16 = w_up_v1.scales_f16;
    w_zero.n_experts  = E; w_zero.out  = out; w_zero.in  = in; w_zero.build(1403, 1, 2026);
    std::fill(w_zero.scales_f16.begin(), w_zero.scales_f16.end(), (uint16_t) 0);

    ggml_init_params gp{ /*mem_size=*/ 32 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_zero = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_q8a  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, in, out);
    ggml_tensor * t_q8b  = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, in, out);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);

    // Populate deterministic Q8_0 dense weights (two projections sharing one F32 input
    // so MMVQ populates and reuses `cuda_ctx->luce_q8_memo` during capture).
    std::mt19937 rng(7331);
    std::uniform_real_distribution<float> wdist(-0.25f, 0.25f);
    std::vector<float> h_qa_f32((size_t) out * (size_t) in);
    std::vector<float> h_qb_f32((size_t) out * (size_t) in);
    for (auto & v : h_qa_f32) v = wdist(rng);
    for (auto & v : h_qb_f32) v = wdist(rng);
    std::vector<uint8_t> h_qa_q8(ggml_nbytes(t_q8a));
    std::vector<uint8_t> h_qb_q8(ggml_nbytes(t_q8b));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_qa_f32.data(), h_qa_q8.data(), 0, out, in, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, h_qb_f32.data(), h_qb_q8.data(), 0, out, in, nullptr);

    ggml_backend_tensor_set(t_q8a,  h_qa_q8.data(),            0, ggml_nbytes(t_q8a));
    ggml_backend_tensor_set(t_q8b,  h_qb_q8.data(),            0, ggml_nbytes(t_q8b));
    ggml_backend_tensor_set(t_up,   w_up_v1.scales_f16.data(), 0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_zero, w_zero.scales_f16.data(),  0, ggml_nbytes(t_zero));
    REQUIRE(w_up_v1.register_on(0, t_up));
    REQUIRE(w_zero.register_on(0, t_zero));

    // 1. Mixed Q8_0 MMVQ (luce_q8_memo) + LUT-VQ graph:
    //    1a. DETERMINISTIC post-capture / pre-launch invalidation with CHANGED input h_x_b:
    //        warms up on h_x_a, updates x_2d to h_x_b, captures (populating luce_q8_memo
    //        inside capture), fires one-shot pre-launch hook to replace t_up with w_up_v2
    //        BEFORE cudaGraphLaunch, and asserts retry_count increments and BOTH dense Q8_0
    //        (recomputed on h_x_b!) and LUT-VQ v2 outputs match exactly!
    //    1b. Concurrent background replacement stress.
    {
        const int n_tokens = 2, k_used = 4;
        std::vector<float> h_x_a((size_t) n_tokens * (size_t) in);
        std::vector<float> h_x_b((size_t) n_tokens * (size_t) in);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        for (auto & v : h_x_a) v = xdist(rng);
        for (auto & v : h_x_b) v = xdist(rng) * 1.75f + 0.35f;  // deliberately distinct from h_x_a!
        std::vector<int32_t> h_ids = {0, 2, 4, 6, 1, 3, 5, 7};

        auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
            float m = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                    return std::numeric_limits<float>::infinity();
                }
                m = std::max(m, std::fabs(a[i] - b[i]));
            }
            return m;
        };

        // Compute golden references for h_x_a and h_x_b using a separate throwaway graph.
        std::vector<float> ref_qsum_a((size_t) out * (size_t) n_tokens);
        std::vector<float> ref_qsum_b(ref_qsum_a.size());
        std::vector<float> ref_v1_a((size_t) out * (size_t) k_used * (size_t) n_tokens);
        std::vector<float> ref_v2_a(ref_v1_a.size());
        std::vector<float> ref_v2_b(ref_v1_a.size());
        {
            ggml_context * rctx = ggml_init(gp);
            ggml_tensor * rx2   = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, in, n_tokens);
            ggml_tensor * rx3   = ggml_reshape_3d(rctx, rx2, in, 1, n_tokens);
            ggml_tensor * rids  = ggml_new_tensor_2d(rctx, GGML_TYPE_I32, k_used, n_tokens);
            ggml_tensor * rqa   = ggml_mul_mat(rctx, t_q8a, rx2);
            ggml_tensor * rqb   = ggml_mul_mat(rctx, t_q8b, rx2);
            ggml_tensor * rqsum = ggml_add(rctx, rqa, rqb);
            ggml_tensor * rup   = ggml_mul_mat_id(rctx, t_up, rx3, rids);
            ggml_cgraph * rgf   = ggml_new_graph(rctx);
            ggml_build_forward_expand(rgf, rqsum);
            ggml_build_forward_expand(rgf, rup);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, backend);
            ggml_backend_tensor_set(rids, h_ids.data(), 0, ggml_nbytes(rids));

            ggml_backend_tensor_set(rx2, h_x_a.data(), 0, ggml_nbytes(rx2));
            REQUIRE(w_up_v1.register_on(0, t_up));
            REQUIRE(ggml_backend_graph_compute(backend, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(rqsum, ref_qsum_a.data(), 0, ggml_nbytes(rqsum));
            ggml_backend_tensor_get(rup,   ref_v1_a.data(),   0, ggml_nbytes(rup));

            REQUIRE(w_up_v2.register_on(0, t_up));
            REQUIRE(ggml_backend_graph_compute(backend, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(rup,   ref_v2_a.data(),   0, ggml_nbytes(rup));

            ggml_backend_tensor_set(rx2, h_x_b.data(), 0, ggml_nbytes(rx2));
            REQUIRE(ggml_backend_graph_compute(backend, rgf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(rqsum, ref_qsum_b.data(), 0, ggml_nbytes(rqsum));
            ggml_backend_tensor_get(rup,   ref_v2_b.data(),   0, ggml_nbytes(rup));

            // Confirm h_x_a and h_x_b produce substantially different Q8_0 outputs!
            REQUIRE(max_diff(ref_qsum_a, ref_qsum_b) > 0.5f);

            REQUIRE(w_up_v1.register_on(0, t_up));
            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);
        }

        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x_2d  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, in, n_tokens);
        ggml_tensor * x_3d  = ggml_reshape_3d(gctx, x_2d, in, 1, n_tokens);
        ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
        ggml_tensor * qa_o  = ggml_mul_mat(gctx, t_q8a, x_2d);
        ggml_tensor * qb_o  = ggml_mul_mat(gctx, t_q8b, x_2d);
        ggml_tensor * q_sum = ggml_add(gctx, qa_o, qb_o);
        ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_3d, ids_t);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, q_sum);
        ggml_build_forward_expand(gf, up_o);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        ggml_backend_tensor_set(x_2d,  h_x_a.data(), 0, ggml_nbytes(x_2d));
        ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

        // 1a. Deterministic post-capture invalidation with changed activation h_x_b!
        // Step 1: warmup eager run on h_x_a.
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        // Step 2: overwrite x_2d with h_x_b and arm one-shot hook right after capture
        // and before generation validation -> forces eager retry (attempt=1) with full memo reset!
        ggml_backend_tensor_set(x_2d, h_x_b.data(), 0, ggml_nbytes(x_2d));
        struct HookPayload {
            const SyntheticLutVqTensor * w;
            ggml_tensor * t;
            bool ran = false;
            bool ok  = false;
        } payload{ &w_up_v2, t_up, false, false };
        auto hook_fn = [](void * p) {
            auto * hp = static_cast<HookPayload *>(p);
            hp->ran = true;
            hp->ok  = hp->w->register_on(0, hp->t);
        };
        const size_t retries_before = ggml_backend_cuda_get_lutvq_graph_retry_count();
        if (test_expects_gpu_graphs(0)) {
            ggml_backend_cuda_set_lutvq_pre_launch_test_hook(hook_fn, &payload);
        } else {
            REQUIRE(w_up_v2.register_on(0, t_up));
        }
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_cuda_set_lutvq_pre_launch_test_hook(nullptr, nullptr);

        std::vector<float> got_qsum(ref_qsum_a.size()), got_up(ref_v1_a.size());
        ggml_backend_tensor_get(q_sum, got_qsum.data(), 0, ggml_nbytes(q_sum));
        ggml_backend_tensor_get(up_o,  got_up.data(),   0, ggml_nbytes(up_o));
        if (test_expects_gpu_graphs(0)) {
            REQUIRE(payload.ran);
            REQUIRE(payload.ok);
            REQUIRE(ggml_backend_cuda_get_lutvq_graph_retry_count() == retries_before + 1);
        }
        const float det_dq = max_diff(got_qsum, ref_qsum_b);
        const float det_du = max_diff(got_up,   ref_v2_b);
        REQUIRE(det_dq <= 1e-4f);
        REQUIRE(det_du <= 1e-5f);
        std::printf("  [Deterministic post-capture Q8_0 memo retry on changed input] dq=%.6g du=%.6g retries=%zu PASS\n",
                    det_dq, det_du, ggml_backend_cuda_get_lutvq_graph_retry_count() - retries_before);

        // 1b. Concurrent background replacement stress on h_x_a.
        ggml_backend_tensor_set(x_2d, h_x_a.data(), 0, ggml_nbytes(x_2d));
        REQUIRE(w_up_v1.register_on(0, t_up));

        std::atomic<bool> stop{false};
        std::atomic<bool> writer_ok{true};
        std::atomic<int>  swaps{0};
        std::thread writer([&]() {
            int it = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const SyntheticLutVqTensor & cur = (it & 1) ? w_up_v2 : w_up_v1;
                if (!cur.register_on(0, t_up)) {
                    writer_ok.store(false, std::memory_order_relaxed);
                    break;
                }
                swaps.fetch_add(1, std::memory_order_relaxed);
                ++it;
            }
        });
        ScopedThreadJoiner writer_guard{ &stop, &writer };

        float worst_qsum = 0.0f, worst_up = 0.0f;
        for (int step = 0; step < 80; ++step) {
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(q_sum, got_qsum.data(), 0, ggml_nbytes(q_sum));
            ggml_backend_tensor_get(up_o,  got_up.data(),   0, ggml_nbytes(up_o));
            const float dq = max_diff(got_qsum, ref_qsum_a);
            const float du = std::min(max_diff(got_up, ref_v1_a), max_diff(got_up, ref_v2_a));
            worst_qsum = std::max(worst_qsum, dq);
            worst_up   = std::max(worst_up,   du);
            REQUIRE(dq <= 1e-4f);
            REQUIRE(du <= 1e-5f);
        }

        stop.store(true, std::memory_order_relaxed);
        writer.join();
        REQUIRE(writer_ok.load());
        REQUIRE(swaps.load() > 0);
        std::printf("  [Mixed Q8_0 memo + LUT-VQ concurrent invalidation: %d swaps] worst_q8=%.6g worst_lutvq=%.6g PASS\n",
                    swaps.load(), worst_qsum, worst_up);

        ggml_backend_buffer_free(cbuf);
        ggml_free(gctx);
    }

    // 2. Adversarial finite inputs against zero-scale LUT-VQ weights:
    //    - 4096 * signs (rotated coord = 65536 > FP16 max 65504)
    //    - 2^121 * signs (unscaled intermediate FWHT sum = 2^128 -> would overflow F32 without pre-scaling!)
    //    - FLT_MAX * signs (maximum finite IEEE-754 float)
    //    ALL three MUST yield exact 0.0f and zero NaNs on BOTH WMMA prefill and direct rotated-X MUL_MAT!
    {
        const int n_tokens = 32, k_used = 4;
        const float adv_scales[3] = { 4096.0f, std::ldexp(1.0f, 121), FLT_MAX };
        std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used, 0);

        for (float mag : adv_scales) {
            std::vector<float> h_x_adv((size_t) n_tokens * (size_t) in);
            for (int t = 0; t < n_tokens; ++t) {
                for (int sg = 0; sg < n_sg; ++sg) {
                    for (int i = 0; i < 256; ++i) {
                        h_x_adv[(size_t) t * (size_t) in + (size_t) sg * 256u + (size_t) i] =
                            mag * (float) w_zero.signs[i];
                    }
                }
            }

            // 2a. WMMA / prefill MUL_MAT_ID
            {
                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
                ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
                ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_zero, x_t, ids_t);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, up_o);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_t,   h_x_adv.data(), 0, ggml_nbytes(x_t));
                ggml_backend_tensor_set(ids_t, h_ids.data(),   0, ggml_nbytes(ids_t));
                const size_t wmma_before = ggml_backend_cuda_get_lutvq_wmma_launch_count();
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                if (device_expects_lutvq_wmma(0)) {
                    REQUIRE(ggml_backend_cuda_get_lutvq_wmma_launch_count() == wmma_before + 1);
                }
                std::vector<float> got((size_t) out * (size_t) k_used * (size_t) n_tokens);
                ggml_backend_tensor_get(up_o, got.data(), 0, ggml_nbytes(up_o));
                for (float v : got) {
                    REQUIRE(std::isfinite(v));
                    REQUIRE(v == 0.0f);
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }

            // 2b. Direct rotated-X MUL_MAT
            {
                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * slice = ggml_view_2d(gctx, t_zero, in, out, t_zero->nb[1], 0);
                ggml_tensor * sx    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, in, 4);
                ggml_tensor * mm_o  = ggml_mul_mat(gctx, slice, sx);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, mm_o);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(sx, h_x_adv.data(), 0, ggml_nbytes(sx));
                const size_t mm_before = ggml_backend_cuda_get_lutvq_mm_launch_count();
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                REQUIRE(ggml_backend_cuda_get_lutvq_mm_launch_count() == mm_before + 1);
                std::vector<float> got((size_t) out * 4u);
                ggml_backend_tensor_get(mm_o, got.data(), 0, ggml_nbytes(mm_o));
                for (float v : got) {
                    REQUIRE(std::isfinite(v));
                    REQUIRE(v == 0.0f);
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }
        }
        std::printf("  [Adversarial finite FWHT (4096, 2^121, FLT_MAX)*signs (WMMA + MUL_MAT)] zero NaNs, exact 0.0f PASS\n");
    }

    // 3. Asynchronous borrowed device-buffer lifecycle (`register_device` + async submits +
    //    `cudaEventQuery` immediately after `unregister` + immediate `cudaFree` + numeric check):
    //    Proves `unregister` genuinely synchronizes queued async GPU work before returning.
    {
        void * d_codes = nullptr, * d_descs = nullptr;
        int8_t * d_lut8 = nullptr, * d_lut4 = nullptr, * d_lut2 = nullptr, * d_signs = nullptr;
        REQUIRE(cudaMalloc(&d_codes, w_up_v1.codes_slab.size()) == cudaSuccess);
        REQUIRE(cudaMalloc(&d_descs, w_up_v1.descs.size() * sizeof(luce_lutvq_expert_desc)) == cudaSuccess);
        REQUIRE(cudaMalloc(&d_lut8,  w_up_v1.lut_d8.size()) == cudaSuccess);
        REQUIRE(cudaMalloc(&d_lut4,  w_up_v1.lut_d4.size()) == cudaSuccess);
        REQUIRE(cudaMalloc(&d_lut2,  w_up_v1.lut_d2.size()) == cudaSuccess);
        REQUIRE(cudaMalloc(&d_signs, sizeof(w_up_v1.signs)) == cudaSuccess);
        REQUIRE(cudaMemcpy(d_codes, w_up_v1.codes_slab.data(), w_up_v1.codes_slab.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(d_descs, w_up_v1.descs.data(), w_up_v1.descs.size() * sizeof(luce_lutvq_expert_desc), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(d_lut8,  w_up_v1.lut_d8.data(), w_up_v1.lut_d8.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(d_lut4,  w_up_v1.lut_d4.data(), w_up_v1.lut_d4.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(d_lut2,  w_up_v1.lut_d2.data(), w_up_v1.lut_d2.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(d_signs, w_up_v1.signs, sizeof(w_up_v1.signs), cudaMemcpyHostToDevice) == cudaSuccess);

        ggml_context * dctx = ggml_init(gp);
        ggml_tensor * t_dev = ggml_new_tensor_3d(dctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
        ggml_tensor * x_t   = ggml_new_tensor_3d(dctx, GGML_TYPE_F32, in, 1, 2);
        ggml_tensor * ids_t = ggml_new_tensor_2d(dctx, GGML_TYPE_I32, 4, 2);
        ggml_tensor * out_t = ggml_mul_mat_id(dctx, t_dev, x_t, ids_t);
        ggml_cgraph * gf = ggml_new_graph(dctx);
        ggml_build_forward_expand(gf, out_t);
        ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors(dctx, backend);
        ggml_backend_tensor_set(t_dev, w_up_v1.scales_f16.data(), 0, ggml_nbytes(t_dev));
        std::vector<float> hx((size_t) 2 * (size_t) in);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        for (auto & v : hx) v = xdist(rng);
        std::vector<int32_t> hids = {0, 1, 2, 3, 4, 5, 6, 7};
        ggml_backend_tensor_set(x_t, hx.data(), 0, ggml_nbytes(x_t));
        ggml_backend_tensor_set(ids_t, hids.data(), 0, ggml_nbytes(ids_t));

        REQUIRE(ggml_cuda_lutvq_register_device(
                0, t_dev->data, t_dev->nb[2], E, out, in,
                d_codes, w_up_v1.codes_slab.size(),
                d_descs, w_up_v1.descs.data(),
                d_lut8, w_up_v1.lut_d8.size(),
                d_lut4, w_up_v1.lut_d4.size(),
                d_lut2, w_up_v1.lut_d2.size(),
                d_signs, w_up_v1.signs, sizeof(w_up_v1.signs)));

        // Submit asynchronous graph computes (NO caller-side sync!) and record a stream event.
        for (int step = 0; step < 8; ++step) {
            REQUIRE(ggml_backend_graph_compute_async(backend, gf) == GGML_STATUS_SUCCESS);
        }
        cudaEvent_t done_ev = nullptr;
        REQUIRE(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming) == cudaSuccess);
        cudaStream_t be_stream = reinterpret_cast<cudaStream_t>(ggml_backend_cuda_get_stream(backend));
        REQUIRE(be_stream != nullptr);
        REQUIRE(cudaEventRecord(done_ev, be_stream) == cudaSuccess);

        // Unregister MUST synchronize device so queued async work is COMPLETE on return!
        ggml_cuda_lutvq_unregister(t_dev->data);
        REQUIRE(lutvq_event_query(done_ev) == cudaSuccess);
        REQUIRE(cudaEventDestroy(done_ev) == cudaSuccess);
        REQUIRE(cudaFree(d_codes) == cudaSuccess);
        REQUIRE(cudaFree(d_descs) == cudaSuccess);
        REQUIRE(cudaFree(d_lut8)  == cudaSuccess);
        REQUIRE(cudaFree(d_lut4)  == cudaSuccess);
        REQUIRE(cudaFree(d_lut2)  == cudaSuccess);
        REQUIRE(cudaFree(d_signs) == cudaSuccess);

        // Verify exact ROT Q8 numeric accuracy of the asynchronously computed output!
        std::vector<float> got((size_t) out * 8u);
        ggml_backend_tensor_get(out_t, got.data(), 0, ggml_nbytes(out_t));
        std::vector<int8_t> x_q8((size_t) in);
        std::vector<float> ax_s((size_t) n_sg);
        float max_dev_err = 0.0f;
        for (int t = 0; t < 2; ++t) {
            luce::lutvq::rot_q8_quantize_host(
                    hx.data() + (size_t) t * (size_t) in, w_up_v1.signs, n_sg, x_q8.data(), ax_s.data());
            for (int s = 0; s < 4; ++s) {
                const int32_t eid = hids[(size_t) t * 4u + (size_t) s];
                for (int r = 0; r < out; ++r) {
                    const size_t oidx = ((size_t) t * 4u + (size_t) s) * (size_t) out + (size_t) r;
                    REQUIRE(std::isfinite(got[oidx]));
                    const float ref = w_up_v1.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    max_dev_err = std::max(max_dev_err, std::fabs(got[oidx] - ref));
                }
            }
        }
        REQUIRE(max_dev_err <= 1e-5f);

        ggml_backend_buffer_free(dbuf);
        ggml_free(dctx);
        std::printf("  [Async borrowed register_device + unregister event-query completion] max_err=%.6g PASS\n", max_dev_err);
    }

    // 4. Two-backend capture + LUT-VQ registry quiescence regression (runs on BOTH 1-GPU
    //    and 2-GPU systems; on dual-GPU HIP additionally exercises deferred copy tails):
    //    Because deferred HIP copy-tail graphs close their capture immediately with a
    //    patchable empty tail, backend A never holds lock_counter across graph_compute return,
    //    so a concurrent LUT-VQ registration completes cleanly even while A's tail is deferred
    //    and before A submits any further operation!
    if (test_expects_gpu_graphs(0)) {
        const int dev_b = (ggml_backend_cuda_get_device_count() >= 2) ? 1 : 0;
        ggml_backend_t be_a = ggml_backend_cuda_init(0);
        ggml_backend_t be_b = ggml_backend_cuda_init(dev_b);
        REQUIRE(be_a != nullptr);
        REQUIRE(be_b != nullptr);
#if defined(GGML_USE_HIP)
        const bool test_copy_tail = (dev_b != 0);
        if (test_copy_tail) {
            ggml_backend_cuda_set_copy_tail(be_a, true);
        }
#endif

        ggml_context * actx = ggml_init(gp);
        ggml_tensor * ax = ggml_new_tensor_2d(actx, GGML_TYPE_F32, 64, 4);
        ggml_tensor * ay = ggml_scale(actx, ax, 2.0f);
        ggml_cgraph * gfa = ggml_new_graph(actx);
        ggml_build_forward_expand(gfa, ay);
        ggml_backend_buffer_t abuf = ggml_backend_alloc_ctx_tensors(actx, be_a);

        ggml_context * bctx = ggml_init(gp);
        ggml_tensor * bx = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 64, 4);
        ggml_tensor * by = ggml_scale(bctx, bx, 3.0f);
        ggml_cgraph * gfb = ggml_new_graph(bctx);
        ggml_build_forward_expand(gfb, by);
        ggml_backend_buffer_t bbuf = ggml_backend_alloc_ctx_tensors(bctx, be_b);

        ggml_context * bctx2 = ggml_init(gp);
        ggml_tensor * bx2 = ggml_new_tensor_2d(bctx2, GGML_TYPE_F32, 64, 4);
        ggml_tensor * by2 = ggml_scale(bctx2, bx2, 4.0f);
        ggml_cgraph * gfb2 = ggml_new_graph(bctx2);
        ggml_build_forward_expand(gfb2, by2);
        ggml_backend_buffer_t bbuf2 = ggml_backend_alloc_ctx_tensors(bctx2, be_b);

        std::vector<float> v_in_1(256, 1.5f);
        std::vector<float> v_in_2(256, 2.5f);
        ggml_backend_tensor_set(ax,  v_in_1.data(), 0, ggml_nbytes(ax));
        ggml_backend_tensor_set(bx,  v_in_1.data(), 0, ggml_nbytes(bx));
        ggml_backend_tensor_set(bx2, v_in_1.data(), 0, ggml_nbytes(bx2));

#if defined(GGML_USE_HIP)
        const size_t tails_before = ggml_backend_cuda_get_copy_tail_count();
#endif
        for (int s = 0; s < 2; ++s) {
            REQUIRE(ggml_backend_graph_compute_async(be_a, gfa) == GGML_STATUS_SUCCESS);
            if (dev_b != 0) {
                ggml_backend_tensor_copy_async(be_a, be_b, ay, bx);
            }
            REQUIRE(ggml_backend_graph_compute(be_b, gfb) == GGML_STATUS_SUCCESS);
        }
        // Warm up gfb2 on v_in_1 (= 6.0f), then change input to v_in_2 (= 10.0f) for capture step!
        REQUIRE(ggml_backend_graph_compute(be_b, gfb2) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(bx2, v_in_2.data(), 0, ggml_nbytes(bx2));

        // Submit gfa asynchronously (deferred tail active on dual-GPU HIP), then wait for
        // a background LUT-VQ registration to COMPLETE BEFORE be_a submits anything else!
        // (Proves P1 #1: Thread A waiting on writer Thread B while A's tail is deferred CANNOT deadlock!)
        REQUIRE(ggml_backend_graph_compute_async(be_a, gfa) == GGML_STATUS_SUCCESS);

        std::atomic<bool> writer_ok{false};
        std::thread writer([&]() {
            writer_ok.store(w_up_v2.register_on(0, t_up), std::memory_order_release);
        });
        {
            ScopedThreadJoiner wg{ nullptr, &writer };
            writer.join();
        }
        REQUIRE(writer_ok.load(std::memory_order_acquire));

        // Now capture gfb2 on be_b with changed input v_in_2 (must compute 10.0f, not warmup 6.0f),
        // and realize be_a's deferred copy tail cleanly!
        REQUIRE(ggml_backend_graph_compute(be_b, gfb2) == GGML_STATUS_SUCCESS);
        if (dev_b != 0) {
            ggml_backend_tensor_copy_async(be_a, be_b, ay, bx);
            REQUIRE(ggml_backend_graph_compute(be_b, gfb) == GGML_STATUS_SUCCESS);
        } else {
            ggml_backend_synchronize(be_a);
        }

        std::vector<float> out_b2(256), out_b(256);
        ggml_backend_tensor_get(by2, out_b2.data(), 0, ggml_nbytes(by2));
        for (float v : out_b2) REQUIRE(std::fabs(v - 10.0f) <= 1e-5f);
        if (dev_b != 0) {
            ggml_backend_tensor_get(by, out_b.data(), 0, ggml_nbytes(by));
            for (float v : out_b) REQUIRE(std::fabs(v - 9.0f) <= 1e-5f);
#if defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_PEER_COPY)
            const auto explicitly_off = [](const char * v) {
                return v != nullptr && v[0] != '\0' && !ds4_env_value_enabled(v);
            };
            const char * batch_env = std::getenv("GGML_BATCH_PEER_COPIES");
            if (batch_env == nullptr || *batch_env == '\0') {
                batch_env = std::getenv("GGML_CUDA_BATCH_PEER_COPIES");
            }
            const bool copy_tail_disabled =
                explicitly_off(std::getenv("GGML_CUDA_PEER_COPY_KERNEL")) ||
                explicitly_off(batch_env);
            if (!copy_tail_disabled) {
                REQUIRE(ggml_backend_cuda_get_copy_tail_count() > tails_before);
            }
#endif
        }

        ggml_backend_buffer_free(bbuf2);
        ggml_free(bctx2);
        ggml_backend_buffer_free(bbuf);
        ggml_free(bctx);
        ggml_backend_buffer_free(abuf);
        ggml_free(actx);
        ggml_backend_free(be_b);
        ggml_backend_free(be_a);
        std::printf("  [Two-backend deferred tail + capture-quiesce regression (dev_b=%d)] PASS\n", dev_b);
    }

    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_zero->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
}

TEST_CASE(LuceLutVqGpuFixture, overflow_nonfinite_wmma_boundaries_ne11_tails_and_side_event) {
    ggml_backend_t backend = acquire_gpu_backend_or_skip(0);
    if (!backend) return;

    ggml_init_params gp{ /*mem_size=*/ 32 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    const bool expect_wmma = device_expects_lutvq_wmma(0);

    // 1. M1 supergroup cancellation regression (+65532 + -65532 == 0.0f, never NaN)
    //    across direct decode (T=1), grouped verify (T=5), WMMA BN=16 (T=32), WMMA BN=32 (T=64).
    {
        SyntheticLutVqTensor w_cancel;
        w_cancel.n_experts = 9; w_cancel.out = 128; w_cancel.in = 512;
        w_cancel.build(2001, 0, 2026);
        w_cancel.signs[1] = w_cancel.signs[0];
        // Configure expert 0 (mode=0): codes=0, sg0 LUT=+64, sg1 LUT=-64, scales=8.0f.
        const uint16_t s8 = luce::lutvq::f32_to_fp16_bits(8.0f);
        std::fill(w_cancel.scales_f16.begin(), w_cancel.scales_f16.begin() + 128u * 2u, s8);
        std::fill(w_cancel.codes_slab.begin(), w_cancel.codes_slab.begin() + w_cancel.descs[0].codes_bytes, (uint8_t) 0);
        std::fill(w_cancel.lut_d8.begin(), w_cancel.lut_d8.begin() + LUCE_LUTVQ_LUT_SIZE * 8u, (int8_t) 64);
        std::fill(w_cancel.lut_d8.begin() + LUCE_LUTVQ_LUT_SIZE * 8u, w_cancel.lut_d8.end(), (int8_t) -64);

        ggml_context * wctx = ggml_init(gp);
        ggml_tensor * t_w = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, 512, 128, 9);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        ggml_backend_tensor_set(t_w, w_cancel.scales_f16.data(), 0, ggml_nbytes(t_w));
        REQUIRE(w_cancel.register_on(0, t_w));

        for (int n_tokens : {1, 5, 32, 64}) {
            const int k_used = 4;
            std::vector<float> h_x((size_t) n_tokens * 512u);
            for (int t = 0; t < n_tokens; ++t) {
                for (int sg = 0; sg < 2; ++sg) {
                    for (int i = 0; i < 256; ++i) {
                        h_x[(size_t) t * 512u + (size_t) sg * 256u + (size_t) i] = 2048.0f * (float) w_cancel.signs[i];
                    }
                }
            }
            std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used, 0);

            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 512, 1, n_tokens);
            ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
            ggml_tensor * out_t = ggml_mul_mat_id(gctx, t_w, x_t, ids_t);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, out_t);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
            ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
            ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));
            REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> got((size_t) 128u * (size_t) k_used * (size_t) n_tokens);
            ggml_backend_tensor_get(out_t, got.data(), 0, ggml_nbytes(out_t));
            for (float v : got) {
                REQUIRE(std::isfinite(v));
                REQUIRE(v == 0.0f);
            }
            ggml_backend_buffer_free(cbuf);
            ggml_free(gctx);
        }

        // 2. M3 CPU/GPU ROT Q8 + TW=8 parity for extreme finite & non-finite inputs across T=1, 5, 32.
        {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (int n_tokens : {1, 5, 32}) {
                const int k_used = 2;
                std::vector<float> h_x((size_t) n_tokens * 512u, 0.0f);
                for (int t = 0; t < n_tokens; ++t) {
                    float * row = h_x.data() + (size_t) t * 512u;
                    const int pat = t % 6;
                    if (pat == 0) {
                        for (int i = 0; i < 256; ++i) { row[i] = 1.0e7f * (float) w_cancel.signs[i]; row[256 + i] = 0.0f; }
                    } else if (pat == 1) {
                        for (int i = 0; i < 256; ++i) { row[i] = FLT_MAX * (float) w_cancel.signs[i]; row[256 + i] = 0.0f; }
                    } else if (pat == 2) {
                        row[0] = nan;
                    } else if (pat == 3) {
                        row[0] = inf;
                    } else if (pat == 4) {
                        row[0] = -inf;
                    } else {
                        row[0] = inf; row[1] = -inf;
                    }
                }
                std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
                for (int t = 0; t < n_tokens; ++t) {
                    h_ids[(size_t) t * 2u + 0u] = 1;
                    h_ids[(size_t) t * 2u + 1u] = 4;
                }
                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 512, 1, n_tokens);
                ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
                ggml_tensor * out_t = ggml_mul_mat_id(gctx, t_w, x_t, ids_t);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, out_t);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
                ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> got((size_t) 128u * (size_t) k_used * (size_t) n_tokens);
                ggml_backend_tensor_get(out_t, got.data(), 0, ggml_nbytes(out_t));

                std::vector<int8_t> x_q8(512);
                std::vector<float> ax_s(2);
                for (int t = 0; t < n_tokens; ++t) {
                    luce::lutvq::rot_q8_quantize_host(
                            h_x.data() + (size_t) t * 512u, w_cancel.signs, 2, x_q8.data(), ax_s.data());
                    for (int s = 0; s < k_used; ++s) {
                        const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                        for (int r = 0; r < 128; r += 7) {
                            const float ref = w_cancel.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                            const float val = got[((size_t) t * (size_t) k_used + (size_t) s) * 128u + (size_t) r];
                            if (std::isnan(ref)) {
                                REQUIRE(std::isnan(val));
                            } else if (std::isinf(ref)) {
                                REQUIRE(std::isinf(val));
                                REQUIRE(std::signbit(val) == std::signbit(ref));
                            } else {
                                REQUIRE(std::isfinite(val));
                                REQUIRE(val == ref);
                            }
                        }
                    }
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }
        }

        // 3. m2 exact BN boundary tests (E=9, k_used=4):
        //    mean_routes = 19 (T=44) -> BN=16, 20 (T=45) -> BN=32, 47 (T=107) -> BN=32, 48 (T=108) -> BN=64
        //    plus T=31 -> LDS (0 WMMA launches) vs T=32 -> BN=16 WMMA!
        {
            struct BoundaryCase { int n_tokens; int expect_bn; };
            const BoundaryCase cases[] = {
                { 31,  0 },
                { 32, 16 },
                { 44, 16 },
                { 45, 32 },
                { 107, 32 },
                { 108, 64 },
            };
            std::mt19937 rng(3003);
            std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
            for (const auto & bc : cases) {
                const int k_used = 4;
                std::vector<float> h_x((size_t) bc.n_tokens * 512u);
                for (auto & v : h_x) v = xdist(rng);
                std::vector<int32_t> h_ids((size_t) bc.n_tokens * (size_t) k_used);
                for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = (int32_t) (i % 9u);

                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 512, 1, bc.n_tokens);
                ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, bc.n_tokens);
                ggml_tensor * out_t = ggml_mul_mat_id(gctx, t_w, x_t, ids_t);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, out_t);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
                ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

                const size_t w0  = ggml_backend_cuda_get_lutvq_wmma_launch_count();
                const size_t b16 = ggml_backend_cuda_get_lutvq_wmma_bn16_launch_count();
                const size_t b32 = ggml_backend_cuda_get_lutvq_wmma_bn32_launch_count();
                const size_t b64 = ggml_backend_cuda_get_lutvq_wmma_bn64_launch_count();
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                const size_t dw  = ggml_backend_cuda_get_lutvq_wmma_launch_count() - w0;
                const size_t d16 = ggml_backend_cuda_get_lutvq_wmma_bn16_launch_count() - b16;
                const size_t d32 = ggml_backend_cuda_get_lutvq_wmma_bn32_launch_count() - b32;
                const size_t d64 = ggml_backend_cuda_get_lutvq_wmma_bn64_launch_count() - b64;
                if (expect_wmma && bc.expect_bn > 0) {
                    REQUIRE(dw == 1u);
                    REQUIRE(d16 == (bc.expect_bn == 16 ? 1u : 0u));
                    REQUIRE(d32 == (bc.expect_bn == 32 ? 1u : 0u));
                    REQUIRE(d64 == (bc.expect_bn == 64 ? 1u : 0u));
                } else {
                    REQUIRE(dw == 0u);
                    REQUIRE(d16 == 0u && d32 == 0u && d64 == 0u);
                }

                std::vector<float> got((size_t) 128u * (size_t) k_used * (size_t) bc.n_tokens);
                ggml_backend_tensor_get(out_t, got.data(), 0, ggml_nbytes(out_t));
                std::vector<int8_t> x_q8(512);
                std::vector<float> ax_s(2);
                for (int t : { 0, bc.n_tokens / 2, bc.n_tokens - 1 }) {
                    luce::lutvq::rot_q8_quantize_host(
                            h_x.data() + (size_t) t * 512u, w_cancel.signs, 2, x_q8.data(), ax_s.data());
                    for (int s = 0; s < k_used; ++s) {
                        const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                        for (int r = 0; r < 128; r += 11) {
                            const float ref = w_cancel.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                            const float val = got[((size_t) t * (size_t) k_used + (size_t) s) * 128u + (size_t) r];
                            REQUIRE(std::isfinite(ref));
                            REQUIRE(std::isfinite(val));
                            REQUIRE(val == ref);
                        }
                    }
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }
        }

        // 4. m3 adversarial route IDs (all-masked, duplicates, invalid IDs) + padded src1/dst strides
        //    at BOTH T=5 (grouped) and T=32 (WMMA).
        {
            std::mt19937 rng(4004);
            std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
            for (int n_tokens : {5, 32}) {
                const int k_used = 4;
                const int pad_in = 512 + 32;
                const int pad_out = 128 + 16;
                std::vector<float> h_x_pad((size_t) n_tokens * (size_t) pad_in, 77.0f);
                for (int t = 0; t < n_tokens; ++t) {
                    for (int c = 0; c < 512; ++c) {
                        h_x_pad[(size_t) t * (size_t) pad_in + (size_t) c] = xdist(rng);
                    }
                }
                std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used, -1);
                for (int t = 0; t < n_tokens; ++t) {
                    if (t == 0) {
                        // All masked
                        h_ids[0] = -1; h_ids[1] = -1; h_ids[2] = -1; h_ids[3] = -1;
                    } else if (t == 1) {
                        // Duplicate valid expert across all 4 slots
                        h_ids[4] = 2; h_ids[5] = 2; h_ids[6] = 2; h_ids[7] = 2;
                    } else if (t == 2) {
                        // Out-of-range invalid IDs
                        h_ids[8] = -2; h_ids[9] = 9; h_ids[10] = 999; h_ids[11] = INT32_MIN;
                    } else {
                        for (int s = 0; s < k_used; ++s) {
                            h_ids[(size_t) t * (size_t) k_used + (size_t) s] = ((t + s) % 5 == 0) ? -1 : ((t * 3 + s) % 9);
                        }
                    }
                }

                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_base = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, pad_in, 1, n_tokens);
                ggml_tensor * x_view = ggml_view_3d(gctx, x_base, 512, 1, n_tokens,
                                                    x_base->nb[1], x_base->nb[2], 0);
                ggml_tensor * ids_t  = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
                ggml_tensor * out_t  = ggml_mul_mat_id(gctx, t_w, x_view, ids_t);
                // Force padded destination strides nb[1] = pad_out * sizeof(float), nb[2] = k_used * nb[1]
                out_t->nb[1] = (size_t) pad_out * sizeof(float);
                out_t->nb[2] = out_t->nb[1] * (size_t) k_used;
                out_t->nb[3] = out_t->nb[2] * (size_t) n_tokens;

                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, out_t);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_base, h_x_pad.data(), 0, ggml_nbytes(x_base));
                ggml_backend_tensor_set(ids_t,  h_ids.data(),   0, ggml_nbytes(ids_t));
                const float canary = -123.5f;
                const size_t dst_bytes = ggml_nbytes(out_t);
                const size_t dst_nfloats = dst_bytes / sizeof(float);
                std::vector<float> init_dst(dst_nfloats, canary);
                REQUIRE(cudaMemcpy(out_t->data, init_dst.data(), dst_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(backend);

                std::vector<float> got(dst_nfloats);
                REQUIRE(cudaMemcpy(got.data(), out_t->data, dst_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                std::vector<int8_t> x_q8(512);
                std::vector<float> ax_s(2);
                for (int t = 0; t < n_tokens; ++t) {
                    luce::lutvq::rot_q8_quantize_host(
                            h_x_pad.data() + (size_t) t * (size_t) pad_in, w_cancel.signs, 2, x_q8.data(), ax_s.data());
                    for (int s = 0; s < k_used; ++s) {
                        const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                        const size_t col_off = ((size_t) t * (size_t) k_used + (size_t) s) * (size_t) pad_out;
                        const float * col = got.data() + col_off;
                        for (int r = 0; r < 128; ++r) {
                            if (eid < 0 || eid >= 9) {
                                REQUIRE(col[r] == 0.0f && !std::signbit(col[r]));
                            } else {
                                const float ref = w_cancel.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                                REQUIRE(std::isfinite(ref));
                                REQUIRE(col[r] == ref);
                            }
                        }
                        for (int r = 128; r < pad_out && col_off + (size_t) r < dst_nfloats; ++r) {
                            REQUIRE(col[r] == canary);
                        }
                    }
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }
        }

        ggml_cuda_lutvq_unregister(t_w->data);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 5. m3 WMMA ne11=6 down-projection shape (T=32, ne11=6, in=2304, out=256) with distinct per-slot activations!
    {
        SyntheticLutVqTensor w_dn;
        w_dn.n_experts = 9; w_dn.in = 2304; w_dn.out = 256; w_dn.build(5005, 1, 2026);
        ggml_context * wctx = ggml_init(gp);
        ggml_tensor * t_dn = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, 2304, 256, 9);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        ggml_backend_tensor_set(t_dn, w_dn.scales_f16.data(), 0, ggml_nbytes(t_dn));
        REQUIRE(w_dn.register_on(0, t_dn));

        const int n_tokens = 32, k_used = 6;
        std::mt19937 rng(5006);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        std::vector<float> h_mid((size_t) n_tokens * (size_t) k_used * 2304u);
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < k_used; ++s) {
                const float slot_scale = 0.25f * (float) (s + 1);  // distinct scale per slot!
                for (int c = 0; c < 2304; ++c) {
                    h_mid[((size_t) t * (size_t) k_used + (size_t) s) * 2304u + (size_t) c] = xdist(rng) * slot_scale;
                }
            }
        }
        std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
        for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = (i % 19u == 0u) ? -1 : (int32_t) (i % 9u);

        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * mid_t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 2304, k_used, n_tokens);
        ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
        ggml_tensor * out_t = ggml_mul_mat_id(gctx, t_dn, mid_t, ids_t);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out_t);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        ggml_backend_tensor_set(mid_t, h_mid.data(), 0, ggml_nbytes(mid_t));
        ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

        const size_t w0 = ggml_backend_cuda_get_lutvq_wmma_launch_count();
        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        if (expect_wmma) {
            REQUIRE(ggml_backend_cuda_get_lutvq_wmma_launch_count() == w0 + 1);
        }

        std::vector<float> got((size_t) 256u * (size_t) k_used * (size_t) n_tokens);
        ggml_backend_tensor_get(out_t, got.data(), 0, ggml_nbytes(out_t));
        std::vector<int8_t> h_q8(2304);
        std::vector<float> h_axs(9);
        for (int t = 0; t < n_tokens; t += 5) {
            for (int s = 0; s < k_used; ++s) {
                const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                const float * mid_row = h_mid.data() + ((size_t) t * (size_t) k_used + (size_t) s) * 2304u;
                luce::lutvq::rot_q8_quantize_host(mid_row, w_dn.signs, 9, h_q8.data(), h_axs.data());
                for (int r = 0; r < 256; r += 13) {
                    const float val = got[((size_t) t * (size_t) k_used + (size_t) s) * 256u + (size_t) r];
                    if (eid < 0) {
                        REQUIRE(val == 0.0f && !std::signbit(val));
                    } else {
                        const float ref = w_dn.eval_row_ref(eid, r, h_q8.data(), h_axs.data());
                        REQUIRE(std::isfinite(ref));
                        REQUIRE(val == ref);
                    }
                }
            }
        }
        ggml_backend_buffer_free(cbuf);
        ggml_free(gctx);
        ggml_cuda_lutvq_unregister(t_dn->data);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // 6. m3 non-multiple-of-128 output tails (out = 1, 15, 17, 31, 33) + 512 vs 513 pairs transition!
    {
        std::mt19937 rng(6006);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        for (int out_tail : {1, 15, 17, 31, 33}) {
            SyntheticLutVqTensor w_tail;
            w_tail.n_experts = 9; w_tail.in = 256; w_tail.out = out_tail; w_tail.build(6100 + (uint32_t) out_tail, 2, 2026);
            ggml_context * wctx = ggml_init(gp);
            ggml_tensor * t_wt = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, 256, out_tail, 9);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
            ggml_backend_tensor_set(t_wt, w_tail.scales_f16.data(), 0, ggml_nbytes(t_wt));
            REQUIRE(w_tail.register_on(0, t_wt));

            std::vector<std::pair<int, int>> tk_cases = { {1, 4}, {5, 4}, {32, 4} };
            if (out_tail == 33) {
                tk_cases.push_back({128, 4});  // 512 pairs -> grouped LDS
                tk_cases.push_back({171, 3});  // 513 pairs -> direct LDS
            }
            for (const auto & tk : tk_cases) {
                const int n_tokens = tk.first, k_used = tk.second;
                std::vector<float> h_x((size_t) n_tokens * 256u);
                for (auto & v : h_x) v = xdist(rng);
                std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
                for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = (i == h_ids.size() - 1) ? -1 : (int32_t) (i % 9u);

                ggml_context * gctx = ggml_init(gp);
                ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 256, 1, n_tokens);
                ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
                ggml_tensor * out_t = ggml_mul_mat_id(gctx, t_wt, x_t, ids_t);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, out_t);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
                ggml_backend_tensor_set(x_t, h_x.data(), 0, ggml_nbytes(x_t));
                ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

                const size_t w0 = ggml_backend_cuda_get_lutvq_wmma_launch_count();
                REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
                REQUIRE(ggml_backend_cuda_get_lutvq_wmma_launch_count() == w0);  // WMMA declines non-128 out!

                std::vector<float> got((size_t) out_tail * (size_t) k_used * (size_t) n_tokens);
                ggml_backend_tensor_get(out_t, got.data(), 0, ggml_nbytes(out_t));
                std::vector<int8_t> x_q8(256);
                float ax_s = 0.0f;
                for (int t : { 0, n_tokens / 2, n_tokens - 1 }) {
                    luce::lutvq::rot_q8_quantize_host(
                            h_x.data() + (size_t) t * 256u, w_tail.signs, 1, x_q8.data(), &ax_s);
                    for (int s = 0; s < k_used; ++s) {
                        const int32_t eid = h_ids[(size_t) t * (size_t) k_used + (size_t) s];
                        for (int r = 0; r < out_tail; ++r) {
                            const float val = got[((size_t) t * (size_t) k_used + (size_t) s) * (size_t) out_tail + (size_t) r];
                            if (eid < 0) {
                                REQUIRE(val == 0.0f && !std::signbit(val));
                            } else {
                                const float ref = w_tail.eval_row_ref(eid, r, x_q8.data(), &ax_s);
                                REQUIRE(std::isfinite(ref));
                                REQUIRE(val == ref);
                            }
                        }
                    }
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(gctx);
            }

            ggml_cuda_lutvq_unregister(t_wt->data);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }

    // 7. M2 dual-GPU source-only side-copy event pipelining stress (single host owner per backend):
    //    Simulates 2-band pipelined prefill across 2 GPUs with HIP/CUDA graphs enabled:
    //    Primary thread owns be0 (side-copy_event + compute), worker owns be1 (event_wait + compute + nowait).
    if (ggml_backend_cuda_get_device_count() >= 2) {
        ggml_backend_t be0 = ggml_backend_cuda_init(0);
        ggml_backend_t be1 = ggml_backend_cuda_init(1);
        REQUIRE(be0 != nullptr);
        REQUIRE(be1 != nullptr);

        ggml_context * ctx0 = ggml_init(gp);
        ggml_tensor * src0  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 256, 32);
        ggml_tensor * tmp0  = ggml_scale(ctx0, src0, 2.0f);
        ggml_tensor * out0[2] = {
            ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 256, 32),
            ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 256, 32),
        };
        ggml_cgraph * gf0 = ggml_new_graph(ctx0);
        ggml_build_forward_expand(gf0, tmp0);
        ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(ctx0, be0);

        ggml_context * ctx1 = ggml_init(gp);
        ggml_tensor * stage1[2] = {
            ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 256, 32),
            ggml_new_tensor_2d(ctx1, GGML_TYPE_F32, 256, 32),
        };
        ggml_tensor * scaled1[2] = {
            ggml_scale(ctx1, stage1[0], 3.0f),
            ggml_scale(ctx1, stage1[1], 3.0f),
        };
        ggml_cgraph * gf1[2] = { ggml_new_graph(ctx1), ggml_new_graph(ctx1) };
        ggml_build_forward_expand(gf1[0], scaled1[0]);
        ggml_build_forward_expand(gf1[1], scaled1[1]);
        ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(ctx1, be1);

        ggml_backend_event_t in_ev[2] = {
            ggml_backend_event_new(ggml_backend_get_device(be0)),
            ggml_backend_event_new(ggml_backend_get_device(be0)),
        };
        ggml_backend_event_t done_ev[2] = {
            ggml_backend_event_new(ggml_backend_get_device(be1)),
            ggml_backend_event_new(ggml_backend_get_device(be1)),
        };

        if (in_ev[0] && in_ev[1] && done_ev[0] && done_ev[1]) {
            std::shared_future<bool> slot_fut[2];
            float slot_expected[2] = { 0.0f, 0.0f };
            std::vector<float> host_in(256u * 32u), host_out(256u * 32u);

            auto finish_slot = [&](int s) {
                if (!slot_fut[s].valid()) return;
                REQUIRE(slot_fut[s].get());
                slot_fut[s] = {};
                ggml_backend_event_wait(be0, done_ev[s]);
                ggml_backend_tensor_get(out0[s], host_out.data(), 0, ggml_nbytes(out0[s]));
                for (float v : host_out) {
                    REQUIRE(std::fabs(v - slot_expected[s]) <= 1e-4f);
                }
            };

            for (int iter = 0; iter < 16; ++iter) {
                const int s = iter & 1;
                const int other = 1 - s;
                // Join this slot before reusing its staging input/output buffers (matching Ds4PrefillPipeline).
                finish_slot(s);

                const float val = (float) (iter + 1);
                std::fill(host_in.begin(), host_in.end(), val);
                ggml_backend_cuda_join_side_copies(be0);
                ggml_backend_tensor_set(src0, host_in.data(), 0, ggml_nbytes(src0));
                REQUIRE(ggml_backend_graph_compute(be0, gf0) == GGML_STATUS_SUCCESS);

                // Source-only side copy: touches ONLY be0 while slot_fut[other] may own be1!
                const bool copied = ggml_backend_cuda_copy_tensor_async_side_event(
                        be0, be1, tmp0, stage1[s], in_ev[s]);
                REQUIRE(copied);

                std::shared_future<bool> after = slot_fut[other];
                slot_expected[s] = val * 6.0f;
                slot_fut[s] = std::async(std::launch::async, [&, s, after]() {
                    if (after.valid() && !after.get()) return false;
                    ggml_backend_event_wait(be1, in_ev[s]);
                    if (ggml_backend_graph_compute(be1, gf1[s]) != GGML_STATUS_SUCCESS) return false;
                    if (!ggml_backend_cuda_copy_tensor_async_nowait(be1, be0, scaled1[s], out0[s])) return false;
                    ggml_backend_event_record(done_ev[s], be1);
                    ggml_backend_synchronize(be1);
                    return true;
                }).share();
            }
            finish_slot(0);
            finish_slot(1);
            std::printf("  [Dual-GPU source-only side-copy_event pipelining stress (16 bands)] PASS\n");
        }

        for (int i = 0; i < 2; ++i) {
            if (in_ev[i]) ggml_backend_event_free(in_ev[i]);
            if (done_ev[i]) ggml_backend_event_free(done_ev[i]);
        }
        ggml_backend_buffer_free(buf1);
        ggml_free(ctx1);
        ggml_backend_buffer_free(buf0);
        ggml_free(ctx0);
        ggml_backend_free(be1);
        ggml_backend_free(be0);
    }

    std::printf("  [M1 cancellation + M3 extreme/non-finite + m2 BN boundaries + m3 ne11/tails/strides/IDs] PASS\n");
    ggml_backend_free(backend);
}
