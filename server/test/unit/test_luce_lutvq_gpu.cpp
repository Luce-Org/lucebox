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
#include "lutvq.cuh"
using CppUnitTestFramework::CommonFixture;

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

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
};

TEST_CASE(LuceLutVqGpuFixture, all_9_modes_unfused_and_fused_glu_with_counters) {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "SKIP: no CUDA/HIP device available\n");
        return;
    }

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
                    const float ref_u = (eid < 0) ? 0.0f : w_up.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    const float ref_g = (eid < 0) ? 0.0f : w_gate.eval_row_ref(eid, r, x_q8.data(), ax_s.data());
                    const float ref_glu = (eid < 0) ? 0.0f : swiglu_ds4_ref(ref_g, ref_u, 10.0f);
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
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "SKIP: no CUDA/HIP device available\n");
        return;
    }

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
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "SKIP: no CUDA/HIP device available\n");
        return;
    }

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
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "SKIP: no CUDA/HIP device available\n");
        return;
    }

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
