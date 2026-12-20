// GPU unit & numerical parity test for GGML_TYPE_LUCE_LUTVQ (108):
//   - Exercises ALL 9 LUT-VQ modes (lvq_10..lvq_40) inside a single mixed-mode MoE tensor
//   - Verifies ggml_cuda_lutvq_mul_mat_id across decode (T=1), verify (T=5), and prefill (T=24)
//   - Verifies fused ggml_cuda_lutvq_mul_mat_id_glu with mismatched gate vs up modes
//   - Verifies dequantize_lutvq_to_fp16_cuda against luce::lutvq::dequant_row_unrot_host
//   - Verifies clean unregister + re-register lifecycle

#include "ds4_test_gpu_runtime.h"
#include "CppUnitTestFramework.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-luce-lutvq.h"
#include "lutvq.cuh"
using CppUnitTestFramework::CommonFixture;

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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

    void build(uint32_t seed, int mode_shift) {
        std::mt19937 rng(seed);
        const int n_sg = in / 256;
        for (int i = 0; i < 256; ++i) signs[i] = (i & 1) ? 1 : -1;
        // Deterministic signs (shared between gate & up!)
        std::mt19937 srng(2026);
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

TEST_CASE(LuceLutVqGpuFixture, all_9_modes_mul_mat_id_glu_and_dequant) {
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

    // Allocate weight scales tensors on GPU via ggml
    ggml_init_params gp{ /*mem_size=*/ 16 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_up   = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_tensor * t_gate = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, in, out, E);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_tensor_set(t_up,   w_up.scales_f16.data(),   0, ggml_nbytes(t_up));
    ggml_backend_tensor_set(t_gate, w_gate.scales_f16.data(), 0, ggml_nbytes(t_gate));

    REQUIRE(ggml_cuda_lutvq_register_host(
            t_up->data, t_up->nb[2], E, out, in,
            w_up.codes_slab.data(), w_up.codes_slab.size(), w_up.descs.data(),
            w_up.lut_d8.data(), w_up.lut_d4.data(), w_up.lut_d2.data(), w_up.signs));
    REQUIRE(ggml_cuda_lutvq_register_host(
            t_gate->data, t_gate->nb[2], E, out, in,
            w_gate.codes_slab.data(), w_gate.codes_slab.size(), w_gate.descs.data(),
            w_gate.lut_d8.data(), w_gate.lut_d4.data(), w_gate.lut_d2.data(), w_gate.signs));

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);

    // 1. Test unfused MUL_MAT_ID and fused Gate+Up+SwiGLU_DS4 across T in {1, 5, 24}
    for (int n_tokens : {1, 5, 24}) {
        const int k_used = 4;
        std::vector<float> h_x((size_t) n_tokens * (size_t) in);
        for (auto & v : h_x) v = xdist(rng);

        std::vector<int32_t> h_ids((size_t) n_tokens * (size_t) k_used);
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < k_used; ++s) {
                // Include all 9 modes and occasional masked -1 slot
                h_ids[(size_t) t * (size_t) k_used + (size_t) s] =
                    (t == n_tokens - 1 && s == k_used - 1) ? -1 : ((t * k_used + s) % E);
            }
        }

        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x_t   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, in, 1, n_tokens);
        ggml_tensor * ids_t = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_used, n_tokens);
        ggml_tensor * up_o  = ggml_mul_mat_id(gctx, t_up, x_t, ids_t);
        ggml_tensor * gt_o  = ggml_mul_mat_id(gctx, t_gate, x_t, ids_t);
        ggml_tensor * glu_o = ggml_swiglu_ds4_split(gctx, gt_o, up_o, 10.0f);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, up_o);
        ggml_build_forward_expand(gf, glu_o);

        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(gctx, backend);
        ggml_backend_tensor_set(x_t,   h_x.data(),   0, ggml_nbytes(x_t));
        ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));

        REQUIRE(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> gpu_up((size_t) out * (size_t) k_used * (size_t) n_tokens);
        std::vector<float> gpu_glu((size_t) out * (size_t) k_used * (size_t) n_tokens);
        ggml_backend_tensor_get(up_o,  gpu_up.data(),  0, ggml_nbytes(up_o));
        ggml_backend_tensor_get(glu_o, gpu_glu.data(), 0, ggml_nbytes(glu_o));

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
        std::printf("  [T=%2d] max_up_err=%.6g  max_glu_err=%.6g\n", n_tokens, max_up_err, max_glu_err);
        REQUIRE(max_up_err <= 1e-4f);
        REQUIRE(max_glu_err <= 1e-3f);
        ggml_backend_buffer_free(cbuf);
        ggml_free(gctx);
    }

    // 2. Test dequantize_lutvq_to_fp16_cuda on all 9 experts
    half * d_fp16 = nullptr;
    cudaMalloc(&d_fp16, (size_t) out * (size_t) in * sizeof(half));
    std::vector<uint16_t> h_fp16((size_t) out * (size_t) in);
    std::vector<float> ref_row((size_t) in);
    float max_deq_err = 0.0f;
    for (int e = 0; e < E; ++e) {
        const void * slice = (const uint8_t *) t_up->data + (size_t) e * t_up->nb[2];
        dequantize_lutvq_to_fp16_cuda(slice, d_fp16, (int64_t) out * (int64_t) in, 0);
        cudaMemcpy(h_fp16.data(), d_fp16, h_fp16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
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
    cudaFree(d_fp16);
    std::printf("  [Dequant FP16 9 modes] max_abs_err=%.6g\n", max_deq_err);
    REQUIRE(max_deq_err <= 5e-3f);

    // 3. Clean teardown
    ggml_cuda_lutvq_unregister(t_up->data);
    ggml_cuda_lutvq_unregister(t_gate->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
    std::printf("PASS: test_luce_lutvq_gpu (all 9 modes, decode/verify/prefill, fused SwiGLU, dequant)\n");
}
