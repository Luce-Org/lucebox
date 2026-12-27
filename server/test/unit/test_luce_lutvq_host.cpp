// Host-side C++17 unit test for GGML_TYPE_LUCE_LUTVQ (108) binary contract,
// IEEE-754 FP16 boundary/UBSan safety, bit-packing, parallel group-boundary
// state formula, FWHT256 orthogonality, and bit-exact ROT Q8 + TW=8 reference
// math across all 9 modes (lvq_10..lvq_40).

#include "CppUnitTestFramework.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-luce-lutvq.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace CppUnitTestFramework;

namespace {

struct LuceLutVqHostFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

static void pack_symbols_host(
        const std::vector<uint8_t> & u,
        int b_step,
        std::vector<uint8_t> & out_bytes) {
    const size_t sl = u.size();
    if (b_step == 8) {
        out_bytes = u;
        return;
    }
    const size_t n_grp = sl / 8;
    out_bytes.assign(n_grp * (size_t) b_step, 0);
    const uint64_t mask = (1ull << b_step) - 1ull;
    for (size_t g = 0; g < n_grp; ++g) {
        uint64_t word = 0;
        for (int k = 0; k < 8; ++k) {
            word |= ((uint64_t) u[g * 8 + k] & mask) << (k * b_step);
        }
        for (int j = 0; j < b_step; ++j) {
            out_bytes[g * (size_t) b_step + (size_t) j] = (uint8_t) ((word >> (8 * j)) & 0xFFu);
        }
    }
}

}  // namespace

TEST_CASE(LuceLutVqHostFixture, ggml_traits_and_fp16_exhaustive_boundaries) {
    // 1. Verify GGML type traits for GGML_TYPE_LUCE_LUTVQ (108)
    REQUIRE(std::strcmp(ggml_type_name(GGML_TYPE_LUCE_LUTVQ), "luce_lutvq") == 0);
    REQUIRE(ggml_blck_size(GGML_TYPE_LUCE_LUTVQ) == 256);
    REQUIRE(ggml_type_size(GGML_TYPE_LUCE_LUTVQ) == 2);
    REQUIRE(ggml_is_quantized(GGML_TYPE_LUCE_LUTVQ));
    REQUIRE(ggml_row_size(GGML_TYPE_LUCE_LUTVQ, 5120) == 40);
    REQUIRE(ggml_row_size(GGML_TYPE_LUCE_LUTVQ, 2304) == 18);

    // 2. Exhaustive IEEE-754 binary16 round-trip across all 65,536 bit patterns
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t bits = (uint16_t) h;
        const float f = luce::lutvq::fp16_bits_to_f32(bits);
        const float gf = ggml_fp16_to_fp32(bits);
        if (std::isnan(gf)) {
            REQUIRE(std::isnan(f));
            const uint16_t back = luce::lutvq::f32_to_fp16_bits(f);
            REQUIRE((back & 0x7C00u) == 0x7C00u);
            REQUIRE((back & 0x03FFu) != 0);
        } else {
            uint32_t fb = 0, gfb = 0;
            std::memcpy(&fb, &f, 4);
            std::memcpy(&gfb, &gf, 4);
            REQUIRE(fb == gfb);
            const uint16_t back = luce::lutvq::f32_to_fp16_bits(f);
            REQUIRE(back == bits);
        }
    }

    // 3. Boundary & UBSan-sensitive inputs (overflow threshold, subnormals, extreme underflow)
    REQUIRE(luce::lutvq::f32_to_fp16_bits(65504.0f) == 0x7BFFu);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-65504.0f) == 0xFBFFu);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::nextafter(65520.0f, 0.0f)) == 0x7BFFu);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(65520.0f) == 0x7C00u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-65520.0f) == 0xFC00u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::ldexp(1.0f, -14)) == 0x0400u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::ldexp(1.0f, -24)) == 0x0001u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::ldexp(1.0f, -25)) == 0x0000u);  // tie to even (0)
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::nextafter(std::ldexp(1.0f, -25), 1.0f)) == 0x0001u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::ldexp(1.0f, -26)) == 0x0000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-std::ldexp(1.0f, -26)) == 0x8000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(1e-38f) == 0x0000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-1e-38f) == 0x8000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(FLT_MIN) == 0x0000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::numeric_limits<float>::denorm_min()) == 0x0000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-0.0f) == 0x8000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(0.0f) == 0x0000u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(std::numeric_limits<float>::infinity()) == 0x7C00u);
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-std::numeric_limits<float>::infinity()) == 0xFC00u);

    // 4. Verify exact halfway ties match IEEE-754 RNE (e.g. -0.547119140625 -> -0.546875)
    REQUIRE(luce::lutvq::f32_to_fp16_bits(-0.547119140625f) == 0xB860u);
    REQUIRE(luce::lutvq::fp16_round_f32(-0.547119140625f) == -0.546875f);
}

TEST_CASE(LuceLutVqHostFixture, fwht256_all_9_modes_and_tw8_parity) {
    // 1. Verify Q256 FWHT orthogonality: (x @ Q256) @ Q256^T == x
    std::mt19937 rng(2026);
    int8_t signs[256];
    for (int i = 0; i < 256; ++i) {
        signs[i] = (rng() & 1u) ? 1 : -1;
    }
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    float x0[256], buf[256];
    for (int i = 0; i < 256; ++i) {
        x0[i] = dist(rng);
        buf[i] = x0[i] * (float) signs[i];
    }
    luce::lutvq::fwht256_inplace(buf);
    for (int i = 0; i < 256; ++i) buf[i] *= 0.0625f;  // x_rot = x @ Q256
    luce::lutvq::fwht256_inplace(buf);
    float max_ortho_err = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float rec = buf[i] * 0.0625f * (float) signs[i];
        max_ortho_err = std::max(max_ortho_err, std::fabs(rec - x0[i]));
    }
    REQUIRE(max_ortho_err <= 1e-5f);

    // 2. Verify all 9 modes: pack/unpack, GPU parallel group-boundary state, and unrotated dot parity
    const int in_f = 512;  // 2 supergroups = 4 chunks
    const int n_sg = in_f / 256;
    std::vector<float> x_vec((size_t) in_f);
    for (int i = 0; i < in_f; ++i) x_vec[(size_t) i] = dist(rng);

    std::vector<int8_t> x_q8((size_t) in_f);
    std::vector<float> ax_s((size_t) n_sg);
    luce::lutvq::rot_q8_quantize_host(x_vec.data(), signs, n_sg, x_q8.data(), ax_s.data());

    for (uint8_t mode = 0; mode < LUCE_LUTVQ_NUM_MODES; ++mode) {
        const luce_lutvq_mode_spec sp = luce_lutvq_get_mode_spec(mode);
        const int b = (int) sp.b_step;
        const int D = (int) sp.D;
        const int sl = (int) sp.sl_per_chunk;
        const uint32_t u_mask = (1u << b) - 1u;

        std::vector<int8_t> lut((size_t) n_sg * LUCE_LUTVQ_LUT_SIZE * (size_t) D);
        for (auto & v : lut) v = (int8_t) ((int) (rng() % 255) - 127);

        std::vector<uint8_t> row_codes;
        std::vector<uint16_t> edges_ref((size_t) sl);
        for (int ch = 0; ch < n_sg * 2; ++ch) {
            std::vector<uint8_t> u((size_t) sl);
            for (int t = 0; t < sl; ++t) u[(size_t) t] = (uint8_t) (rng() & u_mask);
            std::vector<uint8_t> packed;
            pack_symbols_host(u, b, packed);
            REQUIRE((int) packed.size() == (int) sp.code_bytes_per_chunk);
            luce::lutvq::unpack_chunk_edges_host(packed.data(), mode, edges_ref.data());

            // Verify sequential edge formula AND GPU parallel group-boundary formula:
            for (int g = 0; g < sl / 8; ++g) {
                const uint32_t gpu_prev = (g == 0)
                    ? 0u
                    : ((uint32_t) (packed[(size_t) (g - 1) * (size_t) b + (size_t) (b - 1)] >> (8 - b)) & sp.s_mask);
                const uint32_t seq_prev = (g == 0) ? 0u : ((uint32_t) u[(size_t) (g * 8 - 1)] & sp.s_mask);
                REQUIRE(gpu_prev == seq_prev);
            }
            for (int t = 0; t < sl; ++t) {
                const uint32_t prev = (t == 0) ? 0u : ((uint32_t) u[(size_t) (t - 1)] & sp.s_mask);
                const uint16_t want = (uint16_t) ((prev << b) | u[(size_t) t]);
                REQUIRE(edges_ref[(size_t) t] == want);
            }
            row_codes.insert(row_codes.end(), packed.begin(), packed.end());
        }

        // 2a. Verify exact algebraic identity: dot(x, W_unrot) == dot(x_rot, W_rot)
        std::vector<uint16_t> scales_f16((size_t) n_sg);
        for (int sg = 0; sg < n_sg; ++sg) {
            scales_f16[(size_t) sg] = luce::lutvq::f32_to_fp16_bits(0.005f * 256.0f);
        }
        std::vector<float> w_unrot((size_t) in_f);
        luce::lutvq::dequant_row_unrot_host(
                row_codes.data(), scales_f16.data(), lut.data(), signs,
                mode, in_f, w_unrot.data());
        double y_unrot = 0.0, norm_x2 = 0.0, norm_w2 = 0.0;
        for (int i = 0; i < in_f; ++i) {
            y_unrot += (double) w_unrot[(size_t) i] * (double) x_vec[(size_t) i];
            norm_x2 += (double) x_vec[(size_t) i] * (double) x_vec[(size_t) i];
            norm_w2 += (double) w_unrot[(size_t) i] * (double) w_unrot[(size_t) i];
        }

        double y_rot_exact = 0.0;
        for (int sg = 0; sg < n_sg; ++sg) {
            float xr[256];
            for (int i = 0; i < 256; ++i) xr[i] = x_vec[(size_t) sg * 256 + i] * (float) signs[i];
            luce::lutvq::fwht256_inplace(xr);
            for (int i = 0; i < 256; ++i) xr[i] *= 0.0625f;
            const float eff_rs = luce::lutvq::fp16_bits_to_f32(scales_f16[(size_t) sg]) * LUCE_LUTVQ_EXP27_INV;
            const int8_t * C_sg = lut.data() + (size_t) sg * LUCE_LUTVQ_LUT_SIZE * (size_t) D;
            for (int half = 0; half < 2; ++half) {
                luce::lutvq::unpack_chunk_edges_host(
                        row_codes.data() + (size_t) (sg * 2 + half) * (size_t) sp.code_bytes_per_chunk,
                        mode, edges_ref.data());
                for (int t = 0; t < sl; ++t) {
                    for (int d = 0; d < D; ++d) {
                        const float wr = (float) C_sg[(size_t) edges_ref[(size_t) t] * (size_t) D + (size_t) d] * eff_rs;
                        y_rot_exact += (double) wr * (double) xr[half * 128 + t * D + d];
                    }
                }
            }
        }
        REQUIRE(std::fabs(y_rot_exact - y_unrot) <= 1e-4);

        // 2b. Verify ROT Q8 + TW=8 matvec matches exact dot within Q8 quantization bound
        const float y_tw8 = luce::lutvq::matvec_row_tw8_host(
                row_codes.data(), scales_f16.data(), lut.data(),
                mode, in_f, x_q8.data(), ax_s.data());
        const double denom = std::sqrt(norm_x2 * norm_w2) + 1e-9;
        const double rel_q8 = std::fabs((double) y_tw8 - y_unrot) / denom;
        REQUIRE(rel_q8 <= 0.015);
    }
}

TEST_CASE(LuceLutVqHostFixture, cpu_backend_rejects_lutvq_compute_ops) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr);
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
    REQUIRE(cpu_dev != nullptr);

    ggml_init_params gp{ /*mem_size=*/ 4 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * ctx = ggml_init(gp);
    REQUIRE(ctx != nullptr);

    ggml_tensor * w     = ggml_new_tensor_3d(ctx, GGML_TYPE_LUCE_LUTVQ, 256, 64, 4);
    ggml_tensor * w_2d  = ggml_view_2d(ctx, w, 256, 64, w->nb[1], 0);
    ggml_tensor * x_3d  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, 2);
    ggml_tensor * x_2d  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
    ggml_tensor * rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * f32_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);

    // Metadata-only view remains allowed on CPU.
    REQUIRE(ggml_backend_dev_supports_op(cpu_dev, w_2d));

    // Every compute op touching GGML_TYPE_LUCE_LUTVQ must be rejected by CPU backend.
    REQUIRE(!ggml_backend_dev_supports_op(cpu_dev, ggml_mul_mat(ctx, w_2d, x_2d)));
    REQUIRE(!ggml_backend_dev_supports_op(cpu_dev, ggml_mul_mat_id(ctx, w, x_3d, ids)));
    REQUIRE(!ggml_backend_dev_supports_op(cpu_dev, ggml_get_rows(ctx, w_2d, rows)));
    REQUIRE(!ggml_backend_dev_supports_op(cpu_dev, ggml_cpy(ctx, w_2d, f32_d)));
    REQUIRE(!ggml_backend_dev_supports_op(cpu_dev, ggml_cpy(ctx, f32_d, w_2d)));

    ggml_free(ctx);
    ggml_backend_free(cpu);
}

TEST_CASE(LuceLutVqHostFixture, tw8_supergroup_overflow_and_rot_q8_extreme_inputs) {
    // 1. fp16_round_term_f32 contract: exact binary16 RNE for |v| <= 65504,
    //    exact FP32 passthrough for finite |v| > 65504, and +/-Inf/NaN propagation.
    REQUIRE(luce::lutvq::fp16_round_term_f32(65504.0f) == 65504.0f);
    REQUIRE(luce::lutvq::fp16_round_term_f32(-65504.0f) == -65504.0f);
    REQUIRE(luce::lutvq::fp16_round_term_f32(65532.0f) == 65532.0f);
    REQUIRE(luce::lutvq::fp16_round_term_f32(-65532.0f) == -65532.0f);
    REQUIRE(luce::lutvq::fp16_round_term_f32(65520.0f) == 65520.0f);
    REQUIRE(luce::lutvq::fp16_round_term_f32(-0.547119140625f) == -0.546875f);
    REQUIRE(std::isinf(luce::lutvq::fp16_round_term_f32(std::numeric_limits<float>::infinity())));
    REQUIRE(std::isinf(luce::lutvq::fp16_round_term_f32(-std::numeric_limits<float>::infinity())));
    REQUIRE(std::isnan(luce::lutvq::fp16_round_term_f32(std::numeric_limits<float>::quiet_NaN())));

    // 2. Supergroup cancellation reproducer (in=512, mode=0, codes=0, sg0 LUT=+64, sg1 LUT=-64,
    //    scales=8, x=2048*signs -> +65532 + (-65532) must cancel cleanly to 0.0f, never NaN).
    int8_t signs[256];
    std::mt19937 rng(2026);
    for (int i = 0; i < 256; ++i) signs[i] = (rng() & 1u) ? 1 : -1;
    // Guarantee signs[0] == signs[1] for mixed-infinity test below.
    signs[1] = signs[0];

    {
        const int in_f = 512, n_sg = 2;
        std::vector<float> x((size_t) in_f);
        for (int sg = 0; sg < n_sg; ++sg) {
            for (int i = 0; i < 256; ++i) {
                x[(size_t) sg * 256 + (size_t) i] = 2048.0f * (float) signs[i];
            }
        }
        std::vector<int8_t> x_q8((size_t) in_f);
        std::vector<float> ax_s((size_t) n_sg);
        luce::lutvq::rot_q8_quantize_host(x.data(), signs, n_sg, x_q8.data(), ax_s.data());
        REQUIRE(ax_s[0] == 258.0f);
        REQUIRE(x_q8[0] == 127);

        std::vector<uint8_t> codes(64, 0);  // mode 0: 32 bytes/sg * 2 sg
        std::vector<uint16_t> scales(2, luce::lutvq::f32_to_fp16_bits(8.0f));
        std::vector<int8_t> lut((size_t) n_sg * LUCE_LUTVQ_LUT_SIZE * 8u, 0);
        std::fill(lut.begin(), lut.begin() + LUCE_LUTVQ_LUT_SIZE * 8u, (int8_t) 64);
        std::fill(lut.begin() + LUCE_LUTVQ_LUT_SIZE * 8u, lut.end(), (int8_t) -64);

        const float y = luce::lutvq::matvec_row_tw8_host(
                codes.data(), scales.data(), lut.data(), /*mode=*/0, in_f, x_q8.data(), ax_s.data());
        REQUIRE(std::isfinite(y));
        REQUIRE(y == 0.0f);
    }

    // 3. Extreme finite & non-finite rot_q8_quantize_host contract (matches GPU bit-for-bit):
    std::vector<uint8_t> zero_codes(32, 0);
    std::vector<uint16_t> zero_scale(1, 0);
    std::vector<uint16_t> unit_scale(1, luce::lutvq::f32_to_fp16_bits(256.0f));
    std::vector<int8_t> lut_ones(LUCE_LUTVQ_LUT_SIZE * 8u, 1);

    // 3a. Huge finite inputs: 1e7*signs, 2^121*signs, FLT_MAX*signs
    for (float mag : { 1.0e7f, std::ldexp(1.0f, 121), FLT_MAX }) {
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = mag * (float) signs[i];
        int8_t xq[256];
        float axs = -1.0f;
        luce::lutvq::rot_q8_quantize_host(x, signs, 1, xq, &axs);
        REQUIRE(std::isfinite(axs));
        REQUIRE(axs == 65504.0f);
        REQUIRE(xq[0] == 127);
        for (int i = 1; i < 256; ++i) REQUIRE(xq[i] == 0);
        const float y_zero = luce::lutvq::matvec_row_tw8_host(
                zero_codes.data(), zero_scale.data(), lut_ones.data(), 0, 256, xq, &axs);
        REQUIRE(std::isfinite(y_zero));
        REQUIRE(y_zero == 0.0f);
    }

    // 3b. Isolated NaN -> ax_s = NaN, all xq = 0, matvec = NaN
    {
        float x[256] = {};
        x[0] = std::numeric_limits<float>::quiet_NaN();
        int8_t xq[256];
        float axs = 0.0f;
        luce::lutvq::rot_q8_quantize_host(x, signs, 1, xq, &axs);
        REQUIRE(std::isnan(axs));
        for (int i = 0; i < 256; ++i) REQUIRE(xq[i] == 0);
        const float y = luce::lutvq::matvec_row_tw8_host(
                zero_codes.data(), unit_scale.data(), lut_ones.data(), 0, 256, xq, &axs);
        REQUIRE(std::isnan(y));
    }

    // 3c. Positive and negative infinity -> ax_s = +Inf, |xq| == 127
    for (float inf_val : { std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity() }) {
        float x[256] = {};
        x[0] = inf_val;
        int8_t xq[256];
        float axs = 0.0f;
        luce::lutvq::rot_q8_quantize_host(x, signs, 1, xq, &axs);
        REQUIRE(std::isinf(axs) && axs > 0.0f);
        for (int i = 0; i < 256; ++i) {
            REQUIRE(std::abs((int) xq[i]) == 127);
        }
    }

    // 3d. Mixed infinities (+Inf and -Inf with equal sign -> FWHT produces NaN on even indices, +Inf on odd)
    {
        float x[256] = {};
        x[0] = std::numeric_limits<float>::infinity();
        x[1] = -std::numeric_limits<float>::infinity();
        int8_t xq[256];
        float axs = 0.0f;
        luce::lutvq::rot_q8_quantize_host(x, signs, 1, xq, &axs);
        REQUIRE(std::isnan(axs));
        for (int i = 0; i < 256; ++i) REQUIRE(xq[i] == 0);
        const float y = luce::lutvq::matvec_row_tw8_host(
                zero_codes.data(), unit_scale.data(), lut_ones.data(), 0, 256, xq, &axs);
        REQUIRE(std::isnan(y));
    }
}
