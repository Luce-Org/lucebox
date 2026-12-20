// Host-side C++17 unit test for GGML_TYPE_LUCE_LUTVQ (108) binary contract,
// bit-packing, parallel group-boundary state formula, FWHT256 orthogonality,
// and bit-exact ROT Q8 + TW=8 reference math across all 9 modes (lvq_10..lvq_40).

#include "ggml.h"
#include "ggml-luce-lutvq.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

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

int main() {
    // 1. Verify GGML type traits for GGML_TYPE_LUCE_LUTVQ (108)
    if (std::strcmp(ggml_type_name(GGML_TYPE_LUCE_LUTVQ), "luce_lutvq") != 0) {
        std::fprintf(stderr, "FAIL: unexpected type name %s\n", ggml_type_name(GGML_TYPE_LUCE_LUTVQ));
        return 1;
    }
    if (ggml_blck_size(GGML_TYPE_LUCE_LUTVQ) != 256 ||
        ggml_type_size(GGML_TYPE_LUCE_LUTVQ) != 2 ||
        !ggml_is_quantized(GGML_TYPE_LUCE_LUTVQ)) {
        std::fprintf(stderr, "FAIL: bad ggml traits for GGML_TYPE_LUCE_LUTVQ\n");
        return 1;
    }
    if (ggml_row_size(GGML_TYPE_LUCE_LUTVQ, 5120) != 40 ||
        ggml_row_size(GGML_TYPE_LUCE_LUTVQ, 2304) != 18) {
        std::fprintf(stderr, "FAIL: bad ggml_row_size\n");
        return 1;
    }

    // 2. Verify Q256 FWHT orthogonality: (x @ Q256) @ Q256^T == x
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
    if (max_ortho_err > 1e-5f) {
        std::fprintf(stderr, "FAIL: FWHT256 orthogonality error %g\n", max_ortho_err);
        return 1;
    }

    // 3. Verify all 9 modes: pack/unpack, GPU parallel group-boundary state, and unrotated dot parity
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
            if ((int) packed.size() != (int) sp.code_bytes_per_chunk) {
                std::fprintf(stderr, "FAIL: mode %u chunk size mismatch\n", mode);
                return 1;
            }
            luce::lutvq::unpack_chunk_edges_host(packed.data(), mode, edges_ref.data());

            // Verify sequential edge formula AND GPU parallel group-boundary formula:
            // prev_for_grp(g) = (packed[(g-1)*b + (b-1)] >> (8 - b)) & s_mask
            for (int g = 0; g < sl / 8; ++g) {
                const uint32_t gpu_prev = (g == 0)
                    ? 0u
                    : ((uint32_t) (packed[(size_t) (g - 1) * (size_t) b + (size_t) (b - 1)] >> (8 - b)) & sp.s_mask);
                const uint32_t seq_prev = (g == 0) ? 0u : ((uint32_t) u[(size_t) (g * 8 - 1)] & sp.s_mask);
                if (gpu_prev != seq_prev) {
                    std::fprintf(stderr, "FAIL: mode %u grp %d gpu_prev=%u != seq_prev=%u\n",
                                 mode, g, gpu_prev, seq_prev);
                    return 1;
                }
            }
            for (int t = 0; t < sl; ++t) {
                const uint32_t prev = (t == 0) ? 0u : ((uint32_t) u[(size_t) (t - 1)] & sp.s_mask);
                const uint16_t want = (uint16_t) ((prev << b) | u[(size_t) t]);
                if (edges_ref[(size_t) t] != want) {
                    std::fprintf(stderr, "FAIL: mode %u t=%d edge %u != %u\n",
                                 mode, t, edges_ref[(size_t) t], want);
                    return 1;
                }
            }
            row_codes.insert(row_codes.end(), packed.begin(), packed.end());
        }

        // 3a. Verify exact algebraic identity: dot(x, W_unrot) == dot(x_rot, W_rot) to float32 eps!
        std::vector<uint16_t> scales_f16((size_t) n_sg);
        for (int sg = 0; sg < n_sg; ++sg) {
            scales_f16[(size_t) sg] = luce::lutvq::f32_to_fp16_bits(0.005f * 256.0f);
        }
        std::vector<float> w_unrot((size_t) in_f);
        luce::lutvq::dequant_row_unrot_host(
                row_codes.data(), scales_f16.data(), lut.data(), signs,
                mode, in_f, w_unrot.data());
        double y_unrot = 0.0;
        double norm_x2 = 0.0, norm_w2 = 0.0;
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
        if (std::fabs(y_rot_exact - y_unrot) > 1e-4) {
            std::fprintf(stderr, "FAIL: mode %u rot/unrot identity mismatch: %g vs %g\n",
                         mode, y_rot_exact, y_unrot);
            return 1;
        }

        // 3b. Verify ROT Q8 + TW=8 matvec matches exact dot within Q8 quantization bound (~1/127)
        const float y_tw8 = luce::lutvq::matvec_row_tw8_host(
                row_codes.data(), scales_f16.data(), lut.data(),
                mode, in_f, x_q8.data(), ax_s.data());
        const double denom = std::sqrt(norm_x2 * norm_w2) + 1e-9;
        const double rel_q8 = std::fabs((double) y_tw8 - y_unrot) / denom;
        if (rel_q8 > 0.015) {
            std::fprintf(stderr, "FAIL: mode %u ROT-Q8+TW8 (%g) vs FP32 (%g), rel_norm=%g\n",
                         mode, (double) y_tw8, y_unrot, rel_q8);
            return 1;
        }
    }

    std::printf("PASS: test_luce_lutvq_host (all 9 modes, FWHT256, GPU boundary state, TW=8 parity)\n");
    return 0;
}
