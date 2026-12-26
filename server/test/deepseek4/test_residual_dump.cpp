#include "deepseek4/deepseek4_residual_dump.h"
#include "scoped_env.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                            \
    do {                                                                                 \
        const float _a = (a);                                                            \
        const float _b = (b);                                                            \
        if (std::fabs(_a - _b) > (tol)) {                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| = %g > %g\n",                  \
                         __FILE__, __LINE__, (double)_a, (double)_b,                     \
                         (double)std::fabs(_a - _b), (double)(tol));                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

std::string make_temp_path(const char * tag) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "/tmp/test_ds4_residual_dump_%s_%d.bin",
                  tag, (int)std::rand());
    return std::string(buf);
}

// Synthetic multi-layer HC residual-stream graph on CPU backend:
// For each layer l in [0..n_layers-1]:
//   - Collapses n_hc residual streams using layer-specific weights pre[l] -> attn_in[l] [n_embd, n_tokens] (pre-norm)
//   - Applies RMS norm on attn_in[l] (verifying we capture pre-norm, NOT post-norm)
//   - Updates hc_state for the next layer with a known per-layer delta
void test_synthetic_graph_dump_and_readback() {
    using namespace luce::common;

    constexpr int n_layers = 4;
    constexpr int n_embd   = 8;
    constexpr int n_hc     = 4;
    constexpr int n_tokens = 3;
    constexpr int last_tok = n_tokens - 1;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    // Prepare input embeddings [n_embd, n_tokens], replicated across n_hc streams
    // into initial hc_state [n_embd, n_hc, n_tokens].
    std::vector<float> init_hc((size_t)n_embd * n_hc * n_tokens, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_hc; ++h) {
            for (int d = 0; d < n_embd; ++d) {
                const float v = (float)(t + 1) * 1.5f + (float)(h + 1) * 0.25f + (float)d * 0.1f;
                init_hc[((size_t)t * n_hc + (size_t)h) * n_embd + (size_t)d] = v;
            }
        }
    }

    // Per-layer collapse weights [1, n_hc, 1] and residual update deltas [n_embd, n_hc, 1].
    std::vector<std::vector<float>> pre_weights(n_layers, std::vector<float>(n_hc));
    std::vector<std::vector<float>> layer_deltas(n_layers, std::vector<float>((size_t)n_embd * n_hc));
    for (int l = 0; l < n_layers; ++l) {
        for (int h = 0; h < n_hc; ++h) {
            pre_weights[l][h] = 0.1f * (float)(l + 1) + 0.05f * (float)(h + 1);
            for (int d = 0; d < n_embd; ++d) {
                layer_deltas[l][(size_t)h * n_embd + (size_t)d] =
                    (float)(l + 1) * 0.5f + (float)d * 0.03f - (float)h * 0.02f;
            }
        }
    }

    // Compute analytical ground truth for each layer's pre-norm collapsed vector at last_tok.
    std::vector<float> cur_hc_ref = init_hc;
    std::vector<std::vector<float>> expected_last(n_layers, std::vector<float>(n_embd, 0.0f));
    for (int l = 0; l < n_layers; ++l) {
        for (int d = 0; d < n_embd; ++d) {
            float acc = 0.0f;
            for (int h = 0; h < n_hc; ++h) {
                const float x = cur_hc_ref[((size_t)last_tok * n_hc + (size_t)h) * n_embd + (size_t)d];
                acc += pre_weights[l][h] * x;
            }
            expected_last[l][d] = acc;
        }
        // Apply per-layer residual delta across all tokens and streams.
        for (int t = 0; t < n_tokens; ++t) {
            for (int h = 0; h < n_hc; ++h) {
                for (int d = 0; d < n_embd; ++d) {
                    cur_hc_ref[((size_t)t * n_hc + (size_t)h) * n_embd + (size_t)d] +=
                        layer_deltas[l][(size_t)h * n_embd + (size_t)d];
                }
            }
        }
    }

    // Build synthetic ggml graph on CPU backend.
    ggml_init_params params{};
    params.mem_size   = 8 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    ggml_tensor * hc_inp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
    ggml_set_input(hc_inp);

    std::vector<ggml_tensor *> pre_tensors(n_layers, nullptr);
    std::vector<ggml_tensor *> delta_tensors(n_layers, nullptr);
    std::vector<ggml_tensor *> attn_in_nodes(n_layers, nullptr);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_tensor * hc_cur = hc_inp;
    ggml_tensor * last_normed = nullptr;

    for (int l = 0; l < n_layers; ++l) {
        pre_tensors[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_hc, 1);
        ggml_set_input(pre_tensors[l]);
        delta_tensors[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, 1);
        ggml_set_input(delta_tensors[l]);

        // Same collapse pattern as ds4_build_hc_collapse:
        // weighted = hc_cur * pre -> permute -> sum_rows -> reshape [n_embd, n_tokens]
        ggml_tensor * weighted = ggml_mul(ctx, hc_cur, pre_tensors[l]);
        ggml_tensor * summed = ggml_sum_rows(
            ctx, ggml_cont(ctx, ggml_permute(ctx, weighted, 1, 0, 2, 3)));
        ggml_tensor * attn_in = ggml_cont(ctx, ggml_reshape_2d(ctx, summed, n_embd, n_tokens));
        ggml_set_output(attn_in);
        attn_in_nodes[l] = attn_in;

        // Downstream RMSNorm (not what we capture; verifies pre-norm capture).
        last_normed = ggml_rms_norm(ctx, attn_in, 1e-6f);

        // Residual update to next layer.
        hc_cur = ggml_add(ctx, hc_cur, delta_tensors[l]);
    }

    ggml_set_output(last_normed);
    ggml_build_forward_expand(gf, last_normed);
    ggml_set_output(hc_cur);
    ggml_build_forward_expand(gf, hc_cur);
    for (int l = 0; l < n_layers; ++l) {
        ggml_build_forward_expand(gf, attn_in_nodes[l]);
    }

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    CHECK(alloc != nullptr);
    CHECK(ggml_gallocr_alloc_graph(alloc, gf));

    ggml_backend_tensor_set(hc_inp, init_hc.data(), 0, init_hc.size() * sizeof(float));
    for (int l = 0; l < n_layers; ++l) {
        ggml_backend_tensor_set(pre_tensors[l], pre_weights[l].data(), 0,
                                pre_weights[l].size() * sizeof(float));
        ggml_backend_tensor_set(delta_tensors[l], layer_deltas[l].data(), 0,
                                layer_deltas[l].size() * sizeof(float));
    }

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

    // Record in reverse order to also verify layer-order serialization.
    DeepSeek4ResidualDump dump;
    dump.reset(n_layers, n_embd);
    CHECK(!dump.complete());
    for (int l = n_layers - 1; l >= 0; --l) {
        CHECK(dump.record_layer_from_tensor(l, attn_in_nodes[l], last_tok));
    }
    CHECK(dump.complete());

    const std::string dump_path = make_temp_path("synth");
    {
        luce_test::ScopedEnvVar env("LUCE_DUMP_RESIDUALS", dump_path.c_str());
        CHECK(deepseek4_residual_dump_enabled());
        CHECK(deepseek4_residual_dump_path() == dump_path);

        std::string err;
        CHECK(dump.write_to_file(deepseek4_residual_dump_path(), &err));
        CHECK(err.empty());
    }

    // Verify raw file size = 16 + n_layers * n_embd * sizeof(float).
    FILE * fp = std::fopen(dump_path.c_str(), "rb");
    CHECK(fp != nullptr);
    CHECK(std::fseek(fp, 0, SEEK_END) == 0);
    const long fsize = std::ftell(fp);
    std::fclose(fp);
    CHECK(fsize == (long)(sizeof(ResidualDumpHeader) + (size_t)n_layers * n_embd * sizeof(float)));

    // Verify header and per-layer vectors in strict layer order 0..n_layers-1.
    ResidualDumpHeader hdr{};
    std::vector<float> loaded;
    std::string read_err;
    CHECK(read_deepseek4_residual_dump(dump_path, hdr, loaded, &read_err));
    CHECK(read_err.empty());
    CHECK(std::memcmp(hdr.magic, DS4_RESIDUAL_DUMP_MAGIC, 4) == 0);
    CHECK(hdr.version == DS4_RESIDUAL_DUMP_VERSION);
    CHECK(hdr.n_layers == (uint32_t)n_layers);
    CHECK(hdr.n_embd == (uint32_t)n_embd);
    CHECK(loaded.size() == (size_t)n_layers * n_embd);

    for (int l = 0; l < n_layers; ++l) {
        const float * row = loaded.data() + (size_t)l * n_embd;
        for (int d = 0; d < n_embd; ++d) {
            CHECK_NEAR(row[d], expected_last[l][d], 1e-4f);
        }
        // Confirm layer vectors are distinct across layers (strict ordering check).
        if (l > 0) {
            const float * prev_row = loaded.data() + (size_t)(l - 1) * n_embd;
            CHECK(std::fabs(row[0] - prev_row[0]) > 0.1f);
        }
    }

    std::remove(dump_path.c_str());
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

void test_env_unset_and_validation() {
    using namespace luce::common;

    {
        luce_test::ScopedEnvVar env("LUCE_DUMP_RESIDUALS", nullptr);
        CHECK(!deepseek4_residual_dump_enabled());
        CHECK(deepseek4_residual_dump_path().empty());
    }
    {
        luce_test::ScopedEnvVar env("LUCE_DUMP_RESIDUALS", "");
        CHECK(!deepseek4_residual_dump_enabled());
        CHECK(deepseek4_residual_dump_path().empty());
    }

    // Incomplete dump must refuse to write.
    DeepSeek4ResidualDump partial;
    partial.reset(2, 4);
    const float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(partial.record_layer(0, v, 4));
    CHECK(!partial.record_layer(2, v, 4));   // out-of-range layer
    CHECK(!partial.record_layer(1, v, 3));   // wrong embd
    CHECK(!partial.complete());
    std::string err;
    const std::string p = make_temp_path("partial");
    CHECK(!partial.write_to_file(p, &err));
    CHECK(!err.empty());
    std::remove(p.c_str());
}

}  // namespace

int main() {
    test_env_unset_and_validation();
    test_synthetic_graph_dump_and_readback();
    std::printf("PASS: test_residual_dump\n");
    return 0;
}
