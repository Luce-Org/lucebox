#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-luce-lutvq.h"
#include "../../deps/llama.cpp/ggml/src/ggml-backend-impl.h"
#include "deepseek4/deepseek4_image_admission.h"
#include "deepseek4/deepseek4_image_budget.h"
#include "ggml-cpu.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds4-causal.h"
#if defined(GGML_USE_HIP)
#include <hip/hip_runtime_api.h>
#endif
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
#include "ggml-cuda.h"
#include "common/cuda_graph_overrides.h"
#include "deepseek4/deepseek4_hc_cuda.h"
#endif

#include "common/backend_ipc.h"
#include "common/dspark_head.h"
#include "common/layer_split_backend.h"
#include "common/kv/disk_prefix_cache.h"
#include "deepseek4/deepseek4_snapshot.h"
#include "common/layer_split_runtime.h"
#include "common/layer_split_utils.h"
#include "common/moe_hybrid_ffn_eval.h"
#include "common/moe_hybrid_expert_cache.h"
#include "deepseek4/deepseek4_dspark.h"
#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_cluster.h"

#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <memory>
#include <random>
#include <sstream>
#include <string>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <sys/stat.h>
#include <thread>
#include <vector>
#include <unistd.h>

#define private public
#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/deepseek4_layer_split_adapter.h"
#undef private

using namespace luce::common;

static int g_failures = 0;

#define TEST_ASSERT(cond) do { \
    if (!(cond)) { \
        ++g_failures; \
        std::fprintf(stderr, "  FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define TEST_ASSERT_MSG(cond, msg) do { \
    if (!(cond)) { \
        ++g_failures; \
        std::fprintf(stderr, "  FAIL: %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, msg); \
    } \
} while (0)

static bool nearly_equal(float a, float b, float atol = 1.0e-5f, float rtol = 1.0e-5f) {
    const float diff = std::fabs(a - b);
    const float scale = std::max(std::fabs(a), std::fabs(b));
    return diff <= atol + rtol * scale;
}

static ggml_context * make_test_context(size_t mem_size = 1u << 20);

// Positive-integer environment override for the benchmark entry points.
static int bench_env_int(const char * name, int fallback) {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char * end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    return end && end != raw && *end == '\0' && parsed > 0 &&
                   parsed <= std::numeric_limits<int>::max()
        ? (int) parsed : fallback;
}

// Deterministic LCG in [-1, 1) for the attention fixtures.
struct TestLcg {
    uint32_t state;
    explicit TestLcg(uint32_t seed) : state(seed) {}
    float next() {
        state = state * 1664525u + 1013904223u;
        return ((int32_t) (state >> 8) - 8388608) / 8388608.0f;
    }
};

static void test_dspark_seed_row_restore_cpu() {
    // A ratio-4 rolling state is [width, 8]; the graph rotates the completed
    // window into rows 0..3 before the tail rewrites rows 4..7, and the fifth
    // verify token's slot aliases the seed's. The helper must copy row
    // (pos % 4) into row 4 + (pos % 4) and leave every other row untouched.
    std::fprintf(stderr, "  test_dspark_seed_row_restore_cpu ...");
    ggml_backend_t backend = ggml_backend_cpu_init();
    TEST_ASSERT_MSG(backend != nullptr, "cpu backend init failed");
    ggml_init_params params = {};
    params.mem_size = 4 * ggml_tensor_overhead();
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    constexpr int width = 16;
    ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, 8);
    ggml_tensor * flat = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, 4);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    TEST_ASSERT_MSG(buf != nullptr, "buffer alloc failed");
    for (int seed_pos = 0; seed_pos < 8; ++seed_pos) {
        std::vector<ggml_fp16_t> rows((size_t) width * 8);
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < width; ++c) {
                rows[(size_t) r * width + c] =
                    ggml_fp32_to_fp16((float) (100 * r + c));
            }
        }
        ggml_backend_tensor_set(state, rows.data(), 0, rows.size() * sizeof(ggml_fp16_t));
        TEST_ASSERT(deepseek4_spec_restore_seed_row(backend, state, seed_pos));
        ggml_backend_synchronize(backend);
        std::vector<ggml_fp16_t> out(rows.size());
        ggml_backend_tensor_get(state, out.data(), 0, out.size() * sizeof(ggml_fp16_t));
        const int slot = seed_pos % 4;
        for (int r = 0; r < 8; ++r) {
            const int expect_row = r == 4 + slot ? slot : r;
            for (int c = 0; c < width; ++c) {
                const float got = ggml_fp16_to_fp32(out[(size_t) r * width + c]);
                const float want = (float) (100 * expect_row + c);
                TEST_ASSERT_MSG(got == want, "seed row restore touched the wrong row");
            }
        }
    }
    // Not a rolling state: refused, nothing written.
    TEST_ASSERT(!deepseek4_spec_restore_seed_row(backend, flat, 2));
    TEST_ASSERT(!deepseek4_spec_restore_seed_row(backend, nullptr, 2));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_causal_visibility_formula() {
    std::fprintf(stderr, "  test_ds4_causal_visibility_formula ...");
    constexpr int raw_window = 128;
    const auto check_chunk = [&](int kv_start, int n_tokens, int ratio = 4) {
        const int prior_rows = std::min(kv_start, raw_window);
        const int raw_rows = prior_rows + n_tokens;
        const int n_comp_rows = (kv_start + n_tokens) / ratio;
        const int probes[] = {
            0, 1, 2, 3, 127, 128, 2050, 2051, 8191, 8192, 8193,
            kv_start, kv_start + 1, kv_start + 2, kv_start + 3,
            kv_start + 127, kv_start + 128,
            kv_start + n_tokens - 1,
        };
        for (int position : probes) {
            if (position < kv_start || position >= kv_start + n_tokens) {
                continue;
            }
            const int token = position - kv_start;
            int reference_first = raw_rows;
            int reference_last = -1;
            for (int row = 0; row < raw_rows; ++row) {
                const int row_position = kv_start - prior_rows + row;
                if (row_position >= position - raw_window + 1 &&
                    row_position <= position) {
                    reference_first = std::min(reference_first, row);
                    reference_last = row;
                }
            }
            // Truncated/empty histories exercise the capacity bound as well
            // as the usual complete ratio-4 history used by prefill.
            for (int capacity : {0, 1, n_comp_rows / 2, n_comp_rows}) {
                const auto actual = ds4_causal_visibility(
                    token, n_tokens, raw_rows, capacity, raw_window, kv_start, ratio);
                int reference_comp = 0;
                for (int row = 0; row < capacity; ++row) {
                    reference_comp += ratio * (row + 1) - 1 <= position;
                }
                TEST_ASSERT(reference_first == actual.raw_first);
                TEST_ASSERT(reference_last == actual.raw_last);
                TEST_ASSERT(actual.comp_first ==
                    (reference_comp ? raw_rows : raw_rows + capacity));
                TEST_ASSERT(actual.comp_last ==
                    (reference_comp ? raw_rows + reference_comp - 1 : -1));
            }
        }
    };
    check_chunk(0, 8192);
    check_chunk(0, 10240);
    check_chunk(0, 2048, 1);          // V4.1 ratio-1 and ratio-2 bands
    check_chunk(63488, 2048, 1);
    check_chunk(2048, 2048, 2);
    check_chunk(129023, 1025, 2);
    check_chunk(8192, 941);
    check_chunk(122880, 129);
    check_chunk(122883, 129);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static ggml_tensor * test_hc_row_normalize(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * sums = ggml_sum_rows(ctx, x);
    return ggml_div(ctx, x, ggml_repeat(ctx, sums, x));
}

static ggml_tensor * test_hc_col_normalize(ggml_context * ctx, ggml_tensor * x) {
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x));
    xt = test_hc_row_normalize(ctx, xt);
    return ggml_cont(ctx, ggml_transpose(ctx, xt));
}

using TestClock = std::chrono::steady_clock;

static double elapsed_ms(TestClock::time_point t0, TestClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void test_moe_expert_major_default_threshold() {
    TEST_ASSERT(kMoeExpertMajorPrefillMinTokens == 64);
    TEST_ASSERT(!moe_expert_major_prefill_policy_enabled(
        63, true, kMoeExpertMajorPrefillMinTokens));
    TEST_ASSERT(moe_expert_major_prefill_policy_enabled(
        64, true, kMoeExpertMajorPrefillMinTokens));
    TEST_ASSERT(!moe_expert_major_prefill_policy_enabled(
        64, false, kMoeExpertMajorPrefillMinTokens));
    TEST_ASSERT(moe_cold_input_first_policy_enabled(true, true, false));
    TEST_ASSERT(!moe_cold_input_first_policy_enabled(true, true, true));
}

static void test_pipeline_parts_follow_each_band() {
    std::fprintf(stderr, "  test_pipeline_parts_follow_each_band ...");
    using Parts = std::vector<int>;
    // Equal parts of each band, the remainder rows first; short bands whole.
    TEST_ASSERT(deepseek4_pipeline_parts({4096, 4096, 1000}, 2) == (Parts{2048, 2048, 2048, 2048, 500, 500}));
    TEST_ASSERT(deepseek4_pipeline_parts({129, 127, 5}, 2) == (Parts{65, 64, 127, 5}));
    TEST_ASSERT(deepseek4_pipeline_parts({1000}, 4) == (Parts{250, 250, 250, 250}));
    TEST_ASSERT(deepseek4_pipeline_parts({200}, 4) == (Parts{67, 67, 66}));
    // A pass that starts at a restore point splits its bands exactly as the
    // cold pass over the whole prompt splits the same bands.
    const Parts cold = deepseek4_pipeline_parts({2048, 2048, 2048, 1500}, 2);
    const Parts warm = deepseek4_pipeline_parts({2048, 1500}, 2);
    TEST_ASSERT(cold.size() >= warm.size() &&
                std::equal(warm.begin(), warm.end(), cold.end() - (std::ptrdiff_t) warm.size()));
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_major_passes_fit_the_device() {
    std::fprintf(stderr, "  test_layer_major_passes_fit_the_device ...");
    using Bands = std::vector<int>;
    // The fit rule both the pass planner and the residual placement use:
    // rows * row_bytes + headroom < free.
    const size_t H = DS4_LAYER_MAJOR_RESIDUAL_HEADROOM;
    const size_t rb = 4 * 4096 * sizeof(float);
    TEST_ASSERT(deepseek4_layer_major_residual_rows(0, rb) == 0);
    TEST_ASSERT(deepseek4_layer_major_residual_rows(H, rb) == 0);
    TEST_ASSERT(deepseek4_layer_major_residual_rows(H + rb, rb) == 0);
    TEST_ASSERT(deepseek4_layer_major_residual_rows(H + rb + 1, rb) == 1);
    TEST_ASSERT(deepseek4_layer_major_residual_rows(H + 5 * rb, rb) == 4);
    TEST_ASSERT(deepseek4_layer_major_residual_rows(H + 5 * rb + 1, rb) == 5);
    for (size_t free_b : {H - 1, H, H + 1, H + rb, H + rb + 1, H + 5 * rb, H + 5 * rb + 1, H + 7 * rb + 3}) {
        const size_t rows = deepseek4_layer_major_residual_rows(free_b, rb);
        for (size_t n = 1; n <= 8; ++n) {
            TEST_ASSERT((n <= rows) == (n * rb + H < free_b));
        }
    }
    const Bands b5(5, 640);
    // No bound (the device residual off, or no row fits): the whole pass.
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 0, 0) == 5);
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 128, -1) == 5);
    // Everything fits, the tail included; equality fits.
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 128, 3328) == 5);
    // The tail joins only the last band: without it four bands fit.
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 129, 3328) == 4);
    // The most bands that fit; equality fits.
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 0, 2560) == 4);
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 0, 2559) == 3);
    // Two bands at least ...
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 0, 1280) == 2);
    // ... and when not even two fit, the whole pass (its residual is on the
    // host either way).
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 0, 1279) == 5);
    TEST_ASSERT(deepseek4_layer_major_pass_bands(b5, 0, 1) == 5);
    // Passes of two bands or fewer stay whole.
    TEST_ASSERT(deepseek4_layer_major_pass_bands(Bands{640, 640}, 0, 100) == 2);
    TEST_ASSERT(deepseek4_layer_major_pass_bands(Bands{640}, 0, 100) == 1);
    // Uneven bands.
    TEST_ASSERT(deepseek4_layer_major_pass_bands(Bands{640, 512, 700, 640}, 0, 1852) == 3);
    TEST_ASSERT(deepseek4_layer_major_pass_bands(Bands{640, 512, 700, 640}, 0, 1851) == 2);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

struct DeepSeek4FixtureOptions {
    bool include_vocab_size = true;
    uint32_t vocab_size = 128;
    bool write_compress_ratios = false;
    gguf_type compress_ratios_type = GGUF_TYPE_UINT32;
    int32_t eos_id = -1;
    int32_t eot_id = -1;
    uint32_t block_count = 43;
    bool image_biases = false;
    int missing_image_bias = -1;
    int malformed_image_bias = -1;
    ggml_type image_bias_type = GGML_TYPE_F32;
    int image_bias_width = 256;
    int image_bias_rows = 1;
    bool add_mtp_image_bias = false;
    bool llama_cpp_image_bias_names = false;  // "blk.N.exp_probs_b_vl.bias"
};

static std::string make_temp_gguf_path(const char * prefix) {
    char path[] = "/tmp/deepseek4-loader-XXXXXX";
    const int fd = mkstemp(path);
    if (fd >= 0) {
        close(fd);
        unlink(path);
    }
    return std::string(path) + "-" + prefix + ".gguf";
}

static std::string write_deepseek4_loader_fixture(const DeepSeek4FixtureOptions & opts) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "deepseek4");
    gguf_set_val_u32(g, "deepseek4.block_count", opts.block_count);
    gguf_set_val_u32(g, "deepseek4.embedding_length", 4096);
    if (opts.include_vocab_size) {
        gguf_set_val_u32(g, "deepseek4.vocab_size", opts.vocab_size);
    }
    gguf_set_val_u32(g, "deepseek4.attention.head_count", 64);
    gguf_set_val_u32(g, "deepseek4.attention.head_count_kv", 1);
    gguf_set_val_u32(g, "deepseek4.attention.key_length", 512);
    gguf_set_val_u32(g, "deepseek4.rope.dimension_count", 64);
    gguf_set_val_u32(g, "deepseek4.attention.q_lora_rank", 1024);
    gguf_set_val_u32(g, "deepseek4.attention.output_lora_rank", 1024);
    gguf_set_val_u32(g, "deepseek4.attention.output_group_count", 8);
    gguf_set_val_u32(g, "deepseek4.expert_count", 256);
    gguf_set_val_u32(g, "deepseek4.expert_used_count", 6);
    gguf_set_val_u32(g, "deepseek4.expert_shared_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_feed_forward_length", 2048);
    gguf_set_val_u32(g, "deepseek4.hash_layer_count", 3);
    gguf_set_val_u32(g, "deepseek4.attention.sliding_window", 128);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.head_count", 64);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.key_length", 128);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.top_k", 512);
    gguf_set_val_u32(g, "deepseek4.hyper_connection.count", 4);
    gguf_set_val_u32(g, "deepseek4.hyper_connection.sinkhorn_iterations", 20);

    if (opts.write_compress_ratios) {
        std::vector<uint32_t> ratios(43, 4);
        ratios[0] = 0;
        ratios[1] = 0;
        switch (opts.compress_ratios_type) {
        case GGUF_TYPE_UINT32:
            gguf_set_arr_data(g, "deepseek4.attention.compress_ratios",
                              GGUF_TYPE_UINT32, ratios.data(), ratios.size());
            break;
        case GGUF_TYPE_INT32: {
            std::vector<int32_t> vals(ratios.begin(), ratios.end());
            gguf_set_arr_data(g, "deepseek4.attention.compress_ratios",
                              GGUF_TYPE_INT32, vals.data(), vals.size());
            break;
        }
        default: {
            std::vector<int16_t> vals(ratios.begin(), ratios.end());
            gguf_set_arr_data(g, "deepseek4.attention.compress_ratios",
                              opts.compress_ratios_type, vals.data(), vals.size());
            break;
        }
        }
    }

    if (opts.eos_id >= 0) {
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", (uint32_t)opts.eos_id);
    }
    if (opts.eot_id >= 0) {
        gguf_set_val_u32(g, "tokenizer.ggml.eot_token_id", (uint32_t)opts.eot_id);
    }

    ggml_context * tensor_ctx = nullptr;
    if (opts.image_biases) {
        tensor_ctx = ggml_init({1u << 20, nullptr, false});
        for (int layer = 0; layer < (opts.add_mtp_image_bias ? 44 : 43); ++layer) {
            if (layer == opts.missing_image_bias) continue;
            const bool malformed = layer == opts.malformed_image_bias;
            ggml_tensor * bias = ggml_new_tensor_2d(tensor_ctx,
                malformed ? opts.image_bias_type : GGML_TYPE_F32,
                malformed ? opts.image_bias_width : 256,
                malformed ? opts.image_bias_rows : 1);
            const std::string name = opts.llama_cpp_image_bias_names
                ? "blk." + std::to_string(layer) + ".exp_probs_b_vl.bias"
                : "layers." + std::to_string(layer) + ".ffn.gate.bias_vl";
            ggml_set_name(bias, name.c_str());
            std::memset(bias->data, 0, ggml_nbytes(bias));
            if (bias->type == GGML_TYPE_F32) {
                std::fill_n(static_cast<float *>(bias->data), ggml_nelements(bias), float(layer + 1));
            }
            gguf_add_tensor(g, bias);
        }
    }
    const std::string path = make_temp_gguf_path("fixture");
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    if (tensor_ctx) ggml_free(tensor_ctx);
    return path;
}

static std::string write_deepseek4_tensor_fixture() {
    ggml_init_params ip{};
    ip.mem_size = 1u << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();

    gguf_set_val_str(g, "general.architecture", "deepseek4");
    gguf_set_val_u32(g, "deepseek4.block_count", 1);
    gguf_set_val_u32(g, "deepseek4.embedding_length", 4);
    gguf_set_val_u32(g, "deepseek4.vocab_size", 8);
    gguf_set_val_u32(g, "deepseek4.attention.head_count", 1);
    gguf_set_val_u32(g, "deepseek4.attention.head_count_kv", 1);
    gguf_set_val_u32(g, "deepseek4.attention.key_length", 4);
    gguf_set_val_u32(g, "deepseek4.rope.dimension_count", 4);
    gguf_set_val_u32(g, "deepseek4.attention.q_lora_rank", 4);
    gguf_set_val_u32(g, "deepseek4.attention.output_lora_rank", 4);
    gguf_set_val_u32(g, "deepseek4.attention.output_group_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_used_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_shared_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_feed_forward_length", 8);
    gguf_set_val_u32(g, "deepseek4.hash_layer_count", 0);
    gguf_set_val_u32(g, "deepseek4.attention.sliding_window", 8);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.head_count", 1);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.key_length", 4);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.top_k", 1);
    gguf_set_val_u32(g, "deepseek4.hyper_connection.count", 1);
    gguf_set_val_u32(g, "deepseek4.hyper_connection.sinkhorn_iterations", 1);

    ggml_tensor * tok = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
    ggml_set_name(tok, "token_embd.weight");
    std::memset(tok->data, 0, ggml_nbytes(tok));
    gguf_add_tensor(g, tok);

    const std::string path = make_temp_gguf_path("tensor");
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

struct DSparkFixtureOptions {
    bool wrong_main_norm_shape = false;
    bool add_unknown_tensor = false;
};

static std::string write_dspark_loader_fixture(const DSparkFixtureOptions & opts = {}) {
    ggml_init_params ip{};
    ip.mem_size = 4u << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();

    const char * arch = "deepseek4-dflash-draft";
    const std::string p = std::string(arch) + ".";
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_u32(g, (p + "block_count").c_str(), 1);
    gguf_set_val_u32(g, (p + "embedding_length").c_str(), 4);
    gguf_set_val_u32(g, (p + "vocab_size").c_str(), 8);
    gguf_set_val_u32(g, (p + "attention.head_count").c_str(), 1);
    gguf_set_val_u32(g, (p + "attention.head_count_kv").c_str(), 1);
    gguf_set_val_u32(g, (p + "attention.key_length").c_str(), 4);
    gguf_set_val_u32(g, (p + "rope.dimension_count").c_str(), 4);
    gguf_set_val_u32(g, (p + "attention.q_lora_rank").c_str(), 4);
    gguf_set_val_u32(g, (p + "attention.output_lora_rank").c_str(), 4);
    gguf_set_val_u32(g, (p + "attention.output_group_count").c_str(), 1);
    gguf_set_val_u32(g, (p + "expert_count").c_str(), 2);
    gguf_set_val_u32(g, (p + "expert_used_count").c_str(), 1);
    gguf_set_val_u32(g, (p + "expert_shared_count").c_str(), 1);
    gguf_set_val_u32(g, (p + "expert_feed_forward_length").c_str(), 8);
    gguf_set_val_u32(g, (p + "hash_layer_count").c_str(), 0);
    gguf_set_val_u32(g, (p + "attention.sliding_window").c_str(), 8);
    gguf_set_val_u32(g, (p + "attention.indexer.head_count").c_str(), 1);
    gguf_set_val_u32(g, (p + "attention.indexer.key_length").c_str(), 4);
    gguf_set_val_u32(g, (p + "attention.indexer.top_k").c_str(), 1);
    gguf_set_val_u32(g, (p + "hyper_connection.count").c_str(), 1);
    gguf_set_val_u32(g, (p + "hyper_connection.sinkhorn_iterations").c_str(), 1);
    gguf_set_val_u32(g, (p + "dflash.n_target_layers").c_str(), 1);
    gguf_set_val_u32(g, (p + "dflash.block_size").c_str(), 2);
    gguf_set_val_u32(g, (p + "dflash.mask_token_id").c_str(), 7);
    gguf_set_val_u32(g, (p + "dflash.head_hc_enabled").c_str(), 1);
    gguf_set_val_u32(g, (p + "dflash.dspark.enabled").c_str(), 1);
    gguf_set_val_u32(g, (p + "dflash.dspark.markov_rank").c_str(), 2);
    gguf_set_val_u32(g, (p + "dflash.dspark.vocab_size").c_str(), 8);
    const int32_t capture_ids[] = {0};
    gguf_set_arr_data(g, (p + "dflash.capture_layer_ids").c_str(),
                      GGUF_TYPE_INT32, capture_ids, 1);

    auto add1 = [&](const char * name, int64_t n0) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(g, t);
    };
    auto add2 = [&](const char * name, int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(g, t);
    };
    auto add3 = [&](const char * name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(g, t);
    };

    add1("output_norm.weight", 4);
    add2("output_hc_fn.weight", 4, 1);
    add1("output_hc_scale.weight", 1);
    add1("output_hc_base.weight", 1);
    add2("dflash.fc.weight", 4, 4);
    add1("dflash.hidden_norm.weight", opts.wrong_main_norm_shape ? 3 : 4);
    add2("dflash.dspark.markov.w1", 2, 8);
    add2("dflash.dspark.markov.w2", 2, 8);

    add1("blk.0.attn_norm.weight", 4);
    add2("blk.0.attn_q_a.weight", 4, 4);
    add1("blk.0.attn_q_a_norm.weight", 4);
    add2("blk.0.attn_q_b.weight", 4, 4);
    add2("blk.0.attn_kv.weight", 4, 4);
    add1("blk.0.attn_kv_a_norm.weight", 4);
    add2("blk.0.attn_output_a.weight", 4, 4);
    add2("blk.0.attn_output_b.weight", 4, 4);
    add2("blk.0.hc_attn_fn.weight", 4, 3);
    add1("blk.0.hc_attn_scale.weight", 3);
    add1("blk.0.hc_attn_base.weight", 3);
    add1("blk.0.ffn_norm.weight", 4);
    add2("blk.0.ffn_gate_inp.weight", 4, 2);
    add3("blk.0.ffn_gate_exps.weight", 4, 8, 2);
    add3("blk.0.ffn_up_exps.weight", 4, 8, 2);
    add3("blk.0.ffn_down_exps.weight", 8, 4, 2);
    add2("blk.0.ffn_gate_shexp.weight", 4, 8);
    add2("blk.0.ffn_up_shexp.weight", 4, 8);
    add2("blk.0.ffn_down_shexp.weight", 8, 4);
    add2("blk.0.hc_ffn_fn.weight", 4, 3);
    add1("blk.0.hc_ffn_scale.weight", 3);
    add1("blk.0.hc_ffn_base.weight", 3);
    if (opts.add_unknown_tensor) add2("token_embd.weight", 4, 8);

    const std::string path = make_temp_gguf_path("dspark");
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static ggml_context * make_test_context(size_t mem_size) {
    ggml_init_params params = {};
    params.mem_size = mem_size;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    return ggml_init(params);
}

static void test_chunked_graph_allocator(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_chunked_graph_allocator ...");
    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    // The input and output must coexist. Each fits under the cap, while their
    // combined live range does not, so the allocator must create two chunks.
    constexpr int64_t n_elements = 96 * 1024; // 384 KiB of F32
    ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    ggml_set_input(input);
    ggml_tensor * output = ggml_dup(ctx, input);
    ggml_set_output(output);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);

    constexpr size_t max_chunk_size = 512u * 1024u;
    ggml_gallocr_t alloc = ggml_gallocr_new_with_max_chunk_size(
        ggml_backend_get_default_buffer_type(backend), max_chunk_size);
    TEST_ASSERT_MSG(alloc != nullptr, "chunked graph allocator creation failed");
    if (alloc) {
        TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(alloc, graph),
                        "chunked graph allocation failed");
        TEST_ASSERT_MSG(ggml_gallocr_get_buffer_n_chunks(alloc, 0) == 2,
                        "graph allocator did not split the backing buffer");
        ggml_gallocr_free(alloc);
    }
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// Minimal DSpark head: zero lm_head and Markov weights (every logit ties) and
// a confidence projection that reads the first pre-norm hidden component.
// Freeing the fixture notes a drafter lifecycle exactly like the production
// free paths, so the fused chain-graph cache can never outlive its tensors.
class DSparkChainFixture {
public:
    static constexpr int hidden = 2;
    static constexpr int rank = 1;
    static constexpr int vocab = 3;

    explicit DSparkChainFixture(ggml_backend_t backend) {
        ctx_ = make_test_context();
        TEST_ASSERT_MSG(ctx_ != nullptr, "ggml_init failed");
        if (!ctx_) return;

        lm_head_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, hidden, vocab);
        ggml_tensor * markov_w1 =
            ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, rank, vocab);
        ggml_tensor * markov_w2 =
            ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, rank, vocab);
        ggml_tensor * confidence_w =
            ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, hidden + rank, 1);
        ggml_tensor * confidence_b =
            ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, 1);

        buf_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
        TEST_ASSERT_MSG(buf_ != nullptr, "weight allocation failed");
        if (!buf_) return;

        const std::vector<float> zeros_lm((size_t) hidden * vocab, 0.0f);
        const std::vector<float> zeros_markov((size_t) rank * vocab, 0.0f);
        const std::vector<float> confidence_weight = {1.0f, 0.0f, 0.0f};
        const float zero = 0.0f;
        ggml_backend_tensor_set(lm_head_, zeros_lm.data(), 0,
                                zeros_lm.size() * sizeof(float));
        ggml_backend_tensor_set(markov_w1, zeros_markov.data(), 0,
                                zeros_markov.size() * sizeof(float));
        ggml_backend_tensor_set(markov_w2, zeros_markov.data(), 0,
                                zeros_markov.size() * sizeof(float));
        ggml_backend_tensor_set(confidence_w, confidence_weight.data(), 0,
                                confidence_weight.size() * sizeof(float));
        ggml_backend_tensor_set(confidence_b, &zero, 0, sizeof(zero));

        dw_.n_embd = hidden;
        dw_.dspark.enabled = true;
        dw_.dspark.markov_rank = rank;
        dw_.dspark.vocab_size = vocab;
        dw_.dspark.confidence_dim = hidden + rank;
        dw_.dspark.markov_w1 = markov_w1;
        dw_.dspark.markov_w2 = markov_w2;
        dw_.dspark.confidence_w = confidence_w;
        dw_.dspark.confidence_b = confidence_b;
    }

    DSparkChainFixture(const DSparkChainFixture &) = delete;
    DSparkChainFixture & operator=(const DSparkChainFixture &) = delete;

    ~DSparkChainFixture() {
        dspark_note_drafter_lifecycle();
        if (buf_) ggml_backend_buffer_free(buf_);
        if (ctx_) ggml_free(ctx_);
    }

    bool ok() const { return ctx_ != nullptr && buf_ != nullptr; }
    const DraftWeights & weights() const { return dw_; }
    ggml_tensor * lm_head() const { return lm_head_; }

private:
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    ggml_tensor * lm_head_ = nullptr;
    DraftWeights dw_{};
};

static void test_dspark_confidence_uses_separate_hidden(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_dspark_confidence_uses_separate_hidden ...");

    constexpr int hidden = DSparkChainFixture::hidden;
    constexpr int q_len = 2;  // dummy seed row + one candidate row

    DSparkChainFixture fixture(backend);
    if (!fixture.ok()) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }
    const DraftWeights & dw = fixture.weights();
    ggml_tensor * lm_head = fixture.lm_head();

    // Both calls use the same normalized candidate hidden (all zero), so token
    // logits and Markov correction are identical. Only the reference-faithful
    // confidence input differs: its candidate row starts with 2.0.
    const std::vector<float> normalized_hidden((size_t) hidden * q_len, 0.0f);
    const std::vector<float> confidence_hidden = {0.0f, 0.0f, 2.0f, -3.0f};
    std::vector<int32_t> separate_tokens;
    std::vector<float> separate_confidence;
    std::vector<float> separate_margin;
    const bool separate_ok = dspark_markov_correct_greedy_chain_fused(
        dw, backend, lm_head, normalized_hidden.data(), q_len, 0,
        separate_tokens, &separate_confidence, confidence_hidden.data(),
        &separate_margin);

    std::vector<int32_t> legacy_tokens;
    std::vector<float> legacy_confidence;
    const bool legacy_ok = dspark_markov_correct_greedy_chain_fused(
        dw, backend, lm_head, normalized_hidden.data(), q_len, 0,
        legacy_tokens, &legacy_confidence);

    TEST_ASSERT_MSG(separate_ok, "separate-confidence fused graph failed");
    TEST_ASSERT_MSG(legacy_ok, "legacy-confidence fused graph failed");
    TEST_ASSERT(separate_tokens == legacy_tokens);
    TEST_ASSERT(separate_confidence.size() == 1);
    TEST_ASSERT(legacy_confidence.size() == 1);
    TEST_ASSERT(separate_margin.size() == 1);
    if (separate_confidence.size() == 1 && legacy_confidence.size() == 1) {
        const float expected_separate = 1.0f / (1.0f + std::exp(-2.0f));
        TEST_ASSERT_MSG(nearly_equal(separate_confidence[0], expected_separate),
                        "confidence did not use the separate pre-norm hidden");
        TEST_ASSERT_MSG(nearly_equal(legacy_confidence[0], 0.5f),
                        "legacy confidence fallback changed");
    }
    if (separate_margin.size() == 1) {
        TEST_ASSERT_MSG(nearly_equal(separate_margin[0], 0.0f),
                        "tied logits did not produce a zero top-two margin");
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_swiglu_ds4_cpu_correctness(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_swiglu_ds4_cpu_correctness ...");

    constexpr int dim = 17;
    constexpr int rows = 3;
    constexpr float clamp = 1.5f;
    std::vector<float> gate((size_t) dim * rows);
    std::vector<float> up((size_t) dim * rows);
    std::vector<float> expected((size_t) dim * rows);
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = 0.25f * (float) ((int) (i % 15) - 7);
        up[i] = 0.375f * (float) ((int) (i % 11) - 5);
        const float gate_clamped = std::min(gate[i], clamp);
        const float up_clamped = std::clamp(up[i], -clamp, clamp);
        expected[i] = up_clamped * gate_clamped / (1.0f + std::exp(-gate_clamped));
    }

    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * gate_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, rows);
    ggml_tensor * up_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, rows);
    ggml_set_input(gate_t);
    ggml_set_input(up_t);
    ggml_tensor * out_t = ggml_swiglu_ds4_split(ctx, gate_t, up_t, clamp);
    ggml_set_output(out_t);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(gf, out_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
    ggml_backend_tensor_set(gate_t, gate.data(), 0, gate.size() * sizeof(float));
    ggml_backend_tensor_set(up_t, up.data(), 0, up.size() * sizeof(float));
    TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(out_t, actual.data(), 0, actual.size() * sizeof(float));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);

    for (size_t i = 0; i < actual.size(); ++i) {
        TEST_ASSERT_MSG(
            nearly_equal(actual[i], expected[i], 1.0e-6f, 1.0e-6f),
            "SWIGLU_DS4 output mismatch");
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_top6_head4_tail2_route_slices(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_top6_head4_tail2_route_slices ...");

    constexpr int route_width = 6;
    constexpr int n_tokens = 4;
    std::vector<int32_t> selected_values(route_width * n_tokens);
    std::vector<float> weight_values(route_width * n_tokens);
    std::vector<int32_t> expected_head_ids;
    std::vector<int32_t> expected_tail_ids;
    std::vector<float> expected_head_weights;
    std::vector<float> expected_tail_weights;
    for (int token = 0; token < n_tokens; ++token) {
        for (int route = 0; route < route_width; ++route) {
            const size_t index = (size_t) token * route_width + route;
            selected_values[index] = token * 10 + route;
            weight_values[index] = (float) (token * 10 + route) + 0.25f;
            if (route < 4) {
                expected_head_ids.push_back(selected_values[index]);
                expected_head_weights.push_back(weight_values[index]);
            } else {
                expected_tail_ids.push_back(selected_values[index]);
                expected_tail_weights.push_back(weight_values[index]);
            }
        }
    }

    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * selected = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, route_width, n_tokens);
    ggml_tensor * weights = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, route_width, n_tokens);
    ggml_set_input(selected);
    ggml_set_input(weights);

    DeepSeek4Head4Tail2Routes routes;
    TEST_ASSERT(build_deepseek4_head4_tail2_routes(
        ctx, selected, weights, n_tokens, routes));
    TEST_ASSERT(routes.head_ids && routes.head_weights &&
                routes.tail_ids && routes.tail_weights);
    if (!routes.head_ids || !routes.head_weights ||
        !routes.tail_ids || !routes.tail_weights) {
        ggml_free(ctx);
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    TEST_ASSERT(routes.head_ids->ne[0] == 4);
    TEST_ASSERT(routes.head_ids->ne[1] == n_tokens);
    TEST_ASSERT(routes.head_weights->ne[0] == 4);
    TEST_ASSERT(routes.head_weights->ne[1] == n_tokens);
    TEST_ASSERT(routes.tail_ids->ne[0] == 2);
    TEST_ASSERT(routes.tail_ids->ne[1] == n_tokens);
    TEST_ASSERT(routes.tail_weights->ne[0] == 2);
    TEST_ASSERT(routes.tail_weights->ne[1] == n_tokens);

    const ggml_tensor * outputs[] = {
        routes.head_ids,
        routes.head_weights,
        routes.tail_ids,
        routes.tail_weights,
    };
    const ggml_tensor * sources[] = {
        selected,
        weights,
        selected,
        weights,
    };
    for (size_t i = 0; i < 4; ++i) {
        TEST_ASSERT(outputs[i]->op == GGML_OP_CONT);
        TEST_ASSERT(outputs[i]->src[0] != nullptr);
        if (outputs[i]->src[0]) {
            TEST_ASSERT(outputs[i]->src[0]->view_src == sources[i]);
            TEST_ASSERT(outputs[i]->src[0]->nb[1] == sources[i]->nb[1]);
        }
        ggml_set_output(const_cast<ggml_tensor *>(outputs[i]));
    }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);
    for (ggml_tensor * output : {
             routes.head_ids,
             routes.head_weights,
             routes.tail_ids,
             routes.tail_weights}) {
        ggml_build_forward_expand(graph, output);
    }
    int cont_nodes = 0;
    int concat_nodes = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        cont_nodes += node->op == GGML_OP_CONT;
        concat_nodes += node->op == GGML_OP_CONCAT;
    }
    TEST_ASSERT(cont_nodes == 4);
    TEST_ASSERT(concat_nodes == 0);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    ggml_backend_tensor_set(selected, selected_values.data(), 0,
                            selected_values.size() * sizeof(int32_t));
    ggml_backend_tensor_set(weights, weight_values.data(), 0,
                            weight_values.size() * sizeof(float));
    TEST_ASSERT(ggml_backend_graph_compute(backend, graph) ==
                GGML_STATUS_SUCCESS);

    std::vector<int32_t> actual_head_ids(expected_head_ids.size());
    std::vector<int32_t> actual_tail_ids(expected_tail_ids.size());
    std::vector<float> actual_head_weights(expected_head_weights.size());
    std::vector<float> actual_tail_weights(expected_tail_weights.size());
    ggml_backend_tensor_get(routes.head_ids, actual_head_ids.data(), 0,
                            actual_head_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_get(routes.tail_ids, actual_tail_ids.data(), 0,
                            actual_tail_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_get(routes.head_weights,
                            actual_head_weights.data(), 0,
                            actual_head_weights.size() * sizeof(float));
    ggml_backend_tensor_get(routes.tail_weights,
                            actual_tail_weights.data(), 0,
                            actual_tail_weights.size() * sizeof(float));
    TEST_ASSERT(actual_head_ids == expected_head_ids);
    TEST_ASSERT(actual_tail_ids == expected_tail_ids);
    TEST_ASSERT(actual_head_weights == expected_head_weights);
    TEST_ASSERT(actual_tail_weights == expected_tail_weights);

    DeepSeek4Head4Tail2Routes invalid;
    ggml_tensor * five_routes = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, 5, n_tokens);
    ggml_tensor * integer_weights = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, route_width, n_tokens);
    TEST_ASSERT(!build_deepseek4_head4_tail2_routes(
        ctx, five_routes, weights, n_tokens, invalid));
    TEST_ASSERT(!build_deepseek4_head4_tail2_routes(
        ctx, selected, integer_weights, n_tokens, invalid));
    TEST_ASSERT(!build_deepseek4_head4_tail2_routes(
        ctx, selected, weights, 0, invalid));

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_grouped_output_projection_cpu(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_grouped_output_projection_cpu ...");

    constexpr int group_width = 4;
    constexpr int n_groups = 3;
    constexpr int n_tokens = 5;
    constexpr int n_outputs = 4;
    constexpr int flat_width = group_width * n_groups;

    std::vector<float> weights((size_t) flat_width * n_outputs);
    std::vector<float> grouped((size_t) group_width * n_tokens * n_groups);
    std::vector<float> expected((size_t) n_outputs * n_tokens, 0.0f);
    for (int output = 0; output < n_outputs; ++output) {
        for (int k = 0; k < flat_width; ++k) {
            weights[(size_t) output * flat_width + k] =
                0.03125f * (float) ((output + 1) * (k - 5));
        }
    }
    for (int group = 0; group < n_groups; ++group) {
        for (int token = 0; token < n_tokens; ++token) {
            for (int k = 0; k < group_width; ++k) {
                grouped[(size_t) group * n_tokens * group_width +
                        (size_t) token * group_width + k] =
                    10.0f * (float) group + 0.5f * (float) token +
                    0.125f * (float) k;
            }
        }
    }
    for (int token = 0; token < n_tokens; ++token) {
        for (int output = 0; output < n_outputs; ++output) {
            float sum = 0.0f;
            for (int group = 0; group < n_groups; ++group) {
                for (int k = 0; k < group_width; ++k) {
                    const float value =
                        grouped[(size_t) group * n_tokens * group_width +
                                (size_t) token * group_width + k];
                    sum += weights[(size_t) output * flat_width +
                                   group * group_width + k] * value;
                }
            }
            expected[(size_t) token * n_outputs + output] = sum;
        }
    }

    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) return;
    ggml_tensor * weights_t =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, flat_width, n_outputs);
    ggml_tensor * grouped_t = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, group_width, n_tokens, n_groups);
    ggml_set_input(weights_t);
    ggml_set_input(grouped_t);
    ggml_tensor * output_t =
        ggml_mul_mat_grouped_src(ctx, weights_t, grouped_t);
    TEST_ASSERT_MSG(output_t->op == GGML_OP_MUL_MAT_GROUPED_SRC,
                    "grouped projection must use a distinct backend contract");
    ggml_set_output(output_t);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(alloc, graph),
                    "grouped projection graph allocation failed");
    ggml_backend_tensor_set(weights_t, weights.data(), 0,
                            weights.size() * sizeof(float));
    ggml_backend_tensor_set(grouped_t, grouped.data(), 0,
                            grouped.size() * sizeof(float));
    TEST_ASSERT_MSG(ggml_backend_graph_compute(backend, graph) ==
                        GGML_STATUS_SUCCESS,
                    "grouped projection graph compute failed");
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output_t, actual.data(), 0,
                            actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        TEST_ASSERT_MSG(nearly_equal(actual[i], expected[i]),
                        "grouped projection output mismatch");
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_flash_attention_cpu_rejected(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_ds4_flash_attention_cpu_rejected ...");
    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) return;
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 2, 4);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 8, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 2);
    ggml_tensor * op = ggml_flash_attn_ext(
        ctx, q, k, k, mask, 1.0f / std::sqrt(512.0f), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(op, 4, 4, 0, 4);
    TEST_ASSERT(ggml_flash_attn_ext_is_ds4(op));
    TEST_ASSERT_MSG(!ggml_backend_supports_op(backend, op),
                    "CPU accepted the DS4 flash-attention contract");
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static float reference_e2m1_round(float value) {
    static constexpr float levels[] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    };
    const float sign = value < 0.0f ? -1.0f : 1.0f;
    const float magnitude = std::min(std::fabs(value), 6.0f);
    int best = 0;
    float best_diff = std::fabs(magnitude - levels[0]);
    for (int i = 1; i < 8; ++i) {
        const float diff = std::fabs(magnitude - levels[i]);
        if (diff < best_diff ||
            (diff == best_diff && (i & 1) == 0 && (best & 1) != 0)) {
            best = i;
            best_diff = diff;
        }
    }
    return sign * levels[best];
}

static void reference_ds4_indexer_qat(float * row) {
    for (int stride = 1; stride < 128; stride <<= 1) {
        for (int base = 0; base < 128; base += 2 * stride) {
            for (int i = 0; i < stride; ++i) {
                const float a = row[base + i];
                const float b = row[base + stride + i];
                row[base + i] = a + b;
                row[base + stride + i] = a - b;
            }
        }
    }
    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) row[i] *= inv_sqrt_128;
    for (int block = 0; block < 4; ++block) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(row[block * 32 + i]));
        }
        amax = std::max(amax, 7.052966104933725e-38f);
        const float scale = std::exp2(std::ceil(std::log2(amax / 6.0f)));
        for (int i = 0; i < 32; ++i) {
            const int index = block * 32 + i;
            const float normalized =
                std::clamp(row[index] / scale, -6.0f, 6.0f);
            row[index] = reference_e2m1_round(normalized) * scale;
        }
    }
}

static void test_indexer_qat_cpu(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_indexer_qat_cpu ...");
    constexpr int n_head = 3;
    constexpr int n_tokens = 2;
    std::vector<float> input((size_t) 128 * n_head * n_tokens);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = 0.35f * std::sin(0.17f * (float) i) +
                   0.08f * (float) ((int) (i % 11) - 5);
    }
    std::vector<float> expected = input;
    for (int row = 0; row < n_head * n_tokens; ++row) {
        reference_ds4_indexer_qat(expected.data() + (size_t) row * 128);
    }
    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) return;
    ggml_tensor * input_t = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, 128, n_head, n_tokens);
    ggml_set_input(input_t);
    ggml_tensor * output_t = ggml_ds4_indexer_qat(ctx, input_t);
    ggml_set_output(output_t);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(alloc, graph),
                    "indexer QAT graph allocation failed");
    ggml_backend_tensor_set(input_t, input.data(), 0,
                            input.size() * sizeof(float));
    TEST_ASSERT_MSG(ggml_backend_graph_compute(backend, graph) ==
                        GGML_STATUS_SUCCESS,
                    "indexer QAT graph compute failed");
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output_t, actual.data(), 0,
                            actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        TEST_ASSERT_MSG(nearly_equal(actual[i], expected[i], 1e-6f, 1e-6f),
                        "indexer QAT output mismatch");
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_indexer_score_cpu(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_indexer_score_cpu ...");
    constexpr int n_head = 3;
    constexpr int n_tokens = 6;
    constexpr int n_comp = 4;
    constexpr int kv_start = 2;
    constexpr int ratio = 4;
    std::vector<float> q((size_t) 128 * n_head * n_tokens);
    std::vector<float> weights((size_t) n_head * n_tokens);
    std::vector<float> comp_f32((size_t) 128 * n_comp);
    std::vector<ggml_fp16_t> comp_f16(comp_f32.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = 0.025f * (float) ((int) (i % 29) - 14);
    }
    for (int token = 0; token < n_tokens; ++token) {
        for (int head = 0; head < n_head; ++head) {
            weights[(size_t) token * n_head + head] =
                0.25f + 0.1f * (float) head + 0.03f * (float) token;
        }
    }
    for (int comp = 0; comp < n_comp; ++comp) {
        for (int d = 0; d < 128; ++d) {
            comp_f32[(size_t) comp * 128 + d] =
                0.04f * (float) (((comp + 2) * (d + 3)) % 23 - 11);
        }
    }
    ggml_fp32_to_fp16_row(comp_f32.data(), comp_f16.data(),
                          (int64_t) comp_f32.size());
    std::vector<float> expected((size_t) n_comp * n_tokens);
    std::vector<float> visibility_mask((size_t) n_comp * n_tokens, 0.0f);
    std::vector<float> masked_expected((size_t) n_comp * n_tokens);
    for (int token = 0; token < n_tokens; ++token) {
        const int visible = (kv_start + token + 1) / ratio;
        for (int comp = 0; comp < n_comp; ++comp) {
            float score = 0.0f;
            for (int head = 0; head < n_head; ++head) {
                const float * q_row = q.data() +
                    ((size_t) token * n_head + head) * 128;
                const ggml_fp16_t * k_row =
                    comp_f16.data() + (size_t) comp * 128;
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    dot += q_row[d] * ggml_fp16_to_fp32(k_row[d]);
                }
                score += std::max(dot, 0.0f) *
                    weights[(size_t) token * n_head + head];
            }
            const size_t index = (size_t) token * n_comp + comp;
            expected[index] = comp < visible ? score : -1.0e30f;
            if ((token + 2 * comp) % 5 == 0) {
                visibility_mask[index] = -1.0e30f;
            }
            masked_expected[index] = visibility_mask[index] <= -1.0e20f
                ? -1.0e30f : score;
        }
    }

    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) return;
    ggml_tensor * q_t = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, 128, n_head, n_tokens);
    ggml_tensor * weights_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_head, n_tokens);
    ggml_tensor * comp_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, 128, n_comp);
    ggml_tensor * visibility_mask_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_comp, n_tokens);
    ggml_set_input(q_t);
    ggml_set_input(weights_t);
    ggml_set_input(comp_t);
    ggml_set_input(visibility_mask_t);
    ggml_tensor * scores_t = ggml_ds4_indexer_score(
        ctx, q_t, weights_t, comp_t, kv_start, ratio);
    ggml_tensor * masked_scores_t = ggml_ds4_indexer_score_masked(
        ctx, q_t, weights_t, comp_t, visibility_mask_t, kv_start, ratio);
    ggml_set_output(scores_t);
    ggml_set_output(masked_scores_t);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, scores_t);
    ggml_build_forward_expand(graph, masked_scores_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(alloc, graph),
                    "indexer score graph allocation failed");
    ggml_backend_tensor_set(q_t, q.data(), 0, q.size() * sizeof(float));
    ggml_backend_tensor_set(weights_t, weights.data(), 0,
                            weights.size() * sizeof(float));
    ggml_backend_tensor_set(comp_t, comp_f16.data(), 0,
                            comp_f16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(visibility_mask_t, visibility_mask.data(), 0,
                            visibility_mask.size() * sizeof(float));
    TEST_ASSERT_MSG(ggml_backend_graph_compute(backend, graph) ==
                        GGML_STATUS_SUCCESS,
                    "indexer score graph compute failed");
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(scores_t, actual.data(), 0,
                            actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        TEST_ASSERT_MSG(nearly_equal(actual[i], expected[i], 2e-5f, 2e-5f),
                        "indexer score output mismatch");
    }
    std::vector<float> masked_actual(masked_expected.size());
    ggml_backend_tensor_get(masked_scores_t, masked_actual.data(), 0,
                            masked_actual.size() * sizeof(float));
    for (size_t i = 0; i < masked_actual.size(); ++i) {
        TEST_ASSERT_MSG(
            nearly_equal(masked_actual[i], masked_expected[i], 2e-5f, 2e-5f),
            "masked indexer score output mismatch");
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_indexer_mask_cpu(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_indexer_mask_cpu ...");
    constexpr int raw_rows = 3;
    constexpr int n_comp = 5;
    constexpr int n_tokens = 3;
    constexpr int top_k = 3;
    constexpr int n_attn = raw_rows + n_comp;
    std::vector<float> base((size_t) n_attn * n_tokens);
    for (int token = 0; token < n_tokens; ++token) {
        for (int row = 0; row < n_attn; ++row) {
            base[(size_t) token * n_attn + row] =
                100.0f * (float) token + (float) row + 0.25f;
        }
    }
    const std::vector<int32_t> selected = {
        4, 1, 1,
        0, -1, 3,
        2, 5, 4,
    };
    std::vector<float> expected((size_t) n_attn * n_tokens, -1.0e30f);
    for (int token = 0; token < n_tokens; ++token) {
        std::copy_n(base.data() + (size_t) token * n_attn, raw_rows,
                    expected.data() + (size_t) token * n_attn);
        for (int k = 0; k < top_k; ++k) {
            const int comp = selected[(size_t) token * top_k + k];
            if (comp >= 0 && comp < n_comp) {
                expected[(size_t) token * n_attn + raw_rows + comp] =
                    base[(size_t) token * n_attn + raw_rows + comp];
            }
        }
    }
    ggml_context * ctx = make_test_context();
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) return;
    ggml_tensor * base_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_attn, n_tokens);
    ggml_tensor * selected_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, top_k, n_tokens);
    ggml_set_input(base_t);
    ggml_set_input(selected_t);
    ggml_tensor * mask_t = ggml_ds4_indexer_mask(
        ctx, base_t, selected_t, raw_rows);
    ggml_set_output(mask_t);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, mask_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(alloc, graph),
                    "indexer mask graph allocation failed");
    ggml_backend_tensor_set(base_t, base.data(), 0,
                            base.size() * sizeof(float));
    ggml_backend_tensor_set(selected_t, selected.data(), 0,
                            selected.size() * sizeof(int32_t));
    TEST_ASSERT_MSG(ggml_backend_graph_compute(backend, graph) ==
                        GGML_STATUS_SUCCESS,
                    "indexer mask graph compute failed");
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(mask_t, actual.data(), 0,
                            actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        TEST_ASSERT_MSG(actual[i] == expected[i],
                        "indexer mask output mismatch");
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// ─── Engram apply against DeepSeek's reference (inference/model.py) ─────

// model.py Engram.forward in double precision, for one layer:
//   kv = wkv(keys); key_c, value = split(kv); weight = q * k
//   dot_c = sum_d h_c * weight_c * key_c * rstd(h_c) * rstd(key_c) / sqrt(dim)
//   gate_c = sigmoid(sign(dot_c) * sqrt(max(|dot_c|, 1e-6))); h_c += gate_c * value
// wkv is [n_out][key_width] (ggml row order), q and k are [n_hc][n_embd],
// h is [n_tokens][n_hc][n_embd], keys [n_tokens][key_width].
static void reference_engram_apply(const std::vector<float> & wkv, const std::vector<float> & q,
                                   const std::vector<float> & k, int n_embd, int n_hc, int key_width,
                                   double eps, int n_tokens, const std::vector<float> & keys,
                                   std::vector<double> & h, std::vector<double> & gates) {
    const int n_out = n_embd * (n_hc + 1);
    gates.assign((size_t) n_tokens * n_hc, 0.0);
    std::vector<double> kv((size_t) n_out);
    for (int t = 0; t < n_tokens; ++t) {
        const float * x = keys.data() + (size_t) t * key_width;
        for (int o = 0; o < n_out; ++o) {
            const float * row = wkv.data() + (size_t) o * key_width;
            double sum = 0.0;
            for (int i = 0; i < key_width; ++i) sum += (double) row[i] * (double) x[i];
            kv[(size_t) o] = sum;
        }
        const double * value = kv.data() + (size_t) n_hc * n_embd;
        for (int c = 0; c < n_hc; ++c) {
            double * hc = h.data() + ((size_t) t * n_hc + c) * n_embd;
            const double * key = kv.data() + (size_t) c * n_embd;
            double hh = 0.0, kk = 0.0, dot = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                hh += hc[d] * hc[d];
                kk += key[d] * key[d];
                dot += hc[d] * (double) q[(size_t) c * n_embd + d] * (double) k[(size_t) c * n_embd + d] * key[d];
            }
            dot *= 1.0 / std::sqrt(hh / n_embd + eps) / std::sqrt(kk / n_embd + eps) / std::sqrt((double) n_embd);
            const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
            const double gate = 1.0 / (1.0 + std::exp(-(dot < 0 ? -mag : mag)));
            gates[(size_t) t * n_hc + c] = gate;
            for (int d = 0; d < n_embd; ++d) hc[d] += gate * value[d];
        }
    }
}

struct EngramApplyError {
    double out_rel = 0.0;    // max |out - ref| / rms(ref update)
    double gate_abs = 0.0;   // max |gate - ref gate|
};

// Runs deepseek4_build_engram_apply on `backend` and compares it with the
// reference. wkv is uploaded as F16 (the released GGUF type) on GPUs. The CPU
// backend gets the same values as F32: which F16 matmul kernel a host build
// runs depends on the CPU it was compiled for (-march=native), and on one CI
// runner type it lands ~1e-3 off. The CPU case checks the graph, not that
// kernel.
static EngramApplyError run_engram_apply_case(ggml_backend_t backend, const std::vector<ggml_fp16_t> & wkv16,
                                              const std::vector<float> & q, const std::vector<float> & k,
                                              int n_embd, int n_hc, int key_width, float eps, int n_tokens,
                                              const std::vector<float> & keys, const std::vector<float> & h) {
    EngramApplyError err;
    const int n_out = n_embd * (n_hc + 1);
    ggml_init_params params{};
    params.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false);
    params.no_alloc = true;
    ggml_context * wctx = ggml_init(params);
    const bool f32_weights = ggml_backend_is_cpu(backend);
    ggml_tensor * wkv_t = ggml_new_tensor_2d(wctx, f32_weights ? GGML_TYPE_F32 : GGML_TYPE_F16,
                                             key_width, n_out);
    ggml_tensor * q_t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, n_hc);
    ggml_tensor * k_t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, n_hc);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    TEST_ASSERT_MSG(wbuf != nullptr, "engram weight buffer");
    if (!wbuf) { ggml_free(wctx); return {1e30, 1e30}; }
    if (f32_weights) {
        std::vector<float> wkv_up(wkv16.size());
        ggml_fp16_to_fp32_row(wkv16.data(), wkv_up.data(), (int64_t) wkv16.size());
        ggml_backend_tensor_set(wkv_t, wkv_up.data(), 0, wkv_up.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(wkv_t, wkv16.data(), 0, wkv16.size() * sizeof(ggml_fp16_t));
    }
    ggml_backend_tensor_set(q_t, q.data(), 0, q.size() * sizeof(float));
    ggml_backend_tensor_set(k_t, k.data(), 0, k.size() * sizeof(float));
    DeepSeek4Layer L{};
    L.engram_wkv = wkv_t;
    L.engram_q = q_t;
    L.engram_k = k_t;

    // The host-path runner (chunks of 256 tokens) and a graph with the gate.
    std::vector<float> out = h;
    DeepSeek4EngramApplyRunner runner;
    TEST_ASSERT_MSG(runner.run(backend, L, n_embd, n_hc, eps, out.data(), keys.data(), n_tokens),
                    "engram apply runner failed");
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * h_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
    ggml_tensor * keys_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, key_width, n_tokens);
    ggml_set_input(h_t);
    ggml_set_input(keys_t);
    ggml_tensor * gate_t = nullptr;
    ggml_tensor * out_t = deepseek4_build_engram_apply(ctx, h_t, keys_t, L, n_embd, n_hc, eps, &gate_t);
    ggml_set_output(gate_t);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, out_t);
    ggml_build_forward_expand(gf, gate_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(alloc, gf), "engram gate graph alloc");
    ggml_backend_tensor_set(h_t, h.data(), 0, h.size() * sizeof(float));
    ggml_backend_tensor_set(keys_t, keys.data(), 0, keys.size() * sizeof(float));
    TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> gates((size_t) n_hc * n_tokens);
    ggml_backend_tensor_get(gate_t, gates.data(), 0, gates.size() * sizeof(float));

    std::vector<float> wkv32(wkv16.size());
    ggml_fp16_to_fp32_row(wkv16.data(), wkv32.data(), (int64_t) wkv16.size());
    std::vector<double> ref(h.begin(), h.end());
    std::vector<double> ref_gates;
    reference_engram_apply(wkv32, q, k, n_embd, n_hc, key_width, eps, n_tokens, keys, ref, ref_gates);
    double update_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) update_sq += (ref[i] - h[i]) * (ref[i] - h[i]);
    const double update_rms = std::sqrt(update_sq / (double) ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        err.out_rel = std::max(err.out_rel, std::fabs((double) out[i] - ref[i]) / update_rms);
    }
    for (size_t i = 0; i < gates.size(); ++i) {
        err.gate_abs = std::max(err.gate_abs, std::fabs((double) gates[i] - ref_gates[i]));
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    runner.release();
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return err;
}

static void test_engram_apply_synthetic(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_engram_apply_synthetic (%s) ...", name);
    constexpr int n_embd = 128, n_hc = 4, key_width = 6 * 32, n_tokens = 300;   // two runner parts
    TestLcg rng(20260925u);
    std::vector<ggml_fp16_t> wkv((size_t) key_width * n_embd * (n_hc + 1));
    for (auto & v : wkv) v = ggml_fp32_to_fp16(0.08f * rng.next());
    std::vector<float> q((size_t) n_embd * n_hc), k(q.size()), keys((size_t) key_width * n_tokens),
                       h((size_t) n_embd * n_hc * n_tokens);
    for (auto & v : q) v = 1.0f + 0.5f * rng.next();
    for (auto & v : k) v = 1.0f + 0.5f * rng.next();
    // Keys exactly representable in F16, as the released rows are.
    for (auto & v : keys) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(2.0f * rng.next()));
    for (auto & v : h) v = 3.0f * rng.next();
    const EngramApplyError e = run_engram_apply_case(backend, wkv, q, k, n_embd, n_hc, key_width, 1e-20f,
                                                     n_tokens, keys, h);
    TEST_ASSERT_MSG(e.out_rel < 2e-3, "engram apply output");
    TEST_ASSERT_MSG(e.gate_abs < 2e-4, "engram gate");
    if (!(e.out_rel < 2e-3 && e.gate_abs < 2e-4) && ggml_backend_is_cpu(backend)) {
        std::fprintf(stderr, " [host cpu avx2=%d f16c=%d avx512=%d avx512_bf16=%d amx_int8=%d]",
                     ggml_cpu_has_avx2(), ggml_cpu_has_f16c(), ggml_cpu_has_avx512(),
                     ggml_cpu_has_avx512_bf16(), ggml_cpu_has_amx_int8());
    }
    std::fprintf(stderr, " out %.2e gate %.2e %s\n", e.out_rel, e.gate_abs, g_failures ? "done" : "ok");
}

// Image positions (V4.1 image input): the runner's dead mask shuts their gate,
// so their copies come back bit for bit, while every text position gets exactly
// the update it gets without a mask. Runs on 300 tokens (two runner parts, a
// dead run across the boundary).
static void test_engram_apply_image_rows_untouched(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_engram_apply_image_rows_untouched (%s) ...", name);
    constexpr int n_embd = 128, n_hc = 4, key_width = 6 * 32, n_tokens = 300;
    TestLcg rng(20261018u);
    const bool f32_weights = ggml_backend_is_cpu(backend);
    const int n_out = n_embd * (n_hc + 1);
    std::vector<float> wkv((size_t) key_width * n_out), q((size_t) n_embd * n_hc), k(q.size()),
                       keys((size_t) key_width * n_tokens), h((size_t) n_embd * n_hc * n_tokens);
    for (auto & v : wkv) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(0.08f * rng.next()));
    for (auto & v : q) v = 1.0f + 0.5f * rng.next();
    for (auto & v : k) v = 1.0f + 0.5f * rng.next();
    for (auto & v : keys) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(2.0f * rng.next()));
    for (auto & v : h) v = 3.0f * rng.next();
    std::vector<uint8_t> dead((size_t) n_tokens, 0);
    for (int t = 10; t < 41; ++t) dead[(size_t) t] = 1;
    for (int t = 250; t < 262; ++t) dead[(size_t) t] = 1;   // across the 256-token part boundary
    dead[(size_t) n_tokens - 1] = 1;

    ggml_init_params params{};
    params.mem_size = 16 * ggml_tensor_overhead();
    params.no_alloc = true;
    ggml_context * wctx = ggml_init(params);
    ggml_tensor * wkv_t = ggml_new_tensor_2d(wctx, f32_weights ? GGML_TYPE_F32 : GGML_TYPE_F16, key_width, n_out);
    ggml_tensor * q_t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, n_hc);
    ggml_tensor * k_t = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, n_hc);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    TEST_ASSERT_MSG(wbuf != nullptr, "engram weight buffer");
    if (!wbuf) { ggml_free(wctx); return; }
    if (f32_weights) {
        ggml_backend_tensor_set(wkv_t, wkv.data(), 0, wkv.size() * sizeof(float));
    } else {
        std::vector<ggml_fp16_t> wkv16(wkv.size());
        ggml_fp32_to_fp16_row(wkv.data(), wkv16.data(), (int64_t) wkv.size());
        ggml_backend_tensor_set(wkv_t, wkv16.data(), 0, wkv16.size() * sizeof(ggml_fp16_t));
    }
    ggml_backend_tensor_set(q_t, q.data(), 0, q.size() * sizeof(float));
    ggml_backend_tensor_set(k_t, k.data(), 0, k.size() * sizeof(float));
    DeepSeek4Layer L{};
    L.engram_wkv = wkv_t;
    L.engram_q = q_t;
    L.engram_k = k_t;

    std::vector<float> plain = h, masked = h;
    DeepSeek4EngramApplyRunner runner;
    TEST_ASSERT_MSG(runner.run(backend, L, n_embd, n_hc, 1e-20f, plain.data(), keys.data(), n_tokens),
                    "engram apply without a mask");
    TEST_ASSERT_MSG(runner.run(backend, L, n_embd, n_hc, 1e-20f, masked.data(), keys.data(), n_tokens,
                               dead.data()), "engram apply with image rows");
    const size_t row = (size_t) n_embd * n_hc;
    size_t image_changed = 0, text_differs = 0, text_updated = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const size_t at = (size_t) t * row;
        const bool same_as_input = std::memcmp(masked.data() + at, h.data() + at, row * sizeof(float)) == 0;
        if (dead[(size_t) t]) {
            image_changed += !same_as_input;
        } else {
            text_differs += std::memcmp(masked.data() + at, plain.data() + at, row * sizeof(float)) != 0;
            text_updated += !same_as_input;
        }
    }
    TEST_ASSERT_MSG(image_changed == 0, "an image position was updated");
    TEST_ASSERT_MSG(text_differs == 0, "a text position differs from the unmasked apply");
    TEST_ASSERT_MSG(text_updated > 0, "the text positions were not updated at all");
    runner.release();
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    std::fprintf(stderr, " %s\n", image_changed == 0 && text_differs == 0 ? "ok" : "FAILED");
}

// The released tables and weights (LUCE_DS4_ENGRAM_GGUF=<V4.1 GGUF>): hash a
// token run, read its rows through the runtime (in two chunks, carrying the
// n-gram context), and apply each Engram layer on `backend` against the
// reference. Reads 314 MB of weights per layer.
static void test_engram_apply_released_weights(ggml_backend_t backend, const char * name) {
    const char * path = std::getenv("LUCE_DS4_ENGRAM_GGUF");
    if (!path || !*path) {
        std::fprintf(stderr, "  test_engram_apply_released_weights skipped (LUCE_DS4_ENGRAM_GGUF unset)\n");
        return;
    }
    std::fprintf(stderr, "  test_engram_apply_released_weights (%s) ...", name);
    DeepSeek4Weights w;
    std::string err;
    TEST_ASSERT_MSG(deepseek4_read_engram_metadata(path, w.engram, &err), err.c_str());
    if (!w.engram.present()) return;
    w.n_vocab = (int) w.engram.token_map.size();
    DeepSeek4EngramRuntime runtime;
    TEST_ASSERT_MSG(runtime.init(w, path, &err), err.c_str());
    if (!runtime.present()) return;

    // A token run and its rows, prepared in two chunks from one context.
    const std::vector<int32_t> tokens = {0, 128803, 3072, 14, 5871, 223, 3072, 14, 5871, 16, 1, 90210};
    const int n_tokens = (int) tokens.size();
    const size_t width = runtime.key_floats();
    std::vector<float> keys((size_t) runtime.n_layers() * n_tokens * width), part((size_t) runtime.n_layers() * 7 * width);
    DeepSeek4EngramTokens ctx, ctx2;
    TEST_ASSERT(runtime.prepare(ctx, tokens.data(), 0, (size_t) n_tokens, keys.data(), &err));
    TEST_ASSERT(runtime.prepare(ctx2, tokens.data(), 0, 5, part.data(), &err));
    std::vector<float> rest((size_t) runtime.n_layers() * 7 * width);
    TEST_ASSERT(runtime.prepare(ctx2, tokens.data() + 5, 5, 7, rest.data(), &err));
    for (int l = 0; l < runtime.n_layers(); ++l) {
        TEST_ASSERT(std::memcmp(part.data() + (size_t) l * 5 * width,
                                keys.data() + (size_t) l * n_tokens * width, 5 * width * sizeof(float)) == 0);
        TEST_ASSERT(std::memcmp(rest.data() + (size_t) l * 7 * width,
                                keys.data() + ((size_t) l * n_tokens + 5) * width, 7 * width * sizeof(float)) == 0);
    }
    DeepSeek4EngramTokens unknown;
    TEST_ASSERT(!runtime.prepare(unknown, tokens.data() + 5, 5, 1, part.data(), &err));

    // Weights of each Engram layer, straight from the file.
    ggml_context * meta = nullptr;
    gguf_init_params gip{};
    gip.no_alloc = true;
    gip.ctx = &meta;
    gguf_context * g = gguf_init_from_file(path, gip);
    TEST_ASSERT(g != nullptr);
    if (!g) return;
    FILE * f = std::fopen(path, "rb");
    auto read_tensor = [&](const std::string & tname, ggml_type type, void * dst, size_t bytes) {
        const int64_t id = gguf_find_tensor(g, tname.c_str());
        const ggml_tensor * t = ggml_get_tensor(meta, tname.c_str());
        if (id < 0 || !t || t->type != type || ggml_nbytes(t) != bytes) return false;
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        return fseeko(f, (off_t) off, SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
    };
    float eps = 1e-20f;   // config.json rms_norm_eps
    for (const char * key : {"deepseek41.attention.layer_norm_rms_epsilon", "deepseek41.rms_norm_eps"}) {
        const int64_t id = gguf_find_key(g, key);
        if (id >= 0) eps = gguf_get_val_f32(g, id);
    }
    for (int l = 0; l < runtime.n_layers(); ++l) {
        const std::string blk = "blk." + std::to_string(runtime.layer_id(l)) + ".";
        const ggml_tensor * qn = ggml_get_tensor(meta, (blk + "engram_q_norm.weight").c_str());
        TEST_ASSERT(qn != nullptr);
        if (!qn) break;
        const int n_embd = (int) qn->ne[0], n_hc = (int) qn->ne[1], key_width = (int) width;
        std::vector<ggml_fp16_t> wkv((size_t) key_width * n_embd * (n_hc + 1));
        std::vector<float> q((size_t) n_embd * n_hc), k(q.size());
        TEST_ASSERT(read_tensor(blk + "engram_kv.weight", GGML_TYPE_F16, wkv.data(), wkv.size() * 2));
        TEST_ASSERT(read_tensor(blk + "engram_q_norm.weight", GGML_TYPE_F32, q.data(), q.size() * 4));
        TEST_ASSERT(read_tensor(blk + "engram_k_norm.weight", GGML_TYPE_F32, k.data(), k.size() * 4));
        TestLcg rng(7u + (uint32_t) l);
        std::vector<float> h((size_t) n_embd * n_hc * n_tokens);
        for (auto & v : h) v = rng.next();
        std::vector<float> layer_keys(keys.begin() + (ptrdiff_t) ((size_t) l * n_tokens * width),
                                      keys.begin() + (ptrdiff_t) ((size_t) (l + 1) * n_tokens * width));
        const EngramApplyError e = run_engram_apply_case(backend, wkv, q, k, n_embd, n_hc, key_width, eps,
                                                         n_tokens, layer_keys, h);
        TEST_ASSERT_MSG(e.out_rel < 1e-2, "released engram apply output");
        TEST_ASSERT_MSG(e.gate_abs < 1e-3, "released engram gate");
        std::fprintf(stderr, " layer %d: out %.2e gate %.2e;", runtime.layer_id(l), e.out_rel, e.gate_abs);
    }
    std::fclose(f);
    gguf_free(g);
    ggml_free(meta);
    std::fprintf(stderr, " %s\n", g_failures ? "done" : "ok");
}

// ─── V4.1 indexer against DeepSeek's reference (inference/model.py) ─────

// kernel.py fp4_act_quant(x, 32, inplace=True): per 32-block E8M0 scale
// 2^ceil(log2(amax / 6)), values rounded to E2M1 (ties to even), no rotation.
static void reference_fp4_round_trip(float * row, int width) {
    for (int block = 0; block < width / 32; ++block) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(row[block * 32 + i]));
        amax = std::max(amax, 7.052966104933725e-38f);
        const float scale = std::exp2(std::ceil(std::log2(amax / 6.0f)));
        for (int i = 0; i < 32; ++i) {
            float & v = row[block * 32 + i];
            v = reference_e2m1_round(std::clamp(v / scale, -6.0f, 6.0f)) * scale;
        }
    }
}

// model.py precompute_freqs_cis + apply_rotary_emb on the last n_rot dims
// (YaRN with the compressed layers' base and the checkpoint's factor).
static void reference_tail_rope(float * x, int width, int n_rot, int pos, const DeepSeek4Weights & w) {
    const double base = w.compress_rope_freq_base, factor = w.rope_scale_factor;
    const double orig = (double) w.rope_orig_ctx;
    auto corrected = [&](double rotations) {
        return n_rot * std::log(orig / (rotations * 2 * M_PI)) / (2 * std::log(base));
    };
    const double low = std::max(std::floor(corrected(w.rope_yarn_beta_fast)), 0.0);
    const double high = std::min(std::ceil(corrected(w.rope_yarn_beta_slow)), (double) n_rot - 1);
    float * tail = x + (width - n_rot);
    for (int i = 0; i < n_rot / 2; ++i) {
        double freq = 1.0 / std::pow(base, 2.0 * i / n_rot);
        const double ramp = std::clamp((i - low) / std::max(high - low, 1e-3), 0.0, 1.0);
        freq = freq / factor * ramp + freq * (1.0 - ramp);
        const double a = pos * freq, c = std::cos(a), s = std::sin(a);
        const double x0 = tail[2 * i], x1 = tail[2 * i + 1];
        tail[2 * i] = (float) (x0 * c - x1 * s);
        tail[2 * i + 1] = (float) (x0 * s + x1 * c);
    }
}

// model.py Indexer.forward scores for `n_tokens` queries at kv_start.. over
// `n_comp` index keys: fp4 queries (after RoPE) against the stored keys, ReLU,
// head weights weights_proj(x) * (128^-0.5 * n_heads^-0.5), rows past the
// query's compress_len at -1e300.
static std::vector<std::vector<double>> reference_indexer_scores(
        const DeepSeek4Weights & w, const std::vector<float> & wq_b, const std::vector<float> & proj,
        const std::vector<float> & qr, const std::vector<float> & x, const std::vector<float> & keys,
        int q_lora, int n_embd, int n_comp, int kv_start, int n_tokens, int ratio) {
    const int H = w.n_indexer_head, D = w.n_indexer_head_dim;
    std::vector<std::vector<double>> out((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        const int visible = std::min(n_comp, (kv_start + t + 1) / ratio);
        std::vector<double> & score = out[(size_t) t];
        score.assign((size_t) n_comp, -1e300);
        std::vector<float> q((size_t) H * D);
        for (int o = 0; o < H * D; ++o) {
            double acc = 0.0;
            for (int i = 0; i < q_lora; ++i) acc += (double) wq_b[(size_t) o * q_lora + i] * qr[(size_t) t * q_lora + i];
            q[(size_t) o] = (float) acc;
        }
        for (int h = 0; h < H; ++h) {
            reference_tail_rope(q.data() + (size_t) h * D, D, w.n_rot, kv_start + t, w);
            reference_fp4_round_trip(q.data() + (size_t) h * D, D);
        }
        std::vector<double> hw((size_t) H);
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int i = 0; i < n_embd; ++i) acc += (double) proj[(size_t) h * n_embd + i] * x[(size_t) t * n_embd + i];
            hw[(size_t) h] = acc / std::sqrt((double) D * H);
        }
        for (int c = 0; c < visible; ++c) {
            double sc = 0.0;
            for (int h = 0; h < H; ++h) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += (double) q[(size_t) h * D + d] * keys[(size_t) c * D + d];
                sc += std::max(dot, 0.0) * hw[(size_t) h];
            }
            score[(size_t) c] = sc;
        }
    }
    return out;
}

// The top `k` of `score` among the rows `allowed` keeps (all when null),
// sorted by row; `margin` is the relative gap between the last selected and
// the first dropped score (1e300 when nothing competes).
static std::vector<int> reference_topk_rows(const std::vector<double> & score, int k,
                                            const std::vector<bool> * allowed, double * margin) {
    std::vector<int> order;
    for (int r = 0; r < (int) score.size(); ++r) {
        if (score[(size_t) r] > -1e299 && (!allowed || (*allowed)[(size_t) r])) order.push_back(r);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
    k = std::min(k, (int) order.size());
    std::vector<int> out(order.begin(), order.begin() + k);
    std::sort(out.begin(), out.end());
    if (margin && k == 0) {
        *margin = 1e300;
    } else if (margin) {
        const double s1 = score[(size_t) order[(size_t) k - 1]];
        *margin = k < (int) order.size()
            ? (s1 - score[(size_t) order[(size_t) k]]) / std::max(std::fabs(s1), 1e-30) : 1e300;
    }
    return out;
}

static std::vector<std::vector<int>> reference_indexer_topk(
        const DeepSeek4Weights & w, const std::vector<float> & wq_b, const std::vector<float> & proj,
        const std::vector<float> & qr, const std::vector<float> & x, const std::vector<float> & keys,
        int q_lora, int n_embd, int n_comp, int kv_start, int n_tokens, int ratio,
        std::vector<double> * margins) {
    const auto scores = reference_indexer_scores(w, wq_b, proj, qr, x, keys, q_lora, n_embd,
                                                 n_comp, kv_start, n_tokens, ratio);
    std::vector<std::vector<int>> out((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        double margin = 0.0;
        out[(size_t) t] = reference_topk_rows(scores[(size_t) t], w.n_indexer_top_k, nullptr, &margin);
        if (margins) margins->push_back(margin);
    }
    return out;
}

// model.py select_candidate_blocks for one query that sees `visible` rows of
// `score`: blocks score as their best visible row, the block of the newest
// row is pinned, the top `topk_blocks` are kept unless unreachable. Returns
// the kept rows as a mask; `blocks` gets the kept block ids (sorted) and
// `margin` the relative gap at the block cut (1e300 when nothing competes).
static std::vector<bool> reference_candidate_rows(const std::vector<double> & score, int visible,
                                                  int topk_blocks, int block_size,
                                                  std::vector<int> & blocks, double * margin) {
    const int n = (int) score.size(), nb = (n + block_size - 1) / block_size;
    std::vector<double> best((size_t) nb, -INFINITY);
    for (int r = 0; r < std::min(n, visible); ++r) {
        best[(size_t) (r / block_size)] = std::max(best[(size_t) (r / block_size)], score[(size_t) r]);
    }
    best[(size_t) ((visible - 1) / block_size)] = INFINITY;
    std::vector<int> order((size_t) nb);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return best[(size_t) a] > best[(size_t) b]; });
    const int k = std::min(topk_blocks, nb);
    blocks.clear();
    for (int i = 0; i < k; ++i) if (best[(size_t) order[(size_t) i]] > -INFINITY) blocks.push_back(order[(size_t) i]);
    std::sort(blocks.begin(), blocks.end());
    if (margin) {
        const double s1 = best[(size_t) order[(size_t) k - 1]], s2 = k < nb ? best[(size_t) order[(size_t) k]] : -INFINITY;
        *margin = (std::isinf(s1) || std::isinf(s2)) ? 1e300 : (s1 - s2) / std::max(std::fabs(s1), 1e-30);
    }
    std::vector<bool> rows((size_t) n, false);
    for (int b : blocks) {
        for (int r = b * block_size; r < std::min(n, (b + 1) * block_size); ++r) rows[(size_t) r] = true;
    }
    return rows;
}

// deepseek4_build_indexer_topk with the V4.1 geometry (32 heads x 128, top
// 512, no rotation) on synthetic weights, against the reference: every
// query's selection must match wherever the reference's 512th and 513th
// scores are not a near tie; queries that see at most 512 rows select them
// all, and a step where none sees more than 512 builds no selection (dense).
static void test_v41_indexer_topk(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_v41_indexer_topk (%s) ...", name);
    DeepSeek4Weights w;
    w.n_indexer_head = 32;
    w.n_indexer_head_dim = 128;
    w.n_indexer_top_k = 512;
    w.n_rot = 64;
    w.indexer_rotate = false;
    w.shared_index_topk = true;
    w.compress_rope_freq_base = 160000.0f;
    w.rope_scale_factor = 16.0f;
    w.rope_yarn_beta_fast = 32.0f;
    w.rope_yarn_beta_slow = 1.0f;
    w.rope_orig_ctx = 65536;
    constexpr int q_lora = 64, n_embd = 96, H = 32, D = 128;
    TestLcg rng(41u);
    std::vector<float> wq_b((size_t) H * D * q_lora), proj((size_t) H * n_embd);
    for (auto & v : wq_b) v = 0.2f * rng.next();
    for (auto & v : proj) v = rng.next();
    int checked = 0, near_ties = 0;
    struct Case { int ratio, n_comp, kv_start, n_tokens; bool dense; };
    const Case cases[] = {
        {1, 700, 697, 3, false},   // decode/verify-like rows past top_k
        {2, 600, 1020, 6, false},  // ratio 2: the first tokens still see <= 512 rows
        {1, 700, 505, 4, true},    // nobody sees more than 512 rows: dense
    };
    for (const Case & cs : cases) {
        std::vector<float> keys((size_t) cs.n_comp * D), qr((size_t) cs.n_tokens * q_lora),
                           x((size_t) cs.n_tokens * n_embd);
        for (int c = 0; c < cs.n_comp; ++c) {
            for (int d = 0; d < D; ++d) keys[(size_t) c * D + d] = rng.next();
            reference_fp4_round_trip(keys.data() + (size_t) c * D, D);   // stored fp4
        }
        for (auto & v : qr) v = rng.next();
        for (auto & v : x) v = rng.next();

        ggml_init_params params{};
        params.mem_size = 256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false);
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        DeepSeek4Layer L{};
        L.indexer_attn_q_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, q_lora, H * D);
        L.indexer_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, H);
        ggml_tensor * comp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, cs.n_comp);
        ggml_tensor * qr_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, q_lora, cs.n_tokens);
        ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, cs.n_tokens);
        ggml_tensor * pos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cs.n_tokens);
        for (ggml_tensor * t : {qr_t, x_t, pos_t}) ggml_set_input(t);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<DeepSeek4I32ArrayBinding> arrays;
        ggml_tensor * sel = deepseek4_build_indexer_topk(ctx, qr_t, x_t, w, L, comp, cs.n_comp, cs.kv_start,
                                                         cs.n_tokens, cs.ratio, pos_t, nullptr, arrays);
        if (cs.dense) {
            TEST_ASSERT_MSG(sel == nullptr, "a step with <= top_k visible rows builds no selection");
            ggml_backend_buffer_free(wbuf);
            ggml_free(ctx);
            continue;
        }
        TEST_ASSERT(sel != nullptr);
        if (!sel || !wbuf) { ggml_free(ctx); continue; }
        ggml_set_output(sel);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
        ggml_build_forward_expand(gf, sel);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(L.indexer_attn_q_b, wq_b.data(), 0, wq_b.size() * 4);
        ggml_backend_tensor_set(L.indexer_proj, proj.data(), 0, proj.size() * 4);
        std::vector<ggml_fp16_t> keys16(keys.size());
        ggml_fp32_to_fp16_row(keys.data(), keys16.data(), (int64_t) keys.size());
        ggml_backend_tensor_set(comp, keys16.data(), 0, keys16.size() * 2);
        ggml_backend_tensor_set(qr_t, qr.data(), 0, qr.size() * 4);
        ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * 4);
        std::vector<int32_t> pos((size_t) cs.n_tokens);
        for (int t = 0; t < cs.n_tokens; ++t) pos[(size_t) t] = cs.kv_start + t;
        ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * 4);
        for (const auto & b : arrays) {
            ggml_backend_tensor_set(b.tensor, b.values.data(), 0, b.values.size() * 4);
        }
        TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<int32_t> got((size_t) ggml_nelements(sel));
        ggml_backend_tensor_get(sel, got.data(), 0, got.size() * 4);
        std::vector<double> margins;
        const auto want = reference_indexer_topk(w, wq_b, proj, qr, x, keys, q_lora, n_embd, cs.n_comp,
                                                 cs.kv_start, cs.n_tokens, cs.ratio, &margins);
        const int k = (int) sel->ne[0];
        for (int t = 0; t < cs.n_tokens; ++t) {
            const int visible = (cs.kv_start + t + 1) / cs.ratio;
            std::vector<int> rows(got.begin() + (ptrdiff_t) t * k, got.begin() + (ptrdiff_t) (t + 1) * k);
            // A query that sees <= top_k rows keeps [0, top_k); the causal
            // mask hides the ones past its frontier.
            std::vector<int> mine;
            for (int r : rows) if (r < visible) mine.push_back(r);
            std::sort(mine.begin(), mine.end());
            if (margins[(size_t) t] < 1e-4) { ++near_ties; continue; }
            TEST_ASSERT_MSG(mine == want[(size_t) t], "indexer selection differs from the reference");
            ++checked;
        }
        ggml_gallocr_free(alloc);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
    }
    std::fprintf(stderr, " %d queries match, %d near ties skipped %s\n", checked, near_ties,
                 g_failures ? "done" : "ok");
}

// ggml_top_k on the device for the long rows of a long-context indexer
// (k = 512 past 32K columns) and for candidate blocks (k = 2048): the same
// set as a full sort, for widths that leave partial tiles and several merge
// levels. Scores are a shuffled ramp, so there are no ties.
static void test_long_row_top_k(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_long_row_top_k (%s) ...", name);
    struct Case { int ncols, nrows, k; };
    const Case cases[] = {{32769, 3, 512}, {70001, 2, 512}, {300000, 1, 512}, {16385, 3, 2048}, {4097, 2, 2048}};
    TestLcg rng(512u);
    int checked = 0;
    for (const Case & cs : cases) {
        std::vector<float> x((size_t) cs.ncols * cs.nrows);
        for (int r = 0; r < cs.nrows; ++r) {
            float * row = x.data() + (size_t) r * cs.ncols;
            for (int c = 0; c < cs.ncols; ++c) row[c] = (float) c / (float) cs.ncols - 0.5f;
            for (int c = cs.ncols - 1; c > 0; --c) {
                const int o = (int) ((rng.next() + 1.0f) * 0.5f * (float) (c + 1)) % (c + 1);
                std::swap(row[c], row[o]);
            }
        }
        ggml_init_params params{};
        params.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false);
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cs.ncols, cs.nrows);
        ggml_set_input(x_t);
        ggml_tensor * top = ggml_top_k(ctx, x_t, cs.k);
        ggml_set_output(top);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(gf, top);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * 4);
        TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<int32_t> got((size_t) cs.k * cs.nrows);
        ggml_backend_tensor_get(top, got.data(), 0, got.size() * 4);
        for (int r = 0; r < cs.nrows; ++r) {
            const float * row = x.data() + (size_t) r * cs.ncols;
            std::vector<int> order((size_t) cs.ncols);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + cs.k, order.end(),
                              [&](int a, int b) { return row[a] > row[b]; });
            std::vector<int> want(order.begin(), order.begin() + cs.k);
            std::vector<int> mine(got.begin() + (ptrdiff_t) r * cs.k, got.begin() + (ptrdiff_t) (r + 1) * cs.k);
            std::sort(want.begin(), want.end());
            std::sort(mine.begin(), mine.end());
            TEST_ASSERT_MSG(mine == want, "long-row top-k differs from a full sort");
            ++checked;
        }
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
    std::fprintf(stderr, " %d rows match %s\n", checked, g_failures ? "done" : "ok");
}

// ggml_concat on the device past 65,535 rows along dim 1: a DS4 attention
// step at a 128K context joins its raw rows with every compressed row.
static void test_long_concat(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_long_concat (%s) ...", name);
    struct Case { int ne0, rows0, rows1; ggml_type type; };
    const Case cases[] = {{512, 1152, 70000, GGML_TYPE_F32}, {128, 3, 131071, GGML_TYPE_F16}};
    for (const Case & cs : cases) {
        ggml_init_params params{};
        params.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false);
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, cs.type, cs.ne0, cs.rows0);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, cs.type, cs.ne0, cs.rows1);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_tensor * c = ggml_concat(ctx, a, b, 1);
        ggml_set_output(c);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(gf, c);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        std::vector<uint8_t> va(ggml_nbytes(a)), vb(ggml_nbytes(b)), got(ggml_nbytes(c));
        for (size_t i = 0; i < va.size(); ++i) va[i] = (uint8_t) (i * 7 + 1);
        for (size_t i = 0; i < vb.size(); ++i) vb[i] = (uint8_t) (i * 13 + 5);
        ggml_backend_tensor_set(a, va.data(), 0, va.size());
        ggml_backend_tensor_set(b, vb.data(), 0, vb.size());
        TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(c, got.data(), 0, got.size());
        TEST_ASSERT_MSG(std::memcmp(got.data(), va.data(), va.size()) == 0 &&
                        std::memcmp(got.data() + va.size(), vb.data(), vb.size()) == 0,
                        "long concat differs");
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
    std::fprintf(stderr, " %s\n", g_failures ? "done" : "ok");
}

// Candidate block pre-selection against model.py on synthetic indexer
// scores: deepseek4_candidate_blocks (block max, the newest block pinned, top
// blocks) on the source's scores, then deepseek4_restrict_to_candidate_blocks
// and top-k on a reader's. Queries see fewer and more rows than the blocks
// hold; a partial last block is covered; ratio 2 checks the frontier formula.
static void test_v41_candidate_blocks(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_v41_candidate_blocks (%s) ...", name);
    struct Case { int ratio, n_comp, kv_start, n_tokens, topk_blocks, block_size, top_k; };
    const Case cases[] = {
        {1, 83, 39, 44, 6, 8, 12},    // 40..83 visible rows, partial last block of 3
        {2, 70, 80, 60, 5, 8, 10},    // (pos + 1) / 2 = 40..70 visible
        {1, 4100, 4000, 100, 256, 8, 512},
        {1, 40000, 39997, 3, 2048, 8, 512},   // V4.1 geometry past 32K rows
    };
    TestLcg rng(4141u);
    int checked = 0;
    for (const Case & cs : cases) {
        const int n = cs.n_comp, T = cs.n_tokens;
        std::vector<float> src((size_t) n * T), rd((size_t) n * T);
        std::vector<int32_t> pos((size_t) T);
        for (int t = 0; t < T; ++t) {
            pos[(size_t) t] = cs.kv_start + t;
            const int visible = (cs.kv_start + t + 1) / cs.ratio;
            for (int r = 0; r < n; ++r) {
                src[(size_t) t * n + r] = r < visible ? rng.next() : -1.0e30f;
                rd[(size_t) t * n + r] = r < visible ? rng.next() : -1.0e30f;
            }
        }
        ggml_init_params params{};
        params.mem_size = 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false);
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * src_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * rd_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * pos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        for (ggml_tensor * t : {src_t, rd_t, pos_t}) ggml_set_input(t);
        ggml_tensor * cand = deepseek4_candidate_blocks(ctx, src_t, pos_t, cs.ratio, cs.topk_blocks, cs.block_size);
        ggml_tensor * sel = ggml_top_k(ctx, deepseek4_restrict_to_candidate_blocks(ctx, rd_t, cand, cs.block_size),
                                       cs.top_k);
        ggml_set_output(cand);
        ggml_set_output(sel);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);
        ggml_build_forward_expand(gf, cand);
        ggml_build_forward_expand(gf, sel);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(src_t, src.data(), 0, src.size() * 4);
        ggml_backend_tensor_set(rd_t, rd.data(), 0, rd.size() * 4);
        ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * 4);
        TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<int32_t> got_cand((size_t) ggml_nelements(cand)), got_sel((size_t) ggml_nelements(sel));
        ggml_backend_tensor_get(cand, got_cand.data(), 0, got_cand.size() * 4);
        ggml_backend_tensor_get(sel, got_sel.data(), 0, got_sel.size() * 4);
        for (int t = 0; t < T; ++t) {
            const int visible = (cs.kv_start + t + 1) / cs.ratio;
            std::vector<double> s_src((size_t) n), s_rd((size_t) n);
            for (int r = 0; r < n; ++r) {
                s_src[(size_t) r] = r < visible ? src[(size_t) t * n + r] : -1e300;
                s_rd[(size_t) r] = r < visible ? rd[(size_t) t * n + r] : -1e300;
            }
            std::vector<int> want_blocks;
            const std::vector<bool> allowed = reference_candidate_rows(
                s_src, visible, cs.topk_blocks, cs.block_size, want_blocks, nullptr);
            const std::vector<int> want = reference_topk_rows(s_rd, cs.top_k, &allowed, nullptr);
            std::vector<int> blocks;
            for (int i = 0; i < cs.topk_blocks; ++i) {
                const int b = got_cand[(size_t) t * cs.topk_blocks + i];
                if (b * cs.block_size < visible) blocks.push_back(b);
            }
            std::sort(blocks.begin(), blocks.end());
            std::vector<int> mine(got_sel.begin() + (ptrdiff_t) t * cs.top_k,
                                  got_sel.begin() + (ptrdiff_t) (t + 1) * cs.top_k);
            std::sort(mine.begin(), mine.end());
            TEST_ASSERT_MSG(blocks == want_blocks, "candidate blocks differ from the reference");
            TEST_ASSERT_MSG(mine == want, "selection inside the candidate blocks differs from the reference");
            ++checked;
        }
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
    std::fprintf(stderr, " %d queries match %s\n", checked, g_failures ? "done" : "ok");
}

// The same through deepseek4_build_indexer_topk with real indexer math (V4.1
// geometry, small top-k and blocks): the candidate source picks its blocks,
// a later index source with other weights selects inside them. Checked
// against reference_indexer_scores + model.py's two levels.
static void test_v41_indexer_candidates(ggml_backend_t backend, const char * name) {
    std::fprintf(stderr, "  test_v41_indexer_candidates (%s) ...", name);
#if !defined(GGML_USE_HIP)
    // V4.1 is qualified on ROCm; the backend refuses it on CUDA builds, where
    // this selection differs from the reference (sm_121, 6 of 80 queries).
    if (std::strcmp(name, "cpu") != 0) {
        std::fprintf(stderr, " skipped (V4.1 is ROCm-only)\n");
        return;
    }
#endif
    DeepSeek4Weights w;
    w.n_indexer_head = 32;
    w.n_indexer_head_dim = 128;
    w.n_indexer_top_k = 16;
    w.n_rot = 64;
    w.indexer_rotate = false;
    w.shared_index_topk = true;
    w.compress_rope_freq_base = 160000.0f;
    w.rope_scale_factor = 16.0f;
    w.rope_yarn_beta_fast = 32.0f;
    w.rope_yarn_beta_slow = 1.0f;
    w.rope_orig_ctx = 65536;
    w.candidate_source_layer = 0;
    w.candidate_topk_blocks = 8;
    w.candidate_block_size = 8;
    constexpr int q_lora = 64, n_embd = 96, H = 32, D = 128;
    constexpr int ratio = 1, kv_start = 20, n_tokens = 80, n_comp = kv_start + n_tokens;
    TestLcg rng(4242u);
    std::vector<float> wq[2], pj[2];
    for (int l = 0; l < 2; ++l) {
        wq[l].resize((size_t) H * D * q_lora);
        pj[l].resize((size_t) H * n_embd);
        for (auto & v : wq[l]) v = 0.2f * rng.next();
        for (auto & v : pj[l]) v = rng.next();
    }
    std::vector<float> keys((size_t) n_comp * D), qr((size_t) n_tokens * q_lora), x((size_t) n_tokens * n_embd);
    for (int c = 0; c < n_comp; ++c) {
        for (int d = 0; d < D; ++d) keys[(size_t) c * D + d] = rng.next();
        reference_fp4_round_trip(keys.data() + (size_t) c * D, D);
    }
    for (auto & v : qr) v = rng.next();
    for (auto & v : x) v = rng.next();

    ggml_init_params params{};
    params.mem_size = 512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    DeepSeek4Layer L[2]{};
    for (auto & l : L) {
        l.indexer_attn_q_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, q_lora, H * D);
        l.indexer_proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, H);
    }
    ggml_tensor * comp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, n_comp);
    ggml_tensor * qr_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, q_lora, n_tokens);
    ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * pos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    for (ggml_tensor * t : {qr_t, x_t, pos_t}) ggml_set_input(t);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    TEST_ASSERT(wbuf != nullptr);
    std::vector<DeepSeek4I32ArrayBinding> arrays;
    DeepSeek4IndexCandidates source;
    source.source = true;
    ggml_tensor * sel_src = deepseek4_build_indexer_topk(ctx, qr_t, x_t, w, L[0], comp, n_comp, kv_start,
                                                         n_tokens, ratio, pos_t, nullptr, arrays, &source);
    DeepSeek4IndexCandidates reader;
    reader.blocks = source.blocks;
    ggml_tensor * sel = deepseek4_build_indexer_topk(ctx, qr_t, x_t, w, L[1], comp, n_comp, kv_start,
                                                     n_tokens, ratio, pos_t, nullptr, arrays, &reader);
    TEST_ASSERT(sel_src && sel && source.blocks);
    if (!sel_src || !sel || !source.blocks || !wbuf) { ggml_free(ctx); return; }
    ggml_set_output(sel_src);
    ggml_set_output(sel);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(gf, sel_src);
    ggml_build_forward_expand(gf, sel);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    TEST_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
    for (int l = 0; l < 2; ++l) {
        ggml_backend_tensor_set(L[l].indexer_attn_q_b, wq[l].data(), 0, wq[l].size() * 4);
        ggml_backend_tensor_set(L[l].indexer_proj, pj[l].data(), 0, pj[l].size() * 4);
    }
    std::vector<ggml_fp16_t> keys16(keys.size());
    ggml_fp32_to_fp16_row(keys.data(), keys16.data(), (int64_t) keys.size());
    ggml_backend_tensor_set(comp, keys16.data(), 0, keys16.size() * 2);
    ggml_backend_tensor_set(qr_t, qr.data(), 0, qr.size() * 4);
    ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * 4);
    std::vector<int32_t> pos((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) pos[(size_t) t] = kv_start + t;
    ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * 4);
    for (const auto & b : arrays) ggml_backend_tensor_set(b.tensor, b.values.data(), 0, b.values.size() * 4);
    TEST_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<int32_t> got((size_t) ggml_nelements(sel));
    ggml_backend_tensor_get(sel, got.data(), 0, got.size() * 4);

    const auto s_src = reference_indexer_scores(w, wq[0], pj[0], qr, x, keys, q_lora, n_embd, n_comp,
                                                kv_start, n_tokens, ratio);
    const auto s_rd = reference_indexer_scores(w, wq[1], pj[1], qr, x, keys, q_lora, n_embd, n_comp,
                                               kv_start, n_tokens, ratio);
    const int K = w.n_indexer_top_k;
    int checked = 0, near_ties = 0, restricted = 0, changed = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const int visible = (kv_start + t + 1) / ratio;
        std::vector<int> blocks;
        double block_margin = 0.0, row_margin = 0.0;
        const std::vector<bool> allowed = reference_candidate_rows(
            s_src[(size_t) t], visible, w.candidate_topk_blocks, w.candidate_block_size, blocks, &block_margin);
        const std::vector<int> want = reference_topk_rows(s_rd[(size_t) t], K, &allowed, &row_margin);
        std::vector<int> mine;
        for (int i = 0; i < K; ++i) {
            const int r = got[(size_t) t * K + i];
            if (r < visible) mine.push_back(r);
        }
        std::sort(mine.begin(), mine.end());
        if (block_margin < 1e-4 || row_margin < 1e-4) { ++near_ties; continue; }
        TEST_ASSERT_MSG(mine == want, "indexer selection inside the candidate blocks differs from the reference");
        restricted += visible > w.candidate_topk_blocks * w.candidate_block_size;
        changed += want != reference_topk_rows(s_rd[(size_t) t], K, nullptr, nullptr);
        ++checked;
    }
    // The blocks must have mattered somewhere, or this checks nothing new.
    TEST_ASSERT(restricted > 0 && changed > 0);
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    std::fprintf(stderr, " %d queries match (%d restricted, %d changed by the blocks), %d near ties skipped %s\n",
                 checked, restricted, changed, near_ties, g_failures ? "done" : "ok");
}

static void test_raw_ring_spans_after_wrap() {
    std::fprintf(stderr, "  test_raw_ring_spans_after_wrap ...");

    DeepSeek4RawRingSpan spans[2];
    int count = deepseek4_previous_raw_ring_spans(3, 8, spans);
    TEST_ASSERT(count == 1);
    TEST_ASSERT(spans[0].row == 0);
    TEST_ASSERT(spans[0].count == 3);

    count = deepseek4_previous_raw_ring_spans(8, 8, spans);
    TEST_ASSERT(count == 1);
    TEST_ASSERT(spans[0].row == 1);
    TEST_ASSERT(spans[0].count == 7);

    count = deepseek4_previous_raw_ring_spans(10, 8, spans);
    TEST_ASSERT(count == 2);
    TEST_ASSERT(spans[0].row == 3);
    TEST_ASSERT(spans[0].count == 5);
    TEST_ASSERT(spans[1].row == 0);
    TEST_ASSERT(spans[1].count == 2);
    TEST_ASSERT(spans[0].count + spans[1].count == 7);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

struct ScopedEnvVar {
    explicit ScopedEnvVar(const char * name)
        : name(name ? name : ""),
          had_value(std::getenv(this->name.c_str()) != nullptr),
          old_value(had_value ? std::getenv(this->name.c_str()) : "") {}

    ~ScopedEnvVar() {
        if (had_value) {
            setenv(name.c_str(), old_value.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    std::string name;
    bool had_value = false;
    std::string old_value;
};

// Metadata-only device: every allocation/graph callback is a test failure.
struct ImageAdmissionFakeOwner {
    ggml_backend_buffer_type buft{};
    ggml_backend_device device{};
    ggml_backend backend{};
    size_t alignment = 128;
    size_t padding = 64;
    size_t maximum = SIZE_MAX;
    size_t forced_allocation = 0;
    size_t free_bytes = 8ULL * 1024 * 1024 * 1024;
    size_t total_bytes = 8ULL * 1024 * 1024 * 1024;
    size_t queries = 0;
    size_t allocation_calls = 0;
    size_t graph_calls = 0;

    ImageAdmissionFakeOwner() {
        buft.context = this;
        buft.device = &device;
        buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "image-admission-fake"; };
        buft.iface.get_alignment = [](ggml_backend_buffer_type_t b) {
            return static_cast<ImageAdmissionFakeOwner *>(b->context)->alignment;
        };
        buft.iface.get_max_size = [](ggml_backend_buffer_type_t b) {
            return static_cast<ImageAdmissionFakeOwner *>(b->context)->maximum;
        };
        buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t b, const ggml_tensor * t) {
            auto & owner = *static_cast<ImageAdmissionFakeOwner *>(b->context);
            ++owner.queries;
            return owner.forced_allocation ? owner.forced_allocation : ggml_nbytes(t) + owner.padding;
        };
        buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t b, size_t) -> ggml_backend_buffer_t {
            ++static_cast<ImageAdmissionFakeOwner *>(b->context)->allocation_calls;
            TEST_ASSERT_MSG(false, "admission must not allocate a device buffer");
            return nullptr;
        };
        device.context = this;
        device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        device.iface.get_buffer_type = [](ggml_backend_dev_t d) {
            return &static_cast<ImageAdmissionFakeOwner *>(d->context)->buft;
        };
        device.iface.get_memory = [](ggml_backend_dev_t d, size_t * free, size_t * total) {
            const auto & owner = *static_cast<ImageAdmissionFakeOwner *>(d->context);
            *free = owner.free_bytes;
            *total = owner.total_bytes;
        };
        backend.device = &device;
        backend.context = this;
        backend.iface.graph_compute = [](ggml_backend_t b, ggml_cgraph *) {
            ++static_cast<ImageAdmissionFakeOwner *>(b->context)->graph_calls;
            TEST_ASSERT_MSG(false, "admission must not execute a graph");
            return GGML_STATUS_FAILED;
        };
    }
};

// Paged serving leaves grouped MMVQ off, so a ROCmFP2 owner of the streamed
// expert cache builds one routed sub-graph per prompt row. A 300-row prefill
// chunk needs more than the 2,048 nodes the cache once fixed (it aborted in
// ggml_visit_parents on a 128 GB box); the cache sizes its graph by rows.
static void test_streamed_expert_graph_fits_tokenwise_prefill() {
    std::fprintf(stderr, "test_streamed_expert_graph_fits_tokenwise_prefill...");
    const int n_tokens = 300, n_routes = 6, n_slots = 8;
    const int64_t width = std::max<int64_t>(256, ggml_blck_size(GGML_TYPE_Q2_0_ROCMFP2));
    ggml_init_params wp{};
    wp.mem_size = 8 * ggml_tensor_overhead();
    wp.no_alloc = true;
    ggml_context * weights = ggml_init(wp);
    const size_t nodes = moe_streamed_graph_nodes(n_tokens);
    ggml_init_params gp{};
    gp.mem_size = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
    gp.no_alloc = true;
    ggml_context * ctx = ggml_init(gp);
    TEST_ASSERT(weights && ctx);
    if (!weights || !ctx) return;
    ggml_tensor * gate = ggml_new_tensor_3d(weights, GGML_TYPE_Q2_0_ROCMFP2, width, width, n_slots);
    ggml_tensor * up = ggml_new_tensor_3d(weights, GGML_TYPE_Q2_0_ROCMFP2, width, width, n_slots);
    ggml_tensor * down = ggml_new_tensor_3d(weights, GGML_TYPE_Q2_0_ROCMFP2, width, width, n_slots);
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n_tokens);
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_routes, n_tokens);
    ggml_tensor * wts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_routes, n_tokens);
    MoeHybridConfig cfg;
    cfg.n_embd = int(width);
    cfg.n_ff_exp = int(width);
    cfg.n_expert = n_slots;
    cfg.n_expert_used = n_routes;
    const MoeLayerDesc desc;
    ggml_tensor * out = build_moe_routed_experts(ctx, cfg, desc, gate, up, down, nullptr,
                                                 inp, sel, wts, n_routes, n_tokens);
    TEST_ASSERT(out != nullptr);
    if (out) {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);
        ggml_build_forward_expand(gf, out);
        TEST_ASSERT(size_t(ggml_graph_n_nodes(gf)) <= nodes);
        const bool grouped = std::getenv("LUCE_MOE_TP_GROUPED_MMVQ") || std::getenv("LUCE_DS4_TP_GROUPED_MMVQ");
        TEST_ASSERT(grouped || ggml_graph_n_nodes(gf) > 2048);
    }
    ggml_free(ctx);
    ggml_free(weights);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_image_storage_admission_metadata() {
    std::fprintf(stderr, "test_image_storage_admission_metadata...");
    using namespace luce::vision;
    ScopedEnvVar duplicate_env("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
    ScopedEnvVar decode_env("LUCE_DS4_DECODE_ALL_COLD");
    unsetenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
    unsetenv("LUCE_DS4_DECODE_ALL_COLD");
    ggml_init_params params{};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr);
    if (!ctx) return;
    DeepSeek4Weights weights;
    weights.n_layer = 1;
    weights.n_expert = 4;
    weights.n_expert_used = 2;
    weights.n_embd = 128;
    weights.n_ff_exp = 128;
    weights.layers.resize(1);
    auto & layer = weights.layers[0];
    layer.ffn_gate_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_1_ROCMFP2_MIX, 128, 128, 4);
    layer.ffn_up_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_1_ROCMFP2_MIX, 128, 128, 4);
    layer.ffn_down_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_Q3_1_ROCMFP3_MIX, 128, 128, 4);
    MoeHybridConfig config;
    config.n_layer = 1;
    config.n_expert = 4;
    config.n_expert_used = 2;
    config.n_embd = 128;
    config.n_ff_exp = 128;
    config.cold_expert_backend = MoeHybridColdBackend::Gpu;
    MoeHybridPlacement placement;
    placement.n_layer = 1;
    placement.n_expert = 4;
    placement.n_expert_used = 2;
    placement.total_hot = 1;
    placement.hot_counts = {1};
    placement.hot_expert_ids = {{2}};
    ImageAdmissionFakeOwner hot, cold;
    cold.alignment = 256;
    cold.padding = 257;
    std::string error;
    ImageStorageEstimate initial;
    TEST_ASSERT(estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, initial, error));
    // Pinned qtype-106 and105 formats occupy10 and14 bytes per32 weights.
    // Three128x128 surfaces occupy5120+5120+7168 bytes per expert.
    TEST_ASSERT(initial.hot_payload_bytes == 17408);
    TEST_ASSERT(initial.cold_payload_bytes == 3 * 17408);
    TEST_ASSERT(initial.hot_allocation_bytes == 17408 + 3 * 128);
    TEST_ASSERT(initial.cold_allocation_bytes == 3 * 17408 + 3 * 512);
    TEST_ASSERT(initial.hot_mix_table_bytes == 17 + 17 + 33);
    TEST_ASSERT(initial.cold_mix_table_bytes == 3 * (17 + 17 + 33));
    TEST_ASSERT(initial.mix_device_allocation_count == 12);
    TEST_ASSERT(initial.largest_copy_bytes == 3 * 7168);
    TEST_ASSERT(initial.host_copy_peak_bytes == 3 * initial.largest_copy_bytes);
    TEST_ASSERT(initial.host_mix_payload_peak_bytes == 34 * 4 + 33 * 3 + 4);
    TEST_ASSERT(initial.hot_buffer_count == 1 && initial.cold_buffer_count == 1);
    TEST_ASSERT(hot.queries == 3 && cold.queries == 3);

    // Changing the actual allocator's maximum splits buffers without losing
    // padding charges or pretending the whole layer must fit one allocation.
    hot.maximum = 10000;
    cold.maximum = 23000;
    ImageStorageEstimate split;
    TEST_ASSERT(estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    TEST_ASSERT(split.hot_buffer_count == 3 && split.cold_buffer_count == 3);
    TEST_ASSERT(split.hot_allocation_bytes == initial.hot_allocation_bytes);
    TEST_ASSERT(split.cold_allocation_bytes == initial.cold_allocation_bytes);
    cold.maximum = 22015; // one byte below the padded down-expert allocation
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    hot.maximum = cold.maximum = SIZE_MAX;
    cold.forced_allocation = SIZE_MAX;
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    TEST_ASSERT(error.find("allocation size") != std::string::npos);
    cold.forced_allocation = 0;

    setenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD", "1", 1);
    ImageStorageEstimate duplicated;
    TEST_ASSERT(estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, true, duplicated, error));
    TEST_ASSERT(duplicated.hot_payload_bytes == initial.hot_payload_bytes);
    TEST_ASSERT(duplicated.cold_payload_bytes == initial.hot_payload_bytes + initial.cold_payload_bytes);
    TEST_ASSERT(duplicated.cold_mix_table_bytes == 4 * (17 + 17 + 33));
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, duplicated, error));
    unsetenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
    setenv("LUCE_DS4_DECODE_ALL_COLD", "1", 1);
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    unsetenv("LUCE_DS4_DECODE_ALL_COLD");

    placement.total_hot = 0;
    placement.hot_counts = {0};
    placement.hot_expert_ids = {{}};
    TEST_ASSERT(estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    TEST_ASSERT(split.hot_payload_bytes == 0 && split.hot_mix_table_bytes == 0);
    TEST_ASSERT(split.cold_payload_bytes == initial.hot_payload_bytes + initial.cold_payload_bytes);
    TEST_ASSERT(split.cold_mix_table_bytes == 4 * 67);
    placement.total_hot = 1;
    placement.hot_counts = {1};
    placement.hot_expert_ids = {{2}};
    const int64_t original_experts = layer.ffn_gate_exps->ne[2];
    layer.ffn_gate_exps->ne[2] = 3;
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    layer.ffn_gate_exps->ne[2] = original_experts;
    const size_t original_stride = layer.ffn_gate_exps->nb[2];
    ++layer.ffn_gate_exps->nb[2];
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    layer.ffn_gate_exps->nb[2] = original_stride;
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &hot.backend, false, split, error));
    config.materialize_cold_experts = false;
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, split, error));
    config.materialize_cold_experts = true;

    // Expert ownership: the explicit cold list is the whole cold stack and
    // the expert it leaves out streams, so it costs the cold owner nothing.
    config.cold_expert_ids = {{0, 3}};
    ImageStorageEstimate owned;
    TEST_ASSERT(estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, owned, error));
    TEST_ASSERT(owned.hot_payload_bytes == initial.hot_payload_bytes);
    TEST_ASSERT(owned.cold_payload_bytes == 2 * 17408);
    TEST_ASSERT(owned.cold_allocation_bytes == 2 * 17408 + 3 * 512);
    TEST_ASSERT(owned.cold_mix_table_bytes == 2 * (17 + 17 + 33));
    config.cold_expert_ids = {{0, 1, 3}, {}};
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, owned, error));
    config.cold_expert_ids = {{0, 1, 2, 3}};
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, false, owned, error));
    setenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD", "1", 1);
    config.cold_expert_ids = {{0, 3}};
    TEST_ASSERT(!estimate_deepseek4_image_storage(weights, placement, config,
        &hot.backend, &cold.backend, true, owned, error));
    unsetenv("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
    config.cold_expert_ids.clear();

    // Actual wrapper sees the fake device's exhausted snapshot. It cannot pass
    // regardless of the machine's memory; no positive case reads /proc. The
    // fake is dedicated memory: a host-shared device is also credited with the
    // GPU driver's page pool, which depends on the machine running the test.
    ImageAdmissionReserves reserves;
    reserves.primary_domain = ImageMemoryDomain::Dedicated;
    reserves.cold_domain = ImageMemoryDomain::Dedicated;
    reserves.cold_runtime_reservation_bytes = 2ULL * 1024 * 1024 * 1024;
    reserves.host_request_bytes = 1024 * 1024;
    reserves.host_loader_overhead_bytes = 1024 * 1024;
    cold.free_bytes = 0;
    ImageAdmissionReport report;
    TEST_ASSERT(!check_deepseek4_image_admission(weights, placement, config,
        &hot.backend, &cold.backend, reserves, report, error));
    TEST_ASSERT(report.storage_estimated && !report.known_charges_fit);
    TEST_ASSERT(report.cold_free_bytes == 0);
    TEST_ASSERT(!check_deepseek4_image_runtime_admission(config,
        &hot.backend, &cold.backend, reserves, report, error));
    TEST_ASSERT(report.storage.hot_allocation_bytes == 0 && report.storage.cold_allocation_bytes == 0);
    TEST_ASSERT(report.cold_required_bytes == reserves.cold_runtime_reservation_bytes);
    TEST_ASSERT(!check_deepseek4_image_host_preparation(0, error));
    TEST_ASSERT(!check_deepseek4_image_host_preparation(std::numeric_limits<uint64_t>::max(), error));
    TEST_ASSERT(hot.allocation_calls == 0 && cold.allocation_calls == 0);
    TEST_ASSERT(hot.graph_calls == 0 && cold.graph_calls == 0);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_image_admission_resource_snapshots() {
    std::fprintf(stderr, "test_image_admission_resource_snapshots...");
    using namespace luce::vision;
    ImageStorageEstimate storage;
    storage.hot_allocation_bytes = 100;
    storage.cold_allocation_bytes = 300;
    storage.hot_mix_table_bytes = 10;
    storage.cold_mix_table_bytes = 30;
    storage.host_copy_peak_bytes = 50;
    storage.host_mix_payload_peak_bytes = 5;
    ImageAdmissionReserves reserves;
    reserves.primary_domain = ImageMemoryDomain::Dedicated;
    reserves.cold_domain = ImageMemoryDomain::HostShared;
    reserves.primary_future_bytes = 20;
    reserves.cold_future_bytes = 40;
    reserves.cold_runtime_reservation_bytes = 200;
    reserves.host_loader_overhead_bytes = 15;
    reserves.host_request_bytes = 100;
    reserves.host_runtime_bytes = 7;
    ImageMemorySnapshot snapshot{130, 570, 677};
    ImageAdmissionReport report;
    std::string error;
    const auto assess = [&]() {
        return assess_deepseek4_image_admission(storage, 150, reserves, snapshot, report, error);
    };
    TEST_ASSERT(assess());
    TEST_ASSERT(report.primary_required_bytes == 130 && report.cold_required_bytes == 570);
    TEST_ASSERT(report.host_required_bytes == 677); // max(load70,request100)+runtime7+UMA570
    --snapshot.host_available_bytes;
    TEST_ASSERT(!assess()); // independent device checks would both pass
    TEST_ASSERT(!report.known_charges_fit);
    snapshot.host_available_bytes = 677;
    --snapshot.cold_free_bytes;
    TEST_ASSERT(!assess());
    snapshot.cold_free_bytes = 570;
    --snapshot.primary_free_bytes;
    TEST_ASSERT(!assess());
    snapshot.primary_free_bytes = 130;
    reserves.cold_domain = ImageMemoryDomain::Dedicated;
    snapshot.host_available_bytes = 107;
    TEST_ASSERT(assess()); // dedicated VRAM must not also consume host admission
    reserves.primary_domain = ImageMemoryDomain::HostShared;
    reserves.cold_domain = ImageMemoryDomain::HostShared;
    snapshot.host_available_bytes = 807;
    TEST_ASSERT(assess());
    TEST_ASSERT(report.host_required_bytes == 807);
    --snapshot.host_available_bytes;
    TEST_ASSERT(!assess());
    reserves.primary_domain = ImageMemoryDomain::Unknown;
    TEST_ASSERT(!assess());
    reserves.primary_domain = ImageMemoryDomain::Dedicated;
    snapshot.host_available_bytes = 677;
    reserves.host_request_bytes = 60;
    TEST_ASSERT(assess());
    TEST_ASSERT(report.host_required_bytes == 647); // load70 exceeds request60
    reserves.host_request_bytes = 100;
    reserves.cold_runtime_reservation_bytes = 149;
    TEST_ASSERT(!assess());
    TEST_ASSERT(report.known_charges_fit); // rejection is missing runtime headroom, not physical exhaustion
    reserves.cold_runtime_reservation_bytes = 200;
    reserves.host_request_bytes = 0;
    TEST_ASSERT(!assess());
    reserves.host_request_bytes = 100;
    reserves.host_loader_overhead_bytes = 0;
    TEST_ASSERT(!assess());
    reserves.host_loader_overhead_bytes = 15;

    // After startup materializes the experts/tables, their bytes disappear
    // from free memory and from new allocations together. Retained KV/draft
    // snapshots added later only shrink the next free-memory snapshot.
    const ImageStorageEstimate resident_storage{};
    ImageAdmissionReserves runtime_reserves = reserves;
    runtime_reserves.host_loader_overhead_bytes = 0;
    ImageMemorySnapshot runtime_snapshot{20, 240, 347};
    const auto runtime_assess = [&]() {
        return assess_deepseek4_image_admission(resident_storage, 150,
            runtime_reserves, runtime_snapshot, report, error);
    };
    TEST_ASSERT(runtime_assess());
    TEST_ASSERT(report.primary_required_bytes == 20 && report.cold_required_bytes == 240);
    TEST_ASSERT(report.host_required_bytes == 347);
    --runtime_snapshot.primary_free_bytes;
    TEST_ASSERT(!runtime_assess());
    runtime_snapshot.primary_free_bytes = 20;
    --runtime_snapshot.cold_free_bytes;
    TEST_ASSERT(!runtime_assess());
    runtime_snapshot.cold_free_bytes = 240;
    --runtime_snapshot.host_available_bytes;
    TEST_ASSERT(!runtime_assess());

    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
    snapshot = {max, max, max};
    storage.hot_allocation_bytes = max;
    TEST_ASSERT(!assess());
    TEST_ASSERT(error.find("overflow") != std::string::npos);
    storage.hot_allocation_bytes = 100;
    storage.host_copy_peak_bytes = max;
    TEST_ASSERT(!assess());
    TEST_ASSERT(error.find("overflow") != std::string::npos);
    storage.host_copy_peak_bytes = 50;
    reserves.host_request_bytes = max - 100;
    TEST_ASSERT(!assess()); // UMA sum overflows even though separate device budgets fit
    TEST_ASSERT(error.find("overflow") != std::string::npos);
    reserves.host_request_bytes = 100;
    TEST_ASSERT(assess());
    TEST_ASSERT(assess_deepseek4_image_admission(report.storage, 150, reserves,
        snapshot, report, error)); // report may safely be reused without losing its estimate
    TEST_ASSERT(report.primary_required_bytes == 130);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_verify_raw_mask_spans() {
    std::fprintf(stderr, "  test_verify_raw_mask_spans ...");
    int cases = 0;
    for (int n_swa : {1, 2, 4, 8, 128}) {
        for (int kv_start = 0; kv_start < 2 * n_swa + 8; ++kv_start) {
            for (int q : {1, 2, 3, 4, 5, 8, 16}) {
                std::vector<int> ring(n_swa, -1);
                for (int pos = 0; pos < kv_start + q; ++pos) {
                    ring[(size_t) (pos % n_swa)] = pos;
                }
                for (int lane = 0; lane < q; ++lane) {
                    DeepSeek4RawRingSpan spans[2];
                    const int count = deepseek4_verify_raw_mask_spans(
                        kv_start, n_swa, q, lane, spans);
                    TEST_ASSERT(count >= 0 && count <= 2);
                    std::vector<bool> masked(n_swa, false);
                    for (int j = 0; j < count; ++j) {
                        TEST_ASSERT(spans[j].row >= 0 && spans[j].count > 0);
                        TEST_ASSERT(spans[j].row + spans[j].count <= n_swa);
                        for (int row = spans[j].row;
                             row < spans[j].row + spans[j].count && row < n_swa; ++row) {
                            if (row >= 0) masked[(size_t) row] = true;
                        }
                    }
                    for (int row = 0; row < n_swa; ++row) {
                        TEST_ASSERT(masked[(size_t) row] ==
                            (ring[(size_t) row] < 0 || ring[(size_t) row] > kv_start + lane));
                    }
                    ++cases;
                }
            }
        }
    }
    std::fprintf(stderr, " %d cases\n", cases);
}

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
static void test_failed_init_preserves_sparse_opt_in() {
    std::fprintf(stderr, "  test_failed_init_preserves_sparse_opt_in ...\n");
    if (ggml_backend_cuda_get_device_count() == 0) return;
    ScopedEnvVar spec("LUCE_DS4_SPEC");
    ScopedEnvVar draft("LUCE_DS4_DRAFT");
    ScopedEnvVar sparse("LUCE_DS4_SPARSE_DECODE_FLASH");
    ScopedEnvVar mmvq("LUCE_MMVQ_MAX_NCOLS");
    setenv("LUCE_DS4_SPEC", "1", 1);
    unsetenv("LUCE_DS4_DRAFT");
    // The removed gfx1151 auto-enable ran in init() BEFORE load_model().
    // Deliberately fail at model loading: even a failed init with no drafter
    // must not change process-wide sparse-verifier policy for the next model.
    // This tests early-init side effects, not successful verifier construction.
    const std::string missing_model = make_temp_gguf_path("missing");
    for (const char * value : {static_cast<const char *>(nullptr), "0", "1"}) {
        if (value) setenv("LUCE_DS4_SPARSE_DECODE_FLASH", value, 1);
        else unsetenv("LUCE_DS4_SPARSE_DECODE_FLASH");
        DeepSeek4BackendConfig cfg;
        cfg.model_path = missing_model.c_str();
        cfg.device.gpu = 0;
        DeepSeek4Backend backend(cfg);
        TEST_ASSERT(!backend.init());
        const char * actual = std::getenv("LUCE_DS4_SPARSE_DECODE_FLASH");
        TEST_ASSERT(value ? actual && std::strcmp(actual, value) == 0 : !actual);
    }
}

static void test_failed_init_preserves_mix_mmq_policy() {
    std::fprintf(stderr, "  test_failed_init_preserves_mix_mmq_policy ...\n");
    if (ggml_backend_cuda_get_device_count() == 0) return;
    ScopedEnvVar saved("LUCE_DS4_MIX_MMQ_PREFILL");
    const std::string missing_model = make_temp_gguf_path("missing-mix-policy");
    for (const char * value : {static_cast<const char *>(nullptr), "0", "1"}) {
        if (value) setenv("LUCE_DS4_MIX_MMQ_PREFILL", value, 1);
        else unsetenv("LUCE_DS4_MIX_MMQ_PREFILL");
        for (auto mode : {PrefillAttentionMode::Sparse, PrefillAttentionMode::Exact}) {
            DeepSeek4BackendConfig cfg;
            cfg.model_path = missing_model.c_str();
            cfg.device.gpu = 0;
            cfg.prefill_mode = mode;
            DeepSeek4Backend backend(cfg);
            TEST_ASSERT(!backend.init());
            const char * actual = std::getenv("LUCE_DS4_MIX_MMQ_PREFILL");
            TEST_ASSERT(value ? actual && std::strcmp(actual, value) == 0 : !actual);
        }
    }
}
#endif

static DeepSeek4LayerSplitAdapter make_test_adapter() {
    DeepSeek4LayerSplitAdapterConfig cfg;
    cfg.device.gpu = 0;
    cfg.device.max_ctx = 8192;
    return DeepSeek4LayerSplitAdapter(cfg);
}

static std::vector<uint8_t> make_tensor_pattern(const ggml_tensor * tensor,
                                                uint8_t seed) {
    std::vector<uint8_t> data(ggml_nbytes(tensor));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (uint8_t)(seed + (uint8_t)(i % 251));
    }
    return data;
}

static void write_tensor_pattern(ggml_tensor * tensor, uint8_t seed) {
    const std::vector<uint8_t> data = make_tensor_pattern(tensor, seed);
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
}

static std::vector<uint8_t> read_tensor_bytes(const ggml_tensor * tensor) {
    std::vector<uint8_t> data(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0, data.size());
    return data;
}

static std::vector<uint8_t> read_tensor_rows(const ggml_tensor * tensor,
                                             int rows) {
    const size_t bytes = rows > 0
        ? ggml_row_size(tensor->type, tensor->ne[0]) * (size_t) rows : 0;
    std::vector<uint8_t> data(bytes);
    if (bytes > 0) ggml_backend_tensor_get(tensor, data.data(), 0, bytes);
    return data;
}

static bool init_snapshot_test_shard(DeepSeek4LayerSplitAdapter & adapter) {
    adapter.shards_.resize(1);
    auto & shard = adapter.shards_[0];
    shard.backend = ggml_backend_cpu_init();
    if (!shard.backend) return false;
    shard.layer_begin = 0;
    shard.layer_end = 1;
    shard.weights.n_layer = 1;
    shard.weights.n_embd = 4;
    shard.weights.n_hc = 1;
    shard.weights.head_dim = 4;
    shard.weights.n_swa = 8;
    shard.weights.n_indexer_head_dim = 2;
    shard.weights.compress_ratios = {4};
    return create_deepseek4_cache(shard.backend, shard.weights, 16, shard.cache);
}

static void test_auto_split_computation() {
    std::fprintf(stderr, "  test_auto_split_computation ...");

    ScopedEnvVar env_guard("LUCE_DS4_CUDA_LAYERS");
    auto adapter = make_test_adapter();

    setenv("LUCE_DS4_CUDA_LAYERS", "17", 1);
    TEST_ASSERT(adapter.compute_auto_split_layers() == 17);

    unsetenv("LUCE_DS4_CUDA_LAYERS");
    const int estimated =
        DeepSeek4LayerSplitAdapter::estimate_cuda_layers_from_free_bytes(
            20ULL * 1024 * 1024 * 1024);
    TEST_ASSERT(estimated >= 1 && estimated <= 42);
    TEST_ASSERT(estimated == 9);

    const int computed = adapter.compute_auto_split_layers();
    TEST_ASSERT(computed >= 1 && computed <= 42);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_range_validation() {
    std::fprintf(stderr, "  test_layer_range_validation ...");

    const auto equal = compute_layer_ranges(43, 2, {1.0, 1.0});
    TEST_ASSERT(equal.size() == 2);
    if (equal.size() == 2) {
        TEST_ASSERT(equal[0].begin == 0 && equal[0].end == 22);
        TEST_ASSERT(equal[1].begin == 22 && equal[1].end == 43);
    }

    const auto front_heavy = compute_layer_ranges(43, 2, {2.0, 1.0});
    TEST_ASSERT(front_heavy.size() == 2);
    if (front_heavy.size() == 2) {
        TEST_ASSERT(front_heavy[0].begin == 0 && front_heavy[0].end == 29);
        TEST_ASSERT(front_heavy[1].begin == 29 && front_heavy[1].end == 43);
    }

    const auto back_heavy = compute_layer_ranges(43, 2, {1.0, 2.0});
    TEST_ASSERT(back_heavy.size() == 2);
    if (back_heavy.size() == 2) {
        TEST_ASSERT(back_heavy[0].begin == 0 && back_heavy[0].end == 14);
        TEST_ASSERT(back_heavy[1].begin == 14 && back_heavy[1].end == 43);
    }

    const auto three_way = compute_layer_ranges(43, 3, {1.0, 1.0, 1.0});
    TEST_ASSERT(three_way.size() == 3);
    if (three_way.size() == 3) {
        TEST_ASSERT(three_way[0].begin == 0 && three_way[0].end == 14);
        TEST_ASSERT(three_way[1].begin == 14 && three_way[1].end == 29);
        TEST_ASSERT(three_way[2].begin == 29 && three_way[2].end == 43);
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_hc_state_dimensions() {
    std::fprintf(stderr, "  test_hc_state_dimensions ...");

    DeepSeek4Weights weights;
    TEST_ASSERT(weights.n_hc == 4);
    TEST_ASSERT(weights.n_embd == 4096);
    TEST_ASSERT(DeepSeek4LayerSplitAdapter::hc_state_elements(weights) == 16384);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_request_propagates_sampler() {
    std::fprintf(stderr, "  test_layer_split_request_propagates_sampler ...");

    DeepSeek4LayerSplitAdapter adapter({});
    GenerateRequest req;
    req.do_sample = true;
    req.sampler.temp = 0.25f;
    req.sampler.top_p = 0.9f;
    req.sampler.seed = 42;

    adapter.begin_request(req);

    TEST_ASSERT(adapter.sampler_.temp == req.sampler.temp);
    TEST_ASSERT(adapter.sampler_.top_p == req.sampler.top_p);
    TEST_ASSERT(adapter.sampler_.seed == req.sampler.seed);
    std::mt19937_64 expected(req.sampler.seed);
    TEST_ASSERT(adapter.sampler_rng_() == expected());

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_sampler_uses_prompt_history() {
    std::fprintf(stderr, "  test_layer_split_sampler_uses_prompt_history ...");

    SamplerCfg sampler;
    sampler.rep_pen = 2.0f;
    const std::vector<float> logits = {0.0f, 4.0f, 3.0f};
    const std::vector<int32_t> prompt_history = {1};
    std::vector<int32_t> out_tokens;
    std::mt19937_64 rng(42);
    ThinkingBudget budget(nullptr, 1);
    const bool ok = run_layer_split_ar_decode(
        /*last_tok=*/1, /*committed=*/1, budget, /*vocab=*/3,
        logits, sampler, rng, prompt_history,
        [](const std::vector<int32_t> &, int, int &,
           std::vector<float> *) { return false; },
        [](int) { return false; }, out_tokens, DaemonIO{});

    TEST_ASSERT(ok);
    TEST_ASSERT(out_tokens.size() == 1);
    if (out_tokens.size() == 1) {
        TEST_ASSERT(out_tokens[0] == 2);
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_sampler_appends_generated_tokens() {
    std::fprintf(stderr,
                 "  test_layer_split_sampler_appends_generated_tokens ...");

    SamplerCfg sampler;
    sampler.rep_pen = 2.0f;
    const std::vector<float> logits = {0.0f, 4.0f, 3.0f};
    std::vector<int32_t> out_tokens;
    std::mt19937_64 rng(42);
    ThinkingBudget budget(nullptr, 2);
    const bool ok = run_layer_split_ar_decode(
        /*last_tok=*/0, /*committed=*/0, budget, /*vocab=*/3,
        logits, sampler, rng, /*history_prefix=*/{},
        [&logits](const std::vector<int32_t> &, int, int &,
                  std::vector<float> * logits_out) {
            if (logits_out) *logits_out = logits;
            return true;
        },
        [](int) { return false; }, out_tokens, DaemonIO{});

    TEST_ASSERT(ok);
    // With no prompt history the first sample is the plain argmax (token 1);
    // the second sees token 1 in history, so rep_pen drops its logit to 2 and
    // token 2 (logit 3) wins.
    TEST_ASSERT(out_tokens == std::vector<int32_t>({1, 2}));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_thinking_budget_commits_replacements() {
    std::fprintf(stderr, "  test_layer_split_thinking_budget_commits_replacements ...");
    BudgetHook hook;
    hook.close_token_ids = {5, 6};
    hook.marker_token_ids = {6};
    hook.hard_limit_remaining = 4;
    ThinkingBudget budget(hook, 7);
    std::vector<int32_t> out, forwarded, positions;
    std::mt19937_64 rng(42);
    const bool ok = run_layer_split_ar_decode(
        /*last_tok=*/1, /*committed=*/100, budget, /*vocab=*/7,
        {}, SamplerCfg{}, rng, {},
        [&](const std::vector<int32_t> & tokens, int pos, int & next,
            std::vector<float> *) {
            forwarded.push_back(tokens.front());
            positions.push_back(pos);
            next = 2;
            return true;
        },
        [](int) { return false; }, out, DaemonIO{});
    TEST_ASSERT(ok);
    TEST_ASSERT(out == std::vector<int32_t>({1, 2, 2, 5, 6, 2, 2}));
    TEST_ASSERT(forwarded == std::vector<int32_t>({1, 2, 2, 5, 6, 2}));
    TEST_ASSERT(positions == std::vector<int32_t>({101, 102, 103, 104, 105, 106}));
    TEST_ASSERT(budget.forced_close());
    TEST_ASSERT(budget.remaining() == 0);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_thinking_budget_natural_seed_and_cancellation() {
    std::fprintf(stderr, "  test_layer_split_thinking_budget_natural_seed_and_cancellation ...");
    BudgetHook hook;
    hook.close_token_ids = {5, 6};
    hook.marker_token_ids = {6};
    hook.hard_limit_remaining = 4;
    std::mt19937_64 rng(42);
    std::vector<int32_t> out;
    ThinkingBudget natural(hook, 5);
    const bool ok = run_layer_split_ar_decode(
        /*last_tok=*/6, /*committed=*/100, natural, /*vocab=*/7,
        {}, SamplerCfg{}, rng, {},
        [](const std::vector<int32_t> &, int, int & next,
           std::vector<float> *) { next = 2; return true; },
        [](int) { return false; }, out, DaemonIO{});
    TEST_ASSERT(ok);
    TEST_ASSERT(out == std::vector<int32_t>({6, 2, 2, 2, 2}));
    TEST_ASSERT(natural.naturally_closed());
    TEST_ASSERT(!natural.forced_close());
    TEST_ASSERT(natural.remaining() == 0);

    ThinkingBudget cancelled(hook, 4);
    DaemonIO io;
    io.on_token = [](int32_t) { return false; };
    int forwards = 0;
    out.clear();
    const bool stopped = run_layer_split_ar_decode(
        /*last_tok=*/1, /*committed=*/100, cancelled, /*vocab=*/7,
        {}, SamplerCfg{}, rng, {},
        [&](const std::vector<int32_t> &, int, int &, std::vector<float> *) {
            ++forwards;
            return false;
        },
        [](int) { return false; }, out, io);
    TEST_ASSERT(stopped);
    TEST_ASSERT(out == std::vector<int32_t>({5}));
    TEST_ASSERT(cancelled.forced_close());
    TEST_ASSERT(cancelled.remaining() == 3);
    TEST_ASSERT(forwards == 0);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_thinking_budget_external_cancellation() {
    std::fprintf(stderr, "  test_layer_split_thinking_budget_external_cancellation ...");
    for (const bool cancel_seed : {true, false}) {
        BudgetHook hook;
        hook.close_token_ids = {5, 6};
        hook.marker_token_ids = {6};
        hook.hard_limit_remaining = 4;
        ThinkingBudget budget(hook, cancel_seed ? 4 : 5);
        std::mt19937_64 rng(42);
        bool cancel = cancel_seed;
        std::vector<int32_t> out, delivered, forwarded;
        DaemonIO io;
        io.should_cancel = [&] { return cancel; };
        io.on_token = [&](int32_t token) {
            delivered.push_back(token);
            return true;
        };
        const bool ok = run_layer_split_ar_decode(
            /*last_tok=*/1, /*committed=*/100, budget, /*vocab=*/7,
            {}, SamplerCfg{}, rng, {},
            [&](const std::vector<int32_t> & tokens, int, int & next,
                std::vector<float> *) {
                forwarded.push_back(tokens.front());
                next = 2;
                cancel = true;
                return true;
            },
            [](int) { return false; }, out, io);
        const std::vector<int32_t> expected = cancel_seed
            ? std::vector<int32_t>{} : std::vector<int32_t>{1};
        TEST_ASSERT(ok);
        TEST_ASSERT(out == expected);
        TEST_ASSERT(delivered == expected);
        TEST_ASSERT(forwarded == expected);
        TEST_ASSERT(budget.remaining() == 4);
        TEST_ASSERT(!budget.forced_close());
    }
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

class TestLayerSplitHistoryAdapter final : public LayerSplitAdapter {
public:
    const char * name() const override { return "test-history"; }
    bool init() override { return true; }
    int max_context() const override { return 64; }
    void reset_request_state() override { reset_called = true; }
    bool prefill(const std::vector<int32_t> & prompt,
                 int, int & last_tok) override {
        prefilled.insert(prefilled.end(), prompt.begin(), prompt.end());
        last_tok = 2;
        return true;
    }
    bool decode_ar(int, int, ThinkingBudget & budget,
                   const std::vector<int32_t> & history_prefix,
                   std::vector<int32_t> & out_tokens,
                   const DaemonIO &) override {
        decoded_history = history_prefix;
        out_tokens.push_back(budget.apply(2).token);
        return true;
    }
    bool supports_cpu_sampling() const override { return true; }
    void free_drafter() override {}
    int snapshot_cur_pos(int) const override { return 1; }
    bool snapshot_restore(int) override {
        restore_called = true;
        return true;
    }
    int current_last_token() const override { return 1; }
    void shutdown() override {}

    bool reset_called = false;
    bool restore_called = false;
    std::vector<int32_t> prefilled;
    std::vector<int32_t> decoded_history;
};

static void test_layer_split_restore_preserves_full_sampling_history() {
    std::fprintf(stderr,
                 "  test_layer_split_restore_preserves_full_sampling_history ...");

    auto adapter = std::make_unique<TestLayerSplitHistoryAdapter>();
    auto * observed = adapter.get();
    LayerSplitBackend backend(std::move(adapter));
    GenerateRequest req;
    req.prompt = {1, 2, 3};
    req.n_gen = 1;

    const GenerateResult result =
        backend.restore_and_generate_impl(0, req, DaemonIO{});

    TEST_ASSERT(result.ok());
    TEST_ASSERT(observed->restore_called);
    TEST_ASSERT(!observed->reset_called);
    TEST_ASSERT(observed->prefilled == std::vector<int32_t>({2, 3}));
    TEST_ASSERT(observed->decoded_history == req.prompt);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_backend_sampling_penalizes_prompt_history() {
    std::fprintf(stderr, "  test_backend_sampling_penalizes_prompt_history ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    backend.w_.n_vocab = 3;

    std::vector<int32_t> emitted;
    DaemonIO io;
    io.on_token = [&](int32_t tok) {
        emitted.push_back(tok);
        return true;
    };

    auto decode_one = [&](const SamplerCfg & sampler) {
        backend.last_logits_ = {0.0f, 4.0f, 3.0f};
        backend.sampler_ = sampler;
        emitted.clear();
        std::vector<int32_t> generated;
        ThinkingBudget budget(nullptr, 1);
        const bool ok = backend.do_decode(
            /*committed=*/1,
            /*n_gen=*/1,
            /*history_prefix=*/{1},
            generated,
            io, budget);
        TEST_ASSERT(ok);
        TEST_ASSERT(emitted == generated);
        return generated.empty() ? int32_t{-1} : generated.front();
    };

    SamplerCfg greedy;
    TEST_ASSERT(decode_one(greedy) == 1);

    SamplerCfg penalized;
    penalized.rep_pen = 2.0f;
    TEST_ASSERT(decode_one(penalized) == 2);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_loader_rejects_missing_required_metadata(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_loader_rejects_missing_required_metadata ...");

    DeepSeek4FixtureOptions opts;
    opts.include_vocab_size = false;
    const std::string path = write_deepseek4_loader_fixture(opts);
    DeepSeek4Weights weights;
    const bool ok = load_deepseek4_gguf(path, backend, weights);
    TEST_ASSERT(!ok);
    // The fixture has no tokenizer token list either, so no size can be derived.
    TEST_ASSERT_MSG(std::string(luce_last_error()).find(
                        "no vocabulary size") != std::string::npos,
                    luce_last_error());
    free_deepseek4_weights(weights);
    unlink(path.c_str());

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_loader_rejects_invalid_compress_ratio_type(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_loader_rejects_invalid_compress_ratio_type ...");

    DeepSeek4FixtureOptions opts;
    opts.write_compress_ratios = true;
    opts.compress_ratios_type = GGUF_TYPE_INT16;
    const std::string path = write_deepseek4_loader_fixture(opts);
    DeepSeek4Weights weights;
    const bool ok = load_deepseek4_gguf(path, backend, weights);
    TEST_ASSERT(!ok);
    TEST_ASSERT_MSG(std::string(luce_last_error()).find(
                        "deepseek4.attention.compress_ratios array element type must be i32 or u32") != std::string::npos,
                    luce_last_error());
    free_deepseek4_weights(weights);
    unlink(path.c_str());

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_loader_reads_tokenizer_special_ids(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_loader_reads_tokenizer_special_ids ...");

    DeepSeek4FixtureOptions opts;
    opts.eos_id = 151645;
    opts.eot_id = 151643;
    const std::string path = write_deepseek4_loader_fixture(opts);
    DeepSeek4Weights weights;
    const bool ok = load_deepseek4_gguf(path, backend, weights);
    TEST_ASSERT_MSG(ok, luce_last_error());
    if (ok) {
        TEST_ASSERT(weights.eos_id == 151645);
        TEST_ASSERT(weights.eos_chat_id == 151643);
        TEST_ASSERT(deepseek4_is_eos_tok(151645, weights));
        TEST_ASSERT(deepseek4_is_eos_tok(151643, weights));
        TEST_ASSERT(!deepseek4_is_eos_tok(151644, weights));
    }
    free_deepseek4_weights(weights);
    unlink(path.c_str());

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_loader_rejects_truncated_tensor_data(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_loader_rejects_truncated_tensor_data ...");

    const std::string path = write_deepseek4_tensor_fixture();
    {
        DeepSeek4Weights weights;
        const bool ok = load_deepseek4_gguf(path, backend, weights);
        TEST_ASSERT_MSG(ok, luce_last_error());
        free_deepseek4_weights(weights);
    }

    struct stat st{};
    TEST_ASSERT(stat(path.c_str(), &st) == 0);
    const off_t truncated_size = (off_t)st.st_size - 8;
    TEST_ASSERT(truncated_size > 0);
    TEST_ASSERT(truncate(path.c_str(), truncated_size) == 0);

    {
        DeepSeek4Weights weights;
        const bool ok = load_deepseek4_gguf(path, backend, weights);
        TEST_ASSERT(!ok);
        TEST_ASSERT_MSG(std::string(luce_last_error()).find(
                            "truncated or corrupt") != std::string::npos,
                        luce_last_error());
        free_deepseek4_weights(weights);
    }
    unlink(path.c_str());

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}


static std::string write_deepseek4_lutvq_fixture(
        int up_n_experts,
        int down_in_dim,
        uint64_t bad_codes_offset,
        int8_t bad_sign_val,
        const char * up_layer_prefix = "blk.0",
        bool lutvq_tok_embd = false,
        int extra_padded_up_index_order = 0,
        int extra_padded_f16_up_weight_order = 0) {
    ggml_init_params ip{};
    ip.mem_size = 16u << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();

    const uint32_t n_embd = 256, n_ff = 256, n_exp = 4;
    gguf_set_val_str(g, "general.architecture", "deepseek4");
    gguf_set_val_u32(g, "deepseek4.block_count", 1);
    gguf_set_val_u32(g, "deepseek4.embedding_length", n_embd);
    gguf_set_val_u32(g, "deepseek4.vocab_size", 8);
    gguf_set_val_u32(g, "deepseek4.attention.head_count", 1);
    gguf_set_val_u32(g, "deepseek4.attention.head_count_kv", 1);
    gguf_set_val_u32(g, "deepseek4.attention.key_length", 4);
    gguf_set_val_u32(g, "deepseek4.rope.dimension_count", 4);
    gguf_set_val_u32(g, "deepseek4.attention.q_lora_rank", 4);
    gguf_set_val_u32(g, "deepseek4.attention.output_lora_rank", 4);
    gguf_set_val_u32(g, "deepseek4.attention.output_group_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_count", n_exp);
    gguf_set_val_u32(g, "deepseek4.expert_used_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_shared_count", 1);
    gguf_set_val_u32(g, "deepseek4.expert_feed_forward_length", n_ff);
    gguf_set_val_u32(g, "deepseek4.hash_layer_count", 0);
    gguf_set_val_u32(g, "deepseek4.attention.sliding_window", 8);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.head_count", 1);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.key_length", 4);
    gguf_set_val_u32(g, "deepseek4.attention.indexer.top_k", 1);
    gguf_set_val_u32(g, "deepseek4.hyper_connection.count", 1);
    gguf_set_val_u32(g, "deepseek4.hyper_connection.sinkhorn_iterations", 1);

    ggml_tensor * signs = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 256);
    ggml_set_name(signs, "luce.lutvq.q256_signs");
    std::memset(signs->data, 1, 256);
    if (bad_sign_val != 1) static_cast<int8_t *>(signs->data)[0] = bad_sign_val;
    gguf_add_tensor(g, signs);

    if (lutvq_tok_embd) {
        ggml_tensor * tok = ggml_new_tensor_2d(ctx, GGML_TYPE_LUCE_LUTVQ, (int) n_embd, 8);
        ggml_set_name(tok, "token_embd.weight");
        std::memset(tok->data, 0, ggml_nbytes(tok));
        gguf_add_tensor(g, tok);
    }

    auto add_part = [&](const char * layer_prefix, const char * part, int in_d, int out_d, int exp_cnt, uint64_t off_bump) {
        const std::string base = std::string(layer_prefix) + "." + part;
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_LUCE_LUTVQ, in_d, out_d, exp_cnt);
        ggml_set_name(w, (base + ".weight").c_str());
        std::memset(w->data, 0, ggml_nbytes(w));
        gguf_add_tensor(g, w);

        const uint64_t c_bytes = luce_lutvq_expected_codes_bytes(0, out_d, in_d);
        const uint64_t s_bytes = luce_lutvq_expected_scales_bytes(out_d, in_d);
        const uint64_t c_stride = (c_bytes + 255u) & ~uint64_t(255u);
        ggml_tensor * codes = ggml_new_tensor_1d(
                ctx, GGML_TYPE_I8, (int64_t) (exp_cnt * c_stride + off_bump));
        ggml_set_name(codes, (base + ".lutvq_codes").c_str());
        std::memset(codes->data, 0, ggml_nbytes(codes));
        gguf_add_tensor(g, codes);

        ggml_tensor * idx = ggml_new_tensor_1d(
                ctx, GGML_TYPE_I8, (int64_t) ((size_t) exp_cnt * sizeof(luce_lutvq_expert_desc)));
        ggml_set_name(idx, (base + ".lutvq_index").c_str());
        auto * descs = static_cast<luce_lutvq_expert_desc *>(idx->data);
        for (int e = 0; e < exp_cnt; ++e) {
            luce_lutvq_expert_desc d{};
            d.codes_offset  = (uint64_t) e * c_stride + (e == 0 ? off_bump : 0u);
            d.scales_offset = (uint64_t) e * s_bytes;
            d.codes_bytes   = (uint32_t) c_bytes;
            d.scales_bytes  = (uint32_t) s_bytes;
            d.lut_id        = 0;
            d.rotation_id   = 0;
            d.mode          = 0;
            d.flags         = LUCE_LUTVQ_FLAGS_V1;
            descs[e] = d;
        }
        gguf_add_tensor(g, idx);

        const int n_sg = in_d / QK_LUCE_LUTVQ;
        ggml_tensor * lut8 = ggml_new_tensor_1d(
                ctx, GGML_TYPE_I8, (int64_t) n_sg * LUCE_LUTVQ_LUT_SIZE * 8);
        ggml_set_name(lut8, (base + ".lutvq_lut_d8").c_str());
        std::memset(lut8->data, 0, ggml_nbytes(lut8));
        gguf_add_tensor(g, lut8);
    };

    auto add_padded_up_index = [&]() {
        ggml_tensor * pad_idx = ggml_new_tensor_1d(
                ctx, GGML_TYPE_I8, (int64_t) ((size_t) n_exp * sizeof(luce_lutvq_expert_desc)));
        ggml_set_name(pad_idx, "blk.00.ffn_up_exps.lutvq_index");
        std::memset(pad_idx->data, 0, ggml_nbytes(pad_idx));
        gguf_add_tensor(g, pad_idx);
    };

    auto add_padded_f16_up_weight = [&]() {
        ggml_tensor * pad_w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, (int) n_embd, (int) n_ff, (int) n_exp);
        ggml_set_name(pad_w, "blk.00.ffn_up_exps.weight");
        std::memset(pad_w->data, 0, ggml_nbytes(pad_w));
        gguf_add_tensor(g, pad_w);
    };

    if (extra_padded_up_index_order < 0) add_padded_up_index();
    if (extra_padded_f16_up_weight_order < 0) add_padded_f16_up_weight();
    add_part("blk.0",         "ffn_gate_exps", (int) n_embd, (int) n_ff, (int) n_exp, bad_codes_offset);
    add_part(up_layer_prefix, "ffn_up_exps",   (int) n_embd, (int) n_ff, up_n_experts, 0);
    add_part("blk.0",         "ffn_down_exps", down_in_dim,  (int) n_embd, (int) n_exp, 0);
    if (extra_padded_up_index_order > 0) add_padded_up_index();
    if (extra_padded_f16_up_weight_order > 0) add_padded_f16_up_weight();

    const std::string path = make_temp_gguf_path("lutvq_prealloc");
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

static void test_loader_lutvq_prealloc_geometry_validation(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_loader_lutvq_prealloc_geometry_validation ...");

    TargetLoadPlan plan;
    plan.expert_metadata_only = true;

    // 1. Consistent 4/4/4 model geometry passes pre-alloc validation and populates metadata.
    {
        const std::string p = write_deepseek4_lutvq_fixture(4, 256, 0, 1);
        DeepSeek4Weights w;
        const bool ok = load_deepseek4_gguf_partial(p, backend, plan, w);
        TEST_ASSERT_MSG(ok, luce_last_error());
        TEST_ASSERT(w.layers.size() == 1);
        TEST_ASSERT(w.layers[0].lutvq[0].expert_codes_bytes.size() == 4u);
        TEST_ASSERT(w.layers[0].lutvq[1].expert_codes_bytes.size() == 4u);
        TEST_ASSERT(w.layers[0].lutvq[2].expert_codes_bytes.size() == 4u);
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 2. Inconsistent expert count (4/3/4 vs model n_expert=4) is rejected pre-alloc.
    {
        const std::string p = write_deepseek4_lutvq_fixture(3, 256, 0, 1);
        DeepSeek4Weights w;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, plan, w));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("model geometry") != std::string::npos,
                        luce_last_error());
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 3. Mismatched projection dimension (down in_dim=512 != n_ff_exp=256) is rejected pre-alloc.
    {
        const std::string p = write_deepseek4_lutvq_fixture(4, 512, 0, 1);
        DeepSeek4Weights w;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, plan, w));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("model geometry") != std::string::npos,
                        luce_last_error());
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 4. Unaligned codes_offset (64 != 0 mod 256) is rejected pre-alloc.
    {
        const std::string p = write_deepseek4_lutvq_fixture(4, 256, 64, 1);
        DeepSeek4Weights w;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, plan, w));
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 5. Invalid q256_signs (0 instead of +/-1) is rejected pre-alloc.
    {
        const std::string p = write_deepseek4_lutvq_fixture(4, 256, 0, 0);
        DeepSeek4Weights w;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, plan, w));
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 6. Unsupported LUT-VQ tensor role (token_embd.weight) is rejected pre-alloc,
    //    and CpuEmbedder::embed refuses GGML_TYPE_LUCE_LUTVQ cleanly without abort.
    {
        const std::string p = write_deepseek4_lutvq_fixture(4, 256, 0, 1, "blk.0", /*lutvq_tok_embd=*/true);
        DeepSeek4Weights w;
        TargetLoadPlan full_plan;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, full_plan, w));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("unsupported or noncanonical") != std::string::npos,
                        luce_last_error());
        TEST_ASSERT(w.buf == nullptr);
        free_deepseek4_weights(w);
        unlink(p.c_str());

        CpuEmbedder emb;
        uint8_t dummy[16] = {};
        emb.tok_embd_bytes = dummy;
        emb.tok_embd_type  = GGML_TYPE_LUCE_LUTVQ;
        emb.n_embd         = 256;
        emb.n_vocab        = 1;
        emb.row_bytes      = 2;
        int32_t id = 0;
        float out_row[256] = {};
        TEST_ASSERT(!emb.embed(&id, 1, out_row));
    }

    // 7. Noncanonical zero-padded layer name (blk.00.ffn_up_exps.weight) is rejected pre-alloc.
    {
        const std::string p = write_deepseek4_lutvq_fixture(3, 256, 0, 1, "blk.00");
        DeepSeek4Weights w;
        TargetLoadPlan full_plan;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, full_plan, w));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("unsupported or noncanonical") != std::string::npos,
                        luce_last_error());
        TEST_ASSERT(w.buf == nullptr);
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 8. Coexisting canonical and zero-padded I8 companions (blk.0.* + blk.00.*) are rejected pre-alloc in both orders.
    for (int order : {-1, 1}) {
        const std::string p = write_deepseek4_lutvq_fixture(4, 256, 0, 1, "blk.0", false, order);
        DeepSeek4Weights w;
        TargetLoadPlan full_plan;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, full_plan, w));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("unsupported or noncanonical") != std::string::npos,
                        luce_last_error());
        TEST_ASSERT(w.buf == nullptr);
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    // 9. Coexisting canonical LUT-VQ weight and zero-padded F16 weight (blk.00.ffn_up_exps.weight)
    //    are rejected pre-alloc in both orders so noncanonical weights cannot shadow LUT-VQ weights.
    for (int order : {-1, 1}) {
        const std::string p = write_deepseek4_lutvq_fixture(4, 256, 0, 1, "blk.0", false, 0, order);
        DeepSeek4Weights w;
        TargetLoadPlan full_plan;
        TEST_ASSERT(!load_deepseek4_gguf_partial(p, backend, full_plan, w));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("noncanonical routed expert weight") != std::string::npos,
                        luce_last_error());
        TEST_ASSERT(w.buf == nullptr);
        free_deepseek4_weights(w);
        unlink(p.c_str());
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_image_bias_loader_opt_in_contract(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_image_bias_loader_opt_in_contract ...");
    DeepSeek4FixtureOptions valid;
    valid.vocab_size = 129280;
    valid.image_biases = true;
    valid.add_mtp_image_bias = true;
    // Both spellings load: the source checkpoint's and llama.cpp's.
    for (bool llama_cpp_names : {false, true}) {
    valid.llama_cpp_image_bias_names = llama_cpp_names;
    const std::string path = write_deepseek4_loader_fixture(valid);
    for (bool enabled : {false, true}) {
        TargetLoadPlan plan;
        plan.load_ds4_image_bias = enabled;
        DeepSeek4Weights weights;
        const bool ok = load_deepseek4_gguf_partial(path, backend, plan, weights);
        TEST_ASSERT_MSG(ok, luce_last_error());
        if (ok) {
            TEST_ASSERT(weights.layers.size() == 43);
            for (size_t i = 0; i < weights.layers.size(); ++i) {
                const auto bias = weights.layers[i].ffn_gate_bias_vl;
                TEST_ASSERT(bool(bias) == enabled);
                if (bias) {
                    TEST_ASSERT(bias->type == GGML_TYPE_F32 && ggml_nelements(bias) == 256);
                    std::vector<float> values(256);
                    ggml_backend_tensor_get(bias, values.data(), 0, values.size() * sizeof(float));
                    TEST_ASSERT(std::all_of(values.begin(), values.end(),
                        [i](float value) { return value == float(i + 1); }));
                }
            }
            if (weights.ctx) {
                const auto mtp = ggml_get_tensor(weights.ctx, llama_cpp_names
                    ? "blk.43.exp_probs_b_vl.bias" : "layers.43.ffn.gate.bias_vl");
                TEST_ASSERT(mtp == nullptr || (mtp->buffer == nullptr && mtp->data == nullptr));
            }
        }
        free_deepseek4_weights(weights);
    }
    unlink(path.c_str());
    }
    valid.llama_cpp_image_bias_names = false;
    const std::string path = write_deepseek4_loader_fixture(valid);
    for (int boundary : {0, 1}) {
        TargetLoadPlan plan;
        plan.load_ds4_image_bias = true;
        if (boundary == 0) plan.layer_begin = 1;
        else plan.layer_end = 42;
        DeepSeek4Weights weights;
        TEST_ASSERT(!load_deepseek4_gguf_partial(path, backend, plan, weights));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("one F32[n_expert] image router bias per layer") != std::string::npos,
                        luce_last_error());
        TEST_ASSERT(weights.ctx == nullptr && weights.buf == nullptr);
        free_deepseek4_weights(weights);
    }
    unlink(path.c_str());

    std::vector<DeepSeek4FixtureOptions> invalid;
    auto missing_all = valid;
    missing_all.image_biases = false;
    invalid.push_back(missing_all);
    for (int layer : {0, 21, 42}) {
        auto missing = valid;
        missing.missing_image_bias = layer;
        invalid.push_back(missing);
    }
    auto wrong_type = valid;
    wrong_type.malformed_image_bias = 21;
    wrong_type.image_bias_type = GGML_TYPE_F16;
    invalid.push_back(wrong_type);
    auto wrong_width = valid;
    wrong_width.malformed_image_bias = 42;
    wrong_width.image_bias_width = 255;
    invalid.push_back(wrong_width);
    auto matrix = valid;
    matrix.malformed_image_bias = 0;
    matrix.image_bias_width = 128;
    matrix.image_bias_rows = 2;
    invalid.push_back(matrix);
    // Decoder width and vocabulary are checked against the projector's own
    // metadata when it loads, not here.
    for (const auto & options : invalid) {
        const std::string bad_path = write_deepseek4_loader_fixture(options);
        TargetLoadPlan plan;
        plan.load_ds4_image_bias = true;
        DeepSeek4Weights weights;
        TEST_ASSERT(!load_deepseek4_gguf_partial(bad_path, backend, plan, weights));
        TEST_ASSERT_MSG(std::string(luce_last_error()).find("one F32[n_expert] image router bias per layer") != std::string::npos,
                        luce_last_error());
        TEST_ASSERT(weights.ctx == nullptr && weights.buf == nullptr && weights.dense_split_buf == nullptr);
        free_deepseek4_weights(weights);
        plan.load_ds4_image_bias = false;
        TEST_ASSERT_MSG(load_deepseek4_gguf_partial(bad_path, backend, plan, weights), luce_last_error());
        for (const auto & layer : weights.layers) TEST_ASSERT(layer.ffn_gate_bias_vl == nullptr);
        free_deepseek4_weights(weights);
        unlink(bad_path.c_str());
    }
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_image_batch_admission_before_execution(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_image_batch_admission_before_execution ...");
    ggml_context * ctx = ggml_init({1u << 20, nullptr, false});
    ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    static_cast<float *>(state->data)[0] = 123.0f;
    DeepSeek4Weights weights;
    weights.n_vocab = 129280;
    weights.n_layer = 43;
    weights.moe_hybrid = true;
    weights.layers.resize(43);
    weights.compress_ratios.resize(43);
    DeepSeek4Cache cache;
    cache.max_ctx = 32;
    cache.cur_pos = 17;
    cache.prefill_mode = PrefillAttentionMode::Sparse;
    cache.layers.resize(43);
    MoeHybridStorage hybrid;
    hybrid.layers.resize(43);
    hybrid.cold_backend_kind = MoeHybridColdBackend::Gpu;
    hybrid.cold_backend = backend;
    for (int i = 0; i < 43; ++i) {
        weights.compress_ratios[size_t(i)] = i < 2 ? 0 : i % 2 == 0 ? 4 : 128;
        auto & layer = weights.layers[size_t(i)];
        auto & layer_cache = cache.layers[size_t(i)];
        layer.ffn_gate_bias_vl = bias;
        layer.attn_compressor_ape = layer.attn_compressor_kv = layer.attn_compressor_gate = layer.attn_compressor_norm = state;
        layer.indexer_compressor_ape = layer.indexer_compressor_kv = layer.indexer_compressor_gate = layer.indexer_compressor_norm = state;
        layer_cache.raw_kv = layer_cache.comp_kv = layer_cache.index_comp_kv = state;
        layer_cache.attn_compressor.state_kv = layer_cache.attn_compressor.state_score = state;
        layer_cache.indexer_compressor.state_kv = layer_cache.indexer_compressor.state_score = state;
    }
    const luce::vision::TokenSpan span{1, 2, 5, 6};
    const luce::vision::ImageSpanView spans{&span, 1};
    std::vector<int32_t> tokens{7, 129280, 129281, 129282, 129283, 129284, 8};
    bool has_images = false;
    std::string error;
    auto validate = [&]() {
        error.clear();
        return deepseek4_validate_image_batch(weights, cache, &hybrid, tokens.data(),
            int(tokens.size()), 0, spans, has_images, error);
    };
    TEST_ASSERT(validate() && has_images);
    for (size_t position : {size_t(0), size_t(1), size_t(5), size_t(6)}) {
        const int32_t original = tokens[position];
        tokens[position] = position == 0 || position == 6 ? 129280 : 7;
        TEST_ASSERT(!validate());
        TEST_ASSERT(error.find("token IDs") != std::string::npos);
        tokens[position] = original;
    }
    tokens[2] = 129285;
    TEST_ASSERT(!validate());
    tokens[2] = 129281;
    TEST_ASSERT(!deepseek4_validate_image_batch(weights, cache, &hybrid, tokens.data(),
        5, 0, spans, has_images, error));
    TEST_ASSERT(!deepseek4_validate_image_batch(weights, cache, &hybrid, tokens.data() + 2,
        5, 2, spans, has_images, error));
    TEST_ASSERT(!deepseek4_validate_image_batch(weights, cache, &hybrid, nullptr,
        7, 0, spans, has_images, error));
    const auto check_missing_tensor = [&](ggml_tensor * & tensor) {
        ggml_tensor * saved = tensor;
        tensor = nullptr;
        TEST_ASSERT(!validate());
        tensor = saved;
        TEST_ASSERT(validate());
    };
    for (int i : {0, 2, 3, 42}) {
        auto & layer = weights.layers[size_t(i)];
        auto & layer_cache = cache.layers[size_t(i)];
        check_missing_tensor(layer.ffn_gate_bias_vl);
        check_missing_tensor(layer_cache.raw_kv);
        if (i >= 2) {
            check_missing_tensor(layer.attn_compressor_gate);
            check_missing_tensor(layer_cache.attn_compressor.state_score);
        }
        if (i >= 2 && i % 2 == 0) {
            check_missing_tensor(layer.indexer_compressor_kv);
            check_missing_tensor(layer_cache.indexer_compressor.state_kv);
        }
    }
    weights.layers[42].ffn_gate_bias_vl = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 256);
    TEST_ASSERT(!validate());
    weights.layers[42].ffn_gate_bias_vl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    TEST_ASSERT(!validate());
    weights.layers[42].ffn_gate_bias_vl = bias;
    TEST_ASSERT(validate());
    hybrid.materialized_cold_experts = false;
    TEST_ASSERT(!validate());
    hybrid.materialized_cold_experts = true;
    cache.layers.pop_back();
    TEST_ASSERT(!validate());
    TEST_ASSERT(cache.cur_pos == 17 && static_cast<float *>(state->data)[0] == 123.0f);
    const luce::vision::TokenSpan invalid_span{1, 2, 7, 6};
    TEST_ASSERT(!deepseek4_validate_image_batch(weights, cache, &hybrid, tokens.data(),
        7, 0, {&invalid_span, 1}, has_images, error));
    const int32_t text[] = {1, 2};
    TEST_ASSERT(deepseek4_validate_image_batch(weights, cache, nullptr, text, 2, 6,
        spans, has_images, error) && !has_images);
    // One GPU holding the whole model has no second expert owner to check.
    // (Dense weights here are unset, so the per-layer tensor checks still apply.)
    weights.moe_hybrid = false;
    cache.layers.resize(43);
    for (auto & layer_cache : cache.layers) {
        layer_cache.raw_kv = layer_cache.comp_kv = layer_cache.index_comp_kv = state;
        layer_cache.attn_compressor.state_kv = layer_cache.attn_compressor.state_score = state;
        layer_cache.indexer_compressor.state_kv = layer_cache.indexer_compressor.state_score = state;
    }
    TEST_ASSERT(deepseek4_validate_image_batch(weights, cache, nullptr, tokens.data(),
        int(tokens.size()), 0, spans, has_images, error) && has_images);
    // Configurable and unlimited (0) max_request_images on DeepSeek4Cache.
    {
        const size_t many_count = MAX_REQUEST_IMAGES + 2;
        std::vector<luce::vision::TokenSpan> many_spans;
        std::vector<int32_t> many_tokens;
        many_spans.reserve(many_count);
        for (size_t i = 0; i < many_count; ++i) {
            const uint64_t b = many_tokens.size();
            many_spans.push_back({b, b + 1, b + 4, b + 5});
            many_tokens.insert(many_tokens.end(), {129280, 129281, 129282, 129283, 129284});
        }
        const int saved_ctx = cache.max_ctx;
        const size_t saved_cap = cache.max_request_images;
        cache.max_ctx = int(many_tokens.size()) + 8;
        const luce::vision::ImageSpanView many_view{many_spans.data(), many_spans.size()};
        TEST_ASSERT(!deepseek4_validate_image_batch(weights, cache, nullptr, many_tokens.data(),
            int(many_tokens.size()), 0, many_view, has_images, error));
        cache.max_request_images = many_count;
        TEST_ASSERT(deepseek4_validate_image_batch(weights, cache, nullptr, many_tokens.data(),
            int(many_tokens.size()), 0, many_view, has_images, error) && has_images);
        cache.max_request_images = 0;
        TEST_ASSERT(deepseek4_validate_image_batch(weights, cache, nullptr, many_tokens.data(),
            int(many_tokens.size()), 0, many_view, has_images, error) && has_images);
        cache.max_ctx = saved_ctx;
        cache.max_request_images = saved_cap;
    }
    cache.prefill_mode = PrefillAttentionMode::Exact;
    TEST_ASSERT(!deepseek4_validate_image_batch(weights, cache, nullptr, tokens.data(),
        int(tokens.size()), 0, spans, has_images, error));
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_dspark_loader_contract_and_bounds(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_dspark_loader_contract_and_bounds ...");

    {
        const std::string path = write_dspark_loader_fixture();
        DSparkDrafter drafter;
        const bool ok = load_deepseek4_dspark_drafter(path, backend, drafter);
        TEST_ASSERT_MSG(ok, deepseek4_dspark_last_error());
        free_deepseek4_dspark_drafter(drafter);
        unlink(path.c_str());
    }

    {
        DSparkFixtureOptions opts;
        opts.wrong_main_norm_shape = true;
        const std::string path = write_dspark_loader_fixture(opts);
        DSparkDrafter drafter;
        const bool ok = load_deepseek4_dspark_drafter(path, backend, drafter);
        TEST_ASSERT(!ok);
        TEST_ASSERT_MSG(std::string(deepseek4_dspark_last_error()).find(
                            "dflash.hidden_norm.weight") != std::string::npos,
                        deepseek4_dspark_last_error());
        free_deepseek4_dspark_drafter(drafter);
        unlink(path.c_str());
    }

    {
        DSparkFixtureOptions opts;
        opts.add_unknown_tensor = true;
        const std::string path = write_dspark_loader_fixture(opts);
        DSparkDrafter drafter;
        const bool ok = load_deepseek4_dspark_drafter(path, backend, drafter);
        TEST_ASSERT(!ok);
        TEST_ASSERT_MSG(std::string(deepseek4_dspark_last_error()).find(
                            "unexpected DSpark tensor: token_embd.weight") != std::string::npos,
                        deepseek4_dspark_last_error());
        free_deepseek4_dspark_drafter(drafter);
        unlink(path.c_str());
    }

    {
        const std::string path = write_dspark_loader_fixture();
        struct stat st{};
        TEST_ASSERT(stat(path.c_str(), &st) == 0);
        TEST_ASSERT(st.st_size > 128);
        TEST_ASSERT(truncate(path.c_str(), st.st_size - 128) == 0);
        DSparkDrafter drafter;
        const bool ok = load_deepseek4_dspark_drafter(path, backend, drafter);
        TEST_ASSERT(!ok);
        TEST_ASSERT_MSG(std::string(deepseek4_dspark_last_error()).find(
                            "truncated or corrupt") != std::string::npos,
                        deepseek4_dspark_last_error());
        free_deepseek4_dspark_drafter(drafter);
        unlink(path.c_str());
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_safe_compressor_batch_tokens() {
    std::fprintf(stderr, "  test_safe_compressor_batch_tokens ...");
    DeepSeek4Weights w;
    w.compress_ratios = {0, 4, 128};
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 0, 1) == 1);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 0, 4) == 4);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 0, 5) == 4);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 1, 8) == 3);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 4, 8) == 4);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 125, 8) == 3);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 128, 8) == 4);

    w.compress_ratios = {128};
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 0, 129) == 128);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 127, 4) == 1);

    w.compress_ratios.clear();
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 17, 9) == 9);
    TEST_ASSERT(deepseek4_safe_compressor_batch_tokens(w, 17, 0) == 0);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_hybrid_prefill_chunk_tokens() {
    std::fprintf(stderr, "  test_hybrid_prefill_chunk_tokens ...");
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(2048, 0) == 2048);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(2048, 4096) == 2048);
    // Unqualified placements keep the 1K long-context guard.
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(2048, 4097) == 1024);
    // The qualified R9700 + Strix Halo placement caps long contexts at 2K.
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(
                    2048, 4097, 0, kDs4QualifiedLongContextChunk) == 2048);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(
                    8192, 18432, 0, kDs4QualifiedLongContextChunk) == 2048);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(
                    2048, 4096, 0, kDs4QualifiedLongContextChunk) == 2048);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(1024, 8192) == 1024);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(512, 8192) == 512);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(0, 8192) == 1);
    TEST_ASSERT(deepseek4_hybrid_prefill_chunk_tokens(
                    2048, 2048, 1024) == 1024);
    TEST_ASSERT(deepseek4_hybrid_prefill_step_tokens(2048, 0, 70000) == 2048);
    TEST_ASSERT(deepseek4_hybrid_prefill_step_tokens(
                    2048, 30720, 70000) == 2048);
    TEST_ASSERT(deepseek4_hybrid_prefill_step_tokens(
                    2048, 31744, 70000) == 1024);
    TEST_ASSERT(deepseek4_hybrid_prefill_step_tokens(
                    2048, 32768, 70000) == 1024);
    TEST_ASSERT(deepseek4_hybrid_prefill_step_tokens(
                    512, 65536, 57) == 57);
    TEST_ASSERT(deepseek4_hybrid_prefill_step_tokens(
                    2048, 32768, 0) == 0);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_mix_mmq_prefill_default() {
    std::fprintf(stderr, "  test_mix_mmq_prefill_default ...");
    TEST_ASSERT(deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode::Sparse, "gfx1151", nullptr) == GGML_MIXED_MMQ_ENABLED);
    TEST_ASSERT(deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode::Exact, "gfx1151", nullptr) == GGML_MIXED_MMQ_DEFAULT);
    TEST_ASSERT(deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode::Sparse, "gfx1201", nullptr) == GGML_MIXED_MMQ_DEFAULT);
    TEST_ASSERT(deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode::Sparse, "gfx1151", "0") == GGML_MIXED_MMQ_DISABLED);
    TEST_ASSERT(deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode::Exact, "gfx1151", "1") == GGML_MIXED_MMQ_ENABLED);
    TEST_ASSERT(!deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode::Exact, "gfx1151"));
    TEST_ASSERT(deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode::Dense, "gfx1151"));
    TEST_ASSERT(deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode::Sparse, "gfx1151:sramecc+:xnack-"));
    TEST_ASSERT(!deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode::Sparse, "gfx1201"));
    TEST_ASSERT(!deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode::Sparse, "gfx11510"));
    TEST_ASSERT(!deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode::Sparse, nullptr));
    std::fprintf(stderr, " OK\n");
}
static void test_dspark_park_all_releases_drafter() {
    std::fprintf(stderr, "  test_dspark_park_all_releases_drafter ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    backend.spec_draft_path_ = "/tmp/ds4-dspark-fixture.gguf";
    backend.spec_drafter_ = std::make_unique<DSparkDrafter>();
    backend.spec_enabled_ = true;
    backend.pflash_drafter_loaded_ = true;
    backend.pflash_drafter_ctx_.path = "/tmp/ds4-pflash-fixture.gguf";
    backend.pflash_drafter_ctx_.gpu = 1;

    TEST_ASSERT(backend.park(ParkTarget::All));
    TEST_ASSERT(backend.parked_);
    TEST_ASSERT(backend.spec_drafter_ == nullptr);
    TEST_ASSERT(!backend.spec_enabled_);
    TEST_ASSERT(backend.spec_drafter_parked_);
    TEST_ASSERT(!backend.pflash_drafter_loaded_);
    TEST_ASSERT(backend.pflash_drafter_ctx_.path.empty());
    TEST_ASSERT(backend.pflash_drafter_ctx_.gpu == -1);

    backend.free_drafter();
    TEST_ASSERT(backend.spec_drafter_ == nullptr);
    TEST_ASSERT(!backend.spec_enabled_);
    TEST_ASSERT(backend.spec_drafter_parked_);
    TEST_ASSERT(backend.spec_draft_path_ == "/tmp/ds4-dspark-fixture.gguf");
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_pflash_keep_ratio_contract() {
    std::fprintf(stderr, "  test_pflash_keep_ratio_contract ...");
    struct ParkProbe : DeepSeek4Backend {
        ParkProbe() : DeepSeek4Backend(DeepSeek4BackendConfig{}) {}
        int park_calls = 0;
        bool park(ParkTarget) override {
            ++park_calls;
            return false; // Stop before model loading; only validate admission.
        }
    };
    for (float ratio : {0.0f, 0.5f, 1.0f, -0.1f, 1.1f,
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        ParkProbe backend;
        ModelBackend::CompressRequest request;
        request.input_ids = {1, 2, 3};
        request.drafter_path = "/nonexistent/pflash-admission.gguf";
        request.keep_ratio = ratio;
        const bool valid = std::isfinite(ratio) && ratio >= 0.0f && ratio <= 1.0f;
        TEST_ASSERT(!backend.compress(request).ok);
        TEST_ASSERT(backend.park_calls == (valid ? 1 : 0));
    }
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_indexer_visibility_suffix() {
    std::fprintf(stderr, "  test_indexer_visibility_suffix ...");
    auto * backend = ggml_backend_cpu_init();
    TEST_ASSERT(backend != nullptr);
    if (!backend) return;
    constexpr int rows = 528, tokens = 5;
    int passed = 0;
    for (int first = 0; first < tokens; ++first) {
        auto * ctx = make_test_context(4u << 20);
        TEST_ASSERT(ctx != nullptr);
        if (!ctx) continue;
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, tokens);
        ggml_set_input(mask);
        auto * suffix = deepseek4_indexer_visibility_suffix(ctx, mask, first, tokens - first);
        TEST_ASSERT(deepseek4_indexer_visibility_suffix(ctx, nullptr, first, tokens - first) == nullptr);
        ggml_set_output(suffix);
        auto * graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, suffix);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        TEST_ASSERT(buffer != nullptr);
        if (buffer) {
            std::vector<float> values((size_t) rows * tokens);
            for (int t = 0; t < tokens; ++t) {
                for (int r = 0; r < rows; ++r) values[(size_t) t * rows + r] = (float) (t * 1000 + r);
            }
            ggml_backend_tensor_set(mask, values.data(), 0, ggml_nbytes(mask));
            bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            std::vector<float> actual((size_t) ggml_nelements(suffix));
            ggml_backend_tensor_get(suffix, actual.data(), 0, ggml_nbytes(suffix));
            const std::vector<float> expected(values.begin() + (size_t) first * rows, values.end());
            ok &= suffix->ne[0] == rows && suffix->ne[1] == tokens - first;
            ok &= ggml_is_contiguous(suffix) && actual == expected;
            passed += ok;
            if (!ok) std::fprintf(stderr, " FAIL first=%d;", first);
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    std::fprintf(stderr, " %d/%d cases passed\n", passed, tokens);
    TEST_ASSERT(passed == tokens);
}

static void test_pflash_legacy_compress_contract() {
    std::fprintf(stderr, "  test_pflash_legacy_compress_contract ...");
    struct CompressProbe : DeepSeek4Backend {
        CompressProbe() : DeepSeek4Backend(DeepSeek4BackendConfig{}) {}
        CompressRequest captured{};
        int calls = 0;
        CompressResult compress(const CompressRequest & request) override {
            ++calls;
            captured = request;
            CompressResult result;
            result.ok = true;
            result.compressed_ids = {request.input_ids.front()};
            return result;
        }
    };
    char path[] = "/tmp/ds4-compress-contract-XXXXXX";
    const int fd = mkstemp(path);
    TEST_ASSERT(fd >= 0);
    if (fd < 0) return;
    const int32_t ids[] = {11, 22, 33};
    const bool written = write(fd, ids, sizeof(ids)) == (ssize_t) sizeof(ids);
    close(fd);
    TEST_ASSERT(written);
    if (!written) { unlink(path); return; }
    for (bool skip_park : {false, true}) {
        CompressProbe backend;
        std::vector<int32_t> output;
        DaemonIO io;
        io.on_token = [&](int32_t token) { output.push_back(token); return true; };
        const std::string command = std::string("compress ") + path +
            " 0 /unused/drafter with spaces.gguf" + (skip_park ? " nopark" : "");
        TEST_ASSERT(backend.handle_compress(command, io));
        TEST_ASSERT(backend.calls == 1);
        TEST_ASSERT(backend.captured.input_ids == std::vector<int32_t>({11, 22, 33}));
        TEST_ASSERT(backend.captured.keep_ratio == 0.0f);
        TEST_ASSERT(backend.captured.drafter_path == "/unused/drafter with spaces.gguf");
        TEST_ASSERT(backend.captured.skip_park == skip_park);
        TEST_ASSERT(backend.captured.drafter_gpu == 0);
        TEST_ASSERT(backend.captured.residency_action == DraftResidencyAction::KeepLoaded);
        TEST_ASSERT(output == std::vector<int32_t>({11}));
    }
    unlink(path);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_dspark_raw_ring_rollback_after_wrap(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_dspark_raw_ring_rollback_after_wrap ...");

    DeepSeek4Weights weights;
    weights.n_layer = 1;
    weights.n_embd = 4;
    weights.n_hc = 1;
    weights.head_dim = 4;
    weights.n_swa = 8;
    weights.n_indexer_head_dim = 2;
    weights.compress_ratios = {4};

    DeepSeek4Cache cache;
    TEST_ASSERT(create_deepseek4_cache(backend, weights, 16, cache));
    if (!cache.buf || cache.layers.empty() || !cache.layers[0].raw_kv) {
        free_deepseek4_cache(cache);
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }

    auto & layer = cache.layers[0];
    write_tensor_pattern(layer.raw_kv, 11);
    const std::vector<uint8_t> original = read_tensor_bytes(layer.raw_kv);
    std::vector<uint8_t> expected = original;
    const size_t row_bytes = ggml_row_size(layer.raw_kv->type, layer.raw_kv->ne[0]);

    cache.cur_pos = 10;
    layer.n_comp = 2;
    layer.n_index_comp = 2;
    DeepSeek4SpecRollback rollback;
    deepseek4_spec_rollback_save(cache, rollback, 10, 6);
    TEST_ASSERT(rollback.raw_count == 6);

    auto overwrite_row = [&](int absolute_pos, uint8_t value) {
        const int row = absolute_pos % weights.n_swa;
        std::vector<uint8_t> bytes(row_bytes, value);
        ggml_backend_tensor_set(layer.raw_kv, bytes.data(),
                                (size_t) row * layer.raw_kv->nb[1], row_bytes);
    };
    auto expect_overwritten_row = [&](int absolute_pos, uint8_t value) {
        const int row = absolute_pos % weights.n_swa;
        std::fill(expected.begin() + (size_t) row * layer.raw_kv->nb[1],
                  expected.begin() + (size_t) row * layer.raw_kv->nb[1] + row_bytes,
                  value);
    };
    for (int t = 0; t < 6; ++t) {
        overwrite_row(10 + t, (uint8_t) (0xa0 + t));
    }

    // Commit positions 10 and 11. Their new rows stay in the ring, while the
    // rejected positions 12 and 13 must reveal the older history they replaced.
    expect_overwritten_row(10, 0xa0);
    expect_overwritten_row(11, 0xa1);
    deepseek4_spec_rollback_apply(rollback, weights, cache, 12, false);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == expected);
    TEST_ASSERT(cache.cur_pos == 12);
    TEST_ASSERT(layer.n_comp == 3);
    TEST_ASSERT(layer.n_index_comp == 3);

    // Restoring to the pre-verify position is used by replay/diagnostic paths
    // and must put every overwritten physical row back.
    deepseek4_spec_rollback_apply(rollback, weights, cache, 10, false);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == original);
    TEST_ASSERT(cache.cur_pos == 10);
    TEST_ASSERT(layer.n_comp == 2);
    TEST_ASSERT(layer.n_index_comp == 2);

    free_deepseek4_cache(cache);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_dspark_compressor_rollback(ggml_backend_t backend, int copy_mode = 0) {
    std::fprintf(stderr, "  test_dspark_compressor_rollback (%s, mode=%d) ...",
                 ggml_backend_name(backend), copy_mode);
    ggml_backend_t copy_backend = copy_mode == 0 ? nullptr : backend;
    const bool pinned = copy_mode == 2;
    ggml_context * ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    TEST_ASSERT(ctx != nullptr);
    if (!ctx) return;
    DeepSeek4Weights weights;
    weights.compress_ratios = {4, 128};
    DeepSeek4Cache cache;
    cache.layers.resize(2);
    std::vector<ggml_tensor *> tensors;
    for (int il = 0; il < 2; ++il) {
        for (auto * state : {&cache.layers[il].attn_compressor,
                            &cache.layers[il].indexer_compressor}) {
            state->state_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 3, il == 0 ? 8 : 128);
            state->state_score = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, il == 0 ? 8 : 128);
            tensors.push_back(state->state_kv);
            tensors.push_back(state->state_score);
        }
    }
    // A V4 ratio-4 layer also owns index-key rows; its counter rolls back
    // with the compressed rows.
    cache.layers[0].index_comp_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 3, 4);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    TEST_ASSERT(buffer != nullptr);
    if (!buffer) { ggml_free(ctx); return; }
    std::vector<std::vector<uint8_t>> initial;
    for (size_t ti = 0; ti < tensors.size(); ++ti) {
        write_tensor_pattern(tensors[ti], 11 + (int) ti);
        initial.push_back(read_tensor_bytes(tensors[ti]));
    }
    auto load = [&](const std::vector<std::vector<uint8_t>> & state,
                    bool async = false) {
        for (size_t ti = 0; ti < tensors.size(); ++ti) {
            if (async) {
                ggml_backend_tensor_set_async(
                    copy_backend, tensors[ti], state[ti].data(), 0, state[ti].size());
            } else {
                ggml_backend_tensor_set(
                    tensors[ti], state[ti].data(), 0, state[ti].size());
            }
        }
    };
    // Independent sequential state transition. Distinct byte patterns exercise
    // exact restoration of both F16 KV and F32 score rows without rounding.
    auto advance = [&](std::vector<std::vector<uint8_t>> & state, int pos, int count) {
        for (size_t ti = 0; ti < tensors.size(); ++ti) {
            const int ratio = ti < 4 ? 4 : 128;
            const size_t stride = tensors[ti]->nb[1];
            for (int i = 0; i < count; ++i) {
                const int slot = (pos + i) % ratio;
                const int row = ratio == 4 ? 4 + slot : slot;
                std::fill_n(state[ti].begin() + row * stride, stride,
                            (uint8_t) (160 + 8 * ti + i));
                if (ratio == 4 && slot == 3)
                    std::copy_n(state[ti].begin() + 4 * stride, 4 * stride, state[ti].begin());
            }
        }
    };
    {
        DeepSeek4SpecRollback rollback;
        for (int pos = 0; pos < 128; ++pos) {
            // Six exercises legacy staging capacity, not q6 verifier support.
            for (int q = 1; q <= 6; ++q) {
                for (int accepted = 0; accepted <= q; ++accepted) {
                    load(initial, copy_backend != nullptr);
                    deepseek4_spec_rollback_save(cache, rollback, pos, q, copy_backend, pinned);
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
                    {
                        // Mirrors device_rollback_enabled(): only an exact
                        // "0" turns device staging off.
                        const char * device_env = std::getenv("LUCE_DS4_DEVICE_ROLLBACK");
                        const bool device_off = device_env && std::strcmp(device_env, "0") == 0;
                        if (copy_backend && ggml_backend_is_cuda(copy_backend) && !device_off &&
                            pos == 0 && q == 1 && accepted == 0) {
                            TEST_ASSERT(rollback.uses_device_copy);
                        }
                    }
#endif
                    if (pinned && pos == 0 && q == 1 && accepted == 0) {
                        // Device staging takes precedence on a GPU backend
                        // that holds every rollback tensor; pinned host
                        // staging is the fallback.
                        if (rollback.uses_device_copy) {
                            // Device staging never creates the pinned buffer.
                            TEST_ASSERT(!rollback.pinned_buf);
                        } else {
                            const auto host_type = ggml_backend_dev_host_buffer_type(
                                ggml_backend_get_device(backend));
                            TEST_ASSERT(rollback.pinned_buf && rollback.pinned_base);
                            TEST_ASSERT(rollback.pinned_buf &&
                                ggml_backend_buffer_get_type(rollback.pinned_buf) == host_type);
                        }
                    }
                    auto verified = initial;
                    advance(verified, pos, q);
                    load(verified, copy_backend != nullptr);
                    // Production restores to the start and replays for q>4.
                    const int keep = q > 4 && accepted < q ? 0 : accepted;
                    const int boundary = pos + 3 - (pos & 3);
                    const bool restore_prev = boundary < pos + q && boundary >= pos + keep;
                    deepseek4_spec_rollback_apply(
                        rollback, weights, cache, pos + keep, restore_prev);
                    ggml_backend_synchronize(backend);
                    if (q > 4 && accepted < q) {
                        std::vector<std::vector<uint8_t>> restored;
                        for (auto * t : tensors) restored.push_back(read_tensor_bytes(t));
                        advance(restored, pos, accepted);
                        load(restored);
                    }
                    auto expected = initial;
                    advance(expected, pos, accepted);
                    for (size_t ti = 0; ti < tensors.size(); ++ti) {
                        if (read_tensor_bytes(tensors[ti]) != expected[ti]) {
                            std::fprintf(stderr, " pos=%d q=%d accepted=%d tensor=%zu", pos, q, accepted, ti);
                            TEST_ASSERT(false);
                            // One actionable failure, not thousands of duplicates.
                            ggml_backend_buffer_free(buffer);
                            ggml_free(ctx);
                            return;
                        }
                    }
                    TEST_ASSERT(cache.cur_pos == pos + keep);
                    TEST_ASSERT(cache.layers[0].n_comp == (pos + keep) / 4);
                    TEST_ASSERT(cache.layers[0].n_index_comp == (pos + keep) / 4);
                    TEST_ASSERT(cache.layers[1].n_comp == (pos + keep) / 128);
                }
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::fprintf(stderr, " done\n");
}

static void test_dspark_chain_graph_cache_generation(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_dspark_chain_graph_cache_generation ...");

    // The lifecycle generation is monotonic: exactly one step per note.
    const uint64_t before = dspark_drafter_generation();
    dspark_note_drafter_lifecycle();
    TEST_ASSERT(dspark_drafter_generation() == before + 1);
    dspark_note_drafter_lifecycle();
    TEST_ASSERT(dspark_drafter_generation() == before + 2);

    // The fused chain graph is reused across calls within one drafter
    // generation, rebuilt after a lifecycle bump or for a different output
    // set, and produces identical tokens either way.
    constexpr int q_len = 3;  // seed row + two candidate rows
    DSparkChainFixture fixture(backend);
    if (!fixture.ok()) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }
    const std::vector<float> normalized_hidden(
        (size_t) DSparkChainFixture::hidden * q_len, 0.0f);
    const auto run_chain = [&](std::vector<float> * confidence) {
        std::vector<int32_t> tokens;
        const bool ok = dspark_markov_correct_greedy_chain_fused(
            fixture.weights(), backend, fixture.lm_head(),
            normalized_hidden.data(), q_len, 0, tokens, confidence);
        TEST_ASSERT_MSG(ok, "fused chain graph failed");
        return tokens;
    };
    const char * kill_switch =
        std::getenv("LUCE_DSPARK_NO_CHAIN_GRAPH_CACHE");
    const bool cache_enabled = !kill_switch || !*kill_switch ||
                               std::strcmp(kill_switch, "0") == 0;

    uint64_t builds = dspark_chain_graph_build_count();
    const std::vector<int32_t> first = run_chain(nullptr);
    TEST_ASSERT_MSG(dspark_chain_graph_build_count() == builds + 1,
                    "first call must build the chain graph");
    builds = dspark_chain_graph_build_count();

    const std::vector<int32_t> second = run_chain(nullptr);
    if (cache_enabled) {
        TEST_ASSERT_MSG(dspark_chain_graph_build_count() == builds,
                        "same drafter generation must hit the cache");
    } else {
        TEST_ASSERT_MSG(dspark_chain_graph_build_count() == builds + 1,
                        "kill switch must rebuild on every call");
    }
    builds = dspark_chain_graph_build_count();

    dspark_note_drafter_lifecycle();
    const std::vector<int32_t> third = run_chain(nullptr);
    TEST_ASSERT_MSG(dspark_chain_graph_build_count() == builds + 1,
                    "a drafter lifecycle bump must miss the cache");
    builds = dspark_chain_graph_build_count();

    std::vector<float> confidence;
    const std::vector<int32_t> fourth = run_chain(&confidence);
    TEST_ASSERT_MSG(dspark_chain_graph_build_count() == builds + 1,
                    "a different output set must miss the cache");
    TEST_ASSERT(confidence.size() == (size_t) (q_len - 1));

    TEST_ASSERT(first.size() == (size_t) q_len);
    TEST_ASSERT(second == first);
    TEST_ASSERT(third == first);
    TEST_ASSERT(fourth == first);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_dspark_q5_replay_alignment_guard() {
    std::fprintf(stderr, "  test_dspark_q5_replay_alignment_guard ...");

    // Width five touches positions [base, base + 4]. Only base % 4 == 3
    // includes two ratio-4 flushes (for example positions 3 and 7).
    TEST_ASSERT(!deepseek4_verify_crosses_multiple_ratio4_boundaries(0, 5));
    TEST_ASSERT(!deepseek4_verify_crosses_multiple_ratio4_boundaries(1, 5));
    TEST_ASSERT(!deepseek4_verify_crosses_multiple_ratio4_boundaries(2, 5));
    TEST_ASSERT( deepseek4_verify_crosses_multiple_ratio4_boundaries(3, 5));
    TEST_ASSERT( deepseek4_verify_crosses_multiple_ratio4_boundaries(7, 5));

    // The normal q4 verifier can never cross two boundaries.
    for (int base = 0; base < 16; ++base) {
        TEST_ASSERT(!deepseek4_verify_crosses_multiple_ratio4_boundaries(base, 4));
    }
    TEST_ASSERT(!deepseek4_verify_crosses_multiple_ratio4_boundaries(-1, 5));
    TEST_ASSERT(!deepseek4_verify_crosses_multiple_ratio4_boundaries(3, 0));
    std::fprintf(stderr, " PASS\n");
}

static void test_snapshot_save_restore() {
    std::fprintf(stderr, "  test_snapshot_save_restore ...");

    auto adapter = make_test_adapter();
    TEST_ASSERT(init_snapshot_test_shard(adapter));
    if (adapter.shards_.empty() || !adapter.shards_[0].backend) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }

    auto & cache = adapter.shards_[0].cache;
    auto & layer = cache.layers[0];
    write_tensor_pattern(layer.raw_kv, 3);
    write_tensor_pattern(layer.comp_kv, 17);
    write_tensor_pattern(layer.index_comp_kv, 29);
    write_tensor_pattern(layer.attn_compressor.state_kv, 41);
    write_tensor_pattern(layer.attn_compressor.state_score, 53);
    write_tensor_pattern(layer.indexer_compressor.state_kv, 67);
    write_tensor_pattern(layer.indexer_compressor.state_score, 79);

    const std::vector<uint8_t> raw_before = read_tensor_bytes(layer.raw_kv);
    const std::vector<uint8_t> comp_before = read_tensor_rows(layer.comp_kv, 5);
    const std::vector<uint8_t> index_before = read_tensor_rows(layer.index_comp_kv, 3);
    const std::vector<uint8_t> attn_kv_before =
        read_tensor_bytes(layer.attn_compressor.state_kv);
    const std::vector<uint8_t> attn_score_before =
        read_tensor_bytes(layer.attn_compressor.state_score);
    const std::vector<uint8_t> index_kv_before =
        read_tensor_bytes(layer.indexer_compressor.state_kv);
    const std::vector<uint8_t> index_score_before =
        read_tensor_bytes(layer.indexer_compressor.state_score);

    layer.n_comp = 5;
    layer.n_index_comp = 3;
    cache.cur_pos = 7;
    adapter.cur_pos_ = 7;
    adapter.last_tok_ = 4242;
    adapter.hc_state_ = {1.0f, 2.0f, 3.0f, 4.0f};
    adapter.prefill_last_logits_ = {9.0f, 8.0f, 7.0f};

    TEST_ASSERT(adapter.snapshot_save(0));
    TEST_ASSERT(adapter.snapshot_used(0));
    TEST_ASSERT(adapter.snapshot_cur_pos(0) == 7);
    TEST_ASSERT(adapter.snapshots_[0].shards[0].layers[0].comp_kv->ne[1] == 5);
    TEST_ASSERT(adapter.snapshots_[0].shards[0].layers[0].index_comp_kv->ne[1] == 3);

    adapter.cur_pos_ = 0;
    adapter.last_tok_ = -1;
    adapter.hc_state_.assign(4, 0.0f);
    adapter.prefill_last_logits_.clear();
    cache.cur_pos = 0;
    layer.n_comp = 0;
    layer.n_index_comp = 0;
    ggml_backend_buffer_clear(cache.buf, 0);

    TEST_ASSERT(adapter.snapshot_restore(0));
    TEST_ASSERT(adapter.cur_pos_ == 7);
    TEST_ASSERT(adapter.last_tok_ == 4242);
    TEST_ASSERT(adapter.hc_state_.size() == 4);
    if (adapter.hc_state_.size() == 4) {
        TEST_ASSERT(adapter.hc_state_[0] == 1.0f);
        TEST_ASSERT(adapter.hc_state_[3] == 4.0f);
    }
    TEST_ASSERT(adapter.prefill_last_logits_.size() == 3);
    if (adapter.prefill_last_logits_.size() == 3) {
        TEST_ASSERT(adapter.prefill_last_logits_[0] == 9.0f);
        TEST_ASSERT(adapter.prefill_last_logits_[2] == 7.0f);
    }
    TEST_ASSERT(cache.cur_pos == 7);
    TEST_ASSERT(layer.n_comp == 5);
    TEST_ASSERT(layer.n_index_comp == 3);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == raw_before);
    TEST_ASSERT(read_tensor_rows(layer.comp_kv, 5) == comp_before);
    TEST_ASSERT(read_tensor_rows(layer.index_comp_kv, 3) == index_before);
    TEST_ASSERT(read_tensor_bytes(layer.attn_compressor.state_kv) == attn_kv_before);
    TEST_ASSERT(read_tensor_bytes(layer.attn_compressor.state_score) == attn_score_before);
    TEST_ASSERT(read_tensor_bytes(layer.indexer_compressor.state_kv) == index_kv_before);
    TEST_ASSERT(read_tensor_bytes(layer.indexer_compressor.state_score) == index_score_before);

    // A zero-row compressed prefix is represented by one physical GGML row.
    // ggml_n_dims() reports that tensor as 1D, so restore must validate its
    // row layout rather than reject it against the full 2D cache capacity.
    adapter.snapshot_free(0);
    layer.n_comp = 0;
    layer.n_index_comp = 0;
    cache.cur_pos = 1;
    adapter.cur_pos_ = 1;
    adapter.last_tok_ = 7;
    TEST_ASSERT(adapter.snapshot_save(0));
    TEST_ASSERT(adapter.snapshots_[0].shards[0].layers[0].comp_kv->ne[1] == 1);
    TEST_ASSERT(adapter.snapshots_[0].shards[0].layers[0].index_comp_kv->ne[1] == 1);
    cache.cur_pos = 0;
    TEST_ASSERT(adapter.snapshot_restore(0));
    TEST_ASSERT(cache.cur_pos == 1);
    TEST_ASSERT(layer.n_comp == 0);
    TEST_ASSERT(layer.n_index_comp == 0);

    adapter.snapshot_free(0);
    TEST_ASSERT(!adapter.snapshot_used(0));
    TEST_ASSERT(adapter.snapshots_[0].hc_state.empty());
    TEST_ASSERT(adapter.snapshots_[0].prefill_last_logits.empty());
    TEST_ASSERT(adapter.snapshots_[0].shards.size() == 1);
    TEST_ASSERT(!adapter.snapshots_[0].shards[0].ctx);
    TEST_ASSERT(!adapter.snapshot_restore(0));
    TEST_ASSERT(!adapter.snapshot_save(-1));
    TEST_ASSERT(!adapter.snapshot_save(ModelBackend::kMaxSlots));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static bool init_monolithic_snapshot_test_backend(DeepSeek4Backend & backend) {
    backend.backend_ = ggml_backend_cpu_init();
    backend.snap_backend_ = ggml_backend_cpu_init();
    if (!backend.backend_ || !backend.snap_backend_) return false;
    backend.w_.n_layer = 1;
    backend.w_.n_embd = 4;
    backend.w_.n_hc = 1;
    backend.w_.n_vocab = 3;
    backend.w_.head_dim = 4;
    backend.w_.n_swa = 8;
    backend.w_.n_indexer_head_dim = 2;
    backend.w_.compress_ratios = {4};
    return create_deepseek4_cache(backend.backend_, backend.w_, 16,
                                  backend.cache_);
}

// The prefix cache budgets captures before they exist, so the estimate must
// equal what snapshot_save() retains: the snapshot buffer plus the host
// copies kept beside it.
// Two shards, each owning one of two layers. Like the real split, every
// shard's cache spans both layers but only its own layer gains rows.
static bool init_two_shard_split(DeepSeek4LayerSplitAdapter & adapter) {
    adapter.shards_.resize(2);
    for (int i = 0; i < 2; ++i) {
        auto & shard = adapter.shards_[(size_t) i];
        shard.backend = ggml_backend_cpu_init();
        if (!shard.backend) return false;
        shard.layer_begin = i;
        shard.layer_end = i + 1;
        // Rows wide enough that a miscounted row outweighs tensor alignment.
        shard.weights.n_layer = 2;
        shard.weights.n_embd = 64;
        shard.weights.n_hc = 1;
        shard.weights.head_dim = 64;
        shard.weights.n_swa = 8;
        shard.weights.n_indexer_head_dim = 32;
        shard.weights.compress_ratios = {4, 4};
        if (!create_deepseek4_cache(shard.backend, shard.weights, 64, shard.cache)) {
            return false;
        }
    }
    return true;
}

// A snapshot that a deeper one extends keeps the state of its own position
// and restores with the deeper one's compressed and index rows.
static void test_state_only_snapshot_restores_with_deeper_rows() {
    std::fprintf(stderr, "  test_state_only_snapshot_restores_with_deeper_rows ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    TEST_ASSERT(init_monolithic_snapshot_test_backend(backend));
    if (!backend.cache_.buf || backend.cache_.layers.empty()) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }
    auto & cache = backend.cache_;
    auto & layer = cache.layers[0];
    write_tensor_pattern(layer.raw_kv, 3);
    write_tensor_pattern(layer.comp_kv, 17);
    write_tensor_pattern(layer.index_comp_kv, 29);
    write_tensor_pattern(layer.attn_compressor.state_kv, 41);
    write_tensor_pattern(layer.attn_compressor.state_score, 53);
    write_tensor_pattern(layer.indexer_compressor.state_kv, 67);
    write_tensor_pattern(layer.indexer_compressor.state_score, 79);
    const auto raw_at_turn = read_tensor_bytes(layer.raw_kv);
    const auto attn_kv_at_turn = read_tensor_bytes(layer.attn_compressor.state_kv);
    const auto index_score_at_turn = read_tensor_bytes(layer.indexer_compressor.state_score);
    const auto comp_rows = read_tensor_rows(layer.comp_kv, 2);
    const auto index_rows = read_tensor_rows(layer.index_comp_kv, 2);

    // The turn at 8 positions.
    cache.cur_pos = 8;
    layer.n_comp = 2;
    layer.n_index_comp = 2;
    backend.last_logits_ = {1.0f, 4.0f, 2.0f};
    backend.last_logits_pos_ = 8;
    backend.spec_feat_window_.clear();
    TEST_ASSERT(backend.snapshot_save(0));
    // The same prompt at 16: the same leading rows, the state of position 16.
    write_tensor_pattern(layer.raw_kv, 101);
    write_tensor_pattern(layer.attn_compressor.state_kv, 103);
    write_tensor_pattern(layer.indexer_compressor.state_score, 107);
    cache.cur_pos = 16;
    layer.n_comp = 4;
    layer.n_index_comp = 4;
    backend.last_logits_ = {7.0f, 7.0f, 7.0f};
    backend.last_logits_pos_ = 16;
    TEST_ASSERT(backend.snapshot_save(1));

    const size_t whole = ggml_backend_buffer_get_size(backend.snapshots_[0].buf);
    TEST_ASSERT(!backend.snapshot_state_only(0));
    TEST_ASSERT(backend.snapshot_drop_kv(0));
    TEST_ASSERT(backend.snapshot_state_only(0) && !backend.snapshot_state_only(1));
    TEST_ASSERT(backend.snapshot_used(0) && backend.snapshot_cur_pos(0) == 8);
    TEST_ASSERT(backend.snapshots_[0].layers[0].comp_kv->ne[1] == 1);
    TEST_ASSERT(backend.snapshots_[0].layers[0].n_comp == 2);
    const auto & aux = backend.snapshot_aux_[0];
    const size_t retained = ggml_backend_buffer_get_size(backend.snapshots_[0].buf) +
        (aux.last_logits.size() + aux.spec_feat_window.size()) * sizeof(float);
    // (The two rows of this tiny cache round to the same aligned size as one.)
    TEST_ASSERT(ggml_backend_buffer_get_size(backend.snapshots_[0].buf) <= whole);
    TEST_ASSERT(backend.snapshot_state_bytes_estimate(8) == retained);
    TEST_ASSERT(backend.snapshot_state_bytes_estimate(16) == retained);
    // Not a whole state: nothing writes it to disk, and it has no rows to
    // drop twice.
    TEST_ASSERT(backend.snapshot_ref(0).pooled && !backend.snapshot_ref(1).pooled);
    TEST_ASSERT(!backend.snapshot_drop_kv(0));

    const auto clear = [&]() {
        ggml_backend_buffer_clear(cache.buf, 0);
        cache.cur_pos = 0;
        layer.n_comp = 0;
        layer.n_index_comp = 0;
        backend.last_logits_.clear();
        backend.last_logits_pos_ = -1;
    };
    clear();
    // Alone or with itself it has no rows.
    TEST_ASSERT(!backend.snapshot_restore(0));
    TEST_ASSERT(!backend.snapshot_restore(0, 0));
    TEST_ASSERT(cache.cur_pos == 0);
    TEST_ASSERT(backend.snapshot_restore(0, 1));
    TEST_ASSERT(cache.cur_pos == 8 && layer.n_comp == 2 && layer.n_index_comp == 2);
    TEST_ASSERT(backend.last_logits_ == std::vector<float>({1.0f, 4.0f, 2.0f}));
    TEST_ASSERT(backend.last_logits_pos_ == 8);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == raw_at_turn);
    TEST_ASSERT(read_tensor_bytes(layer.attn_compressor.state_kv) == attn_kv_at_turn);
    TEST_ASSERT(read_tensor_bytes(layer.indexer_compressor.state_score) == index_score_at_turn);
    TEST_ASSERT(read_tensor_rows(layer.comp_kv, 2) == comp_rows);
    TEST_ASSERT(read_tensor_rows(layer.index_comp_kv, 2) == index_rows);
    // Only the turn's rows are written.
    const auto third = read_tensor_rows(layer.comp_kv, 3);
    TEST_ASSERT(std::all_of(third.begin() + (ptrdiff_t) comp_rows.size(), third.end(),
                            [](uint8_t b) { return b == 0; }));

    // A snapshot that is not deeper cannot give the rows; a whole snapshot
    // ignores the one named.
    cache.cur_pos = 4;
    layer.n_comp = 1;
    layer.n_index_comp = 1;
    backend.last_logits_ = {1.0f, 1.0f, 1.0f};
    backend.last_logits_pos_ = 4;
    TEST_ASSERT(backend.snapshot_save(2));
    TEST_ASSERT(!backend.snapshot_restore(0, 2));
    TEST_ASSERT(backend.snapshot_restore(1, 2));
    TEST_ASSERT(cache.cur_pos == 16 && layer.n_comp == 4);

    backend.cfg_.paged_attention = true;
    TEST_ASSERT(backend.snapshot_state_bytes_estimate(8) == 0);
    TEST_ASSERT(!backend.snapshot_drop_kv(1));
    backend.cfg_.paged_attention = false;
    for (int slot = 0; slot < 3; ++slot) backend.snapshot_free(slot);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_snapshot_bytes_estimate_matches_saved_snapshot() {
    std::fprintf(stderr, "  test_snapshot_bytes_estimate_matches_saved_snapshot ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    TEST_ASSERT(init_monolithic_snapshot_test_backend(backend));
    if (!backend.cache_.buf || backend.cache_.layers.empty()) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }
    for (const int tokens : {4, 7, 16}) {
        backend.cache_.cur_pos = tokens;
        backend.cache_.layers[0].n_comp = tokens / 4;
        backend.cache_.layers[0].n_index_comp = tokens / 4;
        backend.last_logits_ = {1.0f, 4.0f, 2.0f};
        backend.last_logits_pos_ = tokens;
        backend.spec_feat_window_.clear();
        TEST_ASSERT(backend.snapshot_save(0));
        const auto & aux = backend.snapshot_aux_[0];
        const size_t retained =
            ggml_backend_buffer_get_size(backend.snapshots_[0].buf) +
            (aux.last_logits.size() + aux.spec_feat_window.size()) * sizeof(float);
        TEST_ASSERT(backend.snapshot_bytes_estimate(tokens) == retained);
        backend.snapshot_free(0);
    }
    // The cache capacity bounds the compressed rows.
    TEST_ASSERT(backend.snapshot_bytes_estimate(1 << 30) ==
                backend.snapshot_bytes_estimate(16));
    TEST_ASSERT(backend.snapshot_bytes_estimate(0) == 0);
    backend.cfg_.paged_attention = true;
    TEST_ASSERT(backend.snapshot_bytes_estimate(16) == 0);
    backend.cfg_.paged_attention = false;

    auto adapter = make_test_adapter();
    TEST_ASSERT(init_snapshot_test_shard(adapter));
    if (!adapter.shards_.empty() && adapter.shards_[0].cache.buf) {
        auto & cache = adapter.shards_[0].cache;
        adapter.shards_[0].weights.n_vocab = 3;
        adapter.hc_state_ = {1.0f, 2.0f, 3.0f, 4.0f};
        adapter.prefill_last_logits_ = {9.0f, 8.0f, 7.0f};
        adapter.last_tok_ = 4242;
        size_t at_twelve = 0;
        for (const int tokens : {4, 12}) {
            cache.cur_pos = tokens;
            cache.layers[0].n_comp = tokens / 4;
            cache.layers[0].n_index_comp = tokens / 4;
            adapter.cur_pos_ = tokens;
            TEST_ASSERT(adapter.snapshot_save(0));
            const auto & snap = adapter.snapshots_[0];
            const size_t retained = ggml_backend_buffer_get_size(snap.buf) +
                (snap.hc_state.size() + snap.prefill_last_logits.size()) *
                    sizeof(float);
            TEST_ASSERT(adapter.snapshot_bytes_estimate(tokens) == retained);
            at_twelve = retained;
            adapter.snapshot_free(0);
        }
        // At startup no logits exist yet; the estimate assumes a vocabulary row.
        adapter.prefill_last_logits_.clear();
        TEST_ASSERT(adapter.snapshot_bytes_estimate(12) == at_twelve);
        // A mixed split keeps part of each snapshot in another process.
        adapter.remote_target_shard_.active_ = true;
        TEST_ASSERT(adapter.snapshot_bytes_estimate(12) == 0);
        adapter.remote_target_shard_.active_ = false;
    }

    // A real split: each shard advances only its own layer's rows.
    auto split = make_test_adapter();
    TEST_ASSERT(init_two_shard_split(split));
    if (split.shards_.size() == 2 && split.shards_[1].cache.buf) {
        split.hc_state_ = {1.0f, 2.0f, 3.0f, 4.0f};
        split.prefill_last_logits_ = {9.0f, 8.0f, 7.0f};
        split.last_tok_ = 7;
        for (const int tokens : {16, 48}) {
            for (int i = 0; i < 2; ++i) {
                auto & cache = split.shards_[(size_t) i].cache;
                cache.cur_pos = tokens;
                for (int il = 0; il < 2; ++il) {
                    const int rows = il == i ? tokens / 4 : 0;
                    cache.layers[(size_t) il].n_comp = rows;
                    cache.layers[(size_t) il].n_index_comp = rows;
                }
            }
            split.cur_pos_ = tokens;
            TEST_ASSERT(split.snapshot_save(0));
            const auto & snap = split.snapshots_[0];
            const size_t retained = ggml_backend_buffer_get_size(snap.buf) +
                (snap.hc_state.size() + snap.prefill_last_logits.size()) *
                    sizeof(float);
            TEST_ASSERT(split.snapshot_bytes_estimate(tokens) == retained);
            split.snapshot_free(0);
        }
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// K/V and recurrent-state bytes of a cache's layers, computed from the
// tensors so the report's buckets are checked independently.
template <typename Layers>
static void deepseek4_cache_buckets(const Layers & layers, const ggml_tensor * hc,
                                    uint64_t & kv, uint64_t & recurrent) {
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };
    recurrent += bytes(hc);
    for (const auto & layer : layers) {
        kv += bytes(layer.raw_kv) + bytes(layer.comp_kv) + bytes(layer.index_comp_kv);
        recurrent += bytes(layer.attn_compressor.state_kv) +
                     bytes(layer.attn_compressor.state_score) +
                     bytes(layer.indexer_compressor.state_kv) +
                     bytes(layer.indexer_compressor.state_score);
    }
}

// /props adds up the live cache and each snapshot from the real buffers.
static void test_memory_report_matches_buffers() {
    std::fprintf(stderr, "  test_memory_report_matches_buffers ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    TEST_ASSERT(init_monolithic_snapshot_test_backend(backend));
    if (!backend.cache_.buf || backend.cache_.layers.empty()) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }
    backend.cache_.cur_pos = 8;
    backend.cache_.layers[0].n_comp = 2;
    backend.cache_.layers[0].n_index_comp = 2;
    backend.last_logits_ = {1.0f, 4.0f, 2.0f};
    backend.last_logits_pos_ = 8;
    backend.spec_feat_window_ = {9.0f, 8.0f};
    backend.live_tokens_ = {1, 2, 3, 4, 5, 6, 7, 8};
    backend.live_tokens_valid_ = true;
    TEST_ASSERT(backend.snapshot_save(2));

    const auto report = backend.memory_report();
    TEST_ASSERT(report.available);
    TEST_ASSERT(report.cache.capacity_tokens == backend.cache_.max_ctx);
    TEST_ASSERT(report.cache.live_tokens == 8);
    uint64_t kv = 0, recurrent = 0;
    deepseek4_cache_buckets(backend.cache_.layers, backend.cache_.hc_state, kv, recurrent);
    TEST_ASSERT(kv > 0 && recurrent > 0);
    TEST_ASSERT(report.cache.kv_bytes == kv);
    TEST_ASSERT(report.cache.recurrent_bytes == recurrent);
    TEST_ASSERT(kv + recurrent + report.cache.other_bytes ==
                ggml_backend_buffer_get_size(backend.cache_.buf));
    TEST_ASSERT(report.cache.host_state_bytes ==
                (backend.last_logits_.capacity() +
                 backend.spec_feat_window_.capacity()) * sizeof(float));
    TEST_ASSERT(report.snapshots.size() == 1);
    const auto & aux = backend.snapshot_aux_[2];
    TEST_ASSERT(report.snapshots[0].slot == 2);
    TEST_ASSERT(report.snapshots[0].tokens == 8);
    TEST_ASSERT(report.snapshots[0].host);
    TEST_ASSERT(report.snapshots[0].bytes ==
                ggml_backend_buffer_get_size(backend.snapshots_[2].buf));
    TEST_ASSERT(report.snapshots[0].host_copy_bytes ==
                (aux.last_logits.capacity() + aux.spec_feat_window.capacity()) *
                    sizeof(float) +
                    aux.tokens.capacity() * sizeof(int32_t));
    // Parked backend (cache_.buf == nullptr) still reports preserved host snapshots.
    ggml_backend_buffer_t saved_buf = backend.cache_.buf;
    backend.cache_.buf = nullptr;
    const auto parked_report = backend.memory_report();
    TEST_ASSERT(!parked_report.available);
    TEST_ASSERT(parked_report.snapshots.size() == 1);
    TEST_ASSERT(parked_report.snapshots[0].slot == 2);
    backend.cache_.buf = saved_buf;

    backend.snapshot_free(2);
    TEST_ASSERT(backend.memory_report().snapshots.empty());

    // A trimmed vector keeps its allocation; the report counts what is held.
    backend.spec_feat_window_.reserve(256);
    backend.spec_feat_window_.resize(2);
    TEST_ASSERT(backend.memory_report().cache.host_state_bytes ==
                (backend.last_logits_.capacity() + 256) * sizeof(float));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// Paged serving keeps its KV in paged_cache_; with vision, each image slot
// also owns a single-request staging cache. The report counts all of them.
static void test_v41_index_selection_store_bounded_to_pass_span() {
    std::fprintf(stderr, "  test_v41_index_selection_store_bounded_to_pass_span ...");

    DeepSeek4Weights w;
    w.n_layer = 40;
    w.n_embd = 5120;
    w.n_hc = 4;
    w.head_dim = 512;
    w.n_swa = 128;
    w.n_indexer_head_dim = 128;
    w.n_indexer_top_k = 512;
    w.candidate_source_layer = 20;
    w.candidate_topk_blocks = 2048;
    w.compress_ratios.assign(40, 1);
    w.compress_ratios[0] = 0;
    w.compress_ratios[1] = 0;
    for (int il = 2; il < 20; ++il) w.compress_ratios[(size_t) il] = 2;

    // V4 (no shared top-k selection): store is not allocated.
    w.shared_index_topk = false;
    TEST_ASSERT(deepseek4_index_selection_store_columns(w, 204800) == 0);
    TEST_ASSERT(deepseek4_index_selection_store_bytes(w, 204800) == 0);
    const uint64_t v4_cache_bytes = deepseek4_estimate_cache_bytes(w, 204800);

    // V4.1 (shared top-k selection): bounded to pass span + SWA tail, floored to
    // DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS for small contexts.
    w.shared_index_topk = true;
    TEST_ASSERT(deepseek4_index_selection_store_columns(w, 4096) == DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
    const int expected_span = DS4_LAYER_MAJOR_PROMPT_SPAN + w.n_swa;
    TEST_ASSERT(deepseek4_index_selection_store_columns(w, 204800) == expected_span);
    TEST_ASSERT(deepseek4_index_selection_store_columns(w, 262144) == expected_span);

    const uint64_t expected_store_bytes =
        (uint64_t)(512 + 2048) * (uint64_t)expected_span * sizeof(int32_t);
    TEST_ASSERT(deepseek4_index_selection_store_bytes(w, 204800) == expected_store_bytes);
    TEST_ASSERT(deepseek4_index_selection_store_bytes(w, 262144) == expected_store_bytes);
    TEST_ASSERT(deepseek4_estimate_cache_bytes(w, 204800) == v4_cache_bytes + expected_store_bytes);

    // Without candidate pre-selection, only top_k rows are reserved.
    w.candidate_source_layer = -1;
    TEST_ASSERT(deepseek4_index_selection_store_bytes(w, 204800) ==
                (uint64_t)512 * (uint64_t)expected_span * sizeof(int32_t));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_primary_kv_plan_counts_paged_and_staging_caches() {
    std::fprintf(stderr, "  test_primary_kv_plan_counts_paged_and_staging_caches ...");

    // DeepSeek V4.1 Flash geometry (4 kv sources, 8 index sources, shared top-k).
    DeepSeek4Weights w;
    w.n_layer = 40;
    w.n_embd = 5120;
    w.n_hc = 4;
    w.head_dim = 512;
    w.n_swa = 128;
    w.n_indexer_head_dim = 128;
    w.n_indexer_top_k = 512;
    w.candidate_source_layer = 20;
    w.candidate_topk_blocks = 2048;
    w.shared_index_topk = true;
    w.compress_ratios.assign(40, 1);
    w.compress_ratios[0] = 0;
    w.compress_ratios[1] = 0;
    for (int il = 2; il < 20; ++il) w.compress_ratios[(size_t) il] = 2;
    w.kv_src.assign(40, -1);
    w.kv_source_flags.assign(40, 0);
    for (int il : {2, 8, 14, 20}) w.kv_source_flags[(size_t) il] = 1;
    for (int il = 2; il < 8; ++il) w.kv_src[(size_t) il] = 2;
    for (int il = 8; il < 14; ++il) w.kv_src[(size_t) il] = 8;
    for (int il = 14; il < 20; ++il) w.kv_src[(size_t) il] = 14;
    for (int il = 20; il < 40; ++il) w.kv_src[(size_t) il] = 20;
    w.idx_src.assign(40, -1);
    w.index_source_flags.assign(40, 0);
    for (int il : {2, 8, 14, 20, 24, 28, 32, 36}) w.index_source_flags[(size_t) il] = 1;
    for (int il = 2; il < 8; ++il) w.idx_src[(size_t) il] = 2;
    for (int il = 8; il < 14; ++il) w.idx_src[(size_t) il] = 8;
    for (int il = 14; il < 20; ++il) w.idx_src[(size_t) il] = 14;
    for (int il = 20; il < 24; ++il) w.idx_src[(size_t) il] = 20;
    for (int il = 24; il < 28; ++il) w.idx_src[(size_t) il] = 24;
    for (int il = 28; il < 32; ++il) w.idx_src[(size_t) il] = 28;
    for (int il = 32; il < 36; ++il) w.idx_src[(size_t) il] = 32;
    for (int il = 36; il < 40; ++il) w.idx_src[(size_t) il] = 36;

    const int ctx = 204800;
    const uint64_t one_cache = deepseek4_estimate_cache_bytes(w, ctx);

    // Non-paged C=1: single cache (including bounded index selection store).
    DeepSeek4PrimaryKvPlan c1_plan;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w, ctx, false, 1, 0, false, PrefillAttentionMode::Dense, c1_plan));
    TEST_ASSERT(c1_plan.required_bytes == one_cache);
    TEST_ASSERT(c1_plan.optional_staging_bytes == 0);

    // Reference paged pool bytes for 4 slots, 204,800 pool tokens.
    uint32_t blocks = 0;
    DeepSeek4PagedCachePlan paged_plan;
    TEST_ASSERT(plan_deepseek4_paged_pool_blocks((uint32_t)ctx, 4, (uint64_t)ctx, blocks));
    TEST_ASSERT(plan_deepseek4_paged_cache(
        (uint32_t)w.head_dim, (uint32_t)w.n_indexer_head_dim, 4, (uint32_t)ctx,
        blocks, deepseek4_layer_geometries(w), paged_plan));

    // Paged Vision C=4: paged pool + 4 staging caches are mandatory.
    DeepSeek4PrimaryKvPlan vision_c4;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w, ctx, true, 4, (uint64_t)ctx, true, PrefillAttentionMode::Sparse, vision_c4));
    TEST_ASSERT(vision_c4.required_bytes == paged_plan.total_persistent_bytes + 4 * one_cache);
    TEST_ASSERT(vision_c4.optional_staging_bytes == 0);

    // On a 32 GiB R9700 (31.86 GiB usable), 192 GB Vision C=4 @ 204,800 keeps
    // the full 12,000 MiB hot-expert cap with 1.50 GiB headroom and 2.00 GiB vision scratch.
    constexpr uint64_t MiB = 1024ULL * 1024;
    const uint64_t r9700_budget = luce::vision::remaining_expert_budget(
        32624ULL * MiB, 9500ULL * MiB, vision_c4.required_bytes,
        256ULL * MiB, 1536ULL * MiB, 2048ULL * MiB);
    TEST_ASSERT(r9700_budget >= 12000ULL * MiB);
    // Larger concurrency must shrink the remaining expert budget proportionally.
    DeepSeek4PrimaryKvPlan vision_c8;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w, ctx, true, 8, (uint64_t)ctx, true, PrefillAttentionMode::Sparse, vision_c8));
    TEST_ASSERT(vision_c8.required_bytes > vision_c4.required_bytes);
    const uint64_t r9700_budget_c8 = luce::vision::remaining_expert_budget(
        32624ULL * MiB, 9500ULL * MiB, vision_c8.required_bytes,
        256ULL * MiB, 1536ULL * MiB, 2048ULL * MiB);
    TEST_ASSERT(r9700_budget_c8 < r9700_budget);

    // Paged Sparse Text C=4 (no vision): staging caches are optional optimization.
    DeepSeek4PrimaryKvPlan sparse_c4;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w, ctx, true, 4, (uint64_t)ctx, false, PrefillAttentionMode::Sparse, sparse_c4));
    TEST_ASSERT(sparse_c4.required_bytes == paged_plan.total_persistent_bytes);
    TEST_ASSERT(sparse_c4.optional_staging_bytes == 4 * one_cache);

    // Sequential chunked text staging (hybrid or V4.1 staggered pre-mix, no vision)
    // shares a single staging cache across all slots.
    DeepSeek4PrimaryKvPlan sparse_hybrid_c8;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w, ctx, true, 8, (uint64_t)ctx, false, PrefillAttentionMode::Sparse,
        sparse_hybrid_c8, /*assume_moe_hybrid=*/true));
    TEST_ASSERT(sparse_hybrid_c8.optional_staging_bytes == one_cache);
    DeepSeek4Weights w_v41 = w;
    w_v41.hc_staggered_pre = true;
    DeepSeek4PrimaryKvPlan sparse_v41_c8;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w_v41, ctx, true, 8, (uint64_t)ctx, false, PrefillAttentionMode::Sparse,
        sparse_v41_c8));
    TEST_ASSERT(sparse_v41_c8.optional_staging_bytes == one_cache);
    // Vision still reserves per-slot staging caches even on V4.1 / hybrid.
    DeepSeek4PrimaryKvPlan vision_v41_c4;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w_v41, ctx, true, 4, (uint64_t)ctx, true, PrefillAttentionMode::Sparse,
        vision_v41_c4, /*assume_moe_hybrid=*/true));
    TEST_ASSERT(vision_v41_c4.required_bytes == paged_plan.total_persistent_bytes + 4 * one_cache);

    // Paged Exact Text C=4 (no vision): no staging caches.
    DeepSeek4PrimaryKvPlan exact_c4;
    TEST_ASSERT(deepseek4_plan_primary_kv_bytes(
        w, ctx, true, 4, (uint64_t)ctx, false, PrefillAttentionMode::Exact, exact_c4));
    TEST_ASSERT(exact_c4.required_bytes == paged_plan.total_persistent_bytes);
    TEST_ASSERT(exact_c4.optional_staging_bytes == 0);

    // Invalid inputs fail cleanly.
    DeepSeek4PrimaryKvPlan bad;
    TEST_ASSERT(!deepseek4_plan_primary_kv_bytes(w, 0, false, 1, 0, false, PrefillAttentionMode::Dense, bad));
    TEST_ASSERT(!deepseek4_plan_primary_kv_bytes(w, ctx, true, 0, (uint64_t)ctx, true, PrefillAttentionMode::Sparse, bad));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_memory_report_counts_paged_and_staging_caches() {
    std::fprintf(stderr, "  test_memory_report_counts_paged_and_staging_caches ...");

    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;
    DeepSeek4BackendConfig cfg;
    cfg.paged_attention = true;
    DeepSeek4Backend backend(cfg);
    // Text-only paged serving leaves cache_ unallocated.
    TEST_ASSERT(!backend.memory_report().available);

    DeepSeek4Weights paged_weights;
    paged_weights.n_layer = 3;
    paged_weights.head_dim = 16;
    paged_weights.n_indexer_head_dim = 8;
    paged_weights.compress_ratios = {0, 4, 128};
    TEST_ASSERT(create_deepseek4_paged_cache(cpu, paged_weights, 2, 257, 5,
                                             backend.paged_cache_));
    auto report = backend.memory_report();
    TEST_ASSERT(report.available);
    TEST_ASSERT(report.cache.live_tokens == -1);
    TEST_ASSERT(report.cache.capacity_tokens == backend.paged_cache_.plan.max_ctx);
    uint64_t kv = 0, recurrent = 0;
    deepseek4_cache_buckets(backend.paged_cache_.layers, nullptr, kv, recurrent);
    TEST_ASSERT(kv > 0);
    TEST_ASSERT(report.cache.kv_bytes == kv);
    TEST_ASSERT(report.cache.recurrent_bytes == recurrent);
    const uint64_t paged_bytes = ggml_backend_buffer_get_size(backend.paged_cache_.buf);
    TEST_ASSERT(kv + recurrent + report.cache.other_bytes == paged_bytes);

    DeepSeek4Weights staging_weights;
    staging_weights.n_layer = 1;
    staging_weights.n_embd = 4;
    staging_weights.n_hc = 1;
    staging_weights.head_dim = 4;
    staging_weights.n_swa = 8;
    staging_weights.n_indexer_head_dim = 2;
    staging_weights.compress_ratios = {4};
    auto staging = std::make_unique<DeepSeek4Cache>();
    TEST_ASSERT(create_deepseek4_cache(cpu, staging_weights, 16, *staging));
    const uint64_t staging_bytes =
        staging->buf ? ggml_backend_buffer_get_size(staging->buf) : 0;
    deepseek4_cache_buckets(staging->layers, staging->hc_state, kv, recurrent);
    backend.image_staging_caches_.push_back(std::move(staging));
    report = backend.memory_report();
    TEST_ASSERT(report.cache.kv_bytes == kv);
    TEST_ASSERT(report.cache.recurrent_bytes == recurrent);
    TEST_ASSERT(kv + recurrent + report.cache.other_bytes ==
                paged_bytes + staging_bytes);

    backend.shutdown();
    ggml_backend_free(cpu);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_memory_report_counts_concurrent_checkpoints() {
    std::fprintf(stderr, "  test_memory_report_counts_concurrent_checkpoints ...");

    constexpr int ctx = 256;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);
    if (!cpu) return;

    DeepSeek4BackendConfig cfg;
    cfg.paged_attention = true;
    DeepSeek4Backend backend(cfg);
    backend.backend_ = cpu;
    backend.snap_backend_ = ggml_backend_cpu_init();
    backend.text_staging_ = true;
    backend.w_.n_layer = 1;
    backend.w_.n_embd = 4;
    backend.w_.n_hc = 1;
    backend.w_.n_vocab = 3;
    backend.w_.head_dim = 4;
    backend.w_.n_indexer_head_dim = 2;
    backend.w_.compress_ratios = {4};
    backend.image_staging_caches_.push_back(std::make_unique<DeepSeek4Cache>());
    if (!backend.snap_backend_ ||
        !create_deepseek4_paged_cache(cpu, backend.w_, 2, ctx, 5, backend.paged_cache_) ||
        !create_deepseek4_cache(cpu, backend.w_, ctx, backend.cache_) ||
        !create_deepseek4_cache(cpu, backend.w_, ctx, *backend.image_staging_caches_[0])) {
        TEST_ASSERT_MSG(false, "concurrent checkpoint memory test caches failed");
        backend.shutdown();
        return;
    }

    auto pool = std::make_unique<PagedKvPool>(5, 2, 128);
    backend.batch_engine_ = std::make_unique<DeepSeek4BatchEngine>(backend, *pool, ctx, 4);
    DeepSeek4BatchEngine & engine = *backend.batch_engine_;

    // Empty engine reports no snapshots.
    TEST_ASSERT(backend.memory_report().snapshots.empty());

    // Capture a real checkpoint at cut=64 via the batch engine.
    std::vector<int32_t> prompt(80);
    std::iota(prompt.begin(), prompt.end(), 1);
    PrefixStorePlan plan;
    plan.restore_points = {30, 64};
    plan.capture = {2, {3, 64}};
    auto admitted = engine.admit_with_prefix(10, prompt, SamplerCfg{}, plan);
    TEST_ASSERT(admitted.status == BatchEngine::AdmitResult::Status::admitted);
    auto * pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(pending != nullptr);
    if (pending) {
        DeepSeek4Cache & sc = *pending->staged.staging;
        write_tensor_pattern(sc.layers[0].raw_kv, 13);
        write_tensor_pattern(sc.layers[0].comp_kv, 31);
        write_tensor_pattern(sc.hc_state, 47);
        sc.cur_pos = pending->staged.done = 64;
        sc.layers[0].n_comp = sc.layers[0].n_index_comp = 16;
        engine.save_capture(*pending);

        const int cp_slot = static_cast<int>(plan.capture.checkpoint.id - 1);
        const auto & snap = backend.snapshots_[static_cast<size_t>(cp_slot)];
        const auto & aux = backend.snapshot_aux_[static_cast<size_t>(cp_slot)];
        const uint64_t want_bytes =
            static_cast<uint64_t>(ggml_backend_buffer_get_size(snap.buf));
        const uint64_t want_host_copy =
            static_cast<uint64_t>(aux.tokens.capacity() * sizeof(int32_t));

        const auto report = backend.memory_report();
        TEST_ASSERT(report.available);
        TEST_ASSERT(report.cache.live_tokens == -1);
        TEST_ASSERT(report.snapshots.size() == 1);
        if (report.snapshots.size() == 1) {
            TEST_ASSERT(report.snapshots[0].slot == cp_slot);
            TEST_ASSERT(report.snapshots[0].tokens == 64);
            TEST_ASSERT(report.snapshots[0].host);
            TEST_ASSERT(report.snapshots[0].bytes == want_bytes);
            TEST_ASSERT(report.snapshots[0].host_copy_bytes == want_host_copy);
        }
        engine.retire(admitted.slot);
        engine.discard_prefix_store(plan.capture.checkpoint);
        TEST_ASSERT(backend.memory_report().snapshots.empty());
    }

    backend.batch_engine_.reset();
    backend.shutdown();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_monolithic_snapshot_preserves_decode_state() {
    std::fprintf(stderr,
                 "  test_monolithic_snapshot_preserves_decode_state ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    TEST_ASSERT(init_monolithic_snapshot_test_backend(backend));
    if (!backend.cache_.buf || backend.cache_.layers.empty()) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }

    auto & layer = backend.cache_.layers[0];
    write_tensor_pattern(layer.raw_kv, 13);
    write_tensor_pattern(layer.comp_kv, 31);
    write_tensor_pattern(layer.index_comp_kv, 47);
    write_tensor_pattern(layer.attn_compressor.state_kv, 59);
    write_tensor_pattern(layer.attn_compressor.state_score, 71);
    write_tensor_pattern(layer.indexer_compressor.state_kv, 83);
    write_tensor_pattern(layer.indexer_compressor.state_score, 97);
    write_tensor_pattern(backend.cache_.hc_state, 109);

    layer.n_comp = 5;
    layer.n_index_comp = 3;
    backend.cache_.cur_pos = 7;
    backend.last_logits_ = {1.0f, 4.0f, 2.0f};
    backend.last_logits_pos_ = 7;
    backend.spec_feat_window_ = {9.0f, 8.0f, 7.0f, 6.0f};

    const auto raw_before = read_tensor_bytes(layer.raw_kv);
    const auto comp_before = read_tensor_rows(layer.comp_kv, layer.n_comp);
    const auto index_before =
        read_tensor_rows(layer.index_comp_kv, layer.n_index_comp);
    const auto hc_before = read_tensor_bytes(backend.cache_.hc_state);

    TEST_ASSERT(backend.snapshot_save(0));
    TEST_ASSERT(backend.snapshot_used(0));
    TEST_ASSERT(backend.snapshot_cur_pos(0) == 7);
    TEST_ASSERT(backend.snapshots_[0].layers[0].comp_kv->ne[1] == 5);
    TEST_ASSERT(backend.snapshots_[0].layers[0].index_comp_kv->ne[1] == 3);

    ggml_backend_buffer_clear(backend.cache_.buf, 0);
    backend.cache_.cur_pos = 0;
    layer.n_comp = 0;
    layer.n_index_comp = 0;
    backend.last_logits_ = {-1.0f};
    backend.last_logits_pos_ = -1;
    backend.spec_feat_window_.clear();

    TEST_ASSERT(backend.snapshot_restore(0));
    TEST_ASSERT(backend.cache_.cur_pos == 7);
    TEST_ASSERT(layer.n_comp == 5);
    TEST_ASSERT(layer.n_index_comp == 3);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == raw_before);
    TEST_ASSERT(read_tensor_rows(layer.comp_kv, 5) == comp_before);
    TEST_ASSERT(read_tensor_rows(layer.index_comp_kv, 3) == index_before);
    TEST_ASSERT(read_tensor_bytes(backend.cache_.hc_state) == hc_before);
    TEST_ASSERT(backend.last_logits_ == std::vector<float>({1.0f, 4.0f, 2.0f}));
    TEST_ASSERT(backend.spec_feat_window_ ==
                std::vector<float>({9.0f, 8.0f, 7.0f, 6.0f}));
    TEST_ASSERT(backend.last_logits_pos_ == 7);

    GenerateRequest exact;
    exact.prompt.assign(7, 0);
    exact.n_gen = 1;
    const GenerateResult exact_result =
        backend.restore_and_generate_impl(0, exact, DaemonIO{});
    TEST_ASSERT(exact_result.ok());
    TEST_ASSERT(exact_result.tokens == std::vector<int32_t>({1}));
    TEST_ASSERT(backend.cache_.cur_pos == 7);
    TEST_ASSERT(backend.last_logits_ == std::vector<float>({1.0f, 4.0f, 2.0f}));

    // A cache state that advanced without corresponding logits (for example,
    // after DSpark) must not be persisted with stale decode state.
    backend.cache_.cur_pos = 8;
    TEST_ASSERT(!backend.snapshot_save(1));
    backend.cache_.cur_pos = 7;
    TEST_ASSERT(!backend.snapshot_save(-1));
    TEST_ASSERT(!backend.snapshot_save(ModelBackend::kMaxSlots));

    // Parking the target releases both the core tensors and the potentially
    // large host-side logits/feature vectors for every populated slot.
    TEST_ASSERT(backend.park(ParkTarget::TargetModel));
    TEST_ASSERT(!backend.snapshot_used(0));
    TEST_ASSERT(backend.snapshot_aux_[0].last_logits.empty());
    TEST_ASSERT(backend.snapshot_aux_[0].spec_feat_window.empty());
    TEST_ASSERT(!backend.snapshot_restore(0));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// Every DeepSeek snapshot tensor must carry a stable name: the ondisk prefix
// cache keys on names and fingerprints the layout from them.
static bool all_snapshot_tensors_named(ggml_context * ctx, size_t * count_out) {
    size_t n = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->name[0]) return false;
        n++;
    }
    if (count_out) *count_out = n;
    return true;
}

static std::string make_test_disk_cache_dir(const char * tag) {
    return "/tmp/luce_test_ds4_disk_" + std::string(tag) + "_" +
           std::to_string((long) getpid());
}

static void remove_test_disk_cache_dir(const std::string & dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// Rebuild a snapshot context the way DiskPrefixCache::read_file() does after
// deserializing: fresh 4-D tensors by name/type/shape in a host buffer with
// the bytes copied over. `override_name`/`override_ne1` corrupt one tensor's
// row count to exercise validation. Lets adapter-level tests exercise
// snapshot_adopt without going through a ModelBackend.
static bool clone_snapshot_context_like_disk_reader(ggml_context * src_ctx,
                                                    ggml_context ** ctx_out,
                                                    ggml_backend_buffer_t * buf_out,
                                                    const char * override_name = nullptr,
                                                    int64_t override_ne1 = 0) {
    size_t n = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(src_ctx); t; t = ggml_get_next_tensor(src_ctx, t)) n++;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (n + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    for (ggml_tensor * t = ggml_get_first_tensor(src_ctx); t; t = ggml_get_next_tensor(src_ctx, t)) {
        int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
        if (override_name && std::strcmp(t->name, override_name) == 0) ne[1] = override_ne1;
        ggml_tensor * d = ggml_new_tensor(ctx, t->type, 4, ne);
        if (!d) { ggml_free(ctx); return false; }
        ggml_set_name(d, t->name);
    }
    ggml_backend_buffer_t buf =
        ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (!buf) { ggml_free(ctx); return false; }
    ggml_backend_buffer_clear(buf, 0);
    std::vector<uint8_t> tmp;
    for (ggml_tensor * t = ggml_get_first_tensor(src_ctx); t; t = ggml_get_next_tensor(src_ctx, t)) {
        ggml_tensor * d = ggml_get_tensor(ctx, t->name);
        if (!d) { ggml_backend_buffer_free(buf); ggml_free(ctx); return false; }
        const size_t bytes = std::min(ggml_nbytes(t), ggml_nbytes(d));
        tmp.resize(bytes);
        ggml_backend_tensor_get(t, tmp.data(), 0, bytes);
        ggml_backend_tensor_set(d, tmp.data(), 0, bytes);
    }
    *ctx_out = ctx;
    *buf_out = buf;
    return true;
}

static void test_monolithic_snapshot_disk_roundtrip() {
    std::fprintf(stderr, "  test_monolithic_snapshot_disk_roundtrip ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    TEST_ASSERT(init_monolithic_snapshot_test_backend(backend));
    if (!backend.cache_.buf || backend.cache_.layers.empty()) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }

    // Slots that were never saved export nothing.
    TEST_ASSERT(backend.snapshot_ref(0).ctx == nullptr);

    auto & layer = backend.cache_.layers[0];
    write_tensor_pattern(layer.raw_kv, 5);
    write_tensor_pattern(layer.comp_kv, 23);
    write_tensor_pattern(layer.index_comp_kv, 37);
    write_tensor_pattern(layer.attn_compressor.state_kv, 43);
    write_tensor_pattern(layer.attn_compressor.state_score, 61);
    write_tensor_pattern(layer.indexer_compressor.state_kv, 73);
    write_tensor_pattern(layer.indexer_compressor.state_score, 89);
    write_tensor_pattern(backend.cache_.hc_state, 101);
    layer.n_comp = 1;
    layer.n_index_comp = 1;
    backend.cache_.cur_pos = 7;
    backend.last_logits_ = {1.0f, 4.0f, 2.0f};
    backend.last_logits_pos_ = 7;
    backend.spec_feat_window_ = {9.0f, 8.0f, 7.0f, 6.0f};

    const auto raw_before = read_tensor_bytes(layer.raw_kv);
    const auto comp_before = read_tensor_rows(layer.comp_kv, layer.n_comp);
    const auto index_before = read_tensor_rows(layer.index_comp_kv, layer.n_index_comp);
    const auto attn_kv_before = read_tensor_bytes(layer.attn_compressor.state_kv);
    const auto attn_score_before = read_tensor_bytes(layer.attn_compressor.state_score);
    const auto idx_kv_before = read_tensor_bytes(layer.indexer_compressor.state_kv);
    const auto idx_score_before = read_tensor_bytes(layer.indexer_compressor.state_score);
    const auto hc_before = read_tensor_bytes(backend.cache_.hc_state);

    TEST_ASSERT(backend.snapshot_save(0));
    const ModelBackend::SnapshotRef ref = backend.snapshot_ref(0);
    TEST_ASSERT(ref.ctx != nullptr);
    TEST_ASSERT(ref.buf != nullptr);
    TEST_ASSERT(ref.cur_pos == 7);
    size_t n_named = 0;
    TEST_ASSERT(all_snapshot_tensors_named(ref.ctx, &n_named));
    // hc + 7 per-layer + meta + logits + features
    TEST_ASSERT(n_named == 11);
    TEST_ASSERT(backend.snapshots_[0].meta_snap != nullptr);
    TEST_ASSERT(backend.snapshots_[0].last_logits_snap != nullptr);
    TEST_ASSERT(backend.snapshots_[0].spec_feat_snap != nullptr);

    // Real ondisk cache: write slot 0, then read it back into slot 1.
    const std::string dir = make_test_disk_cache_dir("mono");
    remove_test_disk_cache_dir(dir);
    DiskCacheConfig dcfg;
    dcfg.cache_dir = dir;
    dcfg.min_tokens = 1;
    DiskPrefixCache disk(dcfg, backend);
    TEST_ASSERT(disk.init());
    TEST_ASSERT(!disk.disabled());
    const std::vector<int32_t> prompt = {11, 12, 13, 14, 15, 16, 17};
    TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(0), prompt));
    TEST_ASSERT(!disk.disabled());
    TEST_ASSERT(disk.total_bytes() > 0);

    // Wipe the in-memory snapshot and the live cache before reloading.
    backend.snapshot_free(0);
    TEST_ASSERT(!backend.snapshot_used(0));
    ggml_backend_buffer_clear(backend.cache_.buf, 0);
    backend.cache_.cur_pos = 0;
    layer.n_comp = 0;
    layer.n_index_comp = 0;
    backend.last_logits_ = {-1.0f};
    backend.last_logits_pos_ = -1;
    backend.spec_feat_window_.clear();

    TEST_ASSERT(disk.lookup(prompt, Checkpoint::of_cache_slot(1)));
    TEST_ASSERT(backend.snapshot_used(1));
    TEST_ASSERT(backend.snapshot_cur_pos(1) == 7);
    TEST_ASSERT(backend.snapshots_[1].layers.size() == 1);
    TEST_ASSERT(backend.snapshots_[1].layers[0].n_comp == 1);
    TEST_ASSERT(backend.snapshots_[1].layers[0].n_index_comp == 1);
    TEST_ASSERT(backend.snapshot_aux_[1].last_logits ==
                std::vector<float>({1.0f, 4.0f, 2.0f}));
    TEST_ASSERT(backend.snapshot_aux_[1].spec_feat_window ==
                std::vector<float>({9.0f, 8.0f, 7.0f, 6.0f}));
    // An adopted snapshot is exportable again (re-save after restart).
    TEST_ASSERT(backend.snapshot_ref(1).ctx != nullptr);

    TEST_ASSERT(backend.snapshot_restore(1));
    TEST_ASSERT(backend.cache_.cur_pos == 7);
    TEST_ASSERT(layer.n_comp == 1);
    TEST_ASSERT(layer.n_index_comp == 1);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == raw_before);
    TEST_ASSERT(read_tensor_rows(layer.comp_kv, 1) == comp_before);
    TEST_ASSERT(read_tensor_rows(layer.index_comp_kv, 1) == index_before);
    TEST_ASSERT(read_tensor_bytes(layer.attn_compressor.state_kv) == attn_kv_before);
    TEST_ASSERT(read_tensor_bytes(layer.attn_compressor.state_score) == attn_score_before);
    TEST_ASSERT(read_tensor_bytes(layer.indexer_compressor.state_kv) == idx_kv_before);
    TEST_ASSERT(read_tensor_bytes(layer.indexer_compressor.state_score) == idx_score_before);
    TEST_ASSERT(read_tensor_bytes(backend.cache_.hc_state) == hc_before);
    TEST_ASSERT(backend.last_logits_ == std::vector<float>({1.0f, 4.0f, 2.0f}));
    TEST_ASSERT(backend.spec_feat_window_ ==
                std::vector<float>({9.0f, 8.0f, 7.0f, 6.0f}));
    TEST_ASSERT(backend.last_logits_pos_ == 7);

    // Exact full-prompt hit decodes from the reloaded logits.
    GenerateRequest exact;
    exact.prompt.assign(7, 0);
    exact.n_gen = 1;
    const GenerateResult exact_result =
        backend.restore_and_generate_impl(1, exact, DaemonIO{});
    TEST_ASSERT(exact_result.ok());
    TEST_ASSERT(exact_result.tokens == std::vector<int32_t>({1}));

    // A snapshot with a different length, zero compressed rows and an empty
    // DSpark window must land in the SAME layout (no fingerprint churn).
    backend.cache_.cur_pos = 3;
    layer.n_comp = 0;
    layer.n_index_comp = 0;
    backend.last_logits_ = {0.5f, 0.25f, 0.125f};
    backend.last_logits_pos_ = 3;
    backend.spec_feat_window_.clear();
    TEST_ASSERT(backend.snapshot_save(2));
    const std::vector<int32_t> prompt3 = {21, 22, 23};
    const size_t bytes_before = disk.total_bytes();
    TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(2), prompt3));
    TEST_ASSERT(disk.total_bytes() > bytes_before);
    backend.snapshot_free(2);
    TEST_ASSERT(disk.lookup(prompt3, Checkpoint::of_cache_slot(4)));
    TEST_ASSERT(backend.snapshot_used(4));
    TEST_ASSERT(backend.snapshot_cur_pos(4) == 3);
    TEST_ASSERT(backend.snapshots_[4].layers[0].n_comp == 0);
    TEST_ASSERT(backend.snapshots_[4].layers[0].n_index_comp == 0);
    TEST_ASSERT(backend.snapshot_aux_[4].spec_feat_window.empty());
    TEST_ASSERT(backend.snapshot_aux_[4].last_logits ==
                std::vector<float>({0.5f, 0.25f, 0.125f}));
    TEST_ASSERT(backend.snapshot_restore(4));
    TEST_ASSERT(backend.cache_.cur_pos == 3);
    TEST_ASSERT(layer.n_comp == 0);
    // The first entry is still readable after the second save.
    TEST_ASSERT(disk.lookup(prompt, Checkpoint::of_cache_slot(5)));
    TEST_ASSERT(backend.snapshot_cur_pos(5) == 7);

    // Adopt rejects a context that is not a snapshot at all ...
    {
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 4 + 1024;
        ip.no_alloc = true;
        ggml_context * bad_ctx = ggml_init(ip);
        TEST_ASSERT(bad_ctx != nullptr);
        ggml_tensor * junk = ggml_new_tensor_1d(bad_ctx, GGML_TYPE_F32, 4);
        ggml_set_name(junk, "not_a_snapshot");
        ggml_backend_buffer_t bad_buf =
            ggml_backend_alloc_ctx_tensors_from_buft(bad_ctx, ggml_backend_cpu_buffer_type());
        TEST_ASSERT(bad_buf != nullptr);
        TEST_ASSERT(!backend.snapshot_adopt(6, bad_ctx, bad_buf, 7, -1));
        TEST_ASSERT(!backend.snapshot_used(6));
        ggml_backend_buffer_free(bad_buf);
        ggml_free(bad_ctx);
    }
    // ... a snapshot whose tensors do not match the model geometry (raw
    // window with the wrong row count) ...
    {
        const ModelBackend::SnapshotRef good = backend.snapshot_ref(5);
        TEST_ASSERT(good.ctx != nullptr);
        ggml_context * bad_ctx = nullptr;
        ggml_backend_buffer_t bad_buf = nullptr;
        TEST_ASSERT(clone_snapshot_context_like_disk_reader(
            good.ctx, &bad_ctx, &bad_buf, "ds4_snap_raw_kv_0", backend.w_.n_swa + 1));
        TEST_ASSERT(!backend.snapshot_adopt(6, bad_ctx, bad_buf, good.cur_pos, -1));
        TEST_ASSERT(!backend.snapshot_used(6));
        ggml_backend_buffer_free(bad_buf);
        ggml_free(bad_ctx);
    }
    // ... and one whose header position disagrees with the meta.
    {
        const ModelBackend::SnapshotRef good = backend.snapshot_ref(5);
        ggml_context * re_ctx = nullptr;
        ggml_backend_buffer_t re_buf = nullptr;
        TEST_ASSERT(clone_snapshot_context_like_disk_reader(good.ctx, &re_ctx, &re_buf));
        TEST_ASSERT(!backend.snapshot_adopt(6, re_ctx, re_buf, good.cur_pos + 1, -1));
        TEST_ASSERT(!backend.snapshot_used(6));
        // A faithful clone is adopted and owned by the slot afterwards.
        TEST_ASSERT(backend.snapshot_adopt(6, re_ctx, re_buf, good.cur_pos, -1));
        TEST_ASSERT(backend.snapshot_used(6));
        TEST_ASSERT(backend.snapshots_[6].owns_storage);
    }
    // Snapshots carry the current format version; an older one is refused.
    {
        const ModelBackend::SnapshotRef good = backend.snapshot_ref(5);
        ggml_context * old_ctx = nullptr;
        ggml_backend_buffer_t old_buf = nullptr;
        TEST_ASSERT(clone_snapshot_context_like_disk_reader(good.ctx, &old_ctx, &old_buf));
        ggml_tensor * meta = ggml_get_tensor(old_ctx, kDeepSeek4SnapMetaName);
        TEST_ASSERT(meta != nullptr);
        int32_t version = 0;
        ggml_backend_tensor_get(meta, &version, 0, sizeof(version));
        TEST_ASSERT(version == kDeepSeek4SnapMetaVersion && version >= 2);
        version = 1;
        ggml_backend_tensor_set(meta, &version, 0, sizeof(version));
        TEST_ASSERT(!backend.snapshot_adopt(7, old_ctx, old_buf, good.cur_pos, -1));
        TEST_ASSERT(!backend.snapshot_used(7));
        ggml_backend_buffer_free(old_buf);
        ggml_free(old_ctx);
    }

    for (int i = 0; i < 8; ++i) backend.snapshot_free(i);
    remove_test_disk_cache_dir(dir);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_layer_split_snapshot_disk_roundtrip() {
    std::fprintf(stderr, "  test_layer_split_snapshot_disk_roundtrip ...");

    auto adapter = make_test_adapter();
    TEST_ASSERT(init_snapshot_test_shard(adapter));
    if (adapter.shards_.empty() || !adapter.shards_[0].backend) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }

    auto & cache = adapter.shards_[0].cache;
    auto & layer = cache.layers[0];
    write_tensor_pattern(layer.raw_kv, 7);
    write_tensor_pattern(layer.comp_kv, 19);
    write_tensor_pattern(layer.index_comp_kv, 31);
    write_tensor_pattern(layer.attn_compressor.state_kv, 47);
    write_tensor_pattern(layer.attn_compressor.state_score, 59);
    write_tensor_pattern(layer.indexer_compressor.state_kv, 71);
    write_tensor_pattern(layer.indexer_compressor.state_score, 83);
    write_tensor_pattern(cache.hc_state, 97);
    const auto raw_before = read_tensor_bytes(layer.raw_kv);
    const auto comp_before = read_tensor_rows(layer.comp_kv, 1);
    const auto index_before = read_tensor_rows(layer.index_comp_kv, 1);
    const auto hc_before = read_tensor_bytes(cache.hc_state);

    layer.n_comp = 1;
    layer.n_index_comp = 1;
    cache.cur_pos = 7;
    adapter.cur_pos_ = 7;
    adapter.last_tok_ = 4242;
    adapter.hc_state_ = {1.0f, 2.0f, 3.0f, 4.0f};
    adapter.prefill_last_logits_ = {9.0f, 8.0f, 7.0f};

    TEST_ASSERT(adapter.snapshot_save(0));
    const ModelBackend::SnapshotRef ref = adapter.snapshot_ref(0);
    TEST_ASSERT(ref.ctx != nullptr);
    TEST_ASSERT(ref.cur_pos == 7);
    TEST_ASSERT(ref.last_tok == 4242);
    // The shard snapshot aliases the slot's single merged context: no copy.
    TEST_ASSERT(adapter.snapshots_[0].shards[0].ctx == ref.ctx);
    TEST_ASSERT(!adapter.snapshots_[0].shards[0].owns_storage);
    size_t n_named = 0;
    TEST_ASSERT(all_snapshot_tensors_named(ref.ctx, &n_named));
    // shard: hc + 7 layer + meta + logits + feat = 11, plus 3 adapter tensors
    TEST_ASSERT(n_named == 14);
    TEST_ASSERT(ggml_get_tensor(ref.ctx, "ls0_ds4_snap_comp_kv_0") != nullptr);
    TEST_ASSERT(ggml_get_tensor(ref.ctx, "ls_meta") != nullptr);

    // In-memory restore works from the merged context.
    cache.cur_pos = 0;
    layer.n_comp = 0;
    TEST_ASSERT(adapter.snapshot_restore(0));
    TEST_ASSERT(cache.cur_pos == 7);
    TEST_ASSERT(layer.n_comp == 1);

    // Simulate the ondisk roundtrip (serialize -> deserialize) by rebuilding
    // the merged context exactly like DiskPrefixCache::read_file() does.
    ggml_context * re_ctx = nullptr;
    ggml_backend_buffer_t re_buf = nullptr;
    TEST_ASSERT(clone_snapshot_context_like_disk_reader(ref.ctx, &re_ctx, &re_buf));
    if (!re_ctx) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }
    // A geometry mismatch inside one shard is rejected before adoption.
    {
        ggml_context * bad_ctx = nullptr;
        ggml_backend_buffer_t bad_buf = nullptr;
        TEST_ASSERT(clone_snapshot_context_like_disk_reader(
            ref.ctx, &bad_ctx, &bad_buf, "ls0_ds4_snap_attn_cs_kv_0", 3));
        TEST_ASSERT(!adapter.snapshot_adopt(3, bad_ctx, bad_buf, 7, 4242));
        TEST_ASSERT(!adapter.snapshot_used(3));
        ggml_backend_buffer_free(bad_buf);
        ggml_free(bad_ctx);
    }

    adapter.snapshot_free(0);
    TEST_ASSERT(!adapter.snapshot_used(0));
    TEST_ASSERT(adapter.snapshots_[0].ctx == nullptr);
    ggml_backend_buffer_clear(cache.buf, 0);
    cache.cur_pos = 0;
    layer.n_comp = 0;
    layer.n_index_comp = 0;
    adapter.cur_pos_ = 0;
    adapter.last_tok_ = -1;
    adapter.hc_state_.assign(4, 0.0f);
    adapter.prefill_last_logits_.clear();

    // A context with the wrong position is rejected and left to the caller.
    TEST_ASSERT(!adapter.snapshot_adopt(2, re_ctx, re_buf, 6, 4242));
    TEST_ASSERT(!adapter.snapshot_used(2));
    TEST_ASSERT(adapter.snapshot_adopt(2, re_ctx, re_buf, 7, 4242));
    TEST_ASSERT(adapter.snapshot_used(2));
    TEST_ASSERT(adapter.snapshot_cur_pos(2) == 7);
    TEST_ASSERT(adapter.snapshots_[2].shards.size() == 1);
    TEST_ASSERT(!adapter.snapshots_[2].shards[0].owns_storage);
    TEST_ASSERT(adapter.snapshots_[2].ctx == re_ctx);
    // Re-exportable after adoption.
    TEST_ASSERT(adapter.snapshot_ref(2).ctx != nullptr);

    TEST_ASSERT(adapter.snapshot_restore(2));
    TEST_ASSERT(adapter.cur_pos_ == 7);
    TEST_ASSERT(adapter.last_tok_ == 4242);
    TEST_ASSERT(adapter.hc_state_ == std::vector<float>({1.0f, 2.0f, 3.0f, 4.0f}));
    TEST_ASSERT(adapter.prefill_last_logits_ == std::vector<float>({9.0f, 8.0f, 7.0f}));
    TEST_ASSERT(cache.cur_pos == 7);
    TEST_ASSERT(layer.n_comp == 1);
    TEST_ASSERT(layer.n_index_comp == 1);
    TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == raw_before);
    TEST_ASSERT(read_tensor_rows(layer.comp_kv, 1) == comp_before);
    TEST_ASSERT(read_tensor_rows(layer.index_comp_kv, 1) == index_before);
    TEST_ASSERT(read_tensor_bytes(cache.hc_state) == hc_before);

    // Freeing an adopted slot must not double-free the shared context.
    adapter.snapshot_free(2);
    TEST_ASSERT(!adapter.snapshot_used(2));
    TEST_ASSERT(adapter.snapshots_[2].ctx == nullptr);
    TEST_ASSERT(adapter.snapshots_[2].shards[0].ctx == nullptr);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_spec_feature_tail_is_bounded() {
    std::fprintf(stderr, "  test_spec_feature_tail_is_bounded ...");

    DeepSeek4BackendConfig cfg;
    DeepSeek4Backend backend(cfg);
    backend.w_.n_embd = 2;
    backend.w_.n_swa = 3;
    backend.spec_drafter_ = std::make_unique<DSparkDrafter>();
    backend.spec_drafter_->n_target_layers = 1;

    std::vector<float> features = {
        0.0f, 1.0f,
        2.0f, 3.0f,
        4.0f, 5.0f,
        6.0f, 7.0f,
        8.0f, 9.0f,
    };
    backend.keep_spec_feature_tail(features, 3);
    TEST_ASSERT(features ==
                std::vector<float>({4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f}));

    features.push_back(10.0f);  // malformed partial feature row
    backend.keep_spec_feature_tail(features, 3);
    TEST_ASSERT(features.empty());

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_prefill_restore_points() {
    std::fprintf(stderr, "  test_prefill_restore_points ...");

    using Backend = DeepSeek4Backend;
    // A chunk stops at the next restore point after its start.
    const std::vector<int> points = {100, 300, 350};
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(0, 1024, points) == 100);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(100, 1024, points) == 200);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(300, 1024, points) == 50);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(350, 1024, points) == 1024);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(0, 64, points) == 64);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(36, 64, points) == 64);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(0, 1024, {}) == 1024);

    // After a restore, a restore point only rows ahead does not leave a chunk
    // for the decode-shaped path: the chunk runs on to the next one.
    const std::vector<int> view = {33000, 33007, 47758};
    TEST_ASSERT(Backend::restored_prefill_first_tokens(32998, 2048, view) == 9);
    TEST_ASSERT(Backend::restored_prefill_first_tokens(32998, 3, view) == 3);
    TEST_ASSERT(Backend::restored_prefill_first_tokens(16762, 2048, {16764, 16770}) == 8);
    TEST_ASSERT(Backend::restored_prefill_first_tokens(32998, 6, {33000}) == 6);
    // A restore on a boundary, as without PFlash, keeps its chunks.
    TEST_ASSERT(Backend::restored_prefill_first_tokens(46915, 2048, {46915, 58553}) == 2048);
    TEST_ASSERT(Backend::restored_prefill_first_tokens(100, 1024, points) == 200);
    TEST_ASSERT(Backend::restored_prefill_first_tokens(0, 1024, {}) == 1024);

    // The chunks after any restore point are the ones a cold prefill runs.
    const auto chunk_starts = [&](int from, int end, int chunk) {
        std::vector<int> starts;
        for (int pos = from; pos < end;) {
            starts.push_back(pos);
            pos += Backend::restore_safe_prefill_tokens(pos, std::min(chunk, end - pos), points);
        }
        return starts;
    };
    const std::vector<int> cold = chunk_starts(0, 1400, 256);
    for (int point : points) {
        const std::vector<int> restored = chunk_starts(point, 1400, 256);
        TEST_ASSERT(std::find(cold.begin(), cold.end(), point) != cold.end());
        TEST_ASSERT(std::equal(restored.begin(), restored.end(),
                               std::find(cold.begin(), cold.end(), point)));
    }

    // Regression (Feedback #14): closely spaced restore points (< 5 apart) and
    // restore points landing 1..4 tokens past a chunk end must never produce a
    // 1..4-token sliver mid-prompt (which drops off layer-major DenseFlash).
    const std::vector<int> close_points = {44076, 44080, 45000};
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(44076, 1856, close_points) == 924);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(42220, 1856, {44080}) == 1855);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(44075, 1856, {44080}) == 5);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(42220, 1856, {44078, 44080, 46000}) == 1853);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(44073, 1856, {44078, 44080, 46000}) == 5);
    TEST_ASSERT(Backend::restore_safe_prefill_tokens(44078, 1856, {44078, 44080, 46000}) == 1856);
    // Rebalancing before a restore point 1..4 past chunk end preserves that
    // restore point as a chunk start so cold and restored runs still match.
    {
        const std::vector<int> near_end = {258, 600};
        std::vector<int> cold_near;
        for (int pos = 0; pos < 900;) {
            const int n = Backend::restore_safe_prefill_tokens(pos, std::min(256, 900 - pos), near_end);
            TEST_ASSERT(n >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS);
            cold_near.push_back(pos);
            pos += n;
        }
        TEST_ASSERT(std::find(cold_near.begin(), cold_near.end(), 258) != cold_near.end());
        TEST_ASSERT(std::find(cold_near.begin(), cold_near.end(), 600) != cold_near.end());
    }

    // Regression (Feedback #15): rebalancing before hard boundaries (replay_from,
    // snap_pos, late_begin, or prompt tail) prevents leaving a 1..4-token sliver
    // right before the boundary.
    // Exact scenario from Feedback #15: band stops at 88922 (273 rows), 2 tokens
    // before replay_from=88924 (dist=275). Trim band to 270 so the next band up
    // to replay_from is 5 tokens (>= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS).
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(273, 275) == 270);
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(1856, 1860) == 1855);
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(1856, 1857) == 1852);
    // Boundary >= 5 ahead or exact match or tiny chunk: leave unchanged.
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(1856, 1861) == 1856);
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(1856, 1856) == 1856);
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(1856, 1000) == 1856);
    TEST_ASSERT(Backend::rebalance_prefill_chunk_before_boundary(8, 10) == 8);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_hybrid_prefill_chunk_fit() {
    std::fprintf(stderr, "  test_hybrid_prefill_chunk_fit ...");

    using Backend = DeepSeek4Backend;
    // The fitted chunk is a multiple of 64, at least 64, and within the
    // layer-major limit.
    const size_t gib = (size_t) 1 << 30, mib = (size_t) 1 << 20;
    TEST_ASSERT(Backend::hybrid_prefill_fit_tokens(4 * gib, gib, mib) == 3072);
    TEST_ASSERT(Backend::hybrid_prefill_fit_tokens(gib + 100 * mib, gib, mib) == 64);
    TEST_ASSERT(Backend::hybrid_prefill_fit_tokens(gib + 130 * mib, gib, mib) == 128);
    TEST_ASSERT(Backend::hybrid_prefill_fit_tokens(gib / 2, gib, mib) == 64);
    TEST_ASSERT(Backend::hybrid_prefill_fit_tokens(64 * gib, gib, 1) ==
                DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);

    // Per-token scratch grows with the compressed rows a context can reach;
    // ratio-1 layers reach one row per token.
    DeepSeek4Weights w;
    w.n_embd = 5120;
    w.n_head = 64;
    w.head_dim = 512;
    w.n_expert = 384;
    w.n_expert_used = 6;
    w.n_ff_exp = 2304;
    w.n_swa = 128;
    w.compress_ratios = {0, 0, 2, 1};
    const auto short_ctx = Backend::hybrid_prefill_scratch_per_token(w, 4096, 1024);
    const auto long_ctx = Backend::hybrid_prefill_scratch_per_token(w, 16384, 1024);
    TEST_ASSERT(long_ctx.target - short_ctx.target == (size_t) (16384 - 4096) * 6);
    TEST_ASSERT(long_ctx.second == short_ctx.second);
    TEST_ASSERT(short_ctx.target > short_ctx.second && short_ctx.second > 0);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_dspark_prefill_capture_boundaries() {
    std::fprintf(stderr, "  test_dspark_prefill_capture_boundaries ...");

    using Backend = DeepSeek4Backend;
    // Both monolithic layer-major and batched heterogeneous prefill return
    // the per-token capture rows needed to retain a tail from one wide graph.
    TEST_ASSERT(Backend::supports_batched_spec_feature_capture(
                    false, PrefillAttentionMode::Sparse, 2048));
    TEST_ASSERT(Backend::supports_batched_spec_feature_capture(
                    true, PrefillAttentionMode::Sparse, 2048));
    TEST_ASSERT(Backend::supports_batched_spec_feature_capture(
                    true, PrefillAttentionMode::Dense, 2048));
    TEST_ASSERT(!Backend::supports_batched_spec_feature_capture(
                    true, PrefillAttentionMode::Exact, 2048));
    TEST_ASSERT(!Backend::supports_batched_spec_feature_capture(
                    true, PrefillAttentionMode::Sparse, 4));
    TEST_ASSERT(!Backend::supports_batched_spec_feature_capture(
                    true, PrefillAttentionMode::Sparse,
                    DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS + 1));

    // Generic paths still stop exactly at the final feature window.
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    0, 2048, 1920, true, false, 0, 0) == 2048);
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    0, 2048, 1920, false, false, 0, 0) == 1920);
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    1920, 128, 1920, false, false, 0, 0) == 128);

    // A token-by-token capture also stops at both edges of a pending
    // checkpoint's window; a batched capture returns its rows from any chunk,
    // so a checkpoint does not change where batched chunks start.
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    0, 2048, 1920, true, true, 384, 512) == 2048);
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    0, 2048, 1920, false, true, 384, 512) == 384);
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    384, 1664, 1920, false, true, 384, 512) == 128);
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    512, 1536, 1920, false, false, 384, 512) == 1408);

    // Boundaries at a batch edge and empty requests need no extra split.
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    0, 128, 128, false, true, 128, 256) == 128);
    TEST_ASSERT(Backend::capture_safe_prefill_tokens(
                    10, 0, 20, false, true, 12, 18) == 0);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_reset_request_state() {
    std::fprintf(stderr, "  test_reset_request_state ...");

    auto adapter = make_test_adapter();
    TEST_ASSERT(init_snapshot_test_shard(adapter));
    if (adapter.shards_.empty() || !adapter.shards_[0].cache.buf) {
        std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
        return;
    }

    adapter.cur_pos_ = 9;
    adapter.last_tok_ = 77;
    adapter.hc_state_.assign(8, 5.0f);
    adapter.prefill_last_logits_ = {1.0f, 2.0f};
    for (auto & shard : adapter.shards_) {
        shard.cache.cur_pos = 11;
        for (auto & layer : shard.cache.layers) {
            layer.n_comp = 4;
            layer.n_index_comp = 6;
            if (layer.raw_kv) write_tensor_pattern(layer.raw_kv, 23);
            if (layer.comp_kv) write_tensor_pattern(layer.comp_kv, 31);
            if (layer.attn_compressor.state_kv) {
                write_tensor_pattern(layer.attn_compressor.state_kv, 47);
            }
        }
    }

    adapter.reset_request_state();
    TEST_ASSERT(adapter.cur_pos_ == 0);
    TEST_ASSERT(adapter.last_tok_ == -1);
    for (float v : adapter.hc_state_) {
        TEST_ASSERT(v == 0.0f);
    }
    TEST_ASSERT(adapter.prefill_last_logits_.empty());
    for (const auto & shard : adapter.shards_) {
        TEST_ASSERT(shard.cache.cur_pos == 0);
        for (const auto & layer : shard.cache.layers) {
            TEST_ASSERT(layer.n_comp == 0);
            TEST_ASSERT(layer.n_index_comp == 0);
            for (const ggml_tensor * tensor : {
                     layer.raw_kv,
                     layer.comp_kv,
                     layer.attn_compressor.state_kv}) {
                if (!tensor) continue;
                const std::vector<uint8_t> bytes = read_tensor_bytes(tensor);
                TEST_ASSERT(std::all_of(bytes.begin(), bytes.end(),
                                        [](uint8_t value) { return value == 0; }));
            }
        }
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_reset_deepseek4_cache(ggml_backend_t backend) {
    std::fprintf(stderr, "  test_reset_deepseek4_cache ...");

    DeepSeek4Weights weights;
    weights.n_layer = 2;
    weights.n_swa = 8;
    weights.head_dim = 4;
    weights.n_hc = 4;
    weights.n_embd = 8;
    weights.compress_ratios = {4, 0};

    DeepSeek4Cache cache;
    TEST_ASSERT(create_deepseek4_cache(backend, weights, 32, cache));
    if (cache.buf) {
        ggml_backend_buffer_clear(cache.buf, 0x7f);
        cache.cur_pos = 17;
        cache.layers[0].n_comp = 4;
        cache.layers[0].n_index_comp = 4;
        cache.layers[1].n_comp = 3;
        cache.layers[1].n_index_comp = 2;

        reset_deepseek4_cache(cache);

        TEST_ASSERT(cache.cur_pos == 0);
        for (const auto & layer : cache.layers) {
            TEST_ASSERT(layer.n_comp == 0);
            TEST_ASSERT(layer.n_index_comp == 0);
            const std::vector<uint8_t> bytes = read_tensor_bytes(layer.raw_kv);
            TEST_ASSERT(std::all_of(bytes.begin(), bytes.end(),
                                    [](uint8_t value) { return value == 0; }));
        }

        reset_deepseek4_cache(cache);
        TEST_ASSERT(cache.cur_pos == 0);
    }
    free_deepseek4_cache(cache);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_adapter_guard_paths() {
    std::fprintf(stderr, "  test_adapter_guard_paths ...");

    auto adapter = make_test_adapter();
    TEST_ASSERT(!adapter.init());

    int last_tok = -1;
    TEST_ASSERT(!adapter.prefill({1, 2, 3}, 0, last_tok));
    TEST_ASSERT(!adapter.run_forward({}, 0, last_tok, nullptr));

    adapter.shards_.resize(1);
    TEST_ASSERT(!adapter.run_forward({}, 0, last_tok, nullptr));

    adapter.remote_target_shard_.active_ = true;
    TEST_ASSERT(!adapter.run_mixed_forward({}, 0, last_tok, nullptr));

    adapter.shards_.clear();
    adapter.remote_target_shard_.active_ = false;

    std::vector<int32_t> out_tokens;
    ThinkingBudget budget(nullptr, 1);
    TEST_ASSERT(!adapter.decode_ar(1, 0, budget, {}, out_tokens, DaemonIO{}));

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_target_shard_daemon_validation() {
    std::fprintf(stderr, "  test_target_shard_daemon_validation ...");

    TEST_ASSERT(run_deepseek4_target_shard_ipc_daemon(
                    "dummy.gguf", {0, -1}, {0, 10}, {10, 20},
                    128, 0, -1) == 2);
    TEST_ASSERT(run_deepseek4_target_shard_ipc_daemon(
                    "dummy.gguf", {0, 1}, {0, 11}, {10, 20},
                    128, 0, -1) == 2);
    TEST_ASSERT(run_deepseek4_target_shard_ipc_daemon(
                    "dummy.gguf", {0, 1}, {0}, {10, 20},
                    128, 0, -1) == 2);

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
static ggml_backend_t g_shared_gpu_backend = nullptr;
static bool g_shared_gpu_initialized = false;

static ggml_backend_t get_shared_gpu_backend() {
    if (!g_shared_gpu_initialized) {
        g_shared_gpu_initialized = true;
        g_shared_gpu_backend = ggml_backend_cuda_init(0);
    } else if (g_shared_gpu_backend) {
        // Release cached pool blocks and legacy-pool graph caches between
        // independent test functions so peak VRAM stays bounded and no test
        // inherits stale graph state. Graph-replay tests keep their own
        // dedicated backends.
        ggml_backend_cuda_trim_pool(g_shared_gpu_backend);
    }
    return g_shared_gpu_backend;
}

struct SharedGpuBackendGuard {
    ~SharedGpuBackendGuard() {
        if (g_shared_gpu_backend) {
            ggml_backend_free(g_shared_gpu_backend);
            g_shared_gpu_backend = nullptr;
        }
        g_shared_gpu_initialized = false;
    }
};

static void test_ds4_flash_attention_keep_cap_gpu() {
    std::fprintf(stderr, "  test_ds4_flash_attention_keep_cap_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only contract)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int n_heads = 4;
    constexpr int n_tokens = 1;
    constexpr int raw_rows = 128;
    constexpr int n_comp_rows = 8;
    constexpr int n_kv = raw_rows + n_comp_rows;
    constexpr int configured_keep_rows = 512;

    ggml_context * ctx = make_test_context(2u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_tokens, n_heads);
    ggml_tensor * kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_kv, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * output = ggml_flash_attn_ext(
        ctx, q, kv, kv, mask, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        output, raw_rows, raw_rows, configured_keep_rows, 32);
    ggml_set_output(output);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, output),
                    "GPU rejected a DS4 keep cap larger than live history");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "DS4 flash-attention graph allocation failed");
    if (allocated) {
        std::vector<float> q_data((size_t) head_dim * n_tokens * n_heads);
        std::vector<float> kv_data((size_t) head_dim * n_kv);
        std::vector<ggml_fp16_t> mask_data((size_t) n_kv * n_tokens,
                                           ggml_fp32_to_fp16(0.0f));
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = ((int) (i % 19) - 9) * 0.002f;
        }
        for (size_t i = 0; i < kv_data.size(); ++i) {
            kv_data[i] = ((int) (i % 23) - 11) * 0.002f;
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(kv, kv_data.data(), 0,
                                kv_data.size() * sizeof(float));
        ggml_backend_tensor_set(mask, mask_data.data(), 0,
                                mask_data.size() * sizeof(ggml_fp16_t));
        const bool computed =
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        TEST_ASSERT_MSG(computed, "DS4 flash-attention graph compute failed");
        if (computed) {
            std::vector<float> output_data((size_t) ggml_nelements(output));
            ggml_backend_tensor_get(output, output_data.data(), 0,
                                    output_data.size() * sizeof(float));
            for (float value : output_data) {
                TEST_ASSERT_MSG(std::isfinite(value),
                                "DS4 flash-attention output must be finite");
            }
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_flash_attention_parallel_index_scan_gpu(int selected_rows) {
    std::fprintf(stderr,
                 "  test_ds4_flash_attention_parallel_index_scan_gpu(%d) ...", selected_rows);
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only contract)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int n_heads = 4;
    constexpr int n_tokens = 2;
    constexpr int raw_rows = 256;
    constexpr int raw_window = 128;
    // Keep the ordinary four-head shared-memory footprint above 24 KiB so
    // this shape is forced through the compact indexed path under test.
    const int n_comp_rows = 2 * selected_rows + 256;
    const int n_kv = raw_rows + n_comp_rows;

    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_tokens, n_heads);
    ggml_tensor * kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_kv, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * direct_mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * direct_topk = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, selected_rows, n_tokens);
    ggml_tensor * output = ggml_flash_attn_ext(
        ctx, q, kv, kv, mask, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    // Negative keep_rows marks an exact externally indexed mask. This shape
    // enters the compact four-head HIP path and exceeds the parallel threshold.
    ggml_flash_attn_ext_set_ds4_sparse(
        output, raw_rows, raw_window, -selected_rows, 1);
    ggml_tensor * direct_output = ggml_flash_attn_ext(
        ctx, q, kv, kv, direct_mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        direct_output, raw_rows, raw_window, -selected_rows, 1);
    ggml_flash_attn_ext_set_ds4_indexer_topk(direct_output, direct_topk);
    ggml_set_output(output);
    ggml_set_output(direct_output);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, output),
                    "GPU rejected exact indexed DS4 attention");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, direct_output),
                    "GPU rejected direct-top-k DS4 attention");

    ggml_tensor * short_kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, raw_rows + 128, 1);
    ggml_tensor * short_mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, raw_rows + 128, n_tokens);
    ggml_tensor * oversized_topk = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, selected_rows, n_tokens);
    ggml_tensor * oversized_output = ggml_flash_attn_ext(
        ctx, q, short_kv, short_kv, short_mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        oversized_output, raw_rows, raw_window, -selected_rows, 1);
    ggml_flash_attn_ext_set_ds4_indexer_topk(
        oversized_output, oversized_topk);
    TEST_ASSERT_MSG(
        !ggml_backend_supports_op(backend, oversized_output),
        "GPU accepted direct top-k wider than the live compressed span");

    ggml_tensor * over_capacity_topk = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, 1025, n_tokens);
    ggml_tensor * over_capacity_output = ggml_flash_attn_ext(
        ctx, q, kv, kv, direct_mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        over_capacity_output, raw_rows, raw_window, -1025, 1);
    ggml_flash_attn_ext_set_ds4_indexer_topk(
        over_capacity_output, over_capacity_topk);
    TEST_ASSERT_MSG(
        !ggml_backend_supports_op(backend, over_capacity_output),
        "GPU accepted direct top-k wider than the sorting capacity");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    ggml_build_forward_expand(graph, direct_output);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "indexed attention graph allocation failed");
    if (allocated) {
        std::vector<float> q_data((size_t) head_dim * n_tokens * n_heads);
        std::vector<float> kv_data((size_t) head_dim * n_kv);
        std::vector<ggml_fp16_t> mask_data(
            (size_t) n_kv * n_tokens, ggml_fp32_to_fp16(-1.0e30f));
        std::vector<ggml_fp16_t> direct_mask_data(
            (size_t) n_kv * n_tokens, ggml_fp32_to_fp16(-1.0e30f));
        std::vector<int32_t> direct_topk_data(
            (size_t) selected_rows * n_tokens);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = ((int) (i % 31) - 15) * 0.001f;
        }
        for (size_t i = 0; i < kv_data.size(); ++i) {
            kv_data[i] = ((int) (i % 37) - 18) * 0.001f;
        }
        for (int token = 0; token < n_tokens; ++token) {
            ggml_fp16_t * token_mask =
                mask_data.data() + (size_t) token * n_kv;
            ggml_fp16_t * token_direct_mask =
                direct_mask_data.data() + (size_t) token * n_kv;
            for (int row = raw_rows - raw_window; row < raw_rows; ++row) {
                token_mask[row] = ggml_fp32_to_fp16(0.0f);
                token_direct_mask[row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int row = token; row < n_comp_rows; row += 2) {
                token_mask[raw_rows + row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int row = 0; row < n_comp_rows; ++row) {
                token_direct_mask[raw_rows + row] =
                    ggml_fp32_to_fp16(0.0f);
            }
            // The model's top-k is score ordered. Reverse the physical order
            // here so this test proves that the direct path restores the old
            // ascending accumulation order rather than merely accepting an
            // already sorted fixture.
            for (int rank = 0; rank < selected_rows; ++rank) {
                direct_topk_data[(size_t) token * selected_rows + rank] =
                    token + 2 * (selected_rows - 1 - rank);
            }
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(kv, kv_data.data(), 0,
                                kv_data.size() * sizeof(float));
        ggml_backend_tensor_set(mask, mask_data.data(), 0,
                                mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            direct_mask, direct_mask_data.data(), 0,
            direct_mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            direct_topk, direct_topk_data.data(), 0,
            direct_topk_data.size() * sizeof(int32_t));

        const char * previous_serial =
            std::getenv("GGML_DS4_FA_SERIAL_INDEX_SCAN");
        const std::string previous_value = previous_serial
            ? previous_serial : "";
        std::vector<float> serial((size_t) ggml_nelements(output));
        std::vector<float> parallel(serial.size());
        std::vector<float> direct(serial.size());
        {
            setenv("GGML_DS4_FA_SERIAL_INDEX_SCAN", "1", 1);
            ScopedCudaGraphOverrides eager(
                /*disable_graphs=*/true,
                /*mmvq_max_ncols=*/0,
                /*skip_property_check=*/false);
            TEST_ASSERT_MSG(
                ggml_backend_graph_compute(backend, graph) ==
                    GGML_STATUS_SUCCESS,
                "serial indexed attention failed");
            ggml_backend_tensor_get(output, serial.data(), 0,
                                    serial.size() * sizeof(float));
        }
        {
            unsetenv("GGML_DS4_FA_SERIAL_INDEX_SCAN");
            ScopedCudaGraphOverrides eager(
                /*disable_graphs=*/true,
                /*mmvq_max_ncols=*/0,
                /*skip_property_check=*/false);
            TEST_ASSERT_MSG(
                ggml_backend_graph_compute(backend, graph) ==
                    GGML_STATUS_SUCCESS,
                "parallel indexed attention failed");
            ggml_backend_tensor_get(output, parallel.data(), 0,
                                    parallel.size() * sizeof(float));
            ggml_backend_tensor_get(direct_output, direct.data(), 0,
                                    direct.size() * sizeof(float));
        }
        if (previous_serial) {
            setenv("GGML_DS4_FA_SERIAL_INDEX_SCAN",
                   previous_value.c_str(), 1);
        } else {
            unsetenv("GGML_DS4_FA_SERIAL_INDEX_SCAN");
        }
        for (size_t i = 0; i < serial.size(); ++i) {
            TEST_ASSERT_MSG(
                nearly_equal(serial[i], parallel[i], 1.0e-6f, 1.0e-6f),
                "parallel index scan changed attention output");
            TEST_ASSERT_MSG(
                serial[i] == direct[i],
                "direct top-k changed attention output");
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_saved_raw_rows_replay_gpu() {
    std::fprintf(stderr, "  test_ds4_saved_raw_rows_replay_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only replay qualification)\n");
    return;
#endif
    auto * backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    constexpr int dim = 512, ring_rows = 128;
    int passed = 0, cases = 0;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int width = 2; width <= 5; ++width) {
            auto * ctx = make_test_context(4u << 20);
            TEST_ASSERT(ctx != nullptr);
            if (!ctx) continue;
            auto * ring = ggml_new_tensor_2d(ctx, type, dim, ring_rows);
            auto * read_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width);
            auto * write_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, width);
            auto * replacement = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, width);
            for (auto * input : {ring, read_rows, write_rows, replacement}) {
                ggml_set_input(input);
            }
            auto * saved = deepseek4_preserve_raw_rows(ctx, ring, read_rows);
            TEST_ASSERT(saved->type == type);
            ggml_set_output(saved);
            auto * graph = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(graph, saved);
            auto * updated = ggml_set_rows(ctx, ring, replacement, write_rows);
            ggml_set_output(updated);
            ggml_build_forward_expand(graph, updated);
            auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
            TEST_ASSERT(allocated);
            if (allocated) {
                std::vector<float> original((size_t) dim * ring_rows);
                for (int r = 0; r < ring_rows; ++r) {
                    for (int d = 0; d < dim; ++d) {
                        original[(size_t) r * dim + d] = (float) r + (d % 4) * 0.25f;
                    }
                }
                std::vector<ggml_fp16_t> original_f16(original.size());
                std::transform(original.begin(), original.end(), original_f16.begin(), ggml_fp32_to_fp16);
                std::vector<float> new_values((size_t) dim * width, -32.0f);
                std::vector<int32_t> reads(width);
                std::vector<int64_t> writes(width);
                for (int position : {124, 124, 127, 128, 132, 255, 7680, 131072, 124}) {
                    for (int t = 0; t < width; ++t) reads[t] = (position + t) % ring_rows;
                    std::copy(reads.begin(), reads.end(), writes.begin());
                    ggml_backend_tensor_set(ring,
                        type == GGML_TYPE_F16 ? (const void *) original_f16.data() : original.data(),
                        0, ggml_nbytes(ring));
                    ggml_backend_tensor_set(read_rows, reads.data(), 0, ggml_nbytes(read_rows));
                    ggml_backend_tensor_set(write_rows, writes.data(), 0, ggml_nbytes(write_rows));
                    ggml_backend_tensor_set(replacement, new_values.data(), 0, ggml_nbytes(replacement));
                    ScopedCudaGraphOverrides replay(
                        /*disable_graphs=*/false, /*mmvq_max_ncols=*/0,
                        /*skip_property_check=*/true);
                    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
                    std::vector<float> actual((size_t) dim * width), actual_ring(original.size());
                    if (ok && type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> half_saved(actual.size()), half_ring(actual_ring.size());
                        ggml_backend_tensor_get(saved, half_saved.data(), 0, ggml_nbytes(saved));
                        ggml_backend_tensor_get(updated, half_ring.data(), 0, ggml_nbytes(updated));
                        std::transform(half_saved.begin(), half_saved.end(), actual.begin(), ggml_fp16_to_fp32);
                        std::transform(half_ring.begin(), half_ring.end(), actual_ring.begin(), ggml_fp16_to_fp32);
                    } else if (ok) {
                        ggml_backend_tensor_get(saved, actual.data(), 0, ggml_nbytes(saved));
                        ggml_backend_tensor_get(updated, actual_ring.data(), 0, ggml_nbytes(updated));
                    }
                    for (int t = 0; t < width && ok; ++t) {
                        for (int d = 0; d < dim; ++d) {
                            ok &= actual[(size_t) t * dim + d] == original[(size_t) reads[t] * dim + d];
                        }
                    }
                    for (int r = 0; r < ring_rows && ok; ++r) {
                        const bool replaced = std::find(reads.begin(), reads.end(), r) != reads.end();
                        for (int d = 0; d < dim; ++d) {
                            ok &= actual_ring[(size_t) r * dim + d] ==
                                (replaced ? -32.0f : original[(size_t) r * dim + d]);
                        }
                    }
                    ++cases;
                    passed += ok;
                    if (!ok) {
                        std::fprintf(stderr, " FAIL q=%d type=%s pos=%d;",
                                     width, ggml_type_name(type), position);
                    }
                }
            }
            ggml_backend_cuda_graph_invalidate_range(
                backend, ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
            ggml_gallocr_free(alloc);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
    std::fprintf(stderr, " %d/%d cases passed\n", passed, cases);
    TEST_ASSERT_MSG(cases == 72 && passed == cases, "cached verifier saved rows from a stale ring position");
}

static bool run_ds4_preserved_raw_rows_case(
        ggml_backend_t backend, int width, int compressed_rows,
        bool visible_suffix, ggml_type kv_type, bool direct, int replays = 1) {
    constexpr int dim = 512, heads = 64, raw_rows = 128, top_k = 512;
    const int saved = width > 1 ? width : 0;
    const int rows = raw_rows + compressed_rows + saved;
    ggml_context * ctx = make_test_context(4u << 20);
    if (!ctx) return false;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, width, heads);
    auto * kv = ggml_new_tensor_3d(ctx, kv_type, dim, rows, 1);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, width);
    auto * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, width);
    for (auto * input : {q, kv, mask, topk}) ggml_set_input(input);
    auto * selected = deepseek4_indexed_attention_rows(
        ctx, topk, compressed_rows, saved);
    auto * indexed_mask = ggml_ds4_indexer_mask(ctx, mask, selected, raw_rows);
    ggml_set_output(indexed_mask);
    auto * result = ggml_flash_attn_ext(ctx, q, kv, kv,
        ggml_cast(ctx, direct ? mask : indexed_mask, GGML_TYPE_F16),
        1.0f / std::sqrt(float(dim)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(result, GGML_PREC_F32);
    ggml_flash_attn_ext_set_ds4_sparse(result, raw_rows, raw_rows,
                                     -(int) selected->ne[0], 32);
    if (direct) ggml_flash_attn_ext_set_ds4_indexer_topk(result, selected);
    ggml_set_output(result);
    auto * graph = ggml_new_graph_custom(ctx, 128, false);
    ggml_build_forward_expand(graph, indexed_mask);
    ggml_build_forward_expand(graph, result);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_backend_supports_op(backend, result) &&
              ggml_gallocr_alloc_graph(alloc, graph);
    if (ok) {
        std::vector<float> qdata((size_t) dim * width * heads, 0.0f);
        std::vector<float> kvdata((size_t) dim * rows, 0.0f);
        for (int r = 0; r < rows; ++r) {
            kvdata[(size_t) dim * r] = r < raw_rows + compressed_rows ? 0.25f : 1.25f;
        }
        std::vector<float> maskdata((size_t) rows * width, -1.0e30f);
        std::vector<int32_t> iddata((size_t) top_k * width);
        for (int t = 0; t < width; ++t) {
            float * col = maskdata.data() + (size_t) t * rows;
            std::fill(col, col + raw_rows, 0.0f);
            if (visible_suffix) {
                // Later lanes overwrite these ring slots; earlier lanes need
                // their saved values, while the future writes stay hidden.
                for (int r = t + 1; r < width; ++r) col[r] = -1.0e30f;
                for (int s = t + 1; s < saved; ++s) col[raw_rows + compressed_rows + s] = 0.0f;
            }
            for (int c = 0; c < top_k; ++c) {
                // Non-monotone, separated indices exercise sorting and both
                // mask scanners. Some selected rows remain causally hidden.
                const int row = (29 * c + 17 * t) % compressed_rows;
                if (c < top_k - t % 3) col[raw_rows + row] = 0.0f;
                iddata[(size_t) t * top_k + c] = row;
            }
        }
        std::vector<ggml_fp16_t> half;
        if (kv_type == GGML_TYPE_F16) {
            half.resize(kvdata.size());
            std::transform(kvdata.begin(), kvdata.end(), half.begin(), ggml_fp32_to_fp16);
        }
        for (int replay = 0; ok && replay < replays; ++replay) {
            // Gallocr may reuse an input's storage after its last consumer.
            // Refresh fixture inputs on every launch, as the caller must.
            ggml_backend_tensor_set(q, qdata.data(), 0, ggml_nbytes(q));
            if (kv_type == GGML_TYPE_F16) {
                ggml_backend_tensor_set(kv, half.data(), 0, ggml_nbytes(kv));
            } else {
                ggml_backend_tensor_set(kv, kvdata.data(), 0, ggml_nbytes(kv));
            }
            ggml_backend_tensor_set(mask, maskdata.data(), 0, ggml_nbytes(mask));
            ggml_backend_tensor_set(topk, iddata.data(), 0, ggml_nbytes(topk));
            ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
            if (ok) {
                std::vector<float> actual(ggml_nelements(result)), actual_mask(maskdata.size());
                ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
                ggml_backend_tensor_get(indexed_mask, actual_mask.data(), 0, ggml_nbytes(indexed_mask));
                for (int t = 0; t < width; ++t) {
                    // Zero queries give equal attention weights. Keeping the saved
                    // suffix replaces exactly the hidden future ring slots.
                    const int visible = visible_suffix ? std::max(0, saved - t - 1) : 0;
                    const float expected = 0.25f + float(visible) / (raw_rows + top_k - t % 3);
                    for (int h = 0; h < heads; ++h) {
                        for (int d = 0; d < dim; ++d) {
                            const float value = actual[((size_t) t * heads + h) * dim + d];
                            const float reference = d == 0 ? expected : 0.0f;
                            const bool matches = std::isfinite(value) &&
                                std::abs(value - reference) < 1.0e-6f;
                            if (ok && !matches) {
                                std::fprintf(stderr,
                                    " saved-row output mismatch replay=%d token=%d head=%d dim=%d actual=%.9g expected=%.9g\n",
                                    replay, t, h, d, value, reference);
                            }
                            ok &= matches;
                        }
                    }
                    for (int r = 0; r < rows; ++r) {
                        const size_t at = (size_t) t * rows + r;
                        const bool matches = (actual_mask[at] > -1.0e20f) == (maskdata[at] > -1.0e20f);
                        if (ok && !matches) {
                            std::fprintf(stderr,
                                " saved-row mask mismatch replay=%d token=%d row=%d actual=%.9g expected=%.9g\n",
                                replay, t, r, actual_mask[at], maskdata[at]);
                        }
                        ok &= matches;
                    }
                }
            }
        }
    }
    if (!ok) std::fprintf(stderr, " saved-row FAIL q=%d comp=%d visible=%d kv=%s direct=%d\n",
                          width, compressed_rows, visible_suffix, ggml_type_name(kv_type), direct);
    ggml_backend_cuda_graph_invalidate_range(
        backend, ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok;
}

static void test_ds4_preserved_raw_rows_gpu() {
    std::fprintf(stderr, "  test_ds4_preserved_raw_rows_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only indexed attention)\n");
    return;
#endif
    auto * backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    int passed = 0, cases = 0;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        for (int comp : {2048, 30720}) {
            for (int width = 1; width <= 5; ++width) {
                for (bool visible : {false, true}) {
                    for (bool direct : {false, true}) {
                        ++cases;
                        passed += run_ds4_preserved_raw_rows_case(backend, width, comp, visible, type, direct);
                    }
                }
            }
        }
    }
    std::fprintf(stderr, " %d/%d cases passed\n", passed, cases);
    TEST_ASSERT_MSG(passed == cases, "indexed attention lost saved raw KV rows or exposed future rows");
    // CI exposed an intermittent failure in this long-context, multi-wave
    // shape. Exercise repeated launches/replays without relaxing parity.
    TEST_ASSERT_MSG(run_ds4_preserved_raw_rows_case(
        backend, 5, 30720, true, GGML_TYPE_F16, false, 128),
        "indexed attention saved-row replay stress failed");
    ggml_backend_free(backend);
}

static void test_ds4_flash_attention_segmented_kv_gpu(bool benchmark = false) {
    std::fprintf(stderr,
                 "  test_ds4_flash_attention_segmented_kv_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only contract)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int n_heads = 64;
    constexpr int n_tokens = 4;
    constexpr int raw_rows = 128;
    constexpr int raw_window = 128;
    const int compressed_rows = benchmark ? 30720 : 1024;
    constexpr int preserved_tail_rows = 4;
    constexpr int selected_rows = 512;
    constexpr int selected_compressed_rows =
        selected_rows - preserved_tail_rows;
    const int n_kv =
        raw_rows + compressed_rows + preserved_tail_rows;

    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_tokens, n_heads);
    ggml_tensor * raw = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, raw_rows, 1);
    ggml_tensor * compressed = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, compressed_rows, 1);
    ggml_tensor * preserved_tail = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, preserved_tail_rows, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);

    ggml_tensor * materialized = ggml_concat(ctx, raw, compressed, 1);
    materialized = ggml_concat(ctx, materialized, preserved_tail, 1);
    ggml_tensor * reference = ggml_flash_attn_ext(
        ctx, q, materialized, materialized, mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        reference, raw_rows, raw_window, -selected_rows, 1);

    ggml_tensor * segmented = ggml_flash_attn_ext(
        ctx, q, raw, raw, mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        segmented, raw_rows, raw_window, -selected_rows, 1);
    ggml_flash_attn_ext_set_ds4_kv_segments(
        segmented, compressed, preserved_tail);

    ggml_set_output(reference);
    ggml_set_output(segmented);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, reference),
                    "GPU rejected materialized indexed attention");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, segmented),
                    "GPU rejected segmented indexed attention");

    ggml_cgraph * reference_graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(reference_graph, reference);
    ggml_cgraph * segmented_graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(segmented_graph, segmented);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, segmented);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "segmented KV graph allocation failed");
    if (allocated) {
        std::vector<float> q_data(
            (size_t) head_dim * n_tokens * n_heads);
        std::vector<ggml_fp16_t> raw_data(
            (size_t) head_dim * raw_rows);
        std::vector<ggml_fp16_t> compressed_data(
            (size_t) head_dim * compressed_rows);
        std::vector<ggml_fp16_t> preserved_tail_data(
            (size_t) head_dim * preserved_tail_rows);
        std::vector<ggml_fp16_t> mask_data(
            (size_t) n_kv * n_tokens,
            ggml_fp32_to_fp16(-1.0e30f));
        TestLcg rng(0x6b8b4567u);
        for (float & value : q_data) {
            value = 0.5f * rng.next();
        }
        for (ggml_fp16_t & value : raw_data) {
            value = ggml_fp32_to_fp16(0.5f * rng.next());
        }
        for (ggml_fp16_t & value : compressed_data) {
            value = ggml_fp32_to_fp16(0.5f * rng.next());
        }
        for (ggml_fp16_t & value : preserved_tail_data) {
            value = ggml_fp32_to_fp16(0.5f * rng.next());
        }
        for (int token = 0; token < n_tokens; ++token) {
            ggml_fp16_t * token_mask =
                mask_data.data() + (size_t) token * n_kv;
            for (int row = 0; row < raw_rows; ++row) {
                token_mask[row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int rank = 0; rank < selected_compressed_rows; ++rank) {
                const int row =
                    (rank * 509 + token * 131) % compressed_rows;
                token_mask[raw_rows + row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int row = 0; row < preserved_tail_rows; ++row) {
                token_mask[raw_rows + compressed_rows + row] =
                    ggml_fp32_to_fp16(0.0f);
            }
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(raw, raw_data.data(), 0,
                                raw_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            compressed, compressed_data.data(), 0,
            compressed_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            preserved_tail, preserved_tail_data.data(), 0,
            preserved_tail_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(mask, mask_data.data(), 0,
                                mask_data.size() * sizeof(ggml_fp16_t));

        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        ScopedEnvVar split_kv_guard("GGML_CUDA_MLA_SPLIT_KV");
        setenv("GGML_CUDA_MLA_SPLIT_KV", "1", 1);
        const bool computed =
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        TEST_ASSERT_MSG(computed, "segmented KV graph compute failed");
        if (computed) {
            std::vector<float> reference_data(
                (size_t) ggml_nelements(reference));
            std::vector<float> segmented_data(reference_data.size());
            ggml_backend_tensor_get(
                reference, reference_data.data(), 0,
                reference_data.size() * sizeof(float));
            ggml_backend_tensor_get(
                segmented, segmented_data.data(), 0,
                segmented_data.size() * sizeof(float));
            TEST_ASSERT_MSG(
                std::memcmp(reference_data.data(), segmented_data.data(),
                            reference_data.size() * sizeof(float)) == 0,
                "segmented KV changed indexed attention bytes");

        }
        if (computed && benchmark) {
            constexpr int warmup = 5;
            constexpr int iterations = 40;
            for (int i = 0; i < warmup; ++i) {
                TEST_ASSERT(
                    ggml_backend_graph_compute(backend, reference_graph) ==
                    GGML_STATUS_SUCCESS);
                TEST_ASSERT(
                    ggml_backend_graph_compute(backend, segmented_graph) ==
                    GGML_STATUS_SUCCESS);
            }
            double reference_ms = 0.0;
            double segmented_ms = 0.0;
            for (int i = 0; i < iterations; ++i) {
                auto started = TestClock::now();
                TEST_ASSERT(
                    ggml_backend_graph_compute(backend, reference_graph) ==
                    GGML_STATUS_SUCCESS);
                reference_ms += elapsed_ms(started, TestClock::now());
                started = TestClock::now();
                TEST_ASSERT(
                    ggml_backend_graph_compute(backend, segmented_graph) ==
                    GGML_STATUS_SUCCESS);
                segmented_ms += elapsed_ms(started, TestClock::now());
            }
            std::fprintf(
                stderr,
                " rows=%d materialized=%.1fus segmented=%.1fus speedup=%.2fx",
                n_kv, 1000.0 * reference_ms / iterations,
                1000.0 * segmented_ms / iterations,
                reference_ms / segmented_ms);
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// Lane rows (ggml_flash_attn_ext_set_ds4_lane_rows): one split-KV op over
// several single-token lanes of one raw ring must equal, byte for byte, one
// op per lane over that lane's own ring state (the old ring with the rows of
// lanes 0..t written), with per-lane masks and selections.
static bool run_ds4_lane_rows_case(ggml_backend_t backend, int lanes, int first_row,
                                   int compressed_rows, bool identity, uint32_t seed) {
    constexpr int head_dim = 512;
    constexpr int n_heads = 64;
    constexpr int raw_rows = 128;
    const int selected = identity ? compressed_rows : 512;
    const int n_kv = raw_rows + compressed_rows;
    ggml_context * ctx = make_test_context(8u << 20);
    if (!ctx) return false;

    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, n_heads, lanes);
    ggml_tensor * ring = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_dim, raw_rows);
    ggml_tensor * lane_kv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_dim, lanes);
    ggml_tensor * ring_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, lanes);
    ggml_tensor * comp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_dim, compressed_rows);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, lanes);
    ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selected, lanes);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_heads);
    ggml_tensor * comp_head = ggml_view_2d(ctx, comp, head_dim, compressed_rows - 1, comp->nb[1], 0);
    ggml_tensor * comp_tail = ggml_view_2d(ctx, comp, head_dim, 1, comp->nb[1],
                                           (size_t) (compressed_rows - 1) * comp->nb[1]);
    const float scale = 1.0f / std::sqrt((float) head_dim);
    auto make_op = [&](ggml_tensor * q_lanes, ggml_tensor * k, ggml_tensor * m, ggml_tensor * sel) {
        ggml_tensor * op = ggml_flash_attn_ext(
            ctx, ggml_permute(ctx, q_lanes, 0, 2, 1, 3), k, k, m, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(op, sinks);
        ggml_flash_attn_ext_set_prec(op, GGML_PREC_F32);
        ggml_flash_attn_ext_set_ds4_sparse(op, raw_rows, raw_rows, -selected, 32);
        ggml_flash_attn_ext_set_ds4_kv_segments(op, comp_head, comp_tail);
        ggml_flash_attn_ext_set_ds4_indexer_topk(op, sel);
        return op;
    };
    ggml_tensor * batched = make_op(q, ring, mask, topk);
    ggml_flash_attn_ext_set_ds4_lane_rows(batched, ring_rows, lane_kv);
    ggml_set_output(batched);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, batched);
    std::vector<ggml_tensor *> lane_q(lanes), lane_ring(lanes), lane_mask(lanes),
        lane_topk(lanes), lane_ref(lanes);
    bool supported = ggml_backend_supports_op(backend, batched);
    for (int t = 0; t < lanes; ++t) {
        lane_q[t] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, n_heads, 1);
        lane_ring[t] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_dim, raw_rows);
        lane_mask[t] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
        lane_topk[t] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selected, 1);
        lane_ref[t] = make_op(lane_q[t], lane_ring[t], lane_mask[t], lane_topk[t]);
        ggml_set_output(lane_ref[t]);
        supported = supported && ggml_backend_supports_op(backend, lane_ref[t]);
        ggml_build_forward_expand(graph, lane_ref[t]);
    }
    if (!supported) {
        std::fprintf(stderr, " [lane rows unsupported]");
        ggml_free(ctx);
        return false;
    }
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(alloc, graph);
    if (ok) {
        TestLcg rng(seed);
        std::vector<float> q_data((size_t) head_dim * n_heads * lanes);
        for (float & v : q_data) v = 0.5f * rng.next();
        std::vector<ggml_fp16_t> ring_data((size_t) head_dim * raw_rows);
        for (ggml_fp16_t & v : ring_data) v = ggml_fp32_to_fp16(0.5f * rng.next());
        std::vector<ggml_fp16_t> lane_data((size_t) head_dim * lanes);
        for (ggml_fp16_t & v : lane_data) v = ggml_fp32_to_fp16(0.5f * rng.next());
        std::vector<ggml_fp16_t> comp_data((size_t) head_dim * compressed_rows);
        for (ggml_fp16_t & v : comp_data) v = ggml_fp32_to_fp16(0.5f * rng.next());
        std::vector<float> sink_data(n_heads);
        for (float & v : sink_data) v = rng.next();
        std::vector<int32_t> rows(lanes);
        for (int j = 0; j < lanes; ++j) rows[j] = (first_row + j) % raw_rows;
        // Before the ring wraps, rows past the lane's own are unwritten.
        const bool wrapped = first_row + lanes > raw_rows || first_row >= raw_rows - 1;
        std::vector<ggml_fp16_t> mask_data((size_t) n_kv * lanes, ggml_fp32_to_fp16(0.0f));
        std::vector<int32_t> topk_data((size_t) selected * lanes);
        for (int t = 0; t < lanes; ++t) {
            ggml_fp16_t * m = mask_data.data() + (size_t) t * n_kv;
            if (!wrapped) {
                for (int r = rows[t] + 1; r < raw_rows; ++r) m[r] = ggml_fp32_to_fp16(-1.0e30f);
            }
            const int visible = compressed_rows - (lanes - 1 - t);
            for (int c = visible; c < compressed_rows; ++c) {
                m[raw_rows + c] = ggml_fp32_to_fp16(-1.0e30f);
            }
            int32_t * s = topk_data.data() + (size_t) t * selected;
            for (int i = 0; i < selected; ++i) {
                s[i] = identity ? i : (int32_t) (((int64_t) i * 7919 + t * 131) % compressed_rows);
            }
        }
        ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(ring, ring_data.data(), 0, ring_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(lane_kv, lane_data.data(), 0, lane_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(ring_rows, rows.data(), 0, rows.size() * sizeof(int32_t));
        ggml_backend_tensor_set(comp, comp_data.data(), 0, comp_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(topk, topk_data.data(), 0, topk_data.size() * sizeof(int32_t));
        ggml_backend_tensor_set(sinks, sink_data.data(), 0, sink_data.size() * sizeof(float));
        for (int t = 0; t < lanes; ++t) {
            ggml_backend_tensor_set(lane_q[t], q_data.data() + (size_t) t * head_dim * n_heads, 0,
                                    (size_t) head_dim * n_heads * sizeof(float));
            std::vector<ggml_fp16_t> own = ring_data;
            for (int j = 0; j <= t; ++j) {
                std::memcpy(own.data() + (size_t) rows[j] * head_dim,
                            lane_data.data() + (size_t) j * head_dim, head_dim * sizeof(ggml_fp16_t));
            }
            ggml_backend_tensor_set(lane_ring[t], own.data(), 0, own.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lane_mask[t], mask_data.data() + (size_t) t * n_kv, 0,
                                    (size_t) n_kv * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(lane_topk[t], topk_data.data() + (size_t) t * selected, 0,
                                    (size_t) selected * sizeof(int32_t));
        }
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        if (ok) {
            std::vector<float> all((size_t) head_dim * n_heads * lanes);
            ggml_backend_tensor_get(batched, all.data(), 0, all.size() * sizeof(float));
            for (int t = 0; t < lanes && ok; ++t) {
                std::vector<float> one((size_t) head_dim * n_heads);
                ggml_backend_tensor_get(lane_ref[t], one.data(), 0, one.size() * sizeof(float));
                ok = std::memcmp(one.data(), all.data() + (size_t) t * head_dim * n_heads,
                                 one.size() * sizeof(float)) == 0;
                if (!ok) {
                    std::fprintf(stderr, " [lanes=%d first=%d comp=%d %s: lane %d differs]",
                                 lanes, first_row, compressed_rows,
                                 identity ? "identity" : "top-k", t);
                }
            }
        }
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok;
}

static void test_ds4_flash_attention_lane_rows_gpu() {
    std::fprintf(stderr, "  test_ds4_flash_attention_lane_rows_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only contract)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    ScopedCudaGraphOverrides eager(
        /*disable_graphs=*/true, /*mmvq_max_ncols=*/0, /*skip_property_check=*/false);
    ScopedEnvVar split_kv_guard("GGML_CUDA_MLA_SPLIT_KV");
    ScopedEnvVar split_count_guard("GGML_CUDA_MLA_SPLIT_KV_COUNT");
    setenv("GGML_CUDA_MLA_SPLIT_KV", "1", 1);
    int cases = 0;
    int passed = 0;
    for (const char * splits : {"4", "8"}) {
        setenv("GGML_CUDA_MLA_SPLIT_KV_COUNT", splits, 1);
        for (int lanes : {2, 5}) {
            for (int first_row : {3, 125, 126}) {
                for (bool identity : {true, false}) {
                    const int compressed_rows = identity ? 384 : 1408;
                    ++cases;
                    passed += run_ds4_lane_rows_case(
                        backend, lanes, first_row, compressed_rows, identity,
                        0x1234567u + (uint32_t) (cases * 977)) ? 1 : 0;
                }
            }
        }
    }
    std::fprintf(stderr, " %d/%d cases", passed, cases);
    TEST_ASSERT_MSG(passed == cases, "lane-row attention differs from per-lane attention");
    std::fprintf(stderr, passed == cases ? " ok\n" : " FAIL\n");
}

static void test_ds4_flash_attention_ratio4_maskless_gpu() {
    std::fprintf(stderr,
                 "  test_ds4_flash_attention_ratio4_maskless_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only candidate)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int n_heads = 64;
    // Keep the compressed interval small enough for the compact grouped
    // reference path. This makes GGML_CUDA_MLA_DENSE_WMMA select the actual
    // matrix-core kernel instead of silently falling through to the same
    // implementation for both sides of the comparison.
    constexpr int kv_start = 4096;
    constexpr int n_tokens = 129;
    constexpr int raw_window = 128;
    constexpr int prior_rows = raw_window;
    constexpr int raw_rows = prior_rows + n_tokens;
    constexpr int selected_rows = 512;
    constexpr int n_comp_rows = (kv_start + n_tokens) / 4;
    constexpr int n_kv = raw_rows + n_comp_rows;

    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_tokens, n_heads);
    ggml_tensor * kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, n_kv, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);
    constexpr int window_prior = raw_window;
    constexpr int window_rows = window_prior + n_tokens;
    ggml_tensor * window_kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, window_rows, 1);
    ggml_tensor * window_mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, window_rows, n_tokens);
    ggml_tensor * causal_mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * topk = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, selected_rows, n_tokens);
    ggml_tensor * reference = ggml_flash_attn_ext(
        ctx, q, kv, kv, mask, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        reference, raw_rows, raw_window, 0, 1);
    ggml_tensor * candidate = ggml_flash_attn_ext(
        ctx, q, kv, kv, mask, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        candidate, raw_rows, raw_window, -selected_rows, 1);
    ggml_flash_attn_ext_set_ds4_indexer_topk(candidate, topk);
    ggml_tensor * maskless = ggml_flash_attn_ext(
        ctx, q, kv, kv, nullptr, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        maskless, raw_rows, raw_window, -selected_rows, 1);
    ggml_flash_attn_ext_set_ds4_indexer_topk(maskless, topk);
    ggml_tensor * window_reference = ggml_flash_attn_ext(
        ctx, q, window_kv, window_kv, window_mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        window_reference, window_rows, raw_window, 0, 1);
    ggml_tensor * window_maskless = ggml_flash_attn_ext(
        ctx, q, window_kv, window_kv, nullptr,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        window_maskless, window_rows, raw_window, 0, 1);
    ggml_tensor * causal_reference = ggml_flash_attn_ext(
        ctx, q, kv, kv, causal_mask,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        causal_reference, raw_rows, raw_window, selected_rows, 32);
    ggml_tensor * causal_maskless = ggml_flash_attn_ext(
        ctx, q, kv, kv, nullptr,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        causal_maskless, raw_rows, raw_window, selected_rows, 32);
    // Causal layout and fused RoPE are independent; exercise configuration in
    // this order so either public setter remains safe to call first.
    ggml_flash_attn_ext_set_ds4_causal_ratio(causal_maskless, 4);
    for (ggml_tensor * output : {reference, candidate, maskless}) {
        ggml_flash_attn_ext_set_ds4_inverse_rope(
            output, kv_start, 10000.0f, 1.0f, 0.0f, 1.0f,
            32.0f, 1.0f, 163840, false);
    }
    for (ggml_tensor * output : {window_reference, window_maskless}) {
        ggml_flash_attn_ext_set_ds4_inverse_rope(
            output, kv_start, 10000.0f, 1.0f, 0.0f, 1.0f,
            32.0f, 1.0f, 163840, false);
    }
    ggml_flash_attn_ext_set_ds4_causal_ratio(window_maskless, 1);
    for (ggml_tensor * output : {causal_reference, causal_maskless}) {
        ggml_flash_attn_ext_set_ds4_inverse_rope(
            output, kv_start, 10000.0f, 1.0f, 0.0f, 1.0f,
            32.0f, 1.0f, 163840, false);
    }
    ggml_set_output(reference);
    ggml_set_output(candidate);
    ggml_set_output(maskless);
    ggml_set_output(window_reference);
    ggml_set_output(window_maskless);
    ggml_set_output(causal_reference);
    ggml_set_output(causal_maskless);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, reference),
                    "GPU rejected compact F16 attention reference");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, candidate),
                    "GPU rejected streaming F16 attention candidate");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, maskless),
                    "GPU rejected analytic ratio-4 attention candidate");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, window_reference),
                    "GPU rejected sliding-window attention reference");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, window_maskless),
                    "GPU rejected analytic sliding-window attention");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, causal_reference),
                    "GPU rejected sparse causal attention reference");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, causal_maskless),
                    "GPU rejected analytic sparse causal attention");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, candidate);
    ggml_build_forward_expand(graph, maskless);
    ggml_build_forward_expand(graph, window_reference);
    ggml_build_forward_expand(graph, window_maskless);
    ggml_build_forward_expand(graph, causal_reference);
    ggml_build_forward_expand(graph, causal_maskless);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "streaming top-k graph allocation failed");
    if (allocated) {
        std::vector<float> q_data(
            (size_t) head_dim * n_tokens * n_heads);
        std::vector<ggml_fp16_t> kv_data((size_t) head_dim * n_kv);
        std::vector<ggml_fp16_t> mask_data(
            (size_t) n_kv * n_tokens, ggml_fp32_to_fp16(-1.0e30f));
        std::vector<ggml_fp16_t> window_kv_data(
            (size_t) head_dim * window_rows);
        std::vector<ggml_fp16_t> window_mask_data(
            (size_t) window_rows * n_tokens,
            ggml_fp32_to_fp16(-1.0e30f));
        std::vector<ggml_fp16_t> causal_mask_data(
            (size_t) n_kv * n_tokens,
            ggml_fp32_to_fp16(-1.0e30f));
        std::vector<int32_t> topk_data(
            (size_t) selected_rows * n_tokens);
        TestLcg rng(0x91e10da5u);
        for (float & value : q_data) {
            value = 1.5f * rng.next();
        }
        for (ggml_fp16_t & value : kv_data) {
            value = ggml_fp32_to_fp16(1.5f * rng.next());
        }
        for (ggml_fp16_t & value : window_kv_data) {
            value = ggml_fp32_to_fp16(1.5f * rng.next());
        }
        for (int token = 0; token < n_tokens; ++token) {
            ggml_fp16_t * token_mask =
                mask_data.data() + (size_t) token * n_kv;
            const int raw_first = std::max(
                0, prior_rows + token - raw_window + 1);
            const int raw_last = prior_rows + token;
            for (int row = raw_first; row <= raw_last; ++row) {
                token_mask[row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int rank = 0; rank < selected_rows; ++rank) {
                const int row =
                    (token * 17 + selected_rows - 1 - rank) % n_comp_rows;
                topk_data[(size_t) token * selected_rows + rank] = row;
                if (row < (kv_start + token + 1) / 4) {
                    token_mask[raw_rows + row] =
                        ggml_fp32_to_fp16(0.0f);
                }
            }
            ggml_fp16_t * window_token_mask =
                window_mask_data.data() + (size_t) token * window_rows;
            const int window_first = std::max(
                0, window_prior + token - raw_window + 1);
            const int window_last = window_prior + token;
            for (int row = window_first; row <= window_last; ++row) {
                window_token_mask[row] = ggml_fp32_to_fp16(0.0f);
            }
            ggml_fp16_t * causal_token_mask =
                causal_mask_data.data() + (size_t) token * n_kv;
            for (int row = raw_first; row <= raw_last; ++row) {
                causal_token_mask[row] = ggml_fp32_to_fp16(0.0f);
            }
            const int visible_comp = (kv_start + token + 1) / 4;
            for (int row = 0; row < visible_comp; ++row) {
                causal_token_mask[raw_rows + row] =
                    ggml_fp32_to_fp16(0.0f);
            }
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(kv, kv_data.data(), 0,
                                kv_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(mask, mask_data.data(), 0,
                                mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            window_kv, window_kv_data.data(), 0,
            window_kv_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            window_mask, window_mask_data.data(), 0,
            window_mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            causal_mask, causal_mask_data.data(), 0,
            causal_mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(topk, topk_data.data(), 0,
                                topk_data.size() * sizeof(int32_t));

        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        ScopedEnvVar dense_wmma_guard("GGML_CUDA_MLA_DENSE_WMMA");
        setenv("GGML_CUDA_MLA_DENSE_WMMA", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "streaming top-k attention graph failed");
        std::vector<float> reference_data(
            (size_t) ggml_nelements(reference));
        std::vector<float> dense_wmma_data(reference_data.size());
        std::vector<float> candidate_data(reference_data.size());
        std::vector<float> maskless_data(reference_data.size());
        std::vector<float> window_reference_data(
            (size_t) ggml_nelements(window_reference));
        std::vector<float> window_maskless_reference_data(
            window_reference_data.size());
        std::vector<float> window_wmma_data(window_reference_data.size());
        std::vector<float> window_maskless_wmma_data(
            window_reference_data.size());
        std::vector<float> causal_reference_data(
            (size_t) ggml_nelements(causal_reference));
        std::vector<float> causal_maskless_data(causal_reference_data.size());
        ggml_backend_tensor_get(
            reference, reference_data.data(), 0,
            reference_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            window_reference, window_reference_data.data(), 0,
            window_reference_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            window_maskless, window_maskless_reference_data.data(), 0,
            window_maskless_reference_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            causal_reference, causal_reference_data.data(), 0,
            causal_reference_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            causal_maskless, causal_maskless_data.data(), 0,
            causal_maskless_data.size() * sizeof(float));

        setenv("GGML_CUDA_MLA_DENSE_WMMA", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "dense WMMA attention graph failed");
        ggml_backend_tensor_get(
            reference, dense_wmma_data.data(), 0,
            dense_wmma_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            candidate, candidate_data.data(), 0,
            candidate_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            maskless, maskless_data.data(), 0,
            maskless_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            window_reference, window_wmma_data.data(), 0,
            window_wmma_data.size() * sizeof(float));
        ggml_backend_tensor_get(
            window_maskless, window_maskless_wmma_data.data(), 0,
            window_maskless_wmma_data.size() * sizeof(float));

        bool finite = true;
        bool bounded = true;
        bool dense_bounded = true;
        double mean_abs = 0.0;
        double dense_mean_abs = 0.0;
        float max_abs = 0.0f;
        float dense_max_abs = 0.0f;
        float window_max_abs = 0.0f;
        float window_maskless_reference_max_abs = 0.0f;
        float window_maskless_wmma_max_abs = 0.0f;
        float causal_maskless_max_abs = 0.0f;
        for (size_t i = 0; i < reference_data.size(); ++i) {
            finite = finite && std::isfinite(candidate_data[i]);
            const float error = std::abs(
                reference_data[i] - candidate_data[i]);
            max_abs = std::max(max_abs, error);
            mean_abs += error;
            bounded = bounded && nearly_equal(
                reference_data[i], candidate_data[i], 5.0e-4f, 5.0e-4f);
            const float dense_error = std::abs(
                reference_data[i] - dense_wmma_data[i]);
            dense_max_abs = std::max(dense_max_abs, dense_error);
            dense_mean_abs += dense_error;
            dense_bounded = dense_bounded && nearly_equal(
                reference_data[i], dense_wmma_data[i], 5.0e-4f, 5.0e-4f);
            TEST_ASSERT_MSG(
                candidate_data[i] == maskless_data[i],
                "analytic ratio-4 visibility changed attention output");
        }
        bool window_reference_bounded = true;
        bool window_wmma_bounded = true;
        for (size_t i = 0; i < window_reference_data.size(); ++i) {
            window_reference_bounded = window_reference_bounded &&
                nearly_equal(window_reference_data[i],
                             window_maskless_reference_data[i],
                             5.0e-4f, 5.0e-4f);
            window_wmma_bounded = window_wmma_bounded &&
                nearly_equal(window_wmma_data[i],
                             window_maskless_wmma_data[i],
                             5.0e-4f, 5.0e-4f);
            window_maskless_reference_max_abs = std::max(
                window_maskless_reference_max_abs,
                std::abs(window_reference_data[i] -
                         window_maskless_reference_data[i]));
            window_maskless_wmma_max_abs = std::max(
                window_maskless_wmma_max_abs,
                std::abs(window_wmma_data[i] -
                         window_maskless_wmma_data[i]));
            window_max_abs = std::max(
                window_max_abs,
                std::abs(window_reference_data[i] - window_wmma_data[i]));
            dense_bounded = dense_bounded && nearly_equal(
                window_reference_data[i], window_wmma_data[i],
                5.0e-4f, 5.0e-4f);
        }
        bool causal_maskless_bounded = true;
        for (size_t i = 0; i < causal_reference_data.size(); ++i) {
            const float error = std::abs(
                causal_reference_data[i] - causal_maskless_data[i]);
            causal_maskless_max_abs = std::max(
                causal_maskless_max_abs, error);
            causal_maskless_bounded = causal_maskless_bounded &&
                causal_reference_data[i] == causal_maskless_data[i];
        }
        mean_abs /= reference_data.size();
        dense_mean_abs /= reference_data.size();
        std::fprintf(stderr,
                     " max_abs=%.3g mean_abs=%.3g dense_max_abs=%.3g"
                     " dense_mean_abs=%.3g window_max_abs=%.3g"
                     " window_maskless_ref_max_abs=%.3g"
                     " window_maskless_wmma_max_abs=%.3g"
                     " causal_maskless_max_abs=%.3g",
                     max_abs, mean_abs, dense_max_abs, dense_mean_abs,
                     window_max_abs, window_maskless_reference_max_abs,
                     window_maskless_wmma_max_abs,
                     causal_maskless_max_abs);
        TEST_ASSERT_MSG(finite,
                        "streaming top-k output must be finite");
        TEST_ASSERT_MSG(bounded,
                        "streaming top-k exceeded numeric smoke tolerance");
        TEST_ASSERT_MSG(dense_bounded,
                        "dense WMMA exceeded numeric smoke tolerance");
        TEST_ASSERT_MSG(
            window_reference_bounded,
            "analytic window changed grouped attention output");
        TEST_ASSERT_MSG(
            window_wmma_bounded,
            "analytic window changed WMMA attention output");
        TEST_ASSERT_MSG(
            causal_maskless_bounded,
            "analytic sparse causal visibility changed attention output");
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_flash_attention_sparse_value_skip_gpu(
        bool benchmark = false) {
    std::fprintf(stderr,
                 "  test_ds4_flash_attention_sparse_value_skip_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only candidate)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int n_heads = 64;
    constexpr int raw_window = 128;
    constexpr int selected_rows = 512;
    constexpr int compression_ratio = 128;
    const int n_tokens = benchmark ? 512 : 129;
    const int raw_rows = raw_window + n_tokens;
    int kv_start = benchmark ? 122880 : 8192;
    if (benchmark) {
        kv_start = bench_env_int(
            "GGML_DS4_BENCH_HIGH_RATIO_KV_START", kv_start);
    }
    const int n_comp_rows =
        (kv_start + n_tokens) / compression_ratio;
    const int n_kv = raw_rows + n_comp_rows;

    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_tokens, n_heads);
    ggml_tensor * kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, n_kv, 1);
    ggml_tensor * output = ggml_flash_attn_ext(
        ctx, q, kv, kv, nullptr,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_tensor * dense_reference = ggml_flash_attn_ext(
        ctx, q, kv, kv, nullptr,
        1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        output, raw_rows, raw_window, selected_rows, 32);
    ggml_flash_attn_ext_set_ds4_sparse(
        dense_reference, raw_rows, raw_window, 0, 32);
    for (ggml_tensor * candidate : {output, dense_reference}) {
        ggml_flash_attn_ext_set_ds4_causal_ratio(
            candidate, compression_ratio);
        ggml_flash_attn_ext_set_ds4_inverse_rope(
            candidate, kv_start, 10000.0f, 1.0f, 0.0f, 1.0f,
            32.0f, 1.0f, 163840, false);
    }
    ggml_set_output(output);
    ggml_set_output(dense_reference);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, output),
                    "GPU rejected sparse value-skip fixture");
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, dense_reference),
                    "GPU rejected dense high-ratio reference");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    ggml_cgraph * dense_graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(dense_graph, dense_reference);
    ggml_cgraph * allocation_graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(allocation_graph, output);
    ggml_build_forward_expand(allocation_graph, dense_reference);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, allocation_graph);
    TEST_ASSERT_MSG(allocated, "sparse value-skip graph allocation failed");
    if (allocated) {
        std::vector<float> q_data(
            (size_t) head_dim * n_tokens * n_heads);
        std::vector<ggml_fp16_t> kv_data((size_t) head_dim * n_kv);
        TestLcg rng(0xa341316cu);
        for (float & value : q_data) {
            value = rng.next();
        }
        for (ggml_fp16_t & value : kv_data) {
            value = ggml_fp32_to_fp16(rng.next());
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(kv, kv_data.data(), 0,
                                kv_data.size() * sizeof(ggml_fp16_t));

        ScopedEnvVar skip_guard("GGML_CUDA_MLA_SPARSE_VALUE_SKIP");
        ScopedEnvVar dense_ratio_guard("GGML_CUDA_MLA_DENSE_HIGH_RATIO");
        ScopedEnvVar dense_wmma_guard("GGML_CUDA_MLA_DENSE_WMMA");
        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        std::vector<float> reference((size_t) ggml_nelements(output));
        std::vector<float> candidate(reference.size());
        setenv("GGML_CUDA_MLA_DENSE_HIGH_RATIO", "0", 1);
        setenv("GGML_CUDA_MLA_DENSE_WMMA", "1", 1);
        setenv("GGML_CUDA_MLA_SPARSE_VALUE_SKIP", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "sparse envelope value pass failed");
        ggml_backend_tensor_get(output, reference.data(), 0,
                                reference.size() * sizeof(float));
        setenv("GGML_CUDA_MLA_SPARSE_VALUE_SKIP", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "sparse selected-block value pass failed");
        ggml_backend_tensor_get(output, candidate.data(), 0,
                                candidate.size() * sizeof(float));
        TEST_ASSERT_MSG(
            std::memcmp(reference.data(), candidate.data(),
                        reference.size() * sizeof(float)) == 0,
            "sparse value skipping changed attention bytes");
        std::vector<float> bypass_dense(reference.size());
        std::vector<float> explicit_dense(reference.size());
        setenv("GGML_CUDA_MLA_DENSE_HIGH_RATIO", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "dense high-ratio bypass failed");
        ggml_backend_tensor_get(output, bypass_dense.data(), 0,
                                bypass_dense.size() * sizeof(float));
        setenv("GGML_CUDA_MLA_DENSE_HIGH_RATIO", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, dense_graph) ==
                GGML_STATUS_SUCCESS,
            "dense high-ratio reference failed");
        ggml_backend_tensor_get(
            dense_reference, explicit_dense.data(), 0,
            explicit_dense.size() * sizeof(float));
        bool dense_bounded = true;
        for (size_t i = 0; i < bypass_dense.size(); ++i) {
            dense_bounded = dense_bounded && nearly_equal(
                bypass_dense[i], explicit_dense[i], 5.0e-4f, 5.0e-4f);
        }
        TEST_ASSERT_MSG(dense_bounded,
                        "dense high-ratio bypass exceeded tolerance");

        if (benchmark) {
            const auto measure_us = [&](int mode) {
                setenv("GGML_CUDA_MLA_SPARSE_VALUE_SKIP",
                       mode == 0 ? "0" : "1", 1);
                setenv("GGML_CUDA_MLA_DENSE_HIGH_RATIO",
                       mode == 2 ? "1" : "0", 1);
                constexpr int warmups = 3;
                constexpr int iterations = 20;
                for (int i = 0; i < warmups; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < iterations; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(
                    end - begin).count() / iterations;
            };
            constexpr int timing_rounds = 4;
            double envelope_us = 0.0;
            double selected_us = 0.0;
            double dense_us = 0.0;
            for (int round = 0; round < timing_rounds; ++round) {
                if (round % 3 == 0) {
                    envelope_us += measure_us(0);
                    selected_us += measure_us(1);
                    dense_us += measure_us(2);
                } else if (round % 3 == 1) {
                    selected_us += measure_us(1);
                    dense_us += measure_us(2);
                    envelope_us += measure_us(0);
                } else {
                    dense_us += measure_us(2);
                    envelope_us += measure_us(0);
                    selected_us += measure_us(1);
                }
            }
            envelope_us /= timing_rounds;
            selected_us /= timing_rounds;
            dense_us /= timing_rounds;
            std::fprintf(
                stderr,
                " comp=%d selected=%d envelope=%.1fus selected_only=%.1fus"
                " sparse_speedup=%.2fx dense=%.1fus dense_speedup=%.2fx",
                n_comp_rows, selected_rows, envelope_us, selected_us,
                envelope_us / selected_us, dense_us,
                envelope_us / dense_us);
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_flash_attention_streaming_topk_gpu(
        bool benchmark = false) {
    std::fprintf(stderr,
                 "  test_ds4_flash_attention_streaming_topk_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only candidate)\n");
    return;
#else
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, 0) != hipSuccess || properties.warpSize != 32) {
        std::fprintf(stderr, " skipped (requires native wave32)\n");
        return;
    }
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int n_heads = 64;
    constexpr int raw_rows = 128;
    constexpr int raw_window = 128;
    const int n_tokens = bench_env_int("GGML_DS4_BENCH_ATTN_TOKENS", 64);
    const int selected_rows =
        bench_env_int("GGML_DS4_BENCH_ATTN_SELECTED", 512);
    const int n_comp_rows = bench_env_int("GGML_DS4_BENCH_ATTN_COMP", 1920);
    const int n_kv = raw_rows + n_comp_rows;

    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_tokens, n_heads);
    ggml_tensor * kv = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F16, head_dim, n_kv, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_tensor * topk = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, selected_rows, n_tokens);
    ggml_tensor * output = ggml_flash_attn_ext(
        ctx, q, kv, kv, mask, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    ggml_flash_attn_ext_set_ds4_sparse(
        output, raw_rows, raw_window, -selected_rows, 1);
    ggml_flash_attn_ext_set_ds4_indexer_topk(output, topk);
    ggml_set_output(output);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, output),
                    "GPU rejected streaming top-k attention fixture");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "streaming top-k graph allocation failed");
    if (allocated) {
        std::vector<float> q_data(
            (size_t) head_dim * n_tokens * n_heads);
        std::vector<ggml_fp16_t> kv_data((size_t) head_dim * n_kv);
        std::vector<ggml_fp16_t> mask_data(
            (size_t) n_kv * n_tokens, ggml_fp32_to_fp16(-1.0e30f));
        std::vector<int32_t> topk_data(
            (size_t) selected_rows * n_tokens);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = ((int) (i % 43) - 21) * 0.05f;
        }
        for (size_t i = 0; i < kv_data.size(); ++i) {
            kv_data[i] = ggml_fp32_to_fp16(
                ((int) (i % 47) - 23) * 0.05f);
        }
        for (int token = 0; token < n_tokens; ++token) {
            ggml_fp16_t * token_mask =
                mask_data.data() + (size_t) token * n_kv;
            for (int row = 0; row < raw_rows; ++row) {
                token_mask[row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int row = 0; row < n_comp_rows; ++row) {
                token_mask[raw_rows + row] = ggml_fp32_to_fp16(0.0f);
            }
            for (int rank = 0; rank < selected_rows; ++rank) {
                topk_data[(size_t) token * selected_rows + rank] =
                    (token * 17 + selected_rows - 1 - rank) % n_comp_rows;
            }
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(kv, kv_data.data(), 0,
                                kv_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(mask, mask_data.data(), 0,
                                mask_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(topk, topk_data.data(), 0,
                                topk_data.size() * sizeof(int32_t));

        ScopedEnvVar streaming_guard("GGML_CUDA_MLA_STREAM_TOPK");
        ScopedEnvVar f32_stage_guard("GGML_CUDA_MLA_STREAM_F32_STAGE");
        ScopedEnvVar fast_exp_guard("GGML_CUDA_MLA_STREAM_FAST_EXP");
        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        std::vector<float> reference((size_t) ggml_nelements(output));
        std::vector<float> candidate_f16_stage(reference.size());
        std::vector<float> candidate_f32_stage(reference.size());
        std::vector<float> candidate_fast_exp(reference.size());
        setenv("GGML_CUDA_MLA_STREAM_TOPK", "0", 1);
        setenv("GGML_CUDA_MLA_STREAM_FAST_EXP", "0", 1);
        const size_t streaming_launches = ggml_backend_cuda_get_mla_stream_topk_launch_count();
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "grouped compact attention reference failed");
        TEST_ASSERT(ggml_backend_cuda_get_mla_stream_topk_launch_count() == streaming_launches);
        ggml_backend_tensor_get(output, reference.data(), 0,
                                reference.size() * sizeof(float));

        setenv("GGML_CUDA_MLA_STREAM_TOPK", "1", 1);
        setenv("GGML_CUDA_MLA_STREAM_F32_STAGE", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "F16-staged streaming top-k attention failed");
        TEST_ASSERT(ggml_backend_cuda_get_mla_stream_topk_launch_count() == streaming_launches + 1);
        ggml_backend_tensor_get(output, candidate_f16_stage.data(), 0,
                                candidate_f16_stage.size() * sizeof(float));

        setenv("GGML_CUDA_MLA_STREAM_F32_STAGE", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "F32-staged streaming top-k attention failed");
        TEST_ASSERT(ggml_backend_cuda_get_mla_stream_topk_launch_count() == streaming_launches + 2);
        ggml_backend_tensor_get(output, candidate_f32_stage.data(), 0,
                                candidate_f32_stage.size() * sizeof(float));

        setenv("GGML_CUDA_MLA_STREAM_FAST_EXP", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "fast-exp streaming top-k attention failed");
        TEST_ASSERT(ggml_backend_cuda_get_mla_stream_topk_launch_count() == streaming_launches + 3);
        ggml_backend_tensor_get(output, candidate_fast_exp.data(), 0,
                                candidate_fast_exp.size() * sizeof(float));

        double fast_exp_squared_error = 0.0;
        double f32_stage_power = 0.0;
        float fast_exp_max_abs = 0.0f;
        for (size_t i = 0; i < reference.size(); ++i) {
            TEST_ASSERT_MSG(
                std::isfinite(candidate_f32_stage[i]),
                "streaming top-k attention output must be finite");
            TEST_ASSERT_MSG(
                nearly_equal(reference[i], candidate_f32_stage[i],
                             5.0e-4f, 5.0e-4f),
                "streaming top-k attention exceeded numeric tolerance");
            TEST_ASSERT_MSG(
                candidate_f16_stage[i] == candidate_f32_stage[i],
                "F32 staging changed streaming top-k attention output");
            TEST_ASSERT_MSG(
                std::isfinite(candidate_fast_exp[i]),
                "fast-exp streaming output must be finite");
            TEST_ASSERT_MSG(
                nearly_equal(reference[i], candidate_fast_exp[i],
                             5.0e-4f, 5.0e-4f),
                "fast-exp streaming attention exceeded numeric tolerance");
            const double fast_exp_error =
                (double) candidate_fast_exp[i] - candidate_f32_stage[i];
            fast_exp_squared_error += fast_exp_error * fast_exp_error;
            f32_stage_power +=
                (double) candidate_f32_stage[i] * candidate_f32_stage[i];
            fast_exp_max_abs = std::max(
                fast_exp_max_abs,
                std::fabs(candidate_fast_exp[i] - candidate_f32_stage[i]));
        }
        const double fast_exp_nmse = fast_exp_squared_error /
            std::max(f32_stage_power, 1.0e-30);

        if (benchmark) {
            auto measure_us = [&](bool streaming, int f32_stage, bool fast_exp) {
                setenv("GGML_CUDA_MLA_STREAM_TOPK", streaming ? "1" : "0", 1);
                if (f32_stage < 0) {
                    unsetenv("GGML_CUDA_MLA_STREAM_F32_STAGE");
                } else {
                    setenv("GGML_CUDA_MLA_STREAM_F32_STAGE",
                           f32_stage ? "1" : "0", 1);
                }
                setenv("GGML_CUDA_MLA_STREAM_FAST_EXP", fast_exp ? "1" : "0", 1);
                constexpr int warmups = 3;
                constexpr int iterations = 20;
                for (int i = 0; i < warmups; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < iterations; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(end - begin).count() /
                    iterations;
            };
            const double grouped_us = measure_us(false, false, false);
            constexpr int timing_rounds = 4;
            double streaming_f16_us = 0.0;
            double streaming_f32_us = 0.0;
            double streaming_default_us = 0.0;
            double fast_exp_us = 0.0;
            for (int round = 0; round < timing_rounds; ++round) {
                if ((round & 1) == 0) {
                    streaming_f16_us += measure_us(true, false, false);
                    streaming_f32_us += measure_us(true, true, false);
                    streaming_default_us += measure_us(true, -1, false);
                    fast_exp_us += measure_us(true, true, true);
                } else {
                    fast_exp_us += measure_us(true, true, true);
                    streaming_default_us += measure_us(true, -1, false);
                    streaming_f32_us += measure_us(true, true, false);
                    streaming_f16_us += measure_us(true, false, false);
                }
            }
            streaming_f16_us /= timing_rounds;
            streaming_f32_us /= timing_rounds;
            streaming_default_us /= timing_rounds;
            fast_exp_us /= timing_rounds;
            std::fprintf(stderr,
                         " tokens=%d comp=%d selected=%d"
                         " grouped=%.1fus streaming_f16=%.1fus"
                         " streaming_f32=%.1fus default=%.1fus"
                         " fast_exp=%.1fus speedup=%.2fx"
                         " fast_nmse=%.3g fast_max_abs=%.3g",
                         n_tokens, n_comp_rows, selected_rows,
                         grouped_us, streaming_f16_us, streaming_f32_us,
                         streaming_default_us, fast_exp_us,
                         grouped_us / fast_exp_us,
                         fast_exp_nmse, fast_exp_max_abs);
        } else {
            (void) fast_exp_nmse;
            (void) fast_exp_max_abs;
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void run_ds4_indexer_score_m32_case(
        ggml_backend_t backend, int n_tokens, int n_comp = 4160,
        int timing_iterations = 30, bool f16_q = false,
        bool benchmark = false) {
    constexpr int dim = 128;
    constexpr int n_heads = 64;
    constexpr int ratio = 4;
    const int kv_start = n_comp * ratio;
    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, f16_q ? GGML_TYPE_F16 : GGML_TYPE_F32,
        dim, n_heads, n_tokens);
    ggml_tensor * weights = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_heads, n_tokens);
    ggml_tensor * comp = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, dim, n_comp);
    ggml_tensor * visibility_mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_comp, n_tokens);
    ggml_tensor * scores = ggml_ds4_indexer_score_masked(
        ctx, q, weights, comp, visibility_mask, kv_start, ratio);
    ggml_set_output(scores);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, scores),
                    "GPU rejected rocWMMA M32 indexer fixture");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, scores);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "rocWMMA M32 indexer graph allocation failed");
    if (allocated) {
        std::vector<float> q_data((size_t) dim * n_heads * n_tokens);
        std::vector<float> weight_data((size_t) n_heads * n_tokens);
        std::vector<ggml_fp16_t> comp_data((size_t) dim * n_comp);
        std::vector<float> visibility_data(
            (size_t) n_comp * n_tokens, 0.0f);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = ((int) (i % 31) - 15) * 0.0078125f;
        }
        for (size_t i = 0; i < weight_data.size(); ++i) {
            weight_data[i] = ((int) (i % 17) - 8) * 0.015625f;
        }
        for (size_t i = 0; i < comp_data.size(); ++i) {
            comp_data[i] = ggml_fp32_to_fp16(
                ((int) (i % 29) - 14) * 0.0078125f);
        }
        for (int token = 0; token < n_tokens; ++token) {
            for (int row = token; row < n_comp; row += 257) {
                visibility_data[(size_t) token * n_comp + row] = -1.0e30f;
            }
        }
        if (f16_q) {
            std::vector<ggml_fp16_t> q_f16(q_data.size());
            for (size_t i = 0; i < q_data.size(); ++i) {
                q_f16[i] = ggml_fp32_to_fp16(q_data[i]);
            }
            ggml_backend_tensor_set(q, q_f16.data(), 0,
                                    q_f16.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(q, q_data.data(), 0,
                                    q_data.size() * sizeof(float));
        }
        ggml_backend_tensor_set(weights, weight_data.data(), 0,
                                weight_data.size() * sizeof(float));
        ggml_backend_tensor_set(comp, comp_data.data(), 0,
                                comp_data.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(
            visibility_mask, visibility_data.data(), 0,
            visibility_data.size() * sizeof(float));

        std::vector<float> reference((size_t) n_comp * n_tokens);
        std::vector<float> candidate(reference.size());
        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        setenv("GGML_DS4_INDEXER_M32", f16_q ? "1" : "0", 1);
        setenv("GGML_DS4_INDEXER_M32_PREFILL", "1", 1);
        setenv("GGML_DS4_INDEXER_M32_DIRECT_B", "0", 1);
        setenv("GGML_DS4_INDEXER_M32_CACHE_B", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "reference packed indexer score failed");
        ggml_backend_tensor_get(scores, reference.data(), 0,
                                reference.size() * sizeof(float));

        auto check_m32 = [&](const char * direct_b, const char * cache_b,
                             const char * failure) {
            setenv("GGML_DS4_INDEXER_M32", "1", 1);
            setenv("GGML_DS4_INDEXER_M32_PREFILL", "1", 1);
            if (direct_b) {
                setenv("GGML_DS4_INDEXER_M32_DIRECT_B", direct_b, 1);
            } else {
                unsetenv("GGML_DS4_INDEXER_M32_DIRECT_B");
            }
            if (cache_b) {
                setenv("GGML_DS4_INDEXER_M32_CACHE_B", cache_b, 1);
            } else {
                unsetenv("GGML_DS4_INDEXER_M32_CACHE_B");
            }
            TEST_ASSERT_MSG(
                ggml_backend_graph_compute(backend, graph) ==
                    GGML_STATUS_SUCCESS,
                failure);
            ggml_backend_tensor_get(scores, candidate.data(), 0,
                                    candidate.size() * sizeof(float));
            TEST_ASSERT_MSG(
                std::memcmp(reference.data(), candidate.data(),
                            reference.size() * sizeof(float)) == 0,
                failure);
        };
        check_m32("0", "0", "staged M32 indexer changed score bits");
        check_m32("1", "0", "direct-B M32 indexer changed score bits");
        check_m32("0", "1",
                  "cached staged M32 indexer changed score bits");
        check_m32("1", "1",
                  "cached direct-B M32 indexer changed score bits");
        check_m32(nullptr, nullptr, "automatic M32 indexer changed score bits");

        if (benchmark && timing_iterations > 0) {
            auto measure_us = [&](bool m32, bool cache_b) {
                // The scalar F16 fallback intentionally accumulates differently
                // from WMMA and is not a useful timing oracle. For an F16 query,
                // use the staged M32 specialization as the baseline and compare
                // all direct/cached variants bit-for-bit against it above.
                setenv("GGML_DS4_INDEXER_M32",
                       (m32 || f16_q) ? "1" : "0", 1);
                setenv("GGML_DS4_INDEXER_M32_PREFILL", "1", 1);
                unsetenv("GGML_DS4_INDEXER_M32_DIRECT_B");
                setenv("GGML_DS4_INDEXER_M32_CACHE_B",
                       cache_b ? "1" : "0", 1);
                constexpr int warmups = 3;
                for (int i = 0; i < warmups; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < timing_iterations; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(end - begin).count() /
                    timing_iterations;
            };
            double reference_us = 0.0;
            double m32_us = 0.0;
            double cached_m32_us = 0.0;
            constexpr int timing_rounds = 4;
            for (int round = 0; round < timing_rounds; ++round) {
                if (round % 3 == 0) {
                    reference_us += measure_us(false, false);
                    m32_us += measure_us(true, false);
                    cached_m32_us += measure_us(true, true);
                } else if (round % 3 == 1) {
                    m32_us += measure_us(true, false);
                    cached_m32_us += measure_us(true, true);
                    reference_us += measure_us(false, false);
                } else {
                    cached_m32_us += measure_us(true, true);
                    reference_us += measure_us(false, false);
                    m32_us += measure_us(true, false);
                }
            }
            reference_us /= timing_rounds;
            m32_us /= timing_rounds;
            cached_m32_us /= timing_rounds;
            std::fprintf(stderr,
                         " q%d%s@%d old=%.1fus m32=%.1fus cached=%.1fus"
                         " speedup=%.2fx cache_gain=%.2fx",
                         n_tokens, f16_q ? "h" : "", n_comp,
                         reference_us, m32_us, cached_m32_us,
                         reference_us / cached_m32_us,
                         m32_us / cached_m32_us);
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

static void run_ds4_indexer_score_packed_small_case(
        ggml_backend_t backend, int n_tokens, bool benchmark = false) {
    constexpr int dim = 128;
    constexpr int n_heads = 64;
    constexpr int n_comp = 4160;
    constexpr int kv_start = 16384;
    constexpr int ratio = 4;
    ggml_context * ctx = make_test_context(4u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, dim, n_heads, n_tokens);
    ggml_tensor * weights = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_heads, n_tokens);
    ggml_tensor * comp = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, dim, n_comp);
    ggml_tensor * scores = ggml_ds4_indexer_score(
        ctx, q, weights, comp, kv_start, ratio);
    ggml_set_output(scores);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, scores),
                    "GPU rejected packed-small indexer fixture");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, scores);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "packed-small indexer graph allocation failed");
    if (allocated) {
        std::vector<float> q_data((size_t) dim * n_heads * n_tokens);
        std::vector<float> weight_data((size_t) n_heads * n_tokens);
        std::vector<ggml_fp16_t> comp_data((size_t) dim * n_comp);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = ((int) (i % 31) - 15) * 0.0078125f;
        }
        for (size_t i = 0; i < weight_data.size(); ++i) {
            weight_data[i] = ((int) (i % 17) - 8) * 0.015625f;
        }
        for (size_t i = 0; i < comp_data.size(); ++i) {
            comp_data[i] = ggml_fp32_to_fp16(
                ((int) (i % 29) - 14) * 0.0078125f);
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(weights, weight_data.data(), 0,
                                weight_data.size() * sizeof(float));
        ggml_backend_tensor_set(comp, comp_data.data(), 0,
                                comp_data.size() * sizeof(ggml_fp16_t));

        std::vector<float> reference((size_t) n_comp * n_tokens);
        std::vector<float> candidate(reference.size());
        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        setenv("GGML_DS4_INDEXER_PACK_SMALL", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "reference small-CM indexer score failed");
        ggml_backend_tensor_get(scores, reference.data(), 0,
                                reference.size() * sizeof(float));

        setenv("GGML_DS4_INDEXER_PACK_SMALL", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "packed small-CM indexer score failed");
        ggml_backend_tensor_get(scores, candidate.data(), 0,
                                candidate.size() * sizeof(float));
        TEST_ASSERT_MSG(
            std::memcmp(reference.data(), candidate.data(),
                        reference.size() * sizeof(float)) == 0,
            "packed small-CM indexer changed score bits");

        if (benchmark) {
            auto measure_us = [&](bool packed) {
                if (packed) {
                    setenv("GGML_DS4_INDEXER_PACK_SMALL", "1", 1);
                } else {
                    setenv("GGML_DS4_INDEXER_PACK_SMALL", "0", 1);
                }
                constexpr int warmups = 3;
                constexpr int iterations = 30;
                for (int i = 0; i < warmups; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < iterations; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(end - begin).count() /
                    iterations;
            };
            const double reference_us = measure_us(false);
            const double packed_us = measure_us(true);
            std::fprintf(stderr, " q%d=%.1f->%.1fus", n_tokens,
                         reference_us, packed_us);
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

static void test_ds4_indexer_score_packed_small_gpu(bool benchmark = false) {
    std::fprintf(stderr, "  test_ds4_indexer_score_packed_small_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only candidate)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    ScopedEnvVar packed_small_guard("GGML_DS4_INDEXER_PACK_SMALL");
    for (int n_tokens = 2; n_tokens <= 5; ++n_tokens) {
        run_ds4_indexer_score_packed_small_case(backend, n_tokens, benchmark);
    }
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_indexer_score_m32_gpu(bool benchmark = false) {
    std::fprintf(stderr, "  test_ds4_indexer_score_m32_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only rocWMMA kernel)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    ScopedEnvVar m32_guard("GGML_DS4_INDEXER_M32");
    ScopedEnvVar m32_prefill_guard("GGML_DS4_INDEXER_M32_PREFILL");
    ScopedEnvVar direct_b_guard("GGML_DS4_INDEXER_M32_DIRECT_B");
    ScopedEnvVar cache_b_guard("GGML_DS4_INDEXER_M32_CACHE_B");
    ScopedEnvVar packed_small_guard("GGML_DS4_INDEXER_PACK_SMALL");
    setenv("GGML_DS4_INDEXER_PACK_SMALL", "1", 1);
    for (int n_tokens = 2; n_tokens <= 8; ++n_tokens) {
        run_ds4_indexer_score_m32_case(
            backend, n_tokens, /*n_comp=*/4160, /*timing_iterations=*/30,
            /*f16_q=*/false, benchmark);
    }
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/1920,
        /*timing_iterations=*/20, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/6144,
        /*timing_iterations=*/20, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/6160,
        /*timing_iterations=*/20, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/7680,
        /*timing_iterations=*/20, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/7696,
        /*timing_iterations=*/20, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/15360,
        /*timing_iterations=*/15, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/15376,
        /*timing_iterations=*/15, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/30720,
        /*timing_iterations=*/10, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/5, /*n_comp=*/30720,
        /*timing_iterations=*/10, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/5, /*n_comp=*/7680,
        /*timing_iterations=*/20, /*f16_q=*/true, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/5, /*n_comp=*/30720,
        /*timing_iterations=*/10, /*f16_q=*/true, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/4, /*n_comp=*/30736,
        /*timing_iterations=*/10, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/129, /*n_comp=*/512,
        /*timing_iterations=*/4, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/512,
        /*timing_iterations=*/4, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/1024,
        /*timing_iterations=*/4, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/2048,
        /*timing_iterations=*/4, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/4160,
        /*timing_iterations=*/4, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/4160,
        /*timing_iterations=*/4, /*f16_q=*/true, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/7680,
        /*timing_iterations=*/3, /*f16_q=*/true, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/15360,
        /*timing_iterations=*/2, /*f16_q=*/true, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/512, /*n_comp=*/1920,
        /*timing_iterations=*/3, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/30720,
        /*timing_iterations=*/2, /*f16_q=*/false, benchmark);
    run_ds4_indexer_score_m32_case(
        backend, /*n_tokens=*/256, /*n_comp=*/30720,
        /*timing_iterations=*/2, /*f16_q=*/true, benchmark);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_flash_rope_replay_gpu() {
    std::fprintf(stderr, "  test_ds4_flash_rope_replay_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only contract)\n");
    return;
#endif
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    constexpr int dim = 512, heads = 4, raw = 128, comp = 640, keep = 512;
    constexpr int starts[] = {7680, 7688, 131072, 7680};
    int passed = 0, cases = 0;
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int width = 1; width <= 5; ++width) {
            for (bool forward : {false, true}) {
                ++cases;
                auto ctx = make_test_context(2u << 20);
                const int rows = raw + comp;
                auto q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, width, heads);
                auto kv = ggml_new_tensor_3d(ctx, type, dim, rows, 1);
                auto mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, width);
                auto topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, keep, width);
                auto positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width);
                auto negative_positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width);
                for (auto input : {q, kv, mask, topk, positions, negative_positions}) ggml_set_input(input);
                auto attention = [&](int start) {
                    auto out = ggml_flash_attn_ext(ctx, q, kv, kv, mask,
                        1.0f / std::sqrt(float(dim)), 0.0f, 0.0f);
                    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
                    ggml_flash_attn_ext_set_ds4_sparse(out, raw, raw, -keep, 32);
                    ggml_flash_attn_ext_set_ds4_indexer_topk(out, topk);
                    ggml_flash_attn_ext_set_ds4_inverse_rope(out, start,
                        10000.0f, 1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f, 8192, forward);
                    ggml_set_output(out);
                    return out;
                };
                auto dynamic = attention(starts[0]);
                // Replay positions are runtime inputs, not part of the shape
                // key. The baseline ignores this input and uses stale RoPE.
                ggml_flash_attn_ext_set_ds4_rope_positions(dynamic, positions);
                if (type == GGML_TYPE_F32 && width == 2 && forward) {
                    auto strided = ggml_view_1d(ctx, positions, width, 0);
                    strided->nb[0] = 2 * sizeof(int32_t);
                    for (auto invalid : {
                            ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width),
                            ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width + 1),
                            ggml_new_tensor_2d(ctx, GGML_TYPE_I32, width, 2),
                            strided}) {
                        // Bypass the setter to exercise backend validation of
                        // malformed imported graphs without launching them.
                        dynamic->src[6] = invalid;
                        TEST_ASSERT_MSG(!ggml_backend_supports_op(backend, dynamic),
                                        "DS4 flash accepted invalid runtime RoPE positions");
                    }
                    dynamic->src[6] = positions;
                }
                std::vector<ggml_tensor *> reference;
                auto graph = ggml_new_graph_custom(ctx, 64, false);
                ggml_build_forward_expand(graph, dynamic);
                for (int start : starts) {
                    reference.push_back(attention(start));
                    ggml_build_forward_expand(graph, reference.back());
                }
                // Also compare with the actual standalone GGML RoPE path,
                // not just another instance of the fused implementation.
                auto rope = [&](ggml_tensor * input, ggml_tensor * pos) {
                    return ggml_rope_ext(ctx, input, pos, nullptr, 64,
                        GGML_ROPE_TYPE_NORMAL | GGML_ROPE_TYPE_TAIL, 8192,
                        10000.0f, 1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f);
                };
                auto native_q = forward
                    ? ggml_permute(ctx, rope(ggml_permute(ctx, q, 0, 2, 1, 3), positions), 0, 2, 1, 3)
                    : q;
                auto native_attention = ggml_flash_attn_ext(ctx, native_q, kv, kv, mask,
                    1.0f / std::sqrt(float(dim)), 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(native_attention, GGML_PREC_F32);
                ggml_flash_attn_ext_set_ds4_sparse(native_attention, raw, raw, -keep, 32);
                ggml_flash_attn_ext_set_ds4_indexer_topk(native_attention, topk);
                auto native = rope(native_attention, negative_positions);
                ggml_set_output(native);
                ggml_build_forward_expand(graph, native);
                auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                bool ok = ggml_backend_supports_op(backend, dynamic) &&
                          ggml_gallocr_alloc_graph(alloc, graph);
                if (ok) {
                    std::vector<float> qdata(ggml_nelements(q)), kvdata(ggml_nelements(kv));
                    for (size_t i = 0; i < qdata.size(); ++i)
                        qdata[i] = float(int((i * 17) % 71) - 35) * 0.0125f;
                    for (size_t i = 0; i < kvdata.size(); ++i)
                        kvdata[i] = float(int((i * 29 + i / dim) % 83) - 41) * 0.025f;
                    std::vector<ggml_fp16_t> masks(ggml_nelements(mask), ggml_fp32_to_fp16(0));
                    std::vector<int32_t> ids(ggml_nelements(topk));
                    for (int t = 0; t < width; ++t) {
                        for (int k = 0; k < keep; ++k)
                            ids[(size_t)t * keep + k] = (29 * k + 17 * t) % comp;
                    }
                    ggml_backend_tensor_set(q, qdata.data(), 0, ggml_nbytes(q));
                    if (type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> half(kvdata.size());
                        std::transform(kvdata.begin(), kvdata.end(), half.begin(), ggml_fp32_to_fp16);
                        ggml_backend_tensor_set(kv, half.data(), 0, ggml_nbytes(kv));
                    } else ggml_backend_tensor_set(kv, kvdata.data(), 0, ggml_nbytes(kv));
                    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
                    ggml_backend_tensor_set(topk, ids.data(), 0, ggml_nbytes(topk));
                    for (size_t run = 0; run < reference.size(); ++run) {
                        std::vector<int32_t> pos(width);
                        for (int t = 0; t < width; ++t) pos[t] = starts[run] + t;
                        ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
                        for (int & value : pos) value = -value;
                        ggml_backend_tensor_set(negative_positions, pos.data(), 0, ggml_nbytes(negative_positions));
                        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                            ok = false;
                            break;
                        }
                        std::vector<float> actual(ggml_nelements(dynamic)), expected(actual.size());
                        ggml_backend_tensor_get(dynamic, actual.data(), 0, ggml_nbytes(dynamic));
                        ggml_backend_tensor_get(reference[run], expected.data(), 0, ggml_nbytes(dynamic));
                        for (size_t i = 0; i < actual.size(); ++i)
                            ok &= std::isfinite(actual[i]) && actual[i] == expected[i];
                        ggml_backend_tensor_get(native, expected.data(), 0, ggml_nbytes(native));
                        for (size_t i = 0; i < actual.size(); ++i)
                            ok &= nearly_equal(actual[i], expected[i], 2.0e-5f, 2.0e-5f);
                    }
                }
                if (!ok) std::fprintf(stderr, " FAIL width=%d kv=%s forward=%d",
                                      width, ggml_type_name(type), forward);
                passed += ok;
                ggml_backend_cuda_graph_invalidate_range(
                    backend, ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
                ggml_gallocr_free(alloc);
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
    std::fprintf(stderr, " %d/%d cases passed\n", passed, cases);
    TEST_ASSERT_MSG(passed == cases, "fused RoPE replay used stale token positions");
}

static void test_ds4_topk_block_radix_gpu(int ncols, bool benchmark = false) {
    std::fprintf(stderr, "  test_ds4_topk_block_radix_gpu ncols=%d ...", ncols);
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only candidate)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    const int nrows = bench_env_int("GGML_DS4_BENCH_TOPK_ROWS", 4);
    constexpr int k = 512;
    ggml_context * ctx = make_test_context(1u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * scores = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * selected = ggml_top_k(ctx, scores, k);
    ggml_set_output(selected);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, selected),
                    "GPU rejected long-context top-k fixture");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, selected);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "top-k graph allocation failed");
    if (allocated) {
        std::vector<float> score_data((size_t) ncols * nrows);
        for (int row = 0; row < nrows; ++row) {
            for (int col = 0; col < ncols; ++col) {
                // Odd multiplication permutes 24-bit integers, so scores are
                // unique and exactly representable for every tested shape.
                // Output order is not part of TOP_K's contract.
                score_data[(size_t) row * ncols + col] =
                    (float) (((uint32_t) col * 2654435761u +
                              (uint32_t) row * 2246822519u) & 0x00ffffffu);
            }
        }
        ggml_backend_tensor_set(scores, score_data.data(), 0,
                                score_data.size() * sizeof(float));

        const char * previous = std::getenv("GGML_DS4_TOPK_BLOCK_RADIX");
        const std::string previous_value = previous ? previous : "";
        std::vector<int32_t> reference((size_t) k * nrows);
        std::vector<int32_t> candidate(reference.size());
        ScopedCudaGraphOverrides eager(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/0,
            /*skip_property_check=*/false);
        setenv("GGML_DS4_TOPK_BLOCK_RADIX", "0", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "reference long-context top-k failed");
        ggml_backend_tensor_get(selected, reference.data(), 0,
                                reference.size() * sizeof(int32_t));

        setenv("GGML_DS4_TOPK_BLOCK_RADIX", "1", 1);
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "block-radix long-context top-k failed");
        ggml_backend_tensor_get(selected, candidate.data(), 0,
                                candidate.size() * sizeof(int32_t));

        for (int row = 0; row < nrows; ++row) {
            auto ref_begin = reference.begin() + (size_t) row * k;
            auto candidate_begin = candidate.begin() + (size_t) row * k;
            std::sort(ref_begin, ref_begin + k);
            std::sort(candidate_begin, candidate_begin + k);
            TEST_ASSERT_MSG(
                std::equal(ref_begin, ref_begin + k, candidate_begin),
                "block-radix top-k changed the selected row set");
        }

        // Padding and a valid -infinity score used to share the same radix
        // key. Prove that padded columns can never be returned on a tie.
        std::fill(
            score_data.begin(), score_data.end(),
            -std::numeric_limits<float>::infinity());
        ggml_backend_tensor_set(scores, score_data.data(), 0,
                                score_data.size() * sizeof(float));
        TEST_ASSERT_MSG(
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "block-radix -infinity top-k failed");
        ggml_backend_tensor_get(selected, candidate.data(), 0,
                                candidate.size() * sizeof(int32_t));
        for (int32_t index : candidate) {
            TEST_ASSERT_MSG(
                index >= 0 && index < ncols,
                "block-radix top-k returned a padded column");
        }
        if (benchmark) {
            const int timing_iterations =
                bench_env_int("GGML_DS4_BENCH_TOPK_ITERS", 100);
            for (int row = 0; row < nrows; ++row) {
                for (int col = 0; col < ncols; ++col) {
                    score_data[(size_t) row * ncols + col] =
                        (float) (((uint32_t) col * 2654435761u +
                                  (uint32_t) row * 2246822519u) & 0x00ffffffu);
                }
            }
            ggml_backend_tensor_set(scores, score_data.data(), 0,
                                    score_data.size() * sizeof(float));

            auto measure_us = [&](bool block_radix) {
                if (block_radix) {
                    setenv("GGML_DS4_TOPK_BLOCK_RADIX", "1", 1);
                } else {
                    setenv("GGML_DS4_TOPK_BLOCK_RADIX", "0", 1);
                }
                constexpr int warmups = 5;
                for (int i = 0; i < warmups; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < timing_iterations; ++i) {
                    ggml_backend_graph_compute(backend, graph);
                }
                ggml_backend_synchronize(backend);
                const auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(end - begin).count() /
                    timing_iterations;
            };
            const double reference_us = measure_us(false);
            const double candidate_us = measure_us(true);
            std::fprintf(stderr,
                         " rows=%d cols=%d reference=%.1fus block_radix=%.1fus",
                         nrows, ncols, reference_us, candidate_us);
        }

        if (previous) {
            setenv("GGML_DS4_TOPK_BLOCK_RADIX", previous_value.c_str(), 1);
        } else {
            unsetenv("GGML_DS4_TOPK_BLOCK_RADIX");
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds4_flash_attention_position_replay_gpu(bool require_gpu = false) {
    std::fprintf(stderr, "  test_ds4_flash_attention_position_replay_gpu ...\n");
#if !defined(GGML_USE_HIP)
    // The D512 DeepSeek4 flash-attention kernel exists on HIP only.
    (void) require_gpu;
    std::fprintf(stderr, "    skipped (HIP-only contract)\n");
    return;
#endif
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        TEST_ASSERT_MSG(!require_gpu, "position replay requires a GPU");
        std::fprintf(stderr, "    skipped (no GPU backend)\n");
        return;
    }
    constexpr int dim = 512;
    constexpr int rows = 160;
    const int starts[] = {7680, 7684, 7688, 122879, 131071};
    int cases = 0;
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int width = 1; width <= 5; ++width) {
            for (bool forward_q : {false, true}) {
                ggml_context * ctx = make_test_context(4u << 20);
                TEST_ASSERT_MSG(ctx != nullptr, "position replay context allocation");
                if (!ctx) continue;
                ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, width, 4);
                ggml_tensor * kv = ggml_new_tensor_3d(ctx, type, dim, rows, 1);
                ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows, width);
                ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width);
                ggml_set_input(q);
                ggml_set_input(kv);
                ggml_set_input(mask);
                ggml_set_input(positions);
                auto make_attention = [&](int start) {
                    auto * out = ggml_flash_attn_ext(ctx, q, kv, kv, mask,
                        1.0f / std::sqrt((float) dim), 0.0f, 0.0f);
                    ggml_flash_attn_ext_set_ds4_sparse(out, 128, 128, 0, 32);
                    ggml_flash_attn_ext_set_ds4_inverse_rope(out, start,
                        160000.0f, 0.0625f, 1.0f,
                        1.0f / (1.0f + 0.1f * std::log(16.0f)),
                        32.0f, 1.0f, 65536, forward_q);
                    ggml_set_output(out);
                    return out;
                };
                auto * replay = make_attention(starts[0]);
                ggml_flash_attn_ext_set_ds4_rope_positions(replay, positions);
                ggml_cgraph * graph = ggml_new_graph_custom(ctx, 128, false);
                ggml_build_forward_expand(graph, replay);
                std::vector<ggml_tensor *> references;
                for (int start : starts) {
                    references.push_back(make_attention(start));
                    ggml_build_forward_expand(graph, references.back());
                }
                auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
                TEST_ASSERT_MSG(allocated, "position replay graph allocation");
                if (allocated) {
                    std::vector<float> q_values((size_t) dim * width * 4);
                    std::vector<float> kv_values((size_t) dim * rows);
                    for (size_t i = 0; i < q_values.size(); ++i) {
                        q_values[i] = 0.1f * std::sin((float) i * 0.037f);
                    }
                    for (size_t i = 0; i < kv_values.size(); ++i) {
                        kv_values[i] = 0.2f * std::cos((float) i * 0.019f);
                    }
                    ggml_backend_tensor_set(q, q_values.data(), 0, ggml_nbytes(q));
                    if (type == GGML_TYPE_F16) {
                        std::vector<ggml_fp16_t> halves(kv_values.size());
                        ggml_fp32_to_fp16_row(kv_values.data(), halves.data(), halves.size());
                        ggml_backend_tensor_set(kv, halves.data(), 0, ggml_nbytes(kv));
                    } else {
                        ggml_backend_tensor_set(kv, kv_values.data(), 0, ggml_nbytes(kv));
                    }
                    ggml_backend_tensor_memset(mask, 0, 0, ggml_nbytes(mask));
                    std::vector<int32_t> pos(width);
                    std::vector<float> actual(ggml_nelements(replay));
                    std::vector<float> expected(actual.size());
                    // Same graph/allocation, including repeated submissions at
                    // each position so HIP graph replay cannot hide stale args.
                    for (size_t si = 0; si < references.size(); ++si) {
                        for (int t = 0; t < width; ++t) pos[t] = starts[si] + t;
                        ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
                        for (int repeat = 0; repeat < 3; ++repeat) {
                            TEST_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                        }
                        ggml_backend_tensor_get(replay, actual.data(), 0, ggml_nbytes(replay));
                        ggml_backend_tensor_get(references[si], expected.data(), 0, ggml_nbytes(replay));
                        const bool equal = std::memcmp(actual.data(), expected.data(),
                            ggml_nbytes(replay)) == 0;
                        if (!equal) {
                            std::fprintf(stderr, "    stale position: type=%s q=%d forward=%d start=%d\n",
                                ggml_type_name(type), width, forward_q, starts[si]);
                        }
                        TEST_ASSERT_MSG(equal, "cached RoPE must match fresh-position attention byte for byte");
                        ++cases;
                    }
                }
                ggml_backend_cuda_graph_invalidate_range(
                    backend, ggml_get_mem_buffer(ctx), ggml_get_mem_size(ctx));
                ggml_gallocr_free(alloc);
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
    TEST_ASSERT_MSG(cases == 100, "all position replay cases must run");
    std::fprintf(stderr, "    %d position-replay cases; failures=%d\n", cases, g_failures);
}

static void test_ds4_flash_attention_inverse_rope_fallback_gpu() {
    std::fprintf(stderr,
                 "  test_ds4_flash_attention_inverse_rope_fallback_gpu ...");
#if !defined(GGML_USE_HIP)
    std::fprintf(stderr, " skipped (HIP-only contract)\n");
    return;
#endif
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int head_dim = 512;
    constexpr int raw_rows = 128;
    constexpr int n_comp_rows = 8;
    constexpr int n_kv = raw_rows + n_comp_rows;
    constexpr int kv_start = 131071;
    constexpr float freq_base = 10000.0f;
    constexpr float freq_scale = 1.0f / 16.0f;
    constexpr float ext_factor = 1.0f;
    constexpr float attn_factor = 1.0f;
    constexpr float beta_fast = 32.0f;
    constexpr float beta_slow = 1.0f;
    constexpr int n_ctx_orig = 8192;

    ggml_context * ctx = make_test_context(3u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * q = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, 1, 1);
    ggml_tensor * k = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_kv, 1);
    ggml_tensor * v = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, head_dim, n_kv, 1);
    ggml_tensor * mask = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F16, n_kv, 1);
    ggml_tensor * output = ggml_flash_attn_ext(
        ctx, q, k, v, mask, 1.0f / std::sqrt((float) head_dim),
        0.0f, 0.0f);
    // One retained compressed block selects the single-head fallback without
    // pruning any live row. A row-constant V makes attention itself an exact
    // identity, leaving a nontrivial scaled/YaRN inverse RoPE to validate.
    ggml_flash_attn_ext_set_ds4_sparse(
        output, raw_rows, raw_rows, 4, n_comp_rows);
    ggml_flash_attn_ext_set_ds4_inverse_rope(
        output, kv_start, freq_base, freq_scale, ext_factor, attn_factor,
        beta_fast, beta_slow, n_ctx_orig, false);
    ggml_set_output(output);
    TEST_ASSERT_MSG(ggml_backend_supports_op(backend, output),
                    "GPU rejected DS4 inverse-RoPE fallback attention");

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated,
                    "DS4 inverse-RoPE fallback graph allocation failed");
    if (allocated) {
        std::vector<float> q_data(head_dim);
        std::vector<float> k_data((size_t) head_dim * n_kv);
        std::vector<float> v_data((size_t) head_dim * n_kv);
        std::vector<float> base_value(head_dim);
        std::vector<float> expected(head_dim);
        std::vector<ggml_fp16_t> mask_data(
            n_kv, ggml_fp32_to_fp16(0.0f));
        for (int d = 0; d < head_dim; ++d) {
            q_data[(size_t) d] = ((d % 19) - 9) * 0.002f;
            base_value[(size_t) d] = ((d % 17) - 8) * 0.003f;
        }
        expected = base_value;
        float corr_dims[2];
        ggml_rope_yarn_corr_dims(
            64, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims);
        const float theta_scale = std::pow(freq_base, -2.0f / 64.0f);
        constexpr double tau = 6.2831853071795864769;
        for (int pair = 0; pair < 32; ++pair) {
            const int i0 = 2 * pair;
            const double theta_extrap = -(double) kv_start *
                std::pow((double) theta_scale, (double) pair);
            const double theta_interp =
                (double) freq_scale * theta_extrap;
            const float ramp_y = (pair - corr_dims[0]) /
                std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float ramp_mix =
                (1.0f - std::min(1.0f, std::max(0.0f, ramp_y))) *
                ext_factor;
            double theta = theta_interp * (1.0 - (double) ramp_mix) +
                           theta_extrap * (double) ramp_mix;
            theta -= tau * std::floor(theta * (1.0 / tau));
            const float mscale = attn_factor *
                (1.0f + 0.1f * std::log(1.0f / freq_scale));
            const float cos_theta = std::cos((float) theta) * mscale;
            const float sin_theta = std::sin((float) theta) * mscale;
            const size_t d0 = (size_t) head_dim - 64 + (size_t) i0;
            const float x0 = base_value[d0 + 0];
            const float x1 = base_value[d0 + 1];
            expected[d0 + 0] = x0 * cos_theta - x1 * sin_theta;
            expected[d0 + 1] = x0 * sin_theta + x1 * cos_theta;
        }
        for (int row = 0; row < n_kv; ++row) {
            for (int d = 0; d < head_dim; ++d) {
                k_data[(size_t) row * head_dim + d] =
                    (((row + d) % 23) - 11) * 0.002f;
                v_data[(size_t) row * head_dim + d] = base_value[(size_t) d];
            }
        }
        ggml_backend_tensor_set(q, q_data.data(), 0,
                                q_data.size() * sizeof(float));
        ggml_backend_tensor_set(k, k_data.data(), 0,
                                k_data.size() * sizeof(float));
        ggml_backend_tensor_set(v, v_data.data(), 0,
                                v_data.size() * sizeof(float));
        ggml_backend_tensor_set(mask, mask_data.data(), 0,
                                mask_data.size() * sizeof(ggml_fp16_t));
        const bool computed =
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        TEST_ASSERT_MSG(computed,
                        "DS4 inverse-RoPE fallback graph compute failed");
        if (computed) {
            std::vector<float> actual(head_dim);
            ggml_backend_tensor_get(output, actual.data(), 0,
                                    actual.size() * sizeof(float));
            for (int d = 0; d < head_dim; ++d) {
                TEST_ASSERT_MSG(
                    nearly_equal(actual[(size_t) d], expected[(size_t) d],
                                 2.0e-5f, 2.0e-5f),
                    "inverse-RoPE fallback output mismatch");
            }
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_hc_post_strided_split_gpu() {
    std::fprintf(stderr, "  test_hc_post_strided_split_gpu ...");
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int n_embd = 16;
    constexpr int n_hc = 4;
    constexpr int n_tokens = 3;
    constexpr int hc_dim = n_embd * n_hc;
    constexpr int mix_dim = 2 * n_hc + n_hc * n_hc;
    constexpr int split_stride = mix_dim + 7;

    std::vector<float> residual((size_t) hc_dim * n_tokens);
    std::vector<float> block_out((size_t) n_embd * n_tokens);
    std::vector<float> main_block((size_t) n_embd * n_tokens);
    std::vector<float> peer_block((size_t) n_embd * n_tokens);
    std::vector<float> split_storage((size_t) split_stride * n_tokens, -99.0f);
    for (size_t i = 0; i < residual.size(); ++i) {
        residual[i] = ((int) (i % 17) - 8) * 0.03125f;
    }
    for (size_t i = 0; i < block_out.size(); ++i) {
        block_out[i] = ((int) (i % 11) - 5) * 0.0625f;
        main_block[i] = block_out[i] * 0.25f;
        peer_block[i] = block_out[i] - main_block[i];
    }
    for (int token = 0; token < n_tokens; ++token) {
        float * split = split_storage.data() + (size_t) token * split_stride;
        for (int i = 0; i < mix_dim; ++i) {
            split[i] = ((i + 3 * token) % 13 - 6) * 0.05f;
        }
    }

    std::vector<float> expected((size_t) hc_dim * n_tokens);
    for (int token = 0; token < n_tokens; ++token) {
        const float * residual_row = residual.data() + (size_t) token * hc_dim;
        const float * block_row = block_out.data() + (size_t) token * n_embd;
        const float * split = split_storage.data() + (size_t) token * split_stride;
        const float * post = split + n_hc;
        const float * comb = split + 2 * n_hc;
        float * output = expected.data() + (size_t) token * hc_dim;
        for (int h = 0; h < n_hc; ++h) {
            for (int d = 0; d < n_embd; ++d) {
                float value = block_row[d] * post[h];
                for (int src = 0; src < n_hc; ++src) {
                    value += comb[h + src * n_hc] *
                             residual_row[src * n_embd + d];
                }
                output[h * n_embd + d] = value;
            }
        }
    }

    ggml_context * ctx = make_test_context(1u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * residual_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, hc_dim, n_tokens);
    ggml_tensor * block_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * main_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * peer_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * split_storage_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, split_stride, n_tokens);
    ggml_tensor * split_t = ggml_view_2d(
        ctx, split_storage_t, mix_dim, n_tokens,
        split_storage_t->nb[1], 0);
    TEST_ASSERT(!ggml_is_contiguous(split_t));
    ggml_tensor * output_t = ggml_ds4_hc_post(
        ctx, residual_t, block_t, split_t, n_hc);
    ggml_tensor * split_output_t = ggml_ds4_hc_post_split(
        ctx, residual_t, main_t, peer_t, split_t, n_hc);
    ggml_set_output(output_t);
    ggml_set_output(split_output_t);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output_t);
    ggml_build_forward_expand(graph, split_output_t);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend));
    const bool allocated = ggml_gallocr_alloc_graph(alloc, graph);
    TEST_ASSERT_MSG(allocated, "strided HC-post graph allocation failed");
    if (allocated) {
        ggml_backend_tensor_set(residual_t, residual.data(), 0,
                                residual.size() * sizeof(float));
        ggml_backend_tensor_set(block_t, block_out.data(), 0,
                                block_out.size() * sizeof(float));
        ggml_backend_tensor_set(main_t, main_block.data(), 0,
                                main_block.size() * sizeof(float));
        ggml_backend_tensor_set(peer_t, peer_block.data(), 0,
                                peer_block.size() * sizeof(float));
        ggml_backend_tensor_set(split_storage_t, split_storage.data(), 0,
                                split_storage.size() * sizeof(float));
        const bool computed =
            ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        TEST_ASSERT_MSG(computed, "strided HC-post graph compute failed");
        if (computed) {
            std::vector<float> actual(expected.size());
            std::vector<float> split_actual(expected.size());
            ggml_backend_tensor_get(output_t, actual.data(), 0,
                                    actual.size() * sizeof(float));
            ggml_backend_tensor_get(split_output_t, split_actual.data(), 0,
                                    split_actual.size() * sizeof(float));
            for (size_t i = 0; i < actual.size(); ++i) {
                TEST_ASSERT_MSG(nearly_equal(actual[i], expected[i],
                                             1.0e-6f, 1.0e-6f),
                                "strided HC-post output mismatch");
                TEST_ASSERT_MSG(nearly_equal(split_actual[i], expected[i],
                                             1.0e-6f, 1.0e-6f),
                                "batched split HC-post output mismatch");
            }
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_cpu_hc_sinkhorn_ref(float * out, const float * mix, const float * scale,
                                     const float * base, int n_hc, int iters, float eps) {
    const float pre_scale = scale[0];
    const float post_scale = scale[1];
    const float comb_scale = scale[2];

    for (int i = 0; i < n_hc; ++i) {
        const float z = mix[i] * pre_scale + base[i];
        out[i] = 1.0f / (1.0f + std::exp(-z)) + eps;
    }
    for (int i = 0; i < n_hc; ++i) {
        const float z = mix[n_hc + i] * post_scale + base[n_hc + i];
        out[n_hc + i] = 2.0f / (1.0f + std::exp(-z));
    }

    // The scratch-capacity test exercises n_hc=8, so this reference buffer
    // cannot be fixed at the model-default 4x4 shape.
    std::vector<float> c((size_t) n_hc * (size_t) n_hc);
    for (int dst = 0; dst < n_hc; ++dst) {
        float row_max = -1.0e30f;
        for (int src = 0; src < n_hc; ++src) {
            const int idx = src + dst * n_hc;
            const float v = mix[2 * n_hc + idx] * comb_scale + base[2 * n_hc + idx];
            c[idx] = v;
            row_max = std::max(row_max, v);
        }
        float row_sum = 0.0f;
        for (int src = 0; src < n_hc; ++src) {
            const int idx = src + dst * n_hc;
            c[idx] = std::exp(c[idx] - row_max);
            row_sum += c[idx];
        }
        const float inv = 1.0f / row_sum;
        for (int src = 0; src < n_hc; ++src) {
            c[src + dst * n_hc] = c[src + dst * n_hc] * inv + eps;
        }
    }
    for (int src = 0; src < n_hc; ++src) {
        float sum = 0.0f;
        for (int dst = 0; dst < n_hc; ++dst) sum += c[src + dst * n_hc];
        const float inv = 1.0f / (sum + eps);
        for (int dst = 0; dst < n_hc; ++dst) c[src + dst * n_hc] *= inv;
    }
    for (int iter = 1; iter < iters; ++iter) {
        for (int dst = 0; dst < n_hc; ++dst) {
            float sum = 0.0f;
            for (int src = 0; src < n_hc; ++src) sum += c[src + dst * n_hc];
            const float inv = 1.0f / (sum + eps);
            for (int src = 0; src < n_hc; ++src) c[src + dst * n_hc] *= inv;
        }
        for (int src = 0; src < n_hc; ++src) {
            float sum = 0.0f;
            for (int dst = 0; dst < n_hc; ++dst) sum += c[src + dst * n_hc];
            const float inv = 1.0f / (sum + eps);
            for (int dst = 0; dst < n_hc; ++dst) c[src + dst * n_hc] *= inv;
        }
    }
    for (int i = 0; i < n_hc * n_hc; ++i) {
        out[2 * n_hc + i] = c[i];
    }
}

static void test_reference_hc_pre(const std::vector<float> & hc_state,
                                  const std::vector<ggml_fp16_t> & fn_f16,
                                  const std::vector<float> & scale,
                                  const std::vector<float> & base,
                                  int n_embd,
                                  int n_hc,
                                  int sinkhorn_iters,
                                  float hc_eps,
                                  std::vector<float> & working,
                                  std::vector<float> & post,
                                  std::vector<float> & comb) {
    const int hc_dim = n_embd * n_hc;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;
    std::vector<float> flat((size_t) hc_dim);
    std::vector<float> mix((size_t) mix_dim, 0.0f);
    float sumsq = 0.0f;
    for (float v : hc_state) sumsq += v * v;
    const float inv_rms = 1.0f / std::sqrt(sumsq / (float) hc_dim + hc_eps);
    for (int i = 0; i < hc_dim; ++i) flat[(size_t) i] = hc_state[(size_t) i] * inv_rms;
    for (int row = 0; row < mix_dim; ++row) {
        float acc = 0.0f;
        for (int c = 0; c < hc_dim; ++c) {
            acc += ggml_fp16_to_fp32(fn_f16[(size_t) row * hc_dim + c]) * flat[(size_t) c];
        }
        mix[(size_t) row] = acc;
    }
    std::vector<float> split((size_t) mix_dim);
    test_cpu_hc_sinkhorn_ref(split.data(), mix.data(), scale.data(), base.data(), n_hc, sinkhorn_iters, 1.0e-6f);

    working.assign((size_t) n_embd, 0.0f);
    post.assign((size_t) n_hc, 0.0f);
    comb.assign((size_t) n_hc * (size_t) n_hc, 0.0f);
    for (int d = 0; d < n_embd; ++d) {
        float acc = 0.0f;
        for (int h = 0; h < n_hc; ++h) {
            acc += split[h] * hc_state[(size_t) h * n_embd + d];
        }
        working[(size_t) d] = acc;
    }
    for (int i = 0; i < n_hc; ++i) post[(size_t) i] = split[n_hc + i];
    for (int i = 0; i < n_hc * n_hc; ++i) comb[(size_t) i] = split[2 * n_hc + i];
}

static void test_hc_pre_kernel_gpu() {
    std::fprintf(stderr, "  test_hc_pre_kernel_gpu ...");
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int n_embd = 128;
    constexpr int n_hc = 4;
    constexpr int sinkhorn_iters = 6;
    constexpr float hc_eps = 1.0e-6f;
    constexpr int mix_dim = 2 * n_hc + n_hc * n_hc;
    const int hc_dim = n_embd * n_hc;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> hc_state((size_t) hc_dim);
    std::vector<float> fn((size_t) mix_dim * (size_t) hc_dim);
    std::vector<ggml_fp16_t> fn_f16(fn.size());
    std::vector<float> scale((size_t) mix_dim);
    std::vector<float> base((size_t) mix_dim);
    for (float & v : hc_state) v = dist(rng);
    for (float & v : fn) v = dist(rng);
    for (size_t i = 0; i < fn.size(); ++i) fn_f16[i] = ggml_fp32_to_fp16(fn[i]);
    scale[0] = 0.85f;
    scale[1] = 1.10f;
    scale[2] = 0.95f;
    for (int i = 3; i < mix_dim; ++i) scale[(size_t) i] = 0.0f;
    for (float & v : base) v = 0.15f * dist(rng);

    std::vector<float> ref_working;
    std::vector<float> ref_post;
    std::vector<float> ref_comb;
    test_reference_hc_pre(hc_state, fn_f16, scale, base, n_embd, n_hc, sinkhorn_iters, hc_eps,
                          ref_working, ref_post, ref_comb);

    ggml_context * ctx = make_test_context(1u << 20);
    TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
    if (!ctx) {
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_tensor * state_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, 1);
    ggml_tensor * fn_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hc_dim, mix_dim);
    ggml_tensor * scale_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mix_dim);
    ggml_tensor * base_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mix_dim);
    ggml_tensor * working_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_tensor * post_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc, 1);
    ggml_tensor * comb_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc, n_hc);
    ggml_tensor * working_devparam_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_tensor * post_devparam_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc, 1);
    ggml_tensor * comb_devparam_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc, n_hc);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    TEST_ASSERT_MSG(buf != nullptr, "ggml backend buffer alloc failed");
    if (!buf) {
        ggml_free(ctx);
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    ggml_backend_tensor_set(state_t, hc_state.data(), 0, hc_state.size() * sizeof(float));
    ggml_backend_tensor_set(fn_t, fn_f16.data(), 0, fn_f16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(scale_t, scale.data(), 0, scale.size() * sizeof(float));
    ggml_backend_tensor_set(base_t, base.data(), 0, base.size() * sizeof(float));

    std::vector<float> gpu_working((size_t) n_embd);
    std::vector<float> gpu_post((size_t) n_hc);
    std::vector<float> gpu_comb((size_t) n_hc * (size_t) n_hc);
    std::vector<float> host_working((size_t) n_embd);
    std::vector<float> host_post((size_t) n_hc);
    std::vector<float> host_comb((size_t) n_hc * (size_t) n_hc);
    std::vector<float> gpu_working_devparam((size_t) n_embd);
    std::vector<float> gpu_post_devparam((size_t) n_hc);
    std::vector<float> gpu_comb_devparam((size_t) n_hc * (size_t) n_hc);
    std::vector<float> graph_working((size_t) n_embd);
    std::vector<float> graph_post((size_t) n_hc);
    std::vector<float> graph_comb((size_t) n_hc * (size_t) n_hc);

    ggml_tensor * flat = ggml_rms_norm(ctx, state_t, hc_eps);
    ggml_tensor * mix = ggml_mul_mat(ctx, fn_t, flat);

    ggml_tensor * pre_mix = ggml_reshape_2d(ctx,
        ggml_view_1d(ctx, mix, n_hc, 0), n_hc, 1);
    ggml_tensor * post_mix = ggml_reshape_2d(ctx,
        ggml_view_1d(ctx, mix, n_hc, (size_t) n_hc * mix->nb[0]), n_hc, 1);
    ggml_tensor * comb_mix = ggml_reshape_2d(ctx,
        ggml_view_1d(ctx, mix, n_hc * n_hc, (size_t) (2 * n_hc) * mix->nb[0]),
        n_hc, n_hc);

    ggml_tensor * pre_base = ggml_reshape_2d(ctx,
        ggml_view_1d(ctx, base_t, n_hc, 0), n_hc, 1);
    ggml_tensor * post_base = ggml_reshape_2d(ctx,
        ggml_view_1d(ctx, base_t, n_hc, (size_t) n_hc * base_t->nb[0]), n_hc, 1);
    ggml_tensor * comb_base = ggml_reshape_2d(ctx,
        ggml_view_1d(ctx, base_t, n_hc * n_hc, (size_t) (2 * n_hc) * base_t->nb[0]),
        n_hc, n_hc);

    ggml_tensor * graph_pre = ggml_sigmoid(ctx,
        ggml_add(ctx, ggml_scale(ctx, pre_mix, scale[0]), pre_base));
    ggml_tensor * graph_post_t = ggml_scale(ctx,
        ggml_sigmoid(ctx, ggml_add(ctx, ggml_scale(ctx, post_mix, scale[1]), post_base)),
        2.0f);
    ggml_tensor * graph_comb_t = ggml_add(ctx, ggml_scale(ctx, comb_mix, scale[2]), comb_base);
    graph_comb_t = ggml_soft_max(ctx, graph_comb_t);
    graph_comb_t = test_hc_col_normalize(ctx, graph_comb_t);
    for (int iter = 1; iter < sinkhorn_iters; ++iter) {
        graph_comb_t = test_hc_row_normalize(ctx, graph_comb_t);
        graph_comb_t = test_hc_col_normalize(ctx, graph_comb_t);
    }

    ggml_tensor * hc_state_2d = ggml_reshape_2d(ctx, state_t, n_embd, n_hc);
    ggml_tensor * hc_state_t = ggml_cont(ctx, ggml_transpose(ctx, hc_state_2d));
    ggml_tensor * graph_working_t = ggml_mul_mat(ctx, hc_state_t, graph_pre);
    ggml_set_output(graph_working_t);
    ggml_set_output(graph_post_t);
    ggml_set_output(graph_comb_t);
    ggml_cgraph * graph_ref = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(graph_ref, graph_working_t);
    ggml_build_forward_expand(graph_ref, graph_post_t);
    ggml_build_forward_expand(graph_ref, graph_comb_t);
    ggml_gallocr_t graph_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    TEST_ASSERT_MSG(ggml_gallocr_alloc_graph(graph_alloc, graph_ref), "graph HC-pre alloc failed");
    TEST_ASSERT_MSG(ggml_backend_graph_compute(backend, graph_ref) == GGML_STATUS_SUCCESS,
                    "graph HC-pre compute failed");
    ggml_backend_tensor_get(graph_working_t, graph_working.data(), 0, graph_working.size() * sizeof(float));
    ggml_backend_tensor_get(graph_post_t, graph_post.data(), 0, graph_post.size() * sizeof(float));
    ggml_backend_tensor_get(graph_comb_t, graph_comb.data(), 0, graph_comb.size() * sizeof(float));

    bool ok = deepseek4_cuda_hc_pre(hc_state.data(),
                                    fn_t->data,
                                    scale.data(),
                                    base.data(),
                                    n_embd,
                                    n_hc,
                                    sinkhorn_iters,
                                    hc_eps,
                                    host_working.data(),
                                    host_post.data(),
                                    host_comb.data());
    TEST_ASSERT_MSG(ok, "host HC-pre kernel call failed");

    ok = deepseek4_cuda_hc_pre_device_params(state_t->data,
                                             fn_t->data,
                                             scale.data(),
                                             base.data(),
                                             n_embd,
                                             n_hc,
                                             sinkhorn_iters,
                                             hc_eps,
                                             working_t->data,
                                             post_t->data,
                                             comb_t->data);
    TEST_ASSERT_MSG(ok, "direct HC-pre kernel call failed");
    if (ok) {
        ggml_backend_tensor_get(working_t, gpu_working.data(), 0, gpu_working.size() * sizeof(float));
        ggml_backend_tensor_get(post_t, gpu_post.data(), 0, gpu_post.size() * sizeof(float));
        ggml_backend_tensor_get(comb_t, gpu_comb.data(), 0, gpu_comb.size() * sizeof(float));
    }

    ok = deepseek4_cuda_hc_pre_device(state_t->data,
                                      fn_t->data,
                                      scale_t->data,
                                      base_t->data,
                                      n_embd,
                                      n_hc,
                                      sinkhorn_iters,
                                      hc_eps,
                                      working_devparam_t->data,
                                      post_devparam_t->data,
                                      comb_devparam_t->data);
    TEST_ASSERT_MSG(ok, "device-param HC-pre kernel call failed");
    if (ok) {
        ggml_backend_tensor_get(working_devparam_t, gpu_working_devparam.data(), 0, gpu_working_devparam.size() * sizeof(float));
        ggml_backend_tensor_get(post_devparam_t, gpu_post_devparam.data(), 0, gpu_post_devparam.size() * sizeof(float));
        ggml_backend_tensor_get(comb_devparam_t, gpu_comb_devparam.data(), 0, gpu_comb_devparam.size() * sizeof(float));
    }

    for (int i = 0; i < n_embd; ++i) {
        TEST_ASSERT_MSG(nearly_equal(host_working[(size_t) i], ref_working[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "host working mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_working[(size_t) i], ref_working[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "working mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_working_devparam[(size_t) i], ref_working[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "working devparam mismatch");
    }
    for (int i = 0; i < n_hc; ++i) {
        TEST_ASSERT_MSG(nearly_equal(host_post[(size_t) i], ref_post[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "host post mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_post[(size_t) i], ref_post[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "post mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_post_devparam[(size_t) i], ref_post[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "post devparam mismatch");
    }
    for (int i = 0; i < n_hc * n_hc; ++i) {
        TEST_ASSERT_MSG(nearly_equal(host_comb[(size_t) i], ref_comb[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "host comb mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_comb[(size_t) i], ref_comb[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "comb mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_comb_devparam[(size_t) i], ref_comb[(size_t) i], 2.0e-4f, 2.0e-4f),
                        "comb devparam mismatch");
    }

    constexpr float graph_atol = 5.0e-4f;
    constexpr float graph_rtol = 5.0e-4f;
    for (int i = 0; i < n_embd; ++i) {
        TEST_ASSERT_MSG(nearly_equal(gpu_working[(size_t) i], graph_working[(size_t) i], graph_atol, graph_rtol),
                        "working graph mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_working_devparam[(size_t) i], graph_working[(size_t) i], graph_atol, graph_rtol),
                        "working devparam graph mismatch");
    }
    for (int i = 0; i < n_hc; ++i) {
        TEST_ASSERT_MSG(nearly_equal(gpu_post[(size_t) i], graph_post[(size_t) i], graph_atol, graph_rtol),
                        "post graph mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_post_devparam[(size_t) i], graph_post[(size_t) i], graph_atol, graph_rtol),
                        "post devparam graph mismatch");
    }
    for (int i = 0; i < n_hc * n_hc; ++i) {
        TEST_ASSERT_MSG(nearly_equal(gpu_comb[(size_t) i], graph_comb[(size_t) i], graph_atol, graph_rtol),
                        "comb graph mismatch");
        TEST_ASSERT_MSG(nearly_equal(gpu_comb_devparam[(size_t) i], graph_comb[(size_t) i], graph_atol, graph_rtol),
                        "comb devparam graph mismatch");
    }

    ggml_backend_buffer_free(buf);
    ggml_gallocr_free(graph_alloc);
    ggml_free(ctx);
}

// The stale-boundary guard in deepseek4_step_layer_range must fire before any
// backend, cache, or weight access, so stub weights and a null backend are
// sufficient to pin it.
static void test_layer_range_rejects_stale_hc_boundary() {
    std::fprintf(stderr, "  test_layer_range_rejects_stale_hc_boundary ...");
    DeepSeek4Weights w;
    w.n_layer = 4;
    w.n_embd = 8;
    w.n_hc = 4;
    DeepSeek4Cache cache;

    const int n_tokens = 1;
    const size_t hc_dim = (size_t) w.n_embd * (size_t) w.n_hc;

    // Later-shard call where embed aliases hc_state but the carried state has
    // a stale size: must fail without resizing, because a resize would free
    // the buffer embed points into.
    std::vector<float> hc_state(hc_dim / 2, 0.0f);
    const float * stale_alias = hc_state.data();
    bool ok = deepseek4_step_layer_range(
        /*backend=*/nullptr, /*device=*/0, w, cache, hc_state,
        stale_alias, n_tokens, /*kv_start=*/0,
        /*layer_begin=*/2, /*layer_end=*/4, /*out_logits=*/nullptr);
    TEST_ASSERT_MSG(!ok, "stale aliased HC boundary state must be rejected");
    TEST_ASSERT_MSG(hc_state.size() == hc_dim / 2,
                    "rejected call must not resize the aliased HC state");
    TEST_ASSERT_MSG(cache.layer_range_cache == nullptr,
                    "guard must fire before the layer-range cache is created");

    // Later-shard call with no boundary state at all.
    std::vector<float> missing_state;
    ok = deepseek4_step_layer_range(
        nullptr, 0, w, cache, missing_state,
        /*embed=*/nullptr, n_tokens, 0, 2, 4, nullptr);
    TEST_ASSERT_MSG(!ok, "missing HC boundary state must be rejected");
    TEST_ASSERT_MSG(cache.layer_range_cache == nullptr,
                    "guard must fire before the layer-range cache is created");
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
static void test_hc_scratch_per_device() {
    std::fprintf(stderr, "  test_hc_scratch_per_device ...");
    if (ggml_backend_cuda_get_device_count() < 2) {
        std::fprintf(stderr, " skipped (requires two GPU devices)\n");
        return;
    }

    constexpr int n_embd = 32;
    constexpr int n_hc = 4;
    constexpr int sinkhorn_iters = 6;
    constexpr float hc_eps = 1.0e-6f;
    constexpr int mix_dim = 2 * n_hc + n_hc * n_hc;
    constexpr int hc_dim = n_embd * n_hc;

    std::vector<float> hc_state((size_t) hc_dim);
    std::iota(hc_state.begin(), hc_state.end(), -16.0f);
    for (float & value : hc_state) value *= 0.01f;
    std::vector<ggml_fp16_t> fn_f16((size_t) mix_dim * (size_t) hc_dim,
                                     ggml_fp32_to_fp16(0.0f));
    std::vector<float> scale((size_t) mix_dim, 0.0f);
    scale[0] = 1.0f;
    scale[1] = 1.0f;
    scale[2] = 1.0f;
    std::vector<float> base((size_t) mix_dim, 0.0f);

    struct Result {
        bool ok = false;
        std::vector<float> working;
        std::vector<float> post;
        std::vector<float> comb;

        Result(int embd, int hc)
            : working((size_t) embd),
              post((size_t) hc),
              comb((size_t) hc * (size_t) hc) {}
    };

    auto run_on_worker = [&](int device, Result & result) {
        std::thread worker([&, device]() {
            if (!deepseek4_cuda_hc_set_device(device)) {
                return;
            }
            ggml_backend_t dev_backend = ggml_backend_cuda_init(device);
            if (!dev_backend) {
                return;
            }
            ggml_context * ctx = make_test_context(1u << 16);
            ggml_tensor * fn_t =
                ctx ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hc_dim, mix_dim) : nullptr;
            ggml_backend_buffer_t buf =
                fn_t ? ggml_backend_alloc_ctx_tensors(ctx, dev_backend) : nullptr;
            if (buf) {
                ggml_backend_tensor_set(fn_t, fn_f16.data(), 0,
                                        fn_f16.size() * sizeof(ggml_fp16_t));
                result.ok = deepseek4_cuda_hc_pre(
                    hc_state.data(), fn_t->data, scale.data(), base.data(),
                    n_embd, n_hc, sinkhorn_iters, hc_eps,
                    result.working.data(), result.post.data(), result.comb.data());
                ggml_backend_buffer_free(buf);
            }
            if (ctx) ggml_free(ctx);
            ggml_backend_free(dev_backend);
        });
        worker.join();
    };

    Result first_device(n_embd, n_hc);
    Result second_device(n_embd, n_hc);
    Result first_device_again(n_embd, n_hc);
    run_on_worker(0, first_device);
    run_on_worker(1, second_device);
    run_on_worker(0, first_device_again);

    TEST_ASSERT_MSG(first_device.ok, "HC direct call failed on GPU device 0");
    TEST_ASSERT_MSG(second_device.ok, "HC direct call failed on GPU device 1");
    TEST_ASSERT_MSG(first_device_again.ok, "HC direct call failed after returning to GPU device 0");
    if (first_device.ok && second_device.ok && first_device_again.ok) {
        for (int i = 0; i < n_embd; ++i) {
            TEST_ASSERT(nearly_equal(first_device.working[(size_t) i],
                                     second_device.working[(size_t) i]));
            TEST_ASSERT(nearly_equal(first_device.working[(size_t) i],
                                     first_device_again.working[(size_t) i]));
        }
        for (int i = 0; i < n_hc; ++i) {
            TEST_ASSERT(nearly_equal(first_device.post[(size_t) i],
                                     second_device.post[(size_t) i]));
        }
        for (int i = 0; i < n_hc * n_hc; ++i) {
            TEST_ASSERT(nearly_equal(first_device.comb[(size_t) i],
                                     second_device.comb[(size_t) i]));
        }
    }
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_hc_set_device_contract() {
    std::fprintf(stderr, "  test_hc_set_device_contract ...");
    // Device selection is per host thread; run on a worker so the rejected
    // selections cannot leave sticky CUDA error state on the main thread.
    std::thread worker([]() {
        TEST_ASSERT_MSG(!deepseek4_cuda_hc_set_device(-1),
                        "negative device must be rejected");
        const int device_count = ggml_backend_cuda_get_device_count();
        TEST_ASSERT_MSG(!deepseek4_cuda_hc_set_device(device_count),
                        "out-of-range device must be rejected");
        if (device_count > 0) {
            TEST_ASSERT_MSG(deepseek4_cuda_hc_set_device(0),
                            "selecting device 0 failed");
        }
    });
    worker.join();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_cuda_graph_overrides_restore_nested_state() {
    std::fprintf(stderr, "  test_cuda_graph_overrides_restore_nested_state ...");

    const bool initial_disabled =
        ggml_backend_cuda_set_graphs_disabled_override(false);
    const int initial_mmvq =
        ggml_backend_cuda_set_mmvq_max_ncols_override(0);
    const bool initial_skip =
        ggml_backend_cuda_set_skip_props_check(false);

    {
        ScopedCudaGraphOverrides outer(
            /*disable_graphs=*/true,
            /*mmvq_max_ncols=*/4,
            /*skip_property_check=*/true);
        TEST_ASSERT(ggml_backend_cuda_set_graphs_disabled_override(true));
        TEST_ASSERT(ggml_backend_cuda_set_mmvq_max_ncols_override(4) == 4);
        TEST_ASSERT(ggml_backend_cuda_set_skip_props_check(true));

        {
            ScopedCudaGraphOverrides inner(
                /*disable_graphs=*/true,
                /*mmvq_max_ncols=*/2,
                /*skip_property_check=*/true);
            TEST_ASSERT(ggml_backend_cuda_set_graphs_disabled_override(true));
            TEST_ASSERT(ggml_backend_cuda_set_mmvq_max_ncols_override(2) == 2);
            TEST_ASSERT(ggml_backend_cuda_set_skip_props_check(true));
        }

        TEST_ASSERT(ggml_backend_cuda_set_graphs_disabled_override(true));
        TEST_ASSERT(ggml_backend_cuda_set_mmvq_max_ncols_override(4) == 4);
        TEST_ASSERT(ggml_backend_cuda_set_skip_props_check(true));
    }

    TEST_ASSERT(!ggml_backend_cuda_set_graphs_disabled_override(false));
    TEST_ASSERT(ggml_backend_cuda_set_mmvq_max_ncols_override(0) == 0);
    TEST_ASSERT(!ggml_backend_cuda_set_skip_props_check(false));

    ggml_backend_cuda_set_graphs_disabled_override(initial_disabled);
    ggml_backend_cuda_set_mmvq_max_ncols_override(initial_mmvq);
    ggml_backend_cuda_set_skip_props_check(initial_skip);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_cuda_graph_rebuild_generation_guard() {
    std::fprintf(stderr, "  test_cuda_graph_rebuild_generation_guard ...");
    if (ggml_backend_cuda_get_device_count() <= 0) {
        std::fprintf(stderr, " skipped (no GPU device)\n");
        return;
    }
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (!gpu) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT_MSG(cpu != nullptr, "CPU fallback backend init failed");
    if (!cpu) {
        ggml_backend_free(gpu);
        std::fprintf(stderr, " FAIL\n");
        return;
    }

    std::vector<uint8_t> arena(1024 * 1024);
    const void * first_graph_key = nullptr;
    auto run_generation = [&](bool square, float expected,
                              bool retire_after) -> bool {
        ggml_init_params params{};
        params.mem_size = arena.size();
        params.mem_buffer = arena.data();
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        if (!ctx) return false;

        ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_input(input);
        ggml_tensor * output = square
            ? ggml_sqr(ctx, input)
            : ggml_neg(ctx, input);
        ggml_set_output(output);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, output);

        // Both generations intentionally reuse the exact metadata address,
        // which reproduces the verifier LRU slot's pointer-key collision.
        ggml_tensor * graph_key = ggml_graph_node(graph, 0);
        if (!first_graph_key) {
            first_graph_key = graph_key;
        } else {
            TEST_ASSERT(graph_key == first_graph_key);
        }

        // The generic scheduler contract requires a CPU fallback as its final
        // backend even when every operation in this graph stays on the GPU.
        ggml_backend_t backends[] = {gpu, cpu};
        ggml_backend_sched_t sched = ggml_backend_sched_new(
            backends, nullptr, 2, 64, false, true);
        if (sched) {
            // Match the fused verifier: inputs and outputs are explicitly
            // pinned to the main GPU before the scheduler allocates splits.
            ggml_backend_sched_set_tensor_backend(sched, input, gpu);
            ggml_backend_sched_set_tensor_backend(sched, output, gpu);
        }
        bool ok = sched && ggml_backend_sched_alloc_graph(sched, graph);
        const float value = 3.0f;
        if (ok) {
            for (int warm = 0; warm < 3 && ok; ++warm) {
                // The scheduler allocator may legally reuse the input buffer
                // for this unary output. Production uploads fresh inputs on
                // every replay, so mirror that contract for each warmup.
                ggml_backend_tensor_set(input, &value, 0, sizeof(value));
                ScopedCudaGraphOverrides force_replay(
                    /*disable_graphs=*/false,
                    /*mmvq_max_ncols=*/0,
                    /*skip_property_check=*/true);
                ok = ggml_backend_sched_graph_compute(sched, graph) ==
                    GGML_STATUS_SUCCESS;
            }
        }
        float actual = 0.0f;
        if (ok) {
            ggml_backend_tensor_get(output, &actual, 0, sizeof(actual));
            ok = nearly_equal(actual, expected, 1.0e-6f, 1.0e-6f);
            if (!ok) {
                std::fprintf(stderr,
                             " graph output=%g expected=%g;", actual,
                             expected);
            }
        }
        if (retire_after) {
            ggml_backend_cuda_graph_invalidate_range(
                gpu, arena.data(), arena.size());
        }
        if (sched) ggml_backend_sched_free(sched);
        ggml_free(ctx);
        return ok;
    };

    TEST_ASSERT_MSG(run_generation(true, 9.0f, false),
                    "first graph generation failed");
    TEST_ASSERT_MSG(run_generation(false, -3.0f, true),
                    "rebuilt graph replayed stale executable");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_hc_scratch_shape_capacity() {
    std::fprintf(stderr, "  test_hc_scratch_shape_capacity ...");
    if (!deepseek4_cuda_hc_set_device(0)) {
        std::fprintf(stderr, " skipped (no GPU device)\n");
        return;
    }
    ggml_backend_t backend = get_shared_gpu_backend();
    if (!backend) {
        std::fprintf(stderr, " skipped (no GPU backend)\n");
        return;
    }

    constexpr int sinkhorn_iters = 6;
    constexpr float hc_eps = 1.0e-6f;
    // Grow both shape axes past the first call, then shrink back: every run
    // must stay correct while the per-device scratch reallocates and reuses.
    const int shapes[][2] = {{32, 2}, {192, 8}, {512, 4}, {32, 2}};

    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    for (const auto & shape : shapes) {
        const int n_embd = shape[0];
        const int n_hc = shape[1];
        const int hc_dim = n_embd * n_hc;
        const int mix_dim = 2 * n_hc + n_hc * n_hc;

        std::vector<float> hc_state((size_t) hc_dim);
        std::vector<ggml_fp16_t> fn_f16((size_t) mix_dim * (size_t) hc_dim);
        std::vector<float> scale((size_t) mix_dim, 0.0f);
        std::vector<float> base((size_t) mix_dim);
        for (float & v : hc_state) v = dist(rng);
        for (ggml_fp16_t & v : fn_f16) v = ggml_fp32_to_fp16(dist(rng));
        scale[0] = 0.9f;
        scale[1] = 1.05f;
        scale[2] = 1.0f;
        for (float & v : base) v = 0.1f * dist(rng);

        std::vector<float> ref_working;
        std::vector<float> ref_post;
        std::vector<float> ref_comb;
        test_reference_hc_pre(hc_state, fn_f16, scale, base, n_embd, n_hc,
                              sinkhorn_iters, hc_eps,
                              ref_working, ref_post, ref_comb);

        ggml_context * ctx = make_test_context(1u << 16);
        TEST_ASSERT_MSG(ctx != nullptr, "ggml_init failed");
        if (!ctx) break;
        ggml_tensor * fn_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hc_dim, mix_dim);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        TEST_ASSERT_MSG(buf != nullptr, "ggml backend buffer alloc failed");
        if (!buf) {
            ggml_free(ctx);
            break;
        }
        ggml_backend_tensor_set(fn_t, fn_f16.data(), 0,
                                fn_f16.size() * sizeof(ggml_fp16_t));

        std::vector<float> working((size_t) n_embd);
        std::vector<float> post((size_t) n_hc);
        std::vector<float> comb((size_t) n_hc * (size_t) n_hc);
        const bool ok = deepseek4_cuda_hc_pre(
            hc_state.data(), fn_t->data, scale.data(), base.data(),
            n_embd, n_hc, sinkhorn_iters, hc_eps,
            working.data(), post.data(), comb.data());
        TEST_ASSERT_MSG(ok, "HC pre failed after scratch shape change");
        if (ok) {
            for (int i = 0; i < n_embd; ++i) {
                TEST_ASSERT_MSG(
                    nearly_equal(working[(size_t) i], ref_working[(size_t) i], 2.0e-4f, 2.0e-4f),
                    "working mismatch after scratch shape change");
            }
            for (int i = 0; i < n_hc; ++i) {
                TEST_ASSERT_MSG(
                    nearly_equal(post[(size_t) i], ref_post[(size_t) i], 2.0e-4f, 2.0e-4f),
                    "post mismatch after scratch shape change");
            }
            for (int i = 0; i < n_hc * n_hc; ++i) {
                TEST_ASSERT_MSG(
                    nearly_equal(comb[(size_t) i], ref_comb[(size_t) i], 2.0e-4f, 2.0e-4f),
                    "comb mismatch after scratch shape change");
            }
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}
#endif
#endif

static void test_paged_lone_prompt_limits() {
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};
    PagedKvPool pool(32, 6, 16);
    DeepSeek4BatchEngine engine(backend, pool, 256, 16);
    TEST_ASSERT(engine.step_plan_limits(0).max_prefill_tokens_per_sequence == 4);

    const auto first = engine.admit(1, std::vector<int32_t>(32, 1), SamplerCfg{});
    TEST_ASSERT(first.status == BatchEngine::AdmitResult::Status::admitted);
    auto single = plan_prefill_slices({{first.slot, 0}}, engine.step_plan_limits(0));
    TEST_ASSERT(single.size() == 1 && single[0].max_tokens == 16);

    const auto second = engine.admit(2, std::vector<int32_t>(64, 1), SamplerCfg{});
    TEST_ASSERT(second.status == BatchEngine::AdmitResult::Status::admitted);
    auto shared = plan_prefill_slices(
        {{first.slot, 0}, {second.slot, 1}}, engine.step_plan_limits(0));
    TEST_ASSERT(shared.size() == 2 && shared[0].max_tokens == 4 &&
                shared[1].max_tokens == 4);

    TEST_ASSERT(engine.slots_.append_prefill(first.slot, 32).ok);
    engine.slots_.commit_prefill(first.slot);
    auto mixed = plan_prefill_slices({{second.slot, 1}}, engine.step_plan_limits(1));
    TEST_ASSERT(mixed.size() == 1 && mixed[0].max_tokens == 4);

    engine.retire(first.slot);
    single = plan_prefill_slices({{second.slot, 1}}, engine.step_plan_limits(0));
    TEST_ASSERT(single.size() == 1 && single[0].max_tokens == 16);

    backend.moe_hybrid_ = std::make_unique<MoeHybridStorage>();
    TEST_ASSERT(engine.step_plan_limits(0).max_prefill_sequences == 10);
    TEST_ASSERT(engine.step_plan_limits(8).max_prefill_sequences == 2);
    TEST_ASSERT(engine.step_plan_limits(10).max_prefill_sequences == 0);
    single = plan_prefill_slices({{second.slot, 1}}, engine.step_plan_limits(0));
    TEST_ASSERT(single.size() == 1 && single[0].max_tokens == 1);

    // Resident V4.1 hybrid placements (hc_staggered_pre=true) support multi-row
    // gathered prefill (up to 16 rows lone, 8 rows concurrent) using the
    // batched paged MLA and grouped compressor kernels.
    backend.w_.hc_staggered_pre = true;
    single = plan_prefill_slices({{second.slot, 1}}, engine.step_plan_limits(0));
    TEST_ASSERT(single.size() == 1 && single[0].max_tokens == 16);
    single = plan_prefill_slices({{second.slot, 1}}, engine.step_plan_limits(1));
    TEST_ASSERT(single.size() == 1 && single[0].max_tokens == 16);
    const auto third = engine.admit(3, std::vector<int32_t>(64, 1), SamplerCfg{});
    TEST_ASSERT(third.status == BatchEngine::AdmitResult::Status::admitted);
    shared = plan_prefill_slices(
        {{second.slot, 1}, {third.slot, 2}}, engine.step_plan_limits(0));
    TEST_ASSERT(shared.size() == 2 && shared[0].max_tokens == 8 &&
                shared[1].max_tokens == 8);
    engine.retire(third.slot);

    // Streamed-expert hybrid placements (such as ds41-halo) cap steps at the
    // mailbox row limit (8 rows) and keep one prompt token per lane.
    backend.moe_hybrid_->layers.resize(1);
    backend.moe_hybrid_->layers[0].n_streamed = 1;
    TEST_ASSERT(backend.moe_hybrid_->streams_cold_experts());
    TEST_ASSERT(engine.step_plan_limits(0).max_prefill_sequences == 8);
    TEST_ASSERT(engine.step_plan_limits(8).max_prefill_sequences == 0);
    TEST_ASSERT(engine.step_plan_limits(9).max_prefill_sequences == 0);
    single = plan_prefill_slices({{second.slot, 1}}, engine.step_plan_limits(0));
    TEST_ASSERT(single.size() == 1 && single[0].max_tokens == 1);
}

// Paged prefix checkpoints: a staged prompt stops at its capture cut, the
// capture saves the staging cache there, and a later prompt that starts with
// the same tokens resumes staging from it.
static void test_paged_prefix_checkpoints() {
    std::fprintf(stderr, "  paged prefix checkpoints...");
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};

    // The staged chunks end exactly at every cut, then run on to the prefix.
    DeepSeek4StagedPrefill item;
    item.prefix = 3000;
    item.cuts = {1499, 2600};
    int at_cuts = 0;
    while (item.done < item.prefix) {
        const int n = backend.staged_chunk_rows(item, 2048);
        TEST_ASSERT(n >= min_rows && n <= item.stop() - item.done);
        if (n < min_rows || n > item.stop() - item.done) break;
        item.done += n;
        at_cuts += std::binary_search(item.cuts.begin(), item.cuts.end(), item.done);
    }
    TEST_ASSERT(at_cuts == 2 && item.done == item.prefix);

    constexpr int ctx = 128;
    backend.backend_ = ggml_backend_cpu_init();
    backend.snap_backend_ = ggml_backend_cpu_init();
    backend.cfg_.paged_attention = true;
    backend.text_staging_ = true;
    backend.w_.n_layer = 1;
    backend.w_.n_embd = 4;
    backend.w_.n_hc = 1;
    backend.w_.n_vocab = 3;
    backend.w_.head_dim = 4;
    backend.w_.n_swa = 8;
    backend.w_.n_indexer_head_dim = 2;
    backend.w_.compress_ratios = {4};
    backend.image_staging_caches_.push_back(std::make_unique<DeepSeek4Cache>());
    if (!backend.backend_ || !backend.snap_backend_ ||
        !create_deepseek4_cache(backend.backend_, backend.w_, ctx, backend.cache_) ||
        !create_deepseek4_cache(backend.backend_, backend.w_, ctx, *backend.image_staging_caches_[0])) {
        TEST_ASSERT_MSG(false, "staging caches could not be created");
        return;
    }
    PagedKvPool pool(32, 2, 16);
    DeepSeek4BatchEngine engine(backend, pool, ctx, 16);
    TEST_ASSERT(engine.supports_prefix_store());
    using Status = BatchEngine::AdmitResult::Status;
    std::vector<int32_t> prompt(80);
    std::iota(prompt.begin(), prompt.end(), 1);

    // As if the prefill had run to `cut`: a known state in the staging cache.
    const auto reach = [](DeepSeek4StagedPrefill & staged, int cut) {
        DeepSeek4Cache & cache = *staged.staging;
        write_tensor_pattern(cache.layers[0].raw_kv, 13);
        write_tensor_pattern(cache.layers[0].comp_kv, 31);
        write_tensor_pattern(cache.hc_state, 47);
        cache.cur_pos = staged.done = cut;
        cache.layers[0].n_comp = cache.layers[0].n_index_comp = cut / 4;
    };

    // Restore points closer than a chunk to the one kept before them are
    // skipped (so is a capture there), and the rows after the last cut, too
    // few for a chunk, go to the gathered prefill.
    PrefixStorePlan plan;
    plan.restore_points = {3, 30, 32, 64, 66, 77};
    plan.capture = {1, {3, 66}};
    auto admitted = engine.admit_with_prefix(1, prompt, SamplerCfg{}, plan);
    auto * pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(admitted.status == Status::admitted && !admitted.prefix_store.capture.valid());
    TEST_ASSERT(pending && pending->staged.cuts == std::vector<int>({30, 64, 77}) &&
                pending->staged.prefix == 77);
    engine.retire(admitted.slot);

    plan.restore_points = {30, 64};
    plan.capture = {2, {3, 64}};
    admitted = engine.admit_with_prefix(2, prompt, SamplerCfg{}, plan);
    TEST_ASSERT(admitted.status == Status::admitted && admitted.prefix_store.capture == plan.capture);
    pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(pending && pending->staged.stop() == 30);
    if (!pending) return;
    pending->staged.done = 30;
    TEST_ASSERT(pending->staged.stop() == 64);
    reach(pending->staged, 64);
    const auto raw = read_tensor_bytes(pending->staged.staging->layers[0].raw_kv);
    const auto comp = read_tensor_rows(pending->staged.staging->layers[0].comp_kv, 16);
    engine.save_capture(*pending);
    TEST_ASSERT(pending->staged.stop() == pending->staged.prefix);
    // Reported with the slot's next prefill output, never a failed one.
    std::vector<BatchEngine::PrefillOutput> outputs(1);
    outputs[0].slot = admitted.slot;
    outputs[0].status = BatchEngine::PrefillOutput::Status::failed;
    engine.report_captures(outputs);
    TEST_ASSERT(!outputs[0].prefix_store.attempted());
    outputs[0].status = BatchEngine::PrefillOutput::Status::advanced;
    engine.report_captures(outputs);
    const PrefixStoreEvent & event = outputs[0].prefix_store;
    TEST_ASSERT(event.status == PrefixStoreEvent::Status::saved && event.ticket == plan.capture);
    TEST_ASSERT(event.bytes > 0 && event.bytes == engine.estimate_prefix_store_bytes(64));
    engine.retire(admitted.slot);

    // The next turn stages from the checkpoint.
    prompt.resize(100, 7);
    PrefixStorePlan next;
    next.restore = plan.capture.checkpoint;
    next.restore_points = {30, 64, 90};
    admitted = engine.admit_with_prefix(3, prompt, SamplerCfg{}, next);
    TEST_ASSERT(admitted.status == Status::admitted && admitted.prefix_store.restore_attempted &&
                admitted.prefix_store.restored == next.restore);
    pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(pending && pending->staged.done == 64 && pending->staged.restored == 64 &&
                pending->staged.prefix == 99 && pending->staged.stop() == 90);
    if (!pending) return;
    const DeepSeek4Cache & restored = *pending->staged.staging;
    TEST_ASSERT(restored.cur_pos == 64 && restored.layers[0].n_comp == 16);
    TEST_ASSERT(read_tensor_bytes(restored.layers[0].raw_kv) == raw);
    TEST_ASSERT(read_tensor_rows(restored.layers[0].comp_kv, 16) == comp);
    engine.retire(admitted.slot);

    // A restore at a skipped point: the first chunk still spans a chunk's rows.
    PrefixStorePlan skipped = next;
    skipped.restore_points = {30, 62, 64, 68, 90};
    admitted = engine.admit_with_prefix(7, prompt, SamplerCfg{}, skipped);
    pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(admitted.prefix_store.restored == next.restore && pending &&
                pending->staged.cuts == std::vector<int>({90}));
    engine.retire(admitted.slot);

    // Too few rows after the restore for a chunk: the gathered prefill takes them.
    const std::vector<int32_t> short_tail(prompt.begin(), prompt.begin() + 66);
    admitted = engine.admit_with_prefix(4, short_tail, SamplerCfg{}, next);
    pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(admitted.prefix_store.restored == next.restore && pending &&
                pending->staged.prefix == 64 && pending->staged.finished());
    engine.retire(admitted.slot);

    // Other tokens under that id: admitted cold, and the payload stays.
    prompt[10] = 0;
    admitted = engine.admit_with_prefix(5, prompt, SamplerCfg{}, next);
    TEST_ASSERT(admitted.status == Status::admitted && admitted.prefix_store.restore_attempted &&
                admitted.prefix_store.invalidated == next.restore && !admitted.prefix_store.restored.valid());
    TEST_ASSERT(engine.prefix_checkpoint_restorable(next.restore));
    engine.retire(admitted.slot);

    // A capture its request never reported goes with the slot.
    plan.capture = {3, {5, 64}};
    admitted = engine.admit_with_prefix(6, prompt, SamplerCfg{}, plan);
    pending = engine.pending_image(admitted.slot);
    TEST_ASSERT(pending != nullptr);
    if (!pending) return;
    reach(pending->staged, 64);
    engine.save_capture(*pending);
    TEST_ASSERT(engine.prefix_checkpoint_restorable(plan.capture.checkpoint));
    engine.retire(admitted.slot);
    TEST_ASSERT(!engine.prefix_checkpoint_restorable(plan.capture.checkpoint));

    engine.discard_prefix_store(next.restore);
    TEST_ASSERT(!engine.prefix_checkpoint_restorable(next.restore));
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

// Helper: 6-layer DS4.1 shared compressed cache geometry:
//   layers 0,1: raw-only (ratio 0)
//   layer 2: KV+index source (ratio 2, 64 groups/block)
//   layer 3: reader of layer 2 (ratio 2, no comp_kv)
//   layer 4: KV+index source (ratio 1, 128 groups/block, stateless)
//   layer 5: reader of layer 4 (ratio 1, no comp_kv)
static bool init_ds41_paged_test_backend(DeepSeek4Backend & backend,
                                         uint32_t slots, uint32_t ctx,
                                         uint32_t physical_blocks) {
    backend.backend_ = ggml_backend_cpu_init();
    backend.snap_backend_ = ggml_backend_cpu_init();
    backend.cfg_.paged_attention = true;
    backend.text_staging_ = false;
    backend.w_.n_layer = 6;
    backend.w_.n_embd = 4;
    backend.w_.n_hc = 1;
    backend.w_.n_vocab = 2048;
    backend.w_.head_dim = 4;
    backend.w_.n_swa = 128;
    backend.w_.n_indexer_head_dim = 2;
    backend.w_.compress_ratios = {0, 0, 2, 2, 1, 1};
    backend.w_.kv_src = {-1, -1, 2, 2, 4, 4};
    backend.w_.kv_source_flags = {0, 0, 1, 0, 1, 0};
    backend.w_.index_source_flags = {0, 0, 1, 0, 1, 0};
    return backend.backend_ && backend.snap_backend_ &&
           create_deepseek4_paged_cache(backend.backend_, backend.w_, slots,
                                        ctx, physical_blocks, backend.paged_cache_);
}

static void seed_ds41_paged_slot(DeepSeek4BatchEngine & engine,
                                 DeepSeek4Backend & backend,
                                 int slot, int tokens,
                                 const std::vector<int32_t> & prompt,
                                 uint8_t tag) {
    // Advance BatchSlotManager to `tokens` and sync host block table.
    auto chunk = engine.slots_.append_prefill(slot, tokens);
    TEST_ASSERT(chunk.ok && (int)chunk.rows.size() == tokens);
    TEST_ASSERT(engine.sync_slot_table(slot));
    const int32_t * bt = engine.host_tables_.data() + (size_t)slot * engine.stride_;
    DeepSeek4PagedCache & pc = backend.paged_cache_;

    // Fill slot-local raw_kv and compressor states for all layers.
    for (size_t il = 0; il < pc.layers.size(); ++il) {
        auto & L = pc.layers[il];
        if (L.raw_kv) {
            const size_t plane = L.raw_kv->nb[2];
            auto * dst = static_cast<uint8_t *>(L.raw_kv->data) + (size_t)slot * plane;
            for (size_t i = 0; i < plane; ++i) dst[i] = static_cast<uint8_t>((tag + il * 7 + i) & 0xFF);
        }
        if (L.attn_compressor.state_kv) {
            const size_t plane = L.attn_compressor.state_kv->nb[2];
            auto * dst = static_cast<uint8_t *>(L.attn_compressor.state_kv->data) + (size_t)slot * plane;
            for (size_t i = 0; i < plane; ++i) dst[i] = static_cast<uint8_t>((tag + 33 + il + i) & 0xFF);
        }
        if (L.attn_compressor.state_score) {
            const size_t plane = L.attn_compressor.state_score->nb[2];
            auto * dst = static_cast<uint8_t *>(L.attn_compressor.state_score->data) + (size_t)slot * plane;
            for (size_t i = 0; i < plane; ++i) dst[i] = static_cast<uint8_t>((tag + 65 + il + i) & 0xFF);
        }
        if (L.comp_kv && L.ratio > 0) {
            const int per_block = 128 / (int)L.ratio;
            const int n_comp = tokens / (int)L.ratio;
            for (int g = 0; g < n_comp; ++g) {
                const int phys = bt[g / per_block];
                const int row = phys * per_block + (g % per_block);
                auto * dst = static_cast<uint8_t *>(L.comp_kv->data) + (size_t)row * L.comp_kv->nb[1];
                for (size_t i = 0; i < L.comp_kv->nb[1]; ++i) {
                    dst[i] = static_cast<uint8_t>((tag + il * 17 + g * 3 + i) & 0xFF);
                }
                if (L.index_comp_kv) {
                    auto * idst = static_cast<uint8_t *>(L.index_comp_kv->data) +
                                  (size_t)row * L.index_comp_kv->nb[1];
                    for (size_t i = 0; i < L.index_comp_kv->nb[1]; ++i) {
                        idst[i] = static_cast<uint8_t>((tag + 101 + il * 13 + g * 5 + i) & 0xFF);
                    }
                }
            }
        }
    }
    if ((size_t)slot < pc.engram_tokens.size()) {
        pc.engram_tokens[(size_t)slot].reset();
        for (int p = 0; p < tokens && p < (int)prompt.size(); ++p) {
            pc.engram_tokens[(size_t)slot].put(p, prompt[(size_t)p]);
        }
    }
}

static void test_ds41_paged_l1_gpu_pins_and_tail_cow() {
    std::fprintf(stderr, "  test_ds41_paged_l1_gpu_pins_and_tail_cow ...");
    constexpr uint32_t ctx = 512;
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};
    if (!init_ds41_paged_test_backend(backend, /*slots=*/3, ctx, /*physical_blocks=*/10)) {
        TEST_ASSERT_MSG(false, "DS4.1 paged test backend init failed");
        backend.shutdown();
        return;
    }
    PagedKvPool pool(/*physical_blocks=*/10, /*max_sequences=*/3, /*block_size=*/128);
    DeepSeek4BatchEngine engine(backend, pool, (int)ctx, 16);
    TEST_ASSERT(engine.supports_prefix_store());
    TEST_ASSERT(engine.prefix_store_in_backend_snapshots());

    // Capture a non-128-aligned checkpoint at tokens=150 (1 full block + 22 partial tail).
    std::vector<int32_t> prompt(150);
    std::iota(prompt.begin(), prompt.end(), 10);
    PrefixStorePlan cold;
    auto a0 = engine.admit_with_prefix(1, prompt, SamplerCfg{}, cold);
    TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted && a0.slot == 0);
    seed_ds41_paged_slot(engine, backend, a0.slot, 150, prompt, /*tag=*/0x21);
    const int32_t orig_block0 = engine.host_tables_[0];

    std::vector<int32_t> hist;
    TEST_ASSERT(engine.slot_committed_history(a0.slot, hist) && hist == prompt);

    const PrefixCaptureTicket t1{1, {1, 150}};
    const PrefixStoreEvent ev = engine.capture_slot_prefix(a0.slot, t1);
    TEST_ASSERT(ev.status == PrefixStoreEvent::Status::saved);
    TEST_ASSERT(ev.bytes == engine.estimate_prefix_store_bytes(150));
    engine.retire(a0.slot);

    // Block 0 stays pinned in GPU VRAM after slot 0 retires.
    TEST_ASSERT(pool.pinned_only_block_count() == 1);

    // Admit two concurrent continuations restoring checkpoint #1 via Direct Paged Restore:
    // both share physical block 0 (zero-copy L1) while each owns a distinct private CoW tail block.
    std::vector<int32_t> p2 = prompt;
    p2.resize(165, 500);
    std::vector<int32_t> p3 = prompt;
    p3.resize(165, 600);
    PrefixStorePlan restore_plan;
    restore_plan.restore = t1.checkpoint;

    auto a2 = engine.admit_with_prefix(2, p2, SamplerCfg{}, restore_plan);
    auto a3 = engine.admit_with_prefix(3, p3, SamplerCfg{}, restore_plan);
    TEST_ASSERT(a2.status == BatchEngine::AdmitResult::Status::admitted &&
                a2.prefix_store.restored == restore_plan.restore);
    TEST_ASSERT(a3.status == BatchEngine::AdmitResult::Status::admitted &&
                a3.prefix_store.restored == restore_plan.restore);
    TEST_ASSERT(engine.pending_image(a2.slot) == nullptr);
    TEST_ASSERT(engine.pending_image(a3.slot) == nullptr);

    const int32_t * bt2 = engine.host_tables_.data() + (size_t)a2.slot * engine.stride_;
    const int32_t * bt3 = engine.host_tables_.data() + (size_t)a3.slot * engine.stride_;
    TEST_ASSERT(bt2[0] == orig_block0 && bt3[0] == orig_block0);
    TEST_ASSERT(bt2[1] >= 0 && bt3[1] >= 0 && bt2[1] != bt3[1] && bt2[1] != orig_block0);

    // Verify DS4.1 source layer 2 (ratio=2) tail row g=74 (inside private block 1)
    // and layer 4 (ratio=1) tail row g=149 + engram tail were restored byte-exact.
    const auto & L2 = backend.paged_cache_.layers[2];
    const auto & L4 = backend.paged_cache_.layers[4];
    const int row2_s2 = bt2[1] * 64 + (74 - 64);
    const int row2_s3 = bt3[1] * 64 + (74 - 64);
    TEST_ASSERT(std::memcmp(
        static_cast<const uint8_t *>(L2.comp_kv->data) + (size_t)row2_s2 * L2.comp_kv->nb[1],
        static_cast<const uint8_t *>(L2.comp_kv->data) + (size_t)row2_s3 * L2.comp_kv->nb[1],
        L2.comp_kv->nb[1]) == 0);
    const int row4_s2 = bt2[1] * 128 + (149 - 128);
    const int row4_s3 = bt3[1] * 128 + (149 - 128);
    TEST_ASSERT(std::memcmp(
        static_cast<const uint8_t *>(L4.comp_kv->data) + (size_t)row4_s2 * L4.comp_kv->nb[1],
        static_cast<const uint8_t *>(L4.comp_kv->data) + (size_t)row4_s3 * L4.comp_kv->nb[1],
        L4.comp_kv->nb[1]) == 0);
    TEST_ASSERT(backend.paged_cache_.engram_tokens[(size_t)a2.slot].at(149) == prompt[149]);
    TEST_ASSERT(backend.paged_cache_.engram_tokens[(size_t)a3.slot].at(149) == prompt[149]);

    // Private CoW tail isolation: mutating slot a2's tail never affects slot a3.
    auto * mut2 = static_cast<uint8_t *>(L2.comp_kv->data) + (size_t)row2_s2 * L2.comp_kv->nb[1];
    const uint8_t before3 = *(static_cast<const uint8_t *>(L2.comp_kv->data) + (size_t)row2_s3 * L2.comp_kv->nb[1]);
    mut2[0] ^= 0xFF;
    const uint8_t after3 = *(static_cast<const uint8_t *>(L2.comp_kv->data) + (size_t)row2_s3 * L2.comp_kv->nb[1]);
    TEST_ASSERT(before3 == after3);

    engine.retire(a2.slot);
    engine.retire(a3.slot);
    engine.discard_prefix_store(t1.checkpoint);
    TEST_ASSERT(pool.pinned_only_block_count() == 0);
    backend.shutdown();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds41_gpu_pin_lru_eviction_under_pool_pressure() {
    std::fprintf(stderr, "  test_ds41_gpu_pin_lru_eviction_under_pool_pressure ...");
    constexpr uint32_t ctx = 512;
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};
    if (!init_ds41_paged_test_backend(backend, /*slots=*/2, ctx, /*physical_blocks=*/4)) {
        TEST_ASSERT_MSG(false, "DS4.1 LRU test backend init failed");
        backend.shutdown();
        return;
    }
    PagedKvPool pool(/*physical_blocks=*/4, /*max_sequences=*/2, /*block_size=*/128);
    DeepSeek4BatchEngine engine(backend, pool, (int)ctx, 16);

    // Pin cp #1 (older, 1 full block) and cp #2 (newer, 1 full block).
    std::vector<int32_t> p1(140, 11), p2(140, 22);
    PrefixStorePlan cold;
    auto s1 = engine.admit_with_prefix(1, p1, SamplerCfg{}, cold);
    TEST_ASSERT(s1.status == BatchEngine::AdmitResult::Status::admitted);
    seed_ds41_paged_slot(engine, backend, s1.slot, 140, p1, 0x11);
    TEST_ASSERT(engine.capture_slot_prefix(s1.slot, {1, {1, 140}}).status == PrefixStoreEvent::Status::saved);
    engine.retire(s1.slot);

    auto s2 = engine.admit_with_prefix(2, p2, SamplerCfg{}, cold);
    TEST_ASSERT(s2.status == BatchEngine::AdmitResult::Status::admitted);
    seed_ds41_paged_slot(engine, backend, s2.slot, 140, p2, 0x22);
    TEST_ASSERT(engine.capture_slot_prefix(s2.slot, {2, {2, 140}}).status == PrefixStoreEvent::Status::saved);
    engine.retire(s2.slot);
    TEST_ASSERT(pool.pinned_only_block_count() == 2);

    // Cold admission needing 3 blocks (200 tokens -> 2 prompt blocks + 1 decode headroom
    // = 3 blocks out of 4): must evict LRU cp #1 (1 block) and keep MRU cp #2 pinned!
    std::vector<int32_t> big(200, 33);
    auto s3 = engine.admit_with_prefix(3, big, SamplerCfg{}, cold);
    TEST_ASSERT(s3.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(engine.live_gpu_prefix(0) == nullptr);  // cp #1 evicted (LRU)
    TEST_ASSERT(engine.live_gpu_prefix(1) != nullptr);  // cp #2 kept (MRU)
    // Both snapshots remain restorable in host RAM even after cp #1's GPU pin was evicted!
    TEST_ASSERT(engine.prefix_checkpoint_restorable({1, 140}));
    TEST_ASSERT(engine.prefix_checkpoint_restorable({2, 140}));

    engine.retire(s3.slot);
    engine.unpin_all_gpu_prefixes();
    backend.shutdown();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds41_delta_capture_and_state_only_restore_with_l1_pin() {
    std::fprintf(stderr, "  test_ds41_delta_capture_and_state_only_restore_with_l1_pin ...");
    constexpr uint32_t ctx = 512;
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};
    if (!init_ds41_paged_test_backend(backend, /*slots=*/2, ctx, /*physical_blocks=*/10)) {
        TEST_ASSERT_MSG(false, "DS4.1 delta test backend init failed");
        backend.shutdown();
        return;
    }
    PagedKvPool pool(10, 2, 128);
    DeepSeek4BatchEngine engine(backend, pool, (int)ctx, 16);

    // Capture cp #1 at 150 tokens, then extend same prompt to 280 tokens and capture cp #2
    // via delta base_snap=#1.
    std::vector<int32_t> p1(150);
    std::iota(p1.begin(), p1.end(), 100);
    PrefixStorePlan cold;
    auto a1 = engine.admit_with_prefix(1, p1, SamplerCfg{}, cold);
    TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
    seed_ds41_paged_slot(engine, backend, a1.slot, 150, p1, 0x41);
    TEST_ASSERT(engine.capture_slot_prefix(a1.slot, {1, {1, 150}}).status == PrefixStoreEvent::Status::saved);
    engine.retire(a1.slot);

    std::vector<int32_t> p2 = p1;
    p2.resize(280);
    std::iota(p2.begin() + 150, p2.end(), 500);
    PrefixStorePlan restore1;
    restore1.restore = {1, 150};
    auto a2 = engine.admit_with_prefix(2, p2, SamplerCfg{}, restore1);
    TEST_ASSERT(a2.status == BatchEngine::AdmitResult::Status::admitted &&
                a2.prefix_store.restored == restore1.restore);
    // Advance remaining 130 tokens and populate tail rows [150..280).
    auto more = engine.slots_.append_prefill(a2.slot, 130);
    TEST_ASSERT(more.ok && engine.sync_slot_table(a2.slot));
    const int32_t * bt2 = engine.host_tables_.data() + (size_t)a2.slot * engine.stride_;
    auto & L4 = backend.paged_cache_.layers[4];
    for (int g = 150; g < 280; ++g) {
        const int row = bt2[g / 128] * 128 + (g % 128);
        std::memset(static_cast<uint8_t *>(L4.comp_kv->data) + (size_t)row * L4.comp_kv->nb[1],
                    0x6E, L4.comp_kv->nb[1]);
    }
    for (int p = 150; p < 280; ++p) {
        backend.paged_cache_.engram_tokens[(size_t)a2.slot].put(p, p2[(size_t)p]);
    }
    const int32_t shared_blk0 = bt2[0];
    TEST_ASSERT(engine.capture_slot_prefix(a2.slot, {2, {2, 280}}).status == PrefixStoreEvent::Status::saved);
    // Verify cp #2 preserved cp #1's leading rows via delta memcpy AND captured new rows [150..280).
    const auto & s1_l4 = backend.snapshots_[0].layers[4].comp_kv;
    const auto & s2_l4 = backend.snapshots_[1].layers[4].comp_kv;
    TEST_ASSERT(std::memcmp(s1_l4->data, s2_l4->data, (size_t)150 * s1_l4->nb[1]) == 0);
    TEST_ASSERT(static_cast<const uint8_t *>(s2_l4->data)[200 * s2_l4->nb[1]] == 0x6E);
    TEST_ASSERT(backend.snapshots_[1].engram_tokens.at(279) == p2[279]);
    engine.retire(a2.slot);

    // Compact cp #1 to state-only via drop_prefix_kv: unpins cp #1, keeps cp #2 pinned!
    TEST_ASSERT(engine.drop_prefix_kv({1, 150}));
    TEST_ASSERT(backend.snapshots_[0].state_only);
    TEST_ASSERT(engine.live_gpu_prefix(0) == nullptr);
    TEST_ASSERT(engine.live_gpu_prefix(1) != nullptr);

    // Restore state-only cp #1 using restore_kv = cp #2: STILL gets zero-copy L1 pin from cp #2!
    std::vector<int32_t> p3 = p1;
    p3.resize(160, 777);
    PrefixStorePlan state_plan;
    state_plan.restore = {1, 150};
    state_plan.restore_kv = {2, 280};
    auto a3 = engine.admit_with_prefix(3, p3, SamplerCfg{}, state_plan);
    TEST_ASSERT(a3.status == BatchEngine::AdmitResult::Status::admitted &&
                a3.prefix_store.restored == state_plan.restore);
    TEST_ASSERT(engine.host_tables_[(size_t)a3.slot * engine.stride_] == shared_blk0);

    engine.retire(a3.slot);
    engine.unpin_all_gpu_prefixes();
    backend.shutdown();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds41_snapshot_rejects_mismatched_n_comp() {
    std::fprintf(stderr, "  test_ds41_snapshot_rejects_mismatched_n_comp ...");
    constexpr uint32_t ctx = 512;
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};
    if (!init_ds41_paged_test_backend(backend, /*slots=*/1, ctx, /*physical_blocks=*/4)) {
        TEST_ASSERT_MSG(false, "DS4.1 snapshot validation test backend init failed");
        backend.shutdown();
        return;
    }
    PagedKvPool pool(4, 1, 128);
    DeepSeek4BatchEngine engine(backend, pool, (int)ctx, 16);
    std::vector<int32_t> p(256);
    std::iota(p.begin(), p.end(), 100);
    PrefixStorePlan cold;
    auto a = engine.admit_with_prefix(1, p, SamplerCfg{}, cold);
    TEST_ASSERT(a.status == BatchEngine::AdmitResult::Status::admitted);
    seed_ds41_paged_slot(engine, backend, a.slot, 256, p, 0x55);
    TEST_ASSERT(engine.capture_slot_prefix(a.slot, {1, {1, 256}}).status == PrefixStoreEvent::Status::saved);

    // Layer 2 is a kv_source with ratio=2 -> expected n_comp == 128 at cur_pos == 256.
    DeepSeek4Snapshot & snap = backend.snapshots_[0];
    TEST_ASSERT(snap.cur_pos == 256);
    TEST_ASSERT(snap.layers[2].n_comp == 128);
    TEST_ASSERT(snap.layers[2].n_index_comp == 128);

    std::string why;
    const int32_t * bt = engine.host_tables_.data() + (size_t)a.slot * engine.stride_;
    TEST_ASSERT(deepseek4_snapshot_validate(backend.w_, (int)ctx, snap, &why));
    TEST_ASSERT(restore_deepseek4_paged_slot(snap, nullptr, backend.paged_cache_,
                                             (uint32_t)a.slot, bt, engine.stride_, 0, why));

    // Truncated n_comp must be rejected by both validate() and restore_deepseek4_paged_slot().
    const int saved_n_comp = snap.layers[2].n_comp;
    snap.layers[2].n_comp = saved_n_comp - 1;
    why.clear();
    TEST_ASSERT(!deepseek4_snapshot_validate(backend.w_, (int)ctx, snap, &why));
    why.clear();
    TEST_ASSERT(!restore_deepseek4_paged_slot(snap, nullptr, backend.paged_cache_,
                                              (uint32_t)a.slot, bt, engine.stride_, 0, why));
    snap.layers[2].n_comp = saved_n_comp;

    // Truncated n_index_comp must also be rejected by both paths.
    const int saved_n_index_comp = snap.layers[2].n_index_comp;
    snap.layers[2].n_index_comp = saved_n_index_comp - 1;
    why.clear();
    TEST_ASSERT(!deepseek4_snapshot_validate(backend.w_, (int)ctx, snap, &why));
    why.clear();
    TEST_ASSERT(!restore_deepseek4_paged_slot(snap, nullptr, backend.paged_cache_,
                                              (uint32_t)a.slot, bt, engine.stride_, 0, why));
    snap.layers[2].n_index_comp = saved_n_index_comp;

    // Multi-shard range [0, 2) excludes compressing layers 2 and 4:
    // validate() requires n_comp/n_index_comp == 0 (1-row placeholder tensors) outside the range.
    const int saved_l4_comp = snap.layers[4].n_comp, saved_l4_idx = snap.layers[4].n_index_comp;
    const int64_t saved_l2_comp_ne1 = snap.layers[2].comp_kv->ne[1], saved_l2_idx_ne1 = snap.layers[2].index_comp_kv->ne[1];
    const int64_t saved_l4_comp_ne1 = snap.layers[4].comp_kv->ne[1], saved_l4_idx_ne1 = snap.layers[4].index_comp_kv->ne[1];
    snap.layers[2].n_comp = snap.layers[2].n_index_comp = 0;
    snap.layers[4].n_comp = snap.layers[4].n_index_comp = 0;
    snap.layers[2].comp_kv->ne[1] = snap.layers[2].index_comp_kv->ne[1] = 1;
    snap.layers[4].comp_kv->ne[1] = snap.layers[4].index_comp_kv->ne[1] = 1;
    why.clear();
    TEST_ASSERT(deepseek4_snapshot_validate(backend.w_, (int)ctx, snap, &why, 0, 2));
    snap.layers[2].n_comp = saved_n_comp;
    snap.layers[2].comp_kv->ne[1] = saved_l2_comp_ne1;
    why.clear();
    TEST_ASSERT(!deepseek4_snapshot_validate(backend.w_, (int)ctx, snap, &why, 0, 2));
    snap.layers[2].n_index_comp = saved_n_index_comp;
    snap.layers[2].index_comp_kv->ne[1] = saved_l2_idx_ne1;
    snap.layers[4].n_comp = saved_l4_comp;
    snap.layers[4].n_index_comp = saved_l4_idx;
    snap.layers[4].comp_kv->ne[1] = saved_l4_comp_ne1;
    snap.layers[4].index_comp_kv->ne[1] = saved_l4_idx_ne1;

    engine.retire(a.slot);
    engine.unpin_all_gpu_prefixes();
    backend.shutdown();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ds41_concurrent_disk_session_cache_roundtrip_and_memory_report() {
    std::fprintf(stderr, "  test_ds41_concurrent_disk_session_cache_roundtrip_and_memory_report ...");
    constexpr uint32_t ctx = 512;
    DeepSeek4Backend backend{DeepSeek4BackendConfig{}};
    if (!init_ds41_paged_test_backend(backend, /*slots=*/2, ctx, /*physical_blocks=*/10)) {
        TEST_ASSERT_MSG(false, "DS4.1 disk test backend init failed");
        backend.shutdown();
        return;
    }
    auto pool = std::make_unique<PagedKvPool>(10, 2, 128);
    backend.batch_engine_ = std::make_unique<DeepSeek4BatchEngine>(backend, *pool, (int)ctx, 16);
    DeepSeek4BatchEngine & engine = *backend.batch_engine_;
    TEST_ASSERT(engine.prefix_store_in_backend_snapshots());

    // Capture cp #1 at slot 0 (tokens=150), then overwrite slot 0 with tokens=160 so cp #1 moves to displaced_snapshots_[0].
    std::vector<int32_t> p1(150);
    std::iota(p1.begin(), p1.end(), 20);
    PrefixStorePlan cold;
    auto a1 = engine.admit_with_prefix(1, p1, SamplerCfg{}, cold);
    TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
    seed_ds41_paged_slot(engine, backend, a1.slot, 150, p1, 0x52);
    TEST_ASSERT(engine.capture_slot_prefix(a1.slot, {1, {1, 150}}).status == PrefixStoreEvent::Status::saved);
    engine.retire(a1.slot);

    std::vector<int32_t> p2(160);
    std::iota(p2.begin(), p2.end(), 20);
    auto a2 = engine.admit_with_prefix(2, p2, SamplerCfg{}, cold);
    TEST_ASSERT(a2.status == BatchEngine::AdmitResult::Status::admitted);
    seed_ds41_paged_slot(engine, backend, a2.slot, 160, p2, 0x63);
    TEST_ASSERT(engine.capture_slot_prefix(a2.slot, {2, {1, 160}}).status == PrefixStoreEvent::Status::saved);

    // memory_report() counts snapshots_[0] once, counts displaced_snapshots_[0] in host_state_bytes,
    // and exposes per-slot cache.slots cleanly.
    const uint64_t disp_bytes = static_cast<uint64_t>(ggml_backend_buffer_get_size(backend.displaced_snapshots_[0].buf));
    TEST_ASSERT(disp_bytes > 0);
    const auto rep_before = backend.memory_report();
    TEST_ASSERT(rep_before.available && rep_before.snapshots.size() == 1);
    TEST_ASSERT(rep_before.snapshots[0].slot == 0 && rep_before.snapshots[0].tokens == 160);
    TEST_ASSERT(rep_before.cache.slots.size() == 2);
    TEST_ASSERT(rep_before.cache.slots[(size_t)a2.slot].busy &&
                rep_before.cache.slots[(size_t)a2.slot].tokens == 160);

    // Take displaced snapshot (simulating DiskPrefixCache eviction write) -> host_state_bytes drops cleanly.
    OwnedSnapshot displaced = backend.snapshot_take_displaced(0);
    TEST_ASSERT(displaced.ctx() != nullptr && displaced.buf() != nullptr && displaced.cur_pos() == 150);
    const auto rep_after = backend.memory_report();
    TEST_ASSERT(rep_after.cache.host_state_bytes + disp_bytes == rep_before.cache.host_state_bytes);
    engine.retire(a2.slot);
    engine.discard_prefix_store({1, 160});
    TEST_ASSERT(pool->pinned_only_block_count() == 0);

    // Adopt displaced snapshot into disk staging slot 63 (kMaxSlots - 1, aux.has_tokens == false).
    constexpr int kStaging = ModelBackend::kMaxSlots - 1;
    ggml_context * adopt_ctx = displaced.ctx();
    ggml_backend_buffer_t adopt_buf = displaced.buf();
    const int adopt_pos = displaced.cur_pos();
    displaced.release();
    TEST_ASSERT(backend.snapshot_adopt(kStaging, adopt_ctx, adopt_buf, adopt_pos, -1));
    TEST_ASSERT(backend.snapshot_used(kStaging));
    TEST_ASSERT(!backend.snapshot_aux_[kStaging].has_tokens);

    // Restore from staging slot 63: succeeds without aux.tokens and NEVER pins slot 63!
    std::vector<int32_t> p3 = p1;
    p3.resize(170, 999);
    PrefixStorePlan disk_plan;
    disk_plan.restore = {(uint64_t)(kStaging + 1), 150};
    auto a3 = engine.admit_with_prefix(3, p3, SamplerCfg{}, disk_plan);
    TEST_ASSERT(a3.status == BatchEngine::AdmitResult::Status::admitted &&
                a3.prefix_store.restored == disk_plan.restore);
    engine.retire(a3.slot);
    backend.snapshot_free(kStaging);
    TEST_ASSERT(pool->pinned_only_block_count() == 0);

    backend.batch_engine_.reset();
    backend.shutdown();
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_paged_cache_allocation(ggml_backend_t backend) {
    std::fprintf(stderr, "  paged cache allocation and slot reset...");
    DeepSeek4Weights weights;
    weights.n_layer = 3;
    weights.head_dim = 16;
    weights.n_indexer_head_dim = 8;
    weights.compress_ratios = {0, 4, 128};
    DeepSeek4PagedCache cache;
    for (uint32_t slots : {1u, 3u}) {
        if (!create_deepseek4_paged_cache(backend, weights, slots, 257, 5, cache)) {
            TEST_ASSERT_MSG(false, "paged cache creation failed");
            return;
        }
        uint64_t raw_bytes = 0, compressed_bytes = 0, state_bytes = 0;
        for (const auto & layer : cache.layers) {
            raw_bytes += ggml_nbytes(layer.raw_kv);
            for (const auto * tensor : {layer.comp_kv, layer.index_comp_kv}) {
                if (tensor) compressed_bytes += ggml_nbytes(tensor);
            }
            for (auto * tensor : {layer.attn_compressor.state_kv,
                                  layer.attn_compressor.state_score,
                                  layer.indexer_compressor.state_kv,
                                  layer.indexer_compressor.state_score}) {
                if (!tensor) continue;
                state_bytes += ggml_nbytes(tensor);
                std::vector<float> values(ggml_nelements(tensor), 1.0f);
                ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
            }
        }
        TEST_ASSERT(raw_bytes == cache.plan.raw_bytes);
        TEST_ASSERT(compressed_bytes == cache.plan.compressed_bytes);
        TEST_ASSERT(state_bytes == cache.plan.state_bytes);
        TEST_ASSERT(cache.layers[0].comp_kv == nullptr);
        TEST_ASSERT(cache.layers[0].attn_compressor.state_kv == nullptr);
        TEST_ASSERT(cache.layers[2].index_comp_kv == nullptr);
        reset_deepseek4_paged_slot(cache, slots - 1);
        for (const auto & layer : cache.layers) {
            for (auto * tensor : {layer.attn_compressor.state_kv,
                                  layer.attn_compressor.state_score,
                                  layer.indexer_compressor.state_kv,
                                  layer.indexer_compressor.state_score}) {
                if (!tensor) continue;
                std::vector<float> values(ggml_nelements(tensor));
                ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
                const size_t slot_elements = tensor->nb[2] / sizeof(float);
                for (size_t i = 0; i < values.size(); ++i) {
                    TEST_ASSERT(values[i] == (i / slot_elements == slots - 1 ? 0.0f : 1.0f));
                }
            }
        }
        free_deepseek4_paged_cache(cache);
        TEST_ASSERT(!cache.ctx && !cache.buf && !cache.pool && cache.layers.empty());
    }
    std::fprintf(stderr, " done\n");
}

// ─── Cluster: --cluster-dense-rank (mixed pair) ─────────────────────────
// GPU-free: the backend is never initialised; the start-up agreement is
// driven directly over a two-rank host-memory communicator.

static luce::cluster::ClusterConfig ds4_cluster_test_config(int rank, int dense_rank) {
    luce::cluster::ClusterConfig c;
    c.size = 2;
    c.rank = rank;
    c.head_host = "127.0.0.1";
    c.dense_rank = dense_rank;
    return c;
}

// Two ranks in one process, exchanging through host memory: a stand-in for
// RCCL under the host collectives of deepseek4_cluster.cpp, which run without
// a GPU on a CPU backend (no device stream; the scratch buffer is host
// memory). Every call is recorded per rank. A rank left alone times out with
// an error instead of hanging.
struct PairCommHub {
    std::mutex m;
    std::condition_variable cv;
    std::vector<uint8_t> payload[2];
    bool posted[2] = {false, false};
    std::vector<uint8_t> result;
    bool result_ok = false;
    uint64_t round = 0;
    std::vector<std::string> calls[2];
};

class PairComm final : public luce::cluster::IClusterComm {
public:
    PairComm(PairCommHub & hub, int rank) : hub_(hub), rank_(rank) {}
    int rank() const override { return rank_; }
    int size() const override { return 2; }
    bool allreduce_sum_f32(void * p, size_t n, luce::cluster::DeviceStream, std::string * err) override {
        return exchange("allreduce_sum_f32 n=" + std::to_string(n), p, n * sizeof(float), -1, err);
    }
    bool allreduce_sum_bf16_compressed(void *, size_t n, void *, luce::cluster::DeviceStream,
                                       std::string * err) override {
        record("allreduce_sum_bf16_compressed n=" + std::to_string(n));
        if (err) *err = "not used here";
        return false;
    }
    bool broadcast_bytes(void * p, size_t bytes, int root, luce::cluster::DeviceStream,
                         std::string * err) override {
        return exchange("broadcast_bytes root=" + std::to_string(root) + " bytes=" +
                        std::to_string(bytes), p, bytes, root, err);
    }
    bool broadcast_host_i32(int32_t *, size_t count, int root, std::string * err) override {
        record("broadcast_host_i32 root=" + std::to_string(root) + " n=" + std::to_string(count));
        if (err) *err = "not used here";
        return false;
    }
    bool barrier(std::string *) override { record("barrier"); return true; }
    bool wait_stream(luce::cluster::DeviceStream, uint32_t, std::string *) override {
        record("wait_stream");
        return true;
    }
    void abort() override {}
    bool async_error(std::string *) const override { return false; }
    luce::cluster::ClusterCommStats stats() const override { return {}; }
    void reset_stats() override {}
    const char * backend_name() const override { return "pair"; }

private:
    void record(const std::string & call) {
        std::lock_guard<std::mutex> lk(hub_.m);
        hub_.calls[rank_].push_back(call);
    }
    // root < 0: f32 sum; else the root's bytes.
    bool exchange(const std::string & call, void * p, size_t bytes, int root, std::string * err) {
        std::unique_lock<std::mutex> lk(hub_.m);
        hub_.calls[rank_].push_back(call);
        const uint64_t round = hub_.round;
        hub_.payload[rank_].assign((const uint8_t *) p, (const uint8_t *) p + bytes);
        hub_.posted[rank_] = true;
        hub_.cv.notify_all();
        const bool joined = hub_.cv.wait_for(lk, std::chrono::seconds(10), [&] {
            return hub_.round != round || (hub_.posted[0] && hub_.posted[1]);
        });
        if (!joined) {
            hub_.posted[rank_] = false;
            if (err) *err = "pair comm: the other rank did not join " + call;
            return false;
        }
        if (hub_.round == round) {
            const auto & a = hub_.payload[0];
            const auto & b = hub_.payload[1];
            hub_.result_ok = a.size() == b.size();
            hub_.result = root >= 0 ? hub_.payload[root] : a;
            if (hub_.result_ok && root < 0) {
                float * out = (float *) hub_.result.data();
                const float * rb = (const float *) b.data();
                for (size_t i = 0; i < a.size() / sizeof(float); ++i) out[i] += rb[i];
            }
            hub_.posted[0] = hub_.posted[1] = false;
            ++hub_.round;
            hub_.cv.notify_all();
        }
        if (!hub_.result_ok || hub_.result.size() != bytes) {
            if (err) *err = "pair comm: the ranks sent different sizes at " + call;
            return false;
        }
        std::memcpy(p, hub_.result.data(), bytes);
        return true;
    }
    PairCommHub & hub_;
    int rank_;
};

struct Ds4PairStart {
    bool first[2] = {false, false};
    bool second[2] = {false, false};
    std::vector<std::string> calls[2];
    std::string log;
};

// Both ranks' set_cluster calls as server start-up makes them: the first
// before loading, the second with the communicator (fast-reduce agreement,
// prefill chunk, drafter, then the dense-mode forward plan).
static Ds4PairStart ds4_cluster_pair_start(const DeepSeek4BackendConfig cfg[2],
                                           const int dense_rank[2], const bool drafter[2]) {
    Ds4PairStart out;
    PairCommHub hub;
    std::unique_ptr<DeepSeek4Backend> b[2];
    luce::cluster::ClusterConfig cc[2];
    std::unique_ptr<PairComm> comm[2];
    std::fflush(stderr);
    const int saved = dup(2);
    std::FILE * cap = std::tmpfile();
    if (cap) dup2(fileno(cap), 2);
    for (int r = 0; r < 2; ++r) {
        b[r] = std::make_unique<DeepSeek4Backend>(cfg[r]);
        cc[r] = ds4_cluster_test_config(r, dense_rank[r]);
        out.first[r] = b[r]->set_cluster(&cc[r], nullptr);
        b[r]->backend_ = ggml_backend_cpu_init();
        if (drafter[r]) {
            b[r]->spec_drafter_ = std::make_unique<DSparkDrafter>();
            b[r]->spec_enabled_ = true;
        }
        comm[r] = std::make_unique<PairComm>(hub, r);
    }
    if (out.first[0] && out.first[1]) {
        std::thread t1([&] { out.second[1] = b[1]->set_cluster(&cc[1], comm[1].get()); });
        out.second[0] = b[0]->set_cluster(&cc[0], comm[0].get());
        t1.join();
    }
    std::fflush(stderr);
    if (cap) {
        dup2(saved, 2);
        std::rewind(cap);
        char line[512];
        while (std::fgets(line, sizeof line, cap)) out.log += line;
        std::fclose(cap);
    }
    close(saved);
    for (int r = 0; r < 2; ++r) out.calls[r] = hub.calls[r];
    return out;
}

// Start-up exchanges of set_cluster's second call, as (all-reduce, wait)
// pairs: 1 fast-reduce agreement + 4 prefill chunk + 1 drafter; dense mode
// adds 1 for the fast reduce's sizes.
static constexpr size_t kDs4StartupGathers = 6;
static constexpr size_t kDs4DenseStartupGathers = kDs4StartupGathers + 1;
static constexpr size_t kDs4ForwardPlanSettings = 20;

// The dense-mode forward plan: equal settings agree; a differing prefill
// mode, --chunk, drafter presence, --ds4-expert-top-k or --max-ctx is
// refused on both ranks, naming the setting; both ranks issue the same
// start-up exchanges in the same order; a matched pair keeps the 5e84c5d
// start-up (no forward plan).
static void test_cluster_dense_forward_plan_agreement() {
    std::fprintf(stderr, "  test_cluster_dense_forward_plan_agreement ...");
    const int dense[2] = {0, 0};
    const int matched[2] = {-1, -1};
    const bool none[2] = {false, false};
    auto gathers = [](const Ds4PairStart & s, int r) {
        size_t n = 0;
        for (const std::string & c : s.calls[r]) n += c.rfind("allreduce_sum_f32 n=2", 0) == 0;
        return n;
    };
    {
        DeepSeek4BackendConfig cfg[2];
        const Ds4PairStart s = ds4_cluster_pair_start(cfg, dense, none);
        TEST_ASSERT(s.first[0] && s.first[1] && s.second[0] && s.second[1]);
        TEST_ASSERT(s.calls[0] == s.calls[1]);
        TEST_ASSERT(gathers(s, 0) == kDs4DenseStartupGathers + kDs4ForwardPlanSettings);
        TEST_ASSERT(s.calls[0].size() == 2 * (kDs4DenseStartupGathers + kDs4ForwardPlanSettings));
    }
    struct Refusal { const char * setting; size_t index; };
    const Refusal refusals[] = {{"--ds4-prefill", 1}, {"--chunk", 2}, {"DSpark drafter (--draft)", 4},
                                {"--ds4-expert-top-k", 16}, {"--max-ctx", 19}};
    for (const Refusal & want : refusals) {
        DeepSeek4BackendConfig cfg[2];
        bool drafter[2] = {false, false};
        if (want.index == 1) cfg[1].prefill_mode = PrefillAttentionMode::Dense;
        if (want.index == 2) cfg[1].chunk = cfg[0].chunk / 2;
        if (want.index == 4) drafter[1] = true;   // rank 0 without one accepts any worker's
        if (want.index == 16) cfg[1].expert_top_k = 4;
        if (want.index == 19) cfg[1].max_ctx = 131072;
        const Ds4PairStart s = ds4_cluster_pair_start(cfg, dense, drafter);
        TEST_ASSERT_MSG(s.first[0] && s.first[1], want.setting);
        TEST_ASSERT_MSG(!s.second[0] && !s.second[1], want.setting);
        TEST_ASSERT_MSG(s.calls[0] == s.calls[1], want.setting);
        TEST_ASSERT_MSG(gathers(s, 0) == kDs4DenseStartupGathers + want.index, want.setting);
        const std::string named = std::string("differs from rank 0 in ") + want.setting;
        TEST_ASSERT_MSG(s.log.find(named) != std::string::npos, want.setting);
    }
    {
        // Matched pair: unpatched start-up, nothing compared beyond 5e84c5d's.
        DeepSeek4BackendConfig cfg[2];
        cfg[1].prefill_mode = PrefillAttentionMode::Dense;
        cfg[1].chunk = cfg[0].chunk / 2;
        const Ds4PairStart s = ds4_cluster_pair_start(cfg, matched, none);
        TEST_ASSERT(s.second[0] && s.second[1]);
        TEST_ASSERT(s.calls[0] == s.calls[1]);
        TEST_ASSERT(gathers(s, 0) == kDs4StartupGathers);
    }
    {
        // Sparse prefill is refused at the first call in dense mode only.
        DeepSeek4BackendConfig sparse;
        sparse.prefill_mode = PrefillAttentionMode::Sparse;
        DeepSeek4Backend d{sparse};
        const luce::cluster::ClusterConfig dc = ds4_cluster_test_config(1, 0);
        TEST_ASSERT(!d.set_cluster(&dc, nullptr));
        DeepSeek4Backend m{sparse};
        const luce::cluster::ClusterConfig mc = ds4_cluster_test_config(1, -1);
        TEST_ASSERT(m.set_cluster(&mc, nullptr));
    }
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
static void test_lutvq_hybrid_f16_cur_backend_gpu() {
    std::fprintf(stderr, "  test_lutvq_hybrid_f16_cur_backend_gpu...");
    ggml_backend_t gpu = get_shared_gpu_backend();
    if (!gpu) {
        std::fprintf(stderr, " skipped (no GPU)\n");
        return;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    TEST_ASSERT(cpu != nullptr);

    // Verify eval_moe_hybrid_ffn_batched handles GGML_TYPE_F16 cur_backend on a
    // GGML_TYPE_LUCE_LUTVQ stack cleanly (zero ggml_are_same_layout abort) across
    // BOTH grouped MUL_MAT_ID (n_tokens=64) AND sliced fallback (n_tokens=64 with
    // LUCE_MOE_GROUPED_MMID_PREFILL=0), matching F32 cur_backend output!
    const int n_embd = 256, n_ff = 256, n_exp = 4, n_used = 2, n_tokens = 64;

    auto make_lutvq_slab = [&](uint32_t seed, int in_dim, int out_dim,
                               std::vector<uint16_t> & scales,
                               std::vector<uint8_t> & codes,
                               std::vector<luce_lutvq_expert_desc> & descs,
                               std::vector<int8_t> & lut_d4,
                               int8_t signs[256]) {
        std::mt19937 rng(seed);
        const int sg_cnt = in_dim / 256;
        for (int i = 0; i < 256; ++i) signs[i] = (i & 1) ? 1 : -1;
        lut_d4.resize((size_t) sg_cnt * 1024u * 4u);
        for (auto & v : lut_d4) v = (int8_t) ((int) (rng() % 255) - 127);
        scales.resize((size_t) n_exp * (size_t) out_dim * (size_t) sg_cnt);
        descs.resize((size_t) n_exp);
        codes.clear();
        const uint8_t mode = 4;  // D=4, B=8 -> 64 bytes/sg
        const auto sp = luce_lutvq_get_mode_spec(mode);
        for (int e = 0; e < n_exp; ++e) {
            const size_t c_off = codes.size();
            for (int r = 0; r < out_dim; ++r) {
                for (int sg = 0; sg < sg_cnt; ++sg) {
                    scales[((size_t) e * (size_t) out_dim + (size_t) r) * (size_t) sg_cnt + (size_t) sg] =
                        luce::lutvq::f32_to_fp16_bits(0.005f * 256.0f);
                    for (uint32_t b = 0; b < sp.code_bytes_per_sg; ++b) {
                        codes.push_back((uint8_t) (rng() & 0xFFu));
                    }
                }
            }
            const size_t c_len = codes.size() - c_off;
            while ((codes.size() & 255u) != 0) codes.push_back(0);
            luce_lutvq_expert_desc d{};
            d.codes_offset  = c_off;
            d.scales_offset = (uint64_t) e * (uint64_t) out_dim * (uint64_t) sg_cnt * 2u;
            d.codes_bytes   = (uint32_t) c_len;
            d.scales_bytes  = (uint32_t) (out_dim * sg_cnt * 2);
            d.lut_id        = sp.d_idx;
            d.rotation_id   = 0;
            d.mode          = mode;
            d.flags         = LUCE_LUTVQ_FLAGS_V1;
            descs[(size_t) e] = d;
        }
    };

    std::vector<uint16_t> s_g, s_u, s_d;
    std::vector<uint8_t> c_g, c_u, c_d;
    std::vector<luce_lutvq_expert_desc> d_g, d_u, d_d;
    std::vector<int8_t> l_g, l_u, l_d;
    int8_t signs[256];
    make_lutvq_slab(3101, n_embd, n_ff,   s_g, c_g, d_g, l_g, signs);
    make_lutvq_slab(3102, n_embd, n_ff,   s_u, c_u, d_u, l_u, signs);
    make_lutvq_slab(3103, n_ff,   n_embd, s_d, c_d, d_d, l_d, signs);

    ggml_init_params gp{ /*mem_size=*/ 16 * 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * wctx = ggml_init(gp);
    ggml_tensor * t_g = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, n_embd, n_ff,   n_exp);
    ggml_tensor * t_u = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, n_embd, n_ff,   n_exp);
    ggml_tensor * t_d = ggml_new_tensor_3d(wctx, GGML_TYPE_LUCE_LUTVQ, n_ff,   n_embd, n_exp);
    ggml_tensor * cur_f32 = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * cur_f16 = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, n_embd, n_tokens);
    ggml_tensor * cur_i32 = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_embd, n_tokens);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
    ggml_backend_tensor_set(t_g, s_g.data(), 0, ggml_nbytes(t_g));
    ggml_backend_tensor_set(t_u, s_u.data(), 0, ggml_nbytes(t_u));
    ggml_backend_tensor_set(t_d, s_d.data(), 0, ggml_nbytes(t_d));

    int dev = 0;
    TEST_ASSERT(ggml_backend_cuda_buffer_inspect(wbuf, &dev, nullptr));
    TEST_ASSERT(ggml_cuda_lutvq_register_host(
            dev, t_g->data, t_g->nb[2], n_exp, n_ff, n_embd,
            c_g.data(), c_g.size(), d_g.data(), nullptr, 0, l_g.data(), l_g.size(), nullptr, 0, signs, 256));
    TEST_ASSERT(ggml_cuda_lutvq_register_host(
            dev, t_u->data, t_u->nb[2], n_exp, n_ff, n_embd,
            c_u.data(), c_u.size(), d_u.data(), nullptr, 0, l_u.data(), l_u.size(), nullptr, 0, signs, 256));
    TEST_ASSERT(ggml_cuda_lutvq_register_host(
            dev, t_d->data, t_d->nb[2], n_exp, n_embd, n_ff,
            c_d.data(), c_d.size(), d_d.data(), nullptr, 0, l_d.data(), l_d.size(), nullptr, 0, signs, 256));

    std::mt19937 xrng(4242);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<float> h_f32((size_t) n_embd * (size_t) n_tokens);
    std::vector<ggml_fp16_t> h_f16(h_f32.size());
    for (size_t i = 0; i < h_f32.size(); ++i) {
        h_f16[i] = ggml_fp32_to_fp16(xdist(xrng));
        h_f32[i] = ggml_fp16_to_fp32(h_f16[i]);  // exact F16-representable values for apples-to-apples match!
    }
    ggml_backend_tensor_set(cur_f32, h_f32.data(), 0, ggml_nbytes(cur_f32));
    ggml_backend_tensor_set(cur_f16, h_f16.data(), 0, ggml_nbytes(cur_f16));

    std::vector<int32_t> sel_ids((size_t) n_tokens * (size_t) n_used);
    std::vector<float> sel_wts((size_t) n_tokens * (size_t) n_used, 0.5f);
    for (int t = 0; t < n_tokens; ++t) {
        sel_ids[(size_t) t * 2u + 0u] = t % n_exp;
        sel_ids[(size_t) t * 2u + 1u] = (t + 1) % n_exp;
    }

    MoeHybridConfig cfg{};
    cfg.n_embd = n_embd;
    cfg.n_ff_exp = n_ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = n_used;
    cfg.swiglu_clamp = 10.0f;

    MoeLayerDesc desc{};
    desc.ffn_gate_exps = t_g;
    desc.ffn_up_exps   = t_u;
    desc.ffn_down_exps = t_d;

    MoeHybridLayerStorage storage{};
    storage.cold_backend_kind = MoeHybridColdBackend::None;
    storage.gate_hot = t_g;
    storage.up_hot   = t_u;
    storage.down_hot = t_d;
    storage.hot_expert_ids = {0, 1, 2, 3};
    storage.hot_local_by_global = {0, 1, 2, 3};
    storage.cold_local_by_global = {-1, -1, -1, -1};

    // 1. Grouped MUL_MAT_ID path (n_tokens=64): F16 cur_backend must match F32 cur_backend cleanly!
    std::vector<float> out_f32, out_f16, out_sliced_f16;
    std::string err;
    const char * prev_grp = std::getenv("LUCE_MOE_GROUPED_MMID_PREFILL");
    std::string prev_grp_str = prev_grp ? prev_grp : "";
    setenv("LUCE_MOE_GROUPED_MMID_PREFILL", "1", 1);
    const size_t glu_before = ggml_backend_cuda_get_lutvq_glu_launch_count();
    TEST_ASSERT(eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_f32, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_f32));
    TEST_ASSERT(eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_f16, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_f16));
    TEST_ASSERT(ggml_backend_cuda_get_lutvq_glu_launch_count() == glu_before + 2);
    TEST_ASSERT(out_f32.size() == out_f16.size() && out_f32.size() == (size_t) n_embd * (size_t) n_tokens);
    float max_grouped_diff = 0.0f;
    for (size_t i = 0; i < out_f32.size(); ++i) {
        TEST_ASSERT(std::isfinite(out_f32[i]) && std::isfinite(out_f16[i]));
        max_grouped_diff = std::max(max_grouped_diff, std::fabs(out_f32[i] - out_f16[i]));
    }
    TEST_ASSERT(max_grouped_diff <= 1e-4f);

    // 2. Sliced fallback path (n_tokens=64 with LUCE_MOE_GROUPED_MMID_PREFILL=0): F16 cur_backend
    //    must cast cleanly and match sliced F32 cur_backend output instead of aborting on ggml_are_same_layout!
    std::vector<float> out_sliced_f32;
    setenv("LUCE_MOE_GROUPED_MMID_PREFILL", "0", 1);
    const size_t mm_before = ggml_backend_cuda_get_lutvq_mm_launch_count();
    TEST_ASSERT(eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_sliced_f32, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_f32));
    TEST_ASSERT(eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_sliced_f16, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_f16));
    if (prev_grp) setenv("LUCE_MOE_GROUPED_MMID_PREFILL", prev_grp_str.c_str(), 1);
    else          unsetenv("LUCE_MOE_GROUPED_MMID_PREFILL");
    TEST_ASSERT(ggml_backend_cuda_get_lutvq_mm_launch_count() > mm_before);
    TEST_ASSERT(out_sliced_f16.size() == out_sliced_f32.size() && out_sliced_f16.size() == out_f32.size());
    float max_sliced_diff = 0.0f;
    for (size_t i = 0; i < out_sliced_f32.size(); ++i) {
        TEST_ASSERT(std::isfinite(out_sliced_f32[i]) && std::isfinite(out_sliced_f16[i]));
        max_sliced_diff = std::max(max_sliced_diff, std::fabs(out_sliced_f32[i] - out_sliced_f16[i]));
    }
    TEST_ASSERT(max_sliced_diff <= 1e-4f);

    // 3. Unsupported cur_backend type (I32) and non-contiguous padded F16 view must return
    //    recoverable false errors (no ggml_are_same_layout abort!).
    std::vector<float> out_bad;
    err.clear();
    const bool bad_ok = eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_bad, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_i32);
    TEST_ASSERT(!bad_ok && !err.empty());

    ggml_tensor * cur_f16_padded = ggml_view_2d(
            wctx, cur_f16, n_embd, n_tokens, cur_f16->nb[1] + 64u, 0);
    err.clear();
    const bool pad_ok = eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_bad, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_f16_padded);
    TEST_ASSERT(!pad_ok && !err.empty());

    // Singleton-stride F16 view passes ggml_is_contiguous() but fails ggml_are_same_layout().
    // It must be rejected recoverably rather than tripping ggml_backend_tensor_copy's assert.
    ggml_tensor * cur_f16_singleton = ggml_view_tensor(wctx, cur_f16);
    cur_f16_singleton->nb[2] += 64u;
    cur_f16_singleton->nb[3] = cur_f16_singleton->nb[2];
    TEST_ASSERT(ggml_is_contiguous(cur_f16_singleton));
    err.clear();
    const bool sing_ok = eval_moe_hybrid_ffn_batched(
            gpu, cpu, cfg, desc, storage, nullptr, sel_ids.data(), sel_wts.data(),
            n_tokens, out_bad, &err, nullptr, nullptr, nullptr, nullptr, nullptr, cur_f16_singleton);
    TEST_ASSERT(!sing_ok && !err.empty());

    ggml_cuda_lutvq_unregister(t_g->data);
    ggml_cuda_lutvq_unregister(t_u->data);
    ggml_cuda_lutvq_unregister(t_d->data);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
    std::fprintf(stderr, " OK (max_grouped_diff=%.6g max_sliced_diff=%.6g)\n", max_grouped_diff, max_sliced_diff);
}
#endif

static void test_staged_layer_major_band_cap() {
    std::fprintf(stderr, "  test_staged_layer_major_band_cap ...");
    // Uncapped hybrid prefill (chunk_cap == 0) must use the full staged band
    // default (1024) or explicit config, never falling back to 5-row bands.
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(0, 0) == 1024);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(1024, 0) == 1024);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(4096, 0) == 4096);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(20000, 0) ==
                DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
    // Below-floor config falls back to the 1024 default.
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(2, 0) == 1024);
    // Positive chunk_cap bounds the staged band cleanly, floored at min rows.
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(0, 640) == 640);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(0, 2048) == 1024);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(2048, 640) == 640);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(2048, 4096) == 2048);
    TEST_ASSERT(DeepSeek4Backend::staged_layer_major_band_cap(0, 2) ==
                DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_compute_short_prompt_rows() {
    std::fprintf(stderr, "  test_compute_short_prompt_rows ...");
    // No override when fitted rows do not exceed the base cap.
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(4096, 4096) == 0);
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(1024, 1024) == 0);
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(1024, 640) == 0);
    // One-band short prompt enabled when fitted rows exceed base cap (e.g.
    // long-context 640 cap or vision 1024 cap).
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(640, 4096) == 4096);
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(1024, 4096) == 4096);
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(1024, 2048) == 2048);
    TEST_ASSERT(DeepSeek4Backend::compute_short_prompt_rows(640, 20000) ==
                DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS);
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_ffn_device_join_possible() {
    std::fprintf(stderr, "  test_ffn_device_join_possible ...");
    // Full secondary stack, zero streamed experts -> device join allowed.
    TEST_ASSERT(deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/0, true, /*cold_on_gpu=*/true, true,
        /*n_hot=*/32, /*n_cold=*/384, /*n_expert=*/384, /*split_join=*/false));
    // Reduced secondary stack without split_owner_device_join -> host combine.
    TEST_ASSERT(!deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/0, true, /*cold_on_gpu=*/true, true,
        /*n_hot=*/32, /*n_cold=*/352, /*n_expert=*/384, /*split_join=*/false));
    // Reduced secondary stack with split_owner_device_join and zero streamed -> allowed.
    TEST_ASSERT(deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/0, true, /*cold_on_gpu=*/true, true,
        /*n_hot=*/32, /*n_cold=*/352, /*n_expert=*/384, /*split_join=*/true));
    // Any streamed experts on the layer -> MUST disable device join even when
    // LUCE_DS4_SPLIT_DEVICE_JOIN=1, mirroring eval_ds4_layer_range_hybrid_ffn.
    TEST_ASSERT(!deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/1, true, /*cold_on_gpu=*/true, true,
        /*n_hot=*/32, /*n_cold=*/351, /*n_expert=*/384, /*split_join=*/true));
    TEST_ASSERT(!deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/12, true, /*cold_on_gpu=*/true, true,
        /*n_hot=*/32, /*n_cold=*/340, /*n_expert=*/384, /*split_join=*/true));
    // Non-GPU cold backend or missing stacks -> disabled.
    TEST_ASSERT(!deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/0, true, /*cold_on_gpu=*/false, true,
        /*n_hot=*/32, /*n_cold=*/352, /*n_expert=*/384, /*split_join=*/true));
    TEST_ASSERT(!deepseek4_ffn_device_join_possible(
        true, /*n_streamed=*/0, true, /*cold_on_gpu=*/true, false,
        /*n_hot=*/32, /*n_cold=*/352, /*n_expert=*/384, /*split_join=*/true));
    TEST_ASSERT(!deepseek4_ffn_device_join_possible(
        false, /*n_streamed=*/0, true, /*cold_on_gpu=*/true, true,
        /*n_hot=*/32, /*n_cold=*/352, /*n_expert=*/384, /*split_join=*/true));
    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

static void test_image_prompt_cache_key_and_snapshots() {
    std::fprintf(stderr, "  test_image_prompt_cache_key_and_snapshots ...");

    // 1x1 RGB PNG fixtures (red vs blue) for end-to-end prepare_images().
    const std::vector<uint8_t> red_png = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xde, 0x00, 0x00, 0x00,
        0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
        0x00, 0x03, 0x01, 0x01, 0x00, 0xc9, 0xfe, 0x92, 0xef, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
    };
    const std::vector<uint8_t> blue_png = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xde, 0x00, 0x00, 0x00,
        0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x60, 0xf8, 0x0f,
        0x00, 0x01, 0x03, 0x01, 0x00, 0x08, 0x89, 0xc2, 0xec, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
    };

    {
        DeepSeek4BackendConfig cfg;
        DeepSeek4Backend backend(cfg);
        backend.image_capable_ = true;
        backend.w_.n_vocab = 129280;

        const int32_t marker = luce::vision::ImageTokenizerContract{}.marker;
        std::vector<int32_t> tok_red_1 = {10, 20, marker, 30, 40};
        std::vector<int32_t> tok_red_2 = tok_red_1;
        std::vector<int32_t> tok_blue  = tok_red_1;
        ImagePromptHandle h_red_1, h_red_2, h_blue;
        std::string err;

        const auto st_red_1 = backend.prepare_images(
            tok_red_1, {EncodedImage{"image/png", red_png}}, 8192, 256, h_red_1, err);
        if (st_red_1 != ImagePrepareStatus::busy) {
            TEST_ASSERT_MSG(st_red_1 == ImagePrepareStatus::ok, err.c_str());
            TEST_ASSERT(backend.prepare_images(
                tok_red_2, {EncodedImage{"image/png", red_png}}, 8192, 256, h_red_2, err) ==
                ImagePrepareStatus::ok);
            TEST_ASSERT(backend.prepare_images(
                tok_blue, {EncodedImage{"image/png", blue_png}}, 8192, 256, h_blue, err) ==
                ImagePrepareStatus::ok);
            TEST_ASSERT(h_red_1 && h_red_2 && h_blue);
            TEST_ASSERT(tok_red_1 == tok_red_2);
            TEST_ASSERT(tok_red_1 == tok_blue);
            TEST_ASSERT(tok_red_1.size() > 5);

            const auto key_red_1 = h_red_1->cache_key(tok_red_1);
            const auto key_red_2 = h_red_2->cache_key(tok_red_2);
            const auto key_blue  = h_blue->cache_key(tok_blue);
            TEST_ASSERT(key_red_1.size() == tok_red_1.size());
            TEST_ASSERT(key_red_1 == key_red_2);
            TEST_ASSERT(key_red_1 != key_blue);
            // Leading and trailing text tokens remain unchanged.
            TEST_ASSERT(key_red_1[0] == 10 && key_red_1[1] == 20);
            TEST_ASSERT(key_red_1[key_red_1.size() - 2] == 30 &&
                        key_red_1[key_red_1.size() - 1] == 40);
            TEST_ASSERT(key_blue[0] == 10 && key_blue[1] == 20);
            TEST_ASSERT(key_blue[key_blue.size() - 2] == 30 &&
                        key_blue[key_blue.size() - 1] == 40);
            // Image span positions receive negative image-derived IDs.
            bool saw_negative = false;
            for (size_t i = 2; i + 2 < key_red_1.size(); ++i) {
                TEST_ASSERT(key_red_1[i] < 0);
                TEST_ASSERT(key_blue[i] < 0);
                TEST_ASSERT(key_red_1[i] != key_blue[i]);
                saw_negative = true;
            }
            TEST_ASSERT(saw_negative);
            // Mismatched tokens return an empty key.
            std::vector<int32_t> wrong = tok_red_1;
            wrong[0] = 99;
            TEST_ASSERT(h_red_1->cache_key(wrong).empty());
        }
    }

    // RAM snapshots track cache_has_images_ and disable live token delta skips.
    {
        DeepSeek4BackendConfig cfg;
        DeepSeek4Backend backend(cfg);
        TEST_ASSERT(init_monolithic_snapshot_test_backend(backend));
        if (backend.cache_.buf && !backend.cache_.layers.empty()) {
            auto & layer = backend.cache_.layers[0];
            write_tensor_pattern(layer.raw_kv, 11);
            write_tensor_pattern(layer.comp_kv, 23);
            write_tensor_pattern(layer.index_comp_kv, 37);
            const auto raw_saved = read_tensor_bytes(layer.raw_kv);
            const auto comp_saved = read_tensor_rows(layer.comp_kv, 2);

            backend.cache_.cur_pos = 8;
            layer.n_comp = 2;
            layer.n_index_comp = 2;
            backend.last_logits_ = {1.0f, 3.0f, 2.0f};
            backend.last_logits_pos_ = 8;
            backend.cache_has_images_ = true;
            backend.live_tokens_ = {1, 2, 3, 4, 5, 6, 7, 8};
            backend.live_tokens_valid_ = true;

            TEST_ASSERT(backend.snapshot_save(0));
            TEST_ASSERT(backend.snapshot_aux_[0].has_images);
            TEST_ASSERT(!backend.snapshot_aux_[0].has_tokens);

            // Clobber live cache with different contents, claiming text tokens match.
            write_tensor_pattern(layer.raw_kv, 99);
            write_tensor_pattern(layer.comp_kv, 88);
            backend.cache_has_images_ = false;
            backend.live_tokens_ = {1, 2, 3, 4, 5, 6, 7, 8};
            backend.live_tokens_valid_ = true;

            TEST_ASSERT(backend.snapshot_restore(0));
            TEST_ASSERT(backend.cache_has_images_);
            TEST_ASSERT(!backend.live_tokens_valid_);
            TEST_ASSERT(backend.cache_.cur_pos == 8);
            TEST_ASSERT(read_tensor_bytes(layer.raw_kv) == raw_saved);
            TEST_ASSERT(read_tensor_rows(layer.comp_kv, 2) == comp_saved);
            backend.snapshot_free(0);
        }
    }

    std::fprintf(stderr, g_failures ? " done\n" : " ok\n");
}

int main(int argc, char ** argv) {
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    SharedGpuBackendGuard shared_gpu_guard;
    if (argc == 2 && std::strcmp(argv[1], "--test-lutvq-hybrid-f16") == 0) {
        test_lutvq_hybrid_f16_cur_backend_gpu();
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--test-position-replay") == 0) {
        test_ds4_flash_attention_position_replay_gpu(/*require_gpu=*/true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--test-segmented-kv") == 0) {
        test_ds4_flash_attention_segmented_kv_gpu();
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--test-lane-rows") == 0) {
        test_ds4_flash_attention_lane_rows_gpu();
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-segmented-kv") == 0) {
        test_ds4_flash_attention_segmented_kv_gpu(/*benchmark=*/true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 &&
        std::strcmp(argv[1], "--bench-sparse-value-skip") == 0) {
        test_ds4_flash_attention_sparse_value_skip_gpu(
            /*benchmark=*/true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 &&
        std::strcmp(argv[1], "--test-sparse-value-skip") == 0) {
        test_ds4_flash_attention_sparse_value_skip_gpu();
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--test-attn-smoke") == 0) {
        test_ds4_flash_attention_ratio4_maskless_gpu();
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-streaming-attn") == 0) {
        test_ds4_flash_attention_streaming_topk_gpu(/*benchmark=*/true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-indexer") == 0) {
        test_ds4_indexer_score_m32_gpu(/*benchmark=*/true);
        return g_failures == 0 ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-topk") == 0) {
        const char * cols = std::getenv("GGML_DS4_BENCH_TOPK_COLS");
        test_ds4_topk_block_radix_gpu(
            cols && *cols ? std::atoi(cols) : 4160, /*benchmark=*/true);
        return g_failures == 0 ? 0 : 1;
    }
#endif
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        std::fprintf(stderr, "FAIL: ggml_backend_cpu_init failed\n");
        return 1;
    }

    test_paged_lone_prompt_limits();
    test_paged_prefix_checkpoints();
    test_ds41_paged_l1_gpu_pins_and_tail_cow();
    test_ds41_gpu_pin_lru_eviction_under_pool_pressure();
    test_ds41_delta_capture_and_state_only_restore_with_l1_pin();
    test_ds41_snapshot_rejects_mismatched_n_comp();
    test_ds41_concurrent_disk_session_cache_roundtrip_and_memory_report();
    test_paged_cache_allocation(backend);
    test_moe_expert_major_default_threshold();
    test_pipeline_parts_follow_each_band();
    test_layer_major_passes_fit_the_device();
    test_chunked_graph_allocator(backend);
    test_swiglu_ds4_cpu_correctness(backend);
    test_top6_head4_tail2_route_slices(backend);
    test_grouped_output_projection_cpu(backend);
    test_ds4_flash_attention_cpu_rejected(backend);
    test_indexer_qat_cpu(backend);
    test_indexer_score_cpu(backend);
    test_indexer_mask_cpu(backend);
    test_engram_apply_synthetic(backend, "cpu");
    test_engram_apply_image_rows_untouched(backend, "cpu");
    test_engram_apply_released_weights(backend, "cpu");
    test_v41_indexer_topk(backend, "cpu");
    test_v41_candidate_blocks(backend, "cpu");
    test_v41_indexer_candidates(backend, "cpu");
    test_ds4_causal_visibility_formula();
    test_dspark_seed_row_restore_cpu();
    test_raw_ring_spans_after_wrap();
    test_verify_raw_mask_spans();
    test_auto_split_computation();
    test_layer_range_validation();
    test_hc_state_dimensions();
    test_layer_split_request_propagates_sampler();
    test_layer_split_sampler_uses_prompt_history();
    test_layer_split_sampler_appends_generated_tokens();
    test_layer_split_thinking_budget_commits_replacements();
    test_layer_split_thinking_budget_natural_seed_and_cancellation();
    test_layer_split_thinking_budget_external_cancellation();
    test_layer_split_restore_preserves_full_sampling_history();
    test_backend_sampling_penalizes_prompt_history();
    test_loader_rejects_missing_required_metadata(backend);
    test_loader_rejects_invalid_compress_ratio_type(backend);
    test_loader_reads_tokenizer_special_ids(backend);
    test_loader_rejects_truncated_tensor_data(backend);
    test_loader_lutvq_prealloc_geometry_validation(backend);
    test_image_bias_loader_opt_in_contract(backend);
    test_image_batch_admission_before_execution(backend);
    test_image_storage_admission_metadata();
    test_streamed_expert_graph_fits_tokenwise_prefill();
    test_image_admission_resource_snapshots();
    test_dspark_loader_contract_and_bounds(backend);
    test_dspark_confidence_uses_separate_hidden(backend);
    test_safe_compressor_batch_tokens();
    test_hybrid_prefill_chunk_tokens();
    test_mix_mmq_prefill_default();
    test_dspark_park_all_releases_drafter();
    test_pflash_keep_ratio_contract();
    test_indexer_visibility_suffix();
    test_pflash_legacy_compress_contract();
    test_dspark_raw_ring_rollback_after_wrap(backend);
    test_dspark_compressor_rollback(backend);
    test_dspark_q5_replay_alignment_guard();
    test_dspark_chain_graph_cache_generation(backend);
    test_snapshot_save_restore();
    test_state_only_snapshot_restores_with_deeper_rows();
    test_monolithic_snapshot_preserves_decode_state();
    test_memory_report_matches_buffers();
    test_v41_index_selection_store_bounded_to_pass_span();
    test_primary_kv_plan_counts_paged_and_staging_caches();
    test_memory_report_counts_paged_and_staging_caches();
    test_memory_report_counts_concurrent_checkpoints();
    test_snapshot_bytes_estimate_matches_saved_snapshot();
    test_monolithic_snapshot_disk_roundtrip();
    test_layer_split_snapshot_disk_roundtrip();
    test_spec_feature_tail_is_bounded();
    test_dspark_prefill_capture_boundaries();
    test_hybrid_prefill_chunk_fit();
    test_prefill_restore_points();
    test_reset_request_state();
    test_reset_deepseek4_cache(backend);
    test_adapter_guard_paths();
    test_target_shard_daemon_validation();
    test_cluster_dense_forward_plan_agreement();
    test_staged_layer_major_band_cap();
    test_compute_short_prompt_rows();
    test_ffn_device_join_possible();
    test_image_prompt_cache_key_and_snapshots();
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    {
        auto gpu = get_shared_gpu_backend();
        if (gpu) {
            for (int mode = 0; mode < 3; ++mode) test_dspark_compressor_rollback(gpu, mode);
            test_engram_apply_synthetic(gpu, "gpu");
            test_engram_apply_image_rows_untouched(gpu, "gpu");
            test_engram_apply_released_weights(gpu, "gpu");
            test_v41_indexer_topk(gpu, "gpu");
            test_v41_candidate_blocks(gpu, "gpu");
            test_v41_indexer_candidates(gpu, "gpu");
            test_long_row_top_k(gpu, "gpu");
            test_long_concat(gpu, "gpu");
        } else {
            std::fprintf(stderr, "  test_dspark_compressor_rollback GPU skipped (no device)\n");
        }
    }
    test_ds4_flash_attention_keep_cap_gpu();
    test_ds4_flash_attention_streaming_topk_gpu();
    test_failed_init_preserves_sparse_opt_in();
    test_failed_init_preserves_mix_mmq_policy();
    test_ds4_flash_attention_parallel_index_scan_gpu(512);
    test_ds4_flash_attention_parallel_index_scan_gpu(1024);
    test_ds4_saved_raw_rows_replay_gpu();
    test_ds4_preserved_raw_rows_gpu();
    test_ds4_indexer_score_packed_small_gpu();
    test_ds4_flash_rope_replay_gpu();
    for (int ncols : {4160, 5121, 8192, 8193, 12288, 12289,
                     16384, 28673, 30720, 32768}) {
        test_ds4_topk_block_radix_gpu(ncols);
    }
    test_ds4_flash_attention_segmented_kv_gpu();
    test_ds4_flash_attention_lane_rows_gpu();
    test_ds4_flash_attention_ratio4_maskless_gpu();
    test_ds4_flash_attention_sparse_value_skip_gpu();
    test_ds4_indexer_score_m32_gpu();
    test_ds4_flash_attention_inverse_rope_fallback_gpu();
    test_ds4_flash_attention_position_replay_gpu();
    test_hc_post_strided_split_gpu();
    test_hc_pre_kernel_gpu();
    test_layer_range_rejects_stale_hc_boundary();
    test_hc_scratch_per_device();
    test_hc_set_device_contract();
    test_cuda_graph_overrides_restore_nested_state();
    test_cuda_graph_rebuild_generation_guard();
    test_hc_scratch_shape_capacity();
    test_lutvq_hybrid_f16_cur_backend_gpu();
#endif

    ggml_backend_free(backend);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s)\n", g_failures);
        return 1;
    }

    std::printf("OK\n");
    return 0;
}
