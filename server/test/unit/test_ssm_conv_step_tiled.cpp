// ggml_ssm_conv_step switches kernels at T >= 64 (with no rollback window):
// the long-prefill path runs a token-tiled conv kernel plus a separate
// history-write kernel, while T < 64 runs the one-launch kernel. Both must
// produce the same silu(conv) rows and leave the same K-1 history behind, or
// every Qwen3.5 prefill past 64 tokens silently corrupts its conv state.
//
// Each case is checked two ways:
//   - against a double-precision host reference of the depthwise conv, and
//   - against the same input fed through the T < 64 kernel in 32-token pieces
//     with the state carried across calls (the two kernels accumulate in the
//     same order, so they must agree to float rounding).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int D_CONV = 4;
// Two 256-thread blocks per sequence, the second one partial, so the channel
// bounds check is exercised too.
constexpr int CHANNELS = 384;
constexpr int N_SEQS = 2;
// Longest piece the one-launch kernel is asked to take (must stay below 64).
constexpr int CHUNK = 32;
constexpr float MAX_ABS_ERROR_HOST = 1.0e-4f;
constexpr float MAX_ABS_ERROR_CHUNKED = 1.0e-6f;

// x [C, T, S], conv_state [K-1, C, S] and the weights [K, C], all contiguous.
size_t x_index(int t_total, int s, int t, int c) {
    return (static_cast<size_t>(s) * t_total + t) * CHANNELS + c;
}
size_t state_index(int s, int c, int j) {
    return (static_cast<size_t>(s) * CHANNELS + c) * (D_CONV - 1) + j;
}

float silu(double v) {
    return static_cast<float>(v / (1.0 + std::exp(-v)));
}

void fill_uniform(std::mt19937 & rng, float lo, float hi,
                  std::vector<float> & values) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float & value : values) value = dist(rng);
}

// One ssm_conv_step over n_tokens tokens. `state` is read, then overwritten
// in place with the last K-1 conv inputs, exactly like the model graph.
bool run_conv_step(ggml_backend_t backend, int n_tokens,
                   const std::vector<float> & x,
                   const std::vector<float> & weights,
                   std::vector<float> & state, std::vector<float> & y) {
    ggml_init_params params{};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    ggml_tensor * x_t = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, CHANNELS, n_tokens, N_SEQS);
    ggml_tensor * w_t = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, D_CONV, CHANNELS);
    ggml_tensor * state_t = ggml_new_tensor_3d(
        ctx, GGML_TYPE_F32, D_CONV - 1, CHANNELS, N_SEQS);
    for (ggml_tensor * input : {x_t, w_t, state_t}) {
        ggml_set_input(input);
    }
    ggml_tensor * result = ggml_ssm_conv_step(ctx, x_t, w_t, state_t, nullptr);
    // The history write is a side effect of the op, so keep its buffer alive.
    ggml_set_output(state_t);
    ggml_set_output(result);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);

    ggml_gallocr_t allocator =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(allocator, graph);
    if (ok) {
        ggml_backend_tensor_set(x_t, x.data(), 0, ggml_nbytes(x_t));
        ggml_backend_tensor_set(w_t, weights.data(), 0, ggml_nbytes(w_t));
        ggml_backend_tensor_set(state_t, state.data(), 0, ggml_nbytes(state_t));
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        if (ok) {
            y.resize(ggml_nelements(result));
            ggml_backend_tensor_get(result, y.data(), 0, ggml_nbytes(result));
            ggml_backend_tensor_get(state_t, state.data(), 0,
                                    ggml_nbytes(state_t));
        }
    }
    ggml_gallocr_free(allocator);
    ggml_free(ctx);
    return ok;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b,
                   bool & finite) {
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            finite = false;
            return worst;
        }
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

bool test_tiled_matches_reference(ggml_backend_t backend, std::mt19937 & rng,
                                  int n_tokens) {
    std::vector<float> x(static_cast<size_t>(CHANNELS) * n_tokens * N_SEQS);
    std::vector<float> weights(static_cast<size_t>(D_CONV) * CHANNELS);
    std::vector<float> state0(static_cast<size_t>(D_CONV - 1) * CHANNELS * N_SEQS);
    fill_uniform(rng, -1.0f, 1.0f, x);
    fill_uniform(rng, -0.5f, 0.5f, weights);
    fill_uniform(rng, -1.0f, 1.0f, state0);

    // The tiled path under test (ci = nullptr, T >= 64).
    std::vector<float> state_tiled = state0;
    std::vector<float> y_tiled;
    if (!run_conv_step(backend, n_tokens, x, weights, state_tiled, y_tiled)) {
        std::fprintf(stderr, "ssm_conv_step tiled T=%d: compute failed\n",
                     n_tokens);
        return false;
    }

    // Host reference: y[t] = silu(sum_k seq[t + k] * w[k]) over the window
    // [history (K-1) | x (T)], new history = the last K-1 window entries.
    std::vector<float> y_ref(y_tiled.size());
    std::vector<float> state_ref(state0.size());
    for (int s = 0; s < N_SEQS; ++s) {
        for (int c = 0; c < CHANNELS; ++c) {
            auto window = [&](int i) -> double {
                return i < D_CONV - 1
                    ? state0[state_index(s, c, i)]
                    : x[x_index(n_tokens, s, i - (D_CONV - 1), c)];
            };
            for (int t = 0; t < n_tokens; ++t) {
                double acc = 0.0;
                for (int k = 0; k < D_CONV; ++k) {
                    acc += window(t + k) * weights[static_cast<size_t>(c) * D_CONV + k];
                }
                y_ref[x_index(n_tokens, s, t, c)] = silu(acc);
            }
            for (int j = 0; j < D_CONV - 1; ++j) {
                state_ref[state_index(s, c, j)] =
                    static_cast<float>(window(n_tokens + j));
            }
        }
    }

    // The one-launch kernel (T < 64) over the same tokens, state carried.
    std::vector<float> state_chunked = state0;
    std::vector<float> y_chunked(y_tiled.size());
    bool ok = true;
    for (int t0 = 0; t0 < n_tokens && ok; t0 += CHUNK) {
        const int len = std::min(CHUNK, n_tokens - t0);
        std::vector<float> x_chunk(static_cast<size_t>(CHANNELS) * len * N_SEQS);
        for (int s = 0; s < N_SEQS; ++s) {
            for (int t = 0; t < len; ++t) {
                for (int c = 0; c < CHANNELS; ++c) {
                    x_chunk[x_index(len, s, t, c)] =
                        x[x_index(n_tokens, s, t0 + t, c)];
                }
            }
        }
        std::vector<float> y_piece;
        ok = run_conv_step(backend, len, x_chunk, weights, state_chunked, y_piece);
        if (!ok) break;
        for (int s = 0; s < N_SEQS; ++s) {
            for (int t = 0; t < len; ++t) {
                for (int c = 0; c < CHANNELS; ++c) {
                    y_chunked[x_index(n_tokens, s, t0 + t, c)] =
                        y_piece[x_index(len, s, t, c)];
                }
            }
        }
    }
    if (!ok) {
        std::fprintf(stderr, "ssm_conv_step chunked T=%d: compute failed\n",
                     n_tokens);
        return false;
    }

    bool finite = true;
    const float y_host = max_abs_diff(y_tiled, y_ref, finite);
    const float s_host = max_abs_diff(state_tiled, state_ref, finite);
    const float y_chunk = max_abs_diff(y_tiled, y_chunked, finite);
    const float s_chunk = max_abs_diff(state_tiled, state_chunked, finite);
    ok = finite &&
         y_host < MAX_ABS_ERROR_HOST && s_host < MAX_ABS_ERROR_HOST &&
         y_chunk < MAX_ABS_ERROR_CHUNKED && s_chunk < MAX_ABS_ERROR_CHUNKED;
    std::printf(
        "ssm_conv_step tiled T=%-4d vs host: y %.3e state %.3e | "
        "vs T<64 kernel: y %.3e state %.3e %s\n",
        n_tokens, y_host, s_host, y_chunk, s_chunk, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s\n", argv[0]);
        return 2;
    }
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "GPU backend unavailable\n");
        return 1;
    }

    // 64 is the first tiled length, 65 leaves a one-token last tile, 100 ends
    // mid-tile, 4096 spans many tiles.
    std::mt19937 rng(20261202);
    bool ok = true;
    for (int n_tokens : {64, 65, 100, 4096}) {
        ok = test_tiled_matches_reference(backend, rng, n_tokens) && ok;
    }

    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
