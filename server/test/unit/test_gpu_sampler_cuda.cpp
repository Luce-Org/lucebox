// Correctness tests for geometric_sample_logits_cuda (src/common/geometric_sampler_cuda.cu)
// vs the CPU sample_logits chain (src/common/sampler.h/.cpp). CUDA only — the GPU
// sampler is compiled into luce_common solely on the cuda backend (LUCE_GPU_SAMPLER,
// default ON). All tests self-skip at runtime when no CUDA device is present.
//
// Build: registered in server/CMakeLists.txt under LUCE_TESTS (CUDA only).
// Run:   ./test_gpu_sampler_cuda   (exit 0 = pass, non-zero = fail)

#include "CppUnitTestFramework.hpp"
#include "common/sampler.h"
#include "common/geometric_sampler_cuda.h"

#include <cuda_runtime.h>

#include <atomic>
#include <thread>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

using namespace luce::common;

namespace {
struct GpuSamplerCudaFixture {};
}

#define TEST_ASSERT_MSG(expr, msg) CHECK(expr)

// ═══════════════════════════════════════════════════════════════════════
// GPU sampler (geometric_sampler_cuda.cu) — compared against the CPU chain.
// All tests self-skip when the build has no GPU sampler or no CUDA device.
// ═══════════════════════════════════════════════════════════════════════

static bool gpu_sampler_test_available() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return false; }
    return n > 0;
}

// Deterministic logits: a smooth but non-monotonic spread over the vocab so the
// argmax is unambiguous and the softmax has spread-out mass.
static std::vector<float> gpu_test_logits(int vocab, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> v(vocab);
    for (auto & x : v) x = u(rng);
    return v;
}

// Analytic softmax over `logits` at temperature `temp`.
static std::vector<double> cpu_softmax(const std::vector<float> & logits, float temp) {
    const double inv_t = 1.0 / std::max(1e-3f, temp);
    double mx = -1e300;
    for (float l : logits) mx = std::max(mx, (double)l * inv_t);
    std::vector<double> p(logits.size());
    double z = 0.0;
    for (size_t i = 0; i < logits.size(); i++) { p[i] = std::exp((double)logits[i] * inv_t - mx); z += p[i]; }
    for (auto & x : p) x /= z;
    return p;
}

// Analytic nucleus (top_p) distribution: the full softmax, restricted to the
// smallest descending-probability prefix whose cumulative mass reaches `top_p`,
// then renormalized within that nucleus (mass 0 elsewhere). This is the exact
// distribution the CPU nucleus_cutoff + draw is supposed to reproduce.
static std::vector<double> cpu_top_p_dist(const std::vector<float> & logits, float temp, double top_p) {
    auto p = cpu_softmax(logits, temp);
    std::vector<int> idx(p.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b){ return p[a] > p[b]; });
    std::vector<double> q(p.size(), 0.0);
    double cum = 0.0, znuc = 0.0;
    std::vector<int> keep;
    for (int i : idx) { keep.push_back(i); cum += p[i]; if (cum >= top_p) break; }
    for (int i : keep) znuc += p[i];
    for (int i : keep) q[i] = p[i] / znuc;
    return q;
}

// Greedy (temp=0): GPU must pick exactly the same token as the CPU chain, with
// and without penalties active.
TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_greedy_matches_cpu) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 257;  // not a multiple of the block size on purpose
    for (uint64_t seed = 1; seed <= 6; seed++) {
        auto logits = gpu_test_logits(vocab, seed);
        SamplerCfg cfg;  // temp=0 → greedy
        std::vector<int32_t> history;
        std::mt19937_64 rng(seed);
        const int cpu_tok = sample_logits(logits.data(), vocab, cfg, history, rng);
        const int gpu_tok = geometric_sample_logits_cuda(logits.data(), vocab, cfg, history,
                                               0.0, /*on_device=*/false);
        TEST_ASSERT_MSG(gpu_tok == cpu_tok, "greedy GPU token must equal CPU argmax");
    }
}

TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_extreme_rows) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    for (int vocab : {3, 1024, 1025}) {
        float * device = nullptr;
        REQUIRE(cudaMalloc(&device, vocab * sizeof(float)) == cudaSuccess);
        std::unique_ptr<float, decltype(&cudaFree)> storage(device, cudaFree);
        for (float fill : {-FLT_MAX, -INFINITY}) {
            std::vector<float> logits(vocab, fill);
            REQUIRE(cudaMemcpy(device, logits.data(), vocab * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            SamplerCfg cfg;
            CHECK(geometric_sample_logits_cuda(logits.data(), vocab, cfg, {}, 0.5, false) == 0);
            CHECK(geometric_sample_device_logits_cuda(device, vocab, cfg, {}, 0.5) == 0);

            cfg.temp = 1.0f;
            const int host_tok = geometric_sample_logits_cuda(logits.data(), vocab, cfg, {}, 0.5, false);
            const int dev_tok = geometric_sample_device_logits_cuda(device, vocab, cfg, {}, 0.5);
            if (fill == -INFINITY) {
                CHECK(host_tok == 0);
                CHECK(dev_tok == 0);
            } else {
                CHECK(host_tok >= 0 && host_tok < vocab);
                CHECK(dev_tok >= 0 && dev_tok < vocab);
            }
            std::vector<float> probs(vocab);
            REQUIRE(geometric_compute_probs_cuda(logits.data(), vocab, cfg, {}, probs.data(), false));
            for (int i = 0; i < vocab; ++i) {
                const float expected = fill == -INFINITY ? (i == 0 ? 1.0f : 0.0f) : 1.0f / vocab;
                REQUIRE(std::fabs(probs[i] - expected) < 1e-6f);
            }
        }

        // A single finite logit must beat masked tokens even at the lowest float.
        std::vector<float> logits(vocab, -INFINITY);
        logits.back() = -FLT_MAX;
        REQUIRE(cudaMemcpy(device, logits.data(), vocab * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(geometric_sample_logits_cuda(logits.data(), vocab, {}, {}, 0.5, false) == vocab - 1);
        CHECK(geometric_sample_device_logits_cuda(device, vocab, {}, {}, 0.5) == vocab - 1);
    }
}

TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_greedy_penalties_match_cpu) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 200;
    auto logits = gpu_test_logits(vocab, 99);
    // A history that makes penalties bite on what would otherwise be the argmax.
    std::vector<int32_t> history = {3, 3, 7, 12, 7, 50, 50, 50, 100};
    struct { float rep, freq, pres; } cases[] = {
        {1.5f, 0.0f, 0.0f},
        {1.0f, 0.8f, 0.0f},
        {1.0f, 0.0f, 1.2f},
        {1.3f, 0.5f, 0.7f},
    };
    for (auto c : cases) {
        SamplerCfg cfg;  // temp=0 → greedy after penalties
        cfg.rep_pen = c.rep; cfg.freq_pen = c.freq; cfg.pres_pen = c.pres;
        std::mt19937_64 rng(7);
        const int cpu_tok = sample_logits(logits.data(), vocab, cfg, history, rng);
        const int gpu_tok = geometric_sample_logits_cuda(logits.data(), vocab, cfg, history,
                                               0.0, /*on_device=*/false);
        TEST_ASSERT_MSG(gpu_tok == cpu_tok, "greedy+penalties GPU token must equal CPU");
    }
}

// top_k>0 is intentionally CPU-only: the GPU entry must signal fallback (-1).
TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_top_k_falls_back) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 128;
    auto logits = gpu_test_logits(vocab, 5);
    SamplerCfg cfg; cfg.temp = 1.0f; cfg.top_k = 10;
    std::vector<int32_t> history;
    const int gpu_tok = geometric_sample_logits_cuda(logits.data(), vocab, cfg, history,
                                           0.3, /*on_device=*/false);
    TEST_ASSERT_MSG(gpu_tok == -1, "top_k>0 must return -1 (CPU fallback)");
}

// L1 distance between an empirical histogram of GPU draws and the analytic
// distribution. Pulls the uniform from the same RNG family the CPU path uses.
static double gpu_empirical_l1(const std::vector<float> & logits, const SamplerCfg & cfg,
                               const std::vector<double> & analytic, int n_draws) {
    std::mt19937_64 rng(1234);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<int> hist(logits.size(), 0);
    std::vector<int32_t> history;
    int valid = 0;
    for (int i = 0; i < n_draws; i++) {
        const int tok = geometric_sample_logits_cuda(logits.data(), (int)logits.size(), cfg,
                                           history, u(rng), /*on_device=*/false);
        if (tok >= 0 && tok < (int)logits.size()) { hist[tok]++; valid++; }
    }
    if (valid == 0) return 1e9;
    double l1 = 0.0;
    for (size_t k = 0; k < logits.size(); k++)
        l1 += std::fabs((double)hist[k] / valid - analytic[k]);
    return l1;
}

// Temperature sampling (no truncation): the GPU draw distribution must match the
// analytic softmax — i.e. the same distribution the CPU multinomial samples.
TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_temperature_distribution) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 24;
    auto logits = gpu_test_logits(vocab, 42);
    SamplerCfg cfg; cfg.temp = 1.0f;  // full vocab
    auto analytic = cpu_softmax(logits, cfg.temp);
    const double l1 = gpu_empirical_l1(logits, cfg, analytic, 120000);
    TEST_ASSERT_MSG(l1 < 0.03, "GPU temp-sample dist must match analytic softmax (L1<0.03)");
}

// top_p in (0,1) is intentionally unimplemented on the GPU (removed; see
// geometric_sampler_cuda.h): the GPU entry must signal fallback (-1), same
// contract as top_k>0.
TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_top_p_falls_back) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 128;
    auto logits = gpu_test_logits(vocab, 5);
    SamplerCfg cfg; cfg.temp = 1.0f; cfg.top_p = 0.8f;
    std::vector<int32_t> history;
    const int gpu_tok = geometric_sample_logits_cuda(logits.data(), vocab, cfg, history,
                                           0.3, /*on_device=*/false);
    TEST_ASSERT_MSG(gpu_tok == -1, "top_p in (0,1) must return -1 (CPU fallback)");
}

// geometric_compute_probs_cuda is the shared prefix behind the GPU-assisted
// top_p path: it must return the same penalty+softmax(temp) probability vector
// the CPU chain computes. Checks a plain-temp config and one with penalties.
TEST_CASE(GpuSamplerCudaFixture, test_gpu_compute_probs_matches_softmax) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 300;  // not a multiple of the block size on purpose
    auto logits = gpu_test_logits(vocab, 21);

    struct { float temp, rep, freq, pres; std::vector<int32_t> hist; } cases[] = {
        {0.8f, 1.0f, 0.0f, 0.0f, {}},
        {1.0f, 1.4f, 0.3f, 0.5f, {3, 3, 7, 12, 7, 50, 50, 100, 100, 100}},
    };
    for (auto & c : cases) {
        SamplerCfg cfg; cfg.temp = c.temp; cfg.rep_pen = c.rep;
        cfg.freq_pen = c.freq; cfg.pres_pen = c.pres;
        std::vector<float> probs(vocab);
        const bool ok = geometric_compute_probs_cuda(logits.data(), vocab, cfg, c.hist,
                                           probs.data(), /*on_device=*/false);
        TEST_ASSERT_MSG(ok, "geometric_compute_probs_cuda must succeed for temp>0");
        if (!ok) continue;
        // Reference: apply the same penalties on the CPU, then softmax(temp).
        std::vector<float> penalized = logits;
        if (!c.hist.empty()) {
            std::unordered_map<int, int> counts;
            for (int id : c.hist) counts[id]++;
            for (auto & kv : counts) {
                if (kv.first < 0 || kv.first >= vocab) continue;
                float & v = penalized[kv.first];
                if (cfg.rep_pen > 1.0f) v = (v > 0.0f) ? v / cfg.rep_pen : v * cfg.rep_pen;
                v -= cfg.freq_pen * kv.second + cfg.pres_pen;
            }
        }
        auto analytic = cpu_softmax(penalized, cfg.temp);
        double l1 = 0.0, sum = 0.0;
        for (int i = 0; i < vocab; i++) { l1 += std::fabs((double)probs[i] - analytic[i]); sum += probs[i]; }
        TEST_ASSERT_MSG(l1 < 1e-3, "GPU probs must match CPU penalty+softmax (L1<1e-3)");
        TEST_ASSERT_MSG(std::fabs(sum - 1.0) < 1e-3, "GPU probs must sum to ~1");
    }
}

// GPU-assisted top_p: sample_logits routes pure top_p (no top_k) through
// geometric_compute_probs_cuda + the CPU nucleus_cutoff/draw. The empirical
// draw distribution must match the analytic nucleus distribution — this is the
// only end-to-end check of nucleus_cutoff and sample_from_gpu_probs.
TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_top_p_distribution) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 48;
    auto logits = gpu_test_logits(vocab, 7);
    SamplerCfg cfg; cfg.temp = 1.0f; cfg.top_p = 0.9f;
    std::vector<int32_t> history;
    auto analytic = cpu_top_p_dist(logits, cfg.temp, cfg.top_p);

    std::mt19937_64 rng(2024);
    std::vector<int> hist(vocab, 0);
    const int n = 120000;
    int valid = 0;
    for (int i = 0; i < n; i++) {
        const int tok = sample_logits(logits.data(), vocab, cfg, history, rng);
        if (tok >= 0 && tok < vocab) { hist[tok]++; valid++; }
    }
    TEST_ASSERT_MSG(valid > 0, "top_p sampling must produce valid draws");
    double l1 = 0.0;
    for (int k = 0; valid > 0 && k < vocab; k++)
        l1 += std::fabs((double)hist[k] / valid - analytic[k]);
    TEST_ASSERT_MSG(l1 < 0.03, "GPU-assisted top_p dist must match analytic nucleus (L1<0.03)");
}

TEST_CASE(GpuSamplerCudaFixture, independent_workers_sample_distinct_logits) {
    if (!gpu_sampler_test_available()) return;
    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices) == cudaSuccess);
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    bool ok[2] = {true, true};
    auto worker = [&](int id) {
        ++ready;
        while (!go.load()) std::this_thread::yield();
        for (int i = 0; i < 32; ++i) {
            const int device = (i + id) % (devices > 1 ? 2 : 1);
            if (cudaSetDevice(device) != cudaSuccess) { ok[id] = false; break; }
            const int vocab = 1024 + (i % 3) * 1024;
            const int expected = id * 100 + i;
            std::vector<float> logits(vocab, -100.0f);
            logits[expected] = 100.0f;
            SamplerCfg cfg;
            cfg.temp = 0.0f;
            cfg.top_k = 0;
            cfg.top_p = 1.0f;
            const int token = geometric_sample_logits_cuda(
                logits.data(), vocab, cfg, {}, 0.5, false);
            if (token != expected) ok[id] = false;
            cfg.temp = 1.0f;
            std::vector<float> probs(vocab);
            if (!geometric_compute_probs_cuda(logits.data(), vocab, cfg, {},
                                              probs.data(), false) || probs[expected] < 0.999f)
                ok[id] = false;
        }
    };
    std::thread a(worker, 0), b(worker, 1);
    while (ready.load() != 2) std::this_thread::yield();
    go = true;
    a.join();
    b.join();
    CHECK(ok[0]);
    CHECK(ok[1]);
}

// Reference min_p + softmax (and optional top_p) matching CPU sampler.cpp.
static std::vector<double> cpu_min_p_dist(const std::vector<float> & logits, float temp,
                                          float min_p, double top_p = 1.0) {
    const double inv_t = 1.0 / std::max(1e-3f, temp);
    float lmax = -1e30f;
    for (float l : logits) lmax = std::max(lmax, l);
    const float thr = min_p > 0.0f ? lmax + std::log(std::min(min_p, 1.0f)) : -1e30f;
    const double xmax = (double)lmax * inv_t;
    std::vector<double> p(logits.size(), 0.0);
    double z = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        if (logits[i] >= thr) {
            p[i] = std::exp((double)logits[i] * inv_t - xmax);
            z += p[i];
        }
    }
    for (auto & x : p) x /= z;
    if (top_p > 0.0 && top_p < 1.0) {
        std::vector<int> idx(p.size());
        for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return p[a] > p[b]; });
        std::vector<double> q(p.size(), 0.0);
        double cum = 0.0, znuc = 0.0;
        std::vector<int> keep;
        for (int i : idx) {
            if (p[i] <= 0.0) break;
            keep.push_back(i);
            cum += p[i];
            if (cum >= top_p) break;
        }
        for (int i : keep) znuc += p[i];
        for (int i : keep) q[i] = p[i] / znuc;
        return q;
    }
    return p;
}

TEST_CASE(GpuSamplerCudaFixture, test_gpu_compute_probs_min_p) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 65;  // non-multiple of 4 to cover scalar tail
    std::vector<float> logits(vocab, -20.0f);
    logits[0] = -10.0f;
    logits[1] = -6.0f;    // dropped for min_p=0.005 (threshold ~ -5.298)
    logits[2] = -4.0f;    // kept for min_p=0.005, dropped for min_p>=1.0
    logits[3] = 0.0f;     // peak
    logits[64] = -3.5f;   // scalar tail token, kept for min_p=0.005

    for (float min_p : {0.0f, 0.005f, 1.0f, 1.5f}) {
        SamplerCfg cfg;
        cfg.temp = 0.8f;
        cfg.min_p = min_p;
        std::vector<float> probs(vocab);
        const bool ok = geometric_compute_probs_cuda(logits.data(), vocab, cfg, {},
                                                     probs.data(), /*on_device=*/false);
        TEST_ASSERT_MSG(ok, "geometric_compute_probs_cuda must succeed with min_p");
        auto ref = cpu_min_p_dist(logits, cfg.temp, min_p);
        double l1 = 0.0, sum = 0.0;
        for (int i = 0; i < vocab; i++) {
            l1 += std::fabs((double)probs[i] - ref[i]);
            sum += probs[i];
            if (min_p >= 0.005f && (i == 0 || i == 1 || (i >= 4 && i < 64))) {
                TEST_ASSERT_MSG(probs[i] == 0.0f, "filtered tail token must have exact zero prob");
            }
            if (min_p >= 1.0f && i != 3) {
                TEST_ASSERT_MSG(probs[i] == 0.0f, "min_p>=1.0 must keep only peak token(s)");
            }
        }
        TEST_ASSERT_MSG(l1 < 1e-3, "GPU min_p probs must match CPU reference");
        TEST_ASSERT_MSG(std::fabs(sum - 1.0) < 1e-3, "GPU min_p probs must sum to ~1");
    }

    // Tied peaks with min_p=1.0 keep all tied peaks equally; penalties shift peak before min_p.
    std::vector<float> tied(vocab, -10.0f);
    tied[5] = 2.0f;
    tied[64] = 2.0f;
    SamplerCfg tie_cfg;
    tie_cfg.temp = 1.0f;
    tie_cfg.min_p = 1.0f;
    std::vector<float> tie_probs(vocab);
    TEST_ASSERT_MSG(geometric_compute_probs_cuda(tied.data(), vocab, tie_cfg, {},
                                                 tie_probs.data(), false),
                    "tied min_p=1.0 probs must succeed");
    TEST_ASSERT_MSG(std::fabs(tie_probs[5] - 0.5f) < 1e-4f && std::fabs(tie_probs[64] - 0.5f) < 1e-4f,
                    "tied peaks must split mass 50/50 under min_p=1.0");

    SamplerCfg pen_cfg = tie_cfg;
    pen_cfg.pres_pen = 1.0f;
    std::vector<int32_t> hist = {5};  // demotes token 5 from 2.0 to 1.0 -> token 64 alone survives
    TEST_ASSERT_MSG(geometric_compute_probs_cuda(tied.data(), vocab, pen_cfg, hist,
                                                 tie_probs.data(), false),
                    "penalized min_p=1.0 probs must succeed");
    TEST_ASSERT_MSG(tie_probs[5] == 0.0f && std::fabs(tie_probs[64] - 1.0f) < 1e-4f,
                    "penalties must apply before min_p cutoff");
}

TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_min_p_distribution) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 33;
    std::vector<float> logits(vocab, -20.0f);
    // Leading tokens 0..4 are filtered out; surviving tokens sit at 5, 12, 32.
    logits[0] = -10.0f;
    logits[1] = -6.0f;
    logits[5] = -2.0f;
    logits[12] = 0.0f;
    logits[32] = -3.0f;

    SamplerCfg cfg;
    cfg.temp = 0.9f;
    cfg.min_p = 0.01f;  // threshold ~ -4.605
    auto ref = cpu_min_p_dist(logits, cfg.temp, cfg.min_p);

    // Boundary check: r_uniform == 0.0 must never pick a filtered leading token.
    const int zero_tok = geometric_sample_logits_cuda(logits.data(), vocab, cfg, {}, 0.0, false);
    TEST_ASSERT_MSG(zero_tok == 5 || zero_tok == 12 || zero_tok == 32,
                    "r_uniform=0.0 must pick a surviving token, not a filtered leading token");

    const double l1 = gpu_empirical_l1(logits, cfg, ref, 80000);
    TEST_ASSERT_MSG(l1 < 0.03, "GPU min_p sample dist must match CPU reference");

    // All-equal logits with min_p=1.0 remain uniform across the full vocab.
    std::vector<float> equal(16, 1.25f);
    SamplerCfg eq_cfg;
    eq_cfg.temp = 1.0f;
    eq_cfg.min_p = 1.0f;
    std::vector<double> uniform(16, 1.0 / 16.0);
    const double eq_l1 = gpu_empirical_l1(equal, eq_cfg, uniform, 40000);
    TEST_ASSERT_MSG(eq_l1 < 0.04, "all-equal logits with min_p=1.0 must stay uniform");

    // Greedy ignores min_p even when min_p=1.0.
    SamplerCfg greedy;
    greedy.temp = 0.0f;
    greedy.min_p = 1.0f;
    TEST_ASSERT_MSG(geometric_sample_logits_cuda(logits.data(), vocab, greedy, {}, 0.5, false) == 12,
                    "greedy GPU draw with min_p=1.0 must return argmax");
}

TEST_CASE(GpuSamplerCudaFixture, test_gpu_sampler_min_p_top_p_distribution) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 48;
    auto logits = gpu_test_logits(vocab, 19);
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.min_p = 0.05f;
    cfg.top_p = 0.85f;
    std::vector<int32_t> history;
    auto ref = cpu_min_p_dist(logits, cfg.temp, cfg.min_p, cfg.top_p);

    std::mt19937_64 rng(777);
    std::vector<int> hist(vocab, 0);
    const int n = 80000;
    int valid = 0;
    for (int i = 0; i < n; i++) {
        const int tok = sample_logits(logits.data(), vocab, cfg, history, rng);
        if (tok >= 0 && tok < vocab) { hist[tok]++; valid++; }
    }
    TEST_ASSERT_MSG(valid == n, "GPU-assisted min_p+top_p must produce valid draws");
    double l1 = 0.0;
    for (int k = 0; k < vocab; k++) {
        if (ref[k] == 0.0) {
            TEST_ASSERT_MSG(hist[k] == 0, "filtered token must never be sampled under min_p+top_p");
        }
        l1 += std::fabs((double)hist[k] / valid - ref[k]);
    }
    TEST_ASSERT_MSG(l1 < 0.03, "GPU-assisted min_p+top_p dist must match CPU reference");
}

// Device-resident sparse probability extraction (geometric_device_distribution_cuda)
// must match CPU sampler_distribution() across top_k, top_p, top_k+top_p, penalties,
// and unaligned multi-row device offsets, and cleanly signal fallback on unsupported inputs.
TEST_CASE(GpuSamplerCudaFixture, test_gpu_device_distribution_matches_cpu) {
    if (!gpu_sampler_test_available()) { std::fprintf(stderr, " (skip: no CUDA) "); return; }
    const int vocab = 257;  // non-multiple of 4 exercises unaligned row 1 offset
    auto row0 = gpu_test_logits(vocab, 101);
    auto row1 = gpu_test_logits(vocab, 202);
    // Boost a few top modes so top_p/top_k cut cleanly within candidate cap.
    row0[17] = 10.5f; row0[83] = 9.8f; row0[200] = 9.1f; row0[5] = 8.4f;
    row1[42] = 11.2f; row1[99] = 10.6f; row1[12] = 9.9f; row1[256] = 9.2f;

    std::vector<float> rows(2 * (size_t)vocab);
    std::copy(row0.begin(), row0.end(), rows.begin());
    std::copy(row1.begin(), row1.end(), rows.begin() + vocab);

    float * d_rows = nullptr;
    REQUIRE(cudaMalloc(&d_rows, rows.size() * sizeof(float)) == cudaSuccess);
    std::unique_ptr<float, decltype(&cudaFree)> guard(d_rows, cudaFree);
    REQUIRE(cudaMemcpy(d_rows, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    struct Case {
        int row;
        float temp;
        int top_k;
        float top_p;
        float rep;
        float freq;
        float pres;
        std::vector<int32_t> hist;
    };
    const Case cases[] = {
        {0, 1.0f, 32, 1.0f, 1.0f, 0.0f, 0.0f, {}},
        {0, 0.9f, 0,  0.92f, 1.0f, 0.0f, 0.0f, {}},
        {0, 1.0f, 64, 0.95f, 1.0f, 0.0f, 0.0f, {}},
        {1, 0.8f, 32, 0.90f, 1.3f, 0.4f, 0.5f, {42, 42, 99, 12}},
    };
    for (const auto & tc : cases) {
        SamplerCfg cfg;
        cfg.temp = tc.temp;
        cfg.top_k = tc.top_k;
        cfg.top_p = tc.top_p;
        cfg.rep_pen = tc.rep;
        cfg.freq_pen = tc.freq;
        cfg.pres_pen = tc.pres;

        const float * h_row = rows.data() + (size_t)tc.row * (size_t)vocab;
        const float * d_row = d_rows + (size_t)tc.row * (size_t)vocab;

        std::vector<std::pair<float, int>> cpu_dist, gpu_dist;
        sampler_distribution(h_row, vocab, cfg, tc.hist, cpu_dist);
        const bool ok = geometric_device_distribution_cuda(d_row, vocab, cfg, tc.hist, gpu_dist);
        TEST_ASSERT_MSG(ok, "geometric_device_distribution_cuda must succeed for supported top_k/top_p");
        TEST_ASSERT_MSG(gpu_dist.size() == cpu_dist.size(), "support size must match CPU sampler_distribution");

        // Also verify device single-sample draw on the same (possibly unaligned) row.
        const int sampled = geometric_sample_device_logits_cuda(d_row, vocab, cfg, tc.hist, 0.25);
        TEST_ASSERT_MSG(sampled >= 0 && sampled < vocab, "device sample must return a valid token id");

        std::unordered_map<int, float> cpu_map, gpu_map;
        double gpu_sum = 0.0;
        for (const auto & e : cpu_dist) cpu_map[e.second] = e.first;
        for (const auto & e : gpu_dist) { gpu_map[e.second] = e.first; gpu_sum += e.first; }
        TEST_ASSERT_MSG(std::fabs(gpu_sum - 1.0) < 1e-4, "GPU distribution must sum to 1");
        double l1 = 0.0;
        for (const auto & kv : cpu_map) {
            const auto it = gpu_map.find(kv.first);
            l1 += std::fabs((double)kv.second - (it != gpu_map.end() ? (double)it->second : 0.0));
        }
        TEST_ASSERT_MSG(l1 < 1e-3, "GPU distribution must match CPU sampler_distribution (L1 < 1e-3)");
    }

    // Unsupported configs must return false cleanly so callers fall back to CPU.
    std::vector<std::pair<float, int>> fallback_dist;
    {
        SamplerCfg greedy; greedy.temp = 0.0f; greedy.top_k = 32;
        TEST_ASSERT_MSG(!geometric_device_distribution_cuda(d_rows, vocab, greedy, {}, fallback_dist),
                        "temp<=0 must fall back");
        SamplerCfg with_min_p; with_min_p.temp = 1.0f; with_min_p.top_k = 32; with_min_p.min_p = 0.05f;
        TEST_ASSERT_MSG(!geometric_device_distribution_cuda(d_rows, vocab, with_min_p, {}, fallback_dist),
                        "min_p>0 must fall back");
        SamplerCfg plain_temp; plain_temp.temp = 1.0f;
        TEST_ASSERT_MSG(!geometric_device_distribution_cuda(d_rows, vocab, plain_temp, {}, fallback_dist),
                        "plain temp without top_k/top_p must fall back");
    }

    // All -INFINITY row must fail closed without NaN/garbage.
    std::vector<float> neg_inf(vocab, -INFINITY);
    REQUIRE(cudaMemcpy(d_rows, neg_inf.data(), vocab * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    SamplerCfg topk_cfg; topk_cfg.temp = 1.0f; topk_cfg.top_k = 16;
    TEST_ASSERT_MSG(!geometric_device_distribution_cuda(d_rows, vocab, topk_cfg, {}, fallback_dist),
                    "all -INF logits must fall back cleanly");
    TEST_ASSERT_MSG(fallback_dist.empty(), "fallback output must stay empty");
}
