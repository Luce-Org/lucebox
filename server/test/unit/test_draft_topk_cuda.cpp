// Correctness test for geometric_extract_draft_topk_cuda (GPU) vs extract_draft_topk (CPU).
//
// The GPU kernel in src/common/geometric_draft_topk_cuda.cu is a drop-in
// replacement for the CPU top-K + online-logsumexp path in ddtree.cpp. This test
// feeds the same random logits to both and asserts the GPU results match the CPU
// reference:
//   - token ids identical (rank by rank, per position)
//   - log-probs within a small bf16/float tolerance
//
// Exact float ties (where two vocab entries share a logit) are vanishingly
// unlikely with random normal logits, but if one does occur the two paths may
// order the tied ids differently; we treat an id swap as OK when the matching
// log-probs are equal within tolerance.
//
// Build: registered in server/CMakeLists.txt under LUCE_TESTS for both the
//        CUDA and HIP backends (the HIP build compiles this via the hip_compat
//        <cuda_runtime.h> shim). Run: ./test_draft_topk_cuda (0 = pass).

#include "CppUnitTestFramework.hpp"
#include "../../src/common/geometric_draft_topk_cuda.h"
#include "../../src/common/ddtree.h"

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstring>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using luce::common::DFlash2CodebookDtype;
using luce::common::extract_draft_topk;
using luce::common::geometric_extract_draft_topk_cuda;
using luce::common::geometric_draft_topk_cuda_supports_k;
using luce::common::geometric_select_dflash2_chains_cuda;

namespace {

// Tolerance on log-prob magnitude. CPU uses double-free float exp/log; the GPU
// kernel does the same in f32 with a different reduction order, so small drift
// is expected — 2e-3 is comfortably above observed error and well below the gap
// between distinct top-K logits.
constexpr float kLogProbTol = 2e-3f;

struct Case {
    int   n;
    int   vocab;
    int   K;
    float temp;
};

bool run_case(const Case & c, unsigned seed) {
    const size_t n_logits = (size_t)c.n * c.vocab;
    const size_t n_out    = (size_t)c.n * c.K;

    std::vector<float> h_logits(n_logits);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.f, 4.f);
    for (auto & x : h_logits) x = dist(rng);

    // CPU reference (the production path).
    std::vector<float>   cpu_lp(n_out);
    std::vector<int32_t> cpu_ids(n_out);
    extract_draft_topk(h_logits.data(), c.n, c.vocab, c.K,
                       cpu_lp.data(), cpu_ids.data(), c.temp);

    // GPU kernel: logits must live in device memory.
    float * d_logits = nullptr;
    cudaError_t err = cudaMalloc(&d_logits, n_logits * sizeof(float));
    if (err != cudaSuccess) {
        printf("  cudaMalloc failed: %s\n", cudaGetErrorString(err));
        return false;
    }
    cudaMemcpy(d_logits, h_logits.data(), n_logits * sizeof(float),
               cudaMemcpyHostToDevice);

    std::vector<float>   gpu_lp(n_out);
    std::vector<int32_t> gpu_ids(n_out);
    bool ok = geometric_extract_draft_topk_cuda(d_logits, c.n, c.vocab, c.K,
                                      gpu_lp.data(), gpu_ids.data(), c.temp);
    cudaFree(d_logits);

    if (!ok) {
        printf("  FAIL: geometric_extract_draft_topk_cuda returned false\n");
        return false;
    }

    int   id_mismatch = 0;
    int   tie_swap    = 0;
    float max_lp_err  = 0.f;
    for (int r = 0; r < c.n; r++) {
        for (int k = 0; k < c.K; k++) {
            const size_t i = (size_t)r * c.K + k;
            const float lp_err = std::fabs(gpu_lp[i] - cpu_lp[i]);
            max_lp_err = std::fmax(max_lp_err, lp_err);

            if (gpu_ids[i] != cpu_ids[i]) {
                // Accept as a tie reorder only if the log-prob at this rank is
                // identical within tolerance (both paths picked equal-logit
                // entries, just in a different order).
                if (lp_err <= kLogProbTol) {
                    tie_swap++;
                } else {
                    id_mismatch++;
                    if (id_mismatch <= 8) {
                        printf("    id mismatch pos=%d rank=%d gpu=%d(lp=%.5f) "
                               "cpu=%d(lp=%.5f)\n",
                               r, k, gpu_ids[i], gpu_lp[i],
                               cpu_ids[i], cpu_lp[i]);
                    }
                }
            }
        }
    }

    const bool pass = (id_mismatch == 0) && (max_lp_err <= kLogProbTol);
    printf("  [%s] n=%d vocab=%d K=%d temp=%.2f  id_mismatch=%d tie_swap=%d "
           "max_lp_err=%.3e\n",
           pass ? "PASS" : "FAIL", c.n, c.vocab, c.K, c.temp,
           id_mismatch, tie_swap, max_lp_err);
    return pass;
}

}  // namespace

namespace {
struct DraftTopkCudaFixture {};
}

TEST_CASE(DraftTopkCudaFixture, draft_topk_cuda_dispatch_contract_host_only) {
    for (int K = -1; K <= 18; ++K) {
        const bool expected = (K >= 1 && K <= 8) || K == 12 || K == 16;
        CHECK(geometric_draft_topk_cuda_supports_k(K) == expected);
    }

    const void * invalid_device_pointer =
        reinterpret_cast<const void *>(uintptr_t{1});
    std::vector<float> log_probs(64, 123.0f);
    std::vector<int32_t> token_ids(64, 456);
    for (int K : {0, 9, 10, 11, 13, 14, 15, 17, 64}) {
        CHECK(!geometric_extract_draft_topk_cuda(
            invalid_device_pointer, 1, 128, K,
            log_probs.data(), token_ids.data(), 1.0f));
        CHECK(log_probs[0] == 123.0f);
        CHECK(token_ids[0] == 456);
    }
    CHECK(!geometric_extract_draft_topk_cuda(
        invalid_device_pointer, 1, 8, 16,
        log_probs.data(), token_ids.data(), 1.0f));
    CHECK(!geometric_extract_draft_topk_cuda(
        invalid_device_pointer, 1, 128, 8,
        log_probs.data(), token_ids.data(), 1.0f));
    CHECK(log_probs[0] == 123.0f);
    CHECK(token_ids[0] == 456);
}

TEST_CASE(DraftTopkCudaFixture, draft_topk_cuda_suite) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        printf("SKIP: no CUDA device available\n");
        return;
    }

    const Case cases[] = {
        // Realistic decode shape: Qwen3.5 vocab, small position batch.
        {15,  151936, 8,  1.0f},
        {1,   151936, 8,  1.0f},
        {15,  151936, 8,  0.7f},   // temperature scaling
        {15,  151936, 8,  2.0f},
        // Small/edge shapes to stress the kernel's split-K / tail handling.
        {7,   1024,   8,  1.0f},
        {32,  4096,   8,  1.0f},
        {3,   257,    8,  1.0f},    // vocab barely above K, non-power-of-two
        {1,   151936, 1,  1.0f},    // K=1 (argmax + log_z)
        {15,  151936, 4,  1.0f},
        {3,   4096,   12, 1.0f},
        {3,   4096,   16, 1.0f},
    };

    int failures = 0;
    int idx = 0;
    for (const Case & c : cases) {
        if (!run_case(c, /*seed=*/1234u + idx)) failures++;
        idx++;
    }

    if (failures) {
        printf("\nFAILED: %d/%d cases\n", failures, idx);
    }
    REQUIRE(failures == 0);
    printf("\nALL PASS: %d/%d cases\n", idx, idx);
}

// Workers overlap different logits and allocation sizes. With two devices,
// alternate ownership as well, so replacement must free on the old device.
TEST_CASE(DraftTopkCudaFixture, draft_topk_concurrent_workers_and_device_changes) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        printf("SKIP: no CUDA device available\n");
        return;
    }
    const int used_devices = devices > 1 ? 2 : 1;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    bool ok[2] = {true, true};
    auto worker = [&](int id) {
        ++ready;
        while (!go.load()) std::this_thread::yield();
        for (int i = 0; i < 8; ++i) {
            const int device = (i + id) % used_devices;
            if (cudaSetDevice(device) != cudaSuccess ||
                !run_case({1 + (i % 3) * 7, 4096, 8, 0.7f},
                          1000u + id * 100u + i)) {
                ok[id] = false;
                break;
            }
            int current = -1;
            if (cudaGetDevice(&current) != cudaSuccess || current != device)
                ok[id] = false;
        }
    };
    std::thread a(worker, 0), b(worker, 1);
    while (ready.load() != 2) std::this_thread::yield();
    go = true;
    a.join();
    b.join(); // Worker-owned GPU scratch is destroyed here.
    CHECK(ok[0]);
    CHECK(ok[1]);
}

namespace {

uint16_t f32_to_bf16_trunc(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float x = 0.0f;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

uint16_t f32_to_f16_rne(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = f & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half += 1u;
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) half += 1u;
    return static_cast<uint16_t>(half);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

bool run_dflash2_selector_case(
        int n_lanes, int q_len, int vocab, int codebook_vocab, int rank, int K,
        DFlash2CodebookDtype pred_dtype, DFlash2CodebookDtype succ_dtype,
        unsigned seed) {
    const int n_cand = q_len - 1;
    const int n_positions = n_lanes * n_cand;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist_logits(0.0f, 3.0f);
    std::normal_distribution<float> dist_vec(0.0f, 0.2f);

    std::vector<float> h_logits((size_t)n_positions * vocab);
    for (float & v : h_logits) v = dist_logits(rng);
    std::vector<float> h_hproj((size_t)n_positions * rank);
    for (float & v : h_hproj) v = dist_vec(rng);

    std::vector<float> h_pred_f32((size_t)codebook_vocab * rank);
    std::vector<float> h_succ_f32((size_t)codebook_vocab * rank);
    for (float & v : h_pred_f32) v = dist_vec(rng);
    for (float & v : h_succ_f32) v = dist_vec(rng);

    auto encode_cb = [&](const std::vector<float> & src, DFlash2CodebookDtype dt,
                         std::vector<uint8_t> & raw, std::vector<float> & decoded) {
        decoded.resize(src.size());
        if (dt == DFlash2CodebookDtype::F32) {
            raw.resize(src.size() * sizeof(float));
            std::memcpy(raw.data(), src.data(), raw.size());
            decoded = src;
        } else if (dt == DFlash2CodebookDtype::F16) {
            raw.resize(src.size() * sizeof(uint16_t));
            auto * p = reinterpret_cast<uint16_t *>(raw.data());
            for (size_t i = 0; i < src.size(); ++i) {
                p[i] = f32_to_f16_rne(src[i]);
                decoded[i] = f16_to_f32(p[i]);
            }
        } else {
            raw.resize(src.size() * sizeof(uint16_t));
            auto * p = reinterpret_cast<uint16_t *>(raw.data());
            for (size_t i = 0; i < src.size(); ++i) {
                p[i] = f32_to_bf16_trunc(src[i]);
                decoded[i] = bf16_to_f32(p[i]);
            }
        }
    };

    std::vector<uint8_t> pred_raw, succ_raw;
    std::vector<float> pred_dec, succ_dec;
    encode_cb(h_pred_f32, pred_dtype, pred_raw, pred_dec);
    encode_cb(h_succ_f32, succ_dtype, succ_raw, succ_dec);

    std::vector<int32_t> last_tokens((size_t)n_lanes);
    for (int l = 0; l < n_lanes; ++l) {
        last_tokens[(size_t)l] = static_cast<int32_t>((l * 131 + 17) % codebook_vocab);
    }

    // CPU reference (exact dflash2_batch.cpp finish_batched_selection loop).
    std::vector<float> cand_lp((size_t)n_positions * K);
    std::vector<int32_t> cand_ids((size_t)n_positions * K);
    extract_draft_topk(h_logits.data(), n_positions, vocab, K,
                       cand_lp.data(), cand_ids.data(), 1.0f);

    std::vector<int32_t> cpu_out((size_t)n_lanes * q_len, -1);
    for (int lane = 0; lane < n_lanes; ++lane) {
        cpu_out[(size_t)lane * q_len + 0] = last_tokens[(size_t)lane];
        int32_t pred_tok = last_tokens[(size_t)lane];
        for (int depth = 0; depth < n_cand; ++depth) {
            const int position = lane * n_cand + depth;
            const float * pred = pred_dec.data() + (size_t)pred_tok * rank;
            const float * hidden = h_hproj.data() + (size_t)position * rank;
            float best_score = -INFINITY;
            int best_cand = 0;
            for (int c = 0; c < K; ++c) {
                const int crow = position * K + c;
                const int32_t cid = cand_ids[(size_t)crow];
                const float * succ = succ_dec.data() + (size_t)cid * rank;
                float corr = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    corr += pred[r] * hidden[r] * succ[r];
                }
                const float score = cand_lp[(size_t)crow] + corr;
                if (score > best_score) {
                    best_score = score;
                    best_cand = c;
                }
            }
            const int32_t chosen = cand_ids[(size_t)(position * K + best_cand)];
            cpu_out[(size_t)lane * q_len + depth + 1] = chosen;
            pred_tok = chosen;
        }
    }

    void *d_logits = nullptr, *d_hproj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    if (cudaMalloc(&d_logits, h_logits.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_hproj, h_hproj.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_pred, pred_raw.size()) != cudaSuccess ||
        cudaMalloc(&d_succ, succ_raw.size()) != cudaSuccess) {
        if (d_logits) (void)cudaFree(d_logits);
        if (d_hproj) (void)cudaFree(d_hproj);
        if (d_pred) (void)cudaFree(d_pred);
        if (d_succ) (void)cudaFree(d_succ);
        return false;
    }
    if (cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_hproj, h_hproj.data(), h_hproj.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_pred, pred_raw.data(), pred_raw.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_succ, succ_raw.data(), succ_raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaFree(d_logits);
        (void)cudaFree(d_hproj);
        (void)cudaFree(d_pred);
        (void)cudaFree(d_succ);
        return false;
    }

    std::vector<int32_t> gpu_out((size_t)n_lanes * q_len, -999);
    const bool ok = geometric_select_dflash2_chains_cuda(
        d_logits, d_hproj, d_pred, d_succ, pred_dtype, succ_dtype,
        n_lanes, q_len, vocab, codebook_vocab, rank, K,
        last_tokens.data(), gpu_out.data(), nullptr);

    (void)cudaFree(d_logits);
    (void)cudaFree(d_hproj);
    (void)cudaFree(d_pred);
    (void)cudaFree(d_succ);
    if (!ok) return false;

    int mismatches = 0;
    for (size_t i = 0; i < cpu_out.size(); ++i) {
        if (gpu_out[i] != cpu_out[i]) {
            ++mismatches;
            if (mismatches <= 8) {
                std::printf("  dflash2 selector mismatch idx=%zu lane=%zu depth=%zu gpu=%d cpu=%d\n",
                            i, i / (size_t)q_len, i % (size_t)q_len, gpu_out[i], cpu_out[i]);
            }
        }
    }
    return mismatches == 0;
}

}  // namespace

TEST_CASE(DraftTopkCudaFixture, dflash2_chain_selector_cuda_parity) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        printf("SKIP: no CUDA/HIP device available\n");
        return;
    }
    unsigned seed = 4242u;
    for (DFlash2CodebookDtype dt : {
             DFlash2CodebookDtype::F32,
             DFlash2CodebookDtype::F16,
             DFlash2CodebookDtype::BF16}) {
        for (int n_lanes : {1, 4, 10}) {
            for (int q_len : {2, 4, 8, 16}) {
                if (n_lanes > 1 && q_len == 16) continue;
                CHECK(run_dflash2_selector_case(
                    n_lanes, q_len, /*vocab=*/4096, /*codebook_vocab=*/4096,
                    /*rank=*/256, /*K=*/16, dt, dt, seed++));
            }
        }
    }
    // Realistic Qwen3.8 vocab + mixed F16/BF16 codebooks at C=4, q_len=8.
    CHECK(run_dflash2_selector_case(
        4, 8, /*vocab=*/248320, /*codebook_vocab=*/248320,
        /*rank=*/256, /*K=*/16,
        DFlash2CodebookDtype::F16, DFlash2CodebookDtype::BF16, seed++));
}

TEST_CASE(DraftTopkCudaFixture, dflash2_chain_selector_rejects_invalid_inputs_and_nonfinite_logits) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        printf("SKIP: no CUDA/HIP device available\n");
        return;
    }
    constexpr int n_lanes = 1;
    constexpr int q_len = 4;
    constexpr int n_cand = q_len - 1;
    constexpr int vocab = 64;
    constexpr int rank = 16;
    constexpr int K = 4;

    std::vector<float> h_logits((size_t)n_lanes * n_cand * vocab, -INFINITY);
    std::vector<float> h_hproj((size_t)n_lanes * n_cand * rank, 0.1f);
    std::vector<float> h_cb((size_t)vocab * rank, 0.1f);
    std::vector<int32_t> last_tokens{1};
    std::vector<int32_t> out((size_t)n_lanes * q_len, 99);

    void *d_logits = nullptr, *d_hproj = nullptr, *d_pred = nullptr, *d_succ = nullptr;
    CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_hproj, h_hproj.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_pred, h_cb.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_succ, h_cb.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_hproj, h_hproj.data(), h_hproj.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_pred, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_succ, h_cb.data(), h_cb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    // 1. All -INFINITY logits produce -1 sentinels in top-K; fused selector must fail cleanly.
    CHECK(!geometric_select_dflash2_chains_cuda(
        d_logits, d_hproj, d_pred, d_succ,
        DFlash2CodebookDtype::F32, DFlash2CodebookDtype::F32,
        n_lanes, q_len, vocab, vocab, rank, K,
        last_tokens.data(), out.data(), nullptr));

    // 1b. Mixed NaN + finite logits produce NaN log-probs; fused selector must fail cleanly.
    std::fill(h_logits.begin(), h_logits.end(), 1.0f);
    h_logits[0] = NAN;
    CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(!geometric_select_dflash2_chains_cuda(
        d_logits, d_hproj, d_pred, d_succ,
        DFlash2CodebookDtype::F32, DFlash2CodebookDtype::F32,
        n_lanes, q_len, vocab, vocab, rank, K,
        last_tokens.data(), out.data(), nullptr));

    // 2. Invalid codebook dtype must fail before queuing device work.
    CHECK(!geometric_select_dflash2_chains_cuda(
        d_logits, d_hproj, d_pred, d_succ,
        static_cast<DFlash2CodebookDtype>(99), DFlash2CodebookDtype::F32,
        n_lanes, q_len, vocab, vocab, rank, K,
        last_tokens.data(), out.data(), nullptr));

    // 3. Overflowing vocab / lane*q_len dimensions must fail before launch.
    CHECK(!geometric_select_dflash2_chains_cuda(
        d_logits, d_hproj, d_pred, d_succ,
        DFlash2CodebookDtype::F32, DFlash2CodebookDtype::F32,
        n_lanes, q_len, INT_MAX, vocab, rank, K,
        last_tokens.data(), out.data(), nullptr));
    CHECK(!geometric_select_dflash2_chains_cuda(
        d_logits, d_hproj, d_pred, d_succ,
        DFlash2CodebookDtype::F32, DFlash2CodebookDtype::F32,
        1 << 20, 4096, vocab, vocab, rank, K,
        last_tokens.data(), out.data(), nullptr));

    (void)cudaFree(d_logits);
    (void)cudaFree(d_hproj);
    (void)cudaFree(d_pred);
    (void)cudaFree(d_succ);

    // 4. Subsequent valid call still succeeds cleanly.
    CHECK(run_dflash2_selector_case(
        1, 4, 64, 64, 16, 4,
        DFlash2CodebookDtype::F32, DFlash2CodebookDtype::F32, 12345u));
}
