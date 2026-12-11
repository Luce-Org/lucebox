// Amendment 10 step 0: the fused chunk-mass math (per plane and chunk a local max and local sum-exp, then a log-sum-exp
// over chunks) against the existing exact scorers. Pure CPU; the GPU kernel is tested against this reference.

#include "CppUnitTestFramework.hpp"

#include "kvflash_fused_mass_ref.h"
#include "kvflash_mass_synth.h"   // the reference scorer
#include "kvflash_fused_mass_cuda.h"
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
#include "ggml-backend.h"
#include "ggml-cuda.h"
#endif

#include <random>
#include <vector>

using namespace luce::common;

namespace {
struct KvflashFusedMassFixture {};

struct FSynth {
    KvFlashQkDims d;
    int C = 0, ct = 0;
    ggml_type type = GGML_TYPE_F32;
    std::vector<uint8_t> buf;
    std::vector<std::vector<float>> q;
    std::vector<bool> absent;
    size_t seg_bytes = 0;
    KvFlashExactKeys keys;
    void build(ggml_type t, int L, int Hq, int HK, int D, int chunks, int ctok, int nq, unsigned seed) {
        d.n_layers = L; d.n_q_heads = Hq; d.n_kv_heads = HK; d.head_dim = D;
        C = chunks; ct = ctok; type = t;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 1.5f);
        seg_bytes = (size_t)ct * ggml_row_size(t, D);
        buf.assign(seg_bytes * (size_t)C * L * HK, 0);
        std::vector<float> row((size_t)D);
        for (size_t r = 0; r < (size_t)C * L * HK * ct; r++) {
            for (auto & v : row) v = nd(rng);
            if (t == GGML_TYPE_F32) std::memcpy(&buf[r * D * 4], row.data(), (size_t)D * 4);
            else ggml_get_type_traits(t)->from_float_ref(row.data(), &buf[r * ggml_row_size(t, D)], D);
        }
        q.assign((size_t)nq, std::vector<float>((size_t)L * Hq * D));
        for (auto & x : q) for (auto & v : x) v = nd(rng);
        absent.assign((size_t)C, false);
        keys.n_chunks = C; keys.chunk_tokens = ct; keys.type = t;
        keys.seg = [this](int c, int l, int h) -> const uint8_t * {
            return absent[(size_t)c] ? nullptr : buf.data() + ((((size_t)c * d.n_layers + l) * d.n_kv_heads + h)) * seg_bytes;
        };
    }
    std::vector<const float *> qptrs() const { std::vector<const float *> p; for (auto & x : q) p.push_back(x.data()); return p; }
};

double rel(double a, double b) { return std::fabs(a - b) / std::max({std::fabs(a), std::fabs(b), 1e-30}); }

struct Worst { double mean = 0, planes_vs_double = 0; bool ok = false; };

Worst worst_vs_reference(const FSynth & s, double floor_abs) {
    Worst w;
    std::vector<std::vector<float>> ref, got;
    std::vector<KvFlashMassPlanes> gp;
    if (!kvflash_exact_mass_scores_multi(s.keys, s.d, s.qptrs(), ref, 2)) return w;
    KvFlashFusedPartials parts;
    if (!kvflash_fused_partials_ref(s.keys, s.d, s.qptrs(), parts)) return w;
    kvflash_fused_reduce_ref(parts, s.d, got, gp);
    w.ok = true;
    const int LH = parts.planes, C = parts.chunks;
    for (int i = 0; i < parts.nq; i++) {
        std::vector<double> mx((size_t)C, 0.0);
        std::vector<std::vector<double>> pm((size_t)C);
        for (int x = 0; x < LH; x++) {
            double M = -INFINITY, Z = 0;
            for (int c = 0; c < C; c++) if (parts.s(i, x, c) > 0) M = std::max(M, (double)parts.m(i, x, c) + std::log((double)parts.s(i, x, c)));
            if (M == -INFINITY) continue;
            for (int c = 0; c < C; c++) if (parts.s(i, x, c) > 0) Z += std::exp((double)parts.m(i, x, c) + std::log((double)parts.s(i, x, c)) - M);
            for (int c = 0; c < C; c++) {
                const double m = parts.s(i, x, c) > 0 ? std::exp((double)parts.m(i, x, c) + std::log((double)parts.s(i, x, c)) - M) / Z : 0.0;
                mx[(size_t)c] = std::max(mx[(size_t)c], m);
                pm[(size_t)c].push_back(m);
            }
        }
        for (int c = 0; c < C; c++) {
            auto & v = pm[(size_t)c];
            std::sort(v.begin(), v.end(), std::greater<double>());
            double top = 0;
            for (int k = 0; k < std::min<int>(kExactTopPlanes, (int)v.size()); k++) top += v[(size_t)k];
            top /= std::min(kExactTopPlanes, LH);
            const size_t k = (size_t)c;
            if (mx[k] > floor_abs) w.planes_vs_double = std::max(w.planes_vs_double, rel(mx[k], gp[(size_t)i].max[k]));
            if (top > floor_abs) w.planes_vs_double = std::max(w.planes_vs_double, rel(top, gp[(size_t)i].top[k]));
            if (ref[(size_t)i][k] > floor_abs) w.mean = std::max(w.mean, rel(ref[(size_t)i][k], got[(size_t)i][k]));
            else if (std::fabs(ref[(size_t)i][k] - got[(size_t)i][k]) > 1e-9) w.mean = 1.0;
        }
    }
    return w;
}

bool check_worst(const Worst & w, double) {
    std::fprintf(stderr, "mean %.3g planes(double) %.3g\n", w.mean, w.planes_vs_double);
    return w.ok && w.mean <= 1e-6 && w.planes_vs_double <= 1e-6;
}
}  // namespace

TEST_CASE(KvflashFusedMassFixture, fused_math_matches_the_exact_scorer_f32_and_q8_0) {
    for (ggml_type t : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        FSynth s;
        s.build(t, 3, 6, 2, 64, 40, 8, 5, 11);   // 18 planes, G = 3
        CHECK(check_worst(worst_vs_reference(s, 1e-8), 1e-5));
    }
}

TEST_CASE(KvflashFusedMassFixture, qwen35_shaped_planes_g6_and_absent_chunks) {
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 2, 24, 4, 64, 33, 16, 3, 5);   // G = 6, 48 planes > top-8
    s.absent[7] = s.absent[20] = true;
    CHECK(check_worst(worst_vs_reference(s, 1e-8), 1e-5));
}

TEST_CASE(KvflashFusedMassFixture, sharp_logits_do_not_overflow) {
    FSynth s;
    s.build(GGML_TYPE_F32, 1, 4, 2, 64, 12, 8, 2, 3);
    for (auto & x : s.q) for (auto & v : x) v *= 12.0f;   // logits in the hundreds
    CHECK(check_worst(worst_vs_reference(s, 1e-6), 1e-4));
}

// The MMQ-numerics reference stays near the float exact scorer (q is int8-quantized, as in today's graph).
TEST_CASE(KvflashFusedMassFixture, q8_reference_is_close_to_the_float_scorer) {
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 2, 12, 2, 64, 20, 8, 3, 21);
    std::vector<int8_t> q8; std::vector<float> qd;
    const int LH = s.d.n_layers * s.d.n_q_heads, D = s.d.head_dim;
    q8.resize(s.q.size() * LH * D); qd.resize(s.q.size() * LH * D / 32);
    for (size_t i = 0; i < s.q.size(); i++) kvflash_quantize_q8_1(s.q[i].data(), LH * D, &q8[i * LH * D], &qd[i * LH * D / 32]);
    KvFlashFusedPartials a, b;
    REQUIRE(kvflash_fused_partials_ref(s.keys, s.d, s.qptrs(), a));
    REQUIRE(kvflash_fused_partials_q8_ref(s.keys, s.d, (int)s.q.size(), q8.data(), qd.data(), b));
    std::vector<std::vector<float>> oa, ob;
    std::vector<KvFlashMassPlanes> pa, pb;
    kvflash_fused_reduce_ref(a, s.d, oa, pa);
    kvflash_fused_reduce_ref(b, s.d, ob, pb);
    double w = 0;
    for (size_t i = 0; i < oa.size(); i++) for (size_t c = 0; c < oa[i].size(); c++) w = std::max(w, rel(oa[i][c], ob[i][c]));
    std::fprintf(stderr, "q8 vs float mean worst %.3g\n", w);
    CHECK(w < 0.1);
}

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
namespace {
// Device run of the production paged fused kernel on `s` (Q8_0): chunks live in
// scattered paged blocks (block_size=16 when ct>=16, else ct).
// Returns the worst relative difference against the CPU reference with the same numerics; -1 on a setup failure.
double fused_gpu_worst(const FSynth & s, size_t max_partial_bytes, double floor_abs, int * tiles, int impl = 0) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");
    const int L = s.d.n_layers, HK = s.d.n_kv_heads, D = s.d.head_dim, ct = s.ct, C = s.C, nq = (int)s.q.size();
    const int LH = L * s.d.n_q_heads, nblk = D / 32;
    const int bs = (ct % 16 == 0) ? 16 : ct;
    const int bpc = ct / bs;
    const int total_phys = C * bpc + 5;
    ggml_init_params ip{ggml_tensor_overhead() * (size_t)(L + 4), nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> pool;
    for (int l = 0; l < L; l++) {
        pool.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)total_phys * bs, HK));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); ggml_backend_free(be); return -1; }

    KvFlashFusedPagedK pk;
    pk.block_size = bs;
    pk.chunk_k2_slot.assign((size_t)C, -1);
    pk.chunk_blocks.assign((size_t)C * (size_t)bpc, -1);
    const size_t blk_bytes = (size_t)bs * ggml_row_size(GGML_TYPE_Q8_0, D);
    for (int c = 0; c < C; c++) {
        for (int b = 0; b < bpc; b++) {
            const int32_t pb = total_phys - 1 - (c * bpc + b);   // reversed physical blocks
            pk.chunk_blocks[(size_t)c * (size_t)bpc + (size_t)b] = pb;
            for (int l = 0; l < L; l++) {
                for (int h = 0; h < HK; h++) {
                    const uint8_t * seg = s.keys.seg(c, l, h) + (size_t)b * blk_bytes;
                    const size_t at = (size_t)h * pool[(size_t)l]->nb[2] + (size_t)pb * blk_bytes;
                    ggml_backend_tensor_set(pool[(size_t)l], seg, at, blk_bytes);
                }
            }
        }
    }
    for (int l = 0; l < L; l++) pk.pool.push_back((const uint8_t *)pool[(size_t)l]->data);
    pk.pool_nb2 = pool[0]->nb[2];
    std::vector<int8_t> q8(s.q.size() * (size_t)LH * D);
    std::vector<float> qd(s.q.size() * (size_t)LH * nblk);
    std::vector<float> qsum(s.q.size() * (size_t)LH * nblk);
    for (size_t i = 0; i < s.q.size(); i++) {
        for (int x = 0; x < LH; x++) {
            const size_t row = i * (size_t)LH + (size_t)x;
            kvflash_quantize_q8_1_with_sum(
                s.q[i].data() + (size_t)x * D, D,
                &q8[row * D], &qd[row * nblk], &qsum[row * nblk]);
        }
    }
    KvFlashFusedGeom g; g.L = L; g.HK = HK; g.Hq = s.d.n_q_heads; g.D = D; g.ct = ct; g.C = C; g.nq = nq; g.impl = impl;
    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    std::vector<float> om((size_t)nq * C), ot((size_t)nq * C), ox((size_t)nq * C);
    KvFlashFusedTiming tm;
    std::string err;
    const bool ok = kvflash_fused_run_paged(
        ws, g, pk, q8.data(), qd.data(), qsum.data(),
        max_partial_bytes, om.data(), ot.data(), ox.data(), &tm, &err);
    kvflash_fused_ws_free(ws);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
    if (!ok) { std::fprintf(stderr, "fused paged run failed: %s\n", err.c_str()); return -1; }
    if (tiles) *tiles = tm.tiles;
    KvFlashFusedPartials parts;
    if (!kvflash_fused_partials_q8_ref(s.keys, s.d, nq, q8.data(), qd.data(), parts)) return -1;
    std::vector<std::vector<float>> ro; std::vector<KvFlashMassPlanes> rp;
    kvflash_fused_reduce_ref(parts, s.d, ro, rp);
    double w = 0;
    for (int i = 0; i < nq; i++)
        for (int c = 0; c < C; c++) {
            const size_t o = (size_t)i * C + c;
            if (ro[(size_t)i][(size_t)c] > floor_abs) w = std::max(w, rel(ro[(size_t)i][(size_t)c], om[o]));
            if (rp[(size_t)i].top[(size_t)c] > floor_abs) w = std::max(w, rel(rp[(size_t)i].top[(size_t)c], ot[o]));
            if (rp[(size_t)i].max[(size_t)c] > floor_abs) w = std::max(w, rel(rp[(size_t)i].max[(size_t)c], ox[o]));
        }
    return w;
}
}  // namespace

TEST_CASE(KvflashFusedMassFixture, device_kernel_matches_the_cpu_reference) {
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 3, 6, 2, 64, 41, 16, 5, 9);   // G = 3, 18 planes
    int tiles = 0;
    const double w = fused_gpu_worst(s, (size_t)1 << 30, 1e-8, &tiles);
    std::fprintf(stderr, "device vs reference worst %.3g (tiles %d)\n", w, tiles);
    CHECK(w >= 0);
    CHECK(w <= 1e-5);
}

TEST_CASE(KvflashFusedMassFixture, device_kernel_tiles_the_queries_without_changing_scores) {
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 2, 24, 4, 128, 67, 64, 19, 4);   // G = 6, 48 planes, ct 64, D 128
    int t1 = 0, t2 = 0;
    const double a = fused_gpu_worst(s, (size_t)1 << 30, 1e-8, &t1);
    const double b = fused_gpu_worst(s, (size_t)48 * 67 * 2 * 4 * 4, 1e-8, &t2);   // 4 queries per tile
    std::fprintf(stderr, "device vs reference worst %.3g / %.3g (tiles %d / %d)\n", a, b, t1, t2);
    CHECK(a >= 0); CHECK(b >= 0);
    CHECK(a <= 1e-5); CHECK(b <= 1e-5);
    CHECK(t1 == 1);
    CHECK(t2 > 1);
}

// The 27B shape: head dim 256 (8 q8_0 blocks per row), 64-token chunks, 24 q heads over 4 kv heads.
TEST_CASE(KvflashFusedMassFixture, device_kernel_matches_the_cpu_reference_at_d256_ct64) {
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 2, 24, 4, 256, 37, 64, 9, 11);
    int t1 = 0, t2 = 0;
    const double a = fused_gpu_worst(s, (size_t)1 << 30, 1e-8, &t1);
    const double b = fused_gpu_worst(s, (size_t)48 * 37 * 2 * 4 * 4, 1e-8, &t2);   // 4 queries per tile
    std::fprintf(stderr, "device vs reference at D=256 ct=64 worst %.3g / %.3g (tiles %d / %d)\n", a, b, t1, t2);
    CHECK(a >= 0); CHECK(b >= 0);
    CHECK(a <= 1e-5); CHECK(b <= 1e-5);
    CHECK(t1 == 1);
    CHECK(t2 > 1);
}

TEST_CASE(KvflashFusedMassFixture, wmma_arch_gate_matches_the_compiled_kernel_archs) {
    CHECK(kvflash_fused_arch_has_wmma("gfx1200"));
    CHECK(kvflash_fused_arch_has_wmma("gfx1201"));
    CHECK(kvflash_fused_arch_has_wmma("gfx1201:sramecc-:xnack-"));
    CHECK(!kvflash_fused_arch_has_wmma("gfx12-generic"));
    CHECK(!kvflash_fused_arch_has_wmma("gfx12-generic:xnack-"));
    CHECK(!kvflash_fused_arch_has_wmma("gfx1250"));
    CHECK(!kvflash_fused_arch_has_wmma("gfx12"));
    CHECK(!kvflash_fused_arch_has_wmma("gfx1151"));
    CHECK(!kvflash_fused_arch_has_wmma("sm_86"));
    CHECK(!kvflash_fused_arch_has_wmma(""));
    CHECK(!kvflash_fused_arch_has_wmma(nullptr));
}

TEST_CASE(KvflashFusedMassFixture, dp4a_impl_matches_and_wmma_impl_is_refused_off_gfx12) {
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 3, 6, 2, 64, 41, 16, 5, 9);
    const double w = fused_gpu_worst(s, (size_t)1 << 30, 1e-8, nullptr, 1);
    CHECK(w >= 0); CHECK(w <= 1e-5);
#if !defined(GGML_USE_HIP)
    CHECK(fused_gpu_worst(s, (size_t)1 << 30, 1e-8, nullptr, 2) < 0);   // CUDA has no gfx12 WMMA kernel: explicit request fails, auto falls back
#endif
}

// A failed run (here a 256 GiB cudaMalloc) must not leave the runtime's sticky error set: the next launch check, the fused kernel's
// own or ggml-cuda's in the logits-graph fallback, would read it and fail or abort.
// Skipped where the device shares the host's RAM: there the driver does not refuse the 256 GiB, it takes host pages
// until the OOM killer runs (it took down the GB10 CI runner).
TEST_CASE(KvflashFusedMassFixture, device_failed_run_leaves_no_cuda_error_behind) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");
    if (kvflash_fused_device_shares_host_memory()) {
        ggml_backend_free(be);
        SKIP("device shares host memory: an oversized cudaMalloc is not refused");
    }
    KvFlashFusedGeom g; g.L = 1; g.HK = 1; g.Hq = 1; g.D = 256; g.ct = 64; g.C = 1; g.nq = 1 << 30;
    KvFlashFusedPagedK pk;
    pk.pool = {nullptr};
    pk.block_size = 16;
    pk.chunk_k2_slot = {-1};
    pk.chunk_blocks = {0, 1, 2, 3};
    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    int8_t q8 = 0; float qd = 0, qsum = 0, o = 0;   // never read: the query buffer allocation fails first
    std::string err;
    CHECK(!kvflash_fused_run_paged(ws, g, pk, &q8, &qd, &qsum, (size_t)1 << 30, &o, &o, &o, nullptr, &err));
    CHECK(err.find("cudaMalloc") != std::string::npos);
    kvflash_fused_ws_free(ws);
    ggml_backend_free(be);
    FSynth s;
    s.build(GGML_TYPE_Q8_0, 3, 6, 2, 64, 41, 16, 5, 9);
    const double w = fused_gpu_worst(s, (size_t)1 << 30, 1e-8, nullptr);
    CHECK(w >= 0); CHECK(w <= 1e-5);
}

// Timing probe, off unless LUCE_FUSED_BENCH=<chunks> is set: random q8_0 K on the device, 128 queries, qwen35 shape.
TEST_CASE(KvflashFusedMassFixture, bench_device_kernel_when_asked) {
    const char * env = std::getenv("LUCE_FUSED_BENCH");
    if (!env) SKIP("LUCE_FUSED_BENCH not set");
    const int C = std::atoi(env), L = 16, HK = 4, Hq = 24, D = 256, ct = 64, nq = 128, nblk = D / 32;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    REQUIRE(be != nullptr);
    ggml_init_params ip{ggml_tensor_overhead() * (size_t)(L + 4), nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> pool;
    for (int l = 0; l < L; l++) pool.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)C * ct, HK));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    REQUIRE(buf != nullptr);
    std::mt19937 rng(1);
    std::vector<uint8_t> blob((size_t)64 << 20);
    for (size_t i = 0; i < blob.size(); i += 34) {
        const uint16_t d = ggml_fp32_to_fp16(0.02f);
        std::memcpy(&blob[i], &d, 2);
        for (int j = 0; j < 32 && i + 2 + j < blob.size(); j++) blob[i + 2 + j] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
    }
    for (auto * t : pool)
        for (size_t off = 0; off < ggml_nbytes(t); off += blob.size())
            ggml_backend_tensor_set(t, blob.data(), off, std::min(blob.size(), ggml_nbytes(t) - off));
    KvFlashFusedPagedK pk;
    pk.block_size = 16;
    pk.chunk_k2_slot.assign((size_t)C, -1);
    pk.chunk_blocks.resize((size_t)C * 4);
    for (int i = 0; i < C * 4; i++) pk.chunk_blocks[(size_t)i] = i;
    for (auto * t : pool) pk.pool.push_back((const uint8_t *)t->data);
    pk.pool_nb2 = pool[0]->nb[2];
    const size_t LH = (size_t)L * Hq;
    std::vector<int8_t> q8((size_t)nq * LH * D);
    std::vector<float> qd((size_t)nq * LH * nblk);
    std::vector<float> qsum((size_t)nq * LH * nblk, 0.0f);
    for (auto & v : q8) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto & v : qd) v = 0.01f;
    KvFlashFusedGeom g; g.L = L; g.HK = HK; g.Hq = Hq; g.D = D; g.ct = ct; g.C = C; g.nq = nq;
    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    std::vector<float> a((size_t)nq * C), b(a.size()), c2(a.size());
    KvFlashFusedTiming tm;
    std::string err;
    for (int rep = 0; rep < 3; rep++) {
        REQUIRE(kvflash_fused_run_paged(ws, g, pk, q8.data(), qd.data(), qsum.data(), (size_t)256 << 20, a.data(), b.data(), c2.data(), &tm, &err));
        std::fprintf(stderr, "bench C=%d: up %.1f kernel %.1f reduce %.1f down %.1f ms, tiles %d, partials %.0f MiB\n", C, tm.up_ms, tm.kernel_ms,
                     tm.reduce_ms, tm.down_ms, tm.tiles, tm.partial_bytes / 1048576.0);
    }
    kvflash_fused_ws_free(ws);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
}

// Upgrade A1: paged resident Q8_0 chunks (scattered 16-tok physical blocks) +
// on-GPU 2-bit K2 quantization & host K2 upload match reference numerics & needle recall.
TEST_CASE(KvflashFusedMassFixture, paged_resident_and_k2_archive_match_reference) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");

    FSynth s;
    const int L = 2, Hq = 24, HK = 4, D = 256, C = 24, ct = 64, bs = 16, bpc = ct / bs, nq = 6;
    s.build(GGML_TYPE_Q8_0, L, Hq, HK, D, C, ct, nq, 77);
    const int LH = L * Hq, nblk = D / 32;

    // Allocate a paged Q8_0 K pool holding all C * bpc physical blocks in shuffled order.
    const int total_phys = C * bpc + 7;
    ggml_init_params ip{ggml_tensor_overhead() * (size_t)(L + 4), nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> pool;
    for (int l = 0; l < L; ++l) {
        pool.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)total_phys * bs, HK));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    REQUIRE(buf != nullptr);

    std::vector<int32_t> chunk_blocks((size_t)C * bpc, -1);
    std::vector<int32_t> perm((size_t)total_phys);
    for (int i = 0; i < total_phys; ++i) perm[(size_t)i] = total_phys - 1 - i;
    const size_t blk_bytes = (size_t)bs * ggml_row_size(GGML_TYPE_Q8_0, D);
    for (int c = 0; c < C; ++c) {
        for (int b = 0; b < bpc; ++b) {
            const int32_t pb = perm[(size_t)c * bpc + (size_t)b];
            chunk_blocks[(size_t)c * bpc + (size_t)b] = pb;
            for (int l = 0; l < L; ++l) {
                for (int h = 0; h < HK; ++h) {
                    const uint8_t * seg = s.keys.seg(c, l, h) + (size_t)b * blk_bytes;
                    const size_t at = (size_t)h * pool[(size_t)l]->nb[2] + (size_t)pb * blk_bytes;
                    ggml_backend_tensor_set(pool[(size_t)l], seg, at, blk_bytes);
                }
            }
        }
    }

    std::vector<int8_t> q8((size_t)nq * LH * D);
    std::vector<float>  qd((size_t)nq * LH * nblk);
    std::vector<float>  qsum((size_t)nq * LH * nblk);
    for (int i = 0; i < nq; ++i) {
        for (int x = 0; x < LH; ++x) {
            const size_t row = (size_t)i * LH + (size_t)x;
            kvflash_quantize_q8_1_with_sum(
                s.q[(size_t)i].data() + (size_t)x * D, D,
                q8.data() + row * D, qd.data() + row * nblk, qsum.data() + row * nblk);
        }
    }

    // 1) All chunks resident paged Q8_0 -> must match kvflash_fused_partials_q8_ref to <= 1e-5.
    KvFlashFusedPagedK pk;
    for (int l = 0; l < L; ++l) pk.pool.push_back((const uint8_t *)pool[(size_t)l]->data);
    pk.pool_nb2 = pool[0]->nb[2];
    pk.block_size = bs;
    pk.chunk_k2_slot.assign((size_t)C, -1);
    pk.chunk_blocks = chunk_blocks;

    KvFlashFusedGeom g;
    g.L = L; g.HK = HK; g.Hq = Hq; g.D = D; g.ct = ct; g.C = C; g.nq = nq;
    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    std::vector<float> om((size_t)nq * C), ot((size_t)nq * C), ox((size_t)nq * C);
    std::string err;
    REQUIRE(kvflash_fused_run_paged(ws, g, pk, q8.data(), qd.data(), qsum.data(),
                                    (size_t)128 << 20, om.data(), ot.data(), ox.data(), nullptr, &err));

    KvFlashFusedPartials parts;
    REQUIRE(kvflash_fused_partials_q8_ref(s.keys, s.d, nq, q8.data(), qd.data(), parts));
    std::vector<std::vector<float>> ro; std::vector<KvFlashMassPlanes> rp;
    kvflash_fused_reduce_ref(parts, s.d, ro, rp);
    double worst = 0.0;
    for (int i = 0; i < nq; ++i) {
        for (int c = 0; c < C; ++c) {
            const size_t o = (size_t)i * C + (size_t)c;
            if (ro[(size_t)i][(size_t)c] > 1e-8) worst = std::max(worst, rel(ro[(size_t)i][(size_t)c], om[o]));
            if (rp[(size_t)i].top[(size_t)c] > 1e-8) worst = std::max(worst, rel(rp[(size_t)i].top[(size_t)c], ot[o]));
        }
    }
    std::fprintf(stderr, "paged resident Q8_0 vs ref worst %.3g\n", worst);
    CHECK(worst <= 1e-5);

    // 2) Quantize odd chunks on GPU via kvflash_k2_quantize_paged_q8 AND verify
    //    host-quantized K2 produces matching scores on the same chunks.
    const size_t k2_cbytes = kvflash_k2_chunk_bytes(L, HK, ct, D);
    REQUIRE(k2_cbytes == (size_t)L * HK * ct * nblk * 12);
    void * k2_dev = kvflash_k2_device_alloc((size_t)C * k2_cbytes, &err);
    REQUIRE(k2_dev != nullptr);

    std::vector<int32_t> ev_phys, ev_dst;
    for (int c = 1; c < C; c += 2) {
        for (int b = 0; b < bpc; ++b) ev_phys.push_back(chunk_blocks[(size_t)c * bpc + (size_t)b]);
        ev_dst.push_back(c);
        pk.chunk_k2_slot[(size_t)c] = c;
    }
    REQUIRE(kvflash_k2_quantize_paged_q8(ws, pk.pool, pk.pool_nb2, L, HK, D, ct, bs,
                                         ev_phys, ev_dst, k2_dev, &err));
    pk.k2_dev = k2_dev;

    std::vector<float> om_gpu((size_t)nq * C), ot_gpu((size_t)nq * C), ox_gpu((size_t)nq * C);
    REQUIRE(kvflash_fused_run_paged(ws, g, pk, q8.data(), qd.data(), qsum.data(),
                                    (size_t)128 << 20, om_gpu.data(), ot_gpu.data(), ox_gpu.data(), nullptr, &err));

    // Also upload host-quantized K2 for those exact same odd chunks and confirm parity.
    ggml_init_params k2_ip{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context * k2_ctx = ggml_init(k2_ip);
    ggml_tensor * tk2_host = ggml_new_tensor_1d(k2_ctx, GGML_TYPE_I8, (int64_t)((size_t)C * k2_cbytes));
    ggml_backend_buffer_t k2_buf = ggml_backend_alloc_ctx_tensors(k2_ctx, be);
    REQUIRE(k2_buf != nullptr);
    const size_t blks_per_plane = (size_t)ct * nblk;
    std::vector<KvFlashK2Block> host_k2((size_t)L * HK * blks_per_plane);
    for (int c = 1; c < C; c += 2) {
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < HK; ++h) {
                const uint8_t * seg = s.keys.seg(c, l, h);
                KvFlashK2Block * dst = host_k2.data() + ((size_t)l * HK + (size_t)h) * blks_per_plane;
                for (size_t b = 0; b < blks_per_plane; ++b) {
                    kvflash_k2_quantize_q8_block_host(seg + b * 34, dst[b]);
                }
            }
        }
        REQUIRE(kvflash_k2_upload_chunk(tk2_host, (size_t)c * k2_cbytes, host_k2.data(), k2_cbytes));
    }
    pk.k2_dev = tk2_host->data;
    std::vector<float> om_hst((size_t)nq * C), ot_hst((size_t)nq * C), ox_hst((size_t)nq * C);
    REQUIRE(kvflash_fused_run_paged(ws, g, pk, q8.data(), qd.data(), qsum.data(),
                                    (size_t)128 << 20, om_hst.data(), ot_hst.data(), ox_hst.data(), nullptr, &err));

    double gpu_vs_host = 0.0;
    for (size_t i = 0; i < ot_gpu.size(); ++i) {
        if (ot_gpu[i] > 1e-6f) gpu_vs_host = std::max(gpu_vs_host, rel(ot_gpu[i], ot_hst[i]));
    }
    std::fprintf(stderr, "K2 GPU-quant vs host-quant worst rel diff %.3g\n", gpu_vs_host);
    CHECK(gpu_vs_host <= 1e-2);

    // 3) Overflow streaming across multi-tile queries: move 8 odd chunks to
    //    overflow_chunks using only 2 disjoint scratch slots (0, 2) and force
    //    tiles >= 2; must match GPU-quantized full archive (ot_gpu/om_gpu)
    //    bit-for-bit (<= 1e-6) without CPU-vs-GPU sqrtf rounding drift.
    std::vector<std::vector<uint8_t>> packed_host_q8;
    KvFlashFusedPagedK pk_ov = pk;
    pk_ov.k2_dev = k2_dev;
    pk_ov.k2_dev_mut = k2_dev;
    pk_ov.overflow_scratch_slots = {0, 2};
    const size_t q8_plane_bytes = blks_per_plane * 34;
    for (int c = 7; c < C; c += 2) {
        std::vector<uint8_t> buf_c((size_t)L * HK * q8_plane_bytes);
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < HK; ++h) {
                std::memcpy(buf_c.data() + ((size_t)l * HK + (size_t)h) * q8_plane_bytes,
                            s.keys.seg(c, l, h), q8_plane_bytes);
            }
        }
        packed_host_q8.push_back(std::move(buf_c));
        pk_ov.chunk_k2_slot[(size_t)c] = -2;
        pk_ov.overflow_chunks.push_back(c);
    }
    for (const auto & bc : packed_host_q8) pk_ov.overflow_host_q8.push_back(bc.data());

    std::vector<float> om_ov((size_t)nq * C), ot_ov((size_t)nq * C), ox_ov((size_t)nq * C);
    KvFlashFusedTiming tm_ov;
    // Small partial budget forces >= 3 query tiles to prove cached slots are never clobbered.
    const size_t small_partials = (size_t)LH * C * 2 * sizeof(float) * 2;
    REQUIRE(kvflash_fused_run_paged(ws, g, pk_ov, q8.data(), qd.data(), qsum.data(),
                                    small_partials, om_ov.data(), ot_ov.data(), ox_ov.data(), &tm_ov, &err));
    CHECK(tm_ov.tiles >= 3);
    double ov_diff = 0.0;
    for (size_t i = 0; i < ot_gpu.size(); ++i) {
        if (ot_gpu[i] > 1e-8f) ov_diff = std::max(ov_diff, rel(ot_gpu[i], ot_ov[i]));
        if (om_gpu[i] > 1e-8f) ov_diff = std::max(ov_diff, rel(om_gpu[i], om_ov[i]));
    }
    std::fprintf(stderr, "K2 overflow streaming (%d tiles) vs full archive worst %.3g\n", tm_ov.tiles, ov_diff);
    CHECK(ov_diff <= 1e-6);

    ggml_backend_buffer_free(k2_buf);
    ggml_free(k2_ctx);
    kvflash_k2_device_free(k2_dev);
    kvflash_fused_ws_free(ws);
    ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
}

// Regression test: mantissa-carry FP16 rounding matches IEEE RNE /
// CUDA __float2half byte-for-byte on host and device K2 quantizers.
TEST_CASE(KvflashFusedMassFixture, fp32_to_fp16_mantissa_carry_and_host_device_byte_parity) {
    // Exact Q8_0 vector: scale = 0.01580810546875, 16x126 + 16x127 -> mean = 1.999725341796875
    // Must round-to-nearest-even to 0x4000 (2.0), NOT 0x3C00 (1.0).
    CHECK(kvflash_fp32_to_fp16(1.999725341796875f) == 0x4000u);
    CHECK(kvflash_fp32_to_fp16(-1.999725341796875f) == 0xC000u);
    CHECK(kvflash_fp32_to_fp16(0.0f) == 0x0000u);
    CHECK(kvflash_fp32_to_fp16(65504.0f) == 0x7BFFu);

    uint8_t q8_blk[34];
    const uint16_t d_h = kvflash_fp32_to_fp16(0.01580810546875f);
    std::memcpy(q8_blk, &d_h, 2);
    for (int j = 0; j < 16; ++j) q8_blk[2 + j] = (uint8_t)(int8_t)126;
    for (int j = 16; j < 32; ++j) q8_blk[2 + j] = (uint8_t)(int8_t)127;

    KvFlashK2Block hk2{};
    kvflash_k2_quantize_q8_block_host(q8_blk, hk2);
    CHECK(hk2.m_f16 == 0x4000u);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");
    const int L = 1, HK = 1, D = 32, ct = 16, bs = 16;
    ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, ct, HK);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    REQUIRE(buf != nullptr);
    std::vector<uint8_t> chunk_bytes((size_t)ct * 34);
    for (int t = 0; t < ct; ++t) std::memcpy(chunk_bytes.data() + (size_t)t * 34, q8_blk, 34);
    ggml_backend_tensor_set(tk, chunk_bytes.data(), 0, chunk_bytes.size());

    std::string err;
    void * k2_dev = kvflash_k2_device_alloc(kvflash_k2_chunk_bytes(L, HK, ct, D), &err);
    REQUIRE(k2_dev != nullptr);
    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    std::vector<const uint8_t *> pk = {(const uint8_t *)tk->data};
    REQUIRE(kvflash_k2_quantize_paged_q8(
        ws, pk, tk->nb[2], L, HK, D, ct, bs, {0}, {0}, k2_dev, &err));

    std::vector<KvFlashK2Block> dk2((size_t)ct);
    ggml_tensor tk2_alias = *tk;
    tk2_alias.data = k2_dev;
    tk2_alias.nb[0] = 1;
    ggml_backend_tensor_get(&tk2_alias, dk2.data(), 0, dk2.size() * sizeof(KvFlashK2Block));

    CHECK(std::memcmp(&dk2[0], &hk2, sizeof(KvFlashK2Block)) == 0);

    kvflash_fused_ws_free(ws);
    kvflash_k2_device_free(k2_dev);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}
#endif
