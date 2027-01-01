// DS4.1 routed-expert MUL_MAT_ID width invariance: does a T-token batch (DSpark verify, each token with its own 6
// experts) produce bit-identical outputs to the same tokens run one at a time (single-token decode)? The qwen4exp
// expert shapes (Q5_1 down K=640, Q4_K gate/up K=2560: the short rows RDNA4 runs on the MoE kernel) are checked too.
//
// DSpark verification is documented as bit-identical to plain decode because its products are batch-invariant
// (ggml_backend_cuda_set_mmvq_batch_invariant). The mmvq width-invariant launch excludes MUL_MAT_ID (has_ids), and
// format-specific decode kernels may only apply at one token, so this checks the routed-expert products directly,
// per expert format and DS4.1 surface, with the invariance switch off and on. Weights are random blocks with sane
// scales (every IQ2_XXS / IQ3_XXS bit pattern is a valid encoding).
//
// The grouped modes are the shared expert product of overlapping owners (moe_overlap_expert_product): the batch is
// marked with ggml_backend_cuda_mul_mat_id_grouped and run batch-invariant, with some routes masked (-1) as an owner
// that does not hold them sees them, once with distinct experts per token and once with tokens that share most of
// their experts (the case where the grouped kernel's sorted pairs differ from the MoE kernel's). Each token must still
// be bit-identical to its product alone. Every format runs them (a declined request computes as unmarked); ROCmFP2,
// the format the request serves, must take the grouped kernel on RDNA3 and RDNA4 (grouped_launches > 0).
//
//   test_ds41_mmid_width_invariance [tokens=3] [experts=64]
//
// Prints one JSON line per (device, type, surface, invariant mode); exits 1 when any batch differs.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime_api.h>
#endif

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Case { ggml_type type; const char * surface; int k, n, used = 6; };

static void fill_blocks(std::vector<uint8_t> & w, ggml_type type, size_t n_blocks, std::mt19937 & rng) {
    const size_t bs = ggml_type_size(type);
    // ue4m3 scales (ROCmFP2), or two fp16 scales per block (Q5_1, Q4_K) that random bytes would turn into
    // infinities: tile quantized random blocks
    if (type == GGML_TYPE_Q2_0_ROCMFP2 || type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q4_K) {
        constexpr size_t pool = 4096;
        std::normal_distribution<float> gauss(0.0f, 0.02f);
        std::vector<float> f(pool * size_t(ggml_blck_size(type)));
        for (auto & v : f) v = gauss(rng);
        std::vector<uint8_t> q(pool * bs);
        ggml_get_type_traits(type)->from_float_ref(f.data(), q.data(), int64_t(f.size()));
        for (size_t i = 0; i < n_blocks; ++i) std::memcpy(w.data() + i * bs, q.data() + (rng() % pool) * bs, bs);
        return;
    }
    std::uniform_real_distribution<float> dscale(0.005f, 0.02f);
    for (auto & b : w) b = uint8_t(rng());
    for (size_t i = 0; i < n_blocks; ++i) {
        uint8_t * blk = w.data() + i * bs;
        const ggml_fp16_t d = ggml_fp32_to_fp16(dscale(rng)), m = ggml_fp32_to_fp16(dscale(rng));
        switch (type) {
            case GGML_TYPE_Q2_K:                                   // scales[16] qs[64] d dmin
                std::memcpy(blk + bs - 4, &d, 2); std::memcpy(blk + bs - 2, &m, 2); break;
            case GGML_TYPE_MXFP4:                                  // e8m0 then 16 bytes of E2M1 pairs
                blk[0] = uint8_t(118 + rng() % 10); break;
            default:                                               // IQ2_XXS, IQ3_XXS, Q8_0: fp16 d first
                std::memcpy(blk, &d, 2); break;
        }
    }
}

// The grouped request: none, distinct experts per token, or tokens that share five of their six experts.
enum class Grouped { no, distinct, shared };

static const char * grouped_name(Grouped grouped) {
    switch (grouped) {
        case Grouped::no:       return "no";
        case Grouped::distinct: return "distinct";
        case Grouped::shared:   return "shared";
    }
    return "?";
}

// RDNA3 / RDNA4, where the grouped request serves ROCmFP2 experts (mmvq.cu, mmid_grouped_requested).
static bool rdna3_or_rdna4(int device) {
#if defined(GGML_USE_HIP)
    hipDeviceProp_t props{};
    return hipGetDeviceProperties(&props, device) == hipSuccess &&
           (std::strncmp(props.gcnArchName, "gfx11", 5) == 0 || std::strncmp(props.gcnArchName, "gfx12", 5) == 0);
#else
    (void) device;
    return false;
#endif
}

struct CachedWeights {
    std::vector<uint8_t> w;
    std::vector<uint8_t> w2;
    std::mt19937 post_rng;
};

struct CachedDenseWeights {
    std::vector<uint8_t> wq;
    std::mt19937 post_rng;
    std::normal_distribution<float> post_gauss;
};

// masked: every other route is -1, as in a split step where the other device owns those picks (only live routes are
// compared). glu: gate and up products with SwiGLU, the pair the backend fuses into one expert kernel. grouped: the
// batch's products are marked with ggml_backend_cuda_mul_mat_id_grouped, with every third route masked.
static bool check(ggml_backend_t backend, int device, const Case & c, int tokens, int experts, bool invariant,
                  bool masked = false, bool glu = false, Grouped grouped = Grouped::no,
                  const CachedWeights * pre = nullptr) {
    const int used = c.used;
    const size_t row = ggml_row_size(c.type, c.k);
    std::mt19937 rng(20260930u + unsigned(c.type) * 7919u + unsigned(c.k));
    std::vector<uint8_t> owned_w, owned_w2;
    if (pre) {
        rng = pre->post_rng;
    } else {
        owned_w.resize(row * size_t(c.n) * experts);
        fill_blocks(owned_w, c.type, owned_w.size() / ggml_type_size(c.type), rng);
        if (glu) {
            owned_w2.resize(row * size_t(c.n) * experts);
            fill_blocks(owned_w2, c.type, owned_w2.size() / ggml_type_size(c.type), rng);
        }
    }
    const std::vector<uint8_t> & w = pre ? pre->w : owned_w;
    const std::vector<uint8_t> & w2 = glu ? (pre ? pre->w2 : owned_w2) : owned_w2;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x(size_t(c.k) * tokens);
    for (auto & v : x) v = gauss(rng);
    std::vector<int32_t> ids(size_t(used) * tokens);
    for (int t = 0; t < tokens; ++t)                               // distinct and partly shared experts across tokens
        for (int j = 0; j < used; ++j) ids[size_t(t) * used + j] = masked && (j + t) % 2 ? -1 : (t * 3 + j * 5) % experts;
    if (grouped == Grouped::shared)                                // tokens of one parity share all experts but their last
        for (int t = 0; t < tokens; ++t)
            for (int j = 0; j < used; ++j) ids[size_t(t) * used + j] = (j < used - 1 ? j * 5 + (t & 1) * 3 : 25 + 2 * t) % experts;
    if (grouped != Grouped::no)                                    // the routes another owner holds
        for (int t = 0; t < tokens; ++t)
            for (int j = 0; j < used; ++j)
                if ((t + j) % 3 == 2) ids[size_t(t) * used + j] = -1;

    ggml_init_params params{};
    params.mem_size = size_t(8 * tokens + 16) * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(8 * tokens + 16, false);
    params.no_alloc = true;
    auto ctx = ggml_init(params);
    auto a = ggml_new_tensor_3d(ctx, c.type, c.k, c.n, experts);
    auto a2 = glu ? ggml_new_tensor_3d(ctx, c.type, c.k, c.n, experts) : nullptr;
    auto product = [&](ggml_tensor * b, ggml_tensor * id, bool mark = false) {
        auto mm = [&](ggml_tensor * w) {
            ggml_tensor * y = ggml_mul_mat_id(ctx, w, b, id);
            if (mark) ggml_backend_cuda_mul_mat_id_grouped(y);
            return y;
        };
        return glu ? ggml_swiglu_split(ctx, mm(a2), mm(a)) : mm(a);
    };
    // decode: one MUL_MAT_ID per token
    std::vector<ggml_tensor *> xs, is, ys;
    auto g1 = ggml_new_graph_custom(ctx, 8 * tokens + 16, false);
    for (int t = 0; t < tokens; ++t) {
        auto b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, 1, 1);
        auto id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, 1);
        auto y = product(b, id);
        xs.push_back(b); is.push_back(id); ys.push_back(y);
        ggml_build_forward_expand(g1, y);
    }
    // verify: one MUL_MAT_ID over all tokens
    auto bb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, 1, tokens);
    auto ib = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
    auto yb = product(bb, ib, grouped != Grouped::no);
    auto g2 = ggml_new_graph_custom(ctx, 8 * tokens + 16, false);
    ggml_build_forward_expand(g2, yb);
    if (!ggml_backend_supports_op(backend, yb) || !ggml_backend_supports_op(backend, ys[0])) {
        std::printf("{\"device\":%d,\"type\":\"%s\",\"surface\":\"%s\",\"error\":\"unsupported\"}\n", device,
                    ggml_type_name(c.type), c.surface);
        ggml_free(ctx);
        return true;
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(a, w.data(), 0, w.size());
    if (glu) ggml_backend_tensor_set(a2, w2.data(), 0, w2.size());
    for (int t = 0; t < tokens; ++t) {
        ggml_backend_tensor_set(xs[t], x.data() + size_t(t) * c.k, 0, size_t(c.k) * sizeof(float));
        ggml_backend_tensor_set(is[t], ids.data() + size_t(t) * used, 0, size_t(used) * sizeof(int32_t));
    }
    ggml_backend_tensor_set(bb, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(ib, ids.data(), 0, ids.size() * sizeof(int32_t));

    const bool previous = ggml_backend_cuda_set_mmvq_batch_invariant(invariant);
    bool ok = ggml_backend_graph_compute(backend, g1) == GGML_STATUS_SUCCESS;
    const size_t grouped_before = ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count();
    ok = ok && ggml_backend_graph_compute(backend, g2) == GGML_STATUS_SUCCESS;
    ggml_backend_synchronize(backend);
    const size_t grouped_launches = ggml_backend_cuda_get_mmvq_mmid_grouped_launch_count() - grouped_before;
    ggml_backend_cuda_set_mmvq_batch_invariant(previous);

    const size_t per_token = size_t(c.n) * used;
    std::vector<float> single(per_token), batch(per_token * tokens);
    ggml_backend_tensor_get(yb, batch.data(), 0, batch.size() * sizeof(float));
    int diff_tokens = 0;
    size_t diff_values = 0;
    double max_abs = 0.0;
    for (int t = 0; t < tokens && ok; ++t) {
        ggml_backend_tensor_get(ys[t], single.data(), 0, per_token * sizeof(float));
        const float * bt = batch.data() + size_t(t) * per_token;
        if (masked || grouped != Grouped::no)   // a masked route's row is not part of the result
            for (int j = 0; j < used; ++j)
                if (ids[size_t(t) * used + j] < 0) {
                    std::memset(single.data() + size_t(j) * c.n, 0, size_t(c.n) * sizeof(float));
                    std::memset(const_cast<float *>(bt) + size_t(j) * c.n, 0, size_t(c.n) * sizeof(float));
                }
        if (std::memcmp(single.data(), bt, per_token * sizeof(float)) != 0) {
            ++diff_tokens;
            for (size_t i = 0; i < per_token; ++i)
                if (std::memcmp(&single[i], &bt[i], sizeof(float)) != 0) {
                    ++diff_values;
                    const double d = std::abs(double(single[i]) - double(bt[i]));
                    if (d > max_abs) max_abs = d;
                }
        }
    }
    std::printf("{\"device\":%d,\"name\":\"%s\",\"type\":\"%s\",\"surface\":\"%s\",\"k\":%d,\"n\":%d,\"tokens\":%d,"
                "\"batch_invariant\":%s,\"masked\":%s,\"glu\":%s,\"grouped\":\"%s\",\"grouped_launches\":%zu,\"identical\":%s,\"diff_tokens\":%d,\"diff_values\":%zu,\"max_abs\":%.3g,\"ok\":%s}\n",
                device, ggml_backend_name(backend), ggml_type_name(c.type), c.surface, c.k, c.n, tokens,
                invariant ? "true" : "false", masked ? "true" : "false", glu ? "true" : "false", grouped_name(grouped), grouped_launches,
                diff_tokens == 0 ? "true" : "false", diff_tokens, diff_values, max_abs, ok ? "true" : "false");
    std::fflush(stdout);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    if (grouped != Grouped::no && c.type == GGML_TYPE_Q2_0_ROCMFP2 && tokens >= 2 && rdna3_or_rdna4(device) && grouped_launches == 0) {
        std::printf("FAIL: device %d %s %s: the grouped request did not take the grouped kernel\n", device,
                    ggml_type_name(c.type), c.surface);
        return false;
    }
    return ok && diff_tokens == 0;
}

// Dense products the verify batch runs q-wide (GGML_OP_MUL_MAT): T-column batch vs T single columns.
static bool check_dense(ggml_backend_t backend, int device, ggml_type type, const char * name, int k, int n, int tokens,
                        bool invariant, const CachedDenseWeights * pre = nullptr) {
    std::mt19937 rng(777u + unsigned(type) * 31u + unsigned(k));
    std::vector<uint8_t> owned_wq;
    std::normal_distribution<float> gauss(0.0f, 0.02f);
    if (pre) {
        rng = pre->post_rng;
        gauss = pre->post_gauss;
    } else {
        std::vector<float> wf(size_t(k) * n);
        for (auto & v : wf) v = gauss(rng);
        owned_wq.resize(ggml_row_size(type, k) * n);
        if (type == GGML_TYPE_F32) std::memcpy(owned_wq.data(), wf.data(), owned_wq.size());
        else ggml_quantize_chunk(type, wf.data(), owned_wq.data(), 0, n, k, nullptr);
    }
    const std::vector<uint8_t> & wq = pre ? pre->wq : owned_wq;
    std::vector<float> x(size_t(k) * tokens);
    for (auto & v : x) v = gauss(rng) * 50.0f;
    ggml_init_params params{};
    params.mem_size = size_t(4 * tokens + 8) * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(4 * tokens + 8, false);
    params.no_alloc = true;
    auto ctx = ggml_init(params);
    auto a = ggml_new_tensor_2d(ctx, type, k, n);
    std::vector<ggml_tensor *> xs, ys;
    auto g1 = ggml_new_graph_custom(ctx, 4 * tokens + 8, false);
    for (int t = 0; t < tokens; ++t) {
        auto b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        auto y = ggml_mul_mat(ctx, a, b);
        xs.push_back(b); ys.push_back(y); ggml_build_forward_expand(g1, y);
    }
    auto bb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    auto yb = ggml_mul_mat(ctx, a, bb);
    auto g2 = ggml_new_graph_custom(ctx, 4 * tokens + 8, false);
    ggml_build_forward_expand(g2, yb);
    if (!ggml_backend_supports_op(backend, yb)) { ggml_free(ctx); return true; }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    for (int t = 0; t < tokens; ++t) ggml_backend_tensor_set(xs[t], x.data() + size_t(t) * k, 0, size_t(k) * sizeof(float));
    ggml_backend_tensor_set(bb, x.data(), 0, x.size() * sizeof(float));
    const bool previous = ggml_backend_cuda_set_mmvq_batch_invariant(invariant);
    bool ok = ggml_backend_graph_compute(backend, g1) == GGML_STATUS_SUCCESS &&
              ggml_backend_graph_compute(backend, g2) == GGML_STATUS_SUCCESS;
    ggml_backend_synchronize(backend);
    ggml_backend_cuda_set_mmvq_batch_invariant(previous);
    std::vector<float> single(n), batch(size_t(n) * tokens);
    ggml_backend_tensor_get(yb, batch.data(), 0, batch.size() * sizeof(float));
    int diff_tokens = 0; size_t diff_values = 0; double max_abs = 0.0;
    for (int t = 0; t < tokens && ok; ++t) {
        ggml_backend_tensor_get(ys[t], single.data(), 0, size_t(n) * sizeof(float));
        const float * bt = batch.data() + size_t(t) * n;
        if (std::memcmp(single.data(), bt, size_t(n) * sizeof(float)) != 0) {
            ++diff_tokens;
            for (int i = 0; i < n; ++i) if (std::memcmp(&single[i], &bt[i], 4) != 0) { ++diff_values; max_abs = std::max(max_abs, std::abs(double(single[i]) - double(bt[i]))); }
        }
    }
    std::printf("{\"device\":%d,\"op\":\"mul_mat\",\"type\":\"%s\",\"surface\":\"%s\",\"k\":%d,\"n\":%d,\"tokens\":%d,\"batch_invariant\":%s,"
                "\"identical\":%s,\"diff_tokens\":%d,\"diff_values\":%zu,\"max_abs\":%.3g,\"ok\":%s}\n",
                device, ggml_type_name(type), name, k, n, tokens, invariant ? "true" : "false", diff_tokens == 0 ? "true" : "false",
                diff_tokens, diff_values, max_abs, ok ? "true" : "false");
    std::fflush(stdout);
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok && diff_tokens == 0;
}

int main(int argc, char ** argv) {
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 3, experts = argc > 2 ? std::atoi(argv[2]) : 64;
    // Dense products wider than eight columns stay batch-invariant only under a raised ceiling.
    if (tokens > 8 && tokens <= 16) ggml_backend_cuda_set_mmvq_invariant_max_ncols(tokens);
    // The contract covers the routed-expert formats DS4.1 plans use. Q8_0 routed experts take another
    // dispatch and are known to differ on CUDA; they are run as a diagnostic, not as part of the exit status.
    struct T { ggml_type type; bool contract; } types[] = {
        {GGML_TYPE_IQ2_XXS, true}, {GGML_TYPE_IQ2_XS, true}, {GGML_TYPE_IQ3_XXS, true},
        {GGML_TYPE_Q2_K, true}, {GGML_TYPE_MXFP4, true}, {GGML_TYPE_Q2_0_ROCMFP2, true}, {GGML_TYPE_Q8_0, false},
    };
    bool all = true;
    for (int dv = 0; dv < ggml_backend_cuda_get_device_count(); ++dv) {
        auto backend = ggml_backend_cuda_init(dv);
        if (!backend) return 2;
        for (const T & t : types) {
            const Case cases[] = {{t.type, "down", 2304, 5120}, {t.type, "gate_up", 5120, 2304}};
            // inv=false is the diagnostic (the multi-token kernels may differ); only the
            // batch-invariant and grouped modes of the contract formats decide the exit status.
            for (const auto & c : cases) {
                std::mt19937 wrng(20260930u + unsigned(c.type) * 7919u + unsigned(c.k));
                CachedWeights cached;
                cached.w.resize(ggml_row_size(c.type, c.k) * size_t(c.n) * experts);
                fill_blocks(cached.w, c.type, cached.w.size() / ggml_type_size(c.type), wrng);
                cached.post_rng = wrng;
                for (bool inv : {false, true}) {
                    const bool ok = check(backend, dv, c, tokens, experts, inv, false, false, Grouped::no, &cached);
                    if (inv && t.contract) all = ok && all;
                }
                for (Grouped g : {Grouped::distinct, Grouped::shared}) {
                    const bool ok = check(backend, dv, c, tokens, experts, true, false, false, g, &cached);
                    if (t.contract) all = ok && all;
                }
            }
        }
        // qwen4exp routed experts (n_embd 2560, expert FFN 640). IQ3_S is the format the
        // Qwen3.8-Flash-Next GSQ release keeps its gate/up experts in, so its routed products are part of the
        // contract: 110-byte blocks, so MMVQ reads four IQ3_S blocks per warp (mmvq.cu).
        const Case qwen4exp[] = {{GGML_TYPE_Q5_1, "qwen4exp_down", 640, 2560},
                                 {GGML_TYPE_Q4_K, "qwen4exp_gate_up", 2560, 640},
                                 {GGML_TYPE_IQ3_S, "qwen4exp_gate_up", 2560, 640}};
        for (const auto & c : qwen4exp) {
            std::mt19937 wrng(20260930u + unsigned(c.type) * 7919u + unsigned(c.k));
            CachedWeights cached;
            cached.w.resize(ggml_row_size(c.type, c.k) * size_t(c.n) * experts);
            fill_blocks(cached.w, c.type, cached.w.size() / ggml_type_size(c.type), wrng);
            cached.post_rng = wrng;
            for (bool inv : {false, true}) {
                const bool ok = check(backend, dv, c, tokens, experts, inv, false, false, Grouped::no, &cached);
                if (inv) all = ok && all;
            }
            for (Grouped g : {Grouped::distinct, Grouped::shared})
                all = check(backend, dv, c, tokens, experts, true, false, false, g, &cached) && all;
        }
        // The split step's expert products (Qwen3.8-Flash on the Strix Halo, 10 routes a token): every verify width,
        // half the routes masked to the other device, gate/up fused with SwiGLU and the Q5_1 / Q8_0 down products.
        const Case qwen4exp_split[] = {{GGML_TYPE_Q4_K, "qwen4exp_gate_up", 2560, 640, 10},
                                       {GGML_TYPE_IQ3_S, "qwen4exp_gate_up", 2560, 640, 10},
                                       {GGML_TYPE_Q5_1, "qwen4exp_down", 640, 2560, 10},
                                       {GGML_TYPE_Q8_0, "qwen4exp_down_q8", 640, 2560, 10}};
        for (const auto & c : qwen4exp_split) {
            const bool glu = c.type == GGML_TYPE_Q4_K || c.type == GGML_TYPE_IQ3_S;
            std::mt19937 wrng(20260930u + unsigned(c.type) * 7919u + unsigned(c.k));
            CachedWeights cached;
            cached.w.resize(ggml_row_size(c.type, c.k) * size_t(c.n) * experts);
            fill_blocks(cached.w, c.type, cached.w.size() / ggml_type_size(c.type), wrng);
            if (glu) {
                cached.w2.resize(cached.w.size());
                fill_blocks(cached.w2, c.type, cached.w2.size() / ggml_type_size(c.type), wrng);
            }
            cached.post_rng = wrng;
            for (int w_tok = 2; w_tok <= tokens; ++w_tok)
                for (bool masked : {false, true})
                    all = check(backend, dv, c, w_tok, experts, true, masked, glu, Grouped::no, &cached) && all;
        }
        // dense verify-batch products of DS4.1: BF16 output head, F16 indexer/compressor, F32 router, MXFP8 attention
        struct D { ggml_type t; const char * name; int k, n; } dense[] = {
            {GGML_TYPE_BF16, "output_head", 5120, 129280}, {GGML_TYPE_F16, "indexer_k", 5120, 2048},
            {GGML_TYPE_F16, "compressor_kv", 5120, 1024}, {GGML_TYPE_F32, "router", 5120, 384},
            {GGML_TYPE_MXFP8, "attn_q_b", 1280, 32768}, {GGML_TYPE_Q8_0, "q8_dense", 5120, 2304},
        };
        for (const auto & d : dense) {
            std::mt19937 wrng(777u + unsigned(d.t) * 31u + unsigned(d.k));
            std::normal_distribution<float> gauss(0.0f, 0.02f);
            std::vector<float> wf(size_t(d.k) * d.n);
            for (auto & v : wf) v = gauss(wrng);
            CachedDenseWeights cached;
            cached.wq.resize(ggml_row_size(d.t, d.k) * d.n);
            if (d.t == GGML_TYPE_F32) std::memcpy(cached.wq.data(), wf.data(), cached.wq.size());
            else ggml_quantize_chunk(d.t, wf.data(), cached.wq.data(), 0, d.n, d.k, nullptr);
            cached.post_rng = wrng;
            cached.post_gauss = gauss;
            for (bool inv : {false, true}) {
                const bool ok = check_dense(backend, dv, d.t, d.name, d.k, d.n, tokens, inv, &cached);
                if (inv) all = ok && all;
            }
        }
        ggml_backend_free(backend);
        if (argc > 3) break;                                       // first device only
    }
    return all ? 0 : 1;
}
