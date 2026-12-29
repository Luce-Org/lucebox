// Qwen4Exp forward graph — see qwen4exp_graph.h.
// embed -> hc_init -> per-layer ([PLE], hc_mix(attn) -> linear|QSA -> hc_combine,
// hc_mix(ffn) -> MoE -> hc_combine) -> hc_mix(output) -> lm_head. Single sequence.

#include "qwen4exp_graph.h"
#include "qwen4exp_chunk.h"
#include "qwen4exp_recall.h"

#include "common/cuda_graph_overrides.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <vector>

namespace luce::common {
namespace {

// Node budget of one forward graph: its metadata context, its graph and a split scheduler's hash set.
constexpr int kQwen4ExpGraphNodes = 200000;

size_t ring_align_up(size_t value) {
    const size_t remainder = value % 256;
    return remainder == 0 ? value : value + 256 - remainder;
}

static void graph_memory(ggml_backend_t backend, ggml_context * ctx, ggml_cgraph * gf,
                         bool gfx1151, Qwen4ExpGraphMemory & memory) {
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_reserve_n_size(alloc, gf, nullptr, nullptr, &memory.graph);
    ggml_gallocr_free(alloc);
    memory.metadata = ggml_get_mem_size(ctx);
    size_t activation = 0, largest = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const auto * node = ggml_graph_node(gf, i);
        largest = std::max(largest, ggml_nbytes(node));
        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            activation = std::max(activation, (size_t) ggml_nelements(node->src[1]));
        }
    }
    // MMB retains four BF16, four F16 and four producer buffers. Account
    // for those plus one Q8 activation and two largest-node scratch buffers
    // (conversion/attention and a retired pool allocation during growth).
    memory.scratch = gfx1151 ? (4 + 4 + 4) * 2 * activation + activation + 2 * largest : 2 * largest;
}

// Grow-only: slots keep their addresses across forwards, so captured CUDA graphs stay valid.
bool qwen4exp_input_ring_reserve(Qwen4ExpInputRing & ring,
                                 ggml_backend_buffer_type_t host_buft,
                                 size_t embd_bytes, size_t pos_bytes,
                                 size_t ple_bytes, size_t mask_bytes) {
    if (ring.buf != nullptr &&
        embd_bytes <= ring.embd_cap && pos_bytes <= ring.pos_cap &&
        ple_bytes <= ring.ple_cap && mask_bytes <= ring.mask_cap) {
        return true;
    }

    ring.embd_cap = std::max(ring.embd_cap, ring_align_up(embd_bytes));
    ring.pos_cap  = std::max(ring.pos_cap,  ring_align_up(pos_bytes));
    ring.ple_cap  = std::max(ring.ple_cap,  ring_align_up(ple_bytes));
    ring.mask_cap = std::max(ring.mask_cap, ring_align_up(mask_bytes));
    ring.embd_off = 0;
    ring.pos_off  = ring.embd_off + ring.embd_cap;
    ring.ple_off  = ring.pos_off + ring.pos_cap;
    ring.mask_off = ring.ple_off + ring.ple_cap;
    ring.slot_bytes = ring.mask_off + ring.mask_cap;

    ggml_backend_buffer_t buf =
        ggml_backend_buft_alloc_buffer(host_buft, 2 * ring.slot_bytes);
    if (buf == nullptr || ggml_backend_buffer_get_base(buf) == nullptr) {
        if (buf != nullptr) ggml_backend_buffer_free(buf);
        if (ring.buf != nullptr) ggml_backend_buffer_free(ring.buf);
        ring.buf = nullptr;
        ring.base = nullptr;
        ring.enabled = false;
        std::fprintf(stderr,
            "[qwen4exp] pinned input ring allocation failed (%zu bytes); "
            "falling back to staged graph inputs\n",
            2 * ring.slot_bytes);
        return false;
    }
    if (ring.buf != nullptr) ggml_backend_buffer_free(ring.buf);
    ring.buf = buf;
    ring.base = static_cast<char *>(ggml_backend_buffer_get_base(buf));
    return true;
}

ggml_tensor * mm(ggml_context * c, ggml_tensor * w, ggml_tensor * x, float s = 1.0f) {
    ggml_tensor * y = ggml_mul_mat(c, w, x);
    return s == 1.0f ? y : ggml_scale(c, y, s);
}

static ggml_tensor * mm(ggml_context * c, const LoraWeights * lora, ggml_tensor * w, ggml_tensor * x, float s = 1.0f) {
    ggml_tensor * y = lora_mul_mat(c, lora, w, x);
    return s == 1.0f ? y : ggml_scale(c, y, s);
}

static size_t qwen4exp_graph_nodes(const Qwen4ExpWeights & w) {
    // Multiply LoRA nodes by 12 to cover multi-stream prefill, batched slot groups,
    // and MTP prefill chunk slices inside a single graph.
    return (size_t) kQwen4ExpGraphNodes +
           (size_t) lora_extra_graph_nodes(w.lora.get()) * 12;
}

static size_t qwen4exp_mtp_graph_nodes(const Qwen4ExpWeights & w) {
    return 8192 + (size_t) lora_extra_graph_nodes(w.lora.get());
}

// One op: the hc-combine-norm matcher requires GGML_OP_REPEAT, not a concat chain.
ggml_tensor * repeat_dim1(ggml_context * c, ggml_tensor * x, int64_t hc) {
    return ggml_repeat_4d(c, x, x->ne[0], hc, x->ne[2], x->ne[3]);
}

// Shared by the standalone draft/oracle and the device-only prefill slices.
static ggml_tensor * mtp_input(ggml_context * ctx, const Qwen4ExpWeights & w,
                               ggml_tensor * inp_emb, ggml_tensor * inp_h) {
    const int64_t H = w.n_embd, hc = w.n_hc, T = inp_emb->ne[1];
    // nextn front: stream s of the new residual is eh_proj [enorm(e) ; hnorm(h)_s]; hnorm spans all HC streams.
    ggml_tensor * e = ggml_mul(ctx, ggml_rms_norm(ctx, inp_emb, w.rms_eps), w.mtp_enorm);
    ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, inp_h, w.rms_eps), w.mtp_hnorm);
    ggml_tensor * x = ggml_concat(ctx, repeat_dim1(ctx, ggml_reshape_3d(ctx, e, H, 1, T), hc),
                                  ggml_reshape_3d(ctx, h, H, hc, T), 0);                        // [2H, hc, T]
    return ggml_reshape_3d(ctx, mm(ctx, w.lora.get(), w.mtp_eh_proj, ggml_reshape_2d(ctx, x, 2 * H, hc * T)), H, hc, T);
}

// ── Hyper-connections ───────────────────────────────────────────────────

static ggml_tensor * hc_mix_body(ggml_context * c, ggml_cgraph * gf, ggml_tensor * xn, ggml_tensor * w_down,
                     ggml_tensor * w_up, ggml_tensor * w_inject, ggml_tensor ** inject,
                     int64_t n_embd, int64_t hc, const LoraWeights * lora = nullptr) {
    const int64_t nt = xn->ne[1];

    if (inject) {
        *inject = mm(c, lora, w_inject, xn);               // [hc, nt]
        if (gf && nt <= 8 && w_inject->type == GGML_TYPE_Q8_0) {
            ggml_build_forward_expand(gf, *inject);
        }
    }

    ggml_tensor * lo = mm(c, lora, w_down, xn);            // [hc_lr, nt]
    lo = ggml_silu(c, ggml_scale(c, lo, 1.0f / (float) hc));
    ggml_tensor * gate = ggml_sigmoid(c, mm(c, lora, w_up, lo));// [hc_dim, nt]

    ggml_tensor * gated = ggml_mul(c, xn, gate);
    gated = ggml_reshape_3d(c, gated, n_embd, hc, nt);

    const size_t row = ggml_row_size(gated->type, n_embd);
    ggml_tensor * mixed = ggml_cont(c, ggml_view_2d(c, gated, n_embd, nt, row * hc, 0));
    for (int64_t s = 1; s < hc; ++s) {
        ggml_tensor * v = ggml_view_2d(c, gated, n_embd, nt, row * hc, row * s);
        mixed = ggml_add(c, mixed, v);
    }
    mixed = ggml_scale(c, mixed, 1.0f / (float) hc);

    return mixed;
}

ggml_tensor * hc_mix(ggml_context * c, ggml_cgraph * gf, ggml_tensor * x, ggml_tensor * w_norm,
                     ggml_tensor * w_down, ggml_tensor * w_up, ggml_tensor * w_inject,
                     ggml_tensor ** inject, int64_t n_embd, int64_t hc, float eps,
                     const LoraWeights * lora = nullptr) {
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // gamma applied on the 3-D norm output (w_norm viewed [n_embd, hc]) so the backend fuses RMS_NORM + MUL into
    // one kernel; the fused kernel forms (scale * x) * gamma with the same two roundings as the separate ops.
    // The gamma view is expanded into the graph first: visited as the MUL's second operand it would land between
    // RMS_NORM and MUL in node order and defeat the (adjacent-node) fusion. LUCE_ATTN_FUSE_LEGACY=1 keeps the
    // old order.
    static const bool legacy = [] { const char * e = std::getenv("LUCE_ATTN_FUSE_LEGACY"); return e && std::atoi(e); }();
    ggml_tensor * gamma = ggml_reshape_2d(c, w_norm, n_embd, hc);
    if (!legacy) ggml_build_forward_expand(gf, gamma);
    ggml_tensor * xn = ggml_rms_norm(c, x, eps);          // per (hc, token)
    xn = ggml_mul(c, xn, gamma);                          // [n_embd, hc, nt] gamma
    xn = ggml_reshape_2d(c, xn, hc_dim, nt);

    return hc_mix_body(c, gf, xn, w_down, w_up, w_inject, inject, n_embd, hc, lora);
}

static ggml_tensor * hc_mix_from_xn(ggml_context * c, ggml_cgraph * gf, ggml_tensor * xn3, ggml_tensor * w_down,
                     ggml_tensor * w_up, ggml_tensor * w_inject, ggml_tensor ** inject,
                     int64_t n_embd, int64_t hc, const LoraWeights * lora = nullptr) {
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = xn3->ne[2];
    ggml_tensor * xn = ggml_reshape_2d(c, xn3, hc_dim, nt);
    return hc_mix_body(c, gf, xn, w_down, w_up, w_inject, inject, n_embd, hc, lora);
}

ggml_tensor * hc_combine(ggml_context * c,
                         ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject,
                         int64_t n_embd, int64_t hc, int64_t nt) {
    ggml_tensor * w = ggml_sigmoid(c, ggml_scale(c, inject, 1.0f / (float) hc));
    w = ggml_scale(c, w, 2.0f);
    w = ggml_reshape_3d(c, w, 1, hc, nt);

    ggml_tensor * b = repeat_dim1(c, ggml_reshape_3d(c, block_out, n_embd, 1, nt), hc);

    return ggml_add(c, residual, ggml_mul(c, b, w));
}

// Packed [n_embd, hc, nt, 2]: channel 0 is the new residual, channel 1 the normalized stream.
static ggml_tensor * hc_combine_norm(ggml_context * c, ggml_tensor * inject, ggml_tensor * residual,
                         ggml_tensor * block_out, ggml_tensor * gamma,
                         int64_t n_embd, int64_t hc, int64_t nt, float eps) {
    return ggml_hc_combine_norm(c, inject, residual,
        ggml_reshape_3d(c, block_out, n_embd, 1, nt), gamma,
        1.0f / (float) hc, 0.0f, 2.0f, 0.0f, eps);
}

static ggml_tensor * hc_norm_res(ggml_context * c, ggml_tensor * fused,
                         int64_t n_embd, int64_t hc, int64_t nt) {
    return ggml_view_4d(c, fused, n_embd, hc, nt, 1, fused->nb[1], fused->nb[2], fused->nb[3], 0);
}

static ggml_tensor * hc_norm_xn(ggml_context * c, ggml_tensor * fused,
                         int64_t n_embd, int64_t hc, int64_t nt) {
    return ggml_view_4d(c, fused, n_embd, hc, nt, 1, fused->nb[1], fused->nb[2], fused->nb[3],
        (size_t) n_embd * hc * nt * sizeof(float));
}

// Fused HC boundary (GGML_OP_HC_BOUNDARY, K1/K2): the pending combine, stream norm, down/up/mix and inject GEMV
// in two launches with F32 activations (no Q8 rounding of xn/lo). Decode and verify rows only (T <= 8) on single-GPU
// RDNA3.5 (gfx1151) and RDNA4 (gfx1201) by default (LUCE_HC_BOUNDARY=0 disables, =1 forces on any supported CUDA/HIP device).
struct HcPending {   // block output not yet folded into the residual (consumed by the next boundary)
    ggml_tensor * inject    = nullptr;
    ggml_tensor * block_out = nullptr;
};

static bool hc_boundary_on(ggml_backend_t backend, const Qwen4ExpWeights & w, int64_t T) {
    if (T < 1 || T > GGML_HC_BOUNDARY_MAX_T || w.layers.empty() || w.n_embd <= 0 || w.n_hc <= 0 ||
        qwen4exp_has_hc_lora(w)) {
        return false;
    }
    const int64_t D = (int64_t) w.n_embd * w.n_hc;
    if (w.n_embd % ggml_blck_size(GGML_TYPE_Q8_1) != 0 || D % 64 != 0) {
        return false;
    }
    const ggml_tensor * first_down = w.layers[0].hc_attn_down;
    if (!first_down) {
        return false;
    }
    const int64_t lr = first_down->ne[1];
    if (lr <= 0 || lr % 32 != 0 || lr > 1024) {
        return false;
    }
    if (!ggml_backend_cuda_hc_boundary_supported(backend, w.n_embd, w.n_hc, lr)) {
        return false;
    }
    auto site_ok = [&](const ggml_tensor * gamma, const ggml_tensor * w_down,
                       const ggml_tensor * w_up, const ggml_tensor * w_inject,
                       bool need_inject) -> bool {
        if (!gamma || gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(gamma) || ggml_nelements(gamma) != D) {
            return false;
        }
        if (!w_down || w_down->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(w_down) ||
            w_down->ne[0] != D || w_down->ne[1] != lr) {
            return false;
        }
        if (!w_up || w_up->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(w_up) ||
            w_up->ne[0] != lr || w_up->ne[1] != D) {
            return false;
        }
        if (need_inject) {
            if (!w_inject || w_inject->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_inject) ||
                w_inject->ne[0] != D || w_inject->ne[1] != w.n_hc) {
                return false;
            }
        }
        return true;
    };
    for (const auto & L : w.layers) {
        if (!site_ok(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, /*need_inject=*/true) ||
            !site_ok(L.hc_ffn_norm,  L.hc_ffn_down,  L.hc_ffn_up,  L.hc_ffn_inject,  /*need_inject=*/true)) {
            return false;
        }
    }
    return site_ok(w.output_hc_norm, w.output_hc_down, w.output_hc_up, nullptr, /*need_inject=*/false);
}

static ggml_tensor * hc_boundary(ggml_context * c, HcPending & pend, ggml_tensor *& res_hc, ggml_tensor * gamma,
                                 ggml_tensor * w_down, ggml_tensor * w_up, ggml_tensor * w_inject,
                                 ggml_tensor ** inject, ggml_tensor ** mixed_q8, float eps) {
    ggml_tensor * p = ggml_hc_boundary(c, pend.inject, res_hc, pend.block_out, gamma, w_down, w_up, w_inject, eps);
    pend = {};
    res_hc = ggml_hc_boundary_res(c, p);
    if (inject)   *inject   = ggml_hc_boundary_inject(c, p);
    if (mixed_q8) *mixed_q8 = ggml_hc_boundary_mixed_q8(c, p);
    return ggml_hc_boundary_mixed(c, p);
}

// mm(w, x) reading the producer's Q8_1 image when the weight is Q8_0 (mmvq skips quantize_row_q8_1_cuda).
// Always passes F32 `x` (never Q8_1 `x_q8`) into lora_apply().
static ggml_tensor * mm_q8(ggml_context * c, const LoraWeights * lora, ggml_tensor * w,
                           ggml_tensor * x, ggml_tensor * x_q8) {
    return lora_apply(c, lora, w, x, mm(c, w, x_q8 && w->type == GGML_TYPE_Q8_0 ? x_q8 : x));
}

// ── MoE FFN: 512 experts top-10 (softmax), gated shared expert ──────────

// Un-combined MoE outputs, for folding the combine into the next HC_COMBINE_NORM (ggml_hc_combine_norm_moe).
struct Qwen4ExpMoeParts {
    ggml_tensor * down         = nullptr;   // [n_embd, n_used, T]
    ggml_tensor * weights      = nullptr;   // [n_used, T]
    ggml_tensor * shared       = nullptr;   // [n_embd, T], before the sigmoid gate
    ggml_tensor * shared_logit = nullptr;   // [1, T]
};

// Split mode: the router, the gated shared expert and the expert input stay on
// the target; build_moe_routed runs the routed experts on the expert device.
struct Qwen4ExpMoeRoute {
    ggml_tensor * xin    = nullptr;   // expert input, F16 for prompt chunks (half the link bytes)
    ggml_tensor * sel    = nullptr;   // [n_used, T], the expert device's picks (with hot lanes: ggml_moe_hot_routes)
    ggml_tensor * hot    = nullptr;   // [n_lanes, T], the hot lanes' slots on the target (null: no hot lanes)
    ggml_tensor * wsel   = nullptr;   // [n_used, T]
    ggml_tensor * shared = nullptr;   // gated shared expert, [n_embd, T]
};

// The trunk layer index of L, or -1 for a layer outside the trunk (the MTP draft layer).
static int layer_index(const Qwen4ExpLayer & L, const Qwen4ExpWeights & w) {
    const ptrdiff_t il = &L - w.layers.data();
    return il >= 0 && il < (ptrdiff_t) w.layers.size() ? (int) il : -1;
}

// Split mode: forwards of up to this many rows (decode, verify, short batches)
// share one scheduler and keep F32 activations on the link; longer prompt chunks
// cross it as F16.
constexpr int64_t kSplitShortRows = 64;

// The router: the top-k picks and their renormalized weights, [n_used, T] each. fused: built for the one-launch
// router (ggml_cuda_try_moe_router_topk), whose blocks write their outputs while other blocks may still read their
// logits rows, so the logits keep their own memory (an output is never reused by the allocator).
static void moe_router(ggml_context * c, ggml_tensor * cur, const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                       ggml_tensor ** sel, ggml_tensor ** wsel, bool fused = false,
                       ggml_cgraph * gf = nullptr, ggml_tensor ** shared_logit = nullptr) {
    const int64_t n_tokens = cur->ne[1];
    ggml_tensor * logits = mm(c, w.lora.get(), L.ffn_gate_inp, cur); // [n_expert, T]
    if (fused && n_tokens > 1) ggml_set_output(logits);
    if (fused && gf && n_tokens <= QWEN4EXP_MTP_MAX_VERIFY) {
        ggml_build_forward_expand(gf, logits);
        if (shared_logit) {
            *shared_logit = mm(c, w.lora.get(), L.ffn_gate_inp_shexp, cur);
            ggml_build_forward_expand(gf, *shared_logit);
        }
    } else if (shared_logit) {
        *shared_logit = nullptr;
    }
    ggml_tensor * probs  = ggml_soft_max(c, logits);
    *sel = ggml_argsort_top_k(c, probs, (int) w.n_expert_used);
    ggml_tensor * probs3 = ggml_reshape_3d(c, probs, 1, w.n_expert, n_tokens);
    *wsel = ggml_reshape_2d(c, ggml_get_rows(c, probs3, *sel), w.n_expert_used, n_tokens);
    *wsel = ggml_div(c, *wsel, ggml_clamp(c, ggml_sum_rows(c, *wsel), 6.103515625e-5f, INFINITY));
}

// The shared expert, [n_embd, T], and its gate logit, [1, T], before the sigmoid.
static void moe_shared(ggml_context * c, ggml_tensor * cur, const Qwen4ExpLayer & L,
                       const LoraWeights * lora,
                       ggml_tensor ** shared, ggml_tensor ** shared_logit,
                       ggml_tensor * pre_shared_logit = nullptr) {
    ggml_tensor * sh_gate = mm(c, lora, L.ffn_gate_shexp, cur);
    ggml_tensor * sh_up   = mm(c, lora, L.ffn_up_shexp, cur);
    ggml_tensor * sh_gu   = ggml_swiglu_split(c, sh_gate, sh_up);
    *shared       = mm(c, lora, L.ffn_down_shexp, sh_gu);
    *shared_logit = pre_shared_logit ? pre_shared_logit : mm(c, lora, L.ffn_gate_inp_shexp, cur);
}

// Gate, up and down of the routed experts `ids` picks: [n_embd, n_used, T].
static ggml_tensor * moe_experts(ggml_context * c, ggml_tensor * gate_exps, ggml_tensor * up_exps,
                                 ggml_tensor * down_exps, ggml_tensor * x3, ggml_tensor * ids,
                                 std::vector<ggml_tensor *> * nodes = nullptr,
                                 const LoraWeights * lora = nullptr) {
    ggml_tensor * gate = lora_mul_mat_id(c, lora, gate_exps, x3, ids);
    ggml_tensor * up   = lora_mul_mat_id(c, lora, up_exps,   x3, ids);
    ggml_tensor * gu   = ggml_swiglu_split(c, gate, up);
    ggml_tensor * down = lora_mul_mat_id(c, lora, down_exps, gu, ids);
    if (nodes) nodes->insert(nodes->end(), {gate, up, gu, down});
    return down;
}

// gf (decode and verify steps): the router's outputs enter the graph right after its logits, so the CUDA backend runs
// the router in one launch (ggml_cuda_try_moe_router_topk) and the expert device gets sel and wsel together.
// step_rows: the rows are decode or verify rows, a single token or rows computed under the batch-invariant scope.
static Qwen4ExpMoeRoute build_moe_route(ggml_context * c, ggml_tensor * cur,
                                        const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                                        ggml_cgraph * gf = nullptr, bool step_rows = false) {
    const int64_t n_tokens = cur->ne[1];
    Qwen4ExpMoeRoute r;
    const int il = layer_index(L, w);
    ggml_tensor * shared_logit = nullptr;
    moe_router(c, cur, L, w, &r.sel, &r.wsel, gf != nullptr, gf, !w.gfx1151 ? &shared_logit : nullptr);
    moe_shared(c, cur, L, w.lora.get(), &r.shared, &shared_logit, shared_logit);
    r.shared = ggml_mul(c, r.shared, ggml_sigmoid(c, shared_logit));
    // The expert kernels convert their activations to F16 anyway.
    r.xin = n_tokens > kSplitShortRows ? ggml_cast(c, cur, GGML_TYPE_F16) : cur;
    // Decode and verify steps with hot experts: a token's first hot picks (up to w.hot->lanes, in route order) run on
    // the target, each in a lane, the others on the expert device, masked on the other one. The target computes a
    // lane with the expert device's bits for that pick (test_qn_split_fusions hot_lanes), and the expert device sums
    // every pick in route order (ggml_moe_combine_lanes), so the text does not depend on which experts are hot: the
    // same as with none, alone or beside other requests. Prompt chunks keep every pick on the expert device, however
    // short: outside the batch-invariant scope a 5- or 8-row MUL_MAT_ID takes other kernels on the two GPUs, and the
    // lanes' bits differ from the expert device's (hot_lanes).
    if (step_rows && n_tokens <= QWEN4EXP_MTP_MAX_VERIFY && il >= 0 && w.hot && w.hot->lut[(size_t) il]) {
        // The counts steer which experts the slots hold (Qwen4ExpHotSet::tick).
        r.hot = ggml_moe_hot_routes(c, r.sel, w.hot->lut[(size_t) il], nullptr, w.hot->lanes, true);
        r.sel = ggml_moe_hot_routes(c, r.sel, w.hot->lut[(size_t) il], w.hot->hist[(size_t) il], w.hot->lanes, false);
    } else if (il >= 0 && w.hot && w.hot->lut[(size_t) il]) {
        // A prompt chunk: the same ids, and its picks count, so the slots start moving to the prompt's experts.
        r.sel = ggml_moe_hot_routes(c, r.sel, w.hot->lut[(size_t) il], w.hot->hist[(size_t) il], 0, false);
    }
    if (gf) {
        ggml_build_forward_expand(gf, r.sel);
        if (r.hot) ggml_build_forward_expand(gf, r.hot);
        ggml_build_forward_expand(gf, r.wsel);
    }
    return r;
}

// The hot lanes' expert outputs, [n_embd, n_lanes, T], on the target while the expert device runs the other picks.
static ggml_tensor * build_moe_lanes(ggml_context * c, const Qwen4ExpMoeRoute & r, const Qwen4ExpWeights & w, int il) {
    ggml_tensor * x3 = ggml_reshape_3d(c, r.xin, w.n_embd, 1, r.hot->ne[1]);
    const Qwen4ExpHotSet & h = *w.hot;
    return moe_experts(c, h.gate[(size_t) il], h.up[(size_t) il], h.down[(size_t) il], x3, r.hot);
}

// The routed experts and their weighted sum, on the expert device: only the [n_embd, T] sum crosses back, not
// [n_embd, n_used, T]. With hot lanes the target's lane outputs cross to it first (the lanes run beside its picks).
static ggml_tensor * build_moe_routed(ggml_context * c, const Qwen4ExpMoeRoute & r,
                                      const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                                      std::vector<ggml_tensor *> & expert_nodes, ggml_tensor ** x3_out = nullptr) {
    const int64_t n_tokens = r.sel->ne[1];
    ggml_tensor * xin = r.xin->type == GGML_TYPE_F16 ? ggml_cast(c, r.xin, GGML_TYPE_F32) : r.xin;
    if (xin != r.xin) expert_nodes.push_back(xin);
    ggml_tensor * cur3 = ggml_reshape_3d(c, xin, w.n_embd, 1, n_tokens);
    if (x3_out) *x3_out = cur3;
    ggml_tensor * down = moe_experts(c, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, cur3, r.sel, &expert_nodes);
    ggml_tensor * routed = r.hot
        ? ggml_moe_combine_lanes(c, down, build_moe_lanes(c, r, w, layer_index(L, w)), r.wsel, r.sel)
        : ggml_ds4_moe_fused_combine_shared(c, down, r.wsel, nullptr);
    expert_nodes.push_back(routed);
    if (n_tokens > kSplitShortRows) {   // prompt chunks: the sum crosses back as F16 too
        routed = ggml_cast(c, routed, GGML_TYPE_F16);
        expert_nodes.push_back(routed);
    }
    return routed;
}

// A layer whose routed expert stacks were placed on the expert device (the MTP
// draft layer's stay on the target).
static bool qwen4exp_split_layer(const Qwen4ExpLayer & L, const Qwen4ExpWeights & w) {
    return w.on_expert_device(L.ffn_gate_exps);
}

// Split decode and verify steps: in every MoE layer the target waits for the expert device's routed sum once its shared
// and hot experts are done (on the R9700 + Strix: a median 240 us, 76 us at least, at width 3). In that wait it reads
// the next layer's first weights, so its last-level cache holds them when that layer starts: on the R9700 (64 MB
// Infinity Cache) a warm 48 MB read takes 39 us against 90-100 us from VRAM (measured). Reading 48 MB takes
// about 100 us of the wait. Nothing the graph reads changes. 48 MB (three quarters of the cache) beat 32 and 64 MB:
// 75.76 tok/s against 75.11 and 74.78, 72.50 without the read (same text); with the later hops and wake hold
// 56 MB beat 48 by 0.2% (81.63 against 81.46 tok/s).
static constexpr size_t kSplitPrefetchBytes = (size_t) 56 << 20;

// The weights layer il + 1 reads first, in that order (the output head's after the last layer), cut to the budget.
static void prefetch_next_weights(ggml_context * c, ggml_cgraph * gf, ggml_tensor * after, int il,
                                  const Qwen4ExpWeights & w) {
    const size_t budget = kSplitPrefetchBytes;
    if (il < 0 || il >= w.n_layer) return;
    std::vector<ggml_tensor *> next;
    if (il + 1 < w.n_layer) {
        const Qwen4ExpLayer & N = w.layers[il + 1];
        next = {N.hc_attn_down, N.hc_attn_up};
        if (N.is_full_attention) next.insert(next.end(), {N.wq, N.wk, N.wv, N.indexer_q_proj, N.indexer_k_proj, N.wo});
        else                     next.insert(next.end(), {N.attn_qkv, N.attn_gate, N.ssm_out});
    } else {
        next = {w.output_hc_down, w.output_hc_up, w.output};
    }
    ggml_tensor * srcs[GGML_MAX_SRC - 1];
    int n = 0;
    size_t bytes = 0;
    ggml_backend_buffer_type_t target_buft = w.buf ? ggml_backend_buffer_get_type(w.buf) : nullptr;
    for (ggml_tensor * t : next) {
        // Only the target's own VRAM weights (its buffer type): the experts, and the attention weights of layers
        // whose KV cache lives on the expert device (move_qwen4exp_attention), are elsewhere, and one src off the
        // target would move the read off it (the scheduler placed it on the CPU).
        if (!t || !t->buffer || ggml_backend_buffer_get_type(t->buffer) != target_buft || !ggml_is_contiguous(t))
            continue;
        if (n == GGML_MAX_SRC - 1 || bytes >= budget) break;
        srcs[n++] = t;
        bytes += ggml_nbytes(t);
    }
    if (n > 0) ggml_build_forward_expand(gf, ggml_moe_fused_prefetch(c, after, srcs, n, budget));
}

// Split decode and verify: before each split layer's experts, the expert device reads the gate and up slices of the
// experts it expects the layer to pick into its last-level cache (the Strix's 32 MB MALL: a warm expert runs 26-40%
// faster) while the target runs the layer's attention. The guess: the previous split layer's expert input, which the
// expert device already holds, through a Q8_0 copy of this layer's router over its cold experts (Qwen4ExpWeights::
// ahead_router); each token's top kReadAheadPicks, at most kReadAheadExperts in rank order. Reads only, so the
// output does not depend on the guess (test_qn_split_fusions moe_prefetch_rows). The down slices are left out: the
// gate/up misses evict them before the down runs, and 16 experts' gate and up (29 MB) fill the MALL. On the
// R9700 + Strix at width 3: 79.13 tok/s, against 78.09 for 4 picks and 12 experts with their down slices.
constexpr int kReadAheadPicks = 8;
constexpr int kReadAheadExperts = 16;

// One graph's read-ahead state: the last split layer and its expert input on the expert device.
struct Qwen4ExpReadAhead {
    int il = -1;
    ggml_tensor * x3 = nullptr;
};

// The longest a wake hold keeps the expert device polling for the target's router (300 us 80.89, 500 81.02,
// 1000 81.00 tok/s): an attention layer's chain fits, a lost post costs one bounded wait.
constexpr int kWakeHoldUs = 500;

// The routed sum (F16 for prompt chunks) joins the shared expert on the target.
static ggml_tensor * moe_join(ggml_context * c, ggml_tensor * routed, ggml_tensor * shared) {
    return ggml_add(c, routed->type == GGML_TYPE_F32 ? routed : ggml_cast(c, routed, GGML_TYPE_F32), shared);
}

// Fused Dual-GPU dynamic split LUT + hot/cold route masking (GGML_OP_INKLING2_OP subop 26):
// Returns I32 [top_k, T, 2] where slice 0 = hot_sel (GPU 0), slice 1 = cold_sel (GPU 1).
static ggml_tensor * qwen4exp_dynamic_split_routes(
        ggml_context * c, ggml_tensor * sel, int n_expert, int target_pct) {
    ggml_tensor * res = ggml_new_tensor_3d(c, GGML_TYPE_I32, sel->ne[0], sel->ne[1], 2);
    res->op = GGML_OP_INKLING2_OP;
    res->src[0] = sel;
    auto * p = reinterpret_cast<int32_t *>(res->op_params);
    p[0] = 26;
    p[1] = n_expert;
    p[2] = target_pct;
    return res;
}

// gf, step_rows: as for build_moe_route.
ggml_tensor * build_moe(ggml_context * c, ggml_tensor * cur,
                        const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                        Qwen4ExpMoeParts * parts = nullptr,
                        std::vector<ggml_tensor *> * expert_nodes = nullptr,
                        ggml_cgraph * gf = nullptr, Qwen4ExpReadAhead * ahead = nullptr, bool step_rows = false) {
    if (w.replica_split && expert_nodes && L.ffn_gate_exps_replica && cur->ne[1] >= 2 &&
        !qwen4exp_has_expert_lora(w.lora.get(), L)) {
        // LuceLoop-style parallel dual-GPU split: splits routed experts concurrently across GPU 0
        // (~replica_split_pct%) and GPU 1 (~(100-replica_split_pct)%), while narrower steps stay local on GPU 0.
        const int64_t n_tokens = cur->ne[1];
        const bool fused_router = (gf != nullptr && n_tokens <= QWEN4EXP_MTP_MAX_VERIFY);
        ggml_tensor * sel = nullptr, * wsel = nullptr, * shared_logit = nullptr;
        moe_router(c, cur, L, w, &sel, &wsel, fused_router, gf, !w.gfx1151 ? &shared_logit : nullptr);

        const bool use_dyn_split = (n_tokens <= 16 && w.n_expert <= 256);
        ggml_tensor * hot_sel = nullptr, * cold_sel = nullptr;
        if (use_dyn_split) {
            ggml_tensor * routes = qwen4exp_dynamic_split_routes(c, sel, w.n_expert, w.replica_split_pct);
            hot_sel  = ggml_view_2d(c, routes, w.n_expert_used, n_tokens, routes->nb[1], 0);
            cold_sel = ggml_view_2d(c, routes, w.n_expert_used, n_tokens, routes->nb[1], routes->nb[2]);
        } else {
            hot_sel  = ggml_moe_hot_routes(c, sel, w.split_hot_lut, nullptr, w.n_expert_used, true);
            cold_sel = ggml_moe_hot_routes(c, sel, w.split_hot_lut, nullptr, w.n_expert_used, false);
        }

        // Cold picks on expert_backend (concurrent): reduce to [n_embd, T] on expert_backend
        // (F32 for verify T<=16, F16 for prefill T>16 to halve PCIe transfer).
        const int cold_sum_f16 = (n_tokens > 16) ? 1 : 0;
        ggml_tensor * cold_in  = (n_tokens > 32) ? ggml_cast(c, cur, GGML_TYPE_F16) : cur;
        ggml_tensor * cold_f32 = (cold_in->type == GGML_TYPE_F16) ? ggml_cast(c, cold_in, GGML_TYPE_F32) : cold_in;
        if (cold_f32 != cold_in) expert_nodes->push_back(cold_f32);
        ggml_tensor * cold_x3   = ggml_reshape_3d(c, cold_f32, w.n_embd, 1, n_tokens);
        ggml_tensor * cold_down = moe_experts(c, L.ffn_gate_exps_replica, L.ffn_up_exps_replica,
                                              L.ffn_down_exps_replica, cold_x3, cold_sel, expert_nodes);
        ggml_tensor * cold_sum  = ggml_inkling2_moe_masked_sum(c, cold_down, wsel, cold_sel, nullptr, cold_sum_f16);
        expert_nodes->push_back(cold_sum);

        // Hot picks + shared expert on GPU 0 (concurrent with expert_backend).
        ggml_tensor * hot_x3   = ggml_reshape_3d(c, cur, w.n_embd, 1, n_tokens);
        ggml_tensor * hot_down = moe_experts(c, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, hot_x3, hot_sel);
        ggml_tensor * shared = nullptr;
        moe_shared(c, cur, L, w.lora.get(), &shared, &shared_logit, shared_logit);
        shared = ggml_mul(c, shared, ggml_sigmoid(c, shared_logit));

        if (gf) {
            if (cold_in != cur) ggml_build_forward_expand(gf, cold_in);
            // Expand sel + wsel consecutively first so ggml_cuda_try_moe_router_topk fuses the router into 1 launch!
            ggml_build_forward_expand(gf, sel);
            ggml_build_forward_expand(gf, wsel);
            ggml_build_forward_expand(gf, hot_sel);
            ggml_build_forward_expand(gf, cold_sel);
            // Expand cold_sum BEFORE hot_down + shared so expert_backend kicks off immediately!
            ggml_build_forward_expand(gf, cold_sum);
            ggml_build_forward_expand(gf, hot_down);
            ggml_build_forward_expand(gf, shared);
        }
        ggml_tensor * routed = ggml_inkling2_moe_masked_sum(c, hot_down, wsel, hot_sel, cold_sum, /*out_f16=*/0);
        return ggml_add(c, routed, shared);
    }
    if (expert_nodes && qwen4exp_split_layer(L, w)) {
        const Qwen4ExpMoeRoute r = build_moe_route(c, cur, L, w, gf, step_rows);
        // The read-ahead (kReadAheadPicks): its nodes come after the target's router, so the scheduler queues them
        // on the expert device behind the previous layer's routed sum and before the wait for this layer's inputs.
        const int il = layer_index(L, w);
        if (ahead && gf && il > 0 && ahead->x3 && ahead->il == il - 1 && il < (int) w.ahead_router.size() &&
            w.ahead_router[il]) {
            ggml_tensor * logits = ggml_mul_mat(c, w.ahead_router[il], ahead->x3);   // [n_cold, 1, T]
            ggml_tensor * top = ggml_argsort_top_k(c, logits, std::min<int>(kReadAheadPicks, (int) logits->ne[0]));
            ggml_tensor * stacks[2] = { L.ffn_gate_exps, L.ffn_up_exps };
            ggml_tensor * pf = ggml_moe_fused_prefetch_rows(c, top, w.ahead_ids[il], stacks, 2, kReadAheadExperts);
            expert_nodes->insert(expert_nodes->end(), { logits, top->view_src ? top->view_src : top, pf });
            ggml_build_forward_expand(gf, pf);
            // Then one wave of the expert device sleeps between polls until the target's router of this layer posts
            // (ggml_moe_fused_wake_hold), so the device is awake when the layer's inputs land: an idle Strix wakes
            // slowly (+0.64% split decode). Bounded by kWakeHoldUs in case the post never comes.
            if (r.wsel && r.wsel->op == GGML_OP_DIV && cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY) {
                // One post word per layer; layers GGML_MOE_FUSED_WAKE_SLOTS apart never overlap in time.
                const int slot = il % GGML_MOE_FUSED_WAKE_SLOTS + 1;
                ggml_backend_cuda_div_wake_post(r.wsel, slot);
                ggml_tensor * hold = ggml_moe_fused_wake_hold(c, pf, slot, kWakeHoldUs);
                expert_nodes->push_back(hold);
                ggml_build_forward_expand(gf, hold);
            }
        }
        ggml_tensor * x3 = nullptr;
        ggml_tensor * routed = build_moe_routed(c, r, L, w, *expert_nodes, &x3);
        if (ahead) *ahead = { il, gf ? x3 : nullptr };
        // The expert device's nodes right after the router, so the target's split ends there and the handoff leaves
        // before target work that only the join needs (the FFN mix's injection otherwise lands in between).
        if (gf) ggml_build_forward_expand(gf, routed);
        // After the target's last node before the join, so the read runs in its wait for the routed sum.
        if (gf) prefetch_next_weights(c, gf, r.shared, il, w);
        return moe_join(c, routed, r.shared);
    }
    ggml_tensor * sel = nullptr, * wsel = nullptr, * shared_logit = nullptr;
    // One device: on gfx1151 alone, queueing the router ahead of the experts loses bit-exactness across runs
    // (smoke_qwen4exp_forward --mtp rollback cases); on RDNA4 (!w.gfx1151), fuse the router into 1 launch via
    // ggml_cuda_try_moe_router_topk for decode/verify steps.
    const bool fuse_single_router = (gf != nullptr && !w.gfx1151 && cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY);
    moe_router(c, cur, L, w, &sel, &wsel, fuse_single_router, gf, &shared_logit);
    if (fuse_single_router) {
        ggml_build_forward_expand(gf, sel);
        ggml_build_forward_expand(gf, wsel);
    }
    ggml_tensor * cur3 = ggml_reshape_3d(c, cur, w.n_embd, 1, cur->ne[1]);
    ggml_tensor * down = moe_experts(c, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, cur3, sel,
                                     nullptr, w.lora.get());
    ggml_tensor * shared = nullptr;
    moe_shared(c, cur, L, w.lora.get(), &shared, &shared_logit, shared_logit);
    if (parts) {   // the caller folds the combine into the next HC_COMBINE_NORM
        *parts = { down, wsel, shared, shared_logit };
        return nullptr;
    }
    ggml_tensor * shared_gate = ggml_sigmoid(c, shared_logit);
    shared = ggml_mul(c, shared, shared_gate);   // [n_embd,T] * [1,T] broadcasts over dim 0
    return ggml_ds4_moe_fused_combine_shared(c, down, wsel, shared);
}

// ── Linear attention: gated delta net (36 layers) ───────────────────────

// A linear-attention layer's input projections over T rows: qkv [conv_channels, T] and the output gate z [d_in, T],
// and alpha/beta, as one stacked [2*Hv, T] product (ab: alpha rows, then beta rows) or two [Hv, T] ones.
struct Qwen4ExpLinearProj {
    ggml_tensor * qkv = nullptr, * z = nullptr, * ab = nullptr, * alpha = nullptr, * beta = nullptr;
};

// step_rows: the rows are decode or verify rows (each computed as a T=1 forward computes it), whatever their count.
static Qwen4ExpLinearProj linear_attn_proj(ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur,
                                           const Qwen4ExpLayer & L, const LoraWeights * lora,
                                           bool step_rows = false,
                                           ggml_tensor * cur_q8 = nullptr) {
    Qwen4ExpLinearProj p;
    p.qkv = mm_q8(c, lora, L.attn_qkv, cur, cur_q8);
    p.z   = mm_q8(c, lora, L.attn_gate, cur, cur_q8);
    // Next to each other in the graph (z is otherwise placed after the recurrence): two products of the same
    // activations, which RDNA4 runs as one launch (GGML_CUDA_QN_MMVQ_TWIN).
    ggml_build_forward_expand(gf, p.qkv);
    ggml_build_forward_expand(gf, p.z);
    // Steps whose alpha and beta projections the loader stacked (L.ssm_alpha_beta) run them as one matmul, the same
    // per-row sums, and the recurrence reads the two strided halves through one layout. Every decode and verify row
    // takes the stacked product, so a row's alpha and beta do not depend on how many rows share its graph (a solo
    // step's T <= QWEN4EXP_MTP_MAX_VERIFY, a batched verify group's up to 16).
    const bool ab_has_lora = lora && (lora->has(L.ssm_alpha) || lora->has(L.ssm_beta));
    if (!ab_has_lora && (step_rows || cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY) && L.ssm_gate_ba && L.ssm_alpha_beta) {
        p.ab = mm(c, L.ssm_alpha_beta, cur);
        if (gf) ggml_build_forward_expand(gf, p.ab);
    } else {
        p.beta  = mm(c, lora, L.ssm_beta, cur);
        p.alpha = mm(c, lora, L.ssm_alpha, cur);
        if (gf && (step_rows || cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY)) {
            ggml_build_forward_expand(gf, p.beta);
            ggml_build_forward_expand(gf, p.alpha);
        }
    }
    return p;
}

// Rows [r0, r0 + n) of p (one sequence's rows of a multi-sequence batch).
static Qwen4ExpLinearProj linear_attn_proj_rows(ggml_context * c, const Qwen4ExpLinearProj & p, int64_t r0, int64_t n) {
    auto rows = [&](ggml_tensor * x) {
        return x ? ggml_view_2d(c, x, x->ne[0], n, x->nb[1], (size_t) r0 * x->nb[1]) : nullptr;
    };
    return { rows(p.qkv), rows(p.z), rows(p.ab), rows(p.alpha), rows(p.beta) };
}

// One sequence's linear attention after its input projections: the conv, the recurrence on its state and the gated
// norm. Returns [d_in, T] for the caller's ssm_out product, or with `project`, the layer output [n_embd, T].
// spec_log / spec_conv (verify forward): the recurrence reads the state in place (slab spec_slot0 of it) and writes
// none; *spec_log receives every token's replay log (qwen4exp_verify_rollback replays the kept ones) and spec_conv the
// conv history after every token, so any accepted prefix can be retained.
static ggml_tensor * linear_attn_rows(ggml_context * c, ggml_cgraph * gf, const Qwen4ExpLinearProj & p,
                                      const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                                      ggml_tensor * ssm_state, ggml_tensor * conv_state, ggml_tensor * spec_slot0,
                                      ggml_tensor ** spec_log, ggml_tensor * spec_conv, bool project) {
    const int64_t D      = w.ssm_d_state;              // 128
    const int64_t Hk     = w.ssm_n_group;              // 16
    const int64_t Hv     = w.linear_value_heads;       // 48
    const int64_t d_in   = w.ssm_d_inner;              // 6144
    const int64_t T      = p.qkv->ne[1];
    const int64_t kernel = w.ssm_d_conv;
    const int64_t conv_channels = 2 * Hk * D + d_in;   // 10240
    const float   eps    = w.rms_eps;
    ggml_tensor * qkv = p.qkv;
    ggml_tensor * z   = p.z;

    // Decode, draft and verify steps (up to 8 rows) let the recurrence apply sigmoid(beta) and softplus(alpha + dt_bias)
    // * A to the raw projections, the same expressions as the ops below. Prompt chunks on gfx1151 need the ops: the
    // tiled recurrence takes finished gates.
    const bool step = T <= QWEN4EXP_MTP_MAX_VERIFY;
    const bool raw_gates = step && L.ssm_gate_ba;
    const bool stacked = p.ab != nullptr;
    ggml_tensor * beta;
    ggml_tensor * gate;
    if (stacked) {
        ggml_tensor * ab = p.ab;   // [2*Hv, T]: alpha rows, then beta rows
        gate = ggml_view_4d(c, ab, 1, Hv, T, 1, ab->nb[0], ab->nb[1], ab->nb[1] * T, 0);
        beta = ggml_view_4d(c, ab, 1, Hv, T, 1, ab->nb[0], ab->nb[1], ab->nb[1] * T, Hv * ab->nb[0]);
    } else if (raw_gates) {
        beta = ggml_reshape_4d(c, p.beta, 1, Hv, T, 1);
        gate = ggml_reshape_4d(c, p.alpha, 1, Hv, T, 1);
    } else {
        beta = ggml_reshape_4d(c, p.beta, 1, Hv, T, 1);
        beta = ggml_sigmoid(c, beta);
        ggml_tensor * alpha = ggml_reshape_3d(c, p.alpha, Hv, T, 1);
        alpha = ggml_softplus(c, ggml_add(c, alpha, L.ssm_dt_bias));
        gate = ggml_reshape_4d(c, ggml_mul(c, alpha, L.ssm_a), 1, Hv, T, 1);
    }

    ggml_tensor * hist = ggml_reshape_3d(c, conv_state, kernel - 1, conv_channels, 1);
    // Keep the transpose as a view: the fused concat+transpose kernel keys off src1->nb[1] == sizeof(float).
    ggml_tensor * qkv_t = ggml_transpose(c, ggml_reshape_2d(c, qkv, conv_channels, T));
    ggml_tensor * conv_input = ggml_concat(c, hist, qkv_t, 0);

    // Steps write the conv history with one strided copy each: the new history, and in a verify step every token's
    // window at once (window t starts t+1 columns in, so the windows overlap and the source view is widened after it
    // is made). Prompt chunks keep the CONT copies the gfx1151 conv fusion matches.
    // nb[0] is the element size, so the tail offset is T*nb[0], NOT T*nb[1].
    ggml_tensor * new_hist = ggml_view_3d(c, conv_input, kernel - 1, conv_channels, 1,
        conv_input->nb[1], conv_input->nb[2], (size_t) T * conv_input->nb[0]);
    ggml_build_forward_expand(gf, ggml_cpy(c, step ? new_hist : ggml_cont(c, new_hist),
        ggml_reshape_3d(c, conv_state, kernel - 1, conv_channels, 1)));
    if (spec_conv && step) {
        ggml_tensor * windows = ggml_view_3d(c, conv_input, kernel - 1, conv_channels, 1,
            conv_input->nb[1], conv_input->nb[2], conv_input->nb[0]);
        windows->ne[2] = T;
        windows->nb[2] = conv_input->nb[0];
        windows->nb[3] = windows->nb[2] * T;
        ggml_build_forward_expand(gf, ggml_cpy(c, windows, ggml_view_3d(c, spec_conv, kernel - 1, conv_channels, T,
            spec_conv->nb[1], spec_conv->nb[2], 0)));
    }
    for (int64_t t = 0; spec_conv && !step && t < T; ++t) {
        ggml_build_forward_expand(gf, ggml_cpy(c, ggml_cont(c, ggml_view_3d(c, conv_input, kernel - 1, conv_channels, 1,
            conv_input->nb[1], conv_input->nb[2], (t + 1) * conv_input->nb[0])),
            ggml_view_3d(c, spec_conv, kernel - 1, conv_channels, 1,
                spec_conv->nb[1], spec_conv->nb[2], t * spec_conv->nb[2])));
    }

    // q/k L2 norm folded into the gfx1151 gdn_conv_direct epilogue (same arithmetic as the RMS_NORM -> SCALE kernel it
    // replaces, bit-exact); LUCE_GDN_NORM_LEGACY=1 keeps the two separate norm passes. The gate mirrors
    // gdn_conv_check's shape rule (T >= 256, C % 256 == 0); the generic SSM_CONV kernel aborts if the fusion still
    // fails to match, so a silently un-normalised q/k cannot reach the recurrence.
    static const bool conv_qknorm_env = [] {
        const char * value = std::getenv("LUCE_GDN_NORM_LEGACY");
        return !(value && std::strcmp(value, "0") != 0);
    }();
    const bool conv_qknorm = conv_qknorm_env && w.graph_fusions() && !step &&
                             qkv->view_src == nullptr && D == 128 && T >= 256 &&
                             conv_channels % 256 == 0 && (2 * Hk * D) % 256 == 0;
    ggml_tensor * conv_op = ggml_ssm_conv(c, conv_input, L.ssm_conv1d);
    // The gfx1151 fusion reads CONCAT's input at this later node. src[3] is
    // unused by ordinary SSM_CONV and gives the allocator the real lifetime.
    conv_op->src[3] = qkv_t;
    if (conv_qknorm) {
        const int32_t qk_channels = (int32_t) (2 * Hk * D);
        const float   norm_p[3]   = { eps / (float) D, 1.0f / sqrtf((float) D), 0.0f };   // eps, scale, bias
        memcpy((int32_t *) conv_op->op_params + 1, &qk_channels, sizeof qk_channels);
        memcpy((float *) conv_op->op_params + 2, norm_p, sizeof norm_p);
    }
    ggml_tensor * conv = ggml_silu(c, conv_op);

    const size_t esz     = ggml_element_size(conv);
    const size_t tstride = (size_t) conv_channels * esz;
    // Upstream build_gdn_l2_norm is rms_norm(x, eps/n) * (1/sqrt(n)) == x/sqrt(sum(x^2)+eps).
    // ggml_l2_norm instead rounds x*rsqrtf(max(sum(x^2), eps^2)), a ~1e-6 relative difference
    // that seeds the GDN recurrence and flips MoE routing.
    ggml_tensor * q_c;
    ggml_tensor * k_c;
    if (step) {   // q and k are adjacent in the conv output: one norm and one scale over both, the same per-row math
        ggml_tensor * qk_c = ggml_scale(c, ggml_rms_norm(c, ggml_view_3d(c, conv, D, 2 * Hk, T, D * esz, tstride, 0),
            eps / (float) D), 1.0f / sqrtf((float) D));
        // The HIP backend runs the concat, history copies, conv and this norm as one launch, which reads qkv until it
        // writes qk_c. SCALE ignores src[1], so it is the allocator's lifetime edge for that read.
        qk_c->src[1] = qkv_t;
        // Expanded here so those nodes are consecutive, and z next so the output gate's nodes are too.
        ggml_build_forward_expand(gf, qk_c);
        ggml_build_forward_expand(gf, z);
        q_c = ggml_view_3d(c, qk_c, D, Hk, T, qk_c->nb[1], qk_c->nb[2], 0);
        k_c = ggml_view_3d(c, qk_c, D, Hk, T, qk_c->nb[1], qk_c->nb[2], Hk * qk_c->nb[1]);
    } else {
        ggml_tensor * q_raw = ggml_view_3d(c, conv, D, Hk, T, D * esz, tstride, 0);
        ggml_tensor * k_raw = ggml_view_3d(c, conv, D, Hk, T, D * esz, tstride, D * Hk * esz);
        // With conv_qknorm the conv epilogue already wrote these channels normalised, so the raw views feed the
        // recurrence directly (contiguous rows, same strides for q and k, as ggml_gated_delta_net requires).
        q_c = conv_qknorm ? q_raw : ggml_scale(c, ggml_rms_norm(c, q_raw, eps / (float) D), 1.0f / sqrtf((float) D));
        k_c = conv_qknorm ? k_raw : ggml_scale(c, ggml_rms_norm(c, k_raw, eps / (float) D), 1.0f / sqrtf((float) D));
    }
    ggml_tensor * v_c = ggml_view_3d(c, conv, D, Hv, T, D * esz, tstride, 2 * D * Hk * esz);

    ggml_tensor * state4 = ggml_reshape_4d(c, ssm_state, D, D, Hv, 1);
    ggml_tensor * gdn;
    if (spec_log) {
        // Verify: the grouped-cols kernel reads the state in place and writes neither a final nor a per-token state;
        // it records each token's [g | k | delta] instead, which rollback replays (ggml_backend_cuda_gdn_chain_commit)
        // into the bits the state held after the kept tokens. Its attention output is the in-place kernel's. The log
        // is read in place, so the result stays a graph output; the compact copy capture returns stays out of the
        // graph.
        GGML_ASSERT(step && spec_slot0);
        gdn = ggml_gated_delta_net_mapped_verify(c, q_c, k_c, v_c, gate, beta, state4, spec_slot0);
        if (raw_gates) ggml_gated_delta_net_set_raw_gates(gdn, L.ssm_gate_ba);
        *spec_log = ggml_gated_delta_net_capture_replay_log(c, gdn)->src[0];
        ggml_set_output(gdn);
        ggml_set_output(*spec_log);
        ggml_build_forward_expand(gf, *spec_log);
    } else {
        // Steps update the recurrent state in place (each kernel block owns its state columns); prompt chunks keep
        // the packed final state and its copy, which the gfx1151 tiled recurrence (16+ rows) writes.
        gdn = stacked ? ggml_gated_delta_net_shared_gates(c, q_c, k_c, v_c, gate, beta, state4, true)
            : step    ? ggml_gated_delta_net_inplace(c, q_c, k_c, v_c, gate, beta, state4)
                      : ggml_gated_delta_net(c, q_c, k_c, v_c, gate, beta, state4);
        if (raw_gates) ggml_gated_delta_net_set_raw_gates(gdn, L.ssm_gate_ba);
        // No per-token intermediate states; skipping keeps the packed result allocatable.
        ggml_gated_delta_net_set_skip_intermediate(gdn, true);
    }

    // packed: [ attn S_v*H_v*T | final_state S_v*S_v*H_v (prompt chunks) ]
    ggml_tensor * attn = ggml_view_4d(c, gdn, D, Hv, T, 1,
        ggml_row_size(gdn->type, D),
        ggml_row_size(gdn->type, D * Hv),
        ggml_row_size(gdn->type, D * Hv * T), 0);
    if (!step) {
        ggml_tensor * new_state = ggml_view_4d(c, gdn, D, D, Hv, 1,
            ggml_row_size(gdn->type, D),
            ggml_row_size(gdn->type, D * D),
            ggml_row_size(gdn->type, D * D * Hv),
            ggml_row_size(gdn->type, D * Hv * T));
        ggml_build_forward_expand(gf, ggml_cpy(c, new_state, state4));
    }

    // Gated norm written as F16 in one pass, read directly by ssm_out's Q8_0 -> F16 GEMM (same arithmetic as the
    // chain below, so bit-exact).
    if (project && w.gfx1151 && ggml_backend_cuda_mmb_f16_input_ok(L.ssm_out, T)) {
        ggml_tensor * lin_raw = mm(c, w.lora.get(), L.ssm_out, ggml_gated_rms_norm_f16(c, attn, L.ssm_norm, z, eps));
        return ggml_reshape_2d(c, lin_raw, w.n_embd, T);
    }
    ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, attn, eps), L.ssm_norm);
    ggml_tensor * out = ggml_mul(c, normed, ggml_sigmoid(c, ggml_reshape_4d(c, z, D, Hv, T, 1)));

    ggml_tensor * final = ggml_reshape_3d(c, out, d_in, T, 1);
    if (!project) return ggml_reshape_2d(c, final, d_in, T);
    ggml_tensor * lin_raw = mm(c, w.lora.get(), L.ssm_out, final);
    return ggml_reshape_2d(c, lin_raw, w.n_embd, T);
}

ggml_tensor * build_linear_attn(ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur,
                                const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                                ggml_tensor * ssm_state, ggml_tensor * conv_state, ggml_tensor * spec_slot0 = nullptr,
                                ggml_tensor ** spec_log = nullptr, ggml_tensor * spec_conv = nullptr,
                                ggml_tensor * cur_q8 = nullptr) {
    return linear_attn_rows(c, gf, linear_attn_proj(c, gf, cur, L, w.lora.get(), /*step_rows=*/false, cur_q8), L, w,
                            ssm_state, conv_state, spec_slot0, spec_log, spec_conv, /*project=*/true);
}

// ── Full attention: dense GQA (12 layers) ───────────────────────────────

static ggml_tensor * qsa_pack_keys(ggml_context * c, ggml_tensor * keys) {
    ggml_tensor * cont = ggml_is_contiguous(keys) ? keys : ggml_cont(c, keys);
    ggml_tensor * blocks = ggml_reshape_4d(c, cont, 16, 16, 4,
        keys->ne[1] / 4 * keys->ne[2]);
    return ggml_cont(c, ggml_permute(c, blocks, 0, 2, 1, 3));
}

static ggml_tensor * qsa_pack_values(ggml_context * c, ggml_tensor * values) {
    ggml_tensor * cont = ggml_is_contiguous(values) ? values : ggml_cont(c, values);
    ggml_tensor * blocks = ggml_reshape_3d(c, cont, 256, 4,
        values->ne[1] / 4 * values->ne[2]);
    return ggml_cont(c, ggml_permute(c, blocks, 1, 0, 2, 3));
}

}  // namespace

ggml_tensor * qwen4exp_pool_blocks(ggml_context * c, ggml_tensor * keys, int64_t r) {
    const int64_t idim = keys->ne[0], nb = keys->ne[1] / r;
    ggml_tensor * k3 = ggml_reshape_3d(c, ggml_is_contiguous(keys) ? keys : ggml_cont(c, keys), idim, r, nb);
    ggml_tensor * sum = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * tok = ggml_view_2d(c, k3, idim, nb, k3->nb[2], (size_t) i * k3->nb[1]);   // token r*b+i of every block
        sum = sum ? ggml_add(c, sum, tok) : ggml_cont(c, tok);
    }
    return ggml_scale(c, sum, 1.0f / (float) r);
}

int64_t qwen4exp_kv_bucket(int64_t max_ctx, int64_t kv_len, bool qsa) {
    return std::min(qsa ? std::min(max_ctx, kQwen4ExpStableQsaMaxCtx) : max_ctx, (kv_len + 255) / 256 * 256);
}

static int64_t qwen4exp_draft_kv_bucket(int64_t max_ctx, int64_t kv_len) {
    return std::max(qwen4exp_kv_bucket(max_ctx, kv_len, false),
                    std::min(max_ctx / 256 * 256, (kv_len + 2047) / 2048 * 2048));
}

int64_t qwen4exp_stable_kv_span(int64_t & base, int64_t max_ctx, int64_t kv_len) {
    if (base == 0) base = qwen4exp_kv_bucket(max_ctx, kv_len + 256, false);   // one 256-token window past kv_len
    return kv_len <= base ? base : std::min<int64_t>(max_ctx, base + (kv_len - base + 511) / 512 * 512);
}

namespace {

static ggml_tensor * qsa_pool_norm_rope(ggml_context * c, const Qwen4ExpLayer & L,
        const Qwen4ExpWeights & w, ggml_tensor * pooled, ggml_tensor * positions) {
    const int64_t n = pooled->ne[1];
    pooled = ggml_mul(c, ggml_rms_norm(c, pooled, w.rms_eps), L.indexer_k_norm);
    int sections[4] = { w.rope_sections[0], w.rope_sections[1], w.rope_sections[2], w.rope_sections[3] };
    pooled = ggml_rope_multi(c, ggml_reshape_3d(c, pooled, w.indexer_head_size, 1, n), positions, nullptr,
        w.rope_dimension_count, sections, GGML_ROPE_TYPE_IMROPE, 0, w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_reshape_2d(c, pooled, w.indexer_head_size, n);
}

// Pooled keys of the complete blocks [0, n_after) for QSA scoring. Blocks [n_pooled, n_after) are pooled here from
// raw keys -- tokens before pos0 from indexer_raw (written by earlier forwards), the rest from this forward's `kraw` --
// then normed, M-RoPE'd at their first token's position and stored in indexer_k (reference: Qwen4ExpTextQSAIndexer).
static ggml_tensor * qsa_pooled_keys(ggml_context * c, ggml_cgraph * gf, const Qwen4ExpLayer & L,
        const Qwen4ExpWeights & w, ggml_tensor * indexer_k, ggml_tensor * indexer_raw, ggml_tensor * kraw,
        int64_t pos0, int64_t r, int64_t n_pooled, int64_t n_after,
        ggml_tensor * block_pos = nullptr) {
    const int64_t idim = w.indexer_head_size;
    ggml_tensor * fresh = nullptr;
    if (n_after > n_pooled) {
        const int64_t t0 = r * n_pooled, t1 = r * n_after, n_new = n_after - n_pooled;
        const int64_t cached = std::min(t1, pos0) - t0;
        ggml_tensor * span = cached > 0
            ? ggml_view_2d(c, indexer_raw, idim, cached, indexer_raw->nb[1], (size_t) t0 * indexer_raw->nb[1])
            : nullptr;
        if (span && span->type != GGML_TYPE_F32) span = ggml_cast(c, span, GGML_TYPE_F32);
        if (t1 > pos0) {
            ggml_tensor * now = ggml_view_2d(c, kraw, idim, t1 - pos0, kraw->nb[1], 0);
            // Match cached F16 indexer_raw precision so pooled keys are invariant to chunk cuts.
            if (indexer_raw->type == GGML_TYPE_F16 && now->type != GGML_TYPE_F16)
                now = ggml_cast(c, ggml_cast(c, now, GGML_TYPE_F16), GGML_TYPE_F32);
            span = span ? ggml_concat(c, span, now, 1) : now;
        }
        fresh = qwen4exp_pool_blocks(c, span, r);
        ggml_tensor * bpos = block_pos;
        if (!bpos) {
            ggml_tensor * bp = ggml_scale(c, ggml_arange(c, (float) n_pooled, (float) n_after, 1.0f), (float) r);
            ggml_tensor * bp_i = ggml_cast(c, bp, GGML_TYPE_I32);
            ggml_tensor * bp_z = ggml_cast(c, ggml_scale(c, bp, 0.0f), GGML_TYPE_I32);
            bpos = ggml_concat(c, ggml_concat(c, bp_i, bp_i, 0), ggml_concat(c, bp_i, bp_z, 0), 0);
        }
        fresh = qsa_pool_norm_rope(c, L, w, fresh, bpos);
        ggml_build_forward_expand(gf, ggml_cpy(c, fresh,
            ggml_view_2d(c, indexer_k, idim, n_new, indexer_k->nb[1], (size_t) n_pooled * indexer_k->nb[1])));
    }
    ggml_tensor * prefix = n_pooled > 0 ? ggml_view_2d(c, indexer_k, idim, n_pooled, indexer_k->nb[1], 0) : nullptr;
    ggml_tensor * all = prefix && fresh ? ggml_concat(c, prefix, fresh, 1) : (prefix ? prefix : fresh);
    return ggml_reshape_3d(c, all, idim, n_after, 1);
}

// The raw append is a graph dependency. Recompute the last complete block in
// the original token-add order; only completion steps write an authoritative
// row. Other steps write the permanent scratch row, outside every score view.
// A forward of T rows has ceil(T/4) such slots, one per block it can complete.
static ggml_tensor * qsa_pooled_keys_stable(ggml_context * c, const Qwen4ExpLayer & L,
        const Qwen4ExpWeights & w, ggml_tensor * indexer_k, ggml_tensor * raw_written,
        const Qwen4ExpDecodeWorkspace & ws, int64_t T) {
    ggml_tensor * written = indexer_k;
    for (int64_t s = 0; s < (T + 3) / 4; ++s) {
        const size_t o = (size_t) 10 * s * sizeof(int32_t);
        ggml_tensor * rows = ggml_view_1d(c, ws.qsa_params, 4, o + sizeof(int32_t));
        ggml_tensor * row = ggml_view_1d(c, ws.qsa_params, 1, o + 5 * sizeof(int32_t));
        ggml_tensor * pos = ggml_view_1d(c, ws.qsa_params, 4, o + 6 * sizeof(int32_t));
        ggml_tensor * span = ggml_get_rows(c, raw_written, rows);
        if (span->type != GGML_TYPE_F32) span = ggml_cast(c, span, GGML_TYPE_F32);
        ggml_tensor * fresh = qsa_pool_norm_rope(c, L, w, qwen4exp_pool_blocks(c, span, 4), pos);
        written = ggml_set_rows(c, written, fresh, row);
    }
    return ggml_view_3d(c, written, w.indexer_head_size, ws.qsa_blocks, 1,
        written->nb[1], written->nb[2], 0);
}

// Row t's runtime QSA inputs in a stable graph of T rows: its visibility over the
// fixed score capacity and its valid block count. The graph serves every pos0 with
// pos0 + T in its 256-token bucket, so each row sees at least
// (bucket - 255 - T) / 4 blocks: the runtime-count top-k's lower bound.
struct Qwen4ExpQsaRow {
    ggml_tensor * visibility = nullptr;
    ggml_tensor * valid      = nullptr;
    int           min_valid  = 0;
    ggml_tensor * chunk_rows = nullptr;   // a KVFlash pool's chunk table (Qwen4ExpDecodeWorkspace::chunk_rows)
    int           chunk_tokens = 0;
    ggml_tensor * hide = nullptr;   // a prompt over a pool: F32 per block, -inf on the chunks not resident (no visibility)
    ggml_tensor * recall_q_row = nullptr; // I32 [T]: mid-decode ring index into cache.recall_q[fi]
};

static Qwen4ExpQsaRow qsa_row(ggml_context * c, const Qwen4ExpDecodeWorkspace & ws, int64_t t, int64_t T) {
    return { ggml_view_1d(c, ws.qsa_visibility, ws.qsa_blocks, (size_t) t * ws.qsa_blocks * sizeof(float)),
             ggml_view_1d(c, ws.qsa_params, 1, (size_t) 10 * t * sizeof(int32_t)),
             (int) std::max<int64_t>(513, (ws.kv_bucket - 255 - T) / 4), ws.chunk_rows, ws.chunk_tokens, nullptr,
             ws.recall_q_row ? ggml_view_1d(c, ws.recall_q_row, 1, (size_t) t * sizeof(int32_t)) : nullptr };
}

// Every row's QSA inputs at once: [qsa_blocks, T] visibility and the T valid counts (stride: one group).
static Qwen4ExpQsaRow qsa_rows_all(ggml_context * c, const Qwen4ExpDecodeWorkspace & ws, int64_t T) {
    return { ggml_view_2d(c, ws.qsa_visibility, ws.qsa_blocks, T, ws.qsa_blocks * sizeof(float), 0),
             ggml_view_2d(c, ws.qsa_params, 1, T, 10 * sizeof(int32_t), 0),
             (int) std::max<int64_t>(513, (ws.kv_bucket - 255 - T) / 4), ws.chunk_rows, ws.chunk_tokens, nullptr,
             ws.recall_q_row };
}

// The QSA indexer's queries of `cur` [n_embd, T]: [idim, nih, T], normed and M-RoPE'd (contiguous).
static ggml_tensor * qsa_indexer_queries(ggml_context * c, ggml_tensor * cur, const Qwen4ExpLayer & L,
        const Qwen4ExpWeights & w, ggml_tensor * positions) {
    const int64_t T = cur->ne[1];
    int sections[4] = { w.rope_sections[0], w.rope_sections[1], w.rope_sections[2], w.rope_sections[3] };
    ggml_tensor * qi = mm(c, w.lora.get(), L.indexer_q_proj, cur); // [idim*nih, T]
    qi = ggml_reshape_3d(c, qi, w.indexer_head_size, w.indexer_n_head, T);
    qi = ggml_mul(c, ggml_rms_norm(c, qi, w.rms_eps), L.indexer_q_norm);
    qi = ggml_rope_multi(c, qi, positions, nullptr, w.rope_dimension_count, sections,
        GGML_ROPE_TYPE_IMROPE, 0, w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_is_contiguous(qi) ? qi : ggml_cont(c, qi);
}

// Every head weighs 1.0: the loaded ones constant, or the same values built in the graph. [nih, T] f32.
static ggml_tensor * qsa_head_weights(ggml_context * c, const Qwen4ExpWeights & w, int64_t T) {
    const int64_t nih = w.indexer_n_head;
    return w.qsa_ones && w.qsa_ones->ne[0] == nih && T <= w.qsa_ones->ne[1]
        ? ggml_view_2d(c, w.qsa_ones, nih, T, w.qsa_ones->nb[1], 0)
        : ggml_reshape_2d(c, ggml_scale_bias(c, ggml_scale(c, ggml_arange(c, 0.0f, (float) (nih * T), 1.0f), 0.0f),
                                             0.0f, 1.0f), nih, T);
}

static ggml_tensor * build_qsa_attn(ggml_context * c, ggml_tensor * cur,
        ggml_tensor * Q, ggml_tensor * Kf, ggml_tensor * Vf,
        const Qwen4ExpLayer & L, const Qwen4ExpWeights & w, int64_t ratio,
        ggml_tensor * positions, int64_t kv_start,
        ggml_tensor * pooled, int64_t nb, bool packed, const Qwen4ExpQsaRow * ws = nullptr,
        ggml_cgraph * gf = nullptr, ggml_tensor * decode_recall_q = nullptr,
        ggml_tensor * logical_pos = nullptr) {
    const int64_t idim   = w.indexer_head_size;
    const int64_t r      = ratio;
    const int64_t T      = cur->ne[1];
    const int64_t budget = w.indexer_top_k / r;
    const float   qscale = 1.0f / std::sqrt((float) w.n_embd_head_k);

    ggml_tensor * blocks;
    if (nb <= budget) {
        // All complete blocks fit: no scoring or pooling is needed. Reuse
        // QSA's causal IDs and F32 accumulation even in the dense regime.
        // With <r tokens, dummy block 0 is invalid; the remainder supplies
        // the visible tokens. ggml tensors cannot have a zero-sized axis.
        const int64_t count = std::max<int64_t>(1, nb);
        blocks = ggml_cast(c, ggml_repeat_4d(c, ggml_arange(c, 0.0f, (float) count, 1.0f),
            count, T, 1, 1), GGML_TYPE_I32);
    } else {
        ggml_tensor * qi = qsa_indexer_queries(c, cur, L, w, positions);   // [idim, nih, T]
        if (gf && decode_recall_q && ws && ws->recall_q_row && ws->recall_q_row->ne[0] == T) {
            ggml_tensor * dst_2d = ggml_reshape_2d(c, decode_recall_q, idim * w.indexer_n_head, decode_recall_q->ne[2]);
            ggml_tensor * src_2d = ggml_reshape_2d(c, qi, idim * w.indexer_n_head, T);
            ggml_build_forward_expand(gf, ggml_set_rows(c, dst_2d, src_2d, ws->recall_q_row));
        }

        // Every caller passes packed rows (a view of the cache's pooled keys, or this graph's): the cast reads them
        // in place. A ggml_cont first copied every pooled key of the context once more per layer and step (9 MB and
        // 23 us at 70K tokens).
        GGML_ASSERT(pooled->ne[0] == idim && pooled->ne[1] * pooled->ne[2] == nb);
        ggml_tensor * keys = pooled->ne[2] == 1 && pooled->nb[1] == ggml_row_size(pooled->type, idim)
            ? ggml_view_2d(c, pooled, idim, nb, pooled->nb[1], 0)
            : ggml_reshape_2d(c, ggml_cont(c, pooled), idim, nb);
        ggml_tensor * comp16 = ggml_cast(c, keys, GGML_TYPE_F16);
        // Every head weighs 1.0: the loaded ones constant, or the same values built in the graph.
        ggml_tensor * hw = qsa_head_weights(c, w, T);
        const bool tokenwise = ws && ws->visibility;
        ggml_tensor * summed = tokenwise
            ? ggml_ds4_indexer_score_tokenwise(c, qi, hw, comp16, ws->visibility, (int) r)
            : ggml_ds4_indexer_score(c, qi, hw, comp16, (int) kv_start, (int) r);
        // A prompt over a pool scores causally and hides the paged-out chunks: top-k picks resident blocks.
        if (ws && ws->hide) summed = ggml_add_inplace(c, summed, ggml_view_1d(c, ws->hide, summed->ne[0], 0));
        blocks = tokenwise ? ggml_top_k_qsa(c, summed, ws->valid, ws->min_valid) : ggml_top_k(c, summed, (int) budget);
    }
    // The loader admits ratio 4 only and the cache keeps positions below 2^24,
    // the exact domain of the integer cell-id kernel.
    // A KVFlash pool maps the position-sorted ids to its rows, so the keys are read in the same order.
    ggml_tensor * qsa_pos = logical_pos ? logical_pos : ggml_view_1d(c, positions, T, 0);
    ggml_tensor * ids = ws && ws->chunk_rows
        ? ggml_qsa_decode_ids_paged(c, blocks, qsa_pos, (int) r, ws->chunk_rows, ws->chunk_tokens)
        : ggml_qsa_decode_ids(c, blocks, qsa_pos, (int) r);

    ggml_tensor * q3 = !packed && T == 1
        ? ggml_permute(c, Q, 0, 2, 1, 3)
        : ggml_cont(c, ggml_permute(c, Q, 0, 2, 1, 3));       // [D, T, Hq]
    // Only the packed prefill kernel needs contiguous F16 K/V; the per-query kernel reads the cache through its strides
    // (supporting F16 and Q8_0 directly), so decode must not copy or dequantize the visible prefix every token.
    ggml_tensor * Kc = packed
        ? (Kf->type != GGML_TYPE_F16 ? ggml_cast(c, Kf, GGML_TYPE_F16)
                                     : (!ggml_is_contiguous(Kf) ? ggml_cont(c, Kf) : Kf))
        : Kf;
    ggml_tensor * Vc = packed
        ? (Vf->type != GGML_TYPE_F16 ? ggml_cast(c, Vf, GGML_TYPE_F16)
                                     : (!ggml_is_contiguous(Vf) ? ggml_cont(c, Vf) : Vf))
        : Vf;
    ggml_tensor * attn = ggml_flash_attn_ext(c, q3, Kc, Vc, nullptr, qscale, 0.0f, 0.0f);
    attn->src[5] = ids;
    if (packed) {   // prefill kernel (T >= 128); the per-query decode kernel reads K/V rows by id
        attn->src[6] = qsa_pack_keys(c, Kc);
        attn->src[7] = qsa_pack_values(c, Vc);
    }
    ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
    return attn;
}

// QSA block ratio of the full-attention layers (0 when the model has no indexer).
static int64_t qsa_ratio(const Qwen4ExpWeights & w) {
    for (int il = 0; il < w.n_layer && il < (int) w.compress_ratios.size(); ++il) {
        if (w.layers[il].is_full_attention && w.compress_ratios[il] > 1) return w.compress_ratios[il];
    }
    return 0;
}

enum Qwen4ExpQsaMode { QSA_DENSE = 0, QSA_PREFILL = 1, QSA_DECODE = 2 };

// Multi-row prompt calls use F32-accumulating QSA even below the selection budget.
// Call with T=1 for verify, regardless of its batch width. T=1 keeps
// the original dense decode/stable graph there, and sparse decode beyond it.
// Verify rows follow the T=1 path, including its dense/sparse boundary and accumulation.
// A KVFlash pool keeps rows in slot order: a pool_qsa cache attends through QSA in a stable T=1/verify graph
// (`paged`: its workspace carries the chunk table) and in a prompt chunk (`pool_prompt`: the graph's chunk table);
// everything else attends densely over the pool.
static Qwen4ExpQsaMode qsa_mode(const Qwen4ExpWeights & w, const Qwen4ExpCache & cache, int64_t T, int64_t pos0,
                                bool enabled, bool paged = false, bool pool_prompt = false) {
    const int64_t r = qsa_ratio(w);
    if (cache.kvflash && !(cache.pool_qsa && ((paged && T == 1) || (pool_prompt && T > 1)))) return QSA_DENSE;
    if (!enabled || r <= 1 || cache.indexer_raw.empty() || !cache.indexer_raw[0]) return QSA_DENSE;
    if (w.indexer_head_size != 128 || w.indexer_n_head <= 0 || w.indexer_top_k % r != 0) return QSA_DENSE;
    const int64_t budget = w.indexer_top_k / r;
    const bool gqa_ok = (w.n_head == 12 * w.n_head_kv || w.n_head == 8 * w.n_head_kv);
    if (budget * r + (r - 1) > 2560 || !gqa_ok) return QSA_DENSE;
    if (T == 1 && ((pos0 + T) / r <= budget || pos0 + T > 262144)) return QSA_DENSE;
    if (T < 128) return pos0 + T <= 262144 ? QSA_DECODE : QSA_DENSE;
    if (cache.kvflash) return QSA_PREFILL;   // the pool's rows: a whole number of chunks, no padding
    const int64_t step = (r % 4 == 0) ? r : (r % 2 == 0 ? r * 2 : r * 4);
    const int64_t kv_pad = (pos0 + T + step - 1) / step * step;
    return kv_pad <= std::min<int64_t>(cache.attn_k[0]->ne[1], 262144) ? QSA_PREFILL : QSA_DENSE;
}

// Verify forward: row t attends exactly as a T=1 decode at pos0 + t would -- dense over that step's stable span with
// its mask, or QSA over the blocks complete at that position -- so a verified token keeps plain decode's numerics.
// A stable verify graph (qsa_ws) reads QSA rows through the T=1 graph's runtime inputs, one group per row.
struct Qwen4ExpAttnRow {
    Qwen4ExpQsaMode qsa       = QSA_DENSE;
    int64_t         span      = 0;         // dense: K/V span of the stable T=1 graph
    ggml_tensor *   mask      = nullptr;   // dense: [span, 1]
    ggml_tensor *   positions = nullptr;   // QSA: this row's M-RoPE positions
};

// A full-attention layer's prologue on the projections of its input rows: wq's interleaved [q | gate] halves of
// `qfull` (q RMS-normed per head), the RMS-normed keys and the values, with M-RoPE on q and the keys at `positions`.
// The single-sequence layer and the multi-slot rows share it.
struct Qwen4ExpAttnQkv {
    ggml_tensor * q = nullptr, * gate = nullptr, * k = nullptr, * v = nullptr;
};

static Qwen4ExpAttnQkv attn_qkv(ggml_context * c, const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                                ggml_tensor * qfull, ggml_tensor * kraw, ggml_tensor * vraw, ggml_tensor * positions) {
    const int64_t D = w.n_embd_head_k, Hq = w.n_head, Hk = w.n_head_kv, T = qfull->ne[1];
    const size_t qe = ggml_element_size(qfull);
    Qwen4ExpAttnQkv r;
    r.q = ggml_mul(c, ggml_rms_norm(c,
        ggml_view_3d(c, qfull, D, Hq, T, 2 * D * qe, 2 * D * Hq * qe, 0), w.rms_eps), L.q_norm);
    r.gate = ggml_cont_2d(c,
        ggml_view_3d(c, qfull, D, Hq, T, 2 * D * qe, 2 * D * Hq * qe, D * qe), D * Hq, T);
    r.k = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, kraw, D, Hk, T), w.rms_eps), L.k_norm);
    r.v = ggml_reshape_3d(c, vraw, D, Hk, T);
    int sections[4] = { w.rope_sections[0], w.rope_sections[1],
                        w.rope_sections[2], w.rope_sections[3] };
    r.q = ggml_rope_multi(c, r.q, positions, nullptr, w.rope_dimension_count, sections,
                          GGML_ROPE_TYPE_IMROPE, 0, w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    r.k = ggml_rope_multi(c, r.k, positions, nullptr, w.rope_dimension_count, sections,
                          GGML_ROPE_TYPE_IMROPE, 0, w.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return r;
}

ggml_tensor * build_full_attn(ggml_context * c, ggml_cgraph * gf, ggml_tensor * cur,
                              const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
                              ggml_tensor * k_cache, ggml_tensor * v_cache,
                              ggml_tensor * indexer_k, ggml_tensor * indexer_raw,
                              ggml_tensor * positions, ggml_tensor * mask, ggml_tensor * kv_row,
                              int64_t kv_len, int64_t pos0, int64_t ratio,
                              int64_t n_pooled, Qwen4ExpQsaMode qsa,
                              const std::vector<Qwen4ExpAttnRow> * rows = nullptr,
                              const Qwen4ExpDecodeWorkspace * qsa_ws = nullptr, bool kv_only = false,
                              bool last_only = false, int draft_window = 0,
                              // LUCE_Q4_INDEXER_RECALL: write the raw indexer keys by logical position rather than
                              // by kv_row, and copy this forward's indexer queries into `recall_q` ([idim, nih, >= T]).
                              bool raw_by_pos = false, ggml_tensor * recall_q = nullptr,
                              const Qwen4ExpQsaRow * pool_prompt = nullptr,
                              ggml_tensor * cur_q8 = nullptr,
                              ggml_tensor * decode_recall_q = nullptr,
                              ggml_tensor * logical_pos = nullptr,
                              ggml_tensor * qsa_block_pos = nullptr) {
    const int64_t D      = w.n_embd_head_k;   // 256
    const int64_t Hq     = w.n_head;          // 24
    const int64_t Hk     = w.n_head_kv;       // 2
    int64_t T            = cur->ne[1];

    // wq holds [q | gate] interleaved per head
    ggml_tensor * qfull = mm_q8(c, w.lora.get(), L.wq, cur, cur_q8);   // [2*D*Hq, T]
    const size_t  qe    = ggml_element_size(qfull);
    ggml_tensor * k_proj = mm_q8(c, w.lora.get(), L.wk, cur, cur_q8);
    ggml_tensor * v_proj = mm_q8(c, w.lora.get(), L.wv, cur, cur_q8);
    if (gf && T <= QWEN4EXP_MTP_MAX_VERIFY) {
        if (!kv_only) ggml_build_forward_expand(gf, qfull);
        ggml_build_forward_expand(gf, k_proj);
        ggml_build_forward_expand(gf, v_proj);
    }
    const Qwen4ExpAttnQkv qkv = attn_qkv(c, L, w, qfull, k_proj, v_proj, positions);
    ggml_tensor * Q = qkv.q, * gate = qkv.gate, * K = qkv.k, * V = qkv.v;

    if (kv_row) {
        // Graph-stable append: set_rows reads src0 strides directly (nb[0] == sizeof(float)).
        ggml_tensor * Krows = ggml_permute(c, K, 0, 2, 1, 3);
        ggml_tensor * Vrows = ggml_permute(c, V, 0, 2, 1, 3);
        ggml_tensor * Kwrite = ggml_set_rows(c, k_cache, Krows, kv_row);
        ggml_tensor * Vwrite = ggml_set_rows(c, v_cache, Vrows, kv_row);
        ggml_build_forward_expand(gf, Kwrite);
        ggml_build_forward_expand(gf, Vwrite);
        if (qsa != QSA_DENSE) {
            k_cache = Kwrite;
            v_cache = Vwrite;
        }
    } else {
        ggml_tensor * Kt = k_cache->type == GGML_TYPE_Q8_0
            ? ggml_permute(c, K, 0, 2, 1, 3)
            : ggml_permute(c, ggml_cast(c, K, k_cache->type), 0, 2, 1, 3);
        ggml_tensor * Vt = v_cache->type == GGML_TYPE_Q8_0
            ? ggml_permute(c, V, 0, 2, 1, 3)
            : ggml_permute(c, ggml_cast(c, V, v_cache->type), 0, 2, 1, 3);
        ggml_build_forward_expand(gf, ggml_cpy(c, Kt,
            ggml_view_3d(c, k_cache, D, T, Hk, k_cache->nb[1], k_cache->nb[2],
                         k_cache->nb[1] * (size_t) pos0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, Vt,
            ggml_view_3d(c, v_cache, D, T, Hk, v_cache->nb[1], v_cache->nb[2],
                         v_cache->nb[1] * (size_t) pos0)));
    }

    // A single MTP layer needs only these writes for prompt catch-up. Q/gate and
    // everything after attention have no cache consumers and are not in gf yet.
    if (kv_only) return nullptr;
    // A last-only mask is the final query's own row (a retained draft graph's K/V bucket).
    GGML_ASSERT(!last_only || !mask || mask->ne[1] == 1);
    if (last_only && T > 1) {
        // All retained pairs keep their original K/V projection width above.
        // Only the final query feeds the next proposal; its prefix is causal.
        GGML_ASSERT(qsa == QSA_DENSE && !rows && !indexer_raw);
        Q = ggml_view_3d(c, Q, D, Hq, 1, Q->nb[1], Q->nb[2], (T - 1) * Q->nb[2]);
        gate = ggml_view_2d(c, gate, D * Hq, 1, gate->nb[1], (T - 1) * gate->nb[1]);
        qfull = ggml_view_2d(c, qfull, qfull->ne[0], 1, qfull->nb[1], (T - 1) * qfull->nb[1]);
        T = 1;
    }
    // Session arm only: keep absolute RoPE/cache writes and restrict just the
    // draft query's visible K/V. Target calls always leave draft_window zero.
    const int64_t kv_start = draft_window > 0 ? std::max<int64_t>(0, kv_len - draft_window) : 0;
    GGML_ASSERT(!draft_window || (last_only && T == 1 && !mask && qsa == QSA_DENSE));

    // QSA rows read K/V by id: a KVFlash pool's ids are arena rows (any row of the pool), else positions in the bucket.
    const bool pool_ids = (qsa_ws && qsa_ws->chunk_rows) || (pool_prompt && qsa != QSA_DENSE);
    const int64_t qsa_span = pool_ids ? k_cache->ne[1] : qsa_ws ? qsa_ws->kv_bucket : 0;
    const int64_t kv_view = pool_ids && qsa != QSA_DENSE ? qsa_span : kv_len - kv_start;
    ggml_tensor * K_full = ggml_view_3d(c, k_cache, D, kv_view, Hk,
        k_cache->nb[1], k_cache->nb[2], kv_start * k_cache->nb[1]);
    ggml_tensor * V_full = ggml_view_3d(c, v_cache, D, kv_view, Hk,
        v_cache->nb[1], v_cache->nb[2], kv_start * v_cache->nb[1]);

    // Every token's raw indexer key goes to the cache, so blocks can be pooled whenever QSA first needs them.
    ggml_tensor * kraw = nullptr;
    if (indexer_raw) {
        kraw = mm(c, w.lora.get(), L.indexer_k_proj, cur);   // [idim, T]
        GGML_ASSERT(!raw_by_pos || logical_pos || (positions && positions->ne[0] == 4 * T));
        ggml_tensor * raw_rows = raw_by_pos
            ? (logical_pos ? logical_pos : ggml_view_1d(c, positions, T, 0))
            : kv_row;
        ggml_tensor * raw_write = raw_rows
            ? ggml_set_rows(c, indexer_raw, kraw, raw_rows)
            : ggml_cpy(c, kraw, ggml_view_2d(c, indexer_raw, kraw->ne[0], T, indexer_raw->nb[1],
                                             (size_t) pos0 * indexer_raw->nb[1]));
        ggml_build_forward_expand(gf, raw_write);
        if (qsa_ws) indexer_raw = raw_write;
    }
    if (recall_q) {
        GGML_ASSERT(T > 1 && T <= recall_q->ne[2] && recall_q->ne[0] == w.indexer_head_size && !last_only);
        ggml_build_forward_expand(gf, ggml_cpy(c, qsa_indexer_queries(c, cur, L, w, positions),
            ggml_view_3d(c, recall_q, recall_q->ne[0], recall_q->ne[1], T, recall_q->nb[1], recall_q->nb[2], 0)));
    }
    ggml_tensor * attn = nullptr;
    if (rows) {
        GGML_ASSERT((int64_t) rows->size() == T);
        int64_t n_after = 0;   // complete blocks visible to the last QSA row
        for (int64_t t = 0; t < T; ++t) if ((*rows)[t].qsa != QSA_DENSE) n_after = (pos0 + t + 1) / ratio;
        GGML_ASSERT(n_after == 0 || (kraw && indexer_k && ratio > 1));
        ggml_tensor * pooled = n_after == 0 ? nullptr : qsa_ws
            ? qsa_pooled_keys_stable(c, L, w, indexer_k, indexer_raw, *qsa_ws, T)
            : qsa_pooled_keys(c, gf, L, w, indexer_k, indexer_raw, kraw, pos0, ratio, n_pooled, n_after, qsa_block_pos);
        const bool at_once = qsa_ws && (*rows)[0].qsa != QSA_DENSE;
        if (at_once) {
            // Every row is QSA (rows only move away from the dense prefix): score, select and attend for all
            // rows at once. Each row keeps its T=1 arithmetic -- the batch-invariant indexer projection,
            // one-token scoring, the one-row top-k and the per-query attention kernel.
            const int64_t nb = qsa_ws->qsa_blocks;
            const Qwen4ExpQsaRow in = qsa_rows_all(c, *qsa_ws, T);
            ggml_tensor * Kr = ggml_view_3d(c, k_cache, D, qsa_span, Hk, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor * Vr = ggml_view_3d(c, v_cache, D, qsa_span, Hk, v_cache->nb[1], v_cache->nb[2], 0);
            attn = build_qsa_attn(c, cur, Q, Kr, Vr, L, w, ratio, positions, pos0,
                ggml_view_3d(c, pooled, pooled->ne[0], nb, 1, pooled->nb[1], pooled->nb[2], 0), nb, false, &in,
                gf, decode_recall_q, logical_pos);
        }
        for (int64_t t = 0; !at_once && t < T; ++t) {
            const Qwen4ExpAttnRow & row = (*rows)[t];
            ggml_tensor * q = ggml_view_3d(c, Q, D, Hq, 1, Q->nb[1], Q->nb[2], (size_t) t * Q->nb[2]);
            const int64_t span = row.qsa == QSA_DENSE ? row.span : qsa_ws ? qsa_span : pos0 + t + 1;
            ggml_tensor * Kr = ggml_view_3d(c, k_cache, D, span, Hk, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor * Vr = ggml_view_3d(c, v_cache, D, span, Hk, v_cache->nb[1], v_cache->nb[2], 0);
            ggml_tensor * a;
            if (row.qsa == QSA_DENSE) {
                // One query row: flash attention reads Q through its strides, so the permuted view needs no copy.
                a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), Kr, Vr, row.mask,
                    1.0f / std::sqrt((float) D), 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(a, GGML_PREC_F32);
            } else {
                const int64_t nb = qsa_ws ? qsa_ws->qsa_blocks : span / ratio;
                const Qwen4ExpQsaRow in = qsa_ws ? qsa_row(c, *qsa_ws, t, T) : Qwen4ExpQsaRow{};
                ggml_tensor * row_logical = logical_pos
                    ? ggml_view_1d(c, logical_pos, 1, (size_t) t * sizeof(int32_t)) : nullptr;
                a = build_qsa_attn(c, ggml_view_2d(c, cur, cur->ne[0], 1, cur->nb[1], (size_t) t * cur->nb[1]), q, Kr, Vr,
                    L, w, ratio, row.positions, pos0 + t,
                    ggml_view_3d(c, pooled, pooled->ne[0], nb, 1, pooled->nb[1], pooled->nb[2], 0), nb, false,
                    qsa_ws ? &in : nullptr, nullptr, nullptr, row_logical);
            }
            attn = attn ? ggml_concat(c, attn, a, 2) : a;
        }
    } else if (T > 1 && mask == nullptr && qsa == QSA_DENSE) {
        std::fprintf(stderr,
            "[qwen4exp] dense attention without a causal mask (T=%lld pos0=%lld)\n",
            (long long) T, (long long) pos0);
        std::abort();
    } else if (qsa != QSA_DENSE) {
        GGML_ASSERT(kraw && indexer_k && ratio > 1);
        const int64_t n_after = (pos0 + T) / ratio;   // complete blocks visible to the last query
        ggml_tensor * pooled = qsa_ws
            ? qsa_pooled_keys_stable(c, L, w, indexer_k, indexer_raw, *qsa_ws, T)
            : n_after > w.indexer_top_k / ratio
                ? qsa_pooled_keys(c, gf, L, w, indexer_k, indexer_raw, kraw, pos0, ratio, n_pooled, n_after, qsa_block_pos)
                : nullptr;
        if (pool_prompt) {
            // A pool's prompt chunk: ids are arena rows of the whole (zero-initialized) pool, so nothing is padded.
            attn = build_qsa_attn(c, cur, Q, K_full, V_full, L, w, ratio, positions, pos0, pooled, n_after,
                                  qsa == QSA_PREFILL, pool_prompt, nullptr, nullptr, logical_pos);
        } else if (qsa == QSA_PREFILL) {
            // Pad K/V to a multiple of lcm(4, ratio) for the packed prefill kernel.
            const int64_t qsa_step = (ratio % 4 == 0) ? ratio : (ratio % 2 == 0 ? ratio * 2 : ratio * 4);
            const int64_t kv_pad   = (kv_len + qsa_step - 1) / qsa_step * qsa_step;
            if (kv_pad != kv_len) {
                // WMMA loads whole four-key blocks: masked probabilities do
                // not protect against an unwritten NaN value (0 * NaN).
                const int64_t pad = kv_pad - kv_len;
                ggml_tensor * zero = ggml_reshape_3d(c, ggml_scale(c,
                    ggml_arange(c, 0.0f, (float) (D * pad * Hk), 1.0f), 0.0f), D, pad, Hk);
                for (auto * cache : { k_cache, v_cache }) {
                    ggml_build_forward_expand(gf, ggml_cpy(c, zero,
                        ggml_view_3d(c, cache, D, pad, Hk, cache->nb[1], cache->nb[2],
                                     (size_t) kv_len * cache->nb[1])));
                }
            }
            ggml_tensor * K_pad = (kv_pad != kv_len)
                ? ggml_view_3d(c, k_cache, D, kv_pad, Hk, k_cache->nb[1], k_cache->nb[2], 0) : K_full;
            ggml_tensor * V_pad = (kv_pad != kv_len)
                ? ggml_view_3d(c, v_cache, D, kv_pad, Hk, v_cache->nb[1], v_cache->nb[2], 0) : V_full;
            attn = build_qsa_attn(c, cur, Q, K_pad, V_pad, L, w, ratio, positions,
                                  pos0, pooled, n_after, true, nullptr, nullptr, nullptr, logical_pos);
        } else {
            const Qwen4ExpQsaRow in = qsa_ws ? qsa_row(c, *qsa_ws, 0, T) : Qwen4ExpQsaRow{};
            attn = build_qsa_attn(c, cur, Q, K_full, V_full, L, w, ratio, positions,
                                  pos0, pooled, qsa_ws ? qsa_ws->qsa_blocks : n_after, false, qsa_ws ? &in : nullptr,
                                  gf, decode_recall_q, logical_pos);
        }
    } else {
        // The padded cache tail is zero-initialized and excluded by the causal mask,
        // including during single-token decode.
        if (mask && mask->ne[0] != kv_len) {
            GGML_ASSERT(mask->ne[0] <= k_cache->ne[1] && mask->ne[0] <= v_cache->ne[1]);
            K_full = ggml_view_3d(c, k_cache, D, mask->ne[0], Hk, k_cache->nb[1], k_cache->nb[2], 0);
            V_full = ggml_view_3d(c, v_cache, D, mask->ne[0], Hk, v_cache->nb[1], v_cache->nb[2], 0);
        }
        // [D, T, Hq]; one query row needs no copy, as above.
        ggml_tensor * Qfa = T == 1 ? ggml_permute(c, Q, 0, 2, 1, 3) : ggml_cont(c, ggml_permute(c, Q, 0, 2, 1, 3));
        attn = ggml_flash_attn_ext(c, Qfa, K_full, V_full, mask,
            1.0f / std::sqrt((float) D), 0.0f, 0.0f);                       // [D, Hq, T, 1]
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);                  // match upstream's F32 acc
    }

    // sigmoid(gate) * attn written as F16 in one pass straight from the wq view (no CONT), read directly by wo's
    // Q8_0 -> F16 GEMM. Same product as below, so bit-exact.
    if (w.gfx1151 && ggml_backend_cuda_mmb_f16_input_ok(L.wo, T)) {
        ggml_tensor * gate3 = ggml_view_3d(c, qfull, D, Hq, T, 2 * D * qe, 2 * D * Hq * qe, D * qe);
        // Expanded first so the VIEW node does not sit between FLASH_ATTN_EXT and GATED_RMS_NORM_F16: the qsa3
        // prefill store folds the gate in only when the two are adjacent (LUCE_ATTN_FUSE_LEGACY=1 keeps them apart).
        ggml_build_forward_expand(gf, gate3);
        ggml_tensor * gated = ggml_gated_f16(c, attn, gate3);
        // The fused store still reads the attention operands (q, packed K/V, ids) while it writes `gated`; the
        // allocator frees them right after FLASH_ATTN_EXT and would hand their blocks to `gated`, which the
        // backend's memory-range check refuses. Holding them as extra (unread) operands keeps them live.
        const int held[] = { 0, 1, 2, 5, 6, 7 };   // q, K, V, ids, packed K, packed V
        for (int s = 0; s < 6; ++s) gated->src[3 + s] = attn->src[held[s]];
        return mm(c, w.lora.get(), L.wo, gated);
    }
    ggml_tensor * attn2 = ggml_reshape_2d(c, attn, D * Hq, T);
    attn2 = ggml_mul(c, attn2, ggml_sigmoid(c, gate));
    return mm(c, w.lora.get(), L.wo, attn2);
}

// ── Per-layer n-gram embedding (PLE) ────────────────────────────────────

// The PLE grouped norm: RMS_NORM over [n_embd, hc, T] then MUL by the gamma weight viewed [n_embd, hc]. The gamma
// view is expanded into the graph first so RMS_NORM and MUL are adjacent nodes and the backend fuses them (the fused
// kernel forms (scale * x) * gamma with the same two roundings). Visited as the MUL's operand the RESHAPE landed
// between them and the three sites per forward ran rms_norm_f32 + op_mul.
// LUCE_PLE_FUSE_LEGACY=1 keeps that order.
static bool ple_norm_mul_legacy() {
    static const bool v = [] { const char * e = std::getenv("LUCE_PLE_FUSE_LEGACY"); return e && std::atoi(e); }();
    return v;
}
static ggml_tensor * ple_grouped_norm(ggml_context * c, ggml_cgraph * gf, ggml_tensor * x, ggml_tensor * nw,
                                      int64_t n_embd, int64_t hc, int64_t T, float eps) {
    ggml_tensor * gamma = ggml_reshape_2d(c, nw, n_embd, hc);
    if (!ple_norm_mul_legacy()) ggml_build_forward_expand(gf, gamma);
    return ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, x, n_embd, hc, T), eps), gamma);
}

static ggml_tensor * build_ple_projected(ggml_context * c, ggml_cgraph * gf, ggml_tensor * hidden,
                                         ggml_tensor * key, ggml_tensor * value, const Qwen4ExpLayer & L,
                                         const Qwen4ExpWeights & w, ggml_tensor * ple_conv_state,
                                         ggml_tensor * spec_state = nullptr) {
    const int64_t n_embd = w.n_embd;
    const int64_t hc     = w.n_hc;
    const int64_t hc_dim = hc * n_embd;
    const int64_t T      = hidden->ne[2];
    const float   eps    = w.rms_eps;

    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * nw) { return ple_grouped_norm(c, gf, x, nw, n_embd, hc, T, eps); };

    key = grouped_norm(key, L.ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, L.ple_norm_query);

    ggml_tensor * s = ggml_sum_rows(c, ggml_mul(c, key, query));   // [1, hc, T]
    s = ggml_scale(c, s, 1.0f / std::sqrt((float) n_embd));
    ggml_tensor * mag = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, s), 1e-6f, INFINITY));
    ggml_tensor * ple_gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, s), mag));

    ggml_tensor * v3 = repeat_dim1(c,
        ggml_reshape_3d(c, value, n_embd, 1, T), hc);
    ggml_tensor * gated = ggml_mul(c, v3, ple_gate);

    ggml_tensor * normalized = ggml_reshape_2d(c,
        grouped_norm(ggml_reshape_2d(c, gated, hc_dim, T), L.ple_norm_conv), hc_dim, T);

    const int64_t kern = w.ple_conv_kernel;
    const int64_t dil  = w.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    ggml_tensor * norm_t = ggml_transpose(c, ggml_reshape_2d(c, normalized, hc_dim, T));
    ggml_tensor * ple_state = ggml_cont(c, ggml_reshape_3d(c, ple_conv_state, hist, hc_dim, 1));
    ggml_tensor * padded = ggml_concat(c, ple_state, norm_t, 0);

    ggml_build_forward_expand(gf, ggml_cpy(c,
        ggml_cont(c, ggml_view_3d(c, padded, hist, hc_dim, 1, padded->nb[1], padded->nb[2],
                                  (size_t) T * padded->nb[0])),
        ggml_reshape_3d(c, ple_conv_state, hist, hc_dim, 1)));
    for (int64_t t = 0; spec_state && t < T; ++t) {
        ggml_build_forward_expand(gf, ggml_cpy(c,
            ggml_cont(c, ggml_view_3d(c, padded, hist, hc_dim, 1, padded->nb[1], padded->nb[2], (t + 1) * padded->nb[0])),
            ggml_view_3d(c, spec_state, hist, hc_dim, 1, spec_state->nb[1], spec_state->nb[2],
                t * spec_state->nb[2])));
    }

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        const int64_t start = hist - (kern - 1 - k) * dil;
        ggml_tensor * shifted = ggml_cont(c, ggml_transpose(c,
            ggml_view_3d(c, padded, T, hc_dim, 1, padded->nb[1], padded->nb[2],
                         ggml_row_size(padded->type, start))));
        // The fused kernel runs at the first CONT and reads norm_t directly.
        // CONT ignores src[1], so use it as the allocator dependency edge.
        if (k == 0) shifted->src[1] = norm_t;
        ggml_tensor * wk = ggml_cont(c,
            ggml_view_2d(c, L.ple_conv1d, 1, hc_dim, L.ple_conv1d->nb[1],
                         k * L.ple_conv1d->nb[0]));
        wk = ggml_reshape_1d(c, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) wk = ggml_cast(c, wk, GGML_TYPE_F32);
        ggml_tensor * term = ggml_mul(c, shifted, wk);
        conv_out = conv_out ? ggml_add(c, conv_out, term) : term;
    }
    // silu's output is a fresh contiguous tensor (reshape asserts it): no CONT (it was a 169 MB copyBuffer at p4096).
    conv_out = ggml_reshape_3d(c, ggml_silu(c, conv_out), n_embd, hc, T);

    ggml_tensor * ple_out = ggml_add(c, hidden, ggml_add(c, gated, conv_out));
    // Expand now so the conv matcher sees a contiguous concat -> state -> taps -> silu subgraph.
    ggml_build_forward_expand(gf, ple_out);
    return ple_out;
}

// spec_state (verify forward): receives the conv history after each token.
ggml_tensor * build_ple(ggml_context * c, ggml_cgraph * gf, ggml_tensor * hidden,
                        ggml_tensor * ple_emb, const Qwen4ExpLayer & L,
                        const Qwen4ExpWeights & w, ggml_tensor * ple_conv_state,
                        ggml_tensor * spec_state = nullptr) {
    ggml_tensor * key   = mm(c, w.lora.get(), L.ple_key,   ple_emb);   // [hc_dim, T]
    ggml_tensor * value = mm(c, w.lora.get(), L.ple_value, ple_emb);   // [n_embd, T]
    return build_ple_projected(c, gf, hidden, key, value, L, w, ple_conv_state, spec_state);
}

static ggml_tensor * column(ggml_context * c, ggml_tensor * x, int s) {
    GGML_ASSERT(s >= 0 && s < x->ne[1]);
    return ggml_view_2d(c, x, x->ne[0], 1, x->nb[1], (size_t) s * x->nb[1]);
}

static ggml_tensor * build_linear_attn_projected(ggml_context * c, ggml_cgraph * gf,
        ggml_tensor * qkv, ggml_tensor * z, ggml_tensor * beta, ggml_tensor * alpha,
        const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
        ggml_tensor * ssm_state, ggml_tensor * conv_state) {
    const int64_t D = w.ssm_d_state, Hk = w.ssm_n_group;
    const int64_t Hv = w.linear_value_heads, d_in = w.ssm_d_inner;
    const int64_t kernel = w.ssm_d_conv;
    const int64_t conv_channels = 2 * Hk * D + d_in;
    const float eps = w.rms_eps;

    beta = ggml_sigmoid(c, ggml_reshape_4d(c, beta, 1, Hv, 1, 1));
    alpha = ggml_reshape_3d(c, alpha, Hv, 1, 1);
    alpha = ggml_softplus(c, ggml_add(c, alpha, L.ssm_dt_bias));
    ggml_tensor * gate = ggml_reshape_4d(c,
        ggml_mul(c, alpha, L.ssm_a), 1, Hv, 1, 1);

    ggml_tensor * hist = ggml_reshape_3d(c, conv_state, kernel - 1, conv_channels, 1);
    ggml_tensor * qkv_t = ggml_transpose(c, qkv);
    ggml_tensor * conv_input = ggml_concat(c, hist, qkv_t, 0);
    ggml_tensor * new_hist = ggml_view_3d(c, conv_input,
        kernel - 1, conv_channels, 1, conv_input->nb[1], conv_input->nb[2],
        conv_input->nb[0]);
    ggml_build_forward_expand(gf, ggml_cpy(c, new_hist,
        ggml_reshape_3d(c, conv_state, kernel - 1, conv_channels, 1)));

    ggml_tensor * conv_op = ggml_ssm_conv(c, conv_input, L.ssm_conv1d);
    // Preserve the fusion allocator dependency used by the single-sequence path.
    conv_op->src[3] = qkv_t;
    ggml_tensor * conv = ggml_silu(c, conv_op);
    const size_t esz = ggml_element_size(conv);
    const size_t tstride = (size_t) conv_channels * esz;
    ggml_tensor * q_raw = ggml_view_3d(c, conv, D, Hk, 1, D * esz, tstride, 0);
    ggml_tensor * k_raw = ggml_view_3d(c, conv, D, Hk, 1, D * esz, tstride, D * Hk * esz);
    ggml_tensor * q_c = ggml_scale(c, ggml_rms_norm(c, q_raw, eps / (float) D),
                                   1.0f / sqrtf((float) D));
    ggml_tensor * k_c = ggml_scale(c, ggml_rms_norm(c, k_raw, eps / (float) D),
                                   1.0f / sqrtf((float) D));
    ggml_tensor * v_c = ggml_view_3d(c, conv, D, Hv, 1, D * esz, tstride,
                                     2 * D * Hk * esz);
    ggml_tensor * state4 = ggml_reshape_4d(c, ssm_state, D, D, Hv, 1);
    ggml_tensor * gdn = ggml_gated_delta_net(c, q_c, k_c, v_c, gate, beta, state4);
    ggml_gated_delta_net_set_skip_intermediate(gdn, true);
    ggml_tensor * attn = ggml_view_4d(c, gdn, D, Hv, 1, 1,
        ggml_row_size(gdn->type, D), ggml_row_size(gdn->type, D * Hv),
        ggml_row_size(gdn->type, D * Hv), 0);
    ggml_tensor * new_state = ggml_view_4d(c, gdn, D, D, Hv, 1,
        ggml_row_size(gdn->type, D), ggml_row_size(gdn->type, D * D),
        ggml_row_size(gdn->type, D * D * Hv), ggml_row_size(gdn->type, D * Hv));
    ggml_build_forward_expand(gf, ggml_cpy(c, new_state, state4));
    ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, attn, eps), L.ssm_norm);
    ggml_tensor * out = ggml_mul(c, normed,
        ggml_sigmoid(c, ggml_reshape_4d(c, z, D, Hv, 1, 1)));
    return ggml_reshape_2d(c, out, d_in, 1);
}

// Every slot's one-token recurrence at once (slots with stacked recurrent
// state, see Qwen4ExpSlotStates): the conv history is gathered and written
// back by slot id and the recurrence updates each slot's slab in place. The
// gates, norms and output gate run over all rows; each row's arithmetic is
// build_linear_attn_projected's.
static ggml_tensor * build_linear_attn_slots(ggml_context * c, ggml_cgraph * gf,
        ggml_tensor * qkv, ggml_tensor * z, ggml_tensor * beta, ggml_tensor * alpha,
        const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
        ggml_tensor * ssm_states, ggml_tensor * conv_states, ggml_tensor * slot_ids) {
    const int64_t D = w.ssm_d_state, Hk = w.ssm_n_group;
    const int64_t Hv = w.linear_value_heads, d_in = w.ssm_d_inner;
    const int64_t kernel = w.ssm_d_conv;
    const int64_t conv_channels = 2 * Hk * D + d_in;
    const int64_t S = qkv->ne[1];
    const float eps = w.rms_eps;
    // In the graph first, so the conv's nodes below are consecutive: the HIP backend runs them as one launch
    // (GGML_CUDA_QN_GDN_CONV_SLOTS).
    ggml_build_forward_expand(gf, qkv);

    // As in a T=1 step, the recurrence applies sigmoid(beta) and softplus(alpha + dt_bias) * A to the raw projections
    // when the loader built [dt_bias | A] (the same expressions as the ops). Stacked p.ab yields strided 2D views
    // when S >= 2; when raw_gates is true we pass strided views via ggml_gated_delta_net_active_shared_gates to
    // avoid 2 * 36 * n_groups ggml_cont launches per decode step.
    const bool raw_gates = L.ssm_gate_ba != nullptr;
    const bool strided_gates = raw_gates && (!ggml_is_contiguous(beta) || !ggml_is_contiguous(alpha));
    ggml_tensor * gate;
    if (raw_gates) {
        if (strided_gates) {
            GGML_ASSERT(ggml_are_same_shape(beta, alpha) && ggml_are_same_stride(beta, alpha) &&
                        ggml_is_contiguous_rows(beta) && ggml_is_contiguous_rows(alpha));
            beta = ggml_view_4d(c, beta, 1, Hv, 1, S, beta->nb[0], beta->nb[1], beta->nb[1], 0);
            gate = ggml_view_4d(c, alpha, 1, Hv, 1, S, alpha->nb[0], alpha->nb[1], alpha->nb[1], 0);
        } else {
            beta = ggml_reshape_4d(c, beta, 1, Hv, 1, S);
            gate = ggml_reshape_4d(c, alpha, 1, Hv, 1, S);
        }
    } else {
        if (!ggml_is_contiguous(beta))  beta  = ggml_cont(c, beta);
        if (!ggml_is_contiguous(alpha)) alpha = ggml_cont(c, alpha);
        beta = ggml_sigmoid(c, ggml_reshape_4d(c, beta, 1, Hv, 1, S));
        alpha = ggml_softplus(c, ggml_add(c, ggml_reshape_3d(c, alpha, Hv, 1, S), L.ssm_dt_bias));
        gate = ggml_reshape_4d(c, ggml_mul(c, alpha, L.ssm_a), 1, Hv, 1, S);
    }

    const int64_t slab = (kernel - 1) * conv_channels;
    ggml_tensor * conv_all = ggml_reshape_2d(c, conv_states, slab, conv_states->ne[2]);
    ggml_tensor * hist = ggml_reshape_3d(c, ggml_get_rows(c, conv_all, slot_ids), kernel - 1, conv_channels, S);
    ggml_tensor * qkv_t = ggml_transpose(c, ggml_reshape_3d(c, qkv, conv_channels, 1, S));
    ggml_tensor * conv_input = ggml_concat(c, hist, qkv_t, 0);
    ggml_tensor * new_hist = ggml_cont(c, ggml_view_3d(c, conv_input, kernel - 1, conv_channels, S,
        conv_input->nb[1], conv_input->nb[2], conv_input->nb[0]));
    ggml_build_forward_expand(gf, ggml_set_rows(c, conv_all, ggml_reshape_2d(c, new_hist, slab, S), slot_ids));

    ggml_tensor * conv_op = ggml_ssm_conv(c, conv_input, L.ssm_conv1d);
    // The fused launch reads qkv until it writes the conv and the norm: SSM_CONV and SCALE ignore these sources, so
    // they are the allocator's lifetime edges for that read.
    conv_op->src[3] = qkv_t;
    ggml_tensor * conv = ggml_silu(c, conv_op);   // [C, 1, S]
    const size_t esz = ggml_element_size(conv);
    // q and k are adjacent in the conv output: one norm and one scale over both, the same per-row math.
    ggml_tensor * qk_c = ggml_scale(c, ggml_rms_norm(c, ggml_view_4d(c, conv, D, 2 * Hk, 1, S, D * esz, conv->nb[1],
        conv->nb[2], 0), eps / (float) D), 1.0f / sqrtf((float) D));
    qk_c->src[1] = qkv_t;
    ggml_build_forward_expand(gf, qk_c);
    ggml_tensor * q_c = ggml_view_4d(c, qk_c, D, Hk, 1, S, qk_c->nb[1], qk_c->nb[2], qk_c->nb[3], 0);
    ggml_tensor * k_c = ggml_view_4d(c, qk_c, D, Hk, 1, S, qk_c->nb[1], qk_c->nb[2], qk_c->nb[3], Hk * qk_c->nb[1]);
    ggml_tensor * v_c = ggml_view_4d(c, conv, D, Hv, 1, S, D * esz, conv->nb[1], conv->nb[2], 2 * D * Hk * esz);
    ggml_tensor * gdn = strided_gates
        ? ggml_gated_delta_net_active_shared_gates(c, q_c, k_c, v_c, gate, beta, ssm_states, slot_ids)
        : ggml_gated_delta_net_active_inplace(c, q_c, k_c, v_c, gate, beta, ssm_states, slot_ids);
    if (raw_gates) ggml_gated_delta_net_set_raw_gates(gdn, L.ssm_gate_ba);
    ggml_gated_delta_net_set_skip_intermediate(gdn, true);
    ggml_build_forward_expand(gf, gdn);
    ggml_tensor * attn = ggml_view_4d(c, gdn, D, Hv, 1, S,
        ggml_row_size(gdn->type, D), ggml_row_size(gdn->type, D * Hv),
        ggml_row_size(gdn->type, D * Hv), 0);
    ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, attn, eps), L.ssm_norm);
    ggml_tensor * out = ggml_mul(c, normed, ggml_sigmoid(c, ggml_reshape_4d(c, z, D, Hv, 1, S)));
    return ggml_reshape_2d(c, out, d_in, S);
}

// Every slot's one-token attention against its own cache. The norms, M-RoPE,
// indexer projection and output gate run once over all rows (row-wise, so
// each row's arithmetic is the single-row graph's); the K/V writes and the
// attention itself stay per slot. `positions` holds the rows' M-RoPE sections,
// `kv_rows` each slot's K/V row, so the graph is stable across steps. A slot
// with QSA inputs (`qsa[s]`, see build_slot_qsa) attends like a stable T=1 QSA
// decode (its runtime inputs, a K/V bucket and its own [4] positions); the
// others attend densely over `spans[s]` behind `masks[s]`.
static ggml_tensor * build_full_attn_slots(ggml_context * c, ggml_cgraph * gf,
        ggml_tensor * qfull, ggml_tensor * kraw, ggml_tensor * vraw, ggml_tensor * cur,
        ggml_tensor * positions, ggml_tensor * const * masks, ggml_tensor * const * kv_rows,
        const int64_t * spans, const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, int fi, bool indexer, const Qwen4ExpDecodeWorkspace * qsa,
        ggml_tensor * logical_pos = nullptr) {
    const int64_t D = w.n_embd_head_k, Hq = w.n_head, Hk = w.n_head_kv;
    const int64_t S = qfull->ne[1];
    // Like dense solo, retain raw keys and leave pooling/indexer_blocks lazy until QSA runs.
    ggml_tensor * keys = indexer && caches[0]->indexer_raw[(size_t) fi]
        ? mm(c, w.lora.get(), L.indexer_k_proj, cur) : nullptr;
    // With KVFlash + pool_qsa, indexer_raw is position-indexed (`logical_pos`) while attn_k/v are slot-indexed.
    GGML_ASSERT(!keys || !caches[0]->kvflash || caches[0]->pool_qsa);
    const Qwen4ExpAttnQkv qkv = attn_qkv(c, L, w, qfull, kraw, vraw, positions);
    ggml_tensor * q = qkv.q, * gate = qkv.gate, * k = qkv.k, * v = qkv.v;
    ggml_tensor * qfa = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));   // [D, S, Hq]
    ggml_tensor * rows = nullptr;
    for (int s = 0; s < S; ++s) {
        const Qwen4ExpCache & cache = *caches[s];
        ggml_tensor * k_cache = cache.attn_k[(size_t) fi];
        ggml_tensor * v_cache = cache.attn_v[(size_t) fi];
        ggml_tensor * raw_row = cache.kvflash
            ? (logical_pos ? ggml_view_1d(c, logical_pos, 1, (size_t) s * sizeof(int32_t))
                           : ggml_view_1d(c, positions, 1, (size_t) s * sizeof(int32_t)))
            : kv_rows[s];
        ggml_tensor * raw = keys ? ggml_set_rows(c, cache.indexer_raw[(size_t) fi], column(c, keys, s), raw_row) : nullptr;
        if (raw) ggml_build_forward_expand(gf, raw);
        // One row's [D, Hk] is already the [D, 1, Hk] layout the cache rows take.
        ggml_tensor * krow = ggml_reshape_3d(c, ggml_view_2d(c, k, D, Hk, k->nb[1], s * k->nb[2]), D, 1, Hk);
        ggml_tensor * vrow = ggml_reshape_3d(c, ggml_view_2d(c, v, D, Hk, v->nb[1], s * v->nb[2]), D, 1, Hk);
        ggml_tensor * kw = ggml_set_rows(c, k_cache, krow, kv_rows[s]);
        ggml_tensor * vw = ggml_set_rows(c, v_cache, vrow, kv_rows[s]);
        ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, vw);
        ggml_tensor * attn;
        if (qsa[s].qsa_blocks >= 0) {
            // As the stable T=1 QSA graph: the writes are the attention's and pooling's sources.
            const Qwen4ExpDecodeWorkspace & ws = qsa[s];
            GGML_ASSERT(raw && cache.indexer_k[(size_t) fi]);
            const Qwen4ExpQsaRow in = qsa_row(c, ws, 0, 1);
            ggml_tensor * pooled = qsa_pooled_keys_stable(c, L, w, cache.indexer_k[(size_t) fi], raw, ws, 1);
            const int64_t qsa_span = ws.chunk_rows ? kw->ne[1] : ws.kv_bucket;
            attn = build_qsa_attn(c, column(c, cur, s),
                ggml_view_3d(c, q, D, Hq, 1, q->nb[1], q->nb[2], s * q->nb[2]),
                ggml_view_3d(c, kw, D, qsa_span, Hk, kw->nb[1], kw->nb[2], 0),
                ggml_view_3d(c, vw, D, qsa_span, Hk, vw->nb[1], vw->nb[2], 0),
                L, w, qsa_ratio(w), ws.positions, 0, pooled, ws.qsa_blocks, false, &in, gf,
                (ws.recall_q_row && fi < (int) cache.recall_q.size()) ? cache.recall_q[(size_t) fi] : nullptr,
                ws.logical_pos);
        } else {
            const int64_t span = spans[s];
            ggml_tensor * kfull = ggml_view_3d(c, k_cache, D, span, Hk, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor * vfull = ggml_view_3d(c, v_cache, D, span, Hk, v_cache->nb[1], v_cache->nb[2], 0);
            ggml_tensor * qs = ggml_view_3d(c, qfa, D, 1, Hq, qfa->nb[1], qfa->nb[2], s * qfa->nb[1]);
            attn = ggml_flash_attn_ext(c, qs, kfull, vfull, masks[s], 1.0f / sqrtf((float) D), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
        }
        attn = ggml_reshape_2d(c, attn, D * Hq, 1);
        rows = rows ? ggml_concat(c, rows, attn, 1) : attn;
    }
    return ggml_mul(c, rows, ggml_sigmoid(c, gate));
}

static ggml_tensor * build_ple_row(ggml_context * c, ggml_cgraph * gf,
        ggml_tensor * hidden, ggml_tensor * key, ggml_tensor * value,
        const Qwen4ExpLayer & L, const Qwen4ExpWeights & w, ggml_tensor * state) {
    const int64_t n_embd = w.n_embd, hc = w.n_hc, hc_dim = n_embd * hc;
    const float eps = w.rms_eps;
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * nw) { return ple_grouped_norm(c, gf, x, nw, n_embd, hc, 1, eps); };
    key = grouped_norm(key, L.ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, L.ple_norm_query);
    ggml_tensor * score = ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, key, query)),
                                     1.0f / sqrtf((float) n_embd));
    ggml_tensor * mag = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, score), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, score), mag));
    ggml_tensor * gated = ggml_mul(c, ggml_repeat_4d(c,
        ggml_reshape_3d(c, value, n_embd, 1, 1), n_embd, hc, 1, 1), gate);
    ggml_tensor * normalized = grouped_norm(
        ggml_reshape_2d(c, gated, hc_dim, 1), L.ple_norm_conv);
    const int64_t kern = w.ple_conv_kernel, dil = w.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;
    ggml_tensor * norm_t = ggml_transpose(c, ggml_reshape_2d(c, normalized, hc_dim, 1));
    ggml_tensor * padded = ggml_concat(c,
        ggml_cont(c, ggml_reshape_2d(c, state, hist, hc_dim)), norm_t, 0);
    ggml_build_forward_expand(gf, ggml_cpy(c,
        ggml_cont(c, ggml_view_2d(c, padded, hist, hc_dim, padded->nb[1], padded->nb[0])),
        ggml_reshape_2d(c, state, hist, hc_dim)));
    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        const int64_t start = hist - (kern - 1 - k) * dil;
        // `padded` is [time, features] with time contiguous. Mirror the solo
        // path's [T, features] view then transpose so each feature reads the
        // selected time tap; a direct [features, 1] view would walk adjacent
        // time values instead of the strided feature row.
        ggml_tensor * shifted = ggml_cont(c, ggml_transpose(c,
            ggml_view_3d(c, padded, 1, hc_dim, 1, padded->nb[1], padded->nb[2],
                         ggml_row_size(padded->type, start))));
        if (k == 0) shifted->src[1] = norm_t;
        ggml_tensor * wk = ggml_reshape_1d(c, ggml_cont(c,
            ggml_view_2d(c, L.ple_conv1d, 1, hc_dim, L.ple_conv1d->nb[1],
                         k * L.ple_conv1d->nb[0])), hc_dim);
        if (wk->type != GGML_TYPE_F32) wk = ggml_cast(c, wk, GGML_TYPE_F32);
        ggml_tensor * term = ggml_mul(c, shifted, wk);
        conv_out = conv_out ? ggml_add(c, conv_out, term) : term;
    }
    conv_out = ggml_reshape_3d(c, ggml_silu(c, conv_out), n_embd, hc, 1);
    return ggml_add(c, hidden, ggml_add(c, gated, conv_out));
}

}  // namespace

Qwen4ExpInputs qwen4exp_prepare_inputs(const Qwen4ExpWeights & w,
        const int32_t * tokens, int n_tokens, const std::vector<int32_t> & ple_prev) {
    Qwen4ExpInputs res;
    if (!tokens || n_tokens <= 0) return res;
    auto & emb = res.emb;
    emb.resize((size_t) w.n_embd * n_tokens);
    if (!w.embedder.embed(tokens, n_tokens, emb.data())) {
        std::fprintf(stderr, "[qwen4exp] cpu embedding failed\n");
        return res;
    }

    const bool has_ple = !w.ple_layer_ids.empty() && w.ple_reader.available();
    const int64_t ple_heads = w.ple_n_heads;
    std::vector<int32_t> ple_rows(has_ple ? (size_t) ple_heads * n_tokens : 0);
    auto & ple_data = res.ple;
    ple_data.resize(has_ple ? (size_t) w.ple_head_dim * ple_heads * n_tokens : 0);
    if (has_ple) {
        const int64_t ng = w.ple_ngram_size;
        std::vector<int32_t> seq = ple_prev;
        seq.insert(seq.end(), tokens, tokens + n_tokens);
        const int64_t base = (int64_t) ple_prev.size();
        for (int64_t i = 0; i < n_tokens; ++i) {
            const int64_t pos = base + i;
            std::vector<uint64_t> ctx(ng);
            ctx[0] = (uint64_t) tokens[i];
            bool cut = false;
            for (int64_t s = 1; s < ng; ++s) {
                if (cut || pos - s < 0) { ctx[s] = (uint64_t) w.ple_eos_token_id; cut = true; }
                else {
                    const int32_t t = seq[(size_t) (pos - s)];
                    if (t < 0 || t == w.ple_eos_token_id) cut = true;
                    ctx[s] = cut ? (uint64_t) w.ple_eos_token_id : (uint64_t) t;
                }
            }
            for (int64_t n = 2; n <= ng; ++n) {
                uint64_t mixed = ctx[0] * w.ple_layer_multipliers[0];
                for (int64_t j = 1; j < n; ++j) {
                    mixed ^= ctx[j] * w.ple_layer_multipliers[(size_t) j];
                }
                const int64_t head_base = (n - 2) * w.ple_heads_per_ngram;
                for (int64_t q = 0; q < w.ple_heads_per_ngram; ++q) {
                    const int64_t h = head_base + q;
                    const int64_t row = (int64_t) (mixed % (uint64_t) w.ple_head_vocab_sizes[h]) +
                                        w.ple_head_offsets[h];
                    ple_rows[(size_t) (i * ple_heads + h)] = (int32_t) row;
                }
            }
        }
        if (!w.ple_reader.gather(ple_rows.data(), (int64_t) ple_rows.size(), ple_data.data())) {
            std::fprintf(stderr, "[qwen4exp] PLE gather failed\n");
            return res;
        }
        const size_t keep = (size_t) std::min<int64_t>(ng - 1, n_tokens + (int64_t) ple_prev.size());
        std::vector<int32_t> next;
        next.reserve(keep);
        const size_t total = ple_prev.size() + (size_t) n_tokens;
        for (size_t k = total - keep; k < total; ++k) {
            next.push_back(k < ple_prev.size() ? ple_prev[k] : tokens[k - ple_prev.size()]);
        }
        res.ple_prev = std::move(next);
    }

    res.ok = true;
    return res;
}

// Split mode placement: the routed experts, and the attention of layers whose cache rows live there, on the expert
// device; every other node and the graph inputs on the target. Left unpinned, the scheduler places a node after its
// graph-order neighbour, often an expert split, and keeps graph inputs on the CPU, copying them to each split that
// reads them; a strided view of an input (MTP prefill's per-block positions) cannot be copied as one span.
static void qwen4exp_pin_split(ggml_backend_sched_t sched, ggml_cgraph * gf, ggml_backend_t target,
                               ggml_backend_t expert, const std::vector<ggml_tensor *> & expert_nodes) {
    const std::unordered_set<const ggml_tensor *> on_expert(expert_nodes.begin(), expert_nodes.end());
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        for (ggml_tensor * src : node->src) {
            for (ggml_tensor * t = src; t; t = t->view_src) {
                if ((t->flags & GGML_TENSOR_FLAG_INPUT) && !t->buffer) {
                    ggml_backend_sched_set_tensor_backend(sched, t, target);
                }
            }
        }
        const bool view = node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                          node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
        if (on_expert.count(node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, expert);
        } else if (!view && ggml_backend_supports_op(target, node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, target);
        }
    }
}

// The LM head's logits of `x` (a decode step, a verify, a prompt chunk's last row, the batched decode's slots). In
// split mode with the head's last rows on the expert device (Qwen4ExpWeights::output_tail) that device computes their
// logits while the target computes the others, and the target joins them in row order. Both products run the RDNA4
// Q8_0 matvec (ggml_backend_cuda_mul_mat_rdna4_rows), so each logit keeps the bits of the one product: at one column
// or batch-invariant ones, as every verify and batched decode runs. Wider products take other kernels per device.
static ggml_tensor * build_lm_head(ggml_context * ctx, ggml_cgraph * gf, const Qwen4ExpWeights & w, ggml_tensor * x,
                                   std::vector<ggml_tensor *> * expert_nodes) {
    const int64_t kMatvecCols = (w.output->type == GGML_TYPE_Q8_0) ? 8 : 16;
    if (!expert_nodes || !w.output_tail || x->ne[1] > kMatvecCols || ggml_nrows(x) != x->ne[1] ||
        (w.lora && w.lora->has(w.output))) {
        return lora_mul_mat(ctx, w.lora.get(), w.output, x);
    }
    const int64_t head_rows = w.output->ne[1] - w.output_tail->ne[1];
    // Queued first, so the expert device starts on its rows before the target queues its own.
    const bool q8_rdna4 = (w.output->type == GGML_TYPE_Q8_0);
    ggml_tensor * tail = ggml_mul_mat(ctx, w.output_tail, x);
    if (q8_rdna4) ggml_backend_cuda_mul_mat_rdna4_rows(tail);
    expert_nodes->push_back(tail);
    ggml_build_forward_expand(gf, tail);
    ggml_tensor * head_rows_w = ggml_view_2d(ctx, w.output, w.output->ne[0], head_rows, w.output->nb[1], 0);
    ggml_tensor * head = ggml_mul_mat(ctx, head_rows_w, x);
    if (q8_rdna4) ggml_backend_cuda_mul_mat_rdna4_rows(head);
    return ggml_concat(ctx, head, tail, 0);
}

// Pipelined split prefill: a prompt chunk as consecutive sub-chunks (streams),
// each built exactly like a chunk of its own, whose layers interleave in the
// graph so the expert device runs one stream's routed experts while the target
// runs the other's attention.
struct Qwen4ExpStream {
    int64_t T = 0, pos0 = 0, layer_T = 0;
    Qwen4ExpQsaMode qsa = QSA_DENSE;
    int n_pooled = 0;
    int qsa_block_end = 0;
    ggml_tensor * inp_emb = nullptr, * positions = nullptr, * mask = nullptr, * ple_in = nullptr;
    ggml_tensor * kv_row = nullptr;   // KVFlash: the rows its positions are written to
    ggml_tensor * logical_pos = nullptr;
    ggml_tensor * qsa_block_pos = nullptr;
    ggml_tensor * res_hc = nullptr, * xn_next = nullptr, * inject = nullptr, * routed = nullptr;
    Qwen4ExpMoeRoute route;
    bool done = false;   // the first stream skips the last layer's FFN (no output rows)
    // The last layer's attention output, every row, for the MTP hidden.
    ggml_tensor * last_cur = nullptr, * last_inject = nullptr, * last_res = nullptr;
};

// The attention inputs of a run of layers: the whole forward's, or one stream's. kv_len is the K/V rows attended
// (qwen4exp_attn_rows); kv_row, when set, the rows the positions are written to (stable graphs, KVFlash), else
// rows pos0 onward.
struct Qwen4ExpLayerInputs {
    int64_t pos0 = 0, kv_len = 0;
    int n_pooled = 0;
    Qwen4ExpQsaMode qsa = QSA_DENSE;
    ggml_tensor * positions = nullptr, * mask = nullptr, * ple_in = nullptr, * kv_row = nullptr;
    ggml_tensor * logical_pos = nullptr, * qsa_block_pos = nullptr;
};

// A layer's attention output, injection and residual, every row: the MTP hidden's FFN half runs on them.
struct Qwen4ExpBranch {
    ggml_tensor * cur = nullptr, * inject = nullptr, * res = nullptr;
};

// The per-layer pieces of a forward graph. The single-stream layers and each stream of a pipelined prompt chunk are
// built from them.
struct Qwen4ExpLayerBuilder {
    ggml_context * ctx;
    ggml_cgraph * gf;
    const Qwen4ExpWeights & w;
    Qwen4ExpCache & cache;
    bool verify, split, has_ple;
    bool hcb = false;   // fused GGML_OP_HC_BOUNDARY decode/verify boundaries (single-GPU T <= 8)
    std::vector<ggml_tensor *> & expert_nodes;          // split mode: pinned to the expert device
    const std::vector<Qwen4ExpAttnRow> * rows = nullptr;   // verify: each row's T=1 attention inputs
    const Qwen4ExpDecodeWorkspace * qsa_ws = nullptr;   // stable QSA: the graph's runtime QSA inputs
    const Qwen4ExpQsaRow * pool_prompt = nullptr;       // a prompt chunk's QSA over a pool: chunk table and block hide
    std::vector<ggml_tensor *> * spec_log = nullptr;    // verify: receives each linear layer's replay log
    std::vector<int> lin_idx, full_idx, ple_idx;        // per layer: its index among the linear, full and PLE layers
    Qwen4ExpReadAhead read_ahead;                       // split decode and verify: the expert device's read-ahead

    Qwen4ExpLayerBuilder(ggml_context * ctx, ggml_cgraph * gf, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                         bool verify, bool split, bool has_ple, std::vector<ggml_tensor *> & expert_nodes)
        : ctx(ctx), gf(gf), w(w), cache(cache), verify(verify), split(split), has_ple(has_ple),
          expert_nodes(expert_nodes), lin_idx(w.n_layer, -1), full_idx(w.n_layer, -1), ple_idx(w.n_layer, -1) {
        for (size_t i = 0; i < cache.linear_layer_ids.size(); ++i) lin_idx[cache.linear_layer_ids[i]] = (int) i;
        for (size_t i = 0; i < cache.full_layer_ids.size(); ++i)   full_idx[cache.full_layer_ids[i]] = (int) i;
        for (size_t i = 0; i < cache.ple_layer_ids.size(); ++i)    ple_idx[cache.ple_layer_ids[i]] = (int) i;
    }

    // Layer il + 1 starts with PLE, so layer il's output cannot be fused with its attention norm.
    bool next_is_ple(int il) const { return il + 1 < w.n_layer && w.layers[il + 1].is_ple && has_ple; }

    // Pin every non-view, non-input tensor created by `build` to `expert_backend` when `remote` is true.
    template<class Build> ggml_tensor * on_remote(bool remote, Build build) {
        if (!remote) return build();
        ggml_tensor * last = nullptr;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) last = t;
        ggml_tensor * out = build();
        for (ggml_tensor * t = last ? ggml_get_next_tensor(ctx, last) : ggml_get_first_tensor(ctx); t;
             t = ggml_get_next_tensor(ctx, t)) {
            // Views stay with their source, as qwen4exp_pin_split leaves them; inputs stay on the target.
            const bool view = t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                              t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
            if (!view && !(t->flags & GGML_TENSOR_FLAG_INPUT)) expert_nodes.push_back(t);
        }
        return out;
    }

    // Full-attention layer `fi`'s attention, from its input projections through the output projection: with its
    // cache rows on the expert device (Qwen4ExpCache::remote), every node `build` adds runs there, beside those rows
    // and the layer's weights (move_qwen4exp_attention); only the input and the output cross.
    template<class Build> ggml_tensor * on_cache_device(int fi, Build build) {
        return on_remote(cache.remote(fi), build);
    }

    // The HC mix into layer il's attention input, from the previous layer's fused norm when xn_next holds it
    // (consumed), or via GGML_OP_HC_BOUNDARY when hcb is active. `inject` receives the mix's injection.
    ggml_tensor * attn_input(int il, ggml_tensor *& res_hc, ggml_tensor *& xn_next, ggml_tensor *& inject,
                             HcPending * pend = nullptr, ggml_tensor ** cur_q8 = nullptr) {
        const Qwen4ExpLayer & L = w.layers[il];
        if (hcb) {
            HcPending empty;
            HcPending & p = pend ? *pend : empty;
            xn_next = nullptr;
            return hc_boundary(ctx, p, res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject,
                               &inject, cur_q8, w.rms_eps);
        }
        if (cur_q8) *cur_q8 = nullptr;
        ggml_tensor * cur = xn_next != nullptr
            ? hc_mix_from_xn(ctx, gf, xn_next, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, &inject, w.n_embd, w.n_hc, w.lora.get())
            : hc_mix(ctx, gf, res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, &inject,
                     w.n_embd, w.n_hc, w.rms_eps, w.lora.get());
        xn_next = nullptr;
        return cur;
    }

    // Attention half of layer il: PLE, the HC mix into the attention input (attn_input), and the attention.
    ggml_tensor * attn_half(int il, const Qwen4ExpLayerInputs & b, ggml_tensor *& res_hc, ggml_tensor *& xn_next,
                            ggml_tensor *& inject, HcPending * pend = nullptr) {
        const Qwen4ExpLayer & L = w.layers[il];
        if (L.is_ple && has_ple) {
            res_hc = build_ple(ctx, gf, res_hc, b.ple_in, L, w, cache.ple_conv_state[ple_idx[il]],
                               verify ? cache.spec_ple : nullptr);
            xn_next = nullptr;   // PLE changed the residual; the norm must rerun
        }
        ggml_tensor * cur_q8 = nullptr;
        ggml_tensor * cur = attn_input(il, res_hc, xn_next, inject, pend, &cur_q8);
        if (L.is_full_attention) {
            const int fi = full_idx[il];
            if (cache.remote(fi) && inject) ggml_build_forward_expand(gf, inject);
            return on_cache_device(fi, [&] {
                return build_full_attn(ctx, gf, cur, L, w,
                                       cache.attn_k[fi], cache.attn_v[fi], cache.indexer_k[fi],
                                       w.qsa ? cache.indexer_raw[fi] : nullptr,
                                       b.positions, b.mask, b.kv_row, b.kv_len, b.pos0,
                                       il < (int) w.compress_ratios.size() ? w.compress_ratios[il] : 0,
                                       b.n_pooled, b.qsa, rows, qsa_ws, false, false, 0,
                                       /*raw_by_pos=*/cache.kvflash != nullptr,
                                       cache.recall_capture  // append after the rows earlier tail forwards wrote
                                           ? ggml_view_3d(ctx, cache.recall_q[fi], cache.recall_q[fi]->ne[0],
                                                          cache.recall_q[fi]->ne[1],
                                                          cache.recall_q[fi]->ne[2] - cache.recall_q_n,
                                                          cache.recall_q[fi]->nb[1], cache.recall_q[fi]->nb[2],
                                                          (size_t) cache.recall_q_n * cache.recall_q[fi]->nb[2])
                                           : nullptr, pool_prompt, cur_q8,
                                       (qsa_ws && qsa_ws->recall_q_row && fi < (int) cache.recall_q.size())
                                           ? cache.recall_q[fi] : nullptr,
                                       b.logical_pos, b.qsa_block_pos);
            });
        }
        const int li = lin_idx[il];
        return build_linear_attn(ctx, gf, cur, L, w, cache.ssm_state[li], cache.conv_state[li],
                                 verify ? cache.spec_slot0 : nullptr,
                                 verify ? &spec_log->at((size_t) li) : nullptr,
                                 verify ? cache.spec_conv[li] : nullptr, cur_q8);
    }

    // The last layer's FFN runs on the output row only. Upstream selects output rows before the final HC/FFN, so its
    // quantized matmuls dispatch with one token (MMV rather than MMQ); this reuses that selection after all attention
    // cache writes. Earlier rows have no remaining stateful consumers.
    void last_row(ggml_tensor *& cur, ggml_tensor *& inject, ggml_tensor *& res_hc, int64_t rows_T) {
        cur = ggml_view_2d(ctx, cur, w.n_embd, 1, cur->nb[1], (rows_T - 1)*cur->nb[1]);
        inject = ggml_view_2d(ctx, inject, inject->ne[0], 1, inject->nb[1], (rows_T - 1)*inject->nb[1]);
        res_hc = ggml_view_3d(ctx, res_hc, w.n_embd, w.n_hc, 1,
                              res_hc->nb[1], res_hc->nb[2], (rows_T - 1)*res_hc->nb[2]);
    }

    // HC combine of the attention output into the FFN norm, and the HC mix into the MoE input.
    ggml_tensor * ffn_input(int il, ggml_tensor * cur, ggml_tensor *& inject, ggml_tensor *& res_hc, int64_t layer_T) {
        const Qwen4ExpLayer & L = w.layers[il];
        if (hcb) {
            HcPending p{ inject, cur };
            return hc_boundary(ctx, p, res_hc, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject,
                               &inject, nullptr, w.rms_eps);
        }
        ggml_tensor * ffn_fused = hc_combine_norm(ctx, inject, res_hc, cur,
            L.hc_ffn_norm, w.n_embd, w.n_hc, layer_T, w.rms_eps);
        res_hc = hc_norm_res(ctx, ffn_fused, w.n_embd, w.n_hc, layer_T);
        return hc_mix_from_xn(ctx, gf, hc_norm_xn(ctx, ffn_fused, w.n_embd, w.n_hc, layer_T),
                              L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, &inject,
                              w.n_embd, w.n_hc, w.lora.get());
    }

    // HC combine of the MoE output into the residual, fused with the next layer's attention norm (left in xn_next)
    // unless that layer starts with PLE. Returns the new residual.
    ggml_tensor * ffn_output(int il, ggml_tensor * moe_out, ggml_tensor * inject, ggml_tensor * res_hc,
                             int64_t layer_T, ggml_tensor *& xn_next, HcPending * pend = nullptr) {
        if (next_is_ple(il)) {
            if (pend) *pend = {};
            xn_next = nullptr;
            return hc_combine(ctx, res_hc, moe_out, inject, w.n_embd, w.n_hc, layer_T);
        }
        if (hcb && pend) {
            *pend = { inject, moe_out };
            xn_next = nullptr;
            return res_hc;
        }
        ggml_tensor * gamma = (il + 1 < w.n_layer) ? w.layers[il + 1].hc_attn_norm : w.output_hc_norm;
        ggml_tensor * f = hc_combine_norm(ctx, inject, res_hc, moe_out,
            gamma, w.n_embd, w.n_hc, layer_T, w.rms_eps);
        xn_next = hc_norm_xn(ctx, f, w.n_embd, w.n_hc, layer_T);
        return hc_norm_res(ctx, f, w.n_embd, w.n_hc, layer_T);
    }

    // FFN half of layer il: ffn_input, the MoE and ffn_output. Returns the new residual.
    ggml_tensor * ffn_half(int il, ggml_tensor * cur, ggml_tensor * inject, ggml_tensor * res_hc, int64_t layer_T,
                           ggml_tensor *& xn_next, HcPending * pend = nullptr) {
        const Qwen4ExpLayer & L = w.layers[il];
        ggml_tensor * x = ffn_input(il, cur, inject, res_hc, layer_T);
        // Prefill: the MoE combine runs inside the next HC_COMBINE_NORM (one kernel fewer; last-bit numerics change
        // from FMA contraction in the new kernel, covered by the long-prompt quality gate). Not at T=1: it cost ~1.7% decode.
        Qwen4ExpMoeParts moe_parts;
        const bool fold = !hcb && !split && !next_is_ple(il) && ggml_backend_cuda_mmb_prefill(layer_T);
        x = build_moe(ctx, x, L, w, fold ? &moe_parts : nullptr, split ? &expert_nodes : nullptr,
                      (layer_T <= QWEN4EXP_MTP_MAX_VERIFY || w.replica_split) ? gf : nullptr,
                      (split && !w.replica_split) ? &read_ahead : nullptr,
                      verify || layer_T == 1);
        if (!fold) return ffn_output(il, x, inject, res_hc, layer_T, xn_next, pend);
        ggml_tensor * gamma = (il + 1 < w.n_layer)
            ? w.layers[il + 1].hc_attn_norm : w.output_hc_norm;
        ggml_tensor * f = ggml_hc_combine_norm_moe(ctx, inject, res_hc, moe_parts.down, moe_parts.weights,
            moe_parts.shared, moe_parts.shared_logit, gamma, 1.0f / (float) w.n_hc, 0.0f, 2.0f, 0.0f, w.rms_eps);
        xn_next = hc_norm_xn(ctx, f, w.n_embd, w.n_hc, layer_T);
        return hc_norm_res(ctx, f, w.n_embd, w.n_hc, layer_T);
    }

    // The output head's HC mix, from the last layer's fused norm when xn_next holds it (or consuming pend under hcb).
    ggml_tensor * output_mix(ggml_tensor *& res_hc, ggml_tensor * xn_next, HcPending * pend = nullptr) const {
        if (hcb) {
            HcPending empty;
            HcPending & p = pend ? *pend : empty;
            return hc_boundary(ctx, p, res_hc, w.output_hc_norm, w.output_hc_down, w.output_hc_up, nullptr,
                               nullptr, nullptr, w.rms_eps);
        }
        return xn_next != nullptr
            ? hc_mix_from_xn(ctx, gf, xn_next, w.output_hc_down, w.output_hc_up, nullptr, nullptr, w.n_embd, w.n_hc, w.lora.get())
            : hc_mix(ctx, gf, res_hc, w.output_hc_norm, w.output_hc_down, w.output_hc_up, nullptr, nullptr,
                     w.n_embd, w.n_hc, w.rms_eps, w.lora.get());
    }
};

// Emits the layers of units whose work alternates between the target and the expert device (a split prompt chunk's
// streams, a multi-slot decode step's slot groups) in the order build_pipelined_layers describes: per layer,
// R(0) C(n-1, l-1) S(0)  R(1) C(0) S(1) ... Needs two or more units, so that a unit's C(l) precedes its R(l + 1).
template <class Unit, class R, class S, class C>
static void interleave_layers(int n_layer, std::vector<Unit> & units, R && stage_r, S && stage_s, C && stage_c) {
    for (int il = 0; il < n_layer; ++il) {
        for (size_t i = 0; i < units.size(); ++i) {
            stage_r(units[i], il);
            if (i > 0) {
                stage_c(units[i - 1], il);
            } else if (il > 0) {
                stage_c(units.back(), il - 1);
            }
            stage_s(units[i], il);
        }
    }
    stage_c(units.back(), n_layer - 1);
}

// A split prompt chunk as 2 streams (multiples of 256; the second takes the rest) to halve expert-weight
// re-reads on the expert device while keeping both GPUs overlapped. Per layer
// the graph is emitted as
//   R(0) C(n-1,l-1) S(0)  R(1) C(0) S(1)  ...  R(n-1) C(n-2) S(n-1),
// R = target work (attention, HC, router, shared expert), S = the routed experts on the expert device, C = the
// target-side combine. A stream's own chain per layer (R, copy, S, copy, C) is longer than either device's share of
// the layer, so two streams leave the copies on the critical path; more streams keep both devices busy.
// Creates the streams and their inputs, leaves the last stream's residual and fused norm in res_hc / xn_next and
// returns the QSA blocks pooled once the chunk computes.
static int build_pipelined_layers(Qwen4ExpLayerBuilder & lb, int64_t pos0, int64_t T, bool want_hidden,
                                  std::vector<Qwen4ExpStream> & streams, ggml_tensor *& emb_rows,
                                  ggml_tensor *& res_hc, ggml_tensor *& xn_next) {
    const Qwen4ExpWeights & w = lb.w;
    ggml_context * ctx = lb.ctx;
    ggml_cgraph * gf = lb.gf;
    int pipeline_blocks = lb.cache.indexer_blocks;
    const int64_t r = std::max<int64_t>(1, qsa_ratio(w));
    const int n_streams = 2;
    streams.resize(n_streams);
    for (int i = 0; i + 1 < n_streams; ++i) {
        streams[i].T = std::max<int64_t>(256, (T / n_streams) / 256 * 256);
    }
    streams.back().T = T;
    for (int i = 0; i + 1 < n_streams; ++i) streams.back().T -= streams[i].T;
    emb_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
    ggml_set_input(emb_rows);
    int64_t start = pos0;
    for (Qwen4ExpStream & st : streams) {
        st.pos0 = start;
        start += st.T;
        st.qsa = qsa_mode(w, lb.cache, st.T, st.pos0, w.qsa, false, lb.pool_prompt != nullptr);
        st.n_pooled = pipeline_blocks;   // what the previous stream commits, as for sequential chunks
        if (st.qsa != QSA_DENSE && (st.pos0 + st.T) / r > w.indexer_top_k / r) {
            const int n_after = (int) ((st.pos0 + st.T) / r);
            st.qsa_block_end = n_after;
            if (lb.cache.rope.active() && n_after > st.n_pooled) {
                st.qsa_block_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * (int64_t) (n_after - st.n_pooled));
                ggml_set_input(st.qsa_block_pos);
            }
            pipeline_blocks = n_after;
        }
        st.inp_emb = ggml_view_2d(ctx, emb_rows, w.n_embd, st.T, emb_rows->nb[1], (st.pos0 - pos0) * emb_rows->nb[1]);
        st.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * st.T);
        ggml_set_input(st.positions);
        if (st.qsa != QSA_DENSE || lb.cache.kvflash) {
            st.logical_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, st.T);
            ggml_set_input(st.logical_pos);
        }
        if (lb.cache.kvflash) {
            st.kv_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, st.T);
            ggml_set_input(st.kv_row);
        }
        if (st.qsa == QSA_DENSE) {
            st.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, qwen4exp_attn_rows(lb.cache, st.pos0 + st.T), st.T);
            ggml_set_input(st.mask);
        }
        if (lb.has_ple) {
            st.ple_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) w.ple_head_dim * w.ple_n_heads, st.T);
            ggml_set_input(st.ple_in);
        }
        st.res_hc = repeat_dim1(ctx, ggml_reshape_3d(ctx, st.inp_emb, w.n_embd, 1, st.T), w.n_hc);
    }
    auto stage_r = [&](Qwen4ExpStream & st, int il) {
        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = lb.attn_half(il, { st.pos0, qwen4exp_attn_rows(lb.cache, st.pos0 + st.T), st.n_pooled,
                                               st.qsa, st.positions, st.mask, st.ple_in, st.kv_row,
                                               st.logical_pos, st.qsa_block_pos },
                                         st.res_hc, st.xn_next, inject);
        st.layer_T = st.T;
        if (il == w.n_layer - 1) {
            if (want_hidden) {
                st.last_cur = cur;
                st.last_inject = inject;
                st.last_res = st.res_hc;
            }
            if (&st != &streams.back()) {   // only its cache writes are needed
                ggml_build_forward_expand(gf, cur);
                st.done = true;
                return;
            }
            if (st.T > 1) {
                lb.last_row(cur, inject, st.res_hc, st.T);
                st.layer_T = 1;
            }
        }
        st.inject = inject;
        cur = lb.ffn_input(il, cur, st.inject, st.res_hc, st.layer_T);
        st.route = build_moe_route(ctx, cur, w.layers[il], w, nullptr, lb.verify || st.layer_T == 1);
        for (ggml_tensor * t : { st.route.xin, st.route.sel, st.route.wsel, st.route.shared, st.inject, st.res_hc }) {
            ggml_build_forward_expand(gf, t);
        }
    };
    auto stage_s = [&](Qwen4ExpStream & st, int il) {
        if (st.done) return;
        st.routed = build_moe_routed(ctx, st.route, w.layers[il], w, lb.expert_nodes);
        ggml_build_forward_expand(gf, st.routed);
    };
    auto stage_c = [&](Qwen4ExpStream & st, int il) {
        if (st.done) return;
        st.res_hc = lb.ffn_output(il, moe_join(ctx, st.routed, st.route.shared), st.inject, st.res_hc,
                                  st.layer_T, st.xn_next);
        if (st.xn_next) ggml_build_forward_expand(gf, st.xn_next);
        ggml_build_forward_expand(gf, st.res_hc);
    };
    interleave_layers(w.n_layer, streams, stage_r, stage_s, stage_c);
    res_hc = streams.back().res_hc;
    xn_next = streams.back().xn_next;
    return pipeline_blocks;
}

// A pool's prompt chunk table and block hide (q4_pool_qsa_inputs). Below the top-k budget the scorer, and so the hide,
// is not in the graph: an input no node reads has no buffer.
static void upload_pool_prompt(const Qwen4ExpCache & cache, const Qwen4ExpQsaRow & in) {
    std::vector<int32_t> rows;
    std::vector<float> hide((size_t) in.hide->ne[0], 0.0f);
    q4_pool_qsa_inputs(*cache.kvflash, in.chunk_tokens, (int) in.chunk_rows->ne[0], in.hide->ne[0], 1, rows, hide);
    if (in.chunk_rows->buffer) ggml_backend_tensor_set(in.chunk_rows, rows.data(), 0, rows.size() * sizeof(int32_t));
    if (in.hide->buffer) ggml_backend_tensor_set(in.hide, hide.data(), 0, hide.size() * sizeof(float));
}

// The streams' inputs: embeddings, M-RoPE positions (section-major), the K/V rows (KVFlash), the causal masks over
// each stream's prefix and the PLE rows.
static void upload_pipeline_inputs(const std::vector<Qwen4ExpStream> & streams, const Qwen4ExpWeights & w,
                                   const Qwen4ExpCache & cache, const std::vector<float> & emb,
                                   const std::vector<float> & ple) {
    const int ratio = (int) std::max<int64_t>(1, qsa_ratio(w));
    int64_t t0 = 0;
    for (const Qwen4ExpStream & st : streams) {
        std::vector<int32_t> sp((size_t) 6 * st.T, 0);   // M-RoPE sections, K/V rows, logical positions
        cache.rope.fill_range(sp.data(), (int) st.pos0, (int) st.T);
        for (int64_t i = 0; i < st.T; ++i) {
            sp[(size_t) (4 * st.T + i)] = qwen4exp_kv_row(cache, st.pos0 + i);
            sp[(size_t) (5 * st.T + i)] = (int32_t) (st.pos0 + i);
        }
        ggml_backend_tensor_set(st.inp_emb, emb.data() + (size_t) t0 * w.n_embd, 0, sizeof(float) * w.n_embd * st.T);
        ggml_backend_tensor_set(st.positions, sp.data(), 0, sizeof(int32_t) * 4 * st.T);
        if (st.kv_row) ggml_backend_tensor_set(st.kv_row, sp.data() + 4 * st.T, 0, sizeof(int32_t) * st.T);
        if (st.logical_pos && st.logical_pos->buffer) {
            ggml_backend_tensor_set(st.logical_pos, sp.data() + 5 * st.T, 0, sizeof(int32_t) * st.T);
        }
        if (st.qsa_block_pos && st.qsa_block_pos->buffer) {
            const int n_new = st.qsa_block_end - st.n_pooled;
            std::vector<int32_t> bp((size_t) 4 * n_new, 0);
            cache.rope.fill_qsa_blocks(bp.data(), st.n_pooled, n_new, ratio);
            ggml_backend_tensor_set(st.qsa_block_pos, bp.data(), 0, sizeof(int32_t) * bp.size());
        }
        if (st.mask) {
            const int64_t cols = st.mask->ne[0];
            std::vector<ggml_fp16_t> sm((size_t) cols * st.T);
            for (int64_t row = 0; row < st.T; ++row) qwen4exp_causal_mask(cache, sm.data() + row * cols, cols, st.pos0 + row);
            ggml_backend_tensor_set(st.mask, sm.data(), 0, sizeof(ggml_fp16_t) * sm.size());
        }
        if (st.ple_in) {
            const size_t row = (size_t) w.ple_head_dim * w.ple_n_heads;
            ggml_backend_tensor_set(st.ple_in, ple.data() + (size_t) t0 * row, 0, sizeof(float) * row * st.T);
        }
        t0 += st.T;
    }
}

// True when QSA rows can attend inside a retained graph: ratio-4 indexers with a 2048-key budget, a context within
// the runtime-count top-k's range, and a backend whose top-k has that variant. No allocation or host readback: the
// backend is asked about the op. In particular, nondeterministic CUDA DeviceTopK is excluded.
static bool stable_qsa_supported(ggml_backend_t backend, const Qwen4ExpWeights & w, const Qwen4ExpCache & cache,
                                 int64_t kv_end) {
    if (qsa_ratio(w) != 4 || w.indexer_top_k != 2048 || kv_end > kQwen4ExpStableQsaMaxCtx) return false;
    ggml_tensor scores{}, valid{}, selection{};
    scores.type = GGML_TYPE_F32;
    scores.ne[0] = qwen4exp_kv_bucket(cache.max_ctx, kv_end, true) / 4;
    scores.ne[1] = scores.ne[2] = scores.ne[3] = 1;
    scores.nb[0] = sizeof(float);
    scores.nb[1] = scores.nb[2] = scores.nb[3] = scores.ne[0] * sizeof(float);
    valid.type = GGML_TYPE_I32;
    valid.ne[0] = valid.ne[1] = valid.ne[2] = valid.ne[3] = 1;
    selection.op = GGML_OP_TOP_K;
    selection.type = GGML_TYPE_I32;
    selection.ne[0] = 512;
    selection.ne[1] = selection.ne[2] = selection.ne[3] = 1;
    selection.src[0] = &scores;
    selection.src[1] = &valid;
    if (!ggml_backend_supports_op(backend, &selection)) return false;
    for (int il = 0; il < w.n_layer; ++il) {
        if (w.layers[il].is_full_attention &&
            (il >= (int) w.compress_ratios.size() || w.compress_ratios[il] != 4)) return false;
    }
    return true;
}

// A retained graph built for another backend, model or context cannot replay.
static bool stable_workspace_stale(const Qwen4ExpDecodeWorkspace & ws, ggml_backend_t backend,
                                   const Qwen4ExpWeights & w, int max_ctx) {
    return ws.backend != backend || ws.model != &w || ws.max_ctx != max_ctx;
}

// Pinned host memory of at least `bytes` in `buf`, reallocated when smaller (the caller has waited for every transfer
// through it), or nullptr when the device has no host buffer type. Transfers through pinned memory are true DMA: a
// pageable one is staged by the runtime and costs 20-50 us of host time per call (R9700).
static char * qwen4exp_pinned(ggml_backend_t backend, ggml_backend_buffer_t & buf, size_t bytes) {
    if (bytes == 0) return nullptr;
    if (!buf || ggml_backend_buffer_get_size(buf) < bytes) {
        if (buf) ggml_backend_buffer_free(buf);
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        buf = host ? ggml_backend_buft_alloc_buffer(host, bytes) : nullptr;
    }
    return buf ? (char *) ggml_backend_buffer_get_base(buf) : nullptr;
}

static size_t qwen4exp_stage_bytes(size_t bytes) { return (bytes + 63) & ~(size_t) 63; }

// One forward's inputs to a retained (stable) graph, and the host copies that must outlive their asynchronous upload
// until the graph computes and its outputs are read.
struct Qwen4ExpStableInputs {
    ggml_backend_t backend = nullptr;
    const Qwen4ExpCache * cache = nullptr;   // the K/V rows' layout (dense masks and rows)
    bool split = false;   // the scheduler may place an input in another backend's buffer
    bool queued = false;  // split mode: uploads queued on the target stream, not yet waited for
    bool qsa = false;     // the graph attends QSA rows through runtime inputs
    int64_t pos0 = 0, T = 0, kv_len = 0;
    int max_ctx = 0;
    const std::vector<float> * emb = nullptr, * ple = nullptr;
    std::vector<float> qsa_visibility;
    std::vector<int32_t> qsa_params, i32, logical_pos, chunk_rows, recall_q_rows;
    std::vector<ggml_fp16_t> mask;
    // The workspace's pinned staging (Qwen4ExpDecodeWorkspace::host_in): each async upload copies its data there first
    // while it fits. stage_need sums every upload's room, for the next forward to size the staging.
    char * stage = nullptr;
    size_t stage_size = 0, stage_used = 0, stage_need = 0;

    // Async on the target stream when the target owns the input's buffer; synchronous into any other backend's buffer.
    void set(ggml_tensor * t, const void * data, size_t size) {
        if (split && ggml_backend_buffer_get_type(t->buffer) != ggml_backend_get_default_buffer_type(backend)) {
            ggml_backend_tensor_set(t, data, 0, size);
            return;
        }
        const size_t room = qwen4exp_stage_bytes(size);
        stage_need += room;
        if (stage && stage_used + room <= stage_size) {
            std::memcpy(stage + stage_used, data, size);
            data = stage + stage_used;
            stage_used += room;
        }
        ggml_backend_tensor_set_async(backend, t, data, 0, size);
        queued = queued || split;
    }

    // Split mode waits once for the queued uploads: the scheduler copies a user input to another backend with a
    // blocking copy on its own stream, which does not wait for the target stream.
    void finish() {
        if (queued) ggml_backend_synchronize(backend);
        queued = false;
    }
};

// Rows pos0..pos0+T-1 (layout: Qwen4ExpDecodeWorkspace::qsa_params) over a score capacity of `blocks`: row t sees its
// (pos0+t+1)/4 complete blocks. Slot s pools block pos0/4+s when this forward completes it; otherwise it recomputes
// the last block complete before the rows.
static void fill_stable_qsa(Qwen4ExpStableInputs & in, int64_t blocks) {
    const int64_t T = in.T, pos0 = in.pos0;
    const int64_t last = (pos0 + 1) / 4 - 1;
    in.qsa_visibility.assign((size_t) (blocks * T), -INFINITY);
    in.qsa_params.assign((size_t) (10 * T), 0);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t n = (pos0 + t + 1) / 4;
        std::fill_n(in.qsa_visibility.begin() + t * blocks, n, 0.0f);
        in.qsa_params[10 * t] = (int32_t) n;
    }
    for (int64_t s = 0; s < (T + 3) / 4; ++s) {
        const int64_t block = pos0 / 4 + s;
        const bool done = block < in.kv_len / 4;
        int32_t * p = &in.qsa_params[10 * s];
        for (int i = 0; i < 4; ++i) p[1 + i] = (int32_t) (4 * (done ? block : last) + i);
        p[5] = done ? (int32_t) block : (in.max_ctx + 3) / 4;
        if (in.cache) {
            in.cache->rope.fill_one(&p[6], p[1]);
        } else {
            p[6] = p[7] = p[8] = p[1];
            p[9] = 0;
        }
    }
}

// A stable graph's QSA inputs for the forward `in` describes.
static void upload_stable_qsa(Qwen4ExpStableInputs & in, const Qwen4ExpDecodeWorkspace & ws) {
    if (!in.qsa) return;
    fill_stable_qsa(in, ws.qsa_blocks);
    if (ws.chunk_rows) {
        q4_pool_qsa_inputs(*in.cache->kvflash, ws.chunk_tokens, (int) ws.chunk_rows->ne[0], ws.qsa_blocks, in.T,
                           in.chunk_rows, in.qsa_visibility);
        in.set(ws.chunk_rows, in.chunk_rows.data(), in.chunk_rows.size() * sizeof(int32_t));
    }
    in.set(ws.qsa_visibility, in.qsa_visibility.data(), in.qsa_visibility.size() * sizeof(float));
    in.set(ws.qsa_params, in.qsa_params.data(), in.qsa_params.size() * sizeof(int32_t));
}

// Every position-dependent input of a stable graph: the M-RoPE positions (section-major: 0..2 carry the M-RoPE axes,
// 3 is zero), the logical token positions, the K/V rows, the dense masks (T=1: over the bucket; verify: each dense
// row's over its span), each QSA row's positions, QSA.
static void upload_stable_inputs(Qwen4ExpStableInputs & in, const Qwen4ExpDecodeWorkspace & ws) {
    const int64_t T = in.T, pos0 = in.pos0;
    in.i32.assign((size_t) 11 * T, 0);
    int32_t * pos = in.i32.data();
    int32_t * rows = pos + 4 * T;
    int32_t * row_pos = rows + T;
    int32_t * rq_rows = row_pos + 4 * T;
    int32_t * logical = rq_rows + T;
    const int rq_max = std::max(0, in.cache->recall_queries - 1);
    in.cache->rope.fill_range(pos, (int) pos0, (int) T);
    for (int64_t i = 0; i < T; ++i) {
        rows[i] = qwen4exp_kv_row(*in.cache, pos0 + i);
        in.cache->rope.fill_one(row_pos + 4 * i, (int) (pos0 + i));
        rq_rows[i] = std::min(in.cache->decode_recall_n + (int) i, rq_max);
        logical[i] = (int32_t) (pos0 + i);
    }
    int64_t mask_elems = ws.mask ? ws.kv_bucket : 0;
    for (int64_t span : ws.row_spans) mask_elems += span;
    in.mask.resize((size_t) mask_elems);
    ggml_fp16_t * m = in.mask.data();
    in.set(ws.inp_emb, in.emb->data(), sizeof(float) * in.emb->size());
    in.set(ws.positions, pos, sizeof(int32_t) * 4 * T);
    if (ws.logical_pos && ws.logical_pos->buffer) in.set(ws.logical_pos, logical, sizeof(int32_t) * T);
    in.set(ws.kv_row, rows, sizeof(int32_t) * T);
    if (ws.recall_q_row && ws.recall_q_row->buffer) in.set(ws.recall_q_row, rq_rows, sizeof(int32_t) * T);
    if (ws.ple_in) in.set(ws.ple_in, in.ple->data(), sizeof(float) * in.ple->size());
    if (ws.mask) {
        qwen4exp_causal_mask(*in.cache, m, ws.kv_bucket, in.kv_len - 1);
        in.set(ws.mask, m, sizeof(ggml_fp16_t) * ws.kv_bucket);
        m += ws.kv_bucket;
    }
    for (size_t t = 0; t < ws.row_spans.size(); ++t) {
        if (ws.row_spans[t] == 0) {
            if (ws.row_inputs[t]) in.set(ws.row_inputs[t], row_pos + 4 * t, 4 * sizeof(int32_t));
            continue;
        }
        qwen4exp_causal_mask(*in.cache, m, ws.row_spans[t], pos0 + (int64_t) t);
        in.set(ws.row_inputs[t], m, sizeof(ggml_fp16_t) * ws.row_spans[t]);
        m += ws.row_spans[t];
    }
    upload_stable_qsa(in, ws);
    in.finish();
}

// A T=1 decode or verify graph's outputs: the logits rows and what may be read in their place (Qwen4ExpRowOutputs).
struct Qwen4ExpRowTensors {
    ggml_tensor * logits = nullptr;
    ggml_tensor * greedy = nullptr;   // null when the rows cannot stay on the device
    ggml_tensor * top_ids = nullptr;
    ggml_tensor * top_vals = nullptr;
    int top_n = 0;
};

// One whole-tensor or sub-range read into host memory sized for it (`size == 0` reads the whole tensor).
struct Qwen4ExpRead {
    const ggml_tensor * t;
    void * dst;
    size_t offset = 0;
    size_t size = 0;
    size_t bytes() const { return size ? size : ggml_nbytes(t); }
};

// With out_rows and a graph that built its row outputs (t.greedy): the rows' top candidates when asked for, their
// greedy picks otherwise, and out_logits left empty. The logits rows otherwise. Sizes the destinations and returns
// the reads.
static std::vector<Qwen4ExpRead> plan_forward_outputs(const Qwen4ExpRowTensors & t, std::vector<float> & out_logits,
                                                      Qwen4ExpRowOutputs * out_rows) {
    if (out_rows) {
        out_rows->on_device = t.greedy != nullptr && t.top_n == out_rows->top_n;
        out_rows->greedy.clear();
        out_rows->top_vals.clear();
        out_rows->top_ids.clear();
    }
    if (out_rows && out_rows->on_device) {
        out_logits.clear();
        if (t.top_n > 0) {
            out_rows->top_vals.resize((size_t) ggml_nelements(t.top_vals));
            out_rows->top_ids.resize((size_t) ggml_nelements(t.top_ids));
            return {{t.top_vals, out_rows->top_vals.data()}, {t.top_ids, out_rows->top_ids.data()}};
        }
        out_rows->greedy.resize((size_t) ggml_nelements(t.greedy));
        return {{t.greedy, out_rows->greedy.data()}};
    }
    out_logits.resize((size_t) ggml_nelements(t.logits));   // n_vocab, per row when verifying
    return {{t.logits, out_logits.data()}};
}

static void read_forward_outputs(const Qwen4ExpRowTensors & t, std::vector<float> & out_logits,
                                 Qwen4ExpRowOutputs * out_rows) {
    for (const Qwen4ExpRead & r : plan_forward_outputs(t, out_logits, out_rows)) {
        ggml_backend_tensor_get(r.t, r.dst, r.offset, r.bytes());
    }
}

// Reads queued on the backend's stream behind the forward, into pinned staging, when the backend owns the tensor's
// buffer and the staging fits; the caller then waits once and calls finish(), which copies them out and makes the
// rest of the reads synchronously.
struct Qwen4ExpPinnedReads {
    std::vector<Qwen4ExpRead> reads;
    std::vector<const char *> staged;   // per read: its pinned copy, or nullptr

    void queue(ggml_backend_t backend, ggml_backend_buffer_t & buf, std::vector<Qwen4ExpRead> rs) {
        reads = std::move(rs);
        size_t need = 0;
        for (const Qwen4ExpRead & r : reads) need += qwen4exp_stage_bytes(r.bytes());
        char * base = qwen4exp_pinned(backend, buf, need);
        ggml_backend_buffer_type_t device = ggml_backend_get_default_buffer_type(backend);
        size_t off = 0;
        staged.assign(reads.size(), nullptr);
        for (size_t i = 0; i < reads.size(); ++i) {
            const ggml_tensor * t = reads[i].t;
            const size_t nbytes = reads[i].bytes();
            const ggml_backend_buffer_t tb = t->view_src ? t->view_src->buffer : t->buffer;
            if (!base || !tb || ggml_backend_buffer_get_type(tb) != device) continue;
            ggml_backend_tensor_get_async(backend, t, base + off, reads[i].offset, nbytes);
            staged[i] = base + off;
            off += qwen4exp_stage_bytes(nbytes);
        }
    }

    void finish() {
        for (size_t i = 0; i < reads.size(); ++i) {
            const size_t nbytes = reads[i].bytes();
            if (staged[i]) {
                std::memcpy(reads[i].dst, staged[i], nbytes);
            } else {
                ggml_backend_tensor_get(reads[i].t, reads[i].dst, reads[i].offset, nbytes);
            }
        }
        reads.clear();
    }
};

// The longest an expert device's idle hold after a split forward lasts (ggml_backend_cuda_hold). The next forward's
// first use of the device ends it, about 5 ms later (below); the bound only ends a hold that no forward soon follows.
constexpr int kIdleHoldUs = 8000;

// Run `gf` split across `sched` (null: on `backend` alone), queue `rs` for readback behind it, and wait for the
// devices. In split mode, holds the expert device awake between decode/verify steps.
static ggml_status compute_and_queue_reads(ggml_backend_t backend, ggml_backend_sched_t sched, ggml_cgraph * gf,
                                           Qwen4ExpPinnedReads & reads, ggml_backend_buffer_t & host_out,
                                           std::vector<Qwen4ExpRead> rs) {
    if (!sched) {
        const ggml_status status = ggml_backend_graph_compute_async(backend, gf);
        if (status == GGML_STATUS_SUCCESS) reads.queue(backend, host_out, std::move(rs));
        ggml_backend_synchronize(backend);
        return status;
    }
    const ggml_status status = ggml_backend_sched_graph_compute_async(sched, gf);
    if (status == GGML_STATUS_SUCCESS) {
        reads.queue(backend, host_out, std::move(rs));
        // The expert devices idle from their last layer through the LM head, the host's step and the next
        // draft (~5 ms); after that long an idle device runs its next three layers' expert reads slow (Strix
        // Halo). A held wave keeps it awake until the next forward uses it.
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            if (b != backend && ggml_backend_is_cuda(b)) ggml_backend_cuda_hold(b, kIdleHoldUs);
        }
    }
    ggml_backend_sched_synchronize(sched);
    return status;
}

// Batch-invariant matmul reductions guarantee bit-exact agreement between solo T=1 decode
// and multi-row verify/batched forwards. On AMD HIP (RDNA3.5/RDNA4) the hand-tuned Q8_0
// LDS-staged single-column/wide-invariant kernels are both bit-exact and faster than generic
// multi-column paths; on NVIDIA CUDA (multi-warp single-column MMVQ), forcing invariance
// disables Hopper/Ada/Blackwell MMQ Tensor Cores, multi-col MMVQ, and grouped MoE
// (`mmid_grouped`), regressing batched verify to linear-in-T latency.
static constexpr bool qwen4exp_batch_invariant_enabled() {
#if defined(GGML_USE_HIP)
    return true;
#else
    return false;
#endif
}

// Replay a retained graph with this forward's inputs and read its logits (and hidden rows). A failed compute drops
// the graph.
static bool run_stable_graph(Qwen4ExpStableInputs & in, Qwen4ExpDecodeWorkspace & ws, ggml_backend_sched_t short_sched,
                             bool verify, std::vector<float> & out_logits, std::vector<float> * out_hidden,
                             Qwen4ExpRowOutputs * out_rows) {
    // Every transfer through the workspace's staging finished with its previous forward.
    in.stage = qwen4exp_pinned(in.backend, ws.host_in, ws.host_in_need);
    in.stage_size = in.stage ? ggml_backend_buffer_get_size(ws.host_in) : 0;
    upload_stable_inputs(in, ws);
    ws.host_in_need = in.stage_need;
    std::vector<Qwen4ExpRead> rs = plan_forward_outputs({ws.logits, ws.greedy, ws.top_ids, ws.top_vals, ws.top_n},
                                                        out_logits, out_rows);
    if (out_hidden && ws.hidden) {
        out_hidden->resize((size_t) ggml_nelements(ws.hidden));
        rs.push_back({ws.hidden, out_hidden->data()});
    }
    ggml_status status;
    Qwen4ExpPinnedReads reads;
    {   // verify: as built, with optional batch-invariant matmul columns (see forward_impl)
        const bool batch_inv = verify && qwen4exp_batch_invariant_enabled();
        ScopedCudaGraphOverrides invariant(false, 0, false, 0, /*mmvq_batch_invariant=*/batch_inv);
        ggml_backend_sched_t sched = in.split ? (ws.sched ? ws.sched : short_sched) : nullptr;
        status = compute_and_queue_reads(in.backend, sched, ws.gf, reads, ws.host_out, std::move(rs));
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[qwen4exp] stable graph compute failed\n");
        clear_qwen4exp_decode_workspace(ws);
        return false;
    }
    reads.finish();
    return true;
}

// Dense decode may not have maintained the pooled QSA prefix: pool the already-cached complete blocks before pos0
// once, on the device holding each layer's rows (Qwen4ExpCache::remote). The stable graph handles this forward's own
// blocks.
static bool bootstrap_qsa_prefix(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache, int pos0) {
    // Recorded before any device writes, so a failure on the second device still leaves the pooled rows tracked.
    const int n_after = pos0 / 4;
    if (n_after > cache.indexer_dirty_blocks) cache.indexer_dirty_blocks = n_after;
    const int n_new = n_after - cache.indexer_blocks;
    std::vector<int32_t> bp;
    if (cache.rope.active() && n_new > 0) {
        bp.assign((size_t) 4 * n_new, 0);
        cache.rope.fill_qsa_blocks(bp.data(), cache.indexer_blocks, n_new, 4);
    }
    for (ggml_backend_t device : {backend, cache.remote_backend}) {
        if (!device) continue;
        ggml_context * bc = ggml_init({8 * 1024 * 1024, nullptr, true});
        if (!bc) return false;
        ggml_cgraph * bg = ggml_new_graph_custom(bc, 8192, false);
        ggml_tensor * bpos = nullptr;
        if (!bp.empty()) {
            bpos = ggml_new_tensor_1d(bc, GGML_TYPE_I32, (int64_t) bp.size());
            ggml_set_input(bpos);
        }
        for (size_t fi = 0; fi < cache.full_layer_ids.size(); ++fi) {
            if (cache.remote((int) fi) != (device != backend)) continue;
            const auto & L = w.layers[cache.full_layer_ids[fi]];
            qsa_pooled_keys(bc, bg, L, w, cache.indexer_k[fi], cache.indexer_raw[fi], nullptr,
                            pos0, 4, cache.indexer_blocks, n_after, bpos);
        }
        ggml_gallocr_t ba = ggml_graph_n_nodes(bg) ? ggml_gallocr_new(ggml_backend_get_default_buffer_type(device)) : nullptr;
        bool ok = !ggml_graph_n_nodes(bg);
        if (!ok && ba && ggml_gallocr_alloc_graph(ba, bg)) {
            if (bpos && bpos->buffer) {
                ggml_backend_tensor_set(bpos, bp.data(), 0, bp.size() * sizeof(int32_t));
            }
            ok = ggml_backend_graph_compute(device, bg) == GGML_STATUS_SUCCESS;
        }
        ggml_backend_cuda_graph_invalidate_range(device, ggml_get_mem_buffer(bc), ggml_get_mem_size(bc));
        if (ba) ggml_gallocr_free(ba);
        ggml_free(bc);
        if (!ok) return false;
    }
    cache.indexer_blocks = n_after;
    return true;
}

// LUCE_Q4_INDEXER_RECALL: score the captured prompt-tail queries (cache.recall_q) against every complete block of
// the context and read back each (layer, query)'s top indexer_top_k / ratio picks, as QSA would select them. First
// pools the blocks [cache.indexer_blocks, cur_pos / ratio) from indexer_raw (the same function QSA and the decode
// bootstrap use) and advances cache.indexer_blocks. One graph over all full-attention layers on the target.
// ponytail: serial, all layers in one graph; needs every layer on the target (no remote rows).
bool qwen4exp_recall_picks(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                           Qwen4ExpRecallPicks & out) {
    const int64_t r = qsa_ratio(w);
    const int T = cache.recall_q_n, nb = r > 0 ? cache.cur_pos / (int) r : 0;
    const int budget = r > 0 ? (int) (w.indexer_top_k / r) : 0;
    const size_t n_full = cache.full_layer_ids.size();
    if (T <= 0 || nb <= budget || budget <= 0 || cache.remote_layers > 0 || cache.recall_q.size() != n_full) return false;
    ggml_context * bc = ggml_init({16 * 1024 * 1024, nullptr, true});
    if (!bc) { out.graph_failed = true; return false; }
    ggml_cgraph * bg = ggml_new_graph_custom(bc, 8192, false);
    std::vector<ggml_tensor *> tops;
    const int pooled = std::min(cache.indexer_blocks, nb);
    ggml_tensor * bpos = nullptr;
    std::vector<int32_t> bp;
    if (cache.rope.active() && nb > pooled) {
        const int n_new = nb - pooled;
        bp.assign((size_t) 4 * n_new, 0);
        cache.rope.fill_qsa_blocks(bp.data(), pooled, n_new, (int) r);
        bpos = ggml_new_tensor_1d(bc, GGML_TYPE_I32, (int64_t) bp.size());
        ggml_set_input(bpos);
    }
    for (size_t fi = 0; fi < n_full; ++fi) {
        if (!cache.indexer_raw[fi] || !cache.recall_q[fi]) continue;
        const auto & L = w.layers[cache.full_layer_ids[fi]];
        // Every complete block lies below pos0 = nb * r, so the pooling reads indexer_raw alone (no `kraw`).
        ggml_tensor * keys = ggml_reshape_2d(bc, qsa_pooled_keys(bc, bg, L, w, cache.indexer_k[fi], cache.indexer_raw[fi],
                                                                 nullptr, nb * r, r, pooled, nb, bpos), w.indexer_head_size, nb);
        ggml_tensor * qi = ggml_view_3d(bc, cache.recall_q[fi], w.indexer_head_size, w.indexer_n_head, T,
                                        cache.recall_q[fi]->nb[1], cache.recall_q[fi]->nb[2], 0);
        ggml_tensor * summed = ggml_ds4_indexer_score(bc, qi, qsa_head_weights(bc, w, T), ggml_cast(bc, keys, GGML_TYPE_F16),
                                                      cache.recall_q_pos0, (int) r);
        ggml_tensor * top = ggml_top_k(bc, summed, budget);   // [budget, T] i32
        ggml_set_output(top);
        ggml_build_forward_expand(bg, top);
        tops.push_back(top);
    }
    ggml_gallocr_t ba = tops.empty() ? nullptr : ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (nb > cache.indexer_dirty_blocks) cache.indexer_dirty_blocks = nb;   // the pooling may write them even if it fails
    bool ok = false;
    if (ba && ggml_gallocr_alloc_graph(ba, bg)) {
        if (bpos && bpos->buffer) {
            ggml_backend_tensor_set(bpos, bp.data(), 0, bp.size() * sizeof(int32_t));
        }
        ok = ggml_backend_graph_compute(backend, bg) == GGML_STATUS_SUCCESS;
    }
    out.graph_failed = !ok && !tops.empty();
    if (ok) {
        out.layers = (int) tops.size(); out.queries = T; out.budget = budget; out.blocks = nb; out.pos0 = cache.recall_q_pos0; out.ratio = (int) r;
        out.ids.assign((size_t) out.layers * T * budget, 0);
        for (size_t i = 0; i < tops.size(); ++i)
            ggml_backend_tensor_get(tops[i], out.ids.data() + i * (size_t) T * budget, 0, sizeof(int32_t) * (size_t) T * budget);
        cache.indexer_blocks = nb;
    }
    ggml_backend_cuda_graph_invalidate_range(backend, ggml_get_mem_buffer(bc), ggml_get_mem_size(bc));
    if (ba) ggml_gallocr_free(ba);
    ggml_free(bc);
    return ok;
}

// The graph's metadata context: a decode or verify workspace's own (`pool`), reset for a rebuild, or a fresh one.
static ggml_context * graph_context(Qwen4ExpDecodeWorkspace * pool, ggml_backend_t backend, const Qwen4ExpWeights & w,
                                   int max_ctx, bool verify) {
    const size_t n_nodes = qwen4exp_graph_nodes(w);
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * n_nodes +
                  ggml_graph_overhead_custom(n_nodes, false) + (1u << 20);
    ip.no_alloc = true;
    if (!pool) return ggml_init(ip);
    if (pool->ctx == nullptr) {
        pool->ctx = ggml_init(ip);
    } else {
        // Retire captures before recycling metadata/allocator addresses. A verify
        // width rebuilds the same topology at the same addresses for a new span, so
        // its captures stay and are updated at the next capture; every replay still
        // checks node properties (as the expert device's captures always have).
        // Retiring them cost ~30 ms per rebuild on ROCm, one capture per split.
        if (!verify) {
            ggml_backend_cuda_graph_invalidate_range(backend,
                ggml_get_mem_buffer(pool->ctx), ggml_get_mem_size(pool->ctx));
        }
        ggml_reset(pool->ctx);
    }
    pool->gf = nullptr;
    pool->backend = backend;
    pool->model = &w;
    pool->max_ctx = max_ctx;
    return pool->ctx;
}

// Split mode: one scheduler for decode, verify and short batches, one for prompt chunks; a verify width keeps its
// own short-batch scheduler (and allocation) beside its graph (`pool`). The chunk planner measures the live
// split-input copies through ggml_backend_sched_reserve_size.
// The cache whose split schedulers `c` uses (Qwen4ExpCache::split_owner).
static Qwen4ExpCache & split_owner(Qwen4ExpCache & c) { return c.split_owner ? *c.split_owner : c; }

static ggml_backend_sched_t split_scheduler(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                                            Qwen4ExpDecodeWorkspace * pool, bool verify, bool short_batch) {
    Qwen4ExpCache & owner = split_owner(cache);
    ggml_backend_sched_t & sched = verify && pool ? pool->sched
                                 : short_batch ? owner.split_sched_short : owner.split_sched;
    if (!sched) {
        if (!owner.split_cpu) owner.split_cpu = ggml_backend_cpu_init();
        ggml_backend_t backends[3] = { backend, w.expert_backend, owner.split_cpu };
        // Both are parallel: per-copy events make a split wait for its
        // cross-device inputs on the GPU; a single-copy scheduler instead
        // synchronizes the receiving device from the host before every such
        // split, which serializes the two GPUs.
        sched = ggml_backend_sched_new(backends, nullptr, 3, qwen4exp_graph_nodes(w), true, false);
        // End a split before a node that brings in a new cross-device input,
        // so independent target work is queued before that wait and runs
        // beside the expert device: the other stream's attention in a prompt
        // chunk; the shared and hot experts in a decode or verify step.
        ggml_backend_sched_set_late_cross_input_split(sched, true);
        // A hop's batched peer copies run as the tail of its producer's captured graph, so the consumer starts on
        // them sooner (ggml_backend_cuda_set_copy_tail).
        ggml_backend_cuda_set_copy_tail(backend, true);
        ggml_backend_cuda_set_copy_tail(w.expert_backend, true);
        if (!short_batch) {
            // The prompt scheduler keeps one copy set, and each layer's routed sum and router inputs live from the
            // split that sent them across until their last reader, not for the whole chunk: about half of a
            // chunk's target workspace (48 layers of [n_embd, T] per row), which the hot experts can use instead.
            ggml_backend_sched_set_n_copies(sched, 1);
            ggml_backend_sched_set_anchored_copies(sched, true);
        }
    }
    return sched;
}

// MTP prompt catch-up: the MTP layer's K/V for every (embedding, hidden) pair of the chunk, and the chunk's last
// hidden row carried into cache.mtp_prev_hidden (`hidden` becomes that row). Returns the pairs' positions input.
static ggml_tensor * build_mtp_prefill(ggml_context * ctx, ggml_cgraph * gf, const Qwen4ExpWeights & w,
                                       Qwen4ExpCache & cache, ggml_tensor *& hidden, ggml_tensor * emb_rows,
                                       int64_t pos0, int64_t T) {
    const int64_t H = w.n_embd, hc = w.n_hc, hd = H * hc;
    const int64_t first = pos0 == 0 ? 1 : 0, pairs = T - first, start = pos0 - (1 - first);
    ggml_tensor * h = ggml_reshape_2d(ctx, hidden, hd, T);
    if (pos0 > 0) {
        h = ggml_concat(ctx, cache.mtp_prev_hidden,
            ggml_view_2d(ctx, h, hd, T - 1, h->nb[1], 0), 1);
    }
    ggml_tensor * mtp_positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * pairs);
    ggml_set_input(mtp_positions);
    // One submission, but exactly the old 512-row GEMMs, including the first
    // chunk's short final slice. A single wider GEMM changes the K/V bytes.
    for (int64_t i = 0; i < pairs; i += 512) {
        const int64_t n = std::min<int64_t>(512, pairs - i);
        ggml_tensor * e = ggml_view_2d(ctx, emb_rows, H, n, emb_rows->nb[1], (i + first) * emb_rows->nb[1]);
        ggml_tensor * hi = ggml_view_2d(ctx, h, hd, n, h->nb[1], i * h->nb[1]);
        ggml_tensor * p = ggml_reshape_1d(ctx, ggml_cont(ctx,
            ggml_view_2d(ctx, mtp_positions, n, 4, pairs * sizeof(int32_t), i * sizeof(int32_t))), 4 * n);
        ggml_tensor * r = mtp_input(ctx, w, e, hi);
        const auto & L = w.mtp;
        ggml_tensor * cur = hc_mix(ctx, gf, r, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up,
            nullptr, nullptr, H, hc, w.rms_eps, w.lora.get());
        build_full_attn(ctx, gf, cur, L, w, cache.mtp_k, cache.mtp_v, nullptr, nullptr,
            p, nullptr, nullptr, start + i + n, start + i, 4, 0, QSA_DENSE,
            nullptr, nullptr, /*kv_only=*/true);
    }
    // Carry one authoritative hidden row across chunks; only this row is
    // read back for the first decode step. All prompt pairs stay on device.
    hidden = ggml_view_2d(ctx, hidden, hd, 1, hidden->nb[2], (T - 1) * hidden->nb[2]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, hidden, cache.mtp_prev_hidden));
    return mtp_positions;
}

// The MTP pairs' M-RoPE positions: pair i sits at the position before its embedding's token.
static void upload_mtp_positions(const Qwen4ExpCache & cache, ggml_tensor * mtp_positions, int64_t pos0, int64_t T) {
    const int64_t pairs = T - (pos0 == 0 ? 1 : 0), start = pos0 == 0 ? 0 : pos0 - 1;
    std::vector<int32_t> p((size_t) 4 * pairs, 0);
    cache.rope.fill_range(p.data(), (int) start, (int) pairs);
    ggml_backend_tensor_set(mtp_positions, p.data(), 0, ggml_nbytes(mtp_positions));
}

// The target's share of the split scheduler, copies included. The planner probes shapes no request has built (up to
// 32768 rows at the end of the context); a graph with a node no device runs keeps the single-device estimate, as the
// scheduler could not place it.
static void measure_split_graph(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                                ggml_cgraph * gf, const std::vector<ggml_tensor *> & expert_nodes, int64_t T, int pos0,
                                bool verify, Qwen4ExpGraphMemory & measure) {
    ggml_backend_sched_t sched = split_scheduler(backend, w, cache, nullptr, verify, T <= kSplitShortRows);
    const ggml_backend_t devices[3] = { backend, w.expert_backend, split_owner(cache).split_cpu };
    const ggml_tensor * unplaced = nullptr;
    for (int i = 0; i < ggml_graph_n_nodes(gf) && !unplaced; ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
        if (std::none_of(devices, devices + 3, [&](ggml_backend_t b) { return b && ggml_backend_supports_op(b, node); })) {
            unplaced = node;
        }
    }
    if (unplaced) {
        std::fprintf(stderr, "[qwen4exp] split plan T=%lld pos0=%d: %s (%s) runs on no device; single-device estimate\n",
                     (long long) T, pos0, ggml_op_desc(unplaced), unplaced->name);
        return;
    }
    ggml_backend_sched_reset(sched);
    qwen4exp_pin_split(sched, gf, backend, w.expert_backend, expert_nodes);
    size_t sizes[3] = {};
    ggml_backend_sched_reserve_size(sched, gf, sizes);
    ggml_backend_sched_reset(sched);
    if (T <= kSplitShortRows) ++split_owner(cache).split_short_gen;   // a retained stable graph must allocate again
    measure.graph = sizes[0];
}

// Point a prompt chunk's inputs at this call's slot of the pinned host ring before allocation, so the allocator leaves
// them alone. False when the ring cannot take them (they are then allocated and uploaded as usual).
static bool place_inputs_in_ring(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache, int64_t T,
                                 int64_t mask_len, bool has_ple, ggml_tensor * inp_emb, ggml_tensor * positions,
                                 ggml_tensor * mask, ggml_tensor * ple_in) {
    const size_t embd_need = static_cast<size_t>(w.n_embd) * T * sizeof(float);
    const size_t pos_need  = static_cast<size_t>(4) * T * sizeof(int32_t);
    const size_t ple_need  = has_ple
        ? static_cast<size_t>(w.ple_head_dim) * w.ple_n_heads * T * sizeof(float) : 0;
    const size_t mask_need = mask
        ? static_cast<size_t>(mask_len) * T * sizeof(ggml_fp16_t) : 0;
    ggml_backend_buffer_type_t host_buft =
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
    if (host_buft == nullptr ||
        !qwen4exp_input_ring_reserve(cache.input_ring, host_buft, embd_need, pos_need, ple_need, mask_need)) {
        return false;
    }
    // Wait for the graph that last read this slot; the logits read already synchronizes each forward.
    if (cache.input_ring.writes >= 2) {
        ggml_backend_synchronize(backend);
    }
    const size_t slot = static_cast<size_t>(cache.input_ring.next_slot);
    cache.input_ring.next_slot = (cache.input_ring.next_slot + 1) % 2;
    cache.input_ring.writes++;
    char * slot_base = cache.input_ring.base + slot * cache.input_ring.slot_bytes;
    ggml_backend_tensor_alloc(cache.input_ring.buf, inp_emb, slot_base + cache.input_ring.embd_off);
    ggml_backend_tensor_alloc(cache.input_ring.buf, positions, slot_base + cache.input_ring.pos_off);
    if (mask) {
        ggml_backend_tensor_alloc(cache.input_ring.buf, mask, slot_base + cache.input_ring.mask_off);
    }
    if (ple_in) {
        ggml_backend_tensor_alloc(cache.input_ring.buf, ple_in, slot_base + cache.input_ring.ple_off);
    }
    return true;
}

// The CUDA pools keep every block they free, so the growing temporaries of a long prompt can hold the memory a graph
// allocation needs. Release the devices' cached blocks (ggml_backend_cuda_trim_pool); true when any came back.
static bool release_cached_pools(ggml_backend_t backend, const Qwen4ExpWeights & w) {
    size_t freed = ggml_backend_cuda_trim_pool(backend);
    if (w.expert_backend) freed += ggml_backend_cuda_trim_pool(w.expert_backend);
    if (freed) std::fprintf(stderr, "[qwen4exp] released %zu MiB of cached pool memory for a graph\n", freed >> 20);
    return freed > 0;
}

// Allocate the graph: on the split scheduler (weights decide placement, see qwen4exp_pin_split), or with the
// workspace's retained allocator (`pool`), or a fresh one (`galloc`, the caller frees it). A failed allocation
// retries once with the cached pool memory released. On failure the caller frees its context unless the workspace
// owns it.
static bool allocate_graph(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                           Qwen4ExpDecodeWorkspace * pool, bool verify, bool use_split, ggml_cgraph * gf,
                           const std::vector<ggml_tensor *> & expert_nodes, int64_t T, int64_t kv_len,
                           ggml_backend_sched_t & split_sched, ggml_gallocr_t & galloc) {
    if (use_split) {
        split_sched = split_scheduler(backend, w, cache, pool, verify, T <= kSplitShortRows);
        auto alloc = [&] {
            ggml_backend_sched_reset(split_sched);
            qwen4exp_pin_split(split_sched, gf, backend, w.expert_backend, expert_nodes);
            return ggml_backend_sched_alloc_graph(split_sched, gf);
        };
        if (!alloc() && !(release_cached_pools(backend, w) && alloc())) {
            std::fprintf(stderr, "[qwen4exp] split graph alloc failed (T=%lld kv_len=%lld)\n",
                         (long long) T, (long long) kv_len);
            return false;
        }
        if (split_sched == split_owner(cache).split_sched_short) ++split_owner(cache).split_short_gen;
        return true;
    }
    if (pool) {
        if (pool->alloc == nullptr) {
            pool->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        galloc = pool->alloc;
    } else {
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    }
    if (!galloc) {
        std::fprintf(stderr, "[qwen4exp] graph allocator creation failed\n");
        return false;
    }
    // T=1 graphs keep the same broad shape but advancing KV views can change
    // lifetimes. Recompute assignments while retaining the allocator buffers;
    // reusing the old index-wise plan produced incorrect tokens.
    auto alloc = [&] {
        return (!pool || !pool->planned || ggml_gallocr_reserve(galloc, gf)) && ggml_gallocr_alloc_graph(galloc, gf);
    };
    if (!alloc() && !(release_cached_pools(backend, w) && alloc())) {
        std::fprintf(stderr, "[qwen4exp] graph alloc failed (T=%lld kv_len=%lld)\n",
                     (long long) T, (long long) kv_len);
        if (pool) {
            pool->planned = false;
        } else {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        return false;
    }
    if (pool) pool->planned = true;
    return true;
}

// A rebuilt (not retained) graph's inputs: the embeddings, the M-RoPE positions (section-major [s*T + i]: 0..2 carry
// the M-RoPE axes, 3 is zero), the logical positions (for QSA / KVFlash indexer_raw), optional QSA pooled-block
// M-RoPE positions, the K/V rows (KVFlash), the causal mask over mask_len keys, the PLE rows (into the host
// ring when `ring` placed them there), and each verify row's mask or positions.
static void upload_graph_inputs(const Qwen4ExpWeights & w, const Qwen4ExpCache & cache, ggml_tensor * inp_emb,
                                ggml_tensor * positions, ggml_tensor * mask, ggml_tensor * ple_in,
                                ggml_tensor * kv_row, ggml_tensor * logical_pos, ggml_tensor * qsa_block_pos,
                                const std::vector<float> & emb, const std::vector<float> & ple,
                                int64_t pos0, int64_t T, int64_t mask_len, bool ring,
                                const std::vector<Qwen4ExpAttnRow> & rows) {
    std::vector<int32_t> pos((size_t) 4 * T, 0);
    cache.rope.fill_range(pos.data(), (int) pos0, (int) T);
    std::vector<ggml_fp16_t> m;
    if (mask) {
        m.resize((size_t) mask_len * T);
        for (int64_t row = 0; row < T; ++row) qwen4exp_causal_mask(cache, m.data() + row * mask_len, mask_len, pos0 + row);
    }
    if (kv_row) {   // a graph input the allocator placed, never in the ring
        std::vector<int32_t> kv_rows((size_t) T);
        for (int64_t i = 0; i < T; ++i) kv_rows[(size_t) i] = qwen4exp_kv_row(cache, pos0 + i);
        ggml_backend_tensor_set(kv_row, kv_rows.data(), 0, sizeof(int32_t) * kv_rows.size());
    }
    if (logical_pos && logical_pos->buffer) {
        std::vector<int32_t> lp((size_t) T);
        for (int64_t i = 0; i < T; ++i) lp[(size_t) i] = (int32_t) (pos0 + i);
        ggml_backend_tensor_set(logical_pos, lp.data(), 0, sizeof(int32_t) * lp.size());
    }
    if (qsa_block_pos && qsa_block_pos->buffer) {
        const int ratio = (int) std::max<int64_t>(1, qsa_ratio(w));
        const int n_new = (int) (qsa_block_pos->ne[0] / 4);
        std::vector<int32_t> bp((size_t) 4 * n_new, 0);
        cache.rope.fill_qsa_blocks(bp.data(), cache.indexer_blocks, n_new, ratio);
        ggml_backend_tensor_set(qsa_block_pos, bp.data(), 0, sizeof(int32_t) * bp.size());
    }
    if (ring) {
        std::memcpy(inp_emb->data, emb.data(), sizeof(float) * emb.size());
        std::memcpy(positions->data, pos.data(), sizeof(int32_t) * pos.size());
        if (mask) {
            std::memcpy(mask->data, m.data(), sizeof(ggml_fp16_t) * m.size());
        }
        if (ple_in) {
            std::memcpy(ple_in->data, ple.data(), sizeof(float) * ple.size());
        }
    } else {
        ggml_backend_tensor_set(inp_emb, emb.data(), 0, sizeof(float) * emb.size());
        ggml_backend_tensor_set(positions, pos.data(), 0, sizeof(int32_t) * pos.size());
        if (mask) {
            ggml_backend_tensor_set(mask, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
        }
        if (ple_in) {
            ggml_backend_tensor_set(ple_in, ple.data(), 0, sizeof(float) * ple.size());
        }
    }
    for (int64_t t = 0; t < (int64_t) rows.size(); ++t) {
        const int32_t p = (int32_t) (pos0 + t);
        if (rows[t].mask) {
            std::vector<ggml_fp16_t> row_mask((size_t) rows[t].span);
            qwen4exp_causal_mask(cache, row_mask.data(), rows[t].span, p);
            ggml_backend_tensor_set(rows[t].mask, row_mask.data(), 0, ggml_nbytes(rows[t].mask));
        } else {
            int32_t row_pos[4];
            cache.rope.fill_one(row_pos, p);
            ggml_backend_tensor_set(rows[t].positions, row_pos, 0, sizeof row_pos);
        }
    }
}

static Qwen4ExpForwardResult forward_impl(ggml_backend_t backend,
                                       const Qwen4ExpWeights & w,
                                       Qwen4ExpCache & cache,
                                       const int32_t * tokens,
                                       int n_tokens,
                                       int pos0,
                                       std::vector<float> & out_logits, std::vector<float> * out_hidden,
                                       bool verify, bool mtp_prefill,
                                       const Qwen4ExpInputs * inputs, Qwen4ExpGraphMemory * measure,
                                       Qwen4ExpRowOutputs * out_rows = nullptr) {
    Qwen4ExpForwardResult res;
    if (n_tokens <= 0 || pos0 < 0 || (!tokens && !measure)) return res;
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    constexpr int kReplicaSplitMinT = 5;
    const bool experts_offloaded = w.experts_offloaded();
    const bool moe_split = w.expert_backend != nullptr &&
        (w.replica_split ? (verify && n_tokens >= kReplicaSplitMinT)
                         : experts_offloaded);
    // The multi-backend scheduler is active whenever MoE/LM-head splits OR any full-attention layer sits on
    // expert_backend (remote KV overflow for 256K / multi-user serving).
    const bool split = moe_split || (w.expert_backend != nullptr && cache.remote_layers > 0);
    if (verify && (n_tokens < 2 || n_tokens > cache.mtp_draft + 1 || !qwen4exp_verify_supported(cache))) return res;
    if (mtp_prefill && (n_tokens <= 1 || verify || !out_hidden ||
        !qwen4exp_verify_supported(cache) || !cache.mtp_prev_hidden ||
        (!measure && pos0 > 0 && cache.mtp_prev_pos != pos0 - 1))) return res;
    if (!measure) cache.spec_tokens = 0;
    const int64_t kv_end = int64_t(pos0) + n_tokens;
    // A pool_qsa cache attends T=1 and verify rows through QSA only inside a stable graph (the chunk table's home).
    const bool paged = cache.pool_qsa && stable_qsa_supported(backend, w, cache, kv_end);
    // Its prompt chunks attend through QSA too, over this graph's own chunk table (built below).
    const bool pool_prompt = cache.pool_qsa && !cache.pool_prompt_dense && !verify && n_tokens > 1;
    const Qwen4ExpQsaMode qsa = qsa_mode(w, cache, verify ? 1 : n_tokens, pos0, w.qsa, paged, pool_prompt);
    const bool reuse_ws = n_tokens == 1;
    // Verify: row t attends as a T=1 decode at pos0 + t (see Qwen4ExpAttnRow), over that
    // step's stable dense span, or 0 for QSA. The spans key this width's retained graph.
    std::vector<int64_t> row_spans;
    for (int t = 0; verify && t < n_tokens; ++t) {
        row_spans.push_back(qsa_mode(w, cache, 1, pos0 + t, w.qsa, paged) != QSA_DENSE ? 0
            : qwen4exp_stable_kv_span(cache.kv_bucket_base, qwen4exp_attn_cap(cache), int64_t(pos0) + t + 1));
    }
    const bool qsa_rows = reuse_ws ? qsa == QSA_DECODE : verify && row_spans.back() == 0;
    const bool stable_qsa = qsa_rows && stable_qsa_supported(backend, w, cache, kv_end);
    // T=1 decode and verify replay a retained graph, unless QSA rows lack the runtime-count path.
    const bool use_stable_graph = (reuse_ws || verify) && (!qsa_rows || stable_qsa);
    // Context and allocator reused across calls: the T=1 decode workspace, or this verify width's.
    Qwen4ExpDecodeWorkspace * pool = measure ? nullptr : reuse_ws ? &cache.decode_workspace
                                   : verify ? &cache.verify_workspace[n_tokens] : nullptr;
    if (pos0 > cache.max_ctx || n_tokens > cache.max_ctx - pos0) {
        std::fprintf(stderr, "[qwen4exp] context overflow: %d + %d > %d\n",
                     pos0, n_tokens, cache.max_ctx);
        return res;
    }
    if (!measure && !qwen4exp_kvflash_reserve(cache, pos0, n_tokens)) return res;

    const bool has_ple = !cache.ple_layer_ids.empty() && w.ple_reader.available();
    const int64_t ple_heads = w.ple_n_heads;
    Qwen4ExpInputs local_inputs;
    if (!measure && !inputs) {
        local_inputs = qwen4exp_prepare_inputs(w, tokens, n_tokens, cache.ple_prev);
        inputs = &local_inputs;
    }
    if (!measure && (!inputs->ok || inputs->emb.size() != (size_t) w.n_embd * n_tokens ||
        inputs->ple.size() != (has_ple ? (size_t) w.ple_head_dim * ple_heads * n_tokens : 0))) return res;
    if (verify && !measure) {
        auto prev = cache.ple_prev;
        for (int t = 0; t < n_tokens; ++t) {
            if (has_ple) {
                prev.push_back(tokens[t]);
                if ((int) prev.size() >= w.ple_ngram_size) prev.erase(prev.begin());
            }
            cache.spec_ple_prev[t] = prev;
        }
    }
    const auto & emb = measure ? local_inputs.emb : inputs->emb;
    const auto & ple_data = measure ? local_inputs.ple : inputs->ple;

    const int64_t T = n_tokens;
    const int64_t kv_len = pos0 + n_tokens;
    // Split prompt chunks without an MTP hidden capture (classic expert-offload split only;
    // replica split and KV-only overflow keep all experts on GPU 0).
    const bool pipeline = experts_offloaded && !verify && T >= 1024;
    // Give a new stable graph at least one full 256-token generation window.
    // The fixed mask excludes its padded tail, while the stable K/V views and
    // set_rows index keep every graph pointer and property unchanged.
    Qwen4ExpDecodeWorkspace measured_ws;
    Qwen4ExpDecodeWorkspace & stable_ws = measure ? measured_ws : verify ? cache.verify_workspace[T] : cache.decode_workspace;
    if (!measure && cache.decode_workspace.ctx &&
        (!reuse_ws || stable_workspace_stale(cache.decode_workspace, backend, w, cache.max_ctx))) {
        clear_qwen4exp_decode_workspace(cache.decode_workspace);
    }
    if (!measure && verify && stable_ws.ctx && stable_workspace_stale(stable_ws, backend, w, cache.max_ctx)) {
        clear_qwen4exp_decode_workspace(stable_ws);
    }
    const int64_t raw_kv_bucket = stable_qsa ? qwen4exp_kv_bucket(cache.max_ctx, kv_len, true) : 0;
    const int64_t qsa_pad = !measure && stable_qsa
        ? (pos0 >= 4100 ? (kv_len >= 8192 ? 1024 : 512) : (kv_len <= 4096 ? 256 : 0))
        : 0;
    const int64_t qsa_hi_floor = std::min<int64_t>(cache.max_ctx, 4608);
    // Pad QSA verify/decode buckets ahead so mid-generation token advances (e.g. 113,640 -> 113,768) do not rebuild
    // every verify width; keep kv_bucket >= kv_len always, <= 4096 when kv_len <= 4096 (for bitonic top-k), and
    // >= 4608 when pos0 >= 4100 (so min_valid > 1024 and radix top-k never falls back to 1024-entry bitonic).
    const int64_t stable_kv_bucket = !stable_qsa
        ? (use_stable_graph && !verify
            ? qwen4exp_stable_kv_span(cache.kv_bucket_base, qwen4exp_attn_cap(cache), kv_len)
            : 0)
        : kv_len <= 4096
            ? qwen4exp_kv_bucket(cache.max_ctx, std::min<int64_t>({cache.max_ctx, (int64_t) 4096, kv_len + qsa_pad}), true)
            : pos0 >= 4100
                ? std::max<int64_t>(qsa_hi_floor,
                    qwen4exp_kv_bucket(cache.max_ctx, std::min<int64_t>(cache.max_ctx, kv_len + qsa_pad), true))
                : raw_kv_bucket;
    Qwen4ExpStableInputs stable_in;
    stable_in.backend = backend;
    stable_in.cache = &cache;
    stable_in.split = split;
    stable_in.qsa = stable_qsa;
    stable_in.pos0 = pos0;
    stable_in.T = T;
    stable_in.kv_len = kv_len;
    stable_in.max_ctx = cache.max_ctx;
    stable_in.emb = &emb;
    stable_in.ple = &ple_data;

    if (!measure && stable_qsa && cache.indexer_blocks < pos0 / 4 && !bootstrap_qsa_prefix(backend, w, cache, pos0)) {
        clear_qwen4exp_decode_workspace(stable_ws);
        return res;
    }
    // In split mode the T=1 graph replays only while it still owns the short scheduler's
    // allocation: the scheduler rewrote its cross-device sources, so it is never split again.
    if (use_stable_graph && stable_ws.gf && (stable_ws.qsa_blocks >= 0) == stable_qsa &&
        (stable_ws.hidden != nullptr) == (out_hidden != nullptr) &&
        (stable_ws.greedy != nullptr) == (out_rows != nullptr) &&
        stable_ws.top_n == (out_rows ? out_rows->top_n : 0) &&
        (!split || stable_ws.sched || stable_ws.split_gen == split_owner(cache).split_short_gen) &&
        (verify ? stable_ws.row_spans == row_spans
                : qwen4exp_attn_rows(cache, kv_len) <= stable_ws.kv_bucket && stable_ws.next_pos == pos0) &&
        (!stable_qsa || (kv_len <= stable_ws.kv_bucket &&
                         (kv_len <= 4096 ? (stable_ws.kv_bucket <= 4096 && stable_ws.kv_bucket - raw_kv_bucket <= 512)
                                         : pos0 >= 4100 ? (stable_ws.kv_bucket >= qsa_hi_floor &&
                                                           stable_ws.kv_bucket - raw_kv_bucket <= (kv_len >= 8192 ? 1024 : 512))
                                                        : stable_ws.kv_bucket == raw_kv_bucket) &&
                         stable_ws.qsa_budget == w.indexer_top_k / 4 && cache.indexer_blocks == pos0 / 4))) {
        if (split && w.hot) w.hot->tick(backend, w);   // hot expert swaps go live between graphs
        if ((int) kv_len > cache.kv_dirty_rows) cache.kv_dirty_rows = (int) kv_len;
        if (stable_qsa && (int) (kv_len / 4) > cache.indexer_dirty_blocks) {
            cache.indexer_dirty_blocks = (int) (kv_len / 4);
        }
        if (!run_stable_graph(stable_in, stable_ws, split_owner(cache).split_sched_short, verify, out_logits, out_hidden,
                              out_rows)) {
            return res;
        }
        if (out_rows && out_rows->on_device) res.logits = stable_ws.logits;
        stable_ws.next_pos = (int) kv_len;
        cache.cur_pos = (int) kv_len;
        ++stable_ws.replays;
        ++stable_ws.since_build_replays;
        if (stable_qsa) cache.indexer_blocks = (int) (kv_len / 4);
        if (verify) { cache.spec_pos = pos0; cache.spec_tokens = n_tokens; cache.spec_log = stable_ws.spec_log; }
        cache.ple_prev = inputs->ple_prev;
        res.ok = true;
        return res;
    }
    ggml_context * ctx = graph_context(pool, backend, w, cache.max_ctx, verify);
    if (!ctx) return res;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, qwen4exp_graph_nodes(w), false);
    if (use_stable_graph && !split && !measure) gf->uid = ggml_graph_next_uid();
    std::vector<ggml_tensor *> expert_nodes;   // split mode: pinned to the expert device
    std::vector<Qwen4ExpAttnRow> rows;         // verify: each row's T=1 attention inputs
    Qwen4ExpLayerBuilder lb(ctx, gf, w, cache, verify, moe_split, has_ple, expert_nodes);
    lb.hcb = !split && (verify || T == 1) && hc_boundary_on(backend, w, T);
    lb.rows = verify ? &rows : nullptr;
    lb.qsa_ws = stable_qsa ? &stable_ws : nullptr;
    // A pool's prompt chunk: the pager's chunk table and the per-block hide, shared by every stream (the forward's
    // chunks are resident from qwen4exp_kvflash_reserve on). The streams' modes follow the forward's.
    Qwen4ExpQsaRow pool_in;
    if (pool_prompt && qsa != QSA_DENSE) {
        pool_in.chunk_tokens = cache.kvflash->chunk_tokens();
        pool_in.chunk_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (cache.max_ctx + pool_in.chunk_tokens - 1) / pool_in.chunk_tokens);
        pool_in.hide = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cache.max_ctx / qsa_ratio(w));
        ggml_set_input(pool_in.chunk_rows);
        ggml_set_input(pool_in.hide);
        lb.pool_prompt = &pool_in;
    }
    if (verify) stable_ws.spec_log.assign(cache.linear_layer_ids.size(), nullptr);
    lb.spec_log = verify ? &stable_ws.spec_log : nullptr;

    const int64_t graph_kv_len = use_stable_graph && !verify ? stable_kv_bucket : qwen4exp_attn_rows(cache, kv_len);
    const int64_t mask_len = graph_kv_len;

    ggml_tensor * inp_emb = nullptr, * positions = nullptr, * mask = nullptr, * ple_in = nullptr, * kv_row = nullptr;
    ggml_tensor * logical_pos = nullptr, * qsa_block_pos = nullptr;
    ggml_tensor * emb_rows = nullptr;   // every row's embedding (the MTP pairs read it)
    ggml_tensor * res_hc = nullptr, * xn_next = nullptr;
    std::vector<Qwen4ExpStream> streams;
    int pipeline_blocks = cache.indexer_blocks;
    Qwen4ExpBranch branch;   // single stream: the last layer's every-row attention output, for the MTP hidden
    HcPending final_out_pend;

    if (pipeline) {
        pipeline_blocks = build_pipelined_layers(lb, pos0, T, out_hidden != nullptr, streams, emb_rows, res_hc, xn_next);
    } else {
        inp_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
        ggml_set_input(inp_emb);
        emb_rows = inp_emb;
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * T);
        ggml_set_input(positions);
        if (use_stable_graph ? (stable_qsa || cache.kvflash != nullptr)
                             : (qsa != QSA_DENSE || cache.kvflash != nullptr || (verify && qsa_rows))) {
            logical_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
            ggml_set_input(logical_pos);
        }
        if (use_stable_graph || cache.kvflash) {
            kv_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
            ggml_set_input(kv_row);
        }
        if (stable_qsa) {
            stable_ws.kv_bucket = stable_kv_bucket;
            stable_ws.qsa_blocks = stable_kv_bucket / 4;
            stable_ws.qsa_visibility = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, stable_ws.qsa_blocks * T);
            stable_ws.qsa_params = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 10 * T);
            ggml_set_input(stable_ws.qsa_visibility);
            ggml_set_input(stable_ws.qsa_params);
        }
        stable_ws.chunk_tokens = stable_qsa && cache.kvflash ? cache.kvflash->chunk_tokens() : 0;
        stable_ws.chunk_rows = nullptr;
        stable_ws.recall_q_row = nullptr;
        if (stable_ws.chunk_tokens) {
            stable_ws.chunk_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,
                (cache.max_ctx + stable_ws.chunk_tokens - 1) / stable_ws.chunk_tokens);
            ggml_set_input(stable_ws.chunk_rows);
            if (cache.recall_queries > 0 && !cache.recall_q.empty() &&
                stable_ws.qsa_blocks > w.indexer_top_k / 4 && (!verify || row_spans.front() == 0)) {
                stable_ws.recall_q_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
                ggml_set_input(stable_ws.recall_q_row);
            }
        }
        // Prompt QSA derives visibility itself; verify owns a separate mask per dense row.
        if ((T > 1 || use_stable_graph) && qsa == QSA_DENSE && !verify) {
            mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, mask_len, T);
            ggml_set_input(mask);
        }
        // A stable graph whose rows are all QSA attends them in one pass over the graph's positions.
        const bool qsa_rows_at_once = stable_qsa && verify && row_spans.front() == 0;
        for (int64_t t = 0; verify && t < T; ++t) {
            Qwen4ExpAttnRow row;
            row.qsa = row_spans[t] > 0 ? QSA_DENSE : QSA_DECODE;
            row.span = row_spans[t];
            if (row.span == 0 && qsa_rows_at_once) {
                rows.push_back(row);
                continue;
            }
            ggml_tensor *& in = row.span > 0 ? row.mask : row.positions;
            in = row.span > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, row.span, 1) : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
            ggml_set_input(in);
            rows.push_back(row);
        }
        if (has_ple) {
            ple_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.ple_head_dim * ple_heads, T);
            ggml_set_input(ple_in);
        }
        if (!measure && !stable_qsa && cache.rope.active()) {
            const int64_t r = qsa_ratio(w);
            int64_t qsa_block_n_after = 0;
            if (r > 1) {
                if (verify) {
                    for (int64_t t = 0; t < T; ++t) {
                        if (rows[(size_t) t].qsa != QSA_DENSE) qsa_block_n_after = (pos0 + t + 1) / r;
                    }
                } else if (qsa != QSA_DENSE) {
                    const int64_t na = (pos0 + T) / r;
                    if (na > w.indexer_top_k / r) qsa_block_n_after = na;
                }
            }
            if (qsa_block_n_after > cache.indexer_blocks) {
                qsa_block_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * (qsa_block_n_after - cache.indexer_blocks));
                ggml_set_input(qsa_block_pos);
            }
        }

        res_hc = repeat_dim1(ctx,
            ggml_reshape_3d(ctx, inp_emb, w.n_embd, 1, T), w.n_hc);

        const Qwen4ExpLayerInputs layer_in = { pos0, graph_kv_len, cache.indexer_blocks, qsa, positions, mask, ple_in,
                                               kv_row, logical_pos, qsa_block_pos };
        HcPending pend;
        for (int il = 0; il < w.n_layer; ++il) {
            ggml_tensor * inject = nullptr;
            ggml_tensor * cur = lb.attn_half(il, layer_in, res_hc, xn_next, inject, &pend);
            int64_t layer_T = T;
            if (!verify && il == w.n_layer - 1 && T > 1) {
                if (out_hidden) branch = { cur, inject, res_hc };   // every row's FFN half, for the MTP hidden only
                lb.last_row(cur, inject, res_hc, T);
                layer_T = 1;
            }
            res_hc = lb.ffn_half(il, cur, inject, res_hc, layer_T, xn_next, &pend);
        }
        // Output mix consumes any pending final-layer combine and updates res_hc for out_hidden.
        final_out_pend = pend;
    }

    ggml_tensor * final = lb.output_mix(res_hc, xn_next, &final_out_pend);
    ggml_tensor * last = final->ne[1] > 1 && !verify
        ? ggml_view_2d(ctx, final, w.n_embd, 1, final->nb[1], (size_t) (final->ne[1] - 1) * final->nb[1])
        : final;
    ggml_tensor * logits = build_lm_head(ctx, gf, w, last, moe_split ? &expert_nodes : nullptr);
    ggml_set_output(logits);
    ggml_set_name(logits, "logits");
    ggml_build_forward_expand(gf, logits);
    // The final HC residual of every row feeds the MTP draft head. Appended after the logits so the logits path keeps
    // its node order; a row-selected prefill builds the other rows' FFN half on the side.
    ggml_tensor * hidden = nullptr;
    if (out_hidden) {
        ggml_tensor * unused = nullptr;
        if (pipeline) {
            for (Qwen4ExpStream & st : streams) {
                ggml_tensor * h = lb.ffn_half(w.n_layer - 1, st.last_cur, st.last_inject, st.last_res, st.T, unused);
                hidden = hidden ? ggml_concat(ctx, hidden, h, 2) : h;
            }
        } else {
            hidden = branch.cur ? lb.ffn_half(w.n_layer - 1, branch.cur, branch.inject, branch.res, T, unused) : res_hc;
        }
        for (ggml_tensor * t = hidden; t; t = t->view_src) ggml_set_output(t);
        ggml_build_forward_expand(gf, hidden);
    }
    // Each row's greedy pick: a greedy request reads T ids instead of T vocabulary rows (5 MB for a 5-row verify).
    // A sampled request whose sampler draws from the top candidates reads T * top_n of them instead.
    // Built only for a caller that reads them (out_rows): the others read the logits rows.
    Qwen4ExpRowTensors row_outputs;
    row_outputs.logits = logits;
    if (out_rows && (reuse_ws || verify)) {
        row_outputs.greedy = ggml_argmax(ctx, logits);
        ggml_set_output(row_outputs.greedy);
        ggml_build_forward_expand(gf, row_outputs.greedy);
        row_outputs.top_n = out_rows->top_n;
    }
    if (row_outputs.top_n > 0) {
        row_outputs.top_ids = ggml_top_k(ctx, logits, row_outputs.top_n);
        row_outputs.top_vals = ggml_get_rows(ctx, ggml_reshape_3d(ctx, logits, 1, logits->ne[0], logits->ne[1]),
                                             row_outputs.top_ids);
        for (ggml_tensor * t : {row_outputs.top_ids, row_outputs.top_vals}) {
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }
    }
    ggml_tensor * mtp_positions = mtp_prefill
        ? build_mtp_prefill(ctx, gf, w, cache, hidden, emb_rows, pos0, T) : nullptr;

    if (measure) {
        graph_memory(backend, ctx, gf, w.gfx1151, *measure);
        if (split) measure_split_graph(backend, w, cache, gf, expert_nodes, T, pos0, verify, *measure);
        // Graph inputs are included above. Reserve BOTH grow-only UMA ring slots
        // as well (conservative: the normal allocator excludes their tensors).
        const size_t input_bytes = inp_emb == nullptr ? 0 :   // the pipeline's inputs are per stream (no ring)
            ring_align_up(ggml_nbytes(inp_emb)) + ring_align_up(ggml_nbytes(positions)) +
            (ple_in ? ring_align_up(ggml_nbytes(ple_in)) : 0);
        measure->inputs = cache.input_ring.enabled ? 2 * input_bytes : 0;
        measure->mask = cache.input_ring.enabled && mask ? 2 * ring_align_up(ggml_nbytes(mask)) : 0;
        // Current and lookahead host embeddings/PLE, sorted row indices + read scratch.
        measure->host = 2 * ((size_t) w.n_embd * T * sizeof(float) +
            (has_ple ? (size_t) ple_heads * T * (w.ple_head_dim * sizeof(float) +
                3 * sizeof(int32_t) + w.ple_reader.row_bytes()) : 0));
        ggml_free(ctx);
        res.ok = true;
        return res;
    }

    const bool ring = !use_stable_graph && !verify && !pipeline && cache.input_ring.enabled &&
        place_inputs_in_ring(backend, w, cache, T, mask_len, has_ple, inp_emb, positions, mask, ple_in);
    ggml_gallocr_t galloc = nullptr;
    ggml_backend_sched_t split_sched = nullptr;
    if (!allocate_graph(backend, w, cache, pool, verify, split, gf, expert_nodes, T, kv_len, split_sched, galloc)) {
        if (!pool) ggml_free(ctx);
        return res;
    }

    if (use_stable_graph) {
        stable_ws.expert_nodes = expert_nodes;
        stable_ws.split_gen = split_owner(cache).split_short_gen;
        stable_ws.gf = gf;
        stable_ws.inp_emb = inp_emb;
        stable_ws.positions = positions;
        stable_ws.logical_pos = logical_pos;
        stable_ws.mask = mask;
        stable_ws.ple_in = ple_in;
        stable_ws.kv_row = kv_row;
        stable_ws.logits = logits;
        stable_ws.greedy = row_outputs.greedy;
        stable_ws.top_ids = row_outputs.top_ids;
        stable_ws.top_vals = row_outputs.top_vals;
        stable_ws.top_n = row_outputs.top_n;
        stable_ws.hidden = hidden;
        stable_ws.kv_bucket = stable_kv_bucket;
        stable_ws.qsa_blocks = stable_qsa ? stable_kv_bucket / 4 : -1;
        stable_ws.row_spans = row_spans;
        stable_ws.row_inputs.clear();
        for (const Qwen4ExpAttnRow & row : rows) stable_ws.row_inputs.push_back(row.span > 0 ? row.mask : row.positions);
        ++stable_ws.builds;
        stable_ws.since_build_replays = 0;
        stable_ws.qsa_budget = stable_qsa ? w.indexer_top_k / 4 : 0;
        stable_ws.next_pos = (int) kv_len;
    }

    if (mtp_positions) upload_mtp_positions(cache, mtp_positions, pos0, T);
    if (pipeline) {
        upload_pipeline_inputs(streams, w, cache, emb, ple_data);
    } else if (use_stable_graph) {
        upload_stable_inputs(stable_in, stable_ws);
    } else {
        upload_graph_inputs(w, cache, inp_emb, positions, mask, ple_in, kv_row, logical_pos, qsa_block_pos,
                            emb, ple_data, pos0, T, mask_len, ring, rows);
    }
    if (lb.pool_prompt) upload_pool_prompt(cache, pool_in);

    ggml_status status;
    {   // verify: every matmul column equals its single-token product (see ggml_backend_cuda_set_mmvq_batch_invariant)
        // Transient (!pool) prefill graphs are freed right after compute without invalidating the graph cache,
        // and split prompt chunks gain nothing from capture (allocating kernels such as CUB segmented sort fail).
        const bool batch_inv = verify && qwen4exp_batch_invariant_enabled();
        ScopedCudaGraphOverrides invariant(!pool || (split && T > kSplitShortRows), 0, false, 0, /*mmvq_batch_invariant=*/batch_inv);
        if (split && w.hot) w.hot->tick(backend, w, T <= QWEN4EXP_MTP_MAX_VERIFY ? 0 : (int) T);
        if ((int) kv_len > cache.kv_dirty_rows) cache.kv_dirty_rows = (int) kv_len;
        if (qsa_ratio(w) > 0) {
            const int max_blk = (int) ((pos0 + T) / qsa_ratio(w));
            if (max_blk > cache.indexer_dirty_blocks) cache.indexer_dirty_blocks = max_blk;
        }
        status = split ? ggml_backend_sched_graph_compute(split_sched, gf) : ggml_backend_graph_compute(backend, gf);
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[qwen4exp] graph compute failed\n");
        if (pool) {
            clear_qwen4exp_decode_workspace(*pool);
        } else {
            if (galloc) ggml_gallocr_free(galloc);
            ggml_free(ctx);
        }
        return res;
    }
    // A split prompt chunk's temporaries grow with its position, and the target's pool keeps every block it frees:
    // a long prompt would leave each chunk's behind until the device runs out. Release them after the chunk.
    if (split && T > kSplitShortRows) ggml_backend_cuda_trim_pool(backend);
    cache.ple_prev = inputs->ple_prev;
    // Commit only after the graph computed: a failed compute must not mark blocks the kernel never pooled.
    cache.cur_pos = (int) kv_len;
    if (cache.cur_pos > cache.kv_dirty_rows) cache.kv_dirty_rows = cache.cur_pos;
    if (mtp_prefill) cache.mtp_prev_pos = pos0 + n_tokens - 1;
    if (verify) { cache.spec_pos = pos0; cache.spec_tokens = n_tokens; cache.spec_log = stable_ws.spec_log; }
    // The all-keys branch did not pool anything. Leaving this prefix at zero
    // makes the first selected-attention call pool the earlier raw keys too.
    if (pipeline) {
        cache.indexer_blocks = pipeline_blocks;
    } else if ((qsa != QSA_DENSE || (verify && rows.back().qsa != QSA_DENSE)) &&
        (pos0 + T) / qsa_ratio(w) > w.indexer_top_k / qsa_ratio(w)) {
        cache.indexer_blocks = (int) ((pos0 + T) / qsa_ratio(w));
    }
    if (cache.indexer_blocks > cache.indexer_dirty_blocks) {
        cache.indexer_dirty_blocks = cache.indexer_blocks;
    }

    // A pool (T=1 decode, verify) keeps the graph's tensors until its next forward: only then may the rows stay.
    if (!pool) row_outputs.greedy = nullptr;
    read_forward_outputs(row_outputs, out_logits, out_rows);
    if (out_rows && out_rows->on_device) res.logits = logits;
    if (out_hidden && hidden) {
        out_hidden->resize((size_t) ggml_nelements(hidden));
        ggml_backend_tensor_get(hidden, out_hidden->data(), 0, ggml_nbytes(hidden));
    }

    if (!pool) {
        if (galloc) ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    res.ok = true;
    return res;
}

bool qwen4exp_pool_qsa_supported(ggml_backend_t backend, const Qwen4ExpWeights & w, const Qwen4ExpCache & cache) {
    return cache.kvflash && cache.kvflash->chunk_tokens() % 4 == 0 && !cache.indexer_raw.empty() && cache.indexer_raw[0] &&
           stable_qsa_supported(backend, w, cache, cache.max_ctx);
}

bool qwen4exp_verify_supported(const Qwen4ExpCache & cache) {
    // The PLE rollback snapshot covers one PLE layer (every published GGUF has one).
    return cache.mtp_k && cache.spec_slot0 && cache.ple_conv_state.size() <= 1;
}

bool qwen4exp_verify_rollback(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                              int pos0, int retained) {
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    if (pos0 != cache.spec_pos || retained < 1 || retained > cache.spec_tokens ||
        cache.spec_conv_rows.size() != cache.conv_state.size()) return false;
    // Device copies queued on the backend stream. All views were allocated at
    // cache creation; rollback never allocates or copies state through the host.
    // The recurrent state: the verify left it as it found it; one launch on the backend stream replays the kept rows
    // from the verify's log onto every linear layer's state, in place, into the bits the verify held after them.
    if (!cache.ssm_state.empty()) {
        if (cache.spec_log.size() != cache.ssm_state.size()) return false;
        std::vector<ggml_cuda_gdn_chain_commit_layer> layers(cache.ssm_state.size());
        for (size_t i = 0; i < cache.ssm_state.size(); ++i) {
            const ggml_tensor * log = cache.spec_log[i];
            ggml_tensor * state = cache.ssm_state[i];
            if (!log || !log->data || !state->data || log->ne[2] != cache.spec_tokens) return false;
            layers[i] = {(const float *) log->data, (const float *) state->data, (float *) state->data};
        }
        const ggml_tensor * s = cache.ssm_state[0];
        if (!ggml_backend_cuda_gdn_chain_commit(backend, layers.data(), (int) layers.size(), s->ne[0], s->ne[2],
                                                cache.spec_tokens, retained)) return false;
    }
    const int row = retained - 1;
    if (retained < cache.spec_tokens) {
        // Most verify steps keep fewer rows than they ran, so this runs about every step: one batched launch for the
        // 36 conv and 1 PLE history copies instead of 37 blits, ~15 us of launch gap apiece.
        std::vector<ggml_cuda_copy_desc> batch;
        const bool cuda = ggml_backend_is_cuda(backend);
        ggml_backend_buffer_type_t device = cuda ? ggml_backend_get_default_buffer_type(backend) : nullptr;
        auto on_device = [&](const ggml_tensor * t) {
            return t->buffer && ggml_backend_buffer_get_type(t->buffer) == device;
        };
        auto copy = [&](ggml_tensor * src, ggml_tensor * dst) {
            if (cuda && on_device(src) && on_device(dst) && ggml_nbytes(src) == ggml_nbytes(dst) &&
                ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
                batch.push_back({src->data, dst->data, ggml_nbytes(dst)});
            } else {
                ggml_backend_tensor_copy_async(backend, backend, src, dst);
            }
        };
        batch.reserve(cache.conv_state.size() + 1);
        for (size_t i = 0; i < cache.conv_state.size(); ++i) {
            copy(cache.spec_conv_rows[i][row], cache.conv_state[i]);
        }
        if (cache.spec_ple && !cache.ple_layer_ids.empty()) {
            copy(cache.spec_ple_rows[row], cache.ple_conv_state[0]);
        }
        if (!batch.empty()) ggml_backend_cuda_copy_batch_side(backend, batch.data(), (int) batch.size());
    }
    cache.ple_prev = cache.spec_ple_prev[row];
    cache.cur_pos = pos0 + retained;
    cache.indexer_blocks = qwen4exp_mtp_retained_blocks(cache.indexer_blocks, cache.cur_pos, (int) qsa_ratio(w));
    // Stale KV/raw/pooled suffix rows are outside all logical views and will be
    // overwritten before becoming visible, including partially retained blocks.
    cache.spec_tokens = 0;
    return true;
}

namespace {

// One MTP batch on the target. A device draft rank replays a retained graph (rank 0 per catch-up width, later
// ranks per rank): the positions, the K/V rows and the final query's mask over a 256-token K/V bucket are its
// inputs, and it rebuilds only when the bucket changes. Draft ranks run asynchronously in stream order (the
// caller synchronizes once). Other batches rebuild per call (their K/V span grows) on a reused context and
// allocator, as does the window-limited session draft.
static ggml_tensor * mtp_subset_logits(
        ggml_context * ctx, const Qwen4ExpWeights & w, ggml_tensor * head) {
    ggml_tensor * logits = ggml_mul_mat(ctx, w.mtp_output, head);
    if (!w.lora || !w.output || !w.mtp_vocab_ids_dev) return logits;
    auto it = w.lora->by_tensor.find(w.output);
    if (it == w.lora->by_tensor.end()) return logits;
    ggml_tensor * x = (head->type == GGML_TYPE_F32) ? head : ggml_cast(ctx, head, GGML_TYPE_F32);
    for (const LoraWeightEntry & e : it->second) {
        if (e.scale == 0.0f) continue;
        ggml_tensor * cur = ggml_mul_mat(ctx, e.a, x);                         // [rank, T]
        ggml_tensor * b_sub = ggml_get_rows(ctx, e.b, w.mtp_vocab_ids_dev);    // [rank, nv] F32
        cur = ggml_mul_mat(ctx, b_sub, cur);                                   // [nv, T] F32
        if (e.scale != 1.0f) cur = ggml_scale(ctx, cur, e.scale);
        logits = ggml_add(ctx, logits, cur);
    }
    return logits;
}

bool mtp_forward_batch(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                       const int32_t * tokens, const float * hidden, int n, int pos0,
                       std::vector<float> & out_logits, std::vector<float> * out_hidden, bool kv_only,
                       bool last_only = false, int draft_rank = -1, Qwen4ExpGraphMemory * measure = nullptr,
                       const float * emb_override = nullptr, int draft_top_n = 0) {
    // As the trunk forward: in split mode the draft runs on the target (an R9700) with the qwen4exp fusions too.
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    const int64_t H = w.n_embd, hc = w.n_hc, T = n, kv_len = pos0 + n;
    const bool device_draft = draft_rank >= 0, chain = draft_rank > 0;
    const bool stable = device_draft && cache.mtp_window == 0;
    const int64_t span = stable ? qwen4exp_draft_kv_bucket(cache.max_ctx, kv_len) : kv_len;
    std::vector<float> emb(measure || chain ? 0 : (size_t) H * T);
    if (!measure && !chain) {
        if (emb_override) {
            std::memcpy(emb.data(), emb_override, sizeof(float) * (size_t) H * (size_t) T);
        } else if (!w.embedder.embed(tokens, n, emb.data())) {
            return false;
        }
    }

    Qwen4ExpDecodeWorkspace local_ws;
    Qwen4ExpDecodeWorkspace & ws = measure ? local_ws : !stable ? cache.mtp_workspace
                                 : chain ? cache.mtp_rank_workspace[draft_rank] : cache.mtp_catchup_workspace[n];
    if (stable && ws.ctx && (ws.backend != backend || ws.model != &w || ws.max_ctx != cache.max_ctx)) {
        clear_qwen4exp_decode_workspace(ws);
    }
    auto run = [&]() {
        // A retained draft rank uploads asynchronously in stream order from the workspace's pinned staging, which
        // its previous use released (the draft synchronizes once at its end). Other batches upload synchronously.
        const size_t in_bytes = (chain ? 0 : ggml_nbytes(ws.inp_emb) + ggml_nbytes(ws.hidden_in)) +
                                ggml_nbytes(ws.positions) + (ws.kv_row ? ggml_nbytes(ws.kv_row) : 0) +
                                (ws.mask ? ggml_nbytes(ws.mask) : 0) + 5 * 64;
        char * staging = stable ? qwen4exp_pinned(backend, ws.host_in, in_bytes) : nullptr;
        ggml_backend_buffer_type_t device_buft = ggml_backend_get_default_buffer_type(backend);
        size_t off = 0;
        auto put = [&](ggml_tensor * t, const void * data) {
            const size_t bytes = ggml_nbytes(t), room = qwen4exp_stage_bytes(bytes);
            if (staging && off + room <= in_bytes && t->buffer &&
                ggml_backend_buffer_get_type(t->buffer) == device_buft) {
                char * p = staging + off;
                off += room;
                std::memcpy(p, data, bytes);
                ggml_backend_tensor_set_async(backend, t, p, 0, bytes);
            } else {
                ggml_backend_tensor_set(t, data, 0, bytes);
            }
        };
        std::vector<int32_t> ints((size_t) 5 * T, 0);   // M-RoPE section-major (section 3 stays zero), K/V rows
        cache.rope.fill_range(ints.data(), pos0, n);
        for (int64_t i = 0; i < T; ++i) {
            ints[(size_t) (4 * T + i)] = (int32_t) (pos0 + i);
        }
        if (!chain) {
            put(ws.inp_emb, emb.data());
            put(ws.hidden_in, hidden);
        }
        put(ws.positions, ints.data());
        if (ws.kv_row) put(ws.kv_row, ints.data() + 4 * T);
        if (ws.mask) {
            // The final query sees [0, kv_len) of the bucket; a full batch is causal over kv_len.
            const int64_t cols = ws.mask->ne[0], rows = ws.mask->ne[1];
            std::vector<ggml_fp16_t> m((size_t) (cols * rows), ggml_fp32_to_fp16(-INFINITY));
            for (int64_t row = 0; row < rows; ++row) {
                std::fill_n(m.begin() + row * cols, rows == 1 ? kv_len : pos0 + row + 1, ggml_fp32_to_fp16(0.0f));
            }
            put(ws.mask, m.data());
        }
        return stable ? ggml_backend_graph_compute_async(backend, ws.gf) == GGML_STATUS_SUCCESS
                      : ggml_backend_graph_compute(backend, ws.gf) == GGML_STATUS_SUCCESS;
    };
    const int want_top_n = (device_draft && draft_top_n > 0) ? draft_top_n : 0;
    if (stable && !measure && ws.gf && ws.kv_bucket == span && ws.top_n == want_top_n) {
        if (!run()) { clear_qwen4exp_decode_workspace(ws); return false; }
        ++ws.replays;
        ++ws.since_build_replays;
        return true;
    }

    const size_t mtp_nodes = qwen4exp_mtp_graph_nodes(w);
    if (ws.ctx == nullptr) {
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * mtp_nodes + ggml_graph_overhead_custom(mtp_nodes, false) + (1u << 16);
        ip.no_alloc = true;
        ws.ctx = ggml_init(ip);
        if (!ws.ctx) return false;
    } else {
        // A draft rank rebuilds the same topology at the same addresses for a new
        // bucket: its captures stay and are updated at the next capture. When
        // switching between argmax (top_n=0) and stochastic top-k (top_n>0), the
        // graph topology changes, so retire native captures and re-plan gallocr.
        if (!stable || ws.top_n != want_top_n) {
            ggml_backend_cuda_graph_invalidate_range(backend, ggml_get_mem_buffer(ws.ctx), ggml_get_mem_size(ws.ctx));
            ws.planned = false;
        }
        ggml_reset(ws.ctx);
    }
    ws.gf = nullptr;
    ws.top_ids = nullptr;
    ws.top_vals = nullptr;
    ws.top_n = 0;
    ws.backend = backend;
    ws.model = &w;
    ws.max_ctx = cache.max_ctx;
    ggml_context * ctx = ws.ctx;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, mtp_nodes, false);
    gf->uid = ggml_graph_next_uid();

    ws.inp_emb = chain ? ggml_get_rows(ctx, w.mtp_embd,
        ggml_view_1d(ctx, cache.mtp_chain_ids, 1, (draft_rank - 1) * sizeof(int32_t)))
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    ws.hidden_in = chain ? cache.mtp_chain_hidden : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H * hc, T);
    ws.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * T);
    ws.kv_row = stable ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T) : nullptr;
    ws.mask = stable ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, span, 1)
            : !kv_only && !last_only && T > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv_len, T) : nullptr;
    if (!chain) { ggml_set_input(ws.inp_emb); ggml_set_input(ws.hidden_in); }
    for (ggml_tensor * t : {ws.positions, ws.kv_row, ws.mask}) if (t) ggml_set_input(t);

    ggml_tensor * res = mtp_input(ctx, w, ws.inp_emb, ws.hidden_in);

    // One trunk-style layer (upstream-order HC helpers; dense attention on the draft layer's own K/V).
    const Qwen4ExpLayer & L = w.mtp;
    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = hc_mix(ctx, gf, res, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject, &inject,
                               H, hc, w.rms_eps, w.lora.get());
    // Decode still attends densely over the entire prompt; prefill only fills its K/V.
    cur = build_full_attn(ctx, gf, cur, L, w, cache.mtp_k, cache.mtp_v, /*indexer_k=*/nullptr, /*indexer_raw=*/nullptr,
                          ws.positions, ws.mask, ws.kv_row, span, pos0, /*ratio=*/4, /*n_pooled=*/0, QSA_DENSE,
                          nullptr, nullptr, kv_only, last_only, device_draft ? cache.mtp_window : 0);
    ggml_tensor * draft_hidden = nullptr, * logits = nullptr;
    if (!kv_only) {
        const int64_t output_T = last_only ? 1 : T;
        if (last_only && T > 1) {
            res = ggml_view_3d(ctx, res, H, hc, 1, res->nb[1], res->nb[2], (T - 1) * res->nb[2]);
            inject = ggml_view_2d(ctx, inject, hc, 1, inject->nb[1], (T - 1) * inject->nb[1]);
        }
        ggml_tensor * ffn_fused = hc_combine_norm(ctx, inject, res, cur,
            ggml_reshape_2d(ctx, L.hc_ffn_norm, H, hc), H, hc, output_T, w.rms_eps);
        res = hc_norm_res(ctx, ffn_fused, H, hc, output_T);
        cur = hc_mix_from_xn(ctx, gf, hc_norm_xn(ctx, ffn_fused, H, hc, output_T),
                             L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, &inject, H, hc, w.lora.get());
        ggml_tensor * moe_out = build_moe(ctx, cur, L, w, nullptr, nullptr, T <= QWEN4EXP_MTP_MAX_VERIFY ? gf : nullptr);
        ggml_tensor * last = nullptr;
        ggml_tensor * head = nullptr;
        if (output_T == 1) {
            ggml_tensor * head_fused = hc_combine_norm(ctx, inject, res, moe_out,
                ggml_reshape_2d(ctx, w.mtp_head_norm, H, hc), H, hc, 1, w.rms_eps);
            res = hc_norm_res(ctx, head_fused, H, hc, 1);
            last = res;
            draft_hidden = out_hidden ? ggml_cont(ctx, last) : nullptr;
            if (draft_hidden) { ggml_set_output(draft_hidden); ggml_build_forward_expand(gf, draft_hidden); }
            head = hc_mix_from_xn(ctx, gf, hc_norm_xn(ctx, head_fused, H, hc, 1),
                                  w.mtp_head_down, w.mtp_head_up, nullptr, nullptr, H, hc, w.lora.get());
        } else {
            res = hc_combine(ctx, res, moe_out, inject, H, hc, output_T);
            last = ggml_view_3d(ctx, res, H, hc, 1, res->nb[1], res->nb[2], (size_t) (output_T - 1) * res->nb[2]);
            draft_hidden = out_hidden ? ggml_cont(ctx, last) : nullptr;
            if (draft_hidden) { ggml_set_output(draft_hidden); ggml_build_forward_expand(gf, draft_hidden); }
            head = hc_mix(ctx, gf, last, w.mtp_head_norm, w.mtp_head_down, w.mtp_head_up, nullptr, nullptr,
                          H, hc, w.rms_eps, w.lora.get());
        }
        logits = device_draft
            ? mtp_subset_logits(ctx, w, head)
            : lora_mul_mat(ctx, w.lora.get(), w.output, head);
        if (device_draft && want_top_n > 0) {
            ws.top_ids = ggml_top_k(ctx, logits, want_top_n);
            ws.top_vals = ggml_get_rows(ctx, ggml_reshape_3d(ctx, logits, 1, logits->ne[0], logits->ne[1]),
                                        ws.top_ids);
            ws.top_n = want_top_n;
            for (ggml_tensor * t : {ws.top_ids, ws.top_vals}) {
                ggml_set_output(t);
                ggml_build_forward_expand(gf, t);
            }
            // All readers of the preceding rank's residual precede this copy.
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, last, H * hc, 1), cache.mtp_chain_hidden));
        } else if (device_draft) {
            ggml_tensor * best = ggml_argmax(ctx, logits);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, best,
                ggml_view_1d(ctx, cache.mtp_chain_ids, 1, draft_rank * sizeof(int32_t))));
            // All readers of the preceding rank's residual precede this copy.
            ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, last, H * hc, 1), cache.mtp_chain_hidden));
        } else {
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        }
    }

    if (measure) {
        graph_memory(backend, ctx, gf, w.gfx1151, *measure);
        measure->host = (size_t) T * (H * (hc + 1) * sizeof(float) + 4 * sizeof(int32_t)) +
                        (device_draft ? sizeof(int32_t) * cache.mtp_draft : (size_t) w.n_vocab * sizeof(float));
        ggml_free(ctx);
        return true;
    }
    if (ws.alloc == nullptr) ws.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    // Re-plan every build (the K/V views move), keeping the allocator's buffer.
    bool ok = ws.alloc && (!ws.planned || ggml_gallocr_reserve(ws.alloc, gf)) && ggml_gallocr_alloc_graph(ws.alloc, gf);
    ws.planned = ok;
    ws.gf = gf;
    ws.kv_bucket = span;
    ok = ok && run();
    if (ok) {
        if (stable) {
            ++ws.builds;
            ws.since_build_replays = 0;
        }
        out_logits.resize(kv_only || device_draft ? 0 : (size_t) w.n_vocab);
        if (logits && !device_draft) ggml_backend_tensor_get(logits, out_logits.data(), 0, sizeof(float) * w.n_vocab);
        if (out_hidden) {
            out_hidden->resize((size_t) H * hc);
            ggml_backend_tensor_get(draft_hidden, out_hidden->data(), 0, out_hidden->size() * sizeof(float));
        }
    } else {
        clear_qwen4exp_decode_workspace(ws);
    }
    return ok;
}

}  // namespace

bool qwen4exp_mtp_forward(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                          const int32_t * tokens, const float * hidden, int n, int pos0,
                          std::vector<float> & out_logits, std::vector<float> * out_hidden,
                          bool kv_only, bool last_only, const float * emb_override) {
    if (!w.mtp_eh_proj || !cache.mtp_k || (!tokens && !emb_override) || !hidden || n <= 0 || pos0 < 0 || pos0 + n > cache.max_ctx ||
        (kv_only && (out_hidden || last_only))) {
        return false;
    }
    // Keep the original slices even for K/V-only prefill: matmul dispatch/numerics depend on batch width.
    if (pos0 + n > cache.kv_dirty_rows) cache.kv_dirty_rows = pos0 + n;
    constexpr int slice = 512;
    const size_t hd = (size_t) w.n_embd * w.n_hc;
    for (int i = 0; i < n; i += slice) {
        const int m = std::min(slice, n - i);
        const float * emb_slice = emb_override ? emb_override + (size_t) i * (size_t) w.n_embd : nullptr;
        if (!mtp_forward_batch(backend, w, cache, tokens ? tokens + i : nullptr, hidden + (size_t) i * hd, m, pos0 + i,
                               out_logits, i + m == n ? out_hidden : nullptr, kv_only, last_only, -1, nullptr, emb_slice)) {
            return false;
        }
    }
    return true;
}

namespace {

// The draft layer reads none of the recurrent states the verify rollback restores (its own K/V, the chain tensors and
// graph-local rows only), so its ranks run beside that copy batch; the caller's synchronize joins it.
struct MtpSideOverlap {
    ggml_backend_t b;
    explicit MtpSideOverlap(ggml_backend_t b) : b(b) { ggml_backend_cuda_set_side_overlap(b, true); }
    ~MtpSideOverlap() { ggml_backend_cuda_set_side_overlap(b, false); }
};

bool mtp_draft_args_ok(const Qwen4ExpWeights & w, const Qwen4ExpCache & cache, const int32_t * tokens,
                       const float * hidden, int n, int pos0, int k) {
    return k >= 1 && k <= cache.mtp_draft && n >= 1 && n <= cache.mtp_draft + 1 && pos0 >= 0 &&
           pos0 + n + k - 1 <= cache.max_ctx && tokens && hidden && w.mtp_output && w.mtp_embd &&
           cache.mtp_chain_hidden && cache.mtp_chain_ids && !w.mtp_vocab_dyn.write_failed;
}

// Ranks [0, ranks) of one cache's draft, queued on the stream. The first rank replaces every retained authoritative
// K/V pair; later ranks read the preceding GPU argmax and HC residual directly. MTP has no PLE.
bool mtp_draft_launch(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                      const int32_t * tokens, const float * hidden, int n, int pos0, int ranks) {
    if (pos0 + n + ranks > cache.kv_dirty_rows) cache.kv_dirty_rows = pos0 + n + ranks;
    std::vector<float> unused;
    for (int rank = 0; rank < ranks; ++rank) {
        if (!mtp_forward_batch(backend, w, cache, tokens, hidden, rank ? 1 : n,
                                rank ? pos0 + n + rank - 1 : pos0, unused, nullptr,
                                false, true, rank)) return false;
    }
    return true;
}

// Every cache's first k draft ids, read behind the queued ranks with one wait, mapped to vocabulary ids.
bool mtp_draft_read(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache * const * caches, int n_caches,
                    int k, std::vector<int32_t> * drafts) {
    std::vector<int32_t *> ids((size_t) n_caches, nullptr);
    for (int s = 0; s < n_caches; ++s) {
        Qwen4ExpCache & cache = *caches[s];
        const ggml_tensor * chain = cache.mtp_chain_ids;
        const ggml_backend_buffer_t chain_buf = chain->view_src ? chain->view_src->buffer : chain->buffer;
        ids[(size_t) s] = chain_buf &&
            ggml_backend_buffer_get_type(chain_buf) == ggml_backend_get_default_buffer_type(backend)
            ? (int32_t *) qwen4exp_pinned(backend, cache.mtp_ids_host, sizeof(int32_t) * cache.mtp_draft) : nullptr;
        if (ids[(size_t) s]) ggml_backend_tensor_get_async(backend, chain, ids[(size_t) s], 0, k * sizeof(int32_t));
    }
    ggml_backend_synchronize(backend);
    for (int s = 0; s < n_caches; ++s) {
        std::vector<int32_t> & d = drafts[s];
        d.resize((size_t) k);
        if (ids[(size_t) s]) std::memcpy(d.data(), ids[(size_t) s], k * sizeof(int32_t));
        else ggml_backend_tensor_get(caches[s]->mtp_chain_ids, d.data(), 0, k * sizeof(int32_t));
        for (int32_t & id : d) {
            if (id < 0 || (size_t) id >= w.mtp_vocab_ids.size()) return false;
            id = w.mtp_vocab_ids[id];
        }
    }
    return true;
}

// The metadata a rank graph needs (tensors, graph, a margin).
size_t mtp_rank_graph_bytes(const Qwen4ExpWeights & w) {
    const size_t n = qwen4exp_mtp_graph_nodes(w);
    return ggml_tensor_overhead() * n + ggml_graph_overhead_custom(n, false) + (1u << 16);
}

// The nodes of rank `rank`'s graph over n slots (mtp_rank_slots) in ctx, slot s attending over spans[s] draft keys;
// ws.positions, ws.kv_row and ws.mask are its inputs.
ggml_cgraph * build_mtp_rank_nodes(ggml_context * ctx, const Qwen4ExpWeights & w, Qwen4ExpCache * const * caches,
                                   const std::vector<int64_t> & spans, int n, int rank,
                                   Qwen4ExpBatchedDecodeWorkspace & ws) {
    const int64_t H = w.n_embd, hc = w.n_hc, D = w.n_embd_head_k, Hq = w.n_head, Hk = w.n_head_kv;
    const int64_t max_span = *std::max_element(spans.begin(), spans.end());
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, qwen4exp_mtp_graph_nodes(w), false);
    gf->uid = ggml_graph_next_uid();
    ws.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n);
    ws.kv_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ws.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_span, n);
    for (ggml_tensor * t : {ws.positions, ws.kv_row, ws.mask}) ggml_set_input(t);
    ggml_tensor * emb = nullptr, * hid = nullptr;
    for (int s = 0; s < n; ++s) {
        ggml_tensor * e = ggml_get_rows(ctx, w.mtp_embd,
            ggml_view_1d(ctx, caches[s]->mtp_chain_ids, 1, (rank - 1) * sizeof(int32_t)));
        emb = emb ? ggml_concat(ctx, emb, e, 1) : e;
        hid = hid ? ggml_concat(ctx, hid, caches[s]->mtp_chain_hidden, 1) : caches[s]->mtp_chain_hidden;
    }
    ggml_tensor * res = mtp_input(ctx, w, emb, hid);
    const Qwen4ExpLayer & L = w.mtp;
    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = hc_mix(ctx, gf, res, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inject,
                               &inject, H, hc, w.rms_eps, w.lora.get());
    // The draft layer's attention: one row per slot against its own draft K/V (as its stable rank graph attends).
    ggml_tensor * qfull = mm(ctx, w.lora.get(), L.wq, cur);
    ggml_tensor * k_proj = mm(ctx, w.lora.get(), L.wk, cur);
    ggml_tensor * v_proj = mm(ctx, w.lora.get(), L.wv, cur);
    if (gf && cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY) {
        ggml_build_forward_expand(gf, qfull);
        ggml_build_forward_expand(gf, k_proj);
        ggml_build_forward_expand(gf, v_proj);
    }
    const Qwen4ExpAttnQkv qkv = attn_qkv(ctx, L, w, qfull, k_proj, v_proj, ws.positions);
    ggml_tensor * rows = nullptr;
    for (int s = 0; s < n; ++s) {
        ggml_tensor * k_cache = caches[s]->mtp_k, * v_cache = caches[s]->mtp_v;
        ggml_tensor * kv_row = ggml_view_1d(ctx, ws.kv_row, 1, (size_t) s * sizeof(int32_t));
        ggml_tensor * krow = ggml_reshape_3d(ctx, ggml_view_2d(ctx, qkv.k, D, Hk, qkv.k->nb[1], s * qkv.k->nb[2]),
                                             D, 1, Hk);
        ggml_tensor * vrow = ggml_reshape_3d(ctx, ggml_view_2d(ctx, qkv.v, D, Hk, qkv.v->nb[1], s * qkv.v->nb[2]),
                                             D, 1, Hk);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_cache, krow, kv_row));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_cache, vrow, kv_row));
        const int64_t span = spans[(size_t) s];
        ggml_tensor * kfull = ggml_view_3d(ctx, k_cache, D, span, Hk, k_cache->nb[1], k_cache->nb[2], 0);
        ggml_tensor * vfull = ggml_view_3d(ctx, v_cache, D, span, Hk, v_cache->nb[1], v_cache->nb[2], 0);
        // One query row: flash attention reads Q through its strides (as the slot's own rank graph does).
        ggml_tensor * qs = ggml_permute(ctx, ggml_view_3d(ctx, qkv.q, D, Hq, 1, qkv.q->nb[1], qkv.q->nb[2],
                                                          (size_t) s * qkv.q->nb[2]), 0, 2, 1, 3);
        ggml_tensor * mr = ggml_view_2d(ctx, ws.mask, span, 1, ws.mask->nb[1], (size_t) s * ws.mask->nb[1]);
        ggml_tensor * attn = ggml_flash_attn_ext(ctx, qs, kfull, vfull, mr, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
        attn = ggml_reshape_2d(ctx, attn, D * Hq, 1);
        rows = rows ? ggml_concat(ctx, rows, attn, 1) : attn;
    }
    cur = mm(ctx, w.lora.get(), L.wo, ggml_mul(ctx, rows, ggml_sigmoid(ctx, qkv.gate)));
    ggml_tensor * ffn_fused = hc_combine_norm(ctx, inject, res, cur,
        ggml_reshape_2d(ctx, L.hc_ffn_norm, H, hc), H, hc, n, w.rms_eps);
    res = hc_norm_res(ctx, ffn_fused, H, hc, n);
    cur = hc_mix_from_xn(ctx, gf, hc_norm_xn(ctx, ffn_fused, H, hc, n),
                         L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inject, &inject, H, hc, w.lora.get());
    ggml_tensor * moe_out = build_moe(ctx, cur, L, w, nullptr, nullptr, gf);
    ggml_tensor * head_fused = hc_combine_norm(ctx, inject, res, moe_out,
        ggml_reshape_2d(ctx, w.mtp_head_norm, H, hc), H, hc, n, w.rms_eps);
    res = hc_norm_res(ctx, head_fused, H, hc, n);
    ggml_tensor * head = hc_mix_from_xn(ctx, gf, hc_norm_xn(ctx, head_fused, H, hc, n),
                                        w.mtp_head_down, w.mtp_head_up, nullptr, nullptr, H, hc, w.lora.get());
    ggml_tensor * best = ggml_argmax(ctx, mtp_subset_logits(ctx, w, head));   // [n]
    for (int s = 0; s < n; ++s) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_1d(ctx, best, 1, (size_t) s * sizeof(int32_t)),
            ggml_view_1d(ctx, caches[s]->mtp_chain_ids, 1, rank * sizeof(int32_t))));
    }
    // All readers of the preceding rank's residuals precede these copies.
    for (int s = 0; s < n; ++s) {
        ggml_tensor * last = ggml_view_3d(ctx, res, H, hc, 1, res->nb[1], res->nb[2], (size_t) s * res->nb[2]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_reshape_2d(ctx, last, H * hc, 1),
                                               caches[s]->mtp_chain_hidden));
    }
    return gf;
}

// Draft rank `rank` (>= 1) of every slot in one graph, queued on the stream: slot s's row embeds its previous rank's
// argmax and carries its HC residual (its chain tensors), attends at pos[s] over its own draft K/V (a 256-token bucket
// behind column s of the mask), and writes its argmax and residual back. The projections, the MoE and the head run
// once over all rows. The graph is retained while the slots and their buckets stay; positions, K/V rows and the mask
// are its inputs.
bool mtp_rank_slots(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache * const * caches,
                    const int * pos, int n, int rank, Qwen4ExpBatchedDecodeWorkspace & ws) {
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    std::vector<int64_t> spans((size_t) n);
    int64_t max_span = 0;
    for (int s = 0; s < n; ++s) {
        spans[(size_t) s] = qwen4exp_draft_kv_bucket(caches[s]->max_ctx, (int64_t) pos[s] + 1);
        max_span = std::max(max_span, spans[(size_t) s]);
    }
    const bool same = ws.gf && ws.backend == backend && ws.model == &w &&
                      ws.spans == spans &&
                      ws.caches.size() == (size_t) n &&
                      std::equal(ws.caches.begin(), ws.caches.end(), caches);
    if (!same) {
        if (ws.ctx == nullptr) {
            ggml_init_params ip{};
            ip.mem_size = mtp_rank_graph_bytes(w);
            ip.no_alloc = true;
            ws.ctx = ggml_init(ip);
            if (!ws.ctx) return false;
        } else {
            // New buckets for the same slots rebuild the same topology at the same addresses: its captures stay and
            // update at the next capture. Other slots retire them before the addresses are recycled.
            const bool same_slots = ws.caches.size() == (size_t) n &&
                                    std::equal(ws.caches.begin(), ws.caches.end(), caches);
            if (!same_slots) {
                ggml_backend_cuda_graph_invalidate_range(backend, ggml_get_mem_buffer(ws.ctx), ggml_get_mem_size(ws.ctx));
            }
            ggml_reset(ws.ctx);
        }
        ws.gf = nullptr;
        ws.backend = backend;
        ws.model = &w;
        ggml_cgraph * gf = build_mtp_rank_nodes(ws.ctx, w, caches, spans, n, rank, ws);
        if (ws.alloc == nullptr) ws.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        const bool ok = ws.alloc && (!ws.planned || ggml_gallocr_reserve(ws.alloc, gf)) &&
                        ggml_gallocr_alloc_graph(ws.alloc, gf);
        ws.planned = ok;
        if (!ok) { clear_qwen4exp_batched_decode_workspace(ws); return false; }
        ws.gf = gf;
        ws.spans = spans;
        ws.caches.assign(caches, caches + n);
        ++ws.builds;
    } else {
        ++ws.replays;
    }
    // Inputs from pinned staging in stream order (the caller's wait releases it before the next use).
    std::vector<int32_t> ints((size_t) 5 * n, 0);   // M-RoPE section-major (section 3 stays zero), then K/V rows
    for (int s = 0; s < n; ++s) {
        int32_t mrope[4];
        caches[s]->rope.fill_one(mrope, pos[s]);
        ints[(size_t) s]         = mrope[0];
        ints[(size_t) (n + s)]   = mrope[1];
        ints[(size_t) (2 * n + s)] = mrope[2];
        ints[(size_t) (4 * n + s)] = pos[s];
    }
    const int64_t mask_cols = ws.mask->ne[0];
    std::vector<ggml_fp16_t> m((size_t) (mask_cols * n), ggml_fp32_to_fp16(-INFINITY));
    for (int s = 0; s < n; ++s) std::fill_n(m.begin() + s * mask_cols, pos[s] + 1, ggml_fp32_to_fp16(0.0f));
    const size_t pos_bytes = ggml_nbytes(ws.positions), row_bytes = ggml_nbytes(ws.kv_row);
    const size_t mask_bytes = ggml_nbytes(ws.mask);
    char * staging = qwen4exp_pinned(backend, ws.host_in, qwen4exp_stage_bytes(pos_bytes) +
                                     qwen4exp_stage_bytes(row_bytes) + qwen4exp_stage_bytes(mask_bytes));
    if (!staging) return false;
    size_t off = 0;
    auto put = [&](ggml_tensor * t, const void * data, size_t bytes) {
        std::memcpy(staging + off, data, bytes);
        ggml_backend_tensor_set_async(backend, t, staging + off, 0, bytes);
        off += qwen4exp_stage_bytes(bytes);
    };
    put(ws.positions, ints.data(), pos_bytes);
    put(ws.kv_row, ints.data() + 4 * n, row_bytes);
    put(ws.mask, m.data(), mask_bytes);
    if (ggml_backend_graph_compute_async(backend, ws.gf) != GGML_STATUS_SUCCESS) {
        clear_qwen4exp_batched_decode_workspace(ws);
        return false;
    }
    return true;
}

}  // namespace

bool qwen4exp_mtp_draft(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                        const int32_t * tokens, const float * hidden, int n, int pos0, int k,
                        std::vector<int32_t> & drafts) {
    drafts.clear();
    if (!mtp_draft_args_ok(w, cache, tokens, hidden, n, pos0, k)) return false;
    {
        const MtpSideOverlap overlap(backend);
        if (!mtp_draft_launch(backend, w, cache, tokens, hidden, n, pos0, k)) return false;
    }
    Qwen4ExpCache * one = &cache;
    return mtp_draft_read(backend, w, &one, 1, k, &drafts);
}

bool qwen4exp_mtp_draft_slots(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache * const * caches,
        const int32_t * const * tokens, const float * const * hidden, const int * n, const int * pos0, int n_slots,
        int k, std::vector<Qwen4ExpBatchedDecodeWorkspace> & ranks, std::vector<std::vector<int32_t>> & drafts) {
    drafts.assign((size_t) std::max(0, n_slots), {});
    if (n_slots < 1 || !caches) return false;
    bool batched = n_slots > 1 && ranks.size() >= (size_t) k;
    for (int s = 0; s < n_slots; ++s) {
        if (!mtp_draft_args_ok(w, *caches[s], tokens[s], hidden[s], n[s], pos0[s], k)) return false;
        batched = batched && caches[s]->mtp_window == 0 && caches[s]->mtp_k;
    }
    {
        const MtpSideOverlap overlap(backend);
        for (int s = 0; s < n_slots; ++s) {
            if (!mtp_draft_launch(backend, w, *caches[s], tokens[s], hidden[s], n[s], pos0[s], batched ? 1 : k)) {
                return false;
            }
        }
        std::vector<int> pos((size_t) n_slots);
        for (int rank = 1; batched && rank < k; ++rank) {
            for (int s = 0; s < n_slots; ++s) {
                pos[(size_t) s] = pos0[s] + n[s] + rank - 1;
                if (pos[(size_t) s] + 1 > caches[s]->kv_dirty_rows) {
                    caches[s]->kv_dirty_rows = pos[(size_t) s] + 1;
                }
            }
            if (!mtp_rank_slots(backend, w, caches, pos.data(), n_slots, rank, ranks[(size_t) rank])) return false;
        }
    }
    return mtp_draft_read(backend, w, caches, n_slots, k, drafts.data());
}

bool qwen4exp_mtp_catch_up(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                           Qwen4ExpMtpPending & pending, size_t keep, int max_rows,
                           const float * emb_override) {
    const size_t hd = (size_t) w.n_embd * w.n_hc;
    std::vector<float> unused;
    size_t emb_off = 0;
    while (pending.tok.size() > keep) {
        const int n = (int) std::min(pending.tok.size() - keep, (size_t) std::max(1, max_rows));
        const float * emb_slice = emb_override ? emb_override + emb_off * (size_t) w.n_embd : nullptr;
        if (!qwen4exp_mtp_forward(backend, w, cache, pending.tok.data(), pending.h.data(), n, pending.pos,
                                  unused, nullptr, /*kv_only=*/true, /*last_only=*/false, emb_slice)) return false;
        pending.tok.erase(pending.tok.begin(), pending.tok.begin() + n);
        pending.h.erase(pending.h.begin(), pending.h.begin() + (std::ptrdiff_t) ((size_t) n * hd));
        pending.pos += n;
        emb_off += (size_t) n;
    }
    return true;
}

namespace {

bool q4_mtp_copy_output_row_async(ggml_backend_t backend,
                                  ggml_tensor * src_table, int64_t src_row,
                                  ggml_tensor * dst_table, int64_t dst_row) {
    if (!backend || !src_table || !dst_table) return false;
    alignas(16) char mem[4096];
    ggml_init_params ip{sizeof(mem), mem, /*no_alloc=*/true};
    ggml_context * vctx = ggml_init(ip);
    if (!vctx) return false;
    ggml_tensor * sv = ggml_view_2d(vctx, src_table, src_table->ne[0], 1,
                                    src_table->nb[1], (size_t) src_row * src_table->nb[1]);
    ggml_tensor * dv = ggml_view_2d(vctx, dst_table, dst_table->ne[0], 1,
                                    dst_table->nb[1], (size_t) dst_row * dst_table->nb[1]);
    if (!sv || !dv ||
        ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS ||
        ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
        ggml_free(vctx);
        return false;
    }
    ggml_backend_tensor_copy_async(backend, backend, sv, dv);
    ggml_free(vctx);
    return true;
}

bool q4_mtp_dyn_ready(ggml_backend_t backend, const Qwen4ExpWeights & w) {
    if (!backend || !w.mtp_vocab_dyn.enabled() ||
        !w.output || !w.output->buffer ||
        !w.mtp_output || !w.mtp_output->buffer ||
        !w.mtp_embd || !w.mtp_embd->buffer ||
        !w.mtp_vocab_ids_dev || !w.mtp_vocab_ids_dev->buffer ||
        w.output->type != w.mtp_output->type ||
        w.output->ne[0] != w.n_embd || w.mtp_output->ne[0] != w.n_embd) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w.output->buffer));
    ggml_backend_dev_t dst_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w.mtp_output->buffer));
    return dev != nullptr && dev == src_dev && dev == dst_dev;
}

bool q4_mtp_write_slot(ggml_backend_t backend, const Qwen4ExpWeights & w,
                       int32_t slot, int32_t tok, std::vector<float> & emb_scratch) {
    emb_scratch.resize((size_t) w.n_embd);
    if (!w.embedder.embed(&tok, 1, emb_scratch.data())) return false;
    if (!q4_mtp_copy_output_row_async(backend, w.output, (int64_t) tok, w.mtp_output, (int64_t) slot)) {
        return false;
    }
    ggml_backend_tensor_set(w.mtp_embd, emb_scratch.data(),
                            (size_t) slot * (size_t) w.n_embd * sizeof(float),
                            (size_t) w.n_embd * sizeof(float));
    return true;
}

}  // namespace

void qwen4exp_mtp_vocab_restore_canonical(ggml_backend_t backend, const Qwen4ExpWeights & w) {
    if (!q4_mtp_dyn_ready(backend, w)) return;
    if (!w.mtp_vocab_dyn.is_dirty() && w.mtp_vocab_dyn.owner_id == 0) return;
    std::vector<std::pair<int32_t, int32_t>> restored;
    w.mtp_vocab_dyn.plan_restore(restored);
    if (restored.empty()) {
        w.mtp_vocab_dyn.owner_id = 0;
        return;
    }
    ggml_backend_synchronize(backend);
    std::vector<float> emb_scratch;
    int32_t min_slot = restored[0].first, max_slot = restored[0].first;
    for (const auto & p : restored) {
        if (!q4_mtp_write_slot(backend, w, p.first, p.second, emb_scratch)) {
            w.mtp_vocab_dyn.write_failed = true;
            return;
        }
        if (p.first < min_slot) min_slot = p.first;
        if (p.first > max_slot) max_slot = p.first;
    }
    w.mtp_vocab_dyn.commit_restore(w.mtp_vocab_ids);
    ggml_backend_tensor_set(w.mtp_vocab_ids_dev,
                            w.mtp_vocab_ids.data() + min_slot,
                            (size_t) min_slot * sizeof(int32_t),
                            (size_t) (max_slot - min_slot + 1) * sizeof(int32_t));
}

void qwen4exp_mtp_vocab_reset(ggml_backend_t backend, const Qwen4ExpWeights & w,
                              uint64_t owner_id, const int32_t * prompt_tokens, int n_prompt) {
    if (owner_id == 0 || !q4_mtp_dyn_ready(backend, w)) return;
    qwen4exp_mtp_vocab_restore_canonical(backend, w);
    if (!w.mtp_vocab_dyn.enabled()) return;
    w.mtp_vocab_dyn.owner_id = owner_id;
    if (!prompt_tokens || n_prompt <= 0) return;

    const int max_warm = (int) (w.mtp_vocab_dyn.ring_slots.size() / 2);
    int admitted = 0;
    int32_t min_slot = INT32_MAX, max_slot = -1;
    std::vector<float> emb_scratch;
    for (int i = n_prompt - 1; i >= 0 && admitted < max_warm; --i) {
        const int32_t tok = prompt_tokens[i];
        if (tok < 0 || tok >= w.n_vocab) continue;
        if (w.mtp_vocab_dyn.g2l[(size_t) tok] >= 0) continue;
        int32_t slot = -1;
        if (!w.mtp_vocab_dyn.admit(w.mtp_vocab_ids, tok, slot)) continue;
        if (!q4_mtp_write_slot(backend, w, slot, tok, emb_scratch)) {
            qwen4exp_mtp_vocab_restore_canonical(backend, w);
            w.mtp_vocab_dyn.write_failed = true;
            return;
        }
        if (slot < min_slot) min_slot = slot;
        if (slot > max_slot) max_slot = slot;
        ++admitted;
    }
    if (admitted > 0 && min_slot <= max_slot) {
        ggml_backend_tensor_set(w.mtp_vocab_ids_dev,
                                w.mtp_vocab_ids.data() + min_slot,
                                (size_t) min_slot * sizeof(int32_t),
                                (size_t) (max_slot - min_slot + 1) * sizeof(int32_t));
    }
}

void qwen4exp_mtp_vocab_observe(ggml_backend_t backend, const Qwen4ExpWeights & w,
                                uint64_t owner_id, const int32_t * emitted_tokens, int n_emitted) {
    if (!emitted_tokens || n_emitted <= 0 || owner_id == 0) return;
    if (!q4_mtp_dyn_ready(backend, w) || w.mtp_vocab_dyn.owner_id != owner_id) return;
    std::vector<float> emb_scratch;
    for (int i = 0; i < n_emitted; ++i) {
        const int32_t tok = emitted_tokens[i];
        if (tok < 0 || tok >= w.n_vocab || w.mtp_vocab_dyn.g2l[(size_t) tok] >= 0) continue;
        int32_t slot = -1;
        if (!w.mtp_vocab_dyn.admit(w.mtp_vocab_ids, tok, slot)) continue;
        if (!q4_mtp_write_slot(backend, w, slot, tok, emb_scratch)) {
            qwen4exp_mtp_vocab_restore_canonical(backend, w);
            w.mtp_vocab_dyn.write_failed = true;
            return;
        }
        ggml_backend_tensor_set(w.mtp_vocab_ids_dev,
                                &w.mtp_vocab_ids[(size_t) slot],
                                (size_t) slot * sizeof(int32_t), sizeof(int32_t));
    }
}

// Stochastic MTP drafting via cached GPU top-k (32 candidates, 256 B D2H per rank):
// each rank runs its retained draft graph with top_n=32, samples a subset token from
// q_rank on the host, uploads the 4 B subset index to cache.mtp_chain_ids[rank] for
// the next rank, and returns both full-vocab draft IDs and normalized draft distributions.
bool mtp_draft_stochastic(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                          const int32_t * tokens, const float * hidden, int n, int pos0, int k,
                          const SamplerCfg & sampler, std::mt19937_64 & rng,
                          std::vector<int32_t> & drafts,
                          std::vector<std::vector<std::pair<float, int>>> & draft_dists) {
    drafts.clear();
    draft_dists.clear();
    if (!mtp_draft_args_ok(w, cache, tokens, hidden, n, pos0, k)) return false;
    const int mtp_vocab = (int) w.mtp_vocab_ids.size();
    const int draft_top_n = std::min(32, mtp_vocab - 1);
    if (draft_top_n < 2) return false;
    if (pos0 + n + k > cache.kv_dirty_rows) cache.kv_dirty_rows = pos0 + n + k;

    drafts.resize((size_t) k);
    draft_dists.resize((size_t) k);
    std::vector<float> unused;
    std::vector<float> top_vals((size_t) draft_top_n);
    std::vector<int32_t> top_ids((size_t) draft_top_n);
    std::vector<std::pair<float, int>> q_sub;
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    const ggml_backend_buffer_type_t device_buft = ggml_backend_get_default_buffer_type(backend);
    const ggml_tensor * chain = cache.mtp_chain_ids;
    const ggml_backend_buffer_t chain_buf = chain->view_src ? chain->view_src->buffer : chain->buffer;
    int32_t * pinned_ids = (chain_buf && ggml_backend_buffer_get_type(chain_buf) == device_buft)
        ? (int32_t *) qwen4exp_pinned(backend, cache.mtp_ids_host, sizeof(int32_t) * (size_t) cache.mtp_draft)
        : nullptr;

    const MtpSideOverlap overlap(backend);
    const bool stable = (cache.mtp_window == 0);
    const size_t vals_bytes = (size_t) draft_top_n * sizeof(float);
    const size_t ids_bytes = (size_t) draft_top_n * sizeof(int32_t);
    const size_t out_stage_bytes = qwen4exp_stage_bytes(vals_bytes) + qwen4exp_stage_bytes(ids_bytes);

    for (int rank = 0; rank < k; ++rank) {
        if (!mtp_forward_batch(backend, w, cache, tokens, hidden, rank ? 1 : n,
                               rank ? pos0 + n + rank - 1 : pos0, unused, nullptr,
                               false, true, rank, nullptr, nullptr, draft_top_n)) {
            return false;
        }
        Qwen4ExpDecodeWorkspace & ws = !stable ? cache.mtp_workspace
            : rank > 0 ? cache.mtp_rank_workspace[rank] : cache.mtp_catchup_workspace[n];
        if (!ws.top_vals || !ws.top_ids || ws.top_n != draft_top_n) return false;

        if (!cache.mtp_draft_ev) {
            cache.mtp_draft_ev = ggml_backend_event_new(ggml_backend_get_device(backend));
        }
        char * out_stage = stable ? qwen4exp_pinned(backend, ws.host_out, out_stage_bytes) : nullptr;
        if (out_stage && ws.top_vals->buffer && ws.top_ids->buffer &&
            ggml_backend_buffer_get_type(ws.top_vals->buffer) == device_buft &&
            ggml_backend_buffer_get_type(ws.top_ids->buffer) == device_buft) {
            char * p_vals = out_stage;
            char * p_ids = out_stage + qwen4exp_stage_bytes(vals_bytes);
            ggml_backend_tensor_get_async(backend, ws.top_vals, p_vals, 0, vals_bytes);
            ggml_backend_tensor_get_async(backend, ws.top_ids, p_ids, 0, ids_bytes);
            if (cache.mtp_draft_ev) {
                ggml_backend_event_record(cache.mtp_draft_ev, backend);
                ggml_backend_event_synchronize(cache.mtp_draft_ev);
            } else {
                ggml_backend_synchronize(backend);
            }
            std::memcpy(top_vals.data(), p_vals, vals_bytes);
            std::memcpy(top_ids.data(), p_ids, ids_bytes);
        } else {
            ggml_backend_tensor_get(ws.top_vals, top_vals.data(), 0, vals_bytes);
            ggml_backend_tensor_get(ws.top_ids, top_ids.data(), 0, ids_bytes);
        }

        int32_t chosen_sub = -1;
        auto & q_dist = draft_dists[(size_t) rank];
        q_dist.clear();
        if (topk_sampler_distribution(top_vals.data(), top_ids.data(), draft_top_n, draft_top_n, false,
                                      mtp_vocab, sampler, /*require_exact=*/false, q_sub) && !q_sub.empty()) {
            chosen_sub = sampler_draw(q_sub, unif(rng));
            q_dist.reserve(q_sub.size());
            for (const auto & e : q_sub) {
                q_dist.push_back({e.first, (int) w.mtp_vocab_ids[(size_t) e.second]});
            }
        } else {
            float best_v = -INFINITY;
            int32_t best_id = 0;
            for (int j = 0; j < draft_top_n; ++j) {
                if (top_ids[(size_t) j] >= 0 && top_ids[(size_t) j] < mtp_vocab &&
                    std::isfinite(top_vals[(size_t) j]) &&
                    (top_vals[(size_t) j] > best_v || (top_vals[(size_t) j] == best_v && top_ids[(size_t) j] < best_id))) {
                    best_v = top_vals[(size_t) j];
                    best_id = top_ids[(size_t) j];
                }
            }
            chosen_sub = best_id;
            q_dist.push_back({1.0f, (int) w.mtp_vocab_ids[(size_t) chosen_sub]});
        }
        if (chosen_sub < 0 || chosen_sub >= mtp_vocab) return false;
        drafts[(size_t) rank] = w.mtp_vocab_ids[(size_t) chosen_sub];

        if (rank + 1 < k) {
            if (pinned_ids) {
                pinned_ids[rank] = chosen_sub;
                ggml_backend_tensor_set_async(backend, cache.mtp_chain_ids, pinned_ids + rank,
                                              (size_t) rank * sizeof(int32_t), sizeof(int32_t));
            } else {
                ggml_backend_tensor_set(cache.mtp_chain_ids, &chosen_sub,
                                        (size_t) rank * sizeof(int32_t), sizeof(int32_t));
            }
        }
    }
    return true;
}

bool qwen4exp_mtp_step(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache, int pos,
                       int32_t token, int max_k, AdaptiveSpecWidth * width, Qwen4ExpMtpPending * pending,
                       const std::function<bool(int32_t, const Qwen4ExpRow &, int32_t &)> & sample_row,
                       std::vector<float> & logits, Qwen4ExpMtpStep & step,
                       const std::function<void(std::vector<int32_t> &)> & on_drafts,
                       const int32_t * lookup_drafts, int n_lookup, Qwen4ExpRows rows, int top_n,
                       const Qwen4ExpStochasticSpec * stochastic) {
    step = {};
    const bool lookup = pending != nullptr && lookup_drafts != nullptr && n_lookup > 0;
    const size_t hd = (size_t) w.n_embd * w.n_hc;
    auto graph_builds = [&cache] {
        uint64_t n = 0;
        for (const auto & ws : cache.verify_workspace) n += ws.builds;
        for (const auto & ws : cache.mtp_catchup_workspace) n += ws.builds;
        for (const auto & ws : cache.mtp_rank_workspace) n += ws.builds;
        return n;
    };
    auto graph_warmups = [&cache] {
        uint64_t n = 0;
        for (const auto & ws : cache.verify_workspace) n += std::min<uint64_t>(ws.since_build_replays, 2);
        for (const auto & ws : cache.mtp_catchup_workspace) n += std::min<uint64_t>(ws.since_build_replays, 2);
        for (const auto & ws : cache.mtp_rank_workspace) n += std::min<uint64_t>(ws.since_build_replays, 2);
        return n;
    };
    // Lookup drafts set the width themselves; otherwise the adaptive controller picks it from the acceptance and step
    // costs it has learned. The draft head's own probabilities do not help it here: a width chosen from them, with
    // the drafts read back together, verified narrower batches for no gain (R9700 + Strix Halo: explain 8K
    // 63.3 -> 61.7 tok/s).
    const int n_width = lookup ? std::min(n_lookup, cache.mtp_draft) + 1
                      : width ? width->next_width_cost_aware({}, cache.mtp_draft + 1) : cache.mtp_draft + 1;
    const int k = pending ? std::max(0, std::min(n_width - 1, max_k)) : 0;
    const bool verify = k > 0;
    step.k = k;
    bool use_stochastic = verify && !lookup && stochastic != nullptr &&
        stochastic->sampler != nullptr && stochastic->history != nullptr &&
        stochastic->rng != nullptr && stochastic->on_token &&
        stochastic_spec_eligible(*stochastic->sampler);
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t builds0 = verify ? graph_builds() : 0;
    const uint64_t warmups0 = verify ? graph_warmups() : 0;
    std::vector<int32_t> drafts;
    std::vector<std::vector<std::pair<float, int>>> draft_dists;
    if (verify && lookup) {
        drafts.assign(lookup_drafts, lookup_drafts + k);
    } else if (verify) {
        // After a stretch of plain decode, fold all but the last pair first: a draft catches up at most a verify's.
        if (pending->tok.size() > (size_t) cache.mtp_draft + 1 && !qwen4exp_mtp_catch_up(backend, w, cache, *pending, 1)) {
            step.error = "qwen4exp MTP catch-up failed";
            return false;
        }
        if (use_stochastic) {
            if (!mtp_draft_stochastic(backend, w, cache, pending->tok.data(), pending->h.data(),
                                      (int) pending->tok.size(), pending->pos, k,
                                      *stochastic->sampler, *stochastic->rng, drafts, draft_dists)) {
                use_stochastic = false;
                if (!qwen4exp_mtp_draft(backend, w, cache, pending->tok.data(), pending->h.data(),
                                        (int) pending->tok.size(), pending->pos, k, drafts)) {
                    step.error = "qwen4exp MTP draft failed";
                    return false;
                }
            }
        } else if (!qwen4exp_mtp_draft(backend, w, cache, pending->tok.data(), pending->h.data(),
                                       (int) pending->tok.size(), pending->pos, k, drafts)) {
            step.error = "qwen4exp MTP draft failed";
            return false;
        }
        if (on_drafts) on_drafts(drafts);
    }
    const auto t_draft = std::chrono::steady_clock::now();
    std::array<int32_t, QWEN4EXP_MTP_MAX_VERIFY> in{}, samples{};
    in[0] = token;
    std::copy(drafts.begin(), drafts.end(), in.begin() + 1);
    std::vector<float> hidden;
    Qwen4ExpRowOutputs out;
    out.top_n = rows == Qwen4ExpRows::lazy ? top_n : 0;
    if (use_stochastic && rows == Qwen4ExpRows::lazy && out.top_n == 0) {
        const SamplerCfg & scfg = *stochastic->sampler;
        const bool no_pen = (scfg.rep_pen <= 1.0f && scfg.freq_pen == 0.0f && scfg.pres_pen == 0.0f);
        if (no_pen && scfg.min_p > 0.0f && w.n_vocab > 64) {
            out.top_n = 64;
        }
    }
    const Qwen4ExpForwardResult forward = qwen4exp_forward(backend, w, cache, in.data(), k + 1, pos, logits,
        pending ? &hidden : nullptr, verify, false, nullptr, rows != Qwen4ExpRows::all ? &out : nullptr);
    if (!forward.ok) {
        step.error = "qwen4exp decode forward failed";
        return false;
    }
    const size_t row_bytes = (size_t) w.n_vocab * sizeof(float);
    int read = -1;   // the row `logits` holds when the rows stayed on the device
    auto read_row = [&](int i) {
        if (read != i) {
            logits.resize((size_t) w.n_vocab);
            ggml_backend_tensor_get(forward.logits, logits.data(), (size_t) i * row_bytes, row_bytes);
            read = i;
        }
        return (const float *) logits.data();
    };
    step.draft_s = std::chrono::duration<double>(t_draft - t0).count();
    step.verify_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_draft).count();
    // Rows are sampled lazily, each after its own fed token: no draws for rows past a rejection.
    Qwen4ExpMtpAcceptance & decision = step.decision;
    if (use_stochastic) {
        const SamplerCfg & scfg = *stochastic->sampler;
        const bool no_pen = (scfg.rep_pen <= 1.0f && scfg.freq_pen == 0.0f && scfg.pres_pen == 0.0f);
        std::vector<std::pair<float, int>> p_dist;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int i = 0; i <= k; ++i) {
            stochastic->history->push_back(in[(size_t) i]);
            bool p_ok = false;
            if (out.on_device && out.top_n > 0 && no_pen) {
                p_ok = topk_sampler_distribution(
                    out.top_vals.data() + (size_t) i * (size_t) out.top_n,
                    out.top_ids.data() + (size_t) i * (size_t) out.top_n,
                    out.top_n, out.top_n, false, w.n_vocab, scfg, /*require_exact=*/true, p_dist);
            }
            if (!p_ok) {
                const float * row_ptr = out.on_device
                    ? read_row(i)
                    : ((const float *) logits.data() + (size_t) i * (size_t) w.n_vocab);
                sampler_distribution(row_ptr, w.n_vocab, scfg, *stochastic->history, p_dist);
            }
            if (i < k) {
                int32_t tok = -1;
                const bool acc = stochastic_spec_accept_or_residual(
                    drafts[(size_t) i], p_dist, draft_dists[(size_t) i], w.n_vocab, *stochastic->rng, tok);
                if (tok < 0) {
                    step.error = "qwen4exp empty target sampling distribution";
                    return false;
                }
                step.more = stochastic->on_token(tok);
                decision.emitted[(size_t) decision.n_emitted++] = tok;
                if (acc && tok == drafts[(size_t) i]) {
                    ++decision.n_accepted;
                    if (!step.more) break;
                    continue;
                }
                break;
            } else {
                int32_t tok = !p_dist.empty()
                    ? sampler_draw(p_dist, u01(*stochastic->rng))
                    : (int32_t) sample_logits(out.on_device ? read_row(i)
                        : ((const float *) logits.data() + (size_t) i * (size_t) w.n_vocab),
                        w.n_vocab, scfg, *stochastic->history, *stochastic->rng);
                step.more = stochastic->on_token(tok);
                decision.emitted[(size_t) decision.n_emitted++] = tok;
            }
        }
    } else {
        for (int i = 0; i <= k; ++i) {
            Qwen4ExpRow row;
            if (!out.on_device) {
                row.read = [&logits, &w, i] { return (const float *) logits.data() + (size_t) i * w.n_vocab; };
            } else if (rows == Qwen4ExpRows::greedy) {
                row.picked = true;
                samples[(size_t) i] = out.greedy[(size_t) i];
            } else {
                row.read = [&read_row, i] { return read_row(i); };
                if (out.top_n > 0) {
                    row.top_n = out.top_n;
                    row.top_vals = out.top_vals.data() + (size_t) i * out.top_n;
                    row.top_ids = out.top_ids.data() + (size_t) i * out.top_n;
                }
            }
            step.more = sample_row(in[(size_t) i], row, samples[(size_t) i]);
            decision = qwen4exp_mtp_accept(drafts.data(), k, samples.data(), i + 1);
            if (!step.more || decision.n_accepted != i + 1) break;
        }
    }
    const int retained = decision.n_emitted;
    if (out.on_device && !step.more) {
        read_row(retained - 1);   // generation ends: the caller keeps the last emitted row
    } else if (!out.on_device && rows != Qwen4ExpRows::all) {
        // A graph that read every row: keep the last emitted one, as the device paths leave it.
        logits.erase(logits.begin(), logits.begin() + (size_t) (retained - 1) * w.n_vocab);
        logits.resize((size_t) w.n_vocab);
    }
    if (verify) {
        if (lookup) {
            // The draft layer did not run: its pending pairs are still owed, then the retained ones (as plain
            // decode adds its one pair). The next MTP round catches them all up.
            pending->h.insert(pending->h.end(), hidden.begin(), hidden.begin() + (std::ptrdiff_t) ((size_t) retained * hd));
            pending->tok.insert(pending->tok.end(), decision.emitted.begin(), decision.emitted.begin() + retained);
        } else {
            // Replace every predicted MTP hidden/KV row with the corresponding
            // trunk pair on next catch-up, including after a partial accept.
            pending->h.assign(hidden.begin(), hidden.begin() + (std::ptrdiff_t) ((size_t) retained * hd));
            pending->tok.assign(decision.emitted.begin(), decision.emitted.begin() + retained);
            pending->pos = pos;
        }
        if (!qwen4exp_verify_rollback(backend, w, cache, pos, retained)) {
            step.error = "qwen4exp verify rollback failed";
            return false;
        }
    } else if (pending) {
        pending->h.insert(pending->h.end(), hidden.begin(), hidden.end());
        pending->tok.push_back(decision.emitted[(size_t) retained - 1]);
    }
    // Only a step that replayed its verify and draft graphs times the width; one
    // that built a graph is slower and counts for acceptance alone.
    step.lookup = verify && lookup;
    if (verify) {
        step.round_ms = (graph_builds() != builds0 || graph_warmups() != warmups0) ? -1.0
            : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (verify && width && !step.lookup) width->observe(decision.n_accepted + 1, k + 1, (float) step.round_ms);
    return true;
}

Qwen4ExpForwardResult qwen4exp_forward(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, const int32_t * tokens, int n_tokens, int pos0,
        std::vector<float> & logits, std::vector<float> * out_hidden,
        bool verify, bool mtp_prefill, const Qwen4ExpInputs * inputs, Qwen4ExpRowOutputs * out_rows) {
    return forward_impl(backend, w, cache, tokens, n_tokens, pos0, logits, out_hidden,
                        verify, mtp_prefill, inputs, nullptr, out_rows);
}

Qwen4ExpGraphMemory qwen4exp_graph_memory(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, int n_tokens, int pos0, bool verify) {
    Qwen4ExpGraphMemory memory;
    std::vector<float> unused;
    const int blocks = cache.indexer_blocks;
    const int64_t bucket_base = cache.kv_bucket_base;
    const bool mtp = qwen4exp_verify_supported(cache);
    const int64_t ratio = std::max<int64_t>(1, qsa_ratio(w));
    cache.indexer_blocks = pos0 / ratio <= w.indexer_top_k / ratio ? 0 : (int) (pos0 / ratio);
    const bool ok = forward_impl(backend, w, cache, nullptr, n_tokens, pos0, unused,
                                mtp ? &unused : nullptr, verify, mtp && n_tokens > 1 && !verify,
                                nullptr, &memory).ok;
    cache.indexer_blocks = blocks;
    cache.kv_bucket_base = bucket_base;
    if (!ok) memory.graph = SIZE_MAX;
    return memory;
}

Qwen4ExpGraphMemory qwen4exp_mtp_graph_memory(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, int n_tokens, int pos0) {
    Qwen4ExpGraphMemory memory;
    std::vector<float> unused;
    if (!mtp_forward_batch(backend, w, cache, nullptr, nullptr, n_tokens, pos0,
                           unused, nullptr, false, true, 0, &memory)) memory.graph = SIZE_MAX;
    return memory;
}

Qwen4ExpGraphMemory qwen4exp_mtp_rank_slots_graph_memory(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, int n_slots, int pos) {
    Qwen4ExpGraphMemory memory;
    memory.graph = SIZE_MAX;
    if (n_slots < 1 || n_slots > kQwen4ExpMaxBatchedSlots || !qwen4exp_verify_supported(cache) || !cache.mtp_k ||
        pos < 0 || pos >= cache.max_ctx) return memory;
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    ggml_init_params ip{};
    ip.mem_size = mtp_rank_graph_bytes(w);
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return memory;
    // An allocation plan only: the slots share one cache and nothing runs.
    std::vector<Qwen4ExpCache *> caches((size_t) n_slots, &cache);
    const std::vector<int64_t> spans((size_t) n_slots, qwen4exp_draft_kv_bucket(cache.max_ctx, (int64_t) pos + 1));
    Qwen4ExpBatchedDecodeWorkspace plan;
    ggml_cgraph * gf = build_mtp_rank_nodes(ctx, w, caches.data(), spans, n_slots, 1, plan);
    memory.graph = 0;
    graph_memory(backend, ctx, gf, w.gfx1151, memory);
    ggml_free(ctx);
    return memory;
}

bool qwen4exp_can_batch(const Qwen4ExpWeights & w,
        const Qwen4ExpForwardSegment * segments, int n_segments, bool use_qsa, bool qsa_rows) {
    if (n_segments < 1 || n_segments > kQwen4ExpMaxBatchedSlots) return false;
    for (int s = 0; s < n_segments; ++s) {
        const auto & segment = segments[s];
        if (segment.n_tokens != 1) return false;
        const Qwen4ExpQsaMode mode = qsa_mode(w, *segment.cache, 1, segment.pos0, use_qsa,
                                              qsa_rows && segment.cache->pool_qsa);
        if (mode != QSA_DENSE && !(qsa_rows && mode == QSA_DECODE)) return false;
    }
    return true;
}

static Qwen4ExpForwardResult forward_sequential(ggml_backend_t backend,
        const Qwen4ExpWeights & w, const Qwen4ExpForwardSegment * segments, int n_segments,
        std::vector<std::vector<float>> & out_logits, int hidden_slot = -1, std::vector<float> * out_hidden = nullptr) {
    Qwen4ExpForwardResult result;
    out_logits.resize((size_t) n_segments);
    std::vector<float> all, row;   // hidden_slot < 0: every slot's row, slot-major
    for (int s = 0; s < n_segments; ++s) {
        const auto & segment = segments[s];
        std::vector<float> * hidden = !out_hidden ? nullptr : hidden_slot < 0 ? &row : s == hidden_slot ? out_hidden
                                                                                     : nullptr;
        if (!qwen4exp_forward(backend, w, *segment.cache, segment.tokens,
                segment.n_tokens, segment.pos0, out_logits[s], hidden).ok) {
            out_logits.clear();
            return result;
        }
        if (hidden == &row) all.insert(all.end(), row.begin(), row.end());
    }
    if (out_hidden && hidden_slot < 0) out_hidden->swap(all);
    result.ok = true;
    return result;
}

// A slot of the multi-slot graph attends densely over spans[s] > 0 keys behind a mask (one 256-token window past
// its kv_len, as a stable T=1 graph's first span), or, with spans[s] < 0, like a stable T=1 QSA decode over a K/V
// bucket of -spans[s].
static int64_t batched_span(const Qwen4ExpCache & cache, int32_t pos, bool qsa) {
    const int64_t kv_len = (int64_t) pos + 1;
    return qsa ? -qwen4exp_kv_bucket(cache.max_ctx, kv_len, true)
               : qwen4exp_kv_bucket(qwen4exp_attn_cap(cache), kv_len + 256, false);
}

// The QSA slots of a multi-slot graph with R rows per slot (`spans`: one per row). A slot's rows only move away from
// the dense prefix, so it has QSA rows when its last row does, and they share that row's K/V bucket. Each such slot
// reads what a stable graph of its R rows reads (Qwen4ExpDecodeWorkspace::qsa_params, qsa_visibility) and its rows'
// M-RoPE positions through views of `params` (I32 [10 * rows]), `visibility` (F32, each QSA slot's [blocks, R] in
// turn) and `positions` (I32 [4 * rows]). A slot's positions are section-major over its R rows when they are all
// QSA (they attend in one pass), else one [4] group per row. The other slots keep qsa_blocks < 0.
static std::vector<Qwen4ExpDecodeWorkspace> slot_qsa_views(ggml_context * ctx, const std::vector<int64_t> & spans,
        int R, ggml_tensor * params, ggml_tensor * visibility, ggml_tensor * positions,
        ggml_tensor * chunk_rows = nullptr, int chunk_tokens = 0, int n_chunks = 0,
        ggml_tensor * recall_q_rows = nullptr, ggml_tensor * logical_pos = nullptr) {
    std::vector<Qwen4ExpDecodeWorkspace> slots(spans.size() / (size_t) R);
    int64_t offset = 0;
    for (size_t s = 0; s < slots.size(); ++s) {
        const int64_t span = spans[s * R + R - 1];
        if (span >= 0) continue;
        Qwen4ExpDecodeWorkspace & slot = slots[s];
        slot.kv_bucket = -span;
        slot.qsa_blocks = slot.kv_bucket / 4;
        slot.qsa_params = ggml_view_1d(ctx, params, 10 * R, (size_t) 10 * s * R * sizeof(int32_t));
        slot.qsa_visibility = ggml_view_1d(ctx, visibility, slot.qsa_blocks * R, (size_t) offset * sizeof(float));
        slot.positions = ggml_view_1d(ctx, positions, 4 * R, (size_t) 4 * s * R * sizeof(int32_t));
        if (logical_pos) {
            slot.logical_pos = ggml_view_1d(ctx, logical_pos, R, (size_t) s * R * sizeof(int32_t));
        }
        if (chunk_rows && n_chunks > 0) {
            slot.chunk_tokens = chunk_tokens;
            slot.chunk_rows = ggml_view_1d(ctx, chunk_rows, n_chunks, (size_t) s * n_chunks * sizeof(int32_t));
        }
        if (recall_q_rows) {
            slot.recall_q_row = ggml_view_1d(ctx, recall_q_rows, R, (size_t) s * R * sizeof(int32_t));
        }
        offset += slot.qsa_blocks * R;
    }
    return slots;
}

// The graph's QSA inputs and each slot's views of them (slot_qsa_views) in `ws`: shared inputs, so a split
// scheduler still sees few graph inputs. No inputs when no row is QSA.
static void build_slot_qsa(ggml_context * ctx, Qwen4ExpCache * const * caches, const std::vector<int64_t> & spans,
                           int R, Qwen4ExpBatchedDecodeWorkspace & ws) {
    const int64_t T = (int64_t) spans.size();
    int64_t cells = 0;   // every QSA slot's [blocks, R] visibility
    for (int64_t r = R - 1; r < T; r += R) if (spans[(size_t) r] < 0) cells += -spans[(size_t) r] / 4 * R;
    ws.qsa_params = ws.qsa_visibility = ws.qsa_positions = ws.qsa_logical_pos = ws.qsa_chunk_rows = ws.qsa_recall_q_rows = nullptr;
    ws.slot_qsa.assign((size_t) (T / R), {});
    if (cells == 0) return;
    ws.qsa_params = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 10 * T);
    ws.qsa_visibility = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cells);
    ws.qsa_positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * T);
    ws.qsa_logical_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(ws.qsa_params);
    ggml_set_input(ws.qsa_visibility);
    ggml_set_input(ws.qsa_positions);
    ggml_set_input(ws.qsa_logical_pos);
    const bool paged = caches && caches[0] && caches[0]->pool_qsa && caches[0]->kvflash;
    const int chunk_tokens = paged ? caches[0]->kvflash->chunk_tokens() : 0;
    const int n_chunks = chunk_tokens > 0 ? (caches[0]->max_ctx + chunk_tokens - 1) / chunk_tokens : 0;
    if (paged && n_chunks > 0) {
        ws.qsa_chunk_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_chunks * (T / R));
        ggml_set_input(ws.qsa_chunk_rows);
        if (caches[0]->recall_queries > 0 && !caches[0]->recall_q.empty()) {
            ws.qsa_recall_q_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
            ggml_set_input(ws.qsa_recall_q_rows);
        }
    }
    ws.slot_qsa = slot_qsa_views(ctx, spans, R, ws.qsa_params, ws.qsa_visibility, ws.qsa_positions,
                                 ws.qsa_chunk_rows, chunk_tokens, n_chunks, ws.qsa_recall_q_rows,
                                 ws.qsa_logical_pos);
}

// The graph's QSA inputs: each QSA slot's for its R rows from positions[s], as its stable graph has them
// (fill_stable_qsa), and its rows' M-RoPE positions (slot_qsa_views). The inputs are written whole: a slot's views of
// them need not be in the graph. `in` keeps the host copies, which outlive the uploads, and the caller calls in.finish().
static void upload_slot_qsa(Qwen4ExpCache * const * caches,
                            const int32_t * positions, const std::vector<int64_t> & spans, int R,
                            Qwen4ExpBatchedDecodeWorkspace & ws, Qwen4ExpStableInputs & in) {
    if (!ws.qsa_params) return;
    const size_t n_slots = ws.slot_qsa.size();
    in.qsa_visibility.swap(ws.scratch_qsa_vis);
    in.qsa_params.swap(ws.scratch_qsa_params);
    in.i32.swap(ws.scratch_qsa_i32);
    in.chunk_rows.swap(ws.scratch_qsa_chunk_rows);
    in.recall_q_rows.swap(ws.scratch_qsa_recall_rows);
    in.qsa_visibility.clear();
    in.qsa_params.assign((size_t) 10 * R * n_slots, 0);
    in.i32.assign((size_t) 4 * R * n_slots, 0);
    in.logical_pos.assign((size_t) R * n_slots, 0);
    const int n_chunks = ws.qsa_chunk_rows ? (int) (ws.qsa_chunk_rows->ne[0] / (int64_t) n_slots) : 0;
    if (ws.qsa_chunk_rows) in.chunk_rows.assign((size_t) n_chunks * n_slots, -1);
    if (ws.qsa_recall_q_rows) in.recall_q_rows.assign((size_t) R * n_slots, 0);
    Qwen4ExpStableInputs slot;
    slot.qsa_visibility.swap(ws.scratch_slot_qsa_vis);
    slot.qsa_params.swap(ws.scratch_slot_qsa_params);
    slot.chunk_rows.swap(ws.scratch_slot_chunk_rows);
    slot.T = R;
    size_t vis_total = 0;
    for (size_t s = 0; s < n_slots; ++s) {
        if (ws.slot_qsa[s].qsa_blocks >= 0) vis_total += (size_t) ws.slot_qsa[s].qsa_blocks * (size_t) R;
    }
    in.qsa_visibility.reserve(vis_total);
    for (size_t s = 0; s < n_slots; ++s) {
        if (ws.slot_qsa[s].qsa_blocks < 0) continue;
        slot.cache = caches[s];
        slot.pos0 = positions[s];
        slot.kv_len = (int64_t) positions[s] + R;
        slot.max_ctx = caches[s]->max_ctx;
        fill_stable_qsa(slot, ws.slot_qsa[s].qsa_blocks);
        if (ws.qsa_chunk_rows && caches[s]->kvflash) {
            q4_pool_qsa_inputs(*caches[s]->kvflash, ws.slot_qsa[s].chunk_tokens, n_chunks,
                               ws.slot_qsa[s].qsa_blocks, R, slot.chunk_rows, slot.qsa_visibility);
            std::copy(slot.chunk_rows.begin(), slot.chunk_rows.end(),
                      in.chunk_rows.begin() + (std::ptrdiff_t) (s * (size_t) n_chunks));
        }
        if (ws.qsa_recall_q_rows) {
            const int rq_max = std::max(0, caches[s]->recall_queries - 1);
            for (int j = 0; j < R; ++j)
                in.recall_q_rows[(size_t) s * R + (size_t) j] = std::min(caches[s]->decode_recall_n + j, rq_max);
        }
        in.qsa_visibility.insert(in.qsa_visibility.end(), slot.qsa_visibility.begin(), slot.qsa_visibility.end());
        std::copy(slot.qsa_params.begin(), slot.qsa_params.end(),
                  in.qsa_params.begin() + (std::ptrdiff_t) (10 * R * s));
        const bool at_once = spans[s * R] < 0;
        int32_t * p = in.i32.data() + 4 * R * s;
        if (at_once) {
            caches[s]->rope.fill_range(p, positions[s], R);
        } else {
            for (int j = 0; j < R; ++j) {
                caches[s]->rope.fill_one(p + 4 * j, positions[s] + j);
            }
        }
        for (int j = 0; j < R; ++j) {
            in.logical_pos[(size_t) s * R + (size_t) j] = positions[s] + j;
        }
    }
    slot.qsa_visibility.swap(ws.scratch_slot_qsa_vis);
    slot.qsa_params.swap(ws.scratch_slot_qsa_params);
    slot.chunk_rows.swap(ws.scratch_slot_chunk_rows);
    if (ws.qsa_chunk_rows) in.set(ws.qsa_chunk_rows, in.chunk_rows.data(), in.chunk_rows.size() * sizeof(int32_t));
    if (ws.qsa_recall_q_rows && ws.qsa_recall_q_rows->buffer)
        in.set(ws.qsa_recall_q_rows, in.recall_q_rows.data(), in.recall_q_rows.size() * sizeof(int32_t));
    in.set(ws.qsa_visibility, in.qsa_visibility.data(), in.qsa_visibility.size() * sizeof(float));
    in.set(ws.qsa_params, in.qsa_params.data(), in.qsa_params.size() * sizeof(int32_t));
    in.set(ws.qsa_positions, in.i32.data(), in.i32.size() * sizeof(int32_t));
    if (ws.qsa_logical_pos && ws.qsa_logical_pos->buffer) {
        in.set(ws.qsa_logical_pos, in.logical_pos.data(), in.logical_pos.size() * sizeof(int32_t));
    }
}

// Rows per product: the matvec batch (MMVQ_MAX_BATCH_SIZE) whose per-row arithmetic is the one-row product's.
constexpr int kVerifyGroupRows = 8;
// One device takes groups of up to sixteen rows (ggml_backend_cuda_set_mmvq_invariant_max_ncols, the same per-row
// arithmetic): each group reads the dense weights once and the union of its rows' experts once, so four slots of
// four rows read them once a step instead of twice. Split mode keeps groups of kVerifyGroupRows, at least two,
// whose layers interleave across the two devices.
constexpr int kVerifyWideGroupRows = 16;   // MMVQ_INVARIANT_MAX_BATCH_SIZE
int verify_group_rows(bool split) { return split ? kVerifyGroupRows : kVerifyWideGroupRows; }

static MoeSplitPlan qwen4exp_batched_split_plan(const Qwen4ExpWeights & w, const Qwen4ExpCache & cache,
                                                int n_slots, int rows_per_slot, bool is_verify) {
    MoeSplitTopology topo;
    topo.has_expert_backend = w.expert_backend != nullptr;
    topo.expert_offload = w.experts_offloaded();
    topo.replica_split = w.replica_split;
    topo.has_lm_head_tail = w.output_tail != nullptr;
    topo.lm_head_split_max_cols = (w.output && w.output->type == GGML_TYPE_Q8_0) ? 8 : 16;
    topo.max_group_rows_single = w.gfx1151 ? 4 : 16;
    // Eight rows per group keeps offloaded decode at two groups for 2..10 slots.
    topo.max_group_rows_offload = kVerifyGroupRows;
    topo.rdna4_wide_mmvq = !w.gfx1151;

    MoeSplitRequest req;
    req.batch_slots = n_slots;
    req.rows_per_slot = rows_per_slot;
    req.remote_attn_layers = cache.remote_layers;
    req.is_verify = is_verify;
    return plan_moe_batch_split(topo, req);
}

// The multi-slot decode graph's nodes and inputs, in `ctx` and `ws`; nothing is allocated. Each slot's rows run the
// layer pieces a solo decode step runs (Qwen4ExpLayerBuilder), with the attention, the recurrence and PLE's
// convolution against the slot's own cache.
static bool build_batched_decode_nodes(ggml_backend_t backend, ggml_context * ctx, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, int n_slots, bool has_ple, bool use_qsa,
        const std::vector<int64_t> & spans, bool with_hidden, const MoeSplitPlan & split_plan,
        Qwen4ExpBatchedDecodeWorkspace & ws) {
    const bool split_moe = split_plan.split_moe_experts;
    const int64_t T = n_slots;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, qwen4exp_graph_nodes(w), false);
    if (!gf) return false;
    ws.expert_nodes.clear();
    ws.split_plan = split_plan;
    Qwen4ExpLayerBuilder lb(ctx, gf, w, *caches[0], /*verify=*/false, split_moe, has_ple, ws.expert_nodes);
    ws.inp_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
    ggml_set_input(ws.inp_emb);
    ws.ple_in = nullptr;
    if (has_ple) {
        ws.ple_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) w.ple_head_dim * w.ple_n_heads, T);
        ggml_set_input(ws.ple_in);
    }
    ws.masks.clear();
    ws.kv_rows.clear();
    // Pack slot metadata into O(1) inputs: kv_rows_all [n_slots] and a ragged 1-D F16 mask_all
    // (64-element aligned exact-span views for dense slots; 0 bytes for QSA slots).
    ws.kv_rows_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_slots);
    ggml_set_input(ws.kv_rows_all);
    ws.mask_layout = build_ragged_slot_mask_layout(spans);
    ws.mask_all = ws.mask_layout.has_masks()
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F16, ws.mask_layout.total_elems)
        : nullptr;
    if (ws.mask_all) ggml_set_input(ws.mask_all);
    std::vector<ggml_tensor *> local_kv_rows((size_t) n_slots, nullptr);
    std::vector<ggml_tensor *> local_masks((size_t) n_slots, nullptr);
    for (int s = 0; s < n_slots; ++s) {
        local_kv_rows[(size_t) s] = ggml_view_1d(ctx, ws.kv_rows_all, 1, (size_t) s * sizeof(int32_t));
        if (ws.mask_all && ws.mask_layout.offsets[(size_t) s] >= 0) {
            local_masks[(size_t) s] = ggml_view_2d(ctx, ws.mask_all,
                ws.mask_layout.slot_spans[(size_t) s], 1,
                (size_t) ws.mask_layout.slot_spans[(size_t) s] * sizeof(ggml_fp16_t),
                (size_t) ws.mask_layout.offsets[(size_t) s] * sizeof(ggml_fp16_t));
        }
    }
    // Remote copies created once inside the first remote full-attention layer so every slot's views stay on
    // expert_backend (keeping cross-device split inputs O(1), well under GGML_SCHED_MAX_SPLIT_INPUTS even at 10 slots).
    std::vector<ggml_tensor *> remote_kv_rows;
    std::vector<ggml_tensor *> remote_masks;
    std::vector<Qwen4ExpDecodeWorkspace> slot_qsa_remote;
    // Slots whose recurrent states are slabs of one Qwen4ExpSlotStates.
    const Qwen4ExpSlotStates * slot_states = caches[0]->slot_states;
    for (int s = 1; s < n_slots; ++s) if (caches[s]->slot_states != slot_states) slot_states = nullptr;
    ws.slot_ids = nullptr;
    if (slot_states) {
        ws.slot_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_set_input(ws.slot_ids);
    }
    // QSA slots: each one's runtime inputs (a stable T=1 graph's) and M-RoPE position.
    build_slot_qsa(ctx, caches, spans, 1, ws);

    // Slot grouping comes from plan_moe_batch_split: classic expert offload interleaves >= 2 groups across
    // devices; local/replica-pinned MoE uses a single group (up to device MMVQ cap) so weights are read once.
    struct SlotGroup {
        int s0 = 0, n = 0;
        ggml_tensor * res_hc = nullptr, * xn_next = nullptr, * inject = nullptr;
        ggml_tensor * positions = nullptr, * remote_positions = nullptr;
        ggml_tensor * logical_pos = nullptr, * remote_logical_pos = nullptr;
        ggml_tensor * ids = nullptr, * routed = nullptr;
        HcPending pend;
        Qwen4ExpMoeRoute route;
    };
    const int n_groups = std::clamp(split_plan.n_groups, 1, std::max(1, n_slots));
    std::vector<SlotGroup> groups((size_t) n_groups);
    int64_t max_gn = 0;
    for (int g = 0, s0 = 0; g < n_groups; ++g) {
        SlotGroup & G = groups[(size_t) g];
        G.s0 = s0;
        G.n = n_slots / n_groups + (g < n_slots % n_groups ? 1 : 0);
        s0 += G.n;
        max_gn = std::max<int64_t>(max_gn, G.n);
        ggml_tensor * emb = ggml_view_2d(ctx, ws.inp_emb, w.n_embd, G.n, ws.inp_emb->nb[1],
                                         (size_t) G.s0 * ws.inp_emb->nb[1]);
        G.res_hc = repeat_dim1(ctx, ggml_reshape_3d(ctx, emb, w.n_embd, 1, G.n), w.n_hc);
        if (ws.slot_ids) G.ids = ggml_view_1d(ctx, ws.slot_ids, G.n, (size_t) G.s0 * ws.slot_ids->nb[0]);
    }
    lb.hcb = !split_plan.use_multi_backend_sched && hc_boundary_on(backend, w, max_gn);

    // A group's attention half on the target, and its FFN: the router and shared expert when the routed experts run
    // on the expert device, else the whole FFN half.
    auto stage_r = [&](SlotGroup & G, int il) {
        const Qwen4ExpLayer & L = w.layers[il];
        const int64_t n = G.n;
        if (L.is_ple && has_ple) {
            // PLE table projection weights are read once for the group's rows;
            // only the stateful convolution windows branch per sequence.
            ggml_tensor * ple = ggml_view_2d(ctx, ws.ple_in, ws.ple_in->ne[0], n, ws.ple_in->nb[1],
                                             (size_t) G.s0 * ws.ple_in->nb[1]);
            ggml_tensor * key = mm(ctx, w.lora.get(), L.ple_key, ple);
            ggml_tensor * value = mm(ctx, w.lora.get(), L.ple_value, ple);
            ggml_tensor * rows = nullptr;
            for (int j = 0; j < n; ++j) {
                ggml_tensor * hidden = ggml_view_3d(ctx, G.res_hc, w.n_embd, w.n_hc, 1,
                    G.res_hc->nb[1], G.res_hc->nb[2], (size_t) j * G.res_hc->nb[2]);
                ggml_tensor * row = build_ple_row(ctx, gf, hidden,
                    column(ctx, key, j), column(ctx, value, j), L, w,
                    caches[G.s0 + j]->ple_conv_state[(size_t) lb.ple_idx[il]]);
                rows = rows ? ggml_concat(ctx, rows, row, 2) : row;
            }
            G.res_hc = rows;
            G.xn_next = nullptr;
        }
        ggml_tensor * cur_q8 = nullptr;
        ggml_tensor * cur = lb.attn_input(il, G.res_hc, G.xn_next, G.inject, &G.pend, &cur_q8);

        if (L.is_full_attention) {
            const int fi = lb.full_idx[il];
            if (caches[0]->remote(fi) && G.inject) ggml_build_forward_expand(gf, G.inject);
            if (!G.positions) {
                G.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n);
                ggml_set_input(G.positions);
            }
            if (!G.logical_pos && caches[0]->kvflash) {
                G.logical_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
                ggml_set_input(G.logical_pos);
            }
            cur = lb.on_cache_device(fi, [&] {
                ggml_tensor * const * kv_ptrs = local_kv_rows.data();
                ggml_tensor * const * mask_ptrs = local_masks.data();
                ggml_tensor * pos_in = G.positions;
                ggml_tensor * logical_in = G.logical_pos;
                const Qwen4ExpDecodeWorkspace * qsa_ptrs = ws.slot_qsa.data();
                if (caches[0]->remote(fi)) {
                    if (remote_kv_rows.empty()) {
                        ggml_tensor * kr_rem = ggml_cont(ctx, ws.kv_rows_all);
                        remote_kv_rows.resize((size_t) n_slots);
                        for (int s = 0; s < n_slots; ++s) {
                            remote_kv_rows[(size_t) s] = ggml_view_1d(ctx, kr_rem, 1, (size_t) s * sizeof(int32_t));
                        }
                    }
                    kv_ptrs = remote_kv_rows.data();
                    if (ws.mask_all && remote_masks.empty()) {
                        ggml_tensor * m_rem = ggml_cont(ctx, ws.mask_all);
                        remote_masks.assign((size_t) n_slots, nullptr);
                        for (int s = 0; s < n_slots; ++s) {
                            if (ws.mask_layout.offsets[(size_t) s] >= 0) {
                                remote_masks[(size_t) s] = ggml_view_2d(ctx, m_rem,
                                    ws.mask_layout.slot_spans[(size_t) s], 1,
                                    (size_t) ws.mask_layout.slot_spans[(size_t) s] * sizeof(ggml_fp16_t),
                                    (size_t) ws.mask_layout.offsets[(size_t) s] * sizeof(ggml_fp16_t));
                            }
                        }
                    }
                    if (!remote_masks.empty()) mask_ptrs = remote_masks.data();
                    if (!G.remote_positions) G.remote_positions = ggml_cont(ctx, G.positions);
                    pos_in = G.remote_positions;
                    if (G.logical_pos) {
                        if (!G.remote_logical_pos) G.remote_logical_pos = ggml_cont(ctx, G.logical_pos);
                        logical_in = G.remote_logical_pos;
                    }
                    if (ws.qsa_params && slot_qsa_remote.empty()) {
                        slot_qsa_remote = slot_qsa_views(ctx, spans, 1, ggml_cont(ctx, ws.qsa_params),
                            ggml_cont(ctx, ws.qsa_visibility), ggml_cont(ctx, ws.qsa_positions),
                            nullptr, 0, 0, nullptr,
                            ws.qsa_logical_pos ? ggml_cont(ctx, ws.qsa_logical_pos) : nullptr);
                    }
                    if (ws.qsa_params) qsa_ptrs = slot_qsa_remote.data();
                }
                ggml_tensor * qfull = mm_q8(ctx, w.lora.get(), L.wq, cur, cur_q8);
                ggml_tensor * kraw = mm_q8(ctx, w.lora.get(), L.wk, cur, cur_q8);
                ggml_tensor * vraw = mm_q8(ctx, w.lora.get(), L.wv, cur, cur_q8);
                if (gf && cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY) {
                    ggml_build_forward_expand(gf, qfull);
                    ggml_build_forward_expand(gf, kraw);
                    ggml_build_forward_expand(gf, vraw);
                }
                return mm(ctx, w.lora.get(), L.wo, build_full_attn_slots(ctx, gf, qfull, kraw, vraw, cur, pos_in,
                    mask_ptrs + G.s0, kv_ptrs + G.s0, spans.data() + G.s0, L, w,
                    caches + G.s0, fi, use_qsa && (!caches[0]->kvflash || caches[0]->pool_qsa),
                    qsa_ptrs + G.s0, logical_in));
            });
        } else {
            // Dense input projections are batched; with stacked slot states the conv and
            // recurrence run once for the group, else each slot's sees one row and its own state.
            const int li = lb.lin_idx[il];
            const Qwen4ExpLinearProj p = linear_attn_proj(ctx, gf, cur, L, w.lora.get(), /*step_rows=*/true, cur_q8);
            ggml_tensor * qkv = p.qkv, * z = p.z;
            ggml_tensor * beta = p.beta ? p.beta : ggml_view_2d(ctx, p.ab, w.linear_value_heads, n, p.ab->nb[1],
                                                                (size_t) w.linear_value_heads * sizeof(float));
            ggml_tensor * alpha = p.alpha ? p.alpha : ggml_view_2d(ctx, p.ab, w.linear_value_heads, n, p.ab->nb[1], 0);
            ggml_tensor * rows = nullptr;
            if (G.ids) {
                rows = build_linear_attn_slots(ctx, gf, qkv, z, beta, alpha, L, w,
                    slot_states->ssm[(size_t) li], slot_states->conv[(size_t) li], G.ids);
            }
            for (int j = 0; !G.ids && j < n; ++j) {
                ggml_tensor * row = build_linear_attn_projected(ctx, gf,
                    column(ctx, qkv, j), column(ctx, z, j), column(ctx, beta, j),
                    column(ctx, alpha, j), L, w,
                    caches[G.s0 + j]->ssm_state[(size_t) li], caches[G.s0 + j]->conv_state[(size_t) li]);
                rows = rows ? ggml_concat(ctx, rows, row, 1) : row;
            }
            cur = mm(ctx, w.lora.get(), L.ssm_out, rows);
        }
        if (!split_moe || !qwen4exp_split_layer(L, w)) {
            G.res_hc = lb.ffn_half(il, cur, G.inject, G.res_hc, n, G.xn_next, &G.pend);
            return;
        }
        cur = lb.ffn_input(il, cur, G.inject, G.res_hc, n);
        G.route = build_moe_route(ctx, cur, L, w, nullptr, /*step_rows=*/true);
        for (ggml_tensor * t : { G.route.xin, G.route.sel, G.route.wsel, G.route.shared, G.inject, G.res_hc }) {
            ggml_build_forward_expand(gf, t);
        }
    };
    // The group's routed experts, on the expert device.
    auto stage_s = [&](SlotGroup & G, int il) {
        if (!G.route.sel) return;
        G.routed = build_moe_routed(ctx, G.route, w.layers[il], w, ws.expert_nodes);
        ggml_build_forward_expand(gf, G.routed);
    };
    // The MoE output joins the residual, normed for the next layer, on the target.
    auto stage_c = [&](SlotGroup & G, int il) {
        if (!G.route.sel) return;
        G.res_hc = lb.ffn_output(il, moe_join(ctx, G.routed, G.route.shared), G.inject, G.res_hc, G.n, G.xn_next);
        G.route = {};
        if (G.xn_next) ggml_build_forward_expand(gf, G.xn_next);
        ggml_build_forward_expand(gf, G.res_hc);
    };
    if (n_groups > 1) {
        interleave_layers(w.n_layer, groups, stage_r, stage_s, stage_c);
    } else {
        for (int il = 0; il < w.n_layer; ++il) {
            stage_r(groups[0], il);
            stage_s(groups[0], il);
            stage_c(groups[0], il);
        }
    }

    ggml_tensor * res_hc = nullptr;
    if (n_groups > 1 && n_slots > kVerifyGroupRows) {
        // Keep split LM-head products within kVerifyGroupRows (8) per group so
        // RDNA4 output-tail splitting and 8-column batch-invariant MMVQ apply.
        const bool group_split_lm_head = w.output_tail != nullptr &&
                                         (split_plan.split_moe_experts || caches[0]->remote_layers > 0);
        ws.logits = nullptr;
        for (SlotGroup & G : groups) {
            ggml_tensor * g_logits = build_lm_head(
                ctx, gf, w, lb.output_mix(G.res_hc, G.xn_next, &G.pend),
                group_split_lm_head ? &ws.expert_nodes : nullptr);
            ws.logits = ws.logits ? ggml_concat(ctx, ws.logits, g_logits, 1) : g_logits;
            res_hc = res_hc ? ggml_concat(ctx, res_hc, G.res_hc, 2) : G.res_hc;
        }
    } else {
        ggml_tensor * mixed = nullptr;
        if (lb.hcb) {
            for (SlotGroup & G : groups) {
                ggml_tensor * m = lb.output_mix(G.res_hc, G.xn_next, &G.pend);
                mixed = mixed ? ggml_concat(ctx, mixed, m, 1) : m;
                res_hc = res_hc ? ggml_concat(ctx, res_hc, G.res_hc, 2) : G.res_hc;
            }
        } else {
            ggml_tensor * xn_next = nullptr;
            for (const SlotGroup & G : groups) {
                xn_next = !G.xn_next ? nullptr : xn_next ? ggml_concat(ctx, xn_next, G.xn_next, 2) : G.xn_next;
                res_hc = res_hc ? ggml_concat(ctx, res_hc, G.res_hc, 2) : G.res_hc;
            }
            mixed = lb.output_mix(res_hc, xn_next);
        }
        ws.logits = build_lm_head(ctx, gf, w, mixed,
                                  split_plan.split_lm_head ? &ws.expert_nodes : nullptr);
    }
    ggml_set_output(ws.logits);
    ggml_build_forward_expand(gf, ws.logits);
    // Each slot's greedy pick: a greedy slot reads one id instead of its vocabulary row (1 MB).
    ws.greedy = ggml_argmax(ctx, ws.logits);
    ggml_set_output(ws.greedy);
    ggml_build_forward_expand(gf, ws.greedy);
    // Appended after the logits, which keep their node order: the slots' final HC residuals.
    ws.hidden = nullptr;
    if (with_hidden) {
        ws.hidden = ggml_cont(ctx, res_hc);
        ggml_set_output(ws.hidden);
        ggml_build_forward_expand(gf, ws.hidden);
    }
    ws.groups.clear();
    for (const SlotGroup & G : groups) ws.groups.push_back({G.positions, G.logical_pos, G.s0, G.n});
    ws.gf = gf;
    return true;
}

// Builds and allocates the multi-slot decode graph into `ws`; the caller uploads its inputs and runs it. Like a verify
// width's graph, it keeps its own split scheduler beside it.
static bool build_batched_decode_graph(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, int n_slots, bool has_ple, bool use_qsa,
        const std::vector<int64_t> & spans, bool with_hidden, const MoeSplitPlan & split_plan,
        Qwen4ExpBatchedDecodeWorkspace & ws) {
    ggml_context * ctx = graph_context(&ws, backend, w, caches[0]->max_ctx, /*verify=*/true);
    if (!ctx || !build_batched_decode_nodes(backend, ctx, w, caches, n_slots, has_ple, use_qsa, spans, with_hidden,
                                            split_plan, ws)) {
        return false;
    }
    int64_t kv_len = 0;
    for (const int64_t span : spans) kv_len = std::max<int64_t>(kv_len, std::abs(span));
    ggml_backend_sched_t sched = nullptr;
    ggml_gallocr_t galloc = nullptr;
    if (!allocate_graph(backend, w, *caches[0], &ws, /*verify=*/true, split_plan.use_multi_backend_sched,
                        ws.gf, ws.expert_nodes, n_slots, kv_len, sched, galloc)) {
        ws.gf = nullptr;
        return false;
    }
    if (split_plan.use_multi_backend_sched && ws.sched) {
        std::fprintf(stderr,
            "[qwen4exp] batched decode graph: slots=%d n_groups=%d split_moe=%d split_lm_head=%d "
            "remote_attn=%d mask_elems=%lld n_splits=%d\n",
            n_slots, split_plan.n_groups, (int) split_plan.split_moe_experts,
            (int) split_plan.split_lm_head, caches[0]->remote_layers,
            (long long) ws.mask_layout.total_elems, ggml_backend_sched_get_n_splits(ws.sched));
    }
    ws.caches.assign(caches, caches + n_slots);
    ws.spans = spans;
    return true;
}

Qwen4ExpGraphMemory qwen4exp_batched_graph_memory(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, int n_slots, int pos, bool qsa) {
    Qwen4ExpGraphMemory memory;
    memory.graph = SIZE_MAX;
    if (n_slots < 2 || n_slots > kQwen4ExpMaxBatchedSlots || pos < 0 || pos >= cache.max_ctx) return memory;
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    ggml_context * ctx = graph_context(nullptr, backend, w, cache.max_ctx, false);
    if (!ctx) return memory;
    // An allocation plan only: the slots share one cache and nothing runs.
    std::vector<Qwen4ExpCache *> caches((size_t) n_slots, &cache);
    Qwen4ExpBatchedDecodeWorkspace plan;
    const MoeSplitPlan split_plan = qwen4exp_batched_split_plan(w, cache, n_slots, 1, false);
    if (build_batched_decode_nodes(backend, ctx, w, caches.data(), n_slots,
            w.ple_reader.available() && !cache.ple_layer_ids.empty(), w.qsa,
            std::vector<int64_t>((size_t) n_slots, batched_span(cache, pos, qsa)), /*with_hidden=*/true,
            split_plan, plan)) {
        memory.graph = 0;
        graph_memory(backend, ctx, plan.gf, w.gfx1151, memory);
    }
    ggml_free(ctx);
    return memory;
}

Qwen4ExpForwardResult qwen4exp_forward_batched(
        ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, const int32_t * tokens,
        const int32_t * positions, int n_slots,
        Qwen4ExpBatchedDecodeWorkspace & workspace,
        std::vector<std::vector<float>> & out_logits, int hidden_slot, std::vector<float> * out_hidden,
        std::vector<int32_t> * out_greedy, const uint8_t * logits_rows) {
    Qwen4ExpForwardResult result;
    if (out_greedy) out_greedy->clear();
    if (!backend || !caches || !tokens || !positions || n_slots <= 0) return result;
    if (hidden_slot >= n_slots) out_hidden = nullptr;
    const Qwen4ExpCudaScope profile(w.graph_fusions());

    // Preserve the established single-sequence arithmetic and state transitions
    // exactly. The new graph is only used for true multi-slot calls.
    if (n_slots == 1) {
        out_logits.clear();
        if (!caches[0]) return result;
        std::vector<float> logits;
        result = qwen4exp_forward(backend, w, *caches[0], tokens, 1, positions[0], logits, out_hidden);
        if (result.ok) {
            out_logits.assign(1, std::move(logits));
        }
        return result;
    }
    std::array<Qwen4ExpForwardSegment, kQwen4ExpMaxBatchedSlots> segments_arr{};
    std::vector<Qwen4ExpForwardSegment> segments_dyn;
    Qwen4ExpForwardSegment * segments = segments_arr.data();
    if (n_slots > kQwen4ExpMaxBatchedSlots) {
        segments_dyn.resize((size_t) n_slots);
        segments = segments_dyn.data();
    }
    for (int s = 0; s < n_slots; ++s) {
        if (!caches[s] || positions[s] < 0 || positions[s] >= caches[s]->max_ctx ||
            caches[s]->linear_layer_ids != caches[0]->linear_layer_ids ||
            caches[s]->full_layer_ids != caches[0]->full_layer_ids ||
            caches[s]->ple_layer_ids != caches[0]->ple_layer_ids) return result;
        for (int prev = 0; prev < s; ++prev) if (caches[prev] == caches[s]) return result;
        segments[s] = {caches[s], tokens + s, 1, positions[s]};
    }
    // A slot past the QSA boundary attends as a stable T=1 QSA decode inside the graph
    // when its backend serves that graph; otherwise every slot runs its solo forward.
    std::vector<uint8_t> & qsa_slot = workspace.scratch_qsa_slot;
    qsa_slot.assign((size_t) n_slots, 0);
    bool qsa_rows = true;
    for (int s = 0; s < n_slots; ++s) {
        const bool paged_qsa = caches[s]->pool_qsa && stable_qsa_supported(backend, w, *caches[s], (int64_t) positions[s] + 1);
        qsa_slot[(size_t) s] = qsa_mode(w, *caches[s], 1, positions[s], w.qsa, paged_qsa) == QSA_DECODE ? 1 : 0;
        if (qsa_slot[(size_t) s] && !stable_qsa_supported(backend, w, *caches[s], (int64_t) positions[s] + 1))
            qsa_rows = false;
    }
    if (!qwen4exp_can_batch(w, segments, n_slots, w.qsa, qsa_rows)) {
        out_logits.clear();
        return forward_sequential(backend, w, segments, n_slots, out_logits, hidden_slot, out_hidden);
    }

    const bool has_ple = w.ple_reader.available() && !caches[0]->ple_layer_ids.empty();
    const int64_t ple_heads = w.ple_n_heads;
    const int64_t ple_row_size = w.ple_head_dim * ple_heads;

    std::vector<float> & emb = workspace.scratch_emb;
    emb.resize((size_t) w.n_embd * n_slots);
    if (!w.embedder.embed(tokens, n_slots, emb.data())) {
        std::fprintf(stderr, "[qwen4exp] batched CPU embedding failed\n");
        return result;
    }

    std::vector<float> & ple_data = workspace.scratch_ple;
    ple_data.resize(has_ple ? (size_t) ple_row_size * n_slots : 0);
    std::vector<std::vector<int32_t>> & next_prev = workspace.scratch_ple_next;
    if (has_ple) {
        if (next_prev.size() < (size_t) n_slots) next_prev.resize((size_t) n_slots);
        const int64_t ng = w.ple_ngram_size;
        std::vector<int32_t> & ple_rows = workspace.scratch_ple_rows;
        ple_rows.resize((size_t) ple_heads * n_slots);
        std::vector<uint64_t> & ctx = workspace.scratch_ple_ctx;
        ctx.resize((size_t) ng);
        for (int s = 0; s < n_slots; ++s) {
            const std::vector<int32_t> & prev = caches[s]->ple_prev;
            const int64_t pos = (int64_t) prev.size();
            ctx[0] = (uint64_t) tokens[s];
            bool cut = false;
            for (int64_t j = 1; j < ng; ++j) {
                if (cut || pos - j < 0) { ctx[j] = (uint64_t) w.ple_eos_token_id; cut = true; }
                else {
                    const int32_t id = prev[(size_t) (pos - j)];
                    if (id < 0 || id == w.ple_eos_token_id) cut = true;
                    ctx[j] = cut ? (uint64_t) w.ple_eos_token_id : (uint64_t) id;
                }
            }
            for (int64_t n = 2; n <= ng; ++n) {
                uint64_t mixed = ctx[0] * w.ple_layer_multipliers[0];
                for (int64_t j = 1; j < n; ++j) mixed ^= ctx[j] * w.ple_layer_multipliers[(size_t) j];
                const int64_t base = (n - 2) * w.ple_heads_per_ngram;
                for (int64_t q = 0; q < w.ple_heads_per_ngram; ++q) {
                    const int64_t h = base + q;
                    ple_rows[(size_t) s * ple_heads + h] = (int32_t)
                        ((mixed % (uint64_t) w.ple_head_vocab_sizes[h]) + w.ple_head_offsets[h]);
                }
            }
            const size_t keep = (size_t) std::min<int64_t>(ng - 1, prev.size() + 1);
            const size_t total = prev.size() + 1;
            next_prev[s].clear();
            next_prev[s].reserve(keep);
            for (size_t k = total - keep; k < total; ++k)
                next_prev[s].push_back(k < prev.size() ? prev[k] : tokens[s]);
        }
        if (!w.ple_reader.gather(ple_rows.data(), (int64_t) ple_rows.size(), ple_data.data())) {
            std::fprintf(stderr, "[qwen4exp] batched PLE gather failed\n");
            return result;
        }
    }

    std::vector<int64_t> & spans = workspace.scratch_spans;
    spans.resize((size_t) n_slots);
    for (int s = 0; s < n_slots; ++s) {
        if (!qwen4exp_kvflash_reserve(*caches[s], positions[s], 1)) return result;
        // A QSA slot's graph pools as it goes, from the already-pooled prefix.
        if (qsa_slot[(size_t) s] && caches[s]->indexer_blocks < positions[s] / 4 &&
            !bootstrap_qsa_prefix(backend, w, *caches[s], positions[s])) return result;
        spans[(size_t) s] = batched_span(*caches[s], positions[s], qsa_slot[(size_t) s]);
    }
    const bool with_hidden = out_hidden != nullptr;
    const MoeSplitPlan desired_split = qwen4exp_batched_split_plan(w, *caches[0], n_slots, 1, false);
    const bool replay = workspace.gf && !stable_workspace_stale(workspace, backend, w, caches[0]->max_ctx) &&
        workspace.spans == spans && (workspace.hidden != nullptr) == with_hidden &&
        workspace.split_plan == desired_split &&
        workspace.caches.size() == (size_t) n_slots &&
        std::equal(workspace.caches.begin(), workspace.caches.end(), caches);
    if (!replay && !build_batched_decode_graph(backend, w, caches, n_slots, has_ple, w.qsa,
                                               spans, with_hidden, desired_split, workspace)) return result;
    ++(replay ? workspace.replays : workspace.builds);

    const bool use_sched = workspace.split_plan.use_multi_backend_sched;

    // Stage all inputs into pinned host memory so every H2D upload queues
    // asynchronously on the backend stream without per-tensor host stalls.
    size_t pos_elems = 0;
    for (const auto & G : workspace.groups) {
        if (G.positions) pos_elems += (size_t) 4 * G.n;
        if (G.logical_pos) pos_elems += (size_t) G.n;
    }
    const size_t ids_elems = workspace.slot_ids ? (size_t) n_slots : 0;
    workspace.scratch_i32.assign(pos_elems + ids_elems, 0);
    workspace.meta_staging.resize_for(n_slots, workspace.mask_layout);

    Qwen4ExpStableInputs in;
    in.backend = backend;
    in.split = use_sched;
    in.stage = qwen4exp_pinned(backend, workspace.host_in, workspace.host_in_need);
    in.stage_size = in.stage ? ggml_backend_buffer_get_size(workspace.host_in) : 0;

    in.set(workspace.inp_emb, emb.data(), emb.size() * sizeof(float));
    if (workspace.ple_in) in.set(workspace.ple_in, ple_data.data(), ple_data.size() * sizeof(float));
    size_t i32_off = 0;
    for (const auto & G : workspace.groups) {
        if (G.positions) {
            int32_t * p = workspace.scratch_i32.data() + i32_off;
            for (int j = 0; j < G.n; ++j) {
                int32_t mrope[4];
                caches[G.s0 + j]->rope.fill_one(mrope, positions[G.s0 + j]);
                p[(size_t) 0 * G.n + j] = mrope[0];
                p[(size_t) 1 * G.n + j] = mrope[1];
                p[(size_t) 2 * G.n + j] = mrope[2];
                p[(size_t) 3 * G.n + j] = 0;
            }
            in.set(G.positions, p, (size_t) 4 * G.n * sizeof(int32_t));
            i32_off += (size_t) 4 * G.n;
        }
        if (G.logical_pos && G.logical_pos->buffer) {
            int32_t * lp = workspace.scratch_i32.data() + i32_off;
            for (int j = 0; j < G.n; ++j) lp[(size_t) j] = positions[G.s0 + j];
            in.set(G.logical_pos, lp, (size_t) G.n * sizeof(int32_t));
            i32_off += (size_t) G.n;
        }
    }
    if (workspace.slot_ids) {
        int32_t * ids = workspace.scratch_i32.data() + i32_off;
        for (int s = 0; s < n_slots; ++s) ids[(size_t) s] = caches[s]->state_slot;
        in.set(workspace.slot_ids, ids, (size_t) n_slots * sizeof(int32_t));
        i32_off += (size_t) n_slots;
    }
    if (workspace.kv_rows_all) {
        for (int s = 0; s < n_slots; ++s) {
            workspace.meta_staging.kv_rows[(size_t) s] = qwen4exp_kv_row(*caches[s], positions[s]);
        }
        in.set(workspace.kv_rows_all, workspace.meta_staging.kv_rows.data(),
               workspace.meta_staging.kv_rows.size() * sizeof(int32_t));
    }
    if (workspace.mask_all && workspace.mask_layout.has_masks()) {
        auto * mask_dst = reinterpret_cast<ggml_fp16_t *>(workspace.meta_staging.mask_f16.data());
        for (int s = 0; s < n_slots; ++s) {
            const int64_t off = workspace.mask_layout.offsets[(size_t) s];
            if (off < 0) continue;
            qwen4exp_causal_mask(*caches[s], mask_dst + off, workspace.mask_layout.slot_spans[(size_t) s], positions[s]);
        }
        in.set(workspace.mask_all, mask_dst,
               workspace.meta_staging.mask_f16.size() * sizeof(ggml_fp16_t));
    }
    upload_slot_qsa(caches, positions, spans, 1, workspace, in);
    in.finish();
    workspace.host_in_need = in.stage_need;
    if (workspace.qsa_params) {
        in.qsa_visibility.swap(workspace.scratch_qsa_vis);
        in.qsa_params.swap(workspace.scratch_qsa_params);
        in.i32.swap(workspace.scratch_qsa_i32);
        in.chunk_rows.swap(workspace.scratch_qsa_chunk_rows);
        in.recall_q_rows.swap(workspace.scratch_qsa_recall_rows);
    }

    out_logits.resize((size_t) n_slots);
    const size_t row_bytes = (size_t) w.n_vocab * sizeof(float);
    std::vector<Qwen4ExpRead> rs;
    rs.reserve((size_t) n_slots + 2);
    if (out_greedy && workspace.greedy) {
        out_greedy->resize((size_t) n_slots);
        rs.push_back({workspace.greedy, out_greedy->data()});
    }
    for (int s = 0; s < n_slots; ++s) {
        if (out_greedy && !out_greedy->empty() && logits_rows && !logits_rows[s]) {
            out_logits[(size_t) s].clear();
            continue;
        }
        out_logits[(size_t) s].resize((size_t) w.n_vocab);
        rs.push_back({workspace.logits, out_logits[(size_t) s].data(), (size_t) s * row_bytes, row_bytes});
    }
    if (out_hidden) {
        const size_t hd = (size_t) w.n_embd * w.n_hc;
        if ((size_t) ggml_nelements(workspace.hidden) != hd * (size_t) n_slots) {
            out_hidden->clear();
        } else if (hidden_slot < 0) {   // every slot's row
            out_hidden->resize(hd * (size_t) n_slots);
            rs.push_back({workspace.hidden, out_hidden->data()});
        } else {
            out_hidden->resize(hd);
            rs.push_back({workspace.hidden, out_hidden->data(),
                          (size_t) hidden_slot * hd * sizeof(float), hd * sizeof(float)});
        }
    }

    // The rows this graph writes, recorded before it runs: a failed compute may still have written them.
    for (int s = 0; s < n_slots; ++s) {
        if (positions[s] + 1 > caches[s]->kv_dirty_rows) caches[s]->kv_dirty_rows = positions[s] + 1;
        if (qsa_slot[(size_t) s] && (positions[s] + 1) / 4 > caches[s]->indexer_dirty_blocks) {
            caches[s]->indexer_dirty_blocks = (positions[s] + 1) / 4;
        }
    }
    ggml_status status;
    Qwen4ExpPinnedReads reads;
    {
        // Match solo MMVQ arithmetic when batch-invariant mode is active (default on HIP; opt-in on CUDA).
        const bool batch_inv = qwen4exp_batch_invariant_enabled();
        const ScopedCudaGraphOverrides overrides(false, 0, false, 0, /*mmvq_batch_invariant=*/batch_inv,
                                                 batch_inv ? workspace.split_plan.mmvq_invariant_max_ncols : 0);
        if (use_sched && w.hot) w.hot->tick(backend, w);
        status = compute_and_queue_reads(backend, use_sched ? workspace.sched : nullptr, workspace.gf, reads,
                                         workspace.host_out, std::move(rs));
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[qwen4exp] batched graph compute failed\n");
        clear_qwen4exp_batched_decode_workspace(workspace);
        return result;
    }
    reads.finish();
    if (has_ple) {
        for (int s = 0; s < n_slots; ++s) caches[s]->ple_prev.swap(next_prev[s]);
    }
    for (int s = 0; s < n_slots; ++s) {
        if (qsa_slot[(size_t) s]) caches[s]->indexer_blocks = (positions[s] + 1) / 4;
    }
    result.ok = true;
    return result;
}


// ── Batched verify: every decoding slot's MTP rows in one graph ─────────

namespace {

// The candidates the memory plan reserves per row: a top_k sampler with a penalty asks for twice its power-of-two
// cover (sample_logits_top_n), 64 for the cards' top_k 20.
constexpr int kPlanTopN = 64;

// A group's full attention for its slots' verify rows (slot-major, `R` per slot): every slot writes its rows' K/V (and
// raw indexer keys) at once, then each row attends as a T=1 decode at its position does. A dense row (spans[r] > 0)
// attends over its own span behind its own mask (column r of `mask`, F16 [max span, rows]), which hides the slot's
// later rows. A QSA row (spans[r] < 0) attends as a solo verify's does, through its slot's stable inputs (`qsa[s]`,
// see build_slot_qsa), whose visibility hides the blocks the later rows complete.
ggml_tensor * build_full_attn_verify(ggml_context * c, ggml_cgraph * gf, ggml_tensor * qfull, ggml_tensor * kraw,
        ggml_tensor * vraw, ggml_tensor * cur, ggml_tensor * positions, ggml_tensor * mask,
        ggml_tensor * const * kv_rows, const int64_t * spans, const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, int n_slots, int R, int fi, bool indexer,
        const Qwen4ExpDecodeWorkspace * qsa) {
    const int64_t D = w.n_embd_head_k, Hq = w.n_head, Hk = w.n_head_kv;
    ggml_tensor * keys = indexer && caches[0]->indexer_raw[(size_t) fi] ? mm(c, w.lora.get(), L.indexer_k_proj, cur) : nullptr;
    const Qwen4ExpAttnQkv qkv = attn_qkv(c, L, w, qfull, kraw, vraw, positions);
    ggml_tensor * q = qkv.q, * gate = qkv.gate, * k = qkv.k, * v = qkv.v;
    ggml_tensor * qfa = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));   // [D, rows, Hq]
    ggml_tensor * rows = nullptr;
    for (int s = 0; s < n_slots; ++s) {
        const Qwen4ExpCache & cache = *caches[s];
        ggml_tensor * k_cache = cache.attn_k[(size_t) fi];
        ggml_tensor * v_cache = cache.attn_v[(size_t) fi];
        ggml_tensor * raw = !keys ? nullptr : ggml_set_rows(c, cache.indexer_raw[(size_t) fi],
            ggml_view_2d(c, keys, keys->ne[0], R, keys->nb[1], (size_t) s * R * keys->nb[1]), kv_rows[s]);
        if (raw) ggml_build_forward_expand(gf, raw);
        auto slot_rows = [&](ggml_tensor * x) {   // [D, Hk, R] -> [D, R, Hk], the cache rows' layout
            return ggml_cont(c, ggml_permute(c,
                ggml_view_3d(c, x, D, Hk, R, x->nb[1], x->nb[2], (size_t) s * R * x->nb[2]), 0, 2, 1, 3));
        };
        ggml_tensor * kw = ggml_set_rows(c, k_cache, slot_rows(k), kv_rows[s]);
        ggml_tensor * vw = ggml_set_rows(c, v_cache, slot_rows(v), kv_rows[s]);
        ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, vw);
        // The slot's QSA rows, as the stable verify graph has them: the writes are the attention's and the pooling's
        // sources, and one pooling serves every row.
        const Qwen4ExpDecodeWorkspace & sq = qsa[s];
        ggml_tensor * pooled = nullptr, * kqsa = nullptr, * vqsa = nullptr;
        if (sq.qsa_blocks >= 0) {
            GGML_ASSERT(raw && cache.indexer_k[(size_t) fi]);
            pooled = qsa_pooled_keys_stable(c, L, w, cache.indexer_k[(size_t) fi], raw, sq, R);
            kqsa = ggml_view_3d(c, kw, D, sq.kv_bucket, Hk, kw->nb[1], kw->nb[2], 0);
            vqsa = ggml_view_3d(c, vw, D, sq.kv_bucket, Hk, vw->nb[1], vw->nb[2], 0);
        }
        if (spans[s * R] < 0) {
            // Every row of the slot is QSA: one pass scores, selects and attends for them all, each with its T=1
            // arithmetic (see build_full_attn).
            const Qwen4ExpQsaRow in = qsa_rows_all(c, sq, R);
            ggml_tensor * attn = build_qsa_attn(c,
                ggml_view_2d(c, cur, cur->ne[0], R, cur->nb[1], (size_t) s * R * cur->nb[1]),
                ggml_view_3d(c, q, D, Hq, R, q->nb[1], q->nb[2], (size_t) s * R * q->nb[2]),
                kqsa, vqsa, L, w, qsa_ratio(w), sq.positions, 0, pooled, sq.qsa_blocks, false, &in, gf,
                (sq.recall_q_row && fi < (int) cache.recall_q.size()) ? cache.recall_q[(size_t) fi] : nullptr,
                sq.logical_pos);
            attn = ggml_reshape_2d(c, attn, D * Hq, R);
            rows = rows ? ggml_concat(c, rows, attn, 1) : attn;
            continue;
        }
        // When batch-invariance is off and all R rows of this dense slot share the group's mask width,
        // execute one batched FlashAttention call over all R query rows instead of R separate 1-row calls
        // (reading K/V once per slot instead of R times and eliminating R-1 concat copies per layer).
        bool slot_all_dense = (mask != nullptr) && !qwen4exp_batch_invariant_enabled();
        int64_t slot_span = 0;
        for (int j = 0; slot_all_dense && j < R; ++j) {
            const int64_t sp = spans[s * R + j];
            if (sp <= 0) slot_all_dense = false;
            else slot_span = std::max(slot_span, sp);
        }
        if (slot_all_dense && mask->ne[0] == slot_span &&
            slot_span <= k_cache->ne[1] && slot_span <= v_cache->ne[1]) {
            ggml_tensor * kfull = ggml_view_3d(c, k_cache, D, slot_span, Hk, k_cache->nb[1], k_cache->nb[2], 0);
            ggml_tensor * vfull = ggml_view_3d(c, v_cache, D, slot_span, Hk, v_cache->nb[1], v_cache->nb[2], 0);
            ggml_tensor * qs = ggml_view_3d(c, qfa, D, R, Hq, qfa->nb[1], qfa->nb[2], (size_t) (s * R) * qfa->nb[1]);
            ggml_tensor * mr = ggml_view_2d(c, mask, slot_span, R, mask->nb[1], (size_t) (s * R) * mask->nb[1]);
            ggml_tensor * attn = ggml_flash_attn_ext(c, qs, kfull, vfull, mr, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
            attn = ggml_reshape_2d(c, attn, D * Hq, R);
            rows = rows ? ggml_concat(c, rows, attn, 1) : attn;
            continue;
        }
        for (int j = 0; j < R; ++j) {
            const int r = s * R + j;
            const int64_t span = spans[r];
            ggml_tensor * attn;
            if (span < 0) {
                const Qwen4ExpQsaRow in = qsa_row(c, sq, j, R);
                ggml_tensor * row_logical = sq.logical_pos
                    ? ggml_view_1d(c, sq.logical_pos, 1, (size_t) j * sizeof(int32_t)) : nullptr;
                attn = build_qsa_attn(c, column(c, cur, r),
                    ggml_view_3d(c, q, D, Hq, 1, q->nb[1], q->nb[2], (size_t) r * q->nb[2]),
                    kqsa, vqsa, L, w, qsa_ratio(w),
                    ggml_view_1d(c, sq.positions, 4, (size_t) 4 * j * sizeof(int32_t)), 0, pooled, sq.qsa_blocks,
                    false, &in, nullptr, nullptr, row_logical);
            } else {
                ggml_tensor * kfull = ggml_view_3d(c, k_cache, D, span, Hk, k_cache->nb[1], k_cache->nb[2], 0);
                ggml_tensor * vfull = ggml_view_3d(c, v_cache, D, span, Hk, v_cache->nb[1], v_cache->nb[2], 0);
                ggml_tensor * qs = ggml_view_3d(c, qfa, D, 1, Hq, qfa->nb[1], qfa->nb[2], (size_t) r * qfa->nb[1]);
                ggml_tensor * mr = ggml_view_2d(c, mask, span, 1, mask->nb[1], (size_t) r * mask->nb[1]);
                attn = ggml_flash_attn_ext(c, qs, kfull, vfull, mr, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
                ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
            }
            attn = ggml_reshape_2d(c, attn, D * Hq, 1);
            rows = rows ? ggml_concat(c, rows, attn, 1) : attn;
        }
    }
    return ggml_mul(c, rows, ggml_sigmoid(c, gate));
}

// The batched verify graph's nodes and inputs, in `ctx` and `ws`; nothing is allocated. The slots form groups of
// whole slots of at most kVerifyGroupRows rows (two or more in split mode, whose layers interleave as a multi-slot
// decode step's do); each group runs a solo verify's layer pieces over its rows, with each slot's attention rows,
// recurrence and PLE convolution against the slot's own cache. `spans`: each row's (verify_row_spans). top_n > 0 adds
// each row's top_n candidates.
bool build_batched_verify_nodes(ggml_backend_t backend, ggml_context * ctx, const Qwen4ExpWeights & w, Qwen4ExpCache * const * caches,
        int n_slots, int R, bool has_ple, const std::vector<int64_t> & spans, int top_n,
        const MoeSplitPlan & split_plan, Qwen4ExpBatchedDecodeWorkspace & ws) {
    const bool split_moe = split_plan.split_moe_experts;
    const bool offload_groups = split_moe && w.experts_offloaded();
    const bool group_split_lm_head = w.output_tail != nullptr &&
                                     (split_moe || caches[0]->remote_layers > 0);
    const int64_t T = (int64_t) n_slots * R;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, qwen4exp_graph_nodes(w), false);
    if (!gf) return false;
    ws.expert_nodes.clear();
    ws.split_plan = split_plan;
    Qwen4ExpLayerBuilder lb(ctx, gf, w, *caches[0], /*verify=*/true, split_moe, has_ple, ws.expert_nodes);
    ws.inp_emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, T);
    ggml_set_input(ws.inp_emb);
    ws.ple_in = nullptr;
    if (has_ple) {
        ws.ple_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) w.ple_head_dim * w.ple_n_heads, T);
        ggml_set_input(ws.ple_in);
    }
    ws.masks.clear();
    ws.kv_rows.clear();
    ws.kv_rows_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_slots * R);
    ggml_set_input(ws.kv_rows_all);
    std::vector<ggml_tensor *> kv_rows_remote;
    const size_t n_linear = caches[0]->linear_layer_ids.size();
    ws.spec_log.assign((size_t) n_slots * n_linear, nullptr);
    for (int s = 0; s < n_slots; ++s) {
        ws.kv_rows.push_back(ggml_view_1d(ctx, ws.kv_rows_all, R, (size_t) s * R * sizeof(int32_t)));
    }
    ws.slot_ids = nullptr;
    // QSA slots: each one's runtime inputs (a stable verify graph's of R rows) and M-RoPE positions, and their views
    // of the inputs' copy on the expert device for the layers that run there (as a group's masks).
    build_slot_qsa(ctx, caches, spans, R, ws);
    std::vector<Qwen4ExpDecodeWorkspace> slot_qsa_remote;

    struct SlotGroup {
        int s0 = 0, ns = 0;   // its slots
        ggml_tensor * res_hc = nullptr, * xn_next = nullptr, * inject = nullptr;
        ggml_tensor * positions = nullptr, * routed = nullptr;
        // Its dense rows' masks (one input; null when every row is QSA), and their copy on the expert device for the
        // layers that run there: the rows' views of it do not cross on their own (a split takes at most 30 inputs).
        ggml_tensor * mask = nullptr, * mask_remote = nullptr;
        HcPending pend;
        Qwen4ExpMoeRoute route;
    };
    const int wide_group_rows = verify_group_rows(offload_groups);
    // Keep B=3..4 (T=12..16) in one single group on both AMD HIP and NVIDIA CUDA so dense and
    // MoE weights are read once per step instead of twice; T <= GGML_HC_BOUNDARY_MAX_T (B=1..2)
    // still takes fused GGML_OP_HC_BOUNDARY automatically.
    const bool clamp_hcb = !split_plan.use_multi_backend_sched && T <= GGML_HC_BOUNDARY_MAX_T &&
                           hc_boundary_on(backend, w, T);
    const int max_group_rows = clamp_hcb
        ? std::min(wide_group_rows, (int) GGML_HC_BOUNDARY_MAX_T)
        : wide_group_rows;
    const int per_group = std::max(1, max_group_rows / R);
    int n_groups = (n_slots + per_group - 1) / per_group;
    if (offload_groups && n_groups < 2 && n_slots >= 2) n_groups = 2;
    std::vector<SlotGroup> groups((size_t) n_groups);
    int64_t max_gn = 0;
    for (int g = 0, s0 = 0; g < n_groups; ++g) {
        SlotGroup & G = groups[(size_t) g];
        G.s0 = s0;
        G.ns = n_slots / n_groups + (g < n_slots % n_groups ? 1 : 0);
        s0 += G.ns;
        const int64_t n = (int64_t) G.ns * R;
        max_gn = std::max(max_gn, n);
        int64_t span = 0;
        for (int64_t r = (int64_t) G.s0 * R; r < (int64_t) (G.s0 + G.ns) * R; ++r)
            span = std::max(span, spans[(size_t) r]);
        if (span > 0) {
            G.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, span, n);
            ggml_set_input(G.mask);
        }
        ws.masks.push_back(G.mask);
        ggml_tensor * emb = ggml_view_2d(ctx, ws.inp_emb, w.n_embd, n, ws.inp_emb->nb[1],
                                         (size_t) G.s0 * R * ws.inp_emb->nb[1]);
        G.res_hc = repeat_dim1(ctx, ggml_reshape_3d(ctx, emb, w.n_embd, 1, n), w.n_hc);
    }
    lb.hcb = !split_plan.use_multi_backend_sched && hc_boundary_on(backend, w, max_gn);

    auto stage_r = [&](SlotGroup & G, int il) {
        const Qwen4ExpLayer & L = w.layers[il];
        const int64_t n = (int64_t) G.ns * R;
        Qwen4ExpCache * const * gc = caches + G.s0;
        if (L.is_ple && has_ple) {
            // Batch PLE table projections once over all group rows (matching build_batched_decode_nodes);
            // only the stateful conv windows branch per slot.
            ggml_tensor * ple_all = ggml_view_2d(ctx, ws.ple_in, ws.ple_in->ne[0], n, ws.ple_in->nb[1],
                                                 (size_t) G.s0 * R * ws.ple_in->nb[1]);
            ggml_tensor * key_all = mm(ctx, w.lora.get(), L.ple_key, ple_all);
            ggml_tensor * val_all = mm(ctx, w.lora.get(), L.ple_value, ple_all);
            ggml_tensor * rows = nullptr;
            for (int j = 0; j < G.ns; ++j) {
                ggml_tensor * hidden = ggml_view_3d(ctx, G.res_hc, w.n_embd, w.n_hc, R,
                    G.res_hc->nb[1], G.res_hc->nb[2], (size_t) j * R * G.res_hc->nb[2]);
                ggml_tensor * key_j = ggml_view_2d(ctx, key_all, key_all->ne[0], R, key_all->nb[1],
                    (size_t) j * R * key_all->nb[1]);
                ggml_tensor * val_j = ggml_view_2d(ctx, val_all, val_all->ne[0], R, val_all->nb[1],
                    (size_t) j * R * val_all->nb[1]);
                ggml_tensor * row = build_ple_projected(ctx, gf, hidden, key_j, val_j, L, w,
                    gc[j]->ple_conv_state[(size_t) lb.ple_idx[il]], gc[j]->spec_ple);
                rows = rows ? ggml_concat(ctx, rows, row, 2) : row;
            }
            G.res_hc = rows;
            G.xn_next = nullptr;
        }
        ggml_tensor * cur_q8 = nullptr;
        ggml_tensor * cur = lb.attn_input(il, G.res_hc, G.xn_next, G.inject, &G.pend, &cur_q8);
        if (L.is_full_attention) {
            const int fi = lb.full_idx[il];
            if (caches[0]->remote(fi) && G.inject) ggml_build_forward_expand(gf, G.inject);
            if (!G.positions) {
                G.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n);
                ggml_set_input(G.positions);
            }
            // A layer whose rows live on the expert device runs there: the group's input, positions, masks and K/V
            // rows and the QSA inputs cross (its masks and the QSA inputs once a step, through the copy the first such
            // layer makes).
            cur = lb.on_cache_device(fi, [&] {
                ggml_tensor * mask = G.mask;
                ggml_tensor * const * kv_rows = ws.kv_rows.data();
                const Qwen4ExpDecodeWorkspace * qsa = ws.slot_qsa.data();
                if (caches[0]->remote(fi)) {
                    if (G.mask && !G.mask_remote) G.mask_remote = ggml_cont(ctx, G.mask);
                    mask = G.mask_remote;
                    if (kv_rows_remote.empty()) {
                        ggml_tensor * buf = ggml_cont(ctx, ws.kv_rows_all);
                        for (int s = 0; s < n_slots; ++s) {
                            kv_rows_remote.push_back(ggml_view_1d(ctx, buf, R, (size_t) s * R * sizeof(int32_t)));
                        }
                    }
                    kv_rows = kv_rows_remote.data();
                    if (ws.qsa_params && slot_qsa_remote.empty()) {
                        slot_qsa_remote = slot_qsa_views(ctx, spans, R, ggml_cont(ctx, ws.qsa_params),
                            ggml_cont(ctx, ws.qsa_visibility), ggml_cont(ctx, ws.qsa_positions),
                            nullptr, 0, 0, nullptr,
                            ws.qsa_logical_pos ? ggml_cont(ctx, ws.qsa_logical_pos) : nullptr);
                    }
                    if (ws.qsa_params) qsa = slot_qsa_remote.data();
                }
                ggml_tensor * qfull = mm_q8(ctx, w.lora.get(), L.wq, cur, cur_q8);
                ggml_tensor * kraw = mm_q8(ctx, w.lora.get(), L.wk, cur, cur_q8);
                ggml_tensor * vraw = mm_q8(ctx, w.lora.get(), L.wv, cur, cur_q8);
                if (gf && cur->ne[1] <= QWEN4EXP_MTP_MAX_VERIFY) {
                    ggml_build_forward_expand(gf, qfull);
                    ggml_build_forward_expand(gf, kraw);
                    ggml_build_forward_expand(gf, vraw);
                }
                return mm(ctx, w.lora.get(), L.wo, build_full_attn_verify(ctx, gf, qfull, kraw, vraw, cur, G.positions, mask,
                    kv_rows + G.s0, spans.data() + (size_t) G.s0 * R, L, w, gc, G.ns, R, fi,
                    w.qsa && !caches[0]->kvflash, qsa + G.s0));
            });
        } else {
            // The input projections run over the group's rows; each slot's conv and recurrence over its own rows and
            // state (writing every row's state to its rollback rows), as its solo verify runs them.
            const int li = lb.lin_idx[il];
            const Qwen4ExpLinearProj p = linear_attn_proj(ctx, gf, cur, L, w.lora.get(), /*step_rows=*/true, cur_q8);
            // ssm_out runs once over the group's gated-norm rows (a solo verify's R rows take its F32 path too: the
            // fused F16 one starts at 512 rows).
            ggml_tensor * rows = nullptr;
            for (int j = 0; j < G.ns; ++j) {
                ggml_tensor * row = linear_attn_rows(ctx, gf, linear_attn_proj_rows(ctx, p, (int64_t) j * R, R), L, w,
                    gc[j]->ssm_state[(size_t) li], gc[j]->conv_state[(size_t) li], gc[j]->spec_slot0,
                    &ws.spec_log[(size_t) (G.s0 + j) * n_linear + (size_t) li], gc[j]->spec_conv[(size_t) li],
                    /*project=*/false);
                rows = rows ? ggml_concat(ctx, rows, row, 1) : row;
            }
            cur = ggml_reshape_2d(ctx, mm(ctx, w.lora.get(), L.ssm_out, rows), w.n_embd, n);
        }
        if (!split_moe || !qwen4exp_split_layer(L, w)) {
            G.res_hc = lb.ffn_half(il, cur, G.inject, G.res_hc, n, G.xn_next, &G.pend);
            return;
        }
        cur = lb.ffn_input(il, cur, G.inject, G.res_hc, n);
        G.route = build_moe_route(ctx, cur, L, w, nullptr, /*step_rows=*/true);
        for (ggml_tensor * t : { G.route.xin, G.route.sel, G.route.wsel, G.route.shared, G.inject, G.res_hc }) {
            ggml_build_forward_expand(gf, t);
        }
    };
    auto stage_s = [&](SlotGroup & G, int il) {
        if (!G.route.sel) return;
        G.routed = build_moe_routed(ctx, G.route, w.layers[il], w, ws.expert_nodes);
        ggml_build_forward_expand(gf, G.routed);
    };
    auto stage_c = [&](SlotGroup & G, int il) {
        if (!G.route.sel) return;
        G.res_hc = lb.ffn_output(il, moe_join(ctx, G.routed, G.route.shared), G.inject, G.res_hc,
                                 (int64_t) G.ns * R, G.xn_next);
        G.route = {};
        if (G.xn_next) ggml_build_forward_expand(gf, G.xn_next);
        ggml_build_forward_expand(gf, G.res_hc);
    };
    if (n_groups > 1) {
        interleave_layers(w.n_layer, groups, stage_r, stage_s, stage_c);
    } else {
        for (int il = 0; il < w.n_layer; ++il) {
            stage_r(groups[0], il);
            stage_s(groups[0], il);
            stage_c(groups[0], il);
        }
    }

    // Each group's output head (at most verify_group_rows rows: the one-row product's arithmetic), greedy picks and,
    // for sampled slots, top candidates; the rows stay on the device for a sampler that needs a whole row.
    ws.groups.clear();
    ggml_tensor * res_hc = nullptr;
    for (SlotGroup & G : groups) {
        Qwen4ExpBatchedDecodeWorkspace::GroupInput out{G.positions, nullptr, G.s0 * R, G.ns * R};
        out.logits = build_lm_head(ctx, gf, w, lb.output_mix(G.res_hc, G.xn_next, &G.pend),
                                   group_split_lm_head ? &ws.expert_nodes : nullptr);
        out.greedy = ggml_argmax(ctx, out.logits);
        if (top_n > 0) {
            out.top_ids = ggml_top_k(ctx, out.logits, top_n);
            out.top_vals = ggml_get_rows(ctx, ggml_reshape_3d(ctx, out.logits, 1, out.logits->ne[0], out.logits->ne[1]),
                                         out.top_ids);
        }
        for (ggml_tensor * t : {out.logits, out.greedy, out.top_ids, out.top_vals}) {
            if (!t) continue;
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }
        ws.groups.push_back(out);
        res_hc = res_hc ? ggml_concat(ctx, res_hc, G.res_hc, 2) : G.res_hc;
    }
    ws.logits = nullptr;
    ws.greedy = nullptr;
    ws.hidden = ggml_cont(ctx, res_hc);
    ggml_set_output(ws.hidden);
    ggml_build_forward_expand(gf, ws.hidden);
    ws.gf = gf;
    ws.rows = R;
    ws.top_n = top_n;
    return true;
}

// A verify row's span: a T=1 decode's at that position in the multi-slot graph (batched_span), dense or QSA as that
// decode is. A slot's QSA rows share the K/V bucket of its last row, as its solo verify's do.
std::vector<int64_t> verify_row_spans(const Qwen4ExpWeights & w, Qwen4ExpCache * const * caches,
                                      const int32_t * positions, int n_slots, int R) {
    const bool uniform_dense = !qwen4exp_batch_invariant_enabled();
    std::vector<int64_t> spans;
    spans.reserve((size_t) n_slots * (size_t) R);
    int64_t max_dense = 0;
    for (int s = 0; s < n_slots; ++s) {
        for (int j = 0; j < R; ++j) {
            const bool qsa = qsa_mode(w, *caches[s], 1, positions[s] + j, w.qsa) != QSA_DENSE;
            const int64_t sp = batched_span(*caches[s], positions[s] + ((qsa || uniform_dense) ? R - 1 : j), qsa);
            spans.push_back(sp);
            if (sp > max_dense) max_dense = sp;
        }
    }
    // When batch-invariance is off, align nearby dense slots to the batch's largest dense span so
    // staggered slots step up together (one rebuild instead of N*R) and every dense slot matches
    // mask->ne[0] for single-launch batched FlashAttention.
    if (uniform_dense && max_dense > 0) {
        for (int s = 0; s < n_slots; ++s) {
            const int64_t cap = qwen4exp_attn_cap(*caches[s]);
            bool slot_all_dense = true;
            int64_t slot_span = 0;
            for (int j = 0; j < R; ++j) {
                const int64_t sp = spans[(size_t) s * (size_t) R + (size_t) j];
                if (sp <= 0) { slot_all_dense = false; break; }
                slot_span = std::max(slot_span, sp);
            }
            if (slot_all_dense && max_dense <= cap && max_dense <= slot_span + 1024) {
                for (int j = 0; j < R; ++j) spans[(size_t) s * (size_t) R + (size_t) j] = max_dense;
            }
        }
    }
    return spans;
}

// True when an existing batched-verify workspace's spans can safely replay this step without
// rebuilding the graph. QSA rows must match bucket exactly; dense rows reuse any existing span
// that already covers [0..pos+j] within cache bounds and is not grossly oversized past the
// requested span (eliminating staggered single-step rebuilds across 256-token boundaries).
bool verify_spans_compatible(const std::vector<int64_t> & ws_spans,
                             const std::vector<int64_t> & req_spans,
                             Qwen4ExpCache * const * caches,
                             const int32_t * positions,
                             int n_slots, int R) {
    if (ws_spans.size() != req_spans.size()) return false;
    for (int s = 0; s < n_slots; ++s) {
        const int64_t cap = qwen4exp_attn_cap(*caches[s]);
        for (int j = 0; j < R; ++j) {
            const size_t r = (size_t) s * (size_t) R + (size_t) j;
            const int64_t ws_sp = ws_spans[r];
            const int64_t req_sp = req_spans[r];
            if (req_sp < 0 || ws_sp < 0) {
                if (ws_sp != req_sp) return false;
            } else {
                const int64_t kv_len = (int64_t) positions[s] + j + 1;
                if (ws_sp < kv_len || ws_sp > cap) return false;
                if (ws_sp > req_sp + std::max<int64_t>(1024, req_sp)) return false;
            }
        }
    }
    return true;
}

}  // namespace

Qwen4ExpGraphMemory qwen4exp_batched_verify_graph_memory(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache & cache, int n_slots, int rows, int pos) {
    Qwen4ExpGraphMemory memory;
    memory.graph = SIZE_MAX;
    if (n_slots < 1 || n_slots > kQwen4ExpMaxBatchedSlots || rows < 2 || rows > cache.mtp_draft + 1 ||
        !qwen4exp_verify_supported(cache) || pos < 0 || pos + rows > cache.max_ctx) return memory;
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    ggml_context * ctx = graph_context(nullptr, backend, w, cache.max_ctx, false);
    if (!ctx) return memory;
    // An allocation plan only: the slots share one cache and nothing runs.
    std::vector<Qwen4ExpCache *> caches((size_t) n_slots, &cache);
    std::vector<int32_t> positions((size_t) n_slots, pos);
    Qwen4ExpBatchedDecodeWorkspace plan;
    const MoeSplitPlan split_plan = qwen4exp_batched_split_plan(w, cache, n_slots, rows, /*is_verify=*/true);
    if (build_batched_verify_nodes(backend, ctx, w, caches.data(), n_slots, rows,
            w.ple_reader.available() && !cache.ple_layer_ids.empty(),
            verify_row_spans(w, caches.data(), positions.data(), n_slots, rows), kPlanTopN, split_plan, plan)) {
        memory.graph = 0;
        graph_memory(backend, ctx, plan.gf, w.gfx1151, memory);
    }
    ggml_free(ctx);
    return memory;
}

bool qwen4exp_verify_batched_supported(ggml_backend_t backend, const Qwen4ExpWeights & w,
                                       Qwen4ExpCache * const * caches, const int32_t * positions, int n_slots,
                                       int rows) {
    if (n_slots < 1 || n_slots > kQwen4ExpMaxBatchedSlots || rows < 2 || rows > kVerifyGroupRows) return false;
    for (int s = 0; s < n_slots; ++s) {
        const Qwen4ExpCache * c = caches[s];
        if (!c || !qwen4exp_verify_supported(*c) || rows > c->mtp_draft + 1 || c->kvflash ||
            positions[s] < 0 || positions[s] + rows > c->max_ctx ||
            c->linear_layer_ids != caches[0]->linear_layer_ids || c->full_layer_ids != caches[0]->full_layer_ids ||
            c->ple_layer_ids != caches[0]->ple_layer_ids) return false;
        for (int prev = 0; prev < s; ++prev) if (caches[prev] == c) return false;
        // Rows past the QSA boundary attend through a stable graph's runtime inputs, which the backend must serve.
        if (qsa_mode(w, *c, 1, positions[s] + rows - 1, w.qsa) != QSA_DENSE &&
            !stable_qsa_supported(backend, w, *c, (int64_t) positions[s] + rows)) return false;
    }
    return true;
}

bool qwen4exp_verify_batched_matches(const Qwen4ExpBatchedDecodeWorkspace & ws,
        ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, const int32_t * positions,
        int n_slots, int rows, int top_n) {
    if (!ws.gf || !backend || !caches || !positions || n_slots < 1 || !caches[0]) return false;
    const int eff_top_n = std::max(0, top_n);
    if (ws.rows != rows || ws.top_n != eff_top_n || ws.caches.size() != (size_t) n_slots ||
        !std::equal(ws.caches.begin(), ws.caches.end(), caches) ||
        stable_workspace_stale(ws, backend, w, caches[0]->max_ctx)) {
        return false;
    }
    const MoeSplitPlan desired_split = qwen4exp_batched_split_plan(w, *caches[0], n_slots, rows, /*is_verify=*/true);
    if (ws.split_plan != desired_split) return false;
    const std::vector<int64_t> req_spans = verify_row_spans(w, caches, positions, n_slots, rows);
    return verify_spans_compatible(ws.spans, req_spans, caches, positions, n_slots, rows);
}

Qwen4ExpForwardResult qwen4exp_verify_batched(ggml_backend_t backend, const Qwen4ExpWeights & w,
        Qwen4ExpCache * const * caches, const int32_t * tokens, const int32_t * positions, int n_slots, int R,
        Qwen4ExpBatchedDecodeWorkspace & ws, Qwen4ExpRowOutputs & out, std::vector<float> & hidden) {
    Qwen4ExpForwardResult result;
    const int top_n = std::max(0, out.top_n);
    out.on_device = false;
    out.greedy.clear();
    out.top_vals.clear();
    out.top_ids.clear();
    hidden.clear();
    if (!backend || !caches || !tokens || !positions ||
        !qwen4exp_verify_batched_supported(backend, w, caches, positions, n_slots, R)) return result;
    const Qwen4ExpCudaScope profile(w.graph_fusions());
    const bool has_ple = w.ple_reader.available() && !caches[0]->ple_layer_ids.empty();
    const int64_t T = (int64_t) n_slots * R;

    // Each slot's embeddings and PLE rows (as its solo verify prepares them), and its rows' PLE n-gram tails for the
    // rollback to keep.
    std::vector<float> & emb = ws.scratch_emb;
    std::vector<float> & ple = ws.scratch_ple;
    emb.clear();
    ple.clear();
    emb.reserve((size_t) w.n_embd * T);
    if (has_ple) ple.reserve((size_t) w.ple_head_dim * w.ple_n_heads * T);
    for (int s = 0; s < n_slots; ++s) {
        Qwen4ExpCache & cache = *caches[s];
        const int32_t * tok = tokens + (size_t) s * R;
        const Qwen4ExpInputs in = qwen4exp_prepare_inputs(w, tok, R, cache.ple_prev);
        if (!in.ok || in.emb.size() != (size_t) w.n_embd * R) return result;
        emb.insert(emb.end(), in.emb.begin(), in.emb.end());
        ple.insert(ple.end(), in.ple.begin(), in.ple.end());
        cache.spec_tokens = 0;
        auto prev = cache.ple_prev;
        for (int t = 0; t < R; ++t) {
            if (has_ple) {
                prev.push_back(tok[t]);
                if ((int) prev.size() >= w.ple_ngram_size) prev.erase(prev.begin());
            }
            cache.spec_ple_prev[(size_t) t] = prev;
        }
    }
    if (has_ple && ple.size() != (size_t) w.ple_head_dim * w.ple_n_heads * T) return result;

    const std::vector<int64_t> spans = verify_row_spans(w, caches, positions, n_slots, R);
    for (int s = 0; s < n_slots; ++s) {
        // A slot with QSA rows pools as its graph goes, from the already-pooled prefix.
        if (spans[(size_t) s * R + R - 1] < 0 && caches[s]->indexer_blocks < positions[s] / 4 &&
            !bootstrap_qsa_prefix(backend, w, *caches[s], positions[s])) return result;
    }
    const MoeSplitPlan desired_split = qwen4exp_batched_split_plan(w, *caches[0], n_slots, R, /*is_verify=*/true);
    const bool replay = ws.gf && ws.rows == R && ws.top_n == top_n &&
        !stable_workspace_stale(ws, backend, w, caches[0]->max_ctx) &&
        ws.split_plan == desired_split &&
        ws.caches.size() == (size_t) n_slots &&
        std::equal(ws.caches.begin(), ws.caches.end(), caches) &&
        verify_spans_compatible(ws.spans, spans, caches, positions, n_slots, R);
    if (!replay) {
        ggml_context * ctx = graph_context(&ws, backend, w, caches[0]->max_ctx, /*verify=*/true);
        if (!ctx || !build_batched_verify_nodes(backend, ctx, w, caches, n_slots, R, has_ple, spans, top_n, desired_split, ws)) {
            clear_qwen4exp_batched_decode_workspace(ws);
            return result;
        }
        int64_t kv_len = 0;
        for (const int64_t span : spans) kv_len = std::max<int64_t>(kv_len, std::abs(span));
        ggml_backend_sched_t sched = nullptr;
        ggml_gallocr_t galloc = nullptr;
        if (!allocate_graph(backend, w, *caches[0], &ws, /*verify=*/true, desired_split.use_multi_backend_sched,
                            ws.gf, ws.expert_nodes, T, kv_len, sched, galloc)) {
            clear_qwen4exp_batched_decode_workspace(ws);
            return result;
        }
        ws.caches.assign(caches, caches + n_slots);
        ws.spans = spans;
    }
    ++(replay ? ws.replays : ws.builds);
    const bool use_sched = ws.split_plan.use_multi_backend_sched;
    const bool offload_groups = ws.split_plan.split_moe_experts && w.experts_offloaded();

    const size_t hd = (size_t) w.n_embd * w.n_hc;
    if ((size_t) ggml_nelements(ws.hidden) != hd * (size_t) T) return result;

    // Stage all inputs into pinned host memory so every H2D upload runs asynchronously.
    size_t pos_elems = 0;
    for (const auto & G : ws.groups) if (G.positions) pos_elems += (size_t) 4 * G.n;
    const size_t kv_elems = (size_t) n_slots * R;
    ws.scratch_i32.assign(pos_elems + kv_elems, 0);
    size_t mask_elems = 0;
    for (size_t g = 0; g < ws.groups.size(); ++g) {
        if (ws.masks[g]) mask_elems += (size_t) (ws.masks[g]->ne[0] * ws.groups[g].n);
    }
    ws.scratch_mask.assign(mask_elems, ggml_fp32_to_fp16(-INFINITY));

    Qwen4ExpStableInputs in;
    in.backend = backend;
    in.split = use_sched;
    in.stage = qwen4exp_pinned(backend, ws.host_in, ws.host_in_need);
    in.stage_size = in.stage ? ggml_backend_buffer_get_size(ws.host_in) : 0;

    in.set(ws.inp_emb, emb.data(), emb.size() * sizeof(float));
    if (ws.ple_in) in.set(ws.ple_in, ple.data(), ple.size() * sizeof(float));
    size_t i32_off = 0;
    for (const auto & G : ws.groups) {
        if (!G.positions) continue;
        int32_t * p = ws.scratch_i32.data() + i32_off;
        for (int j = 0; j < G.n; ++j) {
            const int r = G.s0 + j;
            int32_t mrope[4];
            caches[r / R]->rope.fill_one(mrope, positions[r / R] + r % R);
            p[(size_t) 0 * G.n + j] = mrope[0];
            p[(size_t) 1 * G.n + j] = mrope[1];
            p[(size_t) 2 * G.n + j] = mrope[2];
            p[(size_t) 3 * G.n + j] = 0;
        }
        in.set(G.positions, p, (size_t) 4 * G.n * sizeof(int32_t));
        i32_off += (size_t) 4 * G.n;
    }
    if (ws.kv_rows_all) {
        int32_t * rows_dst = ws.scratch_i32.data() + i32_off;
        for (int s = 0; s < n_slots; ++s) {
            for (int j = 0; j < R; ++j) {
                rows_dst[(size_t) s * R + (size_t) j] = qwen4exp_kv_row(*caches[s], positions[s] + j);
            }
        }
        in.set(ws.kv_rows_all, rows_dst, (size_t) n_slots * R * sizeof(int32_t));
        i32_off += (size_t) n_slots * R;
    }
    size_t mask_off = 0;
    for (size_t g = 0; g < ws.groups.size(); ++g) {
        // Column j: dense row G.s0 + j's causal mask over its span; past the span, and for a QSA row, nothing reads.
        const auto & G = ws.groups[g];
        ggml_tensor * m = ws.masks[g];
        if (!m) continue;
        const int64_t cols = m->ne[0];
        ggml_fp16_t * mask_dst = ws.scratch_mask.data() + mask_off;
        for (int j = 0; j < G.n; ++j) {
            const int r = G.s0 + j;
            if (ws.spans[(size_t) r] < 0) continue;
            qwen4exp_causal_mask(*caches[r / R], mask_dst + (size_t) j * cols, ws.spans[(size_t) r],
                                 positions[r / R] + r % R);
        }
        in.set(m, mask_dst, (size_t) (cols * G.n) * sizeof(ggml_fp16_t));
        mask_off += (size_t) (cols * G.n);
    }
    upload_slot_qsa(caches, positions, ws.spans, R, ws, in);
    in.finish();
    ws.host_in_need = in.stage_need;
    if (ws.qsa_params) {
        in.qsa_visibility.swap(ws.scratch_qsa_vis);
        in.qsa_params.swap(ws.scratch_qsa_params);
        in.i32.swap(ws.scratch_qsa_i32);
        in.chunk_rows.swap(ws.scratch_qsa_chunk_rows);
        in.recall_q_rows.swap(ws.scratch_qsa_recall_rows);
    }

    out.greedy.resize((size_t) T);
    out.top_vals.resize((size_t) T * top_n);
    out.top_ids.resize((size_t) T * top_n);
    hidden.resize(hd * (size_t) T);
    std::vector<Qwen4ExpRead> rs;
    rs.reserve(ws.groups.size() * (top_n > 0 ? 3 : 1) + 1);
    for (const auto & G : ws.groups) {
        rs.push_back({G.greedy, out.greedy.data() + G.s0});
        if (top_n == 0) continue;
        rs.push_back({G.top_vals, out.top_vals.data() + (size_t) G.s0 * top_n});
        rs.push_back({G.top_ids, out.top_ids.data() + (size_t) G.s0 * top_n});
    }
    rs.push_back({ws.hidden, hidden.data()});

    // The rows this graph writes, recorded before it runs: a failed compute may still have written them.
    for (int s = 0; s < n_slots; ++s) {
        if (positions[s] + R > caches[s]->kv_dirty_rows) caches[s]->kv_dirty_rows = positions[s] + R;
        if ((positions[s] + R) / 4 > caches[s]->indexer_dirty_blocks) {
            caches[s]->indexer_dirty_blocks = (positions[s] + R) / 4;
        }
    }
    ggml_status status;
    Qwen4ExpPinnedReads reads;
    {
        const bool batch_inv = qwen4exp_batch_invariant_enabled();
        const ScopedCudaGraphOverrides overrides(false, 0, false, 0, /*mmvq_batch_invariant=*/batch_inv,
                                                 /*mmvq_invariant_max_ncols=*/batch_inv ? verify_group_rows(offload_groups) : 0);
        if (use_sched && w.hot) w.hot->tick(backend, w);
        status = compute_and_queue_reads(backend, use_sched ? ws.sched : nullptr, ws.gf, reads, ws.host_out,
                                         std::move(rs));
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[qwen4exp] batched verify compute failed\n");
        clear_qwen4exp_batched_decode_workspace(ws);
        return result;
    }
    reads.finish();
    out.on_device = true;
    const size_t n_linear = caches[0]->linear_layer_ids.size();
    for (int s = 0; s < n_slots; ++s) {
        if (spans[(size_t) s * R + R - 1] < 0) caches[s]->indexer_blocks = (positions[s] + R) / 4;
        caches[s]->spec_pos = positions[s];
        caches[s]->spec_tokens = R;
        caches[s]->spec_log.assign(ws.spec_log.begin() + (std::ptrdiff_t) (s * n_linear),
                                   ws.spec_log.begin() + (std::ptrdiff_t) ((s + 1) * n_linear));
    }
    result.ok = true;
    return result;
}

bool qwen4exp_verify_batched_row(const Qwen4ExpBatchedDecodeWorkspace & ws, const Qwen4ExpWeights & w, int row,
                                 std::vector<float> & out) {
    for (const auto & G : ws.groups) {
        if (row < G.s0 || row >= G.s0 + G.n || !G.logits) continue;
        out.resize((size_t) w.n_vocab);
        const size_t bytes = (size_t) w.n_vocab * sizeof(float);
        ggml_backend_tensor_get(G.logits, out.data(), (size_t) (row - G.s0) * bytes, bytes);
        return true;
    }
    return false;
}

void qwen4exp_run_indexer_recall(ggml_backend_t backend, const Qwen4ExpWeights & w,
                                 Qwen4ExpCache & cache, int recall_mode,
                                 std::optional<ScopedScoreHook> & keep,
                                 int replay_from_pos,
                                 std::vector<float> * out_scores) {
    const auto t0 = std::chrono::steady_clock::now();
    KvFlashPager * pager = cache.kvflash.get();
    const int n_pos = cache.cur_pos;
    const int chunk_tokens = pager ? pager->chunk_tokens() : 64;
    const int pool_chunks = pager ? pager->pool_tokens() / chunk_tokens : 0;
    if (pager && !q4_recall_pages(n_pos, pager->pool_tokens())) return;   // nothing paged out: nothing to recall
    Qwen4ExpRecallPicks picks;
    if (!qwen4exp_recall_picks(backend, w, cache, picks)) {
        if (picks.graph_failed) std::fprintf(stderr, "[q4-recall] FAILED: the pick graph did not allocate or compute (%d positions)\n", n_pos);
        else std::fprintf(stderr, "[q4-recall] skipped: no captured queries, or %d positions hold no more blocks than the top-k budget\n", n_pos);
        return;
    }
    const int bpc = chunk_tokens / picks.ratio, n_chunks = (n_pos + chunk_tokens - 1) / chunk_tokens;
    if (chunk_tokens % picks.ratio != 0) {
        std::fprintf(stderr, "[q4-recall] chunk of %d tokens is not a multiple of the %d-token block; skipping\n",
                     chunk_tokens, picks.ratio);
        return;
    }
    std::vector<int> visible((size_t) picks.queries);   // query t sees the blocks complete at its own position
    for (int t = 0; t < picks.queries; ++t) visible[(size_t) t] = (picks.pos0 + t + 1) / picks.ratio;
    const std::vector<float> votes = q4_recall_chunk_votes(picks.ids, picks.layers, picks.queries, picks.budget, bpc,
                                                           n_chunks, &visible);
    const std::vector<float> scores = q4_recall_chunk_scores(votes);
    double total = 0;
    for (float v : votes) total += v;
    const std::vector<int> top = q4_recall_top(scores, pool_chunks > 0 ? pool_chunks : 8);
    std::string top_s;
    for (size_t i = 0; i < top.size() && i < 8; ++i) {
        char b[48];
        std::snprintf(b, sizeof b, "%s%d:%d", i ? "," : "", top[i], (int) votes[(size_t) top[i]]);
        top_s += b;
    }
    int nonres = 0;
    for (int c : top) nonres += !(pager && pager->is_resident(c));
    char resid[48] = "n/a";
    if (pager) std::snprintf(resid, sizeof resid, "%d/%d", nonres, pool_chunks);
    const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    std::fprintf(stderr, "[q4-recall] n_chunks=%d pool_chunks=%d top=[%s] nonresident_in_top=%s votes_total=%.0f ms=%.1f\n",
                 n_chunks, pool_chunks, top_s.c_str(), resid, total, ms());
    if (recall_mode < 2 || !pager) return;

    // Mode 2: rank every chunk (resident or paged out) by votes. Chunks past the prompt (generated ones) outrank every
    // prompt chunk so the decode's evictions take prompt chunks first. The hook stays for this request's decode.
    keep.emplace(*pager);
    pager->score_hook = [scores](int c) { return c < (int) scores.size() ? scores[(size_t) c] : 1e6f + (float) c; };
    if (out_scores) *out_scores = votes;
    // Protect the newest chunks (the last turn) and, when rewinding for two-pass tail replay, every chunk
    // that truncate(replay_from_pos, refill=false) will return to free_blocks_ so Pass 2 causes zero evictions.
    const int query_tail = 4 + (picks.queries + chunk_tokens - 1) / chunk_tokens;
    const int replay_tail = (replay_from_pos >= 0 && replay_from_pos < n_pos)
        ? std::max(0, (n_chunks - 1) - (replay_from_pos / chunk_tokens)) : 0;
    const int tail = std::min(std::max(query_tail, replay_tail), pool_chunks / 2);
    std::vector<uint8_t> was(n_chunks);
    for (int c = 0; c < n_chunks; ++c) was[(size_t) c] = pager->is_resident(c);
    const int events = pager->reselect(tail);
    int page_ins = 0;
    for (int c = 0; c < n_chunks; ++c) page_ins += !was[(size_t) c] && pager->is_resident(c);
    std::fprintf(stderr, "[q4-recall] reselect tail=%d page_ins=%d page_events=%d ms=%.1f\n", tail, page_ins, events, ms());
}

int qwen4exp_mid_decode_recall(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                               std::vector<float> & live_scores, int prompt_chunks,
                               int max_page_ins, double * out_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    KvFlashPager * pager = cache.kvflash.get();
    if (!pager || cache.decode_recall_n <= 0 || cache.recall_queries <= 0 ||
        !q4_recall_pages(cache.cur_pos, pager->pool_tokens())) return 0;
    const int chunk_tokens = pager->chunk_tokens();
    const int n_chunks = (cache.cur_pos + chunk_tokens - 1) / chunk_tokens;
    cache.recall_q_n = std::min(cache.decode_recall_n, cache.recall_queries);
    cache.recall_q_pos0 = cache.decode_recall_pos0;
    Qwen4ExpRecallPicks picks;
    if (!qwen4exp_recall_picks(backend, w, cache, picks)) return 0;
    if (chunk_tokens % picks.ratio != 0) return 0;
    const int bpc = chunk_tokens / picks.ratio;
    std::vector<int> visible((size_t) picks.queries);
    for (int t = 0; t < picks.queries; ++t) visible[(size_t) t] = (picks.pos0 + t + 1) / picks.ratio;
    const std::vector<float> votes = q4_recall_chunk_votes(picks.ids, picks.layers, picks.queries, picks.budget, bpc,
                                                           n_chunks, &visible, /*blend_mean=*/false);
    const int sink = pager->sink_chunks();
    const std::vector<int> to_page = q4_mid_decode_picks(
        live_scores, votes, prompt_chunks, sink, max_page_ins, /*decay=*/0.90f, /*min_votes=*/4.f,
        [&](int c) { return pager->is_resident(c); },
        [&](int c) { return pager->is_evictable(c); });
    const std::vector<float> scored = q4_recall_chunk_scores(live_scores);
    pager->score_hook = [scored](int c) { return c < (int) scored.size() ? scored[(size_t) c] : 1e6f + (float) c; };
    int paged_in = 0;
    for (int c : to_page) {
        if (pager->page_in(c)) ++paged_in;
    }
    if (paged_in > 0) {
        pager->synchronize_paging();
        cache.kvflash_slot_pos.resize((size_t) pager->pool_tokens());
        pager->fill_slot_pos(cache.kvflash_slot_pos.data());
    }
    if (out_ms) *out_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return paged_in;
}

// ── Packed multi-slot prefill ───────────────────────────────────────────

// One sequence segment's full attention from pre-projected group Q/K/V and
// optional indexer keys (`kraw`), returning `[D * Hq, T]` gated attention output
// ready for a shared group `L.wo` matmul.
static ggml_tensor * build_full_attn_segment(
        ggml_context * c, ggml_cgraph * gf,
        ggml_tensor * cur, ggml_tensor * qfull, ggml_tensor * k_proj, ggml_tensor * v_proj,
        ggml_tensor * kraw, const Qwen4ExpLayer & L, const Qwen4ExpWeights & w,
        ggml_tensor * k_cache, ggml_tensor * v_cache,
        ggml_tensor * indexer_k, ggml_tensor * indexer_raw,
        ggml_tensor * positions, ggml_tensor * mask, ggml_tensor * kv_row,
        int64_t kv_len, int64_t pos0, int64_t ratio,
        int64_t n_pooled, Qwen4ExpQsaMode qsa,
        bool raw_by_pos, ggml_tensor * recall_q,
        const Qwen4ExpQsaRow * pool_prompt) {
    const int64_t D  = w.n_embd_head_k;
    const int64_t Hq = w.n_head;
    const int64_t Hk = w.n_head_kv;
    const int64_t T  = cur->ne[1];

    const Qwen4ExpAttnQkv qkv = attn_qkv(c, L, w, qfull, k_proj, v_proj, positions);
    ggml_tensor * Q = qkv.q, * gate = qkv.gate, * K = qkv.k, * V = qkv.v;

    if (kv_row) {
        ggml_tensor * Krows = ggml_permute(c, K, 0, 2, 1, 3);
        ggml_tensor * Vrows = ggml_permute(c, V, 0, 2, 1, 3);
        ggml_tensor * Kwrite = ggml_set_rows(c, k_cache, Krows, kv_row);
        ggml_tensor * Vwrite = ggml_set_rows(c, v_cache, Vrows, kv_row);
        ggml_build_forward_expand(gf, Kwrite);
        ggml_build_forward_expand(gf, Vwrite);
        if (qsa != QSA_DENSE) {
            k_cache = Kwrite;
            v_cache = Vwrite;
        }
    } else {
        ggml_tensor * Kt = k_cache->type == GGML_TYPE_Q8_0
            ? ggml_permute(c, K, 0, 2, 1, 3)
            : ggml_permute(c, ggml_cast(c, K, k_cache->type), 0, 2, 1, 3);
        ggml_tensor * Vt = v_cache->type == GGML_TYPE_Q8_0
            ? ggml_permute(c, V, 0, 2, 1, 3)
            : ggml_permute(c, ggml_cast(c, V, v_cache->type), 0, 2, 1, 3);
        ggml_build_forward_expand(gf, ggml_cpy(c, Kt,
            ggml_view_3d(c, k_cache, D, T, Hk, k_cache->nb[1], k_cache->nb[2],
                         k_cache->nb[1] * (size_t) pos0)));
        ggml_build_forward_expand(gf, ggml_cpy(c, Vt,
            ggml_view_3d(c, v_cache, D, T, Hk, v_cache->nb[1], v_cache->nb[2],
                         v_cache->nb[1] * (size_t) pos0)));
    }

    const bool pool_ids = pool_prompt && qsa != QSA_DENSE;
    const int64_t kv_view = pool_ids ? k_cache->ne[1] : kv_len;
    ggml_tensor * K_full = ggml_view_3d(c, k_cache, D, kv_view, Hk, k_cache->nb[1], k_cache->nb[2], 0);
    ggml_tensor * V_full = ggml_view_3d(c, v_cache, D, kv_view, Hk, v_cache->nb[1], v_cache->nb[2], 0);

    if (indexer_raw) {
        GGML_ASSERT(kraw != nullptr);
        GGML_ASSERT(!raw_by_pos || (positions && positions->ne[0] == 4 * T));
        ggml_tensor * raw_rows = raw_by_pos ? ggml_view_1d(c, positions, T, 0) : kv_row;
        ggml_tensor * raw_write = raw_rows
            ? ggml_set_rows(c, indexer_raw, kraw, raw_rows)
            : ggml_cpy(c, kraw, ggml_view_2d(c, indexer_raw, kraw->ne[0], T, indexer_raw->nb[1],
                                             (size_t) pos0 * indexer_raw->nb[1]));
        ggml_build_forward_expand(gf, raw_write);
    }
    if (recall_q) {
        GGML_ASSERT(T > 1 && T <= recall_q->ne[2] && recall_q->ne[0] == w.indexer_head_size);
        ggml_build_forward_expand(gf, ggml_cpy(c, qsa_indexer_queries(c, cur, L, w, positions),
            ggml_view_3d(c, recall_q, recall_q->ne[0], recall_q->ne[1], T, recall_q->nb[1], recall_q->nb[2], 0)));
    }

    ggml_tensor * attn = nullptr;
    if (qsa != QSA_DENSE) {
        GGML_ASSERT(kraw && indexer_k && ratio > 1);
        const int64_t n_after = (pos0 + T) / ratio;
        ggml_tensor * pooled = n_after > w.indexer_top_k / ratio
            ? qsa_pooled_keys(c, gf, L, w, indexer_k, indexer_raw, kraw, pos0, ratio, n_pooled, n_after)
            : nullptr;
        if (pool_prompt) {
            attn = build_qsa_attn(c, cur, Q, K_full, V_full, L, w, ratio, positions, pos0, pooled, n_after,
                                  qsa == QSA_PREFILL, pool_prompt);
        } else if (qsa == QSA_PREFILL) {
            const int64_t qsa_step = (ratio % 4 == 0) ? ratio : (ratio % 2 == 0 ? ratio * 2 : ratio * 4);
            const int64_t kv_pad   = (kv_len + qsa_step - 1) / qsa_step * qsa_step;
            if (kv_pad != kv_len) {
                const int64_t pad = kv_pad - kv_len;
                ggml_tensor * zero = ggml_reshape_3d(c, ggml_scale(c,
                    ggml_arange(c, 0.0f, (float) (D * pad * Hk), 1.0f), 0.0f), D, pad, Hk);
                for (auto * cache_t : { k_cache, v_cache }) {
                    ggml_build_forward_expand(gf, ggml_cpy(c, zero,
                        ggml_view_3d(c, cache_t, D, pad, Hk, cache_t->nb[1], cache_t->nb[2],
                                     (size_t) kv_len * cache_t->nb[1])));
                }
            }
            ggml_tensor * K_pad = (kv_pad != kv_len)
                ? ggml_view_3d(c, k_cache, D, kv_pad, Hk, k_cache->nb[1], k_cache->nb[2], 0) : K_full;
            ggml_tensor * V_pad = (kv_pad != kv_len)
                ? ggml_view_3d(c, v_cache, D, kv_pad, Hk, v_cache->nb[1], v_cache->nb[2], 0) : V_full;
            attn = build_qsa_attn(c, cur, Q, K_pad, V_pad, L, w, ratio, positions, pos0, pooled, n_after, true);
        } else {
            attn = build_qsa_attn(c, cur, Q, K_full, V_full, L, w, ratio, positions, pos0, pooled, n_after, false);
        }
    } else {
        if (mask && mask->ne[0] != kv_len) {
            GGML_ASSERT(mask->ne[0] <= k_cache->ne[1] && mask->ne[0] <= v_cache->ne[1]);
            K_full = ggml_view_3d(c, k_cache, D, mask->ne[0], Hk, k_cache->nb[1], k_cache->nb[2], 0);
            V_full = ggml_view_3d(c, v_cache, D, mask->ne[0], Hk, v_cache->nb[1], v_cache->nb[2], 0);
        }
        ggml_tensor * Qfa = T == 1 ? ggml_permute(c, Q, 0, 2, 1, 3) : ggml_cont(c, ggml_permute(c, Q, 0, 2, 1, 3));
        attn = ggml_flash_attn_ext(c, Qfa, K_full, V_full, mask,
            1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
    }

    ggml_tensor * attn2 = ggml_reshape_2d(c, attn, D * Hq, T);
    return ggml_mul(c, attn2, ggml_sigmoid(c, gate));
}

bool qwen4exp_prefill_batched(ggml_backend_t backend,
                              const Qwen4ExpWeights & w,
                              const Qwen4ExpPrefillRequest * reqs,
                              int n_reqs,
                              std::vector<std::vector<float>> & out_logits,
                              std::vector<std::vector<float>> * out_hidden,
                              bool * out_mutated) {
    if (out_mutated) *out_mutated = false;
    if (!backend || !reqs || n_reqs < 1 || n_reqs > kQwen4ExpMaxBatchedSlots) return false;
    const Qwen4ExpCudaScope profile(w.graph_fusions());

    int64_t total_T = 0;
    int64_t max_kv_len = 0;
    for (int s = 0; s < n_reqs; ++s) {
        const Qwen4ExpPrefillRequest & r = reqs[s];
        if (!r.cache || !r.tokens || r.n_tokens <= 0 || r.pos0 < 0 || r.pos0 + r.n_tokens > r.cache->max_ctx ||
            r.cache->rope.active()) {
            return false;
        }
        for (int prev = 0; prev < s; ++prev) {
            if (reqs[prev].cache == r.cache) return false;
        }
        if (r.cache->remote_layers != reqs[0].cache->remote_layers ||
            r.cache->linear_layer_ids.size() != reqs[0].cache->linear_layer_ids.size() ||
            r.cache->full_layer_ids.size() != reqs[0].cache->full_layer_ids.size() ||
            r.cache->ple_layer_ids.size() != reqs[0].cache->ple_layer_ids.size()) {
            return false;
        }
        if (r.mtp_prefill && (r.n_tokens <= 1 || !qwen4exp_verify_supported(*r.cache) ||
                              !r.cache->mtp_prev_hidden || (r.pos0 > 0 && r.cache->mtp_prev_pos != r.pos0 - 1))) {
            return false;
        }
        if (r.recall_capture && (r.n_tokens <= 1 || r.cache->recall_q.empty())) {
            return false;
        }
        total_T += r.n_tokens;
        max_kv_len = std::max<int64_t>(max_kv_len, (int64_t) r.pos0 + r.n_tokens);
    }

    const bool has_ple = w.ple_reader.available() && !reqs[0].cache->ple_layer_ids.empty();
    const int64_t ple_heads = w.ple_n_heads;
    const int64_t ple_row_size = w.ple_head_dim * ple_heads;
    const int64_t ratio = std::max<int64_t>(1, qsa_ratio(w));

    // Reserve KVFlash slots and gather host inputs for every segment before building the graph.
    std::vector<Qwen4ExpInputs> local_inputs((size_t) n_reqs);
    std::vector<const Qwen4ExpInputs *> in_ptrs((size_t) n_reqs, nullptr);
    for (int s = 0; s < n_reqs; ++s) {
        if (!qwen4exp_kvflash_reserve(*reqs[s].cache, reqs[s].pos0, reqs[s].n_tokens)) return false;
        const Qwen4ExpInputs * in = reqs[s].inputs;
        if (!in) {
            local_inputs[(size_t) s] = qwen4exp_prepare_inputs(w, reqs[s].tokens, reqs[s].n_tokens,
                                                               reqs[s].cache->ple_prev);
            in = &local_inputs[(size_t) s];
        }
        if (!in->ok || in->emb.size() != (size_t) w.n_embd * (size_t) reqs[s].n_tokens ||
            (has_ple && in->ple.size() != (size_t) ple_row_size * (size_t) reqs[s].n_tokens)) {
            return false;
        }
        in_ptrs[(size_t) s] = in;
    }

    const bool moe_split = w.experts_offloaded();
    const bool split = moe_split || (w.expert_backend != nullptr && reqs[0].cache->remote_layers > 0);
    const int n_groups = (moe_split && n_reqs >= 2) ? 2 : 1;

    struct PackedSeg {
        int req_idx = 0;
        int group = 0;
        int64_t r0 = 0;          // token offset inside its group
        int64_t T = 0;
        int64_t pos0 = 0;
        int64_t kv_len = 0;
        int64_t graph_kv_len = 0;
        int out_row = -1;        // row index in group's final res_hc (when !has_mtp pruned or full)
        Qwen4ExpCache * cache = nullptr;
        Qwen4ExpQsaMode qsa = QSA_DENSE;
        bool pool_prompt_active = false;
        bool need_indexer = false;
        bool mtp_prefill = false;
        bool need_logits = false;
        bool recall_capture = false;
        ggml_tensor * positions = nullptr;
        ggml_tensor * kv_row = nullptr;
        ggml_tensor * mask = nullptr;
        Qwen4ExpQsaRow pool_in;
        ggml_tensor * mtp_positions = nullptr;
        ggml_tensor * mtp_last_hidden = nullptr;
    };

    struct PackedGroup {
        int64_t t0 = 0;
        int64_t T = 0;
        int64_t layer_T = 0;
        bool has_mtp = false;
        bool has_logits = false;
        bool done = false;
        std::vector<int> seg_indices;
        ggml_tensor * emb = nullptr;
        ggml_tensor * ple = nullptr;
        ggml_tensor * res_hc = nullptr;
        ggml_tensor * xn_next = nullptr;
        ggml_tensor * inject = nullptr;
        ggml_tensor * routed = nullptr;
        Qwen4ExpMoeRoute route;
    };

    std::vector<PackedSeg> segs((size_t) n_reqs);
    std::vector<int> order((size_t) n_reqs);
    for (int s = 0; s < n_reqs; ++s) {
        order[(size_t) s] = s;
        PackedSeg & seg = segs[(size_t) s];
        seg.req_idx = s;
        seg.T = reqs[s].n_tokens;
        seg.pos0 = reqs[s].pos0;
        seg.kv_len = seg.pos0 + seg.T;
        seg.cache = reqs[s].cache;
        seg.pool_prompt_active = seg.cache->kvflash && seg.cache->pool_qsa && !seg.cache->pool_prompt_dense;
        seg.qsa = qsa_mode(w, *seg.cache, seg.T, seg.pos0, w.qsa, /*stable_qsa=*/false, seg.pool_prompt_active);
        seg.graph_kv_len = qwen4exp_attn_rows(*seg.cache, seg.kv_len);
        seg.need_indexer = w.qsa && !seg.cache->indexer_raw.empty() && seg.cache->indexer_raw[0] != nullptr;
        seg.mtp_prefill = reqs[s].mtp_prefill;
        seg.need_logits = reqs[s].need_logits;
        seg.recall_capture = reqs[s].recall_capture;
    }
    // Longest-first balanced bin packing across groups so GPU0/GPU1 pipeline stages stay balanced.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return segs[(size_t) a].T > segs[(size_t) b].T; });

    std::vector<PackedGroup> groups((size_t) n_groups);
    for (int idx : order) {
        int best_g = 0;
        for (int g = 1; g < n_groups; ++g) {
            if (groups[(size_t) g].T < groups[(size_t) best_g].T) best_g = g;
        }
        PackedGroup & G = groups[(size_t) best_g];
        PackedSeg & seg = segs[(size_t) idx];
        seg.group = best_g;
        seg.r0 = G.T;
        G.T += seg.T;
        G.has_mtp = G.has_mtp || seg.mtp_prefill;
        G.has_logits = G.has_logits || seg.need_logits;
        G.seg_indices.push_back(idx);
    }
    {
        int64_t t0 = 0;
        for (PackedGroup & G : groups) {
            G.t0 = t0;
            t0 += G.T;
        }
    }

    ggml_context * ctx = graph_context(nullptr, backend, w, reqs[0].cache->max_ctx, /*verify=*/false);
    if (!ctx) return false;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, qwen4exp_graph_nodes(w), false);
    std::vector<ggml_tensor *> expert_nodes;
    Qwen4ExpLayerBuilder lb(ctx, gf, w, *reqs[0].cache, /*verify=*/false, moe_split, has_ple, expert_nodes);

    ggml_tensor * emb_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, total_T);
    ggml_set_input(emb_all);
    ggml_tensor * ple_all = has_ple ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ple_row_size, total_T) : nullptr;
    if (ple_all) ggml_set_input(ple_all);

    for (PackedGroup & G : groups) {
        G.emb = ggml_view_2d(ctx, emb_all, w.n_embd, G.T, emb_all->nb[1], (size_t) G.t0 * emb_all->nb[1]);
        if (ple_all) {
            G.ple = ggml_view_2d(ctx, ple_all, ple_row_size, G.T, ple_all->nb[1], (size_t) G.t0 * ple_all->nb[1]);
        }
        G.res_hc = repeat_dim1(ctx, ggml_reshape_3d(ctx, G.emb, w.n_embd, 1, G.T), w.n_hc);
        for (int idx : G.seg_indices) {
            PackedSeg & seg = segs[(size_t) idx];
            seg.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * seg.T);
            ggml_set_input(seg.positions);
            if (seg.cache->kvflash) {
                seg.kv_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seg.T);
                ggml_set_input(seg.kv_row);
            }
            if (seg.qsa == QSA_DENSE) {
                seg.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, seg.graph_kv_len, seg.T);
                ggml_set_input(seg.mask);
            }
            if (seg.pool_prompt_active && seg.qsa != QSA_DENSE) {
                seg.pool_in.chunk_tokens = seg.cache->kvflash->chunk_tokens();
                seg.pool_in.chunk_rows = ggml_new_tensor_1d(
                    ctx, GGML_TYPE_I32, (seg.cache->max_ctx + seg.pool_in.chunk_tokens - 1) / seg.pool_in.chunk_tokens);
                seg.pool_in.hide = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, seg.cache->max_ctx / ratio);
                ggml_set_input(seg.pool_in.chunk_rows);
                ggml_set_input(seg.pool_in.hide);
            }
        }
    }

    auto slice_2d = [&](ggml_tensor * x, int64_t r0, int64_t n) -> ggml_tensor * {
        return x ? ggml_view_2d(ctx, x, x->ne[0], n, x->nb[1], (size_t) r0 * x->nb[1]) : nullptr;
    };

    auto stage_r = [&](PackedGroup & G, int il) {
        const Qwen4ExpLayer & L = w.layers[il];
        if (L.is_ple && has_ple) {
            const int pi = lb.ple_idx[il];
            ggml_tensor * key_all = mm(ctx, w.lora.get(), L.ple_key, G.ple);
            ggml_tensor * val_all = mm(ctx, w.lora.get(), L.ple_value, G.ple);
            ggml_tensor * rows = nullptr;
            for (int idx : G.seg_indices) {
                const PackedSeg & seg = segs[(size_t) idx];
                ggml_tensor * hidden_j = ggml_view_3d(
                    ctx, G.res_hc, w.n_embd, w.n_hc, seg.T,
                    G.res_hc->nb[1], G.res_hc->nb[2], (size_t) seg.r0 * G.res_hc->nb[2]);
                ggml_tensor * out_j = build_ple_projected(
                    ctx, gf, hidden_j, slice_2d(key_all, seg.r0, seg.T), slice_2d(val_all, seg.r0, seg.T),
                    L, w, seg.cache->ple_conv_state[(size_t) pi]);
                rows = rows ? ggml_concat(ctx, rows, out_j, 2) : out_j;
            }
            G.res_hc = rows;
            G.xn_next = nullptr;
        }

        ggml_tensor * cur = lb.attn_input(il, G.res_hc, G.xn_next, G.inject);

        if (L.is_full_attention) {
            const int fi = lb.full_idx[il];
            const bool remote = segs[(size_t) G.seg_indices[0]].cache->remote(fi);
            if (remote && G.inject) ggml_build_forward_expand(gf, G.inject);
            cur = lb.on_remote(remote, [&] {
                ggml_tensor * qfull  = mm(ctx, w.lora.get(), L.wq, cur);
                ggml_tensor * k_proj = mm(ctx, w.lora.get(), L.wk, cur);
                ggml_tensor * v_proj = mm(ctx, w.lora.get(), L.wv, cur);
                bool any_indexer = false;
                for (int idx : G.seg_indices) {
                    if (segs[(size_t) idx].need_indexer) { any_indexer = true; break; }
                }
                ggml_tensor * kraw_all = any_indexer ? mm(ctx, w.lora.get(), L.indexer_k_proj, cur) : nullptr;
                ggml_tensor * rows = nullptr;
                for (int idx : G.seg_indices) {
                    const PackedSeg & seg = segs[(size_t) idx];
                    ggml_tensor * recall_q_view = nullptr;
                    if (seg.recall_capture && fi < (int) seg.cache->recall_q.size() && seg.cache->recall_q[(size_t) fi]) {
                        ggml_tensor * rq = seg.cache->recall_q[(size_t) fi];
                        recall_q_view = ggml_view_3d(
                            ctx, rq, rq->ne[0], rq->ne[1], rq->ne[2] - seg.cache->recall_q_n,
                            rq->nb[1], rq->nb[2], (size_t) seg.cache->recall_q_n * rq->nb[2]);
                    }
                    ggml_tensor * a = build_full_attn_segment(
                        ctx, gf,
                        slice_2d(cur, seg.r0, seg.T),
                        slice_2d(qfull, seg.r0, seg.T),
                        slice_2d(k_proj, seg.r0, seg.T),
                        slice_2d(v_proj, seg.r0, seg.T),
                        seg.need_indexer ? slice_2d(kraw_all, seg.r0, seg.T) : nullptr,
                        L, w,
                        seg.cache->attn_k[(size_t) fi], seg.cache->attn_v[(size_t) fi],
                        seg.cache->indexer_k[(size_t) fi],
                        seg.need_indexer ? seg.cache->indexer_raw[(size_t) fi] : nullptr,
                        seg.positions, seg.mask, seg.kv_row,
                        seg.graph_kv_len, seg.pos0,
                        il < (int) w.compress_ratios.size() ? w.compress_ratios[(size_t) il] : 0,
                        seg.cache->indexer_blocks, seg.qsa,
                        seg.cache->kvflash != nullptr,
                        recall_q_view,
                        seg.pool_prompt_active && seg.qsa != QSA_DENSE ? &seg.pool_in : nullptr);
                    rows = rows ? ggml_concat(ctx, rows, a, 1) : a;
                }
                return mm(ctx, w.lora.get(), L.wo, rows);
            });
        } else {
            const int li = lb.lin_idx[il];
            const Qwen4ExpLinearProj p = linear_attn_proj(ctx, gf, cur, L, w.lora.get(), /*step_rows=*/false);
            ggml_tensor * rows = nullptr;
            for (int idx : G.seg_indices) {
                const PackedSeg & seg = segs[(size_t) idx];
                ggml_tensor * row = linear_attn_rows(
                    ctx, gf, linear_attn_proj_rows(ctx, p, seg.r0, seg.T), L, w,
                    seg.cache->ssm_state[(size_t) li], seg.cache->conv_state[(size_t) li],
                    nullptr, nullptr, nullptr, /*project=*/false);
                rows = rows ? ggml_concat(ctx, rows, row, 1) : row;
            }
            cur = mm(ctx, w.lora.get(), L.ssm_out, rows);
        }

        G.layer_T = G.T;
        if (il == w.n_layer - 1) {
            if (!G.has_mtp && !G.has_logits) {
                // Non-final intermediate chunks without MTP: only attention cache writes are needed.
                ggml_build_forward_expand(gf, cur);
                G.done = true;
                return;
            }
            if (!G.has_mtp) {
                // Keep only the final token of each segment that needs logits for layer 47's FFN.
                ggml_tensor * sel_cur = nullptr;
                ggml_tensor * sel_inj = nullptr;
                ggml_tensor * sel_res = nullptr;
                int row_idx = 0;
                for (int idx : G.seg_indices) {
                    PackedSeg & seg = segs[(size_t) idx];
                    if (!seg.need_logits) continue;
                    const int64_t last = seg.r0 + seg.T - 1;
                    ggml_tensor * c1 = ggml_view_2d(ctx, cur, w.n_embd, 1, cur->nb[1], (size_t) last * cur->nb[1]);
                    ggml_tensor * i1 = ggml_view_2d(ctx, G.inject, G.inject->ne[0], 1, G.inject->nb[1],
                                                    (size_t) last * G.inject->nb[1]);
                    ggml_tensor * r1 = ggml_view_3d(ctx, G.res_hc, w.n_embd, w.n_hc, 1,
                                                    G.res_hc->nb[1], G.res_hc->nb[2], (size_t) last * G.res_hc->nb[2]);
                    sel_cur = sel_cur ? ggml_concat(ctx, sel_cur, c1, 1) : c1;
                    sel_inj = sel_inj ? ggml_concat(ctx, sel_inj, i1, 1) : i1;
                    sel_res = sel_res ? ggml_concat(ctx, sel_res, r1, 2) : r1;
                    seg.out_row = row_idx++;
                }
                cur = sel_cur;
                G.inject = sel_inj;
                G.res_hc = sel_res;
                G.layer_T = row_idx;
            } else {
                for (int idx : G.seg_indices) {
                    PackedSeg & seg = segs[(size_t) idx];
                    if (seg.need_logits) seg.out_row = (int) (seg.r0 + seg.T - 1);
                }
            }
        }

        if (!moe_split || !qwen4exp_split_layer(L, w)) {
            G.res_hc = lb.ffn_half(il, cur, G.inject, G.res_hc, G.layer_T, G.xn_next);
            return;
        }
        cur = lb.ffn_input(il, cur, G.inject, G.res_hc, G.layer_T);
        G.route = build_moe_route(ctx, cur, L, w, nullptr, G.layer_T == 1);
        for (ggml_tensor * t : { G.route.xin, G.route.sel, G.route.wsel, G.route.shared, G.inject, G.res_hc }) {
            ggml_build_forward_expand(gf, t);
        }
    };

    auto stage_s = [&](PackedGroup & G, int il) {
        if (G.done || !G.route.sel) return;
        G.routed = build_moe_routed(ctx, G.route, w.layers[il], w, expert_nodes);
        ggml_build_forward_expand(gf, G.routed);
    };

    auto stage_c = [&](PackedGroup & G, int il) {
        if (G.done || !G.route.sel) return;
        G.res_hc = lb.ffn_output(il, moe_join(ctx, G.routed, G.route.shared), G.inject, G.res_hc, G.layer_T, G.xn_next);
        G.route = {};
        if (G.xn_next) ggml_build_forward_expand(gf, G.xn_next);
        ggml_build_forward_expand(gf, G.res_hc);
    };

    if (n_groups > 1) {
        interleave_layers(w.n_layer, groups, stage_r, stage_s, stage_c);
    } else {
        for (int il = 0; il < w.n_layer; ++il) {
            stage_r(groups[0], il);
            stage_s(groups[0], il);
            stage_c(groups[0], il);
        }
    }

    // Collect last-token HC residuals in original request order for segments needing logits.
    std::vector<int> logit_req_indices;
    ggml_tensor * logit_hc = nullptr;
    for (int s = 0; s < n_reqs; ++s) {
        const PackedSeg & seg = segs[(size_t) s];
        if (!seg.need_logits) continue;
        const PackedGroup & G = groups[(size_t) seg.group];
        GGML_ASSERT(seg.out_row >= 0 && seg.out_row < G.res_hc->ne[2]);
        ggml_tensor * row_hc = ggml_view_3d(
            ctx, G.res_hc, w.n_embd, w.n_hc, 1,
            G.res_hc->nb[1], G.res_hc->nb[2], (size_t) seg.out_row * G.res_hc->nb[2]);
        logit_hc = logit_hc ? ggml_concat(ctx, logit_hc, row_hc, 2) : row_hc;
        logit_req_indices.push_back(s);
    }

    ggml_tensor * logits = nullptr;
    if (logit_hc) {
        ggml_tensor * final = lb.output_mix(logit_hc, nullptr);
        logits = build_lm_head(ctx, gf, w, final, moe_split ? &expert_nodes : nullptr);
        ggml_set_output(logits);
        ggml_set_name(logits, "logits");
        ggml_build_forward_expand(gf, logits);
    }

    // Append inline MTP prompt catch-up for any segment with mtp_prefill enabled.
    for (int s = 0; s < n_reqs; ++s) {
        PackedSeg & seg = segs[(size_t) s];
        if (!seg.mtp_prefill) continue;
        const PackedGroup & G = groups[(size_t) seg.group];
        ggml_tensor * seg_hidden = ggml_view_3d(
            ctx, G.res_hc, w.n_embd, w.n_hc, seg.T,
            G.res_hc->nb[1], G.res_hc->nb[2], (size_t) seg.r0 * G.res_hc->nb[2]);
        ggml_tensor * seg_emb = ggml_view_2d(
            ctx, G.emb, w.n_embd, seg.T, G.emb->nb[1], (size_t) seg.r0 * G.emb->nb[1]);
        seg.mtp_positions = build_mtp_prefill(ctx, gf, w, *seg.cache, seg_hidden, seg_emb, seg.pos0, seg.T);
        // build_mtp_prefill mutates seg_hidden in place to the final-row [hd, 1] view.
        seg.mtp_last_hidden = seg_hidden;
        if (out_hidden) {
            for (ggml_tensor * t = seg_hidden; t; t = t->view_src) ggml_set_output(t);
            ggml_build_forward_expand(gf, seg_hidden);
        }
    }

    ggml_gallocr_t galloc = nullptr;
    ggml_backend_sched_t split_sched = nullptr;
    if (!allocate_graph(backend, w, *reqs[0].cache, /*pool=*/nullptr, /*verify=*/false, split,
                        gf, expert_nodes, total_T, max_kv_len, split_sched, galloc)) {
        ggml_free(ctx);
        return false;
    }

    // Pack and upload embeddings + PLE in group order (matching emb_all / ple_all layout).
    {
        std::vector<float> emb_buf((size_t) w.n_embd * (size_t) total_T);
        std::vector<float> ple_buf(has_ple ? (size_t) ple_row_size * (size_t) total_T : 0);
        for (const PackedGroup & G : groups) {
            for (int idx : G.seg_indices) {
                const PackedSeg & seg = segs[(size_t) idx];
                const Qwen4ExpInputs & in = *in_ptrs[(size_t) idx];
                const size_t t_off = (size_t) (G.t0 + seg.r0);
                std::memcpy(emb_buf.data() + t_off * (size_t) w.n_embd,
                            in.emb.data(), in.emb.size() * sizeof(float));
                if (has_ple) {
                    std::memcpy(ple_buf.data() + t_off * (size_t) ple_row_size,
                                in.ple.data(), in.ple.size() * sizeof(float));
                }
            }
        }
        ggml_backend_tensor_set(emb_all, emb_buf.data(), 0, emb_buf.size() * sizeof(float));
        if (ple_all) ggml_backend_tensor_set(ple_all, ple_buf.data(), 0, ple_buf.size() * sizeof(float));
    }

    // Upload per-segment positions, KV rows, causal masks, KVFlash pool metadata, and MTP positions.
    std::vector<int32_t> pos_buf;
    std::vector<int32_t> kv_row_buf;
    std::vector<ggml_fp16_t> mask_buf;
    for (int s = 0; s < n_reqs; ++s) {
        const PackedSeg & seg = segs[(size_t) s];
        pos_buf.assign((size_t) 4 * (size_t) seg.T, 0);
        for (int64_t i = 0; i < seg.T; ++i) {
            const int32_t p = (int32_t) (seg.pos0 + i);
            pos_buf[(size_t) (0 * seg.T + i)] = p;
            pos_buf[(size_t) (1 * seg.T + i)] = p;
            pos_buf[(size_t) (2 * seg.T + i)] = p;
        }
        ggml_backend_tensor_set(seg.positions, pos_buf.data(), 0, pos_buf.size() * sizeof(int32_t));

        if (seg.kv_row) {
            kv_row_buf.resize((size_t) seg.T);
            for (int64_t i = 0; i < seg.T; ++i) kv_row_buf[(size_t) i] = qwen4exp_kv_row(*seg.cache, seg.pos0 + i);
            ggml_backend_tensor_set(seg.kv_row, kv_row_buf.data(), 0, kv_row_buf.size() * sizeof(int32_t));
        }
        if (seg.mask) {
            mask_buf.resize((size_t) seg.graph_kv_len * (size_t) seg.T);
            for (int64_t row = 0; row < seg.T; ++row) {
                qwen4exp_causal_mask(*seg.cache, mask_buf.data() + row * seg.graph_kv_len,
                                     seg.graph_kv_len, seg.pos0 + row);
            }
            ggml_backend_tensor_set(seg.mask, mask_buf.data(), 0, mask_buf.size() * sizeof(ggml_fp16_t));
        }
        if (seg.pool_prompt_active && seg.qsa != QSA_DENSE) {
            upload_pool_prompt(*seg.cache, seg.pool_in);
        }
        if (seg.mtp_positions) {
            upload_mtp_positions(*seg.cache, seg.mtp_positions, seg.pos0, seg.T);
        }
    }

    ggml_status status;
    {
        // Packed prefill always allocates a one-shot arena (pool=nullptr) and
        // frees it right after compute, so never capture a HIP/CUDA graph.
        ScopedCudaGraphOverrides invariant(/*disable_graphs=*/true, 0, false, 0,
                                           /*mmvq_batch_invariant=*/false);
        if (split && w.hot) w.hot->tick(backend, w, (int) total_T);
        if (out_mutated) *out_mutated = true;
        for (int s = 0; s < n_reqs; ++s) {
            const PackedSeg & seg = segs[(size_t) s];
            if ((int) seg.kv_len > seg.cache->kv_dirty_rows) seg.cache->kv_dirty_rows = (int) seg.kv_len;
            if (qsa_ratio(w) > 0) {
                const int max_blk = (int) (seg.kv_len / ratio);
                if (max_blk > seg.cache->indexer_dirty_blocks) seg.cache->indexer_dirty_blocks = max_blk;
            }
        }
        status = split ? ggml_backend_sched_graph_compute(split_sched, gf)
                       : ggml_backend_graph_compute(backend, gf);
    }

    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[qwen4exp] packed prefill graph compute failed (n_reqs=%d total_T=%lld)\n",
                     n_reqs, (long long) total_T);
        if (galloc) ggml_gallocr_free(galloc);
        ggml_free(ctx);
        return false;
    }

    if (split && total_T > kSplitShortRows) ggml_backend_cuda_trim_pool(backend);

    // Commit per-cache state after successful compute.
    for (int s = 0; s < n_reqs; ++s) {
        const PackedSeg & seg = segs[(size_t) s];
        seg.cache->ple_prev = in_ptrs[(size_t) s]->ple_prev;
        seg.cache->cur_pos = (int) seg.kv_len;
        if (seg.cache->cur_pos > seg.cache->kv_dirty_rows) seg.cache->kv_dirty_rows = seg.cache->cur_pos;
        if (seg.mtp_prefill) seg.cache->mtp_prev_pos = (int) (seg.pos0 + seg.T - 1);
        if (seg.qsa != QSA_DENSE && seg.kv_len / ratio > w.indexer_top_k / ratio) {
            seg.cache->indexer_blocks = (int) (seg.kv_len / ratio);
        }
        if (seg.cache->indexer_blocks > seg.cache->indexer_dirty_blocks) {
            seg.cache->indexer_dirty_blocks = seg.cache->indexer_blocks;
        }
    }

    out_logits.assign((size_t) n_reqs, {});
    if (logits && !logit_req_indices.empty()) {
        const size_t n_vocab = (size_t) w.n_vocab;
        std::vector<float> flat(n_vocab * logit_req_indices.size());
        ggml_backend_tensor_get(logits, flat.data(), 0, flat.size() * sizeof(float));
        for (size_t k = 0; k < logit_req_indices.size(); ++k) {
            const int req_idx = logit_req_indices[k];
            out_logits[(size_t) req_idx].assign(
                flat.begin() + (std::ptrdiff_t) (k * n_vocab),
                flat.begin() + (std::ptrdiff_t) ((k + 1) * n_vocab));
        }
    }

    if (out_hidden) {
        out_hidden->assign((size_t) n_reqs, {});
        for (int s = 0; s < n_reqs; ++s) {
            const PackedSeg & seg = segs[(size_t) s];
            if (!seg.mtp_last_hidden) continue;
            auto & dst = (*out_hidden)[(size_t) s];
            dst.resize((size_t) ggml_nelements(seg.mtp_last_hidden));
            ggml_backend_tensor_get(seg.mtp_last_hidden, dst.data(), 0, ggml_nbytes(seg.mtp_last_hidden));
        }
    }

    if (galloc) ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return true;
}

}  // namespace luce::common
