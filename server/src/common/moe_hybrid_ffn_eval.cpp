#include "moe_hybrid_ffn_eval.h"
#include "lora.h"
#include "moe_overlap.h"
#include "moe_spec_budget.h"
#include "cuda_graph_overrides.h"
#include "moe_input_ready.h"
#include "platform_env.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>

namespace luce::common {

static ggml_tensor * mixed_mmq(ggml_tensor * op, ggml_mixed_mmq_policy policy) {
    ggml_mul_mat_set_mixed_mmq(op, policy);
    return op;
}

// These single-token builders express routed projections as MUL_MAT_ID.
// Set their policy before allocation/admission, leaving the shared expert's
// ordinary matmuls on their existing dispatch policy.
static void set_routed_graph_mixed_mmq_policy(ggml_cgraph * graph, ggml_mixed_mmq_policy policy) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * op = ggml_graph_node(graph, i);
        if (op->op == GGML_OP_MUL_MAT_ID) {
            ggml_mul_mat_set_mixed_mmq(op, policy);
        }
    }
}

// NVFP4 scale2: if weight has a per-tensor scale, multiply the matmul result
// by that scale. No-op when scale==1.0f (non-NVFP4 models).
inline ggml_tensor * apply_scale2(ggml_context * ctx, ggml_tensor * mm_result, float scale) {
    if (scale == 1.0f) return mm_result;
    return ggml_scale(ctx, mm_result, scale);
}

inline ggml_tensor * swiglu_maybe_clamped(ggml_context * ctx,
                                          ggml_tensor * gate,
                                          ggml_tensor * up,
                                          float clamp) {
    if (clamp > 1.0e-6f) {
        // DeepSeek V4 clamps only the upper side of the gate, and both sides
        // of up. One launch: SWIGLU_DS4 applies exactly these two clamps
        // before silu(gate) * up (the same fminf/fmaxf bounds and the same
        // silu expression as clamp + clamp + swiglu, which cost three).
        return ggml_swiglu_ds4_split(ctx, gate, up, clamp);
    }
    return ggml_swiglu_split(ctx, gate, up);
}

using HybridClock = std::chrono::steady_clock;

// Common execution policy uses model-neutral names. Keep the original DS4
// variables as compatibility aliases so existing Lucebox profiles remain
// reproducible while new model adapters do not inherit DS4 naming.
static const char * moe_policy_env(const char * name, const char * legacy_name) {
    const char * raw = std::getenv(name);
    if (raw && *raw) return raw;
    return legacy_name ? std::getenv(legacy_name) : nullptr;
}

static bool heterogeneous_prefill_eager_enabled(
        bool persistent_owner_alloc = false) {
    const char * raw = moe_policy_env(
        "LUCE_MOE_HYBRID_PREFILL_EAGER", "LUCE_DS4_HYBRID_PREFILL_EAGER");
    if (!raw || !*raw) return persistent_owner_alloc;
    return std::strcmp(raw, "0") != 0;
}

static bool heterogeneous_prefill_trace_enabled() {
    const char * raw = moe_policy_env(
        "LUCE_MOE_PREFILL_TRACE", "LUCE_DS4_PREFILL_TRACE");
    return raw && *raw && std::strcmp(raw, "0") != 0;
}

static bool prefill_masked_cold_routes_enabled() {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_MOE_PREFILL_MASKED_COLD");
        return !raw || !*raw || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

static uint64_t elapsed_us(HybridClock::time_point start, HybridClock::time_point end) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

static bool backend_is_gpu(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (!device) return false;
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(device);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU ||
           type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static bool compact_materialized_experts_enabled() {
    static const bool enabled = [] {
        const char * raw = std::getenv("LUCE_MOE_COMPACT_MATERIALIZED");
        return raw && *raw && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

static bool moe_policy_flag(const char * name, const char * legacy_name = nullptr) {
    const char * raw = moe_policy_env(name, legacy_name);
    return raw && *raw && std::strcmp(raw, "0") != 0;
}

const MoeHybridGraphPolicy & moe_hybrid_graph_policy() {
    static const MoeHybridGraphPolicy policy = [] {
        MoeHybridGraphPolicy result;
        result.grouped_mmvq = moe_policy_flag(
            "LUCE_MOE_TP_GROUPED_MMVQ", "LUCE_DS4_TP_GROUPED_MMVQ");
        result.fused_combine = moe_policy_flag("LUCE_MOE_FUSED_COMBINE");
        result.fused_gate_up = moe_policy_flag(
            "LUCE_MOE_TP_FUSED_GATE_UP", "LUCE_DS4_TP_FUSED_GATE_UP");
        result.coarse_owner = moe_policy_flag(
            "LUCE_MOE_TP_COARSE_OWNER", "LUCE_DS4_TP_COARSE_OWNER");
        result.coarse_owner_split = moe_policy_flag(
            "LUCE_MOE_TP_COARSE_OWNER_SPLIT",
            "LUCE_DS4_TP_COARSE_OWNER_SPLIT");
        result.device_join = moe_policy_flag(
            "LUCE_MOE_TP_DEVICE_JOIN", "LUCE_DS4_TP_DEVICE_JOIN");
        result.route_prefork = moe_policy_flag(
            "LUCE_MOE_TP_ROUTE_PREFORK", "LUCE_DS4_TP_ROUTE_PREFORK");
        result.targeted_join_split = moe_policy_flag(
            "LUCE_MOE_TP_TARGETED_JOIN_SPLIT",
            "LUCE_DS4_TP_TARGETED_JOIN_SPLIT");

        const bool align_requested = moe_policy_flag(
            "LUCE_CUDA_MMVQ_MOE_ALIGN_SHARED_IDS");
        const char * kernel = std::getenv("LUCE_CUDA_MMVQ_MOE_KERNEL");
        const bool dedicated_kernel = !kernel || !*kernel ||
            std::strcmp(kernel, "0") != 0;
        result.align_shared_ids = align_requested && dedicated_kernel;
        if (align_requested && !dedicated_kernel) {
            std::fprintf(stderr,
                "[moe-hybrid] shared-ID alignment disabled because the dedicated "
                "MMVQ MoE kernel is disabled\n");
        }
        return result;
    }();
    return policy;
}

int moe_balanced_main_slots_x4(int top_k, double main_to_peer_rate) {
    if (top_k <= 0 || top_k > std::numeric_limits<int>::max() / 4 ||
        !std::isfinite(main_to_peer_rate) || main_to_peer_rate <= 0.0) {
        return 0;
    }

    const int total = 4 * top_k;
    const double peer_exact = (double) total / (main_to_peer_rate + 1.0);
    const int peer_lower = std::clamp((int) std::floor(peer_exact), 0, total);
    const int peer_upper = std::clamp((int) std::ceil(peer_exact), 0, total);
    const auto completion_time = [=](int peer) {
        return std::max((double) (total - peer) / main_to_peer_rate,
                        (double) peer);
    };
    const int peer = completion_time(peer_upper) < completion_time(peer_lower)
        ? peer_upper : peer_lower;
    return total - peer;
}

MoeHybridOwnerMapView moe_hybrid_owner_maps(
        const MoeHybridLayerStorage & storage,
        bool dynamic_route_balance) {
    return {
        dynamic_route_balance || storage.decode_hot_local_by_global.empty()
            ? &storage.hot_local_by_global
            : &storage.decode_hot_local_by_global,
        dynamic_route_balance || storage.decode_cold_local_by_global.empty()
            ? &storage.cold_local_by_global
            : &storage.decode_cold_local_by_global,
    };
}

// The serial balanced-owner assignment is qualified for the q=5 DSpark
// verifier. Wider batches retain the ordinary parallel owner remap.
constexpr int kDynamicRouteBalanceMaxTokens = 5;

static int dynamic_route_balance_main_slots_x4(
        int n_used,
        double * derived_main_to_peer_rate) {
    struct DynamicRouteBalanceConfig {
        bool enabled = false;
        bool valid = true;
        long explicit_main_slots_x4 = 0;
        double main_to_peer_rate = 0.0;
    };
    static const DynamicRouteBalanceConfig config = [] {
        DynamicRouteBalanceConfig result;
        const char * enabled = moe_policy_env(
            "LUCE_MOE_TP_DYNAMIC_ROUTE_BALANCE",
            "LUCE_DS4_TP_DYNAMIC_ROUTE_BALANCE");
        if (!enabled || !*enabled || std::strcmp(enabled, "0") == 0) {
            return result;
        }
        result.enabled = true;
        const char * raw_slots_x4 = moe_policy_env(
            "LUCE_MOE_TP_DYNAMIC_MAIN_SLOTS_X4",
            "LUCE_DS4_TP_DYNAMIC_MAIN_SLOTS_X4");
        const char * raw_slots_x2 = moe_policy_env(
            "LUCE_MOE_TP_DYNAMIC_MAIN_SLOTS_X2",
            "LUCE_DS4_TP_DYNAMIC_MAIN_SLOTS_X2");
        const char * raw_slots = moe_policy_env(
            "LUCE_MOE_TP_DYNAMIC_MAIN_SLOTS",
            "LUCE_DS4_TP_DYNAMIC_MAIN_SLOTS");
        const int explicit_count =
            (raw_slots_x4 && *raw_slots_x4 ? 1 : 0) +
            (raw_slots_x2 && *raw_slots_x2 ? 1 : 0) +
            (raw_slots && *raw_slots ? 1 : 0);
        if (explicit_count > 1) {
            result.valid = false;
            return result;
        }
        const char * raw = raw_slots;
        long scale = 4L;
        if (raw_slots_x4 && *raw_slots_x4) {
            raw = raw_slots_x4;
            scale = 1L;
        } else if (raw_slots_x2 && *raw_slots_x2) {
            raw = raw_slots_x2;
            scale = 2L;
        }
        if (raw && *raw) {
            errno = 0;
            char * end = nullptr;
            const long value = std::strtol(raw, &end, 10);
            if (errno == ERANGE || end == raw || *end != '\0' || value <= 0 ||
                value > std::numeric_limits<long>::max() / scale) {
                result.valid = false;
                return result;
            }
            result.explicit_main_slots_x4 = scale * value;
            return result;
        }

        // The legacy top-4 default assigned three routes to the main owner.
        // Express that as a 3:1 rate so the same policy scales with model top-k.
        result.main_to_peer_rate = 3.0;
        const char * raw_rate = moe_policy_env(
            "LUCE_MOE_TP_MAIN_TO_PEER_RATE",
            "LUCE_DS4_TP_MAIN_TO_PEER_RATE");
        if (raw_rate && *raw_rate) {
            errno = 0;
            char * end = nullptr;
            const double value = std::strtod(raw_rate, &end);
            if (errno == ERANGE || end == raw_rate || *end != '\0' ||
                !std::isfinite(value) || value <= 0.0) {
                result.valid = false;
                return result;
            }
            result.main_to_peer_rate = value;
        }
        return result;
    }();

    if (derived_main_to_peer_rate) {
        *derived_main_to_peer_rate = 0.0;
    }
    if (!config.enabled) return 0;
    if (n_used <= 0 || n_used > std::numeric_limits<int>::max() / 4) {
        static std::once_flag invalid_top_k_log;
        std::call_once(invalid_top_k_log, [n_used] {
            std::fprintf(stderr,
                "[moe-hybrid] dynamic route balance disabled: invalid "
                "top-k=%d\n", n_used);
        });
        return 0;
    }

    if (!config.valid) {
        static std::once_flag malformed_log;
        std::call_once(malformed_log, [] {
            std::fprintf(stderr,
                "[moe-hybrid] dynamic route balance disabled: "
                "main-slot or transfer-rate configuration is malformed or "
                "conflicting\n");
        });
        return 0;
    }

    long requested_x4 = config.explicit_main_slots_x4;
    if (requested_x4 == 0 && config.main_to_peer_rate > 0.0) {
        requested_x4 = moe_balanced_main_slots_x4(
            n_used, config.main_to_peer_rate);
        if (requested_x4 == 0) requested_x4 = -1;
        if (derived_main_to_peer_rate) {
            *derived_main_to_peer_rate = config.main_to_peer_rate;
        }
    }
    if (requested_x4 < 4 || requested_x4 > 4L * n_used) {
        static std::once_flag invalid_log;
        std::call_once(invalid_log, [n_used] {
            std::fprintf(stderr,
                "[moe-hybrid] dynamic route balance disabled: "
                "four times the main slot quota must be in [4,%ld] "
                "for top-k=%d\n",
                4L * n_used, n_used);
        });
        return 0;
    }
    return (int) requested_x4;
}

static void add_hybrid_telemetry(MoeHybridFfnTelemetry & dst,
                                 const MoeHybridFfnTelemetry & src) {
    dst.ffn_wall_us += src.ffn_wall_us;
    dst.partition_us += src.partition_us;
    dst.hot_us += src.hot_us;
    dst.cold_us += src.cold_us;
    dst.shared_us += src.shared_us;
    dst.combine_us += src.combine_us;
    dst.hot_graph_build_us += src.hot_graph_build_us;
    dst.hot_input_us += src.hot_input_us;
    dst.hot_compute_us += src.hot_compute_us;
    dst.hot_read_us += src.hot_read_us;
    dst.cold_graph_build_us += src.cold_graph_build_us;
    dst.cold_input_us += src.cold_input_us;
    dst.cold_compute_us += src.cold_compute_us;
    dst.cold_read_us += src.cold_read_us;
    dst.hot_graph_builds += src.hot_graph_builds;
    dst.hot_graph_hits += src.hot_graph_hits;
    dst.cold_graph_builds += src.cold_graph_builds;
    dst.cold_graph_hits += src.cold_graph_hits;
    dst.hot_selected += src.hot_selected;
    dst.cold_selected += src.cold_selected;
}

static int env_int_or_default(const char * name, int fallback) {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') return fallback;
    if (value < 1) return 1;
    if (value > 4096) return 4096;
    return (int)value;
}

static int moe_expert_compute_batch_max() {
    const int raw = env_int_or_default("LUCE_MOE_EXPERT_COMPUTE_BATCH_MAX", 32);
    return raw > 0 ? raw : 32;
}

enum class MoeExpertComputeIpcMode {
    Stream,
    Batched,
};

static MoeExpertComputeIpcMode parse_moe_expert_compute_ipc_mode() {
    const char * raw = std::getenv("LUCE_MOE_EXPERT_COMPUTE_IPC_MODE");
    if (!raw || !*raw ||
        std::strcmp(raw, "auto") == 0 ||
        std::strcmp(raw, "AUTO") == 0) {
        return MoeExpertComputeIpcMode::Batched;
    }
    if (std::strcmp(raw, "stream") == 0 ||
        std::strcmp(raw, "STREAM") == 0) {
        return MoeExpertComputeIpcMode::Stream;
    }
    if (std::strcmp(raw, "batched") == 0 ||
        std::strcmp(raw, "BATCHED") == 0) {
        return MoeExpertComputeIpcMode::Batched;
    }
    std::fprintf(stderr,
                 "[hybrid-ffn] ignoring unsupported "
                 "LUCE_MOE_EXPERT_COMPUTE_IPC_MODE=%s; using auto\n",
                 raw);
    return MoeExpertComputeIpcMode::Batched;
}

// Build the shared-expert FFN subgraph onto an existing ggml_context.
// Returns the output tensor (or nullptr if no shared expert is present).
static ggml_tensor * build_shared_expert_subgraph(
        ggml_context * ctx, const MoeLayerDesc & desc, ggml_tensor * inp,
        float swiglu_clamp = 0.0f) {
    if (!desc.ffn_up_shexp || !desc.ffn_gate_shexp || !desc.ffn_down_shexp)
        return nullptr;
    ggml_tensor * sh_gate = apply_scale2(ctx,
        ggml_mul_mat(ctx, desc.ffn_gate_shexp, inp), desc.ffn_gate_shexp_s);
    sh_gate = lora_apply(ctx, desc.lora, desc.ffn_gate_shexp, inp, sh_gate);
    ggml_tensor * sh_up = apply_scale2(ctx,
        ggml_mul_mat(ctx, desc.ffn_up_shexp, inp), desc.ffn_up_shexp_s);
    sh_up = lora_apply(ctx, desc.lora, desc.ffn_up_shexp, inp, sh_up);
    ggml_tensor * sh_gu = swiglu_maybe_clamped(ctx, sh_gate, sh_up, swiglu_clamp);
    ggml_tensor * shared = apply_scale2(ctx,
        ggml_mul_mat(ctx, desc.ffn_down_shexp, sh_gu), desc.ffn_down_shexp_s);
    shared = lora_apply(ctx, desc.lora, desc.ffn_down_shexp, sh_gu, shared);
    if (desc.ffn_gate_inp_shexp) {
        // The shared-expert gate is a single-row weight (M=1): out[0,n] = sum_k W[k]*inp[k,n].
        // Computing it as ggml_mul_mat routes to cublas, and on the shipped CUDA 12.0
        // cublasLt the M=1 heuristic selects a gemv/split-K reduce algorithm whose kernel
        // is ABSENT from the library once N>1 (spec-decode verify/replay batches) — for
        // BOTH F32 (cublasSgemm SSS) and F16 (cublasGemmEx HHH splitKreduce). That poisons
        // the stream and surfaces as an illegal access in the next op. Compute the gate as
        // broadcast elementwise-mul + sum_rows instead: identical math, ggml kernels only,
        // no cublas. This is what unblocks single-pass full-batch verify.
        ggml_tensor * gate_prod = ggml_mul(ctx, inp, desc.ffn_gate_inp_shexp);
        ggml_tensor * shared_gate = apply_scale2(ctx,
            ggml_sum_rows(ctx, gate_prod), desc.ffn_gate_inp_shexp_s);
        shared_gate = ggml_sigmoid(ctx, shared_gate);
        shared = ggml_mul(ctx, shared, shared_gate);
    }
    return shared;
}

static int fixed_slot_graphs_mode() {
    static const int mode = [] {
        const char * env = std::getenv("LUCE_MOE_FIXED_SLOT_GRAPHS");
        if (!env || !env[0] || std::strcmp(env, "0") == 0) return 0;
        if (std::strcmp(env, "adaptive") == 0) return 2;
        return 1;
    }();
    return mode;
}

static int fixed_slot_max() {
    static const int max_slots = [] {
        const char * env = std::getenv("LUCE_MOE_FIXED_SLOT_MAX");
        return env ? std::max(0, std::atoi(env)) : 0;
    }();
    return max_slots;
}

// Run routed expert subset on a given backend (GPU or CPU).
static bool run_routed_subset(ggml_backend_t backend,
                              ggml_tensor * gate_tensor,
                              ggml_tensor * up_tensor,
                              ggml_tensor * down_tensor,
                              ggml_tensor * gate_up_tensor,
                              float gate_scale,
                              float up_scale,
                              float down_scale,
                              float gate_up_scale,
                              int n_embd,
                              int n_ff_exp,
                              float swiglu_clamp,
                              ggml_mixed_mmq_policy mixed_mmq_policy,
                              const float * cur_host,
                              const int32_t * selected_ids,
                              const float * selected_weights,
                              int n_selected,
                              std::vector<float> & out,
                              std::string * err,
                              const LoraWeights * owner_lora = nullptr) {
    out.assign((size_t)n_embd, 0.0f);
    if (n_selected <= 0) return true;

    ggml_init_params ip{};
    ip.mem_size = 32 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        if (err) *err = "ggml_init failed";
        return false;
    }

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_set_input(inp);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_selected, 1);
    ggml_set_input(ids);
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_selected, 1);
    ggml_set_input(weights);

    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, inp, n_embd, 1, 1);
    auto validate_mm_id_tensor = [&](const char * name, ggml_tensor * t) -> bool {
        if (!t) return true;
        if (t->ne[3] != 1) {
            std::fprintf(stderr, "[hybrid-ffn] %s ptr=%p ne=[%lld,%lld,%lld,%lld]\n",
                         name, (void *)t,
                         (long long)t->ne[0], (long long)t->ne[1],
                         (long long)t->ne[2], (long long)t->ne[3]);
            if (err) {
                *err = std::string(name) + " has ne[3]=" + std::to_string((long long)t->ne[3]);
            }
            ggml_free(ctx);
            return false;
        }
        return true;
    };
    if (!validate_mm_id_tensor("gate_tensor", gate_tensor) ||
        !validate_mm_id_tensor("up_tensor", up_tensor) ||
        !validate_mm_id_tensor("down_tensor", down_tensor) ||
        !validate_mm_id_tensor("gate_up_tensor", gate_up_tensor)) {
        return false;
    }
    ggml_tensor * gu = nullptr;
    if (gate_up_tensor) {
        ggml_tensor * gate_up_e = apply_scale2(ctx,
            ggml_mul_mat_id(ctx, gate_up_tensor, cur_3d, ids), gate_up_scale);
        gate_up_e = lora_apply_id(ctx, owner_lora, gate_up_tensor, cur_3d, ids, gate_up_e);
        ggml_tensor * gate_e = ggml_view_3d(ctx, gate_up_e,
            n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
            gate_up_e->nb[1], gate_up_e->nb[2], 0);
        ggml_tensor * up_e = ggml_view_3d(ctx, gate_up_e,
            n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
            gate_up_e->nb[1], gate_up_e->nb[2],
            (size_t)n_ff_exp * ggml_element_size(gate_up_e));
        gate_e = ggml_cont(ctx, gate_e);
        up_e = ggml_cont(ctx, up_e);
        gu = swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp);
    } else {
        ggml_tensor * gate_e = apply_scale2(ctx,
            ggml_mul_mat_id(ctx, gate_tensor, cur_3d, ids), gate_scale);
        gate_e = lora_apply_id(ctx, owner_lora, gate_tensor, cur_3d, ids, gate_e);
        ggml_tensor * up_e = apply_scale2(ctx,
            ggml_mul_mat_id(ctx, up_tensor, cur_3d, ids), up_scale);
        up_e = lora_apply_id(ctx, owner_lora, up_tensor, cur_3d, ids, up_e);
        gu = swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp);
    }

    ggml_tensor * experts = apply_scale2(ctx,
        ggml_mul_mat_id(ctx, down_tensor, gu, ids), down_scale);
    experts = lora_apply_id(ctx, owner_lora, down_tensor, gu, ids, experts);
    ggml_tensor * w_view = ggml_reshape_3d(ctx, weights, 1, n_selected, 1);
    experts = ggml_mul(ctx, experts, w_view);

    ggml_tensor * routed = nullptr;
    for (int i = 0; i < n_selected; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx, experts, n_embd, 1, experts->nb[2],
                                           (size_t)i * experts->nb[1]);
        routed = (i == 0) ? slice : ggml_add(ctx, routed, slice);
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1024, false);
    ggml_set_output(routed);
    ggml_build_forward_expand(gf, routed);
    set_routed_graph_mixed_mmq_policy(gf, mixed_mmq_policy);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        if (err) *err = "ggml_gallocr_alloc_graph failed";
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(inp, cur_host, 0, sizeof(float) * (size_t)n_embd);
    ggml_backend_tensor_set(ids, selected_ids, 0, sizeof(int32_t) * (size_t)n_selected);
    ggml_backend_tensor_set(weights, selected_weights, 0, sizeof(float) * (size_t)n_selected);

    auto st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        if (err) *err = "ggml_backend_graph_compute failed";
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_get(routed, out.data(), 0, sizeof(float) * (size_t)n_embd);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return true;
}

// Fused hot routed + shared FFN in a single GPU graph compute.
static bool run_hot_and_shared_ffn_gpu(
    ggml_backend_t backend,
    ggml_tensor * gate_tensor,
    ggml_tensor * up_tensor,
    ggml_tensor * down_tensor,
    ggml_tensor * gate_up_tensor,
    float gate_scale,
    float up_scale,
    float down_scale,
    float gate_up_scale,
    const MoeLayerDesc & desc,
    int n_embd,
    int n_ff_exp,
    float swiglu_clamp,
    ggml_mixed_mmq_policy mixed_mmq_policy,
    const float * cur_host,
    const int32_t * hot_ids,
    const float * hot_weights,
    int n_hot,
    std::vector<float> & out,
    std::string * err,
    const LoraWeights * owner_lora = nullptr) {

    out.assign((size_t)n_embd, 0.0f);

    const bool has_hot = (n_hot > 0);
    const bool has_shared = (desc.ffn_up_shexp && desc.ffn_gate_shexp && desc.ffn_down_shexp);
    if (!has_hot && !has_shared) return true;

    ggml_init_params ip{};
    ip.mem_size = 48 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        if (err) *err = "ggml_init failed";
        return false;
    }

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_set_input(inp);

    ggml_tensor * routed = nullptr;
    ggml_tensor * ids_tensor = nullptr;
    ggml_tensor * weights_tensor = nullptr;

    if (has_hot) {
        ids_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_hot, 1);
        ggml_set_input(ids_tensor);
        weights_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hot, 1);
        ggml_set_input(weights_tensor);

        ggml_tensor * cur_3d = ggml_reshape_3d(ctx, inp, n_embd, 1, 1);
        ggml_tensor * gu = nullptr;
        if (gate_up_tensor) {
            ggml_tensor * gate_up_e = apply_scale2(ctx,
                ggml_mul_mat_id(ctx, gate_up_tensor, cur_3d, ids_tensor), gate_up_scale);
            gate_up_e = lora_apply_id(ctx, owner_lora, gate_up_tensor, cur_3d, ids_tensor, gate_up_e);
            ggml_tensor * gate_e = ggml_view_3d(ctx, gate_up_e,
                n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
                gate_up_e->nb[1], gate_up_e->nb[2], 0);
            ggml_tensor * up_e = ggml_view_3d(ctx, gate_up_e,
                n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
                gate_up_e->nb[1], gate_up_e->nb[2],
                (size_t)n_ff_exp * ggml_element_size(gate_up_e));
            gate_e = ggml_cont(ctx, gate_e);
            up_e = ggml_cont(ctx, up_e);
            gu = swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp);
        } else {
            ggml_tensor * gate_e = apply_scale2(ctx,
                ggml_mul_mat_id(ctx, gate_tensor, cur_3d, ids_tensor), gate_scale);
            gate_e = lora_apply_id(ctx, owner_lora, gate_tensor, cur_3d, ids_tensor, gate_e);
            ggml_tensor * up_e = apply_scale2(ctx,
                ggml_mul_mat_id(ctx, up_tensor, cur_3d, ids_tensor), up_scale);
            up_e = lora_apply_id(ctx, owner_lora, up_tensor, cur_3d, ids_tensor, up_e);
            gu = swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp);
        }

        ggml_tensor * experts = apply_scale2(ctx,
            ggml_mul_mat_id(ctx, down_tensor, gu, ids_tensor), down_scale);
        experts = lora_apply_id(ctx, owner_lora, down_tensor, gu, ids_tensor, experts);
        ggml_tensor * w_view = ggml_reshape_3d(ctx, weights_tensor, 1, n_hot, 1);
        experts = ggml_mul(ctx, experts, w_view);

        for (int i = 0; i < n_hot; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx, experts, n_embd, 1, experts->nb[2],
                                               (size_t)i * experts->nb[1]);
            routed = (i == 0) ? slice : ggml_add(ctx, routed, slice);
        }
    }

    ggml_tensor * shared = build_shared_expert_subgraph(ctx, desc, inp, swiglu_clamp);

    // Combine hot routed + shared into a single output tensor
    ggml_tensor * combined = nullptr;
    if (routed && shared) {
        combined = ggml_add(ctx, routed, shared);
    } else if (routed) {
        combined = routed;
    } else {
        combined = shared;
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    ggml_set_output(combined);
    ggml_build_forward_expand(gf, combined);
    set_routed_graph_mixed_mmq_policy(gf, mixed_mmq_policy);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        if (err) *err = "fused hot+shared gallocr failed";
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(inp, cur_host, 0, sizeof(float) * (size_t)n_embd);
    if (ids_tensor) {
        ggml_backend_tensor_set(ids_tensor, hot_ids, 0, sizeof(int32_t) * (size_t)n_hot);
    }
    if (weights_tensor) {
        ggml_backend_tensor_set(weights_tensor, hot_weights, 0, sizeof(float) * (size_t)n_hot);
    }

    auto st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        if (err) *err = "fused hot+shared compute failed";
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_get(combined, out.data(), 0, sizeof(float) * (size_t)n_embd);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return true;
}

// Build batched routed graph helper for batched prefill.
static bool build_batched_routed_graph(
    ggml_context * ctx,
    ggml_tensor * gate_tensor,
    ggml_tensor * up_tensor,
    ggml_tensor * down_tensor,
    ggml_tensor * gate_up_tensor,
    float gate_scale,
    float up_scale,
    float down_scale,
    float gate_up_scale,
    ggml_tensor * inp,
    ggml_tensor * sel,
    ggml_tensor * wts,
    int n_embd, int n_ff_exp, int n_used, int n_tokens,
    float swiglu_clamp,
    ggml_mixed_mmq_policy mixed_mmq_policy,
    ggml_tensor ** out_routed,
    bool tokenwise = false,
    std::vector<ggml_tensor *> * backend_nodes = nullptr,
    bool allow_fused_combine = false,
    bool force_fused_combine = false,
    bool defer_route_reduction = false,
    ggml_tensor * combine_valid = nullptr,
    ggml_tensor * combine_ids = nullptr,
    bool input_on_owner = false,
    bool shared_rows = false,
    const LoraWeights * owner_lora = nullptr)
{
    const auto track = [&](ggml_tensor * t) -> ggml_tensor * {
        if (backend_nodes && t) backend_nodes->push_back(t);
        return t;
    };
    // An expert projection over every token's routes. The rows of overlapping
    // owners share each routed expert's weight reads (moe_overlap.h, 3).
    const auto expert_product = [&](ggml_tensor * experts, ggml_tensor * rows) {
        return mixed_mmq(shared_rows ? moe_overlap_expert_product(ctx, experts, rows, sel)
                                     : ggml_mul_mat_id(ctx, experts, rows, sel),
                         mixed_mmq_policy);
    };
    if (tokenwise && n_tokens > 1) {
        // A token's input, routes and weights are column views: a column of a
        // dense tensor is dense, so it needs no copy of its own. An input on
        // another device is gathered on this owner in one copy first, since
        // views of it would cross one by one. Every node is the owner's: an
        // unplaced copy would follow its graph neighbour, the other owner's
        // last node when the owners overlap, and make this owner wait for it.
        const auto column = [&](ggml_tensor * m, int64_t rows, int t) {
            ggml_tensor * col = ggml_view_2d(ctx, m, rows, 1, m->nb[1], (size_t) t * m->nb[1]);
            return ggml_is_contiguous(col) ? col : track(ggml_cont(ctx, col));
        };
        ggml_tensor * inp_owner = input_on_owner ? inp : track(ggml_cont(ctx, inp));
        ggml_tensor * joined = nullptr;
        for (int t = 0; t < n_tokens; ++t) {
            ggml_tensor * inp_col = column(inp_owner, n_embd, t);
            ggml_tensor * sel_col = column(sel, n_used, t);
            ggml_tensor * wts_col = column(wts, n_used, t);
            ggml_tensor * routed_col = nullptr;
            if (!build_batched_routed_graph(
                    ctx, gate_tensor, up_tensor, down_tensor, gate_up_tensor,
                    gate_scale, up_scale, down_scale, gate_up_scale,
                    inp_col, sel_col, wts_col,
                    n_embd, n_ff_exp, n_used, 1, swiglu_clamp, mixed_mmq_policy,
                    &routed_col, false, backend_nodes,
                    allow_fused_combine, force_fused_combine,
                    defer_route_reduction,
                    nullptr, nullptr, false, false, owner_lora)) {
                return false;
            }
            // Reduced owner outputs concatenate by token columns. Canonical
            // joins retain the per-route dimension until both owners have
            // been combined, so append those token slices along dimension 2.
            const int concat_dim = defer_route_reduction ? 2 : 1;
            joined = joined ? track(ggml_concat(
                                  ctx, joined, routed_col, concat_dim))
                            : routed_col;
        }
        *out_routed = joined;
        return joined != nullptr;
    }

    ggml_tensor * cur_3d = ggml_reshape_3d(ctx, inp, n_embd, 1, n_tokens);
    ggml_tensor * gu = nullptr;
    const bool coarse_split_requested =
        !defer_route_reduction &&
        moe_hybrid_graph_policy().coarse_owner &&
        moe_hybrid_graph_policy().coarse_owner_split;
    const bool has_routed_lora = owner_lora && (
        owner_lora->has(gate_tensor) || owner_lora->has(up_tensor) ||
        owner_lora->has(down_tensor) || owner_lora->has(gate_up_tensor));
    const bool coarse_split_eligible =
        !has_routed_lora &&
        gate_tensor && up_tensor &&
        gate_tensor->type == GGML_TYPE_Q2_0_ROCMFP2 &&
        up_tensor->type == GGML_TYPE_Q2_0_ROCMFP2 &&
        down_tensor->type == GGML_TYPE_Q3_0_ROCMFPX;
    if (coarse_split_requested) {
        static bool logged_active = false;
        static bool logged_ineligible = false;
        bool & logged = coarse_split_eligible ? logged_active : logged_ineligible;
        if (!logged) {
            std::fprintf(stderr,
                "[moe-hybrid] split-owner %s gate=%s up=%s down=%s gate_up=%s tokens=%d routes=%d\n",
                coarse_split_eligible ? "active" : "ineligible",
                gate_tensor ? ggml_type_name(gate_tensor->type) : "none",
                up_tensor ? ggml_type_name(up_tensor->type) : "none",
                down_tensor ? ggml_type_name(down_tensor->type) : "none",
                gate_up_tensor ? ggml_type_name(gate_up_tensor->type) : "none",
                n_tokens, n_used);
            logged = true;
        }
    }
    if (coarse_split_requested && coarse_split_eligible) {
        *out_routed = track(ggml_ds4_moe_owner_split(
            ctx, inp, gate_tensor, up_tensor, down_tensor, sel, wts,
            n_ff_exp, swiglu_clamp,
            gate_scale, up_scale, down_scale));
        return *out_routed != nullptr;
    } else if (!defer_route_reduction &&
        !has_routed_lora &&
        moe_hybrid_graph_policy().coarse_owner &&
        gate_up_tensor &&
        gate_up_scale == 1.0f &&
        gate_up_tensor->type == GGML_TYPE_Q2_0_ROCMFP2 &&
        down_tensor->type == GGML_TYPE_Q3_0_ROCMFPX) {
        *out_routed = track(ggml_ds4_moe_owner(
            ctx, inp, gate_up_tensor, down_tensor, sel, wts,
            n_ff_exp, swiglu_clamp, down_scale));
        return *out_routed != nullptr;
    } else if (gate_up_tensor &&
        !(owner_lora && owner_lora->has(gate_up_tensor)) &&
        moe_hybrid_graph_policy().fused_gate_up &&
        gate_up_scale == 1.0f) {
        GGML_ASSERT(gate_up_tensor->ne[1] == 2 * n_ff_exp);
        ggml_tensor * gate_w = ggml_view_3d(
            ctx, gate_up_tensor,
            gate_up_tensor->ne[0], n_ff_exp, gate_up_tensor->ne[2],
            gate_up_tensor->nb[1], gate_up_tensor->nb[2], 0);
        ggml_tensor * up_w = ggml_view_3d(
            ctx, gate_up_tensor,
            gate_up_tensor->ne[0], n_ff_exp, gate_up_tensor->ne[2],
            gate_up_tensor->nb[1], gate_up_tensor->nb[2],
            (size_t) n_ff_exp * gate_up_tensor->nb[1]);
        ggml_tensor * gate_e = track(
            expert_product(gate_w, cur_3d));
        ggml_tensor * up_e = track(
            expert_product(up_w, cur_3d));
        gu = track(swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp));
    } else if (gate_up_tensor) {
        ggml_tensor * gate_up_e = track(apply_scale2(ctx,
            expert_product(gate_up_tensor, cur_3d), gate_up_scale));
        gate_up_e = lora_apply_id(ctx, owner_lora, gate_up_tensor, cur_3d, sel, gate_up_e, backend_nodes);
        ggml_tensor * gate_e = ggml_view_3d(ctx, gate_up_e,
            n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
            gate_up_e->nb[1], gate_up_e->nb[2], 0);
        ggml_tensor * up_e = ggml_view_3d(ctx, gate_up_e,
            n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
            gate_up_e->nb[1], gate_up_e->nb[2],
            (size_t)n_ff_exp * ggml_element_size(gate_up_e));
        gate_e = track(ggml_cont(ctx, gate_e));
        up_e = track(ggml_cont(ctx, up_e));
        gu = track(swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp));
    } else {
        ggml_tensor * gate_e = track(apply_scale2(ctx,
            expert_product(gate_tensor, cur_3d), gate_scale));
        gate_e = lora_apply_id(ctx, owner_lora, gate_tensor, cur_3d, sel, gate_e, backend_nodes);
        ggml_tensor * up_e = track(apply_scale2(ctx,
            expert_product(up_tensor, cur_3d), up_scale));
        up_e = lora_apply_id(ctx, owner_lora, up_tensor, cur_3d, sel, up_e, backend_nodes);
        gu = track(swiglu_maybe_clamped(ctx, gate_e, up_e, swiglu_clamp));
    }

    ggml_tensor * experts = track(apply_scale2(ctx,
        expert_product(down_tensor, gu), down_scale));
    experts = lora_apply_id(ctx, owner_lora, down_tensor, gu, sel, experts, backend_nodes);

    // The owner's route mask, weights and route sum in one launch (wts are the
    // unmasked router weights then; see build_moe_owner_remap).
    if (combine_valid && combine_ids) {
        GGML_ASSERT(!defer_route_reduction && !tokenwise);
        *out_routed = track(ggml_moe_combine_masked(ctx, experts, wts, combine_valid, combine_ids));
        return *out_routed != nullptr;
    }

    // Weight and sum over experts: [n_embd, n_used, n_tokens] * [1, n_used, n_tokens]
    if (!defer_route_reduction && allow_fused_combine &&
        (force_fused_combine || moe_hybrid_graph_policy().fused_combine)) {
        *out_routed = track(ggml_laguna_moe_combine(ctx, experts, wts));
        return *out_routed != nullptr;
    }

    ggml_tensor * w_view = ggml_reshape_3d(ctx, wts, 1, n_used, n_tokens);
    experts = track(ggml_mul(ctx, experts, w_view));

    if (defer_route_reduction) {
        *out_routed = experts;
        return true;
    }

    // repeat_back uses this tensor for shape only, but the scheduler still
    // treats it as a leaf. Keep it on the branch backend; otherwise every MoE
    // branch acquires a tiny CPU split solely for an uninitialized shape leaf.
    ggml_tensor * sum_shape = track(
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens));
    ggml_tensor * moe_sum = track(ggml_repeat_back(ctx, experts, sum_shape));
    *out_routed = track(ggml_reshape_2d(ctx, moe_sum, n_embd, n_tokens));
    return true;
}

// One routed-expert owner. The established hot/cold storage names describe
// primary and secondary ownership respectively; this view keeps the graph
// construction logic independent of whether the secondary owner is a CPU,
// another same-runtime GPU, or a dynamically loaded peer runtime.
struct MoeOwnerGraphSpec {
    const std::vector<int32_t> * local_by_global = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * up = nullptr;
    ggml_tensor * down = nullptr;
    ggml_tensor * gate_up = nullptr;
    ggml_tensor ** local_lut = nullptr;
    ggml_tensor ** valid_lut = nullptr;
    std::vector<ggml_tensor *> * remap_nodes = nullptr;
    std::vector<ggml_tensor *> * branch_nodes = nullptr;
    ggml_tensor * local_ids = nullptr;
    ggml_tensor * masked_weights = nullptr;
    // Set when the route mask is applied inside the owner's combine
    // (ggml_moe_combine_masked): masked_weights are then the router weights.
    ggml_tensor * combine_valid = nullptr;
    ggml_tensor * combine_ids = nullptr;
    ggml_tensor * output = nullptr;
    const LoraWeights * lora = nullptr;

    bool available() const {
        return (gate_up || (gate && up)) && down;
    }
};

static bool build_moe_owner_remap(
        ggml_context * ctx,
        const MoeHybridConfig & cfg,
        ggml_tensor * global_ids,
        ggml_tensor * router_weights,
        int n_tokens,
        int dynamic_main_slots_x4,
        bool main_owner,
        MoeOwnerGraphSpec & owner,
        bool mask_in_combine = false) {
    if (!owner.local_by_global ||
        (int) owner.local_by_global->size() != cfg.n_expert ||
        !owner.local_lut || !owner.valid_lut) {
        return false;
    }
    const auto track = [&owner](ggml_tensor * tensor) {
        if (tensor && owner.remap_nodes) {
            owner.remap_nodes->push_back(tensor);
        }
        return tensor;
    };
    if (!*owner.local_lut) {
        *owner.local_lut = ggml_new_tensor_4d(
            ctx, GGML_TYPE_I32, 1, cfg.n_expert, n_tokens, 1);
        ggml_set_input(*owner.local_lut);
        // These inputs are consumed late in a whole-model graph. Preserve
        // their allocation from graph start so activation scratch cannot
        // reuse the small buffer before its layer executes.
        ggml_set_output(*owner.local_lut);
    }
    if (!*owner.valid_lut) {
        *owner.valid_lut = ggml_new_tensor_4d(
            ctx, GGML_TYPE_F32, 1, cfg.n_expert, n_tokens, 1);
        ggml_set_input(*owner.valid_lut);
        ggml_set_output(*owner.valid_lut);
    }

    if (dynamic_main_slots_x4 > 0) {
        // The secondary owner must hold every expert because it receives the
        // exact complement of the capped primary routes.
        if (!main_owner && std::any_of(
                owner.local_by_global->begin(), owner.local_by_global->end(),
                [](int32_t local) { return local < 0; })) {
            return false;
        }
        owner.local_ids = track(ggml_ds4_moe_balanced_owner_ids(
            ctx, global_ids, router_weights,
            *owner.local_lut, *owner.valid_lut,
            dynamic_main_slots_x4, main_owner));
        // Negative owner IDs suppress non-owned routes exactly in the
        // dedicated MMVQ kernels, so the canonical route weights can be reused.
        owner.masked_weights = router_weights;
        return owner.local_ids != nullptr;
    }

    // Store immutable q-replicated lookup rows as graph inputs instead of
    // running owner-local REPEAT kernels in every layer and verifier step.
    ggml_tensor * mapped = track(ggml_get_rows(
        ctx, *owner.local_lut, global_ids));
    mapped = track(ggml_reshape_2d(
        ctx, mapped, cfg.n_expert_used, n_tokens));
    // The gathered ids are already dense: a copy would be one more launch.
    owner.local_ids = ggml_is_contiguous(mapped) ? mapped : track(ggml_cont(ctx, mapped));
    if (mask_in_combine) {
        owner.masked_weights = router_weights;
        owner.combine_valid = *owner.valid_lut;
        owner.combine_ids = global_ids;
        return true;
    }
    ggml_tensor * valid = track(ggml_get_rows(
        ctx, *owner.valid_lut, global_ids));
    valid = track(ggml_reshape_2d(
        ctx, valid, cfg.n_expert_used, n_tokens));
    owner.masked_weights = track(ggml_mul(ctx, router_weights, valid));
    return true;
}

static bool prepare_moe_owner_branch(
        ggml_context * ctx,
        const MoeHybridConfig & cfg,
        ggml_tensor * global_ids,
        ggml_tensor * router_weights,
        int n_tokens,
        int dynamic_main_slots_x4,
        bool main_owner,
        MoeOwnerGraphSpec & owner,
        bool mask_in_combine = false) {
    return !owner.available() || build_moe_owner_remap(
        ctx, cfg, global_ids, router_weights, n_tokens,
        dynamic_main_slots_x4, main_owner, owner, mask_in_combine);
}

// Whether build_moe_owner_branch runs this owner token by token.
static bool moe_owner_branch_tokenwise(const MoeOwnerGraphSpec & owner, int n_tokens) {
    const ggml_tensor * dispatch_weights = owner.gate_up ? owner.gate_up : owner.gate;
    return dispatch_weights && dispatch_weights->type == GGML_TYPE_Q2_0_ROCMFP2 &&
           !(n_tokens > 1 && moe_hybrid_graph_policy().grouped_mmvq);
}

// Whether build_batched_routed_graph hands this owner to a coarse DS4 owner
// op (which weights and sums its routes itself).
static bool moe_owner_takes_coarse_op(const MoeOwnerGraphSpec & owner, const MoeLayerDesc & desc) {
    const MoeHybridGraphPolicy & policy = moe_hybrid_graph_policy();
    if (!policy.coarse_owner || !owner.down) return false;
    if (owner.lora && (owner.lora->has(owner.gate) || owner.lora->has(owner.up) ||
                       owner.lora->has(owner.down) || owner.lora->has(owner.gate_up))) {
        return false;
    }
    const bool down_fpx = owner.down->type == GGML_TYPE_Q3_0_ROCMFPX;
    const bool split = policy.coarse_owner_split && owner.gate && owner.up &&
        owner.gate->type == GGML_TYPE_Q2_0_ROCMFP2 && owner.up->type == GGML_TYPE_Q2_0_ROCMFP2 && down_fpx;
    const bool fused = owner.gate_up && desc.ffn_gate_up_exps_s == 1.0f &&
        owner.gate_up->type == GGML_TYPE_Q2_0_ROCMFP2 && down_fpx;
    return split || fused;
}

// LUCE_MOE_Q8_HANDOFF=1: see build_moe_hybrid_ffn_graph.
static bool moe_q8_handoff_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LUCE_MOE_Q8_HANDOFF");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

static bool moe_proj_type_supports_aligned_ids(int ggml_t) {
    if (ggml_t < 0) return true;
    const ggml_type t = static_cast<ggml_type>(ggml_t);
    return t != GGML_TYPE_LUCE_LUTVQ &&
           t != GGML_TYPE_Q2_1_ROCMFP2_MIX &&
           t != GGML_TYPE_Q3_1_ROCMFP3_MIX &&
           t != GGML_TYPE_MXFP8;
}

static bool moe_owner_supports_aligned_ids(const MoeOwnerGraphSpec & owner) {
    const auto proj_type = [](const ggml_tensor * w) -> int {
        return w ? static_cast<int>(w->type) : -1;
    };
    return moe_proj_type_supports_aligned_ids(proj_type(owner.gate)) &&
           moe_proj_type_supports_aligned_ids(proj_type(owner.up)) &&
           moe_proj_type_supports_aligned_ids(proj_type(owner.gate_up)) &&
           moe_proj_type_supports_aligned_ids(proj_type(owner.down));
}

static void align_moe_owner_routes(
        ggml_context * ctx,
        int n_tokens,
        MoeOwnerGraphSpec & owner) {
    if (!owner.available() || !owner.local_ids || n_tokens <= 1 ||
        !moe_hybrid_graph_policy().align_shared_ids ||
        !moe_owner_supports_aligned_ids(owner)) {
        return;
    }
    owner.local_ids = ggml_ds4_moe_align_ids(ctx, owner.local_ids);
    if (owner.local_ids && owner.remap_nodes) {
        owner.remap_nodes->push_back(owner.local_ids);
    }
}

extern "C" bool ds4_moe_owner_allows_aligned_ids(
        int gate_type, int up_type, int gate_up_type, int down_type) {
    return moe_proj_type_supports_aligned_ids(gate_type) &&
           moe_proj_type_supports_aligned_ids(up_type) &&
           moe_proj_type_supports_aligned_ids(gate_up_type) &&
           moe_proj_type_supports_aligned_ids(down_type);
}

// shared_rows: the rows of overlapping owners with batch-invariant products
// (moe_overlap.h, 3): the one-row branch over all rows, one product per
// projection instead of one per row.
static bool build_moe_owner_branch(
        ggml_context * ctx,
        const MoeHybridConfig & cfg,
        const MoeLayerDesc & desc,
        ggml_tensor * inp,
        int n_tokens,
        bool canonical_route_join,
        bool allow_fused_combine,
        MoeOwnerGraphSpec & owner,
        bool input_on_owner = false,
        bool shared_rows = false) {
    if (!owner.available()) {
        return true;
    }
    const bool tokenwise = !shared_rows && moe_owner_branch_tokenwise(owner, n_tokens);
    return build_batched_routed_graph(
        ctx, owner.gate, owner.up, owner.down, owner.gate_up,
        desc.ffn_gate_exps_s, desc.ffn_up_exps_s,
        desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
        inp, owner.local_ids, owner.masked_weights,
        cfg.n_embd, cfg.n_ff_exp, cfg.n_expert_used, n_tokens,
        cfg.swiglu_clamp, cfg.mixed_mmq_policy, &owner.output, tokenwise,
        owner.branch_nodes, allow_fused_combine,
        /*force_fused_combine=*/false, canonical_route_join,
        owner.combine_valid, owner.combine_ids, input_on_owner, shared_rows,
        owner.lora);
}

ggml_tensor * build_moe_routed_experts(
        ggml_context * ctx,
        const MoeHybridConfig & cfg,
        const MoeLayerDesc & desc,
        ggml_tensor * gate,
        ggml_tensor * up,
        ggml_tensor * down,
        ggml_tensor * gate_up,
        ggml_tensor * inp,
        ggml_tensor * sel,
        ggml_tensor * wts,
        int n_routes,
        int n_tokens) {
    MoeOwnerGraphSpec stack;
    stack.gate = gate;
    stack.up = up;
    stack.down = down;
    stack.gate_up = gate_up;
    stack.local_ids = sel;
    stack.masked_weights = wts;
    MoeHybridConfig routes_cfg = cfg;
    routes_cfg.n_expert_used = n_routes;
    if (!stack.available() ||
        !build_moe_owner_branch(ctx, routes_cfg, desc, inp, n_tokens,
                                /*canonical_route_join=*/false,
                                /*allow_fused_combine=*/false, stack)) {
        return nullptr;
    }
    return stack.output;
}

// The main owner's read of the weights it needs next (MoeHybridGraphInputs::prefetch_next), queued after `after`
// (its last expert node) so it runs while the main owner waits for the secondary owner's sum.
static void build_moe_main_owner_prefetch(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * after,
                                          const MoeHybridGraphInputs & out) {
    if (!gf || !after || out.prefetch_bytes == 0) return;
    ggml_tensor * srcs[GGML_MAX_SRC - 1];
    int n = 0;
    size_t bytes = 0;
    for (ggml_tensor * t : out.prefetch_next) {
        if (n == GGML_MAX_SRC - 1 || bytes >= out.prefetch_bytes) break;
        if (!t || !ggml_is_contiguous(t)) continue;
        srcs[n++] = t;
        bytes += ggml_nbytes(t);
    }
    if (n > 0) ggml_build_forward_expand(gf, ggml_moe_fused_prefetch(ctx, after, srcs, n, out.prefetch_bytes));
}

static ggml_tensor * build_moe_owner_join(
        ggml_context * ctx,
        ggml_cgraph * schedule_graph,
        const MoeHybridConfig & cfg,
        const MoeLayerDesc & desc,
        ggml_tensor * inp,
        ggml_tensor * global_ids,
        ggml_tensor * router_weights,
        int n_tokens,
        bool include_shared,
        bool canonical_route_join,
        ggml_tensor * primary,
        ggml_tensor * secondary,
        MoeHybridGraphInputs & out) {
    // Canonical reduction consumes the secondary tensor below, but branch
    // scheduling still needs the original producer as an independent graph
    // root. Keep that dependency separate from the owner-level add state.
    ggml_tensor * secondary_branch = secondary;
    if (canonical_route_join) {
        ggml_tensor * routes = nullptr;
        if (primary && secondary) {
            routes = ggml_add(ctx, primary, secondary);
            out.join_nodes.push_back(routes);
        } else {
            routes = primary ? primary : secondary;
        }
        if (!routes) return nullptr;

        ggml_tensor * sum_shape = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, cfg.n_embd, 1, n_tokens);
        ggml_tensor * route_sum = ggml_repeat_back(ctx, routes, sum_shape);
        primary = ggml_reshape_2d(ctx, route_sum, cfg.n_embd, n_tokens);
        out.join_nodes.push_back(sum_shape);
        out.join_nodes.push_back(route_sum);
        out.join_nodes.push_back(primary);
        // The secondary contribution is consumed by the canonical route
        // reduction and must not be added again as an owner-level partial.
        secondary = nullptr;
    }

    ggml_tensor * shared = include_shared
        ? build_shared_expert_subgraph(ctx, desc, inp, cfg.swiglu_clamp)
        : nullptr;
    if (shared) {
        if (out.overlap_owners) {
            // The shared expert is the main owner's: place each of its nodes
            // there, so none follows a neighbour onto the secondary owner.
            std::vector<ggml_tensor *> stack{shared};
            while (!stack.empty()) {
                ggml_tensor * t = stack.back();
                stack.pop_back();
                if (!t || t == inp || t->op == GGML_OP_NONE ||
                    std::find(out.hot_nodes.begin(), out.hot_nodes.end(), t) != out.hot_nodes.end()) {
                    continue;
                }
                out.hot_nodes.push_back(t);
                for (ggml_tensor * src : t->src) stack.push_back(src);
            }
        }
        primary = primary ? ggml_add(ctx, primary, shared) : shared;
        if (out.overlap_owners) out.hot_nodes.push_back(primary);
    }

    const MoeHybridGraphPolicy & policy = moe_hybrid_graph_policy();
    if (schedule_graph && secondary_branch && policy.route_prefork) {
        // Materialize shared route IDs and weights before either owner branch.
        // This prevents a late cross-runtime dependency from synchronizing the
        // secondary stream before independent primary work can be submitted.
        out.route_prefork_nodes.push_back(global_ids);
        out.route_prefork_nodes.push_back(router_weights);
        ggml_build_forward_expand(schedule_graph, global_ids);
        ggml_build_forward_expand(schedule_graph, router_weights);
    }

    if (schedule_graph && out.stream_post) {
        // Post the streamed routes ahead of the secondary branch: the host
        // answers while that branch computes.
        ggml_build_forward_expand(schedule_graph, out.stream_post);
    }

    if (canonical_route_join) {
        if (schedule_graph && secondary_branch) {
            // Queue secondary expert work before the final graph traversal
            // reaches the primary branch and canonical route-order join.
            ggml_build_forward_expand(schedule_graph, secondary_branch);
        }
        return primary;
    }

    if (schedule_graph && secondary && policy.device_join) {
        // Submit secondary and primary work independently, then perform the
        // peer wait/copy at its exact position in the primary consumer graph.
        ggml_set_output(secondary);
        ggml_build_forward_expand(schedule_graph, secondary);
        if (primary) {
            ggml_build_forward_expand(schedule_graph, primary);
            for (ggml_tensor * t : out.wait_work) ggml_build_forward_expand(schedule_graph, t);
            build_moe_main_owner_prefetch(ctx, schedule_graph, primary, out);
        }
        if (out.external_join && primary) {
            out.main_output = primary;
            out.peer_raw = secondary;
            return primary;
        }
        ggml_tensor * secondary_ready =
            ggml_ds4_deferred_peer_copy(ctx, secondary);
        // Diagnostic host-copy paths may prefill this tensor before its split
        // launches, so reserve a stable allocation for the full graph.
        ggml_set_input(secondary_ready);
        ggml_set_output(secondary_ready);
        out.deferred_peer_copy_nodes.push_back(secondary_ready);
        out.main_output = primary;
        out.peer_output = secondary_ready;
        return primary ? ggml_add(ctx, secondary_ready, primary)
                       : secondary_ready;
    }

    if (schedule_graph && secondary && (out.overlap_owners || policy.targeted_join_split)) {
        // Overlapping owners (moe_overlap.h): the secondary owner's sum right
        // after the routes, then the main owner's experts and shared expert,
        // then the join, where the caller's scheduler ends the main owner's
        // split.
        moe_overlap_queue_expert(schedule_graph, secondary);
        if (primary) ggml_build_forward_expand(schedule_graph, primary);
        ggml_tensor * combined = primary
            ? moe_overlap_join(ctx, secondary, primary) : secondary;
        if (primary) {
            out.join_nodes.push_back(combined);
        }
        return combined;
    }

    if (schedule_graph && secondary) {
        ggml_build_forward_expand(schedule_graph, secondary);
        ggml_tensor * secondary_fence = ggml_cont(ctx, secondary);
        out.cold_nodes.push_back(secondary_fence);
        return primary ? ggml_add(ctx, primary, secondary_fence)
                       : secondary_fence;
    }

    if (secondary && primary) {
        ggml_tensor * combined = ggml_add(ctx, secondary, primary);
        out.join_nodes.push_back(combined);
        return combined;
    }
    return secondary ? secondary : primary;
}

bool build_moe_hybrid_ffn_graph(
    ggml_context *                 ctx,
    ggml_cgraph *                  schedule_graph,
    const MoeHybridConfig &        cfg,
    const MoeLayerDesc &           desc,
    const MoeHybridLayerStorage &  storage,
    ggml_tensor *                  inp,
    ggml_tensor *                  global_ids,
    ggml_tensor *                  router_weights,
    int                            n_tokens,
    MoeHybridGraphInputs &         out,
    bool                           include_shared,
    bool                           allow_fused_combine,
    MoeHybridJoinMode              join_mode,
    MoeHybridRouteBalance          route_balance,
    const MoeStreamedOwner *       streamed) {

    out.output = nullptr;
    out.main_output = nullptr;
    out.peer_output = nullptr;
    out.peer_raw = nullptr;
    out.dynamic_route_balance = false;
    if (!ctx || !inp || !global_ids || !router_weights || n_tokens <= 0 ||
        cfg.n_embd <= 0 || cfg.n_ff_exp <= 0 || cfg.n_expert <= 0 ||
        cfg.n_expert_used <= 0) {
        return false;
    }

    const bool canonical_route_join =
        join_mode == MoeHybridJoinMode::CanonicalRouteOrder;
    const int n_used = cfg.n_expert_used;
    // Both owner remaps consume the same normalized top-k route weights.
    // Expose the canonical tensor so the scheduler can keep it on the primary
    // backend rather than discovering it late through the secondary branch.
    out.router_weights = router_weights;
    double derived_main_to_peer_rate = 0.0;
    int dynamic_main_slots_x4 =
        route_balance == MoeHybridRouteBalance::Allowed
            ? dynamic_route_balance_main_slots_x4(
                  n_used, &derived_main_to_peer_rate)
            : 0;

    // Dynamic balancing routes by physical residency, not by the optional
    // phase-specific decode placement. In particular, the decode peer map may
    // intentionally omit experts assigned to the main owner, while the
    // physical peer map still contains the complete fallback copy required by
    // the dynamic complement.
    const MoeHybridOwnerMapView physical_maps =
        moe_hybrid_owner_maps(storage, true);
    const bool complete_secondary_map =
        physical_maps.peer &&
        (int) physical_maps.peer->size() == cfg.n_expert &&
        std::none_of(
            physical_maps.peer->begin(), physical_maps.peer->end(),
            [](int32_t local) { return local < 0; });
    const bool physical_primary_map_available =
        physical_maps.main &&
        (int) physical_maps.main->size() == cfg.n_expert &&
        std::any_of(
            physical_maps.main->begin(), physical_maps.main->end(),
            [](int32_t local) { return local >= 0; });
    const bool physical_primary_available = physical_primary_map_available &&
        (storage.gate_up_hot || (storage.gate_hot && storage.up_hot)) &&
        storage.down_hot;
    const bool physical_secondary_available =
        (storage.gate_up_cold || (storage.gate_cold && storage.up_cold)) &&
        storage.down_cold;
    if (dynamic_main_slots_x4 > 0 &&
        (n_tokens > kDynamicRouteBalanceMaxTokens ||
         !physical_primary_available ||
         !physical_secondary_available || !complete_secondary_map)) {
        static std::once_flag fallback_log;
        std::call_once(fallback_log, [n_tokens] {
            std::fprintf(stderr,
                "[moe-hybrid] dynamic route balance disabled for an "
                "unsupported owner map or batch size (tokens=%d)\n",
                n_tokens);
        });
        dynamic_main_slots_x4 = 0;
    }
    out.dynamic_route_balance = dynamic_main_slots_x4 > 0;

    const MoeHybridOwnerMapView owner_maps =
        moe_hybrid_owner_maps(storage, out.dynamic_route_balance);
    const bool main_has_experts = owner_maps.main && std::any_of(
        owner_maps.main->begin(), owner_maps.main->end(),
        [](int32_t local) { return local >= 0; });
    MoeOwnerGraphSpec primary_owner{
        owner_maps.main,
        main_has_experts ? storage.gate_hot : nullptr,
        main_has_experts ? storage.up_hot : nullptr,
        main_has_experts ? storage.down_hot : nullptr,
        main_has_experts ? storage.gate_up_hot : nullptr,
        &out.hot_local_lut, &out.hot_valid_lut,
        &out.hot_remap_nodes, &out.hot_nodes};
    primary_owner.lora = storage.hot_lora;
    MoeOwnerGraphSpec secondary_owner{
        owner_maps.peer,
        storage.gate_cold, storage.up_cold, storage.down_cold,
        storage.gate_up_cold,
        &out.cold_local_lut, &out.cold_valid_lut,
        &out.cold_remap_nodes, &out.cold_nodes};
    secondary_owner.lora = storage.cold_lora;

    if (dynamic_main_slots_x4 > 0) {
        static std::once_flag active_log;
        std::call_once(
            active_log,
            [dynamic_main_slots_x4, n_used, derived_main_to_peer_rate] {
                if (derived_main_to_peer_rate > 0.0) {
                    std::fprintf(stderr,
                        "[moe-hybrid] dynamic route balance active: "
                        "main_slots=%.2f top_k=%d main_to_peer_rate=%.3f\n",
                        0.25 * (double) dynamic_main_slots_x4, n_used,
                        derived_main_to_peer_rate);
                } else {
                    std::fprintf(stderr,
                        "[moe-hybrid] dynamic route balance active: "
                        "main_slots=%.2f\n",
                        0.25 * (double) dynamic_main_slots_x4);
                }
            });
    }

    // The streamed owner's slot map changes every step; its lookup rows are
    // runtime inputs, so the build-time map only sizes them.
    const std::vector<int32_t> streamed_map(
        streamed ? (size_t) cfg.n_expert : 0, -1);
    MoeOwnerGraphSpec streamed_owner{
        &streamed_map,
        streamed ? streamed->gate : nullptr,
        streamed ? streamed->up : nullptr,
        streamed ? streamed->down : nullptr,
        streamed ? streamed->gate_up : nullptr,
        &out.stream_local_lut, &out.stream_valid_lut,
        &out.cold_remap_nodes, &out.cold_nodes};
    if (streamed && (dynamic_main_slots_x4 > 0 || canonical_route_join ||
                     !streamed->channel ||
                     n_tokens > MoeStreamedMailbox::kMaxTokens)) {
        return false;
    }
    if (streamed) {
        // The routes go out to the host and the slot rows come back inside
        // the graph, so no host stop splits it.
        const MoeStreamedMailbox::Channel & ch = *streamed->channel;
        ggml_tensor * ids = ggml_is_contiguous(global_ids)
            ? global_ids : ggml_cont(ctx, global_ids);
        out.stream_post = ggml_host_mailbox_post(ctx, ids, ch.step, ch.posted, ch.ids);
        out.stream_local_lut = ggml_host_mailbox_wait(
            ctx, out.stream_post, GGML_TYPE_I32, 1, cfg.n_expert, n_tokens,
            ch.step, ch.answered, ch.lut);
        out.stream_valid_lut = ggml_host_mailbox_wait(
            ctx, out.stream_local_lut, GGML_TYPE_F32, 1, cfg.n_expert, n_tokens,
            ch.step, ch.answered, ch.valid);
        if (ids != global_ids) out.cold_remap_nodes.push_back(ids);
        out.cold_remap_nodes.push_back(out.stream_post);
        out.cold_remap_nodes.push_back(out.stream_local_lut);
        out.cold_remap_nodes.push_back(out.stream_valid_lut);
    }

    // Keep graph construction order stable: both remaps, then both optional ID
    // alignments, then both expert branches.
    // The rows of overlapping owners with batch-invariant products share their
    // expert products (moe_overlap.h, 3): each owner builds the one-row
    // branch over all rows, so each row gets the bytes it gets alone.
    const bool shared_rows = out.overlap_owners && out.batch_invariant_rows && n_tokens > 1;
    const int branch_rows = shared_rows ? 1 : n_tokens;
    // The route mask rides in the owner's combine on the GPU owners (where
    // the fused combine is allowed) when the branch reduces its own routes.
    const auto mask_in_combine = [&](const MoeOwnerGraphSpec & owner) {
        return allow_fused_combine &&
               !canonical_route_join && dynamic_main_slots_x4 == 0 &&
               (shared_rows || !moe_owner_branch_tokenwise(owner, branch_rows)) &&
               !moe_owner_takes_coarse_op(owner, desc);
    };
    if (!prepare_moe_owner_branch(
            ctx, cfg, global_ids, router_weights, n_tokens,
            dynamic_main_slots_x4, true, primary_owner, mask_in_combine(primary_owner)) ||
        !prepare_moe_owner_branch(
            ctx, cfg, global_ids, router_weights, n_tokens,
            dynamic_main_slots_x4, false, secondary_owner, mask_in_combine(secondary_owner)) ||
        !prepare_moe_owner_branch(
            ctx, cfg, global_ids, router_weights, n_tokens,
            /*dynamic_main_slots_x4=*/0, false, streamed_owner)) {
        return false;
    }
    // Shared rows keep their owners' ids as they are: the grouped products sort
    // the routes by expert themselves, and only the per-expert MoE kernel reads
    // the aligned encoding (LUCE_CUDA_MMVQ_MOE_ALIGN_SHARED_IDS).
    if (n_tokens >= 2 && out.spec_root_mask != 0 && out.spec_budget > 0) {
        if (secondary_owner.available() && secondary_owner.local_ids && secondary_owner.masked_weights) {
            ggml_tensor * bn = nullptr;
            ggml_tensor * rn = nullptr;
            if (moe_spec_budget_apply_mask(ctx, secondary_owner.local_ids, secondary_owner.masked_weights,
                                           n_tokens, out.spec_root_mask, out.spec_budget,
                                           kMoeSpecDefaultPosDecay, 0, &bn, &rn)) {
                if (bn && secondary_owner.remap_nodes) secondary_owner.remap_nodes->push_back(bn);
                if (rn && secondary_owner.remap_nodes) secondary_owner.remap_nodes->push_back(rn);
            }
        }
        if (streamed_owner.available() && streamed_owner.local_ids && streamed_owner.masked_weights) {
            ggml_tensor * bn = nullptr;
            ggml_tensor * rn = nullptr;
            if (moe_spec_budget_apply_mask(ctx, streamed_owner.local_ids, streamed_owner.masked_weights,
                                           n_tokens, out.spec_root_mask, out.spec_budget,
                                           kMoeSpecDefaultPosDecay, 0, &bn, &rn)) {
                if (bn && streamed_owner.remap_nodes) streamed_owner.remap_nodes->push_back(bn);
                if (rn && streamed_owner.remap_nodes) streamed_owner.remap_nodes->push_back(rn);
            }
        }
    }
    if (!shared_rows) {
        align_moe_owner_routes(ctx, n_tokens, primary_owner);
        align_moe_owner_routes(ctx, n_tokens, secondary_owner);
        align_moe_owner_routes(ctx, n_tokens, streamed_owner);
    }
    // LUCE_MOE_Q8_HANDOFF=1 (secondary owner on a GPU): the secondary owner gets
    // its input as the q8_1 rows its quantized matvecs read anyway, quantized
    // once on the main owner. 5,120 floats become 160 blocks of 36 bytes per
    // token, 3.6x fewer bytes across the link, and the secondary owner
    // skips its own quantization. Same kernel, same bytes: the result is unchanged.
    // Up to 8 tokens: every quantized type takes MMVQ there (decode, verify).
    ggml_tensor * inp_secondary = inp;
    auto q8_handoff_weight_ok = [](const ggml_tensor * w) {
        return w && ggml_is_quantized(w->type) &&
               w->type != GGML_TYPE_LUCE_LUTVQ &&
               w->type != GGML_TYPE_Q2_1_ROCMFP2_MIX &&
               w->type != GGML_TYPE_Q3_1_ROCMFP3_MIX &&
               w->type != GGML_TYPE_MXFP8;
    };
    // Require every projection that consumes `inp_secondary` (`gate_up`, or both
    // `gate` and `up` when split) to support Q8_1 MMVQ handoff.
    const bool secondary_q8_handoff_compat =
        secondary_owner.gate_up
            ? q8_handoff_weight_ok(secondary_owner.gate_up)
            : (q8_handoff_weight_ok(secondary_owner.gate) &&
               q8_handoff_weight_ok(secondary_owner.up));
    if (moe_q8_handoff_enabled() && schedule_graph && secondary_owner.available() &&
        secondary_q8_handoff_compat && inp->type == GGML_TYPE_F32 &&
        inp->ne[0] % 512 == 0 && inp->ne[1] == n_tokens && n_tokens <= 8) {
        ggml_tensor * src = ggml_is_contiguous(inp) ? inp : ggml_cont(ctx, inp);
        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_1, inp->ne[0], n_tokens);
        inp_secondary = ggml_cpy(ctx, src, rows);
        if (src != inp) out.hot_remap_nodes.push_back(src);
        out.hot_remap_nodes.push_back(inp_secondary);
        ggml_build_forward_expand(schedule_graph, inp_secondary);
    }
    // The layer's input is the main owner's.
    if (!build_moe_owner_branch(
            ctx, cfg, desc, inp, n_tokens, canonical_route_join,
            allow_fused_combine, primary_owner, /*input_on_owner=*/true, shared_rows) ||
        !build_moe_owner_branch(
            ctx, cfg, desc, inp_secondary, n_tokens, canonical_route_join,
            allow_fused_combine, secondary_owner, /*input_on_owner=*/false, shared_rows) ||
        !build_moe_owner_branch(
            ctx, cfg, desc, inp, n_tokens, canonical_route_join,
            allow_fused_combine, streamed_owner, /*input_on_owner=*/false, shared_rows)) {
        return false;
    }
    // Streamed routes join the secondary partial on the device that holds
    // both the secondary stack and the slots.
    ggml_tensor * secondary = secondary_owner.output;
    if (streamed_owner.output) {
        secondary = secondary
            ? ggml_add(ctx, secondary, streamed_owner.output)
            : streamed_owner.output;
        out.cold_nodes.push_back(secondary);
    }

    ggml_tensor * combined = build_moe_owner_join(
        ctx, schedule_graph, cfg, desc, inp, global_ids, router_weights,
        n_tokens, include_shared, canonical_route_join,
        primary_owner.output, secondary, out);
    if (!combined) return false;

    out.output = ggml_is_contiguous(combined) ? combined
                                               : ggml_cont(ctx, combined);
    return true;
}

// ── Public API ──────────────────────────────────────────────────────────────────

bool build_cached_hot_graph(
    CachedFfnGraph & out,
    ggml_backend_t backend,
    ggml_tensor * gate_tensor,
    ggml_tensor * up_tensor,
    ggml_tensor * down_tensor,
    ggml_tensor * gate_up_tensor,
    float gate_scale,
    float up_scale,
    float down_scale,
    float gate_up_scale,
    const MoeLayerDesc & desc,
    int n_embd,
    int n_ff_exp,
    int n_hot,
    CachedHotGraphOptions options) {

    const float swiglu_clamp = options.swiglu_clamp;
    const bool gpu_remap = options.gpu_remap;
    const int n_expert = options.n_expert;
    const LoraWeights * owner_lora = options.owner_lora;

    out.free();
    out.n_hot = n_hot;

    ggml_init_params ip{};
    ip.mem_size = 48 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.inp = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_set_input(out.inp);

    ggml_tensor * routed = nullptr;
    if (n_hot > 0) {
        out.ids = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, n_hot, 1);
        ggml_set_input(out.ids);
        out.weights = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_hot, 1);
        ggml_set_input(out.weights);
        if (gpu_remap && n_expert > 0) {
            out.global_ids = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, n_hot, 1);
            ggml_set_input(out.global_ids);
            out.raw_weights = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_hot, 1);
            ggml_set_input(out.raw_weights);
            out.hot_local_lut = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, 1, n_expert);
            ggml_set_input(out.hot_local_lut);
            out.valid_lut = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, 1, n_expert);
            ggml_set_input(out.valid_lut);
            out.residual_in = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, 1);
            ggml_set_input(out.residual_in);
            ggml_tensor * lid = ggml_get_rows(out.ctx, out.hot_local_lut, out.global_ids);
            out.ids = ggml_cont(out.ctx, ggml_reshape_2d(out.ctx, lid, n_hot, 1));
            ggml_tensor * vm = ggml_get_rows(out.ctx, out.valid_lut, out.global_ids);
            vm = ggml_reshape_2d(out.ctx, vm, n_hot, 1);
            out.weights = ggml_mul(out.ctx, out.raw_weights, vm);
        }

        ggml_tensor * cur_3d = ggml_reshape_3d(out.ctx, out.inp, n_embd, 1, 1);
        ggml_tensor * gu = nullptr;
        if (gate_up_tensor) {
            ggml_tensor * gate_up_e = apply_scale2(out.ctx,
                ggml_mul_mat_id(out.ctx, gate_up_tensor, cur_3d, out.ids), gate_up_scale);
            gate_up_e = lora_apply_id(out.ctx, owner_lora, gate_up_tensor, cur_3d, out.ids, gate_up_e);
            ggml_tensor * gate_e = ggml_view_3d(out.ctx, gate_up_e,
                n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
                gate_up_e->nb[1], gate_up_e->nb[2], 0);
            ggml_tensor * up_e = ggml_view_3d(out.ctx, gate_up_e,
                n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
                gate_up_e->nb[1], gate_up_e->nb[2],
                (size_t)n_ff_exp * ggml_element_size(gate_up_e));
            gate_e = ggml_cont(out.ctx, gate_e);
            up_e = ggml_cont(out.ctx, up_e);
            gu = swiglu_maybe_clamped(out.ctx, gate_e, up_e, swiglu_clamp);
        } else {
            ggml_tensor * gate_e = apply_scale2(out.ctx,
                ggml_mul_mat_id(out.ctx, gate_tensor, cur_3d, out.ids), gate_scale);
            gate_e = lora_apply_id(out.ctx, owner_lora, gate_tensor, cur_3d, out.ids, gate_e);
            ggml_tensor * up_e = apply_scale2(out.ctx,
                ggml_mul_mat_id(out.ctx, up_tensor, cur_3d, out.ids), up_scale);
            up_e = lora_apply_id(out.ctx, owner_lora, up_tensor, cur_3d, out.ids, up_e);
            gu = swiglu_maybe_clamped(out.ctx, gate_e, up_e, swiglu_clamp);
        }

        ggml_tensor * experts = apply_scale2(out.ctx,
            ggml_mul_mat_id(out.ctx, down_tensor, gu, out.ids), down_scale);
        experts = lora_apply_id(out.ctx, owner_lora, down_tensor, gu, out.ids, experts);
        ggml_tensor * w_view = ggml_reshape_3d(out.ctx, out.weights, 1, n_hot, 1);
        experts = ggml_mul(out.ctx, experts, w_view);

        for (int i = 0; i < n_hot; ++i) {
            ggml_tensor * slice = ggml_view_2d(out.ctx, experts, n_embd, 1, experts->nb[2],
                                               (size_t)i * experts->nb[1]);
            routed = (i == 0) ? slice : ggml_add(out.ctx, routed, slice);
        }
    }

    ggml_tensor * shared = build_shared_expert_subgraph(out.ctx, desc, out.inp, swiglu_clamp);

    if (routed && shared) {
        out.output = ggml_add(out.ctx, routed, shared);
    } else if (routed) {
        out.output = routed;
    } else {
        out.output = shared;
    }
    if (!out.output) { out.free(); return false; }
    if (gpu_remap && out.residual_in) { out.output = ggml_cont(out.ctx, ggml_add(out.ctx, out.output, out.residual_in)); }

    out.gf = ggml_new_graph_custom(out.ctx, 2048, false);
    ggml_set_output(out.output);
    ggml_build_forward_expand(out.gf, out.output);
    set_routed_graph_mixed_mmq_policy(out.gf, options.mixed_mmq_policy);
    out.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.alloc, out.gf)) {
        out.free();
        return false;
    }
    return true;
}

bool build_cached_cold_graph(
    CachedFfnGraph & out,
    ggml_backend_t cpu_backend,
    ggml_tensor * gate_tensor,
    ggml_tensor * up_tensor,
    ggml_tensor * down_tensor,
    ggml_tensor * gate_up_tensor,
    float gate_scale,
    float up_scale,
    float down_scale,
    float gate_up_scale,
    int n_embd,
    int n_ff_exp,
    int n_cold,
    float swiglu_clamp,
    ggml_mixed_mmq_policy mixed_mmq_policy,
    const LoraWeights * owner_lora) {

    out.free();
    out.n_hot = n_cold;  // reuse field for "n experts in this graph"

    ggml_init_params ip{};
    ip.mem_size = 32 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.inp = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_set_input(out.inp);
    out.ids = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, n_cold, 1);
    ggml_set_input(out.ids);
    out.weights = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_cold, 1);
    ggml_set_input(out.weights);

    ggml_tensor * cur_3d = ggml_reshape_3d(out.ctx, out.inp, n_embd, 1, 1);
    ggml_tensor * gu = nullptr;
    if (gate_up_tensor) {
        ggml_tensor * gate_up_e = apply_scale2(out.ctx,
            ggml_mul_mat_id(out.ctx, gate_up_tensor, cur_3d, out.ids), gate_up_scale);
        gate_up_e = lora_apply_id(out.ctx, owner_lora, gate_up_tensor, cur_3d, out.ids, gate_up_e);
        ggml_tensor * gate_e = ggml_view_3d(out.ctx, gate_up_e,
            n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
            gate_up_e->nb[1], gate_up_e->nb[2], 0);
        ggml_tensor * up_e = ggml_view_3d(out.ctx, gate_up_e,
            n_ff_exp, gate_up_e->ne[1], gate_up_e->ne[2],
            gate_up_e->nb[1], gate_up_e->nb[2],
            (size_t)n_ff_exp * ggml_element_size(gate_up_e));
        gate_e = ggml_cont(out.ctx, gate_e);
        up_e = ggml_cont(out.ctx, up_e);
        gu = swiglu_maybe_clamped(out.ctx, gate_e, up_e, swiglu_clamp);
    } else {
        ggml_tensor * gate_e = apply_scale2(out.ctx,
            ggml_mul_mat_id(out.ctx, gate_tensor, cur_3d, out.ids), gate_scale);
        gate_e = lora_apply_id(out.ctx, owner_lora, gate_tensor, cur_3d, out.ids, gate_e);
        ggml_tensor * up_e = apply_scale2(out.ctx,
            ggml_mul_mat_id(out.ctx, up_tensor, cur_3d, out.ids), up_scale);
        up_e = lora_apply_id(out.ctx, owner_lora, up_tensor, cur_3d, out.ids, up_e);
        gu = swiglu_maybe_clamped(out.ctx, gate_e, up_e, swiglu_clamp);
    }

    ggml_tensor * experts = apply_scale2(out.ctx,
        ggml_mul_mat_id(out.ctx, down_tensor, gu, out.ids), down_scale);
    experts = lora_apply_id(out.ctx, owner_lora, down_tensor, gu, out.ids, experts);
    ggml_tensor * w_view = ggml_reshape_3d(out.ctx, out.weights, 1, n_cold, 1);
    experts = ggml_mul(out.ctx, experts, w_view);

    out.output = nullptr;
    for (int i = 0; i < n_cold; ++i) {
        ggml_tensor * slice = ggml_view_2d(out.ctx, experts, n_embd, 1, experts->nb[2],
                                           (size_t)i * experts->nb[1]);
        out.output = (i == 0) ? slice : ggml_add(out.ctx, out.output, slice);
    }
    if (!out.output) { out.free(); return false; }

    out.gf = ggml_new_graph_custom(out.ctx, 1024, false);
    ggml_set_output(out.output);
    ggml_build_forward_expand(out.gf, out.output);
    set_routed_graph_mixed_mmq_policy(out.gf, mixed_mmq_policy);
    out.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_backend));
    if (!ggml_gallocr_alloc_graph(out.alloc, out.gf)) {
        out.free();
        return false;
    }
    return true;
}

bool build_cached_hot_batched_graph(
    CachedHotBatchedGraph & out,
    ggml_backend_t gpu_backend,
    const MoeHybridLayerStorage & storage,
    const MoeLayerDesc & desc,
    const MoeHybridConfig & cfg,
    int n_tokens) {

    out.free();
    out.n_tokens = n_tokens;

    const int n_embd = cfg.n_embd;
    const int n_used = cfg.n_expert_used;
    const int n_ff_exp = cfg.n_ff_exp;

    ggml_init_params ip{};
    ip.mem_size = 128 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.inp = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(out.inp);

    ggml_tensor * routed = nullptr;
    const bool has_hot_stack =
        (storage.gate_up_hot || (storage.gate_hot && storage.up_hot)) &&
        storage.down_hot;
    if (has_hot_stack) {
        out.sel = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_set_input(out.sel);
        out.wts = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_used, n_tokens);
        ggml_set_input(out.wts);
        build_batched_routed_graph(out.ctx,
            storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
            desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
            out.inp, out.sel, out.wts, n_embd, n_ff_exp, n_used, n_tokens,
            cfg.swiglu_clamp, cfg.mixed_mmq_policy, &routed, false, nullptr,
            backend_is_gpu(gpu_backend), false, false, nullptr, nullptr, false, false,
            storage.hot_lora);
    }

    // Shared expert (always on GPU)
    ggml_tensor * combined = routed;
    ggml_tensor * shared = build_shared_expert_subgraph(out.ctx, desc, out.inp, cfg.swiglu_clamp);
    if (shared) {
        combined = combined ? ggml_add(out.ctx, combined, shared) : shared;
    }

    if (!combined) { out.free(); return false; }
    out.output = combined;

    out.gf = ggml_new_graph_custom(out.ctx, 4096, false);
    ggml_set_output(out.output);
    ggml_build_forward_expand(out.gf, out.output);
    out.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_backend));
    if (!ggml_gallocr_alloc_graph(out.alloc, out.gf)) {
        out.free();
        return false;
    }
    return true;
}

// Cached batched COLD routed graph (CPU backend, no shared expert). Mirror of
// build_cached_hot_batched_graph for the cold expert stack; used by the mixed
// batched path so spec-decode verify/replay reuse the graph instead of
// rebuilding it every call.
static bool build_cached_cold_batched_graph(
    CachedHotBatchedGraph & out,
    ggml_backend_t cpu_backend,
    const MoeHybridLayerStorage & storage,
    const MoeLayerDesc & desc,
    const MoeHybridConfig & cfg,
    int n_tokens) {

    out.free();
    out.n_tokens = n_tokens;
    const int n_embd = cfg.n_embd;
    const int n_used = cfg.n_expert_used;
    const int n_ff_exp = cfg.n_ff_exp;

    ggml_init_params ip{};
    ip.mem_size = 128 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.inp = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(out.inp);
    out.sel = ggml_new_tensor_2d(out.ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_set_input(out.sel);
    out.wts = ggml_new_tensor_2d(out.ctx, GGML_TYPE_F32, n_used, n_tokens);
    ggml_set_input(out.wts);

    ggml_tensor * routed = nullptr;
    build_batched_routed_graph(out.ctx,
        storage.gate_cold, storage.up_cold, storage.down_cold, storage.gate_up_cold,
        desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
        out.inp, out.sel, out.wts, n_embd, n_ff_exp, n_used, n_tokens,
        cfg.swiglu_clamp, cfg.mixed_mmq_policy, &routed, false, nullptr,
        backend_is_gpu(cpu_backend), false, false, nullptr, nullptr, false, false,
        storage.cold_lora);
    if (!routed) { out.free(); return false; }
    out.output = routed;

    out.gf = ggml_new_graph_custom(out.ctx, 4096, false);
    ggml_set_output(out.output);
    ggml_build_forward_expand(out.gf, out.output);
    out.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_backend));
    if (!ggml_gallocr_alloc_graph(out.alloc, out.gf)) {
        out.free();
        return false;
    }
    return true;
}

// Cold owner None evaluates a routed partial that the caller sums across
// owners. The shared expert is replicated on every owner, so letting it into
// that partial would count it once per owner. Refuse such a desc instead of
// silently double counting; see MoeHybridColdBackend::None.
static bool none_owner_desc_ok(const MoeHybridLayerStorage & storage,
                               const MoeLayerDesc & desc, std::string * err) {
    if (storage.cold_backend_kind != MoeHybridColdBackend::None ||
        !desc.has_shared_expert()) {
        return true;
    }
    if (err) {
        *err = "cold owner None: pass the routed desc without the shared expert "
               "and add eval_moe_shared_expert_batched() after the reduction";
    }
    return false;
}

bool eval_moe_hybrid_ffn_single(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    ggml_backend_t                  cpu_backend,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_selected,
    std::vector<float> &            out,
    MoeHybridFfnTelemetry *         telemetry,
    std::string *                   err) {

    if (telemetry) *telemetry = {};
    if (!none_owner_desc_ok(storage, desc, err)) return false;
    const auto ffn_wall_t0 = HybridClock::now();
    const auto partition_t0 = HybridClock::now();

    std::vector<int32_t> hot_ids;
    std::vector<float> hot_weights;
    std::vector<int32_t> cold_ids;
    std::vector<float> cold_weights;
    for (int i = 0; i < n_selected; ++i) {
        const int32_t gid = selected_ids[i];
        // Cold owner None: routes masked to -1 by the cluster runtime are
        // evaluated elsewhere and contribute zero here.
        if (gid < 0 && (storage.cold_backend_kind == MoeHybridColdBackend::None ||
                        storage.foreign_routes)) {
            continue;
        }
        if (gid < 0 || gid >= (int32_t)storage.hot_local_by_global.size()) {
            if (err) *err = "selected id out of range";
            return false;
        }
        const int32_t hot_local = storage.hot_local_by_global[(size_t)gid];
        if (hot_local >= 0) {
            hot_ids.push_back(hot_local);
            hot_weights.push_back(selected_weights[i]);
            continue;
        }
        const int32_t cold_local = storage.cold_local_by_global[(size_t)gid];
        if (cold_local >= 0) {
            cold_ids.push_back(cold_local);
            cold_weights.push_back(selected_weights[i]);
        }
    }
    const auto partition_t1 = HybridClock::now();
    if (telemetry) {
        telemetry->partition_us = elapsed_us(partition_t0, partition_t1);
        telemetry->hot_selected = (int)hot_ids.size();
        telemetry->cold_selected = (int)cold_ids.size();
    }

    std::vector<float> hot_and_shared, cold;

    const int n_hot = (int)hot_ids.size();
    const bool has_hot = (n_hot > 0);
    const bool has_shared = (desc.ffn_up_shexp && desc.ffn_gate_shexp && desc.ffn_down_shexp);
    const bool has_cold = !cold_ids.empty();
    const int n_cold = (int)cold_ids.size();
    const int fixed_slot_mode = fixed_slot_graphs_mode();
    const int fixed_slot_max_val = fixed_slot_max();
    const int fixed_slot_limit = std::max(1, std::min(
        fixed_slot_max_val > 0 ? fixed_slot_max_val : cfg.n_expert_used, cfg.n_expert_used));
    const int min_adaptive_slots = std::min(cfg.n_expert_used, 3);
    const int n_hot_graph =
        (fixed_slot_mode == 1 && has_hot) ? std::max(n_hot, fixed_slot_limit) :
        (fixed_slot_mode == 2 && has_hot) ? std::max(n_hot, min_adaptive_slots) :
        n_hot;
    const int n_cold_graph =
        (fixed_slot_mode == 1 && has_cold) ? std::max(n_cold, fixed_slot_limit) :
        (fixed_slot_mode == 2 && has_cold) ? std::max(n_cold, min_adaptive_slots) :
        n_cold;
    const size_t graph_cache_size = (size_t)cfg.n_expert_used + 1;
    if (storage.hot_graph_by_width.size() < graph_cache_size) {
        storage.hot_graph_by_width.resize(graph_cache_size);
    }
    if (storage.cold_graph_by_width.size() < graph_cache_size) {
        storage.cold_graph_by_width.resize(graph_cache_size);
    }
    CachedFfnGraph & hot_graph =
        storage.hot_graph_by_width[(size_t)n_hot_graph];
    CachedFfnGraph & cold_graph =
        storage.cold_graph_by_width[(size_t)n_cold_graph];
    ggml_backend_t cold_backend = storage.cold_backend ? storage.cold_backend : cpu_backend;
    const bool cold_on_gpu = has_cold &&
                             storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
                             cold_backend == gpu_backend;

    // ── Hot + Shared path on GPU ──
    bool hot_async_launched = false;
    const auto hot_t0 = HybridClock::now();
    if (has_hot && !storage.down_hot && !storage.gate_up_hot) {
        if (err) *err = "selected hot experts are not materialized";
        return false;
    }
    if (!has_hot && !has_shared) {
        hot_and_shared.assign((size_t)cfg.n_embd, 0.0f);
    } else {
        std::vector<int32_t> hot_ids_padded;
        std::vector<float> hot_weights_padded;
        const int32_t * hot_ids_data = hot_ids.empty() ? nullptr : hot_ids.data();
        const float * hot_weights_data = hot_weights.empty() ? nullptr : hot_weights.data();
        if (n_hot_graph > n_hot) {
            hot_ids_padded = hot_ids;
            hot_weights_padded = hot_weights;
            const int32_t dummy = hot_ids.empty() ? 0 : hot_ids.front();
            hot_ids_padded.resize((size_t)n_hot_graph, dummy);
            hot_weights_padded.resize((size_t)n_hot_graph, 0.0f);
            hot_ids_data = hot_ids_padded.data();
            hot_weights_data = hot_weights_padded.data();
        }
        // Lazily build cached hot graph on first use
        if (!hot_graph.valid() || hot_graph.n_hot != n_hot_graph) {
            if (telemetry) telemetry->hot_graph_builds++;
            const auto graph_build_t0 = HybridClock::now();
            build_cached_hot_graph(hot_graph, gpu_backend,
                                   storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
                                   desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                   desc, cfg.n_embd, cfg.n_ff_exp, n_hot_graph,
                                   CachedHotGraphOptions{cfg.swiglu_clamp, false, 0, cfg.mixed_mmq_policy, storage.hot_lora});
            if (telemetry) telemetry->hot_graph_build_us += elapsed_us(graph_build_t0, HybridClock::now());
        } else if (telemetry) {
            telemetry->hot_graph_hits++;
        }
        if (hot_graph.valid() && hot_graph.n_hot == n_hot_graph) {
            const auto input_t0 = HybridClock::now();
            ggml_backend_tensor_set(hot_graph.inp, cur_host, 0, sizeof(float) * (size_t)cfg.n_embd);
            if (hot_graph.ids && n_hot_graph > 0) {
                ggml_backend_tensor_set(hot_graph.ids, hot_ids_data, 0, sizeof(int32_t) * (size_t)n_hot_graph);
            }
            if (hot_graph.weights && n_hot_graph > 0) {
                ggml_backend_tensor_set(hot_graph.weights, hot_weights_data, 0, sizeof(float) * (size_t)n_hot_graph);
            }
            if (telemetry) telemetry->hot_input_us += elapsed_us(input_t0, HybridClock::now());
            // Launch GPU async — kernel runs while the cold backend runs.
            const auto compute_t0 = HybridClock::now();
            ggml_backend_graph_compute_async(gpu_backend, hot_graph.gf);
            if (telemetry) telemetry->hot_compute_us += elapsed_us(compute_t0, HybridClock::now());
            hot_async_launched = true;
            if (cold_on_gpu) {
                const auto read_t0 = HybridClock::now();
                ggml_backend_synchronize(gpu_backend);
                if (telemetry) telemetry->hot_read_us += elapsed_us(read_t0, HybridClock::now());
            }
        } else {
            // Fallback: sync compute (no overlap)
            if (!run_hot_and_shared_ffn_gpu(gpu_backend,
                                            storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
                                            desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                            desc, cfg.n_embd, cfg.n_ff_exp,
                                            cfg.swiglu_clamp, cfg.mixed_mmq_policy,
                                            cur_host,
                                            hot_ids.empty() ? nullptr : hot_ids.data(),
                                            hot_weights.empty() ? nullptr : hot_weights.data(),
                                            n_hot, hot_and_shared, err, storage.hot_lora)) {
                return false;
            }
        }
    }

    // ── Cold path on selected cold backend ──
    const auto cold_t0 = HybridClock::now();
    if (has_cold) {
        if (!storage.down_cold) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (err) *err = "selected cold experts are not materialized";
            return false;
        }
        std::vector<int32_t> cold_ids_padded;
        std::vector<float> cold_weights_padded;
        const int32_t * cold_ids_data = cold_ids.data();
        const float * cold_weights_data = cold_weights.data();
        if (n_cold_graph > n_cold) {
            cold_ids_padded = cold_ids;
            cold_weights_padded = cold_weights;
            cold_ids_padded.resize((size_t)n_cold_graph, cold_ids.front());
            cold_weights_padded.resize((size_t)n_cold_graph, 0.0f);
            cold_ids_data = cold_ids_padded.data();
            cold_weights_data = cold_weights_padded.data();
        }
        if (!cold_graph.valid() || cold_graph.n_hot != n_cold_graph) {
            if (telemetry) telemetry->cold_graph_builds++;
            const auto graph_build_t0 = HybridClock::now();
            build_cached_cold_graph(cold_graph, cold_backend,
                                    storage.gate_cold, storage.up_cold, storage.down_cold, storage.gate_up_cold,
                                    desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                    cfg.n_embd, cfg.n_ff_exp, n_cold_graph, cfg.swiglu_clamp, cfg.mixed_mmq_policy,
                                    storage.cold_lora);
            if (telemetry) telemetry->cold_graph_build_us += elapsed_us(graph_build_t0, HybridClock::now());
        } else if (telemetry) {
            telemetry->cold_graph_hits++;
        }
        if (cold_graph.valid() && cold_graph.n_hot == n_cold_graph) {
            const auto input_t0 = HybridClock::now();
            ggml_backend_tensor_set(cold_graph.inp, cur_host, 0, sizeof(float) * (size_t)cfg.n_embd);
            ggml_backend_tensor_set(cold_graph.ids, cold_ids_data, 0, sizeof(int32_t) * (size_t)n_cold_graph);
            ggml_backend_tensor_set(cold_graph.weights, cold_weights_data, 0, sizeof(float) * (size_t)n_cold_graph);
            if (telemetry) telemetry->cold_input_us += elapsed_us(input_t0, HybridClock::now());
            const auto compute_t0 = HybridClock::now();
            auto st = ggml_backend_graph_compute(cold_backend, cold_graph.gf);
            if (telemetry) telemetry->cold_compute_us += elapsed_us(compute_t0, HybridClock::now());
            if (st != GGML_STATUS_SUCCESS) {
                if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
                if (err) *err = "cached cold graph compute failed";
                return false;
            }
            const auto read_t0 = HybridClock::now();
            cold.resize((size_t)cfg.n_embd);
            ggml_backend_tensor_get(cold_graph.output, cold.data(), 0, sizeof(float) * (size_t)cfg.n_embd);
            if (telemetry) telemetry->cold_read_us += elapsed_us(read_t0, HybridClock::now());
        } else {
            if (!run_routed_subset(cold_backend,
                                   storage.gate_cold, storage.up_cold, storage.down_cold, storage.gate_up_cold,
                                   desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                   cfg.n_embd, cfg.n_ff_exp, cfg.swiglu_clamp, cfg.mixed_mmq_policy,
                                   cur_host, cold_ids.data(), cold_weights.data(), n_cold, cold, err,
                                   storage.cold_lora)) {
                if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
                return false;
            }
        }
    } else {
        cold.assign((size_t)cfg.n_embd, 0.0f);
    }
    const auto cold_t1 = HybridClock::now();

    // ── Sync GPU and read result ──
    if ((has_hot || has_shared) && hot_graph.valid() && hot_graph.n_hot == n_hot_graph) {
        const auto read_t0 = HybridClock::now();
        ggml_backend_synchronize(gpu_backend);
        hot_and_shared.resize((size_t)cfg.n_embd);
        ggml_backend_tensor_get(hot_graph.output, hot_and_shared.data(), 0, sizeof(float) * (size_t)cfg.n_embd);
        if (telemetry) telemetry->hot_read_us += elapsed_us(read_t0, HybridClock::now());
    }
    const auto hot_t1 = HybridClock::now();

    if (telemetry) {
        telemetry->hot_us = elapsed_us(hot_t0, hot_t1);
        telemetry->cold_us = has_cold ? elapsed_us(cold_t0, cold_t1) : 0;
        telemetry->shared_us = 0;
    }

    const auto combine_t0 = HybridClock::now();
    out.assign((size_t)cfg.n_embd, 0.0f);
    for (int i = 0; i < cfg.n_embd; ++i) {
        out[(size_t)i] = hot_and_shared[(size_t)i] + cold[(size_t)i];
    }
    const auto combine_t1 = HybridClock::now();
    if (telemetry) {
        telemetry->combine_us = elapsed_us(combine_t0, combine_t1);
        telemetry->ffn_wall_us = elapsed_us(ffn_wall_t0, combine_t1);
    }
    return true;
}

// MMQ full-batch mul_mat_id on a reduced hot stack is only stable for large
// batches. Small batches (spec verify/replay, <=~24 tokens) spread n_used*n_tokens
// slots over thousands of hot experts; that extreme imbalance hits an unbounded
// stream-k tile load in the MMQ kernel and faults (observed on sm_86, not just
// sm_75). Prefill chunks (>=64 tokens) are dense enough and run clean, so keep
// the sm_80+ fast path for them and route small batches through the proven
// <=4-token MMVQ sub-batch path.
static bool mmq_full_batch_ok(const MoeHybridConfig & cfg, int n_tokens) {
    static const int min_tokens = [](){
        const char * v = std::getenv("LUCE_MMQ_FULL_BATCH_MIN");
        return v ? std::atoi(v) : 64;
    }();
    return cfg.mmq_safe_full_batch && n_tokens >= min_tokens;
}

// Sub-batch size for the reduced-hot-stack routed mul_mat_id. The MMQ path
// (n_tokens > 8) illegal-accesses on a REDUCED expert stack for sparse/
// imbalanced sub-64 batches (a genuine ggml-cuda MMQ mul_mat_id bug, observed
// on sm_86 + gfx1151); the MMVQ-mmid path is stable. Q4_K MMVQ-mmid handles up
// to 8 tokens on CUDA sm_80+ (MMVQ_MAX_BATCH_SIZE) and 4 on AMD. Earlier this
// had to be 1 because the F32 shared-expert gate (cublasSgemm, M=1) also faulted
// at N>1 on the shipped CUDA 12.0 cublasLt; that is now computed cublas-free
// (mul + sum_rows), so sub-batch=8 is safe and validated on sm_86. Default to 8
// on sm_80+ (CUDA), 1 elsewhere (proven single-token path on unvalidated archs);
// env override tunes per arch without a rebuild.
static int mmq_safe_sub_batch() {
    static const int v = [](){
        const char * e = std::getenv("LUCE_MMQ_SUB_BATCH");
        if (e) return std::max(1, std::atoi(e));
        return (query_gpu_compute_sm() >= 80) ? 8 : 1;
    }();
    return v;
}

int moe_hybrid_expert_compute_batch_limit() {
    static const int value = []() {
        const int requested = env_int_or_default("LUCE_MOE_EXPERT_COMPUTE_BATCH", 32);
        const int max_batch = moe_expert_compute_batch_max();
        const int effective = std::min(requested, max_batch);
        if (effective < requested) {
            std::fprintf(stderr,
                         "[hybrid-ffn] clamped MoE expert compute batch=%d to %d; "
                         "set LUCE_MOE_EXPERT_COMPUTE_BATCH_MAX to override\n",
                         requested, effective);
        }
        return effective;
    }();
    return value;
}

int moe_hybrid_prefill_hot_sub_batch_limit() {
    const char * raw = std::getenv("LUCE_MOE_PREFILL_HOT_SUB_BATCH");
    int requested = 4;
    if (raw && *raw) {
        char * end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end != raw && *end == '\0') {
            requested = value > 4096 ? 4096 : (int)value;
        }
    }
    if (requested <= 0) {
        static bool warned = false;
        if (!warned) {
            std::fprintf(stderr,
                         "[hybrid-ffn] ignoring MoE prefill hot sub-batch=%d; "
                         "using safe default 4\n",
                         requested);
            warned = true;
        }
        return 4;
    }
    if (requested > 4) {
        static bool warned = false;
        if (!warned) {
            std::fprintf(stderr,
                         "[hybrid-ffn] clamped MoE prefill hot sub-batch=%d to 4\n",
                         requested);
            warned = true;
        }
        return 4;
    }
    return requested;
}

static bool eval_moe_hybrid_remote_cold_batched(
    const MoeHybridConfig &         cfg,
    const MoeHybridLayerStorage &   storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err,
    MoeExpertCompute *              expert_compute,
    const MoeExpertLayer *          expert_layer);

static bool eval_moe_hybrid_ffn_batched_core(
    ggml_backend_t                  gpu_backend,
    ggml_backend_t                  cpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err,
    ggml_gallocr_t *                p_hot_alloc,
    ggml_gallocr_t *                p_cold_alloc,
    MoeExpertCompute *                expert_compute,
    const MoeExpertLayer *            expert_layer,
    MoeHybridFfnTelemetry *         telemetry,
    bool                            skip_cold = false,
    bool                            skip_hot = false,
    ggml_tensor *                   cur_backend = nullptr,
    ggml_tensor *                   device_output = nullptr,
    ggml_backend_t                  device_output_owner = nullptr) {

    const auto ffn_wall_t0 = HybridClock::now();
    const auto partition_t0 = HybridClock::now();
    const int n_embd = cfg.n_embd;
    const int n_used = cfg.n_expert_used;
    const int n_ff_exp = cfg.n_ff_exp;
    if (device_output) {
        out.clear();
    } else {
        out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    }
    if (n_tokens <= 0) return true;
    if (!cur_host && !cur_backend) {
        if (err) *err = "hybrid batched activation is unavailable";
        return false;
    }
    if (device_output && (!skip_hot || !device_output_owner ||
                          device_output->type != GGML_TYPE_F32 ||
                          device_output->ne[0] != n_embd ||
                          device_output->ne[1] != n_tokens)) {
        if (err) *err = "invalid cold-owner device output";
        return false;
    }
    auto set_cur_input = [&](ggml_tensor * dst,
                             ggml_backend_t dst_backend) {
        if (cur_backend) {
            // Use the backend-aware copy path. On heterogeneous runtimes this
            // submits on the producer stream and publishes an event to the
            // consumer stream; the generic buffer copy uses a per-thread
            // stream with no cross-device dependency and can leave the
            // secondary destination containing zeros.
            ggml_backend_tensor_copy_async(
                gpu_backend, dst_backend, cur_backend, dst);
        } else {
            ggml_backend_tensor_set(
                dst, cur_host, 0,
                sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
        }
    };

    // ── Fast path: cached hot+cold batched graphs (spec-decode verify/replay) ──
    // Mixed layers used to rebuild+free their hot and cold ggml graphs on every
    // call; that graph churn (not the matmul) dominated the verify FFN time.
    // Reuse per-n_tokens cached graphs so steady-state rebuilds nothing. Large
    // prefill batches (n_tokens >= kMaxBatchedCache) fall through to the inline
    // path below.
    if (n_tokens > 0 && n_tokens < MoeHybridLayerStorage::kMaxBatchedCache) {
        const int total_slots = n_used * n_tokens;
        const int n_cold_stack = std::max(1, (int)(storage.down_cold ? storage.down_cold->ne[2] : 1));
        std::vector<int32_t> hot_sel(total_slots);
        std::vector<float>   hot_wts(total_slots, 0.0f);
        std::vector<int32_t> cold_sel(total_slots);
        std::vector<float>   cold_wts(total_slots, 0.0f);
        // Dummy (unused) slots must point at INITIALIZED pinned experts, not
        // uninitialized cache-ring spare slots (hot_active..n_hot_stack), whose
        // garbage Q4_K scale bits could dequantize to NaN (x weight 0 = NaN).
        const int n_hot_init = std::max(1, storage.hot_active);
        // Up to four tokens stay on the MMVQ and mix kernels, which write an
        // exact zero for a -1 route.
        const bool skip_unowned = storage.skip_unowned_routes && n_tokens <= 4;
        for (int i = 0; i < total_slots; ++i) {
            hot_sel[i] = skip_unowned ? -1 : i % n_hot_init;
            cold_sel[i] = skip_unowned ? -1 : i % n_cold_stack;
        }
        bool fp_has_cold = false;
        for (int i = 0; i < total_slots; ++i) {
            const int32_t gid = selected_ids[i];
            if (gid < 0 || gid >= (int32_t)storage.hot_local_by_global.size()) continue;
            const int32_t hl = storage.hot_local_by_global[(size_t)gid];
            if (hl >= 0) { hot_sel[i] = hl; hot_wts[i] = selected_weights[i]; }
            else {
                const int32_t cl = storage.cold_local_by_global[(size_t)gid];
                if (cl >= 0) { cold_sel[i] = cl; cold_wts[i] = selected_weights[i]; fp_has_cold = true; }
            }
        }

        CachedHotBatchedGraph & hg = storage.hot_batched_mixed[n_tokens];
        const bool hg_ok = (hg.valid() && hg.n_tokens == n_tokens)
            || build_cached_hot_batched_graph(hg, gpu_backend, storage, desc, cfg, n_tokens);
        const bool remote_cold = !skip_cold && fp_has_cold &&
            expert_compute && expert_layer;
        CachedHotBatchedGraph * cg = nullptr;
        bool cg_ok = true;
        if (!skip_cold && fp_has_cold && !remote_cold) {
            cg = &storage.cold_batched_mixed[n_tokens];
            ggml_backend_t cached_cold_backend =
                storage.cold_backend ? storage.cold_backend : cpu_backend;
            cg_ok = (cg->valid() && cg->n_tokens == n_tokens)
                || build_cached_cold_batched_graph(
                    *cg, cached_cold_backend, storage, desc, cfg, n_tokens);
        }

        if (hg_ok && cg_ok) {
            // Hot (GPU, async): shared expert + routed hot (zero-weight dummy slots
            // keep an all-cold batch's shared-expert contribution).
            set_cur_input(hg.inp, gpu_backend);
            if (hg.sel) {
                ggml_backend_tensor_set(hg.sel, hot_sel.data(), 0,
                                        sizeof(int32_t) * (size_t)total_slots);
            }
            if (hg.wts) {
                ggml_backend_tensor_set(hg.wts, hot_wts.data(), 0,
                                        sizeof(float) * (size_t)total_slots);
            }
            ggml_backend_graph_compute_async(gpu_backend, hg.gf);

            std::vector<float> cold_partial;
            if (remote_cold) {
                if (!cur_host) {
                    ggml_backend_synchronize(gpu_backend);
                    if (err) *err = "remote cold prefill requires a host activation";
                    return false;
                }
                if (!eval_moe_hybrid_remote_cold_batched(
                        cfg, storage, cur_host, selected_ids, selected_weights,
                        n_tokens, cold_partial, err,
                        expert_compute, expert_layer)) {
                    ggml_backend_synchronize(gpu_backend);
                    return false;
                }
            } else if (cg) {
                cold_partial.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
                ggml_backend_t cached_cold_backend =
                    storage.cold_backend ? storage.cold_backend : cpu_backend;
                set_cur_input(cg->inp, cached_cold_backend);
                ggml_backend_tensor_set(cg->sel, cold_sel.data(), 0, sizeof(int32_t) * (size_t)total_slots);
                ggml_backend_tensor_set(cg->wts, cold_wts.data(), 0, sizeof(float) * (size_t)total_slots);
                if (ggml_backend_graph_compute(
                        cached_cold_backend, cg->gf) != GGML_STATUS_SUCCESS) {
                    ggml_backend_synchronize(gpu_backend);
                    if (err) *err = "batched cold cached compute failed";
                    return false;
                }
                ggml_backend_tensor_get(cg->output, cold_partial.data(), 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
            }

            ggml_backend_synchronize(gpu_backend);
            ggml_backend_tensor_get(hg.output, out.data(), 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
            if (remote_cold || cg) {
                const size_t ntot = (size_t)n_embd * (size_t)n_tokens;
                for (size_t i = 0; i < ntot; ++i) out[i] += cold_partial[i];
            }
            return true;
        }
        // build failed -> fall through to the inline rebuild path
    }

    // ── Step 1: Partition routing into hot and cold ──
    // Dummy slots use weight 0.0 and are distributed evenly across all experts
    // to avoid pathological routing imbalance that triggers OOB in MMQ stream-k.
    const int total_slots = n_used * n_tokens;
    std::vector<int32_t> hot_sel(total_slots);
    // Dummy slots -> pinned (initialized) experts only; see note above.
    const int n_hot_init = std::max(1, storage.hot_active);
    for (int i = 0; i < total_slots; ++i) hot_sel[i] = i % n_hot_init;
    std::vector<float>   hot_wts(total_slots, 0.0f);
    const int n_cold_stack =
        std::max(1, (int)(storage.down_cold ? storage.down_cold->ne[2] : 1));
    // Owner-only prefill must not turn routes assigned to the other GPU into
    // valid zero-weight expert IDs. MUL_MAT_ID executes gate/up/down before
    // route weighting, so those dummies duplicate all nominally offloaded work.
    // Negative IDs are compacted by the ROCm MMQ sorter; fused combine avoids
    // reading their intentionally unwritten outputs.
    const bool mask_skipped_cold =
        skip_hot && storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
        prefill_masked_cold_routes_enabled();
    std::vector<int32_t> cold_sel(total_slots);
    for (int i = 0; i < total_slots; ++i) {
        cold_sel[i] = mask_skipped_cold ? -1 : i % n_cold_stack;
    }
    std::vector<float>   cold_wts(total_slots, 0.0f);
    bool has_hot = false, has_cold = false;
    int hot_selected = 0;
    int cold_selected = 0;
    std::vector<int32_t> cold_rows_per_expert(
        mask_skipped_cold ? (size_t)n_cold_stack : 0, 0);

    for (int i = 0; i < total_slots; ++i) {
        const int32_t gid = selected_ids[i];
        if (gid < 0 || gid >= (int32_t)storage.hot_local_by_global.size()) continue;
        const int32_t hot_lid = storage.hot_local_by_global[(size_t)gid];
        if (hot_lid >= 0) {
            hot_sel[i] = hot_lid;
            hot_wts[i] = selected_weights[i];
            has_hot = true;
            hot_selected++;
        } else {
            const int32_t cold_lid = storage.cold_local_by_global[(size_t)gid];
            if (cold_lid >= 0) {
                cold_sel[i] = cold_lid;
                cold_wts[i] = selected_weights[i];
                has_cold = true;
                cold_selected++;
                if (!cold_rows_per_expert.empty()) {
                    cold_rows_per_expert[(size_t)cold_lid]++;
                }
            }
        }
    }
    int32_t max_cold_expert_rows = 0;
    for (int32_t count : cold_rows_per_expert) {
        max_cold_expert_rows = std::max(max_cold_expert_rows, count);
    }
    const auto partition_t1 = HybridClock::now();
    if (telemetry) {
        telemetry->partition_us += elapsed_us(partition_t0, partition_t1);
        telemetry->hot_selected += hot_selected;
        telemetry->cold_selected += cold_selected;
    }
    if (mask_skipped_cold) {
        static bool logged = false;
        if (!logged) {
            std::fprintf(stderr,
                         "[hybrid-ffn] masked cold prefill routes active; "
                         "secondary owner skips primary-owned expert GEMMs "
                         "max_expert_rows=%d\n",
                         (int)max_cold_expert_rows);
            logged = true;
        }
    }

    ggml_backend_t cold_backend = storage.cold_backend ? storage.cold_backend : cpu_backend;
    const bool cold_on_gpu = has_cold &&
                             storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
                             cold_backend == gpu_backend;

    // ── Step 2: Build and run hot GPU graph (includes shared expert always) ──
    std::vector<float> hot_partial((size_t)n_embd * (size_t)n_tokens, 0.0f);
    bool hot_async_launched = false;
    const auto hot_t0 = HybridClock::now();

    ggml_context * hot_ctx = nullptr;
    ggml_cgraph * hot_gf = nullptr;
    ggml_gallocr_t hot_alloc = nullptr;
    ggml_tensor * hot_output = nullptr;

    const bool has_shared = (desc.ffn_up_shexp && desc.ffn_gate_shexp && desc.ffn_down_shexp);
    if (!skip_hot && (has_hot || has_shared)) {
        ggml_init_params ip{};
        ip.mem_size = 128 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        hot_ctx = ggml_init(ip);
        if (!hot_ctx) { if (err) *err = "hot ggml_init failed"; return false; }

        ggml_tensor * inp = ggml_new_tensor_2d(hot_ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp);

        ggml_tensor * sel = nullptr;
        ggml_tensor * wts = nullptr;
        ggml_tensor * routed = nullptr;
        if (has_hot) {
            sel = ggml_new_tensor_2d(hot_ctx, GGML_TYPE_I32, n_used, n_tokens);
            ggml_set_input(sel);
            wts = ggml_new_tensor_2d(hot_ctx, GGML_TYPE_F32, n_used, n_tokens);
            ggml_set_input(wts);

            build_batched_routed_graph(hot_ctx,
                storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
                desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                inp, sel, wts, n_embd, n_ff_exp, n_used, n_tokens,
                cfg.swiglu_clamp, cfg.mixed_mmq_policy, &routed, false, nullptr,
                backend_is_gpu(gpu_backend), false, false, nullptr, nullptr, false, false,
                storage.hot_lora);
        }

        // Shared expert (always on GPU)
        ggml_tensor * combined = routed;
        ggml_tensor * shared = build_shared_expert_subgraph(hot_ctx, desc, inp, cfg.swiglu_clamp);
        if (shared) {
            combined = combined ? ggml_add(hot_ctx, combined, shared) : shared;
        }
        hot_output = combined;

        hot_gf = ggml_new_graph_custom(hot_ctx, 4096, false);
        ggml_set_output(hot_output);
        ggml_build_forward_expand(hot_gf, hot_output);
        bool created_hot_alloc = false;
        if (p_hot_alloc) {
            if (!*p_hot_alloc) {
                *p_hot_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_backend));
                created_hot_alloc = *p_hot_alloc != nullptr;
            }
            hot_alloc = *p_hot_alloc;
        } else {
            hot_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_backend));
        }
        if (!hot_alloc || !ggml_gallocr_alloc_graph(hot_alloc, hot_gf)) {
            if (err) *err = "hybrid batched hot gallocr failed";
            if (created_hot_alloc) {
                ggml_gallocr_free(*p_hot_alloc);
                *p_hot_alloc = nullptr;
            } else if (!p_hot_alloc && hot_alloc) {
                ggml_gallocr_free(hot_alloc);
            }
            ggml_free(hot_ctx);
            return false;
        }

        set_cur_input(inp, gpu_backend);
        if (has_hot) {
            ggml_backend_tensor_set(sel, hot_sel.data(), 0, sizeof(int32_t) * (size_t)total_slots);
            ggml_backend_tensor_set(wts, hot_wts.data(), 0, sizeof(float) * (size_t)total_slots);
        }

        // Launch GPU async
        ggml_backend_graph_compute_async(gpu_backend, hot_gf);
        hot_async_launched = true;
        if (cold_on_gpu) {
            ggml_backend_synchronize(gpu_backend);
        }
    }

    // ── Step 3: Build and run cold graph on selected backend ──
    std::vector<float> cold_partial((size_t)n_embd * (size_t)n_tokens, 0.0f);
    const auto cold_t0 = HybridClock::now();

    if (has_cold && skip_cold) {
        // Used by reduced-stack prefill: hot/shared must be sliced for MMVQ
        // stability, but remote cold expert compute can still run as one
        // larger batched IPC request for the full prefill chunk.
    } else if (has_cold && expert_compute && expert_layer) {
        if (!cur_host) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
            if (hot_ctx) ggml_free(hot_ctx);
            if (err) *err = "remote cold prefill requires a host activation";
            return false;
        }
        if (!eval_moe_hybrid_remote_cold_batched(
                cfg, storage, cur_host, selected_ids, selected_weights,
                n_tokens, cold_partial, err, expert_compute, expert_layer)) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
            if (hot_ctx) ggml_free(hot_ctx);
            return false;
        }
        if (telemetry) telemetry->cold_us += elapsed_us(cold_t0, HybridClock::now());
    } else if (has_cold) {
        if (!storage.down_cold) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
            if (hot_ctx) ggml_free(hot_ctx);
            if (err) *err = "selected cold experts are not materialized";
            return false;
        }
        const bool trace_cold = skip_hot && n_tokens >= 512 &&
            heterogeneous_prefill_trace_enabled();
        const auto cold_build_t0 = HybridClock::now();
        ggml_init_params ip{};
        ip.mem_size = 128 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        ggml_context * cold_ctx = ggml_init(ip);
        if (!cold_ctx) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
            if (hot_ctx) ggml_free(hot_ctx);
            if (err) *err = "cold ggml_init failed";
            return false;
        }

        ggml_tensor * inp = ggml_new_tensor_2d(
            cold_ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp);
        ggml_tensor * sel = ggml_new_tensor_2d(cold_ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_set_input(sel);
        ggml_tensor * wts = ggml_new_tensor_2d(cold_ctx, GGML_TYPE_F32, n_used, n_tokens);
        ggml_set_input(wts);

        ggml_tensor * cold_routed = nullptr;
        build_batched_routed_graph(cold_ctx,
            storage.gate_cold, storage.up_cold, storage.down_cold, storage.gate_up_cold,
            desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
            inp, sel, wts, n_embd, n_ff_exp, n_used, n_tokens,
            cfg.swiglu_clamp, cfg.mixed_mmq_policy, &cold_routed, false, nullptr,
            backend_is_gpu(cold_backend),
            /*force_fused_combine=*/mask_skipped_cold,
            false, nullptr, nullptr, false, false, storage.cold_lora);

        ggml_cgraph * cold_gf = ggml_new_graph_custom(cold_ctx, 4096, false);
        ggml_set_output(cold_routed);
        ggml_build_forward_expand(cold_gf, cold_routed);
        ggml_gallocr_t cold_alloc = nullptr;
        bool created_cold_alloc = false;
        if (p_cold_alloc) {
            if (!*p_cold_alloc) {
                *p_cold_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cold_backend));
                created_cold_alloc = *p_cold_alloc != nullptr;
            }
            cold_alloc = *p_cold_alloc;
        } else {
            cold_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cold_backend));
        }
        if (!cold_alloc || !ggml_gallocr_alloc_graph(cold_alloc, cold_gf)) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
            if (hot_ctx) ggml_free(hot_ctx);
            if (created_cold_alloc) {
                ggml_gallocr_free(*p_cold_alloc);
                *p_cold_alloc = nullptr;
            } else if (!p_cold_alloc && cold_alloc) {
                ggml_gallocr_free(cold_alloc);
            }
            ggml_free(cold_ctx);
            if (err) *err = "hybrid batched cold gallocr failed";
            return false;
        }

        const auto cold_build_t1 = HybridClock::now();
        const auto cold_input_t0 = cold_build_t1;

        set_cur_input(inp, cold_backend);
        ggml_backend_tensor_set(sel, cold_sel.data(), 0, sizeof(int32_t) * (size_t)total_slots);
        ggml_backend_tensor_set(wts, cold_wts.data(), 0, sizeof(float) * (size_t)total_slots);

        const auto cold_input_t1 = HybridClock::now();
        const auto cold_compute_t0 = cold_input_t1;
        auto st = ggml_backend_graph_compute(cold_backend, cold_gf);
        const auto cold_compute_t1 = HybridClock::now();
        if (st != GGML_STATUS_SUCCESS) {
            if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
            if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
            if (hot_ctx) ggml_free(hot_ctx);
            if (!p_cold_alloc) ggml_gallocr_free(cold_alloc);
            ggml_free(cold_ctx);
            if (err) *err = "hybrid batched cold compute failed";
            return false;
        }

        const auto cold_publish_t0 = HybridClock::now();
        if (device_output) {
            ggml_backend_tensor_copy_async(
                cold_backend, device_output_owner,
                cold_routed, device_output);
            // The cold graph uses a reusable gallocr arena. Keep its output
            // storage live until the peer transfer has completed.
            ggml_backend_synchronize(device_output_owner);
        } else {
            ggml_backend_tensor_get(cold_routed, cold_partial.data(), 0,
                sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
        }
        const auto cold_publish_t1 = HybridClock::now();
        if (trace_cold) {
            std::fprintf(stderr,
                         "[hybrid-prefill-trace] cold build_ms=%.3f "
                         "input_ms=%.3f compute_ms=%.3f publish_ms=%.3f\n",
                         elapsed_us(cold_build_t0, cold_build_t1) / 1000.0,
                         elapsed_us(cold_input_t0, cold_input_t1) / 1000.0,
                         elapsed_us(cold_compute_t0, cold_compute_t1) / 1000.0,
                         elapsed_us(cold_publish_t0, cold_publish_t1) / 1000.0);
        }
        if (telemetry) telemetry->cold_us += elapsed_us(cold_t0, HybridClock::now());
        if (!p_cold_alloc) ggml_gallocr_free(cold_alloc);
        ggml_free(cold_ctx);
    }

    // ── Step 4: Sync GPU and read hot result ──
    if (hot_async_launched) {
        ggml_backend_synchronize(gpu_backend);
        ggml_backend_tensor_get(hot_output, hot_partial.data(), 0,
            sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    }
    if (telemetry) telemetry->hot_us += elapsed_us(hot_t0, HybridClock::now());
    if (!p_hot_alloc && hot_alloc) ggml_gallocr_free(hot_alloc);
    if (hot_ctx) ggml_free(hot_ctx);

    if (device_output) {
        if (telemetry) {
            telemetry->ffn_wall_us +=
                elapsed_us(ffn_wall_t0, HybridClock::now());
        }
        return true;
    }

    // ── Step 5: Merge hot + cold ──
    const auto combine_t0 = HybridClock::now();
    const size_t total_floats = (size_t)n_embd * (size_t)n_tokens;
    for (size_t i = 0; i < total_floats; ++i) {
        out[i] = hot_partial[i] + cold_partial[i];
    }
    if (telemetry) {
        const auto end = HybridClock::now();
        telemetry->combine_us += elapsed_us(combine_t0, end);
        telemetry->ffn_wall_us += elapsed_us(ffn_wall_t0, end);
    }

    return true;
}

static bool eval_moe_hybrid_remote_cold_batched(
    const MoeHybridConfig &         cfg,
    const MoeHybridLayerStorage &   storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err,
    MoeExpertCompute *              expert_compute,
    const MoeExpertLayer *          expert_layer) {

    const int n_embd = cfg.n_embd;
    const int n_used = cfg.n_expert_used;
    const int n_ff_exp = cfg.n_ff_exp;
    out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    if (n_tokens <= 0) return true;
    if (!expert_compute || !expert_layer) return true;

    std::vector<int> cold_counts((size_t)n_tokens, 0);
    std::vector<int32_t> cold_sel((size_t)n_tokens * (size_t)n_used, 0);
    std::vector<float> cold_wts((size_t)n_tokens * (size_t)n_used, 0.0f);
    int max_cold_selected = 0;

    for (int t = 0; t < n_tokens; ++t) {
        int count = 0;
        for (int i = 0; i < n_used; ++i) {
            const size_t src = (size_t)t * (size_t)n_used + (size_t)i;
            const int32_t gid = selected_ids[src];
            if (gid < 0 || gid >= (int32_t)storage.hot_local_by_global.size()) {
                continue;
            }
            if (storage.hot_local_by_global[(size_t)gid] >= 0) {
                continue;
            }
            const int32_t cold_lid = storage.cold_local_by_global[(size_t)gid];
            if (cold_lid >= 0) {
                if (selected_weights[src] == 0.0f) {
                    continue;
                }
                const size_t dst = (size_t)t * (size_t)n_used + (size_t)count;
                cold_sel[dst] = cold_lid;
                cold_wts[dst] = selected_weights[src];
                count++;
            }
        }
        cold_counts[(size_t)t] = count;
        max_cold_selected = std::max(max_cold_selected, count);
    }

    if (max_cold_selected == 0) return true;
    if (expert_layer->cold_global_by_local.empty()) {
        if (err) *err = "hybrid batched remote cold layer has no cold experts";
        return false;
    }

    if (!expert_compute->compute_batch_ragged(
            *expert_layer, cur_host, cold_sel.data(), cold_wts.data(),
            cold_counts.data(), n_tokens, n_used, n_embd, n_ff_exp,
            out.data())) {
        if (err) *err = "hybrid ragged remote cold compute failed";
        return false;
    }
    return true;
}

// Long heterogeneous prefill has enough rows per expert to use ordinary
// dense matmuls efficiently.  Packing routes by owner-local expert avoids the
// reduced-stack MUL_MAT_ID stream-k path (which is both slow for a 24-expert
// stack and unstable for very large batches) and lets each expert's weights be
// reused across all of its prompt rows.
bool moe_expert_major_prefill_enabled(int n_tokens) {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_MOE_EXPERT_MAJOR_PREFILL");
        return !raw || !*raw || std::strcmp(raw, "0") != 0;
    }();
    static const int min_tokens =
        env_int_or_default("LUCE_MOE_EXPERT_MAJOR_MIN_TOKENS",
                           kMoeExpertMajorPrefillMinTokens);
    return moe_expert_major_prefill_policy_enabled(
        n_tokens, enabled, min_tokens);
}

bool moe_split_owner_device_join_enabled() {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_DS4_SPLIT_DEVICE_JOIN");
        return raw && *raw && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

// LUCE_MOE_SIDE_COPY=1: another device's owner input crosses on the
// producer's side stream (ggml_backend_cuda_copy_tensor_async_side), so the
// producer keeps computing while it is in flight.
static bool side_copy_enabled() {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_MOE_SIDE_COPY");
        return raw && *raw && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

// Expert-major prefill groups prompt rows by expert so the quantized GEMMs can
// reuse each expert's weights.  Keep the inverse permutation and route weights
// on the owner GPU as well: gathering the packed rows back to route-major order
// and reducing there avoids reading every per-route hidden vector to the host,
// doing an O(n_tokens * n_used * n_embd) CPU scatter, and uploading the reduced
// result again.  The old host reduction remains as an emergency A/B fallback.
static bool expert_major_gpu_reduce_enabled() {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_MOE_EXPERT_MAJOR_GPU_REDUCE");
        return !raw || !*raw || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}


static bool expert_major_pinned_output_enabled() {
    static const bool enabled = []() {
        const char * raw =
            std::getenv("LUCE_MOE_EXPERT_MAJOR_PINNED_OUTPUT");
        return raw && *raw && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}


static bool full_cold_parallel_enabled() {
    static const bool enabled = []() {
        const char * raw =
            std::getenv("LUCE_MOE_FULL_COLD_PARALLEL");
        return !raw || !*raw || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

// Host partial of an owner whose output goes to a device join tensor; the
// owner never fills it.
static std::vector<float> & unused_host_partial() {
    static thread_local std::vector<float> v;
    return v;
}

bool MoeDeferredColdJoin::wait(std::string * err_out) {
    if (!future.valid()) return true;
    bool ok = false;
    try {
        ok = future.get();
    } catch (...) {
        ok = false;
    }
    if (!ok && err_out && err) *err_out = *err;
    future = {};
    keep.reset();
    err = nullptr;
    return ok;
}

static bool cold_input_first_enabled() {
    static const bool enabled = []() {
        const char * raw = std::getenv("LUCE_MOE_COLD_INPUT_FIRST");
        return raw && *raw && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

static bool batched_peer_copies_enabled() {
    static const bool enabled = env_flag_enabled_with_fallback(
        "GGML_BATCH_PEER_COPIES", "GGML_CUDA_BATCH_PEER_COPIES");
    return enabled;
}

// LUCE_DS4_GROUPED_HYBRID_PREFILL sends owner stacks whose down projection is
// ROCmFP2 too through the grouped MUL_MAT_ID prefill graph (default off):
// 0 = off, 1 = the secondary (cold) owner only, 2 = both owners. Any nonzero
// value also enables the fused combine for every owner's expert-major prefill,
// whatever its down type (same arithmetic).
static int grouped_fp2_down_prefill_mode() {
    static const int mode = env_nonneg_int_or_default(
        "LUCE_DS4_GROUPED_HYBRID_PREFILL", 0, 4096);
    return mode;
}

static bool eval_moe_owner_expert_major_batched(
    ggml_backend_t                  backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    ggml_tensor *                   gate_tensor,
    ggml_tensor *                   up_tensor,
    ggml_tensor *                   down_tensor,
    ggml_tensor *                   gate_up_tensor,
    const std::vector<int32_t> &     local_by_global,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    bool                            include_shared,
    std::vector<float> &            out,
    std::string *                   err,
    ggml_tensor *                   cur_backend = nullptr,
    ggml_backend_t                  cur_backend_owner = nullptr,
    ggml_tensor *                   device_output = nullptr,
    ggml_backend_t                  device_output_owner = nullptr,
    ggml_gallocr_t *                p_alloc = nullptr,
    const std::function<void()> &   input_ready = {},
    ggml_backend_event_t            device_output_done = nullptr,
    const LoraWeights *             owner_lora = nullptr) {
    // The secondary (cold) owner: its input comes from, or its output goes
    // to, another device (the input may be staged on its own device first).
    const bool secondary_owner =
        (cur_backend_owner && cur_backend_owner != backend) ||
        (device_output_owner && device_output_owner != backend);
    const int n_embd = cfg.n_embd;
    const int n_used = cfg.n_expert_used;
    const int n_ff = cfg.n_ff_exp;
    if (device_output) {
        out.clear();
    } else {
        out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    }
    if (!backend || (!cur_host && !cur_backend) ||
        !selected_ids || !selected_weights ||
        n_tokens <= 0 || n_embd <= 0 || n_used <= 0 || n_ff <= 0 ||
        !down_tensor || (!gate_up_tensor && (!gate_tensor || !up_tensor))) {
        if (err) *err = "invalid expert-major owner inputs";
        return false;
    }

    ggml_tensor * stack_ref = gate_up_tensor ? gate_up_tensor : gate_tensor;
    const int n_stack = (int)stack_ref->ne[2];
    if (n_stack <= 0 || down_tensor->ne[2] != n_stack) {
        if (err) *err = "invalid expert-major owner stack";
        return false;
    }

    std::vector<int> counts((size_t)n_stack, 0);
    size_t n_pairs = 0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int slot = 0; slot < n_used; ++slot) {
            const size_t route = (size_t)t * (size_t)n_used + (size_t)slot;
            const int32_t global = selected_ids[route];
            if (global < 0 || (size_t)global >= local_by_global.size() ||
                selected_weights[route] == 0.0f) {
                continue;
            }
            const int32_t local = local_by_global[(size_t)global];
            if (local >= 0 && local < n_stack) {
                counts[(size_t)local]++;
                n_pairs++;
            }
        }
    }

    const bool has_shared = include_shared && desc.ffn_gate_shexp &&
                            desc.ffn_up_shexp && desc.ffn_down_shexp;
    if (n_pairs == 0 && !has_shared) {
        if (device_output) {
            ggml_backend_tensor_memset(
                device_output, 0, 0, ggml_nbytes(device_output));
            if (device_output_done) {
                ggml_backend_event_record(device_output_done, backend);
            }
        }
        return true;
    }

    if (cur_backend) {
        if (cur_backend->type != GGML_TYPE_F32 && cur_backend->type != GGML_TYPE_F16) {
            if (err) *err = "expert-major unsupported cur_backend activation type";
            return false;
        }
        const size_t expected_nb0 = ggml_type_size(cur_backend->type);
        const size_t expected_nb1 = expected_nb0 * (size_t)n_embd;
        const size_t expected_nb2 = expected_nb1 * (size_t)n_tokens;
        if (!ggml_is_contiguous(cur_backend) ||
            cur_backend->ne[0] != n_embd || cur_backend->ne[1] != n_tokens ||
            cur_backend->ne[2] != 1 || cur_backend->ne[3] != 1 ||
            cur_backend->nb[0] != expected_nb0 ||
            cur_backend->nb[1] != expected_nb1 ||
            cur_backend->nb[2] != expected_nb2 ||
            cur_backend->nb[3] != expected_nb2) {
            if (err) *err = "expert-major cur_backend must be a canonical contiguous [n_embd, n_tokens] tensor";
            return false;
        }
    }

    const bool is_lutvq_stack =
        gate_tensor && up_tensor && down_tensor && !gate_up_tensor &&
        gate_tensor->type == GGML_TYPE_LUCE_LUTVQ &&
        up_tensor->type == GGML_TYPE_LUCE_LUTVQ &&
        down_tensor->type == GGML_TYPE_LUCE_LUTVQ;
    const bool grouped_mmid_types =
        is_lutvq_stack ||
        (((gate_tensor && up_tensor &&
           gate_tensor->type == GGML_TYPE_Q2_0_ROCMFP2 &&
           up_tensor->type == GGML_TYPE_Q2_0_ROCMFP2) ||
          (gate_up_tensor &&
           gate_up_tensor->type == GGML_TYPE_Q2_0_ROCMFP2)) &&
         (down_tensor->type == GGML_TYPE_Q3_0_ROCMFPX ||
          // All-ROCmFP2 experts (DS4.1 ROCMFP2S): the same grouped
          // MUL_MAT_ID graph instead of one sliced matmul chain per expert.
          (down_tensor->type == GGML_TYPE_Q2_0_ROCMFP2 &&
           (grouped_fp2_down_prefill_mode() >= 2 ||
            (grouped_fp2_down_prefill_mode() == 1 && secondary_owner)))));
    const bool use_grouped_mmid = grouped_mmid_types && []() {
        const char * raw = std::getenv("LUCE_MOE_GROUPED_MMID_PREFILL");
        return !raw || !*raw || std::strcmp(raw, "0") != 0;
    }() && n_tokens >= 32 && backend_is_gpu(backend);

    if (use_grouped_mmid) {
        std::vector<int32_t> local_ids_vec((size_t)n_tokens * (size_t)n_used, -1);
        std::vector<float> owner_weights_vec((size_t)n_tokens * (size_t)n_used, 0.0f);
        bool any_local = false;
        for (int t = 0; t < n_tokens; ++t) {
            for (int slot = 0; slot < n_used; ++slot) {
                const size_t route = (size_t)t * (size_t)n_used + (size_t)slot;
                const int32_t global = selected_ids[route];
                if (global >= 0 && (size_t)global < local_by_global.size()) {
                    const int32_t local = local_by_global[(size_t)global];
                    if (local >= 0 && local < n_stack && selected_weights[route] != 0.0f) {
                        local_ids_vec[route] = local;
                        owner_weights_vec[route] = selected_weights[route];
                        any_local = true;
                    }
                }
            }
        }

        if (!any_local && !has_shared) {
            if (device_output) {
                ggml_backend_tensor_memset(
                    device_output, 0, 0, ggml_nbytes(device_output));
                if (device_output_done) {
                    ggml_backend_event_record(device_output_done, backend);
                }
            }
            return true;
        }

        ggml_init_params ip{};
        ip.mem_size = 16 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            if (err) *err = "expert-major grouped mmid ggml_init failed";
            return false;
        }

        const bool cur_already_f16 = cur_backend && cur_backend->type == GGML_TYPE_F16;
        const bool use_f16_pcie_in =
            cur_backend && cur_backend_owner && cur_backend_owner != backend &&
            !has_shared && !gate_up_tensor && gate_tensor && up_tensor &&
            gate_tensor->type == up_tensor->type &&
            desc.ffn_gate_exps_s == 1.0f && desc.ffn_up_exps_s == 1.0f &&
            cur_backend->type == GGML_TYPE_F32 && ggml_is_contiguous(cur_backend) &&
            side_copy_enabled() &&
            ggml_backend_cuda_mix_wmma_f16_src1_supported(backend, gate_tensor, n_tokens, n_used);
        ggml_tensor * inp = ggml_new_tensor_2d(
            ctx, (cur_already_f16 || use_f16_pcie_in) ? GGML_TYPE_F16 : GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp);

        ggml_tensor * local_ids_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_set_input(local_ids_tensor);
        ggml_tensor * owner_weights_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_used, n_tokens);
        ggml_set_input(owner_weights_tensor);

        ggml_tensor * inp_op = (is_lutvq_stack && inp->type != GGML_TYPE_F32)
            ? ggml_cast(ctx, inp, GGML_TYPE_F32) : inp;
        ggml_tensor * cur_3d = ggml_reshape_3d(ctx, inp_op, n_embd, 1, n_tokens);
        ggml_tensor * gu = nullptr;
        if (gate_up_tensor) {
            ggml_tensor * gate_up_e = apply_scale2(ctx,
                mixed_mmq(ggml_mul_mat_id(ctx, gate_up_tensor, cur_3d, local_ids_tensor), cfg.mixed_mmq_policy), desc.ffn_gate_up_exps_s);
            gate_up_e = lora_apply_id(ctx, owner_lora, gate_up_tensor, cur_3d, local_ids_tensor, gate_up_e);
            ggml_tensor * gate_e = ggml_view_3d(ctx, gate_up_e,
                n_ff, gate_up_e->ne[1], gate_up_e->ne[2],
                gate_up_e->nb[1], gate_up_e->nb[2], 0);
            ggml_tensor * up_e = ggml_view_3d(ctx, gate_up_e,
                n_ff, gate_up_e->ne[1], gate_up_e->ne[2],
                gate_up_e->nb[1], gate_up_e->nb[2],
                (size_t)n_ff * ggml_element_size(gate_up_e));
            gate_e = ggml_cont(ctx, gate_e);
            up_e   = ggml_cont(ctx, up_e);
            gu = swiglu_maybe_clamped(ctx, gate_e, up_e, cfg.swiglu_clamp);
        } else {
            ggml_tensor * gate_e = apply_scale2(ctx,
                mixed_mmq(ggml_mul_mat_id(ctx, gate_tensor, cur_3d, local_ids_tensor), cfg.mixed_mmq_policy), desc.ffn_gate_exps_s);
            gate_e = lora_apply_id(ctx, owner_lora, gate_tensor, cur_3d, local_ids_tensor, gate_e);
            ggml_tensor * up_e = apply_scale2(ctx,
                mixed_mmq(ggml_mul_mat_id(ctx, up_tensor, cur_3d, local_ids_tensor), cfg.mixed_mmq_policy), desc.ffn_up_exps_s);
            up_e = lora_apply_id(ctx, owner_lora, up_tensor, cur_3d, local_ids_tensor, up_e);
            gu = swiglu_maybe_clamped(ctx, gate_e, up_e, cfg.swiglu_clamp);
        }

        ggml_tensor * down_e = apply_scale2(ctx,
            mixed_mmq(ggml_mul_mat_id(ctx, down_tensor, gu, local_ids_tensor), cfg.mixed_mmq_policy), desc.ffn_down_exps_s);
        down_e = lora_apply_id(ctx, owner_lora, down_tensor, gu, local_ids_tensor, down_e);

        ggml_tensor * shared_out = nullptr;
        if (has_shared) {
            shared_out = build_shared_expert_subgraph(ctx, desc, inp_op, cfg.swiglu_clamp);
        }

        ggml_tensor * combined_out = nullptr;
        // The type-107 and type-108 grouped prefills take the fused combine on
        // their own (prefill only; decode keeps LUCE_MOE_FUSED_COMBINE's choice).
        if (moe_hybrid_graph_policy().fused_combine || grouped_fp2_down_prefill_mode() > 0 || is_lutvq_stack) {
            // The production expert-major MMID path used to materialize the
            // weighted route tensor, transpose it, reduce it, and finally add
            // the shared expert. Reduce the owner-local routes directly from
            // down_e instead. The same operation handles the cold owner with a
            // null shared tensor, so both GPU owners avoid the legacy chain.
            combined_out = ggml_ds4_moe_fused_combine_shared(
                ctx, down_e, owner_weights_tensor, shared_out);
        } else {
            ggml_tensor * weights_3d = ggml_reshape_3d(
                ctx, owner_weights_tensor, 1, n_used, n_tokens);
            ggml_tensor * routed_out = ggml_mul(ctx, down_e, weights_3d);
            routed_out = ggml_cont(
                ctx, ggml_permute(ctx, routed_out, 1, 0, 2, 3));
            routed_out = ggml_sum_rows(ctx, routed_out);
            routed_out = ggml_reshape_2d(ctx, routed_out, n_embd, n_tokens);
            combined_out = shared_out
                ? ggml_add(ctx, routed_out, shared_out)
                : routed_out;
        }

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, false);
        // An output on another owner's device is copied after compute on the
        // source stream (as the sliced path does), never written in-graph.
        // (Only under LUCE_DS4_SPLIT_DEVICE_JOIN; otherwise the in-graph copy
        // is kept exactly as before.)
        const bool device_output_local = device_output &&
            (!moe_split_owner_device_join_enabled() ||
             !device_output_owner || device_output_owner == backend);
        if (device_output_local) {
            ggml_tensor * copy = ggml_cpy(ctx, combined_out, device_output);
            ggml_set_output(copy);
            ggml_build_forward_expand(gf, copy);
        } else {
            ggml_set_output(combined_out);
            ggml_build_forward_expand(gf, combined_out);
        }

        ggml_gallocr_t alloc = nullptr;
        bool created_alloc = false;
        if (p_alloc) {
            if (!*p_alloc) {
                *p_alloc = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(backend));
                created_alloc = *p_alloc != nullptr;
            }
            alloc = *p_alloc;
        } else {
            alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(backend));
        }

        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (created_alloc) {
                ggml_gallocr_free(*p_alloc);
                *p_alloc = nullptr;
            } else if (!p_alloc && alloc) {
                ggml_gallocr_free(alloc);
            }
            ggml_free(ctx);
            if (err) *err = "expert-major grouped mmid scratch allocation failed";
            return false;
        }

        if (cur_backend) {
            if (cur_backend_owner) {
                // A side-stream copy reads the routed input after this call
                // returns: callers join this owner before they route again.
                bool side_copied = false;
                if (use_f16_pcie_in) {
                    side_copied = ggml_backend_cuda_copy_f32_to_f16_async_side(
                        cur_backend_owner, backend, cur_backend, inp);
                } else if (cur_backend_owner != backend && side_copy_enabled()) {
                    side_copied = ggml_backend_cuda_copy_tensor_async_side(
                        cur_backend_owner, backend, cur_backend, inp);
                }
                if (!side_copied) {
                    ggml_backend_tensor_copy_async(
                        cur_backend_owner, backend, cur_backend, inp);
                    if (cur_backend_owner != backend && ggml_backend_is_cuda(cur_backend_owner)) {
                        // Settle any thread-local batched peer copy targeting
                        // cur_backend_owner before input_ready() hands ownership
                        // back to the primary thread.
                        ggml_backend_cuda_enter_stream(cur_backend_owner);
                    }
                }
            } else {
                ggml_backend_tensor_copy(cur_backend, inp);
            }
        } else {
            ggml_backend_tensor_set(inp, cur_host, 0,
                                    sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
        }
        if (input_ready) {
            // The async peer copy records a source event and queues a destination
            // wait, so later cold work is ordered without blocking the host.
            input_ready();
        }

        ggml_backend_tensor_set(local_ids_tensor, local_ids_vec.data(), 0,
                                sizeof(int32_t) * local_ids_vec.size());
        ggml_backend_tensor_set(owner_weights_tensor, owner_weights_vec.data(), 0,
                                sizeof(float) * owner_weights_vec.size());

        auto status = ggml_backend_graph_compute(backend, gf);
        if (status != GGML_STATUS_SUCCESS) {
            if (err) *err = "expert-major grouped mmid graph compute failed";
            if (created_alloc) {
                ggml_gallocr_free(*p_alloc);
                *p_alloc = nullptr;
            } else if (!p_alloc && alloc) {
                ggml_gallocr_free(alloc);
            }
            ggml_free(ctx);
            return false;
        }

        if (device_output && !device_output_local) {
            // Queue the peer transfer on `backend`'s own stream without mutating
            // `device_output_owner`'s host context (which the primary thread may
            // be driving concurrently). Synchronizing `backend` guarantees both
            // the peer write to `device_output` and reads from the shared scratch
            // arena have completed before returning.
            if (ggml_backend_cuda_copy_tensor_async_nowait(
                    backend, device_output_owner, combined_out, device_output)) {
                if (device_output_done) {
                    ggml_backend_event_record(device_output_done, backend);
                }
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_copy(combined_out, device_output);
                if (device_output_done) {
                    ggml_backend_event_record(device_output_done, backend);
                }
            }
        } else if (!device_output) {
            out.resize((size_t)n_embd * (size_t)n_tokens);
            ggml_backend_tensor_get(combined_out, out.data(), 0,
                                    sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
        }

        if (!p_alloc && alloc) {
            ggml_gallocr_free(alloc);
        }
        ggml_free(ctx);
        return true;
    }

    std::vector<size_t> offsets((size_t)n_stack + 1, 0);
    for (int e = 0; e < n_stack; ++e) {
        offsets[(size_t)e + 1] = offsets[(size_t)e] +
                                  (size_t)counts[(size_t)e];
    }
    std::vector<size_t> cursor(offsets.begin(), offsets.end() - 1);
    // Device input keeps the normalized activation on the primary owner and
    // gathers rows on-device. The host fallback remains for decode and A/B.
    std::vector<float> packed_input;
    if (!cur_backend) {
        packed_input.resize(n_pairs * (size_t)n_embd);
    }
    std::vector<int32_t> packed_tokens(n_pairs);
    std::vector<float> packed_weights(n_pairs);
    std::vector<int32_t> packed_routes(n_pairs);
    std::vector<int32_t> route_to_packed(
        (size_t)n_tokens * (size_t)n_used, 0);
    std::vector<float> owner_weights(
        (size_t)n_tokens * (size_t)n_used, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        for (int slot = 0; slot < n_used; ++slot) {
            const size_t route = (size_t)t * (size_t)n_used + (size_t)slot;
            const int32_t global = selected_ids[route];
            if (global < 0 || (size_t)global >= local_by_global.size() ||
                selected_weights[route] == 0.0f) {
                continue;
            }
            const int32_t local = local_by_global[(size_t)global];
            if (local < 0 || local >= n_stack) continue;
            const size_t packed = cursor[(size_t)local]++;
            if (!cur_backend) {
                std::memcpy(packed_input.data() + packed * (size_t)n_embd,
                            cur_host + (size_t)t * (size_t)n_embd,
                            sizeof(float) * (size_t)n_embd);
            }
            packed_tokens[packed] = t;
            packed_weights[packed] = selected_weights[route];
            packed_routes[packed] = (int32_t)route;
            route_to_packed[route] = (int32_t)packed;
            owner_weights[route] = selected_weights[route];
        }
    }

    const bool gpu_reduce =
        expert_major_gpu_reduce_enabled() && n_pairs > 0;

    ggml_init_params ip{};
    ip.mem_size = 128 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        if (err) *err = "expert-major ggml_init failed";
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);
    if (!gf) {
        ggml_free(ctx);
        if (err) *err = "expert-major graph allocation failed";
        return false;
    }

    ggml_tensor * packed_in = nullptr;
    ggml_tensor * packed_out = nullptr;
    ggml_tensor * owner_input = nullptr;
    ggml_tensor * owner_input_f32 = nullptr;
    ggml_tensor * packed_token_ids = nullptr;
    ggml_tensor * inverse_routes = nullptr;
    ggml_tensor * route_weights = nullptr;
    if (cur_backend && (n_pairs > 0 || has_shared)) {
        owner_input = ggml_new_tensor_2d(ctx, cur_backend->type,
                                         n_embd, n_tokens);
        ggml_set_input(owner_input);
        owner_input_f32 = (cur_backend->type == GGML_TYPE_F32)
            ? owner_input
            : ggml_cast(ctx, owner_input, GGML_TYPE_F32);
    }
    if (n_pairs > 0) {
        if (owner_input_f32) {
            packed_token_ids = ggml_new_tensor_1d(
                ctx, GGML_TYPE_I32, (int64_t)n_pairs);
            ggml_set_input(packed_token_ids);
            packed_in = ggml_get_rows(ctx, owner_input_f32, packed_token_ids);
        } else {
            packed_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                           n_embd, (int64_t)n_pairs);
            ggml_set_input(packed_in);
        }
        packed_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                        n_embd, (int64_t)n_pairs);
        ggml_set_output(packed_out);
        if (gpu_reduce) {
            inverse_routes = ggml_new_tensor_2d(
                ctx, GGML_TYPE_I32, n_used, n_tokens);
            route_weights = ggml_new_tensor_2d(
                ctx, GGML_TYPE_F32, n_used, n_tokens);
            ggml_set_input(inverse_routes);
            ggml_set_input(route_weights);
        }
    }

    auto expert_view = [&](ggml_tensor * stack, int local) {
        return ggml_view_2d(ctx, stack, stack->ne[0], stack->ne[1],
                            stack->nb[1], (size_t)local * stack->nb[2]);
    };

    for (int local = 0; local < n_stack; ++local) {
        const int count = counts[(size_t)local];
        if (count == 0) continue;
        const size_t begin = offsets[(size_t)local];
        ggml_tensor * expert_in = ggml_view_2d(
            ctx, packed_in, n_embd, count, packed_in->nb[1],
            begin * packed_in->nb[1]);
        ggml_tensor * mid = nullptr;
        if (gate_up_tensor) {
            ggml_tensor * gate_up = apply_scale2(
                ctx, mixed_mmq(ggml_mul_mat(ctx, expert_view(gate_up_tensor, local),
                                  expert_in), cfg.mixed_mmq_policy),
                desc.ffn_gate_up_exps_s);
            gate_up = lora_apply_expert_slice(ctx, owner_lora, gate_up_tensor, local, expert_in, gate_up);
            ggml_tensor * gate = ggml_view_2d(
                ctx, gate_up, n_ff, count, gate_up->nb[1], 0);
            ggml_tensor * up = ggml_view_2d(
                ctx, gate_up, n_ff, count, gate_up->nb[1],
                (size_t)n_ff * ggml_element_size(gate_up));
            gate = ggml_cont(ctx, gate);
            up = ggml_cont(ctx, up);
            mid = swiglu_maybe_clamped(ctx, gate, up, cfg.swiglu_clamp);
        } else {
            ggml_tensor * gate = apply_scale2(
                ctx, mixed_mmq(ggml_mul_mat(ctx, expert_view(gate_tensor, local),
                                  expert_in), cfg.mixed_mmq_policy),
                desc.ffn_gate_exps_s);
            gate = lora_apply_expert_slice(ctx, owner_lora, gate_tensor, local, expert_in, gate);
            ggml_tensor * up = apply_scale2(
                ctx, mixed_mmq(ggml_mul_mat(ctx, expert_view(up_tensor, local),
                                  expert_in), cfg.mixed_mmq_policy),
                desc.ffn_up_exps_s);
            up = lora_apply_expert_slice(ctx, owner_lora, up_tensor, local, expert_in, up);
            mid = swiglu_maybe_clamped(ctx, gate, up, cfg.swiglu_clamp);
        }
        ggml_tensor * expert_out = apply_scale2(
            ctx, mixed_mmq(ggml_mul_mat(ctx, expert_view(down_tensor, local), mid), cfg.mixed_mmq_policy),
            desc.ffn_down_exps_s);
        expert_out = lora_apply_expert_slice(ctx, owner_lora, down_tensor, local, mid, expert_out);
        ggml_tensor * dst = ggml_view_2d(
            ctx, packed_out, n_embd, count, packed_out->nb[1],
            begin * packed_out->nb[1]);
        ggml_tensor * copy = ggml_cpy(ctx, expert_out, dst);
        ggml_set_output(copy);
        ggml_build_forward_expand(gf, copy);
    }

    ggml_tensor * shared_in = nullptr;
    ggml_tensor * shared_out = nullptr;
    if (has_shared) {
        if (owner_input_f32) {
            shared_in = owner_input_f32;
        } else {
            shared_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                           n_embd, n_tokens);
            ggml_set_input(shared_in);
        }
        shared_out = build_shared_expert_subgraph(
            ctx, desc, shared_in, cfg.swiglu_clamp);
        ggml_set_output(shared_out);
        ggml_build_forward_expand(gf, shared_out);
    }


    ggml_tensor * combined_out = shared_out;
    if (gpu_reduce) {
        // packed_out is [n_embd, n_pairs].  GET_ROWS applies the inverse
        // expert-major permutation and produces [n_embd, n_used, n_tokens].
        // Invalid/non-owner routes gather row zero but have an exact zero
        // weight, so the standard fused MoE reduction masks them out.
        // GET_ROWS interprets ids dimension 1 as a batched lookup and requires
        // the source to expose the same batch dimension.  Every token indexes
        // the same packed table, so use a zero-stride view instead of physically
        // repeating an O(n_pairs * n_tokens) tensor.
        ggml_tensor * packed_table = ggml_view_tensor(ctx, packed_out);
        packed_table->ne[2] = n_tokens;
        packed_table->nb[2] = 0;
        packed_table->ne[3] = 1;
        packed_table->nb[3] = 0;
        ggml_tensor * route_major =
            ggml_get_rows(ctx, packed_table, inverse_routes);
        ggml_tensor * routed_out =
            ggml_laguna_moe_combine(ctx, route_major, route_weights);
        combined_out = combined_out
            ? ggml_add(ctx, routed_out, combined_out)
            : routed_out;
        ggml_set_output(combined_out);
        ggml_build_forward_expand(gf, combined_out);
    }

    ggml_gallocr_t alloc = nullptr;
    bool created_alloc = false;
    if (p_alloc) {
        if (!*p_alloc) {
            *p_alloc = ggml_gallocr_new(
                ggml_backend_get_default_buffer_type(backend));
            created_alloc = *p_alloc != nullptr;
        }
        alloc = *p_alloc;
    } else {
        alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend));
    }
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
        if (created_alloc) {
            ggml_gallocr_free(*p_alloc);
            *p_alloc = nullptr;
        } else if (!p_alloc && alloc) {
            ggml_gallocr_free(alloc);
        }
        ggml_free(ctx);
        if (err) *err = "expert-major scratch allocation failed";
        return false;
    }
    if (owner_input) {
        if (cur_backend_owner) {
            ggml_backend_tensor_copy_async(
                cur_backend_owner, backend, cur_backend, owner_input);
            if (cur_backend_owner != backend && ggml_backend_is_cuda(cur_backend_owner)) {
                ggml_backend_cuda_enter_stream(cur_backend_owner);
            }
        } else {
            ggml_backend_tensor_copy(cur_backend, owner_input);
        }
    }
    if (input_ready) {
        // The async peer copy records a source event and queues a destination
        // wait, so later cold work is ordered without blocking the host.
        input_ready();
    }
    if (packed_token_ids) {
        ggml_backend_tensor_set(packed_token_ids, packed_tokens.data(), 0,
                                sizeof(int32_t) * packed_tokens.size());
    } else if (packed_in) {
        ggml_backend_tensor_set(packed_in, packed_input.data(), 0,
                                sizeof(float) * packed_input.size());
    }
    if (shared_in && !owner_input) {
        ggml_backend_tensor_set(shared_in, cur_host, 0,
                                sizeof(float) * (size_t)n_embd *
                                    (size_t)n_tokens);
    }
    if (gpu_reduce) {
        ggml_backend_tensor_set(inverse_routes, route_to_packed.data(), 0,
                                sizeof(int32_t) * route_to_packed.size());
        ggml_backend_tensor_set(route_weights, owner_weights.data(), 0,
                                sizeof(float) * owner_weights.size());
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        if (!p_alloc) ggml_gallocr_free(alloc);
        ggml_free(ctx);
        if (err) *err = "expert-major graph compute failed";
        return false;
    }

    if (device_output) {
        if (!device_output_owner || !combined_out ||
            (n_pairs > 0 && !gpu_reduce) ||
            device_output->type != GGML_TYPE_F32 ||
            device_output->ne[0] != n_embd ||
            device_output->ne[1] != n_tokens) {
            if (!p_alloc) ggml_gallocr_free(alloc);
            ggml_free(ctx);
            if (err) *err = "invalid expert-major device output";
            return false;
        }
        // Publish the owner result directly to the target GPU without touching
        // `device_output_owner`'s mutable host context when running asynchronously
        // on a secondary backend.
        if (device_output_owner != backend) {
            if (ggml_backend_cuda_copy_tensor_async_nowait(
                    backend, device_output_owner, combined_out, device_output)) {
                if (device_output_done) {
                    ggml_backend_event_record(device_output_done, backend);
                }
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_copy(combined_out, device_output);
                if (device_output_done) {
                    ggml_backend_event_record(device_output_done, backend);
                }
            }
        } else {
            ggml_backend_tensor_copy_async(
                backend, device_output_owner, combined_out, device_output);
            ggml_backend_synchronize(device_output_owner);
        }
    } else if (gpu_reduce) {
        const size_t output_bytes = sizeof(float) * out.size();
        if (expert_major_pinned_output_enabled()) {
            ggml_backend_dev_t owner_device =
                ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t host_buft = owner_device
                ? ggml_backend_dev_host_buffer_type(owner_device)
                : nullptr;
            ggml_backend_buffer_t staging = host_buft
                ? ggml_backend_buft_alloc_buffer(host_buft, output_bytes)
                : nullptr;
            if (!staging ||
                ggml_backend_buffer_get_size(staging) < output_bytes) {
                if (staging) ggml_backend_buffer_free(staging);
                if (!p_alloc) ggml_gallocr_free(alloc);
                ggml_free(ctx);
                if (err) *err =
                    "expert-major pinned output allocation failed";
                return false;
            }
            void * staging_ptr = ggml_backend_buffer_get_base(staging);
            ggml_backend_tensor_get(
                combined_out, staging_ptr, 0, output_bytes);
            std::memcpy(out.data(), staging_ptr, output_bytes);
            ggml_backend_buffer_free(staging);
        } else {
            ggml_backend_tensor_get(combined_out, out.data(), 0,
                                    output_bytes);
        }
    } else {
        std::vector<float> packed_result(n_pairs * (size_t)n_embd);
        if (packed_out) {
            ggml_backend_tensor_get(packed_out, packed_result.data(), 0,
                                    sizeof(float) * packed_result.size());
        }
        if (shared_out) {
            ggml_backend_tensor_get(shared_out, out.data(), 0,
                                    sizeof(float) * out.size());
        }
        for (size_t packed = 0; packed < n_pairs; ++packed) {
            const size_t route = (size_t)packed_routes[packed];
            const size_t token = route / (size_t)n_used;
            float * dst = out.data() + token * (size_t)n_embd;
            const float * src =
                packed_result.data() + packed * (size_t)n_embd;
            const float weight = packed_weights[packed];
            for (int i = 0; i < n_embd; ++i) {
                dst[i] += src[i] * weight;
            }
        }
    }

    if (!p_alloc) ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return true;
}

// ── Hot-Only Batched Prefill ──
// When all selected experts are in VRAM, skip cold entirely: no CPU graph,
// no partition into hot/cold, no merge loop. Pure GPU.

bool eval_moe_hot_only_batched(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err,
    ggml_gallocr_t *                p_hot_alloc) {

    const int n_embd = cfg.n_embd;
    const int n_used = cfg.n_expert_used;
    const int n_ff_exp = cfg.n_ff_exp;
    out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    if (n_tokens <= 0) return true;

    // Workaround for the ggml-cuda MMQ mul_mat_id stream-k fault on a REDUCED
    // hot stack (sm_75/gfx1151 AND sm_86): slice sub-64 batches to a size the
    // MMVQ-mmid path handles. See mmq_safe_sub_batch().
    const int n_hot_stack = storage.gate_up_hot ? (int)storage.gate_up_hot->ne[2]
                          : storage.gate_hot    ? (int)storage.gate_hot->ne[2]
                          : 0;
    const int MMQ_SAFE_SUB_BATCH = mmq_safe_sub_batch();
    if (!mmq_full_batch_ok(cfg, n_tokens)
        && n_hot_stack > 0 && n_tokens > MMQ_SAFE_SUB_BATCH) {
        std::vector<float> sub_out;
        for (int t0 = 0; t0 < n_tokens; t0 += MMQ_SAFE_SUB_BATCH) {
            const int tc = std::min(MMQ_SAFE_SUB_BATCH, n_tokens - t0);
            if (!eval_moe_hot_only_batched(
                    gpu_backend, cfg, desc, storage,
                    cur_host + (size_t)t0 * (size_t)n_embd,
                    selected_ids + (size_t)t0 * (size_t)n_used,
                    selected_weights + (size_t)t0 * (size_t)n_used,
                    tc, sub_out, err, p_hot_alloc)) {
                return false;
            }
            std::memcpy(out.data() + (size_t)t0 * (size_t)n_embd,
                        sub_out.data(),
                        sizeof(float) * (size_t)n_embd * (size_t)tc);
        }
        return true;
    }

    // Remap global expert IDs → hot-local IDs
    const int total_slots = n_used * n_tokens;
    std::vector<int32_t> hot_sel(total_slots);
    for (int i = 0; i < total_slots; ++i) {
        const int32_t gid = selected_ids[i];
        if (gid < 0 || gid >= (int32_t)storage.hot_local_by_global.size()) {
            hot_sel[i] = 0;
        } else {
            hot_sel[i] = storage.hot_local_by_global[(size_t)gid];
        }
    }

    // ── Fast path: use cached graph (avoids rebuild + realloc) ──
    // Per-n_tokens cache: spec-decode alternates verify (verify_width) and
    // replay (commit_n) sizes; a single slot would rebuild all 40 layers' FFN
    // graphs on every flip. Index by n_tokens so each size keeps its own graph.
    auto & cached = (n_tokens > 0 && n_tokens < MoeHybridLayerStorage::kMaxBatchedCache)
                  ? storage.hot_batched_mixed[n_tokens]
                  : storage.hot_batched_graph;
    if (cached.n_tokens == n_tokens && cached.valid()) {
        // Reuse pre-built graph: just upload data and compute
        ggml_backend_tensor_set(cached.inp, cur_host, 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
        ggml_backend_tensor_set(cached.sel, hot_sel.data(), 0, sizeof(int32_t) * (size_t)total_slots);
        ggml_backend_tensor_set(cached.wts, selected_weights, 0, sizeof(float) * (size_t)total_slots);

        auto st = ggml_backend_graph_compute(gpu_backend, cached.gf);
        if (st != GGML_STATUS_SUCCESS) {
            if (err) *err = "hot_only cached compute failed";
            return false;
        }
        ggml_backend_tensor_get(cached.output, out.data(), 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
        return true;
    }

    // ── Slow path: build graph (first call or size mismatch) ──
    // Try to build and cache for this n_tokens size.
    // Cache when: sub-batch size (legacy), full stack (all hot), or full-batch safe (sm_80+).
    if (mmq_full_batch_ok(cfg, n_tokens) || n_tokens <= MMQ_SAFE_SUB_BATCH
        || (n_hot_stack == 0 || n_hot_stack >= cfg.n_expert)) {
        if (build_cached_hot_batched_graph(cached, gpu_backend, storage, desc, cfg, n_tokens)) {
            // Successfully cached — use it immediately
            ggml_backend_tensor_set(cached.inp, cur_host, 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
            ggml_backend_tensor_set(cached.sel, hot_sel.data(), 0, sizeof(int32_t) * (size_t)total_slots);
            ggml_backend_tensor_set(cached.wts, selected_weights, 0, sizeof(float) * (size_t)total_slots);

            auto st = ggml_backend_graph_compute(gpu_backend, cached.gf);
            if (st != GGML_STATUS_SUCCESS) {
                if (err) *err = "hot_only cached compute failed (first)";
                return false;
            }
            ggml_backend_tensor_get(cached.output, out.data(), 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
            return true;
        }
        // Fall through to uncached path if build fails
    }

    // ── Uncached fallback (remainder sub-batches with n_tokens < MMQ_SAFE_SUB_BATCH) ──
    ggml_init_params ip{};
    ip.mem_size = 128 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { if (err) *err = "hot_only ggml_init failed"; return false; }

    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp);
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_set_input(sel);
    ggml_tensor * wts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_used, n_tokens);
    ggml_set_input(wts);

    ggml_tensor * routed = nullptr;
    build_batched_routed_graph(ctx,
        storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
        desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
        inp, sel, wts, n_embd, n_ff_exp, n_used, n_tokens,
        cfg.swiglu_clamp, cfg.mixed_mmq_policy, &routed, false, nullptr,
        backend_is_gpu(gpu_backend), false, false, nullptr, nullptr, false, false,
        storage.hot_lora);

    // Shared expert (always on GPU)
    ggml_tensor * combined = routed;
    ggml_tensor * shared = build_shared_expert_subgraph(ctx, desc, inp, cfg.swiglu_clamp);
    if (shared) {
        combined = combined ? ggml_add(ctx, combined, shared) : shared;
    }

    if (!combined) {
        ggml_free(ctx);
        if (err) *err = "hot_only: no routed or shared output";
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_set_output(combined);
    ggml_build_forward_expand(gf, combined);

    ggml_gallocr_t alloc = nullptr;
    if (p_hot_alloc) {
        if (!*p_hot_alloc)
            *p_hot_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_backend));
        alloc = *p_hot_alloc;
    } else {
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_backend));
    }
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        if (err) *err = "hot_only gallocr failed";
        if (!p_hot_alloc) ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(inp, cur_host, 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    ggml_backend_tensor_set(sel, hot_sel.data(), 0, sizeof(int32_t) * (size_t)total_slots);
    ggml_backend_tensor_set(wts, selected_weights, 0, sizeof(float) * (size_t)total_slots);

    auto st = ggml_backend_graph_compute(gpu_backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        if (err) *err = "hot_only compute failed";
        if (!p_hot_alloc) ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_get(combined, out.data(), 0, sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    if (!p_hot_alloc) ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return true;
}

// ── GPU-Resident Residual State ──

// Public entry. Workaround for a ggml-cuda/HIP defect: the MMQ mul_mat_id
// kernel illegal-accesses on gfx1151 when the per-layer hot expert stack is
// REDUCED (n_hot_stack < n_expert); the full-stack (all-hot) case is fine.
// MMVQ is used instead of MMQ only when the matmul batch dim (= n_tokens) is
// small (Q4_K AMD MMVQ-mmid cap is 4). So for reduced hot stacks we slice the
// prefill batch into <=4-token sub-batches, routing the routed mul_mat_id
// through the stable MMVQ path. Full stacks keep the fast single-shot MMQ.
bool eval_moe_hybrid_ffn_batched(
    ggml_backend_t                  gpu_backend,
    ggml_backend_t                  cpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err,
    ggml_gallocr_t *                p_hot_alloc,
    ggml_gallocr_t *                p_cold_alloc,
    MoeExpertCompute *                expert_compute,
    const MoeExpertLayer *            expert_layer,
    MoeHybridFfnTelemetry *         telemetry,
    ggml_tensor *                   cur_backend,
    const MoeHybridDeviceOutputs *  device_outputs) {
    if (telemetry) *telemetry = {};
    if (!none_owner_desc_ok(storage, desc, err)) return false;
    const bool materialized_cold = storage.down_cold || storage.gate_up_cold;
    if (cur_host && compact_materialized_experts_enabled() && materialized_cold &&
        !expert_compute && n_tokens > 0 && n_tokens <= 4) {
        out.assign((size_t)cfg.n_embd * (size_t)n_tokens, 0.0f);
        std::vector<float> token_out;
        for (int t = 0; t < n_tokens; ++t) {
            MoeHybridFfnTelemetry token_telemetry;
            if (!eval_moe_hybrid_ffn_single(
                    gpu_backend, cfg, desc, storage, cpu_backend,
                    cur_host + (size_t)t * (size_t)cfg.n_embd,
                    selected_ids + (size_t)t * (size_t)cfg.n_expert_used,
                    selected_weights + (size_t)t * (size_t)cfg.n_expert_used,
                    cfg.n_expert_used, token_out,
                    telemetry ? &token_telemetry : nullptr, err)) {
                return false;
            }
            if (telemetry) add_hybrid_telemetry(*telemetry, token_telemetry);
            std::memcpy(out.data() + (size_t)t * (size_t)cfg.n_embd,
                        token_out.data(),
                        sizeof(float) * (size_t)cfg.n_embd);
        }
        return true;
    }
    const int n_hot_stack = storage.gate_up_hot ? (int)storage.gate_up_hot->ne[2]
                          : storage.gate_hot    ? (int)storage.gate_hot->ne[2]
                          : 0;
    const int n_cold_stack = storage.gate_up_cold ? (int)storage.gate_up_cold->ne[2]
                            : storage.gate_cold    ? (int)storage.gate_cold->ne[2]
                            : 0;
    const bool cold_on_gpu = storage.cold_backend_kind == MoeHybridColdBackend::Gpu;
    // Cold owner None (a cluster rank): every route that survived masking is
    // resident here and there is no second owner, so the whole batch can be
    // packed by expert into ONE graph per layer. Without this a reduced hot
    // stack falls into the sub-batch loop far below, whose size is
    // min(mmq_safe_sub_batch(), prefill limit) = 1 on gfx1151 - one graph per
    // token per layer. Measured on a 1517-token prompt: 25.9 s of FFN against
    // 7.6 s for a single node's whole prefill graph. Expert-major packing is
    // also what keeps the reduced stack off the MMQ full-batch path that
    // mmq_safe_full_batch=false exists to avoid.
    const bool hot_only_expert_major =
        !expert_compute &&
        storage.cold_backend_kind == MoeHybridColdBackend::None &&
        !storage.gate_cold && !storage.gate_up_cold && !storage.down_cold &&
        n_hot_stack > 0 &&
        moe_expert_major_prefill_enabled(n_tokens);
    if (hot_only_expert_major) {
        static std::once_flag logged;
        std::call_once(logged, [n_tokens, n_hot_stack] {
            std::fprintf(stderr,
                         "[hybrid-ffn] hot-only expert-major batch active tokens=%d "
                         "stack=%d (no cold owner)\n",
                         n_tokens, n_hot_stack);
        });
        const auto wall_t0 = HybridClock::now();
        std::string owner_err;
        const bool ok = eval_moe_owner_expert_major_batched(
            gpu_backend, cfg, desc,
            storage.gate_hot, storage.up_hot, storage.down_hot,
            storage.gate_up_hot, storage.hot_local_by_global,
            cur_host, selected_ids, selected_weights, n_tokens,
            /*include_shared=*/false, out, &owner_err,
            cur_backend, gpu_backend,
            /*device_output=*/nullptr, /*device_output_owner=*/nullptr,
            p_hot_alloc, {}, nullptr, storage.hot_lora);
        if (!ok) {
            if (err) *err = owner_err;
            return false;
        }
        if (telemetry) {
            const auto done = HybridClock::now();
            telemetry->hot_us += elapsed_us(wall_t0, done);
            telemetry->ffn_wall_us += elapsed_us(wall_t0, done);
        }
        return true;
    }
    const bool inprocess_expert_major =
        !expert_compute && moe_expert_major_prefill_enabled(n_tokens) &&
        cold_on_gpu && storage.cold_backend &&
        storage.cold_backend != gpu_backend &&
        n_hot_stack > 0 && n_cold_stack > 0 &&
        n_cold_stack < cfg.n_expert;
    if (inprocess_expert_major) {
        static bool logged = false;
        if (!logged) {
            std::fprintf(stderr,
                         "[hybrid-ffn] heterogeneous expert-major prefill "
                         "active tokens=%d hot_stack=%d cold_stack=%d\n",
                         n_tokens, n_hot_stack, n_cold_stack);
            logged = true;
        }
        const bool device_join = moe_split_owner_device_join_enabled() &&
            device_outputs && device_outputs->valid() && cur_backend;
        const auto wall_t0 = HybridClock::now();
        MoeDeferredColdJoin * defer =
            device_join && device_outputs->defer && !device_outputs->defer->pending() &&
            device_outputs->defer->input && device_outputs->defer->input_ready &&
            device_outputs->defer->done &&
            device_outputs->defer->input->ne[0] == cfg.n_embd &&
            device_outputs->defer->input->ne[1] >= n_tokens
                ? device_outputs->defer : nullptr;
        // The deferred cold owner's input: a view of the slot's staging tensor
        // on the cold device, filled now on the producer's side stream without
        // touching cold_backend's mutable host state (which a previous band's
        // cold worker may own concurrently).
        struct DeferredCold {
            MoeHybridConfig cfg;
            MoeLayerDesc desc;
            std::vector<int32_t> ids;
            std::vector<float> weights;
            std::vector<float> partial;
            std::string err;
            ggml_context * view_ctx = nullptr;
            ggml_tensor * input = nullptr;
            ~DeferredCold() { if (view_ctx) ggml_free(view_ctx); }
        };
        std::shared_ptr<DeferredCold> deferred;
        if (defer) {
            deferred = std::make_shared<DeferredCold>();
            ggml_init_params vp{};
            vp.mem_size = 2 * ggml_tensor_overhead();
            vp.no_alloc = true;
            deferred->view_ctx = ggml_init(vp);
            const bool use_f16_defer =
                cur_backend && cur_backend->type == GGML_TYPE_F32 && ggml_is_contiguous(cur_backend) &&
                !storage.gate_up_cold && storage.gate_cold && storage.up_cold &&
                storage.gate_cold->type == storage.up_cold->type &&
                desc.ffn_gate_exps_s == 1.0f && desc.ffn_up_exps_s == 1.0f &&
                ggml_backend_cuda_mix_wmma_f16_src1_supported(
                    storage.cold_backend, storage.gate_cold, n_tokens, cfg.n_expert_used);
            ggml_tensor * view = nullptr;
            bool copied = false;
            if (use_f16_defer && deferred->view_ctx) {
                view = ggml_view_tensor(deferred->view_ctx, defer->input);
                if (view) {
                    view->type = GGML_TYPE_F16;
                    view->ne[0] = cfg.n_embd;
                    view->ne[1] = n_tokens;
                    view->ne[2] = 1;
                    view->ne[3] = 1;
                    view->nb[0] = sizeof(ggml_fp16_t);
                    view->nb[1] = (size_t) cfg.n_embd * sizeof(ggml_fp16_t);
                    view->nb[2] = view->nb[1] * (size_t) n_tokens;
                    view->nb[3] = view->nb[2];
                    if (ggml_backend_view_init(view) == GGML_STATUS_SUCCESS &&
                        ggml_backend_cuda_copy_f32_to_f16_async_side_event(
                            gpu_backend, storage.cold_backend, cur_backend, view,
                            defer->input_ready)) {
                        copied = true;
                    }
                }
            }
            if (!copied) {
                view = deferred->view_ctx
                    ? ggml_view_2d(deferred->view_ctx, defer->input, cfg.n_embd, n_tokens,
                                   defer->input->nb[1], 0)
                    : nullptr;
                copied = view && ggml_backend_view_init(view) == GGML_STATUS_SUCCESS &&
                    ggml_backend_cuda_copy_tensor_async_side_event(
                        gpu_backend, storage.cold_backend, cur_backend, view,
                        defer->input_ready);
            }
            if (copied) {
                deferred->input = view;
            } else {
                defer = nullptr;  // no staging copy: join in this call
            }
        }
        // A cold owner joined in this call still runs behind a pending one:
        // one owner at a time drives the cold device.
        if (!defer && device_outputs && device_outputs->defer && device_outputs->defer->after &&
            device_outputs->defer->after->pending()) {
            device_outputs->defer->after->future.wait();
        }
        if (defer) {
            auto ctx = deferred;
            ctx->cfg = cfg;
            ctx->desc = desc;
            const size_t n_routes = (size_t) n_tokens * (size_t) cfg.n_expert_used;
            ctx->ids.assign(selected_ids, selected_ids + n_routes);
            ctx->weights.assign(selected_weights, selected_weights + n_routes);
            MoeHybridLayerStorage * st = &storage;
            ggml_tensor * cold_dst = device_outputs->cold;
            ggml_backend_t cold_dst_owner = device_outputs->backend;
            const bool eager = heterogeneous_prefill_eager_enabled(p_cold_alloc != nullptr);
            const int n_tok = n_tokens;
            const std::shared_future<bool> after =
                defer->after && defer->after->pending() ? defer->after->future
                                                        : std::shared_future<bool>{};
            ggml_backend_event_t input_ready_ev = defer->input_ready;
            ggml_backend_event_t done = defer->done;
            defer->future = std::async(std::launch::async,
                [ctx, st, cold_dst, cold_dst_owner, p_cold_alloc, eager, n_tok, after, input_ready_ev, done]() {
                    if (after.valid() && !after.get()) {
                        ctx->err = "the preceding cold owner failed";
                        return false;
                    }
                    bool ok = false;
                    try {
                        // Now the sole host owner of `st->cold_backend`: install
                        // the stream wait on the producer's side-copy completion event.
                        ggml_backend_event_wait(st->cold_backend, input_ready_ev);
                        ScopedCudaGraphOverrides graph_scope(eager);
                        ok = eval_moe_owner_expert_major_batched(
                            st->cold_backend, ctx->cfg, ctx->desc,
                            st->gate_cold, st->up_cold, st->down_cold,
                            st->gate_up_cold, st->cold_local_by_global,
                            /*cur_host=*/nullptr, ctx->ids.data(), ctx->weights.data(), n_tok,
                            /*include_shared=*/false, ctx->partial, &ctx->err,
                            ctx->input, st->cold_backend, cold_dst, cold_dst_owner,
                            p_cold_alloc, /*input_ready=*/{}, done, st->cold_lora);
                    } catch (...) {
                        ctx->err = "deferred cold owner threw";
                        ok = false;
                    }
                    return ok;
                }).share();
            defer->keep = ctx;
            defer->err = &ctx->err;
            const auto hot_t0 = HybridClock::now();
            std::string hot_err_text;
            const bool hot_ok = eval_moe_owner_expert_major_batched(
                gpu_backend, cfg, desc,
                storage.gate_hot, storage.up_hot, storage.down_hot,
                storage.gate_up_hot, storage.hot_local_by_global,
                cur_host, selected_ids, selected_weights, n_tokens,
                /*include_shared=*/true, unused_host_partial(), &hot_err_text,
                cur_backend, gpu_backend,
                device_outputs->hot, device_outputs->backend,
                p_hot_alloc, {}, nullptr, storage.hot_lora);
            if (!hot_ok) {
                std::string cold_err_text;
                defer->wait(&cold_err_text);
                if (err) *err = "hot owner failed (pipelined): " + hot_err_text;
                return false;
            }
            out.clear();
            if (telemetry) {
                const auto hot_t1 = HybridClock::now();
                telemetry->hot_us += elapsed_us(hot_t0, hot_t1);
                telemetry->ffn_wall_us += elapsed_us(wall_t0, hot_t1);
            }
            return true;
        }
        std::vector<float> hot_partial;
        std::vector<float> cold_partial;
        std::string hot_err;
        std::string cold_err;
        const auto cold_t0 = HybridClock::now();
        // Always synchronize the input-copy handoff when cur_backend is on
        // gpu_backend so the cold worker finishes touching gpu_backend's host
        // context (side-stream init / peer-copy flush) before the primary thread
        // launches hot compute on gpu_backend.
        const bool wait_for_cold_input =
            (cur_backend != nullptr) ||
            moe_cold_input_first_policy_enabled(
                cur_backend != nullptr, cold_input_first_enabled(),
                batched_peer_copies_enabled());
        std::unique_ptr<MoeInputReady> cold_input_ready;
        std::function<void()> signal_cold_input;
        std::future<bool> cold_future;
        if (wait_for_cold_input) {
            cold_input_ready = std::make_unique<MoeInputReady>(true);
            signal_cold_input = [&]() { cold_input_ready->signal(); };
            cold_future = launch_moe_input_ready_worker(*cold_input_ready, [&]() {
                ScopedCudaGraphOverrides graph_scope(
                    heterogeneous_prefill_eager_enabled(
                        p_cold_alloc != nullptr));
                return eval_moe_owner_expert_major_batched(
                    storage.cold_backend, cfg, desc,
                    storage.gate_cold, storage.up_cold, storage.down_cold,
                    storage.gate_up_cold, storage.cold_local_by_global,
                    cur_host, selected_ids, selected_weights, n_tokens,
                    /*include_shared=*/false, cold_partial, &cold_err,
                    cur_backend, gpu_backend,
                    device_join ? device_outputs->cold : nullptr,
                    device_join ? device_outputs->backend : nullptr,
                    p_cold_alloc, signal_cold_input, nullptr, storage.cold_lora);
            });
            cold_input_ready->wait();
        } else {
            // Preserve the parent worker and call shape when the scheduling
            // optimization is disabled.
            cold_future = std::async(std::launch::async, [&]() {
                ScopedCudaGraphOverrides graph_scope(
                    heterogeneous_prefill_eager_enabled(
                        p_cold_alloc != nullptr));
                return eval_moe_owner_expert_major_batched(
                    storage.cold_backend, cfg, desc,
                    storage.gate_cold, storage.up_cold, storage.down_cold,
                    storage.gate_up_cold, storage.cold_local_by_global,
                    cur_host, selected_ids, selected_weights, n_tokens,
                    /*include_shared=*/false, cold_partial, &cold_err,
                    cur_backend, gpu_backend,
                    device_join ? device_outputs->cold : nullptr,
                    device_join ? device_outputs->backend : nullptr,
                    p_cold_alloc, {}, nullptr, storage.cold_lora);
            });
        }
        const auto hot_t0 = HybridClock::now();
        const bool hot_ok = eval_moe_owner_expert_major_batched(
            gpu_backend, cfg, desc,
            storage.gate_hot, storage.up_hot, storage.down_hot,
            storage.gate_up_hot, storage.hot_local_by_global,
            cur_host, selected_ids, selected_weights, n_tokens,
            /*include_shared=*/true, hot_partial, &hot_err,
            cur_backend, gpu_backend,
            device_join ? device_outputs->hot : nullptr,
            device_join ? device_outputs->backend : nullptr,
            p_hot_alloc, {}, nullptr, storage.hot_lora);
        const auto hot_t1 = HybridClock::now();
        const bool cold_ok = cold_future.get();
        const auto done = HybridClock::now();
        if (!hot_ok || !cold_ok) {
            if (err) {
                *err = !hot_ok ? hot_err : cold_err;
            }
            return false;
        }
        if (!device_join) {
            const size_t total = (size_t)cfg.n_embd * (size_t)n_tokens;
            out.resize(total);
            for (size_t i = 0; i < total; ++i) {
                out[i] = hot_partial[i] + cold_partial[i];
            }
        } else {
            out.clear();
        }
        if (telemetry) {
            telemetry->hot_us += elapsed_us(hot_t0, hot_t1);
            telemetry->cold_us += elapsed_us(cold_t0, done);
            telemetry->ffn_wall_us += elapsed_us(wall_t0, done);
        }
        return true;
    }

    // A prefill-only full secondary stack keeps that owner on its qualified
    // full-stack MUL_MAT_ID path. Do not pair it with hundreds of q<=4 primary
    // sub-batches: pack the primary routes by expert and launch one owner graph
    // instead. The primary-local map takes priority in the core evaluator, so
    // skip_hot makes the duplicated secondary stack evaluate its routes only.
    const bool inprocess_full_cold_hot_expert_major =
        !expert_compute && moe_expert_major_prefill_enabled(n_tokens) &&
        cold_on_gpu && storage.cold_backend &&
        storage.cold_backend != gpu_backend &&
        n_hot_stack > 0 && n_cold_stack == cfg.n_expert;
    if (inprocess_full_cold_hot_expert_major) {
        const bool device_join =
            device_outputs && device_outputs->valid() && cur_backend;
        static bool logged = false;
        if (!logged) {
            std::fprintf(stderr,
                         "[hybrid-ffn] full-secondary MMID batch + "
                         "expert-major primary prefill active tokens=%d "
                         "primary_stack=%d\n",
                         n_tokens, n_hot_stack);
            logged = true;
        }

        const auto wall_t0 = HybridClock::now();
        std::vector<float> hot_partial;
        std::vector<float> cold_partial;
        std::string hot_err;
        std::string cold_err;

        bool has_cold_routes = false;
        const size_t route_count =
            (size_t)n_tokens * (size_t)cfg.n_expert_used;
        for (size_t i = 0; i < route_count; ++i) {
            const int32_t global = selected_ids[i];
            if (global < 0 ||
                global >= (int32_t)storage.hot_local_by_global.size() ||
                global >= (int32_t)storage.cold_local_by_global.size()) {
                continue;
            }
            if (storage.hot_local_by_global[(size_t)global] < 0 &&
                storage.cold_local_by_global[(size_t)global] >= 0) {
                has_cold_routes = true;
                break;
            }
        }

        std::future<bool> cold_future;
        bool cold_ok = true;
        if (!has_cold_routes) {
            const size_t total = (size_t)cfg.n_embd * (size_t)n_tokens;
            if (device_join) {
                ggml_backend_tensor_memset(
                    device_outputs->cold, 0, 0, ggml_nbytes(device_outputs->cold));
            } else {
                cold_partial.assign(total, 0.0f);
            }
        }

        const auto cold_t0 = HybridClock::now();
        auto eval_cold = [&]() {
            ScopedCudaGraphOverrides graph_scope(
                heterogeneous_prefill_eager_enabled(
                    p_cold_alloc != nullptr));
            return eval_moe_hybrid_ffn_batched_core(
                gpu_backend, cpu_backend, cfg, desc, storage,
                cur_host, selected_ids, selected_weights,
                n_tokens, cold_partial, &cold_err,
                nullptr, p_cold_alloc, nullptr, nullptr, nullptr,
                /*skip_cold=*/false, /*skip_hot=*/true, cur_backend,
                device_join ? device_outputs->cold : nullptr,
                device_join ? device_outputs->backend : nullptr);
        };
        const bool parallel_owners = full_cold_parallel_enabled();
        if (has_cold_routes) {
            if (parallel_owners) {
                cold_future =
                    std::async(std::launch::async, eval_cold);
            } else {
                cold_ok = eval_cold();
            }
        }

        const auto hot_t0 = HybridClock::now();
        const bool hot_ok = eval_moe_owner_expert_major_batched(
            gpu_backend, cfg, desc,
            storage.gate_hot, storage.up_hot, storage.down_hot,
            storage.gate_up_hot, storage.hot_local_by_global,
            cur_host, selected_ids, selected_weights, n_tokens,
            /*include_shared=*/true, hot_partial, &hot_err,
            cur_backend, gpu_backend,
            device_join ? device_outputs->hot : nullptr,
            device_join ? device_outputs->backend : nullptr,
            p_hot_alloc, {}, nullptr, storage.hot_lora);
        const auto hot_t1 = HybridClock::now();
        if (has_cold_routes && parallel_owners) {
            cold_ok = cold_future.get();
        }
        const auto done = HybridClock::now();
        if (!hot_ok || !cold_ok) {
            if (err) *err = !hot_ok ? hot_err : cold_err;
            return false;
        }

        if (!device_join) {
            const size_t total = (size_t)cfg.n_embd * (size_t)n_tokens;
            out.resize(total);
            for (size_t i = 0; i < total; ++i) {
                out[i] = hot_partial[i] + cold_partial[i];
            }
        } else {
            out.clear();
        }
        if (telemetry) {
            telemetry->hot_us += elapsed_us(hot_t0, hot_t1);
            telemetry->cold_us += elapsed_us(cold_t0, done);
            telemetry->ffn_wall_us += elapsed_us(wall_t0, done);
        }
        return true;
    }

    const int hot_sub_batch =
        std::min(mmq_safe_sub_batch(), moe_hybrid_prefill_hot_sub_batch_limit());
    if (!mmq_full_batch_ok(cfg, n_tokens)
        && ((n_hot_stack > 0 && n_hot_stack < cfg.n_expert) ||
            (cold_on_gpu && n_cold_stack > 0 && n_cold_stack < cfg.n_expert))
        && n_tokens > hot_sub_batch) {
        const int n_embd = cfg.n_embd;
        const int n_used = cfg.n_expert_used;
        out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
        const bool remote_cold_full_batch =
            expert_compute && expert_layer &&
            parse_moe_expert_compute_ipc_mode() == MoeExpertComputeIpcMode::Batched;
        // The in-process heterogeneous path may own a nearly full secondary
        // stack and a small primary stack. A full reduced-stack MMQ is
        // pathological for the small side, but stable once the secondary
        // covers most experts and the prompt supplies enough rows. Run that
        // secondary batch while retaining q<=4 MMVQ slices for primary/shared
        // work.
        const bool inprocess_cold_full_batch =
            !expert_compute && cold_on_gpu &&
            storage.cold_backend && storage.cold_backend != gpu_backend &&
            n_cold_stack * 4 >= cfg.n_expert * 3 && n_tokens >= 64;
        if (remote_cold_full_batch || inprocess_cold_full_batch) {
            std::vector<float> hot_partial((size_t)n_embd * (size_t)n_tokens, 0.0f);
            std::vector<float> cold_partial;
            std::string cold_err;
            const auto cold_t0 = HybridClock::now();
            auto cold_future = std::async(std::launch::async, [&]() {
                ScopedCudaGraphOverrides graph_scope(
                    heterogeneous_prefill_eager_enabled(
                        p_cold_alloc != nullptr));
                if (remote_cold_full_batch) {
                    return eval_moe_hybrid_remote_cold_batched(
                        cfg, storage, cur_host, selected_ids, selected_weights,
                        n_tokens, cold_partial, &cold_err,
                        expert_compute, expert_layer);
                }
                return eval_moe_hybrid_ffn_batched_core(
                    gpu_backend, cpu_backend, cfg, desc, storage,
                    cur_host, selected_ids, selected_weights,
                    n_tokens, cold_partial, &cold_err,
                    nullptr, p_cold_alloc, nullptr, nullptr, nullptr,
                    /*skip_cold=*/false, /*skip_hot=*/true);
            });

            std::vector<float> sub_out;
            bool hot_ok = true;
            for (int t0 = 0; t0 < n_tokens; t0 += hot_sub_batch) {
                const int tc = std::min(hot_sub_batch, n_tokens - t0);
                if (!eval_moe_hybrid_ffn_batched_core(
                        gpu_backend, cpu_backend, cfg, desc, storage,
                        cur_host + (size_t)t0 * (size_t)n_embd,
                        selected_ids + (size_t)t0 * (size_t)n_used,
                        selected_weights + (size_t)t0 * (size_t)n_used,
                        tc, sub_out, err, p_hot_alloc, p_cold_alloc,
                        expert_compute, expert_layer, nullptr, /*skip_cold=*/true)) {
                    hot_ok = false;
                    break;
                }
                std::memcpy(hot_partial.data() + (size_t)t0 * (size_t)n_embd,
                            sub_out.data(),
                            sizeof(float) * (size_t)n_embd * (size_t)tc);
            }

            const bool cold_ok = cold_future.get();
            if (!hot_ok) return false;
            if (!cold_ok) {
                if (err && !cold_err.empty()) *err = cold_err;
                return false;
            }
            if (telemetry) telemetry->cold_us += elapsed_us(cold_t0, HybridClock::now());
            const size_t total_floats = (size_t)n_embd * (size_t)n_tokens;
            for (size_t i = 0; i < total_floats; ++i) {
                out[i] = hot_partial[i] + cold_partial[i];
            }
            return true;
        }
        std::vector<float> sub_out;
        for (int t0 = 0; t0 < n_tokens; t0 += hot_sub_batch) {
            const int tc = std::min(hot_sub_batch, n_tokens - t0);
            MoeHybridFfnTelemetry sub_tel;
            if (!eval_moe_hybrid_ffn_batched_core(
                    gpu_backend, cpu_backend, cfg, desc, storage,
                    cur_host + (size_t)t0 * (size_t)n_embd,
                    selected_ids + (size_t)t0 * (size_t)n_used,
                    selected_weights + (size_t)t0 * (size_t)n_used,
                    tc, sub_out, err, p_hot_alloc, p_cold_alloc,
                    expert_compute, expert_layer,
                    telemetry ? &sub_tel : nullptr)) {
                return false;
            }
            if (telemetry) {
                telemetry->ffn_wall_us += sub_tel.ffn_wall_us;
                telemetry->partition_us += sub_tel.partition_us;
                telemetry->hot_us += sub_tel.hot_us;
                telemetry->cold_us += sub_tel.cold_us;
                telemetry->combine_us += sub_tel.combine_us;
                telemetry->hot_graph_build_us += sub_tel.hot_graph_build_us;
                telemetry->hot_input_us += sub_tel.hot_input_us;
                telemetry->hot_compute_us += sub_tel.hot_compute_us;
                telemetry->hot_read_us += sub_tel.hot_read_us;
                telemetry->cold_graph_build_us += sub_tel.cold_graph_build_us;
                telemetry->cold_input_us += sub_tel.cold_input_us;
                telemetry->cold_compute_us += sub_tel.cold_compute_us;
                telemetry->cold_read_us += sub_tel.cold_read_us;
                telemetry->hot_graph_builds += sub_tel.hot_graph_builds;
                telemetry->hot_graph_hits += sub_tel.hot_graph_hits;
                telemetry->cold_graph_builds += sub_tel.cold_graph_builds;
                telemetry->cold_graph_hits += sub_tel.cold_graph_hits;
                telemetry->hot_selected += sub_tel.hot_selected;
                telemetry->cold_selected += sub_tel.cold_selected;
            }
            std::memcpy(out.data() + (size_t)t0 * (size_t)n_embd,
                        sub_out.data(),
                        sizeof(float) * (size_t)n_embd * (size_t)tc);
        }
        return true;
    }
    return eval_moe_hybrid_ffn_batched_core(
        gpu_backend, cpu_backend, cfg, desc, storage,
        cur_host, selected_ids, selected_weights, n_tokens, out, err,
        p_hot_alloc, p_cold_alloc, expert_compute, expert_layer, telemetry);
}

void ResidualCombineGraph::free() {
    if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    gf = nullptr;
    residual_in = nullptr;
    hot_in = nullptr;
    cold_in = nullptr;
    output = nullptr;
}

void ResidualCombineGraph::destroy() {
    free();
}

bool build_residual_combine_graph(ResidualCombineGraph & out, ggml_backend_t backend, int n_embd) {
    out.free();

    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.residual_in = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
    ggml_set_input(out.residual_in);
    out.hot_in = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
    ggml_set_input(out.hot_in);
    out.cold_in = ggml_new_tensor_1d(out.ctx, GGML_TYPE_F32, n_embd);
    ggml_set_input(out.cold_in);

    // output = residual + hot + cold
    ggml_tensor * sum = ggml_add(out.ctx, out.residual_in, out.hot_in);
    out.output = ggml_add(out.ctx, sum, out.cold_in);
    ggml_set_output(out.output);

    out.gf = ggml_new_graph_custom(out.ctx, 64, false);
    ggml_build_forward_expand(out.gf, out.output);

    out.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(out.alloc, out.gf)) {
        out.free();
        return false;
    }
    return true;
}

void GpuResidentState::destroy() {
    combine.destroy();
    if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    act_cur = nullptr;
}

bool init_gpu_resident_state(GpuResidentState & out, ggml_backend_t backend, int n_embd) {
    out.destroy();

    ggml_init_params ip{};
    ip.mem_size = 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    out.ctx = ggml_init(ip);
    if (!out.ctx) return false;

    out.act_cur = ggml_new_tensor_3d(out.ctx, GGML_TYPE_F32, n_embd, 1, 1);
    out.buf = ggml_backend_alloc_ctx_tensors(out.ctx, backend);
    if (!out.buf) {
        out.destroy();
        return false;
    }

    if (!build_residual_combine_graph(out.combine, backend, n_embd)) {
        out.destroy();
        return false;
    }

    std::vector<float> zeros((size_t)n_embd, 0.0f);
    ggml_backend_tensor_set(out.combine.cold_in, zeros.data(), 0, sizeof(float) * (size_t)n_embd);

    return true;
}

bool eval_moe_hybrid_ffn_gpu_resident(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    ggml_backend_t                  cpu_backend,
    ggml_tensor *                   ffn_post_gpu,
    ggml_tensor *                   ffn_residual_gpu,
    GpuResidentState &              gpu_state,
    const int32_t *                 selected_ids,
    const float *                   selected_weights,
    int                             n_selected,
    MoeExpertCompute *                expert_compute,
    const MoeExpertLayer *            expert_layer) {

    if (!none_owner_desc_ok(storage, desc, nullptr)) return false;
    const int n_embd = cfg.n_embd;

    // ── Partition into hot/cold ──
    std::vector<int32_t> hot_ids;
    std::vector<float> hot_weights;
    std::vector<int32_t> cold_ids;
    std::vector<float> cold_weights;
    hot_ids.reserve((size_t)n_selected);
    hot_weights.reserve((size_t)n_selected);

    for (int i = 0; i < n_selected; ++i) {
        const int32_t gid = selected_ids[i];
        if (gid < 0 && (storage.cold_backend_kind == MoeHybridColdBackend::None ||
                        storage.foreign_routes)) continue;
        if (gid < 0 || gid >= (int32_t)storage.hot_local_by_global.size()) return false;
        const int32_t hot_local = storage.hot_local_by_global[(size_t)gid];
        if (hot_local >= 0) {
            hot_ids.push_back(hot_local);
            hot_weights.push_back(selected_weights[i]);
        } else {
            const int32_t cold_local = storage.cold_local_by_global[(size_t)gid];
            if (cold_local >= 0) {
                cold_ids.push_back(cold_local);
                cold_weights.push_back(selected_weights[i]);
            }
        }
    }

    const int n_hot = (int)hot_ids.size();
    const bool has_hot = (n_hot > 0);
    const bool has_shared = (desc.ffn_up_shexp && desc.ffn_gate_shexp && desc.ffn_down_shexp);
    const bool has_cold = !cold_ids.empty();
    const int n_cold = (int)cold_ids.size();

    // ── GPU-remap fast path (laguna): fold residual + hot-routed + shared into a
    // single cached GPU graph that consumes the router's expert ids directly
    // (cold experts masked to 0 via valid_lut). Removes the separate per-layer
    // residual-combine graph_compute and the host hot/cold partition for the GPU
    // path. Cold experts (rare under realistic placement) are added on CPU after.
    // IEEE add is commutative, so this is bit-exact vs the split+combine path.
    static const bool kLagunaGpuRemap = (std::getenv("LUCE_LAGUNA_GPU_REMAP") != nullptr);
    if (kLagunaGpuRemap) {
        // Reactive bounded expert cache: pull selected cold experts into spare
        // GPU slots (LRU evict) so the unified GPU FFN serves them on-die. After
        // warmup the working set is resident and the CPU cold path is rarely taken.
        static const bool kCache = (std::getenv("LUCE_LAGUNA_EXPERT_CACHE") != nullptr);
        if (kCache && storage.cache_slots > 0) {
            for (int i = 0; i < n_selected; ++i)
                moe_hybrid_cache_swap_in(storage, selected_ids[i], gpu_backend);
        }
        // Cold residue after caching (equals the original cold set when disabled).
        std::vector<int32_t> cache_cold_ids; std::vector<float> cache_cold_w;
        for (int i = 0; i < n_selected; ++i) {
            const int32_t g = selected_ids[i];
            if (g < 0 || g >= (int)storage.hot_local_by_global.size()) continue;
            if (storage.hot_local_by_global[(size_t)g] < 0) {
                const int32_t cl = storage.cold_local_by_global[(size_t)g];
                if (cl >= 0) { cache_cold_ids.push_back(cl); cache_cold_w.push_back(selected_weights[i]); }
            }
        }
        const bool has_cold2 = !cache_cold_ids.empty();
        const int n_cold2 = (int)cache_cold_ids.size();
        if (!storage.hot_graph.valid() || storage.hot_graph.n_hot != n_selected ||
            !storage.hot_graph.global_ids) {
            build_cached_hot_graph(storage.hot_graph, gpu_backend,
                                   storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
                                   desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                   desc, n_embd, cfg.n_ff_exp, n_selected,
                                   CachedHotGraphOptions{cfg.swiglu_clamp, true, cfg.n_expert, cfg.mixed_mmq_policy, storage.hot_lora});
        }
        if (!storage.hot_graph.valid() || !storage.hot_graph.global_ids ||
            !storage.hot_graph.hot_local_lut || !storage.hot_graph.valid_lut ||
            !storage.hot_graph.residual_in) {
            return false;
        }
        {
            std::vector<int32_t> lut((size_t)cfg.n_expert);
            std::vector<float>   vlut((size_t)cfg.n_expert);
            for (int e = 0; e < cfg.n_expert; ++e) {
                const int32_t l = storage.hot_local_by_global[(size_t)e];
                lut[(size_t)e]  = (l >= 0) ? l : 0;
                vlut[(size_t)e] = (l >= 0) ? 1.0f : 0.0f;
            }
            ggml_backend_tensor_set(storage.hot_graph.hot_local_lut, lut.data(), 0,
                                    sizeof(int32_t) * (size_t)cfg.n_expert);
            ggml_backend_tensor_set(storage.hot_graph.valid_lut, vlut.data(), 0,
                                    sizeof(float) * (size_t)cfg.n_expert);
        }
        ggml_backend_tensor_copy(ffn_post_gpu, storage.hot_graph.inp);
        ggml_backend_tensor_copy(ffn_residual_gpu, storage.hot_graph.residual_in);
        ggml_backend_tensor_set(storage.hot_graph.global_ids, selected_ids, 0,
                                sizeof(int32_t) * (size_t)n_selected);
        ggml_backend_tensor_set(storage.hot_graph.raw_weights, selected_weights, 0,
                                sizeof(float) * (size_t)n_selected);
        if (ggml_backend_graph_compute(gpu_backend, storage.hot_graph.gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        if (!has_cold2) {
            ggml_backend_tensor_copy(storage.hot_graph.output, gpu_state.act_cur);
            return true;
        }
        std::vector<float> post_host((size_t)n_embd);
        ggml_backend_tensor_get(ffn_post_gpu, post_host.data(), 0, sizeof(float) * (size_t)n_embd);
        std::vector<float> cold_res((size_t)n_embd);
        if (expert_compute && expert_layer) {
            if (!expert_compute->compute(*expert_layer, post_host.data(),
                                       cache_cold_ids.data(), cache_cold_w.data(),
                                       n_cold2, n_embd, cfg.n_ff_exp,
                                       cold_res.data())) {
                return false;
            }
        } else {
            if (!storage.cold_graph.valid() || storage.cold_graph.n_hot != n_cold2) {
                build_cached_cold_graph(storage.cold_graph, cpu_backend,
                                        storage.gate_cold, storage.up_cold, storage.down_cold, storage.gate_up_cold,
                                        desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                        n_embd, cfg.n_ff_exp, n_cold2, cfg.swiglu_clamp, cfg.mixed_mmq_policy,
                                        storage.cold_lora);
            }
            if (!storage.cold_graph.valid() || storage.cold_graph.n_hot != n_cold2) return false;
            ggml_backend_tensor_set(storage.cold_graph.inp, post_host.data(), 0, sizeof(float) * (size_t)n_embd);
            ggml_backend_tensor_set(storage.cold_graph.ids, cache_cold_ids.data(), 0, sizeof(int32_t) * (size_t)n_cold2);
            ggml_backend_tensor_set(storage.cold_graph.weights, cache_cold_w.data(), 0, sizeof(float) * (size_t)n_cold2);
            if (ggml_backend_graph_compute(cpu_backend, storage.cold_graph.gf) != GGML_STATUS_SUCCESS) return false;
            ggml_backend_tensor_get(storage.cold_graph.output, cold_res.data(), 0, sizeof(float) * (size_t)n_embd);
        }
        std::vector<float> hot_res((size_t)n_embd);
        ggml_backend_tensor_get(storage.hot_graph.output, hot_res.data(), 0, sizeof(float) * (size_t)n_embd);
        for (int i = 0; i < n_embd; ++i) hot_res[(size_t)i] += cold_res[(size_t)i];
        ggml_backend_tensor_set(gpu_state.act_cur, hot_res.data(), 0, sizeof(float) * (size_t)n_embd);
        return true;
    }

    // ── GPU→GPU: copy residual to combine input ──
    ggml_backend_tensor_copy(ffn_residual_gpu, gpu_state.combine.residual_in);

    // ── Prepare hot graph input via GPU→GPU copy ──
    bool hot_async_launched = false;
    if (has_hot || has_shared) {
        if (!storage.hot_graph.valid() || storage.hot_graph.n_hot != n_hot) {
            build_cached_hot_graph(storage.hot_graph, gpu_backend,
                                   storage.gate_hot, storage.up_hot, storage.down_hot, storage.gate_up_hot,
                                   desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                   desc, n_embd, cfg.n_ff_exp, n_hot,
                                   CachedHotGraphOptions{cfg.swiglu_clamp, false, 0, cfg.mixed_mmq_policy, storage.hot_lora});
        }
        if (storage.hot_graph.valid() && storage.hot_graph.n_hot == n_hot) {
            // GPU→GPU copy: ffn_post → hot_graph.inp (no PCIe!)
            ggml_backend_tensor_copy(ffn_post_gpu, storage.hot_graph.inp);
            if (storage.hot_graph.ids && has_hot) {
                ggml_backend_tensor_set(storage.hot_graph.ids, hot_ids.data(), 0,
                                        sizeof(int32_t) * (size_t)n_hot);
            }
            if (storage.hot_graph.weights && has_hot) {
                ggml_backend_tensor_set(storage.hot_graph.weights, hot_weights.data(), 0,
                                        sizeof(float) * (size_t)n_hot);
            }
        }
    }

    ggml_backend_t cold_backend = storage.cold_backend ? storage.cold_backend : cpu_backend;
    const bool cold_on_gpu = storage.cold_backend_kind == MoeHybridColdBackend::Gpu &&
                             cold_backend == gpu_backend;

    // ── If CPU cold is needed, read ffn_post before launching hot async ──
    std::vector<float> post_host;
    if (has_cold && !cold_on_gpu) {
        post_host.resize((size_t)n_embd);
        ggml_backend_tensor_get(ffn_post_gpu, post_host.data(), 0, sizeof(float) * (size_t)n_embd);
    }

    // ── Launch hot async (GPU kernels in flight) ──
    if ((has_hot || has_shared) && storage.hot_graph.valid() && storage.hot_graph.n_hot == n_hot) {
        ggml_backend_graph_compute_async(gpu_backend, storage.hot_graph.gf);
        hot_async_launched = true;
        if (cold_on_gpu) {
            ggml_backend_synchronize(gpu_backend);
        }
    }

    // ── Cold path on selected cold backend ──
    std::vector<float> cold_result;
    if (has_cold) {
        if (expert_compute && expert_layer && !cold_on_gpu) {
            cold_result.resize((size_t)n_embd);
            if (!expert_compute->compute(*expert_layer, post_host.data(),
                                       cold_ids.data(), cold_weights.data(),
                                       n_cold, n_embd, cfg.n_ff_exp,
                                       cold_result.data())) {
                if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
                return false;
            }
        } else {
            if (!storage.down_cold) {
                if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
                return false;
            }
            if (!storage.cold_graph.valid() || storage.cold_graph.n_hot != n_cold) {
                build_cached_cold_graph(storage.cold_graph, cold_backend,
                                        storage.gate_cold, storage.up_cold, storage.down_cold, storage.gate_up_cold,
                                        desc.ffn_gate_exps_s, desc.ffn_up_exps_s, desc.ffn_down_exps_s, desc.ffn_gate_up_exps_s,
                                        n_embd, cfg.n_ff_exp, n_cold, cfg.swiglu_clamp, cfg.mixed_mmq_policy,
                                        storage.cold_lora);
            }
            if (!storage.cold_graph.valid() || storage.cold_graph.n_hot != n_cold) {
                if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
                return false;
            }
            if (cold_on_gpu) {
                ggml_backend_tensor_copy(ffn_post_gpu, storage.cold_graph.inp);
            } else {
                ggml_backend_tensor_set(storage.cold_graph.inp, post_host.data(), 0,
                                        sizeof(float) * (size_t)n_embd);
            }
            ggml_backend_tensor_set(storage.cold_graph.ids, cold_ids.data(), 0,
                                    sizeof(int32_t) * (size_t)n_cold);
            ggml_backend_tensor_set(storage.cold_graph.weights, cold_weights.data(), 0,
                                    sizeof(float) * (size_t)n_cold);
            auto st = ggml_backend_graph_compute(cold_backend, storage.cold_graph.gf);
            if (st != GGML_STATUS_SUCCESS) {
                if (hot_async_launched) ggml_backend_synchronize(gpu_backend);
                return false;
            }
            if (!cold_on_gpu) {
                cold_result.resize((size_t)n_embd);
                ggml_backend_tensor_get(storage.cold_graph.output, cold_result.data(), 0,
                                        sizeof(float) * (size_t)n_embd);
            }
        }
    }

    // ── Sync hot graph and copy output to combine.hot_in ──
    if (hot_async_launched) {
        ggml_backend_synchronize(gpu_backend);
        // GPU→GPU: hot output → combine.hot_in
        ggml_backend_tensor_copy(storage.hot_graph.output, gpu_state.combine.hot_in);
    } else {
        std::vector<float> zeros((size_t)n_embd, 0.0f);
        ggml_backend_tensor_set(gpu_state.combine.hot_in, zeros.data(), 0,
                                sizeof(float) * (size_t)n_embd);
    }

    // ── Upload/copy cold result (or zeros) to combine.cold_in ──
    if (has_cold) {
        if (cold_on_gpu) {
            ggml_backend_tensor_copy(storage.cold_graph.output, gpu_state.combine.cold_in);
        } else {
            ggml_backend_tensor_set(gpu_state.combine.cold_in, cold_result.data(), 0,
                                    sizeof(float) * (size_t)n_embd);
        }
    } else {
        std::vector<float> zeros((size_t)n_embd, 0.0f);
        ggml_backend_tensor_set(gpu_state.combine.cold_in, zeros.data(), 0,
                                sizeof(float) * (size_t)n_embd);
    }

    // ── Compute residual combine on GPU: output = residual + hot + cold ──
    auto st = ggml_backend_graph_compute(gpu_backend, gpu_state.combine.gf);
    if (st != GGML_STATUS_SUCCESS) return false;

    // ── Copy combine output to persistent act_cur (GPU→GPU) ──
    ggml_backend_tensor_copy(gpu_state.combine.output, gpu_state.act_cur);

    return true;
}

// ── Shared expert only ──
// Cluster expert-parallel evaluates the routed partial without the shared
// expert (the MoeLayerDesc handed to the routed path has the shexp tensors
// cleared), all-reduces it, and adds this locally computed term afterwards.
// The graph is cached per n_tokens in storage.shared_batched_graph, which
// release_graph_caches() already frees.
bool eval_moe_shared_expert_batched(
    ggml_backend_t                  gpu_backend,
    const MoeHybridConfig &         cfg,
    const MoeLayerDesc &            desc,
    MoeHybridLayerStorage &         storage,
    const float *                   cur_host,
    int                             n_tokens,
    std::vector<float> &            out,
    std::string *                   err) {
    const int n_embd = cfg.n_embd;
    if (n_tokens <= 0) {
        out.clear();
        return true;
    }
    out.assign((size_t)n_embd * (size_t)n_tokens, 0.0f);
    if (!desc.ffn_up_shexp || !desc.ffn_gate_shexp || !desc.ffn_down_shexp) {
        return true;
    }
    if (!cur_host) {
        if (err) *err = "shared expert requires a host activation";
        return false;
    }
    if (!gpu_backend) {
        if (err) *err = "shared expert requires a GPU backend";
        return false;
    }

    CachedHotBatchedGraph & g = storage.shared_batched_graph;
    if (!g.valid() || g.n_tokens != n_tokens) {
        g.free();
        g.n_tokens = n_tokens;
        ggml_init_params ip{};
        ip.mem_size = 4 * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        g.ctx = ggml_init(ip);
        if (!g.ctx) {
            if (err) *err = "shared expert ggml_init failed";
            return false;
        }
        g.inp = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(g.inp);
        g.output = build_shared_expert_subgraph(g.ctx, desc, g.inp, cfg.swiglu_clamp);
        if (!g.output) {
            g.free();
            if (err) *err = "shared expert subgraph build failed";
            return false;
        }
        g.gf = ggml_new_graph_custom(g.ctx, 512, false);
        ggml_set_output(g.output);
        ggml_build_forward_expand(g.gf, g.output);
        g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_backend));
        if (!g.alloc || !ggml_gallocr_alloc_graph(g.alloc, g.gf)) {
            g.free();
            if (err) *err = "shared expert gallocr failed";
            return false;
        }
    }

    ggml_backend_tensor_set(g.inp, cur_host, 0,
                            sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    if (ggml_backend_graph_compute(gpu_backend, g.gf) != GGML_STATUS_SUCCESS) {
        if (err) *err = "shared expert compute failed";
        return false;
    }
    ggml_backend_tensor_get(g.output, out.data(), 0,
                            sizeof(float) * (size_t)n_embd * (size_t)n_tokens);
    return true;
}

}  // namespace luce::common
