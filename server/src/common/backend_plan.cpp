#include "backend_plan_internal.h"

#include "feature_gate.h"
#include "model_capabilities.h"
#include "kv_quant.h"

#include <limits>
#include <utility>

namespace luce::common::detail {

namespace {

BackendPreparationFailure failure(
    BackendPreparationError error,
    std::string message,
    std::vector<std::string> warnings = {}) {
    return {error, std::move(message), std::move(warnings)};
}

PlacementBackend resolve_target_backend(
    const BackendArgs & args,
    PlacementBackend compiled_backend) {
    return args.device.backend == PlacementBackend::Auto
        ? compiled_backend
        : args.device.backend;
}

}  // namespace

BackendPreparation BackendPlanBuilder::resolve(
    BackendArgs args,
    BackendAdmissionContext admission,
    GgufModelInfo model,
    PlacementBackend compiled_backend) {
    if (args.model_path.empty()) {
        return failure(
            BackendPreparationError::InvalidRequest,
            "model_path is empty");
    }

    if (model.arch.empty()) {
        return failure(
            BackendPreparationError::ModelInspection,
            "failed to detect architecture from " + args.model_path);
    }

    if (!arch_is_supported(model.arch)) {
        return failure(
            BackendPreparationError::ModelInspection,
            "unsupported model architecture '" + model.arch + "' in " +
                args.model_path);
    }

    const PlacementBackend target_backend =
        resolve_target_backend(args, compiled_backend);

    // Monolithic qwen35 resolves KV cache element types as part of planning:
    // explicit --cache-type overrides first, then env, then the family
    // default. Other families keep their own env-driven resolution.
    if (model.arch == "qwen35" && !args.device.is_multi_device()) {
        luce::resolve_kv_types(args.cache_type_k, args.cache_type_v,
                                 args.cache_type_k, args.cache_type_v);
    }

    const bool is_muse = (model.arch == "muse_glimmer" || model.arch == "muse-glimmer");
    if (args.kvflash_halo && is_muse) {
        if (args.cache_type_k == GGML_TYPE_COUNT) args.cache_type_k = GGML_TYPE_Q8_0;
        if (args.cache_type_v == GGML_TYPE_COUNT) args.cache_type_v = GGML_TYPE_Q8_0;
    }

    if (args.kvflash_halo && ((model.arch != "qwen35" && !is_muse) || args.device.is_multi_device() ||
            args.device.gpu != 0 || args.cache_type_k != GGML_TYPE_Q8_0 || args.cache_type_v != GGML_TYPE_Q8_0)) {
        return failure(BackendPreparationError::FeatureCompatibility,
            "KVFlash halo requires a single qwen35/muse_glimmer target on hip:0 with Q8_0 K and V");
    }

    if (args.specla_mode && !args.ddtree_tau_explicit) {
        args.ddtree_tau = 6.0f;
    }

    // Preserve the original admission order. Warnings describe what the
    // operator requested, before model-specific SpecLA normalization changes
    // the effective construction request.
    std::string incompatible = check_feature_compatibility(
        args, admission, model.arch, target_backend, compiled_backend);
    if (!incompatible.empty()) {
        return failure(
            BackendPreparationError::FeatureCompatibility,
            std::move(incompatible));
    }

    std::vector<std::string> warnings =
        collect_feature_warnings(args, model.arch);

    if (args.specla_mode) {
        const bool supported =
            model.arch == "qwen35" && !args.device.is_multi_device();
        if (!supported) {
            warnings.push_back(
                "--specla is unavailable for architecture '" + model.arch +
                "' with placement " + placement_device_name(args.device) +
                "; using the architecture's normal decode path");
            args.specla_mode = false;
        } else if (!args.fast_rollback) {
            // The CLI rejects --specla with --no-fast-rollback before
            // admission; this guard covers callers that build BackendArgs
            // directly.
            warnings.push_back(
                "--specla requires fast rollback; using the normal decode "
                "path");
            args.specla_mode = false;
        } else if (!args.draft_path.has_value()) {
            return failure(
                BackendPreparationError::FeatureCompatibility,
                "Qwen3.6 SpecLA requires --draft <path>",
                std::move(warnings));
        } else {
            args.ddtree_mode = true;
            if (admission.kvflash_requested()) {
                warnings.push_back(
                    "--specla is unavailable with KVFlash; using ordinary "
                    "DDTree verification");
                args.specla_mode = false;
            }
        }
        if (!args.specla_mode && !args.ddtree_tau_explicit) {
            args.ddtree_tau = std::numeric_limits<float>::infinity();
        }
    }

    // Validate the exact snapshot construction will consume. This replaces
    // the old factory recheck against a second mutable BackendArgs object.
    incompatible = check_feature_compatibility(
        args, admission, model.arch, target_backend, compiled_backend);
    if (!incompatible.empty()) {
        return failure(
            BackendPreparationError::FeatureCompatibility,
            std::move(incompatible),
            std::move(warnings));
    }

    BackendPlan plan;
    plan.model_.path = std::move(args.model_path);
    plan.model_.mmproj_path = std::move(args.mmproj_path);
    plan.model_.mmproj_device = std::move(args.mmproj_device);
    plan.model_.max_request_images = args.max_request_images;
    plan.model_.ple_path = std::move(args.ple_path);
    plan.model_.loras = std::move(args.loras);
    plan.model_.metadata = std::move(model);

    plan.placement_.target = std::move(args.device);
    plan.placement_.draft = std::move(args.draft_device);
    plan.placement_.remote_draft = std::move(args.remote_draft);
    plan.placement_.remote_target_shard =
        std::move(args.remote_target_shard);
    plan.placement_.expert = std::move(args.expert_device);

    plan.cache_.fa_window = args.fa_window;
    plan.cache_.paged_attention = args.paged_attention;
    plan.cache_.kv_pool_tokens = args.kv_pool_tokens;
    plan.cache_.kv_pool_reserve_bytes = args.kv_pool_reserve_bytes;
    plan.cache_.kvflash_drafter_gpu = args.kvflash_drafter_gpu;
    plan.cache_.kvflash_halo = args.kvflash_halo;
    plan.cache_.pflash_reserve_gpu = args.pflash_reserve_gpu;
    plan.cache_.pflash_reserve_bytes = args.pflash_reserve_bytes;
    plan.cache_.pflash_reserve_bytes_per_token = args.pflash_reserve_bytes_per_token;
    plan.cache_.cache_type_k = args.cache_type_k;
    plan.cache_.cache_type_v = args.cache_type_v;
    plan.cache_.kq_stride_pad = args.kq_stride_pad;
    plan.cache_.draft_swa_window = args.draft_swa_window;
    plan.cache_.draft_ctx_max = args.draft_ctx_max;

    plan.speculation_.draft_path = std::move(args.draft_path);
    plan.speculation_.draft_block_size = args.draft_block_size;
    plan.speculation_.fast_rollback = args.fast_rollback;
    plan.speculation_.seq_verify = args.seq_verify;
    plan.speculation_.specla_mode = args.specla_mode;
    plan.speculation_.specla_top_k = args.specla_top_k;
    plan.speculation_.ddtree_mode = args.ddtree_mode;
    plan.speculation_.ddtree_budget = args.ddtree_budget;
    plan.speculation_.ddtree_temp = args.ddtree_temp;
    plan.speculation_.ddtree_chain_seed = args.ddtree_chain_seed;
    plan.speculation_.ddtree_tau = args.ddtree_tau;
    plan.speculation_.verify_width = args.verify_width;
    plan.speculation_.use_feature_mirror = args.use_feature_mirror;

    plan.execution_.stream_fd = args.stream_fd;
    // Let auto-chunk architectures size the prefill chunk after weights and cache load.
    plan.execution_.chunk =
        arch_supports_auto_chunk(plan.model_.metadata.arch) && !args.chunk_set
            ? 0
            : args.chunk;
    plan.execution_.max_concurrency = args.max_concurrency;
    plan.execution_.prefill_mode = args.ds4_prefill_mode;
    plan.execution_.expert_top_k = args.ds4_expert_top_k;
    plan.execution_.verify_expert_budget = args.verify_expert_budget;
    plan.execution_.fused_decode = args.ds4_fused_decode;
    plan.execution_.fused_verify_f16_kv =
        args.ds4_fused_verify_f16_kv;
    plan.execution_.expert_placement = args.expert_placement;
    plan.execution_.router_bias = args.ds4_router_bias;
    plan.execution_.protected_experts = args.ds4_protected_experts;
    plan.execution_.cluster = args.cluster;

    plan.warnings_ = std::move(warnings);
    return plan;
}

}  // namespace luce::common::detail
