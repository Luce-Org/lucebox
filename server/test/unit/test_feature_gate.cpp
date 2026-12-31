// Unit tests for lightweight backend planning policy.
//
// The plan builder, feature gate, and model_capabilities.h table operate on
// resolved facts. This binary needs no model file, GPU, or backend stack.
// Keeping it separate from test_server_unit keeps policy rules testable in
// seconds rather than behind a full CUDA build.
//
// Build: cmake --build . --target test_feature_gate
// Run:   ./test_feature_gate

#include "CppUnitTestFramework.hpp"
#include "common/draft_block_size.h"
#include "common/feature_gate.h"
#include "common/model_capabilities.h"
#include "common/paged_attention_config.h"
#include "placement/placement_config.h"

#include <climits>
#include <cstdio>
#include <string>
#include <vector>

using namespace CppUnitTestFramework;
using namespace luce::common;

// ── Backend compatibility gate ──────────────────────────────────────────
// One case per rule cluster in check_feature_compatibility(). All resolved
// facts are parameters, so none of this needs a model file or GPU.

namespace {
struct FeatureGateFixture : CommonFixture {
    using CommonFixture::CommonFixture;

static BackendArgs gate_args_hip_deepseek4() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.device.backend = PlacementBackend::Hip;
    args.device.gpu = 0;
    return args;
}

static std::string gate_result(
    const BackendArgs & args,
    const std::string & arch,
    PlacementBackend backend,
    const BackendAdmissionContext & features = {}) {
    return check_feature_compatibility(
        args, features, arch, backend, backend);
}

static std::string gate_result_for_binary(
    const BackendArgs & args,
    const std::string & arch,
    PlacementBackend target_backend,
    PlacementBackend compiled_backend,
    const BackendAdmissionContext & features = {}) {
    return check_feature_compatibility(
        args, features, arch, target_backend, compiled_backend);
}

void test_feature_gate_rejects_undetected_arch() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    CHECK(!gate_result(
        args, "", PlacementBackend::Cuda).empty());
}

void test_feature_gate_requires_compiled_target_backend() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.device.backend = PlacementBackend::Hip;
    CHECK(!gate_result_for_binary(
        args, "qwen35", PlacementBackend::Hip,
        PlacementBackend::Cuda).empty());
}

void test_feature_gate_ipc_options_require_ipc_binary() {
    BackendArgs draft;
    draft.model_path = "/nonexistent/model.gguf";
    draft.remote_draft.work_dir = "/tmp/draft";
    CHECK(!gate_result(
        draft, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs target;
    target.model_path = "/nonexistent/model.gguf";
    target.remote_target_shard.work_dir = "/tmp/target";
    CHECK(!gate_result(
        target, "qwen35", PlacementBackend::Cuda).empty());
}

void test_feature_gate_mixed_draft_placement_requires_ipc() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.draft_path = "/nonexistent/draft.gguf";
    args.device.backend = PlacementBackend::Cuda;
    args.draft_device.backend = PlacementBackend::Hip;

    CHECK(!gate_result(
        args, "qwen35", PlacementBackend::Cuda).empty());

    args.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
    CHECK(gate_result(
        args, "qwen35", PlacementBackend::Cuda).empty());

    args.draft_device.backend = PlacementBackend::Cuda;
    CHECK(!gate_result(
        args, "qwen35", PlacementBackend::Cuda).empty());
}

void test_feature_gate_draft_block_size_requires_local_draft() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.draft_block_size = 8;
    CHECK(!gate_result(args, "qwen35", PlacementBackend::Cuda).empty());

    args.draft_path = "/nonexistent/draft.gguf";
    CHECK(gate_result(args, "qwen35", PlacementBackend::Cuda).empty());

    args.device.backend = PlacementBackend::Cuda;
    args.draft_device.backend = PlacementBackend::Hip;
    args.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
    CHECK(!gate_result(args, "qwen35", PlacementBackend::Cuda).empty());
}

void test_draft_block_size_override_respects_checkpoint_horizon() {
    CHECK(draft_block_size_override_supported(0, 8));
    CHECK(draft_block_size_override_supported(2, 8));
    CHECK(draft_block_size_override_supported(7, 8));
    CHECK(draft_block_size_override_supported(8, 8));
    // Greedy verify keeps output exact at any width, so widening is allowed
    // up to 2x the checkpoint horizon (measured: acceptance extrapolates to
    // 16 on Qwen3.8 DFlash2, step time cliffs past it).
    CHECK(draft_block_size_override_supported(12, 8));
    CHECK(draft_block_size_override_supported(16, 8));
    CHECK(!draft_block_size_override_supported(1, 8));
    CHECK(!draft_block_size_override_supported(17, 8));
    CHECK(!draft_block_size_override_supported(32, 8));
}

void test_feature_gate_pflash_requires_drafter_and_supported_arch() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";

    BackendAdmissionContext features;
    features.pflash_enabled = true;
    CHECK(!gate_result(
        args, "qwen35", PlacementBackend::Cuda, features).empty());

    features.pflash_drafter_configured = true;
    CHECK(gate_result(
        args, "gemma4", PlacementBackend::Cuda, features).empty());

    args.device.backend = PlacementBackend::Cuda;
    args.draft_device.backend = PlacementBackend::Hip;
    args.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
    CHECK(!gate_result(
        args, "gemma4", PlacementBackend::Cuda, features).empty());
    CHECK(gate_result(
        args, "qwen35", PlacementBackend::Cuda, features).empty());
}

void test_feature_gate_ds4_pflash_rejects_layer_split() {
    BackendArgs args = gate_args_hip_deepseek4();
    BackendAdmissionContext features;
    features.pflash_enabled = true;
    features.pflash_drafter_configured = true;
    CHECK(gate_result(args, "deepseek4", PlacementBackend::Hip, features).empty());
    args.device.layer_split_gpus = {0, 1};
    args.device.layer_split_backends = {PlacementBackend::Hip, PlacementBackend::Hip};
    CHECK(!gate_result(args, "deepseek4", PlacementBackend::Hip, features).empty());
    features.pflash_enabled = false;
    CHECK(gate_result(args, "deepseek4", PlacementBackend::Hip, features).empty());
}

void test_feature_gate_validates_target_split_topology() {
    BackendArgs weights;
    weights.model_path = "/nonexistent/model.gguf";
    weights.device.layer_split_weights = {1.0, 1.0};
    CHECK(!gate_result(
        weights, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs mixed;
    mixed.model_path = "/nonexistent/model.gguf";
    CHECK(parse_placement_device_list(
        "cuda:0,hip:0", mixed.device));
    CHECK(!gate_result(
        mixed, "qwen35", PlacementBackend::Cuda).empty());

    mixed.remote_target_shard.ipc_bin = "/usr/bin/target-shard";
    CHECK(gate_result(
        mixed, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs two_boundaries;
    two_boundaries.model_path = "/nonexistent/model.gguf";
    CHECK(parse_placement_device_list(
        "cuda:0,hip:0,cuda:1", two_boundaries.device));
    two_boundaries.remote_target_shard.ipc_bin =
        "/usr/bin/target-shard";
    CHECK(!gate_result(
        two_boundaries, "qwen35", PlacementBackend::Cuda).empty());
}

void test_feature_gate_tensor_parallel_requirements() {
    BackendArgs valid;
    valid.model_path = "/nonexistent/model.gguf";
    CHECK(parse_placement_device_list(
        "cuda:0,cuda:1", valid.device));
    valid.device.split_mode = TargetSplitMode::Tensor;
    CHECK(gate_result(
        valid, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs missing_devices;
    missing_devices.model_path = "/nonexistent/model.gguf";
    missing_devices.device.split_mode = TargetSplitMode::Tensor;
    CHECK(!gate_result(
        missing_devices, "qwen35", PlacementBackend::Cuda).empty());

    CHECK(!gate_result(
        valid, "laguna", PlacementBackend::Cuda).empty());

    BackendArgs hip;
    hip.model_path = "/nonexistent/model.gguf";
    CHECK(parse_placement_device_list("hip:0,hip:1", hip.device));
    hip.device.split_mode = TargetSplitMode::Tensor;
    CHECK(!gate_result(
        hip, "qwen35", PlacementBackend::Hip).empty());

    BackendArgs mixed = valid;
    CHECK(parse_placement_device_list(
        "cuda:0,hip:0", mixed.device));
    mixed.device.split_mode = TargetSplitMode::Tensor;
    CHECK(!gate_result(
        mixed, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs weighted = valid;
    weighted.device.layer_split_weights = {1.0, 1.0};
    CHECK(!gate_result(
        weighted, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs remote = valid;
    remote.remote_target_shard.ipc_bin = "/usr/bin/target-shard";
    CHECK(!gate_result(
        remote, "qwen35", PlacementBackend::Cuda).empty());

    BackendAdmissionContext pflash;
    pflash.pflash_enabled = true;
    pflash.pflash_drafter_configured = true;
    CHECK(!gate_result(
        valid, "qwen35", PlacementBackend::Cuda, pflash).empty());

    BackendArgs draft = valid;
    draft.draft_path = "/nonexistent/draft.gguf";
    CHECK(gate_result(
        draft, "qwen35", PlacementBackend::Cuda).empty());
}

void test_feature_gate_ds4_prefill_requires_deepseek4() {
    BackendArgs args = gate_args_hip_deepseek4();
    args.ds4_prefill_mode_set = true;
    args.ds4_prefill_mode = PrefillAttentionMode::Dense;

    CHECK(!gate_result(
        args, "qwen35", PlacementBackend::Hip).empty());
    CHECK(gate_result(
        args, "deepseek4", PlacementBackend::Hip).empty());
}

void test_feature_gate_approximate_ds4_prefill_requires_local_hip() {
    BackendArgs args = gate_args_hip_deepseek4();
    args.ds4_prefill_mode_set = true;
    args.ds4_prefill_mode = PrefillAttentionMode::Sparse;

    // CUDA has no approximate prefill path.
    CHECK(!gate_result(
        args, "deepseek4", PlacementBackend::Cuda).empty());

    // Neither does the layer-split adapter, even on HIP.
    BackendArgs split = args;
    CHECK(parse_placement_device_list("hip:0,hip:1", split.device));
    CHECK(!gate_result(
        split, "deepseek4", PlacementBackend::Hip).empty());

    // Nor a remote target shard.
    BackendArgs remote = args;
    remote.remote_target_shard.ipc_bin = "/usr/bin/shard";
    CHECK(!gate_result(
        remote, "deepseek4", PlacementBackend::Hip).empty());

    // Single local HIP device is the supported placement.
    CHECK(gate_result(
        args, "deepseek4", PlacementBackend::Hip).empty());

    // Exact prefill is unrestricted.
    BackendArgs exact = gate_args_hip_deepseek4();
    exact.ds4_prefill_mode_set = true;
    exact.ds4_prefill_mode = PrefillAttentionMode::Exact;
    CHECK(gate_result(
        exact, "deepseek4", PlacementBackend::Cuda).empty());
}

void test_feature_gate_ds4_decode_options_require_monolithic_hip() {
    BackendArgs fused = gate_args_hip_deepseek4();
    fused.ds4_fused_decode = true;
    CHECK(!gate_result(
        fused, "deepseek4", PlacementBackend::Cuda).empty());
    CHECK(gate_result(
        fused, "deepseek4", PlacementBackend::Hip).empty());

    BackendArgs f16_kv = gate_args_hip_deepseek4();
    f16_kv.ds4_fused_verify_f16_kv = true;
    CHECK(!gate_result(
        f16_kv, "deepseek4", PlacementBackend::Cuda).empty());
    CHECK(gate_result(
        f16_kv, "deepseek4", PlacementBackend::Hip).empty());

    BackendArgs split_f16_kv = f16_kv;
    split_f16_kv.device.layer_split_gpus = {0, 1};
    CHECK(!gate_result(
        split_f16_kv, "deepseek4", PlacementBackend::Hip).empty());

    BackendArgs topk = gate_args_hip_deepseek4();
    topk.ds4_expert_top_k = 4;
    CHECK(!gate_result(
        topk, "qwen35", PlacementBackend::Hip).empty());
    CHECK(gate_result(
        topk, "deepseek4", PlacementBackend::Hip).empty());

    // Top-k is a model policy in the monolithic backend and is independent of
    // the GPU vendor. Unlike fused decode, mixed CUDA-primary expert
    // placement can therefore use it.
    BackendArgs cuda_topk = topk;
    cuda_topk.device.backend = PlacementBackend::Cuda;
    CHECK(gate_result(
        cuda_topk, "deepseek4", PlacementBackend::Cuda).empty());

    BackendArgs split_topk = topk;
    split_topk.device.layer_split_gpus = {0, 1};
    CHECK(!gate_result(
        split_topk, "deepseek4", PlacementBackend::Hip).empty());
}

// One --expert-placement for every expert tier: a DeepSeek4 owner map on a
// local DeepSeek4, a routing-stats CSV for Qwen3.8-Flash-Next split mode;
// the DeepSeek4 routing files stay DeepSeek4-only.
void test_feature_gate_expert_placement_by_architecture() {
    BackendArgs ds4 = gate_args_hip_deepseek4();
    ds4.expert_placement = "/nonexistent/placement.json";
    CHECK(gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    CHECK(!gate_result(ds4, "qwen35", PlacementBackend::Hip).empty());

    BackendArgs qwen = gate_args_hip_deepseek4();
    qwen.expert_placement = "/nonexistent/routes.csv";
    CHECK(!gate_result(qwen, "qwen4exp", PlacementBackend::Hip).empty());
    DevicePlacement expert;
    expert.backend = PlacementBackend::Hip;
    expert.gpu = 1;
    qwen.expert_device = expert;
    CHECK(gate_result(qwen, "qwen4exp", PlacementBackend::Hip).empty());

    BackendArgs bias = qwen;
    bias.ds4_router_bias = "/nonexistent/bias.bin";
    CHECK(!gate_result(bias, "qwen4exp", PlacementBackend::Hip).empty());
}

void test_feature_gate_remote_draft_requires_supported_arch() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.draft_path = "/nonexistent/draft.gguf";
    args.device.backend = PlacementBackend::Cuda;
    args.draft_device.backend = PlacementBackend::Hip;
    args.remote_draft.ipc_bin = "/usr/bin/draft-ipc";

    CHECK(!gate_result(
        args, "gemma4", PlacementBackend::Cuda).empty());
    CHECK(gate_result(
        args, "qwen35", PlacementBackend::Cuda).empty());

    // Without a draft model or PFlash, remote draft IPC is unnecessary.
    BackendArgs no_draft = args;
    no_draft.draft_path.reset();
    CHECK(!gate_result(
        no_draft, "gemma4", PlacementBackend::Cuda).empty());
}

void test_feature_gate_layer_split_requires_supported_arch() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    CHECK(parse_placement_device_list("cuda:0,cuda:1", args.device));

    // These four have a layer-split adapter.
    for (const char * arch : {"qwen35", "laguna", "gemma4", "deepseek4"}) {
        CHECK(gate_result(args, arch, PlacementBackend::Cuda).empty());
    }
    // These two do not: the factory would hand the split placement to a
    // monolithic backend, which reads only the primary GPU.
    for (const char * arch : {"qwen35moe", "qwen3"}) {
        CHECK(!gate_result(args, arch, PlacementBackend::Cuda).empty());
    }

    // Single-device placement is unaffected for the same architectures.
    BackendArgs single;
    single.model_path = "/nonexistent/model.gguf";
    CHECK(gate_result(single, "qwen35moe", PlacementBackend::Cuda).empty());
    CHECK(gate_result(single, "qwen3", PlacementBackend::Cuda).empty());
}

void test_feature_gate_paged_attention_requires_monolithic_backend() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.paged_attention = true;
    CHECK(gate_result(args, "qwen35", PlacementBackend::Cuda).empty());
    CHECK(gate_result(args, "qwen35", PlacementBackend::Hip).empty());

    BackendArgs ds4 = gate_args_hip_deepseek4();
    ds4.paged_attention = true;
    CHECK(gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    CHECK(!gate_result(ds4, "deepseek4", PlacementBackend::Cuda).empty());

    // qwen35moe shares Qwen35Config, so its rejection is this gate's job —
    // the factory's field-presence cross-check cannot tell the two apart.
    for (const char * arch : {"qwen35moe", "qwen4exp", "laguna", "qwen3", "gemma4"}) {
        CHECK(!gate_result(args, arch, PlacementBackend::Cuda).empty());
    }

    // Only monolithic Qwen and DeepSeek backends own paged K/V pools.
    BackendArgs split = args;
    CHECK(parse_placement_device_list("cuda:0,cuda:1", split.device));
    CHECK(!gate_result(split, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs remote_shard = args;
    remote_shard.remote_target_shard.ipc_bin = "/usr/bin/target-shard";
    CHECK(!gate_result(
        remote_shard, "qwen35", PlacementBackend::Cuda).empty());

    for (BackendArgs * relaxed : {&split, &remote_shard}) {
        relaxed->paged_attention = false;
        CHECK(gate_result(
            *relaxed, "qwen35", PlacementBackend::Cuda).empty());
    }
}

void test_feature_gate_paged_attention_allows_fixed_local_chains() {
    BackendArgs base;
    base.model_path = "/nonexistent/model.gguf";
    base.paged_attention = true;

    BackendArgs draft = base;
    draft.draft_path = "/nonexistent/draft.gguf";
    CHECK(!gate_result(draft, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs concurrent_chain = draft;
    concurrent_chain.max_concurrency = LUCE_MAX_CONCURRENCY;
    CHECK(gate_result(
        concurrent_chain, "qwen35", PlacementBackend::Cuda).empty());
    CHECK(gate_result(
        concurrent_chain, "qwen35", PlacementBackend::Hip).empty());

    BackendAdmissionContext request_scoped;
    request_scoped.draft_residency = DraftResidencyPolicy::RequestScoped;
    CHECK(!gate_result(
        concurrent_chain, "qwen35", PlacementBackend::Cuda,
        request_scoped).empty());

    BackendAdmissionContext persistent;
    persistent.draft_residency = DraftResidencyPolicy::Persistent;
    CHECK(gate_result(
        concurrent_chain, "qwen35", PlacementBackend::Cuda,
        persistent).empty());

    BackendArgs remote_chain = concurrent_chain;
    remote_chain.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
    CHECK(!gate_result(
        remote_chain, "qwen35", PlacementBackend::Cuda).empty());

    // Local HIP DeepSeek V4.1 accepts --paged-attention + --draft (batched DSpark),
    // while rejecting CUDA, DDTree, layer-split, tensor-parallel, remote draft, and fa_window.
    {
        BackendArgs ds41_dspark = gate_args_hip_deepseek4();
        ds41_dspark.paged_attention = true;
        ds41_dspark.max_concurrency = 4;
        ds41_dspark.draft_path = "/nonexistent/dspark.gguf";
        CHECK(gate_result(ds41_dspark, "deepseek41", PlacementBackend::Hip).empty());
        CHECK(!gate_result(ds41_dspark, "deepseek41", PlacementBackend::Cuda).empty());
        CHECK(!gate_result(ds41_dspark, "deepseek4", PlacementBackend::Hip).empty());

        BackendArgs ds41_ddtree = ds41_dspark;
        ds41_ddtree.ddtree_mode = true;
        CHECK(!gate_result(ds41_ddtree, "deepseek41", PlacementBackend::Hip).empty());

        BackendArgs ds41_remote = ds41_dspark;
        ds41_remote.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
        CHECK(!gate_result(ds41_remote, "deepseek41", PlacementBackend::Hip).empty());

        BackendArgs ds41_split = ds41_dspark;
        CHECK(parse_placement_device_list("hip:0,hip:1", ds41_split.device));
        CHECK(!gate_result(ds41_split, "deepseek41", PlacementBackend::Hip).empty());

        BackendArgs ds41_tp = ds41_split;
        ds41_tp.device.split_mode = TargetSplitMode::Tensor;
        CHECK(!gate_result(ds41_tp, "deepseek41", PlacementBackend::Hip).empty());

        BackendArgs ds41_win = ds41_dspark;
        ds41_win.fa_window = 4096;
        CHECK(!gate_result(ds41_win, "deepseek41", PlacementBackend::Hip).empty());
    }

    BackendArgs ddtree = base;
    ddtree.ddtree_mode = true;
    CHECK(!gate_result(ddtree, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs windowed = base;
    windowed.fa_window = 4096;
    CHECK(!gate_result(
        windowed, "qwen35", PlacementBackend::Cuda).empty());

    BackendAdmissionContext kvflash;
    kvflash.kvflash = KvFlashRequest::Fixed;
    CHECK(!gate_result(
        base, "qwen35", PlacementBackend::Cuda, kvflash).empty());

    // The pool rounds max_ctx up to whole blocks, so both ends of the range
    // are rejected: nothing to allocate, and rounding that overflows int.
    BackendArgs empty_ctx = base;
    empty_ctx.device.max_ctx = 0;
    CHECK(!gate_result(
        empty_ctx, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs huge_ctx = base;
    huge_ctx.device.max_ctx = INT_MAX;
    CHECK(!gate_result(
        huge_ctx, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs max_ctx = base;
    max_ctx.device.max_ctx = INT_MAX - PAGED_BLOCK_SIZE + 1;
    CHECK(gate_result(
        max_ctx, "qwen35", PlacementBackend::Cuda).empty());

    // None of these are rules about paged attention itself: without the flag
    // every one of them is a supported qwen35 launch.
    for (BackendArgs * args : {&draft, &ddtree, &windowed, &empty_ctx,
                               &huge_ctx}) {
        args->paged_attention = false;
        CHECK(gate_result(*args, "qwen35", PlacementBackend::Cuda).empty());
    }
}

void test_feature_gate_parallel_and_kv_pool_rules() {
    // A valid paged qwen35 monolithic launch is the baseline every rule
    // below perturbs.
    BackendArgs paged;
    paged.model_path = "/nonexistent/model.gguf";
    paged.paged_attention = true;

    // --max-concurrency is validated even without any other flag: zero decode
    // slots is meaningless on every backend.
    BackendArgs plain;
    plain.model_path = "/nonexistent/model.gguf";
    plain.max_concurrency = 0;
    CHECK(!gate_result(plain, "qwen35", PlacementBackend::Cuda).empty());
    plain.max_concurrency = 1;
    CHECK(gate_result(plain, "qwen35", PlacementBackend::Cuda).empty());

    // More than one slot requires a model-specific paged backend.
    BackendArgs dense;
    dense.model_path = "/nonexistent/model.gguf";
    dense.max_concurrency = 2;
    CHECK(!gate_result(dense, "qwen35", PlacementBackend::Cuda).empty());

    // qwen4exp uses full per-slot caches, selected by the slot count alone.
    for (const auto backend : {PlacementBackend::Cuda, PlacementBackend::Hip}) {
        BackendArgs qwen = dense;
        for (int ctx : {8192, 32768}) {
            qwen.device.max_ctx = ctx;
            for (int slots = 1; slots <= LUCE_MAX_CONCURRENCY; ++slots) {
                qwen.max_concurrency = slots;
                CHECK(gate_result(qwen, "qwen4exp", backend).empty());
            }
        }
        qwen.max_concurrency = LUCE_MAX_CONCURRENCY + 1;
        CHECK(gate_result(qwen, "qwen4exp", backend)
                  .find("at most " + std::to_string(LUCE_MAX_CONCURRENCY)) != std::string::npos);
        qwen.max_concurrency = 0;
        CHECK(!gate_result(qwen, "qwen4exp", backend).empty());
        qwen.max_concurrency = LUCE_MAX_CONCURRENCY;
        qwen.device.max_ctx = 0;
        CHECK(!gate_result(qwen, "qwen4exp", backend).empty());
        qwen.device.max_ctx = 32768;
        qwen.paged_attention = true;
        CHECK(!gate_result(qwen, "qwen4exp", backend).empty());
        qwen.paged_attention = false;
        qwen.kv_pool_tokens = 32768;
        CHECK(!gate_result(qwen, "qwen4exp", backend).empty());
        // A request decoding alone drafts with MTP: explicit widths and drafters are accepted.
        qwen.kv_pool_tokens = 0;
        for (int width : {0, 1, 3}) {
            qwen.verify_width = width;
            CHECK(gate_result(qwen, "qwen4exp", backend).empty());
        }
        qwen.draft_path = "/nonexistent/mtp.gguf";
        CHECK(gate_result(qwen, "qwen4exp", backend).empty());
    }

    BackendArgs parallel = paged;
    parallel.max_concurrency = 2;
    CHECK(gate_result(parallel, "qwen35", PlacementBackend::Cuda).empty());

    // Slot counts need not be powers of two. Decode graph buckets pad via
    // active_slot_ids rather than changing the physical slot allocation.
    parallel.max_concurrency = 3;
    CHECK(gate_result(parallel, "qwen35", PlacementBackend::Cuda).empty());

    // LUCE_MAX_CONCURRENCY (10) slots is the unified ceiling across models;
    // KVFlash 4.0 Halo raises the ceiling to LUCE_HALO_MAX_CONCURRENCY (32)
    // for qwen35 and muse_glimmer only.
    parallel.max_concurrency = LUCE_MAX_CONCURRENCY;
    CHECK(gate_result(parallel, "qwen35", PlacementBackend::Cuda).empty());
    parallel.max_concurrency = LUCE_MAX_CONCURRENCY + 1;
    CHECK(gate_result(parallel, "qwen35", PlacementBackend::Cuda)
              .find("at most " + std::to_string(LUCE_MAX_CONCURRENCY)) != std::string::npos);
    {
        BackendArgs halo = paged;
        halo.kvflash_halo = true;
        halo.max_concurrency = LUCE_HALO_MAX_CONCURRENCY;
        CHECK(gate_result(halo, "qwen35", PlacementBackend::Hip).empty());
        CHECK(gate_result(halo, "muse_glimmer", PlacementBackend::Hip).empty());
        halo.max_concurrency = LUCE_HALO_MAX_CONCURRENCY + 1;
        CHECK(gate_result(halo, "qwen35", PlacementBackend::Hip)
                  .find("at most " + std::to_string(LUCE_HALO_MAX_CONCURRENCY)) != std::string::npos);
        halo.max_concurrency = LUCE_MAX_CONCURRENCY + 1;
        CHECK(gate_result(halo, "qwen4exp", PlacementBackend::Hip)
                  .find("at most " + std::to_string(LUCE_MAX_CONCURRENCY)) != std::string::npos);
    }

    // PFlash runs beside paged decode only in concurrent dense Qwen3.5
    // serving; single-request paged serving still rejects it.
    BackendAdmissionContext pflash;
    pflash.pflash_enabled = true;
    pflash.pflash_drafter_configured = true;
    for (const auto backend : {PlacementBackend::Cuda, PlacementBackend::Hip}) {
        BackendArgs concurrent = paged;
        concurrent.max_concurrency = 4;
        CHECK(gate_result(concurrent, "qwen35", backend, pflash).empty());
        concurrent.max_concurrency = 1;
        CHECK(gate_result(concurrent, "qwen35", backend, pflash)
                  .find("--max-concurrency > 1") != std::string::npos);
    }
    BackendArgs ds4_pflash = gate_args_hip_deepseek4();
    ds4_pflash.paged_attention = true;
    ds4_pflash.max_concurrency = 2;
    CHECK(!gate_result(ds4_pflash, "deepseek4", PlacementBackend::Hip, pflash).empty());
    // qwen4exp compresses one request at a time: its concurrent slots have no
    // PFlash thread, so PFlash with more than one slot is refused, not skipped.
    BackendArgs flash = dense;
    flash.device.max_ctx = 32768;
    flash.max_concurrency = 1;
    CHECK(gate_result(flash, "qwen4exp", PlacementBackend::Hip, pflash).empty());
    flash.max_concurrency = 2;
    CHECK(gate_result(flash, "qwen4exp", PlacementBackend::Hip, pflash)
              .find("--max-concurrency 1") != std::string::npos);

    BackendArgs ds4 = gate_args_hip_deepseek4();
    ds4.paged_attention = true;
    ds4.max_concurrency = DEEPSEEK4_MAX_PAGED_SEQUENCES;
    CHECK(gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    ds4.max_concurrency = DEEPSEEK4_MAX_PAGED_SEQUENCES + 1;
    CHECK(!gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    ds4.max_concurrency = 2;
    // Sparse prefill stages text prompts; dense has no paged path.
    ds4.ds4_prefill_mode = PrefillAttentionMode::Sparse;
    CHECK(gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    ds4.ds4_prefill_mode = PrefillAttentionMode::Dense;
    CHECK(!gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    ds4.ds4_prefill_mode = PrefillAttentionMode::Exact;
    ds4.ds4_fused_decode = true;
    CHECK(!gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());
    ds4.ds4_fused_decode = false;
    ds4.ds4_fused_verify_f16_kv = true;
    CHECK(!gate_result(ds4, "deepseek4", PlacementBackend::Hip).empty());

    // --kv-pool-tokens sizes the shared pool, so it needs slots to share.
    BackendArgs pool = paged;
    pool.kv_pool_tokens = 4096;
    CHECK(!gate_result(pool, "qwen35", PlacementBackend::Cuda).empty());
    pool.max_concurrency = 2;
    CHECK(gate_result(pool, "qwen35", PlacementBackend::Cuda).empty());

    // The pool must hold at least one block, and stay addressable with int
    // after rounding up to whole blocks.
    pool.kv_pool_tokens = PAGED_BLOCK_SIZE - 1;
    CHECK(!gate_result(pool, "qwen35", PlacementBackend::Cuda).empty());
    pool.kv_pool_tokens = PAGED_BLOCK_SIZE;
    CHECK(gate_result(pool, "qwen35", PlacementBackend::Cuda).empty());
    const long long max_pool_tokens =
        ((long long)INT_MAX - PAGED_BLOCK_SIZE) /
        PAGED_BLOCK_SIZE * PAGED_BLOCK_SIZE;
    pool.kv_pool_tokens = max_pool_tokens + 1;
    CHECK(!gate_result(pool, "qwen35", PlacementBackend::Cuda).empty());
    pool.kv_pool_tokens = max_pool_tokens;
    CHECK(gate_result(pool, "qwen35", PlacementBackend::Cuda).empty());

    BackendArgs chain_pool = paged;
    chain_pool.max_concurrency = LUCE_MAX_CONCURRENCY;
    chain_pool.draft_path = "/nonexistent/draft.gguf";
    const long long chain_scratch =
        (long long)chain_pool.max_concurrency * paged_token_capacity(16);
    const long long max_chain_pool_tokens =
        ((long long)INT_MAX - PAGED_BLOCK_SIZE - chain_scratch) /
        PAGED_BLOCK_SIZE * PAGED_BLOCK_SIZE;
    chain_pool.kv_pool_tokens = max_chain_pool_tokens;
    CHECK(gate_result(
        chain_pool, "qwen35", PlacementBackend::Hip).empty());
    chain_pool.kv_pool_tokens = max_chain_pool_tokens + PAGED_BLOCK_SIZE;
    CHECK(!gate_result(
        chain_pool, "qwen35", PlacementBackend::Hip).empty());

    // The automatic pool is memory-derived, so a logical slot/context product
    // larger than the physical tensor address space is legal.
    BackendArgs overflow = paged;
    overflow.max_concurrency = 2;
    overflow.device.max_ctx = 1 << 30;
    CHECK(gate_result(overflow, "qwen35", PlacementBackend::Cuda).empty());
    // An explicit addressable pool remains accepted as well.
    overflow.kv_pool_tokens = 1 << 20;
    CHECK(gate_result(overflow, "qwen35", PlacementBackend::Cuda).empty());
}

// ── Inert-flag warnings ─────────────────────────────────────────────────
// Warnings must never gate admission, so each case also asserts the same
// configuration passes check_feature_compatibility().

std::vector<std::string> warn_result(
    const BackendArgs & args,
    const std::string & arch,
    const BackendAdmissionContext & features = {}) {
    CHECK(check_feature_compatibility(
        args, features, arch, compiled_placement_backend(),
        compiled_placement_backend()).empty());
    return collect_feature_warnings(args, arch);
}

static bool warns_about(const std::vector<std::string> & warnings,
                        const std::string & flag) {
    for (const std::string & w : warnings) {
        if (w.rfind(flag + " ignored:", 0) == 0) return true;
    }
    return false;
}

void test_feature_warnings_silent_when_supported() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.draft_path = "/nonexistent/draft.gguf";
    args.ddtree_mode = true;
    args.fa_window = 512;
    args.draft_block_size = 8;
    args.draft_swa_window = 2048;
    // qwen35 forwards every one of these.
    CHECK(warn_result(args, "qwen35").empty());
}

void test_feature_warnings_report_inert_draft() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.draft_path = "/nonexistent/draft.gguf";

    // qwen3 never forwards a draft model.
    CHECK(warns_about(warn_result(args, "qwen3"), "--draft"));
    // laguna, gemma4 and deepseek4 (DSpark) forward it only when monolithic.
    CHECK(!warns_about(warn_result(args, "laguna"), "--draft"));
    CHECK(!warns_about(warn_result(args, "gemma4"), "--draft"));
    CHECK(!warns_about(warn_result(args, "deepseek4"), "--draft"));

    BackendArgs split = args;
    CHECK(parse_placement_device_list("cuda:0,cuda:1", split.device));
    const std::vector<std::string> w = collect_feature_warnings(split, "laguna");
    CHECK(warns_about(w, "--draft"));
    CHECK(w[0].find("single-device placement") != std::string::npos);
    const std::vector<std::string> ds4 = collect_feature_warnings(split, "deepseek4");
    CHECK(warns_about(ds4, "--draft"));
    CHECK(ds4[0].find("single-device placement") != std::string::npos);

    // A deepseek4 remote target shard runs the layer-split adapter too.
    BackendArgs shard = args;
    shard.remote_target_shard.ipc_bin = "/usr/bin/target-shard-ipc";
    CHECK(warns_about(collect_feature_warnings(shard, "deepseek4"), "--draft"));
    CHECK(!warns_about(collect_feature_warnings(shard, "laguna"), "--draft"));
}

void test_feature_warnings_report_inert_decode_tunables() {
    BackendArgs ddtree;
    ddtree.model_path = "/nonexistent/model.gguf";
    ddtree.ddtree_mode = true;
    CHECK(warns_about(warn_result(ddtree, "gemma4"), "--ddtree"));
    CHECK(!warns_about(warn_result(ddtree, "laguna"), "--ddtree"));

    BackendArgs vw;
    vw.model_path = "/nonexistent/model.gguf";
    vw.verify_width = 8;
    CHECK(!warns_about(warn_result(vw, "laguna"), "--verify-width"));
    CHECK(warns_about(warn_result(vw, "qwen35"), "--verify-width"));
    BackendArgs db;
    db.model_path = "/nonexistent/model.gguf";
    db.draft_path = "/nonexistent/draft.gguf";
    db.draft_block_size = 8;
    CHECK(!warns_about(warn_result(db, "qwen35"), "--draft-block-size"));
    CHECK(warns_about(warn_result(db, "qwen35moe"), "--draft-block-size"));
    CHECK(parse_placement_device_list("cuda:0,cuda:1", db.device));
    CHECK(warns_about(warn_result(db, "qwen35"), "--draft-block-size"));

    BackendArgs fa;
    fa.model_path = "/nonexistent/model.gguf";
    fa.fa_window = 4096;
    // gemma4 honors --fa-window on both paths; laguna has no such option.
    CHECK(!warns_about(warn_result(fa, "gemma4"), "--fa-window"));
    CHECK(warns_about(warn_result(fa, "laguna"), "--fa-window"));

    BackendArgs swa;
    swa.model_path = "/nonexistent/model.gguf";
    swa.draft_swa_window = 2048;
    CHECK(!warns_about(warn_result(swa, "qwen35moe"), "--draft-swa"));
    CHECK(warns_about(warn_result(swa, "gemma4"), "--draft-swa"));
}

void test_feature_warnings_report_inert_moe_options() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";

    args.routing_stats_requested = true;
    args.adaptive_experts_requested = true;

    CHECK(warn_result(args, "laguna").empty());
    CHECK(warn_result(args, "qwen35moe").empty());
    for (const char * arch : {"qwen35", "deepseek4"}) {
        const auto warnings = warn_result(args, arch);
        CHECK(warns_about(warnings, "--freq/--collect-routing"));
        CHECK(warns_about(warnings, "--adaptive-experts"));
    }
}

void test_model_capability_tables() {
    // arch_is_supported() must match create_backend()'s dispatch chain.
    for (const char * arch : {"qwen35", "qwen35moe", "qwen4exp", "laguna",
                              "qwen3", "gemma4", "deepseek4", "muse_glimmer",
                              "muse-glimmer", "nemochonk"}) {
        CHECK(arch_is_supported(arch));
    }
    CHECK(!arch_is_supported(""));
    CHECK(!arch_is_supported("qwen36"));  // model_card has a branch; the factory does not
    CHECK(!arch_is_supported("llama"));

    // The drafter scores for any target: every model Lucebox serves compresses.
    for (const char * arch : {"qwen35", "qwen3", "qwen4exp", "deepseek4", "deepseek41",
                              "inkling2_loop", "inkling2", "muse_glimmer", "muse-glimmer",
                              "nemochonk"}) {
        CHECK(arch_supports_pflash_compression(arch));
    }

    // An architecture the factory cannot build answers false through both
    // arch_has() overloads, so no rule can admit an unbuildable model.
    CHECK(!arch_supports_layer_split("qwen36"));
    CHECK(!arch_supports_decode_draft("qwen36", false));

    CHECK(!arch_supports_layer_split("qwen4exp"));
    CHECK(!arch_supports_remote_draft("qwen4exp"));

    // Muse Glimmer rows: supports layer splitting and decode_draft in both
    // placements; paged attention is monolithic-only.
    for (const char * arch : {"muse_glimmer", "muse-glimmer"}) {
        CHECK(arch_supports_layer_split(arch));
        CHECK(arch_supports_decode_draft(arch, false));
        CHECK(arch_supports_decode_draft(arch, true));
        CHECK(arch_supports_paged_attention(arch, false));
        CHECK(!arch_supports_paged_attention(arch, true));

        BackendArgs conc = gate_args_hip_deepseek4();
        conc.paged_attention = true;
        conc.max_concurrency = 4;
        conc.draft_path = "/nonexistent/dflash.gguf";
        conc.draft_device = conc.device;
        CHECK(gate_result(conc, arch, PlacementBackend::Hip).empty());
    }
}

void test_qwen4exp_mtp_options() {
    auto args = gate_args_hip_deepseek4();
    args.draft_path = "/nonexistent/mtp.gguf";
    for (int width = 0; width <= 8; ++width) {
        args.verify_width = width;
        CHECK(gate_result(args, "qwen4exp", PlacementBackend::Hip).empty());
        CHECK(!warns_about(warn_result(args, "qwen4exp"), "--draft"));
        CHECK(!warns_about(warn_result(args, "qwen4exp"), "--verify-width"));
    }
    for (int width : {-1, 9, INT_MAX}) {
        args.verify_width = width;
        CHECK(!gate_result(args, "qwen4exp", PlacementBackend::Hip).empty());
    }
}

void test_deepseek41_paged_unqualified_switches() {
    // The backend refuses these under paged V4.1 serving, and the server
    // leaves a profile's defaults for them out; qualified and ordinary switches stay.
    CHECK(deepseek41_paged_unqualified_env("LUCE_DS4_TP_GROUPED_MMVQ"));
    CHECK(deepseek41_paged_unqualified_env("LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK"));
    CHECK(deepseek41_paged_unqualified_env("LUCE_DS4_TP_COARSE_OWNER"));
    CHECK(deepseek41_paged_unqualified_env("LUCE_DS4_TP_FUSED_HC_JOIN"));
    CHECK(deepseek41_paged_unqualified_env("LUCE_MOE_Q8_HANDOFF"));
    // Qualified on resident dual-GPU paged V4.1 serving:
    CHECK(!deepseek41_paged_unqualified_env("GGML_CUDA_BATCH_PEER_COPIES"));
    CHECK(!deepseek41_paged_unqualified_env("LUCE_DS4_TP_DEVICE_JOIN"));
    CHECK(!deepseek41_paged_unqualified_env("LUCE_DS4_TP_ROUTE_PREFORK"));
    CHECK(!deepseek41_paged_unqualified_env("LUCE_DS4_FUSE_ROUTER"));
    // Paged steps always run what this one selects, so it changes nothing.
    CHECK(!deepseek41_paged_unqualified_env("LUCE_DS4_TP_NATIVE_ROUTE_WIDTH"));
    CHECK(!deepseek41_paged_unqualified_env("LUCE_DS4_TP_GROUPED"));
    CHECK(!deepseek41_paged_unqualified_env(""));
}

void test_feature_gate_vision_projector_by_architecture() {
    // DeepSeek V4 Vision and V4.1 Flash share the DeepSeek4 image path (the
    // backend matches the projector to the model); other families refuse it.
    BackendArgs args = gate_args_hip_deepseek4();
    args.mmproj_path = "/nonexistent/vision.gguf";
    for (const char * arch : {"deepseek4", "deepseek41"}) {
        CHECK(gate_result(args, arch, PlacementBackend::Hip).empty());
        CHECK(!gate_result(args, arch, PlacementBackend::Cuda).empty());
    }
    CHECK(gate_result(args, "qwen35", PlacementBackend::Hip).empty());
    CHECK(gate_result(args, "qwen4exp", PlacementBackend::Hip).empty());
    CHECK(gate_result(args, "qwen4exp", PlacementBackend::Cuda).empty());
    for (const char * arch : {"muse_glimmer", "muse-glimmer"}) {
        CHECK(gate_result(args, arch, PlacementBackend::Hip).empty());
        CHECK(gate_result(args, arch, PlacementBackend::Cuda).empty());
    }
    CHECK(!gate_result(args, "laguna", PlacementBackend::Hip).empty());
    // Qwen4Exp accepts --mmproj with concurrent slots and --expert-device, but
    // refuses layer split, tensor parallel, remote target shard, and --mmproj-device.
    {
        BackendArgs q4;
        q4.model_path = "/nonexistent/qwen4.gguf";
        q4.mmproj_path = "/nonexistent/mmproj.gguf";
        q4.device.backend = PlacementBackend::Hip;
        q4.device.gpu = 0;
        q4.max_concurrency = 4;
        DevicePlacement expert;
        expert.backend = PlacementBackend::Hip;
        expert.gpu = 1;
        q4.expert_device = expert;
        CHECK(gate_result(q4, "qwen4exp", PlacementBackend::Hip).empty());
        q4.mmproj_device = expert;
        CHECK(!gate_result(q4, "qwen4exp", PlacementBackend::Hip).empty());
        q4.mmproj_device.reset();
        CHECK(parse_placement_device_list("hip:0,hip:1", q4.device));
        q4.device.split_mode = TargetSplitMode::Layer;
        CHECK(!gate_result(q4, "qwen4exp", PlacementBackend::Hip).empty());
        q4.device.split_mode = TargetSplitMode::Tensor;
        CHECK(!gate_result(q4, "qwen4exp", PlacementBackend::Hip).empty());
    }
    // Batched DeepSeek serving takes images through the paged engine only.
    args.max_concurrency = 4;
    CHECK(!gate_result(args, "deepseek41", PlacementBackend::Hip).empty());
    args.paged_attention = true;
    CHECK(gate_result(args, "deepseek41", PlacementBackend::Hip).empty());
    // A separate encoder GPU: any DeepSeek target, never the target's GPU.
    DevicePlacement encoder;
    encoder.backend = PlacementBackend::Hip;
    encoder.gpu = 1;
    args.mmproj_device = encoder;
    CHECK(gate_result(args, "deepseek41", PlacementBackend::Hip).empty());
    encoder.gpu = 0;
    args.mmproj_device = encoder;
    CHECK(!gate_result(args, "deepseek41", PlacementBackend::Hip).empty());
    // MuseGlimmer also accepts --mmproj-device on a separate HIP GPU only.
    for (const char * arch : {"muse_glimmer", "muse-glimmer"}) {
        BackendArgs mg = gate_args_hip_deepseek4();
        mg.mmproj_path = "/nonexistent/vision.gguf";
        DevicePlacement mg_enc;
        mg_enc.backend = PlacementBackend::Hip;
        mg_enc.gpu = 1;
        mg.mmproj_device = mg_enc;
        CHECK(gate_result(mg, arch, PlacementBackend::Hip).empty());
        mg_enc.gpu = 0;
        mg.mmproj_device = mg_enc;
        CHECK(!gate_result(mg, arch, PlacementBackend::Hip).empty());
    }
}

void test_feature_gate_kvflash_requires_reading_arch() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    BackendAdmissionContext fixed;
    fixed.kvflash = KvFlashRequest::Fixed;
    BackendAdmissionContext automatic;
    automatic.kvflash = KvFlashRequest::Auto;

    for (const char * arch : {"qwen35", "qwen35moe", "qwen4exp", "gemma4", "laguna",
                              "muse_glimmer", "muse-glimmer"}) {
        BackendArgs arch_args = args;
        arch_args.paged_attention = arch_is_muse_glimmer_family(arch);
        CHECK(gate_result(arch_args, arch, PlacementBackend::Cuda, fixed).empty());
        CHECK(gate_result(arch_args, arch, PlacementBackend::Cuda, automatic).empty());
    }
    // These backends never read LUCE_KVFLASH; the flag would be dropped.
    for (const char * arch : {"deepseek4", "deepseek41"}) {
        CHECK(!gate_result(args, arch, PlacementBackend::Cuda, fixed).empty());
        CHECK(!gate_result(args, arch, PlacementBackend::Cuda, automatic).empty());
        CHECK(gate_result(args, arch, PlacementBackend::Cuda).empty());
    }
    // The refusal lists the architectures that do read it, from the table.
    const std::string refusal =
        gate_result(args, "deepseek41", PlacementBackend::Cuda, fixed);
    CHECK(refusal.find("(supported: qwen35, qwen35moe, qwen4exp, laguna, gemma4, muse_glimmer, muse-glimmer)") !=
          std::string::npos);
}

void test_inkling2_hip_only_and_verify_width() {
    BackendArgs args;
    args.model_path = "/nonexistent/Inkling-2-Mini-IQ4_NL.gguf";
    args.device.backend = PlacementBackend::Hip;
    args.device.gpu = 0;

    for (const char * arch : {"inkling2_loop", "inkling2"}) {
        CHECK(gate_result(args, arch, PlacementBackend::Hip).empty());
        CHECK(!gate_result(args, arch, PlacementBackend::Cuda).empty());

        BackendArgs vw_ok = args;
        vw_ok.verify_width = 8;
        CHECK(gate_result(vw_ok, arch, PlacementBackend::Hip).empty());

        BackendArgs vw_bad = args;
        vw_bad.verify_width = 9;
        CHECK(!gate_result(vw_bad, arch, PlacementBackend::Hip).empty());

        BackendAdmissionContext kvflash;
        kvflash.kvflash = KvFlashRequest::Fixed;
        CHECK(!gate_result(args, arch, PlacementBackend::Hip, kvflash).empty());
    }
}

// The auto-sized paged KV pool: what free memory holds, capped by the
// logical contexts, in whole blocks.
void test_paged_kv_auto_pool_sizing() {
    PagedKvAutoBudget budget;
    budget.free_bytes = 10'000;
    budget.fixed_cache_bytes = 1'000;
    budget.reserve_bytes = 1'000;
    budget.bytes_per_token = 10;
    // Memory could hold 800 tokens, but four 128-token logical contexts cap
    // the useful physical pool at 512.
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 512);

    budget.free_bytes = 5'000;
    // 300 raw tokens round down to 288 (18 whole blocks).
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 288);
    budget.free_bytes = 1'999;
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 0);
    budget.free_bytes = 5'000;
    budget.bytes_per_token = 0;
    CHECK(paged_kv_auto_pool_tokens(128, 4, budget) == 0);

    // A representative 24 GiB-card post-weight budget can keep one 32K
    // context plus oversubscription headroom without allocating 16 x 32K.
    budget.free_bytes = 10LL * 1024 * 1024 * 1024;
    budget.fixed_cache_bytes = 4LL * 1024 * 1024 * 1024;
    budget.reserve_bytes = 1536LL * 1024 * 1024;
    budget.bytes_per_token = 64 * 1024;
    const int64_t headline =
        paged_kv_auto_pool_tokens(32768, 16, budget);
    CHECK(headline == 73728);
    CHECK(headline >= 32768);
    CHECK(headline < 16LL * 32768);
}

void test_feature_gate_ple_requires_qwen4exp() {
    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.ple_path = "/nonexistent/engram-Q8_0.gguf_file";
    CHECK(gate_result(args, "qwen4exp", PlacementBackend::Hip).empty());
    CHECK(!gate_result(args, "qwen35", PlacementBackend::Hip).empty());
    CHECK(!gate_result(args, "deepseek41", PlacementBackend::Hip).empty());
}

void test_feature_gate_muse_glimmer_and_nemochonk_pflash_and_concurrency() {
    BackendAdmissionContext pflash;
    pflash.pflash_enabled = true;
    pflash.pflash_drafter_configured = true;

    // Muse Glimmer: PFlash + --paged-attention + --max-concurrency > 1 OK;
    // paged C=1 + PFlash rejected.
    for (const char * arch : {"muse_glimmer", "muse-glimmer"}) {
        BackendArgs conc;
        conc.model_path = "/nonexistent/muse.gguf";
        conc.device.backend = PlacementBackend::Hip;
        conc.device.gpu = 0;
        conc.paged_attention = true;
        conc.max_concurrency = 4;
        CHECK(gate_result(conc, arch, PlacementBackend::Hip, pflash).empty());
        BackendArgs cuda_conc = conc;
        cuda_conc.device.backend = PlacementBackend::Cuda;
        CHECK(gate_result(cuda_conc, arch, PlacementBackend::Cuda, pflash).empty());

        BackendArgs paged_c1 = conc;
        paged_c1.max_concurrency = 1;
        CHECK(gate_result(paged_c1, arch, PlacementBackend::Hip, pflash)
                  .find("--max-concurrency > 1") != std::string::npos);

        // KVFlash 2.0 on Muse Glimmer: C=1 and C=4 paged OK; layer-split rejected.
        BackendAdmissionContext kvf;
        kvf.kvflash = KvFlashRequest::Fixed;
        CHECK(gate_result(conc, arch, PlacementBackend::Hip, kvf).empty());
        CHECK(gate_result(cuda_conc, arch, PlacementBackend::Cuda, kvf).empty());
        BackendArgs paged_c1_kvf = paged_c1;
        CHECK(gate_result(paged_c1_kvf, arch, PlacementBackend::Hip, kvf).empty());
        BackendArgs unpaged_kvf = conc;
        unpaged_kvf.paged_attention = false;
        unpaged_kvf.max_concurrency = 1;
        CHECK(gate_result(unpaged_kvf, arch, PlacementBackend::Hip, kvf)
                  .find("--paged-attention") != std::string::npos);
        BackendAdmissionContext kvf_pflash = kvf;
        kvf_pflash.pflash_enabled = true;
        kvf_pflash.pflash_drafter_configured = true;
        CHECK(gate_result(conc, arch, PlacementBackend::Hip, kvf_pflash).empty());
        BackendArgs split = conc;
        split.paged_attention = false;
        split.device.layer_split_gpus = {0, 1};
        CHECK(!gate_result(split, arch, PlacementBackend::Hip, kvf).empty());
    }

    // NemoChonk: non-paged --max-concurrency 2 (with/without PFlash) OK,
    // --max-concurrency 3 rejected, --paged-attention rejected.
    BackendArgs nemo;
    nemo.model_path = "/nonexistent/nemochonk.gguf";
    nemo.device.backend = PlacementBackend::Hip;
    nemo.device.gpu = 0;
    nemo.device.max_ctx = 32768;

    BackendArgs nemo_c2 = nemo;
    nemo_c2.max_concurrency = 2;
    CHECK(gate_result(nemo_c2, "nemochonk", PlacementBackend::Hip).empty());
    CHECK(gate_result(nemo_c2, "nemochonk", PlacementBackend::Hip, pflash).empty());

    BackendArgs nemo_c3 = nemo;
    nemo_c3.max_concurrency = 3;
    CHECK(gate_result(nemo_c3, "nemochonk", PlacementBackend::Hip)
              .find("1..2") != std::string::npos);

    BackendArgs nemo_paged = nemo;
    nemo_paged.paged_attention = true;
    CHECK(!gate_result(nemo_paged, "nemochonk", PlacementBackend::Hip).empty());
    nemo_paged.max_concurrency = 2;
    CHECK(!gate_result(nemo_paged, "nemochonk", PlacementBackend::Hip).empty());
}

void test_feature_gate_lora_by_architecture_and_placement() {
    CHECK(arch_supports_lora("qwen35", false));
    CHECK(arch_supports_lora("qwen35", true));
    CHECK(arch_supports_lora("qwen35moe", false));
    CHECK(arch_supports_lora("qwen3", false));
    CHECK(arch_supports_lora("gemma4", false));
    CHECK(arch_supports_lora("gemma4", true));
    CHECK(arch_supports_lora("qwen4exp", false));
    CHECK(arch_supports_lora("deepseek4", false));
    CHECK(arch_supports_lora("deepseek4", true));
    CHECK(arch_supports_lora("deepseek41", false));
    CHECK(!arch_supports_lora("deepseek41", true));
    CHECK(arch_supports_lora("inkling2", false));
    CHECK(arch_supports_lora("inkling2_loop", false));
    CHECK(!arch_supports_lora("laguna", false));
    CHECK(!arch_supports_lora("bailingmoe3", false));

    BackendArgs args;
    args.model_path = "/nonexistent/model.gguf";
    args.loras.push_back(LoraAdapterSpec{"/nonexistent/adapter.gguf", 0.75f});

    for (const char * ok_arch : {"qwen35", "qwen35moe", "qwen3", "gemma4",
                                 "qwen4exp", "deepseek4", "deepseek41",
                                 "inkling2", "inkling2_loop"}) {
        CHECK(gate_result(args, ok_arch, PlacementBackend::Hip).empty());
    }
    for (const char * cuda_arch : {"qwen35", "qwen35moe", "qwen3", "gemma4",
                                   "qwen4exp", "deepseek4", "deepseek41"}) {
        CHECK(gate_result(args, cuda_arch, PlacementBackend::Cuda).empty());
    }

    for (const char * bad_arch : {"laguna", "bailingmoe3"}) {
        const std::string err = gate_result(args, bad_arch, PlacementBackend::Hip);
        CHECK(!err.empty());
        CHECK(err.find("--lora is not supported") != std::string::npos);
    }

    // Local layer-split placement is accepted on layer-split-capable LoRA arches
    // (qwen35, gemma4, deepseek4) and rejected on non-layer-split or unsupported arches.
    BackendArgs split = args;
    split.device.split_mode = TargetSplitMode::Layer;
    split.device.layer_split_gpus = {0, 1};
    split.device.layer_split_backends = {PlacementBackend::Hip, PlacementBackend::Hip};
    CHECK(gate_result(split, "qwen35", PlacementBackend::Hip).empty());
    CHECK(gate_result(split, "gemma4", PlacementBackend::Hip).empty());
    CHECK(gate_result(split, "deepseek4", PlacementBackend::Hip).empty());

    BackendArgs split_cuda = args;
    split_cuda.device.backend = PlacementBackend::Cuda;
    split_cuda.device.split_mode = TargetSplitMode::Layer;
    split_cuda.device.layer_split_gpus = {0, 1};
    split_cuda.device.layer_split_backends = {PlacementBackend::Cuda, PlacementBackend::Cuda};
    CHECK(gate_result(split_cuda, "qwen35", PlacementBackend::Cuda).empty());
    CHECK(gate_result(split_cuda, "gemma4", PlacementBackend::Cuda).empty());
    CHECK(gate_result(split_cuda, "deepseek4", PlacementBackend::Cuda).empty());

    CHECK(gate_result(split, "deepseek41", PlacementBackend::Hip).find("layer-split") !=
          std::string::npos);
    CHECK(gate_result(split, "qwen35moe", PlacementBackend::Hip).find("layer-split") !=
          std::string::npos);
    CHECK(gate_result(split, "laguna", PlacementBackend::Hip).find("--lora is not supported") !=
          std::string::npos);

    // Remote target shard IPC, tensor-parallel, and cluster placements are rejected.
    BackendArgs remote_split = split;
    remote_split.device.layer_split_backends = {PlacementBackend::Cuda, PlacementBackend::Hip};
    remote_split.remote_target_shard.ipc_bin = "/usr/local/bin/luce_server";
    CHECK(gate_result(remote_split, "qwen35", PlacementBackend::Cuda).find("remote target shard") !=
          std::string::npos);
    CHECK(gate_result(remote_split, "gemma4", PlacementBackend::Cuda).find("remote target shard") !=
          std::string::npos);
    CHECK(gate_result(remote_split, "deepseek4", PlacementBackend::Cuda).find("remote target shard") !=
          std::string::npos);

    BackendArgs tp = args;
    tp.device.backend = PlacementBackend::Cuda;
    tp.device.split_mode = TargetSplitMode::Tensor;
    tp.device.layer_split_gpus = {0, 1};
    tp.device.layer_split_backends = {PlacementBackend::Cuda, PlacementBackend::Cuda};
    CHECK(gate_result(tp, "qwen35", PlacementBackend::Cuda).find("tensor-parallel") !=
          std::string::npos);

    BackendArgs cl = args;
    cl.cluster.size = 2;
    cl.cluster.rank = 0;
    CHECK(gate_result(cl, "deepseek4", PlacementBackend::Hip).find("cluster") !=
          std::string::npos);

    // Empty path and non-finite scale are rejected.
    BackendArgs empty_path = args;
    empty_path.loras[0].path.clear();
    CHECK(!gate_result(empty_path, "qwen35", PlacementBackend::Hip).empty());

    BackendArgs nan_scale = args;
    nan_scale.loras[0].scale = std::numeric_limits<float>::quiet_NaN();
    CHECK(!gate_result(nan_scale, "qwen35", PlacementBackend::Hip).empty());
}

};
}  // namespace

TEST_CASE(FeatureGateFixture, feature_gate_suite) {
    test_feature_gate_rejects_undetected_arch();
    test_feature_gate_requires_compiled_target_backend();
    test_feature_gate_ipc_options_require_ipc_binary();
    test_feature_gate_mixed_draft_placement_requires_ipc();
    test_feature_gate_draft_block_size_requires_local_draft();
    test_draft_block_size_override_respects_checkpoint_horizon();
    test_feature_gate_pflash_requires_drafter_and_supported_arch();
    test_feature_gate_ds4_pflash_rejects_layer_split();
    test_feature_gate_validates_target_split_topology();
    test_feature_gate_tensor_parallel_requirements();
    test_feature_gate_ds4_prefill_requires_deepseek4();
    test_feature_gate_approximate_ds4_prefill_requires_local_hip();
    test_feature_gate_ds4_decode_options_require_monolithic_hip();
    test_feature_gate_expert_placement_by_architecture();
    test_feature_gate_remote_draft_requires_supported_arch();
    test_feature_gate_layer_split_requires_supported_arch();
    test_feature_gate_paged_attention_requires_monolithic_backend();
    test_feature_gate_paged_attention_allows_fixed_local_chains();
    test_feature_gate_parallel_and_kv_pool_rules();
    test_feature_warnings_silent_when_supported();
    test_feature_warnings_report_inert_draft();
    test_feature_warnings_report_inert_decode_tunables();
    test_feature_warnings_report_inert_moe_options();
    test_model_capability_tables();
    test_qwen4exp_mtp_options();
    test_feature_gate_vision_projector_by_architecture();
    test_deepseek41_paged_unqualified_switches();
    test_feature_gate_kvflash_requires_reading_arch();
    test_inkling2_hip_only_and_verify_width();
    test_paged_kv_auto_pool_sizing();
    test_feature_gate_ple_requires_qwen4exp();
    test_feature_gate_muse_glimmer_and_nemochonk_pflash_and_concurrency();
    test_feature_gate_lora_by_architecture_and_placement();
}
