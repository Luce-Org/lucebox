// Cross-feature compatibility gate — see feature_gate.h for what belongs here.

#include "feature_gate.h"

#include "model_capabilities.h"
#include "paged_attention_config.h"

#include <climits>
#include <cmath>

namespace luce::common {

std::string check_feature_compatibility(
    const BackendArgs & args,
    const BackendAdmissionContext & admission,
    const std::string & arch,
    PlacementBackend    target_backend,
    PlacementBackend    compiled_backend)
{
    if (arch.empty()) {
        return "failed to detect model architecture";
    }

    // Only the backends marked kvflash in model_capabilities.h read
    // LUCE_KVFLASH; on any other architecture --kvflash would be dropped
    // without a word.
    if (admission.kvflash_requested() && !arch_supports_kvflash(arch)) {
        std::string supported;
        for (const ArchCapabilities & caps : kArchCapabilities) {
            if (!caps.kvflash) continue;
            if (!supported.empty()) supported += ", ";
            supported += caps.arch;
        }
        return "--kvflash is not supported on architecture '" + arch +
               "' (supported: " + supported + ")";
    }

    if (arch_is_inkling2_family(arch) && target_backend != PlacementBackend::Hip) {
        return arch + " is only supported on AMD ROCm (HIP) backends";
    }

    if ((arch == "qwen4exp" || arch_is_inkling2_family(arch)) &&
        (args.verify_width < 0 || args.verify_width > 8)) {
        return arch + " --verify-width expects 0 (auto), 1 (off), or 2..8 (fixed k=1..7)";
    }

    if (args.chunk <= 0) {
        return "--chunk must be a positive integer";
    }

    if (args.device.fit_ctx && !arch_supports_fit_ctx(arch)) {
        return "--max-ctx auto is not supported on architecture '" + arch +
               "' (supported: qwen4exp, inkling2)";
    }

    // ── target placement × compiled backend
    if (target_backend != compiled_backend) {
        return "--target-device=" + placement_device_name(args.device) +
               " is unsupported in this binary (compiled backend: " +
               placement_backend_name(compiled_backend) + ")";
    }

    const PlacementBackend draft_backend =
        args.draft_device.backend == PlacementBackend::Auto
            ? target_backend
            : args.draft_device.backend;
    const bool draft_placement_used =
        admission.pflash_enabled || args.draft_path.has_value();
    const bool mixed_draft_placement =
        draft_placement_used && target_backend != draft_backend;

    // ── IPC auxiliary options × IPC enablement
    if (!args.remote_draft.enabled() &&
        args.remote_draft.has_aux_options()) {
        return "--draft-ipc-work-dir and --draft-ipc-ring-cap require "
               "--draft-ipc-bin";
    }
    if (!args.remote_target_shard.enabled() &&
        args.remote_target_shard.has_aux_options()) {
        return "--target-shard-ipc-work-dir requires --target-shard-ipc-bin";
    }

    // DeepSeek V4.1 has no layer-split path, which a remote target shard uses.
    if (arch == "deepseek41" && args.remote_target_shard.enabled()) {
        return "--target-shard-ipc-bin is not implemented for DeepSeek V4.1 (see server/docs/DS41.md)";
    }

    // ── vision projector × architecture / placement
    // DeepSeek V4 Vision and DeepSeek V4.1 Flash share the DeepSeek4 image
    // path; Qwen3.5/3.8 and Qwen4Exp share the Qwen3VL vision tower.
    const bool deepseek_vision = arch_is_deepseek4_family(arch);
    const bool qwen_vision = (arch == "qwen35" || arch == "qwen4exp");
    const bool nemochonk_vision = arch == "nemochonk";
    const bool muse_glimmer_vision = (arch == "muse_glimmer" || arch == "muse-glimmer");
    if (args.mmproj_path.has_value()) {
        if ((!deepseek_vision && !qwen_vision && !nemochonk_vision && !muse_glimmer_vision) ||
            args.device.is_layer_split() ||
            args.device.is_tensor_parallel() || args.remote_target_shard.enabled() ||
            (deepseek_vision && args.max_concurrency != 1 && !args.paged_attention)) {
            return "--mmproj requires a local DeepSeek4, Qwen3.5, Qwen4Exp, NemoChonk or MuseGlimmer backend that is not "
                   "split across GPUs by layer or tensor (DeepSeek4 batching needs --paged-attention)";
        }
        if (deepseek_vision && target_backend != PlacementBackend::Hip) {
            return "--mmproj with DeepSeek4 requires a HIP backend";
        }
        // qwen4exp's concurrent engine routes image requests through their
        // own cold AR slot path (no batched image payload), so any supported
        // slot count is accepted here; --mmproj-device stays DeepSeek/NemoChonk.
    }
    if (args.mmproj_device.has_value()) {
        if (!args.mmproj_path.has_value() ||
            (!deepseek_vision && !nemochonk_vision && !muse_glimmer_vision) ||
            args.mmproj_device->backend != PlacementBackend::Hip ||
            args.mmproj_device->gpu == args.device.gpu) {
            return "--mmproj-device needs --mmproj, a DeepSeek4, NemoChonk or MuseGlimmer target, and a HIP GPU "
                   "other than the target's";
        }
    }
    if (args.ple_path.has_value() && arch != "qwen4exp") {
        return "--ple is only supported for qwen4exp models";
    }

    // ── LoRA adapters × architecture / placement
    // Failing fast ensures an operator-requested --lora adapter is never
    // silently dropped on an unsupported architecture or split placement.
    if (!args.loras.empty()) {
        for (const LoraAdapterSpec & spec : args.loras) {
            if (spec.path.empty()) {
                return "--lora requires a non-empty adapter path";
            }
            if (!std::isfinite(spec.scale)) {
                return "--lora-scale requires a finite float value";
            }
        }
        if (!arch_supports_lora(arch, /*is_layer_split=*/false)) {
            std::string supported;
            for (const ArchCapabilities & caps : kArchCapabilities) {
                if (caps.lora == FeatureSupport::Never) continue;
                if (!supported.empty()) supported += ", ";
                supported += caps.arch;
            }
            return "--lora is not supported on architecture '" + arch +
                   "' (supported: " + supported + ")";
        }
        if (args.device.is_tensor_parallel() ||
            args.remote_target_shard.enabled() ||
            args.cluster.enabled()) {
            return "--lora is not supported with tensor-parallel, "
                   "remote target shard, or cluster placement";
        }
        if (args.device.is_layer_split() &&
            !arch_supports_lora(arch, /*is_layer_split=*/true)) {
            return "--lora with layer-split placement is not supported on architecture '" +
                   arch + "'";
        }
    }

    // ── PFlash enablement × drafter model
    if (admission.pflash_enabled &&
        !admission.pflash_drafter_configured) {
        return "--pflash on requires --prefill-drafter";
    }
    if (admission.pflash_enabled && arch_is_deepseek4_family(arch) &&
        (args.device.is_layer_split() || args.remote_target_shard.enabled())) {
        return "--pflash on is not supported with DeepSeek4 layer splitting";
    }

    // ── target/draft backend mixing × remote draft IPC
    if (mixed_draft_placement && !args.remote_draft.enabled()) {
        return "mixed target/draft backends require --draft-ipc-bin "
               "(target=" + std::string(placement_backend_name(target_backend)) +
               " draft=" + placement_backend_name(draft_backend) + ")";
    }
    if (!mixed_draft_placement && args.remote_draft.enabled()) {
        return "--draft-ipc-bin is only needed for mixed target/draft "
               "backends (target=" +
               std::string(placement_backend_name(target_backend)) +
               " draft=" + placement_backend_name(draft_backend) + ")";
    }
    // ── target split structure and remote backend topology
    const bool tensor_mode =
        args.device.split_mode == TargetSplitMode::Tensor;
    if (!args.device.is_layer_split() &&
        !args.device.layer_split_weights.empty()) {
        return tensor_mode
            ? "--target-layer-split is incompatible with tensor parallelism"
            : "--target-layer-split requires --target-devices";
    }
    if (args.device.is_multi_device() || tensor_mode) {
        const std::string placement_error =
            validate_device_placement(args.device, /*device_count=*/-1);
        if (!placement_error.empty()) {
            return "bad target placement: " + placement_error;
        }
    }

    // The target-only implementation is deliberately narrow: every rank must
    // be a local CUDA device and target-replacing features are unsupported.
    if (tensor_mode) {
        if (arch != "qwen35") {
            return "tensor parallelism is currently supported only for dense qwen35";
        }
        if (target_backend != PlacementBackend::Cuda ||
            compiled_backend != PlacementBackend::Cuda) {
            return "tensor parallelism currently requires local CUDA devices";
        }
        if (args.device.is_mixed_layer_split()) {
            return "tensor parallelism requires homogeneous local devices";
        }
        if (args.remote_target_shard.enabled()) {
            return "tensor parallelism is incompatible with --target-shard-ipc-bin";
        }
        if (admission.pflash_enabled) {
            return "tensor parallelism does not yet support prefill compression";
        }
    }

    const bool mixed_target_split =
        args.device.is_layer_split() &&
        args.device.is_mixed_layer_split();
    if (mixed_target_split) {
        if (!args.remote_target_shard.enabled()) {
            return "mixed-backend target layer split requires "
                   "--target-shard-ipc-bin";
        }

        size_t remote_begin = 0;
        while (remote_begin < args.device.layer_split_gpus.size() &&
               args.device.layer_split_backend(remote_begin) ==
                   compiled_backend) {
            ++remote_begin;
        }
        if (remote_begin == 0 ||
            remote_begin >= args.device.layer_split_gpus.size()) {
            return "mixed-backend target layer split currently supports "
                   "one local backend group followed by one remote backend "
                   "group";
        }

        const PlacementBackend remote_backend =
            args.device.layer_split_backend(remote_begin);
        for (size_t i = remote_begin;
             i < args.device.layer_split_gpus.size();
             ++i) {
            if (args.device.layer_split_backend(i) != remote_backend) {
                return "mixed-backend target layer split currently supports "
                       "only one backend boundary";
            }
        }
    }

    // ── layer split × architecture
    // qwen35moe and qwen3 have no layer-split adapter. Their factory cases
    // hand the split DevicePlacement to a monolithic backend, which reads
    // only the primary GPU — the extra devices are silently unused. Reject
    // instead: a multi-device placement that quietly becomes single-device
    // fails later as an out-of-memory, far from its cause.
    if (args.device.is_layer_split() && !arch_supports_layer_split(arch)) {
        return "model architecture '" + arch +
               "' has no layer-split path; --target-devices would run on " +
               placement_device_name(args.device) + " alone";
    }

    // ── remote draft execution × architecture
    if (args.remote_draft.enabled() && args.draft_path.has_value() &&
        !arch_supports_remote_draft(arch)) {
        return "model architecture '" + arch +
               "' does not support remote draft execution";
    }

    // ── mixed-backend PFlash × architecture
    if (admission.pflash_enabled && mixed_draft_placement &&
        !arch_supports_pflash_compression(arch)) {
        return "model architecture '" + arch +
               "' does not support PFlash compression";
    }

    // A block-size override changes the local draft graph itself. Remote
    // drafters own that shape in the IPC process and cannot be resized here.
    if (args.draft_block_size != 0) {
        if (!args.draft_path.has_value()) {
            return "--draft-block-size requires --draft";
        }
        if (args.remote_draft.enabled()) {
            return "--draft-block-size requires an in-process draft";
        }
    }

    const bool concurrent_local_chain =
        (arch == "qwen35" || arch == "muse_glimmer" || arch == "muse-glimmer") &&
        args.paged_attention &&
        args.max_concurrency > 1 && args.draft_path.has_value() &&
        !args.ddtree_mode && !args.remote_draft.enabled() &&
        !args.device.is_layer_split() &&
        !args.device.is_tensor_parallel() &&
        !args.remote_target_shard.enabled() &&
        target_backend == draft_backend &&
        args.device.gpu == args.draft_device.gpu &&
        args.fa_window == 0;

    const bool concurrent_deepseek41_dspark =
        arch == "deepseek41" &&
        args.paged_attention &&
        args.draft_path.has_value() &&
        !args.ddtree_mode && !args.remote_draft.enabled() &&
        !args.device.is_layer_split() &&
        !args.device.is_tensor_parallel() &&
        !args.remote_target_shard.enabled() &&
        target_backend == PlacementBackend::Hip &&
        draft_backend == PlacementBackend::Hip &&
        args.fa_window == 0;

    if (concurrent_local_chain &&
        admission.draft_residency == DraftResidencyPolicy::RequestScoped) {
        return "concurrent DFlash2 does not support "
               "--draft-residency=request-scoped";
    }

    // ── --paged-attention × architecture, placement, and decode features
    // Paged decode swaps the contiguous K/V cache for a block table owned by
    // a monolithic Qwen or DeepSeek backend. All are errors rather than
    // warnings: running dense
    // instead would hide the memory behavior the flag was chosen for.
    if (args.paged_attention) {
        if (!arch_supports_paged_attention(arch, /*is_layer_split=*/false)) {
            return "--paged-attention requires a dense Qwen3.5/Qwen3.6, "
                   "DeepSeek4, or MuseGlimmer target (architecture '" + arch +
                   "' has no paged decode path)";
        }
        // No rule for "requires a CUDA or HIP build": those are the only two
        // backends this binary can be configured with, and GGML_OP_PAGED_ATTN
        // is compiled into both.
        if (args.device.is_layer_split() ||
            args.remote_target_shard.enabled()) {
            return "--paged-attention requires one local target device";
        }
        if ((args.draft_path.has_value() || args.remote_draft.enabled()) &&
            !concurrent_local_chain && !concurrent_deepseek41_dspark) {
            return "--paged-attention requires autoregressive decode without a "
                   "draft, concurrent local same-device DFlash2 chains, or "
                   "local DeepSeek V4.1 DSpark";
        }
        if (args.ddtree_mode) {
            return "--paged-attention does not support DDTree";
        }
        if (args.fa_window != 0) {
            return "--paged-attention requires full attention (--fa-window 0)";
        }
        // Only concurrent paged architectures marked pflash_concurrent compress
        // beside paged decode: their drafter scores on a thread of its own
        // while the slots keep decoding, in memory the KV pool leaves free.
        if (admission.pflash_enabled &&
            (args.max_concurrency <= 1 || !arch_supports_concurrent_pflash(arch))) {
            return "--paged-attention combines with PFlash prefill compression "
                   "only for concurrent dense Qwen3.5 or Muse Glimmer serving "
                   "(--max-concurrency > 1)";
        }
        if (admission.fixed_kvflash_requested() &&
            (args.max_concurrency <= 1 || arch != "qwen35")) {
            return "--paged-attention cannot be combined with KVFlash "
                   "(requires dense Qwen3.5 with --max-concurrency > 1)";
        }
        if (arch_is_deepseek4_family(arch)) {
            if (target_backend != PlacementBackend::Hip) {
                return "DeepSeek4 paged attention requires a local HIP target";
            }
            if (args.ds4_prefill_mode != PrefillAttentionMode::Exact &&
                args.ds4_prefill_mode != PrefillAttentionMode::Sparse) {
                return "DeepSeek4 paged attention requires --ds4-prefill exact "
                       "or sparse";
            }
            if (args.ds4_fused_decode || args.ds4_fused_verify_f16_kv) {
                return "DeepSeek4 paged attention requires non-fused "
                       "autoregressive decode";
            }
        }
        // The pool rounds max_ctx up to a whole number of blocks, so the top
        // of the range is what can be rounded without overflowing int.
        if (args.device.max_ctx <= 0 ||
            args.device.max_ctx > INT_MAX - PAGED_BLOCK_SIZE + 1) {
            return "--paged-attention requires a positive --max-ctx small "
                   "enough to round up to whole blocks";
        }
    }

    // ── --max-concurrency × model sequence-engine support
    // Concurrent decode slots are implemented by model-specific engines.
    // Most currently use paged K/V; qwen4exp v1 keeps full per-slot caches.
    // The common scheduler does not require a particular
    // model-state representation; each backend owns whatever per-slot state
    // its graph needs alongside one block-table column per sequence.
    // Everything the paged cluster above rejects is transitively rejected,
    // so the rules here are only about the flag pair itself.
    if (args.max_concurrency < 1) {
        return "--max-concurrency must be at least 1";
    }
    const int arch_conc_cap = arch_max_concurrency_cap(arch, LUCE_MAX_CONCURRENCY);
    if (args.max_concurrency > arch_conc_cap) {
        if (arch_conc_cap < LUCE_MAX_CONCURRENCY) {
            return "--max-concurrency must be at most " +
                   std::to_string(arch_conc_cap) + " for " + arch;
        }
        return "--max-concurrency must be at most " +
               std::to_string(LUCE_MAX_CONCURRENCY);
    }
    if (args.max_concurrency > 1) {
        // Concurrent serving compresses on the scheduler's PFlash thread,
        // which only architectures marked pflash_concurrent have; any other
        // model would serve every prompt uncompressed.
        if (admission.pflash_enabled && !arch_supports_concurrent_pflash(arch)) {
            return "PFlash prefill compression with --max-concurrency > 1 is "
                   "supported only for dense Qwen3.5, Muse Glimmer, and "
                   "NemoChonk (use --max-concurrency 1)";
        }
        if (!args.paged_attention) {
            if (!arch_supports_full_cache_concurrency(arch))
                return "--max-concurrency requires --paged-attention";
            if (arch_is_inkling2_family(arch)) {
                const bool draft_disabled =
                    args.verify_width == 1 ||
                    !args.draft_path.has_value() ||
                    *args.draft_path == "0" || *args.draft_path == "off" ||
                    *args.draft_path == "none";
                if (draft_disabled) {
                    return "inkling2 concurrent serving requires a 2DSD --draft";
                }
            }
            if (args.kv_pool_tokens != 0)
                return arch + " full-cache concurrency does not use --kv-pool-tokens";
            if (args.device.max_ctx <= 0 && !args.device.fit_ctx)
                return arch + " full-cache concurrency requires a positive --max-ctx";
            if (args.device.is_layer_split() || args.device.is_tensor_parallel() ||
                args.remote_target_shard.enabled())
                return arch + " full-cache concurrency requires one local target device";
        }
        // Physical capacity is memory-derived and capped independently of the
        // logical slot count, so max-concurrency no longer multiplies max_ctx
        // in the pool's tensor address space.
    }
    if (args.kv_pool_tokens != 0) {
        if (args.max_concurrency <= 1) {
            return "--kv-pool-tokens requires --max-concurrency greater than 1";
        }
        const int64_t chain_scratch = concurrent_local_chain
            ? (int64_t)args.max_concurrency * paged_token_capacity(16)
            : 0;
        const int64_t max_pool_tokens =
            ((int64_t)INT32_MAX - PAGED_BLOCK_SIZE - chain_scratch) /
            PAGED_BLOCK_SIZE * PAGED_BLOCK_SIZE;
        if (args.kv_pool_tokens < PAGED_BLOCK_SIZE ||
            args.kv_pool_tokens > max_pool_tokens) {
            return "--kv-pool-tokens must be in [" +
                   std::to_string(PAGED_BLOCK_SIZE) + ", " +
                   std::to_string(max_pool_tokens) + "]";
        }
    }

    // ── --ds4-prefill × architecture
    if (args.ds4_prefill_mode_set && !arch_is_deepseek4_family(arch)) {
        return "--ds4-prefill is only valid for deepseek4 models (detected '" +
               arch + "')";
    }

    // Approximate prefill and fused decode are implemented only in the
    // monolithic HIP DeepSeek4 backend. Expert top-k is model policy handled
    // by either monolithic backend, but the layer-split adapter does not yet
    // propagate it.
    const bool monolithic_ds4 =
        arch_is_deepseek4_family(arch) &&
        target_backend == PlacementBackend::Hip &&
        !args.device.is_layer_split() &&
        !args.remote_target_shard.enabled();
    const bool local_ds4 =
        arch_is_deepseek4_family(arch) &&
        !args.device.is_layer_split() &&
        !args.remote_target_shard.enabled();

    // ── approximate --ds4-prefill × placement
    if (arch_is_deepseek4_family(arch) &&
        prefill_attention_mode_is_approximate(args.ds4_prefill_mode) &&
        !monolithic_ds4) {
        return std::string("DS4 ") +
               prefill_attention_mode_name(args.ds4_prefill_mode) +
               " prefill requires a single local HIP target; use "
               "--ds4-prefill exact for split, remote, or CUDA placement";
    }

    // ── --ds4-fused-decode × placement
    if (args.ds4_fused_decode && !monolithic_ds4) {
        return "--ds4-fused-decode currently requires single-device HIP "
               "DeepSeek4";
    }

    // ── --ds4-fused-verify-f16-kv × placement
    if (args.ds4_fused_verify_f16_kv && !monolithic_ds4) {
        return "--ds4-fused-verify-f16-kv currently requires single-device "
               "HIP DeepSeek4";
    }

    // ── --ds4-expert-top-k × architecture/adapter
    if (args.ds4_expert_top_k != 0 && !local_ds4) {
        return "--ds4-expert-top-k currently requires a single local "
               "DeepSeek4 backend";
    }

    // ── --verify-expert-budget × architecture/adapter
    if (args.verify_expert_budget != 0 && !local_ds4) {
        return "--verify-expert-budget is supported only on a single local "
               "DeepSeek4/4.1 backend";
    }

    // ── expert placement × architecture/adapter
    const bool qwen4exp_split = arch == "qwen4exp" && args.expert_device.has_value();
    if (!args.expert_placement.empty() && !local_ds4 && !qwen4exp_split) {
        return "--expert-placement requires a single local DeepSeek4 backend, "
               "or Qwen3.8-Flash-Next with --expert-device";
    }

    // ── routing files × architecture/adapter
    if ((!args.ds4_router_bias.empty() || !args.ds4_protected_experts.empty()) && !local_ds4) {
        return "--ds4-router-bias and --ds4-protected-experts require a single "
               "local DeepSeek4 backend";
    }

    return {};
}

namespace {

// Emit "<flag> ignored: ..." when a requested option does not reach the
// backend for this architecture and placement. `supported_monolithic` lets
// the message distinguish "this architecture never supports it" from "this
// architecture supports it, but not when layer-split".
void warn_inert(std::vector<std::string> & out,
                bool requested,
                bool supported_here,
                bool supported_monolithic,
                bool is_layer_split,
                const std::string & arch,
                const char * flag,
                const char * feature) {
    if (!requested || supported_here) return;
    if (is_layer_split && supported_monolithic) {
        out.push_back(std::string(flag) + " ignored: architecture '" + arch +
                      "' provides " + feature +
                      " only on single-device placement");
    } else {
        out.push_back(std::string(flag) + " ignored: architecture '" + arch +
                      "' has no " + feature + " support");
    }
}

}  // namespace

std::vector<std::string> collect_feature_warnings(
    const BackendArgs & args,
    const std::string & arch)
{
    std::vector<std::string> out;
    // create_backend() also hands deepseek4 to its layer-split adapter for a
    // remote target shard on one local device; that adapter drops the same
    // options as an explicit split.
    const bool split = args.device.is_layer_split() ||
        (arch_is_deepseek4_family(arch) && args.remote_target_shard.enabled());

    // Each entry pairs a requested option with the capability predicate for
    // the field create_backend() would have to forward for it to take effect.
    warn_inert(out, args.draft_path.has_value(),
               arch_supports_decode_draft(arch, split),
               arch_supports_decode_draft(arch, false),
               split, arch, "--draft", "speculative decode");

    warn_inert(out, args.ddtree_mode,
               arch_supports_ddtree(arch, split),
               arch_supports_ddtree(arch, false),
               split, arch, "--ddtree", "DDTree speculative decode");

    warn_inert(out, args.verify_width != 0,
               arch_supports_verify_width(arch, split),
               arch_supports_verify_width(arch, false),
               split, arch, "--verify-width", "chain-spec verify width");

    warn_inert(out, args.draft_block_size != 0,
               arch_supports_draft_block_size(arch, split),
               arch_supports_draft_block_size(arch, false),
               split, arch, "--draft-block-size", "draft block-size override");

    warn_inert(out, args.fa_window != 0,
               arch_supports_fa_window(arch, split),
               arch_supports_fa_window(arch, false),
               split, arch, "--fa-window", "flash-attention sliding window");

    warn_inert(out, args.draft_swa_window != 0,
               arch_supports_draft_swa(arch, split),
               arch_supports_draft_swa(arch, false),
               split, arch, "--draft-swa", "draft sliding-window attention");

    const bool spec_verify_tree_mono =
        arch == "qwen35" || arch == "qwen35moe" || arch_is_muse_glimmer_family(arch);
    const bool spec_verify_chain_mono =
        arch == "nemochonk" || arch_is_deepseek4_family(arch);
    const bool spec_verify_mono =
        spec_verify_tree_mono ||
        (spec_verify_chain_mono && args.spec_verify_mode == ZeSpecMode::Monotone);
    const bool spec_verify_here =
        spec_verify_mono && (!split || arch_is_muse_glimmer_family(arch));
    warn_inert(out, args.spec_verify_mode != ZeSpecMode::Off,
               spec_verify_here, spec_verify_mono,
               split, arch, "--spec-verify", "sampled speculative verification");

    // MoE-only backend requests. These drive the LUCE_QWEN35MOE_* /
    // LUCE_LAGUNA_* env vars, which a dense backend never reads.
    if (args.routing_stats_requested && !arch_has_expert_offload(arch)) {
        out.push_back("--freq/--collect-routing ignored: architecture '" +
                      arch + "' has no expert routing to record");
    }
    if (args.adaptive_experts_requested && !arch_has_expert_offload(arch)) {
        out.push_back("--adaptive-experts ignored: architecture '" + arch +
                      "' has no expert-count gating");
    }

    return out;
}

}  // namespace luce::common
