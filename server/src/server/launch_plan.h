// Pure, GPU-free launch policy unification for `--target-device auto`,
// `--pflash auto|on|off`, `--kvflash`, `--draft-residency`, and multi-GPU
// default profile fallback.
//
// Keeps all cross-flag resolution in pure functions over `BackendArgs` and
// `PFlashLaunchState` so both `server_main.cpp` and the CPU policy test suite
// (`test_feature_gate`) execute the exact same pipeline.

#pragma once

#include "common/backend_args.h"
#include "common/model_capabilities.h"
#include "placement/device_select.h"
#include "placement/draft_residency.h"
#include "placement/pflash_placement.h"
#include "server/admission.h"
#include "server/launch_profiles.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace luce::server {

// Shared strict integer / auto value parsers used by both server_main.cpp and
// the model-card invariant lint so profile tokens cannot diverge from CLI rules.
inline bool parse_strict_positive_int(std::string_view value, int & out) {
    if (value.empty()) return false;
    int parsed = 0;
    const auto res = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (res.ec != std::errc{} || res.ptr != value.data() + value.size() || parsed <= 0) {
        return false;
    }
    out = parsed;
    return true;
}

inline bool parse_strict_nonneg_int(std::string_view value, int & out) {
    if (value.empty()) return false;
    int parsed = 0;
    const auto res = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (res.ec != std::errc{} || res.ptr != value.data() + value.size() || parsed < 0) {
        return false;
    }
    out = parsed;
    return true;
}

inline bool parse_chunk_arg(std::string_view value, bool & is_auto, int & chunk_out) {
    if (value == "auto") {
        is_auto = true;
        return true;
    }
    int parsed = 0;
    if (!parse_strict_positive_int(value, parsed)) return false;
    is_auto = false;
    chunk_out = parsed;
    return true;
}

inline bool parse_max_ctx_arg(std::string_view value, bool & is_auto, int & max_ctx_out) {
    if (value == "auto") {
        is_auto = true;
        return true;
    }
    int parsed = 0;
    if (!parse_strict_positive_int(value, parsed)) return false;
    is_auto = false;
    max_ctx_out = parsed;
    return true;
}

// Largest context (multiple of `step`, up to `upper_ctx`) whose resident PFlash
// drafter + scoring workspace fits on an off-target GPU with `free_bytes` free.
// Uses the exact same reserve + headroom contract as `device_select.h`.
inline int max_ctx_for_off_target_pflash_gpu(uint64_t free_bytes,
                                             long long drafter_weight_bytes,
                                             int upper_ctx,
                                             int step = 4096) {
    using namespace luce::common;
    if (upper_ctx < step) return 0;
    auto fits = [&](int ctx) {
        const uint64_t reserve =
            (uint64_t) pflash_concurrent_reserve_bytes(drafter_weight_bytes, ctx);
        return auto_device_required_bytes(reserve) <= free_bytes;
    };
    if (fits(upper_ctx)) return upper_ctx;
    if (!fits(step)) return 0;
    int lo = step;
    int hi = (upper_ctx / step) * step;
    while (hi - lo > step) {
        const int mid = ((lo + hi) / 2) / step * step;
        if (fits(mid)) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Separates immutable user CLI intent from derived placement/PFlash state.
// Embedded directly inside ModelOptions so auto-placement never overwrites
// whether the operator explicitly pinned `--draft-device` or
// `--prefill-drafter-device`.
struct PFlashLaunchState {
    // Immutable operator inputs.
    bool pflash_set = false;                      // --pflash on|off explicitly passed
    bool pflash_drafter_configured = false;       // --prefill-drafter non-empty
    long long pflash_drafter_weight_bytes = 0;    // file size of --prefill-drafter
    std::optional<luce::common::DevicePlacement> user_pflash_drafter_device; // --prefill-drafter-device
    bool user_draft_device_set = false;           // --draft-device given explicitly
    bool user_paged_attention_set = false;        // --paged-attention given explicitly
    bool user_pflash_skip_park_set = false;       // --prefill-skip-park given explicitly
    luce::common::DraftResidencyPolicy draft_residency =
        luce::common::DraftResidencyPolicy::Auto;

    // Derived outputs (computed by resolve_auto_launch_placement / derive_post_placement_pflash).
    bool pflash_enabled = false;
    bool pflash_skip_park = false;
    int  auto_pflash_drafter_gpu = -1;            // >=0 when --target-device auto placed PFlash off-target
    bool auto_draft_gpu_placed = false;           // true when --target-device auto moved decode drafter
    bool pflash_pin_rejected = false;             // true when --pflash auto dropped a bad pinned GPU
    std::optional<uint64_t> off_target_pflash_free_bytes; // queried free bytes on separate PFlash GPU
    int  pflash_drafter_gpu = 0;
    bool pflash_drafter_off_target = false;
    bool pflash_remote_drafter = false;
    luce::common::RemoteDraftConfig pflash_remote;

    luce::common::DevicePlacement effective_pflash_drafter_device(
        const luce::common::DevicePlacement & draft_device,
        luce::common::PlacementBackend compiled) const {
        if (user_pflash_drafter_device && !pflash_pin_rejected) return *user_pflash_drafter_device;
        if (auto_pflash_drafter_gpu >= 0) {
            luce::common::DevicePlacement d;
            d.backend = compiled;
            d.gpu = auto_pflash_drafter_gpu;
            return d;
        }
        return draft_device;
    }

    // Whether the effective draft placement is concrete (explicit or auto-placed).
    bool draft_device_explicit_or_auto() const {
        return user_draft_device_set || auto_draft_gpu_placed;
    }
};

// Pre-measured memory inputs supplied by server_main.cpp (or unit tests) so
// launch policy never links GGUF or GPU runtime libraries into test_feature_gate.
struct AutoPlacementSizing {
    luce::common::GgufModelMemory mem;
    uint64_t kv_bytes = 0;
    uint64_t kv_bytes_c1 = 0;
    uint64_t draft_bytes = 0;
    uint64_t rollback_bytes = 0;
    uint64_t draft_bytes_no_pflash = 0;
    uint64_t rollback_bytes_no_pflash = 0;
    uint64_t draft_bytes_c1 = 0;
    uint64_t rollback_bytes_c1 = 0;
    uint64_t draft_bytes_c1_no_pflash = 0;
    uint64_t rollback_bytes_c1_no_pflash = 0;
    int      qwen4_kvflash_pool = 0;
    bool     inkling2_2dsd = false;
};

struct AutoLaunchOutcome {
    bool ok = false;
    luce::common::AutoPlacement placement;
    uint64_t final_kv_bytes = 0;
    uint64_t active_pflash_bytes = 0;
    bool rolled_back_profile = false;
    std::string error;
    std::vector<std::string> notices;
};

// Undo flags injected by an auto-applied multi-GPU default profile when falling
// back to a single GPU, preserving any explicit operator flags.
inline void rollback_multi_gpu_profile_flags(
    const std::vector<std::string> & profile_injected_flags,
    luce::common::BackendArgs & bargs,
    const PFlashLaunchState & pf) {
    auto injected = [&](const char * flag) {
        return std::any_of(profile_injected_flags.begin(), profile_injected_flags.end(),
            [&](const std::string & f) { return launch_flags_overlap(f, flag); });
    };
    if (injected("--expert-placement"))      bargs.expert_placement.clear();
    if (injected("--ds4-router-bias"))       bargs.ds4_router_bias.clear();
    if (injected("--ds4-protected-experts")) bargs.ds4_protected_experts.clear();
    if (injected("--peer-access"))           bargs.device.peer_access = false;
    if (injected("--max-concurrency")) {
        bargs.max_concurrency = 1;
        bargs.paged_attention = pf.user_paged_attention_set;
    }
    if (injected("--paged-attention")) {
        bargs.paged_attention = pf.user_paged_attention_set;
    }
    if (injected("--kv-pool-tokens")) {
        bargs.kv_pool_tokens = 0;
    }
}

// Build an AutoPlacementRequest from pure model/launch facts.
inline luce::common::AutoPlacementRequest make_auto_placement_request(
    const std::string & arch,
    const luce::common::BackendArgs & args,
    const AutoPlacementSizing & sizing,
    uint64_t kv_bytes,
    bool allow_multi_gpu,
    bool suppress_layer_split,
    uint64_t draft_bytes,
    uint64_t rollback_bytes,
    uint64_t pflash_drafter_bytes) {
    using namespace luce::common;
    AutoPlacementRequest request;
    request.model_bytes = sizing.mem.total_bytes;
    request.kv_bytes = kv_bytes;
    request.draft_bytes = draft_bytes;
    request.rollback_bytes = rollback_bytes;
    request.pflash_drafter_bytes = pflash_drafter_bytes;
    if (sizing.mem.has_expert_split) {
        request.target_min_bytes =
            arch_is_inkling2_family(arch) ? sizing.mem.total_bytes : sizing.mem.dense_bytes;
        request.expert_min_bytes =
            arch_is_deepseek4_family(arch) ? 0 : sizing.mem.expert_bytes;
    }
    const bool qwen4_pooled = (arch == "qwen4exp") && (sizing.qwen4_kvflash_pool != 0);
    request.expert_kv_overflow =
        (arch == "qwen4exp" && !qwen4_pooled) ||
        (arch_is_inkling2_family(arch) && !sizing.inkling2_2dsd);
    request.expert_can_stream = arch_is_deepseek4_family(arch) &&
        deepseek4_can_stream_expert_parallel(
            args.paged_attention, args.max_concurrency, sizing.mem.has_unstreamable_experts);
    MultiGpuTechnique tech = allow_multi_gpu
        ? auto_multi_gpu_technique(arch, args)
        : MultiGpuTechnique::None;
    if (suppress_layer_split && tech == MultiGpuTechnique::LayerSplit) {
        tech = MultiGpuTechnique::None;
    }
    request.technique = tech;
    request.can_offload = arch_has_expert_offload(arch);
    request.paged_expert_parallel = arch_is_deepseek4_family(arch) && args.paged_attention;
    return request;
}

// Resolve `--target-device auto` cleanly over live device state, handling:
//  - Both `--prefill-drafter-device` (higher precedence) and `--draft-device` pins
//  - Validation of `--prefill-drafter-device` even when `--pflash off --kvflash auto`
//  - Suppression of LayerSplit (keeping ExpertParallel) when `--prefill-drafter-device` is pinned
//  - Single-GPU rollback of multi-GPU default profiles (including `--max-concurrency` -> 1)
//    with re-placement at C=1 whenever initial placement either fails or lands on one GPU
//  - Clean `--pflash auto` fallback against unmodified devices when PFlash reserve does not fit
inline AutoLaunchOutcome resolve_auto_launch_placement(
    const std::vector<luce::common::GpuDeviceInfo> & devices,
    const std::string & arch,
    luce::common::BackendArgs & bargs,
    PFlashLaunchState & pf,
    const AutoPlacementSizing & sizing,
    bool has_profile,
    bool profile_by_default,
    bool profile_is_multi_gpu,
    const std::vector<std::string> & profile_injected_flags,
    luce::common::PlacementBackend compiled = luce::common::compiled_placement_backend()) {
    using namespace luce::common;
    AutoLaunchOutcome out;

    const auto to_gib = [](uint64_t bytes) {
        return (double) bytes / (1024.0 * 1024.0 * 1024.0);
    };

    // Validate explicit `--prefill-drafter-device` existence even when PFlash
    // compression is off (e.g. `--pflash off --kvflash auto --prefill-drafter-device hip:N`).
    if (pf.user_pflash_drafter_device) {
        const PlacementBackend pin_backend =
            pf.user_pflash_drafter_device->backend == PlacementBackend::Auto
                ? compiled : pf.user_pflash_drafter_device->backend;
        if (pin_backend == compiled) {
            const int pin_gpu = pf.user_pflash_drafter_device->gpu;
            const auto it = std::find_if(devices.begin(), devices.end(),
                [&](const GpuDeviceInfo & d) { return d.index == pin_gpu; });
            if (it == devices.end()) {
                if (!pf.pflash_enabled) {
                    out.error = "pinned --prefill-drafter-device GPU " +
                                std::to_string(pin_gpu) + " was not found";
                    return out;
                }
            }
        }
    }

    struct AttemptResult {
        AutoPlacement placement;
        uint64_t kv_bytes = 0;
        uint64_t active_pflash_bytes = 0;
        uint64_t pflash_auto_bytes = 0;
        bool pinned_invalid = false;
        std::string pinned_reason;
        bool pflash_disabled_by_auto = false;
        bool pflash_pin_rejected = false;
        std::vector<std::string> notices;
    };

    const bool suppress_layer_split = pf.user_pflash_drafter_device.has_value();

    auto run_attempt = [&](const BackendArgs & cur_args, bool cur_pflash_enabled,
                           uint64_t cur_kv_bytes, uint64_t cur_draft_bytes,
                           uint64_t cur_rollback_bytes, uint64_t cur_draft_no_pflash,
                           uint64_t cur_rollback_no_pflash, bool allow_multi_gpu) -> AttemptResult {
        AttemptResult r;
        r.kv_bytes = cur_kv_bytes;

        uint64_t pflash_reserve_bytes = 0;
        uint64_t pflash_auto_bytes = 0;
        int pflash_explicit_gpu = -1;
        bool pflash_explicit_exists_only = false;

        if (cur_pflash_enabled && pf.pflash_drafter_configured) {
            const bool needs_resident_pflash = arch_pflash_uses_resident_reserve(
                arch, cur_args.device.fit_ctx,
                pf.user_pflash_skip_park_set || pf.pflash_skip_park,
                cur_args.max_concurrency);
            const std::optional<DevicePlacement> explicit_dev =
                pf.user_pflash_drafter_device
                    ? pf.user_pflash_drafter_device
                    : (pf.user_draft_device_set
                           ? std::optional<DevicePlacement>(cur_args.draft_device)
                           : std::nullopt);
            const bool local_drafter = !explicit_dev ||
                (explicit_dev->backend == PlacementBackend::Auto
                     ? compiled : explicit_dev->backend) == compiled;
            if (needs_resident_pflash && local_drafter) {
                const int reserve_ctx = cur_args.device.fit_ctx
                    ? std::min(cur_args.device.max_ctx, 4096)
                    : cur_args.device.max_ctx;
                const uint64_t reserve = (uint64_t) pflash_concurrent_reserve_bytes(
                    pf.pflash_drafter_weight_bytes, reserve_ctx);
                if (explicit_dev && explicit_dev->gpu >= 0) {
                    pflash_reserve_bytes = reserve;
                    pflash_explicit_gpu = explicit_dev->gpu;
                } else {
                    pflash_auto_bytes = reserve;
                }
            } else if (pf.user_pflash_drafter_device && local_drafter &&
                       pf.user_pflash_drafter_device->gpu >= 0) {
                pflash_explicit_gpu = pf.user_pflash_drafter_device->gpu;
                pflash_explicit_exists_only = true;
            }
        }

        std::vector<GpuDeviceInfo> placement_devices = devices;
        uint64_t pinned_orig_cap = 0;
        if (pflash_explicit_gpu >= 0 && (pflash_reserve_bytes > 0 || pflash_explicit_exists_only)) {
            const auto it = std::find_if(placement_devices.begin(), placement_devices.end(),
                [&](const GpuDeviceInfo & d) { return d.index == pflash_explicit_gpu; });
            if (it == placement_devices.end()) {
                r.pinned_invalid = true;
                r.pinned_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                  " was not found";
            } else if (it->busy) {
                r.pinned_invalid = true;
                r.pinned_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                  " is busy" + (it->busy_by.empty() ? "" : " (" + it->busy_by + ")");
            } else if (pflash_reserve_bytes > 0) {
                pinned_orig_cap = auto_device_capacity(*it);
                if (pinned_orig_cap < pflash_reserve_bytes) {
                    r.pinned_invalid = true;
                    r.pinned_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                      " does not have enough free memory for its PFlash reserve";
                } else {
                    it->free_bytes = pinned_orig_cap - pflash_reserve_bytes;
                }
            }
        }

        if (!r.pinned_invalid) {
            const AutoPlacementRequest req = make_auto_placement_request(
                arch, cur_args, sizing, cur_kv_bytes, allow_multi_gpu, suppress_layer_split,
                cur_draft_bytes, cur_rollback_bytes, pflash_auto_bytes);
            r.placement = choose_auto_placement(placement_devices, req);
        }

        if (!r.pinned_invalid && pflash_explicit_gpu >= 0 && pflash_reserve_bytes > 0 &&
            !r.placement.gpus.empty()) {
            const bool pinned_on_model = std::find(
                r.placement.gpus.begin(), r.placement.gpus.end(), pflash_explicit_gpu) !=
                r.placement.gpus.end();
            if (!pinned_on_model &&
                pinned_orig_cap < auto_device_required_bytes(pflash_reserve_bytes)) {
                r.pinned_invalid = true;
                r.pinned_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                  " does not have enough free memory for its PFlash reserve";
                r.placement.gpus.clear();
            }
        }

        r.pflash_auto_bytes = pflash_auto_bytes;
        r.active_pflash_bytes =
            pflash_auto_bytes > 0 ? pflash_auto_bytes
                                  : (pflash_explicit_gpu >= 0 ? pflash_reserve_bytes : 0);

        // Under `--pflash auto`, fall back to PFlash off against unmodified devices
        // when the PFlash reserve or pinned GPU prevented a valid placement.
        // Release LayerSplit suppression if the pin was rejected, and switch to
        // PFlash-off decode-drafter sizing.
        if ((r.pinned_invalid || r.placement.gpus.empty()) &&
            (r.active_pflash_bytes > 0 || pflash_explicit_exists_only) &&
            !pf.pflash_set) {
            const bool suppress_off = suppress_layer_split && !r.pinned_invalid;
            const AutoPlacementRequest req_off = make_auto_placement_request(
                arch, cur_args, sizing, cur_kv_bytes, allow_multi_gpu, suppress_off,
                cur_draft_no_pflash, cur_rollback_no_pflash, /*pflash_drafter_bytes=*/0);
            const AutoPlacement without_pflash = choose_auto_placement(devices, req_off);
            if (!without_pflash.gpus.empty()) {
                if (r.pinned_invalid) {
                    r.notices.push_back("PFlash off: " + r.pinned_reason);
                    r.pflash_pin_rejected = true;
                } else {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf),
                        "PFlash off: --target-device auto found no GPU with room for its %.1f GiB reserve",
                        to_gib(r.active_pflash_bytes));
                    r.notices.push_back(buf);
                }
                r.pflash_disabled_by_auto = true;
                r.pflash_auto_bytes = 0;
                r.active_pflash_bytes = 0;
                r.pinned_invalid = false;
                r.placement = without_pflash;
            }
        }
        return r;
    };

    const bool allow_multi_gpu = !has_profile || profile_by_default;
    const bool multi_gpu_default = has_profile && profile_by_default && profile_is_multi_gpu;

    AttemptResult best = run_attempt(
        bargs, pf.pflash_enabled, sizing.kv_bytes,
        sizing.draft_bytes, sizing.rollback_bytes,
        sizing.draft_bytes_no_pflash, sizing.rollback_bytes_no_pflash,
        allow_multi_gpu);

    // When an auto-applied multi-GPU default profile (e.g. qwen4-35b-r9700-strix-concurrency
    // or ds41-halo) falls back to single-GPU OR fails under its multi-GPU flags (e.g. C=10
    // when the second GPU is busy), roll back the profile's multi-GPU-only flags and re-run
    // single-GPU placement cleanly at the rolled-back concurrency/flags.
    const bool needs_profile_rollback = multi_gpu_default &&
        (best.pinned_invalid || best.placement.gpus.empty() ||
         best.placement.technique == MultiGpuTechnique::None);
    if (needs_profile_rollback) {
        BackendArgs rolled_args = bargs;
        rollback_multi_gpu_profile_flags(profile_injected_flags, rolled_args, pf);
        const bool concurrency_changed = (rolled_args.max_concurrency != bargs.max_concurrency);
        const uint64_t rolled_kv = concurrency_changed ? sizing.kv_bytes_c1 : sizing.kv_bytes;
        const uint64_t rolled_draft = concurrency_changed ? sizing.draft_bytes_c1 : sizing.draft_bytes;
        const uint64_t rolled_rollback = concurrency_changed ? sizing.rollback_bytes_c1 : sizing.rollback_bytes;
        const uint64_t rolled_draft_no_pf =
            concurrency_changed ? sizing.draft_bytes_c1_no_pflash : sizing.draft_bytes_no_pflash;
        const uint64_t rolled_rollback_no_pf =
            concurrency_changed ? sizing.rollback_bytes_c1_no_pflash : sizing.rollback_bytes_no_pflash;
        const bool need_rerun =
            best.pinned_invalid || best.placement.gpus.empty() || concurrency_changed;
        if (need_rerun) {
            AttemptResult single_res = run_attempt(
                rolled_args, pf.pflash_enabled, rolled_kv,
                rolled_draft, rolled_rollback,
                rolled_draft_no_pf, rolled_rollback_no_pf,
                /*allow_multi_gpu=*/false);
            if (!single_res.pinned_invalid && !single_res.placement.gpus.empty()) {
                bargs = std::move(rolled_args);
                best = std::move(single_res);
                out.rolled_back_profile = true;
            } else if (!best.pinned_invalid && !best.placement.gpus.empty()) {
                // Keep initial single-GPU placement only if re-run couldn't fit
                // (e.g. C=1 enabled resident PFlash under --pflash on that doesn't fit);
                // surface the real C=1 refusal rather than admitting broken C=10.
                bargs = std::move(rolled_args);
                best = std::move(single_res);
                out.rolled_back_profile = true;
            }
        } else {
            bargs = std::move(rolled_args);
            out.rolled_back_profile = true;
        }
    }

    out.notices = std::move(best.notices);
    out.final_kv_bytes = best.kv_bytes;
    out.active_pflash_bytes = best.active_pflash_bytes;
    pf.pflash_pin_rejected = best.pflash_pin_rejected;
    if (best.pflash_disabled_by_auto) {
        pf.pflash_enabled = false;
    }

    if (best.pinned_invalid || best.placement.gpus.empty()) {
        out.error = best.pinned_invalid ? best.pinned_reason : best.placement.reason;
        return out;
    }

    out.ok = true;
    out.placement = best.placement;

    DevicePlacement & target = bargs.device;
    target.backend = compiled;
    target.gpu = best.placement.gpus[0];
    if (best.placement.technique == MultiGpuTechnique::LayerSplit) {
        target.split_mode = TargetSplitMode::Layer;
        target.layer_split_gpus = best.placement.gpus;
        target.layer_split_backends.assign(best.placement.gpus.size(), compiled);
        target.layer_split_weights = best.placement.layer_weights;
    } else if (best.placement.technique == MultiGpuTechnique::ExpertParallel) {
        DevicePlacement expert;
        expert.backend = compiled;
        expert.gpu = best.placement.gpus[1];
        bargs.expert_device = expert;
        target.peer_access = true;
    }
    if (best.placement.draft_gpu >= 0) {
        bargs.draft_device.backend = compiled;
        bargs.draft_device.gpu = best.placement.draft_gpu;
        pf.auto_draft_gpu_placed = true;
    }
    if (best.placement.pflash_drafter_gpu >= 0) {
        pf.auto_pflash_drafter_gpu = best.placement.pflash_drafter_gpu;
    }
    // Capture the queried free memory of an off-target local PFlash GPU so
    // `--max-ctx auto` (`fit_ctx`) can bound fitted context to what that peer
    // GPU can actually score.
    pf.off_target_pflash_free_bytes.reset();
    if (pf.pflash_enabled) {
        const DevicePlacement eff_pf =
            pf.effective_pflash_drafter_device(bargs.draft_device, compiled);
        const PlacementBackend eff_backend =
            eff_pf.backend == PlacementBackend::Auto ? compiled : eff_pf.backend;
        if (eff_backend == compiled && eff_pf.gpu >= 0) {
            const bool on_model = std::find(
                best.placement.gpus.begin(), best.placement.gpus.end(), eff_pf.gpu) !=
                best.placement.gpus.end();
            if (!on_model) {
                const auto it = std::find_if(devices.begin(), devices.end(),
                    [&](const GpuDeviceInfo & d) { return d.index == eff_pf.gpu; });
                if (it != devices.end()) {
                    pf.off_target_pflash_free_bytes = auto_device_capacity(*it);
                }
            }
        }
    }
    return out;
}

struct PostPlacementPFlashOutcome {
    bool ok = true;
    int  exit_code = 0;
    std::string error;
    std::vector<std::string> notices;
};

// Single post-placement derivation pass for all PFlash & KVFlash drafter GPU,
// reserve, skip-park, and residency rules. Runs immediately before
// prepare_backend(), and is re-invoked cleanly with `pf.pflash_enabled = false`
// when `--pflash auto` falls back on a feature-gate incompatibility.
inline PostPlacementPFlashOutcome derive_post_placement_pflash(
    const std::string & arch,
    luce::common::BackendArgs & bargs,
    PFlashLaunchState & pf,
    luce::common::PlacementBackend compiled = luce::common::compiled_placement_backend()) {
    using namespace luce::common;
    PostPlacementPFlashOutcome out;

    // Reset all derived outputs so repeated invocations (e.g. --pflash auto retry)
    // are strictly idempotent and leave zero stale fields.
    bargs.kv_pool_reserve_bytes = 0;
    bargs.pflash_reserve_gpu = -1;
    bargs.pflash_reserve_bytes = 0;
    bargs.pflash_reserve_bytes_per_token = 0;
    bargs.kvflash_drafter_gpu = -1;
    pf.pflash_skip_park = pf.user_pflash_skip_park_set;
    pf.pflash_drafter_off_target = false;
    pf.pflash_remote_drafter = false;
    pf.pflash_remote = {};

    // Early architecture gate for HTTP unified PFlash: fail fast before loading
    // weights under `--pflash on`, or disable cleanly under `--pflash auto`.
    if (pf.pflash_enabled && !arch.empty() && !arch_supports_pflash_compression(arch)) {
        if (!pf.pflash_set) {
            pf.pflash_enabled = false;
            out.notices.push_back(
                "PFlash off: architecture '" + arch + "' does not support PFlash compression");
        } else {
            out.ok = false;
            out.exit_code = 2;
            out.error = "--pflash on is not supported on architecture '" + arch + "'";
            return out;
        }
    }

    const DevicePlacement eff_pflash_dev =
        pf.effective_pflash_drafter_device(bargs.draft_device, compiled);
    const PlacementBackend target_backend =
        bargs.device.backend == PlacementBackend::Auto ? compiled : bargs.device.backend;
    const PlacementBackend drafter_backend =
        eff_pflash_dev.backend == PlacementBackend::Auto ? target_backend : eff_pflash_dev.backend;
    const bool same_backend = (target_backend == drafter_backend);

    const std::vector<int> target_gpus = bargs.device.is_multi_device()
        ? bargs.device.layer_split_gpus
        : std::vector<int>{bargs.device.gpu};
    const bool drafter_on_any_target = same_backend &&
        std::find(target_gpus.begin(), target_gpus.end(), eff_pflash_dev.gpu) != target_gpus.end();
    const bool drafter_on_model_gpu = drafter_on_any_target ||
        (bargs.expert_device && same_backend && eff_pflash_dev.gpu == bargs.expert_device->gpu);

    const PFlashDrafterPlacement pflash_placement = resolve_pflash_drafter_placement(
        bargs.device, eff_pflash_dev, bargs.remote_draft, pf.pflash_enabled);
    pf.pflash_drafter_gpu = pflash_placement.drafter_gpu;
    pf.pflash_remote_drafter = pflash_placement.remote_drafter;
    pf.pflash_remote = pflash_placement.remote;
    pf.pflash_drafter_off_target =
        !pflash_placement.remote_drafter &&
        pflash_placement.drafter_gpu >= 0 &&
        !drafter_on_model_gpu;

    if (pf.pflash_enabled) {
        const bool concurrent_paged_pflash =
            bargs.max_concurrency > 1 &&
            arch_supports_concurrent_pflash(arch) &&
            arch_supports_paged_attention(arch, /*is_layer_split=*/false);
        const bool scheduler_pflash =
            concurrent_paged_pflash || arch == "nemochonk";

        // Unified HTTP PFlash requires an in-process drafter at every concurrency
        // (matching HttpServer's check). Disable cleanly under `--pflash auto`
        // while leaving the remote decode drafter intact.
        if (pf.pflash_remote_drafter) {
            if (!pf.pflash_set) {
                pf.pflash_enabled = false;
                pf.pflash_remote_drafter = false;
                pf.pflash_remote = {};
                out.notices.push_back(
                    "PFlash off: unified PFlash needs an in-process drafter "
                    "(an IPC drafter is not supported)");
            } else {
                out.ok = false;
                out.exit_code = 2;
                out.error = "--pflash on needs the PFlash drafter in this process "
                            "(an IPC drafter is not supported)";
                return out;
            }
        }

        // Under `--max-ctx auto` (`fit_ctx`), bound fitted context to what a
        // separate off-target local PFlash GPU can actually score so a roomy
        // target GPU cannot fit 256K while a small peer GPU OOMs during prefill.
        if (pf.pflash_enabled && bargs.device.fit_ctx && pf.pflash_drafter_off_target &&
            pf.off_target_pflash_free_bytes.has_value() && bargs.device.max_ctx > 0) {
            const int peer_ctx_cap = max_ctx_for_off_target_pflash_gpu(
                *pf.off_target_pflash_free_bytes, pf.pflash_drafter_weight_bytes,
                bargs.device.max_ctx);
            if (peer_ctx_cap == 0) {
                if (!pf.pflash_set) {
                    pf.pflash_enabled = false;
                    pf.pflash_drafter_off_target = false;
                    out.notices.push_back(
                        "PFlash off: off-target PFlash GPU " + std::to_string(eff_pflash_dev.gpu) +
                        " does not have enough free memory for a minimum 4096-token context");
                } else {
                    out.ok = false;
                    out.exit_code = 1;
                    out.error = "off-target PFlash GPU " + std::to_string(eff_pflash_dev.gpu) +
                                " does not have enough free memory for --pflash on";
                    return out;
                }
            } else if (peer_ctx_cap < bargs.device.max_ctx) {
                out.notices.push_back(
                    "PFlash: capping --max-ctx auto from " + std::to_string(bargs.device.max_ctx) +
                    " to " + std::to_string(peer_ctx_cap) + " tokens to fit off-target PFlash GPU " +
                    std::to_string(eff_pflash_dev.gpu));
                bargs.device.max_ctx = peer_ctx_cap;
            }
        }

        // Only reject `--draft-residency persistent` when the PFlash drafter
        // shares a model GPU (target or expert). On an off-target GPU, Auto
        // already resolves to KeepLoaded so Persistent is equivalent and safe.
        if (pf.pflash_enabled && scheduler_pflash && !pf.pflash_drafter_off_target &&
            pf.draft_residency == DraftResidencyPolicy::Persistent) {
            if (!pf.pflash_set) {
                pf.pflash_enabled = false;
                out.notices.push_back(
                    "PFlash off: --draft-residency persistent cannot combine with colocated "
                    "concurrent serving or NemoChonk");
            } else {
                out.ok = false;
                out.exit_code = 1;
                out.error = "PFlash with colocated concurrent serving or NemoChonk needs the drafter "
                            "released after each prompt: --draft-residency persistent keeps its "
                            "scoring sessions on the device, outside the memory reserved for it";
                return out;
            }
        }

        if (pf.pflash_enabled) {
            if (scheduler_pflash && !pf.pflash_skip_park) {
                pf.pflash_skip_park = true;
                out.notices.push_back(
                    "PFlash with --max-concurrency " + std::to_string(bargs.max_concurrency) +
                    " (" + arch + "): the drafter scores beside the resident target (--prefill-skip-park)");
            }
            if (concurrent_paged_pflash && drafter_on_any_target) {
                bargs.kv_pool_reserve_bytes = pflash_concurrent_reserve_bytes(
                    pf.pflash_drafter_weight_bytes, bargs.device.max_ctx);
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                    "PFlash with --max-concurrency %d: %.2f GiB of device memory "
                    "reserved for the drafter, for prompts up to %d tokens",
                    bargs.max_concurrency, bargs.kv_pool_reserve_bytes / 1073741824.0,
                    bargs.device.max_ctx);
                out.notices.push_back(buf);
            }
            if (!drafter_on_any_target) {
                pf.pflash_skip_park = true;
                out.notices.push_back(
                    "PFlash drafter on gpu " + std::to_string(eff_pflash_dev.gpu) +
                    ", apart from the target: nothing reserved or parked on the target's GPU");
            }
            const bool resident_reserve =
                drafter_on_model_gpu && !concurrent_paged_pflash &&
                arch_pflash_uses_resident_reserve(
                    arch, bargs.device.fit_ctx, pf.pflash_skip_park, bargs.max_concurrency);
            if (resident_reserve) {
                bargs.pflash_reserve_gpu = eff_pflash_dev.gpu;
                bargs.pflash_reserve_bytes = pf.pflash_drafter_weight_bytes;
                bargs.pflash_reserve_bytes_per_token = kPFlashScoringBytesPerToken;
                pf.pflash_skip_park = true;
                char buf[220];
                std::snprintf(buf, sizeof(buf),
                    "PFlash: the drafter scores beside the resident model (--prefill-skip-park); "
                    "where the model plans its context on gpu %d (target or expert device) it keeps "
                    "%.2f GiB plus %lld KiB per context token free there for it",
                    bargs.pflash_reserve_gpu,
                    bargs.pflash_reserve_bytes / 1073741824.0,
                    kPFlashScoringBytesPerToken / 1024);
                out.notices.push_back(buf);
            }
        }
    }

    // Single source of truth for Mode 5 KVFlash drafter GPU. Preserves a valid
    // explicit local scorer pin even when PFlash compression is off and the
    // scorer path is discovered via LUCE_KVFLASH_DRAFTER or model-dir fallback.
    const bool explicit_valid_pin =
        !pf.pflash_pin_rejected &&
        (pf.user_pflash_drafter_device.has_value() || pf.user_draft_device_set);
    if (same_backend && eff_pflash_dev.gpu >= 0 &&
        ((pf.pflash_enabled && pf.pflash_drafter_configured) || explicit_valid_pin)) {
        bargs.kvflash_drafter_gpu = eff_pflash_dev.gpu;
    }

    return out;
}

}  // namespace luce::server
