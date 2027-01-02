// Engine invariant lint: table-driven policy & model-card matrix tests.
//
// Loops dynamically over EVERY row of `kArchCapabilities` and EVERY model card
// in `share/model_cards/*.json` so adding a new model architecture or launch
// profile automatically validates Lucebox's cross-feature invariants on CPU
// (concurrency 1..10, PFlash, KVFlash, `--target-device auto`, `--max-ctx auto`,
// single-GPU fallback hygiene, and zero inert-flag warnings).

#include "CppUnitTestFramework.hpp"
#include "common/backend_plan_internal.h"
#include "common/feature_gate.h"
#include "common/model_capabilities.h"
#include "kv_quant.h"
#include "placement/device_select.h"
#include "qwen4exp/qwen4exp_chunk.h"
#include "qwen4exp/qwen4exp_fit_policy.h"
#include "server/chat_codec_names.h"
#include "server/launch_plan.h"
#include "server/launch_profiles.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace CppUnitTestFramework;
using namespace luce::common;
using namespace luce::common::detail;
using namespace luce::server;

namespace {

constexpr uint64_t GiB = 1ull << 30;

DevicePlacement make_dev(PlacementBackend backend, int gpu) {
    DevicePlacement d;
    d.backend = backend;
    d.gpu = gpu;
    return d;
}

GpuDeviceInfo make_gpu(int index, uint64_t total_gib, uint64_t free_gib,
                       bool integrated, const char * arch) {
    GpuDeviceInfo d;
    d.index = index;
    d.name = integrated ? "Strix Halo" : "Radeon AI PRO R9700";
    d.arch = arch;
    d.integrated = integrated;
    d.total_bytes = total_gib * GiB;
    d.free_bytes = free_gib * GiB;
    return d;
}

PlacementBackend canonical_backend_for(const std::string & arch) {
    if (arch_is_inkling2_family(arch) || arch_is_deepseek4_family(arch)) {
        return PlacementBackend::Hip;
    }
    return PlacementBackend::Hip;
}

BackendArgs base_args_for(const std::string & arch,
                          PlacementBackend backend = PlacementBackend::Hip) {
    BackendArgs args;
    args.model_path = "/nonexistent/" + arch + ".gguf";
    args.device.backend = backend;
    args.device.gpu = 0;
    args.device.max_ctx = 65536;
    args.draft_device.backend = PlacementBackend::Auto;
    args.draft_device.gpu = 0;
    return args;
}

GgufModelInfo fake_model_info(const std::string & arch) {
    GgufModelInfo info;
    info.arch = arch;
    info.name = arch;
    return info;
}

// Authoritative, fail-closed model card stem -> backend architecture mapping.
// Kept independent of `chat_codec` so cards sharing a formatting codec (e.g.
// dense qwen35 vs qwen35moe) cannot be checked against the wrong backend.
// Any newly added model card must register its backend architecture here.
std::string card_arch_for_stem(const std::string & stem) {
    static const std::map<std::string, std::string> kCardArch = {
        {"deepseek-v4.1-flash",                 "deepseek41"},
        {"deepseek-v4-flash-0731-rocmfpx",      "deepseek4"},
        {"gemma-4-26b-a4b-it",                  "gemma4"},
        {"gemma-4-31b-it",                      "gemma4"},
        {"inkling-2-mini",                      "inkling2_loop"},
        {"inkling-2-mini-varloop",              "inkling2_loop"},
        {"laguna-xs.2",                         "laguna"},
        {"luceqwen4-winner-hf",                 "qwen4exp"},
        {"muse-glimmer-1.5-30b-int4-q4-k",      "muse_glimmer"},
        {"muse-glimmer-1.5-30b-uncensored",     "muse_glimmer"},
        {"nemochonk-nano-95b-a7b-preview",      "nemochonk"},
        {"qwen3.6-27b",                         "qwen35"},
        {"qwen3.8-27b",                         "qwen35"},
        {"qwen3.8-flash-next",                  "qwen4exp"},
        {"qwen3.8-flash-next-gsq-rco",          "qwen4exp"},
        {"qwen4-35b-a3b",                       "qwen4exp"},
    };
    const auto it = kCardArch.find(stem);
    return it == kCardArch.end() ? std::string{} : it->second;
}

// Parse expanded launch profile tokens into BackendArgs cleanly; fails closed
// on any unrecognized flag so new profile flags are never silently skipped.
bool parse_profile_tokens_into_args(const std::string & arch,
                                    const std::vector<std::string> & tokens,
                                    BackendArgs & args,
                                    PFlashLaunchState & pf,
                                    std::string & error) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string & tok = tokens[i];
        auto next = [&](std::string & val) -> bool {
            if (i + 1 >= tokens.size()) {
                error = "missing value for " + tok;
                return false;
            }
            val = tokens[++i];
            return true;
        };
        std::string val;
        if (tok == "--target-device") {
            if (!next(val)) return false;
            if (val != "auto" && !parse_placement_device(val, args.device)) {
                error = "bad --target-device " + val;
                return false;
            }
        } else if (tok == "--target-devices") {
            if (!next(val) || !parse_placement_device_list(val, args.device)) {
                error = "bad --target-devices " + val;
                return false;
            }
        } else if (tok == "--expert-device") {
            DevicePlacement exp;
            if (!next(val) || !parse_placement_device(val, exp)) {
                error = "bad --expert-device " + val;
                return false;
            }
            args.expert_device = exp;
        } else if (tok == "--draft-device") {
            if (!next(val) || !parse_placement_device(val, args.draft_device)) {
                error = "bad --draft-device " + val;
                return false;
            }
            pf.user_draft_device_set = true;
        } else if (tok == "--draft") {
            if (!next(val)) return false;
            args.draft_path = val;
        } else if (tok == "--draft-block-size") {
            if (!next(val) || !parse_strict_positive_int(val, args.draft_block_size)) {
                error = "bad --draft-block-size " + val;
                return false;
            }
        } else if (tok == "--peer-access") {
            args.device.peer_access = true;
        } else if (tok == "--max-ctx") {
            bool is_auto = false;
            int max_ctx = 0;
            if (!next(val) || !parse_max_ctx_arg(val, is_auto, max_ctx)) {
                error = "bad --max-ctx " + val;
                return false;
            }
            args.device.fit_ctx = is_auto;
            args.device.max_ctx = is_auto ? 262144 : max_ctx;
        } else if (tok == "--chunk") {
            bool is_auto = false;
            int chunk = 0;
            if (!next(val) || !parse_chunk_arg(val, is_auto, chunk)) {
                error = "bad --chunk " + val;
                return false;
            }
            if (is_auto) {
                args.chunk_set = false;
                if (!arch_supports_auto_chunk(arch)) {
                    error = "--chunk auto unsupported on " + arch;
                    return false;
                }
            } else {
                args.chunk = chunk;
                args.chunk_set = true;
            }
        } else if (tok == "--cache-type-k") {
            if (!next(val)) return false;
            args.cache_type_k = luce::parse_kv_type(val.c_str());
            if (args.cache_type_k == GGML_TYPE_COUNT) {
                error = "bad --cache-type-k " + val;
                return false;
            }
        } else if (tok == "--cache-type-v") {
            if (!next(val)) return false;
            args.cache_type_v = luce::parse_kv_type(val.c_str());
            if (args.cache_type_v == GGML_TYPE_COUNT) {
                error = "bad --cache-type-v " + val;
                return false;
            }
        } else if (tok == "--paged-attention") {
            args.paged_attention = true;
            pf.user_paged_attention_set = true;
        } else if (tok == "--max-concurrency") {
            if (!next(val) || !parse_strict_positive_int(val, args.max_concurrency)) {
                error = "bad --max-concurrency " + val;
                return false;
            }
        } else if (tok == "--kv-pool-tokens") {
            int pool = 0;
            if (!next(val) || !parse_strict_nonneg_int(val, pool)) {
                error = "bad --kv-pool-tokens " + val;
                return false;
            }
            args.kv_pool_tokens = pool;
        } else if (tok == "--ds4-prefill") {
            if (!next(val)) return false;
            args.ds4_prefill_mode_set = true;
            if (val == "exact")       args.ds4_prefill_mode = PrefillAttentionMode::Exact;
            else if (val == "dense")  args.ds4_prefill_mode = PrefillAttentionMode::Dense;
            else if (val == "sparse") args.ds4_prefill_mode = PrefillAttentionMode::Sparse;
            else { error = "bad --ds4-prefill " + val; return false; }
        } else if (tok == "--ds4-fused-decode") {
            args.ds4_fused_decode = true;
        } else if (tok == "--ds4-fused-verify-f16-kv") {
            args.ds4_fused_verify_f16_kv = true;
        } else if (tok == "--ds4-expert-top-k") {
            if (!next(val) || !parse_strict_nonneg_int(val, args.ds4_expert_top_k)) {
                error = "bad --ds4-expert-top-k " + val;
                return false;
            }
        } else if (tok == "--expert-placement" || tok == "--ds4-expert-placement") {
            if (!next(val)) return false;
            args.expert_placement = val;
        } else if (tok == "--ds4-router-bias") {
            if (!next(val)) return false;
            args.ds4_router_bias = val;
        } else if (tok == "--ds4-protected-experts") {
            if (!next(val)) return false;
            args.ds4_protected_experts = val;
        } else {
            error = "unhandled profile flag in invariant lint: " + tok;
            return false;
        }
    }
    if (args.max_concurrency > 1 && !arch_supports_full_cache_concurrency(arch)) {
        args.paged_attention = true;
    }
    return true;
}

}  // namespace

struct LaunchInvariantsFixture : CommonFixture {
    using CommonFixture::CommonFixture;

    // Invariant 1: Concurrency 1..LUCE_MAX_CONCURRENCY (1..10) partition.
    // Every NEW architecture added to kArchCapabilities defaults to requiring
    // C=1..10 concurrency unless explicitly listed in kSingleSlotOnlyArches.
    void test_invariant_concurrency_1_to_10() {
        const std::set<std::string> kSingleSlotOnlyArches = {
            "qwen35moe",    // legacy hybrid MoE single-stream
            "bailingmoe3",  // minimal autoregressive bring-up
            "qwen3",        // legacy single-stream dense
            "laguna",       // legacy MoE single-stream
            "gemma4",       // single-stream dense
        };
        for (const ArchCapabilities & caps : kArchCapabilities) {
            const std::string arch = caps.arch;
            const PlacementBackend backend = canonical_backend_for(arch);
            const BackendAdmissionContext admission;

            // C=1 always admitted; C=0 and C=LUCE_MAX_CONCURRENCY+1 always rejected.
            {
                BackendArgs a1 = base_args_for(arch, backend);
                a1.max_concurrency = 1;
                CHECK(check_feature_compatibility(a1, admission, arch, backend, backend).empty());
                a1.max_concurrency = 0;
                CHECK(!check_feature_compatibility(a1, admission, arch, backend, backend).empty());
                a1.max_concurrency = LUCE_MAX_CONCURRENCY + 1;
                CHECK(!check_feature_compatibility(a1, admission, arch, backend, backend).empty());
                // Non-positive --chunk is always rejected by the gate.
                a1.max_concurrency = 1;
                a1.chunk = 0;
                CHECK(!check_feature_compatibility(a1, admission, arch, backend, backend).empty());
                a1.chunk = -8;
                CHECK(!check_feature_compatibility(a1, admission, arch, backend, backend).empty());
                // --max-ctx auto (fit_ctx) matches arch_supports_fit_ctx().
                a1.chunk = 512;
                a1.device.fit_ctx = true;
                const std::string fit_err =
                    check_feature_compatibility(a1, admission, arch, backend, backend);
                CHECK(fit_err.empty() == caps.fit_ctx);
            }

            const bool single_only = kSingleSlotOnlyArches.count(arch) > 0;
            if (single_only) {
                CHECK(!arch_supports_concurrency(arch));
                for (bool paged : {false, true}) {
                    BackendArgs a2 = base_args_for(arch, backend);
                    a2.max_concurrency = 2;
                    a2.paged_attention = paged;
                    CHECK(!check_feature_compatibility(a2, admission, arch, backend, backend).empty());
                }
            } else {
                CHECK(arch_supports_concurrency(arch));
                const int arch_cap = arch_max_concurrency_cap(arch, LUCE_MAX_CONCURRENCY);
                for (int c = 2; c <= arch_cap; ++c) {
                    BackendArgs ac = base_args_for(arch, backend);
                    ac.max_concurrency = c;
                    ac.paged_attention = arch_supports_paged_attention(arch, false);
                    if (arch_is_inkling2_family(arch)) {
                        ac.draft_path = "/nonexistent/2dsd";
                    }
                    const std::string err =
                        check_feature_compatibility(ac, admission, arch, backend, backend);
                    CHECK(err.empty());
                }
                if (arch_cap < LUCE_MAX_CONCURRENCY) {
                    BackendArgs over = base_args_for(arch, backend);
                    over.max_concurrency = arch_cap + 1;
                    over.paged_attention = arch_supports_paged_attention(arch, false);
                    if (arch_is_inkling2_family(arch)) {
                        over.draft_path = "/nonexistent/2dsd";
                    }
                    CHECK(!check_feature_compatibility(
                        over, admission, arch, backend, backend).empty());
                }
            }
        }
    }

    // Invariant 2: PFlash (C=1 and C=2..10) x resident reserve x default chat codec.
    // Every NEW concurrent PFlash-capable architecture defaults to requiring
    // C=2..10 PFlash unless explicitly listed in kSerialOnlyPFlashArches.
    void test_invariant_pflash_matrix_and_codecs() {
        // Concurrent architectures whose compress_batch() still needs
        // drafter_mu_ + non-draining resident path (and DS4 reserve wiring)
        // before enabling scheduler-thread PFlash at C > 1.
        const std::set<std::string> kSerialOnlyPFlashArches = {
            "qwen4exp",
            "deepseek4",
            "deepseek41",
            "inkling2_loop",
            "inkling2",
        };
        const auto & codecs = chat_codec_names();
        for (const ArchCapabilities & caps : kArchCapabilities) {
            const std::string arch = caps.arch;
            const PlacementBackend backend = canonical_backend_for(arch);

            BackendAdmissionContext pf;
            pf.pflash_enabled = true;
            pf.pflash_drafter_configured = true;

            if (!caps.pflash_compression) {
                // Non-PFlash arch must never reserve PFlash VRAM at any concurrency.
                for (int c : {1, 2, LUCE_MAX_CONCURRENCY}) {
                    for (bool fit : {false, true}) {
                        for (bool sp : {false, true}) {
                            CHECK(!pflash_uses_resident_reserve(arch, fit, sp, c));
                        }
                    }
                }
                // Mixed-backend IPC PFlash rejected by feature_gate.
                BackendArgs mixed = base_args_for(arch, PlacementBackend::Cuda);
                mixed.draft_device.backend = PlacementBackend::Hip;
                mixed.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
                CHECK(!check_feature_compatibility(
                    mixed, pf, arch, PlacementBackend::Cuda, PlacementBackend::Cuda).empty());
                continue;
            }

            // C=1 PFlash admitted.
            {
                BackendArgs a1 = base_args_for(arch, backend);
                CHECK(check_feature_compatibility(a1, pf, arch, backend, backend).empty());
            }

            // Default chat codec present for every PFlash arch except legacy qwen3.
            if (arch != "qwen3") {
                const std::string codec = default_chat_codec_for_arch(arch);
                CHECK(!codec.empty());
                CHECK(std::find(codecs.begin(), codecs.end(), codec) != codecs.end());
            }

            // C=2..10 PFlash agreement between feature_gate and pflash_uses_resident_reserve.
            if (arch_supports_concurrency(arch)) {
                const bool expect_conc_pf = (kSerialOnlyPFlashArches.count(arch) == 0);
                CHECK(caps.pflash_concurrent == expect_conc_pf);
                for (int c = 2; c <= LUCE_MAX_CONCURRENCY; ++c) {
                    BackendArgs ac = base_args_for(arch, backend);
                    ac.max_concurrency = c;
                    ac.paged_attention = arch_supports_paged_attention(arch, false);
                    if (arch_is_inkling2_family(arch)) ac.draft_path = "/nonexistent/2dsd";
                    const std::string err =
                        check_feature_compatibility(ac, pf, arch, backend, backend);
                    if (expect_conc_pf) {
                        CHECK(err.empty());
                        CHECK(pflash_uses_resident_reserve(arch, false, false, c));
                    } else {
                        CHECK(!err.empty());
                        // Placement must NEVER reserve PFlash VRAM for an inadmissible launch.
                        CHECK(!pflash_uses_resident_reserve(arch, false, false, c));
                        CHECK(!pflash_uses_resident_reserve(arch, true, true, c));
                    }
                }
            }
        }
    }

    // Invariant 3: KVFlash (Auto and Fixed) matches kArchCapabilities exactly.
    void test_invariant_kvflash_matrix() {
        for (const ArchCapabilities & caps : kArchCapabilities) {
            const std::string arch = caps.arch;
            const PlacementBackend backend = canonical_backend_for(arch);
            for (KvFlashRequest req : {KvFlashRequest::Auto, KvFlashRequest::Fixed}) {
                BackendAdmissionContext adm;
                adm.kvflash = req;
                BackendArgs a1 = base_args_for(arch, backend);
                const std::string err =
                    check_feature_compatibility(a1, adm, arch, backend, backend);
                if (caps.kvflash) {
                    CHECK(err.empty());
                } else {
                    CHECK(!err.empty());
                }
            }
            if (caps.kvflash && arch_supports_concurrency(arch)) {
                for (int c : {2, LUCE_MAX_CONCURRENCY}) {
                    for (KvFlashRequest req : {KvFlashRequest::Auto, KvFlashRequest::Fixed}) {
                        BackendAdmissionContext adm;
                        adm.kvflash = req;
                        BackendArgs ac = base_args_for(arch, backend);
                        ac.max_concurrency = c;
                        ac.paged_attention = arch_supports_paged_attention(arch, false);
                        CHECK(check_feature_compatibility(ac, adm, arch, backend, backend).empty());
                    }
                }
            }
        }
    }

    // Invariant 4: auto_multi_gpu_technique() never promotes a clean single-GPU
    // configuration into a multi-GPU topology that fails admission or adds warnings.
    void test_invariant_auto_multi_gpu_monotonicity() {
        for (const ArchCapabilities & caps : kArchCapabilities) {
            const std::string arch = caps.arch;
            const PlacementBackend backend = canonical_backend_for(arch);

            auto probe = [&](const BackendArgs & single, const BackendAdmissionContext & adm) {
                BackendPreparation mono = BackendPlanBuilder::resolve(
                    single, adm, fake_model_info(arch), backend);
                const auto * mono_plan = std::get_if<BackendPlan>(&mono);
                if (!mono_plan || !mono_plan->warnings().empty()) return;

                const MultiGpuTechnique tech = auto_multi_gpu_technique(arch, single);
                if (tech == MultiGpuTechnique::None) return;

                BackendArgs multi = single;
                if (tech == MultiGpuTechnique::LayerSplit) {
                    multi.device.layer_split_gpus = {0, 1};
                    multi.device.layer_split_backends = {backend, backend};
                } else if (tech == MultiGpuTechnique::ExpertParallel) {
                    multi.expert_device = make_dev(backend, 1);
                    multi.device.peer_access = true;
                }
                BackendPreparation split = BackendPlanBuilder::resolve(
                    multi, adm, fake_model_info(arch), backend);
                const auto * split_plan = std::get_if<BackendPlan>(&split);
                CHECK(split_plan != nullptr);
                if (split_plan) {
                    CHECK(split_plan->warnings().empty());
                }
            };

            const BackendAdmissionContext plain_adm;
            probe(base_args_for(arch, backend), plain_adm);

            {
                BackendArgs a = base_args_for(arch, backend);
                a.draft_path = "/nonexistent/draft.gguf";
                probe(a, plain_adm);
                a.ddtree_mode = true;
                probe(a, plain_adm);
                a.specla_mode = true;
                probe(a, plain_adm);
                a.specla_mode = false;
                a.ddtree_mode = false;
                a.draft_block_size = 8;
                probe(a, plain_adm);
                a.draft_block_size = 0;
                a.spec_verify_mode = ZeSpecMode::Monotone;
                probe(a, plain_adm);
                a.spec_verify_mode = ZeSpecMode::Exact;
                probe(a, plain_adm);
            }
            {
                BackendArgs a = base_args_for(arch, backend);
                a.fa_window = 4096;
                probe(a, plain_adm);
            }
            {
                BackendArgs a = base_args_for(arch, backend);
                a.loras.push_back({"/nonexistent/lora.gguf", 1.0f});
                probe(a, plain_adm);
            }
            {
                BackendArgs a = base_args_for(arch, backend);
                a.mmproj_path = "/nonexistent/mmproj.gguf";
                probe(a, plain_adm);
            }
            {
                BackendArgs a = base_args_for(arch, backend);
                a.max_concurrency = 4;
                a.paged_attention = arch_supports_paged_attention(arch, false);
                if (arch_is_inkling2_family(arch)) a.draft_path = "/nonexistent/2dsd";
                probe(a, plain_adm);
            }
            if (caps.kvflash) {
                BackendAdmissionContext kvf;
                kvf.kvflash = KvFlashRequest::Auto;
                probe(base_args_for(arch, backend), kvf);
                kvf.kvflash = KvFlashRequest::Fixed;
                probe(base_args_for(arch, backend), kvf);
            }
        }
    }

    // Invariants 5, 6, 7: Every shipped model card in share/model_cards/*.json
    // resolves cleanly, emits zero inert-flag warnings across every profile,
    // and keeps single-GPU fallback + moved-target overrides hygienic.
    void test_invariant_all_model_cards_and_profiles() {
        const auto cards = model_card_files(LUCE_MODEL_CARDS_SOURCE_DIR);
        CHECK(!cards.empty());
        const auto & codecs = chat_codec_names();

        for (const std::filesystem::path & path : cards) {
            std::ifstream in(path);
            std::stringstream ss;
            ss << in.rdbuf();
            const nlohmann::json j = nlohmann::json::parse(ss.str());
            const std::string stem = path.stem().string();
            const std::string arch = card_arch_for_stem(stem);
            CHECK(!arch.empty());
            CHECK(arch_is_supported(arch));

            // Effective chat codec valid whenever arch supports PFlash.
            if (j.contains("chat_codec") && j["chat_codec"].is_string()) {
                const std::string c = j["chat_codec"].get<std::string>();
                CHECK(std::find(codecs.begin(), codecs.end(), c) != codecs.end());
            } else if (arch_supports_pflash_compression(arch)) {
                const std::string def = default_chat_codec_for_arch(arch);
                CHECK(!def.empty());
                CHECK(std::find(codecs.begin(), codecs.end(), def) != codecs.end());
            }

            CardProfiles card;
            std::string err;
            CHECK(load_card_profiles(path, card, err));
            if (card.profiles.empty()) continue;

            // Every card shipping launch profiles belongs to a concurrent arch.
            CHECK(arch_supports_concurrency(arch));

            for (const LaunchProfile & prof : card.profiles) {
                // Validate standalone and (when supported) with `--draft`.
                std::vector<std::vector<std::string>> givens = {{}};
                if (arch_supports_decode_draft(arch, false)) {
                    givens.push_back({"--draft", "/nonexistent/draft.gguf"});
                }
                for (const auto & given : givens) {
                    const std::vector<std::string> expanded =
                        launch_profile_args(prof, given, {}, /*by_default=*/false);
                    std::vector<std::string> full = expanded;
                    full.insert(full.end(), given.begin(), given.end());

                    BackendArgs args = base_args_for(arch, PlacementBackend::Hip);
                    PFlashLaunchState pf;
                    std::string parse_err;
                    CHECK(parse_profile_tokens_into_args(arch, full, args, pf, parse_err));
                    CHECK(parse_err.empty());

                    BackendAdmissionContext adm;
                    BackendPreparation prep = BackendPlanBuilder::resolve(
                        args, adm, fake_model_info(arch), PlacementBackend::Hip);
                    const auto * plan = std::get_if<BackendPlan>(&prep);
                    CHECK(plan != nullptr);
                    if (plan) {
                        CHECK(plan->warnings().empty());
                    }
                }
            }

            // Default profiles: check moved-target (`--target-device hip:1`) and
            // `--target-device auto` single-GPU fallback hygiene.
            for (const std::string & def_name : card.default_profiles) {
                const LaunchProfile * prof = card.find(def_name);
                CHECK(prof != nullptr);
                if (!prof) continue;

                // 1) Moved explicit target (`--target-device hip:1`) drops multi-GPU flags cleanly.
                {
                    const std::vector<std::string> given = {"--target-device", "hip:1"};
                    const std::vector<std::string> expanded =
                        launch_profile_args(*prof, given, {}, /*by_default=*/true);
                    std::vector<std::string> full = expanded;
                    full.insert(full.end(), given.begin(), given.end());

                    BackendArgs args = base_args_for(arch, PlacementBackend::Hip);
                    PFlashLaunchState pf;
                    std::string parse_err;
                    CHECK(parse_profile_tokens_into_args(arch, full, args, pf, parse_err));
                    CHECK(args.device.gpu == 1);
                    CHECK(!args.expert_device.has_value());
                    if (profile_is_multi_gpu(*prof)) {
                        CHECK(args.max_concurrency == 1);
                        CHECK(!args.device.peer_access);
                        CHECK(args.expert_placement.empty());
                    }
                    BackendPreparation prep = BackendPlanBuilder::resolve(
                        args, BackendAdmissionContext{}, fake_model_info(arch),
                        PlacementBackend::Hip);
                    const auto * plan = std::get_if<BackendPlan>(&prep);
                    CHECK(plan != nullptr);
                    if (plan) CHECK(plan->warnings().empty());
                }

                // 2) `--target-device auto` with rollback produces clean C=1 single-GPU args.
                {
                    const std::vector<std::string> given = {"--target-device", "auto"};
                    const std::vector<std::string> expanded =
                        launch_profile_args(*prof, given, {}, /*by_default=*/true);
                    std::vector<std::string> injected_names;
                    for (const std::string & tok : expanded) {
                        if (tok.rfind("--", 0) == 0) {
                            injected_names.push_back(std::string(launch_flag_name(tok)));
                        }
                    }
                    BackendArgs args = base_args_for(arch, PlacementBackend::Hip);
                    PFlashLaunchState pf;
                    std::string parse_err;
                    CHECK(parse_profile_tokens_into_args(arch, expanded, args, pf, parse_err));
                    CHECK(!args.expert_device.has_value());

                    if (profile_is_multi_gpu(*prof)) {
                        rollback_multi_gpu_profile_flags(injected_names, args, pf);
                        CHECK(args.max_concurrency == 1);
                        CHECK(!args.device.peer_access);
                        CHECK(args.expert_placement.empty());
                        CHECK(args.ds4_router_bias.empty());
                        CHECK(args.ds4_protected_experts.empty());
                    }
                    BackendPreparation prep = BackendPlanBuilder::resolve(
                        args, BackendAdmissionContext{}, fake_model_info(arch),
                        PlacementBackend::Hip);
                    const auto * plan = std::get_if<BackendPlan>(&prep);
                    CHECK(plan != nullptr);
                    if (plan) CHECK(plan->warnings().empty());
                }
            }
        }
    }

    // Launch plan unification regressions:
    //  - Multi-GPU default profile rollback re-runs placement at C=1
    //  - `--target-device auto --prefill-drafter-device hip:1` works (both PFlash on and off+KVFlash)
    //  - `--draft-residency persistent` allowed off-target, rejected/auto-off colocated (incl. expert GPU)
    //  - `--pflash auto` monotonicity & early unsupported-arch handling
    void test_launch_plan_unification_and_rollbacks() {
        const GpuDeviceInfo r9700 = make_gpu(0, 32, 31, false, "gfx1201");
        const GpuDeviceInfo strix = make_gpu(1, 128, 96, true, "gfx1151");

        // 1) Qwen4-35B default multi-GPU profile (`--max-concurrency 10 --max-ctx 65536`)
        //    with Strix Halo busy: C=10 (11 GiB KV) doesn't fit on R9700, so rollback
        //    drops to C=1 (1.1 GiB KV) and succeeds on R9700!
        {
            GpuDeviceInfo busy_strix = strix;
            busy_strix.busy = true;
            BackendArgs args = base_args_for("qwen4exp", PlacementBackend::Hip);
            args.max_concurrency = 10;
            args.device.max_ctx = 65536;

            PFlashLaunchState pf;
            AutoPlacementSizing sizing;
            sizing.mem.total_bytes = 22 * GiB + 700 * (1ull << 20);
            sizing.mem.dense_bytes = 4 * GiB;
            sizing.mem.expert_bytes = 18 * GiB + 700 * (1ull << 20);
            sizing.mem.has_expert_split = true;
            sizing.kv_bytes = 11 * GiB;
            sizing.kv_bytes_c1 = 1 * GiB + 100 * (1ull << 20);

            const AutoLaunchOutcome out = resolve_auto_launch_placement(
                {r9700, busy_strix}, "qwen4exp", args, pf, sizing,
                /*has_profile=*/true, /*profile_by_default=*/true,
                /*profile_is_multi_gpu=*/true,
                {"--max-concurrency", "--cache-type-k", "--cache-type-v"},
                PlacementBackend::Hip);
            CHECK(out.ok);
            CHECK(out.rolled_back_profile);
            CHECK(args.max_concurrency == 1);
            CHECK(args.device.gpu == 0);
            CHECK(!args.expert_device.has_value());
        }

        // 2) Qwen4-35B default multi-GPU profile (`--max-concurrency 10 --max-ctx auto`)
        //    with `--pflash on` and both GPUs free: initial C=10 lands on R9700 alone
        //    with 0 PFlash reserve, rollback drops to C=1 and re-runs placement at C=1
        //    so PFlash reserve is accounted for cleanly.
        {
            BackendArgs args = base_args_for("qwen4exp", PlacementBackend::Hip);
            args.max_concurrency = 10;
            args.device.fit_ctx = true;
            args.device.max_ctx = 1048576;

            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = true;
            pf.pflash_drafter_configured = true;
            pf.pflash_drafter_weight_bytes = (long long) (1500ull << 20);

            AutoPlacementSizing sizing;
            sizing.mem.total_bytes = 22 * GiB + 700 * (1ull << 20);
            sizing.mem.dense_bytes = 4 * GiB;
            sizing.mem.expert_bytes = 18 * GiB + 700 * (1ull << 20);
            sizing.mem.has_expert_split = true;

            const AutoLaunchOutcome out = resolve_auto_launch_placement(
                {r9700, strix}, "qwen4exp", args, pf, sizing,
                /*has_profile=*/true, /*profile_by_default=*/true,
                /*profile_is_multi_gpu=*/true,
                {"--max-concurrency", "--max-ctx"},
                PlacementBackend::Hip);
            CHECK(out.ok);
            CHECK(out.rolled_back_profile);
            CHECK(args.max_concurrency == 1);
            CHECK(out.active_pflash_bytes > 0);
            CHECK(args.device.gpu == 0);

            const PostPlacementPFlashOutcome post =
                derive_post_placement_pflash("qwen4exp", args, pf, PlacementBackend::Hip);
            CHECK(post.ok);
            CHECK(args.pflash_reserve_gpu == 0);
            CHECK(args.pflash_reserve_bytes == pf.pflash_drafter_weight_bytes);
        }

        // 3) `--target-device auto --prefill-drafter-device hip:1` works cleanly,
        //    offloads PFlash to hip:1, suppresses LayerSplit on qwen35, and keeps
        //    `kvflash_drafter_gpu == 1` even when `--pflash off --kvflash auto`.
        {
            BackendArgs args = base_args_for("qwen4exp", PlacementBackend::Hip);
            args.device.max_ctx = 262144;
            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = true;
            pf.pflash_drafter_configured = true;
            pf.pflash_drafter_weight_bytes = (long long) (1500ull << 20);
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 1);

            AutoPlacementSizing sizing;
            sizing.mem.total_bytes = 22 * GiB + 700 * (1ull << 20);
            sizing.mem.dense_bytes = 4 * GiB;
            sizing.mem.expert_bytes = 18 * GiB + 700 * (1ull << 20);
            sizing.mem.has_expert_split = true;
            sizing.kv_bytes = 1 * GiB + 400 * (1ull << 20);
            sizing.kv_bytes_c1 = sizing.kv_bytes;

            const AutoLaunchOutcome out = resolve_auto_launch_placement(
                {r9700, strix}, "qwen4exp", args, pf, sizing,
                false, false, false, {}, PlacementBackend::Hip);
            CHECK(out.ok);
            CHECK(args.device.gpu == 0);
            CHECK(pf.auto_pflash_drafter_gpu == -1);  // user pin preserved, not overwritten

            const PostPlacementPFlashOutcome post =
                derive_post_placement_pflash("qwen4exp", args, pf, PlacementBackend::Hip);
            CHECK(post.ok);
            CHECK(pf.pflash_drafter_gpu == 1);
            CHECK(pf.pflash_drafter_off_target);
            CHECK(args.pflash_reserve_gpu == -1);     // off-target: nothing reserved on hip:0
            CHECK(args.kvflash_drafter_gpu == 1);
        }
        {
            // `--pflash off --kvflash auto --prefill-drafter-device hip:1`
            BackendArgs args = base_args_for("qwen35", PlacementBackend::Hip);
            args.device.max_ctx = 65536;
            PFlashLaunchState pf;
            pf.pflash_enabled = false;
            pf.pflash_set = true;
            pf.pflash_drafter_configured = true;
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 1);

            AutoPlacementSizing sizing;
            sizing.mem.total_bytes = 16 * GiB;
            sizing.kv_bytes = 1 * GiB;
            sizing.kv_bytes_c1 = 1 * GiB;

            const AutoLaunchOutcome out = resolve_auto_launch_placement(
                {r9700, strix}, "qwen35", args, pf, sizing,
                false, false, false, {}, PlacementBackend::Hip);
            CHECK(out.ok);
            CHECK(args.device.gpu == 0);

            const PostPlacementPFlashOutcome post =
                derive_post_placement_pflash("qwen35", args, pf, PlacementBackend::Hip);
            CHECK(post.ok);
            CHECK(args.kvflash_drafter_gpu == 1);

            // Non-existent pinned `--prefill-drafter-device hip:9` fails fast even with --pflash off.
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 9);
            const AutoLaunchOutcome bad_pin = resolve_auto_launch_placement(
                {r9700, strix}, "qwen35", args, pf, sizing,
                false, false, false, {}, PlacementBackend::Hip);
            CHECK(!bad_pin.ok);
        }

        // 4) `--draft-residency persistent` allowed off-target on concurrent qwen35,
        //    rejected when colocated on target or on NemoChonk's expert_device.
        {
            BackendArgs args = base_args_for("qwen35", PlacementBackend::Hip);
            args.paged_attention = true;
            args.max_concurrency = 4;
            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = true;
            pf.pflash_drafter_configured = true;
            pf.pflash_drafter_weight_bytes = (long long) (1500ull << 20);
            pf.draft_residency = DraftResidencyPolicy::Persistent;
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 1);

            const PostPlacementPFlashOutcome off_target =
                derive_post_placement_pflash("qwen35", args, pf, PlacementBackend::Hip);
            CHECK(off_target.ok);
            CHECK(pf.pflash_drafter_off_target);
            CHECK(args.kv_pool_reserve_bytes == 0);

            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 0);
            const PostPlacementPFlashOutcome colocated =
                derive_post_placement_pflash("qwen35", args, pf, PlacementBackend::Hip);
            CHECK(!colocated.ok);

            // NemoChonk with expert_device=hip:1 and PFlash on hip:1 is colocated -> rejected!
            BackendArgs nemo = base_args_for("nemochonk", PlacementBackend::Hip);
            nemo.expert_device = make_dev(PlacementBackend::Hip, 1);
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 1);
            const PostPlacementPFlashOutcome nemo_on_expert =
                derive_post_placement_pflash("nemochonk", nemo, pf, PlacementBackend::Hip);
            CHECK(!nemo_on_expert.ok);
        }

        // 5) Early unsupported-arch PFlash gate: auto-off under `--pflash auto`,
        //    fast refusal under `--pflash on`.
        for (const char * arch : {"gemma4", "qwen35moe", "laguna", "bailingmoe3"}) {
            BackendArgs args = base_args_for(arch, PlacementBackend::Hip);
            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = false;  // auto
            pf.pflash_drafter_configured = true;
            const PostPlacementPFlashOutcome auto_res =
                derive_post_placement_pflash(arch, args, pf, PlacementBackend::Hip);
            CHECK(auto_res.ok);
            CHECK(!pf.pflash_enabled);

            pf.pflash_enabled = true;
            pf.pflash_set = true;   // explicit --pflash on
            const PostPlacementPFlashOutcome on_res =
                derive_post_placement_pflash(arch, args, pf, PlacementBackend::Hip);
            CHECK(!on_res.ok);
            CHECK(on_res.exit_code == 2);
        }

        // 6) Serial IPC PFlash is rejected at C=1 (auto-off under `--pflash auto`,
        //    fast refusal under `--pflash on`), matching HttpServer's in-process requirement.
        {
            BackendArgs args = base_args_for("qwen35", PlacementBackend::Hip);
            args.max_concurrency = 1;
            args.draft_device = make_dev(PlacementBackend::Cuda, 0);
            args.remote_draft.ipc_bin = "/usr/bin/draft-ipc";
            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = false;
            pf.pflash_drafter_configured = true;
            pf.user_draft_device_set = true;
            const PostPlacementPFlashOutcome auto_ipc =
                derive_post_placement_pflash("qwen35", args, pf, PlacementBackend::Hip);
            CHECK(auto_ipc.ok);
            CHECK(!pf.pflash_enabled);
            CHECK(!pf.pflash_remote_drafter);

            pf.pflash_enabled = true;
            pf.pflash_set = true;
            const PostPlacementPFlashOutcome on_ipc =
                derive_post_placement_pflash("qwen35", args, pf, PlacementBackend::Hip);
            CHECK(!on_ipc.ok);
            CHECK(on_ipc.exit_code == 2);
        }

        // 7) `--pflash off --kvflash auto --prefill-drafter-device hip:1` preserves
        //    `kvflash_drafter_gpu = 1` even without `--prefill-drafter` CLI flag
        //    (e.g. when `LUCE_KVFLASH_DRAFTER` or model-dir discovery loads the scorer).
        {
            BackendArgs args = base_args_for("qwen35", PlacementBackend::Hip);
            PFlashLaunchState pf;
            pf.pflash_enabled = false;
            pf.pflash_set = true;
            pf.pflash_drafter_configured = false;
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 1);
            const PostPlacementPFlashOutcome res =
                derive_post_placement_pflash("qwen35", args, pf, PlacementBackend::Hip);
            CHECK(res.ok);
            CHECK(args.kvflash_drafter_gpu == 1);
        }

        // 8) `--pflash auto` fallback releases LayerSplit suppression when a bad
        //    pin is rejected, and switches to PFlash-off decode-drafter sizing.
        {
            std::vector<GpuDeviceInfo> split_gpus = {
                make_gpu(0, 20, 20, false, "gfx1201"),
                make_gpu(1, 20, 20, false, "gfx1201"),
            };
            BackendArgs args = base_args_for("qwen35", PlacementBackend::Hip);
            args.max_concurrency = 1;
            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = false;  // --pflash auto
            pf.pflash_drafter_configured = true;
            pf.pflash_drafter_weight_bytes = (long long) (1500ull << 20);
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 9);  // nonexistent

            AutoPlacementSizing sz;
            sz.mem.total_bytes = 26 * GiB;  // only fits via 2-GPU LayerSplit
            sz.kv_bytes = 1 * GiB;
            sz.kv_bytes_c1 = 1 * GiB;
            const AutoLaunchOutcome res = resolve_auto_launch_placement(
                split_gpus, "qwen35", args, pf, sz,
                false, false, false, {}, PlacementBackend::Hip);
            CHECK(res.ok);
            CHECK(!pf.pflash_enabled);
            CHECK(pf.pflash_pin_rejected);
            CHECK(res.placement.technique == MultiGpuTechnique::LayerSplit);
            CHECK(res.placement.gpus.size() == 2);

            // Single-GPU serial qwen35 with decode drafter: when `--pflash auto`
            // drops PFlash because the PFlash reserve does not fit, the retry uses
            // `draft_bytes_no_pflash` / `rollback_bytes_no_pflash` and moves the
            // decode drafter off-target to peer hip:1.
            std::vector<GpuDeviceInfo> dual_gpus = {
                make_gpu(0, 24, 24, false, "gfx1201"),
                make_gpu(1, 8, 8, false, "gfx1201"),
            };
            BackendArgs args2 = base_args_for("qwen35", PlacementBackend::Hip);
            args2.max_concurrency = 1;
            PFlashLaunchState pf2;
            pf2.pflash_enabled = true;
            pf2.pflash_set = false;  // --pflash auto
            pf2.pflash_drafter_configured = true;
            pf2.pflash_drafter_weight_bytes = (long long) (1500ull << 20);
            pf2.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 9);

            AutoPlacementSizing sz2;
            sz2.mem.total_bytes = 19 * GiB;
            sz2.kv_bytes = 1 * GiB;
            sz2.kv_bytes_c1 = 1 * GiB;
            sz2.draft_bytes = 0;                 // 0 while PFlash was enabled
            sz2.rollback_bytes = 0;
            sz2.draft_bytes_no_pflash = 3 * GiB; // non-zero once PFlash falls off
            sz2.rollback_bytes_no_pflash = 2 * GiB;
            const AutoLaunchOutcome res2 = resolve_auto_launch_placement(
                dual_gpus, "qwen35", args2, pf2, sz2,
                false, false, false, {}, PlacementBackend::Hip);
            CHECK(res2.ok);
            CHECK(!pf2.pflash_enabled);
            CHECK(res2.placement.gpus == std::vector<int>({0}));
            CHECK(res2.placement.draft_gpu == 1);
            CHECK(args2.draft_device.gpu == 1);
        }

        // 9) Off-target PFlash under `--max-ctx auto` (`fit_ctx`) caps fitted context
        //    to what the separate PFlash GPU can actually score.
        {
            std::vector<GpuDeviceInfo> gpus = {
                make_gpu(0, 64, 64, false, "gfx1201"),
                make_gpu(1, 6, 6, false, "gfx1201"),   // small peer: ~1.4 GiB drafter + ~4 GiB scoring (~65K ctx)
            };
            BackendArgs args = base_args_for("qwen4exp", PlacementBackend::Hip);
            args.device.fit_ctx = true;
            args.device.max_ctx = 262144;
            PFlashLaunchState pf;
            pf.pflash_enabled = true;
            pf.pflash_set = true;
            pf.pflash_drafter_configured = true;
            pf.pflash_drafter_weight_bytes = (long long) (1444ll << 20);
            pf.user_pflash_drafter_device = make_dev(PlacementBackend::Hip, 1);

            AutoPlacementSizing sz;
            sz.mem.total_bytes = 22 * GiB;
            sz.kv_bytes = 1 * GiB;
            sz.kv_bytes_c1 = 1 * GiB;
            const AutoLaunchOutcome placed = resolve_auto_launch_placement(
                gpus, "qwen4exp", args, pf, sz,
                false, false, false, {}, PlacementBackend::Hip);
            CHECK(placed.ok);
            CHECK(pf.off_target_pflash_free_bytes.has_value());

            const PostPlacementPFlashOutcome derived =
                derive_post_placement_pflash("qwen4exp", args, pf, PlacementBackend::Hip);
            CHECK(derived.ok);
            CHECK(pf.pflash_drafter_off_target);
            CHECK(args.device.max_ctx < 262144);
            CHECK(args.device.max_ctx >= 4096);
            CHECK((args.device.max_ctx % 4096) == 0);
            const uint64_t final_res = (uint64_t) pflash_concurrent_reserve_bytes(
                pf.pflash_drafter_weight_bytes, args.device.max_ctx);
            CHECK(auto_device_required_bytes(final_res) <= 6 * GiB);
        }

        // 10) Shared strict CLI value parsers reject malformed tokens and accept valid ones.
        {
            bool is_auto = false;
            int val = 0;
            CHECK(parse_chunk_arg("auto", is_auto, val) && is_auto);
            CHECK(parse_chunk_arg("512", is_auto, val) && !is_auto && val == 512);
            CHECK(!parse_chunk_arg("512junk", is_auto, val));
            CHECK(!parse_chunk_arg("0", is_auto, val));
            CHECK(!parse_chunk_arg("-16", is_auto, val));
            CHECK(parse_max_ctx_arg("auto", is_auto, val) && is_auto);
            CHECK(parse_max_ctx_arg("262144", is_auto, val) && !is_auto && val == 262144);
            CHECK(!parse_max_ctx_arg("262144k", is_auto, val));
        }
    }

    // Invariant 8: Qwen4Exp `--max-ctx auto` x `--kvflash auto` (+ PFlash) policy math.
    void test_qwen4exp_fit_ctx_kvflash_policy() {
        // 1) QSA ceiling caps 1M trained context to 262,144 under fit_ctx,
        //    preserves 1M for non-QSA models and explicit --max-ctx.
        CHECK(qwen4exp_fit_ctx_ceiling(1048576, /*fit_ctx=*/true, /*qsa_active=*/true) == 262144);
        CHECK(qwen4exp_fit_ctx_ceiling(1048576, /*fit_ctx=*/true, /*qsa_active=*/false) == 1048576);
        CHECK(qwen4exp_fit_ctx_ceiling(1048576, /*fit_ctx=*/false, /*qsa_active=*/true) == 1048576);

        // 2) Single-GPU R9700 (9.1 GiB free after 22.7 GiB weights) + `--max-ctx auto`
        //    + `--pflash on` (colocated) + `--kvflash auto`: must NOT collapse KVFlash to 0!
        const int64_t kv_per_tok_q8 = 10 * 1088;  // 10 full layers * 2 kv_heads * (256 q8_0 K + V)
        const int64_t mtp_per_tok_q8 = 1088;
        const int64_t recall_f16_per_tok = 10 * 384;
        const int64_t pflash_fixed = (int64_t) (1444ll << 20);  // ~1.41 GiB
        const int64_t pflash_per_tok = kPFlashScoringBytesPerToken;

        Qwen4ExpKvFlashReserveInput res_in;
        res_in.free_bytes = (int64_t) (9100ll << 20);  // 9.10 GiB
        res_in.base_overhead_bytes = (2ll << 30);
        res_in.pflash_fixed_bytes = pflash_fixed;
        res_in.pflash_bytes_per_token = pflash_per_tok;
        res_in.mtp_bytes_per_token = mtp_per_tok_q8;
        res_in.recall_bytes_per_token = recall_f16_per_tok;
        res_in.max_ctx = 262144;
        res_in.fit_ctx = true;

        const int64_t reserve = qwen4exp_kvflash_auto_reserve_bytes(res_in);
        CHECK(reserve < res_in.free_bytes);
        const int64_t usable_half = (res_in.free_bytes - reserve) / 2;
        const int64_t vram_tokens = usable_half / kv_per_tok_q8;
        CHECK(vram_tokens >= 16384);  // hits full 16K speed cap instead of collapsing to 0!

        // Pre-cache clamp immediately jumps from 262,144 down to ~90K-94K in one step.
        Qwen4ExpPreClampInput clamp_in;
        clamp_in.free_bytes = (size_t) res_in.free_bytes;
        clamp_in.base_reserve_bytes = (2ull << 30);
        clamp_in.pflash_fixed_bytes = (size_t) pflash_fixed;
        clamp_in.pflash_bytes_per_token = (size_t) pflash_per_tok;
        clamp_in.mtp_bytes_per_token = (size_t) mtp_per_tok_q8;
        clamp_in.pool_fixed_bytes = 16384u * (size_t) kv_per_tok_q8;
        clamp_in.local_ctx_kv_bytes_per_token = (size_t) recall_f16_per_tok;
        clamp_in.max_ctx = 262144;
        const int clamped = qwen4exp_pre_cache_fit_ctx_clamp(clamp_in);
        CHECK(clamped >= 73728 && clamped <= 102400);
        CHECK((clamped % 4096) == 0);

        // 3) Explicit `--max-ctx 262144` (`fit_ctx = false`) charges the full committed context.
        res_in.fit_ctx = false;
        const int64_t explicit_res = qwen4exp_kvflash_auto_reserve_bytes(res_in);
        CHECK(explicit_res > res_in.free_bytes);

        // 4) Single-GPU R9700 + `--max-ctx auto` + `--kvflash auto` without PFlash at C=2:
        //    must also keep KVFlash active (previously 1M recall_f16 = 7.5 GiB killed it).
        Qwen4ExpKvFlashReserveInput c2_in;
        c2_in.free_bytes = (int64_t) (9100ll << 20);
        c2_in.base_overhead_bytes = (2ll << 30);
        c2_in.mtp_bytes_per_token = 2 * mtp_per_tok_q8;
        c2_in.recall_bytes_per_token = 2 * recall_f16_per_tok;
        c2_in.max_ctx = 262144;
        c2_in.fit_ctx = true;
        const int64_t c2_res = qwen4exp_kvflash_auto_reserve_bytes(c2_in);
        CHECK(c2_res < c2_in.free_bytes);
        CHECK(((c2_in.free_bytes - c2_res) / 2) / (2 * kv_per_tok_q8) >= 16384);

        // 5) Qwen4ExpContextFit bisects via midpoint when shortfall is unknown (missing == 0)
        //    instead of jumping directly to misses - 4096 after a pre-clamp or OOM probe.
        {
            Qwen4ExpContextFit fit;
            fit.fits = 4096;
            fit.spare = 1024ull << 20;
            fit.misses = 262144;
            fit.missing = 0;
            const int probe = fit.next(/*position_bytes=*/1024);
            CHECK(probe == 131072);
        }

        // 6) Fixed KVFlash pool with tiny position_bytes: probes unpooled boundary
        //    (and then 4096) instead of giving up when search.next() returns 0.
        {
            CHECK(qwen4exp_unpooled_fallback_ctx(262144, 131072, /*has_kvflash=*/true) == 131072);
            CHECK(qwen4exp_unpooled_fallback_ctx(131072, 131072, /*has_kvflash=*/false) == 4096);
            CHECK(qwen4exp_unpooled_fallback_ctx(4096, 131072, /*has_kvflash=*/false) == 0);
        }
    }
};

TEST_CASE(LaunchInvariantsFixture, launch_invariants_suite) {
    test_invariant_concurrency_1_to_10();
    test_invariant_pflash_matrix_and_codecs();
    test_invariant_kvflash_matrix();
    test_invariant_auto_multi_gpu_monotonicity();
    test_invariant_all_model_cards_and_profiles();
    test_launch_plan_unification_and_rollbacks();
    test_qwen4exp_fit_ctx_kvflash_policy();
}
