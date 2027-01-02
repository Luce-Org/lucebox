// Unit tests for launch policy: `--target-device auto` selection and
// `--profile` expansion. Both are pure functions over resolved facts, so
// they need no model file or GPU; the profiles are the repository's model
// cards (LUCE_MODEL_CARDS_SOURCE_DIR).

#include "CppUnitTestFramework.hpp"
#include "../scoped_env.h"
#include "placement/device_select.h"
#include "common/chain_rollback_policy.h"
#include "common/feature_gate.h"
#include "server/launch_profiles.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace CppUnitTestFramework;
using namespace luce::common;
using namespace luce::server;

namespace {

constexpr uint64_t GiB = 1ull << 30;

GpuDeviceInfo device(int index, uint64_t total_gib, bool integrated) {
    GpuDeviceInfo info;
    info.index = index;
    info.total_bytes = total_gib * GiB;
    info.integrated = integrated;
    return info;
}

bool contains_flag(const std::vector<std::string> & args, const char * flag) {
    for (const std::string & arg : args) {
        if (arg == flag) return true;
    }
    return false;
}

CardProfiles card_profiles(const std::string & stem) {
    CardProfiles card;
    std::string error;
    const std::filesystem::path path =
        std::filesystem::path(LUCE_MODEL_CARDS_SOURCE_DIR) / (stem + ".json");
    if (!std::filesystem::exists(path) || !load_card_profiles(path, card, error)) {
        throw std::runtime_error("model card " + stem + ": " + error);
    }
    return card;
}

LaunchProfile card_profile(const char * stem, const char * name) {
    const CardProfiles card = card_profiles(stem);
    const LaunchProfile * profile = card.find(name);
    if (!profile) throw std::runtime_error(std::string("no profile ") + name + " in " + stem);
    return *profile;
}

std::string value_of(const std::vector<std::string> & args, const char * flag) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == flag) return args[i + 1];
    }
    return {};
}

std::string env_of(const LaunchProfile & profile, const char * name) {
    for (const LaunchProfileEnv & entry : profile.env) {
        if (entry.name == name) return entry.value;
    }
    return {};
}

struct LaunchPolicyFixture : CommonFixture {
    using CommonFixture::CommonFixture;

    void test_auto_device_prefers_discrete_gpu_that_fits() {
        // R9700 (32 GiB, device 0) + Strix Halo (96 GiB, integrated, device 1).
        const std::vector<GpuDeviceInfo> devices = {
            device(0, 32, false), device(1, 96, true)};
        const AutoDeviceChoice qwen = choose_auto_target_device(devices, 15 * GiB);
        CHECK(qwen.index == 0);
        CHECK(qwen.fits);

        // The same pair enumerated the other way round still picks the dGPU.
        const std::vector<GpuDeviceInfo> reversed = {
            device(0, 96, true), device(1, 32, false)};
        CHECK(choose_auto_target_device(reversed, 15 * GiB).index == 1);
    }

    void test_auto_device_moves_large_model_to_device_that_fits() {
        const std::vector<GpuDeviceInfo> devices = {
            device(0, 32, false), device(1, 120, true)};
        const AutoDeviceChoice ds4 = choose_auto_target_device(devices, 88 * GiB);
        CHECK(ds4.index == 1);
        CHECK(ds4.fits);
    }

    void test_auto_device_falls_back_to_largest() {
        // Nothing holds 100 GiB of weights; the largest device is still the
        // right one to try.
        const std::vector<GpuDeviceInfo> devices = {
            device(0, 32, false), device(1, 96, true)};
        const AutoDeviceChoice big = choose_auto_target_device(devices, 100 * GiB);
        CHECK(big.index == 1);
        CHECK(!big.fits);

        // Issue #712: 91.5 GiB of DeepSeek V4 weights on R9700 + Strix Halo.
        const AutoDeviceChoice ds4 = choose_auto_target_device(
            devices, 91 * GiB + GiB / 2);
        CHECK(ds4.index == 1);
        CHECK(ds4.fits);

        CHECK(choose_auto_target_device({}, GiB).index == -1);
    }

    void test_auto_device_keeps_first_of_equal_discrete_gpus() {
        const std::vector<GpuDeviceInfo> devices = {
            device(0, 24, false), device(1, 24, false)};
        CHECK(choose_auto_target_device(devices, 10 * GiB).index == 0);
    }

    void test_required_bytes_margin() {
        CHECK(auto_device_required_bytes(GiB) == 3 * GiB);
        CHECK(auto_device_required_bytes(30 * GiB) == 33 * GiB);
        CHECK(auto_device_required_bytes(100 * GiB) == 104 * GiB);
    }

    void test_auto_device_counts_the_kv_cache() {
        // 26 GiB of weights fit a 32 GiB card with the flat margin alone, but
        // not with the KV cache of a long context on top.
        const std::vector<GpuDeviceInfo> devices = {
            device(0, 32, false), device(1, 96, true)};
        CHECK(auto_device_required_bytes(26 * GiB, 5 * GiB) ==
              26 * GiB + 5 * GiB + 26 * GiB / 10);
        CHECK(choose_auto_target_device(devices, 26 * GiB).index == 0);
        const AutoDeviceChoice long_ctx = choose_auto_target_device(devices, 26 * GiB, 5 * GiB);
        CHECK(long_ctx.index == 1);
        CHECK(long_ctx.fits);
    }

    // R9700 (32 GiB) + Strix Halo, as HIP reports them: the integrated GPU's
    // total is its address space, its free memory is what a model can use.
    std::vector<GpuDeviceInfo> r9700_strix(bool r9700_busy, bool strix_busy) {
        GpuDeviceInfo r9700 = device(0, 32, false);
        r9700.free_bytes = 31 * GiB;
        r9700.busy = r9700_busy;
        r9700.busy_by = r9700_busy ? "pid 42 luce_server" : "";
        GpuDeviceInfo strix = device(1, 1280, true);
        strix.free_bytes = 120 * GiB;
        strix.busy = strix_busy;
        return {r9700, strix};
    }

    void test_auto_placement_follows_gpu_availability() {
        AutoPlacementRequest ds4;
        ds4.model_bytes = 91 * GiB + GiB / 2;
        ds4.technique = arch_multi_gpu_technique("deepseek4");
        CHECK(ds4.technique == MultiGpuTechnique::ExpertParallel);

        // Both free: dense work on the R9700, the other experts on Strix Halo.
        const AutoPlacement both = choose_auto_placement(r9700_strix(false, false), ds4);
        CHECK(both.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(both.gpus == std::vector<int>({0, 1}));
        CHECK(both.fits);

        // R9700 busy: Strix Halo alone, and the reason names the busy process.
        const AutoPlacement strix = choose_auto_placement(r9700_strix(true, false), ds4);
        CHECK(strix.technique == MultiGpuTechnique::None);
        CHECK(strix.gpus == std::vector<int>({1}));
        CHECK(strix.reason.find("pid 42 luce_server") != std::string::npos);

        // Strix Halo busy: the R9700 cannot hold DeepSeek4, which cannot
        // offload, so there is no placement rather than a failed load.
        CHECK(choose_auto_placement(r9700_strix(false, true), ds4).gpus.empty());
        CHECK(choose_auto_placement(r9700_strix(true, true), ds4).gpus.empty());

        // A model that cannot offload never lands on a GPU that is too small.
        AutoPlacementRequest offload = ds4;
        offload.can_offload = true;
        CHECK(choose_auto_placement(r9700_strix(false, true), offload).gpus ==
              std::vector<int>({0}));
    }

    void test_auto_placement_splits_only_what_one_discrete_gpu_cannot_hold() {
        AutoPlacementRequest large;
        large.model_bytes = 48 * GiB;
        large.technique = arch_multi_gpu_technique("qwen35");
        CHECK(large.technique == MultiGpuTechnique::LayerSplit);

        // Layers follow free memory: 31 GiB on the R9700, 120 GiB on Strix.
        const AutoPlacement split = choose_auto_placement(r9700_strix(false, false), large);
        CHECK(split.technique == MultiGpuTechnique::LayerSplit);
        CHECK(split.gpus == std::vector<int>({0, 1}));
        CHECK(split.layer_weights == std::vector<double>({31.0 * GiB, 120.0 * GiB}));

        // A model the R9700 holds alone stays there even when both are free:
        // splitting it with Strix Halo only slows it down.
        AutoPlacementRequest small = large;
        small.model_bytes = 15 * GiB;
        const AutoPlacement alone = choose_auto_placement(r9700_strix(false, false), small);
        CHECK(alone.technique == MultiGpuTechnique::None);
        CHECK(alone.gpus == std::vector<int>({0}));

        // Without a multi-GPU technique (or under a profile) one GPU must fit.
        AutoPlacementRequest single = large;
        single.technique = MultiGpuTechnique::None;
        CHECK(choose_auto_placement(r9700_strix(false, false), single).gpus ==
              std::vector<int>({1}));
    }

    void test_auto_placement_never_uses_exhausted_devices() {
        auto devices = r9700_strix(false, false);
        devices[0].free_bytes = 0;
        AutoPlacementRequest request;
        request.model_bytes = 15 * GiB;
        request.technique = MultiGpuTechnique::LayerSplit;
        const AutoPlacement placement = choose_auto_placement(devices, request);
        CHECK(placement.gpus == std::vector<int>({1}));
        CHECK(placement.fits);

        devices[1].free_bytes = 0;
        CHECK(choose_auto_placement(devices, request).gpus.empty());
        request.can_offload = true;
        CHECK(choose_auto_placement(devices, request).gpus.empty());
    }

    // Qwen3.8-27B: 64 target layers, a full-attention layer every 4th.
    static RollbackCacheDims qwen38_27b_dims() {
        RollbackCacheDims dims;
        dims.n_delta_layers = 48;
        dims.ssm_d_inner = 6144;
        dims.ssm_dt_rank = 48;
        dims.ssm_d_state = 128;
        dims.ssm_n_group = 16;
        dims.ssm_d_conv = 4;
        return dims;
    }

    void test_rollback_cache_bytes_match_the_backend_allocation() {
        const RollbackCacheDims dims = qwen38_27b_dims();
        // The size a T4 refused for this model with its 8-token DFlash 2
        // drafter: "failed to allocate CUDA0 buffer of size 1386479616".
        const uint64_t f32 = rollback_cache_bytes(dims, 8, /*checkpoint_f32=*/true, /*specla=*/false);
        CHECK(f32 == 1386479616ull);
        // F16 halves the 48 x 8 checkpoints of 128 x 128 x 48 floats.
        const uint64_t f16 = rollback_cache_bytes(dims, 8, false, false);
        CHECK(f32 - f16 == 48ull * 8 * (128 * 128 * 48 * 2));
        // SpecLA keeps factors instead of states, also for a 23-node tree.
        CHECK(rollback_cache_bytes(dims, 23, true, /*specla=*/true) < f16);
        // Checkpoints grow with the verify width.
        CHECK(rollback_cache_bytes(dims, 16, true, false) > f32);

        RollbackCacheDims other;
        CHECK(rollback_cache_bytes(other, 8, true, false) == 0);
        CHECK(rollback_cache_bytes(dims, 0, true, false) == 0);
    }

    // Two Tesla T4s as CUDA reports them free: 14806 MiB each.
    static std::vector<GpuDeviceInfo> two_t4() {
        GpuDeviceInfo a = device(0, 15, false);
        a.free_bytes = 14806ull << 20;
        GpuDeviceInfo b = device(1, 15, false);
        b.free_bytes = 14806ull << 20;
        return {a, b};
    }

    // Qwen3.8-27B Q3_K_XL with its DFlash 2 Q8_0 drafter at --max-ctx 2048.
    static AutoPlacementRequest qwen38_q3_with_drafter() {
        AutoPlacementRequest request;
        request.model_bytes = 13146393504ull;
        request.kv_bytes = 80ull << 20;
        request.technique = MultiGpuTechnique::LayerSplit;
        request.draft_bytes = 2045471776ull;
        request.rollback_bytes = 1386479616ull;
        return request;
    }

    void test_auto_placement_moves_a_drafter_that_does_not_fit_beside_the_target() {
        // One T4 holds the model alone, so it is not split. Beside it the
        // drafter and the rollback checkpoints do not fit (the launch loaded
        // and then failed every request): the drafter takes the empty T4.
        const AutoPlacementRequest request = qwen38_q3_with_drafter();
        const AutoPlacement placement = choose_auto_placement(two_t4(), request);
        CHECK(placement.technique == MultiGpuTechnique::None);
        CHECK(placement.gpus == std::vector<int>({0}));
        CHECK(placement.fits);
        CHECK(placement.draft_gpu == 1);

        // The target keeps the placement it has without the drafter.
        AutoPlacementRequest no_drafter = request;
        no_drafter.draft_bytes = 0;
        no_drafter.rollback_bytes = 0;
        const AutoPlacement before = choose_auto_placement(two_t4(), no_drafter);
        CHECK(before.gpus == placement.gpus);
        CHECK(before.technique == placement.technique);
        CHECK(before.draft_gpu == -1);
    }

    void test_auto_placement_keeps_a_drafter_that_fits_beside_the_target() {
        const AutoPlacementRequest request = qwen38_q3_with_drafter();
        // 24 GiB cards hold the model, its drafter and the checkpoints.
        std::vector<GpuDeviceInfo> large = two_t4();
        large[0].free_bytes = 23 * GiB;
        large[1].free_bytes = 23 * GiB;
        CHECK(choose_auto_placement(large, request).draft_gpu == -1);

        // The checkpoints alone can be what does not fit.
        std::vector<GpuDeviceInfo> tight = two_t4();
        const uint64_t target_and_drafter =
            auto_device_required_bytes(request.model_bytes, request.kv_bytes) + request.draft_bytes;
        tight[0].free_bytes = target_and_drafter + request.rollback_bytes - 1;
        CHECK(choose_auto_placement(tight, request).draft_gpu == 1);
        tight[0].free_bytes += 1;
        CHECK(choose_auto_placement(tight, request).draft_gpu == -1);
    }

    void test_auto_placement_moves_a_drafter_only_to_a_gpu_that_holds_it() {
        const AutoPlacementRequest request = qwen38_q3_with_drafter();
        // No other GPU, or none with room for the drafter: nothing changes.
        std::vector<GpuDeviceInfo> one = {two_t4()[0]};
        const AutoPlacement alone = choose_auto_placement(one, request);
        CHECK(alone.gpus == std::vector<int>({0}));
        CHECK(alone.draft_gpu == -1);

        std::vector<GpuDeviceInfo> full = two_t4();
        full[1].free_bytes = auto_device_required_bytes(request.draft_bytes) - 1;
        CHECK(choose_auto_placement(full, request).draft_gpu == -1);
        full[1].busy = true;
        full[1].free_bytes = 14 * GiB;
        CHECK(choose_auto_placement(full, request).draft_gpu == -1);

        // Discrete before integrated, then the roomiest.
        std::vector<GpuDeviceInfo> three = two_t4();
        GpuDeviceInfo igpu = device(2, 128, true);
        igpu.free_bytes = 100 * GiB;
        three.push_back(igpu);
        three[1].free_bytes = 6 * GiB;
        CHECK(choose_auto_placement(three, request).draft_gpu == 1);
        GpuDeviceInfo roomy = device(3, 12, false);
        roomy.free_bytes = 11 * GiB;
        three.push_back(roomy);
        CHECK(choose_auto_placement(three, request).draft_gpu == 3);
    }

    void test_auto_placement_leaves_a_split_target_its_drafter() {
        // The IQ4_XS file at 8192 tokens: no T4 holds it alone, so it is
        // split by layer and the drafter stays with the first shard.
        AutoPlacementRequest request = qwen38_q3_with_drafter();
        request.model_bytes = 14352911264ull;
        request.kv_bytes = 320ull << 20;
        const AutoPlacement placement = choose_auto_placement(two_t4(), request);
        CHECK(placement.technique == MultiGpuTechnique::LayerSplit);
        CHECK(placement.draft_gpu == -1);
    }

    void test_auto_placement_preserves_requested_features() {
        const auto devices = r9700_strix(false, false);
        AutoPlacementRequest request;
        request.model_bytes = 48 * GiB;
        BackendArgs args;
        args.paged_attention = true;
        request.technique = auto_multi_gpu_technique("qwen35", args);
        const AutoPlacement paged = choose_auto_placement(devices, request);
        CHECK(paged.technique == MultiGpuTechnique::None);
        CHECK(paged.gpus == std::vector<int>({1}));
        args.device.backend = compiled_placement_backend();
        args.device.gpu = paged.gpus.front();
        CHECK(check_feature_compatibility(args, {}, "qwen35",
              compiled_placement_backend(), compiled_placement_backend()).empty());

        args.paged_attention = false;
        args.mmproj_path = "vision.gguf";
        request.technique = auto_multi_gpu_technique("qwen35", args);
        CHECK(choose_auto_placement(devices, request).gpus == std::vector<int>({1}));

        args.mmproj_path.reset();
        args.draft_path = "draft.gguf";
        request.technique = auto_multi_gpu_technique("gemma4", args);
        CHECK(choose_auto_placement(devices, request).gpus == std::vector<int>({1}));
        // Qwen's layer adapter does support its ordinary decode drafter.
        request.technique = auto_multi_gpu_technique("qwen35", args);
        CHECK(choose_auto_placement(devices, request).technique == MultiGpuTechnique::LayerSplit);
    }

    void test_auto_placement_preserves_separate_vision_encoder() {
        const auto devices = r9700_strix(false, false);
        BackendArgs args;
        args.mmproj_path = "vision.gguf";
        DevicePlacement encoder;
        encoder.backend = compiled_placement_backend();
        encoder.gpu = 0;
        args.mmproj_device = encoder;
        AutoPlacementRequest request;
        request.model_bytes = 91 * GiB;
        request.technique = auto_multi_gpu_technique("deepseek4", args);
        const AutoPlacement placement = choose_auto_placement(devices, request);
        CHECK(placement.technique == MultiGpuTechnique::None);
        CHECK(placement.gpus == std::vector<int>({1}));

        // Without a separately placed encoder, two expert owners are valid.
        args.mmproj_device.reset();
        request.technique = auto_multi_gpu_technique("deepseek4", args);
        CHECK(choose_auto_placement(devices, request).technique ==
              MultiGpuTechnique::ExpertParallel);
    }

    static AutoPlacementRequest qwen4_flash_next_request(uint64_t kv_gib = 4) {
        AutoPlacementRequest req;
        req.target_min_bytes = 4 * GiB + GiB / 4;   // ~4.25 GiB dense + shared + output
        req.expert_min_bytes = 71 * GiB + 3 * GiB / 4;  // ~71.75 GiB trunk routed experts
        req.model_bytes = req.target_min_bytes + req.expert_min_bytes;  // 76 GiB GPU-resident
        req.kv_bytes = kv_gib * GiB;
        req.technique = arch_multi_gpu_technique("qwen4exp");
        req.expert_kv_overflow = true;
        return req;
    }

    void test_auto_placement_qwen4exp_moe_split_r9700_strix() {
        // R9700 (31.8 GiB free) + Strix Halo (96.0 GiB free): the exact topology
        // where Qwen3.8-Flash-Next (76 GiB GPU-resident + 4 GiB KV) must split.
        GpuDeviceInfo r9700 = device(0, 32, false);
        r9700.free_bytes = 31 * GiB + 800 * (1ull << 20);
        GpuDeviceInfo strix = device(1, 1280, true);
        strix.free_bytes = 96 * GiB;
        const std::vector<GpuDeviceInfo> pair = {r9700, strix};

        BackendArgs args;
        args.max_concurrency = 2;
        args.mmproj_path = "vision.gguf";
        CHECK(auto_multi_gpu_technique("qwen4exp", args) == MultiGpuTechnique::ExpertParallel);

        // Single-GPU fit stays on the R9700 alone (no split).
        AutoPlacementRequest small;
        small.target_min_bytes = 3 * GiB;
        small.expert_min_bytes = 18 * GiB;
        small.model_bytes = 21 * GiB;
        small.kv_bytes = 2 * GiB;
        small.technique = auto_multi_gpu_technique("qwen4exp", args);
        small.expert_kv_overflow = true;
        const AutoPlacement solo = choose_auto_placement(pair, small);
        CHECK(solo.technique == MultiGpuTechnique::None);
        CHECK(solo.gpus == std::vector<int>({0}));
        CHECK(solo.fits);

        // Qwen3.8-Flash-Next: does not fit R9700 alone -> prefers dual-GPU
        // ExpertParallel (target hip:0 R9700, expert hip:1 Strix Halo) over
        // single iGPU.
        const AutoPlacementRequest flash_next = qwen4_flash_next_request(/*kv_gib=*/4);
        const AutoPlacement split = choose_auto_placement(pair, flash_next);
        CHECK(split.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(split.gpus == std::vector<int>({0, 1}));
        CHECK(split.fits);

        // Even when no single GPU holds the model alone (95 GiB resident > 96 GiB
        // once KV + margin are added), the asymmetric split succeeds.
        AutoPlacementRequest larger = flash_next;
        larger.target_min_bytes = 12 * GiB;
        larger.expert_min_bytes = 83 * GiB;
        larger.model_bytes = 95 * GiB;
        const AutoPlacement split_large = choose_auto_placement(pair, larger);
        CHECK(split_large.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(split_large.gpus == std::vector<int>({0, 1}));
        CHECK(split_large.fits);

        // Reversed enumeration (iGPU first, dGPU second) still keeps dense+KV
        // on the R9700 and routed experts on Strix Halo.
        GpuDeviceInfo strix0 = strix; strix0.index = 0;
        GpuDeviceInfo r9700_1 = r9700; r9700_1.index = 1;
        const AutoPlacement reversed = choose_auto_placement({strix0, r9700_1}, flash_next);
        CHECK(reversed.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(reversed.gpus == std::vector<int>({1, 0}));

        // R9700 busy: 76 GiB resident + 4 GiB KV + 4 GiB margin = 84 GiB fits
        // on Strix Halo alone; the 95 GiB model does not fit and fails cleanly.
        std::vector<GpuDeviceInfo> busy_r9700 = pair;
        busy_r9700[0].busy = true;
        busy_r9700[0].busy_by = "pid 77 luce_server";
        const AutoPlacement strix_only = choose_auto_placement(busy_r9700, flash_next);
        CHECK(strix_only.technique == MultiGpuTechnique::None);
        CHECK(strix_only.gpus == std::vector<int>({1}));
        CHECK(strix_only.fits);
        CHECK(choose_auto_placement(busy_r9700, larger).gpus.empty());

        // Strix Halo busy: R9700 cannot hold Qwen3.8-Flash-Next alone.
        std::vector<GpuDeviceInfo> busy_strix = pair;
        busy_strix[1].busy = true;
        CHECK(choose_auto_placement(busy_strix, flash_next).gpus.empty());

        // Small model with huge multi-slot KV (e.g. Qwen4-35B-A3B 10x256K)
        // overflows KV onto Strix Halo via ExpertParallel.
        AutoPlacementRequest big_kv = small;
        big_kv.kv_bytes = 18 * GiB;
        const AutoPlacement kv_split = choose_auto_placement(pair, big_kv);
        CHECK(kv_split.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(kv_split.gpus == std::vector<int>({0, 1}));
    }

    void test_auto_placement_expert_parallel_pair_ordering_and_rejections() {
        const AutoPlacementRequest flash_next = qwen4_flash_next_request(/*kv_gib=*/4);

        // Undersized discrete GPU (4 GiB < 4.25 dense + 2 margin) + 96 GiB iGPU:
        // rejects (0, 1) and falls back cleanly to single iGPU {1} instead of OOMing.
        GpuDeviceInfo tiny = device(0, 4, false); tiny.free_bytes = 4 * GiB;
        GpuDeviceInfo strix = device(1, 1280, true); strix.free_bytes = 96 * GiB;
        const AutoPlacement fallback = choose_auto_placement({tiny, strix}, flash_next);
        CHECK(fallback.technique == MultiGpuTechnique::None);
        CHECK(fallback.gpus == std::vector<int>({1}));
        CHECK(fallback.fits);

        // Asymmetric two discrete GPUs (24 GiB + 80 GiB): only (0, 1) fits
        // (smaller GPU on dense+KV, larger GPU on 71.75 GiB routed experts).
        GpuDeviceInfo d24 = device(0, 24, false); d24.free_bytes = 24 * GiB;
        GpuDeviceInfo d80 = device(1, 80, false); d80.free_bytes = 80 * GiB;
        const AutoPlacement asym = choose_auto_placement({d80, d24}, flash_next);
        CHECK(asym.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(asym.gpus == std::vector<int>({0, 1}));  // d24 (idx 0) target, d80 (idx 1) expert

        // Asymmetric two discrete GPUs where both orders fit (40 GiB + 32 GiB):
        // prefers smaller discrete GPU for dense+KV and larger GPU for routed
        // experts because min per-GPU headroom is much healthier.
        GpuDeviceInfo d40 = device(0, 40, false); d40.free_bytes = 40 * GiB;
        GpuDeviceInfo d32 = device(1, 32, false); d32.free_bytes = 32 * GiB;
        AutoPlacementRequest mid = flash_next;
        mid.target_min_bytes = 6 * GiB;
        mid.expert_min_bytes = 28 * GiB;
        mid.model_bytes = 34 * GiB;
        mid.kv_bytes = 4 * GiB;
        const AutoPlacement prefer_balanced = choose_auto_placement({d40, d32}, mid);
        CHECK(prefer_balanced.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(prefer_balanced.gpus == std::vector<int>({1, 0}));

        // Equal discrete GPUs break ties in runtime order {0, 1}.
        GpuDeviceInfo eq0 = device(0, 48, false); eq0.free_bytes = 40 * GiB;
        GpuDeviceInfo eq1 = device(1, 48, false); eq1.free_bytes = 40 * GiB;
        const AutoPlacement eq = choose_auto_placement({eq0, eq1}, mid);
        CHECK(eq.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(eq.gpus == std::vector<int>({0, 1}));

        // Discrete+discrete beats discrete+integrated when both fit; when the
        // second discrete GPU cannot hold the experts, pairs the roomiest
        // discrete target with the integrated expert GPU.
        GpuDeviceInfo g0 = device(0, 32, false); g0.free_bytes = 31 * GiB;
        GpuDeviceInfo g1 = device(1, 1280, true); g1.free_bytes = 96 * GiB;
        GpuDeviceInfo g2 = device(2, 80, false); g2.free_bytes = 80 * GiB;
        const AutoPlacement dd = choose_auto_placement({g0, g1, g2}, flash_next);
        CHECK(dd.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(dd.gpus == std::vector<int>({0, 2}));
        g2.free_bytes = 64 * GiB;  // < 71.75 + 4: cannot be expert, becomes roomier target
        const AutoPlacement di_roomy = choose_auto_placement({g0, g1, g2}, flash_next);
        CHECK(di_roomy.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(di_roomy.gpus == std::vector<int>({2, 1}));
        g2.free_bytes = 16 * GiB;  // smaller than g0 (31 GiB): g0 wins as target
        const AutoPlacement di = choose_auto_placement({g0, g1, g2}, flash_next);
        CHECK(di.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(di.gpus == std::vector<int>({0, 1}));

        // Too large even for split: fails cleanly with an actionable reason.
        AutoPlacementRequest huge = flash_next;
        huge.target_min_bytes = 10 * GiB;
        huge.expert_min_bytes = 120 * GiB;
        huge.model_bytes = 130 * GiB;
        const AutoPlacement no_room = choose_auto_placement({g0, g1}, huge);
        CHECK(no_room.gpus.empty());
        CHECK(no_room.reason.find("expert-parallel") != std::string::npos);

        // Non-MoE architecture without multi-GPU split: fails cleanly.
        BackendArgs plain_args;
        CHECK(auto_multi_gpu_technique("qwen3", plain_args) == MultiGpuTechnique::None);
        CHECK(auto_multi_gpu_technique("bailingmoe3", plain_args) == MultiGpuTechnique::None);
        AutoPlacementRequest non_moe;
        non_moe.model_bytes = 100 * GiB;
        non_moe.technique = auto_multi_gpu_technique("qwen3", plain_args);
        const AutoPlacement rejected = choose_auto_placement({g0, g1}, non_moe);
        CHECK(rejected.gpus.empty());
        CHECK(rejected.reason.find("does not support multi-GPU auto split") != std::string::npos);

        // Explicit --expert-device suppresses auto multi-GPU synthesis.
        BackendArgs explicit_exp;
        DevicePlacement exp;
        exp.backend = compiled_placement_backend();
        exp.gpu = 1;
        explicit_exp.expert_device = exp;
        CHECK(auto_multi_gpu_technique("qwen4exp", explicit_exp) == MultiGpuTechnique::None);
        CHECK(auto_multi_gpu_technique("deepseek4", explicit_exp) == MultiGpuTechnique::None);
        CHECK(auto_multi_gpu_technique("inkling2_loop", explicit_exp) == MultiGpuTechnique::None);
    }

    void test_auto_placement_inkling2_replicates_experts() {
        BackendArgs args;
        CHECK(arch_multi_gpu_technique("inkling2_loop") == MultiGpuTechnique::ExpertParallel);
        CHECK(arch_multi_gpu_technique("inkling2") == MultiGpuTechnique::ExpertParallel);
        CHECK(auto_multi_gpu_technique("inkling2_loop", args) == MultiGpuTechnique::ExpertParallel);

        GpuDeviceInfo r9700 = device(0, 32, false); r9700.free_bytes = 31 * GiB;
        GpuDeviceInfo strix = device(1, 1280, true); strix.free_bytes = 96 * GiB;

        // Small model fitting R9700 alone stays on R9700.
        AutoPlacementRequest small;
        small.target_min_bytes = 16 * GiB;  // inkling2 keeps 100% of weights on target
        small.expert_min_bytes = 12 * GiB;  // routed experts replicated on expert_device
        small.model_bytes = 16 * GiB;
        small.kv_bytes = 4 * GiB;
        small.technique = MultiGpuTechnique::ExpertParallel;
        small.expert_kv_overflow = true;
        const AutoPlacement solo = choose_auto_placement({r9700, strix}, small);
        CHECK(solo.technique == MultiGpuTechnique::None);
        CHECK(solo.gpus == std::vector<int>({0}));

        // Weights fit R9700 (24 + 2.4 = 26.4 <= 31), but KV (12 GiB) does not
        // fit beside them -> splits via ExpertParallel (Split-KV + expert replica).
        AutoPlacementRequest split_kv = small;
        split_kv.target_min_bytes = 24 * GiB;
        split_kv.expert_min_bytes = 20 * GiB;
        split_kv.model_bytes = 24 * GiB;
        split_kv.kv_bytes = 12 * GiB;
        const AutoPlacement dual = choose_auto_placement({r9700, strix}, split_kv);
        CHECK(dual.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(dual.gpus == std::vector<int>({0, 1}));

        // Without Split-KV (2DSD concurrent serving), target must hold all KV too,
        // so R9700 cannot host 24 + 12 -> falls back to single Strix Halo {1}.
        AutoPlacementRequest no_split_kv = split_kv;
        no_split_kv.expert_kv_overflow = false;
        const AutoPlacement igpu_2dsd = choose_auto_placement({r9700, strix}, no_split_kv);
        CHECK(igpu_2dsd.technique == MultiGpuTechnique::None);
        CHECK(igpu_2dsd.gpus == std::vector<int>({1}));

        // Weights exceeding R9700 (35 GiB) cannot split on inkling2 because
        // target_device always keeps 100% of weights -> falls back to Strix {1}.
        AutoPlacementRequest too_big_for_r9700 = split_kv;
        too_big_for_r9700.target_min_bytes = 35 * GiB;
        too_big_for_r9700.expert_min_bytes = 30 * GiB;
        too_big_for_r9700.model_bytes = 35 * GiB;
        too_big_for_r9700.kv_bytes = 4 * GiB;
        const AutoPlacement igpu_big = choose_auto_placement({r9700, strix}, too_big_for_r9700);
        CHECK(igpu_big.technique == MultiGpuTechnique::None);
        CHECK(igpu_big.gpus == std::vector<int>({1}));
    }

    void test_auto_placement_deepseek41_streaming_and_default_profiles() {
        // DeepSeek V4.1 Flash: ~166 GiB GPU-resident (~10 GiB dense + ~156 GiB
        // routed experts; ~190 GiB Engram tables stay on host).
        AutoPlacementRequest ds41;
        ds41.target_min_bytes = 10 * GiB;
        ds41.expert_min_bytes = 0;  // flexible hot/cold expert split
        ds41.model_bytes = 166 * GiB;
        ds41.technique = arch_multi_gpu_technique("deepseek41");
        ds41.expert_can_stream = true;

        // 128 GB Lucebox (31.8 GiB R9700 + 96 GiB Strix Halo): combined 127.8 GiB
        // is smaller than 166 GiB resident, so ExpertParallel selects {0, 1} and
        // streams overflow experts from storage.
        GpuDeviceInfo r9700 = device(0, 32, false); r9700.free_bytes = 31 * GiB + 800 * (1ull << 20);
        GpuDeviceInfo strix = device(1, 1280, true); strix.free_bytes = 96 * GiB;
        const AutoPlacement box128 = choose_auto_placement({r9700, strix}, ds41);
        CHECK(box128.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(box128.gpus == std::vector<int>({0, 1}));
        CHECK(box128.fits);
        CHECK(box128.reason.find("streaming overflow experts") != std::string::npos);

        // 192 GB Gorgon Halo (176 GiB) + R9700 (31.8 GiB): fits 100% resident
        // without streaming.
        GpuDeviceInfo gorgon = device(1, 1280, true); gorgon.free_bytes = 176 * GiB;
        const AutoPlacement box192 = choose_auto_placement({r9700, gorgon}, ds41);
        CHECK(box192.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(box192.gpus == std::vector<int>({0, 1}));
        CHECK(box192.reason.find("streaming") == std::string::npos);

        // 192 GB Gorgon Halo with R9700 busy: falls back cleanly to single iGPU {1}.
        GpuDeviceInfo busy_r9700 = r9700; busy_r9700.busy = true;
        const AutoPlacement gorgon_solo = choose_auto_placement({busy_r9700, gorgon}, ds41);
        CHECK(gorgon_solo.technique == MultiGpuTechnique::None);
        CHECK(gorgon_solo.gpus == std::vector<int>({1}));
        CHECK(gorgon_solo.fits);

        // 128 GB Lucebox with R9700 busy: single 96 GiB Strix Halo cannot hold
        // 166 GiB resident -> fails cleanly rather than attempting a bad load.
        CHECK(choose_auto_placement({busy_r9700, strix}, ds41).gpus.empty());

        // Pair that fits 100% resident beats a streaming pair; among streaming
        // pairs, higher combined VRAM beats smaller discrete secondary.
        GpuDeviceInfo small_dgpu = device(2, 16, false); small_dgpu.free_bytes = 16 * GiB;
        const AutoPlacement prefer_more_vram = choose_auto_placement({r9700, strix, small_dgpu}, ds41);
        CHECK(prefer_more_vram.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(prefer_more_vram.gpus == std::vector<int>({0, 1}));

        // Two tiny GPUs that cannot even hold dense weights (10 + 2 = 12 > 8): rejected.
        GpuDeviceInfo d8a = device(0, 8, false); d8a.free_bytes = 8 * GiB;
        GpuDeviceInfo d8b = device(1, 8, false); d8b.free_bytes = 8 * GiB;
        CHECK(choose_auto_placement({d8a, d8b}, ds41).gpus.empty());

        // Default profiles that set --expert-device / --draft-device must yield
        // those topology flags when the caller passes --target-device auto.
        for (const auto & [card, prof] : std::vector<std::pair<const char *, const char *>>{
                 {"deepseek-v4.1-flash", "ds41-halo"},
                 {"deepseek-v4.1-flash", "ds41-r9700-gorgon"},
                 {"inkling-2-mini", "inkling2-r9700-strix"}}) {
            const LaunchProfile p = card_profile(card, prof);
            CHECK(profile_is_multi_gpu(p));
            const std::vector<std::string> with_auto =
                launch_profile_args(p, {"--target-device", "auto"}, {}, /*by_default=*/true);
            CHECK(!contains_flag(with_auto, "--target-device"));
            CHECK(!contains_flag(with_auto, "--expert-device"));
            CHECK(!contains_flag(with_auto, "--draft-device"));

            // An explicit --profile keeps its qualified --expert-device under
            // --target-device auto so the server rejects incompatible overrides
            // instead of silently downgrading to a single GPU.
            const std::vector<std::string> explicit_auto =
                launch_profile_args(p, {"--target-device", "auto"}, {}, /*by_default=*/false);
            CHECK(contains_flag(explicit_auto, "--expert-device"));
        }
        const std::vector<std::string> with_eq_auto = launch_profile_args(
            card_profile("deepseek-v4.1-flash", "ds41-r9700-gorgon"),
            {"--target-device=auto"}, {}, /*by_default=*/true);
        CHECK(!contains_flag(with_eq_auto, "--target-device"));
        CHECK(!contains_flag(with_eq_auto, "--expert-device"));
        CHECK(!contains_flag(with_eq_auto, "--draft-device"));

        // --target-device auto must retain ds41-halo's split-only flags so
        // ExpertParallel still receives placement/bias/protected-experts;
        // resolve_auto_target_device() rolls them back if auto picks 1 GPU.
        const LaunchProfile ds41_halo = card_profile("deepseek-v4.1-flash", "ds41-halo");
        const std::vector<std::string> ds41_auto =
            launch_profile_args(ds41_halo, {"--target-device", "auto"}, {}, /*by_default=*/true);
        CHECK(contains_flag(ds41_auto, "--peer-access"));
        CHECK(contains_flag(ds41_auto, "--ds4-expert-placement"));
        CHECK(contains_flag(ds41_auto, "--ds4-router-bias"));
        CHECK(contains_flag(ds41_auto, "--ds4-protected-experts"));
        CHECK(!launch_profile_drops_auto_split(ds41_halo, {"--target-device", "auto"}, true));

        // Pinning --target-device to a different GPU than the default profile's
        // target (e.g. hip:1 or auto:1 on a Lucebox) drops the auto-profile's
        // --expert-device and split-only flags (and signals env stripping) so
        // target and expert cannot collide, while resolved-equivalent targets
        // (hip:0, auto:0 on HIP), explicit --expert-device overrides, and
        // explicit --profile invocations keep their multi-GPU split.
        const LaunchProfile q4_split =
            card_profile("luceqwen4-winner-hf", "luceqwen4-35b-r9700-strix-concurrency");
        for (const char * other_dev : {"hip:1", "auto:1"}) {
            const std::vector<std::string> pinned =
                launch_profile_args(q4_split, {"--target-device", other_dev}, {}, /*by_default=*/true);
            CHECK(!contains_flag(pinned, "--target-device"));
            CHECK(!contains_flag(pinned, "--expert-device"));
            CHECK(launch_profile_drops_auto_split(q4_split, {"--target-device", other_dev}, true));
        }
        const std::vector<std::string> ds41_moved =
            launch_profile_args(ds41_halo, {"--target-device", "hip:1"}, {}, /*by_default=*/true);
        CHECK(!contains_flag(ds41_moved, "--expert-device"));
        CHECK(!contains_flag(ds41_moved, "--peer-access"));
        CHECK(!contains_flag(ds41_moved, "--ds4-expert-placement"));
        CHECK(!contains_flag(ds41_moved, "--ds4-router-bias"));
        CHECK(!contains_flag(ds41_moved, "--ds4-protected-experts"));
        CHECK(launch_profile_drops_auto_split(ds41_halo, {"--target-device", "hip:1"}, true));
        CHECK(!launch_profile_drops_auto_split(
            ds41_halo, {"--target-device", "hip:1", "--expert-device", "hip:0"}, true));
        const std::vector<std::string> same_target =
            launch_profile_args(q4_split, {"--target-device", "hip:0"}, {}, /*by_default=*/true);
        CHECK(!contains_flag(same_target, "--target-device"));
        CHECK(contains_flag(same_target, "--expert-device"));
        CHECK(!launch_profile_drops_auto_split(q4_split, {"--target-device", "hip:0"}, true));
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        const std::vector<std::string> equiv_target =
            launch_profile_args(ds41_halo, {"--target-device", "auto:0"}, {}, /*by_default=*/true);
        CHECK(!contains_flag(equiv_target, "--target-device"));
        CHECK(contains_flag(equiv_target, "--expert-device"));
        CHECK(contains_flag(equiv_target, "--ds4-expert-placement"));
        CHECK(!launch_profile_drops_auto_split(ds41_halo, {"--target-device", "auto:0"}, true));
#endif
        const std::vector<std::string> explicit_pin =
            launch_profile_args(q4_split, {"--target-device", "hip:1"}, {}, /*by_default=*/false);
        CHECK(contains_flag(explicit_pin, "--expert-device"));
        CHECK(!launch_profile_drops_auto_split(q4_split, {"--target-device", "hip:1"}, false));

        // Single-GPU profiles must not be classified as multi-GPU, and an
        // explicit single-GPU profile drops --draft-device under --target-device auto.
        CHECK(!profile_is_multi_gpu(card_profile("deepseek-v4.1-flash", "ds41-gorgon")));
        CHECK(!profile_is_multi_gpu(card_profile("qwen3.8-27b", "qwen38-r9700")));
        const std::vector<std::string> q38_auto = launch_profile_args(
            card_profile("qwen3.8-27b", "qwen38-r9700"),
            {"--target-device", "auto"}, {}, /*by_default=*/false);
        CHECK(!contains_flag(q38_auto, "--target-device"));
        CHECK(!contains_flag(q38_auto, "--draft-device"));

        // --expert-placement and --ds4-expert-placement overlap as aliases.
        CHECK(launch_flags_overlap("--ds4-expert-placement", "--expert-placement"));
        const std::vector<std::string> override_placement = launch_profile_args(
            card_profile("deepseek-v4.1-flash", "ds41-halo"),
            {"--expert-placement", "custom.json"});
        CHECK(!contains_flag(override_placement, "--ds4-expert-placement"));

        // DeepSeek streaming admission enforces mixed-codebook exclusion and
        // the streamed paged concurrency cap (8 slots).
        CHECK(deepseek4_can_stream_expert_parallel(/*paged=*/false, 1, /*unstreamable=*/false));
        CHECK(deepseek4_can_stream_expert_parallel(/*paged=*/true, 8, /*unstreamable=*/false));
        CHECK(!deepseek4_can_stream_expert_parallel(/*paged=*/true, 9, /*unstreamable=*/false));
        CHECK(!deepseek4_can_stream_expert_parallel(/*paged=*/false, 1, /*unstreamable=*/true));
    }

    void test_paged_expert_parallel_requires_supported_devices() {
        auto devices = r9700_strix(false, false);
        devices[0].arch = "gfx1201";
        devices[1].arch = "gfx1151";
        AutoPlacementRequest request;
        request.model_bytes = 91 * GiB;
        request.technique = MultiGpuTechnique::ExpertParallel;
        request.paged_expert_parallel = true;
        const AutoPlacement supported = choose_auto_placement(devices, request);
        if (compiled_placement_backend() == PlacementBackend::Hip) {
            CHECK(supported.technique == MultiGpuTechnique::ExpertParallel);
            CHECK(supported.gpus == std::vector<int>({0, 1}));
        } else {
            CHECK(supported.gpus == std::vector<int>({1}));
        }
        devices[0].arch = "gfx1100";
        const AutoPlacement unsupported = choose_auto_placement(devices, request);
        CHECK(unsupported.technique == MultiGpuTechnique::None);
        CHECK(unsupported.gpus == std::vector<int>({1}));
    }

    void test_draft_placement_precedence() {
        DevicePlacement target;
        target.backend = compiled_placement_backend();
        target.gpu = 1;
        DevicePlacement unplaced;  // auto:0, the parser default

        // Explicit auto:N names GPU N of the compiled backend.
        DevicePlacement explicit_auto;
        explicit_auto.gpu = 1;
        const DevicePlacement a = resolve_draft_placement(explicit_auto, true, target, false);
        CHECK(a.backend == compiled_placement_backend());
        CHECK(a.gpu == 1);

        // An explicit placement is kept even with an auto-placed target.
        DevicePlacement explicit_hip;
        explicit_hip.backend = compiled_placement_backend();
        explicit_hip.gpu = 0;
        const DevicePlacement b = resolve_draft_placement(explicit_hip, true, target, true);
        CHECK(b.gpu == 0);

        // Unplaced drafters stay on the auto backend so backend defaults
        // (LUCE_DS4_DRAFT_GPU/_BACKEND) still apply; with an auto target the
        // index follows the target.
        const DevicePlacement c = resolve_draft_placement(unplaced, false, target, true);
        CHECK(c.backend == PlacementBackend::Auto);
        CHECK(c.gpu == 1);
        const DevicePlacement d = resolve_draft_placement(unplaced, false, target, false);
        CHECK(d.backend == PlacementBackend::Auto);
        CHECK(d.gpu == 0);
    }

    void test_card_profiles_are_well_formed() {
        // Profile names and aliases are unique across the cards (--profile
        // finds one by either in any card), and the share/ files they name ship
        // with the server.
        std::set<std::string> names;
        for (const std::filesystem::path & path : model_card_files(LUCE_MODEL_CARDS_SOURCE_DIR)) {
            CardProfiles card;
            std::string error;
            CHECK(load_card_profiles(path, card, error));
            CHECK(error.empty());
            for (const LaunchProfile & profile : card.profiles) {
                CHECK(names.insert(profile.name).second);
                for (const std::string & alias : profile.aliases) CHECK(names.insert(alias).second);
                CHECK(!profile.summary.empty());
                CHECK(!profile.gpus.empty());
                std::set<std::string> env;
                for (const LaunchProfileEnv & entry : profile.env) {
                    CHECK(env.insert(entry.name).second);
                }
                for (const LaunchProfileFlag & flag : profile.flags) {
                    CHECK(flag.flag.rfind("--", 0) == 0);
                    if (flag.value.rfind("share/", 0) == 0) {
                        CHECK(std::filesystem::exists(
                            std::filesystem::path(LUCE_SERVER_SOURCE_DIR) / flag.value));
                    }
                }
            }
        }
        // ds41-halo's earlier name still selects it.
        const CardProfiles ds41 = card_profiles("deepseek-v4.1-flash");
        CHECK(ds41.find("ds41-lucebox") == ds41.find("ds41-halo"));
        CHECK(ds41.find("ds41-lucebox")->name == "ds41-halo");
        // luceds41-128g is the dedicated resident profile for GGML_TYPE_LUCE_LUTVQ:
        // it uses the packed 1214 hot-expert placement (primary + secondary only,
        // zero streamed experts) paired with the KL-calibrated 1214 router bias
        // and 75 protected 1214 massive experts pinned on R9700.
        const LaunchProfile * lutvq_prof = ds41.find("luceds41-128g");
        CHECK(lutvq_prof != nullptr);
        CHECK(profile_is_multi_gpu(*lutvq_prof));
        const std::vector<std::string> lutvq_args = launch_profile_args(*lutvq_prof, {}, {}, /*by_default=*/false);
        CHECK(contains_flag(lutvq_args, "--target-device"));
        CHECK(contains_flag(lutvq_args, "--expert-device"));
        CHECK(contains_flag(lutvq_args, "--peer-access"));
        CHECK(value_of(lutvq_args, "--ds4-expert-placement") == "share/deepseek41/placement_luceds41_128g.json");
        CHECK(value_of(lutvq_args, "--ds4-router-bias") == "share/deepseek41/router_bias_luceds41_128g_40x384_f32.bin");
        CHECK(value_of(lutvq_args, "--ds4-protected-experts") == "share/deepseek41/massive_experts_luceds41_128g.json");
        auto env_of = [](const LaunchProfile & prof, const std::string & name) -> std::string {
            for (const LaunchProfileEnv & entry : prof.env) {
                if (entry.name == name) return entry.value;
            }
            return {};
        };
        CHECK(env_of(*lutvq_prof, "LUCE_EXPERT_BUDGET_MB") == "12000");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_SPLIT_DEVICE_JOIN") == "1");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_GROUPED_HYBRID_PREFILL") == "2");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_PREFILL_PIPELINE") == "2");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_PREFILL_ARENA_CHUNK_MB") == "0");
        CHECK(env_of(*lutvq_prof, "LUCE_MOE_SIDE_COPY") == "1");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_SPEC_Q") == "5");
        CHECK(env_of(*lutvq_prof, "LUCE_MMVQ_MAX_NCOLS") == "8");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_TP_FUSED_CACHE_SLOTS") == "48");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_TP_CAPTURE_CACHE_SLOTS") == "48");
        CHECK(env_of(*lutvq_prof, "LUCE_DS4_VERIFY_FORCE_GRAPH_REPLAY") == "1");
        {
            const std::filesystem::path ds41_share =
                std::filesystem::path(LUCE_SERVER_SOURCE_DIR) / "share/deepseek41";
            const std::filesystem::path placement_path = ds41_share / "placement_luceds41_128g.json";
            std::ifstream placement_stream(placement_path);
            CHECK(placement_stream.good());
            const nlohmann::json placement_json = nlohmann::json::parse(placement_stream);
            CHECK(placement_json.contains("owners") && placement_json["owners"].is_array());
            const auto & owners = placement_json["owners"];
            CHECK(owners.size() == 40u * 384u);
            size_t n_primary = 0;
            size_t n_secondary = 0;
            size_t n_other = 0;
            std::vector<uint8_t> is_primary(40u * 384u, 0);
            if (owners.size() == 40u * 384u) {
                for (size_t layer = 0; layer < 40u; ++layer) {
                    size_t layer_primary = 0;
                    size_t layer_secondary = 0;
                    for (size_t exp = 0; exp < 384u; ++exp) {
                        const auto & entry = owners[layer * 384u + exp];
                        CHECK(entry.is_string());
                        if (!entry.is_string()) continue;
                        const std::string owner = entry.get<std::string>();
                        if (owner == "primary") {
                            ++n_primary;
                            ++layer_primary;
                            is_primary[layer * 384u + exp] = 1;
                        } else if (owner == "secondary") {
                            ++n_secondary;
                            ++layer_secondary;
                        } else {
                            ++n_other;
                        }
                    }
                    CHECK(layer_primary > 0);
                    CHECK(layer_secondary > 0);
                }
            }
            CHECK(n_primary == 1328u);
            CHECK(n_secondary == 14032u);
            CHECK(n_other == 0u);
            CHECK(n_primary + n_secondary == 40u * 384u);

            // Verify every protected 1214 massive expert matches backend parser rules
            // (exact integer layer key in [0, 40), integer expert id in [0, 384)),
            // is unique, and is pinned primary.
            std::ifstream prot_stream(ds41_share / "massive_experts_luceds41_128g.json");
            CHECK(prot_stream.good());
            const nlohmann::json prot_json = nlohmann::json::parse(prot_stream);
            CHECK(prot_json.is_object());
            CHECK(prot_json.size() == 40u);
            std::vector<uint8_t> is_protected(40u * 384u, 0);
            size_t n_protected = 0;
            if (prot_json.is_object()) {
                for (const auto & [layer_key, exp_ids] : prot_json.items()) {
                    int layer = -1;
                    const auto parsed = std::from_chars(
                        layer_key.data(), layer_key.data() + layer_key.size(), layer);
                    const bool layer_ok = parsed.ec == std::errc() &&
                                          parsed.ptr == layer_key.data() + layer_key.size() &&
                                          layer >= 0 && layer < 40;
                    CHECK(layer_ok);
                    CHECK(exp_ids.is_array());
                    if (!layer_ok || !exp_ids.is_array()) continue;
                    for (const auto & eid : exp_ids) {
                        const bool exp_int = eid.is_number_integer();
                        CHECK(exp_int);
                        if (!exp_int) continue;
                        const int exp = eid.get<int>();
                        const bool exp_ok = exp >= 0 && exp < 384;
                        CHECK(exp_ok);
                        if (!exp_ok) continue;
                        const size_t idx = static_cast<size_t>(layer) * 384u + static_cast<size_t>(exp);
                        CHECK(is_primary[idx] == 1u);
                        CHECK(is_protected[idx] == 0u);
                        is_protected[idx] = 1u;
                        ++n_protected;
                    }
                }
            }
            CHECK(n_protected == 75u);

            // Verify router_bias binary shape, finiteness, zero on primary, negative on secondary.
            std::ifstream bias_stream(ds41_share / "router_bias_luceds41_128g_40x384_f32.bin",
                                      std::ios::binary | std::ios::ate);
            CHECK(bias_stream.good());
            const bool bias_size_ok =
                bias_stream.good() &&
                bias_stream.tellg() == static_cast<std::streampos>(40u * 384u * sizeof(float));
            CHECK(bias_size_ok);
            if (bias_size_ok) {
                std::vector<float> bias(40u * 384u, 0.0f);
                bias_stream.seekg(0);
                bias_stream.read(reinterpret_cast<char *>(bias.data()),
                                 static_cast<std::streamsize>(bias.size() * sizeof(float)));
                CHECK(bias_stream.good());
                if (bias_stream.good()) {
                    for (size_t i = 0; i < bias.size(); ++i) {
                        CHECK(std::isfinite(bias[i]));
                        if (is_primary[i]) {
                            CHECK(bias[i] == 0.0f);
                        } else {
                            CHECK(bias[i] < 0.0f);
                        }
                    }
                }
            }
        }
        // A card that is missing has no profiles; one that cannot be read is an error.
        CardProfiles none;
        std::string error;
        CHECK(load_card_profiles(std::filesystem::path(LUCE_MODEL_CARDS_SOURCE_DIR) / "missing.json",
                                 none, error));
        CHECK(none.profiles.empty() && error.empty());
        CHECK(!load_card_profiles(LUCE_MODEL_CARDS_SOURCE_DIR, none, error));
        CHECK(!error.empty());
        CHECK(card_profiles("qwen3.8-27b").default_profiles == std::vector<std::string>({"qwen38-r9700"}));
        // The 192 GB layouts first: the 128 GB Lucebox has the same GPUs, less memory.
        CHECK(card_profiles("deepseek-v4.1-flash").default_profiles ==
              std::vector<std::string>({"ds41-r9700-gorgon", "ds41-gorgon", "ds41-halo"}));
        // The others are picked with --profile only.
        CHECK(card_profiles("deepseek-v4-flash-0731-rocmfpx").default_profiles.empty());
        CHECK(card_profiles("qwen3.8-flash-next").default_profiles.empty());
    }

    void test_card_profiles_reject_malformed_entries() {
        const char * bad[] = {
            R"({"profiles": []})",
            R"({"profiles": {"none": {}}})",
            R"({"profiles": {"p": {"flags": {"max-ctx": "1"}}}})",
            R"({"profiles": {"p": {"flags": {"--no-paged-attention": true}}}})",
            R"({"profiles": {"p": {"flags": {"--paged-attention": false}}}})",
            R"({"profiles": {"p": {"flags": {"--max-ctx": 4096}}}})",
            R"({"profiles": {"p": {"flags": {"--profile": "q"}}}})",
            R"({"profiles": {"p": {"env": {"LUCE_X": 1}}}})",
            R"({"profiles": {"p": {"gpus": ["1201"]}}})",
            R"({"profiles": {"p": {"typo": "x"}}})",
            R"({"profiles": {"p": {"aliases": "q"}}})",
            R"({"profiles": {"p": {"aliases": ["none"]}}})",
            R"({"profiles": {"p": {"aliases": [""]}}})",
            R"({"profiles": {"p": {"aliases": ["p"]}}})",
            R"({"profiles": {"p": {"aliases": ["q"]}, "q": {}}})",
            R"({"profiles": {"p": {}, "q": {"aliases": ["p"]}}})",
            R"({"profiles": {"p": {}}, "default_profile": "q"})",
            R"({"profiles": {"p": {}}, "default_profile": "p"})",  // a default names its GPUs
            R"({"profiles": {"p": {"gpus": ["gfx1201"]}}, "default_profile": []})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"]}}, "default_profile": ["p", "p"]})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"]}}, "default_profile": ["p", "q"]})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"]}}, "default_profile": 1})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"], "min_gpu_memory_gib": 32}}})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"], "min_gpu_memory_gib": [-1]}}})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"], "min_gpu_memory_gib": [31.5]}}})",
            R"({"profiles": {"p": {"gpus": ["gfx1201"], "min_gpu_memory_gib": [0, 32]}}})",
            R"({"profiles": {"p": {"gpus": ["gfx1201", "gfx1151"], "min_gpu_memory_gib": [32]}}})",
            "{",
        };
        for (const char * text : bad) {
            CardProfiles card;
            std::string error;
            CHECK(!parse_card_profiles(text, card, error));
            CHECK(!error.empty());
        }
        CardProfiles card;
        std::string error;
        CHECK(parse_card_profiles(R"({"name": "no profiles"})", card, error));
        CHECK(card.profiles.empty() && card.default_profiles.empty());
        // Flags keep the card's order; true marks a flag without a value.
        CHECK(parse_card_profiles(
            R"({"profiles": {"p": {"gpus": ["gfx1201"], "flags": {"--z": "1", "--a": true}}},)"
            R"( "default_profile": "p"})", card, error));
        CHECK(card.default_profiles == std::vector<std::string>({"p"}));
        CHECK(launch_profile_args(*card.find("p"), {}) ==
              std::vector<std::string>({"--z", "1", "--a"}));
        // Several defaults keep their order; an alias names its profile.
        CHECK(parse_card_profiles(
            R"({"profiles": {"p": {"gpus": ["gfx1201"], "aliases": ["old"]},)"
            R"( "q": {"gpus": ["gfx1151"], "min_gpu_memory_gib": [160]}},)"
            R"( "default_profile": ["q", "old"]})", card, error));
        CHECK(card.default_profiles == std::vector<std::string>({"q", "p"}));
        CHECK(card.find("q")->min_gpu_memory_gib == std::vector<uint64_t>({160}));
    }

    void test_default_profile_needs_its_gpus_first() {
        const LaunchProfile qwen = card_profile("qwen3.8-27b", "qwen38-r9700");
        const LaunchProfile ds41 = card_profile("deepseek-v4.1-flash", "ds41-halo");
        // GPUs as KFD reports them: the R9700's VRAM, and the iGPU's GTT.
        const VisibleGpu r9700{"gfx1201", 32ull << 30}, strix{"gfx1151", 96ull << 30},
            gorgon{"gfx1151", 176ull << 30}, gorgon_default_gtt{"gfx1151", 94ull << 30};
        // The Lucebox: R9700 as hip:0, Strix Halo as hip:1.
        CHECK(profile_gpus_match(qwen, {r9700, strix}));
        CHECK(profile_gpus_match(ds41, {r9700, strix}));
        // The R9700 alone (ROCR_VISIBLE_DEVICES=0) runs Qwen but not V4.1's split.
        CHECK(profile_gpus_match(qwen, {r9700}));
        CHECK(!profile_gpus_match(ds41, {r9700}));
        // Strix Halo first, or another GPU: neither.
        CHECK(!profile_gpus_match(qwen, {strix, r9700}));
        CHECK(!profile_gpus_match(ds41, {strix, r9700}));
        CHECK(!profile_gpus_match(qwen, {}));
        LaunchProfile anywhere = qwen;
        anywhere.gpus.clear();
        CHECK(!profile_gpus_match(anywhere, {r9700}));

        // The DeepSeek V4.1 card tells its boxes apart by the iGPU's memory.
        const CardProfiles card = card_profiles("deepseek-v4.1-flash");
        auto applied = [&](const std::vector<VisibleGpu> & visible) {
            const LaunchProfile * profile = default_profile_for(card, visible);
            return profile ? profile->name : std::string("none");
        };
        CHECK(applied({r9700, strix}) == "ds41-halo");
        CHECK(applied({r9700, gorgon}) == "ds41-r9700-gorgon");
        CHECK(applied({gorgon}) == "ds41-gorgon");
        CHECK(applied({gorgon, r9700}) == "ds41-gorgon");
        // A 192 GB board whose GTT limit was not raised gets the 128 GB layout.
        CHECK(applied({r9700, gorgon_default_gtt}) == "ds41-halo");
        CHECK(applied({gorgon_default_gtt}) == "none");
        CHECK(applied({strix}) == "none");
        CHECK(applied({r9700}) == "none");
        // The minimum is inclusive.
        CHECK(applied({{"gfx1151", 160ull << 30}}) == "ds41-gorgon");
        CHECK(applied({{"gfx1151", (160ull << 30) - 1}}) == "none");
        CHECK(profile_gpus_text(*card.find("ds41-r9700-gorgon")) == "gfx1201,gfx1151 160+ GiB");
        CHECK(visible_gpus_text({r9700, strix}) == "gfx1201 32 GiB,gfx1151 96 GiB");
    }

    void test_cluster_env_is_well_formed() {
        // Cluster-mode defaults are switches an operator can turn off with 0,
        // so every one has a name, a non-empty value and appears once.
        std::set<std::string> names;
        for (const LaunchProfileEnv & entry : cluster_launch_env()) {
            CHECK(!entry.name.empty());
            CHECK(!entry.value.empty());
            CHECK(names.insert(entry.name).second);
        }
        CHECK(names.count("LUCE_CLUSTER_FAST_REDUCE") == 1);
        CHECK(names.count("LUCE_CLUSTER_ATTENTION_PARALLEL") == 1);
    }

    void test_profile_flags_yield_to_explicit_flags() {
        const LaunchProfile profile = card_profile("deepseek-v4-flash-0731-rocmfpx", "ds4-r9700-strix");

        const std::vector<std::string> all = launch_profile_args(profile, {});
        CHECK(contains_flag(all, "--expert-device"));
        CHECK(contains_flag(all, "--target-device"));

        const std::vector<std::string> explicit_args = {
            "--max-ctx", "65536", "--target-devices", "hip:0,hip:1"};
        const std::vector<std::string> merged =
            launch_profile_args(profile, explicit_args);
        CHECK(!contains_flag(merged, "--max-ctx"));
        // --target-devices and --target-device select the same setting.
        CHECK(!contains_flag(merged, "--target-device"));
        CHECK(contains_flag(merged, "--chunk"));
        CHECK(!contains_flag(merged, "65536"));

        LaunchProfile with_effort;
        with_effort.flags = {{"--reasoning-effort", "xhigh"}, {"--chunk", "512"}};
        const std::vector<std::string> eq_override =
            launch_profile_args(with_effort, {"--reasoning-effort=low"});
        CHECK(!contains_flag(eq_override, "--reasoning-effort"));
        CHECK(value_of(eq_override, "--chunk") == "512");

        const std::vector<std::string> eq_target =
            launch_profile_args(profile, {"--target-devices=hip:0,hip:1"});
        CHECK(!contains_flag(eq_target, "--target-device"));
    }

    void test_no_flag_leaves_a_profile_flag_out() {
        CHECK(dropped_profile_flag("--no-peer-access") == "--peer-access");
        CHECK(dropped_profile_flag("--no-") == "");
        CHECK(dropped_profile_flag("--peer-access") == "");
        const LaunchProfile ds41 = card_profile("deepseek-v4.1-flash", "ds41-halo");
        const std::vector<std::string> args =
            launch_profile_args(ds41, {}, {"--peer-access", "--ds4-router-bias"});
        CHECK(!contains_flag(args, "--peer-access"));
        CHECK(!contains_flag(args, "--ds4-router-bias"));
        CHECK(value_of(args, "--max-ctx") == "204800");
        CHECK(value_of(args, "--ds4-expert-placement") == "share/deepseek41/placement_lucebox.json");
        const CardProfiles card = card_profiles("deepseek-v4.1-flash");
        CHECK(card.sets("--peer-access"));
        CHECK(!card.sets("--kv-cache"));  // --no-kv-cache stays the parser's
        // --no-target-devices leaves out a profile's --target-device, as an
        // explicit --target-devices replaces it.
        CHECK(card.sets("--target-devices"));
        CHECK(!contains_flag(launch_profile_args(ds41, {}, {"--target-devices"}), "--target-device"));
    }

    void test_qwen38_profile_is_the_lucebox_launch() {
        // Lucebox Manage's launch (run-qwen38-server.sh) at its 204,800-token
        // context, one request at a time, so --pflash on runs on it as is;
        // batching is the caller's (--paged-attention --max-concurrency N).
        const LaunchProfile profile = card_profile("qwen3.8-27b", "qwen38-r9700");
        CHECK(profile.gpus == std::vector<std::string>({"gfx1201"}));
        CHECK(profile.env.empty());
        const std::vector<std::string> args = launch_profile_args(profile, {"--draft", "drafter.gguf"});
        CHECK(value_of(args, "--target-device") == "hip:0");
        CHECK(value_of(args, "--draft-device") == "hip:0");
        CHECK(value_of(args, "--draft-block-size") == "16");
        CHECK(!contains_flag(args, "--paged-attention"));
        CHECK(!contains_flag(args, "--max-concurrency"));
        CHECK(!contains_flag(args, "--kv-pool-tokens"));
        CHECK(value_of(args, "--max-ctx") == "204800");
        CHECK(value_of(args, "--cache-type-k") == "q8_0");
        CHECK(value_of(args, "--cache-type-v") == "q8_0");
    }

    void test_profile_sets_the_draft_block_size_only_for_a_local_drafter() {
        // The engine refuses --draft-block-size without a drafter loaded in
        // process, so the default profile must not add it to a model launched
        // without one. --draft-device stays: PFlash places its drafter with it.
        const LaunchProfile profile = card_profile("qwen3.8-27b", "qwen38-r9700");
        const std::vector<std::string> alone = launch_profile_args(profile, {});
        CHECK(!contains_flag(alone, "--draft-block-size"));
        CHECK(value_of(alone, "--draft-device") == "hip:0");
        CHECK(value_of(alone, "--max-ctx") == "204800");
        const std::vector<std::string> remote = launch_profile_args(
            profile, {"--draft", "drafter.gguf", "--draft-ipc-bin", "daemon"});
        CHECK(!contains_flag(remote, "--draft-block-size"));
    }

    void test_qwen38_halo_profile_runs_on_the_lucebox_igpu() {
        // Picked with --profile only: the R9700 stays free for another model.
        const LaunchProfile profile = card_profile("qwen3.8-27b", "qwen38-halo");
        CHECK(profile.gpus == std::vector<std::string>({"gfx1201", "gfx1151"}));
        const std::vector<std::string> args = launch_profile_args(profile, {"--draft", "drafter.gguf"});
        CHECK(value_of(args, "--target-device") == "hip:1");
        CHECK(value_of(args, "--draft-device") == "hip:1");
        CHECK(value_of(args, "--draft-block-size") == "16");
        CHECK(value_of(args, "--max-ctx") == "204800");
        CHECK(value_of(args, "--cache-type-k") == "q8_0");
        CHECK(!contains_flag(args, "--paged-attention"));
    }

    void test_profile_replaces_documented_recipe() {
        // The qualified R9700 + Strix recipe in docs/DS4.md, minus the variables
        // that --expert-device and --draft now express as flags.
        const LaunchProfile profile = card_profile("deepseek-v4-flash-0731-rocmfpx", "ds4-r9700-strix");
        for (const LaunchProfileEnv & entry : profile.env) {
            CHECK(entry.name != "LUCE_DS4_MOE_TP");
            CHECK(entry.name != "LUCE_DS4_MOE_TP_INPROC");
            CHECK(entry.name != "LUCE_DS4_MOE_TP_GPU");
            CHECK(entry.name != "LUCE_DS4_SPEC");
            CHECK(entry.name != "LUCE_DS4_DRAFT");
        }
    }

    void test_ds41_profile_is_the_lucebox_recipe() {
        // The DS41.md recommended launch: three expert owners through flags,
        // the shipped Lucebox files, no environment spelling of the owners.
        const LaunchProfile profile = card_profile("deepseek-v4.1-flash", "ds41-halo");
        CHECK(profile.gpus == std::vector<std::string>({"gfx1201", "gfx1151"}));
        const std::vector<std::string> args = launch_profile_args(profile, {});
        CHECK(contains_flag(args, "--peer-access"));
        // The measured recipe (DS41.md): these values move the numbers.
        CHECK(value_of(args, "--max-ctx") == "204800");
        CHECK(value_of(args, "--chunk") == "4096");
        CHECK(value_of(args, "--ds4-prefill") == "dense");
        CHECK(value_of(args, "--expert-device") == "hip:1");
        CHECK(value_of(args, "--ds4-expert-placement") == "share/deepseek41/placement_lucebox.json");
        CHECK(value_of(args, "--ds4-router-bias") == "share/deepseek41/router_bias_lucebox_40x384_f32.bin");
        CHECK(value_of(args, "--ds4-protected-experts") == "share/deepseek41/massive_experts.json");
        CHECK(env_of(profile, "LUCE_EXPERT_BUDGET_MB") == "10500");
        CHECK(env_of(profile, "GPU_MAX_HW_QUEUES") == "8");
        // ds41-r9700-gorgon's decode switches without grouped MUL_MAT_ID (it changes
        // the greedy text on this layout, for no speed), and twelve of its prefill
        // switches.
        for (const char * name : {"LUCE_DS4_FUSE_ROUTER", "LUCE_DS4_FUSE_COLLAPSE", "LUCE_DS4_LANE_BATCH",
                                  "LUCE_DS4_SCHED_DEDICATED_COPIES", "LUCE_DS4_HC_BOUNDARY_SPLIT",
                                  "GGML_CUDA_PEER_COPY_KERNEL", "LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH",
                                  "LUCE_DS4_GPU_ARGMAX_VERIFY", "LUCE_DS4_DRAFT_CONTEXT_KV_CACHE",
                                  "LUCE_ROCMFP2_WMMA_PREFILL", "GGML_CUDA_MLA_STREAM_WMMA", "GGML_CUDA_MLA_DENSE_WMMA",
                                  "GGML_CUDA_MLA_DENSE_HIGH_RATIO", "LUCE_DS4_PREFILL_F16_KV_ALL", "LUCE_DS4_DEVICE_TOPK",
                                  "LUCE_DS41_DECODER_BOUNDED_REPLAY", "LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL",
                                  "LUCE_DS4_ENGRAM_DEVICE", "LUCE_DS4_GROUPED_HYBRID_PREFILL"}) {
            CHECK(env_of(profile, name) == "1");
        }
        CHECK(env_of(profile, "GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS") == "2");
        CHECK(env_of(profile, "LUCE_DS4_LONG_CONTEXT_CHUNK") == "4096");
        CHECK(env_of(profile, "LUCE_MMID_GROUPED").empty());
        // Joining both owners on the device garbles the output on this layout.
        CHECK(env_of(profile, "LUCE_DS4_SPLIT_DEVICE_JOIN").empty());
        // Measured slower here: the grouped prefill's gain goes.
        CHECK(env_of(profile, "LUCE_DS4_PREFILL_PIPELINE").empty());
        CHECK(env_of(profile, "LUCE_DS4_PREFILL_ARENA_CHUNK_MB").empty());
        CHECK(env_of(profile, "LUCE_MOE_SIDE_COPY").empty());
        for (const LaunchProfileEnv & entry : profile.env) {
            CHECK(entry.name != "LUCE_DS4_MOE_TP");
            CHECK(entry.name != "LUCE_DS4_MOE_TP_INPROC");
            CHECK(entry.name != "LUCE_DS4_SPEC");
            CHECK(entry.name != "LUCE_DS4_DRAFT");
        }
    }

    void test_ds41_r9700_gorgon_profile_is_the_measured_recipe() {
        // Every expert resident (no SSD tier): the placement and router bias
        // come from the command line, the drafter shares the R9700.
        const LaunchProfile profile = card_profile("deepseek-v4.1-flash", "ds41-r9700-gorgon");
        const std::vector<std::string> args = launch_profile_args(profile, {});
        CHECK(value_of(args, "--target-device") == "hip:0");
        CHECK(value_of(args, "--expert-device") == "hip:1");
        CHECK(value_of(args, "--draft-device") == "hip:0");
        CHECK(value_of(args, "--ds4-prefill") == "dense");
        CHECK(value_of(args, "--max-ctx") == "262144");
        CHECK(!contains_flag(args, "--ds4-expert-placement"));
        CHECK(!contains_flag(args, "--ds4-router-bias"));
        CHECK(env_of(profile, "LUCE_EXPERT_BUDGET_MB") == "12000");
        CHECK(env_of(profile, "LUCE_DS41_DECODER_BOUNDED_REPLAY") == "1");
        CHECK(env_of(profile, "LUCE_DS4_PREFILL_PIPELINE") == "2");
        // The drafter swap stays opt-in: cache hits must match a full prefill.
        CHECK(env_of(profile, "LUCE_DS4_DRAFT_SWAP").empty());
        CHECK(env_of(profile, "GGML_CUDA_MLA_SPLIT_KV_COUNT") == "8");
        // The decode switches from the two-box serving profile (byte-identical here, DS41.md).
        for (const char * name : {"LUCE_DS4_LANE_BATCH", "LUCE_DS4_SCHED_DEDICATED_COPIES", "LUCE_DS4_HC_BOUNDARY_SPLIT",
                                  "GGML_CUDA_PEER_COPY_KERNEL", "LUCE_MMID_GROUPED", "LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH",
                                  "LUCE_DS4_GPU_ARGMAX_VERIFY", "LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "HSA_FORCE_FINE_GRAIN_PCIE"}) {
            CHECK(env_of(profile, name) == "1");
        }
        CHECK(env_of(profile, "LUCE_MMID_GROUPED_TYPES") == "79");
        // Measured neutral on this layout: they stay off.
        CHECK(env_of(profile, "LUCE_MOE_Q8_HANDOFF").empty());
        CHECK(env_of(profile, "LUCE_DS4_ENGRAM_PRECOMPUTE").empty());
        // A flag given on the command line replaces the profile's value.
        const std::vector<std::string> merged = launch_profile_args(profile, {"--draft-device", "hip:1"});
        CHECK(!contains_flag(merged, "--draft-device"));
    }

    void test_ds41_gorgon_profile_keeps_the_model_resident() {
        // One gfx1151 holds the whole model: no second owner, and nothing that
        // acts on the hybrid tier, which the engine refuses for a resident model.
        const LaunchProfile profile = card_profile("deepseek-v4.1-flash", "ds41-gorgon");
        const std::vector<std::string> args = launch_profile_args(profile, {});
        CHECK(profile.gpus == std::vector<std::string>({"gfx1151"}));
        CHECK(profile.min_gpu_memory_gib == std::vector<uint64_t>({160}));
        CHECK(value_of(args, "--target-device") == "hip:0");
        CHECK(value_of(args, "--ds4-prefill") == "dense");
        CHECK(value_of(args, "--max-ctx") == "131072");
        for (const char * flag : {"--expert-device", "--draft-device", "--peer-access",
                                  "--ds4-protected-experts", "--ds4-expert-placement",
                                  "--ds4-router-bias"}) {
            CHECK(!contains_flag(args, flag));
        }
        CHECK(env_of(profile, "LUCE_EXPERT_BUDGET_MB").empty());
        CHECK(env_of(profile, "LUCE_ROCMFP2_WMMA_PREFILL") == "1");
    }

    void test_qwen_next_split_profile_fits_its_context() {
        // The split fits the context to the R9700; a number on the command line still wins.
        const LaunchProfile profile = card_profile("qwen3.8-flash-next", "qwen-next-r9700-strix");
        const std::vector<std::string> args = launch_profile_args(profile, {});
        CHECK(value_of(args, "--max-ctx") == "auto");
        CHECK(!contains_flag(launch_profile_args(profile, {"--max-ctx", "65536"}), "--max-ctx"));
    }

    void test_pflash_curve_arg_accepts_quoted_and_split_points() {
        // One quoted argument and separate arguments give the same curve.
        std::vector<std::pair<int, float>> quoted;
        std::string error;
        CHECK(parse_pflash_curve_arg("8192:0.450 16384:0.350 32768:0.270 65536:0.260 120000:0.240", quoted, error));
        CHECK(quoted == pflash_release_curve());
        CHECK(kPFlashReleaseThreshold == 8192);  // the release default server/README.md documents

        std::vector<std::pair<int, float>> split;
        for (const char * arg : {"8192:0.450", "16384:0.350", "32768:0.270", "65536:0.260", "120000:0.240"}) {
            CHECK(parse_pflash_curve_arg(arg, split, error));
        }
        CHECK(split == quoted);

        std::vector<std::pair<int, float>> commas;
        CHECK(parse_pflash_curve_arg("16384:0.315,32768:0.270", commas, error));
        CHECK(commas.size() == 2 && commas[1].first == 32768);
    }

    void test_pflash_curve_arg_rejects_bad_points() {
        for (const char * bad : {"16384", "16384:", ":0.3", "0:0.3", "-5:0.3", "16384:0", "16384:1.5",
                                 "16384:0.3x", "16k:0.3", "16384:0.3:1", "99999999999:0.3"}) {
            std::vector<std::pair<int, float>> curve;
            std::string error;
            CHECK(!parse_pflash_curve_arg(bad, curve, error));
            CHECK(!error.empty());
        }
    }

    void test_pflash_requires_all_four_components() {
        using EnvGuard = luce_test::ScopedEnvVar;
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "luce_pflash_all4_test";
        std::error_code ec;
        fs::remove_all(dir, ec);
        CHECK(fs::create_directories(dir, ec));
        const fs::path head = dir / "seg-scoring-head.gguf";
        const fs::path seg  = dir / "segment-probe.gguf";
        const fs::path req  = dir / "request-probe.gguf";
        const fs::path rr   = dir / "seg-reranker.gguf";
        for (const auto & p : {head, seg, req, rr}) {
            std::ofstream f(p);
            f << "stub";
        }
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", nullptr);
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", nullptr);
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", nullptr);
            CHECK(!pflash_resolve_components().complete());
            CHECK(pflash_resolve_components().missing().size() == 4);
            CHECK(pflash_release_env().empty());
        }
        // All four sibling files present beside PFLASH_SCORING_HEAD_GGUF -> complete & auto-discovered.
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", nullptr);
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", nullptr);
            const auto comps = pflash_resolve_components();
            CHECK(comps.complete());
            CHECK(comps.segment_probe == seg.string());
            CHECK(comps.request_probe == req.string());
            CHECK(comps.seg_reranker == rr.string());
            CHECK(!pflash_release_env().empty());
        }
        // Removing any single sibling component prevents PFlash selection.
        for (const auto & drop : {seg, req, rr}) {
            fs::remove(drop, ec);
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", nullptr);
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", nullptr);
            const auto comps = pflash_resolve_components();
            CHECK(!comps.complete());
            CHECK(comps.missing().size() == 1);
            CHECK(pflash_release_env().empty());
            std::ofstream f(drop);
            f << "stub";
        }
        // Explicitly disabling reranker also refuses selection.
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", seg.string().c_str());
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", req.string().c_str());
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", "off");
            CHECK(!pflash_resolve_components().complete());
            CHECK(pflash_release_env().empty());
        }
        // A named file that does not open is missing, and the summary names it.
        {
            const std::string typo = (dir / "typo-reranker.gguf").string();
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", nullptr);
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", typo.c_str());
            const auto comps = pflash_resolve_components();
            CHECK(!comps.complete());
            CHECK(comps.missing_summary().find("does not open: " + typo) != std::string::npos);
            CHECK(pflash_release_env().empty());
        }
        // So is a head that does not open, though its siblings exist.
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", (dir / "seg-scoring-head-v2.gguf").string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", seg.string().c_str());
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", req.string().c_str());
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", rr.string().c_str());
            CHECK(!pflash_resolve_components().complete());
        }
        // An empty probe variable turns the probe off; the sibling beside the head does not stand in.
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", "");
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", nullptr);
            const auto comps = pflash_resolve_components();
            CHECK(!comps.complete());
            CHECK(comps.missing().size() == 1);
        }
        // A directory path is not a regular file and must not pass the startup gate.
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", nullptr);
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", dir.string().c_str());
            const auto comps = pflash_resolve_components();
            CHECK(!comps.complete());
            CHECK(comps.missing_summary().find("does not open: " + dir.string()) != std::string::npos);
            CHECK(pflash_release_env().empty());
        }
        // When all four assets are present, pflash_release_env() publishes only the three sibling asset paths.
        {
            EnvGuard g1("PFLASH_SCORING_HEAD_GGUF", head.string().c_str());
            EnvGuard g2("PFLASH_SEGMENT_PROBE_GGUF", nullptr);
            EnvGuard g3("PFLASH_REQUEST_PROBE_GGUF", nullptr);
            EnvGuard g4("PFLASH_SEG_RERANKER_GGUF", nullptr);
            const auto env = pflash_release_env();
            CHECK(env.size() == 3);
            const auto has_name = [&](const char * name) {
                return std::any_of(env.begin(), env.end(),
                                   [&](const LaunchProfileEnv & e) { return e.name == name; });
            };
            CHECK(has_name("PFLASH_SEGMENT_PROBE_GGUF"));
            CHECK(has_name("PFLASH_REQUEST_PROBE_GGUF"));
            CHECK(has_name("PFLASH_SEG_RERANKER_GGUF"));
            // Carrying the pre-resolved PFlashComponents into pflash_release_env(comps) avoids a
            // second filesystem scan (TOCTOU) even if a sibling disappears afterward.
            const auto snapshot = pflash_resolve_components();
            CHECK(snapshot.complete());
            fs::remove(rr, ec);
            const auto from_snapshot = pflash_release_env(snapshot);
            CHECK(from_snapshot.size() == 3);
            CHECK(from_snapshot[2].name == "PFLASH_SEG_RERANKER_GGUF");
            CHECK(from_snapshot[2].value == rr.string());
        }
        fs::remove_all(dir, ec);
    }

    void test_kvflash_recall_defaults_need_a_qwen35_target() {
        // On another architecture nothing is installed (the caller only asks when --kvflash was given).
        CHECK(kvflash_recall_env("deepseek41").empty());
        CHECK(kvflash_recall_env("qwen35moe").empty());
        CHECK(kvflash_recall_env("").empty());
    }

    void test_kvflash_recall_defaults_are_the_shipped_profile() {
        const std::vector<std::pair<std::string, std::string>> expected = {
            {"LUCE_KVFLASH_PREFILL_RESELECT", "5"},
            {"LUCE_KVFLASH_RECALL_BLOCKS", "6"},
            {"LUCE_KVFLASH_SELECT_UNIT", "2"},
            {"LUCE_KVFLASH_PREAMBLE_ROWS", "2048"},
            {"LUCE_KVFLASH_THINK_REWIND", "64"},
        };
        const std::vector<LaunchProfileEnv> env = kvflash_recall_env("qwen35");
        CHECK(env.size() == expected.size());
        std::set<std::string> names;
        for (const LaunchProfileEnv & entry : env) {
            CHECK(names.insert(entry.name).second);
            const auto hit = std::find_if(expected.begin(), expected.end(),
                [&](const auto & e) { return e.first == entry.name; });
            CHECK(hit != expected.end());
            if (hit != expected.end()) CHECK(hit->second == entry.value);
        }
    }

    void test_pflash_uses_resident_reserve_matches_backends() {
        CHECK(pflash_uses_resident_reserve("qwen4exp", false, false, 1));
        CHECK(!pflash_uses_resident_reserve("qwen4exp", false, false, 2));
        CHECK(pflash_uses_resident_reserve("nemochonk", false, false, 1));
        CHECK(pflash_uses_resident_reserve("nemochonk", false, false, 4));
        CHECK(!pflash_uses_resident_reserve("inkling2", false, false, 1));
        CHECK(pflash_uses_resident_reserve("inkling2", true, false, 1));
        CHECK(pflash_uses_resident_reserve("inkling2", false, true, 1));
        CHECK(!pflash_uses_resident_reserve("inkling2", true, true, 2));
        CHECK(!pflash_uses_resident_reserve("qwen35", false, false, 1));
        CHECK(pflash_uses_resident_reserve("qwen35", false, false, 2));
        CHECK(!pflash_uses_resident_reserve("muse_glimmer", false, false, 1));
        CHECK(pflash_uses_resident_reserve("muse_glimmer", false, false, 4));
        CHECK(!pflash_uses_resident_reserve("deepseek4", false, false, 4));
    }

    void test_auto_placement_accounts_for_resident_pflash_reserve() {
        // R9700 (31.8 GiB free) + Strix Halo (96 GiB free) with Qwen4-35B-A3B
        // (~22.7 GiB GPU-resident + 1.4 GiB KV) and a 16.1 GiB resident PFlash
        // reserve (1.41 GiB drafter + 262144 * 56 KiB scoring workspace).
        GpuDeviceInfo r9700 = device(0, 32, false);
        r9700.free_bytes = 31 * GiB + 800 * (1ull << 20);
        GpuDeviceInfo strix = device(1, 1280, true);
        strix.free_bytes = 96 * GiB;
        const std::vector<GpuDeviceInfo> pair = {r9700, strix};

        AutoPlacementRequest req;
        req.target_min_bytes = 4 * GiB;
        req.expert_min_bytes = 18 * GiB + 700 * (1ull << 20);
        req.model_bytes = 22 * GiB + 700 * (1ull << 20);
        req.kv_bytes = 1 * GiB + 400 * (1ull << 20);
        req.technique = arch_multi_gpu_technique("qwen4exp");
        req.expert_kv_overflow = true;
        req.pflash_drafter_bytes = 16 * GiB + 100 * (1ull << 20);

        // Both GPUs free: keep the model on the fast R9700 and move the PFlash
        // drafter onto Strix Halo so the R9700 never reserves 16+ GiB for it.
        const AutoPlacement dual = choose_auto_placement(pair, req);
        CHECK(dual.fits);
        CHECK(dual.technique == MultiGpuTechnique::None);
        CHECK(dual.gpus == std::vector<int>({0}));
        CHECK(dual.pflash_drafter_gpu == 1);

        // Strix Halo busy (R9700 alone): neither beside-target nor off-target
        // fits, and qwen4exp cannot offload, so auto refuses instead of OOMing.
        GpuDeviceInfo busy_strix = strix;
        busy_strix.busy = true;
        const AutoPlacement r9700_only = choose_auto_placement({r9700, busy_strix}, req);
        CHECK(!r9700_only.fits);
        CHECK(r9700_only.gpus.empty());

        // Second GPU too small for the PFlash reserve: do not place the model
        // alone on R9700 with an unplaceable drafter.
        GpuDeviceInfo small_peer = device(1, 12, false);
        small_peer.free_bytes = 11 * GiB;
        AutoPlacementRequest single_only = req;
        single_only.technique = MultiGpuTechnique::None;
        const AutoPlacement too_small_peer = choose_auto_placement({r9700, small_peer}, single_only);
        CHECK(!too_small_peer.fits);
        CHECK(too_small_peer.gpus.empty());

        // R9700 busy: Strix Halo holds both model + KV and the PFlash reserve
        // beside it (no off-target PFlash GPU needed).
        GpuDeviceInfo busy_r9700 = r9700;
        busy_r9700.busy = true;
        const AutoPlacement strix_only = choose_auto_placement({busy_r9700, strix}, req);
        CHECK(strix_only.fits);
        CHECK(strix_only.technique == MultiGpuTechnique::None);
        CHECK(strix_only.gpus == std::vector<int>({1}));
        CHECK(strix_only.pflash_drafter_gpu == -1);

        // When the discrete GPU holds model + KV + PFlash together, the drafter
        // stays beside the model on GPU 0.
        AutoPlacementRequest short_ctx = req;
        short_ctx.pflash_drafter_bytes = 2 * GiB;
        const AutoPlacement beside = choose_auto_placement(pair, short_ctx);
        CHECK(beside.fits);
        CHECK(beside.gpus == std::vector<int>({0}));
        CHECK(beside.pflash_drafter_gpu == -1);

        // ExpertParallel must not treat PFlash as spillable KV: on a 12 GiB dGPU
        // + 96 GiB iGPU, the target cannot hold a 15.4 GiB PFlash reserve, so
        // ExpertParallel explicitly places the PFlash drafter on the expert GPU.
        GpuDeviceInfo small_dgpu = device(0, 12, false);
        small_dgpu.free_bytes = 12 * GiB;
        AutoPlacementRequest ep_req = req;
        ep_req.kv_bytes = 5 * GiB;
        ep_req.pflash_drafter_bytes = 15 * GiB + 400 * (1ull << 20);
        const AutoPlacement ep = choose_auto_placement({small_dgpu, strix}, ep_req);
        CHECK(ep.fits);
        CHECK(ep.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(ep.gpus == std::vector<int>({0, 1}));
        CHECK(ep.pflash_drafter_gpu == 1);

        // When neither GPU in ExpertParallel can hold PFlash beside its own
        // weights, ExpertParallel rejects the pair rather than admitting OOM.
        GpuDeviceInfo tight_expert = device(1, 32, true);
        tight_expert.free_bytes = 32 * GiB;
        const AutoPlacement ep_tight = choose_auto_placement({small_dgpu, tight_expert}, ep_req);
        CHECK(!ep_tight.fits);
        CHECK(ep_tight.gpus.empty());

        // When ExpertParallel's target GPU can hold PFlash itself (e.g. Qwen4
        // Flash Next on R9700 + Strix Halo with a 2 GiB reserve), keep PFlash
        // on the fast discrete target instead of offloading it to the iGPU.
        AutoPlacementRequest flash_ep = qwen4_flash_next_request(4);
        flash_ep.pflash_drafter_bytes = 2 * GiB;
        const AutoPlacement ep_on_target = choose_auto_placement(pair, flash_ep);
        CHECK(ep_on_target.fits);
        CHECK(ep_on_target.technique == MultiGpuTechnique::ExpertParallel);
        CHECK(ep_on_target.gpus == std::vector<int>({0, 1}));
        CHECK(ep_on_target.pflash_drafter_gpu == -1);
    }

    void test_kvflash_banner_prints_the_resolved_reselect_mode() {
        std::map<std::string, std::string> env;
        const auto get = [&](const char * k) { const auto it = env.find(k); return it == env.end() ? std::string() : it->second; };
        const auto has = [](const std::string & s, const char * t) { return s.find(t) != std::string::npos; };
        std::string b = kvflash_recall_banner("qwen35", get);                        // nothing preset: the profile's default
        CHECK(has(b, "mode 5"));
        CHECK(!has(b, "TF-Rewind"));                                                 // TF-Rewind default is 0 unless set
        CHECK(!has(b, "set by the environment"));
        env["LUCE_KVFLASH_THINK_REWIND"] = "64";
        b = kvflash_recall_banner("qwen35", get, /*concurrent=*/true);
        CHECK(has(b, "mode 5"));
        CHECK(has(b, "TF-Rewind(64)"));
        b = kvflash_recall_banner("qwen35", get, /*concurrent=*/false);                // single-slot never claims TF-Rewind
        CHECK(has(b, "mode 5"));
        CHECK(!has(b, "TF-Rewind"));
        env["LUCE_KVFLASH_POLICY"] = "lru";                                            // CLI lru disables recall and TF-Rewind
        b = kvflash_recall_banner("qwen35", get);
        CHECK(has(b, "lru"));
        CHECK(!has(b, "TF-Rewind"));
        env.erase("LUCE_KVFLASH_POLICY");
        env["LUCE_KVFLASH_PREFILL_RESELECT"] = "0";                                    // mode 0 must NOT claim TF-Rewind even if env set
        b = kvflash_recall_banner("qwen35", get);
        CHECK(has(b, "mode 0"));
        CHECK(!has(b, "mode 5"));
        CHECK(!has(b, "TF-Rewind"));
        CHECK(has(b, "set by the environment"));
        env.erase("LUCE_KVFLASH_THINK_REWIND");
        b = kvflash_recall_banner("llama", get);                                       // profile is qwen35 only
        CHECK(has(b, "not applied"));
        CHECK(!has(b, "mode"));
    }
};

}  // namespace

TEST_CASE(LaunchPolicyFixture, launch_policy_suite) {
    test_kvflash_banner_prints_the_resolved_reselect_mode();
    test_pflash_uses_resident_reserve_matches_backends();
    test_auto_placement_accounts_for_resident_pflash_reserve();
    test_auto_device_prefers_discrete_gpu_that_fits();
    test_auto_device_moves_large_model_to_device_that_fits();
    test_auto_device_falls_back_to_largest();
    test_auto_device_keeps_first_of_equal_discrete_gpus();
    test_required_bytes_margin();
    test_auto_device_counts_the_kv_cache();
    test_auto_placement_follows_gpu_availability();
    test_auto_placement_splits_only_what_one_discrete_gpu_cannot_hold();
    test_auto_placement_never_uses_exhausted_devices();
    test_rollback_cache_bytes_match_the_backend_allocation();
    test_auto_placement_moves_a_drafter_that_does_not_fit_beside_the_target();
    test_auto_placement_keeps_a_drafter_that_fits_beside_the_target();
    test_auto_placement_moves_a_drafter_only_to_a_gpu_that_holds_it();
    test_auto_placement_leaves_a_split_target_its_drafter();
    test_auto_placement_preserves_requested_features();
    test_paged_expert_parallel_requires_supported_devices();
    test_auto_placement_preserves_separate_vision_encoder();
    test_auto_placement_qwen4exp_moe_split_r9700_strix();
    test_auto_placement_expert_parallel_pair_ordering_and_rejections();
    test_auto_placement_inkling2_replicates_experts();
    test_auto_placement_deepseek41_streaming_and_default_profiles();
    test_draft_placement_precedence();
    test_card_profiles_are_well_formed();
    test_card_profiles_reject_malformed_entries();
    test_default_profile_needs_its_gpus_first();
    test_cluster_env_is_well_formed();
    test_profile_flags_yield_to_explicit_flags();
    test_no_flag_leaves_a_profile_flag_out();
    test_qwen38_profile_is_the_lucebox_launch();
    test_profile_sets_the_draft_block_size_only_for_a_local_drafter();
    test_qwen38_halo_profile_runs_on_the_lucebox_igpu();
    test_profile_replaces_documented_recipe();
    test_ds41_profile_is_the_lucebox_recipe();
    test_ds41_r9700_gorgon_profile_is_the_measured_recipe();
    test_ds41_gorgon_profile_keeps_the_model_resident();
    test_qwen_next_split_profile_fits_its_context();
    test_kvflash_recall_defaults_need_a_qwen35_target();
    test_kvflash_recall_defaults_are_the_shipped_profile();
    test_pflash_curve_arg_accepts_quoted_and_split_points();
    test_pflash_curve_arg_rejects_bad_points();
    test_pflash_requires_all_four_components();
}
