// Backend factory implementation.

#include "backend_factory.h"
#include "backend_plan_internal.h"
#include "gguf_inspect.h"
#include "lora.h"
#include "model_capabilities.h"

#include "qwen35_backend.h"
#include "qwen35moe_backend.h"
#include "bailingmoe3_backend.h"
#include "qwen4exp_backend.h"
#include "nemochonk_backend.h"
#include "laguna_backend.h"
#include "laguna_layer_split_adapter.h"
#include "qwen3_backend.h"
#include "muse_glimmer_backend.h"
#include "gemma4_backend.h"
#include "gemma4_layer_split_adapter.h"
#include "deepseek4_backend.h"
#include "deepseek4_layer_split_adapter.h"
#include "inkling2_backend.h"
#include "layer_split_backend.h"
#include "qwen35_layer_split_adapter.h"

#include <cstdio>
#include <algorithm>
#include <optional>
#include <type_traits>
#include <utility>

namespace luce::common {

namespace {

// ─── Capability table ↔ dispatch cross-check ────────────────────────────
// Every option an architecture can receive arrives through a named field on
// its backend config struct. Detecting whether that field exists lets the
// compiler verify model_capabilities.h against the structs this file feeds:
// a row claiming support an architecture has nowhere to store, or a config
// carrying a field the table calls unsupported, fails the build here.
//
// This is the strongest check the language allows. It cannot see whether the
// dispatch below actually *assigns* a field it has — that is what the unit
// tests and the table's dispatch-matching row order are for.

#define LUCE_ARCH_FIELD_TRAIT(trait_name, field_name)                  \
    template <class T, class = void>                                     \
    struct trait_name : std::false_type {};                              \
    template <class T>                                                   \
    struct trait_name<T, std::void_t<decltype(T::field_name)>>           \
        : std::true_type {}

LUCE_ARCH_FIELD_TRAIT(has_draft_path,        draft_path);
LUCE_ARCH_FIELD_TRAIT(has_draft_block_size,  draft_block_size);
LUCE_ARCH_FIELD_TRAIT(has_fa_window,         fa_window);
LUCE_ARCH_FIELD_TRAIT(has_verify_width,      verify_width);
LUCE_ARCH_FIELD_TRAIT(has_draft_swa,         draft_swa_window);
LUCE_ARCH_FIELD_TRAIT(has_ddtree_mode,       ddtree_mode);
LUCE_ARCH_FIELD_TRAIT(has_max_verify_tokens, max_verify_tokens);
LUCE_ARCH_FIELD_TRAIT(has_paged_attention,   paged_attention);
LUCE_ARCH_FIELD_TRAIT(has_loras,             loras);
LUCE_ARCH_FIELD_TRAIT(has_max_concurrency,   max_concurrency);
LUCE_ARCH_FIELD_TRAIT(has_kv_pool_tokens,    kv_pool_tokens);
LUCE_ARCH_FIELD_TRAIT(has_kv_pool_reserve_bytes, kv_pool_reserve_bytes);
LUCE_ARCH_FIELD_TRAIT(has_pflash_gpu,        pflash_gpu);
LUCE_ARCH_FIELD_TRAIT(has_pflash_bytes,      pflash_bytes);
LUCE_ARCH_FIELD_TRAIT(has_pflash_bytes_per_token, pflash_bytes_per_token);

#undef LUCE_ARCH_FIELD_TRAIT

template <class T>
struct has_pflash_reserve_fields : std::bool_constant<
    has_pflash_gpu<T>::value &&
    has_pflash_bytes<T>::value &&
    has_pflash_bytes_per_token<T>::value> {};

// DDTree reaches qwen35's layer-split path as a max_verify_tokens budget
// rather than a ddtree_mode flag, so either field counts as a carrier.
template <class T>
struct has_ddtree : std::bool_constant<has_ddtree_mode<T>::value ||
                                       has_max_verify_tokens<T>::value> {};

// Architectures with no layer-split adapter. Pairing one of these with the
// split half of a check requires the row to be Monolithic or Never, which
// table_split_coherent() already guarantees.
struct NoLayerSplitConfig {};

constexpr bool monolithic_carries(FeatureSupport support) {
    return support != FeatureSupport::Never;
}
constexpr bool layer_split_carries(FeatureSupport support) {
    return support == FeatureSupport::Both;
}

#define LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, trait, field)        \
    static_assert(                                                            \
        trait<Mono>::value ==                                                 \
            monolithic_carries(arch_capabilities(arch_name).field),           \
        arch_name ": monolithic config and capability table disagree on "     \
        #field);                                                              \
    static_assert(                                                            \
        trait<Split>::value ==                                                \
            layer_split_carries(arch_capabilities(arch_name).field),          \
        arch_name ": layer-split config and capability table disagree on "    \
        #field)

#define LUCE_CHECK_ARCH(arch_name, Mono, Split)                             \
    LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, has_draft_path,   decode_draft); \
    LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, has_ddtree,       ddtree);       \
    LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, has_verify_width, verify_width); \
    LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, has_fa_window,    fa_window);    \
    LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, has_draft_swa,    draft_swa);    \
    LUCE_CHECK_ARCH_OPTION(arch_name, Mono, Split, has_loras,        lora)

LUCE_CHECK_ARCH("qwen35",    Qwen35Config,          Qwen35LayerSplitAdapterConfig);
LUCE_CHECK_ARCH("qwen35moe", Qwen35Config,          NoLayerSplitConfig);
LUCE_CHECK_ARCH("bailingmoe3", BailingMoe3Config,   NoLayerSplitConfig);
LUCE_CHECK_ARCH("qwen4exp",   Qwen4ExpBackendConfig, NoLayerSplitConfig);
LUCE_CHECK_ARCH("laguna",    LagunaBackendArgs,     LagunaLayerSplitAdapterConfig);
LUCE_CHECK_ARCH("qwen3",     Qwen3BackendConfig,    NoLayerSplitConfig);
LUCE_CHECK_ARCH("muse_glimmer", MuseGlimmerBackendConfig, MuseGlimmerBackendConfig);
LUCE_CHECK_ARCH("muse-glimmer", MuseGlimmerBackendConfig, MuseGlimmerBackendConfig);
LUCE_CHECK_ARCH("gemma4",    Gemma4BackendConfig,   Gemma4LayerSplitAdapterConfig);
LUCE_CHECK_ARCH("deepseek4", DeepSeek4BackendConfig, DeepSeek4LayerSplitAdapterConfig);
LUCE_CHECK_ARCH("deepseek41", DeepSeek4BackendConfig, NoLayerSplitConfig);
LUCE_CHECK_ARCH("inkling2_loop", Inkling2BackendConfig, NoLayerSplitConfig);
LUCE_CHECK_ARCH("inkling2",      Inkling2BackendConfig, NoLayerSplitConfig);
LUCE_CHECK_ARCH("nemochonk",  NemochonkBackendConfig, NoLayerSplitConfig);

// These sit outside the bundle because the field-presence trait cannot
// separate qwen35 from qwen35moe: they share Qwen35Config, while the factory
// forwards both fields only for dense qwen35. Pairing the MoE Never rows with
// that shared struct would fail a check that is really about dispatch.
LUCE_CHECK_ARCH_OPTION("qwen35", Qwen35Config, Qwen35LayerSplitAdapterConfig,
                         has_paged_attention, paged_attn);
LUCE_CHECK_ARCH_OPTION("deepseek4", DeepSeek4BackendConfig,
                         DeepSeek4LayerSplitAdapterConfig,
                         has_paged_attention, paged_attn);
LUCE_CHECK_ARCH_OPTION("deepseek41", DeepSeek4BackendConfig,
                         NoLayerSplitConfig,
                         has_paged_attention, paged_attn);
LUCE_CHECK_ARCH_OPTION("muse_glimmer", MuseGlimmerBackendConfig,
                         NoLayerSplitConfig,
                         has_paged_attention, paged_attn);
LUCE_CHECK_ARCH_OPTION("muse-glimmer", MuseGlimmerBackendConfig,
                         NoLayerSplitConfig,
                         has_paged_attention, paged_attn);
LUCE_CHECK_ARCH_OPTION("qwen35", Qwen35Config, Qwen35LayerSplitAdapterConfig,
                         has_draft_block_size, draft_block_size);

// Concurrency and resident-PFlash config wiring cross-check. qwen35moe shares
// Qwen35Config with dense qwen35 so it is checked via dispatch (not field
// presence); every other architecture must carry the exact fields its row promises.
#define LUCE_CHECK_ARCH_RUNTIME_FIELDS(arch_name, Mono)                       \
    static_assert(                                                            \
        has_max_concurrency<Mono>::value ==                                   \
            (arch_capabilities(arch_name).full_cache_concurrency ||           \
             arch_capabilities(arch_name).paged_attn != FeatureSupport::Never),\
        arch_name ": monolithic config and capability table disagree on "     \
        "max_concurrency");                                                   \
    static_assert(                                                            \
        has_kv_pool_tokens<Mono>::value ==                                    \
            (arch_capabilities(arch_name).paged_attn != FeatureSupport::Never),\
        arch_name ": monolithic config and capability table disagree on "     \
        "kv_pool_tokens");                                                    \
    static_assert(                                                            \
        has_kv_pool_reserve_bytes<Mono>::value ==                             \
            (arch_capabilities(arch_name).pflash_concurrent &&                \
             arch_capabilities(arch_name).paged_attn != FeatureSupport::Never),\
        arch_name ": monolithic config and capability table disagree on "     \
        "kv_pool_reserve_bytes");                                             \
    static_assert(                                                            \
        has_pflash_reserve_fields<Mono>::value ==                             \
            arch_capabilities(arch_name).pflash_reserve_budget,               \
        arch_name ": monolithic config and capability table disagree on "     \
        "pflash_reserve_budget")

LUCE_CHECK_ARCH_RUNTIME_FIELDS("qwen35",        Qwen35Config);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("bailingmoe3",   BailingMoe3Config);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("qwen4exp",      Qwen4ExpBackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("laguna",        LagunaBackendArgs);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("qwen3",         Qwen3BackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("muse_glimmer",  MuseGlimmerBackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("muse-glimmer",  MuseGlimmerBackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("gemma4",        Gemma4BackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("deepseek4",     DeepSeek4BackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("deepseek41",    DeepSeek4BackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("inkling2_loop", Inkling2BackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("inkling2",      Inkling2BackendConfig);
LUCE_CHECK_ARCH_RUNTIME_FIELDS("nemochonk",     NemochonkBackendConfig);

#undef LUCE_CHECK_ARCH_RUNTIME_FIELDS
#undef LUCE_CHECK_ARCH
#undef LUCE_CHECK_ARCH_OPTION

// Every config retained by a backend or adapter owns its path storage.
// Borrowed C strings are confined to immediate loader and C API calls.
static_assert(std::is_same_v<
    decltype(Qwen35Config{}.target_path), std::string>);
static_assert(std::is_same_v<
    decltype(Qwen35Config{}.draft_path), std::optional<std::string>>);
static_assert(std::is_same_v<
    decltype(Qwen35LayerSplitAdapterConfig{}.target_path), std::string>);
static_assert(std::is_same_v<
    decltype(Qwen35LayerSplitAdapterConfig{}.draft_path),
    std::optional<std::string>>);
static_assert(std::is_same_v<
    decltype(BailingMoe3Config{}.model_path), std::string>);
static_assert(std::is_same_v<
    decltype(Qwen4ExpBackendConfig{}.model_path), std::string>);
static_assert(std::is_same_v<
    decltype(LagunaBackendArgs{}.target_path), std::string>);
static_assert(std::is_same_v<
    decltype(LagunaBackendArgs{}.draft_path), std::string>);
static_assert(std::is_same_v<
    decltype(LagunaLayerSplitAdapterConfig{}.target_path), std::string>);
static_assert(std::is_same_v<
    decltype(Qwen3BackendConfig{}.model_path), std::string>);
static_assert(std::is_same_v<
    decltype(Gemma4BackendConfig{}.model_path), std::string>);
static_assert(std::is_same_v<
    decltype(Gemma4BackendConfig{}.draft_path),
    std::optional<std::string>>);
static_assert(std::is_same_v<
    decltype(Gemma4LayerSplitAdapterConfig{}.target_path), std::string>);
static_assert(std::is_same_v<
    decltype(DeepSeek4BackendConfig{}.model_path), std::string>);
static_assert(std::is_same_v<
    decltype(DeepSeek4LayerSplitAdapterConfig{}.target_path), std::string>);
static_assert(std::is_same_v<
    decltype(Inkling2BackendConfig{}.model_path), std::string>);
static_assert(std::is_same_v<
    decltype(NemochonkBackendConfig{}.model_path), std::string>);

std::unique_ptr<ModelBackend> construct_backend(
    const BackendPlan & plan) {
    const BackendPlan::Model & model = plan.model();
    const BackendPlan::Placement & placement = plan.placement();
    const BackendPlan::Cache & cache = plan.cache();
    const BackendPlan::Speculation & speculation = plan.speculation();
    const BackendPlan::Execution & execution = plan.execution();
    const std::string & arch = plan.arch();
    if (arch == "qwen35") {
        if (placement.target.is_layer_split()) {
            Qwen35LayerSplitAdapterConfig cfg;
            cfg.target_path        = model.path;
            cfg.draft_path         = speculation.draft_path;
            cfg.loras              = model.loras;
            cfg.device             = placement.target;
            cfg.draft_gpu          = placement.draft.gpu;
            cfg.remote_draft       = placement.remote_draft;
            cfg.remote_target_shard = placement.remote_target_shard;
            cfg.fa_window          = cache.fa_window;
            cfg.kq_stride_pad      = cache.kq_stride_pad;
            cfg.draft_swa_window   = cache.draft_swa_window;
            cfg.draft_ctx_max      = cache.draft_ctx_max;
            cfg.chunk              = execution.chunk;
            cfg.max_verify_tokens  = speculation.ddtree_mode
                ? std::max<int>(LUCE_DRAFT_BLOCK_SIZE, speculation.ddtree_budget + 1)
                : LUCE_DRAFT_BLOCK_SIZE;
            cfg.run_dflash         = speculation.draft_path.has_value();

            auto adapter = std::make_unique<Qwen35LayerSplitAdapter>(
                std::move(cfg));
            auto backend = std::make_unique<LayerSplitBackend>(std::move(adapter));
            if (!backend->init()) {
                std::fprintf(stderr, "[backend_factory] LayerSplitBackend(qwen35) init failed\n");
                return nullptr;
            }
            return backend;
        }

        Qwen35Config cfg;
        cfg.target_path        = model.path;
        cfg.draft_path         = speculation.draft_path;
        cfg.mmproj_path        = model.mmproj_path.value_or("");
        cfg.max_request_images = model.max_request_images;
        cfg.loras              = model.loras;
        cfg.device             = placement.target;
        cfg.draft_gpu          = placement.draft.gpu;
        cfg.remote_draft       = placement.remote_draft;
        cfg.stream_fd          = execution.stream_fd;
        cfg.fa_window          = cache.fa_window;
        cfg.cache_type_k       = cache.cache_type_k;
        cfg.cache_type_v       = cache.cache_type_v;
        cfg.paged_attention    = cache.paged_attention;
        cfg.max_concurrency    = execution.max_concurrency;
        cfg.kv_pool_tokens     = cache.kv_pool_tokens;
        cfg.kv_pool_reserve_bytes = cache.kv_pool_reserve_bytes;
        cfg.kvflash_drafter_gpu   = cache.kvflash_drafter_gpu;
        cfg.kq_stride_pad      = cache.kq_stride_pad;
        cfg.draft_block_size   = speculation.draft_block_size;
        cfg.draft_swa_window   = cache.draft_swa_window;
        cfg.draft_ctx_max      = cache.draft_ctx_max;
        cfg.fast_rollback      = speculation.fast_rollback;
        cfg.seq_verify         = speculation.seq_verify;
        cfg.specla_mode        = speculation.specla_mode;
        cfg.specla_top_k       = speculation.specla_top_k;
        cfg.ddtree_mode        = speculation.ddtree_mode;
        cfg.ddtree_budget      = speculation.ddtree_budget;
        cfg.ddtree_temp        = speculation.ddtree_temp;
        cfg.ddtree_chain_seed  = speculation.ddtree_chain_seed;
        cfg.ddtree_tau         = speculation.ddtree_tau;
        cfg.spec_verify_mode   = speculation.spec_verify_mode;
        cfg.use_feature_mirror = speculation.use_feature_mirror;

        auto backend = std::make_unique<Qwen35Backend>(std::move(cfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] Qwen35Backend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "qwen35moe") {
        Qwen35Config cfg;
        cfg.target_path        = model.path;
        cfg.draft_path         = speculation.draft_path;
        cfg.loras              = model.loras;
        cfg.device             = placement.target;
        cfg.draft_gpu          = placement.draft.gpu;
        cfg.stream_fd          = execution.stream_fd;
        cfg.fa_window          = cache.fa_window;
        cfg.kq_stride_pad      = cache.kq_stride_pad;
        cfg.draft_swa_window   = cache.draft_swa_window;
        cfg.draft_ctx_max      = cache.draft_ctx_max;
        cfg.fast_rollback      = speculation.fast_rollback;
        cfg.seq_verify         = speculation.seq_verify;
        // SpecLA is a qwen35-only path; normalization has already cleared
        // specla_mode for any other arch, so forward the plan value as-is.
        cfg.specla_mode        = speculation.specla_mode;
        cfg.ddtree_mode        = speculation.ddtree_mode;
        cfg.ddtree_budget      = speculation.ddtree_budget;
        cfg.ddtree_temp        = speculation.ddtree_temp;
        cfg.ddtree_chain_seed  = speculation.ddtree_chain_seed;
        cfg.ddtree_tau         = speculation.ddtree_tau;
        cfg.spec_verify_mode   = speculation.spec_verify_mode;
        cfg.use_feature_mirror = speculation.use_feature_mirror;

        auto backend = std::make_unique<Qwen35MoeBackend>(std::move(cfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] Qwen35MoeBackend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "bailingmoe3") {
        BailingMoe3Config cfg;
        cfg.model_path = model.path;
        cfg.device = placement.target;
        cfg.stream_fd = execution.stream_fd;

        auto backend = std::make_unique<BailingMoe3Backend>(std::move(cfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] BailingMoe3Backend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "qwen4exp") {
        Qwen4ExpBackendConfig cfg;
        cfg.model_path = model.path;
        cfg.draft_path = speculation.draft_path;
        cfg.loras      = model.loras;
        cfg.ple_path = model.ple_path;
        cfg.mmproj_path = model.mmproj_path.value_or("");
        cfg.max_request_images = model.max_request_images;
        cfg.verify_width = speculation.verify_width;
        cfg.device = placement.target;
        cfg.expert_device = placement.expert;
        cfg.expert_placement_path = execution.expert_placement;
        cfg.chunk = execution.chunk;
        cfg.max_concurrency = execution.max_concurrency;
        cfg.cache_type_k = cache.cache_type_k;
        cfg.cache_type_v = cache.cache_type_v;
        cfg.pflash_gpu = cache.pflash_reserve_gpu;
        cfg.pflash_bytes = (size_t) std::max(0LL, cache.pflash_reserve_bytes);
        cfg.pflash_bytes_per_token = (size_t) std::max(0LL, cache.pflash_reserve_bytes_per_token);

        auto backend = std::make_unique<Qwen4ExpBackend>(std::move(cfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] Qwen4ExpBackend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "nemochonk") {
        NemochonkBackendConfig cfg;
        cfg.model_path = model.path;
        cfg.mmproj_path = model.mmproj_path.value_or("");
        cfg.mmproj_gpu = model.mmproj_device ? model.mmproj_device->gpu
                       : (placement.expert ? placement.expert->gpu : -1);
        cfg.max_request_images = model.max_request_images;
        cfg.device = placement.target;
        cfg.expert_device = placement.expert;
        cfg.spec_verify_mode = speculation.spec_verify_mode;
        cfg.chunk = execution.chunk;
        cfg.max_concurrency = execution.max_concurrency;
        cfg.pflash_gpu = cache.pflash_reserve_gpu;
        cfg.pflash_bytes = (size_t) std::max(0LL, cache.pflash_reserve_bytes);
        cfg.pflash_bytes_per_token = (size_t) std::max(0LL, cache.pflash_reserve_bytes_per_token);
        cfg.stream_fd = execution.stream_fd;

        auto backend = std::make_unique<NemochonkBackend>(std::move(cfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] NemochonkBackend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "inkling2_loop" || arch == "inkling2") {
        Inkling2BackendConfig cfg;
        cfg.model_path    = model.path;
        cfg.draft_path    = speculation.draft_path;
        cfg.loras         = model.loras;
        cfg.verify_width  = speculation.verify_width;
        cfg.device        = placement.target;
        cfg.expert_device = placement.expert;
        cfg.chunk         = execution.chunk;
        cfg.max_concurrency = execution.max_concurrency;
        cfg.cache_type_k  = cache.cache_type_k;
        cfg.cache_type_v  = cache.cache_type_v;
        cfg.pflash_gpu    = cache.pflash_reserve_gpu;
        cfg.pflash_bytes  = (size_t) std::max(0LL, cache.pflash_reserve_bytes);
        cfg.pflash_bytes_per_token = (size_t) std::max(0LL, cache.pflash_reserve_bytes_per_token);

        auto backend = std::make_unique<Inkling2Backend>(std::move(cfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] Inkling2Backend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "laguna") {
        if (placement.target.is_layer_split()) {
            LagunaLayerSplitAdapterConfig cfg;
            cfg.target_path = model.path;
            cfg.device      = placement.target;
            cfg.remote_target_shard = placement.remote_target_shard;
            cfg.chunk       = execution.chunk;

            auto adapter = std::make_unique<LagunaLayerSplitAdapter>(
                std::move(cfg));
            auto backend = std::make_unique<LayerSplitBackend>(std::move(adapter));
            if (!backend->init()) {
                std::fprintf(stderr, "[backend_factory] LayerSplitBackend(laguna) init failed\n");
                return nullptr;
            }
            return backend;
        }

        LagunaBackendArgs lcfg;
        lcfg.target_path = model.path;
        lcfg.draft_path  = speculation.draft_path.value_or("");
        lcfg.draft_gpu   = placement.draft.gpu;
        lcfg.draft_ctx_max = cache.draft_ctx_max;
        lcfg.ddtree_mode = speculation.ddtree_mode;
        lcfg.ddtree_budget = speculation.ddtree_budget;
        lcfg.ddtree_temp = speculation.ddtree_temp;
        lcfg.verify_width = speculation.verify_width;
        lcfg.device      = placement.target;
        lcfg.max_ctx     = placement.target.max_ctx;
        lcfg.chunk       = execution.chunk;
        // kv_type defaults to Q8_0 in LagunaBackendArgs

        auto backend = std::make_unique<LagunaBackend>(std::move(lcfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] LagunaBackend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "qwen3") {
        Qwen3BackendConfig qcfg;
        qcfg.model_path = model.path;
        qcfg.loras      = model.loras;
        qcfg.device     = placement.target;
        qcfg.stream_fd  = execution.stream_fd;
        qcfg.chunk      = execution.chunk;

        auto backend = std::make_unique<Qwen3Backend>(std::move(qcfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] Qwen3Backend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "muse_glimmer" || arch == "muse-glimmer") {
        MuseGlimmerBackendConfig mgcfg;
        mgcfg.model_path    = model.path;
        mgcfg.draft_path    = speculation.draft_path;
        mgcfg.draft_gpu     = placement.draft.gpu;
        mgcfg.draft_ctx_max = cache.draft_ctx_max;
        mgcfg.device        = placement.target;
        mgcfg.stream_fd     = execution.stream_fd;
        mgcfg.chunk         = execution.chunk;
        mgcfg.cache_type_k  = cache.cache_type_k;
        mgcfg.cache_type_v  = cache.cache_type_v;
        mgcfg.paged_attention       = cache.paged_attention;
        mgcfg.spec_verify_mode      = speculation.spec_verify_mode;
        mgcfg.max_concurrency       = execution.max_concurrency;
        mgcfg.kv_pool_tokens        = cache.kv_pool_tokens;
        mgcfg.kv_pool_reserve_bytes = cache.kv_pool_reserve_bytes;
        mgcfg.mmproj_path        = model.mmproj_path.value_or("");
        mgcfg.mmproj_gpu         = model.mmproj_device ? model.mmproj_device->gpu : -1;
        mgcfg.max_request_images = model.max_request_images;

        auto backend = std::make_unique<MuseGlimmerBackend>(std::move(mgcfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] MuseGlimmerBackend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch == "gemma4") {
        if (placement.target.is_layer_split()) {
            Gemma4LayerSplitAdapterConfig cfg;
            cfg.target_path = model.path;
            cfg.loras       = model.loras;
            cfg.device      = placement.target;
            cfg.remote_target_shard = placement.remote_target_shard;
            cfg.chunk       = execution.chunk;
            cfg.fa_window   = cache.fa_window;

            auto adapter = std::make_unique<Gemma4LayerSplitAdapter>(
                std::move(cfg));
            auto backend = std::make_unique<LayerSplitBackend>(std::move(adapter));
            if (!backend->init()) {
                std::fprintf(stderr, "[backend_factory] LayerSplitBackend(gemma4) init failed\n");
                return nullptr;
            }
            return backend;
        }

        Gemma4BackendConfig gcfg;
        gcfg.model_path    = model.path;
        gcfg.draft_path    = speculation.draft_path;
        gcfg.loras         = model.loras;
        gcfg.draft_gpu     = placement.draft.gpu;
        gcfg.draft_ctx_max = cache.draft_ctx_max;
        gcfg.device        = placement.target;
        gcfg.stream_fd     = execution.stream_fd;
        gcfg.chunk         = execution.chunk;
        // Gemma4Backend reads this into its cache (gemma4_backend.cpp) exactly
        // as the layer-split adapter does; leaving it unset silently dropped
        // --fa-window on single-device gemma4.
        gcfg.fa_window     = cache.fa_window;

        auto backend = std::make_unique<Gemma4Backend>(std::move(gcfg));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] Gemma4Backend init failed\n");
            return nullptr;
        }
        return backend;

    } else if (arch_is_deepseek4_family(arch)) {
        // Approximate prefill and the fused decode options are gated against
        // non-monolithic-HIP placement in check_feature_compatibility().

        // A single local device uses the monolithic backend. Reserve the
        // layer-split adapter for explicit multi-device placement or remote
        // target shards.
        if (!placement.target.is_layer_split() &&
            !placement.remote_target_shard.enabled()) {
            DeepSeek4BackendConfig cfg;
            cfg.model_path = model.path;
            cfg.loras      = model.loras;
            cfg.mmproj_path = model.mmproj_path.value_or("");
            cfg.mmproj_gpu  = model.mmproj_device ? model.mmproj_device->gpu : -1;
            cfg.max_request_images = model.max_request_images;
            cfg.draft_path = speculation.draft_path.value_or("");
            cfg.device     = placement.target;
            cfg.draft_device = placement.draft;
            cfg.stream_fd  = execution.stream_fd;
            cfg.max_ctx    = placement.target.max_ctx;
            cfg.chunk      = execution.chunk;
            cfg.expert_top_k = execution.expert_top_k;
            cfg.verify_expert_budget = execution.verify_expert_budget;
            cfg.spec_verify_mode = speculation.spec_verify_mode;
            cfg.fused_decode = execution.fused_decode;
            cfg.fused_verify_f16_kv = execution.fused_verify_f16_kv;
            cfg.expert_placement_path = execution.expert_placement;
            cfg.router_bias_path = execution.router_bias;
            cfg.protected_experts_path = execution.protected_experts;
            cfg.cluster = execution.cluster;
            cfg.prefill_mode = execution.prefill_mode;
            cfg.paged_attention = cache.paged_attention;
            cfg.max_concurrency = execution.max_concurrency;
            cfg.kv_pool_tokens = cache.kv_pool_tokens;

            auto backend = std::make_unique<DeepSeek4Backend>(std::move(cfg));
            if (!backend->init()) {
                std::fprintf(stderr, "[backend_factory] DeepSeek4Backend init failed\n");
                return nullptr;
            }
            return backend;
        }

        if (arch == "deepseek41") {
            std::fprintf(stderr, "[backend_factory] deepseek41 does not support layer split\n");
            return nullptr;
        }

        // Explicit local splits and CUDA/HIP remote splits use the adapter.
        DeepSeek4LayerSplitAdapterConfig cfg;
        cfg.target_path        = model.path;
        cfg.loras              = model.loras;
        cfg.device             = placement.target;
        cfg.remote_target_shard = placement.remote_target_shard;
        cfg.chunk              = execution.chunk;

        auto adapter = std::make_unique<DeepSeek4LayerSplitAdapter>(
            std::move(cfg));
        auto backend = std::make_unique<LayerSplitBackend>(std::move(adapter));
        if (!backend->init()) {
            std::fprintf(stderr, "[backend_factory] LayerSplitBackend(deepseek4) init failed\n");
            return nullptr;
        }
        return backend;

    } else {
        std::fprintf(stderr, "[backend_factory] unsupported architecture: %s\n",
                     arch.c_str());
        return nullptr;
    }
}

}  // namespace

BackendPreparation prepare_backend(
    BackendArgs args,
    BackendAdmissionContext admission) {
    if (args.model_path.empty()) {
        return BackendPreparationFailure{
            BackendPreparationError::InvalidRequest,
            "model_path is empty",
            {}};
    }

    GgufModelInfo model = inspect_gguf_model_info(args.model_path.c_str());
    BackendPreparation prep = detail::BackendPlanBuilder::resolve(
        std::move(args),
        std::move(admission),
        std::move(model),
        compiled_placement_backend());
    if (auto * plan = std::get_if<BackendPlan>(&prep)) {
        for (const LoraAdapterSpec & spec : plan->model().loras) {
            std::string lora_err;
            if (!validate_lora_adapter_for_arch(spec, plan->arch(), lora_err)) {
                return BackendPreparationFailure{
                    BackendPreparationError::FeatureCompatibility,
                    std::move(lora_err),
                    plan->warnings()};
            }
        }
    }
    return prep;
}

std::unique_ptr<ModelBackend> create_backend(const BackendPlan & plan) {
    std::fprintf(
        stderr,
        "[backend_factory] detected arch=%s\n",
        plan.arch().c_str());
    return construct_backend(plan);
}

}  // namespace luce::common
