// Architecture-level feature capabilities.
//
// One table describing what each architecture supports, plus predicates that
// read it. This is not configuration: every row states what create_backend()
// actually plumbs through to that architecture's backend, so the table can
// only ever describe the dispatch chain — it cannot lead it. A new
// architecture needs a backend, a factory case, and a row here, in that order.
// Keeping it in the binary is deliberate; an external file would add a third
// artifact to keep in sync and turn a compile-time constant into a parse that
// can fail at startup.
//
// Read a row to see what a model can do; read a column to see which
// architectures honor a flag. The row order matches create_backend()'s
// dispatch chain so the two can be diffed by eye.
//
// Placement matters as much as architecture: laguna and gemma4 forward a
// draft model only when monolithic, so those entries are FeatureSupport
// rather than bool. qwen35 paged attention is Monolithic for the same reason:
// only the single-device backend owns a paged K/V pool.
//
// qwen35 and qwen35moe share Qwen35Config, so their rows can differ on a
// column the config carries — the moe backend simply never reads the field.
// paged_attn and draft_block_size are such columns today; see the cross-check
// comment in backend_factory.cpp for what that costs.
//
// Note on "qwen36": it is not a dispatchable architecture. model_card.cpp's
// family fallback has a branch for it, but there is no factory case, so a
// GGUF declaring general.architecture=qwen36 is rejected by
// arch_is_supported() before any model card is resolved. If that arch string
// ever ships it needs a backend, a factory case, and a row below.

#pragma once

#include <cstddef>
#include <string>

namespace luce::common {

// Whether an option reaches the backend, as a function of placement.
enum class FeatureSupport {
    Never,       // the architecture has no path for it at all
    Monolithic,  // single-device only; the layer-split adapter drops it
    Both,        // forwarded on both the monolithic and layer-split paths
};

struct ArchCapabilities {
    const char * arch;

    // Placement-independent.
    bool layer_split;         // has a LayerSplitAdapter (--target-devices)
    bool expert_parallel;     // in-process multi-GPU expert split (--expert-device)
    bool remote_draft;        // draft over IPC (--draft-ipc-bin)
    bool pflash_compression;  // PFlash prefill compression (--pflash on)
    bool pflash_concurrent;   // PFlash scores on BatchScheduler thread at C > 1
    bool pflash_reserve_budget; // backend config reserves resident PFlash VRAM (pflash_gpu/bytes/per_token)
    bool expert_offload;      // hot/cold MoE expert residency (--spark, --freq,
                              // --collect-routing, --adaptive-experts). Note
                              // deepseek4 is mixture-of-experts but has no such
                              // path, so this is narrower than "is MoE".
    bool kvflash;             // bounded KV residency (--kvflash, LUCE_KVFLASH).
                              // The qwen35, laguna and gemma4 layer-split
                              // adapters build the pool too; qwen4exp pools
                              // on the target, with or without --expert-device.
    bool auto_chunk;          // backend resolves chunk=0 from memory/model geometry
    bool fit_ctx;             // backend fits --max-ctx auto to device memory
    bool full_cache_concurrency; // C > 1 uses full per-slot caches without --paged-attention
    int  max_concurrency_cap;    // 0 = engine global LUCE_MAX_CONCURRENCY, >0 = backend slot ceiling

    // Placement-dependent.
    FeatureSupport decode_draft;  // --draft
    FeatureSupport ddtree;        // --ddtree, --ddtree-budget, --ddtree-temp
    FeatureSupport verify_width;  // --verify-width
    FeatureSupport draft_block_size; // --draft-block-size
    FeatureSupport fa_window;     // --fa-window
    FeatureSupport draft_swa;     // --draft-swa
    FeatureSupport paged_attn;    // --paged-attention
    FeatureSupport lora;          // --lora, --lora-scale
};

inline constexpr FeatureSupport kNever = FeatureSupport::Never;
inline constexpr FeatureSupport kMono  = FeatureSupport::Monolithic;
inline constexpr FeatureSupport kBoth  = FeatureSupport::Both;

inline constexpr ArchCapabilities kArchCapabilities[] = {
//   arch            split  ep     rdraft pflash pf_c   pf_res offld  kvf    auto_c fit_c  full_c c_cap draft  ddtree vwidth dblock fa_win dswa   paged  lora
    {"qwen35",       true,  false, true,  true,  true,  false, false, true,  false, false, false, 0,    kBoth, kBoth, kNever,kMono, kBoth, kBoth, kMono, kBoth},
    {"qwen35moe",    false, false, false, false, false, false, true,  true,  false, false, false, 0,    kMono, kMono, kNever,kNever,kMono, kMono, kNever,kMono},
    {"bailingmoe3",  false, false, false, false, false, false, false, false, false, false, false, 0,    kNever,kNever,kNever,kNever,kNever,kNever,kNever,kNever},
    {"qwen4exp",     false, true,  false, true,  false, true,  false, true,  true,  true,  true,  0,    kMono, kNever,kMono, kNever,kNever,kNever,kNever,kMono},
    {"laguna",       true,  false, false, false, false, false, true,  true,  false, false, false, 0,    kMono, kMono, kMono, kNever,kNever,kNever,kNever,kNever},
    {"qwen3",        false, false, false, true,  false, false, false, false, false, false, false, 0,    kNever,kNever,kNever,kNever,kNever,kNever,kNever,kMono},
    {"gemma4",       true,  false, false, false, false, false, false, true,  false, false, false, 0,    kMono, kNever,kNever,kNever,kBoth, kNever,kNever,kBoth},
    {"deepseek4",    true,  true,  false, true,  false, false, false, false, false, false, false, 0,    kMono, kNever,kNever,kNever,kNever,kNever,kMono, kBoth},
    {"deepseek41",   false, true,  false, true,  false, false, false, false, false, false, false, 0,    kMono, kNever,kNever,kNever,kNever,kNever,kMono, kMono},
    {"inkling2_loop",false, true,  false, true,  false, true,  false, false, true,  true,  true,  8,    kMono, kNever,kMono, kNever,kNever,kNever,kNever,kMono},
    {"inkling2",     false, true,  false, true,  false, true,  false, false, true,  true,  true,  8,    kMono, kNever,kMono, kNever,kNever,kNever,kNever,kMono},
    {"muse_glimmer", true,  false, false, true,  true,  false, false, false, false, false, false, 0,    kBoth, kNever,kNever,kNever,kNever,kNever,kMono, kNever},
    {"muse-glimmer", true,  false, false, true,  true,  false, false, false, false, false, false, 0,    kBoth, kNever,kNever,kNever,kNever,kNever,kMono, kNever},
    {"nemochonk",    false, true,  false, true,  true,  true,  false, false, true,  false, true,  0,    kNever,kNever,kNever,kNever,kNever,kNever,kNever,kNever},
};

inline constexpr std::size_t kArchCount =
    sizeof(kArchCapabilities) / sizeof(kArchCapabilities[0]);

constexpr bool arch_name_equal(const char * a, const char * b) {
    while (*a != '\0' && *a == *b) { ++a; ++b; }
    return *a == *b;
}

// constexpr so the table can be checked against the factory's config structs
// at compile time; see the static_asserts in backend_factory.cpp.
constexpr const ArchCapabilities * find_arch_capabilities(const char * arch) {
    for (const ArchCapabilities & caps : kArchCapabilities) {
        if (arch_name_equal(arch, caps.arch)) return &caps;
    }
    return nullptr;
}

inline const ArchCapabilities * find_arch_capabilities(const std::string & arch) {
    return find_arch_capabilities(arch.c_str());
}

// Row for an architecture known to be in the table. Calling this with an
// unlisted name is a compile error in a constant expression (null deref),
// which is what makes the cross-checks in backend_factory.cpp safe.
constexpr const ArchCapabilities & arch_capabilities(const char * arch) {
    return *find_arch_capabilities(arch);
}

namespace detail {

constexpr bool row_has_both(const ArchCapabilities & c) {
    return c.decode_draft == FeatureSupport::Both ||
           c.ddtree       == FeatureSupport::Both ||
           c.verify_width == FeatureSupport::Both ||
           c.draft_block_size == FeatureSupport::Both ||
           c.fa_window    == FeatureSupport::Both ||
           c.draft_swa    == FeatureSupport::Both ||
           c.paged_attn   == FeatureSupport::Both ||
           c.lora         == FeatureSupport::Both;
}

constexpr bool table_rows_named() {
    for (const ArchCapabilities & c : kArchCapabilities) {
        if (c.arch == nullptr || c.arch[0] == '\0') return false;
    }
    return true;
}

constexpr bool table_rows_unique() {
    for (std::size_t i = 0; i < kArchCount; ++i) {
        for (std::size_t j = i + 1; j < kArchCount; ++j) {
            if (arch_name_equal(kArchCapabilities[i].arch,
                                kArchCapabilities[j].arch)) {
                return false;
            }
        }
    }
    return true;
}

// "Both" means "and also on the layer-split path", which an architecture
// without a layer-split adapter does not have. Such a row must say
// Monolithic, so that the split half of every cross-check below is false.
constexpr bool table_split_coherent() {
    for (const ArchCapabilities & c : kArchCapabilities) {
        if (!c.layer_split && row_has_both(c)) return false;
    }
    return true;
}

// Remote draft execution runs a draft model over IPC. An architecture that
// never accepts a draft model cannot run one remotely.
constexpr bool table_remote_draft_coherent() {
    for (const ArchCapabilities & c : kArchCapabilities) {
        if (c.remote_draft && c.decode_draft == FeatureSupport::Never) {
            return false;
        }
    }
    return true;
}

// Concurrency models are mutually exclusive: an architecture either serves
// concurrent slots via paged attention or via full per-slot caches, never both.
constexpr bool table_concurrency_coherent() {
    for (const ArchCapabilities & c : kArchCapabilities) {
        if (c.full_cache_concurrency && c.paged_attn != FeatureSupport::Never) {
            return false;
        }
    }
    return true;
}

// PFlash concurrency and resident reserve fields require PFlash compression;
// concurrent PFlash also requires a concurrent serving path.
constexpr bool table_pflash_coherent() {
    for (const ArchCapabilities & c : kArchCapabilities) {
        if (c.pflash_reserve_budget && !c.pflash_compression) return false;
        if (c.pflash_concurrent) {
            const bool has_conc =
                c.full_cache_concurrency || c.paged_attn != FeatureSupport::Never;
            if (!c.pflash_compression || !has_conc) return false;
        }
    }
    return true;
}

constexpr bool capability_rows_equal(const ArchCapabilities & a,
                                     const ArchCapabilities & b) {
    return a.layer_split == b.layer_split &&
           a.expert_parallel == b.expert_parallel &&
           a.remote_draft == b.remote_draft &&
           a.pflash_compression == b.pflash_compression &&
           a.pflash_concurrent == b.pflash_concurrent &&
           a.pflash_reserve_budget == b.pflash_reserve_budget &&
           a.expert_offload == b.expert_offload &&
           a.kvflash == b.kvflash &&
           a.auto_chunk == b.auto_chunk &&
           a.fit_ctx == b.fit_ctx &&
           a.full_cache_concurrency == b.full_cache_concurrency &&
           a.max_concurrency_cap == b.max_concurrency_cap &&
           a.decode_draft == b.decode_draft &&
           a.ddtree == b.ddtree &&
           a.verify_width == b.verify_width &&
           a.draft_block_size == b.draft_block_size &&
           a.fa_window == b.fa_window &&
           a.draft_swa == b.draft_swa &&
           a.paged_attn == b.paged_attn &&
           a.lora == b.lora;
}

}  // namespace detail

static_assert(detail::table_rows_named(),
              "every capability row needs a non-empty architecture name");
static_assert(detail::table_rows_unique(),
              "duplicate architecture row in kArchCapabilities");
static_assert(detail::table_split_coherent(),
              "an architecture with no layer-split adapter cannot support an "
              "option on 'Both' placements; use Monolithic");
static_assert(detail::table_remote_draft_coherent(),
              "remote draft execution requires an architecture that accepts a "
              "draft model");
static_assert(detail::table_concurrency_coherent(),
              "full_cache_concurrency and paged_attn are mutually exclusive");
static_assert(detail::table_pflash_coherent(),
              "pflash_concurrent/pflash_reserve_budget require coherent pflash and concurrency support");
static_assert(detail::capability_rows_equal(
                  arch_capabilities("muse_glimmer"),
                  arch_capabilities("muse-glimmer")),
              "muse_glimmer and muse-glimmer alias rows must match");
static_assert(detail::capability_rows_equal(
                  arch_capabilities("inkling2_loop"),
                  arch_capabilities("inkling2")),
              "inkling2_loop and inkling2 alias rows must match");

namespace detail {

inline bool supported_at(FeatureSupport support, bool is_layer_split) {
    switch (support) {
        case FeatureSupport::Never:      return false;
        case FeatureSupport::Monolithic: return !is_layer_split;
        case FeatureSupport::Both:       return true;
    }
    return false;
}

inline bool arch_has(const std::string & arch,
                     bool ArchCapabilities::* field) {
    const ArchCapabilities * caps = find_arch_capabilities(arch);
    return caps && caps->*field;
}

inline bool arch_has(const std::string & arch,
                     FeatureSupport ArchCapabilities::* field,
                     bool is_layer_split) {
    const ArchCapabilities * caps = find_arch_capabilities(arch);
    return caps && supported_at(caps->*field, is_layer_split);
}

}  // namespace detail

// An unknown architecture answers false to every predicate below, so no rule
// can admit a model the factory cannot build.
inline bool arch_is_supported(const std::string & arch) {
    return find_arch_capabilities(arch) != nullptr;
}

// DeepSeek V4.1 Flash ("deepseek41") is served by the deepseek4 backend and
// follows every server-side rule of that family.
inline bool arch_is_deepseek4_family(const std::string & arch) {
    return arch == "deepseek4" || arch == "deepseek41";
}

inline bool arch_is_inkling2_family(const std::string & arch) {
    return arch == "inkling2_loop" || arch == "inkling2";
}

inline bool arch_is_muse_glimmer_family(const std::string & arch) {
    return arch == "muse_glimmer" || arch == "muse-glimmer";
}

inline bool arch_supports_layer_split(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::layer_split);
}

inline bool arch_supports_expert_parallel(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::expert_parallel);
}

inline bool arch_supports_remote_draft(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::remote_draft);
}

inline bool arch_supports_pflash_compression(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::pflash_compression);
}

inline bool arch_supports_concurrent_pflash(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::pflash_concurrent);
}

inline bool arch_has_pflash_reserve_budget(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::pflash_reserve_budget);
}

inline bool arch_has_expert_offload(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::expert_offload);
}

inline bool arch_supports_kvflash(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::kvflash);
}

inline bool arch_supports_auto_chunk(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::auto_chunk);
}

inline bool arch_supports_fit_ctx(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::fit_ctx);
}

inline bool arch_supports_full_cache_concurrency(const std::string & arch) {
    return detail::arch_has(arch, &ArchCapabilities::full_cache_concurrency);
}

inline bool arch_supports_concurrency(const std::string & arch) {
    const ArchCapabilities * caps = find_arch_capabilities(arch);
    return caps && (caps->full_cache_concurrency ||
                    caps->paged_attn != FeatureSupport::Never);
}

inline int arch_max_concurrency_cap(const std::string & arch, int default_cap) {
    const ArchCapabilities * caps = find_arch_capabilities(arch);
    if (!caps || caps->max_concurrency_cap <= 0) return default_cap;
    return caps->max_concurrency_cap < default_cap ? caps->max_concurrency_cap : default_cap;
}

// Whether PFlash scores beside the resident model (no parking), keeping room
// on the PFlash drafter's GPU for drafter weights + per-token scoring workspace.
// Single source of truth shared by auto placement, load_model(), and invariants.
inline bool arch_pflash_uses_resident_reserve(const std::string & arch,
                                              bool fit_ctx,
                                              bool pflash_skip_park,
                                              int max_concurrency) {
    const ArchCapabilities * caps = find_arch_capabilities(arch);
    if (!caps || !caps->pflash_compression) return false;
    if (max_concurrency > 1) return caps->pflash_concurrent;
    if (!caps->pflash_reserve_budget) return false;
    if (arch_is_inkling2_family(arch)) return fit_ctx || pflash_skip_park;
    return true;
}

inline bool arch_supports_decode_draft(const std::string & arch,
                                       bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::decode_draft, is_layer_split);
}

inline bool arch_supports_ddtree(const std::string & arch,
                                 bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::ddtree, is_layer_split);
}

inline bool arch_supports_verify_width(const std::string & arch,
                                       bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::verify_width, is_layer_split);
}

inline bool arch_supports_draft_block_size(const std::string & arch,
                                           bool is_layer_split) {
    return detail::arch_has(
        arch, &ArchCapabilities::draft_block_size, is_layer_split);
}

inline bool arch_supports_fa_window(const std::string & arch,
                                    bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::fa_window, is_layer_split);
}

inline bool arch_supports_draft_swa(const std::string & arch,
                                    bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::draft_swa, is_layer_split);
}

inline bool arch_supports_paged_attention(const std::string & arch,
                                          bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::paged_attn, is_layer_split);
}

inline bool arch_supports_lora(const std::string & arch,
                               bool is_layer_split) {
    return detail::arch_has(arch, &ArchCapabilities::lora, is_layer_split);
}

}  // namespace luce::common
