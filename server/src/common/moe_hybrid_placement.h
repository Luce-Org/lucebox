// Common MoE expert placement — determines which experts are hot (GPU) vs cold (CPU).

#pragma once

#include "moe_hybrid_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace luce::common {

struct MoeHybridRoutingStats;  // forward decl

// Cost model for balancing two concurrently executed MoE owners. Rates are
// relative, so peer_rate is normalized to one and main_to_peer_rate expresses
// how many equivalent expert bytes the main owner consumes in the same time.
struct MoeHybridCriticalPathConfig {
    int active_experts = 0;
    int min_hot_per_layer = 0;
    // Zero means no additional ceiling. A finite ceiling is useful when the
    // per-layer graph scratch grows faster than the resident-weight budget.
    int max_hot_per_layer = 0;
    double main_to_peer_rate = 1.0;
};
inline uint64_t moe_hybrid_core_bytes_from_memory(const char * log_prefix,
                                                  size_t gpu_free,
                                                  size_t gpu_total) {
    if (gpu_total >= gpu_free) {
        return (uint64_t) gpu_total - (uint64_t) gpu_free;
    }

    std::printf("[%s] dynamic placement: free memory exceeds reported GPU total "
                "(free=%.2f GiB, total=%.2f GiB), using core=0 for UMA budget accounting\n",
                log_prefix ? log_prefix : "moe-hybrid",
                gpu_free / 1024.0 / 1024.0 / 1024.0,
                gpu_total / 1024.0 / 1024.0 / 1024.0);
    return 0;
}

struct MoeHybridPlacement {
    int n_layer       = 0;
    int n_expert      = 0;
    int n_expert_used = 0;
    int total_hot     = 0;

    // Number of hot experts allocated to each layer.
    std::vector<int> hot_counts;
    // Ranked hot expert ids kept on GPU per layer.
    std::vector<std::vector<int32_t>> hot_expert_ids;

    bool valid(std::string * err = nullptr) const;
    bool matches(int n_layer, int n_expert, int n_expert_used) const;
    bool matches(const MoeHybridConfig & cfg) const;
    bool empty() const;
    bool is_hot(int layer_idx, int expert_idx) const;

    bool save_json(const std::string & path, const std::string & arch_name = "moe_hybrid",
                   std::string * err = nullptr) const;
    static bool load_json(const std::string & path,
                          MoeHybridPlacement & out,
                          std::string * err = nullptr);

    static bool build_from_stats(const MoeHybridRoutingStats & stats,
                                 int total_hot_budget,
                                 int min_hot_per_layer,
                                 MoeHybridPlacement & out,
                                 std::string * err = nullptr);

    static bool build_from_stats_with_layer_bytes(
        const MoeHybridRoutingStats & stats,
        const std::vector<uint64_t> & layer_expert_bytes,
        uint64_t total_hot_budget_bytes,
        int min_hot_per_layer,
        MoeHybridPlacement & out,
        std::string * err = nullptr);

    // Preserve an existing placement and spend any remaining byte budget on
    // experts ranked by a second routing profile. This is useful when the
    // experts needed to balance a latency-sensitive phase (for example,
    // decode) must remain resident while spare capacity is filled for a
    // different phase (for example, prefill).
    static bool expand_from_stats_with_layer_bytes(
        const MoeHybridRoutingStats & stats,
        const std::vector<uint64_t> & layer_expert_bytes,
        uint64_t total_hot_budget_bytes,
        MoeHybridPlacement & in_out,
        std::string * err = nullptr);

    // Distribute main-owner experts to minimize the sum of predicted per-layer
    // fork times, max(main, peer), rather than merely maximizing aggregate hit
    // rate. layer_main_fixed_bytes accounts for owner-local work such as the
    // shared expert that runs on every route. The byte budget is an upper
    // bound; allocation stops when another hot expert would lengthen the
    // critical path.
    static bool build_critical_path_balanced_from_stats(
        const MoeHybridRoutingStats & stats,
        const std::vector<uint64_t> & layer_expert_bytes,
        const std::vector<uint64_t> & layer_main_fixed_bytes,
        uint64_t total_hot_budget_bytes,
        const MoeHybridCriticalPathConfig & config,
        MoeHybridPlacement & out,
        std::string * err = nullptr);
};

// Explicit expert ownership across three tiers: the primary device (the
// hot stack), a secondary device (the cold stack of an in-process second
// owner) and the model file, from which the remaining experts are streamed
// on demand. Built from a placement file or from a MoeHybridPlacement, then
// fitted to per-device byte budgets.
//
// Placement file (JSON): {"owners": [...]} with n_layer * n_expert strings,
// index layer * n_expert + expert, each "primary", "secondary" or "stream".
struct MoeExpertOwnership {
    enum Owner : uint8_t { Primary = 0, Secondary = 1, Stream = 2 };
    static constexpr int kOwners = 3;

    int n_layer  = 0;
    int n_expert = 0;
    std::vector<uint8_t> owner;    // [n_layer * n_expert] Owner
    std::vector<uint8_t> pinned;   // [n_layer * n_expert] 1 = keep on the primary
    // [n_layer * n_expert] 1 = "remote": another cluster rank evaluates it.
    // Held as Stream here; the cluster runtime keeps it out of every tier.
    std::vector<uint8_t> remote;

    bool init(int n_layer, int n_expert, Owner fill);
    static bool load_json(const std::string & path, int n_layer, int n_expert,
                          MoeExpertOwnership & out, std::string * err = nullptr);

    Owner at(int layer, int expert) const {
        return (Owner) owner[(size_t) layer * (size_t) n_expert + (size_t) expert];
    }
    void set(int layer, int expert, Owner o) {
        owner[(size_t) layer * (size_t) n_expert + (size_t) expert] = (uint8_t) o;
    }
    // Assigns the expert to the primary and exempts it from demotion.
    void pin_primary(int layer, int expert);

    // Demotes experts one tier at a time (primary -> secondary -> stream)
    // until each device tier fits its budget. The least-used experts go
    // first when `usage` is given; otherwise, and among equal usage, the
    // demotions are spread evenly across layers, highest expert id first.
    // Fails only when the pinned experts alone exceed the primary budget.
    bool fit_budgets(const std::vector<uint64_t> & layer_expert_bytes,
                     uint64_t primary_budget, uint64_t secondary_budget,
                     const MoeHybridRoutingStats * usage,
                     std::string * err = nullptr);

    // Exact per-expert variant for variable-size formats (e.g. mixed-mode LUT-VQ).
    // `per_expert_bytes` has length `n_layer * n_expert` indexed by `il * n_expert + e`.
    // When `promote_to_primary` is true and secondary still overflows after primary
    // demotion while primary has spare budget, promotes secondary experts (and applies
    // bounded size-class swaps if needed) into primary to minimize streaming.
    bool fit_budgets_exact(const std::vector<uint64_t> & per_expert_bytes,
                           uint64_t primary_budget, uint64_t secondary_budget,
                           const MoeHybridRoutingStats * usage,
                           std::string * err = nullptr,
                           bool promote_to_primary = false);

    // Expert ids of one tier, per layer, in ascending order.
    std::vector<std::vector<int32_t>> expert_ids(Owner o) const;
    int count(Owner o) const;
    uint64_t bytes(Owner o, const std::vector<uint64_t> & layer_expert_bytes) const;
    uint64_t bytes_exact(Owner o, const std::vector<uint64_t> & per_expert_bytes) const;
};

}  // namespace luce::common
