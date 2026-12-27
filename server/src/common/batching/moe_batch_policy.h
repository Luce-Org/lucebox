// moe_batch_policy.h — centralized batching policy & packing primitives for
// Mixture-of-Experts (MoE) backends (qwen4exp, deepseek4, inkling2, etc.).
//
// Pure host C++ (no ggml dependency) so every policy rule is deterministically
// unit-testable without a GPU, and every backend gets the same battle-tested
// decisions:
//   1. Dual-GPU split minimization (`plan_moe_batch_split`):
//      - Classic expert offload: routed experts live only on expert_backend;
//        interleave >= 2 slot groups to overlap target/expert work.
//      - Replica split (GPU 0 holds 100% weights, GPU 1 holds expert replica):
//        solo verify (B=1, T >= replica_min_tokens) splits experts across both
//        GPUs for bandwidth; batched decode (B >= 2) with remote full-attention
//        KV overflow pins MoE to GPU 0 so cross-GPU splits drop ~5x (e.g. ~100
//        down to ~20) unless routed rows reach a high remote-KV threshold.
//      - LM-head split is gated independently of MoE expert splitting so idle
//        GPU 1 can still accelerate the LM head when the scheduler is active.
//      - Split decisions are stored on the graph workspace / reuse key, and
//        actual scheduler split counts are checked via ggml_backend_sched_get_n_splits.
//   2. Ragged 1-D O(1) slot metadata layout (`RaggedSlotMaskLayout`):
//      - Packs variable-span dense attention masks into a single contiguous
//        1-D F16 buffer (64-element aligned slices), allocating 0 bytes for
//        QSA/sparse slots and preserving each slot's exact span (solo equality).
//      - Keeps multi-GPU split inputs O(1) well under GGML_SCHED_MAX_SPLIT_INPUTS (30).
//   3. Solo-vs-batched MTP/draft buffer sizing (`MoeSpecBufferPolicy`) and
//      EWMA throughput arbitration (`MoeBatchedSpecArbiter`).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace luce::common {

// GGML scheduler ceiling on cross-backend split inputs (ggml-backend.c).
constexpr int kGgmlSchedMaxSplitInputs = 30;

enum class MoeSplitOverride : uint8_t {
    auto_policy = 0,
    force_pin_primary,
    force_split_experts,
};

// Static hardware/weight placement topology for an MoE model instance.
struct MoeSplitTopology {
    bool has_expert_backend = false;
    // Classic offload: GPU 0 does NOT hold routed experts; they live on expert_backend.
    bool expert_offload = false;
    // Replica split: GPU 0 holds 100% of weights AND expert_backend holds a full
    // replica of routed experts for parallel execution.
    bool replica_split = false;
    // Separate LM-head tail weights are resident on expert_backend.
    bool has_lm_head_tail = false;
    // Minimum routed tokens to split experts in replica mode when KV is local.
    int replica_min_tokens = 3;
    // Minimum routed tokens to split experts in replica mode when B >= 2 AND
    // remote_attn_layers > 0. 0 = pin batched MoE to primary GPU whenever remote
    // attention layers are present (maximizing split minimization).
    int remote_kv_split_min_rows = 0;
    // Allow replica split during prefill (when T > 1 and no remote KV contention).
    bool dual_prefill_enabled = false;
    // Max rows per single-device MMVQ batch-invariant group (16 on RDNA4, 4 on gfx1151).
    int max_group_rows_single = 16;
    // Max rows per group in classic expert-offload pipelining.
    int max_group_rows_offload = 4;
    // Widest column count supported by the split LM-head matvec kernel (8 for Q8_0, 16 for Q6_K).
    int lm_head_split_max_cols = 8;
    // Whether RDNA4 16-column invariant MMVQ override is available (>8 slots).
    bool rdna4_wide_mmvq = false;
};

// Per-step / per-graph-build request describing the active batch.
struct MoeSplitRequest {
    int batch_slots = 1;         // B: active concurrent sequences
    int rows_per_slot = 1;       // R: 1 for plain decode, >1 for verify or prefill
    int remote_attn_layers = 0;  // number of full-attention layers whose KV sits on expert_backend
    bool is_verify = false;
    bool is_prefill = false;
    MoeSplitOverride override_mode = MoeSplitOverride::auto_policy;
};

// Resulting execution plan to store on the graph workspace and include in its
// graph-reuse key so allocation, build, upload, and dispatch never disagree.
struct MoeSplitPlan {
    bool split_moe_experts = false;        // route MoE experts across expert_backend
    bool use_multi_backend_sched = false;  // allocate/run with ggml_backend_sched
    bool split_lm_head = false;            // run LM-head tail on expert_backend
    int n_groups = 1;                      // slot groups (1 = read weights once; >=2 = offload pipeline)
    int mmvq_invariant_max_ncols = 0;      // 0 = default (8), 16 = RDNA4 wide batched decode

    bool operator==(const MoeSplitPlan & o) const {
        return split_moe_experts == o.split_moe_experts &&
               use_multi_backend_sched == o.use_multi_backend_sched &&
               split_lm_head == o.split_lm_head &&
               n_groups == o.n_groups &&
               mmvq_invariant_max_ncols == o.mmvq_invariant_max_ncols;
    }
    bool operator!=(const MoeSplitPlan & o) const { return !(*this == o); }
};

inline MoeSplitPlan plan_moe_batch_split(
        const MoeSplitTopology & topo,
        const MoeSplitRequest & req) {
    MoeSplitPlan plan;
    const int B = std::max(1, req.batch_slots);
    const int R = std::max(1, req.rows_per_slot);
    const int total_rows = B * R;
    const bool has_remote_kv = topo.has_expert_backend && req.remote_attn_layers > 0;

    if (!topo.has_expert_backend) {
        const int cap = std::max(1, topo.max_group_rows_single);
        plan.n_groups = std::max(1, (total_rows + cap - 1) / cap);
        plan.mmvq_invariant_max_ncols = (topo.rdna4_wide_mmvq && total_rows > 8) ? 16 : 0;
        return plan;
    }

    if (topo.expert_offload) {
        // Routed experts only exist on expert_backend; cannot pin to primary.
        plan.split_moe_experts = true;
    } else if (topo.replica_split) {
        if (req.override_mode == MoeSplitOverride::force_pin_primary) {
            plan.split_moe_experts = false;
        } else if (req.override_mode == MoeSplitOverride::force_split_experts) {
            plan.split_moe_experts = total_rows >= 2;
        } else if (req.is_prefill) {
            plan.split_moe_experts = topo.dual_prefill_enabled && total_rows > 1 && !has_remote_kv;
        } else if (B == 1) {
            // Solo decode / MTP verify: split when verify width hits threshold.
            const int min_t = std::max(2, topo.replica_min_tokens);
            plan.split_moe_experts = req.is_verify && total_rows >= min_t;
        } else {
            // Batched concurrency (B >= 2):
            // When full-attention KV is overflowed to the secondary GPU, pinning
            // batched MoE to primary GPU avoids ~2 splits per MoE layer (~5x
            // fewer splits) and eliminates GPU-1 contention with remote KV.
            // Only split if an explicit high-row threshold is configured and met.
            if (has_remote_kv) {
                plan.split_moe_experts = topo.remote_kv_split_min_rows > 0 &&
                    total_rows >= topo.remote_kv_split_min_rows;
            } else {
                const int min_t = std::max(2, topo.replica_min_tokens);
                plan.split_moe_experts = total_rows >= min_t;
            }
        }
    }

    // LM-head split is gated independently of MoE expert splitting: when the
    // scheduler is already active (or experts/KV use GPU 1) and the LM-head
    // tail fits the matvec column limit, GPU 1 sits idle during the LM head
    // and can accelerate it for just 2 splits.
    plan.split_lm_head = topo.has_lm_head_tail &&
                         total_rows <= topo.lm_head_split_max_cols &&
                         (plan.split_moe_experts || has_remote_kv);

    plan.use_multi_backend_sched =
        plan.split_moe_experts || has_remote_kv || plan.split_lm_head;

    if (topo.expert_offload && plan.split_moe_experts) {
        const int cap = std::max(1, topo.max_group_rows_offload);
        // Classic expert offload interleaves >= 2 groups across GPUs when B >= 2.
        const int by_cap = (total_rows + cap - 1) / cap;
        plan.n_groups = B >= 2 ? std::max(2, by_cap) : std::max(1, by_cap);
    } else {
        const int cap = std::max(1, topo.max_group_rows_single);
        plan.n_groups = std::max(1, (total_rows + cap - 1) / cap);
    }

    plan.mmvq_invariant_max_ncols =
        (topo.rdna4_wide_mmvq && total_rows > 8) ? 16 : 0;

    return plan;
}

// Verify an observed scheduler split count (from ggml_backend_sched_get_n_splits)
// against an expected budget.
inline bool moe_split_within_budget(int observed_splits, int max_budget) {
    return observed_splits >= 0 && observed_splits <= max_budget;
}

// ── Ragged 1-D O(1) multi-slot attention mask layout ─────────────────────
//
// Packs per-slot dense causal masks into ONE flat 1-D F16 tensor so multi-GPU
// split schedulers see O(1) metadata inputs regardless of concurrency (staying
// well below kGgmlSchedMaxSplitInputs = 30 even at 16+ slots).
//
// Key properties:
//   - Dense slots (spans[s] > 0) receive a `round_up(spans[s], align_elems)`
//     slice starting at `offsets[s]`; their ggml_view_2d uses their EXACT
//     `spans[s]` width (never padded to max_span, preserving solo-equality!).
//   - QSA/sparse slots (spans[s] <= 0) take 0 elements (`offsets[s] = -1`).
struct RaggedSlotMaskLayout {
    static constexpr int64_t kDefaultAlignElems = 64;

    std::vector<int64_t> offsets;     // per slot: element offset into 1-D mask buffer, or -1 if QSA/empty
    std::vector<int64_t> slot_spans;  // per slot: original dense span (> 0) or 0 if QSA/empty
    int64_t total_elems = 0;          // total F16 elements for the 1-D packed buffer
    int dense_slots = 0;

    bool has_masks() const { return total_elems > 0; }

    // Count of packed cross-GPU metadata graph inputs (kv_rows_all, optional
    // mask_all, optional group positions, optional 3 packed QSA inputs).
    int packed_metadata_inputs(int n_groups, bool has_qsa) const {
        return 1 + (has_masks() ? 1 : 0) + std::max(0, n_groups) + (has_qsa ? 3 : 0);
    }

    bool fits_split_input_limit(int n_groups, bool has_qsa, int extra_inputs = 2) const {
        return packed_metadata_inputs(n_groups, has_qsa) + extra_inputs <=
               kGgmlSchedMaxSplitInputs;
    }

    bool operator==(const RaggedSlotMaskLayout & o) const {
        return total_elems == o.total_elems &&
               dense_slots == o.dense_slots &&
               offsets == o.offsets &&
               slot_spans == o.slot_spans;
    }
    bool operator!=(const RaggedSlotMaskLayout & o) const { return !(*this == o); }
};

inline RaggedSlotMaskLayout build_ragged_slot_mask_layout(
        const int64_t * spans,
        int n_slots,
        int64_t align_elems = RaggedSlotMaskLayout::kDefaultAlignElems) {
    RaggedSlotMaskLayout layout;
    if (!spans || n_slots <= 0) return layout;
    const int64_t align = std::max<int64_t>(1, align_elems);
    layout.offsets.assign(static_cast<size_t>(n_slots), -1);
    layout.slot_spans.assign(static_cast<size_t>(n_slots), 0);

    int64_t cursor = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int64_t span = spans[s];
        if (span <= 0) continue;  // QSA or unused slot: 0 bytes
        layout.offsets[static_cast<size_t>(s)] = cursor;
        layout.slot_spans[static_cast<size_t>(s)] = span;
        ++layout.dense_slots;
        cursor += ((span + align - 1) / align) * align;
    }
    layout.total_elems = cursor;
    return layout;
}

inline RaggedSlotMaskLayout build_ragged_slot_mask_layout(
        const std::vector<int64_t> & spans,
        int64_t align_elems = RaggedSlotMaskLayout::kDefaultAlignElems) {
    return build_ragged_slot_mask_layout(
        spans.data(), static_cast<int>(spans.size()), align_elems);
}

// Reusable host staging vectors for packed slot metadata (kv_rows_all + ragged
// 1-D F16 mask buffer), avoiding per-step heap allocations.
struct RaggedSlotMetaStaging {
    std::vector<int32_t> kv_rows;
    std::vector<uint16_t> mask_f16;

    void resize_for(int n_slots, const RaggedSlotMaskLayout & layout) {
        kv_rows.resize(n_slots > 0 ? static_cast<size_t>(n_slots) : 0);
        mask_f16.assign(layout.total_elems > 0 ? static_cast<size_t>(layout.total_elems) : 0, 0);
    }
};

// ── Solo-vs-batched MTP / speculation buffer & dispatch policies ─────────

struct MoeSpecBufferPolicy {
    // Up to `max_all_slot_mtp` concurrent slots, every slot allocates MTP
    // rollback buffers. Above that ceiling, only Slot 0 retains full solo MTP
    // (saving ~8-9 GiB of discrete VRAM at 256K x 10 slots).
    static constexpr int kDefaultMaxAllSlotMtp = 4;
    static constexpr uint64_t kHighVramAllSlotMtpBytes = uint64_t(64) << 30;
    static constexpr uint64_t kVerifyWsCacheMinVramBytes = uint64_t(24) << 30;
    static constexpr int kDefaultVerifyWsCache = 4;

    static int all_slot_mtp_ceiling(uint64_t dev_total_bytes,
                                    int max_batched_slots) {
        const int cap = std::max(1, max_batched_slots);
        if (dev_total_bytes >= kHighVramAllSlotMtpBytes) return cap;
        return std::min(kDefaultMaxAllSlotMtp, cap);
    }

    // Number of retained batched-verify workspaces to keep hot (LRU across
    // active concurrency shapes so fluctuating B=4<->3<->2<->1 avoids graph
    // rebuild + HIP/CUDA graph recapture stalls). Defaults to 1 on <24 GiB
    // devices to preserve VRAM fit, and up to 4 on >=24 GiB GPUs (R9700 32G,
    // Strix Halo UMA, H100/H200).
    static int verify_workspace_cache_cap(uint64_t dev_total_bytes,
                                          int max_slots) {
        if (max_slots <= 1) return 1;
        if (dev_total_bytes >= kVerifyWsCacheMinVramBytes) {
            return std::min(kDefaultVerifyWsCache, std::max(1, max_slots));
        }
        return 1;
    }

    static bool slot_keeps_mtp(int slot,
                               int max_concurrency,
                               int max_all_slot_mtp = kDefaultMaxAllSlotMtp) {
        if (slot < 0 || max_concurrency < 1) return false;
        if (slot == 0) return true;
        return max_concurrency <= max_all_slot_mtp;
    }

    // Draft capacity for `slot`: Slot 0 gets the full solo draft cap,
    // secondary MTP slots get at most `batched_verify_rows - 1`.
    static int slot_mtp_draft_cap(int slot,
                                  int max_concurrency,
                                  int solo_draft_cap,
                                  int batched_verify_rows,
                                  int max_all_slot_mtp = kDefaultMaxAllSlotMtp) {
        if (!slot_keeps_mtp(slot, max_concurrency, max_all_slot_mtp)) return 0;
        if (slot == 0) return std::max(0, solo_draft_cap);
        return std::max(0, std::min(solo_draft_cap, batched_verify_rows - 1));
    }
};

// EWMA throughput arbiter choosing between batched speculative verify and
// plain batched decode at each concurrency level `n` (with periodic exploration
// so rate estimates track workload shifts).
class MoeBatchedSpecArbiter {
public:
    enum class Mode : uint8_t { measured, verify, plain };

    struct Rate {
        double verify_tokens = 0.0;
        double verify_s = 0.0;
        double plain_tokens = 0.0;
        double plain_s = 0.0;
        long long verify_steps = 0;
        long long plain_steps = 0;
        long long steps = 0;
    };

    static constexpr double kDefaultDecay = 0.9;
    static constexpr long long kDefaultExploreSteps = 32;
    static constexpr long long kDefaultVerifyFirstSteps = 4;

    explicit MoeBatchedSpecArbiter(int max_slots = 0,
                                   double decay = kDefaultDecay,
                                   long long explore_steps = kDefaultExploreSteps,
                                   long long verify_first_steps = kDefaultVerifyFirstSteps)
        : decay_(decay),
          explore_steps_(std::max<long long>(2, explore_steps)),
          verify_first_steps_(std::max<long long>(1, verify_first_steps)),
          rates_(max_slots > 0 ? static_cast<size_t>(max_slots) + 1 : 0) {}

    void resize(int max_slots) {
        rates_.assign(max_slots > 0 ? static_cast<size_t>(max_slots) + 1 : 0, Rate{});
    }

    void set_mode(Mode mode) { mode_ = mode; }
    Mode mode() const { return mode_; }

    bool verify_pays(int n) const {
        if (mode_ == Mode::plain) return false;
        if (mode_ == Mode::verify) return true;
        if (n < 0 || n >= static_cast<int>(rates_.size())) return false;
        const Rate & r = rates_[static_cast<size_t>(n)];
        if (r.verify_steps < verify_first_steps_) return true;
        if (r.plain_steps == 0) return false;
        const bool better = r.verify_tokens * r.plain_s >= r.plain_tokens * r.verify_s;
        return better != (r.steps % explore_steps_ == explore_steps_ - 1);
    }

    void record(int n, bool verify, double tokens, double seconds) {
        if (n < 0 || n >= static_cast<int>(rates_.size()) || seconds <= 0.0) return;
        Rate & r = rates_[static_cast<size_t>(n)];
        double & t = verify ? r.verify_tokens : r.plain_tokens;
        double & s = verify ? r.verify_s : r.plain_s;
        t = t * decay_ + tokens;
        s = s * decay_ + seconds;
        ++(verify ? r.verify_steps : r.plain_steps);
        ++r.steps;
    }

    const std::vector<Rate> & rates() const { return rates_; }

private:
    Mode mode_ = Mode::measured;
    double decay_ = kDefaultDecay;
    long long explore_steps_ = kDefaultExploreSteps;
    long long verify_first_steps_ = kDefaultVerifyFirstSteps;
    std::vector<Rate> rates_;
};

}  // namespace luce::common
